use super::*;
use crate::evaluator::Attributes;
use crate::functions::math_ast::bigfloat_fast::FastTranscendental;
use crate::syntax::substitute_variable;

pub fn n_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.is_empty() || args.len() > 2 {
    return Err(InterpreterError::EvaluationError(
      "N expects 1 or 2 arguments".into(),
    ));
  }
  if args.len() == 2 {
    // N[expr, MachinePrecision] is identical to N[expr] — return a
    // machine-precision Real, not a BigFloat.
    if matches!(&args[1], Expr::Identifier(s) if s == "MachinePrecision") {
      return n_eval(&args[0]);
    }
    // N[expr, {precision, accuracy}] — the effective precision of the result is
    // min(p, a + Log10[|value|]); the digits are those of N[expr, p]. For a
    // value of magnitude ≈ 1 this equals N[expr, p], but e.g. N[1/3, {6, 6}]
    // carries the accuracy-limited precision tag 5.5228… rather than 6.
    if let Expr::List(spec) = &args[1]
      && spec.len() == 2
      && let Some(p) = match &spec[0] {
        Expr::Identifier(i) if i == "Infinity" => Some(f64::INFINITY),
        other => try_eval_to_f64(other),
      }
      && let Some(a) = try_eval_to_f64(&spec[1])
      && p > 0.0
      && (a > 0.0 || p.is_infinite())
    {
      // The accuracy caps each element by its own magnitude:
      // `N[{1/2, 3/7}, {3, 3}]` tags them 2.69… and 2.63…, not both 3.
      if let Expr::List(items) = &args[0] {
        let results: Result<Vec<Expr>, _> = items
          .iter()
          .map(|e| n_ast(&[e.clone(), args[1].clone()]))
          .collect();
        return Ok(Expr::List(results?.into()));
      }
      let magnitude = try_eval_to_f64(&args[0]).map(f64::abs).or_else(|| {
        try_extract_complex_float(&args[0]).map(|(re, im)| re.hypot(im))
      });
      // {Infinity, a}: as much precision as accuracy a needs.
      let effective = match magnitude {
        Some(m) if m > 0.0 => p.min(a + m.log10()),
        _ => p,
      };
      if effective.is_finite() && effective > 0.0 {
        crate::evaluator::reserve_memory(
          (effective * std::f64::consts::LOG2_10 / 8.0) as u128,
        )?;
        return n_eval_arbitrary(&args[0], effective);
      }
    }
    // N[expr, precision] — arbitrary-precision evaluation. Precision
    // can be a numeric expression (e.g. N[Pi, Pi] uses ≈3.14159… as
    // the precision marker); we preserve the full f64 value so the
    // emitted BigFloat carries the exact precision tag wolframscript
    // shows. Infinite precision leaves the expression as it is.
    if matches!(&args[1], Expr::Identifier(s) if s == "Infinity") {
      return Ok(args[0].clone());
    }
    let precision_f64 = match &args[1] {
      Expr::Integer(n) if *n > 0 => *n as f64,
      other => {
        // Without a goal for the accuracy the precision stands alone.
        let other = match other {
          Expr::List(goals)
            if goals.len() == 2
              && matches!(&goals[1], Expr::Identifier(s) if s == "Infinity") =>
          {
            &goals[0]
          }
          _ => other,
        };
        let (min_precision, _) = crate::precision_bounds();
        if let Some(v) = try_eval_to_f64(other)
          && v.is_finite()
          && v > 0.0
        {
          v
        } else if let Some(v) = try_eval_to_f64(other)
          && v.is_finite()
          && v <= min_precision.max(0.0)
        {
          // A precision below $MinPrecision is raised to it (`N::precsm`);
          // precision 0 leaves of each number only its magnitude.
          if v < min_precision {
            crate::emit_message(&crate::syntax::format_message_with_expr(
              "N::precsm: Requested precision ",
              other,
              " is smaller than $MinPrecision. Using $MinPrecision instead.",
            ));
          }
          if min_precision > 0.0 {
            min_precision
          } else {
            return n_zero_precision(&args[0]);
          }
        } else {
          crate::emit_message(&crate::syntax::format_message_with_expr(
            "N::precbd: Requested precision ",
            match other {
              Expr::List(items) if items.len() == 2 => &items[0],
              _ => other,
            },
            " is not a machine-sized real number between $MinPrecision and $MaxPrecision.",
          ));
          return Ok(unevaluated("N", args));
        }
      }
    };
    // A precision past `$MaxPrecision` is lowered to it.
    let (_, max_precision) = crate::precision_bounds();
    let precision_f64 = if precision_f64 > max_precision {
      crate::emit_message(&crate::syntax::format_message_pieces(&[
crate::syntax::MessagePiece::Text("N::preclg: Requested precision ".to_string()),
crate::syntax::MessagePiece::Expr(&args[1]),
crate::syntax::MessagePiece::Text(" is larger than $MaxPrecision. Using current $MaxPrecision of ".to_string()),
crate::syntax::MessagePiece::Expr(&Expr::Real(max_precision)),
crate::syntax::MessagePiece::Text(" instead. $MaxPrecision = Infinity specifies that any precision should be allowed.".to_string()),
]));
      max_precision
    } else {
      precision_f64
    };
    // One number of p digits takes p·log2(10) bits; a precision no memory
    // can hold fails before the bignum library is asked for it.
    crate::evaluator::reserve_memory(
      (precision_f64 * std::f64::consts::LOG2_10 / 8.0) as u128,
    )?;
    return n_eval_arbitrary_precision_form(&args[0], precision_f64);
  }
  n_eval(&args[0])
}

/// `N[expr, 0]`: every inexact number of `expr` keeps only its magnitude, as
/// a zero whose accuracy is -Log10 of its absolute value (`N[Pi, 0]` is
/// ``0``-0.497…``). An exact zero stays exact.
fn n_zero_precision(expr: &Expr) -> Result<Expr, InterpreterError> {
  // The magnitudes are read off a value of a few more digits than a
  // machine number has.
  let value = n_eval_arbitrary_precision_form(expr, 20.0)?;
  Ok(only_magnitudes(value))
}

/// Every arbitrary-precision number of `e` as a zero with the accuracy of its
/// magnitude.
fn only_magnitudes(e: Expr) -> Expr {
  fn zero(e: Expr) -> Expr {
    match &e {
      Expr::BigFloat(..) | Expr::Real(_) => {
        // A machine number is not raised to a precision: N[1.5, 0] is 1.5.
        if matches!(e, Expr::Real(_)) {
          return e;
        }
        let magnitude = match &e {
          Expr::BigFloat(digits, _) => log10_abs_of_digits(digits),
          _ => None,
        }
        .or_else(|| {
          try_eval_to_f64(&e)
            .filter(|v| *v != 0.0 && v.is_finite())
            .map(|v| v.abs().log10())
        });
        match magnitude {
          Some(m) if m.is_finite() => Expr::BigFloat("0".to_string(), -m),
          _ => e,
        }
      }
      Expr::List(items) => {
        Expr::List(items.iter().cloned().map(zero).collect::<Vec<_>>().into())
      }
      Expr::FunctionCall { name, args } => Expr::FunctionCall {
        name: name.clone(),
        args: args.iter().cloned().map(zero).collect::<Vec<_>>().into(),
      },
      Expr::BinaryOp { op, left, right } => Expr::BinaryOp {
        op: *op,
        left: Box::new(zero((**left).clone())),
        right: Box::new(zero((**right).clone())),
      },
      Expr::UnaryOp { op, operand } => Expr::UnaryOp {
        op: *op,
        operand: Box::new(zero((**operand).clone())),
      },
      _ => e,
    }
  }
  zero(e)
}

/// `Log10` of the absolute value of a stored digit string, rounded once
/// to a machine number. It is worked out with guard bits from the digits
/// themselves: the machine number nearest the value and then the platform's
/// `log10` round twice, which leaves the last digit off on some systems
/// (`N[1/3, 0]`). `None` for a zero.
pub(super) fn log10_abs_of_digits(digits: &str) -> Option<f64> {
  use astro_float::RoundingMode;
  let abs_digits = digits.strip_prefix('-').unwrap_or(digits);
  let mantissa = split_compact_digits(abs_digits)
    .map_or(abs_digits, |(mantissa, _)| mantissa);
  if !mantissa.bytes().any(|b| (b'1'..=b'9').contains(&b)) {
    return None;
  }
  let (bits, rm) = (192, RoundingMode::ToEven);
  let mut cc = astro_consts().ok()?;
  let x = parse_bigfloat_digits(abs_digits, bits, rm, &mut cc);
  let ln_10 = cc.ln_10(bits, rm);
  let log10 = x.ln_fast(bits, rm, &mut cc).div(&ln_10, bits, rm);
  bigfloat_to_string(&log10, Some(30), rm, &mut cc)
    .ok()?
    .replace("*^", "e")
    .parse()
    .ok()
}

/// Arbitrary-precision `N[expr, p]` for the plain-precision spec (not the
/// `{precision, accuracy}` form). Exact zeros collapse to the exact integer 0
/// — `N[0, p]` stays `0` (Head Integer, Precision Infinity) in wolframscript
/// rather than becoming a precision-tagged BigFloat zero. Lists are handled
/// element-wise so e.g. `N[{0, 1/3}, 20]` keeps the zero exact while the
/// other elements pick up the precision tag.
fn n_eval_arbitrary_precision_form(
  expr: &Expr,
  precision: f64,
) -> Result<Expr, InterpreterError> {
  let is_exact_zero = match expr {
    Expr::Integer(n) => *n == 0,
    Expr::BigInteger(n) => n.sign() == Sign::NoSign,
    _ => false,
  };
  if is_exact_zero {
    return Ok(Expr::Integer(0));
  }
  if let Expr::List(items) = expr {
    let results: Result<Vec<Expr>, _> = items
      .iter()
      .map(|e| n_eval_arbitrary_precision_form(e, precision))
      .collect();
    return Ok(Expr::List(results?.into()));
  }
  if let Expr::FunctionCall { name, args } = expr
    && let Some(sparse) = n_sparse_array(name, args, |e| {
      n_eval_arbitrary_precision_form(e, precision)
    })
  {
    return sparse;
  }
  n_eval_arbitrary(expr, precision)
}

/// Does `N` leave the right operand of `op` exact?
///
/// Wolfram's `N` never numericizes an exact rational exponent: `N[x^2]` stays
/// `x^2` (not `x^2.`) and `N[Sqrt[x]]` stays `Sqrt[x]`. Keeping the exponent
/// exact is what lets `Solve`/`NSolve` still recognize `N[poly]` as a
/// polynomial — `N[BernoulliB[20, z]] == 0` is solvable only because the
/// `z^20` term keeps its integer exponent. A non-rational exponent is still
/// numericized (`N[x^Pi]` → `x^3.14159…`).
fn keeps_exact_exponent(op: BinaryOperator, exponent: &Expr) -> bool {
  op == BinaryOperator::Power && is_exact_exponent(exponent)
}

/// An exact rational or Gaussian rational exponent, which `N` leaves
/// alone (`N[x^(1/2 + I)]` is `x^(1/2 + I)`).
fn is_exact_exponent(exponent: &Expr) -> bool {
  is_exact_rational(exponent)
    || matches!(exponent, Expr::Identifier(s) if s == "I")
    || (crate::functions::list_helpers_ast::sorting::expr_to_complex_parts(
      exponent,
    )
    .is_some()
      && crate::evaluator::dispatch::complex_and_special::split_real_imag_symbolic(
        exponent,
      )
      .is_some_and(|(re, im)| is_exact_rational(&re) && is_exact_rational(&im)))
}

/// Does `N` (and so `SetPrecision` / `SetAccuracy`) leave argument `index`
/// of `name[…]` exact? True for the exact rational exponent of a `Power`
/// call, the function-call form of `keeps_exact_exponent`.
fn keeps_exact_power_arg(name: &str, index: usize, arg: &Expr) -> bool {
  name == "Power" && index == 1 && is_exact_exponent(arg)
}

/// Is this an exact rational literal (integer, big integer, `p/q`, or a
/// negation of one)?
pub(crate) fn is_exact_rational(expr: &Expr) -> bool {
  match expr {
    Expr::Integer(_) | Expr::BigInteger(_) => true,
    Expr::FunctionCall { name, args } if name == "Rational" => {
      args.len() == 2 && args.iter().all(is_exact_rational)
    }
    Expr::UnaryOp {
      op: UnaryOperator::Minus,
      operand,
    } => is_exact_rational(operand),
    Expr::BinaryOp {
      op: BinaryOperator::Divide,
      left,
      right,
    } => is_exact_rational(left) && is_exact_rational(right),
    _ => false,
  }
}

/// `$MachinePrecision`: the decimal digits of a machine real.
pub(crate) const MACHINE_PRECISION_DIGITS: f64 = 15.954589770191003;

/// The precision of a machine computation that left the machine range and
/// carries on as an arbitrary-precision number: the 53 bits of the machine
/// mantissa, converted the way wolframscript converts bits to digits
/// (`53/Log2[10]`), which lands one unit in the last place above
/// `$MachinePrecision` — `Precision[1.*^400]` is `15.954589770191005`.
pub(crate) const MACHINE_OVERFLOW_PRECISION: f64 =
  53.0 / std::f64::consts::LOG2_10;

/// Recursively convert an expression to numeric (Real) form
pub fn n_eval(expr: &Expr) -> Result<Expr, InterpreterError> {
  // The positions of a part stay exact.
  if let Expr::Part { expr: inner, index } = expr {
    return crate::evaluator::evaluate_expr_to_expr(&Expr::Part {
      expr: Box::new(part_base(inner, n_eval)?),
      index: index.clone(),
    });
  }
  let value = n_eval_machine(expr)?;
  // An exact quantity whose parts overflow a machine number (a solution
  // formula with `Sqrt[10^400]` inside) is evaluated at higher precision.
  if matches!(value, Expr::Real(v) if !v.is_finite())
    && !matches!(expr, Expr::Real(_))
    && let Some(beyond) = n_eval_beyond_machine_range(expr)
  {
    return Ok(beyond);
  }
  Ok(value)
}

/// An association with `n` applied to its values; the keys stay.
fn of_values(
  pairs: &[(Expr, Expr)],
  mut n: impl FnMut(&Expr) -> Result<Expr, InterpreterError>,
) -> Result<Expr, InterpreterError> {
  let pairs: Result<Vec<_>, InterpreterError> = pairs
    .iter()
    .map(|(key, value)| {
      let value = match value {
        Expr::RuleDelayed {
          pattern,
          replacement,
        } if crate::syntax::assoc_marker_matches(key, pattern) => {
          Expr::RuleDelayed {
            pattern: pattern.clone(),
            replacement: Box::new(n(replacement)?),
          }
        }
        value => n(value)?,
      };
      Ok((key.clone(), value))
    })
    .collect();
  Ok(Expr::Association(pairs?))
}

/// What `expr[[i, j, …]]`, stored as nested parts, is taken from, with `n`
/// applied to it.
fn part_base(
  expr: &Expr,
  n: impl Fn(&Expr) -> Result<Expr, InterpreterError>,
) -> Result<Expr, InterpreterError> {
  match expr {
    Expr::Part { expr, index } => Ok(Expr::Part {
      expr: Box::new(part_base(expr, n)?),
      index: index.clone(),
    }),
    _ => n(expr),
  }
}

/// `N` of a `SparseArray[Automatic, dims, background, {1, {rowptr, cols},
/// values}]` reaches only its background and values: the dimensions and
/// the index structure stay integers.
fn n_sparse_array(
  name: &str,
  args: &[Expr],
  n: impl Fn(&Expr) -> Result<Expr, InterpreterError>,
) -> Option<Result<Expr, InterpreterError>> {
  if name != "SparseArray" || args.len() != 4 {
    return None;
  }
  let Expr::List(parts) = &args[3] else {
    return None;
  };
  if parts.len() != 3 {
    return None;
  }
  let build = || -> Result<Expr, InterpreterError> {
    let mut new_parts = parts.to_vec();
    new_parts[2] = n(&parts[2])?;
    Ok(Expr::FunctionCall {
      name: name.to_string(),
      args: vec![
        args[0].clone(),
        args[1].clone(),
        n(&args[2])?,
        Expr::List(new_parts.into()),
      ]
      .into(),
    })
  };
  Some(build())
}

/// `expr` with every numeric subexpression free of slots and symbols
/// numericized and everything else left unevaluated.
fn n_held_numbers(expr: &Expr) -> Expr {
  n_held_numbers_with(expr, &n_eval)
}

/// [`n_held_numbers`] with `convert` as the conversion of one number.
/// Arguments that `N` leaves alone (`NHoldAll` and the like, exact
/// exponents) stay exact here as well.
fn n_held_numbers_with(
  expr: &Expr,
  convert: &dyn Fn(&Expr) -> Result<Expr, InterpreterError>,
) -> Expr {
  let numeric = matches!(
    expr,
    Expr::Integer(_) | Expr::BigInteger(_) | Expr::Constant(_)
  ) && !matches!(expr, Expr::Constant(c) if c == "I")
    || matches!(expr, Expr::FunctionCall { name, .. } if name == "Rational");
  if numeric && let Ok(v) = convert(expr) {
    return v;
  }
  let walk = |e: &Expr| n_held_numbers_with(e, convert);
  let number = |e: &Expr| is_exact_rational(e);
  match expr {
    // The imaginary unit is no number to convert.
    Expr::FunctionCall { name, args }
      if name == "Complex"
        && matches!(args.as_slice(), [Expr::Integer(0), Expr::Integer(1)]) =>
    {
      expr.clone()
    }
    // A power is evaluated when its exponent is a number and its base has a
    // value; a quotient is a product with the reciprocal.
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      left,
      right,
    } if number(right)
      && crate::functions::predicate_ast::is_numeric_q(left) =>
    {
      convert(expr).unwrap_or_else(|_| expr.clone())
    }
    Expr::BinaryOp {
      op: BinaryOperator::Divide,
      left,
      right,
    } if number(right) => {
      let reciprocal = pow2(right.as_ref().clone(), Expr::Integer(-1));
      match crate::evaluator::evaluate_expr_to_expr(&reciprocal)
        .and_then(|r| convert(&r))
      {
        Ok(r) => times2(walk(left), r),
        Err(_) => expr.clone(),
      }
    }
    Expr::FunctionCall { name, args } => Expr::FunctionCall {
      name: name.clone(),
      args: args
        .iter()
        .enumerate()
        .map(|(i, a)| {
          if n_holds_arg(name, args, i) || keeps_exact_power_arg(name, i, a) {
            a.clone()
          } else {
            walk(a)
          }
        })
        .collect(),
    },
    Expr::BinaryOp { op, left, right } if keeps_exact_exponent(*op, right) => {
      binop(*op, walk(left), right.as_ref().clone())
    }
    _ => crate::syntax::map_children(expr, &walk),
  }
}

/// Is this a head whose held arguments `N` enters without evaluating them?
fn is_n_held_head(name: &str) -> bool {
  matches!(name, "Hold" | "HoldForm" | "HoldComplete" | "HoldPattern")
}

/// Can `N` take the machine value `v` of a whole expression as is? Only a
/// finite value inside the normalized machine range: a zero, subnormal or
/// infinite value may come from a part that underflowed or overflowed,
/// which wolframscript evaluates part by part instead (an overflowing part
/// carries on as an arbitrary-precision number, an underflowing one issues
/// `General::munfl`), so `N[E^750/(E^750 + E^747)]` is `0.952574…`.
fn is_normal_machine(v: f64) -> bool {
  v.is_finite() && v.abs() >= f64::MIN_POSITIVE
}

/// `N[E^x]` for an `x` with a real numeric value is `Exp[N[x]]`, so the
/// result leaves the machine range the way `Exp` of a machine number does:
/// `N[E^750]` has the precision of `Exp[750.]` and `N[E^-800]` underflows
/// with `General::munfl`. `None` for any other power.
fn n_exp_of_real(
  is_power: bool,
  base: Option<&Expr>,
  exponent: Option<&Expr>,
) -> Option<Result<Expr, InterpreterError>> {
  let (true, Some(base), Some(exponent)) = (is_power, base, exponent) else {
    return None;
  };
  if !matches!(base, Expr::Constant(e) | Expr::Identifier(e) if e == "E") {
    return None;
  }
  let x = match n_eval(exponent) {
    Ok(x @ (Expr::Real(_) | Expr::BigFloat(..))) => x,
    Ok(_) => return None,
    Err(e) => return Some(Err(e)),
  };
  Some(crate::evaluator::evaluate_function_call_ast("Exp", &[x]))
}

/// Whether `e` or one of its arguments is a call with too few or too many
/// arguments.
fn has_wrong_arg_count(e: &Expr) -> bool {
  let Expr::FunctionCall { name, args } = e else {
    return false;
  };
  !crate::evaluator::dispatch::arg_count::takes_arg_count(name, args.len())
    || args.iter().any(has_wrong_arg_count)
}

fn n_eval_machine(expr: &Expr) -> Result<Expr, InterpreterError> {
  match expr {
    Expr::Integer(n) => Ok(Expr::Real(*n as f64)),
    Expr::Real(_) => Ok(expr.clone()),
    // N[BigFloat] without an explicit precision collapses to a
    // machine-precision Real, matching wolframscript:
    // `N[1.01234567890123456789]` → `1.0123456789012346`.
    Expr::BigFloat(digits, _) => {
      if let Ok(f) = digits.parse::<f64>() {
        Ok(Expr::Real(f))
      } else {
        Ok(expr.clone())
      }
    }
    Expr::List(items) => {
      let results: Result<Vec<Expr>, _> = items.iter().map(n_eval).collect();
      Ok(Expr::List(results?.into()))
    }
    Expr::Association(pairs) => of_values(pairs, n_eval),
    // A pure function's body is held, so N reaches only its numbers:
    // `N[FoldList[Plus, 0, #] &]` is `FoldList[Plus, 0., #] &`.
    Expr::Function { body } => Ok(Expr::Function {
      body: Box::new(n_held_numbers(body)),
    }),
    Expr::NamedFunction {
      params,
      body,
      bracketed,
    } => Ok(Expr::NamedFunction {
      params: params.clone(),
      body: Box::new(n_held_numbers(body)),
      bracketed: *bracketed,
    }),
    Expr::BigInteger(n) => Ok(Expr::Real(
      n.to_string().parse::<f64>().unwrap_or(f64::INFINITY),
    )),
    Expr::FunctionCall { name, args } => {
      if let Some(sparse) = n_sparse_array(name, args, n_eval) {
        return sparse;
      }
      if let Some(value) = user_n_value(expr, None)? {
        return n_eval(&value);
      }
      // Held arguments stay as written but for their numbers.
      if is_n_held_head(name) {
        return Ok(crate::syntax::map_children(expr, &n_held_numbers));
      }
      // First try to evaluate the whole expression to a number
      if let Some(v) = try_eval_to_f64(expr).filter(|v| is_normal_machine(*v)) {
        return Ok(Expr::Real(v));
      }
      // A fraction outside the normal machine numbers is the subnormal
      // machine number nearest it, or else an arbitrary-precision number.
      if name == "Rational"
        && args.len() == 2
        && let Ok(Expr::BigFloat(ref digits, _)) = n_eval_arbitrary(expr, 30.0)
        && let Ok(v) = digits.parse::<f64>()
      {
        // (Below them all it is 0.)
        if v.is_finite() && v.abs() < f64::MIN_POSITIVE {
          super::trigonometric::emit_machine_underflow(expr);
          return Ok(Expr::Real(if v == 0.0 { 0.0 } else { v }));
        }
        if let Ok(r) = n_eval_arbitrary(expr, MACHINE_OVERFLOW_PRECISION) {
          return Ok(r);
        }
      }
      if let Some(r) = n_exp_of_real(name == "Power", args.first(), args.get(1))
      {
        return r;
      }
      if let Some(r) = n_of_open_iteration(name, args) {
        return r;
      }
      // Special case for functions that stay symbolic when called
      // directly with a Real but have a numeric value triggered by N[].
      if args.len() == 1
        && let Some(n) = expr_to_i128(&args[0])
      {
        if name == "AiryAiZero"
          && let Some(r) = airy_ai_zero_n_eval(n)
        {
          return Ok(r);
        }
        if name == "AiryBiZero"
          && let Some(r) = airy_bi_zero_n_eval(n)
        {
          return Ok(r);
        }
        if name == "ZetaZero"
          && let Some(r) = zeta_zero_n_eval(n)
        {
          return Ok(r);
        }
      }
      if name == "ZetaZero"
        && args.len() == 2
        && let Some(k) = expr_to_i128(&args[0])
        && let Some(t) = super::try_eval_to_f64(&args[1])
        && let Some(r) = zeta_zero_after_n_eval(k, t)
      {
        return Ok(r);
      }
      // RootSum[poly &, fn &] — apply fn to each (complex) root of poly
      // and sum, returning a machine-precision Real (or Complex when the
      // imaginary part doesn't cancel).
      if name == "RootSum"
        && args.len() == 2
        && let Some(r) = root_sum_n_eval(&args[0], &args[1])
      {
        return Ok(r);
      }
      // `Derivative[n][f][x]` (stored flat as `Derivative[n, f, x]`): the
      // order and the function are held, only the point is numericized.
      if name == "Derivative"
        && args.len() == 3
        && matches!(&args[1], Expr::Identifier(_))
      {
        let point = n_eval(&args[2])?;
        return crate::evaluator::evaluate_expr_to_expr(&Expr::FunctionCall {
          name: name.clone(),
          args: vec![args[0].clone(), args[1].clone(), point].into(),
        });
      }
      // AlgebraicNumber[θ, {c0, c1, …}] — c0 + c1 θ + ….
      if let Some(v) =
        crate::functions::polynomial_ast::algebraic_number_value(expr)
      {
        return n_eval(&v);
      }
      // Root[{f, x0}] — the transcendental root near x0.
      if name == "Root"
        && let [Expr::List(spec)] = args.as_slice()
        && let [f, x0] = spec.as_slice()
        && let Some(r) =
          crate::functions::polynomial_ast::transcendental_root_value(f, x0)
      {
        return Ok(r);
      }
      // Root[poly &, k] / Root[poly &, k, 0] — the k-th root numerically.
      if name == "Root"
        && (args.len() == 2 || args.len() == 3)
        && let Some(r) = root_n_eval(&args[0], &args[1])
      {
        return Ok(r);
      }
      // Honor NHoldAll / NHoldFirst / NHoldRest attributes (built-in or
      // user-set). When a slot is held, leave the argument literal and
      // skip the recursive N application.
      let attrs = {
        let builtin = crate::evaluator::get_builtin_attributes(name);
        let user = crate::FUNC_ATTRS
          .with(|m| m.borrow().get(name).copied().unwrap_or_default());
        let mut combined = builtin;
        combined.add(user.to_u32());
        combined
      };
      let hold_all = attrs.contains(Attributes::NHoldAll);
      let hold_first = attrs.contains(Attributes::NHoldFirst);
      let hold_rest = attrs.contains(Attributes::NHoldRest);
      // Every argument held: nothing changes, and evaluating the call again
      // would only repeat the messages it already issued (`N[ZetaZero[0]]`).
      if hold_all
        || args.is_empty()
        || (hold_first && (args.len() == 1 || hold_rest))
      {
        return Ok(expr.clone());
      }
      let new_args: Vec<Expr> = if hold_all {
        args.to_vec()
      } else {
        let mut out = Vec::with_capacity(args.len());
        for (i, a) in args.iter().enumerate() {
          let held = (i == 0 && hold_first) || (i > 0 && hold_rest);
          if held {
            out.push(a.clone());
          } else {
            out.push(n_eval(a)?);
          }
        }
        out
      };
      // Re-evaluate the function with numeric arguments
      let new_expr = Expr::FunctionCall {
        name: name.clone(),
        args: new_args.into(),
      };
      // An argument that was just reported is not evaluated again.
      let evaluated = match &new_expr {
        Expr::FunctionCall { args, .. }
          if args.iter().any(has_wrong_arg_count) =>
        {
          crate::evaluator::evaluate_function_call_ast(name, args)
        }
        _ => crate::evaluator::evaluate_expr_to_expr(&new_expr),
      };
      match evaluated {
        Ok(result) => Ok(result),
        Err(_) => Ok(new_expr),
      }
    }
    Expr::BinaryOp { op, left, right } => {
      if let Some(v) = try_eval_to_f64(expr).filter(|v| is_normal_machine(*v)) {
        return Ok(Expr::Real(v));
      }
      if let Some(r) = n_exp_of_real(
        *op == BinaryOperator::Power,
        Some(left.as_ref()),
        Some(right.as_ref()),
      ) {
        return r;
      }
      let new_right = if keeps_exact_exponent(*op, right) {
        (**right).clone()
      } else {
        n_eval(right)?
      };
      let new_expr = binop(*op, n_eval(left)?, new_right);
      // Re-evaluate to allow numeric simplification (e.g. complex powers)
      let result = match crate::evaluator::evaluate_expr_to_expr(&new_expr) {
        Ok(result) => result,
        Err(_) => new_expr,
      };
      // If the result is still a Power with complex operands, force
      // numeric evaluation via z^w = exp(w * log(z))
      if let Expr::BinaryOp {
        op: BinaryOperator::Power,
        left: ref base,
        right: ref exp,
      } = result
        && let (Some((a, b)), Some((c, d))) = (
          try_extract_complex_float(base),
          try_extract_complex_float(exp),
        )
        && (b != 0.0 || d != 0.0)
      {
        let abs_z = (a * a + b * b).sqrt();
        if abs_z > 0.0 {
          let ln_abs = abs_z.ln();
          let arg_z = b.atan2(a);
          let re_exp = c * ln_abs - d * arg_z;
          let im_exp = d * ln_abs + c * arg_z;
          let mag = re_exp.exp();
          let re = mag * im_exp.cos();
          let im = mag * im_exp.sin();
          let re = if re.abs() < 1e-15 { 0.0 } else { re };
          let im = if im.abs() < 1e-15 { 0.0 } else { im };
          if im == 0.0 {
            // Preserve complex form: re + 0.*I (matching Wolfram's convention
            // for complex power results where imaginary part is numerically zero)
            return Ok(plus2(
              Expr::Real(re),
              times2(Expr::Real(0.0), id_expr("I")),
            ));
          }
          return Ok(build_complex_float_expr(re, im));
        }
      }
      Ok(result)
    }
    // Rule: keep the pattern, apply N to the replacement
    Expr::Rule {
      pattern,
      replacement,
    } => Ok(Expr::Rule {
      pattern: pattern.clone(),
      replacement: Box::new(n_eval(replacement)?),
    }),
    // Comparison (`==`, `<`, …): N maps over the operands, so
    // `N[x == 1/3]` → `x == 0.333333`. Solve/NSolve rely on this to see
    // the inexact coefficients of `N[eqn]`.
    Expr::Comparison {
      operands,
      operators,
    } => {
      let new_operands: Result<Vec<Expr>, _> =
        operands.iter().map(n_eval).collect();
      let new_expr = Expr::Comparison {
        operands: new_operands?,
        operators: operators.clone(),
      };
      Ok(match crate::evaluator::evaluate_expr_to_expr(&new_expr) {
        Ok(result) => result,
        Err(_) => new_expr,
      })
    }
    Expr::UnaryOp {
      op: UnaryOperator::Minus,
      operand,
    } => {
      if let Some(v) = try_eval_to_f64(expr).filter(|v| is_normal_machine(*v)) {
        return Ok(Expr::Real(v));
      }
      crate::evaluator::evaluate_function_call_ast(
        "Times",
        &[Expr::Real(-1.0), n_eval(operand)?],
      )
    }
    Expr::Identifier(name) | Expr::Constant(name) if name == "I" => {
      crate::evaluator::evaluate_function_call_ast(
        "Complex",
        &[Expr::Real(0.0), Expr::Real(1.0)],
      )
    }
    Expr::Identifier(_) | Expr::Constant(_) => {
      if let Some(v) = try_eval_to_f64(expr) {
        return Ok(Expr::Real(v));
      }
      if let Some(value) = user_n_value(expr, None)? {
        return n_eval(&value);
      }
      // No built-in numeric value for this symbol — try to invoke
      // `N[expr]` so any user-installed `N[a] = 10.9` style DownValue
      // gets a chance to fire (matching Wolfram's NValues lookup).
      // Skip when no user `N` DownValues exist: the built-in dispatch for
      // `N` is `n_ast`, which would call back into `n_eval` here — an
      // infinite loop that exhausts WASM's smaller stack before the
      // RECURSION_LIMIT guard trips.
      let has_user_n_rules = crate::FUNC_DEFS
        .with(|m| m.borrow().get("N").is_some_and(|v| !v.is_empty()));
      if !has_user_n_rules {
        return Ok(expr.clone());
      }
      let original_str = expr_to_string(expr);
      let n_call_str = format!("N[{original_str}]");
      match crate::evaluator::evaluate_function_call_ast(
        "N",
        std::slice::from_ref(expr),
      ) {
        Ok(result) => {
          let result_str = expr_to_string(&result);
          if result_str == n_call_str {
            Ok(expr.clone())
          } else {
            Ok(result)
          }
        }
        Err(_) => Ok(expr.clone()),
      }
    }
    // N reaches the head of a curried call as well as its arguments:
    // `N[f[1/2][1/3]]` is `f[0.5][0.333333]`. The head keeps its own
    // attributes (`Derivative[3][f][1/2]` holds the order 3).
    // Evaluated again, so a rule for the numeric point applies
    // (`N[q''[2]]` for `q[x_?NumericQ] := …` differentiates numerically).
    Expr::CurriedCall { func, args } => {
      crate::evaluator::evaluate_expr_to_expr(&Expr::CurriedCall {
        func: Box::new(n_eval(func)?),
        args: args.iter().map(n_eval).collect::<Result<_, _>>()?,
      })
    }
    _ => {
      if let Some(v) = try_eval_to_f64(expr) {
        Ok(Expr::Real(v))
      } else {
        Ok(expr.clone())
      }
    }
  }
}

/// Convert decimal digit precision to the nominal bit-precision.
/// `astro-float` internally rounds up to 64-bit word boundaries.
/// Minimum 128 bits (2 words) to avoid precision issues with small values.
pub fn nominal_bits(precision: usize) -> usize {
  // Compute decimal precision plus ~36-bit guard, padded to the next
  // 64-bit word boundary. Mirrors Wolfram's bit budget so output digit
  // counts line up:
  //   p ≤ 8        →  64 bits  → 19 digits
  //   9 ≤ p ≤ 27   → 128 bits  → 38 digits
  //   28 ≤ p ≤ 47  → 192 bits  → 58 digits
  //   48 ≤ p ≤ 66  → 256 bits  → 77 digits
  // We keep a 128-bit minimum because astro-float's 64-bit operations
  // are unstable for some inputs (e.g. division produces convert_to_radix
  // errors).
  let base_bits = ((precision as f64 * std::f64::consts::LOG2_10).ceil()
    as usize)
    .saturating_add(36);
  let bits = base_bits.saturating_add(63) & !63;
  bits.max(128)
}

/// Number of decimal digits after the point that wolframscript shows for an
/// arbitrary-precision number `bf` of precision `precision`.
///
/// WL keeps `ceil(p·log2 10) + 33` bits below the leading bit, in 64-bit
/// limbs aligned to the binary point, and displays every decimal digit the
/// fraction limbs resolve: `floor((64k + 1)·log10 2)` digits for `k` limbs
/// (19, 38, 58, 77, …). The digit count therefore depends on the magnitude
/// as well as on the precision — `N[4/3, 9]` shows 19 fraction digits,
/// `N[1/7, 9]` 38 — and turns negative when even the units limb lies below
/// the precision: `N[10^40/7, 3]` rounds away 19 integer digits.
pub fn wl_fraction_digits(bf: &astro_float::BigFloat, precision: f64) -> i64 {
  let fraction_limbs = wl_fraction_limbs(bf, precision);
  ((64.0 * fraction_limbs as f64 + 1.0) * std::f64::consts::LOG10_2).floor()
    as i64
}

/// The number of 64-bit limbs below the binary point WL keeps for `bf` at
/// `precision` (see [`wl_fraction_digits`]).
pub(crate) fn wl_fraction_limbs(
  bf: &astro_float::BigFloat,
  precision: f64,
) -> i64 {
  // `bf` is `0.1… × 2^e` (leading mantissa bit set), so it has `e` bits
  // above the binary point.
  let int_bits = bf.exponent().map_or(0, |e| e as i64);
  // Saturating: a precision such as 4.4*^30 (`4444`4444…`) leaves i64.
  let kept_bits = ((precision.max(0.0) * std::f64::consts::LOG2_10).ceil()
    as i64)
    .saturating_add(33);
  let below = kept_bits.saturating_sub(int_bits);
  below.div_euclid(64) + i64::from(below.rem_euclid(64) != 0)
}

/// Extract an integer value from an Expr, if it is one.
fn try_as_integer(expr: &Expr) -> Option<i128> {
  match expr {
    Expr::Integer(n) => Some(*n),
    Expr::UnaryOp {
      op: UnaryOperator::Minus,
      operand,
    } => {
      if let Expr::Integer(n) = operand.as_ref() {
        Some(-n)
      } else {
        None
      }
    }
    _ => None,
  }
}

/// Compute base^n for integer n, handling negative exponents.
/// Uses BigFloat::powi for the absolute value, then inverts if needed.
pub(crate) fn bigfloat_powi(
  base: &astro_float::BigFloat,
  n: i128,
  bits: usize,
  rm: astro_float::RoundingMode,
) -> astro_float::BigFloat {
  use astro_float::BigFloat;

  if n == 0 {
    return BigFloat::from_i32(1, bits);
  }

  let abs_n = n.unsigned_abs() as usize;
  let result = base.powi(abs_n, bits, rm);

  if n < 0 {
    BigFloat::from_i32(1, bits).div(&result, bits, rm)
  } else {
    result
  }
}

/// `x` as an arbitrary-precision number of `bits` bits. astro-float reads a
/// subnormal machine number with the exponent of a normal one, which halves
/// it (`4.9*^-320 10.^310` came out as `2.45*^-10`), so one is scaled into
/// the normal range first and back exactly afterwards.
pub(crate) fn bigfloat_from_f64(x: f64, bits: usize) -> astro_float::BigFloat {
  use astro_float::{BigFloat, RoundingMode};
  if x != 0.0 && x.is_finite() && x.abs() < f64::MIN_POSITIVE {
    let scaled = BigFloat::from_f64(x * 2f64.powi(64), bits);
    let down = BigFloat::from_f64(2f64.powi(-64), bits);
    return scaled.mul(&down, bits, RoundingMode::ToEven);
  }
  BigFloat::from_f64(x, bits)
}

/// Largest decimal exponent of an arbitrary-precision result, whether it
/// was computed from arbitrary-precision input or promoted from an
/// overflowed machine real. The type itself (a 32-bit binary exponent) ends
/// near 10^646456993; results past this bound are `Overflow[]`/`Underflow[]`
/// (or a machine `Infinity`/`0.`) — wolframscript, whose `$MaxNumber` is
/// near 10^1355718576299609, still shows them as numbers.
pub const MAX_BIGFLOAT_DECIMAL_EXPONENT: f64 = 6.0e8;

/// Largest decimal exponent an overflowed machine real is promoted to.
pub const MAX_PROMOTED_DECIMAL_EXPONENT: f64 = MAX_BIGFLOAT_DECIMAL_EXPONENT;

/// Decimal exponent past which the digit string of an arbitrary-precision
/// number is kept in the compact form `d.ddd…e<exponent>` instead of being
/// written out digit by digit: a number such as `Exp[1.*^6]` would
/// otherwise carry hundreds of thousands of padding zeros through every
/// operation.
pub const COMPACT_DECIMAL_EXPONENT: i64 = 10_000;

/// The mantissa and decimal exponent of a digit string in the compact form
/// (see [`COMPACT_DECIMAL_EXPONENT`]); `None` for a written-out one.
pub fn split_compact_digits(digits: &str) -> Option<(&str, i64)> {
  let (mantissa, exponent) = digits.split_once('e')?;
  Some((mantissa, exponent.parse().ok()?))
}

/// Multiply a decimal literal by `10^exponent` by moving its decimal point,
/// keeping every digit the literal was written with.
pub fn shift_decimal_point(literal: &str, exponent: i64) -> String {
  if exponent == 0 {
    return literal.to_string();
  }
  let (sign, digits) = match literal.strip_prefix('-') {
    Some(rest) => ("-", rest),
    None => ("", literal),
  };
  let (int_part, frac_part) = digits.split_once('.').unwrap_or((digits, ""));
  let mut all: String = int_part.to_string();
  all.push_str(frac_part);
  // Where the point sits in `all` after the shift.
  let point = int_part.len() as i64 + exponent;
  let body = if point <= 0 {
    format!("0.{}{all}", "0".repeat((-point) as usize))
  } else if (point as usize) >= all.len() {
    format!("{all}{}.", "0".repeat(point as usize - all.len()))
  } else {
    let (head, tail) = all.split_at(point as usize);
    format!("{head}.{tail}")
  };
  format!("{sign}{body}")
}

/// A digit string with every decimal digit written out, whichever form it
/// is stored in. Only for code that needs the individual digits of a number
/// (its integer part, its digit list): the expansion of a compact string is
/// as long as its exponent.
pub fn plain_bigfloat_digits(digits: &str) -> std::borrow::Cow<'_, str> {
  match split_compact_digits(digits) {
    Some((mantissa, exponent)) => {
      std::borrow::Cow::Owned(shift_decimal_point(mantissa, exponent))
    }
    None => std::borrow::Cow::Borrowed(digits),
  }
}

/// The stored form of a decimal literal `mantissa × 10^exponent`: written
/// out, or compact once its magnitude passes [`COMPACT_DECIMAL_EXPONENT`].
/// `mantissa` is a plain decimal with an optional leading `-`.
pub fn bigfloat_digits_from_scientific(
  mantissa: &str,
  exponent: i64,
) -> String {
  let (sign, body) = match mantissa.strip_prefix('-') {
    Some(rest) => ("-", rest),
    None => ("", mantissa),
  };
  let (int_part, frac_part) = body.split_once('.').unwrap_or((body, ""));
  let all = format!("{int_part}{frac_part}");
  let significant = all.trim_start_matches('0');
  if significant.is_empty() {
    return shift_decimal_point(mantissa, 0);
  }
  // Exponent of the leading significant digit.
  let leading = exponent + int_part.len() as i64
    - 1
    - (all.len() - significant.len()) as i64;
  if leading.abs() <= COMPACT_DECIMAL_EXPONENT {
    return shift_decimal_point(mantissa, exponent);
  }
  let tail = significant[1..].trim_end_matches('0');
  format!("{sign}{}.{tail}e{leading}", &significant[..1])
}

/// `Overflow[]` or `Underflow[]` with its message, for a result whose decimal
/// exponent is past [`MAX_BIGFLOAT_DECIMAL_EXPONENT`].
pub fn out_of_range_result(overflow: bool) -> Expr {
  if overflow {
    crate::emit_message("General::ovfl: Overflow occurred in computation.");
    Expr::FunctionCall {
      name: "Overflow".into(),
      args: vec![].into(),
    }
  } else {
    crate::emit_message("General::unfl: Underflow occurred in computation.");
    Expr::FunctionCall {
      name: "Underflow".into(),
      args: vec![].into(),
    }
  }
}

/// `a^b` for a positive machine real `a` whose machine result overflowed:
/// WL promotes it to an arbitrary-precision number whose precision is the
/// machine precision less the digits `b·ln a` amplifies the input error by.
pub fn machine_power_out_of_range(
  a: f64,
  b: f64,
  integer_exponent: bool,
) -> Option<Result<Expr, InterpreterError>> {
  use astro_float::RoundingMode;
  if !(a > 0.0 && a.is_finite() && b.is_finite()) {
    return None;
  }
  // Past the range of the arbitrary-precision type the result stays a
  // machine overflow (`Infinity`).
  if (b * a.log10()).abs() > MAX_PROMOTED_DECIMAL_EXPONENT {
    return None;
  }
  let rm = RoundingMode::ToEven;
  // An exact integer power of a machine real keeps all but one bit of the
  // mantissa (`Precision[10.^400]` is `15.653559774527023`, 52 bits); an
  // inexact exponent loses the digits `b ln a` amplifies its error by.
  // A reciprocal is good to the whole mantissa.
  let result_prec = if integer_exponent && b == -1.0 {
    MACHINE_OVERFLOW_PRECISION
  } else if integer_exponent {
    52.0 / std::f64::consts::LOG2_10
  } else {
    MACHINE_PRECISION_DIGITS - (b * a.ln()).abs().max(1.0).log10()
  };
  // (An integer power shows more digits than those bits resolve.)
  let bits = nominal_bits(MACHINE_PRECISION_DIGITS.ceil() as usize)
    + if integer_exponent { 128 } else { 0 };
  let computed = with_astro_consts(|cc| {
    let base =
      crate::functions::math_ast::numerical::bigfloat_from_f64(a, bits);
    let exponent =
      crate::functions::math_ast::numerical::bigfloat_from_f64(b, bits);
    // An integer power is taken by repeated squaring. A non-integer one is
    // `exp(b log a)`; the logarithm is most of its cost, and the same bases
    // recur across a plot's samples (a row of a grid varies only the
    // exponent), so the latest ones are kept.
    let result = if integer_exponent {
      bigfloat_powi(&base, b as i128, bits, rm)
    } else {
      let key = a.to_bits();
      let log = RECENT_LOGS
        .with(|c| {
          c.borrow()
            .iter()
            .find(|(k, _)| *k == key)
            .map(|(_, v)| v.clone())
        })
        .unwrap_or_else(|| {
          let log = base.ln_fast(bits, rm, cc);
          RECENT_LOGS.with(|c| {
            let mut recent = c.borrow_mut();
            if recent.len() >= 64 {
              recent.remove(0);
            }
            recent.push((key, log.clone()));
          });
          log
        });
      log.mul(&exponent, bits, rm).exp_fast(bits, rm, cc)
    };
    let digits = wl_fraction_digits(&result, result_prec);
    bigfloat_to_string(&result, Some(digits), rm, cc)
      .map(|s| Expr::BigFloat(s, result_prec))
  });
  Some(computed.and_then(|r| r))
}

thread_local! {
  /// The natural logarithms of the latest machine bases raised to a
  /// non-integer power past the machine range, by their bits.
  static RECENT_LOGS: std::cell::RefCell<Vec<(u64, astro_float::BigFloat)>> =
    const { std::cell::RefCell::new(Vec::new()) };
}

thread_local! {
  /// Spare astro-float constants caches. Building one computes `e`, `pi`
  /// and `ln 2` tables, which cost far more than the arithmetic most callers
  /// need it for (every promoted machine power of a plot's samples built
  /// one), so they are reused.
  static ASTRO_CONSTS: std::cell::RefCell<Vec<astro_float::Consts>> =
    const { std::cell::RefCell::new(Vec::new()) };
}

/// An astro-float constants cache borrowed from this thread's pool and
/// returned to it on drop; a drop-in for `crate::functions::math_ast::numerical::astro_consts()` (nested uses each
/// get their own).
pub(crate) struct PooledConsts(Option<astro_float::Consts>);

impl std::ops::Deref for PooledConsts {
  type Target = astro_float::Consts;
  fn deref(&self) -> &astro_float::Consts {
    self.0.as_ref().unwrap()
  }
}

impl std::ops::DerefMut for PooledConsts {
  fn deref_mut(&mut self) -> &mut astro_float::Consts {
    self.0.as_mut().unwrap()
  }
}

impl Drop for PooledConsts {
  fn drop(&mut self) {
    if let Some(cc) = self.0.take() {
      ASTRO_CONSTS.with(|pool| pool.borrow_mut().push(cc));
    }
  }
}

/// A constants cache from the pool, or a new one when it is empty.
pub(crate) fn astro_consts() -> Result<PooledConsts, astro_float::Error> {
  let spare = ASTRO_CONSTS.with(|pool| pool.borrow_mut().pop());
  match spare {
    Some(cc) => Ok(PooledConsts(Some(cc))),
    None => astro_float::Consts::new().map(|cc| PooledConsts(Some(cc))),
  }
}

/// Run `f` with a pooled astro-float constants cache.
pub(crate) fn with_astro_consts<R>(
  f: impl FnOnce(&mut astro_float::Consts) -> R,
) -> Result<R, InterpreterError> {
  let mut cc = astro_consts()
    .map_err(|e| InterpreterError::EvaluationError(format!("{e}")))?;
  Ok(f(&mut cc))
}

/// `Exp[x]` for a precision-tagged BigFloat `x`. Computes e^x in astro-float
/// and tracks precision as `input_prec - log10(|x|)` (matching wolframscript:
/// Exp[N[1,30]] keeps precision 30, Exp[N[10,30]] drops to 29). Returns None
/// when `x` is zero (handled elsewhere) so the caller can defer.
pub fn bigfloat_exp(
  digits: &str,
  prec: f64,
) -> Option<Result<Expr, InterpreterError>> {
  use astro_float::RoundingMode;
  let x_val: f64 = digits.parse().ok()?;
  // A zero carries its accuracy, which is the result's precision:
  // `Exp[0``30]` is `1.``30.`, and below one digit it stays `0``a`.
  if x_val == 0.0 && prec <= 0.0 {
    return Some(Ok(Expr::BigFloat("0".to_string(), prec)));
  }
  // Past the representable decimal exponent the result is Overflow[] or
  // Underflow[].
  if x_val.abs() * std::f64::consts::LOG10_E > MAX_BIGFLOAT_DECIMAL_EXPONENT {
    return Some(Ok(out_of_range_result(x_val > 0.0)));
  }
  let rm = RoundingMode::ToEven;
  let bits = nominal_bits(prec.ceil() as usize);
  let mut cc = match crate::functions::math_ast::numerical::astro_consts() {
    Ok(c) => c,
    Err(e) => {
      return Some(Err(InterpreterError::EvaluationError(format!("{e}"))));
    }
  };
  let x = parse_bigfloat_digits(digits, bits, rm, &mut cc);
  let result = x.exp_fast(bits, rm, &mut cc);
  let result_prec = if x_val == 0.0 {
    prec
  } else {
    prec - x_val.abs().log10()
  };
  let digits = wl_fraction_digits(&result, result_prec);
  match bigfloat_to_string(&result, Some(digits), rm, &mut cc) {
    Ok(s) => Some(Ok(Expr::BigFloat(s, result_prec))),
    Err(e) => Some(Err(e)),
  }
}

/// `Log[x]` (natural log) for a precision-tagged BigFloat `x > 0`. Computes
/// ln(x) in astro-float and tracks precision as `input_prec + log10(|ln x|)`
/// (matching wolframscript: Log[N[2,30]] has precision 30 + log10(ln 2)).
/// `Log[1.`p]` is the zero `0``p`, and a negative `x` gives
/// `Log[-x] + I Pi`. Returns None for `x == 0`.
pub fn bigfloat_log(
  digits: &str,
  prec: f64,
) -> Option<Result<Expr, InterpreterError>> {
  use astro_float::RoundingMode;
  let x_val: f64 = digits.parse().ok()?;
  // Sign and zero-ness come from the digits themselves: a value past the
  // machine range (`0.000…0333` with 330 zeros) reads as `0.` or `inf` as
  // an f64, which must not be mistaken for zero.
  let mantissa =
    split_compact_digits(digits).map_or(digits, |(mantissa, _)| mantissa);
  let is_zero = !mantissa.bytes().any(|b| (b'1'..=b'9').contains(&b));
  // Exactly ±1 (`1.0000000000000000001` would read as `1.` as an f64).
  let is_unit = {
    let abs = digits.strip_prefix('-').unwrap_or(digits);
    abs.strip_prefix('1').is_some_and(|rest| {
      rest
        .strip_prefix('.')
        .map_or(rest.is_empty(), |frac| frac.bytes().all(|b| b == b'0'))
    })
  };
  // Log[-x] = Log[x] + I Pi. The real part has accuracy `prec`; Pi joins
  // it as an exact term numericized at that accuracy plus $MachinePrecision
  // + Log10[2], as in any arbitrary-precision sum (wolframscript:
  // `Log[-2.5`20]` has an imaginary part of precision 36.75).
  if let Some(abs_digits) = digits.strip_prefix('-')
    && !is_zero
  {
    let im_prec = prec
      + MACHINE_PRECISION_DIGITS
      + 2f64.log10()
      + std::f64::consts::PI.log10();
    let rm = RoundingMode::ToEven;
    let bits = nominal_bits(im_prec.ceil() as usize) + 64;
    let mut cc = crate::functions::math_ast::numerical::astro_consts().ok()?;
    let limbs = wl_fraction_limbs(&cc.pi(bits, rm), im_prec);
    let pi = cc.pi(bits, rm).round(64 * limbs.max(0) as usize, rm);
    let pi_digits = wl_fraction_digits(&pi, im_prec);
    let im_term = match bigfloat_to_string(&pi, Some(pi_digits), rm, &mut cc) {
      Ok(s) => times(vec![Expr::BigFloat(s, im_prec), id_expr("I")]),
      Err(e) => return Some(Err(e)),
    };
    if is_unit {
      return Some(Ok(plus(vec![
        Expr::BigFloat("0".to_string(), prec),
        im_term,
      ])));
    }
    return Some(
      bigfloat_log(abs_digits, prec)?.map(|re| plus(vec![re, im_term])),
    );
  }
  if is_zero {
    return None;
  }
  // Log[1.`p] is a zero known to accuracy p (wolframscript: `0``p`).
  if is_unit {
    return Some(Ok(Expr::BigFloat("0".to_string(), prec)));
  }
  let rm = RoundingMode::ToEven;
  let bits = nominal_bits(prec.ceil() as usize);
  let mut cc = match crate::functions::math_ast::numerical::astro_consts() {
    Ok(c) => c,
    Err(e) => {
      return Some(Err(InterpreterError::EvaluationError(format!("{e}"))));
    }
  };
  let x = parse_bigfloat_digits(digits, bits, rm, &mut cc);
  let result = x.ln_fast(bits, rm, &mut cc);
  // ln x itself, not ln of x read as a machine number: x may lie past the
  // machine range (1.*^308 * 10. is 1.*^309), where that reads as Infinity.
  let ln_val: f64 = bigfloat_to_string(&result, Some(17), rm, &mut cc)
    .ok()
    .and_then(|s| s.replace("*^", "e").parse().ok())
    .unwrap_or_else(|| x_val.ln());
  if !ln_val.is_finite() {
    return None;
  }
  let result_prec = prec + ln_val.abs().log10();
  let digits = wl_fraction_digits(&result, result_prec);
  match bigfloat_to_string(&result, Some(digits), rm, &mut cc) {
    Ok(s) => Some(Ok(Expr::BigFloat(s, result_prec))),
    Err(e) => Some(Err(e)),
  }
}

/// Arbitrary-precision `PolyGamma[n, z]` for an integer order `n ≥ 0` and a
/// real `z` that is not a pole, accurate to about `bits` bits.
///
/// Shifts `z` up to `x = z + m ≥ N` with `ψ⁽ⁿ⁾(z) = ψ⁽ⁿ⁾(z + m) +
/// (-1)ⁿ⁺¹ n! Σ 1/(z + k)ⁿ⁺¹` and sums the asymptotic series there:
/// `ψ(x) ~ ln x − 1/(2x) − Σ B₂ₖ/(2k x²ᵏ)` and, for `n ≥ 1`,
/// `ψ⁽ⁿ⁾(x) ~ (-1)ⁿ⁺¹ [(n−1)!/xⁿ + n!/(2xⁿ⁺¹) + Σ B₂ₖ (2k+n−1)!/((2k)! x²ᵏ⁺ⁿ)]`.
/// Returns `None` at a pole and for `z` so negative that the shift would
/// take too long.
pub fn polygamma_bigfloat(
  n: usize,
  z: &astro_float::BigFloat,
  bits: usize,
  rm: astro_float::RoundingMode,
  cc: &mut astro_float::Consts,
) -> Option<astro_float::BigFloat> {
  use astro_float::BigFloat;
  let z_f64 = bigfloat_to_f64_approx(z)?;
  if !z_f64.is_finite() {
    return None;
  }
  // Far left of the origin the upward shift would take too many steps;
  // reflect ψ(z) = ψ(1 − z) − π cot(πz) instead (higher orders would need
  // the n-th derivative of the cotangent).
  if z_f64 < -1.0e3 {
    if n != 0 || z.fract().is_zero() {
      return None;
    }
    let wp = bits + 64;
    let one = BigFloat::from_i32(1, wp);
    let pi_z = cc.pi(wp, rm).mul(z, wp, rm);
    let cot = pi_z.cos(wp, rm, cc).div(&pi_z.sin(wp, rm, cc), wp, rm);
    let reflected = polygamma_bigfloat(0, &one.sub(z, wp, rm), wp, rm, cc)?;
    let mut r = reflected.sub(&cc.pi(wp, rm).mul(&cot, wp, rm), wp, rm);
    r.set_precision(bits, rm).ok()?;
    return Some(r);
  }
  // Guard bits absorb the cancellation between the shift sum and the
  // asymptotic value (ψ's roots, the large terms next to a pole).
  let wp = bits + 64;
  let one = BigFloat::from_i32(1, wp);
  let shift_target = asymptotic_shift(wp) + n;

  // A non-positive integer is a pole.
  if z_f64 <= 0.0 {
    let frac = z.fract();
    if frac.is_zero() {
      return None;
    }
  }

  let int = |k: usize| BigFloat::from_u64(k as u64, wp);
  let factorial =
    |k: usize| (2..=k).fold(one.clone(), |f, j| f.mul(&int(j), wp, rm));
  let half = crate::functions::math_ast::numerical::bigfloat_from_f64(0.5, wp);

  // Σ 1/(z+k)ⁿ⁺¹ kept as one fraction, so the loop only multiplies.
  let mut x = z.clone();
  let mut shift_num = BigFloat::from_i32(0, wp);
  let mut shift_den = one.clone();
  let target = int(shift_target);
  while x.cmp(&target).is_some_and(|o| o < 0) {
    let p = bigfloat_powi(&x, (n + 1) as i128, wp, rm);
    shift_num = shift_num.mul(&p, wp, rm).add(&shift_den, wp, rm);
    shift_den = shift_den.mul(&p, wp, rm);
    x = x.add(&one, wp, rm);
  }
  let shift_sum = shift_num.div(&shift_den, wp, rm);

  let inv_x = one.div(&x, wp, rm);
  let inv_x2 = inv_x.mul(&inv_x, wp, rm);
  // Leading terms and the power x^-(2k+n) of the first Bernoulli term.
  let (mut asym, mut x_pow) = if n == 0 {
    let lead =
      ln_above_integer(&x, wp, rm, cc).sub(&inv_x.mul(&half, wp, rm), wp, rm);
    (lead, inv_x2.clone())
  } else {
    let x_n = bigfloat_powi(&inv_x, n as i128, wp, rm);
    let lead = factorial(n - 1).mul(&x_n, wp, rm).add(
      &factorial(n)
        .mul(&x_n, wp, rm)
        .mul(&inv_x, wp, rm)
        .mul(&half, wp, rm),
      wp,
      rm,
    );
    (lead, x_n.mul(&inv_x2, wp, rm))
  };
  let eps_exp = asym.exponent().unwrap_or(0) as i64 - wp as i64;
  let mut prev_mag = i64::MAX;
  for k in 1..=(4 * wp) {
    // Coefficient B₂ₖ/(2k) for ψ, B₂ₖ (2k+n−1)!/(2k)! = B₂ₖ/(2k) ·
    // (2k)(2k+1)…(2k+n−1) otherwise.
    let coeff = (0..n).fold(bernoulli_over_index(k, wp, rm, cc), |c, j| {
      c.mul(&int(2 * k + j), wp, rm)
    });
    let term = coeff.mul(&x_pow, wp, rm);
    let mag = term.exponent().map_or(i64::MIN, |e| e as i64);
    // The series is asymptotic: stop once the terms are negligible, or
    // once they start growing again.
    if mag < eps_exp || mag > prev_mag {
      break;
    }
    prev_mag = mag;
    asym = if n == 0 {
      asym.sub(&term, wp, rm)
    } else {
      asym.add(&term, wp, rm)
    };
    x_pow = x_pow.mul(&inv_x2, wp, rm);
  }

  // ψ⁽ⁿ⁾(z) = (-1)ⁿ⁺¹ [inner(x) + n! Σ 1/(z+k)ⁿ⁺¹], with inner(x) = -ψ(x)
  // for n = 0.
  let result = if n == 0 {
    asym.sub(&shift_sum, wp, rm)
  } else {
    let total = asym.add(&factorial(n).mul(&shift_sum, wp, rm), wp, rm);
    if n.is_multiple_of(2) {
      total.neg()
    } else {
      total
    }
  };
  let mut result = result;
  result.set_precision(bits, rm).ok()?;
  Some(result)
}

/// How far up to shift the argument of an asymptotic (Bernoulli) series so
/// that it reaches `wp` bits: its smallest term is about `e^(-2πx)`, and the
/// shifted argument must stay ≥ 16 for [`ln_above_integer`].
fn asymptotic_shift(wp: usize) -> usize {
  ((wp as f64 * std::f64::consts::LN_2 / std::f64::consts::TAU).ceil() as usize
    + 4)
    .max(16)
}

/// Arbitrary-precision `Zeta[s, a]` (`signed = false`) or
/// `HurwitzZeta[s, a]` (`signed = true`) for real `s ≠ 1`, accurate to about
/// `bits` bits. The two differ only in the terms with `k + a < 0`:
/// `Zeta` sums `((k + a)²)^(-s/2)`, `HurwitzZeta` `(k + a)^(-s)` (complex
/// unless `s` is an integer, which gives `None`). A term with `k + a = 0` is
/// left out. `Zeta[s] = Zeta[s, 1]`.
///
/// Euler–Maclaurin at `x = a + N`: `Σₖ₌₀ᴺ⁻¹ (a + k)^(-s) + x^(1−s)/(s − 1) +
/// x^(-s)/2 + Σⱼ B₂ⱼ/(2j)! · s(s+1)…(s+2j−2) · x^(1−s−2j)`.
pub fn hurwitz_zeta_bigfloat(
  s: &astro_float::BigFloat,
  a: &astro_float::BigFloat,
  signed: bool,
  bits: usize,
  rm: astro_float::RoundingMode,
  cc: &mut astro_float::Consts,
) -> Option<astro_float::BigFloat> {
  use astro_float::BigFloat;
  let s_f64 = bigfloat_to_f64_approx(s)?;
  let a_f64 = bigfloat_to_f64_approx(a)?;
  if !s_f64.is_finite() || !a_f64.is_finite() || a_f64 < -1.0e5 {
    return None;
  }
  let wp = bits + 64;
  let one = BigFloat::from_i32(1, wp);
  if s.sub(&one, wp, rm).is_zero() {
    return None;
  }
  let neg_s = s.neg();
  // A huge exponent leaves the first terms only: (a + k)^-s falls below
  // a^-s 2^-wp within a few k. Summed directly, through Exp[-s Log[x]].
  if s_f64 > 4.0 * wp as f64 && a_f64 > 0.0 {
    let mut sum = BigFloat::from_i32(0, wp);
    let mut x = a.clone();
    let first = neg_s
      .mul(&ln_above_integer(&x, wp, rm, cc), wp, rm)
      .exp_fast(wp, rm, cc);
    for _ in 0..64 {
      let term = neg_s
        .mul(&ln_above_integer(&x, wp, rm, cc), wp, rm)
        .exp_fast(wp, rm, cc);
      if term.is_zero()
        || (!first.is_zero()
          && bf_exponent(&first) - bf_exponent(&term) > wp as i64)
      {
        break;
      }
      sum = sum.add(&term, wp, rm);
      x = x.add(&one, wp, rm);
    }
    return Some(sum);
  }
  let s_int = s.fract().is_zero().then_some(s_f64 as i128);
  // x^(-s), exact repeated multiplication for an integer `s`.
  let pow_neg_s = |x: &BigFloat, cc: &mut astro_float::Consts| match s_int {
    Some(n) => bigfloat_powi(x, -n, wp, rm),
    None if x.is_positive() => neg_s
      .mul(&ln_above_integer(x, wp, rm, cc), wp, rm)
      .exp_fast(wp, rm, cc),
    None => x.pow_fast(&neg_s, wp, rm, cc),
  };

  let target = BigFloat::from_u64(
    (asymptotic_shift(wp) as f64 + s_f64.abs()).ceil() as u64,
    wp,
  );
  let mut sum = BigFloat::from_i32(0, wp);
  let mut x = a.clone();
  while x.cmp(&target).is_some_and(|o| o < 0) {
    if !x.is_zero() {
      let term = match (x.is_negative(), signed, s_int) {
        (false, _, _) => pow_neg_s(&x, cc),
        (true, false, _) => pow_neg_s(&x.abs(), cc),
        (true, true, Some(_)) => pow_neg_s(&x, cc),
        (true, true, None) => return None,
      };
      sum = sum.add(&term, wp, rm);
    }
    x = x.add(&one, wp, rm);
  }

  let x_neg_s = pow_neg_s(&x, cc);
  let s_minus_1 = s.sub(&one, wp, rm);
  sum = sum
    .add(&x_neg_s.mul(&x, wp, rm).div(&s_minus_1, wp, rm), wp, rm)
    .add(
      &x_neg_s.mul(
        &crate::functions::math_ast::numerical::bigfloat_from_f64(0.5, wp),
        wp,
        rm,
      ),
      wp,
      rm,
    );

  let inv_x = one.div(&x, wp, rm);
  let inv_x2 = inv_x.mul(&inv_x, wp, rm);
  // T_j = s(s+1)…(s+2j−2)/(2j−1)! · x^(1−s−2j); T_1 = s x^(-s-1).
  let mut t = s.mul(&x_neg_s, wp, rm).mul(&inv_x, wp, rm);
  let eps_exp = sum.exponent().unwrap_or(0) as i64 - wp as i64;
  let mut prev_mag = i64::MAX;
  for j in 1..=(4 * wp) {
    if t.is_zero() {
      break;
    }
    // B₂ⱼ/(2j)! · (s)₂ⱼ₋₁ x^(1−s−2j) = B₂ⱼ/(2j) · T_j.
    let term = bernoulli_over_index(j, wp, rm, cc).mul(&t, wp, rm);
    let mag = term.exponent().map_or(i64::MIN, |e| e as i64);
    if mag < eps_exp || mag > prev_mag {
      break;
    }
    prev_mag = mag;
    sum = sum.add(&term, wp, rm);
    let twoj = (2 * j) as i64;
    let rise = s.add(&BigFloat::from_i64(twoj - 1, wp), wp, rm).mul(
      &s.add(&BigFloat::from_i64(twoj, wp), wp, rm),
      wp,
      rm,
    );
    t = t.mul(&rise, wp, rm).mul(&inv_x2, wp, rm).div(
      &BigFloat::from_i64(twoj * (twoj + 1), wp),
      wp,
      rm,
    );
  }
  sum.set_precision(bits, rm).ok()?;
  Some(sum)
}

/// `HarmonicNumber[x, r]` for real `x > -1` and real `r`, to `bits` bits:
/// `ψ(x + 1) + γ` at `r = 1`, else `ζ(r) − ζ(r, x + 1)`, with guard bits
/// grown past the cancellation of the difference.
pub(crate) fn harmonic_number_bigfloat(
  x: &astro_float::BigFloat,
  r: &astro_float::BigFloat,
  bits: usize,
  rm: astro_float::RoundingMode,
  cc: &mut astro_float::Consts,
) -> Option<astro_float::BigFloat> {
  use astro_float::BigFloat;
  let exp = |b: &BigFloat| {
    if b.is_zero() {
      i64::MIN / 4
    } else {
      i64::from(b.exponent().unwrap_or(0))
    }
  };
  if x.cmp(&BigFloat::from_i32(-1, bits))? <= 0 {
    return None;
  }
  let mut guard = 64;
  loop {
    let wp = bits + guard;
    let one = BigFloat::from_i32(1, wp);
    let x1 = x.add(&one, wp, rm);
    let (a, b) = if r.sub(&one, wp, rm).is_zero() {
      (
        polygamma_bigfloat(0, &x1, wp, rm, cc)?,
        polygamma_bigfloat(0, &one, wp, rm, cc)?,
      )
    } else {
      (
        hurwitz_zeta_bigfloat(r, &one, false, wp, rm, cc)?,
        hurwitz_zeta_bigfloat(r, &x1, false, wp, rm, cc)?,
      )
    };
    let diff = a.sub(&b, wp, rm);
    let lost = (exp(&a).max(exp(&b)) - exp(&diff)).max(0) as usize;
    if lost + 16 <= guard || guard > 16 * bits + 4096 {
      return Some(diff.round(bits, rm));
    }
    guard = lost + 64;
  }
}

/// `expr` (a function call with real arguments) as a machine number,
/// computed at 128 bits through the arbitrary-precision path and rounded
/// once; `None` when that path has no value for it.
pub(crate) fn machine_function_value(expr: &Expr) -> Option<f64> {
  let rm = astro_float::RoundingMode::ToEven;
  let v = with_thread_consts(|cc| expr_to_bigfloat(expr, 128, rm, cc).ok())?;
  bigfloat_to_f64_approx(&v).filter(|v| v.is_finite())
}

/// The order of `PolyGamma[n, z]` as a non-negative integer — also from an
/// integral `Real`/`BigFloat`, which is what `N` turns the order into.
pub fn polygamma_order(n: &Expr) -> Option<usize> {
  match n {
    Expr::Integer(k) if *k >= 0 => usize::try_from(*k).ok(),
    Expr::Real(f) if *f >= 0.0 && f.fract() == 0.0 && *f < 1.0e6 => {
      Some(*f as usize)
    }
    Expr::BigFloat(digits, _) => {
      let f: f64 = digits.parse().ok()?;
      (f >= 0.0 && f.fract() == 0.0 && f < 1.0e6).then_some(f as usize)
    }
    _ => None,
  }
}

/// Runs `f` with this thread's cached astro-float constants, which the
/// machine-precision wrappers around the BigFloat special functions share
/// instead of rebuilding them on every call.
pub(crate) fn with_thread_consts<T>(
  f: impl FnOnce(&mut astro_float::Consts) -> Option<T>,
) -> Option<T> {
  thread_local! {
    static CONSTS: std::cell::RefCell<Option<astro_float::Consts>> =
      const { std::cell::RefCell::new(None) };
  }
  CONSTS.with(|slot| {
    let mut slot = slot.borrow_mut();
    if slot.is_none() {
      *slot = Some(astro_float::Consts::new().ok()?);
    }
    f(slot.as_mut()?)
  })
}

/// Machine `PolyGamma[n, x]`, rounded from a 64-bit result (worked out with
/// 64 guard bits) so it is accurate to the last bit (the f64 recurrence-plus-series loses up to ~40
/// ulps to cancellation). `None` at a pole.
pub fn polygamma_f64(n: usize, x: f64) -> Option<f64> {
  use astro_float::RoundingMode;
  with_thread_consts(|cc| {
    let z = crate::functions::math_ast::numerical::bigfloat_from_f64(x, 64);
    let r = polygamma_bigfloat(n, &z, 64, RoundingMode::ToEven, cc)?;
    bigfloat_to_f64_approx(&r)
  })
}

/// `ln x` for `x > 0`, as `ln N + 2 atanh(δ/(2N + δ))` with `N = ⌊x⌋ ≥ 16`
/// and `δ = x − N` (a smaller `x` is first scaled by an exact power of two):
/// `ln N` is cached and the atanh series needs only multiplications, which
/// makes it several times faster than a general `BigFloat::ln` for the
/// series arguments of PolyGamma and Zeta.
pub(crate) fn ln_above_integer(
  x: &astro_float::BigFloat,
  bits: usize,
  rm: astro_float::RoundingMode,
  cc: &mut astro_float::Consts,
) -> astro_float::BigFloat {
  use astro_float::BigFloat;
  thread_local! {
    static LN_CACHE: std::cell::RefCell<std::collections::HashMap<(usize, u64), BigFloat>> =
      std::cell::RefCell::new(std::collections::HashMap::new());
    static ODD_RECIPROCALS: std::cell::RefCell<std::collections::HashMap<usize, Vec<BigFloat>>> =
      std::cell::RefCell::new(std::collections::HashMap::new());
  }
  let n = match bigfloat_to_f64_approx(x) {
    Some(v) if (16.0..1.0e6).contains(&v) => v.floor() as u64,
    // Scale by an exact power of two into [16, 32): ln x = ln(2ᵏ x) − k ln 2.
    Some(v) if v > 0.0 && v.is_finite() => {
      let k = 4 - v.log2().floor() as i64;
      let mut scaled = x.clone();
      scaled
        .set_exponent(x.exponent().unwrap_or(0) + k as astro_float::Exponent);
      if bigfloat_to_f64_approx(&scaled)
        .is_none_or(|w| !(16.0..32.0).contains(&w))
      {
        return x.ln_fast(bits, rm, cc);
      }
      let ln2 = cc.ln_2(bits, rm);
      return ln_above_integer(&scaled, bits, rm, cc).sub(
        &ln2.mul(&BigFloat::from_i64(k, bits), bits, rm),
        bits,
        rm,
      );
    }
    _ => return x.ln_fast(bits, rm, cc),
  };
  let n_bf = BigFloat::from_u64(n, bits);
  let ln_n = LN_CACHE.with(|cache| {
    cache
      .borrow_mut()
      .entry((bits, n))
      .or_insert_with(|| n_bf.ln_fast(bits, rm, cc))
      .clone()
  });
  let delta = x.sub(&n_bf, bits, rm);
  if delta.is_zero() {
    return ln_n;
  }
  // u = δ/(2N + δ) < 1/33, so each term gains more than 10 bits.
  let u = delta.div(&n_bf.add(&n_bf, bits, rm).add(&delta, bits, rm), bits, rm);
  let u2 = u.mul(&u, bits, rm);
  let terms = bits / 10 + 2;
  let atanh = ODD_RECIPROCALS.with(|cache| {
    let mut cache = cache.borrow_mut();
    let recips = cache.entry(bits).or_default();
    while recips.len() < terms {
      let k = recips.len() as i32;
      let one = BigFloat::from_i32(1, bits);
      recips.push(one.div(&BigFloat::from_i32(2 * k + 1, bits), bits, rm));
    }
    // Horner: u (1 + u²/3 + u⁴/5 + …)
    let mut sum = BigFloat::from_i32(0, bits);
    for r in recips[..terms].iter().rev() {
      sum = sum.mul(&u2, bits, rm).add(r, bits, rm);
    }
    sum.mul(&u, bits, rm)
  });
  ln_n.add(&atanh.add(&atanh, bits, rm), bits, rm)
}

/// Machine `Zeta[s, a]`/`HurwitzZeta[s, a]` (see [`hurwitz_zeta_bigfloat`])
/// rounded from a 64-bit result, accurate to the last bit where the f64
/// Euler–Maclaurin sum loses digits — badly so for negative `s`, whose
/// terms grow and cancel. `None` at a pole or for a complex value.
pub fn hurwitz_zeta_f64(s: f64, a: f64, signed: bool) -> Option<f64> {
  use astro_float::RoundingMode;
  with_thread_consts(|cc| {
    let (sb, ab) = (
      crate::functions::math_ast::numerical::bigfloat_from_f64(s, 64),
      crate::functions::math_ast::numerical::bigfloat_from_f64(a, 64),
    );
    let r =
      hurwitz_zeta_bigfloat(&sb, &ab, signed, 64, RoundingMode::ToEven, cc)?;
    bigfloat_to_f64_approx(&r)
  })
}

/// B₂ₖ/(2k) as a BigFloat of `bits` bits, cached per precision. A value
/// cached at a higher precision is rounded down rather than rederived from
/// the exact rational, so callers stepping through many precisions (each
/// term of a series to its own accuracy) pay for each B₂ₖ only once.
fn bernoulli_over_index(
  k: usize,
  bits: usize,
  rm: astro_float::RoundingMode,
  cc: &mut astro_float::Consts,
) -> astro_float::BigFloat {
  use astro_float::BigFloat;
  thread_local! {
    static CACHE: std::cell::RefCell<std::collections::HashMap<usize, Vec<BigFloat>>> =
      std::cell::RefCell::new(std::collections::HashMap::new());
  }
  CACHE.with(|cache| {
    let mut cache = cache.borrow_mut();
    if cache.get(&bits).is_none_or(|values| values.len() <= k)
      && let Some(mut v) = cache
        .iter()
        .filter(|(b, values)| **b > bits && values.len() > k)
        .min_by_key(|(b, _)| **b)
        .map(|(_, values)| values[k].clone())
      && v.set_precision(bits, rm).is_ok()
    {
      return v;
    }
    let values = cache.entry(bits).or_default();
    while values.len() <= k {
      // Index 0 is an unused placeholder, so that index k holds B₂ₖ/(2k).
      let k = values.len();
      if k == 0 {
        values.push(BigFloat::from_i32(0, bits));
        continue;
      }
      let (num, den) = crate::functions::math_ast::bernoulli_big(2 * k);
      let den = den * num_bigint::BigInt::from(2 * k);
      let parse = |v: &num_bigint::BigInt, cc: &mut astro_float::Consts| {
        BigFloat::parse(&v.to_string(), astro_float::Radix::Dec, bits, rm, cc)
      };
      let b = parse(&num, cc).div(&parse(&den, cc), bits, rm);
      values.push(b);
    }
    values[k].clone()
  })
}

/// A BigFloat's value rounded to the nearest `f64` (normal range only).
pub(crate) fn bigfloat_to_f64_approx(
  bf: &astro_float::BigFloat,
) -> Option<f64> {
  if bf.is_zero() {
    return Some(0.0);
  }
  let (words, _, sign, exp, _) = bf.as_raw_parts()?;
  // The mantissa is 0.1… in little-endian words (32 or 64 bits wide,
  // depending on the target). Collect its leading 64 bits into `top`; any set
  // bit below them only matters as a sticky bit for round-to-nearest of the
  // u64 → f64 conversion.
  let per_top = (64 / usize::BITS) as usize;
  let used = per_top.min(words.len());
  if used == 0 {
    return None;
  }
  let split = words.len() - used;
  let mut top: u64 = 0;
  for &w in words[split..].iter().rev() {
    // `w` is already a u64 on 64-bit targets but a u32 on wasm32.
    #[allow(clippy::unnecessary_cast)]
    let word = w as u64;
    top = (top << (usize::BITS % 64)) | word;
  }
  top <<= 64 - used as u32 * usize::BITS;
  let sticky = u64::from(words[..split].iter().any(|&w| w != 0));
  // Scale into [1/2, 1) first and apply 2^exp in two halves, so neither
  // factor over- or underflows for a result near the ends of f64's range.
  let half_exp = exp / 2;
  let v = (top | sticky) as f64
    * 2f64.powi(-64)
    * 2f64.powi(half_exp)
    * 2f64.powi(exp - half_exp);
  Some(if sign == astro_float::Sign::Neg {
    -v
  } else {
    v
  })
}

/// Arbitrary-precision Gamma via Spouge's approximation.
///
/// `Γ(z+1) = (z+a)^(z+1/2) · e^{−(z+a)} · (c₀ + Σ_{k=1}^{a−1} c_k/(z+k))`
///
/// with `c_0 = √(2π)` and `c_k = (-1)^(k-1)/(k-1)! · (a-k)^(k-1/2) · e^(a-k)`.
/// The relative error is below `(2π)^{−a}`, which fixes `a` from the
/// requested bits. The `c_k` alternate with magnitudes up to about `e^a`, so
/// the sum is formed with `a·log₂e` guard bits; the coefficients depend only
/// on the precision and are cached. We shift the input by 1 (so the formula
/// receives `z = input - 1`) and reflect to positive arguments via the
/// reflection identity when `Re(z) < 1/2`.
pub(crate) fn gamma_bigfloat(
  z_in: &astro_float::BigFloat,
  bits: usize,
  rm: astro_float::RoundingMode,
  cc: &mut astro_float::Consts,
) -> astro_float::BigFloat {
  use astro_float::BigFloat;

  // (2π)^(−a) = 2^(−2.65 a) must clear the requested bits.
  let a_int: i64 = (((bits + 8) as f64 / 2.65).ceil() as i64 + 2).max(8);
  let w = bits + (a_int as f64 * std::f64::consts::LOG2_E).ceil() as usize + 8;

  // Reflection: for z < 1/2 use Γ(z) = π / (sin(π·z) · Γ(1−z)).
  let half = crate::functions::math_ast::numerical::bigfloat_from_f64(0.5, w);
  if z_in.cmp(&half).is_some_and(|o| o < 0) {
    let pi = cc.pi(w, rm);
    let one_minus_z = BigFloat::from_i32(1, w).sub(z_in, w, rm);
    let sin_piz = pi.mul(z_in, w, rm).sin(w, rm, cc);
    let gamma_1mz = gamma_bigfloat(&one_minus_z, w, rm, cc);
    return pi.div(&sin_piz.mul(&gamma_1mz, w, rm), bits, rm);
  }

  thread_local! {
    static COEFFS: std::cell::RefCell<std::collections::HashMap<usize, std::rc::Rc<Vec<BigFloat>>>> =
      std::cell::RefCell::new(std::collections::HashMap::new());
  }
  let coeffs = if let Some(c) = COEFFS.with(|c| c.borrow().get(&w).cloned()) {
    c
  } else {
    // c_0 = √(2π), c_k = (-1)^(k-1)/(k-1)! · (a-k)^(k-1/2) · e^(a-k).
    let two_pi = cc.pi(w, rm).mul(&BigFloat::from_i32(2, w), w, rm);
    let mut c = vec![two_pi.sqrt(w, rm)];
    let mut factorial = BigFloat::from_i32(1, w); // (k-1)!
    for k in 1..a_int {
      if k > 1 {
        factorial = factorial.mul(&BigFloat::from_i64(k - 1, w), w, rm);
      }
      let a_minus_k = BigFloat::from_i64(a_int - k, w);
      let half_offset = BigFloat::from_i64(k - 1, w).add(&half, w, rm);
      let c_k = a_minus_k
        .pow_fast(&half_offset, w, rm, cc)
        .mul(&a_minus_k.exp_fast(w, rm, cc), w, rm)
        .div(&factorial, w, rm);
      c.push(if k % 2 == 0 { c_k.neg() } else { c_k });
    }
    let c = std::rc::Rc::new(c);
    COEFFS.with(|m| m.borrow_mut().insert(w, c.clone()));
    c
  };

  // Work with z = z_in - 1 so the formula computes Γ(z+1) = Γ(z_in).
  let z = z_in.sub(&BigFloat::from_i32(1, w), w, rm);
  let z_plus_a = z.add(&BigFloat::from_i64(a_int, w), w, rm);
  // (z+a)^(z+½) e^(−(z+a)) as one exponential.
  let outer = ln_above_integer(&z_plus_a, w, rm, cc)
    .mul(&z.add(&half, w, rm), w, rm)
    .sub(&z_plus_a, w, rm)
    .exp_fast(w, rm, cc);
  // Σ c_k/(z+k) as a single fraction num/den: software division is far
  // slower than multiplication, so divide once at the end.
  let mut num = BigFloat::from_i32(0, w);
  let mut den = BigFloat::from_i32(1, w);
  for (k, c_k) in coeffs.iter().enumerate().skip(1) {
    let z_plus_k = z.add(&BigFloat::from_i64(k as i64, w), w, rm);
    num = num.mul(&z_plus_k, w, rm).add(&c_k.mul(&den, w, rm), w, rm);
    den = den.mul(&z_plus_k, w, rm);
  }
  let sum = coeffs[0].add(&num.div(&den, w, rm), w, rm);
  outer.mul(&sum, bits, rm)
}

/// The value of a stored digit string (written out or compact, see
/// [`COMPACT_DECIMAL_EXPONENT`]) as a number of `bits` bits. A compact
/// string is scaled by its power of ten with guard bits, so the result is
/// as close to the decimal value as a written-out string would give.
pub fn parse_bigfloat_digits(
  digits: &str,
  bits: usize,
  rm: astro_float::RoundingMode,
  cc: &mut astro_float::Consts,
) -> astro_float::BigFloat {
  use astro_float::{BigFloat, Radix};
  let Some((mantissa, exponent)) = split_compact_digits(digits) else {
    return BigFloat::parse(digits, Radix::Dec, bits, rm, cc);
  };
  let work_bits = bits + 128;
  let mantissa = BigFloat::parse(mantissa, Radix::Dec, work_bits, rm, cc);
  let power = BigFloat::from_i32(10, work_bits).powi(
    exponent.unsigned_abs() as usize,
    work_bits,
    rm,
  );
  if exponent >= 0 {
    mantissa.mul(&power, bits, rm)
  } else {
    mantissa.div(&power, bits, rm)
  }
}

/// The decimal digits of `bf` as `(sign, digits, exponent)`, the value
/// being `0.d₁d₂… × 10^exponent`.
///
/// astro-float converts in time proportional to the exponent, so a number
/// far outside the machine range is first scaled by a power of ten into
/// the units range (with guard bits to absorb the scaling error) and only
/// the digits its own mantissa resolves are kept.
fn bigfloat_decimal_digits(
  bf: &astro_float::BigFloat,
  rm: astro_float::RoundingMode,
  cc: &mut astro_float::Consts,
) -> Result<(astro_float::Sign, Vec<u8>, i64), InterpreterError> {
  use astro_float::{BigFloat, Radix};
  let format_error = |e: astro_float::Error| {
    InterpreterError::EvaluationError(format!("N: format error: {e}"))
  };
  let binary_exponent = bf.exponent().map_or(0, i64::from);
  let shift =
    ((binary_exponent - 1) as f64 * std::f64::consts::LOG10_2).floor() as i64;
  if shift.abs() <= COMPACT_DECIMAL_EXPONENT / 2 {
    let (sign, digits, exponent) = bf
      .convert_to_radix(Radix::Dec, rm, cc)
      .map_err(format_error)?;
    return Ok((sign, digits, i64::from(exponent)));
  }
  let mantissa_bits = bf.mantissa_max_bit_len().unwrap_or(64);
  let work_bits = mantissa_bits + 128;
  let power = BigFloat::from_i32(10, work_bits).powi(
    shift.unsigned_abs() as usize,
    work_bits,
    rm,
  );
  let scaled = if shift > 0 {
    bf.div(&power, work_bits, rm)
  } else {
    bf.mul(&power, work_bits, rm)
  };
  let (sign, mut digits, exponent) = scaled
    .convert_to_radix(Radix::Dec, rm, cc)
    .map_err(format_error)?;
  let mut exponent = i64::from(exponent) + shift;
  // Round to the digits the mantissa resolves; the rest is binary noise.
  let resolved = ((mantissa_bits as f64 * std::f64::consts::LOG10_2).floor()
    as usize)
    .max(1);
  if digits.len() > resolved {
    let round_up = digits[resolved] >= 5;
    digits.truncate(resolved);
    if round_up {
      let mut carried = true;
      for d in digits.iter_mut().rev() {
        if *d == 9 {
          *d = 0;
        } else {
          *d += 1;
          carried = false;
          break;
        }
      }
      if carried {
        digits.insert(0, 1);
        digits.pop();
        exponent += 1;
      }
    }
  }
  Ok((sign, digits, exponent))
}

/// Convert a BigFloat to a decimal string.
/// If `max_fraction_digits` is Some(n), round to `n` digits AFTER the
/// decimal point (a negative `n` rounds off integer digits), so e.g. with
/// `n = 58`, Sqrt[2] yields 1 + 58 = 59 significant digits, Sin[1] 58 and
/// 1/30 (0.0333…) 57 — matching how Wolfram caps display digits relative to
/// the decimal point (see [`wl_fraction_digits`]).
pub fn bigfloat_to_string(
  bf: &astro_float::BigFloat,
  max_fraction_digits: Option<i64>,
  rm: astro_float::RoundingMode,
  cc: &mut astro_float::Consts,
) -> Result<String, InterpreterError> {
  if bf.is_zero() {
    return Ok("0.".to_string());
  }

  let (sign, digits, exponent) = bigfloat_decimal_digits(bf, rm, cc)?;

  if digits.is_empty() || digits.iter().all(|&d| d == 0) {
    return Ok("0.".to_string());
  }

  let is_negative = sign == astro_float::Sign::Neg;
  let prefix = if is_negative { "-" } else { "" };

  // Convert digit values to ASCII string
  let digit_str: String = digits.iter().map(|&d| (b'0' + d) as char).collect();

  // Round to `max_frac` digits after the dot if requested. The value is
  // 0.d₁d₂… × 10^exp, so that is `max_frac + exp` significant digits.
  // Rounding (not truncation) the last shown digit matches Wolfram. Carries
  // that ripple past the leading digit increment the decimal exponent.
  let (digit_str, decimal_exp) = if let Some(max_frac) = max_fraction_digits {
    let exp_i64 = exponent;
    let total_keep = (max_frac + exp_i64).max(1) as usize;
    if digit_str.len() > total_keep {
      let kept = &digit_str[..total_keep];
      let next_digit = digit_str.as_bytes()[total_keep] - b'0';
      let mut bytes: Vec<u8> = kept.bytes().collect();
      let mut carry = u8::from(next_digit >= 5);
      // Round-half-up. (Wolfram uses banker's rounding internally, but the
      // BigFloat is already at higher precision than `total_keep` so the
      // next digit is rarely exactly 5 with no further nonzero digits.)
      for b in bytes.iter_mut().rev() {
        if carry == 0 {
          break;
        }
        let v = *b - b'0' + carry;
        if v >= 10 {
          *b = b'0';
          carry = 1;
        } else {
          *b = b'0' + v;
          carry = 0;
        }
      }
      let new_exp = if carry == 1 {
        // All 9s rolled over: prepend a 1, drop the trailing 0, bump exponent.
        bytes.pop();
        bytes.insert(0, b'1');
        exp_i64 + 1
      } else {
        exp_i64
      };
      let s: String = String::from_utf8(bytes).expect("ascii digits");
      (s, new_exp)
    } else {
      (digit_str, exp_i64)
    }
  } else {
    (digit_str, exponent)
  };

  // Far from the decimal point the digits are kept as `d.ddd…e<exponent>`.
  if (decimal_exp - 1).abs() > COMPACT_DECIMAL_EXPONENT {
    let tail = digit_str[1..].trim_end_matches('0');
    return Ok(format!(
      "{prefix}{}.{tail}e{}",
      &digit_str[..1],
      decimal_exp - 1
    ));
  }

  if decimal_exp <= 0 {
    // Number like 0.000xxxx
    let zeros = (-decimal_exp) as usize;
    let trimmed = digit_str.trim_end_matches('0');
    if trimmed.is_empty() {
      Ok(format!("{prefix}0."))
    } else {
      let frac = format!("{}{}", "0".repeat(zeros), trimmed);
      let frac = frac.trim_end_matches('0');
      if frac.is_empty() {
        Ok(format!("{prefix}0."))
      } else {
        Ok(format!("{prefix}0.{frac}"))
      }
    }
  } else {
    let dp = decimal_exp as usize;
    if dp >= digit_str.len() {
      // All digits are in the integer part
      let padded = format!("{}{}", digit_str, "0".repeat(dp - digit_str.len()));
      Ok(format!("{prefix}{padded}."))
    } else {
      // Some digits before decimal, some after
      let int_part = &digit_str[..dp];
      let frac_part = digit_str[dp..].trim_end_matches('0');
      if frac_part.is_empty() {
        Ok(format!("{prefix}{int_part}."))
      } else {
        Ok(format!("{prefix}{int_part}.{frac_part}"))
      }
    }
  }
}

/// SetPrecision[expr, precision] — set every numeric leaf of `expr` to a
/// fixed precision.
///
/// Unlike `N`, SetPrecision walks the expression tree symbolically: numeric
/// leaves are converted to BigFloat (or, with MachinePrecision, demoted to
/// a machine-precision Real), while symbolic heads and identifiers are
/// preserved verbatim. The rewritten expression is then evaluated again, as
/// wolframscript does with any result a function hands back: the numeric
/// leaves are what unlock the numeric evaluation, so `SetPrecision[Tanh[1],
/// 3]` is `Tanh[1.`3.]` and therefore `0.762`, not a literal `Tanh[1.00]`.
pub fn set_precision_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 2 {
    return Ok(unevaluated("SetPrecision", args));
  }
  let expr = &args[0];
  let target = &args[1];

  if matches!(target, Expr::Identifier(s) if s == "MachinePrecision") {
    return set_precision_machine(expr);
  }
  // A precision is a real number.
  if !matches!(target, Expr::Identifier(s) | Expr::Constant(s) if s == "Infinity")
    && (!crate::functions::predicate_ast::is_numeric_q(target)
      || crate::functions::predicate_ast::is_complex_number(target))
  {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      "SetPrecision::precbd: Requested precision ",
      target,
      " is not a machine-sized real number between $MinPrecision and \
       $MaxPrecision.",
    ));
    return Ok(unevaluated("SetPrecision", args));
  }
  if matches!(target, Expr::Identifier(s) | Expr::Constant(s) if s == "Infinity")
  {
    let exact = set_precision_exact(expr);
    if crate::evaluator::pattern_matching::expr_equal(&exact, expr) {
      return Ok(exact);
    }
    return crate::evaluator::evaluate_expr_to_expr(&exact);
  }

  let precision_f64 = match target {
    Expr::Integer(n) if *n > 0 => *n as f64,
    other => {
      if let Some(v) = try_eval_to_f64(other)
        && v > 0.0
      {
        v
      } else if try_eval_to_f64(other).is_some() {
        // No precision at all leaves the magnitude of each number.
        if !matches!(other, Expr::Integer(0) | Expr::Real(0.0)) {
          crate::emit_message(&crate::syntax::format_message_with_expr(
            "SetPrecision::precsm: Requested precision ",
            other,
            " is smaller than $MinPrecision. Using $MinPrecision instead.",
          ));
        }
        let digits = crate::evaluator::evaluate_function_call_ast(
          "SetPrecision",
          &[expr.clone(), Expr::Integer(20)],
        )?;
        return crate::evaluator::evaluate_expr_to_expr(&only_magnitudes(
          digits,
        ));
      } else {
        return Ok(unevaluated("SetPrecision", args));
      }
    }
  };

  use astro_float::RoundingMode;
  let mut cc =
    crate::functions::math_ast::numerical::astro_consts().map_err(|e| {
      InterpreterError::EvaluationError(format!("BigFloat init error: {e}"))
    })?;
  let rm = RoundingMode::ToEven;
  crate::evaluator::reserve_memory(
    (precision_f64 * std::f64::consts::LOG2_10 / 8.0) as u128,
  )?;
  let prec_usize = precision_f64.floor().max(1.0) as usize;
  let bits = nominal_bits(prec_usize) + 64;

  let rewritten = set_precision_walk(expr, precision_f64, bits, rm, &mut cc)?;
  // Re-evaluate only when the walk actually changed something, so an
  // expression with no numeric leaf to convert cannot loop.
  if crate::evaluator::pattern_matching::expr_equal(&rewritten, expr) {
    return Ok(rewritten);
  }
  crate::evaluator::evaluate_expr_to_expr(&rewritten)
}

/// Whether `N`, `SetPrecision` and `SetAccuracy` leave argument `index` of
/// the call `name[args]` untouched, per its NHoldAll / NHoldFirst /
/// NHoldRest attributes (built-in or user-set).
pub(crate) fn n_holds_arg(name: &str, args: &[Expr], index: usize) -> bool {
  // `Derivative[n][f][x]` stored flat as `Derivative[n, f, x]`: only the
  // NHoldAll `Derivative[n]` part — order and function — is held, the
  // point `x` is numericized like any other argument.
  if name == "Derivative"
    && args.len() >= 2
    && matches!(&args[1], Expr::Identifier(_))
  {
    return index < 2;
  }
  let attrs = {
    let builtin = crate::evaluator::get_builtin_attributes(name);
    let user = crate::FUNC_ATTRS
      .with(|m| m.borrow().get(name).copied().unwrap_or_default());
    let mut combined = builtin;
    combined.add(user.to_u32());
    combined
  };
  attrs.contains(Attributes::NHoldAll)
    || (index == 0 && attrs.contains(Attributes::NHoldFirst))
    || (index > 0 && attrs.contains(Attributes::NHoldRest))
}

/// Walk `expr` and convert every numeric leaf to a BigFloat at `precision`.
fn set_precision_walk(
  expr: &Expr,
  precision: f64,
  bits: usize,
  rm: astro_float::RoundingMode,
  cc: &mut astro_float::Consts,
) -> Result<Expr, InterpreterError> {
  // A zero has no digits to keep: SetPrecision makes it exact.
  if is_numeric_zero_leaf(expr) {
    return Ok(Expr::Integer(0));
  }
  if let Some((re, im, both_parts)) = complex_number_leaf(expr, bits, rm, cc) {
    return complex_at_precision_sharing(&re, &im, precision, both_parts, cc);
  }
  match expr {
    Expr::Integer(_)
    | Expr::BigInteger(_)
    | Expr::Real(_)
    | Expr::BigFloat(_, _) => leaf_to_bigfloat(expr, precision, bits, rm, cc),
    Expr::FunctionCall { name, args }
      if name == "Rational" && args.len() == 2 =>
    {
      leaf_to_bigfloat(expr, precision, bits, rm, cc)
    }
    Expr::List(items) => {
      let mut out = Vec::with_capacity(items.len());
      for item in items {
        out.push(set_precision_walk(item, precision, bits, rm, cc)?);
      }
      Ok(Expr::List(out.into()))
    }
    Expr::Association(pairs) => {
      of_values(pairs, |e| set_precision_walk(e, precision, bits, rm, cc))
    }
    Expr::FunctionCall { name, args } => {
      let mut out = Vec::with_capacity(args.len());
      for (i, a) in args.iter().enumerate() {
        out.push(
          if n_holds_arg(name, args, i) || keeps_exact_power_arg(name, i, a) {
            a.clone()
          } else {
            set_precision_walk(a, precision, bits, rm, cc)?
          },
        );
      }
      Ok(Expr::FunctionCall {
        name: name.clone(),
        args: out.into(),
      })
    }
    Expr::BinaryOp { op, left, right } => {
      let l = set_precision_walk(left, precision, bits, rm, cc)?;
      let r = if keeps_exact_exponent(*op, right) {
        (**right).clone()
      } else {
        set_precision_walk(right, precision, bits, rm, cc)?
      };
      Ok(binop(*op, l, r))
    }
    Expr::UnaryOp { op, operand } => {
      let o = set_precision_walk(operand, precision, bits, rm, cc)?;
      Ok(Expr::UnaryOp {
        op: *op,
        operand: Box::new(o),
      })
    }
    // Symbolic real constants (Pi, E, Degree, GoldenRatio, EulerGamma, …)
    // numericize to the requested precision, matching N[c, p]:
    // SetPrecision[Pi, 5] -> 3.1415926535897932385`5.. expr_to_bigfloat
    // errors for a bare symbol (e.g. x), so those pass through unchanged.
    Expr::Constant(_) | Expr::Identifier(_) => {
      leaf_to_bigfloat(expr, precision, bits, rm, cc)
        .or_else(|_| Ok(expr.clone()))
    }
    // Every other compound node (comparisons, rules, …) has its children
    // set the same way.
    _ => {
      let cc = std::cell::RefCell::new(cc);
      let failure = std::cell::RefCell::new(None);
      let mapped =
        crate::syntax::map_children(expr, &|child| match set_precision_walk(
          child,
          precision,
          bits,
          rm,
          &mut cc.borrow_mut(),
        ) {
          Ok(e) => e,
          Err(e) => {
            failure.borrow_mut().get_or_insert(e);
            child.clone()
          }
        });
      match failure.into_inner() {
        Some(e) => Err(e),
        None => Ok(mapped),
      }
    }
  }
}

/// Convert a numeric leaf to a BigFloat at the requested precision.
fn leaf_to_bigfloat(
  expr: &Expr,
  precision: f64,
  bits: usize,
  rm: astro_float::RoundingMode,
  cc: &mut astro_float::Consts,
) -> Result<Expr, InterpreterError> {
  wl_bigfloat_expr(expr, precision, bits, rm, cc)
}

/// `expr` as the arbitrary-precision number WL makes of it at `precision`,
/// evaluated with (at least) `bits` of mantissa.
fn wl_bigfloat_expr(
  expr: &Expr,
  precision: f64,
  bits: usize,
  rm: astro_float::RoundingMode,
  cc: &mut astro_float::Consts,
) -> Result<Expr, InterpreterError> {
  let mut bf = expr_to_bigfloat(expr, bits, rm, cc)?;
  // A real function leaving its real domain (`Log` of a negative sum) is
  // NaN here; the caller then evaluates in the complex plane.
  if bf.is_nan() {
    return Err(InterpreterError::EvaluationError("N: complex value".into()));
  }
  // WL's value is the number rounded to its limb grid below the binary
  // point, and the shown digits are that binary value's. For a small
  // magnitude the grid is finer than `bits` resolve (`N[10^-8/7, 20]` keeps
  // 192 fraction bits of a number whose leading bit is 2^-30), so the value
  // is computed afresh at the grid's resolution before being rounded to it.
  let limbs = wl_fraction_limbs(&bf, precision);
  if limbs > 0 {
    let fraction_bits = 64 * limbs as usize;
    let int_bits = bf.exponent().map_or(0, |e| e as i64);
    let needed = (fraction_bits as i64 + int_bits + 64).max(0) as usize;
    if needed > bits {
      bf = expr_to_bigfloat(expr, (needed + 63) & !63, rm, cc)?;
    }
    bf = wl_own_grid_value(expr, bf, precision, rm);
    bf = bf.round(fraction_bits, rm);
  } else {
    bf = wl_own_grid_value(expr, bf, precision, rm);
  }
  let digits = wl_fraction_digits(&bf, precision);
  let decimal = bigfloat_to_string(&bf, Some(digits), rm, cc)?;
  Ok(Expr::BigFloat(decimal, precision))
}

/// An arbitrary-precision number raised to a higher `precision` is the
/// binary value on its own limb grid, which the higher precision shows past
/// the decimal digits it was written with (`SetPrecision[3.7`20, 40]` is
/// `3.6999…99941225…`). Only a number written with fewer digits than it
/// shows is recovered that way: a full-length digit string (a computed
/// value) need not round back to its own grid point.
fn wl_own_grid_value(
  expr: &Expr,
  bf: astro_float::BigFloat,
  precision: f64,
  rm: astro_float::RoundingMode,
) -> astro_float::BigFloat {
  let Expr::BigFloat(digits, own_precision) = expr else {
    return bf;
  };
  if *own_precision >= precision {
    return bf;
  }
  let limbs = wl_fraction_limbs(&bf, *own_precision);
  let (mantissa, exponent) =
    split_compact_digits(digits).unwrap_or((digits.as_str(), 0));
  let fraction_digits =
    mantissa.split_once('.').map_or(0, |(_, f)| f.len() as i64) - exponent;
  if limbs <= 0 || fraction_digits >= wl_fraction_digits(&bf, *own_precision) {
    return bf;
  }
  bf.round(64 * limbs as usize, rm)
}

/// `Some(m)` when `x` is the integer `m` (and fits an `i64`).
fn bigfloat_integer_value(x: &astro_float::BigFloat) -> Option<i64> {
  let v = bigfloat_to_f64_approx(x)?;
  if v.abs() >= 9.0e15 || v.fract() != 0.0 {
    return None;
  }
  let exact = astro_float::BigFloat::from_i64(
    v as i64,
    x.mantissa_max_bit_len().unwrap_or(64).max(64),
  );
  (exact.cmp(x) == Some(0)).then_some(v as i64)
}

/// `Binomial[n, k]` for real arbitrary-precision `n` and `k`, as
/// `Γ(n+1) / (Γ(k+1) Γ(n−k+1))`. A non-negative integer `k` uses the finite
/// product `n (n−1) … (n−k+1) / k!`; a pole of the denominator alone makes
/// the coefficient 0; any other pole is an error (no finite value).
fn binomial_bigfloat(
  n: &astro_float::BigFloat,
  k: &astro_float::BigFloat,
  bits: usize,
  rm: astro_float::RoundingMode,
  cc: &mut astro_float::Consts,
) -> Result<astro_float::BigFloat, InterpreterError> {
  use astro_float::BigFloat;
  let one = BigFloat::from_i32(1, bits);
  if let Some(kk) = bigfloat_integer_value(k)
    && (0..=100_000).contains(&kk)
  {
    let mut result = one.clone();
    for i in 0..kk {
      let factor = n.sub(&BigFloat::from_i64(i, bits), bits, rm);
      result = result.mul(&factor, bits, rm);
      result = result.div(&BigFloat::from_i64(i + 1, bits), bits, rm);
    }
    return Ok(result);
  }
  let a = n.add(&one, bits, rm);
  let b = k.add(&one, bits, rm);
  let c = n.sub(k, bits, rm).add(&one, bits, rm);
  let pole = |x: &BigFloat| bigfloat_integer_value(x).is_some_and(|m| m <= 0);
  match (pole(&a), pole(&b) || pole(&c)) {
    (false, true) => Ok(BigFloat::from_i32(0, bits)),
    (false, false) => {
      let ga = gamma_bigfloat(&a, bits, rm, cc);
      let gb = gamma_bigfloat(&b, bits, rm, cc);
      let gc = gamma_bigfloat(&c, bits, rm, cc);
      Ok(ga.div(&gb.mul(&gc, bits, rm), bits, rm))
    }
    _ => Err(InterpreterError::EvaluationError(
      "N: Binomial at a pole of Gamma".into(),
    )),
  }
}

/// `expr`, a function call with real numeric arguments, as an
/// arbitrary-precision number at `precision` digits — or `None` when the
/// arbitrary-precision path has no value for it.
pub(crate) fn bigfloat_function_value(
  expr: &Expr,
  precision: f64,
) -> Option<Expr> {
  let bits = nominal_bits(precision.floor().max(1.0) as usize) + 64;
  let rm = astro_float::RoundingMode::ToEven;
  with_thread_consts(|cc| wl_bigfloat_expr(expr, precision, bits, rm, cc).ok())
}

/// SetAccuracy[expr, accuracy] — set every numeric leaf of `expr` to a fixed
/// accuracy (absolute uncertainty 10^-accuracy). For a leaf of magnitude |v|
/// this is a precision of `accuracy + Log10[|v|]`; a zero leaf becomes the
/// accuracy-form `0``accuracy`. Mirrors SetPrecision but the precision is
/// computed per leaf from its magnitude.
pub fn set_accuracy_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let unevaluated = || unevaluated("SetAccuracy", args);
  if args.len() != 2 {
    return Ok(unevaluated());
  }
  let accuracy = match &args[1] {
    Expr::Integer(n) => *n as f64,
    other => match try_eval_to_f64(other) {
      Some(v) => v,
      None => return Ok(unevaluated()),
    },
  };

  use astro_float::RoundingMode;
  let mut cc =
    crate::functions::math_ast::numerical::astro_consts().map_err(|e| {
      InterpreterError::EvaluationError(format!("BigFloat init error: {e}"))
    })?;
  let rewritten =
    set_accuracy_walk(&args[0], accuracy, RoundingMode::ToEven, &mut cc)?;
  // As in `set_precision_ast`: the numericized expression evaluates
  // (`SetAccuracy[Sin[2], 20]` is a number), unless nothing changed.
  if crate::evaluator::pattern_matching::expr_equal(&rewritten, &args[0]) {
    return Ok(rewritten);
  }
  crate::evaluator::evaluate_expr_to_expr(&rewritten)
}

/// A zero numeric leaf: `0`, `0.` or a zero of some accuracy.
fn is_numeric_zero_leaf(expr: &Expr) -> bool {
  match expr {
    Expr::Integer(0) => true,
    Expr::BigInteger(n) => n.sign() == Sign::NoSign,
    Expr::Real(f) => *f == 0.0,
    Expr::BigFloat(digits, _) => {
      let mantissa =
        split_compact_digits(digits).map_or(digits.as_str(), |(m, _)| m);
      !mantissa.bytes().any(|b| (b'1'..=b'9').contains(&b))
    }
    _ => false,
  }
}

/// The parts of a complex number with numeric (rational or inexact)
/// parts, at `bits`, and whether its zero part, if any, is inexact (any
/// machine part makes a machine complex number, `Complex[0., 2.5]`).
fn complex_number_leaf(
  expr: &Expr,
  bits: usize,
  rm: astro_float::RoundingMode,
  cc: &mut astro_float::Consts,
) -> Option<(astro_float::BigFloat, astro_float::BigFloat, bool)> {
  let imaginary_unit = matches!(expr, Expr::Identifier(s) if s == "I");
  if !(imaginary_unit
    || matches!(expr, Expr::FunctionCall { .. } | Expr::BinaryOp { .. }))
    || !crate::functions::predicate_ast::is_complex_number(expr)
  {
    return None;
  }
  let (re, im) =
    crate::evaluator::dispatch::complex_and_special::split_real_imag_symbolic(
      expr,
    )?;
  let number = |e: &Expr| {
    is_exact_rational(e) || matches!(e, Expr::Real(_) | Expr::BigFloat(..))
  };
  if !number(&re) || !number(&im) || is_numeric_zero_leaf(&im) {
    return None;
  }
  let both_parts = !is_numeric_zero_leaf(&re)
    || matches!(re, Expr::Real(_))
    || matches!(im, Expr::Real(_));
  let re_bf = expr_to_bigfloat(&re, bits, rm, cc).ok()?;
  let im_bf = expr_to_bigfloat(&im, bits, rm, cc).ok()?;
  Some((re_bf, im_bf, both_parts))
}

/// Walk `expr`, setting every numeric leaf to `accuracy` (see `set_accuracy_ast`).
fn set_accuracy_walk(
  expr: &Expr,
  accuracy: f64,
  rm: astro_float::RoundingMode,
  cc: &mut astro_float::Consts,
) -> Result<Expr, InterpreterError> {
  // A complex number's error is shared by its parts, each of accuracy
  // `accuracy + Log10[Sqrt[2]]`, a zero part included
  // (`SetAccuracy[2 I, 20]` is `0``20.15 + 2.`20.45*I`).
  if accuracy.is_finite()
    && accuracy < 1.0e6
    && let Some((re, im, _)) = complex_number_leaf(
      expr,
      nominal_bits(accuracy.max(1.0) as usize + 20) + 64,
      rm,
      cc,
    )
  {
    let part = accuracy + 0.5 * std::f64::consts::LOG10_2;
    return complex_bigfloat_with_accuracies(&re, &im, part, part, cc);
  }
  match expr {
    Expr::Integer(_)
    | Expr::BigInteger(_)
    | Expr::Real(_)
    | Expr::BigFloat(_, _) => {
      leaf_to_bigfloat_at_accuracy(expr, accuracy, rm, cc)
    }
    Expr::FunctionCall { name, args }
      if name == "Rational" && args.len() == 2 =>
    {
      leaf_to_bigfloat_at_accuracy(expr, accuracy, rm, cc)
    }
    Expr::List(items) => {
      let mut out = Vec::with_capacity(items.len());
      for item in items {
        out.push(set_accuracy_walk(item, accuracy, rm, cc)?);
      }
      Ok(Expr::List(out.into()))
    }
    Expr::Association(pairs) => {
      of_values(pairs, |e| set_accuracy_walk(e, accuracy, rm, cc))
    }
    Expr::FunctionCall { name, args } => {
      let mut out = Vec::with_capacity(args.len());
      for (i, a) in args.iter().enumerate() {
        out.push(
          if n_holds_arg(name, args, i) || keeps_exact_power_arg(name, i, a) {
            a.clone()
          } else {
            set_accuracy_walk(a, accuracy, rm, cc)?
          },
        );
      }
      Ok(Expr::FunctionCall {
        name: name.clone(),
        args: out.into(),
      })
    }
    Expr::BinaryOp { op, left, right } => Ok(binop(
      *op,
      set_accuracy_walk(left, accuracy, rm, cc)?,
      if keeps_exact_exponent(*op, right) {
        (**right).clone()
      } else {
        set_accuracy_walk(right, accuracy, rm, cc)?
      },
    )),
    Expr::UnaryOp { op, operand } => Ok(Expr::UnaryOp {
      op: *op,
      operand: Box::new(set_accuracy_walk(operand, accuracy, rm, cc)?),
    }),
    // The head of a curried call is walked as well as its arguments.
    Expr::CurriedCall { func, args } => Ok(Expr::CurriedCall {
      func: Box::new(set_accuracy_walk(func, accuracy, rm, cc)?),
      args: args
        .iter()
        .map(|a| set_accuracy_walk(a, accuracy, rm, cc))
        .collect::<Result<_, _>>()?,
    }),
    // Symbolic real constants (Pi, E, …) numericize like SetPrecision; bare
    // symbols pass through unchanged.
    Expr::Constant(_) | Expr::Identifier(_) => {
      leaf_to_bigfloat_at_accuracy(expr, accuracy, rm, cc)
        .or_else(|_| Ok(expr.clone()))
    }
    _ => Ok(expr.clone()),
  }
}

/// Convert a numeric leaf to a BigFloat at the given absolute `accuracy`.
fn leaf_to_bigfloat_at_accuracy(
  expr: &Expr,
  accuracy: f64,
  rm: astro_float::RoundingMode,
  cc: &mut astro_float::Consts,
) -> Result<Expr, InterpreterError> {
  let v = try_eval_to_f64(expr).ok_or_else(|| {
    InterpreterError::EvaluationError("non-numeric leaf".to_string())
  })?;
  if v == 0.0 {
    // A zero more accurate than the largest exponent a number can have
    // underflows.
    if accuracy > 1.3557185762996092e15 {
      crate::emit_message("General::unfl: Underflow occurred in computation.");
      return Ok(Expr::FunctionCall {
        name: "Underflow".to_string(),
        args: vec![].into(),
      });
    }
    // Zero has no relative precision; it carries the accuracy directly in the
    // `0``accuracy` form (stored as BigFloat with digits "0").
    return Ok(Expr::BigFloat("0".to_string(), accuracy));
  }
  let precision = accuracy + v.abs().log10();
  // A precision no memory can hold fails before the bignum library is
  // asked for it, as in SetPrecision.
  crate::evaluator::reserve_memory(
    (precision.max(0.0) * std::f64::consts::LOG2_10 / 8.0) as u128,
  )?;
  let prec_usize = precision.floor().max(1.0) as usize;
  let bits = nominal_bits(prec_usize) + 64;
  leaf_to_bigfloat(expr, precision, bits, rm, cc)
}

/// SetPrecision[..., MachinePrecision] — walk the tree and demote numeric
/// leaves to machine-precision Reals; symbolic parts stay as-is.
fn set_precision_machine(expr: &Expr) -> Result<Expr, InterpreterError> {
  match expr {
    Expr::Integer(n) => Ok(Expr::Real(*n as f64)),
    Expr::BigInteger(n) => Ok(Expr::Real(
      n.to_string().parse::<f64>().unwrap_or(f64::INFINITY),
    )),
    Expr::Real(_) => Ok(expr.clone()),
    Expr::BigFloat(digits, _) => {
      Ok(Expr::Real(digits.parse::<f64>().unwrap_or(f64::NAN)))
    }
    Expr::FunctionCall { name, args }
      if name == "Rational" && args.len() == 2 =>
    {
      if let (Some(p), Some(q)) =
        (try_eval_to_f64(&args[0]), try_eval_to_f64(&args[1]))
      {
        Ok(Expr::Real(p / q))
      } else {
        Ok(expr.clone())
      }
    }
    Expr::List(items) => {
      let mut out = Vec::with_capacity(items.len());
      for item in items {
        out.push(set_precision_machine(item)?);
      }
      Ok(Expr::List(out.into()))
    }
    Expr::Association(pairs) => of_values(pairs, set_precision_machine),
    Expr::FunctionCall { name, args } => {
      let mut out = Vec::with_capacity(args.len());
      for (i, a) in args.iter().enumerate() {
        out.push(
          if n_holds_arg(name, args, i) || keeps_exact_power_arg(name, i, a) {
            a.clone()
          } else {
            set_precision_machine(a)?
          },
        );
      }
      Ok(Expr::FunctionCall {
        name: name.clone(),
        args: out.into(),
      })
    }
    Expr::BinaryOp { op, left, right } => {
      let l = set_precision_machine(left)?;
      let r = if keeps_exact_exponent(*op, right) {
        (**right).clone()
      } else {
        set_precision_machine(right)?
      };
      Ok(binop(*op, l, r))
    }
    Expr::UnaryOp { op, operand } => {
      let o = set_precision_machine(operand)?;
      Ok(Expr::UnaryOp {
        op: *op,
        operand: Box::new(o),
      })
    }
    // Comparisons, rules and the other compound nodes
    _ => Ok(crate::syntax::map_children(expr, &|child| {
      set_precision_machine(child).unwrap_or_else(|_| child.clone())
    })),
  }
}

/// `SetPrecision[expr, Infinity]`: every inexact number replaced by the exact
/// rational it stands for — a machine real by its binary value
/// (`0.1` → `3602879701896397/36028797018963968`), an arbitrary-precision
/// one by its digits (`1.5`30` → `3/2`). Complex numbers convert part by
/// part when the result is evaluated.
pub(crate) fn set_precision_exact(expr: &Expr) -> Expr {
  use num_bigint::BigInt;
  match expr {
    Expr::Real(f) if f.is_finite() => {
      if *f == 0.0 {
        return Expr::Integer(0);
      }
      let bits = f.to_bits();
      let negative = bits >> 63 == 1;
      let exponent = ((bits >> 52) & 0x7ff) as i64;
      let fraction = bits & ((1u64 << 52) - 1);
      // value = mantissa * 2^power
      let (mantissa, power) = if exponent == 0 {
        (fraction, -1074)
      } else {
        (fraction | (1u64 << 52), exponent - 1075)
      };
      let mut num = BigInt::from(mantissa);
      if negative {
        num = -num;
      }
      let one = BigInt::from(1);
      if power >= 0 {
        crate::functions::math_ast::number_theory::make_rational_expr(
          &(num << power as usize),
          &one,
        )
      } else {
        crate::functions::math_ast::number_theory::make_rational_expr(
          &num,
          &(one << (-power) as usize),
        )
      }
    }
    Expr::BigFloat(digits, _) => {
      let (mantissa, exponent) =
        split_compact_digits(digits).unwrap_or((digits.as_str(), 0));
      let (int_part, frac_part) =
        mantissa.split_once('.').unwrap_or((mantissa, ""));
      let Ok(num) = format!("{int_part}{frac_part}").parse::<BigInt>() else {
        return expr.clone();
      };
      let scale = exponent - frac_part.len() as i64;
      let ten = BigInt::from(10);
      let one = BigInt::from(1);
      if scale >= 0 {
        crate::functions::math_ast::number_theory::make_rational_expr(
          &(num * ten.pow(scale as u32)),
          &one,
        )
      } else {
        crate::functions::math_ast::number_theory::make_rational_expr(
          &num,
          &ten.pow((-scale) as u32),
        )
      }
    }
    _ => crate::syntax::map_children(expr, &set_precision_exact),
  }
}

/// N of an exact number whose machine evaluation overflows: evaluated with
/// 30 digits, a value inside the machine range comes back as a machine
/// real; a value outside it stays a big number at machine precision, as
/// in wolframscript (`N[10^400]` is `1.`15.95*^400`).
pub(crate) fn n_eval_beyond_machine_range(expr: &Expr) -> Option<Expr> {
  let value = n_eval_arbitrary(expr, 30.0).ok()?;
  match &value {
    Expr::BigFloat(digits, _) => match digits.parse::<f64>() {
      Ok(f) if f.is_finite() => Some(Expr::Real(f)),
      _ => n_eval_arbitrary(expr, MACHINE_OVERFLOW_PRECISION).ok(),
    },
    Expr::Real(f) if f.is_finite() => Some(value),
    _ => None,
  }
}

/// A digit string rounded to the limb grid of a machine-precision number past
/// the machine range (see [`wl_fraction_digits`]): `10^400 + 1.5` is computed
/// exactly but has only those digits.
pub(crate) fn round_long_digits(digits: &str) -> String {
  let rm = astro_float::RoundingMode::ToEven;
  with_astro_consts(|cc| {
    let value = astro_float::BigFloat::parse(
      digits,
      astro_float::Radix::Dec,
      256,
      rm,
      cc,
    );
    let shown = wl_fraction_digits(&value, MACHINE_OVERFLOW_PRECISION);
    bigfloat_to_string(&value, Some(shown), rm, cc).ok()
  })
  .ok()
  .flatten()
  .unwrap_or_else(|| digits.to_string())
}

/// The quotient of two machine numbers that is past the machine range.
pub(crate) fn machine_quotient_overflow(a: f64, b: f64) -> Option<Expr> {
  if !a.is_finite() || !b.is_finite() || !(a / b).is_infinite() || b == 0.0 {
    return None;
  }
  let rm = astro_float::RoundingMode::ToEven;
  let digits = with_astro_consts(|cc| {
    // (A subnormal divisor is scaled up first: `from_f64` misreads it.)
    let scale = 2f64.powi(100);
    let big = |v: f64| astro_float::BigFloat::from_f64(v, 256);
    let value = big(a)
      .mul(&big(scale), 256, rm)
      .div(&big(b * scale), 256, rm);
    let shown = wl_fraction_digits(&value, MACHINE_OVERFLOW_PRECISION);
    bigfloat_to_string(&value, Some(shown), rm, cc).ok()
  })
  .ok()
  .flatten()?;
  Some(Expr::BigFloat(digits, MACHINE_OVERFLOW_PRECISION))
}

/// Whether `expr` is a number, real or complex, all of whose parts are
/// finite.
fn is_finite_number(expr: &Expr) -> bool {
  match expr {
    Expr::Integer(_) | Expr::BigInteger(_) | Expr::BigFloat(..) => true,
    Expr::Real(f) => f.is_finite(),
    Expr::Identifier(i) => i == "I",
    Expr::Constant(_) => crate::functions::predicate_ast::is_numeric_q(expr),
    Expr::FunctionCall { name, args } => match name.as_str() {
      "Rational" => true,
      "Plus" | "Times" | "Complex" => args.iter().all(is_finite_number),
      _ => false,
    },
    Expr::BinaryOp {
      op: BinaryOperator::Plus | BinaryOperator::Minus | BinaryOperator::Times,
      left,
      right,
    } => is_finite_number(left) && is_finite_number(right),
    Expr::UnaryOp {
      op: UnaryOperator::Minus,
      operand,
    } => is_finite_number(operand),
    _ => false,
  }
}

/// Whether a (real or complex) machine number has a part that left the
/// machine range.
fn has_non_finite_part(expr: &Expr) -> bool {
  match expr {
    Expr::Real(f) => !f.is_finite(),
    Expr::FunctionCall { name, args } if name == "Plus" || name == "Times" => {
      args.iter().any(has_non_finite_part)
    }
    Expr::BinaryOp {
      op: BinaryOperator::Plus | BinaryOperator::Minus | BinaryOperator::Times,
      left,
      right,
    } => has_non_finite_part(left) || has_non_finite_part(right),
    _ => false,
  }
}

/// `base^exponent` of a number past the machine range and a machine number.
/// wolframscript takes it as `Exp[y]` of the machine number
/// `y = exponent Log[Abs[base]]`, whose rounding leaves `Log10[y]` digits
/// less, times the machine `Cos` and `Sin` of `exponent Pi` for a negative
/// base. `None` when the value is too small for a machine number or out of
/// range altogether.
fn big_power_of_machine_exponent(digits: &str, exponent: f64) -> Option<Expr> {
  use astro_float::{BigFloat, RoundingMode};
  const BITS: usize = 192;
  let rm = RoundingMode::ToEven;
  with_astro_consts(|cc| {
    let base = parse_bigfloat_digits(digits, BITS, rm, cc);
    let log = crate::functions::math_ast::bigfloat_to_f64_approx(
      &base.abs().ln(BITS, rm, cc),
    )?;
    let y = exponent * log;
    if !y.is_finite()
      || y < f64::MIN_POSITIVE.ln()
      || y * std::f64::consts::LOG10_E > MAX_BIGFLOAT_DECIMAL_EXPONENT
    {
      return None;
    }
    let size = BigFloat::from_f64(y, BITS).exp(BITS, rm, cc);
    let in_range = y < f64::MAX.ln();
    let mut part = |factor: f64, precision: f64| {
      let value = size.mul(&BigFloat::from_f64(factor, BITS), BITS, rm);
      if in_range || factor == 0.0 {
        return crate::functions::math_ast::bigfloat_to_f64_approx(&value)
          .map(Expr::Real);
      }
      let shown = wl_fraction_digits(&value, precision);
      bigfloat_to_string(&value, Some(shown), rm, cc)
        .ok()
        .map(|s| Expr::BigFloat(s, precision))
    };
    if !base.is_negative() {
      return part(1.0, MACHINE_OVERFLOW_PRECISION - y.abs().log10());
    }
    let (sin, cos) = (exponent * std::f64::consts::PI).sin_cos();
    let re = part(cos, MACHINE_OVERFLOW_PRECISION)?;
    if exponent.fract() == 0.0 {
      return Some(re);
    }
    let im = part(sin, MACHINE_OVERFLOW_PRECISION)?;
    Some(crate::helpers::plus2(
      re,
      crate::helpers::times2(im, crate::helpers::id_expr("I")),
    ))
  })
  .ok()
  .flatten()
}

/// The value of `head[args]` for a numeric function whose machine
/// evaluation of finite numbers overflowed on the way. wolframscript
/// carries such a computation on with arbitrary-precision numbers, so the
/// call is evaluated again on the exact values of its arguments: a value
/// inside the machine range comes back as a machine number
/// (`Abs[1.*^200 + 1.*^200 I]`), one outside of it as a number of machine
/// precision (`E^(1000. + I)`). `None` when `result` did not overflow or
/// the arguments are not finite numbers.
pub(crate) fn continue_past_machine_range(
  head: &str,
  args: &[Expr],
  result: &Expr,
) -> Option<Expr> {
  if !has_non_finite_part(result)
    || !args.iter().all(is_finite_number)
    || !crate::evaluator::attributes::get_builtin_attributes(head)
      .contains(crate::evaluator::attributes::Attributes::NumericFunction)
  {
    return None;
  }
  if let ("Power", [Expr::BigFloat(digits, _), Expr::Real(exponent)]) =
    (head, args)
    && let Some(power) = big_power_of_machine_exponent(digits, *exponent)
  {
    return Some(power);
  }
  // The exact call may come back to the machine one: a pole is no overflow.
  thread_local! {
    static CONTINUING: std::cell::Cell<bool> =
      const { std::cell::Cell::new(false) };
  }
  if CONTINUING.with(|c| c.replace(true)) {
    return None;
  }
  struct Done;
  impl Drop for Done {
    fn drop(&mut self) {
      CONTINUING.with(|c| c.set(false));
    }
  }
  let _done = Done;
  // Only the machine numbers are made exact. An operand that already left
  // machine range (`Exp[6.*^6]` is about 10^2605766) is an
  // arbitrary-precision number the arbitrary-precision evaluation takes
  // as it is: its exact value would be a numerator or denominator of
  // millions of digits, whose arithmetic took a quarter of a second per
  // operation (seconds for one FindRoot whose trial point overflows).
  let exact = call(
    head,
    args
      .iter()
      .map(|a| match a {
        Expr::BigFloat(..) => a.clone(),
        _ => set_precision_exact(a),
      })
      .collect(),
  );
  let machine_part = |part: &Expr| match part {
    Expr::BigFloat(digits, _) => match digits.parse::<f64>() {
      Ok(f) if f.is_finite() && (f != 0.0 || part_is_zero(digits)) => {
        Some(Expr::Real(f))
      }
      _ => Some(Expr::BigFloat(digits.clone(), MACHINE_OVERFLOW_PRECISION)),
    },
    Expr::Real(f) if f.is_finite() => Some(part.clone()),
    Expr::Integer(0) => Some(Expr::Real(0.0)),
    _ => None,
  };
  fn part_is_zero(digits: &str) -> bool {
    crate::functions::math_ast::numeric_utils::bigfloat_digits_are_zero(digits)
  }
  let machine_number = |value: &Expr| {
    if let Some(real) = machine_part(value) {
      return Some(real);
    }
    let (re, im) = bigfloat_complex_parts(value)?;
    let (re, im) = (machine_part(&re)?, machine_part(&im)?);
    Some(crate::helpers::plus2(
      re,
      crate::helpers::times2(im, crate::helpers::id_expr("I")),
    ))
  };
  crate::push_quiet();
  // A call with an arbitrary-precision operand is evaluated first
  // (`n_eval_arbitrary` leaves `Power[-7.8*^2605766, 1/2]` as it is).
  let has_big = args.iter().any(|a| matches!(a, Expr::BigFloat(..)));
  let continued = if has_big {
    crate::evaluator::evaluate_expr_to_expr(&exact)
  } else {
    Ok(exact.clone())
  }
  .and_then(|e| n_eval_arbitrary(&e, 38.0))
  .ok()
  .and_then(|value| machine_number(&value))
  .or_else(|| {
    // A function without an arbitrary-precision kernel (`Beta`,
    // `LucasL`): by its exact value, where that is not itself too large.
    const LARGEST_EXACT_ARGUMENT: f64 = 1.0e5;
    let small = |e: &Expr| {
      crate::functions::math_ast::try_eval_to_f64(e)
        .is_some_and(|v| v.abs() <= LARGEST_EXACT_ARGUMENT)
    };
    if !args.iter().all(small) {
      return None;
    }
    let value = crate::evaluator::evaluate_expr_to_expr(&exact).ok()?;
    machine_number(&n_eval_arbitrary(&value, 38.0).ok()?)
  });
  crate::pop_quiet();
  continued
}

thread_local! {
  static IN_COMPLEX_BIGFLOAT_FOLD: std::cell::Cell<bool> =
    const { std::cell::Cell::new(false) };
}

/// A numeric expression mixing arbitrary-precision reals with `I` (and no
/// machine reals), such as `(1.`30 + 2.`30 I) (2.1`30 + 0.3`30 I)` or
/// `(2.1`30 + 0.3`30 I)^-1`, as the arbitrary-precision complex number it
/// equals, at the lowest precision among its reals. `None` when the
/// expression is not of that kind or does not evaluate.
pub fn fold_complex_bigfloat(expr: &Expr) -> Option<Expr> {
  fn scan(e: &Expr, min: &mut Option<f64>, machine: &mut bool, i: &mut bool) {
    // One machine real settles it (the expression is not of this kind), so
    // the rest — a large table of them, say — is not looked at.
    if *machine {
      return;
    }
    match e {
      Expr::Real(_) => *machine = true,
      Expr::BigFloat(_, p) => *min = Some(min.map_or(*p, |m: f64| m.min(*p))),
      Expr::Identifier(n) if n == "I" => *i = true,
      Expr::Integer(_) | Expr::String(_) | Expr::Identifier(_) => {}
      Expr::List(items) => {
        for child in items {
          scan(child, min, machine, i);
        }
      }
      Expr::FunctionCall { args, .. } => {
        for child in args {
          scan(child, min, machine, i);
        }
      }
      _ => {
        for child in crate::syntax::expr_children(e) {
          scan(child, min, machine, i);
        }
      }
    }
  }
  if IN_COMPLEX_BIGFLOAT_FOLD.with(std::cell::Cell::get) {
    return None;
  }
  let (mut min, mut machine, mut has_i) = (None, false, false);
  scan(expr, &mut min, &mut machine, &mut has_i);
  let precision = min?;
  if machine || !has_i || !crate::functions::predicate_ast::is_numeric_q(expr) {
    return None;
  }
  IN_COMPLEX_BIGFLOAT_FOLD.with(|flag| flag.set(true));
  let mut cc = astro_consts().ok();
  let rm = astro_float::RoundingMode::ToEven;
  let tracked = TrackedComplex::of(expr);
  let prec_usize = precision.floor().max(1.0) as usize;
  // A part can be more precise than the least precise input (`3.`25 +
  // (1.`20 + 2.`20 I)` has a real part of precision 20.6).
  let bits =
    nominal_bits(prec_usize) + if tracked.is_some() { 128 } else { 64 };
  let value = cc.as_mut().and_then(|cc| {
    let (re, im) = expr_to_complex_bigfloat(expr, bits, rm, cc).ok()?;
    if let Some(t) = tracked {
      return complex_bigfloat_with_accuracies(
        &re, &im, t.acc_re, t.acc_im, cc,
      )
      .ok();
    }
    if im.is_zero() {
      let re_str = bigfloat_to_string(&re, None, rm, cc).ok()?;
      return Some(Expr::BigFloat(re_str, precision));
    }
    complex_bigfloat_expr(&re, &im, precision, precision, rm, cc).ok()
  });
  IN_COMPLEX_BIGFLOAT_FOLD.with(|flag| flag.set(false));
  value
}

/// A complex number known to first order, as wolframscript's
/// significance arithmetic tracks it: the value (in machine numbers; it
/// only scales the errors) and the accuracy of each part, -log10 of its
/// absolute error (infinite for an exact part). The operations reproduce
/// wolframscript's tags: sums and products propagate the parts' errors
/// linearly, a square is `(a + b)(a - b) + 2 a b I`, a reciprocal
/// `(a - b I) / (a² + b²)`, an integer power is binary powering from the
/// leading bit, `√z` is the real algorithm `t = √((|a| + |z|) / 2)`,
/// `b / (2 t) I`, `z^(k + 1/2)` is `z^k √z` and an inexact exponent is
/// `Exp[y Log[z]]`.
#[derive(Clone, Copy, Debug)]
struct TrackedComplex {
  re: f64,
  im: f64,
  acc_re: f64,
  acc_im: f64,
}

/// A numeric expression with no inexact number in it.
fn is_exact_numeric(expr: &Expr) -> bool {
  fn inexact(e: &Expr) -> bool {
    match e {
      Expr::Real(_) | Expr::BigFloat(..) => true,
      _ => crate::syntax::expr_children(e).into_iter().any(inexact),
    }
  }
  !inexact(expr) && crate::functions::predicate_ast::is_numeric_q(expr)
}

/// log10 |v|; -∞ for 0, so an error term it scales vanishes.
fn lg(v: f64) -> f64 {
  if v == 0.0 {
    f64::NEG_INFINITY
  } else {
    v.abs().log10()
  }
}

/// The accuracy of a sum of errors given by their accuracies.
fn acc_sum<const N: usize>(terms: [f64; N]) -> f64 {
  crate::combined_error_digits(terms).unwrap_or(f64::INFINITY)
}

impl TrackedComplex {
  fn exact(re: f64, im: f64) -> Self {
    TrackedComplex {
      re,
      im,
      acc_re: f64::INFINITY,
      acc_im: f64::INFINITY,
    }
  }

  /// `expr` tracked, when it is a sum, product or supported power of
  /// arbitrary-precision numbers, exact numbers and `I`.
  fn of(expr: &Expr) -> Option<Self> {
    let t = match expr {
      Expr::Integer(n) => Self::exact(*n as f64, 0.0),
      Expr::BigInteger(n) => {
        Self::exact(num_traits::ToPrimitive::to_f64(n)?, 0.0)
      }
      Expr::Identifier(n) if n == "I" => Self::exact(0.0, 1.0),
      Expr::BigFloat(digits, p) => {
        let v: f64 = digits.parse().ok()?;
        TrackedComplex {
          re: v,
          im: 0.0,
          acc_re: if v == 0.0 { *p } else { p - v.abs().log10() },
          acc_im: f64::INFINITY,
        }
      }
      Expr::FunctionCall { name, .. } if name == "Rational" => {
        Self::exact(crate::functions::math_ast::try_eval_to_f64(expr)?, 0.0)
      }
      Expr::FunctionCall { name, args }
        if name == "Plus" && !args.is_empty() =>
      {
        let mut acc = Self::of(&args[0])?;
        for a in &args[1..] {
          acc = acc.add(&Self::of(a)?);
        }
        acc
      }
      Expr::FunctionCall { name, args }
        if name == "Times" && !args.is_empty() =>
      {
        let mut acc = Self::of(&args[0])?;
        for a in &args[1..] {
          acc = acc.mul(&Self::of(a)?);
        }
        acc
      }
      Expr::FunctionCall { name, args }
        if name == "Power" && args.len() == 2 =>
      {
        let mut base = Self::of(&args[0])?;
        // An exact irrational base (`Pi`, `Sqrt[2]`; `E^y` is `Exp[y]`)
        // is numericized at the precision of an inexact exponent (that of
        // the whole complex number).
        let irrational = !matches!(
          &args[0],
          Expr::Integer(_) | Expr::BigInteger(_)
        ) && !matches!(&args[0], Expr::FunctionCall { name, .. } if name == "Rational")
          && !matches!(&args[0], Expr::Identifier(n) | Expr::Constant(n) if n == "I" || n == "E")
          && base.im == 0.0
          && base.acc_re.is_infinite();
        if irrational
          && let Ok(Expr::Real(p)) =
            precision_ast(std::slice::from_ref(&args[1]))
        {
          base.acc_re = p - lg(base.re);
        }
        base.power(&args[1])?
      }
      Expr::FunctionCall { name, args } if name == "Abs" && args.len() == 1 => {
        Self::of(&args[0])?.abs()
      }
      // An exact numeric value (`Cosh[3/2]`, `Sqrt[2]`) has no error.
      other if is_exact_numeric(other) => {
        let mut cc = astro_consts().ok()?;
        let (re, im) = expr_to_complex_bigfloat(
          other,
          128,
          astro_float::RoundingMode::ToEven,
          &mut cc,
        )
        .ok()?;
        Self::exact(bigfloat_to_f64_approx(&re)?, bigfloat_to_f64_approx(&im)?)
      }
      Expr::UnaryOp {
        op: crate::syntax::UnaryOperator::Minus,
        operand,
      } => {
        let t = Self::of(operand)?;
        TrackedComplex {
          re: -t.re,
          im: -t.im,
          ..t
        }
      }
      Expr::BinaryOp { op, left, right } => {
        use crate::syntax::BinaryOperator as B;
        let (l, r) = (Self::of(left)?, Self::of(right)?);
        match op {
          B::Plus => l.add(&r),
          B::Minus => l.add(&TrackedComplex {
            re: -r.re,
            im: -r.im,
            ..r
          }),
          B::Times => l.mul(&r),
          B::Divide => l.mul(&r.recip()),
          B::Power => return Self::of(left)?.power(right),
          _ => return None,
        }
      }
      _ => return None,
    };
    (t.re.is_finite() && t.im.is_finite()).then_some(t)
  }

  /// |z| = √(a² + b²), off by (|a| e_a + |b| e_b) / |z|.
  fn abs(&self) -> Self {
    let (n, acc_n) = self.norm();
    let m = n.sqrt();
    TrackedComplex {
      re: m,
      im: 0.0,
      acc_re: acc_n + 2f64.log10() + lg(m),
      acc_im: f64::INFINITY,
    }
  }

  fn add(&self, o: &Self) -> Self {
    TrackedComplex {
      re: self.re + o.re,
      im: self.im + o.im,
      acc_re: acc_sum([self.acc_re, o.acc_re]),
      acc_im: acc_sum([self.acc_im, o.acc_im]),
    }
  }

  fn mul(&self, o: &Self) -> Self {
    let (a, b, c, d) = (self.re, self.im, o.re, o.im);
    TrackedComplex {
      re: a * c - b * d,
      im: a * d + b * c,
      acc_re: acc_sum([
        self.acc_re - lg(c),
        o.acc_re - lg(a),
        self.acc_im - lg(d),
        o.acc_im - lg(b),
      ]),
      acc_im: acc_sum([
        self.acc_re - lg(d),
        o.acc_im - lg(a),
        self.acc_im - lg(c),
        o.acc_re - lg(b),
      ]),
    }
  }

  fn square(&self) -> Self {
    let (a, b) = (self.re, self.im);
    // a + b and a - b both carry the error of a plus that of b.
    let acc_sm = acc_sum([self.acc_re, self.acc_im]);
    TrackedComplex {
      re: (a + b) * (a - b),
      im: 2.0 * a * b,
      acc_re: acc_sum([acc_sm - lg(a - b), acc_sm - lg(a + b)]),
      acc_im: acc_sum([self.acc_re - lg(b), self.acc_im - lg(a)])
        - 2f64.log10(),
    }
  }

  /// a² + b² and its accuracy.
  fn norm(&self) -> (f64, f64) {
    let (a, b) = (self.re, self.im);
    (
      a * a + b * b,
      acc_sum([self.acc_re - lg(a), self.acc_im - lg(b)]) - 2f64.log10(),
    )
  }

  fn recip(&self) -> Self {
    let (a, b) = (self.re, self.im);
    let (n, acc_n) = self.norm();
    // a/n is off by e_a / n + |a| e_n / n².
    TrackedComplex {
      re: a / n,
      im: -b / n,
      acc_re: acc_sum([self.acc_re + lg(n), acc_n - lg(a) + 2.0 * lg(n)]),
      acc_im: acc_sum([self.acc_im + lg(n), acc_n - lg(b) + 2.0 * lg(n)]),
    }
  }

  fn powi(&self, n: u64) -> Self {
    let mut result = *self;
    for bit in (0..n.ilog2()).rev() {
      result = result.square();
      if n >> bit & 1 == 1 {
        result = result.mul(self);
      }
    }
    result
  }

  fn sqrt(&self) -> Self {
    let (a, b) = (self.re, self.im);
    let (s, acc_s) = self.norm();
    let m = s.sqrt();
    let acc_m = acc_s + 2f64.log10() + lg(m);
    let u = f64::midpoint(a.abs(), m);
    let acc_u = acc_sum([self.acc_re, acc_m]) + 2f64.log10();
    let t = u.sqrt();
    let acc_t = acc_u + 2f64.log10() + lg(t);
    // b / (2 t) is off by e_b / (2 t) + |b| e_t / (2 t²).
    let other = b / (2.0 * t);
    let acc_other = acc_sum([
      self.acc_im + lg(2.0 * t),
      acc_t + lg(2.0 * t) + lg(t) - lg(b),
    ]);
    if a >= 0.0 {
      TrackedComplex {
        re: t,
        im: other,
        acc_re: acc_t,
        acc_im: acc_other,
      }
    } else {
      TrackedComplex {
        re: other.abs(),
        im: t.copysign(b),
        acc_re: acc_other,
        acc_im: acc_t,
      }
    }
  }

  /// Log z with the error `|dz| / |z| / √2` on each part; for a real z
  /// `Log[|z|]`, off by z's relative error, plus an exact `0` or `Pi I`.
  fn log(&self) -> Self {
    if self.im == 0.0 && self.acc_im.is_infinite() && self.re != 0.0 {
      return TrackedComplex {
        re: self.re.abs().ln(),
        im: if self.re < 0.0 {
          std::f64::consts::PI
        } else {
          0.0
        },
        acc_re: self.acc_re + lg(self.re),
        acc_im: f64::INFINITY,
      };
    }
    let modulus = self.re.hypot(self.im);
    let acc =
      crate::combined_error_digits([2.0 * self.acc_re, 2.0 * self.acc_im])
        .map_or(f64::INFINITY, |d| d / 2.0)
        + lg(modulus)
        + 0.5 * 2f64.log10();
    TrackedComplex {
      re: modulus.ln(),
      im: self.im.atan2(self.re),
      acc_re: acc,
      acc_im: acc,
    }
  }

  /// Exp z through its Jacobian.
  fn exp(&self) -> Self {
    let modulus = self.re.exp();
    let (u, v) = (modulus * self.im.cos(), modulus * self.im.sin());
    TrackedComplex {
      re: u,
      im: v,
      acc_re: acc_sum([self.acc_re - lg(u), self.acc_im - lg(v)]),
      acc_im: acc_sum([self.acc_re - lg(v), self.acc_im - lg(u)]),
    }
  }

  fn power(&self, exponent: &Expr) -> Option<Self> {
    match exponent {
      Expr::Integer(n) if *n != 0 => {
        let positive = self.powi(n.unsigned_abs() as u64);
        Some(if *n < 0 { positive.recip() } else { positive })
      }
      Expr::FunctionCall { name, args }
        if name == "Rational"
          && args.len() == 2
          && matches!(args[1], Expr::Integer(2))
          && matches!(args[0], Expr::Integer(k) if k > 0) =>
      {
        let Expr::Integer(k) = args[0] else {
          return None;
        };
        let root = self.sqrt();
        Some(if k == 1 {
          root
        } else {
          self.powi(((k - 1) / 2) as u64).mul(&root)
        })
      }
      // An inexact or complex exponent: Exp[y Log[z]].
      _ => {
        let y = Self::of(exponent)?;
        if y.acc_re.is_infinite() && y.acc_im.is_infinite() && y.im == 0.0 {
          // An exact real exponent other than k + 1/2: not modeled.
          return None;
        }
        Some(y.mul(&self.log()).exp())
      }
    }
  }
}

/// N[expr, precision] — arbitrary-precision numeric evaluation using BigFloat
pub fn n_eval_arbitrary(
  expr: &Expr,
  precision: f64,
) -> Result<Expr, InterpreterError> {
  // A precision no memory can hold (`WorkingPrecision -> 10^100`) fails
  // before the bignum library is asked for it.
  crate::evaluator::reserve_memory(
    (precision * std::f64::consts::LOG2_10 / 8.0) as u128,
  )?;
  if let Expr::Association(pairs) = expr {
    return of_values(pairs, |e| n_eval_arbitrary(e, precision));
  }
  // Handle List recursively at the Expr level
  if let Expr::List(items) = expr {
    let results: Result<Vec<Expr>, _> = items
      .iter()
      .map(|e| n_eval_arbitrary(e, precision))
      .collect();
    return Ok(Expr::List(results?.into()));
  }
  if let Expr::Part { expr: inner, index } = expr {
    return crate::evaluator::evaluate_expr_to_expr(&Expr::Part {
      expr: Box::new(part_base(inner, |e| n_eval_arbitrary(e, precision))?),
      index: index.clone(),
    });
  }

  // Floor of the precision tag is what bit/digit budgets are sized
  // from — astro-float can't operate on a fractional precision, but
  // we still want the resulting BigFloat to carry the original f64
  // precision marker.
  let prec_usize = precision.floor().max(1.0) as usize;

  // N leaves machine reals unchanged for every requested precision.
  // Lowering their precision requires SetPrecision, just as increasing it
  // does; N only approximates exact values or lowers arbitrary precision.
  if matches!(expr, Expr::Real(_)) {
    return Ok(expr.clone());
  }

  // BigFloat input with already-tracked precision: wolframscript clamps the
  // result precision to the input's. `N[1.012345...123, 50]` keeps the
  // 24-digit-equivalent precision marker the literal carried in, rather
  // than fabricating extra digits we don't have. Re-emit the same digits
  // with the original precision marker.
  if let Expr::BigFloat(digits, prec_f64) = expr {
    let prec_floor = if *prec_f64 > 0.0 { *prec_f64 } else { 0.0 };
    if precision > prec_floor {
      return Ok(Expr::BigFloat(digits.clone(), prec_floor));
    }
  }

  // The same for an arbitrary-precision complex number: N lowers its
  // precision but never raises it (`N[2.`30 - 2.`30 I, 60]` stays as it is).
  if !matches!(expr, Expr::BigFloat(..))
    && crate::functions::predicate_ast::is_complex_number(expr)
    && !crate::functions::math_ast::jacobi::contains_machine_real(expr)
    && let Ok(Expr::Real(current)) = precision_ast(std::slice::from_ref(expr))
    && current < precision
  {
    return Ok(expr.clone());
  }

  use astro_float::RoundingMode;

  let mut cc =
    crate::functions::math_ast::numerical::astro_consts().map_err(|e| {
      InterpreterError::EvaluationError(format!("BigFloat init error: {e}"))
    })?;
  let rm = RoundingMode::ToEven;

  // Compute at one extra 64-bit word above the nominal display precision
  // so astro-float's `convert_to_radix` always emits at least
  // `max_display_digits` decimal digits — without the extra word, e.g. a
  // 192-bit Sqrt[2] only yields 58 digits and N[Sqrt[2], 40] truncates one
  // digit short of Wolfram's 59-digit display.
  let bits = nominal_bits(prec_usize) + 64;

  // Try full conversion to BigFloat first (fast path for purely numeric expressions)
  if let Ok(result) = wl_bigfloat_expr(expr, precision, bits, rm, &mut cc) {
    Ok(result)
  } else {
    // Try complex BigFloat evaluation (handles expressions with I)
    if let Some(result) = n_complex_value(expr, precision, bits, rm, &mut cc) {
      return result;
    }
    // Fall back to partial evaluation: convert numeric sub-expressions
    // to arbitrary precision while leaving symbolic parts as-is
    n_eval_arbitrary_partial(expr, precision, bits, rm, &mut cc)
  }
}

/// Recursively apply arbitrary-precision evaluation to sub-expressions.
/// Numeric parts are converted to BigFloat; symbolic parts are left as-is.
fn n_eval_arbitrary_partial(
  expr: &Expr,
  precision: f64,
  bits: usize,
  rm: astro_float::RoundingMode,
  cc: &mut astro_float::Consts,
) -> Result<Expr, InterpreterError> {
  // An exact zero stays exact under `N[expr, p]` (Head Integer, Precision
  // Infinity), just like at the top level — `N[x == 0, 10]` is `x == 0`.
  if matches!(expr, Expr::Integer(0))
    || matches!(expr, Expr::BigInteger(n) if n.sign() == Sign::NoSign)
  {
    return Ok(Expr::Integer(0));
  }
  // The numbers in the body of a pure function are converted where they are.
  if let Expr::Function { body } | Expr::NamedFunction { body, .. } = expr {
    let body = Box::new(n_held_numbers_with(body, &|number| {
      n_eval_arbitrary(number, precision)
    }));
    return Ok(match expr {
      Expr::NamedFunction {
        params, bracketed, ..
      } => Expr::NamedFunction {
        params: params.clone(),
        body,
        bracketed: *bracketed,
      },
      _ => Expr::Function { body },
    });
  }
  // Lists are handled element-wise so nested lists (e.g. inside an
  // equation) pick up the precision tag too.
  if let Expr::List(items) = expr {
    let results: Result<Vec<Expr>, _> = items
      .iter()
      .map(|e| n_eval_arbitrary_partial(e, precision, bits, rm, cc))
      .collect();
    return Ok(Expr::List(results?.into()));
  }
  // A machine-precision Real already carries the maximum information
  // an f64 can hold — N cannot recover more digits from it, so leave
  // it alone (matches wolframscript: `N[F[1.2, 2/9], $MachinePrecision]`
  // keeps the `1.2` literal and only expands the rational `2/9`).
  if let Expr::Real(_) = expr {
    return Ok(expr.clone());
  }
  // BigFloat input with a lower precision tag: keep the original tag
  // — N can't manufacture digits the input didn't carry. Matches
  // wolframscript: `N[F[1.2\`3, 2/9], 5]` keeps the `1.2\`3` literal at
  // precision 3 while promoting only the rational to precision 5.
  if let Expr::BigFloat(_, prec_f64) = expr {
    let prec_in = if *prec_f64 > 0.0 { *prec_f64 } else { 0.0 };
    if precision > prec_in {
      return Ok(expr.clone());
    }
  }
  // If the whole expression can be converted to BigFloat, do it
  if let Ok(result) = wl_bigfloat_expr(expr, precision, bits, rm, cc) {
    return Ok(result);
  }
  // A numeric subexpression with a complex value is one unit too.
  if crate::functions::predicate_ast::is_numeric_q(expr)
    && let Some(result) = n_complex_value(expr, precision, bits, rm, cc)
  {
    return result;
  }
  // The numbers of a product are one number: `-(x/Pi)` has as many digits
  // as `x/Pi`.
  if !crate::syntax::contains_inexact(expr)
    && matches!(
      expr,
      Expr::FunctionCall { .. } | Expr::BinaryOp { .. } | Expr::UnaryOp { .. }
    )
  {
    let (numbers, others): (Vec<Expr>, Vec<Expr>) =
      crate::functions::polynomial_ast::collect_multiplicative_factors(expr)
        .into_iter()
        .partition(crate::functions::predicate_ast::is_numeric_q);
    let quotient = matches!(
      expr,
      Expr::BinaryOp {
        op: BinaryOperator::Divide,
        ..
      }
    );
    if (numbers.len() > 1 || quotient && !numbers.is_empty())
      && !others.is_empty()
    {
      let number = crate::functions::math_ast::times_ast(&numbers)?;
      let number = n_eval_arbitrary(&number, precision)?;
      let others = crate::functions::math_ast::times_ast(&others)?;
      let others = n_eval_arbitrary_partial(&others, precision, bits, rm, cc)?;
      return crate::functions::math_ast::times_ast(&[number, others]);
    }
  }

  match expr {
    Expr::FunctionCall { .. }
      if let Some(value) = user_n_value(expr, Some(precision))? =>
    {
      if matches!(value, Expr::Real(_)) {
        return Ok(value);
      }
      n_eval_arbitrary(&value, precision)
    }
    Expr::FunctionCall { name, .. } if is_n_held_head(name) => {
      Ok(crate::syntax::map_children(expr, &|e| {
        n_held_numbers_with(e, &|x| n_eval_arbitrary(x, precision))
      }))
    }
    Expr::FunctionCall { name, args } => {
      // Honor NHoldAll / NHoldFirst / NHoldRest so e.g. `N[Out[0], 50]`
      // doesn't recurse into Out's slot and rewrite the index as a
      // BigFloat. (Out has NHoldFirst; the `0` slot must stay literal.)
      let new_args: Result<Vec<Expr>, _> = args
        .iter()
        .enumerate()
        .map(|(i, a)| {
          if n_holds_arg(name, args, i) {
            Ok(a.clone())
          } else {
            n_eval_arbitrary_partial(a, precision, bits, rm, cc)
          }
        })
        .collect();
      let new_expr = Expr::FunctionCall {
        name: name.clone(),
        args: new_args?.into(),
      };
      // Try to re-evaluate after converting numeric args
      match crate::evaluator::evaluate_expr_to_expr(&new_expr) {
        Ok(result) => Ok(result),
        Err(_) => Ok(new_expr),
      }
    }
    Expr::BinaryOp { op, left, right } => {
      let l = n_eval_arbitrary_partial(left, precision, bits, rm, cc)?;
      let r = if keeps_exact_exponent(*op, right) {
        (**right).clone()
      } else {
        n_eval_arbitrary_partial(right, precision, bits, rm, cc)?
      };
      let result = binop(*op, l, r);
      // (A numeric denominator is divided by.)
      if *op == BinaryOperator::Divide {
        return crate::evaluator::evaluate_expr_to_expr(&result);
      }
      Ok(result)
    }
    // Comparison chains: N maps over the operands (`N[x == 1/3, 5]` →
    // `x == 0.33333`).
    Expr::Comparison {
      operands,
      operators,
    } => {
      let new_operands: Result<Vec<Expr>, _> = operands
        .iter()
        .map(|o| n_eval_arbitrary_partial(o, precision, bits, rm, cc))
        .collect();
      Ok(Expr::Comparison {
        operands: new_operands?,
        operators: operators.clone(),
      })
    }
    Expr::UnaryOp { op, operand } => {
      let inner = n_eval_arbitrary_partial(operand, precision, bits, rm, cc)?;
      Ok(Expr::UnaryOp {
        op: *op,
        operand: Box::new(inner),
      })
    }
    // The head of a curried call is numericized as well as its arguments.
    Expr::CurriedCall { func, args } => {
      crate::evaluator::evaluate_expr_to_expr(&Expr::CurriedCall {
        func: Box::new(n_eval_arbitrary_partial(
          func, precision, bits, rm, cc,
        )?),
        args: args
          .iter()
          .map(|a| n_eval_arbitrary_partial(a, precision, bits, rm, cc))
          .collect::<Result<_, _>>()?,
      })
    }
    Expr::Rule {
      pattern,
      replacement,
    } => Ok(Expr::Rule {
      pattern: pattern.clone(),
      replacement: Box::new(n_eval_arbitrary_partial(
        replacement,
        precision,
        bits,
        rm,
        cc,
      )?),
    }),
    // Identifier: check user-installed `N[sym, p] = value` rules. The
    // canonical LHS Wolfram stores under NValues is
    // `N[sym, {p., Infinity}]`; match on numeric `p` equal to (or below)
    // the requested precision. Also fire for "any-precision" LHS shapes
    // like `N[sym, _]` (Blank[]) or `N[sym, x_]` (Pattern[x, Blank[]]),
    // which match every requested precision.
    Expr::Identifier(_) => match user_n_value(expr, Some(precision))? {
      // A machine Real the rule supplies is the user's own value (the
      // `p_` bound by `N[a, p_] := p` arrives as one): keep it as is.
      Some(value @ Expr::Real(_)) => Ok(value),
      Some(value) => n_eval_arbitrary(&value, precision),
      None => Ok(expr.clone()),
    },
    // Other non-numeric expressions: leave as-is
    _ => Ok(expr.clone()),
  }
}

/// The value of a user NValue rule for `expr` — `N[a] = v`, `N[f[1]] = v`,
/// `N[f[x_]] := body`, stored under the NValues of `a` or `f` — at machine
/// precision (`precision` None) or at `precision` digits. The rule's
/// target is matched against `expr` as written, before its arguments are
/// numericized, as Wolfram does (`N[f[1]] = v` does not fire for `f[1.]`).
pub(crate) fn user_n_value(
  expr: &Expr,
  precision: Option<f64>,
) -> Result<Option<Expr>, InterpreterError> {
  let tag = match expr {
    Expr::Identifier(name) => name,
    Expr::FunctionCall { name, .. } => name,
    _ => return Ok(None),
  };
  let Some(entries) = crate::evaluator::assignment::N_VALUES
    .with(|m| m.borrow().get(tag).cloned())
  else {
    return Ok(None);
  };
  // Wolfram asks for the value at machine precision as
  // `N[expr, {$MachinePrecision, $MachinePrecision}]` and then
  // `N[expr, $MachinePrecision]`, and at `p` digits as `N[expr, p.]` and
  // then `N[expr, {p., Infinity}]`; each rule's left side is matched
  // against those calls in turn (so `N[c, p_?(# > 10 &)] := p` gives
  // `11.` for `N[c, 11]`). A literal `MachinePrecision` on a stored left
  // side stands for its value.
  let machine = Expr::Real(MACHINE_PRECISION_DIGITS);
  let candidates: Vec<Expr> = match precision {
    None => vec![
      Expr::List(vec![machine.clone(), machine.clone()].into()),
      machine,
    ],
    Some(p) => {
      let p = Expr::Real(p);
      vec![
        p.clone(),
        Expr::List(vec![p, Expr::Identifier("Infinity".to_string())].into()),
      ]
    }
  };
  let machine_symbol_to_value = |e: &Expr| -> Expr {
    match e {
      Expr::Identifier(s) if s == "MachinePrecision" => {
        Expr::Real(MACHINE_PRECISION_DIGITS)
      }
      Expr::List(items) => Expr::List(
        items
          .iter()
          .map(|i| match i {
            Expr::Identifier(s) if s == "MachinePrecision" => {
              Expr::Real(MACHINE_PRECISION_DIGITS)
            }
            other => other.clone(),
          })
          .collect(),
      ),
      other => other.clone(),
    }
  };
  for candidate in &candidates {
    let call = Expr::FunctionCall {
      name: "N".to_string(),
      args: vec![expr.clone(), candidate.clone()].into(),
    };
    for (lhs, rhs, _) in &entries {
      let Expr::FunctionCall { name, args } = lhs else {
        continue;
      };
      if name != "N" || args.len() != 2 {
        continue;
      }
      let pattern = Expr::FunctionCall {
        name: "N".to_string(),
        args: vec![args[0].clone(), machine_symbol_to_value(&args[1])].into(),
      };
      if let Some(bindings) =
        crate::evaluator::pattern_matching::match_pattern(&call, &pattern)
        && let Some(value) =
          crate::evaluator::pattern_matching::instantiate_replacement(
            rhs, &bindings,
          )?
      {
        return Ok(Some(value));
      }
    }
  }
  Ok(None)
}

/// `ProductLog[z]` or `ProductLog[k, z]` in the complex plane.
fn product_log_bigfloat(
  args: &[Expr],
  bits: usize,
  rm: astro_float::RoundingMode,
  cc: &mut astro_float::Consts,
) -> Result<(astro_float::BigFloat, astro_float::BigFloat), InterpreterError> {
  let no_value = || {
    InterpreterError::EvaluationError(
      "N: cannot evaluate ProductLog[...] to arbitrary precision".into(),
    )
  };
  let (branch, z) = match args {
    [z] => (0, z),
    [k, z] => {
      let k = expr_to_bigfloat(k, bits, rm, cc)?;
      (bigfloat_integer_value(&k).ok_or_else(no_value)?, z)
    }
    _ => return Err(no_value()),
  };
  let z = expr_to_complex_bigfloat(z, bits, rm, cc)?;
  super::lambert_bigfloat::lambert_w_bigfloat(branch, &z, bits, rm, cc)
    .ok_or_else(no_value)
}

/// Recursively convert an Expr to a BigFloat with the given precision.
pub fn expr_to_bigfloat(
  expr: &Expr,
  bits: usize,
  rm: astro_float::RoundingMode,
  cc: &mut astro_float::Consts,
) -> Result<astro_float::BigFloat, InterpreterError> {
  use astro_float::BigFloat;

  match expr {
    Expr::Integer(n) => Ok(BigFloat::from_i128(*n, bits)),
    Expr::BigInteger(n) => {
      // Only the leading `bits` (plus guard) bits can matter. Converting the
      // whole number to decimal is quadratic in its length (seconds for
      // `10^8092733`), so the top bits are converted and the binary
      // exponent shifted back afterwards.
      let total = n.bits() as usize;
      let keep = bits + 64;
      if total <= keep {
        let s = n.to_string();
        return Ok(BigFloat::parse(&s, astro_float::Radix::Dec, bits, rm, cc));
      }
      let shift = total - keep;
      let top: num_bigint::BigInt = n >> shift;
      let mut value = BigFloat::parse(
        &top.to_string(),
        astro_float::Radix::Dec,
        bits,
        rm,
        cc,
      );
      match (value.exponent(), astro_float::Exponent::try_from(shift)) {
        (Some(e), Ok(s)) if e.checked_add(s).is_some() => {
          value.set_exponent(e + s);
          Ok(value)
        }
        // Beyond the exponent range of a BigFloat.
        _ => Err(InterpreterError::EvaluationError(
          "integer exceeds the arbitrary-precision range".into(),
        )),
      }
    }
    Expr::Real(f) => Ok(
      crate::functions::math_ast::numerical::bigfloat_from_f64(*f, bits),
    ),
    Expr::BigFloat(digits, _) => {
      Ok(parse_bigfloat_digits(digits, bits, rm, cc))
    }
    // A variable holding `Pi`/`E`/`Degree` substitutes in as `Identifier`
    // rather than `Constant` (unlike a literal `Pi` token), so both variants
    // are accepted here — matching how GoldenRatio, EulerGamma, etc. below
    // already handle their `Identifier` form.
    Expr::Constant(name) | Expr::Identifier(name)
      if matches!(name.as_str(), "Pi" | "-Pi" | "E" | "Degree") =>
    {
      match name.as_str() {
        "Pi" | "-Pi" => {
          let pi = cc.pi(bits, rm);
          if name == "-Pi" { Ok(pi.neg()) } else { Ok(pi) }
        }
        "E" => Ok(cc.e(bits, rm)),
        "Degree" => {
          let pi = cc.pi(bits, rm);
          let d180 = BigFloat::from_i32(180, bits);
          Ok(pi.div(&d180, bits, rm))
        }
        _ => unreachable!(),
      }
    }
    Expr::Constant(name) => Err(InterpreterError::EvaluationError(format!(
      "N: cannot evaluate constant {name} to arbitrary precision"
    ))),
    Expr::Identifier(name) if name == "GoldenRatio" => {
      // GoldenRatio = (1 + Sqrt[5]) / 2
      let five = BigFloat::from_i32(5, bits);
      let sqrt5 = five.sqrt(bits, rm);
      let one = BigFloat::from_i32(1, bits);
      let numer = one.add(&sqrt5, bits, rm);
      let two = BigFloat::from_i32(2, bits);
      Ok(numer.div(&two, bits, rm))
    }
    Expr::Identifier(name) if name == "GoldenAngle" => {
      // GoldenAngle = Pi * (3 - Sqrt[5]); the subtraction cancels leading
      // bits, so work with guard bits and round at the end
      let wbits = bits + 64;
      let five = BigFloat::from_i32(5, wbits);
      let sqrt5 = five.sqrt(wbits, rm);
      let three = BigFloat::from_i32(3, wbits);
      let factor = three.sub(&sqrt5, wbits, rm);
      let pi = crate::functions::math_ast::numerical::astro_consts()
        .map_or_else(|_| BigFloat::from_i32(0, wbits), |mut c| c.pi(wbits, rm));
      Ok(pi.mul(&factor, bits, rm))
    }
    Expr::Identifier(name) if name == "EulerGamma" => {
      Ok(compute_euler_gamma(bits, rm, cc))
    }
    Expr::Identifier(name) if name == "Catalan" => {
      Ok(compute_catalan(bits, rm, cc))
    }
    Expr::Identifier(name) if name == "Glaisher" => {
      Ok(compute_glaisher(bits, rm, cc))
    }
    Expr::Identifier(name) if name == "Khinchin" => {
      Ok(compute_khinchin(bits, rm, cc))
    }
    // MachinePrecision = Log10[2^53] = 53 * Log10[2].
    // `N[MachinePrecision, 30]` should yield the arbitrary-precision
    // decimal expansion `15.9545897701910033463281614204`.
    Expr::Identifier(name) if name == "MachinePrecision" => {
      let two = BigFloat::from_i32(2, bits);
      let ten = BigFloat::from_i32(10, bits);
      let log2 = two.ln_fast(bits, rm, cc);
      let log10 = ten.ln_fast(bits, rm, cc);
      let log10_2 = log2.div(&log10, bits, rm);
      let fifty_three = BigFloat::from_i32(53, bits);
      Ok(fifty_three.mul(&log10_2, bits, rm))
    }
    Expr::UnaryOp {
      op: UnaryOperator::Minus,
      operand,
    } => {
      let val = expr_to_bigfloat(operand, bits, rm, cc)?;
      Ok(val.neg())
    }
    Expr::BinaryOp { op, left, right } => {
      // For integer exponents, use powi (repeated squaring) for efficiency
      if matches!(op, BinaryOperator::Power)
        && let Some(n) = try_as_integer(right)
      {
        let base = expr_to_bigfloat(left, bits, rm, cc)?;
        return Ok(bigfloat_powi(&base, n, bits, rm));
      }
      let l = expr_to_bigfloat(left, bits, rm, cc)?;
      let r = expr_to_bigfloat(right, bits, rm, cc)?;
      match op {
        BinaryOperator::Plus => Ok(l.add(&r, bits, rm)),
        BinaryOperator::Minus => Ok(l.sub(&r, bits, rm)),
        BinaryOperator::Times => Ok(l.mul(&r, bits, rm)),
        BinaryOperator::Divide => Ok(l.div(&r, bits, rm)),
        // A negative base under a non-integer exponent is complex: left to
        // `expr_to_complex_bigfloat` rather than computed as NaN
        BinaryOperator::Power if l.is_negative() => {
          Err(InterpreterError::EvaluationError(
            "N: complex power of a negative base".into(),
          ))
        }
        BinaryOperator::Power => Ok(l.pow_fast(&r, bits, rm, cc)),
        _ => Err(InterpreterError::EvaluationError(
          "N: unsupported binary operator for arbitrary precision".into(),
        )),
      }
    }
    Expr::FunctionCall { name, args } => {
      match name.as_str() {
        "Rational" if args.len() == 2 => {
          let n = expr_to_bigfloat(&args[0], bits, rm, cc)?;
          let d = expr_to_bigfloat(&args[1], bits, rm, cc)?;
          Ok(n.div(&d, bits, rm))
        }
        // Root[f, k] / Root[f, k, 0] — Newton-refine the (real) k-th root
        // to `bits` of precision, e.g. `N[Root[#^3 - # - 1 &, 1], 30]` (the
        // plastic constant).
        "Root" if args.len() == 2 || args.len() == 3 => {
          root_n_eval_arbitrary(&args[0], &args[1], bits, rm).ok_or_else(|| {
            InterpreterError::EvaluationError(
              "N: cannot evaluate Root[…] to arbitrary precision".into(),
            )
          })
        }
        // Conjugate roots leave no imaginary part but noise.
        "RootSum" => {
          let (re, im) = root_sum_bigfloat(args, bits, rm, cc)?;
          let real = im.is_zero()
            || match (re.exponent(), im.exponent()) {
              (Some(r), Some(i)) => {
                i64::from(i) < i64::from(r) - bits as i64 / 2
              }
              _ => false,
            };
          if real {
            Ok(re)
          } else {
            Err(InterpreterError::EvaluationError(
              "N: the RootSum is not real".into(),
            ))
          }
        }
        "Sqrt" if args.len() == 1 => {
          let v = expr_to_bigfloat(&args[0], bits, rm, cc)?;
          Ok(v.sqrt(bits, rm))
        }
        "Sin" if args.len() == 1 => {
          let v = expr_to_bigfloat(&args[0], bits, rm, cc)?;
          Ok(v.sin(bits, rm, cc))
        }
        "Cos" if args.len() == 1 => {
          let v = expr_to_bigfloat(&args[0], bits, rm, cc)?;
          Ok(v.cos(bits, rm, cc))
        }
        "Tan" if args.len() == 1 => {
          let v = expr_to_bigfloat(&args[0], bits, rm, cc)?;
          Ok(v.tan(bits, rm, cc))
        }
        "Exp" if args.len() == 1 => {
          let v = expr_to_bigfloat(&args[0], bits, rm, cc)?;
          Ok(v.exp_fast(bits, rm, cc))
        }
        "Log" if args.len() == 1 => {
          let v = expr_to_bigfloat(&args[0], bits, rm, cc)?;
          Ok(v.ln_fast(bits, rm, cc))
        }
        "Log" if args.len() == 2 => {
          let base = expr_to_bigfloat(&args[0], bits, rm, cc)?;
          let val = expr_to_bigfloat(&args[1], bits, rm, cc)?;
          Ok(val.log(&base, bits, rm, cc))
        }
        "Abs" if args.len() == 1 => {
          let v = expr_to_bigfloat(&args[0], bits, rm, cc)?;
          Ok(v.abs())
        }
        "Sinh" if args.len() == 1 => {
          let v = expr_to_bigfloat(&args[0], bits, rm, cc)?;
          Ok(v.sinh(bits, rm, cc))
        }
        "Cosh" if args.len() == 1 => {
          let v = expr_to_bigfloat(&args[0], bits, rm, cc)?;
          Ok(v.cosh(bits, rm, cc))
        }
        "Tanh" if args.len() == 1 => {
          let v = expr_to_bigfloat(&args[0], bits, rm, cc)?;
          Ok(v.tanh(bits, rm, cc))
        }
        "ArcSin" if args.len() == 1 => {
          let v = expr_to_bigfloat(&args[0], bits, rm, cc)?;
          Ok(v.asin(bits, rm, cc))
        }
        "ArcCos" if args.len() == 1 => {
          let v = expr_to_bigfloat(&args[0], bits, rm, cc)?;
          Ok(v.acos(bits, rm, cc))
        }
        "ArcTan" if args.len() == 1 => {
          let v = expr_to_bigfloat(&args[0], bits, rm, cc)?;
          Ok(v.atan(bits, rm, cc))
        }
        "ArcSinh" if args.len() == 1 => {
          let v = expr_to_bigfloat(&args[0], bits, rm, cc)?;
          Ok(v.asinh(bits, rm, cc))
        }
        "ArcCosh" if args.len() == 1 => {
          let v = expr_to_bigfloat(&args[0], bits, rm, cc)?;
          Ok(v.acosh(bits, rm, cc))
        }
        "ArcTanh" if args.len() == 1 => {
          let v = expr_to_bigfloat(&args[0], bits, rm, cc)?;
          Ok(v.atanh(bits, rm, cc))
        }
        // The reciprocal circular/hyperbolic functions and the inverses of
        // the reciprocals. astro-float has no primitive for any of them, but
        // each is one `1/x` away from a primitive that it does have — and
        // leaving them out is what made `N[Coth[1], 20]` come back as
        // `Coth[1.`20.]`.
        // The degree-argument trig functions: f[x Degree].
        "SinDegrees" | "CosDegrees" | "TanDegrees" | "CotDegrees"
        | "SecDegrees" | "CscDegrees"
          if args.len() == 1 =>
        {
          let radians = Expr::FunctionCall {
            name: name.trim_end_matches("Degrees").to_string(),
            args: vec![Expr::FunctionCall {
              name: "Times".to_string(),
              args: vec![args[0].clone(), Expr::Constant("Degree".to_string())]
                .into(),
            }]
            .into(),
          };
          expr_to_bigfloat(&radians, bits, rm, cc)
        }
        "Cot" | "Sec" | "Csc" | "Coth" | "Sech" | "Csch" if args.len() == 1 => {
          let v = expr_to_bigfloat(&args[0], bits, rm, cc)?;
          // `Cot`/`Coth` go through `Cos/Sin` and `Cosh/Sinh` rather than
          // `1/Tan`: reciprocating an already-rounded tangent costs a unit
          // in the last displayed digit against wolframscript.
          let (num, den) = match name.as_str() {
            "Cot" => (v.cos(bits, rm, cc), v.sin(bits, rm, cc)),
            "Sec" => (BigFloat::from_i32(1, bits), v.cos(bits, rm, cc)),
            "Csc" => (BigFloat::from_i32(1, bits), v.sin(bits, rm, cc)),
            "Coth" => (v.cosh(bits, rm, cc), v.sinh(bits, rm, cc)),
            "Sech" => (BigFloat::from_i32(1, bits), v.cosh(bits, rm, cc)),
            _ => (BigFloat::from_i32(1, bits), v.sinh(bits, rm, cc)),
          };
          Ok(num.div(&den, bits, rm))
        }
        "ArcCot" | "ArcSec" | "ArcCsc" | "ArcCoth" | "ArcSech" | "ArcCsch"
          if args.len() == 1 =>
        {
          let v = expr_to_bigfloat(&args[0], bits, rm, cc)?;
          let r = BigFloat::from_i32(1, bits).div(&v, bits, rm);
          Ok(match name.as_str() {
            "ArcCot" => r.atan(bits, rm, cc),
            "ArcSec" => r.acos(bits, rm, cc),
            "ArcCsc" => r.asin(bits, rm, cc),
            "ArcCoth" => r.atanh(bits, rm, cc),
            "ArcSech" => r.acosh(bits, rm, cc),
            _ => r.asinh(bits, rm, cc),
          })
        }
        "Zeta" | "HurwitzZeta" if !args.is_empty() && args.len() <= 2 => {
          let sv = expr_to_bigfloat(&args[0], bits, rm, cc)?;
          let av = match args.get(1) {
            Some(a) => expr_to_bigfloat(a, bits, rm, cc)?,
            None => BigFloat::from_i32(1, bits),
          };
          // HurwitzZeta has a pole at every non-positive integer a when
          // s > 0 (the k = -a term); Zeta leaves that term out.
          let hurwitz_pole = name == "HurwitzZeta"
            && av.fract().is_zero()
            && !av.is_positive()
            && sv.is_positive();
          (!hurwitz_pole)
            .then(|| {
              hurwitz_zeta_bigfloat(
                &sv,
                &av,
                name == "HurwitzZeta",
                bits,
                rm,
                cc,
              )
            })
            .flatten()
            .ok_or_else(|| {
              InterpreterError::EvaluationError(format!(
                "N: cannot evaluate {name}[...] to arbitrary precision"
              ))
            })
        }
        "PolyGamma" if !args.is_empty() && args.len() <= 2 => {
          let (n, z) = match &args[..] {
            [z] => (Some(0), z),
            [n, z] => (polygamma_order(n), z),
            _ => unreachable!(),
          };
          let z = expr_to_bigfloat(z, bits, rm, cc)?;
          n.and_then(|n| polygamma_bigfloat(n, &z, bits, rm, cc))
            .ok_or_else(|| {
              InterpreterError::EvaluationError(
                "N: cannot evaluate PolyGamma[...] to arbitrary precision"
                  .into(),
              )
            })
        }
        // HarmonicNumber[x, r] = Zeta[r] - HurwitzZeta[r, x + 1], and
        // PolyGamma[x + 1] + EulerGamma at r = 1; real x > -1.
        "HarmonicNumber" if (1..=2).contains(&args.len()) => {
          let x = expr_to_bigfloat(&args[0], bits, rm, cc)?;
          let r = match args.get(1) {
            Some(r) => expr_to_bigfloat(r, bits, rm, cc)?,
            None => BigFloat::from_i32(1, bits),
          };
          harmonic_number_bigfloat(&x, &r, bits, rm, cc).ok_or_else(|| {
            InterpreterError::EvaluationError(
              "N: cannot evaluate HarmonicNumber[...] to arbitrary precision"
                .into(),
            )
          })
        }
        "OwenT" if args.len() == 2 => {
          let h = expr_to_bigfloat(&args[0], bits, rm, cc)?;
          let a = expr_to_bigfloat(&args[1], bits, rm, cc)?;
          owen_t_bigfloat(&h, &a, bits, rm, cc).ok_or_else(|| {
            InterpreterError::EvaluationError(
              "N: cannot evaluate OwenT[...] to arbitrary precision".into(),
            )
          })
        }
        "MittagLefflerE" if (2..=3).contains(&args.len()) => {
          let vals = args
            .iter()
            .map(|a| expr_to_bigfloat(a, bits, rm, cc))
            .collect::<Result<Vec<_>, _>>()?;
          let one = BigFloat::from_i32(1, bits);
          let (a, b, z) = match vals.as_slice() {
            [a, z] => (a, &one, z),
            [a, b, z] => (a, b, z),
            _ => unreachable!(),
          };
          crate::functions::math_ast::mittag_leffler_bigfloat(
            a, b, z, bits, rm, cc,
          )
          .ok_or_else(|| {
            InterpreterError::EvaluationError(
              "N: cannot evaluate MittagLefflerE[...] to arbitrary precision"
                .into(),
            )
          })
        }
        // Gudermannian[x] = 2 ArcTan[Tanh[x/2]].
        "ProductLog" if matches!(args.len(), 1 | 2) => {
          let (re, im) = product_log_bigfloat(args, bits, rm, cc)?;
          if !im.is_zero() {
            return Err(InterpreterError::EvaluationError(
              "N: complex value".into(),
            ));
          }
          Ok(re)
        }
        "Gudermannian" if args.len() == 1 => {
          let x = expr_to_bigfloat(&args[0], bits, rm, cc)?;
          let half = x.div(&BigFloat::from_i32(2, bits), bits, rm);
          Ok(half.tanh(bits, rm, cc).atan(bits, rm, cc).mul(
            &BigFloat::from_i32(2, bits),
            bits,
            rm,
          ))
        }
        // Elliptic integrals of the first kind and the inverse Jacobi
        // functions at real arguments (elliptic_bigfloat.rs).
        "EllipticK" | "EllipticF" | "EllipticPi" | "InverseJacobiSN"
        | "InverseJacobiCN" | "InverseJacobiDN" | "InverseJacobiCD"
        | "InverseJacobiSC" | "InverseJacobiCS" | "InverseJacobiSD"
        | "InverseJacobiDS" | "InverseJacobiNS" | "InverseJacobiNC"
        | "InverseJacobiND" | "InverseJacobiDC" => {
          let (re, im) =
            elliptic_first_kind_bigfloat(name, args, bits, rm, cc)?;
          if !im.is_zero() {
            return Err(InterpreterError::EvaluationError(
              "N: complex value".into(),
            ));
          }
          Ok(re)
        }
        "Binomial" if args.len() == 2 => {
          let n = expr_to_bigfloat(&args[0], bits, rm, cc)?;
          let k = expr_to_bigfloat(&args[1], bits, rm, cc)?;
          binomial_bigfloat(&n, &k, bits, rm, cc)
        }
        // Multinomial[n1, …, nm] = Π_j Binomial[n1 + … + nj, nj].
        "Multinomial" => {
          let mut total = BigFloat::from_i32(0, bits);
          let mut result = BigFloat::from_i32(1, bits);
          for arg in args {
            let n = expr_to_bigfloat(arg, bits, rm, cc)?;
            total = total.add(&n, bits, rm);
            let b = binomial_bigfloat(&total, &n, bits, rm, cc)?;
            result = result.mul(&b, bits, rm);
          }
          Ok(result)
        }
        "LogGamma" if args.len() == 1 => {
          let z = expr_to_bigfloat(&args[0], bits, rm, cc)?;
          Ok(gamma_bigfloat(&z, bits, rm, cc).ln_fast(bits, rm, cc))
        }
        "Plus" => {
          // Evaluated Plus[a, b, c, ...] as a function call
          let mut result = BigFloat::from_i32(0, bits);
          for arg in args {
            let v = expr_to_bigfloat(arg, bits, rm, cc)?;
            result = result.add(&v, bits, rm);
          }
          Ok(result)
        }
        "Times" => {
          let mut result = BigFloat::from_i32(1, bits);
          for arg in args {
            let v = expr_to_bigfloat(arg, bits, rm, cc)?;
            result = result.mul(&v, bits, rm);
          }
          Ok(result)
        }
        "Power" if args.len() == 2 => {
          if let Some(n) = try_as_integer(&args[1]) {
            let base = expr_to_bigfloat(&args[0], bits, rm, cc)?;
            return Ok(bigfloat_powi(&base, n, bits, rm));
          }
          let base = expr_to_bigfloat(&args[0], bits, rm, cc)?;
          if base.is_negative() {
            return Err(InterpreterError::EvaluationError(
              "N: complex power of a negative base".into(),
            ));
          }
          let exp = expr_to_bigfloat(&args[1], bits, rm, cc)?;
          Ok(base.pow_fast(&exp, bits, rm, cc))
        }
        "AiryAi" | "AiryBi" | "AiryAiPrime" | "AiryBiPrime"
          if args.len() == 1 =>
        {
          use crate::functions::math_ast::bessel_bigfloat::{
            AiryKind, airy_bigfloat,
          };
          let kind = match name.as_str() {
            "AiryAi" => AiryKind::Ai,
            "AiryBi" => AiryKind::Bi,
            "AiryAiPrime" => AiryKind::AiPrime,
            _ => AiryKind::BiPrime,
          };
          let x = expr_to_bigfloat(&args[0], bits, rm, cc)?;
          airy_bigfloat(kind, &x, bits, rm, cc).ok_or_else(|| {
            InterpreterError::EvaluationError(format!("N: {name}[0] is exact"))
          })
        }
        "BesselJ" | "BesselY" | "BesselI" | "BesselK" if args.len() == 2 => {
          use crate::functions::math_ast::bessel_bigfloat::{
            BesselKind, bessel_bigfloat,
          };
          let kind = match name.as_str() {
            "BesselJ" => BesselKind::J,
            "BesselY" => BesselKind::Y,
            "BesselI" => BesselKind::I,
            _ => BesselKind::K,
          };
          let nu = expr_to_bigfloat(&args[0], bits, rm, cc)?;
          let x = expr_to_bigfloat(&args[1], bits, rm, cc)?;
          bessel_bigfloat(kind, &nu, &x, bits, rm, cc).ok_or_else(|| {
            InterpreterError::EvaluationError(format!(
              "N: {name}[...] needs a positive argument here"
            ))
          })
        }
        "Gamma" if args.len() == 1 => {
          let z = expr_to_bigfloat(&args[0], bits, rm, cc)?;
          Ok(gamma_bigfloat(&z, bits, rm, cc))
        }
        // z! = Gamma[z + 1]
        "Factorial" if args.len() == 1 => {
          let z = expr_to_bigfloat(&args[0], bits, rm, cc)?;
          let z = z.add(&BigFloat::from_i32(1, bits), bits, rm);
          Ok(gamma_bigfloat(&z, bits, rm, cc))
        }
        // Non-integer degrees of the orthogonal-polynomial family (integer
        // degrees expand to exact polynomials before N sees them).
        "LegendreP"
        | "LaguerreL"
        | "HermiteH"
        | "Fibonacci"
        | "QPochhammer"
        | "Hypergeometric1F1"
        | "Hypergeometric0F1"
        | "Hypergeometric0F1Regularized"
        | "FresnelS"
        | "FresnelC"
        | "LogisticSigmoid"
          if (1..=3).contains(&args.len()) =>
        {
          let v: Vec<BigFloat> = args
            .iter()
            .map(|a| expr_to_bigfloat(a, bits, rm, cc))
            .collect::<Result<_, _>>()?;
          crate::functions::math_ast::orthogonal_bigfloat::orthogonal_bigfloat(
            name, &v, bits, rm, cc,
          )
          .ok_or_else(|| {
            InterpreterError::EvaluationError(format!(
              "N: cannot evaluate {name}[...] to arbitrary precision"
            ))
          })
        }
        "Erf" if args.len() == 1 => {
          let x = expr_to_bigfloat(&args[0], bits, rm, cc)?;
          Ok(bigfloat_erf(&x, bits, rm, cc))
        }
        "Erfc" if args.len() == 1 => {
          let x = expr_to_bigfloat(&args[0], bits, rm, cc)?;
          Ok(bigfloat_erfc(&x, bits, rm, cc))
        }
        "Erfi" if args.len() == 1 => {
          let x = expr_to_bigfloat(&args[0], bits, rm, cc)?;
          Ok(bigfloat_erfi(&x, bits, rm, cc))
        }
        "ExpIntegralEi" if args.len() == 1 => {
          let x = expr_to_bigfloat(&args[0], bits, rm, cc)?;
          crate::functions::math_ast::exp_integral_ei_bigfloat(&x, bits, rm, cc)
            .ok_or_else(|| {
              InterpreterError::EvaluationError(
                "N: ExpIntegralEi has a pole at 0".into(),
              )
            })
        }
        // The real-valued cases of the exponential-integral family; a
        // complex value (negative argument) goes through the complex path.
        "ExpIntegralE" | "LogIntegral" | "Gamma" | "PolyLog" => {
          let (re, im) =
            exp_integral_family_bigfloat(name, args, bits, rm, cc)?;
          if im.is_zero() {
            Ok(re)
          } else {
            Err(InterpreterError::EvaluationError(format!(
              "N: {name}[...] is complex here"
            )))
          }
        }
        "ChampernowneNumber" if args.len() <= 1 => {
          let base = match args.first() {
            None => 10,
            Some(Expr::Integer(b)) if *b >= 2 => *b,
            _ => {
              return Err(InterpreterError::EvaluationError(
                "N: invalid ChampernowneNumber base".into(),
              ));
            }
          };
          Ok(compute_champernowne(base, bits, rm, cc))
        }
        _ => Err(InterpreterError::EvaluationError(format!(
          "N: cannot evaluate {name}[...] to arbitrary precision"
        ))),
      }
    }
    _ => Err(InterpreterError::EvaluationError(format!(
      "N: cannot evaluate expression to arbitrary precision: {}",
      expr_to_string(expr)
    ))),
  }
}

/// `z^w` for complex arbitrary-precision `z` and `w`. An integer exponent
/// multiplies out exactly (a negative one through the reciprocal); any other
/// is `exp(w log z)` on the principal branch, `log z = ln|z| + i arg z`.
fn complex_bigfloat_pow(
  (zr, zi): (&astro_float::BigFloat, &astro_float::BigFloat),
  (wr, wi): (&astro_float::BigFloat, &astro_float::BigFloat),
  integer_exponent: Option<i128>,
  bits: usize,
  rm: astro_float::RoundingMode,
  cc: &mut astro_float::Consts,
) -> Result<(astro_float::BigFloat, astro_float::BigFloat), InterpreterError> {
  use astro_float::BigFloat;
  let zero = || BigFloat::from_i32(0, bits);
  let mul = |(ar, ai): (&BigFloat, &BigFloat),
             (br, bi): (&BigFloat, &BigFloat)| {
    (
      ar.mul(br, bits, rm).sub(&ai.mul(bi, bits, rm), bits, rm),
      ar.mul(bi, bits, rm).add(&ai.mul(br, bits, rm), bits, rm),
    )
  };
  if let Some(n) = integer_exponent {
    if zi.is_zero() {
      return Ok((bigfloat_powi(zr, n, bits, rm), zero()));
    }
    // Repeated squaring on the complex base
    let (mut br, mut bi) = if n < 0 {
      let denom = zr.mul(zr, bits, rm).add(&zi.mul(zi, bits, rm), bits, rm);
      (zr.div(&denom, bits, rm), zi.neg().div(&denom, bits, rm))
    } else {
      (zr.clone(), zi.clone())
    };
    let mut k = n.unsigned_abs();
    let (mut rr, mut ri) = (BigFloat::from_i32(1, bits), zero());
    while k > 0 {
      if k & 1 == 1 {
        (rr, ri) = mul((&rr, &ri), (&br, &bi));
      }
      (br, bi) = mul((&br, &bi), (&br, &bi));
      k >>= 1;
    }
    return Ok((rr, ri));
  }
  if zr.is_zero() && zi.is_zero() {
    if wr.is_positive() {
      return Ok((zero(), zero()));
    }
    return Err(InterpreterError::EvaluationError(
      "N: 0 to a non-positive power".into(),
    ));
  }
  // arg z, quadrant by quadrant
  let pi = cc.pi(bits, rm);
  let arg = if zr.is_zero() {
    let half_pi = pi.div(&BigFloat::from_i32(2, bits), bits, rm);
    if zi.is_negative() {
      half_pi.neg()
    } else {
      half_pi
    }
  } else {
    let base = zi.div(zr, bits, rm).atan(bits, rm, cc);
    if zr.is_positive() {
      base
    } else if zi.is_negative() {
      base.sub(&pi, bits, rm)
    } else {
      base.add(&pi, bits, rm)
    }
  };
  let modulus_sq = zr.mul(zr, bits, rm).add(&zi.mul(zi, bits, rm), bits, rm);
  let ln_modulus = modulus_sq.ln_fast(bits, rm, cc).div(
    &BigFloat::from_i32(2, bits),
    bits,
    rm,
  );
  // w log z
  let (er, ei) = mul((wr, wi), (&ln_modulus, &arg));
  let scale = er.exp_fast(bits, rm, cc);
  Ok((
    scale.mul(&ei.cos(bits, rm, cc), bits, rm),
    scale.mul(&ei.sin(bits, rm, cc), bits, rm),
  ))
}

/// Convert an expression to a complex (BigFloat, BigFloat) pair with given precision.
/// Returns (real_part, imaginary_part) as BigFloats.
/// Handles expressions involving the imaginary unit I.
fn expr_to_complex_bigfloat(
  expr: &Expr,
  bits: usize,
  rm: astro_float::RoundingMode,
  cc: &mut astro_float::Consts,
) -> Result<(astro_float::BigFloat, astro_float::BigFloat), InterpreterError> {
  use astro_float::BigFloat;

  // Fast path: if purely real, delegate (a NaN means a real function left
  // its domain, e.g. Log of a negative sum, and the value is complex)
  if let Ok(val) = expr_to_bigfloat(expr, bits, rm, cc)
    && !val.is_nan()
  {
    return Ok((val, BigFloat::from_i32(0, bits)));
  }

  match expr {
    // I → (0, 1)
    Expr::Identifier(name) if name == "I" => {
      Ok((BigFloat::from_i32(0, bits), BigFloat::from_i32(1, bits)))
    }
    // Unary minus
    Expr::UnaryOp {
      op: UnaryOperator::Minus,
      operand,
    } => {
      let (re, im) = expr_to_complex_bigfloat(operand, bits, rm, cc)?;
      Ok((re.neg(), im.neg()))
    }
    // Binary operations
    Expr::BinaryOp { op, left, right } => {
      let (lr, li) = expr_to_complex_bigfloat(left, bits, rm, cc)?;
      let (rr, ri) = expr_to_complex_bigfloat(right, bits, rm, cc)?;
      match op {
        BinaryOperator::Plus => {
          Ok((lr.add(&rr, bits, rm), li.add(&ri, bits, rm)))
        }
        BinaryOperator::Minus => {
          Ok((lr.sub(&rr, bits, rm), li.sub(&ri, bits, rm)))
        }
        BinaryOperator::Times => {
          // (lr + li*i) * (rr + ri*i) = (lr*rr - li*ri) + (lr*ri + li*rr)*i
          let re = lr.mul(&rr, bits, rm).sub(&li.mul(&ri, bits, rm), bits, rm);
          let im = lr.mul(&ri, bits, rm).add(&li.mul(&rr, bits, rm), bits, rm);
          Ok((re, im))
        }
        BinaryOperator::Divide => {
          // (lr + li*i) / (rr + ri*i)
          let denom =
            rr.mul(&rr, bits, rm).add(&ri.mul(&ri, bits, rm), bits, rm);
          let re = lr.mul(&rr, bits, rm).add(&li.mul(&ri, bits, rm), bits, rm);
          let im = li.mul(&rr, bits, rm).sub(&lr.mul(&ri, bits, rm), bits, rm);
          Ok((re.div(&denom, bits, rm), im.div(&denom, bits, rm)))
        }
        BinaryOperator::Power => complex_bigfloat_pow(
          (&lr, &li),
          (&rr, &ri),
          try_as_integer(right),
          bits,
          rm,
          cc,
        ),
        _ => Err(InterpreterError::EvaluationError(
          "N: unsupported binary operator for complex arbitrary precision"
            .into(),
        )),
      }
    }
    // Function calls
    Expr::FunctionCall { name, args } => match name.as_str() {
      // A complex `Root[f, k]`: the real case is `expr_to_bigfloat`'s.
      "Root" if args.len() == 2 || args.len() == 3 => {
        root_n_eval_arbitrary_complex(&args[0], &args[1], bits, rm).ok_or_else(
          || {
            InterpreterError::EvaluationError(
              "N: cannot evaluate Root[…] to arbitrary precision".into(),
            )
          },
        )
      }
      "RootSum" => root_sum_bigfloat(args, bits, rm, cc),
      "Times" => {
        let mut result =
          (BigFloat::from_i32(1, bits), BigFloat::from_i32(0, bits));
        for arg in args {
          let (rr, ri) = expr_to_complex_bigfloat(arg, bits, rm, cc)?;
          let (lr, li) = result;
          let re = lr.mul(&rr, bits, rm).sub(&li.mul(&ri, bits, rm), bits, rm);
          let im = lr.mul(&ri, bits, rm).add(&li.mul(&rr, bits, rm), bits, rm);
          result = (re, im);
        }
        Ok(result)
      }
      "Plus" => {
        let mut result =
          (BigFloat::from_i32(0, bits), BigFloat::from_i32(0, bits));
        for arg in args {
          let (rr, ri) = expr_to_complex_bigfloat(arg, bits, rm, cc)?;
          result = (result.0.add(&rr, bits, rm), result.1.add(&ri, bits, rm));
        }
        Ok(result)
      }
      "Complex" if args.len() == 2 => {
        let re = expr_to_bigfloat(&args[0], bits, rm, cc)?;
        let im = expr_to_bigfloat(&args[1], bits, rm, cc)?;
        Ok((re, im))
      }
      "Sin" if args.len() == 1 => {
        let (a, b) = expr_to_complex_bigfloat(&args[0], bits, rm, cc)?;
        // sin(a+bi) = sin(a)*cosh(b) + i*cos(a)*sinh(b)
        let sin_a = a.sin(bits, rm, cc);
        let cos_a = a.cos(bits, rm, cc);
        let cosh_b = b.cosh(bits, rm, cc);
        let sinh_b = b.sinh(bits, rm, cc);
        Ok((sin_a.mul(&cosh_b, bits, rm), cos_a.mul(&sinh_b, bits, rm)))
      }
      "Cos" if args.len() == 1 => {
        let (a, b) = expr_to_complex_bigfloat(&args[0], bits, rm, cc)?;
        // cos(a+bi) = cos(a)*cosh(b) - i*sin(a)*sinh(b)
        let sin_a = a.sin(bits, rm, cc);
        let cos_a = a.cos(bits, rm, cc);
        let cosh_b = b.cosh(bits, rm, cc);
        let sinh_b = b.sinh(bits, rm, cc);
        Ok((
          cos_a.mul(&cosh_b, bits, rm),
          sin_a.mul(&sinh_b, bits, rm).neg(),
        ))
      }
      "Tan" if args.len() == 1 => {
        let (a, b) = expr_to_complex_bigfloat(&args[0], bits, rm, cc)?;
        // tan(z) = sin(z)/cos(z)
        let sin_a = a.sin(bits, rm, cc);
        let cos_a = a.cos(bits, rm, cc);
        let cosh_b = b.cosh(bits, rm, cc);
        let sinh_b = b.sinh(bits, rm, cc);
        // sin(z) = sin(a)*cosh(b) + i*cos(a)*sinh(b)
        let sr = sin_a.mul(&cosh_b, bits, rm);
        let si = cos_a.mul(&sinh_b, bits, rm);
        // cos(z) = cos(a)*cosh(b) - i*sin(a)*sinh(b)
        let cr = cos_a.mul(&cosh_b, bits, rm);
        let ci = sin_a.mul(&sinh_b, bits, rm).neg();
        // (sr + si*i) / (cr + ci*i)
        let denom = cr.mul(&cr, bits, rm).add(&ci.mul(&ci, bits, rm), bits, rm);
        let re = sr.mul(&cr, bits, rm).add(&si.mul(&ci, bits, rm), bits, rm);
        let im = si.mul(&cr, bits, rm).sub(&sr.mul(&ci, bits, rm), bits, rm);
        Ok((re.div(&denom, bits, rm), im.div(&denom, bits, rm)))
      }
      "Exp" if args.len() == 1 => {
        let (a, b) = expr_to_complex_bigfloat(&args[0], bits, rm, cc)?;
        // exp(a+bi) = exp(a)*(cos(b) + i*sin(b))
        let exp_a = a.exp_fast(bits, rm, cc);
        let cos_b = b.cos(bits, rm, cc);
        let sin_b = b.sin(bits, rm, cc);
        Ok((exp_a.mul(&cos_b, bits, rm), exp_a.mul(&sin_b, bits, rm)))
      }
      "Sinh" if args.len() == 1 => {
        let (a, b) = expr_to_complex_bigfloat(&args[0], bits, rm, cc)?;
        // sinh(a+bi) = sinh(a)*cos(b) + i*cosh(a)*sin(b)
        let sinh_a = a.sinh(bits, rm, cc);
        let cosh_a = a.cosh(bits, rm, cc);
        let cos_b = b.cos(bits, rm, cc);
        let sin_b = b.sin(bits, rm, cc);
        Ok((sinh_a.mul(&cos_b, bits, rm), cosh_a.mul(&sin_b, bits, rm)))
      }
      "Cosh" if args.len() == 1 => {
        let (a, b) = expr_to_complex_bigfloat(&args[0], bits, rm, cc)?;
        // cosh(a+bi) = cosh(a)*cos(b) + i*sinh(a)*sin(b)
        let sinh_a = a.sinh(bits, rm, cc);
        let cosh_a = a.cosh(bits, rm, cc);
        let cos_b = b.cos(bits, rm, cc);
        let sin_b = b.sin(bits, rm, cc);
        Ok((cosh_a.mul(&cos_b, bits, rm), sinh_a.mul(&sin_b, bits, rm)))
      }
      "Tanh" if args.len() == 1 => {
        let (a, b) = expr_to_complex_bigfloat(&args[0], bits, rm, cc)?;
        // tanh(z) = sinh(z)/cosh(z)
        let sinh_a = a.sinh(bits, rm, cc);
        let cosh_a = a.cosh(bits, rm, cc);
        let cos_b = b.cos(bits, rm, cc);
        let sin_b = b.sin(bits, rm, cc);
        let sr = sinh_a.mul(&cos_b, bits, rm);
        let si = cosh_a.mul(&sin_b, bits, rm);
        let cr = cosh_a.mul(&cos_b, bits, rm);
        let ci = sinh_a.mul(&sin_b, bits, rm);
        let denom = cr.mul(&cr, bits, rm).add(&ci.mul(&ci, bits, rm), bits, rm);
        let re = sr.mul(&cr, bits, rm).add(&si.mul(&ci, bits, rm), bits, rm);
        let im = si.mul(&cr, bits, rm).sub(&sr.mul(&ci, bits, rm), bits, rm);
        Ok((re.div(&denom, bits, rm), im.div(&denom, bits, rm)))
      }
      "Log" if args.len() == 1 => {
        let (a, b) = expr_to_complex_bigfloat(&args[0], bits, rm, cc)?;
        // log(a+bi) = ln(|z|) + i*arg(z)
        // |z| = sqrt(a^2 + b^2), arg(z) = atan2(b, a)
        let abs_sq = a.mul(&a, bits, rm).add(&b.mul(&b, bits, rm), bits, rm);
        let abs_val = abs_sq.sqrt(bits, rm);
        let ln_abs = abs_val.ln_fast(bits, rm, cc);
        // atan2(b, a) implemented using atan
        let arg = if a.is_zero() {
          let half_pi =
            cc.pi(bits, rm).div(&BigFloat::from_i32(2, bits), bits, rm);
          if b.is_negative() {
            half_pi.neg()
          } else {
            half_pi
          }
        } else if a.is_negative() {
          let atan_val = b.div(&a, bits, rm).atan(bits, rm, cc);
          if b.is_negative() {
            atan_val.sub(&cc.pi(bits, rm), bits, rm)
          } else {
            atan_val.add(&cc.pi(bits, rm), bits, rm)
          }
        } else {
          b.div(&a, bits, rm).atan(bits, rm, cc)
        };
        Ok((ln_abs, arg))
      }
      "Sqrt" if args.len() == 1 => {
        // sqrt(a+bi) = sqrt((|z|+a)/2) + i*sign(b)*sqrt((|z|-a)/2)
        let (a, b) = expr_to_complex_bigfloat(&args[0], bits, rm, cc)?;
        let abs_sq = a.mul(&a, bits, rm).add(&b.mul(&b, bits, rm), bits, rm);
        let abs_val = abs_sq.sqrt(bits, rm);
        let two = BigFloat::from_i32(2, bits);
        let re = abs_val.add(&a, bits, rm).div(&two, bits, rm).sqrt(bits, rm);
        let mut im =
          abs_val.sub(&a, bits, rm).div(&two, bits, rm).sqrt(bits, rm);
        if b.is_negative() {
          im = im.neg();
        }
        Ok((re, im))
      }
      "Rational" if args.len() == 2 => {
        let n = expr_to_bigfloat(&args[0], bits, rm, cc)?;
        let d = expr_to_bigfloat(&args[1], bits, rm, cc)?;
        Ok((n.div(&d, bits, rm), BigFloat::from_i32(0, bits)))
      }
      "Power" if args.len() == 2 => {
        let (zr, zi) = expr_to_complex_bigfloat(&args[0], bits, rm, cc)?;
        let (wr, wi) = expr_to_complex_bigfloat(&args[1], bits, rm, cc)?;
        complex_bigfloat_pow(
          (&zr, &zi),
          (&wr, &wi),
          try_as_integer(&args[1]),
          bits,
          rm,
          cc,
        )
      }
      "Abs" if args.len() == 1 => {
        let (a, b) = expr_to_complex_bigfloat(&args[0], bits, rm, cc)?;
        let abs_sq = a.mul(&a, bits, rm).add(&b.mul(&b, bits, rm), bits, rm);
        Ok((abs_sq.sqrt(bits, rm), BigFloat::from_i32(0, bits)))
      }
      // Principal values through Log and Sqrt, whose branch cuts give
      // Wolfram's: ArcSin[3] = Pi/2 - 1.76… I, ArcCos[3] = 1.76… I,
      // ArcCosh[1/2] = 1.04… I.
      "ArcSin" | "ArcCos" | "ArcCosh" if args.len() == 1 => {
        let z = args[0].clone();
        let i = || Expr::Identifier("I".to_string());
        let sqrt = |e: Expr| Expr::FunctionCall {
          name: "Sqrt".to_string(),
          args: vec![e].into(),
        };
        let log = |e: Expr| Expr::FunctionCall {
          name: "Log".to_string(),
          args: vec![e].into(),
        };
        let arcsin = |z: Expr| {
          times(vec![
            Expr::Integer(-1),
            i(),
            log(plus(vec![
              times(vec![i(), z.clone()]),
              sqrt(plus(vec![
                Expr::Integer(1),
                times(vec![
                  Expr::Integer(-1),
                  crate::helpers::pow(z, Expr::Integer(2)),
                ]),
              ])),
            ])),
          ])
        };
        let rewritten = match name.as_str() {
          "ArcSin" => arcsin(z),
          "ArcCos" => plus(vec![
            times(vec![
              Expr::FunctionCall {
                name: "Rational".to_string(),
                args: vec![Expr::Integer(1), Expr::Integer(2)].into(),
              },
              Expr::Constant("Pi".to_string()),
            ]),
            times(vec![Expr::Integer(-1), arcsin(z)]),
          ]),
          _ => log(plus(vec![
            z.clone(),
            times(vec![
              sqrt(plus(vec![z.clone(), Expr::Integer(1)])),
              sqrt(plus(vec![z, Expr::Integer(-1)])),
            ]),
          ])),
        };
        expr_to_complex_bigfloat(&rewritten, bits, rm, cc)
      }
      // The reciprocal functions and the remaining inverse functions by
      // their principal-value formulas.
      "Sec" | "Csc" | "Cot" | "Sech" | "Csch" | "Coth" if args.len() == 1 => {
        let base = match name.as_str() {
          "Sec" => "Cos",
          "Csc" => "Sin",
          "Cot" => "Tan",
          "Sech" => "Cosh",
          "Csch" => "Sinh",
          _ => "Tanh",
        };
        let rewritten = crate::helpers::pow(
          Expr::FunctionCall {
            name: base.to_string(),
            args: vec![args[0].clone()].into(),
          },
          Expr::Integer(-1),
        );
        expr_to_complex_bigfloat(&rewritten, bits, rm, cc)
      }
      "ArcTan" | "ArcTanh" | "ArcSinh" if args.len() == 1 => {
        let z = args[0].clone();
        let i = || Expr::Identifier("I".to_string());
        let log = |e: Expr| Expr::FunctionCall {
          name: "Log".to_string(),
          args: vec![e].into(),
        };
        let half = || Expr::FunctionCall {
          name: "Rational".to_string(),
          args: vec![Expr::Integer(1), Expr::Integer(2)].into(),
        };
        // (Log[1 + w] - Log[1 - w]) / 2: ArcTanh[w].
        let arctanh = |w: Expr| {
          times(vec![
            half(),
            plus(vec![
              log(plus(vec![Expr::Integer(1), w.clone()])),
              times(vec![
                Expr::Integer(-1),
                log(plus(vec![
                  Expr::Integer(1),
                  times(vec![Expr::Integer(-1), w]),
                ])),
              ]),
            ]),
          ])
        };
        let rewritten = match name.as_str() {
          // ArcTan[z] = -I ArcTanh[I z].
          "ArcTan" => {
            times(vec![Expr::Integer(-1), i(), arctanh(times(vec![i(), z]))])
          }
          "ArcTanh" => arctanh(z),
          _ => log(plus(vec![
            z.clone(),
            Expr::FunctionCall {
              name: "Sqrt".to_string(),
              args: vec![plus(vec![
                Expr::Integer(1),
                crate::helpers::pow(z, Expr::Integer(2)),
              ])]
              .into(),
            },
          ])),
        };
        expr_to_complex_bigfloat(&rewritten, bits, rm, cc)
      }
      "Erf" | "Erfc" if args.len() == 1 => {
        let (a, b) = expr_to_complex_bigfloat(&args[0], bits, rm, cc)?;
        let (re, im) = complex_erf_bigfloat(&a, &b, bits, rm, cc)?;
        if name == "Erfc" {
          let one = astro_float::BigFloat::from_i32(1, bits);
          Ok((one.sub(&re, bits, rm), im.neg()))
        } else {
          Ok((re, im))
        }
      }
      "InverseJacobiDN" | "InverseJacobiND" => {
        elliptic_first_kind_bigfloat(name, args, bits, rm, cc)
      }
      "ProductLog" if matches!(args.len(), 1 | 2) => {
        product_log_bigfloat(args, bits, rm, cc)
      }
      "ExpIntegralEi" if args.len() == 1 => {
        let (a, b) = expr_to_complex_bigfloat(&args[0], bits, rm, cc)?;
        Ok(complex_exp_integral_ei(&a, &b, bits, rm, cc))
      }
      "Gamma" | "Factorial" if args.len() == 1 => {
        let (mut a, b) = expr_to_complex_bigfloat(&args[0], bits, rm, cc)?;
        // z! = Gamma[z + 1]
        if name == "Factorial" {
          a = a.add(&astro_float::BigFloat::from_i32(1, bits), bits, rm);
        }
        let g = super::complex_bigfloat::Cbf::new(a, b).gamma(bits, cc);
        if g.is_finite() {
          Ok((g.re, g.im))
        } else {
          Err(InterpreterError::EvaluationError(
            "N: Gamma has a pole here".into(),
          ))
        }
      }
      "ExpIntegralE" | "LogIntegral" | "Gamma" | "PolyLog" => {
        exp_integral_family_bigfloat(name, args, bits, rm, cc)
      }
      name
        if matches!(
          name,
          "Hypergeometric2F1"
            | "Hypergeometric2F1Regularized"
            | "LegendreP"
            | "LegendreQ"
        ) || super::complex_special::is_bessel_name(name) =>
      {
        let values = args
          .iter()
          .map(|a| {
            expr_to_complex_bigfloat(a, bits, rm, cc)
              .map(|(re, im)| super::complex_bigfloat::Cbf::new(re, im))
          })
          .collect::<Result<Vec<_>, _>>()?;
        super::complex_special::special_function_cbf(name, &values, bits, cc)
          .map(|v| (v.re, v.im))
          .ok_or_else(|| {
            InterpreterError::EvaluationError(format!(
              "N: {name} has no finite value here"
            ))
          })
      }
      _ => Err(InterpreterError::EvaluationError(format!(
        "N: cannot evaluate {name}[...] to complex arbitrary precision"
      ))),
    },
    _ => Err(InterpreterError::EvaluationError(format!(
      "N: cannot evaluate expression to complex arbitrary precision: {}",
      expr_to_string(expr)
    ))),
  }
}

/// `Erf[a + b I]` by its Maclaurin series
/// `2/Sqrt[Pi] Sum[(-1)^n z^(2n+1) / (n! (2n+1))]`, which converges
/// everywhere; its terms grow to about `e^|z|^2` before they shrink, so the
/// sum is formed with that many extra bits. Arguments too large for the
/// series are refused.
fn complex_erf_bigfloat(
  a: &astro_float::BigFloat,
  b: &astro_float::BigFloat,
  bits: usize,
  rm: astro_float::RoundingMode,
  cc: &mut astro_float::Consts,
) -> Result<(astro_float::BigFloat, astro_float::BigFloat), InterpreterError> {
  use astro_float::BigFloat;
  let refuse = || {
    InterpreterError::EvaluationError(
      "Erf: argument too large for the series".into(),
    )
  };
  let x = bigfloat_to_f64_approx(a).ok_or_else(refuse)?;
  let y = bigfloat_to_f64_approx(b).ok_or_else(refuse)?;
  let r2 = x * x + y * y;
  if !r2.is_finite() || r2 > 1.0e4 {
    return Err(refuse());
  }
  let work = bits + (r2 * std::f64::consts::LOG2_E).ceil() as usize + 64;
  let (a, b) = (a.clone(), b.clone());
  // z^2
  let z2r = a.mul(&a, work, rm).sub(&b.mul(&b, work, rm), work, rm);
  let z2i = a
    .mul(&b, work, rm)
    .mul(&BigFloat::from_i32(2, work), work, rm);
  // term_n = (-1)^n z^(2n+1) / n!, summed as term_n / (2n + 1).
  let (mut tr, mut ti) = (a.clone(), b.clone());
  let (mut sr, mut si) = (a, b);
  let threshold = -(work as i64) - 8;
  for n in 1..=1_000_000_i64 {
    // term *= -z^2 / n
    let nr = tr
      .mul(&z2r, work, rm)
      .sub(&ti.mul(&z2i, work, rm), work, rm);
    let ni = tr
      .mul(&z2i, work, rm)
      .add(&ti.mul(&z2r, work, rm), work, rm);
    let neg_n = BigFloat::from_i64(-n, work);
    tr = nr.div(&neg_n, work, rm);
    ti = ni.div(&neg_n, work, rm);
    let odd = BigFloat::from_i64(2 * n + 1, work);
    sr = sr.add(&tr.div(&odd, work, rm), work, rm);
    si = si.add(&ti.div(&odd, work, rm), work, rm);
    // A zero part has no size (bf_exponent would call it 2^0).
    let exponent = |x: &BigFloat| {
      if x.is_zero() {
        i64::MIN / 4
      } else {
        bf_exponent(x)
      }
    };
    let size = exponent(&tr).max(exponent(&ti));
    let sum_size = exponent(&sr).max(exponent(&si));
    if (tr.is_zero() && ti.is_zero()) || size - sum_size < threshold {
      break;
    }
  }
  let pi = cc.pi(work, rm);
  let scale = BigFloat::from_i32(2, work).div(&pi.sqrt(work, rm), work, rm);
  Ok((sr.mul(&scale, bits, rm), si.mul(&scale, bits, rm)))
}

/// `EllipticK[m]`, `EllipticF[phi, m]`, `EllipticPi[n, (phi,) m]` or `InverseJacobi<pq>[x, m]` with real
/// arguments as `(re, im)`, from the arbitrary-precision elliptic core.
fn elliptic_first_kind_bigfloat(
  name: &str,
  args: &[Expr],
  bits: usize,
  rm: astro_float::RoundingMode,
  cc: &mut astro_float::Consts,
) -> Result<(astro_float::BigFloat, astro_float::BigFloat), InterpreterError> {
  use crate::functions::math_ast::{
    elliptic_f_bigfloat, elliptic_k_bigfloat, elliptic_pi_bigfloat,
    inverse_jacobi_bigfloat,
  };
  let fail = || {
    InterpreterError::EvaluationError(format!(
      "N: cannot evaluate {name}[...] to arbitrary precision"
    ))
  };
  let wp = bits + 32;
  let vals = args
    .iter()
    .map(|a| expr_to_bigfloat(a, wp, rm, cc))
    .collect::<Result<Vec<_>, _>>()?;
  let zero = astro_float::BigFloat::from_i32(0, bits);
  let (re, im) = match (name, vals.as_slice()) {
    ("EllipticK", [m]) => {
      (elliptic_k_bigfloat(m, wp, rm, cc).ok_or_else(fail)?, zero)
    }
    ("EllipticF", [phi, m]) => (
      elliptic_f_bigfloat(phi, m, wp, rm, cc).ok_or_else(fail)?,
      zero,
    ),
    ("EllipticPi", [n, rest @ .., m]) if rest.len() < 2 => (
      elliptic_pi_bigfloat(n, rest.first(), m, wp, rm, cc).ok_or_else(fail)?,
      zero,
    ),
    (_, [x, m]) => {
      let kind = name.strip_prefix("InverseJacobi").ok_or_else(fail)?;
      inverse_jacobi_bigfloat(kind, x, m, wp, rm, cc).ok_or_else(fail)?
    }
    _ => return Err(fail()),
  };
  // Drop the guard bits so the digits shown match the requested precision.
  let (mut re, mut im) = (re, im);
  let _ = re.set_precision(bits, rm);
  let _ = im.set_precision(bits, rm);
  Ok((re, im))
}

/// Build a properly formatted complex result from BigFloat real and imaginary parts.
/// `N[expr, precision]` of a numeric expression with a complex value,
/// computed as one unit (`Sin[1 + I]` is not `Sin` of `N[1 + I]`).
fn n_complex_value(
  expr: &Expr,
  precision: f64,
  bits: usize,
  rm: astro_float::RoundingMode,
  cc: &mut astro_float::Consts,
) -> Option<Result<Expr, InterpreterError>> {
  // A machine number makes the whole value a machine number, whatever the
  // requested precision (`N[1.5 + 2.5 I, 60]` is `1.5 + 2.5*I`).
  if crate::functions::math_ast::jacobi::contains_machine_real(expr) {
    return Some(crate::functions::math_ast::n_ast(std::slice::from_ref(
      expr,
    )));
  }
  let (mut re, im) = expr_to_complex_bigfloat(expr, bits, rm, cc).ok()?;
  // A real part below the working precision of the imaginary one is
  // rounding noise of an exactly imaginary value (`N[ArcCosh[1/2], 20]`
  // is ln|1/2 + Sqrt[3]/2 I| = 0 plus Pi/3 I).
  if let (Some(re_exp), Some(im_exp)) = (re.exponent(), im.exponent())
    && !re.is_zero()
    && !im.is_zero()
    && i64::from(re_exp) + bits as i64 - 16 < i64::from(im_exp)
  {
    re = astro_float::BigFloat::from_i32(0, bits);
  }
  Some(build_complex_bigfloat_result(&re, &im, precision, rm, cc))
}

fn build_complex_bigfloat_result(
  re: &astro_float::BigFloat,
  im: &astro_float::BigFloat,
  precision: f64,
  rm: astro_float::RoundingMode,
  cc: &mut astro_float::Consts,
) -> Result<Expr, InterpreterError> {
  if im.is_zero() {
    let re_str = bigfloat_to_string(re, None, rm, cc)?;
    return Ok(Expr::BigFloat(re_str, precision));
  }
  complex_at_precision(re, im, precision, cc)
}

/// `log10|x|` of a nonzero `x`, also far outside the machine range.
fn bigfloat_log10_abs(x: &astro_float::BigFloat) -> Option<f64> {
  if x.is_zero() {
    return None;
  }
  let exponent = x.exponent()?;
  let mut mantissa = x.abs();
  mantissa.set_exponent(0);
  let m = bigfloat_to_f64_approx(&mantissa)?;
  Some(f64::from(exponent) * std::f64::consts::LOG10_2 + m.log10())
}

/// The complex number `re + im I` at precision `precision`, as `N` and
/// `SetPrecision` make it: the error is shared evenly by both parts, each
/// of accuracy `precision - Log10[Abs[z]] + Log10[Sqrt[2]]`
/// (`N[1 + 2 I, 20]` is `1.`19.801 + 2.`20.102 I`). A part smaller than
/// that error is a zero as accurate as the part is small
/// (`N[I + 10^-30, 20]` has a real part `0``30.`), a zero part is left
/// out.
pub(crate) fn complex_at_precision(
  re: &astro_float::BigFloat,
  im: &astro_float::BigFloat,
  precision: f64,
  cc: &mut astro_float::Consts,
) -> Result<Expr, InterpreterError> {
  complex_at_precision_sharing(re, im, precision, false, cc)
}

/// [`complex_at_precision`], with `both_parts` set for a number whose zero
/// part is inexact (the machine `2.5 I` is `Complex[0., 2.5]`): the error
/// is then shared with that part, which is left out all the same
/// (`SetPrecision[2.5 I, 20]` is `2.5`20.1505*I`).
fn complex_at_precision_sharing(
  re: &astro_float::BigFloat,
  im: &astro_float::BigFloat,
  precision: f64,
  both_parts: bool,
  cc: &mut astro_float::Consts,
) -> Result<Expr, InterpreterError> {
  let (lx, ly) = (bigfloat_log10_abs(re), bigfloat_log10_abs(im));
  let log_abs = match (lx, ly) {
    (Some(a), Some(b)) => {
      let (hi, lo) = (a.max(b), a.min(b));
      hi + 0.5 * (10f64.powf(2.0 * (lo - hi))).ln_1p() / std::f64::consts::LN_10
    }
    (Some(a), None) | (None, Some(a)) => a,
    (None, None) => {
      return Ok(Expr::Integer(0));
    }
  };
  // With one part zero the other carries the whole error
  // (`N[Sqrt[-2], 20]` is `1.414…`20.*I`).
  let shared = if both_parts || (lx.is_some() && ly.is_some()) {
    0.5 * std::f64::consts::LOG10_2
  } else {
    0.0
  };
  let accuracy = precision - log_abs + shared;
  let part_accuracy = |log_part: Option<f64>| match log_part {
    None => f64::INFINITY,
    Some(l) if accuracy + l <= 0.0 => -l,
    Some(_) => accuracy,
  };
  complex_bigfloat_with_accuracies(
    re,
    im,
    part_accuracy(lx),
    part_accuracy(ly),
    cc,
  )
}

/// The canonical evaluated form of an arbitrary-precision complex number,
/// `Plus[re, Times[im, I]]` (just `Times[im, I]` for a zero real part), the
/// same tree evaluating `1.5`30 + 2.`30 I` builds — so arithmetic on an `N`
/// result sees numbers, not an unevaluated operator form.
fn complex_bigfloat_expr(
  re: &astro_float::BigFloat,
  im: &astro_float::BigFloat,
  prec_re: f64,
  prec_im: f64,
  rm: astro_float::RoundingMode,
  cc: &mut astro_float::Consts,
) -> Result<Expr, InterpreterError> {
  let im_term = times(vec![
    Expr::BigFloat(bigfloat_to_string(im, None, rm, cc)?, prec_im),
    id_expr("I"),
  ]);
  if re.is_zero() {
    return Ok(im_term);
  }
  let re_bf = Expr::BigFloat(bigfloat_to_string(re, None, rm, cc)?, prec_re);
  Ok(plus(vec![re_bf, im_term]))
}

/// Rescale[x, {xmin, xmax}] - rescales x to [0,1]
/// Rescale[x, {xmin, xmax}, {ymin, ymax}] - rescales x to [ymin,ymax]
/// Rescale[list] - rescales list elements to [0,1] based on min/max
/// Recursively collect numeric leaves of a (possibly nested) list for the
/// 1-argument `Rescale`. Sets `ok = false` on any non-numeric, non-list leaf
/// and clears `all_int` when a `Real` leaf is seen.
fn rescale_collect_leaves(
  expr: &Expr,
  vals: &mut Vec<f64>,
  int_vals: &mut Vec<i128>,
  all_int: &mut bool,
  ok: &mut bool,
) {
  match expr {
    Expr::List(items) => {
      for it in items {
        rescale_collect_leaves(it, vals, int_vals, all_int, ok);
      }
    }
    Expr::Integer(n) => {
      vals.push(*n as f64);
      int_vals.push(*n);
    }
    Expr::Real(f) => {
      vals.push(*f);
      *all_int = false;
    }
    _ => *ok = false,
  }
}

/// Rebuild a (possibly nested) list, rescaling each numeric leaf to [0, 1]
/// using the global `min`/range. Integer data stays exact via `make_rational`;
/// degenerate (zero-range) data maps every leaf to 0, matching wolframscript.
fn rescale_rebuild(
  expr: &Expr,
  all_int: bool,
  min_i: i128,
  range_i: i128,
  min_f: f64,
  range_f: f64,
  degenerate: bool,
) -> Expr {
  match expr {
    Expr::List(items) => Expr::List(
      items
        .iter()
        .map(|it| {
          rescale_rebuild(
            it, all_int, min_i, range_i, min_f, range_f, degenerate,
          )
        })
        .collect(),
    ),
    // Degenerate (zero-range) data maps every leaf to 0. An inexact list
    // gives the machine real 0., an exact list the Integer 0.
    _ if degenerate => {
      if all_int {
        Expr::Integer(0)
      } else {
        Expr::Real(0.0)
      }
    }
    Expr::Integer(n) if all_int => make_rational(n - min_i, range_i),
    _ => {
      // Reached only for an inexact list (all_int is false), so the result
      // stays a Real even at a whole-number value (Rescale[{1., 2., 3.}] =
      // {0., 0.5, 1.}, not {0, 0.5, 1}). num_to_expr would collapse a whole
      // number to an exact Integer, discarding the inexactness.
      let x = match expr {
        Expr::Integer(n) => *n as f64,
        Expr::Real(f) => *f,
        _ => 0.0,
      };
      Expr::Real((x - min_f) / range_f)
    }
  }
}

/// Collect the numeric leaves of a nested list together with their values;
/// `None` when a leaf has no numeric value.
fn collect_numeric_leaves<'a>(
  expr: &'a Expr,
  out: &mut Vec<(&'a Expr, f64)>,
) -> Option<()> {
  match expr {
    Expr::List(items) => {
      for it in items {
        collect_numeric_leaves(it, out)?;
      }
      Some(())
    }
    leaf => {
      out.push((leaf, try_eval_to_f64(leaf)?));
      Some(())
    }
  }
}

/// Rescale[list] for exact numeric constants such as `Log[3]` or `Pi`:
/// each leaf `x` becomes `(x - min)/(max - min)`, kept symbolic.
fn rescale_symbolic_numeric_list(
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  let mut leaves = Vec::new();
  if collect_numeric_leaves(&args[0], &mut leaves).is_none() {
    // Symbols are rescaled over the symbolic range.
    fn symbolic(e: &Expr) -> bool {
      match e {
        Expr::List(items) => items.iter().all(symbolic),
        Expr::String(_) | Expr::Association(_) | Expr::Rule { .. } => false,
        _ => true,
      }
    }
    if !symbolic(&args[0]) {
      return Ok(unevaluated("Rescale", args));
    }
    let end = |head: &str| {
      crate::evaluator::evaluate_function_call_ast(head, &args[..1])
    };
    let range = Expr::List(vec![end("Min")?, end("Max")?].into());
    return rescale_ast(&[args[0].clone(), range]);
  }
  if leaves.is_empty() {
    return Ok(unevaluated("Rescale", args));
  }
  let (mut min_e, mut min_v) = leaves[0];
  let (mut max_e, mut max_v) = leaves[0];
  for &(e, v) in &leaves[1..] {
    if v < min_v {
      (min_e, min_v) = (e, v);
    }
    if v > max_v {
      (max_e, max_v) = (e, v);
    }
  }
  if (max_v - min_v).abs() < f64::EPSILON {
    return Ok(unevaluated("Rescale", args));
  }
  let span = plus(vec![max_e.clone(), neg(min_e.clone())]);
  fn rebuild(
    expr: &Expr,
    min_e: &Expr,
    span: &Expr,
  ) -> Result<Expr, InterpreterError> {
    match expr {
      Expr::List(items) => Ok(Expr::List(
        items
          .iter()
          .map(|it| rebuild(it, min_e, span))
          .collect::<Result<Vec<_>, _>>()?
          .into(),
      )),
      leaf => {
        let share = |e: &Expr| {
          times(vec![e.clone(), pow(span.clone(), Expr::Integer(-1))])
        };
        let least = crate::syntax::expr_to_string(min_e);
        if crate::syntax::expr_to_string(leaf) == least {
          return Ok(Expr::Integer(0));
        }
        let plain = crate::evaluator::evaluate_expr_to_expr(&times(vec![
          plus(vec![leaf.clone(), neg(min_e.clone())]),
          pow(span.clone(), Expr::Integer(-1)),
        ]))?;
        if is_number_literal(&plain) {
          return Ok(plain);
        }
        crate::evaluator::evaluate_expr_to_expr(&plus(vec![
          neg(share(min_e)),
          share(leaf),
        ]))
      }
    }
  }
  rebuild(&args[0], min_e, &span)
}

/// Rescale with a symbolic value or symbolic (or complex) bounds, in the
/// form wolframscript gives: the line
/// `((d - c) x)/(b - a) - (a d - b c)/(b - a)`, where `Rescale[x, {a, b}]`
/// is the `{c, d} = {0, 1}` case (`-(a/(-a + b)) + x/(-a + b)`). A value that
/// is literally one of the bounds maps straight to its end of the target
/// (`Rescale[a, {b, a}]` is 1).
fn rescale_symbolic(
  x: &Expr,
  a: &Expr,
  b: &Expr,
  target: Option<(&Expr, &Expr)>,
) -> Result<Expr, InterpreterError> {
  let (zero, one) = (Expr::Integer(0), Expr::Integer(1));
  let (c, d) = target.unwrap_or((&zero, &one));
  if crate::functions::boolean_ast::same_q_pair(x, a) {
    return Ok(c.clone());
  }
  if crate::functions::boolean_ast::same_q_pair(x, b) {
    return Ok(d.clone());
  }
  // Over a single point the quotients are infinite, and so is what they are
  // multiplied by, unless it is a number.
  if crate::functions::boolean_ast::same_q_pair(a, b) {
    let over_zero = |numerator: Expr| Expr::BinaryOp {
      op: BinaryOperator::Divide,
      left: Box::new(numerator),
      right: Box::new(Expr::Integer(0)),
    };
    let span =
      crate::evaluator::evaluate_expr_to_expr(&minus2(d.clone(), c.clone()))?;
    for (head, numerator) in [("Divide", span), ("Power", Expr::Integer(1))] {
      crate::emit_message(&crate::syntax::format_message_slots(
        &format!("{head}::infy: Infinite expression {{}} encountered."),
        &[&over_zero(numerator)],
      ));
    }
    if crate::functions::predicate_ast::is_numeric_q(x) {
      return Ok(id_expr("ComplexInfinity"));
    }
    crate::emit_message(
      "Infinity::indet: Indeterminate expression ComplexInfinity + \
       ComplexInfinity encountered.",
    );
    return Ok(id_expr("Indeterminate"));
  }
  let inv_span = pow(plus(vec![b.clone(), neg(a.clone())]), Expr::Integer(-1));
  let constant = times(vec![
    Expr::Integer(-1),
    plus(vec![
      times(vec![a.clone(), d.clone()]),
      neg(times(vec![b.clone(), c.clone()])),
    ]),
    inv_span.clone(),
  ]);
  let slope_term = times(vec![
    plus(vec![d.clone(), neg(c.clone())]),
    x.clone(),
    inv_span,
  ]);
  crate::evaluator::evaluate_expr_to_expr(&plus(vec![constant, slope_term]))
}

/// `Rescale[x, {a, a}, {c, d}]`: `c` at `a` itself, and elsewhere what
/// `(d - c)/0 x - (a d - a c)/0` comes to.
fn rescale_over_point(
  x: &Expr,
  a: &Expr,
  c: &Expr,
  d: &Expr,
) -> Result<Expr, InterpreterError> {
  use crate::evaluator::evaluate_expr_to_expr as ev;
  let inexact = [x, a, c, d]
    .into_iter()
    .any(super::numeric_utils::contains_inexact_real);
  let shown = |e: Expr| {
    let e = ev(&e)?;
    if inexact { ev(&call1("N", e)) } else { Ok(e) }
  };
  let is_zero =
    |e: &Expr| matches!(e, Expr::Integer(0)) || matches!(e, Expr::Real(0.0));
  let offset = shown(minus2(x.clone(), a.clone()))?;
  if is_zero(&offset) {
    return shown(c.clone());
  }
  let span = minus2(d.clone(), c.clone());
  let numerators = [shown(span.clone())?, shown(times2(a.clone(), span))?];
  let zero = shown(Expr::Integer(0))?;
  for numerator in &numerators {
    let quotient = Expr::BinaryOp {
      op: BinaryOperator::Divide,
      left: Box::new(numerator.clone()),
      right: Box::new(zero.clone()),
    };
    let text = if is_zero(numerator) {
      "Divide::indet: Indeterminate expression {} encountered."
    } else {
      "Divide::infy: Infinite expression {} encountered."
    };
    crate::emit_message(&crate::syntax::format_message_slots(
      text,
      &[&quotient],
    ));
  }
  let indeterminate = || Ok(Expr::Identifier("Indeterminate".to_string()));
  if numerators.iter().any(is_zero) {
    return indeterminate();
  }
  if is_zero(x) {
    crate::emit_message(
      "Infinity::indet: Indeterminate expression 0 ComplexInfinity \
       encountered.",
    );
    return indeterminate();
  }
  if expr_to_rational(x).is_none() && !matches!(x, Expr::Real(_)) {
    crate::emit_message(
      "Infinity::indet: Indeterminate expression ComplexInfinity + \
       ComplexInfinity encountered.",
    );
    return indeterminate();
  }
  Ok(Expr::Identifier("ComplexInfinity".to_string()))
}

pub fn rescale_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.is_empty() || args.len() > 3 {
    return Err(InterpreterError::EvaluationError(
      "Rescale expects 1 to 3 arguments".into(),
    ));
  }

  // Only a list (or `SparseArray`) carries its own range; anything else
  // needs the range given as further arguments.
  if args.len() == 1
    && !matches!(&args[0], Expr::List(_))
    && !matches!(&args[0], Expr::FunctionCall { name, .. } if name == "SparseArray")
  {
    crate::emit_message(
      "Rescale::nargs: If the first argument is not a list or a \
       SparseArray, two or three arguments are expected.",
    );
    return Ok(unevaluated("Rescale", args));
  }

  // Rescale[list] - auto-detect the global min/max across all (possibly
  // nested) elements and rescale each, preserving the list structure.
  if args.len() == 1 {
    if let Expr::List(items) = &args[0] {
      if items.is_empty() {
        return Ok(Expr::List(vec![].into()));
      }
      let mut vals = Vec::new();
      let mut int_vals: Vec<i128> = Vec::new();
      let mut all_int = true;
      let mut ok = true;
      rescale_collect_leaves(
        &args[0],
        &mut vals,
        &mut int_vals,
        &mut all_int,
        &mut ok,
      );
      if !ok {
        return rescale_symbolic_numeric_list(args);
      }
      if vals.is_empty() {
        return Ok(unevaluated("Rescale", args));
      }
      let min_f = vals.iter().copied().fold(f64::INFINITY, f64::min);
      let max_f = vals.iter().copied().fold(f64::NEG_INFINITY, f64::max);
      let degenerate = (max_f - min_f).abs() < f64::EPSILON;
      let (min_i, range_i) = if all_int {
        let mn = *int_vals.iter().min().unwrap();
        let mx = *int_vals.iter().max().unwrap();
        (mn, mx - mn)
      } else {
        (0, 0)
      };
      return Ok(rescale_rebuild(
        &args[0],
        all_int,
        min_i,
        range_i,
        min_f,
        max_f - min_f,
        degenerate,
      ));
    }
    // A single value that is no list or SparseArray needs {xmin, xmax}.
    if !matches!(&args[0], Expr::List(_))
      && !matches!(&args[0], Expr::FunctionCall { name, .. } if name == "SparseArray")
    {
      crate::emit_message(
        "Rescale::nargs: If the first argument is not a list or a \
         SparseArray, two or three arguments are expected.",
      );
    }
    return Ok(unevaluated("Rescale", args));
  }

  // Both ranges are a lower and an upper bound.
  for (i, range) in args.iter().enumerate().skip(1) {
    if !matches!(range, Expr::List(r) if r.len() == 2) {
      crate::emit_message(&crate::syntax::format_message_slots(
        "Rescale::rtwo: The argument {} at position {} is expected to be a \
         list of a lower bound and an upper bound.",
        &[range, &Expr::Integer(i as i128 + 1)],
      ));
      return Ok(unevaluated("Rescale", args));
    }
  }

  // Handle list first argument: Rescale[{x1, x2, ...}, range] maps over elements
  if let Expr::List(items) = &args[0] {
    let results: Result<Vec<Expr>, _> = items
      .iter()
      .map(|item| {
        let mut new_args = args.to_vec();
        new_args[0] = item.clone();
        rescale_ast(&new_args)
      })
      .collect();
    return Ok(Expr::List(results?.into()));
  }

  // Rescale[x, {xmin, xmax}] or Rescale[x, {xmin, xmax}, {ymin, ymax}]
  let range = match &args[1] {
    Expr::List(r) if r.len() == 2 => r,
    _ => {
      return Ok(unevaluated("Rescale", args));
    }
  };

  let (ymin, ymax) = if args.len() == 3 {
    match &args[2] {
      Expr::List(r) if r.len() == 2 => (&r[0], &r[1]),
      _ => {
        return Ok(unevaluated("Rescale", args));
      }
    }
  } else {
    (&Expr::Integer(0) as &Expr, &Expr::Integer(1) as &Expr)
  };

  let unevaluated = || Ok(unevaluated("Rescale", args));

  // A literal exact number: Integer, BigInteger, Real or Rational[p, q].
  let is_numeric_literal = |e: &Expr| -> bool {
    matches!(e, Expr::Integer(_) | Expr::BigInteger(_) | Expr::Real(_))
      || matches!(e, Expr::FunctionCall { name, args }
        if name == "Rational" && args.len() == 2)
  };

  // Symbolic (or complex) bounds/targets ({a, b}) give the line form of
  // `rescale_symbolic`. Otherwise the bounds are real numbers. Exact
  // numeric constants (`Log[3]`, as in a weighting of `Log[n/df]` values)
  // are numbers too, as long as the value being rescaled is numeric as well.
  let bounds = [&range[0], &range[1], ymin, ymax];
  if bounds.iter().any(|b| try_eval_to_f64(b).is_none()) {
    return rescale_symbolic(
      &args[0],
      &range[0],
      &range[1],
      (args.len() == 3).then_some((ymin, ymax)),
    );
  }
  let xmin_n = try_eval_to_f64(&range[0]).unwrap();
  let xmax_n = try_eval_to_f64(&range[1]).unwrap();
  // The span is compared relative to the bounds, so a tiny range such as
  // `{0, 10^-20}` still rescales; an exact span is empty only when it is 0.
  let span = crate::evaluator::evaluate_expr_to_expr(&plus(vec![
    range[1].clone(),
    neg(range[0].clone()),
  ]))?;
  let empty_range = match &span {
    Expr::Integer(n) => *n == 0,
    Expr::BigInteger(_) => false,
    Expr::FunctionCall { name, .. } if name == "Rational" => false,
    _ => {
      (xmax_n - xmin_n).abs() <= f64::EPSILON * xmin_n.abs().max(xmax_n.abs())
    }
  };
  if empty_range {
    if range.iter().chain([ymin, ymax]).all(is_numeric_literal) {
      return rescale_over_point(&args[0], &range[0], ymin, ymax);
    }
    // A value sitting on an empty range maps to the lower end of the target,
    // like the equal elements of `Rescale[{2, 2}]`; inexact input gives an
    // inexact result.
    if try_eval_to_f64(&args[0]) != Some(xmin_n) {
      return unevaluated();
    }
    let inexact = [&args[0], &range[0], &range[1]]
      .iter()
      .any(|e| matches!(e, Expr::Real(_)));
    return if inexact {
      crate::evaluator::evaluate_expr_to_expr(&plus(vec![
        ymin.clone(),
        Expr::Real(0.0),
      ]))
    } else {
      Ok(ymin.clone())
    };
  }
  // A value that is not a number literal (a symbol, a sum, a constant like
  // Pi) gets the line form, which distributes the offset the way
  // wolframscript does (`Rescale[x, {2, 4}, {10, 20}]` is `5 x`).
  if !is_numeric_literal(&args[0]) {
    return rescale_symbolic(
      &args[0],
      &range[0],
      &range[1],
      (args.len() == 3).then_some((ymin, ymax)),
    );
  }

  // Build and evaluate  ymin + (x - xmin) * (ymax - ymin) / (xmax - xmin).
  // Evaluating the symbolic expression keeps exact and symbolic values
  // (Pi/10, 1/3, x/10, …) instead of floatifying, and a Real input still
  // yields a Real.
  let neg = |e: &Expr| neg(e.clone());
  let sub = |a: &Expr, b: &Expr| plus(vec![a.clone(), neg(b)]);
  let x_minus_min = sub(&args[0], &range[0]);
  let y_span = sub(ymax, ymin);
  let x_span = sub(&range[1], &range[0]);
  let fraction =
    times(vec![x_minus_min, y_span, pow(x_span, Expr::Integer(-1))]);
  let result = plus(vec![ymin.clone(), fraction]);
  crate::evaluator::evaluate_expr_to_expr(&result)
}

/// Normalize[v] - normalizes a vector to unit length
/// Normalize[{3, 4}] => {3/5, 4/5}
/// Normalize[{0, 0, 0}] => {0, 0, 0}
/// Norm[v] - Euclidean norm (L2) of a vector
/// Norm[v, p] - Lp norm
/// The 1-, 2- or Infinity-norm (or Frobenius norm) of a real vector or
/// matrix with arbitrary-precision entries and no machine number, as
/// wolframscript gives it: the norm of the entries' exact values at the
/// precision `Log10[Max[Abs[v]] / Max[e]]`, with `e` the entries' errors
/// (`Norm[{3.`20, 4.`30}]` is `5.`20.1249`).
fn arbitrary_precision_norm(
  arg: &Expr,
  p_expr: Option<&Expr>,
  p_val: Option<f64>,
  is_infinity: bool,
) -> Option<Result<Expr, InterpreterError>> {
  let supported = is_infinity
    || matches!(p_val, Some(p) if p == 1.0 || p == 2.0)
    || matches!(p_expr, Some(Expr::String(s)) if s == "Frobenius");
  if !supported {
    return None;
  }
  let Expr::List(items) = arg else {
    return None;
  };
  let mut entries: Vec<&Expr> = Vec::new();
  for item in items {
    match item {
      Expr::List(row) => entries.extend(row.iter()),
      other => entries.push(other),
    }
  }
  if entries.iter().any(|e| matches!(e, Expr::List(_))) {
    return None;
  }
  let exact_real = |e: &Expr| {
    matches!(e, Expr::Integer(_) | Expr::BigInteger(_))
      || matches!(e, Expr::FunctionCall { name, .. } if name == "Rational")
  };
  if !entries.iter().any(|e| matches!(e, Expr::BigFloat(..)))
    || !entries
      .iter()
      .all(|e| exact_real(e) || matches!(e, Expr::BigFloat(..)))
  {
    return None;
  }
  let mut max_abs = 0.0f64;
  let mut max_error_log: Option<f64> = None;
  for e in &entries {
    let v = try_eval_to_f64(e)?.abs();
    max_abs = max_abs.max(v);
    if let Expr::BigFloat(_, p) = e {
      // log10 of the entry's error: a zero's tag is its accuracy.
      let log_error = if v > 0.0 { v.log10() - p } else { -p };
      max_error_log =
        Some(max_error_log.map_or(log_error, |m| m.max(log_error)));
    }
  }
  if max_abs == 0.0 || !max_abs.is_finite() {
    return None;
  }
  let precision = max_abs.log10() - max_error_log?;
  if precision <= 0.0 {
    return None;
  }
  let exact = set_precision_exact(arg);
  let mut norm_args = vec![exact];
  if let Some(p) = p_expr {
    norm_args.push(p.clone());
  }
  let exact_norm =
    match crate::evaluator::evaluate_function_call_ast("Norm", &norm_args) {
      Ok(v) => v,
      Err(e) => return Some(Err(e)),
    };
  // A norm with no closed form here falls back to the numeric path.
  if !crate::functions::predicate_ast::is_numeric_q(&exact_norm) {
    return None;
  }
  Some(crate::functions::math_ast::n_ast(&[
    exact_norm,
    Expr::Real(precision),
  ]))
}

pub fn norm_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.is_empty() || args.len() > 2 {
    return Err(InterpreterError::EvaluationError(
      "Norm expects 1 or 2 arguments".into(),
    ));
  }
  // A SparseArray argument is handled via its dense form.
  if let Some(dense) =
    crate::functions::list_helpers_ast::densify_sparse_array(&args[0])
  {
    let mut new_args = args.to_vec();
    new_args[0] = dense;
    return norm_ast(&new_args);
  }
  // An empty vector has no norm: emit Norm::nvm and stay unevaluated rather
  // than collapsing to 0. (wolframscript parity)
  if matches!(&args[0], Expr::List(items) if items.is_empty()) {
    crate::emit_message(
      "Norm::nvm: The first Norm argument should be a scalar, vector or matrix.",
    );
    return Ok(unevaluated("Norm", args));
  }
  if matches!(&args[0], Expr::List(_)) && !is_vector_or_matrix(&args[0]) {
    crate::emit_message(
      "Norm::nvm: The first Norm argument should be a scalar, vector or matrix.",
    );
    return Ok(unevaluated("Norm", args));
  }
  // A matrix of empty rows has no norm either, silently.
  if matches!(&args[0], Expr::List(rows)
    if rows.iter().all(|r| matches!(r, Expr::List(c) if c.is_empty())))
  {
    return Ok(unevaluated("Norm", args));
  }
  // Determine the norm parameter p
  let p_expr = if args.len() == 2 {
    Some(args[1].clone())
  } else {
    None
  };
  // An exponent is a symbol, a real number, Infinity or "Frobenius".
  if let Some(p) = &p_expr {
    let positive_infinity =
      crate::functions::math_ast::try_eval_to_f64_with_infinity(p)
        == Some(f64::INFINITY);
    let real = try_eval_to_f64(p).is_some_and(f64::is_finite);
    let refused = match p {
      Expr::List(_) | Expr::Association(_) => true,
      _ => {
        (contains_infinity(p) && !positive_infinity)
          || (crate::functions::predicate_ast::is_numeric_q(p)
            && !real
            && !positive_infinity)
      }
    };
    if refused {
      crate::emit_message(&crate::syntax::format_message_with_expr(
        "Norm::ptype: The second argument of Norm, ",
        p,
        ", should be a symbol, Infinity or an integer or real number not less than 1 for vector p-norms; or 1, 2, Infinity or \"Frobenius\" for matrix norms.",
      ));
      return Ok(unevaluated("Norm", args));
    }
  }
  let p_val = match &p_expr {
    Some(e) => try_eval_to_f64(e),
    None => Some(2.0),
  };
  // Check for Infinity norm
  let is_infinity = match &p_expr {
    Some(Expr::Identifier(s)) if s == "Infinity" => true,
    Some(Expr::FunctionCall { name, args })
      if name == "DirectedInfinity" && args.len() == 1 =>
    {
      true
    }
    _ => p_val == Some(f64::INFINITY),
  };

  if let Some(result) =
    arbitrary_precision_norm(&args[0], p_expr.as_ref(), p_val, is_infinity)
  {
    return result;
  }

  // Emit Norm::ptype and leave the call unevaluated for an out-of-range norm
  // parameter (a numeric p < 1 for a vector, or a non-{1,2,Infinity,
  // "Frobenius"} value for a matrix).
  let ptype = || {
    if let Some(p) = &p_expr {
      crate::emit_message(&crate::syntax::format_message_with_expr(
        "Norm::ptype: The second argument of Norm, ",
        p,
        ", should be a symbol, Infinity or an integer or real number not less than 1 for vector p-norms; or 1, 2, Infinity or \"Frobenius\" for matrix norms.",
      ));
    }
    Ok(unevaluated("Norm", args))
  };

  // Norm[matrix, "Frobenius"] — sqrt of sum of squared absolute values
  // across every entry of the (rectangular) matrix.
  if matches!(&p_expr, Some(Expr::String(s)) if s == "Frobenius")
    && let Expr::List(rows) = &args[0]
    && rows.iter().all(|r| matches!(r, Expr::List(_)))
  {
    let mut flat: Vec<Expr> = Vec::new();
    for row in rows {
      if let Expr::List(cells) = row {
        flat.extend(cells.iter().cloned());
      }
    }
    // Unlike the machine-precision vector 2-norm (which Wolfram computes
    // with the scaled formula, see below), Frobenius sums the plain
    // squares: Norm[{{1.5,2.5},{3.5,4.5}}, "Frobenius"] → Sqrt[41.] =
    // 6.4031242374328485, not the scaled 6.403124237432849.
    if flat.iter().any(contains_inexact_real) {
      let vals: Option<Vec<f64>> = flat.iter().map(try_eval_to_f64).collect();
      if let Some(vals) = vals {
        let sum: f64 = vals.iter().map(|x| x * x).sum();
        return Ok(Expr::Real(sum.sqrt()));
      }
    }
    return norm_ast(&[Expr::List(flat.into())]);
  }

  // For a vector or scalar the Frobenius norm is just the ordinary 2-norm
  // (Abs for a scalar); only the matrix case above needs special handling.
  if matches!(&p_expr, Some(Expr::String(s)) if s == "Frobenius") {
    return norm_ast(std::slice::from_ref(&args[0]));
  }

  // Matrix norms: args[0] is a rectangular list of lists. These differ from
  // the element-wise vector norms below:
  //   p = 1        → maximum absolute column sum
  //   p = Infinity → maximum absolute row sum
  //   p = 2        → spectral norm (largest singular value)
  //                  = Sqrt[Max[Eigenvalues[Transpose[A].A]]]
  if let Expr::List(rows) = &args[0]
    && !rows.is_empty()
    && rows.iter().all(|r| matches!(r, Expr::List(_)))
  {
    let mat: Vec<Vec<Expr>> = rows
      .iter()
      .map(|r| match r {
        Expr::List(c) => c.to_vec(),
        _ => unreachable!(),
      })
      .collect();
    // A matrix has scalar entries. If any entry is itself a list the argument
    // is a rank >= 3 tensor, which Norm does not accept: emit Norm::nvm and
    // stay unevaluated (matching wolframscript) rather than threading the
    // matrix-norm formula over the deeper structure.
    if mat
      .iter()
      .any(|row| row.iter().any(|c| matches!(c, Expr::List(_))))
    {
      crate::emit_message(
        "Norm::nvm: The first Norm argument should be a scalar, vector or matrix.",
      );
      return Ok(unevaluated("Norm", args));
    }
    let ncols = mat[0].len();
    if ncols > 0 && mat.iter().all(|r| r.len() == ncols) {
      use crate::evaluator::evaluate_expr_to_expr;
      let abs = |e: &Expr| call1("Abs", e.clone());
      let sum = |terms: Vec<Expr>| plus(terms);
      let max_of = |terms: Vec<Expr>| call("Max", terms);

      if is_infinity {
        // Maximum absolute row sum.
        let row_sums: Vec<Expr> = mat
          .iter()
          .map(|row| sum(row.iter().map(&abs).collect()))
          .collect();
        return evaluate_expr_to_expr(&max_of(row_sums));
      }
      if p_val == Some(1.0) {
        // Maximum absolute column sum.
        let col_sums: Vec<Expr> = (0..ncols)
          .map(|j| sum(mat.iter().map(|row| abs(&row[j])).collect()))
          .collect();
        return evaluate_expr_to_expr(&max_of(col_sums));
      }
      if p_val == Some(2.0) {
        // Spectral norm: the largest singular value.
        // A single row or column has a rank-one Gram matrix
        // Transpose[A].A, whose eigenvalues are the sum of the squared
        // entries and ncols - 1 zeros. Stating them directly skips the
        // characteristic polynomial, which is costly to factor when the
        // entries are large expressions (e.g. InterpolatingFunction
        // values in a plotted NDSolve result).
        // Its only nonzero eigenvalue is the sum of `c Conjugate[c]` over
        // the entries, which is also how wolframscript writes the norm:
        // `Norm[{{a, b}}]` is `Sqrt[a*Conjugate[a] + b*Conjugate[b]]`.
        if mat.len() == 1 || ncols == 1 {
          let squares = plus(
            mat
              .iter()
              .flatten()
              .map(|c| {
                call("Times", vec![c.clone(), call1("Conjugate", c.clone())])
              })
              .collect(),
          );
          return evaluate_expr_to_expr(&call1("Sqrt", squares));
        }
        // A machine matrix's norm is its largest singular value, taken from
        // the SVD directly: the eigenvalues of the Gram matrix
        // Transpose[A].A square the condition number and lose digits.
        if mat.iter().flatten().any(|c| matches!(c, Expr::Real(_)))
          && let Expr::List(ref singular) =
            crate::functions::linear_algebra_ast::singular_value_list_ast(
              std::slice::from_ref(&args[0]),
            )?
          && let Some(largest) = singular.first()
          && matches!(largest, Expr::Real(_))
        {
          return Ok(largest.clone());
        }
        // Sqrt[Max[Eigenvalues[Transpose[A].A]]].
        let a = args[0].clone();
        let at = call1("Transpose", a.clone());
        let ata = call("Dot", vec![at, a]);
        let eig = evaluate_expr_to_expr(&call1("Eigenvalues", ata))?;
        return evaluate_expr_to_expr(&call1("Sqrt", max_of(vec![eig])));
      }
      // Only 1, 2, Infinity and "Frobenius" are valid matrix norms; anything
      // else emits ptype and stays unevaluated.
      return ptype();
    }
  }

  // A vector (or scalar) p-norm requires a numeric p not less than 1; a
  // numeric p < 1 is rejected with ptype (symbolic p stays symbolic).
  if let Some(p) = p_val
    && p.is_finite()
    && p < 1.0
  {
    return ptype();
  }

  if let Expr::List(items) = &args[0] {
    let p = p_val.unwrap_or(2.0);

    // "Inexact" mode: any item contains a Real/BigFloat leaf — collapse
    // to a machine-precision numeric result, mirroring Wolfram's
    // behavior (Norm[{1.0, 2, 3}] → 3.741…).
    // Otherwise stay in "exact" mode and build a symbolic expression.
    // A vector that also holds symbolic entries (Norm[{-2., y}]) cannot
    // collapse to a number and takes the symbolic path below, keeping its
    // inexact entries inexact.
    let inexact = items.iter().any(contains_inexact_real)
      && items.iter().all(|item| try_eval_to_f64(item).is_some())
      // (A symbolic exponent stays in the general form.)
      && (is_infinity || p_expr.is_none() || p_val.is_some());

    if inexact {
      let mut vals = Vec::with_capacity(items.len());
      for item in items {
        match try_eval_to_f64(item) {
          Some(v) => vals.push(v),
          None => {
            return Ok(unevaluated("Norm", args));
          }
        }
      }
      // An inexact vector gives an inexact norm even at a whole-number value
      // (Norm[{3., 4.}] = 5., not 5), so return Real rather than num_to_expr
      // (which would collapse a whole number to an exact Integer).
      if p == 1.0 {
        let result: f64 = vals.iter().map(|x| x.abs()).sum();
        return Ok(Expr::Real(result));
      }
      if is_infinity {
        let result = vals.iter().map(|x| x.abs()).fold(0.0f64, f64::max);
        return Ok(Expr::Real(result));
      }
      if p == 2.0 {
        // Wolfram computes the machine-precision 2-norm with the
        // overflow-safe scaled formula m*Sqrt[Sum[(x/m)^2]], m = Max[Abs],
        // whose rounding differs from Sqrt[Sum[x^2]] by an ulp
        // (Norm[{10.9, -10.3}] → 14.996666296213968).
        let m = vals.iter().fold(0.0f64, |acc, x| acc.max(x.abs()));
        if m == 0.0 {
          return Ok(Expr::Real(0.0));
        }
        let sum: f64 = vals
          .iter()
          .map(|x| {
            let r = x / m;
            r * r
          })
          .sum();
        return Ok(Expr::Real(m * sum.sqrt()));
      }
      let sum: f64 = vals.iter().map(|x| x.abs().powf(p)).sum();
      return Ok(Expr::Real(sum.powf(1.0 / p)));
    }

    // Exact/symbolic mode.
    use crate::evaluator::evaluate_expr_to_expr;

    // For each item decide whether to wrap in Abs: if the item is a
    // numerically-evaluable (hence known-real) expression — integers,
    // rationals, Pi, Sin[1], 2 Sin[2], … — drop the Abs and build
    // item^p directly so that known scalars combine. For unknown
    // symbols (x, f[x]) keep Abs to preserve correctness over ℂ.
    let is_real_valued =
      |item: &Expr| -> bool { try_eval_to_f64(item).is_some() };

    if is_infinity {
      // Max[Abs[x], Abs[y], ...]
      let abs_items: Vec<Expr> = items
        .iter()
        .map(|item| call1("Abs", item.clone()))
        .collect();
      return evaluate_expr_to_expr(&call("Max", abs_items));
    }

    // Match against `p_val`/`p_expr` (not the defaulted `p`) so a symbolic p
    // falls through to the general p-norm instead of the 2-norm.
    if p_val == Some(1.0) {
      // Sum of Abs[item]
      let terms: Vec<Expr> = items
        .iter()
        .map(|item| call1("Abs", item.clone()))
        .collect();
      let sum = if terms.len() == 1 {
        terms.into_iter().next().unwrap()
      } else {
        plus(terms)
      };
      return evaluate_expr_to_expr(&sum);
    }

    if p_expr.is_none() || p_val == Some(2.0) {
      // A one-element vector IS its Abs: Norm[{1 + Pi}] → 1 + Pi and
      // Norm[{x}] → Abs[x], never Sqrt[(1 + Pi)^2]. (wolframscript
      // parity; differential fuzzer, seed 1783520505113402110)
      if items.len() == 1 {
        return crate::evaluator::evaluate_function_call_ast(
          "Abs",
          &[items[0].clone()],
        );
      }
      // Sqrt[Plus[item^2, ...]] (or Abs[item]^2 for unknown items).
      // Wolfram squares Abs[item], so a numerically negative exact item
      // flips sign first: Norm[{-46, -63, 1 - 81 + Pi}] carries
      // (80 - Pi)^2, not (-80 + Pi)^2.
      let sq_items: Vec<Expr> = items
        .iter()
        .map(|item| {
          let base = if is_real_valued(item) {
            if try_eval_to_f64(item).is_some_and(|v| v < 0.0) {
              evaluate_expr_to_expr(&neg(item.clone()))
                .unwrap_or_else(|_| item.clone())
            } else {
              item.clone()
            }
          } else {
            call1("Abs", item.clone())
          };
          pow(base, Expr::Integer(2))
        })
        .collect();
      let sum = if sq_items.len() == 1 {
        sq_items.into_iter().next().unwrap()
      } else {
        plus(sq_items)
      };
      let sum_eval = evaluate_expr_to_expr(&sum)?;
      return evaluate_expr_to_expr(&make_sqrt(sum_eval));
    }

    // General p-norm (p is a number other than 1/2/Infinity, or symbolic):
    // (Sum Abs[item]^p)^(1/p). Abs of a known real evaluates away, so
    // numeric inputs collapse (Norm[{3, 4}, 4] -> 337^(1/4)).
    let p_term = p_expr.clone().unwrap_or(Expr::Integer(2));
    // (A numeric vector with one inexact entry is inexact throughout.)
    let numeric: Option<Vec<Expr>> = items
      .iter()
      .any(contains_inexact_real)
      .then(|| {
        items
          .iter()
          .map(|item| try_eval_to_f64(item).map(Expr::Real))
          .collect()
      })
      .flatten();
    let items = numeric.as_deref().unwrap_or(items.as_slice());
    let power = |base: Expr, exp: Expr| pow(base, exp);
    let terms: Vec<Expr> = items
      .iter()
      .map(|item| power(call1("Abs", item.clone()), p_term.clone()))
      .collect();
    let sum = if terms.len() == 1 {
      terms.into_iter().next().unwrap()
    } else {
      plus(terms)
    };
    let result = power(sum, power(p_term, Expr::Integer(-1)));
    evaluate_expr_to_expr(&result)
  } else {
    // Norm of a scalar. For a number (real or complex) Norm[x] = Abs[x],
    // evaluated symbolically so exact values are preserved (Norm[Pi] -> Pi,
    // Norm[2/3] -> 2/3, Norm[3 + 4 I] -> 5). For a non-numeric scalar (x,
    // a + b I, …) wolframscript leaves Norm unevaluated. An infinity in any
    // direction has the norm Infinity, as its Abs.
    // (A symbolic direction, as `x Infinity`, stays.)
    let infinite =
      crate::functions::predicate_ast::is_directed_infinity(&args[0])
        && match &args[0] {
          Expr::FunctionCall {
            name,
            args: factors,
          } if name == "Times" || name == "DirectedInfinity" => {
            factors.iter().all(|f| {
              crate::functions::predicate_ast::is_directed_infinity(f)
                || crate::functions::predicate_ast::is_numeric_q(f)
            })
          }
          Expr::BinaryOp { left, right, .. } => [left, right].iter().all(|f| {
            crate::functions::predicate_ast::is_directed_infinity(f)
              || crate::functions::predicate_ast::is_numeric_q(f)
          }),
          _ => true,
        };
    if infinite || crate::functions::predicate_ast::is_numeric_q(&args[0]) {
      crate::evaluator::evaluate_function_call_ast("Abs", &[args[0].clone()])
    } else {
      Ok(unevaluated("Norm", args))
    }
  }
}

pub fn normalize_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if let [Expr::List(items)] = args
    && items.iter().any(|e| matches!(e, Expr::List(_)))
  {
    crate::emit_message(
      "Normalize::nlnmt2: The first argument is not a number or a vector, or \
       the second argument is not a norm function that always returns a \
       non-negative real number for any numeric argument.",
    );
    return Ok(unevaluated("Normalize", args));
  }
  if args.len() == 2 {
    // Normalize[v, f] — divides v by f[v]
    let norm_val =
      crate::functions::list_helpers_ast::apply_func_ast(&args[1], &args[0])?;
    // v / norm_val
    let result = crate::evaluator::evaluate_expr_to_expr(&div2(
      args[0].clone(),
      norm_val,
    ))?;
    return Ok(result);
  }
  if args.len() != 1 {
    return Err(InterpreterError::EvaluationError(
      "Normalize expects 1 or 2 arguments".into(),
    ));
  }
  // A real arbitrary-precision vector: its exact values normalized, each at
  // the precision of its norm (`Normalize[{3.`20, 4.`30}]` is
  // `{0.6`20.1249, 0.8`20.1249}`).
  if let Some(Ok(Expr::BigFloat(_, precision))) =
    arbitrary_precision_norm(&args[0], None, Some(2.0), false)
    && matches!(&args[0], Expr::List(items)
      if !items.iter().any(|e| matches!(e, Expr::List(_))))
  {
    let exact = set_precision_exact(&args[0]);
    let unit = crate::evaluator::evaluate_function_call_ast(
      "Normalize",
      std::slice::from_ref(&exact),
    )?;
    return crate::functions::math_ast::n_ast(&[unit, Expr::Real(precision)]);
  }
  if let Expr::List(items) = &args[0] {
    if items.is_empty() {
      return Ok(Expr::List(vec![].into()));
    }
    // Compute the Euclidean norm
    let mut vals = Vec::new();
    let mut all_int = true;
    let mut int_vals: Vec<i128> = Vec::new();
    for item in items {
      match item {
        Expr::Integer(n) => {
          vals.push(*n as f64);
          int_vals.push(*n);
        }
        Expr::Real(f) => {
          vals.push(*f);
          all_int = false;
        }
        _ => {
          // Symbolic case: return {elem/Sqrt[sum_of_squares], ...}
          // like Mathematica does for Normalize[{a, b}] → {a/Sqrt[a^2+b^2], b/Sqrt[a^2+b^2]}
          let squared_terms: Vec<Expr> = items
            .iter()
            .map(|e| pow2(call1("Abs", e.clone()), Expr::Integer(2)))
            .collect();
          let sum_of_squares = if squared_terms.len() == 1 {
            squared_terms.into_iter().next().unwrap()
          } else {
            plus(squared_terms)
          };
          // Evaluate the norm so numeric entries collapse the Abs-of-square
          // sum (e.g. Normalize[{1, I}] -> {1/Sqrt[2], I/Sqrt[2]} rather than
          // leaving Sqrt[Abs[1]^2 + Abs[I]^2]); a fully symbolic vector keeps
          // the Abs form unchanged.
          let norm_expr = crate::evaluator::evaluate_expr_to_expr(&make_sqrt(
            sum_of_squares,
          ))?;
          let result: Vec<Expr> = items
            .iter()
            .map(|e| {
              crate::evaluator::evaluate_expr_to_expr(&div2(
                e.clone(),
                norm_expr.clone(),
              ))
            })
            .collect::<Result<Vec<_>, _>>()?;
          return Ok(Expr::List(result.into()));
        }
      }
    }
    let norm_sq: f64 = vals.iter().map(|x| x * x).sum();
    if norm_sq == 0.0 {
      return Ok(args[0].clone());
    }
    let norm = norm_sq.sqrt();

    if all_int {
      // Exact: each element / Sqrt[sum_sq], handed to the evaluator rather
      // than built literally. It owns both reductions this needs — a
      // perfect-square norm (`{3, 4}` → `{3/5, 4/5}`) and the radical
      // canonicalization wolframscript applies component-wise
      // (`3/Sqrt[18]` → `1/Sqrt[2]`, `5/Sqrt[70]` → `Sqrt[5/14]`). Built
      // literally the components came out as `3/Sqrt[18]`.
      // Exact: components as large as 2^64 square past the i128 range.
      let sum_sq: num_bigint::BigInt = int_vals
        .iter()
        .map(|x| num_bigint::BigInt::from(*x).pow(2u32))
        .sum();
      let norm_expr =
        make_sqrt(crate::functions::math_ast::bigint_to_expr(sum_sq));
      let result: Vec<Expr> = int_vals
        .iter()
        .map(|x| {
          crate::evaluator::evaluate_expr_to_expr(&div2(
            Expr::Integer(*x),
            norm_expr.clone(),
          ))
        })
        .collect::<Result<Vec<_>, _>>()?;
      return Ok(Expr::List(result.into()));
    }

    // Float path. Wolfram scales the vector as `v/norm`, which is a
    // multiply by the reciprocal — the last bit of each component follows
    // from that order, so dividing instead moves it (`Normalize[{3., 4.}]`
    // is `{0.6000000000000001, 0.8}`, not `{0.6, 0.8}`). A component that
    // lands on a whole number stays a machine real.
    let inv = 1.0 / norm;
    let result: Vec<Expr> = vals.iter().map(|x| Expr::Real(x * inv)).collect();
    Ok(Expr::List(result.into()))
  } else {
    // Scalar: Normalize[x] = x / Norm[x]
    let norm_val = norm_ast(args)?;
    // Without a norm (`x`, `a -> 1`) there is nothing to divide by.
    if matches!(&norm_val, Expr::FunctionCall { name, .. } if name == "Norm") {
      return Ok(unevaluated("Normalize", args));
    }
    // If norm is 0, return the original
    let is_zero = match &norm_val {
      Expr::Integer(0) => true,
      Expr::Real(f) if *f == 0.0 => true,
      _ => false,
    };
    if is_zero {
      return Ok(args[0].clone());
    }
    crate::evaluator::evaluate_function_call_ast(
      "Divide",
      &[args[0].clone(), norm_val],
    )
  }
}

/// Unitize[x] - returns 0 for 0, 1 for anything else
/// Unitize[x, dx] - returns 0 when |x| < dx, 1 otherwise
/// Unitize[list] - maps over lists
pub fn unitize_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.is_empty() || args.len() > 2 {
    return Err(InterpreterError::EvaluationError(
      "Unitize expects 1 or 2 arguments".into(),
    ));
  }

  // Two-argument form: Unitize[x, dx]
  if args.len() == 2 {
    // Thread over lists in the first argument.
    if let Expr::List(items) = &args[0] {
      let results: Result<Vec<Expr>, InterpreterError> = items
        .iter()
        .map(|x| unitize_ast(&[x.clone(), args[1].clone()]))
        .collect();
      return Ok(Expr::List(results?.into()));
    }

    let x_val = try_eval_to_f64(&args[0]);
    let tol_val = try_eval_to_f64(&args[1]);
    if let (Some(x), Some(tol)) = (x_val, tol_val) {
      if x.abs() < tol {
        return Ok(Expr::Integer(0));
      }
      return Ok(Expr::Integer(1));
    }

    // Non-numeric arguments remain unevaluated.
    return Ok(unevaluated("Unitize", args));
  }

  match &args[0] {
    Expr::Integer(0) => Ok(Expr::Integer(0)),
    Expr::Integer(_) => Ok(Expr::Integer(1)),
    Expr::Real(f) if *f == 0.0 => Ok(Expr::Integer(0)),
    Expr::Real(_) => Ok(Expr::Integer(1)),
    Expr::List(items) => {
      let results: Result<Vec<Expr>, InterpreterError> = items
        .iter()
        .map(|x| unitize_ast(std::slice::from_ref(x)))
        .collect();
      Ok(Expr::List(results?.into()))
    }
    _ => {
      // Numeric-eval fallback: if the argument collapses to a finite
      // non-zero real, Unitize is 1 (covers Pi, E, EulerGamma,
      // Sqrt[2], 2*Pi, 3/4, Log[2], ...). Zero numeric results are
      // already handled because Pi - Pi etc. simplify symbolically
      // before reaching Unitize.
      if let Some(v) = try_eval_to_f64(&args[0])
        && v.is_finite()
        && v != 0.0
      {
        return Ok(Expr::Integer(1));
      }
      Ok(unevaluated("Unitize", args))
    }
  }
}

/// Precision[x] - the number of significant decimal digits
/// Returns MachinePrecision for machine reals, Infinity for exact numbers
pub fn precision_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 1 {
    return Err(InterpreterError::EvaluationError(
      "Precision expects 1 argument".into(),
    ));
  }
  match &args[0] {
    Expr::Integer(_) | Expr::BigInteger(_) | Expr::Constant(_) => {
      Ok(id_expr("Infinity"))
    }
    Expr::Real(_) => Ok(id_expr("MachinePrecision")),
    Expr::BigFloat(digits, prec) => {
      // A literal zero BigFloat (e.g. `0.`20`, `0.``3`) reports
      // precision 0 in Wolfram — there are no significant digits when
      // the value itself is zero, so precision = -Log10(|0|) is treated
      // as 0 rather than the spec'd precision.
      if crate::functions::math_ast::numeric_utils::bigfloat_digits_are_zero(
        digits,
      ) {
        Ok(Expr::Real(0.0))
      } else {
        Ok(Expr::Real(*prec))
      }
    }
    Expr::Identifier(name)
      if name == "Infinity" || name == "ComplexInfinity" =>
    {
      Ok(id_expr("Infinity"))
    }
    // An arbitrary-precision complex number: |z| over the length of its
    // error vector, `√(e_x² + e_y²)`.
    arg if let Some(precision) = bigfloat_complex_precision(arg) => {
      Ok(Expr::Real(precision))
    }
    Expr::List(items) => {
      // Precision of a list is the minimum precision of its elements,
      // with one Wolfram-specific quirk: when both MachinePrecision and
      // arbitrary-precision Reals appear in the same list, the whole
      // result is MachinePrecision (machine arithmetic infects the mix).
      let mp: f64 = 15.954589770191003;
      let mut min_prec: Option<f64> = None;
      let mut min_is_machine = false;
      let mut saw_machine = false;
      let mut saw_arb = false;
      for item in items {
        let p = precision_ast(std::slice::from_ref(item))?;
        match p {
          Expr::Identifier(ref name) if name == "Infinity" => {}
          Expr::Identifier(ref name) if name == "MachinePrecision" => {
            saw_machine = true;
            match min_prec {
              None => {
                min_prec = Some(mp);
                min_is_machine = true;
              }
              Some(v) if mp < v => {
                min_prec = Some(mp);
                min_is_machine = true;
              }
              _ => {}
            }
          }
          Expr::Real(f) => {
            saw_arb = true;
            match min_prec {
              None => {
                min_prec = Some(f);
                min_is_machine = false;
              }
              Some(v) if f < v => {
                min_prec = Some(f);
                min_is_machine = false;
              }
              _ => {}
            }
          }
          _ => {}
        }
      }
      if saw_machine && saw_arb {
        return Ok(id_expr("MachinePrecision"));
      }
      match min_prec {
        Some(_) if min_is_machine => Ok(id_expr("MachinePrecision")),
        Some(p) => Ok(Expr::Real(p)),
        None => Ok(id_expr("Infinity")),
      }
    }
    // For symbolic expressions, check if any subexpression has finite precision.
    // If the minimum comes from a machine-real element, return the symbol
    // MachinePrecision (matches wolframscript). An operator node is taken
    // apart like a call: `(1.7 + 4. I)/2` is a machine complex number.
    compound @ (Expr::FunctionCall { .. }
    | Expr::BinaryOp { .. }
    | Expr::UnaryOp { .. }) => {
      let fargs: Vec<&Expr> = match compound {
        Expr::FunctionCall { args, .. } => args.iter().collect(),
        other => crate::syntax::expr_children(other),
      };
      let mp: f64 = 15.954589770191003;
      let mut min_prec: Option<f64> = None;
      let mut min_is_machine = false;
      for arg in fargs {
        let p = precision_ast(std::slice::from_ref(arg))?;
        match p {
          Expr::Identifier(ref name) if name == "Infinity" => {}
          Expr::Identifier(ref name) if name == "MachinePrecision" => {
            match min_prec {
              None => {
                min_prec = Some(mp);
                min_is_machine = true;
              }
              Some(v) if mp < v => {
                min_prec = Some(mp);
                min_is_machine = true;
              }
              _ => {}
            }
          }
          Expr::Real(f) => match min_prec {
            None => {
              min_prec = Some(f);
              min_is_machine = false;
            }
            Some(v) if f < v => {
              min_prec = Some(f);
              min_is_machine = false;
            }
            _ => {}
          },
          _ => {}
        }
      }
      match min_prec {
        Some(_) if min_is_machine => Ok(id_expr("MachinePrecision")),
        Some(p) => Ok(Expr::Real(p)),
        None => Ok(id_expr("Infinity")),
      }
    }
    _ => Ok(id_expr("Infinity")),
  }
}

/// Accuracy[x] - the number of significant decimal digits to the right of the decimal point
/// Returns Infinity for exact numbers, computes from precision for approximate numbers
pub fn accuracy_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 1 {
    return Err(InterpreterError::EvaluationError(
      "Accuracy expects 1 argument".into(),
    ));
  }
  match &args[0] {
    Expr::Integer(_) | Expr::BigInteger(_) | Expr::Constant(_) => {
      Ok(id_expr("Infinity"))
    }
    Expr::Real(f) => {
      // Accuracy = MachinePrecision - Log10[Abs[x]]
      // MachinePrecision ≈ 15.9546
      let machine_precision = 15.954589770191003_f64;
      if *f == 0.0 {
        // Accuracy[0.] is the negative log of the smallest distinguishable
        // machine number, i.e. MachinePrecision - Log10[$MinMachineNumber].
        // Wolfram uses 2^-1022 (smallest normalized double) here.
        let min_machine_number = f64::MIN_POSITIVE;
        return Ok(Expr::Real(machine_precision - min_machine_number.log10()));
      }
      let accuracy = machine_precision - f.abs().log10();
      Ok(Expr::Real(accuracy))
    }
    // Arbitrary-precision: Accuracy = Precision - Log10[Abs[x]]. The
    // BigFloat carries the precision in its own field; for x == 0 the
    // precision *is* the accuracy (Wolfram stores `0``a` as a 0 with
    // accuracy a, which we represent as a BigFloat whose precision field
    // already holds a — see the parser).
    Expr::BigFloat(_, prec) => {
      // The magnitude may lie far outside the machine range (`1.5`20*^500`).
      match super::arithmetic::scaled_parts(&args[0]) {
        Some((m, k)) if m != 0.0 => {
          Ok(Expr::Real(*prec - (m.abs().log10() + k as f64)))
        }
        _ => Ok(Expr::Real(*prec)),
      }
    }
    Expr::Identifier(name)
      if name == "Infinity"
        || name == "ComplexInfinity"
        || name == "Indeterminate" =>
    {
      Ok(id_expr("Infinity"))
    }
    Expr::BinaryOp {
      op: BinaryOperator::Divide,
      ..
    } => Ok(id_expr("Infinity")),
    // Complex number with finite-accuracy parts: apply Wolfram's formula
    // Accuracy[Complex[re, im]] = -Log10[Sqrt[10^(-2*Acc[re]) + 10^(-2*Acc[im])]].
    // Without this, `Accuracy[Complex[3.00``2, 4.00``2]]` would just take
    // min(2, 2) = 2 instead of the correct 1.8494…
    _ if try_complex_accuracy(&args[0]).is_some() => {
      Ok(try_complex_accuracy(&args[0]).unwrap())
    }
    // Compound arithmetic in BinaryOp form: take the minimum accuracy
    // across both operands (mirrors the FunctionCall Plus/Times path
    // below). Otherwise `Plus[BigFloat, Times[BigFloat, I]]` — the
    // canonical form of `Complex[3.00``2, 4.00``2]` — would fall through
    // to Infinity even though both operands have finite accuracy.
    Expr::BinaryOp {
      op:
        BinaryOperator::Plus
        | BinaryOperator::Minus
        | BinaryOperator::Times
        | BinaryOperator::Power,
      left,
      right,
    } => {
      let mut min_finite: Option<f64> = None;
      for arg in [left.as_ref(), right.as_ref()] {
        let a = accuracy_ast(std::slice::from_ref(arg))?;
        match a {
          Expr::Identifier(ref n) if n == "Infinity" => {}
          Expr::Real(v) => {
            min_finite = Some(min_finite.map_or(v, |m| m.min(v)));
          }
          _ => {
            return Ok(unevaluated("Accuracy", args));
          }
        }
      }
      Ok(match min_finite {
        Some(v) => Expr::Real(v),
        None => id_expr("Infinity"),
      })
    }
    // Symbolic identifiers (variables) have infinite accuracy
    Expr::Identifier(_) => Ok(id_expr("Infinity")),
    // For symbolic expressions and lists, take the minimum of the
    // children's accuracies. Wolfram: Accuracy[F[1.3, Pi, A]] → 15.840…,
    // picking the less-accurate Real over the exact Pi/A. Lists are
    // handled the same way: Accuracy[{1, 1.``5}] → 5.
    Expr::FunctionCall { args: fargs, .. } | Expr::List(fargs) => {
      let mut min_finite: Option<f64> = None;
      for arg in fargs {
        let a = accuracy_ast(std::slice::from_ref(arg))?;
        match a {
          Expr::Identifier(ref n) if n == "Infinity" => {}
          Expr::Real(v) => {
            min_finite = Some(min_finite.map_or(v, |m| m.min(v)));
          }
          _ => {
            // Some child still couldn't be reduced to a number — keep the
            // call symbolic rather than guess.
            return Ok(unevaluated("Accuracy", args));
          }
        }
      }
      Ok(match min_finite {
        Some(v) => Expr::Real(v),
        None => id_expr("Infinity"),
      })
    }
    _ => Ok(id_expr("Infinity")),
  }
}

/// Detect a complex number `Plus[real_part, Times[imag_part, I]]` (in
/// either FunctionCall or BinaryOp form) where both parts have finite
/// accuracy, and return Wolfram's combined accuracy:
///   Acc = -Log10[Sqrt[10^(-2*Acc[re]) + 10^(-2*Acc[im])]].
/// Returns None if the structure isn't a recognized real+imag pair, if
/// either part has infinite accuracy, or if there's no I factor — in
/// those cases the caller falls back to the generic min-of-children path.
fn try_complex_accuracy(expr: &Expr) -> Option<Expr> {
  let plus_args: Vec<Expr> = match expr {
    Expr::FunctionCall { name, args } if name == "Plus" && args.len() == 2 => {
      args.to_vec()
    }
    Expr::BinaryOp {
      op: BinaryOperator::Plus,
      left,
      right,
    } => vec![*left.clone(), *right.clone()],
    _ => return None,
  };
  let split = |term: &Expr| -> Option<(bool, Expr)> {
    // Returns (is_imaginary, raw_part). For pure imaginary `I`, raw_part
    // is the implicit coefficient `1`.
    if matches!(term, Expr::Identifier(s) if s == "I") {
      return Some((true, Expr::Integer(1)));
    }
    let factors: Vec<&Expr> = match term {
      Expr::FunctionCall { name, args } if name == "Times" => {
        args.iter().collect()
      }
      Expr::BinaryOp {
        op: BinaryOperator::Times,
        left,
        right,
      } => vec![left.as_ref(), right.as_ref()],
      _ => return Some((false, term.clone())),
    };
    let i_count = factors
      .iter()
      .filter(|f| matches!(f, Expr::Identifier(s) if s == "I"))
      .count();
    if i_count == 0 {
      return Some((false, term.clone()));
    }
    if i_count != 1 {
      return None;
    }
    let others: Vec<Expr> = factors
      .iter()
      .filter(|f| !matches!(f, Expr::Identifier(s) if s == "I"))
      .map(|f| (*f).clone())
      .collect();
    let coeff = if others.is_empty() {
      Expr::Integer(1)
    } else if others.len() == 1 {
      others.into_iter().next().unwrap()
    } else {
      times(others)
    };
    Some((true, coeff))
  };
  let (a_imag, a_part) = split(&plus_args[0])?;
  let (b_imag, b_part) = split(&plus_args[1])?;
  let (re_part, im_part) = match (a_imag, b_imag) {
    (false, true) => (a_part, b_part),
    (true, false) => (b_part, a_part),
    _ => return None,
  };
  let Expr::Real(re_acc) = accuracy_ast(&[re_part]).ok()? else {
    return None;
  };
  let Expr::Real(im_acc) = accuracy_ast(&[im_part]).ok()? else {
    return None;
  };
  // -log10(Sqrt[10^(-2 a_re) + 10^(-2 a_im)]).
  let combined =
    crate::combined_error_digits([2.0 * re_acc, 2.0 * im_acc])? / 2.0;
  Some(Expr::Real(combined))
}

/// How far `PowerExpand` goes.
struct PowerExpansion {
  /// Whether the logarithm of a number goes over its prime factors.
  primes: bool,
  /// `PowerExpand[expr, {x, …}]` expands only what contains one of these.
  variables: Option<Vec<Expr>>,
  /// `Assumptions -> a` keeps the phases, which `a` may then settle.
  phases: bool,
  /// That `a`, when it says something.
  assumption: Option<Expr>,
}

/// The angle each factor of a product contributes.
fn factor_angles(
  factors: &[Expr],
  power_parts: &dyn Fn(&Expr) -> Option<(Expr, Expr)>,
) -> Vec<Expr> {
  factors
    .iter()
    .filter(|f| !matches!(try_eval_to_f64(f), Some(v) if v > 0.0))
    .map(|f| match power_parts(f) {
      Some((base, exponent)) => power_angle(&base, &exponent),
      None => call1("Arg", f.clone()),
    })
    .collect()
}

impl PowerExpansion {
  /// The factors with those left alone taken together as one.
  fn grouped(&self, factors: Vec<Expr>) -> Vec<Expr> {
    if self.variables.is_none() {
      return factors;
    }
    let (mut covered, rest): (Vec<Expr>, Vec<Expr>) =
      factors.into_iter().partition(|f| self.covers(f));
    if !covered.is_empty() && !rest.is_empty() {
      covered.push(times(rest));
    }
    covered
  }

  fn covers(&self, base: &Expr) -> bool {
    // The variable itself, or a power of it.
    fn contains(e: &Expr, part: &Expr) -> bool {
      let same = crate::evaluator::pattern_matching::expr_equal;
      same(e, part)
        || match e {
          Expr::BinaryOp {
            op: BinaryOperator::Power,
            left,
            ..
          } => same(left, part),
          Expr::FunctionCall { name, args } if name == "Power" => {
            same(&args[0], part)
          }
          _ => false,
        }
    }
    self
      .variables
      .as_ref()
      .is_none_or(|variables| variables.iter().any(|v| contains(base, v)))
  }
}

/// `Floor[1/2 - Σ angle/(2 Pi)]`: how often the angles, added up, pass the
/// branch cut.
fn branch_turns(angles: Vec<Expr>, scope: &PowerExpansion) -> Expr {
  let refined = |e: Expr| match &scope.assumption {
    Some(a) => crate::evaluator::evaluate_function_call_ast(
      "Refine",
      &[e.clone(), a.clone()],
    )
    .unwrap_or(e),
    None => e,
  };
  let angles: Vec<Expr> = angles
    .into_iter()
    .map(&refined)
    .filter(|angle| !matches!(angle, Expr::Integer(0)))
    .collect();
  // One angle by itself is on the principal branch.
  if angles.is_empty()
    || matches!(angles.as_slice(), [Expr::FunctionCall { name, .. }]
      if name == "Arg")
  {
    return Expr::Integer(0);
  }

  let over_circle =
    |angle: Expr| neg(div2(angle, times2(Expr::Integer(2), const_expr("Pi"))));
  let mut terms =
    vec![call("Rational", vec![Expr::Integer(1), Expr::Integer(2)])];
  terms.extend(angles.into_iter().map(over_circle));
  refined(call1("Floor", plus(terms)))
}

/// The angle of `base^exponent`, as `Log[base]` gives it.
fn power_angle(base: &Expr, exponent: &Expr) -> Expr {
  if matches!(exponent, Expr::Integer(_))
    || expr_to_rational(exponent).is_some()
  {
    times2(exponent.clone(), call1("Arg", base.clone()))
  } else {
    call1("Im", times2(exponent.clone(), call1("Log", base.clone())))
  }
}

/// `2 Pi I turns`.
fn full_turns(turns: Expr) -> Expr {
  times(vec![
    Expr::Integer(2),
    const_expr("Pi"),
    id_expr("I"),
    turns,
  ])
}

/// PowerExpand[expr] - expand powers of products and powers
/// Rules: (a^b)^c -> a^(b*c), (a*b)^c -> a^c * b^c
pub fn power_expand_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  power_expand_with(args, true)
}

/// [`power_expand_ast`] with the logarithms of numbers left whole.
pub fn power_expand_inner_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  power_expand_with(args, false)
}

fn power_expand_with(
  args: &[Expr],
  primes: bool,
) -> Result<Expr, InterpreterError> {
  if args.is_empty() || args.len() > 3 {
    return Ok(unevaluated("PowerExpand", args));
  }
  let mut scope = PowerExpansion {
    primes,
    variables: None,
    phases: false,
    assumption: None,
  };
  for arg in &args[1..] {
    match arg {
      Expr::Rule {
        pattern,
        replacement,
      } if matches!(pattern.as_ref(), Expr::Identifier(o) if o == "Assumptions") => {
        if !matches!(replacement.as_ref(), Expr::Identifier(a) if a == "Automatic")
        {
          scope.phases = true;
          if !matches!(replacement.as_ref(), Expr::Identifier(t) if t == "True")
          {
            scope.assumption = Some(*replacement.clone());
          }
        }
      }
      Expr::Identifier(all) if all == "All" => {}
      Expr::List(items) => scope.variables = Some(items.to_vec()),
      single => scope.variables = Some(vec![single.clone()]),
    }
  }
  // The expanded factors are evaluated again so powers of a common base
  // that the expansion exposed combine (`(n^2)^(1/n)/n` is n^(-1 + 2/n)).
  crate::evaluator::evaluate_expr_to_expr(&power_expand_recursive(
    &args[0], &scope,
  ))
}

/// `Log[q]` of a composite fraction as the sum of the logarithms of its
/// prime factors.
fn logarithm_over_primes(q: &Expr) -> Option<Expr> {
  if !(matches!(q, Expr::Integer(_) | Expr::BigInteger(_))
    || matches!(q, Expr::FunctionCall { name, .. } if name == "Rational"))
  {
    return None;
  }
  let factors = crate::evaluator::evaluate_function_call_ast(
    "FactorInteger",
    std::slice::from_ref(q),
  )
  .ok()?;
  let Expr::List(factors) = &factors else {
    return None;
  };
  let mut terms = Vec::new();
  for factor in factors {
    let Expr::List(pair) = factor else {
      return None;
    };
    let [prime, exponent] = &pair[..] else {
      return None;
    };
    if matches!(prime, Expr::Integer(0 | 1)) {
      return None;
    }
    let log = match prime {
      Expr::Integer(-1) => times2(id_expr("I"), const_expr("Pi")),
      _ => call1("Log", prime.clone()),
    };
    terms.push(times2(exponent.clone(), log));
  }
  crate::evaluator::evaluate_expr_to_expr(&plus(terms)).ok()
}

/// `f[g[x]]` with `g` the function whose inverse `f` is.
fn undone_function(name: &str, arg: &Expr) -> Option<Expr> {
  let Expr::FunctionCall { name: inner, args } = arg else {
    return None;
  };
  (args.len() == 1 && name.strip_prefix("Arc") == Some(inner.as_str()))
    .then(|| args[0].clone())
}

fn power_expand_recursive(expr: &Expr, scope: &PowerExpansion) -> Expr {
  // Helper to extract (base, exponent) from any Power representation
  let extract_power = |e: &Expr| -> Option<(Expr, Expr)> {
    match e {
      Expr::BinaryOp {
        op: BinaryOperator::Power,
        left,
        right,
      } => Some((*left.clone(), *right.clone())),
      Expr::FunctionCall { name, args }
        if name == "Power" && args.len() == 2 =>
      {
        Some((args[0].clone(), args[1].clone()))
      }
      // Sqrt[x] = Power[x, 1/2]
      expr if is_sqrt(expr).is_some() => {
        let sqrt_arg = is_sqrt(expr).unwrap();
        Some((
          sqrt_arg.clone(),
          call("Rational", vec![Expr::Integer(1), Expr::Integer(2)]),
        ))
      }
      _ => None,
    }
  };

  // Helper to recursively collect all Times factors (flattening nested Times
  // and converting Divide to Times with Power[..., -1])
  fn collect_times_factors(e: &Expr) -> Vec<Expr> {
    match e {
      Expr::FunctionCall { name, args }
        if name == "Times" && args.len() >= 2 =>
      {
        args.iter().flat_map(collect_times_factors).collect()
      }
      Expr::BinaryOp {
        op: BinaryOperator::Times,
        left,
        right,
      } => {
        let mut factors = collect_times_factors(left);
        factors.extend(collect_times_factors(right));
        factors
      }
      Expr::BinaryOp {
        op: BinaryOperator::Divide,
        left,
        right,
      } => {
        let mut factors = collect_times_factors(left);
        factors.push(pow2(*right.clone(), Expr::Integer(-1)));
        factors
      }
      _ => vec![e.clone()],
    }
  }

  let extract_times = |e: &Expr| -> Option<Vec<Expr>> {
    let factors = collect_times_factors(e);
    if factors.len() >= 2 {
      Some(factors)
    } else {
      None
    }
  };

  match expr {
    _ if extract_power(expr).is_some() => {
      let (raw_base, raw_exp) = extract_power(expr).unwrap();
      let base = power_expand_recursive(&raw_base, scope);
      let exp = power_expand_recursive(&raw_exp, scope);

      // (a^b)^c -> a^(b*c)
      if let Some((inner_base, inner_exp)) = extract_power(&base)
        && scope.covers(&inner_base)
      {
        let phase = scope.phases.then(|| {
          let turns =
            branch_turns(vec![power_angle(&inner_base, &inner_exp)], scope);
          pow2(const_expr("E"), times2(exp.clone(), full_turns(turns)))
        });
        let new_exp = match times_ast(&[inner_exp.clone(), exp.clone()]) {
          Ok(r) => r,
          Err(_) => times2(inner_exp, exp),
        };
        let power = pow2(inner_base, new_exp);
        let power = match phase {
          Some(phase) => times2(phase, power),
          None => power,
        };
        return match crate::evaluator::evaluate_expr_to_expr(&power) {
          Ok(r) => r,
          Err(_) => expr.clone(),
        };
      }

      // (a*b*...)^c -> a^c * b^c * ...
      // Also applies (a^r)^c -> a^(r*c) for each factor
      if let Some(factors) = extract_times(&base)
        && let factors = scope.grouped(factors)
        && factors.len() >= 2
      {
        let phase = scope.phases.then(|| {
          let turns =
            branch_turns(factor_angles(&factors, &extract_power), scope);
          pow2(const_expr("E"), times2(exp.clone(), full_turns(turns)))
        });
        let mut expanded: Vec<Expr> = factors
          .iter()
          .map(|factor| {
            // If factor is itself a power, apply (a^r)^c -> a^(r*c)
            if let Some((inner_base, inner_exp)) = extract_power(factor)
              && scope.covers(&inner_base)
            {
              let new_exp = match times_ast(&[inner_exp.clone(), exp.clone()]) {
                Ok(r) => r,
                Err(_) => times2(inner_exp, exp.clone()),
              };
              match power_two(&inner_base, &new_exp) {
                Ok(r) => r,
                Err(_) => pow2(inner_base, new_exp),
              }
            } else {
              match power_two(factor, &exp) {
                Ok(r) => r,
                Err(_) => pow2(factor.clone(), exp.clone()),
              }
            }
          })
          .collect();
        expanded.extend(phase);
        return match times_ast(&expanded) {
          Ok(r) => r,
          Err(_) => times(expanded),
        };
      }

      // E^(a*Log[b]) -> b^a  and  E^Log[b] -> b
      if matches!(&base, Expr::Constant(c) if c == "E") {
        // Check if exponent is Log[b]
        if let Expr::FunctionCall { name: ln, args: la } = &exp
          && ln == "Log"
          && la.len() == 1
        {
          return la[0].clone();
        }
        // Check if exponent is a product containing Log[b]
        let exp_factors = collect_times_factors(&exp);
        if exp_factors.len() >= 2 {
          // Find the Log factor
          let log_idx = exp_factors.iter().position(|f| {
            matches!(f, Expr::FunctionCall { name, args } if name == "Log" && args.len() == 1)
          });
          if let Some(idx) = log_idx
            && let Expr::FunctionCall { args: la, .. } = &exp_factors[idx]
          {
            let log_arg = la[0].clone();
            // Remaining factors form the new exponent
            let mut remaining: Vec<Expr> = exp_factors.clone();
            remaining.remove(idx);
            let new_exp = if remaining.len() == 1 {
              remaining.into_iter().next().unwrap()
            } else {
              match times_ast(&remaining) {
                Ok(r) => r,
                Err(_) => {
                  return pow2(base, exp);
                }
              }
            };
            return match power_two(&log_arg, &new_exp) {
              Ok(r) => r,
              Err(_) => pow2(log_arg, new_exp),
            };
          }
        }
      }

      pow2(base, exp)
    }
    // Log expansion rules (assuming positive reals):
    // Log[a*b*...] -> Log[a] + Log[b] + ...
    // Log[a^b] -> b*Log[a]
    Expr::FunctionCall { name, args } if name == "Log" && args.len() == 1 => {
      // The logarithm of a power of a product or power keeps the exponent
      // in front of the sum: `Log[Sqrt[-x]]` is `(I Pi + Log[x])/2`.
      if !scope.phases
        && scope.variables.is_none()
        && let Some((base, exponent)) = extract_power(&args[0])
        && (extract_times(&base).is_some() || extract_power(&base).is_some())
      {
        let logarithm = power_expand_recursive(&call1("Log", base), scope);
        let exponent = power_expand_recursive(&exponent, scope);
        return times_ast(&[exponent, logarithm])
          .unwrap_or_else(|_| expr.clone());
      }
      // First, recursively expand the argument
      let expanded_arg = power_expand_recursive(&args[0], scope);

      // Log of a quotient: Log[a/b] -> Log[a] - Log[b]
      // Convert a/b to Times[a, Power[b, -1]] and fall through to product rule
      let expanded_arg = match &expanded_arg {
        Expr::BinaryOp {
          op: BinaryOperator::Divide,
          left,
          right,
        } => {
          times(vec![*left.clone(), pow2(*right.clone(), Expr::Integer(-1))])
        }
        _ => expanded_arg,
      };

      // Log of a product: Log[a*b*...] -> Log[a] + Log[b] + ...
      if let Some(factors) = extract_times(&expanded_arg)
        && let factors = scope.grouped(factors)
        && factors.len() >= 2
      {
        let plain = PowerExpansion {
          primes: scope.primes,
          variables: scope.variables.clone(),
          phases: false,
          assumption: None,
        };
        let turns = scope.phases.then(|| {
          full_turns(branch_turns(
            factor_angles(&factors, &extract_power),
            scope,
          ))
        });
        let mut log_terms: Vec<Expr> = factors
          .iter()
          .map(|f| power_expand_recursive(&call1("Log", f.clone()), &plain))
          .collect();
        log_terms.extend(turns);
        return match plus_ast(&log_terms) {
          Ok(r) => r,
          Err(_) => plus(log_terms),
        };
      }

      // Log of a power: Log[a^b] -> b*Log[a]
      if let Some((base, exp)) = extract_power(&expanded_arg)
        && scope.covers(&base)
      {
        let turns = scope.phases.then(|| {
          full_turns(branch_turns(vec![power_angle(&base, &exp)], scope))
        });
        let log_expr = call1("Log", base);
        // Evaluate Log[base] to simplify cases like Log[E] -> 1
        let log_base = crate::evaluator::evaluate_expr_to_expr(&log_expr)
          .unwrap_or(log_expr);
        let log_base = power_expand_recursive(&log_base, scope);
        return match times_ast(&[exp, log_base]) {
          Ok(r) => match turns {
            Some(turns) => plus2(turns, r),
            None => r,
          },
          Err(_) => call1("Log", expanded_arg),
        };
      }

      // The logarithm of a fraction goes over the primes in it.
      if scope.primes
        && !scope.phases
        && scope.variables.is_none()
        && let Some(log) = logarithm_over_primes(&expanded_arg)
      {
        return log;
      }

      // Evaluate Log to simplify cases like Log[E] -> 1, Log[1] -> 0
      let log_expr = call1("Log", expanded_arg.clone());
      crate::evaluator::evaluate_expr_to_expr(&log_expr).unwrap_or(log_expr)
    }
    // `f^(-1)[f[x]]` is `x`, wherever the branch cuts lie.
    Expr::FunctionCall { name, args }
      if !scope.phases
        && args.len() == 1
        && let Some(inner) = undone_function(name, &args[0]) =>
    {
      power_expand_recursive(&inner, scope)
    }
    // ProductLog[x E^x] is x.
    Expr::FunctionCall { name, args }
      if !scope.phases
        && name == "ProductLog"
        && args.len() == 1
        && let factors = collect_times_factors(&args[0])
        && let Some(at) = factors.iter().position(|f| {
          extract_power(f).is_some_and(|(base, _)| {
            matches!(&base, Expr::Constant(e) | Expr::Identifier(e) if e == "E")
          })
        })
        && let Some((_, exponent)) = extract_power(&factors[at])
        && let rest = factors
          .iter()
          .enumerate()
          .filter(|(i, _)| *i != at)
          .map(|(_, f)| f.clone())
          .collect::<Vec<Expr>>()
        && let Ok(rest) = times_ast(&rest)
        && crate::evaluator::pattern_matching::expr_equal(&rest, &exponent) =>
    {
      power_expand_recursive(&exponent, scope)
    }
    Expr::Comparison {
      operands,
      operators,
    } => Expr::Comparison {
      operands: operands
        .iter()
        .map(|e| power_expand_recursive(e, scope))
        .collect(),
      operators: operators.clone(),
    },
    Expr::FunctionCall { name, args } => {
      let new_args: Vec<Expr> = args
        .iter()
        .map(|e| power_expand_recursive(e, scope))
        .collect();
      Expr::FunctionCall {
        name: name.clone(),
        args: new_args.into(),
      }
    }
    Expr::BinaryOp { op, left, right } => binop(
      *op,
      power_expand_recursive(left, scope),
      power_expand_recursive(right, scope),
    ),
    Expr::UnaryOp { op, operand } => Expr::UnaryOp {
      op: *op,
      operand: Box::new(power_expand_recursive(operand, scope)),
    },
    Expr::List(items) => Expr::List(
      items
        .iter()
        .map(|e| power_expand_recursive(e, scope))
        .collect(),
    ),
    _ => expr.clone(),
  }
}

// ─── Variables ──────────────────────────────────────────────────────

/// Variables[expr] - list of variables in a polynomial expression
pub fn variables_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 1 {
    return Err(InterpreterError::EvaluationError(
      "Variables expects exactly 1 argument".into(),
    ));
  }
  let mut vars = Vec::new();
  collect_variables(&args[0], &mut vars);
  // A string on its own, or in a list, counts as one.
  fn strings(e: &Expr, vars: &mut Vec<Expr>) {
    match e {
      Expr::String(_) => vars.push(e.clone()),
      Expr::List(items) => items.iter().for_each(|i| strings(i, vars)),
      _ => {}
    }
  }
  strings(&args[0], &mut vars);
  // A quantity such as `Log[3]` or `EulerGamma` is a coefficient.
  vars.retain(|v| !crate::functions::predicate_ast::is_numeric_q(v));
  // Deduplicate while preserving order
  let mut seen = std::collections::HashSet::new();
  vars.retain(|v| seen.insert(expr_to_string(v)));
  // For List input, sort in canonical order (alphabetical);
  // for non-List input, preserve first-appearance order (matching Wolfram).
  if matches!(&args[0], Expr::List(_)) {
    vars.sort_by(crate::functions::list_helpers_ast::canonical_cmp);
  }
  Ok(Expr::List(vars.into()))
}

/// The variables of a list of polynomials together with the constants, such
/// as `Log[3]`, that they are polynomials in as well.
pub(crate) fn polynomial_kernels(polynomials: &[Expr]) -> Vec<Expr> {
  let mut kernels = Vec::new();
  for polynomial in polynomials {
    collect_variables(polynomial, &mut kernels);
  }
  let mut seen = std::collections::HashSet::new();
  kernels.retain(|v| seen.insert(expr_to_string(v)));
  kernels.sort_by_key(expr_to_string);
  kernels
}

fn collect_variables(expr: &Expr, vars: &mut Vec<Expr>) {
  // A rule, a relation or a logical expression is no part of a polynomial,
  // and names no variable.
  let head = crate::evaluator::pattern_matching::get_expr_head(expr);
  if matches!(
    head.as_str(),
    "Rule"
      | "RuleDelayed"
      | "Equal"
      | "Unequal"
      | "Less"
      | "Greater"
      | "LessEqual"
      | "GreaterEqual"
      | "Inequality"
      | "And"
      | "Or"
      | "Not"
      | "Nand"
      | "Nor"
      | "Xor"
      | "Implies"
      | "Equivalent"
      | "SameQ"
      | "UnsameQ"
      | "Exists"
      | "ForAll"
  ) {
    return;
  }
  match expr {
    Expr::Integer(_)
    | Expr::Real(_)
    | Expr::BigInteger(_)
    | Expr::BigFloat(_, _) => {}
    Expr::String(_) => {}
    // A series is made of its variable, its point and its coefficients.
    Expr::FunctionCall { name, args }
      if name == "SeriesData" && args.len() == 6 =>
    {
      if let Expr::List(coefficients) = &args[2]
        && !coefficients.is_empty()
      {
        let mut own = Vec::new();
        for part in &args[..3] {
          collect_variables(part, &mut own);
        }
        own.sort_by(crate::functions::list_helpers_ast::canonical_cmp);
        vars.extend(own);
      }
    }
    Expr::Identifier(s) => {
      // Skip built-in constants
      if !matches!(
        s.as_str(),
        "Pi" | "E" | "I" | "Infinity" | "ComplexInfinity" | "Indeterminate"
      ) {
        vars.push(expr.clone());
      }
    }
    Expr::List(items) => {
      for item in items {
        collect_variables(item, vars);
      }
    }
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      left,
      right,
    } => collect_power_variables(expr, left, right, vars),
    Expr::FunctionCall { name, args } if name == "Power" && args.len() == 2 => {
      collect_power_variables(expr, &args[0], &args[1], vars);
    }
    Expr::BinaryOp { op, left, right } => {
      match op {
        BinaryOperator::Plus
        | BinaryOperator::Minus
        | BinaryOperator::Times
        | BinaryOperator::Divide => {
          collect_variables(left, vars);
          collect_variables(right, vars);
        }
        _ => {
          // Treat as atomic variable-like term
          vars.push(expr.clone());
        }
      }
    }
    Expr::FunctionCall { name, args } => {
      match name.as_str() {
        "Plus" | "Times" | "Power" | "Rational" => {
          for arg in args {
            collect_variables(arg, vars);
          }
        }
        // An interval or a quantity counts as a number.
        "Interval" | "Quantity" => {}
        "DirectedEdge" | "UndirectedEdge" => {}
        _ => {
          // Non-polynomial function (like Sin, Cos) — treat as variable
          vars.push(expr.clone());
        }
      }
    }
    Expr::UnaryOp { op: _, operand } => {
      collect_variables(operand, vars);
    }
    _ => {
      vars.push(expr.clone());
    }
  }
}

/// A power with a numeric exponent contributes the variables of its base;
/// one with a symbolic exponent is a variable as a whole (`x^n`), unless its
/// base is a number, which makes it no polynomial variable at all (`E^x`).
fn collect_power_variables(
  expr: &Expr,
  base: &Expr,
  exp: &Expr,
  vars: &mut Vec<Expr>,
) {
  if crate::functions::predicate_ast::is_numeric_q(exp) {
    // Only a rational power is one of a polynomial in roots.
    if expr_to_rational(exp).is_some()
      || crate::functions::predicate_ast::is_numeric_q(base)
    {
      collect_variables(base, vars);
    } else if try_eval_to_f64(exp).is_some_and(|v| v < 0.0) {
      let up = crate::evaluator::evaluate_expr_to_expr(&pow2(
        base.clone(),
        neg(exp.clone()),
      ));
      vars.push(up.unwrap_or_else(|_| expr.clone()));
    } else {
      vars.push(expr.clone());
    }
  } else if !crate::functions::predicate_ast::is_numeric_q(base) {
    vars.push(expr.clone());
  }
}

/// What is wrong with the kernel and initial values of a
/// `LinearRecurrence` call, checked before its argument count: either is
/// no rectangular array (`rectt`), or they do not fit together (`invd`).
/// The kernel holds scalars, or square matrices that act (by `Dot`) on
/// initial values whose first dimension matches; it must not be longer
/// than the initial values.
pub(crate) fn linear_recurrence_shape_message(args: &[Expr]) -> Option<String> {
  use crate::syntax::MessagePiece::{Expr as E, Text as T};
  let call = unevaluated("LinearRecurrence", args);
  // A ragged array has fewer dimensions than levels of lists.
  fn list_depth(e: &Expr) -> usize {
    match e {
      Expr::List(items) => 1 + items.iter().map(list_depth).max().unwrap_or(0),
      _ => 0,
    }
  }
  let rectangular = |e: &Expr| {
    matches!(e, Expr::List(_))
      && matches!(
        crate::functions::list_helpers_ast::dimensions_ast(
          std::slice::from_ref(e)
        ),
        Ok(Expr::List(ref dims)) if dims.len() == list_depth(e)
      )
  };
  for (i, arg) in args.iter().take(2).enumerate() {
    if !rectangular(arg) {
      return Some(crate::syntax::format_message_pieces(&[
        T(format!(
          "LinearRecurrence::rectt: Rectangular array expected at position \
           {} in ",
          i + 1
        )),
        E(&call),
        T(".".to_string()),
      ]));
    }
  }
  let (Expr::List(kernel), Expr::List(init)) = (&args[0], &args[1]) else {
    return None;
  };
  if linear_recurrence_kernel_kind(kernel, init).is_none() {
    return Some(crate::syntax::format_message_pieces(&[
      T("LinearRecurrence::invd: The arguments ".to_string()),
      E(&args[0]),
      T(" and ".to_string()),
      E(&args[1]),
      T(" in ".to_string()),
      E(&call),
      T(" have incompatible dimensions.".to_string()),
    ]));
  }
  None
}

/// LinearRecurrence[ker, init, n] - generates a linear recurrence sequence of length n.
/// LinearRecurrence[ker, init, {nmin, nmax}] - returns elements nmin through nmax.
/// LinearRecurrence[ker, init, {n}] - returns the list containing only the nth element.
pub fn linear_recurrence_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 3 {
    return Ok(unevaluated("LinearRecurrence", args));
  }
  if let Some(message) = linear_recurrence_shape_message(args) {
    crate::emit_message(&message);
    return Ok(unevaluated("LinearRecurrence", args));
  }
  let (Expr::List(kernel), Expr::List(init)) = (&args[0], &args[1]) else {
    return Ok(unevaluated("LinearRecurrence", args));
  };
  let matrix_kernel = linear_recurrence_kernel_kind(kernel, init) == Some(true);
  let (kernel, init) = (kernel.clone(), init.clone());
  let apply = |coeff: &Expr, value: &Expr| {
    if matrix_kernel {
      Expr::FunctionCall {
        name: "Dot".to_string(),
        args: vec![coeff.clone(), value.clone()].into(),
      }
    } else {
      times2(coeff.clone(), value.clone())
    }
  };

  // Parse the third argument: n, {n}, or {nmin, nmax}
  let (total_n, range) = match &args[2] {
    Expr::Integer(n) if *n >= 0 => (*n as usize, None),
    Expr::List(items) if items.len() == 1 => {
      if let Some(n) = expr_to_i128(&items[0]) {
        if n < 1 {
          if matrix_kernel {
            return Ok(unevaluated("LinearRecurrence", args));
          }
          return linear_recurrence_backward(&kernel[..], &init[..], n, n).map(
            |r| r.unwrap_or_else(|| unevaluated("LinearRecurrence", args)),
          );
        }
        (n as usize, Some((n as usize, n as usize)))
      } else {
        return Ok(unevaluated("LinearRecurrence", args));
      }
    }
    Expr::List(items) if items.len() == 2 => {
      if let (Some(nmin), Some(nmax)) =
        (expr_to_i128(&items[0]), expr_to_i128(&items[1]))
        && nmin <= nmax
      {
        if nmin < 1 {
          if matrix_kernel {
            return Ok(unevaluated("LinearRecurrence", args));
          }
          return linear_recurrence_backward(
            &kernel[..],
            &init[..],
            nmin,
            nmax,
          )
          .map(|r| r.unwrap_or_else(|| unevaluated("LinearRecurrence", args)));
        }
        (nmax as usize, Some((nmin as usize, nmax as usize)))
      } else {
        return Ok(unevaluated("LinearRecurrence", args));
      }
    }
    _ => {
      return Ok(unevaluated("LinearRecurrence", args));
    }
  };

  // (An infinite initial value has no part in the elimination.)
  let infinite = |e: &Expr| {
    crate::functions::calculus_ast::is_infinity(e)
      || crate::functions::calculus_ast::is_negative_infinity(e)
      || matches!(e, Expr::Identifier(s) if s == "ComplexInfinity")
  };
  if total_n > init.len() && init.iter().any(infinite) {
    crate::emit_message(
      "RowReduce::inf: Input matrix contains an infinite entry.",
    );
    return Ok(unevaluated("LinearRecurrence", args));
  }
  let mut seq = init.clone();

  // Extend sequence to total_n elements
  while seq.len() < total_n {
    let mut next = Expr::Integer(0);
    for (i, coeff) in kernel.iter().enumerate() {
      let idx = seq.len() - 1 - i;
      let term = apply(coeff, &seq[idx]);
      next = plus2(next, term);
    }
    // Evaluate the expression to simplify
    let evaluated = crate::evaluator::evaluate_expr_to_expr(&next)?;
    seq.push(evaluated);
  }

  match range {
    None => Ok(Expr::List(seq[..total_n].to_vec().into())),
    Some((nmin, nmax)) => Ok(Expr::List(seq[nmin - 1..nmax].to_vec().into())),
  }
}

/// LinearRecurrence[ker, init, {nmin, nmax}] with nmin < 1: the terms before
/// the initial values solve the recurrence for its oldest term,
/// a[n - k] = (a[n] - Σ_{i<k} ker[i] a[n - i]) / ker[k], which needs a
/// nonzero last kernel entry.
/// Whether a LinearRecurrence kernel is made of square matrices (`Some(true)`)
/// or of scalars (`Some(false)`); `None` when it does not fit the initial
/// values — an empty kernel, fewer initial values than kernel entries, a
/// vector entry, or matrices whose size differs from the initial values'.
fn linear_recurrence_kernel_kind(
  kernel: &[Expr],
  init: &[Expr],
) -> Option<bool> {
  if kernel.is_empty() || init.len() < kernel.len() {
    return None;
  }
  let square_size = |e: &Expr| -> Option<usize> {
    let Expr::List(rows) = e else { return None };
    let n = rows.len();
    (n > 0
      && rows.iter().all(|r| {
        matches!(r, Expr::List(cols) if cols.len() == n
          && cols.iter().all(|c| !matches!(c, Expr::List(_))))
      }))
    .then_some(n)
  };
  if kernel.iter().all(|k| !matches!(k, Expr::List(_))) {
    return Some(false);
  }
  let n = square_size(&kernel[0])?;
  let fits = kernel.iter().all(|k| square_size(k) == Some(n))
    && init
      .iter()
      .all(|v| matches!(v, Expr::List(items) if items.len() == n));
  fits.then_some(true)
}

fn linear_recurrence_backward(
  kernel: &[Expr],
  init: &[Expr],
  nmin: i128,
  nmax: i128,
) -> Result<Option<Expr>, InterpreterError> {
  let k = kernel.len();
  if k == 0 || init.len() < k || is_expr_zero(&kernel[k - 1]) {
    return Ok(None);
  }
  // seq[j] holds a[first + j].
  let mut seq: std::collections::VecDeque<Expr> =
    init.iter().cloned().collect();
  let mut first: i128 = 1;
  while first > nmin {
    let mut rest = Expr::Integer(0);
    for i in 1..k {
      rest = plus2(rest, times2(kernel[i - 1].clone(), seq[k - 1 - i].clone()));
    }
    let older = crate::evaluator::evaluate_expr_to_expr(&times2(
      plus2(seq[k - 1].clone(), times2(Expr::Integer(-1), rest)),
      pow2(kernel[k - 1].clone(), Expr::Integer(-1)),
    ))?;
    seq.push_front(older);
    first -= 1;
  }
  while (seq.len() as i128) < nmax - first + 1 {
    let mut next = Expr::Integer(0);
    for (i, coeff) in kernel.iter().enumerate() {
      let idx = seq.len() - 1 - i;
      next = plus2(next, times2(coeff.clone(), seq[idx].clone()));
    }
    seq.push_back(crate::evaluator::evaluate_expr_to_expr(&next)?);
  }
  let from = (nmin - first) as usize;
  let to = (nmax - first) as usize;
  Ok(Some(Expr::List(
    seq.range(from..=to).cloned().collect::<Vec<_>>().into(),
  )))
}

/// EuclideanDistance[u, v] - Euclidean distance between two points
/// WarpingDistance[s1, s2] - dynamic time warping distance between two numeric
/// sequences, with the default Manhattan (|a - b|) local cost. The result is
/// the accumulated cost along the optimal warping path (a Real, matching
/// wolframscript). Returns None when an argument isn't a numeric sequence.
fn warping_distance_value(a: &Expr, b: &Expr) -> Option<f64> {
  let to_vec = |e: &Expr| -> Option<Vec<f64>> {
    match e {
      Expr::List(items) => items.iter().map(try_eval_to_f64).collect(),
      _ => None,
    }
  };
  let a = to_vec(a)?;
  let b = to_vec(b)?;
  let (n, m) = (a.len(), b.len());
  if n == 0 || m == 0 {
    return None;
  }
  let inf = f64::INFINITY;
  let mut dp = vec![vec![inf; m + 1]; n + 1];
  dp[0][0] = 0.0;
  for i in 1..=n {
    for j in 1..=m {
      let cost = (a[i - 1] - b[j - 1]).abs();
      dp[i][j] = cost + dp[i - 1][j].min(dp[i][j - 1]).min(dp[i - 1][j - 1]);
    }
  }
  Some(dp[n][m])
}

/// Backtrace the DTW cost matrix, returning the correspondence path as a
/// pair of 1-indexed index lists into `a` and `b`. On ties the diagonal step
/// is preferred, then the step advancing the longer remaining sequence,
/// matching wolframscript's WarpingCorrespondence path.
fn warping_correspondence_path(
  a: &Expr,
  b: &Expr,
) -> Option<(Vec<i128>, Vec<i128>)> {
  let to_vec = |e: &Expr| -> Option<Vec<f64>> {
    match e {
      Expr::List(items) => items.iter().map(try_eval_to_f64).collect(),
      _ => None,
    }
  };
  let a = to_vec(a)?;
  let b = to_vec(b)?;
  let (n, m) = (a.len(), b.len());
  if n == 0 || m == 0 {
    return None;
  }
  let inf = f64::INFINITY;
  let mut dp = vec![vec![inf; m + 1]; n + 1];
  dp[0][0] = 0.0;
  for i in 1..=n {
    for j in 1..=m {
      let cost = (a[i - 1] - b[j - 1]).abs();
      dp[i][j] = cost + dp[i - 1][j].min(dp[i][j - 1]).min(dp[i - 1][j - 1]);
    }
  }

  let (mut i, mut j) = (n, m);
  let mut pi = vec![i as i128];
  let mut pj = vec![j as i128];
  while i > 1 || j > 1 {
    let diag = if i > 1 && j > 1 {
      dp[i - 1][j - 1]
    } else {
      inf
    };
    let up = if i > 1 { dp[i - 1][j] } else { inf };
    let left = if j > 1 { dp[i][j - 1] } else { inf };
    let best = diag.min(up).min(left);
    // Prefer the diagonal on ties; otherwise advance the coordinate with more
    // remaining steps so both sequences are consumed evenly.
    if diag <= best {
      i -= 1;
      j -= 1;
    } else if up == best && (j == 1 || up <= left) {
      i -= 1;
    } else {
      j -= 1;
    }
    pi.push(i as i128);
    pj.push(j as i128);
  }
  pi.reverse();
  pj.reverse();
  Some((pi, pj))
}

/// WarpingCorrespondence[s1, s2] — the dynamic-time-warping alignment path
/// between two numeric sequences, given as a pair of 1-indexed index lists.
pub fn warping_correspondence_ast(
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  let unevaluated = || Ok(unevaluated("WarpingCorrespondence", args));
  if args.len() != 2 {
    return unevaluated();
  }
  if let Some((pi, pj)) = warping_correspondence_path(&args[0], &args[1]) {
    Ok(Expr::List(
      vec![
        Expr::List(
          pi.into_iter().map(Expr::Integer).collect::<Vec<_>>().into(),
        ),
        Expr::List(
          pj.into_iter().map(Expr::Integer).collect::<Vec<_>>().into(),
        ),
      ]
      .into(),
    ))
  } else {
    let is_numeric_vec = |e: &Expr| {
      matches!(e, Expr::List(items) if !items.is_empty()
        && items.iter().all(|x| try_eval_to_f64(x).is_some()))
    };
    if let Some(bad) = args.iter().find(|a| !is_numeric_vec(a)) {
      crate::emit_message(&crate::syntax::format_message_pieces(&[
crate::syntax::MessagePiece::Text("WarpingCorrespondence::invarg: Expecting a real-valued numeric or Boolean vector or matrix instead of ".to_string()),
crate::syntax::MessagePiece::Expr(bad),
crate::syntax::MessagePiece::Text(".".to_string()),
]));
    }
    unevaluated()
  }
}

pub fn warping_distance_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() == 2 {
    if let Some(d) = warping_distance_value(&args[0], &args[1]) {
      return Ok(Expr::Real(d));
    }
    // Identify the offending (non-numeric-vector) argument, matching the
    // wolframscript WarpingDistance::invarg message.
    let is_numeric_vec = |e: &Expr| {
      matches!(e, Expr::List(items) if !items.is_empty()
        && items.iter().all(|x| try_eval_to_f64(x).is_some()))
    };
    if let Some(bad) = args.iter().find(|a| !is_numeric_vec(a)) {
      crate::emit_message(&crate::syntax::format_message_pieces(&[
crate::syntax::MessagePiece::Text("WarpingDistance::invarg: Expecting a real-valued numeric or Boolean vector or matrix instead of ".to_string()),
crate::syntax::MessagePiece::Expr(bad),
crate::syntax::MessagePiece::Text(".".to_string()),
]));
    }
  }
  Ok(unevaluated("WarpingDistance", args))
}

/// A distance between vectors of different lengths: wolframscript's
/// `bldim` message, and the call stays unevaluated.
pub(crate) fn distance_bldim(head: &str, args: &[Expr]) -> Expr {
  use crate::syntax::MessagePiece;
  crate::emit_message(&crate::syntax::format_message_pieces(&[
    MessagePiece::Text(format!("{head}::bldim: The arguments ")),
    MessagePiece::Expr(&args[0]),
    MessagePiece::Text(" and ".to_string()),
    MessagePiece::Expr(&args[1]),
    MessagePiece::Text(" do not have compatible dimensions.".to_string()),
  ]));
  crate::helpers::unevaluated(head, args)
}

/// A list of non-lists, or of equally long rows of non-lists.
fn is_vector_or_matrix(e: &Expr) -> bool {
  let Expr::List(items) = e else {
    return false;
  };
  let flat = |items: &[Expr]| !items.iter().any(|i| matches!(i, Expr::List(_)));
  flat(items)
    || items.iter().all(|row| {
      matches!((row, &items[0]), (Expr::List(row), Expr::List(first))
        if row.len() == first.len() && flat(row))
    })
}

/// `::nvm` for an argument of a distance that is a list but neither a
/// vector nor a matrix; the refused call, unevaluated, or `None`.
pub(crate) fn distance_shape_check(head: &str, args: &[Expr]) -> Option<Expr> {
  use crate::syntax::MessagePiece;
  let (i, bad) = args
    .iter()
    .enumerate()
    .find(|(_, a)| matches!(a, Expr::List(_)) && !is_vector_or_matrix(a))?;
  let refused = crate::helpers::unevaluated(head, args);
  crate::emit_message(&crate::syntax::format_message_pieces(&[
    MessagePiece::Text(format!("{head}::nvm: The argument ")),
    MessagePiece::Expr(bad),
    MessagePiece::Text(format!(" at position {} of ", i + 1)),
    MessagePiece::Expr(&refused),
    MessagePiece::Text(" should be a number, vector or matrix.".to_string()),
  ]));
  Some(refused)
}

/// The norm distances (Euclidean, squared Euclidean, Manhattan,
/// Chessboard) between a scalar and a list, two nested lists or two empty
/// ones are `Norm[u - v, p]` (squared when asked), as in wolframscript; a
/// norm that stays unevaluated (`Norm::nvm`) leaves the call unevaluated.
/// `None` for two numbers or two flat vectors of equal length; other scalars
/// have no distance.
pub(crate) fn norm_distance_fallback(
  head: &str,
  args: &[Expr],
  p: Option<Expr>,
  squared: bool,
) -> Option<Result<Expr, InterpreterError>> {
  if let Some(refused) = distance_shape_check(head, args) {
    return Some(Ok(refused));
  }
  // An association has a distance to another one only.
  let association = |e: &Expr| matches!(e, Expr::Association(_));
  if association(&args[0]) != association(&args[1]) {
    return Some(Ok(crate::helpers::unevaluated(head, args)));
  }
  match (&args[0], &args[1]) {
    (Expr::List(u), Expr::List(v)) => {
      if u.len() != v.len() {
        return Some(Ok(distance_bldim(head, args)));
      }
      if !u.is_empty()
        && !u.iter().chain(v.iter()).any(|e| matches!(e, Expr::List(_)))
      {
        return None;
      }
    }
    (Expr::List(_), _) | (_, Expr::List(_)) => {}
    (a, b) => {
      let number = crate::functions::predicate_ast::is_numeric_q;
      let infinite = |e: &Expr| {
        matches!(
          crate::syntax::expr_to_string(e).as_str(),
          "Infinity" | "-Infinity"
        )
      };
      if infinite(a) || infinite(b) {
        return Some(crate::evaluator::evaluate_expr_to_expr(&call1(
          "Abs",
          minus2(a.clone(), b.clone()),
        )));
      }
      return (!number(a) || !number(b))
        .then(|| Ok(crate::helpers::unevaluated(head, args)));
    }
  }
  Some(nested_distance(head, args, p, squared))
}

/// A distance between nested lists is the matrix norm of their difference,
/// as in wolframscript: `Norm[u - v]` (the 2-norm, squared for
/// `SquaredEuclideanDistance`) or `Norm[u - v, 1]` for `ManhattanDistance`.
fn nested_distance(
  head: &str,
  args: &[Expr],
  p: Option<Expr>,
  squared: bool,
) -> Result<Expr, InterpreterError> {
  let diff = Expr::FunctionCall {
    name: "Subtract".to_string(),
    args: vec![args[0].clone(), args[1].clone()].into(),
  };
  let mut norm_args = vec![diff];
  norm_args.extend(p);
  let mut result = Expr::FunctionCall {
    name: "Norm".to_string(),
    args: norm_args.into(),
  };
  result = crate::evaluator::evaluate_expr_to_expr(&result)?;
  if matches!(&result, Expr::FunctionCall { name, .. } if name == "Norm") {
    return Ok(crate::helpers::unevaluated(head, args));
  }
  if squared {
    result = crate::evaluator::evaluate_function_call_ast(
      "Power",
      &[result, Expr::Integer(2)],
    )?;
  }
  Ok(result)
}

pub fn euclidean_distance_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 2 {
    return Err(InterpreterError::EvaluationError(
      "EuclideanDistance expects exactly 2 arguments".into(),
    ));
  }

  if let Some(result) =
    norm_distance_fallback("EuclideanDistance", args, None, false)
  {
    return result;
  }
  if let (Expr::List(u), Expr::List(v)) = (&args[0], &args[1]) {
    // Build Sqrt[Sum[Abs[u_i - v_i]^2]]
    let mut sum_args = Vec::new();
    for (ui, vi) in u.iter().zip(v.iter()) {
      let diff = crate::evaluator::evaluate_function_call_ast(
        "Subtract",
        &[ui.clone(), vi.clone()],
      )?;
      let abs_diff =
        crate::evaluator::evaluate_function_call_ast("Abs", &[diff])?;
      let sq = crate::evaluator::evaluate_function_call_ast(
        "Power",
        &[abs_diff, Expr::Integer(2)],
      )?;
      sum_args.push(sq);
    }
    let sum = crate::evaluator::evaluate_function_call_ast("Plus", &sum_args)?;
    crate::evaluator::evaluate_function_call_ast("Sqrt", &[sum])
  } else {
    // Scalar distance: Abs[u - v]
    let diff = crate::evaluator::evaluate_function_call_ast(
      "Subtract",
      &[args[0].clone(), args[1].clone()],
    )?;
    crate::evaluator::evaluate_function_call_ast("Abs", &[diff])
  }
}

/// SquaredEuclideanDistance[u, v] - squared Euclidean distance
pub fn squared_euclidean_distance_ast(
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  if args.len() != 2 {
    return Err(InterpreterError::EvaluationError(
      "SquaredEuclideanDistance expects exactly 2 arguments".into(),
    ));
  }

  if let Some(result) =
    norm_distance_fallback("SquaredEuclideanDistance", args, None, true)
  {
    return result;
  }
  if let (Expr::List(u), Expr::List(v)) = (&args[0], &args[1]) {
    let mut sum_args = Vec::new();
    for (ui, vi) in u.iter().zip(v.iter()) {
      let diff = crate::evaluator::evaluate_function_call_ast(
        "Subtract",
        &[ui.clone(), vi.clone()],
      )?;
      let abs_diff =
        crate::evaluator::evaluate_function_call_ast("Abs", &[diff])?;
      let sq = crate::evaluator::evaluate_function_call_ast(
        "Power",
        &[abs_diff, Expr::Integer(2)],
      )?;
      sum_args.push(sq);
    }
    crate::evaluator::evaluate_function_call_ast("Plus", &sum_args)
  } else {
    let diff = crate::evaluator::evaluate_function_call_ast(
      "Subtract",
      &[args[0].clone(), args[1].clone()],
    )?;
    let abs_diff =
      crate::evaluator::evaluate_function_call_ast("Abs", &[diff])?;
    crate::evaluator::evaluate_function_call_ast(
      "Power",
      &[abs_diff, Expr::Integer(2)],
    )
  }
}

/// Core DFT computation shared by Fourier and InverseFourier.
/// `sign` is +1 for Fourier, -1 for InverseFourier (before applying `b`).
/// FourierParameters {a, b}: F_s = n^((a-1)/2) * sum_{r=0}^{n-1} u_r * exp(2*pi*i*b*(r*s)/n)
pub(crate) fn dft_core(
  data: &[(f64, f64)],
  param_a: f64,
  param_b: f64,
  inverse: bool,
) -> Vec<(f64, f64)> {
  let n = data.len();
  if n == 0 {
    return vec![];
  }
  let nf = n as f64;
  // For Fourier: scaling = n^((a-1)/2), exponent sign from b
  // For InverseFourier: scaling = n^((-1-a)/2), exponent sign from -b
  let (scaling, exp_sign) = if inverse {
    (nf.powf((-1.0 - param_a) / 2.0), -param_b)
  } else {
    (nf.powf((param_a - 1.0) / 2.0), param_b)
  };

  // For power-of-2 sizes, use Cooley-Tukey FFT (O(n log n)) instead of
  // the O(n^2) DFT.
  if n >= 2 && n.is_power_of_two() {
    let mut x: Vec<(f64, f64)> = data.to_vec();
    fft_pow2_in_place(&mut x, exp_sign);
    for (re, im) in &mut x {
      *re *= scaling;
      *im *= scaling;
    }
    return x;
  }

  let two_pi_over_n = 2.0 * std::f64::consts::PI / nf;
  let mut result = Vec::with_capacity(n);

  // With an integer `b` the twiddle factors are the n-th roots of unity:
  // reduce `b r s` modulo n and take each root from the first quadrant's
  // angles, so equal roots get bit-identical values and the large angles
  // of long lists lose no precision.
  let roots: Option<Vec<(f64, f64)>> =
    (exp_sign.fract() == 0.0 && exp_sign.abs() < 1e15).then(|| {
      (0..n)
        .map(|k| {
          // cos and sin of 2 pi k / n through the angle nearest to 0.
          let (m, neg_sin) = if 2 * k > n { (n - k, true) } else { (k, false) };
          let (mut sin_a, mut cos_a) = if 4 * m > n {
            // pi - x keeps sin and negates cos.
            let (s, c) = (two_pi_over_n * (n - 2 * m) as f64 / 2.0).sin_cos();
            (s, -c)
          } else {
            (two_pi_over_n * m as f64).sin_cos()
          };
          if 4 * m == n {
            (sin_a, cos_a) = (1.0, 0.0);
          }
          (if neg_sin { -sin_a } else { sin_a }, cos_a)
        })
        .collect()
    });
  let b_mod = (exp_sign as i128).rem_euclid(n as i128) as usize;

  for s in 0..n {
    let mut sum_re = 0.0;
    let mut sum_im = 0.0;
    for r in 0..n {
      let (sin_a, cos_a) = match &roots {
        Some(roots) => roots[(b_mod * ((r * s) % n)) % n],
        None => (two_pi_over_n * exp_sign * (r as f64) * (s as f64)).sin_cos(),
      };
      let (ur, ui) = data[r];
      // (ur + ui*i) * (cos_a + sin_a*i) = (ur*cos_a - ui*sin_a) + (ur*sin_a + ui*cos_a)*i
      sum_re += ur * cos_a - ui * sin_a;
      sum_im += ur * sin_a + ui * cos_a;
    }
    result.push((scaling * sum_re, scaling * sum_im));
  }
  result
}

/// In-place Cooley-Tukey radix-2 FFT. `data.len()` must be a power of 2.
/// `exp_sign` is +1 or -1, selecting forward vs inverse twiddle direction.
/// Scaling is left to the caller.
pub(crate) fn fft_pow2_in_place(data: &mut [(f64, f64)], exp_sign: f64) {
  let n = data.len();
  // Bit-reverse permutation.
  let mut j = 0usize;
  for i in 1..n {
    let mut bit = n >> 1;
    while j & bit != 0 {
      j ^= bit;
      bit >>= 1;
    }
    j ^= bit;
    if i < j {
      data.swap(i, j);
    }
  }
  // Iterative butterflies.
  let mut size = 2;
  while size <= n {
    let half = size / 2;
    let theta = exp_sign * 2.0 * std::f64::consts::PI / size as f64;
    let (sin_t, cos_t) = theta.sin_cos();
    let mut i = 0;
    while i < n {
      // Twiddle for this butterfly group.
      let mut w_re = 1.0_f64;
      let mut w_im = 0.0_f64;
      for k in 0..half {
        let a = data[i + k];
        let b = data[i + k + half];
        let t_re = w_re * b.0 - w_im * b.1;
        let t_im = w_re * b.1 + w_im * b.0;
        data[i + k] = (a.0 + t_re, a.1 + t_im);
        data[i + k + half] = (a.0 - t_re, a.1 - t_im);
        // Advance twiddle.
        let _ = k;
        let new_w_re = w_re * cos_t - w_im * sin_t;
        let new_w_im = w_re * sin_t + w_im * cos_t;
        w_re = new_w_re;
        w_im = new_w_im;
      }
      i += size;
    }
    size <<= 1;
  }
}

/// Round a floating-point number to clean up near-integer/near-half values.
/// This accounts for floating-point errors in DFT trig computations.
fn fourier_round(x: f64) -> f64 {
  if x.abs() < 1e-14 {
    return 0.0;
  }
  // Check if x is very close to an integer or half-integer
  let rounded = x.round();
  if (x - rounded).abs() < 1e-14 {
    return rounded;
  }
  // Check half-integer
  let doubled = (x * 2.0).round();
  if (x * 2.0 - doubled).abs() < 1e-13 {
    return doubled / 2.0;
  }
  x
}

/// Build an Expr for a Fourier/InverseFourier result element.
/// If `force_complex` is true, always output as Complex (even if im == 0).
pub fn fourier_result_to_expr(re: f64, im: f64, force_complex: bool) -> Expr {
  let re = fourier_round(re);
  let im = fourier_round(im);

  if re != 0.0 && im != 0.0 {
    // The evaluated form of `Complex[re, im]`, built directly: a large
    // transform has one per element.
    Expr::FunctionCall {
      name: "Plus".to_string(),
      args: vec![
        Expr::Real(re),
        Expr::FunctionCall {
          name: "Times".to_string(),
          args: vec![Expr::Real(im), Expr::Identifier("I".to_string())].into(),
        },
      ]
      .into(),
    }
  } else if force_complex || im != 0.0 {
    // Build via Complex[re, im] which the evaluator will format as a + b*I
    crate::evaluator::evaluate_function_call_ast(
      "Complex",
      &[Expr::Real(re), Expr::Real(im)],
    )
    .unwrap_or_else(|_| build_complex_float_expr(re, im))
  } else {
    Expr::Real(re)
  }
}

/// Parse FourierParameters option from args, returning (a, b).
/// Default is {0, 1}.
fn parse_fourier_parameters(
  args: &[Expr],
) -> Result<(f64, f64), InterpreterError> {
  for arg in args {
    if let Expr::Rule {
      pattern,
      replacement,
    } = arg
      && matches!(pattern.as_ref(), Expr::Identifier(name) if name == "FourierParameters")
    {
      if let Expr::List(params) = replacement.as_ref()
        && params.len() == 2
      {
        let a = try_eval_to_f64(&params[0]).ok_or_else(|| {
          InterpreterError::EvaluationError(
            "FourierParameters: first parameter must be numeric".into(),
          )
        })?;
        let b = try_eval_to_f64(&params[1]).ok_or_else(|| {
          InterpreterError::EvaluationError(
            "FourierParameters: second parameter must be numeric".into(),
          )
        })?;
        return Ok((a, b));
      }
      return Err(InterpreterError::EvaluationError(
        "FourierParameters must be a list of two numbers".into(),
      ));
    }
  }
  Ok((0.0, 1.0)) // default
}

/// Shared implementation for Fourier and InverseFourier
fn fourier_impl(
  func_name: &str,
  args: &[Expr],
  inverse: bool,
) -> Result<Expr, InterpreterError> {
  if args.is_empty() || args.len() > 2 {
    return Err(InterpreterError::EvaluationError(format!(
      "{func_name} expects 1 or 2 arguments"
    )));
  }

  // A SparseArray stands for the dense array it represents.
  if let Some(dense) =
    crate::functions::list_helpers_ast::densify_sparse_array(&args[0])
  {
    let mut dense_args = args.to_vec();
    dense_args[0] = dense;
    return fourier_impl(func_name, &dense_args, inverse);
  }

  // Fourier[list, positions] picks elements of the transform.
  if let [data, positions, options @ ..] = args
    && matches!(
      positions,
      Expr::Integer(_) | Expr::BigInteger(_) | Expr::List(_)
    )
  {
    let mut whole_args = vec![data.clone()];
    whole_args.extend_from_slice(options);
    let whole = fourier_impl(func_name, &whole_args, inverse)?;
    if !matches!(whole, Expr::List(_)) {
      return Ok(unevaluated(func_name, args));
    }
    let paths: Vec<Vec<Expr>> = match positions {
      Expr::List(ps) if ps.iter().all(|p| matches!(p, Expr::List(_))) => ps
        .iter()
        .map(|p| match p {
          Expr::List(path) => path.to_vec(),
          other => vec![other.clone()],
        })
        .collect(),
      Expr::List(path) => vec![path.to_vec()],
      other => vec![vec![other.clone()]],
    };
    // A list of positions of a vector goes a level too deep.
    if matches!(positions, Expr::List(ps)
        if matches!(ps.first(), Some(Expr::List(_))))
      && matches!(&whole, Expr::List(items)
        if !matches!(items.first(), Some(Expr::List(_))))
    {
      crate::emit_message(&crate::syntax::format_message_with_expr(
        &format!("{func_name}::partd1: Depth of object "),
        data,
        " is not sufficient for the given part specification.",
      ));
      return Ok(unevaluated(func_name, args));
    }
    let mut values = Vec::with_capacity(paths.len());
    for path in &paths {
      let mut current = whole.clone();
      for step in path {
        let next = match (&current, expr_to_i128(step)) {
          (Expr::List(items), Some(n)) if n != 0 => {
            let i = if n > 0 {
              n - 1
            } else {
              items.len() as i128 + n
            };
            usize::try_from(i).ok().and_then(|i| items.get(i)).cloned()
          }
          _ => None,
        };
        let Some(next) = next else {
          crate::emit_message(&crate::syntax::format_message_pieces(&[
            crate::syntax::MessagePiece::Text(format!(
              "{func_name}::psl1: Position specification "
            )),
            crate::syntax::MessagePiece::Expr(positions),
            crate::syntax::MessagePiece::Text(" in ".to_string()),
            crate::syntax::MessagePiece::Expr(&unevaluated(func_name, args)),
            crate::syntax::MessagePiece::Text(
              " is not applicable.".to_string(),
            ),
          ]));
          return Ok(unevaluated(func_name, args));
        };
        current = next;
      }
      values.push(match try_extract_complex_float(&current) {
        Some((re, im)) if fourier_round(im) == 0.0 => Expr::Real(re),
        _ => current,
      });
    }
    return Ok(Expr::List(values.into()));
  }

  let items = match &args[0] {
    Expr::List(items) if !items.is_empty() => items,
    _ => {
      crate::emit_message(&crate::syntax::format_message_with_expr(
        &format!("{func_name}::fftl: Argument "),
        &args[0],
        " is not a nonempty list or rectangular array of numeric quantities.",
      ));
      return Ok(unevaluated(func_name, args));
    }
  };

  // A FourierParameters setting that is no pair of numbers.
  if parse_fourier_parameters(&args[1..]).is_err()
    && let Some(rule) = args[1..].iter().find(|a| {
      matches!(a, Expr::Rule { pattern, .. }
        if matches!(pattern.as_ref(), Expr::Identifier(n) if n == "FourierParameters"))
    })
  {
    crate::emit_message(&crate::syntax::format_message_pieces(&[
crate::syntax::MessagePiece::Text(format!("{func_name}::fpopt: The value of the option ")),
crate::syntax::MessagePiece::Expr(rule),
crate::syntax::MessagePiece::Text(" should be a length-2 list.".to_string()),
]));
    return Ok(unevaluated(func_name, args));
  }

  // Arbitrary-precision numbers are transformed at their precision.
  if let Ok((param_a, param_b)) = parse_fourier_parameters(&args[1..])
    && let Some(result) = super::fourier_bigfloat::fourier_bigfloat(
      &args[0], param_a, param_b, inverse,
    )
  {
    return Ok(result);
  }

  // Rectangular arrays of rank >= 2 are transformed along every axis.
  if matches!(items[0], Expr::List(_)) {
    return fourier_array_impl(func_name, args, inverse);
  }

  // Extract numeric values as complex pairs
  let mut data: Vec<(f64, f64)> = Vec::with_capacity(items.len());
  for item in items {
    if let Some((re, im)) = try_extract_complex_float(item) {
      data.push((re, im));
    } else {
      crate::emit_message(&crate::syntax::format_message_with_expr(
        &format!("{func_name}::fftl: Argument "),
        &args[0],
        " is not a nonempty list or rectangular array of numeric quantities.",
      ));
      return Ok(unevaluated(func_name, args));
    }
  }

  let (param_a, param_b) = parse_fourier_parameters(&args[1..])?;
  let result = dft_core(&data, param_a, param_b, inverse);

  // Determine if any element has nonzero imaginary part
  let any_complex = result.iter().any(|(_, im)| {
    let im_r = fourier_round(*im);
    im_r != 0.0
  });

  let exprs: Vec<Expr> = result
    .iter()
    .map(|&(re, im)| fourier_result_to_expr(re, im, any_complex))
    .collect();

  Ok(Expr::List(exprs.into()))
}

/// Multi-dimensional Fourier/InverseFourier of a rectangular array: the
/// separable transform applies the 1D transform along each axis in turn.
fn fourier_array_impl(
  func_name: &str,
  args: &[Expr],
  inverse: bool,
) -> Result<Expr, InterpreterError> {
  let bad = || {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      &format!("{func_name}::fftl: Argument "),
      &args[0],
      " is not a nonempty list or rectangular array of numeric quantities.",
    ));
    Ok(unevaluated(func_name, args))
  };

  // Determine the shape by descending along first elements.
  let mut shape: Vec<usize> = Vec::new();
  let mut cur = &args[0];
  while let Expr::List(l) = cur {
    if l.is_empty() {
      return bad();
    }
    shape.push(l.len());
    cur = &l[0];
  }

  // Flatten in row-major order, validating rectangularity.
  fn flatten(e: &Expr, shape: &[usize], out: &mut Vec<(f64, f64)>) -> bool {
    match shape {
      [] => match try_extract_complex_float(e) {
        Some(c) => {
          out.push(c);
          true
        }
        None => false,
      },
      [n, rest @ ..] => match e {
        Expr::List(l) if l.len() == *n => {
          l.iter().all(|x| flatten(x, rest, out))
        }
        _ => false,
      },
    }
  }
  let mut data: Vec<(f64, f64)> = Vec::with_capacity(shape.iter().product());
  if !flatten(&args[0], &shape, &mut data) {
    return bad();
  }

  let (param_a, param_b) = parse_fourier_parameters(&args[1..])?;

  // Transform along each axis.
  let total = data.len();
  let mut stride = total;
  for &n in &shape {
    stride /= n;
    let block = stride * n;
    let mut line = vec![(0.0, 0.0); n];
    for base in (0..total).step_by(block) {
      for off in 0..stride {
        for (k, slot) in line.iter_mut().enumerate() {
          *slot = data[base + off + k * stride];
        }
        let t = dft_core(&line, param_a, param_b, inverse);
        for (k, v) in t.into_iter().enumerate() {
          data[base + off + k * stride] = v;
        }
      }
    }
  }

  // Imaginary parts that are pure round-off relative to the magnitude of the
  // whole array (e.g. `InverseFourier` of a thresholded, Hermitian-symmetric
  // spectrum of a large-valued image) are dropped, so the real round trip
  // stays real instead of turning every entry into `a + 10^-12 I`.
  let scale = data
    .iter()
    .fold(0.0_f64, |m, (re, im)| m.max(re.abs()).max(im.abs()));
  if scale > 0.0 && data.iter().all(|(_, im)| im.abs() <= scale * 1e-13) {
    for (_, im) in &mut data {
      *im = 0.0;
    }
  }

  let any_complex = data.iter().any(|(_, im)| fourier_round(*im) != 0.0);

  fn build(data: &[(f64, f64)], shape: &[usize], any_complex: bool) -> Expr {
    match shape {
      [] => fourier_result_to_expr(data[0].0, data[0].1, any_complex),
      [n, rest @ ..] => {
        let sub: usize = rest.iter().product();
        Expr::List(
          (0..*n)
            .map(|i| build(&data[i * sub..(i + 1) * sub], rest, any_complex))
            .collect(),
        )
      }
    }
  }
  Ok(build(&data, &shape, any_complex))
}

/// Fourier[list] or Fourier[list, opts] - Discrete Fourier transform
pub fn fourier_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  fourier_impl("Fourier", args, false)
}

/// InverseFourier[list] or InverseFourier[list, opts] - Inverse discrete Fourier transform
pub fn inverse_fourier_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  fourier_impl("InverseFourier", args, true)
}

/// Core discrete cosine transform of a real list `u`.
/// `m` selects the DCT method: 1, 2 (default), 3, or 4.
/// Mirrors the normalization used by Wolfram's `FourierDCT`.
pub(crate) fn dct_core(u: &[f64], m: i64) -> Vec<f64> {
  let n = u.len();
  let nf = n as f64;
  let pi = std::f64::consts::PI;
  let mut out = Vec::with_capacity(n);
  for s in 0..n {
    let sf = s as f64;
    let mut acc = 0.0;
    match m {
      1 => {
        if n == 1 {
          acc = u[0];
        } else {
          for (r, &ur) in u.iter().enumerate() {
            let w = if r == 0 || r == n - 1 { 0.5 } else { 1.0 };
            acc += w * ur * (pi * (r as f64) * sf / (nf - 1.0)).cos();
          }
          acc *= (2.0 / (nf - 1.0)).sqrt();
        }
      }
      3 => {
        for (r, &ur) in u.iter().enumerate() {
          let w = if r == 0 { 0.5 } else { 1.0 };
          acc +=
            w * ur * (pi * (2.0 * sf + 1.0) * (r as f64) / (2.0 * nf)).cos();
        }
        acc *= 2.0 / nf.sqrt();
      }
      4 => {
        for (r, &ur) in u.iter().enumerate() {
          acc += ur
            * (pi * (2.0 * (r as f64) + 1.0) * (2.0 * sf + 1.0) / (4.0 * nf))
              .cos();
        }
        acc *= (2.0 / nf).sqrt();
      }
      // default: type 2
      _ => {
        for (r, &ur) in u.iter().enumerate() {
          acc += ur * (pi * (2.0 * (r as f64) + 1.0) * sf / (2.0 * nf)).cos();
        }
        acc /= nf.sqrt();
      }
    }
    out.push(acc);
  }
  out
}

/// FourierDCT[list] or FourierDCT[list, m] — discrete cosine transform.
/// `m` (1..4) selects the DCT method; default is 2.
pub fn fourier_dct_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.is_empty() || args.len() > 2 {
    return Err(InterpreterError::EvaluationError(
      "FourierDCT expects 1 or 2 arguments".into(),
    ));
  }

  fourier_trig_transform("FourierDCT", args, dct_core)
}

/// FourierDCT / FourierDST of a rectangular array of numbers with an
/// optional type (1..4 or "I".."IV"), applying the one-dimensional `core`
/// along every axis; complex data transforms its real and imaginary parts.
fn fourier_trig_transform(
  name: &str,
  args: &[Expr],
  core: fn(&[f64], i64) -> Vec<f64>,
) -> Result<Expr, InterpreterError> {
  let unevaluated = || {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      &format!("{name}::fftl: Argument "),
      &args[0],
      " is not a nonempty list or rectangular array of numeric quantities.",
    ));
    Ok(unevaluated(name, args))
  };

  // The data: a rectangular array of numbers (complex ones transform their
  // real and imaginary parts separately, the transform being linear).
  let mut dims: Vec<usize> = Vec::new();
  let mut data: Vec<(f64, f64)> = Vec::new();
  fn flatten(
    e: &Expr,
    depth: usize,
    dims: &mut Vec<usize>,
    data: &mut Vec<(f64, f64)>,
  ) -> bool {
    match e {
      Expr::List(items) => {
        if items.is_empty() {
          return false;
        }
        if dims.len() == depth {
          dims.push(items.len());
        } else if dims[depth] != items.len() {
          return false;
        }
        items.iter().all(|it| flatten(it, depth + 1, dims, data))
      }
      other => {
        if depth != dims.len() {
          return false;
        }
        match try_extract_complex_float(other) {
          Some(z) => {
            data.push(z);
            true
          }
          None => false,
        }
      }
    }
  }
  if !matches!(&args[0], Expr::List(_))
    || !flatten(&args[0], 0, &mut dims, &mut data)
    || data.len() != dims.iter().product::<usize>()
  {
    return unevaluated();
  }

  // Optional type (1..4, or "I".."IV"); default 2.
  let m = if args.len() == 2 {
    match &args[1] {
      Expr::String(t) => match t.as_str() {
        "I" => 1,
        "II" => 2,
        "III" => 3,
        "IV" => 4,
        _ => return unevaluated(),
      },
      other => match try_eval_to_f64(other) {
        Some(v)
          if (v - v.round()).abs() < 1e-12 && (1.0..=4.0).contains(&v) =>
        {
          v.round() as i64
        }
        _ => return unevaluated(),
      },
    }
  } else {
    2
  };

  // The transform is separable: apply it along every axis in turn.
  let total = data.len();
  let mut stride = total;
  for &len in &dims {
    stride /= len;
    let block = len * stride;
    for start in (0..total).step_by(block) {
      for offset in 0..stride {
        let idx: Vec<usize> =
          (0..len).map(|i| start + offset + i * stride).collect();
        let re: Vec<f64> = idx.iter().map(|&i| data[i].0).collect();
        let im: Vec<f64> = idx.iter().map(|&i| data[i].1).collect();
        let re = core(&re, m);
        let im = if im.iter().any(|v| *v != 0.0) {
          core(&im, m)
        } else {
          vec![0.0; len]
        };
        for (k, &i) in idx.iter().enumerate() {
          data[i] = (re[k], im[k]);
        }
      }
    }
  }

  let complex = data.iter().any(|(_, im)| *im != 0.0);
  let leaf = |&(re, im): &(f64, f64)| -> Expr {
    if complex {
      crate::helpers::call("Complex", vec![Expr::Real(re), Expr::Real(im)])
    } else {
      Expr::Real(re)
    }
  };
  fn nest(leaves: &mut dyn Iterator<Item = Expr>, dims: &[usize]) -> Expr {
    match dims {
      [] => leaves.next().unwrap_or(Expr::Integer(0)),
      [d, rest @ ..] => {
        Expr::List((0..*d).map(|_| nest(leaves, rest)).collect())
      }
    }
  }
  let mut leaves = data.iter().map(leaf);
  let result = nest(&mut leaves, &dims);
  if complex {
    crate::evaluator::evaluate_expr_to_expr(&result)
  } else {
    Ok(result)
  }
}

/// DiscreteHilbertTransform[list] — the periodic discrete Hilbert transform
/// of a list of real numbers. Computed via the DFT: multiply the spectrum by
/// -i on the positive-frequency half and +i on the negative-frequency half
/// (zeroing the DC and, for even length, the Nyquist bin), then invert.
/// Matches Wolfram's Chop behavior: entries that vanish become the exact
/// integer 0 while the rest stay machine-precision reals.
pub fn discrete_hilbert_transform_ast(
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  let unevaluated = || Ok(unevaluated("DiscreteHilbertTransform", args));
  // Emit the ::data message and leave the expression unevaluated, matching
  // wolframscript's handling of empty or non-real arguments.
  let data_err = || {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      "DiscreteHilbertTransform::data: ",
      &args[0],
      " is empty or not a real valued numerical array.",
    ));
    unevaluated()
  };

  if args.len() != 1 {
    return unevaluated();
  }

  let items = match &args[0] {
    Expr::List(items) if !items.is_empty() => items,
    _ => return data_err(),
  };

  // Real numeric entries only.
  let mut data: Vec<(f64, f64)> = Vec::with_capacity(items.len());
  for item in items {
    match try_extract_complex_float(item) {
      Some((re, 0.0)) => data.push((re, 0.0)),
      _ => return data_err(),
    }
  }

  let n = data.len();

  // Forward DFT with no scaling: X[k] = sum_r u_r exp(-2 pi i r k / n).
  let x = dft_core(&data, 1.0, -1.0, false);

  // Apply the Hilbert multiplier in the frequency domain.
  let mut y = vec![(0.0f64, 0.0f64); n];
  for k in 1..n {
    let (re, im) = x[k];
    if 2 * k < n {
      // -i * (re + i im) = im - i re
      y[k] = (im, -re);
    } else if 2 * k == n {
      // Nyquist bin (even length): zeroed.
      y[k] = (0.0, 0.0);
    } else {
      // +i * (re + i im) = -im + i re
      y[k] = (-im, re);
    }
  }

  // Inverse DFT (scaling 1/n) recovers the real-valued transform.
  let out = dft_core(&y, 1.0, -1.0, true);

  let exprs: Vec<Expr> = out
    .iter()
    .map(|&(re, _im)| {
      if re.abs() < 1e-10 {
        Expr::Integer(0)
      } else {
        Expr::Real(fourier_round(re))
      }
    })
    .collect();
  Ok(Expr::List(exprs.into()))
}

fn dst_core(u: &[f64], m: i64) -> Vec<f64> {
  let n = u.len();
  let nf = n as f64;
  let pi = std::f64::consts::PI;
  let mut out = Vec::with_capacity(n);
  for s in 0..n {
    let sf = s as f64;
    let mut acc = 0.0;
    match m {
      1 => {
        for (r, &ur) in u.iter().enumerate() {
          acc += ur * (pi * ((r + 1) as f64) * (sf + 1.0) / (nf + 1.0)).sin();
        }
        acc *= (2.0 / (nf + 1.0)).sqrt();
      }
      3 => {
        // Transpose of type 2; the Nyquist term (r = n-1) is halved
        for (r, &ur) in u.iter().enumerate() {
          let w = if r == n - 1 { 0.5 } else { 1.0 };
          acc += w
            * ur
            * (pi * (2.0 * sf + 1.0) * ((r + 1) as f64) / (2.0 * nf)).sin();
        }
        acc *= 2.0 / nf.sqrt();
      }
      4 => {
        for (r, &ur) in u.iter().enumerate() {
          acc += ur
            * (pi * (2.0 * (r as f64) + 1.0) * (2.0 * sf + 1.0) / (4.0 * nf))
              .sin();
        }
        acc *= (2.0 / nf).sqrt();
      }
      // default: type 2
      _ => {
        for (r, &ur) in u.iter().enumerate() {
          acc += ur
            * (pi * (2.0 * (r as f64) + 1.0) * (sf + 1.0) / (2.0 * nf)).sin();
        }
        acc /= nf.sqrt();
      }
    }
    out.push(acc);
  }
  out
}

/// FourierDST[list] or FourierDST[list, m] — discrete sine transform.
/// `m` (1..4) selects the DST method; default is 2, mirroring
/// FourierDCT's conventions (including the numericization of exact
/// input and the ::fftl message for non-numeric arguments).
pub fn fourier_dst_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.is_empty() || args.len() > 2 {
    return Err(InterpreterError::EvaluationError(
      "FourierDST expects 1 or 2 arguments".into(),
    ));
  }

  fourier_trig_transform("FourierDST", args, dst_core)
}

/// Wynn epsilon algorithm for series acceleration.
/// Takes a sequence of partial sums and returns an accelerated estimate.
/// Polynomial extrapolation using Neville's algorithm.
/// Given points (x_i, y_i) representing (1/n, S_n), extrapolate to x=0.
fn neville_extrapolation(xs: &[f64], ys: &[f64]) -> f64 {
  let n = xs.len();
  if n == 0 {
    return 0.0;
  }
  if n == 1 {
    return ys[0];
  }

  let mut c = ys.to_vec();
  for j in 1..n {
    for i in (j..n).rev() {
      // Neville's algorithm for interpolation at x=0:
      // c[i] = (x_i * c[i-1] - x_{i-j} * c[i]) / (x_i - x_{i-j})
      // Since we evaluate at x=0, this simplifies to:
      let denom = xs[i] - xs[i - j];
      if denom.abs() < 1e-300 {
        continue;
      }
      c[i] = (xs[i] * c[i - 1] - xs[i - j] * c[i]) / denom;
    }
  }
  c[n - 1]
}

fn is_infinite_upper(e: &Expr) -> bool {
  matches!(e, Expr::Identifier(s) if s == "Infinity")
}

/// `f` at `var = at`, as a machine complex number.
fn complex_value_at(f: &Expr, var: &str, at: &Expr) -> Option<(f64, f64)> {
  let sub = substitute_variable(f, var, at);
  let v = crate::evaluator::evaluate_expr_to_expr(&Expr::FunctionCall {
    name: "N".to_string(),
    args: vec![sub].into(),
  })
  .ok()?;
  let (re, im) = crate::functions::list_helpers_ast::expr_to_complex_parts(&v)?;
  (re.is_finite() && im.is_finite()).then_some((re, im))
}

/// Whether `f` is built from arithmetic and elementary functions of `var`
/// and of symbols with numeric values only. Evaluating such a summand with
/// `var` symbolic yields the same function of `var` as evaluating each term,
/// whereas a predicate (`EvenQ[k]`, `k > 10` inside an opaque definition)
/// may resolve against the symbolic index and pick the wrong branch.
fn is_arithmetic_summand(f: &Expr, var: &str) -> bool {
  match f {
    Expr::Integer(_) | Expr::Real(_) | Expr::BigFloat(..) => true,
    Expr::Constant(_) => true,
    Expr::Identifier(n) if n == var || n == "I" => true,
    Expr::Identifier(_) => crate::evaluator::evaluate_expr_to_expr(f)
      .is_ok_and(|v| {
        try_eval_to_f64(&v).is_some()
          || crate::functions::list_helpers_ast::expr_to_complex_parts(&v)
            .is_some()
      }),
    Expr::UnaryOp { operand, .. } => is_arithmetic_summand(operand, var),
    Expr::BinaryOp { op, left, right } => {
      use crate::syntax::BinaryOperator as B;
      matches!(op, B::Plus | B::Minus | B::Times | B::Divide | B::Power)
        && is_arithmetic_summand(left, var)
        && is_arithmetic_summand(right, var)
    }
    Expr::FunctionCall { name, args } => {
      matches!(
        name.as_str(),
        "Plus"
          | "Times"
          | "Power"
          | "Subtract"
          | "Divide"
          | "Minus"
          | "Rational"
          | "Complex"
          | "N"
          | "Exp"
          | "Log"
          | "Sqrt"
          | "Sin"
          | "Cos"
          | "Tan"
          | "Sinh"
          | "Cosh"
          | "Tanh"
          | "Conjugate"
          | "Abs"
      ) && args.iter().all(|a| is_arithmetic_summand(a, var))
    }
    _ => false,
  }
}

/// The finite sum of the complex summand `f` over `var = min..=max`, with `f`
/// compiled once to machine complex arithmetic instead of evaluated
/// symbolically per term — the difference between interactive and sluggish
/// for an `NSum` sampled thousands of times inside a plot. The summand is
/// evaluated once with `var` symbolic (so the values of its other symbols
/// are folded in), and the compiled form is checked against the term-wise
/// evaluation at `probe` (an index already evaluated by the caller, with its
/// value) and at the last index; `None` when it cannot be compiled or
/// disagrees, leaving the caller to sum term by term.
fn compiled_complex_sum(
  f: &Expr,
  var: &str,
  min: i64,
  max: i64,
  probe: (i64, (f64, f64)),
) -> Option<(f64, f64)> {
  // Short ranges are cheaper to sum directly than to compile and verify.
  const MIN_TERMS: i64 = 8;
  if max.checked_sub(min)? < MIN_TERMS || !is_arithmetic_summand(f, var) {
    return None;
  }
  let symbolic = crate::functions::plot::eval_body_var_symbolic(f, var);
  let node =
    crate::functions::polynomial_ast::complex_numeric::compile_complex(
      &symbolic,
      &[var.to_string()],
    )?;
  let last = (max, complex_value_at(f, var, &Expr::Integer(max as i128))?);
  for (k, (re, im)) in [probe, last] {
    let c = node.eval(&[k as f64]);
    let tol = 1e-10 * re.hypot(im).max(1.0);
    if !((c.re - re).abs() <= tol && (c.im - im).abs() <= tol) {
      return None;
    }
  }
  let mut sum = (0.0, 0.0);
  for k in min..=max {
    let c = node.eval(&[k as f64]);
    if !(c.re.is_finite() && c.im.is_finite()) {
      return None;
    }
    sum.0 += c.re;
    sum.1 += c.im;
  }
  Some(sum)
}

/// `Sum[f, {var, min, Infinity}]` for a smooth, decaying, possibly complex
/// summand by Euler–Maclaurin: the first terms summed directly, the tail as
/// `∫_N^∞ f + f(N)/2 - Σ B_2k/(2k)! f^(2k-1)(N)`. Unlike extrapolation in
/// `1/n`, this copes with tails such as `Log[x] x^(-2 - 2 I)` whose terms
/// oscillate in `Log[x]`.
fn nsum_euler_maclaurin(f: &Expr, var: &str, min: i64) -> Option<(f64, f64)> {
  const DIRECT: i64 = 40;
  let n = min + DIRECT;
  let mut sum = (0.0, 0.0);
  for k in min..n {
    let (re, im) = complex_value_at(f, var, &Expr::Integer(k as i128))?;
    sum.0 += re;
    sum.1 += im;
  }
  // ∫_N^∞ f(x) dx with x = N e^u: the integrand f(N e^u) N e^u decays
  // exponentially in u and oscillates at most at a fixed rate, so
  // unit-width Gauss–Legendre panels integrate it to machine precision.
  const NODES: [(f64, f64); 5] = [
    (0.0, 0.568_888_888_888_888_9),
    (0.538_469_310_105_683, 0.478_628_670_499_366_5),
    (-0.538_469_310_105_683, 0.478_628_670_499_366_5),
    (0.906_179_845_938_664, 0.236_926_885_056_189_1),
    (-0.906_179_845_938_664, 0.236_926_885_056_189_1),
  ];
  let nf = n as f64;
  let mut integral = (0.0, 0.0);
  let mut quiet_panels = 0;
  for panel in 0..4000 {
    let mid = f64::from(panel) + 0.5;
    let mut piece = (0.0, 0.0);
    for (t, w) in NODES {
      let x = nf * (mid + t / 2.0).exp();
      let (re, im) = complex_value_at(f, var, &Expr::Real(x))?;
      piece.0 += w / 2.0 * re * x;
      piece.1 += w / 2.0 * im * x;
    }
    integral.0 += piece.0;
    integral.1 += piece.1;
    let size = integral.0.hypot(integral.1);
    if piece.0.hypot(piece.1) <= 1e-17 * size.max(1e-300) {
      quiet_panels += 1;
      if quiet_panels >= 3 {
        break;
      }
    } else {
      quiet_panels = 0;
    }
    if panel == 3999 {
      return None;
    }
  }
  let (ire, iim) = integral;
  let (cre, cim) = euler_maclaurin_end_corrections(f, var, n)?;
  sum.0 += ire + cre;
  sum.1 += iim + cim;
  Some(sum)
}

/// The end terms of the Euler–Maclaurin formula at `N` for `Σ_{k≥N} f(k)`
/// beyond `∫_N^∞ f`: `f(N)/2 - Σ B_2j/(2j)! f^(2j-1)(N)` for j = 1, 2, 3, as
/// a complex number.
fn euler_maclaurin_end_corrections(
  f: &Expr,
  var: &str,
  n: i64,
) -> Option<(f64, f64)> {
  let at_n = Expr::Integer(n as i128);
  let (fre, fim) = complex_value_at(f, var, &at_n)?;
  let mut sum = (fre / 2.0, fim / 2.0);
  // B_2/2!, B_4/4!, B_6/6!: the corrections subtract these times the odd
  // derivatives at N.
  const COEFFS: [f64; 3] = [1.0 / 12.0, -1.0 / 720.0, 1.0 / 30240.0];
  let mut derivative = f.clone();
  for (k, c) in COEFFS.iter().enumerate() {
    let times = if k == 0 { 1 } else { 2 };
    for _ in 0..times {
      derivative =
        crate::evaluator::evaluate_expr_to_expr(&Expr::FunctionCall {
          name: "D".to_string(),
          args: vec![derivative, Expr::Identifier(var.to_string())].into(),
        })
        .ok()?;
    }
    let (dre, dim) = complex_value_at(&derivative, var, &at_n)?;
    sum.0 -= c * dre;
    sum.1 -= c * dim;
  }
  Some(sum)
}

/// `Σ_{k≥min} f(k)` for real terms whose tail decays like a power of `k`
/// between 1 and 2 (`1/k^1.1`, `1/(k Log[k]^2)`), where extrapolating the
/// partial sums in `1/k` fails: the first terms are added directly and the
/// rest by the Euler–Maclaurin formula, its integral taken in `Log[k]`.
/// `None` for any other summand.
fn nsum_slowly_decaying(f: &Expr, var: &str, min: i64) -> Option<f64> {
  let real_at = |x: f64| -> Option<f64> {
    let (re, im) = complex_value_at(f, var, &Expr::Real(x))?;
    (im == 0.0).then_some(re)
  };
  if !crate::functions::calculus_ast::tail_decays_slowly(&real_at, 1.0) {
    return None;
  }
  const DIRECT: i64 = 40;
  let n = min.max(1) + DIRECT;
  let mut sum = 0.0;
  for k in min..n {
    let (re, im) = complex_value_at(f, var, &Expr::Integer(k as i128))?;
    if im != 0.0 {
      return None;
    }
    sum += re;
  }
  let integral = crate::functions::calculus_ast::slowly_decaying_tail_integral(
    f, var, n as f64,
  )?;
  let (corrections, _) = euler_maclaurin_end_corrections(f, var, n)?;
  Some(sum + integral + corrections)
}

/// NSum[expr, {i, min, max}] - Numerical summation
/// `{f, {i, a, b, s}, …}` with a step `s` other than 1 rewritten to iterate
/// a fresh variable `j` from 0 in unit steps, `i` being `a + s j` (an upper
/// bound of Infinity stays infinite); `None` without such a step.
/// What `NSum` and `NProduct` make of a range that takes no whole number of
/// steps (`istep`), or no step at all.
fn degenerate_iteration(head: &str, args: &[Expr]) -> Option<Expr> {
  let Expr::List(items) = &args[1] else {
    return None;
  };
  let one = Expr::Integer(1);
  let (lo, hi, step) = match items.as_slice() {
    [Expr::Identifier(_), lo, hi, step] => (lo, hi, step),
    [Expr::Identifier(_), lo, hi] => (lo, hi, &one),
    _ => return None,
  };
  let number = |e: &Expr| try_eval_to_f64(e).filter(|v| v.is_finite());
  let (from, to, by) = (number(lo)?, number(hi)?, number(step)?);
  let steps = (to - from) / by;
  if by == 0.0 {
    return None;
  }
  if (steps - steps.round()).abs() > 1e-9 * steps.abs().max(1.0) {
    for _ in 0..4 {
      crate::emit_message(&crate::syntax::format_message_slots(
        &format!(
          "{head}::istep: Cannot get from {{}} to {{}} in steps of {{}}."
        ),
        &[lo, hi, step],
      ));
    }
    return Some(call(head, args.to_vec()));
  }
  (steps < -0.5).then(|| Expr::Integer(i128::from(head != "NSum")))
}

/// `{i, n}` runs from 1 to `n`.
fn iteration_from_one(args: &[Expr]) -> Option<Vec<Expr>> {
  let Expr::List(items) = &args[1] else {
    return None;
  };
  let [var @ Expr::Identifier(_), end] = &items[..] else {
    return None;
  };
  let mut written = args.to_vec();
  written[1] =
    Expr::List(vec![var.clone(), Expr::Integer(1), end.clone()].into());
  Some(written)
}

/// `N` of an integral, sum or product over ranges that has no closed form
/// asks the numeric function; what that leaves keeps its exact parts. One
/// without limits stays as it is.
fn n_of_open_iteration(
  name: &str,
  args: &[Expr],
) -> Option<Result<Expr, InterpreterError>> {
  let numeric = match name {
    "Integrate" => "NIntegrate",
    "Sum" => "NSum",
    "Product" => "NProduct",
    _ => return None,
  };
  let (body, ranges) = args.split_first()?;
  if name == "Integrate" && matches!(ranges, [Expr::Identifier(_)]) {
    return Some(Ok(unevaluated(name, args)));
  }
  if ranges.is_empty()
    || !ranges.iter().all(|r| {
      matches!(r, Expr::List(items)
        if items.len() >= 3 && matches!(&items[0], Expr::Identifier(_)))
    })
  {
    return None;
  }
  // An inner integral is another range.
  let mut call_args = args.to_vec();
  if name == "Integrate"
    && let Expr::FunctionCall {
      name: inner,
      args: more,
    } = body
    && inner == "Integrate"
    && more.len() > 1
    && more[1..]
      .iter()
      .all(|r| matches!(r, Expr::List(items) if items.len() == 3))
  {
    call_args[0] = more[0].clone();
    call_args.extend(more[1..].iter().cloned());
  }
  Some(crate::evaluator::evaluate_expr_to_expr(&call(
    numeric, call_args,
  )))
}

/// Reports the first limit of a sum or product that is no number.
fn report_symbolic_limit(head: &str, args: &[Expr]) -> bool {
  let bad = args.iter().skip(1).find_map(|range| {
    let Expr::List(items) = range else {
      return None;
    };
    items.iter().skip(1).take(2).find(|limit| {
      !matches!(limit, Expr::List(_))
        && try_eval_to_f64(limit).is_none()
        && infinity_direction(limit).is_none()
        && !crate::functions::predicate_ast::is_complex_number(limit)
    })
  });
  let Some(bad) = bad else {
    return false;
  };
  let limit = crate::quietly(|| {
    crate::evaluator::evaluate_expr_to_expr(&call1("N", bad.clone()))
  })
  .unwrap_or_else(|_| bad.clone());
  let (tag, kind) = if head == "NSum" {
    ("nslim", "summation")
  } else {
    ("nplim", "product")
  };
  for _ in 0..4 {
    crate::emit_message(&crate::syntax::format_message_slots(
      &format!("{head}::{tag}: Limit of {kind} {{}} is not a number."),
      &[&limit],
    ));
  }
  true
}

/// The messages about a term that is no number: at the start of a sum, and
/// at the end of the first 15 factors of a product.
fn report_symbolic_terms(head: &str, args: &[Expr]) {
  if report_symbolic_limit(head, args) {
    return;
  }
  let [body, Expr::List(range)] = args else {
    return;
  };
  let Some((var @ Expr::Identifier(name), lo)) =
    range.first().zip(range.get(1))
  else {
    return;
  };
  // (A sum over other steps reports with its own points.)
  if name == "NumericIterationStep$" {
    return;
  }
  let Some(start) = try_eval_to_f64(lo) else {
    return;
  };
  let step = range.get(3).map_or(Some(1.0), try_eval_to_f64);
  let (Some(step), Some(hi)) = (step, range.get(2)) else {
    return;
  };
  let point = if head == "NSum" {
    // (The tail of an infinite sum is looked at first, unless all terms are
    // the same.)
    if is_infinite_upper(hi)
      && crate::functions::polynomial_ast::contains_var(body, name)
    {
      step.mul_add(46661.0, start)
    } else {
      start
    }
  } else {
    let last = if is_infinite_upper(hi) {
      f64::INFINITY
    } else {
      match try_eval_to_f64(hi) {
        Some(hi) => ((hi - start) / step).floor(),
        None => return,
      }
    };
    step.mul_add(last.min(14.0), start)
  };
  if point.fract() != 0.0 {
    return;
  }
  let point = Expr::Integer(point as i128);
  let term = substitute_variable(body, name, &point);
  let symbolic = crate::quietly(|| {
    crate::evaluator::evaluate_expr_to_expr(&call1("N", term))
  })
  .is_ok_and(|v| {
    !crate::functions::predicate_ast::is_numeric_q(&v)
      && infinity_direction(&v).is_none()
      && !matches!(&v, Expr::Identifier(s) if s == "Indeterminate")
      && !matches!(&v, Expr::List(items)
        if items.iter().all(crate::functions::predicate_ast::is_numeric_q))
  });
  if !symbolic {
    return;
  }
  let text = if head == "NSum" {
    "NSum::nsnum: Summand (or its derivative) {} is not numerical at point \
     {} = {}."
  } else {
    "NProduct::npnum: Multiplicand {} is not numerical at point {} = {}."
  };
  let written = crate::evaluator::with_written_iterators;
  let (body, var) = (written(body), written(var));
  for _ in 0..4 {
    crate::emit_message(&crate::syntax::format_message_slots(
      text,
      &[&body, &var, &point],
    ));
  }
}

fn unit_step_iteration(args: &[Expr]) -> Option<Vec<Expr>> {
  let Expr::List(items) = &args[1] else {
    return None;
  };
  let one = Expr::Integer(1);
  let (Expr::Identifier(var), lo, hi, step) = (match items.as_slice() {
    [var, lo, hi, step] => (var, lo, hi, step),
    [var, lo, hi] => (var, lo, hi, &one),
    _ => return None,
  }) else {
    return None;
  };
  if matches!(step, Expr::Integer(1))
    && try_eval_to_f64(lo).is_none_or(|v| v.fract() == 0.0)
  {
    return None;
  }
  let j = "NumericIterationStep$".to_string();
  let value = crate::evaluator::evaluate_expr_to_expr(&Expr::FunctionCall {
    name: "Plus".to_string(),
    args: vec![
      lo.clone(),
      Expr::FunctionCall {
        name: "Times".to_string(),
        args: vec![step.clone(), Expr::Identifier(j.clone())].into(),
      },
    ]
    .into(),
  })
  .ok()?;
  let upper = if is_infinite_upper(hi) {
    hi.clone()
  } else {
    crate::evaluator::evaluate_expr_to_expr(&Expr::FunctionCall {
      name: "Floor".to_string(),
      args: vec![Expr::FunctionCall {
        name: "Divide".to_string(),
        args: vec![
          Expr::FunctionCall {
            name: "Subtract".to_string(),
            args: vec![hi.clone(), lo.clone()].into(),
          },
          step.clone(),
        ]
        .into(),
      }]
      .into(),
    })
    .ok()?
  };
  let mut out = vec![
    substitute_variable(&args[0], var, &value),
    Expr::List(vec![Expr::Identifier(j), Expr::Integer(0), upper].into()),
  ];
  // Later ranges may have bounds that depend on the stepped variable.
  out.extend(
    args[2..]
      .iter()
      .map(|a| substitute_variable(a, var, &value)),
  );
  Some(out)
}

/// How `NSum` gets an infinite sum from its terms.
#[derive(Clone, Copy, PartialEq)]
enum NSumMethod {
  /// `Automatic`, `"EulerMaclaurin"` and `"Integrate"`: the most accurate
  /// rule for the kind of terms.
  Automatic,
  WynnEpsilon,
  AlternatingSigns,
}

/// Terms the methods given by name add directly before they extrapolate
/// (the default of `NSumTerms`), and the further ones Wynn's algorithm uses.
const NSUM_TERMS: i64 = 15;
const NSUM_WYNN_TERMS: i64 = 12;

/// The `Method` among the options of an `NSum`; `None`, with a message for a
/// name `NSum` does not know, when there is no such method.
fn nsum_method(options: &[Expr]) -> Option<NSumMethod> {
  let value = options.iter().find_map(|option| {
    let (name, value) = match option {
      Expr::Rule {
        pattern,
        replacement,
      }
      | Expr::RuleDelayed {
        pattern,
        replacement,
      } => (pattern.as_ref(), replacement.as_ref()),
      Expr::FunctionCall { name, args }
        if matches!(name.as_str(), "Rule" | "RuleDelayed")
          && args.len() == 2 =>
      {
        (&args[0], &args[1])
      }
      _ => return None,
    };
    matches!(name, Expr::Identifier(s) | Expr::String(s) if s == "Method").then(
      || match value {
        // `{"WynnEpsilon", "ExtraTerms" -> 20}`
        Expr::List(items) if !items.is_empty() => &items[0],
        _ => value,
      },
    )
  });
  let Some(value) = value else {
    return Some(NSumMethod::Automatic);
  };
  let name = match value {
    Expr::String(s) | Expr::Identifier(s) => s.as_str(),
    _ => "",
  };
  match name {
    "Automatic" | "EulerMaclaurin" | "Integrate" => Some(NSumMethod::Automatic),
    "WynnEpsilon" => Some(NSumMethod::WynnEpsilon),
    "AlternatingSigns" => Some(NSumMethod::AlternatingSigns),
    // Known, but not to `NSum`: wolframscript is silent about it.
    "Levin" => None,
    _ => {
      let message = crate::syntax::format_message_with_expr(
        "NSum::bdmtd: ",
        value,
        " is not a valid specification of a numerical summation \
         approximation algorithm.",
      );
      // Reported by every stage of the summation.
      for _ in 0..4 {
        crate::emit_message(&message);
      }
      None
    }
  }
}

/// `Σ_{k≥0} term(k)` by the method asked for by name.
fn nsum_by_method(
  method: NSumMethod,
  term: &dyn Fn(i64) -> Option<f64>,
) -> Option<f64> {
  let mut sum = 0.0;
  for k in 0..NSUM_TERMS {
    sum += term(k)?;
  }
  if method == NSumMethod::WynnEpsilon {
    let mut sums = vec![sum];
    for k in NSUM_TERMS..NSUM_TERMS + NSUM_WYNN_TERMS {
      sum += term(k)?;
      sums.push(sum);
    }
    return crate::functions::calculus_ast::wynn_epsilon(&sums);
  }
  // Cohen, Rodriguez Villegas and Zagier, "Convergence acceleration of
  // alternating series", algorithm 1.
  const N: i64 = 7;
  let power = (3.0 + 8f64.sqrt()).powi(N as i32);
  let d = f64::midpoint(power, 1.0 / power);
  let (mut b, mut c, mut tail) = (-1.0, -d, 0.0);
  for k in 0..N {
    c = b - c;
    let sign = if k % 2 == 0 { 1.0 } else { -1.0 };
    tail += c * sign * term(NSUM_TERMS + k)?;
    let (k, n) = (k as f64, N as f64);
    b *= (k + n) * (k - n) / ((k + 0.5) * (k + 1.0));
  }
  Some(sum + tail / d)
}

/// `Σ_{k≥0} term(k)` for terms that oscillate, as the limit for growing `N`
/// of `Σ φ(k/N) term(k)` with a smooth cutoff `φ` that falls from 1 to 0.
/// An oscillation `E^(I θ k)` is averaged out of it as soon as `θ N` is
/// large, and a part of one sign leaves a power series in `1/N`, which is
/// extrapolated to 0. For bounded terms this is the Abel sum. `None` when
/// `max_terms` do not bring it to rest.
fn nsum_oscillating(
  term: &dyn Fn(i64) -> Option<f64>,
  max_terms: usize,
) -> Option<f64> {
  let mut terms: Vec<f64> = Vec::new();
  let mut sums: Vec<f64> = Vec::new();
  let mut sizes: Vec<f64> = Vec::new();
  let mut extrapolated: Option<f64> = None;
  let mut size = 500;
  while size <= max_terms {
    while terms.len() < size {
      terms.push(term(terms.len() as i64).filter(|t| t.is_finite())?);
    }
    let mut sum = 0.0;
    let mut largest = 0.0f64;
    for (k, t) in terms.iter().enumerate() {
      let at = 12.0 * (k as f64 / size as f64 - 0.5);
      sum += 0.5 * libm::erfc(at) * t;
      largest = largest.max(t.abs());
    }
    let goal = 1e-10 * sum.abs().max(1e-2 * largest);
    if sums.last().is_some_and(|last| (sum - last).abs() <= goal) {
      return Some(sum);
    }
    sums.push(sum);
    sizes.push(1.0 / size as f64);
    let from = sums.len().saturating_sub(4);
    let limit = neville_extrapolation(&sizes[from..], &sums[from..]);
    if sums.len() > 3
      && extrapolated.is_some_and(|last| (limit - last).abs() <= goal)
    {
      return Some(limit);
    }
    // Out of terms, fewer digits have to do.
    if 2 * size > max_terms
      && sums.len() > 3
      && let Some(last) = extrapolated
      && (limit - last).abs() <= 1e5 * goal
    {
      return Some(limit);
    }
    extrapolated = Some(limit);
    size *= 2;
  }
  None
}

/// The real summand `f` at integers, compiled where it is plain arithmetic
/// that gives the evaluator's values at the first few of them.
fn compiled_summand(
  f: &Expr,
  var: &str,
  min: i64,
  term_at: &dyn Fn(i64) -> Option<f64>,
) -> Option<crate::functions::ode_ast::CompiledReal> {
  if !is_arithmetic_summand(f, var) {
    return None;
  }
  let compiled =
    crate::functions::ode_ast::CompiledReal::new(f, &[var.to_string()])?;
  [0, 1, 2, 17, 499]
    .iter()
    .all(|k| {
      term_at(min + k).is_some_and(|t| {
        (compiled.eval(&[(min + k) as f64]) - t).abs()
          <= 1e-12 * t.abs().max(1e-3)
      })
    })
    .then_some(compiled)
}

/// Terms an oscillating sum may take, and those of a multiple sum, where
/// each is a sum itself.
const NSUM_MAX_TERMS: usize = 64_000;
const NSUM_MAX_OUTER_TERMS: usize = 1_000;

/// What `NSum` and `NProduct` say about a specification that is no list.
fn not_an_iterator(name: &str, args: &[Expr]) -> Option<String> {
  let specs = args.get(1..)?;
  let (i, spec) = specs
    .iter()
    .take_while(|s| !crate::syntax::is_rule_expr(s))
    .enumerate()
    .find(|(_, s)| !matches!(s, Expr::List(_)))?;
  if i == 0 {
    return Some(crate::syntax::format_message_slots(
      &format!(
        "{name}::itfn: {{}} does not have the correct form for an iterator."
      ),
      &[spec],
    ));
  }
  let bounded = matches!(&specs[0], Expr::List(items) if items.len() > 1
    && items[1..].iter().all(crate::functions::predicate_ast::is_numeric_q));
  (bounded && matches!(spec, Expr::Identifier(_) | Expr::FunctionCall { .. }))
    .then(|| {
      crate::syntax::format_message_slots(
        &format!(
          "{name}::nliter: Nonlist iterator {{}} at position {} does not \
         evaluate to a real numeric value.",
          i + 2
        ),
        &[spec],
      )
    })
}

pub fn nsum_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if let Some(message) = not_an_iterator("NSum", args) {
    crate::emit_message(&message);
    return Ok(unevaluated("NSum", args));
  }
  // A call of a built-in function takes no values.
  if let [_, Expr::List(spec), ..] = args
    && let [var @ Expr::FunctionCall { name, .. }, _, _, ..] = &spec[..]
    && crate::evaluator::pattern_matching::is_symbol_protected(name)
    && !matches!(name.as_str(), "Plus" | "Times" | "Power" | "Rational")
  {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      &format!("NSum::write: Tag {name} in "),
      var,
      " is Protected.",
    ));
    return Ok(unevaluated("NSum", args));
  }
  let value = nsum_value(args)?;
  // What cannot be found is given back as it was written.
  if matches!(&value, Expr::FunctionCall { name, .. } if name == "NSum") {
    report_symbolic_terms("NSum", args);
    return Ok(unevaluated("NSum", args));
  }
  Ok(value)
}

fn nsum_value(args: &[Expr]) -> Result<Expr, InterpreterError> {
  // Machine underflow in the evaluated function is silent here.
  let _silent_underflow = crate::SilentMachineUnderflow::new();
  if args.len() < 2 {
    return Ok(unevaluated("NSum", args));
  }
  if let Some(from_one) = iteration_from_one(args) {
    return nsum_ast(&from_one);
  }
  if let Some(result) = degenerate_iteration("NSum", args) {
    return Ok(result);
  }
  if let Some(unit_step) = unit_step_iteration(args) {
    return nsum_ast(&unit_step);
  }

  let iter_spec = &args[1];

  let items = match iter_spec {
    Expr::List(items) if items.len() >= 2 => items,
    _ => {
      return Ok(unevaluated("NSum", args));
    }
  };

  let var_name = match &items[0] {
    Expr::Identifier(name) => name.clone(),
    _ => {
      return Ok(unevaluated("NSum", args));
    }
  };

  if items.len() < 3 {
    return Ok(unevaluated("NSum", args));
  }

  // Like wolframscript, the summand is evaluated once with the index
  // symbolic (and any value of it set aside), and that result is what gets
  // summed: with `f[n_] := If[EvenQ[n], 2, 1]`, `f[k]` is already `1`.
  let saved = crate::evaluator::symbol_values::take_symbol_values(&var_name);
  let symbolic_body = crate::evaluator::evaluate_expr_to_expr(&args[0]);
  crate::evaluator::symbol_values::restore_symbol_values(saved);
  let symbolic_body = crate::evaluator::symbol_values::with_dependent_values(
    &symbolic_body?,
    &crate::evaluator::symbol_values::specified_variables(&args[1..]),
  );
  let body = &symbolic_body;

  let min_val = match try_eval_to_f64(&items[1]) {
    Some(v) => v as i64,
    None => {
      return Ok(unevaluated("NSum", args));
    }
  };

  // Check for infinite sum
  let is_infinite = matches!(&items[2], Expr::Identifier(s) if s == "Infinity");

  // Iterated multi-range NSum: any argument after args[1] that is itself a
  // range `{var, lo, hi}` (rather than an option Rule) is an inner summation
  // variable. Each outer term is then the inner NSum over the remaining ranges
  // (with the outer variable substituted into the body and those ranges, whose
  // bounds may depend on it, e.g. {j, 1, i}).
  let is_range = |e: &Expr| {
    matches!(e, Expr::List(it)
      if it.len() >= 3 && matches!(&it[0], Expr::Identifier(_)))
  };
  let mut inner_ranges: Vec<Expr> = Vec::new();
  let mut inner_options: Vec<Expr> = Vec::new();
  for a in &args[2..] {
    if is_range(a) && inner_options.is_empty() {
      inner_ranges.push(a.clone());
    } else {
      inner_options.push(a.clone());
    }
  }
  // Twice the number of terms is what the summation starts from.
  if let Some(terms) = inner_options.iter().find_map(|o| match o {
    Expr::Rule {
      pattern,
      replacement,
    } if matches!(pattern.as_ref(), Expr::Identifier(n) if n == "NSumTerms") => {
      Some(replacement.as_ref())
    }
    _ => None,
  }) && let Some(shown) = match (terms, try_eval_to_f64(terms)) {
    (_, Some(v)) if v < 0.0 => Some(Expr::Integer(2 * v.floor() as i128)),
    (_, Some(_)) => None,
    (Expr::Identifier(s), _) if s == "Automatic" || s == "Infinity" => None,
    _ => Some(terms.clone()),
  } {
    for _ in 0..4 {
      crate::emit_message(&crate::syntax::format_message_with_expr(
        "NSum::par: Inappropriate parameter: NSumTerms -> ",
        &shown,
        ".",
      ));
    }
    return Ok(unevaluated("NSum", args));
  }
  let Some(method) = nsum_method(&inner_options) else {
    return Ok(unevaluated("NSum", args));
  };
  // A complex summand (`Log[x]/x^(2 + 2 I)`) is summed as its real and
  // imaginary parts; the summation below works with real terms.
  let first_complex_term = || {
    (min_val..min_val + 3).find_map(|i| {
      let sub = substitute_variable(body, &var_name, &Expr::Integer(i as i128));
      let v = crate::evaluator::evaluate_expr_to_expr(&Expr::FunctionCall {
        name: "N".to_string(),
        args: vec![sub].into(),
      })
      .ok()?;
      if try_eval_to_f64(&v).is_some() {
        return None;
      }
      crate::functions::list_helpers_ast::expr_to_complex_parts(&v)
        .filter(|&(_, im)| im != 0.0)
        .map(|parts| (i, parts))
    })
  };
  if inner_ranges.is_empty()
    && !crate::functions::math_ast::numeric_utils::expr_contains_head(
      body, "Re",
    )
    && !crate::functions::math_ast::numeric_utils::expr_contains_head(
      body, "Im",
    )
    && let Some(probe) = first_complex_term()
  {
    let sum = if is_infinite_upper(&items[2]) {
      nsum_euler_maclaurin(body, &var_name, min_val).or_else(|| {
        let at = |k: i64| {
          let index = Expr::Integer((min_val + k) as i128);
          complex_value_at(body, &var_name, &index)
        };
        Some((
          nsum_oscillating(&|k| Some(at(k)?.0), NSUM_MAX_TERMS)?,
          nsum_oscillating(&|k| Some(at(k)?.1), NSUM_MAX_TERMS)?,
        ))
      })
    } else {
      let max_val = try_eval_to_f64(&items[2]).map(|v| v as i64);
      max_val.and_then(|max_val| {
        if let Some(sum) =
          compiled_complex_sum(body, &var_name, min_val, max_val, probe)
        {
          return Some(sum);
        }
        let mut terms = Vec::new();
        for i in min_val..=max_val {
          terms.push(complex_value_at(
            body,
            &var_name,
            &Expr::Integer(i as i128),
          )?);
        }
        Some(
          terms
            .iter()
            .fold((0.0, 0.0), |(a, b), (c, d)| (a + c, b + d)),
        )
      })
    };
    let Some((re, im)) = sum else {
      return Ok(unevaluated("NSum", args));
    };
    return crate::evaluator::evaluate_expr_to_expr(&Expr::FunctionCall {
      name: "Plus".to_string(),
      args: vec![
        Expr::Real(re),
        Expr::FunctionCall {
          name: "Times".to_string(),
          args: vec![Expr::Identifier("I".to_string()), Expr::Real(im)].into(),
        },
      ]
      .into(),
    });
  }
  // Compute the summand at integer index `i`: a plain numeric evaluation of the
  // body, or a recursive inner NSum when there are further ranges.
  let term_at = |i: i64| -> Option<f64> {
    let sub_val = Expr::Integer(i as i128);
    let sub_body = substitute_variable(body, &var_name, &sub_val);
    if inner_ranges.is_empty() {
      let val = crate::evaluator::evaluate_expr_to_expr(&sub_body).ok()?;
      return try_eval_to_f64(&val);
    }
    let mut inner_args: Vec<Expr> =
      Vec::with_capacity(1 + inner_ranges.len() + inner_options.len());
    inner_args.push(sub_body);
    for r in &inner_ranges {
      inner_args.push(substitute_variable(r, &var_name, &sub_val));
    }
    inner_args.extend(inner_options.iter().cloned());
    let val = nsum_ast(&inner_args).ok()?;
    try_eval_to_f64(&val)
  };

  if is_infinite && method != NSumMethod::Automatic {
    return Ok(match nsum_by_method(method, &|k| term_at(min_val + k)) {
      Some(sum) => Expr::Real(sum),
      None => unevaluated("NSum", args),
    });
  }
  if is_infinite
    && inner_ranges.is_empty()
    // (Terms far out may overflow, which is no message of the sum's.)
    && let Some(sum) =
      crate::quietly(|| nsum_slowly_decaying(body, &var_name, min_val))
  {
    return Ok(Expr::Real(sum));
  }
  if is_infinite {
    // Numerical infinite sum using polynomial extrapolation in 1/n
    // 1. Compute partial sums at several checkpoint values of n
    // 2. Extrapolate to n → ∞ (i.e., 1/n → 0) using Neville's algorithm
    let checkpoints: Vec<i64> = vec![50, 100, 150, 200, 300, 400, 500];
    let mut running_sum = 0.0_f64;
    let mut checkpoint_idx = 0;
    let mut xs: Vec<f64> = Vec::new();
    let mut ys: Vec<f64> = Vec::new();
    // The partial sums one term earlier: where the terms oscillate, their
    // extrapolation gives another value.
    let mut earlier: Vec<(f64, f64)> = Vec::new();
    let mut terms: Vec<f64> = Vec::new();

    let max_n = *checkpoints.last().unwrap();
    for i in min_val..(min_val + max_n) {
      let Some(term) = term_at(i) else {
        return Ok(unevaluated("NSum", args));
      };

      if !term.is_finite() {
        break;
      }
      let before = running_sum;
      running_sum += term;
      terms.push(term);

      let current_n = i - min_val + 1;
      if checkpoint_idx < checkpoints.len()
        && current_n == checkpoints[checkpoint_idx]
      {
        earlier.push((1.0 / (current_n - 1) as f64, before));
        xs.push(1.0 / current_n as f64);
        ys.push(running_sum);
        checkpoint_idx += 1;
      }
    }

    if xs.is_empty() {
      return Ok(Expr::Real(running_sum));
    }

    // Terms of one sign that do not decrease have no sum. They may still
    // rise to a peak first, so one far out is asked too.
    if let (Some(&first), Some(&last)) =
      (terms.get(terms.len() / 2), terms.last())
      && last != 0.0
      && last.abs() >= first.abs()
      && terms[terms.len() / 2..].iter().all(|t| t * last > 0.0)
      && term_at(min_val + 100 * max_n)
        .is_none_or(|far| far.abs() >= last.abs())
    {
      return Ok(Expr::Identifier("ComplexInfinity".to_string()));
    }

    let result = neville_extrapolation(&xs, &ys);
    let (xs, ys): (Vec<f64>, Vec<f64>) = earlier.into_iter().unzip();
    let shifted = neville_extrapolation(&xs, &ys);
    let size = ys.iter().fold(0.0f64, |m, y| m.max(y.abs()));
    if (result - shifted).abs() > 1e-9 * size {
      let max_terms = if inner_ranges.is_empty() {
        NSUM_MAX_TERMS
      } else {
        NSUM_MAX_OUTER_TERMS
      };
      let compiled = if inner_ranges.is_empty() {
        compiled_summand(body, &var_name, min_val, &term_at)
      } else {
        None
      };
      let term = |k: i64| match &compiled {
        Some(f) => Some(f.eval(&[(min_val + k) as f64])),
        None => term_at(min_val + k),
      };
      if let Some(sum) = nsum_oscillating(&term, max_terms) {
        return Ok(Expr::Real(sum));
      }
    }
    return Ok(Expr::Real(result));
  }

  // Finite sum
  let max_val = match try_eval_to_f64(&items[2]) {
    Some(v) => v as i64,
    None => {
      return Ok(unevaluated("NSum", args));
    }
  };

  let mut sum = 0.0_f64;
  for i in min_val..=max_val {
    let Some(term) = term_at(i) else {
      return Ok(unevaluated("NSum", args));
    };
    sum += term;
  }

  Ok(Expr::Real(sum))
}

/// NProduct[f, {i, imin, imax}] - Numerical product
pub fn nproduct_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if let Some(message) = not_an_iterator("NProduct", args) {
    crate::emit_message(&message);
    return Ok(unevaluated("NProduct", args));
  }
  // A call of a built-in function takes no values.
  if let [_, Expr::List(spec), ..] = args
    && let [var @ Expr::FunctionCall { name, .. }, _, _, ..] = &spec[..]
    && crate::evaluator::pattern_matching::is_symbol_protected(name)
    && !matches!(name.as_str(), "Plus" | "Times" | "Power" | "Rational")
  {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      &format!("NProduct::write: Tag {name} in "),
      var,
      " is Protected.",
    ));
    return Ok(unevaluated("NProduct", args));
  }
  let value = nproduct_value(args)?;
  // What cannot be found is given back as it was written.
  if matches!(&value, Expr::FunctionCall { name, .. } if name == "NProduct") {
    report_symbolic_terms("NProduct", args);
    return Ok(unevaluated("NProduct", args));
  }
  Ok(value)
}

fn nproduct_value(args: &[Expr]) -> Result<Expr, InterpreterError> {
  // Machine underflow in the evaluated function is silent here.
  let _silent_underflow = crate::SilentMachineUnderflow::new();
  if args.len() < 2 {
    return Ok(unevaluated("NProduct", args));
  }
  if let Some(from_one) = iteration_from_one(args) {
    return nproduct_ast(&from_one);
  }
  if let Some(result) = degenerate_iteration("NProduct", args) {
    return Ok(result);
  }
  if let Some(unit_step) = unit_step_iteration(args) {
    return nproduct_ast(&unit_step);
  }

  let body = &args[0];
  let iter_spec = &args[1];

  let items = match iter_spec {
    Expr::List(items) if items.len() >= 2 => items,
    _ => {
      return Ok(unevaluated("NProduct", args));
    }
  };

  let var_name = match &items[0] {
    Expr::Identifier(name) => name.clone(),
    _ => {
      return Ok(unevaluated("NProduct", args));
    }
  };

  if items.len() < 3 {
    return Ok(unevaluated("NProduct", args));
  }

  let min_val = match try_eval_to_f64(&items[1]) {
    Some(v) => v as i64,
    None => {
      return Ok(unevaluated("NProduct", args));
    }
  };

  // Detect `Infinity` upper bound and switch to Wynn-epsilon acceleration
  // over partial products. The standard `try_eval_to_f64` doesn't recognize
  // the `Infinity` identifier, so check it explicitly first.
  let is_infinity_max =
    matches!(&items[2], Expr::Identifier(s) if s == "Infinity");

  // Iterated multi-range NProduct: any argument after args[1] that is itself a
  // range `{var, lo, hi}` (rather than an option Rule) is an inner product
  // variable. Each outer factor is then the inner NProduct over the remaining
  // ranges (with the outer variable substituted into the body and those ranges,
  // whose bounds may depend on it, e.g. {j, 1, i}).
  let is_range = |e: &Expr| {
    matches!(e, Expr::List(it)
      if it.len() >= 3 && matches!(&it[0], Expr::Identifier(_)))
  };
  let mut inner_ranges: Vec<Expr> = Vec::new();
  let mut inner_options: Vec<Expr> = Vec::new();
  for a in &args[2..] {
    if is_range(a) && inner_options.is_empty() {
      inner_ranges.push(a.clone());
    } else {
      inner_options.push(a.clone());
    }
  }

  let eval_term = |i: i64| -> Result<Option<f64>, InterpreterError> {
    let sub_val = Expr::Integer(i as i128);
    let sub_body = substitute_variable(body, &var_name, &sub_val);
    if inner_ranges.is_empty() {
      let val = crate::evaluator::evaluate_expr_to_expr(&sub_body)?;
      return Ok(try_eval_to_f64(&val));
    }
    let mut inner_args: Vec<Expr> =
      Vec::with_capacity(1 + inner_ranges.len() + inner_options.len());
    inner_args.push(sub_body);
    for r in &inner_ranges {
      inner_args.push(substitute_variable(r, &var_name, &sub_val));
    }
    inner_args.extend(inner_options.iter().cloned());
    let val = nproduct_ast(&inner_args)?;
    Ok(try_eval_to_f64(&val))
  };

  if is_infinity_max {
    // Iterate enough terms to drive the residual small; for products with
    // O(1/n^2) tail (the common case), 100 000 terms gives ~10 digits.
    // After collecting the log-partial-sums, apply Wynn-epsilon to the
    // remaining tail estimates to extract a near-machine-precision limit.
    let n_terms: usize = 20_000;
    let mut log_product = 0.0_f64;
    // Sample log-partial-sums on a geometric schedule so Wynn-epsilon has
    // enough room to extract the asymptotic constant.
    let mut samples: Vec<f64> = Vec::with_capacity(64);
    let mut next_sample = 1usize;
    let sample_factor = 1.3_f64;
    for k in 0..n_terms {
      let i = min_val + k as i64;
      let Some(term) = eval_term(i)? else {
        return Ok(unevaluated("NProduct", args));
      };
      if term <= 0.0 || !term.is_finite() {
        return Ok(unevaluated("NProduct", args));
      }
      log_product += term.ln();
      if k + 1 >= next_sample {
        samples.push(log_product);
        next_sample =
          ((next_sample as f64) * sample_factor).ceil() as usize + 1;
      }
    }
    if samples.is_empty() {
      samples.push(log_product);
    }

    // Apply Wynn's epsilon algorithm to the log-partial-sums.
    let result_log = {
      let n = samples.len();
      if n >= 3 {
        let mut eps_prev: Vec<f64> = vec![0.0; n + 1];
        let mut eps_curr: Vec<f64> = samples.clone();
        let mut best = *samples.last().unwrap();
        let mut k: usize = 0;
        while eps_curr.len() >= 2 {
          let len_next = eps_curr.len() - 1;
          let mut eps_next: Vec<f64> = vec![0.0; len_next];
          for j in 0..len_next {
            let diff = eps_curr[j + 1] - eps_curr[j];
            if diff.abs() < 1e-300 || !diff.is_finite() {
              eps_next[j] = f64::INFINITY;
            } else {
              eps_next[j] =
                eps_prev.get(j + 1).copied().unwrap_or(0.0) + 1.0 / diff;
            }
          }
          if k.is_multiple_of(2) && k > 0 {
            let candidate = eps_curr[0];
            if candidate.is_finite() {
              best = candidate;
            }
          }
          eps_prev = eps_curr;
          eps_curr = eps_next;
          k += 1;
        }
        best
      } else {
        log_product
      }
    };
    return Ok(Expr::Real(result_log.exp()));
  }

  let max_val = match try_eval_to_f64(&items[2]) {
    Some(v) => v as i64,
    None => {
      return Ok(unevaluated("NProduct", args));
    }
  };

  let mut product = 1.0_f64;
  for i in min_val..=max_val {
    let Some(term) = eval_term(i)? else {
      return Ok(unevaluated("NProduct", args));
    };
    product *= term;
  }

  Ok(Expr::Real(product))
}

/// ManhattanDistance[u, v] - Manhattan (L1) distance between two points
pub fn manhattan_distance_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 2 {
    return Err(InterpreterError::EvaluationError(
      "ManhattanDistance expects exactly 2 arguments".into(),
    ));
  }

  if let Some(result) = norm_distance_fallback(
    "ManhattanDistance",
    args,
    Some(Expr::Integer(1)),
    false,
  ) {
    return result;
  }
  if let (Expr::List(u), Expr::List(v)) = (&args[0], &args[1]) {
    let mut abs_diffs = Vec::new();
    for (ui, vi) in u.iter().zip(v.iter()) {
      let diff = crate::evaluator::evaluate_function_call_ast(
        "Subtract",
        &[ui.clone(), vi.clone()],
      )?;
      let abs = crate::evaluator::evaluate_function_call_ast("Abs", &[diff])?;
      abs_diffs.push(abs);
    }
    crate::evaluator::evaluate_function_call_ast("Plus", &abs_diffs)
  } else {
    // Scalar distance: Abs[u - v]
    let diff = crate::evaluator::evaluate_function_call_ast(
      "Subtract",
      &[args[0].clone(), args[1].clone()],
    )?;
    crate::evaluator::evaluate_function_call_ast("Abs", &[diff])
  }
}

/// Compute the error function erf(x) using BigFloat arithmetic.
/// Uses the Taylor series: erf(x) = (2/sqrt(π)) * Σ_{n=0}^{∞} (-1)^n * x^(2n+1) / (n! * (2n+1))
/// Compute erfc(x) for x > 0 using the continued fraction representation.
/// erfc(x) = exp(-x²) / (f * sqrt(π)) where f is computed via modified Lentz's method.
fn bigfloat_erfc_cf(
  x: &astro_float::BigFloat,
  bits: usize,
  rm: astro_float::RoundingMode,
  cc: &mut astro_float::Consts,
) -> astro_float::BigFloat {
  use astro_float::BigFloat;

  // Use extra guard bits for intermediate computation
  let work_bits = bits + 64;

  let half = BigFloat::from_i32(1, work_bits).div(
    &BigFloat::from_i32(2, work_bits),
    work_bits,
    rm,
  );

  // Modified Lentz's method for the continued fraction
  // erfc(x) = (exp(-x²)/sqrt(π)) * 1/(x + 1/(2x + 2/(x + 3/(2x + ...))))
  // Using: a_n = n * 0.5, b_n = x
  let mut f = x.clone();
  let mut c = x.clone();
  let mut d = BigFloat::from_i32(0, work_bits);

  let max_iterations = work_bits * 2 + 200;
  for n in 1..max_iterations {
    // a_n = n * 0.5
    let a_n = BigFloat::from_i32(n as i32, work_bits).mul(&half, work_bits, rm);

    // d = x + a_n * d
    d = x.add(&a_n.mul(&d, work_bits, rm), work_bits, rm);
    // Guard against zero
    if d.is_zero() {
      d = BigFloat::min_positive_normal(work_bits);
    }

    // c = x + a_n / c
    c = x.add(&a_n.div(&c, work_bits, rm), work_bits, rm);
    if c.is_zero() {
      c = BigFloat::min_positive_normal(work_bits);
    }

    // d = 1/d
    d = BigFloat::from_i32(1, work_bits).div(&d, work_bits, rm);
    let delta = c.mul(&d, work_bits, rm);
    f = f.mul(&delta, work_bits, rm);

    // Check convergence: |delta - 1| is negligible
    let one = BigFloat::from_i32(1, work_bits);
    let diff = delta.sub(&one, work_bits, rm).abs();
    if diff.is_zero() {
      break;
    }
    if let Some(diff_exp) = diff.exponent()
      && diff_exp < -(work_bits as i32)
    {
      break;
    }
  }

  // erfc(x) = exp(-x²) / (f * sqrt(π))
  let x2 = x.mul(x, work_bits, rm);
  let neg_x2 = x2.neg();
  let exp_neg_x2 = neg_x2.exp_fast(work_bits, rm, cc);
  let pi = cc.pi(work_bits, rm);
  let sqrt_pi = pi.sqrt(work_bits, rm);
  let denom = f.mul(&sqrt_pi, work_bits, rm);
  exp_neg_x2.div(&denom, bits, rm)
}

fn bigfloat_erf(
  x: &astro_float::BigFloat,
  bits: usize,
  rm: astro_float::RoundingMode,
  cc: &mut astro_float::Consts,
) -> astro_float::BigFloat {
  use astro_float::BigFloat;

  if x.is_zero() {
    return BigFloat::from_i32(0, bits);
  }

  // erf is odd: erf(-x) = -erf(x)
  let is_negative = x.is_negative();
  let x_abs = x.abs();

  // For large |x|, use the continued fraction for erfc(x) and compute erf = 1 - erfc.
  // The Taylor series suffers from catastrophic cancellation for large arguments.
  let four = BigFloat::from_i32(4, bits);
  if x_abs.cmp(&four) == Some(1) {
    // |x| > 4: use continued fraction
    let erfc_val = bigfloat_erfc_cf(&x_abs, bits, rm, cc);
    let one = BigFloat::from_i32(1, bits);
    let result = one.sub(&erfc_val, bits, rm);
    return if is_negative { result.neg() } else { result };
  }

  // For small |x| (≤ 4), use the Taylor series with extra guard bits to handle cancellation.
  // With |x| ≤ 4, the peak term is ~exp(x²/2) ≈ exp(8) ≈ 2981, needing ~12 extra bits.
  // We use 64 guard bits for safety.
  let work_bits = bits + 64;

  // Taylor series: term_0 = x, term_n = term_{n-1} * x^2 / n
  // contribution_n = term_n / (2n+1), alternating sign
  // sum = Σ (-1)^n * contribution_n
  let x2 = x_abs.mul(&x_abs, work_bits, rm);
  let mut term = x_abs.clone();
  let mut sum = x_abs.clone();

  let max_iterations = work_bits * 2 + 100;
  for n in 1..max_iterations {
    term = term.mul(&x2, work_bits, rm);
    let n_bf = BigFloat::from_i32(n as i32, work_bits);
    term = term.div(&n_bf, work_bits, rm);

    let denom = BigFloat::from_i32((2 * n + 1) as i32, work_bits);
    let contribution = term.div(&denom, work_bits, rm);

    if n % 2 == 1 {
      sum = sum.sub(&contribution, work_bits, rm);
    } else {
      sum = sum.add(&contribution, work_bits, rm);
    }

    if contribution.is_zero() {
      break;
    }
    if let (Some(c_exp), Some(s_exp)) =
      (contribution.exponent(), sum.exponent())
      && s_exp - c_exp > (work_bits as i32)
    {
      break;
    }
  }

  // Multiply by 2/sqrt(π), round to final precision
  let two = BigFloat::from_i32(2, work_bits);
  let pi = cc.pi(work_bits, rm);
  let sqrt_pi = pi.sqrt(work_bits, rm);
  let factor = two.div(&sqrt_pi, work_bits, rm);
  let result = sum.mul(&factor, bits, rm);

  if is_negative { result.neg() } else { result }
}

/// Compute erfc(x) with arbitrary precision.
/// For large x, uses continued fraction directly. For small x, uses 1 - erf(x).
fn bigfloat_erfc(
  x: &astro_float::BigFloat,
  bits: usize,
  rm: astro_float::RoundingMode,
  cc: &mut astro_float::Consts,
) -> astro_float::BigFloat {
  use astro_float::BigFloat;

  if x.is_zero() {
    return BigFloat::from_i32(1, bits);
  }

  let is_negative = x.is_negative();
  let x_abs = x.abs();

  let four = BigFloat::from_i32(4, bits);
  let result = if x_abs.cmp(&four) == Some(1) {
    // |x| > 4: use continued fraction directly for best precision
    bigfloat_erfc_cf(&x_abs, bits, rm, cc)
  } else {
    // |x| <= 4: compute via 1 - erf(x)
    let erf_val = bigfloat_erf(&x_abs, bits, rm, cc);
    let one = BigFloat::from_i32(1, bits);
    one.sub(&erf_val, bits, rm)
  };

  // erfc(-x) = 2 - erfc(x)
  if is_negative {
    let two = BigFloat::from_i32(2, bits);
    two.sub(&result, bits, rm)
  } else {
    result
  }
}

/// Owen's T function `T(h, a)` for real `h` and `a` at `bits` bits. For
/// `|a| <= 1` the series (Owen's T1)
/// `T = (ArcTan[a] - Σ_j c_j a^(2j+1)) / 2π`,
/// `c_j = (-1)^j (1 - e^-x Σ_(i<=j) x^i/i!) / (2j + 1)`, `x = h²/2`,
/// with guard bits grown past its cancellation; for `|a| > 1`
/// `T(h, a) = Φ(h)/2 + Φ(a h)/2 - Φ(h) Φ(a h) - T(a h, 1/a)`.
pub(crate) fn owen_t_bigfloat(
  h: &astro_float::BigFloat,
  a: &astro_float::BigFloat,
  bits: usize,
  rm: astro_float::RoundingMode,
  cc: &mut astro_float::Consts,
) -> Option<astro_float::BigFloat> {
  use astro_float::BigFloat;
  let exp = |b: &BigFloat| {
    if b.is_zero() {
      i64::MIN / 4
    } else {
      i64::from(b.exponent().unwrap_or(0))
    }
  };
  if a.is_zero() {
    return Some(BigFloat::from_i32(0, bits));
  }
  if a.is_negative() {
    return Some(owen_t_bigfloat(h, &a.neg(), bits, rm, cc)?.neg());
  }
  let h = h.abs();
  // Past |h| = 2^17, T < e^(-h^2/2) is below the smallest representable
  // number.
  if exp(&h) > 17 {
    return Some(BigFloat::from_i32(0, bits));
  }
  let one = BigFloat::from_i32(1, bits);
  if a.cmp(&one)? > 0 {
    return owen_t_bigfloat_split(&h, a, bits, 64, rm, cc);
  }
  let mut guard = 64usize;
  loop {
    let wp = bits + guard;
    let x = h.mul(&h, wp, rm).div(&BigFloat::from_i32(2, wp), wp, rm);
    let ex = x.neg().exp_fast(wp, rm, cc);
    let a2 = a.mul(a, wp, rm);
    let mut apow = a.clone();
    let mut xterm = ex.clone(); // e^-x x^i / i!
    let mut partial = ex.clone(); // e^-x Σ_(i<=j) x^i / i!
    let atan = a.atan(wp, rm, cc);
    let mut sum = BigFloat::from_i32(0, wp);
    let mut max_exp = exp(&atan);
    let mut small = 0;
    for j in 0..(64 * wp + 20_000) {
      let c = one.sub(&partial, wp, rm).div(
        &BigFloat::from_i64(2 * j as i64 + 1, wp),
        wp,
        rm,
      );
      let term = c.mul(&apow, wp, rm);
      let term = if j % 2 == 1 { term.neg() } else { term };
      sum = sum.add(&term, wp, rm);
      max_exp = max_exp.max(exp(&term));
      if exp(&term) < exp(&atan) - wp as i64 - 2 && j as f64 > 1.0 {
        small += 1;
        if small >= 2 {
          break;
        }
      } else {
        small = 0;
      }
      apow = apow.mul(&a2, wp, rm);
      xterm = xterm.mul(&x, wp, rm).div(
        &BigFloat::from_i64(j as i64 + 1, wp),
        wp,
        rm,
      );
      partial = partial.add(&xterm, wp, rm);
    }
    let v = atan.sub(&sum, wp, rm).div(
      &cc.pi(wp, rm).mul(&BigFloat::from_i32(2, wp), wp, rm),
      wp,
      rm,
    );
    let lost = (max_exp - exp(&v)).max(0) as usize;
    if lost + 16 <= guard || guard > 16 * bits + 4096 {
      return Some(v);
    }
    // An underflowed e^-x reads as a near-infinite loss: one more pass at
    // the largest guard is all there is.
    guard = (lost + 64).min(16 * bits + 4097);
  }
}

/// The `|a| > 1` branch of [`owen_t_bigfloat`], with `guard` extra bits.
fn owen_t_bigfloat_split(
  h: &astro_float::BigFloat,
  a: &astro_float::BigFloat,
  bits: usize,
  guard: usize,
  rm: astro_float::RoundingMode,
  cc: &mut astro_float::Consts,
) -> Option<astro_float::BigFloat> {
  use astro_float::BigFloat;
  let exp = |b: &BigFloat| {
    if b.is_zero() {
      i64::MIN / 4
    } else {
      i64::from(b.exponent().unwrap_or(0))
    }
  };
  let wp = bits + guard;
  let ah = a.mul(h, wp, rm);
  let sqrt2 = BigFloat::from_i32(2, wp).sqrt(wp, rm);
  let two = BigFloat::from_i32(2, wp);
  let phi = |z: &BigFloat, cc: &mut astro_float::Consts| {
    bigfloat_erfc(&z.neg().div(&sqrt2, wp, rm), wp, rm, cc).div(&two, wp, rm)
  };
  let (p, q) = (phi(h, cc), phi(&ah, cc));
  let one = BigFloat::from_i32(1, wp);
  let t = owen_t_bigfloat(&ah, &one.div(a, wp, rm), wp, rm, cc)?;
  let v = p
    .add(&q, wp, rm)
    .div(&two, wp, rm)
    .sub(&p.mul(&q, wp, rm), wp, rm)
    .sub(&t, wp, rm);
  // The difference cancels for large h: redo with the lost bits added.
  let lost = (exp(&p).max(exp(&t)) - exp(&v)).max(0) as usize;
  if lost + 16 > guard && guard <= 16 * bits + 4096 {
    let next = (guard + lost + 32).min(16 * bits + 4097);
    return owen_t_bigfloat_split(h, a, bits, next, rm, cc);
  }
  Some(v)
}

/// Machine `Erfc[x]` for 0.25 ≤ x < 27, rounded from the arbitrary-precision
/// value: worked out at 160 bits, since below x = 4 it is 1 - erf(x) and
/// that subtraction cancels up to ~30 of them.
pub(crate) fn erfc_f64_accurate(x: f64) -> Option<f64> {
  use astro_float::RoundingMode;
  with_thread_consts(|cc| {
    let z = crate::functions::math_ast::numerical::bigfloat_from_f64(x, 160);
    let r = bigfloat_erfc(&z, 160, RoundingMode::ToEven, cc);
    bigfloat_to_f64_approx(&r)
  })
}

/// The residual `erf(y) - target` (or `erfc(y) - target` when `complement`)
/// worked out at 160 bits and rounded once, so a final Newton step for
/// InverseErf/InverseErfc lands on the correctly rounded root.
pub(crate) fn erf_residual_f64(
  complement: bool,
  y: f64,
  target: f64,
) -> Option<f64> {
  use astro_float::RoundingMode;
  let rm = RoundingMode::ToEven;
  with_thread_consts(|cc| {
    let z = bigfloat_from_f64(y, 160);
    let v = if complement {
      bigfloat_erfc(&z, 160, rm, cc)
    } else {
      bigfloat_erf(&z, 160, rm, cc)
    };
    let r = v.sub(&bigfloat_from_f64(target, 160), 160, rm);
    bigfloat_to_f64_approx(&r)
  })
}

/// Machine `Erfi[x]`, rounded from the arbitrary-precision series (whose
/// terms all have one sign), with 75 guard bits.
pub(crate) fn erfi_f64_accurate(x: f64) -> Option<f64> {
  use astro_float::RoundingMode;
  with_thread_consts(|cc| {
    let z = bigfloat_from_f64(x, 128);
    let r = bigfloat_erfi(&z, 128, RoundingMode::ToEven, cc);
    bigfloat_to_f64_approx(&r)
  })
}

/// Compute erfi(x) with arbitrary precision.
/// erfi(x) = (2/sqrt(pi)) * sum_{n=0}^{inf} x^(2n+1) / (n! * (2n+1))
/// Unlike erf, the terms do NOT alternate in sign.
fn bigfloat_erfi(
  x: &astro_float::BigFloat,
  bits: usize,
  rm: astro_float::RoundingMode,
  cc: &mut astro_float::Consts,
) -> astro_float::BigFloat {
  use astro_float::BigFloat;

  if x.is_zero() {
    return BigFloat::from_i32(0, bits);
  }

  // erfi is odd: erfi(-x) = -erfi(x)
  let is_negative = x.is_negative();
  let x_abs = x.abs();

  let work_bits = bits + 64;

  // Taylor series: term_0 = x, term_n = term_{n-1} * x^2 / n
  // contribution_n = term_n / (2n+1), all terms positive (no alternating sign)
  let x2 = x_abs.mul(&x_abs, work_bits, rm);
  let mut term = x_abs.clone();
  let mut sum = x_abs.clone();

  // The terms grow until n ≈ x², so the cap scales with x² as well.
  let x_f64 = bigfloat_to_f64_approx(&x_abs).unwrap_or(0.0);
  let max_iterations = work_bits * 2 + 100 + (4.0 * x_f64 * x_f64) as usize;
  for n in 1..max_iterations {
    term = term.mul(&x2, work_bits, rm);
    let n_bf = BigFloat::from_i32(n as i32, work_bits);
    term = term.div(&n_bf, work_bits, rm);

    let denom = BigFloat::from_i32((2 * n + 1) as i32, work_bits);
    let contribution = term.div(&denom, work_bits, rm);

    sum = sum.add(&contribution, work_bits, rm);

    if contribution.is_zero() {
      break;
    }
    if let (Some(c_exp), Some(s_exp)) =
      (contribution.exponent(), sum.exponent())
      && s_exp - c_exp > (work_bits as i32)
    {
      break;
    }
  }

  // Multiply by 2/sqrt(π), round to final precision
  let two = BigFloat::from_i32(2, work_bits);
  let pi = cc.pi(work_bits, rm);
  let sqrt_pi = pi.sqrt(work_bits, rm);
  let factor = two.div(&sqrt_pi, work_bits, rm);
  let result = sum.mul(&factor, bits, rm);

  if is_negative { result.neg() } else { result }
}

/// `ExpIntegralE[ν, z]` and `Gamma[a, z]` for real or complex arguments and
/// `LogIntegral[x]` for real ones, as (re, im). Gamma with one argument is the Gamma function,
/// which `expr_to_bigfloat` handles before reaching here.
fn exp_integral_family_bigfloat(
  name: &str,
  args: &[Expr],
  bits: usize,
  rm: astro_float::RoundingMode,
  cc: &mut astro_float::Consts,
) -> Result<(astro_float::BigFloat, astro_float::BigFloat), InterpreterError> {
  use crate::functions::math_ast as m;
  let fail = || {
    InterpreterError::EvaluationError(format!(
      "N: cannot evaluate {name}[...] to arbitrary precision"
    ))
  };
  match (name, args) {
    ("ExpIntegralE" | "Gamma", [a, z]) => {
      let (a_re, a_im) = expr_to_complex_bigfloat(a, bits, rm, cc)?;
      let (z_re, z_im) = expr_to_complex_bigfloat(z, bits, rm, cc)?;
      let a = super::complex_bigfloat::Cbf::new(a_re, a_im);
      let z = super::complex_bigfloat::Cbf::new(z_re, z_im);
      let value = if name == "Gamma" {
        m::upper_incomplete_gamma_complex(&a, &z, bits, cc)
      } else {
        m::exp_integral_e_complex(&a, &z, bits, cc)
      };
      value
        .filter(super::complex_bigfloat::Cbf::is_finite)
        .map(|v| (v.re, v.im))
        .ok_or_else(fail)
    }
    ("PolyLog", [Expr::Integer(n), x]) if (2..=200).contains(n) => {
      let x = expr_to_bigfloat(x, bits, rm, cc)?;
      crate::functions::math_ast::polylog::polylog_integer_real_bigfloat(
        *n as usize,
        &x,
        bits,
        rm,
        cc,
      )
      .ok_or_else(fail)
    }
    ("LogIntegral", [x]) => {
      let x = expr_to_bigfloat(x, bits, rm, cc)?;
      if x.is_positive() {
        let v = m::log_integral_bigfloat(&x, bits, rm, cc).ok_or_else(fail)?;
        return Ok((v, astro_float::BigFloat::from_i32(0, bits)));
      }
      if x.is_zero() {
        return Err(fail());
      }
      // li(x) = Ei(ln|x| + iπ) for x < 0.
      let t = x.abs().ln_fast(bits + 128, rm, cc);
      let pi = cc.pi(bits + 128, rm);
      Ok(complex_exp_integral_ei(&t, &pi, bits, rm, cc))
    }
    _ => Err(fail()),
  }
}

/// Compute the complex exponential integral Ei(z) using BigFloat arithmetic.
/// For complex z = a + bi: Ei(z) = γ + Log(z) + Σ_{n=1}^{∞} z^n / (n * n!)
/// where γ is the Euler-Mascheroni constant and Log is the complex logarithm.
pub(crate) fn complex_exp_integral_ei(
  a: &astro_float::BigFloat,
  b: &astro_float::BigFloat,
  bits: usize,
  rm: astro_float::RoundingMode,
  cc: &mut astro_float::Consts,
) -> (astro_float::BigFloat, astro_float::BigFloat) {
  use astro_float::BigFloat;

  // Use many extra guard bits to ensure the rounding to `bits` is correct
  let work_bits = bits + 256;

  // γ (Euler-Mascheroni constant) - purely real
  let euler_gamma = compute_euler_gamma(work_bits, rm, cc);

  // Complex Log(z) = ln|z| + i*arg(z)
  // |z| = sqrt(a^2 + b^2), arg(z) = atan2(b, a)
  let abs_sq =
    a.mul(a, work_bits, rm)
      .add(&b.mul(b, work_bits, rm), work_bits, rm);
  let abs_z = abs_sq.sqrt(work_bits, rm);
  let ln_abs_z = abs_z.ln_fast(work_bits, rm, cc);
  // atan2(b, a) via atan and quadrant adjustment
  let arg_z = {
    let zero = BigFloat::from_i32(0, work_bits);
    let pi = cc.pi(work_bits, rm);
    if !a.is_zero() {
      let ratio = b.div(a, work_bits, rm);
      let atan_val = ratio.atan(work_bits, rm, cc);
      if a.is_positive() {
        atan_val
      } else if b.is_negative() {
        atan_val.sub(&pi, work_bits, rm)
      } else {
        atan_val.add(&pi, work_bits, rm)
      }
    } else if b.is_positive() {
      pi.div(&BigFloat::from_i32(2, work_bits), work_bits, rm)
    } else if b.is_negative() {
      pi.div(&BigFloat::from_i32(2, work_bits), work_bits, rm)
        .neg()
    } else {
      zero
    }
  };

  // Start sum: γ + ln|z| for real part, arg(z) for imaginary part
  let mut sum_re = euler_gamma.add(&ln_abs_z, work_bits, rm);
  let mut sum_im = arg_z;

  // Power series: Σ_{n=1}^{∞} z^n / (n * n!)
  // Track z^n as (pow_re, pow_im), start with z^1 = (a, b)
  let mut pow_re = a.clone();
  let mut pow_im = b.clone();
  let mut factorial = BigFloat::from_i32(1, work_bits); // n!

  let max_iterations = bits * 2 + 100;
  for n in 1..max_iterations {
    let n_bf = BigFloat::from_i32(n as i32, work_bits);
    if n > 1 {
      // z^n = z^(n-1) * z
      let new_re = pow_re.mul(a, work_bits, rm).sub(
        &pow_im.mul(b, work_bits, rm),
        work_bits,
        rm,
      );
      let new_im = pow_re.mul(b, work_bits, rm).add(
        &pow_im.mul(a, work_bits, rm),
        work_bits,
        rm,
      );
      pow_re = new_re;
      pow_im = new_im;
      factorial = factorial.mul(&n_bf, work_bits, rm);
    }
    // term = z^n / (n * n!)
    let denom = n_bf.mul(&factorial, work_bits, rm);
    let term_re = pow_re.div(&denom, work_bits, rm);
    let term_im = pow_im.div(&denom, work_bits, rm);

    sum_re = sum_re.add(&term_re, work_bits, rm);
    sum_im = sum_im.add(&term_im, work_bits, rm);

    // Check convergence
    let term_abs_sq = term_re.mul(&term_re, work_bits, rm).add(
      &term_im.mul(&term_im, work_bits, rm),
      work_bits,
      rm,
    );
    if term_abs_sq.is_zero() {
      break;
    }
    let sum_abs_sq = sum_re.mul(&sum_re, work_bits, rm).add(
      &sum_im.mul(&sum_im, work_bits, rm),
      work_bits,
      rm,
    );
    if let (Some(t_exp), Some(s_exp)) =
      (term_abs_sq.exponent(), sum_abs_sq.exponent())
    {
      // Compare squared magnitudes, so convergence is 2x the bit threshold
      if s_exp - t_exp > (2 * work_bits as i32) {
        break;
      }
    }
  }

  // Perform final addition at target `bits` precision to truncate mantissa
  let zero = BigFloat::from_i32(0, bits);
  let result_re = sum_re.add(&zero, bits, rm);
  let result_im = sum_im.add(&zero, bits, rm);

  (result_re, result_im)
}

/// `floor(x · 2^frac_bits)` of a BigFloat, exactly.
fn bigfloat_to_fixed(
  x: &astro_float::BigFloat,
  frac_bits: usize,
) -> num_bigint::BigInt {
  use num_bigint::{BigInt, BigUint, Sign};
  let Some((words, _, sign, exp, _)) = x.as_raw_parts() else {
    return BigInt::from(0);
  };
  let mut mantissa = BigUint::from(0u8);
  for &word in words.iter().rev() {
    mantissa = (mantissa << astro_float::Word::BITS) | BigUint::from(word);
  }
  let shift = exp as i64
    - (words.len() * astro_float::Word::BITS as usize) as i64
    + frac_bits as i64;
  let scaled = if shift >= 0 {
    mantissa << shift as usize
  } else {
    mantissa >> (-shift) as usize
  };
  let sign = if sign == astro_float::Sign::Neg {
    Sign::Minus
  } else {
    Sign::Plus
  };
  BigInt::from_biguint(sign, scaled)
}

/// The BigFloat `n · 2^-frac_bits` rounded to `bits` bits.
fn fixed_to_bigfloat(
  n: &num_bigint::BigInt,
  frac_bits: usize,
  bits: usize,
  rm: astro_float::RoundingMode,
) -> astro_float::BigFloat {
  use astro_float::BigFloat;
  use num_bigint::Sign;
  let (sign, magnitude) = n.clone().into_parts();
  if sign == Sign::NoSign {
    return BigFloat::from_i32(0, bits);
  }
  const WORD_BYTES: usize = (astro_float::Word::BITS / 8) as usize;
  // Left-align the integer in whole words so the mantissa's top bit is set.
  let len = magnitude.bits() as usize;
  let total = len.div_ceil(astro_float::Word::BITS as usize)
    * astro_float::Word::BITS as usize;
  let bytes = (magnitude << (total - len)).to_bytes_le();
  let words: Vec<astro_float::Word> = bytes
    .chunks(WORD_BYTES)
    .map(|chunk| {
      let mut buf = [0u8; WORD_BYTES];
      buf[..chunk.len()].copy_from_slice(chunk);
      astro_float::Word::from_le_bytes(buf)
    })
    .collect();
  let sign = if sign == Sign::Minus {
    astro_float::Sign::Neg
  } else {
    astro_float::Sign::Pos
  };
  let exact = BigFloat::from_words(
    &words,
    sign,
    (len as i64 - frac_bits as i64) as astro_float::Exponent,
  );
  exact.add(&BigFloat::from_i32(0, bits), bits, rm)
}

/// The Euler–Mascheroni constant γ to `bits` bits: from a 105-digit literal
/// up to 340 bits, beyond that by Brent and McMillan's algorithm B1,
/// γ = U/V with U = Σ A_k, V = Σ B_k, B_k = B_{k−1} n²/k²,
/// A_k = (A_{k−1} n²/k + B_k)/k, A_0 = −ln n — whose error is O(e^{−4n}).
pub(crate) fn compute_euler_gamma(
  bits: usize,
  rm: astro_float::RoundingMode,
  cc: &mut astro_float::Consts,
) -> astro_float::BigFloat {
  use astro_float::BigFloat;

  if bits <= 340 {
    let gamma_str = "0.5772156649015328606065120900824024310421593359399235988057672348848677267776646709369470632917467495";
    return BigFloat::parse(gamma_str, astro_float::Radix::Dec, bits, rm, cc);
  }
  thread_local! {
    static CACHE: std::cell::RefCell<std::collections::HashMap<usize, BigFloat>> =
      std::cell::RefCell::new(std::collections::HashMap::new());
  }
  if let Some(v) = CACHE.with(|c| c.borrow().get(&bits).cloned()) {
    return v;
  }
  // Every term is a rational multiple of the previous one, so the series
  // runs in fixed point on integers (`w` fractional bits): a multiplication
  // and a division by machine integers per term instead of full-precision
  // BigFloat divisions.
  use num_traits::Zero;
  let w = bits + 64;
  let n = (bits as f64 * std::f64::consts::LN_2 / 4.0).ceil() as u64 + 2;
  let n2 = n * n;
  let mut a =
    -bigfloat_to_fixed(&BigFloat::from_u64(n, w).ln_fast(w, rm, cc), w);
  let mut b = num_bigint::BigInt::from(1) << w;
  let mut u = a.clone();
  let mut v = b.clone();
  for k in 1u64.. {
    let k2 = k * k;
    b = b * n2 / k2;
    a = (a * n2 / k + &b) / k;
    u += &a;
    v += &b;
    if k > n && a.is_zero() && b.is_zero() {
      break;
    }
  }
  let gamma = fixed_to_bigfloat(&((u << w) / v), w, bits, rm);
  CACHE.with(|c| c.borrow_mut().insert(bits, gamma.clone()));
  gamma
}

/// Catalan's constant G to `bits` bits: a 105-digit literal up to 340 bits,
/// beyond that Ramanujan's series
/// G = π/8 ln(2 + √3) + 3/8 Σ_{k≥0} 1/((2k+1)² C(2k, k)), two bits a term.
fn compute_catalan(
  bits: usize,
  rm: astro_float::RoundingMode,
  cc: &mut astro_float::Consts,
) -> astro_float::BigFloat {
  use astro_float::BigFloat;

  if bits <= 340 {
    // Catalan's constant G (OEIS A006752, ~105 digits)
    let catalan_str = "0.91596559417721901505460351493238411077414937428167213426649811962176301977625476947935651292611510624857";
    return BigFloat::parse(catalan_str, astro_float::Radix::Dec, bits, rm, cc);
  }
  let w = bits + 64;
  let mut central = BigFloat::from_i32(1, w); // C(2k, k)
  let mut sum = BigFloat::from_i32(0, w);
  for k in 0u64.. {
    let odd = BigFloat::from_u64(2 * k + 1, w);
    let term = central.mul(&odd.mul(&odd, w, rm), w, rm).reciprocal(w, rm);
    sum = sum.add(&term, w, rm);
    if term.exponent().unwrap_or(0) < sum.exponent().unwrap_or(0) - w as i32 {
      break;
    }
    // C(2k+2, k+1) = C(2k, k) · 2(2k+1)/(k+1)
    central = central
      .mul(&BigFloat::from_u64(2 * (2 * k + 1), w), w, rm)
      .div(&BigFloat::from_u64(k + 1, w), w, rm);
  }
  let three = BigFloat::from_i32(3, w);
  let eight = BigFloat::from_i32(8, w);
  let log_term = three
    .sqrt(w, rm)
    .add(&BigFloat::from_i32(2, w), w, rm)
    .ln_fast(w, rm, cc);
  cc.pi(w, rm)
    .mul(&log_term, w, rm)
    .add(&three.mul(&sum, w, rm), w, rm)
    .div(&eight, bits, rm)
}

/// The Glaisher–Kinkelin constant A to `bits` bits: a 102-digit literal up
/// to 330 bits, beyond that ln A = (γ + ln 2π)/12 − ζ′(2)/(2π²), with
/// ζ′(2) = −Σ ln k/k² summed directly below N and by Euler–Maclaurin above,
/// where f = ln x/x² has f⁽ᵐ⁾(x) = (−1)ᵐ (m+1)! x^(−m−2) (ln x − H_{m+1} + 1).
fn compute_glaisher(
  bits: usize,
  rm: astro_float::RoundingMode,
  cc: &mut astro_float::Consts,
) -> astro_float::BigFloat {
  use astro_float::BigFloat;

  if bits <= 330 {
    // Glaisher–Kinkelin constant A (OEIS A074962, ~102 digits).
    let glaisher_str = "1.28242712910062263687534256886979172776768892732500119206374002174040630883966455201507550549353290381";
    return BigFloat::parse(
      glaisher_str,
      astro_float::Radix::Dec,
      bits,
      rm,
      cc,
    );
  }
  let w = bits + 64;
  let one = BigFloat::from_i32(1, w);
  // The Euler–Maclaurin terms shrink like (2j)!/(2πN)^(2j) until j ≈ πN.
  let n = (w as f64 * std::f64::consts::LN_2 / (2.0 * std::f64::consts::PI))
    .ceil() as u64
    + 2;
  // −ζ′(2) = Σ_{k=2}^{N−1} ln k/k² + Σ_{k≥N} f(k).
  let mut sum = BigFloat::from_i32(0, w);
  for k in 2..n {
    let k_bf = BigFloat::from_u64(k, w);
    sum = sum.add(
      &k_bf.ln_fast(w, rm, cc).div(&k_bf.mul(&k_bf, w, rm), w, rm),
      w,
      rm,
    );
  }
  let n_bf = BigFloat::from_u64(n, w);
  let ln_n = n_bf.ln_fast(w, rm, cc);
  let n2 = n_bf.mul(&n_bf, w, rm);
  // ∫_N^∞ f = (ln N + 1)/N, plus f(N)/2.
  sum = sum
    .add(&ln_n.add(&one, w, rm).div(&n_bf, w, rm), w, rm)
    .add(&ln_n.div(&n2.add(&n2, w, rm), w, rm), w, rm);
  // − Σ_j B₂ⱼ/(2j)! f⁽²ʲ⁻¹⁾(N) = Σ_j B₂ⱼ N^(−2j−1) (ln N − H₂ⱼ + 1).
  let mut harmonic = BigFloat::from_i32(0, w); // H_{2j}
  let mut n_pow = n_bf.clone(); // N^(2j+1)
  for j in 1usize.. {
    let two_j = (2 * j) as u64;
    harmonic = harmonic
      .add(&one.div(&BigFloat::from_u64(two_j - 1, w), w, rm), w, rm)
      .add(&one.div(&BigFloat::from_u64(two_j, w), w, rm), w, rm);
    n_pow = n_pow.mul(&n2, w, rm);
    let b2j = bernoulli_over_index(j, w, rm, cc).mul(
      &BigFloat::from_u64(two_j, w),
      w,
      rm,
    );
    let term = b2j
      .mul(&ln_n.sub(&harmonic, w, rm).add(&one, w, rm), w, rm)
      .div(&n_pow, w, rm);
    sum = sum.add(&term, w, rm);
    if term.is_zero()
      || term.exponent().unwrap_or(0) < sum.exponent().unwrap_or(0) - w as i32
    {
      break;
    }
  }
  let zeta_prime_2 = sum.neg();
  let pi = cc.pi(w, rm);
  let two_pi = pi.add(&pi, w, rm);
  let gamma = compute_euler_gamma(w, rm, cc);
  let ln_a = gamma
    .add(&two_pi.ln_fast(w, rm, cc), w, rm)
    .div(&BigFloat::from_i32(12, w), w, rm)
    .sub(&zeta_prime_2.div(&two_pi.mul(&pi, w, rm), w, rm), w, rm);
  ln_a.exp_fast(bits, rm, cc)
}

/// Khinchin's constant K₀ to `bits` bits: a 102-digit literal up to 330 bits,
/// beyond that ln K₀ · ln 2 = Σ_{n≥1} ζ(2n, 2)/n · A_n with
/// A_n = Σ_{k=1}^{2n−1} (−1)^(k+1)/k. Since Σ_{n≥1} A_n x^(2n)/n =
/// −ln(1 − x) ln(1 + x), the terms k < N of ζ(2n, 2) sum in closed form
/// (Bailey, Borwein and Crandall):
/// ln K₀ · ln 2 = −Σ_{k=2}^{N−1} ln(1 − 1/k) ln(1 + 1/k) + Σ_{n≥1} ζ(2n, N)/n · A_n,
/// where ζ(2n, N) shrinks like N^(−2n), so it needs only about
/// bits/(2 log₂ N) terms, each to correspondingly fewer bits. N stays above
/// the Euler–Maclaurin shift of [`hurwitz_zeta_bigfloat`], so no ζ(2n, N)
/// sums any terms directly.
fn compute_khinchin(
  bits: usize,
  rm: astro_float::RoundingMode,
  cc: &mut astro_float::Consts,
) -> astro_float::BigFloat {
  use astro_float::BigFloat;

  if bits <= 330 {
    // Khinchin's constant K_0 (OEIS A002210, ~102 digits).
    let khinchin_str = "2.68545200106530644530971483548179569382038229399446295305115234555721885953715200280114117493184769799";
    return BigFloat::parse(
      khinchin_str,
      astro_float::Radix::Dec,
      bits,
      rm,
      cc,
    );
  }
  let w = bits + 64;
  let one = BigFloat::from_i32(1, w);
  let shift = (w / 4).max(64) as u64;
  let shift_bf = BigFloat::from_u64(shift, w);
  let log2_shift = (shift as f64).log2();
  // ln k for k ≤ N: only a prime needs a logarithm, a composite k = p·m
  // adds up ln p + ln m.
  let mut ln_table: Vec<BigFloat> = vec![BigFloat::from_i32(0, w); 2];
  for k in 2..=shift {
    let factor = (2..=k).take_while(|p| p * p <= k).find(|p| k % p == 0);
    let ln_k = match factor {
      Some(p) => ln_table[p as usize].add(&ln_table[(k / p) as usize], w, rm),
      None => BigFloat::from_u64(k, w).ln_fast(w, rm, cc),
    };
    ln_table.push(ln_k);
  }
  // −Σ_{k=2}^{N−1} ln(1 − 1/k) ln(1 + 1/k), from ln(k − 1), ln k, ln(k + 1).
  let mut sum = BigFloat::from_i32(0, w);
  for k in 2..shift as usize {
    let product = ln_table[k].sub(&ln_table[k - 1], w, rm).mul(
      &ln_table[k + 1].sub(&ln_table[k], w, rm),
      w,
      rm,
    );
    sum = sum.add(&product, w, rm);
  }
  let mut alternating = BigFloat::from_i32(0, w); // A_n
  for n in 1u64.. {
    let k_odd = BigFloat::from_u64(2 * n - 1, w);
    if n > 1 {
      alternating = alternating.sub(
        &one.div(&BigFloat::from_u64(2 * n - 2, w), w, rm),
        w,
        rm,
      );
    }
    alternating = alternating.add(&one.div(&k_odd, w, rm), w, rm);
    let s = BigFloat::from_u64(2 * n, w);
    // ζ(2n, N) ≈ N^(−2n) only has to reach the 2^(−w) of the sum.
    let term_bits =
      (w as f64 - 2.0 * n as f64 * log2_shift).max(0.0) as usize + 64;
    let Some(zeta_tail) =
      hurwitz_zeta_bigfloat(&s, &shift_bf, false, term_bits, rm, cc)
    else {
      break;
    };
    let term =
      zeta_tail
        .mul(&alternating, w, rm)
        .div(&BigFloat::from_u64(n, w), w, rm);
    sum = sum.add(&term, w, rm);
    if term.exponent().unwrap_or(0) < sum.exponent().unwrap_or(0) - w as i32 {
      break;
    }
  }
  sum.div(&cc.ln_2(w, rm), w, rm).exp_fast(bits, rm, cc)
}

/// The decimal expansion of the base-b Champernowne constant — the digits
/// of 1, 2, 3, … concatenated after the radix point in base b — truncated
/// to `decimal_digits` decimal places, as a "0.ddd…" string. Computed
/// exactly: enough base-b digits accumulate into a big integer M so that
/// M/b^K determines the requested decimal digits, then long-divided.
fn champernowne_decimal_digits(base: i128, decimal_digits: usize) -> String {
  let k_needed = ((decimal_digits as f64 + 2.0) * std::f64::consts::LN_10
    / (base as f64).ln())
  .ceil() as usize
    + 2;
  let big_base = BigInt::from(base);
  let mut m = BigInt::from(0);
  let mut count = 0usize;
  let mut n: i128 = 1;
  'outer: loop {
    let mut digits = Vec::new();
    let mut v = n;
    while v > 0 {
      digits.push(v % base);
      v /= base;
    }
    for &d in digits.iter().rev() {
      m = &m * &big_base + BigInt::from(d);
      count += 1;
      if count >= k_needed {
        break 'outer;
      }
    }
    n += 1;
  }
  let ten_p = BigInt::from(10).pow(decimal_digits as u32);
  let b_k = big_base.pow(count as u32);
  let d = (&m * &ten_p) / &b_k;
  let s = d.to_string();
  format!(
    "0.{}{}",
    "0".repeat(decimal_digits.saturating_sub(s.len())),
    s
  )
}

/// The machine-precision value of ChampernowneNumber[base].
pub(crate) fn champernowne_f64(base: i128) -> f64 {
  champernowne_decimal_digits(base, 20).parse().unwrap_or(0.0)
}

fn compute_champernowne(
  base: i128,
  bits: usize,
  rm: astro_float::RoundingMode,
  cc: &mut astro_float::Consts,
) -> astro_float::BigFloat {
  use astro_float::BigFloat;
  // Generous guard digits: the parsed decimal string must exceed the
  // BigFloat's internal precision comfortably, like the ~105-digit
  // hardcoded constant strings, or the displayed digit tail diverges from
  // wolframscript.
  let decimal_digits =
    (bits as f64 * std::f64::consts::LOG10_2).ceil() as usize + 20;
  let s = champernowne_decimal_digits(base, decimal_digits);
  BigFloat::parse(&s, astro_float::Radix::Dec, bits, rm, cc)
}

/// ListFourierSequenceTransform[{u1, …, un}, ω(, k), FourierParameters ->
/// {a, b}] — discrete-time Fourier transform
/// |b/(2 Pi)|^((1 - a)/2) Sum[u_r E^(-I b (r + k - 1) ω), {r, n}], with
/// {a, b} = {1, 1} and k = 0 by default.
pub fn list_fourier_sequence_transform_ast(
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  let unevaluated_result =
    || Ok(unevaluated("ListFourierSequenceTransform", args));
  let split = args
    .iter()
    .position(|a| matches!(a, Expr::Rule { .. }))
    .unwrap_or(args.len());
  let (positional, opts) = args.split_at(split);
  if positional.len() != 2 && positional.len() != 3 {
    return unevaluated_result();
  }
  let (mut a, mut b) = (Expr::Integer(1), Expr::Integer(1));
  for opt in opts {
    match crate::functions::expr_form::rule_parts(opt) {
      Some((Expr::Identifier(n), Expr::List(ab), _))
        if n == "FourierParameters" && ab.len() == 2 =>
      {
        a = ab[0].clone();
        b = ab[1].clone();
      }
      _ => return unevaluated_result(),
    }
  }
  // ListFourierSequenceTransform[list, ω, n0]: list starts at index n0.
  let shift: i128 = match positional.get(2) {
    None => 0,
    Some(Expr::Integer(n)) => *n,
    Some(_) => return unevaluated_result(),
  };

  let Expr::List(list) = &positional[0] else {
    return unevaluated_result();
  };

  if list.is_empty() {
    return Ok(Expr::List(vec![].into()));
  }

  let omega = &positional[1];
  let default_parameters =
    matches!((&a, &b), (Expr::Integer(1), Expr::Integer(1)));

  // Sum[u_k E^(-I b ω k)]
  use crate::evaluator::evaluate_expr_to_expr;

  let mut terms: Vec<Expr> = Vec::new();
  for (k, coeff) in list.iter().enumerate() {
    if matches!(coeff, Expr::Integer(0)) {
      continue;
    }
    let k = k as i128 + shift;

    if k == 0 {
      terms.push(coeff.clone());
    } else {
      let exponent = times(vec![
        Expr::Integer(-k),
        id_expr("I"),
        b.clone(),
        omega.clone(),
      ]);
      terms.push(times2(coeff.clone(), pow2(id_expr("E"), exponent)));
    }
  }

  if terms.is_empty() {
    return Ok(Expr::Integer(0));
  }

  let mut sum = if terms.len() == 1 {
    terms.pop().unwrap()
  } else {
    plus(terms)
  };
  if !default_parameters {
    // |b/(2 Pi)|^((1 - a)/2)
    let scale = pow2(
      call1(
        "Abs",
        times2(
          b.clone(),
          pow2(times2(Expr::Integer(2), id_expr("Pi")), Expr::Integer(-1)),
        ),
      ),
      times2(
        plus(vec![Expr::Integer(1), times2(Expr::Integer(-1), a)]),
        make_rational(1, 2),
      ),
    );
    sum = times2(scale, evaluate_expr_to_expr(&sum)?);
  }

  evaluate_expr_to_expr(&sum)
}

/// FourierSequenceTransform[f, n, omega] — discrete-time Fourier transform of a
/// sequence with finite support, `Sum[f E^(-I b n omega), n]` scaled by
/// `Sqrt[Abs[b]/(2 Pi)^(1 - a)]` for `FourierParameters -> {a, b}` (the
/// kernel ListFourierSequenceTransform uses too: `KroneckerDelta[n - 2]`
/// transforms to `E^((-2*I)*w)`), over a common denominator as wolframscript
/// prints it. Sequences whose support is not finite stay unevaluated.
pub fn fourier_sequence_transform_ast(
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  use crate::evaluator::evaluate_expr_to_expr;
  use crate::syntax::substitute_variable;

  let unevaluated_result = || Ok(unevaluated("FourierSequenceTransform", args));
  if args.len() < 3 {
    return unevaluated_result();
  }
  let Expr::Identifier(var) = &args[1] else {
    return unevaluated_result();
  };
  let Ok((a, b)) = parse_fourier_parameters(&args[3..]) else {
    return unevaluated_result();
  };
  let (a, b) = if args.len() > 3 { (a, b) } else { (1.0, 1.0) };
  if a.fract() != 0.0 || b.fract() != 0.0 || b == 0.0 {
    return unevaluated_result();
  }
  let (a, b) = (a as i128, b as i128);
  // Sqrt[Abs[b]/(2 Pi)^(1 - a)]
  let scaled = |sum: Expr| {
    if a == 1 && b.abs() == 1 {
      return sum;
    }
    let scale = pow2(
      times2(
        Expr::Integer(b.abs()),
        pow2(
          times2(Expr::Integer(2), id_expr("Pi")),
          Expr::Integer(a - 1),
        ),
      ),
      make_rational(1, 2),
    );
    times2(scale, sum)
  };
  if let Some((place, value)) = symbolic_impulse(&args[0], var) {
    let exponent = times(vec![
      Expr::Integer(-b),
      place,
      id_expr("I"),
      args[2].clone(),
    ]);
    return evaluate_expr_to_expr(&scaled(times2(
      value,
      pow2(id_expr("E"), exponent),
    )));
  }

  // Probe a window of integers: the support must lie well inside it.
  const RADIUS: i128 = 64;
  const MARGIN: i128 = 16;
  let mut values: Vec<(i128, Expr)> = Vec::new();
  for k in -RADIUS..=RADIUS {
    let v = evaluate_expr_to_expr(&substitute_variable(
      &args[0],
      var,
      &Expr::Integer(k),
    ))?;
    if matches!(v, Expr::Integer(0)) {
      continue;
    }
    if k.abs() > RADIUS - MARGIN {
      return unevaluated_result();
    }
    values.push((k, v));
  }

  let omega = &args[2];
  let terms: Vec<Expr> = values
    .into_iter()
    .map(|(k, v)| {
      let exponent =
        times(vec![Expr::Integer(-b * k), id_expr("I"), omega.clone()]);
      times2(v, pow2(id_expr("E"), exponent))
    })
    .collect();
  if terms.is_empty() {
    return Ok(Expr::Integer(0));
  }
  let mut sum = if terms.len() == 1 {
    terms.into_iter().next().unwrap()
  } else {
    crate::functions::polynomial_ast::together_ast(&[evaluate_expr_to_expr(
      &plus(terms),
    )?])?
  };
  sum = scaled(sum);
  evaluate_expr_to_expr(&sum)
}

/// The symbolic place of the only impulse of `f`, a product with
/// `KroneckerDelta[c n - a]`, and the value of the other factors there.
fn symbolic_impulse(f: &Expr, var: &str) -> Option<(Expr, Expr)> {
  let factors =
    crate::functions::polynomial_ast::collect_multiplicative_factors(f);
  let (at, offset, slope) = factors.iter().enumerate().find_map(|(i, f)| {
    let Expr::FunctionCall { name, args } = f else {
      return None;
    };
    let [argument] = &args[..] else {
      return None;
    };
    (name == "KroneckerDelta").then_some(())?;
    let (slope, offset) =
      crate::functions::symbolic_sums::linear(argument, var)?;
    (matches!(slope, Expr::Integer(c) if c != 0)
      && crate::evaluator::has_free_symbols(&offset)
      && !crate::functions::predicate_ast::is_numeric_q(&offset))
    .then_some((i, offset, slope))
  })?;
  let eval = |e: Expr| crate::evaluator::evaluate_expr_to_expr(&e).ok();
  let place = eval(neg(div2(offset, slope)))?;
  let rest: Vec<Expr> = factors
    .iter()
    .enumerate()
    .filter(|(i, _)| *i != at)
    .map(|(_, f)| crate::syntax::substitute_variable(f, var, &place))
    .collect();
  let value = eval(times(rest))?;
  Some((place, value))
}

/// The defining expression of a window function at `x`, built symbolically
/// so the evaluator's exact trig tables can fold it: `CosineWindow[1/4]`
/// becomes `Cos[Pi/4]` → `1/Sqrt[2]` and `LanczosWindow[1/4]` becomes
/// `Sinc[Pi/2]` → `2/Pi`, instead of being rounded back from a float.
fn window_expr(name: &str, x: &Expr) -> Option<Expr> {
  // `k Pi x`, the argument of the trigonometric terms.
  let pi_x = |k: i128| times(vec![Expr::Integer(k), id_expr("Pi"), x.clone()]);
  // Σ aₖ Cos[2πkx], the cosine-sum windows' common shape.
  let cosine_sum = |numerators: &[i128], denom: i128| {
    let terms: Vec<Expr> = numerators
      .iter()
      .enumerate()
      .map(|(k, &n)| {
        let coeff = make_rational(n, denom);
        if k == 0 {
          coeff
        } else {
          times(vec![coeff, call1("Cos", pi_x(2 * k as i128))])
        }
      })
      .collect();
    plus(terms)
  };
  // 1 - 4x², the parabolic windows' common shape.
  let parabola = || {
    plus(vec![
      Expr::Integer(1),
      times(vec![Expr::Integer(-4), pow(x.clone(), Expr::Integer(2))]),
    ])
  };
  Some(match name {
    "HammingWindow" => cosine_sum(&[25, 21], 46),
    "HannWindow" => cosine_sum(&[1, 1], 2),
    "BlackmanWindow" => cosine_sum(&[21, 25, 4], 50),
    "ExactBlackmanWindow" => cosine_sum(&[7938, 9240, 1430], 18608),
    "DirichletWindow" => Expr::Integer(1),
    "BartlettWindow" => plus(vec![
      Expr::Integer(1),
      times(vec![Expr::Integer(-2), call1("Abs", x.clone())]),
    ]),
    "WelchWindow" => parabola(),
    "ConnesWindow" => pow(parabola(), Expr::Integer(2)),
    "CosineWindow" => call1("Cos", pi_x(1)),
    "LanczosWindow" => call1("Sinc", pi_x(2)),
    _ => return None,
  })
}

/// Generic window function evaluator.
/// All window functions are defined on [-1/2, 1/2] and return 0 outside.
/// Machine reals evaluate in floating point; every other numeric argument
/// goes through the symbolic form, so exact input gives exact output.
pub fn window_function_ast(
  name: &str,
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  if args.len() != 1 {
    return Ok(unevaluated(name, args));
  }

  let Some(x) = try_eval_to_f64(&args[0]) else {
    return Ok(unevaluated(name, args));
  };
  let is_real = matches!(&args[0], Expr::Real(_));

  if x.abs() > 0.5 {
    return Ok(if is_real {
      Expr::Real(0.0)
    } else {
      Expr::Integer(0)
    });
  }

  if !is_real {
    return match window_expr(name, &args[0]) {
      Some(e) => {
        let coefficients: Option<(&[i128], i128)> = match name {
          "BlackmanWindow" => Some((&[21, 25, 4], 50)),
          "ExactBlackmanWindow" => Some((&[3969, 4620, 715], 9304)),
          _ => None,
        };
        let sum = crate::evaluator::evaluate_expr_to_expr(&e)?;
        match coefficients {
          Some((numerators, denominator)) => {
            cosine_sum_over_denominator(numerators, denominator, &args[0])
          }
          None => Ok(sum),
        }
      }
      None => Ok(unevaluated(name, args)),
    };
  }

  let pi = std::f64::consts::PI;
  let val = match name {
    "HammingWindow" => 25.0 / 46.0 + 21.0 / 46.0 * (2.0 * pi * x).cos(),
    "HannWindow" => f64::midpoint(1.0, (2.0 * pi * x).cos()),
    // Integer numerators summed and divided once at the end, like the
    // other cosine-sum windows: the 0.42 / 0.5 / 0.08 literals lose the
    // exact endpoints (BlackmanWindow[0.] came out 0.9999999999999999
    // and BlackmanWindow[0.5] came out -1.4*^-17).
    "BlackmanWindow" => {
      (21.0 + 25.0 * (2.0 * pi * x).cos() + 4.0 * (4.0 * pi * x).cos()) / 50.0
    }
    "DirichletWindow" => 1.0,
    "BartlettWindow" => 1.0 - 2.0 * x.abs(),
    "WelchWindow" => 1.0 - 4.0 * x * x,
    "CosineWindow" => (pi * x).cos(),
    "ConnesWindow" => {
      let t = 1.0 - 4.0 * x * x;
      t * t
    }
    "LanczosWindow" => {
      let arg = 2.0 * x;
      if arg.abs() < 1e-15 {
        1.0
      } else {
        (pi * arg).sin() / (pi * arg)
      }
    }
    // Blackman's exact coefficients {7938, 9240, 1430}/18608 — the
    // "exact" in the name is about these rationals replacing the rounded
    // 0.42 / 0.5 / 0.08 of BlackmanWindow.
    "ExactBlackmanWindow" => {
      (7938.0 + 9240.0 * (2.0 * pi * x).cos() + 1430.0 * (4.0 * pi * x).cos())
        / 18608.0
    }
    _ => {
      return Ok(unevaluated(name, args));
    }
  };

  Ok(Expr::Real(val))
}

/// TukeyWindow[x] / TukeyWindow[x, alpha] — Tukey (tapered-cosine) window.
/// Default alpha = 2/3. The window is 0 outside [-1/2, 1/2], a flat 1 for
/// |x| <= (1-alpha)/2, and a raised-cosine taper
/// (1 + Cos[Pi (2|x| - 1 + alpha)/alpha]) / 2 in between. Exact arguments are
/// evaluated symbolically (so Cos simplifies to wolframscript's radical forms,
/// e.g. TukeyWindow[1/4] -> (1 + 1/Sqrt[2])/2); Real arguments numericize.
pub fn tukey_window_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let unevaluated = || unevaluated("TukeyWindow", args);
  if args.is_empty() || args.len() > 2 {
    return Ok(unevaluated());
  }
  let x = &args[0];
  let alpha = args.get(1).cloned().unwrap_or_else(|| make_rational(2, 3));

  let (Some(xf), Some(af)) = (try_eval_to_f64(x), try_eval_to_f64(&alpha))
  else {
    return Ok(unevaluated());
  };

  fn contains_real(e: &Expr) -> bool {
    match e {
      Expr::Real(_) | Expr::BigFloat(_, _) => true,
      Expr::BinaryOp { left, right, .. } => {
        contains_real(left) || contains_real(right)
      }
      Expr::UnaryOp { operand, .. } => contains_real(operand),
      Expr::FunctionCall { args, .. } | Expr::List(args) => {
        args.iter().any(contains_real)
      }
      _ => false,
    }
  }
  let inexact = contains_real(x) || contains_real(&alpha);

  // (The constant pieces are exact unless both arguments are not.)
  let constant_inexact =
    contains_real(x) && (args.len() == 1 || contains_real(&alpha));

  let ax = xf.abs();
  // Outside the window.
  if ax > 0.5 {
    return Ok(if constant_inexact {
      Expr::Real(0.0)
    } else {
      Expr::Integer(0)
    });
  }
  // Flat top.
  if ax <= (1.0 - af) / 2.0 {
    return Ok(if constant_inexact {
      Expr::Real(1.0)
    } else {
      Expr::Integer(1)
    });
  }
  // Raised-cosine taper.
  if inexact {
    let theta = (2.0 * ax - 1.0 + af) / af;
    return Ok(Expr::Real(f64::midpoint(
      1.0,
      (std::f64::consts::PI * theta).cos(),
    )));
  }
  // Exact: build (1 + Cos[Pi (2 Abs[x] - 1 + alpha)/alpha]) / 2 and evaluate
  // symbolically so Cos simplifies (matching wolframscript's radical forms).
  let abs_x = call1("Abs", x.clone());
  let theta_num = plus(vec![
    times(vec![Expr::Integer(2), abs_x]),
    Expr::Integer(-1),
    alpha.clone(),
  ]);
  let theta = div2(theta_num, alpha);
  let cos = call("Cos", vec![times2(id_expr("Pi"), theta)]);
  crate::evaluator::evaluate_expr_to_expr(&div2(
    plus(vec![Expr::Integer(1), cos]),
    Expr::Integer(2),
  ))
}

/// KaiserWindow[x] / KaiserWindow[x, alpha] — Kaiser (Kaiser–Bessel) window.
/// Default alpha = 3. The window is 0 outside [-1/2, 1/2] and equals
/// BesselI[0, alpha Sqrt[1 - 4 x^2]] / BesselI[0, alpha] within. Exact
/// arguments stay symbolic (matching wolframscript's radical forms, e.g.
/// KaiserWindow[1/4] -> BesselI[0, (3 Sqrt[3])/2]/BesselI[0, 3]); Real
/// arguments numericize.
pub fn kaiser_window_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let unevaluated = || unevaluated("KaiserWindow", args);
  if args.is_empty() || args.len() > 2 {
    return Ok(unevaluated());
  }
  let x = &args[0];
  let alpha = args.get(1).cloned().unwrap_or(Expr::Integer(3));

  let Some(xf) = try_eval_to_f64(x) else {
    return Ok(unevaluated());
  };
  // Without bound the parameter leaves nothing of the decay inside.
  if is_infinite(&alpha) && xf.abs() != 0.5 {
    return Ok(Expr::Integer(i128::from(xf.abs() < 0.5)));
  }
  if try_eval_to_f64(&alpha).is_none() {
    return Ok(unevaluated());
  }

  let inexact = window_arg_inexact(x) || window_arg_inexact(&alpha);

  // Outside the window support.
  if xf.abs() > 0.5 {
    return Ok(if inexact {
      Expr::Real(0.0)
    } else {
      Expr::Integer(0)
    });
  }

  // Build BesselI[0, alpha Sqrt[1 - 4 x^2]] / BesselI[0, alpha] and evaluate.
  // Real arguments numericize; exact arguments stay symbolic.
  let x_sq = pow(x.clone(), Expr::Integer(2));
  let one_minus =
    plus(vec![Expr::Integer(1), times(vec![Expr::Integer(-4), x_sq])]);
  let sqrt = call1("Sqrt", one_minus);
  let bessel_arg = times(vec![alpha.clone(), sqrt]);
  let numer = call("BesselI", vec![Expr::Integer(0), bessel_arg]);
  let denom = call("BesselI", vec![Expr::Integer(0), alpha]);
  crate::evaluator::evaluate_expr_to_expr(&div2(numer, denom))
}

/// Whether `e` is `Infinity` or `-Infinity`.
fn is_infinite(e: &Expr) -> bool {
  use crate::functions::calculus_ast::{is_infinity, is_negative_infinity};
  is_infinity(e) || is_negative_infinity(e)
}

/// True if `e` contains an inexact (machine) number, so a window function
/// numericizes; exact arguments stay symbolic.
fn window_arg_inexact(e: &Expr) -> bool {
  match e {
    Expr::Real(_) | Expr::BigFloat(_, _) => true,
    Expr::BinaryOp { left, right, .. } => {
      window_arg_inexact(left) || window_arg_inexact(right)
    }
    Expr::UnaryOp { operand, .. } => window_arg_inexact(operand),
    Expr::FunctionCall { args, .. } | Expr::List(args) => {
      args.iter().any(window_arg_inexact)
    }
    _ => false,
  }
}

/// ParzenWindow[x] — de la Vallée Poussin window: 0 outside [-1/2, 1/2],
/// 1 - 24 x^2 + 48 |x|^3 for |x| <= 1/4, and 2 (1 - 2 |x|)^3 for 1/4 < |x| <= 1/2.
/// Exact arguments give the exact polynomial value (e.g. ParzenWindow[1/3] ->
/// 2/27); Real arguments numericize.
pub fn parzen_window_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let unevaluated = || unevaluated("ParzenWindow", args);
  if args.len() != 1 {
    return Ok(unevaluated());
  }
  let x = &args[0];
  let Some(xf) = try_eval_to_f64(x) else {
    return Ok(unevaluated());
  };
  let inexact = window_arg_inexact(x);
  let ax = xf.abs();
  if ax > 0.5 {
    return Ok(if inexact {
      Expr::Real(0.0)
    } else {
      Expr::Integer(0)
    });
  }
  if inexact {
    let v = if ax <= 0.25 {
      1.0 - 24.0 * xf * xf + 48.0 * ax * ax * ax
    } else {
      let t = 1.0 - 2.0 * ax;
      2.0 * t * t * t
    };
    return Ok(Expr::Real(v));
  }
  // Exact polynomial.
  let abs_x = call1("Abs", x.clone());
  let pow = |base: Expr, n: i128| pow2(base, Expr::Integer(n));
  let times = |c: i128, e: Expr| times(vec![Expr::Integer(c), e]);
  let expr = if ax <= 0.25 {
    // 1 - 24 x^2 + 48 Abs[x]^3
    plus(vec![
      Expr::Integer(1),
      times(-24, pow(x.clone(), 2)),
      times(48, pow(abs_x, 3)),
    ])
  } else {
    // 2 (1 - 2 Abs[x])^3
    times(2, pow(plus(vec![Expr::Integer(1), times(-2, abs_x)]), 3))
  };
  crate::evaluator::evaluate_expr_to_expr(&expr)
}

/// GaussianWindow[x] / GaussianWindow[x, sigma] — Gaussian window
/// E^(-x^2/(2 sigma^2)) on [-1/2, 1/2] (0 outside), default sigma = 3/10.
/// Exact arguments give E^(rational) (e.g. GaussianWindow[1/4] -> E^(-25/72));
/// Real arguments numericize.
pub fn gaussian_window_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let unevaluated = || unevaluated("GaussianWindow", args);
  if args.is_empty() || args.len() > 2 {
    return Ok(unevaluated());
  }
  let x = &args[0];
  let sigma = args.get(1).cloned().unwrap_or_else(|| make_rational(3, 10));
  if is_infinite(&sigma)
    && let Some(xf) = try_eval_to_f64(x)
  {
    return Ok(Expr::Integer(i128::from(xf.abs() <= 0.5)));
  }
  let (Some(xf), Some(sf)) = (try_eval_to_f64(x), try_eval_to_f64(&sigma))
  else {
    return Ok(unevaluated());
  };
  if sf == 0.0 {
    return Ok(unevaluated());
  }
  let inexact = window_arg_inexact(x) || window_arg_inexact(&sigma);
  let ax = xf.abs();
  if ax > 0.5 {
    return Ok(if inexact {
      Expr::Real(0.0)
    } else {
      Expr::Integer(0)
    });
  }
  if inexact {
    return Ok(Expr::Real((-xf * xf / (2.0 * sf * sf)).exp()));
  }
  // Exact: Exp[-x^2 / (2 sigma^2)].
  let pow = |base: Expr, n: i128| pow2(base, Expr::Integer(n));
  let numer = times(vec![Expr::Integer(-1), pow(x.clone(), 2)]);
  let denom = times(vec![Expr::Integer(2), pow(sigma, 2)]);
  let arg = div2(numer, denom);
  crate::evaluator::evaluate_expr_to_expr(&call1("Exp", arg))
}

/// BohmanWindow[x] — Bohman window: 0 outside [-1/2, 1/2], otherwise
/// (1 - 2|x|) Cos[2 Pi |x|] + Sin[2 Pi |x|] / Pi. Exact arguments evaluate the
/// symbolic form (e.g. BohmanWindow[1/4] -> 1/Pi); Real arguments numericize.
pub fn bohman_window_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let unevaluated = || unevaluated("BohmanWindow", args);
  if args.len() != 1 {
    return Ok(unevaluated());
  }
  let x = &args[0];
  let Some(xf) = try_eval_to_f64(x) else {
    return Ok(unevaluated());
  };
  let inexact = window_arg_inexact(x);
  let ax = xf.abs();
  if ax > 0.5 {
    return Ok(if inexact {
      Expr::Real(0.0)
    } else {
      Expr::Integer(0)
    });
  }
  let exact =
    crate::functions::window_expand::window_piecewise("BohmanWindow", args);
  crate::evaluator::evaluate_expr_to_expr(&exact.unwrap_or_else(unevaluated))
}

/// BandpassFilter[data, {omega1, omega2}] or BandpassFilter[data, {omega1, omega2}, n]
/// Applies a bandpass FIR filter using a windowed-sinc kernel with exact Hamming window.
/// Default order n = length of data. Default SampleRate = 1.
pub fn bandpass_filter_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() < 2 || args.len() > 4 {
    return Ok(unevaluated("BandpassFilter", args));
  }

  // Extract {omega1, omega2}
  let (omega1, omega2) = match &args[1] {
    Expr::List(freqs) if freqs.len() == 2 => {
      let Some(o1) = try_eval_to_f64(&freqs[0]) else {
        return Ok(unevaluated("BandpassFilter", args));
      };
      let Some(o2) = try_eval_to_f64(&freqs[1]) else {
        return Ok(unevaluated("BandpassFilter", args));
      };
      (o1, o2)
    }
    _ => {
      return Ok(unevaluated("BandpassFilter", args));
    }
  };

  let mut sample_rate = 1.0_f64;
  let mut explicit_order: Option<usize> = None;
  for i in 2..args.len() {
    match &args[i] {
      Expr::Integer(n) if *n > 0 => {
        explicit_order = Some(*n as usize);
      }
      Expr::Rule {
        pattern,
        replacement,
      }
      | Expr::RuleDelayed {
        pattern,
        replacement,
      } => {
        if let Expr::Identifier(name) = pattern.as_ref()
          && name == "SampleRate"
          && let Some(v) = try_eval_to_f64(replacement)
        {
          sample_rate = v;
        }
      }
      _ => {}
    }
  }

  let w1 = omega1 / sample_rate;
  let w2 = omega2 / sample_rate;

  // Image input: separable 2D filter (row-then-column 1D passes).
  if let Expr::Image {
    color_space: _,
    display_size: _,
    width,
    height,
    channels,
    data,
    image_type,
  } = &args[0]
  {
    let w = *width as usize;
    let h = *height as usize;
    let ch = *channels as usize;
    if w == 0 || h == 0 {
      return Ok(args[0].clone());
    }
    let row_order = explicit_order.unwrap_or(w);
    let col_order = explicit_order.unwrap_or(h);
    let row_kernel = bandpass_kernel(row_order, w1, w2);
    let col_kernel = bandpass_kernel(col_order, w1, w2);
    let mut out: Vec<f64> = vec![0.0; data.len()];
    for c_idx in 0..ch {
      let mut row_filtered: Vec<f64> = vec![0.0; w * h];
      for y in 0..h {
        let row: Vec<f64> =
          (0..w).map(|x| data[(y * w + x) * ch + c_idx]).collect();
        let filtered = convolve_edge_padded(&row, &row_kernel);
        for x in 0..w {
          row_filtered[y * w + x] = filtered[x];
        }
      }
      for x in 0..w {
        let col: Vec<f64> = (0..h).map(|y| row_filtered[y * w + x]).collect();
        let filtered = convolve_edge_padded(&col, &col_kernel);
        for y in 0..h {
          out[(y * w + x) * ch + c_idx] = filtered[y];
        }
      }
    }
    return Ok(Expr::Image {
      color_space: None,
      display_size: None,
      width: *width,
      height: *height,
      channels: *channels,
      data: std::sync::Arc::new(out),
      image_type: *image_type,
    });
  }

  // Extract data list
  let items = match &args[0] {
    Expr::List(items) if !items.is_empty() => items,
    _ => {
      return Ok(unevaluated("BandpassFilter", args));
    }
  };

  let order = explicit_order.unwrap_or(items.len());
  let kernel = bandpass_kernel(order, w1, w2);

  // Try numeric path first
  let data: Vec<f64> = items.iter().filter_map(try_eval_to_f64).collect();
  if data.len() == items.len() {
    // All numeric — fast path
    let result = convolve_edge_padded(&data, &kernel);
    return Ok(Expr::List(result.into_iter().map(Expr::Real).collect()));
  }

  // Symbolic path: convolve symbolically
  let result = convolve_edge_padded_symbolic(items, &kernel)?;
  Ok(Expr::List(result.into()))
}

/// Compute the bandpass FIR kernel of length n using windowed-sinc with exact Hamming window.
fn bandpass_kernel(n: usize, omega1: f64, omega2: f64) -> Vec<f64> {
  // No frequencies lie between the two.
  if omega1 >= omega2 {
    return vec![0.0; n];
  }
  let mut kernel = Vec::with_capacity(n);
  for j in 0..n {
    let t = j as f64 - (n as f64 - 1.0) / 2.0;

    // Exact Hamming window: alpha = 25/46
    let w = if n <= 1 {
      1.0
    } else {
      25.0 / 46.0
        - 21.0 / 46.0
          * (2.0 * std::f64::consts::PI * j as f64 / (n as f64 - 1.0)).cos()
    };

    // Bandpass sinc kernel
    let sinc_bp = if t.abs() < 1e-15 {
      (omega2 - omega1) / std::f64::consts::PI
    } else {
      ((omega2 * t).sin() - (omega1 * t).sin()) / (std::f64::consts::PI * t)
    };

    kernel.push(w * sinc_bp);
  }
  kernel
}

/// Convolve data with kernel using edge-padding (repeat boundary values).
/// Returns output of same length as data.
pub fn convolve_edge_padded(data: &[f64], kernel: &[f64]) -> Vec<f64> {
  let n = kernel.len();
  let len = data.len();
  let left_pad = n / 2;

  let mut result = Vec::with_capacity(len);
  for m in 0..len {
    let mut sum = 0.0;
    for j in 0..n {
      let idx = m as isize + j as isize - left_pad as isize;
      let val = if idx < 0 {
        data[0]
      } else if idx >= len as isize {
        data[len - 1]
      } else {
        data[idx as usize]
      };
      sum += kernel[j] * val;
    }
    result.push(fourier_round(sum));
  }
  result
}

/// Symbolic convolution: for each output position, compute a symbolic sum of kernel[j] * data[idx].
/// Uses edge-padding (repeat boundary values) like the numeric version.
fn convolve_edge_padded_symbolic(
  data: &[Expr],
  kernel: &[f64],
) -> Result<Vec<Expr>, InterpreterError> {
  let data = data
    .iter()
    .map(|e| n_ast(std::slice::from_ref(e)))
    .collect::<Result<Vec<_>, _>>()?;
  let n = kernel.len();
  let len = data.len();
  let left_pad = n / 2;

  let mut result = Vec::with_capacity(len);
  for m in 0..len {
    // Group kernel coefficients by data index
    let mut coeff_by_idx: Vec<f64> = vec![0.0; len];
    for j in 0..n {
      let idx = m as isize + j as isize - left_pad as isize;
      let data_idx = if idx < 0 {
        0
      } else if idx >= len as isize {
        len - 1
      } else {
        idx as usize
      };
      coeff_by_idx[data_idx] += kernel[j];
    }
    // Build symbolic sum
    let mut terms: Vec<Expr> = Vec::new();
    for (i, &coeff) in coeff_by_idx.iter().enumerate() {
      if coeff == 0.0 {
        continue;
      }
      terms.push(times(vec![Expr::Real(coeff), data[i].clone()]));
    }
    let expr = if terms.is_empty() {
      Expr::Integer(0)
    } else if terms.len() == 1 {
      terms.pop().unwrap()
    } else {
      plus(terms)
    };
    // Evaluate the symbolic expression to simplify
    match crate::evaluator::evaluate_expr_to_expr(&expr) {
      Ok(e) => result.push(e),
      Err(_) => result.push(expr),
    }
  }
  Ok(result)
}

/// LowpassFilter[data, omega_c] or LowpassFilter[data, omega_c, n]
/// Applies a lowpass FIR filter using a windowed-sinc kernel with exact Hamming window.
pub fn lowpass_filter_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() < 2 || args.len() > 4 {
    return Ok(unevaluated("LowpassFilter", args));
  }

  let Some(omega_c) = try_eval_to_f64(&args[1]) else {
    return Ok(unevaluated("LowpassFilter", args));
  };

  let mut sample_rate = 1.0_f64;
  let mut explicit_order: Option<usize> = None;
  for i in 2..args.len() {
    match &args[i] {
      Expr::Integer(n) if *n > 0 => {
        explicit_order = Some(*n as usize);
      }
      Expr::Rule {
        pattern,
        replacement,
      }
      | Expr::RuleDelayed {
        pattern,
        replacement,
      } => {
        if let Expr::Identifier(name) = pattern.as_ref()
          && name == "SampleRate"
          && let Some(v) = try_eval_to_f64(replacement)
        {
          sample_rate = v;
        }
      }
      _ => {}
    }
  }

  let wc = omega_c / sample_rate;

  // Image input: filter each channel row-by-row, then column-by-column
  // with the same 1D windowed-sinc kernel. Matches wolframscript's
  // separable 2D filter (`LowpassFilter[Image[…], ωc]`).
  if let Expr::Image {
    color_space: _,
    display_size: _,
    width,
    height,
    channels,
    data,
    image_type,
  } = &args[0]
  {
    let w = *width as usize;
    let h = *height as usize;
    let ch = *channels as usize;
    if w == 0 || h == 0 {
      return Ok(args[0].clone());
    }
    let row_order = explicit_order.unwrap_or(w);
    let col_order = explicit_order.unwrap_or(h);
    let row_kernel = lowpass_kernel(row_order, wc);
    let col_kernel = lowpass_kernel(col_order, wc);
    let mut out: Vec<f64> = vec![0.0; data.len()];
    for c_idx in 0..ch {
      // Row-wise pass: into a (h × w) scratch buffer.
      let mut row_filtered: Vec<f64> = vec![0.0; w * h];
      for y in 0..h {
        let row: Vec<f64> =
          (0..w).map(|x| data[(y * w + x) * ch + c_idx]).collect();
        let filtered = convolve_edge_padded(&row, &row_kernel);
        for x in 0..w {
          row_filtered[y * w + x] = filtered[x];
        }
      }
      // Column-wise pass.
      for x in 0..w {
        let col: Vec<f64> = (0..h).map(|y| row_filtered[y * w + x]).collect();
        let filtered = convolve_edge_padded(&col, &col_kernel);
        for y in 0..h {
          out[(y * w + x) * ch + c_idx] = filtered[y];
        }
      }
    }
    return Ok(Expr::Image {
      color_space: None,
      display_size: None,
      width: *width,
      height: *height,
      channels: *channels,
      data: std::sync::Arc::new(out),
      image_type: *image_type,
    });
  }

  let items = match &args[0] {
    Expr::List(items) if !items.is_empty() => items,
    _ => {
      return Ok(unevaluated("LowpassFilter", args));
    }
  };
  let order = explicit_order.unwrap_or(items.len());

  let data: Vec<f64> = items.iter().filter_map(try_eval_to_f64).collect();
  let kernel = lowpass_kernel(order, wc);
  if data.len() != items.len() {
    return Ok(Expr::List(
      convolve_edge_padded_symbolic(items, &kernel)?.into(),
    ));
  }
  let result = convolve_edge_padded(&data, &kernel);

  Ok(Expr::List(result.into_iter().map(Expr::Real).collect()))
}

/// Compute the lowpass FIR kernel of length n, normalized to sum to 1.
fn lowpass_kernel(n: usize, omega_c: f64) -> Vec<f64> {
  let mut kernel = Vec::with_capacity(n);
  for j in 0..n {
    let t = j as f64 - (n as f64 - 1.0) / 2.0;
    let w = if n <= 1 {
      1.0
    } else {
      25.0 / 46.0
        - 21.0 / 46.0
          * (2.0 * std::f64::consts::PI * j as f64 / (n as f64 - 1.0)).cos()
    };
    let sinc_lp = if t.abs() < 1e-15 {
      omega_c / std::f64::consts::PI
    } else {
      (omega_c * t).sin() / (std::f64::consts::PI * t)
    };
    kernel.push(w * sinc_lp);
  }
  // Normalize to sum to 1 (unity DC gain)
  let sum: f64 = kernel.iter().sum();
  if sum.abs() > 1e-15 {
    for v in &mut kernel {
      *v /= sum;
    }
  }
  kernel
}

/// HighpassFilter[data, omega_c] or HighpassFilter[data, omega_c, n]
/// Applies a highpass FIR filter using a windowed-sinc kernel with exact Hamming window.
pub fn highpass_filter_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() < 2 || args.len() > 4 {
    return Ok(unevaluated("HighpassFilter", args));
  }

  let Some(omega_c) = try_eval_to_f64(&args[1]) else {
    return Ok(unevaluated("HighpassFilter", args));
  };

  let mut sample_rate = 1.0_f64;
  let mut explicit_order: Option<usize> = None;
  for i in 2..args.len() {
    match &args[i] {
      Expr::Integer(n) if *n > 0 => {
        explicit_order = Some(*n as usize);
      }
      Expr::Rule {
        pattern,
        replacement,
      }
      | Expr::RuleDelayed {
        pattern,
        replacement,
      } => {
        if let Expr::Identifier(name) = pattern.as_ref()
          && name == "SampleRate"
          && let Some(v) = try_eval_to_f64(replacement)
        {
          sample_rate = v;
        }
      }
      _ => {}
    }
  }

  let wc = omega_c / sample_rate;

  // Image input: separable 2D filter (row-then-column 1D passes).
  if let Expr::Image {
    color_space: _,
    display_size: _,
    width,
    height,
    channels,
    data,
    image_type,
  } = &args[0]
  {
    let w = *width as usize;
    let h = *height as usize;
    let ch = *channels as usize;
    if w == 0 || h == 0 {
      return Ok(args[0].clone());
    }
    let row_order = explicit_order.unwrap_or(w);
    let col_order = explicit_order.unwrap_or(h);
    let row_kernel = highpass_kernel(row_order, wc);
    let col_kernel = highpass_kernel(col_order, wc);
    let mut out: Vec<f64> = vec![0.0; data.len()];
    for c_idx in 0..ch {
      let mut row_filtered: Vec<f64> = vec![0.0; w * h];
      for y in 0..h {
        let row: Vec<f64> =
          (0..w).map(|x| data[(y * w + x) * ch + c_idx]).collect();
        let filtered = convolve_edge_padded(&row, &row_kernel);
        for x in 0..w {
          row_filtered[y * w + x] = filtered[x];
        }
      }
      for x in 0..w {
        let col: Vec<f64> = (0..h).map(|y| row_filtered[y * w + x]).collect();
        let filtered = convolve_edge_padded(&col, &col_kernel);
        for y in 0..h {
          out[(y * w + x) * ch + c_idx] = filtered[y];
        }
      }
    }
    return Ok(Expr::Image {
      color_space: None,
      display_size: None,
      width: *width,
      height: *height,
      channels: *channels,
      data: std::sync::Arc::new(out),
      image_type: *image_type,
    });
  }

  let items = match &args[0] {
    Expr::List(items) if !items.is_empty() => items,
    _ => {
      return Ok(unevaluated("HighpassFilter", args));
    }
  };
  let order = explicit_order.unwrap_or(items.len());

  let data: Vec<f64> = items.iter().filter_map(try_eval_to_f64).collect();
  let kernel = highpass_kernel(order, wc);
  if data.len() != items.len() {
    return Ok(Expr::List(
      convolve_edge_padded_symbolic(items, &kernel)?.into(),
    ));
  }
  let result = convolve_edge_padded(&data, &kernel);

  Ok(Expr::List(result.into_iter().map(Expr::Real).collect()))
}

/// `Sin[Pi t]` at an integer or half-integer.
fn all_frequencies(t: f64) -> f64 {
  if t.fract() == 0.0 {
    0.0
  } else if t.floor() % 2.0 == 0.0 {
    1.0
  } else {
    -1.0
  }
}

/// Compute the highpass FIR kernel of length n.
/// Highpass = delta - lowpass (spectral inversion).
fn highpass_kernel(n: usize, omega_c: f64) -> Vec<f64> {
  let mut kernel = Vec::with_capacity(n);
  for j in 0..n {
    let t = j as f64 - (n as f64 - 1.0) / 2.0;
    let w = if n <= 1 {
      1.0
    } else {
      25.0 / 46.0
        - 21.0 / 46.0
          * (2.0 * std::f64::consts::PI * j as f64 / (n as f64 - 1.0)).cos()
    };
    // Ideal highpass: all frequencies less the low ones. (At half-integers,
    // in kernels of even length, the former are not zero.)
    let sinc_hp = if t.abs() < 1e-15 {
      1.0 - omega_c / std::f64::consts::PI
    } else {
      (all_frequencies(t) - (omega_c * t).sin()) / (std::f64::consts::PI * t)
    };
    kernel.push(w * sinc_hp);
  }
  kernel
}

/// BandstopFilter[data, {omega1, omega2}] or BandstopFilter[data, {omega1, omega2}, n]
/// Applies a bandstop (notch) FIR filter.
pub fn bandstop_filter_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() < 2 || args.len() > 4 {
    return Ok(unevaluated("BandstopFilter", args));
  }

  let (omega1, omega2) = match &args[1] {
    Expr::List(freqs) if freqs.len() == 2 => {
      let Some(o1) = try_eval_to_f64(&freqs[0]) else {
        return Ok(unevaluated("BandstopFilter", args));
      };
      let Some(o2) = try_eval_to_f64(&freqs[1]) else {
        return Ok(unevaluated("BandstopFilter", args));
      };
      // An empty band stops nothing.
      if o1 > o2 {
        return n_ast(&args[..1]);
      }
      (o1, o2)
    }
    _ => {
      return Ok(unevaluated("BandstopFilter", args));
    }
  };

  let mut sample_rate = 1.0_f64;
  let mut explicit_order: Option<usize> = None;
  for i in 2..args.len() {
    match &args[i] {
      Expr::Integer(n) if *n > 0 => {
        explicit_order = Some(*n as usize);
      }
      Expr::Rule {
        pattern,
        replacement,
      }
      | Expr::RuleDelayed {
        pattern,
        replacement,
      } => {
        if let Expr::Identifier(name) = pattern.as_ref()
          && name == "SampleRate"
          && let Some(v) = try_eval_to_f64(replacement)
        {
          sample_rate = v;
        }
      }
      _ => {}
    }
  }

  let w1 = omega1 / sample_rate;
  let w2 = omega2 / sample_rate;

  // Image input: separable 2D filter (row-then-column 1D passes).
  if let Expr::Image {
    color_space: _,
    display_size: _,
    width,
    height,
    channels,
    data,
    image_type,
  } = &args[0]
  {
    let w = *width as usize;
    let h = *height as usize;
    let ch = *channels as usize;
    if w == 0 || h == 0 {
      return Ok(args[0].clone());
    }
    let row_order = explicit_order.unwrap_or(w);
    let col_order = explicit_order.unwrap_or(h);
    let row_kernel = bandstop_kernel(row_order, w1, w2);
    let col_kernel = bandstop_kernel(col_order, w1, w2);
    let mut out: Vec<f64> = vec![0.0; data.len()];
    for c_idx in 0..ch {
      let mut row_filtered: Vec<f64> = vec![0.0; w * h];
      for y in 0..h {
        let row: Vec<f64> =
          (0..w).map(|x| data[(y * w + x) * ch + c_idx]).collect();
        let filtered = convolve_edge_padded(&row, &row_kernel);
        for x in 0..w {
          row_filtered[y * w + x] = filtered[x];
        }
      }
      for x in 0..w {
        let col: Vec<f64> = (0..h).map(|y| row_filtered[y * w + x]).collect();
        let filtered = convolve_edge_padded(&col, &col_kernel);
        for y in 0..h {
          out[(y * w + x) * ch + c_idx] = filtered[y];
        }
      }
    }
    return Ok(Expr::Image {
      color_space: None,
      display_size: None,
      width: *width,
      height: *height,
      channels: *channels,
      data: std::sync::Arc::new(out),
      image_type: *image_type,
    });
  }

  let items = match &args[0] {
    Expr::List(items) if !items.is_empty() => items,
    _ => {
      return Ok(unevaluated("BandstopFilter", args));
    }
  };
  let order = explicit_order.unwrap_or(items.len());

  let data: Vec<f64> = items.iter().filter_map(try_eval_to_f64).collect();
  let kernel = bandstop_kernel(order, w1, w2);
  if data.len() != items.len() {
    return Ok(Expr::List(
      convolve_edge_padded_symbolic(items, &kernel)?.into(),
    ));
  }
  let result = convolve_edge_padded(&data, &kernel);

  Ok(Expr::List(result.into_iter().map(Expr::Real).collect()))
}

/// Compute the bandstop FIR kernel of length n.
/// Bandstop = delta - bandpass (spectral inversion).
fn bandstop_kernel(n: usize, omega1: f64, omega2: f64) -> Vec<f64> {
  let mut kernel = Vec::with_capacity(n);
  for j in 0..n {
    let t = j as f64 - (n as f64 - 1.0) / 2.0;
    let w = if n <= 1 {
      1.0
    } else {
      25.0 / 46.0
        - 21.0 / 46.0
          * (2.0 * std::f64::consts::PI * j as f64 / (n as f64 - 1.0)).cos()
    };
    let sinc_bs = if t.abs() < 1e-15 {
      1.0 - (omega2 - omega1) / std::f64::consts::PI
    } else {
      (all_frequencies(t) - ((omega2 * t).sin() - (omega1 * t).sin()))
        / (std::f64::consts::PI * t)
    };
    kernel.push(w * sinc_bs);
  }
  kernel
}

// ─── Numeric RootSum ────────────────────────────────────────────────

/// The complex value of `RootSum[f, form]`, from the roots at that precision.
fn root_sum_bigfloat(
  args: &[Expr],
  bits: usize,
  rm: astro_float::RoundingMode,
  cc: &mut astro_float::Consts,
) -> Result<(astro_float::BigFloat, astro_float::BigFloat), InterpreterError> {
  let terms = crate::functions::polynomial_ast::root_sum_over_roots(args)?
    .ok_or_else(|| {
      InterpreterError::EvaluationError(
        "N: cannot evaluate RootSum[…] to arbitrary precision".into(),
      )
    })?;
  expr_to_complex_bigfloat(&terms, bits, rm, cc)
}

/// `N[RootSum[poly &, fn &]]`: find every (complex) root of `poly`, apply
/// `fn` to each, and sum. Returns `Some(Real)` (or a Plus[Real, Times[Real,
/// I]] for residual imaginary parts) on success and `None` for shapes that
/// don't fit — letting the caller fall back to the generic recursive `N`.
pub(crate) fn root_sum_n_eval(poly_arg: &Expr, fn_arg: &Expr) -> Option<Expr> {
  use crate::functions::polynomial_ast::extract_poly_coeffs_big as extract_poly_coeffs;
  // poly_arg should be a Function whose body is a polynomial in #1.
  let poly_body = match poly_arg {
    Expr::Function { body } => body.as_ref(),
    _ => return None,
  };
  // Substitute Slot(1) → __rs_x__ to get a polynomial in a named variable
  // (extract_poly_coeffs needs an identifier).
  let var = "__rs_x__";
  let poly_in_var = substitute_variable(poly_body, "#1", &id_expr(var));
  // Slot(1) inside Function bodies is stored differently from Identifier
  // "#1"; substitute that variant too.
  let poly_in_var = substitute_slot_with_identifier(&poly_in_var, 1, var);
  let expanded =
    crate::functions::polynomial_ast::expand_and_combine(&poly_in_var);
  let coeffs_i = extract_poly_coeffs(&expanded, var)?;
  if coeffs_i.len() < 2 {
    return None;
  }
  let coeffs_f = bigint_coeffs_to_f64(&coeffs_i)?;
  let roots = aberth_complex_roots(&coeffs_f);
  if roots.is_empty() {
    return None;
  }
  // Apply fn_arg (a Function or a builtin like Sin) to each complex root,
  // sum the results numerically.
  let mut sum_re = 0.0f64;
  let mut sum_im = 0.0f64;
  for (zr, zi) in &roots {
    let val = apply_fn_to_complex(fn_arg, *zr, *zi)?;
    sum_re += val.0;
    sum_im += val.1;
  }
  if sum_im.abs() < 1e-10 * sum_re.abs().max(1.0) {
    Some(Expr::Real(sum_re))
  } else {
    // Build Real + Real*I as Plus[..., Times[..., I]] so subsequent
    // Chop can drop the imaginary tail.
    Some(plus(vec![
      Expr::Real(sum_re),
      times(vec![Expr::Real(sum_im), id_expr("I")]),
    ]))
  }
}

/// Shared by the machine- and arbitrary-precision `Root[f, k]` evaluators:
/// extracts the integer coefficients of the polynomial `f` (in whichever
/// single variable it names — a Slot-bodied pure function or a named
/// symbol), finds every root at machine precision, sorts them the way
/// `Root`'s index `k` expects (real roots first in ascending order, then
/// complex roots ordered by real then imaginary part), and returns the
/// `k`-th one as a machine-precision seed for whichever precision the
/// caller ultimately wants. Both evaluators therefore agree on which root
/// `k` names — refining the same seed to more digits, not risking a
/// different root at high precision.
/// A coefficient of the polynomial of a `Root`: an integer, or any other
/// exact real number (`Pi`).
enum RootCoefficient {
  Integer(num_bigint::BigInt),
  Real(Expr),
}

impl RootCoefficient {
  fn to_bigfloat(
    &self,
    bits: usize,
    rm: astro_float::RoundingMode,
  ) -> astro_float::BigFloat {
    match self {
      RootCoefficient::Integer(c) => bigint_to_bigfloat(c, bits, rm),
      RootCoefficient::Real(c) => astro_consts()
        .ok()
        .and_then(|mut cc| expr_to_bigfloat(c, bits, rm, &mut cc).ok())
        .unwrap_or_else(|| astro_float::BigFloat::nan(None)),
    }
  }
}

/// The coefficients of the polynomial `f` of `Root[f, k]`, lowest power
/// first, whether the root is real, and its machine value.
fn numbered_root(
  poly_arg: &Expr,
  k_arg: &Expr,
) -> Option<(Vec<RootCoefficient>, bool, f64, f64)> {
  if let Some((coeffs, real, re, im)) = root_coeffs_and_seed(poly_arg, k_arg) {
    let coeffs = coeffs.into_iter().map(RootCoefficient::Integer).collect();
    return Some((coeffs, real, re, im));
  }
  let Expr::Function { body } = poly_arg else {
    return None;
  };
  let var = "__root_x__";
  let poly = crate::syntax::substitute_slots(body, &[id_expr(var)]);
  let listed = crate::evaluator::evaluate_function_call_ast(
    "CoefficientList",
    &[poly, id_expr(var)],
  )
  .ok()?;
  let Expr::List(coeffs) = &listed else {
    return None;
  };
  let machine: Vec<f64> =
    coeffs.iter().map(try_eval_to_f64).collect::<Option<_>>()?;
  let (re, im, real) = kth_ordered_root(&machine, expr_to_i128(k_arg)?)?;
  let coeffs = coeffs.iter().cloned().map(RootCoefficient::Real).collect();
  Some((coeffs, real, re, im))
}

fn root_coeffs_and_seed(
  poly_arg: &Expr,
  k_arg: &Expr,
) -> Option<(Vec<num_bigint::BigInt>, bool, f64, f64)> {
  use crate::functions::polynomial_ast::extract_poly_coeffs_big as extract_poly_coeffs;
  let k = expr_to_i128(k_arg)?;
  if k < 1 {
    return None;
  }
  // Two accepted first-argument shapes for Root[f, k]:
  //   * pure function `#^3 - 2 &` (Slot/`#1` is the root variable), or
  //   * an ordinary polynomial expression in a single symbol, e.g. `x^3 - 2`.
  let (poly_in_var, var): (Expr, String) =
    if let Expr::Function { body } = poly_arg {
      let var = "__root_x__".to_string();
      let sub = crate::syntax::substitute_variable(
        body.as_ref(),
        "#1",
        &Expr::Identifier(var.clone()),
      );
      (substitute_slot_with_identifier(&sub, 1, &var), var)
    } else {
      let mut vars = std::collections::HashSet::new();
      collect_expr_vars(poly_arg, &mut vars);
      if vars.len() != 1 {
        return None;
      }
      let var = vars.into_iter().next().unwrap();
      (poly_arg.clone(), var)
    };
  let expanded =
    crate::functions::polynomial_ast::expand_and_combine(&poly_in_var);
  let coeffs_i = extract_poly_coeffs(&expanded, &var)?;
  if coeffs_i.len() < 2 {
    return None;
  }
  // A real root of a polynomial with few terms is bracketed directly:
  // the dense root finder takes all the complex roots, and need not
  // converge for a high degree.
  if let Some(re) =
    crate::functions::polynomial_ast::sparse_real_root_value(&coeffs_i, k)
  {
    return Some((coeffs_i, true, re, 0.0));
  }
  // `NSolve` and `N[Root[f, k]]` for k = 1, 2, … ask for every root of the
  // same polynomial in turn; all of them come from one root-finder run
  // (an arbitrary-precision one for an ill-conditioned polynomial).
  thread_local! {
    static ROOTS: std::cell::RefCell<
      std::collections::HashMap<Vec<num_bigint::BigInt>, Vec<(f64, f64)>>,
    > = std::cell::RefCell::new(std::collections::HashMap::new());
  }
  let roots =
    if let Some(roots) = ROOTS.with(|c| c.borrow().get(&coeffs_i).cloned()) {
      roots
    } else {
      let coeffs_f = bigint_coeffs_to_f64(&coeffs_i)?;
      let machine = machine_roots_with_zeros(&coeffs_f);
      let roots = accurate_integer_polynomial_roots(&coeffs_i, machine);
      ROOTS.with(|c| {
        let mut c = c.borrow_mut();
        if c.len() >= 256 {
          c.clear();
        }
        c.insert(coeffs_i.clone(), roots.clone());
      });
      roots
    };
  let (re, im, real) = kth_of_ordered_roots(roots, k)?;
  Some((coeffs_i, real, re, im))
}

/// The machine roots `machine` of the square-free integer polynomial
/// `coeffs` (index = degree), replaced by its roots found in arbitrary
/// precision ([`exact_polynomial_roots`]) when they are not accurate: an
/// ill-conditioned polynomial (closely spaced roots, large coefficients)
/// loses most of its digits to the rounding of its coefficients and of the
/// iteration. Accurate machine roots are kept as they are.
pub(crate) fn accurate_integer_polynomial_roots(
  coeffs: &[num_bigint::BigInt],
  machine: Vec<(f64, f64)>,
) -> Vec<(f64, f64)> {
  use num_traits::Zero;
  let zeros = coeffs.iter().take_while(|c| c.is_zero()).count();
  if zeros >= coeffs.len() || coeffs.len() - zeros < 2 {
    return machine;
  }
  if machine_roots_are_accurate(coeffs, &machine)
    || !integer_polynomial_is_square_free(&coeffs[zeros..])
  {
    return machine;
  }
  let Some(mut exact) = exact_polynomial_roots(&coeffs[zeros..]) else {
    return machine;
  };
  exact.extend(std::iter::repeat_n((0.0, 0.0), zeros));
  if exact.len() != machine.len() {
    return machine;
  }
  let close = |a: (f64, f64), b: (f64, f64)| {
    (a.0 - b.0).hypot(a.1 - b.1) <= 1e-10 * (1.0 + b.0.hypot(b.1))
  };
  let real = |r: (f64, f64)| root_is_real(r.0, r.1);
  let all_close = machine
    .iter()
    .all(|m| exact.iter().any(|e| close(*m, *e) && real(*m) == real(*e)));
  if all_close { machine } else { exact }
}

/// Whether the machine root `(re, im)` is real up to the root finder's
/// accuracy.
fn root_is_real(re: f64, im: f64) -> bool {
  im.abs() < 1e-8 * (1.0 + re.abs())
}

/// The `k`-th (1-based) root of the polynomial with machine coefficients
/// `coeffs` (index = degree) in `Root`'s order — the real roots ascending,
/// then the non-real ones by real part and then imaginary part — as
/// `(re, im, is_real)`.
fn kth_ordered_root(coeffs: &[f64], k: i128) -> Option<(f64, f64, bool)> {
  kth_of_ordered_roots(machine_roots_with_zeros(coeffs), k)
}

/// The machine roots of `coeffs` (index = degree). A vanishing constant
/// term is an exact root at 0: it is split off so that it comes out as 0
/// rather than as the root finder's tiny residue.
fn machine_roots_with_zeros(coeffs: &[f64]) -> Vec<(f64, f64)> {
  let zeros = coeffs.iter().take_while(|c| **c == 0.0).count();
  let rest = &coeffs[zeros.min(coeffs.len())..];
  let mut roots = if rest.len() >= 2 {
    aberth_complex_roots(rest)
  } else {
    Vec::new()
  };
  roots.extend(std::iter::repeat_n((0.0, 0.0), zeros));
  roots
}

/// The `k`-th (1-based) of `roots` in `Root`'s order (see
/// [`kth_ordered_root`]).
fn kth_of_ordered_roots(
  mut roots: Vec<(f64, f64)>,
  k: i128,
) -> Option<(f64, f64, bool)> {
  if k < 1 {
    return None;
  }
  if roots.is_empty() || (k as usize) > roots.len() {
    return None;
  }
  roots.sort_by(|a, b| {
    use std::cmp::Ordering;
    let ar = root_is_real(a.0, a.1);
    let br = root_is_real(b.0, b.1);
    match (ar, br) {
      (true, false) => Ordering::Less,
      (false, true) => Ordering::Greater,
      _ => a
        .0
        .partial_cmp(&b.0)
        .unwrap_or(Ordering::Equal)
        .then(a.1.partial_cmp(&b.1).unwrap_or(Ordering::Equal)),
    }
  });
  // Of the roots with one real part, conjugates stand next to each other and
  // those further from the real axis come first.
  let mut start = roots.partition_point(|r| root_is_real(r.0, r.1));
  while start < roots.len() {
    let re = roots[start].0;
    let run = roots[start..]
      .iter()
      .take_while(|r| (r.0 - re).abs() <= 1e-12 * (1.0 + r.0.hypot(r.1)))
      .count();
    let same = &mut roots[start..start + run];
    if run > 2 && run % 2 == 0 {
      same.sort_by(|a, b| b.1.abs().total_cmp(&a.1.abs()));
      for pair in same.chunks_mut(2) {
        pair.sort_by(|a, b| a.1.total_cmp(&b.1));
      }
    }
    start += run;
  }
  let (re, im) = roots[(k - 1) as usize];
  Some((re, im, root_is_real(re, im)))
}

/// `Root[f, k]` for a polynomial with approximate (machine-number)
/// coefficients `coeffs` (index = degree): Wolfram evaluates such a root
/// numerically, a real number for a real root and `re + im I` otherwise.
pub(crate) fn inexact_root_value(coeffs: &[f64], k: i128) -> Option<Expr> {
  let (re, im, real) = kth_ordered_root(coeffs, k)?;
  Some(if real {
    Expr::Real(re)
  } else {
    plus(vec![
      Expr::Real(re),
      times(vec![Expr::Real(im), id_expr("I")]),
    ])
  })
}

/// Integer polynomial coefficients as machine numbers; `None` when one
/// overflows a double.
fn bigint_coeffs_to_f64(coeffs: &[num_bigint::BigInt]) -> Option<Vec<f64>> {
  use num_traits::ToPrimitive;
  coeffs
    .iter()
    .map(|c| c.to_f64().filter(|v| v.is_finite()))
    .collect()
}

/// An integer coefficient as a `bits`-precision BigFloat.
pub(crate) fn bigint_to_bigfloat(
  c: &num_bigint::BigInt,
  bits: usize,
  rm: astro_float::RoundingMode,
) -> astro_float::BigFloat {
  use num_traits::ToPrimitive;
  match c.to_i128() {
    Some(small) => astro_float::BigFloat::from_i128(small, bits),
    None => match crate::functions::math_ast::numerical::astro_consts() {
      Ok(mut cc) => astro_float::BigFloat::parse(
        &c.to_string(),
        astro_float::Radix::Dec,
        bits,
        rm,
        &mut cc,
      ),
      Err(_) => astro_float::BigFloat::nan(None),
    },
  }
}

/// `N[Root[poly &, k]]`: the k-th root of the polynomial `poly`, ordered as
/// wolframscript does — real roots first in increasing order, then the
/// non-real roots by increasing real part and then increasing imaginary part.
/// Returns the root as a `Real` (or `Plus[Real, Times[Real, I]]` for complex
/// roots), or `None` when the shape doesn't fit.
pub(crate) fn root_n_eval(poly_arg: &Expr, k_arg: &Expr) -> Option<Expr> {
  // A polyhedron's coordinates repeat the same few `Root[…]` numbers many
  // times, and each one costs a root finder and a BigFloat refinement.
  thread_local! {
    static ROOT_VALUES: std::cell::RefCell<
      std::collections::HashMap<(String, String), Option<Expr>>,
    > = std::cell::RefCell::new(std::collections::HashMap::new());
  }
  let key = (expr_to_string(poly_arg), expr_to_string(k_arg));
  if let Some(hit) = ROOT_VALUES.with(|c| c.borrow().get(&key).cloned()) {
    return hit;
  }
  let value = root_n_eval_uncached(poly_arg, k_arg);
  ROOT_VALUES.with(|c| {
    let mut c = c.borrow_mut();
    if c.len() >= 4096 {
      c.clear();
    }
    c.insert(key, value.clone());
  });
  value
}

fn root_n_eval_uncached(poly_arg: &Expr, k_arg: &Expr) -> Option<Expr> {
  let (coeffs, is_real, re, im) = numbered_root(poly_arg, k_arg)?;
  if is_real {
    // The machine seed can be an ulp off; Wolfram's is correctly rounded.
    let refined = bigfloat_to_f64_approx(&refine_real_root(
      &coeffs,
      re,
      128,
      astro_float::RoundingMode::ToEven,
    ))
    .filter(|v| v.is_finite() && (v - re).abs() <= 1e-9 * re.abs().max(1.0));
    Some(Expr::Real(refined.unwrap_or(re)))
  } else {
    Some(plus(vec![
      Expr::Real(re),
      times(vec![Expr::Real(im), id_expr("I")]),
    ]))
  }
}

/// Arbitrary-precision `Root[f, k]` — Newton-refines the machine-precision
/// seed from `root_coeffs_and_seed` to `bits` of working precision using
/// `astro_float::BigFloat` arithmetic. Real roots only (a complex result
/// falls back to `expr_to_complex_bigfloat`'s caller, same as any other
/// expression it doesn't special-case); `N[Root[#^3 - # - 1 &, 1], 30]`
/// (the plastic constant) is the motivating case.
pub(crate) fn root_n_eval_arbitrary(
  poly_arg: &Expr,
  k_arg: &Expr,
  bits: usize,
  rm: astro_float::RoundingMode,
) -> Option<astro_float::BigFloat> {
  let (coeffs, is_real, re0, _im0) = numbered_root(poly_arg, k_arg)?;
  if !is_real {
    return None;
  }
  Some(refine_real_root(&coeffs, re0, bits, rm))
}

/// Newton-refine the real root seed `re0` of the integer polynomial
/// `coeffs_i` to `bits` of working precision.
fn refine_real_root(
  coeffs: &[RootCoefficient],
  re0: f64,
  bits: usize,
  rm: astro_float::RoundingMode,
) -> astro_float::BigFloat {
  use astro_float::BigFloat;
  // A couple of guard words above the target precision so the Newton
  // iterates (and the Horner evaluation of p/p' at each step) don't lose
  // the last few bits to rounding before the final result is rounded down
  // to `bits`.
  let wbits = bits + 64;
  let coeffs_bf: Vec<BigFloat> =
    coeffs.iter().map(|c| c.to_bigfloat(wbits, rm)).collect();
  let n = coeffs_bf.len() - 1;
  let eval = |x: &BigFloat| -> (BigFloat, BigFloat) {
    // Horner's method for p(x) and, alongside it, p'(x) via the standard
    // simultaneous evaluation (b_n = a_n, b_{k} = a_k + x*b_{k+1}; p' is
    // built from the b's excluding the constant term).
    let mut p = coeffs_bf[n].clone();
    let mut dp = BigFloat::from_i32(0, wbits);
    for k in (0..n).rev() {
      dp = dp.mul(x, wbits, rm).add(&p, wbits, rm);
      p = p.mul(x, wbits, rm).add(&coeffs_bf[k], wbits, rm);
    }
    (p, dp)
  };
  let mut x =
    crate::functions::math_ast::numerical::bigfloat_from_f64(re0, wbits);
  // Newton's method roughly doubles the number of correct digits per step;
  // starting from a machine-precision (~53-bit) seed, enough steps to
  // double past `wbits` covers any working precision this function is
  // called with.
  let iterations = (wbits as f64 / 40.0).log2().ceil().max(1.0) as usize + 4;
  for _ in 0..iterations {
    let (p, dp) = eval(&x);
    if dp.is_zero() {
      break;
    }
    x = x.sub(&p.div(&dp, wbits, rm), wbits, rm);
  }
  x
}

/// Arbitrary-precision complex `Root[f, k]`: Newton's method on the
/// complex plane from the machine-precision seed, in `astro_float`
/// arithmetic, the complex counterpart of [`root_n_eval_arbitrary`].
pub(crate) fn root_n_eval_arbitrary_complex(
  poly_arg: &Expr,
  k_arg: &Expr,
  bits: usize,
  rm: astro_float::RoundingMode,
) -> Option<(astro_float::BigFloat, astro_float::BigFloat)> {
  use astro_float::BigFloat;
  let (coeffs, _, re0, im0) = numbered_root(poly_arg, k_arg)?;
  let wbits = bits + 64;
  let coeffs: Vec<BigFloat> =
    coeffs.iter().map(|c| c.to_bigfloat(wbits, rm)).collect();
  let n = coeffs.len() - 1;
  let zero = || BigFloat::from_i32(0, wbits);
  let mul = |(a, b): (&BigFloat, &BigFloat), (c, d): (&BigFloat, &BigFloat)| {
    (
      a.mul(c, wbits, rm).sub(&b.mul(d, wbits, rm), wbits, rm),
      a.mul(d, wbits, rm).add(&b.mul(c, wbits, rm), wbits, rm),
    )
  };
  let mut x = (
    crate::functions::math_ast::numerical::bigfloat_from_f64(re0, wbits),
    crate::functions::math_ast::numerical::bigfloat_from_f64(im0, wbits),
  );
  let iterations = (wbits as f64 / 40.0).log2().ceil().max(1.0) as usize + 4;
  for _ in 0..iterations {
    // Horner for p(x) and p'(x) together.
    let mut p = (coeffs[n].clone(), zero());
    let mut dp = (zero(), zero());
    for k in (0..n).rev() {
      let t = mul((&dp.0, &dp.1), (&x.0, &x.1));
      dp = (t.0.add(&p.0, wbits, rm), t.1.add(&p.1, wbits, rm));
      let t = mul((&p.0, &p.1), (&x.0, &x.1));
      p = (t.0.add(&coeffs[k], wbits, rm), t.1);
    }
    let denom =
      dp.0
        .mul(&dp.0, wbits, rm)
        .add(&dp.1.mul(&dp.1, wbits, rm), wbits, rm);
    if denom.is_zero() {
      break;
    }
    // p / p' = p · conj(p') / |p'|²
    let q = mul((&p.0, &p.1), (&dp.0, &dp.1.neg()));
    x = (
      x.0.sub(&q.0.div(&denom, wbits, rm), wbits, rm),
      x.1.sub(&q.1.div(&denom, wbits, rm), wbits, rm),
    );
  }
  Some(x)
}

/// Collect the free symbol names in `expr` (skipping the boolean/null
/// literals). Used to infer the root variable of an expression-form
/// `Root[x^3 - 2, k]`.
fn collect_expr_vars(
  expr: &Expr,
  vars: &mut std::collections::HashSet<String>,
) {
  match expr {
    Expr::Identifier(name)
      if name != "True" && name != "False" && name != "Null" =>
    {
      vars.insert(name.clone());
    }
    Expr::BinaryOp { left, right, .. } => {
      collect_expr_vars(left, vars);
      collect_expr_vars(right, vars);
    }
    Expr::UnaryOp { operand, .. } => collect_expr_vars(operand, vars),
    Expr::FunctionCall { args, .. } => {
      for a in args {
        collect_expr_vars(a, vars);
      }
    }
    Expr::List(items) => {
      for i in items {
        collect_expr_vars(i, vars);
      }
    }
    _ => {}
  }
}

/// Replace every `Slot(k)` in `expr` with `Identifier(name)`. A companion
/// to `substitute_variable` so `Function`-bodied polynomials in `#1` can
/// be passed through the named-variable polynomial helpers.
fn substitute_slot_with_identifier(expr: &Expr, k: usize, name: &str) -> Expr {
  match expr {
    Expr::Slot(n) if *n == k => id_expr(name),
    Expr::List(items) => Expr::List(
      items
        .iter()
        .map(|e| substitute_slot_with_identifier(e, k, name))
        .collect(),
    ),
    Expr::FunctionCall { name: fname, args } => Expr::FunctionCall {
      name: fname.clone(),
      args: args
        .iter()
        .map(|e| substitute_slot_with_identifier(e, k, name))
        .collect(),
    },
    Expr::BinaryOp { op, left, right } => binop(
      *op,
      substitute_slot_with_identifier(left, k, name),
      substitute_slot_with_identifier(right, k, name),
    ),
    Expr::UnaryOp { op, operand } => Expr::UnaryOp {
      op: *op,
      operand: Box::new(substitute_slot_with_identifier(operand, k, name)),
    },
    _ => expr.clone(),
  }
}

/// Smith's complex division `a / b`, which avoids squaring `|b|` (that
/// overflows for high-degree polynomials with large roots).
fn complex_div_smith(a: (f64, f64), b: (f64, f64)) -> (f64, f64) {
  let ((ar, ai), (br, bi)) = (a, b);
  if br.abs() >= bi.abs() {
    let t = bi / br;
    let d = br + bi * t;
    ((ar + ai * t) / d, (ai - ar * t) / d)
  } else {
    let t = br / bi;
    let d = br * t + bi;
    ((ar * t + ai) / d, (ai * t - ar) / d)
  }
}

/// The Newton ratio `p(z) / p'(z)` of a real-coefficient polynomial at a
/// complex point, or None where `p'(z)` vanishes.
///
/// `z^n` overflows f64 far from the origin for high degrees, turning the
/// plain quotient into `inf / inf`. There the ratio is taken through the
/// reversed polynomial `q(w) = w^n p(1/w)` at `w = 1/z`, which stays bounded:
/// `p'(z) / p(z) = w (n - w q'(w) / q(w))`.
fn newton_ratio_complex(
  coeffs: &[f64],
  zr: f64,
  zi: f64,
) -> Option<(f64, f64)> {
  let (pr, pi_) = poly_eval_complex(coeffs, zr, zi);
  let (dr, di) = poly_deriv_eval_complex(coeffs, zr, zi);
  if pr.is_finite() && pi_.is_finite() && dr.is_finite() && di.is_finite() {
    if dr == 0.0 && di == 0.0 {
      return None;
    }
    return Some(complex_div_smith((pr, pi_), (dr, di)));
  }
  let n = (coeffs.len() - 1) as f64;
  let reversed: Vec<f64> = coeffs.iter().rev().copied().collect();
  let (wr, wi) = complex_div_smith((1.0, 0.0), (zr, zi));
  let q = poly_eval_complex(&reversed, wr, wi);
  let dq = poly_deriv_eval_complex(&reversed, wr, wi);
  if q == (0.0, 0.0) {
    return None;
  }
  // t = w q'(w) / q(w)
  let (tr, ti) =
    complex_div_smith((dq.0 * wr - dq.1 * wi, dq.0 * wi + dq.1 * wr), q);
  // p'/p = w (n - t)
  let (ur, ui) = (n - tr, -ti);
  let ratio = (wr * ur - wi * ui, wr * ui + wi * ur);
  if ratio == (0.0, 0.0) || !ratio.0.is_finite() || !ratio.1.is_finite() {
    return None;
  }
  Some(complex_div_smith((1.0, 0.0), ratio))
}

/// Aberth's method for finding all complex roots of a real-coefficient
/// polynomial `p(x) = c_0 + c_1 x + … + c_n x^n`. Returns a vector of
/// `(re, im)` pairs of length `n` (degree of polynomial).
/// Whether the integer polynomial `coeffs` (index = degree) has no
/// repeated root, i.e. is coprime to its derivative. The arbitrary-precision
/// root finder converges only linearly at a repeated root.
fn integer_polynomial_is_square_free(coeffs: &[num_bigint::BigInt]) -> bool {
  let x = "__square_free_x__";
  let poly = plus(
    coeffs
      .iter()
      .enumerate()
      .map(|(k, c)| {
        times(vec![
          crate::functions::math_ast::bigint_to_expr(c.clone()),
          pow(id_expr(x), Expr::Integer(k as i128)),
        ])
      })
      .collect(),
  );
  let derivative = call("D", vec![poly.clone(), id_expr(x)]);
  let gcd = call("PolynomialGCD", vec![poly, derivative]);
  matches!(
    crate::evaluator::evaluate_expr_to_expr(&call(
      "Exponent",
      vec![gcd, id_expr(x)]
    )),
    Ok(Expr::Integer(0))
  )
}

/// Whether every machine root of the integer polynomial `coeffs` is
/// accurate: the roots are pairwise distinct (the polynomials here are
/// square-free) and the Newton correction `p(z)/p'(z)`, evaluated with the
/// exact coefficients in extended precision, is below 1e-12 relative at
/// each. A cheap screen before the arbitrary-precision root finder.
fn machine_roots_are_accurate(
  coeffs: &[num_bigint::BigInt],
  machine: &[(f64, f64)],
) -> bool {
  use astro_float::{BigFloat, RoundingMode};
  let n = coeffs.len() - 1;
  if machine.len() != n {
    return false;
  }
  let scale = |z: (f64, f64)| 1.0 + z.0.hypot(z.1);
  for (i, a) in machine.iter().enumerate() {
    if !a.0.is_finite() || !a.1.is_finite() {
      return false;
    }
    for b in &machine[..i] {
      if (a.0 - b.0).hypot(a.1 - b.1) <= 1e-8 * scale(*a) {
        return false;
      }
    }
  }
  let rm = RoundingMode::ToEven;
  let max_bits = coeffs
    .iter()
    .map(num_bigint::BigInt::bits)
    .max()
    .unwrap_or(1) as usize;
  let bits = 128 + max_bits + 4 * n;
  let cf: Vec<BigFloat> = coeffs
    .iter()
    .map(|c| bigint_to_bigfloat(c, bits, rm))
    .collect();
  let zero = || BigFloat::from_i32(0, bits);
  machine.iter().all(|&(zr, zi)| {
    let z = (bigfloat_from_f64(zr, bits), bigfloat_from_f64(zi, bits));
    let mul = |a: &(BigFloat, BigFloat), b: &(BigFloat, BigFloat)| {
      (
        a.0
          .mul(&b.0, bits, rm)
          .sub(&a.1.mul(&b.1, bits, rm), bits, rm),
        a.0
          .mul(&b.1, bits, rm)
          .add(&a.1.mul(&b.0, bits, rm), bits, rm),
      )
    };
    let mut p = (cf[n].clone(), zero());
    let mut dp = (zero(), zero());
    for c in cf[..n].iter().rev() {
      let t = mul(&dp, &z);
      dp = (t.0.add(&p.0, bits, rm), t.1.add(&p.1, bits, rm));
      let t = mul(&p, &z);
      p = (t.0.add(c, bits, rm), t.1);
    }
    let to = |x: &BigFloat| bigfloat_to_f64_approx(x).unwrap_or(f64::NAN);
    // |p| / |p'| through the larger part, to stay in range.
    let mag = |c: &(BigFloat, BigFloat)| {
      let (re, im) = (c.0.abs(), c.1.abs());
      if re.cmp(&im).is_some_and(|o| o >= 0) {
        re
      } else {
        im
      }
    };
    let pm = mag(&p);
    let dm = mag(&dp);
    if pm.is_zero() {
      return true;
    }
    if dm.is_zero() {
      return false;
    }
    let ratio = to(&pm.div(&dm, bits, rm));
    ratio.is_finite() && ratio * 2.0 <= 1e-12 * scale((zr, zi))
  })
}

/// All roots of the integer polynomial `coeffs` (index = degree, nonzero
/// leading and constant coefficients, square-free) to machine precision.
///
/// Machine arithmetic cannot do this for an ill-conditioned polynomial: the
/// rounded coefficients of `Product[x - k, {k, 1, 20}]` already move its
/// larger roots off the real axis. Aberth's iteration therefore runs in
/// `astro_float` arithmetic, at a precision that grows with the degree and
/// the coefficient size, and the converged roots are rounded to doubles; a
/// real polynomial's real roots come out with a vanishing imaginary part
/// and are made exactly real, the others in conjugate pairs. `None` when
/// the iteration does not converge.
pub(crate) fn exact_polynomial_roots(
  coeffs: &[num_bigint::BigInt],
) -> Option<Vec<(f64, f64)>> {
  use astro_float::{BigFloat, RoundingMode};
  use num_traits::{Signed, ToPrimitive, Zero};
  let n = coeffs.len().checked_sub(1)?;
  if n == 0 || coeffs[n].is_zero() || coeffs[0].is_zero() {
    return None;
  }
  let rm = RoundingMode::ToEven;
  let max_bits = coeffs
    .iter()
    .map(num_bigint::BigInt::bits)
    .max()
    .unwrap_or(1) as usize;
  let bits = (128 + 8 * n + 2 * max_bits).min(8192);
  let cf: Vec<BigFloat> = coeffs
    .iter()
    .map(|c| bigint_to_bigfloat(c, bits, rm))
    .collect();
  type C = (BigFloat, BigFloat);
  let add = |a: &C, b: &C| (a.0.add(&b.0, bits, rm), a.1.add(&b.1, bits, rm));
  let sub = |a: &C, b: &C| (a.0.sub(&b.0, bits, rm), a.1.sub(&b.1, bits, rm));
  let mul = |a: &C, b: &C| {
    (
      a.0
        .mul(&b.0, bits, rm)
        .sub(&a.1.mul(&b.1, bits, rm), bits, rm),
      a.0
        .mul(&b.1, bits, rm)
        .add(&a.1.mul(&b.0, bits, rm), bits, rm),
    )
  };
  let div = |a: &C, b: &C| -> Option<C> {
    let d = b
      .0
      .mul(&b.0, bits, rm)
      .add(&b.1.mul(&b.1, bits, rm), bits, rm);
    if d.is_zero() {
      return None;
    }
    let num = mul(a, &(b.0.clone(), b.1.neg()));
    Some((num.0.div(&d, bits, rm), num.1.div(&d, bits, rm)))
  };
  let zero = || BigFloat::from_i32(0, bits);
  let one: C = (BigFloat::from_i32(1, bits), zero());
  let abs_f64 = |a: &C| {
    let re = bigfloat_to_f64_approx(&a.0).unwrap_or(f64::INFINITY);
    let im = bigfloat_to_f64_approx(&a.1).unwrap_or(f64::INFINITY);
    re.hypot(im)
  };
  // Initial guesses on a circle of the Cauchy radius, off the real axis.
  let lead = coeffs[n].abs().to_f64()?;
  let radius = 1.0
    + coeffs[..n]
      .iter()
      .filter_map(|c| c.abs().to_f64())
      .map(|c| c / lead)
      .fold(0.0f64, f64::max);
  if !radius.is_finite() {
    return None;
  }
  let mut z: Vec<C> = (0..n)
    .map(|k| {
      let angle =
        2.0 * std::f64::consts::PI * k as f64 / n as f64 + 0.4 / n as f64;
      (
        bigfloat_from_f64(radius * angle.cos(), bits),
        bigfloat_from_f64(radius * angle.sin(), bits),
      )
    })
    .collect();
  let tolerance = 2f64.powi(-((bits / 2) as i32).min(1000));
  for _ in 0..(200 + 20 * n) {
    let mut max_step: f64 = 0.0;
    for k in 0..n {
      // p(z) and p'(z) by Horner.
      let mut p: C = (cf[n].clone(), zero());
      let mut dp: C = (zero(), zero());
      for c in cf[..n].iter().rev() {
        dp = add(&mul(&dp, &z[k]), &p);
        p = mul(&p, &z[k]);
        p.0 = p.0.add(c, bits, rm);
      }
      if p.0.is_zero() && p.1.is_zero() {
        continue;
      }
      let Some(w) = div(&p, &dp) else {
        continue;
      };
      let mut sum: C = (zero(), zero());
      for (j, zj) in z.iter().enumerate() {
        if j != k
          && let Some(r) = div(&one, &sub(&z[k], zj))
        {
          sum = add(&sum, &r);
        }
      }
      let Some(step) = div(&w, &sub(&one, &mul(&w, &sum))) else {
        continue;
      };
      let size = abs_f64(&step) / (1.0 + abs_f64(&z[k]));
      max_step = max_step.max(size);
      z[k] = sub(&z[k], &step);
    }
    if !max_step.is_finite() {
      return None;
    }
    if max_step < tolerance {
      let real_cut = 2f64.powi(-((bits / 3) as i32).min(1000));
      let mut roots: Vec<(f64, f64)> = z
        .iter()
        .map(|r| {
          let re = bigfloat_to_f64_approx(&r.0).unwrap_or(f64::NAN);
          let im = bigfloat_to_f64_approx(&r.1).unwrap_or(f64::NAN);
          if im.abs() <= real_cut * (1.0 + re.abs()) {
            (re, 0.0)
          } else {
            (re, im)
          }
        })
        .collect();
      if roots
        .iter()
        .any(|(re, im)| !re.is_finite() || !im.is_finite())
      {
        return None;
      }
      // The conjugate of each non-real root is the root closest to its
      // mirror image; give the pair exactly mirrored parts.
      for i in 0..roots.len() {
        let (re, im) = roots[i];
        if im <= 0.0 {
          continue;
        }
        if let Some(j) = (0..roots.len())
          .filter(|&j| j != i && roots[j].1 < 0.0)
          .min_by(|&a, &b| {
            let d = |j: usize| (roots[j].0 - re).hypot(roots[j].1 + im);
            d(a).total_cmp(&d(b))
          })
        {
          roots[j] = (re, -im);
        }
      }
      return Some(roots);
    }
  }
  None
}

pub(crate) fn aberth_complex_roots(coeffs: &[f64]) -> Vec<(f64, f64)> {
  let n = coeffs.len() - 1;
  if n == 0 {
    return vec![];
  }
  if coeffs[n].abs() < 1e-300 {
    return vec![];
  }
  // Cauchy bound on |roots|: 1 + max_{i<n} |c_i / c_n|.
  let lead = coeffs[n].abs();
  let r = 1.0
    + coeffs[..n]
      .iter()
      .map(|c| c.abs() / lead)
      .fold(0.0f64, f64::max);
  let pi = std::f64::consts::PI;
  // Initial guesses on the Cauchy circle, slightly off-axis.
  let mut zs: Vec<(f64, f64)> = (0..n)
    .map(|k| {
      let theta = 2.0 * pi * (k as f64 + 0.5) / (n as f64) + 0.7;
      (r * theta.cos(), r * theta.sin())
    })
    .collect();
  // Far-out starting points close in on the roots by a factor of about
  // `1 - 2/(n+1)` per sweep, so the sweep budget grows with the degree.
  for _ in 0..200 + 50 * n {
    let mut max_change: f64 = 0.0;
    let mut new_zs: Vec<(f64, f64)> = Vec::with_capacity(n);
    for k in 0..n {
      let (zr, zi) = zs[k];
      let Some((qr, qi)) = newton_ratio_complex(coeffs, zr, zi) else {
        new_zs.push((zr, zi));
        continue;
      };
      // sum_{j != k} 1 / (z_k - z_j)
      let mut sr = 0.0f64;
      let mut si = 0.0f64;
      for j in 0..n {
        if j == k {
          continue;
        }
        let dxr = zr - zs[j].0;
        let dxi = zi - zs[j].1;
        let d = dxr * dxr + dxi * dxi;
        if d < 1e-300 {
          continue;
        }
        sr += dxr / d;
        si += -dxi / d;
      }
      // Aberth: z_new = z - q / (1 - q*sum)
      let qsr = qr * sr - qi * si;
      let qsi = qr * si + qi * sr;
      let denr = 1.0 - qsr;
      let deni = -qsi;
      let dnorm = denr * denr + deni * deni;
      if dnorm < 1e-300 {
        new_zs.push((zr, zi));
        continue;
      }
      // q / (1 - q*sum)
      let dxr = (qr * denr + qi * deni) / dnorm;
      let dxi = (qi * denr - qr * deni) / dnorm;
      let new_zr = zr - dxr;
      let new_zi = zi - dxi;
      let change = (dxr * dxr + dxi * dxi).sqrt();
      if change > max_change {
        max_change = change;
      }
      new_zs.push((new_zr, new_zi));
    }
    zs = new_zs;
    if max_change < 1e-13 {
      break;
    }
  }
  polish_and_pair_roots(coeffs, &mut zs);
  zs
}

/// Shared final step of the numeric polynomial root finders: Newton-polish
/// every root, snap fp noise to exact zeros and turn near-conjugate pairs into
/// exact mirrors of each other.
///
/// Both root finders (Durand-Kerner in `polynomial_ast::solve` and Aberth
/// here) end with this so `NRoots`, `NSolve` and `N[Root[…]]` report the same
/// digits for the same polynomial. Exact conjugate pairs matter beyond
/// cosmetics: a quadrature that sums a conjugate-symmetric set of terms then
/// cancels its imaginary part exactly instead of leaving a residue that
/// `Chop` cannot remove.
///
/// `coeffs[i]` is the coefficient of `x^i`.
pub fn polish_and_pair_roots(coeffs: &[f64], roots: &mut [(f64, f64)]) {
  let n = coeffs.len().saturating_sub(1);
  if n == 0 || coeffs[n].abs() < 1e-300 {
    return;
  }
  // Monic form: divide by the leading coefficient so the residual |p(z)|
  // compared across iterates is on a fixed scale.
  let lc = coeffs[n];
  let monic: Vec<f64> = coeffs.iter().map(|c| c / lc).collect();

  // Horner with FMA — more accurate near a root, which lets the polish step
  // tell the correctly-rounded f64 from its neighbor.
  let eval_p = |zr: f64, zi: f64| -> (f64, f64) {
    let mut re = monic[n];
    let mut im = 0.0;
    for k in (0..n).rev() {
      let neg_im: f64 = -im;
      let nr = re.mul_add(zr, neg_im.mul_add(zi, monic[k]));
      let ni = re.mul_add(zi, im * zr);
      re = nr;
      im = ni;
    }
    (re, im)
  };
  let eval_dp = |zr: f64, zi: f64| -> (f64, f64) {
    let mut re = (n as f64) * monic[n];
    let mut im = 0.0;
    for k in (1..n).rev() {
      let nr = re * zr - im * zi + (k as f64) * monic[k];
      let ni = re * zi + im * zr;
      re = nr;
      im = ni;
    }
    (re, im)
  };

  // Newton steps, keeping the iterate with the smallest |p(z)|: near the root
  // Newton may oscillate between two adjacent f64 values (both equally good).
  // Polishing only refines a root: an iterate that ends nearer another
  // root's starting point than its own has left for that root (as one copy
  // of a repeated root, scattered by rounding, can), so it is dropped and
  // the root keeps its start.
  let starts = roots.to_vec();
  let dist = |a: (f64, f64), b: (f64, f64)| (a.0 - b.0).hypot(a.1 - b.1);
  for (index, slot) in roots.iter_mut().enumerate() {
    let (mut zr, mut zi) = *slot;
    let (mut best_zr, mut best_zi) = (zr, zi);
    let (pr0, pi0) = eval_p(zr, zi);
    let mut best_err = pr0.hypot(pi0);
    for _ in 0..30 {
      let (pr, pi) = eval_p(zr, zi);
      let (dr, di) = eval_dp(zr, zi);
      let denom = dr * dr + di * di;
      if denom < 1e-300 {
        break;
      }
      zr -= (pr * dr + pi * di) / denom;
      zi -= (pi * dr - pr * di) / denom;
      let (npr, npi) = eval_p(zr, zi);
      let err = npr.hypot(npi);
      if err < best_err {
        best_err = err;
        best_zr = zr;
        best_zi = zi;
      }
      if err == 0.0 {
        break;
      }
    }
    let polished = (best_zr, best_zi);
    let own = dist(polished, starts[index]);
    let strayed = starts
      .iter()
      .enumerate()
      .any(|(other, &start)| other != index && dist(polished, start) < own);
    if !strayed {
      *slot = polished;
    }
  }

  merge_multiple_root_clusters(&monic, roots);

  // Snap to real / round trailing fp noise.
  for (r, i) in roots.iter_mut() {
    let mag = r.hypot(*i).max(1.0);
    if i.abs() < 1e-12 * mag {
      *i = 0.0;
    }
    if r.abs() < 1e-12 * mag {
      *r = 0.0;
    }
  }

  // Match conjugate pairs: two roots sharing a real part and carrying opposite
  // imaginary parts (within tolerance) become exact mirrors. Each root joins at
  // most one pair, and two real roots are never paired with each other — for
  // real coefficients a genuine pair always has a non-zero imaginary part.
  let snap_eps = 1e-9;
  let mut paired = vec![false; roots.len()];
  for k in 0..roots.len() {
    if paired[k] || roots[k].1 == 0.0 {
      continue;
    }
    for j in (k + 1)..roots.len() {
      if paired[j] || roots[j].1 == 0.0 {
        continue;
      }
      if (roots[k].0 - roots[j].0).abs() < snap_eps
        && (roots[k].1 + roots[j].1).abs() < snap_eps
      {
        let avg = f64::midpoint(roots[k].0, roots[j].0);
        let mag = f64::midpoint(roots[k].1.abs(), roots[j].1.abs());
        let k_negative = roots[k].1 < 0.0;
        roots[k] = (avg, if k_negative { -mag } else { mag });
        roots[j] = (avg, if k_negative { mag } else { -mag });
        paired[k] = true;
        paired[j] = true;
        break;
      }
    }
  }
}

/// Coefficients of the `j`-th derivative of the polynomial `coeffs`
/// (`coeffs[i]` is the coefficient of x^i).
fn poly_derivative_coeffs(coeffs: &[f64], j: usize) -> Vec<f64> {
  (j..coeffs.len())
    .map(|i| {
      let falling = ((i - j + 1)..=i).fold(1.0_f64, |acc, k| acc * k as f64);
      falling * coeffs[i]
    })
    .collect()
}

/// `Σ |c_i| |z|^i`, the size of the terms that `Σ c_i z^i` sums: the
/// scale its rounding error is measured against.
fn poly_abs_scale(coeffs: &[f64], z: (f64, f64)) -> f64 {
  let r = z.0.hypot(z.1);
  coeffs
    .iter()
    .rev()
    .fold(0.0_f64, |acc, c| acc * r + c.abs())
}

/// Collapse the clusters a repeated root leaves behind into that root.
///
/// In machine arithmetic a root of multiplicity m is only determined to
/// about eps^(1/m): a simultaneous root finder returns m points scattered on
/// a small circle around it (the 9-fold root 3.7 of
/// `(z - 3.7)^9 (z^2 + 1)` lands up to 0.1 away). wolframscript reports the
/// root itself m times. A group of nearby roots is merged when the point
/// it shrinks to — the simple root of `p^(m-1)` near the group's centroid —
/// annihilates `p, p', …, p^(m-1)` to rounding level, which distinct close
/// roots never do. A group that fails the test sheds its outermost member
/// and is tried again.
fn merge_multiple_root_clusters(monic: &[f64], roots: &mut [(f64, f64)]) {
  let n = roots.len();
  if n < 2 || monic.len() != n + 1 {
    return;
  }
  let dist = |a: (f64, f64), b: (f64, f64)| (a.0 - b.0).hypot(a.1 - b.1);
  // Single-linkage groups of roots closer than a tenth of their size.
  let mut group = vec![usize::MAX; n];
  let mut groups: Vec<Vec<usize>> = Vec::new();
  for start in 0..n {
    if group[start] != usize::MAX {
      continue;
    }
    let id = groups.len();
    group[start] = id;
    let mut members = vec![start];
    let mut k = 0;
    while k < members.len() {
      let a = roots[members[k]];
      for j in 0..n {
        if group[j] == usize::MAX {
          let b = roots[j];
          let size = a.0.hypot(a.1).max(b.0.hypot(b.1)).max(1.0);
          if dist(a, b) < 0.1 * size {
            group[j] = id;
            members.push(j);
          }
        }
      }
      k += 1;
    }
    groups.push(members);
  }

  let derivatives: Vec<Vec<f64>> =
    (0..=n).map(|j| poly_derivative_coeffs(monic, j)).collect();
  let div = |a: (f64, f64), b: (f64, f64)| {
    let d = b.0 * b.0 + b.1 * b.1;
    ((a.0 * b.0 + a.1 * b.1) / d, (a.1 * b.0 - a.0 * b.1) / d)
  };
  // The point a group of `m` roots shrinks to, if it is an m-fold root.
  let fold = |roots: &[(f64, f64)], members: &[usize]| -> Option<(f64, f64)> {
    let m = members.len();
    let mut c = members.iter().fold((0.0, 0.0), |acc, &k| {
      (acc.0 + roots[k].0, acc.1 + roots[k].1)
    });
    c = (c.0 / m as f64, c.1 / m as f64);
    let radius = members
      .iter()
      .map(|&k| dist(roots[k], c))
      .fold(0.0_f64, f64::max);
    let start = c;
    // Newton on p^(m-1), which has a simple root at an m-fold root of p.
    let (f, df) = (&derivatives[m - 1], &derivatives[m]);
    for _ in 0..20 {
      let fv = poly_eval_complex(f, c.0, c.1);
      let dv = poly_eval_complex(df, c.0, c.1);
      if dv.0.hypot(dv.1) < 1e-300 {
        break;
      }
      let step = div(fv, dv);
      c = (c.0 - step.0, c.1 - step.1);
      if step.0.hypot(step.1) <= 1e-16 * c.0.hypot(c.1).max(1.0) {
        break;
      }
    }
    // The group's own spread understates how far its centroid can sit from
    // the root (all members may lean the same way), so Newton may move it
    // up to the grouping distance.
    let size = start.0.hypot(start.1).max(1.0);
    if dist(c, start) > (2.0 * radius).max(0.1 * size) {
      return None;
    }
    let annihilates = derivatives[..m].iter().all(|d| {
      let v = poly_eval_complex(d, c.0, c.1);
      v.0.hypot(v.1) <= 1e-11 * poly_abs_scale(d, c)
    });
    annihilates.then_some(c)
  };

  // The `m` members of `pool` nearest to `z`.
  let nearest =
    |roots: &[(f64, f64)], pool: &[usize], z: (f64, f64), m: usize| {
      let mut sorted = pool.to_vec();
      sorted.sort_by(|&a, &b| dist(roots[a], z).total_cmp(&dist(roots[b], z)));
      sorted.truncate(m);
      sorted
    };
  for mut pending in groups {
    // The highest multiplicity first: a lower one would fold an m-fold root
    // through a multiple root of p^(k-1), which Newton resolves poorly, and
    // would leave the rest of its copies behind.
    'group: while pending.len() > 1 {
      let m_total = pending.len() as f64;
      let centroid = pending.iter().fold((0.0, 0.0), |acc, &k| {
        (acc.0 + roots[k].0 / m_total, acc.1 + roots[k].1 / m_total)
      });
      for m in (2..=pending.len()).rev() {
        let start = nearest(roots, &pending, centroid, m);
        if let Some(c) = fold(roots, &start) {
          let chosen = nearest(roots, &pending, c, m);
          for &k in &chosen {
            roots[k] = c;
          }
          pending.retain(|k| !chosen.contains(k));
          continue 'group;
        }
      }
      break;
    }
  }
}

/// Horner-style polynomial evaluation at a complex point `z = zr + i*zi`.
fn poly_eval_complex(coeffs: &[f64], zr: f64, zi: f64) -> (f64, f64) {
  let mut rr = 0.0f64;
  let mut ri = 0.0f64;
  for &c in coeffs.iter().rev() {
    // r = r * z + c
    let nr = rr * zr - ri * zi + c;
    let ni = rr * zi + ri * zr;
    rr = nr;
    ri = ni;
  }
  (rr, ri)
}

/// Evaluate `p'(z)` at a complex point `z`. `p'(x) = sum_{k>=1} k * c_k *
/// x^(k-1)`.
fn poly_deriv_eval_complex(coeffs: &[f64], zr: f64, zi: f64) -> (f64, f64) {
  if coeffs.len() < 2 {
    return (0.0, 0.0);
  }
  let dcoeffs: Vec<f64> =
    (1..coeffs.len()).map(|k| (k as f64) * coeffs[k]).collect();
  poly_eval_complex(&dcoeffs, zr, zi)
}

/// Apply a simple unary numeric function (or a `Function` body) to a
/// complex argument. Supports `Sin`, `Cos`, `Tan`, `Exp`, `Log`, `Identity`,
/// and arbitrary `Function`-bodied expressions in #1 by substituting the
/// complex value back through the symbolic evaluator.
fn apply_fn_to_complex(fnexpr: &Expr, zr: f64, zi: f64) -> Option<(f64, f64)> {
  match fnexpr {
    Expr::Identifier(s) => match s.as_str() {
      "Sin" => Some(complex_sin(zr, zi)),
      "Cos" => Some(complex_cos(zr, zi)),
      "Identity" => Some((zr, zi)),
      _ => None,
    },
    Expr::Function { body } => {
      // Substitute Slot(1) → Complex[zr, zi] and evaluate symbolically.
      let value = if zi.abs() < 1e-300 {
        Expr::Real(zr)
      } else {
        call("Complex", vec![Expr::Real(zr), Expr::Real(zi)])
      };
      let substituted = crate::syntax::substitute_slots(body, &[value]);
      let evaluated =
        crate::evaluator::evaluate_expr_to_expr(&substituted).ok()?;
      let n_form = n_eval(&evaluated).ok()?;
      complex_from_expr(&n_form)
        .or_else(|| super::numeric_utils::try_extract_complex_float(&n_form))
    }
    _ => None,
  }
}

/// Convert an evaluated numeric expression into a `(re, im)` pair when
/// possible. Recognizes plain Reals, Complex[a, b], and Plus[real, im*I]
/// shapes.
fn complex_from_expr(e: &Expr) -> Option<(f64, f64)> {
  match e {
    Expr::Real(v) => Some((*v, 0.0)),
    Expr::Integer(n) => Some((*n as f64, 0.0)),
    Expr::FunctionCall { name, args }
      if name == "Complex" && args.len() == 2 =>
    {
      let r = match &args[0] {
        Expr::Real(v) => *v,
        Expr::Integer(n) => *n as f64,
        _ => return None,
      };
      let i = match &args[1] {
        Expr::Real(v) => *v,
        Expr::Integer(n) => *n as f64,
        _ => return None,
      };
      Some((r, i))
    }
    Expr::FunctionCall { name, args } if name == "Plus" => {
      let mut re = 0.0;
      let mut im = 0.0;
      for a in args {
        if let Some((r, i)) = complex_from_expr(a) {
          re += r;
          im += i;
        } else {
          im += imaginary_coeff(a)?;
        }
      }
      Some((re, im))
    }
    Expr::Identifier(s) if s == "I" => Some((0.0, 1.0)),
    // Times of (possibly complex) factors: multiply through using
    // (a+bi)(c+di) = (ac-bd) + (ad+bc)i, recursively. Enables shapes
    // like `Times[Plus[real, im*I], Complex[…, …]]` produced by `N[]`
    // on a rational of complex inputs to collapse to a single complex.
    Expr::FunctionCall { name, args }
      if name == "Times" && !args.is_empty() =>
    {
      let mut re = 1.0f64;
      let mut im = 0.0f64;
      for a in args {
        let (ar, ai) = complex_from_expr(a)?;
        let (nr, ni) = (re * ar - im * ai, re * ai + im * ar);
        re = nr;
        im = ni;
      }
      Some((re, im))
    }
    _ => imaginary_coeff(e).map(|im| (0.0, im)),
  }
}

/// Recognize `Times[real, I]` (in either nesting) and return the real
/// coefficient.
fn imaginary_coeff(e: &Expr) -> Option<f64> {
  if let Expr::FunctionCall { name, args } = e
    && name == "Times"
  {
    let mut coef = 1.0f64;
    let mut has_i = false;
    for a in args {
      match a {
        Expr::Identifier(s) if s == "I" => has_i = true,
        Expr::Real(v) => coef *= *v,
        Expr::Integer(n) => coef *= *n as f64,
        _ => return None,
      }
    }
    if has_i {
      return Some(coef);
    }
  }
  None
}

fn complex_sin(zr: f64, zi: f64) -> (f64, f64) {
  // Sin(a + bi) = Sin(a) Cosh(b) + i Cos(a) Sinh(b)
  (zr.sin() * zi.cosh(), zr.cos() * zi.sinh())
}

fn complex_cos(zr: f64, zi: f64) -> (f64, f64) {
  // Cos(a + bi) = Cos(a) Cosh(b) - i Sin(a) Sinh(b)
  (zr.cos() * zi.cosh(), -zr.sin() * zi.sinh())
}

/// The cosine-sum windows: w(x) = Σ aₖ Cos[2πkx] on [-1/2, 1/2], zero
/// outside, with the exact rational coefficients wolframscript uses (all
/// with plus signs — negative lobes come from coefficient magnitudes, e.g.
/// FlatTopWindow[1/4] = -54736843/1000000000). Exact arguments build the
/// sum symbolically so the trig tables produce exact rationals and radical
/// forms; Real arguments evaluate in floating point. Symbolic arguments
/// stay unevaluated, like wolframscript.
pub fn cosine_sum_window_ast(
  name: &str,
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  let unevaluated = || unevaluated(name, args);
  if args.len() != 1 {
    return Ok(unevaluated());
  }
  // (numerators for a0, a1, …; common denominator)
  let (numerators, denom): (&[i128], i128) = match name {
    "BlackmanHarrisWindow" => (&[35875, 48829, 14128, 1168], 100000),
    "NuttallWindow" => (&[88942, 121849, 36058, 3151], 250000),
    "BlackmanNuttallWindow" => (&[3635819, 4891775, 1365995, 106411], 10000000),
    "FlatTopWindow" => (
      &[215578947, 416631580, 277263158, 83578947, 6947368],
      1000000000,
    ),
    // wolframscript's KaiserBesselWindow is this rational 4-term
    // cosine-sum approximation (fitted exactly from its outputs).
    "KaiserBesselWindow" => (&[402, 498, 99, 1], 1000),
    _ => return Ok(unevaluated()),
  };

  let Some(x) = try_eval_to_f64(&args[0]) else {
    return Ok(unevaluated());
  };
  let is_real = matches!(&args[0], Expr::Real(_) | Expr::BigFloat(..));
  if x.abs() > 0.5 {
    return Ok(if is_real {
      Expr::Real(0.0)
    } else {
      Expr::Integer(0)
    });
  }
  if is_real {
    // Integer-numerator terms summed in coefficient order, divided once at
    // the end. This matches wolframscript's machine values at most tested
    // points; the remaining last-ULP drift at some arguments is the known
    // summation-order/libm divergence class (no single ordering reproduces
    // wolframscript everywhere — reverse and value-sorted orders each fix
    // some points while breaking others).
    let pi = std::f64::consts::PI;
    let val: f64 = numerators
      .iter()
      .enumerate()
      .map(|(k, &n)| n as f64 * (2.0 * pi * k as f64 * x).cos())
      .sum::<f64>()
      / denom as f64;
    return Ok(Expr::Real(val));
  }

  // Exact argument: build Σ (nₖ/d) Cos[2πk x] and let the evaluator's exact
  // trig tables fold it (rational at the common grid points, radicals
  // elsewhere).
  let rational = |n: i128, d: i128| {
    call("Rational", vec![Expr::Integer(n), Expr::Integer(d)])
  };
  let terms: Vec<Expr> = numerators
    .iter()
    .enumerate()
    .map(|(k, &n)| {
      if k == 0 {
        rational(n, denom)
      } else {
        times(vec![
          rational(n, denom),
          call1(
            "Cos",
            times(vec![
              Expr::Integer(2 * k as i128),
              id_expr("Pi"),
              args[0].clone(),
            ]),
          ),
        ])
      }
    })
    .collect();
  drop(terms);
  cosine_sum_over_denominator(numerators, denom, &args[0])
}

/// The value of `Σ nₖ Cos[2 Pi k x]/d` with the denominator kept outside.
fn cosine_sum_over_denominator(
  numerators: &[i128],
  denominator: i128,
  x: &Expr,
) -> Result<Expr, InterpreterError> {
  let terms = numerators
    .iter()
    .enumerate()
    .map(|(k, &n)| {
      times2(
        Expr::Integer(n),
        call1(
          "Cos",
          times(vec![Expr::Integer(2 * k as i128), id_expr("Pi"), x.clone()]),
        ),
      )
    })
    .collect();
  crate::evaluator::evaluate_expr_to_expr(&div2(
    plus(terms),
    Expr::Integer(denominator),
  ))
}

/// ListZTransform[{a0, a1, …}, z] — the finite Z transform
/// Sum[a_k z^(-k-n)] with the optional third argument n shifting the
/// starting index (default 0). An empty list gives {}; non-list first
/// arguments emit ::arg1 and echo, like wolframscript.
pub fn list_z_transform_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let uneval = || Ok(unevaluated("ListZTransform", args));
  let Expr::List(items) = &args[0] else {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      "ListZTransform::arg1: Expected a numeric array instead of ",
      &args[0],
      ".",
    ));
    return uneval();
  };
  if items.is_empty() {
    return Ok(Expr::List(vec![].into()));
  }
  // A number may take the place of the variable, no other expression.
  if !matches!(&args[1], Expr::Identifier(_))
    && !crate::functions::predicate_ast::is_numeric_q(&args[1])
  {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      "ListZTransform::ivar: ",
      &args[1],
      " is not a valid variable.",
    ));
    return uneval();
  }
  let shift: i128 = match args.get(2) {
    None => 0,
    Some(Expr::Integer(n)) => *n,
    Some(_) => return uneval(),
  };
  let terms: Vec<Expr> = items
    .iter()
    .enumerate()
    .map(|(k, a)| {
      times(vec![
        a.clone(),
        pow(args[1].clone(), Expr::Integer(-(k as i128) - shift)),
      ])
    })
    .collect();
  let sum = plus(terms);
  crate::evaluator::evaluate_expr_to_expr(&sum)
}

/// DiscreteHadamardTransform[list] — the sequency-ordered Walsh–Hadamard
/// transform: the input is zero-padded to the next power of two N, each
/// output is a ±-signed sum scaled by 1/Sqrt[N], and the rows come in
/// sequency (Walsh) order — natural row bitreverse(grayEncode(s)) for
/// output slot s, matching wolframscript. Exact input stays exact (odd
/// log2 sizes give radical forms like 15/(2*Sqrt[2])); non-numeric data
/// emits ::data.
pub fn discrete_hadamard_transform_ast(
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  let uneval = || Ok(unevaluated("DiscreteHadamardTransform", args));
  if args.len() != 1 {
    return uneval();
  }
  let data_err = || {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      "DiscreteHadamardTransform::data: ",
      &args[0],
      " is not a numerical array.",
    ));
    Ok(unevaluated("DiscreteHadamardTransform", args))
  };
  let Expr::List(items) = &args[0] else {
    return data_err();
  };
  if items.is_empty()
    || !items
      .iter()
      .all(|e| try_eval_to_f64(e).is_some_and(f64::is_finite))
  {
    return data_err();
  }
  let is_real = items
    .iter()
    .any(|e| matches!(e, Expr::Real(_) | Expr::BigFloat(..)));
  let mut bits = 0u32;
  while (1usize << bits) < items.len() {
    bits += 1;
  }
  let n = 1usize << bits;
  if n > 1 << 16 {
    return uneval();
  }
  // Natural-order row for sequency slot s: bitreverse(gray(s)).
  let natural_row = |s: usize| -> usize {
    let g = s ^ (s >> 1);
    let mut r = 0usize;
    for b in 0..bits {
      if g & (1 << b) != 0 {
        r |= 1 << (bits - 1 - b);
      }
    }
    r
  };
  let eval = crate::evaluator::evaluate_expr_to_expr;
  let mut out: Vec<Expr> = Vec::with_capacity(n);
  for s in 0..n {
    let r = natural_row(s);
    if is_real {
      let mut sum = 0.0f64;
      for (j, e) in items.iter().enumerate() {
        let v = try_eval_to_f64(e).unwrap_or(0.0);
        if (r & j).count_ones() % 2 == 0 {
          sum += v;
        } else {
          sum -= v;
        }
      }
      out.push(Expr::Real(sum / (n as f64).sqrt()));
    } else {
      let terms: Vec<Expr> = items
        .iter()
        .enumerate()
        .map(|(j, e)| {
          if (r & j).count_ones() % 2 == 0 {
            e.clone()
          } else {
            neg(e.clone())
          }
        })
        .collect();
      let scaled = times(vec![
        plus(terms),
        pow(
          Expr::Integer(n as i128),
          call("Rational", vec![Expr::Integer(-1), Expr::Integer(2)]),
        ),
      ]);
      out.push(eval(&scaled)?);
    }
  }
  Ok(Expr::List(out.into()))
}

/// CauchyWindow[x] / CauchyWindow[x, α] — 1/(1 + (2αx)²) on [-1/2, 1/2]
/// (default α = 3), zero outside; PoissonWindow[x] / [x, α] — E^(-2α|x|);
/// BartlettHannWindow[x] — 31/50 - (12/25)|x| + (19/50)Cos[2πx]. Exact
/// arguments evaluate symbolically (Poisson keeps wolframscript's
/// unfolded E^(-3/2) form); Reals numericize; symbolic arguments stay
/// unevaluated.
pub fn parametric_window_ast(
  name: &str,
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  let uneval = || Ok(unevaluated(name, args));
  let max_args = if name == "BartlettHannWindow" { 1 } else { 2 };
  if args.is_empty() || args.len() > max_args {
    return uneval();
  }
  let Some(x) = try_eval_to_f64(&args[0]) else {
    return uneval();
  };
  let is_real = matches!(&args[0], Expr::Real(_) | Expr::BigFloat(..))
    || matches!(args.get(1), Some(Expr::Real(_) | Expr::BigFloat(..)));
  if !x.is_finite() {
    return uneval();
  }
  if x.abs() > 0.5 {
    return Ok(if is_real {
      Expr::Real(0.0)
    } else {
      Expr::Integer(0)
    });
  }
  // The α parameter (Cauchy/Poisson only; default 3).
  let alpha_expr = args.get(1).cloned().unwrap_or(Expr::Integer(3));
  let Some(alpha) = try_eval_to_f64(&alpha_expr) else {
    return uneval();
  };
  let eval = crate::evaluator::evaluate_expr_to_expr;
  let rational = |p: i128, q: i128| {
    call("Rational", vec![Expr::Integer(p), Expr::Integer(q)])
  };
  if is_real {
    let pi = std::f64::consts::PI;
    let v = match name {
      "CauchyWindow" => 1.0 / (1.0 + (2.0 * alpha * x).powi(2)),
      "PoissonWindow" => (-2.0 * alpha * x.abs()).exp(),
      _ => {
        31.0 / 50.0 - 12.0 / 25.0 * x.abs() + 19.0 / 50.0 * (2.0 * pi * x).cos()
      }
    };
    return Ok(Expr::Real(v));
  }
  let expr = match name {
    // 1/(1 + (2 α x)²)
    "CauchyWindow" => pow(
      plus(vec![
        Expr::Integer(1),
        pow(
          times(vec![Expr::Integer(2), alpha_expr, args[0].clone()]),
          Expr::Integer(2),
        ),
      ]),
      Expr::Integer(-1),
    ),
    // E^(-2 α |x|)
    "PoissonWindow" => pow(
      id_expr("E"),
      times(vec![
        Expr::Integer(-2),
        alpha_expr,
        call1("Abs", args[0].clone()),
      ]),
    ),
    // 31/50 - (12/25)|x| + (19/50)Cos[2 π x]
    _ => plus(vec![
      rational(31, 50),
      times(vec![rational(-12, 25), call1("Abs", args[0].clone())]),
      times(vec![
        rational(19, 50),
        call1(
          "Cos",
          times(vec![Expr::Integer(2), id_expr("Pi"), args[0].clone()]),
        ),
      ]),
    ]),
  };
  let _ = alpha;
  eval(&expr)
}

#[cfg(test)]
mod fourier_result_tests {
  use super::*;

  #[test]
  fn direct_complex_matches_the_evaluated_form() {
    for (re, im) in [(1.5, 2.5), (-1.5, 2.5), (1.5, -2.5), (-3.0, -0.25)] {
      let direct = fourier_result_to_expr(re, im, false);
      let evaluated = crate::evaluator::evaluate_function_call_ast(
        "Complex",
        &[Expr::Real(re), Expr::Real(im)],
      )
      .unwrap();
      assert_eq!(
        format!("{direct:?}"),
        format!("{evaluated:?}"),
        "{re} + {im} I"
      );
    }
  }
}

#[cfg(test)]
mod compiled_complex_sum_tests {
  use super::*;

  #[test]
  fn compiles_a_complex_summand_and_matches_the_termwise_sum() {
    let f =
      crate::syntax::string_to_expr("0.5^(k - 1) Exp[N[I] (-2)^(k - 1) 1.3]")
        .unwrap();
    let probe = (1, complex_value_at(&f, "k", &Expr::Integer(1)).unwrap());
    let (re, im) =
      compiled_complex_sum(&f, "k", 1, 20, probe).expect("summand compiles");
    let mut expected = (0.0, 0.0);
    for k in 1..=20 {
      let (r, i) =
        complex_value_at(&f, "k", &Expr::Integer(k as i128)).unwrap();
      expected.0 += r;
      expected.1 += i;
    }
    assert!((re - expected.0).abs() < 1e-12, "{re} vs {}", expected.0);
    assert!((im - expected.1).abs() < 1e-12, "{im} vs {}", expected.1);
  }

  #[test]
  fn declines_a_summand_that_only_resolves_per_term() {
    // `EvenQ[k]` is False for a symbolic `k`, so evaluating the summand
    // with the index symbolic would drop the even terms' branch.
    let f =
      crate::syntax::string_to_expr("If[EvenQ[k], 2, 1] Exp[I k]").unwrap();
    let probe = (1, complex_value_at(&f, "k", &Expr::Integer(1)).unwrap());
    assert_eq!(compiled_complex_sum(&f, "k", 1, 21, probe), None);
  }

  #[test]
  fn accepts_symbols_with_numeric_values_only() {
    let f = crate::syntax::string_to_expr("Exp[I k]").unwrap();
    assert!(is_arithmetic_summand(&f, "k"));
    let g = crate::syntax::string_to_expr("g[k] Exp[I k]").unwrap();
    assert!(!is_arithmetic_summand(&g, "k"));
    let h = crate::syntax::string_to_expr("undefinedSymbol Exp[I k]").unwrap();
    assert!(!is_arithmetic_summand(&h, "k"));
  }

  #[test]
  fn declines_short_ranges() {
    let f = crate::syntax::string_to_expr("Exp[I k]").unwrap();
    let probe = (1, complex_value_at(&f, "k", &Expr::Integer(1)).unwrap());
    assert_eq!(compiled_complex_sum(&f, "k", 1, 3, probe), None);
  }
}

/// The binary exponent of a BigFloat (0 for zero).
fn bf_exponent(x: &astro_float::BigFloat) -> i64 {
  x.exponent().map_or(0, i64::from)
}

/// How wolframscript propagates the error of an arbitrary-precision complex
/// argument through a one-argument analytic function.
#[derive(Clone, Copy, PartialEq)]
enum ComplexErrorModel {
  /// First order through the Cauchy–Riemann Jacobian: with `f' = a + b I`
  /// and part errors `e_x`, `e_y`, the real part is off by
  /// `|a| e_x + |b| e_y` and the imaginary part by `|b| e_x + |a| e_y`.
  Jacobian,
  /// The error `|f'| √(e_x² + e_y²)` split evenly between the parts:
  /// `|f'| √(e_x² + e_y²) / √2` each.
  Isotropic,
}

/// The functions whose arbitrary-precision complex results match
/// wolframscript's precision tags, and the model each follows. The others
/// (Tan, the inverse functions, Zeta, Erf, …) compose their tags from
/// wolframscript's internal steps, which neither model reproduces.
fn complex_error_model(name: &str) -> Option<ComplexErrorModel> {
  match name {
    "Exp" | "Sin" | "Cos" | "Sinh" | "Cosh" => {
      Some(ComplexErrorModel::Jacobian)
    }
    "Log" => Some(ComplexErrorModel::Isotropic),
    "Tan" | "Cot" | "Sec" | "Csc" | "Tanh" | "Coth" | "Sech" | "Csch"
    | "ArcSin" | "ArcCos" | "ArcTan" | "ArcSinh" | "ArcCosh" | "ArcTanh"
    | "Gamma" | "Erf" | "Erfc" => Some(ComplexErrorModel::Jacobian),
    _ => None,
  }
}

/// The parts of an arbitrary-precision complex number `x + y I` with at
/// least one arbitrary-precision part and none of machine precision (which
/// would make the whole computation a machine one).
fn bigfloat_complex_parts(arg: &Expr) -> Option<(Expr, Expr)> {
  let shape = match arg {
    Expr::FunctionCall { name, .. } => name == "Plus" || name == "Times",
    Expr::BinaryOp { .. } => true,
    _ => false,
  };
  if !shape {
    return None;
  }
  let (re, im) =
    crate::evaluator::dispatch::complex_and_special::split_real_imag_symbolic(
      arg,
    )?;
  let exact = |e: &Expr| {
    matches!(e, Expr::Integer(_) | Expr::BigInteger(_))
      || matches!(e, Expr::FunctionCall { name, .. } if name == "Rational")
  };
  let ok = |e: &Expr| exact(e) || matches!(e, Expr::BigFloat(_, p) if *p > 0.0);
  let inexact = |e: &Expr| matches!(e, Expr::BigFloat(..));
  if matches!(im, Expr::Integer(0))
    || !ok(&re)
    || !ok(&im)
    || !(inexact(&re) || inexact(&im))
  {
    return None;
  }
  Some((re, im))
}

/// The accuracy (-log10 of the absolute error) of one part of a complex
/// number: `None` for an exact part. A zero part's tag is its accuracy.
fn part_accuracy(part: &Expr) -> Option<f64> {
  let Expr::BigFloat(digits, p) = part else {
    return None;
  };
  let magnitude = digits.parse::<f64>().ok()?.abs();
  if magnitude == 0.0 {
    Some(*p)
  } else {
    Some(*p - magnitude.log10())
  }
}

/// The precision of an arbitrary-precision complex number,
/// `log10(|z| / √(e_x² + e_y²))` with the absolute errors of its parts.
fn bigfloat_complex_precision(z: &Expr) -> Option<f64> {
  let (re, im) = bigfloat_complex_parts(z)?;
  let value = |e: &Expr| crate::functions::math_ast::try_eval_to_f64(e);
  let (x, y) = (value(&re)?, value(&im)?);
  let magnitude = x.hypot(y);
  if magnitude == 0.0 || !magnitude.is_finite() {
    return None;
  }
  // Two nonzero parts of one precision `p` have the errors `|x| 10^-p` and
  // `|y| 10^-p`, so the ratio is exactly `10^p`. Going through the
  // logarithms would round some values to `19.999999999999996`.
  if let (Expr::BigFloat(_, p), Expr::BigFloat(_, q)) = (&re, &im)
    && p == q
    && x != 0.0
    && y != 0.0
  {
    return Some(*p);
  }
  let accuracies: Vec<f64> = [part_accuracy(&re), part_accuracy(&im)]
    .into_iter()
    .flatten()
    .collect();
  let errors: Vec<f64> = accuracies.iter().map(|a| 10f64.powf(-a)).collect();
  if errors.iter().all(|e| e.is_normal()) {
    let error = errors.iter().fold(0.0f64, |acc, e| acc.hypot(*e));
    return Some((magnitude / error).log10());
  }
  // Errors past the machine range: -log10(√(Σ 10^(-2 aᵢ))) is
  // combined(2 aᵢ) / 2.
  let error_digits =
    crate::combined_error_digits(accuracies.iter().map(|a| 2.0 * a))? / 2.0;
  Some(error_digits + magnitude.log10())
}

/// `name[x + y I]` for an arbitrary-precision complex argument, with the
/// precision of each part propagated as wolframscript does (see
/// [`ComplexErrorModel`]). A part smaller than its error is a zero of that
/// accuracy (`0``19.6`).
pub(crate) fn bigfloat_complex_function(
  name: &str,
  arg: &Expr,
) -> Option<Result<Expr, InterpreterError>> {
  use astro_float::RoundingMode;
  if let Some(result) = bigfloat_complex_by_parts(name, arg) {
    return Some(result);
  }
  let model = complex_error_model(name)?;
  let (re, im) = bigfloat_complex_parts(arg)?;
  let (acc_x, acc_y) = (part_accuracy(&re), part_accuracy(&im));
  let input_precision = [&re, &im]
    .iter()
    .filter_map(|e| match e {
      Expr::BigFloat(_, p) => Some(*p),
      _ => None,
    })
    .fold(0.0f64, f64::max);

  let rm = RoundingMode::ToEven;
  let mut cc = astro_consts().ok()?;
  // Digits beyond the input's: a result can be more precise than its
  // argument (Sin near a maximum) and its tags are rounded from these.
  let bits = nominal_bits((input_precision + 30.0).ceil() as usize) + 64;
  let call = Expr::FunctionCall {
    name: name.to_string(),
    args: vec![arg.clone()].into(),
  };
  let (u, v) = expr_to_complex_bigfloat(&call, bits, rm, &mut cc).ok()?;
  if u.is_nan() || v.is_nan() || u.is_inf() || v.is_inf() {
    return None;
  }

  // f' at the argument, to machine accuracy: the central difference
  // (f(z + h) - f(z - h)) / 2h with h = 10^-25, computed at 256 bits, is off
  // by about h^2.
  let shifted = |sign: i128| Expr::FunctionCall {
    name: name.to_string(),
    args: vec![plus(vec![
      arg.clone(),
      times(vec![
        Expr::Integer(sign),
        crate::helpers::pow(Expr::Integer(10), Expr::Integer(-25)),
      ]),
    ])]
    .into(),
  };
  let (ur, ui) =
    expr_to_complex_bigfloat(&shifted(1), 256, rm, &mut cc).ok()?;
  let (lr, li) =
    expr_to_complex_bigfloat(&shifted(-1), 256, rm, &mut cc).ok()?;
  let difference = |hi: &astro_float::BigFloat, lo: &astro_float::BigFloat| {
    bigfloat_to_f64_approx(&hi.sub(lo, 256, rm)).map(|d| d * 0.5e25)
  };
  let (a, b) = (difference(&ur, &lr)?, difference(&ui, &li)?);
  if !a.is_finite() || !b.is_finite() {
    return None;
  }
  // -log10(|c| 10^-acc) for each term with an error.
  let term = |c: f64, acc: Option<f64>| match acc {
    Some(acc) if c != 0.0 => acc - c.abs().log10(),
    _ => f64::INFINITY,
  };
  let (acc_u, acc_v) = match model {
    // A part no error reaches (the real part of an odd function at a
    // purely imaginary argument) is exact.
    ComplexErrorModel::Jacobian => (
      crate::combined_error_digits([term(a, acc_x), term(b, acc_y)])
        .unwrap_or(f64::INFINITY),
      crate::combined_error_digits([term(b, acc_x), term(a, acc_y)])
        .unwrap_or(f64::INFINITY),
    ),
    ComplexErrorModel::Isotropic => {
      // -log10(|f'| √(e_x² + e_y²) / √2).
      let error_vector = crate::combined_error_digits(
        [acc_x, acc_y].into_iter().flatten().map(|acc| 2.0 * acc),
      )? / 2.0;
      let acc = error_vector - a.hypot(b).log10() + 0.5 * 2f64.log10();
      (acc, acc)
    }
  };

  Some(complex_bigfloat_with_accuracies(
    &u, &v, acc_u, acc_v, &mut cc,
  ))
}

/// The functions wolframscript evaluates at an arbitrary-precision complex
/// argument from simpler ones, so their precision tags are those of the
/// steps: the reciprocal functions are `1/Cos[z]`, `1/Tan[z]`, …, and
/// `Tan[x + y I]` is `(Sin[2x] + I Sinh[2y]) / (Cos[2x] + Cosh[2y])` in
/// real arithmetic.
fn bigfloat_complex_by_parts(
  name: &str,
  arg: &Expr,
) -> Option<Result<Expr, InterpreterError>> {
  let call1 = |head: &str, e: Expr| Expr::FunctionCall {
    name: head.to_string(),
    args: vec![e].into(),
  };
  let reciprocal_of = match name {
    "Sec" => Some("Cos"),
    "Csc" => Some("Sin"),
    "Cot" => Some("Tan"),
    "Sech" => Some("Cosh"),
    "Csch" => Some("Sinh"),
    "Coth" => Some("Tanh"),
    _ => None,
  };
  if reciprocal_of.is_none() && name != "Tan" {
    return None;
  }
  let (x, y) = bigfloat_complex_parts(arg)?;
  let rewritten = if let Some(base) = reciprocal_of {
    crate::helpers::pow(call1(base, arg.clone()), Expr::Integer(-1))
  } else if is_numeric_zero_leaf(&x) && !matches!(x, Expr::BigFloat(..)) {
    // Tan[y I] = I Tanh[y].
    times(vec![Expr::Identifier("I".to_string()), call1("Tanh", y)])
  } else {
    let twice = |e: &Expr| times(vec![Expr::Integer(2), e.clone()]);
    times(vec![
      plus(vec![
        call1("Sin", twice(&x)),
        times(vec![
          Expr::Identifier("I".to_string()),
          call1("Sinh", twice(&y)),
        ]),
      ]),
      crate::helpers::pow(
        plus(vec![call1("Cos", twice(&x)), call1("Cosh", twice(&y))]),
        Expr::Integer(-1),
      ),
    ])
  };
  Some(crate::evaluator::evaluate_expr_to_expr(&rewritten))
}

/// The complex number `u + v I` whose parts have the given accuracies
/// (-log10 of their absolute errors). A part smaller than its error is a
/// zero of that accuracy (`0``19.6`).
pub(crate) fn complex_bigfloat_with_accuracies(
  u: &astro_float::BigFloat,
  v: &astro_float::BigFloat,
  acc_u: f64,
  acc_v: f64,
  cc: &mut astro_float::Consts,
) -> Result<Expr, InterpreterError> {
  let rm = astro_float::RoundingMode::ToEven;
  let part = |value: &astro_float::BigFloat,
              accuracy: f64,
              cc: &mut astro_float::Consts| {
    // From the exponent, as the value may lie outside the machine range
    // (`N[E^(1000 + I), 20]`).
    let precision =
      bigfloat_log10_abs(value).map_or(0.0, |magnitude| accuracy + magnitude);
    if precision <= 0.0 {
      return Ok(Expr::BigFloat("0".into(), accuracy));
    }
    let precision = crate::clamp_to_precision_bounds(precision);
    // The value rounded to wolframscript's limb grid below the binary
    // point, as `N` rounds it, so the digits shown are the ones it shows.
    let limbs = wl_fraction_limbs(value, precision);
    let value = if limbs > 0 {
      value.round(64 * limbs as usize, rm)
    } else {
      value.clone()
    };
    let digits = wl_fraction_digits(&value, precision);
    bigfloat_to_string(&value, Some(digits), rm, cc)
      .map(|s| Expr::BigFloat(s, precision))
  };
  // An exact zero part (no error) is left out.
  let exact_zero = |value: &astro_float::BigFloat, accuracy: f64| {
    value.is_zero() && accuracy.is_infinite()
  };
  if exact_zero(v, acc_v) {
    return part(u, acc_u, cc);
  }
  let im_term = times(vec![part(v, acc_v, cc)?, id_expr("I")]);
  if exact_zero(u, acc_u) {
    return Ok(im_term);
  }
  Ok(plus(vec![part(u, acc_u, cc)?, im_term]))
}

/// An inverse trigonometric or hyperbolic function of an arbitrary-precision
/// real `x` off its real domain (`ArcSin[3`20]`, `ArcCosh[0.5`20]`), whose
/// value is complex: one part is computed and carries its first order error
/// `|f'(x)| e_x`, the other, if any, is an exact multiple of `Pi/2`
/// numericized the way an arbitrary-precision sum numericizes an exact
/// term: at that accuracy plus `$MachinePrecision + Log10[2]`.
pub(crate) fn bigfloat_inverse_off_domain(
  name: &str,
  arg: &Expr,
) -> Option<Result<Expr, InterpreterError>> {
  use astro_float::{BigFloat, RoundingMode};
  let Expr::BigFloat(digits, prec) = arg else {
    return None;
  };
  if !matches!(
    name,
    "ArcSin"
      | "ArcCos"
      | "ArcCosh"
      | "ArcTanh"
      | "ArcSec"
      | "ArcCsc"
      | "ArcCoth"
      | "ArcSech"
  ) || *prec <= 0.0
  {
    return None;
  }
  let x: f64 = digits.parse().ok()?;
  if !x.is_finite() {
    return None;
  }
  let rm = RoundingMode::ToEven;
  let mut cc = astro_consts().ok()?;
  let bits = nominal_bits((*prec).ceil() as usize + 30) + 128;
  let xb = parse_bigfloat_digits(digits, bits, rm, &mut cc);
  if xb.is_zero() {
    return None;
  }
  let negative = xb.is_negative();
  let ab = xb.abs();
  let one = BigFloat::from_i32(1, bits);
  // |x| against 1; at ±1 itself the functions have their own rules.
  let big = match ab.cmp(&one)? {
    0 => return None,
    c => c > 0,
  };
  // Off the real domain: |x| > 1 for ArcSin, ArcCos, ArcTanh; |x| < 1 for
  // ArcSec, ArcCsc, ArcCoth; x < 1 for ArcCosh; outside (0, 1] for ArcSech.
  let off = match name {
    "ArcSin" | "ArcCos" | "ArcTanh" => big,
    "ArcSec" | "ArcCsc" | "ArcCoth" => !big,
    "ArcCosh" => negative || !big,
    _ => negative || big,
  };
  if !off {
    return None;
  }
  let a = x.abs();
  let s = if negative { -1.0 } else { 1.0 };
  let acosh = |v: &BigFloat, cc: &mut astro_float::Consts| {
    // ln(v + sqrt(v^2 - 1)) for v > 1
    let r = v.mul(v, bits, rm).sub(&one, bits, rm).sqrt(bits, rm);
    v.add(&r, bits, rm).ln_fast(bits, rm, cc)
  };
  let atanh = |v: &BigFloat, cc: &mut astro_float::Consts| {
    // ln((1 + v)/(1 - v))/2 for |v| < 1
    let q = one
      .add(v, bits, rm)
      .div(&one.sub(v, bits, rm), bits, rm)
      .ln_fast(bits, rm, cc);
    q.div(&BigFloat::from_i32(2, bits), bits, rm)
  };
  let pi = cc.pi(bits, rm);
  let half_pi = pi.div(&BigFloat::from_i32(2, bits), bits, rm);
  // ArcCos[t] for |t| < 1, as Pi/2 - ArcTan[t/Sqrt[1 - t^2]].
  let acos = |t: &BigFloat, cc: &mut astro_float::Consts| {
    let r = one.sub(&t.mul(t, bits, rm), bits, rm).sqrt(bits, rm);
    half_pi.sub(&t.div(&r, bits, rm).atan(bits, rm, cc), bits, rm)
  };
  let recip = one.div(&ab, bits, rm);
  let signed = |v: BigFloat, sign: f64| if sign < 0.0 { v.neg() } else { v };
  // (real part, imaginary part), each with whether it is the exact
  // constant; `None` for an exact zero part.
  type Part = Option<(BigFloat, bool)>;
  let (re, im): (Part, Part) = match name {
    "ArcSin" => (
      Some((signed(half_pi.clone(), s), true)),
      Some((signed(acosh(&ab, &mut cc), -s), false)),
    ),
    "ArcCsc" => (
      Some((signed(half_pi.clone(), s), true)),
      Some((signed(acosh(&recip, &mut cc), -s), false)),
    ),
    "ArcCos" if !negative => (None, Some((acosh(&ab, &mut cc), false))),
    "ArcCos" => (Some((pi, true)), Some((acosh(&ab, &mut cc).neg(), false))),
    "ArcSec" if !negative => (None, Some((acosh(&recip, &mut cc), false))),
    "ArcSec" => (
      Some((pi, true)),
      Some((acosh(&recip, &mut cc).neg(), false)),
    ),
    // i ArcCos[x] inside (-1, 1).
    "ArcCosh" if !big => (None, Some((acos(&xb, &mut cc), false))),
    "ArcCosh" => (Some((acosh(&ab, &mut cc), false)), Some((pi, true))),
    // ArcSech[x] = ArcCosh[1/x].
    "ArcSech" if big => {
      (None, Some((acos(&one.div(&xb, bits, rm), &mut cc), false)))
    }
    "ArcSech" => (Some((acosh(&recip, &mut cc), false)), Some((pi, true))),
    "ArcTanh" => (
      Some((signed(atanh(&recip, &mut cc), s), false)),
      Some((signed(half_pi.clone(), -s), true)),
    ),
    _ => (
      // ArcCoth
      Some((signed(atanh(&ab, &mut cc), s), false)),
      Some((signed(half_pi.clone(), -s), true)),
    ),
  };
  // Accuracy of the computed part: that of x less log10 |f'(x)|.
  let acc_x = prec - a.log10();
  // log10 |1 - x^2|, which cancels near |x| = 1.
  let gap = bigfloat_log10_abs(&one.sub(&xb.mul(&xb, bits, rm), bits, rm))?;
  let acc_computed = acc_x
    + match name {
      "ArcTanh" | "ArcCoth" => gap,
      "ArcSec" | "ArcCsc" | "ArcSech" => a.log10() + 0.5 * gap,
      _ => 0.5 * gap,
    };
  let acc_constant =
    acc_computed + MACHINE_PRECISION_DIGITS + std::f64::consts::LOG10_2;
  let zero = BigFloat::from_i32(0, bits);
  let unpack = |p: Part| match p {
    None => (zero.clone(), f64::INFINITY),
    Some((v, true)) => (v, acc_constant),
    Some((v, false)) => (v, acc_computed),
  };
  let (u, acc_u) = unpack(re);
  let (v, acc_v) = unpack(im);
  Some(complex_bigfloat_with_accuracies(
    &u, &v, acc_u, acc_v, &mut cc,
  ))
}
