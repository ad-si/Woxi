use super::*;
use crate::evaluator::expr_equal;

/// Split `[p, q, x]` or `[p, q, x, Modulus -> n]` into the three positional
/// arguments and an optional modulus.
/// The positional arguments and the `Modulus` of a polynomial division
/// call, whose options may come as rules or lists of rules. Any other
/// option is `head::optx`, and the call (`Err`) stays unevaluated, as does
/// one with other than three positional arguments.
pub(crate) fn split_modulus(
  head: &str,
  args: &[Expr],
) -> Result<(Vec<Expr>, Option<i128>), Expr> {
  let mut positional = Vec::new();
  let mut modulus = None;
  let is_rule =
    |e: &Expr| matches!(e, Expr::Rule { .. } | Expr::RuleDelayed { .. });
  for (i, a) in args.iter().enumerate() {
    let options: Vec<&Expr> = match a {
      _ if i < 3 => vec![],
      Expr::List(items) if !items.is_empty() && items.iter().all(is_rule) => {
        items.iter().collect()
      }
      a if is_rule(a) => vec![a],
      _ => vec![],
    };
    if options.is_empty() {
      positional.push(a.clone());
      continue;
    }
    for option in options {
      if let Some(m) = extract_modulus_option(option) {
        modulus = Some(m);
        continue;
      }
      let name = match option {
        Expr::Rule { pattern, .. } | Expr::RuleDelayed { pattern, .. } => {
          pattern.as_ref().clone()
        }
        other => other.clone(),
      };
      if matches!(&name, Expr::Identifier(n) if n == "Modulus") {
        // A modulus that is no integer.
        return Err(unevaluated(head, args));
      }
      use crate::syntax::MessagePiece;
      crate::emit_message(&crate::syntax::format_message_pieces(&[
        MessagePiece::Text(format!("{head}::optx: Unknown option ")),
        MessagePiece::Expr(&name),
        MessagePiece::Text(" in ".into()),
        MessagePiece::Expr(&unevaluated(head, args)),
        MessagePiece::Text(".".into()),
      ]));
      return Err(unevaluated(head, args));
    }
  }
  if positional.len() != 3 {
    return Err(unevaluated(head, args));
  }
  Ok((positional, modulus))
}

/// Modular polynomial division `p / q` over GF(p) returning (quotient,
/// remainder) as polynomial expressions in `var`.
fn poly_divmod_mod_exprs(
  p_poly: &Expr,
  q_poly: &Expr,
  var: &str,
  m: i128,
) -> Result<(Expr, Expr), InterpreterError> {
  let pc = poly_to_coeffs_mod(p_poly, var, m)?;
  let qc = poly_to_coeffs_mod(q_poly, var, m)?;
  let (quot, rem) = poly_divmod_mod(&pc, &qc, m);
  Ok((coeffs_to_poly(&quot, var, m), coeffs_to_poly(&rem, var, m)))
}

/// The remainder of `p_poly` by `q_poly` over GF(m). A power `b^k` is
/// reduced by square-and-multiply modulo `q_poly`, so its degree never
/// grows past twice that of `q_poly` (`PolynomialRemainder[g^2047, x^23 + 1,
/// x, Modulus -> 2]` would otherwise expand g^2047 to degree 22517).
fn poly_remainder_mod_expr(
  p_poly: &Expr,
  q_poly: &Expr,
  var: &str,
  m: i128,
) -> Result<Expr, InterpreterError> {
  let qc = poly_to_coeffs_mod(q_poly, var, m)?;
  let power = match p_poly {
    Expr::FunctionCall { name, args } if name == "Power" && args.len() == 2 => {
      Some((&args[0], &args[1]))
    }
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      left,
      right,
    } => Some((left.as_ref(), right.as_ref())),
    _ => None,
  };
  let remainder = match power {
    // (Coefficients below m < 2^62 multiply within i128.)
    Some((base, Expr::Integer(k)))
      if *k >= 0 && m < 1 << 62 && qc.iter().any(|&c| c != 0) =>
    {
      let rem = |a: &[i128]| poly_divmod_mod(a, &qc, m).1;
      let mul = |a: &[i128], b: &[i128]| {
        let mut out = vec![0i128; a.len() + b.len() - 1];
        for (i, &x) in a.iter().enumerate() {
          for (j, &y) in b.iter().enumerate() {
            out[i + j] = (out[i + j] + x * y % m) % m;
          }
        }
        rem(&out)
      };
      let mut base = rem(&poly_to_coeffs_mod(base, var, m)?);
      let mut result = rem(&[1]);
      let mut k = *k;
      while k > 0 {
        if k & 1 == 1 {
          result = mul(&result, &base);
        }
        k >>= 1;
        if k > 0 {
          base = mul(&base, &base);
        }
      }
      result
    }
    _ => poly_divmod_mod(&poly_to_coeffs_mod(p_poly, var, m)?, &qc, m).1,
  };
  Ok(coeffs_to_poly(&remainder, var, m))
}

/// Whether `v` can be a polynomial variable: a symbol, or a call that is no
/// number and no arithmetic (`f[y]`, `x[1]`).
pub(super) fn is_polynomial_variable(v: &Expr) -> bool {
  match v {
    Expr::Identifier(_) => !crate::functions::predicate_ast::is_numeric_q(v),
    Expr::FunctionCall { name, .. } => {
      !matches!(
        name.as_str(),
        "Plus" | "Times" | "Power" | "Rational" | "Complex"
      ) && !crate::functions::predicate_ast::is_numeric_q(v)
    }
    Expr::CurriedCall { .. } => true,
    _ => false,
  }
}

/// `e` with every subexpression that depends on `var` without being
/// arithmetic in it (`Sin[x]`) replaced by a symbol of its own, which
/// `kernels` collects. `None` when `e` is no rational function of `var` and
/// those kernels: a list, or a power like `Sqrt[x]`, `x^a` or `2^x`.
fn abstract_kernels(
  e: &Expr,
  var: &str,
  kernels: &mut Vec<(Expr, Expr)>,
) -> Option<Expr> {
  if matches!(e, Expr::List(_)) {
    return None;
  }
  if matches!(e, Expr::Identifier(n) if n == var) || !contains_var(e, var) {
    return Some(e.clone());
  }
  let power = match e {
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      left,
      right,
    } => Some((left.as_ref(), right.as_ref())),
    Expr::FunctionCall { name, args } if name == "Power" && args.len() == 2 => {
      Some((&args[0], &args[1]))
    }
    _ => None,
  };
  if let Some((base, exponent)) = power {
    let base = abstract_kernels(base, var, kernels)?;
    if !matches!(exponent, Expr::Integer(_)) {
      // `Sin[x]^a` is a function like `Sin[x]`, `x^a` is not.
      let of_kernel = !contains_var(exponent, var)
        && !contains_var(&base, var)
        && kernels.iter().any(|(_, symbol)| expr_equal(symbol, &base));
      if !of_kernel {
        return None;
      }
      let symbol = id_expr(&format!("kernel${}", kernels.len()));
      kernels.push((e.clone(), symbol.clone()));
      return Some(symbol);
    }
    return Some(pow2(base, exponent.clone()));
  }
  match e {
    Expr::BinaryOp {
      op:
        op @ (BinaryOperator::Plus
        | BinaryOperator::Minus
        | BinaryOperator::Times
        | BinaryOperator::Divide),
      left,
      right,
    } => Some(Expr::BinaryOp {
      op: *op,
      left: Box::new(abstract_kernels(left, var, kernels)?),
      right: Box::new(abstract_kernels(right, var, kernels)?),
    }),
    Expr::UnaryOp {
      op: op @ UnaryOperator::Minus,
      operand,
    } => Some(Expr::UnaryOp {
      op: *op,
      operand: Box::new(abstract_kernels(operand, var, kernels)?),
    }),
    Expr::FunctionCall { name, args }
      if matches!(name.as_str(), "Plus" | "Times") =>
    {
      let args: Option<Vec<Expr>> = args
        .iter()
        .map(|a| abstract_kernels(a, var, kernels))
        .collect();
      Some(call(name, args?))
    }
    Expr::FunctionCall { name, .. } if name == "Sqrt" => None,
    _ => {
      if let Some((_, symbol)) = kernels.iter().find(|(k, _)| expr_equal(k, e))
      {
        return Some(symbol.clone());
      }
      let symbol = id_expr(&format!("kernel${}", kernels.len()));
      kernels.push((e.clone(), symbol.clone()));
      Some(symbol)
    }
  }
}

/// Whether `e` is a polynomial in `var`, with other functions of `var`
/// standing for coefficients.
pub(super) fn is_polynomial_in(
  e: &Expr,
  var: &str,
) -> Result<bool, InterpreterError> {
  let Some(plain) = abstract_kernels(e, var, &mut Vec::new()) else {
    return Ok(false);
  };
  Ok(!has_denominator_in(&plain, var)?)
}

/// Whether the rational function `e` keeps a denominator in `var`. Only one
/// written with a reciprocal is put over a common denominator to see.
pub(super) fn has_denominator_in(
  e: &Expr,
  var: &str,
) -> Result<bool, InterpreterError> {
  fn has_reciprocal(e: &Expr, var: &str) -> bool {
    let reciprocal = match e {
      Expr::BinaryOp {
        op: BinaryOperator::Divide,
        right,
        ..
      } => contains_var(right, var),
      Expr::BinaryOp {
        op: BinaryOperator::Power,
        left,
        right,
      } => {
        matches!(right.as_ref(), Expr::Integer(n) if *n < 0)
          && contains_var(left, var)
      }
      Expr::FunctionCall { name, args }
        if name == "Power" && args.len() == 2 =>
      {
        matches!(&args[1], Expr::Integer(n) if *n < 0)
          && contains_var(&args[0], var)
      }
      _ => false,
    };
    reciprocal
      || crate::syntax::expr_children(e)
        .into_iter()
        .any(|child| has_reciprocal(child, var))
  }
  if !has_reciprocal(e, var) {
    return Ok(false);
  }
  let joint = crate::evaluator::evaluate_function_call_ast(
    "Together",
    std::slice::from_ref(e),
  )?;
  let denominator =
    crate::evaluator::evaluate_function_call_ast("Denominator", &[joint])?;
  Ok(contains_var(&denominator, var))
}

/// The inverse `s` with `s a ≡ 1 (mod b)` in `var`, if there is one.
fn inverse_modulo(
  a: &Expr,
  b: &Expr,
  var: &Expr,
) -> Result<Option<Expr>, InterpreterError> {
  let bezout = crate::evaluator::evaluate_function_call_ast(
    "PolynomialExtendedGCD",
    &[a.clone(), b.clone(), var.clone()],
  )?;
  Ok(match &bezout {
    Expr::List(parts) => match parts.as_slice() {
      [Expr::Integer(1), Expr::List(st)] if st.len() == 2 => {
        Some(st[0].clone())
      }
      _ => None,
    },
    _ => None,
  })
}

/// Quotient and remainder of `p` by `q` when one of them has a denominator
/// in `var`. The remainder is what `p` is modulo the numerator of `q`: with
/// `g` the common divisor of `p`'s denominator `d` and that numerator `n`,
/// it is `(p g mod n/g)/g`, and the quotient makes up the difference.
fn rational_division(
  p: &Expr,
  q: &Expr,
  var: &str,
) -> Result<(Expr, Expr), InterpreterError> {
  let eval = |name: &str, args: &[&Expr]| {
    let args: Vec<Expr> = args.iter().map(|a| (*a).clone()).collect();
    crate::evaluator::evaluate_function_call_ast(name, &args)
  };
  let x = id_expr(var);
  let p_joint = eval("Together", &[p])?;
  let (num, den) = (
    eval("Numerator", &[&p_joint])?,
    eval("Denominator", &[&p_joint])?,
  );
  let modulus = eval("Numerator", &[&eval("Together", &[q])?])?;
  let free = |e: &Expr| !contains_var(e, var);
  let remainder = if free(&modulus) {
    Expr::Integer(0)
  } else {
    let common = eval("PolynomialGCD", &[&den, &modulus])?;
    let quotient =
      |a: &Expr| eval("Cancel", &[&eval("Divide", &[a, &common])?]);
    let (den, modulus) = (quotient(&den)?, quotient(&modulus)?);
    if free(&modulus) {
      Expr::Integer(0)
    } else {
      let numerator = if free(&den) {
        eval("Divide", &[&num, &den])?
      } else {
        match inverse_modulo(&den, &modulus, &x)? {
          Some(inverse) => times2(num, inverse),
          None => return Ok((Expr::Integer(0), p.clone())),
        }
      };
      let (_, r) = poly_divide_symbolic(
        &crate::evaluator::evaluate_expr_to_expr(&numerator)?,
        &modulus,
        var,
      )?;
      let r = eval("Collect", &[&r, &x, &id_expr("Together")])?;
      eval("Divide", &[&r, &common])?
    }
  };
  let difference = eval("Subtract", &[p, &remainder])?;
  let mut quotient = eval("Together", &[&eval("Divide", &[&difference, q])?])?;
  if free(&eval("Denominator", &[&quotient])?) {
    quotient = eval("Expand", &[&quotient])?;
  }
  Ok((quotient, remainder))
}

/// Quotient and remainder of the division `head[p, q, x]` (with an optional
/// `Modulus`), the canonical implementation behind `PolynomialQuotient`,
/// `PolynomialRemainder` and `PolynomialQuotientRemainder`. `Err` holds the
/// call that stays unevaluated.
fn divide_polynomials(
  head: &str,
  args: &[Expr],
) -> Result<Result<(Expr, Expr), Expr>, InterpreterError> {
  let (pos, modulus) = match split_modulus(head, args) {
    Ok(split) => split,
    Err(unevaluated) => return Ok(Err(unevaluated)),
  };
  let refuse = |tag: &str, e: &Expr, what: &str| {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      &format!("{head}::{tag}: "),
      e,
      what,
    ));
    Ok(Err(unevaluated(head, args)))
  };
  if !is_polynomial_variable(&pos[2]) {
    return refuse("ivar", &pos[2], " is not a valid variable.");
  }
  // A variable that is no symbol (`f[y]`) becomes one for the division.
  let var = match &pos[2] {
    Expr::Identifier(name) => name.clone(),
    _ => "variable$0".to_string(),
  };
  let symbol = id_expr(&var);
  let mut kernels: Vec<(Expr, Expr)> = vec![(pos[2].clone(), symbol)];
  let mut operands = Vec::with_capacity(2);
  let mut rational = false;
  for e in &pos[..2] {
    let written = super::solve::substitute_expr(e, &pos[2], &kernels[0].1);
    let Some(plain) = abstract_kernels(&written, &var, &mut kernels) else {
      return refuse("poly", e, " is not a polynomial.");
    };
    let plain = crate::evaluator::evaluate_expr_to_expr(&plain)?;
    if has_denominator_in(&plain, &var)? {
      if contains_inexact_real(e) {
        return refuse("poly", e, " is not a polynomial.");
      }
      rational = true;
    }
    operands.push(plain);
  }
  let (p, q) = (&operands[0], &operands[1]);
  // Coefficients with symbols are divided first and reduced after.
  fn has_other_symbol(e: &Expr, var: &str) -> bool {
    match e {
      Expr::Identifier(s) => s != var,
      // (Other calls and irrational numbers are no residues either.)
      Expr::Constant(_) => true,
      Expr::FunctionCall { name, .. }
        if !matches!(
          name.as_str(),
          "Plus" | "Times" | "Power" | "Rational"
        ) =>
      {
        true
      }
      _ if crate::functions::math_ast::is_sqrt(e).is_some() => true,
      Expr::BinaryOp {
        op: BinaryOperator::Power,
        right: exponent,
        ..
      } if !matches!(exponent.as_ref(), Expr::Integer(0..)) => true,
      Expr::FunctionCall { name, args }
        if name == "Power"
          && !matches!(args.get(1), Some(Expr::Integer(0..))) =>
      {
        true
      }
      _ => crate::syntax::expr_children(e)
        .iter()
        .any(|c| has_other_symbol(c, var)),
    }
  }
  let symbolic = modulus.is_some()
    && !rational
    && (has_other_symbol(p, &var) || has_other_symbol(q, &var));
  let zero = match modulus {
    Some(m) if m != 0 && !rational && !symbolic => {
      poly_to_coeffs_mod(q, &var, m)?.iter().all(|&c| c == 0)
    }
    _ => {
      let value = crate::evaluator::evaluate_function_call_ast(
        "Together",
        std::slice::from_ref(q),
      )?;
      matches!(&value, Expr::Integer(0))
        || matches!(&value, Expr::Real(v) if *v == 0.0)
        || super::helpers::is_exact_numeric_zero(&value)
    }
  };
  if zero {
    if rational {
      return refuse("poly", &pos[0], " is not a polynomial.");
    }
    return Ok(Err(unevaluated(head, args)));
  }
  let (quotient, remainder) = match modulus {
    // No residue classes of rational functions: nothing is divided.
    Some(_) if rational => (Expr::Integer(0), p.clone()),
    Some(m) if symbolic => {
      let residue = |e: &Expr| {
        crate::evaluator::evaluate_function_call_ast(
          "PolynomialMod",
          &[e.clone(), Expr::Integer(m)],
        )
      };
      let (quotient, remainder) =
        poly_divide_symbolic(&residue(p)?, &residue(q)?, &var)?;
      (residue(&quotient)?, residue(&remainder)?)
    }
    Some(m) if head == "PolynomialRemainder" => {
      (Expr::Integer(0), poly_remainder_mod_expr(p, q, &var, m)?)
    }
    Some(m) => poly_divmod_mod_exprs(p, q, &var, m)?,
    None if rational => rational_division(p, q, &var)?,
    None => poly_divide_symbolic(p, q, &var)?,
  };
  // (The kernels are written in terms of the variable: they go back first.)
  let restore = |e: &Expr| {
    let back = kernels.iter().rev().fold(e.clone(), |e, (kernel, symbol)| {
      super::solve::substitute_expr(&e, symbol, kernel)
    });
    crate::evaluator::evaluate_expr_to_expr(&back)
  };
  Ok(Ok((restore(&quotient)?, restore(&remainder)?)))
}

/// PolynomialRemainder[p, q, x] - remainder of polynomial division
pub fn polynomial_remainder_ast(
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  Ok(match divide_polynomials("PolynomialRemainder", args)? {
    Ok((_, remainder)) => remainder,
    Err(call) => call,
  })
}

/// PolynomialQuotient[p, q, x] - quotient of polynomial division
pub fn polynomial_quotient_ast(
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  Ok(match divide_polynomials("PolynomialQuotient", args)? {
    Ok((quotient, _)) => quotient,
    Err(call) => call,
  })
}

/// PolynomialQuotientRemainder[p, q, x] - {quotient, remainder} of polynomial
/// division
pub fn polynomial_quotient_remainder_ast(
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  Ok(
    match divide_polynomials("PolynomialQuotientRemainder", args)? {
      Ok((quotient, remainder)) => Expr::List(vec![quotient, remainder].into()),
      Err(call) => call,
    },
  )
}

/// PolynomialReduce[poly, {p1, p2, ...}, x] — reduce `poly` modulo the
/// polynomials `pi` in the single variable `x`. Returns `{{a1, a2, ...}, b}`
/// where `a1 p1 + a2 p2 + ... + b == poly` and `b` is the (minimal) remainder.
///
/// A variable list `{x1, x2, …}` of two or more entries instead uses
/// lexicographic multivariate division; a single variable given that way
/// falls through to the single-variable path below.
pub fn polynomial_reduce_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let found = polynomial_reduce_parts(args)?;
  // The remainder is shown over the common denominator of its numbers, the
  // quotients over that of the polynomial that is reduced.
  let of_dividend = args
    .first()
    .and_then(|p| {
      let p =
        crate::evaluator::evaluate_expr_to_expr(&call1("Expand", p.clone()));
      common_number_denominator(&p.ok()?)
    })
    .unwrap_or(1);
  let Expr::List(ref parts) = found else {
    return Ok(found);
  };
  let [Expr::List(quotients), remainder] = &parts[..] else {
    return Ok(found);
  };
  // Among machine numbers a plain number is one too.
  if args[..2].iter().any(crate::syntax::contains_inexact) {
    let machine = |e: &Expr| match e {
      Expr::Integer(n) => Expr::Real(*n as f64),
      other => other.clone(),
    };
    return Ok(Expr::List(
      vec![
        Expr::List(quotients.iter().map(machine).collect::<Vec<_>>().into()),
        machine(remainder),
      ]
      .into(),
    ));
  }
  Ok(Expr::List(
    vec![
      Expr::List(
        quotients
          .iter()
          .map(|q| over_number(q, of_dividend))
          .collect::<Vec<_>>()
          .into(),
      ),
      over_number(remainder, common_number_denominator(remainder).unwrap_or(1)),
    ]
    .into(),
  ))
}

/// The common denominator of the numbers in a sum; `None` for a polynomial
/// of machine numbers.
fn common_number_denominator(e: &Expr) -> Option<i128> {
  if crate::syntax::contains_inexact(e) {
    return None;
  }
  let mut common = 1i128;
  for term in collect_additive_terms(e) {
    for factor in collect_multiplicative_factors(&term) {
      let denominator = match expr_to_rational(&factor) {
        Some((_, d)) => d,
        None => match crate::functions::symbolic_sums::as_power(&factor) {
          Some((Expr::Integer(base), exponent))
            if base > 1
              && expr_to_rational(&exponent)
                .is_some_and(|(n, d)| n < 0 && d > 1) =>
          {
            base
          }
          _ => 1,
        },
      };
      let g = gcd_i128(common, denominator);
      common = (common / g).checked_mul(denominator)?;
    }
  }
  Some(common)
}

/// `e` as `(common e)/common`: `1 - x/3 - x^2/Sqrt[3]` over 3 is
/// `(3 - x - Sqrt[3]*x^2)/3`.
fn over_number(e: &Expr, common: i128) -> Expr {
  if common == 1 || collect_additive_terms(e).len() < 2 {
    return e.clone();
  }
  let numerator = call1("Expand", times2(Expr::Integer(common), e.clone()));
  crate::evaluator::evaluate_expr_to_expr(&div2(
    numerator,
    Expr::Integer(common),
  ))
  .unwrap_or_else(|_| e.clone())
}

fn polynomial_reduce_parts(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let unevaluated = || unevaluated("PolynomialReduce", args);
  if args.len() != 3 {
    return Ok(unevaluated());
  }
  // A single divisor may be given without the surrounding list, the way the
  // other polynomial-division functions take one; the result still reports
  // its quotient inside a one-element list:
  // PolynomialReduce[x^2, x, x] → {{x}, 0}.
  let divisors: Vec<Expr> = match &args[1] {
    Expr::List(items) => items.to_vec(),
    other => vec![other.clone()],
  };
  // Divisors of a single term take precedence over the others.
  let is_sum = |d: &Expr| {
    let expanded =
      crate::evaluator::evaluate_expr_to_expr(&call1("Expand", d.clone()))
        .unwrap_or_else(|_| d.clone());
    collect_additive_terms(&expanded).len() > 1
  };
  let (sums, monomials): (Vec<usize>, Vec<usize>) =
    (0..divisors.len()).partition(|i| is_sum(&divisors[*i]));
  let order: Vec<usize> = monomials.into_iter().chain(sums).collect();
  if !order.is_sorted() {
    let reordered: Vec<Expr> =
      order.iter().map(|i| divisors[*i].clone()).collect();
    let result = polynomial_reduce_parts(&[
      args[0].clone(),
      Expr::List(reordered.into()),
      args[2].clone(),
    ])?;
    let Expr::List(parts) = &result else {
      return Ok(unevaluated());
    };
    let [Expr::List(quotients), remainder] = parts.as_slice() else {
      return Ok(unevaluated());
    };
    let mut in_order = vec![Expr::Integer(0); divisors.len()];
    for (quotient, i) in quotients.iter().zip(&order) {
      in_order[*i] = quotient.clone();
    }
    return Ok(Expr::List(
      vec![Expr::List(in_order.into()), remainder.clone()].into(),
    ));
  }
  // Multivariate form: {x1, x2, …} with two or more variables uses
  // lexicographic multivariate division. A "variable" need not be a bare
  // identifier — `p[a]`, say, is just as valid an indeterminate to real
  // Mathematica as `x`. The exact-rational engine handles the overwhelming
  // majority of real input (and is what every existing multivariate test
  // exercises) far faster than evaluator-driven symbolic arithmetic, so it
  // is tried first; only a coefficient that isn't a plain rational number —
  // a free parameter, `Sqrt[3]`, `Pi`, … — falls through to the slower,
  // fully general path.
  if let Expr::List(vs) = &args[2]
    && vs.len() >= 2
  {
    if let Some(fast) =
      crate::functions::groebner_ast::polynomial_reduce_multivar(
        &args[0], &divisors, vs,
      )
    {
      return Ok(fast);
    }
    return Ok(
      polynomial_reduce_multivar_symbolic(&args[0], &divisors, vs)
        .unwrap_or_else(&unevaluated),
    );
  }
  let var = match &args[2] {
    Expr::Identifier(v) => v.clone(),
    Expr::List(vs) if vs.len() == 1 => match &vs[0] {
      Expr::Identifier(v) => v.clone(),
      _ => return Ok(unevaluated()),
    },
    _ => return Ok(unevaluated()),
  };

  let eval = |e: Expr| crate::evaluator::evaluate_expr_to_expr(&e);
  let var_id = Expr::Identifier(var.clone());
  let expand = |e: &Expr| -> Expr {
    eval(call1("Expand", e.clone())).unwrap_or_else(|_| e.clone())
  };
  let exponent = |e: &Expr| -> Option<i128> {
    match eval(call("Exponent", vec![e.clone(), var_id.clone()])) {
      Ok(Expr::Integer(n)) => Some(n),
      _ => None,
    }
  };
  let coeff = |e: &Expr, d: i128| -> Expr {
    eval(call(
      "Coefficient",
      vec![e.clone(), var_id.clone(), Expr::Integer(d)],
    ))
    .unwrap_or(Expr::Integer(0))
  };
  let is_zero = |e: &Expr| matches!(e, Expr::Integer(0));
  let var_pow = |d: i128| -> Expr {
    if d == 0 {
      Expr::Integer(1)
    } else if d == 1 {
      var_id.clone()
    } else {
      pow(var_id.clone(), Expr::Integer(d))
    }
  };

  // Precompute divisor leading data: (degree, leading_coeff, expanded_divisor).
  let mut div_info: Vec<Option<(i128, Expr, Expr)>> = Vec::new();
  for d in &divisors {
    let de = expand(d);
    if is_zero(&de) {
      div_info.push(None);
      continue;
    }
    match exponent(&de) {
      Some(deg) => {
        let lc = coeff(&de, deg);
        div_info.push(Some((deg, lc, de)));
      }
      None => return Ok(unevaluated()), // not a polynomial in `var`
    }
  }

  let k = divisors.len();
  let mut quotients = vec![Expr::Integer(0); k];
  let mut remainder = Expr::Integer(0);
  let mut p = expand(&args[0]);

  let mut guard = 0usize;
  while !is_zero(&p) {
    guard += 1;
    if guard > 100_000 {
      return Ok(unevaluated());
    }
    let Some(dp) = exponent(&p) else {
      return Ok(unevaluated());
    };
    let lcp = coeff(&p, dp);

    // Find the first divisor whose leading term divides the leading term of p.
    let mut reduced = false;
    for (i, info) in div_info.iter().enumerate() {
      let Some((ddeg, dlc, de)) = info else {
        continue;
      };
      if *ddeg <= dp {
        // t = (lcp / dlc) * x^(dp - ddeg)
        let ratio = build_div(&lcp, dlc);
        let t = eval(build_mul(&ratio, &var_pow(dp - ddeg)))
          .unwrap_or_else(|_| build_mul(&ratio, &var_pow(dp - ddeg)));
        quotients[i] = eval(plus(vec![quotients[i].clone(), t.clone()]))
          .unwrap_or_else(|_| quotients[i].clone());
        p = expand(&build_sub(&p, &build_mul(&t, de)));
        reduced = true;
        break;
      }
    }
    if !reduced {
      // Move the leading term of p into the remainder.
      let lt = eval(build_mul(&lcp, &var_pow(dp)))
        .unwrap_or_else(|_| build_mul(&lcp, &var_pow(dp)));
      remainder = eval(plus(vec![remainder.clone(), lt.clone()]))
        .unwrap_or_else(|_| remainder.clone());
      p = expand(&build_sub(&p, &lt));
    }
  }

  // A divisor written with a rational denominator — `(1 + x + x^2 - x^3)/2`
  // — is reduced against its cleared numerator, and the clearing factor is
  // left standing in front of the quotient rather than distributed into it:
  // wolframscript answers `{{2*(1 - x)}, 0}`, not `{{2 - 2*x}, 0}`. Only
  // `PolynomialReduce` presents it that way; `PolynomialQuotient` expands.
  for (i, divisor) in divisors.iter().enumerate() {
    if is_zero(&quotients[i]) {
      continue;
    }
    let Ok(Expr::Integer(m)) =
      eval(call1("Denominator", call1("Together", divisor.clone())))
    else {
      continue;
    };
    if m <= 1 {
      continue;
    }
    let scaled = expand(&build_div(&quotients[i], &Expr::Integer(m)));
    quotients[i] = build_mul(&Expr::Integer(m), &scaled);
  }

  Ok(Expr::List(
    vec![Expr::List(quotients.into()), remainder].into(),
  ))
}

/// One monomial's exponent vector, one per entry of `vars` (lexicographic
/// order: `vars[0]` is most significant, matching wolframscript's
/// `PolynomialReduce`/`MonomialOrder -> "Lexicographic"` default).
type MExp = Vec<u32>;

/// `term`'s exponent in each of `vars`, plus whatever is left over as
/// `(factors to Times together)` — the term's coefficient. A "variable"
/// need not be a bare identifier (`p[a]` counts, matched structurally), and
/// the coefficient may be any expression at all: a free parameter (`a`), an
/// irrational constant (`Sqrt[3]`), `Pi`, … — anything not itself one of
/// `vars` just rides along symbolically, exactly as real Mathematica treats
/// it. Returns `None` only when `term` raises one of the `vars` to a
/// negative or non-integer power, which is not a polynomial in that
/// variable.
fn term_to_mexp_symbolic(
  term: &Expr,
  vars: &[Expr],
) -> Option<(MExp, Vec<Expr>)> {
  fn flatten<'a>(e: &'a Expr, out: &mut Vec<&'a Expr>) {
    match e {
      Expr::FunctionCall { name, args } if name == "Times" => {
        for a in args {
          flatten(a, out);
        }
      }
      Expr::BinaryOp {
        op: BinaryOperator::Times,
        left,
        right,
      } => {
        flatten(left, out);
        flatten(right, out);
      }
      other => out.push(other),
    }
  }
  let mut factors: Vec<&Expr> = Vec::new();
  flatten(term, &mut factors);
  let mut mono = vec![0u32; vars.len()];
  let mut coef_factors: Vec<Expr> = Vec::new();
  for f in factors {
    if let Some(i) = vars.iter().position(|w| expr_equal(f, w)) {
      mono[i] += 1;
      continue;
    }
    let power_parts = match f {
      Expr::FunctionCall { name, args }
        if name == "Power" && args.len() == 2 =>
      {
        Some((&args[0], &args[1]))
      }
      Expr::BinaryOp {
        op: BinaryOperator::Power,
        left,
        right,
      } => Some((&**left, &**right)),
      _ => None,
    };
    if let Some((base, exp)) = power_parts
      && let Some(i) = vars.iter().position(|w| expr_equal(base, w))
    {
      match exp {
        Expr::Integer(k) if *k >= 1 && *k <= u32::MAX as i128 => {
          mono[i] += *k as u32;
          continue;
        }
        // A negative or non-integer power of an actual variable: not a
        // polynomial in that variable, so the whole reduction bails.
        _ => return None,
      }
    }
    coef_factors.push(f.clone());
  }
  Some((mono, coef_factors))
}

/// Merge `(mono, coeff)` into `poly`, summing coefficients on a repeated
/// monomial (symbolically, through the evaluator) and dropping any entry
/// that cancels to exactly `0`.
fn mexp_add_term(
  poly: &mut Vec<(MExp, Expr)>,
  mono: MExp,
  coeff: Expr,
) -> Option<()> {
  if matches!(coeff, Expr::Integer(0)) {
    return Some(());
  }
  if let Some(pos) = poly.iter().position(|(m, _)| *m == mono) {
    let summed = crate::evaluator::evaluate_expr_to_expr(&plus2(
      poly[pos].1.clone(),
      coeff,
    ))
    .ok()?;
    if matches!(summed, Expr::Integer(0)) {
      poly.remove(pos);
    } else {
      poly[pos].1 = summed;
    }
  } else {
    poly.push((mono, coeff));
  }
  Some(())
}

/// Expanded expression -> sparse multivariate polynomial with symbolic
/// coefficients, as `(exponents, coefficient)` pairs.
fn expr_to_mexp_terms(expr: &Expr, vars: &[Expr]) -> Option<Vec<(MExp, Expr)>> {
  fn split<'a>(e: &'a Expr, sign: i128, out: &mut Vec<(&'a Expr, i128)>) {
    match e {
      Expr::FunctionCall { name, args } if name == "Plus" => {
        for a in args {
          split(a, sign, out);
        }
      }
      Expr::BinaryOp {
        op: BinaryOperator::Plus,
        left,
        right,
      } => {
        split(left, sign, out);
        split(right, sign, out);
      }
      Expr::BinaryOp {
        op: BinaryOperator::Minus,
        left,
        right,
      } => {
        split(left, sign, out);
        split(right, -sign, out);
      }
      Expr::UnaryOp {
        op: UnaryOperator::Minus,
        operand,
      } => split(operand, -sign, out),
      other => out.push((other, sign)),
    }
  }
  let mut raw: Vec<(&Expr, i128)> = Vec::new();
  split(expr, 1, &mut raw);
  let mut poly: Vec<(MExp, Expr)> = Vec::new();
  for (term, sign) in raw {
    let (mono, mut coef_factors) = term_to_mexp_symbolic(term, vars)?;
    if sign < 0 {
      coef_factors.push(Expr::Integer(-1));
    }
    let coeff = match coef_factors.len() {
      0 => Expr::Integer(1),
      1 => coef_factors.remove(0),
      _ => {
        crate::evaluator::evaluate_expr_to_expr(&times(coef_factors)).ok()?
      }
    };
    mexp_add_term(&mut poly, mono, coeff)?;
  }
  Some(poly)
}

/// Render `(exponents, coefficient)` terms back to an `Expr` sum.
fn mexp_terms_to_expr(poly: &[(MExp, Expr)], vars: &[Expr]) -> Expr {
  if poly.is_empty() {
    return Expr::Integer(0);
  }
  let mut terms: Vec<Expr> = Vec::new();
  for (mono, coeff) in poly {
    let mut factors: Vec<Expr> = Vec::new();
    if !matches!(coeff, Expr::Integer(1)) || mono.iter().all(|&e| e == 0) {
      factors.push(coeff.clone());
    }
    for (j, &e) in mono.iter().enumerate() {
      if e == 1 {
        factors.push(vars[j].clone());
      } else if e > 1 {
        factors.push(pow(vars[j].clone(), Expr::Integer(e as i128)));
      }
    }
    terms.push(match factors.len() {
      1 => factors.remove(0),
      _ => times(factors),
    });
  }
  let sum = match terms.len() {
    1 => terms.remove(0),
    _ => plus(terms),
  };
  crate::evaluator::evaluate_expr_to_expr(&sum).unwrap_or(sum)
}

/// PolynomialReduce[poly, {g1, …, gk}, {x1, …, xn}] — multivariate division
/// in lexicographic order, with symbolic (not just rational) coefficients:
/// any part of a term that is not one of `vars` — a free parameter, `Pi`,
/// `Sqrt[3]`, … — rides along as an ordinary coefficient, added, multiplied
/// and divided through the evaluator exactly as the single-variable
/// division above does. Returns `None` (so the caller stays unevaluated)
/// for non-polynomial input (in the given `vars`) or a runaway reduction.
fn polynomial_reduce_multivar_symbolic(
  dividend: &Expr,
  divisors: &[Expr],
  vars: &[Expr],
) -> Option<Expr> {
  if vars.is_empty() || vars.len() > 6 {
    return None;
  }
  let eval = |e: &Expr| {
    crate::evaluator::evaluate_expr_to_expr(e).unwrap_or_else(|_| e.clone())
  };
  let expand = |e: &Expr| -> Expr { eval(&call1("Expand", e.clone())) };

  let mut p = expr_to_mexp_terms(&expand(dividend), vars)?;
  let mut div_terms: Vec<Vec<(MExp, Expr)>> =
    Vec::with_capacity(divisors.len());
  for d in divisors {
    div_terms.push(expr_to_mexp_terms(&expand(d), vars)?);
  }
  for dt in &mut div_terms {
    dt.sort_by(|a, b| b.0.cmp(&a.0));
  }
  let k = div_terms.len();
  let mut quotients: Vec<Vec<(MExp, Expr)>> = vec![Vec::new(); k];
  let mut remainder: Vec<(MExp, Expr)> = Vec::new();

  let mut guard = 0usize;
  loop {
    p.sort_by(|a, b| b.0.cmp(&a.0));
    let Some((lm_p, lc_p)) = p.first().cloned() else {
      break;
    };
    guard += 1;
    if guard > 100_000 {
      return None;
    }
    let mut reduced = false;
    for i in 0..k {
      let Some((lm_i, lc_i)) = div_terms[i].first().cloned() else {
        continue;
      };
      if lm_i.iter().zip(lm_p.iter()).all(|(di, pi)| di <= pi) {
        let factor = eval(&build_div(&lc_p, &lc_i));
        let shift: MExp =
          lm_p.iter().zip(lm_i.iter()).map(|(a, b)| a - b).collect();
        // `lm_i` (divisor `i`'s own leading monomial) never changes, and
        // `p`'s leading monomial strictly decreases every iteration, so
        // `shift` does too whenever this same divisor is chosen again —
        // this quotient can never receive the same monomial twice.
        quotients[i].push((shift.clone(), factor.clone()));
        // The divisor's own leading term exactly cancels `p`'s leading
        // term by construction (that is how `factor`/`shift` were chosen)
        // — drop it directly rather than spending two more evaluator
        // round trips proving a cancellation already known to happen, and
        // only walk the divisor's remaining terms.
        p.remove(0);
        for (dm, dc) in &div_terms[i][1..] {
          let sm: MExp =
            dm.iter().zip(shift.iter()).map(|(a, b)| a + b).collect();
          let sc =
            eval(&times(vec![Expr::Integer(-1), factor.clone(), dc.clone()]));
          mexp_add_term(&mut p, sm, sc)?;
        }
        reduced = true;
        break;
      }
    }
    if !reduced {
      // `p`'s leading monomial strictly decreases every iteration (whether
      // reduced or moved to the remainder), so it can never recur — no
      // divisor's leading term divides it, and no future subtraction can
      // ever reintroduce a monomial this large. Moving it is therefore a
      // plain append, with no merge-search or canceling evaluator call
      // needed on either side.
      remainder.push((lm_p.clone(), lc_p));
      p.remove(0);
    }
  }

  let q_exprs: Vec<Expr> = quotients
    .iter()
    .map(|q| mexp_terms_to_expr(q, vars))
    .collect();
  let r_expr = mexp_terms_to_expr(&remainder, vars);
  Some(Expr::List(vec![Expr::List(q_exprs.into()), r_expr].into()))
}

/// Perform polynomial long division p / q in variable var.
/// Returns (quotient, remainder) as expressions.
pub fn poly_divide_symbolic(
  p: &Expr,
  q: &Expr,
  var: &str,
) -> Result<(Expr, Expr), InterpreterError> {
  // Get coefficients of both polynomials
  let p_expanded = expand_and_combine(p);
  let q_expanded = expand_and_combine(q);

  let p_deg = max_power_int(&p_expanded, var).unwrap_or(0);
  let q_deg = max_power_int(&q_expanded, var).unwrap_or(0);
  // A negative top power (`ez/ex` in `ex`) is no polynomial to divide by,
  // and it would leave no coefficients to lead with.
  if p_deg < 0 || q_deg < 0 {
    return Err(InterpreterError::EvaluationError(format!(
      "PolynomialRemainder: not a polynomial in {var}"
    )));
  }

  if q_deg == 0 {
    // Dividing by a constant - check if it's zero
    let q_coeff =
      coefficient_ast(&[q.clone(), id_expr(var), Expr::Integer(0)])?;
    let q_str =
      expr_to_string(&crate::evaluator::evaluate_expr_to_expr(&q_coeff)?);
    if q_str == "0" {
      return Err(InterpreterError::EvaluationError(
        "PolynomialRemainder: division by zero polynomial".into(),
      ));
    }
  }

  // Extract coefficients for p
  let mut p_coeffs: Vec<Expr> = Vec::new();
  for i in 0..=p_deg {
    let c = coefficient_ast(&[p.clone(), id_expr(var), Expr::Integer(i)])?;
    p_coeffs.push(crate::evaluator::evaluate_expr_to_expr(&c)?);
  }

  // Extract coefficients for q
  let mut q_coeffs: Vec<Expr> = Vec::new();
  for i in 0..=q_deg {
    let c = coefficient_ast(&[q.clone(), id_expr(var), Expr::Integer(i)])?;
    q_coeffs.push(crate::evaluator::evaluate_expr_to_expr(&c)?);
  }

  // A leading coefficient that is zero in value though not in form (an
  // exact radical expression) does not set the degree.
  let is_zero_coeff = |c: &Expr| {
    expr_to_string(c) == "0" || super::helpers::is_exact_numeric_zero(c)
  };
  while q_coeffs.len() > 1 && is_zero_coeff(q_coeffs.last().unwrap()) {
    q_coeffs.pop();
  }
  if q_coeffs.len() == 1 && is_zero_coeff(&q_coeffs[0]) {
    return Err(InterpreterError::EvaluationError(
      "PolynomialRemainder: division by zero polynomial".into(),
    ));
  }
  let q_deg = q_coeffs.len() as i128 - 1;

  if p_deg < q_deg {
    // Remainder is p itself, quotient is 0
    return Ok((Expr::Integer(0), p_expanded));
  }

  // Polynomial long division using Expr arithmetic
  let mut remainder = p_coeffs;
  let mut quotient_coeffs =
    vec![Expr::Integer(0); (p_deg - q_deg + 1) as usize];
  let lead_q = q_coeffs.last().unwrap().clone();

  for i in (0..quotient_coeffs.len()).rev() {
    let rem_idx = i + q_coeffs.len() - 1;
    if rem_idx >= remainder.len() {
      continue;
    }

    // q_i = remainder[rem_idx] / lead_q
    let qi = build_div(&remainder[rem_idx], &lead_q);
    let qi = crate::evaluator::evaluate_expr_to_expr(&qi)?;

    quotient_coeffs[i] = qi.clone();

    // Subtract qi * q from remainder
    for j in 0..q_coeffs.len() {
      let sub = build_mul(&qi, &q_coeffs[j]);
      let sub = crate::evaluator::evaluate_expr_to_expr(&sub)?;
      let new_val = build_sub(&remainder[i + j], &sub);
      remainder[i + j] = crate::evaluator::evaluate_expr_to_expr(&new_val)?;
    }
  }

  // Coefficients with symbols are multiplied out.
  for coefficient in quotient_coeffs.iter_mut().chain(&mut remainder) {
    if !crate::functions::predicate_ast::is_numeric_q(coefficient) {
      *coefficient = expand_and_combine(coefficient);
    }
  }

  // Build quotient expression
  let quotient = coeffs_to_expr_symbolic(&quotient_coeffs, var);
  let rem = coeffs_to_expr_symbolic(&remainder, var);

  Ok((quotient, rem))
}

/// Build a division expression
fn build_div(a: &Expr, b: &Expr) -> Expr {
  if expr_to_string(b) == "1" {
    return a.clone();
  }
  div2(a.clone(), b.clone())
}

/// Build a multiplication expression
pub fn build_mul(a: &Expr, b: &Expr) -> Expr {
  times(vec![a.clone(), b.clone()])
}

/// Build a subtraction expression
pub fn build_sub(a: &Expr, b: &Expr) -> Expr {
  plus(vec![a.clone(), neg(b.clone())])
}

/// Build polynomial from symbolic coefficients
fn coeffs_to_expr_symbolic(coeffs: &[Expr], var: &str) -> Expr {
  let mut terms = Vec::new();
  for (i, coeff) in coeffs.iter().enumerate() {
    let c_str = expr_to_string(coeff);
    if c_str == "0" {
      continue;
    }
    let term = if i == 0 {
      coeff.clone()
    } else if i == 1 {
      if c_str == "1" {
        id_expr(var)
      } else {
        times(vec![coeff.clone(), id_expr(var)])
      }
    } else {
      let var_power = pow(id_expr(var), Expr::Integer(i as i128));
      if c_str == "1" {
        var_power
      } else {
        times(vec![coeff.clone(), var_power])
      }
    };
    terms.push(term);
  }

  if terms.is_empty() {
    Expr::Integer(0)
  } else if terms.len() == 1 {
    terms.into_iter().next().unwrap()
  } else {
    plus(terms)
  }
}
