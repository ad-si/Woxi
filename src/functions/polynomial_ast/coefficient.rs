use super::*;
use crate::evaluator::pattern_matching::expr_equal;

use crate::functions::calculus_ast::{is_constant_wrt, simplify};

// ─── Coefficient ────────────────────────────────────────────────────

/// Coefficient[expr, form] / Coefficient[expr, var] / Coefficient[expr, var, n]
///
/// Three forms:
/// - Coefficient[expr, var]      → coefficient of var^1
/// - Coefficient[expr, var, n]   → coefficient of var^n
/// - Coefficient[expr, x^n]      → coefficient of x^n (monomial form)
pub(crate) fn expr_contains_identifier(expr: &Expr, name: &str) -> bool {
  match expr {
    Expr::Identifier(n) => n == name,
    Expr::BinaryOp { left, right, .. } => {
      expr_contains_identifier(left, name)
        || expr_contains_identifier(right, name)
    }
    Expr::UnaryOp { operand, .. } => expr_contains_identifier(operand, name),
    Expr::FunctionCall { args, .. } => {
      args.iter().any(|a| expr_contains_identifier(a, name))
    }
    Expr::List(items) => {
      items.iter().any(|a| expr_contains_identifier(a, name))
    }
    Expr::Comparison { operands, .. } => {
      operands.iter().any(|a| expr_contains_identifier(a, name))
    }
    _ => false,
  }
}

/// Whether `e` holds a `/` operator node anywhere. `canonicalize_divide_in_expr`
/// is a no-op without one, so this keeps the rewrite (and the re-entry it
/// triggers) off the common path.
fn contains_divide_node(e: &Expr) -> bool {
  match e {
    Expr::BinaryOp {
      op: BinaryOperator::Divide,
      ..
    } => true,
    Expr::BinaryOp { left, right, .. } => {
      contains_divide_node(left) || contains_divide_node(right)
    }
    Expr::UnaryOp { operand, .. } => contains_divide_node(operand),
    Expr::FunctionCall { args, .. } => args.iter().any(contains_divide_node),
    Expr::List(items) => items.iter().any(contains_divide_node),
    _ => false,
  }
}

pub fn coefficient_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  // The extraction assembles its answer structurally (`Times[I, 2]`); give
  // back the evaluated, canonical form (`2 I`).
  let result = coefficient_inner(args)?;
  if matches!(&result, Expr::FunctionCall { name, .. } if name == "Coefficient")
  {
    return Ok(result);
  }
  crate::evaluator::evaluate_expr_to_expr(&result)
}

/// Whether `Coefficient[f, form, e]` can take `e` for an exponent.
fn is_exponent(e: &Expr) -> bool {
  crate::functions::predicate_ast::is_numeric_q(e)
}

fn coefficient_inner(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() < 2 || args.len() > 3 {
    return Err(InterpreterError::EvaluationError(
      "Coefficient expects 2 or 3 arguments".into(),
    ));
  }

  // A bare number in the form slot (Coefficient[x^2, 5]) is not a valid
  // variable: wolframscript emits Coefficient::ivar and returns the call
  // unevaluated rather than treating the number as an absent monomial and
  // returning 0. Symbolic monomial forms (x^2, 2 y, x + 1) stay valid.
  let is_number_literal = matches!(
    &args[1],
    Expr::Integer(_)
      | Expr::Real(_)
      | Expr::BigInteger(_)
      | Expr::BigFloat(_, _)
  ) || matches!(&args[1], Expr::FunctionCall { name, .. } if name == "Rational");
  if is_number_literal
    && args.len() == 3
    && (!is_exponent(&args[2]) || matches!(&args[2], Expr::Real(_)))
  {
    return Ok(Expr::Integer(0));
  }
  if is_number_literal {
    crate::emit_message(&crate::syntax::format_message_slots(
      "Coefficient::ivar: {} is not a valid variable.",
      &[&args[1]],
    ));
    return Ok(unevaluated("Coefficient", args));
  }

  // `Together` (and anything else that assembles a quotient structurally)
  // hands back a `Divide` node, which is `Times[a, Power[b, -1]]` spelled
  // another way. The analysis below only understands the canonical spelling,
  // and reads a polynomial written the other way as zero — which is how a
  // rule-based integration silently lost whole terms.
  if contains_divide_node(&args[0]) {
    let mut rewritten = args.to_vec();
    rewritten[0] =
      crate::evaluator::assignment::canonicalize_divide_in_expr(&args[0]);
    return coefficient_ast(&rewritten);
  }

  // SeriesData input: reduce via `Normal` first so the ordinary polynomial
  // path can extract the coefficient (Coefficient[Series[Exp[x],{x,0,5}],x,3]
  // -> 1/6), matching wolframscript.
  if let Expr::FunctionCall { name, .. } = &args[0]
    && name == "SeriesData"
  {
    let normalized = crate::evaluator::evaluate_function_call_ast(
      "Normal",
      &[args[0].clone()],
    )?;
    // (An invalid series stays, and is a constant.)
    if matches!(&normalized, Expr::FunctionCall { name, .. }
      if name == "SeriesData")
    {
      let constant = matches!(args.get(2), Some(Expr::Integer(0)));
      return Ok(if constant {
        normalized
      } else {
        Expr::Integer(0)
      });
    }
    let mut new_args = args.to_vec();
    new_args[0] = normalized;
    return coefficient_ast(&new_args);
  }

  // Monomial form: Coefficient[expr, x^n] → Coefficient[expr, x, n].
  // Only rewrite when no explicit exponent was passed as the 3rd arg.
  if args.len() == 2
    && let Some((inner_var, inner_pow)) = as_var_power(&args[1])
  {
    let rewritten = vec![
      args[0].clone(),
      Expr::Identifier(inner_var),
      Expr::Integer(inner_pow),
    ];
    return coefficient_ast(&rewritten);
  }

  // Multivariate monomial form: Coefficient[expr, x^a * y^b * ...] →
  // coefficient of the exact monomial across all listed variables.
  if args.len() == 2
    && let Some(var_powers) = as_multivar_monomial(&args[1])
    && var_powers.len() > 1
  {
    return Ok(coefficient_of_monomial(&args[0], &var_powers));
  }

  // A power of a product of variables is the product of their powers.
  if let [f, form, Expr::Integer(n @ 2..)] = args
    && let Some(powers) = as_multivar_monomial(form)
    && powers.len() > 1
  {
    let powers: Vec<_> = powers.into_iter().map(|(v, k)| (v, k * n)).collect();
    return Ok(coefficient_of_monomial(f, &powers));
  }

  // Any other exponent: the terms with exactly that power of the form.
  if let [f, form, exponent] = args
    && !matches!(exponent, Expr::Integer(_))
  {
    return Ok(coefficient_of_exact_power(f, form, exponent));
  }

  // Composite form like `2*x` or `b*x` — anything beyond a bare symbol or
  // pure variable monomial. Wolfram matches this as a literal factor
  // multiset: each term in the expanded expression must contain every
  // factor of `form`; the remaining factors are the coefficient. For the
  // 3-arg form only `n = 1` is well-defined this way; other powers
  // depend on canonicalization quirks we don't reproduce.
  if !matches!(&args[1], Expr::Identifier(_)) {
    let form_factors = collect_form_factors(&args[1]);
    let is_bare_symbol = form_factors.len() == 1
      && matches!(&form_factors[0], Expr::Identifier(_));
    if !form_factors.is_empty() && !is_bare_symbol {
      if args.len() == 3 && !matches!(&args[2], Expr::Integer(1)) {
        // A single non-symbol kernel (`Sqrt[5]`, `Sin[x]`, `f[y]`) is a
        // variable like any symbol: `Coefficient[3 - 2 Sqrt[5], Sqrt[5],
        // 0]` is 3.
        if let ([kernel], Expr::Integer(_)) =
          (form_factors.as_slice(), &args[2])
          && !is_numeric_factor(kernel)
        {
          return coefficient_of_kernel(&args[0], kernel, &args[2]);
        }
        // A numeric multiple of a variable is no power of anything.
        if matches!(&args[2], Expr::Integer(_))
          && form_factors.iter().any(is_numeric_factor)
        {
          return Ok(Expr::Integer(0));
        }
        return Ok(unevaluated("Coefficient", args));
      }
      return Ok(coefficient_of_general_form(&args[0], &form_factors));
    }
  }

  let var = match &args[1] {
    Expr::Identifier(name) => name.as_str(),
    _ => {
      return Err(InterpreterError::EvaluationError(
        "Second argument of Coefficient must be a symbol".into(),
      ));
    }
  };
  let power: i128 = if args.len() == 3 {
    match &args[2] {
      Expr::Integer(n) => *n,
      _ => {
        return Ok(unevaluated("Coefficient", args));
      }
    }
  } else {
    1
  };

  // Fast path for `Coefficient[expr, var, 0]` when expr doesn't mention
  // var: the whole expression is the coefficient of var^0, and Expanding
  // would needlessly change the user's canonical form (matches
  // wolframscript).
  if power == 0 && !expr_contains_identifier(&args[0], var) {
    return Ok(args[0].clone());
  }

  // First expand, then extract coefficient
  let expanded = expand_expr(&args[0]);
  let terms = collect_additive_terms(&expanded);
  let mut coeff_sum: Vec<Expr> = Vec::new();

  for term in &terms {
    let (p, c) = term_power_and_coeff(term, var, TermMode::Coefficient);
    if p == power {
      coeff_sum.push(c);
    }
  }

  if coeff_sum.is_empty() {
    Ok(Expr::Integer(0))
  } else if coeff_sum.len() == 1 {
    Ok(coeff_sum.remove(0))
  } else {
    // Sum all coefficient contributions
    let mut result = coeff_sum.remove(0);
    for c in coeff_sum {
      result = plus2(result, c);
    }
    Ok(simplify(result))
  }
}

/// What multiplies `form^exponent` in the terms of the expanded `f`, for an
/// exponent that is no integer.
fn coefficient_of_exact_power(f: &Expr, form: &Expr, exponent: &Expr) -> Expr {
  let same = crate::evaluator::expr_equal;
  let expanded = expand_expr(f);
  let mut coefficients = Vec::new();
  for term in collect_additive_terms(&expanded) {
    let mut factors = super::collect_multiplicative_factors(&term);
    let at = factors.iter().position(|factor| {
      crate::functions::symbolic_sums::as_power(factor)
        .is_some_and(|(base, e)| same(&base, form) && same(&e, exponent))
    });
    if let Some(at) = at {
      factors.remove(at);
      coefficients.push(crate::helpers::times(factors));
    }
  }
  crate::helpers::plus(coefficients)
}

/// Whether a form factor is a plain number (`2` in `2 x`), which can't
/// serve as a variable.
fn is_numeric_factor(e: &Expr) -> bool {
  matches!(
    e,
    Expr::Integer(_) | Expr::Real(_) | Expr::BigInteger(_) | Expr::BigFloat(..)
  ) || matches!(e, Expr::FunctionCall { name, .. } if name == "Rational")
}

/// `Coefficient[expr, kernel, n]` for a non-symbol kernel (`Sqrt[5]`,
/// `Sin[x]`): the expanded `expr` with the kernel standing in as a fresh
/// variable, so the coefficient is read off exactly as for a symbol.
fn coefficient_of_kernel(
  expr: &Expr,
  kernel: &Expr,
  power: &Expr,
) -> Result<Expr, InterpreterError> {
  const FRESH: &str = "$__CoefficientKernel__";
  let fresh = Expr::Identifier(FRESH.to_string());
  if !expr_contains_identifier(
    &super::solve::substitute_expr(expr, kernel, &fresh),
    FRESH,
  ) {
    // A kernel the expression doesn't hold: all of it is the constant term.
    return Ok(if matches!(power, Expr::Integer(0)) {
      expr.clone()
    } else {
      Expr::Integer(0)
    });
  }
  // Expanded with evaluation, so products of the kernel with itself
  // collapse first (`Sqrt[5] Sqrt[5]` is 5, not a second power).
  let expanded = crate::evaluator::evaluate_function_call_ast(
    "Expand",
    std::slice::from_ref(expr),
  )?;
  let abstracted = super::solve::substitute_expr(&expanded, kernel, &fresh);
  let coeff = coefficient_inner(&[abstracted, fresh.clone(), power.clone()])?;
  Ok(super::solve::substitute_expr(&coeff, &fresh, kernel))
}

/// Decompose a product-of-variable-powers monomial (e.g. `x^2 * y^3 * z`)
/// into a list of (var, power) pairs. Returns `None` if any factor isn't a
/// variable or variable^integer. Single vars like `x` count as `x^1`.
fn as_multivar_monomial(expr: &Expr) -> Option<Vec<(String, i128)>> {
  let mut factors = Vec::new();
  collect_product_factors(expr, &mut factors);
  let mut result = Vec::new();
  for f in &factors {
    match f {
      Expr::Identifier(v) => result.push((v.clone(), 1)),
      Expr::BinaryOp {
        op: BinaryOperator::Power,
        left,
        right,
      } => {
        if let (Expr::Identifier(v), Expr::Integer(n)) =
          (left.as_ref(), right.as_ref())
          && *n >= 1
        {
          result.push((v.clone(), *n));
        } else {
          return None;
        }
      }
      Expr::FunctionCall { name, args }
        if name == "Power" && args.len() == 2 =>
      {
        if let (Expr::Identifier(v), Expr::Integer(n)) = (&args[0], &args[1])
          && *n >= 1
        {
          result.push((v.clone(), *n));
        } else {
          return None;
        }
      }
      _ => return None,
    }
  }
  if result.is_empty() {
    None
  } else {
    Some(result)
  }
}

fn collect_product_factors(expr: &Expr, out: &mut Vec<Expr>) {
  match expr {
    Expr::BinaryOp {
      op: BinaryOperator::Times,
      left,
      right,
    } => {
      collect_product_factors(left, out);
      collect_product_factors(right, out);
    }
    Expr::FunctionCall { name, args } if name == "Times" => {
      for a in args {
        collect_product_factors(a, out);
      }
    }
    _ => out.push(expr.clone()),
  }
}

/// Decompose `expr` into a flat list of top-level multiplicative factors,
/// folding leading-minus signs into the numeric factor so that `-2*x*y` and
/// `Times[-2, x, y]` produce the same multiset `[-2, x, y]`.
fn collect_form_factors(expr: &Expr) -> Vec<Expr> {
  let mut factors = Vec::new();
  collect_factors_with_sign(expr, false, &mut factors);
  factors
}

fn collect_factors_with_sign(expr: &Expr, negate: bool, out: &mut Vec<Expr>) {
  match expr {
    Expr::BinaryOp {
      op: BinaryOperator::Times,
      left,
      right,
    } => {
      collect_factors_with_sign(left, negate, out);
      collect_factors_with_sign(right, false, out);
    }
    Expr::FunctionCall { name, args } if name == "Times" => {
      let mut first = true;
      for a in args {
        collect_factors_with_sign(a, negate && first, out);
        first = false;
      }
    }
    Expr::UnaryOp {
      op: UnaryOperator::Minus,
      operand,
    } => {
      collect_factors_with_sign(operand, !negate, out);
    }
    _ => {
      if negate {
        out.push(negate_factor(expr));
      } else {
        out.push(expr.clone());
      }
    }
  }
}

fn negate_factor(expr: &Expr) -> Expr {
  match expr {
    Expr::Integer(n) => Expr::Integer(-n),
    Expr::Real(r) => Expr::Real(-r),
    _ => neg1(expr.clone()),
  }
}

/// Multiply a list of factors into a single Expr, folding identity factors.
fn factors_to_product(factors: &[Expr]) -> Expr {
  let mut iter = factors.iter().cloned();
  let Some(first) = iter.next() else {
    return Expr::Integer(1);
  };
  iter.fold(first, |acc, f| multiply_exprs(&acc, &f))
}

/// Return `Some(remaining)` if `needed` is a sub-multiset of `available`
/// (compared with `expr_equal`); otherwise `None`.
fn factor_subset_remainder(
  available: &[Expr],
  needed: &[Expr],
) -> Option<Vec<Expr>> {
  let mut remaining: Vec<Expr> = available.to_vec();
  for need in needed {
    let pos = remaining.iter().position(|f| expr_equal(f, need))?;
    remaining.remove(pos);
  }
  Some(remaining)
}

/// 2-arg `Coefficient` for forms that aren't a plain symbol or pure
/// variable monomial — e.g. `2*x`, `(-2)*x`, `b*x`. Each expanded term
/// must contain the form's factor multiset literally; the leftover
/// factors form the contribution.
fn coefficient_of_general_form(expr: &Expr, form_factors: &[Expr]) -> Expr {
  let expanded = expand_expr(expr);
  let terms = collect_additive_terms(&expanded);
  let mut contributions: Vec<Expr> = Vec::new();
  for term in &terms {
    let term_factors = collect_form_factors(term);
    if let Some(remaining) =
      factor_subset_remainder(&term_factors, form_factors)
    {
      contributions.push(factors_to_product(&remaining));
    }
  }
  if contributions.is_empty() {
    return Expr::Integer(0);
  }
  if contributions.len() == 1 {
    return contributions.remove(0);
  }
  let mut result = contributions.remove(0);
  for c in contributions {
    result = plus2(result, c);
  }
  simplify(result)
}

/// Extract the coefficient of a multivariate monomial from a polynomial.
fn coefficient_of_monomial(expr: &Expr, var_powers: &[(String, i128)]) -> Expr {
  let expanded = expand_expr(expr);
  let terms = collect_additive_terms(&expanded);
  let mut coeff_sum: Vec<Expr> = Vec::new();

  for term in &terms {
    // Peel off each requested variable's power from the term.
    let mut remaining = term.clone();
    let mut matches_all = true;
    for (var, want_power) in var_powers {
      let (p, c) = term_var_power_and_coeff(&remaining, var);
      if p != *want_power {
        matches_all = false;
        break;
      }
      remaining = c;
    }
    if matches_all {
      // The remaining factor must be constant w.r.t. all requested vars.
      let all_constant = var_powers
        .iter()
        .all(|(v, _)| is_constant_wrt(&remaining, v));
      if all_constant {
        coeff_sum.push(remaining);
      }
    }
  }

  if coeff_sum.is_empty() {
    Expr::Integer(0)
  } else if coeff_sum.len() == 1 {
    coeff_sum.remove(0)
  } else {
    let mut result = coeff_sum.remove(0);
    for c in coeff_sum {
      result = plus2(result, c);
    }
    simplify(result)
  }
}

/// If `expr` is `x^n` for a plain symbol `x` and positive integer `n`,
/// return `Some((x, n))`. Used by Coefficient to accept monomial forms.
fn as_var_power(expr: &Expr) -> Option<(String, i128)> {
  match expr {
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      left,
      right,
    } => {
      if let (Expr::Identifier(name), Expr::Integer(n)) =
        (left.as_ref(), right.as_ref())
        && *n >= 1
      {
        return Some((name.clone(), *n));
      }
      None
    }
    Expr::FunctionCall { name, args } if name == "Power" && args.len() == 2 => {
      if let (Expr::Identifier(v), Expr::Integer(n)) = (&args[0], &args[1])
        && *n >= 1
      {
        return Some((v.clone(), *n));
      }
      None
    }
    _ => None,
  }
}

/// Build a nested list of zeros with the given shape.
/// For an empty shape, returns a single Expr::Integer(0) (a scalar).
fn zero_array(shape: &[i128]) -> Expr {
  if shape.is_empty() {
    Expr::Integer(0)
  } else {
    let inner = zero_array(&shape[1..]);
    Expr::List(vec![inner; shape[0] as usize].into())
  }
}

/// Recursively extract coefficients for a sequence of variables, producing a
/// rectangular nested list with shape (d1+1, d2+1, …, dn+1). Powers past the
/// actual degree in a slice pad with zeros of the correct sub-shape.
///
/// Every coefficient is taken in a single pass over the already-expanded
/// polynomial: calling `coefficient_ast` once per power would re-expand the
/// input each time, making high powers such as `(2 x + 3)^60` quadratically
/// slow on top of the cubic expansion cost.
fn coefficient_list_multi(
  poly: &Expr,
  vars: &[&str],
  shape: &[i128],
  pole: &mut bool,
) -> Result<Expr, InterpreterError> {
  let Some((&var, rest)) = vars.split_first() else {
    return Ok(poly.clone());
  };
  let len = usize::try_from(shape[0]).unwrap_or(0);
  let buckets =
    coefficient_list_buckets(&collect_additive_terms(poly), var, len, pole)?;
  let items = buckets
    .into_iter()
    .map(|slice| {
      if rest.is_empty() {
        Ok(slice)
      } else if matches!(&slice, Expr::Integer(0)) {
        // Slice is identically zero in the remaining variables: fill with
        // zeros of the correct shape instead of recursing.
        Ok(zero_array(&shape[1..]))
      } else {
        coefficient_list_multi(&slice, rest, &shape[1..], pole)
      }
    })
    .collect::<Result<Vec<_>, _>>()?;
  Ok(Expr::List(items.into()))
}

/// [`coefficient_list_ast`] for a computation's own use: the messages a
/// user's `CoefficientList` call would print (an exponent out of bounds, a
/// non-polynomial) are the computation's business, not the user's — it
/// reads an unevaluated result as "no coefficient list" and moves on.
pub fn coefficient_list_quiet(args: &[Expr]) -> Result<Expr, InterpreterError> {
  crate::quietly(|| coefficient_list_ast(args))
}

/// CoefficientList[poly, var] - list of coefficients from power 0 to degree.
/// CoefficientList[poly, {x1, x2, …}] - rectangular nested list of coefficients
/// indexed by (x1^p1, x2^p2, …).
pub fn coefficient_list_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  // CoefficientList[poly, vars, dims]: the coefficient array cut or padded
  // with zeros to the dimensions `dims`.
  if args.len() == 3 {
    let dims: Option<Vec<usize>> = match (&args[1], &args[2]) {
      (Expr::List(vars), Expr::List(ds)) if vars.len() == ds.len() => ds
        .iter()
        .map(|d| {
          crate::functions::math_ast::expr_to_i128(d)
            .and_then(|n| usize::try_from(n).ok())
        })
        .collect::<Option<_>>(),
      (Expr::List(_), _) => None,
      (_, d) => crate::functions::math_ast::expr_to_i128(d)
        .and_then(|n| usize::try_from(n).ok())
        .map(|n| vec![n]),
    };
    let Some(dims) = dims else {
      let template = if matches!(args[2], Expr::List(_)) {
        "CoefficientList::padlist: Padding {} for CoefficientList is not a \
         list of non-negative machine integers."
      } else {
        "CoefficientList::pad1: Padding {} for CoefficientList is not a \
         non-negative machine integer."
      };
      crate::emit_message(&crate::syntax::format_message_slots(
        template,
        &[&args[2]],
      ));
      return Ok(unevaluated("CoefficientList", args));
    };
    if let Expr::List(polys) = &args[0] {
      return Ok(Expr::List(
        polys
          .iter()
          .map(|p| {
            coefficient_list_ast(&[p.clone(), args[1].clone(), args[2].clone()])
          })
          .collect::<Result<Vec<_>, _>>()?
          .into(),
      ));
    }
    let full = coefficient_list_ast(&args[..2])?;
    if !matches!(full, Expr::List(_)) {
      return Ok(unevaluated("CoefficientList", args));
    }
    fn reshape(e: &Expr, dims: &[usize]) -> Expr {
      let Some((&d, rest)) = dims.split_first() else {
        return e.clone();
      };
      let items: &[Expr] = match e {
        Expr::List(items) => items,
        _ => &[],
      };
      Expr::List(
        (0..d)
          .map(|i| match items.get(i) {
            Some(item) => reshape(item, rest),
            None => reshape(&Expr::Integer(0), rest),
          })
          .collect::<Vec<_>>()
          .into(),
      )
    }
    return Ok(reshape(&full, &dims));
  }
  if args.len() != 2 {
    return Err(InterpreterError::EvaluationError(
      "CoefficientList expects 2 arguments".into(),
    ));
  }

  // Without variables only the modulus is applied.
  if crate::syntax::is_rule_expr(&args[1]) {
    if let Some((Expr::Identifier(option), Expr::Integer(modulus), _)) =
      crate::functions::expr_form::rule_parts(&args[1])
      && option == "Modulus"
      && *modulus >= 0
    {
      let expanded = call1("Expand", args[0].clone());
      return crate::evaluator::evaluate_expr_to_expr(&if *modulus == 0 {
        expanded
      } else {
        call("PolynomialMod", vec![expanded, Expr::Integer(*modulus)])
      });
    }
    crate::emit_message(&crate::syntax::format_message_slots(
      "CoefficientList::poly: {} is not a polynomial.",
      &[&args[0]],
    ));
    return Ok(unevaluated("CoefficientList", args));
  }

  // A bare number in the variable slot (CoefficientList[x^2, 5]) is not a
  // valid variable: wolframscript emits CoefficientList::ivar and returns the
  // call unevaluated. Symbolic variables and forms stay valid.
  let candidates = match &args[1] {
    Expr::List(vars) => &vars[..],
    var => std::slice::from_ref(var),
  };
  if let Some(bad) = candidates.iter().find(|v| {
    crate::evaluator::pattern_matching::is_number(v)
      || matches!(v, Expr::FunctionCall { name, .. } if name == "Rational")
      || crate::functions::predicate_ast::is_complex_number(v)
  }) {
    crate::emit_message(&format!(
      "CoefficientList::ivar: {} is not a valid variable.",
      crate::syntax::expr_to_message_form(bad)
    ));
    return Ok(unevaluated("CoefficientList", args));
  }

  // A list of polynomials gives the list of their coefficient lists.
  if let Expr::List(polys) = &args[0] {
    return Ok(Expr::List(
      polys
        .iter()
        .map(|p| coefficient_list_ast(&[p.clone(), args[1].clone()]))
        .collect::<Result<Vec<_>, _>>()?
        .into(),
    ));
  }

  // SeriesData input: reduce via `Normal` first so the ordinary polynomial
  // path can extract the coefficients and trim trailing zeros.
  let normalized = match &args[0] {
    Expr::FunctionCall { name, .. } if name == "SeriesData" => {
      crate::evaluator::evaluate_function_call_ast(
        "Normal",
        &[args[0].clone()],
      )?
    }
    _ => args[0].clone(),
  };
  // A rational expression whose denominators cancel is the polynomial it
  // equals: `(2 x^2 + 3 x - 2) b/(2 + x)` has the coefficients of
  // `b (2 x - 1)`.
  let is_polynomial = |e: &Expr| {
    matches!(
      crate::evaluator::evaluate_function_call_ast(
        "PolynomialQ",
        &[e.clone(), args[1].clone()],
      ),
      Ok(Expr::Identifier(ref t)) if t == "True"
    )
  };
  let normalized = if is_polynomial(&normalized) {
    normalized
  } else {
    match crate::evaluator::evaluate_function_call_ast(
      "Together",
      std::slice::from_ref(&normalized),
    )
    .and_then(|together| {
      crate::evaluator::evaluate_function_call_ast("Cancel", &[together])
    }) {
      Ok(canceled) if is_polynomial(&canceled) => canceled,
      _ => normalized,
    }
  };

  // Multivariate form: CoefficientList[poly, {x1, x2, …}]
  if let Expr::List(var_items) = &args[1] {
    // The zero polynomial has no coefficients.
    if matches!(normalized, Expr::Integer(0)) && !var_items.is_empty() {
      return Ok(Expr::List(Vec::new().into()));
    }
    let mut var_names: Vec<&str> = Vec::with_capacity(var_items.len());
    for item in var_items {
      match item {
        Expr::Identifier(name) => var_names.push(name.as_str()),
        _ => {
          return Ok(unevaluated("CoefficientList", args));
        }
      }
    }
    let expanded = expand_and_combine(&normalized);
    let terms = collect_additive_terms(&expanded);
    let shape: Vec<i128> = var_names
      .iter()
      .map(|v| coefficient_list_degree(&terms, v) + 1)
      .collect();
    if let Some(refused) =
      coefficient_list_too_large(&shape, &expanded, &var_names, args)?
    {
      return Ok(refused);
    }
    let mut pole = false;
    let result =
      coefficient_list_multi(&expanded, &var_names, &shape, &mut pole)?;
    if pole {
      emit_not_polynomial(&args[0]);
    }
    return Ok(result);
  }

  let var = match &args[1] {
    Expr::Identifier(name) => name.as_str(),
    _ => {
      return Ok(unevaluated("CoefficientList", args));
    }
  };

  // The zero polynomial has no coefficients.
  if matches!(normalized, Expr::Integer(0)) {
    return Ok(Expr::List(Vec::new().into()));
  }

  // When `var` is absent the whole (unexpanded) expression is the sole
  // coefficient of var^0 — expanding would needlessly change the user's
  // canonical form (matches `coefficient_ast`'s var^0 fast path and
  // wolframscript, e.g. CoefficientList[(x + y)^3, z] -> {(x + y)^3}).
  if !expr_contains_identifier(&normalized, var) {
    return Ok(Expr::List(vec![normalized].into()));
  }

  let expanded = expand_and_combine(&normalized);
  let degree = coefficient_list_degree(&collect_additive_terms(&expanded), var);
  if let Some(refused) =
    coefficient_list_too_large(&[degree + 1], &expanded, &[var], args)?
  {
    return Ok(refused);
  }
  let mut pole = false;
  let result =
    coefficient_list_multi(&expanded, &[var], &[degree + 1], &mut pole)?;
  if pole {
    emit_not_polynomial(&args[0]);
  }
  Ok(result)
}

/// A coefficient array of this shape (one more than each degree) that
/// CoefficientList refuses: an exponent of 2^28 or more is out of its
/// bounds. Otherwise the memory for the array is reserved.
fn coefficient_list_too_large(
  shape: &[i128],
  expanded: &Expr,
  vars: &[&str],
  args: &[Expr],
) -> Result<Option<Expr>, InterpreterError> {
  // A power of a variable past the i128 degrees: var^BigInteger.
  fn has_big_power(e: &Expr, vars: &[&str]) -> bool {
    match e {
      Expr::FunctionCall { name, args }
        if name == "Power" && args.len() == 2 =>
      {
        matches!((&args[0], &args[1]), (Expr::Identifier(v), Expr::BigInteger(b))
          if vars.contains(&v.as_str()) && b.sign() == num_bigint::Sign::Plus)
          || args.iter().any(|a| has_big_power(a, vars))
      }
      Expr::BinaryOp {
        op: crate::syntax::BinaryOperator::Power,
        left,
        right,
      } => {
        matches!((&**left, &**right), (Expr::Identifier(v), Expr::BigInteger(b))
          if vars.contains(&v.as_str()) && b.sign() == num_bigint::Sign::Plus)
          || has_big_power(left, vars)
          || has_big_power(right, vars)
      }
      _ => crate::syntax::expr_children(e)
        .into_iter()
        .any(|c| has_big_power(c, vars)),
    }
  }
  if shape.iter().any(|d| *d > 1 << 28) || has_big_power(expanded, vars) {
    crate::emit_message(
      "CoefficientList::lrgexp: Exponent is out of bounds for function CoefficientList.",
    );
    return Ok(Some(unevaluated("CoefficientList", args)));
  }
  let cells = shape
    .iter()
    .try_fold(1u128, |acc, d| acc.checked_mul(*d as u128))
    .unwrap_or(u128::MAX);
  crate::evaluator::reserve_memory(
    cells.saturating_mul(std::mem::size_of::<Expr>() as u128),
  )?;
  Ok(None)
}

/// The highest power of `var` that `CoefficientList` lists for these
/// additive terms: terms that are no polynomial in `var` count as power 0.
fn coefficient_list_degree(terms: &[Expr], var: &str) -> i128 {
  terms
    .iter()
    .map(|t| term_power_and_coeff(t, var, TermMode::CoefficientList).0)
    .filter(|&p| p >= 0)
    .max()
    .unwrap_or(0)
}

/// The coefficients of `var^0 … var^(len - 1)` in a sum of `terms`, as
/// Wolfram's `CoefficientList` reads them. A factor that depends on `var`
/// other than as an integer power of it (`3^x`, `Sin[x]`, `Sqrt[1 + x^2]`)
/// is part of a coefficient, as in `Coefficient`: CoefficientList[Sin[x]
/// x^2 + 3^x, x] is {3^x, 0, Sin[x]}. A term that is no polynomial in `var`
/// at all (`Sqrt[x]`, `1/x`, `x/(1 + x)`) belongs entirely to `var^0`; one
/// with a pole sets `pole`, for the `CoefficientList::poly` message.
fn coefficient_list_buckets(
  terms: &[Expr],
  var: &str,
  len: usize,
  pole: &mut bool,
) -> Result<Vec<Expr>, InterpreterError> {
  let mut by_power: Vec<Vec<Expr>> = vec![Vec::new(); len];
  let mut has_pole = false;
  let mut has_root_of_var = false;
  for term in terms {
    let (p, c) = term_power_and_coeff(term, var, TermMode::CoefficientList);
    match usize::try_from(p) {
      Ok(p) if p < len => by_power[p].push(c),
      _ => {
        has_pole |= has_negative_power_of(term, var);
        has_root_of_var |= has_fractional_power_of_var(term, var);
        by_power[0].push(term.clone());
      }
    }
  }
  // Wolfram reads an expression with a fractional power of `var` itself in
  // a root of `var`, where a pole goes unreported: CoefficientList[1/x +
  // Sqrt[x], x] gives no message.
  *pole |= has_pole && !has_root_of_var;
  by_power
    .into_iter()
    .map(|bucket| {
      let summed = if bucket.is_empty() {
        Expr::Integer(0)
      } else {
        crate::functions::math_ast::plus_ast(&bucket)
          .unwrap_or(Expr::Integer(0))
      };
      crate::evaluator::evaluate_expr_to_expr(&summed)
    })
    .collect()
}

/// CoefficientList::poly: `expr` is not a polynomial.
fn emit_not_polynomial(expr: &Expr) {
  crate::emit_message(&crate::syntax::format_message_with_expr(
    "CoefficientList::poly: ",
    expr,
    " is not a polynomial.",
  ));
}

/// Whether a multiplicative term has a factor `base^-n` (n a positive
/// integer) with a `base` that depends on `var`: `1/x`, `x/(1 + x)`.
fn has_negative_power_of(term: &Expr, var: &str) -> bool {
  let negative_power = |base: &Expr, exp: &Expr| {
    matches!(exp, Expr::Integer(n) if *n < 0) && !is_constant_wrt(base, var)
  };
  match term {
    Expr::BinaryOp {
      op: BinaryOperator::Times,
      left,
      right,
    } => has_negative_power_of(left, var) || has_negative_power_of(right, var),
    Expr::BinaryOp {
      op: BinaryOperator::Divide,
      left,
      right,
    } => !is_constant_wrt(right, var) || has_negative_power_of(left, var),
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      left,
      right,
    } => negative_power(left, right),
    Expr::UnaryOp { operand, .. } => has_negative_power_of(operand, var),
    Expr::FunctionCall { name, args } if name == "Times" => {
      args.iter().any(|a| has_negative_power_of(a, var))
    }
    Expr::FunctionCall { name, args } if name == "Power" && args.len() == 2 => {
      negative_power(&args[0], &args[1])
    }
    _ => false,
  }
}

/// Whether a multiplicative term has a factor `var^e` with a non-integer
/// numeric exponent: `Sqrt[x]`, `x^(-3/2)`.
fn has_fractional_power_of_var(term: &Expr, var: &str) -> bool {
  let root = |base: &Expr, exp: &Expr| {
    matches!(base, Expr::Identifier(n) if n == var)
      && !matches!(exp, Expr::Integer(_) | Expr::BigInteger(_))
      && crate::functions::math_ast::expr_to_big_rational(exp).is_some()
  };
  match term {
    Expr::BinaryOp {
      op: BinaryOperator::Times | BinaryOperator::Divide,
      left,
      right,
    } => {
      has_fractional_power_of_var(left, var)
        || has_fractional_power_of_var(right, var)
    }
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      left,
      right,
    } => root(left, right),
    Expr::UnaryOp { operand, .. } => has_fractional_power_of_var(operand, var),
    Expr::FunctionCall { name, args } if name == "Times" => {
      args.iter().any(|a| has_fractional_power_of_var(a, var))
    }
    Expr::FunctionCall { name, args } if name == "Power" && args.len() == 2 => {
      root(&args[0], &args[1])
    }
    _ => false,
  }
}

/// Collect all additive terms from an expression (flattening Plus).
///
/// Walked with an explicit worklist rather than by recursion: a `Plus` chain is
/// stored as a LEFT-NESTED `BinaryOp` spine, so its nesting depth equals its
/// term count. Expansion intermediates routinely reach hundreds of thousands of
/// terms, and a self-recursive walk overflowed even the 512 MB interpreter stack
/// (issue #426). `neg` counts the pending `Minus` wrappers a term inherits from
/// the `a - b` nodes above it, so the output matches the recursive form exactly
/// (`a - (b - c)` → `[a, -b, -(-c)]`).
pub fn collect_additive_terms(expr: &Expr) -> Vec<Expr> {
  let mut terms = Vec::new();
  let mut stack: Vec<(&Expr, usize)> = vec![(expr, 0)];
  while let Some((cur, neg)) = stack.pop() {
    match cur {
      Expr::BinaryOp {
        op: BinaryOperator::Plus,
        left,
        right,
      } => {
        stack.push((right, neg));
        stack.push((left, neg));
      }
      Expr::BinaryOp {
        op: BinaryOperator::Minus,
        left,
        right,
      } => {
        stack.push((right, neg + 1));
        stack.push((left, neg));
      }
      Expr::FunctionCall { name, args } if name == "Plus" => {
        for i in (0..args.len()).rev() {
          if let Some(a) = args.get(i) {
            stack.push((a, neg));
          }
        }
      }
      _ => {
        let mut term = cur.clone();
        for _ in 0..neg {
          term = neg1(term);
        }
        terms.push(term);
      }
    }
  }
  terms
}

/// From a single term, extract the coefficient of `var^power`.
/// E.g. for term = 3*x^2, var = "x", power = 2 → Some(3)
/// For term = a*x^2, var = "x", power = 2 → Some(a)
pub fn extract_coefficient_of_power(
  term: &Expr,
  var: &str,
  power: i128,
) -> Option<Expr> {
  // Get the power of var and the remaining coefficient
  let (term_power, coeff) = term_var_power_and_coeff(term, var);
  if term_power == power {
    Some(coeff)
  } else {
    None
  }
}

/// The power reported for a factor that is no integer power of the
/// variable (`x^(1/2)`, `x^y`, `1/(1 + x)`): far from any power asked for,
/// even after a product adds a few powers to it.
pub const NON_POWER: i128 = i128::MIN / 4;

/// The power of `x` in a product of two factors with powers `a` and `b`:
/// their sum, or `NON_POWER` when either is (a product of many non-power
/// factors would otherwise overflow).
fn product_power(a: i128, b: i128) -> i128 {
  if a <= NON_POWER / 2 || b <= NON_POWER / 2 {
    NON_POWER
  } else {
    a.saturating_add(b)
  }
}

/// How a factor `base^exponent` depends on `var`: an integer power of it, a
/// coefficient (an exponential `3^x`, `E^x` or `(1 + x)^x`, which Wolfram's
/// `Coefficient` treats like `Sin[x]`), or `NON_POWER`.
fn power_factor_power(
  term: &Expr,
  base: &Expr,
  exponent: &Expr,
  var: &str,
  mode: TermMode,
) -> (i128, Expr) {
  if matches!(base, Expr::Identifier(n) if n == var) {
    if let Expr::Integer(n) = exponent {
      return (*n, Expr::Integer(1));
    }
    // `CoefficientList` splits a positive integer part off a symbolic
    // exponent: `x^(2 + y)` is `x^y` times `x^2`.
    if mode == TermMode::CoefficientList && is_constant_wrt(exponent, var) {
      let summands = collect_additive_terms(exponent);
      let (ints, rest): (Vec<Expr>, Vec<Expr>) = summands
        .into_iter()
        .partition(|a| matches!(a, Expr::Integer(_)));
      if let ([Expr::Integer(n)], [_, ..]) = (ints.as_slice(), rest.as_slice())
        && *n > 0
      {
        let rest = rest.into_iter().reduce(plus2).unwrap_or(Expr::Integer(0));
        let factor = Expr::FunctionCall {
          name: "Power".to_string(),
          args: vec![base.clone(), rest].into(),
        };
        return (*n, factor);
      }
    }
    return (NON_POWER, term.clone());
  }
  if is_constant_wrt(base, var) || !is_constant_wrt(exponent, var) {
    return (0, term.clone());
  }
  // A non-integer power of a base built from `var` (`Sqrt[1 + x^2]`) is a
  // coefficient for Wolfram's `Coefficient` and `CoefficientList`:
  // `Coefficient[x Sqrt[1 + x], x]` is `Sqrt[1 + x]`. Negative integer
  // powers (`1/(1 + x)`) stay non-polynomial.
  if mode != TermMode::Polynomial
    && !matches!(exponent, Expr::Integer(_) | Expr::BigInteger(_))
  {
    return (0, term.clone());
  }
  (NON_POWER, term.clone())
}

/// How `term_power_and_coeff` reads factors that are no integer power of
/// the variable.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum TermMode {
  /// Strict: any non-integer power of a `var`-dependent base is
  /// `NON_POWER`, so polynomial algorithms (Solve, Collect, …) reject it.
  Polynomial,
  /// Wolfram's `Coefficient`: `Sqrt[1 + x]` is a coefficient like `Sin[x]`.
  Coefficient,
  /// Wolfram's `CoefficientList`: as `Coefficient`, and `x^(n + y)` is
  /// `x^y` times `x^n`.
  CoefficientList,
}

/// Decompose a multiplicative term into (power_of_var, coefficient).
/// E.g. 3*x^2 → (2, 3); a*x → (1, a); 5 → (0, 5); x → (1, 1)
pub fn term_var_power_and_coeff(term: &Expr, var: &str) -> (i128, Expr) {
  term_power_and_coeff(term, var, TermMode::Polynomial)
}

/// `term_var_power_and_coeff` with an explicit `TermMode`.
pub fn term_power_and_coeff(
  term: &Expr,
  var: &str,
  mode: TermMode,
) -> (i128, Expr) {
  match term {
    Expr::Integer(_)
    | Expr::BigInteger(_)
    | Expr::Real(_)
    | Expr::Constant(_)
    | Expr::String(_) => (0, term.clone()),
    Expr::Identifier(name) => {
      if name == var {
        (1, Expr::Integer(1))
      } else {
        (0, term.clone())
      }
    }
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      left,
      right,
    } => power_factor_power(term, left, right, var, mode),
    Expr::BinaryOp {
      op: BinaryOperator::Times,
      left,
      right,
    } => {
      let (lp, lc) = term_power_and_coeff(left, var, mode);
      let (rp, rc) = term_power_and_coeff(right, var, mode);
      let total_power = product_power(lp, rp);
      let coeff = multiply_exprs(&lc, &rc);
      (total_power, coeff)
    }
    Expr::UnaryOp {
      op: UnaryOperator::Minus,
      operand,
    } => {
      let (p, c) = term_power_and_coeff(operand, var, mode);
      (p, neg1(c))
    }
    // c / x^k → exponent -k with coefficient c (2/x → (-1, 2)); only a
    // pure var-power denominator with a constant numerator is safe —
    // any other quotient keeps the constant/sentinel fallback.
    Expr::BinaryOp {
      op: BinaryOperator::Divide,
      left,
      right,
    } => {
      let den_pow = match right.as_ref() {
        Expr::Identifier(n) if n == var => Some(1),
        Expr::BinaryOp {
          op: BinaryOperator::Power,
          left: b,
          right: e,
        } => match (b.as_ref(), e.as_ref()) {
          (Expr::Identifier(n), Expr::Integer(k)) if n == var => Some(*k),
          _ => None,
        },
        Expr::FunctionCall { name, args }
          if name == "Power" && args.len() == 2 =>
        {
          match (&args[0], &args[1]) {
            (Expr::Identifier(n), Expr::Integer(k)) if n == var => Some(*k),
            _ => None,
          }
        }
        _ => None,
      };
      if let Some(k) = den_pow
        && is_constant_wrt(left, var)
      {
        return (-k, (**left).clone());
      }
      if is_constant_wrt(term, var) {
        (0, term.clone())
      } else {
        (NON_POWER, term.clone())
      }
    }
    Expr::FunctionCall { name, args } => match name.as_str() {
      "Times" => {
        let mut total_power: i128 = 0;
        let mut coeffs: Vec<Expr> = Vec::new();
        for a in args {
          let (p, c) = term_power_and_coeff(a, var, mode);
          total_power = product_power(total_power, p);
          coeffs.push(c);
        }
        let coeff = coeffs
          .into_iter()
          .reduce(|a, b| multiply_exprs(&a, &b))
          .unwrap_or(Expr::Integer(1));
        (total_power, coeff)
      }
      "Power" if args.len() == 2 => {
        power_factor_power(term, &args[0], &args[1], var, mode)
      }
      _ => {
        // Non-algebraic functions (Sin, Cos, etc.) are treated as coefficients
        // even if they contain the variable. Only Times/Power have polynomial
        // structure. This matches Wolfram's Coefficient behavior where
        // Coefficient[x*Cos[x], x] = Cos[x].
        (0, term.clone())
      }
    },
    _ => {
      if is_constant_wrt(term, var) {
        (0, term.clone())
      } else {
        (NON_POWER, term.clone())
      }
    }
  }
}

/// BigInteger-aware fallback when an i128 product overflows (e.g. the binomial
/// coefficients of `Expand[(1 + x)^200]` exceed i128).
fn times_via_ast(a: &Expr, b: &Expr) -> Expr {
  crate::functions::math_ast::times_ast(&[a.clone(), b.clone()])
    .unwrap_or_else(|_| times2(a.clone(), b.clone()))
}

/// BigInteger-aware fallback when an i128 sum overflows.
fn plus_via_ast(a: &Expr, b: &Expr) -> Expr {
  crate::functions::math_ast::plus_ast(&[a.clone(), b.clone()])
    .unwrap_or_else(|_| plus2(a.clone(), b.clone()))
}

/// True for an integer scalar (machine or BigInteger).
fn is_int_scalar(e: &Expr) -> bool {
  matches!(e, Expr::Integer(_) | Expr::BigInteger(_))
}

/// Multiply two expressions, simplifying trivial cases.
pub fn multiply_exprs(a: &Expr, b: &Expr) -> Expr {
  match (a, b) {
    (Expr::Integer(1), _) => b.clone(),
    (_, Expr::Integer(1)) => a.clone(),
    (Expr::Integer(0), _) | (_, Expr::Integer(0)) => Expr::Integer(0),
    // Promote to BigInteger on overflow instead of panicking.
    (Expr::Integer(x), Expr::Integer(y)) => match x.checked_mul(*y) {
      Some(p) => Expr::Integer(p),
      None => times_via_ast(a, b),
    },
    // Any other pair of integers (involving BigInteger) multiplies exactly.
    _ if is_int_scalar(a) && is_int_scalar(b) => times_via_ast(a, b),
    _ => times2(a.clone(), b.clone()),
  }
}

/// Add two expressions, simplifying trivial cases.
pub fn add_exprs(a: &Expr, b: &Expr) -> Expr {
  match (a, b) {
    (Expr::Integer(0), _) => b.clone(),
    (_, Expr::Integer(0)) => a.clone(),
    // Promote to BigInteger on overflow instead of panicking.
    (Expr::Integer(x), Expr::Integer(y)) => match x.checked_add(*y) {
      Some(s) => Expr::Integer(s),
      None => plus_via_ast(a, b),
    },
    // Any other pair of integers (involving BigInteger) adds exactly.
    _ if is_int_scalar(a) && is_int_scalar(b) => plus_via_ast(a, b),
    _ => plus2(a.clone(), b.clone()),
  }
}

/// The monomial orders `MonomialList` accepts, comparing exponent vectors so
/// that the leading monomial of the order sorts first.
#[derive(Clone, Copy)]
enum MonomialOrder {
  Lexicographic,
  DegreeLexicographic,
  DegreeReverseLexicographic,
  NegativeLexicographic,
  NegativeDegreeLexicographic,
  NegativeDegreeReverseLexicographic,
}

impl MonomialOrder {
  fn parse(name: &str) -> Option<Self> {
    match name {
      "Lexicographic" => Some(Self::Lexicographic),
      "DegreeLexicographic" => Some(Self::DegreeLexicographic),
      "DegreeReverseLexicographic" => Some(Self::DegreeReverseLexicographic),
      "NegativeLexicographic" => Some(Self::NegativeLexicographic),
      "NegativeDegreeLexicographic" => Some(Self::NegativeDegreeLexicographic),
      "NegativeDegreeReverseLexicographic" => {
        Some(Self::NegativeDegreeReverseLexicographic)
      }
      _ => None,
    }
  }

  fn compare(self, a: &[i128], b: &[i128]) -> std::cmp::Ordering {
    // Larger exponent on the earlier variable leads.
    let lex = |a: &[i128], b: &[i128]| -> std::cmp::Ordering {
      for (ea, eb) in a.iter().zip(b.iter()) {
        match eb.cmp(ea) {
          std::cmp::Ordering::Equal => {}
          other => return other,
        }
      }
      std::cmp::Ordering::Equal
    };
    // Reverse lexicographic: read from the last variable backwards, the
    // SMALLER exponent leading.
    let revlex = |a: &[i128], b: &[i128]| -> std::cmp::Ordering {
      for (ea, eb) in a.iter().rev().zip(b.iter().rev()) {
        match ea.cmp(eb) {
          std::cmp::Ordering::Equal => {}
          other => return other,
        }
      }
      std::cmp::Ordering::Equal
    };
    let total = |v: &[i128]| -> i128 { v.iter().sum() };
    match self {
      Self::Lexicographic => lex(a, b),
      Self::NegativeLexicographic => lex(b, a),
      Self::DegreeLexicographic => {
        total(b).cmp(&total(a)).then_with(|| lex(a, b))
      }
      Self::DegreeReverseLexicographic => {
        total(b).cmp(&total(a)).then_with(|| revlex(a, b))
      }
      Self::NegativeDegreeLexicographic => {
        total(a).cmp(&total(b)).then_with(|| lex(a, b))
      }
      Self::NegativeDegreeReverseLexicographic => {
        total(a).cmp(&total(b)).then_with(|| revlex(a, b))
      }
    }
  }
}

// ─── MonomialList ────────────────────────────────────────────────────

/// Whether `spec` names a monomial order (`"Lexicographic"`, …).
pub fn is_monomial_order(spec: &Expr) -> bool {
  match spec {
    Expr::String(s) | Expr::Identifier(s) | Expr::Constant(s) => {
      MonomialOrder::parse(s).is_some()
    }
    _ => false,
  }
}

/// The first power in the sums and products of `e` whose base has one of
/// `vars` in it and whose exponent is no natural number.
pub(super) fn improper_power(
  e: &Expr,
  vars: &[String],
) -> Option<(Expr, Expr)> {
  let depends = |e: &Expr| vars.iter().any(|v| super::contains_var(e, v));
  if let Some((base, exponent)) = crate::functions::symbolic_sums::as_power(e) {
    return (depends(&base) && !matches!(exponent, Expr::Integer(0..)))
      .then_some((base, exponent));
  }
  match e {
    Expr::BinaryOp {
      op: BinaryOperator::Divide,
      left,
      right,
    } => improper_power(left, vars).or_else(|| {
      depends(right).then(|| ((**right).clone(), Expr::Integer(-1)))
    }),
    Expr::BinaryOp {
      op: BinaryOperator::Plus | BinaryOperator::Minus | BinaryOperator::Times,
      left,
      right,
    } => improper_power(left, vars).or_else(|| improper_power(right, vars)),
    Expr::UnaryOp { operand, .. } => improper_power(operand, vars),
    Expr::FunctionCall { name, args } if name == "Plus" || name == "Times" => {
      args.iter().find_map(|a| improper_power(a, vars))
    }
    _ => None,
  }
}

fn has_improper_power(e: &Expr, vars: &[String]) -> bool {
  improper_power(e, vars).is_some()
}

/// MonomialList[poly, {x, y, ...}, order] — the monomials of poly, listed in
/// the given monomial order (lexicographic by default).
pub fn monomial_list_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 2 && args.len() != 3 {
    return Err(InterpreterError::EvaluationError(
      "MonomialList expects 2 arguments".into(),
    ));
  }
  // A string second argument names a monomial order, not a variable.
  if let [polynomial, order @ Expr::String(_)] = args {
    let variables = crate::evaluator::evaluate_expr_to_expr(&call1(
      "Variables",
      polynomial.clone(),
    ))?;
    let listed =
      monomial_list_ast(&[polynomial.clone(), variables, order.clone()])?;
    return Ok(match listed {
      Expr::FunctionCall { ref name, .. } if name == "MonomialList" => {
        unevaluated("MonomialList", args)
      }
      other => other,
    });
  }

  let order = match args.get(2) {
    None => MonomialOrder::Lexicographic,
    Some(spec) => {
      let name = match spec {
        Expr::String(s) => Some(s.clone()),
        Expr::Identifier(s) | Expr::Constant(s) => Some(s.clone()),
        _ => None,
      };
      if let Some(o) = name.as_deref().and_then(MonomialOrder::parse) {
        o
      } else {
        crate::emit_message(&crate::syntax::format_message_with_expr(
          "MonomialList::mnmord1: ",
          spec,
          " is not a valid monomial order.",
        ));
        return Ok(unevaluated("MonomialList", args));
      }
    }
  };

  let given = match &args[1] {
    Expr::List(items) => items.as_slice(),
    single => std::slice::from_ref(single),
  };
  // Nothing is a polynomial in a power: all of it is one term.
  if let [power] = given
    && crate::functions::symbolic_sums::as_power(power)
      .is_some_and(|(_, e)| matches!(e, Expr::Integer(2..)))
  {
    let expanded = super::expand::expand_and_combine(&args[0]);
    let expanded =
      crate::quietly(|| crate::evaluator::evaluate_expr_to_expr(&expanded))?;
    return Ok(Expr::List(vec![expanded].into()));
  }
  if let Some(bad) = given.iter().find(|v| is_no_variable(v)) {
    return Ok(invalid_variable("MonomialList", bad, args));
  }

  // Extract variable names
  let vars: Vec<String> = match &args[1] {
    Expr::List(items) => items
      .iter()
      .filter_map(|item| {
        if let Expr::Identifier(name) = item {
          Some(name.clone())
        } else {
          None
        }
      })
      .collect(),
    Expr::Identifier(name) => vec![name.clone()],
    _ => {
      return Ok(unevaluated("MonomialList", args));
    }
  };

  // Expand the polynomial. Its parts were evaluated with the argument, so
  // evaluating them again must not repeat their messages.
  let expanded = super::expand::expand_and_combine(&args[0]);
  let expanded =
    crate::quietly(|| crate::evaluator::evaluate_expr_to_expr(&expanded))?;

  // What is no polynomial in the variables is one constant term.
  if has_improper_power(&expanded, &vars) {
    return Ok(Expr::List(vec![args[0].clone()].into()));
  }

  // Collect additive terms
  let terms = collect_additive_terms(&expanded);

  // For each term, compute the exponent vector
  let mut term_info: Vec<(Vec<i128>, Expr)> = Vec::new();
  for term in &terms {
    let evaled =
      crate::quietly(|| crate::evaluator::evaluate_expr_to_expr(term))?;
    let mut exponents = Vec::new();
    for var in &vars {
      exponents.push(term_power_of_var(&evaled, var));
    }
    term_info.push((exponents, evaled));
  }

  term_info.sort_by(|a, b| order.compare(&a.0, &b.0));

  // Terms with the same powers are one monomial, their coefficients added.
  let mut monomials = Vec::new();
  let mut rest = term_info.as_slice();
  while let Some((exponents, first)) = rest.first() {
    let same = rest.iter().take_while(|(e, _)| e == exponents).count();
    let (group, others) = rest.split_at(same);
    rest = others;
    if same == 1 {
      monomials.push(first.clone());
      continue;
    }
    let powers = |sign: i128| {
      vars
        .iter()
        .zip(exponents)
        .map(|(v, e)| pow2(id_expr(v), Expr::Integer(sign * e)))
        .collect::<Vec<_>>()
    };
    let coefficients = group.iter().map(|(_, term)| {
      let mut quotient = powers(-1);
      quotient.push(term.clone());
      times(quotient)
    });
    let coefficient = crate::quietly(|| {
      crate::evaluator::evaluate_expr_to_expr(&plus(coefficients.collect()))
    })?;
    let mut factors = powers(1);
    factors.push(coefficient);
    monomials.push(crate::evaluator::evaluate_expr_to_expr(&times(factors))?);
  }
  // A machine number among the coefficients makes them all machine numbers.
  let coefficients: Vec<(Expr, Expr)> = monomials
    .iter()
    .map(|m| {
      let (numbers, powers) =
        crate::functions::polynomial_ast::collect_multiplicative_factors(m)
          .into_iter()
          .partition(crate::functions::predicate_ast::is_numeric_q);
      (times(numbers), times(powers))
    })
    .collect();
  let is_monomial = |powers: &Expr| {
    let mut found = std::collections::HashSet::new();
    crate::functions::polynomial_ast::simplify::collect_variables(
      powers, &mut found,
    );
    found.iter().all(|v| vars.contains(v))
  };
  if monomials.iter().any(|m| {
    crate::functions::polynomial_ast::collect_multiplicative_factors(m)
      .iter()
      .any(|f| matches!(f, Expr::Real(_)))
  }) && coefficients.iter().all(|(_, powers)| is_monomial(powers))
  {
    monomials = coefficients
      .into_iter()
      .map(|(number, powers)| {
        crate::evaluator::evaluate_expr_to_expr(&times2(
          call1("N", number),
          powers,
        ))
      })
      .collect::<Result<_, _>>()?;
  }
  Ok(Expr::List(monomials.into()))
}

/// Get the power of a single variable in a term
fn term_power_of_var(term: &Expr, var: &str) -> i128 {
  match term {
    Expr::Identifier(name) if name == var => 1,
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      left,
      right,
    } => {
      if let Expr::Identifier(name) = left.as_ref()
        && name == var
        && let Expr::Integer(n) = right.as_ref()
      {
        return *n;
      }
      0
    }
    Expr::BinaryOp {
      op: BinaryOperator::Times,
      left,
      right,
    } => {
      let lp = term_power_of_var(left, var);
      let rp = term_power_of_var(right, var);
      lp + rp
    }
    Expr::FunctionCall { name, args } if name == "Times" => {
      args.iter().map(|a| term_power_of_var(a, var)).sum()
    }
    Expr::FunctionCall { name, args } if name == "Power" && args.len() == 2 => {
      if let Expr::Identifier(n) = &args[0]
        && n == var
        && let Expr::Integer(p) = &args[1]
      {
        return *p;
      }
      0
    }
    _ => 0,
  }
}

/// A number, string, list or sum is no variable of a polynomial.
fn is_no_variable(e: &Expr) -> bool {
  matches!(e, Expr::List(_) | Expr::String(_))
    || crate::functions::predicate_ast::is_numeric_q(e)
    || crate::evaluator::pattern_matching::get_expr_head(e) == "Plus"
}

// ─── CoefficientRules ────────────────────────────────────────────────

/// CoefficientRules[poly, var] or CoefficientRules[poly, {x, y, ...}]
/// Returns a list of rules mapping exponent vectors to coefficients,
/// sorted in descending lexicographic order of the exponent vectors.
/// `General::ivar` for `var`, leaving `name[args]` unevaluated.
fn invalid_variable(name: &str, var: &Expr, args: &[Expr]) -> Expr {
  crate::emit_message(&crate::syntax::format_message_with_expr(
    "General::ivar: ",
    var,
    " is not a valid variable.",
  ));
  unevaluated(name, args)
}

/// The first string standing where a polynomial has its variables: a term,
/// a factor or the base of a power.
fn polynomial_string_atom(e: &Expr) -> Option<&Expr> {
  match e {
    Expr::String(_) => Some(e),
    Expr::List(items) => items.iter().find_map(polynomial_string_atom),
    Expr::FunctionCall { name, args } if name == "Plus" || name == "Times" => {
      args.iter().find_map(polynomial_string_atom)
    }
    Expr::FunctionCall { name, args } if name == "Power" && args.len() == 2 => {
      polynomial_string_atom(&args[0])
    }
    Expr::BinaryOp { left, right, .. } => {
      polynomial_string_atom(left).or_else(|| polynomial_string_atom(right))
    }
    _ => None,
  }
}

pub fn coefficient_rules_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  // One-argument form: CoefficientRules[poly] auto-detects the variables via
  // Variables[poly] (whose ordering already matches Wolfram) and delegates to
  // the two-argument form.
  // Each of a list of polynomials; none has no rules.
  if matches!(&args[0], Expr::List(items) if items.is_empty()) && args.len() < 3
  {
    return Ok(args[0].clone());
  }
  // A string second argument names a monomial order, not a variable.
  if args.len() == 2 && matches!(&args[1], Expr::String(_)) {
    let vars = crate::evaluator::evaluate_expr_to_expr(&call1(
      "Variables",
      args[0].clone(),
    ))?;
    let order =
      coefficient_rules_ast(&[args[0].clone(), vars, args[1].clone()])?;
    return Ok(match order {
      Expr::FunctionCall { ref name, .. } if name == "CoefficientRules" => {
        unevaluated("CoefficientRules", args)
      }
      other => other,
    });
  }
  // A string where a variable would be found is no valid variable.
  if args.len() == 1 {
    if let Some(bad) = polynomial_string_atom(&args[0]) {
      return Ok(invalid_variable("CoefficientRules", bad, args));
    }
    let vars = crate::evaluator::evaluate_expr_to_expr(&call1(
      "Variables",
      args[0].clone(),
    ))?;
    let mut each = args.to_vec();
    each.push(vars);
    return coefficient_rules_ast(&each);
  }
  // No variables named means the variables of the polynomial.
  if matches!(&args[1], Expr::List(items) if items.is_empty()) {
    let vars = crate::evaluator::evaluate_expr_to_expr(&call1(
      "Variables",
      args[0].clone(),
    ))?;
    if matches!(&vars, Expr::List(items) if !items.is_empty()) {
      let mut each = args.to_vec();
      each[1] = vars;
      return coefficient_rules_ast(&each);
    }
  }
  // Numbers and strings are no variables.
  let named: Vec<&Expr> = match &args[1] {
    Expr::List(items) => items.iter().collect(),
    v => vec![v],
  };
  // A power as the only variable has nothing to do with the polynomial.
  if let [power] = &named[..]
    && crate::evaluator::pattern_matching::get_expr_head(power) == "Power"
    && !crate::functions::predicate_ast::is_numeric_q(power)
    && args.len() == 2
    && !matches!(&args[0], Expr::List(_))
  {
    let expanded = crate::evaluator::evaluate_function_call_ast(
      "Expand",
      std::slice::from_ref(&args[0]),
    )?;
    return Ok(Expr::List(
      vec![rule_expr(
        Expr::List(vec![Expr::Integer(0)].into()),
        expanded,
      )]
      .into(),
    ));
  }
  if let Some(bad) = named.iter().find(|v| is_no_variable(v)) {
    return Ok(invalid_variable("CoefficientRules", bad, args));
  }
  if args.len() != 2 && args.len() != 3 {
    return Err(InterpreterError::EvaluationError(
      "CoefficientRules expects 1 to 3 arguments".into(),
    ));
  }
  // The rules come in a monomial order, lexicographic unless named.
  let order = match args.get(2) {
    None => MonomialOrder::Lexicographic,
    Some(spec) => {
      let name = match spec {
        Expr::String(s) | Expr::Identifier(s) | Expr::Constant(s) => {
          Some(s.as_str())
        }
        _ => None,
      };
      if let Some(o) = name.and_then(MonomialOrder::parse) {
        o
      } else {
        crate::emit_message(&crate::syntax::format_message_with_expr(
          "CoefficientRules::mnmord1: ",
          spec,
          " is not a valid monomial order.",
        ));
        return Ok(unevaluated("CoefficientRules", args));
      }
    }
  };
  // A list of polynomials gives a list of rule lists.
  if let Expr::List(polys) = &args[0] {
    let mut out = Vec::with_capacity(polys.len());
    for p in polys {
      let mut each = args.to_vec();
      each[0] = p.clone();
      out.push(coefficient_rules_ast(&each)?);
    }
    return Ok(Expr::List(out.into()));
  }

  // Extract variable names
  let vars: Vec<String> = match &args[1] {
    Expr::List(items) => items
      .iter()
      .filter_map(|item| {
        if let Expr::Identifier(name) = item {
          Some(name.clone())
        } else {
          None
        }
      })
      .collect(),
    Expr::Identifier(name) => vec![name.clone()],
    _ => {
      return Ok(unevaluated("CoefficientRules", args));
    }
  };

  // Note: an empty `vars` list is valid — it arises for a constant polynomial
  // (e.g. CoefficientRules[5] -> {{} -> 5}), where every term has an empty
  // exponent vector and the term itself is the coefficient.

  // Expand the polynomial
  let expanded = super::expand::expand_and_combine(&args[0]);
  let expanded = crate::evaluator::evaluate_expr_to_expr(&expanded)?;

  // What is no polynomial in the variables is one constant term.
  if has_improper_power(&expanded, &vars) {
    let zeros = Expr::List(vec![Expr::Integer(0); vars.len()].into());
    return Ok(Expr::List(
      vec![crate::helpers::rule_expr(zeros, args[0].clone())].into(),
    ));
  }

  // Collect additive terms
  let terms = collect_additive_terms(&expanded);

  // For each term, compute the exponent vector and coefficient
  // We need to accumulate coefficients for identical exponent vectors
  let mut exponent_map: std::collections::BTreeMap<Vec<i128>, Vec<Expr>> =
    std::collections::BTreeMap::new();

  for term in &terms {
    let evaled = crate::evaluator::evaluate_expr_to_expr(term)?;

    // Extract the coefficient by peeling off all variable powers
    let mut exponents = Vec::new();
    let mut remaining = evaled.clone();

    for var in &vars {
      let power = term_power_of_var(&remaining, var);
      exponents.push(power);
      // Extract the coefficient with respect to this variable at this power
      let (_, coeff) = term_var_power_and_coeff(&remaining, var);
      remaining = crate::evaluator::evaluate_expr_to_expr(&coeff)?;
    }

    exponent_map.entry(exponents).or_default().push(remaining);
  }

  // A machine number among the coefficients makes them all machine numbers.
  let machine = |e: &Expr| matches!(e, Expr::Real(_));
  if exponent_map.values().flatten().any(machine)
    && exponent_map
      .values()
      .flatten()
      .all(crate::functions::predicate_ast::is_numeric_q)
  {
    for coefficient in exponent_map.values_mut().flatten() {
      *coefficient = crate::evaluator::evaluate_function_call_ast(
        "N",
        std::slice::from_ref(coefficient),
      )?;
    }
  }

  // Build the result: sort by descending lexicographic order
  let mut entries: Vec<(Vec<i128>, Expr)> = Vec::new();
  for (exps, coeffs) in exponent_map {
    // Sum all coefficients for this exponent vector
    let coeff = if coeffs.len() == 1 {
      coeffs.into_iter().next().unwrap()
    } else {
      let sum_expr =
        coeffs.into_iter().reduce(|a, b| add_exprs(&a, &b)).unwrap();
      crate::evaluator::evaluate_expr_to_expr(&sum_expr)?
    };

    // Skip zero coefficients
    if matches!(coeff, Expr::Integer(0)) {
      continue;
    }

    entries.push((exps, coeff));
  }

  entries.sort_by(|a, b| order.compare(&a.0, &b.0));

  // Build the list of rules
  let rules: Vec<Expr> = entries
    .into_iter()
    .map(|(exps, coeff)| {
      let exp_list = Expr::List(exps.into_iter().map(Expr::Integer).collect());
      rule_expr(exp_list, coeff)
    })
    .collect();

  // Return empty list for zero polynomial
  Ok(Expr::List(rules.into()))
}

/// FromCoefficientRules[rules, {x1, x2, …}] — the inverse of CoefficientRules.
/// Each rule maps an exponent vector `{e1, e2, …}` to a coefficient; the result
/// is the sum of `coeff * x1^e1 * x2^e2 * …` over all rules. An empty rule list
/// yields 0.
pub fn from_coefficient_rules_ast(
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  if args.len() != 2 {
    return Ok(unevaluated("FromCoefficientRules", args));
  }

  // The variables may be a single symbol or a list of symbols.
  let vars: Vec<Expr> = match &args[1] {
    Expr::List(items) => items.iter().cloned().collect(),
    v => vec![v.clone()],
  };

  // The rules argument must be a list of `expvec -> coeff` rules.
  let Expr::List(rules) = &args[0] else {
    return Ok(unevaluated("FromCoefficientRules", args));
  };

  let mut terms: Vec<Expr> = Vec::new();
  for rule in rules {
    let (exps, coeff) = match rule {
      Expr::Rule {
        pattern,
        replacement,
      } => (pattern.as_ref(), replacement.as_ref().clone()),
      _ => return Ok(unevaluated("FromCoefficientRules", args)),
    };
    let Expr::List(exp_items) = exps else {
      return Ok(unevaluated("FromCoefficientRules", args));
    };
    if !exp_items.iter().all(|e| matches!(e, Expr::Integer(_))) {
      crate::emit_message(&crate::syntax::format_message_with_expr(
        "FromCoefficientRules::cstruct: The coefficient list ",
        &args[0],
        " does not have the correct structure.",
      ));
      return Ok(unevaluated("FromCoefficientRules", args));
    }
    // The exponent vector length must match the variable count.
    if exp_items.len() != vars.len() {
      crate::emit_message(&crate::syntax::format_message_slots(
        "FromCoefficientRules::plen: Lists {} and {} must have the same length.",
        &[exps, &Expr::List(vars.clone().into())],
      ));
      return Ok(unevaluated("FromCoefficientRules", args));
    }

    // Build coeff * Product(var_i ^ e_i). Exponent 0 contributes nothing;
    // exponent 1 contributes the bare variable.
    let mut factors: Vec<Expr> = vec![coeff];
    for (var, exp) in vars.iter().zip(exp_items.iter()) {
      let e = match exp {
        Expr::Integer(n) => *n,
        _ => return Ok(unevaluated("FromCoefficientRules", args)),
      };
      if e == 0 {
        continue;
      }
      let factor = if e == 1 {
        var.clone()
      } else {
        pow2(var.clone(), Expr::Integer(e))
      };
      factors.push(factor);
    }
    let term = factors.into_iter().reduce(times2).unwrap();
    terms.push(term);
  }

  if terms.is_empty() {
    return Ok(Expr::Integer(0));
  }

  let sum = terms.into_iter().reduce(plus2).unwrap();
  crate::evaluator::evaluate_expr_to_expr(&sum)
}

// ─── CoefficientArrays ─────────────────────────────────────────────────

/// Rewrite an equation `lhs == rhs` as the polynomial `lhs - rhs`; any other
/// expression is returned unchanged. CoefficientArrays extracts coefficients
/// from the difference so that equations and plain polynomials behave alike.
fn equation_to_poly(e: &Expr) -> Expr {
  // Evaluated, so the expansion below sees a canonical sum: an unevaluated
  // `Subtract[(a + b)/2 + c, 0]` keeps the `(a + b)/2` product opaque.
  let subtract = |lhs: &Expr, rhs: &Expr| {
    let difference = call("Subtract", vec![lhs.clone(), rhs.clone()]);
    crate::evaluator::evaluate_expr_to_expr(&difference).unwrap_or(difference)
  };
  match e {
    Expr::Comparison {
      operands,
      operators,
    } if operators.len() == 1
      && operators[0] == ComparisonOp::Equal
      && operands.len() == 2 =>
    {
      subtract(&operands[0], &operands[1])
    }
    Expr::FunctionCall { name, args } if name == "Equal" && args.len() == 2 => {
      subtract(&args[0], &args[1])
    }
    _ => e.clone(),
  }
}

/// Whether `v` can serve as a CoefficientArrays variable. Symbols and
/// non-arithmetic applications (`f[x]`, `Sin[x]`, `a[[1]]`) and patterns
/// (`_`, taken literally) qualify;
/// numbers, strings, numeric constants and quantities (`Pi`, `Sin[2]`, `I`,
/// `Infinity`), lists and arithmetic forms (`x^2`, `1 + x`, `Sqrt[y]`) do not.
fn is_coefficient_arrays_variable(v: &Expr) -> bool {
  if crate::functions::predicate_ast::is_numeric_q(v) {
    return false;
  }
  match v {
    Expr::Identifier(name) => !matches!(
      name.as_str(),
      "Infinity" | "ComplexInfinity" | "Indeterminate"
    ),
    Expr::FunctionCall { name, .. } => !matches!(
      name.as_str(),
      "Plus"
        | "Times"
        | "Power"
        | "Sqrt"
        | "Rational"
        | "Complex"
        | "DirectedInfinity"
        | "List"
    ),
    Expr::String(_)
    | Expr::List(_)
    | Expr::BinaryOp { .. }
    | Expr::UnaryOp { .. } => false,
    _ => true,
  }
}

/// CoefficientArrays[poly], CoefficientArrays[poly, var] or
/// CoefficientArrays[poly, {form1, form2, …}]
/// Returns `{c_0, c_1, …, c_d}` where `c_k` is a sparse rank-k tensor of
/// shape `[n, …, n]` (with `n` = number of variables) holding the
/// coefficients of all degree-k monomials at their sorted-index slot,
/// matching wolframscript's `SparseArray[Automatic, dims, 0, …]` shape.
/// A form may be any non-arithmetic expression such as `f[x]`; it is taken
/// literally (patterns like `f[_]` match nothing, as in wolframscript).
pub fn coefficient_arrays_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  // One-argument form and an empty variable list both use Variables[poly].
  let needs_variables = match args {
    [_] => true,
    [_, Expr::List(items)] => items.is_empty(),
    _ => false,
  };
  if needs_variables {
    let vars = crate::evaluator::evaluate_expr_to_expr(&call1(
      "Variables",
      args[0].clone(),
    ))?;
    // No variables at all (`CoefficientArrays[-2]`): the polynomial is its
    // own constant term. (Passing `{}` on would land back here.)
    if matches!(&vars, Expr::List(v) if v.is_empty()) {
      return Ok(Expr::List(vec![args[0].clone()].into()));
    }
    return coefficient_arrays_ast(&[args[0].clone(), vars]);
  }
  if args.len() != 2 {
    return Err(InterpreterError::EvaluationError(
      "CoefficientArrays expects 1 or 2 arguments".into(),
    ));
  }
  let forms: Vec<Expr> = match &args[1] {
    Expr::List(items) => items.to_vec(),
    other => vec![other.clone()],
  };
  if let Some(bad) = forms.iter().find(|v| !is_coefficient_arrays_variable(v)) {
    crate::emit_message(&format!(
      "CoefficientArrays::ivar: {} is not a valid variable.",
      crate::syntax::expr_to_message_form(bad)
    ));
    return Ok(unevaluated("CoefficientArrays", args));
  }
  for (i, v) in forms.iter().enumerate() {
    if forms[..i].iter().any(|w| expr_equal(w, v)) {
      crate::emit_message(&format!(
        "CoefficientArrays::dupv: Duplicate variable {} found in {}.",
        crate::syntax::expr_to_message_form(v),
        crate::syntax::expr_to_message_form(&unevaluated(
          "CoefficientArrays",
          args
        ))
      ));
      return Ok(unevaluated("CoefficientArrays", args));
    }
  }

  // Generalized variables: replace every non-symbol form (`f[x]`) by a fresh
  // symbol so the monomial decomposition below only deals with symbols.
  // Larger forms go first so `f[g[x]]` is not broken up by `g[x]`.
  let context =
    format!("{}{}", expr_to_string(&args[0]), expr_to_string(&args[1]));
  let mut vars: Vec<String> = Vec::with_capacity(forms.len());
  let mut subs: Vec<(Expr, Expr)> = Vec::new();
  for (i, form) in forms.iter().enumerate() {
    if let Expr::Identifier(name) = form {
      vars.push(name.clone());
    } else {
      let mut k = i;
      let mut name = format!("CoefficientArraysVar{k}");
      while context.contains(&name) {
        k += forms.len();
        name = format!("CoefficientArraysVar{k}");
      }
      subs.push((form.clone(), id_expr(&name)));
      vars.push(name);
    }
  }
  subs.sort_by_key(|(form, _)| std::cmp::Reverse(expr_to_string(form).len()));
  // Calls (`u[i, j]`) are looked up in one walk, outermost first, instead
  // of one walk of every polynomial per form.
  let all_calls = subs
    .iter()
    .all(|(form, _)| matches!(form, Expr::FunctionCall { .. }));
  let table: std::collections::HashMap<String, Expr> = subs
    .iter()
    .map(|(form, sym)| (expr_to_string(form), sym.clone()))
    .collect();
  let heads: std::collections::HashSet<&str> = subs
    .iter()
    .filter_map(|(form, _)| match form {
      Expr::FunctionCall { name, .. } => Some(name.as_str()),
      _ => None,
    })
    .collect();
  fn substitute_forms(
    e: &Expr,
    table: &std::collections::HashMap<String, Expr>,
    heads: &std::collections::HashSet<&str>,
  ) -> Expr {
    if let Expr::FunctionCall { name, .. } = e
      && heads.contains(name.as_str())
      && let Some(sym) = table.get(&expr_to_string(e))
    {
      return sym.clone();
    }
    crate::syntax::map_children(e, &|c| substitute_forms(c, table, heads))
  }
  let abstract_forms = |e: &Expr| {
    if all_calls {
      return substitute_forms(e, &table, &heads);
    }
    subs.iter().fold(e.clone(), |acc, (form, sym)| {
      super::solve::substitute_expr(&acc, form, sym)
    })
  };

  // An equation `lhs == rhs` contributes the coefficients of `lhs - rhs`, so
  // `CoefficientArrays[{x + y == 1, …}, vars]` matches the polynomial form.
  // Multi-polynomial form: `CoefficientArrays[{p1, p2, …}, vars]` returns
  // SparseArrays of shape `[m, n, …, n]` where `m` is the polynomial
  // count and the leading multi-index component is the polynomial index.
  if let Expr::List(items) = &args[0] {
    if items.is_empty() {
      return Ok(Expr::List(vec![Expr::List(vec![].into())].into()));
    }
    let mut per_poly = Vec::with_capacity(items.len());
    for item in items {
      let poly = abstract_forms(&equation_to_poly(item));
      match coefficient_array_entries(&poly, &vars)? {
        Some(entries) => per_poly.push(entries),
        None => return Ok(not_a_polynomial(item, args)),
      }
    }
    return Ok(coefficient_arrays_multi(per_poly, vars.len()));
  }
  let poly = abstract_forms(&equation_to_poly(&args[0]));
  let Some(entries) = coefficient_array_entries(&poly, &vars)? else {
    return Ok(not_a_polynomial(&args[0], args));
  };
  let n = vars.len();
  let max_degree = entries.iter().map(|(d, _, _)| *d).max().unwrap_or(0);
  let mut output: Vec<Expr> = Vec::with_capacity(max_degree + 1);
  // c_0: the constant term (degree 0 → empty index list).
  let c0 = entries
    .iter()
    .find(|(d, _, _)| *d == 0)
    .map_or(Expr::Integer(0), |(_, _, c)| c.clone());
  output.push(c0);
  for k in 1..=max_degree {
    let non_zero: Vec<(Vec<usize>, Expr)> = entries
      .iter()
      .filter(|(d, _, c)| *d == k && !matches!(c, Expr::Integer(0)))
      .map(|(_, idx, c)| (idx.clone(), c.clone()))
      .collect();
    output.push(build_sparse_array_for_coefficients(n, k, &non_zero));
  }
  Ok(Expr::List(output.into()))
}

/// Emit `CoefficientArrays::poly` for `poly` and return the call unevaluated.
fn not_a_polynomial(poly: &Expr, args: &[Expr]) -> Expr {
  crate::emit_message(&format!(
    "CoefficientArrays::poly: {} is not a polynomial.",
    crate::syntax::expr_to_message_form(poly)
  ));
  unevaluated("CoefficientArrays", args)
}

/// Decompose `poly` into its monomials in the symbols `vars`. Each entry is
/// `(degree, sorted 1-based variable indices, coefficient)`, with the
/// coefficients of equal monomials summed and evaluated. Returns `None` when
/// `poly` is not a polynomial in `vars`: a monomial has a negative or
/// non-integer power of a variable, or a coefficient still depends on one
/// (`Sqrt[x]`, `f[x]` for the variable `x`).
fn coefficient_array_entries(
  poly: &Expr,
  vars: &[String],
) -> Result<Option<Vec<(usize, Vec<usize>, Expr)>>, InterpreterError> {
  use std::collections::HashMap;
  let expanded = super::expand::expand_and_combine(poly);
  let expanded = crate::evaluator::evaluate_expr_to_expr(&expanded)?;
  // Each monomial is read factor by factor against a table of the
  // variables, instead of asking every term about every variable (a linear
  // system in a thousand unknowns asked a million questions per equation).
  let index: HashMap<&str, usize> = vars
    .iter()
    .enumerate()
    .map(|(i, v)| (v.as_str(), i))
    .collect();
  fn mentions_var(e: &Expr, index: &HashMap<&str, usize>) -> bool {
    match e {
      Expr::Identifier(name) => index.contains_key(name.as_str()),
      Expr::FunctionCall { name, args } => {
        index.contains_key(name.as_str())
          || args.iter().any(|a| mentions_var(a, index))
      }
      Expr::List(items) => items.iter().any(|a| mentions_var(a, index)),
      Expr::BinaryOp { left, right, .. } => {
        mentions_var(left, index) || mentions_var(right, index)
      }
      Expr::UnaryOp { operand, .. } => mentions_var(operand, index),
      Expr::Rule {
        pattern,
        replacement,
      }
      | Expr::RuleDelayed {
        pattern,
        replacement,
      } => mentions_var(pattern, index) || mentions_var(replacement, index),
      Expr::Comparison { operands, .. } => {
        operands.iter().any(|a| mentions_var(a, index))
      }
      Expr::Integer(_)
      | Expr::BigInteger(_)
      | Expr::Real(_)
      | Expr::BigFloat(..)
      | Expr::String(_)
      | Expr::Constant(_) => false,
      // Anything else is checked the general way.
      other => index.keys().any(|v| !is_constant_wrt(other, v)),
    }
  }
  fn factors_of(e: &Expr, out: &mut Vec<Expr>) {
    match e {
      Expr::FunctionCall { name, args } if name == "Times" => {
        for a in args {
          factors_of(a, out);
        }
      }
      Expr::BinaryOp {
        op: BinaryOperator::Times,
        left,
        right,
      } => {
        factors_of(left, out);
        factors_of(right, out);
      }
      other => out.push(other.clone()),
    }
  }
  // The variable a factor is a positive integer power of.
  let var_power = |f: &Expr| -> Option<(usize, i128)> {
    match f {
      Expr::Identifier(name) => index.get(name.as_str()).map(|&i| (i, 1)),
      Expr::FunctionCall { name, args }
        if name == "Power" && args.len() == 2 =>
      {
        match (&args[0], &args[1]) {
          (Expr::Identifier(b), Expr::Integer(k)) if *k > 0 => {
            index.get(b.as_str()).map(|&i| (i, *k))
          }
          _ => None,
        }
      }
      Expr::BinaryOp {
        op: BinaryOperator::Power,
        left,
        right,
      } => match (left.as_ref(), right.as_ref()) {
        (Expr::Identifier(b), Expr::Integer(k)) if *k > 0 => {
          index.get(b.as_str()).map(|&i| (i, *k))
        }
        _ => None,
      },
      _ => None,
    }
  };
  let mut entries: Vec<(usize, Vec<usize>, Expr)> = Vec::new();
  let mut position: HashMap<Vec<usize>, usize> = HashMap::new();
  for term in &collect_additive_terms(&expanded) {
    let term = crate::evaluator::evaluate_expr_to_expr(term)?;
    let mut factors = Vec::new();
    factors_of(&term, &mut factors);
    let mut indices = Vec::new();
    let mut rest = Vec::new();
    for f in factors {
      match var_power(&f) {
        Some((i, k)) => indices.extend(std::iter::repeat_n(i + 1, k as usize)),
        None => rest.push(f),
      }
    }
    indices.sort_unstable();
    let coeff = match rest.len() {
      0 => Expr::Integer(1),
      1 => rest.pop().unwrap(),
      _ => crate::evaluator::evaluate_expr_to_expr(&Expr::FunctionCall {
        name: "Times".into(),
        args: rest.into(),
      })?,
    };
    if mentions_var(&coeff, &index) {
      return Ok(None);
    }
    if let Some(&at) = position.get(&indices) {
      entries[at].2 = add_exprs(&entries[at].2, &coeff);
    } else {
      position.insert(indices.clone(), entries.len());
      entries.push((indices.len(), indices, coeff));
    }
  }
  for entry in &mut entries {
    entry.2 = crate::evaluator::evaluate_expr_to_expr(&entry.2)?;
  }
  Ok(Some(entries))
}

/// Build a `SparseArray[Automatic, [n; k], 0, …]` expression from a list
/// of (sorted-index, coefficient) entries.
fn build_sparse_array_for_coefficients(
  n: usize,
  k: usize,
  entries: &[(Vec<usize>, Expr)],
) -> Expr {
  let dims_list = Expr::List(vec![Expr::Integer(n as i128); k].into());
  // Empty payload — shape varies between 1D (rowPtr length 2) and ≥2D
  // (rowPtr length n+1) to match wolframscript's CSR-like layout.
  if entries.is_empty() {
    let row_ptr = if k == 1 {
      Expr::List(vec![Expr::Integer(0), Expr::Integer(0)].into())
    } else {
      Expr::List(vec![Expr::Integer(0); n + 1].into())
    };
    let inner = Expr::List(
      vec![
        Expr::Integer(1),
        Expr::List(vec![row_ptr, Expr::List(vec![].into())].into()),
        Expr::List(vec![].into()),
      ]
      .into(),
    );
    return call(
      "SparseArray",
      vec![id_expr("Automatic"), dims_list, Expr::Integer(0), inner],
    );
  }
  // Sort entries by index for deterministic CSR layout.
  let mut sorted_entries: Vec<(Vec<usize>, Expr)> = entries.to_vec();
  sorted_entries.sort_by(|a, b| a.0.cmp(&b.0));
  if k == 1 {
    // 1D: rowPtr is `{0, count}`. Each colIndex is a 1-tuple `{idx}`.
    let row_ptr = Expr::List(
      vec![
        Expr::Integer(0),
        Expr::Integer(sorted_entries.len() as i128),
      ]
      .into(),
    );
    let col_indices = Expr::List(
      sorted_entries
        .iter()
        .map(|(idx, _)| Expr::List(vec![Expr::Integer(idx[0] as i128)].into()))
        .collect(),
    );
    let values =
      Expr::List(sorted_entries.iter().map(|(_, c)| c.clone()).collect());
    let inner = Expr::List(
      vec![
        Expr::Integer(1),
        Expr::List(vec![row_ptr, col_indices].into()),
        values,
      ]
      .into(),
    );
    return call(
      "SparseArray",
      vec![id_expr("Automatic"), dims_list, Expr::Integer(0), inner],
    );
  }
  // k ≥ 2: rowPtr length n+1, colIndices are (k-1)-tuples.
  let mut row_counts = vec![0i128; n];
  let mut col_indices_list: Vec<Expr> =
    Vec::with_capacity(sorted_entries.len());
  let mut values_list: Vec<Expr> = Vec::with_capacity(sorted_entries.len());
  for (idx, c) in &sorted_entries {
    let row = idx[0] - 1;
    row_counts[row] += 1;
    let col_idx: Vec<Expr> =
      idx[1..].iter().map(|&i| Expr::Integer(i as i128)).collect();
    col_indices_list.push(Expr::List(col_idx.into()));
    values_list.push(c.clone());
  }
  let mut row_ptr = vec![Expr::Integer(0)];
  let mut acc = 0i128;
  for c in row_counts {
    acc += c;
    row_ptr.push(Expr::Integer(acc));
  }
  let inner = Expr::List(
    vec![
      Expr::Integer(1),
      Expr::List(
        vec![
          Expr::List(row_ptr.into()),
          Expr::List(col_indices_list.into()),
        ]
        .into(),
      ),
      Expr::List(values_list.into()),
    ]
    .into(),
  );
  call(
    "SparseArray",
    vec![id_expr("Automatic"), dims_list, Expr::Integer(0), inner],
  )
}

/// Multi-polynomial CoefficientArrays. Returns a list of SparseArrays
/// where `c_d` has shape `[m, n, …, n]` (with `d` copies of `n`, plus
/// the leading polynomial dimension of size `m`). The `c_0` SparseArray
/// has shape `[m]`; in a nonlinear system (degree ≥ 2) it wraps each
/// non-zero constant as an unevaluated `Plus[0, value]` (wolframscript's
/// quirk) so its surface form is `0 + value` instead of just `value`.
fn coefficient_arrays_multi(
  mut per_poly: Vec<Vec<(usize, Vec<usize>, Expr)>>,
  n: usize,
) -> Expr {
  let m = per_poly.len();
  for entries in &mut per_poly {
    entries.retain(|(_, _, c)| !matches!(c, Expr::Integer(0)));
  }
  let max_degree = per_poly
    .iter()
    .flatten()
    .map(|(d, _, _)| *d)
    .max()
    .unwrap_or(0);
  // A linear system with any inexact coefficient is numericized as a
  // whole: every coefficient becomes a machine number, zero constants
  // (`== 0.`) drop out, and c_0's background is `0.`.
  let inexact = max_degree <= 1
    && per_poly
      .iter()
      .flatten()
      .any(|(_, _, c)| crate::syntax::contains_inexact(c));
  if inexact {
    for entries in &mut per_poly {
      for entry in entries.iter_mut() {
        entry.2 =
          crate::evaluator::evaluate_expr_to_expr(&call1("N", entry.2.clone()))
            .unwrap_or_else(|_| entry.2.clone());
      }
      entries.retain(|(_, _, c)| !matches!(c, Expr::Real(r) if *r == 0.0));
    }
  }
  let output: Vec<Expr> = (0..=max_degree)
    .map(|d| {
      let mut sa =
        build_sparse_array_multi(d, m, n, &per_poly, max_degree >= 2);
      if d == 0
        && inexact
        && let Expr::FunctionCall { args, .. } = &mut sa
      {
        args[2] = Expr::Real(0.0);
      }
      sa
    })
    .collect();
  Expr::List(output.into())
}

/// Build the degree-`d` SparseArray for the multi-polynomial form. The
/// shape is `[m]` for `d == 0` (just one entry per polynomial) and
/// `[m, n, …, n]` (with `d` extra copies of `n`) for `d >= 1`. The
/// per-row CSR layout walks the polynomials in order.
fn build_sparse_array_multi(
  d: usize,
  m: usize,
  n: usize,
  per_poly: &[Vec<(usize, Vec<usize>, Expr)>],
  nonlinear: bool,
) -> Expr {
  // dims: [m] for d=0, [m, n, n, …] (d copies of n) for d >= 1.
  let mut dims_vec = vec![Expr::Integer(m as i128)];
  for _ in 0..d {
    dims_vec.push(Expr::Integer(n as i128));
  }
  let dims_list = Expr::List(dims_vec.into());
  let make_outer = |inner: Expr| {
    call(
      "SparseArray",
      vec![
        id_expr("Automatic"),
        dims_list.clone(),
        Expr::Integer(0),
        inner,
      ],
    )
  };
  // Collect this degree's entries from each poly, in poly order.
  let mut row_counts = vec![0i128; m];
  let mut col_indices_list: Vec<Expr> = Vec::new();
  let mut values_list: Vec<Expr> = Vec::new();
  for (i, entries) in per_poly.iter().enumerate() {
    for (deg, idx, coef) in entries {
      if *deg != d {
        continue;
      }
      row_counts[i] += 1;
      // For d=0, colIndices are 1-tuples `{poly_index}` matching the
      // single-dim CSR. For d>=1, colIndices are `(d)`-tuples carrying
      // just the variable indices.
      let col: Vec<Expr> = if d == 0 {
        vec![Expr::Integer((i + 1) as i128)]
      } else {
        idx.iter().map(|&j| Expr::Integer(j as i128)).collect()
      };
      col_indices_list.push(Expr::List(col.into()));
      // In a nonlinear system c_0's stored value is `Plus[0, coef]` —
      // wolframscript's quirk surfaces this accumulator as `0 + value` in
      // the printed form. Linear systems store the plain constant.
      let value = if d == 0 && nonlinear {
        plus(vec![Expr::Integer(0), coef.clone()])
      } else {
        coef.clone()
      };
      values_list.push(value);
    }
  }
  // rowPtr length: `2` for d == 0 (single-row CSR), `m + 1` otherwise.
  let row_ptr = if d == 0 {
    let total: i128 = row_counts.iter().sum();
    Expr::List(vec![Expr::Integer(0), Expr::Integer(total)].into())
  } else {
    let mut v = vec![Expr::Integer(0)];
    let mut acc = 0i128;
    for c in &row_counts {
      acc += c;
      v.push(Expr::Integer(acc));
    }
    Expr::List(v.into())
  };
  let inner = Expr::List(
    vec![
      Expr::Integer(1),
      Expr::List(vec![row_ptr, Expr::List(col_indices_list.into())].into()),
      Expr::List(values_list.into()),
    ]
    .into(),
  );
  make_outer(inner)
}
