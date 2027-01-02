use super::*;
use crate::functions::calculus_ast::simplify;
use crate::functions::math_ast::{
  bigint_to_expr, make_rational, plus_ast, try_eval_to_f64,
};

// ─── Refine ─────────────────────────────────────────────────────────

/// Refine[expr, assumption] - Simplify an expression under assumptions.
/// Refine[expr] - Simplify using default assumptions.
/// E.g. Refine[Sqrt[x^2], x > 0] → x
pub fn refine_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.is_empty() {
    return Err(InterpreterError::EvaluationError(
      "Refine expects 1 or 2 arguments".into(),
    ));
  }
  // Refine[expr, assum, Assumptions -> more]: both hold.
  if args.len() > 2 {
    let (combined, _) = combine_assumption_args(&args[1..]);
    let combined = match combined {
      Expr::Rule {
        ref replacement, ..
      } => replacement.as_ref().clone(),
      other => other,
    };
    let combined = crate::evaluator::evaluate_expr_to_expr(&combined)?;
    return refine_ast(&[args[0].clone(), combined]);
  }

  // Single argument: use $Assumptions if available
  if args.len() == 1 {
    let assumptions_str = crate::ENV
      .with(|e| {
        e.borrow().get("$Assumptions").map(|sv| match sv {
          crate::StoredValue::Raw(s) => s.clone(),
          crate::StoredValue::ExprVal(e) => expr_to_string(e),
          crate::StoredValue::Association(_) => "True".to_string(),
        })
      })
      .unwrap_or_else(|| "True".to_string());
    if assumptions_str != "True" {
      // Parse the assumption string back to an Expr
      if let Ok(parsed) = crate::syntax::string_to_expr(&assumptions_str)
        && let Ok(assumption_expr) =
          crate::evaluator::evaluate_expr_to_expr(&parsed)
      {
        let info = extract_assumption_info(&assumption_expr);
        let result = refine_expr(
          &refine_plane_angles(&args[0], &info),
          &info,
          &assumption_expr,
        );
        return Ok(evaluate_refined(normalize_refined_arith(
          &fold_refine_zeros(&result),
        )));
      }
    }
    return Ok(
      log_of_small_powers(&args[0]).unwrap_or_else(|| args[0].clone()),
    );
  }

  let expr = &args[0];
  // Refine[expr, Assumptions -> cond] — unwrap the option to its condition
  // (the same way Simplify does), so it behaves like Refine[expr, cond].
  let assumption: &Expr = match &args[1] {
    Expr::Rule {
      pattern,
      replacement,
    } if matches!(pattern.as_ref(), Expr::Identifier(n) if n == "Assumptions") => {
      replacement.as_ref()
    }
    other => other,
  };

  // Extract assumption info
  let info = extract_assumption_info(assumption);

  // Recursively simplify the expression under the assumption
  let split = split_signed_powers(&refine_plane_angles(expr, &info), &info);
  let result = refine_expr(&split, &info, assumption);
  // (A root leaves the magnitude of its base.)
  let result = if crate::functions::dsolve_tools::mentions_head(&result, "Abs")
  {
    crate::functions::string_ast::map_expr_tree(&result, &|e| match e {
      Expr::FunctionCall { name, args } if name == "Abs" && args.len() == 1 => {
        by_implied_sign(name, &args[0], assumption)
      }
      _ => None,
    })
  } else {
    result
  };

  Ok(evaluate_refined(normalize_refined_arith(
    &fold_refine_zeros(&result),
  )))
}

/// `ArcTan[x, y]` as the ArcTan of the quotient where the sign of `x` is
/// known, with Pi added or taken away to the left of the axis.
fn refine_plane_angles(expr: &Expr, info: &AssumptionInfo) -> Expr {
  let expr =
    &crate::syntax::map_children(expr, &|c| refine_plane_angles(c, info));
  let Expr::FunctionCall { name, args } = expr else {
    return expr.clone();
  };
  let [x, y] = &args[..] else {
    return expr.clone();
  };
  if name != "ArcTan" {
    return expr.clone();
  }
  let angle = || call1("ArcTan", div2(y.clone(), x.clone()));
  let whole = if is_positive_under_assumptions(x, info) {
    angle()
  } else if get_sign_under_assumptions(x, info) != Some(-1) {
    return expr.clone();
  } else if is_positive_under_assumptions(y, info) {
    plus2(const_expr("Pi"), angle())
  } else if get_sign_under_assumptions(y, info) == Some(-1) {
    minus2(angle(), const_expr("Pi"))
  } else {
    return expr.clone();
  };
  crate::evaluator::evaluate_expr_to_expr(&whole).unwrap_or(whole)
}

/// Factors of known sign taken out of a power, as `Refine` does:
/// `Sqrt[a x]` is `Sqrt[a] Sqrt[x]` for a nonnegative `x` and
/// `Sqrt[-a] Sqrt[-x]` for a negative one, `Sqrt[1/x]` is `1/Sqrt[x]`.
fn split_signed_powers(expr: &Expr, info: &AssumptionInfo) -> Expr {
  let expr =
    &crate::syntax::map_children(expr, &|c| split_signed_powers(c, info));
  let Some((base, exponent)) =
    crate::functions::integrate_kernels::as_power(expr)
  else {
    return expr.clone();
  };
  if matches!(exponent, Expr::Integer(_)) {
    return expr.clone();
  }
  let factors = super::collect_multiplicative_factors(base);
  let mut flips = false;
  // The factors taken out with the powers they had.
  let mut taken: Vec<(Expr, Option<Expr>)> = Vec::new();
  let mut rest: Vec<Expr> = Vec::new();
  let mut changed = false;
  for factor in &factors {
    if crate::functions::predicate_ast::is_numeric_q(factor) {
      rest.push(factor.clone());
      continue;
    }
    let (inner, k) = match crate::functions::integrate_kernels::as_power(factor)
    {
      Some((b, k)) => (b.clone(), Some(k)),
      None => (factor.clone(), None),
    };
    let sign = get_sign_under_assumptions(&inner, info).or_else(|| {
      (is_provably_nonneg_under_assumptions(&inner, info)
        || matches!(&inner, Expr::FunctionCall { name, .. } if name == "Abs"))
      .then_some(0)
    });
    match (sign, &k) {
      (Some(0 | 1), Some(k)) if is_real_under_assumptions(k, info) => {
        taken.push((inner, Some(k.clone())));
        changed = true;
      }
      (Some(0 | 1), None) => {
        taken.push((inner, None));
        changed |= factors.len() > 1;
      }
      (Some(-1), None) if factors.len() > 1 => {
        taken.push((neg(inner), None));
        flips = !flips;
        changed = true;
      }
      (Some(-1), Some(Expr::Integer(n))) if n % 2 != 0 => {
        taken.push((neg(inner), Some(Expr::Integer(*n))));
        flips = !flips;
        changed = true;
      }
      _ => rest.push(factor.clone()),
    }
  }
  if !changed {
    return expr.clone();
  }
  if flips {
    rest.push(Expr::Integer(-1));
  }
  // Factors with powers alike up to the sign stay together:
  // `Sqrt[a x y]` is `Sqrt[a] Sqrt[x y]` and `Sqrt[x/y]` stays.
  let mut together: std::collections::BTreeMap<i128, Vec<(Expr, bool)>> =
    std::collections::BTreeMap::new();
  let mut product = Vec::new();
  for (inner, k) in taken {
    match k {
      None => together.entry(1).or_default().push((inner, false)),
      Some(Expr::Integer(n)) => {
        together.entry(n.abs()).or_default().push((inner, n < 0));
      }
      Some(k) => product.push(pow2(inner, times2(k, exponent.clone()))),
    }
  }
  for (k, group) in together {
    let power = times2(Expr::Integer(k), exponent.clone());
    if let [(inner, inverted)] = group.as_slice() {
      let sign = Expr::Integer(if *inverted { -1 } else { 1 });
      product.push(pow2(inner.clone(), times2(sign, power)));
    } else {
      let whole = group
        .into_iter()
        .map(|(inner, inverted)| {
          if inverted {
            pow2(inner, Expr::Integer(-1))
          } else {
            inner
          }
        })
        .collect();
      product.push(pow2(times(whole), power));
    }
  }
  if !rest.is_empty() {
    product.push(pow2(times(rest), exponent));
  }
  let product = times(product);
  crate::evaluator::evaluate_expr_to_expr(&product).unwrap_or(product)
}

/// Fold the trivial arithmetic identities that assumption substitutions can
/// leave behind — `Times[…, 0, …] → 0` and `Plus[…, 0, …]` with the zeros
/// dropped — without re-evaluating any other heads (so e.g. `Log[-x]` is left
/// intact). Recurses only through Plus and Times.
fn fold_refine_zeros(expr: &Expr) -> Expr {
  let is_zero = |e: &Expr| {
    matches!(e, Expr::Integer(0)) || matches!(e, Expr::Real(f) if *f == 0.0)
  };
  match expr {
    Expr::FunctionCall { name, args } if name == "Times" => {
      let folded: Vec<Expr> = args.iter().map(fold_refine_zeros).collect();
      if folded.iter().any(&is_zero) {
        return Expr::Integer(0);
      }
      Expr::FunctionCall {
        name: name.clone(),
        args: folded.into(),
      }
    }
    Expr::FunctionCall { name, args } if name == "Plus" => {
      let kept: Vec<Expr> = args
        .iter()
        .map(fold_refine_zeros)
        .filter(|e| !is_zero(e))
        .collect();
      match kept.len() {
        0 => Expr::Integer(0),
        1 => kept.into_iter().next().unwrap(),
        _ => Expr::FunctionCall {
          name: name.clone(),
          args: kept.into(),
        },
      }
    }
    _ => expr.clone(),
  }
}

/// Combine like additive terms and fold numeric `Times` coefficients that an
/// assumption substitution can leave in a non-canonical shape. Refining
/// `Floor[x] + Ceiling[x]` under `x ∈ Integers` yields the uncombined `x + x`,
/// and `2 Abs[x]` under `x < 0` yields `2 * (-1) * x`; wolframscript returns the
/// combined `2*x` / `-2*x`. Only Plus and Times are traversed, so heads whose
/// value depends on the assumption/branch (Log, Sqrt, …) are never
/// re-evaluated. A sum with no like terms to merge is returned untouched so
/// existing canonical forms are preserved verbatim.
/// The refined expression re-evaluated, so sums the refinement produced
/// flatten and combine (`y + (1/2 + x)` → `1/2 + x + y`).
fn evaluate_refined(e: Expr) -> Expr {
  crate::evaluator::evaluate_expr_to_expr(&e).unwrap_or(e)
}

fn normalize_refined_arith(expr: &Expr) -> Expr {
  match expr {
    Expr::FunctionCall { name, .. } if name == "Plus" => combine_additive(expr),
    Expr::BinaryOp {
      op: BinaryOperator::Plus | BinaryOperator::Minus,
      ..
    } => combine_additive(expr),
    Expr::FunctionCall { name, .. } if name == "Times" => {
      let (coeff, rest) = split_numeric_coeff(expr);
      make_coeff_term(coeff, &rest)
    }
    Expr::BinaryOp {
      op: BinaryOperator::Times,
      ..
    } => {
      let (coeff, rest) = split_numeric_coeff(expr);
      make_coeff_term(coeff, &rest)
    }
    _ => expr.clone(),
  }
}

fn rat_mul(a: (i128, i128), b: (i128, i128)) -> (i128, i128) {
  rat_reduce(a.0 * b.0, a.1 * b.1)
}

fn rat_add(a: (i128, i128), b: (i128, i128)) -> (i128, i128) {
  rat_reduce(a.0 * b.1 + b.0 * a.1, a.1 * b.1)
}

/// Split a term into its leading rational coefficient and the remaining
/// (non-numeric) product. Recurses through Times and unary minus only.
fn split_numeric_coeff(term: &Expr) -> ((i128, i128), Expr) {
  match term {
    Expr::Integer(n) => ((*n, 1), Expr::Integer(1)),
    Expr::FunctionCall { name, args }
      if name == "Rational"
        && args.len() == 2
        && matches!(
          (&args[0], &args[1]),
          (Expr::Integer(_), Expr::Integer(_))
        ) =>
    {
      if let (Expr::Integer(n), Expr::Integer(d)) = (&args[0], &args[1]) {
        ((*n, *d), Expr::Integer(1))
      } else {
        unreachable!()
      }
    }
    Expr::UnaryOp {
      op: UnaryOperator::Minus,
      operand,
    } => {
      let ((n, d), rest) = split_numeric_coeff(operand);
      ((-n, d), rest)
    }
    Expr::BinaryOp {
      op: BinaryOperator::Times,
      left,
      right,
    } => {
      let (lc, lr) = split_numeric_coeff(left);
      let (rc, rr) = split_numeric_coeff(right);
      (rat_mul(lc, rc), mul_rest(lr, rr))
    }
    Expr::FunctionCall { name, args } if name == "Times" => {
      let mut coeff = (1i128, 1i128);
      let mut rests: Vec<Expr> = Vec::new();
      for a in args {
        let (c, r) = split_numeric_coeff(a);
        coeff = rat_mul(coeff, c);
        if !matches!(r, Expr::Integer(1)) {
          rests.push(r);
        }
      }
      (coeff, rebuild_product(rests))
    }
    _ => ((1, 1), expr_clone_norm(term)),
  }
}

/// Normalize the non-numeric part of a term (so nested sums inside a product
/// also combine) while leaving atoms and opaque heads untouched.
fn expr_clone_norm(term: &Expr) -> Expr {
  match term {
    Expr::FunctionCall { name, .. } if name == "Plus" || name == "Times" => {
      normalize_refined_arith(term)
    }
    Expr::BinaryOp {
      op: BinaryOperator::Plus | BinaryOperator::Minus | BinaryOperator::Times,
      ..
    } => normalize_refined_arith(term),
    _ => term.clone(),
  }
}

fn mul_rest(a: Expr, b: Expr) -> Expr {
  match (matches!(a, Expr::Integer(1)), matches!(b, Expr::Integer(1))) {
    (true, _) => b,
    (_, true) => a,
    _ => times(vec![a, b]),
  }
}

fn rebuild_product(mut rests: Vec<Expr>) -> Expr {
  match rests.len() {
    0 => Expr::Integer(1),
    1 => rests.pop().unwrap(),
    _ => times(rests),
  }
}

/// Rebuild `coeff * rest` in the canonical shape (bare number when rest is 1,
/// bare rest when coeff is 1, `0` when coeff is 0).
fn make_coeff_term((n, d): (i128, i128), rest: &Expr) -> Expr {
  let (n, d) = rat_reduce(n, d);
  if n == 0 {
    return Expr::Integer(0);
  }
  let coeff_expr = if d == 1 {
    Expr::Integer(n)
  } else {
    call("Rational", vec![Expr::Integer(n), Expr::Integer(d)])
  };
  if matches!(rest, Expr::Integer(1)) {
    return coeff_expr;
  }
  if n == 1 && d == 1 {
    return rest.clone();
  }
  times(vec![coeff_expr, rest.clone()])
}

fn combine_additive(expr: &Expr) -> Expr {
  let terms = collect_additive_terms(expr);
  let mut order: Vec<String> = Vec::new();
  let mut coeffs: std::collections::HashMap<String, (i128, i128)> =
    std::collections::HashMap::new();
  let mut rests: std::collections::HashMap<String, Expr> =
    std::collections::HashMap::new();
  for t in &terms {
    let (c, rest) = split_numeric_coeff(t);
    let key = expr_to_string(&rest);
    if let Some(cc) = coeffs.get_mut(&key) {
      *cc = rat_add(*cc, c);
    } else {
      order.push(key.clone());
      coeffs.insert(key.clone(), c);
      rests.insert(key, rest);
    }
  }
  // No like terms merged: leave the sum exactly as it was.
  if order.len() == terms.len() {
    return expr.clone();
  }
  let mut out: Vec<Expr> = Vec::new();
  for k in &order {
    let term = make_coeff_term(coeffs[k], &rests[k]);
    if !matches!(term, Expr::Integer(0)) {
      out.push(term);
    }
  }
  match out.len() {
    0 => Expr::Integer(0),
    1 => out.pop().unwrap(),
    _ => plus(out),
  }
}

/// Information extracted from assumptions
struct AssumptionInfo {
  positive_vars: Vec<String>, // x > 0 (strictly positive)
  nonnegative_vars: Vec<String>, // x >= 0
  negative_vars: Vec<String>, // x < 0 (strictly negative)
  nonpositive_vars: Vec<String>, // x <= 0
  real_vars: Vec<String>,
  integer_vars: Vec<String>,
  /// Raw assumptions preserved for advanced reasoning
  raw_assumptions: Vec<Expr>,
}

/// Extract all assumption information from the assumption expression.
fn extract_assumption_info(assumption: &Expr) -> AssumptionInfo {
  let mut info = AssumptionInfo {
    positive_vars: Vec::new(),
    nonnegative_vars: Vec::new(),
    negative_vars: Vec::new(),
    nonpositive_vars: Vec::new(),
    real_vars: Vec::new(),
    integer_vars: Vec::new(),
    raw_assumptions: Vec::new(),
  };
  extract_assumptions_inner(assumption, &mut info);
  // Positive vars are also non-negative; negative vars are also non-positive.
  for v in &info.positive_vars {
    if !info.nonnegative_vars.contains(v) {
      info.nonnegative_vars.push(v.clone());
    }
  }
  for v in &info.negative_vars {
    if !info.nonpositive_vars.contains(v) {
      info.nonpositive_vars.push(v.clone());
    }
  }
  // Any var with a known sign (or sign bound) is also real.
  for v in info
    .positive_vars
    .iter()
    .chain(info.negative_vars.iter())
    .chain(info.nonnegative_vars.iter())
    .chain(info.nonpositive_vars.iter())
    .cloned()
    .collect::<Vec<_>>()
  {
    if !info.real_vars.contains(&v) {
      info.real_vars.push(v);
    }
  }
  info
}

/// True for a strictly negative numeric constant (integer, real, rational).
fn is_negative_constant(expr: &Expr) -> bool {
  is_nonpositive_constant(expr) && !is_zero_constant(expr)
}

/// True for a numeric zero constant.
fn is_zero_constant(expr: &Expr) -> bool {
  matches!(expr, Expr::Integer(0)) || matches!(expr, Expr::Real(f) if *f == 0.0)
}

/// Check if an expression is a non-negative numeric constant (integer, real, or rational).
fn is_nonnegative_constant(expr: &Expr) -> bool {
  match expr {
    Expr::Integer(n) => *n >= 0,
    Expr::BigInteger(n) => *n >= BigInt::from(0),
    Expr::Real(f) => *f >= 0.0,
    Expr::FunctionCall { name, args }
      if name == "Rational" && args.len() == 2 =>
    {
      match (&args[0], &args[1]) {
        (Expr::Integer(a), Expr::Integer(b)) => {
          (*a >= 0 && *b > 0) || (*a <= 0 && *b < 0)
        }
        _ => false,
      }
    }
    _ => false,
  }
}

/// Check if an expression is a non-positive numeric constant.
fn is_nonpositive_constant(expr: &Expr) -> bool {
  match expr {
    Expr::Integer(n) => *n <= 0,
    Expr::BigInteger(n) => *n <= BigInt::from(0),
    Expr::Real(f) => *f <= 0.0,
    Expr::FunctionCall { name, args }
      if name == "Rational" && args.len() == 2 =>
    {
      match (&args[0], &args[1]) {
        (Expr::Integer(a), Expr::Integer(b)) => {
          (*a <= 0 && *b > 0) || (*a >= 0 && *b < 0)
        }
        _ => false,
      }
    }
    _ => false,
  }
}

fn extract_assumptions_inner(assumption: &Expr, info: &mut AssumptionInfo) {
  // Store raw assumption for advanced reasoning
  info.raw_assumptions.push(assumption.clone());

  match assumption {
    // `Inequality[a, Less, b, Less, c]` is the explicit form of a chained
    // comparison; rewrite it and take the same route.
    Expr::FunctionCall { name, args }
      if name == "Inequality" && args.len() >= 3 && args.len() % 2 == 1 =>
    {
      let mut operands = Vec::with_capacity(args.len() / 2 + 1);
      let mut operators = Vec::with_capacity(args.len() / 2);
      let mut ok = true;
      for (i, a) in args.iter().enumerate() {
        if i % 2 == 0 {
          operands.push(a.clone());
        } else {
          match a {
            Expr::Identifier(op) => match op.as_str() {
              "Less" => operators.push(ComparisonOp::Less),
              "LessEqual" => operators.push(ComparisonOp::LessEqual),
              "Greater" => operators.push(ComparisonOp::Greater),
              "GreaterEqual" => operators.push(ComparisonOp::GreaterEqual),
              "Equal" => operators.push(ComparisonOp::Equal),
              "Unequal" => operators.push(ComparisonOp::NotEqual),
              _ => ok = false,
            },
            _ => ok = false,
          }
        }
      }
      if ok {
        extract_assumptions_inner(
          &Expr::Comparison {
            operands,
            operators,
          },
          info,
        );
      }
    }
    // A chained comparison (`0 < x < 1`) is the conjunction of its links, so
    // each one contributes its own facts.
    Expr::Comparison {
      operands,
      operators,
    } if operands.len() > 2 && operators.len() == operands.len() - 1 => {
      for (i, op) in operators.iter().enumerate() {
        let link = Expr::Comparison {
          operands: vec![operands[i].clone(), operands[i + 1].clone()],
          operators: vec![*op],
        };
        extract_assumptions_inner(&link, info);
      }
    }
    Expr::Comparison {
      operands,
      operators,
    } if operands.len() == 2 && operators.len() == 1 => {
      let op = &operators[0];
      let left = &operands[0];
      let right = &operands[1];

      // An inequality only holds between reals: x > -5 makes x real.
      if matches!(
        op,
        ComparisonOp::Greater
          | ComparisonOp::GreaterEqual
          | ComparisonOp::Less
          | ComparisonOp::LessEqual
      ) {
        for side in [left, right] {
          if let Expr::Identifier(name) = side
            && !info.real_vars.contains(name)
          {
            info.real_vars.push(name.clone());
          }
        }
      }

      // x > c where c >= 0 → positive (strictly)
      if matches!(op, ComparisonOp::Greater)
        && let Expr::Identifier(name) = left
        && is_nonnegative_constant(right)
      {
        info.positive_vars.push(name.clone());
      }
      // x >= c where c > 0 → positive; where c == 0 → nonnegative
      if matches!(op, ComparisonOp::GreaterEqual)
        && let Expr::Identifier(name) = left
        && is_nonnegative_constant(right)
      {
        if is_positive_constant(right) {
          info.positive_vars.push(name.clone());
        } else {
          info.nonnegative_vars.push(name.clone());
        }
      }

      // c < x where c >= 0 → positive
      if matches!(op, ComparisonOp::Less)
        && let Expr::Identifier(name) = right
        && is_nonnegative_constant(left)
      {
        info.positive_vars.push(name.clone());
      }
      // c <= x where c > 0 → positive; where c == 0 → nonnegative
      if matches!(op, ComparisonOp::LessEqual)
        && let Expr::Identifier(name) = right
        && is_nonnegative_constant(left)
      {
        if is_positive_constant(left) {
          info.positive_vars.push(name.clone());
        } else {
          info.nonnegative_vars.push(name.clone());
        }
      }

      // x < c where c <= 0 → negative (x < c <= 0).
      // x <= c where c < 0  → negative; where c == 0 → nonpositive.
      if let Expr::Identifier(name) = left {
        if matches!(op, ComparisonOp::Less) && is_nonpositive_constant(right) {
          info.negative_vars.push(name.clone());
        } else if matches!(op, ComparisonOp::LessEqual) {
          if is_negative_constant(right) {
            info.negative_vars.push(name.clone());
          } else if is_zero_constant(right) {
            info.nonpositive_vars.push(name.clone());
          }
        }
      }

      // c > x where c <= 0 → negative.
      // c >= x where c < 0  → negative; where c == 0 → nonpositive.
      if let Expr::Identifier(name) = right {
        if matches!(op, ComparisonOp::Greater) && is_nonpositive_constant(left)
        {
          info.negative_vars.push(name.clone());
        } else if matches!(op, ComparisonOp::GreaterEqual) {
          if is_negative_constant(left) {
            info.negative_vars.push(name.clone());
          } else if is_zero_constant(left) {
            info.nonpositive_vars.push(name.clone());
          }
        }
      }
    }
    // Element[x, domain] or Element[Alternatives[a, b, ...], domain]
    Expr::FunctionCall { name, args }
      if name == "Element" && args.len() == 2 =>
    {
      let vars = extract_element_vars(&args[0]);
      if let Expr::Identifier(domain) = &args[1] {
        for var_name in vars {
          match domain.as_str() {
            "Reals" if !info.real_vars.contains(&var_name) => {
              info.real_vars.push(var_name);
            }
            "Integers" | "Primes" => {
              if !info.integer_vars.contains(&var_name) {
                info.integer_vars.push(var_name.clone());
              }
              if !info.real_vars.contains(&var_name) {
                info.real_vars.push(var_name);
              }
            }
            "Rationals" | "Algebraics"
              if !info.real_vars.contains(&var_name) =>
            {
              info.real_vars.push(var_name);
            }
            "PositiveReals" | "PositiveIntegers" | "PositiveRationals" => {
              info.positive_vars.push(var_name.clone());
              if !info.real_vars.contains(&var_name) {
                info.real_vars.push(var_name);
              }
            }
            "NonNegativeReals"
            | "NonNegativeIntegers"
            | "NonNegativeRationals" => {
              info.nonnegative_vars.push(var_name.clone());
              if !info.real_vars.contains(&var_name) {
                info.real_vars.push(var_name);
              }
            }
            _ => {}
          }
        }
      }
    }
    // And[cond1, cond2, ...]
    Expr::FunctionCall { name, args } if name == "And" => {
      for arg in args {
        extract_assumptions_inner(arg, info);
      }
    }
    // A list of assumptions is their conjunction.
    Expr::List(items) => {
      for item in items {
        extract_assumptions_inner(item, info);
      }
    }
    _ => {}
  }
}

/// Extract variable names from an Element first argument.
/// Handles: single Identifier, Alternatives[a, b, ...] (BinaryOp or FunctionCall form)
fn extract_element_vars(expr: &Expr) -> Vec<String> {
  match expr {
    Expr::Identifier(name) => vec![name.clone()],
    // Alternatives as BinaryOp: a | b
    Expr::BinaryOp {
      op: BinaryOperator::Alternatives,
      left,
      right,
    } => {
      let mut vars = extract_element_vars(left);
      vars.extend(extract_element_vars(right));
      vars
    }
    // Alternatives as FunctionCall: Alternatives[a, b, ...]
    Expr::FunctionCall { name, args } if name == "Alternatives" => {
      args.iter().flat_map(extract_element_vars).collect()
    }
    _ => vec![],
  }
}

/// Check if an expression is a strictly positive constant.
fn is_positive_constant(expr: &Expr) -> bool {
  match expr {
    Expr::Integer(n) => *n > 0,
    Expr::BigInteger(n) => *n > BigInt::from(0),
    Expr::Real(f) => *f > 0.0,
    Expr::FunctionCall { name, args }
      if name == "Rational" && args.len() == 2 =>
    {
      match (&args[0], &args[1]) {
        (Expr::Integer(a), Expr::Integer(b)) => {
          (*a > 0 && *b > 0) || (*a < 0 && *b < 0)
        }
        _ => false,
      }
    }
    _ => false,
  }
}

/// Check if the assumption implies a comparison is True or False.
/// Returns Some(true) for True, Some(false) for False, None if undetermined.
fn check_comparison_under_assumption(
  expr: &Expr,
  info: &AssumptionInfo,
  assumption: &Expr,
) -> Option<bool> {
  // Check if the comparison is identical to the assumption
  if expr_to_string(expr) == expr_to_string(assumption) {
    return Some(true);
  }
  // Also check individual conjuncts in And assumptions
  if let Expr::FunctionCall { name, args } = assumption
    && name == "And"
  {
    for arg in args {
      if expr_to_string(expr) == expr_to_string(arg) {
        return Some(true);
      }
    }
  }

  if let Expr::Comparison {
    operands,
    operators,
  } = expr
    && operands.len() == 2
    && operators.len() == 1
  {
    let left = &operands[0];
    let right = &operands[1];
    let op = &operators[0];

    if matches!(
      op,
      ComparisonOp::Greater
        | ComparisonOp::GreaterEqual
        | ComparisonOp::Less
        | ComparisonOp::LessEqual
    ) {
      let mut facts = crate::functions::assumed_sign::AssumedSigns::default();
      facts.assume(assumption);
      let difference = minus2(left.clone(), right.clone());
      let difference = crate::evaluator::evaluate_expr_to_expr(&difference)
        .unwrap_or(difference);
      if let Some(sign) = facts.sign(&difference) {
        return Some(match op {
          ComparisonOp::Greater => sign > 0,
          ComparisonOp::GreaterEqual => sign >= 0,
          ComparisonOp::Less => sign < 0,
          _ => sign <= 0,
        });
      }
    }

    // Patterns: x > 0, x >= 0, x < 0, etc. where x is a known positive/negative var
    if let Expr::Identifier(var_name) = left
      && (is_nonnegative_constant(right) || is_nonpositive_constant(right))
    {
      let rhs_is_zero = matches!(right, Expr::Integer(0));

      if info.positive_vars.contains(var_name) {
        // x is positive
        match op {
          ComparisonOp::Greater if rhs_is_zero => {
            return Some(true);
          }
          ComparisonOp::GreaterEqual
            if is_nonnegative_constant(right) && rhs_is_zero =>
          {
            return Some(true);
          }
          ComparisonOp::Less
            if is_nonnegative_constant(right) && rhs_is_zero =>
          {
            return Some(false);
          }
          ComparisonOp::LessEqual
            if is_nonpositive_constant(right) && rhs_is_zero =>
          {
            return Some(false);
          }
          _ => {}
        }
      }
      if info.negative_vars.contains(var_name) {
        // x is negative
        match op {
          ComparisonOp::Less if rhs_is_zero => {
            return Some(true);
          }
          ComparisonOp::LessEqual
            if is_nonpositive_constant(right) && rhs_is_zero =>
          {
            return Some(true);
          }
          ComparisonOp::Greater
            if is_nonpositive_constant(right) && rhs_is_zero =>
          {
            return Some(false);
          }
          ComparisonOp::GreaterEqual
            if is_nonnegative_constant(right) && rhs_is_zero =>
          {
            return Some(false);
          }
          _ => {}
        }
      }
      if info.nonpositive_vars.contains(var_name) {
        // x <= 0: x > 0 is impossible, x <= 0 holds. The strict/nonstrict
        // lower cases (x < 0, x >= 0) stay undetermined since x may be 0.
        match op {
          ComparisonOp::Greater if rhs_is_zero => {
            return Some(false);
          }
          ComparisonOp::LessEqual if rhs_is_zero => {
            return Some(true);
          }
          _ => {}
        }
      }
      if info.nonnegative_vars.contains(var_name) {
        // x >= 0: x < 0 is impossible, x >= 0 holds.
        match op {
          ComparisonOp::Less if rhs_is_zero => {
            return Some(false);
          }
          ComparisonOp::GreaterEqual if rhs_is_zero => {
            return Some(true);
          }
          _ => {}
        }
      }
    }

    // Check implication from specific numeric bounds in assumption
    // e.g., x > 1 implies x > 0 (True) and x < 0 (False)
    if let Expr::Identifier(var_name) = left
      && let Some(bound) = get_lower_bound(var_name, assumption)
    {
      // We know var_name > bound (or >= bound)
      if let Expr::Integer(rhs_val) = right
        && let Expr::Integer(bound_val) = &bound
      {
        match op {
          ComparisonOp::Greater if *bound_val > *rhs_val => {
            return Some(true);
          }
          ComparisonOp::GreaterEqual if *bound_val >= *rhs_val => {
            return Some(true);
          }
          ComparisonOp::Less if *bound_val >= *rhs_val => {
            return Some(false);
          }
          ComparisonOp::LessEqual if *bound_val > *rhs_val => {
            return Some(false);
          }
          _ => {}
        }
      }
    }

    // For compound expressions like x - y > 0:
    // Check if we can determine the sign of the LHS expression
    if matches!(right, Expr::Integer(0)) {
      match op {
        ComparisonOp::Greater
          if is_provably_positive_under_assumptions(left, info) =>
        {
          return Some(true);
        }
        ComparisonOp::GreaterEqual
          if is_provably_nonneg_under_assumptions(left, info) =>
        {
          return Some(true);
        }
        _ => {}
      }
    }
  }

  None
}

/// Check if an expression is provably positive given assumption info.
/// Handles sums where we know signs: nonneg + positive = positive, etc.
fn is_provably_positive_under_assumptions(
  expr: &Expr,
  info: &AssumptionInfo,
) -> bool {
  let terms = collect_additive_terms(expr);
  let mut has_strictly_positive = false;
  for term in &terms {
    match get_sign_under_assumptions(term, info) {
      Some(1) => has_strictly_positive = true,
      Some(0) => {} // nonnegative, fine
      Some(-1) => return false,
      None => return false,
      _ => return false,
    }
  }
  has_strictly_positive
}

/// Whether `expr` is strictly positive under the assumptions: a positive
/// variable, a product of positive factors, or a sum of non-negative terms with
/// a strictly positive one.
fn is_positive_under_assumptions(expr: &Expr, info: &AssumptionInfo) -> bool {
  get_sign_under_assumptions(expr, info) == Some(1)
    || is_provably_positive_under_assumptions(expr, info)
}

/// Check if an expression is provably non-negative given assumption info.
fn is_provably_nonneg_under_assumptions(
  expr: &Expr,
  info: &AssumptionInfo,
) -> bool {
  let terms = collect_additive_terms(expr);
  for term in &terms {
    match get_sign_under_assumptions(term, info) {
      Some(s) if s >= 0 => {}
      _ => return false,
    }
  }
  true
}

/// Get sign info: 1 = strictly positive, 0 = nonnegative, -1 = negative, None = unknown.
fn get_sign_under_assumptions(
  expr: &Expr,
  info: &AssumptionInfo,
) -> Option<i8> {
  match expr {
    Expr::Integer(n) => {
      if *n > 0 {
        Some(1)
      } else if *n == 0 {
        Some(0)
      } else {
        Some(-1)
      }
    }
    Expr::Identifier(name) => {
      if info.positive_vars.contains(name) {
        Some(1)
      } else if info.nonnegative_vars.contains(name) {
        Some(0)
      } else if info.negative_vars.contains(name) {
        Some(-1)
      } else {
        None
      }
    }
    Expr::UnaryOp {
      op: UnaryOperator::Minus,
      operand,
    } => get_sign_under_assumptions(operand, info).map(|s| -s),
    Expr::BinaryOp {
      op: BinaryOperator::Times,
      left,
      right,
    } => {
      let ls = get_sign_under_assumptions(left, info)?;
      let rs = get_sign_under_assumptions(right, info)?;
      Some(ls * rs)
    }
    Expr::FunctionCall { name, args } if name == "Times" => {
      let mut result: i8 = 1;
      for a in args {
        result *= get_sign_under_assumptions(a, info)?;
      }
      Some(result)
    }
    _ => None,
  }
}

/// Get the lower bound of a variable from the assumption.
/// Returns the bound value if the assumption is of the form var > bound or var >= bound.
fn get_lower_bound(var_name: &str, assumption: &Expr) -> Option<Expr> {
  match assumption {
    Expr::Comparison {
      operands,
      operators,
    } if operands.len() == 2 && operators.len() == 1 => {
      // var > c or var >= c
      if matches!(
        operators[0],
        ComparisonOp::Greater | ComparisonOp::GreaterEqual
      ) && let Expr::Identifier(name) = &operands[0]
        && name == var_name
      {
        return Some(operands[1].clone());
      }
      // c < var or c <= var
      if matches!(operators[0], ComparisonOp::Less | ComparisonOp::LessEqual)
        && let Expr::Identifier(name) = &operands[1]
        && name == var_name
      {
        return Some(operands[0].clone());
      }
      None
    }
    Expr::FunctionCall { name, args } if name == "And" => {
      for arg in args {
        if let Some(bound) = get_lower_bound(var_name, arg) {
          return Some(bound);
        }
      }
      None
    }
    _ => None,
  }
}

/// Recursively apply Refine simplification rules.
/// Determine the assumed ordering between two expressions from a binary
/// comparison in the assumptions: `Some(1)` when `a >= b` is known, `Some(-1)`
/// when `a <= b` is known, `None` otherwise. Used to collapse Max/Min.
fn compare_operands(a: &Expr, b: &Expr, info: &AssumptionInfo) -> Option<i32> {
  use ComparisonOp as C;
  let a_s = expr_to_string(a);
  let b_s = expr_to_string(b);
  for asm in &info.raw_assumptions {
    let Expr::Comparison {
      operands,
      operators,
    } = asm
    else {
      continue;
    };
    if operands.len() != 2 || operators.len() != 1 {
      continue;
    }
    let l = expr_to_string(&operands[0]);
    let r = expr_to_string(&operands[1]);
    let geq = matches!(operators[0], C::Greater | C::GreaterEqual);
    let leq = matches!(operators[0], C::Less | C::LessEqual);
    if !geq && !leq {
      continue;
    }
    // L op R with {L, R} == {a, b}: translate into the a-vs-b ordering.
    if l == a_s && r == b_s {
      return Some(if geq { 1 } else { -1 });
    }
    if l == b_s && r == a_s {
      return Some(if geq { -1 } else { 1 });
    }
  }
  None
}

/// `expr` with each `Log[x^p]` for a rational `p` between -1 and 1 as
/// `p Log[x]`; `None` without one.
fn log_of_small_powers(expr: &Expr) -> Option<Expr> {
  fn rewrite(e: &Expr, found: &std::cell::Cell<bool>) -> Expr {
    if let Expr::FunctionCall { name, args } = e
      && name == "Log"
      && args.len() == 1
      && let Some((base, exponent)) =
        crate::functions::symbolic_sums::as_power(&args[0])
      && !crate::functions::predicate_ast::is_numeric_q(&base)
      && crate::functions::math_ast::expr_to_rational(&exponent)
        .is_some_and(|(n, d)| n.abs() < d)
    {
      found.set(true);
      return times2(exponent, call1("Log", base));
    }
    crate::syntax::map_children(e, &|c| rewrite(c, found))
  }
  if !crate::functions::math_ast::expr_contains_head(expr, "Log") {
    return None;
  }
  let found = std::cell::Cell::new(false);
  let rewritten = rewrite(expr, &found);
  found
    .get()
    .then(|| crate::evaluator::evaluate_expr_to_expr(&rewritten).ok())
    .flatten()
}

/// Whether `0 <= e <= 1` is a rational number or among the assumptions: a
/// power with such an exponent keeps the branch of its logarithm.
fn is_between_zero_and_one(e: &Expr, assumption: &Expr) -> bool {
  exponent_keeps_branch(e, assumption, 0.0)
}

/// Whether `e` is a rational number between `-1` and 1, or assumed to lie
/// between `lowest` and 1.
fn exponent_keeps_branch(e: &Expr, assumption: &Expr, lowest: f64) -> bool {
  let value = |e: &Expr| crate::functions::math_ast::try_eval_to_f64(e);
  if let Some((n, d)) = crate::functions::math_ast::expr_to_rational(e) {
    return n != 0 && n.abs() < d;
  }
  match assumption {
    Expr::Comparison {
      operands,
      operators,
    } => {
      let below = |op: &ComparisonOp| {
        matches!(op, ComparisonOp::Less | ComparisonOp::LessEqual)
      };
      let above = |op: &ComparisonOp| {
        matches!(op, ComparisonOp::Greater | ComparisonOp::GreaterEqual)
      };
      let [low, middle, high] = &operands[..] else {
        return false;
      };
      crate::evaluator::expr_equal(middle, e)
        && if operators.iter().all(below) {
          value(low).is_some_and(|v| v >= lowest)
            && value(high).is_some_and(|v| v <= 1.0)
        } else {
          operators.iter().all(above)
            && value(low).is_some_and(|v| v <= 1.0)
            && value(high).is_some_and(|v| v >= lowest)
        }
    }
    Expr::FunctionCall { name, args } if name == "And" => {
      args.iter().any(|a| exponent_keeps_branch(e, a, lowest))
    }
    Expr::BinaryOp {
      op: BinaryOperator::And,
      left,
      right,
    } => {
      exponent_keeps_branch(e, left, lowest)
        || exponent_keeps_branch(e, right, lowest)
    }
    _ => false,
  }
}

fn refine_expr(expr: &Expr, info: &AssumptionInfo, assumption: &Expr) -> Expr {
  if let Some(power) = refine_power_of_exp(expr, info) {
    return power;
  }
  if let Some(rooted) = refine_reciprocal_root(expr, info, assumption) {
    return rooted;
  }
  if let Some((base, outer)) = crate::functions::symbolic_sums::as_power(expr)
    && let Some((base, inner)) =
      crate::functions::symbolic_sums::as_power(&base)
    && !crate::functions::predicate_ast::is_numeric_q(&inner)
    && is_between_zero_and_one(&inner, assumption)
  {
    return crate::evaluator::evaluate_expr_to_expr(&pow2(
      refine_expr(&base, info, assumption),
      times2(inner, outer),
    ))
    .unwrap_or_else(|_| expr.clone());
  }
  if let Some(rooted) = refine_positive_base_root(expr, info) {
    return rooted;
  }
  if let Some(power) = refine_even_power_of_abs(expr, info) {
    return power;
  }
  if let Some(power) = refine_power_of_sign(expr, info, assumption) {
    return power;
  }
  if let Some(rooted) = refine_sum_root(expr, info, assumption) {
    return rooted;
  }
  if let Some(value) = refine_trig_at_half_pi_multiple(expr, info) {
    return value;
  }
  if let Some(value) = refine_at_integer_poles(expr, info) {
    return value;
  }
  if let Some(value) = refine_inverse_trig_on_interval(expr, assumption)
    .or_else(|| refine_inverse_hyperbolic(expr, info, assumption))
  {
    return value;
  }
  if let Some(value) = refine_multi_arg_step(expr, info) {
    return value;
  }
  if let Some(value) = refine_gcd_lcm(expr, info) {
    return value;
  }
  if let Some(value) = refine_quotient(expr, info) {
    return value;
  }
  if let Some(value) = refine_unit_shape_outside(expr, assumption) {
    return value;
  }
  // A rounding function of a linear argument that is constant on the
  // assumed interval.
  if let Ok(Some(value)) =
    crate::functions::piecewise_rounding::expand_rounding(expr, assumption)
    && !matches!(&value, Expr::FunctionCall { name, .. } if name == "Piecewise")
  {
    return value;
  }
  match expr {
    // Comparisons: check if they can be resolved under assumptions
    Expr::Comparison { .. } => {
      if let Some(result) =
        check_comparison_under_assumption(expr, info, assumption)
      {
        return bool_expr(result);
      }
      // Try algebraic reasoning for equations/inequalities
      if let Some(result) = check_algebraic_comparison(expr, info, assumption) {
        return bool_expr(result);
      }
      expr.clone()
    }

    // A boolean combination is refined conjunct by conjunct, then folded:
    // parts the assumption settles drop out, and the whole collapses to
    // True/False when that settles it.
    Expr::FunctionCall { name, args }
      if matches!(name.as_str(), "And" | "Or" | "Not") && !args.is_empty() =>
    {
      let refined: Vec<Expr> = args
        .iter()
        .map(|a| refine_expr(a, info, assumption))
        .collect();
      if name == "Not" {
        return match crate::functions::expr_to_bool(&refined[0]) {
          Some(b) => bool_expr(!b),
          None => Expr::FunctionCall {
            name: name.clone(),
            args: refined.into(),
          },
        };
      }
      let conjunction = name == "And";
      // An And short-circuits on False and drops True parts; Or is dual.
      let mut kept = Vec::with_capacity(refined.len());
      for part in refined {
        match crate::functions::expr_to_bool(&part) {
          Some(b) if b != conjunction => return bool_expr(b),
          Some(_) => {}
          None => kept.push(part),
        }
      }
      match kept.len() {
        0 => bool_expr(conjunction),
        1 => kept.into_iter().next().unwrap(),
        _ => Expr::FunctionCall {
          name: name.clone(),
          args: kept.into(),
        },
      }
    }

    // Boole[c] and If[c, …] collapse once the assumption decides `c`.
    Expr::FunctionCall { name, args } if name == "Boole" && args.len() == 1 => {
      match crate::functions::expr_to_bool(&refine_expr(
        &args[0], info, assumption,
      )) {
        Some(true) => Expr::Integer(1),
        Some(false) => Expr::Integer(0),
        None => expr.clone(),
      }
    }
    Expr::FunctionCall { name, args }
      if name == "If" && (args.len() == 2 || args.len() == 3) =>
    {
      match crate::functions::expr_to_bool(&refine_expr(
        &args[0], info, assumption,
      )) {
        Some(true) => refine_expr(&args[1], info, assumption),
        Some(false) => match args.get(2) {
          Some(otherwise) => refine_expr(otherwise, info, assumption),
          None => null_expr(),
        },
        None => expr.clone(),
      }
    }

    // Step-like functions of one argument resolve once the assumption fixes
    // the sign of that argument. The boundary matters: UnitStep[0] is 1 and
    // Ramp[0] is 0, while HeavisideTheta[0] stays indeterminate.
    Expr::FunctionCall { name, args }
      if matches!(name.as_str(), "UnitStep" | "Ramp" | "HeavisideTheta")
        && args.len() == 1 =>
    {
      let holds = |op: ComparisonOp| -> bool {
        let cmp = Expr::Comparison {
          operands: vec![args[0].clone(), Expr::Integer(0)],
          operators: vec![op],
        };
        check_comparison_under_assumption(&cmp, info, assumption)
          .or_else(|| check_algebraic_comparison(&cmp, info, assumption))
          == Some(true)
      };
      let refined = refine_expr(&args[0], info, assumption);
      match name.as_str() {
        "UnitStep" if holds(ComparisonOp::GreaterEqual) => Expr::Integer(1),
        "UnitStep" if holds(ComparisonOp::Less) => Expr::Integer(0),
        "Ramp" if holds(ComparisonOp::GreaterEqual) => refined,
        "Ramp" if holds(ComparisonOp::LessEqual) => Expr::Integer(0),
        "HeavisideTheta" if holds(ComparisonOp::Greater) => Expr::Integer(1),
        "HeavisideTheta" if holds(ComparisonOp::Less) => Expr::Integer(0),
        _ => expr.clone(),
      }
    }

    // Max[a, b] / Min[a, b] collapse when the assumption orders the arguments:
    // Refine[Max[a, b], a > b] -> a, Refine[Min[a, b], a < b] -> a, etc.
    Expr::FunctionCall { name, args }
      if (name == "Max" || name == "Min") && args.len() == 2 =>
    {
      // ordering: Some(1) if a >= b, Some(-1) if a <= b, None if unknown.
      match compare_operands(&args[0], &args[1], info)
        .or_else(|| implied_order(&args[0], &args[1], assumption))
      {
        Some(ord) => {
          // For Max the larger argument wins; for Min the smaller.
          let pick_first =
            (name == "Max" && ord >= 0) || (name == "Min" && ord <= 0);
          refine_expr(
            if pick_first { &args[0] } else { &args[1] },
            info,
            assumption,
          )
        }
        None => Expr::FunctionCall {
          name: name.clone(),
          args: args
            .iter()
            .map(|x| refine_expr(x, info, assumption))
            .collect(),
        },
      }
    }

    // (-1)^k → 1 (k even) or -1 (k odd) when k ∈ Integers with known parity.
    // e.g. Simplify[(-1)^(2 n), n ∈ Integers] = 1.
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      left,
      right,
    } if matches!(left.as_ref(), Expr::Integer(-1)) => {
      let refined_exp = refine_expr(right, info, assumption);
      if let Some(val) = neg_one_integer_power(&refined_exp, info) {
        return val;
      }
      pow2(Expr::Integer(-1), refined_exp)
    }
    Expr::FunctionCall { name, args }
      if name == "Power"
        && args.len() == 2
        && matches!(&args[0], Expr::Integer(-1)) =>
    {
      let refined_exp = refine_expr(&args[1], info, assumption);
      if let Some(val) = neg_one_integer_power(&refined_exp, info) {
        return val;
      }
      pow(Expr::Integer(-1), refined_exp)
    }

    // 0^k → 0 when the exponent is provably positive (Re[k] > 0).
    // e.g. Refine[0^(1 + n), n > 0] = 0, which lets Integrate[x^n, {x, 0, 1}]
    // under `n > 0` drop the lower-limit term. Matches wolframscript.
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      left,
      right,
    } if matches!(left.as_ref(), Expr::Integer(0)) => {
      let refined_exp = refine_expr(right, info, assumption);
      if is_known_positive(&refined_exp, info) {
        return Expr::Integer(0);
      }
      pow2(Expr::Integer(0), refined_exp)
    }
    Expr::FunctionCall { name, args }
      if name == "Power"
        && args.len() == 2
        && matches!(&args[0], Expr::Integer(0)) =>
    {
      let refined_exp = refine_expr(&args[1], info, assumption);
      if is_known_positive(&refined_exp, info) {
        return Expr::Integer(0);
      }
      pow(Expr::Integer(0), refined_exp)
    }

    // Abs[u]^n → u^n when n is a positive even integer and u is real.
    // For real u, |u|^2 = u^2 (and any even power). Odd powers stay |u|^n.
    // e.g. Simplify[Abs[x]^2, x ∈ Reals] = x^2, Abs[2 x]^2 = 4 x^2.
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      left,
      right,
    } if matches!(right.as_ref(), Expr::Integer(n) if *n > 0 && n % 2 == 0)
      && matches!(left.as_ref(),
        Expr::FunctionCall { name, args } if name == "Abs" && args.len() == 1) =>
    {
      if let (Expr::FunctionCall { args, .. }, Expr::Integer(n)) =
        (left.as_ref(), right.as_ref())
        && is_known_real(&args[0], info)
      {
        return refine_expr(
          &pow2(args[0].clone(), Expr::Integer(*n)),
          info,
          assumption,
        );
      }
      // Sign of the Abs argument is unknown: refine children only.
      pow2(
        refine_expr(left, info, assumption),
        refine_expr(right, info, assumption),
      )
    }

    // (var^n)^(1/m) → var^(n/m) when var >= 0 and n divisible by m
    // Also handles Sqrt[var^2] as special case (m=2, n=2)
    // For var < 0: only simplifies when n is even
    // For var ∈ Reals: (x^2)^(1/2) → Abs[x]
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      left: outer_base,
      right: outer_exp,
    } if extract_rational_1_over(outer_exp).is_some() => {
      let m = extract_rational_1_over(outer_exp).unwrap();
      // (E^a)^(1/m) → E^(a/m) for real a (E^a is then positive).
      let exp_power = match outer_base.as_ref() {
        Expr::BinaryOp {
          op: BinaryOperator::Power,
          left,
          right,
        } if matches!(left.as_ref(), Expr::Constant(c) | Expr::Identifier(c) if c == "E") => {
          Some(right.as_ref().clone())
        }
        Expr::FunctionCall { name, args }
          if name == "Power"
            && args.len() == 2
            && matches!(&args[0], Expr::Constant(c) | Expr::Identifier(c) if c == "E") =>
        {
          Some(args[1].clone())
        }
        _ => None,
      };
      if let Some(a) = exp_power
        && is_known_real(&a, info)
      {
        let reduced = crate::evaluator::evaluate_expr_to_expr(&pow(
          Expr::Constant("E".to_string()),
          times(vec![a, make_rational(1, m)]),
        ));
        if let Ok(r) = reduced {
          return r;
        }
      }
      if let Expr::BinaryOp {
        op: BinaryOperator::Power,
        left: base,
        right: exp,
      } = outer_base.as_ref()
        && let Expr::Integer(n) = exp.as_ref()
        && *n > 0
        && n % m == 0
        && let Expr::Identifier(var_name) = base.as_ref()
      {
        let reduced = n / m;
        if info.positive_vars.contains(var_name)
          || info.nonnegative_vars.contains(var_name)
        {
          return make_power_or_identity(base, reduced);
        }
        if (info.negative_vars.contains(var_name)
          || info.nonpositive_vars.contains(var_name))
          && n % 2 == 0
        {
          // x^n is non-negative when n is even, so (x^n)^(1/m) = |x|^(n/m),
          // and |x| = -x for x <= 0 (including 0).
          let abs_power = make_power_or_identity(base, reduced);
          // If reduced is even, (-x)^reduced = x^reduced
          if reduced % 2 == 0 {
            return abs_power;
          }
          return neg1(abs_power);
        }
        // For real vars with unknown sign and even n: (x^n)^(1/m) → Abs[x]^reduced
        if info.real_vars.contains(var_name) && n % 2 == 0 {
          if reduced == 1 {
            return call1("Abs", base.as_ref().clone());
          }
          return pow2(
            call1("Abs", base.as_ref().clone()),
            Expr::Integer(reduced),
          );
        }
      }
      // Handle product base: (x^2 * y^2 * ...)^(1/m) → refine each factor
      if let Some(result) = refine_product_root(outer_base, m, info, assumption)
      {
        return result;
      }
      // Recurse
      pow2(
        refine_expr(outer_base, info, assumption),
        refine_expr(outer_exp, info, assumption),
      )
    }

    // The magnitude, sign or argument of a sum or product whose sign the
    // assumptions imply as a whole: `Abs[x - y]` for `x < y`.
    Expr::FunctionCall { name, args }
      if matches!(name.as_str(), "Abs" | "Sign" | "Arg")
        && args.len() == 1
        && let Some(value) = by_implied_sign(
          name,
          &refine_expr(&args[0], info, assumption),
          assumption,
        ) =>
    {
      value
    }

    // Abs[var] → var when var > 0, -var when var < 0
    Expr::FunctionCall { name, args } if name == "Abs" && args.len() == 1 => {
      let refined_arg = refine_expr(&args[0], info, assumption);
      // Check if the refined argument is a product of known-sign variables
      if let Some(result) = simplify_abs_with_signs(&refined_arg, info) {
        return result;
      }
      if let Some(result) =
        pull_factors_of_known_sign("Abs", &refined_arg, info)
      {
        return result;
      }
      call1("Abs", refined_arg)
    }

    // Sign[expr] → 1 when expr > 0, -1 when expr < 0
    Expr::FunctionCall { name, args } if name == "Sign" && args.len() == 1 => {
      if let Expr::Identifier(var_name) = &args[0] {
        if info.positive_vars.contains(var_name) {
          return Expr::Integer(1);
        }
        if info.negative_vars.contains(var_name) {
          return Expr::Integer(-1);
        }
      }
      // Check if expression is provably positive (e.g., x^2 - xy + y^2 + 1 with x,y real)
      if is_provably_positive(&args[0], info) {
        return Expr::Integer(1);
      }
      let refined_arg = refine_expr(&args[0], info, assumption);
      if let Some(result) =
        pull_factors_of_known_sign("Sign", &refined_arg, info)
      {
        return result;
      }
      call1("Sign", refined_arg)
    }

    // Arg[var] → 0 when var >= 0, Pi when var < 0
    Expr::FunctionCall { name, args } if name == "Arg" && args.len() == 1 => {
      let refined_arg = refine_expr(&args[0], info, assumption);
      if let Expr::Identifier(var_name) = &refined_arg {
        if info.nonnegative_vars.contains(var_name) {
          return Expr::Integer(0);
        }
        if info.negative_vars.contains(var_name) {
          return const_expr("Pi");
        }
      }
      if let Some(result) =
        pull_factors_of_known_sign("Arg", &refined_arg, info)
      {
        return result;
      }
      call1("Arg", refined_arg)
    }

    // Re[expr] → simplify when all vars are real
    Expr::FunctionCall { name, args } if name == "Re" && args.len() == 1 => {
      if let Expr::Identifier(var_name) = &args[0]
        && info.real_vars.contains(var_name)
      {
        return args[0].clone();
      }
      // Re[a + b*I] with a, b ∈ Reals → a
      if let Some(real_part) = extract_real_part(&args[0], info) {
        return real_part;
      }
      let refined_arg = refine_expr(&args[0], info, assumption);
      // Try again after refining
      if let Some(real_part) = extract_real_part(&refined_arg, info) {
        return real_part;
      }
      if let Some(result) = pull_factors_of_known_sign("Re", &refined_arg, info)
      {
        return result;
      }
      call1("Re", refined_arg)
    }

    // Im[expr] → simplify when all vars are real
    Expr::FunctionCall { name, args } if name == "Im" && args.len() == 1 => {
      if let Expr::Identifier(var_name) = &args[0]
        && info.real_vars.contains(var_name)
      {
        return Expr::Integer(0);
      }
      // Im[a + b*I] with a, b ∈ Reals → b
      if let Some(imag_part) = extract_imag_part(&args[0], info) {
        return imag_part;
      }
      let refined_arg = refine_expr(&args[0], info, assumption);
      if let Some(imag_part) = extract_imag_part(&refined_arg, info) {
        return imag_part;
      }
      if let Some(result) = pull_factors_of_known_sign("Im", &refined_arg, info)
      {
        return result;
      }
      call1("Im", refined_arg)
    }

    // Floor[expr] → expr when expr is known integer
    Expr::FunctionCall { name, args } if name == "Floor" && args.len() == 1 => {
      if is_known_integer(&args[0], info) {
        let refined = refine_expr(&args[0], info, assumption);
        return refined;
      }
      // Check if we can determine bounds: Floor[x] with a < x <= b where a,b integers
      if let Some(val) = refine_floor_ceiling(&args[0], info, assumption, true)
      {
        return val;
      }
      let refined_arg = refine_expr(&args[0], info, assumption);
      if is_known_integer(&refined_arg, info) {
        return refined_arg;
      }
      call1("Floor", refined_arg)
    }

    // IntegerPart[x] truncates toward zero, so a range that stays on one
    // side of zero settles it: (0, 1) gives 0 and so does (-1, 0).
    Expr::FunctionCall { name, args }
      if name == "IntegerPart"
        && args.len() == 1
        && refine_integer_part(&args[0], info).is_some() =>
    {
      refine_integer_part(&args[0], info).unwrap_or_else(|| expr.clone())
    }

    // FractionalPart[x] is x minus its integer part.
    Expr::FunctionCall { name, args }
      if name == "FractionalPart"
        && args.len() == 1
        && refine_integer_part(&args[0], info).is_some() =>
    {
      match refine_integer_part(&args[0], info) {
        Some(Expr::Integer(0)) => args[0].clone(),
        Some(Expr::Integer(k)) => crate::evaluator::evaluate_expr_to_expr(
          &minus2(args[0].clone(), Expr::Integer(k)),
        )
        .unwrap_or_else(|_| expr.clone()),
        _ => expr.clone(),
      }
    }

    // Ceiling[expr] → expr when expr is known integer; or evaluate with bounds
    Expr::FunctionCall { name, args }
      if name == "Ceiling" && args.len() == 1 =>
    {
      if is_known_integer(&args[0], info) {
        let refined = refine_expr(&args[0], info, assumption);
        return refined;
      }
      if let Some(val) = refine_floor_ceiling(&args[0], info, assumption, false)
      {
        return val;
      }
      let refined_arg = refine_expr(&args[0], info, assumption);
      if is_known_integer(&refined_arg, info) {
        return refined_arg;
      }
      call1("Ceiling", refined_arg)
    }

    // Sin[k*Pi] → 0 when k ∈ Integers
    Expr::FunctionCall { name, args } if name == "Sin" && args.len() == 1 => {
      if is_integer_multiple_of_pi(&args[0], info) {
        return Expr::Integer(0);
      }
      let refined_arg = refine_expr(&args[0], info, assumption);
      call1("Sin", refined_arg)
    }

    // Cos[x + k*Pi] → (-1)^k * Cos[x] when k ∈ Integers
    Expr::FunctionCall { name, args } if name == "Cos" && args.len() == 1 => {
      if let Some((non_pi_part, k_expr)) = split_integer_pi_part(&args[0], info)
      {
        // (-1)^k, collapsed to ±1 when the parity of k is known.
        let sign = neg_one_integer_power(&k_expr, info)
          .unwrap_or_else(|| pow2(Expr::Integer(-1), k_expr));
        // Cos[x + k*Pi] = (-1)^k * Cos[x]; drop the Cos[0] = 1 factor.
        if matches!(&non_pi_part, Expr::Integer(0)) {
          return sign;
        }
        let cos_x = call1("Cos", non_pi_part);
        return times2(sign, cos_x);
      }
      let refined_arg = refine_expr(&args[0], info, assumption);
      call1("Cos", refined_arg)
    }

    // Tan[k*Pi] → 0 when k ∈ Integers
    Expr::FunctionCall { name, args } if name == "Tan" && args.len() == 1 => {
      if is_integer_multiple_of_pi(&args[0], info) {
        return Expr::Integer(0);
      }
      let refined_arg = refine_expr(&args[0], info, assumption);
      call1("Tan", refined_arg)
    }

    // Log[x] with x < 0 → I*Pi + Log[-x]
    // Log[x^p] with -1 < p < 1 → p*Log[x]
    Expr::FunctionCall { name, args } if name == "Log" && args.len() == 1 => {
      if let Some((base, exponent)) =
        crate::functions::symbolic_sums::as_power(&args[0])
        && exponent_keeps_branch(&exponent, assumption, -1.0)
      {
        return times2(
          exponent,
          call1("Log", refine_expr(&base, info, assumption)),
        );
      }
      if let Some(result) = refine_log(&args[0], info, assumption) {
        return result;
      }
      let refined_arg = refine_expr(&args[0], info, assumption);
      call1("Log", refined_arg)
    }

    // Conjugate[x] → x when x is known real.
    Expr::FunctionCall { name, args }
      if name == "Conjugate" && args.len() == 1 =>
    {
      let refined_arg = refine_expr(&args[0], info, assumption);
      if is_known_real(&refined_arg, info) {
        return refined_arg;
      }
      if let Some(result) =
        pull_factors_of_known_sign("Conjugate", &refined_arg, info)
      {
        return result;
      }
      call1("Conjugate", refined_arg)
    }

    // Sign predicates → True/False when the sign is pinned by assumptions.
    Expr::FunctionCall { name, args }
      if args.len() == 1
        && matches!(
          name.as_str(),
          "Positive" | "Negative" | "NonNegative" | "NonPositive"
        ) =>
    {
      let a = refine_expr(&args[0], info, assumption);
      let verdict = match name.as_str() {
        "Positive" if is_known_positive(&a, info) => Some(true),
        "Positive" if is_known_nonpositive(&a, info) => Some(false),
        "Negative" if is_known_negative_expr(&a, info) => Some(true),
        "Negative" if is_known_nonnegative(&a, info) => Some(false),
        "NonNegative" if is_known_nonnegative(&a, info) => Some(true),
        "NonNegative" if is_known_negative_expr(&a, info) => Some(false),
        "NonPositive" if is_known_nonpositive(&a, info) => Some(true),
        "NonPositive" if is_known_positive(&a, info) => Some(false),
        _ => None,
      };
      match verdict {
        Some(b) => bool_expr(b),
        None => call1(name.as_str(), a),
      }
    }

    // Element[expr, domain] → True/False under assumptions
    Expr::FunctionCall { name, args }
      if name == "Element" && args.len() == 2 =>
    {
      if let Some(result) = refine_element(&args[0], &args[1], info) {
        return result;
      }
      let refined_args: Vec<Expr> = args
        .iter()
        .map(|a| refine_expr(a, info, assumption))
        .collect();
      Expr::FunctionCall {
        name: name.clone(),
        args: refined_args.into(),
      }
    }

    // FractionalPart[a] under assumptions
    Expr::FunctionCall { name, args }
      if name == "FractionalPart" && args.len() == 1 =>
    {
      if let Some(result) = refine_fractional_part(&args[0], info, assumption) {
        return result;
      }
      let refined_arg = refine_expr(&args[0], info, assumption);
      call1("FractionalPart", refined_arg)
    }

    // Mod[a, m] under assumptions
    Expr::FunctionCall { name, args } if name == "Mod" && args.len() == 2 => {
      if let Some(result) = refine_mod(&args[0], &args[1], assumption) {
        return result;
      }
      let refined_args: Vec<Expr> = args
        .iter()
        .map(|a| refine_expr(a, info, assumption))
        .collect();
      Expr::FunctionCall {
        name: name.clone(),
        args: refined_args.into(),
      }
    }

    // ConditionalExpression[val, cond] → val if cond matches assumption
    Expr::FunctionCall { name, args }
      if name == "ConditionalExpression" && args.len() == 2 =>
    {
      let cond_str = expr_to_string(&args[1]);
      let assumption_str = expr_to_string(assumption);
      if cond_str == assumption_str {
        return refine_expr(&args[0], info, assumption);
      }
      let refined_args: Vec<Expr> = args
        .iter()
        .map(|a| refine_expr(a, info, assumption))
        .collect();
      // Cond may have refined to a literal True/False. Collapse:
      //   ConditionalExpression[v, True]  → v
      //   ConditionalExpression[v, False] → Undefined
      if let Some(Expr::Identifier(s)) = refined_args.get(1) {
        if s == "True" {
          return refined_args.into_iter().next().unwrap();
        }
        if s == "False" {
          return id_expr("Undefined");
        }
      }
      Expr::FunctionCall {
        name: name.clone(),
        args: refined_args.into(),
      }
    }

    // Times[...] as FunctionCall: check for a^p * b^p → (a*b)^p
    Expr::FunctionCall { name, args } if name == "Times" => {
      let refined: Vec<Expr> = args
        .iter()
        .map(|a| refine_expr(a, info, assumption))
        .collect();
      // c * Infinity with a definite-sign finite part → ±Infinity.
      if let Some(result) = try_resolve_infinity_product(&refined, info) {
        return result;
      }
      // Try pairwise combining of same-exponent powers with positive bases
      if refined.len() == 2
        && let Some(result) =
          try_combine_power_product(&refined[0], &refined[1], info)
      {
        return result;
      }
      Expr::FunctionCall {
        name: name.clone(),
        args: refined.into(),
      }
    }

    // Power[...] as FunctionCall: handle nested power simplification
    Expr::FunctionCall { name, args } if name == "Power" && args.len() == 2 => {
      if let Some(result) =
        try_simplify_nested_power(&args[0], &args[1], info, assumption)
      {
        return result;
      }
      Expr::FunctionCall {
        name: name.clone(),
        args: args
          .iter()
          .map(|a| refine_expr(a, info, assumption))
          .collect(),
      }
    }

    // Piecewise: refine the case conditions, then re-evaluate so a condition
    // that the assumption turned into True/False collapses the Piecewise
    // (e.g. Refine[Piecewise[{{x, x > 0}}], x > 0] -> x).
    Expr::FunctionCall { name, args } if name == "Piecewise" => {
      let refined = Expr::FunctionCall {
        name: name.clone(),
        args: args
          .iter()
          .map(|a| refine_expr(a, info, assumption))
          .collect(),
      };
      crate::evaluator::evaluate_expr_to_expr(&refined)
        .unwrap_or_else(|_| refined.clone())
    }

    // Recurse into function calls
    Expr::FunctionCall { name, args } => Expr::FunctionCall {
      name: name.clone(),
      args: args
        .iter()
        .map(|a| refine_expr(a, info, assumption))
        .collect(),
    },

    // Recurse into binary ops, with special handling for products and powers
    Expr::BinaryOp {
      op: BinaryOperator::Times,
      left,
      right,
    } => {
      let l = refine_expr(left, info, assumption);
      let r = refine_expr(right, info, assumption);
      // c * Infinity with a definite-sign finite part → ±Infinity.
      if let Some(result) =
        try_resolve_infinity_product(&[l.clone(), r.clone()], info)
      {
        return result;
      }
      // a^p * b^p with a > 0 && b > 0 → (a*b)^p
      if let Some(result) = try_combine_power_product(&l, &r, info) {
        return result;
      }
      times2(l, r)
    }

    Expr::BinaryOp {
      op: BinaryOperator::Power,
      left: outer_base,
      right: outer_exp,
    } => {
      // (a^b)^c with certain conditions on b
      if let Some(result) =
        try_simplify_nested_power(outer_base, outer_exp, info, assumption)
      {
        return result;
      }
      pow2(
        refine_expr(outer_base, info, assumption),
        refine_expr(outer_exp, info, assumption),
      )
    }

    Expr::BinaryOp { op, left, right } => binop(
      *op,
      refine_expr(left, info, assumption),
      refine_expr(right, info, assumption),
    ),

    // Recurse into unary ops
    Expr::UnaryOp { op, operand } => Expr::UnaryOp {
      op: *op,
      operand: Box::new(refine_expr(operand, info, assumption)),
    },

    // Recurse into lists
    Expr::List(items) => Expr::List(
      items
        .iter()
        .map(|i| refine_expr(i, info, assumption))
        .collect(),
    ),

    // Everything else: return as-is
    _ => expr.clone(),
  }
}

/// Extract m from Rational[1, m] (i.e. check if expr is 1/m for positive integer m).
fn extract_rational_1_over(expr: &Expr) -> Option<i128> {
  match expr {
    Expr::FunctionCall { name, args }
      if name == "Rational" && args.len() == 2 =>
    {
      if let (Expr::Integer(1), Expr::Integer(d)) = (&args[0], &args[1])
        && *d > 0
      {
        return Some(*d);
      }
      None
    }
    _ => None,
  }
}

/// A sum that factors into a perfect power or product, such as
/// 1 + 4 x + 6 x^2 + 4 x^3 + x^4 = (1 + x)^4, under a fractional power is
/// rooted factor by factor: Sqrt[1 + 4 x + ... + x^4] → (1 + x)^2 for x > 0.
/// Only returned when the factoring clears the root.
fn refine_sum_root(
  expr: &Expr,
  info: &AssumptionInfo,
  assumption: &Expr,
) -> Option<Expr> {
  let (base, exp) = match expr {
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      left,
      right,
    } => (left.as_ref(), right.as_ref()),
    Expr::FunctionCall { name, args } if name == "Power" && args.len() == 2 => {
      (&args[0], &args[1])
    }
    _ => return None,
  };
  if rational_parts_of(exp).is_none_or(|(_, d)| d <= 1) {
    return None;
  }
  let is_sum = matches!(
    base,
    Expr::BinaryOp {
      op: BinaryOperator::Plus | BinaryOperator::Minus,
      ..
    }
  ) || matches!(base, Expr::FunctionCall { name, .. } if name == "Plus");
  if !is_sum {
    return None;
  }
  let factored = super::factor::factor_ast(std::slice::from_ref(base)).ok()?;
  let still_sum = matches!(
    &factored,
    Expr::BinaryOp {
      op: BinaryOperator::Plus | BinaryOperator::Minus,
      ..
    }
  ) || matches!(&factored, Expr::FunctionCall { name, .. } if name == "Plus");
  if still_sum || expr_to_string(&factored) == expr_to_string(base) {
    return None;
  }
  let rooted = refine_expr(&pow2(factored, exp.clone()), info, assumption);
  (!has_root(&rooted)).then_some(rooted)
}

/// Whether `expr` still holds a `Sqrt` or a fractional power.
fn has_root(expr: &Expr) -> bool {
  match expr {
    Expr::BinaryOp { op, left, right } => {
      (matches!(op, BinaryOperator::Power)
        && rational_parts_of(right).is_some_and(|(_, d)| d > 1))
        || has_root(left)
        || has_root(right)
    }
    Expr::UnaryOp { operand, .. } => has_root(operand),
    Expr::FunctionCall { name, args } => {
      name == "Sqrt"
        || (name == "Power"
          && args.len() == 2
          && rational_parts_of(&args[1]).is_some_and(|(_, d)| d > 1))
        || args.iter().any(has_root)
    }
    _ => false,
  }
}

/// (b^n)^(p/q) → b^(n p/q) for a provably positive base b and an integer
/// n p/q: the real power law holds for every positive base, so
/// ((1 + x)^4)^(-1/2) → (1 + x)^(-2) for x > 0.
/// (E^u)^r → E^(u r) for a real u and a rational r: E^u is then positive,
/// so Sqrt[E^(-t/5)] is E^(-t/10) for real t.
fn refine_power_of_exp(expr: &Expr, info: &AssumptionInfo) -> Option<Expr> {
  let parts = |e: &Expr| -> Option<(Expr, Expr)> {
    match e {
      Expr::BinaryOp {
        op: BinaryOperator::Power,
        left,
        right,
      } => Some((left.as_ref().clone(), right.as_ref().clone())),
      Expr::FunctionCall { name, args }
        if name == "Power" && args.len() == 2 =>
      {
        Some((args[0].clone(), args[1].clone()))
      }
      _ => None,
    }
  };
  let (outer_base, outer_exp) = parts(expr)?;
  rational_parts_of(&outer_exp)?;
  let (base, inner_exp) = parts(&outer_base)?;
  if !matches!(&base, Expr::Constant(e) | Expr::Identifier(e) if e == "E")
    || !is_real_under_assumptions(&inner_exp, info)
  {
    return None;
  }
  crate::evaluator::evaluate_expr_to_expr(&pow2(
    base,
    times2(inner_exp, outer_exp),
  ))
  .ok()
}

fn refine_positive_base_root(
  expr: &Expr,
  info: &AssumptionInfo,
) -> Option<Expr> {
  let (outer_base, outer_exp) = match expr {
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      left,
      right,
    } => (left.as_ref(), right.as_ref()),
    Expr::FunctionCall { name, args } if name == "Power" && args.len() == 2 => {
      (&args[0], &args[1])
    }
    _ => return None,
  };
  let (p, q) = rational_parts_of(outer_exp).filter(|&(_, q)| q > 1)?;
  let (base, n) = match outer_base {
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      left,
      right,
    } => match right.as_ref() {
      Expr::Integer(n) => (left.as_ref(), *n),
      _ => return None,
    },
    _ => return None,
  };
  let product = n.checked_mul(p)?;
  if product == 0 || product % q != 0 {
    return None;
  }
  let m = product / q;
  let rooted = if is_positive_under_assumptions(base, info) {
    make_power_or_identity(base, m)
  } else if n % 2 == 0 && is_real_under_assumptions(base, info) {
    // An even power of a real base is |b|^n, so the root is |b|^m — and
    // just b^m for an even m: Sqrt[(1 + x)^4] is (1 + x)^2 for real x.
    if m % 2 == 0 {
      make_power_or_identity(base, m)
    } else {
      let abs = simplify_abs_with_signs(base, info)
        .unwrap_or_else(|| call1("Abs", base.clone()));
      make_power_or_identity(&abs, m)
    }
  } else {
    return None;
  };
  Some(crate::evaluator::evaluate_expr_to_expr(&rooted).unwrap_or(rooted))
}

/// Whether `expr` is real under the assumptions: a polynomial with real
/// coefficients in variables assumed real (or bounded, or integer).
fn is_real_under_assumptions(expr: &Expr, info: &AssumptionInfo) -> bool {
  match expr {
    Expr::Integer(_) | Expr::BigInteger(_) | Expr::Real(_) => true,
    Expr::Identifier(name) => {
      info.real_vars.contains(name) || info.integer_vars.contains(name)
    }
    Expr::FunctionCall { name, args } if name == "Rational" => args.len() == 2,
    Expr::FunctionCall { name, args } if name == "Plus" || name == "Times" => {
      args.iter().all(|a| is_real_under_assumptions(a, info))
    }
    Expr::FunctionCall { name, args } if name == "Power" && args.len() == 2 => {
      matches!(args[1], Expr::Integer(_))
        && is_real_under_assumptions(&args[0], info)
    }
    Expr::BinaryOp {
      op: BinaryOperator::Plus | BinaryOperator::Minus | BinaryOperator::Times,
      left,
      right,
    } => {
      is_real_under_assumptions(left, info)
        && is_real_under_assumptions(right, info)
    }
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      left,
      right,
    } => {
      matches!(right.as_ref(), Expr::Integer(_))
        && is_real_under_assumptions(left, info)
    }
    Expr::UnaryOp {
      op: UnaryOperator::Minus,
      operand,
    } => is_real_under_assumptions(operand, info),
    _ => false,
  }
}

/// Abs[u]^n → u^n for an even n and a real u.
/// The parity of e under the assumptions: Some(true) when e is even (an
/// even integer, or assumed `Mod[e, 2] == 0`), Some(false) when odd.
fn parity_under_assumptions(e: &Expr, info: &AssumptionInfo) -> Option<bool> {
  if let Expr::Integer(n) = e {
    return Some(n % 2 == 0);
  }
  info.raw_assumptions.iter().find_map(|a| match a {
    Expr::Comparison {
      operands,
      operators,
    } if operands.len() == 2 && operators[0] == ComparisonOp::Equal => {
      let residue = |m: &Expr, r: &Expr| match (m, r) {
        (Expr::FunctionCall { name, args }, Expr::Integer(r))
          if name == "Mod"
            && args.len() == 2
            && matches!(args[1], Expr::Integer(2))
            && crate::syntax::expr_to_string(&args[0])
              == crate::syntax::expr_to_string(e)
            && (*r == 0 || *r == 1) =>
        {
          Some(*r == 0)
        }
        _ => None,
      };
      residue(&operands[0], &operands[1])
        .or_else(|| residue(&operands[1], &operands[0]))
    }
    _ => None,
  })
}

/// s^m for a sign s = ±1 (after refinement, e.g. Cos[k Pi] → (-1)^k for an
/// integer k) and an exponent m of known parity: an even m gives 1, and an
/// odd power of -1 is -1.
fn refine_power_of_sign(
  expr: &Expr,
  info: &AssumptionInfo,
  assumption: &Expr,
) -> Option<Expr> {
  let (base, exp) = match expr {
    Expr::FunctionCall { name, args } if name == "Power" && args.len() == 2 => {
      (&args[0], &args[1])
    }
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      left,
      right,
    } => (left.as_ref(), right.as_ref()),
    _ => return None,
  };
  if matches!(exp, Expr::Integer(_)) {
    return None;
  }
  let even = parity_under_assumptions(exp, info)?;
  let base = refine_expr(base, info, assumption);
  let is_sign = match &base {
    Expr::Integer(1 | -1) => true,
    Expr::FunctionCall { name, args } if name == "Power" && args.len() == 2 => {
      matches!(args[0], Expr::Integer(-1))
        && (matches!(args[1], Expr::Integer(_))
          || matches!(&args[1], Expr::Identifier(k) if info.integer_vars.contains(k))
          || parity_under_assumptions(&args[1], info).is_some())
    }
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      left,
      right,
    } => {
      matches!(left.as_ref(), Expr::Integer(-1))
        && (matches!(right.as_ref(), Expr::Identifier(k) if info.integer_vars.contains(k))
          || parity_under_assumptions(right, info).is_some())
    }
    _ => false,
  };
  if !is_sign {
    return None;
  }
  if even {
    Some(Expr::Integer(1))
  } else {
    // An odd power of -1 is -1; of (-1)^k it stays (-1)^k with k unknown.
    matches!(base, Expr::Integer(-1)).then_some(Expr::Integer(-1))
  }
}

fn refine_even_power_of_abs(
  expr: &Expr,
  info: &AssumptionInfo,
) -> Option<Expr> {
  let (base, exp) = match expr {
    Expr::FunctionCall { name, args } if name == "Power" && args.len() == 2 => {
      (&args[0], &args[1])
    }
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      left,
      right,
    } => (left.as_ref(), right.as_ref()),
    _ => return None,
  };
  let Expr::Integer(n) = exp else { return None };
  let Expr::FunctionCall { name, args } = base else {
    return None;
  };
  if name != "Abs" || args.len() != 1 || n % 2 != 0 {
    return None;
  }
  if !is_real_under_assumptions(&args[0], info) {
    return None;
  }
  let power = pow2(args[0].clone(), Expr::Integer(*n));
  Some(crate::evaluator::evaluate_expr_to_expr(&power).unwrap_or(power))
}

/// B^(-r) → 1/(B^r refined) for a negative rational exponent, so the
/// positive-exponent root rules apply to a reciprocal root as well:
/// (k^4 x)^(-1/4) → 1/(k x^(1/4)) for k, x > 0.
fn refine_reciprocal_root(
  expr: &Expr,
  info: &AssumptionInfo,
  assumption: &Expr,
) -> Option<Expr> {
  let (base, exp) = match expr {
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      left,
      right,
    } => (left.as_ref(), right.as_ref()),
    Expr::FunctionCall { name, args } if name == "Power" && args.len() == 2 => {
      (&args[0], &args[1])
    }
    _ => return None,
  };
  let (p, q) = rational_parts_of(exp).filter(|&(p, q)| p < 0 && q > 1)?;
  let positive = call("Rational", vec![Expr::Integer(-p), Expr::Integer(q)]);
  let root = pow2(base.clone(), positive);
  let refined = refine_expr(&root, info, assumption);
  if expr_to_string(&refined) == expr_to_string(&root) {
    return None;
  }
  let reciprocal =
    crate::evaluator::evaluate_expr_to_expr(&pow2(refined, Expr::Integer(-1)))
      .ok()?;
  // Only when it is no longer by wolframscript's measure: (k^4 x)^(-1/4)
  // (count 10) stays, as 1/(k x^(1/4)) counts 11.
  (wl_simplify_count(&reciprocal) <= wl_simplify_count(expr))
    .then_some(reciprocal)
}

/// An exponent written as a ratio of two integers, `(numerator, denominator)`.
fn rational_parts_of(exp: &Expr) -> Option<(i128, i128)> {
  match exp {
    Expr::FunctionCall { name, args }
      if name == "Rational" && args.len() == 2 =>
    {
      match (&args[0], &args[1]) {
        (Expr::Integer(n), Expr::Integer(d)) => Some((*n, *d)),
        _ => None,
      }
    }
    _ => None,
  }
}

/// Build Power[base, exp] or just base if exp == 1.
fn make_power_or_identity(base: &Expr, exp: i128) -> Expr {
  if exp == 1 {
    base.clone()
  } else {
    pow2(base.clone(), Expr::Integer(exp))
  }
}

/// `head[product]` with the factors the assumptions know enough about taken
/// out: `Abs[a x]` is `x Abs[a]` for a positive `x`, `Sign[a x]` is
/// `Sign[a]`, and `Re[a x]` is `x Re[a]` for a real one. `None` when no factor
/// (or every one) is known.
/// Whether the assumptions put `a` above (1) or below (-1) `b`.
fn implied_order(
  a: &Expr,
  b: &Expr,
  assumption: &Expr,
) -> Option<std::primitive::i32> {
  let mut signs = crate::functions::assumed_sign::AssumedSigns::default();
  signs.assume(assumption);
  if signs.is_empty() {
    return None;
  }
  let difference =
    crate::evaluator::evaluate_expr_to_expr(&minus2(a.clone(), b.clone()))
      .ok()?;
  signs.sign(&difference).map(std::primitive::i32::from)
}

/// `Abs`, `Sign` or `Arg` of `e` where the assumptions imply its sign.
fn by_implied_sign(head: &str, e: &Expr, assumption: &Expr) -> Option<Expr> {
  if matches!(e, Expr::Identifier(_))
    || crate::functions::predicate_ast::is_numeric_q(e)
  {
    return None;
  }
  let mut signs = crate::functions::assumed_sign::AssumedSigns::default();
  signs.assume(assumption);
  if signs.is_empty() {
    return None;
  }
  let sign = signs.sign(e);
  let evaluated = |e: Expr| crate::evaluator::evaluate_expr_to_expr(&e).ok();
  match (head, sign) {
    ("Abs", Some(-1)) => evaluated(call1("Expand", neg(e.clone()))),
    ("Abs", _) => signs.is_nonnegative(e).then(|| e.clone()),
    ("Sign", Some(sign)) => Some(Expr::Integer(i128::from(sign))),
    ("Arg", Some(-1)) => Some(const_expr("Pi")),
    ("Arg", _) => signs.is_nonnegative(e).then_some(Expr::Integer(0)),
    _ => None,
  }
}

fn pull_factors_of_known_sign(
  head: &str,
  product: &Expr,
  info: &AssumptionInfo,
) -> Option<Expr> {
  let factors = collect_multiplicative_factors(product);
  if factors.len() < 2 {
    return None;
  }
  let mut outside: Vec<Expr> = Vec::new();
  let mut inside: Vec<Expr> = Vec::new();
  let mut pulled = false;
  for factor in factors {
    let taken = match head {
      "Abs" => abs_of_known_sign(&factor, info),
      "Sign" | "Arg" => {
        if is_known_positive(&factor, info) {
          Some(Expr::Integer(1))
        } else if is_known_negative_expr(&factor, info) {
          // The argument keeps the sign, `Arg[-a]`.
          if head == "Arg" {
            inside.push(Expr::Integer(-1));
            Some(Expr::Integer(1))
          } else {
            Some(Expr::Integer(-1))
          }
        } else {
          None
        }
      }
      _ => is_known_real(&factor, info).then(|| factor.clone()),
    };
    match taken {
      Some(value) => {
        pulled = true;
        outside.push(value);
      }
      None => inside.push(factor),
    }
  }
  let known = |e: &Expr| matches!(e, Expr::Integer(_));
  if !pulled || inside.iter().all(known) {
    return None;
  }
  let inner =
    crate::evaluator::evaluate_function_call_ast(head, &[eval_times(inside)?])
      .ok()?;
  outside.push(inner);
  eval_times(outside)
}

/// The evaluated product of `factors`.
fn eval_times(factors: Vec<Expr>) -> Option<Expr> {
  crate::evaluator::evaluate_expr_to_expr(&times(factors)).ok()
}

/// Try to simplify Abs[expr] when we know the signs of variables.
/// Returns Some(simplified) if possible, None otherwise.
fn simplify_abs_with_signs(expr: &Expr, info: &AssumptionInfo) -> Option<Expr> {
  match expr {
    // Only the nonnegative case: wolframscript's Simplify keeps
    // `Abs[Sin[u]]` over an interval where it is `-Sin[u]`.
    Expr::FunctionCall { name, .. }
      if matches!(name.as_str(), "Sin" | "Cos")
        && get_sign(expr, info) == Some(1) =>
    {
      Some(expr.clone())
    }
    Expr::Identifier(name) => {
      if info.positive_vars.contains(name)
        || info.nonnegative_vars.contains(name)
      {
        Some(expr.clone())
      } else if info.negative_vars.contains(name)
        || info.nonpositive_vars.contains(name)
      {
        // Abs[x] = -x for x <= 0 (and at x = 0, -0 = 0).
        Some(neg1(expr.clone()))
      } else {
        None
      }
    }
    // A sum whose terms all have one sign.
    Expr::FunctionCall { name, .. } if name == "Plus" => {
      match get_sign(expr, info)? {
        s if s >= 0 => Some(expr.clone()),
        _ => Some(neg1(expr.clone())),
      }
    }
    // For products: Abs[a * b] = Abs[a] * Abs[b], then simplify each
    Expr::BinaryOp {
      op: BinaryOperator::Times,
      left,
      right,
    } => {
      let left_sign = get_sign(left, info);
      let right_sign = get_sign(right, info);
      match (left_sign, right_sign) {
        (Some(_), Some(_)) => {
          // We know both signs, compute sign of product
          let left_abs = abs_of_known_sign(left, info)?;
          let right_abs = abs_of_known_sign(right, info)?;
          // Only simplify when the product's own sign is known; |a b| is
          // |a| |b| either way.
          get_sign(expr, info)?;
          Some(times2(left_abs, right_abs))
        }
        _ => None,
      }
    }
    // Times as FunctionCall
    Expr::FunctionCall { name, args } if name == "Times" && args.len() >= 2 => {
      // Check if all factors have known sign
      let mut all_known = true;
      for arg in args {
        if get_sign(arg, info).is_none() {
          all_known = false;
          break;
        }
      }
      if all_known {
        let abs_factors: Vec<Expr> = args
          .iter()
          .filter_map(|a| abs_of_known_sign(a, info))
          .collect();
        if abs_factors.len() == args.len() {
          if abs_factors.len() == 1 {
            return Some(abs_factors.into_iter().next().unwrap());
          }
          return Some(times(abs_factors));
        }
      }
      None
    }
    _ => None,
  }
}

/// The numeric interval the assumptions confine the variable `var` to
/// (`0 <= u <= Pi`, `u > 1 && u < 2`); infinite ends where none is known.
fn variable_interval(var: &str, info: &AssumptionInfo) -> (f64, f64) {
  let (mut lo, mut hi) = (f64::NEG_INFINITY, f64::INFINITY);
  for assumption in &info.raw_assumptions {
    let Expr::Comparison {
      operands,
      operators,
    } = assumption
    else {
      continue;
    };
    for (i, op) in operators.iter().enumerate() {
      let (left, right) = (&operands[i], &operands[i + 1]);
      let is_var = |e: &Expr| matches!(e, Expr::Identifier(n) if n == var);
      // Normalize to `small <= big`.
      let (small, big) = match op {
        ComparisonOp::Less | ComparisonOp::LessEqual => (left, right),
        ComparisonOp::Greater | ComparisonOp::GreaterEqual => (right, left),
        _ => continue,
      };
      if is_var(small)
        && let Some(b) = try_eval_to_f64(big)
      {
        hi = hi.min(b);
      }
      if is_var(big)
        && let Some(b) = try_eval_to_f64(small)
      {
        lo = lo.max(b);
      }
    }
  }
  (lo, hi)
}

/// The sign `Sin` or `Cos` of an argument linear in one bounded variable
/// keeps over the variable's interval: 1 when it is never negative there,
/// -1 when it is never positive, None when the interval crosses a zero.
fn trig_sign_on_interval(
  name: &str,
  arg: &Expr,
  info: &AssumptionInfo,
) -> Option<i8> {
  let mut vars = std::collections::HashSet::new();
  collect_variables(arg, &mut vars);
  let vars: Vec<String> = vars.into_iter().collect();
  let [var] = vars.as_slice() else {
    return None;
  };
  let (a, b) = super::apart::extract_linear_coeffs(arg, var)?;
  let (a, b) = (try_eval_to_f64(&a)?, try_eval_to_f64(&b)?);
  let (lo, hi) = variable_interval(var, info);
  let (mut p, mut q) = (a * lo + b, a * hi + b);
  if p > q {
    std::mem::swap(&mut p, &mut q);
  }
  // Cos[x] == Sin[x + Pi/2].
  if name == "Cos" {
    p += std::f64::consts::FRAC_PI_2;
    q += std::f64::consts::FRAC_PI_2;
  }
  if !(p.is_finite() && q.is_finite()) {
    return None;
  }
  let pi = std::f64::consts::PI;
  let k = (p / pi + 1e-12).floor();
  if q > (k + 1.0) * pi * (1.0 + 1e-12) + 1e-12 {
    return None;
  }
  Some(if k.rem_euclid(2.0) == 0.0 { 1 } else { -1 })
}

/// Get the sign of an expression: Some(1) for positive, Some(-1) for negative, None if unknown.
fn get_sign(expr: &Expr, info: &AssumptionInfo) -> Option<i8> {
  match expr {
    Expr::FunctionCall { name, args }
      if matches!(name.as_str(), "Sin" | "Cos") && args.len() == 1 =>
    {
      trig_sign_on_interval(name, &args[0], info)
    }
    Expr::Identifier(name) => {
      // Non-negative counts as positive for Abs simplification.
      if info.positive_vars.contains(name)
        || info.nonnegative_vars.contains(name)
      {
        Some(1)
      } else if info.negative_vars.contains(name) {
        Some(-1)
      } else {
        None
      }
    }
    Expr::Integer(n) => {
      if *n > 0 {
        Some(1)
      } else if *n < 0 {
        Some(-1)
      } else {
        Some(0)
      }
    }
    // A sum of terms of one sign has that sign.
    Expr::FunctionCall { name, args } if name == "Plus" && !args.is_empty() => {
      let signs: Option<Vec<i8>> =
        args.iter().map(|a| get_sign(a, info)).collect();
      let signs = signs?;
      if signs.iter().all(|&s| s >= 0) {
        Some(i8::from(signs.iter().any(|&s| s > 0)))
      } else if signs.iter().all(|&s| s <= 0) {
        Some(-1)
      } else {
        None
      }
    }
    Expr::BinaryOp {
      op: BinaryOperator::Plus,
      left,
      right,
    } => get_sign(
      &Expr::FunctionCall {
        name: "Plus".to_string(),
        args: vec![left.as_ref().clone(), right.as_ref().clone()].into(),
      },
      info,
    ),
    // An even power of a real is non-negative (counted as positive here);
    // otherwise the base's sign to the power.
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      left,
      right,
    } if matches!(right.as_ref(), Expr::Integer(_)) => {
      let Expr::Integer(n) = right.as_ref() else {
        return None;
      };
      if n % 2 == 0 && is_known_real(left, info) {
        return Some(1);
      }
      let bs = get_sign(left, info)?;
      Some(if n % 2 == 0 { bs * bs } else { bs })
    }
    // A positive base stays positive under a real exponent.
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      left,
      right,
    } if get_sign(left, info) == Some(1) && is_known_real(right, info) => {
      Some(1)
    }
    Expr::FunctionCall { name, args } if name == "Times" => {
      let mut result: i8 = 1;
      for a in args {
        result *= get_sign(a, info)?;
      }
      Some(result)
    }
    Expr::FunctionCall { name, args } if name == "Power" && args.len() == 2 => {
      get_sign(&pow2(args[0].clone(), args[1].clone()), info)
    }
    Expr::BinaryOp {
      op: BinaryOperator::Times,
      left,
      right,
    } => {
      let ls = get_sign(left, info)?;
      let rs = get_sign(right, info)?;
      Some(ls * rs)
    }
    _ => None,
  }
}

/// Get the absolute value of an expression with known sign.
fn abs_of_known_sign(expr: &Expr, info: &AssumptionInfo) -> Option<Expr> {
  let sign = get_sign(expr, info)?;
  if sign >= 0 {
    Some(expr.clone())
  } else {
    Some(neg1(expr.clone()))
  }
}

/// Refine (product)^(1/m) by splitting into individual factors.
/// E.g., (x^2 * y^2)^(1/2) with x >= 0, y < 0 → x * (-y) = -(x*y)
fn refine_product_root(
  base: &Expr,
  m: i128,
  info: &AssumptionInfo,
  assumption: &Expr,
) -> Option<Expr> {
  let factors = collect_multiplicative_factors(base);
  if factors.len() < 2 {
    return None;
  }

  // Check if each factor is of the form var^n where n is divisible by m
  // and the variable has known sign
  let mut refined_factors = Vec::new();
  let mut all_simplified = true;
  let mut any_simplified = false;

  for factor in &factors {
    // Try to refine (factor)^(1/m)
    let root_expr = pow2(
      factor.clone(),
      call("Rational", vec![Expr::Integer(1), Expr::Integer(m)]),
    );
    let refined = refine_expr(&root_expr, info, assumption);
    // Check if it actually simplified (different from input)
    if expr_to_string(&refined) == expr_to_string(&root_expr) {
      // A positive factor can stay under its own root: (a b)^(1/m) =
      // a^(1/m) b^(1/m) holds whenever both are positive.
      if is_positive_under_assumptions(factor, info) {
        refined_factors.push(refined);
        continue;
      }
      all_simplified = false;
      break;
    }
    any_simplified = true;
    refined_factors.push(refined);
  }

  if all_simplified && any_simplified && !refined_factors.is_empty() {
    let product = build_product(refined_factors);
    // Evaluate to canonical form
    if let Ok(evaled) = crate::evaluator::evaluate_expr_to_expr(&product) {
      return Some(evaled);
    }
    return Some(product);
  }
  None
}

// ─── Refine helper functions ────────────────────────────────────────

/// Check if an expression is known to be an integer under assumptions.
/// Handles: integer vars, integer constants, sums/products of integers, powers.
fn is_known_integer(expr: &Expr, info: &AssumptionInfo) -> bool {
  match expr {
    Expr::Integer(_) | Expr::BigInteger(_) => true,
    Expr::Identifier(name) => info.integer_vars.contains(name),
    Expr::BinaryOp {
      op: BinaryOperator::Plus | BinaryOperator::Minus | BinaryOperator::Times,
      left,
      right,
    } => is_known_integer(left, info) && is_known_integer(right, info),
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      left,
      right,
    } => {
      // integer^positive_integer = integer
      is_known_integer(left, info)
        && (is_known_positive(right, info) && is_known_integer(right, info))
    }
    Expr::UnaryOp {
      op: UnaryOperator::Minus,
      operand,
    } => is_known_integer(operand, info),
    Expr::FunctionCall { name, args }
      if (name == "Plus" || name == "Times") && !args.is_empty() =>
    {
      args.iter().all(|a| is_known_integer(a, info))
    }
    Expr::FunctionCall { name, args } if name == "Power" && args.len() == 2 => {
      is_known_integer(&args[0], info)
        && is_known_positive(&args[1], info)
        && is_known_integer(&args[1], info)
    }
    Expr::FunctionCall { name, args }
      if (name == "Floor" || name == "Ceiling") && args.len() == 1 =>
    {
      is_known_real(&args[0], info)
    }
    _ => false,
  }
}

/// Check if an expression is known to be real under assumptions.
fn is_known_real(expr: &Expr, info: &AssumptionInfo) -> bool {
  match expr {
    Expr::Integer(_) | Expr::BigInteger(_) | Expr::Real(_) => true,
    Expr::Constant(c) => matches!(c.as_str(), "Pi" | "E" | "EulerGamma"),
    Expr::Identifier(name) => info.real_vars.contains(name),
    Expr::BinaryOp {
      op: BinaryOperator::Plus | BinaryOperator::Minus | BinaryOperator::Times,
      left,
      right,
    } => is_known_real(left, info) && is_known_real(right, info),
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      left,
      right,
    } => {
      // a^n with a > 0 and n real, or a real and n integer
      if is_known_real(left, info) && is_known_integer(right, info) {
        return true;
      }
      if is_known_positive(left, info) && is_known_real(right, info) {
        return true;
      }
      false
    }
    Expr::BinaryOp {
      op: BinaryOperator::Divide,
      left,
      right,
    } => is_known_real(left, info) && is_known_real(right, info),
    Expr::UnaryOp {
      op: UnaryOperator::Minus,
      operand,
    } => is_known_real(operand, info),
    Expr::FunctionCall { name, args } => match name.as_str() {
      "Rational" if args.len() == 2 => true,
      "Plus" | "Times" => args.iter().all(|a| is_known_real(a, info)),
      "Power" if args.len() == 2 => {
        if is_known_real(&args[0], info) && is_known_integer(&args[1], info) {
          return true;
        }
        if is_known_positive(&args[0], info) && is_known_real(&args[1], info) {
          return true;
        }
        false
      }
      "Floor" | "Ceiling" if args.len() == 1 => is_known_real(&args[0], info),
      "Abs" | "Sign" if args.len() == 1 => is_known_real(&args[0], info),
      "Sqrt" if args.len() == 1 => {
        is_known_real(&args[0], info) && is_known_nonnegative(&args[0], info)
      }
      "Log" if args.len() == 1 => is_known_positive(&args[0], info),
      "Gamma" if args.len() == 1 => is_known_positive(&args[0], info),
      "Sin" | "Cos" | "Tan" | "Exp" if args.len() == 1 => {
        is_known_real(&args[0], info)
      }
      _ => false,
    },
    _ => false,
  }
}

/// Check if expression is known to be positive.
fn is_known_positive(expr: &Expr, info: &AssumptionInfo) -> bool {
  match expr {
    Expr::Integer(n) => *n > 0,
    Expr::Identifier(name) => info.positive_vars.contains(name),
    Expr::Constant(c) => matches!(c.as_str(), "Pi" | "E" | "EulerGamma"),
    Expr::FunctionCall { name, args }
      if name == "Rational" && args.len() == 2 =>
    {
      is_positive_constant(expr)
    }
    Expr::FunctionCall { name, args } if name == "Gamma" && args.len() == 1 => {
      is_known_positive(&args[0], info)
    }
    Expr::BinaryOp {
      op: BinaryOperator::Plus,
      left,
      right,
    } => {
      // pos + nonneg = pos, nonneg + pos = pos
      (is_known_positive(left, info) && is_known_nonnegative(right, info))
        || (is_known_nonnegative(left, info) && is_known_positive(right, info))
    }
    Expr::BinaryOp {
      op: BinaryOperator::Times,
      left,
      right,
    } => {
      (is_known_positive(left, info) && is_known_positive(right, info))
        || (is_known_negative_expr(left, info)
          && is_known_negative_expr(right, info))
    }
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      left,
      right,
    } => {
      // positive^anything_real = positive
      is_known_positive(left, info) && is_known_real(right, info)
    }
    Expr::FunctionCall { name, args } if name == "Plus" && !args.is_empty() => {
      // At least one positive, rest nonneg
      let mut has_positive = false;
      for a in args {
        if is_known_positive(a, info) {
          has_positive = true;
        } else if !is_known_nonnegative(a, info) {
          return false;
        }
      }
      has_positive
    }
    Expr::FunctionCall { name, args }
      if name == "Times" && !args.is_empty() =>
    {
      // All positive, or even number of negatives
      args.iter().all(|a| is_known_positive(a, info))
    }
    _ => false,
  }
}

fn is_known_negative_expr(expr: &Expr, info: &AssumptionInfo) -> bool {
  match expr {
    Expr::Integer(n) => *n < 0,
    Expr::Real(f) => *f < 0.0,
    Expr::Identifier(name) => info.negative_vars.contains(name),
    Expr::FunctionCall { name, args }
      if name == "Rational" && args.len() == 2 =>
    {
      is_negative_constant(expr)
    }
    // -e is negative when e is positive.
    Expr::UnaryOp {
      op: UnaryOperator::Minus,
      operand,
    } => is_known_positive(operand, info),
    // A product of a positive and a negative factor.
    Expr::BinaryOp {
      op: BinaryOperator::Times,
      left,
      right,
    } => {
      (is_known_positive(left, info) && is_known_negative_expr(right, info))
        || (is_known_negative_expr(left, info)
          && is_known_positive(right, info))
    }
    Expr::FunctionCall { name, args } if name == "Times" && args.len() == 2 => {
      (is_known_positive(&args[0], info)
        && is_known_negative_expr(&args[1], info))
        || (is_known_negative_expr(&args[0], info)
          && is_known_positive(&args[1], info))
    }
    _ => false,
  }
}

/// The sign of a real infinite factor, `None` for any other expression.
fn infinity_direction(expr: &Expr) -> Option<i64> {
  match crate::functions::math_ast::infinity_direction(expr)?? {
    Expr::Integer(1) => Some(1),
    Expr::Integer(-1) => Some(-1),
    _ => None,
  }
}

/// Build the signed real infinity: `sign >= 0` → `Infinity`, else
/// `DirectedInfinity[-1]` (which renders as `-Infinity`).
fn signed_infinity(sign: i64) -> Expr {
  if sign >= 0 {
    id_expr("Infinity")
  } else {
    // `Times[-1, Infinity]` renders as `-Infinity` (matching wolframscript);
    // `DirectedInfinity[-1]` would print in its unevaluated head form here.
    neg(id_expr("Infinity"))
  }
}

/// When a product contains a single (real) infinite factor and every other
/// factor has a definite sign under the assumptions, collapse it to the
/// correctly-signed infinity: `a Infinity` with `a > 0` → `Infinity`,
/// with `a < 0` → `-Infinity`. Returns `None` when the sign of any finite
/// factor is not decidable (e.g. `a >= 0`, which permits the indeterminate
/// `0 * Infinity`), or when more than one infinite factor is present.
fn try_resolve_infinity_product(
  factors: &[Expr],
  info: &AssumptionInfo,
) -> Option<Expr> {
  let mut inf_idx: Option<usize> = None;
  let mut sign: i64 = 1;
  for (i, f) in factors.iter().enumerate() {
    if let Some(dir) = infinity_direction(f) {
      if inf_idx.is_some() {
        return None; // more than one infinite factor: leave it alone
      }
      inf_idx = Some(i);
      sign *= dir;
    }
  }
  let inf_idx = inf_idx?;

  // Combine the signs of all the finite factors; bail if any is undecided.
  for (i, f) in factors.iter().enumerate() {
    if i == inf_idx {
      continue;
    }
    if is_known_positive(f, info) {
      // sign unchanged
    } else if is_known_negative_expr(f, info) {
      sign = -sign;
    } else {
      return None;
    }
  }
  Some(signed_infinity(sign))
}

/// Check if an expression is known to be non-positive (<= 0).
fn is_known_nonpositive(expr: &Expr, info: &AssumptionInfo) -> bool {
  if is_known_negative_expr(expr, info) {
    return true;
  }
  match expr {
    Expr::Integer(n) => *n <= 0,
    Expr::Real(f) => *f <= 0.0,
    Expr::Identifier(name) => {
      info.nonpositive_vars.contains(name) || info.negative_vars.contains(name)
    }
    Expr::FunctionCall { name, args }
      if name == "Rational" && args.len() == 2 =>
    {
      is_nonpositive_constant(expr)
    }
    // -e is non-positive when e is non-negative.
    Expr::UnaryOp {
      op: UnaryOperator::Minus,
      operand,
    } => is_known_nonnegative(operand, info),
    _ => false,
  }
}

/// Check if expression is known to be non-negative.
fn is_known_nonnegative(expr: &Expr, info: &AssumptionInfo) -> bool {
  if is_known_positive(expr, info) {
    return true;
  }
  match expr {
    Expr::Integer(n) => *n >= 0,
    Expr::Identifier(name) => {
      info.nonnegative_vars.contains(name) || info.positive_vars.contains(name)
    }
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      left,
      right,
    } => {
      // x^2 is non-negative for real x, x^(2n) in general
      if let Expr::Integer(n) = right.as_ref()
        && n % 2 == 0
        && is_known_real(left, info)
      {
        return true;
      }
      false
    }
    _ => false,
  }
}

/// Extract real part from a + b*I when a, b are real.
fn extract_real_part(expr: &Expr, info: &AssumptionInfo) -> Option<Expr> {
  // Collect additive terms and separate real from imaginary
  let terms = collect_additive_terms(expr);
  let mut real_terms = Vec::new();
  let mut has_imag = false;

  for term in &terms {
    if contains_imaginary_unit(term) {
      has_imag = true;
    } else if is_known_real(term, info) {
      real_terms.push(term.clone());
    } else {
      return None; // Unknown term
    }
  }

  if !has_imag {
    return None; // No imaginary component, Re doesn't simplify this way
  }

  if real_terms.is_empty() {
    Some(Expr::Integer(0))
  } else if real_terms.len() == 1 {
    Some(real_terms.remove(0))
  } else {
    Some(build_sum(real_terms))
  }
}

/// Extract imaginary part from a + b*I when a, b are real.
fn extract_imag_part(expr: &Expr, info: &AssumptionInfo) -> Option<Expr> {
  let terms = collect_additive_terms(expr);
  let mut imag_terms = Vec::new();
  let mut has_real = false;

  for term in &terms {
    if let Some(coeff) = extract_imag_coefficient(term) {
      if is_known_real(&coeff, info) {
        imag_terms.push(coeff);
      } else {
        return None;
      }
    } else if is_known_real(term, info) {
      has_real = true;
    } else {
      return None;
    }
  }

  if imag_terms.is_empty() && has_real {
    return Some(Expr::Integer(0));
  }
  if imag_terms.is_empty() {
    return None;
  }

  if imag_terms.len() == 1 {
    Some(imag_terms.remove(0))
  } else {
    Some(build_sum(imag_terms))
  }
}

/// Check if an expression contains the imaginary unit I.
fn contains_imaginary_unit(expr: &Expr) -> bool {
  match expr {
    Expr::Identifier(name) if name == "I" => true,
    Expr::FunctionCall { name, args }
      if name == "Complex"
        && args.len() == 2
        && matches!(&args[1], Expr::Integer(n) if *n != 0) =>
    {
      true
    }
    Expr::BinaryOp {
      op: BinaryOperator::Times,
      left,
      right,
    } => contains_imaginary_unit(left) || contains_imaginary_unit(right),
    Expr::FunctionCall { name, args } if name == "Times" => {
      args.iter().any(contains_imaginary_unit)
    }
    _ => false,
  }
}

/// Extract the coefficient of I from a term like b*I or Complex[0, b].
fn extract_imag_coefficient(expr: &Expr) -> Option<Expr> {
  match expr {
    Expr::FunctionCall { name, args }
      if name == "Complex" && args.len() == 2 =>
    {
      if matches!(&args[0], Expr::Integer(0)) {
        return Some(args[1].clone());
      }
      None
    }
    Expr::BinaryOp {
      op: BinaryOperator::Times,
      left,
      right,
    } => {
      if is_imaginary_unit(left) {
        Some(*right.clone())
      } else if is_imaginary_unit(right) {
        Some(*left.clone())
      } else {
        None
      }
    }
    Expr::FunctionCall { name, args } if name == "Times" && args.len() >= 2 => {
      for (i, arg) in args.iter().enumerate() {
        if is_imaginary_unit(arg) {
          let remaining: Vec<Expr> = args
            .iter()
            .enumerate()
            .filter(|(j, _)| *j != i)
            .map(|(_, a)| a.clone())
            .collect();
          if remaining.len() == 1 {
            return Some(remaining.into_iter().next().unwrap());
          }
          return Some(build_product(remaining));
        }
      }
      None
    }
    _ => None,
  }
}

/// Check if expr is the imaginary unit I.
fn is_imaginary_unit(expr: &Expr) -> bool {
  match expr {
    Expr::Identifier(name) if name == "I" => true,
    Expr::FunctionCall { name, args }
      if name == "Complex"
        && args.len() == 2
        && matches!(&args[0], Expr::Integer(0))
        && matches!(&args[1], Expr::Integer(1)) =>
    {
      true
    }
    _ => false,
  }
}

/// Check if an expression is an integer multiple of Pi.
/// E.g., k*Pi where k ∈ Integers.
/// The six trigonometric functions (and their `…Degrees` variants) at an
/// integer or half-integer multiple of a half turn, `(k + r) Pi` with k a
/// known integer and r ∈ {0, 1/2}:
///   Sin → 0 | (-1)^k, Cos → (-1)^k | 0, Tan → 0 | ComplexInfinity,
///   Cot → ComplexInfinity | 0, Sec → (-1)^k | ComplexInfinity,
///   Csc → ComplexInfinity | (-1)^k.
fn refine_trig_at_half_pi_multiple(
  expr: &Expr,
  info: &AssumptionInfo,
) -> Option<Expr> {
  let Expr::FunctionCall { name, args } = expr else {
    return None;
  };
  if args.len() != 1 {
    return None;
  }
  let (base, half_turn) = match name.as_str() {
    "Sin" | "Cos" | "Tan" | "Cot" | "Sec" | "Csc" => {
      (name.as_str(), Expr::Constant("Pi".into()))
    }
    "SinDegrees" | "CosDegrees" | "TanDegrees" | "CotDegrees"
    | "SecDegrees" | "CscDegrees" => {
      (name.trim_end_matches("Degrees"), Expr::Integer(180))
    }
    _ => return None,
  };
  let eval = |e: Expr| crate::evaluator::evaluate_expr_to_expr(&e).ok();
  // c = arg / half_turn; it must be free of Pi.
  let c = eval(call("Expand", vec![div2(args[0].clone(), half_turn)]))?;
  if crate::syntax::expr_to_string(&c).contains("Pi") {
    return None;
  }
  for half in [false, true] {
    let k = if half {
      eval(call(
        "Expand",
        vec![plus2(
          c.clone(),
          call("Rational", vec![Expr::Integer(-1), Expr::Integer(2)]),
        )],
      ))?
    } else {
      c.clone()
    };
    if !is_known_integer(&k, info) {
      continue;
    }
    let sign = || {
      neg_one_integer_power(&k, info)
        .unwrap_or_else(|| pow2(Expr::Integer(-1), k.clone()))
    };
    let infinity = || Expr::Identifier("ComplexInfinity".into());
    return Some(match (base, half) {
      ("Sin" | "Tan", false) | ("Cos" | "Cot", true) => Expr::Integer(0),
      ("Cos" | "Sec", false) | ("Sin" | "Csc", true) => sign(),
      _ => infinity(),
    });
  }
  None
}

/// Functions at their poles or zeros on the integers: Gamma[n] is
/// ComplexInfinity for an integer n <= 0, and Sinc[k Pi] is 0 for a nonzero
/// integer k.
fn refine_at_integer_poles(expr: &Expr, info: &AssumptionInfo) -> Option<Expr> {
  let Expr::FunctionCall { name, args } = expr else {
    return None;
  };
  if args.len() != 1 {
    return None;
  }
  match name.as_str() {
    "Gamma"
      if is_known_integer(&args[0], info)
        && is_known_nonpositive(&args[0], info) =>
    {
      Some(Expr::Identifier("ComplexInfinity".into()))
    }
    "Sinc" => {
      let c = crate::evaluator::evaluate_expr_to_expr(&call(
        "Expand",
        vec![div2(args[0].clone(), Expr::Constant("Pi".into()))],
      ))
      .ok()?;
      if crate::syntax::expr_to_string(&c).contains("Pi")
        || !is_known_integer(&c, info)
        || !is_known_nonzero(&c, info)
      {
        return None;
      }
      Some(Expr::Integer(0))
    }
    _ => None,
  }
}

/// The step and delta functions of several arguments once the signs of the
/// arguments are known: UnitStep is 0 when an argument is negative and 1
/// when all are nonnegative, HeavisideTheta likewise with positive
/// arguments, DiscreteDelta is 0 when an argument is nonzero, and
/// KroneckerDelta is 0 when two arguments have different signs.
fn refine_multi_arg_step(expr: &Expr, info: &AssumptionInfo) -> Option<Expr> {
  let Expr::FunctionCall { name, args } = expr else {
    return None;
  };
  if args.is_empty() {
    return None;
  }
  let zero = || Some(Expr::Integer(0));
  let one = || Some(Expr::Integer(1));
  let neg = |a: &Expr| is_known_negative_expr(a, info);
  let pos = |a: &Expr| is_known_positive(a, info);
  match name.as_str() {
    "UnitStep" => {
      if args.iter().any(neg) {
        zero()
      } else if args.iter().all(|a| is_known_nonnegative(a, info)) {
        one()
      } else {
        None
      }
    }
    "HeavisideTheta" => {
      if args.iter().any(neg) {
        zero()
      } else if args.iter().all(pos) {
        one()
      } else {
        None
      }
    }
    "DiscreteDelta" => {
      if args.iter().any(|a| is_known_nonzero(a, info)) {
        zero()
      } else {
        None
      }
    }
    "KroneckerDelta" if args.len() >= 2 => {
      let differ = |a: &Expr, b: &Expr| {
        (neg(a) && is_known_nonnegative(b, info))
          || (pos(a) && is_known_nonpositive(b, info))
          || (neg(b) && is_known_nonnegative(a, info))
          || (pos(b) && is_known_nonpositive(a, info))
      };
      let any_differ = args
        .iter()
        .enumerate()
        .any(|(i, a)| args[i + 1..].iter().any(|b| differ(a, b)));
      if any_differ { zero() } else { None }
    }
    _ => None,
  }
}

/// Whether the assumptions put `e` in the Primes (`e ∈ Primes` or
/// `{…, e, …} ∈ Primes`).
fn is_assumed_prime(e: &Expr, info: &AssumptionInfo) -> bool {
  let key = expr_to_string(e);
  info.raw_assumptions.iter().any(|a| match a {
    Expr::FunctionCall { name, args }
      if name == "Element"
        && args.len() == 2
        && matches!(&args[1], Expr::Identifier(d) if d == "Primes") =>
    {
      extract_element_vars(&args[0]).contains(&key)
    }
    _ => false,
  })
}

/// `a != b` among the assumptions.
fn is_assumed_distinct(a: &Expr, b: &Expr, info: &AssumptionInfo) -> bool {
  let (ka, kb) = (expr_to_string(a), expr_to_string(b));
  info.raw_assumptions.iter().any(|x| match x {
    Expr::Comparison {
      operands,
      operators,
    } if operands.len() == 2 && operators[0] == ComparisonOp::NotEqual => {
      let (s0, s1) =
        (expr_to_string(&operands[0]), expr_to_string(&operands[1]));
      (s0 == ka && s1 == kb) || (s0 == kb && s1 == ka)
    }
    _ => false,
  })
}

/// GCD and LCM of distinct primes (1 and their product), and
/// LCM[m, n] GCD[m, n] == Abs[m n] for integers m, n.
fn refine_gcd_lcm(expr: &Expr, info: &AssumptionInfo) -> Option<Expr> {
  let Expr::FunctionCall { name, args } = expr else {
    return None;
  };
  let distinct_primes = || {
    args.len() >= 2
      && args.iter().all(|a| is_assumed_prime(a, info))
      && args.iter().enumerate().all(|(i, a)| {
        args[i + 1..]
          .iter()
          .all(|b| is_assumed_distinct(a, b, info))
      })
  };
  match name.as_str() {
    "GCD" if distinct_primes() => Some(Expr::Integer(1)),
    "LCM" if distinct_primes() => Some(times(args.to_vec())),
    "Times" => {
      let key_args = |n: &str| {
        args.iter().position(|f| {
          matches!(f, Expr::FunctionCall { name, args } if name == n && args.len() == 2)
        })
      };
      let (gi, li) = (key_args("GCD")?, key_args("LCM")?);
      let (
        Expr::FunctionCall { args: ga, .. },
        Expr::FunctionCall { args: la, .. },
      ) = (&args[gi], &args[li])
      else {
        return None;
      };
      if expr_to_string(&Expr::List(ga.clone()))
        != expr_to_string(&Expr::List(la.clone()))
        || !ga.iter().all(|a| is_known_integer(a, info))
      {
        return None;
      }
      let mut rest: Vec<Expr> = args
        .iter()
        .enumerate()
        .filter(|(i, _)| *i != gi && *i != li)
        .map(|(_, f)| f.clone())
        .collect();
      rest.push(call("Abs", vec![times(ga.to_vec())]));
      Some(if rest.len() == 1 {
        rest.pop()?
      } else {
        times(rest)
      })
    }
    _ => None,
  }
}

/// Quotient[m, d] for an integer d once the integer part of m/d is known:
///  * m/d itself is an integer (directly, or as an integer combination of an
///    assumed-integer expression plus an integer) → m/d;
///  * m = d k + c with k a known integer and c an integer → k + Floor[c/d].
fn refine_quotient(expr: &Expr, info: &AssumptionInfo) -> Option<Expr> {
  let Expr::FunctionCall { name, args } = expr else {
    return None;
  };
  if name != "Quotient" || args.len() != 2 {
    return None;
  }
  let Expr::Integer(d) = args[1] else {
    return None;
  };
  if d == 0 {
    return None;
  }
  let eval = |e: Expr| crate::evaluator::evaluate_expr_to_expr(&e).ok();
  let ratio = eval(call(
    "Expand",
    vec![div2(args[0].clone(), Expr::Integer(d))],
  ))?;
  if is_known_integer(&ratio, info) {
    return Some(ratio);
  }
  // An integer combination c e + j of an assumed-integer expression e.
  for a in &info.raw_assumptions {
    let Expr::FunctionCall { name, args: el } = a else {
      continue;
    };
    if name != "Element"
      || el.len() != 2
      || !matches!(&el[1], Expr::Identifier(dom) if dom == "Integers")
      || matches!(el[0], Expr::Identifier(_))
    {
      continue;
    }
    let e = &el[0];
    let Some(var) = first_symbol(e) else {
      continue;
    };
    let var = Expr::Identifier(var);
    let c = eval(call(
      "Together",
      vec![div2(
        call("D", vec![ratio.clone(), var.clone()]),
        call("D", vec![e.clone(), var.clone()]),
      )],
    ))?;
    if !matches!(c, Expr::Integer(_)) {
      continue;
    }
    let rest = eval(call(
      "Expand",
      vec![minus2(ratio.clone(), times2(c.clone(), e.clone()))],
    ))?;
    if is_known_integer(&rest, info) {
      return eval(call("Together", vec![ratio.clone()]));
    }
  }
  // m = d k + c: split the expanded numerator into multiples of d with
  // integer factors and an integer remainder.
  let numerator = eval(call("Expand", vec![args[0].clone()]))?;
  let terms = match &numerator {
    Expr::FunctionCall { name, args } if name == "Plus" => args.to_vec(),
    other => vec![other.clone()],
  };
  let mut whole: Vec<Expr> = Vec::new();
  let mut constant: i128 = 0;
  for t in terms {
    if let Expr::Integer(c) = t {
      constant = constant.checked_add(c)?;
      continue;
    }
    let q = eval(div2(t.clone(), Expr::Integer(d)))?;
    if !is_known_integer(&q, info) {
      return None;
    }
    whole.push(q);
  }
  if whole.is_empty() {
    return None;
  }
  whole.push(Expr::Integer(constant.div_euclid(d)));
  let sum = eval(call("Plus", whole))?;
  Some(simplify_expr_with_together(&sum))
}

/// UnitBox / UnitTriangle with an argument assumed outside the support
/// (|x| > 1/2, resp. |x| >= 1) vanish.
fn refine_unit_shape_outside(expr: &Expr, assumption: &Expr) -> Option<Expr> {
  let Expr::FunctionCall { name, args } = expr else {
    return None;
  };
  let (edge, edge_in) = match name.as_str() {
    "UnitBox" => (0.5, true),
    "UnitTriangle" => (1.0, false),
    _ => return None,
  };
  let outside = |a: &Expr| {
    let Expr::Identifier(v) = a else {
      return false;
    };
    let (lo, hi) = numeric_bounds_of(v, assumption);
    let below = hi.is_some_and(|(h, closed)| {
      h < -edge || (h == -edge && !(closed && edge_in))
    });
    let above = lo.is_some_and(|(l, closed)| {
      l > edge || (l == edge && !(closed && edge_in))
    });
    below || above
  };
  args.iter().any(outside).then_some(Expr::Integer(0))
}

/// The first symbol (in depth-first order) of an expression.
fn first_symbol(e: &Expr) -> Option<String> {
  match e {
    Expr::Identifier(n) if !matches!(n.as_str(), "Pi" | "E" | "I") => {
      Some(n.clone())
    }
    Expr::FunctionCall { args, .. } | Expr::List(args) => {
      args.iter().find_map(first_symbol)
    }
    Expr::BinaryOp { left, right, .. } => {
      first_symbol(left).or_else(|| first_symbol(right))
    }
    Expr::UnaryOp { operand, .. } => first_symbol(operand),
    _ => None,
  }
}

/// Numeric bounds the assumption puts on the symbol `var`:
/// (lower, upper), each as (value, attained).
fn numeric_bounds_of(
  var: &str,
  assumption: &Expr,
) -> (Option<(f64, bool)>, Option<(f64, bool)>) {
  let mut lo: Option<(f64, bool)> = None;
  let mut hi: Option<(f64, bool)> = None;
  let num = |e: &Expr| -> Option<f64> {
    let n =
      crate::evaluator::evaluate_expr_to_expr(&call("N", vec![e.clone()]))
        .ok()?;
    match n {
      Expr::Real(f) => Some(f),
      Expr::Integer(i) => Some(i as f64),
      _ => None,
    }
  };
  let is_var = |e: &Expr| matches!(e, Expr::Identifier(n) if n == var);
  let mut stack = vec![assumption.clone()];
  while let Some(a) = stack.pop() {
    match &a {
      Expr::FunctionCall { name, args } if name == "And" => {
        stack.extend(args.iter().cloned());
      }
      // A list of assumptions holds jointly.
      Expr::List(items) => stack.extend(items.iter().cloned()),
      Expr::Comparison {
        operands,
        operators,
      } if operands.len() == operators.len() + 1 => {
        for (k, op) in operators.iter().enumerate() {
          let (l, r) = (&operands[k], &operands[k + 1]);
          let (small, big, closed) = match op {
            ComparisonOp::Less => (l, r, false),
            ComparisonOp::LessEqual => (l, r, true),
            ComparisonOp::Greater => (r, l, false),
            ComparisonOp::GreaterEqual => (r, l, true),
            _ => continue,
          };
          if is_var(small) {
            // Of several bounds the tightest counts; at the same value, the
            // one that excludes it.
            if let Some(v) = num(big)
              && hi.is_none_or(|(h, _)| v < h || (v == h && !closed))
            {
              hi = Some((v, closed));
            }
          } else if is_var(big)
            && let Some(v) = num(small)
            && lo.is_none_or(|(l, _)| v > l || (v == l && !closed))
          {
            lo = Some((v, closed));
          }
        }
      }
      _ => {}
    }
  }
  (lo, hi)
}

/// Whether the assumption confines the symbol `e` to the interval from `a`
/// to `b` (each end closed when the flag is set).
fn confined_to(
  e: &Expr,
  assumption: &Expr,
  a: f64,
  a_closed: bool,
  b: f64,
  b_closed: bool,
) -> bool {
  let Expr::Identifier(var) = e else {
    return false;
  };
  let (Some((lo, lc)), Some((hi, hc))) = numeric_bounds_of(var, assumption)
  else {
    return false;
  };
  let eps = 1e-12;
  let lower_ok = lo > a + eps || ((lo - a).abs() <= eps && (a_closed || !lc));
  let upper_ok = hi < b - eps || ((hi - b).abs() <= eps && (b_closed || !hc));
  lower_ok && upper_ok
}

/// As `confined_to`, for a linear function of one symbol and with conditions
/// on the real part or the absolute value of the symbol.
fn linear_confined_to(
  e: &Expr,
  assumption: &Expr,
  a: f64,
  a_closed: bool,
  b: f64,
  b_closed: bool,
) -> bool {
  let Some(var) = first_symbol(e) else {
    return false;
  };
  let number = crate::functions::math_ast::try_eval_to_f64;
  let Some((slope, offset)) = crate::functions::symbolic_sums::linear(e, &var)
  else {
    return false;
  };
  let (Some(slope), Some(offset)) = (number(&slope), number(&offset)) else {
    return false;
  };
  if slope == 0.0 {
    return false;
  }
  let assumption = about_real_part(assumption, &var);
  let (mut from, mut to) = (
    ((a - offset) / slope, a_closed),
    ((b - offset) / slope, b_closed),
  );
  if slope < 0.0 {
    std::mem::swap(&mut from, &mut to);
  }
  confined_to(
    &Expr::Identifier(var),
    &assumption,
    from.0,
    from.1,
    to.0,
    to.1,
  )
}

/// The assumption with the symbol `var` for `Re[var]`, and the bounds
/// `-c < var < c` for `Abs[var] < c`.
fn about_real_part(assumption: &Expr, var: &str) -> Expr {
  let is_part = |e: &Expr, part: &str| {
    matches!(e, Expr::FunctionCall { name, args }
      if name == part
        && matches!(args.as_slice(), [Expr::Identifier(v)] if v == var))
  };
  crate::functions::string_ast::map_expr_tree(assumption, &|e| match e {
    Expr::Comparison {
      operands,
      operators,
    } if let ([size, bound], [op]) =
      (operands.as_slice(), operators.as_slice())
      && is_part(size, "Abs")
      && matches!(op, ComparisonOp::Less | ComparisonOp::LessEqual) =>
    {
      Some(Expr::Comparison {
        operands: vec![
          neg1(bound.clone()),
          Expr::Identifier(var.to_string()),
          bound.clone(),
        ],
        operators: vec![*op, *op],
      })
    }
    _ if is_part(e, "Re") => Some(Expr::Identifier(var.to_string())),
    _ => None,
  })
}

/// Inverse hyperbolic functions of their own function: the argument itself if
/// it is real (and not negative for `ArcCosh` and `ArcSech`), or if its
/// imaginary part is less than `Pi/2` in size.
fn refine_inverse_hyperbolic(
  expr: &Expr,
  info: &AssumptionInfo,
  assumption: &Expr,
) -> Option<Expr> {
  let Expr::FunctionCall { name, args } = expr else {
    return None;
  };
  let [
    Expr::FunctionCall {
      name: inner,
      args: inner_args,
    },
  ] = args.as_slice()
  else {
    return None;
  };
  let [z] = inner_args.as_slice() else {
    return None;
  };
  if name.strip_prefix("Arc") != Some(inner.as_str()) {
    return None;
  }
  let inverts = match inner.as_str() {
    "Sinh" | "Tanh" | "Coth" | "Csch" => {
      is_real_under_assumptions(z, info)
        || matches!(z, Expr::Identifier(var) if {
          let about_imaginary_part =
            crate::functions::string_ast::map_expr_tree(assumption, &|e| {
              match e {
                Expr::FunctionCall { name, args }
                  if name == "Im"
                    && matches!(args.as_slice(),
                      [Expr::Identifier(v)] if v == var) =>
                {
                  Some(Expr::Identifier(format!("Im[{var}]")))
                }
                _ => None,
              }
            });
          let half_pi = std::f64::consts::FRAC_PI_2;
          confined_to(
            &Expr::Identifier(format!("Im[{var}]")),
            &about_imaginary_part,
            -half_pi,
            false,
            half_pi,
            false,
          )
        })
    }
    "Cosh" | "Sech" => is_known_nonnegative(z, info),
    _ => false,
  };
  inverts.then(|| z.clone())
}

/// Inverse trigonometric functions of their own trigonometric function, or
/// of the complementary root, on an interval where they invert:
///   ArcSin[Sin[z]] → z for -Pi/2 <= z <= Pi/2 (ArcCsc likewise, z != 0),
///   ArcCos[Cos[z]] → z for 0 <= z <= Pi (ArcSec likewise, z != Pi/2),
///   ArcTan[Tan[z]] → z for -Pi/2 < z < Pi/2,
///   ArcCot[Cot[z]] → z for -Pi/2 < z <= Pi/2,
///   ArcCos[Sqrt[1 - x^2]] → ArcSin[x] and ArcSin[Sqrt[1 - x^2]] → ArcCos[x]
///   for 0 <= x <= 1, ArcSec/ArcCsc of Sqrt[1/(1 - x^2)] likewise, and the
///   same for the …Degrees variants.
fn refine_inverse_trig_on_interval(
  expr: &Expr,
  assumption: &Expr,
) -> Option<Expr> {
  let Expr::FunctionCall { name, args } = expr else {
    return None;
  };
  if args.len() != 1 {
    return None;
  }
  let (base, degrees) = match name.strip_suffix("Degrees") {
    Some(b) => (b, true),
    None => (name.as_str(), false),
  };
  if !matches!(
    base,
    "ArcSin" | "ArcCos" | "ArcSec" | "ArcCsc" | "ArcTan" | "ArcCot"
  ) {
    return None;
  }
  let half_pi = std::f64::consts::FRAC_PI_2;
  let confined_to = |z: &Expr, a, a_closed, b, b_closed| {
    linear_confined_to(z, assumption, a, a_closed, b, b_closed)
  };
  // ArcF[F[z]] → z (radian forms only).
  if !degrees
    && let Expr::FunctionCall {
      name: inner,
      args: inner_args,
    } = &args[0]
    && inner_args.len() == 1
    && inner.as_str() == &base[3..]
  {
    let z = &inner_args[0];
    let inside = match base {
      "ArcSin" => confined_to(z, -half_pi, true, half_pi, true),
      "ArcCsc" => {
        confined_to(z, -half_pi, true, 0.0, false)
          || confined_to(z, 0.0, false, half_pi, true)
      }
      "ArcCos" => confined_to(z, 0.0, true, 2.0 * half_pi, true),
      "ArcTan" => confined_to(z, -half_pi, false, half_pi, false),
      "ArcCot" => confined_to(z, -half_pi, false, half_pi, true),
      _ => {
        confined_to(z, 0.0, true, half_pi, false)
          || confined_to(z, half_pi, false, 2.0 * half_pi, true)
      }
    };
    return inside.then(|| z.clone());
  }
  if matches!(base, "ArcTan" | "ArcCot") {
    return None;
  }
  // ArcF[Sqrt[1 - x^2]] or ArcF[Sqrt[1/(1 - x^2)]].
  let root = match &args[0] {
    Expr::FunctionCall { name, args } if name == "Sqrt" && args.len() == 1 => {
      &args[0]
    }
    other => as_sqrt(other)?,
  };
  let (radicand, reciprocal) = match root {
    Expr::FunctionCall { name, args }
      if name == "Power"
        && args.len() == 2
        && matches!(args[1], Expr::Integer(-1)) =>
    {
      (args[0].clone(), true)
    }
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      left,
      right,
    } if matches!(right.as_ref(), Expr::Integer(-1)) => {
      (left.as_ref().clone(), true)
    }
    other => (other.clone(), false),
  };
  if reciprocal != matches!(base, "ArcSec" | "ArcCsc") {
    return None;
  }
  // radicand == 1 - x^2
  let square = crate::evaluator::evaluate_expr_to_expr(&call(
    "Expand",
    vec![minus2(Expr::Integer(1), radicand)],
  ))
  .ok()?;
  let x = match &square {
    Expr::FunctionCall { name, args }
      if name == "Power"
        && args.len() == 2
        && matches!(args[1], Expr::Integer(2)) =>
    {
      args[0].clone()
    }
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      left,
      right,
    } if matches!(right.as_ref(), Expr::Integer(2)) => left.as_ref().clone(),
    _ => return None,
  };
  if !self::confined_to(&x, assumption, 0.0, true, 1.0, true) {
    return None;
  }
  let target = match base {
    "ArcCos" | "ArcSec" => "ArcSin",
    _ => "ArcCos",
  };
  let target = if degrees {
    format!("{target}Degrees")
  } else {
    target.to_string()
  };
  Some(call(&target, vec![x]))
}

/// x != 0 under the assumptions: known positive or negative, or an explicit
/// `x != 0` (Unequal) assumption.
fn is_known_nonzero(expr: &Expr, info: &AssumptionInfo) -> bool {
  if is_known_positive(expr, info) || is_known_negative_expr(expr, info) {
    return true;
  }
  let key = crate::syntax::expr_to_string(expr);
  info.raw_assumptions.iter().any(|a| match a {
    Expr::Comparison {
      operands,
      operators,
    } if operands.len() == 2 && operators[0] == ComparisonOp::NotEqual => {
      let s0 = crate::syntax::expr_to_string(&operands[0]);
      let s1 = crate::syntax::expr_to_string(&operands[1]);
      (s0 == key && s1 == "0") || (s1 == key && s0 == "0")
    }
    _ => false,
  })
}

fn is_integer_multiple_of_pi(expr: &Expr, info: &AssumptionInfo) -> bool {
  extract_pi_integer_coefficient(expr, info).is_some()
}

/// Flatten the multiplicative factors of an expression, descending through
/// nested Times in both BinaryOp and FunctionCall form. A non-product yields
/// a single-element vector.
fn collect_times_factors(expr: &Expr) -> Vec<Expr> {
  fn go(e: &Expr, out: &mut Vec<Expr>) {
    match e {
      Expr::BinaryOp {
        op: BinaryOperator::Times,
        left,
        right,
      } => {
        go(left, out);
        go(right, out);
      }
      Expr::FunctionCall { name, args } if name == "Times" => {
        for a in args {
          go(a, out);
        }
      }
      other => out.push(other.clone()),
    }
  }
  let mut out = Vec::new();
  go(expr, &mut out);
  out
}

/// Build the product of a list of factors, collapsing the empty/singleton
/// cases (empty → 1).
fn build_times_product(mut factors: Vec<Expr>) -> Expr {
  match factors.len() {
    0 => Expr::Integer(1),
    1 => factors.remove(0),
    _ => {
      let mut iter = factors.into_iter();
      let first = iter.next().unwrap();
      iter.fold(first, times2)
    }
  }
}

/// Parity of an integer-valued expression under assumptions:
/// Some(true) = even, Some(false) = odd, None = undetermined.
fn integer_parity(expr: &Expr, info: &AssumptionInfo) -> Option<bool> {
  match expr {
    Expr::Integer(n) => Some(n.rem_euclid(2) == 0),
    Expr::UnaryOp {
      op: UnaryOperator::Minus,
      operand,
    } => integer_parity(operand, info),
    // Sum/difference: a ± b is even iff a and b have the same parity.
    Expr::BinaryOp {
      op: BinaryOperator::Plus | BinaryOperator::Minus,
      left,
      right,
    } => Some(integer_parity(left, info)? == integer_parity(right, info)?),
    Expr::FunctionCall { name, args } if name == "Plus" && !args.is_empty() => {
      let mut even = true;
      for a in args {
        // even stays even on adding an even term, flips on an odd term.
        even = even == integer_parity(a, info)?;
      }
      Some(even)
    }
    // Product of integers: even iff at least one factor is even; odd iff all
    // factors are odd. A factor of unknown parity only blocks the "all odd"
    // conclusion.
    Expr::BinaryOp {
      op: BinaryOperator::Times,
      ..
    } => times_parity(expr, info),
    Expr::FunctionCall { name, .. } if name == "Times" => {
      times_parity(expr, info)
    }
    _ => None,
  }
}

fn times_parity(expr: &Expr, info: &AssumptionInfo) -> Option<bool> {
  let factors = collect_times_factors(expr);
  let mut all_odd = true;
  for f in &factors {
    match integer_parity(f, info) {
      Some(true) => return Some(true), // an even factor makes the product even
      Some(false) => {}
      None => all_odd = false,
    }
  }
  if all_odd { Some(false) } else { None }
}

/// (-1)^k for a known-integer exponent k: 1 when k is even, -1 when odd,
/// None when the parity can't be pinned down.
fn neg_one_integer_power(exp: &Expr, info: &AssumptionInfo) -> Option<Expr> {
  if !is_known_integer(exp, info) {
    return None;
  }
  match integer_parity(exp, info) {
    Some(true) => Some(Expr::Integer(1)),
    Some(false) => Some(Expr::Integer(-1)),
    None => None,
  }
}

fn is_pi(expr: &Expr) -> bool {
  // Pi may arrive as either a Constant or a plain Identifier depending on how
  // the surrounding product was parsed/evaluated.
  matches!(expr, Expr::Constant(c) | Expr::Identifier(c) if c == "Pi")
}

/// Split an expression into (non-Pi part, integer k) where expr = non_pi + k*Pi.
/// Returns None if no integer multiple of Pi can be factored out.
fn split_integer_pi_part(
  expr: &Expr,
  info: &AssumptionInfo,
) -> Option<(Expr, Expr)> {
  let terms = collect_additive_terms(expr);
  let mut pi_k: Option<Expr> = None;
  let mut non_pi_terms = Vec::new();

  for term in &terms {
    if let Some(k) = extract_pi_integer_coefficient(term, info) {
      if pi_k.is_some() {
        return None; // Multiple Pi terms, too complex
      }
      pi_k = Some(k);
    } else {
      non_pi_terms.push(term.clone());
    }
  }

  let k = pi_k?;
  let non_pi = if non_pi_terms.is_empty() {
    Expr::Integer(0)
  } else if non_pi_terms.len() == 1 {
    non_pi_terms.remove(0)
  } else {
    build_sum(non_pi_terms)
  };
  Some((non_pi, k))
}

/// Extract the integer coefficient k from k*Pi, for any factor ordering and
/// arity (Pi, n*Pi, 2*Pi*n, (n+1)*Pi, …). Returns None unless the expression
/// is exactly one factor of Pi times known-integer factors.
fn extract_pi_integer_coefficient(
  expr: &Expr,
  info: &AssumptionInfo,
) -> Option<Expr> {
  if is_pi(expr) {
    return Some(Expr::Integer(1)); // Just Pi = 1*Pi
  }
  if matches!(expr, Expr::Integer(0)) {
    return Some(Expr::Integer(0)); // 0 = 0*Pi
  }
  let factors = collect_times_factors(expr);
  let mut pi_count = 0;
  let mut coeff_factors: Vec<Expr> = Vec::new();
  for f in &factors {
    if is_pi(f) {
      pi_count += 1;
    } else if is_known_integer(f, info) {
      coeff_factors.push(f.clone());
    } else {
      return None;
    }
  }
  if pi_count != 1 {
    return None;
  }
  Some(build_times_product(coeff_factors))
}

/// Refine Log[x] under assumptions.
fn refine_log(
  arg: &Expr,
  info: &AssumptionInfo,
  _assumption: &Expr,
) -> Option<Expr> {
  // Log[E^y] → y when y is known to be real: E^y is then a positive real
  // whose principal logarithm is exactly y (no 2*Pi*I branch ambiguity).
  let exp_arg = match arg {
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      left,
      right,
    } if matches!(left.as_ref(), Expr::Constant(c) if c == "E") => {
      Some((**right).clone())
    }
    Expr::FunctionCall { name, args }
      if name == "Power"
        && args.len() == 2
        && matches!(&args[0], Expr::Constant(c) if c == "E") =>
    {
      Some(args[1].clone())
    }
    Expr::FunctionCall { name, args } if name == "Exp" && args.len() == 1 => {
      Some(args[0].clone())
    }
    _ => None,
  };
  if let Some(y) = exp_arg
    && is_known_real(&y, info)
  {
    return Some(y);
  }

  // Log[x] with x < 0 → I*Pi + Log[-x]
  if let Expr::Identifier(var_name) = arg
    && info.negative_vars.contains(var_name)
  {
    // Return I*Pi + Log[-x] as a FunctionCall to avoid evaluation issues
    return Some(plus(vec![
      times(vec![id_expr("I"), const_expr("Pi")]),
      call1("Log", neg1(arg.clone())),
    ]));
  }

  // Log[x^p] with a positive x and a real p → p*Log[x]
  if let Some((base, exponent)) =
    crate::functions::integrate_kernels::as_power(arg)
    && !crate::functions::predicate_ast::is_numeric_q(base)
    && is_known_positive(base, info)
    && is_real_under_assumptions(&exponent, info)
  {
    return Some(times2(exponent, call1("Log", base.clone())));
  }

  // Log[x^p] with -1 < p < 1 → p*Log[x]
  // This is the identity log(x^p) = p*log(x) when p is in (-1, 1)
  if let Expr::BinaryOp {
    op: BinaryOperator::Power,
    left: base,
    right: exp,
  } = arg
    && is_var_in_open_range(exp, -1, 1, info)
  {
    return Some(times2(*exp.clone(), call1("Log", *base.clone())));
  }

  None
}

/// Check if a variable is in an open range (lo, hi) based on chained comparison assumptions.
fn is_var_in_open_range(
  expr: &Expr,
  lo: i128,
  hi: i128,
  info: &AssumptionInfo,
) -> bool {
  // Check raw assumptions for chained comparisons like lo < var < hi
  for raw in &info.raw_assumptions {
    if let Expr::Comparison {
      operands,
      operators,
    } = raw
      && operands.len() == 3
      && operators.len() == 2
      && matches!(
        (&operators[0], &operators[1]),
        (ComparisonOp::Less, ComparisonOp::Less)
      )
    {
      // Pattern: lo_expr < var < hi_expr
      if expr_to_string(&operands[1]) == expr_to_string(expr)
        && matches!(&operands[0], Expr::Integer(n) if *n == lo)
        && matches!(&operands[2], Expr::Integer(n) if *n == hi)
      {
        return true;
      }
      // Also check with UnaryOp negation for negative lo
      if expr_to_string(&operands[1]) == expr_to_string(expr)
        && matches!(&operands[2], Expr::Integer(n) if *n == hi)
        && let Expr::UnaryOp {
          op: UnaryOperator::Minus,
          operand,
        } = &operands[0]
        && matches!(operand.as_ref(), Expr::Integer(n) if *n == -lo)
      {
        return true;
      }
    }
  }
  false
}

/// Refine Element[expr, domain] under assumptions.
fn refine_element(
  expr: &Expr,
  domain: &Expr,
  info: &AssumptionInfo,
) -> Option<Expr> {
  if let Expr::Identifier(dom) = domain {
    match dom.as_str() {
      "Reals" if is_known_real(expr, info) => {
        return Some(bool_expr(true));
      }
      "Integers" if is_known_integer(expr, info) => {
        return Some(bool_expr(true));
      }
      _ => {}
    }
  }
  None
}

/// Refine Floor/Ceiling with numeric bounds.
/// For Floor: if we know a < x <= b with a, b integers and b = a + 1, then Floor[x] = a.
/// For Ceiling: if we know a < x <= b with integer b, then Ceiling[x] = b.
/// `IntegerPart[x]` when the assumed range pins it. Truncation toward zero is
/// Floor on a non-negative range and Ceiling on a non-positive one; a range
/// straddling zero settles only if both agree.
fn refine_integer_part(arg: &Expr, info: &AssumptionInfo) -> Option<Expr> {
  let Expr::Identifier(var_name) = arg else {
    return None;
  };
  let (lo, lo_strict, hi, hi_strict) = variable_numeric_bounds(var_name, info)?;
  if lo >= 0.0 {
    return bounded_rounding(lo, lo_strict, hi, hi_strict, true);
  }
  if hi <= 0.0 {
    return bounded_rounding(lo, lo_strict, hi, hi_strict, false);
  }
  // Straddles zero: only a range inside (-1, 1) settles it, at 0.
  let low_ok = lo > -1.0 || (lo == -1.0 && lo_strict);
  let high_ok = hi < 1.0 || (hi == 1.0 && hi_strict);
  (low_ok && high_ok).then(|| Expr::Integer(0))
}

/// The tightest numeric bounds an assumption puts on a variable, as
/// `(lo, lo_strict, hi, hi_strict)`. Both ends must be known.
fn variable_numeric_bounds(
  var_name: &str,
  info: &AssumptionInfo,
) -> Option<(f64, bool, f64, bool)> {
  let value = |e: &Expr| try_eval_to_f64(e);
  let mut lo: Option<(f64, bool)> = None;
  let mut hi: Option<(f64, bool)> = None;
  let mut tighten_lo = |v: f64, strict: bool| {
    lo = Some(match lo {
      Some((cur, cur_strict)) if cur > v || (cur == v && cur_strict) => {
        (cur, cur_strict)
      }
      _ => (v, strict),
    });
  };
  let mut tighten_hi = |v: f64, strict: bool| {
    hi = Some(match hi {
      Some((cur, cur_strict)) if cur < v || (cur == v && cur_strict) => {
        (cur, cur_strict)
      }
      _ => (v, strict),
    });
  };

  for raw in &info.raw_assumptions {
    // Chained form: lo < var < hi.
    if let Some((lo_e, lo_strict, hi_e, hi_strict)) =
      extract_bounds_for_var(var_name, raw)
      && let (Some(l), Some(h)) = (value(&lo_e), value(&hi_e))
    {
      tighten_lo(l, lo_strict);
      tighten_hi(h, hi_strict);
      continue;
    }
    // Plain form: var < c, c <= var, …
    let Expr::Comparison {
      operands,
      operators,
    } = raw
    else {
      continue;
    };
    if operands.len() != 2 || operators.len() != 1 {
      continue;
    }
    let is_var = |e: &Expr| matches!(e, Expr::Identifier(n) if n == var_name);
    if is_var(&operands[0])
      && let Some(c) = value(&operands[1])
    {
      match operators[0] {
        ComparisonOp::Less => tighten_hi(c, true),
        ComparisonOp::LessEqual => tighten_hi(c, false),
        ComparisonOp::Greater => tighten_lo(c, true),
        ComparisonOp::GreaterEqual => tighten_lo(c, false),
        _ => {}
      }
    } else if is_var(&operands[1])
      && let Some(c) = value(&operands[0])
    {
      match operators[0] {
        ComparisonOp::Less => tighten_lo(c, true),
        ComparisonOp::LessEqual => tighten_lo(c, false),
        ComparisonOp::Greater => tighten_hi(c, true),
        ComparisonOp::GreaterEqual => tighten_hi(c, false),
        _ => {}
      }
    }
  }
  match (lo, hi) {
    (Some((l, ls)), Some((h, hs))) => Some((l, ls, h, hs)),
    _ => None,
  }
}

/// `Floor[x]` / `Ceiling[x]` when the assumed range pins the value: the
/// smallest and the largest the result can take over the range agree.
fn refine_floor_ceiling(
  arg: &Expr,
  info: &AssumptionInfo,
  _assumption: &Expr,
  is_floor: bool,
) -> Option<Expr> {
  let Expr::Identifier(var_name) = arg else {
    return None;
  };
  let (lo, lo_strict, hi, hi_strict) = variable_numeric_bounds(var_name, info)?;
  bounded_rounding(lo, lo_strict, hi, hi_strict, is_floor)
}

/// The constant value of Floor (or Ceiling) over the range `lo..hi`, when the
/// range pins it.
fn bounded_rounding(
  lo: f64,
  lo_strict: bool,
  hi: f64,
  hi_strict: bool,
  is_floor: bool,
) -> Option<Expr> {
  if !lo.is_finite() || !hi.is_finite() || lo > hi {
    return None;
  }
  let (min_v, max_v) = if is_floor {
    // A value just above `lo` floors to floor(lo) whether or not the bound is
    // strict; a value just below an excluded `hi` floors to ceil(hi) - 1.
    (
      lo.floor(),
      if hi_strict {
        hi.ceil() - 1.0
      } else {
        hi.floor()
      },
    )
  } else {
    (
      if lo_strict {
        lo.floor() + 1.0
      } else {
        lo.ceil()
      },
      hi.ceil(),
    )
  };
  (min_v == max_v && min_v.abs() < 9e15).then(|| Expr::Integer(min_v as i128))
}

/// Extract bounds (lo, lo_is_strict, hi, hi_is_strict) for a variable from a comparison.
/// Returns (lo_expr, lo_strict, hi_expr, hi_strict) from patterns like:
///   lo < var <= hi  →  (lo, true, hi, false)
///   lo <= var < hi  →  (lo, false, hi, true)
fn extract_bounds_for_var(
  var_name: &str,
  assumption: &Expr,
) -> Option<(Expr, bool, Expr, bool)> {
  match assumption {
    Expr::Comparison {
      operands,
      operators,
    } if operands.len() == 3 && operators.len() == 2 => {
      // Check if middle operand is our variable
      if let Expr::Identifier(name) = &operands[1]
        && name == var_name
      {
        let lo_strict = matches!(operators[0], ComparisonOp::Less);
        let hi_strict = matches!(operators[1], ComparisonOp::Less);
        return Some((
          operands[0].clone(),
          lo_strict,
          operands[2].clone(),
          hi_strict,
        ));
      }
      None
    }
    Expr::FunctionCall { name, args } if name == "And" => {
      for arg in args {
        if let Some(result) = extract_bounds_for_var(var_name, arg) {
          return Some(result);
        }
      }
      None
    }
    _ => None,
  }
}

/// Refine FractionalPart[a] under assumptions.
fn refine_fractional_part(
  arg: &Expr,
  info: &AssumptionInfo,
  assumption: &Expr,
) -> Option<Expr> {
  // If we know Mod[a, 1] == value from assumptions, and a < 0,
  // then FractionalPart[a] = value - 1
  // In Wolfram, FractionalPart[x] = x - Floor[x]
  // For negative x: if Mod[x, 1] = 1/3, then FractionalPart = 1/3 - 1 = -2/3

  // Look for Mod[a, 1] == value in assumptions
  if let Some(mod_val) = find_mod_value_in_assumptions(arg, 1, assumption) {
    // Check if a < 0
    if let Expr::Identifier(var_name) = arg
      && info.negative_vars.contains(var_name)
    {
      // FractionalPart[a] = Mod[a, 1] - 1 for negative a
      let diff = minus2(mod_val, Expr::Integer(1));
      if let Ok(result) = crate::evaluator::evaluate_expr_to_expr(&diff) {
        return Some(result);
      }
      return Some(crate::functions::calculus_ast::simplify(diff));
    }
    // For positive a: FractionalPart[a] = Mod[a, 1]
    return Some(mod_val);
  }
  None
}

/// Find a value for Mod[expr, m] from assumptions.
fn find_mod_value_in_assumptions(
  expr: &Expr,
  m: i128,
  assumption: &Expr,
) -> Option<Expr> {
  match assumption {
    Expr::Comparison {
      operands,
      operators,
    } if operands.len() == 2
      && operators.len() == 1
      && matches!(operators[0], ComparisonOp::Equal) =>
    {
      // Check if one side is Mod[expr, m]
      if is_mod_of(expr, m, &operands[0]) {
        return Some(operands[1].clone());
      }
      if is_mod_of(expr, m, &operands[1]) {
        return Some(operands[0].clone());
      }
      None
    }
    Expr::FunctionCall { name, args } if name == "And" => {
      for arg in args {
        if let Some(val) = find_mod_value_in_assumptions(expr, m, arg) {
          return Some(val);
        }
      }
      None
    }
    _ => None,
  }
}

/// Check if check_expr is Mod[target_expr, m].
fn is_mod_of(target_expr: &Expr, m: i128, check_expr: &Expr) -> bool {
  if let Expr::FunctionCall { name, args } = check_expr
    && name == "Mod"
    && args.len() == 2
    && expr_to_string(&args[0]) == expr_to_string(target_expr)
    && matches!(&args[1], Expr::Integer(n) if *n == m)
  {
    return true;
  }
  false
}

/// Refine Mod[a, m] under assumptions.
fn refine_mod(a: &Expr, m: &Expr, assumption: &Expr) -> Option<Expr> {
  // If Element[(a + k)/m, Integers] for some k, then Mod[a, m] = m - k
  if let Expr::Integer(m_val) = m
    && let Some(result) =
      find_mod_from_integer_assumption(a, *m_val, assumption)
  {
    return Some(result);
  }
  None
}

/// Check if assumptions imply Element[(a + k)/m, Integers] for some k.
/// If so, a ≡ -k (mod m), meaning Mod[a, m] = m - k (when k > 0) or -k (when k <= 0).
fn find_mod_from_integer_assumption(
  a: &Expr,
  m_val: i128,
  assumption: &Expr,
) -> Option<Expr> {
  match assumption {
    Expr::FunctionCall { name, args }
      if name == "Element" && args.len() == 2 =>
    {
      if let Expr::Identifier(domain) = &args[1]
        && domain == "Integers"
      {
        // Check if args[0] is (a + k) / m
        if let Some(k) = extract_linear_div_offset(&args[0], a, m_val) {
          // (a + k) / m ∈ Integers means a ≡ -k (mod m)
          // Mod[a, m] = (m - k) % m
          let result = ((m_val - k) % m_val + m_val) % m_val;
          return Some(Expr::Integer(result));
        }
      }
      None
    }
    Expr::FunctionCall { name, args } if name == "And" => {
      for arg in args {
        if let Some(result) = find_mod_from_integer_assumption(a, m_val, arg) {
          return Some(result);
        }
      }
      None
    }
    _ => None,
  }
}

/// Check if expr is (a + k) / m and return k.
/// Handles forms like: Times[Rational[1, m], Plus[a, k]] or
/// Times[Power[m, -1], Plus[a, k]]
fn extract_linear_div_offset(expr: &Expr, a: &Expr, m: i128) -> Option<i128> {
  // Try to match: Rational[1, m] * (a + k) or (a + k) / m
  // After evaluation, this may appear as Times[Rational[1, m], Plus[a, k]]
  // or BinaryOp Divide

  // Collect multiplicative factors
  let factors = collect_multiplicative_factors(expr);

  // Find the 1/m factor and the sum factor
  let mut found_inv_m = false;
  let mut sum_factor: Option<&Expr> = None;

  for f in &factors {
    if is_rational_1_over_m(f, m) || is_power_m_neg1(f, m) {
      found_inv_m = true;
    } else {
      sum_factor = Some(f);
    }
  }

  if !found_inv_m {
    return None;
  }

  let sum = sum_factor?;

  // Check if sum is a + k
  let terms = collect_additive_terms(sum);
  let a_str = expr_to_string(a);
  let mut found_a = false;
  let mut k: i128 = 0;

  for term in &terms {
    if expr_to_string(term) == a_str {
      found_a = true;
    } else if let Expr::Integer(n) = term {
      k += n;
    } else {
      return None; // Unknown term
    }
  }

  if found_a { Some(k) } else { None }
}

fn is_rational_1_over_m(expr: &Expr, m: i128) -> bool {
  matches!(
    expr,
    Expr::FunctionCall { name, args }
      if name == "Rational" && args.len() == 2
        && matches!(&args[0], Expr::Integer(1))
        && matches!(&args[1], Expr::Integer(d) if *d == m)
  )
}

fn is_power_m_neg1(expr: &Expr, m: i128) -> bool {
  matches!(
    expr,
    Expr::BinaryOp { op: BinaryOperator::Power, left, right }
      if matches!(left.as_ref(), Expr::Integer(n) if *n == m)
        && matches!(right.as_ref(), Expr::Integer(-1))
  )
}

/// Try to combine a^p * b^p → (a*b)^p when a > 0 and b > 0.
fn try_combine_power_product(
  left: &Expr,
  right: &Expr,
  info: &AssumptionInfo,
) -> Option<Expr> {
  let (base_l, exp_l) = extract_base_and_exp(left);
  let (base_r, exp_r) = extract_base_and_exp(right);

  // Same exponent, both bases positive
  if expr_to_string(&exp_l) == expr_to_string(&exp_r)
    && !matches!(&exp_l, Expr::Integer(1))
    && is_known_positive(&base_l, info)
    && is_known_positive(&base_r, info)
  {
    return Some(pow2(times2(base_l, base_r), exp_l));
  }
  None
}

/// Try to simplify nested powers (a^b)^c under assumptions.
fn try_simplify_nested_power(
  outer_base: &Expr,
  outer_exp: &Expr,
  info: &AssumptionInfo,
  assumption: &Expr,
) -> Option<Expr> {
  // (a^b)^c with -1 < b < 1 → a^(b*c)
  if let Expr::BinaryOp {
    op: BinaryOperator::Power,
    left: base,
    right: inner_exp,
  } = outer_base
    && is_var_in_open_range(inner_exp, -1, 1, info)
  {
    return Some(pow2(
      *base.clone(),
      times2(*inner_exp.clone(), refine_expr(outer_exp, info, assumption)),
    ));
  }
  None
}

/// Check algebraic comparisons under assumptions.
/// Handles cases like:
/// - a^2 - b^2 + 1 == 0 with a + b == 0 → substitute and check
/// - a^2 - a*b + b^2 >= 0 with a, b real → True (positive-definite)
/// - (x-1)^2 + (y-2)^2 < 3/2 with x^2 + y^2 <= 1 → False (geometric)
fn check_algebraic_comparison(
  expr: &Expr,
  info: &AssumptionInfo,
  assumption: &Expr,
) -> Option<bool> {
  if let Expr::Comparison {
    operands,
    operators,
  } = expr
    && operands.len() == 2
    && operators.len() == 1
  {
    let op = &operators[0];
    let left = &operands[0];
    let right = &operands[1];

    // For >= 0 comparisons: check if left - right is provably non-negative
    match op {
      ComparisonOp::GreaterEqual => {
        if matches!(right, Expr::Integer(0))
          && is_provably_nonnegative(left, info)
        {
          return Some(true);
        }
        // General: check if left - right >= 0
        let diff = minus2(left.clone(), right.clone());
        let simplified = crate::functions::calculus_ast::simplify(diff);
        if is_provably_nonnegative(&simplified, info) {
          return Some(true);
        }
      }
      ComparisonOp::Equal => {
        // Try substitution from equation assumptions
        if let Some(result) =
          check_equation_by_substitution(left, right, *op, info, assumption)
        {
          return Some(result);
        }
      }
      ComparisonOp::Less => {
        // Try substitution-based reasoning
        if let Some(result) =
          check_inequality_by_substitution(left, right, *op, info, assumption)
        {
          return Some(result);
        }
      }
      _ => {}
    }
  }
  None
}

/// Check if an expression is provably non-negative for all real values of its variables.
fn is_provably_nonnegative(expr: &Expr, info: &AssumptionInfo) -> bool {
  if is_provably_positive(expr, info) {
    return true;
  }

  match expr {
    Expr::Integer(n) => return *n >= 0,
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      left,
      right,
    } => {
      if let Expr::Integer(n) = right.as_ref()
        && n % 2 == 0
        && is_known_real(left, info)
      {
        return true;
      }
    }
    _ => {}
  }

  // Check if it's a nonnegative-definite quadratic form
  let expanded = expand_and_combine(expr);
  let terms = collect_additive_terms(&expanded);
  if let Some(true) = check_quadratic_form_nonnegative(&terms, info) {
    return true;
  }

  false
}

/// Check if a quadratic form is nonnegative-definite (>= 0 for all real values).
fn check_quadratic_form_nonnegative(
  terms: &[Expr],
  info: &AssumptionInfo,
) -> Option<bool> {
  let mut vars = std::collections::HashSet::new();
  for term in terms {
    collect_variables(term, &mut vars);
  }

  if vars.len() > 2 {
    return None;
  }
  for v in &vars {
    if !info.real_vars.contains(v) {
      return None;
    }
  }

  let vars_vec: Vec<String> = vars.into_iter().collect();

  if vars_vec.len() == 2 {
    let x = &vars_vec[0];
    let y = &vars_vec[1];
    if let Some((a, b, c, d, e, f)) =
      extract_bivariate_quadratic_coefficients(terms, x, y)
      && a >= 0
      && 4 * a * c - b * b >= 0
    {
      if d == 0 && e == 0 && f >= 0 {
        return Some(true);
      }
      let det = 4 * a * c - b * b;
      if det > 0 {
        let num = a * e * e - b * d * e + c * d * d;
        if f * det >= num {
          return Some(true);
        }
      }
    }
  } else if vars_vec.len() == 1 {
    let var = &vars_vec[0];
    if let Some((a, b, c)) = extract_quadratic_coefficients(terms, var)
      && a > 0
      && 4 * a * c >= b * b
    {
      return Some(true);
    }
  }
  None
}

/// Check if an expression is provably positive for all real values.
fn is_provably_positive(expr: &Expr, info: &AssumptionInfo) -> bool {
  match expr {
    Expr::Integer(n) if *n > 0 => return true,
    Expr::Constant(c) if matches!(c.as_str(), "Pi" | "E") => return true,
    _ => {}
  }

  // Try to recognize positive-definite quadratic forms
  // Expand and check if it's a sum of terms that are individually >= 0
  // with at least one strictly > 0
  let expanded = expand_and_combine(expr);
  let terms = collect_additive_terms(&expanded);

  // Check for pattern: sum of even-power terms + positive constant
  // e.g., x^2 - x*y + y^2 + 1
  // The quadratic form x^2 - xy + y^2 has discriminant b^2 - 4ac = 1 - 4 = -3 < 0
  // and leading coefficient > 0, so it's positive definite
  if let Some(result) = check_quadratic_form_positive(&terms, info) {
    return result;
  }

  false
}

/// Check if a sum of terms forms a positive-definite quadratic expression.
fn check_quadratic_form_positive(
  terms: &[Expr],
  info: &AssumptionInfo,
) -> Option<bool> {
  // Collect variables
  let mut vars = std::collections::HashSet::new();
  for term in terms {
    collect_variables(term, &mut vars);
  }

  // Only handle 1-2 variable cases for now
  if vars.len() > 2 {
    return None;
  }

  // Check that all vars are real
  for v in &vars {
    if !info.real_vars.contains(v) {
      return None;
    }
  }

  let vars_vec: Vec<String> = vars.into_iter().collect();

  if vars_vec.len() == 1 {
    // Single variable: check if ax^2 + bx + c with a > 0 and b^2 - 4ac < 0
    let var = &vars_vec[0];
    let (a, b, c) = extract_quadratic_coefficients(terms, var)?;
    if a > 0 && b * b - 4 * a * c < 0 {
      return Some(true);
    }
    if a > 0 && c > 0 && b * b < 4 * a * c {
      return Some(true);
    }
  } else if vars_vec.len() == 2 {
    // Two variables: check positive definiteness
    // ax^2 + bxy + cy^2 + dx + ey + f
    let x = &vars_vec[0];
    let y = &vars_vec[1];
    if let Some(coeffs) = extract_bivariate_quadratic_coefficients(terms, x, y)
    {
      let (a, b, c, d, e, f) = coeffs;
      // The quadratic form ax^2 + bxy + cy^2 is positive definite when a > 0 and 4ac - b^2 > 0
      // With linear terms: we complete the square
      // The minimum is at (x0, y0) and the minimum value must be > 0
      if a > 0 && 4 * a * c - b * b > 0 {
        // Minimum value of the quadratic form:
        // f - (4*a*e^2 - 4*b*d*e + 4*c*d^2) / (4*(4*a*c - b^2))
        // Simplified: f - (a*e^2 - b*d*e + c*d^2) / (4*a*c - b^2)
        let det = 4 * a * c - b * b;
        let num = a * e * e - b * d * e + c * d * d;
        // min_val = f - num/det, so min_val > 0 iff f*det > num
        if f * det > num {
          return Some(true);
        }
        // If no linear terms and f >= 0
        if d == 0 && e == 0 && f > 0 {
          return Some(true);
        }
        if d == 0 && e == 0 && f == 0 {
          return Some(false); // Can be zero
        }
      }
    }
  }
  None
}

/// Extract coefficients (a, b, c) from ax^2 + bx + c.
fn extract_quadratic_coefficients(
  terms: &[Expr],
  var: &str,
) -> Option<(i128, i128, i128)> {
  let mut a: i128 = 0;
  let mut b: i128 = 0;
  let mut c: i128 = 0;

  for term in terms {
    let (power, coeff) = term_var_power_and_coeff(term, var);
    let coeff_val = match &crate::functions::calculus_ast::simplify(coeff) {
      Expr::Integer(n) => *n,
      Expr::UnaryOp {
        op: UnaryOperator::Minus,
        operand,
      } if matches!(operand.as_ref(), Expr::Integer(n) if *n > 0) => {
        if let Expr::Integer(n) = operand.as_ref() {
          -n
        } else {
          return None;
        }
      }
      _ => return None,
    };
    match power {
      0 => c += coeff_val,
      1 => b += coeff_val,
      2 => a += coeff_val,
      _ => return None, // Higher degree
    }
  }

  Some((a, b, c))
}

/// Extract bivariate quadratic coefficients (a, b, c, d, e, f) from
/// ax^2 + bxy + cy^2 + dx + ey + f.
fn extract_bivariate_quadratic_coefficients(
  terms: &[Expr],
  x: &str,
  y: &str,
) -> Option<(i128, i128, i128, i128, i128, i128)> {
  let mut a: i128 = 0; // x^2
  let mut b: i128 = 0; // x*y
  let mut c: i128 = 0; // y^2
  let mut d: i128 = 0; // x
  let mut e: i128 = 0; // y
  let mut f: i128 = 0; // constant

  for term in terms {
    let (x_pow, y_pow, coeff) = term_bivariate_powers_and_coeff(term, x, y)?;
    if x_pow + y_pow > 2 {
      return None;
    }
    match (x_pow, y_pow) {
      (0, 0) => f += coeff,
      (1, 0) => d += coeff,
      (0, 1) => e += coeff,
      (2, 0) => a += coeff,
      (1, 1) => b += coeff,
      (0, 2) => c += coeff,
      _ => return None,
    }
  }

  Some((a, b, c, d, e, f))
}

/// Extract (x_power, y_power, integer_coefficient) from a term in two variables.
fn term_bivariate_powers_and_coeff(
  term: &Expr,
  x: &str,
  y: &str,
) -> Option<(i128, i128, i128)> {
  // Handle negated terms: -(expr) → negate and recurse
  if let Expr::UnaryOp {
    op: UnaryOperator::Minus,
    operand,
  } = term
  {
    let (xp, yp, c) = term_bivariate_powers_and_coeff(operand, x, y)?;
    return Some((xp, yp, -c));
  }

  let factors = collect_multiplicative_factors(term);
  let mut x_pow: i128 = 0;
  let mut y_pow: i128 = 0;
  let mut coeff: i128 = 1;

  for f in &factors {
    match f {
      Expr::Integer(n) => coeff *= n,
      Expr::Identifier(name) if name == x => x_pow += 1,
      Expr::Identifier(name) if name == y => y_pow += 1,
      // BinaryOp Power
      Expr::BinaryOp {
        op: BinaryOperator::Power,
        left,
        right,
      } => {
        if let Expr::Identifier(name) = left.as_ref()
          && let Expr::Integer(p) = right.as_ref()
        {
          if name == x {
            x_pow += p;
          } else if name == y {
            y_pow += p;
          } else {
            return None;
          }
        } else {
          return None;
        }
      }
      // FunctionCall Power[var, n]
      Expr::FunctionCall { name, args }
        if name == "Power" && args.len() == 2 =>
      {
        if let Expr::Identifier(var_name) = &args[0]
          && let Expr::Integer(p) = &args[1]
        {
          if var_name == x {
            x_pow += p;
          } else if var_name == y {
            y_pow += p;
          } else {
            return None;
          }
        } else {
          return None;
        }
      }
      Expr::UnaryOp {
        op: UnaryOperator::Minus,
        operand,
      } => {
        coeff = -coeff;
        match operand.as_ref() {
          Expr::Integer(n) => coeff *= n,
          Expr::Identifier(name) if name == x => x_pow += 1,
          Expr::Identifier(name) if name == y => y_pow += 1,
          _ => return None,
        }
      }
      _ => return None,
    }
  }

  Some((x_pow, y_pow, coeff))
}

/// Check equation by substitution from assumptions.
fn check_equation_by_substitution(
  left: &Expr,
  right: &Expr,
  _op: ComparisonOp,
  _info: &AssumptionInfo,
  assumption: &Expr,
) -> Option<bool> {
  // If assumption is an equation like a + b == 0 (meaning b = -a),
  // substitute and check if left == right
  let substitutions = extract_equation_substitutions(assumption);
  if substitutions.is_empty() {
    return None;
  }

  for (var, replacement) in &substitutions {
    let new_left = substitute_var(left, var, replacement);
    let new_right = substitute_var(right, var, replacement);

    // Use full evaluation to simplify (handles (-a)^2 → a^2 etc.)
    let new_left_eval = crate::evaluator::evaluate_expr_to_expr(&new_left)
      .unwrap_or_else(|_| expand_and_combine(&new_left));
    let new_right_eval = crate::evaluator::evaluate_expr_to_expr(&new_right)
      .unwrap_or_else(|_| expand_and_combine(&new_right));

    // Simplify left - right and check if it's a nonzero constant
    let diff = minus2(new_left_eval, new_right_eval);
    let diff_eval = crate::evaluator::evaluate_expr_to_expr(&diff)
      .unwrap_or_else(|_| expand_and_combine(&diff));
    match &diff_eval {
      Expr::Integer(n) if *n != 0 => return Some(false),
      Expr::Integer(0) => return Some(true),
      _ => {}
    }
  }
  None
}

/// Check inequality by substitution from assumptions.
fn check_inequality_by_substitution(
  left: &Expr,
  right: &Expr,
  _op: ComparisonOp,
  info: &AssumptionInfo,
  assumption: &Expr,
) -> Option<bool> {
  // For patterns like (x-1)^2 + (y-2)^2 < 3/2 with x^2 + y^2 <= 1
  // Try to evaluate the maximum of left under the constraint

  // Try numeric bound checking: substitute extremes from constraints
  let ineq_constraints = extract_inequality_constraints(assumption);
  if ineq_constraints.is_empty() {
    return None;
  }

  // For the simple case: check if the LHS has a known minimum > RHS or known maximum < RHS
  // under the constraints.
  // We'll use the approach: expand left - right and check bounds.

  let diff = minus2(left.clone(), right.clone());
  let expanded = expand_and_combine(&diff);

  // If we can prove diff >= 0 under the constraints, then left < right is False
  if is_provably_nonnegative_under_constraints(&expanded, info, assumption) {
    return Some(false);
  }

  None
}

fn is_provably_nonnegative_under_constraints(
  expr: &Expr,
  info: &AssumptionInfo,
  assumption: &Expr,
) -> bool {
  // Expand and try to show it's non-negative
  // Strategy: substitute constraint bounds and check
  let expanded = expand_and_combine(expr);

  // Check if it's directly non-negative
  if is_provably_nonnegative(&expanded, info) {
    return true;
  }

  // For x^2 + y^2 <= 1: substitute x^2 + y^2 with max value (1)
  // and check remaining terms
  // Try: given a <= constraint (like x^2 + y^2 <= 1),
  // check if expr >= 0 when substituting the constraint bound.

  // Extract comparison constraints
  let constraints = extract_inequality_constraints(assumption);
  for (lhs, rhs, _is_leq) in &constraints {
    // Try substituting lhs = rhs (upper bound) in the expression
    let lhs_str = expr_to_string(lhs);
    let rhs_str = expr_to_string(rhs);

    // Find lhs terms in the expanded expression and substitute with rhs
    let terms = collect_additive_terms(&expanded);
    let mut new_terms = Vec::new();
    let mut substituted = false;

    for term in &terms {
      let term_str = expr_to_string(term);
      if term_str == lhs_str {
        new_terms.push(rhs.clone());
        substituted = true;
      } else {
        // Check for coefficient * lhs pattern
        let factors = collect_multiplicative_factors(term);
        let mut found = false;
        let mut coeff_factors = Vec::new();
        for f in &factors {
          if !found && expr_to_string(f) == lhs_str {
            found = true;
            coeff_factors.push(rhs.clone());
          } else {
            coeff_factors.push(f.clone());
          }
        }
        if found {
          new_terms.push(build_product(coeff_factors));
          substituted = true;
        } else {
          new_terms.push(term.clone());
        }
      }
    }

    if substituted && !new_terms.is_empty() {
      let substituted_expr = build_sum(new_terms);
      let simplified = expand_and_combine(&substituted_expr);
      // For the substituted expression (upper bound), if it's >= 0,
      // then the original is also >= 0 when lhs <= rhs
      // (only works if the expression is monotonically non-decreasing in lhs)
      // Be conservative: only if it simplifies to a non-negative constant
      match &simplified {
        Expr::Integer(n) if *n >= 0 => return true,
        Expr::FunctionCall { name, args }
          if name == "Rational"
            && args.len() == 2
            && is_nonnegative_constant(&simplified) =>
        {
          return true;
        }
        _ => {}
      }
      // Also try evaluating
      if let Ok(evaled) = crate::evaluator::evaluate_expr_to_expr(&simplified) {
        match &evaled {
          Expr::Integer(n) if *n >= 0 => return true,
          _ => {
            if is_nonnegative_constant(&evaled) {
              return true;
            }
          }
        }
      }
    }

    // Also try the lhs_str in the full expression string
    let expr_str = expr_to_string(&expanded);
    if expr_str.contains(&lhs_str) {
      // Direct string substitution approach — evaluate numerically
      let sub_expr_str = expr_str.replace(&lhs_str, &rhs_str);
      if let Ok(parsed) =
        crate::evaluator::evaluate_expr_to_expr(&Expr::Identifier(sub_expr_str))
        && is_nonnegative_constant(&parsed)
      {
        return true;
      }
    }
  }

  // Strategy: Cauchy-Schwarz bound for sum-of-squares constraints.
  // For a constraint like x^2 + y^2 <= C and expression like
  // x^2 + y^2 - 2x - 4y + 7/2, decompose into quadratic + linear + constant
  // and use Cauchy-Schwarz to bound the linear part.
  check_nonneg_via_cauchy_schwarz(&expanded, &constraints)
}

/// Use Cauchy-Schwarz inequality to prove an expression is non-negative
/// under sum-of-squares constraints.
///
/// For expression `a*x^2 + c*y^2 + d*x + e*y + f` with constraint
/// `a_c*x^2 + c_c*y^2 <= C`:
/// - The excess quadratic `(a-a_c)*x^2 + (c-c_c)*y^2 >= 0`
/// - By Cauchy-Schwarz: `d*x + e*y >= -S * sqrt(Q)` where
///   `S = sqrt(d^2/a_c + e^2/c_c)` and `Q = a_c*x^2 + c_c*y^2`
/// - So expr >= `Q - S*sqrt(Q) + f`, minimize over `0 <= sqrt(Q) <= sqrt(C)`
fn check_nonneg_via_cauchy_schwarz(
  expanded: &Expr,
  constraints: &[(Expr, Expr, bool)],
) -> bool {
  let expr_terms = collect_additive_terms(expanded);
  let mut expr_vars = std::collections::HashSet::new();
  collect_variables(expanded, &mut expr_vars);

  if expr_vars.is_empty() || expr_vars.len() > 2 {
    return false;
  }

  let vars_vec: Vec<String> = expr_vars.into_iter().collect();

  for (lhs, rhs, is_leq) in constraints {
    if !*is_leq {
      continue;
    }

    let c_bound = match const_expr_to_f64(rhs) {
      Some(v) if v > 0.0 => v,
      _ => continue,
    };

    let lhs_expanded = expand_and_combine(lhs);
    let lhs_terms = collect_additive_terms(&lhs_expanded);

    if vars_vec.len() == 2 {
      let x = &vars_vec[0];
      let y = &vars_vec[1];

      let Some((a_c, b_c, c_c, d_c, e_c, f_c)) =
        extract_bivariate_quadratic_f64(&lhs_terms, x, y)
      else {
        continue;
      };

      // Constraint LHS must be a pure sum of squares
      if a_c <= 0.0
        || c_c <= 0.0
        || b_c.abs() > 1e-10
        || d_c.abs() > 1e-10
        || e_c.abs() > 1e-10
        || f_c.abs() > 1e-10
      {
        continue;
      }

      let Some((a_e, b_e, c_e, d_e, e_e, f_e)) =
        extract_bivariate_quadratic_f64(&expr_terms, x, y)
      else {
        continue;
      };

      // Expression quadratic part must dominate the constraint's
      if a_e < a_c - 1e-10 || c_e < c_c - 1e-10 || b_e.abs() > 1e-10 {
        continue;
      }

      // S^2 for the weighted Cauchy-Schwarz bound
      let s_sq = d_e * d_e / a_c + e_e * e_e / c_c;
      let s = s_sq.sqrt();
      let t_crit = s / 2.0;
      let t_max = c_bound.sqrt();

      let min_val = if t_crit <= t_max {
        f_e - s_sq / 4.0
      } else {
        c_bound - s * t_max + f_e
      };

      if min_val >= -1e-9 {
        return true;
      }
    } else if vars_vec.len() == 1 {
      let x = &vars_vec[0];
      let y_dummy = "";

      let Some((a_c, _, _, d_c, _, f_c)) =
        extract_bivariate_quadratic_f64(&lhs_terms, x, y_dummy)
      else {
        continue;
      };

      if a_c <= 0.0 || d_c.abs() > 1e-10 || f_c.abs() > 1e-10 {
        continue;
      }

      let Some((a_e, _, _, d_e, _, f_e)) =
        extract_bivariate_quadratic_f64(&expr_terms, x, y_dummy)
      else {
        continue;
      };

      if a_e < a_c - 1e-10 {
        continue;
      }

      let s_sq = d_e * d_e / a_c;
      let s = s_sq.sqrt();
      let t_crit = s / 2.0;
      let t_max = c_bound.sqrt();

      let min_val = if t_crit <= t_max {
        f_e - s_sq / 4.0
      } else {
        c_bound - s * t_max + f_e
      };

      if min_val >= -1e-9 {
        return true;
      }
    }
  }

  false
}

/// Convert a constant expression to f64.
fn const_expr_to_f64(expr: &Expr) -> Option<f64> {
  match expr {
    Expr::Integer(n) => Some(*n as f64),
    Expr::Real(f) => Some(*f),
    Expr::FunctionCall { name, args }
      if name == "Rational" && args.len() == 2 =>
    {
      if let (Expr::Integer(num), Expr::Integer(den)) = (&args[0], &args[1]) {
        Some(*num as f64 / *den as f64)
      } else {
        None
      }
    }
    _ => None,
  }
}

/// Extract bivariate quadratic coefficients as f64.
/// Returns (a, b, c, d, e, f) for ax^2 + bxy + cy^2 + dx + ey + f.
/// Handles rational coefficients.
fn extract_bivariate_quadratic_f64(
  terms: &[Expr],
  x: &str,
  y: &str,
) -> Option<(f64, f64, f64, f64, f64, f64)> {
  let mut a = 0.0f64;
  let mut b = 0.0f64;
  let mut c = 0.0f64;
  let mut d = 0.0f64;
  let mut e = 0.0f64;
  let mut f = 0.0f64;

  for term in terms {
    let (x_pow, y_pow, coeff) =
      term_bivariate_powers_and_coeff_f64(term, x, y)?;
    if x_pow + y_pow > 2 {
      return None;
    }
    match (x_pow, y_pow) {
      (0, 0) => f += coeff,
      (1, 0) => d += coeff,
      (0, 1) => e += coeff,
      (2, 0) => a += coeff,
      (1, 1) => b += coeff,
      (0, 2) => c += coeff,
      _ => return None,
    }
  }

  Some((a, b, c, d, e, f))
}

/// Extract (x_power, y_power, f64_coefficient) from a term.
fn term_bivariate_powers_and_coeff_f64(
  term: &Expr,
  x: &str,
  y: &str,
) -> Option<(i128, i128, f64)> {
  if let Expr::UnaryOp {
    op: UnaryOperator::Minus,
    operand,
  } = term
  {
    let (xp, yp, c) = term_bivariate_powers_and_coeff_f64(operand, x, y)?;
    return Some((xp, yp, -c));
  }

  let factors = collect_multiplicative_factors(term);
  let mut x_pow: i128 = 0;
  let mut y_pow: i128 = 0;
  let mut coeff: f64 = 1.0;

  for f in &factors {
    match f {
      Expr::Integer(n) => coeff *= *n as f64,
      Expr::Real(r) => coeff *= r,
      Expr::FunctionCall { name, args }
        if name == "Rational" && args.len() == 2 =>
      {
        if let (Expr::Integer(num), Expr::Integer(den)) = (&args[0], &args[1]) {
          coeff *= *num as f64 / *den as f64;
        } else {
          return None;
        }
      }
      Expr::Identifier(name) if name == x => x_pow += 1,
      Expr::Identifier(name) if !y.is_empty() && name == y => y_pow += 1,
      Expr::BinaryOp {
        op: BinaryOperator::Power,
        left,
        right,
      } => {
        if let Expr::Identifier(name) = left.as_ref()
          && let Expr::Integer(p) = right.as_ref()
        {
          if name == x {
            x_pow += p;
          } else if !y.is_empty() && name == y {
            y_pow += p;
          } else {
            return None;
          }
        } else {
          return None;
        }
      }
      Expr::FunctionCall { name, args }
        if name == "Power" && args.len() == 2 =>
      {
        if let Expr::Identifier(var_name) = &args[0]
          && let Expr::Integer(p) = &args[1]
        {
          if var_name == x {
            x_pow += p;
          } else if !y.is_empty() && var_name == y {
            y_pow += p;
          } else {
            return None;
          }
        } else {
          return None;
        }
      }
      Expr::UnaryOp {
        op: UnaryOperator::Minus,
        operand,
      } => {
        coeff = -coeff;
        match operand.as_ref() {
          Expr::Integer(n) => coeff *= *n as f64,
          Expr::Identifier(name) if name == x => x_pow += 1,
          Expr::Identifier(name) if !y.is_empty() && name == y => y_pow += 1,
          _ => return None,
        }
      }
      _ => return None,
    }
  }

  Some((x_pow, y_pow, coeff))
}

/// Extract inequality constraints from assumptions.
/// Returns (lhs, rhs, is_leq) for lhs <= rhs or lhs < rhs.
fn extract_inequality_constraints(
  assumption: &Expr,
) -> Vec<(Expr, Expr, bool)> {
  let mut result = Vec::new();
  extract_inequality_constraints_inner(assumption, &mut result);
  result
}

fn extract_inequality_constraints_inner(
  assumption: &Expr,
  result: &mut Vec<(Expr, Expr, bool)>,
) {
  match assumption {
    Expr::Comparison {
      operands,
      operators,
    } if operands.len() == 2 && operators.len() == 1 => match &operators[0] {
      ComparisonOp::LessEqual => {
        result.push((operands[0].clone(), operands[1].clone(), true));
      }
      ComparisonOp::Less => {
        result.push((operands[0].clone(), operands[1].clone(), false));
      }
      ComparisonOp::GreaterEqual => {
        result.push((operands[1].clone(), operands[0].clone(), true));
      }
      ComparisonOp::Greater => {
        result.push((operands[1].clone(), operands[0].clone(), false));
      }
      _ => {}
    },
    Expr::FunctionCall { name, args } if name == "And" => {
      for arg in args {
        extract_inequality_constraints_inner(arg, result);
      }
    }
    _ => {}
  }
}

/// Extract equation substitutions from assumption.
/// E.g., a + b == 0 → b = -a.
fn extract_equation_substitutions(assumption: &Expr) -> Vec<(String, Expr)> {
  let mut result = Vec::new();
  extract_equation_substitutions_inner(assumption, &mut result);
  result
}

fn extract_equation_substitutions_inner(
  assumption: &Expr,
  result: &mut Vec<(String, Expr)>,
) {
  match assumption {
    Expr::Comparison {
      operands,
      operators,
    } if operands.len() == 2
      && operators.len() == 1
      && matches!(operators[0], ComparisonOp::Equal) =>
    {
      // Try to solve for a variable
      // Simple case: a + b == 0 → b = -a
      let lhs = &operands[0];
      let rhs = &operands[1];

      if matches!(rhs, Expr::Integer(0)) {
        // lhs == 0, try to isolate a variable
        let terms = collect_additive_terms(lhs);
        for (i, term) in terms.iter().enumerate() {
          if let Expr::Identifier(var_name) = term {
            // var = -(sum of other terms)
            let other_terms: Vec<Expr> = terms
              .iter()
              .enumerate()
              .filter(|(j, _)| *j != i)
              .map(|(_, t)| negate_term(t))
              .collect();
            if other_terms.len() == 1 {
              result.push((var_name.clone(), other_terms[0].clone()));
            } else if !other_terms.is_empty() {
              result.push((var_name.clone(), build_sum(other_terms)));
            }
          }
        }
      }
    }
    Expr::FunctionCall { name, args } if name == "And" => {
      for arg in args {
        extract_equation_substitutions_inner(arg, result);
      }
    }
    _ => {}
  }
}

/// Substitute a variable with a replacement expression.
fn substitute_var(expr: &Expr, var: &str, replacement: &Expr) -> Expr {
  match expr {
    Expr::Identifier(name) if name == var => replacement.clone(),
    Expr::BinaryOp { op, left, right } => binop(
      *op,
      substitute_var(left, var, replacement),
      substitute_var(right, var, replacement),
    ),
    Expr::UnaryOp { op, operand } => Expr::UnaryOp {
      op: *op,
      operand: Box::new(substitute_var(operand, var, replacement)),
    },
    Expr::FunctionCall { name, args } => Expr::FunctionCall {
      name: name.clone(),
      args: args
        .iter()
        .map(|a| substitute_var(a, var, replacement))
        .collect(),
    },
    Expr::List(items) => Expr::List(
      items
        .iter()
        .map(|i| substitute_var(i, var, replacement))
        .collect(),
    ),
    Expr::Comparison {
      operands,
      operators,
    } => Expr::Comparison {
      operands: operands
        .iter()
        .map(|o| substitute_var(o, var, replacement))
        .collect(),
      operators: operators.clone(),
    },
    _ => expr.clone(),
  }
}

// ─── Simplify ───────────────────────────────────────────────────────

/// Simplify[expr] or Simplify[expr, Assumptions -> cond] - User-facing simplification
/// Simplify `expr` with every opaque subexpression (`f[1]`, `q[[1]]`,
/// `Sin[a]`, …) standing in as a fresh symbol, so the polynomial machinery
/// treats it as the plain variable it behaves like, and put them back
/// afterwards. `(f[1] f[2] - f[2]^2)/(f[1] - f[2])` then collapses to
/// `f[2]`, the way `(a b - b^2)/(a - b)` collapses to `b`.
///
/// `None` when there is nothing to abstract, or when the abstracted attempt
/// came back unchanged. The caller decides whether to keep the result, by
/// leaf count — Simplify's own "smaller is better" criterion — so this can
/// only ever improve on the direct attempt.
fn simplify_via_opaque_atoms(expr: &Expr) -> Option<Expr> {
  // Only a quotient sharing an opaque subexpression between numerator and
  // denominator can gain anything here, and the retry costs a whole second
  // simplification pass — so nothing else pays for it.
  if !super::helpers::shares_opaque_atom_across_quotient(expr) {
    return None;
  }
  let mut atoms = Vec::new();
  super::helpers::opaque_atoms(expr, &mut atoms);
  if atoms.is_empty() {
    return None;
  }
  // `$` cannot appear in a symbol read from Wolfram source, so these
  // stand-ins cannot collide with anything already in the expression.
  let names: Vec<Expr> = (0..atoms.len())
    .map(|i| Expr::Identifier(format!("Woxi$simplify${i}")))
    .collect();
  let mut abstracted = expr.clone();
  for (atom, name) in atoms.iter().zip(&names) {
    abstracted = super::solve::substitute_expr(&abstracted, atom, name);
  }
  let simplified = simplify_expr_with_together(&abstracted);
  if expr_to_string(&simplified) == expr_to_string(&abstracted) {
    return None;
  }
  let mut restored = simplified;
  for (atom, name) in atoms.iter().zip(&names) {
    restored = super::solve::substitute_expr(&restored, name, atom);
  }
  Some(restored)
}

/// The single assumption that the positional assumptions and an
/// `Assumptions -> …` option of Simplify / FullSimplify / Refine stand for,
/// and whether `ComplexityFunction -> LeafCount` was given. wolframscript:
///   `f[expr, asn]`                — adds asn to $Assumptions
///   `f[expr, Assumptions -> asn]` — replaces $Assumptions
///   `f[expr, p1, …, Assumptions -> override]`
///                                 — replaces $Assumptions and AND-s in the
///                                   positional assumptions
fn combine_assumption_args(rest: &[Expr]) -> (Expr, bool) {
  let mut override_asn: Option<Expr> = None;
  let mut positional: Vec<Expr> = Vec::new();
  let mut leaf_count_complexity = false;
  for a in rest {
    if let Expr::Rule {
      pattern,
      replacement,
    } = a
    {
      if matches!(pattern.as_ref(), Expr::Identifier(n) if n == "Assumptions") {
        override_asn = Some(replacement.as_ref().clone());
        continue;
      }
      // Recognize Simplify-specific options as options, not assumptions.
      // `ComplexityFunction -> LeafCount` switches the cost metric to
      // raw leaf count (so e.g. `Log[1048576]` beats `20*Log[2]`).
      if matches!(pattern.as_ref(), Expr::Identifier(n) if n == "ComplexityFunction")
      {
        if matches!(replacement.as_ref(), Expr::Identifier(n) if n == "LeafCount")
        {
          leaf_count_complexity = true;
        }
        continue;
      }
    }
    positional.push(a.clone());
  }
  let combined = match (override_asn, positional.len()) {
    (Some(o), 0) => rule_expr(id_expr("Assumptions"), o),
    (Some(o), _) => {
      let mut and_args = vec![o];
      and_args.extend(positional);
      rule_expr(id_expr("Assumptions"), call("And", and_args))
    }
    (None, 1) => positional.into_iter().next().unwrap(),
    (None, _) => call("And", positional),
  };
  (combined, leaf_count_complexity)
}

/// A square root of a sum of numbers (`Sqrt[5/8 - Sqrt[5]/8]`), alone or as
/// a factor, keeps its fractions where a common denominator under it gains
/// nothing.
fn keep_numeric_root(original: &Expr, simplified: Expr) -> Expr {
  let root_of_sum = |f: &Expr| {
    crate::functions::predicate_ast::is_numeric_q(f)
      && crate::functions::symbolic_sums::as_power(f).is_some_and(
        |(base, exponent)| {
          matches!(
            crate::functions::math_ast::expr_to_rational(&exponent),
            Some((1 | -1, 2))
          ) && collect_additive_terms(&base).len() > 1
        },
      )
  };
  let factors = collect_multiplicative_factors(original);
  let roots = factors.iter().filter(|f| root_of_sum(f)).count();
  let plain = factors.iter().all(|f| {
    root_of_sum(f) || matches!(f, Expr::Identifier(_) | Expr::Integer(_))
  });
  if roots != 1 || !plain {
    return simplified;
  }
  let shown = crate::evaluator::evaluate_expr_to_expr(&simplified)
    .unwrap_or_else(|_| simplified.clone());
  // (A square taken out whole leaves a plain sum: `Sqrt[2 - Sqrt[3]]/2`.)
  let fraction_under_root =
    collect_multiplicative_factors(&shown).iter().any(|f| {
      crate::functions::symbolic_sums::as_power(f).is_some_and(|(base, _)| {
        collect_multiplicative_factors(&base).len() > 1
      })
    });
  // (`1/(6 Sqrt[3])` among the terms is worth a tie.)
  let inverse_root = crate::syntax::expr_to_string(original).contains("*Sqrt[");
  let (before, after) =
    (wl_simplify_count(original), wl_simplify_count(&shown));
  if before < after || before == after && fraction_under_root && !inverse_root {
    original.clone()
  } else {
    simplified
  }
}

pub fn simplify_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let simplified = simplify_ast_any(args)?;
  let simplified = (!super::gaussian_factor::has_complex_number(&simplified))
    .then(|| super::cancel::cancel_exponentials(&simplified))
    .flatten()
    .filter(|e| wl_simplify_count(e) < wl_simplify_count(&simplified))
    .unwrap_or(simplified);
  Ok(match args.first() {
    Some(original) => keep_numeric_root(original, simplified),
    None => simplified,
  })
}

fn simplify_ast_any(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if is_own_assumption(args) {
    return Ok(bool_expr(true));
  }
  if args.is_empty() {
    return Err(InterpreterError::EvaluationError(
      "Simplify expects at least 1 argument".into(),
    ));
  }
  // 2+ args: collect positional assumptions and (optional) `Assumptions
  // -> …` override into a single combined assumption and run the
  // single-assumption path. wolframscript:
  //   `Simplify[expr, asn]`                — adds asn to $Assumptions
  //   `Simplify[expr, Assumptions -> asn]` — replaces $Assumptions
  //   `Simplify[expr, p1, …, Assumptions -> override]`
  //                                        — replaces $Assumptions and
  //                                          AND-s in the positional
  //                                          assumptions
  if args.len() >= 2 {
    let (combined, leaf_count_complexity) = combine_assumption_args(&args[1..]);
    if leaf_count_complexity {
      let base = simplify_expr_with_together(&args[0]);
      let base = apply_active_assumptions(&base);
      return Ok(simplify_for_leaf_count(&base));
    }
    return Ok(simplify_with_assumptions(&args[0], &combined, false));
  }
  // Single argument: consult $Assumptions from the environment (e.g. set by
  // Assuming[...]) and apply refinement if any are active. Thread over Lists
  // so each element runs through the full simplifier pipeline (Together,
  // Expand, Factor candidates) rather than getting the candidates evaluated
  // on the list as a whole — that way `Simplify[LeastSquares[...]]` collapses
  // each component to its canonical form just like `Simplify[component]`.
  // A rule simplifies both of its sides (`Simplify[x -> (a + a)/2]` is
  // `x -> a`), so lists of coefficient rules simplify entry by entry.
  // Function arguments are simplified on their own first, keeping each only
  // when it shrinks, so equal arguments written differently meet:
  // `Cos[y - x (2 y - 1)] - Cos[x + y - 2 x y]` is `0`.
  if !ARGUMENTS_SIMPLIFIED.get() {
    let _guard = ArgumentsSimplifiedGuard::set();
    if let Some(rewritten) = simplify_function_arguments(&args[0])
      && let Ok(evaluated) = crate::evaluator::evaluate_expr_to_expr(&rewritten)
    {
      return simplify_ast(&[evaluated]);
    }
  }
  if let Some(radical) = root_as_radical(&args[0]) {
    return Ok(radical);
  }
  // A number before a power of a sum of reciprocals changes nothing about
  // the power: `(1/x + 1/y)^2/2`.
  {
    let factors = super::collect_multiplicative_factors(&args[0]);
    let (numbers, rest): (Vec<Expr>, Vec<Expr>) = factors
      .into_iter()
      .partition(crate::functions::predicate_ast::is_numeric_q);
    if let [power] = rest.as_slice()
      && !numbers.is_empty()
      && let Some((base, Expr::Integer(2..))) =
        crate::functions::symbolic_sums::as_power(power)
      && let terms = super::coefficient::collect_additive_terms(&base)
      && terms.len() > 1
      && terms.iter().all(|t| {
        !matches!(super::together::extract_num_den(t).1, Expr::Integer(_))
      })
      && let Ok(simple) = simplify_ast(std::slice::from_ref(power))
      && crate::evaluator::expr_equal(&simple, power)
    {
      return Ok(args[0].clone());
    }
  }
  if let Some(rewritten) = log_of_small_powers(&args[0]) {
    return simplify_ast(&[rewritten]);
  }
  if let Expr::Rule {
    pattern,
    replacement,
  } = &args[0]
  {
    let lhs = simplify_ast(std::slice::from_ref(pattern.as_ref()))?;
    let rhs = simplify_ast(std::slice::from_ref(replacement.as_ref()))?;
    return Ok(Expr::Rule {
      pattern: Box::new(lhs),
      replacement: Box::new(rhs),
    });
  }
  if let Expr::List(items) = &args[0] {
    let simplified_items: Vec<Expr> = items
      .iter()
      .map(|item| {
        if matches!(item, Expr::Rule { .. }) {
          return simplify_ast(std::slice::from_ref(item))
            .unwrap_or_else(|_| item.clone());
        }
        if let Ok(Some(folded)) =
          crate::functions::piecewise_combine::fold_piecewise(item)
        {
          simplify_piecewise_values(&folded, true)
        } else {
          settle_quotient_form(
            item,
            Some(finishing_passes(item, simplify_expr_with_together(item)))
              .filter(|e| !is_product_as_short_as(item, e))
              .unwrap_or_else(|| item.clone()),
          )
        }
      })
      .collect();
    let assumed =
      apply_active_assumptions(&Expr::List(simplified_items.into()));
    return Ok(assumed);
  }
  // Arithmetic over interval Piecewise parts folds into one Piecewise
  // whose values are simplified and listed in canonical order.
  if let Some(folded) =
    crate::functions::piecewise_combine::fold_piecewise(&args[0])?
  {
    return Ok(simplify_piecewise_values(&folded, true));
  }
  // A Piecewise simplifies case by case.
  if matches!(&args[0], Expr::FunctionCall { name, .. } if name == "Piecewise")
  {
    return Ok(simplify_piecewise_values(&args[0], false));
  }
  // The sides of an equation are in simplest form one by one: bringing the
  // terms of `1/a + 1/b == 0` together makes it no simpler.
  if is_exact_equation(&args[0]) {
    return Ok(apply_active_assumptions(&simplify_expr(&args[0])));
  }
  let mut simplified = simplify_expr_with_together(&args[0]);
  // The pipeline is infallible; a `TimeConstrained` limit that ran out
  // during a phase aborts between phases.
  crate::evaluator::check_limits()?;
  // Folding double angles first can expose a simpler form than folding the
  // pipeline's (possibly refactored) result afterwards:
  // `2 Pi/7 - 2 Cos[Pi/7] Sin[Pi/7]` -> `2 Pi/7 - Cos[3 Pi/14]`.
  if let Some(prefolded) = try_double_angles(&args[0]) {
    let alt = simplify_expr_with_together(&prefolded);
    if leaf_count(&alt) < leaf_count(&simplified) {
      simplified = alt;
    }
  }
  if let Some(alt) =
    trig_expand_candidate(&args[0], &simplified, &simplify_expr_with_together)
  {
    simplified = alt;
  }
  crate::evaluator::check_limits()?;
  let assumed = apply_active_assumptions(&simplified);
  // Retry with the opaque parts abstracted, and keep it only when it comes
  // back genuinely simpler than both the direct attempt and the input —
  // Simplify's own criterion (see `simplify_via_opaque_atoms`). The
  // stand-in symbols do not sort where the subexpressions they replace do,
  // so an abstracted round trip that simplifies nothing still comes back
  // with its factors reordered; the strict comparison keeps those out.
  let assumed = match simplify_via_opaque_atoms(&args[0]) {
    Some(alt)
      if leaf_count(&alt) < leaf_count(&assumed)
        && leaf_count(&alt) < leaf_count(&args[0]) =>
    {
      alt
    }
    _ => assumed,
  };
  crate::evaluator::check_limits()?;
  let assumed = finishing_passes(&args[0], assumed);
  let assumed = settle_quotient_form(&args[0], assumed);
  let assumed = with_unit_denominator_inverted(&assumed).unwrap_or(assumed);
  let assumed =
    super::partial_collect::partially_collected(&assumed).unwrap_or(assumed);
  let assumed = super::partial_collect::with_negative_exponentials(&assumed)
    .unwrap_or(assumed);
  // What is written shorter already stays: `1 + (a + b) x`.
  let assumed = if current_assumptions().is_none()
    && super::partial_collect::is_integer_sum(&args[0])
    && wl_simplify_count(&args[0]) < wl_simplify_count(&assumed)
  {
    args[0].clone()
  } else {
    assumed
  };
  let assumed = current_assumptions()
    .and_then(|a| merge_positive_logs(&assumed, &extract_assumption_info(&a)))
    .unwrap_or(assumed);
  // A product multiplied out to something no simpler stays as it is.
  let assumed = if current_assumptions().is_none()
    && is_product_as_short_as(&args[0], &assumed)
  {
    args[0].clone()
  } else {
    assumed
  };
  // If simplification exposed a singularity like `0^(-1)` (e.g. after
  // canceling `Sin[x]^2 + Cos[x]^2 − 1`), re-evaluate so it collapses to
  // `ComplexInfinity`. Limited to this pattern to avoid re-canonicalizing
  // other Plus/Times orderings the simplifier has already settled on.
  if contains_zero_negative_power(&assumed) {
    return crate::evaluator::evaluate_expr_to_expr(&assumed).or(Ok(assumed));
  }
  Ok(assumed)
}

/// `c/(p + q Sqrt[d])` as `c (p - q Sqrt[d])` or its negative when
/// `p^2 - q^2 d` is 1 or -1 and the product is simpler:
/// `a/(1 + Sqrt[2])` is `(-1 + Sqrt[2])*a`.
fn with_unit_denominator_inverted(e: &Expr) -> Option<Expr> {
  let (num, den) = super::together::extract_num_den(e);
  let factors = super::together::flatten_times_args(std::slice::from_ref(&den));
  let (at, conjugate) = factors.iter().enumerate().find_map(|(i, f)| {
    let terms = super::coefficient::collect_additive_terms(f);
    let [a, b] = &terms[..] else {
      return None;
    };
    let (p, root) = match (a, b) {
      (Expr::Integer(p), root) | (root, Expr::Integer(p)) => (*p, root),
      _ => return None,
    };
    let square = crate::evaluator::evaluate_expr_to_expr(&pow2(
      root.clone(),
      Expr::Integer(2),
    ))
    .ok()?;
    let Expr::Integer(square) = square else {
      return None;
    };
    let norm = p.checked_mul(p)?.checked_sub(square)?;
    if norm.abs() != 1 {
      return None;
    }
    // norm (p - root)
    Some((
      i,
      plus(vec![
        Expr::Integer(norm * p),
        times2(Expr::Integer(-norm), root.clone()),
      ]),
    ))
  })?;
  let conjugate = crate::evaluator::evaluate_expr_to_expr(&conjugate).ok()?;
  let mut rest = factors;
  rest.remove(at);
  let quotient = |conjugate: Expr, sign: i128| {
    let mut parts = vec![conjugate, num.clone()];
    if sign < 0 {
      parts.insert(0, Expr::Integer(-1));
    }
    parts.extend(rest.iter().map(|f| pow2(f.clone(), Expr::Integer(-1))));
    crate::evaluator::evaluate_expr_to_expr(&times(parts)).ok()
  };
  let negated = crate::evaluator::evaluate_expr_to_expr(&call1(
    "Expand",
    times2(Expr::Integer(-1), conjugate.clone()),
  ))
  .ok()?;
  [quotient(conjugate, 1)?, quotient(negated, -1)?]
    .into_iter()
    .min_by_key(wl_simplify_count)
    .filter(|best| wl_simplify_count(best) < wl_simplify_count(e))
}

/// The form of the quotient `result` that `Simplify[input]` gives when the
/// denominator is the one of `input` up to factoring: of the factored and the
/// expanded denominator, and of the numerator and the denominator as they were
/// written, the one with the smallest `SimplifyCount`.
fn settle_quotient_form(input: &Expr, result: Expr) -> Expr {
  // A result that differs in nothing but exact fractions turned into machine
  // numbers is no simplification.
  if crate::syntax::contains_inexact(input)
    && !crate::evaluator::expr_equal(input, &result)
    && let Ok(numeric) =
      crate::functions::math_ast::n_ast(std::slice::from_ref(input))
    && crate::functions::math_ast::n_ast(std::slice::from_ref(&result))
      .is_ok_and(|n| crate::evaluator::expr_equal(&n, &numeric))
  {
    return input.clone();
  }
  use super::coefficient::collect_additive_terms;
  use super::factor::factor_ast;
  use super::together::{extract_num_den, flatten_times_args};
  use std::slice::from_ref;
  let factors_of = |e: &Expr| flatten_times_args(from_ref(e));
  let is_number =
    |e: &Expr| crate::functions::math_ast::expr_to_rational(e).is_some();
  let has_number = |e: &Expr| factors_of(e).iter().any(is_number);
  let non_numeric =
    |e: &Expr| factors_of(e).iter().filter(|f| !is_number(f)).count();
  let is_polynomial = |e: &Expr| {
    let mut vars = std::collections::HashSet::new();
    collect_variables(e, &mut vars);
    !vars.is_empty()
      && vars
        .iter()
        .all(|v| super::polynomial_q::is_polynomial(e, v))
  };
  let same = |a: &Expr, b: &Expr| {
    matches!(
      expand_and_combine(&minus2(a.clone(), b.clone())),
      Expr::Integer(0)
    )
  };
  let starts_negative = |e: &Expr| {
    collect_additive_terms(e).first().is_some_and(|term| {
      matches!(
        term,
        Expr::UnaryOp {
          op: UnaryOperator::Minus,
          ..
        }
      ) || factors_of(term).iter().any(|f| {
        crate::functions::math_ast::expr_to_rational(f)
          .is_some_and(|(n, _)| n < 0)
      })
    })
  };
  let count = wl_quotient_simplify_count;

  let (input_num, input_den) = extract_num_den(input);
  let (num, den) = extract_num_den(&result);
  // Factors with roots stay factors where that is shorter.
  if !is_polynomial(&input_den)
    && non_numeric(&input_den) > 1
    && non_numeric(&den) == 1
    && same(&den, &input_den)
    && same(&num, &input_num)
    && count(&num, &input_den) < count(&num, &den)
    && let Ok(written) = crate::evaluator::evaluate_expr_to_expr(
      &crate::helpers::div2(num.clone(), input_den.clone()),
    )
  {
    return written;
  }
  if !is_polynomial(&den)
    || !is_polynomial(&input_den)
    || collect_additive_terms(&expand_and_combine(&den)).len() < 2
  {
    return result;
  }
  let quotient = |num: &Expr, den: &Expr| {
    crate::evaluator::evaluate_expr_to_expr(&crate::helpers::div2(
      num.clone(),
      den.clone(),
    ))
    .unwrap_or_else(|_| result.clone())
  };
  let same_quotient = same(&den, &input_den) && same(&num, &input_num);
  let written_factored = non_numeric(&input_den) > 1;

  if has_number(&den) || (has_number(&input_den) && !written_factored) {
    let Ok(factored) = factor_ast(from_ref(&den)) else {
      return result;
    };
    // `4 (x + x^2)` is no form that is tried, only `4 x + 4 x^2` and
    // `4 x (1 + x)` are.
    let expanded = expand_and_combine(&den);
    if non_numeric(&factored) > 1
      && (!is_number(&num) || matches!(num, Expr::Integer(1)))
      && !collect_additive_terms(&expanded).iter().any(is_number)
      && !(non_numeric(&den) > 1 && starts_negative(&expanded))
    {
      let shorter = if count(&num, &expanded) <= count(&num, &factored) {
        &expanded
      } else {
        &factored
      };
      let chosen = quotient(&num, shorter);
      // A factor that both parts still shared is gone now.
      return if same(&extract_num_den(&chosen).1, &den) {
        chosen
      } else {
        settle_quotient_form(&chosen, chosen.clone())
      };
    }
    // `1/(4 x + 4 y)` counts as much as `1/(4 (x + y))` and stays.
    if !written_factored {
      return if !same_quotient
        || has_number(&input_den)
        || count(&num, &input_den) > count(&num, &factored)
      {
        result
      } else {
        quotient(&num, &input_den)
      };
    }
  }
  if !same_quotient {
    return result;
  }

  // A numerator that is a sum (or a power of one) as written stays a sum
  // unless a product is simpler, and the other way round.
  let (written, given) = (non_numeric(&input_num), non_numeric(&num));
  let num_changed = if written == 1 && given > 1 {
    count(&input_num, &den) <= count(&num, &den)
  } else if written > 1 && given == 1 && is_polynomial(&input_num) {
    let saved = count(&num, &den) - count(&input_num, &den);
    saved > 0 || (saved == 0 && !starts_negative(&num))
  } else {
    false
  };
  let num = if num_changed { input_num } else { num };

  // A numeric factor that was written in front of the others stays there.
  let (content, den_factors): (Vec<Expr>, Vec<Expr>) =
    factors_of(if written_factored { &input_den } else { &den })
      .into_iter()
      .partition(is_number);
  let factored = if den_factors.len() > 1 {
    times(den_factors)
  } else {
    match factor_ast(from_ref(&den)) {
      Ok(f) if non_numeric(&f) > 1 => f,
      _ if num_changed => return quotient(&num, &den),
      _ => return result,
    }
  };
  let expanded = expand_and_combine(&factored);
  // `x + x^2` is weighed against `x (1 + x)` where the sign is settled.
  if !written_factored
    && !collect_additive_terms(&expanded).iter().any(is_number)
  {
    return if num_changed {
      quotient(&num, &den)
    } else {
      result
    };
  }
  let saved = count(&num, &factored) - count(&num, &expanded);
  // A numerator that is a product with a sum in it, or a sum that starts with
  // a negative term, has to save more, as has such a denominator.
  let num_factors = factors_of(&num);
  let is_sum = |e: &Expr| collect_additive_terms(e).len() > 1;
  let demanding_num =
    if num_factors.iter().filter(|f| !is_number(f)).count() > 1 {
      num_factors.iter().any(is_sum)
    } else {
      is_sum(&num) && starts_negative(&num)
    };
  let expand = if !written_factored {
    saved >= 0
  } else if starts_negative(&expanded) {
    let terms = collect_additive_terms(&expanded);
    saved >= 3 && terms.len() <= 3 && terms.first().is_some_and(is_number)
  } else if demanding_num {
    saved >= 3
  } else if saved == 0 {
    // On a tie the denominator as written wins over the expanded one, which
    // wins over the factors that `Factor` finds.
    factor_ast(from_ref(&factored))
      .is_ok_and(|f| non_numeric(&f) == non_numeric(&factored))
  } else {
    saved > 0
  };
  if expand && !num_changed && content.is_empty() && non_numeric(&den) == 1 {
    return result;
  }
  let chosen = if expand { expanded } else { factored };
  let mut factors = content;
  factors.push(chosen);
  let chosen = times(factors);
  if !num_changed && expr_to_string(&chosen) == expr_to_string(&den) {
    return result;
  }
  quotient(&num, &chosen)
}

/// The whole-expression rewrites that close every `Simplify` and
/// `FullSimplify` call (with or without assumptions), so `FullSimplify` is
/// never weaker than `Simplify`: `FullSimplify[Log[2] + Log[3] - Log[6]]`
/// is `0` just as `Simplify`'s is.
/// The sides of an equation or an inequality stay sums where a product is no
/// simpler: `x + x^2 == 3*y`, although `Simplify[x + x^2]` is `x*(1 + x)`.
fn with_expanded_sides(expr: &Expr) -> Option<Expr> {
  let Expr::Comparison {
    operands,
    operators,
  } = expr
  else {
    return None;
  };
  let mut changed = false;
  let operands = operands
    .iter()
    .map(|side| {
      let factors =
        crate::functions::polynomial_ast::collect_multiplicative_factors(side);
      let sum = |f: &Expr| {
        crate::functions::polynomial_ast::collect_additive_terms(f).len() > 1
      };
      if factors.len() < 2 || !factors.iter().any(sum) {
        return side.clone();
      }
      match crate::evaluator::evaluate_function_call_ast(
        "Expand",
        std::slice::from_ref(side),
      ) {
        Ok(expanded)
          if wl_simplify_count(&expanded) <= wl_simplify_count(side) =>
        {
          changed = true;
          expanded
        }
        _ => side.clone(),
      }
    })
    .collect();
  changed.then(|| Expr::Comparison {
    operands,
    operators: operators.clone(),
  })
}

fn finishing_passes(input: &Expr, expr: Expr) -> Expr {
  if let Some(quotient) = as_shorter_quotient(input) {
    return quotient;
  }
  // wolframscript merges integer-base logs (whether standalone like
  // `2 Log[2]` -> `Log[4]` or summed like `Log[2]+Log[3]` -> `Log[6]`) into
  // a single Log when that reduces its digit-aware complexity measure.
  let expr = try_merge_logs(&expr).unwrap_or(expr);
  let expr = merge_logs_in_factors(&expr);
  let expr = try_double_angles(&expr).unwrap_or(expr);
  let expr = try_radical_square_content(&expr).unwrap_or(expr);
  let expr = minus_before_quotient(&expr).unwrap_or(expr);
  let expr = minus_into_sum(input, &expr).unwrap_or(expr);
  let expr = with_expanded_sides(&expr).unwrap_or(expr);
  // Idempotence for And/Or of repeated predicates that BooleanMinimize leaves
  // opaque: Simplify[a > 2 && a > 2] -> a > 2, Simplify[a == 1 || a == 1] ->
  // a == 1. Only collapses when every operand of a connective is identical,
  // where the surviving order is unambiguous.
  let expr = collapse_duplicate_boolean(&expr);
  let expr = super::condition_sets::combine_conditions(&expr).unwrap_or(expr);
  let expr =
    crate::functions::math_ast::trig_powers::trig_sum_as_powers(&expr, true)
      .filter(|powers| wl_simplify_count(powers) <= wl_simplify_count(&expr))
      .unwrap_or(expr);
  let expr = factored_constant(&expr).unwrap_or(expr);
  let expr = with_simpler_fractions(&expr).unwrap_or(expr);
  let expr = half_angle_power(&expr)
    .filter(|power| half_angle_is_simpler(power, &expr))
    .unwrap_or(expr);
  // A Boolean expression gets minimized when that reduces the leaf count —
  // the same cost model wolframscript uses: Simplify[a && a] -> a,
  // Simplify[(a || b) && (a || !b)] -> a, but Xor/Implies stay because their
  // minimized (DNF) form is larger.
  match try_boolean_minimize(&expr) {
    Some(minimized) => {
      super::condition_sets::combine_conditions(&minimized).unwrap_or(minimized)
    }
    None => expr,
  }
}

thread_local! {
  /// Set while `with_simpler_fractions` simplifies a quotient, which would
  /// come apart into the same sum again.
  static JOINING_FRACTIONS: std::cell::Cell<bool> =
    const { std::cell::Cell::new(false) };
  /// Set in `FullSimplify`.
  static FULL_SIMPLIFYING: std::cell::Cell<bool> =
    const { std::cell::Cell::new(false) };
}

/// The value of `e`, if there is one.
fn evaluated(e: &Expr) -> Option<Expr> {
  crate::evaluator::evaluate_expr_to_expr(e).ok()
}

fn polynomial_in_all(e: &Expr) -> bool {
  let mut vars = std::collections::HashSet::new();
  collect_variables(e, &mut vars);
  vars
    .iter()
    .all(|v| super::polynomial_q::is_polynomial(e, v))
}

/// Whether `term` is a quotient of polynomials that is none itself.
fn is_polynomial_fraction(term: &Expr) -> bool {
  let (num, den) = super::together::extract_num_den(term);
  contains_symbols(&den) && polynomial_in_all(&num) && polynomial_in_all(&den)
}

/// Whether a sum is in the denominator of `term`, and not only a product of
/// powers.
fn has_sum_below(term: &Expr) -> bool {
  let (_, den) = super::together::extract_num_den(term);
  crate::syntax::expr_children(&den)
    .into_iter()
    .chain([&den])
    .any(|part| super::coefficient::collect_additive_terms(part).len() > 1)
}

/// The terms of a sum with one to four fractions, and where those are.
fn fraction_terms(expr: &Expr) -> Option<(Vec<Expr>, Vec<usize>)> {
  if JOINING_FRACTIONS.get() || crate::syntax::contains_inexact(expr) {
    return None;
  }
  let terms = super::coefficient::collect_additive_terms(expr);
  if !(2..=12).contains(&terms.len()) {
    return None;
  }
  let fractions: Vec<usize> = (0..terms.len())
    .filter(|i| is_polynomial_fraction(&terms[*i]))
    .collect();
  (1..=4)
    .contains(&fractions.len())
    .then_some((terms, fractions))
}

/// A sum as one quotient.
fn one_quotient(terms: Vec<Expr>) -> Option<Expr> {
  evaluated(&call1("Together", plus(terms))).filter(|quotient| {
    !matches!(quotient, Expr::FunctionCall { name, .. } if name == "Plus")
  })
}

/// The simpler one of `quotient` simplified as it is and with the sums in
/// its denominator multiplied out: `x (x - 2) (x + 2)` is `x (x^2 - 4)`.
fn simplified_quotient(quotient: Expr) -> Option<Expr> {
  let before = JOINING_FRACTIONS.replace(true);
  let (num, den) = super::together::extract_num_den(&quotient);
  let (sums, single): (Vec<_>, Vec<_>) =
    super::collect_multiplicative_factors(&den)
      .into_iter()
      .partition(|f| super::coefficient::collect_additive_terms(f).len() > 1);
  let expanded = evaluated(&call1("Expand", times(sums))).and_then(|sum| {
    let den = single.into_iter().chain([sum]).collect();
    evaluated(&div2(num, times(den)))
  });
  let simplified = [Some(quotient), expanded]
    .into_iter()
    .flatten()
    .filter_map(|form| simplify_ast(&[form]).ok())
    .min_by_key(wl_simplify_count);
  JOINING_FRACTIONS.set(before);
  simplified
}

/// A sum with fractions over one denominator, where that is shorter right
/// away. `FullSimplify` looks for more.
fn as_shorter_quotient(expr: &Expr) -> Option<Expr> {
  if FULL_SIMPLIFYING.get() {
    return None;
  }
  let (terms, _) = fraction_terms(expr)?;
  if !terms
    .iter()
    .all(|t| is_polynomial_fraction(t) || polynomial_in_all(t))
  {
    return None;
  }
  // (Fractions over nothing but powers stay apart.)
  let all_fractions = terms.iter().all(is_polynomial_fraction);
  if all_fractions && !terms.iter().any(has_sum_below) {
    return None;
  }
  let cost = wl_simplify_count(expr);
  let simplified = simplified_quotient(one_quotient(terms.clone())?)?;
  // (Of two forms as long, a sum of nothing but fractions stays one, and so
  // does one with powers of the variables alone below.)
  let count = wl_simplify_count(&simplified);
  let over_sums = || {
    terms
      .iter()
      .filter(|t| is_polynomial_fraction(t))
      .all(has_sum_below)
  };
  if count > cost || count == cost && (all_fractions || !over_sums()) {
    return None;
  }
  // A sum with symbols of its own can be shorter with its fractions turned
  // around, and one of fractions with only some of them together.
  let symbols = |fractions: bool| {
    let mut found = std::collections::HashSet::new();
    for term in &terms {
      if fractions && is_polynomial_fraction(term) {
        let (_, den) = super::together::extract_num_den(term);
        collect_variables(&den, &mut found);
      } else if !fractions && !is_polynomial_fraction(term) {
        collect_variables(term, &mut found);
      }
    }
    found
  };
  let symbolic = !symbols(false).is_subset(&symbols(true));
  if (symbolic || all_fractions)
    && with_simpler_fractions(expr)
      .is_some_and(|other| wl_simplify_count(&other) < count)
  {
    return None;
  }
  Some(simplified)
}

/// A sum with fractions in simpler form: some of the fractions together,
/// else a fraction over `2 - x` as the negative one over `-2 + x`.
fn with_simpler_fractions(expr: &Expr) -> Option<Expr> {
  use super::coefficient::collect_additive_terms;
  let (terms, fractions) = fraction_terms(expr)?;
  let cost = wl_simplify_count(expr);
  let shorter = |candidate: &Expr| wl_simplify_count(candidate) < cost;
  // The chosen terms as one quotient, with the rest.
  let joined = |chosen: &[usize]| -> Option<Expr> {
    let (together, rest): (Vec<_>, Vec<_>) = terms
      .iter()
      .cloned()
      .enumerate()
      .partition(|(i, _)| chosen.contains(i));
    let quotient = one_quotient(together.into_iter().map(|(_, t)| t).collect());
    let mut parts = vec![simplified_quotient(quotient?)?];
    parts.extend(rest.into_iter().map(|(_, t)| t));
    evaluated(&plus(parts))
  };
  let some_joined = (1_u32..1 << fractions.len())
    .filter(|set| set.count_ones() > 1)
    .filter_map(|set| {
      let chosen: Vec<usize> = (0..fractions.len())
        .filter(|i| set >> i & 1 == 1)
        .map(|i| fractions[i])
        .collect();
      if !chosen.iter().any(|i| has_sum_below(&terms[*i])) {
        return None;
      }
      joined(&chosen)
    })
    .filter(shorter)
    .min_by_key(wl_simplify_count);
  if some_joined.is_some() {
    return some_joined;
  }
  // The denominators turned around where that is shorter.
  let turned = |term: &Expr| -> Option<Expr> {
    let (num, den) = super::together::extract_num_den(term);
    let (base, power) = match crate::functions::symbolic_sums::as_power(&den) {
      Some((base, Expr::Integer(n))) => (base, n),
      _ => (den.clone(), 1),
    };
    if collect_additive_terms(&base).len() < 2 {
      return None;
    }
    let sign = if power % 2 == 0 { 1 } else { -1 };
    let turned_base = evaluated(&call1("Expand", neg(base)))?;
    evaluated(&times(vec![
      Expr::Integer(sign),
      num,
      pow2(turned_base, Expr::Integer(-power)),
    ]))
  };
  let parts: Vec<Expr> = terms
    .iter()
    .enumerate()
    .map(|(i, term)| {
      fractions
        .contains(&i)
        .then(|| turned(term))
        .flatten()
        .filter(|t| wl_simplify_count(t) < wl_simplify_count(term))
        .unwrap_or_else(|| term.clone())
    })
    .collect();
  evaluated(&plus(parts)).filter(shorter)
}

/// Whether the form with a half angle is no more complex; half a sum counts
/// as the sum of the halves.
fn half_angle_is_simpler(power: &Expr, expr: &Expr) -> bool {
  fn with_halves(e: &Expr) -> Expr {
    match e {
      Expr::FunctionCall { name, args }
        if args.len() == 1
          && matches!(name.as_str(), "Sin" | "Cos" | "Sinh" | "Cosh") =>
      {
        call1(name, expand_and_combine(&args[0]))
      }
      _ => crate::syntax::map_children(e, &with_halves),
    }
  }
  wl_simplify_count(&with_halves(power)) <= wl_simplify_count(expr)
}

/// `c (a - a Cos[u])^n` as a power of `Sin[u/2]`, and the like for `+` and
/// `Cosh`.
fn half_angle_power(expr: &Expr) -> Option<Expr> {
  let factors = collect_multiplicative_factors(expr);
  let (others, powers): (Vec<Expr>, Vec<Expr>) =
    factors.into_iter().partition(|f| !contains_trig(f));
  let [power] = &powers[..] else {
    return None;
  };
  match crate::functions::symbolic_sums::as_power(power) {
    Some((base, n @ Expr::Integer(2..))) => {
      let mut product = others;
      product.push(pow(try_cos_power_reduction(&base)?, n));
      crate::evaluator::evaluate_expr_to_expr(&times(product)).ok()
    }
    _ => try_cos_power_reduction(expr),
  }
}

/// A polynomial or a fraction in constants such as `Pi` in factored form,
/// where that is no more complex: `1 + 2 Pi + Pi^2` is `(1 + Pi)^2`.
fn factored_constant(expr: &Expr) -> Option<Expr> {
  fn holds_constant(e: &Expr) -> bool {
    match e {
      Expr::Constant(c) | Expr::Identifier(c) => {
        matches!(c.as_str(), "Pi" | "E" | "EulerGamma" | "Catalan")
      }
      _ => crate::syntax::expr_children(e)
        .into_iter()
        .any(holds_constant),
    }
  }
  fn is_rational_in_constants(e: &Expr) -> bool {
    match e {
      Expr::Integer(_) | Expr::Constant(_) => true,
      Expr::Identifier(c) => {
        matches!(c.as_str(), "Pi" | "E" | "EulerGamma" | "Catalan")
      }
      Expr::FunctionCall { name, args } => match name.as_str() {
        "Rational" => true,
        "Plus" | "Times" => args.iter().all(is_rational_in_constants),
        "Power" => {
          is_rational_in_constants(&args[0])
            && matches!(args[1], Expr::Integer(_))
        }
        _ => false,
      },
      Expr::BinaryOp { op, left, right } => {
        is_rational_in_constants(left)
          && if matches!(op, BinaryOperator::Power) {
            matches!(right.as_ref(), Expr::Integer(_))
          } else {
            is_rational_in_constants(right)
          }
      }
      Expr::UnaryOp { operand, .. } => is_rational_in_constants(operand),
      _ => false,
    }
  }
  if !is_rational_in_constants(expr) || !holds_constant(expr) {
    return None;
  }
  let factored = crate::evaluator::evaluate_function_call_ast(
    "Factor",
    std::slice::from_ref(expr),
  )
  .ok()?;
  (!crate::evaluator::expr_equal(&factored, expr)
    && wl_simplify_count(&factored) <= wl_simplify_count(expr))
  .then_some(factored)
}

/// A product with a negative number and a sum with the sign moved into the
/// sum where that is simpler: `-(a (b - c))` is `a (-b + c)`. Two terms with
/// a common factor and different signs become such a product first.
fn minus_into_sum(input: &Expr, expr: &Expr) -> Option<Expr> {
  use super::together::flatten_times_args;
  let ev = |e: &Expr| crate::evaluator::evaluate_expr_to_expr(e).ok();
  let is_sum =
    |e: &Expr| matches!(e, Expr::FunctionCall { name, .. } if name == "Plus");
  let expr = &ev(expr)?;
  let has_common_factor = |e: &Expr| {
    let Expr::FunctionCall { name, args } = e else {
      return false;
    };
    let ("Plus", [a, b]) = (name.as_str(), &args[..]) else {
      return false;
    };
    let factors = |e: &Expr| flatten_times_args(std::slice::from_ref(e));
    let (left, right) = (factors(a), factors(b));
    left.iter().any(|f| {
      crate::functions::math_ast::try_eval_to_f64(f).is_none()
        && right.iter().any(|g| crate::evaluator::expr_equal(f, g))
    })
  };
  let product = if is_sum(expr) {
    if !has_common_factor(expr) {
      return None;
    }
    super::factor::factor_ast(std::slice::from_ref(expr)).ok()?
  } else {
    expr.clone()
  };
  let mut factors = flatten_times_args(std::slice::from_ref(&ev(&product)?));
  let number = factors.iter().position(|f| {
    crate::functions::math_ast::expr_to_rational(f).is_some_and(|(p, _)| p < 0)
  })?;
  let sum = factors.iter().position(is_sum)?;
  // A sum with a number for a term keeps its sign beside `-1`, `I` and the
  // power of a sum: `-(-1 + x) y`, `-I/4 (-1 + 2 Pi^2)`.
  let Expr::FunctionCall { args: terms, .. } = &factors[sum] else {
    return None;
  };
  if terms
    .iter()
    .any(|t| crate::functions::math_ast::try_eval_to_f64(t).is_some())
    && (matches!(factors[number], Expr::Integer(-1))
      || factors.iter().enumerate().any(|(i, f)| {
        i != sum
          && (matches!(f, Expr::Identifier(s) if s == "I")
            || crate::functions::symbolic_sums::as_power(f)
              .is_some_and(|(base, _)| is_sum(&base)))
      }))
  {
    return None;
  }
  // The sign of a number other than `-1/n` moves only where that saves more
  // than the sign: `-3 a (f - g)` and `-4 (-3 + 2 x)/13` stay.
  let unit = crate::functions::math_ast::expr_to_rational(&factors[number])
    .is_some_and(|(p, _)| p == -1);
  let least_gain = if unit || is_sum(expr) || has_common_factor(&ev(input)?) {
    1
  } else {
    2
  };
  if crate::syntax::contains_inexact(expr) {
    return None;
  }
  factors[number] = ev(&times2(Expr::Integer(-1), factors[number].clone()))?;
  let Expr::FunctionCall { args, .. } = &factors[sum] else {
    return None;
  };
  factors[sum] = ev(&plus(
    args
      .iter()
      .map(|t| times2(Expr::Integer(-1), t.clone()))
      .collect(),
  ))?;
  let candidate = ev(&times(factors))?;
  (wl_simplify_count(&candidate) + least_gain <= wl_simplify_count(expr))
    .then_some(candidate)
}

/// The logarithms of integers in `expr` merged as `Simplify` does.
pub(crate) fn merge_integer_logarithms(expr: &Expr) -> Expr {
  let expr = merge_logs_in_factors(expr);
  try_merge_logs(&expr).unwrap_or(expr)
}

/// [`try_merge_logs`] in the factors and terms of `expr`, and an integer
/// factor of a product with a single `Log[n]` as its power
/// (`2 a Log[2]` is `a Log[4]`).
fn merge_logs_in_factors(expr: &Expr) -> Expr {
  let has_log =
    |e: &Expr| crate::functions::math_ast::expr_contains_head(e, "Log");
  let is_arithmetic = match expr {
    Expr::FunctionCall { name, .. } => {
      matches!(name.as_str(), "Plus" | "Times")
    }
    Expr::BinaryOp { op, .. } => matches!(
      op,
      BinaryOperator::Plus
        | BinaryOperator::Minus
        | BinaryOperator::Times
        | BinaryOperator::Divide
    ),
    Expr::UnaryOp { op, .. } => matches!(op, UnaryOperator::Minus),
    _ => false,
  };
  if !is_arithmetic || !has_log(expr) {
    return expr.clone();
  }
  let mut inner = crate::syntax::map_children(expr, &|c| {
    let c = merge_logs_in_factors(c);
    if collect_additive_terms(&c).len() > 1 {
      try_merge_logs(&c).unwrap_or(c)
    } else {
      c
    }
  });
  let factors = collect_multiplicative_factors(&inner);
  let number = factors.iter().position(|f| matches!(f, Expr::Integer(_)));
  let logs: Vec<usize> = (0..factors.len())
    .filter(|&i| {
      matches!(&factors[i], Expr::FunctionCall { name, args }
        if name == "Log" && matches!(args[..], [Expr::Integer(n)] if n > 1))
    })
    .collect();
  if let (Some(i), [j]) = (number, &logs[..])
    && factors.len() > 2
    && let Expr::Integer(c) = factors[i]
    && c.abs() > 1
    && let Some(merged) =
      parse_log_term(&times(vec![Expr::Integer(c.abs()), factors[*j].clone()]))
        .filter(|(c, _)| *c < 10_000)
  {
    let mut rest: Vec<Expr> = (0..factors.len())
      .filter(|k| *k != i && k != j)
      .map(|k| factors[k].clone())
      .collect();
    rest.insert(0, Expr::Integer(c.signum()));
    rest.push(call1("Log", bigint_to_expr(merged.1.pow(merged.0 as u32))));
    if let Ok(candidate) = crate::evaluator::evaluate_expr_to_expr(&times(rest))
      && complexity_digits(&candidate) <= complexity_digits(&inner)
    {
      inner = candidate;
    }
  }
  if complexity_digits(&inner) <= complexity_digits(expr) {
    crate::evaluator::evaluate_expr_to_expr(&inner).unwrap_or(inner)
  } else {
    expr.clone()
  }
}

/// A sum of `Log[p]` and `-Log[q]` with positive arguments, some of them with
/// parameters, as the logarithm of a quotient.
fn merge_positive_logs(expr: &Expr, info: &AssumptionInfo) -> Option<Expr> {
  let terms = collect_additive_terms(expr);
  if terms.len() < 2 {
    return None;
  }
  let mut symbolic = false;
  let mut factors = Vec::new();
  for term in &terms {
    let (term, exponent) = match collect_multiplicative_factors(term).as_slice()
    {
      [log] => (log.clone(), 1),
      [Expr::Integer(-1), log] => (log.clone(), -1),
      _ => return None,
    };
    let Expr::FunctionCall { name, args } = &term else {
      return None;
    };
    let [argument] = &args[..] else {
      return None;
    };
    let number = is_positive_constant(argument);
    if name != "Log" || !(number || is_known_positive(argument, info)) {
      return None;
    }
    symbolic |= !number;
    factors.push(pow2(argument.clone(), Expr::Integer(exponent)));
  }
  if !symbolic {
    return None;
  }
  let argument =
    crate::evaluator::evaluate_expr_to_expr(&times(factors)).ok()?;
  // `1 + 1/s` is shorter than `(1 + s)/s`.
  let apart = expand_and_combine(&argument);
  let argument = if wl_simplify_count(&apart) < wl_simplify_count(&argument) {
    apart
  } else {
    argument
  };
  crate::evaluator::evaluate_expr_to_expr(&call1("Log", argument)).ok()
}

/// `(-a - b)/c` as `-((a + b)/c)`, where the numerator saves more by that
/// than the minus sign costs (`(1 - a)/c` stays). A quotient in a single
/// variable has its sign settled by [`finish_quotient_sign`].
fn minus_before_quotient(expr: &Expr) -> Option<Expr> {
  let (num, den) = super::together::extract_num_den(expr);
  if matches!(&den, Expr::Integer(_)) || collect_additive_terms(&num).len() < 2
  {
    return None;
  }
  // (A radical in the denominator keeps the sign where it is.)
  if collect_multiplicative_factors(&den)
    .iter()
    .any(|f| crate::functions::math_ast::is_sqrt(f).is_some())
  {
    return None;
  }
  let variables = |e: &Expr| {
    let mut vars = std::collections::HashSet::new();
    collect_variables(e, &mut vars);
    vars
  };
  let of_num = variables(&num);
  if of_num.len() == 1
    && of_num == variables(&den)
    && ((polynomial_like(&num) && polynomial_like(&den))
      || shares_exponential(&num, &den))
  {
    return None;
  }
  Some(neg1(div2(cheaper_negated(&num)?, den)))
}

/// Whether powers of `E` are in both parts of a quotient, with a positive one
/// in the numerator: its sign stays.
fn shares_exponential(num: &Expr, den: &Expr) -> bool {
  let exponential = |f: &Expr| {
    crate::functions::symbolic_sums::as_power(f)
      .is_some_and(|(base, _)| matches!(&base, Expr::Constant(c) if c == "E"))
  };
  collect_multiplicative_factors(den).iter().any(exponential)
    && collect_additive_terms(num).iter().any(|t| {
      crate::functions::math_ast::strip_negation(t).is_none()
        && collect_multiplicative_factors(t).iter().any(exponential)
    })
}

/// `-sum` where that saves more than a minus sign in front costs.
pub(crate) fn cheaper_negated(sum: &Expr) -> Option<Expr> {
  let negated = crate::evaluator::evaluate_expr_to_expr(&call1(
    "Expand",
    neg1(sum.clone()),
  ))
  .ok()?;
  (wl_simplify_count(sum) - wl_simplify_count(&negated) > 2).then_some(negated)
}

thread_local! {
  /// Set while `simplify_function_arguments` runs, so the `Simplify` calls it
  /// makes on arguments (already simplified bottom-up) and on the rewritten
  /// whole do not walk the arguments again.
  static ARGUMENTS_SIMPLIFIED: std::cell::Cell<bool> =
    const { std::cell::Cell::new(false) };
}

struct ArgumentsSimplifiedGuard(bool);

impl ArgumentsSimplifiedGuard {
  fn set() -> Self {
    Self(ARGUMENTS_SIMPLIFIED.replace(true))
  }
}

impl Drop for ArgumentsSimplifiedGuard {
  fn drop(&mut self) {
    ARGUMENTS_SIMPLIFIED.set(self.0);
  }
}

/// Replace each compound argument of a function call inside `expr` (other
/// than the arithmetic heads and heads that hold their arguments) by its
/// `Simplify`, where that has strictly fewer leaves: `g[2 x + 2 y]` →
/// `g[2 (x + y)]`. `None` when nothing shrinks.
fn simplify_function_arguments(expr: &Expr) -> Option<Expr> {
  match expr {
    Expr::FunctionCall { name, args } => {
      let structural = matches!(
        name.as_str(),
        "Plus" | "Times" | "Power" | "Rational" | "Complex" | "List"
      );
      if !structural && crate::evaluator::head_holds_arguments(expr) {
        return None;
      }
      let mut changed = false;
      let new_args: Vec<Expr> = args
        .iter()
        .map(|arg| {
          let inner = simplify_function_arguments(arg);
          let base = inner.clone().unwrap_or_else(|| arg.clone());
          if inner.is_some() {
            changed = true;
          }
          if structural
            || !matches!(arg, Expr::FunctionCall { .. } | Expr::BinaryOp { .. })
          {
            return base;
          }
          match simplify_ast(std::slice::from_ref(&base)) {
            Ok(s) if leaf_count(&s) < leaf_count(&base) => {
              changed = true;
              s
            }
            _ => base,
          }
        })
        .collect();
      changed.then(|| Expr::FunctionCall {
        name: name.clone(),
        args: new_args.into(),
      })
    }
    Expr::BinaryOp { op, left, right } => {
      let new_left = simplify_function_arguments(left);
      let new_right = simplify_function_arguments(right);
      (new_left.is_some() || new_right.is_some()).then(|| Expr::BinaryOp {
        op: *op,
        left: Box::new(new_left.unwrap_or_else(|| (**left).clone())),
        right: Box::new(new_right.unwrap_or_else(|| (**right).clone())),
      })
    }
    Expr::List(items) => {
      let new_items: Vec<Option<Expr>> =
        items.iter().map(simplify_function_arguments).collect();
      new_items.iter().any(Option::is_some).then(|| {
        Expr::List(
          new_items
            .into_iter()
            .zip(items.iter())
            .map(|(new, old)| new.unwrap_or_else(|| old.clone()))
            .collect::<Vec<_>>()
            .into(),
        )
      })
    }
    Expr::UnaryOp { op, operand } => {
      simplify_function_arguments(operand).map(|o| Expr::UnaryOp {
        op: *op,
        operand: Box::new(o),
      })
    }
    _ => None,
  }
}

/// `e` with the arguments of its trigonometric functions and logarithms as
/// products where that is no longer.
pub fn with_factored_arguments(e: &Expr) -> Expr {
  crate::syntax::map_children(e, &|child| {
    let child = with_factored_arguments(child);
    match e {
      Expr::FunctionCall { name, .. } => {
        factored_argument(name, &child).unwrap_or(child)
      }
      _ => child,
    }
  })
}

/// The argument of a trigonometric function or a logarithm as a product, as
/// long as that is no longer: `Sin[2 (1 + x)]` for `Sin[2 + 2 x]`.
fn factored_argument(name: &str, argument: &Expr) -> Option<Expr> {
  let factors = matches!(
    name,
    "Sin"
      | "Cos"
      | "Tan"
      | "Cot"
      | "Sec"
      | "Csc"
      | "Sinh"
      | "Cosh"
      | "Tanh"
      | "Coth"
      | "Sech"
      | "Csch"
      | "Log"
  );
  if !factors
    || super::collect_additive_terms(argument).len() < 2
    || crate::syntax::contains_inexact(argument)
  {
    return None;
  }
  let factored = super::factor_ast(std::slice::from_ref(argument)).ok()?;
  let is_product = super::collect_additive_terms(&factored).len() == 1;
  (is_product && wl_simplify_count(&factored) <= wl_simplify_count(argument))
    .then_some(factored)
}

/// Fold each `Sin[u] Cos[u]` pair of a product into `Sin[2 u]/2` and keep
/// the result when it has fewer leaves: `2 Cos[x] Sin[x]` → `Sin[2 x]`, and
/// at rational multiples of Pi the doubled angle evaluates on, so
/// `7 Cos[Pi/7] Sin[Pi/7]` → `7/2 Cos[3 Pi/14]`. A bare `Cos[x] Sin[x]`
/// stays, since `Sin[2 x]/2` is larger.
fn try_double_angle_product(expr: &Expr) -> Option<Expr> {
  let mut factors = collect_times_factors(expr);
  if factors.len() < 2 {
    return None;
  }
  let arg_of = |e: &Expr, head: &str| match e {
    Expr::FunctionCall { name, args } if name == head && args.len() == 1 => {
      Some(args[0].clone())
    }
    _ => None,
  };
  let mut changed = false;
  while let Some((si, ci, u)) =
    factors.iter().enumerate().find_map(|(si, f)| {
      let (sine, cosine, u) = [("Sin", "Cos"), ("Sinh", "Cosh")]
        .into_iter()
        .find_map(|(sine, cosine)| Some((sine, cosine, arg_of(f, sine)?)))?;
      let key = expr_to_string(&u);
      let ci = factors.iter().position(|g| {
        arg_of(g, cosine).is_some_and(|v| expr_to_string(&v) == key)
      })?;
      Some((si, ci, (sine, u)))
    })
  {
    let (sine, u) = u;
    let (hi, lo) = if si > ci { (si, ci) } else { (ci, si) };
    factors.remove(hi);
    factors.remove(lo);
    factors.push(make_rational(1, 2));
    factors.push(call1(sine, times2(Expr::Integer(2), u)));
    changed = true;
  }
  if !changed {
    return None;
  }
  let candidate =
    crate::evaluator::evaluate_expr_to_expr(&build_times_product(factors))
      .ok()?;
  folds_to_simpler(&candidate, expr).then_some(candidate)
}

/// Whether `candidate` has fewer leaves than `expr`, or as many with shorter
/// numbers among them.
fn folds_to_simpler(candidate: &Expr, expr: &Expr) -> bool {
  let (new, old) = (leaf_count(candidate), leaf_count(expr));
  new < old
    || (new == old && wl_simplify_count(candidate) < wl_simplify_count(expr))
}

/// The squares of a cosine or sine of a number next to minus half of their
/// coefficient as the doubled angle: `x - 1/2 + Cos[4]^2` is
/// `x + Cos[8]/2`; and `Cos[u]^2 - Sin[u]^2` as `Cos[2 u]` for any `u`.
fn doubled_angle_of_squares(expr: &Expr) -> Option<Expr> {
  use crate::functions::symbolic_sums::as_power;
  let mut terms = collect_additive_terms(expr);
  if terms.len() < 2 {
    return None;
  }
  // `(coefficient, is it a cosine, angle)`
  let square = |t: &Expr| -> Option<(Expr, bool, Expr)> {
    let mut rest = Vec::new();
    let mut found = None;
    for f in collect_multiplicative_factors(t) {
      if found.is_none()
        && let Some((
          Expr::FunctionCall { ref name, ref args },
          Expr::Integer(2),
        )) = as_power(&f)
        && matches!(name.as_str(), "Cos" | "Sin")
        && let [angle] = &args[..]
      {
        found = Some((name == "Cos", angle.clone()));
      } else {
        rest.push(f);
      }
    }
    let (cosine, angle) = found?;
    let c = crate::evaluator::evaluate_expr_to_expr(&times(rest)).ok()?;
    Some((c, cosine, angle))
  };
  let opposite = |a: &Expr, b: &Expr| {
    crate::evaluator::evaluate_expr_to_expr(&plus2(a.clone(), b.clone()))
      .is_ok_and(|sum| matches!(sum, Expr::Integer(0)))
  };
  for i in 0..terms.len() {
    let Some((c, cosine, angle)) = square(&terms[i]) else {
      continue;
    };
    let half = times2(make_rational(1, 2), c.clone());
    let number = crate::functions::predicate_ast::is_numeric_q(&angle);
    let partner = (0..terms.len()).filter(|&j| j != i).find_map(|j| {
      if number && opposite(&terms[j], &half) {
        return Some((j, half.clone()));
      }
      let (d, other, same) = square(&terms[j])?;
      (cosine
        && !other
        && opposite(&c, &d)
        && crate::evaluator::expr_equal(&angle, &same))
      .then(|| (j, c.clone()))
    });
    let Some((j, factor)) = partner else {
      continue;
    };
    // (Other terms in the angle go with the single one.)
    if !number
      && (0..terms.len()).any(|k| {
        k != i
          && k != j
          && ["Sin", "Cos"].iter().any(|name| {
            let wave = call1(name, angle.clone());
            !crate::evaluator::expr_equal(
              &crate::functions::calculus_ast::replace_subexpr_simple(
                &terms[k],
                &wave,
                &Expr::Integer(0),
              ),
              &terms[k],
            )
          })
      })
    {
      continue;
    }
    terms[i] = times(vec![
      Expr::Integer(if cosine { 1 } else { -1 }),
      factor,
      call1("Cos", times2(Expr::Integer(2), angle)),
    ]);
    terms.remove(j);
    return crate::evaluator::evaluate_expr_to_expr(&plus(terms)).ok();
  }
  None
}

/// Apply `try_double_angle_product` to every product inside `expr`, not just
/// a top-level one: `a - 2 Cos[x] Sin[x]` → `a - Sin[2 x]`, and
/// `2 Pi/7 - 2 Cos[Pi/7] Sin[Pi/7]` → `2 Pi/7 - Cos[3 Pi/14]`. The result is
/// kept only when it has fewer leaves than the input.
fn try_double_angles(expr: &Expr) -> Option<Expr> {
  fn fold(e: &Expr, changed: &mut bool) -> Expr {
    let rebuilt = match e {
      Expr::FunctionCall { name, args }
        if !matches!(
          name.as_str(),
          "Hold" | "HoldForm" | "HoldComplete" | "HoldPattern" | "Unevaluated"
        ) =>
      {
        Expr::FunctionCall {
          name: name.clone(),
          args: args.iter().map(|a| fold(a, changed)).collect(),
        }
      }
      Expr::BinaryOp { op, left, right } => Expr::BinaryOp {
        op: *op,
        left: Box::new(fold(left, changed)),
        right: Box::new(fold(right, changed)),
      },
      Expr::UnaryOp { op, operand } => Expr::UnaryOp {
        op: *op,
        operand: Box::new(fold(operand, changed)),
      },
      Expr::List(items) => {
        Expr::List(items.iter().map(|a| fold(a, changed)).collect())
      }
      other => other.clone(),
    };
    match try_double_angle_product(&rebuilt)
      .or_else(|| doubled_angle_of_squares(&rebuilt))
    {
      Some(folded) => {
        *changed = true;
        folded
      }
      None => rebuilt,
    }
  }
  let mut changed = false;
  let folded = fold(expr, &mut changed);
  if !changed {
    return None;
  }
  let candidate = crate::evaluator::evaluate_expr_to_expr(&folded).ok()?;
  folds_to_simpler(&candidate, expr).then_some(candidate)
}

/// Simplify's trig-expansion transformation: when `expr` holds a
/// trigonometric or hyperbolic function of a sum or an integer multiple,
/// `TrigExpand` it and simplify the result with `simplifier`, so identities
/// between different angles cancel: `Sin[2 x] - 2 Sin[x] Cos[x]` → `0`,
/// `Sin[2 x]/Sin[x]` → `2 Cos[x]`. Returned only when simpler than `best`,
/// the caller's result so far; an atom can't be improved on, so nothing is
/// tried then. Expansions that would grow too large (an angle multiple
/// past 12, more than 8 expandable functions, or an expanded form of more
/// than 1000 leaves, such as a cube of `Tan[x + y]` times other factors)
/// are not tried: simplifying them costs far more than they can save.
fn trig_expand_candidate(
  expr: &Expr,
  best: &Expr,
  simplifier: &dyn Fn(&Expr) -> Expr,
) -> Option<Expr> {
  const MAX_MULTIPLE: i128 = 12;
  const MAX_EXPANDABLE: usize = 8;
  const MAX_EXPANDED_LEAVES: usize = 1000;
  // Counts the expandable trig calls; `None` when one is too large.
  fn expandable(e: &Expr) -> Option<usize> {
    match e {
      Expr::FunctionCall { name, args }
        if args.len() == 1
          && matches!(
            name.as_str(),
            "Sin"
              | "Cos"
              | "Tan"
              | "Cot"
              | "Sec"
              | "Csc"
              | "Sinh"
              | "Cosh"
              | "Tanh"
              | "Coth"
              | "Sech"
              | "Csch"
          ) =>
      {
        let arg = &args[0];
        let terms = match arg {
          Expr::FunctionCall { name, args } if name == "Plus" => args.len(),
          _ => 1,
        };
        let multiple: i128 = collect_times_factors(arg)
          .iter()
          .filter_map(|f| match f {
            Expr::Integer(n) => Some(n.abs()),
            Expr::BigInteger(_) => Some(i128::MAX),
            _ => None,
          })
          .product();
        let has_symbolic = !matches!(
          arg,
          Expr::Integer(_)
            | Expr::BigInteger(_)
            | Expr::Real(_)
            | Expr::BigFloat(..)
        );
        // The angle itself is not expanded inside.
        if !has_symbolic || (terms < 2 && multiple < 2) {
          Some(0)
        } else if multiple > MAX_MULTIPLE || terms > MAX_MULTIPLE as usize {
          None
        } else {
          Some(1)
        }
      }
      _ => crate::syntax::expr_children(e)
        .into_iter()
        .try_fold(0, |acc, child| Some(acc + expandable(child)?)),
    }
  }
  let best_count = wl_simplify_count(best);
  if best_count <= 1 {
    return None;
  }
  let count = expandable(expr)?;
  if count == 0 || count > MAX_EXPANDABLE {
    return None;
  }
  let expanded =
    crate::functions::math_ast::trig_expand_subexpressions(expr).ok()?;
  // An unchanged expression would send FullSimplify round in circles.
  if leaf_count(&expanded) > MAX_EXPANDED_LEAVES || exprs_equal(&expanded, expr)
  {
    return None;
  }
  let simplified = simplifier(&expanded);
  let candidate = try_double_angles(&simplified).unwrap_or(simplified);
  (wl_simplify_count(&candidate) < best_count).then_some(candidate)
}

/// Flatten a nested And/Or chain into its leaf operands.
fn flatten_boolean(expr: &Expr, op_name: &str, out: &mut Vec<Expr>) {
  match expr {
    Expr::BinaryOp { op, left, right }
      if matches!(
        (op, op_name),
        (BinaryOperator::And, "And") | (BinaryOperator::Or, "Or")
      ) =>
    {
      flatten_boolean(left, op_name, out);
      flatten_boolean(right, op_name, out);
    }
    Expr::FunctionCall { name, args } if name == op_name => {
      for a in args {
        flatten_boolean(a, op_name, out);
      }
    }
    _ => out.push(expr.clone()),
  }
}

/// Collapse an And/Or whose operands are *all* structurally identical to that
/// single operand (`a > 2 && a > 2` → `a > 2`). Only the all-identical case is
/// handled: distinct-operand deduplication is left alone because wolframscript
/// reorders those (even `x > 0 && x > 0 && y < 1` → `y < 1 && x > 0`) in a way
/// that isn't a simple sort, so a partial dedup would give a different order.
fn collapse_duplicate_boolean(expr: &Expr) -> Expr {
  let op_name = match expr {
    Expr::BinaryOp {
      op: BinaryOperator::And,
      ..
    } => "And",
    Expr::BinaryOp {
      op: BinaryOperator::Or,
      ..
    } => "Or",
    Expr::FunctionCall { name, .. } if name == "And" || name == "Or" => name,
    _ => return expr.clone(),
  };
  let mut operands: Vec<Expr> = Vec::new();
  flatten_boolean(expr, op_name, &mut operands);
  if operands.len() < 2 {
    return expr.clone();
  }
  let first = expr_to_string(&operands[0]);
  if operands.iter().all(|o| expr_to_string(o) == first) {
    operands.into_iter().next().unwrap()
  } else {
    expr.clone()
  }
}

/// Whether `expr`'s head is a Boolean connective (And/Or/Not/Xor/…), so
/// Simplify should consider the Boolean-minimized form.
fn is_boolean_head(expr: &Expr) -> bool {
  match expr {
    Expr::BinaryOp {
      op: BinaryOperator::And | BinaryOperator::Or,
      ..
    } => true,
    Expr::UnaryOp {
      op: UnaryOperator::Not,
      ..
    } => true,
    Expr::FunctionCall { name, .. } => matches!(
      name.as_str(),
      "And"
        | "Or"
        | "Not"
        | "Xor"
        | "Nand"
        | "Nor"
        | "Implies"
        | "Equivalent"
        | "Xnor"
    ),
    _ => false,
  }
}

/// Minimize a Boolean expression via `BooleanMinimize`, returning the result
/// only when it has strictly fewer leaves than the input — matching
/// wolframscript's cost model (idempotent/absorption forms collapse, but
/// Xor/Implies stay since their DNF is larger, and ties keep the input).
fn try_boolean_minimize(expr: &Expr) -> Option<Expr> {
  if !is_boolean_head(expr) {
    return None;
  }
  let minimized = crate::evaluator::evaluate_function_call_ast(
    "BooleanMinimize",
    std::slice::from_ref(expr),
  )
  .ok()?;
  (leaf_count(&minimized) < leaf_count(expr)).then_some(minimized)
}

/// Try transformations whose only payoff is a smaller leaf count
/// (e.g. `n*Log[m]` → `Log[m^n]`) and return whichever form has the
/// fewer leaves. Used when `Simplify` is called with `ComplexityFunction
/// -> LeafCount`, which makes raw leaf count the cost function — so the
/// otherwise-larger constant exponent inside `Log[m^n]` becomes a win.
fn simplify_for_leaf_count(expr: &Expr) -> Expr {
  let mut best = expr.clone();
  let mut best_c = leaf_count(&best);
  if let Some(candidate) = log_collapse_candidate(expr) {
    let c = leaf_count(&candidate);
    if c < best_c {
      best = candidate;
      best_c = c;
    }
  }
  // Suppress unused variable warning when no other candidates are tried.
  let _ = best_c;
  best
}

/// `n*Log[m]` (with positive integers `n`, `m`) → `Log[m^n]` if the
/// power evaluates to a finite integer literal.
fn log_collapse_candidate(expr: &Expr) -> Option<Expr> {
  use num_traits::ToPrimitive;
  let pair_opt = match expr {
    Expr::FunctionCall { name, args } if name == "Times" && args.len() == 2 => {
      let log_inner = |e: &Expr| -> Option<Expr> {
        match e {
          Expr::FunctionCall { name, args }
            if name == "Log" && args.len() == 1 =>
          {
            Some(args[0].clone())
          }
          _ => None,
        }
      };
      match (&args[0], &args[1]) {
        (Expr::Integer(n), other) if *n > 0 => {
          log_inner(other).map(|m| (*n, m))
        }
        (other, Expr::Integer(n)) if *n > 0 => {
          log_inner(other).map(|m| (*n, m))
        }
        _ => None,
      }
    }
    Expr::BinaryOp {
      op: BinaryOperator::Times,
      left,
      right,
    } => {
      let log_inner = |e: &Expr| -> Option<Expr> {
        match e {
          Expr::FunctionCall { name, args }
            if name == "Log" && args.len() == 1 =>
          {
            Some(args[0].clone())
          }
          _ => None,
        }
      };
      match (left.as_ref(), right.as_ref()) {
        (Expr::Integer(n), other) if *n > 0 => {
          log_inner(other).map(|m| (*n, m))
        }
        (other, Expr::Integer(n)) if *n > 0 => {
          log_inner(other).map(|m| (*n, m))
        }
        _ => None,
      }
    }
    _ => None,
  };
  let (n, log_arg) = pair_opt?;
  let m = match log_arg {
    Expr::Integer(m) if m > 1 => m,
    _ => return None,
  };
  // Compute m^n as a BigInt to avoid overflow.
  let pow = BigInt::from(m).pow(n.try_into().ok()?);
  let pow_expr = pow
    .to_i128()
    .map_or_else(|| Expr::BigInteger(pow), Expr::Integer);
  Some(call1("Log", pow_expr))
}

fn contains_zero_negative_power(expr: &Expr) -> bool {
  fn is_zero(e: &Expr) -> bool {
    matches!(e, Expr::Integer(0)) || matches!(e, Expr::Real(f) if *f == 0.0)
  }
  fn is_negative(e: &Expr) -> bool {
    matches!(e, Expr::Integer(n) if *n < 0)
      || matches!(e, Expr::Real(f) if *f < 0.0)
      || matches!(
        e,
        Expr::UnaryOp {
          op: UnaryOperator::Minus,
          ..
        }
      )
  }
  match expr {
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      left,
      right,
    } => {
      (is_zero(left) && is_negative(right))
        || contains_zero_negative_power(left)
        || contains_zero_negative_power(right)
    }
    Expr::FunctionCall { name, args } if name == "Power" && args.len() == 2 => {
      (is_zero(&args[0]) && is_negative(&args[1]))
        || args.iter().any(contains_zero_negative_power)
    }
    Expr::BinaryOp { left, right, .. } => {
      contains_zero_negative_power(left) || contains_zero_negative_power(right)
    }
    Expr::UnaryOp { operand, .. } => contains_zero_negative_power(operand),
    Expr::FunctionCall { args, .. } => {
      args.iter().any(contains_zero_negative_power)
    }
    Expr::List(items) => items.iter().any(contains_zero_negative_power),
    _ => false,
  }
}

/// The display shape the SimplifyCount candidate selection builds for a
/// minus-pull over a monomial denominator: Times[Rational[a,b], Plus[…],
/// Power[var, -k]] (-1/5*(2+4x)/x). Once built, the form is final. The
/// reciprocal's base must be a bare VARIABLE (possibly powered) — a sum
/// base (Times[Rational[-2,5], 1-x+x^2, (-1+x)^(-1)], a Factor rewrite of
/// a flipped quotient) is NOT this display and must keep re-simplifying.
/// A settled minus-pull over a flipped denominator —
/// -((4 - 3*x)/(4 + x + 3*x^2 - 5*x^3)) — whose denominator's LEADING
/// (highest-degree) coefficient is negative. The SimplifyCount candidate
/// selection chose this display; the Together candidate would distribute
/// the sign back into the numerator, so it must be treated as final.
fn is_minus_pull_neg_leading_quotient(e: &Expr) -> bool {
  let Expr::UnaryOp {
    op: UnaryOperator::Minus,
    operand,
  } = e
  else {
    return false;
  };
  let Expr::BinaryOp {
    op: BinaryOperator::Divide,
    right,
    ..
  } = operand.as_ref()
  else {
    return false;
  };
  let mut vars = std::collections::HashSet::new();
  collect_variables(right, &mut vars);
  if vars.len() != 1 {
    return false;
  }
  let var = vars.into_iter().next().unwrap();
  match extract_poly_coeffs(right, &var) {
    Some(coeffs) => coeffs.last().is_some_and(|&c| c < 0),
    None => false,
  }
}

fn is_rational_prefactor_quotient(e: &Expr) -> bool {
  let factors = super::together::flatten_times_args(std::slice::from_ref(e));
  if factors.len() != 3 {
    return false;
  }
  let variable_base = |base: &Expr| -> bool {
    matches!(base, Expr::Identifier(_))
      || matches!(
        base,
        Expr::BinaryOp {
          op: BinaryOperator::Power,
          left,
          right,
        } if matches!(left.as_ref(), Expr::Identifier(_))
          && matches!(right.as_ref(), Expr::Integer(k) if *k > 0)
      )
      || matches!(
        base,
        Expr::FunctionCall { name, args }
          if name == "Power"
            && args.len() == 2
            && matches!(&args[0], Expr::Identifier(_))
            && matches!(&args[1], Expr::Integer(k) if *k > 0)
      )
  };
  let mut has_rational = false;
  let mut has_sum = false;
  let mut has_reciprocal = false;
  for f in &factors {
    match f {
      Expr::FunctionCall { name, args }
        if name == "Rational" && args.len() == 2 =>
      {
        has_rational = true;
      }
      Expr::BinaryOp {
        op: BinaryOperator::Plus | BinaryOperator::Minus,
        ..
      } => has_sum = true,
      Expr::FunctionCall { name, .. } if name == "Plus" => has_sum = true,
      Expr::BinaryOp {
        op: BinaryOperator::Power,
        left,
        right,
      } if matches!(right.as_ref(), Expr::Integer(n) if *n < 0)
        && variable_base(left) =>
      {
        has_reciprocal = true;
      }
      Expr::FunctionCall { name, args }
        if name == "Power"
          && args.len() == 2
          && matches!(&args[1], Expr::Integer(n) if *n < 0)
          && variable_base(&args[0]) =>
      {
        has_reciprocal = true;
      }
      _ => return false,
    }
  }
  has_rational && has_sum && has_reciprocal
}

/// True when some PRODUCT factor anywhere in `e` is a sum carrying a
/// negative-integer power term — the unstable shape a Factor rewrite of a
/// split quotient produces (-2*(2 + x^(-1))). wolframscript's Simplify
/// never displays it: Simplify[-4 - 2/x] keeps the split form and
/// Simplify[(-2-4x)/(5x)] keeps -1/5*(2+4x)/x (wolframscript-verified).
fn reciprocal_inside_sum_factor(e: &Expr) -> bool {
  fn has_neg_int_power(e: &Expr) -> bool {
    match e {
      Expr::BinaryOp {
        op: BinaryOperator::Power,
        left,
        right,
      } => {
        matches!(right.as_ref(), Expr::Integer(n) if *n < 0)
          || has_neg_int_power(left)
      }
      Expr::FunctionCall { name, args }
        if name == "Power" && args.len() == 2 =>
      {
        matches!(&args[1], Expr::Integer(n) if *n < 0)
          || has_neg_int_power(&args[0])
      }
      Expr::BinaryOp { left, right, .. } => {
        has_neg_int_power(left) || has_neg_int_power(right)
      }
      Expr::UnaryOp { operand, .. } => has_neg_int_power(operand),
      Expr::FunctionCall { args, .. } => args.iter().any(has_neg_int_power),
      _ => false,
    }
  }
  let is_sum_with_reciprocal = |f: &Expr| {
    (matches!(
      f,
      Expr::BinaryOp {
        op: BinaryOperator::Plus | BinaryOperator::Minus,
        ..
      }
    ) || matches!(f, Expr::FunctionCall { name, .. } if name == "Plus"))
      && has_neg_int_power(f)
  };
  match e {
    Expr::BinaryOp {
      op: BinaryOperator::Times,
      left,
      right,
    } => {
      is_sum_with_reciprocal(left)
        || is_sum_with_reciprocal(right)
        || reciprocal_inside_sum_factor(left)
        || reciprocal_inside_sum_factor(right)
    }
    Expr::FunctionCall { name, args } if name == "Times" => args
      .iter()
      .any(|a| is_sum_with_reciprocal(a) || reciprocal_inside_sum_factor(a)),
    Expr::BinaryOp { left, right, .. } => {
      reciprocal_inside_sum_factor(left) || reciprocal_inside_sum_factor(right)
    }
    Expr::UnaryOp { operand, .. } => reciprocal_inside_sum_factor(operand),
    Expr::FunctionCall { args, .. } => {
      args.iter().any(reciprocal_inside_sum_factor)
    }
    Expr::List(items) => items.iter().any(reciprocal_inside_sum_factor),
    _ => false,
  }
}

/// A fraction with complex sums below, multiplied out where that makes it
/// simpler.
fn real_products_expanded(e: Expr) -> Expr {
  if !super::gaussian_factor::has_complex_number(&e) {
    return e;
  }
  let (n, d) = super::together::extract_num_den(&e);
  if !matches!(&d, Expr::Integer(1))
    && let (number, sums) = collect_multiplicative_factors(&d)
      .into_iter()
      .partition::<Vec<Expr>, _>(crate::functions::predicate_ast::is_numeric_q)
    && sums.iter().any(|f| {
      let base =
        crate::functions::symbolic_sums::as_power(f).map_or(f.clone(), |p| p.0);
      collect_additive_terms(&base).len() > 1
        && super::gaussian_factor::has_complex_number(&base)
    })
    && let (Ok(n), Ok(d)) = (
      super::expand::expand_ast(&[n]),
      super::expand::expand_ast(&[times(sums)]),
    )
  {
    let mut below = number;
    below.push(d);
    let expanded = div2(n, times(below));
    if complexity_digits(&expanded) < complexity_digits(&e) {
      return expanded;
    }
  }
  e
}

/// Run `simplify_expr` and also try `together_expr`, both at the top level and
/// recursively on sub-expressions, picking the leaf-smallest result. This lets
/// nested fraction forms (e.g. continued fractions like `1 + 1/(1 + 1/(1 + 1/x))`
/// or `1/(1 + 1/x)`) collapse into a single fraction without having to sprinkle
/// Together calls through every branch of `simplify_expr`. Sub-expression
/// combining handles the case where combining the whole expression makes the
/// leaf count larger but combining an inner fraction still helps.
fn simplify_expr_with_together(expr: &Expr) -> Expr {
  if crate::evaluator::limit_reached() {
    return expr.clone();
  }
  if let Some(value) = rational_value_of_square_radicals(expr) {
    return value;
  }
  let simplified = simplify_expr(expr);
  // A sum of exponentials regroups to `E^(k_min u) · P(E^(g u))` when that
  // is cheaper: `E^(-t)/2 - E^(-2 t) + E^(-3 t)/2` → `(-1 + E^t)^2/(2
  // E^(3 t))`. It has to run before the quotient candidates below, whose
  // combined-over-a-common-denominator display hides the individual
  // exponentials (and is treated as final). A tie goes to the regrouped
  // form, the same way the Factor candidate below prefers `3*(1 + a)` over
  // `3 + 3*a` — `Simplify[E^x + E^(2 x)]` is `E^x*(1 + E^x)` in
  // wolframscript, both costing the same.
  // The input itself is regrouped too: `simplify_expr` may already have
  // combined the sum over a common denominator, which hides the exponentials.
  for source in [&simplified, expr] {
    if let Some(regrouped) = factor_exponential_sum(source)
      && wl_simplify_count(&regrouped) <= wl_simplify_count(&simplified)
    {
      return regrouped;
    }
  }
  // The SimplifyCount candidate selection's rational-prefactor display
  // (-1/5*(2+4x)/x, Simplify[(-2-4x)/(5x)]) is FINAL: the leaf-count
  // candidates below would re-expand or re-combine it
  // (wolframscript-verified).
  if is_rational_prefactor_quotient(&simplified)
    || is_minus_pull_neg_leading_quotient(&simplified)
  {
    return simplified;
  }
  let mut best = simplified.clone();
  let mut best_c = leaf_count(&best);

  // Candidate 1: Together the whole simplified expression.
  // together_expr combines over the denominator PRODUCT; shared integer
  // content must cancel before the candidate competes, or the quotient
  // selection displays the unreduced coefficients:
  // Simplify[-4/5 - 2/(5x)] combined to (-10 - 20*x)/(25*x) and showed
  // (-10*(1 + 2*x))/(25*x) instead of -1/5*(2 + 4*x)/x.
  let togethered = {
    let raw = super::together::together_expr(&simplified);
    let (n, d) = super::together::extract_num_den(&raw);
    match super::together::reduce_shared_integer_content(&n, &d) {
      Some((rn, rd)) => {
        if matches!(&rd, Expr::Integer(1)) {
          rn
        } else {
          div2(rn, rd)
        }
      }
      None => raw,
    }
  };
  // Complex factors whose product is real are multiplied out:
  // `2 x/((-I + x) (I + x))` is `2 x/(1 + x^2)`.
  let togethered = real_products_expanded(togethered);
  // Acceptance counts Wolfram's FullForm tree (complexity_digits), not the
  // display tree: leaf_count rated the content-extracted den display
  // (1+3x)/(-2*(-x+x^2)) below the expanded (1+3x)/(2x-2x^2) Wolfram
  // keeps, because -x costs 2 display nodes but 3 FullForm nodes
  // (differential fuzzer, seed 1785246333519574598 follow-up).
  let tc = complexity_digits(&togethered);
  if tc < complexity_digits(&best) {
    // Re-run simplify_expr to absorb any cancellations Together exposed.
    let resimplified = simplify_expr(&togethered);
    let rc = complexity_digits(&resimplified);
    if rc <= tc {
      best = resimplified;
    } else {
      best = togethered;
    }
    best_c = leaf_count(&best);
  }

  // Candidate 1b: a quotient over radicals of one symbolic base cancels as
  // a polynomial in that base's root (`r^(7/4)/r^(3/4)` sums).
  if let Some(canceled) =
    super::cancel::cancel_via_radical_variables(&best, true)
  {
    let resimplified = simplify_expr(&canceled);
    if complexity_digits(&resimplified) < complexity_digits(&best) {
      best_c = leaf_count(&resimplified);
      best = resimplified;
    }
  }

  // Candidate 2: Together sub-expressions (leaves outer structure alone).
  // This helps cases like `1 + 1/(1 + 1/x)` where the whole-expression Together
  // is tied with the original, but combining only the inner fraction is
  // strictly better.
  // Same FullForm-based acceptance as candidate 1: the display-tree
  // leaf count rated a den content extraction ((1+3x)/(-2*(-x+x^2)))
  // below the expanded form Wolfram keeps.
  let sub_togethered = together_subexpressions(&simplified);
  if complexity_digits(&sub_togethered) < complexity_digits(&best) {
    best_c = leaf_count(&sub_togethered);
    best = sub_togethered;
  }

  // Candidate 3: Expand — wolframscript prefers `-1 + x^2` over
  // `(x-1)*(x+1)` because the expanded form has fewer leaves. Apply to the
  // current `best` so an Expand also runs on the combined-fraction form the
  // Together candidate may have produced. A variable-free quotient accepts
  // the expansion only when it clears every denominator ((2 + Sqrt[8])/2 →
  // 1 + Sqrt[2]); a SPLIT that keeps fractional terms stays combined —
  // wolframscript's SimplifyCount keeps (-5 + 3*Sqrt[21])/(3*Sqrt[319])
  // over Sqrt[21/319] - 5/(3*Sqrt[319]) (23 vs 24; differential fuzzer,
  // seed 1783701001211583055).
  if let Ok(expanded) = super::expand::expand_ast(&[best.clone()]) {
    let constant_quotient = {
      let mut vars = std::collections::HashSet::new();
      collect_variables(&best, &mut vars);
      vars.remove("I");
      vars.is_empty()
        && !matches!(
          super::together::extract_num_den(&best).1,
          Expr::Integer(1)
        )
    };
    let splits_fraction =
      constant_quotient && contains_fractional_power(&expanded);
    let ec = leaf_count(&expanded);
    if !splits_fraction && ec < best_c {
      best = expanded;
      best_c = ec;
    }
  }

  // Candidate 4: factoring — wolframscript prefers `(1+a)^3` over the
  // expanded `1 + 3a + 3a^2 + a^3` and also picks `3*(1+a)` over `3 + 3a`
  // on a tie, so accept the factored form on `<=`. For a polynomial SUM
  // the transformation wolframscript applies is FactorSquareFree, not
  // Factor: `x^3+4x^2+5x+2` → `(1+x)^2*(2+x)` and `x^4-2x^2+1` →
  // `(-1+x^2)^2`, but square-free `2+3x+x^2` / `-3-5x+2x^2` stay expanded
  // even though the fully factored forms are cheaper. Factoring the
  // current `best` lets a Together-combined fraction like
  // `2/(2*((1-I*x)*(1+I*x)))` collapse to `(1+x^2)^(-1)`.
  {
    // For a top-level sum the negative-count tie-break applies (keep
    // `3 - 3x` over `-3*(-1 + x)`); other shapes (fractions, lists)
    // keep the plain leaf-count preference for factored forms.
    let is_sum_shape = |e: &Expr| {
      matches!(e, Expr::FunctionCall { name, .. } if name == "Plus")
        || matches!(
          e,
          Expr::BinaryOp {
            op: BinaryOperator::Plus | BinaryOperator::Minus,
            ..
          }
        )
    };
    let is_sum = is_sum_shape(&best);
    // A numeric content times a polynomial sum — simplify_expr's
    // content-extracted form of a sum, e.g. -2*(-x + x^3) — follows the
    // SUM rules below: the square-free candidate must compete
    // (Simplify[2x - 2x^3] → -2*x*(-1 + x^2), wolframscript-verified)
    // while the full Factor split -2*(-1+x)*x*(1+x) must not.
    let content_sum = !is_sum && {
      let numeric_lit = |e: &Expr| {
        matches!(e, Expr::Integer(_))
          || matches!(e, Expr::FunctionCall { name, .. } if name == "Rational")
      };
      match &best {
        Expr::FunctionCall { name, args }
          if name == "Times" && args.len() == 2 =>
        {
          numeric_lit(&args[0]) && is_sum_shape(&args[1])
        }
        Expr::BinaryOp {
          op: BinaryOperator::Times,
          left,
          right,
        } => numeric_lit(left) && is_sum_shape(right),
        _ => false,
      }
    };
    let is_sum = is_sum || content_sum;
    // The square-free rule is decoded for POLYNOMIAL sums; sums carrying
    // other functions (trig etc.) keep the full Factor candidate, whose
    // numeric-content extraction the pipeline relies on.
    // Sums of c·x^e monomials with negative exponents skip Factor
    // entirely — the decoded recombine/extraction rules in candidate 5
    // own them (Factor would rebuild -4/5 - 2/(5x) as the unreduced
    // (-10*(1 + 2*x))/(25*x)).
    let neg_power_sum = is_sum
      && parse_neg_power_mono_sum(&super::coefficient::collect_additive_terms(
        &best,
      ))
      .is_some();
    let factored = if neg_power_sum {
      Err(InterpreterError::EvaluationError(String::new()))
    } else if is_sum && polynomial_like(&best) {
      super::factor::factor_square_free_ast(&[best.clone()])
    } else {
      super::factor::factor_ast(&[best.clone()])
    };
    if let Ok(factored) = factored {
      let factored = absorb_cheaper_polynomial_minus(factored);
      // A univariate integer-polynomial quotient keeps Factor's
      // CANCELLATION but not its display — wolframscript shows the
      // reduced parts in FactorSquareFree form (squarefree numerators
      // stay expanded: (2+3x+x^2)/(2+3x) keeps its form, x/(x-3x^2) →
      // (1-3x)^(-1); perfect powers and monomial content still come
      // out: (1+2x+x^2)/(2x+3x^2) → (1+x)^2/(x*(2+3x)));
      // wolframscript-verified (differential fuzzer seed
      // 1785082426573174375).
      let (factored, den_gated) = if is_sum {
        (factored, false)
      } else {
        match settled_quotient_factor_display(&best, &factored) {
          Some(r) => (r, true),
          None => (factored, false),
        }
      };
      // Wolfram never factors a reciprocal INTO a sum factor:
      // Simplify[-4 - 2/x] keeps the split form (never -2*(2 + x^(-1)))
      // and Simplify[(-2-4x)/(5x)] keeps -1/5*(2+4x)/x;
      // wolframscript-verified.
      let accept = !reciprocal_inside_sum_factor(&factored)
        && if is_sum {
          simplify_cost_key(&factored) <= simplify_cost_key(&best)
        } else {
          // Wolfram never factors a quotient's DENOMINATOR into a product
          // of distinct factors: Simplify[1/(4x+3x^2)] stays
          // (4x+3x^2)^(-1), not 1/(x(4+3x)). Powers still collapse
          // (x^2/(1-3x+3x^2-x^3) → -(x^2/(-1+x)^3)). The squarefree
          // redisplay above gates its own denominator. The FullForm cost
          // key (not the display-tree leaf count) decides, so a den
          // content extraction like (1+3x)/(-2*(-x+x^2)) loses its tie
          // against the expanded (1+3x)/(2x-2x^2) on the negative-leaf
          // tie-break, matching wolframscript.
          simplify_cost_key(&factored) <= simplify_cost_key(&best)
            && (den_gated || factored_den_acceptable(&best, &factored))
        };
      if accept && !exprs_equal(&factored, &best) {
        // Canonicalize a factored POLYNOMIAL product's factor order
        // through the evaluator: 4x^2-2x factors as 2*(-1+2x)*x but
        // Wolfram prints 2*x*(-1+2x). Non-polynomial results (with I,
        // E^…, Sqrt[…] factors) keep the pipeline's own ordering.
        best = if polynomial_like(&factored) {
          crate::evaluator::evaluate_expr_to_expr(&factored).unwrap_or(factored)
        } else {
          factored
        };
        let _ = best_c;
      }
    }
  }

  // Simplify's quotient sign extraction (see together::extract_quotient_minus):
  // a numerator with negative content or an all-nonpositive denominator
  // pulls a -1 out front. Univariate integer-coefficient polynomial
  // quotients are owned by the SimplifyCount candidate selection instead
  // (its minus-pull is one of the costed candidates), so the heuristic
  // must not second-guess an already-settled sign.
  {
    let (n, d) = super::together::extract_num_den(&best);
    if !matches!(&d, Expr::Integer(1)) {
      if let Some((chosen, _)) = simplify_quotient_select(&best, &n, &d) {
        best = chosen;
      } else if let Some(extracted) = radical_quotient_num_content(&n, &d) {
        best = extracted;
      } else if let Some(signed) =
        super::together::extract_quotient_minus(&n, &d)
      {
        best = signed;
      }
    }
  }

  // Candidate 5: numeric-content extraction for NON-polynomial sums —
  // Simplify[9 + 9*Sqrt[19]] → 9*(1 + Sqrt[19]), Simplify[-12*Sqrt[5] +
  // 3*Sqrt[19]] → 3*(-4*Sqrt[5] + Sqrt[19]), Simplify[-2 - 2*Sqrt[2]] →
  // -2*(1 + Sqrt[2]) (the content goes negative only when EVERY term
  // is), and Simplify[3/2 + (3/2)*Sqrt[2]] → (3*(1 + Sqrt[2]))/2.
  // Polynomial sums already go through the Factor candidate above.
  if !polynomial_like(&best) {
    // Candidate 6 below needs the sum BEFORE candidate 5's content
    // extraction wraps it in Times[c, Plus[…]].
    let pre_content = best.clone();
    let terms = super::coefficient::collect_additive_terms(&best);
    if terms.len() >= 2
      && let Some((_, _, coeffs)) = super::factor::rational_content(&terms)
    {
      let g_num = coeffs.iter().map(|(n, _)| *n).filter(|&n| n != 0).fold(
        0i128,
        |a, b| {
          let (mut a, mut b) = (a.abs(), b.abs());
          while b != 0 {
            let t = a % b;
            a = b;
            b = t;
          }
          a
        },
      );
      // The lcm of the denominators; None when it leaves i128, and then
      // so would every product the costing below forms with it.
      let g_den = coeffs.iter().map(|(_, d)| *d).try_fold(1i128, |a, b| {
        let g = {
          let (mut x, mut y) = (a.abs(), b.abs());
          while y != 0 {
            let t = x % y;
            x = y;
            y = t;
          }
          x.max(1)
        };
        (a / g).checked_mul(b)
      });
      let all_negative = coeffs.iter().all(|(n, _)| *n < 0);
      let content = if all_negative { -g_num } else { g_num };
      if let Some(g_den) = g_den
        && (g_num > 1 || g_den > 1)
      {
        let content_expr = Expr::Integer(content);
        let divisor = if g_den == 1 {
          Expr::Integer(content)
        } else {
          call(
            "Rational",
            vec![Expr::Integer(content), Expr::Integer(g_den)],
          )
        };
        let divided: Result<Vec<Expr>, _> = terms
          .iter()
          .map(|t| {
            crate::evaluator::evaluate_expr_to_expr(&div2(
              t.clone(),
              divisor.clone(),
            ))
          })
          .collect();
        if let Ok(divided) = divided {
          // The cofactor is a sum in its own right: evaluate it so its terms
          // take canonical order (-1 + x^(-1) + x).
          let inner = plus(divided);
          let inner =
            crate::evaluator::evaluate_expr_to_expr(&inner).unwrap_or(inner);
          let product = if matches!(content_expr, Expr::Integer(1)) {
            inner
          } else {
            times(vec![content_expr, inner])
          };
          let candidate = if g_den == 1 {
            product
          } else {
            div2(product, Expr::Integer(g_den))
          };
          // Sums of c·x^e monomials with NEGATIVE exponents (termwise-
          // split quotients) follow SimplifyCount instead: extraction
          // needs a constant term, a POSITIVE content, and a STRICT cost
          // win. wolframscript: -2+2/x+2x → 2*(-1+1/x+x), but -4+6/x,
          // -4/5+6/(5x) and 2/x+2x keep their form, and a negative
          // content NEVER extracts (-4 - 2/x stays split, never
          // -2*(2 + x^(-1)); wolframscript-verified).
          let accept = match parse_neg_power_mono_sum(&terms) {
            Some(_) if all_negative => false,
            Some(parsed) => {
              let has_const = parsed.iter().any(|&(_, _, e)| e == 0);
              let plain_cost = quotient_cost::sc_sum(&parsed);
              // A cofactor coefficient past i128 makes the extracted form
              // uncostable here; it then never wins.
              let divided_terms: Option<Vec<(i128, i128, i128)>> = parsed
                .iter()
                .map(|&(n, d, e)| {
                  let (mut nn, mut dd) =
                    (n.checked_mul(g_den)?, d.checked_mul(content)?);
                  let g = {
                    let (mut a, mut b) = (nn.abs(), dd.abs());
                    while b != 0 {
                      let t = a % b;
                      a = b;
                      b = t;
                    }
                    a.max(1)
                  };
                  nn /= g;
                  dd /= g;
                  if dd < 0 {
                    nn = -nn;
                    dd = -dd;
                  }
                  Some((nn, dd, e))
                })
                .collect();
              let extracted_cost = divided_terms.map_or(i64::MAX, |dt| {
                quotient_cost::sc_quotient((content, g_den), &dt, None, None)
              });
              has_const && content > 0 && extracted_cost < plain_cost
            }
            // Radical/transcendental sums follow the exact SimplifyCount:
            // a STRICT win extracts (-12*Sqrt[5] + 3*Sqrt[19] →
            // 3*(-4*Sqrt[5] + Sqrt[19]), 17 < 18); a tie extracts only
            // when every cofactor coefficient is a unit (9 + 9*Sqrt[19]
            // → 9*(1 + Sqrt[19]) at 10 = 10, but 4*Sqrt[2] - 8*Sqrt[30]
            // stays expanded at 17 = 17 — differential fuzzer, seed
            // 12449481718952209155; all wolframscript-verified).
            //
            // One extra guard for a sum whose EVERY term is a pure Sqrt:
            // on the unit-cofactor tie the content-factored and distributed
            // forms cost the same, and WL keeps the factored form only when
            // it avoids a leading minus (6*Sqrt[399] - 6*Sqrt[2261] →
            // 6*(Sqrt[399] - Sqrt[2261]) but -6*Sqrt[399] + 6*Sqrt[2261]
            // stays distributed). A bare-constant term (9 + 9*Sqrt[19],
            // -9 + 9*Sqrt[19] → 9*(-1 + Sqrt[19])) is exempt — the constant
            // makes the factored form a genuine win regardless of sign.
            // Differential fuzzer, seed 14323847961001369104;
            // wolframscript-verified.
            None => {
              let cand_cost = wl_simplify_count(&candidate);
              let best_cost = wl_simplify_count(&best);
              let all_unit = coeffs
                .iter()
                // Both n/d and g_num/g_den are in lowest terms.
                .all(|(n, d)| {
                  n.unsigned_abs() == g_num.unsigned_abs()
                    && d.unsigned_abs() == g_den.unsigned_abs()
                });
              let all_sqrt =
                terms.iter().all(|t| term_sqrt_radicand(t).is_some());
              let first_negative = coeffs.first().is_some_and(|(n, _)| *n < 0);
              // With an all-negative sum and a bare constant, extracting
              // the sign also wins a tie even with non-unit cofactors:
              // -4 - 28*Sqrt[2] -> -4*(1 + 7*Sqrt[2]).
              let has_constant = terms.iter().any(|term| {
                crate::functions::math_ast::expr_to_rational(term).is_some()
              });
              let all_positive = coeffs.iter().all(|(n, _)| *n > 0);
              let tie_ok = (all_unit && !(all_sqrt && first_negative))
                || (all_sqrt && all_positive)
                || (all_negative && has_constant);
              cand_cost < best_cost || (cand_cost == best_cost && tie_ok)
            }
          };
          if accept {
            best = candidate;
          } else if all_negative
            && g_num >= 1
            && let Some(parsed) = parse_neg_power_mono_sum(&terms)
            && let Some(k) = parsed.iter().map(|&(_, _, e)| e).min()
            && k < 0
            // The cofactors -n·g_den/d must stay machine-sized.
            && parsed.iter().all(|&(n, _, _)| {
              n.checked_neg().and_then(|m| m.checked_mul(g_den)).is_some()
            })
          {
            // All-negative neg-power sums recombine over the common
            // x^(-k). With UNIT cofactors the full content -g/d comes
            // out: Simplify[-2 - 2/x] → (-2*(1 + x))/x (tie at 10),
            // Simplify[-2-2/x-2x] → (-2*(1+x+x^2))/x (13 < 14),
            // Simplify[-2/5 - 2/(5x)] → (-2*(1 + x))/(5*x) (12 < 14).
            // Otherwise only the sign and denominator lcm come out:
            // Simplify[-4/5 - 2/(5x)] → -1/5*(2 + 4*x)/x (tie at 14)
            // while Simplify[-4 - 2/x] keeps its form (12 > 10); all
            // wolframscript-verified.
            let unit_cofactors =
              parsed.iter().all(|&(n, d, _)| -n == g_num && d == g_den);
            let cof = |n: i128, d: i128| -> i128 {
              if unit_cofactors { 1 } else { -n * g_den / d }
            };
            let mut shifted: Vec<(i128, i128, i128)> = parsed
              .iter()
              .map(|&(n, d, e)| (cof(n, d), 1, e - k))
              .collect();
            shifted.sort_by_key(|&(_, _, e)| e);
            let coeff = if unit_cofactors {
              (-g_num, g_den)
            } else {
              (-1, g_den)
            };
            let plain_cost = quotient_cost::sc_sum(&parsed);
            let comb_cost =
              quotient_cost::sc_quotient(coeff, &shifted, None, Some(-k));
            let mut vars2 = std::collections::HashSet::new();
            collect_variables(&best, &mut vars2);
            if comb_cost <= plain_cost && vars2.len() == 1 {
              let var = vars2.into_iter().next().unwrap();
              let sum_terms: Vec<Expr> = shifted
                .iter()
                .map(|&(n, _, e)| term_from_coeff(n, e, &var))
                .collect();
              let inner = plus(sum_terms);
              let mono = if -k == 1 {
                Expr::Identifier(var)
              } else {
                pow2(Expr::Identifier(var), Expr::Integer(-k))
              };
              best = if unit_cofactors && g_num > 1 {
                // |num| > 1 shows in the numerator/denominator products
                let num = times(vec![Expr::Integer(-g_num), inner]);
                let den = if g_den > 1 {
                  times(vec![Expr::Integer(g_den), mono])
                } else {
                  mono
                };
                div2(num, den)
              } else if g_den > 1 {
                // a unit-negative rational shows as a prefactor
                times(vec![
                  make_rational(-1, g_den),
                  inner,
                  pow2(mono, Expr::Integer(-1)),
                ])
              } else {
                neg1(div2(inner, mono))
              };
            }
          }
        }
      }
    }

    // Candidate 6: common radical extraction — every term carries a
    // Sqrt of an integer radicand sharing a common factor g, and pulling
    // Sqrt[g] out wins the exact SimplifyCount: Simplify[-3*Sqrt[2] +
    // Sqrt[10]] → Sqrt[2]*(-3 + Sqrt[5]) (14 < 15; differential fuzzer,
    // seed 14799314084710522344; wolframscript-verified).
    let terms = {
      let t = super::coefficient::collect_additive_terms(&pre_content);
      if t.len() >= 2 {
        t
      } else {
        // An earlier candidate (Factor) may have content-wrapped the sum
        // as Times[c, Plus[…]] — distribute c back so the radical
        // extraction still sees the raw terms.
        let content_wrapped = match &pre_content {
          Expr::FunctionCall { name, args }
            if name == "Times" && args.len() == 2 =>
          {
            match (&args[0], &args[1]) {
              (Expr::Integer(c), inner) => Some((*c, inner.clone())),
              _ => None,
            }
          }
          Expr::BinaryOp {
            op: BinaryOperator::Times,
            left,
            right,
          } => match left.as_ref() {
            Expr::Integer(c) => Some((*c, (**right).clone())),
            _ => None,
          },
          _ => None,
        };
        match content_wrapped {
          Some((c, inner)) => {
            let inner_terms =
              super::coefficient::collect_additive_terms(&inner);
            if inner_terms.len() >= 2 {
              inner_terms
                .iter()
                .filter_map(|t| {
                  crate::evaluator::evaluate_expr_to_expr(&times2(
                    Expr::Integer(c),
                    t.clone(),
                  ))
                  .ok()
                })
                .collect()
            } else {
              t
            }
          }
          None => t,
        }
      }
    };
    if terms.len() >= 2
      && let Some(radicands) = terms
        .iter()
        .map(term_sqrt_radicand)
        .collect::<Option<Vec<i128>>>()
    {
      let g = radicands.iter().fold(0i128, |a, &b| gcd_i128(a, b));
      // Extract rational content and the common radical together: either
      // extraction alone can miss a strict cost win with non-unit cofactors.
      // Mixed-sign unit cofactors also win the tie when one radicand
      // disappears (Sqrt[8] - Sqrt[24] -> -2*Sqrt[2]*(-1 + Sqrt[3])).
      let full_extraction = if g > 1 {
        (|| -> Option<(Expr, bool)> {
          let (_, _, coeffs) = super::factor::rational_content(&terms)?;
          if coeffs.iter().any(|(_, d)| *d != 1) {
            return None;
          }
          let content = coeffs.iter().fold(0, |c, (n, _)| gcd_i128(c, *n));
          if content == 0 {
            return None;
          }
          let has_pos = coeffs.iter().any(|(n, _)| *n > 0);
          let has_neg = coeffs.iter().any(|(n, _)| *n < 0);
          let mixed_unit = has_pos
            && has_neg
            && coeffs.iter().all(|(n, _)| (n / content).abs() == 1);
          let negative_unit_cofactor = has_pos
            && has_neg
            && coeffs.last()?.0 == -content
            && radicands.contains(&g);
          let signed = if !has_pos
            || (mixed_unit && coeffs.last()?.0 < 0)
            || negative_unit_cofactor
          {
            -content
          } else {
            content
          };
          let radical = call1("Sqrt", Expr::Integer(g));
          let divisor = times(vec![Expr::Integer(signed), radical.clone()]);
          let divided: Result<Vec<_>, _> = terms
            .iter()
            .map(|term| {
              crate::evaluator::evaluate_expr_to_expr(&div2(
                term.clone(),
                divisor.clone(),
              ))
            })
            .collect();
          let mut factors = vec![radical, plus(divided.ok()?)];
          if signed != 1 {
            factors.insert(0, Expr::Integer(signed));
          }
          let candidate = times(factors);
          // Coprime coefficients favor radical extraction on a tie when
          // the final cofactor is positive, all signs can move outside,
          // or a negative unit cofactor can be oriented with an outer minus.
          // Existing numeric-content extraction keeps its other tie rules.
          let tie_ok = radicands.contains(&g)
            && ((content > 1 && mixed_unit)
              || negative_unit_cofactor
              || (content == 1 && (!has_pos || coeffs.last()?.0 > 0)));
          Some((candidate, tie_ok))
        })()
      } else {
        None
      };
      if let Some((full, tie_ok)) = full_extraction
        && (wl_simplify_count(&full) < wl_simplify_count(&best)
          || (tie_ok && wl_simplify_count(&full) == wl_simplify_count(&best)))
      {
        best = full;
      } else if g > 1 {
        let divided: Result<Vec<Expr>, _> = terms
          .iter()
          .map(|t| {
            crate::evaluator::evaluate_expr_to_expr(&div2(
              t.clone(),
              call1("Sqrt", Expr::Integer(g)),
            ))
          })
          .collect();
        if let Ok(divided) = divided {
          let candidate =
            times(vec![call1("Sqrt", Expr::Integer(g)), plus(divided)]);
          if wl_simplify_count(&candidate) < wl_simplify_count(&best) {
            best = candidate;
          }
        }
      }
    }
  }

  // A quotient can hide a radical sum from the candidates above. Reuse
  // the same numerator simplifier rather than implementing extraction a
  // second time, then compare the complete quotient's complexity.
  let (numerator, denominator) = super::together::extract_num_den(&best);
  if !matches!(denominator, Expr::Integer(1)) {
    let terms = collect_additive_terms(&numerator);
    if terms.len() >= 2
      && terms.iter().all(|term| term_sqrt_radicand(term).is_some())
    {
      let refined = simplify_expr_with_together(&numerator);
      let candidate = div2(refined, denominator);
      if wl_simplify_count(&candidate) < wl_simplify_count(&best) {
        best = candidate;
      }
    }
  }

  // Candidate 7: the exponential-sum regrouping from the top of this
  // function, retried on what the candidates above made of the sum — one
  // of them may have combined it over a common denominator, which hides
  // the individual exponentials from the first attempt.
  for source in [simplified.clone(), best.clone()] {
    if let Some(regrouped) = factor_exponential_sum(&source)
      && wl_simplify_count(&regrouped) <= wl_simplify_count(&best)
    {
      best = regrouped;
    }
  }

  prefer_factored_numeric_radical_sum(
    prefer_unexpanded_numeric_radical_product(
      expr,
      prefer_rationalized_radical_quotient(prefer_radical_denominator(
        prefer_expanded_radical_sum(absorb_cheaper_polynomial_minus(
          prefer_combined_quotient(expr, best),
        )),
      )),
    ),
  )
}

/// A sum with fractions as one quotient, its content and sign in front, when
/// that costs no more: `-2 - 6/x` is `(-2*(3 + x))/x`.
fn prefer_combined_quotient(expr: &Expr, best: Expr) -> Expr {
  let fraction = |t: &Expr| {
    let (_, d) = super::together::extract_num_den(t);
    !crate::functions::predicate_ast::is_numeric_q(&d) && polynomial_like(&d)
  };
  let fractions = |e: &Expr| {
    let terms = collect_additive_terms(e);
    terms.len() > 1 && terms.iter().any(fraction)
  };
  fn mentions_e(e: &Expr) -> bool {
    matches!(e, Expr::Constant(c) | Expr::Identifier(c) if c == "E")
      || crate::syntax::any_child(e, mentions_e)
  }
  // (A term over a number.)
  let over_numbers = |e: &Expr| {
    let terms = collect_additive_terms(e);
    terms.len() > 1
      && !crate::syntax::mentions_symbol(e, "I")
      && !mentions_e(e)
      && terms.iter().any(|t| {
        crate::functions::collect_multiplicative_factors(t)
          .iter()
          .find_map(crate::functions::math_ast::expr_to_rational)
          .is_some_and(|(_, d)| d != 1)
      })
  };
  // A sum of fractions does not get dearer.
  let best = if (fractions(expr) || over_numbers(expr))
    && wl_simplify_count(expr) < wl_simplify_count(&best)
  {
    expr.clone()
  } else {
    best
  };
  // A denominator that is cheaper multiplied out.
  let (n, d) = super::together::extract_num_den(&best);
  if polynomial_like(&d)
    && {
      let factors = crate::functions::collect_multiplicative_factors(&d);
      factors.len() > 1
        && factors.iter().all(|f| collect_additive_terms(f).len() > 1)
    }
    && let Ok(expanded) =
      crate::evaluator::evaluate_expr_to_expr(&div2(n, call1("Expand", d)))
    && wl_simplify_count(&expanded) < wl_simplify_count(&best)
  {
    return expanded;
  }
  if !fractions(&best) {
    return best;
  }
  let eval = |e: &Expr| crate::evaluator::evaluate_expr_to_expr(e).ok();
  let combined = (|| {
    let together = eval(&super::together::together_expr(&best))?;
    let (n, d) = super::together::extract_num_den(&together);
    if !polynomial_like(&n) || !polynomial_like(&d) {
      return None;
    }
    let n = eval(&call1("Factor", n))?;
    let mut factors = crate::functions::collect_multiplicative_factors(&n);
    // Only the content comes out.
    if factors
      .iter()
      .filter(|f| {
        let (base, _) = extract_base_exp(f);
        collect_additive_terms(&base).len() > 1
      })
      .count()
      > 1
    {
      return None;
    }
    // The sign of a sum of negative terms comes out.
    for i in 0..factors.len() {
      let inner = collect_additive_terms(&factors[i]);
      if inner.len() > 1
        && inner.iter().all(|t| {
          crate::functions::collect_multiplicative_factors(t)
            .first()
            .and_then(crate::functions::math_ast::expr_to_rational)
            .is_some_and(|(n, _)| n < 0)
        })
      {
        factors[i] = eval(&plus(inner.into_iter().map(neg1).collect()))?;
        factors.push(Expr::Integer(-1));
      }
    }
    factors.push(pow2(d, Expr::Integer(-1)));
    eval(&times(factors))
  })();
  match combined {
    Some(c)
      if wl_simplify_count(&c)
        <= wl_simplify_count(&best).min(wl_simplify_count(expr)) =>
    {
      c
    }
    _ => best,
  }
}

// Integer-plus-radical sums admit signed numeric content, with the final
// radical coefficient positive inside the sum. Compare the complete product,
// including the sign, so small coefficients that make factoring dearer stay put.
fn prefer_factored_numeric_radical_sum(best: Expr) -> Expr {
  let terms = collect_additive_terms(&best);
  let classified: Option<Vec<_>> =
    terms.iter().map(classify_radical_term).collect();
  let Some(classified) = classified else {
    return best;
  };
  if !classified.iter().any(|(_, root)| root.is_none())
    || !classified.iter().any(|(_, root)| root.is_some())
  {
    return best;
  }
  let Ok(candidate) = super::factor_terms_ast(std::slice::from_ref(&best))
  else {
    return best;
  };
  let factors = collect_times_factors(&candidate);
  if factors.len() != 2 {
    return best;
  }
  let Expr::Integer(content) = factors[0] else {
    return best;
  };
  if content.unsigned_abs() <= 1 {
    return best;
  }
  let inner = collect_additive_terms(&factors[1]);
  let candidate = if inner
    .last()
    .and_then(classify_radical_term)
    .is_some_and(|(coefficient, _)| coefficient < 0)
  {
    let Some(content) = content.checked_neg() else {
      return best;
    };
    let inner = plus(inner.into_iter().map(neg1).collect());
    let Ok(inner) = crate::evaluator::evaluate_expr_to_expr(&inner) else {
      return best;
    };
    times2(Expr::Integer(content), inner)
  } else {
    candidate
  };
  if wl_simplify_count(&candidate) <= wl_simplify_count(&best) {
    candidate
  } else {
    best
  }
}

/// The rational number that `expr`, a number built from rationals and
/// square roots of them, is equal to — `(-6 - 2 Sqrt[5])/(1 + Sqrt[5])^2`
/// is `-1` — or `None` when it is irrational or not such a number.
fn rational_value_of_square_radicals(expr: &Expr) -> Option<Expr> {
  // A plain rational is already as simple as it gets.
  if crate::functions::math_ast::expr_to_rational(expr).is_some() {
    return None;
  }
  let value = QuadraticNumber::from_expr(expr)?;
  if value.radicand.is_some() && !value.b.is_zero() {
    return None;
  }
  Some(value.a.to_expr())
}

/// An exact rational with checked `i128` parts, kept in lowest terms with a
/// positive denominator.
#[derive(Clone, Copy, PartialEq)]
struct ExactRational {
  num: i128,
  den: i128,
}

impl ExactRational {
  fn new(num: i128, den: i128) -> Option<Self> {
    if den == 0 {
      return None;
    }
    let g = gcd_u128(num.unsigned_abs(), den.unsigned_abs()) as i128;
    let (mut num, mut den) = (num / g, den / g);
    if den < 0 {
      num = num.checked_neg()?;
      den = den.checked_neg()?;
    }
    Some(Self { num, den })
  }
  fn int(n: i128) -> Self {
    Self { num: n, den: 1 }
  }
  fn is_zero(&self) -> bool {
    self.num == 0
  }
  fn add(self, o: Self) -> Option<Self> {
    Self::new(
      self
        .num
        .checked_mul(o.den)?
        .checked_add(o.num.checked_mul(self.den)?)?,
      self.den.checked_mul(o.den)?,
    )
  }
  fn mul(self, o: Self) -> Option<Self> {
    Self::new(self.num.checked_mul(o.num)?, self.den.checked_mul(o.den)?)
  }
  fn neg(self) -> Option<Self> {
    Self::new(self.num.checked_neg()?, self.den)
  }
  fn inv(self) -> Option<Self> {
    Self::new(self.den, self.num)
  }
  fn to_expr(self) -> Expr {
    if self.den == 1 {
      Expr::Integer(self.num)
    } else {
      Expr::FunctionCall {
        name: "Rational".to_string(),
        args: vec![Expr::Integer(self.num), Expr::Integer(self.den)].into(),
      }
    }
  }
}

fn gcd_u128(a: u128, b: u128) -> u128 {
  if b == 0 { a.max(1) } else { gcd_u128(b, a % b) }
}

/// `a + b Sqrt[radicand]` with a square-free radicand greater than 1: an
/// element of one real quadratic field, computed exactly.
#[derive(Clone, Copy)]
struct QuadraticNumber {
  a: ExactRational,
  b: ExactRational,
  radicand: Option<i128>,
}

impl QuadraticNumber {
  fn rational(a: ExactRational) -> Self {
    Self {
      a,
      b: ExactRational::int(0),
      radicand: None,
    }
  }

  /// The common radicand of two numbers, if they have at most one between
  /// them.
  fn join(x: Option<i128>, y: Option<i128>) -> Option<Option<i128>> {
    match (x, y) {
      (Some(p), Some(q)) if p != q => None,
      (Some(p), _) | (_, Some(p)) => Some(Some(p)),
      (None, None) => Some(None),
    }
  }

  fn add(self, o: Self) -> Option<Self> {
    Some(Self {
      a: self.a.add(o.a)?,
      b: self.b.add(o.b)?,
      radicand: Self::join(self.radicand, o.radicand)?,
    })
  }

  fn mul(self, o: Self) -> Option<Self> {
    let radicand = Self::join(self.radicand, o.radicand)?;
    let d = ExactRational::int(radicand.unwrap_or(0));
    Some(Self {
      a: self.a.mul(o.a)?.add(self.b.mul(o.b)?.mul(d)?)?,
      b: self.a.mul(o.b)?.add(self.b.mul(o.a)?)?,
      radicand,
    })
  }

  fn inv(self) -> Option<Self> {
    // 1/(a + b√d) = (a - b√d)/(a² - d b²); the norm is nonzero for a
    // nonzero number since √d is irrational.
    let d = ExactRational::int(self.radicand.unwrap_or(0));
    let norm = self
      .a
      .mul(self.a)?
      .add(self.b.mul(self.b)?.mul(d)?.neg()?)?;
    let inv = norm.inv()?;
    Some(Self {
      a: self.a.mul(inv)?,
      b: self.b.neg()?.mul(inv)?,
      radicand: self.radicand,
    })
  }

  fn pow(self, n: i128) -> Option<Self> {
    if n.unsigned_abs() > 64 {
      return None;
    }
    let base = if n < 0 { self.inv()? } else { self };
    let mut result = Self::rational(ExactRational::int(1));
    for _ in 0..n.unsigned_abs() {
      result = result.mul(base)?;
    }
    Some(result)
  }

  /// The square root of a nonnegative rational, `s Sqrt[d]` with `d`
  /// square-free.
  fn sqrt(q: ExactRational) -> Option<Self> {
    if q.num < 0 {
      return None;
    }
    // √(p/q) = √(p q)/q.
    let mut rest = q.num.checked_mul(q.den)?;
    if rest > 1_000_000_000_000 {
      return None;
    }
    let mut square = 1i128;
    let mut f = 2i128;
    while f * f <= rest {
      while rest % (f * f) == 0 {
        rest /= f * f;
        square *= f;
      }
      f += 1;
    }
    let coefficient = ExactRational::new(square, q.den)?;
    Some(if rest == 1 {
      Self::rational(coefficient)
    } else {
      Self {
        a: ExactRational::int(0),
        b: coefficient,
        radicand: Some(rest),
      }
    })
  }

  fn from_expr(e: &Expr) -> Option<Self> {
    if let Some((n, d)) = crate::functions::math_ast::expr_to_rational(e) {
      return Some(Self::rational(ExactRational::new(n, d)?));
    }
    let power = |base: &Expr, exponent: &Expr| -> Option<Self> {
      let (n, d) = crate::functions::math_ast::expr_to_rational(exponent)?;
      match d {
        1 => Self::from_expr(base)?.pow(n),
        2 => {
          let base = Self::from_expr(base)?;
          if !base.b.is_zero() {
            return None;
          }
          Self::sqrt(base.a)?.pow(n)
        }
        _ => None,
      }
    };
    match e {
      Expr::FunctionCall { name, args } => match name.as_str() {
        "Plus" => args
          .iter()
          .try_fold(Self::rational(ExactRational::int(0)), |acc, t| {
            acc.add(Self::from_expr(t)?)
          }),
        "Times" => args
          .iter()
          .try_fold(Self::rational(ExactRational::int(1)), |acc, t| {
            acc.mul(Self::from_expr(t)?)
          }),
        "Power" if args.len() == 2 => power(&args[0], &args[1]),
        "Sqrt" if args.len() == 1 => power(
          &args[0],
          &Expr::FunctionCall {
            name: "Rational".to_string(),
            args: vec![Expr::Integer(1), Expr::Integer(2)].into(),
          },
        ),
        _ => None,
      },
      Expr::BinaryOp { op, left, right } => {
        let l = || Self::from_expr(left);
        let r = || Self::from_expr(right);
        match op {
          BinaryOperator::Plus => l()?.add(r()?),
          BinaryOperator::Minus => {
            l()?.add(r()?.mul(Self::rational(ExactRational::int(-1)))?)
          }
          BinaryOperator::Times => l()?.mul(r()?),
          BinaryOperator::Divide => l()?.mul(r()?.inv()?),
          BinaryOperator::Power => power(left, right),
          _ => None,
        }
      }
      Expr::UnaryOp {
        op: UnaryOperator::Minus,
        operand,
      } => {
        Self::from_expr(operand)?.mul(Self::rational(ExactRational::int(-1)))
      }
      _ => None,
    }
  }
}

// Reuse algebraic-number reduction for a quadratic radical reciprocal,
// retaining the numerator as a factor instead of constructing a higher root.
fn prefer_rationalized_radical_quotient(best: Expr) -> Expr {
  // Factoring a numeric numerator can expose a radical common to the
  // denominator. Canonical evaluation cancels it without expanding the sum.
  let (_, denominator) = super::together::extract_num_den(&best);
  let mut variables = std::collections::HashSet::new();
  collect_variables(&best, &mut variables);
  let best = if variables.is_empty()
    && as_sqrt(&denominator)
      .and_then(crate::functions::math_ast::expr_to_rational)
      .is_some_and(|(n, d)| n > 0 && d > 0)
  {
    let mut best = match crate::evaluator::evaluate_expr_to_expr(&best) {
      Ok(evaluated)
        if wl_simplify_count(&evaluated) < wl_simplify_count(&best) =>
      {
        evaluated
      }
      _ => best,
    };
    let (numerator, denominator) = super::together::extract_num_den(&best);
    let terms = collect_additive_terms(&numerator);
    if terms.len() > 1
      && terms
        .iter()
        .all(|term| classify_radical_term(term).is_some_and(|(c, _)| c < 0))
    {
      let positive = plus(terms.into_iter().map(neg1).collect());
      if let Ok(positive) = crate::evaluator::evaluate_expr_to_expr(&positive) {
        let candidate = neg1(div2(positive, denominator));
        if wl_simplify_count(&candidate) < wl_simplify_count(&best) {
          best = candidate;
        }
      }
    }
    best
  } else {
    best
  };
  let candidate = (|| -> Option<Expr> {
    let (num, den) = super::together::extract_num_den(&best);
    // The numerator may be a single radical term or a sum of them, as in
    // `(1 + Sqrt[5])/(6 + 2 Sqrt[5])`, which reduces to `(-1 + Sqrt[5])/4`.
    if !collect_additive_terms(&num)
      .iter()
      .all(|term| classify_radical_term(term).is_some())
    {
      return None;
    }
    let terms = collect_additive_terms(&den);
    if terms.len() != 2 {
      return None;
    }
    let classified = terms
      .iter()
      .map(classify_radical_term)
      .collect::<Option<Vec<_>>>()?;
    if classified.iter().filter(|(_, r)| r.is_some()).count() != 1 {
      return None;
    }
    let reciprocal =
      super::root_reduce_ast(&[pow2(den, Expr::Integer(-1))]).ok()?;
    let mut candidate =
      crate::evaluator::evaluate_expr_to_expr(&times2(num, reciprocal)).ok()?;
    let expanded = expand_and_combine(&candidate);
    let expanded = crate::evaluator::evaluate_expr_to_expr(&expanded).ok()?;
    if wl_simplify_count(&expanded) < wl_simplify_count(&candidate) {
      candidate = expanded.clone();
    }
    // Over a common denominator the sum is often smaller still:
    // `(1 + Sqrt[3])/2` rather than `1/2 + Sqrt[3]/2`.
    let combined =
      crate::evaluator::evaluate_expr_to_expr(&Expr::FunctionCall {
        name: "Together".to_string(),
        args: vec![expanded].into(),
      })
      .ok()?;
    if wl_simplify_count(&combined) < wl_simplify_count(&candidate) {
      candidate = combined;
    }
    Some(candidate)
  })();
  match candidate {
    Some(candidate)
      if wl_simplify_count(&candidate) < wl_simplify_count(&best) =>
    {
      candidate
    }
    _ => best,
  }
}

// Clear rational radicands together before scoring the resulting quotient.
// The numerator uses the existing simplifier for numeric content and signs.
fn prefer_radical_denominator(best: Expr) -> Expr {
  let candidate = (|| -> Option<Expr> {
    let mut terms = collect_additive_terms(&best);
    if terms.len() == 1 {
      let factors = collect_times_factors(&best);
      if factors
        .iter()
        .filter(|factor| collect_additive_terms(factor).len() > 1)
        .count()
        != 1
        || !factors.iter().all(|factor| {
          collect_additive_terms(factor).len() > 1
            || crate::functions::math_ast::expr_to_rational(factor).is_some()
        })
      {
        return None;
      }
      let expanded = expand_and_combine(&best);
      let expanded = crate::evaluator::evaluate_expr_to_expr(&expanded).ok()?;
      terms = collect_additive_terms(&expanded);
    }
    if terms.len() < 2 {
      return None;
    }
    let mut denominator = 1;
    for term in &terms {
      let mut has_radical = false;
      for factor in collect_times_factors(term) {
        if crate::functions::math_ast::expr_to_rational(&factor).is_some() {
          continue;
        }
        let radicand = as_sqrt(&factor)?;
        let (n, d) = crate::functions::math_ast::expr_to_rational(radicand)?;
        if n <= 0 || d <= 0 {
          return None;
        }
        denominator = lcm_i128(denominator, d)?;
        has_radical = true;
      }
      if !has_radical {
        return None;
      }
    }
    if denominator == 1 {
      return None;
    }
    let root = call1("Sqrt", Expr::Integer(denominator));
    let scaled: Option<Vec<_>> = terms
      .into_iter()
      .map(|term| {
        crate::evaluator::evaluate_expr_to_expr(&times2(term, root.clone()))
          .ok()
      })
      .collect();
    let numerator =
      crate::evaluator::evaluate_expr_to_expr(&plus(scaled?)).ok()?;
    // Scaling removes all rational radicands, so this cannot repeat the
    // same denominator-clearing step recursively.
    let mut candidate =
      div2(simplify_expr_with_together(&numerator), root.clone());
    // The numerator's content comes out with FactorTerms' sign, the one
    // wolframscript shows: (-2*(-3 + Sqrt[7]))/Sqrt[3], not
    // (6 - 2*Sqrt[7])/Sqrt[3], which costs the same.
    if let Ok(factored) =
      super::factor_terms_ast(std::slice::from_ref(&numerator))
    {
      let quotient = div2(factored, root);
      if wl_simplify_count(&quotient) <= wl_simplify_count(&candidate) {
        candidate = quotient;
      }
    }
    // A common numerator root can combine with the denominator root.
    // Score the canonical product too, rather than only its quotient form.
    if let Ok(normalized) = crate::evaluator::evaluate_expr_to_expr(&candidate)
    {
      let normalized = prefer_unexpanded_numeric_radical_product(
        &normalized,
        normalized.clone(),
      );
      if wl_simplify_count(&normalized) < wl_simplify_count(&candidate) {
        candidate = normalized;
      }
    }
    Some(candidate)
  })();
  match candidate {
    Some(candidate)
      if wl_simplify_count(&candidate) < wl_simplify_count(&best) =>
    {
      candidate
    }
    _ => best,
  }
}

// Combining denominators can make a radical sum more expensive than its
// individual terms. Offer expansion without changing symbolic polynomials.
fn prefer_expanded_radical_sum(best: Expr) -> Expr {
  let (numerator, denominator) = super::together::extract_num_den(&best);
  let numerator =
    crate::evaluator::evaluate_expr_to_expr(&numerator).unwrap_or(numerator);
  let terms = collect_additive_terms(&numerator);
  if terms.len() < 2
    || !terms.iter().all(|term| term_sqrt_radicand(term).is_some())
  {
    return best;
  }
  let expanded = Expr::FunctionCall {
    name: "Plus".into(),
    args: terms
      .into_iter()
      .map(|term| Expr::BinaryOp {
        op: BinaryOperator::Divide,
        left: Box::new(term),
        right: Box::new(denominator.clone()),
      })
      .collect(),
  };
  let expanded =
    crate::evaluator::evaluate_expr_to_expr(&expanded).unwrap_or(expanded);
  if wl_simplify_count(&expanded) < wl_simplify_count(&best) {
    expanded
  } else {
    best
  }
}

// Absorb a standalone minus into a polynomial cofactor only on a strict
// SimplifyCount improvement; unit-coefficient and all-negative ties stay put.
fn absorb_cheaper_polynomial_minus(expr: Expr) -> Expr {
  if !polynomial_like(&expr) {
    return expr;
  }
  let expr = crate::evaluator::evaluate_expr_to_expr(&expr).unwrap_or(expr);
  let mut factors = crate::functions::collect_multiplicative_factors(&expr);
  let Some(minus) = factors
    .iter()
    .position(|factor| matches!(factor, Expr::Integer(-1)))
  else {
    return expr;
  };
  factors.remove(minus);
  for index in 0..factors.len() {
    let terms = collect_additive_terms(&factors[index]);
    if terms.len() < 2 {
      continue;
    }
    let negated = plus(terms.into_iter().map(neg1).collect());
    let Ok(negated) = crate::evaluator::evaluate_expr_to_expr(&negated) else {
      continue;
    };
    let mut candidate = factors.clone();
    candidate[index] = negated;
    let Ok(candidate) =
      crate::evaluator::evaluate_expr_to_expr(&times(candidate))
    else {
      continue;
    };
    if wl_simplify_count(&candidate) < wl_simplify_count(&expr) {
      return candidate;
    }
  }
  expr
}

// Expansion can destroy a cheaper numeric radical factorization. Retain
// the evaluated input as a candidate in both simplification entry points.
fn prefer_unexpanded_numeric_radical_product(expr: &Expr, best: Expr) -> Expr {
  let mut has_sum = false;
  let mut has_radical = false;
  let mut negative_scalar = false;
  let mut positive_radical_sum_with_constant = false;
  let valid = collect_times_factors(expr).iter().all(|factor| {
    if let Some((n, d)) = crate::functions::math_ast::expr_to_rational(factor) {
      negative_scalar ^= (n < 0) != (d < 0);
      return true;
    }
    if as_sqrt(factor).is_some_and(|radicand| {
      crate::functions::math_ast::expr_to_rational(radicand)
        .is_some_and(|(n, d)| n > 0 && d > 0)
    }) {
      has_radical = true;
      return true;
    }
    let terms = collect_additive_terms(factor);
    if terms.len() > 1
      && terms
        .iter()
        .all(|term| classify_radical_term(term).is_some())
    {
      has_sum = true;
      let classified: Vec<_> =
        terms.iter().filter_map(classify_radical_term).collect();
      positive_radical_sum_with_constant |=
        classified.iter().all(|(c, _)| *c > 0)
          && classified.iter().any(|(_, r)| r.is_none())
          && classified.iter().any(|(_, r)| r.is_some());
      return true;
    }
    false
  });
  let negative_content_tie =
    negative_scalar && positive_radical_sum_with_constant;
  let mut candidate = expr.clone();
  let mut normalized_sign = false;
  if valid && has_sum && has_radical {
    let factors = collect_times_factors(expr);
    for index in 0..factors.len() {
      let terms = collect_additive_terms(&factors[index]);
      if terms.len() < 2
        || !terms.iter().any(|term| {
          classify_radical_term(term).is_some_and(|(_, r)| r.is_none())
        })
        || terms
          .last()
          .and_then(classify_radical_term)
          .is_none_or(|(c, _)| c >= 0)
      {
        continue;
      }
      let negated = plus(terms.into_iter().map(neg1).collect());
      let Ok(negated) = crate::evaluator::evaluate_expr_to_expr(&negated)
      else {
        continue;
      };
      let mut oriented = factors.clone();
      oriented[index] = negated;
      oriented.push(Expr::Integer(-1));
      if let Ok(oriented) =
        crate::evaluator::evaluate_expr_to_expr(&times(oriented))
        && wl_simplify_count(&oriented) <= wl_simplify_count(&candidate)
      {
        candidate = oriented;
        normalized_sign = true;
      }
    }
  }
  if valid
    && has_sum
    && (has_radical || negative_content_tie)
    && (wl_simplify_count(&candidate) < wl_simplify_count(&best)
      || ((negative_content_tie || normalized_sign)
        && wl_simplify_count(&candidate) == wl_simplify_count(&best)))
  {
    candidate
  } else {
    best
  }
}

/// Regroup a sum of exponentials `Σ cᵢ E^(kᵢ u)` as
/// `E^(k_min u) · P(E^(g u))`, with `P` factored and `g` the gcd of the
/// exponent gaps. Every `cᵢ` has to be free of `E^(… u)` itself, but is
/// otherwise arbitrary (a polynomial in the same variable, a `Sin`, …).
///
/// This is the shape an inverse Laplace transform's residue sum has, and
/// the form wolframscript's Simplify settles on whenever it is cheaper:
/// `E^(-t)/2 - E^(-2 t) + E^(-3 t)/2` becomes `(-1 + E^t)^2/(2 E^(3 t))`,
/// while `-1 + E^(-t) + t` stays a sum because regrouping it costs more.
/// The caller decides with `wl_simplify_count`; this only builds the
/// candidate.
pub(crate) fn factor_exponential_sum(expr: &Expr) -> Option<Expr> {
  /// The factors of a product, with a leading minus turned into a `-1`
  /// factor and a division into a negative power — the display shapes
  /// `collect_multiplicative_factors` leaves whole (`-E^(-2 t)` is one
  /// `UnaryOp`, `a/(2 E^t)` one `Divide`).
  fn signed_factors(e: &Expr, out: &mut Vec<Expr>) {
    match e {
      Expr::UnaryOp {
        op: UnaryOperator::Minus,
        operand,
      } => {
        out.push(Expr::Integer(-1));
        signed_factors(operand, out);
      }
      Expr::BinaryOp {
        op: BinaryOperator::Times,
        left,
        right,
      } => {
        signed_factors(left, out);
        signed_factors(right, out);
      }
      Expr::BinaryOp {
        op: BinaryOperator::Divide,
        left,
        right,
      } => {
        signed_factors(left, out);
        out.push(pow2((**right).clone(), Expr::Integer(-1)));
      }
      Expr::FunctionCall { name, args } if name == "Times" => {
        for a in args {
          signed_factors(a, out);
        }
      }
      other => out.push(other.clone()),
    }
  }
  /// `(numerator, denominator)` of an exact number, normalized positive-
  /// denominator; `None` for anything inexact or non-numeric.
  fn as_ratio(e: &Expr) -> Option<(i128, i128)> {
    match e {
      Expr::Integer(n) => Some((*n, 1)),
      Expr::FunctionCall { name, args }
        if name == "Rational" && args.len() == 2 =>
      {
        match (&args[0], &args[1]) {
          (Expr::Integer(n), Expr::Integer(d)) if *d != 0 => Some((*n, *d)),
          _ => None,
        }
      }
      _ => None,
    }
  }
  /// The `(rate, base)` of an `E^(k u)` factor: `E^(-3 t)` is
  /// `((-3, 1), t)`. `None` for any other factor, including a plain
  /// `E^2` (a constant, which belongs to the coefficient).
  fn exponential_rate(f: &Expr) -> Option<((i128, i128), Expr)> {
    let (base, exponent) = match f {
      Expr::FunctionCall { name, args }
        if name == "Power" && args.len() == 2 =>
      {
        (&args[0], &args[1])
      }
      Expr::BinaryOp {
        op: BinaryOperator::Power,
        left,
        right,
      } => (&**left, &**right),
      _ => return None,
    };
    let is_e =
      matches!(base, Expr::Constant(b) | Expr::Identifier(b) if b == "E");
    if !is_e {
      // A nested power — `1/E^(2 t)` is `(E^(2 t))^-1` — multiplies the
      // inner rate by this exponent.
      let (inner_rate, inner_base) = exponential_rate(base)?;
      let (n, d) = as_ratio(exponent)?;
      return Some(((inner_rate.0 * n, inner_rate.1 * d), inner_base));
    }
    let mut factors = Vec::new();
    signed_factors(exponent, &mut factors);
    let mut rate = (1i128, 1i128);
    let mut rest: Vec<Expr> = Vec::new();
    for factor in factors {
      match as_ratio(&factor) {
        Some((n, d)) => rate = (rate.0 * n, rate.1 * d),
        None => rest.push(factor),
      }
    }
    if rest.is_empty() {
      return None;
    }
    let base = super::expand::build_product(rest);
    Some((rate, base))
  }
  fn contains_exponential(e: &Expr) -> bool {
    if exponential_rate(e).is_some() {
      return true;
    }
    match e {
      Expr::FunctionCall { args, .. } | Expr::List(args) => {
        args.iter().any(contains_exponential)
      }
      Expr::BinaryOp { left, right, .. } => {
        contains_exponential(left) || contains_exponential(right)
      }
      Expr::UnaryOp { operand, .. } => contains_exponential(operand),
      _ => false,
    }
  }

  // An earlier Simplify candidate may have wrapped the sum as
  // `Times[c, Plus[…]]`; distribute that content back so the terms show.
  let terms = {
    let direct = super::coefficient::collect_additive_terms(expr);
    if direct.len() >= 2 {
      direct
    } else {
      let mut factors = Vec::new();
      signed_factors(expr, &mut factors);
      let (sums, rest): (Vec<Expr>, Vec<Expr>) = factors
        .into_iter()
        .partition(|f| super::coefficient::collect_additive_terms(f).len() > 1);
      let content = (sums.len() == 1)
        .then(|| {
          crate::evaluator::evaluate_expr_to_expr(
            &super::expand::build_product(rest),
          )
          .ok()
        })
        .flatten()
        .filter(|c| as_ratio(c).is_some());
      match content {
        Some(content) => super::coefficient::collect_additive_terms(&sums[0])
          .into_iter()
          .map(|t| times2(content.clone(), t))
          .filter_map(|t| crate::evaluator::evaluate_expr_to_expr(&t).ok())
          .collect(),
        None => direct,
      }
    }
  };
  if terms.len() < 2 || terms.len() > 24 {
    return None;
  }

  // Rate (over a common denominator later) and coefficient of each term.
  let mut var: Option<Expr> = None;
  let mut parsed: Vec<((i128, i128), Expr)> = Vec::with_capacity(terms.len());
  for term in &terms {
    let mut rate = (0i128, 1i128);
    let mut seen = false;
    let mut coeff_factors: Vec<Expr> = Vec::new();
    let mut term_factors = Vec::new();
    signed_factors(term, &mut term_factors);
    for factor in term_factors {
      if let Some((k, u)) = exponential_rate(&factor) {
        if seen {
          return None;
        }
        match &var {
          Some(v) if !crate::evaluator::pattern_matching::expr_equal(v, &u) => {
            return None;
          }
          Some(_) => {}
          None => var = Some(u),
        }
        rate = k;
        seen = true;
      } else {
        if contains_exponential(&factor) {
          return None;
        }
        coeff_factors.push(factor);
      }
    }
    parsed.push((rate, super::expand::build_product(coeff_factors)));
  }
  let var = var?;

  // Put every rate over one denominator so the gaps are integers.
  let common_den = parsed
    .iter()
    .try_fold(1i128, |acc, ((_, d), _)| lcm_i128(acc, *d))?;
  let nums: Vec<i128> = parsed
    .iter()
    .map(|((n, d), _)| n.checked_mul(common_den / d))
    .collect::<Option<Vec<_>>>()?;
  let min_num = *nums.iter().min()?;
  let step = nums.iter().map(|n| n - min_num).fold(0i128, gcd_i128);
  if step == 0 {
    // One single rate — nothing to regroup.
    return None;
  }
  let degrees: Vec<i128> = nums.iter().map(|n| (n - min_num) / step).collect();
  if degrees.iter().any(|d| *d > 24) {
    return None;
  }

  // P(x) = Σ cᵢ x^dᵢ over a symbol the expression doesn't already use.
  let mut used = std::collections::HashSet::new();
  collect_variables(expr, &mut used);
  let mut x_name = "x$exp".to_string();
  while used.contains(&x_name) {
    x_name.push('$');
  }
  let x = Expr::Identifier(x_name.clone());
  let poly_terms: Vec<Expr> = parsed
    .iter()
    .zip(&degrees)
    .map(|((_, coeff), degree)| match degree {
      0 => coeff.clone(),
      1 => times2(coeff.clone(), x.clone()),
      d => times2(coeff.clone(), pow2(x.clone(), Expr::Integer(*d))),
    })
    .collect();
  let poly = crate::evaluator::evaluate_expr_to_expr(&plus(poly_terms)).ok()?;
  // Factor when the polynomial actually factors; otherwise just collect
  // the coefficients of each power, which is the form wolframscript keeps
  // (`1 + E^t*(-1 + t)`, not the distributed `1 - E^t + E^t*t`).
  let is_sum = |e: &Expr| {
    matches!(e, Expr::FunctionCall { name, .. } if name == "Plus")
      || matches!(
        e,
        Expr::BinaryOp {
          op: BinaryOperator::Plus | BinaryOperator::Minus,
          ..
        }
      )
  };
  let factored = super::factor::factor_ast(std::slice::from_ref(&poly))
    .ok()
    .filter(|f| !is_sum(f))
    .or_else(|| super::collect::collect_ast(&[poly.clone(), x.clone()]).ok())
    .unwrap_or(poly);

  // Substitute x back and multiply the pulled-out E^(k_min u) in.
  let step_rate = make_ratio(step, common_den);
  let x_value = pow2(
    const_expr("E"),
    match &step_rate {
      Expr::Integer(1) => var.clone(),
      other => times2(other.clone(), var.clone()),
    },
  );
  let substituted = crate::syntax::substitute_variable(
    &factored,
    &x_name,
    &crate::evaluator::evaluate_expr_to_expr(&x_value).ok()?,
  );
  let min_rate = make_ratio(min_num, common_den);
  let result = if matches!(min_rate, Expr::Integer(0)) {
    substituted
  } else {
    times2(
      pow2(
        const_expr("E"),
        crate::evaluator::evaluate_expr_to_expr(&times2(min_rate, var)).ok()?,
      ),
      substituted,
    )
  };
  crate::evaluator::evaluate_expr_to_expr(&result).ok()
}

/// `n/d` as an exact number: an `Integer` when it divides, a `Rational`
/// in lowest terms otherwise.
fn make_ratio(n: i128, d: i128) -> Expr {
  let g = gcd_i128(n, d).max(1);
  let (mut n, mut d) = (n / g, d / g);
  if d < 0 {
    n = -n;
    d = -d;
  }
  if d == 1 {
    Expr::Integer(n)
  } else {
    make_rational(n, d)
  }
}

/// Least common multiple, `None` on overflow.
fn lcm_i128(a: i128, b: i128) -> Option<i128> {
  let g = gcd_i128(a, b);
  if g == 0 {
    return Some(0);
  }
  (a / g).checked_mul(b)
}

/// The positive integer radicand of a term of the form
/// `(±integer/rational coefficient) * Sqrt[n]` — None for any other shape.
fn term_sqrt_radicand(term: &Expr) -> Option<i128> {
  let is_numeric = |e: &Expr| {
    matches!(e, Expr::Integer(_))
      || matches!(e, Expr::FunctionCall { name, args }
          if name == "Rational" && args.len() == 2)
  };
  let sqrt_radicand = |e: &Expr| -> Option<i128> {
    match e {
      Expr::FunctionCall { name, args }
        if name == "Sqrt" && args.len() == 1 =>
      {
        match &args[0] {
          Expr::Integer(n) if *n > 1 => Some(*n),
          _ => None,
        }
      }
      Expr::FunctionCall { name, args }
        if name == "Power" && args.len() == 2 =>
      {
        match (&args[0], &args[1]) {
          (Expr::Integer(n), Expr::FunctionCall { name: rn, args: ra })
            if *n > 1
              && rn == "Rational"
              && matches!(
                ra.as_slice(),
                [Expr::Integer(1), Expr::Integer(2)]
              ) =>
          {
            Some(*n)
          }
          _ => None,
        }
      }
      Expr::BinaryOp {
        op: BinaryOperator::Power,
        left,
        right,
      } => match (left.as_ref(), right.as_ref()) {
        (Expr::Integer(n), Expr::FunctionCall { name: rn, args: ra })
          if *n > 1
            && rn == "Rational"
            && matches!(
              ra.as_slice(),
              [Expr::Integer(1), Expr::Integer(2)]
            ) =>
        {
          Some(*n)
        }
        _ => None,
      },
      _ => None,
    }
  };
  match term {
    Expr::UnaryOp {
      op: UnaryOperator::Minus,
      operand,
    } => term_sqrt_radicand(operand),
    Expr::FunctionCall { name, args } if name == "Times" && args.len() == 2 => {
      if is_numeric(&args[0]) {
        sqrt_radicand(&args[1])
      } else {
        None
      }
    }
    Expr::BinaryOp {
      op: BinaryOperator::Times,
      left,
      right,
    } => {
      if is_numeric(left) {
        sqrt_radicand(right)
      } else {
        None
      }
    }
    other => sqrt_radicand(other),
  }
}

/// General SimplifyCount emulation, decoded exactly on radical-sum probes
/// (wolframscript's Simplify`SimplifyCount): integers cost their decimal
/// digit count plus one when negative, Rational[n, d] costs both parts
/// plus one, every other atom costs 1, and every compound node costs one
/// plus its children.
/// Count a displayed quotient as its canonical flat product of factors
/// and inverses. Divide is a display node, not a Wolfram Language head;
/// counting it directly underestimates factored denominators.
fn wl_quotient_simplify_count(num: &Expr, den: &Expr) -> i64 {
  let mut coefficient = Expr::Integer(1);
  let mut costs = Vec::new();
  for factor in collect_times_factors(num) {
    if crate::functions::math_ast::expr_to_rational(&factor).is_some() {
      coefficient =
        crate::functions::math_ast::times_ast(&[coefficient.clone(), factor])
          .unwrap_or(coefficient);
    } else {
      costs.push(wl_simplify_count(&factor));
    }
  }
  for factor in collect_times_factors(den) {
    if crate::functions::math_ast::expr_to_rational(&factor).is_some() {
      coefficient =
        crate::functions::math_ast::divide_two(&coefficient, &factor)
          .unwrap_or(coefficient);
    } else {
      let inverse =
        crate::functions::math_ast::power_two(&factor, &Expr::Integer(-1))
          .unwrap_or_else(|_| pow2(factor, Expr::Integer(-1)));
      costs.push(wl_simplify_count(&inverse));
    }
  }
  if !matches!(coefficient, Expr::Integer(1)) {
    costs.push(wl_simplify_count(&coefficient));
  }
  (costs.iter().sum::<i64>() + i64::from(costs.len() > 1)).max(1)
}

pub(crate) fn wl_simplify_count(e: &Expr) -> i64 {
  // A complex number is the atom Complex[re, im], both parts machine
  // reals when either is: `2 + 3 I` counts 3, `2.5 + I` counts 5.
  if !matches!(e, Expr::Identifier(_) | Expr::Constant(_))
    && crate::functions::predicate_ast::is_complex_number(e)
    && let Some((re, im)) =
      crate::evaluator::dispatch::complex_and_special::split_real_imag_symbolic(
        e,
      )
    && !matches!(im, Expr::Integer(0))
  {
    let inexact = |x: &Expr| matches!(x, Expr::Real(_));
    return if inexact(&re) || inexact(&im) {
      5
    } else {
      1 + wl_simplify_count(&re) + wl_simplify_count(&im)
    };
  }
  match e {
    Expr::BinaryOp {
      op: BinaryOperator::Divide,
      left,
      right,
    } => wl_quotient_simplify_count(left, right),
    Expr::Integer(n) => quotient_cost::sc_int(*n),
    Expr::BigInteger(n) => {
      let s = n.to_string();
      s.trim_start_matches('-').len() as i64 + i64::from(s.starts_with('-'))
    }
    Expr::FunctionCall { name, args }
      if name == "Rational" && args.len() == 2 =>
    {
      1 + wl_simplify_count(&args[0]) + wl_simplify_count(&args[1])
    }
    // Sqrt[n] is Power[n, Rational[1, 2]] in WL's internal form: a Power
    // head plus the Rational exponent's three units.
    Expr::FunctionCall { name, args } if name == "Sqrt" && args.len() == 1 => {
      4 + wl_simplify_count(&args[0])
    }
    Expr::Real(_) | Expr::BigFloat(_, _) => 2,
    // I is Complex[0, 1].
    Expr::Identifier(name) | Expr::Constant(name) if name == "I" => 3,
    Expr::Identifier(_) | Expr::Constant(_) | Expr::String(_) => 1,
    Expr::UnaryOp {
      op: UnaryOperator::Minus,
      operand,
    } => negated_simplify_count(operand),
    // a - b is Plus[a, Times[-1, b]].
    Expr::BinaryOp {
      op: BinaryOperator::Minus,
      left,
      right,
    } => 1 + wl_simplify_count(left) + negated_simplify_count(right),
    // Nested a + (b + c) and a*(b*c) are one flat Plus / Times.
    Expr::BinaryOp {
      op: BinaryOperator::Plus | BinaryOperator::Times,
      ..
    } => {
      use crate::functions::expr_form::{ExprForm, decompose_expr};
      match decompose_expr(e) {
        ExprForm::Composite { children, .. } => {
          1 + children.iter().map(wl_simplify_count).sum::<i64>()
        }
        ExprForm::Atom(_) => 1,
      }
    }
    Expr::UnaryOp { operand, .. } => 1 + wl_simplify_count(operand),
    Expr::BinaryOp { left, right, .. } => {
      1 + wl_simplify_count(left) + wl_simplify_count(right)
    }
    // `-I a` is Times[Complex[0, -1], a].
    Expr::FunctionCall { name, args }
      if name == "Times"
        && args.len() > 2
        && matches!(args[0], Expr::Integer(_))
        && matches!(&args[1], Expr::Identifier(i) if i == "I") =>
    {
      let number = 2 + wl_simplify_count(&args[0]);
      1 + number + args[2..].iter().map(wl_simplify_count).sum::<i64>()
    }
    Expr::FunctionCall { args, .. } | Expr::List(args) => {
      1 + args.iter().map(wl_simplify_count).sum::<i64>()
    }
    Expr::CurriedCall { func, args } => {
      wl_simplify_count(func) + args.iter().map(wl_simplify_count).sum::<i64>()
    }
    _ => {
      // Any other compound form (a rule, a pure function) by its FullForm.
      use crate::functions::expr_form::{ExprForm, decompose_expr};
      match decompose_expr(e) {
        ExprForm::Composite { children, .. } => {
          1 + children.iter().map(wl_simplify_count).sum::<i64>()
        }
        ExprForm::Atom(_) => 1,
      }
    }
  }
}

/// SimplifyCount of `-e` in WL's FullForm: the sign folds into a number or
/// into a product's leading numeric coefficient (`-5` is one negative
/// integer, `-(5*x)` is Times[-5, x]); any other product gains a -1 factor
/// (`-(a*b)` is Times[-1, a, b]) and anything else the Times[-1, e] wrapper.
fn negated_simplify_count(e: &Expr) -> i64 {
  let negated_number = |n: &Expr| -> Option<i64> {
    match n {
      Expr::Integer(k) => Some(quotient_cost::sc_int(-*k)),
      Expr::BigInteger(k) => Some(wl_simplify_count(&Expr::BigInteger(-k))),
      Expr::FunctionCall { name, args }
        if name == "Rational" && args.len() == 2 =>
      {
        match &args[0] {
          Expr::Integer(k) => {
            Some(1 + quotient_cost::sc_int(-*k) + wl_simplify_count(&args[1]))
          }
          _ => None,
        }
      }
      _ => None,
    }
  };
  if let Some(c) = negated_number(e) {
    return c;
  }
  match e {
    Expr::FunctionCall { name, args }
      if name == "Times" && !args.is_empty() =>
    {
      match negated_number(&args[0]) {
        Some(c) => 1 + c + args[1..].iter().map(wl_simplify_count).sum::<i64>(),
        None => wl_simplify_count(e) + 2,
      }
    }
    Expr::BinaryOp {
      op: BinaryOperator::Times,
      left,
      right,
    } => match negated_number(left) {
      Some(c) => 1 + c + wl_simplify_count(right),
      None => wl_simplify_count(e) + 2,
    },
    _ => 3 + wl_simplify_count(e),
  }
}

/// wolframscript's Simplify preference order for competing forms: the
/// digit-weighted complexity first (integers count by decimal digits),
/// then the number of negative integer leaves (so `3 - 3x` beats
/// `-3*(-1 + x)` while `-2*(1 + x)` beats `-2 - 2x`); full ties prefer
/// the candidate (callers compare with <=).
/// True when the expression is built purely from numbers, symbols and the
/// arithmetic heads — the shapes Factor/FactorSquareFree treat as
/// polynomials. Sums with other functions (Sin[x], Log[x], …) are not.
pub(super) fn polynomial_like(e: &Expr) -> bool {
  use BinaryOperator as B;
  match e {
    Expr::Integer(_)
    | Expr::BigInteger(_)
    | Expr::Real(_)
    | Expr::Identifier(_)
    | Expr::Constant(_) => true,
    Expr::BinaryOp { op, left, right } => match op {
      B::Plus | B::Minus | B::Times => {
        polynomial_like(left) && polynomial_like(right)
      }
      // Only non-negative integer powers keep a sum polynomial — fractions
      // (Divide, x^-1) must keep the full Factor candidate.
      B::Power => {
        matches!(right.as_ref(), Expr::Integer(n) if *n >= 0)
          && polynomial_like(left)
      }
      _ => false,
    },
    Expr::UnaryOp { operand, .. } => polynomial_like(operand),
    Expr::FunctionCall { name, args } if name == "Power" && args.len() == 2 => {
      matches!(&args[1], Expr::Integer(n) if *n >= 0)
        && polynomial_like(&args[0])
    }
    Expr::FunctionCall { name, args }
      if matches!(name.as_str(), "Plus" | "Times" | "Rational" | "Complex") =>
    {
      args.iter().all(polynomial_like)
    }
    _ => false,
  }
}

fn simplify_cost_key(e: &Expr) -> (usize, usize) {
  fn negative_ints(e: &Expr) -> usize {
    match e {
      Expr::Integer(n) => usize::from(*n < 0),
      Expr::BigInteger(n) => usize::from(n < &BigInt::from(0)),
      Expr::BinaryOp { left, right, .. } => {
        negative_ints(left) + negative_ints(right)
      }
      Expr::UnaryOp { operand, .. } => 1 + negative_ints(operand),
      Expr::FunctionCall { args, .. } | Expr::List(args) => {
        args.iter().map(negative_ints).sum()
      }
      _ => 0,
    }
  }
  (complexity_digits(e), negative_ints(e))
}

fn exprs_equal(a: &Expr, b: &Expr) -> bool {
  expr_to_string(a) == expr_to_string(b)
}

/// Apply `together_expr` only to proper sub-expressions of `expr`, leaving the
/// outermost operator untouched. Used to combine inner fractions inside an
/// expression whose top-level combining doesn't help.
fn together_subexpressions(expr: &Expr) -> Expr {
  match expr {
    Expr::BinaryOp { op, left, right } => {
      let l = super::together::together_expr(left);
      let r = super::together::together_expr(right);
      binop(*op, l, r)
    }
    Expr::UnaryOp { op, operand } => Expr::UnaryOp {
      op: *op,
      operand: Box::new(super::together::together_expr(operand)),
    },
    Expr::FunctionCall { name, args } if name == "Plus" || name == "Times" => {
      let new_args: Vec<Expr> =
        args.iter().map(super::together::together_expr).collect();
      Expr::FunctionCall {
        name: name.clone(),
        args: new_args.into(),
      }
    }
    _ => expr.clone(),
  }
}

/// FullSimplify[expr] or FullSimplify[expr, assum]
/// `Simplify[e, e]`: what is assumed is true.
fn is_own_assumption(args: &[Expr]) -> bool {
  matches!(args, [e, assumed]
    if !matches!(e, Expr::List(_))
      && !crate::syntax::is_rule_expr(e)
      && !crate::functions::predicate_ast::is_numeric_q(e)
      && crate::evaluator::expr_equal(e, assumed))
}

pub fn full_simplify_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let before = FULL_SIMPLIFYING.replace(true);
  let simplified = full_simplify_ast_any(args);
  FULL_SIMPLIFYING.set(before);
  let simplified = simplified?;
  let simplified = if args.len() == 1
    && crate::functions::dsolve_tools::mentions_head(&simplified, "Abs")
  {
    absolute_squares(&simplified)
  } else {
    simplified
  };
  Ok(match args.first() {
    Some(original) => keep_numeric_root(original, simplified),
    None => simplified,
  })
}

fn full_simplify_ast_any(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if is_own_assumption(args) {
    return Ok(bool_expr(true));
  }
  if args.is_empty() {
    return Err(InterpreterError::EvaluationError(
      "FullSimplify expects at least 1 argument".into(),
    ));
  }
  if args.len() >= 2 {
    let (combined, _) = combine_assumption_args(&args[1..]);
    return Ok(factorials_as_gamma(&simplify_with_assumptions(
      &args[0], &combined, true,
    )));
  }
  if let Some(rewritten) = log_of_small_powers(&args[0]) {
    return full_simplify_ast(&[rewritten]);
  }
  // Thread over Lists
  if let Expr::List(items) = &args[0] {
    let results: Vec<Expr> = items
      .iter()
      .map(|e| {
        let simplified = finishing_passes(
          e,
          apply_active_assumptions(&full_simplify_expr_with_together(e)),
        );
        with_square_radical(roots_in_factors(e, simplified))
      })
      .map(|e| factorials_as_gamma(&e))
      .collect();
    return Ok(Expr::List(results.into()));
  }
  let simplified = full_simplify_expr_with_together(&args[0]);
  if is_exact_equation(&args[0]) && is_exact_equation(&simplified) {
    if let Expr::Comparison {
      operands,
      operators,
    } = &args[0]
      && is_zero_constant(&full_simplify_expr_with_together(&minus2(
        operands[0].clone(),
        operands[1].clone(),
      )))
    {
      return Ok(bool_expr(matches!(operators[0], ComparisonOp::Equal)));
    }
    return Ok(apply_active_assumptions(&simplify_expr(&args[0])));
  }
  let simplified = finishing_passes(
    &args[0],
    flatten_nested_sum(apply_active_assumptions(&simplified)),
  );
  Ok(factorials_as_gamma(&with_square_radical(roots_in_factors(
    &args[0], simplified,
  ))))
}

/// [`settle_quotient_form`] for a denominator with roots, or for machine
/// numbers.
fn roots_in_factors(input: &Expr, result: Expr) -> Expr {
  let (_, den) = super::together::extract_num_den(input);
  let mut variables = std::collections::HashSet::new();
  collect_variables(&den, &mut variables);
  if crate::syntax::contains_inexact(input)
    || variables
      .iter()
      .any(|v| !super::polynomial_q::is_polynomial(&den, v))
  {
    settle_quotient_form(input, result)
  } else {
    result
  }
}

/// `(n + 5)!` as `Gamma[6 + n]`: the factorial of a sum with a number in it
/// is the simpler one as a Gamma function.
fn factorials_as_gamma(e: &Expr) -> Expr {
  if !crate::functions::dsolve_tools::mentions_head(e, "Factorial") {
    return e.clone();
  }
  fn go(e: &Expr) -> Expr {
    let e = crate::syntax::map_children(e, &go);
    if let Expr::FunctionCall { name, args } = &e
      && let (
        "Factorial",
        [
          Expr::FunctionCall {
            name: sum,
            args: terms,
          },
        ],
      ) = (name.as_str(), &args[..])
      && sum == "Plus"
      && terms.iter().any(|t| {
        matches!(t, Expr::Integer(_))
          || matches!(t, Expr::FunctionCall { name, .. } if name == "Rational")
      })
    {
      let mut terms = terms.to_vec();
      terms.push(Expr::Integer(1));
      return call1("Gamma", plus(terms));
    }
    e
  }
  let changed = go(e);
  crate::evaluator::evaluate_expr_to_expr(&changed).unwrap_or(changed)
}

/// A `Root` object by itself as a radical, when that is simpler:
/// `Root[-2 + #^3 &, 1]` is `2^(1/3)`. (Square roots of numbers that are not
/// real are not looked at.)
fn root_as_radical(result: &Expr) -> Option<Expr> {
  let Expr::FunctionCall { name, args } = result else {
    return None;
  };
  if name != "Root" || !matches!(args.first(), Some(Expr::Function { .. })) {
    return None;
  }
  let radical =
    super::to_radicals::to_radicals_ast(std::slice::from_ref(result)).ok()?;
  fn has_complex_sum(e: &Expr) -> bool {
    (matches!(e, Expr::FunctionCall { name, .. } if name == "Plus")
      && super::contains_var(e, "I"))
      || crate::syntax::expr_children(e)
        .into_iter()
        .any(has_complex_sum)
  }
  let is_root =
    matches!(&radical, Expr::FunctionCall { name, .. } if name == "Root");
  (!is_root
    && !has_complex_sum(&radical)
    && wl_simplify_count(&radical) < wl_simplify_count(result))
  .then_some(radical)
}

/// The final result, or the radical of its square when that is cheaper.
fn with_square_radical(result: Expr) -> Expr {
  if let Some(radical) = root_as_radical(&result) {
    return radical;
  }
  // The result is measured as it evaluates.
  let evaluated = crate::evaluator::evaluate_expr_to_expr(&result)
    .unwrap_or_else(|_| result.clone());
  let cost = wl_simplify_count(&evaluated);
  square_radical_candidates(&evaluated)
    .into_iter()
    .filter(|(alt, wins_tie)| {
      let c = wl_simplify_count(alt);
      c < cost || *wins_tie && c == cost
    })
    .min_by_key(|(alt, _)| wl_simplify_count(alt))
    .map_or(result, |(alt, _)| alt)
}

/// A result assembled as `Plus[Plus[…], …]` (a polynomial part plus a
/// remainder) is not canonical: re-evaluating flattens and orders it, so
/// `2 - 5 x + 5 x^2 - 5/x` prints `2 - 5/x - 5 x + 5 x^2` as Simplify's does.
fn flatten_nested_sum(expr: Expr) -> Expr {
  let is_sum = |e: &Expr| {
    matches!(e, Expr::FunctionCall { name, .. } if name == "Plus")
      || matches!(
        e,
        Expr::BinaryOp {
          op: crate::syntax::BinaryOperator::Plus
            | crate::syntax::BinaryOperator::Minus,
          ..
        }
      )
  };
  let nested = match &expr {
    Expr::FunctionCall { name, args } if name == "Plus" => {
      args.iter().any(is_sum)
    }
    Expr::BinaryOp {
      op:
        crate::syntax::BinaryOperator::Plus | crate::syntax::BinaryOperator::Minus,
      left,
      right,
    } => is_sum(left) || is_sum(right),
    _ => false,
  };
  if !nested {
    return expr;
  }
  crate::evaluator::evaluate_expr_to_expr(&expr).unwrap_or(expr)
}

/// Full-simplify variant that also tries Together (whole and sub-expression)
/// and picks the simpler form.
fn full_simplify_expr_with_together(expr: &Expr) -> Expr {
  if let Some(value) = rational_value_of_square_radicals(expr) {
    return value;
  }
  let simplified = full_simplify_expr(expr);
  let mut best = simplified.clone();
  let mut best_c = wl_simplify_count(&best);

  let togethered = super::together::together_expr(&simplified);
  let tc = wl_simplify_count(&togethered);
  if tc < best_c {
    let resimplified = full_simplify_expr(&togethered);
    let rc = wl_simplify_count(&resimplified);
    if rc <= tc {
      best = resimplified;
      best_c = rc;
    } else {
      best = togethered;
      best_c = tc;
    }
  }

  let sub_togethered = together_subexpressions(&simplified);
  let sc = wl_simplify_count(&sub_togethered);
  if sc < best_c {
    best = sub_togethered;
    let _ = best_c;
  }

  // (What Simplify factors may be shorter than its full factorization.)
  if collect_additive_terms(&best).len() > 1
    && crate::evaluator::expr_equal(&best, expr)
    && let Ok(simple) = simplify_ast(std::slice::from_ref(expr))
    && wl_simplify_count(&simple) <= wl_simplify_count(&best)
  {
    best = simple;
  }

  let best = simplify_call_arguments(&best, &full_simplify_expr_with_together);
  // FullSimplify tries at least everything Simplify does, including the
  // double-angle fold `2 Cos[x] Sin[x]` → `Sin[2 x]` and the trig expansion.
  let best = try_double_angles(&best).unwrap_or(best);
  trig_expand_candidate(expr, &best, &full_simplify_expr_with_together)
    .unwrap_or(best)
}

/// A real algebraic number x written as the radical of its square,
/// `±Sqrt[x^2]` or `±1/Sqrt[x^-2]`, each power reduced to a quadratic
/// radical, with or without its content pulled out: `1/(Sqrt[5] - Sqrt[2])`
/// is `1/Sqrt[7 - 2 Sqrt[10]]`, `4 Sqrt[133]/(Sqrt[2] + Sqrt[10])` is
/// `Sqrt[133 (3 - Sqrt[5])]`, `Sqrt[6]/(1 + Sqrt[3])` is `Sqrt[6 - 3
/// Sqrt[3]]`. A bare root of an integral radicand is denested
/// (`1/(Sqrt[3] - Sqrt[2])` is `Sqrt[5 + 2 Sqrt[6]]`, so `Sqrt[2] +
/// Sqrt[3]`), and x itself may reduce to a quadratic radical
/// (`Sqrt[2]/(Sqrt[5] - Sqrt[2])` is `(2 + Sqrt[10])/3`). The candidates
/// with their costs.
fn square_radical_candidates(x: &Expr) -> Vec<(Expr, bool)> {
  let mut variables = std::collections::HashSet::new();
  collect_variables(x, &mut variables);
  if !variables.is_empty() || !contains_sqrt_call(x) {
    return Vec::new();
  }
  let Some(value) = crate::functions::math_ast::try_eval_to_f64(x) else {
    return Vec::new();
  };
  if !value.is_finite() || value == 0.0 {
    return Vec::new();
  }
  let eval = |e: Expr| crate::evaluator::evaluate_expr_to_expr(&e).ok();
  let quadratic = |reduced: &Expr| {
    crate::functions::math_ast::expr_to_rational(reduced).is_none()
      && contains_sqrt_call(reduced)
      && !matches!(reduced, Expr::FunctionCall { name, .. } if name == "Root")
  };
  // The reduced power and its content-factored form.
  let reduced_powers = |n: i128| -> Vec<Expr> {
    let Some(power) = eval(pow2(x.clone(), Expr::Integer(n))) else {
      return Vec::new();
    };
    let Ok(reduced) = super::root_reduce_ast(&[power]) else {
      return Vec::new();
    };
    if !quadratic(&reduced) {
      return Vec::new();
    }
    // The factored form first: it wins a tie (`Sqrt[133 (3 - Sqrt[5])]`).
    let mut forms = Vec::new();
    if let Ok(factored) = crate::functions::polynomial_ast::factor_terms_ast(
      std::slice::from_ref(&reduced),
    ) {
      forms.push(factored);
    }
    forms.push(reduced);
    forms
  };
  let sign = |e: Expr| {
    if value < 0.0 { eval(neg1(e)) } else { Some(e) }
  };
  let mut candidates = Vec::new();
  // (First, so that it wins a tie: `-3/(Sqrt[7] - Sqrt[2])` is
  // `3/(Sqrt[2] - Sqrt[7])`.)
  // A quotient may move its sign into the denominator's sum:
  // `-1/(-Sqrt[2] + Sqrt[5])` is `1/(Sqrt[2] - Sqrt[5])`.
  let (numerator, denominator) = super::together::extract_num_den(x);
  if collect_additive_terms(&denominator).len() > 1
    && let Some(numerator) = eval(neg1(numerator))
    && let Some(denominator) = eval(neg1(denominator))
    && let Some(flipped) =
      eval(times2(numerator, pow2(denominator, Expr::Integer(-1))))
  {
    candidates.push((flipped, false));
  }
  let cost = wl_simplify_count(x);
  for radicand in reduced_powers(2) {
    let primitive = crate::functions::polynomial_ast::factor_terms_ast(
      std::slice::from_ref(&radicand),
    )
    .is_ok_and(|f| expr_to_string(&f) == expr_to_string(&radicand));
    let Some(root) = eval(call1("Sqrt", radicand)) else {
      continue;
    };
    // A bare root of a sum denests: Sqrt[5 + 2 Sqrt[6]] is Sqrt[2] +
    // Sqrt[3]. One with a coefficient does when it is itself no dearer
    // than x: `3/(Sqrt[7] - Sqrt[2])` is `3 Sqrt[9 + 2 Sqrt[14]]/5`, so
    // `3 (Sqrt[2] + Sqrt[7])/5`, but `1/(Sqrt[5] - Sqrt[2])` does not
    // become `(Sqrt[2] + Sqrt[5])/3`, nor a negative x
    // (`-3/(Sqrt[7] - Sqrt[2])`).
    let bare = as_sqrt(&root).is_some();
    if bare || value > 0.0 && wl_simplify_count(&root) <= cost {
      let denested = denest_nested_radicals(&root);
      // A denested bare root of a primitive radicand wins a tie:
      // `1/(Sqrt[2] + Sqrt[3])` is `-Sqrt[2] + Sqrt[3]`, while
      // `6/(Sqrt[3] + Sqrt[5])` (`Sqrt[72 - 18 Sqrt[15]]`) stays.
      if expr_to_string(&denested) != expr_to_string(&root)
        && let Some(denested) = eval(denested).and_then(sign)
      {
        candidates.push((denested, bare && primitive));
      }
    }
    // The root of a positive x and a primitive radicand wins a tie:
    // `(Sqrt[2] + Sqrt[6])/4` is `Sqrt[2 + Sqrt[3]]/2`, while
    // `5 Sqrt[2] - Sqrt[10]` does not become `Sqrt[60 - 20 Sqrt[5]]`.
    candidates.extend(sign(root).map(|e| (e, value > 0.0 && primitive)));
  }
  // The reciprocal form only for a reciprocal: `(Sqrt[6] - Sqrt[2])/4` does
  // not become `1/Sqrt[8 + 4 Sqrt[3]]`.
  let reciprocal =
    matches!(super::together::extract_num_den(x).0, Expr::Integer(1));
  for radicand in if reciprocal {
    reduced_powers(-2)
  } else {
    Vec::new()
  } {
    candidates.extend(
      eval(pow2(call1("Sqrt", radicand), Expr::Integer(-1)))
        .and_then(sign)
        .map(|e| (e, false)),
    );
  }
  if let Ok(reduced) = super::root_reduce_ast(std::slice::from_ref(x))
    && quadratic(&reduced)
  {
    let mut primitive = true;
    if let Ok(factored) = crate::functions::polynomial_ast::factor_terms_ast(
      std::slice::from_ref(&reduced),
    ) {
      primitive = eval(reduced.clone()).is_some_and(|r| {
        crate::syntax::expr_to_input_form(&factored)
          == crate::syntax::expr_to_input_form(&r)
      });
      candidates.push((factored, false));
    }
    // Expanded with an integer constant term and no content it wins a tie:
    // `1/(2 + Sqrt[6])` is `-1 + Sqrt[3/2]`, but `-2/(1 + Sqrt[5])` does
    // not become `1/2 - Sqrt[5]/2`, nor `5/(2 + Sqrt[3])` `10 - 5 Sqrt[3]`
    // (its content gives `-5 (-2 + Sqrt[3])`).
    if let Some(expanded) = eval(expand_and_combine(&reduced))
      && let Expr::FunctionCall { name, args } = &expanded
      && name == "Plus"
    {
      let integral = args
        .iter()
        .any(|t| matches!(t, Expr::Integer(_) | Expr::BigInteger(_)));
      candidates.push((expanded.clone(), integral && primitive));
    }
    candidates.push((reduced, false));
  }
  candidates
}

pub(super) fn contains_sqrt_call(e: &Expr) -> bool {
  as_sqrt(e).is_some()
    || crate::syntax::expr_children(e)
      .into_iter()
      .any(contains_sqrt_call)
}

/// Simplify and FullSimplify reach inside function calls: every compound
/// argument is simplified on its own and kept when that makes it strictly
/// cheaper by SimplifyCount — `Sin[1 + 2x + x^2]` -> `Sin[(1 + x)^2]`, but a
/// tie such as `f[6 - 5x + x^2]` (`(-3 + x)*(-2 + x)` costs the same) keeps
/// the argument (wolframscript-verified). Sums, products and lists are only
/// descended through, since the caller simplified them as a whole; heads
/// that hold their arguments are left alone.
fn simplify_call_arguments(
  expr: &Expr,
  simplify: &dyn Fn(&Expr) -> Expr,
) -> Expr {
  use crate::evaluator::Attributes;
  let holds = |name: &str| {
    let builtin = crate::evaluator::get_builtin_attributes(name);
    [
      Attributes::HoldAll,
      Attributes::HoldFirst,
      Attributes::HoldRest,
      Attributes::HoldAllComplete,
    ]
    .into_iter()
    .any(|a| builtin.contains(a) || crate::func_attrs_contains(name, a))
  };
  let is_compound = |e: &Expr| {
    matches!(
      e,
      Expr::FunctionCall { .. } | Expr::BinaryOp { .. } | Expr::UnaryOp { .. }
    )
  };
  match expr {
    Expr::List(items) => Expr::List(
      items
        .iter()
        .map(|e| simplify_call_arguments(e, simplify))
        .collect(),
    ),
    Expr::FunctionCall { name, args }
      if matches!(name.as_str(), "Plus" | "Times") =>
    {
      let new_args: Vec<Expr> = args
        .iter()
        .map(|e| simplify_call_arguments(e, simplify))
        .collect();
      if new_args
        .iter()
        .zip(args.iter())
        .all(|(n, o)| exprs_equal(n, o))
      {
        return expr.clone();
      }
      crate::evaluator::evaluate_expr_to_expr(&call(name, new_args))
        .unwrap_or_else(|_| expr.clone())
    }
    // Polynomial reciprocals are optimized as whole quotients above.
    // Simplifying their bases again can introduce a partial factorization
    // that the quotient candidate selection deliberately rejected.
    Expr::FunctionCall { name, args }
      if name == "Power"
        && args.len() == 2
        && matches!(&args[1], Expr::Integer(n) if *n < 0)
        && polynomial_like(&args[0]) =>
    {
      expr.clone()
    }
    Expr::FunctionCall { name, args }
      if !matches!(name.as_str(), "Rational" | "Complex") && !holds(name) =>
    {
      let new_args: Vec<Expr> = args
        .iter()
        .map(|a| {
          if is_compound(a) {
            simplify(a)
          } else {
            a.clone()
          }
        })
        .collect();
      if new_args
        .iter()
        .zip(args.iter())
        .all(|(n, o)| exprs_equal(n, o))
      {
        return expr.clone();
      }
      // Judge the re-evaluated call, not the bare arguments: a factored
      // denominator `Power[(1 + x)*(2 + 3*x), -1]` splits into two powers
      // and costs more than the expanded one it replaced.
      match crate::evaluator::evaluate_expr_to_expr(&call(name, new_args)) {
        Ok(candidate)
          if wl_simplify_count(&candidate) < wl_simplify_count(expr) =>
        {
          candidate
        }
        _ => expr.clone(),
      }
    }
    // Operator forms (`E^(…)`, `a - b`, `-f[x]`) go through their FullForm
    // head.
    Expr::BinaryOp { .. } | Expr::UnaryOp { .. } => {
      use crate::functions::expr_form::{ExprForm, decompose_expr};
      match decompose_expr(expr) {
        ExprForm::Composite { head, children }
          if matches!(head.as_str(), "Plus" | "Times" | "Power") =>
        {
          let as_call = call(&head, children);
          let result = simplify_call_arguments(&as_call, simplify);
          if exprs_equal(&result, &as_call) {
            expr.clone()
          } else {
            result
          }
        }
        _ => expr.clone(),
      }
    }
    _ => expr.clone(),
  }
}

/// Retrieve the current `$Assumptions` from the environment, if any, as an Expr.
/// Returns None when `$Assumptions` is unset or equals `True`.
/// Whether `lhs == rhs` becomes an identity once both sides are put through
/// the rewrites in `normalize_for_identity` (mirror symmetry, parity, …).
fn sides_agree_after_identities(lhs: &Expr, rhs: &Expr) -> bool {
  let assumptions = current_assumptions();
  let info = assumptions.as_ref().map_or_else(
    || extract_assumption_info(&bool_expr(true)),
    extract_assumption_info,
  );
  let l = normalize_for_identity(lhs, &info);
  let r = normalize_for_identity(rhs, &info);
  let (Ok(l), Ok(r)) = (
    crate::evaluator::evaluate_expr_to_expr(&l),
    crate::evaluator::evaluate_expr_to_expr(&r),
  ) else {
    return false;
  };
  let mut diff = super::expand_and_combine(&minus2(l, r));
  // Integer assumptions settle signs like (-1)^(2 n) == 1.
  if let Some(assum) = &assumptions {
    diff = super::expand_and_combine(&refine_expr(&diff, &info, assum));
  }
  if matches!(diff, Expr::Integer(0))
    || is_zero_constant(&simplify_expr_with_together(&diff))
  {
    return true;
  }
  // Last resort: write special functions out (Sinc[x] → Sin[x]/x,
  // Haversine[x] → (1 - Cos[x])/2) and reduce the trigonometric powers.
  let Ok(expanded) = crate::evaluator::evaluate_expr_to_expr(&call(
    "TrigReduce",
    vec![call("FunctionExpand", vec![diff])],
  )) else {
    return false;
  };
  let expanded = super::expand_and_combine(&expanded);
  matches!(expanded, Expr::Integer(0))
    || is_zero_constant(&simplify_expr_with_together(&expanded))
}

/// Functions with the mirror property f(z*) == f(z)* (Schwarz reflection),
/// as Wolfram's FullSimplify applies it.
const MIRROR_FUNCTIONS: &[&str] = &[
  "Sin",
  "Cos",
  "Tan",
  "Cot",
  "Sec",
  "Csc",
  "Sinh",
  "Cosh",
  "Tanh",
  "Coth",
  "Sech",
  "Csch",
  "SinDegrees",
  "CosDegrees",
  "TanDegrees",
  "CotDegrees",
  "SecDegrees",
  "CscDegrees",
  "ArcTan",
  "ArcCot",
  "ArcSinh",
  "ArcCsch",
  "ArcTanDegrees",
  "ArcCotDegrees",
  "Exp",
  "Gamma",
  "Beta",
  "Zeta",
  "Erf",
  "Erfc",
  "Erfi",
  "LogisticSigmoid",
  "Haversine",
  "PascalBinomial",
];

/// Rewrites used to decide an identity `lhs == rhs`:
///  * mirror symmetry: Conjugate[f[z, …]] → f[Conjugate[z], …];
///  * Arg[Conjugate[z]] → -Arg[z] when z is assumed not negative;
///  * parity of the Bessel functions for an integer order n:
///    BesselJ[n, -z] → (-1)^n BesselJ[n, z], BesselI likewise, and
///    BesselY[-n, z] → (-1)^n BesselY[n, z].
fn normalize_for_identity(expr: &Expr, info: &AssumptionInfo) -> Expr {
  let expr = match expr {
    Expr::FunctionCall { name, args } => Expr::FunctionCall {
      name: name.clone(),
      args: args
        .iter()
        .map(|a| normalize_for_identity(a, info))
        .collect(),
    },
    Expr::BinaryOp { op, left, right } => Expr::BinaryOp {
      op: *op,
      left: Box::new(normalize_for_identity(left, info)),
      right: Box::new(normalize_for_identity(right, info)),
    },
    Expr::UnaryOp { op, operand } => Expr::UnaryOp {
      op: *op,
      operand: Box::new(normalize_for_identity(operand, info)),
    },
    other => other.clone(),
  };
  let Expr::FunctionCall { name, args } = &expr else {
    return expr;
  };
  match (name.as_str(), args.len()) {
    ("Conjugate", 1) => conjugate_inward(&args[0]).unwrap_or(expr),
    ("Arg", 1) => match &args[0] {
      Expr::FunctionCall {
        name: inner,
        args: inner_args,
      } if inner == "Conjugate"
        && inner_args.len() == 1
        && is_known_nonnegative(&inner_args[0], info) =>
      {
        neg(call("Arg", vec![inner_args[0].clone()]))
      }
      _ => expr,
    },
    ("BesselJ" | "BesselI", 2) if is_known_integer(&args[0], info) => {
      match negated_operand(&args[1]) {
        Some(z) => times(vec![
          pow(Expr::Integer(-1), args[0].clone()),
          call(name, vec![args[0].clone(), z]),
        ]),
        None => expr,
      }
    }
    // Mod[a, -b] == -Mod[-a, b].
    ("Mod", 2) => match negated_operand(&args[1]) {
      Some(b) => neg(call("Mod", vec![neg(args[0].clone()), b])),
      None => expr,
    },
    // |x^n| == |x|^n for real n.
    ("Abs", 1) => match &args[0] {
      Expr::FunctionCall { name: p, args: pa }
        if p == "Power" && pa.len() == 2 && is_known_real(&pa[1], info) =>
      {
        pow(call("Abs", vec![pa[0].clone()]), pa[1].clone())
      }
      Expr::BinaryOp {
        op: BinaryOperator::Power,
        left,
        right,
      } if is_known_real(right, info) => pow(
        call("Abs", vec![left.as_ref().clone()]),
        right.as_ref().clone(),
      ),
      _ => expr,
    },
    // Clip is odd.
    ("Clip", 1) => match negated_operand(&args[0]) {
      Some(x) => neg(call("Clip", vec![x])),
      None => expr,
    },
    // Ramp[x] == (x + RealAbs[x])/2.
    ("Ramp", 1) => times(vec![
      call("Rational", vec![Expr::Integer(1), Expr::Integer(2)]),
      plus(vec![
        args[0].clone(),
        call("RealAbs", vec![args[0].clone()]),
      ]),
    ]),
    // The Hankel functions as J ± I Y.
    (
      "HankelH1" | "HankelH2" | "SphericalHankelH1" | "SphericalHankelH2",
      2,
    ) => {
      let (j, y) = if name.starts_with("Spherical") {
        ("SphericalBesselJ", "SphericalBesselY")
      } else {
        ("BesselJ", "BesselY")
      };
      let sign = if name.ends_with('1') { 1 } else { -1 };
      plus(vec![
        call(j, args.to_vec()),
        times(vec![
          Expr::Integer(sign),
          Expr::Identifier("I".into()),
          call(y, args.to_vec()),
        ]),
      ])
    }
    ("BesselY", 2) if is_known_integer(&args[0], info) => {
      match negated_operand(&args[0]) {
        Some(n) => times(vec![
          pow(Expr::Integer(-1), n.clone()),
          call(name, vec![n, args[1].clone()]),
        ]),
        None => expr,
      }
    }
    _ => expr,
  }
}

/// Conjugate[e] pushed inside: through sums, products, integer powers and
/// the functions with the mirror property; real numbers drop it.
fn conjugate_inward(e: &Expr) -> Option<Expr> {
  let conj = |a: &Expr| {
    conjugate_inward(a).unwrap_or_else(|| call("Conjugate", vec![a.clone()]))
  };
  match e {
    Expr::Integer(_) | Expr::BigInteger(_) | Expr::Real(_) => Some(e.clone()),
    Expr::Constant(c) if matches!(c.as_str(), "Pi" | "E" | "EulerGamma") => {
      Some(e.clone())
    }
    Expr::FunctionCall { name, .. } if name == "Rational" => Some(e.clone()),
    Expr::FunctionCall { name, args }
      if name == "Plus"
        || name == "Times"
        || MIRROR_FUNCTIONS.contains(&name.as_str()) =>
    {
      Some(call(name, args.iter().map(conj).collect()))
    }
    Expr::FunctionCall { name, args }
      if name == "Power"
        && args.len() == 2
        && matches!(args[1], Expr::Integer(_)) =>
    {
      Some(pow(conj(&args[0]), args[1].clone()))
    }
    Expr::BinaryOp { op, left, right }
      if matches!(
        op,
        BinaryOperator::Plus | BinaryOperator::Minus | BinaryOperator::Times
      ) || (matches!(op, BinaryOperator::Divide)) =>
    {
      Some(Expr::BinaryOp {
        op: *op,
        left: Box::new(conj(left)),
        right: Box::new(conj(right)),
      })
    }
    Expr::UnaryOp {
      op: UnaryOperator::Minus,
      operand,
    } => Some(neg1(conj(operand))),
    _ => None,
  }
}

/// `e` when the expression is `-e` (a product with a leading -1).
fn negated_operand(expr: &Expr) -> Option<Expr> {
  match expr {
    Expr::UnaryOp {
      op: UnaryOperator::Minus,
      operand,
    } => Some(operand.as_ref().clone()),
    Expr::FunctionCall { name, args }
      if name == "Times"
        && args.len() >= 2
        && matches!(args[0], Expr::Integer(-1)) =>
    {
      let rest: Vec<Expr> = args[1..].to_vec();
      Some(if rest.len() == 1 {
        rest.into_iter().next().unwrap()
      } else {
        times(rest)
      })
    }
    _ => None,
  }
}

pub(crate) fn current_assumptions() -> Option<Expr> {
  let assumptions_str = crate::ENV.with(|e| {
    e.borrow().get("$Assumptions").map(|sv| match sv {
      crate::StoredValue::Raw(s) => s.clone(),
      crate::StoredValue::ExprVal(e) => expr_to_string(e),
      crate::StoredValue::Association(_) => "True".to_string(),
    })
  })?;
  if assumptions_str == "True" || assumptions_str.is_empty() {
    return None;
  }
  let parsed = crate::syntax::string_to_expr(&assumptions_str).ok()?;
  crate::evaluator::evaluate_expr_to_expr(&parsed).ok()
}

/// Apply any currently active `$Assumptions` (set by `Assuming[...]` or
/// `Simplify[expr, assum]`) to the given already-simplified expression by
/// running it through `refine_expr`. Returns the original expression unchanged
/// when no assumptions are active.
pub(crate) fn apply_active_assumptions(expr: &Expr) -> Expr {
  if let Some(assumption_expr) = current_assumptions() {
    let info = extract_assumption_info(&assumption_expr);
    // Re-combine additive/multiplicative terms after refinement, so e.g.
    // `Assuming[x > 0, Simplify[Sqrt[x^2] + Abs[x]]]` collapses the refined
    // `x + x` to `2 x` — matching the explicit-assumption path
    // `Simplify[Sqrt[x^2] + Abs[x], x > 0]`.
    normalize_refined_arith(&refine_expr(expr, &info, &assumption_expr))
  } else {
    expr.clone()
  }
}

/// Is there a power of a power in `e`, as in `(x^2)^a`?
fn holds_power_of_power(e: &Expr) -> bool {
  use crate::functions::integrate_kernels::as_power;
  as_power(e).is_some_and(|(base, _)| as_power(base).is_some())
    || crate::syntax::expr_children(e)
      .into_iter()
      .any(holds_power_of_power)
}

/// Is there a reciprocal root of a product in `e`, as in `(k^4 x)^(-1/4)`?
fn holds_root_of_product(e: &Expr) -> bool {
  let is_root = |f: &Expr| match f {
    Expr::FunctionCall { name, args } if name == "Sqrt" => {
      collect_multiplicative_factors(&args[0]).len() > 1
    }
    _ => crate::functions::integrate_kernels::as_power(f).is_some_and(
      |(base, k)| {
        rational_parts_of(&k).is_some()
          && collect_multiplicative_factors(base).len() > 1
      },
    ),
  };
  crate::functions::integrate_kernels::as_power(e).is_some_and(|(base, k)| {
    rational_parts_of(&k).is_some_and(|(p, _)| p < 0)
      && collect_multiplicative_factors(base).len() > 1
  }) || matches!(e, Expr::BinaryOp { op: BinaryOperator::Divide, right, .. }
    if collect_multiplicative_factors(right).iter().any(is_root))
    || crate::syntax::expr_children(e)
      .into_iter()
      .any(holds_root_of_product)
}

/// Apply Simplify or FullSimplify with an explicit assumption argument.
///
/// Accepts either the direct form `Simplify[expr, assum]` (where `assum` is a
/// predicate like `x > 0`) or the option form `Simplify[expr, Assumptions -> assum]`.
/// The assumption is combined with any existing `$Assumptions` (e.g. set by a
/// surrounding `Assuming[...]`) using `And`, so nested assumptions accumulate.
fn simplify_with_assumptions(expr: &Expr, opts: &Expr, full: bool) -> Expr {
  // Extract the assumption value and decide whether it should *replace*
  // or *combine* with `$Assumptions`. wolframscript treats the option
  // form `Simplify[expr, Assumptions -> asn]` as a per-call override
  // (asn replaces `$Assumptions`), while the plain 2-arg form
  // `Simplify[expr, asn]` is additive (asn AND `$Assumptions`).
  let (assumption_val, replace_global) = match opts {
    Expr::Rule {
      pattern,
      replacement,
    } if matches!(pattern.as_ref(), Expr::Identifier(n) if n == "Assumptions") => {
      (replacement.as_ref().clone(), true)
    }
    _ => (opts.clone(), false),
  };

  // Combine with any already-active $Assumptions (e.g. from an outer Assuming)
  // so `Assuming[x > 0, Simplify[expr, y > 0]]` uses both. The
  // `Assumptions -> …` option form skips this so it can override the
  // outer scope.
  let combined =
    if !replace_global && let Some(prev_assum) = current_assumptions() {
      call("And", vec![prev_assum, assumption_val.clone()])
    } else {
      assumption_val.clone()
    };

  // Save previous $Assumptions
  let prev = crate::ENV.with(|e| e.borrow().get("$Assumptions").cloned());

  // Set $Assumptions to the combined expression so any nested Simplify/Refine
  // calls inside the expression also see it. Storing as `ExprVal` (instead of
  // a `Raw` string) keeps the structural form available to downstream
  // contradiction checks like `simplify_conditional_expression`.
  crate::ENV.with(|e| {
    e.borrow_mut().insert(
      "$Assumptions".to_string(),
      crate::StoredValue::ExprVal(combined.clone()),
    )
  });

  let simplified = if full {
    full_simplify_expr_with_together(expr)
  } else {
    simplify_expr_with_together(expr)
  };

  // Apply refinement using the combined assumption.
  let info = extract_assumption_info(&combined);
  let mut result =
    normalize_refined_arith(&refine_expr(&simplified, &info, &combined));
  // A magnitude alone is as simple as a longer difference.
  if matches!(&simplified, Expr::FunctionCall { name, .. } if name == "Abs")
    && let Ok(evaluated) = crate::evaluator::evaluate_expr_to_expr(&result)
    && wl_simplify_count(&evaluated) > wl_simplify_count(&simplified)
  {
    result = simplified.clone();
  }

  // The refinement can expose new simplifications (`Conjugate[Cos[x]]` →
  // `Cos[x]` for real x leaves `Cos[x]^2 + Sin[x]^2`): simplify once more,
  // keeping that only when it is smaller.
  if expr_to_string(&result) != expr_to_string(&simplified)
    && let Ok(evaluated) = crate::evaluator::evaluate_expr_to_expr(&result)
  {
    let again = if full {
      full_simplify_expr_with_together(&evaluated)
    } else {
      simplify_expr_with_together(&evaluated)
    };
    if leaf_count(&again) < leaf_count(&result) {
      result = again;
    }
  }

  // (Powers of powers and logarithms of powers come apart for positive ones.)
  if let Ok(refined) =
    crate::quietly(|| refine_ast(&[result.clone(), combined.clone()]))
    && expr_to_string(&refined) != expr_to_string(&result)
    && (wl_simplify_count(&refined) < wl_simplify_count(&result)
      || wl_simplify_count(&refined) == wl_simplify_count(&result)
        && (crate::functions::dsolve_tools::mentions_head(&result, "Log")
          || holds_power_of_power(&result)
          || holds_root_of_product(&result)))
  {
    result = refined;
  }

  // Restore previous $Assumptions
  crate::ENV.with(|e| {
    let mut env = e.borrow_mut();
    if let Some(v) = prev {
      env.insert("$Assumptions".to_string(), v);
    } else {
      env.remove("$Assumptions");
    }
  });

  let result = finishing_passes(expr, evaluate_refined(result));
  merge_positive_logs(&result, &info).unwrap_or(result)
}

/// FullSimplify: more aggressive than Simplify.
/// Expands, applies trig identities, factors out common terms, and tries factoring.
/// Extract `(coeff, head, arg)` from `c * Head[arg]` for an inverse-trig head.
fn extract_coeff_inverse_trig(term: &Expr) -> Option<(Expr, String, Expr)> {
  let is_inv = |h: &str| {
    matches!(
      h,
      "ArcSin" | "ArcCos" | "ArcSec" | "ArcCsc" | "ArcTan" | "ArcCot"
    )
  };
  let inv_call = |e: &Expr| -> Option<(String, Expr)> {
    if let Expr::FunctionCall { name, args } = e
      && is_inv(name)
      && args.len() == 1
    {
      Some((name.clone(), args[0].clone()))
    } else {
      None
    }
  };
  if let Some((h, a)) = inv_call(term) {
    return Some((Expr::Integer(1), h, a));
  }
  let factors: Vec<&Expr> = match term {
    Expr::FunctionCall { name, args } if name == "Times" && args.len() == 2 => {
      vec![&args[0], &args[1]]
    }
    Expr::BinaryOp {
      op: BinaryOperator::Times,
      left,
      right,
    } => vec![left.as_ref(), right.as_ref()],
    _ => return None,
  };
  for (i, j) in [(0, 1), (1, 0)] {
    if let Some((h, a)) = inv_call(factors[i]) {
      return Some((factors[j].clone(), h, a));
    }
  }
  None
}

/// FullSimplify-only identity: `c ArcSin[u] + c ArcCos[u] -> c Pi/2`, likewise
/// `ArcSec[u] + ArcCsc[u]`. These pairs sum to Pi/2 for every argument (unlike
/// ArcTan + ArcCot, which is +-Pi/2 by sign, so it is excluded). Only a bare
/// two-term sum qualifies, matching wolframscript (which leaves
/// `ArcSin[x] + ArcCos[x] + z` untouched).
/// A product with the factors Abs[u] and Sign[u] (u == Abs[u] Sign[u] for
/// every complex u): the pair collapses to u.
fn try_abs_times_sign(expr: &Expr) -> Option<Expr> {
  let factors = collect_times_factors(expr);
  if factors.len() < 2 {
    return None;
  }
  let arg_of = |f: &Expr, head: &str| match f {
    Expr::FunctionCall { name, args } if name == head && args.len() == 1 => {
      Some(expr_to_string(&args[0]))
    }
    _ => None,
  };
  for (i, f) in factors.iter().enumerate() {
    let Some(u) = arg_of(f, "Abs") else {
      continue;
    };
    let Some(j) = factors
      .iter()
      .position(|g| arg_of(g, "Sign").as_deref() == Some(u.as_str()))
    else {
      continue;
    };
    let Expr::FunctionCall { args, .. } = f else {
      continue;
    };
    let mut rest: Vec<Expr> = factors
      .iter()
      .enumerate()
      .filter(|(k, _)| *k != i && *k != j)
      .map(|(_, g)| g.clone())
      .collect();
    rest.push(args[0].clone());
    return crate::evaluator::evaluate_expr_to_expr(&times(rest)).ok();
  }
  None
}

fn try_complementary_inverse_trig(expr: &Expr) -> Option<Expr> {
  let terms: Vec<&Expr> = match expr {
    Expr::FunctionCall { name, args } if name == "Plus" && args.len() == 2 => {
      vec![&args[0], &args[1]]
    }
    Expr::BinaryOp {
      op: BinaryOperator::Plus,
      left,
      right,
    } => vec![left.as_ref(), right.as_ref()],
    _ => return None,
  };
  let (c0, h0, a0) = extract_coeff_inverse_trig(terms[0])?;
  let (c1, h1, a1) = extract_coeff_inverse_trig(terms[1])?;
  if expr_to_string(&a0) != expr_to_string(&a1)
    || expr_to_string(&c0) != expr_to_string(&c1)
  {
    return None;
  }
  let mut heads = [h0.as_str(), h1.as_str()];
  heads.sort_unstable();
  if !matches!(
    (heads[0], heads[1]),
    ("ArcCos", "ArcSin") | ("ArcCsc", "ArcSec")
  ) {
    return None;
  }
  // c * Pi / 2
  let result = div2(times(vec![c0, const_expr("Pi")]), Expr::Integer(2));
  crate::evaluator::evaluate_expr_to_expr(&result).ok()
}

/// Integer square root of a non-negative `i128`, or None when `n` is not a
/// perfect square.
fn perfect_sqrt_i128(n: i128) -> Option<i128> {
  if n < 0 {
    return None;
  }
  let mut x = (n as f64).sqrt() as i128;
  while x > 0 && x * x > n {
    x -= 1;
  }
  while (x + 1) * (x + 1) <= n {
    x += 1;
  }
  if x * x == n { Some(x) } else { None }
}

/// If `e` is `Sqrt[radicand]` (i.e. `Power[radicand, 1/2]` in either spelling),
/// return the radicand.
fn as_sqrt(e: &Expr) -> Option<&Expr> {
  let is_half = |x: &Expr| {
    matches!(x, Expr::FunctionCall { name, args }
      if name == "Rational" && args.len() == 2
        && matches!(&args[0], Expr::Integer(1))
        && matches!(&args[1], Expr::Integer(2)))
  };
  match e {
    Expr::FunctionCall { name, args }
      if name == "Power" && args.len() == 2 && is_half(&args[1]) =>
    {
      Some(&args[0])
    }
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      left,
      right,
    } if is_half(right) => Some(left),
    _ => None,
  }
}

/// Classify a summand of the inner radicand as either an integer constant or
/// `b * Sqrt[c]` (integer `b`, `c`). Returns None for any other shape.
fn classify_radical_term(t: &Expr) -> Option<(i128, Option<i128>)> {
  // (a, None) = integer constant a; (b, Some(c)) = b * Sqrt[c].
  if let Expr::Integer(n) = t {
    return Some((*n, None));
  }
  if let Some(rad) = as_sqrt(t)
    && let Expr::Integer(c) = rad
  {
    return Some((1, Some(*c)));
  }
  if let Expr::UnaryOp {
    op: UnaryOperator::Minus,
    operand,
  } = t
  {
    let (v, c) = classify_radical_term(operand)?;
    return Some((-v, c));
  }
  // Times of an integer coefficient and a single Sqrt factor.
  let factors: Vec<&Expr> = match t {
    Expr::FunctionCall { name, args } if name == "Times" => {
      args.iter().collect()
    }
    Expr::BinaryOp {
      op: BinaryOperator::Times,
      left,
      right,
    } => vec![left.as_ref(), right.as_ref()],
    _ => return None,
  };
  let mut coeff: i128 = 1;
  let mut radicand: Option<i128> = None;
  for f in factors {
    if let Expr::Integer(n) = f {
      coeff *= n;
    } else if let Some(Expr::Integer(c)) = as_sqrt(f) {
      if radicand.is_some() {
        return None;
      }
      radicand = Some(*c);
    } else {
      return None;
    }
  }
  radicand.map(|c| (coeff, Some(c)))
}

/// Denest a single `Sqrt[a + b Sqrt[c]]` into `Sqrt[d] +/- Sqrt[e]` when the
/// discriminant `a^2 - b^2 c` is a perfect square and the radicands `d, e` are
/// non-negative integers. Returns None when `e` is not of this form.
pub(super) fn denest_one_sqrt(e: &Expr) -> Option<Expr> {
  let radicand = as_sqrt(e)?;
  let terms = collect_additive_terms(radicand);
  if terms.len() != 2 {
    return None;
  }
  let mut a: Option<i128> = None;
  let mut surd: Option<(i128, i128)> = None;
  for t in &terms {
    match classify_radical_term(t)? {
      (v, None) => {
        if a.is_some() {
          return None;
        }
        a = Some(v);
      }
      (b, Some(c)) => {
        if surd.is_some() {
          return None;
        }
        surd = Some((b, c));
      }
    }
  }
  let a = a?;
  let (b, c) = surd?;
  if a <= 0 {
    return None;
  }
  let disc = a * a - b * b * c;
  let s = perfect_sqrt_i128(disc)?;
  if (a + s) % 2 != 0 {
    return None;
  }
  let d = i128::midpoint(a, s);
  let e_val = (a - s) / 2;
  if e_val < 0 {
    return None;
  }
  let sqrt_of = |n: i128| {
    pow(
      Expr::Integer(n),
      call("Rational", vec![Expr::Integer(1), Expr::Integer(2)]),
    )
  };
  let sqrt_d = sqrt_of(d);
  let sqrt_e = sqrt_of(e_val);
  // b > 0: Sqrt[e] + Sqrt[d]; b < 0: Sqrt[d] - Sqrt[e].
  let neg_sqrt_e = neg(sqrt_e.clone());
  let sum = plus(if b >= 0 {
    vec![sqrt_e, sqrt_d]
  } else {
    vec![neg_sqrt_e, sqrt_d]
  });
  crate::evaluator::evaluate_expr_to_expr(&sum).ok()
}

/// Recursively denest every `Sqrt[a + b Sqrt[c]]` sub-expression.
fn denest_nested_radicals(expr: &Expr) -> Expr {
  let recursed = match expr {
    Expr::FunctionCall { name, args } => Expr::FunctionCall {
      name: name.clone(),
      args: args.iter().map(denest_nested_radicals).collect(),
    },
    Expr::BinaryOp { op, left, right } => binop(
      *op,
      denest_nested_radicals(left),
      denest_nested_radicals(right),
    ),
    Expr::UnaryOp { op, operand } => Expr::UnaryOp {
      op: *op,
      operand: Box::new(denest_nested_radicals(operand)),
    },
    Expr::List(items) => {
      Expr::List(items.iter().map(denest_nested_radicals).collect())
    }
    other => other.clone(),
  };
  denest_one_sqrt(&recursed).unwrap_or(recursed)
}

fn full_simplify_expr(expr: &Expr) -> Expr {
  // Thread over Lists
  if let Expr::List(items) = expr {
    let results: Vec<Expr> = items.iter().map(full_simplify_expr).collect();
    return Expr::List(results.into());
  }

  // Denest nested radicals (Sqrt[a + b Sqrt[c]] -> Sqrt[d] +/- Sqrt[e]) up
  // front; if anything changed, continue simplifying the denested form so that
  // e.g. Sqrt[5+2Sqrt[6]] + Sqrt[5-2Sqrt[6]] combines to 2 Sqrt[3].
  let denested = denest_nested_radicals(expr);
  if expr_to_string(&denested) != expr_to_string(expr) {
    return full_simplify_expr(&denested);
  }
  let expr = &denested;

  // ArcSin[u] + ArcCos[u] -> Pi/2 (and the ArcSec/ArcCsc pair).
  if let Some(result) = try_complementary_inverse_trig(expr) {
    return result;
  }

  // Abs[u] Sign[u] -> u.
  if let Some(result) = try_abs_times_sign(expr) {
    return full_simplify_expr(&result);
  }

  // Combine Abs quotients/products before other simplification
  let abs_combined = simplify_abs_products(expr);

  // First apply regular simplification
  let simplified = simplify_expr_with_together(&abs_combined);

  // Then expand fully and combine
  let expanded = expand_and_combine(&simplified);

  // Apply trig identities
  let trig_simplified = apply_trig_identities(&expanded);

  if let Some(poly) = full_simplify_univariate_polynomial(&trig_simplified) {
    return poly;
  }

  // Keep track of the best (simplest) form using leaf count as complexity.
  // Include the pre-expansion simplified form as a candidate — expand_and_combine
  // can undo fraction-combining done by Simplify.
  let mut best = trig_simplified.clone();
  let mut best_complexity = leaf_count(&best);
  {
    let c = leaf_count(&simplified);
    if c <= best_complexity {
      best = simplified.clone();
      best_complexity = c;
    }
  }

  // Try factoring. Unlike Simplify (FactorSquareFree on polynomial sums),
  // FullSimplify uses the full Factor: `x^2 - y^2` -> `(x - y)*(x + y)`,
  // `x^2*y - y^3` -> `(x - y)*y*(x + y)`. Ties on the digit-weighted
  // complexity prefer the factored form (2x + 2 -> 2(1 + x)) UNLESS
  // factoring introduces more negative integers — wolframscript keeps
  // `3 - 3x` rather than `-3(-1 + x)`, but factors `-2x - 2` to `-2(1 + x)`
  // (one negative instead of two).
  let factored_candidate = crate::functions::polynomial_ast::factor_ast(
    std::slice::from_ref(&trig_simplified),
  );
  if let Ok(factored) = factored_candidate
    && simplify_cost_key(&factored) <= simplify_cost_key(&best)
  {
    let c = leaf_count(&factored);
    best = factored;
    best_complexity = c;
  }

  // Try FactorTerms to factor out common numeric/symbolic terms.
  // wolframscript accepts the factored form only when it is STRICTLY
  // cheaper by the digit-weighted complexity (integers count by decimal
  // digit count): `100 - 100x` -> `-100(-1 + x)` (3+3 digits beat 3+1)
  // but `3 - 3x` and `9 - 9x` stay unfactored (ties keep the original).
  let terms = collect_additive_terms(&trig_simplified);
  if terms.len() >= 2 {
    if let Ok(factored) = crate::functions::polynomial_ast::factor_terms_ast(
      std::slice::from_ref(&trig_simplified),
    ) && simplify_cost_key(&factored) < simplify_cost_key(&best)
    {
      let c = leaf_count(&factored);
      best = factored;
      best_complexity = c;
    }

    // Try extracting common symbolic factors from all terms
    if let Some(factored) = factor_common_symbolic(&trig_simplified, &terms) {
      let c = leaf_count(&factored);
      if c <= best_complexity {
        best = factored;
        best_complexity = c;
      }
    }

    // Try factoring out minimum power of common base
    if let Some(factored) = factor_common_power_base(&terms) {
      let c = leaf_count(&factored);
      if c <= best_complexity {
        best = factored;
        best_complexity = c;
      }
    }
  }

  // Try combining like-denominator terms
  let with_fracs = combine_like_denominator_terms(&best);
  {
    let c = leaf_count(&with_fracs);
    if c < best_complexity {
      best = with_fracs;
      best_complexity = c;
    }
  }

  // Try Together + factor + cancel
  let together = try_together_simplify(&best);
  {
    let c = leaf_count(&together);
    if c < best_complexity {
      best = together;
      best_complexity = c;
    }
  }

  // Try partial factoring by variable connectivity. Splits a sum into
  // variable-disjoint groups and factors each group separately. This is what
  // turns `1 + c^2 + 2*c*d + d^2` into `1 + (c + d)^2`.
  if let Some(pf) = try_partial_factor_components(&trig_simplified) {
    let c = leaf_count(&pf);
    if c < best_complexity {
      best = pf;
      best_complexity = c;
    }
  }

  // Try Collect[expr, v] for each free variable, recursively full-simplifying
  // each collected coefficient. This produces compact nested forms like
  // `(a + b)^2 + 2*(a + b)*x + (1 + (c + d)^2)*x^2` for polynomials in x.
  // Skipped at greater depth to keep the combinatorial blow-up bounded — each
  // level multiplies work by the number of free variables.
  let cur_depth = FULL_SIMPLIFY_DEPTH.with(std::cell::Cell::get);
  if cur_depth < MAX_COLLECT_SIMPLIFY_DEPTH
    && let Some(cs) = try_collect_recursive_simplify(&trig_simplified)
  {
    let c = leaf_count(&cs);
    if c < best_complexity {
      best = cs;
      best_complexity = c;
    }
  }

  // If `best` is a Times that contains a Plus factor (e.g. `y * big_sum`),
  // recursively full-simplify the inner sum so that nested factoring kicks in.
  // This is cheap (at most one recursive call per factor) so we always run it,
  // bounded by the overall `MAX_FULL_SIMPLIFY_DEPTH` guard.
  let inner_simplified = simplify_inside_times(&best);
  {
    let c = leaf_count(&inner_simplified);
    if c < best_complexity {
      best = inner_simplified;
      best_complexity = c;
    }
  }

  // Gamma[a]/Gamma[b] with a - b = k (positive integer): the rising-factorial
  // product b (b+1) … (b+k-1). Offered as a candidate so the leaf-count
  // comparison keeps it only when it is no longer than the Gamma ratio —
  // matching wolframscript, which reduces k ≤ 3 but leaves Gamma[n+4]/Gamma[n].
  // wolframscript always reduces a k <= 3 Gamma / factorial ratio to its
  // rising-factorial product, even when that product has a larger LeafCount
  // (e.g. (n+3)!/n! -> (1+n)(2+n)(3+n)). Since `gamma_ratio_product` only fires
  // for k <= 3 ratios, commit it unconditionally rather than gating on length.
  if let Some(prod) = gamma_ratio_product(expr) {
    best_complexity = leaf_count(&prod);
    best = prod;
  }

  // z * Gamma[z] -> Gamma[z+1] (e.g. FullSimplify[x Gamma[x]] -> Gamma[1+x]).
  if let Some(absorbed) = gamma_factor_absorb(expr) {
    let c = leaf_count(&absorbed);
    if c <= best_complexity {
      best = absorbed;
      best_complexity = c;
    }
  }

  // A constant numerator also needs both sign orientations considered.
  // In particular -1/(x-c) is cheaper as 1/(c-x), whereas extracting
  // a negative factor from a positive reciprocal can increase its cost.
  let (input_num, input_den) = super::together::extract_num_den(expr);
  if matches!(input_num, Expr::Integer(_))
    && !matches!(input_den, Expr::Integer(1))
  {
    let den = expand_and_combine(&input_den);
    if polynomial_like(&den) {
      // Search from the expanded quotient, rather than a partial
      // denominator factorization inherited from Simplify.
      best = crate::evaluator::evaluate_expr_to_expr(
        &crate::functions::math_ast::make_divide(
          input_num.clone(),
          den.clone(),
        ),
      )
      .unwrap_or_else(|_| expr.clone());
      for sign in [1, -1] {
        let n =
          expand_and_combine(&times2(Expr::Integer(sign), input_num.clone()));
        let d = expand_and_combine(&times2(Expr::Integer(sign), den.clone()));
        // A denominator with a monomial factor keeps positive leading
        // content after that factor is extracted. Do not hide an outer
        // quotient sign inside its nested polynomial remainder.
        if let Some(var) = find_single_variable(&d)
          && let Some(coeffs) = extract_poly_coeffs(&d, &var)
          && coeffs.first() == Some(&0)
          && coeffs.last().is_some_and(|coefficient| *coefficient < 0)
        {
          continue;
        }
        let ds = full_simplify_univariate_polynomial(&d)
          .or_else(|| full_simplify_recursive(&d))
          .unwrap_or(d.clone());
        for d in [d, ds] {
          if let Ok(candidate) = crate::evaluator::evaluate_expr_to_expr(
            &crate::functions::math_ast::make_divide(n.clone(), d),
          ) && wl_simplify_count(&candidate) <= wl_simplify_count(&best)
          {
            best = candidate;
          }
        }
      }
    }
  }

  // Optimize either side independently as well as together: a numerator
  // rewrite can lose its compact outer sign while the denominator improves.
  let (num, den) = super::together::extract_num_den(&best);
  if !matches!(den, Expr::Integer(1)) {
    let num = expand_and_combine(&num);
    let den = expand_and_combine(&den);
    if polynomial_like(&num) && polynomial_like(&den) {
      let n = full_simplify_univariate_polynomial(&num)
        .unwrap_or_else(|| num.clone());
      let d = full_simplify_univariate_polynomial(&den)
        .unwrap_or_else(|| den.clone());
      let mut candidates = Vec::new();
      if find_single_variable(&num)
        .and_then(|var| extract_poly_coeffs(&num, &var))
        .is_some_and(|coeffs| {
          coeffs.last().is_some_and(|coefficient| *coefficient < 0)
        })
      {
        let negated_num = expand_and_combine(&neg1(num.clone()));
        let optimized = full_simplify_univariate_polynomial(&negated_num)
          .unwrap_or_else(|| negated_num.clone());
        // Prefer an outer sign only when it enables a shorter numerator.
        // A simple sum keeps its negative coefficients inside the quotient.
        if wl_simplify_count(&optimized) < wl_simplify_count(&negated_num) {
          let negated_num = optimized;
          candidates.extend([
            neg1(crate::functions::math_ast::make_divide(
              negated_num.clone(),
              d.clone(),
            )),
            neg1(crate::functions::math_ast::make_divide(
              negated_num,
              den.clone(),
            )),
          ]);
        }
      }
      for (numerator, denominator) in
        [(n.clone(), d.clone()), (n, den), (num, d)]
      {
        let original =
          crate::functions::math_ast::make_divide(numerator, denominator);
        let normalized = finish_quotient_sign(original.clone(), true);
        candidates.extend([original, normalized]);
      }
      for candidate in candidates {
        let candidate = crate::evaluator::evaluate_expr_to_expr(&candidate)
          .unwrap_or(candidate);
        if wl_simplify_count(&candidate)
          < wl_simplify_count(
            &crate::evaluator::evaluate_expr_to_expr(&best)
              .unwrap_or_else(|_| best.clone()),
          )
        {
          best = candidate;
        }
      }
    }
  }

  // Polynomial division can shorten an improper rational function without
  // factoring its denominator. Compare the canonical quotient plus proper
  // remainder with the other candidates using the same expression cost.
  let (mut num, mut den) = super::together::extract_num_den(expr);
  if !matches!(den, Expr::Integer(1)) {
    let mut vars = std::collections::BTreeSet::new();
    collect_free_vars_simple(&num, &mut vars);
    collect_free_vars_simple(&den, &mut vars);
    if vars.len() == 1 {
      let var = vars.into_iter().next().unwrap();
      if extract_poly_coeffs(&expand_and_combine(&den), &var)
        .is_some_and(|c| c.last().is_some_and(|n| *n < 0))
      {
        num = expand_and_combine(&times2(Expr::Integer(-1), num));
        den = expand_and_combine(&times2(Expr::Integer(-1), den));
      }
      if extract_poly_coeffs(&expand_and_combine(&num), &var).is_some()
        && extract_poly_coeffs(&expand_and_combine(&den), &var).is_some()
        && let Ok(Expr::List(ref parts)) =
          super::polynomial_quotient_remainder_ast(&[
            num,
            den.clone(),
            Expr::Identifier(var.clone()),
          ])
        && !matches!(parts[0], Expr::Integer(0))
      {
        let negative =
          extract_poly_coeffs(&expand_and_combine(&parts[1]), &var)
            .is_some_and(|c| c.last().is_some_and(|n| *n < 0));
        let remainder = if negative {
          expand_and_combine(&times2(Expr::Integer(-1), parts[1].clone()))
        } else {
          parts[1].clone()
        };
        let remainder =
          super::factor_terms_ast(std::slice::from_ref(&remainder))
            .unwrap_or(remainder);
        let den =
          full_simplify_univariate_polynomial(&expand_and_combine(&den))
            .unwrap_or(den);
        let proper = crate::functions::math_ast::make_divide(remainder, den);
        let proper = if negative { neg(proper) } else { proper };
        let (proper_num, _) = super::together::extract_num_den(&proper);
        let proper = if matches!(proper_num, Expr::Integer(_)) {
          full_simplify_expr(&proper)
        } else {
          proper
        };
        let candidate = plus2(parts[0].clone(), proper);
        if let Ok(candidate) =
          crate::evaluator::evaluate_expr_to_expr(&candidate)
          && wl_simplify_count(&candidate)
            < wl_simplify_count(
              &crate::evaluator::evaluate_expr_to_expr(&best)
                .unwrap_or_else(|_| best.clone()),
            )
        {
          best = candidate;
        }
      }
    }
  }

  // A common radical scale can simplify both sides of a quotient even
  // when extracting it from either sum alone would not reduce its cost.
  let (num, den) = super::together::extract_num_den(&best);
  // Earlier candidates can already have extracted a radical from a sum.
  // Expand and normalize both sides so the shared scale remains visible.
  let normalize_sum = |value: &Expr| {
    let expanded = expand_and_combine(value);
    crate::evaluator::evaluate_expr_to_expr(&expanded).unwrap_or(expanded)
  };
  let numerator_terms = collect_additive_terms(&normalize_sum(&num));
  let denominator_terms = collect_additive_terms(&normalize_sum(&den));
  if !matches!(den, Expr::Integer(1))
    && numerator_terms
      .iter()
      .all(|t| classify_radical_term(t).is_some())
    && denominator_terms
      .iter()
      .all(|t| classify_radical_term(t).is_some())
  {
    if denominator_terms.len() > 1
      && denominator_terms
        .iter()
        .all(|t| term_sqrt_radicand(t).is_some())
    {
      for term in &denominator_terms {
        let Some(radicand) = term_sqrt_radicand(term).filter(|n| *n > 0) else {
          continue;
        };
        let scale = call1("Sqrt", Expr::Integer(radicand));
        let divide_sum = |terms: &[Expr]| -> Result<Expr, InterpreterError> {
          let divided = terms
            .iter()
            .map(|t| {
              crate::evaluator::evaluate_expr_to_expr(&div2(
                t.clone(),
                scale.clone(),
              ))
            })
            .collect::<Result<Vec<_>, _>>()?;
          crate::evaluator::evaluate_expr_to_expr(&plus(divided))
        };
        if let (Ok(n), Ok(d)) =
          (divide_sum(&numerator_terms), divide_sum(&denominator_terms))
          && let Ok(candidate) =
            crate::evaluator::evaluate_expr_to_expr(&div2(n, d))
          && wl_simplify_count(&candidate) < wl_simplify_count(&best)
        {
          best = candidate;
        }
      }
    }
    // A constant over a quadratic radical is already handled by the
    // canonical algebraic-number reduction. Offer that result here.
    if matches!(num, Expr::Integer(_))
      && denominator_terms.len() == 2
      && denominator_terms
        .iter()
        .filter(|t| term_sqrt_radicand(t).is_some())
        .count()
        == 1
      && let Ok(reduced) = super::root_reduce_ast(std::slice::from_ref(&best))
      && let Ok(candidate) = crate::functions::polynomial_ast::factor_terms_ast(
        std::slice::from_ref(&reduced),
      )
      && wl_simplify_count(&candidate) <= wl_simplify_count(&best)
    {
      best = candidate;
    }
  }

  // Numeric radical sums also admit a nested-square-root candidate.
  // Determine the sign exactly, including opposite-sign real summands.
  let expanded = expand_and_combine(&best);
  // Canonicalize products such as Sqrt[2]*Sqrt[5] before classifying
  // summands; factoring an earlier candidate must not hide a radical pair.
  let expanded =
    crate::evaluator::evaluate_expr_to_expr(&expanded).unwrap_or(expanded);
  let terms = collect_additive_terms(&expanded);
  let mut preferred_nested_square = None;
  if terms.len() > 1 && terms.iter().all(|t| classify_radical_term(t).is_some())
  {
    if let Ok(mut candidate) =
      super::factor_terms_ast(std::slice::from_ref(&best))
    {
      let factors = collect_times_factors(&candidate);
      if factors.len() == 2
        && let Expr::Integer(c) = &factors[0]
        && *c < 0
        && let Some(positive) = c.checked_neg()
        && collect_additive_terms(&factors[1]).len() > 1
      {
        candidate = times2(
          Expr::Integer(positive),
          expand_and_combine(&neg(factors[1].clone())),
        );
      }
      if wl_simplify_count(&candidate) <= wl_simplify_count(&best) {
        best = candidate;
      }
    }
    for i in 0..terms.len() {
      for j in i + 1..terms.len() {
        let Some((a, Some(m))) = classify_radical_term(&terms[i]) else {
          continue;
        };
        let Some((b, Some(n))) = classify_radical_term(&terms[j]) else {
          continue;
        };
        if m <= 0 || n <= 0 {
          continue;
        }
        let negative = if a.signum() == b.signum() {
          a < 0
        } else {
          let a_squared = num_bigint::BigInt::from(a).pow(2) * m;
          let b_squared = num_bigint::BigInt::from(b).pow(2) * n;
          if a < 0 {
            a_squared > b_squared
          } else {
            b_squared > a_squared
          }
        };
        let pair = plus2(terms[i].clone(), terms[j].clone());
        let square = expand_and_combine(&pow(pair, Expr::Integer(2)));
        let square =
          crate::evaluator::evaluate_expr_to_expr(&square).unwrap_or(square);
        let mut root = call("Sqrt", vec![square.clone()]);
        let mut extracted_square = false;
        // Extract perfect-square content without splitting a nonsquare
        // factor into a second radical. Keep the original root candidate.
        if let Ok(factored) =
          super::factor_terms_ast(std::slice::from_ref(&square))
        {
          let factors = collect_times_factors(&factored);
          // The content takes the sign of the leading term, which for
          // `28 - 12 Sqrt[5]` is negative: -4*(-7 + 3*Sqrt[5]). The square
          // is positive, so flip the sign into the primitive part.
          if let Some(Expr::Integer(content)) = factors.first()
            && let Some(magnitude) = content.checked_abs()
            && magnitude > 1
            && magnitude.isqrt().checked_mul(magnitude.isqrt())
              == Some(magnitude)
            && let primitive = times(factors[1..].to_vec())
            && let primitive = if *content < 0 {
              expand_and_combine(&neg(primitive))
            } else {
              primitive
            }
            && let Ok(candidate) = crate::evaluator::evaluate_expr_to_expr(
              &call1("Sqrt", times2(Expr::Integer(magnitude), primitive)),
            )
            && wl_simplify_count(&candidate) <= wl_simplify_count(&root)
          {
            root = candidate;
            extracted_square = true;
          }
        }
        let root = if negative {
          times2(Expr::Integer(-1), root)
        } else {
          root
        };
        let mut remaining: Vec<Expr> = terms
          .iter()
          .enumerate()
          .filter(|(k, _)| *k != i && *k != j)
          .map(|(_, t)| t.clone())
          .collect();
        remaining.push(root);
        if let Ok(candidate) =
          crate::evaluator::evaluate_expr_to_expr(&plus(remaining))
          && (wl_simplify_count(&candidate) < wl_simplify_count(&best)
            || ((a.signum() == b.signum() || (extracted_square && !negative))
              && wl_simplify_count(&candidate) == wl_simplify_count(&best)))
        {
          preferred_nested_square =
            (extracted_square && !negative).then(|| candidate.clone());
          best = candidate;
        }
      }
    }
  }

  let _ = best_complexity; // suppress unused warning
  let best = prefer_combined_quotient(expr, best);
  let best = prefer_rationalized_radical_quotient(prefer_radical_denominator(
    prefer_expanded_radical_sum(best),
  ));
  let best = prefer_unexpanded_numeric_radical_product(&simplified, best);
  let best = prefer_factored_numeric_radical_sum(
    prefer_unexpanded_numeric_radical_product(expr, best),
  );
  // A normalized product may tie the chosen nested root; retain the root
  // preference instead of undoing it during the final sign selection.
  if let Some(nested) = preferred_nested_square
    && wl_simplify_count(&nested) <= wl_simplify_count(&best)
  {
    nested
  } else {
    best
  }
}

/// FullSimplify of an expanded univariate polynomial with integer
/// coefficients, decoded from wolframscript probes (see
/// [`fs_univariate`] for the search).
fn full_simplify_univariate_polynomial(expanded: &Expr) -> Option<Expr> {
  if !polynomial_like(expanded) {
    return None;
  }
  let mut vars = std::collections::BTreeSet::new();
  collect_free_vars_simple(expanded, &mut vars);
  if vars.len() != 1 {
    return None;
  }
  let var = vars.into_iter().next()?;
  let coeffs = extract_poly_coeffs(expanded, &var)?;
  // The search is quadratic in the degree with a Factor call per state.
  if coeffs.iter().filter(|c| **c != 0).count() < 2 || coeffs.len() > 25 {
    return None;
  }
  fs_univariate(&coeffs, &var, &mut std::collections::HashMap::new())
}

/// The FullSimplify form of the polynomial `sum coeffs[i] var^i`. The
/// candidates, cheapest by SimplifyCount, with ties going to the earlier:
/// 1. the expanded form;
/// 2. a genuine factorization (two or more non-constant factors, or a
///    power) — taken greedily as soon as it is no more expensive than the
///    expanded form, with each polynomial factor simplified in turn:
///    `6 - 5x + x^2` -> `(-3 + x)*(-2 + x)` even though `6 + x*(-5 + x)`
///    is cheaper;
/// 3. the content times the simplified primitive part, for |content| > 1:
///    `100 + 200x + 300x^2` -> `100*(1 + x*(2 + 3*x))`;
/// 4. the low-order terms below some power plus the simplified remainder,
///    with the remainder's content, sign and power of `var` pulled out:
///    `1 + 2x - 3x^2` -> `1 + (2 - 3*x)*x`, `4 + x - 6x^2 + 3x^3` ->
///    `4 + x + 3*(-2 + x)*x^2`, `1 - 5x - 4x^2 + x^3` ->
///    `1 + (-5 + x)*x*(1 + x)`. Past the constant term a split needs a
///    common content in the remainder; without a constant term the split
///    pulls out the lowest power (`7x^2 + x^3 - 3x^4` ->
///    `x^2*(7 + x - 3*x^2)`).
///
/// Candidates 3 and 4 must beat the best so far strictly — so
/// `2 + 4x + 6x^2` stays expanded — except that the content and the power
/// of `var` win a tie with the expanded form (`2 + 2x` -> `2*(1 + x)`,
/// `x + x^2` -> `x*(1 + x)`).
fn fs_univariate(
  coeffs: &[i128],
  var: &str,
  memo: &mut std::collections::HashMap<Vec<i128>, Expr>,
) -> Option<Expr> {
  let mut coeffs = coeffs.to_vec();
  while coeffs.len() > 1 && coeffs.last() == Some(&0) {
    coeffs.pop();
  }
  if let Some(e) = memo.get(&coeffs) {
    return Some(e.clone());
  }
  let eval = |e: Expr| crate::evaluator::evaluate_expr_to_expr(&e).ok();
  let plain = eval(coeffs_to_expr(&coeffs, var))?;
  let nonzero: Vec<usize> =
    (0..coeffs.len()).filter(|&i| coeffs[i] != 0).collect();
  if nonzero.len() < 2 {
    memo.insert(coeffs, plain.clone());
    return Some(plain);
  }
  let x = id_expr(var);
  let x_pow = |m: usize| {
    if m == 1 {
      x.clone()
    } else {
      call("Power", vec![x.clone(), Expr::Integer(m as i128)])
    }
  };
  let mut best = plain.clone();
  let mut best_cost = wl_simplify_count(&best);

  // 2. A genuine factorization, simplified factor by factor.
  if let Ok(factored) =
    crate::functions::polynomial_ast::factor_ast(std::slice::from_ref(&plain))
    && is_genuine_factorization(&factored)
    && wl_simplify_count(&factored) <= best_cost
  {
    let result = simplify_polynomial_factors(&factored, var, memo)?;
    memo.insert(coeffs, result.clone());
    return Some(result);
  }

  let content = coeffs.iter().fold(0i128, |g, &c| {
    crate::functions::math_ast::gcd_i128(g, c.abs())
  });

  // 3. Content times the simplified primitive part.
  if content > 1 {
    for d in [content, -content] {
      let primitive: Vec<i128> = coeffs.iter().map(|c| c / d).collect();
      let inner = fs_univariate(&primitive, var, memo)?;
      let candidate = eval(times(vec![Expr::Integer(d), inner]))?;
      let cost = wl_simplify_count(&candidate);
      // A tie with the expanded form goes to the content: `2 + 2x` ->
      // `2*(1 + x)`.
      if cost < best_cost || (cost == best_cost && exprs_equal(&best, &plain)) {
        best = candidate;
        best_cost = cost;
      }
    }
  }

  // 4. Low-order terms plus the simplified remainder.
  for k in 1..coeffs.len() {
    // Without a constant term the only split is at the lowest power, which
    // pulls that power of `var` out of everything: `7x^2 + x^3 - 3x^4` ->
    // `x^2*(7 + x - 3*x^2)`.
    let low_is_zero = coeffs[..k].iter().all(|c| *c == 0);
    if low_is_zero && k != nonzero[0] {
      continue;
    }
    let upper: Vec<usize> =
      (k..coeffs.len()).filter(|&i| coeffs[i] != 0).collect();
    if upper.len() < 2 && !low_is_zero {
      continue;
    }
    let m = upper[0];
    let g = upper.iter().fold(0i128, |g, &i| {
      crate::functions::math_ast::gcd_i128(g, coeffs[i].abs())
    });
    // Past the constant term, a split needs a common content to pull out:
    // `4 + x - 6x^2 + 3x^3` -> `4 + x + 3*(-2 + x)*x^2`, but
    // `-1 + x - x^2 + 2x^3` stays although `-1 + x + x^2*(-1 + 2*x)` is
    // cheaper.
    if k >= 2 && g == 1 && !low_is_zero {
      continue;
    }
    let mut low = coeffs[..k].to_vec();
    low.resize(k, 0);
    let low_expr = coeffs_to_expr(&low, var);
    // On a cost tie the minus is pulled only out of a remainder with a
    // negative leading coefficient: `-1 - x*(2 + 3*x)` and
    // `-3 - (-2 + x)*x`, but `1 + x*(-2 + x + x^2)` rather than
    // `1 + (-1 + x)*x*(2 + x)` (wolframscript-verified).
    let signs = if upper.last().is_some_and(|&i| coeffs[i] < 0) {
      [-1i128, 1]
    } else {
      [1, -1]
    };
    for s in signs {
      let d = s * g;
      let q: Vec<i128> = coeffs[m..].iter().map(|c| c / d).collect();
      let inner = fs_univariate(&q, var, memo)?;
      let mut factors = Vec::new();
      if d != 1 {
        factors.push(Expr::Integer(d));
      }
      factors.push(x_pow(m));
      factors.push(inner);
      let candidate = if low_is_zero {
        eval(times(factors))?
      } else {
        eval(plus(vec![low_expr.clone(), times(factors)]))?
      };
      let cost = wl_simplify_count(&candidate);
      // Pulling out the power of `var` wins a tie with the expanded form:
      // `x + x^2` -> `x*(1 + x)`.
      if cost < best_cost
        || (low_is_zero && cost == best_cost && exprs_equal(&best, &plain))
      {
        best = candidate;
        best_cost = cost;
      }
    }
  }
  memo.insert(coeffs, best.clone());
  Some(best)
}

/// Whether Factor split the polynomial into two or more non-constant factors
/// or a power of one — not merely a numeric content.
fn is_genuine_factorization(e: &Expr) -> bool {
  let is_const = |f: &Expr| {
    matches!(f, Expr::Integer(_) | Expr::BigInteger(_))
      || matches!(f, Expr::FunctionCall { name, .. } if name == "Rational")
  };
  let factors: Vec<Expr> = match e {
    Expr::UnaryOp {
      op: UnaryOperator::Minus,
      operand,
    } => return is_genuine_factorization(operand),
    Expr::FunctionCall { name, args } if name == "Times" => args.to_vec(),
    Expr::BinaryOp {
      op: BinaryOperator::Times,
      ..
    } => collect_multiplicative_factors(e),
    _ => vec![e.clone()],
  };
  // A power of the variable is a monomial, pulled out by the split search
  // instead: `-x*(-7 + …)` is not a factorization of `7x - 5x^2 - …`.
  let is_sum = |f: &Expr| collect_additive_terms(f).len() >= 2;
  let power_base = |f: &Expr| match f {
    Expr::FunctionCall { name, args } if name == "Power" && args.len() == 2 => {
      Some(args[0].clone())
    }
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      left,
      ..
    } => Some((**left).clone()),
    _ => None,
  };
  let sums: Vec<&Expr> = factors
    .iter()
    .filter(|f| {
      !is_const(f) && power_base(f).as_ref().map_or(is_sum(f), is_sum)
    })
    .collect();
  sums.len() >= 2 || sums.iter().any(|f| power_base(f).is_some())
}

/// Simplify every polynomial factor (and power base) of a Factor result
/// with [`fs_univariate`], keeping the product's shape.
fn simplify_polynomial_factors(
  e: &Expr,
  var: &str,
  memo: &mut std::collections::HashMap<Vec<i128>, Expr>,
) -> Option<Expr> {
  let mut recurse = |f: &Expr| simplify_polynomial_factors(f, var, memo);
  let rebuilt = match e {
    Expr::FunctionCall { name, args } if name == "Times" => {
      let mut new_args = Vec::with_capacity(args.len());
      for a in args {
        new_args.push(recurse(a)?);
      }
      times(new_args)
    }
    Expr::BinaryOp {
      op: BinaryOperator::Times,
      left,
      right,
    } => times(vec![recurse(left)?, recurse(right)?]),
    Expr::FunctionCall { name, args } if name == "Power" && args.len() == 2 => {
      pow(recurse(&args[0])?, args[1].clone())
    }
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      left,
      right,
    } => pow(recurse(left)?, (**right).clone()),
    Expr::UnaryOp {
      op: UnaryOperator::Minus,
      operand,
    } => neg(recurse(operand)?),
    _ => {
      if collect_additive_terms(e).len() < 2 {
        return Some(e.clone());
      }
      return match extract_poly_coeffs(e, var) {
        Some(coeffs) => fs_univariate(&coeffs, var, memo),
        None => Some(e.clone()),
      };
    }
  };
  // Leave an unchanged product exactly as Factor ordered it.
  if exprs_equal(&rebuilt, e) {
    return Some(e.clone());
  }
  crate::evaluator::evaluate_expr_to_expr(&rebuilt).ok()
}

/// A product containing both a factor `z` and `Gamma[z]` collapses via the
/// identity `z Gamma[z] = Gamma[z+1]`; other factors are preserved (so
/// `2 x Gamma[x]` → `2 Gamma[x+1]`).
fn gamma_factor_absorb(expr: &Expr) -> Option<Expr> {
  let factors = collect_times_factors(expr);
  if factors.len() < 2 {
    return None;
  }
  let gamma_arg = |e: &Expr| -> Option<Expr> {
    if let Expr::FunctionCall { name, args } = e
      && name == "Gamma"
      && args.len() == 1
    {
      Some(args[0].clone())
    } else {
      None
    }
  };
  for gi in 0..factors.len() {
    let Some(arg) = gamma_arg(&factors[gi]) else {
      continue;
    };
    let arg_key = expr_to_string(&arg);
    let Some(fi) = (0..factors.len())
      .find(|&fi| fi != gi && expr_to_string(&factors[fi]) == arg_key)
    else {
      continue;
    };
    // Gamma[arg + 1].
    let arg_plus = crate::evaluator::evaluate_expr_to_expr(&plus(vec![
      arg.clone(),
      Expr::Integer(1),
    ]))
    .ok()?;
    let new_gamma = call1("Gamma", arg_plus);
    let mut rest: Vec<Expr> = factors
      .iter()
      .enumerate()
      .filter(|(k, _)| *k != gi && *k != fi)
      .map(|(_, f)| f.clone())
      .collect();
    rest.push(new_gamma);
    let product = if rest.len() == 1 {
      rest.into_iter().next().unwrap()
    } else {
      times(rest)
    };
    return crate::evaluator::evaluate_expr_to_expr(&product).ok();
  }
  None
}

/// Extract `(a, b)` from `Gamma[a] / Gamma[b]` in either the BinaryOp::Divide
/// or the canonical `Times[Gamma[a], Power[Gamma[b], -1]]` form.
fn extract_gamma_ratio(expr: &Expr) -> Option<(Expr, Expr)> {
  // The "Gamma argument" of `Gamma[a]` is `a`; a factorial `m!` is `Gamma[m+1]`
  // so its effective Gamma argument is `m+1`. This lets the rising-factorial
  // reduction handle factorial ratios too (n!/(n-1)! -> n).
  let gamma_arg = |e: &Expr| -> Option<Expr> {
    if let Expr::FunctionCall { name, args } = e
      && args.len() == 1
    {
      if name == "Gamma" {
        return Some(args[0].clone());
      }
      if name == "Factorial" {
        return crate::evaluator::evaluate_expr_to_expr(&plus(vec![
          args[0].clone(),
          Expr::Integer(1),
        ]))
        .ok();
      }
    }
    None
  };
  let recip_gamma_arg = |e: &Expr| -> Option<Expr> {
    let (base, exp) = match e {
      Expr::FunctionCall { name, args }
        if name == "Power" && args.len() == 2 =>
      {
        (&args[0], &args[1])
      }
      Expr::BinaryOp {
        op: BinaryOperator::Power,
        left,
        right,
      } => (left.as_ref(), right.as_ref()),
      _ => return None,
    };
    if matches!(exp, Expr::Integer(-1)) {
      gamma_arg(base)
    } else {
      None
    }
  };
  match expr {
    Expr::BinaryOp {
      op: BinaryOperator::Divide,
      left,
      right,
    } => Some((gamma_arg(left)?, gamma_arg(right)?)),
    Expr::FunctionCall { name, args } if name == "Times" && args.len() == 2 => {
      for (i, j) in [(0, 1), (1, 0)] {
        if let Some(a) = gamma_arg(&args[i])
          && let Some(b) = recip_gamma_arg(&args[j])
        {
          return Some((a, b));
        }
      }
      None
    }
    _ => None,
  }
}

/// `Gamma[a]/Gamma[b]` → `b (b+1) … (b+k-1)` when `a - b` is a positive integer
/// `k` (capped to keep the product bounded). Each factor is evaluated (so
/// `(x+1)+1` collapses to `x+2`), but the product itself is left factored.
fn gamma_ratio_product(expr: &Expr) -> Option<Expr> {
  let (a, b) = extract_gamma_ratio(expr)?;
  let diff =
    crate::evaluator::evaluate_expr_to_expr(&plus(vec![a, neg(b.clone())]))
      .ok()?;
  // wolframscript reduces the rising-factorial product only for k <= 3 and
  // leaves larger ratios (e.g. Gamma[n+4]/Gamma[n]) unevaluated.
  let k = match diff {
    Expr::Integer(k) if (1..=3).contains(&k) => k,
    _ => return None,
  };
  let mut factors = Vec::with_capacity(k as usize);
  for j in 0..k {
    let f = crate::evaluator::evaluate_expr_to_expr(&plus(vec![
      b.clone(),
      Expr::Integer(j),
    ]))
    .ok()?;
    factors.push(f);
  }
  Some(if factors.len() == 1 {
    factors.into_iter().next().unwrap()
  } else {
    times(factors)
  })
}

// ─── Recursion guard for nested full_simplify ──────────────────────────────

thread_local! {
  static FULL_SIMPLIFY_DEPTH: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

const MAX_FULL_SIMPLIFY_DEPTH: usize = 3;

/// Beyond this depth we disable the expensive `Collect[...]`-based candidate
/// in `full_simplify_expr`, only relying on the cheaper Factor/partial-factor
/// paths. Empirically one level is enough to reach the nested factored form
/// for most practical inputs while keeping the combinatorial blow-up bounded.
const MAX_COLLECT_SIMPLIFY_DEPTH: usize = 1;

/// Run `full_simplify_expr` while incrementing the recursion-depth counter.
/// Returns `None` if the depth limit has been reached, so callers can fall
/// back to leaving the sub-expression alone.
fn full_simplify_recursive(expr: &Expr) -> Option<Expr> {
  let depth = FULL_SIMPLIFY_DEPTH.with(std::cell::Cell::get);
  if depth >= MAX_FULL_SIMPLIFY_DEPTH {
    return None;
  }
  FULL_SIMPLIFY_DEPTH.with(|d| d.set(depth + 1));
  let result = full_simplify_expr(expr);
  FULL_SIMPLIFY_DEPTH.with(|d| d.set(depth));
  Some(result)
}

/// Group additive terms by variable connectivity and factor each group
/// separately. Returns `Some(_)` only when at least two variable-disjoint
/// components exist *and* the result is strictly simpler than the input.
fn try_partial_factor_components(expr: &Expr) -> Option<Expr> {
  let terms = collect_additive_terms(expr);
  if terms.len() < 3 {
    return None;
  }

  // Variables for each term.
  let term_vars: Vec<std::collections::BTreeSet<String>> = terms
    .iter()
    .map(|t| {
      let mut set = std::collections::BTreeSet::new();
      collect_free_vars_simple(t, &mut set);
      set
    })
    .collect();

  // Union–find over term indices: connected if they share any variable.
  let n = terms.len();
  let mut parent: Vec<usize> = (0..n).collect();
  fn find(p: &mut [usize], i: usize) -> usize {
    let mut r = i;
    while p[r] != r {
      r = p[r];
    }
    let mut cur = i;
    while p[cur] != r {
      let next = p[cur];
      p[cur] = r;
      cur = next;
    }
    r
  }
  for i in 0..n {
    for j in (i + 1)..n {
      if term_vars[i].is_empty() || term_vars[j].is_empty() {
        continue;
      }
      if !term_vars[i].is_disjoint(&term_vars[j]) {
        let ri = find(&mut parent, i);
        let rj = find(&mut parent, j);
        if ri != rj {
          parent[ri] = rj;
        }
      }
    }
  }

  // Bucket terms by component root.
  let mut groups: std::collections::BTreeMap<usize, Vec<Expr>> =
    std::collections::BTreeMap::new();
  for (i, term) in terms.iter().enumerate() {
    let root = if term_vars[i].is_empty() {
      // Constants form their own singleton component.
      n + i
    } else {
      find(&mut parent, i)
    };
    groups.entry(root).or_default().push(term.clone());
  }

  if groups.len() < 2 {
    return None;
  }

  let original_complexity = leaf_count(expr);
  let mut result_parts: Vec<Expr> = Vec::new();
  for (_, group_terms) in groups {
    let group_sum = build_sum(group_terms);
    if let Ok(factored) = crate::functions::polynomial_ast::factor_ast(
      std::slice::from_ref(&group_sum),
    ) {
      // Pick whichever is simpler for this component.
      if leaf_count(&factored) <= leaf_count(&group_sum) {
        result_parts.push(factored);
      } else {
        result_parts.push(group_sum);
      }
    } else {
      result_parts.push(group_sum);
    }
  }

  let result =
    plus_ast(&result_parts).unwrap_or_else(|_| build_sum(result_parts));
  if leaf_count(&result) < original_complexity {
    Some(result)
  } else {
    None
  }
}

/// Lightweight free-variable collector that ignores built-in constants.
fn collect_free_vars_simple(
  expr: &Expr,
  out: &mut std::collections::BTreeSet<String>,
) {
  match expr {
    Expr::Identifier(name)
      if !crate::functions::polynomial_ast::is_builtin_constant_sa(name) =>
    {
      out.insert(name.clone());
    }
    Expr::BinaryOp { left, right, .. } => {
      collect_free_vars_simple(left, out);
      collect_free_vars_simple(right, out);
    }
    Expr::UnaryOp { operand, .. } => collect_free_vars_simple(operand, out),
    Expr::FunctionCall { args, .. } => {
      for a in args {
        collect_free_vars_simple(a, out);
      }
    }
    Expr::List(items) => {
      for it in items {
        collect_free_vars_simple(it, out);
      }
    }
    Expr::CompoundExpr(items) => {
      for it in items {
        collect_free_vars_simple(it, out);
      }
    }
    _ => {}
  }
}

/// Try `Collect[expr, v]` for each free variable `v`, recursively
/// full-simplifying each resulting coefficient. Returns the simplest variant
/// that strictly improves on `expr`'s leaf count.
fn try_collect_recursive_simplify(expr: &Expr) -> Option<Expr> {
  // Only meaningful for sums with multiple terms.
  let terms = collect_additive_terms(expr);
  if terms.len() < 2 {
    return None;
  }

  let mut vars_set = std::collections::BTreeSet::new();
  collect_free_vars_simple(expr, &mut vars_set);
  if vars_set.len() < 2 {
    return None;
  }

  let original = leaf_count(expr);
  let mut best: Option<(Expr, usize)> = None;

  for var in &vars_set {
    let Ok(collected) = crate::functions::polynomial_ast::collect_ast(&[
      expr.clone(),
      Expr::Identifier(var.clone()),
    ]) else {
      continue;
    };

    let Some(simplified_raw) = simplify_collected_coefficients(&collected, var)
    else {
      continue;
    };
    // Pull out any common symbolic factor that's shared across all terms of
    // the collected sum without going back through `expand_and_combine`, which
    // would undo the nested factoring we just performed.
    let simplified = pull_common_factor(&simplified_raw);
    let c = leaf_count(&simplified);
    if c < original && best.as_ref().is_none_or(|(_, bc)| c < *bc) {
      best = Some((simplified, c));
    }
  }

  best.map(|(e, _)| e)
}

/// Pull out a common multiplicative factor shared across all top-level
/// additive terms of `expr`, without re-expanding the sub-factors. This is
/// used to post-process the result of a Collect-based candidate so that e.g.
/// `y*(a+b)^2 + 2*y*(a+b)*x + y*(1+(c+d)^2)*x^2` becomes
/// `((a+b)^2 + 2*(a+b)*x + (1+(c+d)^2)*x^2)*y`.
fn pull_common_factor(expr: &Expr) -> Expr {
  let terms = collect_additive_terms(expr);
  if terms.len() < 2 {
    return expr.clone();
  }

  let term_factor_strs: Vec<Vec<(String, Expr)>> = terms
    .iter()
    .map(|t| {
      collect_multiplicative_factors(t)
        .into_iter()
        .filter_map(|f| {
          // Exclude pure numeric/−1 factors — those are handled elsewhere.
          if matches!(&f, Expr::Integer(_) | Expr::Real(_)) {
            return None;
          }
          if matches!(&f, Expr::UnaryOp { op: UnaryOperator::Minus, operand }
            if matches!(operand.as_ref(), Expr::Integer(_)))
          {
            return None;
          }
          Some((expr_to_string(&f), f))
        })
        .collect()
    })
    .collect();

  // Find non-numeric factor strings common to every term.
  let mut common: Vec<(String, Expr)> = Vec::new();
  for (s, e) in &term_factor_strs[0] {
    if term_factor_strs[1..]
      .iter()
      .all(|ts| ts.iter().any(|(k, _)| k == s))
      && !common.iter().any(|(k, _)| k == s)
    {
      common.push((s.clone(), e.clone()));
    }
  }

  if common.is_empty() {
    return expr.clone();
  }

  // Strip one occurrence of each common factor from each term.
  let mut stripped: Vec<Expr> = Vec::with_capacity(terms.len());
  for term in &terms {
    let mut factors = collect_multiplicative_factors(term);
    for (s, _) in &common {
      if let Some(pos) = factors.iter().position(|f| &expr_to_string(f) == s) {
        factors.remove(pos);
      }
    }
    let new_term = if factors.is_empty() {
      Expr::Integer(1)
    } else if factors.len() == 1 {
      factors.into_iter().next().unwrap()
    } else {
      build_product(factors)
    };
    stripped.push(new_term);
  }

  let stripped_sum =
    plus_ast(&stripped).unwrap_or_else(|_| build_sum(stripped));
  let common_expr = if common.len() == 1 {
    common.into_iter().next().unwrap().1
  } else {
    build_product(common.into_iter().map(|(_, e)| e).collect())
  };

  // Build final product: (common) * (remaining sum).
  times2(stripped_sum, common_expr)
}

/// Walk the result of `Collect[expr, var]` and full-simplify each coefficient
/// (the part of each additive term that doesn't depend on `var`).
fn simplify_collected_coefficients(
  collected: &Expr,
  var: &str,
) -> Option<Expr> {
  let terms = collect_additive_terms(collected);

  // Group terms by power-of-var first, summing the per-term coefficients,
  // so that all `x^0` parts of the collected expression get full-simplified
  // together rather than each leaf in isolation.
  let mut power_groups: Vec<(i128, Vec<Expr>)> = Vec::new();
  for term in &terms {
    let (power, coeff) = term_var_power_and_coeff(term, var);
    if power < 0 {
      // Sentinel: term has a complex var-dependence. Bail out.
      return None;
    }
    if let Some(entry) = power_groups.iter_mut().find(|(p, _)| *p == power) {
      entry.1.push(coeff);
    } else {
      power_groups.push((power, vec![coeff]));
    }
  }
  power_groups.sort_by_key(|(p, _)| *p);

  let mut new_terms: Vec<Expr> = Vec::with_capacity(power_groups.len());
  for (power, coeffs) in power_groups {
    let summed_coeff = if coeffs.len() == 1 {
      coeffs.into_iter().next().unwrap()
    } else {
      build_sum(coeffs)
    };
    let simplified_coeff =
      full_simplify_recursive(&summed_coeff).unwrap_or(summed_coeff);
    let var_part: Option<Expr> = match power {
      0 => None,
      1 => Some(id_expr(var)),
      _ => Some(pow2(id_expr(var), Expr::Integer(power))),
    };
    let new_term = match (simplified_coeff, var_part) {
      (c, None) => c,
      (Expr::Integer(1), Some(v)) => v,
      (Expr::Integer(-1), Some(v)) => neg1(v),
      (c, Some(v)) => multiply_exprs(&c, &v),
    };
    new_terms.push(new_term);
  }

  Some(plus_ast(&new_terms).unwrap_or_else(|_| build_sum(new_terms)))
}

/// If `expr` is `factor * Plus[...]` (or `Times[..., Plus[...]]`),
/// recursively full-simplify the inner Plus and rebuild the product.
fn simplify_inside_times(expr: &Expr) -> Expr {
  match expr {
    Expr::BinaryOp {
      op: BinaryOperator::Times,
      left,
      right,
    } => {
      let new_left = simplify_plus_factor(left);
      let new_right = simplify_plus_factor(right);
      times2(new_left, new_right)
    }
    Expr::FunctionCall { name, args } if name == "Times" => {
      let new_args: Vec<Expr> = args.iter().map(simplify_plus_factor).collect();
      times(new_args)
    }
    _ => expr.clone(),
  }
}

fn simplify_plus_factor(expr: &Expr) -> Expr {
  if is_plus_expr(expr)
    && let Some(simpler) = full_simplify_recursive(expr)
    && leaf_count(&simpler) < leaf_count(expr)
  {
    return simpler;
  }
  expr.clone()
}

fn is_plus_expr(expr: &Expr) -> bool {
  match expr {
    Expr::BinaryOp {
      op: BinaryOperator::Plus | BinaryOperator::Minus,
      ..
    } => true,
    Expr::FunctionCall { name, .. } if name == "Plus" => true,
    _ => false,
  }
}

/// Simplify a sum — `Plus[…]` or a `+`/`-` binary tree — by expanding and
/// combining it, then offering the like-denominator, Together and
/// trig-polynomial rewrites as candidates.
fn simplify_additive(expr: &Expr) -> Expr {
  let combined = expand_and_combine(expr);
  let trig = apply_trig_identities(&combined);
  let mut best = trig;
  let mut best_c = leaf_count(&best);
  // Try combining like-denominator terms
  let with_fracs = combine_like_denominator_terms(&best);
  let c = leaf_count(&with_fracs);
  if c < best_c {
    best = with_fracs;
    best_c = c;
  }
  // Try Together + factor + cancel
  let together = try_together_simplify(&best);
  let c = leaf_count(&together);
  if c < best_c {
    best = together;
    best_c = c;
  }
  // Try trig polynomial simplification (Pythagorean sub + power reduction)
  if let Some(trig_reduced) = try_trig_polynomial_simplify(&best) {
    let c = leaf_count(&trig_reduced);
    if c < best_c {
      best = trig_reduced;
      best_c = c;
    }
  }
  // Sin[a]^2 + Cos[a]^2 == 1 over several arguments at once.
  if let Some(reduced) = try_pythagorean_reduction(&best) {
    let c = leaf_count(&reduced);
    if c < best_c {
      best = reduced;
    }
  }
  // A sum that collapsed into a single fraction goes through the quotient
  // stage too — the same one the already-combined spelling takes — so two
  // spellings of one value cannot simplify differently: `Simplify[12/13 -
  // (8x)/13]` used to stop at `(12 - 8x)/13` (which the later candidate
  // selection displayed as `-((-12 + 8x)/13)`) while `Simplify[(12 - 8x)/13]`
  // reached the content-extracted `(-4*(-3 + 2x))/13`.
  //
  // `simplify_division` is called directly rather than routing the quotient
  // back through `simplify_expr`: the numerator and denominator here are
  // already simplified, and re-entering the generic dispatcher would walk
  // back into this function and risk the two pipelines handing the term back
  // and forth.
  //
  // Only when the numerator is still a plain sum — an already-factored
  // numerator (`k*q*(1 + (1+s)^(15/4))`) would be re-expanded by the
  // quotient stage, undoing a grouping the sum pipeline just found.
  let (num, den) = super::together::extract_num_den(&best);
  let collapsed_to_quotient = !matches!(den, Expr::Integer(1))
    && (matches!(&num, Expr::FunctionCall { name, .. } if name == "Plus")
      || matches!(
        &num,
        Expr::BinaryOp {
          op: BinaryOperator::Plus | BinaryOperator::Minus,
          ..
        }
      ));
  if collapsed_to_quotient {
    best = simplify_division(&num, &den);
  }
  best
}

/// Full simplification: expand, combine like terms, simplify.
/// Max (resp. Min) without the arguments that differ from another
/// argument by a nonpositive (resp. nonnegative) constant:
/// Max[1 - x, x, 1 + x] → Max[1 - x, 1 + x]. None when nothing is dropped.
fn prune_max_min(is_max: bool, args: &[Expr]) -> Option<Expr> {
  let n = args.len();
  let mut keep = vec![true; n];
  for i in 0..n {
    for j in 0..n {
      if i == j || !keep[j] {
        continue;
      }
      // d = args[i] - args[j]; drop i when it never wins against j.
      let d =
        super::expand_and_combine(&minus2(args[i].clone(), args[j].clone()));
      let Some(v) = crate::functions::math_ast::try_eval_to_f64(&d) else {
        continue;
      };
      if !contains_symbols(&d) && ((is_max && v < 0.0) || (!is_max && v > 0.0))
      {
        keep[i] = false;
        break;
      }
    }
  }
  if keep.iter().all(|k| *k) {
    return None;
  }
  let rest: Vec<Expr> = args
    .iter()
    .zip(keep)
    .filter(|(_, k)| *k)
    .map(|(a, _)| a.clone())
    .collect();
  crate::evaluator::evaluate_expr_to_expr(&call(
    if is_max { "Max" } else { "Min" },
    rest,
  ))
  .ok()
}

/// Whether `e` mentions a symbol (other than the numeric constants).
pub(super) fn contains_symbols(e: &Expr) -> bool {
  match e {
    Expr::Identifier(n) => !matches!(n.as_str(), "Pi" | "E" | "I"),
    Expr::FunctionCall { args, .. } | Expr::List(args) => {
      args.iter().any(contains_symbols)
    }
    Expr::BinaryOp { left, right, .. } => {
      contains_symbols(left) || contains_symbols(right)
    }
    Expr::UnaryOp { operand, .. } => contains_symbols(operand),
    _ => false,
  }
}

pub fn simplify_expr(expr: &Expr) -> Expr {
  let normal = simplify_expr_inner(expr);
  // A radical over a sum loses the square part of its integer content when
  // that makes the result simpler: `Simplify[Sqrt[4 + 36 t^2 + 36 t^4]]` is
  // `2*Sqrt[1 + 9*t^2 + 9*t^4]`, `Simplify[Sqrt[4 - 4 k]]` stays.
  if let Some(extracted) = try_radical_square_content(&normal) {
    return extracted;
  }
  // Converse power-reduction identity: α(1 ∓ Cos[w]) → 2α·Sin/Cos[w/2]^2.
  // wolframscript's Simplify collapses e.g. (1 - Cos[2 x])/2 to Sin[x]^2, so
  // offer the power form as a candidate and keep it when it has fewer leaves.
  if let Some(reduced) = try_cos_power_reduction(expr)
    && half_angle_is_simpler(&reduced, &normal)
  {
    return reduced;
  }
  normal
}

/// `expr` with its radicals' square content taken out (see
/// `extract_radical_square_content`) unless that raises the complexity:
/// wolframscript takes it on a tie (`Sqrt[8 + 4 x]` and `2 Sqrt[2 + x]` both
/// count 9).
fn try_radical_square_content(expr: &Expr) -> Option<Expr> {
  let extracted = extract_radical_square_content(expr)?;
  let extracted = crate::evaluator::evaluate_expr_to_expr(&extracted).ok()?;
  (wl_simplify_count(&extracted) <= wl_simplify_count(expr))
    .then_some(extracted)
}

/// `expr` with every `Sqrt[sum]` (also as a reciprocal) rewritten by
/// `sqrt_extracting_square_content`; `None` when there is none to rewrite.
fn extract_radical_square_content(expr: &Expr) -> Option<Expr> {
  fn rewrite(e: &Expr, changed: &std::cell::Cell<bool>) -> Expr {
    let power = match e {
      Expr::FunctionCall { name, args }
        if name == "Power" && args.len() == 2 =>
      {
        Some((&args[0], &args[1]))
      }
      Expr::BinaryOp {
        op: crate::syntax::BinaryOperator::Power,
        left,
        right,
      } => Some((left.as_ref(), right.as_ref())),
      _ => None,
    };
    let half_sign = |exp: &Expr| match exp {
      Expr::FunctionCall { name, args: r }
        if name == "Rational" && r.len() == 2 =>
      {
        match (&r[0], &r[1]) {
          (Expr::Integer(n), Expr::Integer(2)) if n.abs() == 1 => Some(*n),
          _ => None,
        }
      }
      _ => None,
    };
    if let Some((base, exp)) = power
      && matches!(base, Expr::FunctionCall { name, .. } if name == "Plus")
      && let Some(sign) = half_sign(exp)
      && let Some(root) =
        crate::functions::math_ast::sqrt_extracting_square_content(base)
    {
      changed.set(true);
      return if sign > 0 {
        root
      } else {
        crate::functions::math_ast::make_divide(Expr::Integer(1), root)
      };
    }
    crate::syntax::map_children(e, &|c| rewrite(c, changed))
  }
  let changed = std::cell::Cell::new(false);
  let rewritten = rewrite(expr, &changed);
  changed.get().then_some(rewritten)
}

fn simplify_expr_inner(expr: &Expr) -> Expr {
  if crate::evaluator::limit_reached() {
    return expr.clone();
  }
  if let Some(reduced) = try_double_angle_quotient_product(expr) {
    return reduced;
  }
  if let Some(reduced) = fold_pythagorean_sum(expr) {
    return simplify_expr(&reduced);
  }
  match expr {
    Expr::Integer(_)
    | Expr::Real(_)
    | Expr::String(_)
    | Expr::Constant(_)
    | Expr::Identifier(_) => expr.clone(),

    // Thread over Lists
    Expr::List(items) => Expr::List(items.iter().map(simplify_expr).collect()),

    // Max/Min drop the arguments another argument dominates by a constant.
    Expr::FunctionCall { name, args }
      if (name == "Max" || name == "Min")
        && args.len() >= 2
        && let Some(pruned) = prune_max_min(name == "Max", args) =>
    {
      pruned
    }

    Expr::BinaryOp {
      op: BinaryOperator::Divide,
      left,
      right,
    } => {
      let num = simplify_expr(left);
      let den = simplify_expr(right);
      // Try to cancel: expand both and see if we can simplify
      simplify_division(&num, &den)
    }

    Expr::BinaryOp {
      op: BinaryOperator::Power,
      left,
      right,
    } => {
      let base = simplify_expr(left);
      let exp = simplify_expr(right);
      simplify(pow2(base, exp))
    }

    Expr::BinaryOp {
      op: BinaryOperator::Times,
      left,
      right,
    } => {
      let l = simplify_expr(left);
      let r = simplify_expr(right);
      // Combine powers: x * x → x^2, x^a * x^b → x^(a+b)
      simplify_product(&l, &r)
    }

    Expr::BinaryOp {
      op: BinaryOperator::Plus | BinaryOperator::Minus,
      ..
    } => simplify_additive(expr),

    Expr::UnaryOp { op, operand } => {
      let inner = simplify_expr(operand);
      simplify(Expr::UnaryOp {
        op: *op,
        operand: Box::new(inner),
      })
    }

    // Handle FunctionCall forms of Plus, Times, Power
    Expr::FunctionCall { name, args } => match name.as_str() {
      "Plus" => simplify_additive(expr),
      "Times" => {
        // Check for fraction form: Times[..., Power[den, -1]]
        let (num, den) = super::together::extract_num_den(expr);
        if !matches!(&den, Expr::Integer(1)) {
          let s_num = simplify_expr(&num);
          let s_den = simplify_expr(&den);
          return simplify_division(&s_num, &s_den);
        }
        if args.len() == 2 {
          let l = simplify_expr(&args[0]);
          let r = simplify_expr(&args[1]);
          simplify_product(&l, &r)
        } else {
          expr.clone()
        }
      }
      "Power" if args.len() == 2 => {
        let base = simplify_expr(&args[0]);
        let exp = simplify_expr(&args[1]);
        simplify(pow2(base, exp))
      }
      "Rational" if args.len() == 2 => expr.clone(),
      "ConditionalExpression" if args.len() == 2 => {
        simplify_conditional_expression(&args[0], &args[1])
      }
      "And" | "Or" | "Not" => simplify(with_simplified_relations(expr)),
      _ => expr.clone(),
    },

    Expr::BinaryOp {
      op: BinaryOperator::And | BinaryOperator::Or,
      ..
    } => simplify(with_simplified_relations(expr)),

    // Simplify equations: check if lhs - rhs expands to 0
    Expr::Comparison {
      operands,
      operators,
    } if operands.len() == 2
      && operators.len() == 1
      && matches!(operators[0], ComparisonOp::Equal) =>
    {
      let lhs = simplified_side(&operands[0]);
      let rhs = simplified_side(&operands[1]);
      // Check lhs - rhs == 0 by expanding
      let diff = minus2(lhs.clone(), rhs.clone());
      let expanded_diff = super::expand_and_combine(&diff);
      if matches!(&expanded_diff, Expr::Integer(0)) {
        bool_expr(true)
      } else if matches!(&expanded_diff, Expr::Integer(n) if *n != 0)
        || matches!(&expanded_diff, Expr::Real(f) if *f != 0.0)
      {
        // Nonzero constant difference means the equation is always False
        bool_expr(false)
      } else if is_zero_constant(&simplify_expr_with_together(&diff)) {
        // Rational-function case: `Expand` alone can't cancel two fractions
        // over different denominators (e.g. a partial-fraction sum vs its
        // closed form). Combine over a common denominator with the full
        // simplifier and check whether the difference vanishes.
        bool_expr(true)
      } else if sides_agree_after_identities(&lhs, &rhs) {
        bool_expr(true)
      } else {
        let (l, r) =
          cancel_equation_constant_factor(&lhs, &rhs).unwrap_or((lhs, rhs));
        let (l, r) = match relation_of_positive_terms(&l, &r, false) {
          Some((l, r, _)) => (l, r),
          None => sum_equal_to_zero(&l, &r)
            .map_or((l, r), |sum| (sum, Expr::Integer(0))),
        };
        Expr::Comparison {
          operands: vec![l, r],
          operators: operators.clone(),
        }
      }
    }

    Expr::Comparison {
      operands,
      operators,
    } if operators[..] == [ComparisonOp::NotEqual] && operands.len() == 2 => {
      let equation = simplify_expr(&Expr::Comparison {
        operands: operands.clone(),
        operators: vec![ComparisonOp::Equal],
      });
      match &equation {
        Expr::Comparison { operands, .. } => Expr::Comparison {
          operands: operands.clone(),
          operators: operators.clone(),
        },
        decided => crate::evaluator::evaluate_expr_to_expr(&call1(
          "Not",
          decided.clone(),
        ))
        .unwrap_or_else(|_| expr.clone()),
      }
    }

    Expr::Comparison {
      operands,
      operators,
    } if operands.len() == 2
      && let Some(reversed) = reversed_inequality(operators[0]) =>
    {
      let lhs = simplified_side(&operands[0]);
      let rhs = simplified_side(&operands[1]);
      let (l, r) =
        cancel_equation_constant_factor(&lhs, &rhs).unwrap_or((lhs, rhs));
      // (`4 > x` stays, `4 > 2 x` is `x < 2`.)
      let atomic = |e: &Expr| {
        crate::functions::math_ast::expr_to_rational(e).is_some()
          || matches!(e, Expr::Identifier(_) | Expr::Constant(_))
      };
      if operands.iter().all(atomic) {
        return expr.clone();
      }
      let (l, r, swapped) =
        relation_of_positive_terms(&l, &r, true).unwrap_or((l, r, false));
      let operator = if swapped { reversed } else { operators[0] };
      crate::evaluator::evaluate_expr_to_expr(&Expr::Comparison {
        operands: vec![l, r],
        operators: vec![operator],
      })
      .unwrap_or_else(|_| expr.clone())
    }

    _ => simplify(expr.clone()),
  }
}

/// `lhs == rhs` or `lhs != rhs` without machine numbers.
fn is_exact_equation(e: &Expr) -> bool {
  matches!(e, Expr::Comparison { operators, .. }
    if matches!(operators.as_slice(),
      [ComparisonOp::Equal | ComparisonOp::NotEqual]))
    && !crate::functions::math_ast::contains_inexact_real(e)
}

/// `l - r` if `l - r == 0` is no longer than `l == r`, as for `1/a == -1/b`,
/// which is `1/a + 1/b == 0`.
fn sum_equal_to_zero(l: &Expr, r: &Expr) -> Option<Expr> {
  use crate::functions::dsolve_tools::mentions_head;
  use crate::functions::predicate_ast::is_numeric_q;
  let sides = [l, r];
  if sides.into_iter().any(|e| {
    is_numeric_q(e)
      || mentions_head(e, "List")
      || crate::functions::math_ast::expr_contains_head(e, "DirectedInfinity")
      || crate::functions::calculus_ast::is_infinity(e)
      || crate::functions::math_ast::contains_inexact_real(e)
  }) {
    return None;
  }
  let eval = |e: Expr| crate::evaluator::evaluate_expr_to_expr(&e).ok();
  let negated =
    |e: &Expr| simplified_side(&times2(Expr::Integer(-1), e.clone()));
  let sums = [
    eval(plus2(l.clone(), negated(r)))?,
    eval(plus2(negated(l), r.clone()))?,
  ];
  let sum = sums.into_iter().min_by_key(wl_simplify_count)?;
  (wl_simplify_count(&sum) < wl_simplify_count(l) + wl_simplify_count(r))
    .then_some(sum)
}

/// A side of an equation or inequality in simplest form. Machine numbers
/// stay where they are.
fn simplified_side(side: &Expr) -> Expr {
  if crate::functions::math_ast::contains_inexact_real(side) {
    side.clone()
  } else {
    crate::evaluator::evaluate_function_call_ast(
      "Simplify",
      std::slice::from_ref(side),
    )
    .unwrap_or_else(|_| simplify_expr(side))
  }
}

/// A logical combination of equations and inequalities with each of those in
/// simplest form.
fn with_simplified_relations(condition: &Expr) -> Expr {
  match condition {
    Expr::Comparison { .. } => simplify_expr(condition),
    Expr::BinaryOp {
      op: BinaryOperator::And | BinaryOperator::Or,
      ..
    }
    | Expr::UnaryOp {
      op: UnaryOperator::Not,
      ..
    } => crate::syntax::map_children(condition, &with_simplified_relations),
    Expr::FunctionCall { name, .. }
      if matches!(name.as_str(), "And" | "Or" | "Not") =>
    {
      crate::syntax::map_children(condition, &with_simplified_relations)
    }
    other => other.clone(),
  }
}

/// The inequality that holds with the sides exchanged.
fn reversed_inequality(op: ComparisonOp) -> Option<ComparisonOp> {
  Some(match op {
    ComparisonOp::Less => ComparisonOp::Greater,
    ComparisonOp::Greater => ComparisonOp::Less,
    ComparisonOp::LessEqual => ComparisonOp::GreaterEqual,
    ComparisonOp::GreaterEqual => ComparisonOp::LessEqual,
    _ => return None,
  })
}

/// Divide both sides of a polynomial equation by the nonzero constant
/// content all their terms share, as `Simplify` does: `2 x == 4 y` becomes
/// `x == 2 y` and `Pi x/2 == Pi^2` becomes `x == 2 Pi`. The content is the
/// variable-free part of the GCD of every term (numbers and constants such as
/// `Pi`), taken positive so the sides keep their orientation. Returns `None`
/// when a side is not a polynomial or nothing is left to cancel.
fn cancel_equation_constant_factor(
  lhs: &Expr,
  rhs: &Expr,
) -> Option<(Expr, Expr)> {
  use crate::evaluator::evaluate_expr_to_expr as eval;
  let call = |name: &str, args: Vec<Expr>| Expr::FunctionCall {
    name: name.to_string(),
    args: args.into(),
  };
  let diff = minus2(lhs.clone(), rhs.clone());
  let vars = eval(&call("Variables", vec![diff]).clone()).ok()?;
  if !matches!(&vars, Expr::List(v) if !v.is_empty()) {
    return None;
  }
  let mut terms = Vec::new();
  for side in [lhs, rhs] {
    let is_poly = eval(&call("PolynomialQ", vec![side.clone(), vars.clone()]));
    if !matches!(is_poly, Ok(Expr::Identifier(ref s)) if s == "True") {
      return None;
    }
    match &eval(&call("Expand", vec![side.clone()])).ok()? {
      Expr::Integer(0) => {}
      Expr::FunctionCall { name, args } if name == "Plus" => {
        terms.extend(args.iter().cloned());
      }
      other => terms.push(other.clone()),
    }
  }
  if terms.len() < 2 {
    return None;
  }
  let gcd = eval(&call("PolynomialGCD", terms)).ok()?;
  let factors = match &gcd {
    Expr::FunctionCall { name, args } if name == "Times" => args.to_vec(),
    other => vec![other.clone()],
  };
  let constant: Vec<Expr> = factors
    .into_iter()
    .filter(|f| {
      matches!(
        eval(&call("NumericQ", vec![f.clone()])),
        Ok(Expr::Identifier(ref s)) if s == "True"
      )
    })
    .collect();
  let content = eval(&call("Abs", vec![call("Times", constant)])).ok()?;
  if matches!(content, Expr::Integer(1))
    || is_zero_constant(&content)
    || matches!(content, Expr::Real(_))
  {
    return None;
  }
  let reduce = |side: &Expr| -> Option<Expr> {
    let quotient = eval(&call(
      "Expand",
      vec![call("Divide", vec![side.clone(), content.clone()])],
    ))
    .ok()?;
    Some(simplify_expr(&quotient))
  };
  Some((reduce(lhs)?, reduce(rhs)?))
}

/// A polynomial equation or inequality with every term on the side where it is positive,
/// as `Simplify` writes it: `x - 1 == 2 y` is `x == 1 + 2 y`, and
/// `-x - y == 3` is `3 + x + y == 0`. `None` when that is no simpler than the
/// relation as it stands; otherwise the sides and whether they have been
/// exchanged.
fn relation_of_positive_terms(
  lhs: &Expr,
  rhs: &Expr,
  ordered: bool,
) -> Option<(Expr, Expr, bool)> {
  use crate::functions::dsolve_tools::ev;
  use crate::functions::math_ast::{contains_inexact_real, term_is_negative};
  use crate::functions::predicate_ast::is_numeric_q;
  let difference = ev("Expand", vec![minus2(lhs.clone(), rhs.clone())]);
  if crate::functions::assumed_sign::mentions_imaginary_unit(&difference) {
    return None;
  }
  let variables = ev("Variables", vec![difference.clone()]);
  // An equation in values of functions has to become simpler by it
  // (`Arg[Conjugate[z]] == -Arg[z]` stays as it is).
  let is_unknown = |v: &Expr| match v {
    _ if is_numeric_q(v) => true,
    Expr::FunctionCall { name, .. } => {
      !crate::evaluator::is_builtin_symbol(name)
    }
    Expr::Identifier(_) | Expr::CurriedCall { .. } => true,
    _ => false,
  };
  let Expr::List(kernels) = &variables else {
    return None;
  };
  if is_numeric_q(&difference) {
    return None;
  }
  let inexact = contains_inexact_real(&difference);
  let over = if inexact {
    Expr::Integer(1)
  } else {
    ev(
      "Denominator",
      vec![ev("Together", vec![difference.clone()])],
    )
  };
  if !is_numeric_q(&over) {
    return None;
  }
  let polynomial = kernels.iter().all(is_unknown)
    && matches!(
      ev("PolynomialQ", vec![difference.clone(), variables.clone()]),
      Expr::Identifier(ref s) if s == "True"
    );
  let cleared = if inexact {
    difference
  } else {
    ev("Expand", vec![times2(over, difference)])
  };
  let (negative, positive): (Vec<Expr>, Vec<Expr>) =
    collect_additive_terms(&cleared)
      .into_iter()
      .partition(term_is_negative);
  let negative: Vec<Expr> = negative
    .into_iter()
    .map(|t| ev("Times", vec![Expr::Integer(-1), t]))
    .collect();

  // The term that decides the side: the first in canonical order, a multiple
  // before what it is a multiple of (`x^2 == x`), constants like Pi in front
  // and integers not at all.
  let precedes = |a: &Expr, b: &Expr| {
    if is_numeric_q(a) != is_numeric_q(b) {
      return is_numeric_q(a);
    }
    let quotient = ev("Cancel", vec![div2(a.clone(), b.clone())]);
    let divides = |q: &Expr| {
      !is_numeric_q(q)
        && matches!(ev("Denominator", vec![q.clone()]), ref d if is_numeric_q(d))
    };
    if divides(&quotient) {
      return true;
    }
    if divides(&ev("Cancel", vec![div2(b.clone(), a.clone())])) {
      return false;
    }
    crate::functions::list_helpers_ast::compare_exprs(a, b) > 0
  };
  let leader = |side: &[Expr]| {
    side
      .iter()
      .filter(|t| crate::functions::math_ast::expr_to_rational(t).is_none())
      .cloned()
      .reduce(|a, b| if precedes(&b, &a) { b } else { a })
  };
  let constant = |side: &[Expr]| side.iter().all(is_numeric_q);
  let swap = match (leader(&positive), leader(&negative)) {
    _ if constant(&negative) => false,
    _ if constant(&positive) => true,
    _ if ordered => false,
    // Values of functions stay in the order given.
    _ if !polynomial
      && !kernels.iter().any(|k| matches!(k, Expr::Identifier(_))) =>
    {
      false
    }
    (Some(p), Some(n)) => precedes(&n, &p),
    (p, _) => p.is_none(),
  };
  let (first, second) = if swap {
    (negative, positive)
  } else {
    (positive, negative)
  };
  let side = |terms: Vec<Expr>| ev("Plus", terms);
  let (left, right) = (side(first), side(second));
  let count = |l: &Expr, r: &Expr| wl_simplify_count(l) + wl_simplify_count(r);
  if !polynomial && is_zero_constant(&right) {
    return None;
  }
  let (new, old) = (count(&left, &right), count(lhs, rhs));
  (new < old || polynomial && new == old).then_some((left, right, swap))
}

/// Simplify ConditionalExpression[value, cond] under current $Assumptions.
/// If cond matches $Assumptions → return Simplify[value]
/// If $Assumptions negates cond → return Undefined
/// Otherwise → ConditionalExpression[Simplify[value], cond]
fn simplify_conditional_expression(value: &Expr, cond: &Expr) -> Expr {
  // `cond` may already be a literal True/False (e.g. after Refine reduced it
  // against the current assumptions). Collapse those before doing further
  // work.
  if let Expr::Identifier(s) = cond {
    if s == "True" {
      return simplify_expr(value);
    }
    if s == "False" {
      return id_expr("Undefined");
    }
  }
  let cond_str = expr_to_string(cond);

  // Read `$Assumptions` from the environment (default `True`). Keep both
  // the string form (for the existing literal-equality / textual-`!cond`
  // matches) and the structural Expr form for the simple inequality
  // contradiction check below.
  let (assumptions_str, assumptions_expr): (String, Option<Expr>) = crate::ENV
    .with(|e| {
      e.borrow().get("$Assumptions").map(|sv| match sv {
        crate::StoredValue::Raw(s) => (s.clone(), None),
        crate::StoredValue::ExprVal(ex) => {
          (expr_to_string(ex), Some(ex.clone()))
        }
        crate::StoredValue::Association(_) => ("True".to_string(), None),
      })
    })
    .unwrap_or(("True".to_string(), None));

  if cond_str == assumptions_str {
    // Condition matches assumptions → strip ConditionalExpression.
    return simplify_expr(value);
  }
  if assumptions_str == format!("!{cond_str}")
    || assumptions_str == format!(" !{cond_str}")
    || assumptions_str == format!("Not[{cond_str}]")
  {
    // Assumptions negate the condition → Undefined.
    return id_expr("Undefined");
  }
  // Simple single-variable inequality contradiction: e.g. `$Assumptions =
  // {a <= 0}` against `ConditionalExpression[v, a > 0]`. wolframscript
  // collapses this to `Undefined`. Walk the assumption list (or single
  // assumption) and look for any direct contradiction with `cond`.
  // `cond` itself may be an `And[c1, c2, …]` from an earlier
  // `Times[CE[v1, c1], CE[v2, c2]]` collapse — any conjunct that
  // contradicts an assumption makes the whole AND false. Conjuncts
  // that are *implied* by an assumption (literal match) are dropped
  // from the residual condition, matching wolframscript's
  // `Simplify[CE[1, a>0 && b>0], Assumptions->{b>0}]` →
  // `CE[1, a>0]`.
  if let Some(ref a_expr) = assumptions_expr {
    let assumption_items = flatten_assumption_atoms(a_expr);
    let cond_atoms = flatten_assumption_atoms(cond);
    let mut residual: Vec<Expr> = Vec::new();
    for c_atom in cond_atoms {
      // Contradiction with any assumption ⇒ whole AND is False.
      for a in &assumption_items {
        if inequalities_contradict(a, &c_atom) {
          return id_expr("Undefined");
        }
      }
      // Drop conjuncts already implied by an assumption (literal match
      // is enough for the cases wolframscript produces here).
      let c_str = expr_to_string(&c_atom);
      let implied = assumption_items.iter().any(|a| expr_to_string(a) == c_str);
      if !implied {
        residual.push(c_atom);
      }
    }
    let new_cond = match residual.len() {
      0 => bool_expr(true),
      1 => residual.into_iter().next().unwrap(),
      _ => call("And", residual),
    };
    if matches!(&new_cond, Expr::Identifier(s) if s == "True") {
      return simplify_expr(value);
    }
    return call(
      "ConditionalExpression",
      vec![simplify_expr(value), new_cond],
    );
  }
  call(
    "ConditionalExpression",
    vec![simplify_expr(value), cond.clone()],
  )
}

/// Recursively flatten `And[…]`/`List[…]` wrappers into a `Vec` of leaf
/// inequality expressions. Anything that isn't an `And` or `List` is
/// included verbatim — it'll be filtered downstream by
/// `extract_var_bound`. Used to compare every conjunct of an assumption
/// (or condition) against the other side.
fn flatten_assumption_atoms(expr: &Expr) -> Vec<Expr> {
  match expr {
    Expr::List(items) => {
      items.iter().flat_map(flatten_assumption_atoms).collect()
    }
    Expr::FunctionCall { name, args } if name == "And" || name == "List" => {
      args.iter().flat_map(flatten_assumption_atoms).collect()
    }
    Expr::BinaryOp {
      op: BinaryOperator::And,
      left,
      right,
    } => {
      let mut v = flatten_assumption_atoms(left);
      v.extend(flatten_assumption_atoms(right));
      v
    }
    _ => vec![expr.clone()],
  }
}

/// Extract `(var_name, op, numeric_bound)` from a binary Comparison/`Greater
/// `/`Less`/etc. node. Returns `None` for anything we can't read as a
/// single-variable bound on a numeric constant.
fn extract_var_bound(expr: &Expr) -> Option<(String, &'static str, f64)> {
  let to_op = |op: &ComparisonOp| -> &'static str {
    match op {
      ComparisonOp::Less => "<",
      ComparisonOp::LessEqual => "<=",
      ComparisonOp::Greater => ">",
      ComparisonOp::GreaterEqual => ">=",
      ComparisonOp::Equal => "==",
      ComparisonOp::NotEqual => "!=",
      _ => "?",
    }
  };
  // Comparison form (built by infix `>` / `<=` etc.).
  if let Expr::Comparison {
    operands,
    operators,
  } = expr
    && operands.len() == 2
    && operators.len() == 1
  {
    if let (Expr::Identifier(name), Some(v)) =
      (&operands[0], try_eval_to_f64(&operands[1]))
    {
      return Some((name.clone(), to_op(&operators[0]), v));
    }
    if let (Some(v), Expr::Identifier(name)) =
      (try_eval_to_f64(&operands[0]), &operands[1])
    {
      // Flip: `c < a` ≡ `a > c`.
      let flipped = match operators[0] {
        ComparisonOp::Less => ">",
        ComparisonOp::LessEqual => ">=",
        ComparisonOp::Greater => "<",
        ComparisonOp::GreaterEqual => "<=",
        ComparisonOp::Equal => "==",
        ComparisonOp::NotEqual => "!=",
        _ => return None,
      };
      return Some((name.clone(), flipped, v));
    }
  }
  // Function-call form `Greater[a, 0]` etc.
  if let Expr::FunctionCall { name, args } = expr
    && args.len() == 2
  {
    let op = match name.as_str() {
      "Less" => "<",
      "LessEqual" => "<=",
      "Greater" => ">",
      "GreaterEqual" => ">=",
      "Equal" => "==",
      "Unequal" => "!=",
      _ => return None,
    };
    if let (Expr::Identifier(n), Some(v)) =
      (&args[0], try_eval_to_f64(&args[1]))
    {
      return Some((n.clone(), op, v));
    }
    if let (Some(v), Expr::Identifier(n)) =
      (try_eval_to_f64(&args[0]), &args[1])
    {
      let flipped = match op {
        "<" => ">",
        "<=" => ">=",
        ">" => "<",
        ">=" => "<=",
        s => s,
      };
      return Some((n.clone(), flipped, v));
    }
  }
  None
}

/// True when two single-variable inequalities on the same variable have
/// no overlap (e.g. `a <= 0` and `a > 0`). Only the trivial 1-variable,
/// numeric-bound case is detected — anything richer falls through to a
/// non-contradiction (`false`) answer so the caller keeps the
/// `ConditionalExpression` wrapper intact.
fn inequalities_contradict(a: &Expr, b: &Expr) -> bool {
  let Some((va, opa, ca)) = extract_var_bound(a) else {
    return false;
  };
  let Some((vb, opb, cb)) = extract_var_bound(b) else {
    return false;
  };
  if va != vb {
    return false;
  }
  // a says `var op_a c_a`; b says `var op_b c_b`. Detect empty intersection.
  match (opa, opb) {
    // a ≤ ca AND a > cb : empty when cb ≥ ca.
    ("<=", ">") | (">", "<=") => {
      let (low_strict, high_eq) = if opa == ">" { (ca, cb) } else { (cb, ca) };
      low_strict >= high_eq
    }
    // a < ca AND a >= cb : empty when cb ≥ ca.
    ("<", ">=") | (">=", "<") => {
      let (low_eq, high_strict) = if opa == ">=" { (ca, cb) } else { (cb, ca) };
      low_eq >= high_strict
    }
    // a < ca AND a > cb : empty when cb ≥ ca.
    ("<", ">") | (">", "<") => {
      let (low, high) = if opa == ">" { (ca, cb) } else { (cb, ca) };
      low >= high
    }
    // a ≤ ca AND a ≥ cb : empty when cb > ca.
    ("<=", ">=") | (">=", "<=") => {
      let (low, high) = if opa == ">=" { (ca, cb) } else { (cb, ca) };
      low > high
    }
    _ => false,
  }
}

/// Extract the coefficient and argument of one tangent factor.
fn extract_tangent_term(term: &Expr) -> Option<(Expr, String, Expr)> {
  if let Expr::UnaryOp {
    op: UnaryOperator::Minus,
    operand,
  } = term
  {
    let (coefficient, head, arg) = extract_tangent_term(operand)?;
    return Some((neg1(coefficient), head, arg));
  }
  let factors = collect_multiplicative_factors(term);
  let mut tangent = None;
  let mut coefficients = Vec::new();
  for factor in factors {
    if let Expr::FunctionCall { name, args } = &factor
      && matches!(name.as_str(), "Tan" | "Tanh")
      && args.len() == 1
    {
      if tangent.is_some() {
        return None;
      }
      tangent = Some((name.clone(), args[0].clone()));
    } else {
      coefficients.push(factor);
    }
  }
  let (head, arg) = tangent?;
  Some((build_product(coefficients), head, arg))
}

/// Combine tangent differences when subtracting their arguments removes
/// structure: tan(a)-tan(b) = sec(a) sec(b) sin(a-b), and similarly for
/// tanh. Independent arguments retain their shorter original difference.
fn simplify_tangent_difference(
  a: &(Expr, String, Expr),
  b: &(Expr, String, Expr),
) -> Option<Expr> {
  let (ca, ha, aa) = a;
  let (cb, hb, ab) = b;
  let coefficient_sum = crate::evaluator::evaluate_expr_to_expr(&plus(vec![
    ca.clone(),
    cb.clone(),
  ]))
  .ok()?;
  if ha != hb || !matches!(coefficient_sum, Expr::Integer(0)) {
    return None;
  }
  let difference = expand_and_combine(&minus2(aa.clone(), ab.clone()));
  let reverse = expand_and_combine(&minus2(ab.clone(), aa.clone()));
  let (difference, coefficient) =
    if leaf_count(&reverse) < leaf_count(&difference) {
      (reverse, cb)
    } else {
      (difference, ca)
    };
  if leaf_count(&difference) >= leaf_count(aa).max(leaf_count(ab)) {
    return None;
  }
  let (reciprocal, sine) = if ha == "Tan" {
    ("Sec", "Sin")
  } else {
    ("Sech", "Sinh")
  };
  let candidate = times(vec![
    coefficient.clone(),
    call1(reciprocal, aa.clone()),
    call1(reciprocal, ab.clone()),
    call1(sine, difference),
  ]);
  let evaluated = crate::evaluator::evaluate_expr_to_expr(&candidate).ok()?;
  Some(simplify_expr_with_together(&evaluated))
}

/// Offer double-angle expansion only when a quotient factor cancels its
/// extra sine/cosine factor and the resulting expression is simpler.
fn try_double_angle_quotient_product(expr: &Expr) -> Option<Expr> {
  if let Expr::UnaryOp {
    op: UnaryOperator::Minus,
    operand,
  } = expr
  {
    let reduced = try_double_angle_quotient_product(operand)?;
    return crate::evaluator::evaluate_expr_to_expr(&neg1(reduced)).ok();
  }
  let mut factors =
    super::together::flatten_times_args(std::slice::from_ref(expr));
  let mut changed = false;
  for i in 0..factors.len() {
    let Expr::FunctionCall { name, args } = &factors[i] else {
      continue;
    };
    if args.len() != 1 || !matches!(name.as_str(), "Sin" | "Sinh") {
      continue;
    }
    let hyperbolic = name == "Sinh";
    let mut replacement = None;
    for (j, factor) in factors.iter().enumerate() {
      if i == j {
        continue;
      }
      let Expr::FunctionCall {
        name: quotient,
        args: qa,
      } = factor
      else {
        continue;
      };
      if qa.len() != 1
        || !matches!(
          (hyperbolic, quotient.as_str()),
          (false, "Tan" | "Cot") | (true, "Tanh" | "Coth")
        )
      {
        continue;
      }
      let difference = expand_and_combine(&minus2(
        args[0].clone(),
        times2(Expr::Integer(2), qa[0].clone()),
      ));
      if !matches!(difference, Expr::Integer(0)) {
        continue;
      }
      replacement = Some(if hyperbolic {
        crate::functions::math_ast::expand_sinh_multiple(2, &qa[0])
      } else {
        crate::functions::math_ast::expand_sin_multiple(2, &qa[0])
      });
      break;
    }
    if let Some(replacement) = replacement {
      factors[i] = replacement;
      changed = true;
    }
  }
  if !changed {
    return None;
  }
  let candidate =
    crate::evaluator::evaluate_expr_to_expr(&times(factors)).ok()?;
  (leaf_count(&candidate) < leaf_count(expr)).then_some(candidate)
}

/// Apply trigonometric identities to a sum, including Pythagorean pairs
/// and tangent differences whose arguments share additive terms.
pub fn apply_trig_identities(expr: &Expr) -> Expr {
  let original_terms = collect_additive_terms(expr);
  let terms: Vec<_> = original_terms
    .iter()
    .map(|term| {
      try_double_angle_quotient_product(term).unwrap_or_else(|| term.clone())
    })
    .collect();
  let products_changed = terms
    .iter()
    .zip(&original_terms)
    .any(|(a, b)| expr_to_string(a) != expr_to_string(b));
  if terms.len() < 2 {
    return terms.into_iter().next().unwrap_or_else(|| expr.clone());
  }

  // Look for pairs: coeff*Sin[arg]^2 + coeff*Cos[arg]^2 → coeff
  let mut used = vec![false; terms.len()];
  let mut result_terms: Vec<Expr> = Vec::new();
  let tangents: Vec<_> = terms.iter().map(extract_tangent_term).collect();

  for i in 0..terms.len() {
    if used[i] {
      continue;
    }
    if let Some(tangent_i) = &tangents[i] {
      for j in (i + 1)..terms.len() {
        if !used[j]
          && let Some(tangent_j) = &tangents[j]
          && let Some(reduced) =
            simplify_tangent_difference(tangent_i, tangent_j)
        {
          result_terms.push(reduced);
          used[i] = true;
          used[j] = true;
          break;
        }
      }
    }
    if used[i] {
      continue;
    }
    if let Some((coeff_i, arg_i, head_i)) = extract_trig_squared(&terms[i]) {
      // Look for matching pair
      for j in (i + 1)..terms.len() {
        if used[j] {
          continue;
        }
        if let Some((coeff_j, arg_j, head_j)) = extract_trig_squared(&terms[j])
          && expr_to_string(&arg_i) == expr_to_string(&arg_j)
        {
          // `τ G² - σ F² = 1` for the other pairs (`Sec[x]^2 - Tan[x]^2`).
          let pair = PYTHAGOREAN_RELATIONS.iter().find_map(|r| {
            let (g, f) = if (r.0, r.2) == (head_i.as_str(), head_j.as_str()) {
              (&coeff_i, &coeff_j)
            } else if (r.0, r.2) == (head_j.as_str(), head_i.as_str()) {
              (&coeff_j, &coeff_i)
            } else {
              return None;
            };
            Some((r, g, f))
          });
          if let Some((&(_, tau, _, sigma), g, f)) = pair
            && let Ok(value) = times_ast(&[Expr::Integer(tau), g.clone()])
            && let Ok(other) = times_ast(&[Expr::Integer(-sigma), f.clone()])
            && expr_to_string(&value) == expr_to_string(&other)
          {
            result_terms.push(value);
            used[i] = true;
            used[j] = true;
            break;
          }
          let is_sincos = matches!(
            (head_i.as_str(), head_j.as_str()),
            ("Sin", "Cos") | ("Cos", "Sin")
          );
          let is_coshsinh = matches!(
            (head_i.as_str(), head_j.as_str()),
            ("Cosh", "Sinh") | ("Sinh", "Cosh")
          );
          // Sin[x]^2 + Cos[x]^2 = 1: equal coefficients collapse to the coeff.
          if is_sincos && expr_to_string(&coeff_i) == expr_to_string(&coeff_j) {
            result_terms.push(coeff_i.clone());
            used[i] = true;
            used[j] = true;
            break;
          }
          // Cosh[x]^2 + Sinh[x]^2 = Cosh[2 x].
          if is_coshsinh && expr_to_string(&coeff_i) == expr_to_string(&coeff_j)
          {
            result_terms.push(times2(
              coeff_i.clone(),
              call1("Cosh", times2(Expr::Integer(2), arg_i.clone())),
            ));
            used[i] = true;
            used[j] = true;
            break;
          }
          // Cosh[x]^2 - Sinh[x]^2 = 1: the coefficients are negatives, and the
          // result is the Cosh coefficient (so Sinh^2 - Cosh^2 → -1).
          if is_coshsinh
            && matches!(
              plus_ast(&[coeff_i.clone(), coeff_j.clone()]),
              Ok(Expr::Integer(0))
            )
          {
            let cosh_coeff = if head_i == "Cosh" { &coeff_i } else { &coeff_j };
            result_terms.push(cosh_coeff.clone());
            used[i] = true;
            used[j] = true;
            break;
          }
        }
      }
    }
    if !used[i] {
      result_terms.push(terms[i].clone());
    }
  }

  if result_terms.len() == terms.len() && !products_changed {
    // No simplification happened
    return fold_pythagorean_sum(expr).unwrap_or_else(|| expr.clone());
  }

  // Re-combine to simplify (e.g. 1 + 1 → 2)
  let shorter = result_terms.len() < terms.len();
  let result =
    plus_ast(&result_terms).unwrap_or_else(|_| build_sum(result_terms));
  // A folded pair may leave one half of the next: `Sin[a]^2 Sin[b]^2 +
  // Cos[a]^2 Sin[b]^2 + Cos[b]^2`.
  if shorter && !matches!(&result, Expr::Integer(_)) {
    return apply_trig_identities(&result);
  }
  fold_pythagorean_sum(&result).unwrap_or(result)
}

/// The relations `τ G² = 1 + σ F²` between the squares of two functions of
/// one argument, as `(G, τ, F, σ)`.
const PYTHAGOREAN_RELATIONS: [(&str, i128, &str, i128); 12] = [
  ("Cos", 1, "Sin", -1),
  ("Sin", 1, "Cos", -1),
  ("Sec", 1, "Tan", 1),
  ("Tan", -1, "Sec", -1),
  ("Csc", 1, "Cot", 1),
  ("Cot", -1, "Csc", -1),
  ("Cosh", 1, "Sinh", 1),
  ("Sinh", -1, "Cosh", -1),
  ("Sech", 1, "Tanh", -1),
  ("Tanh", 1, "Sech", -1),
  ("Csch", -1, "Coth", -1),
  ("Coth", 1, "Csch", 1),
];

/// A sum of two terms `m + σ m F[x]^2` as the one term `τ m G[x]^2`
/// (`a - a Sin[x]^2` is `a Cos[x]^2`, `Tan[x] + Tan[x]^3` is
/// `Sec[x]^2 Tan[x]`), or `±(m - 2 m Sin[x]^2)` and its relatives as the
/// double angle. A longer sum is left alone, as wolframscript leaves
/// `1 + x - Sin[x]^2`.
fn fold_pythagorean_sum(expr: &Expr) -> Option<Expr> {
  let terms = collect_additive_terms(expr);
  let [a, b] = terms.as_slice() else {
    return None;
  };
  let evaluated = |e: Expr| crate::evaluator::evaluate_expr_to_expr(&e).ok();
  for (rest, squared) in [(a, b), (b, a)] {
    for (head, arg) in squared_function_factors(squared) {
      let function = |name: &str| call1(name, arg.clone());
      let square = |name: &str| pow2(function(name), Expr::Integer(2));
      // `squared / F²`, the multiplier `m` up to its sign.
      let Some(multiplier) = evaluated(times2(
        squared.clone(),
        pow2(function(&head), Expr::Integer(-2)),
      )) else {
        continue;
      };
      let is_multiple = |k: i128| {
        evaluated(plus2(
          rest.clone(),
          times2(Expr::Integer(-k), multiplier.clone()),
        ))
        .is_some_and(|gap| matches!(gap, Expr::Integer(0)))
      };
      if let Some(&(g, tau, _, sigma)) =
        PYTHAGOREAN_RELATIONS.iter().find(|(_, _, f, _)| *f == head)
        && is_multiple(sigma)
      {
        return evaluated(times(vec![
          Expr::Integer(sigma * tau),
          multiplier,
          square(g),
        ]));
      }
      // `1 - 2 Sin² = Cos[2 x]`, `2 Cos² - 1 = Cos[2 x]` and the hyperbolic
      // ones: the constant is ∓ half the coefficient of the square.
      let (double, sign) = match head.as_str() {
        "Sin" => ("Cos", -1),
        "Cos" => ("Cos", 1),
        "Sinh" => ("Cosh", 1),
        "Cosh" => ("Cosh", 1),
        _ => continue,
      };
      let constant_sign = if head == "Sinh" { 1 } else { -1 };
      let Some(half) = evaluated(div2(multiplier.clone(), Expr::Integer(2)))
      else {
        continue;
      };
      let gap = evaluated(plus2(
        rest.clone(),
        times2(Expr::Integer(-constant_sign), half.clone()),
      ));
      if matches!(gap, Some(Expr::Integer(0))) {
        return evaluated(times(vec![
          Expr::Integer(sign),
          half,
          call1(double, times2(Expr::Integer(2), arg.clone())),
        ]));
      }
    }
  }
  None
}

/// The trigonometric and hyperbolic functions a term holds to an integer
/// power of at least 2, with their arguments.
fn squared_function_factors(term: &Expr) -> Vec<(String, Expr)> {
  let term = match term {
    Expr::UnaryOp {
      op: UnaryOperator::Minus,
      operand,
    } => operand,
    other => other,
  };
  collect_multiplicative_factors(term)
    .iter()
    .filter_map(|factor| {
      let (base, exponent) = extract_base_exp(factor);
      match (&base, &exponent) {
        (Expr::FunctionCall { name, args }, Expr::Integer(n))
          if *n >= 2
            && args.len() == 1
            && PYTHAGOREAN_RELATIONS.iter().any(|r| r.0 == name) =>
        {
          Some((name.clone(), args[0].clone()))
        }
        _ => None,
      }
    })
    .collect()
}

/// Try to extract (coefficient, argument, head) from a term like
/// `coeff * Sin[arg]^2` where head is "Sin"/"Cos"/"Cosh"/"Sinh".
fn extract_trig_squared(term: &Expr) -> Option<(Expr, Expr, String)> {
  // Negated term `-f[arg]^2` (a UnaryOp Minus, as produced when collecting the
  // terms of `a - b`): negate the coefficient of the inner term.
  if let Expr::UnaryOp {
    op: UnaryOperator::Minus,
    operand,
  } = term
  {
    let (coeff, arg, head) = extract_trig_squared(operand)?;
    let neg =
      crate::functions::math_ast::times_ast(&[Expr::Integer(-1), coeff])
        .ok()?;
    return Some((neg, arg, head));
  }
  // Pattern: f[arg]^2 (coefficient = 1)
  if let Some((func, arg)) = match_trig_squared(term) {
    return Some((Expr::Integer(1), arg, func.to_string()));
  }

  // Pattern: coeff * f[arg]^2
  let factors = collect_multiplicative_factors(term);
  if factors.len() < 2 {
    return None;
  }

  // Find the trig^2 factor
  for (idx, f) in factors.iter().enumerate() {
    if let Some((func, arg)) = match_trig_squared(f) {
      let head = func.to_string();
      let mut coeff_factors: Vec<Expr> = Vec::new();
      for (j, g) in factors.iter().enumerate() {
        if j != idx {
          coeff_factors.push(g.clone());
        }
      }
      let coeff = if coeff_factors.len() == 1 {
        coeff_factors.remove(0)
      } else {
        build_product(coeff_factors)
      };
      return Some((coeff, arg, head));
    }
  }
  None
}

/// Match Sin/Cos/Cosh/Sinh of an argument squared, returning
/// (head, arg) — e.g. `Cosh[x]^2 → ("Cosh", x)`.
fn match_trig_squared(expr: &Expr) -> Option<(&str, Expr)> {
  let (base, exp) = match expr {
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      left,
      right,
    } => (left.as_ref(), right.as_ref()),
    Expr::FunctionCall { name, args } if name == "Power" && args.len() == 2 => {
      (&args[0], &args[1])
    }
    _ => return None,
  };
  if !matches!(exp, Expr::Integer(2)) {
    return None;
  }
  if let Expr::FunctionCall { name, args } = base
    && PYTHAGOREAN_RELATIONS.iter().any(|r| r.0 == name)
    && args.len() == 1
  {
    return Some((name.as_str(), args[0].clone()));
  }
  None
}

/// Simplify a product, combining powers.
fn simplify_product(a: &Expr, b: &Expr) -> Expr {
  // x * x → x^2
  if expr_to_string(a) == expr_to_string(b) {
    return pow2(a.clone(), Expr::Integer(2));
  }

  // x^a * x^b → x^(a+b)
  let (base_a, exp_a) = extract_base_exp(a);
  let (base_b, exp_b) = extract_base_exp(b);
  if expr_to_string(&base_a) == expr_to_string(&base_b) {
    let new_exp = simplify(plus2(exp_a, exp_b));
    // For a numeric (integer) base, merging into a single power must not hide
    // the canonical radical form: `2 * Sqrt[2]` is `2^1 * 2^(1/2)`, and
    // wolframscript keeps `2*Sqrt[2]` rather than `2^(3/2)`. Route the merged
    // power through the power evaluator, which extracts integer factors back
    // out (`2^(3/2)` → `2*Sqrt[2]`). Symbolic bases keep `x^(3/2)`.
    if matches!(&base_a, Expr::Integer(_))
      && let Ok(p) = crate::functions::math_ast::power_ast(&[
        base_a.clone(),
        new_exp.clone(),
      ])
    {
      return p;
    }
    return simplify(pow2(base_a, new_exp));
  }

  simplify(times2(a.clone(), b.clone()))
}

/// Extract base and exponent from a power expression.
fn extract_base_exp(expr: &Expr) -> (Expr, Expr) {
  extract_base_and_exp(expr)
}

/// Simplify a division by trying polynomial cancellation.
/// Try to simplify trig ratios:
/// Sin[x]/Cos[x] → Tan[x], Cos[x]/Sin[x] → Cot[x],
/// 1/Sin[x] → Csc[x], 1/Cos[x] → Sec[x], 1/Tan[x] → Cot[x]
fn try_simplify_trig_ratio(num: &Expr, den: &Expr) -> Option<Expr> {
  // Both numerator and denominator are trig functions with same arg
  if let Expr::FunctionCall {
    name: n_name,
    args: n_args,
  } = num
    && let Expr::FunctionCall {
      name: d_name,
      args: d_args,
    } = den
    && n_args.len() == 1
    && d_args.len() == 1
    && expr_to_string(&n_args[0]) == expr_to_string(&d_args[0])
  {
    let result_name = match (n_name.as_str(), d_name.as_str()) {
      ("Sin", "Cos") => Some("Tan"),
      ("Cos", "Sin") => Some("Cot"),
      _ => None,
    };
    if let Some(name) = result_name {
      return Some(call1(name, n_args[0].clone()));
    }
  }

  // 1/Sin[x] → Csc[x], 1/Cos[x] → Sec[x], 1/Tan[x] → Cot[x]
  if matches!(num, Expr::Integer(1))
    && let Expr::FunctionCall { name, args } = den
    && args.len() == 1
  {
    let result_name = match name.as_str() {
      "Sin" => Some("Csc"),
      "Cos" => Some("Sec"),
      "Tan" => Some("Cot"),
      _ => None,
    };
    if let Some(rname) = result_name {
      return Some(call1(rname, args[0].clone()));
    }
  }

  None
}

pub fn simplify_division(num: &Expr, den: &Expr) -> Expr {
  simplify_division_impl(num, den, true, true, true)
}

/// `canonicalize_sign: false` skips the wolframscript Simplify/Cancel
/// quotient-sign canonicalization for callers whose WL counterpart keeps
/// the raw quotient (D[ArcCoth[x^2], x] stays (2*x)/(1 - x^4)).
/// `factor_num: false` (Cancel) keeps quotient numerators EXPANDED with
/// only their numeric content pulled out — Cancel[(4x+2x^2)/(-3-4x+2x^2)]
/// → (2*(2x+x^2))/(-3-4x+2x^2) — while Simplify factors them
/// ((2x(-1+2x))/(2+3x)).
pub(crate) fn simplify_division_impl(
  num: &Expr,
  den: &Expr,
  canonicalize_sign: bool,
  factor_num: bool,
  extract_minus: bool,
) -> Expr {
  let result = simplify_division_expanded(
    num,
    den,
    canonicalize_sign,
    factor_num,
    extract_minus,
  );
  restore_power_denominator(&result, den)
}

/// A `(sum)^n` denominator that nothing canceled against comes back in its
/// power form. The cancellation search below runs on the EXPANDED denominator,
/// and multivariate quotients have no polynomial-GCD path that would rebuild
/// it, so `Simplify[(x^2+y^2)/(x^2+y^2+z^2)^3]` used to surface the degree-6
/// expansion where wolframscript prints `(x^2 + y^2)/(x^2 + y^2 + z^2)^3`.
/// Keeping the base also lets a later `Together` see the shared factor of
/// `n1/(x^2+y^2+z^2)^5 + …` instead of combining over a product of
/// coprime-looking polynomials (issue #426).
fn restore_power_denominator(result: &Expr, original_den: &Expr) -> Expr {
  if super::expand::sum_power_exponent(original_den).is_none() {
    return result.clone();
  }
  let (res_num, res_den) = super::together::extract_num_den(result);
  if expr_to_string(&res_den)
    != expr_to_string(&expand_and_combine(original_den))
  {
    // Something canceled — the reduced denominator stands.
    return result.clone();
  }
  crate::functions::math_ast::make_divide(res_num, original_den.clone())
}

/// The quotient search itself: it works on the expanded numerator and
/// denominator so polynomial division and cancellation can see the monomials.
/// `simplify_division_impl` puts a `(sum)^n` denominator back afterwards.
fn simplify_division_expanded(
  num: &Expr,
  den: &Expr,
  canonicalize_sign: bool,
  factor_num: bool,
  extract_minus: bool,
) -> Expr {
  // If same expression, return 1
  if expr_to_string(num) == expr_to_string(den) {
    return Expr::Integer(1);
  }

  // Trig ratio simplification: Sin[x]/Cos[x] → Tan[x], Cos[x]/Sin[x] → Cot[x], etc.
  if let Some(result) = try_simplify_trig_ratio(num, den) {
    return result;
  }

  // Try: if denominator is a single factor, try polynomial division
  // E.g. (x^2 - 1) / (x - 1) → x + 1
  // We try to do this by expanding the numerator and attempting polynomial long division
  let num_expanded = expand_and_combine(num);
  let den_expanded = expand_and_combine(den);

  // Try to find the variable
  if let Some(var) = find_single_variable(&num_expanded)
    && let Some(quotient) =
      poly_divide_single_var(&num_expanded, &den_expanded, &var)
  {
    return quotient;
  }

  // Use divide_two for proper evaluation (distributes powers, creates Rationals, etc.)
  let basic = if let Ok(result) =
    crate::functions::math_ast::divide_two(&num_expanded, &den_expanded)
  {
    result
  } else {
    crate::functions::math_ast::make_divide(
      num_expanded.clone(),
      den_expanded.clone(),
    )
  };

  // divide_two splits a monomial-denominator quotient termwise before the
  // SimplifyCount candidate selection can cost it ((-2-4x)/(5x) →
  // -4/5 - 2/(5x)); re-run the selection on the ORIGINAL quotient so the
  // -1/5*(2+4x)/x pull can still win (wolframscript-verified). A split
  // that the selection itself confirms comes back unchanged.
  if canonicalize_sign && extract_minus {
    let (_, bd) = super::together::extract_num_den(&basic);
    if matches!(&bd, Expr::Integer(1))
      && let Some((chosen, true)) = simplify_quotient_select(
        &crate::functions::math_ast::make_divide(
          num_expanded.clone(),
          den_expanded.clone(),
        ),
        &num_expanded,
        &den_expanded,
      )
    {
      return chosen;
    }
  }

  // wolframscript's Simplify flips p/q → (-p)/(-q) when the denominator's
  // content sign is negative and the numerator is constant or itself
  // negative-signed: Simplify[(-1-5x)/(3-x)] → (1+5x)/(-3+x) and
  // Simplify[3/(1-x)] → -3/(-1+x), but Simplify[(1+x)/(1-x)] and
  // Simplify[x/(1-x)] keep their form. Univariate integer-coefficient
  // polynomial quotients get the full SimplifyCount candidate selection
  // instead (sign, content extraction, termwise split); once it has run,
  // the sign is settled and the later extract_quotient_minus pass must
  // not second-guess it.
  let mut sign_settled = false;
  let basic = if canonicalize_sign {
    let (bn, bd) = super::together::extract_num_den(&basic);
    if matches!(&bd, Expr::Integer(1)) {
      basic
    } else if extract_minus
      && let Some((chosen, terminal)) = {
        // Analyze the INPUT display pair first: the selection expands
        // internally, but its plain candidate keeps the given
        // denominator verbatim, so an already-canonical factored
        // quotient like (2+x)/((-1+x)*x) survives Simplify unchanged
        // just as in wolframscript, while a flip still normalizes
        // (-1-3x)/(2*(-1+x)*x) → (1+3x)/(2x-2x^2). Shapes the
        // selection cannot hold (multivariate, radicals, factored
        // numerators) fall back to the expanded pair.
        //
        // One exception: a content-wrapped den whose primitive part has
        // no constant term (2*(-x+x^2) — the sum pipeline's operand
        // display) is not a Wolfram quotient display; hand the
        // selection its expanded polynomial so the plain candidate
        // rebuilds (1+3x)/(2x-2x^2).
        let den_for_select = {
          let factors =
            super::together::flatten_times_args(std::slice::from_ref(den));
          let non_numeric: Vec<&Expr> = factors
            .iter()
            .filter(|f| !matches!(f, Expr::Integer(_)))
            .collect();
          let content_wrapped_sum = factors.len() >= 2
            && non_numeric.len() == 1
            && super::coefficient::collect_additive_terms(non_numeric[0]).len()
              > 1;
          if content_wrapped_sum {
            let expanded = expand_and_combine(den);
            let no_constant = find_single_variable(&expanded)
              .and_then(|v| extract_poly_coeffs(&expanded, &v))
              .is_some_and(|c| c.first().copied() == Some(0));
            if no_constant { expanded } else { den.clone() }
          } else {
            den.clone()
          }
        };
        simplify_quotient_select(&basic, num, &den_for_select)
          .or_else(|| simplify_quotient_select(&basic, &bn, &bd))
      }
    {
      if terminal {
        return chosen;
      }
      sign_settled = true;
      chosen
    } else {
      super::together::canonicalize_quotient_sign(
        &bn,
        &bd,
        &super::together::appearance_order(&div2(bn.clone(), bd.clone())),
        true,
      )
      .unwrap_or(basic)
    }
  } else {
    basic
  };
  let finish_sign = canonicalize_sign && extract_minus && !sign_settled;

  // Try factoring the result: Factor[p/q] = Factor[p]/Factor[q] often
  // produces a simpler form (e.g. x^2/(1-3x+3x^2-x^3) → x^2/(-1+x)^3).
  // Wolfram only keeps a factored DENOMINATOR when it collapses to a
  // (power of a) single factor — Simplify[1/(4x+3x^2)] stays
  // (4x+3x^2)^(-1), never 1/(x(4+3x)) — while quotient numerators factor
  // freely (Simplify[(4x^2-2x)/(2+3x)] → (2x(-1+2x))/(2+3x)).
  //
  // Once the SimplifyCount candidate selection has settled the quotient,
  // the display factoring is FactorSquareFree, not Factor: a squarefree
  // numerator stays expanded (Simplify[(-4-5x-5x^2-4x^3)/(-2x-3x^2)] →
  // (4+5x+5x^2+4x^3)/(2x+3x^2), (2+3x+x^2)/(2+3x) keeps its form) while
  // monomial content and perfect powers still come out ((4x^2-2x)/(2+3x)
  // → (2x(-1+2x))/(2+3x)); the denominator follows the numerator into
  // squarefree form when the numerator changed ((1+2x+x^2)/(2x+3x^2) →
  // (1+x)^2/(x*(2+3x))) or when it collapses to a single factor
  // (x^2/(1-3x+3x^2-x^3) → -(x^2/(-1+x)^3), but 1/(4x+3x^2) and
  // Simplify[x/(x-3x^2)] = (1-3x)^(-1) keep their denominators);
  // wolframscript-verified (differential fuzzer seed 1785082426573174375).
  let mut settled_display = false;
  let factored_display = if sign_settled {
    match super::factor::factor_ast(std::slice::from_ref(&basic)) {
      Ok(f) => match settled_quotient_factor_display(&basic, &f) {
        // A "keep the input" decision must fall through to the
        // numerator-only handling below, not short-circuit as an
        // accepted no-op.
        Some(r) => {
          settled_display = true;
          if exprs_equal(&r, &basic) {
            None
          } else {
            Some(r)
          }
        }
        None => Some(f),
      },
      Err(_) => None,
    }
  } else {
    super::factor::factor_ast(std::slice::from_ref(&basic)).ok()
  };
  if let Some(factored) = factored_display {
    let fc = leaf_count(&factored);
    let bc = leaf_count(&basic);
    let num_ok = factor_num || {
      // Cancel keeps sums expanded: reject a factored numerator that
      // SPLITS the numerator into more non-constant factors than it had
      // (4x+2x^2 → 2x(2+x) is out) but keep content extraction over an
      // existing product (Sqrt[1-x^2]*(-3+15x^2) → 3*Sqrt[…]*(-1+5x^2)),
      // perfect-power collapses ((1+2n+n^2) → (1+n)^2), and full
      // cancellations.
      let (bn, _) = super::together::extract_num_den(&basic);
      let (fn_, _) = super::together::extract_num_den(&factored);
      let non_constant_count = |e: &Expr| {
        super::together::flatten_times_args(std::slice::from_ref(e))
          .iter()
          .filter(|f| {
            let mut vars = std::collections::HashSet::new();
            collect_variables(f, &mut vars);
            !vars.is_empty()
          })
          .count()
      };
      non_constant_count(&fn_) <= non_constant_count(&bn)
    };
    // Once the SimplifyCount candidate selection has settled the
    // quotient's form, a content-only rewrite of the numerator
    // (Times[c, Plus[…]] over the same denominator) must not override
    // it: Simplify[(2-2x+2x^2)/(1-2x)] keeps its numerator expanded.
    let content_only_rewrite = sign_settled && {
      let (bn, bd) = super::together::extract_num_den(&basic);
      let (fn_, fd) = super::together::extract_num_den(&factored);
      exprs_equal(&fd, &bd) && !exprs_equal(&fn_, &bn) && {
        let factors =
          super::together::flatten_times_args(std::slice::from_ref(&fn_));
        let non_constant: Vec<&Expr> = factors
          .iter()
          .filter(|f| {
            let mut vars = std::collections::HashSet::new();
            collect_variables(f, &mut vars);
            !vars.is_empty()
          })
          .collect();
        non_constant.len() <= 1 && non_constant.iter().all(|f| {
          super::coefficient::collect_additive_terms(f).len() > 1
            && !matches!(
              f,
              Expr::BinaryOp {
                op: BinaryOperator::Power,
                ..
              }
            )
            && !matches!(f, Expr::FunctionCall { name, .. } if name == "Power")
        })
      }
    };
    if fc <= bc
      && num_ok
      && !content_only_rewrite
      && (settled_display || factored_den_acceptable(&basic, &factored))
    {
      // A factored quotient (den collapsed to a power / real numerator
      // factorization) was never among the candidate-selection forms, so
      // the old sign pass still owns it: x^2/(1-3x+3x^2-x^3) →
      // -(x^2/(-1+x)^3).
      let changed = !exprs_equal(&factored, &basic);
      return finish_quotient_sign(
        factored,
        if changed {
          canonicalize_sign && extract_minus
        } else {
          finish_sign
        },
      );
    }
  }
  // Denominator factoring rejected: handle the numerator alone — factor
  // it (Simplify) or pull out its numeric content (Cancel).
  {
    let (bn, bd) = super::together::extract_num_den(&basic);
    if !matches!(&bd, Expr::Integer(1)) && polynomial_like(&bn) {
      if factor_num {
        if let Ok(factored_num) =
          super::factor::factor_ast(std::slice::from_ref(&bn))
          && leaf_count(&factored_num) <= leaf_count(&bn)
          && !exprs_equal(&factored_num, &bn)
          // A settled quotient's numerator never splits into two or more
          // SUM factors — that is Factor's display, not Simplify's
          // ((-4-5x-5x^2-4x^3)/(-2x-3x^2) keeps its numerator expanded
          // instead of becoming ((1+x)*(4+x+4x^2))/…). Monomial/content
          // extraction with a single sum factor ((4x^2-2x)/(5-5x) →
          // (2*(1-2x)*x)/(5*(-1+x))) and perfect powers still apply.
          && !(sign_settled && {
            super::together::flatten_times_args(std::slice::from_ref(
              &factored_num,
            ))
            .iter()
            .filter(|f| {
              super::coefficient::collect_additive_terms(f).len() > 1
            })
            .count()
              >= 2
          })
        {
          // Once the SimplifyCount candidate selection has settled the
          // quotient's form, a content-only rewrite (Times[c, Plus[…]])
          // must not override it — Simplify[(2-2x+2x^2)/(5-5x)] keeps
          // its numerator expanded. Real factorizations (extra
          // non-constant factors or powers) still apply:
          // (4x^2-2x)/(5-5x) → (2*(1-2x)*x)/(5*(-1+x)).
          let content_only = sign_settled
            && {
              let factors = super::together::flatten_times_args(
                std::slice::from_ref(&factored_num),
              );
              let non_constant: Vec<&Expr> = factors
                .iter()
                .filter(|f| {
                  let mut vars = std::collections::HashSet::new();
                  collect_variables(f, &mut vars);
                  !vars.is_empty()
                })
                .collect();
              non_constant.len() <= 1
              && non_constant.iter().all(|f| {
                super::coefficient::collect_additive_terms(f).len() > 1
                  && !matches!(
                    f,
                    Expr::BinaryOp {
                      op: BinaryOperator::Power,
                      ..
                    }
                  )
                  && !matches!(f, Expr::FunctionCall { name, .. } if name == "Power")
              })
            };
          if !content_only {
            return finish_quotient_sign(
              div2(factored_num, bd),
              canonicalize_sign,
            );
          }
        }
      } else if let Some(content_num) = extract_numeric_content(&bn) {
        return finish_quotient_sign(div2(content_num, bd), finish_sign);
      }
    }
  }

  finish_quotient_sign(basic, finish_sign)
}

/// Parse a sum whose terms are all rational multiples of integer powers
/// of ONE variable, with at least one NEGATIVE exponent (the shape of a
/// termwise-split quotient like -4/5 + 6/(5x)). Returns the
/// (coeff_num, coeff_den, exponent) list or None.
fn parse_neg_power_mono_sum(terms: &[Expr]) -> Option<Vec<(i128, i128, i128)>> {
  let mut vars = std::collections::HashSet::new();
  for t in terms {
    collect_variables(t, &mut vars);
  }
  if vars.len() != 1 {
    return None;
  }
  let var = vars.into_iter().next().unwrap();
  let mut out = Vec::new();
  let mut any_negative = false;
  for t in terms {
    let (e, coeff) = term_var_power_and_coeff(t, &var);
    let simplified = simplify(coeff);
    let (n, d) = match &simplified {
      Expr::Integer(n) => (*n, 1),
      Expr::FunctionCall { name, args }
        if name == "Rational" && args.len() == 2 =>
      {
        match (&args[0], &args[1]) {
          (Expr::Integer(n), Expr::Integer(d)) => (*n, *d),
          _ => return None,
        }
      }
      Expr::UnaryOp {
        op: UnaryOperator::Minus,
        operand,
      } => match operand.as_ref() {
        Expr::Integer(n) => (-n, 1),
        _ => return None,
      },
      _ => return None,
    };
    if e < 0 {
      any_negative = true;
    }
    out.push((n, d, e));
  }
  if any_negative { Some(out) } else { None }
}

/// SimplifyCount emulation for the univariate-polynomial-quotient
/// candidate selection (see `simplify_quotient_select`): integers cost
/// their decimal digit count plus one when negative, rationals cost
/// numerator + denominator + 1, symbols and heads cost 1.
mod quotient_cost {
  fn gcd(a: i128, b: i128) -> i128 {
    if b == 0 { a } else { gcd(b, a % b) }
  }
  pub(super) fn sc_int(n: i128) -> i64 {
    let digits = if n == 0 {
      1
    } else {
      n.abs().to_string().len() as i64
    };
    digits + i64::from(n < 0)
  }
  pub(super) fn sc_rat(n: i128, d: i128) -> i64 {
    if d == 1 {
      sc_int(n)
    } else {
      sc_int(n) + sc_int(d) + 1
    }
  }
  /// x^e for e != 0 (e < 0 renders as Power[x, e]).
  fn sc_mono(e: i128) -> i64 {
    if e == 1 { 1 } else { 2 + sc_int(e) }
  }
  /// A term (n/d)·x^e as WL stores it: unit coefficients vanish, any
  /// other coefficient adds a Times head + its own cost.
  pub(super) fn sc_term(n: i128, d: i128, e: i128) -> i64 {
    if e == 0 {
      return sc_rat(n, d);
    }
    let m = sc_mono(e);
    if (n, d) == (1, 1) {
      m
    } else {
      1 + sc_rat(n, d) + m
    }
  }
  /// A sum of (coeff_num, coeff_den, exponent) terms.
  pub(super) fn sc_sum(terms: &[(i128, i128, i128)]) -> i64 {
    let body: i64 = terms.iter().map(|&(n, d, e)| sc_term(n, d, e)).sum();
    if terms.len() == 1 { body } else { 1 + body }
  }
  /// Full quotient in WL's internal flat-Times form:
  /// Times[coeff, num_body, Power[den, -1]]. `num` empty means the
  /// numerator lives entirely in `coeff`; `den` is either a sum (its
  /// terms, Power exponent -1) or a monomial x^k (den_mono = Some(k),
  /// coefficient already folded into `coeff`).
  pub(super) fn sc_quotient(
    coeff: (i128, i128),
    num: &[(i128, i128, i128)],
    den_sum: Option<&[(i128, i128, i128)]>,
    den_mono: Option<i128>,
  ) -> i64 {
    // A single-term numerator's coefficient joins the flat Times:
    // `-(x/(-2 + x))` is Times[-1, x, Power[-2 + x, -1]].
    if let [(n, d, e)] = num
      && *e != 0
      && (*n, *d) != (1, 1)
    {
      let (cn, cd) = coeff;
      // A merged coefficient past i128 is no candidate worth costing.
      let (Some(pn), Some(pd)) = (cn.checked_mul(*n), cd.checked_mul(*d))
      else {
        return i64::MAX;
      };
      let g = gcd(pn.abs(), pd.abs()).max(1);
      let sign = if pd < 0 { -1 } else { 1 };
      return sc_quotient(
        (sign * pn / g, sign * pd / g),
        &[(1, 1, *e)],
        den_sum,
        den_mono,
      );
    }
    let mut factors = 0i64;
    let mut cost = 0i64;
    if coeff != (1, 1) {
      factors += 1;
      cost += sc_rat(coeff.0, coeff.1);
    }
    if !(num.is_empty() || num == [(1, 1, 0)]) {
      factors += 1;
      cost += sc_sum(num);
    }
    if let Some(d) = den_sum {
      factors += 1;
      cost += 1 + sc_sum(d) + 2; // Power head + body + exponent -1
    }
    if let Some(k) = den_mono {
      factors += 1;
      cost += 2 + sc_int(-k); // Power[x, -k]
    }
    if factors >= 2 { 1 + cost } else { cost }
  }
}

/// wolframscript's Simplify treats a univariate integer-coefficient
/// polynomial quotient as a candidate-selection problem (decoded from
/// ~45 probes, differential fuzzer seed 1783631489573774000): the plain
/// quotient, the signed-content-extracted numerator (FactorTerms sign
/// rule) with a content-extracted denominator, the overall -(…) pull for
/// content -1, the termwise split over a monomial denominator, and the
/// p/q → (-p)/(-q) flip (denominator sign = highest-degree coefficient)
/// each get costed with SimplifyCount; the cheapest wins. Ties prefer
/// the extracted/split form over plain, but a flip only beats plain on a
/// tie when the plain numerator's leading (lowest-degree) term is
/// negative.
///
/// Returns Some((expr, terminal)); `terminal` marks results that must
/// bypass the rest of the pipeline (termwise splits are no longer
/// quotients). None → caller falls back to the older heuristics.
fn simplify_quotient_select(
  basic: &Expr,
  num: &Expr,
  den: &Expr,
) -> Option<(Expr, bool)> {
  use quotient_cost::sc_quotient;
  if super::reduce::contains_imaginary(num)
    || super::reduce::contains_imaginary(den)
  {
    return None;
  }
  let mut vars = std::collections::HashSet::new();
  collect_variables(num, &mut vars);
  collect_variables(den, &mut vars);
  if vars.len() != 1 {
    return None;
  }
  // FACTORED quotients (powered sums, products of sums, monomial-times-
  // sum numerators) belong to the Factor pipeline; re-analyzing them
  // here would rebuild expanded displays and destroy x^2/(-1+x)^3-style
  // forms. Only a plain sum, a monomial, or a content-wrapped sum
  // (Times[c, Plus[…]]) may pass.
  let count_parts = |e: &Expr| -> Option<usize> {
    let factors = super::together::flatten_times_args(std::slice::from_ref(e));
    let mut non_numeric = 0usize;
    for f in &factors {
      let is_numeric = matches!(f, Expr::Integer(_) | Expr::Real(_))
        || matches!(f, Expr::FunctionCall { name, args } if name == "Rational" && args.len() == 2);
      if is_numeric {
        continue;
      }
      let power_sum_base = match f {
        Expr::BinaryOp {
          op: BinaryOperator::Power,
          left,
          right,
        } => {
          matches!(right.as_ref(), Expr::Integer(k) if *k >= 2)
            && super::coefficient::collect_additive_terms(left).len() > 1
        }
        Expr::FunctionCall { name, args }
          if name == "Power" && args.len() == 2 =>
        {
          matches!(&args[1], Expr::Integer(k) if *k >= 2)
            && super::coefficient::collect_additive_terms(&args[0]).len() > 1
        }
        _ => false,
      };
      if power_sum_base {
        return None;
      }
      non_numeric += 1;
    }
    Some(non_numeric)
  };
  let simple_part =
    |e: &Expr| -> bool { count_parts(e).is_some_and(|n| n <= 1) };
  // The numerator must be plain (a sum, monomial, or content-wrapped sum)
  // — factored numerators like 2x(-1+2x) are Factor-pipeline displays
  // that a re-analysis would destroy. The DENOMINATOR may additionally
  // be a power-free product of sums/monomials (2*(-1+x)*x from a
  // canceled quotient): the plain candidate keeps its display verbatim
  // while the flip normalizes Simplify[(-1-3x)/(2(-1+x)x)] to
  // (1+3x)/(2x-2x^2) like wolframscript (differential fuzzer, seed
  // 1785246333519574598).
  if !simple_part(num) || count_parts(den).is_none() {
    return None;
  }
  let var = vars.into_iter().next().unwrap();
  // A re-analysis may see content-extracted displays (Times[5, -1+x]);
  // parse the expanded form (the plain candidate still displays `basic`).
  let n_coeffs = extract_poly_coeffs(&expand_and_combine(num), &var)?;
  let d_coeffs = extract_poly_coeffs(&expand_and_combine(den), &var)?;

  let terms_of = |coeffs: &[i128]| -> Vec<(i128, i128, i128)> {
    coeffs
      .iter()
      .enumerate()
      .filter(|(_, c)| **c != 0)
      .map(|(e, c)| (*c, 1, e as i128))
      .collect()
  };
  let n_terms = terms_of(&n_coeffs);
  let d_terms = terms_of(&d_coeffs);
  if n_terms.is_empty() || d_terms.is_empty() {
    return None;
  }
  // An unreduced quotient — shared integer content between numerator and
  // denominator, like the (-10 - 20*x)/(25*x) an internal sum-combine
  // can hand over — reduces before candidate selection so the built
  // displays never show the shared factor.
  {
    let ng = n_terms.iter().fold(0i128, |g, &(n, _, _)| gcd_i128(g, n));
    let dg = d_terms.iter().fold(0i128, |g, &(n, _, _)| gcd_i128(g, n));
    let shared = gcd_i128(ng, dg);
    if shared > 1 {
      let rn: Vec<(i128, i128, i128)> = n_terms
        .iter()
        .map(|&(n, d, e)| (n / shared, d, e))
        .collect();
      let rd: Vec<(i128, i128, i128)> = d_terms
        .iter()
        .map(|&(n, d, e)| (n / shared, d, e))
        .collect();
      let num2 = coeffs_from_terms(&rn, &var);
      let den2 = coeffs_from_terms(&rd, &var);
      let basic2 = div2(num2.clone(), den2.clone());
      return simplify_quotient_select(&basic2, &num2, &den2);
    }
  }
  // So does a shared power of the variable: (x+x^3)/x^4.
  if let (Some(low_n), Some(low_d)) = (
    n_terms.iter().map(|t| t.2).min(),
    d_terms.iter().map(|t| t.2).min(),
  ) && let shared = low_n.min(low_d)
    && shared > 0
    && n_terms.len() > 1
    && d_terms.len() == 1
  {
    let lowered = |terms: &[(i128, i128, i128)]| {
      let terms: Vec<_> =
        terms.iter().map(|&(n, d, e)| (n, d, e - shared)).collect();
      coeffs_from_terms(&terms, &var)
    };
    let num2 = lowered(&n_terms);
    let den2 = lowered(&d_terms);
    if matches!(den2, Expr::Integer(1)) {
      return Some((num2, false));
    }
    let basic2 = div2(num2.clone(), den2.clone());
    return Some(
      simplify_quotient_select(&basic2, &num2, &den2)
        .unwrap_or((basic2, false)),
    );
  }
  // A negative unit numerator can absorb its sign into the expanded
  // denominator without introducing a separate content factor.
  if matches!(num, Expr::Integer(-1)) && d_coeffs[0] != 0 {
    let plain = neg1(pow2(den.clone(), Expr::Integer(-1)));
    let flipped =
      pow2(expand_and_combine(&neg1(den.clone())), Expr::Integer(-1));
    let chosen = if wl_simplify_count(&flipped) < wl_simplify_count(&plain) {
      flipped
    } else {
      plain
    };
    return Some((chosen, true));
  }
  let content = |terms: &[(i128, i128, i128)]| -> i128 {
    let g = terms.iter().fold(0i128, |g, &(n, _, _)| gcd_i128(g, n));
    // FactorTerms sign rule: the highest-degree coefficient's sign
    let sign = if terms.last().is_some_and(|&(n, _, _)| n < 0) {
      -1
    } else {
      1
    };
    g * sign
  };
  let n_content = content(&n_terms);
  let d_content = content(&d_terms);

  let den_is_mono = d_terms.len() == 1;
  let (den_mono_coeff, den_mono_exp) = if den_is_mono {
    (d_terms[0].0, d_terms[0].2)
  } else {
    (1, 0)
  };
  if den_is_mono && (den_mono_coeff < 0 || den_mono_exp == 0) {
    // negative or constant monomial denominators are normalized upstream
    return None;
  }

  let scale =
    |terms: &[(i128, i128, i128)], s: i128| -> Vec<(i128, i128, i128)> {
      terms.iter().map(|&(n, d, e)| (n / s, d, e)).collect()
    };
  let negate = |terms: &[(i128, i128, i128)]| -> Vec<(i128, i128, i128)> {
    terms.iter().map(|&(n, d, e)| (-n, d, e)).collect()
  };

  // Candidate = (cost, precedence-class, display builder input)
  // class 0 = plain, 1 = extract/split (tie beats plain), 2 = flip
  // (tie beats plain only when plain's first numerator term is negative)
  struct Cand {
    cost: i64,
    class: u8,
    // negative numerator content pulled all the way out (-(…) wrapper)
    minus_pull: bool,
    num_content: i128,
    num_terms: Vec<(i128, i128, i128)>,
    den_content: i128,
    den_terms: Vec<(i128, i128, i128)>,
    // x^k monomial content split out of a denominator SUM (0 = none):
    // 1/(-3x^2+5x^3) → 1/(x^2*(-3+5x))
    den_mono: i128,
    split: bool,
    // display is final — later factoring would rebuild it
    terminal: bool,
  }
  let mut cands: Vec<Cand> = Vec::new();

  // plain
  let plain_cost = if den_is_mono {
    sc_quotient((1, den_mono_coeff), &n_terms, None, Some(den_mono_exp))
  } else {
    sc_quotient((1, 1), &n_terms, Some(&d_terms), None)
  };
  cands.push(Cand {
    cost: plain_cost,
    class: 0,
    minus_pull: false,
    num_content: 1,
    num_terms: n_terms.clone(),
    den_content: 1,
    den_terms: d_terms.clone(),
    den_mono: 0,
    split: false,
    terminal: false,
  });

  // extraction variants (unflipped): numerator signed content and/or a
  // positive denominator-sum content, most-extracted first. They exist
  // only while the denominator sign gate is CLOSED — a negative-signed
  // denominator either flips or returns verbatim
  // (Simplify[(2-2x+2x^2)/(1-2x)] keeps its exact input form).
  let den_gate_open =
    !den_is_mono && d_terms.last().is_some_and(|&(n, _, _)| n < 0);
  let num_extractable =
    !den_gate_open && n_terms.len() > 1 && n_content.abs() > 1;
  // The sign-only -(…) pull competes for ANY negative content, not just
  // -1: Simplify[(-2-4x)/(1+5x)] → -((2+4x)/(1+5x)) beats the equal-cost
  // extraction (-2*(1+2x))/(1+5x) on the tie, while a strict count win
  // keeps the extraction (Simplify[(-5-10x)/(1+7x)] → (-5*(1+2x))/(1+7x));
  // wolframscript-verified (differential fuzzer, seed 5520550946540289960).
  let num_pullable = !den_gate_open
    && n_terms.len() > 1
    && (n_content < 0 || n_terms.first().is_some_and(|&(n, _, _)| n < 0));
  // A denominator sum with monomial content x^k (k >= 1) can split it out
  // as its own reciprocal power factor: 1/(-3x^2+5x^3) → 1/(x^2*(-3+5x))
  // (15 < 17), while 1/(4x+3x^2) stays expanded (13 > 12);
  // wolframscript-verified (differential fuzzer, seed 862368627941598145).
  let den_min_exp = d_terms.iter().map(|&(_, _, e)| e).min().unwrap_or(0);
  // Integer content only extracts from a den whose primitive part has a
  // constant term; a den divisible by x belongs to the x^k split or the
  // plain display, never the content-only form — wolframscript keeps
  // (1+3x)/(-2x+2x^2), never showing (1+3x)/(2*(-x+x^2)).
  let den_extractable =
    !den_gate_open && !den_is_mono && d_content > 1 && den_min_exp == 0;
  // With a negative LEADING coefficient the split only applies to a
  // mixed-sign denominator (1/(3x^2-5x^3) → 1/((3-5x)*x^2)); an
  // all-nonpositive one pulls the minus out instead
  // (Simplify[(2+3x)/(-4x-3x^2)] → -((2+3x)/(4x+3x^2))).
  let den_mono_extractable = !den_is_mono
    && den_min_exp >= 1
    && (!den_gate_open || d_terms.iter().any(|&(n, _, _)| n > 0));
  let num_opts: Vec<(i128, Vec<(i128, i128, i128)>, bool)> = {
    let mut v = Vec::new();
    if num_extractable {
      v.push((n_content, scale(&n_terms, n_content), false));
    }
    if num_pullable {
      v.push((1, negate(&n_terms), true));
    }
    v.push((1, n_terms.clone(), false));
    v
  };
  for (nc, nt, pull) in &num_opts {
    for de in [2usize, 1, 0] {
      if de == 1 && (!den_extractable || *pull) {
        // a -(…) pull keeps the denominator exactly as the input shows
        // it: Simplify[(2+x)/(-5-5x)] → -((2+x)/(5+5x))
        continue;
      }
      if de == 2 && (!den_mono_extractable || *pull) {
        continue;
      }
      if de == 0 && *nc == 1 && !*pull {
        continue; // that's the plain candidate
      }
      let (dc, dt, dk) = match de {
        1 => (d_content, scale(&d_terms, d_content), 0),
        2 => {
          let shifted: Vec<(i128, i128, i128)> = d_terms
            .iter()
            .map(|&(n, d, e)| (n, d, e - den_min_exp))
            .collect();
          if d_content > 1 {
            (d_content, scale(&shifted, d_content), den_min_exp)
          } else {
            (1, shifted, den_min_exp)
          }
        }
        _ => (1, d_terms.clone(), 0),
      };
      let mut coeff_n = *nc;
      let coeff_d = if den_is_mono { den_mono_coeff } else { dc };
      if *pull {
        coeff_n = -coeff_n;
      }
      let g = gcd_i128(coeff_n, coeff_d);
      if g > 1 {
        // shared content would have been canceled upstream; skip
        // rather than construct a misleading display
        continue;
      }
      let cost = if den_is_mono {
        sc_quotient((coeff_n, coeff_d), nt, None, Some(den_mono_exp))
      } else if dk > 0 {
        sc_quotient((coeff_n, coeff_d), nt, Some(&dt), Some(dk))
      } else {
        sc_quotient((coeff_n, coeff_d), nt, Some(&dt), None)
      };
      cands.push(Cand {
        cost,
        // the -(…) pull only beats plain on a tie when plain's first
        // numerator term is negative (Simplify[(2-x)/(-1+x)] keeps,
        // (-2-3x)/(4x+3x^2) pulls) — same tie rule as a flip. The
        // denominator x^k split (class 4) wins a tie when the numerator
        // or denominator starts negative; (2+3x)/(4x+3x^2) stays expanded.
        class: if *pull {
          2
        } else if dk > 0 {
          4
        } else {
          1
        },
        minus_pull: *pull,
        num_content: *nc,
        num_terms: nt.clone(),
        den_content: dc,
        den_terms: dt,
        den_mono: dk,
        split: false,
        terminal: false,
      });
    }
  }

  // Shared integer content between numerator and denominator cancels
  // through: Simplify[(2-4x+8x^2)/(2x^2+4x^3)] → (1-2x+4x^2)/(x^2+2x^3)
  // (wolframscript-verified).
  if !den_is_mono {
    let shared = gcd_i128(n_content, d_content);
    if shared > 1 {
      let sn = scale(&n_terms, shared);
      let sd = scale(&d_terms, shared);
      cands.push(Cand {
        cost: sc_quotient((1, 1), &sn, Some(&sd), None),
        class: 1,
        minus_pull: false,
        num_content: 1,
        num_terms: sn,
        den_content: 1,
        den_terms: sd,
        den_mono: 0,
        split: false,
        terminal: false,
      });
    }
  }

  // An entirely-nonpositive denominator pulls the minus out front:
  // Simplify[(2+3x)/(-4x-3x^2)] → -((2+3x)/(4x+3x^2)) (ties beat plain)
  if !den_is_mono && d_terms.iter().all(|&(n, _, _)| n <= 0) {
    let nd = negate(&d_terms);
    let nd_content = d_content.abs();
    // ties prefer the unextracted denominator:
    // Simplify[(2+x)/(-5-5x)] → -((2+x)/(5+5x))
    let mut den_opts: Vec<(i128, Vec<(i128, i128, i128)>)> =
      vec![(1, nd.clone())];
    if nd_content > 1 {
      den_opts.push((nd_content, scale(&nd, nd_content)));
    }
    for (dc, dt) in den_opts {
      cands.push(Cand {
        cost: sc_quotient((-1, dc), &n_terms, Some(&dt), None),
        class: 1,
        minus_pull: true,
        num_content: 1,
        num_terms: n_terms.clone(),
        den_content: dc,
        den_terms: dt,
        den_mono: 0,
        split: false,
        terminal: false,
      });
    }
  }

  // termwise split over a monomial denominator:
  // (5+3x)/(5x) → 3/5 + x^(-1). A numerator that really factors keeps
  // the quotient instead ((1+2n+n^2)/n^2 → (1+n)^2/n^2 via the Factor
  // pipeline), so the split only competes for irreducible numerators.
  // (A split that is simpler than even the factored quotient wins all the
  // same: (1+x^3)/x^2 → x^(-2) + x.)
  let split_cost = || {
    1 + n_terms
      .iter()
      .map(|&(n, _, e)| {
        let g = gcd_i128(n, den_mono_coeff);
        quotient_cost::sc_term(n / g, den_mono_coeff / g, e - den_mono_exp)
      })
      .sum::<i64>()
  };
  let num_factors_nontrivially = || {
    super::factor::factor_ast(std::slice::from_ref(num)).is_ok_and(|f| {
      if split_cost()
        < plain_cost.min(wl_simplify_count(&div2(f.clone(), den.clone())))
      {
        return false;
      }
      let factors =
        super::together::flatten_times_args(std::slice::from_ref(&f));
      let non_constant = factors
        .iter()
        .filter(|f| {
          let mut vars = std::collections::HashSet::new();
          collect_variables(f, &mut vars);
          !vars.is_empty()
        })
        .count();
      non_constant >= 2
        || factors.iter().any(|f| {
          matches!(
            f,
            Expr::BinaryOp {
              op: BinaryOperator::Power,
              ..
            }
          ) || matches!(f, Expr::FunctionCall { name, .. } if name == "Power")
        })
    })
  };
  if den_is_mono && n_terms.len() > 1 && !num_factors_nontrivially() {
    cands.push(Cand {
      cost: split_cost(),
      class: 1,
      minus_pull: false,
      num_content: 1,
      num_terms: n_terms.clone(),
      den_content: 1,
      den_terms: d_terms.clone(),
      den_mono: 0,
      split: true,
      terminal: false,
    });
  }

  // flip p/q → (-p)/(-q): offered whenever the denominator has mixed
  // signs. The flipped quotient follows the SAME content rules keyed on
  // the FLIPPED denominator's signed content (FactorTerms rule):
  //  > 1  → denominator displays content-extracted, numerator offers its
  //         own content variant (Simplify[(2-x)/(5-5x)] →
  //         (-2+x)/(5*(-1+x)), (3-3x)/(1-2x) → (3*(-1+x))/(-1+2x));
  //  == 1 → plain denominator, numerator content variants allowed
  //         ((2-x)/(-1+2x-x^3) → (-2+x)/(1-2x+x^3));
  //  < 0  → the pure sign normalization -a…/-b… → a…/b…, which only
  //         exists when BOTH leading terms are negative
  //         ((-2+2x-2x^2)/(-1+2x) → (2-2x+2x^2)/(1-2x), but
  //         (1-5x-3x^2-x^3)/(-1-2x+4x^2) pulls a minus instead).
  // all-negative denominators flip too — two leading minus signs cancel:
  // Simplify[(-2-3x)/(-4x-3x^2)] → (2+3x)/(4x+3x^2)
  let den_flippable = !den_is_mono && d_terms.iter().any(|&(n, _, _)| n < 0);
  if den_flippable {
    let fd = negate(&d_terms);
    let fd_content = -d_content;
    let fn_terms = negate(&n_terms);
    let fn_content = -n_content;
    if fd_content > 0 {
      // Pulling the denominator sign outside the quotient can be cheaper
      // than negating every numerator term, even for mixed-sign denominators.
      cands.push(Cand {
        cost: sc_quotient((-1, 1), &n_terms, Some(&fd), None),
        class: 3,
        minus_pull: true,
        num_content: 1,
        num_terms: n_terms.clone(),
        den_content: 1,
        den_terms: fd.clone(),
        den_mono: 0,
        split: false,
        terminal: false,
      });
      let (fdc, fdt) = if fd_content > 1 {
        (fd_content, scale(&fd, fd_content))
      } else {
        (1, fd)
      };
      // Like the unflipped side, a flipped den divisible by x offers the
      // x^k-split variant, competing by cost with the plain flipped
      // display — Simplify[(-1-3x)/(2x-2x^2)] → (1+3x)/(2*(-1+x)*x)
      // (split wins) but (-4-5x-5x^2-4x^3)/(-2x-3x^2) →
      // (4+5x+5x^2+4x^3)/(2x+3x^2) (plain wins); the content-only form
      // ((1+3x)/(2*(-x+x^2))) is never a Wolfram display, so a
      // content-carrying fd with no constant term only competes split
      // (all wolframscript-verified).
      let fd_min_exp = fdt.iter().map(|&(_, _, e)| e).min().unwrap_or(0);
      let mut den_variants: Vec<(i128, Vec<(i128, i128, i128)>)> = Vec::new();
      if fd_min_exp == 0 || fdc == 1 {
        den_variants.push((0, fdt.clone()));
      }
      if fd_min_exp >= 1 {
        den_variants.push((
          fd_min_exp,
          fdt
            .iter()
            .map(|&(n, d, e)| (n, d, e - fd_min_exp))
            .collect::<Vec<_>>(),
        ));
      }
      let mut flip_opts: Vec<(i128, Vec<(i128, i128, i128)>)> = Vec::new();
      if fn_terms.len() > 1 && fn_content.abs() > 1 {
        flip_opts.push((fn_content, scale(&fn_terms, fn_content)));
      }
      flip_opts.push((1, fn_terms));
      for (nc, nt) in flip_opts {
        let (coeff_n, coeff_d) = rat_reduce(nc, fdc);
        for (fd_mono, fdt) in &den_variants {
          cands.push(Cand {
            cost: sc_quotient(
              (coeff_n, coeff_d),
              &nt,
              Some(fdt),
              (*fd_mono > 0).then_some(*fd_mono),
            ),
            class: 3,
            minus_pull: false,
            num_content: nc,
            num_terms: nt.clone(),
            den_content: fdc,
            den_terms: fdt.clone(),
            den_mono: *fd_mono,
            split: false,
            terminal: false,
          });
        }
      }
    } else {
      // An all-negative polynomial numerator pulls its own sign rather
      // than reversing a positive-leading denominator with a constant
      // term of degree at least two. Linear or zero-constant denominators
      // and mixed-sign numerators may
      // flip; constants still compete as reciprocals.
      if n_terms.first().is_some_and(|&(n, _, _)| n < 0)
        && (n_terms.len() == 1
          || den_min_exp > 0
          || d_terms.iter().all(|&(_, _, exponent)| exponent <= 1)
          || n_terms.iter().any(|&(n, _, _)| n > 0))
      {
        cands.push(Cand {
          cost: sc_quotient((1, 1), &fn_terms, Some(&fd), None),
          class: 3,
          minus_pull: false,
          num_content: 1,
          num_terms: fn_terms,
          den_content: 1,
          den_terms: fd.clone(),
          den_mono: 0,
          split: false,
          terminal: false,
        });
      }
      // The flipped denominator keeps a negative leading coefficient, so
      // a clean flip is out — but pulling the sign all the way out over
      // the NEGATED denominator can still win: Simplify[(4-3x)/
      // (-4-x-3x^2+5x^3)] → -((4-3x)/(4+x+3x^2-5x^3)) (29 < 30;
      // wolframscript-verified, differential fuzzer seed
      // 862368627941598145).
      cands.push(Cand {
        cost: sc_quotient((-1, 1), &n_terms, Some(&fd), None),
        class: 3,
        minus_pull: true,
        num_content: 1,
        num_terms: n_terms.clone(),
        den_content: 1,
        den_terms: fd,
        den_mono: 0,
        split: false,
        terminal: false,
      });
    }
  }

  // selection: minimum cost; on ties an extract/split/den-pull (class 1)
  // beats plain, a num-pull (class 2) or flip (class 3) beats plain only
  // when the plain numerator's first (lowest-degree) term is negative,
  // and a flip additionally beats a class-1 candidate under the same
  // first-term rule (Simplify[(-2+2x-2x^2)/(-5+5x)] picks the flip over
  // the equal-cost extraction).
  let first_num_term_negative = n_terms.first().is_some_and(|&(n, _, _)| n < 0);
  let mut best = 0usize;
  for i in 1..cands.len() {
    let tie_wins = match (cands[best].class, cands[i].class) {
      (0, 1) => true,
      // Against an extraction a flip wins for a monomial numerator too:
      // Simplify[-2 x/(-2 + 2 x)] is x/(1 - x), while plain
      // -(x/(-2 + x)) stays.
      (1, 3) => first_num_term_negative,
      // A flip beats the numerator's minus-pull: Simplify[(-2 - x)/(-2 + x)]
      // is (2 + x)/(2 - x), not -((2 + x)/(-2 + x)).
      (2, 3) => true,
      (0 | 1, 2 | 3) => first_num_term_negative && n_terms.len() > 1,
      (0, 4) => {
        first_num_term_negative
          || d_terms.first().is_some_and(|&(n, _, _)| n < 0)
      }
      _ => false,
    };
    let better = cands[i].cost < cands[best].cost
      || (cands[i].cost == cands[best].cost && tie_wins);
    if better {
      best = i;
    }
  }
  let chosen = &cands[best];
  if chosen.class == 0 {
    // Rebuild the plain display from the parsed terms: an upstream
    // Factor candidate may have handed us a content-wrapped numerator
    // ((2*(1-x+x^2))/(1-2x)) that the selection decided AGAINST. The
    // denominator keeps its display (5*(-1+x) stays extracted); bare
    // reciprocals keep their Power form.
    if matches!(num, Expr::Integer(1)) {
      return Some((basic.clone(), false));
    }
    if matches!(num, Expr::Integer(-1)) {
      let reciprocal = crate::evaluator::evaluate_expr_to_expr(&pow2(
        den.clone(),
        Expr::Integer(-1),
      ))
      .ok()?;
      return Some((neg1(reciprocal), true));
    }
    let plain_num = coeffs_from_terms(&n_terms, &var);
    return Some((div2(plain_num, den.clone()), false));
  }

  if chosen.split {
    let mut split_terms: Vec<Expr> = Vec::new();
    for &(n, _, e) in &chosen.num_terms {
      let term = div2(term_from_coeff(n, e, &var), den.clone());
      split_terms.push(crate::evaluator::evaluate_expr_to_expr(&term).ok()?);
    }
    let sum = plus(split_terms);
    return Some((crate::evaluator::evaluate_expr_to_expr(&sum).ok()?, true));
  }

  // build the chosen quotient display
  let num_body = coeffs_from_terms(&chosen.num_terms, &var);
  let num_expr = if chosen.num_content.abs() > 1 {
    times(vec![Expr::Integer(chosen.num_content), num_body])
  } else {
    num_body
  };
  let den_body = coeffs_from_terms(&chosen.den_terms, &var);
  let den_expr = if chosen.den_mono > 0 {
    // x^k monomial content split out of the denominator sum:
    // 1/(-3x^2+5x^3) → 1/(x^2*(-3+5x))
    let var_pow = if chosen.den_mono == 1 {
      Expr::Identifier(var.clone())
    } else {
      pow2(
        Expr::Identifier(var.clone()),
        Expr::Integer(chosen.den_mono),
      )
    };
    let mut factors: Vec<Expr> = Vec::new();
    if chosen.den_content > 1 {
      factors.push(Expr::Integer(chosen.den_content));
    }
    // Canonical Times order between the power and the primitive sum:
    // 1/((3 - 5*x)*x^2) but 1/(x^2*(-3 + 5*x)), and (-1 + x) precedes a
    // bare x (2*(-1+x)*x) — the coefficient-vector rule decides
    // (wolframscript-verified).
    if crate::functions::math_ast::order_monomial_vs_sum(&var_pow, &den_body)
      == Some(std::cmp::Ordering::Greater)
    {
      factors.push(den_body);
      factors.push(var_pow);
    } else {
      factors.push(var_pow);
      factors.push(den_body);
    }
    times(factors)
  } else if chosen.den_content > 1 {
    times(vec![Expr::Integer(chosen.den_content), den_body])
  } else if den_is_mono {
    den.clone()
  } else {
    den_body
  };
  if chosen.minus_pull {
    // A monomial denominator's coefficient joins the pulled sign as a
    // rational prefactor: Simplify[(-2-4x)/(5x)] → -1/5*(2+4x)/x and
    // Simplify[(-2-4x)/(5x^2)] → -1/5*(2+4x)/x^2, never -((2+4x)/(5x));
    // wolframscript-verified. The display is final — the factor pipeline
    // would rebuild an unstable numeric-times-sum form.
    if den_is_mono && den_mono_coeff > 1 {
      let var_pow = if den_mono_exp == 1 {
        Expr::Identifier(var.clone())
      } else {
        pow2(Expr::Identifier(var.clone()), Expr::Integer(den_mono_exp))
      };
      return Some((
        times(vec![
          make_rational(-1, den_mono_coeff),
          num_expr,
          pow2(var_pow, Expr::Integer(-1)),
        ]),
        true,
      ));
    }
    // Terminal: later pipeline stages would redistribute the pulled sign
    // into the numerator when the kept denominator's leading coefficient
    // is negative (-((4-3x)/(4+x+3x^2-5x^3)) → (-4+3x)/(…)).
    return Some((neg1(div2(num_expr, den_expr)), true));
  }
  // a numerator flipped to exactly 1 displays as a reciprocal power —
  // except over a mono-content-extracted denominator, whose product base
  // renders as 1/(x^2*(-3+5x)) via a plain Divide
  if matches!(&num_expr, Expr::Integer(1)) {
    if chosen.den_mono > 0 {
      return Some((div2(Expr::Integer(1), den_expr), true));
    }
    return Some((pow2(den_expr, Expr::Integer(-1)), false));
  }
  Some((div2(num_expr, den_expr), chosen.terminal))
}

/// Build c·x^e as an Expr.
fn term_from_coeff(c: i128, e: i128, var: &str) -> Expr {
  let mono = match e {
    0 => return Expr::Integer(c),
    1 => id_expr(var),
    _ => pow2(id_expr(var), Expr::Integer(e)),
  };
  if c == 1 {
    mono
  } else {
    times2(Expr::Integer(c), mono)
  }
}

/// Rebuild an ascending-degree polynomial from (coeff, 1, exponent)
/// terms via `coeffs_to_expr`.
fn coeffs_from_terms(terms: &[(i128, i128, i128)], var: &str) -> Expr {
  let max_e = terms.iter().map(|&(_, _, e)| e).max().unwrap_or(0);
  let mut coeffs = vec![0i128; (max_e + 1) as usize];
  for &(n, _, e) in terms {
    coeffs[e as usize] = n;
  }
  coeffs_to_expr(&coeffs, var)
}

/// In a variable-free quotient, a numerator sum with integer content
/// |c| > 1 extracts it, signed so the greatest (last canonical) term
/// stays positive — wolframscript's SimplifyCount ties the plain and
/// extracted forms in quotient context and Simplify extracts:
/// (8 - 2*Sqrt[3])/Sqrt[13] → (-2*(-4 + Sqrt[3]))/Sqrt[13],
/// (8 + 2*Sqrt[3])/Sqrt[13] → (2*(4 + Sqrt[3]))/Sqrt[13], while the
/// bare Simplify[8 - 2*Sqrt[3]] keeps its form (wolframscript-verified;
/// differential fuzzer, seed 16005587802477298591). The content must be
/// coprime to the denominator's own integer factor — a shared factor
/// would have canceled upstream. None → no extraction applies.
fn radical_quotient_num_content(num: &Expr, den: &Expr) -> Option<Expr> {
  let mut vars = std::collections::HashSet::new();
  collect_variables(num, &mut vars);
  collect_variables(den, &mut vars);
  vars.remove("I");
  if !vars.is_empty() {
    return None;
  }
  let terms = super::coefficient::collect_additive_terms(num);
  if terms.len() < 2 {
    return None;
  }
  let (_, _, coeffs) = super::factor::rational_content(&terms)?;
  if coeffs.iter().any(|(_, d)| *d != 1) {
    return None;
  }
  let content = coeffs
    .iter()
    .map(|(n, _)| *n)
    .filter(|&n| n != 0)
    .fold(0i128, gcd_i128);
  if content <= 1 {
    return None;
  }
  // The denominator's integer factor must not share a factor with the
  // content (that quotient would reduce instead of extracting).
  let den_int = match den {
    Expr::Integer(k) => *k,
    Expr::FunctionCall { name, args }
      if name == "Times" && !args.is_empty() =>
    {
      match &args[0] {
        Expr::Integer(k) => *k,
        _ => 1,
      }
    }
    Expr::BinaryOp {
      op: BinaryOperator::Times,
      left,
      ..
    } => match left.as_ref() {
      Expr::Integer(k) => *k,
      _ => 1,
    },
    _ => 1,
  };
  if gcd_i128(content, den_int) > 1 {
    return None;
  }
  let signed = if coeffs.last()?.0 < 0 {
    -content
  } else {
    content
  };
  let divided: Result<Vec<Expr>, _> = terms
    .iter()
    .map(|t| {
      crate::evaluator::evaluate_expr_to_expr(&div2(
        t.clone(),
        Expr::Integer(signed),
      ))
    })
    .collect();
  let divided = divided.ok()?;
  Some(div2(
    times(vec![Expr::Integer(signed), plus(divided)]),
    den.clone(),
  ))
}

/// Pull the integer content out of a sum, keeping the polynomial
/// expanded: 4x + 2x^2 → Times[2, Plus[2x, x^2]] (unevaluated so the
/// product does not redistribute). None when the content is 1 or the
/// terms don't have rational coefficients.
fn extract_numeric_content(e: &Expr) -> Option<Expr> {
  let terms = super::coefficient::collect_additive_terms(e);
  if terms.len() < 2 {
    return None;
  }
  let (_, _, coeffs) = super::factor::rational_content(&terms)?;
  if coeffs.iter().any(|(_, d)| *d != 1) {
    return None;
  }
  let mut g: i128 = 0;
  for (n, _) in &coeffs {
    if *n != 0 {
      let (mut a, mut b) = (g.abs(), n.abs());
      while b != 0 {
        let t = a % b;
        a = b;
        b = t;
      }
      g = a;
    }
  }
  if g <= 1 {
    return None;
  }
  let content = if coeffs.iter().all(|(n, _)| *n < 0) {
    -g
  } else {
    g
  };
  let divided: Result<Vec<Expr>, _> = terms
    .iter()
    .map(|t| {
      crate::evaluator::evaluate_expr_to_expr(&div2(
        t.clone(),
        Expr::Integer(content),
      ))
    })
    .collect();
  let divided = divided.ok()?;
  Some(times(vec![Expr::Integer(content), plus(divided)]))
}

/// Final Simplify sign normalization for a quotient (see
/// together::extract_quotient_minus).
fn finish_quotient_sign(e: Expr, canonicalize_sign: bool) -> Expr {
  if !canonicalize_sign {
    return e;
  }
  let (n, d) = super::together::extract_num_den(&e);
  if matches!(&d, Expr::Integer(1)) {
    return e;
  }
  super::together::extract_quotient_minus(&n, &d).unwrap_or(e)
}

/// Display decision for a univariate integer-polynomial quotient given
/// Factor's output, following wolframscript's Simplify (differential
/// fuzzer seed 1785082426573174375; all cases wolframscript-verified):
/// - the numerator never splits into two or more SUM factors — a
///   squarefree sum stays expanded ((2+3x+x^2)/(2+3x) and
///   (-4-5x-5x^2-4x^3)/(-2x-3x^2) keep their numerators) — while
///   content/monomial extraction with at most one sum factor and
///   perfect powers keep Factor's display ((4x^2-2x)/(5-5x) →
///   (2*(1-2x)*x)/(5*(-1+x)), (1+2x+x^2)/(2x+3x^2) →
///   (1+x)^2/(x*(2+3x)));
/// - a rejected numerator still adopts a same-orientation collapsed
///   denominator ((2+3x+x^2)/(1-2x+x^2) → (2+3x+x^2)/(-1+x)^2);
/// - a denominator that neither collapses nor accompanies a factored
///   numerator keeps the input display (1/(4x+3x^2) stays expanded);
/// - a cancellation leaving a negative constant over a plain
///   negative-constant-led denominator re-orients the pair
///   (x/(x-3x^2) → (1-3x)^(-1)).
///
/// Returns None when the quotient is not univariate integer-polynomial
/// (or the input numerator is itself a negative constant) — the caller
/// keeps its legacy handling of the Factor output.
fn settled_quotient_factor_display(
  basic: &Expr,
  factored: &Expr,
) -> Option<Expr> {
  let (fn_, fd) = super::together::extract_num_den(factored);
  if matches!(&fd, Expr::Integer(1)) {
    return None;
  }
  let mut vars = std::collections::HashSet::new();
  collect_variables(&fn_, &mut vars);
  collect_variables(&fd, &mut vars);
  if vars.len() != 1 {
    return None;
  }
  let var = vars.into_iter().next().unwrap();
  let fn_e = expand_and_combine(&fn_);
  let fd_e = expand_and_combine(&fd);
  let n_c = extract_poly_coeffs(&fn_e, &var)?;
  let d_c = extract_poly_coeffs(&fd_e, &var)?;
  let (bn0, bd0) = super::together::extract_num_den(basic);
  let bn0_e = expand_and_combine(&bn0);
  let bd0_e = expand_and_combine(&bd0);
  let bn_c = extract_poly_coeffs(&bn0_e, &var)?;
  let bd_c = extract_poly_coeffs(&bd0_e, &var)?;

  // A part is "shaped" when Factor gave it structure beyond a plain
  // sum: a negation wrapper, a multi-factor product, or a power of a
  // sum. Unshaped parts are only re-orientations of the input.
  let shaped = |e: &Expr| -> bool {
    if matches!(
      e,
      Expr::UnaryOp {
        op: UnaryOperator::Minus,
        ..
      }
    ) {
      return true;
    }
    let factors = super::together::flatten_times_args(std::slice::from_ref(e));
    factors.len() > 1
      || factors.iter().any(|f| {
        let power_of_sum_base = |base: &Expr, exp: &Expr| {
          matches!(exp, Expr::Integer(k) if *k >= 2)
            && super::coefficient::collect_additive_terms(base).len() > 1
        };
        match f {
          Expr::BinaryOp {
            op: BinaryOperator::Power,
            left,
            right,
          } => power_of_sum_base(left, right),
          Expr::FunctionCall { name, args }
            if name == "Power" && args.len() == 2 =>
          {
            power_of_sum_base(&args[0], &args[1])
          }
          _ => false,
        }
      })
  };
  let sum_factor_count = |e: &Expr| {
    super::together::flatten_times_args(std::slice::from_ref(e))
      .iter()
      .filter(|f| super::coefficient::collect_additive_terms(f).len() > 1)
      .count()
  };

  // A constant numerator out of Factor (the input numerator canceled
  // away, or Factor re-canonicalized a reciprocal's sign).
  if n_c.len() == 1 {
    if bn_c.len() == 1 && bn_c[0] < 0 {
      // The input numerator is itself a negative constant — the legacy
      // reciprocal handling owns those (-1/(1+x) → -(1+x)^(-1)).
      return None;
    }
    if n_c[0] < 0
      && !shaped(&fd)
      && d_c.iter().find(|&&c| c != 0).is_some_and(|&c| c < 0)
    {
      let terms: Vec<(i128, i128, i128)> = d_c
        .iter()
        .enumerate()
        .filter(|(_, c)| **c != 0)
        .map(|(e, c)| (-*c, 1, e as i128))
        .collect();
      return Some(div2(
        Expr::Integer(-n_c[0]),
        coeffs_from_terms(&terms, &var),
      ));
    }
    if n_c[0] == 1
      && factored_den_acceptable(basic, factored)
      && sum_factor_count(&fd) == 1
      && !super::together::flatten_times_args(std::slice::from_ref(&fd))
        .iter()
        .any(|factor| super::expand::sum_power_exponent(factor).is_some())
    {
      return Some(pow2(fd_e, Expr::Integer(-1)));
    }
    return Some(if factored_den_acceptable(basic, factored) {
      factored.clone()
    } else {
      basic.clone()
    });
  }

  if sum_factor_count(&fn_) >= 2 {
    // Reject splitting squarefree sums, but retain common monomial content.
    // Factor may produce x*(1+x)*(2+3*x); Simplify keeps x*(2+5*x+3*x^2).
    let partial =
      super::factor::factor_square_free_ast(std::slice::from_ref(&bn0)).ok()?;
    if !exprs_equal(&partial, &bn0)
      && leaf_count(&partial) <= leaf_count(&bn0)
      && super::together::flatten_times_args(std::slice::from_ref(&partial))
        .iter()
        .filter(|f| {
          let mut vars = std::collections::HashSet::new();
          collect_variables(f, &mut vars);
          !vars.is_empty()
        })
        .count()
        > 1
    {
      return Some(div2(partial, bd0));
    }
    // The numerator split is rejected; a same-orientation collapsed
    // denominator still applies over the input numerator.
    if shaped(&fd)
      && factored_den_acceptable(basic, factored)
      && d_c == bd_c
      && n_c == bn_c
      && !exprs_equal(&fd, &bd0)
    {
      return Some(div2(bn0, fd));
    }
    return Some(basic.clone());
  }

  if !shaped(&fn_) && !shaped(&fd) {
    return Some(basic.clone());
  }
  // Factoring the numerator does not justify splitting the denominator
  // into distinct sum bases. Monomial content and a single repeated base
  // may stay factored, but (1+x)(2+x) returns to 2+3x+x^2.
  let denominator_sum_bases =
    super::together::flatten_times_args(std::slice::from_ref(&fd))
      .iter()
      .filter(|factor| {
        super::coefficient::collect_additive_terms(factor).len() > 1
          || super::expand::sum_power_exponent(factor).is_some()
      })
      .count();
  let numerator_factors =
    super::together::flatten_times_args(std::slice::from_ref(&fn_));
  let numerator_factored = numerator_factors
    .iter()
    .filter(|factor| {
      let mut variables = std::collections::HashSet::new();
      collect_variables(factor, &mut variables);
      !variables.is_empty()
    })
    .count()
    > 1
    || numerator_factors
      .iter()
      .any(|factor| super::expand::sum_power_exponent(factor).is_some());
  if numerator_factored && denominator_sum_bases > 1 {
    return Some(div2(fn_, fd_e));
  }
  if factored_den_acceptable(basic, factored) || shaped(&fn_) {
    return Some(factored.clone());
  }
  Some(basic.clone())
}

/// Accept a factored quotient only when its denominator stayed unchanged
/// or collapsed to a (constant multiple of a) single base or power —
/// never a product of two or more non-constant factors.
fn factored_den_acceptable(basic: &Expr, factored: &Expr) -> bool {
  let (_, bd) = super::together::extract_num_den(basic);
  let (_, fd) = super::together::extract_num_den(factored);
  if exprs_equal(&bd, &fd) {
    return true;
  }
  let factors = super::together::flatten_times_args(std::slice::from_ref(&fd));
  let non_constant = factors
    .iter()
    .filter(|f| {
      let mut vars = std::collections::HashSet::new();
      collect_variables(f, &mut vars);
      !vars.is_empty()
    })
    .count();
  non_constant <= 1
}

/// Find a single variable in an expression (for univariate polynomial division).
pub fn find_single_variable(expr: &Expr) -> Option<String> {
  let mut vars = std::collections::HashSet::new();
  collect_variables(expr, &mut vars);
  if vars.len() == 1 {
    vars.into_iter().next()
  } else {
    None
  }
}

/// Collect all variable names from an expression.
pub(crate) fn collect_variables(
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
      collect_variables(left, vars);
      collect_variables(right, vars);
    }
    Expr::UnaryOp { operand, .. } => collect_variables(operand, vars),
    Expr::FunctionCall { args, .. } => {
      for a in args {
        collect_variables(a, vars);
      }
    }
    Expr::List(items) => {
      for i in items {
        collect_variables(i, vars);
      }
    }
    _ => {}
  }
}

/// Try polynomial long division of num/den in a single variable.
/// Returns Some(quotient) if den divides num exactly.
fn poly_divide_single_var(num: &Expr, den: &Expr, var: &str) -> Option<Expr> {
  let num_coeffs = extract_poly_coeffs(num, var)?;
  let den_coeffs = extract_poly_coeffs(den, var)?;

  if den_coeffs.is_empty() {
    return None;
  }

  let num_deg = num_coeffs.len() as i128 - 1;
  let den_deg = den_coeffs.len() as i128 - 1;

  if num_deg < den_deg {
    return None;
  }

  // Polynomial long division with integer/rational coefficients
  let mut remainder = num_coeffs.clone();
  let mut quotient = vec![0i128; (num_deg - den_deg + 1) as usize];
  let lead_den = *den_coeffs.last()?;

  if lead_den == 0 {
    return None;
  }

  for i in (0..quotient.len()).rev() {
    let rem_idx = i + den_coeffs.len() - 1;
    if rem_idx >= remainder.len() {
      continue;
    }
    if remainder[rem_idx] % lead_den != 0 {
      return None; // Not exactly divisible with integers
    }
    let q = remainder[rem_idx] / lead_den;
    quotient[i] = q;
    // A step overflowing `i128` gives up like an inexact division does.
    for j in 0..den_coeffs.len() {
      remainder[i + j] =
        remainder[i + j].checked_sub(q.checked_mul(den_coeffs[j])?)?;
    }
  }

  // Check remainder is zero
  if remainder.iter().any(|&c| c != 0) {
    return None;
  }

  // Build quotient polynomial
  Some(coeffs_to_expr(&quotient, var))
}

/// Extract integer polynomial coefficients from expr, indexed by power.
/// coeffs[i] = coefficient of var^i. `None` when a coefficient does not fit
/// an `i128` (see [`extract_poly_coeffs_big`]).
pub fn extract_poly_coeffs(expr: &Expr, var: &str) -> Option<Vec<i128>> {
  extract_poly_coeffs_big(expr, var)?
    .iter()
    .map(num_traits::ToPrimitive::to_i128)
    .collect()
}

/// The highest degree a dense coefficient vector is built for. Past it a
/// polynomial (`x^(10^20) - 1`) is treated like any other expression that
/// has no dense form: building the vector would exhaust memory, or overflow
/// its capacity and abort the process.
pub const MAX_DENSE_DEGREE: i128 = 1 << 24;

/// [`extract_poly_coeffs`] with arbitrary-size integer coefficients.
pub fn extract_poly_coeffs_big(expr: &Expr, var: &str) -> Option<Vec<BigInt>> {
  let terms = collect_additive_terms(expr);
  let mut max_pow: i128 = 0;
  let mut term_data: Vec<(i128, BigInt)> = Vec::new(); // (power, integer_coeff)

  for term in &terms {
    let (power, coeff) = term_var_power_and_coeff(term, var);
    if power < 0 {
      return None; // non-polynomial term
    }
    let int_coeff = match &simplify(coeff) {
      Expr::Integer(n) => BigInt::from(*n),
      Expr::BigInteger(n) => n.clone(),
      Expr::UnaryOp {
        op: UnaryOperator::Minus,
        operand,
      } => match operand.as_ref() {
        Expr::Integer(n) => -BigInt::from(*n),
        Expr::BigInteger(n) => -n.clone(),
        _ => return None,
      },
      _ => return None, // non-integer coefficient
    };
    max_pow = max_pow.max(power);
    term_data.push((power, int_coeff));
  }
  if max_pow > MAX_DENSE_DEGREE {
    return None;
  }

  let mut coeffs = vec![BigInt::from(0); (max_pow + 1) as usize];
  for (power, c) in term_data {
    coeffs[power as usize] += c;
  }

  Some(coeffs)
}

/// Build a polynomial expression from integer coefficients.
/// coeffs[i] = coefficient of var^i
pub fn coeffs_to_expr(coeffs: &[i128], var: &str) -> Expr {
  let mut terms: Vec<Expr> = Vec::new();

  for (i, &c) in coeffs.iter().enumerate() {
    if c == 0 {
      continue;
    }
    let var_part = if i == 0 {
      None
    } else if i == 1 {
      Some(id_expr(var))
    } else {
      Some(pow2(id_expr(var), Expr::Integer(i as i128)))
    };

    let term = match (c, var_part) {
      (c, None) => Expr::Integer(c),
      (1, Some(v)) => v,
      (-1, Some(v)) => negate_term(&v),
      (c, Some(v)) => times2(Expr::Integer(c), v),
    };
    terms.push(term);
  }

  if terms.is_empty() {
    Expr::Integer(0)
  } else {
    build_sum(terms)
  }
}

/// Group additive terms by their denominator and combine like-denominator groups.
/// E.g. a/x + b/x + c/y → (a + b)/x + c/y
fn combine_like_denominator_terms(expr: &Expr) -> Expr {
  let terms = collect_additive_terms(expr);
  if terms.len() < 2 {
    return expr.clone();
  }

  // Extract (numerator, denominator) for each term
  let fractions: Vec<(Expr, Expr)> =
    terms.iter().map(super::together::extract_num_den).collect();

  // Group terms by denominator string
  let mut groups: Vec<(String, Expr, Vec<Expr>)> = Vec::new(); // (den_str, den_expr, numerators)
  for (num, den) in &fractions {
    let den_str = expr_to_string(den);
    if let Some(group) = groups.iter_mut().find(|(ds, _, _)| *ds == den_str) {
      group.2.push(num.clone());
    } else {
      groups.push((den_str, den.clone(), vec![num.clone()]));
    }
  }

  // If no group has >1 term, no combining happened
  if groups.iter().all(|(_, _, nums)| nums.len() <= 1) {
    return expr.clone();
  }

  // Build combined terms
  let mut result_terms: Vec<Expr> = Vec::new();
  for (_, den, nums) in groups {
    let combined_num = if nums.len() == 1 {
      nums.into_iter().next().unwrap()
    } else {
      expand_and_combine(&build_sum(nums))
    };
    if matches!(&den, Expr::Integer(1)) {
      result_terms.push(combined_num);
    } else {
      result_terms.push(div2(combined_num, den));
    }
  }

  if result_terms.len() == 1 {
    result_terms.remove(0)
  } else {
    build_sum(result_terms)
  }
}

/// Try Together + factor + cancel to simplify a sum of fractions.
fn try_together_simplify(expr: &Expr) -> Expr {
  let combined = together_expr(expr);

  // If result is a fraction, try to factor and cancel
  match &combined {
    Expr::BinaryOp {
      op: BinaryOperator::Divide,
      left,
      right,
    } => {
      let num = *left.clone();
      let den = *right.clone();

      // Factor the numerator aggressively: extract numeric GCD, then symbolic common factors
      let factored_num = factor_numerator_fully(&num);

      // Cancel common factors between numerator and denominator
      let result = cancel_symbolic_factors(&factored_num, &den);
      // Evaluate to canonicalize (flatten nested Times, distribute powers, sort factors)
      if let Ok(canonical) = crate::evaluator::evaluate_expr_to_expr(&result) {
        canonical
      } else {
        result
      }
    }
    _ => combined,
  }
}

/// Factor a numerator fully: extract numeric GCD, then factor common symbolic terms.
fn factor_numerator_fully(num: &Expr) -> Expr {
  // First try FactorTerms (numeric GCD)
  let after_numeric = if let Ok(f) =
    crate::functions::polynomial_ast::factor_terms_ast(std::slice::from_ref(
      num,
    )) {
    f
  } else {
    num.clone()
  };

  // If FactorTerms produced coeff * inner_sum, try factor_common_symbolic on the inner sum
  let factored = extract_and_factor_inner_sum(&after_numeric);

  // Also try factor_common_symbolic directly on the original (in case FactorTerms didn't help)
  let terms = collect_additive_terms(num);
  if terms.len() >= 2
    && let Some(f) = factor_common_symbolic(num, &terms)
  {
    // Pick the more factored form (fewer leaves)
    if leaf_count(&f) <= leaf_count(&factored) {
      return f;
    }
  }

  factored
}

/// If expr is a product containing a sum factor, try factor_common_symbolic on that sum.
/// E.g. 2*(a^4*k*q + a^4*k*q*(1+s)^(15/4)) → 2*a^4*k*q*(1 + (1+s)^(15/4))
fn extract_and_factor_inner_sum(expr: &Expr) -> Expr {
  let factors = collect_multiplicative_factors(expr);
  if factors.len() < 2 {
    return expr.clone();
  }

  // Find a factor that is a sum (has multiple additive terms)
  for (idx, f) in factors.iter().enumerate() {
    let terms = collect_additive_terms(f);
    if terms.len() >= 2 {
      // Try to factor out common symbolic factors from this sum
      if let Some(factored_sum) = factor_common_symbolic(f, &terms) {
        // Rebuild the product with the factored sum replacing the original
        let mut new_factors: Vec<Expr> = Vec::new();
        for (j, g) in factors.iter().enumerate() {
          if j == idx {
            new_factors.push(factored_sum.clone());
          } else {
            new_factors.push(g.clone());
          }
        }
        return build_product(new_factors);
      }
    }
  }

  expr.clone()
}

/// `|z|^2` as `z Conjugate[z]` and a product of absolute values as that of
/// the product, where that is simpler: `2*x*Conjugate[x]`, `Abs[x*y]^2`.
fn absolute_squares(e: &Expr) -> Expr {
  let e = crate::syntax::map_children(e, &absolute_squares);
  let factors = collect_multiplicative_factors(&e);
  if factors.len() < 2 {
    return e;
  }
  let absolute = |f: &Expr| -> Option<(Expr, i128)> {
    let of = |f: &Expr| match f {
      Expr::FunctionCall { name, args } if name == "Abs" && args.len() == 1 => {
        Some(args[0].clone())
      }
      _ => None,
    };
    match of(f) {
      Some(z) => Some((z, 1)),
      None => match crate::functions::symbolic_sums::as_power(f)? {
        (base, Expr::Integer(n)) if n > 0 => Some((of(&base)?, n)),
        _ => None,
      },
    }
  };
  let parts: Vec<(Expr, i128)> = factors.iter().filter_map(absolute).collect();
  if parts.is_empty() {
    return e;
  }
  let rest: Vec<Expr> = factors
    .iter()
    .filter(|f| absolute(f).is_none())
    .cloned()
    .collect();
  let count = wl_simplify_count(&e);
  let evaluated = |factors: Vec<Expr>| {
    crate::evaluator::evaluate_expr_to_expr(&times(factors)).ok()
  };
  let power = |z: &Expr, n: i128| {
    if n == 1 {
      z.clone()
    } else {
      pow2(z.clone(), Expr::Integer(n))
    }
  };
  // The absolute values together.
  let joined = (parts.len() > 1)
    .then(|| {
      let same = parts.iter().all(|(_, n)| *n == parts[0].1);
      let (inner, outer): (Vec<Expr>, i128) = if same {
        (parts.iter().map(|(z, _)| z.clone()).collect(), parts[0].1)
      } else {
        (parts.iter().map(|(z, n)| power(z, *n)).collect(), 1)
      };
      let mut all = rest.clone();
      all.push(power(&call1("Abs", times(inner)), outer));
      evaluated(all)
    })
    .flatten();
  // The squares as products, those of a product factor by factor.
  let mut written = rest;
  let mut squares = false;
  for (z, n) in &parts {
    if *n == 2 {
      squares = true;
      for f in collect_multiplicative_factors(z) {
        written.push(f.clone());
        written.push(call1("Conjugate", f));
      }
    } else {
      written.push(power(&call1("Abs", z.clone()), *n));
    }
  }
  let written = squares.then(|| evaluated(written)).flatten();
  let odd = parts.iter().any(|(_, n)| n % 2 == 1);
  let several = parts
    .iter()
    .any(|(z, _)| collect_multiplicative_factors(z).len() > 1);
  let mut best = (count, e.clone());
  let mut offer = |candidate: Option<Expr>, at_tie: bool| {
    if let Some(candidate) = candidate {
      let size = wl_simplify_count(&candidate);
      if size < best.0 || at_tie && size == best.0 {
        best = (size, candidate);
      }
    }
  };
  offer(joined, false);
  offer(written, !odd && (parts.len() > 1 || several));
  best.1
}

/// Combine Abs quotients: Abs[a]/Abs[b] → Abs[a/b], Abs[a]*Abs[b] → Abs[a*b]
/// Then expand the inner expression so e.g. Abs[1+x^3]/Abs[x] → Abs[x^(-1)+x^2]
fn simplify_abs_products(expr: &Expr) -> Expr {
  let factors = collect_multiplicative_factors(expr);
  if factors.len() < 2 {
    return expr.clone();
  }

  let mut abs_numerators: Vec<Expr> = Vec::new();
  let mut abs_denominators: Vec<Expr> = Vec::new();
  let mut other_factors: Vec<Expr> = Vec::new();

  for factor in &factors {
    match factor {
      // Abs[x] in the numerator
      Expr::FunctionCall { name, args } if name == "Abs" && args.len() == 1 => {
        abs_numerators.push(args[0].clone());
      }
      // Power[Abs[x], -1] i.e. 1/Abs[x]
      Expr::BinaryOp {
        op: BinaryOperator::Power,
        left,
        right,
      } if matches!(right.as_ref(), Expr::Integer(-1))
        || matches!(
          right.as_ref(),
          Expr::UnaryOp {
            op: UnaryOperator::Minus,
            operand
          } if matches!(operand.as_ref(), Expr::Integer(1))
        ) =>
      {
        if let Expr::FunctionCall { name, args } = left.as_ref() {
          if name == "Abs" && args.len() == 1 {
            abs_denominators.push(args[0].clone());
          } else {
            other_factors.push(factor.clone());
          }
        } else {
          other_factors.push(factor.clone());
        }
      }
      // FunctionCall Power[Abs[x], -1]
      Expr::FunctionCall { name, args }
        if name == "Power"
          && args.len() == 2
          && matches!(&args[1], Expr::Integer(-1)) =>
      {
        if let Expr::FunctionCall {
          name: inner_name,
          args: inner_args,
        } = &args[0]
        {
          if inner_name == "Abs" && inner_args.len() == 1 {
            abs_denominators.push(inner_args[0].clone());
          } else {
            other_factors.push(factor.clone());
          }
        } else {
          other_factors.push(factor.clone());
        }
      }
      _ => {
        other_factors.push(factor.clone());
      }
    }
  }

  // Only combine if we have at least 2 Abs factors (numerator + denominator)
  if abs_numerators.len() + abs_denominators.len() < 2 {
    return expr.clone();
  }

  // Build inner numerator
  let inner_num = if abs_numerators.is_empty() {
    Expr::Integer(1)
  } else {
    build_product(abs_numerators)
  };

  // Build inner expression: multiply numerators with Power[denominator, -1]
  let mut inner_parts = vec![inner_num];
  for d in abs_denominators {
    inner_parts.push(pow2(d, Expr::Integer(-1)));
  }
  let inner = build_product(inner_parts);

  // Expand the inner expression so (1+x^3)/x becomes x^(-1)+x^2
  let inner_expanded = expand_and_combine(&inner);

  let combined_abs = call1("Abs", inner_expanded);

  if other_factors.is_empty() {
    combined_abs
  } else {
    other_factors.push(combined_abs);
    let combined = build_product(other_factors);
    // (Beside another factor nothing is gained by it alone.)
    if wl_simplify_count(&combined) < wl_simplify_count(expr) {
      combined
    } else {
      expr.clone()
    }
  }
}

/// True when the expression still carries a division anywhere — a Divide
/// node or a Power with a negative (integer or rational) exponent.
fn contains_fractional_power(e: &Expr) -> bool {
  let neg_exp = |x: &Expr| -> bool {
    matches!(x, Expr::Integer(n) if *n < 0)
      || matches!(x, Expr::FunctionCall { name, args }
          if name == "Rational" && args.len() == 2
            && matches!(&args[0], Expr::Integer(n) if *n < 0))
  };
  match e {
    Expr::BinaryOp {
      op: BinaryOperator::Divide,
      ..
    } => true,
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      left,
      right,
    } => neg_exp(right) || contains_fractional_power(left),
    Expr::FunctionCall { name, args } if name == "Power" && args.len() == 2 => {
      neg_exp(&args[1]) || contains_fractional_power(&args[0])
    }
    Expr::BinaryOp { left, right, .. } => {
      contains_fractional_power(left) || contains_fractional_power(right)
    }
    Expr::UnaryOp { operand, .. } => contains_fractional_power(operand),
    Expr::FunctionCall { args, .. } | Expr::List(args) => {
      args.iter().any(contains_fractional_power)
    }
    _ => false,
  }
}

/// Count the complexity of an expression (leaf nodes + internal nodes).
/// Used as a metric for choosing the simplest form.
pub(crate) fn leaf_count(expr: &Expr) -> usize {
  match expr {
    Expr::Integer(_)
    | Expr::Real(_)
    | Expr::String(_)
    | Expr::Constant(_)
    | Expr::Identifier(_) => 1,
    Expr::BinaryOp { left, right, .. } => {
      1 + leaf_count(left) + leaf_count(right)
    }
    Expr::UnaryOp { operand, .. } => 1 + leaf_count(operand),
    Expr::FunctionCall { args, .. } => {
      1 + args.iter().map(leaf_count).sum::<usize>()
    }
    Expr::List(items) => items.iter().map(leaf_count).sum::<usize>().max(1),
    _ => 1,
  }
}

/// Like `leaf_count` but each integer contributes its decimal digit count.
/// wolframscript's default Simplify complexity penalizes large numbers, so
/// `Log[1048576]` is considered *more* complex than `20*Log[2]` even though it
/// has fewer nodes. Used to decide whether folding `c*Log[n]` → `Log[n^c]`
/// actually simplifies.
///
/// The count follows Wolfram's FullForm tree, not woxi's display tree:
/// Times/Plus chains count ONE head however the display nests them, `-x`
/// counts as `Times[-1, x]` (3 nodes), and `a - b` as
/// `Plus[a, Times[-1, b]]`. Counting display shapes literally rated
/// `-2*(-x + x^3)` (8) below `-2*x*(-1 + x^2)` (9) where Wolfram's
/// FullForm has them 9 and 8, so Simplify picked the wrong form
/// (differential fuzzer, seed 1785246333519574598).
fn complexity_digits(expr: &Expr) -> usize {
  fn digits(s: &str) -> usize {
    s.trim_start_matches('-').len().max(1)
  }
  fn is_number(e: &Expr) -> bool {
    matches!(e, Expr::Integer(_) | Expr::BigInteger(_) | Expr::Real(_))
  }
  /// Cost of `e` inside an enclosing Times' flat factor list (no
  /// additional Times head of its own).
  fn times_factor_cost(e: &Expr) -> usize {
    match e {
      Expr::FunctionCall { name, args } if name == "Times" => {
        args.iter().map(times_factor_cost).sum()
      }
      Expr::BinaryOp {
        op: BinaryOperator::Times,
        left,
        right,
      } => times_factor_cost(left) + times_factor_cost(right),
      Expr::UnaryOp {
        op: UnaryOperator::Minus,
        operand,
      } => {
        if is_number(operand) {
          // A negative literal factor: the sign folds into the number.
          complexity_digits(operand)
        } else {
          // The -1 joins the enclosing factor list as one extra leaf.
          1 + times_factor_cost(operand)
        }
      }
      other => complexity_digits(other),
    }
  }
  /// Cost of `e` inside an enclosing Plus' flat term list. `negated`
  /// accounts for a leading minus from `a - b` / `-x` display forms.
  fn plus_term_cost(e: &Expr, negated: bool) -> usize {
    match e {
      Expr::FunctionCall { name, args } if name == "Plus" && !negated => {
        args.iter().map(|t| plus_term_cost(t, false)).sum()
      }
      Expr::BinaryOp {
        op: BinaryOperator::Plus,
        left,
        right,
      } if !negated => {
        plus_term_cost(left, false) + plus_term_cost(right, false)
      }
      Expr::BinaryOp {
        op: BinaryOperator::Minus,
        left,
        right,
      } if !negated => {
        plus_term_cost(left, false) + plus_term_cost(right, true)
      }
      Expr::UnaryOp {
        op: UnaryOperator::Minus,
        operand,
      } => plus_term_cost(operand, !negated),
      _ if !negated => complexity_digits(e),
      _ if is_number(e) => complexity_digits(e),
      // A negated product keeps its Times head; the -1 is one more leaf.
      Expr::FunctionCall { name, .. } if name == "Times" => {
        1 + complexity_digits(e)
      }
      Expr::BinaryOp {
        op: BinaryOperator::Times,
        ..
      } => 1 + complexity_digits(e),
      // Anything else gains the full Times[-1, …] wrapper.
      _ => 2 + complexity_digits(e),
    }
  }
  match expr {
    Expr::Integer(n) => digits(&n.to_string()),
    Expr::BigInteger(n) => digits(&n.to_string()),
    Expr::Real(_)
    | Expr::String(_)
    | Expr::Constant(_)
    | Expr::Identifier(_) => 1,
    Expr::FunctionCall { name, args } if name == "Times" => {
      1 + args.iter().map(times_factor_cost).sum::<usize>()
    }
    Expr::BinaryOp {
      op: BinaryOperator::Times,
      left,
      right,
    } => 1 + times_factor_cost(left) + times_factor_cost(right),
    Expr::FunctionCall { name, args } if name == "Plus" => {
      1 + args.iter().map(|t| plus_term_cost(t, false)).sum::<usize>()
    }
    Expr::BinaryOp {
      op: BinaryOperator::Plus,
      left,
      right,
    } => 1 + plus_term_cost(left, false) + plus_term_cost(right, false),
    Expr::BinaryOp {
      op: BinaryOperator::Minus,
      left,
      right,
    } => 1 + plus_term_cost(left, false) + plus_term_cost(right, true),
    Expr::UnaryOp {
      op: UnaryOperator::Minus,
      operand,
    } => {
      if is_number(operand) {
        complexity_digits(operand)
      } else {
        // Times[-1, …]: a Times head, the -1 leaf, and the operand's
        // factors flattened into that head.
        2 + times_factor_cost(operand)
      }
    }
    Expr::BinaryOp { left, right, .. } => {
      1 + complexity_digits(left) + complexity_digits(right)
    }
    Expr::UnaryOp { operand, .. } => 1 + complexity_digits(operand),
    Expr::FunctionCall { args, .. } => {
      1 + args.iter().map(complexity_digits).sum::<usize>()
    }
    Expr::List(items) => {
      items.iter().map(complexity_digits).sum::<usize>().max(1)
    }
    _ => 1,
  }
}

/// Parse a summand of the form `c*Log[n]` with an integer coefficient `c` and a
/// positive integer base `n >= 2`, returning `(c, n)`. Symbolic/rational bases
/// and non-integer coefficients are not recognized (they are left un-merged).
fn parse_log_term(term: &Expr) -> Option<(i64, BigInt)> {
  let as_log = |e: &Expr| -> Option<BigInt> {
    if let Expr::FunctionCall { name, args } = e
      && name == "Log"
      && args.len() == 1
    {
      return match &args[0] {
        Expr::Integer(n) if *n >= 2 => Some(BigInt::from(*n)),
        Expr::BigInteger(n) if *n >= BigInt::from(2) => Some(n.clone()),
        _ => None,
      };
    }
    None
  };
  if let Some(n) = as_log(term) {
    return Some((1, n));
  }
  if let Expr::UnaryOp {
    op: UnaryOperator::Minus,
    operand,
  } = term
    && let Some((c, n)) = parse_log_term(operand)
  {
    return Some((-c, n));
  }
  let int_of = |e: &Expr| -> Option<i64> {
    match e {
      Expr::Integer(v) => i64::try_from(*v).ok(),
      _ => None,
    }
  };
  // Times[c, Log[n]] (FunctionCall or BinaryOp form).
  if let Expr::FunctionCall { name, args } = term
    && name == "Times"
    && args.len() == 2
  {
    if let (Some(c), Some(n)) = (int_of(&args[0]), as_log(&args[1])) {
      return Some((c, n));
    }
    if let (Some(n), Some(c)) = (as_log(&args[0]), int_of(&args[1])) {
      return Some((c, n));
    }
  }
  if let Expr::BinaryOp {
    op: BinaryOperator::Times,
    left,
    right,
  } = term
  {
    if let (Some(c), Some(n)) = (int_of(left), as_log(right)) {
      return Some((c, n));
    }
    if let (Some(n), Some(c)) = (as_log(left), int_of(right)) {
      return Some((c, n));
    }
  }
  None
}

/// wolframscript's default Simplify merges integer-base logs in a sum into a
/// single `Log`, choosing between the fully-merged form `Log[prod n_i^c_i]` and
/// the coefficient-GCD-factored form `g*Log[prod n_i^(c_i/g)]` — whichever (with
/// the non-log terms) is simplest under the digit-aware complexity measure.
/// E.g. `2 Log[2]` → `Log[4]`, `Log[2]+Log[3]` → `Log[6]`,
/// `20 Log[2]+20 Log[3]` → `20 Log[6]`, `5 Log[2]-Log[6]` → `Log[16/3]`.
/// Returns `None` when no merge beats the original (or the base cannot exceed
/// a sanity bound on the coefficient magnitude).
fn try_merge_logs(expr: &Expr) -> Option<Expr> {
  use num_traits::One;

  // Flatten the additive structure (both FunctionCall and BinaryOp forms),
  // and distribute an integer coefficient over a parenthesized sum of logs so
  // that e.g. a `2*(Log[2]+Log[3])` produced by common-factor pulling is still
  // recognized.
  fn collect_addends(e: &Expr, out: &mut Vec<Expr>) {
    match e {
      Expr::FunctionCall { name, args } if name == "Plus" => {
        for a in args {
          collect_addends(a, out);
        }
      }
      Expr::BinaryOp {
        op: BinaryOperator::Plus,
        left,
        right,
      } => {
        collect_addends(left, out);
        collect_addends(right, out);
      }
      Expr::BinaryOp {
        op: BinaryOperator::Minus,
        left,
        right,
      } => {
        collect_addends(left, out);
        out.push(neg1((**right).clone()));
      }
      _ => out.push(e.clone()),
    }
  }
  // Distribute `Times[c, (sum)]` into the addends so the pieces can be parsed.
  fn distribute(e: &Expr) -> Option<Vec<Expr>> {
    let (coeff, inner) = match e {
      Expr::FunctionCall { name, args }
        if name == "Times" && args.len() == 2 =>
      {
        match (&args[0], &args[1]) {
          (Expr::Integer(c), inner) => (*c, inner),
          (inner, Expr::Integer(c)) => (*c, inner),
          _ => return None,
        }
      }
      Expr::BinaryOp {
        op: BinaryOperator::Times,
        left,
        right,
      } => match (left.as_ref(), right.as_ref()) {
        (Expr::Integer(c), inner) => (*c, inner),
        (inner, Expr::Integer(c)) => (*c, inner),
        _ => return None,
      },
      _ => return None,
    };
    let mut pieces = Vec::new();
    collect_addends(inner, &mut pieces);
    if pieces.len() < 2 {
      return None;
    }
    Some(
      pieces
        .into_iter()
        .map(|p| times(vec![Expr::Integer(coeff), p]))
        .collect(),
    )
  }

  let mut addends: Vec<Expr> = Vec::new();
  collect_addends(expr, &mut addends);
  let mut logs: Vec<(i64, BigInt)> = Vec::new();
  let mut rest: Vec<Expr> = Vec::new();
  for a in &addends {
    if let Some(t) = parse_log_term(a) {
      logs.push(t);
    } else if let Some(pieces) = distribute(a) {
      // A distributed `c*(…)`: parse each piece, spilling non-logs to `rest`.
      for p in pieces {
        match parse_log_term(&p) {
          Some(t) => logs.push(t),
          None => rest.push(p),
        }
      }
    } else {
      rest.push(a.clone());
    }
  }
  if logs.is_empty() {
    return None;
  }
  // A lone `Log[n]` (coefficient ±1) has nothing to fold.
  if logs.len() == 1 && logs[0].0.abs() == 1 {
    return None;
  }
  // Guard against pathological exponents (Log[n^huge]).
  if logs.iter().any(|(c, _)| c.unsigned_abs() > 10_000) {
    return None;
  }

  // Build `Log[prod n_i^c_i]` for a set of (coeff, base) pairs.
  let build_log = |terms: &[(i64, BigInt)]| -> Expr {
    let mut num = BigInt::one();
    let mut den = BigInt::one();
    for (c, n) in terms {
      if *c >= 0 {
        num *= n.pow(*c as u32);
      } else {
        den *= n.pow((-c) as u32);
      }
    }
    let (num, den) = rat_reduce_bigint(&num, &den);
    let q = if den.is_one() {
      bigint_to_expr(num)
    } else {
      call("Rational", vec![bigint_to_expr(num), bigint_to_expr(den)])
    };
    call1("Log", q)
  };

  // Candidate merged-log forms: fully merged, and (for >= 2 terms) the
  // coefficient-GCD-factored form.
  let mut candidate_logs: Vec<Expr> = vec![build_log(&logs)];
  if logs.len() >= 2 {
    let g = logs
      .iter()
      .map(|(c, _)| c.unsigned_abs())
      .fold(0u64, crate::functions::math_ast::gcd_u64);
    if g > 1 {
      let reduced: Vec<(i64, BigInt)> = logs
        .iter()
        .map(|(c, n)| (c / g as i64, n.clone()))
        .collect();
      candidate_logs
        .push(times(vec![Expr::Integer(g as i128), build_log(&reduced)]));
    }
  }

  let orig_complexity = complexity_digits(expr);
  let mut best: Option<(usize, Expr)> = None;
  for cand_log in candidate_logs {
    let mut terms = rest.clone();
    terms.push(cand_log);
    let cand = if terms.len() == 1 {
      terms.pop().unwrap()
    } else {
      plus(terms)
    };
    let cand = crate::evaluator::evaluate_expr_to_expr(&cand).unwrap_or(cand);
    let c = complexity_digits(&cand);
    // `<=` so a tie with the original still folds (matching wolframscript);
    // ties between candidates keep the first (fully-merged) one.
    if c <= orig_complexity && best.as_ref().is_none_or(|(bc, _)| c < *bc) {
      best = Some((c, cand));
    }
  }
  best.map(|(_, e)| e)
}

/// Factor out common symbolic factors from additive terms.
/// e.g., `2*a^2 - 2*a^2*Sin[theta]` → `2*a^2*(1 - Sin[theta])`
fn factor_common_symbolic(_expr: &Expr, terms: &[Expr]) -> Option<Expr> {
  if terms.len() < 2 {
    return None;
  }

  // For each term, get the set of multiplicative factor strings
  let term_factor_sets: Vec<Vec<(String, Expr)>> = terms
    .iter()
    .map(|t| {
      let factors = collect_multiplicative_factors(t);
      // Flatten negation but track it
      let mut result: Vec<(String, Expr)> = Vec::new();
      for f in &factors {
        match f {
          Expr::UnaryOp {
            op: UnaryOperator::Minus,
            operand,
          } => {
            let inner = collect_multiplicative_factors(operand);
            result.push(("-1".to_string(), Expr::Integer(-1)));
            for i in &inner {
              result.push((expr_to_string(i), i.clone()));
            }
          }
          _ => result.push((expr_to_string(f), f.clone())),
        }
      }
      result
    })
    .collect();

  // Find factors common to ALL terms (by string comparison)
  // Exclude integer factors (handled by factor_terms_numeric already)
  let first_factors: Vec<(String, Expr)> = term_factor_sets[0]
    .iter()
    .filter(|(s, _)| {
      // Skip pure integers and -1
      s != "-1" && s.parse::<i128>().is_err()
    })
    .cloned()
    .collect();

  let mut common_factors: Vec<(String, Expr)> = Vec::new();
  for (s, e) in &first_factors {
    if term_factor_sets[1..]
      .iter()
      .all(|tfs| tfs.iter().any(|(ts, _)| ts == s))
    {
      // Check for duplicates in common_factors
      if !common_factors.iter().any(|(cs, _)| cs == s) {
        common_factors.push((s.clone(), e.clone()));
      }
    }
  }

  if common_factors.is_empty() {
    return None;
  }

  // Remove common factors from each term
  let mut new_terms: Vec<Expr> = Vec::new();
  for tfs in &term_factor_sets {
    let mut remaining: Vec<Expr> = Vec::new();
    let mut used: Vec<bool> = vec![false; common_factors.len()];

    for (s, e) in tfs {
      let mut is_common = false;
      for (ci, (cs, _)) in common_factors.iter().enumerate() {
        if !used[ci] && s == cs {
          used[ci] = true;
          is_common = true;
          break;
        }
      }
      if !is_common {
        remaining.push(e.clone());
      }
    }

    if remaining.is_empty() {
      new_terms.push(Expr::Integer(1));
    } else if remaining.len() == 1 {
      new_terms.push(remaining.remove(0));
    } else {
      new_terms.push(build_product(remaining));
    }
  }

  // Build result: common_factor * (sum of new_terms)
  let common_expr = if common_factors.len() == 1 {
    common_factors[0].1.clone()
  } else {
    build_product(common_factors.into_iter().map(|(_, e)| e).collect())
  };

  let sum = expand_and_combine(&build_sum(new_terms));

  // Also try to factor numeric GCD from the inner sum
  let inner = if let Ok(factored) =
    crate::functions::polynomial_ast::factor_terms_ast(std::slice::from_ref(
      &sum,
    )) {
    factored
  } else {
    sum
  };

  // Build result with proper ordering: numeric_coeff * symbolic_factors * (inner_sum)
  // Extract numeric factor from inner if present
  let (num_factor, remainder) = match &inner {
    Expr::BinaryOp {
      op: BinaryOperator::Times,
      left,
      right,
    } if matches!(left.as_ref(), Expr::Integer(_)) => {
      (Some(*left.clone()), *right.clone())
    }
    Expr::UnaryOp {
      op: UnaryOperator::Minus,
      operand,
    } => {
      // -expr → factor of -1
      match operand.as_ref() {
        Expr::BinaryOp {
          op: BinaryOperator::Times,
          left,
          right,
        } if matches!(left.as_ref(), Expr::Integer(n) if *n > 0) => {
          if let Expr::Integer(n) = left.as_ref() {
            (Some(Expr::Integer(-n)), *right.clone())
          } else {
            (Some(Expr::Integer(-1)), *operand.clone())
          }
        }
        _ => (Some(Expr::Integer(-1)), *operand.clone()),
      }
    }
    _ => (None, inner),
  };

  // Check if we should negate the coefficient and inner sum to match canonical form.
  // Wolfram convention: the first symbolic (non-constant) term in the inner sum
  // should have a positive coefficient. If not, negate both.
  let (final_num, final_remainder) = {
    let inner_terms = collect_additive_terms(&remainder);
    // Find first non-constant term
    let first_symbolic =
      inner_terms.iter().find(|t| !matches!(t, Expr::Integer(_)));
    let should_negate = if let Some(sym_term) = first_symbolic {
      // Check if it has a negative leading coefficient
      matches!(
        sym_term,
        Expr::UnaryOp {
          op: UnaryOperator::Minus,
          ..
        }
      ) || matches!(sym_term, Expr::BinaryOp { op: BinaryOperator::Times, left, .. }
            if matches!(left.as_ref(), Expr::Integer(n) if *n < 0)
              || matches!(left.as_ref(), Expr::UnaryOp { op: UnaryOperator::Minus, .. }))
    } else {
      false
    };
    if should_negate {
      let negated_remainder = expand_and_combine(&negate_term(&remainder));
      let negated_num = num_factor.map_or(Expr::Integer(-1), |nf| match nf {
        Expr::Integer(n) => Expr::Integer(-n),
        _ => negate_term(&nf),
      });
      (Some(negated_num), negated_remainder)
    } else {
      (num_factor, remainder)
    }
  };

  let mut factors: Vec<Expr> = Vec::new();
  if let Some(nf) = final_num {
    factors.push(nf);
  }
  factors.push(common_expr);
  factors.push(final_remainder);

  Some(build_product(factors))
}

/// Factor out the minimum power of a common base from additive terms.
/// E.g. (1+s)^(-3/2) + (1+s)^(9/4) → (1+s)^(-3/2) * (1 + (1+s)^(15/4))
///
/// Works by:
/// 1. Decomposing each additive term into (coefficient, base, rational_exponent) triples
/// 2. Finding a base that appears in all terms with rational exponents
/// 3. Factoring out the minimum exponent
fn factor_common_power_base(terms: &[Expr]) -> Option<Expr> {
  if terms.len() < 2 {
    return None;
  }

  // For each term, extract the multiplicative factors and find power-like bases
  // A term like k*q*(1+s)^(-3/2)/(2*a^4) has factors: [k, q, (1+s)^(-3/2), Power[a^4,-1], Rational[1,2]]
  // We look for bases that appear as powers across all terms

  // Extract (coefficient_factors, base_string, rational_exponent) for each term
  struct PowerInfo {
    base_str: String,
    base: Expr,
    numer: i128,
    denom: i128,
  }

  fn extract_rational_exp(exp: &Expr) -> Option<(i128, i128)> {
    if let Some(pair) = crate::functions::math_ast::expr_to_rational(exp) {
      return Some(pair);
    }
    match exp {
      // Handle Times[-1, Rational[p, q]] → (-p, q)
      Expr::FunctionCall { name, args }
        if name == "Times"
          && args.len() == 2
          && matches!(&args[0], Expr::Integer(-1))
          && matches!(&args[1], Expr::FunctionCall { name: rn, args: ra }
            if rn == "Rational" && ra.len() == 2) =>
      {
        if let Expr::FunctionCall { args: ra, .. } = &args[1] {
          if let (Expr::Integer(n), Expr::Integer(d)) = (&ra[0], &ra[1]) {
            Some((-n, *d))
          } else {
            None
          }
        } else {
          None
        }
      }
      // Handle BinaryOp representations
      Expr::BinaryOp {
        op: BinaryOperator::Divide,
        left,
        right,
      } => {
        if let (Expr::Integer(n), Expr::Integer(d)) =
          (left.as_ref(), right.as_ref())
        {
          Some((*n, *d))
        } else {
          None
        }
      }
      Expr::UnaryOp {
        op: UnaryOperator::Minus,
        operand,
      } => extract_rational_exp(operand).map(|(n, d)| (-n, d)),
      _ => None,
    }
  }

  // For each term, collect multiplicative factors and extract power bases
  fn get_power_bases(factors: &[Expr]) -> Vec<PowerInfo> {
    let mut result = Vec::new();
    for f in factors {
      let (base, exp) = extract_base_and_exp(f);
      // Skip atoms — we only want compound bases like (1+s)
      if matches!(
        &base,
        Expr::Integer(_) | Expr::Constant(_) | Expr::Identifier(_)
      ) {
        continue;
      }
      if let Some((n, d)) = extract_rational_exp(&exp) {
        let bs = expr_to_string(&base);
        result.push(PowerInfo {
          base_str: bs,
          base,
          numer: n,
          denom: d,
        });
      }
    }
    result
  }

  let term_factors: Vec<Vec<Expr>> =
    terms.iter().map(collect_multiplicative_factors).collect();
  let term_powers: Vec<Vec<PowerInfo>> =
    term_factors.iter().map(|f| get_power_bases(f)).collect();

  // Find bases that appear in ALL terms
  if term_powers.is_empty() || term_powers[0].is_empty() {
    return None;
  }

  for candidate in &term_powers[0] {
    let bs = &candidate.base_str;
    // Check if this base appears in all other terms
    let in_all = term_powers[1..]
      .iter()
      .all(|tp| tp.iter().any(|p| &p.base_str == bs));
    if !in_all {
      continue;
    }

    // Find the minimum exponent across all terms
    let mut min_n = candidate.numer;
    let mut min_d = candidate.denom;
    for tp in &term_powers[1..] {
      for p in tp {
        if &p.base_str == bs {
          // Compare p.numer/p.denom with min_n/min_d
          if p.numer * min_d < min_n * p.denom {
            min_n = p.numer;
            min_d = p.denom;
          }
          break;
        }
      }
    }

    // Factor out base^(min_n/min_d) from each term
    let mut new_terms = Vec::new();
    for (i, _term) in terms.iter().enumerate() {
      // Find the exponent of this base in this term
      let pi = term_powers[i].iter().find(|p| &p.base_str == bs).unwrap();
      // Subtract min exponent: new_exp = pi.exp - min_exp
      let diff_n = pi.numer * min_d - min_n * pi.denom;
      let diff_d = pi.denom * min_d;
      // Simplify the fraction
      let (sn, sd) = rat_reduce(diff_n, diff_d);

      // Remove the old power factor and replace with the new exponent
      let factors = &term_factors[i];
      let mut new_factors: Vec<Expr> = Vec::new();
      let mut replaced = false;
      for f in factors {
        let (fb, _fe) = extract_base_and_exp(f);
        if !replaced && expr_to_string(&fb) == *bs {
          replaced = true;
          if sn == 0 {
            // base^0 = 1, skip it
          } else if sn == 1 && sd == 1 {
            new_factors.push(candidate.base.clone());
          } else if sd == 1 {
            new_factors.push(pow2(candidate.base.clone(), Expr::Integer(sn)));
          } else {
            new_factors
              .push(pow2(candidate.base.clone(), make_rational(sn, sd)));
          }
        } else {
          new_factors.push(f.clone());
        }
      }
      if new_factors.is_empty() {
        new_terms.push(Expr::Integer(1));
      } else if new_factors.len() == 1 {
        new_terms.push(new_factors.remove(0));
      } else {
        new_terms.push(build_product(new_factors));
      }
    }

    // Build: base^(min_exp) * (sum of new_terms)
    let min_power = if min_n == 1 && min_d == 1 {
      candidate.base.clone()
    } else if min_d == 1 {
      pow2(candidate.base.clone(), Expr::Integer(min_n))
    } else {
      pow2(candidate.base.clone(), make_rational(min_n, min_d))
    };
    let inner_sum = build_sum(new_terms);
    // Evaluate the inner sum to simplify
    let simplified_sum =
      if let Ok(s) = crate::evaluator::evaluate_expr_to_expr(&inner_sum) {
        s
      } else {
        inner_sum
      };
    let result = build_product(vec![min_power, simplified_sum]);
    // Evaluate to get canonical form
    if let Ok(r) = crate::evaluator::evaluate_expr_to_expr(&result) {
      return Some(r);
    }
    return Some(result);
  }

  None
}

// ─── Trig Polynomial Simplification ──────────────────────────────

/// Parse a term as coeff * Sin[arg]^a * Cos[arg]^b.
/// Returns (coeff, sin_power, cos_power, arg) or None.
fn parse_trig_monomial(term: &Expr) -> Option<(i128, i128, i128, Expr)> {
  let mut coeff: i128 = 1;
  let mut sin_pow: i128 = 0;
  let mut cos_pow: i128 = 0;
  let mut trig_arg: Option<Expr> = None;

  let (is_neg, inner) = match term {
    Expr::UnaryOp {
      op: UnaryOperator::Minus,
      operand,
    } => (true, operand.as_ref()),
    _ => (false, term),
  };
  if is_neg {
    coeff = -1;
  }

  let factors = super::expand::collect_multiplicative_factors(inner);

  for factor in &factors {
    if let Expr::Integer(n) = factor {
      coeff *= n;
    } else {
      let (base, exp) = super::expand::extract_base_and_exp(factor);
      let exp_val = match &exp {
        Expr::Integer(n) => *n,
        _ => return None,
      };
      match &base {
        Expr::FunctionCall { name, args }
          if args.len() == 1 && (name == "Sin" || name == "Cos") =>
        {
          if let Some(ref existing) = trig_arg {
            if expr_to_string(&args[0]) != expr_to_string(existing) {
              return None;
            }
          } else {
            trig_arg = Some(args[0].clone());
          }
          if name == "Sin" {
            sin_pow += exp_val;
          } else {
            cos_pow += exp_val;
          }
        }
        _ => return None,
      }
    }
  }

  let arg = trig_arg?;
  Some((coeff, sin_pow, cos_pow, arg))
}

/// The single-argument trig/hyperbolic function heads, used to reject terms
/// that carry trig factors other than a lone first-power cosine.
const SINGLE_ARG_TRIG_HEADS: [&str; 12] = [
  "Sin", "Cos", "Tan", "Cot", "Sec", "Csc", "Sinh", "Cosh", "Tanh", "Coth",
  "Sech", "Csch",
];

/// True if `expr` contains any single-argument trig/hyperbolic call.
fn contains_trig(expr: &Expr) -> bool {
  match expr {
    Expr::FunctionCall { name, args } => {
      (args.len() == 1 && SINGLE_ARG_TRIG_HEADS.contains(&name.as_str()))
        || args.iter().any(contains_trig)
    }
    Expr::BinaryOp { left, right, .. } => {
      contains_trig(left) || contains_trig(right)
    }
    Expr::UnaryOp { operand, .. } => contains_trig(operand),
    Expr::List(items) => items.iter().any(contains_trig),
    _ => false,
  }
}

/// Parse a term of the form `coeff * Cos[arg]` — a cosine to the first power
/// with no other trig factors — into `(coeff, arg)`. Returns None when the term
/// carries a sine, a higher cosine power, or more than one cosine.
fn match_cos_linear_term(term: &Expr, cosine: &str) -> Option<(Expr, Expr)> {
  let (neg, inner) = match term {
    Expr::UnaryOp {
      op: UnaryOperator::Minus,
      operand,
    } => (true, operand.as_ref()),
    _ => (false, term),
  };
  let factors = super::expand::collect_multiplicative_factors(inner);
  let mut cos_arg: Option<Expr> = None;
  let mut coeff_factors: Vec<Expr> = Vec::new();
  for factor in &factors {
    let (base, exp) = super::expand::extract_base_and_exp(factor);
    if let Expr::FunctionCall { name, args } = &base
      && args.len() == 1
      && SINGLE_ARG_TRIG_HEADS.contains(&name.as_str())
    {
      // Only a single first-power cosine is admissible; anything else
      // (a sine, a cosine power, a second cosine) disqualifies the term.
      if name != cosine || !matches!(exp, Expr::Integer(1)) || cos_arg.is_some()
      {
        return None;
      }
      cos_arg = Some(args[0].clone());
    } else {
      coeff_factors.push(factor.clone());
    }
  }
  let arg = cos_arg?;
  let mut coeff = coeff_factors
    .into_iter()
    .reduce(times2)
    .unwrap_or(Expr::Integer(1));
  if neg {
    coeff = neg1(coeff);
  }
  Some((simplify_expr_inner(&coeff), arg))
}

/// Converse power-reduction: recognize `α + γ·Cos[w]` where `α == -γ` (giving
/// `α(1 - Cos[w]) = 2α·Sin[w/2]^2`) or `α == γ` (giving
/// `α(1 + Cos[w]) = 2α·Cos[w/2]^2`). Matches for any expression `α` and angle
/// `w`, so `(1 - Cos[2 x])/2 → Sin[x]^2` and `a (1 + Cos[2 x])/2 → a Cos[x]^2`.
fn try_cos_power_reduction(expr: &Expr) -> Option<Expr> {
  // Expanding is costly for large products; without a cosine there is
  // nothing to reduce.
  fn has_cos(e: &Expr) -> bool {
    match e {
      Expr::FunctionCall { name, args } => {
        (matches!(name.as_str(), "Cos" | "Cosh") && args.len() == 1)
          || args.iter().any(has_cos)
      }
      Expr::BinaryOp { left, right, .. } => has_cos(left) || has_cos(right),
      Expr::UnaryOp { operand, .. } => has_cos(operand),
      Expr::List(items) => items.iter().any(has_cos),
      _ => false,
    }
  }
  if !has_cos(expr) {
    return None;
  }
  let expanded = expand_and_combine(expr);
  let terms = collect_additive_terms(&expanded);
  if terms.len() < 2 {
    return None;
  }
  let hyperbolic = crate::functions::dsolve_tools::mentions_head(expr, "Cosh");
  let cosine = if hyperbolic { "Cosh" } else { "Cos" };
  let mut cos_coeff: Option<Expr> = None;
  let mut cos_arg: Option<Expr> = None;
  let mut const_terms: Vec<Expr> = Vec::new();
  for term in &terms {
    if let Some((coeff, arg)) = match_cos_linear_term(term, cosine) {
      if cos_arg.is_some() {
        return None; // more than one cosine term
      }
      cos_coeff = Some(coeff);
      cos_arg = Some(arg);
    } else {
      if contains_trig(term) {
        return None; // a non-cosine trig term breaks the α + γ·Cos shape
      }
      const_terms.push(term.clone());
    }
  }
  let arg = cos_arg?;
  let gamma = cos_coeff?;
  if const_terms.is_empty() {
    return None;
  }
  let alpha =
    simplify_expr_inner(&const_terms.into_iter().reduce(plus2).unwrap());
  if matches!(alpha, Expr::Integer(0)) {
    return None;
  }
  let vanishes = |e: Expr| {
    matches!(
      crate::evaluator::evaluate_expr_to_expr(&call1("Expand", e)),
      Ok(Expr::Integer(0))
    )
  };
  let is_sin = if vanishes(plus2(alpha.clone(), gamma.clone())) {
    true
  } else if vanishes(minus2(alpha.clone(), gamma)) {
    false
  } else {
    return None;
  };
  let half_arg = simplify_expr_inner(&div2(arg, Expr::Integer(2)));
  let two = if hyperbolic && is_sin { -2 } else { 2 };
  let two_alpha = simplify_expr_inner(&times2(Expr::Integer(two), alpha));
  let head = match (is_sin, hyperbolic) {
    (true, false) => "Sin",
    (false, false) => "Cos",
    (true, true) => "Sinh",
    (false, true) => "Cosh",
  };
  let squared = pow2(call1(head, half_arg), Expr::Integer(2));
  Some(simplify_product(&two_alpha, &squared))
}

/// A polynomial in `Sin` and `Cos` of a few arguments, reduced with
/// `Sin[a]^2 + Cos[a]^2 == 1`: for every argument either the even powers of
/// `Sin[a]` become powers of `1 - Cos[a]^2` or the other way round, and the
/// smallest expanded or factored result of all those choices is returned
/// when it is smaller than `expr`.
/// `Cos[u]^4 Cos[v]^2 + 2 Cos[u]^2 Cos[v]^2 Sin[u]^2 + Cos[v]^2 Sin[u]^4 +
/// Sin[v]^2` is `1`.
fn try_pythagorean_reduction(expr: &Expr) -> Option<Expr> {
  // The arguments, with whether they are those of hyperbolic functions.
  fn trig_args(e: &Expr, out: &mut Vec<(String, bool)>) {
    match e {
      Expr::FunctionCall { name, args }
        if matches!(name.as_str(), "Sin" | "Cos" | "Sinh" | "Cosh")
          && args.len() == 1 =>
      {
        let entry = (expr_to_string(&args[0]), name.ends_with('h'));
        if !out.contains(&entry) {
          out.push(entry);
        }
      }
      Expr::FunctionCall { args, .. } | Expr::List(args) => {
        args.iter().for_each(|a| trig_args(a, out));
      }
      Expr::BinaryOp { left, right, .. } => {
        trig_args(left, out);
        trig_args(right, out);
      }
      Expr::UnaryOp { operand, .. } => trig_args(operand, out),
      _ => {}
    }
  }
  /// Replace `head[arg]^n` (n ≥ 2) by `head[arg]^(n mod 2) c^(n/2)`, `c`
  /// being `head[arg]^2` in terms of `other[arg]`.
  fn substitute(e: &Expr, head: &str, other: &str, arg: &str) -> Expr {
    let power = match e {
      Expr::BinaryOp {
        op: BinaryOperator::Power,
        left,
        right,
      } => Some((left.as_ref(), right.as_ref())),
      Expr::FunctionCall { name, args }
        if name == "Power" && args.len() == 2 =>
      {
        Some((&args[0], &args[1]))
      }
      _ => None,
    };
    if let Some((base, Expr::Integer(n))) = power
      && *n >= 2
      && let Expr::FunctionCall { name, args } = base
      && name == head
      && args.len() == 1
      && expr_to_string(&args[0]) == arg
    {
      let square = pow2(call1(other, args[0].clone()), Expr::Integer(2));
      let complement = match head {
        "Cosh" => plus2(Expr::Integer(1), square),
        "Sinh" => minus2(square, Expr::Integer(1)),
        _ => minus2(Expr::Integer(1), square),
      };
      let mut factors = vec![pow2(complement, Expr::Integer(n / 2))];
      if n % 2 == 1 {
        factors.push(base.clone());
      }
      return times(factors);
    }
    match e {
      Expr::FunctionCall { name, args } => call(
        name,
        args
          .iter()
          .map(|a| substitute(a, head, other, arg))
          .collect(),
      ),
      Expr::List(items) => Expr::List(
        items
          .iter()
          .map(|a| substitute(a, head, other, arg))
          .collect::<Vec<_>>()
          .into(),
      ),
      Expr::BinaryOp { op, left, right } => binop(
        *op,
        substitute(left, head, other, arg),
        substitute(right, head, other, arg),
      ),
      Expr::UnaryOp { op, operand } => Expr::UnaryOp {
        op: *op,
        operand: Box::new(substitute(operand, head, other, arg)),
      },
      _ => e.clone(),
    }
  }
  let mut args = Vec::new();
  trig_args(expr, &mut args);
  // One argument is the single-angle simplifier's job.
  if !(2..=3).contains(&args.len()) {
    return None;
  }
  let expanded = expand_and_combine(expr);
  let mut best: Option<Expr> = None;
  let mut best_c = leaf_count(expr);
  for choice in 0..(1u32 << args.len()) {
    let mut e = expanded.clone();
    for (i, (key, hyperbolic)) in args.iter().enumerate() {
      let (head, other) = match (choice & (1 << i) == 0, *hyperbolic) {
        (true, false) => ("Sin", "Cos"),
        (false, false) => ("Cos", "Sin"),
        (true, true) => ("Sinh", "Cosh"),
        (false, true) => ("Cosh", "Sinh"),
      };
      e = substitute(&e, head, other, key);
    }
    let reduced =
      expand_and_combine(&crate::evaluator::evaluate_expr_to_expr(&e).ok()?);
    let factored = crate::evaluator::evaluate_function_call_ast(
      "Factor",
      std::slice::from_ref(&reduced),
    )
    .unwrap_or_else(|_| reduced.clone());
    for candidate in [reduced, factored] {
      let c = leaf_count(&candidate);
      if c < best_c {
        best_c = c;
        best = Some(candidate);
      }
    }
  }
  best
}

/// Try to simplify a sum of trig monomials by:
/// 1. Factoring out common Sin/Cos powers
/// 2. Substituting Sin²=1-Cos² to get a polynomial in Cos
/// 3. Applying TrigReduce for power reduction to multiple-angle form
/// 4. Factoring the result
fn try_trig_polynomial_simplify(expr: &Expr) -> Option<Expr> {
  let terms = collect_additive_terms(expr);
  if terms.len() < 2 {
    return None;
  }

  let mut trig_arg: Option<Expr> = None;
  let mut parsed: Vec<(i128, i128, i128)> = Vec::new();

  for term in &terms {
    let (c, sp, cp, a) = parse_trig_monomial(term)?;
    if let Some(ref existing) = trig_arg {
      if expr_to_string(&a) != expr_to_string(existing) {
        // Different harmonics can combine after canonical power reduction,
        // exposing the same converse cosine identity used for a single sum.
        let reduced = crate::functions::math_ast::trig_reduce_ast(
          std::slice::from_ref(expr),
        )
        .ok()?;
        let reduced = expand_and_combine(&reduced);
        let reduced = crate::evaluator::evaluate_expr_to_expr(&reduced).ok()?;
        return try_cos_power_reduction(&reduced);
      }
    } else {
      trig_arg = Some(a);
    }
    parsed.push((c, sp, cp));
  }

  let trig_arg = trig_arg?;
  if parsed.len() < 2 {
    return None;
  }

  let min_sin = parsed.iter().map(|t| t.1).min()?;
  let min_cos = parsed.iter().map(|t| t.2).min()?;

  // Reduce powers by factoring out common base
  let inner: Vec<(i128, i128, i128)> = parsed
    .iter()
    .map(|&(c, s, cp)| (c, s - min_sin, cp - min_cos))
    .collect();

  // Need some remaining sin powers to substitute (otherwise nothing to do)
  let has_sin = inner.iter().any(|t| t.1 > 0);
  let has_cos = inner.iter().any(|t| t.2 > 0);
  if !has_sin && !has_cos {
    return None;
  }

  let cos_expr = call1("Cos", trig_arg.clone());
  let sin_expr = call1("Sin", trig_arg.clone());

  let mut best: Option<Expr> = None;
  let mut best_lc = leaf_count(expr);

  // Try substituting Sin²=1-Cos² if all remaining sin powers are even
  let all_sin_even = inner.iter().all(|t| t.1 % 2 == 0);
  if all_sin_even
    && has_sin
    && let Some(result) = try_trig_sub_and_reduce(
      &inner, &cos_expr, &sin_expr, true, min_sin, min_cos,
    )
  {
    let lc = leaf_count(&result);
    if lc < best_lc {
      best = Some(result);
      best_lc = lc;
    }
  }

  // Try substituting Cos²=1-Sin² if all remaining cos powers are even
  let all_cos_even = inner.iter().all(|t| t.2 % 2 == 0);
  if all_cos_even
    && has_cos
    && let Some(result) = try_trig_sub_and_reduce(
      &inner, &cos_expr, &sin_expr, false, min_sin, min_cos,
    )
  {
    let lc = leaf_count(&result);
    if lc < best_lc {
      best = Some(result);
      #[allow(unused_assignments)]
      {
        best_lc = lc;
      }
    }
  }

  best
}

/// Perform Pythagorean substitution and power reduction using integer arithmetic.
/// If `sub_sin`: substitute Sin²=1-Cos², producing polynomial in Cos.
/// If `!sub_sin`: substitute Cos²=1-Sin², producing polynomial in Sin.
fn try_trig_sub_and_reduce(
  inner: &[(i128, i128, i128)],
  cos_expr: &Expr,
  sin_expr: &Expr,
  sub_sin: bool,
  min_sin: i128,
  min_cos: i128,
) -> Option<Expr> {
  use std::collections::HashMap;

  // Step 1: Substitute sin²=1-cos² (or cos²=1-sin²) and build polynomial in kept trig function.
  // For each term: coeff * (1-kept²)^(sub_pow/2) * kept^keep_pow
  // = coeff * sum_{j=0}^{sub_pow/2} C(sub_pow/2, j) * (-1)^j * kept^(2j + keep_pow)
  let mut cos_poly: HashMap<i128, i128> = HashMap::new();

  for &(coeff, sin_pow, cos_pow) in inner {
    let (sub_half, keep_pow) = if sub_sin {
      (sin_pow / 2, cos_pow)
    } else {
      (cos_pow / 2, sin_pow)
    };

    for j in 0..=sub_half {
      let sign = if j % 2 == 0 { 1i128 } else { -1 };
      let binom_val = crate::functions::binomial_coeff(sub_half, j);
      let power = 2 * j + keep_pow;
      let contrib = coeff * sign * binom_val;
      *cos_poly.entry(power).or_insert(0) += contrib;
    }
  }

  // Remove zero coefficients
  cos_poly.retain(|_, v| *v != 0);

  if cos_poly.is_empty() {
    return None;
  }

  // Check all remaining powers are even (required for clean power reduction)
  let all_even = cos_poly.keys().all(|&p| p % 2 == 0);
  if !all_even {
    return None;
  }

  // Step 2: Apply power reduction formulas with integer arithmetic.
  // For even power n: trig^n = (1/2^n) * [C(n,n/2) + 2*sum_{k=0}^{n/2-1} C(n,k)*cos((n-2k)*arg)]
  // We use a common denominator: 2^max_power

  let max_power = *cos_poly.keys().max()?;
  if max_power == 0 {
    // Just a constant — no trig reduction needed
    let c = *cos_poly.get(&0)?;
    // Build result with outer factors
    return build_outer_result(
      c,
      1,
      &HashMap::new(),
      cos_expr,
      sin_expr,
      min_sin,
      min_cos,
    );
  }

  let common_denom = 1i128.checked_shl(max_power as u32)?;

  // Accumulate: multi_angle → integer_numerator (with common_denom)
  let mut angle_coeffs: HashMap<i128, i128> = HashMap::new(); // angle_multiplier → numerator

  for (&power, &coeff) in &cos_poly {
    if power == 0 {
      // Constant term: coeff * common_denom
      *angle_coeffs.entry(0).or_insert(0) += coeff * common_denom;
    } else {
      // power is even, apply reduction formula
      let n = power;
      let half_n = n / 2;
      let this_denom = 1i128.checked_shl(n as u32)?;
      let scale = common_denom / this_denom;

      // Constant contribution: C(n, n/2) * scale
      let const_binom = crate::functions::binomial_coeff(n, half_n);
      *angle_coeffs.entry(0).or_insert(0) += coeff * const_binom * scale;

      // Cos[(n-2k)*arg] contributions. An even power of Sin reduces to
      // cosines too, with alternating signs: Sin[x]^2 = (1 - Cos[2 x])/2.
      for k in 0..half_n {
        let angle_mult = n - 2 * k;
        let binom_val = crate::functions::binomial_coeff(n, k);
        let sign = if !sub_sin && (half_n - k) % 2 == 1 {
          -1
        } else {
          1
        };
        *angle_coeffs.entry(angle_mult).or_insert(0) +=
          sign * coeff * 2 * binom_val * scale;
      }
    }
  }

  // Remove zero coefficients
  angle_coeffs.retain(|_, v| *v != 0);
  if angle_coeffs.is_empty() {
    return None;
  }

  // Step 3: Simplify - find GCD of all numerators and denominator
  let mut g = common_denom;
  for &v in angle_coeffs.values() {
    g = gcd_i128(g, v);
  }
  let final_denom = common_denom / g;

  // Divide all numerators by g
  let simplified_coeffs: HashMap<i128, i128> =
    angle_coeffs.iter().map(|(&k, &v)| (k, v / g)).collect();

  // Factor out GCD of all simplified numerators
  let mut num_gcd = 0i128;
  for &v in simplified_coeffs.values() {
    num_gcd = gcd_i128(num_gcd, v);
  }
  if num_gcd == 0 {
    return None;
  }

  let factored_coeffs: HashMap<i128, i128> = simplified_coeffs
    .iter()
    .map(|(&k, &v)| (k, v / num_gcd))
    .collect();

  build_outer_result(
    num_gcd,
    final_denom,
    &factored_coeffs,
    cos_expr,
    sin_expr,
    min_sin,
    min_cos,
  )
}

/// Build the final result expression from the factored trig polynomial.
fn build_outer_result(
  num_factor: i128,
  denom: i128,
  angle_coeffs: &std::collections::HashMap<i128, i128>,
  cos_expr: &Expr,
  sin_expr: &Expr,
  min_sin: i128,
  min_cos: i128,
) -> Option<Expr> {
  // Extract the trig argument from cos_expr
  let trig_arg = match cos_expr {
    Expr::FunctionCall { args, .. } if !args.is_empty() => &args[0],
    _ => return None,
  };

  // Even powers of either function reduce to cosines of multiple angles.
  let multi_angle_fn = "Cos";

  // Build the inner sum: sum of angle_coeff * Cos/Sin[mult*arg]
  let mut sum_terms: Vec<Expr> = Vec::new();

  // Sort angles for deterministic output (constant first, then ascending)
  let mut angles: Vec<i128> = angle_coeffs.keys().copied().collect();
  angles.sort_unstable();

  for &angle_mult in &angles {
    let coeff = angle_coeffs[&angle_mult];
    if coeff == 0 {
      continue;
    }

    if angle_mult == 0 {
      // Constant term
      sum_terms.push(Expr::Integer(coeff));
    } else {
      // Build Cos[mult*arg] or Sin[mult*arg]
      let angle_arg = if angle_mult == 1 {
        trig_arg.clone()
      } else {
        times2(Expr::Integer(angle_mult), trig_arg.clone())
      };
      let trig_call = call1(multi_angle_fn, angle_arg);
      let term = if coeff == 1 {
        trig_call
      } else if coeff == -1 {
        neg1(trig_call)
      } else {
        times2(Expr::Integer(coeff), trig_call)
      };
      sum_terms.push(term);
    }
  }

  // Build the inner sum
  let inner = if sum_terms.is_empty() {
    Expr::Integer(1)
  } else if sum_terms.len() == 1 && angle_coeffs.len() == 1 {
    sum_terms.into_iter().next().unwrap()
  } else {
    super::expand::build_sum(sum_terms)
  };

  // Build the numeric factor: num_factor / denom
  let numeric = if denom == 1 {
    if num_factor == 1 {
      None
    } else {
      Some(Expr::Integer(num_factor))
    }
  } else {
    Some(call(
      "Rational",
      vec![Expr::Integer(num_factor), Expr::Integer(denom)],
    ))
  };

  // Assemble: numeric * inner * Sin[x]^min_sin * Cos[x]^min_cos
  let mut factors: Vec<Expr> = Vec::new();

  if let Some(n) = numeric {
    factors.push(n);
  }

  // Wrap inner in parens by keeping it as a sum
  factors.push(inner);

  if min_sin > 0 {
    let outer_sin = if min_sin == 1 {
      sin_expr.clone()
    } else {
      pow2(sin_expr.clone(), Expr::Integer(min_sin))
    };
    factors.push(outer_sin);
  }

  if min_cos > 0 {
    let outer_cos = if min_cos == 1 {
      cos_expr.clone()
    } else {
      pow2(cos_expr.clone(), Expr::Integer(min_cos))
    };
    factors.push(outer_cos);
  }

  let result = super::expand::build_product(factors);

  // Evaluate to canonical form
  crate::evaluator::evaluate_expr_to_expr(&result).ok()
}

/// `Piecewise[{{v1, c1}, …}, d]` with each value and the default simplified
/// (in canonical order of the simplified values when `sort`).
fn simplify_piecewise_values(pw: &Expr, sort: bool) -> Expr {
  let Expr::FunctionCall { name, args } = pw else {
    return pw.clone();
  };
  if name != "Piecewise" || args.is_empty() {
    return pw.clone();
  }
  let Expr::List(cases) = &args[0] else {
    return pw.clone();
  };
  let simplify = |e: &Expr| {
    simplify_ast(std::slice::from_ref(e)).unwrap_or_else(|_| e.clone())
  };
  let mut new_cases: Vec<Expr> = Vec::with_capacity(cases.len());
  for case in cases {
    match case {
      Expr::List(pair) if pair.len() == 2 => new_cases.push(Expr::List(
        vec![simplify(&pair[0]), with_simplified_relations(&pair[1])].into(),
      )),
      other => new_cases.push(other.clone()),
    }
  }
  if sort {
    crate::functions::list_helpers_ast::stable_sort_by(
      &mut new_cases,
      |a, b| match (a, b) {
        (Expr::List(a), Expr::List(b)) => {
          crate::functions::list_helpers_ast::sorting::canonical_cmp(
            &a[0], &b[0],
          )
        }
        _ => std::cmp::Ordering::Equal,
      },
    );
  }
  let mut new_args = vec![Expr::List(new_cases.into())];
  new_args.extend(args[1..].iter().map(simplify));
  crate::evaluator::evaluate_expr_to_expr(&call("Piecewise", new_args))
    .unwrap_or_else(|_| pw.clone())
}

/// Whether `product` has several sums as its factors and `expanded` is a sum
/// of no smaller `SimplifyCount`.
fn is_product_as_short_as(product: &Expr, expanded: &Expr) -> bool {
  let factors = super::collect_multiplicative_factors(product);
  factors.len() > 1
    && factors
      .iter()
      .all(|f| super::coefficient::collect_additive_terms(f).len() > 1)
    && super::coefficient::collect_additive_terms(expanded).len() > 1
    && polynomial_like(product)
    && wl_simplify_count(product) <= wl_simplify_count(expanded)
}
