use super::*;
use crate::functions::math_ast::{divide_ast, times_ast};

// ─── Factor ─────────────────────────────────────────────────────────

/// Factor[expr] - Factor a polynomial expression
/// Threads over List.
/// For a 2-argument call whose option is not `Modulus`, emit `optx` for
/// genuinely unknown options (valid-but-unimplemented ones like
/// GaussianIntegers/Extension/Trig stay silently unevaluated) and return
/// the unevaluated call.
fn unknown_option_fallback(head: &str, args: &[Expr]) -> Expr {
  let known = |s: &str| {
    matches!(s, "Modulus" | "GaussianIntegers" | "Extension" | "Trig")
  };
  let option_name = match &args[1] {
    Expr::Rule { pattern, .. } => match pattern.as_ref() {
      Expr::Identifier(s) => Some(s.clone()),
      _ => None,
    },
    Expr::FunctionCall { name, args: ra }
      if (name == "Rule" || name == "RuleDelayed") && ra.len() == 2 =>
    {
      match &ra[0] {
        Expr::Identifier(s) => Some(s.clone()),
        _ => None,
      }
    }
    _ => None,
  };
  let call = unevaluated(head, args);
  if let Some(opt) = option_name
    && !known(&opt)
  {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      &format!("{head}::optx: Unknown option {opt} in "),
      &call,
      ".",
    ));
  }
  call
}

pub fn factor_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if let [e] = args
    && let Some(factored) =
      super::real_powers::with_real_powers_as_symbols(e, |e| {
        factor_ast(std::slice::from_ref(e))
      })
  {
    return factored;
  }
  if let [e] = args
    && !matches!(e, Expr::List(_))
    && let Some(factored) =
      super::reciprocal_functions::with_reciprocals_as_powers(e, |e| {
        factor_ast(std::slice::from_ref(e))
      })
  {
    return factored;
  }
  if let [e] = args
    && let Some(product) =
      super::machine_fractions::machine_factors(e, |base| {
        factor_ast(std::slice::from_ref(base))
      })?
  {
    return Ok(product);
  }
  if let [e] = args
    && let Some(factored) =
      super::numeric_kernels::with_numeric_kernels_as_symbols(e, |e| {
        factor_ast(std::slice::from_ref(e))
      })
  {
    return factored;
  }
  let factored = factor_ast_impl(args)?;
  // (What stays is not taken for a product to put in order.)
  if matches!(&factored, Expr::FunctionCall { name, .. } if name == "Factor") {
    return Ok(factored);
  }
  canonical_factored_result(without_leading_sign(factored))
}

/// `expr` with the sums under its roots as products of square-free factors:
/// `Sqrt[1 - 2 x + x^2]` is `Sqrt[(-1 + x)^2]`, and `Sqrt[2 + 2 x]` is
/// `Sqrt[2] Sqrt[1 + x]`. What stands in a function stays as it is.
pub fn with_square_free_radicands(
  expr: &Expr,
) -> Result<Expr, InterpreterError> {
  fn rewritten(e: &Expr) -> Option<Expr> {
    if let Some((base, exponent)) = crate::functions::symbolic_sums::as_power(e)
      && crate::functions::math_ast::expr_to_rational(&exponent)
        .is_some_and(|(_, d)| d != 1)
    {
      let terms = collect_additive_terms(&base);
      if terms.len() < 2
        || crate::syntax::contains_inexact(&base)
        || crate::functions::predicate_ast::is_numeric_q(&base)
      {
        return None;
      }
      if !super::simplify::polynomial_like(&base) {
        // A sum with fractions is brought over one denominator.
        let fraction = factor_ast(std::slice::from_ref(&base)).ok()?;
        let (above, below) = super::together::extract_num_den(&fraction);
        // (One that would be left with a sign stays as it is.)
        let expanded = expand_expr(&above);
        let negative = |t: &Expr| {
          collect_multiplicative_factors(t).iter().any(|f| {
            crate::functions::math_ast::expr_to_rational(f)
              .is_some_and(|(n, _)| n < 0)
          })
        };
        let terms = collect_additive_terms(&expanded);
        let turned =
          terms.last().is_some_and(negative) && !terms.iter().all(negative);
        if matches!(below, Expr::Integer(_))
          || turned
          || !super::simplify::polynomial_like(&above)
          || !super::simplify::polynomial_like(&below)
        {
          return None;
        }
        return crate::evaluator::evaluate_expr_to_expr(&pow2(
          fraction, exponent,
        ))
        .ok();
      }
      let factored = crate::evaluator::evaluate_function_call_ast(
        "FactorSquareFree",
        std::slice::from_ref(&base),
      )
      .ok()?;
      let mut factors = collect_multiplicative_factors(&factored);
      // The sign goes back into a sum.
      if let Some(i) = factors.iter().position(|f| {
        crate::functions::math_ast::expr_to_rational(f)
          .is_some_and(|(n, _)| n < 0)
      }) {
        let sum = factors
          .iter()
          .rposition(|f| collect_additive_terms(f).len() > 1)?;
        factors[i] =
          crate::evaluator::evaluate_expr_to_expr(&neg1(factors[i].clone()))
            .ok()?;
        factors[sum] = plus(
          collect_additive_terms(&factors[sum])
            .into_iter()
            .map(neg1)
            .collect(),
        );
      }
      let (numbers, others): (Vec<Expr>, Vec<Expr>) =
        factors.into_iter().partition(|f| {
          crate::functions::math_ast::expr_to_rational(f).is_some()
        });
      let root = pow2(times(others), exponent.clone());
      return crate::evaluator::evaluate_expr_to_expr(&times2(
        pow2(times(numbers), exponent),
        root,
      ))
      .ok();
    }
    let algebraic = matches!(
      e,
      Expr::BinaryOp {
        op: BinaryOperator::Plus
          | BinaryOperator::Minus
          | BinaryOperator::Times
          | BinaryOperator::Divide
          | BinaryOperator::Power,
        ..
      } | Expr::UnaryOp { .. }
        | Expr::List(_)
    ) || matches!(e, Expr::FunctionCall { name, .. }
      if matches!(name.as_str(), "Plus" | "Times" | "Power" | "Rational"));
    (!algebraic).then(|| e.clone())
  }
  let result = crate::functions::string_ast::map_expr_tree(expr, &rewritten);
  if crate::evaluator::expr_equal(&result, expr) {
    return Ok(expr.clone());
  }
  crate::evaluator::evaluate_expr_to_expr(&result)
}

/// `-(I - 2 x) (x - y)` as `(-I + 2 x) (x - y)`: a sum that is a complex
/// number less other terms takes the sign in front of the product.
fn without_leading_sign(product: Expr) -> Expr {
  let mut factors = collect_multiplicative_factors(&product);
  let Some(sign) = factors.iter().position(|f| matches!(f, Expr::Integer(-1)))
  else {
    return product;
  };
  let less = |f: &Expr| {
    let terms = collect_additive_terms(f);
    let (numbers, others): (Vec<&Expr>, Vec<&Expr>) = terms
      .iter()
      .partition(|t| crate::functions::math_ast::has_nonreal_numeric_value(t));
    numbers.len() == 1
      && !others.is_empty()
      && others
        .iter()
        .all(|t| crate::functions::math_ast::strip_negation(t).is_some())
  };
  let Some(sum) = factors.iter().position(less) else {
    return product;
  };
  factors[sum] = crate::helpers::plus(
    collect_additive_terms(&factors[sum])
      .iter()
      .map(|t| crate::helpers::neg(t.clone()))
      .collect(),
  );
  factors.remove(sign);
  crate::evaluator::evaluate_expr_to_expr(&crate::helpers::times(factors))
    .unwrap_or(product)
}

/// A polynomial in named constants alone, such as `E + E^2` or
/// `-Pi + E*Pi`, factored with the constants as its variables.
fn factor_in_constants(e: &Expr) -> Result<Option<Expr>, InterpreterError> {
  fn scan(e: &Expr, found: &mut Vec<String>) -> bool {
    match e {
      Expr::Constant(name) => {
        if !found.contains(name) {
          found.push(name.clone());
        }
        true
      }
      Expr::Integer(_) | Expr::BigInteger(_) => true,
      Expr::FunctionCall { name, args } => match (name.as_str(), &args[..]) {
        ("Plus" | "Times", _) => args.iter().all(|a| scan(a, found)),
        ("Power", [base, Expr::Integer(_)]) => scan(base, found),
        ("Rational", _) => true,
        _ => false,
      },
      Expr::BinaryOp { op, left, right } => match op {
        BinaryOperator::Plus
        | BinaryOperator::Minus
        | BinaryOperator::Times
        | BinaryOperator::Divide => scan(left, found) && scan(right, found),
        BinaryOperator::Power => {
          matches!(right.as_ref(), Expr::Integer(_)) && scan(left, found)
        }
        _ => false,
      },
      _ => false,
    }
  }
  let mut names = Vec::new();
  if !scan(e, &mut names) || names.is_empty() {
    return Ok(None);
  }
  // Symbols that order as the constants do.
  let symbol = |name: &str| format!("{name}$factor");
  let rules = |back: bool| {
    Expr::List(
      names
        .iter()
        .map(|n| {
          let constant = Expr::Constant(n.clone());
          let symbol = Expr::Identifier(symbol(n));
          if back {
            crate::helpers::rule_expr(symbol, constant)
          } else {
            crate::helpers::rule_expr(constant, symbol)
          }
        })
        .collect::<Vec<_>>()
        .into(),
    )
  };
  let replace = |e: &Expr, back: bool| {
    crate::evaluator::pattern_matching::apply_replace_all_ast(e, &rules(back))
  };
  let polynomial =
    crate::evaluator::evaluate_expr_to_expr(&replace(e, false)?)?;
  let factored = factor_ast(&[polynomial])?;
  Ok(Some(crate::evaluator::evaluate_expr_to_expr(&replace(
    &factored, true,
  )?)?))
}

/// Does `Factor` write the polynomial `e` with a minus sign in front?
pub(super) fn factors_with_minus(e: &Expr) -> bool {
  let Ok(listed) = factor_list_ast(std::slice::from_ref(e)) else {
    return false;
  };
  matches!(&listed, Expr::List(pairs) if matches!(pairs.first(),
  Some(Expr::List(content)) if content.first().is_some_and(|c| {
    crate::functions::math_ast::try_eval_to_f64(c).is_some_and(|v| v < 0.0)
  })))
}

/// An expression with fractional powers of variables, factored in the root
/// they have in common: `(x - 1)/Sqrt[x]` is
/// `(Sqrt[x] - 1) (Sqrt[x] + 1)/Sqrt[x]`. `None` without such powers.
fn factor_in_roots(e: &Expr) -> Result<Option<Expr>, InterpreterError> {
  use crate::functions::math_ast::gcd_i128;
  fn exponent_parts(e: &Expr) -> Option<(i128, i128)> {
    match e {
      Expr::Integer(p) => Some((*p, 1)),
      Expr::FunctionCall { name, args } if name == "Rational" => {
        match args.as_slice() {
          [Expr::Integer(p), Expr::Integer(q)] => Some((*p, *q)),
          _ => None,
        }
      }
      _ => None,
    }
  }
  /// The greatest common divisor of the exponents of each variable.
  fn scan(e: &Expr, found: &mut Vec<(String, (i128, i128))>) {
    let power = match e {
      Expr::Identifier(name) => Some((name.clone(), (1, 1))),
      _ => crate::functions::integrate_kernels::as_power(e).and_then(
        |(base, exponent)| match base {
          Expr::Identifier(name) => {
            Some((name.clone(), exponent_parts(&exponent)?))
          }
          _ => None,
        },
      ),
    };
    if let Some((name, (p, q))) = power {
      match found.iter_mut().find(|(n, _)| *n == name) {
        Some((_, (gp, gq))) => {
          let l = *gq / gcd_i128(*gq, q) * q;
          let g = gcd_i128(*gp * (l / *gq), p.abs() * (l / q));
          let shared = gcd_i128(g, l);
          (*gp, *gq) = (g / shared, l / shared);
        }
        None => found.push((name, (p.abs(), q))),
      }
      return;
    }
    for child in crate::syntax::expr_children(e) {
      scan(child, found);
    }
  }
  let mut roots = Vec::new();
  scan(e, &mut roots);
  roots.retain(|(_, (p, q))| *p != 0 && *q != 1);
  if roots.is_empty() || roots.iter().any(|(_, (_, q))| *q > 60) {
    return Ok(None);
  }
  /// `x^p` as a power of the root of `x`; `None` when a variable occurs in
  /// another way (`x^y`, `Sin[x]`).
  fn in_roots(e: &Expr, roots: &[(String, (i128, i128))]) -> Option<Expr> {
    let power = |name: &str, p: i128, q: i128| {
      roots.iter().find(|(n, _)| n == name).map(|(n, (gp, gq))| {
        pow2(
          Expr::Identifier(format!("{n}$root")),
          Expr::Integer((p * gq) / (q * gp)),
        )
      })
    };
    if let Expr::Identifier(name) = e {
      return Some(power(name, 1, 1).unwrap_or_else(|| e.clone()));
    }
    if let Some((base, exponent)) =
      crate::functions::integrate_kernels::as_power(e)
    {
      let (p, q) = exponent_parts(&exponent)?;
      if let Expr::Identifier(name) = &base
        && let Some(root) = power(name, p, q)
      {
        return Some(root);
      }
      if q != 1 {
        return None;
      }
      return Some(pow2(in_roots(base, roots)?, exponent));
    }
    match e {
      Expr::Integer(_) | Expr::BigInteger(_) => Some(e.clone()),
      Expr::FunctionCall { name, .. } if name == "Rational" => Some(e.clone()),
      Expr::FunctionCall { name, args }
        if matches!(name.as_str(), "Plus" | "Times") =>
      {
        let args = args
          .iter()
          .map(|a| in_roots(a, roots))
          .collect::<Option<Vec<_>>>()?;
        Some(call(name, args))
      }
      Expr::BinaryOp { op, left, right }
        if matches!(
          op,
          BinaryOperator::Plus
            | BinaryOperator::Minus
            | BinaryOperator::Times
            | BinaryOperator::Divide
        ) =>
      {
        Some(binop(*op, in_roots(left, roots)?, in_roots(right, roots)?))
      }
      _ => None,
    }
  }
  let Some(polynomial) = in_roots(e, &roots) else {
    return Ok(None);
  };
  let polynomial = crate::evaluator::evaluate_expr_to_expr(&polynomial)?;
  let factored = factor_ast(&[polynomial])?;
  let factored = super::together::signs_before_quotient(
    &factored,
    &super::together::appearance_order(&factored),
  )
  .unwrap_or(factored);
  let mut back = factored;
  for (name, (p, q)) in &roots {
    back = crate::syntax::substitute_variable(
      &back,
      &format!("{name}$root"),
      &pow2(
        Expr::Identifier(name.clone()),
        crate::functions::math_ast::make_rational(*p, *q),
      ),
    );
  }
  crate::evaluator::evaluate_expr_to_expr(&back).map(Some)
}

/// An expression with symbolic exponents, factored in the powers they are
/// made of: `E^(2 x) - 1` is `(E^x - 1) (E^x + 1)`, `x^(2 a) + x^a` is
/// `x^a (1 + x^a)`. `None` when nothing comes apart.
fn factor_in_exponentials(e: &Expr) -> Result<Option<Expr>, InterpreterError> {
  use crate::functions::math_ast::{expr_to_rational, lcm_i128, make_rational};
  use crate::functions::symbolic_sums::as_power;
  /// `base^part` to the power of `1/denominator` stands for a variable.
  struct Kernel {
    base: Expr,
    part: Expr,
    denominator: i128,
  }
  let same = crate::evaluator::expr_equal;
  let ev = crate::evaluator::evaluate_expr_to_expr;
  /// The rational multiple and the rest of each term of an exponent.
  fn parts(exponent: &Expr) -> Option<Vec<((i128, i128), Expr)>> {
    let expanded = super::expand_expr(exponent);
    super::collect_additive_terms(&expanded)
      .iter()
      .map(|term| {
        let mut number = Expr::Integer(1);
        let mut rest = Vec::new();
        for factor in super::collect_multiplicative_factors(term) {
          if expr_to_rational(&factor).is_some() {
            number = times2(number, factor);
          } else if let Some(((0, _), (p, q))) =
            crate::functions::math_ast::try_extract_complex_exact(&factor)
          {
            number = times2(number, make_rational(p, q));
            rest.push(id_expr("I"));
          } else {
            rest.push(factor);
          }
        }
        let number = crate::evaluator::evaluate_expr_to_expr(&number).ok()?;
        Some((
          expr_to_rational(&number)?,
          crate::evaluator::evaluate_expr_to_expr(&times(rest)).ok()?,
        ))
      })
      .collect()
  }
  fn is_kernel(base: &Expr, exponent: &Expr) -> bool {
    expr_to_rational(exponent).is_none()
      && !crate::syntax::contains_inexact(exponent)
      && matches!(
        base,
        Expr::Constant(_) | Expr::Identifier(_) | Expr::Integer(2..)
      )
  }
  /// The smallest integer that `n` is a power of, and the exponent.
  fn root_of(n: i128) -> (i128, i128) {
    for k in (2..=126).rev() {
      let r = (n as f64).powf(1.0 / k as f64).round() as i128;
      if r >= 2 && r.checked_pow(k) == Some(n) {
        return (r, i128::from(k));
      }
    }
    (n, 1)
  }
  fn powers(e: &Expr, out: &mut Vec<(Expr, Expr)>) {
    if let Some((base, exponent)) = as_power(e) {
      if is_kernel(&base, &exponent) {
        out.push((base, exponent));
      } else if matches!(exponent, Expr::Integer(_)) {
        powers(&base, out);
      }
      return;
    }
    match e {
      Expr::FunctionCall { name, args }
        if matches!(name.as_str(), "Plus" | "Times") =>
      {
        args.iter().for_each(|a| powers(a, out));
      }
      Expr::BinaryOp { left, right, .. } => {
        powers(left, out);
        powers(right, out);
      }
      Expr::UnaryOp { operand, .. } => powers(operand, out),
      _ => {}
    }
  }
  let mut found = Vec::new();
  powers(e, &mut found);
  if found.is_empty() || found.len() > 60 {
    return Ok(None);
  }
  // Integers that are powers of the same one, such as 2 and 4.
  let bases: Vec<i128> = found
    .iter()
    .filter_map(|(b, _)| match b {
      Expr::Integer(n) => Some(*n),
      _ => None,
    })
    .collect();
  let shared = |n: i128| {
    let (root, k) = root_of(n);
    if bases.iter().any(|m| *m != n && root_of(*m).0 == root) {
      (root, k)
    } else {
      (n, 1)
    }
  };
  let normal = |base: &Expr| match base {
    Expr::Integer(n) => {
      let (root, k) = shared(*n);
      (Expr::Integer(root), k)
    }
    _ => (base.clone(), 1),
  };
  let mut kernels: Vec<Kernel> = Vec::new();
  for (base, exponent) in &found {
    let (base, k) = normal(base);
    let Some(terms) = parts(exponent) else {
      return Ok(None);
    };
    for ((p, q), part) in terms {
      if matches!(part, Expr::Integer(1))
        && q == 1
        && !matches!(base, Expr::Constant(_))
      {
        continue;
      }
      let q = make_rational(p * k, q);
      let Some((_, q)) = expr_to_rational(&q) else {
        return Ok(None);
      };
      match kernels
        .iter_mut()
        .find(|known| same(&known.base, &base) && same(&known.part, &part))
      {
        Some(known) => known.denominator = lcm_i128(known.denominator, q),
        None => kernels.push(Kernel {
          base: base.clone(),
          part,
          denominator: q,
        }),
      }
    }
  }
  if kernels.iter().any(|k| k.denominator > 60) {
    return Ok(None);
  }
  let symbol = |i: usize| format!("Factor$power{i}");
  let written = |base: &Expr, exponent: &Expr| -> Option<Expr> {
    let (base, k) = normal(base);
    let mut factors = Vec::new();
    for ((p, q), part) in parts(exponent)? {
      match kernels
        .iter()
        .position(|known| same(&known.base, &base) && same(&known.part, &part))
      {
        Some(i) => factors.push(pow2(
          id_expr(&symbol(i)),
          Expr::Integer(p * k * kernels[i].denominator / q),
        )),
        None => factors.push(pow2(base.clone(), make_rational(p * k, q))),
      }
    }
    Some(times(factors))
  };
  fn replace(
    e: &Expr,
    written: &dyn Fn(&Expr, &Expr) -> Option<Expr>,
  ) -> Option<Expr> {
    if let Some((base, exponent)) = as_power(e) {
      if is_kernel(&base, &exponent) {
        return written(&base, &exponent);
      }
      if matches!(exponent, Expr::Integer(_)) {
        return Some(pow2(replace(&base, written)?, exponent));
      }
      return Some(e.clone());
    }
    match e {
      Expr::FunctionCall { name, args }
        if matches!(name.as_str(), "Plus" | "Times") =>
      {
        let args = args
          .iter()
          .map(|a| replace(a, written))
          .collect::<Option<Vec<_>>>()?;
        Some(call(name, args))
      }
      Expr::BinaryOp { op, left, right } => Some(binop(
        *op,
        replace(left, written)?,
        replace(right, written)?,
      )),
      Expr::UnaryOp { op, operand } => Some(Expr::UnaryOp {
        op: *op,
        operand: Box::new(replace(operand, written)?),
      }),
      _ => Some(e.clone()),
    }
  }
  let Some(polynomial) = replace(e, &written) else {
    return Ok(None);
  };
  let factored = factor_ast(&[ev(&polynomial)?])?;
  // Without a product or power of sums nothing was gained.
  let gained = super::collect_multiplicative_factors(&factored).len() > 1
    || as_power(&factored).is_some();
  if !gained || super::together::has_only_monomial_factors(&factored) {
    return Ok(None);
  }
  let mut back = super::together::signs_before_quotient(
    &factored,
    &super::together::appearance_order(&factored),
  )
  .unwrap_or(factored);
  for (i, kernel) in kernels.iter().enumerate() {
    let exponent =
      times2(make_rational(1, kernel.denominator), kernel.part.clone());
    back = crate::syntax::substitute_variable(
      &back,
      &symbol(i),
      &pow2(kernel.base.clone(), exponent),
    );
  }
  let back = ev(&back)?;
  Ok((!same(&back, e)).then_some(back))
}

/// The `Factor[…]` a user calls. A machine-coefficient polynomial comes
/// back the way Wolfram leaves it, every coefficient written out and not
/// evaluated again (`2.*(0.5 + 1.*x)`); internal callers of `factor_ast`
/// get the evaluated product instead.
pub fn factor_builtin_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() == 1
    && let Some(factored) = factor_inexact(&args[0], true)?
  {
    return Ok(factored);
  }
  if let [e] = args
    && !matches!(e, Expr::List(_) | Expr::Comparison { .. })
    && let Some(factored) = super::written_products::factor_written_product(e)?
  {
    return Ok(factored);
  }
  if let [e] = args
    && let Some(factored) = factor_in_constants(e)?
  {
    return Ok(factored);
  }
  if let [e] = args
    && !matches!(e, Expr::List(_) | Expr::Comparison { .. })
    && let Some(factored) = factor_in_roots(e)?
  {
    return Ok(factored);
  }
  if let [e] = args
    && !matches!(e, Expr::List(_) | Expr::Comparison { .. })
    && let Some(factored) = factor_in_exponentials(e)?
  {
    return Ok(factored);
  }
  let factored = factor_ast(args)?;
  // (The variables in the order they have in the given expression.)
  let order = super::together::appearance_order(&args[0]);
  Ok(
    super::together::signs_before_quotient(&factored, &order)
      .unwrap_or(factored),
  )
}

/// `e` evaluated and factored, the signs of a quotient left where they are.
pub(crate) fn factored(e: &Expr) -> Result<Expr, InterpreterError> {
  let e = crate::evaluator::evaluate_expr_to_expr(e)?;
  crate::evaluator::evaluate_expr_to_expr(&factor_ast(&[e])?)
}

/// The final form of a Factor / FactorSquareFree result: an unfactored sum
/// is put back in canonical order (its monomials may have been rebuilt with
/// an algebraic coefficient after the variable, `1 + x*Sqrt[2]` for
/// `1 + Sqrt[2]*x`), and a product's monomial factors take their canonical
/// position.
fn canonical_factored_result(result: Expr) -> Result<Expr, InterpreterError> {
  if matches!(&result, Expr::FunctionCall { name, .. } if name == "Plus")
    || matches!(
      &result,
      Expr::BinaryOp {
        op: crate::syntax::BinaryOperator::Plus,
        ..
      }
    )
  {
    return crate::evaluator::evaluate_expr_to_expr(&result);
  }
  // (Sums with roots may have `x*Sqrt[2]` for `Sqrt[2]*x`.)
  if super::simplify::contains_sqrt_call(&result) {
    return crate::evaluator::evaluate_expr_to_expr(&result);
  }
  Ok(reorder_factored_product(result))
}

/// Put a factored product's monomial factors in canonical position
/// relative to its sum factors (`x*(-1 + x + x^2)`, not
/// `(-1 + x + x^2)*x`), using only the decoded monomial-vs-sum rule so
/// the relative order of sums — which factor construction already gets
/// right (e.g. Factor[x^100 - 1]) — is untouched. A full re-evaluation
/// would apply the evaluator's divergent sum-vs-sum comparison.
fn reorder_factored_product(result: Expr) -> Expr {
  fn collect(e: &Expr, out: &mut Vec<Expr>) {
    match e {
      Expr::BinaryOp {
        op: BinaryOperator::Times,
        left,
        right,
      } => {
        collect(left, out);
        collect(right, out);
      }
      Expr::FunctionCall { name, args } if name == "Times" => {
        for a in args {
          collect(a, out);
        }
      }
      other => out.push(other.clone()),
    }
  }
  // A negated product (-((1+x)*…)) reorders its inner factors the same way.
  if let Expr::UnaryOp {
    op: UnaryOperator::Minus,
    operand,
  } = &result
  {
    return neg1(reorder_factored_product(operand.as_ref().clone()));
  }
  let is_times = matches!(
    &result,
    Expr::BinaryOp {
      op: BinaryOperator::Times,
      ..
    }
  ) || matches!(&result, Expr::FunctionCall { name, .. } if name == "Times");
  if !is_times {
    return result;
  }
  let mut factors: Vec<Expr> = Vec::new();
  collect(&result, &mut factors);

  use crate::functions::math_ast::order_monomial_vs_sum;
  use std::cmp::Ordering;

  // Univariate degree of a sum factor (or an integer power of one), used
  // to keep sum factors in ascending-degree order like wolframscript:
  // Factor[(-5+2x-x^2-x^3)(-4-2x+5x^2+3x^3)] →
  // -((1 + x)*(-4 + 2*x + 3*x^2)*(5 - 2*x + x^2 + x^3)). Ties keep
  // construction order (stable), so cyclotomic products are untouched.
  // Sums in different variables have no degree order: (3 + x^3)*(2 + y).
  fn sum_degree(e: &Expr) -> Option<(String, usize)> {
    let base = match e {
      Expr::BinaryOp {
        op: BinaryOperator::Power,
        left,
        right,
      } if matches!(right.as_ref(), Expr::Integer(n) if *n > 0) => {
        left.as_ref()
      }
      Expr::FunctionCall { name, args }
        if name == "Power"
          && args.len() == 2
          && matches!(&args[1], Expr::Integer(n) if *n > 0) =>
      {
        &args[0]
      }
      other => other,
    };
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
    let var = super::simplify::find_single_variable(base)?;
    let degree = extract_poly_coeffs(base, &var)?.len() - 1;
    Some((var, degree))
  }

  // A sum written out as such — not a power of one. The canonical tie-break
  // below only applies between two plain sums; a repeated factor keeps its
  // construction position (`(-1 + x)*(1 + x)^2`).
  fn is_bare_sum(e: &Expr) -> bool {
    matches!(
      e,
      Expr::BinaryOp {
        op: BinaryOperator::Plus | BinaryOperator::Minus,
        ..
      }
    ) || matches!(e, Expr::FunctionCall { name, .. } if name == "Plus")
  }

  fn is_sum_power(e: &Expr) -> bool {
    sum_degree(e).is_some() && !is_bare_sum(e)
  }
  fn is_monomial(e: &Expr) -> bool {
    let base = match e {
      Expr::BinaryOp {
        op: BinaryOperator::Power,
        left,
        ..
      } => left.as_ref(),
      Expr::FunctionCall { name, args }
        if name == "Power" && args.len() == 2 =>
      {
        &args[0]
      }
      other => other,
    };
    matches!(base, Expr::Identifier(_))
  }
  fn monomial_vs_sum_power_out_of_order(a: &Expr, b: &Expr) -> bool {
    if !((is_monomial(a) && is_sum_power(b))
      || (is_sum_power(a) && is_monomial(b)))
    {
      return false;
    }
    let mut pair = [a.clone(), b.clone()];
    crate::functions::math_ast::sort_symbolic_factors(&mut pair);
    crate::syntax::expr_to_string(&pair[0]) != crate::syntax::expr_to_string(a)
  }

  let mut swapped_any = false;
  loop {
    let mut swapped = false;
    for i in 0..factors.len().saturating_sub(1) {
      let (a, b) = (&factors[i], &factors[i + 1]);
      let should_swap =
        // sum before monomial, but the monomial sorts first
        order_monomial_vs_sum(b, a) == Some(Ordering::Less)
        // monomial before sum, but the sum sorts first
        || order_monomial_vs_sum(a, b) == Some(Ordering::Greater)
        // a monomial against a power of a sum: the evaluator's own Times
        // order, (-2 + x)^2*x^5 but x^5*(1 + x)^3
        || monomial_vs_sum_power_out_of_order(a, b)
        // both sums with known degrees: ascending degree, and on a tie the
        // canonical order of the two sums — which compares them from their
        // leading term backwards, so `Factor[5184*x^6 - 153*x^4 + 130*x^2
        // - 9]` writes the `-21*x^2` cubic before the `+21*x^2` one.
        || matches!(
          (sum_degree(a), sum_degree(b)),
          (Some((va, da)), Some((vb, db)))
            if va == vb && (da > db
              || (da == db
                && is_bare_sum(a)
                && is_bare_sum(b)
                && crate::functions::list_helpers_ast::compare_exprs(a, b) < 0))
        );
      if should_swap {
        factors.swap(i, i + 1);
        swapped = true;
        swapped_any = true;
      }
    }
    if !swapped {
      break;
    }
  }
  if !swapped_any {
    return result;
  }
  factors
    .into_iter()
    .reduce(times2)
    .expect("non-empty factor list")
}

/// The quadratic field an option asks to factor over, as the integer d of
/// Q(Sqrt[d]): `GaussianIntegers -> True` or `Extension -> I` give d = -1,
/// and `Extension -> Sqrt[d]` (or `{Sqrt[d]}`) with a squarefree integer
/// d >= 2 gives d.
fn quadratic_extension_option(opt: &Expr) -> Option<i128> {
  let Expr::Rule {
    pattern,
    replacement,
  } = opt
  else {
    return None;
  };
  let generator = match (pattern.as_ref(), replacement.as_ref()) {
    (Expr::Identifier(n), Expr::Identifier(v)) if n == "GaussianIntegers" => {
      return (v == "True").then_some(-1);
    }
    (Expr::Identifier(n), Expr::List(items)) if n == "Extension" => {
      match items.as_slice() {
        [g] => g,
        _ => return None,
      }
    }
    (Expr::Identifier(n), g) if n == "Extension" => g,
    _ => return None,
  };
  if matches!(generator, Expr::Identifier(v) if v == "I") {
    return Some(-1);
  }
  // Sqrt[d]: its square is an integer d >= 2 and Sqrt[d] evaluates back to
  // the generator itself (so d is squarefree).
  let ev = crate::evaluator::evaluate_expr_to_expr;
  let Ok(Expr::Integer(d)) = ev(&pow2(generator.clone(), Expr::Integer(2)))
  else {
    return None;
  };
  if !(2..=1 << 40).contains(&d) {
    return None;
  }
  let root = ev(&call1("Sqrt", Expr::Integer(d))).ok()?;
  (expr_to_string(&root) == expr_to_string(generator)
    && !matches!(root, Expr::Integer(_)))
  .then_some(d)
}

/// Exact arithmetic in a quadratic field Q(Sqrt[d]): an element a + b Sqrt[d]
/// is a pair of rationals, each a (numerator, positive denominator) pair in
/// lowest terms.
pub(super) mod quadratic_field {
  use num_bigint::BigInt;
  use num_traits::{One, Signed, Zero};

  pub(in crate::functions::polynomial_ast) type Rat = (BigInt, BigInt);
  pub(in crate::functions::polynomial_ast) type Elt = (Rat, Rat);
  /// A polynomial over the field, lowest degree first, without trailing
  /// zeros.
  pub(in crate::functions::polynomial_ast) type Poly = Vec<Elt>;

  pub(in crate::functions::polynomial_ast) fn rat(n: BigInt, d: BigInt) -> Rat {
    let g = crate::functions::math_ast::gcd_bigint(&n, &d);
    let (mut n, mut d) = if g.is_zero() {
      (n, d)
    } else {
      (n / &g, d / &g)
    };
    if d.is_negative() {
      n = -n;
      d = -d;
    }
    (n, d)
  }
  fn radd(a: &Rat, b: &Rat) -> Rat {
    rat(&a.0 * &b.1 + &b.0 * &a.1, &a.1 * &b.1)
  }
  fn rmul(a: &Rat, b: &Rat) -> Rat {
    rat(&a.0 * &b.0, &a.1 * &b.1)
  }
  fn rneg(a: &Rat) -> Rat {
    (-&a.0, a.1.clone())
  }
  /// The polynomial times the least number that makes all coefficients whole,
  /// with that number.
  pub(in crate::functions::polynomial_ast) fn cleared(
    p: &Poly,
  ) -> (Poly, BigInt) {
    let scale = p
      .iter()
      .flat_map(|(a, b)| [&a.1, &b.1])
      .fold(BigInt::one(), |m, den| {
        &m / crate::functions::math_ast::gcd_bigint(&m, den) * den
      });
    let times = |r: &Rat| rat(&r.0 * &scale, r.1.clone());
    let whole = p.iter().map(|(a, b)| (times(a), times(b))).collect();
    (whole, scale)
  }
  pub(in crate::functions::polynomial_ast) fn zero() -> Elt {
    (
      (BigInt::zero(), BigInt::one()),
      (BigInt::zero(), BigInt::one()),
    )
  }
  pub(in crate::functions::polynomial_ast) fn is_zero(a: &Elt) -> bool {
    a.0.0.is_zero() && a.1.0.is_zero()
  }
  pub(in crate::functions::polynomial_ast) fn add(a: &Elt, b: &Elt) -> Elt {
    (radd(&a.0, &b.0), radd(&a.1, &b.1))
  }
  pub(in crate::functions::polynomial_ast) fn neg(a: &Elt) -> Elt {
    (rneg(&a.0), rneg(&a.1))
  }
  pub(in crate::functions::polynomial_ast) fn mul(
    d: i128,
    a: &Elt,
    b: &Elt,
  ) -> Elt {
    let dd = (BigInt::from(d), BigInt::one());
    (
      radd(&rmul(&a.0, &b.0), &rmul(&dd, &rmul(&a.1, &b.1))),
      radd(&rmul(&a.0, &b.1), &rmul(&a.1, &b.0)),
    )
  }
  /// 1/a = (a0 - a1 Sqrt[d]) / (a0^2 - d a1^2); a must be nonzero.
  pub(in crate::functions::polynomial_ast) fn inv(d: i128, a: &Elt) -> Elt {
    let dd = (BigInt::from(d), BigInt::one());
    let norm = radd(&rmul(&a.0, &a.0), &rneg(&rmul(&dd, &rmul(&a.1, &a.1))));
    let ninv = rat(norm.1, norm.0);
    (rmul(&a.0, &ninv), rneg(&rmul(&a.1, &ninv)))
  }
  fn trim(mut p: Poly) -> Poly {
    while p.last().is_some_and(is_zero) {
      p.pop();
    }
    p
  }
  /// The remainder of a divided by the nonzero b.
  fn rem(d: i128, a: &Poly, b: &Poly) -> Poly {
    let mut r = trim(a.clone());
    let lead_inv = inv(d, b.last().expect("nonzero divisor"));
    while r.len() >= b.len() && !r.is_empty() {
      let shift = r.len() - b.len();
      let q = mul(d, r.last().unwrap(), &lead_inv);
      for (i, c) in b.iter().enumerate() {
        r[i + shift] = add(&r[i + shift], &neg(&mul(d, &q, c)));
      }
      r = trim(r);
    }
    r
  }
  /// The quotient and remainder of a divided by the nonzero b.
  pub(in crate::functions::polynomial_ast) fn divrem(
    d: i128,
    a: &Poly,
    b: &Poly,
  ) -> (Poly, Poly) {
    let mut r = trim(a.clone());
    let lead_inv = inv(d, b.last().expect("nonzero divisor"));
    let mut q = vec![zero(); r.len().saturating_sub(b.len()) + 1];
    while r.len() >= b.len() && !r.is_empty() {
      let shift = r.len() - b.len();
      let c = mul(d, r.last().unwrap(), &lead_inv);
      for (i, bc) in b.iter().enumerate() {
        r[i + shift] = add(&r[i + shift], &neg(&mul(d, &c, bc)));
      }
      q[shift] = c;
      r = trim(r);
    }
    (trim(q), r)
  }
  /// The derivative of p.
  pub(in crate::functions::polynomial_ast) fn derivative(
    d: i128,
    p: &Poly,
  ) -> Poly {
    trim(
      p.iter()
        .enumerate()
        .skip(1)
        .map(|(k, c)| {
          let kk = (
            (BigInt::from(k), BigInt::one()),
            (BigInt::zero(), BigInt::one()),
          );
          mul(d, &kk, c)
        })
        .collect(),
    )
  }
  /// The product of two polynomials.
  pub(in crate::functions::polynomial_ast) fn pmul(
    d: i128,
    a: &Poly,
    b: &Poly,
  ) -> Poly {
    if a.is_empty() || b.is_empty() {
      return Vec::new();
    }
    let mut out = vec![zero(); a.len() + b.len() - 1];
    for (i, x) in a.iter().enumerate() {
      for (j, y) in b.iter().enumerate() {
        out[i + j] = add(&out[i + j], &mul(d, x, y));
      }
    }
    trim(out)
  }
  /// The conjugate a - b Sqrt[d] of every coefficient.
  pub(in crate::functions::polynomial_ast) fn conjugate(p: &Poly) -> Poly {
    p.iter().map(|(a, b)| (a.clone(), rneg(b))).collect()
  }
  /// The monic greatest common divisor of two polynomials.
  pub(in crate::functions::polynomial_ast) fn gcd(
    d: i128,
    a: &Poly,
    b: &Poly,
  ) -> Poly {
    let (mut a, mut b) = (trim(a.clone()), trim(b.clone()));
    while !b.is_empty() {
      let r = rem(d, &a, &b);
      a = b;
      b = r;
    }
    match a.last() {
      Some(lead) => {
        let li = inv(d, lead);
        a.iter().map(|c| mul(d, c, &li)).collect()
      }
      None => a,
    }
  }
  /// p(x + c) by Horner's rule.
  pub(in crate::functions::polynomial_ast) fn shift(
    d: i128,
    p: &Poly,
    c: &Elt,
  ) -> Poly {
    let mut out: Poly = Vec::new();
    for coeff in p.iter().rev() {
      // out = out * (x + c) + coeff
      let mut next = vec![zero(); out.len() + 1];
      for (i, o) in out.iter().enumerate() {
        next[i + 1] = add(&next[i + 1], o);
        next[i] = add(&next[i], &mul(d, o, c));
      }
      next[0] = add(&next[0], coeff);
      out = next;
    }
    trim(out)
  }
}

/// The factorization of a univariate polynomial with rational coefficients
/// over the quadratic field Q(Sqrt[d]) (d = -1 is the Gaussian rationals
/// Q(I)), as its numeric content and its irreducible factors with
/// multiplicities. Each irreducible factor over Q is split by Trager's
/// algorithm: for a shift s with a squarefree norm
/// r(x) = Res_y(g(x - s y), y^2 - d), the factors of g over Q(Sqrt[d]) are
/// gcd(g(x), r_j(x + s Sqrt[d])) for the irreducible factors r_j of r over Q.
/// Only monic factors over Q are split (their factors over the ring of
/// integers are monic too); anything else gives `None`.
///
/// Over a real field each factor h = A(x) + Sqrt[d] B(x) is negated (with
/// the sign moved into the content) when the leading coefficient of B is
/// negative, as wolframscript does: Factor[x^2 - 2, Extension -> Sqrt[2]] is
/// -(Sqrt[2] - x) (Sqrt[2] + x).
fn quadratic_extension_factor_list(
  poly: &Expr,
  d: i128,
) -> Result<Option<(Vec<Expr>, Vec<(Expr, Expr)>)>, InterpreterError> {
  use num_traits::{One, Signed, Zero};
  use quadratic_field as qf;
  let ev = |name: &str, args: Vec<Expr>| {
    crate::evaluator::evaluate_expr_to_expr(&call(name, args))
  };
  let vars = ev("Variables", vec![poly.clone()])?;
  let var = match &vars {
    Expr::List(v) if v.len() == 1 && matches!(&v[0], Expr::Identifier(_)) => {
      v[0].clone()
    }
    _ => return Ok(None),
  };
  if !matches!(ev("PolynomialQ", vec![poly.clone(), var.clone()])?,
    Expr::Identifier(ref t) if t == "True")
    || contains_complex(poly)
    || contains_sqrt(poly)
  {
    return Ok(None);
  }
  let Expr::List(ref pairs) = ev("FactorList", vec![poly.clone()])? else {
    return Ok(None);
  };
  // Rational coefficients of a polynomial in var, lowest degree first.
  let rational_poly = |e: &Expr| -> Result<Option<qf::Poly>, InterpreterError> {
    let Expr::List(ref cs) =
      ev("CoefficientList", vec![e.clone(), var.clone()])?
    else {
      return Ok(None);
    };
    let mut out = Vec::with_capacity(cs.len());
    for c in cs {
      let Some((n, den)) = crate::functions::math_ast::expr_to_big_rational(c)
      else {
        return Ok(None);
      };
      out.push((
        qf::rat(n, den),
        (num_bigint::BigInt::zero(), num_bigint::BigInt::one()),
      ));
    }
    Ok(Some(out))
  };
  let rat_expr = |r: &qf::Rat| -> Expr {
    if r.1.is_one() {
      bigint_to_expr(r.0.clone())
    } else {
      call(
        "Rational",
        vec![bigint_to_expr(r.0.clone()), bigint_to_expr(r.1.clone())],
      )
    }
  };
  let generator = if d == -1 {
    Expr::Identifier("I".to_string())
  } else {
    call1("Sqrt", Expr::Integer(d))
  };
  let to_expr = |p: &qf::Poly| -> Result<Expr, InterpreterError> {
    let terms: Vec<Expr> = p
      .iter()
      .enumerate()
      .filter(|(_, c)| !qf::is_zero(c))
      .map(|(k, (a, b))| {
        times2(
          plus2(rat_expr(a), times2(rat_expr(b), generator.clone())),
          pow2(var.clone(), Expr::Integer(k as i128)),
        )
      })
      .collect();
    ev("Expand", vec![plus(terms)])
  };
  let y = Expr::Identifier("Woxi`quadext$y".to_string());
  let mut constants = Vec::new();
  let mut factors = Vec::new();
  let mut sign_flips = 0u32;
  for pair in pairs {
    let Expr::List(fe) = pair else {
      return Ok(None);
    };
    let [g, e] = fe.as_slice() else {
      return Ok(None);
    };
    let Some(g_poly) = rational_poly(g)? else {
      return Ok(None);
    };
    let deg = g_poly.len() as i128 - 1;
    if deg <= 0 {
      constants.push(pair.clone());
      continue;
    }
    if deg == 1 {
      factors.push((g.clone(), e.clone()));
      continue;
    }
    // A factor with another leading coefficient is split as the monic one.
    let lead = g_poly[deg as usize].0.clone();
    let monic = lead.0.is_one() && lead.1.is_one();
    let g_poly: qf::Poly = if monic {
      g_poly
    } else {
      g_poly
        .iter()
        .map(|(a, b)| (qf::rat(&a.0 * &lead.1, &a.1 * &lead.0), b.clone()))
        .collect()
    };
    let g_monic = if monic { g.clone() } else { to_expr(&g_poly)? };
    let mut split = None;
    for shift in [1, -1, 2, -2, 3, -3] {
      // r(x) = Res_y(g(x - s y), y^2 - d)
      let shifted = crate::syntax::substitute_variable(
        &g_monic,
        &expr_to_string(&var),
        &plus2(var.clone(), times2(Expr::Integer(-shift), y.clone())),
      );
      let norm = ev(
        "Expand",
        vec![call(
          "Resultant",
          vec![
            shifted,
            plus2(pow2(y.clone(), Expr::Integer(2)), Expr::Integer(-d)),
            y.clone(),
          ],
        )],
      )?;
      let derivative = ev("D", vec![norm.clone(), var.clone()])?;
      let common = ev("PolynomialGCD", vec![norm.clone(), derivative])?;
      if !matches!(ev("Exponent", vec![common, var.clone()])?, Expr::Integer(0))
      {
        continue;
      }
      let Expr::List(ref norm_factors) = ev("FactorList", vec![norm])? else {
        return Ok(None);
      };
      let shift_elt: qf::Elt = (
        (num_bigint::BigInt::zero(), num_bigint::BigInt::one()),
        (num_bigint::BigInt::from(shift), num_bigint::BigInt::one()),
      );
      let mut parts = Vec::new();
      let mut scales = num_bigint::BigInt::one();
      for nf in norm_factors {
        let Expr::List(nfe) = nf else {
          return Ok(None);
        };
        let Some(r_poly) = rational_poly(&nfe[0])? else {
          return Ok(None);
        };
        if r_poly.len() <= 1 {
          continue;
        }
        // h = gcd(g(x), r_j(x + s Sqrt[d])), monic.
        let back = qf::shift(d, &r_poly, &shift_elt);
        let mut h = qf::gcd(d, &g_poly, &back);
        let hd = h.len() as i128 - 1;
        // Over a real field: negate when the Sqrt[d] part's leading
        // coefficient is negative.
        let mut negated = false;
        if d > 0
          && let Some(b_lead) = h.iter().rev().find(|c| !c.1.0.is_zero())
          && b_lead.1.0.is_negative()
        {
          h = h.iter().map(qf::neg).collect();
          negated = true;
        }
        if !monic {
          // The factors have whole coefficients; the numbers taken out for
          // that go into the content.
          let (whole, scale) = qf::cleared(&h);
          h = whole;
          scales *= scale;
        }
        parts.push((to_expr(&h)?, hd, negated));
      }
      if parts.iter().map(|(_, d, _)| d).sum::<i128>() != deg {
        return Ok(None);
      }
      // In the canonical order Times puts them in (-I + x before I + x).
      crate::functions::list_helpers_ast::stable_sort_by(
        &mut parts,
        |(a, _, _), (b, _, _)| {
          crate::functions::list_helpers_ast::canonical_cmp(a, b)
        },
      );
      split = Some((parts, scales));
      break;
    }
    let Some((parts, scales)) = split else {
      return Ok(None);
    };
    if !monic {
      if parts.len() == 1 {
        factors.push((g.clone(), e.clone()));
        continue;
      }
      if d == -1 {
        return Ok(None);
      }
      constants.push(Expr::List(
        vec![rat_expr(&qf::rat(lead.0, lead.1 * scales)), e.clone()].into(),
      ));
    }
    for (h, _, negated) in parts {
      if negated && matches!(e, Expr::Integer(k) if k % 2 != 0) {
        sign_flips += 1;
      }
      factors.push((h, e.clone()));
    }
  }
  if sign_flips % 2 == 1 {
    constants.insert(
      0,
      Expr::List(vec![Expr::Integer(-1), Expr::Integer(1)].into()),
    );
  }
  Ok(Some((constants, factors)))
}

/// Whether `e` contains a square root (an algebraic number such as Sqrt[2]).
fn contains_sqrt(e: &Expr) -> bool {
  match e {
    Expr::FunctionCall { name, args } => {
      (name == "Power"
        && args.len() == 2
        && matches!(&args[1], Expr::FunctionCall { name: r, .. } if r == "Rational"))
        || name == "Sqrt"
        || args.iter().any(contains_sqrt)
    }
    Expr::List(items) => items.iter().any(contains_sqrt),
    Expr::BinaryOp { left, right, .. } => {
      contains_sqrt(left) || contains_sqrt(right)
    }
    Expr::UnaryOp { operand, .. } => contains_sqrt(operand),
    _ => false,
  }
}

/// Whether `e` contains the imaginary unit or a complex number.
fn contains_complex(e: &Expr) -> bool {
  match e {
    Expr::Identifier(s) => s == "I",
    Expr::FunctionCall { name, args } => {
      name == "Complex" || args.iter().any(contains_complex)
    }
    Expr::List(items) => items.iter().any(contains_complex),
    Expr::BinaryOp { left, right, .. } => {
      contains_complex(left) || contains_complex(right)
    }
    Expr::UnaryOp { operand, .. } => contains_complex(operand),
    _ => false,
  }
}

/// `(base, n)` for `base^n` with `base` a sum and `n` an integer above 1.
fn positive_integer_power_of_sum(e: &Expr) -> Option<(Expr, Expr)> {
  let (base, exponent) = match e {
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
  let above_one = match exponent {
    Expr::Integer(n) => *n > 1,
    Expr::BigInteger(n) => n.sign() == num_bigint::Sign::Plus,
    _ => false,
  };
  let is_sum = matches!(base, Expr::FunctionCall { name, .. } if name == "Plus")
    || matches!(
      base,
      Expr::BinaryOp {
        op: BinaryOperator::Plus | BinaryOperator::Minus,
        ..
      }
    );
  (above_one && is_sum && rational_polynomial(base))
    .then(|| (base.clone(), exponent.clone()))
}

/// Whether `e` is built from symbols and rational numbers by `Plus`,
/// `Times` and non-negative integer powers: a polynomial with rational
/// coefficients, whose factors are those of its expansion. (A radical or
/// `I` is factored over the integers by expanding instead.)
fn rational_polynomial(e: &Expr) -> bool {
  match e {
    Expr::Integer(_) | Expr::BigInteger(_) => true,
    Expr::Identifier(s) => s != "I",
    Expr::FunctionCall { name, args } => match name.as_str() {
      "Rational" => true,
      "Plus" | "Times" => args.iter().all(rational_polynomial),
      "Power" if args.len() == 2 => {
        matches!(&args[1], Expr::Integer(n) if *n >= 0)
          && rational_polynomial(&args[0])
      }
      _ => false,
    },
    Expr::BinaryOp { op, left, right } => match op {
      BinaryOperator::Plus | BinaryOperator::Minus | BinaryOperator::Times => {
        rational_polynomial(left) && rational_polynomial(right)
      }
      BinaryOperator::Divide => {
        rational_polynomial(left)
          && matches!(right.as_ref(), Expr::Integer(n) if *n != 0)
      }
      BinaryOperator::Power => {
        matches!(right.as_ref(), Expr::Integer(n) if *n >= 0)
          && rational_polynomial(left)
      }
      _ => false,
    },
    Expr::UnaryOp {
      op: UnaryOperator::Minus,
      operand,
    } => rational_polynomial(operand),
    _ => false,
  }
}

fn factor_ast_impl(args: &[Expr]) -> Result<Expr, InterpreterError> {
  // Factor[poly, GaussianIntegers -> True] factors over Q(I), and
  // Factor[poly, Extension -> Sqrt[d]] over Q(Sqrt[d]).
  if args.len() == 2
    && let Some(d) = quadratic_extension_option(&args[1])
  {
    if crate::functions::math_ast::expr_to_rational(&args[0]).is_some() {
      return Ok(args[0].clone());
    }
    if has_foreign_number(&args[0], Some(d)) {
      return factor_ast(&args[..1]);
    }
    if d == -1
      && let Some(factored) =
        super::gaussian_factor::factored_fraction(&args[0])
    {
      return factored;
    }
    // Nothing comes apart.
    if d == -1 && contains_complex(&args[0]) {
      return crate::evaluator::evaluate_expr_to_expr(&expand_and_combine(
        &args[0],
      ));
    }
    let Some((constants, factors)) =
      quadratic_extension_factor_list(&args[0], d)?
    else {
      return Ok(unevaluated("Factor", args));
    };
    let mut product: Vec<Expr> = constants
      .iter()
      .filter_map(|c| match c {
        Expr::List(ce) => Some(pow2(ce[0].clone(), ce[1].clone())),
        _ => None,
      })
      .collect();
    product.extend(factors.into_iter().map(|(h, e)| pow2(h, e)));
    return crate::evaluator::evaluate_expr_to_expr(&times(product));
  }
  // Factor[poly, Modulus -> p] factors over GF(p); inputs the modular
  // engine cannot handle (multivariate, symbolic) stay unevaluated.
  if args.len() == 2 {
    if let Some(p) = extract_modulus_option(&args[1]) {
      return match super::factor_modulus(&args[0], p)? {
        Some(e) => Ok(e),
        None => Ok(unevaluated("Factor", args)),
      };
    }
    return Ok(unknown_option_fallback("Factor", args));
  }
  if args.len() != 1 {
    return Err(InterpreterError::EvaluationError(
      "Factor expects exactly 1 argument".into(),
    ));
  }

  // Thread over List
  if let Expr::List(items) = &args[0] {
    let results: Result<Vec<Expr>, InterpreterError> = items
      .iter()
      .map(|item| factor_ast(std::slice::from_ref(item)))
      .collect();
    return Ok(Expr::List(results?.into()));
  }

  // Thread over the statements and values that hold expressions.
  if let Some(threaded) = super::through_statements(&args[0], &|e| {
    factor_ast(std::slice::from_ref(e))
  }) {
    return crate::evaluator::evaluate_expr_to_expr(&threaded?);
  }

  // A complex number has no content to take out.
  if try_extract_complex_exact(&args[0]).is_some_and(|(_, im)| im.0 != 0) {
    return Ok(args[0].clone());
  }

  // A complex number makes the Gaussian integers the ring of coefficients.
  if contains_complex(&args[0])
    && let Some(factored) = super::gaussian_factor::factored_fraction(&args[0])
  {
    return factored;
  }

  // A positive integer power of a sum factors as its base does: expanding
  // `(x - 1)^100000` first never finished (and `(x - 1)^2^63` cannot be
  // expanded at all), while the factors of `b^n` are those of `b`, each
  // raised to the n-th power.
  if let Some((base, exponent)) = positive_integer_power_of_sum(&args[0]) {
    // Each factor of FactorList (the content with its sign included) is
    // raised on its own: `(1 - x)^3` is `-(-1 + x)^3`, as the expanded
    // polynomial factors.
    let listed = factor_list_ast(&[base])?;
    let Expr::List(pairs) = &listed else {
      return Ok(unevaluated("Factor", args));
    };
    let mut factors = Vec::with_capacity(pairs.len());
    for pair in pairs {
      let Expr::List(fe) = pair else {
        return Ok(unevaluated("Factor", args));
      };
      let [factor, multiplicity] = &fe[..] else {
        return Ok(unevaluated("Factor", args));
      };
      let power = crate::evaluator::evaluate_function_call_ast(
        "Times",
        &[multiplicity.clone(), exponent.clone()],
      )?;
      factors.push(pow2(factor.clone(), power));
    }
    return crate::evaluator::evaluate_expr_to_expr(&times(factors));
  }

  // Thread over Comparison / Equal / Inequality: factor each operand.
  if let Expr::Comparison {
    operands,
    operators,
  } = &args[0]
  {
    let factored: Result<Vec<Expr>, InterpreterError> = operands
      .iter()
      .map(|o| factor_ast(std::slice::from_ref(o)))
      .collect();
    return Ok(Expr::Comparison {
      operands: factored?,
      operators: operators.clone(),
    });
  }

  // Handle rational expressions: factor numerator and denominator separately.
  // This matches Wolfram's behavior where Factor[p/q] = Factor[p]/Factor[q].
  {
    let (num, den) = super::together::extract_num_den(&args[0]);
    if !matches!(&den, Expr::Integer(1)) {
      let factored_num = factor_ast(&[num])?;
      let factored_den = factor_ast(&[den])?;
      return crate::evaluator::evaluate_expr_to_expr(&div2(
        factored_num,
        factored_den,
      ));
    }
  }

  // A univariate polynomial with machine-number coefficients factors
  // numerically over the reals (see `factor_inexact`).
  // (Internal callers only see the univariate split: the multivariate
  // normalization `1.*(1. + 1.*x*y)` is not a factorization.)
  if let Some(factored) = factor_inexact(&args[0], false)? {
    return crate::evaluator::evaluate_expr_to_expr(&factored);
  }

  // Combine fractions in a Plus before factoring. Wolfram's `Factor` puts
  // sums of rational terms over a common denominator first (so e.g.
  // `Factor[1/x + 1/y] = (x + y)/(x*y)`); without this, we'd return the
  // unmodified Plus. Detect by checking whether any Plus term has a
  // non-trivial denominator, and only run Together if it actually changed
  // the structure (avoids re-factoring loops on plain polynomial sums).
  let plus_terms: Option<Vec<&Expr>> = match &args[0] {
    Expr::FunctionCall { name, args: pa } if name == "Plus" => {
      Some(pa.iter().collect())
    }
    Expr::BinaryOp {
      op: BinaryOperator::Plus,
      left,
      right,
    } => Some(vec![left.as_ref(), right.as_ref()]),
    _ => None,
  };
  let mut combined_polynomial: Option<Expr> = None;
  if let Some(terms) = plus_terms
    && terms.iter().any(|t| {
      let (_, d) = super::together::extract_num_den(t);
      !matches!(&d, Expr::Integer(1)) || expr_has_negative_var_power(t)
    })
  {
    let combined = super::together::together_expr(&args[0]);
    crate::evaluator::check_limits()?;
    let (num, den) = super::together::extract_num_den(&combined);
    if !matches!(&den, Expr::Integer(1)) {
      let factored_num = factor_ast(&[num])?;
      let factored_den = factor_ast(&[den])?;
      return crate::evaluator::evaluate_expr_to_expr(&div2(
        factored_num,
        factored_den,
      ));
    }
    // The denominators cancelled completely (`1/(x-1) - 1/(x+1) +
    // 2/(1-x^2)` is 0): what is left is a polynomial, so factor that
    // rather than the original sum of fractions.
    combined_polynomial = Some(num);
  }
  let input = combined_polynomial.as_ref().unwrap_or(&args[0]);

  // First expand to canonical form. The native factorers below do not
  // poll resource limits, so an exhausted `TimeConstrained` aborts here.
  let expanded = expand_and_combine(input);
  crate::evaluator::check_limits()?;

  // If expansion produced Laurent terms — negative powers of a variable, e.g.
  // `a/b + a/c` from `a (1/b + 1/c)` — the polynomial factorers below assume a
  // true polynomial and silently drop the `1/(b c)` (returning `a (b + c)`).
  // Combine over a common denominator first and factor numerator/denominator
  // separately, matching Wolfram's `Factor[p/q] = Factor[p]/Factor[q]`.
  if expr_has_negative_var_power(&expanded) {
    let combined = super::together::together_expr(&expanded);
    crate::evaluator::check_limits()?;
    let (num, den) = super::together::extract_num_den(&combined);
    if !matches!(&den, Expr::Integer(1)) {
      let factored_num = factor_ast(&[num])?;
      let factored_den = factor_ast(&[den])?;
      return crate::evaluator::evaluate_expr_to_expr(&div2(
        factored_num,
        factored_den,
      ));
    }
  }

  // Collect all variables
  let mut vars = std::collections::HashSet::new();
  collect_variables(&expanded, &mut vars);
  if vars.is_empty() {
    return Ok(expanded); // constant — return as is
  }
  // A single monomial term (constant × product of variable powers) has no
  // nontrivial polynomial factorization — Factor returns it unchanged. Handle
  // this before the multivariate path, which would otherwise drop the sign of
  // the coefficient when pulling out its content (e.g. Factor[-2 a x] gave
  // `2 a x`). The imaginary unit parses as Identifier("I"), so `-2 I x` is a
  // two-"variable" monomial that hit exactly this bug.
  if collect_additive_terms(&expanded).len() == 1 {
    return crate::quietly(|| {
      crate::evaluator::evaluate_expr_to_expr(&expanded)
    });
  }
  if vars.len() > 1 {
    // Multivariate polynomial — try Kronecker substitution
    return Ok(factor_multivariate(&expanded));
  }
  let var = vars.into_iter().next().unwrap();

  // Extract integer coefficients; anything else (rational coefficients,
  // non-polynomial atoms such as Sin[x]) goes through the general engine.
  let Some(coeffs) = extract_poly_coeffs(&expanded, &var) else {
    return Ok(factor_multivariate(&expanded));
  };
  // The `i128` engine multiplies coefficients together (derivatives,
  // remainder sequences, Hensel lifting), so a coefficient beyond the
  // `i64` range can overflow it. Those go through the big-integer engine.
  if coeffs.iter().any(|c| c.unsigned_abs() > i64::MAX as u128) {
    return Ok(factor_multivariate(&expanded));
  }

  // Factor out GCD of coefficients
  let gcd_coeff = coeffs
    .iter()
    .copied()
    .filter(|&c| c != 0)
    .fold(0i128, gcd_i128);
  if gcd_coeff == 0 {
    return Ok(Expr::Integer(0));
  }

  let reduced_coeffs: Vec<i128> =
    coeffs.iter().map(|c| c / gcd_coeff).collect();

  // Factor out leading negative
  let (sign, reduced_coeffs) = if reduced_coeffs.last().is_some_and(|&c| c < 0)
  {
    (
      -1i128,
      reduced_coeffs.iter().map(|c| -c).collect::<Vec<_>>(),
    )
  } else {
    (1, reduced_coeffs)
  };
  let overall = gcd_coeff * sign;

  // Factor the monic-ish polynomial
  let factors = factor_integer_poly(&reduced_coeffs, &var);

  // Build the polynomial factor expressions, grouping identical factors into
  // powers: (1+x)*(1+x) → (1+x)^2.
  let poly_factor_exprs: Vec<Expr> = if factors.is_empty() {
    vec![coeffs_to_expr(&reduced_coeffs, &var)]
  } else {
    let mut grouped: Vec<(Expr, i128)> = Vec::new();
    for f in &factors {
      let key = expr_to_string(f);
      if let Some(entry) =
        grouped.iter_mut().find(|(e, _)| expr_to_string(e) == key)
      {
        entry.1 += 1;
      } else {
        grouped.push((f.clone(), 1));
      }
    }
    grouped
      .into_iter()
      .map(|(factor, count)| {
        if count == 1 {
          factor
        } else {
          pow2(factor, Expr::Integer(count))
        }
      })
      .collect()
  };

  // The polynomial part is genuinely factored only when it splits into more
  // than one factor (multiple distinct factors or a repeated power).
  let poly_factored = poly_factor_exprs.len() > 1
    || matches!(
      poly_factor_exprs.first(),
      Some(Expr::BinaryOp {
        op: BinaryOperator::Power,
        ..
      })
    );

  // When only a unit sign was extracted (overall == ±1) and the polynomial
  // didn't factor, wolframscript returns the expanded polynomial unchanged.
  if !poly_factored && (overall == 1 || overall == -1) {
    return Ok(expanded);
  }

  let product = build_product(poly_factor_exprs.clone());

  // overall == -1: wolframscript negates the whole factored product,
  // e.g. -((2 + x)*(3 + x)) and -(1 + x)^2.
  if overall == -1 {
    return Ok(neg1(product));
  }

  // overall == 1: just the factored product.
  if overall == 1 {
    return Ok(product);
  }

  // Any other integer content (e.g. 2, -2): flat content * factor1 * factor2.
  let mut result_factors: Vec<Expr> = vec![Expr::Integer(overall)];
  result_factors.extend(poly_factor_exprs);
  Ok(build_product(result_factors))
}

/// True when `expr` contains a `Power[base, n]` with a negative exponent whose
/// base mentions a variable (i.e. a genuine `1/var…` Laurent term, not a pure
/// numeric reciprocal like `1/2`). Used to route non-polynomial inputs through
/// Together before the polynomial factorers run.
fn expr_has_negative_var_power(expr: &Expr) -> bool {
  fn is_negative_exp(exp: &Expr) -> bool {
    matches!(exp, Expr::Integer(n) if *n < 0)
      || matches!(
        exp,
        Expr::UnaryOp {
          op: UnaryOperator::Minus,
          ..
        }
      )
  }
  // Any non-numeric base counts, also one without a symbol in it
  // (`Subscript["s", 1]`).
  fn base_has_var(base: &Expr) -> bool {
    !crate::functions::predicate_ast::is_numeric_q(base)
  }
  match expr {
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      left,
      right,
    } => {
      (is_negative_exp(right) && base_has_var(left))
        || expr_has_negative_var_power(left)
    }
    Expr::FunctionCall { name, args } if name == "Power" && args.len() == 2 => {
      (is_negative_exp(&args[1]) && base_has_var(&args[0]))
        || expr_has_negative_var_power(&args[0])
    }
    Expr::BinaryOp { left, right, .. } => {
      expr_has_negative_var_power(left) || expr_has_negative_var_power(right)
    }
    Expr::UnaryOp { operand, .. } => expr_has_negative_var_power(operand),
    Expr::FunctionCall { args, .. } => {
      args.iter().any(expr_has_negative_var_power)
    }
    Expr::List(items) => items.iter().any(expr_has_negative_var_power),
    _ => false,
  }
}

/// Factor an integer polynomial given as coefficients.
/// Returns a list of factor expressions, or empty if can't factor.
pub fn factor_integer_poly(coeffs: &[i128], var: &str) -> Vec<Expr> {
  // Remove trailing zeros (factor out x^k)
  let leading_zeros = coeffs.iter().take_while(|&&c| c == 0).count();
  let trimmed = &coeffs[leading_zeros..];

  let mut factors: Vec<Expr> = Vec::new();

  // Add x factor for each leading zero (x^k = x * x * ... * x)
  for _ in 0..leading_zeros {
    factors.push(id_expr(var));
  }

  if trimmed.len() <= 1 {
    // Constant or empty
    if trimmed.len() == 1 && trimmed[0] != 1 {
      factors.push(Expr::Integer(trimmed[0]));
    }
    return factors;
  }

  // Try to find rational roots and factor
  let mut remaining = trimmed.to_vec();

  loop {
    if remaining.len() <= 1 {
      break;
    }
    if remaining.len() == 2 {
      // Linear: ax + b → (b + a*x) but represented as canonical form
      factors.push(linear_to_expr(remaining[0], remaining[1], var));
      break;
    }

    // Try rational root theorem
    let root_search = rational_root_search_is_cheap(&remaining);
    if let Some(root) =
      root_search.then(|| find_integer_root(&remaining)).flatten()
    {
      // Factor out (x - root) which in canonical form is (root_neg + x) → (-root + x)
      factors.push(plus2(Expr::Integer(-root), id_expr(var)));
      remaining = divide_by_root(&remaining, root);
    } else {
      // No integer root. Try a non-integer rational root p/q: factor out the
      // primitive linear (q*x - p) and divide it out, e.g.
      // 6x^2+11x+3 -> (2x+3)(3x+1).
      if let Some((p, q)) = root_search
        .then(|| find_rational_root(&remaining))
        .flatten()
      {
        let linear = vec![-p, q]; // -p + q*x  ==  q*x - p
        if let Some((quot, rem)) = poly_div(&remaining, &linear)
          && rem == [0]
        {
          factors.push(linear_to_expr(-p, q, var));
          remaining = quot;
          continue;
        }
      }
      // Can't find more rational roots — try polynomial trial division
      let sub_factors = try_factor_no_rational_roots(&remaining, var);
      if sub_factors.is_empty() {
        if remaining != [1] {
          factors.push(coeffs_to_expr(&remaining, var));
        }
      } else {
        factors.extend(sub_factors);
      }
      break;
    }
  }

  // Sort factors by: leading coefficient, then constant term, then degree,
  // then string representation. wolframscript orders non-monic factors by
  // their leading coefficient first (e.g. (2x+3)(3x+1)); for monic factors
  // the leading coefficient ties at 1, so the constant-term ordering below
  // is unchanged.
  factors.sort_by(|a, b| {
    let la = factor_leading_coeff(a, var);
    let lb = factor_leading_coeff(b, var);
    let ca = factor_constant_term(a);
    let cb = factor_constant_term(b);
    la.cmp(&lb)
      .then_with(|| ca.cmp(&cb))
      .then_with(|| factor_degree(a).cmp(&factor_degree(b)))
      .then_with(|| {
        // For same degree, sort by number of terms (fewer terms first)
        factor_term_count(a).cmp(&factor_term_count(b))
      })
      .then_with(|| {
        // For same degree and term count, sort by first non-constant coefficient
        factor_first_nonconst_coeff(a).cmp(&factor_first_nonconst_coeff(b))
      })
      .then_with(|| expr_to_string(a).cmp(&expr_to_string(b)))
  });

  factors
}

/// Get the constant term of a factor expression for sorting.
/// Recursively descends into the leftmost leaf of Plus chains.
fn factor_constant_term(expr: &Expr) -> i128 {
  match expr {
    Expr::Integer(n) => *n,
    Expr::Identifier(_) => 0, // x has constant term 0
    Expr::BinaryOp {
      op: BinaryOperator::Plus,
      left,
      ..
    } => {
      // Recurse into left child to find the constant term
      factor_constant_term(left)
    }
    _ => 0,
  }
}

/// Get the degree of a factor expression for sorting.
fn factor_degree(expr: &Expr) -> usize {
  let s = expr_to_string(expr);
  // Count the highest power of the variable
  // Look for x^N patterns
  let mut max_deg = 0usize;
  for cap in s.split('^') {
    // After '^', try to parse the number
    if let Ok(n) = cap
      .chars()
      .take_while(char::is_ascii_digit)
      .collect::<String>()
      .parse::<usize>()
      && n > max_deg
    {
      max_deg = n;
    }
  }
  // If no power found but contains a variable, degree is 1
  if max_deg == 0 && s.chars().any(|c| c.is_ascii_lowercase()) {
    max_deg = 1;
  }
  max_deg
}

/// Count the number of additive terms in a factor expression for sorting.
fn factor_term_count(expr: &Expr) -> usize {
  match expr {
    Expr::BinaryOp {
      op: BinaryOperator::Plus,
      left,
      right,
    } => factor_term_count(left) + factor_term_count(right),
    Expr::FunctionCall { name, args } if name == "Plus" => {
      args.iter().map(factor_term_count).sum()
    }
    _ => 1,
  }
}

/// Leading coefficient (coefficient of the highest power of `var`) of a factor.
/// Used as the primary sort key so non-monic factors order by leading
/// coefficient like wolframscript; returns 0 for non-polynomial factors.
fn factor_leading_coeff(expr: &Expr, var: &str) -> i128 {
  crate::functions::polynomial_ast::simplify::extract_poly_coeffs(expr, var)
    .and_then(|c| c.last().copied())
    .unwrap_or(0)
}

/// Get the first non-constant coefficient of a factor expression for sorting.
/// This finds the coefficient of the lowest-degree non-constant term.
fn factor_first_nonconst_coeff(expr: &Expr) -> i128 {
  // Convert the expression back to string and parse the first non-constant term's sign
  let s = expr_to_string(expr);
  // Find the first term with a variable (after the constant)
  // Parse the sign: look for first occurrence of the variable
  // The pattern will be like "1 + x", "1 - x", "1 + x^5", "1 - x^5"
  // After "1", look for " + " or " - " before the variable
  let parts: Vec<&str> =
    s.splitn(2, |c: char| c.is_ascii_lowercase()).collect();
  if parts.len() < 2 {
    return 0;
  }
  let prefix = parts[0].trim_end();
  if prefix.ends_with('+') || prefix.ends_with("+ ") {
    1
  } else if prefix.ends_with('-') || prefix.ends_with("- ") {
    -1
  } else if prefix.ends_with('*') {
    // coefficient * variable — extract the number before *
    let before_star = prefix.trim_end_matches('*').trim();
    // Find the last number in this prefix
    let num_str: String = before_star
      .chars()
      .rev()
      .take_while(|c| c.is_ascii_digit() || *c == '-')
      .collect::<String>()
      .chars()
      .rev()
      .collect();
    num_str.parse().unwrap_or(0)
  } else {
    0
  }
}

/// Build a linear expression from coefficients: c0 + c1*x
fn linear_to_expr(c0: i128, c1: i128, var: &str) -> Expr {
  if c1 == 1 {
    if c0 == 0 {
      id_expr(var)
    } else {
      plus2(Expr::Integer(c0), id_expr(var))
    }
  } else {
    let var_part = times2(Expr::Integer(c1), id_expr(var));
    if c0 == 0 {
      var_part
    } else {
      plus2(Expr::Integer(c0), var_part)
    }
  }
}

/// Find an integer root of polynomial with given coefficients.
/// Uses rational root theorem: possible roots are ±(factors of c0) / (factors of leading coeff).
pub fn find_integer_root(coeffs: &[i128]) -> Option<i128> {
  if coeffs.is_empty() {
    return None;
  }
  let c0 = coeffs[0]; // constant term
  let lead = coeffs[coeffs.len() - 1]; // leading coefficient

  if c0 == 0 {
    return Some(0);
  }

  // Get divisors of c0 and lead
  let c0_divs = integer_divisors(c0.abs());
  let lead_divs = integer_divisors(lead.abs());

  let bound = root_magnitude_bound(coeffs);
  for &p in &c0_divs {
    for &q in &lead_divs {
      // Try root = p/q (only if it's an integer)
      if p % q == 0 {
        let root = p / q;
        if root as f64 > bound {
          continue;
        }
        if evaluate_poly(coeffs, root) == 0 {
          return Some(root);
        }
        if evaluate_poly(coeffs, -root) == 0 {
          return Some(-root);
        }
      }
    }
  }
  None
}

/// Whether trying every candidate root `±p/q` (p dividing the constant
/// term, q the leading coefficient) is affordable. Coefficients with many
/// divisors give millions of candidates; Zassenhaus, which covers these
/// degrees, finds the linear factors directly instead.
fn rational_root_search_is_cheap(coeffs: &[i128]) -> bool {
  const MAX_CANDIDATES: usize = 4096;
  let deg = coeffs.len().saturating_sub(1);
  if !(2..=24).contains(&deg) || coeffs[0] == 0 {
    return true;
  }
  let lead = coeffs[deg];
  // A root p/q has |p| <= bound * |q| <= bound * |lead|.
  let p_limit = root_magnitude_bound(coeffs) * lead.abs() as f64;
  integer_divisors(coeffs[0].abs())
    .iter()
    .filter(|p| **p as f64 <= p_limit)
    .count()
    .saturating_mul(integer_divisors(lead.abs()).len())
    <= MAX_CANDIDATES
}

/// Fujiwara's bound on the magnitude of every root of the polynomial
/// `coeffs` (index = degree): `2 max(|a_(n-k)/a_n|^(1/k), |a_0/(2 a_n)|^(1/n))`.
/// Candidate rational roots beyond it need not be tried.
fn root_magnitude_bound(coeffs: &[i128]) -> f64 {
  let n = coeffs.len().saturating_sub(1);
  if n == 0 || coeffs[n] == 0 {
    return f64::INFINITY;
  }
  let lead = coeffs[n].abs() as f64;
  let mut m: f64 = 0.0;
  for k in 1..=n {
    let mut ratio = coeffs[n - k].abs() as f64 / lead;
    if k == n {
      ratio /= 2.0;
    }
    m = m.max(ratio.powf(1.0 / k as f64));
  }
  // A little slack for the rounding of the powers.
  2.0 * m * (1.0 + 1e-9) + 1e-9
}

/// q^deg * poly(p/q) = Σ coeffs[i] * p^i * q^(deg-i). This is 0 exactly when
/// p/q is a root. Returns None on overflow.
fn poly_value_scaled(coeffs: &[i128], p: i128, q: i128) -> Option<i128> {
  let deg = coeffs.len().checked_sub(1)?;
  let mut total: i128 = 0;
  for (i, &c) in coeffs.iter().enumerate() {
    let pi = p.checked_pow(i as u32)?;
    let qj = q.checked_pow((deg - i) as u32)?;
    total = total.checked_add(c.checked_mul(pi)?.checked_mul(qj)?)?;
  }
  Some(total)
}

/// Rational-root theorem for a non-integer root p/q (q > 1, gcd(p,q)=1).
/// Integer roots are handled separately by `find_integer_root`.
fn find_rational_root(coeffs: &[i128]) -> Option<(i128, i128)> {
  if coeffs.len() < 2 {
    return None;
  }
  let c0 = coeffs[0];
  let lead = coeffs[coeffs.len() - 1];
  if c0 == 0 || lead == 0 {
    return None;
  }
  let bound = root_magnitude_bound(coeffs);
  for &q in &integer_divisors(lead.abs()) {
    if q <= 1 {
      continue; // q == 1 would be an integer root
    }
    for &p in &integer_divisors(c0.abs()) {
      if gcd_i128(p, q) != 1 || p as f64 > bound * q as f64 {
        continue;
      }
      for pn in [p, -p] {
        if poly_value_scaled(coeffs, pn, q) == Some(0) {
          return Some((pn, q));
        }
      }
    }
  }
  None
}

/// Evaluate polynomial at integer x.
pub fn evaluate_poly(coeffs: &[i128], x: i128) -> i128 {
  let mut result: i128 = 0;
  let mut power: i128 = 1;
  for &c in coeffs {
    result = result
      .checked_add(c.checked_mul(power).unwrap_or(i128::MAX))
      .unwrap_or(i128::MAX);
    if result == i128::MAX {
      return result; // overflow guard
    }
    power = power.checked_mul(x).unwrap_or(i128::MAX);
  }
  result
}

/// Divisor lists computed so far, keyed by the number they belong to.
///
/// The rational-root search asks for the divisors of the same coefficient
/// once per candidate root, and a `Simplify` over an expression with big
/// rational coefficients — the exact probe points a `Limit` walks toward
/// its target, for one — repeats that for every subexpression it rewrites.
/// One `Limit[(z - 1) Zeta[z], z -> 1]` asked for the divisors of the same
/// seventeen 11-to-35-digit numbers 800 times over, and each miss walks a
/// million trial divisions of a 128-bit integer.
fn divisor_cache(
  n: i128,
  compute: impl FnOnce(i128) -> Vec<i128>,
) -> Vec<i128> {
  use std::cell::RefCell;
  use std::collections::HashMap;

  /// Entries kept before the cache is dropped. The numbers come from the
  /// expression being simplified, so an unbounded cache would grow with a
  /// long-running session rather than with the work at hand.
  const CAPACITY: usize = 1024;

  thread_local! {
    static CACHE: RefCell<HashMap<i128, Vec<i128>>> =
      RefCell::new(HashMap::new());
  }
  if let Some(hit) = CACHE.with(|cache| cache.borrow().get(&n).cloned()) {
    return hit;
  }
  let divisors = compute(n);
  CACHE.with(|cache| {
    let mut cache = cache.borrow_mut();
    if cache.len() >= CAPACITY {
      cache.clear();
    }
    cache.insert(n, divisors.clone());
  });
  divisors
}

/// Get all positive divisors of n.
fn integer_divisors(n: i128) -> Vec<i128> {
  divisor_cache(n, integer_divisors_uncached)
}

/// [`integer_divisors`] without the memoization.
fn integer_divisors_uncached(n: i128) -> Vec<i128> {
  // Trial division stops here rather than at `sqrt(n)`: a `Simplify` inside a
  // rule-based integration reaches this with 25-digit coefficients, and
  // walking every integer below their square root never finishes. Whatever
  // is left after the small primes counts as one further prime factor — the
  // list is then complete unless that leftover is itself composite, and a
  // rational root built from its inner factors is missed, which only leaves
  // the polynomial unfactored.
  const TRIAL_LIMIT: i128 = 1 << 20;
  if n == 0 {
    return vec![1];
  }
  let mut rest = n.abs();
  let mut factors: Vec<(i128, u32)> = Vec::new();
  let mut p = 2i128;
  while p <= TRIAL_LIMIT && p.saturating_mul(p) <= rest {
    // Trial division of a number that fits in 64 bits is a single machine
    // instruction; of one that does not, a called-out software routine an
    // order of magnitude slower. Most of the million steps below divide a
    // remainder that has long since shrunk into 64 bits, so take that path
    // whenever it applies.
    let divides = match (u64::try_from(rest), u64::try_from(p)) {
      (Ok(rest64), Ok(p64)) => rest64 % p64 == 0,
      _ => rest % p == 0,
    };
    if divides {
      let mut multiplicity = 0;
      while rest % p == 0 {
        rest /= p;
        multiplicity += 1;
      }
      factors.push((p, multiplicity));
    }
    p += if p == 2 { 1 } else { 2 };
  }
  if rest > 1 {
    factors.push((rest, 1));
  }
  let mut divs = vec![1i128];
  for (prime, multiplicity) in factors {
    let base = divs.clone();
    let mut power = 1i128;
    for _ in 0..multiplicity {
      let Some(next) = power.checked_mul(prime) else {
        break;
      };
      power = next;
      divs.extend(base.iter().filter_map(|d| d.checked_mul(power)));
    }
  }
  divs.sort_unstable();
  divs.dedup();
  divs
}

/// Divide polynomial by (x - root) using synthetic division.
pub fn divide_by_root(coeffs: &[i128], root: i128) -> Vec<i128> {
  // coeffs[i] = coefficient of x^i, so coeffs = [c0, c1, c2, ...]
  // We need to divide by (x - root)
  let n = coeffs.len();
  if n <= 1 {
    return vec![];
  }
  let mut result = vec![0i128; n - 1];
  // Synthetic division: work from highest power down
  result[n - 2] = coeffs[n - 1];
  for i in (0..n - 2).rev() {
    result[i] = coeffs[i + 1] + root * result[i + 1];
  }
  result
}

/// Polynomial long division: divide `num` by `den`.
/// Returns (quotient, remainder) as coefficient vectors.
/// Coefficients are stored as [c0, c1, c2, ...] (c_i is coefficient of x^i).
/// Only works when division is exact over integers (remainder should be zero for our use).
pub fn poly_div(num: &[i128], den: &[i128]) -> Option<(Vec<i128>, Vec<i128>)> {
  let n = num.len();
  let m = den.len();
  if m == 0 || m > n {
    return None;
  }
  let lead_den = *den.last().unwrap();
  if lead_den == 0 {
    return None;
  }

  let mut rem = num.to_vec();
  let quot_len = n - m + 1;
  let mut quot = vec![0i128; quot_len];

  for i in (0..quot_len).rev() {
    if rem[i + m - 1] % lead_den != 0 {
      // Not exactly divisible over integers
      return None;
    }
    let coeff = rem[i + m - 1] / lead_den;
    quot[i] = coeff;
    for j in 0..m {
      // Bail out (rather than panic) if an intermediate product overflows;
      // the caller treats `None` as "not exactly divisible over integers".
      let prod = coeff.checked_mul(den[j])?;
      rem[i + j] = rem[i + j].checked_sub(prod)?;
    }
  }

  // Trim trailing zeros from remainder
  while rem.len() > 1 && *rem.last().unwrap() == 0 {
    rem.pop();
  }

  Some((quot, rem))
}

/// Compute the n-th cyclotomic polynomial as integer coefficients.
/// Φ_1(x) = x - 1
/// Φ_n(x) = (x^n - 1) / ∏_{d|n, d<n} Φ_d(x)
fn cyclotomic_poly(n: u64) -> Vec<i128> {
  if n == 1 {
    return vec![-1, 1]; // x - 1
  }

  // Start with x^n - 1
  let mut result = vec![0i128; (n + 1) as usize];
  result[0] = -1;
  result[n as usize] = 1;

  // Divide by Φ_d(x) for all proper divisors d of n
  let divs = divisors_of(n);
  for d in divs {
    if d < n {
      let phi_d = cyclotomic_poly(d);
      if let Some((q, _)) = poly_div(&result, &phi_d) {
        result = q;
      }
    }
  }

  result
}

/// Get all divisors of n in sorted order.
fn divisors_of(n: u64) -> Vec<u64> {
  let mut divs = Vec::new();
  let mut i = 1u64;
  while i * i <= n {
    if n.is_multiple_of(i) {
      divs.push(i);
      if i != n / i {
        divs.push(n / i);
      }
    }
    i += 1;
  }
  divs.sort_unstable();
  divs
}

/// Try to factor a polynomial (with no rational roots) using polynomial trial division.
/// First tries cyclotomic factors, then Kronecker-style trial division for small degrees.
fn try_factor_no_rational_roots(coeffs: &[i128], var: &str) -> Vec<Expr> {
  let deg = coeffs.len() - 1;
  if deg <= 1 {
    return vec![];
  }

  // Try cyclotomic polynomial division:
  // Check divisors up to reasonable size
  let mut remaining = coeffs.to_vec();
  let mut factors: Vec<Vec<i128>> = Vec::new();

  // Try cyclotomic polynomials Φ_n for n up to 2*deg
  // (any cyclotomic factor of a degree-d poly has n ≤ some bound)
  let max_n = (2 * deg) as u64;
  // Collect cyclotomic polys sorted by degree (ascending) for greedy factoring
  let mut cyclo_candidates: Vec<(u64, Vec<i128>)> = Vec::new();
  for n in 2..=max_n {
    let cp = cyclotomic_poly(n);
    if cp.len() - 1 <= deg {
      cyclo_candidates.push((n, cp));
    }
  }
  // Sort by degree so we try smaller factors first
  cyclo_candidates.sort_by_key(|(_, c)| c.len());

  let mut changed = true;
  while changed {
    changed = false;
    for (_n, cp) in &cyclo_candidates {
      if cp.len() > remaining.len() {
        continue;
      }
      if let Some((q, rem)) = poly_div(&remaining, cp)
        && rem.iter().all(|&c| c == 0)
      {
        factors.push(cp.clone());
        remaining = q;
        changed = true;
        // Trim trailing zeros
        while remaining.len() > 1 && *remaining.last().unwrap() == 0 {
          remaining.pop();
        }
        if remaining.len() <= 1 {
          break;
        }
      }
    }
    if remaining.len() <= 1 {
      break;
    }
  }

  if factors.is_empty() {
    // No cyclotomic factors found — try square-free factorization first
    let sqfree = try_square_free_factor(coeffs, var);
    if !sqfree.is_empty() {
      return sqfree;
    }
    // Zassenhaus (mod-p Berlekamp + Hensel lifting) handles the general
    // square-free case; a definitive single-factor answer means the
    // polynomial is irreducible and Kronecker can be skipped.
    if let Some(zf) = super::zassenhaus::zassenhaus_int_factors(coeffs) {
      if zf.len() >= 2 {
        return zf.iter().map(|f| coeffs_to_expr(f, var)).collect();
      }
      return vec![];
    }
    // Fall back to Kronecker's method for small-degree polynomials
    return try_kronecker_factor(coeffs, var);
  }

  // We found cyclotomic factors; handle the remainder
  if remaining.len() > 2 {
    // Try square-free factorization on the remainder first
    let sub = try_square_free_factor(&remaining, var);
    if !sub.is_empty() {
      return factors
        .iter()
        .map(|f| coeffs_to_expr(f, var))
        .chain(sub)
        .collect();
    }
    // Then Zassenhaus, then Kronecker
    if let Some(zf) = super::zassenhaus::zassenhaus_int_factors(&remaining) {
      if zf.len() >= 2 {
        return factors
          .iter()
          .map(|f| coeffs_to_expr(f, var))
          .chain(zf.iter().map(|f| coeffs_to_expr(f, var)))
          .collect();
      }
      factors.push(remaining);
    } else {
      let sub = try_kronecker_factor(&remaining, var);
      if sub.is_empty() {
        factors.push(remaining);
      } else {
        return factors
          .iter()
          .map(|f| coeffs_to_expr(f, var))
          .chain(sub)
          .collect();
      }
    }
  } else if remaining.len() > 1 || (remaining.len() == 1 && remaining[0] != 1) {
    factors.push(remaining);
  }

  factors.iter().map(|f| coeffs_to_expr(f, var)).collect()
}

/// Square-free factorization: detect repeated factors using Yun's algorithm,
/// then recursively factor each square-free component.
fn try_square_free_factor(coeffs: &[i128], var: &str) -> Vec<Expr> {
  let deg = coeffs.len() - 1;
  if deg <= 2 {
    return vec![];
  }

  let sqfree_parts = yun_square_free(coeffs);

  // Check if we found any multiplicity > 1
  let has_repeated = sqfree_parts.iter().any(|(_, m)| *m > 1);
  if !has_repeated {
    return vec![];
  }

  let mut all_factors: Vec<Expr> = Vec::new();

  for (part_coeffs, multiplicity) in &sqfree_parts {
    // Recursively factor each square-free part
    let sub = factor_sub_poly(part_coeffs, var);
    if sub.is_empty() {
      // part is trivial (constant 1)
      continue;
    }
    // Add each sub-factor with the correct multiplicity
    for _ in 0..*multiplicity {
      all_factors.extend(sub.clone());
    }
  }

  if all_factors.len() > 1 {
    all_factors
  } else {
    vec![]
  }
}

/// Kronecker's method for factoring integer polynomials of small degree.
/// Try all monic integer polynomial divisors of degree 2..=deg/2
/// by evaluating at enough points to determine the candidate factor.
fn try_kronecker_factor(coeffs: &[i128], var: &str) -> Vec<Expr> {
  let deg = coeffs.len() - 1;
  if deg <= 3 {
    // For degree 2-3, if no rational roots exist, it's irreducible over Z
    return vec![];
  }

  // For degree 4+, try factoring as product of two polynomials
  // Evaluate at points 0, 1, -1, 2, -2, ...
  let max_trial_degree = deg / 2;
  if max_trial_degree > 20 {
    // Too expensive for Kronecker
    return vec![];
  }

  // Evaluate the polynomial at points 0, 1, -1, 2, -2, ... (need max_trial_degree + 1 points)
  let num_points = max_trial_degree + 1;
  let eval_points: Vec<i128> = (0..num_points as i128)
    .flat_map(|i| if i == 0 { vec![0] } else { vec![i, -i] })
    .take(num_points)
    .collect();

  let poly_vals: Vec<i128> = eval_points
    .iter()
    .map(|&x| evaluate_poly(coeffs, x))
    .collect();

  // For each trial degree d (2..=max_trial_degree), try to find a factor
  for trial_deg in 2..=max_trial_degree {
    let n_pts = trial_deg + 1;
    // Get divisors of poly value at each eval point
    let mut divisor_sets: Vec<Vec<i128>> = Vec::new();
    for i in 0..n_pts {
      let val = poly_vals[i];
      if val == 0 {
        // The trial factor also evaluates to 0 at this point
        divisor_sets.push(vec![0]);
      } else {
        let abs_divs = integer_divisors(val.abs());
        let mut divs: Vec<i128> = Vec::new();
        for &d in &abs_divs {
          divs.push(d);
          divs.push(-d);
        }
        divisor_sets.push(divs);
      }
    }

    // Try all combinations of divisor values and interpolate
    let combos = cartesian_product(&divisor_sets);
    for combo in combos {
      // Interpolate: find a polynomial of degree trial_deg with values combo at eval_points
      if let Some(factor_coeffs) =
        lagrange_interpolate_integer(&eval_points[..n_pts], &combo)
      {
        // Check if leading coeff is ±1 (monic or neg-monic) and degree matches
        if factor_coeffs.len() != trial_deg + 1 {
          continue;
        }
        let lead = *factor_coeffs.last().unwrap();
        if lead == 0 {
          continue;
        }

        // Try dividing
        if let Some((q, rem)) = poly_div(coeffs, &factor_coeffs)
          && rem.iter().all(|&c| c == 0)
        {
          // Found a factor! Recursively factor both parts
          let mut result = Vec::new();
          let sub1 = factor_sub_poly(&factor_coeffs, var);
          let sub2 = factor_sub_poly(&q, var);
          result.extend(sub1);
          result.extend(sub2);
          return result;
        }
      }
    }
  }

  vec![]
}

/// Factor a sub-polynomial by trying rational roots first, then trial division.
fn factor_sub_poly(coeffs: &[i128], var: &str) -> Vec<Expr> {
  if coeffs.len() <= 1 {
    if coeffs.len() == 1 && coeffs[0] != 1 {
      return vec![Expr::Integer(coeffs[0])];
    }
    return vec![];
  }
  if coeffs.len() == 2 {
    return vec![linear_to_expr(coeffs[0], coeffs[1], var)];
  }

  // Try rational roots first
  let mut remaining = coeffs.to_vec();
  let mut factors: Vec<Expr> = Vec::new();
  while let Some(root) = find_integer_root(&remaining) {
    factors.push(plus2(Expr::Integer(-root), id_expr(var)));
    remaining = divide_by_root(&remaining, root);
    if remaining.len() <= 1 {
      break;
    }
    if remaining.len() == 2 {
      factors.push(linear_to_expr(remaining[0], remaining[1], var));
      return factors;
    }
  }

  if remaining.len() > 1 {
    // Irreducible remainder
    factors.push(coeffs_to_expr(&remaining, var));
  }
  factors
}

/// Compute cartesian product of divisor sets (with size limit to avoid explosion).
fn cartesian_product(sets: &[Vec<i128>]) -> Vec<Vec<i128>> {
  if sets.is_empty() {
    return vec![vec![]];
  }

  // Limit total combinations to avoid exponential blowup (saturating: the
  // count itself can overflow usize for many large divisor sets).
  let mut total: usize = 1;
  for s in sets {
    total = total.saturating_mul(s.len());
    if total > 10000 {
      return vec![];
    }
  }

  let mut result = vec![vec![]];
  for set in sets {
    let mut new_result = Vec::new();
    for combo in &result {
      for &val in set {
        let mut new_combo = combo.clone();
        new_combo.push(val);
        new_result.push(new_combo);
      }
    }
    result = new_result;
  }
  result
}

/// Lagrange interpolation over integers.
/// Given points (x_i, y_i), find polynomial with integer coefficients.
/// Returns None if the interpolation doesn't yield integer coefficients.
fn lagrange_interpolate_integer(xs: &[i128], ys: &[i128]) -> Option<Vec<i128>> {
  let n = xs.len();
  if n == 0 {
    return None;
  }

  // Use the Newton form of interpolation (divided differences)
  let mut divided_diffs = ys.to_vec();

  for j in 1..n {
    for i in (j..n).rev() {
      let num = divided_diffs[i] - divided_diffs[i - 1];
      let den = xs[i] - xs[i - j];
      if den == 0 {
        return None;
      }
      if num % den != 0 {
        return None; // Not integer coefficients
      }
      divided_diffs[i] = num / den;
    }
  }

  // Convert Newton form to standard coefficients
  // P(x) = d[0] + d[1]*(x-x0) + d[2]*(x-x0)*(x-x1) + ...
  let mut coeffs = vec![0i128; n];
  // Build up: start with d[n-1], multiply by (x - x_{n-2}), add d[n-2], etc.
  coeffs[0] = divided_diffs[n - 1];
  for i in (0..n - 1).rev() {
    // Multiply current poly by (x - xs[i])
    // coeffs represents polynomial, multiply by (x - xs[i])
    // New coeffs[j] = coeffs[j-1] - xs[i]*coeffs[j]
    let mut new_coeffs = vec![0i128; n];
    for j in (0..n).rev() {
      new_coeffs[j] = if j > 0 { coeffs[j - 1] } else { 0 } - xs[i] * coeffs[j];
    }
    new_coeffs[0] += divided_diffs[i];
    coeffs = new_coeffs;
  }

  // Trim trailing zeros
  while coeffs.len() > 1 && *coeffs.last().unwrap() == 0 {
    coeffs.pop();
  }

  Some(coeffs)
}

/// FactorList[poly] - list irreducible factors of a polynomial with exponents
pub fn factor_list_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  // Over Q(Sqrt[d]) with d > 0 the FactorList sign convention is unverified,
  // so only the Gaussian rationals are handled.
  if args.len() == 2 && quadratic_extension_option(&args[1]) == Some(-1) {
    let Some((constants, factors)) =
      quadratic_extension_factor_list(&args[0], -1)?
    else {
      return Ok(unevaluated("FactorList", args));
    };
    let mut out = constants;
    out.extend(
      factors
        .into_iter()
        .map(|(h, e)| Expr::List(vec![h, e].into())),
    );
    return Ok(Expr::List(out.into()));
  }
  if args.len() == 2 {
    if let Some(p) = extract_modulus_option(&args[1]) {
      return match super::factor_list_modulus(&args[0], p)? {
        Some(e) => Ok(e),
        None => Ok(unevaluated("FactorList", args)),
      };
    }
    return Ok(unknown_option_fallback("FactorList", args));
  }
  if args.len() != 1 {
    return Err(InterpreterError::EvaluationError(
      "FactorList expects exactly 1 argument".into(),
    ));
  }
  // A list is one factor as it stands.
  if matches!(&args[0], Expr::List(_)) {
    let once = |e: Expr| Expr::List(vec![e, Expr::Integer(1)].into());
    return Ok(Expr::List(
      vec![once(Expr::Integer(1)), once(args[0].clone())].into(),
    ));
  }

  factored_expr_to_list(
    &factor_ast(&[without_common_factors(&args[0])?])?,
    true,
  )
}

/// A fraction in lowest terms, and anything else as it is.
fn without_common_factors(e: &Expr) -> Result<Expr, InterpreterError> {
  let (_, denominator) = super::together::extract_num_den(e);
  if matches!(denominator, Expr::Integer(_)) {
    return Ok(e.clone());
  }
  crate::evaluator::evaluate_function_call_ast(
    "Cancel",
    std::slice::from_ref(e),
  )
}

/// Turn a factored expression into wolframscript's `{{factor, exponent}, …}`
/// form. Shared by `FactorList` and `FactorSquareFreeList`, which differ only
/// in which factorizer produced the input.
fn factored_expr_to_list(
  factored: &Expr,
  canonical_order: bool,
) -> Result<Expr, InterpreterError> {
  // Decompose the factored form into {factor, exponent} pairs
  let mut pairs: Vec<Expr> = Vec::new();
  let mut numeric_coeff = Expr::Integer(1);

  decompose_product(factored, &mut pairs, &mut numeric_coeff);
  // Gaussian numbers belong to the numeric content: `{{2*I, 1}, {x, 1}}`.
  let gaussian = |pair: &Expr| {
    matches!(pair, Expr::List(items)
      if matches!(&items[1], Expr::Integer(1))
        && try_extract_complex_exact(&items[0]).is_some())
  };
  if pairs.iter().any(&gaussian) {
    let (numbers, factors): (Vec<Expr>, Vec<Expr>) =
      pairs.into_iter().partition(&gaussian);
    pairs = factors;
    for number in numbers {
      if let Expr::List(items) = &number {
        numeric_coeff = crate::evaluator::evaluate_function_call_ast(
          "Times",
          &[numeric_coeff, items[0].clone()],
        )?;
      }
    }
  }
  normalize_factor_signs(&mut pairs, &mut numeric_coeff)?;
  // FactorList orders normalized bases canonically, independently of the
  // Factor output's retained product order. FactorSquareFreeList preserves
  // the decomposition order supplied by its own factorization path.
  if canonical_order {
    crate::functions::list_helpers_ast::stable_sort_by(
      &mut pairs,
      |a, b| match (a, b) {
        (Expr::List(a), Expr::List(b)) => {
          crate::functions::list_helpers_ast::canonical_cmp(&a[0], &b[0])
        }
        _ => std::cmp::Ordering::Equal,
      },
    );
  }

  // Numeric content comes first, split into numerator/denominator entries,
  // matching wolframscript (e.g. `FactorList[3/4]` → `{{3, 1}, {4, -1}}`).
  let mut result = numeric_content_entries(&numeric_coeff);

  if canonical_order {
    result.sort_by(|a, b| match (a, b) {
      (Expr::List(a), Expr::List(b)) => {
        crate::functions::list_helpers_ast::canonical_cmp(&a[0], &b[0])
      }
      _ => std::cmp::Ordering::Equal,
    });
    result.extend(pairs);
    return Ok(Expr::List(result.into()));
  }

  // Then the polynomial factors: numerator factors (positive exponent) first,
  // then denominator factors (negative exponent). `partition` is stable, so
  // the relative order of factors within each group is preserved.
  let (pos, neg): (Vec<Expr>, Vec<Expr>) = pairs
    .into_iter()
    .partition(|p| !factor_exponent_is_negative(p));
  result.extend(pos);
  result.extend(neg);

  Ok(Expr::List(result.into()))
}

/// Give every polynomial factor a positive leading coefficient, moving the
/// sign into the numeric content.
///
/// wolframscript's `FactorList` normalizes factors this way: `1 - x` is
/// `{{-1, 1}, {-1 + x, 1}}`, not `{{1, 1}, {1 - x, 1}}`. `decompose_product`
/// only pulls out a numeric *content*, so a factor whose content is ±1 —
/// `Factor[-(1 + x)]` is the bare sum `-1 - x` — reaches here with the sign
/// still inside it. A factor raised to an even power absorbs the sign, which
/// is why the unit picks up `(-1)^exponent` rather than `-1`.
fn normalize_factor_signs(
  pairs: &mut [Expr],
  numeric_coeff: &mut Expr,
) -> Result<(), InterpreterError> {
  let mut sign_flips = 0u32;
  for pair in pairs.iter_mut() {
    let Expr::List(items) = pair else { continue };
    if items.len() != 2 || !has_negative_leading_coeff(&items[0]) {
      continue;
    }
    let negated = crate::evaluator::evaluate_function_call_ast(
      "Times",
      &[Expr::Integer(-1), items[0].clone()],
    )?;
    // An even exponent squares the sign away.
    if matches!(&items[1], Expr::Integer(e) if e.unsigned_abs() % 2 == 1) {
      sign_flips += 1;
    }
    let mut items = items.to_vec();
    items[0] = negated;
    *pair = Expr::List(items.into());
  }
  if sign_flips % 2 == 1 {
    *numeric_coeff = crate::evaluator::evaluate_function_call_ast(
      "Times",
      &[Expr::Integer(-1), numeric_coeff.clone()],
    )?;
  }
  Ok(())
}

/// Whether a polynomial factor's leading term carries a negative coefficient.
/// The leading term is the lexicographically largest monomial with the
/// variables in canonical order, as in wolframscript: the highest power for
/// one variable, `x` in `x - y` (so it stays) and `-x` in `y^2 - x` (so it
/// flips to `x - y^2`).
fn has_negative_leading_coeff(factor: &Expr) -> bool {
  let Expr::FunctionCall { name, args } = factor else {
    return crate::functions::math_ast::strip_negation(factor).is_some();
  };
  if name != "Plus" || args.is_empty() {
    return crate::functions::math_ast::strip_negation(factor).is_some();
  }
  let eval = crate::evaluator::evaluate_expr_to_expr;
  let vars = match &eval(&call("Variables", vec![factor.clone()])) {
    Ok(Expr::List(v)) if !v.is_empty() => v.to_vec(),
    _ => {
      return crate::functions::math_ast::strip_negation(args.last().unwrap())
        .is_some();
    }
  };
  let exponents = |term: &Expr| -> Vec<i128> {
    vars
      .iter()
      .map(
        |v| match &eval(&call("Exponent", vec![term.clone(), v.clone()])) {
          Ok(Expr::Integer(k)) => *k,
          _ => 0,
        },
      )
      .collect()
  };
  let leading = args
    .iter()
    .max_by(|a, b| exponents(a).cmp(&exponents(b)))
    .unwrap();
  crate::functions::math_ast::strip_negation(leading).is_some()
}

/// The denominator of the fraction `n/d` in lowest terms.
fn lowest_denominator((n, d): (i128, i128)) -> i128 {
  d / crate::functions::math_ast::gcd_i128(n, d)
}

/// The leading numeric-content entries of a `FactorList` result. An integer
/// content `n` becomes the single entry `{n, 1}`. A rational `p/q` (in lowest
/// terms, `q > 1`) becomes `{p, 1}` (omitted when `p == 1`) followed by
/// `{q, -1}` — matching wolframscript, which keeps the numerator and
/// denominator whole rather than prime-factoring them.
fn numeric_content_entries(coeff: &Expr) -> Vec<Expr> {
  let entry =
    |value: Expr, exp: i128| Expr::List(vec![value, Expr::Integer(exp)].into());
  if let Expr::FunctionCall { name, args } = coeff
    && name == "Rational"
    && args.len() == 2
  {
    let mut out = Vec::new();
    // The numerator carries the sign; `{1, 1}` is elided.
    if !matches!(&args[0], Expr::Integer(1)) {
      out.push(entry(args[0].clone(), 1));
    }
    out.push(entry(args[1].clone(), -1));
    return out;
  }
  // `(1 + I)/2` is `{{1 + I, 1}, {2, -1}}`.
  if let Some((re, im)) = try_extract_complex_exact(coeff)
    && let den = lcm_i128(lowest_denominator(re), lowest_denominator(im))
    && den > 1
    && let Ok(numerator) = crate::evaluator::evaluate_function_call_ast(
      "Times",
      &[Expr::Integer(den), coeff.clone()],
    )
  {
    return vec![entry(numerator, 1), entry(Expr::Integer(den), -1)];
  }
  vec![entry(coeff.clone(), 1)]
}

/// Whether a `{factor, exponent}` pair has a negative integer exponent — i.e.
/// it came from a rational-function denominator.
fn factor_exponent_is_negative(pair: &Expr) -> bool {
  matches!(pair, Expr::List(items)
    if items.len() == 2 && matches!(&items[1], Expr::Integer(n) if *n < 0))
}

/// IrreduciblePolynomialQ[poly] - test whether `poly` is irreducible over
/// the rationals (the default coefficient domain). A polynomial is
/// irreducible when, after stripping the constant (variable-free) content,
/// it factors into exactly one non-constant factor that appears to the
/// first power. Pure constants (numbers, Pi, E, ...) are not irreducible
/// polynomials and return False.
/// Whether a sum or product has a variable raised to a number that is no
/// positive integer, such as `1/x` or `Sqrt[x]`.
fn has_non_polynomial_power(expr: &Expr) -> bool {
  if let Some((base, exponent)) =
    crate::functions::symbolic_sums::as_power(expr)
  {
    return match exponent {
      Expr::Integer(n) if n >= 0 => has_non_polynomial_power(&base),
      ref e => {
        crate::functions::predicate_ast::is_numeric_q(e)
          && !crate::functions::predicate_ast::is_numeric_q(&base)
      }
    };
  }
  match expr {
    Expr::BinaryOp {
      op: BinaryOperator::Plus | BinaryOperator::Minus | BinaryOperator::Times,
      left,
      right,
    } => has_non_polynomial_power(left) || has_non_polynomial_power(right),
    Expr::UnaryOp { operand, .. } => has_non_polynomial_power(operand),
    Expr::FunctionCall { name, args } if name == "Plus" || name == "Times" => {
      args.iter().any(has_non_polynomial_power)
    }
    _ => false,
  }
}

pub fn irreducible_polynomial_q_ast(
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  if args.len() == 2 {
    if let Some(p) = extract_modulus_option(&args[1]) {
      return match super::irreducible_polynomial_q_modulus(&args[0], p)? {
        Some(e) => Ok(e),
        None => Ok(unevaluated("IrreduciblePolynomialQ", args)),
      };
    }
    return Ok(unknown_option_fallback("IrreduciblePolynomialQ", args));
  }
  if args.len() != 1 {
    return Err(InterpreterError::EvaluationError(
      "IrreduciblePolynomialQ expects exactly 1 argument".into(),
    ));
  }

  // Sums of powers with machine numbers do not factor.
  if super::real_powers::has_real_powers(&args[0])
    && collect_additive_terms(&args[0]).len() > 1
    && !collect_additive_terms(&args[0]).iter().any(|term| {
      crate::functions::symbolic_sums::as_power(term).is_some_and(
        |(base, exponent)| {
          super::simplify::contains_symbols(&base)
            && matches!(exponent, Expr::Integer(..0))
        },
      )
    })
  {
    return Ok(bool_expr(true));
  }

  // Relations, statements and strings are no polynomials.
  fn has_other_part(e: &Expr) -> bool {
    match e {
      Expr::String(_)
      | Expr::Comparison { .. }
      | Expr::Rule { .. }
      | Expr::RuleDelayed { .. } => true,
      Expr::BinaryOp { op, left, right } => {
        matches!(op, BinaryOperator::And | BinaryOperator::Or)
          || has_other_part(left)
          || has_other_part(right)
      }
      Expr::UnaryOp { op, operand } => {
        matches!(op, UnaryOperator::Not) || has_other_part(operand)
      }
      Expr::FunctionCall { name, args } => match name.as_str() {
        "And" | "Or" | "Not" => true,
        "Plus" | "Times" | "Power" => args.iter().any(has_other_part),
        _ => false,
      },
      _ => false,
    }
  }
  if matches!(args[0], Expr::String(_)) {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      "General::ivar: ",
      &args[0],
      " is not a valid variable.",
    ));
  }
  if has_non_polynomial_power(&args[0]) || has_other_part(&args[0]) {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      "IrreduciblePolynomialQ::poly: ",
      &args[0],
      " is not a polynomial.",
    ));
    return Ok(unevaluated("IrreduciblePolynomialQ", args));
  }

  // A factor is "constant" if it contains no free variables. Numbers and
  // built-in constants such as Pi/E/I all count as constant. Named
  // constants are stored as `Expr::Constant`, which `collect_variables`
  // would otherwise treat as a variable, so check for them explicitly.
  fn has_variable(expr: &Expr) -> bool {
    match expr {
      Expr::Integer(_)
      | Expr::Real(_)
      | Expr::String(_)
      | Expr::BigInteger(_)
      | Expr::BigFloat(_, _)
      | Expr::Constant(_) => false,
      Expr::Identifier(s) => !matches!(
        s.as_str(),
        "True"
          | "False"
          | "Null"
          | "Pi"
          | "E"
          | "I"
          | "Infinity"
          | "ComplexInfinity"
          | "Indeterminate"
      ),
      Expr::List(items) => items.iter().any(has_variable),
      Expr::BinaryOp { left, right, .. } => {
        has_variable(left) || has_variable(right)
      }
      Expr::UnaryOp { operand, .. } => has_variable(operand),
      Expr::FunctionCall { args, .. } => args.iter().any(has_variable),
      _ => true,
    }
  }
  let is_constant_factor = |expr: &Expr| -> bool { !has_variable(expr) };

  // Use FactorList to obtain the {factor, exponent} decomposition, then
  // count the non-constant irreducible factors.
  let Ok(list) = factor_list_ast(args) else {
    return Ok(bool_expr(false));
  };

  let Expr::List(ref entries) = list else {
    return Ok(bool_expr(false));
  };

  let mut non_constant_count = 0usize;
  let mut has_higher_power = false;
  for entry in entries {
    if let Expr::List(pair) = entry
      && pair.len() == 2
      && !is_constant_factor(&pair[0])
    {
      non_constant_count += 1;
      // Exponent must be 1 for an irreducible polynomial.
      if !matches!(&pair[1], Expr::Integer(1)) {
        has_higher_power = true;
      }
    }
  }

  let irreducible = non_constant_count == 1 && !has_higher_power;
  Ok(bool_expr(irreducible))
}

/// Decompose a factored expression into {factor, exponent} pairs.
/// Handles Times[...], Power[base, exp], and literal factors.
fn decompose_product(
  expr: &Expr,
  pairs: &mut Vec<Expr>,
  numeric_coeff: &mut Expr,
) {
  match expr {
    Expr::FunctionCall { name, args } if name == "Times" => {
      for arg in args {
        decompose_product(arg, pairs, numeric_coeff);
      }
    }
    Expr::BinaryOp {
      op: BinaryOperator::Times,
      left,
      right,
    } => {
      decompose_product(left, pairs, numeric_coeff);
      decompose_product(right, pairs, numeric_coeff);
    }
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      left,
      right,
    } => {
      // base^exp
      if is_numeric_expr(left) {
        // numeric^exp: handle as coefficient
        *numeric_coeff = times_ast(&[
          numeric_coeff.clone(),
          pow2(*left.clone(), *right.clone()),
        ])
        .unwrap_or(expr.clone());
      } else {
        pairs.push(Expr::List(vec![*left.clone(), *right.clone()].into()));
      }
    }
    Expr::FunctionCall { name, args } if name == "Power" && args.len() == 2 => {
      if is_numeric_expr(&args[0]) {
        *numeric_coeff = times_ast(&[numeric_coeff.clone(), expr.clone()])
          .unwrap_or(expr.clone());
      } else {
        pairs.push(Expr::List(vec![args[0].clone(), args[1].clone()].into()));
      }
    }
    Expr::Integer(_) | Expr::Real(_) | Expr::BigInteger(_) => {
      *numeric_coeff = times_ast(&[numeric_coeff.clone(), expr.clone()])
        .unwrap_or(expr.clone());
    }
    Expr::FunctionCall { name, args }
      if name == "Rational" && args.len() == 2 =>
    {
      *numeric_coeff = times_ast(&[numeric_coeff.clone(), expr.clone()])
        .unwrap_or(expr.clone());
    }
    Expr::UnaryOp {
      op: UnaryOperator::Minus,
      operand,
    } => {
      // -expr: multiply coeff by -1 and decompose inner
      *numeric_coeff = times_ast(&[numeric_coeff.clone(), Expr::Integer(-1)])
        .unwrap_or(Expr::Integer(-1));
      decompose_product(operand, pairs, numeric_coeff);
    }
    _ => {
      // Any other expression is a factor with exponent 1
      pairs.push(Expr::List(vec![expr.clone(), Expr::Integer(1)].into()));
    }
  }
}

/// Check if an expression is purely numeric
fn is_numeric_expr(expr: &Expr) -> bool {
  matches!(expr, Expr::Integer(_) | Expr::Real(_) | Expr::BigInteger(_))
    || matches!(expr,
      Expr::FunctionCall { name, args } if name == "Rational" && args.len() == 2
    )
}

// ─── FactorTerms ────────────────────────────────────────────────────

/// FactorTerms[poly] - Pull out the greatest common numerical factor
/// from the terms of a polynomial.
/// FactorTerms[poly, x] - Pull out factors that don't depend on x.
pub fn factor_terms_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.is_empty() || args.len() > 2 {
    return Err(InterpreterError::EvaluationError(
      "FactorTerms expects 1 or 2 arguments".into(),
    ));
  }

  // Thread over List
  if let Expr::List(items) = &args[0] {
    let results: Result<Vec<Expr>, InterpreterError> = items
      .iter()
      .map(|item| {
        let mut new_args = vec![item.clone()];
        if args.len() > 1 {
          new_args.push(args[1].clone());
        }
        factor_terms_ast(&new_args)
      })
      .collect();
    return Ok(Expr::List(results?.into()));
  }

  if let Some(call) = invalid_factor_variable("FactorTerms", args) {
    return Ok(call);
  }

  // Expand to canonical form
  let expanded = expand_and_combine(&args[0]);

  // Collect additive terms
  let terms = collect_additive_terms(&expanded);
  if terms.is_empty() {
    return Ok(Expr::Integer(0));
  }
  if terms.len() == 1 {
    return Ok(expanded);
  }

  if let Some(Expr::List(variables)) = args.get(1)
    && let Some(Expr::List(parts)) =
      &factor_terms_in_variables(&expanded, variables)?
  {
    return crate::evaluator::evaluate_expr_to_expr(&times(parts.to_vec()));
  }

  // First, factor out the numeric GCD from all terms
  let numeric_factored = factor_terms_numeric(&expanded, &terms);

  if args.len() == 2 {
    // FactorTerms[poly, x] — also factor out terms not depending on x
    let var = match &args[1] {
      Expr::Identifier(s) => s.clone(),
      _ => return Ok(numeric_factored),
    };
    // Apply variable-dependent factoring to the inner expression
    // (after numeric factor has been pulled out)
    match &numeric_factored {
      Expr::BinaryOp {
        op: BinaryOperator::Times,
        left,
        right,
      } => {
        // numeric_factor * inner — apply var factoring to inner
        let inner_factored = factor_terms_wrt_var(right, &var);
        return Ok(times2(*left.clone(), inner_factored));
      }
      _ => {
        // No numeric factor was extracted
        return Ok(factor_terms_wrt_var(&numeric_factored, &var));
      }
    }
  }

  Ok(numeric_factored)
}

/// Extract the rational coefficient (numerator, denominator) from a term.
/// Returns (numerator, denominator) as i128.
fn extract_rational_coeff(term: &Expr) -> Option<(i128, i128)> {
  match term {
    // Pure integer
    Expr::Integer(n) => Some((*n, 1)),
    // Rational number
    Expr::FunctionCall { name, args }
      if name == "Rational" && args.len() == 2 =>
    {
      if let (Expr::Integer(n), Expr::Integer(d)) = (&args[0], &args[1]) {
        Some((*n, *d))
      } else {
        None
      }
    }
    // Negation
    Expr::UnaryOp {
      op: UnaryOperator::Minus,
      operand,
    } => {
      let (n, d) = extract_rational_coeff(operand)?;
      Some((-n, d))
    }
    // Product: extract numeric factors
    Expr::BinaryOp {
      op: BinaryOperator::Times,
      ..
    }
    | Expr::FunctionCall { name: _, args: _ }
      if matches!(term, Expr::FunctionCall { name, .. } if name == "Times")
        || matches!(
          term,
          Expr::BinaryOp {
            op: BinaryOperator::Times,
            ..
          }
        ) =>
    {
      let factors = collect_multiplicative_factors(term);
      let mut num: i128 = 1;
      let mut den: i128 = 1;
      for f in &factors {
        match f {
          Expr::Integer(n) => num *= n,
          Expr::FunctionCall { name, args }
            if name == "Rational" && args.len() == 2 =>
          {
            if let (Expr::Integer(n), Expr::Integer(d)) = (&args[0], &args[1]) {
              num *= n;
              den *= d;
            }
          }
          Expr::UnaryOp {
            op: UnaryOperator::Minus,
            operand,
          } => match operand.as_ref() {
            Expr::Integer(n) => num *= -n,
            Expr::FunctionCall { name, args }
              if name == "Rational" && args.len() == 2 =>
            {
              if let (Expr::Integer(n), Expr::Integer(d)) = (&args[0], &args[1])
              {
                num *= -n;
                den *= d;
              }
            }
            _ => {} // non-numeric factor, ignore (it's a variable)
          },
          _ => {} // non-numeric factor (variable part)
        }
      }
      Some((num, den))
    }
    // Identifier or other: coefficient is 1
    Expr::Identifier(_)
    | Expr::BinaryOp {
      op: BinaryOperator::Power,
      ..
    } => Some((1, 1)),
    // Quotient: numerator coefficient over the denominator's coefficient
    // (2/x → (2, 1), -2/(3 x) → (-2, 3)); a zero denominator coefficient
    // means the shape is not a rational-coefficient term.
    Expr::BinaryOp {
      op: BinaryOperator::Divide,
      left,
      right,
    } => {
      let (ln, ld) = extract_rational_coeff(left)?;
      let (rn, rd) = extract_rational_coeff(right)?;
      if rn == 0 {
        return None;
      }
      let (mut n, mut d) = (ln * rd, ld * rn);
      if d < 0 {
        n = -n;
        d = -d;
      }
      Some((n, d))
    }
    _ => {
      // Use decompose_term as fallback
      let (coeff, _, _) = decompose_term(term);
      match &coeff {
        Expr::Integer(n) => Some((*n, 1)),
        Expr::FunctionCall { name, args }
          if name == "Rational" && args.len() == 2 =>
        {
          if let (Expr::Integer(n), Expr::Integer(d)) = (&args[0], &args[1]) {
            Some((*n, *d))
          } else {
            None
          }
        }
        _ => None,
      }
    }
  }
}

/// Total degree of a term's non-numeric part: each symbolic factor counts
/// 1, an integer power counts its exponent. Sin[x]^2*y → 3.
/// A term's exponent per symbolic factor (variables by name, other
/// non-numeric factors like Sin[theta] by their display form) — the
/// lex-order comparison key for the content-sign rule.
type LexKey = std::collections::BTreeMap<String, (Expr, f64)>;

fn term_lex_exponents(term: &Expr, basis: &[i128]) -> LexKey {
  let inner = match term {
    Expr::UnaryOp {
      op: UnaryOperator::Minus,
      operand,
    } => operand.as_ref(),
    other => other,
  };
  // Rational exponents count with their value, so `x` outranks `Sqrt[x]`
  // (FactorTermsList[Sqrt[x] - x] is {-1, -Sqrt[x] + x}); a symbolic
  // exponent counts 1.
  let numeric_exponent = |e: &Expr| -> f64 {
    match e {
      Expr::Integer(n) => *n as f64,
      Expr::FunctionCall { name, args }
        if name == "Rational" && args.len() == 2 =>
      {
        match (&args[0], &args[1]) {
          (Expr::Integer(n), Expr::Integer(d)) if *d != 0 => {
            *n as f64 / *d as f64
          }
          _ => 1.0,
        }
      }
      _ => 1.0,
    }
  };
  let mut exps: LexKey = std::collections::BTreeMap::new();
  for f in collect_multiplicative_factors(inner) {
    let (base, e) = match &f {
      Expr::BinaryOp {
        op: BinaryOperator::Power,
        left,
        right,
      } => (left.as_ref().clone(), numeric_exponent(right)),
      Expr::FunctionCall { name, args }
        if name == "Power" && args.len() == 2 =>
      {
        (args[0].clone(), numeric_exponent(&args[1]))
      }
      other => ((*other).clone(), 1.0),
    };
    let is_numeric = matches!(
      &base,
      Expr::Integer(_) | Expr::BigInteger(_) | Expr::Real(_)
    ) || matches!(&base, Expr::FunctionCall { name, args } if name == "Rational" && args.len() == 2);
    // (`I` is no variable: `2 I - 6 x` leads with `x`.)
    if crate::functions::predicate_ast::is_complex_number(&base)
      || matches!(&base, Expr::Identifier(i) if i == "I")
    {
      continue;
    }
    // A radical of a number (`Sqrt[2]`, `2^(1/3)`) ranks like a variable:
    // FactorTerms[-2 + 4 Sqrt[2]] is 2*(-1 + 2*Sqrt[2]), and of two radicals
    // of 2 the higher root exponent leads. An integer radicand counts as
    // its factorization over the coprime `basis` (`Sqrt[6]` as
    // `Sqrt[2] Sqrt[3]` next to `Sqrt[3]`).
    if !is_numeric || e.fract() != 0.0 {
      if let Expr::Integer(n) = &base
        && *n > 1
        && let Some(parts) = factor_over_basis(*n, basis)
      {
        for (b, k) in parts {
          let b = Expr::Integer(b);
          exps.entry(expr_to_string(&b)).or_insert((b, 0.0)).1 += e * k as f64;
        }
        continue;
      }
      exps.entry(expr_to_string(&base)).or_insert((base, 0.0)).1 += e;
    }
  }
  exps
}

/// The positive integer radicands of numeric radicals (`6` for `Sqrt[6]`,
/// `3` for `3^(1/3)`) among the factors of `terms`.
fn radicands(terms: &[Expr]) -> Vec<i128> {
  let mut out = Vec::new();
  for term in terms {
    let inner = match term {
      Expr::UnaryOp {
        op: UnaryOperator::Minus,
        operand,
      } => operand.as_ref(),
      other => other,
    };
    for f in collect_multiplicative_factors(inner) {
      let (base, exp) = match &f {
        Expr::BinaryOp {
          op: BinaryOperator::Power,
          left,
          right,
        } => (left.as_ref(), right.as_ref()),
        Expr::FunctionCall { name, args }
          if name == "Power" && args.len() == 2 =>
        {
          (&args[0], &args[1])
        }
        _ => continue,
      };
      if let Expr::Integer(n) = base
        && *n > 1
        && matches!(exp, Expr::FunctionCall { name, .. } if name == "Rational")
        && !out.contains(n)
      {
        out.push(*n);
      }
    }
  }
  out
}

/// A gcd-free basis of `radicands`, ordered as wolframscript ranks the
/// radicals for the content sign: elements that are radicands themselves
/// first, then the ones only found as common factors, each ascending.
/// FactorTerms[2 Sqrt[3] - 4 Sqrt[6]] leads with Sqrt[6] (Sqrt[3]
/// Sqrt[2]), while of Sqrt[3] and Sqrt[10] (coprime) Sqrt[3] leads.
fn radicand_basis(radicands: &[i128]) -> Vec<i128> {
  let mut basis: Vec<i128> = radicands.to_vec();
  'refine: loop {
    for i in 0..basis.len() {
      for j in i + 1..basis.len() {
        let g = gcd_i128(basis[i], basis[j]);
        if g > 1 {
          let (a, b) = (basis[i] / g, basis[j] / g);
          basis.remove(j);
          basis.remove(i);
          for v in [a, b, g] {
            if v > 1 && !basis.contains(&v) {
              basis.push(v);
            }
          }
          continue 'refine;
        }
      }
    }
    break;
  }
  basis.sort_by_key(|b| (!radicands.contains(b), *b));
  basis
}

/// `n` as a product of powers of the `basis` elements; `None` when it does
/// not factor completely over them.
fn factor_over_basis(mut n: i128, basis: &[i128]) -> Option<Vec<(i128, u32)>> {
  let mut parts = Vec::new();
  for &b in basis {
    let mut k = 0;
    while n % b == 0 {
      n /= b;
      k += 1;
    }
    if k > 0 {
      parts.push((b, k));
    }
  }
  (n == 1).then_some(parts)
}

/// Lexicographic order on exponent maps: variables compare in canonical
/// expression order (`a` before `Cos[x]` before `Sin[x]`, so
/// FactorTermsList[a - Sin[x]] keeps its sign while
/// FactorTermsList[Sin[x] - Cos[x]] flips it), missing exponents count as
/// 0, and the first differing exponent decides.
fn lex_exponents_greater(a: &LexKey, b: &LexKey, priority: &[String]) -> bool {
  let mut vars: Vec<(&String, &Expr)> =
    a.iter().chain(b.iter()).map(|(k, (e, _))| (k, e)).collect();
  crate::functions::list_helpers_ast::stable_sort_by(&mut vars, |x, y| {
    crate::functions::list_helpers_ast::canonical_cmp(x.1, y.1)
      .then_with(|| x.0.cmp(y.0))
  });
  vars.dedup_by(|x, y| x.0 == y.0);
  vars.sort_by_key(|(v, _)| {
    priority.iter().position(|p| p == *v).unwrap_or(usize::MAX)
  });
  for (v, _) in vars {
    let ea = a.get(v).map_or(0.0, |x| x.1);
    let eb = b.get(v).map_or(0.0, |x| x.1);
    if ea != eb {
      return ea > eb;
    }
  }
  false
}

/// Compute the rational content of additive terms: gcd of numerators over
/// lcm of denominators. The content carries the sign of the highest
/// total-degree term's coefficient (ties keep the first in canonical
/// order), matching wolframscript: FactorTerms[2 - 4x - 4x^2] →
/// -2*(-1 + 2x + 2x^2), FactorTerms[3 + 3x^3] → 3*(1 + x^3),
/// FactorTerms[2 Sin[x] - 4 Sin[y]] → 2*(Sin[x] - 2*Sin[y]).
/// Returns (signed num_gcd, den_lcm, per-term coefficients), or None if a
/// term has a non-rational coefficient.
pub(super) fn rational_content(
  terms: &[Expr],
) -> Option<(i128, i128, Vec<(i128, i128)>)> {
  rational_content_with_priority(terms, &[])
}

pub(super) fn rational_content_with_priority(
  terms: &[Expr],
  priority: &[String],
) -> Option<(i128, i128, Vec<(i128, i128)>)> {
  let mut coeffs: Vec<(i128, i128)> = Vec::new();
  for term in terms {
    coeffs.push(extract_rational_coeff(term)?);
  }
  if coeffs.is_empty() {
    return None;
  }

  let num_gcd = coeffs
    .iter()
    .map(|(n, _)| *n)
    .filter(|&n| n != 0)
    .fold(0i128, gcd_i128);
  let den_lcm = coeffs.iter().map(|(_, d)| *d).fold(1i128, lcm_i128);

  // Sign of the LEX-leading term (variables alphabetical, exponents
  // descending — the same leading term FactorTerms keys its sign on):
  // FactorTerms[2 - 4x - 4x^2] → -2*(-1 + 2x + 2x^2), but
  // Factor[2*x^2 - 3*x*y^2] → x*(2*x - 3*y^2) because the x-major lex
  // leading term is +2x^2, even though -3*x*y^2 has the higher total
  // degree (wolframscript-verified; differential fuzzer follow-up case).
  let basis = radicand_basis(&radicands(terms));
  let priority: Vec<String> = priority
    .iter()
    .cloned()
    .chain(basis.iter().map(std::string::ToString::to_string))
    .collect();
  let priority = priority.as_slice();
  let mut best_key: Option<LexKey> = None;
  let mut sign: i128 = 1;
  for (term, (n, _)) in terms.iter().zip(coeffs.iter()) {
    if *n == 0 {
      continue;
    }
    let key = term_lex_exponents(term, &basis);
    let better = match &best_key {
      None => true,
      Some(best) => lex_exponents_greater(&key, best, priority),
    };
    if better {
      best_key = Some(key);
      sign = if *n < 0 { -1 } else { 1 };
    }
  }

  Some((num_gcd * sign, den_lcm, coeffs))
}

/// Divide each term by num_gcd/den_lcm and rebuild the term list.
pub(super) fn divide_terms_by(
  terms: &[Expr],
  coeffs: &[(i128, i128)],
  num_gcd: i128,
  den_lcm: i128,
) -> Vec<Expr> {
  let mut new_terms: Vec<Expr> = Vec::new();
  for (term, (n, d)) in terms.iter().zip(coeffs.iter()) {
    // New coefficient: (n/d) / (num_gcd/den_lcm) = (n * den_lcm) / (d * num_gcd)
    let new_n_big = num_bigint::BigInt::from(*n) * den_lcm
      / (num_bigint::BigInt::from(*d) * num_gcd);
    let new_coeff = crate::functions::math_ast::bigint_to_expr(new_n_big);
    let new_n = match new_coeff {
      Expr::Integer(k) => k,
      _ => 0,
    };
    let var_factors = extract_non_numeric_factors(term);

    let var_part = if var_factors.is_empty() {
      None
    } else if var_factors.len() == 1 {
      Some(var_factors[0].clone())
    } else {
      let mut product = var_factors[0].clone();
      for f in &var_factors[1..] {
        product = times2(product, f.clone());
      }
      // In canonical factor order: Sqrt[2]*x, not x*Sqrt[2].
      Some(crate::evaluator::evaluate_expr_to_expr(&product).unwrap_or(product))
    };

    // Constants stay signed Integers (not UnaryOp Minus around a positive
    // one) and negative coefficients keep their sign inside the Times so a
    // leading term renders `-2*x`, not `-(2*x)`.
    let final_term = match var_part {
      None => new_coeff,
      Some(v) => match (&new_coeff, new_n) {
        (Expr::Integer(_), 1) => v,
        (Expr::Integer(_), -1) => neg1(v),
        _ => times2(new_coeff, v),
      },
    };

    new_terms.push(final_term);
  }

  new_terms
}

/// Factor out the GCD of numeric coefficients from all terms.
pub(crate) fn factor_terms_numeric(expanded: &Expr, terms: &[Expr]) -> Expr {
  let Some((num_gcd, den_lcm, coeffs)) = rational_content(terms) else {
    return expanded.clone();
  };

  if num_gcd.abs() <= 1 && den_lcm == 1 {
    return expanded.clone();
  }

  // Display flip: Times[Rational[-1,d], sum] renders as Rational[1,d] times
  // the negated sum in wolframscript — FactorTerms[x/2 - x^2/2] →
  // (x - x^2)/2, not -1/2*(-x + x^2).
  let num_gcd = if num_gcd == -1 && den_lcm != 1 {
    1
  } else {
    num_gcd
  };

  let new_terms = divide_terms_by(terms, &coeffs, num_gcd, den_lcm);

  // Build the inner sum
  let inner = build_sum(new_terms);

  // Build the overall factor
  let factor = if den_lcm == 1 {
    Expr::Integer(num_gcd)
  } else {
    call(
      "Rational",
      vec![Expr::Integer(num_gcd), Expr::Integer(den_lcm)],
    )
  };

  // Return factor * inner (or just inner if factor is 1)
  if matches!(&factor, Expr::Integer(1)) {
    inner
  } else {
    times2(factor, inner)
  }
}

/// FactorTerms[poly, x] — factor out terms that don't depend on x.
/// Groups terms by power of x, collects the coefficient of each power,
/// then factors out the polynomial GCD of those coefficient expressions.
fn factor_terms_wrt_var(expr: &Expr, var: &str) -> Expr {
  let terms = collect_additive_terms(expr);

  // Collect coefficients for each power of x
  let mut power_coeffs: std::collections::BTreeMap<i128, Vec<Expr>> =
    std::collections::BTreeMap::new();

  for term in &terms {
    let (power, coeff) = term_var_power_and_coeff(term, var);
    power_coeffs.entry(power).or_default().push(coeff);
  }

  // Sum and simplify coefficients for each power
  let mut summed_coeffs: Vec<(i128, Expr)> = Vec::new();
  for (power, coeffs) in &power_coeffs {
    let sum = if coeffs.len() == 1 {
      coeffs[0].clone()
    } else {
      build_sum(coeffs.clone())
    };
    let simplified = expand_and_combine(&sum);
    summed_coeffs.push((*power, simplified));
  }

  if summed_coeffs.is_empty() {
    return Expr::Integer(0);
  }

  // Try to find a common symbolic factor among all coefficient expressions.
  // First, factor out the numeric GCD across all coefficient terms.
  let mut all_coeff_terms: Vec<Expr> = Vec::new();
  for (_, coeff) in &summed_coeffs {
    all_coeff_terms.extend(collect_additive_terms(coeff));
  }

  // Try to find a polynomial GCD of the coefficient expressions
  // by looking for a common variable and using polynomial GCD
  let coeff_exprs: Vec<&Expr> = summed_coeffs.iter().map(|(_, c)| c).collect();

  // Check if all coefficients share a common factor
  // Try to find a single variable common to all coefficient expressions
  let mut common_var: Option<String> = None;
  for coeff in &coeff_exprs {
    if let Some(v) = find_single_variable(coeff)
      && v != var
    {
      common_var = Some(v);
      break;
    }
  }

  // If we found a common variable, try polynomial GCD
  if let Some(cv) = &common_var {
    let mut poly_coeffs: Vec<Vec<i128>> = Vec::new();
    let mut all_valid = true;

    for coeff in &coeff_exprs {
      if let Some(c) = extract_poly_coeffs(coeff, cv) {
        poly_coeffs.push(c);
      } else {
        all_valid = false;
        break;
      }
    }

    if all_valid && poly_coeffs.len() >= 2 {
      // Compute GCD of all coefficient polynomials
      let mut gcd_poly = poly_coeffs[0].clone();
      for p in &poly_coeffs[1..] {
        if let Some(g) =
          crate::functions::polynomial_ast::poly_gcd(&gcd_poly, p)
        {
          gcd_poly = g;
        } else {
          // GCD computation failed, fall through to numeric GCD
          return factor_terms_numeric(expr, &terms);
        }
      }

      // Check if GCD is non-trivial (not just a constant ±1)
      let is_trivial =
        gcd_poly.len() <= 1 && gcd_poly.first().map_or(0, |c| c.abs()) <= 1;

      if !is_trivial {
        // Divide each coefficient by the GCD polynomial
        let mut new_terms: Vec<Expr> = Vec::new();
        for (power, coeff) in &summed_coeffs {
          if let Some(c) = extract_poly_coeffs(coeff, cv) {
            let Some((quotient, _remainder)) =
              crate::functions::polynomial_ast::poly_div(&c, &gcd_poly)
            else {
              return factor_terms_numeric(expr, &terms);
            };
            let q_expr = coeffs_to_expr(&quotient, cv);

            let var_power = if *power == 0 {
              q_expr
            } else if *power == 1 {
              times2(q_expr, id_expr(var))
            } else {
              times2(q_expr, pow2(id_expr(var), Expr::Integer(*power)))
            };
            new_terms.push(var_power);
          }
        }

        let inner = expand_and_combine(&build_sum(new_terms));
        let gcd_expr = coeffs_to_expr(&gcd_poly, cv);

        // Factor out numeric GCD from both parts
        let gcd_terms = collect_additive_terms(&gcd_expr);
        let factored_gcd = factor_terms_numeric(&gcd_expr, &gcd_terms);
        let inner_terms = collect_additive_terms(&inner);
        let factored_inner = factor_terms_numeric(&inner, &inner_terms);

        return times2(factored_gcd, factored_inner);
      }
    }
  }

  // Fall back to numeric GCD factoring
  factor_terms_numeric(expr, &terms)
}

/// The factors of a term left once its coefficient, as
/// `extract_rational_coeff` reads it, is divided out. The two have to split
/// the term exactly: a number or sign counted in the coefficient and kept
/// here as well (in a quotient, or a negation nested in a product) changes
/// the value of the term that is rebuilt from both.
fn extract_non_numeric_factors(term: &Expr) -> Vec<Expr> {
  match term {
    Expr::Integer(_) | Expr::Real(_) => vec![],
    Expr::FunctionCall { name, args }
      if name == "Rational" && args.len() == 2 =>
    {
      vec![] // Rational is purely numeric
    }
    Expr::UnaryOp {
      op: UnaryOperator::Minus,
      operand,
    } => extract_non_numeric_factors(operand),
    Expr::BinaryOp {
      op: BinaryOperator::Divide,
      left,
      right,
    } => {
      let num = extract_non_numeric_factors(left);
      let den = extract_non_numeric_factors(right);
      if den.is_empty() {
        return num;
      }
      vec![div2(build_product(num), build_product(den))]
    }
    _ if matches!(
      term,
      Expr::BinaryOp {
        op: BinaryOperator::Times,
        ..
      }
    ) || matches!(term, Expr::FunctionCall { name, .. } if name == "Times") =>
    {
      collect_multiplicative_factors(term)
        .into_iter()
        .filter(|f| {
          !matches!(f, Expr::Integer(_) | Expr::Real(_))
            && !matches!(f, Expr::FunctionCall { name, args } if name == "Rational" && args.len() == 2)
        })
        .collect()
    }
    _ => vec![term.clone()],
  }
}

// ─── FactorSquareFree ──────────────────────────────────────────────

/// Multivariate FactorSquareFree: fully factor, then group the factors by
/// multiplicity and re-expand each multiplicity group, so only repeated
/// factors stay split out — a^2 + 2ab + b^2 → (a + b)^2, while the
/// square-free a^2 + 3ab + 2b^2 stays expanded (matching wolframscript).
/// The content in every variable comes out before, so only factors in the
/// same variables stay together: 1 + a + b + a b → (1 + a) (1 + b).
fn multivariate_square_free(
  original: &Expr,
  expanded: &Expr,
) -> Result<Expr, InterpreterError> {
  let factored = factor_ast(std::slice::from_ref(expanded))?;
  let (mut negated, product) = match &factored {
    Expr::UnaryOp {
      op: UnaryOperator::Minus,
      operand,
    } => (true, operand.as_ref().clone()),
    other => (false, other.clone()),
  };

  // Keep every factor in its original product position; a multiplicity
  // group with several bases merges (expanded) into its first slot, so
  // (-1+x)^2*(1+x)^2 becomes (-1+x^2)^2 without disturbing the order of
  // the remaining factors.
  let mut out: Vec<Option<Expr>> = Vec::new();
  type Group = (i128, usize, Vec<Expr>, std::collections::BTreeSet<String>);
  let mut groups: Vec<Group> = Vec::new();
  let mut any_repeat = false;
  // A bare negation is not content: FactorSquareFree[-x - y] stays
  // -x - y. Only numeric/monomial factors (or repeats) commit a rebuild.
  let mut any_content = false;
  let is_sum = |e: &Expr| -> bool {
    matches!(
      e,
      Expr::BinaryOp {
        op: BinaryOperator::Plus | BinaryOperator::Minus,
        ..
      }
    ) || matches!(e, Expr::FunctionCall { name, .. } if name == "Plus")
  };
  for f in collect_multiplicative_factors(&product) {
    let is_numeric = matches!(&f, Expr::Integer(_))
      || matches!(&f, Expr::FunctionCall { name, args } if name == "Rational" && args.len() == 2);
    if is_numeric {
      // A lone -1 factor is a sign, not content (FactorSquareFree[-x - y]
      // stays -x - y).
      if matches!(&f, Expr::Integer(-1)) {
        negated = !negated;
        continue;
      }
      any_content = true;
      out.push(Some(f));
      continue;
    }
    let (base, exp) = match &f {
      Expr::BinaryOp {
        op: BinaryOperator::Power,
        left,
        right,
      } => match right.as_ref() {
        Expr::Integer(n) if *n >= 1 => (left.as_ref().clone(), *n),
        _ => (f.clone(), 1),
      },
      Expr::FunctionCall { name, args }
        if name == "Power" && args.len() == 2 =>
      {
        match &args[1] {
          Expr::Integer(n) if *n >= 1 => (args[0].clone(), *n),
          _ => (f.clone(), 1),
        }
      }
      _ => (f.clone(), 1),
    };
    if exp > 1 {
      any_repeat = true;
    }
    // A sum base surrenders its numeric content (FactorTerms sign rule):
    // FactorSquareFree[-x^2 - x y] -> -(x*(x + y)), not x*(-x - y).
    let base = if is_sum(&base) {
      let terms = collect_additive_terms(&base);
      match rational_content(&terms) {
        Some((n, d, coeffs)) if n != 0 && (n != 1 || d != 1) => {
          let (Ok(e32), true) = (u32::try_from(exp), d == 1) else {
            return Ok(original.clone());
          };
          let Some(pow) = n.checked_pow(e32) else {
            return Ok(original.clone());
          };
          if pow < 0 {
            negated = !negated;
          }
          // Only a magnitude counts as content — a bare sign flip must
          // not force a rebuild (FactorSquareFree[-x - y] stays -x - y).
          if pow.abs() != 1 {
            any_content = true;
            out.push(Some(Expr::Integer(pow.abs())));
          }
          build_sum(divide_terms_by(&terms, &coeffs, n, d))
        }
        _ => base,
      }
    } else {
      base
    };
    // Monomial content (x, y, x^2, …) stays a standalone factor —
    // wolframscript pulls it out even when nothing repeats:
    // FactorSquareFree[x^2 + 2 x y^2] -> x*(x + 2*y^2). Only SUM bases
    // participate in the per-multiplicity merge.
    if !is_sum(&base) {
      any_content = true;
      out.push(Some(if exp == 1 {
        base
      } else {
        pow2(base, Expr::Integer(exp))
      }));
      continue;
    }
    let mut symbols = std::collections::HashSet::new();
    super::simplify::collect_variables(&base, &mut symbols);
    let symbols: std::collections::BTreeSet<String> =
      symbols.into_iter().collect();
    if let Some(entry) = groups
      .iter_mut()
      .find(|(e, _, _, among)| *e == exp && *among == symbols)
    {
      entry.2.push(base);
    } else {
      out.push(None);
      groups.push((exp, out.len() - 1, vec![base], symbols));
    }
  }

  // Nothing repeats and no numeric/monomial content was pulled out —
  // the input is square-free with unit content: return it untouched
  // (not the re-expanded form, whose term order may differ) rather than
  // exposing the full factorization.
  if !any_repeat && !any_content && groups.len() < 2 {
    return Ok(original.clone());
  }

  for (e, slot, bases, _) in groups {
    let prod = if bases.len() == 1 {
      bases.into_iter().next().unwrap()
    } else {
      expand_and_combine(&build_product(bases))
    };
    out[slot] = Some(if e == 1 {
      prod
    } else {
      pow2(prod, Expr::Integer(e))
    });
  }
  let mut out_factors: Vec<Expr> = out.into_iter().flatten().collect();
  let result = if out_factors.len() == 1 {
    out_factors.remove(0)
  } else {
    build_product(out_factors)
  };
  Ok(if negated { neg1(result) } else { result })
}

/// FactorSquareFree[poly] - Square-free factorization via Yun's algorithm
/// Groups factors by multiplicity without fully factoring the square-free parts.
/// Split a product into (numerator content, denominator content, list of
/// (base, positive integer exponent)), unwrapping a top-level negation.
/// Returns None for shapes with non-integer or negative exponents (or on
/// content overflow) so callers can fall back to other methods.
fn decompose_content_factors(
  e: &Expr,
) -> Option<(i128, i128, Vec<(Expr, i128)>)> {
  let (mut num, mut den) = (1i128, 1i128);
  let work = match e {
    Expr::UnaryOp {
      op: UnaryOperator::Minus,
      operand,
    } => {
      num = -1;
      operand.as_ref().clone()
    }
    other => other.clone(),
  };
  let mut items: Vec<(Expr, i128)> = Vec::new();
  for f in collect_multiplicative_factors(&work) {
    match &f {
      Expr::Integer(n) => num = num.checked_mul(*n)?,
      Expr::FunctionCall { name, args }
        if name == "Rational" && args.len() == 2 =>
      {
        if let (Expr::Integer(a), Expr::Integer(b)) = (&args[0], &args[1]) {
          num = num.checked_mul(*a)?;
          den = den.checked_mul(*b)?;
        } else {
          return None;
        }
      }
      Expr::BinaryOp {
        op: BinaryOperator::Power,
        left,
        right,
      } => match right.as_ref() {
        Expr::Integer(k) if *k >= 1 => items.push((left.as_ref().clone(), *k)),
        _ => return None,
      },
      Expr::FunctionCall { name, args }
        if name == "Power" && args.len() == 2 =>
      {
        match &args[1] {
          Expr::Integer(k) if *k >= 1 => items.push((args[0].clone(), *k)),
          _ => return None,
        }
      }
      other => items.push((other.clone(), 1)),
    }
  }
  Some((num, den, items))
}

/// FactorSquareFree of an explicit product or integer power of a sum:
/// each factor is processed on its own — numeric content extracted with
/// the FactorTerms sign rule, its primitive square-free factored — then
/// equal bases merge and sum factors sort by ascending degree and
/// coefficient order. The structure stays unexpanded, matching
/// wolframscript: FactorSquareFree[(2x-2)(3x+6)] → 6*(-1+x)*(2+x),
/// (x²-2x+1)^2 → (-1+x)^4, (x-1)(1-x) → -(-1+x)^2, while a square-free
/// power base is kept whole ((x²-1)^2 stays).
/// Returns Ok(None) when the input is not product-shaped (or on
/// overflow), letting the caller run the expand-based paths.
fn product_square_free(expr: &Expr) -> Result<Option<Expr>, InterpreterError> {
  let is_sum = |e: &Expr| -> bool {
    matches!(
      e,
      Expr::BinaryOp {
        op: BinaryOperator::Plus | BinaryOperator::Minus,
        ..
      }
    ) || matches!(e, Expr::FunctionCall { name, .. } if name == "Plus")
  };

  // Shape gate: a Times product, an integer power of a sum, or a
  // negation of either. Everything else uses the expand-based paths.
  let inner = match expr {
    Expr::UnaryOp {
      op: UnaryOperator::Minus,
      operand,
    } => operand.as_ref(),
    other => other,
  };
  let is_times = matches!(
    inner,
    Expr::BinaryOp {
      op: BinaryOperator::Times,
      ..
    }
  ) || matches!(inner, Expr::FunctionCall { name, .. } if name == "Times");
  let is_pow_of_sum = match inner {
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      left,
      right,
    } => matches!(right.as_ref(), Expr::Integer(k) if *k >= 2) && is_sum(left),
    Expr::FunctionCall { name, args } if name == "Power" && args.len() == 2 => {
      matches!(&args[1], Expr::Integer(k) if *k >= 2) && is_sum(&args[0])
    }
    _ => false,
  };
  if !is_times && !is_pow_of_sum {
    return Ok(None);
  }

  let Some((mut cnum, mut cden, top_items)) = decompose_content_factors(expr)
  else {
    return Ok(None);
  };

  let mut items: Vec<(Expr, i128)> = Vec::new();
  let mut sum_changed = false;
  let merge = |base: Expr, exp: i128, items: &mut Vec<(Expr, i128)>| {
    let key = expr_to_string(&base);
    if let Some(entry) =
      items.iter_mut().find(|(b, _)| expr_to_string(b) == key)
    {
      entry.1 += exp;
    } else {
      items.push((base, exp));
    }
  };

  for (base, exp) in top_items {
    if !is_sum(&base) {
      merge(base, exp, &mut items);
      continue;
    }
    // Extract the numeric content (FactorTerms sign rule) so (1-x) and
    // (x-1) merge into the same primitive base.
    let terms = collect_additive_terms(&base);
    let (primitive, c_n, c_d) = match rational_content(&terms) {
      Some((n, d, coeffs)) if n != 0 && (n != 1 || d != 1) => {
        sum_changed = true;
        (build_sum(divide_terms_by(&terms, &coeffs, n, d)), n, d)
      }
      _ => (base.clone(), 1, 1),
    };
    let exp_u32 = u32::try_from(exp).ok();
    let (Some(eu), Some(cn_pow), Some(cd_pow)) = (
      exp_u32,
      exp_u32.and_then(|e| c_n.checked_pow(e)),
      exp_u32.and_then(|e| c_d.checked_pow(e)),
    ) else {
      return Ok(None);
    };
    let _ = eu;
    let (Some(new_cnum), Some(new_cden)) =
      (cnum.checked_mul(cn_pow), cden.checked_mul(cd_pow))
    else {
      return Ok(None);
    };
    cnum = new_cnum;
    cden = new_cden;

    // Square-free factor the primitive (a sum, so this recursion cannot
    // re-enter the product path).
    let factored = factor_square_free_ast(std::slice::from_ref(&primitive))?;
    if expr_to_string(&factored) != expr_to_string(&primitive) {
      sum_changed = true;
    }
    let Some((n2, d2, sub_items)) = decompose_content_factors(&factored) else {
      return Ok(None);
    };
    let (Some(n2_pow), Some(d2_pow)) =
      (n2.checked_pow(exp as u32), d2.checked_pow(exp as u32))
    else {
      return Ok(None);
    };
    let (Some(new_cnum), Some(new_cden)) =
      (cnum.checked_mul(n2_pow), cden.checked_mul(d2_pow))
    else {
      return Ok(None);
    };
    cnum = new_cnum;
    cden = new_cden;
    for (b, e) in sub_items {
      let Some(total) = e.checked_mul(exp) else {
        return Ok(None);
      };
      merge(b, total, &mut items);
    }
  }

  // Coprime refinement: two bases sharing a factor g become their
  // cofactors and g, with the exponents added, so the result is square-free
  // even when the input factors were not coprime:
  // (x²-1)(x+1) → (-1+x)(1+x)², (x²-4)(x+2)² → (-2+x)(2+x)³.
  let eval = crate::evaluator::evaluate_expr_to_expr;
  'refine: loop {
    for i in 0..items.len() {
      for j in (i + 1)..items.len() {
        if !is_sum(&items[i].0) || !is_sum(&items[j].0) {
          continue;
        }
        let g = eval(&call(
          "PolynomialGCD",
          vec![items[i].0.clone(), items[j].0.clone()],
        ))?;
        if crate::functions::math_ast::is_concrete_number(&g) {
          continue;
        }
        let (b_j, e_j) = items.remove(j);
        let (b_i, e_i) = items.remove(i);
        let cofactor = |b: &Expr| {
          eval(&call(
            "Cancel",
            vec![times2(b.clone(), pow2(g.clone(), Expr::Integer(-1)))],
          ))
        };
        let pieces = [
          (cofactor(&b_i)?, e_i),
          (cofactor(&b_j)?, e_j),
          (g.clone(), e_i + e_j),
        ];
        for (piece, exp) in pieces {
          let factored = factor_square_free_ast(std::slice::from_ref(&piece))?;
          let Some((n, d, sub_items)) = decompose_content_factors(&factored)
          else {
            return Ok(None);
          };
          let (Some(n_pow), Some(d_pow)) = (
            u32::try_from(exp).ok().and_then(|e| n.checked_pow(e)),
            u32::try_from(exp).ok().and_then(|e| d.checked_pow(e)),
          ) else {
            return Ok(None);
          };
          let (Some(new_cnum), Some(new_cden)) =
            (cnum.checked_mul(n_pow), cden.checked_mul(d_pow))
          else {
            return Ok(None);
          };
          cnum = new_cnum;
          cden = new_cden;
          for (b, e) in sub_items {
            if !crate::functions::math_ast::is_concrete_number(&b) {
              merge(b, e * exp, &mut items);
            }
          }
        }
        sum_changed = true;
        continue 'refine;
      }
    }
    break;
  }

  (cnum, cden) = rat_reduce(cnum, cden);

  // A pure sign flip around one untouched square-free sum is not a
  // factorization: FactorSquareFree[-x - y] (Times[-1, x + y]) stays
  // -x - y. Fall through to the expand-based paths, which return the
  // input unchanged.
  if items.len() == 1
    && items[0].1 == 1
    && cnum.abs() == 1
    && cden == 1
    && !sum_changed
  {
    return Ok(None);
  }

  // Sort sum factors by ascending degree, then ascending leading
  // coefficient (wolframscript lists (2-5x+2x²+x³) before (-5-x+5x²+5x³):
  // leading 1 < 5), then termwise on the nonzero (degree, coefficient)
  // terms ascending — zero coefficients are skipped, so (-2+x³) precedes
  // (2-4x²+x³) (constants -2 < 2) and (1+x+x³) precedes (1-x²+x³) (the x
  // term outranks the x² term) — all wolframscript-verified. Non-sum
  // factors keep their positions relative to each other; the final
  // reorder pass places them against the sums (x² after (-1+x), before
  // (1+x)).
  // Sums in different variables keep the canonical product order:
  // (3 + x^3)*(2 + y).
  let univariate = super::simplify::find_single_variable(expr).is_some();
  let sum_key = |e: &Expr| -> Option<(usize, i128, Vec<(usize, i128)>)> {
    if !univariate || !is_sum(e) {
      return None;
    }
    let var = super::simplify::find_single_variable(e)?;
    let coeffs = extract_poly_coeffs(e, &var)?;
    let deg = coeffs.len().saturating_sub(1);
    let lead = coeffs.last().copied().unwrap_or(0);
    let terms: Vec<(usize, i128)> = coeffs
      .iter()
      .enumerate()
      .filter(|&(_, &c)| c != 0)
      .map(|(i, &c)| (i, c))
      .collect();
    Some((deg, lead, terms))
  };
  // Symbol monomials (x, x²) start before the sums (the reorder pass
  // then applies the decoded monomial-vs-sum rule); other factors like
  // Sin[x] go after them: wolframscript writes (-1 + x)^2*Sin[x].
  let is_symbol_factor = |e: &Expr| -> bool {
    match e {
      Expr::Identifier(_) | Expr::Constant(_) => true,
      Expr::BinaryOp {
        op: BinaryOperator::Power,
        left,
        ..
      } => matches!(left.as_ref(), Expr::Identifier(_) | Expr::Constant(_)),
      Expr::FunctionCall { name, args }
        if name == "Power" && args.len() == 2 =>
      {
        matches!(&args[0], Expr::Identifier(_) | Expr::Constant(_))
      }
      _ => false,
    }
  };
  let rank = |e: &Expr| -> (u8, Option<(usize, i128, Vec<(usize, i128)>)>) {
    match sum_key(e) {
      Some(k) => (1, Some(k)),
      None if is_symbol_factor(e) => (0, None),
      None => (2, None),
    }
  };
  items.sort_by_key(|(a, _)| rank(a));

  let mut factors: Vec<Expr> = Vec::new();
  let negate = cnum < 0 && cnum == -1 && cden == 1;
  if negate {
    // handled by a UnaryOp wrapper below
  } else if cden != 1 {
    factors.push(call(
      "Rational",
      vec![Expr::Integer(cnum), Expr::Integer(cden)],
    ));
  } else if cnum != 1 {
    factors.push(Expr::Integer(cnum));
  }
  for (base, exp) in items {
    factors.push(if exp == 1 {
      base
    } else {
      pow2(base, Expr::Integer(exp))
    });
  }
  if factors.is_empty() {
    return Ok(Some(Expr::Integer(if negate { -1 } else { 1 })));
  }
  let product = if factors.len() == 1 {
    factors.remove(0)
  } else {
    build_product(factors)
  };
  let product = reorder_factored_product(product);
  Ok(Some(if negate { neg1(product) } else { product }))
}

/// The numerator and the denominator of an expression that is no polynomial
/// with integer coefficients (`x^2/4 - 1`, `(x + 1)/x`).
fn square_free_fraction(
  e: &Expr,
) -> Result<Option<(Expr, Expr)>, InterpreterError> {
  use crate::evaluator::evaluate_function_call_ast as eval_call;
  if matches!(e, Expr::List(_))
    || crate::functions::math_ast::contains_inexact_real(e)
  {
    return Ok(None);
  }
  let together = eval_call("Together", std::slice::from_ref(e))?;
  let denominator = eval_call("Denominator", std::slice::from_ref(&together))?;
  if matches!(denominator, Expr::Integer(1)) {
    return Ok(None);
  }
  Ok(Some((eval_call("Numerator", &[together])?, denominator)))
}

pub fn factor_square_free_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if let [e] = args
    && let Some((numerator, denominator)) = square_free_fraction(e)?
  {
    return crate::evaluator::evaluate_expr_to_expr(&div2(
      factor_square_free_ast(&[numerator])?,
      factor_square_free_ast(&[denominator])?,
    ));
  }
  // With machine numbers it is Factor's own numerical factorization where
  // roots repeat; other polynomials only lose their leading coefficient.
  if let [e] = args
    && !matches!(e, Expr::List(_))
    && crate::syntax::contains_inexact(e)
  {
    if let Some(product) =
      super::machine_fractions::machine_factors(e, |base| {
        factor_square_free_ast(std::slice::from_ref(base))
      })?
    {
      return Ok(product);
    }
    let factored = factor_ast(args)?;
    let repeats = collect_multiplicative_factors(&factored).iter().any(|f| {
      crate::functions::symbolic_sums::as_power(f).is_some()
        || matches!(f, Expr::Identifier(_))
    });
    return Ok(if repeats {
      factored
    } else {
      super::machine_fractions::machine_monic(e).unwrap_or(factored)
    });
  }
  // Monomial factors take their canonical position against sum factors
  // (x*(-5 + 3*x), not (-5 + 3*x)*x), exactly like factor_ast.
  let result = factor_square_free_ast_impl(args)?;
  canonical_factored_result(square_free_content_sign(result))
}

/// Square-free factors use monomial-content variables first when choosing
/// their leading coefficient, unlike Factor's alphabetical variable order.
fn square_free_content_sign(result: Expr) -> Expr {
  let Some((mut numerator, denominator, items)) =
    decompose_content_factors(&result)
  else {
    return result;
  };
  let mut priority: Vec<String> = items
    .iter()
    .filter_map(|(base, _)| {
      if let Expr::Identifier(name) = base {
        Some(name.clone())
      } else {
        None
      }
    })
    .collect();
  priority.sort();
  priority.dedup();
  if priority.is_empty() {
    return result;
  }
  let mut changed = false;
  let mut factors = Vec::new();
  for (base, exponent) in items {
    let terms = collect_additive_terms(&base);
    let base = if terms.len() > 1
      && rational_content_with_priority(&terms, &priority)
        .is_some_and(|(n, _, _)| n < 0)
    {
      if exponent % 2 != 0 {
        let Some(negated) = numerator.checked_neg() else {
          return result;
        };
        numerator = negated;
      }
      changed = true;
      expand_and_combine(&neg1(base))
    } else {
      base
    };
    factors.push(if exponent == 1 {
      base
    } else {
      pow2(base, Expr::Integer(exponent))
    });
  }
  if !changed {
    return result;
  }
  let negate = numerator == -1 && denominator == 1;
  if denominator != 1 {
    factors.insert(
      0,
      call(
        "Rational",
        vec![Expr::Integer(numerator), Expr::Integer(denominator)],
      ),
    );
  } else if numerator != 1 && !negate {
    factors.insert(0, Expr::Integer(numerator));
  }
  let product = build_product(factors);
  if negate { neg1(product) } else { product }
}

fn factor_square_free_ast_impl(
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  if args.len() != 1 {
    return Err(InterpreterError::EvaluationError(
      "FactorSquareFree expects exactly 1 argument".into(),
    ));
  }

  // Thread over List
  if let Expr::List(items) = &args[0] {
    let results: Result<Vec<Expr>, InterpreterError> = items
      .iter()
      .map(|item| factor_square_free_ast(std::slice::from_ref(item)))
      .collect();
    return Ok(Expr::List(results?.into()));
  }

  // An explicit product (or integer power of a sum) factors square-free
  // per factor, keeping the structure unexpanded.
  if let Some(result) = product_square_free(&args[0])? {
    return Ok(result);
  }

  let expanded = expand_and_combine(&args[0]);

  let Some(var) = find_single_variable(&expanded) else {
    return multivariate_square_free(&args[0], &expanded);
  };

  let Some(coeffs) = extract_poly_coeffs(&expanded, &var) else {
    return Ok(expanded);
  };

  // Factor out GCD of coefficients (content)
  let content = coeffs
    .iter()
    .copied()
    .filter(|&c| c != 0)
    .fold(0i128, gcd_i128);
  if content == 0 {
    return Ok(Expr::Integer(0));
  }

  let pp: Vec<i128> = coeffs.iter().map(|c| c / content).collect();

  // Make leading coefficient positive
  let (sign, pp) = if pp.last().is_some_and(|&c| c < 0) {
    (-1i128, pp.iter().map(|c| -c).collect::<Vec<_>>())
  } else {
    (1, pp)
  };
  let overall = content * sign;

  // Use Yun's algorithm for square-free factorization, then further factor each component
  let sff = yun_square_free(&pp);

  if sff.is_empty() {
    if overall == 1 {
      return Ok(expanded);
    }
    let poly_expr = int_coeffs_to_canonical_expr(&pp, &var);
    return Ok(build_product(vec![Expr::Integer(overall), poly_expr]));
  }

  // Split out x factors from each square-free component
  let mut all_pairs: Vec<(Vec<i128>, i128)> = Vec::new();
  for (factor_coeffs, mult) in &sff {
    let (x_pow, remaining) = split_x_factor(factor_coeffs);
    if x_pow > 0 {
      // x^x_pow with this multiplicity -> x with mult * x_pow
      all_pairs.push((vec![0, 1], *mult * x_pow as i128));
      if remaining.len() > 1 || (remaining.len() == 1 && remaining[0] != 1) {
        all_pairs.push((remaining, *mult));
      }
    } else {
      all_pairs.push((factor_coeffs.clone(), *mult));
    }
  }

  // Sort by constant term (ascending) for consistent output
  all_pairs.sort_by_key(|(c, _)| c[0]);

  // A square-free polynomial with unit content stays untouched:
  // FactorSquareFree[1 - x] → 1 - x in wolframscript, not -(-1 + x).
  if overall.abs() == 1 && all_pairs.len() == 1 && all_pairs[0].1 == 1 {
    return Ok(expanded);
  }

  let mut result_factors: Vec<Expr> = Vec::new();

  // A -1 content wraps the whole product as a negation so several
  // factors display as -(x^2*(1 + x)), matching wolframscript.
  let negate = overall == -1;
  if overall != 1 && !negate {
    result_factors.push(Expr::Integer(overall));
  }

  for (factor_coeffs, mult) in &all_pairs {
    let factor_expr = int_coeffs_to_canonical_expr(factor_coeffs, &var);
    if *mult == 1 {
      result_factors.push(factor_expr);
    } else {
      result_factors.push(pow2(factor_expr, Expr::Integer(*mult)));
    }
  }

  if result_factors.is_empty() {
    return Ok(Expr::Integer(overall));
  }

  let product = if result_factors.len() == 1 {
    result_factors.remove(0)
  } else {
    build_product(result_factors)
  };
  Ok(if negate { neg1(product) } else { product })
}

/// FactorSquareFreeList[poly] - returns {{f1, e1}, {f2, e2}, ...}
/// where poly = f1^e1 * f2^e2 * ..., and each fi is square-free.
/// The first entry is always {numeric_coefficient, 1}.
/// Compute the formal derivative of a polynomial given as coefficient vector.
/// Returns `None` when a coefficient overflows `i128`.
fn poly_derivative(p: &[i128]) -> Option<Vec<i128>> {
  if p.len() <= 1 {
    return Some(vec![0]);
  }
  p.iter()
    .enumerate()
    .skip(1)
    .map(|(i, &c)| c.checked_mul(i as i128))
    .collect()
}

/// Split a coefficient vector into x^k and the remaining polynomial.
/// E.g., [0, 0, 1, -1] (= x^2 - x^3) becomes (2, [1, -1]) meaning x^2 * (1 - x).
fn split_x_factor(coeffs: &[i128]) -> (usize, Vec<i128>) {
  let leading_zeros = coeffs.iter().take_while(|&&c| c == 0).count();
  if leading_zeros == 0 || leading_zeros >= coeffs.len() {
    return (0, coeffs.to_vec());
  }
  (leading_zeros, coeffs[leading_zeros..].to_vec())
}

/// Square-free factorization using Yun's algorithm.
/// Returns pairs (factor_coeffs, multiplicity) where each factor is square-free.
/// The input polynomial should be primitive (content already extracted).
fn yun_square_free(pp: &[i128]) -> Vec<(Vec<i128>, i128)> {
  use crate::functions::polynomial_ast::cancel::{poly_exact_divide, poly_gcd};

  if pp.len() <= 1 {
    return vec![];
  }

  // A derivative or remainder too large for `i128`: the same
  // decomposition in big-integer arithmetic.
  let big = || {
    super::mfactor::square_free_int_coeffs(pp)
      .unwrap_or_else(|| vec![(pp.to_vec(), 1)])
  };
  let Some(fp) = poly_derivative(pp) else {
    return big();
  };
  let Some(g) = poly_gcd(pp, &fp) else {
    return big();
  };

  // If GCD is constant (degree 0), polynomial is already square-free
  let g_is_one =
    g.len() == 1 || (g.iter().rev().skip(1).all(|&c| c == 0) && g[0] != 0);
  if g_is_one {
    return vec![(pp.to_vec(), 1)];
  }

  let Some(mut w) = poly_exact_divide(pp, &g) else {
    return big();
  };

  let mut result: Vec<(Vec<i128>, i128)> = Vec::new();
  let mut g = g;
  let mut i: i128 = 1;

  loop {
    if g.len() <= 1 || (g.iter().rev().skip(1).all(|&c| c == 0) && g[0] != 0) {
      break;
    }

    let Some(y) = poly_gcd(&w, &g) else {
      return big();
    };
    let Some(z) = poly_exact_divide(&w, &y) else {
      return big();
    };

    // z is the square-free factor with multiplicity i
    let z_is_trivial =
      z.len() == 1 && (z[0] == 1 || z[0] == -1) || z.is_empty();
    if !z_is_trivial {
      // Normalize: make monic-positive
      let mut zn = z;
      if zn.last().is_some_and(|&c| c < 0) {
        zn = zn.iter().map(|c| -c).collect();
      }
      let zg = zn.iter().copied().filter(|&c| c != 0).fold(0i128, gcd_i128);
      if zg > 1 {
        zn = zn.iter().map(|c| c / zg).collect();
      }
      result.push((zn, i));
    }

    g = match poly_exact_divide(&g, &y) {
      Some(q) => q,
      None => return big(),
    };
    w = y;
    i += 1;
  }

  // If w is non-trivial, it's a factor with multiplicity i
  let w_is_trivial = w.len() == 1 && (w[0] == 1 || w[0] == -1) || w.is_empty();
  if !w_is_trivial {
    let mut wn = w;
    if wn.last().is_some_and(|&c| c < 0) {
      wn = wn.iter().map(|c| -c).collect();
    }
    let wg = wn.iter().copied().filter(|&c| c != 0).fold(0i128, gcd_i128);
    if wg > 1 {
      wn = wn.iter().map(|c| c / wg).collect();
    }
    result.push((wn, i));
  }

  result
}

pub fn factor_square_free_list_ast(
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  if args.len() != 1 {
    return Err(InterpreterError::EvaluationError(
      "FactorSquareFreeList expects exactly 1 argument".into(),
    ));
  }
  let args = &[without_common_factors(&args[0])?];
  if crate::functions::predicate_ast::is_complex_number(&args[0]) {
    let factor = vec![args[0].clone(), Expr::Integer(1)];
    return Ok(Expr::List(vec![Expr::List(factor.into())].into()));
  }
  // An association is a factor of its own.
  if matches!(&args[0], Expr::Association(_)) {
    let pair = |e: Expr| Expr::List(vec![e, Expr::Integer(1)].into());
    return Ok(Expr::List(
      vec![pair(Expr::Integer(1)), pair(args[0].clone())].into(),
    ));
  }

  if square_free_fraction(&args[0])?.is_some() {
    return factored_expr_to_list(&factor_square_free_ast(args)?, true);
  }

  // An explicit product keeps its factors, as FactorSquareFree does:
  // (3x + x²)(1 + x + x²) lists x, 3 + x and 1 + x + x² separately rather
  // than refactoring the expanded quartic.
  if let Some(product) = product_square_free(&args[0])? {
    let list = factored_expr_to_list(&product, false)?;
    // A power p^k lists the factors of p, so p sets the exponent gcd:
    // (x - x^3)^2 gives {x, 2}, {-1 + x^2, 2}.
    let source = match &args[0] {
      Expr::FunctionCall { name, args }
        if name == "Power" && args.len() == 2 =>
      {
        &args[0]
      }
      Expr::BinaryOp {
        op: BinaryOperator::Power,
        left,
        ..
      } => left.as_ref(),
      other => other,
    };
    let expanded = expand_and_combine(source);
    if let Some(var) = find_single_variable(&expanded)
      && let Some(coeffs) = extract_poly_coeffs(&expanded, &var)
      && let Expr::List(entries) = &list
    {
      let mut entries = entries.to_vec();
      let start = entries
        .iter()
        .position(|e| {
          matches!(e, Expr::List(p) if p.len() == 2
            && !crate::functions::math_ast::is_concrete_number(&p[0]))
        })
        .unwrap_or(entries.len());
      if let Some(sorted) =
        order_square_free_factors(&entries[start..], &var, &coeffs)
      {
        entries.truncate(start);
        entries.extend(sorted);
      }
      return Ok(Expr::List(entries.into()));
    }
    return Ok(list);
  }

  let expanded = expand_and_combine(&args[0]);

  // Handle zero
  if matches!(&expanded, Expr::Integer(0)) {
    return Ok(Expr::List(
      vec![Expr::List(vec![Expr::Integer(0), Expr::Integer(1)].into())].into(),
    ));
  }

  // Handle pure numeric
  if let Expr::Integer(n) = &expanded {
    return Ok(Expr::List(
      vec![Expr::List(vec![Expr::Integer(*n), Expr::Integer(1)].into())].into(),
    ));
  }

  // Anything the univariate integer path below cannot represent —
  // several variables, or coefficients outside i128 — goes through
  // `FactorSquareFree`, which already matches wolframscript there,
  // decomposed the same way `FactorList` decomposes `Factor`. Returning
  // `{{expr, 1}}` here used to drop even the unit entry, so
  // `FactorSquareFreeList[-x - y]` came back as `{{-x - y, 1}}` instead of
  // `{{-1, 1}, {x + y, 1}}`.
  let Some(var) = find_single_variable(&expanded) else {
    return factored_expr_to_list(&factor_square_free_ast(args)?, false);
  };

  let Some(coeffs) = extract_poly_coeffs(&expanded, &var) else {
    return factored_expr_to_list(&factor_square_free_ast(args)?, false);
  };

  // Factor out GCD of coefficients (content)
  let content = coeffs
    .iter()
    .copied()
    .filter(|&c| c != 0)
    .fold(0i128, gcd_i128);
  if content == 0 {
    return Ok(Expr::List(
      vec![Expr::List(vec![Expr::Integer(0), Expr::Integer(1)].into())].into(),
    ));
  }

  let pp: Vec<i128> = coeffs.iter().map(|c| c / content).collect();

  // Make leading coefficient positive
  let (sign, pp) = if pp.last().is_some_and(|&c| c < 0) {
    (-1i128, pp.iter().map(|c| -c).collect::<Vec<_>>())
  } else {
    (1, pp)
  };
  let overall = content * sign;

  // Use Yun's algorithm for square-free factorization, then further factor each component
  let sff = yun_square_free(&pp);

  // Build result list: {overall, 1}, then {factor, mult} pairs
  let mut result = vec![Expr::List(
    vec![Expr::Integer(overall), Expr::Integer(1)].into(),
  )];

  // Split out x factors from each square-free component
  let mut pairs: Vec<(Vec<i128>, i128)> = Vec::new();
  for (factor_coeffs, mult) in &sff {
    let (x_pow, remaining) = split_x_factor(factor_coeffs);
    if x_pow > 0 {
      pairs.push((vec![0, 1], *mult * x_pow as i128));
      if remaining.len() > 1 || (remaining.len() == 1 && remaining[0] != 1) {
        pairs.push((remaining, *mult));
      }
    } else {
      pairs.push((factor_coeffs.clone(), *mult));
    }
  }

  for (factor_coeffs, mult) in &pairs {
    let factor_expr = int_coeffs_to_canonical_expr(factor_coeffs, &var);
    result.push(Expr::List(vec![factor_expr, Expr::Integer(*mult)].into()));
  }
  if let Some(sorted) = order_square_free_factors(&result[1..], &var, &pp) {
    result.truncate(1);
    result.extend(sorted);
  }

  Ok(Expr::List(result.into()))
}

/// Wolfram factors a univariate polynomial in y = x^g, g the gcd of its
/// exponents, and lists the square-free factors by their degree in y, then
/// as Sort orders the polynomials in y. The bare factor x is y there:
/// {x, 2}, {-5 + 2*x, 1}, but {-1 + x^2, 1}, {x, 2} and {x, 2},
/// {-2 + x^4, 1} (wolframscript-verified). `coeffs` are the whole
/// polynomial's; `None` when a factor is no integer polynomial in `var`.
fn order_square_free_factors(
  entries: &[Expr],
  var: &str,
  coeffs: &[i128],
) -> Option<Vec<Expr>> {
  let g = coeffs
    .iter()
    .enumerate()
    .filter(|(_, c)| **c != 0)
    .fold(0usize, |acc, (i, _)| {
      let (mut a, mut b) = (acc, i);
      while b != 0 {
        (a, b) = (b, a % b);
      }
      a
    })
    .max(1);
  let mut keyed = Vec::with_capacity(entries.len());
  for entry in entries {
    let Expr::List(pair) = entry else { return None };
    let factor = pair.first()?;
    let factor_coeffs = extract_poly_coeffs(factor, var)?;
    let deflated: Vec<i128> = if factor_coeffs.as_slice() == [0, 1] {
      vec![0, 1]
    } else {
      factor_coeffs.iter().step_by(g).copied().collect()
    };
    let key = int_coeffs_to_canonical_expr(&deflated, var);
    keyed.push((deflated.len(), key, entry.clone()));
  }
  crate::functions::list_helpers_ast::sort_by_tolerant(
    &mut keyed,
    |(la, ka, _), (lb, kb, _)| {
      la.cmp(lb)
        .then_with(|| crate::functions::list_helpers_ast::canonical_cmp(ka, kb))
    },
  );
  Some(keyed.into_iter().map(|(_, _, entry)| entry).collect())
}

/// Extract the integer GCD content from a multi-variable expanded
/// polynomial. The sign comes from the first (canonical-leading) term —
/// Wolfram's `FactorTermsList[3*(-1+2x)*(-1+y)*(1-a)]` returns
/// `{-3, -1+a+2*x-...}` because the leading term `-6*a*x*y` is negative.
fn extract_multi_var_content(expanded: &Expr) -> Expr {
  // Collect Plus summands.
  let summands: Vec<Expr> = match expanded {
    Expr::FunctionCall { name, args } if name == "Plus" => args.to_vec(),
    Expr::BinaryOp {
      op: BinaryOperator::Plus,
      left,
      right,
    } => {
      let mut v = Vec::new();
      collect_plus(left, &mut v);
      collect_plus(right, &mut v);
      v
    }
    _ => vec![expanded.clone()],
  };

  // Extract the integer coefficient from each term.
  fn term_coeff(term: &Expr) -> Option<i128> {
    match term {
      Expr::Integer(n) => Some(*n),
      Expr::UnaryOp {
        op: UnaryOperator::Minus,
        operand,
      } => term_coeff(operand).map(|c| -c),
      Expr::FunctionCall { name, args } if name == "Times" => {
        // Find an integer coefficient (default to 1, with sign tracked).
        let mut coeff: i128 = 1;
        for a in args {
          if let Expr::Integer(n) = a {
            coeff *= n;
          } else if let Expr::UnaryOp {
            op: UnaryOperator::Minus,
            operand,
          } = a
            && let Expr::Integer(n) = operand.as_ref()
          {
            coeff *= -n;
          }
        }
        Some(coeff)
      }
      Expr::BinaryOp {
        op: BinaryOperator::Times,
        left,
        right,
      } => match (left.as_ref(), right.as_ref()) {
        (Expr::Integer(n), _) | (_, Expr::Integer(n)) => Some(*n),
        _ => Some(1),
      },
      _ => Some(1),
    }
  }

  // Rational coefficients: the content is gcd/lcm with the lex-leading
  // term's sign (FactorTermsList[-x/2 - y/3] is {-1/6, 3*x + 2*y}).
  if let Some((n, d, term_coeffs)) = rational_content(&summands)
    && d != 1
  {
    return Expr::List(
      vec![
        make_rational(n, d),
        build_sum(divide_terms_by(&summands, &term_coeffs, n, d)),
      ]
      .into(),
    );
  }
  let coeffs: Vec<i128> = summands.iter().filter_map(term_coeff).collect();
  if coeffs.is_empty() {
    return Expr::List(vec![Expr::Integer(1), expanded.clone()].into());
  }
  let abs_gcd = coeffs
    .iter()
    .copied()
    .filter(|&c| c != 0)
    .fold(0i128, gcd_i128);
  if abs_gcd == 0 {
    return Expr::List(vec![Expr::Integer(1), expanded.clone()].into());
  }
  // Sign: take the sign of the first non-constant non-zero coefficient.
  // In Wolfram canonical Plus order, a bare constant (e.g. `3`) is the
  // first summand; the sign of the FIRST VARIABLE term then determines
  // the content sign. This makes the primitive part's first variable
  // term positive — matching wolframscript:
  //   `FactorTermsList[6*(a+b)*(c-d)]` → `{6, a*c + b*c - a*d - b*d}`
  //     (first term is `6*a*c`; sign +; content +6)
  //   `FactorTermsList[3*(-1+2x)*(-1+y)*(1-a)]` →
  //     `{-3, -1 + a + 2*x - ...}`
  //     (first term is `3` constant, second is `-3*a`; sign −; content −3)
  // The lex-leading term decides when the coefficients are rational
  // (FactorTermsList[x - x^2 y] is {-1, -x + x^2*y}: x^2*y leads).
  let lex_sign = rational_content(&summands).map(|(n, _, _)| n.signum());
  let sign = if let Some(s) = lex_sign.filter(|s| *s != 0) {
    s
  } else {
    let mut found = None;
    for (i, c) in coeffs.iter().enumerate() {
      if *c == 0 {
        continue;
      }
      // Is this term a bare constant? `summands[i]` would be Integer or
      // UnaryOp(Minus, Integer).
      let is_const = matches!(
        &summands[i],
        Expr::Integer(_)
          | Expr::UnaryOp {
            op: UnaryOperator::Minus,
            ..
          }
      ) && match &summands[i] {
        Expr::Integer(_) => true,
        Expr::UnaryOp { operand, .. } => {
          matches!(operand.as_ref(), Expr::Integer(_))
        }
        _ => false,
      };
      if !is_const {
        found = Some(c.signum());
        break;
      }
    }
    // Fallback: if every term is a constant (single-term polynomial), use
    // its sign.
    found.unwrap_or_else(|| {
      coeffs.iter().find(|&&c| c != 0).map_or(1, |&c| c.signum())
    })
  };
  let signed_content = abs_gcd * sign;
  // Divide each summand's integer coefficient by signed_content and rebuild
  // the polynomial so the result stays in canonical expanded form (no
  // surrounding `(…)/n` fraction).
  fn divide_term(term: &Expr, div: i128) -> Expr {
    match term {
      Expr::Integer(n) => {
        if n % div == 0 {
          Expr::Integer(n / div)
        } else {
          divide_ast(&[term.clone(), Expr::Integer(div)])
            .unwrap_or_else(|_| term.clone())
        }
      }
      Expr::UnaryOp {
        op: UnaryOperator::Minus,
        operand,
      } => {
        let inner = divide_term(operand, div);
        times_ast(&[Expr::Integer(-1), inner])
          .unwrap_or_else(|_| neg1(divide_term(operand, div)))
      }
      Expr::FunctionCall { name, args } if name == "Times" => {
        let mut new_args = Vec::with_capacity(args.len());
        let mut consumed = false;
        for a in args {
          if !consumed
            && let Expr::Integer(n) = a
            && n % div == 0
          {
            let q = n / div;
            if q != 1 {
              new_args.push(Expr::Integer(q));
            }
            consumed = true;
            continue;
          }
          new_args.push(a.clone());
        }
        if !consumed {
          // No integer factor matched — prepend 1/div as a Rational.
          new_args.insert(0, crate::functions::math_ast::make_rational(1, div));
        }
        times_ast(&new_args).unwrap_or_else(|_| term.clone())
      }
      _ => divide_ast(&[term.clone(), Expr::Integer(div)])
        .unwrap_or_else(|_| term.clone()),
    }
  }
  let new_summands: Vec<Expr> = summands
    .iter()
    .map(|t| divide_term(t, signed_content))
    .collect();
  let primitive = match crate::functions::math_ast::plus_ast(&new_summands) {
    Ok(p) => p,
    Err(_) => expanded.clone(),
  };
  Expr::List(vec![Expr::Integer(signed_content), primitive].into())
}

fn collect_times_factors(expr: &Expr) -> Vec<Expr> {
  match expr {
    Expr::BinaryOp {
      op: BinaryOperator::Times,
      left,
      right,
    } => {
      let mut fs = collect_times_factors(left);
      fs.extend(collect_times_factors(right));
      fs
    }
    Expr::FunctionCall { name, args } if name == "Times" => args.to_vec(),
    _ => vec![expr.clone()],
  }
}

fn collect_plus(expr: &Expr, out: &mut Vec<Expr>) {
  match expr {
    Expr::FunctionCall { name, args } if name == "Plus" => {
      for a in args {
        collect_plus(a, out);
      }
    }
    Expr::BinaryOp {
      op: BinaryOperator::Plus,
      left,
      right,
    } => {
      collect_plus(left, out);
      collect_plus(right, out);
    }
    _ => out.push(expr.clone()),
  }
}

/// FactorTermsList[poly] - returns {content, primitive_part}
/// Whether `e` mentions a non-rational numeric constant such as E, Pi or
/// Sqrt[2].
fn contains_numeric_constant(e: &Expr) -> bool {
  match e {
    Expr::Constant(_) => true,
    Expr::Identifier(s) => matches!(
      s.as_str(),
      "E" | "Pi" | "Degree" | "GoldenRatio" | "EulerGamma" | "Catalan"
    ),
    Expr::FunctionCall { name, args } if name == "Power" && args.len() == 2 => {
      crate::functions::predicate_ast::is_numeric_q(&args[0])
        && !matches!(&args[1], Expr::Integer(_))
        || args.iter().any(contains_numeric_constant)
    }
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      left,
      right,
    } => {
      crate::functions::predicate_ast::is_numeric_q(left)
        && !matches!(right.as_ref(), Expr::Integer(_))
        || contains_numeric_constant(left)
        || contains_numeric_constant(right)
    }
    Expr::FunctionCall { args, .. } | Expr::List(args) => {
      args.iter().any(contains_numeric_constant)
    }
    Expr::BinaryOp { left, right, .. } => {
      contains_numeric_constant(left) || contains_numeric_constant(right)
    }
    Expr::UnaryOp { operand, .. } => contains_numeric_constant(operand),
    _ => false,
  }
}

/// The call left as it is, with a message, when its second argument is no
/// variable (a number does as one).
fn invalid_factor_variable(head: &str, args: &[Expr]) -> Option<Expr> {
  let given = args.get(1)?;
  if matches!(given, Expr::List(_))
    || crate::functions::predicate_ast::is_numeric_q(given)
    || !crate::functions::calculus_ast::is_invalid_variable(given)
  {
    return None;
  }
  crate::emit_message(&crate::syntax::format_message_with_expr(
    &format!("{head}::ivar: "),
    given,
    " is not a valid variable.",
  ));
  Some(unevaluated(head, args))
}

/// The base and exponent of an integer power, `1/x` being `x^-1`.
fn split_integer_power(e: &Expr) -> Option<(Expr, i128)> {
  let (base, exponent) = match e {
    Expr::BinaryOp {
      op: BinaryOperator::Divide,
      left,
      right,
    } if matches!(left.as_ref(), Expr::Integer(1)) => {
      let (base, n) =
        split_integer_power(right).unwrap_or(((**right).clone(), 1));
      return Some((base, -n));
    }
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
  match exponent {
    Expr::Integer(n) => Some((base.clone(), *n)),
    _ => None,
  }
}

/// `FactorTermsList[p, {x1, …, xn}]`: the number, and then the factors of `p`
/// without any of the variables, those without `x1, …, x(n-1)`, and so on, up
/// to the factors with `x1`. `None` if `p` is no polynomial in them.
fn factor_terms_in_variables(
  expanded: &Expr,
  variables: &[Expr],
) -> Result<Option<Expr>, InterpreterError> {
  let mut names = Vec::with_capacity(variables.len());
  for variable in variables {
    let Expr::Identifier(name) = variable else {
      return Ok(None);
    };
    names.push(name.as_str());
  }
  let list = Expr::List(variables.to_vec().into());
  let polynomial = crate::evaluator::evaluate_function_call_ast(
    "PolynomialQ",
    &[expanded.clone(), list],
  )?;
  if names.is_empty()
    || !matches!(&polynomial, Expr::Identifier(t) if t == "True")
  {
    return Ok(None);
  }
  let content_and_rest = factor_terms_list_ast(std::slice::from_ref(expanded))?;
  let Expr::List(parts) = &content_and_rest else {
    return Ok(None);
  };
  let [content, primitive] = parts.as_slice() else {
    return Ok(None);
  };
  let factored = factor_ast(std::slice::from_ref(primitive))?;
  let mut groups: Vec<Vec<Expr>> = vec![Vec::new(); names.len() + 1];
  let mut content = content.clone();
  for factor in collect_times_factors(&factored) {
    if matches!(factor, Expr::Integer(_)) {
      content =
        crate::evaluator::evaluate_expr_to_expr(&times2(content, factor))?;
      continue;
    }
    // The group is the one of the first variable in the factor.
    let first = names
      .iter()
      .position(|name| contains_var(&factor, name))
      .unwrap_or(names.len());
    groups[names.len() - first].push(factor);
  }
  let mut result = vec![content];
  result.extend(groups.into_iter().map(|group| {
    if group.is_empty() {
      Expr::Integer(1)
    } else {
      expand_and_combine(&times(group))
    }
  }));
  Ok(Some(Expr::List(result.into())))
}

pub fn factor_terms_list_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.is_empty() || args.len() > 2 {
    return Err(InterpreterError::EvaluationError(
      "FactorTermsList expects 1 or 2 arguments".into(),
    ));
  }

  if let Some(call) = invalid_factor_variable("FactorTermsList", args) {
    return Ok(call);
  }

  // A list is no polynomial: a vector says so, a matrix stays quietly.
  if let Expr::List(items) = &args[0] {
    if !items.iter().any(|i| matches!(i, Expr::List(_))) {
      crate::emit_message(&crate::syntax::format_message_with_expr(
        "General::poly: ",
        &args[0],
        " is not a polynomial.",
      ));
    }
    return Ok(Expr::FunctionCall {
      name: "FactorTermsList".to_string(),
      args: args.to_vec().into(),
    });
  }
  // A number is all content: {n, 1}, machine and complex numbers included.
  if matches!(
    crate::evaluator::evaluate_function_call_ast("NumberQ", &args[..1]),
    Ok(Expr::Identifier(ref t)) if t == "True"
  ) && !matches!(&args[0], Expr::Integer(0))
  {
    return Ok(Expr::List(vec![args[0].clone(), Expr::Integer(1)].into()));
  }

  let expanded = expand_and_combine(&args[0]);

  // Handle zero
  if matches!(&expanded, Expr::Integer(0)) {
    return Ok(Expr::List(vec![Expr::Integer(1), Expr::Integer(0)].into()));
  }

  // Handle pure integer
  if let Expr::Integer(n) = &expanded {
    return Ok(Expr::List(vec![Expr::Integer(*n), Expr::Integer(1)].into()));
  }

  let var = if args.len() == 2 {
    // Explicit variable given
    match &args[1] {
      Expr::Identifier(name) => Some(name.clone()),
      _ => None,
    }
  } else {
    find_single_variable(&expanded)
  };

  if let Some(Expr::List(variables)) = args.get(1)
    && let Some(parts) = factor_terms_in_variables(&expanded, variables)?
  {
    return Ok(parts);
  }

  let Some(var) = var else {
    // Multi-variable polynomial — extract the integer GCD content of the
    // expanded sum. Wolfram's `FactorTermsList[3*(-1+2*x)*(-1+y)*(1-a)]`
    // returns `{-3, ...}` because the leading (canonical-first) term in
    // the expanded form has a negative coefficient, and the absolute GCD
    // of all coefficients is 3.
    return Ok(extract_multi_var_content(&expanded));
  };

  // 2-arg form with a chosen variable: get the multi-var content, then
  // factor the primitive into (non-var part) × (var part) using Factor.
  // E.g. `FactorTermsList[3*(-1+2x)*(-1+y)*(1-a), x]` →
  // `{-3, 1-a-y+a*y, -1+2*x}`. The numeric content is taken from the
  // multi-var extraction; the polynomial-level split groups the
  // factored result by which factors mention `var`.
  if args.len() == 2 {
    let multi = extract_multi_var_content(&expanded);
    if let Expr::List(parts) = &multi
      && parts.len() == 2
      && let Expr::Integer(num_content) = &parts[0]
    {
      let mut content = Expr::Integer(*num_content);
      let mut primitive = parts[1].clone();
      // Pull rational content the integer-only multi-var pass misses:
      // FactorTermsList[x/2 - x^2/2, x] → {-1/2, 1, -x + x^2}.
      if *num_content == 1 {
        let terms = collect_additive_terms(&primitive);
        if let Some((num_gcd, den_lcm, term_coeffs)) = rational_content(&terms)
          && (num_gcd.abs() != 1 || den_lcm != 1)
        {
          primitive =
            build_sum(divide_terms_by(&terms, &term_coeffs, num_gcd, den_lcm));
          content = if den_lcm == 1 {
            Expr::Integer(num_gcd)
          } else {
            call(
              "Rational",
              vec![Expr::Integer(num_gcd), Expr::Integer(den_lcm)],
            )
          };
        }
      }
      let primitive = &primitive;
      // If the primitive doesn't actually depend on `var`, route to the
      // existing fallback below.
      if contains_var(primitive, &var) {
        let factored = factor_ast(std::slice::from_ref(primitive))?;
        let factors = collect_times_factors(&factored);
        let mut var_factors: Vec<Expr> = Vec::new();
        let mut non_var_factors: Vec<Expr> = Vec::new();
        // A negative power of the variable is no polynomial to split.
        let has_pole = |f: &Expr| {
          collect_additive_terms(f).iter().any(|term| {
            collect_times_factors(term).iter().any(|g| {
              split_integer_power(g).is_some_and(|(base, e)| {
                e < 0 && matches!(&base, Expr::Identifier(s) if *s == var)
              })
            })
          })
        };
        if factors.iter().any(has_pole) {
          return Ok(Expr::List(vec![content, primitive.clone()].into()));
        }
        // Neither is a function of it (`Sin[x]`, `x^y`): a constant factor.
        let is_kernel = |f: &Expr| match f {
          Expr::Identifier(_) => false,
          _ => {
            split_integer_power(f).is_none()
              && collect_additive_terms(f).len() == 1
          }
        };
        // Nor is a sum with a fractional power, or with the variable only in
        // functions: it is a constant factor as a whole.
        let fractional_power = |g: &Expr| {
          extract_power(g).is_some_and(|(base, e)| {
            contains_var(&base, &var)
              && matches!(&e, Expr::FunctionCall { name, .. }
                if name == "Rational")
          })
        };
        let is_constant_sum = |f: &Expr| {
          let factors: Vec<Expr> = collect_additive_terms(f)
            .iter()
            .flat_map(collect_times_factors)
            .collect();
          factors.iter().any(fractional_power)
            || !factors
              .iter()
              .any(|g| contains_var(g, &var) && !is_kernel(g))
        };
        let (constant, var_dependent): (Vec<Expr>, Vec<Expr>) =
          factors.into_iter().partition(|f| {
            contains_var(f, &var)
              && collect_additive_terms(f).len() > 1
              && is_constant_sum(f)
          });
        non_var_factors.extend(constant);
        for f in var_dependent {
          if contains_var(&f, &var) && !is_kernel(&f) {
            var_factors.push(f);
          } else {
            non_var_factors.push(f);
          }
        }
        let combine = |fs: Vec<Expr>| -> Expr {
          if fs.is_empty() {
            Expr::Integer(1)
          } else if fs.len() == 1 {
            fs.into_iter().next().unwrap()
          } else {
            times_ast(&fs).unwrap_or(Expr::Integer(1))
          }
        };
        let non_var_part = combine(non_var_factors);
        let var_part = combine(var_factors);
        // Expand both parts so their display matches wolframscript:
        // `1 - a - y + a*y` (not `(-1+a)*(-1+y)`) and `1 - 4*x + 4*x^2`
        // (not `(-1+2*x)^2`).
        let non_var_expanded = expand_and_combine(&non_var_part);
        let var_expanded = expand_and_combine(&var_part);
        return Ok(Expr::List(
          vec![content, non_var_expanded, var_expanded].into(),
        ));
      }
    }
  }

  let Some(coeffs) = extract_poly_coeffs(&expanded, &var) else {
    // Rational coefficients: extract the rational content num_gcd/den_lcm
    // (sign of the highest-degree term), matching wolframscript:
    // FactorTermsList[x/2 - x^2/2] → {-1/2, -x + x^2}.
    let terms = collect_additive_terms(&expanded);
    if let Some((num_gcd, den_lcm, term_coeffs)) = rational_content(&terms)
      && (num_gcd.abs() != 1
        || den_lcm != 1
        // A unit content still moves the sign out when every coefficient
        // is rational (FactorTermsList[1 - Sin[x]] is {-1, -1 + Sin[x]});
        // wolframscript leaves the sign of sums with constant factors such
        // as E or Pi alone (FactorTermsList[1 - E x] is {1, 1 - E*x}).
        || (num_gcd == -1 && !contains_numeric_constant(&expanded)))
    {
      let inner =
        build_sum(divide_terms_by(&terms, &term_coeffs, num_gcd, den_lcm));
      let content = if den_lcm == 1 {
        Expr::Integer(num_gcd)
      } else {
        call(
          "Rational",
          vec![Expr::Integer(num_gcd), Expr::Integer(den_lcm)],
        )
      };
      if args.len() == 2 {
        // The var-dependent primitive goes in the third slot; a
        // primitive independent of `var` is the non-var second slot
        // (FactorTermsList[3 f, x] → {3, f, 1}).
        if contains_var(&inner, &var) {
          return Ok(Expr::List(vec![content, Expr::Integer(1), inner].into()));
        }
        return Ok(Expr::List(vec![content, inner, Expr::Integer(1)].into()));
      }
      return Ok(Expr::List(vec![content, inner].into()));
    }
    // 2-arg form always returns a 3-element {numeric, non-var, var-part}
    // list. When we can't extract integer coefficients, conservatively
    // split off a numeric factor and route the rest based on whether it
    // depends on the chosen variable.
    if args.len() == 2 {
      if contains_var(&expanded, &var) {
        return Ok(Expr::List(
          vec![Expr::Integer(1), Expr::Integer(1), expanded].into(),
        ));
      }
      let (num_coeff, _key, var_factors) = decompose_term(&expanded);
      let non_var = if var_factors.is_empty() {
        Expr::Integer(1)
      } else if var_factors.len() == 1 {
        var_factors.into_iter().next().unwrap()
      } else {
        times(var_factors)
      };
      return Ok(Expr::List(
        vec![num_coeff, non_var, Expr::Integer(1)].into(),
      ));
    }
    return Ok(Expr::List(vec![Expr::Integer(1), expanded].into()));
  };

  // Compute content (GCD of coefficients)
  let content = coeffs
    .iter()
    .copied()
    .filter(|&c| c != 0)
    .fold(0i128, gcd_i128);
  if content == 0 {
    return Ok(Expr::List(vec![Expr::Integer(1), Expr::Integer(0)].into()));
  }

  // Include sign of leading (highest degree) coefficient in content
  let sign = if coeffs
    .iter()
    .rev()
    .find(|&&c| c != 0)
    .is_some_and(|&c| c < 0)
  {
    -1i128
  } else {
    1
  };
  let signed_content = content * sign;

  let pp: Vec<i128> = coeffs.iter().map(|c| c / signed_content).collect();
  let pp_expr = int_coeffs_to_canonical_expr(&pp, &var);

  if args.len() == 2 {
    // Two-arg form: {numerical_content, 1, primitive_part}
    return Ok(Expr::List(
      vec![Expr::Integer(signed_content), Expr::Integer(1), pp_expr].into(),
    ));
  }

  Ok(Expr::List(
    vec![Expr::Integer(signed_content), pp_expr].into(),
  ))
}

/// Convert integer coefficient array to canonical Expr representation
fn int_coeffs_to_canonical_expr(coeffs: &[i128], var: &str) -> Expr {
  // Build a polynomial Expr from coefficients and evaluate to canonical form
  let var_expr = id_expr(var);
  let mut terms: Vec<Expr> = Vec::new();

  for (i, &c) in coeffs.iter().enumerate() {
    if c == 0 {
      continue;
    }
    let term = if i == 0 {
      Expr::Integer(c)
    } else {
      let x_pow = if i == 1 {
        var_expr.clone()
      } else {
        pow2(var_expr.clone(), Expr::Integer(i as i128))
      };
      if c == 1 {
        x_pow
      } else if c == -1 {
        times2(Expr::Integer(-1), x_pow)
      } else {
        times2(Expr::Integer(c), x_pow)
      }
    };
    terms.push(term);
  }

  if terms.is_empty() {
    return Expr::Integer(0);
  }
  if terms.len() == 1 {
    return terms.remove(0);
  }

  // Combine into Plus
  let mut result = terms.remove(0);
  for t in terms {
    result = plus2(result, t);
  }

  // Evaluate to canonical form
  crate::evaluator::evaluate_expr_to_expr(&result).unwrap_or(result)
}

// ─── Multivariate Factoring (Kronecker Substitution) ────────────────

/// Match the AST of a^n ± b^n where a, b are distinct identifiers and n ≥ 2.
/// Returns `(a_name, b_name, n, is_minus)` where `is_minus == true` means
/// the second term carries a minus sign (i.e. a^n - b^n). The first variable
/// is whichever side carries the positive sign; for a^n + b^n the order from
/// the source is preserved.
fn match_homogeneous_binomial(
  expr: &Expr,
) -> Option<(String, String, u64, bool)> {
  // Extract ±var^n from a single term. Returns (var, n, positive).
  fn extract_term(t: &Expr) -> Option<(String, u64, bool)> {
    match t {
      Expr::BinaryOp {
        op: BinaryOperator::Power,
        left,
        right,
      } => {
        let v = match left.as_ref() {
          Expr::Identifier(s) => s.clone(),
          _ => return None,
        };
        let n = match right.as_ref() {
          Expr::Integer(k) if *k >= 2 => *k as u64,
          _ => return None,
        };
        Some((v, n, true))
      }
      Expr::FunctionCall { name, args }
        if name == "Power" && args.len() == 2 =>
      {
        let v = match &args[0] {
          Expr::Identifier(s) => s.clone(),
          _ => return None,
        };
        let n = match &args[1] {
          Expr::Integer(k) if *k >= 2 => *k as u64,
          _ => return None,
        };
        Some((v, n, true))
      }
      Expr::UnaryOp {
        op: UnaryOperator::Minus,
        operand,
      } => {
        let (v, n, _) = extract_term(operand)?;
        Some((v, n, false))
      }
      Expr::BinaryOp {
        op: BinaryOperator::Times,
        left,
        right,
      } if matches!(left.as_ref(), Expr::Integer(-1)) => {
        let (v, n, _) = extract_term(right)?;
        Some((v, n, false))
      }
      Expr::FunctionCall { name, args }
        if name == "Times"
          && args.len() == 2
          && matches!(&args[0], Expr::Integer(-1)) =>
      {
        let (v, n, _) = extract_term(&args[1])?;
        Some((v, n, false))
      }
      _ => None,
    }
  }

  let (t1, t2) = match expr {
    Expr::FunctionCall { name, args } if name == "Plus" && args.len() == 2 => {
      (&args[0], &args[1])
    }
    Expr::BinaryOp {
      op: BinaryOperator::Plus,
      left,
      right,
    } => (left.as_ref(), right.as_ref()),
    Expr::BinaryOp {
      op: BinaryOperator::Minus,
      left,
      right,
    } => {
      // a^n - b^n form
      let (v1, n1, sign1) = extract_term(left)?;
      let (v2, n2, _) = extract_term(right)?;
      if !sign1 || v1 == v2 || n1 != n2 {
        return None;
      }
      return Some((v1, v2, n1, true));
    }
    _ => return None,
  };

  let (v1, n1, sign1) = extract_term(t1)?;
  let (v2, n2, sign2) = extract_term(t2)?;
  if v1 == v2 || n1 != n2 {
    return None;
  }
  match (sign1, sign2) {
    (true, false) => Some((v1, v2, n1, true)),
    (false, true) => Some((v2, v1, n1, true)),
    (true, true) => Some((v1, v2, n1, false)),
    (false, false) => None,
  }
}

/// Build the homogeneous d-th cyclotomic polynomial Φ_d(a, b) as an Expr.
/// Φ_d(a, b) = sum_k c_k * a^k * b^(φ_d - k) where c_k is the coefficient
/// of x^k in the univariate Φ_d(x).
fn homogeneous_cyclotomic(d: u64, a: &str, b: &str) -> Expr {
  let coeffs = cyclotomic_poly(d);
  let deg = coeffs.len() - 1;
  let mut terms: Vec<Expr> = Vec::with_capacity(coeffs.len());
  for (k, &c) in coeffs.iter().enumerate() {
    if c == 0 {
      continue;
    }
    let a_pow = match k {
      0 => None,
      1 => Some(id_expr(a)),
      _ => Some(pow2(id_expr(a), Expr::Integer(k as i128))),
    };
    let b_exp = deg - k;
    let b_pow = match b_exp {
      0 => None,
      1 => Some(id_expr(b)),
      _ => Some(pow2(id_expr(b), Expr::Integer(b_exp as i128))),
    };
    let mut factors: Vec<Expr> = Vec::new();
    if c.abs() != 1 {
      factors.push(Expr::Integer(c.abs()));
    }
    if let Some(p) = a_pow {
      factors.push(p);
    }
    if let Some(p) = b_pow {
      factors.push(p);
    }
    let body = if factors.is_empty() {
      Expr::Integer(1)
    } else if factors.len() == 1 {
      factors.remove(0)
    } else {
      build_product(factors)
    };
    let signed = if c < 0 { neg1(body) } else { body };
    terms.push(signed);
  }
  let sum = if terms.len() == 1 {
    terms.remove(0)
  } else {
    build_sum(terms)
  };
  // Canonicalize term order via expand_and_combine (no actual expansion happens
  // since terms are already monomials).
  expand_and_combine(&sum)
}

/// Fast path for `Factor[a^n ± b^n]` via cyclotomic decomposition:
///   a^n - b^n = ∏_{d | n}            Φ_d(a, b)
///   a^n + b^n = ∏_{d | 2n, d ∤ n}    Φ_d(a, b)
/// Returns `None` if the input doesn't match the homogeneous binomial pattern
/// or if the result has only one factor (i.e. already irreducible).
fn try_factor_homogeneous_binomial(expr: &Expr) -> Option<Expr> {
  let (a, b, n, is_minus) = match_homogeneous_binomial(expr)?;

  let ds: Vec<u64> = if is_minus {
    divisors_of(n)
  } else {
    let dvs2n = divisors_of(2 * n);
    let dvsn: std::collections::HashSet<u64> =
      divisors_of(n).into_iter().collect();
    dvs2n.into_iter().filter(|d| !dvsn.contains(d)).collect()
  };

  if ds.len() < 2 {
    return None;
  }

  let mut factors: Vec<Expr> = ds
    .into_iter()
    .map(|d| homogeneous_cyclotomic(d, &a, &b))
    .collect();

  // Pull a leading minus out of any factor whose canonical first term is
  // negative: wolframscript writes Factor[-x^2 + y^2] as
  // -((x - y)*(x + y)), never (-x + y)*(x + y).
  let mut negated = false;
  for f in &mut factors {
    if expr_to_string(f).starts_with('-') {
      let terms = collect_additive_terms(f);
      *f =
        combine_and_build(&terms.iter().map(negate_term).collect::<Vec<_>>());
      negated = !negated;
    }
  }

  // Sort factors to match wolframscript's display order:
  //   degree ASC, then term count ASC, then min coefficient ASC.
  // This puts smaller-degree factors first, then within a degree the
  // shorter polynomials, then ones whose terms include negatives.
  factors.sort_by(|x, y| {
    let dx = factor_degree(x);
    let dy = factor_degree(y);
    if dx != dy {
      return dx.cmp(&dy);
    }
    let tx = factor_term_count(x);
    let ty = factor_term_count(y);
    if tx != ty {
      return tx.cmp(&ty);
    }
    let mx = min_term_coefficient(x);
    let my = min_term_coefficient(y);
    mx.cmp(&my)
  });

  let product = if factors.len() == 1 {
    factors.remove(0)
  } else {
    build_product(factors)
  };
  Some(if negated { neg1(product) } else { product })
}

/// Minimum integer coefficient across all additive terms of `expr`.
/// Used by the homogeneous-binomial fast path to order Phi_3 / Phi_6
/// style factors (which tie on degree and term count but differ in
/// sign pattern of the middle term).
fn min_term_coefficient(expr: &Expr) -> i128 {
  collect_additive_terms(expr)
    .iter()
    .map(term_integer_coeff)
    .min()
    .unwrap_or(0)
}

/// Factor a multivariate polynomial expression (see `mfactor`).
fn factor_multivariate(expanded: &Expr) -> Expr {
  // Fast path: a^n ± b^n decomposes directly via cyclotomic polynomials,
  // already in wolframscript's factor order.
  if let Some(result) = try_factor_homogeneous_binomial(expanded) {
    return result;
  }

  if let Some((unit, factors)) =
    super::mfactor::factor_multivariate_poly(expanded)
  {
    // Irreducible with unit content: Factor returns the input unchanged.
    if matches!(unit, Expr::Integer(1))
      && factors.len() == 1
      && factors[0].1 == 1
    {
      return expanded.clone();
    }
    return match unit {
      Expr::Integer(n) => build_multivariate_result(n, &factors),
      other => {
        let rest = build_multivariate_result(1, &factors);
        times_ast(&[other.clone(), rest.clone()])
          .unwrap_or_else(|_| times2(other, rest))
      }
    };
  }

  // Not a polynomial the engine handles: leave it expanded.
  expanded.clone()
}

/// Extract the integer coefficient from a multivariate term.
fn term_integer_coeff(term: &Expr) -> i128 {
  match term {
    Expr::Integer(n) => *n,
    Expr::UnaryOp {
      op: UnaryOperator::Minus,
      operand,
    } => -term_integer_coeff(operand),
    Expr::BinaryOp {
      op: BinaryOperator::Times,
      ..
    } => {
      let factors = collect_multiplicative_factors(term);
      let mut coeff = 1i128;
      for f in &factors {
        match f {
          Expr::Integer(n) => coeff *= n,
          Expr::UnaryOp {
            op: UnaryOperator::Minus,
            operand,
          } => {
            coeff = -coeff;
            if let Expr::Integer(n) = operand.as_ref() {
              coeff *= n;
            }
          }
          _ => {}
        }
      }
      coeff
    }
    _ => 1, // variable or power term has implicit coefficient 1
  }
}

/// Build the final factored result from overall coefficient and factor list.
fn build_multivariate_result(overall: i128, factors: &[(Expr, usize)]) -> Expr {
  // First, group identical factors by string representation
  let mut grouped: Vec<(Expr, usize)> = Vec::new();
  for (factor, mult) in factors {
    let f = combine_and_build(&collect_additive_terms(factor));
    let key = expr_to_string(&f);
    if let Some(entry) =
      grouped.iter_mut().find(|(e, _)| expr_to_string(e) == key)
    {
      entry.1 += mult;
    } else {
      grouped.push((f, *mult));
    }
  }

  let mut result_factors: Vec<Expr> = Vec::new();

  // A negative overall sign stays OUTSIDE the product: wolframscript
  // writes Factor[5*y - 3*x*y] as -((-5 + 3*x)*y), never un-normalizing a
  // canonically-signed sum factor back to (5 - 3*x). The -1 pushed here is
  // pulled into a UnaryOp Minus by the Times canonicalization downstream.
  // For |overall| > 1 the negative integer content stays a standalone
  // factor (Factor[-4*y^2 + 4*x*y - 4*x^2] → -4*(x^2 - x*y + y^2)).
  if overall != 1 {
    result_factors.push(Expr::Integer(overall));
  }

  for (factor, mult) in &grouped {
    if *mult == 1 {
      result_factors.push(factor.clone());
    } else {
      result_factors.push(pow2(factor.clone(), Expr::Integer(*mult as i128)));
    }
  }

  // Sort factors in canonical order:
  // 1. Pure numeric factors come first
  // 2. Then by constant term, degree, term count, coefficients
  result_factors.sort_by(|a, b| {
    let a_is_num = matches!(a, Expr::Integer(_));
    let b_is_num = matches!(b, Expr::Integer(_));
    match (a_is_num, b_is_num) {
      (true, false) => return std::cmp::Ordering::Less,
      (false, true) => return std::cmp::Ordering::Greater,
      _ => {}
    }
    let ca = factor_constant_term(a);
    let cb = factor_constant_term(b);
    ca.cmp(&cb)
      .then_with(|| factor_degree(a).cmp(&factor_degree(b)))
      .then_with(|| factor_term_count(a).cmp(&factor_term_count(b)))
      .then_with(|| {
        factor_first_nonconst_coeff(a).cmp(&factor_first_nonconst_coeff(b))
      })
      .then_with(|| {
        // For multivariate: sort by minimum term coefficient
        // so factors with negative terms sort before positive ones
        let min_a = collect_additive_terms(a)
          .iter()
          .map(term_integer_coeff)
          .min()
          .unwrap_or(0);
        let min_b = collect_additive_terms(b)
          .iter()
          .map(term_integer_coeff)
          .min()
          .unwrap_or(0);
        min_a.cmp(&min_b)
      })
      .then_with(|| expr_to_string(a).cmp(&expr_to_string(b)))
  });

  if result_factors.is_empty() {
    Expr::Integer(1)
  } else if result_factors.len() == 1 {
    result_factors.remove(0)
  } else {
    // Canonicalize the Times ordering so e.g. `Factor[x a == x b + x c]`
    // produces `(b + c)*x` rather than `x*(b + c)`. The factor-specific
    // sort above (by constant term/degree/term-count) is right for
    // grouping and sign placement but doesn't match Wolfram's display
    // order; running through `times_ast` applies the canonical Times
    // sort that Times itself uses.
    times_ast(&result_factors).unwrap_or_else(|_| build_product(result_factors))
  }
}

// ─── Rational operations over a quadratic field (Extension) ─────────

/// The quadratic field Q(Sqrt[d]) (d = -1 for Q(I)) that an `Extension`
/// option selects for `expr`: `Extension -> Automatic` takes the single
/// square root of an integer (or I) occurring in expr. `Some(None)` means
/// no extension is involved (Automatic on an expression without algebraic
/// numbers, or `Extension -> None`); `None` means the request is outside
/// what is supported (several generators, other algebraic numbers).
fn extension_field(expr: &Expr, opt: &Expr) -> Option<Option<i128>> {
  let Expr::Rule {
    pattern,
    replacement,
  } = opt
  else {
    return None;
  };
  if !matches!(pattern.as_ref(), Expr::Identifier(n) if n == "Extension") {
    return None;
  }
  let mut found = std::collections::BTreeSet::new();
  if !collect_square_roots(expr, &mut found) || found.len() > 1 {
    return None;
  }
  let in_expr = found.into_iter().next();
  match replacement.as_ref() {
    Expr::Identifier(v) if v == "Automatic" => Some(in_expr),
    Expr::Identifier(v) if v == "None" => Some(None),
    _ => {
      let d = quadratic_extension_option(opt)?;
      match in_expr {
        Some(e) if e != d => None,
        _ => Some(Some(d)),
      }
    }
  }
}

/// Whether `e` has an irrational number that is not in `Q(Sqrt[d])`, for
/// `None` one that is in no quadratic field.
fn has_foreign_number(e: &Expr, d: Option<i128>) -> bool {
  let irrational = |e: &Expr| {
    crate::functions::predicate_ast::is_numeric_q(e)
      && !crate::syntax::contains_inexact(e)
  };
  match e {
    Expr::Constant(_) => true,
    _ if let Some((base, exponent)) =
      crate::functions::symbolic_sums::as_power(e)
      && irrational(&base)
      && !matches!(exponent, Expr::Integer(_)) =>
    {
      let mut found = std::collections::BTreeSet::new();
      irrational(&exponent)
        && (!matches!(&exponent, Expr::FunctionCall { name, .. }
          if name == "Rational")
          || !collect_square_roots(e, &mut found)
          || d.is_some_and(|d| found.iter().any(|other| *other != d)))
    }
    _ => crate::syntax::expr_children(e)
      .into_iter()
      .any(|child| has_foreign_number(child, d)),
  }
}

/// Collect the radicands d of the square roots Sqrt[d] (d an integer, -1
/// for I) occurring in e. Returns false for other algebraic numbers.
fn collect_square_roots(
  e: &Expr,
  out: &mut std::collections::BTreeSet<i128>,
) -> bool {
  match e {
    Expr::Identifier(s) if s == "I" => {
      out.insert(-1);
      true
    }
    Expr::FunctionCall { name, args } if name == "Complex" => {
      out.insert(-1);
      args.iter().all(|a| collect_square_roots(a, out))
    }
    Expr::FunctionCall { name, args } if name == "Power" && args.len() == 2 => {
      collect_power_root(&args[0], &args[1], out)
    }
    Expr::BinaryOp {
      op: crate::syntax::BinaryOperator::Power,
      left,
      right,
    } => collect_power_root(left, right, out),
    Expr::FunctionCall { name, args } if name == "Sqrt" && args.len() == 1 => {
      match &args[0] {
        Expr::Integer(n) if *n >= 2 => {
          out.insert(*n);
          true
        }
        a => collect_square_roots(a, out),
      }
    }
    Expr::FunctionCall { args, .. } => {
      args.iter().all(|a| collect_square_roots(a, out))
    }
    Expr::List(items) => items.iter().all(|a| collect_square_roots(a, out)),
    Expr::BinaryOp { left, right, .. } => {
      collect_square_roots(left, out) && collect_square_roots(right, out)
    }
    Expr::UnaryOp { operand, .. } => collect_square_roots(operand, out),
    _ => true,
  }
}

/// `collect_square_roots` for base^exp: an integer to a half-integer power
/// is a square root; an integer to another rational power is a different
/// algebraic number.
fn collect_power_root(
  base: &Expr,
  exp: &Expr,
  out: &mut std::collections::BTreeSet<i128>,
) -> bool {
  match (base, exp) {
    (Expr::Integer(n), Expr::FunctionCall { name, args })
      if name == "Rational" && args.len() == 2 =>
    {
      if matches!(args[1], Expr::Integer(2)) && *n >= 2 {
        out.insert(*n);
        true
      } else {
        false
      }
    }
    _ => collect_square_roots(base, out) && collect_square_roots(exp, out),
  }
}

/// A univariate polynomial with coefficients in Q(Sqrt[d]) and its
/// conversion to and from expressions.
struct ExtensionRing {
  d: i128,
  var: Expr,
}

impl ExtensionRing {
  fn ev(name: &str, args: Vec<Expr>) -> Result<Expr, InterpreterError> {
    crate::evaluator::evaluate_expr_to_expr(&call(name, args))
  }

  fn generator(&self) -> Expr {
    if self.d == -1 {
      Expr::Identifier("I".to_string())
    } else {
      call1("Sqrt", Expr::Integer(self.d))
    }
  }

  /// The element a + b Sqrt[d] an exact number c is, if it lies in the
  /// field.
  fn element(
    &self,
    c: &Expr,
  ) -> Result<Option<quadratic_field::Elt>, InterpreterError> {
    use crate::functions::math_ast::expr_to_big_rational;
    let (a, b) = if self.d == -1 {
      (
        Self::ev("Re", vec![c.clone()])?,
        Self::ev("Im", vec![c.clone()])?,
      )
    } else {
      let t = Expr::Identifier("Woxi`ext$t".to_string());
      let root = crate::evaluator::evaluate_expr_to_expr(&self.generator())?;
      let inv_root = crate::evaluator::evaluate_expr_to_expr(&pow2(
        Expr::Integer(self.d),
        call("Rational", vec![Expr::Integer(-1), Expr::Integer(2)]),
      ))?;
      let replaced = Self::ev(
        "ReplaceAll",
        vec![
          c.clone(),
          Expr::List(
            vec![
              Expr::Rule {
                pattern: Box::new(root),
                replacement: Box::new(t.clone()),
              },
              Expr::Rule {
                pattern: Box::new(inv_root),
                replacement: Box::new(div2(t.clone(), Expr::Integer(self.d))),
              },
            ]
            .into(),
          ),
        ],
      )?;
      let reduced = Self::ev(
        "PolynomialRemainder",
        vec![
          Self::ev("Expand", vec![replaced])?,
          plus2(pow2(t.clone(), Expr::Integer(2)), Expr::Integer(-self.d)),
          t.clone(),
        ],
      )?;
      let Expr::List(ref cs) = Self::ev("CoefficientList", vec![reduced, t])?
      else {
        return Ok(None);
      };
      match cs.as_slice() {
        [] => (Expr::Integer(0), Expr::Integer(0)),
        [a] => (a.clone(), Expr::Integer(0)),
        [a, b] => (a.clone(), b.clone()),
        _ => return Ok(None),
      }
    };
    let (Some((an, ad)), Some((bn, bd))) =
      (expr_to_big_rational(&a), expr_to_big_rational(&b))
    else {
      return Ok(None);
    };
    Ok(Some((
      quadratic_field::rat(an, ad),
      quadratic_field::rat(bn, bd),
    )))
  }

  /// The coefficients of a polynomial expression in var, lowest degree
  /// first.
  fn poly(
    &self,
    e: &Expr,
  ) -> Result<Option<quadratic_field::Poly>, InterpreterError> {
    if !matches!(
      Self::ev("PolynomialQ", vec![e.clone(), self.var.clone()])?,
      Expr::Identifier(ref t) if t == "True"
    ) {
      return Ok(None);
    }
    let Expr::List(ref cs) = Self::ev(
      "CoefficientList",
      vec![Self::ev("Expand", vec![e.clone()])?, self.var.clone()],
    )?
    else {
      return Ok(None);
    };
    let mut out = Vec::with_capacity(cs.len());
    for c in cs {
      match self.element(c)? {
        Some(elt) => out.push(elt),
        None => return Ok(None),
      }
    }
    while out.last().is_some_and(quadratic_field::is_zero) {
      out.pop();
    }
    Ok(Some(out))
  }

  fn elt_expr(&self, (a, b): &quadratic_field::Elt) -> Expr {
    use num_traits::One;
    let rat = |r: &quadratic_field::Rat| {
      if r.1.is_one() {
        bigint_to_expr(r.0.clone())
      } else {
        call(
          "Rational",
          vec![bigint_to_expr(r.0.clone()), bigint_to_expr(r.1.clone())],
        )
      }
    };
    plus2(rat(a), times2(rat(b), self.generator()))
  }

  fn expr(&self, p: &quadratic_field::Poly) -> Result<Expr, InterpreterError> {
    let terms: Vec<Expr> = p
      .iter()
      .enumerate()
      .filter(|(_, c)| !quadratic_field::is_zero(c))
      .map(|(k, c)| {
        times2(
          self.elt_expr(c),
          pow2(self.var.clone(), Expr::Integer(k as i128)),
        )
      })
      .collect();
    Self::ev("Expand", vec![plus(terms)])
  }

  /// p divided by its leading coefficient, and that coefficient.
  fn monic(
    &self,
    p: &quadratic_field::Poly,
  ) -> (quadratic_field::Elt, quadratic_field::Poly) {
    let lead = p.last().cloned().expect("nonzero polynomial");
    let li = quadratic_field::inv(self.d, &lead);
    (
      lead,
      p.iter()
        .map(|c| quadratic_field::mul(self.d, c, &li))
        .collect(),
    )
  }
}

/// The single variable of the polynomials in `exprs`, if there is one.
fn single_variable(exprs: &[&Expr]) -> Result<Option<Expr>, InterpreterError> {
  let vars = ExtensionRing::ev(
    "Variables",
    vec![Expr::List(exprs.iter().map(|e| (*e).clone()).collect())],
  )?;
  Ok(match &vars {
    Expr::List(v) if v.len() == 1 && matches!(&v[0], Expr::Identifier(_)) => {
      Some(v[0].clone())
    }
    _ => None,
  })
}

/// Yun's square-free decomposition of a monic polynomial over Q(Sqrt[d]):
/// the monic square-free a_i (with f = Π a_i^i), as (a_i, i) pairs of
/// positive degree.
pub(super) fn square_free_parts(
  d: i128,
  f: &quadratic_field::Poly,
) -> Vec<(quadratic_field::Poly, usize)> {
  use quadratic_field as qf;
  let sub = |a: &qf::Poly, b: &qf::Poly| -> qf::Poly {
    let n = a.len().max(b.len());
    let mut out: qf::Poly = (0..n)
      .map(|i| {
        let x = a.get(i).cloned().unwrap_or_else(qf::zero);
        let y = b.get(i).cloned().unwrap_or_else(qf::zero);
        qf::add(&x, &qf::neg(&y))
      })
      .collect();
    while out.last().is_some_and(qf::is_zero) {
      out.pop();
    }
    out
  };
  let df = qf::derivative(d, f);
  let a0 = qf::gcd(d, f, &df);
  let mut b = qf::divrem(d, f, &a0).0;
  let mut c = qf::divrem(d, &df, &a0).0;
  let mut dd = sub(&c, &qf::derivative(d, &b));
  let mut parts = Vec::new();
  let mut i = 1;
  while b.len() > 1 {
    let a = qf::gcd(d, &b, &dd);
    b = qf::divrem(d, &b, &a).0;
    c = qf::divrem(d, &dd, &a).0;
    dd = sub(&c, &qf::derivative(d, &b));
    if a.len() > 1 {
      parts.push((a, i));
    }
    i += 1;
  }
  parts
}

/// Together / Cancel / Factor / FactorSquareFree / FactorSquareFreeList
/// [expr, Extension -> Automatic | Sqrt[d] | I] for univariate rational
/// functions whose coefficients lie in a quadratic field. `None` leaves the
/// call to the ordinary implementation (no algebraic coefficients, or a
/// form this does not cover).
pub fn extension_rational_operation(
  name: &str,
  args: &[Expr],
) -> Result<Option<Expr>, InterpreterError> {
  use quadratic_field as qf;
  let ev = |e: Expr| crate::evaluator::evaluate_expr_to_expr(&e);
  // A square-free factorization is a gcd computation, and gcds do not
  // depend on the field the coefficients are taken in: any extension gives
  // the factorization over the coefficients' own field
  // (`FactorSquareFree[x^2 + 2 Sqrt[2] x + 2, Extension -> Sqrt[3]]` is
  // `(Sqrt[2] + x)^2`).
  let automatic = Expr::Rule {
    pattern: Box::new(Expr::Identifier("Extension".to_string())),
    replacement: Box::new(Expr::Identifier("Automatic".to_string())),
  };
  let option = if matches!(name, "FactorSquareFree" | "FactorSquareFreeList") {
    &automatic
  } else {
    &args[1]
  };
  if name == "FactorSquareFree" && has_foreign_number(&args[0], None) {
    return factor_ast(&args[..1]).map(Some);
  }
  let Some(field) = extension_field(&args[0], option) else {
    return Ok(None);
  };
  let mut found = std::collections::BTreeSet::new();
  collect_square_roots(&args[0], &mut found);
  let d = match field {
    // Rational coefficients: gcds and square-free parts do not change in
    // an extension field, so only Factor (over an explicit field) differs
    // from the ordinary operation.
    Some(_) if found.is_empty() && name == "Factor" => return Ok(None),
    Some(d) if !found.is_empty() => d,
    _ => return ev(call1(name, args[0].clone())).map(Some),
  };
  match name {
    "Together" | "Cancel" => {
      let combined = ev(call1("Together", args[0].clone()))?;
      let (num, den) = super::together::extract_num_den(&combined);
      let Some(var) = single_variable(&[&num, &den])? else {
        return Ok(None);
      };
      let ring = ExtensionRing { d, var };
      let (Some(n), Some(m)) = (ring.poly(&num)?, ring.poly(&den)?) else {
        return Ok(None);
      };
      if n.is_empty() || m.is_empty() {
        return Ok(Some(combined));
      }
      let g = qf::gcd(d, &n, &m);
      if g.len() <= 1 {
        return Ok(Some(combined));
      }
      let n2 = ring.expr(&qf::divrem(d, &n, &g).0)?;
      let m2_poly = qf::divrem(d, &m, &g).0;
      let m2 = ring.expr(&m2_poly)?;
      if name == "Cancel" || m2_poly.len() <= 1 {
        return ev(div2(n2, m2)).map(Some);
      }
      // Together leaves the denominator factored over the field, its
      // numeric content moved into the expanded numerator:
      // (-1 + Sqrt[2] - x)/((Sqrt[2] - x)*(Sqrt[2] + x)).
      let option = Expr::Rule {
        pattern: Box::new(Expr::Identifier("Extension".to_string())),
        replacement: Box::new(ring.generator()),
      };
      let factored = factor_ast(&[m2.clone(), option])?;
      if matches!(&factored, Expr::FunctionCall { name, .. } if name == "Factor")
      {
        return ev(div2(n2, m2)).map(Some);
      }
      let parts: Vec<Expr> = match &factored {
        Expr::FunctionCall { name, args } if name == "Times" => args.to_vec(),
        other => vec![other.clone()],
      };
      let (numbers, factors): (Vec<Expr>, Vec<Expr>) = parts
        .into_iter()
        .partition(crate::functions::predicate_ast::is_numeric_q);
      let content = ev(times(numbers))?;
      let numerator = ExtensionRing::ev("Expand", vec![div2(n2, content)])?;
      ev(div2(numerator, times(factors))).map(Some)
    }
    "Factor" | "FactorSquareFree" | "FactorSquareFreeList" => {
      let Some(var) = single_variable(&[&args[0]])? else {
        return Ok(None);
      };
      let ring = ExtensionRing { d, var };
      let Some(f) = ring.poly(&args[0])? else {
        return Ok(None);
      };
      if f.len() <= 1 {
        return Ok(None);
      }
      let (lead, monic) = ring.monic(&f);
      let mut parts: Vec<(Expr, Expr)> = Vec::new();
      let mut content = lead.clone();
      if name == "Factor" {
        // The irreducible factors of f divide its norm f * conj(f), which
        // has rational coefficients and is split by the Trager routine.
        let norm = ring.expr(&qf::pmul(d, &f, &qf::conjugate(&f)))?;
        let Some((_, norm_factors)) =
          quadratic_extension_factor_list(&norm, d)?
        else {
          return Ok(None);
        };
        let mut rest = f.clone();
        content = qf::zero();
        for (h_expr, _) in norm_factors {
          let Some(h) = ring.poly(&h_expr)? else {
            return Ok(None);
          };
          let mut mult = 0i128;
          loop {
            let (q, r) = qf::divrem(d, &rest, &h);
            if !r.is_empty() {
              break;
            }
            rest = q;
            mult += 1;
          }
          if mult > 0
            && !parts
              .iter()
              .any(|(e, _)| expr_to_string(e) == expr_to_string(&h_expr))
          {
            parts.push((h_expr, Expr::Integer(mult)));
          }
        }
        if rest.len() != 1 {
          return Ok(None);
        }
        content = qf::add(&content, &rest[0]);
      } else {
        for (a, i) in square_free_parts(d, &monic) {
          let a = if name == "FactorSquareFree" {
            let (whole, scale) = qf::cleared(&a);
            let inverse = qf::rat(1.into(), scale.pow(i as u32));
            content = qf::mul(d, &content, &(inverse, qf::zero().1));
            whole
          } else {
            a
          };
          parts.push((ring.expr(&a)?, Expr::Integer(i as i128)));
        }
      }
      let content = ev(ring.elt_expr(&content))?;
      if name == "FactorSquareFreeList" {
        let mut out = vec![Expr::List(vec![content, Expr::Integer(1)].into())];
        out.extend(
          parts
            .into_iter()
            .map(|(h, e)| Expr::List(vec![h, e].into())),
        );
        return Ok(Some(Expr::List(out.into())));
      }
      let mut product = vec![content];
      product.extend(parts.into_iter().map(|(h, e)| pow2(h, e)));
      ev(times(product)).map(|e| Some(reorder_factored_product(e)))
    }
    _ => Ok(None),
  }
}

/// Whether `e` holds a machine-precision real anywhere.
fn contains_machine_real(e: &Expr) -> bool {
  match e {
    Expr::Real(_) => true,
    Expr::FunctionCall { args, .. } => args.iter().any(contains_machine_real),
    Expr::BinaryOp { left, right, .. } => {
      contains_machine_real(left) || contains_machine_real(right)
    }
    Expr::UnaryOp { operand, .. } => contains_machine_real(operand),
    Expr::List(items) => items.iter().any(contains_machine_real),
    _ => false,
  }
}

/// `Times[args…]` as a call, left unevaluated.
fn held_times(args: Vec<Expr>) -> Expr {
  Expr::FunctionCall {
    name: "Times".to_string(),
    args: args.into(),
  }
}

/// A term of a numerically factored sum with its machine-number
/// coefficient written out, the way Wolfram's inexact `Factor` leaves it:
/// `x` → `1.*x`, `-x` → `-1.*x`, `2*x` → `2.*x`. Numbers stay as they are.
fn explicit_machine_coefficient(term: &Expr) -> Expr {
  match term {
    Expr::Real(_) | Expr::Integer(_) => term.clone(),
    Expr::UnaryOp {
      op: crate::syntax::UnaryOperator::Minus,
      operand,
    } => match &explicit_machine_coefficient(operand) {
      Expr::FunctionCall { name, args } if name == "Times" => {
        let mut args = args.to_vec();
        if let Expr::Real(c) = args[0] {
          args[0] = Expr::Real(-c);
        }
        held_times(args)
      }
      other => held_times(vec![Expr::Real(-1.0), other.clone()]),
    },
    Expr::FunctionCall { name, args }
      if name == "Times" && !args.is_empty() =>
    {
      let mut args = args.to_vec();
      match &args[0] {
        Expr::Real(_) => {}
        Expr::Integer(n) => args[0] = Expr::Real(*n as f64),
        _ => args.insert(0, Expr::Real(1.0)),
      }
      held_times(args)
    }
    other => held_times(vec![Expr::Real(1.0), other.clone()]),
  }
}

/// `Plus[terms…]` in canonical order, each term with its machine-number
/// coefficient written out (see `explicit_machine_coefficient`). The terms
/// must have distinct monomials, so evaluating only sorts them.
fn held_machine_sum(terms: Vec<Expr>) -> Result<Expr, InterpreterError> {
  let sum = crate::evaluator::evaluate_expr_to_expr(&Expr::FunctionCall {
    name: "Plus".to_string(),
    args: terms.into(),
  })?;
  let terms = match &sum {
    Expr::FunctionCall { name, args } if name == "Plus" => args.to_vec(),
    other => vec![other.clone()],
  };
  Ok(Expr::FunctionCall {
    name: "Plus".to_string(),
    args: terms
      .iter()
      .map(explicit_machine_coefficient)
      .collect::<Vec<_>>()
      .into(),
  })
}

/// Factor a polynomial sum with inexact (machine-number) coefficients the
/// way Wolfram does. Returns `None` for anything else (exact or
/// non-polynomial input, or a multivariate form not handled here), leaving
/// it to the exact factoring paths.
fn factor_inexact(
  expr: &Expr,
  multivariate: bool,
) -> Result<Option<Expr>, InterpreterError> {
  let is_sum = matches!(expr, Expr::FunctionCall { name, .. } if name == "Plus")
    || matches!(
      expr,
      Expr::BinaryOp {
        op: BinaryOperator::Plus | BinaryOperator::Minus,
        ..
      }
    );
  if !is_sum || !contains_machine_real(expr) {
    return Ok(None);
  }
  // Calls are unknowns like the symbols, after them in order.
  fn calls(e: &Expr, found: &mut Vec<Expr>) {
    match e {
      Expr::FunctionCall { name, .. }
        if !matches!(
          name.as_str(),
          "Plus" | "Times" | "Power" | "Rational" | "Complex"
        ) =>
      {
        if !crate::functions::predicate_ast::is_numeric_q(e)
          && !found.iter().any(|f| crate::evaluator::expr_equal(f, e))
        {
          found.push(e.clone());
        }
      }
      Expr::CurriedCall { .. } => {}
      _ => crate::syntax::expr_children(e)
        .into_iter()
        .for_each(|child| calls(child, found)),
    }
  }
  let mut unknowns = Vec::new();
  calls(expr, &mut unknowns);
  if !unknowns.is_empty() {
    unknowns.sort_by(crate::functions::list_helpers_ast::canonical_cmp);
    let replace = crate::functions::calculus_ast::replace_subexpr_simple;
    let stand_in = |i: usize| Expr::Identifier(format!("zzzz$Call{i:04}"));
    let plain = unknowns
      .iter()
      .enumerate()
      .fold(expr.clone(), |e, (i, u)| replace(&e, u, &stand_in(i)));
    return Ok(factor_inexact(&plain, multivariate)?.map(|factored| {
      unknowns
        .iter()
        .enumerate()
        .fold(factored, |e, (i, u)| replace(&e, &stand_in(i), u))
    }));
  }
  let mut vars = std::collections::HashSet::new();
  super::simplify::collect_variables(expr, &mut vars);
  let mut vars: Vec<String> = vars.into_iter().collect();
  crate::functions::list_helpers_ast::sort_by_tolerant(&mut vars, |a, b| {
    let ord = crate::functions::list_helpers_ast::compare_exprs(
      &Expr::Identifier(a.clone()),
      &Expr::Identifier(b.clone()),
    );
    0.cmp(&ord)
  });
  let expanded = super::expand_and_combine(expr);
  match vars.len() {
    0 => Ok(None),
    1 => factor_inexact_univariate(&expanded, &vars[0]),
    _ if multivariate => factor_inexact_multivariate(&expanded, &vars),
    _ => Ok(None),
  }
}

/// The machine-number coefficient and the exponent of each of `vars` in a
/// monomial term of an expanded polynomial.
fn machine_monomial(term: &Expr, vars: &[String]) -> Option<(f64, Vec<i64>)> {
  fn power_exp(
    base: &Expr,
    exp: &Expr,
    vars: &[String],
    exps: &mut [i64],
  ) -> Option<()> {
    let (Expr::Identifier(v), Expr::Integer(n)) = (base, exp) else {
      return None;
    };
    if *n < 1 {
      return None;
    }
    exps[vars.iter().position(|w| w == v)?] += *n as i64;
    Some(())
  }
  fn walk(
    e: &Expr,
    vars: &[String],
    coeff: &mut f64,
    exps: &mut [i64],
  ) -> Option<()> {
    match e {
      Expr::Identifier(name) => {
        exps[vars.iter().position(|v| v == name)?] += 1;
      }
      Expr::FunctionCall { name, args }
        if name == "Power" && args.len() == 2 =>
      {
        power_exp(&args[0], &args[1], vars, exps)?;
      }
      Expr::BinaryOp {
        op: BinaryOperator::Power,
        left,
        right,
      } => {
        power_exp(left, right, vars, exps)?;
      }
      Expr::FunctionCall { name, args } if name == "Times" => {
        for a in args {
          walk(a, vars, coeff, exps)?;
        }
      }
      Expr::BinaryOp {
        op: BinaryOperator::Times,
        left,
        right,
      } => {
        walk(left, vars, coeff, exps)?;
        walk(right, vars, coeff, exps)?;
      }
      Expr::UnaryOp {
        op: crate::syntax::UnaryOperator::Minus,
        operand,
      } => {
        *coeff = -*coeff;
        walk(operand, vars, coeff, exps)?;
      }
      _ => {
        *coeff *= crate::functions::math_ast::try_eval_to_f64(e)?;
      }
    }
    Some(())
  }
  let mut coeff = 1.0;
  let mut exps = vec![0i64; vars.len()];
  walk(term, vars, &mut coeff, &mut exps)?;
  Some((coeff, exps))
}

/// A multivariate polynomial with machine-number coefficients is not split
/// any further: Wolfram pulls out the coefficient of its lexicographically
/// leading monomial (variables in canonical order) and divides it into the
/// others, writing every coefficient out: `Factor[x y + 2.]` →
/// `1.*(2. + 1.*x*y)`, `Factor[3. x + 2. y^2]` →
/// `3.*(1.*x + 0.6666666666666666*y^2)`.
///
/// A polynomial with a monomial content (`x y + 2. y`) is left to the exact
/// paths: Wolfram pulls only some of that content out, by a rule not yet
/// decoded (see conformance_gaps.md).
fn factor_inexact_multivariate(
  expanded: &Expr,
  vars: &[String],
) -> Result<Option<Expr>, InterpreterError> {
  let terms = super::coefficient::collect_additive_terms(expanded);
  let Some(monomials) = terms
    .iter()
    .map(|t| machine_monomial(t, vars))
    .collect::<Option<Vec<_>>>()
  else {
    return Ok(None);
  };
  if monomials.len() < 2
    || monomials.iter().any(|(c, _)| *c == 0.0 || !c.is_finite())
    || (0..vars.len()).any(|i| monomials.iter().all(|(_, e)| e[i] > 0))
  {
    return Ok(None);
  }
  let lc = monomials
    .iter()
    .max_by(|a, b| a.1.cmp(&b.1))
    .map(|(c, _)| *c)
    .unwrap();
  let normalized = monomials
    .iter()
    .map(|(c, exps)| {
      let mut factors = vec![Expr::Real(c / lc)];
      for (v, &e) in vars.iter().zip(exps) {
        match e {
          0 => {}
          1 => factors.push(Expr::Identifier(v.clone())),
          _ => factors
            .push(pow2(Expr::Identifier(v.clone()), Expr::Integer(e as i128))),
        }
      }
      times(factors)
    })
    .collect();
  Ok(Some(held_times(vec![
    Expr::Real(lc),
    held_machine_sum(normalized)?,
  ])))
}

/// Refine a root of the polynomial `coeffs` (index = degree) by Newton's
/// method, evaluating with compensated Horner so the result is (nearly)
/// the correctly rounded root. Real roots only.
fn polish_real_root(coeffs: &[f64], mut x: f64) -> f64 {
  // Compensated Horner: p(x) and p'(x) with error-free transformations.
  let eval = |x: f64| -> (f64, f64) {
    let n = coeffs.len() - 1;
    let (mut s, mut c) = (coeffs[n], 0.0f64);
    let mut d = 0.0f64;
    for k in (0..n).rev() {
      d = d.mul_add(x, s + c);
      let p = s * x;
      let pe = s.mul_add(x, -p);
      let t = p + coeffs[k];
      let z = t - p;
      let te = (p - (t - z)) + (coeffs[k] - z);
      c = c.mul_add(x, pe + te);
      s = t;
    }
    (s + c, d)
  };
  for _ in 0..8 {
    let (p, dp) = eval(x);
    if dp == 0.0 || !p.is_finite() {
      break;
    }
    let next = x - p / dp;
    if next == x || !next.is_finite() {
      break;
    }
    x = next;
  }
  x
}

/// Refine a complex root `re + im i` of the polynomial `coeffs` (index =
/// degree) by Newton's method in complex doubles.
fn polish_complex_root(coeffs: &[f64], re: f64, im: f64) -> (f64, f64) {
  let n = coeffs.len() - 1;
  let eval = |zr: f64, zi: f64| -> ((f64, f64), (f64, f64)) {
    let (mut pr, mut pi) = (coeffs[n], 0.0f64);
    let (mut dr, mut di) = (0.0f64, 0.0f64);
    for k in (0..n).rev() {
      // d = d*z + p; p = p*z + c_k
      let ndr = dr.mul_add(zr, (-di).mul_add(zi, pr));
      let ndi = dr.mul_add(zi, di.mul_add(zr, pi));
      dr = ndr;
      di = ndi;
      let npr = pr.mul_add(zr, (-pi).mul_add(zi, coeffs[k]));
      let npi = pr.mul_add(zi, pi * zr);
      pr = npr;
      pi = npi;
    }
    ((pr, pi), (dr, di))
  };
  let (mut zr, mut zi) = (re, im);
  for _ in 0..8 {
    let ((pr, pi), (dr, di)) = eval(zr, zi);
    let den = dr * dr + di * di;
    if den == 0.0 {
      break;
    }
    let (qr, qi) = ((pr * dr + pi * di) / den, (pi * dr - pr * di) / den);
    let (nr, ni) = (zr - qr, zi - qi);
    if !nr.is_finite() || !ni.is_finite() || (nr == zr && ni == zi) {
      break;
    }
    zr = nr;
    zi = ni;
  }
  (zr, zi)
}

/// The coefficients (index = degree) of the `m`-th derivative of `coeffs`.
fn machine_poly_derivative(coeffs: &[f64], m: usize) -> Vec<f64> {
  let mut c = coeffs.to_vec();
  for _ in 0..m {
    c = c
      .iter()
      .enumerate()
      .skip(1)
      .map(|(k, a)| a * k as f64)
      .collect();
  }
  c
}

/// Factor a univariate polynomial with inexact (machine-number)
/// coefficients the way Wolfram does: numerically, into the leading
/// coefficient (always a machine number), monic linear factors
/// `r + 1.*x` for the real roots and monic quadratics `c + b*x + 1.*x^2`
/// for each pair of complex-conjugate roots, with repeated roots collected
/// into powers and the coefficients written out:
/// `Factor[2. x^2 + 3. x + 1.]` →
/// `2.0000000000000004*(0.5 + 1.*x)*(1. + 1.*x)`.
///
/// Wolfram scales each root's factor by `c = |lc|^(1/n)` and multiplies
/// the factors back up in the order of their roots' real parts, a factor
/// of degree k (a complex pair, a repeated root, the power of the
/// variable) contributing `c^k`; that is where the last-place noise of the
/// leading coefficient comes from. The roots themselves can still differ
/// from Wolfram's in the last place. The one exception is a lone
/// irreducible quadratic, which keeps its coefficient and coefficient
/// ratios exactly.
fn factor_inexact_univariate(
  expanded: &Expr,
  var: &str,
) -> Result<Option<Expr>, InterpreterError> {
  let Some(coeffs) = super::solve::inexact_poly_coeffs(expanded, var) else {
    return Ok(None);
  };
  let degree = coeffs.len() - 1;
  let lc = coeffs[degree];
  // Roots at zero contribute plain powers of the variable.
  let zero_mult = coeffs.iter().take_while(|c| **c == 0.0).count();
  let reduced = &coeffs[zero_mult..];
  let roots = if reduced.len() > 1 {
    super::solve::durand_kerner_roots(reduced)
  } else {
    vec![]
  };
  if roots.len() != reduced.len() - 1
    || roots
      .iter()
      .any(|(re, im)| !re.is_finite() || !im.is_finite())
  {
    return Ok(None);
  }

  // Cluster numerically coincident roots into one root of higher
  // multiplicity (a double root comes back as two nearby values).
  let scale = roots
    .iter()
    .map(|(re, im)| re.hypot(*im))
    .fold(1.0f64, f64::max);
  let tol = 1e-6 * scale;
  let mut clusters: Vec<((f64, f64), usize)> = Vec::new();
  for &(re, im) in &roots {
    if let Some(((cr, ci), n)) = clusters
      .iter_mut()
      .find(|((cr, ci), _)| (cr - re).hypot(ci - im) < tol)
    {
      *cr = (*cr * *n as f64 + re) / (*n as f64 + 1.0);
      *ci = (*ci * *n as f64 + im) / (*n as f64 + 1.0);
      *n += 1;
    } else {
      clusters.push(((re, im), 1));
    }
  }

  let x = Expr::Identifier(var.to_string());
  let power = |base: Expr, n: usize| {
    if n == 1 {
      base
    } else {
      Expr::FunctionCall {
        name: "Power".to_string(),
        args: vec![base, Expr::Integer(n as i128)].into(),
      }
    }
  };
  let chop = |v: f64| if v.abs() < 1e-12 * scale { 0.0 } else { v };
  let imag_tol = 1e-9 * scale;
  // (real part of the root, size of the root group, factor)
  let mut groups: Vec<(f64, usize, Expr)> = Vec::new();
  if zero_mult > 0 {
    groups.push((0.0, zero_mult, power(x.clone(), zero_mult)));
  }
  // A lone irreducible quadratic keeps its coefficient ratios exactly.
  let lone_quadratic = degree == 2 && zero_mult == 0;
  let mut has_complex = false;
  let mut used = vec![false; clusters.len()];
  for i in 0..clusters.len() {
    if used[i] {
      continue;
    }
    used[i] = true;
    let ((re, im), n) = clusters[i];
    // A root of multiplicity n is a simple root of the (n-1)-th derivative.
    let simple = machine_poly_derivative(reduced, n - 1);
    if im.abs() <= imag_tol {
      let re = polish_real_root(&simple, re);
      let sum = held_machine_sum(vec![
        Expr::Real(chop(-re)),
        times(vec![Expr::Real(1.0), x.clone()]),
      ])?;
      groups.push((re, n, power(sum, n)));
      continue;
    }
    // Pair with the conjugate root (skipping it later).
    if let Some(j) = (i + 1..clusters.len()).find(|&j| {
      !used[j] && {
        let ((r2, i2), _) = clusters[j];
        (r2 - re).hypot(i2 + im) < tol.max(imag_tol)
      }
    }) {
      used[j] = true;
    }
    let (re, im) = polish_complex_root(&simple, re, im.abs());
    has_complex = true;
    let (b, c) = if lone_quadratic {
      (chop(reduced[1] / reduced[2]), reduced[0] / reduced[2])
    } else {
      (chop(-2.0 * re), re * re + im * im)
    };
    let mut terms = vec![Expr::Real(c)];
    if b != 0.0 {
      terms.push(times(vec![Expr::Real(b), x.clone()]));
    }
    terms.push(times(vec![
      Expr::Real(1.0),
      pow2(x.clone(), Expr::Integer(2)),
    ]));
    groups.push((re, 2 * n, power(held_machine_sum(terms)?, n)));
  }

  let lead = if lone_quadratic && has_complex {
    // … and its coefficient.
    lc
  } else {
    groups.sort_by(|a, b| a.0.total_cmp(&b.0));
    let c = lc.abs().powf(1.0 / degree as f64);
    // A group of k roots contributes c^k, raised by repeated squaring.
    let power_by_squaring = |mut base: f64, mut k: usize| {
      let mut out = 1.0f64;
      while k > 0 {
        if k & 1 == 1 {
          out *= base;
        }
        k >>= 1;
        if k > 0 {
          base *= base;
        }
      }
      out
    };
    let magnitude = groups.iter().fold(1.0f64, |acc, (_, size, _)| {
      acc * power_by_squaring(c, *size)
    });
    lc.signum() * magnitude
  };
  let mut factors: Vec<Expr> = groups.into_iter().map(|(_, _, f)| f).collect();
  crate::functions::math_ast::sort_symbolic_factors(&mut factors);
  factors.insert(0, Expr::Real(lead));
  Ok(Some(held_times(factors)))
}

#[cfg(test)]
mod tests {
  use super::{integer_divisors, integer_divisors_uncached};

  /// Every positive divisor of `n`, found the obvious way.
  fn divisors_by_brute_force(n: i128) -> Vec<i128> {
    (1..=n.abs()).filter(|d| n.abs() % d == 0).collect()
  }

  #[test]
  fn the_divisors_of_a_small_number_are_all_of_them() {
    for n in [1, 2, 12, -12, 97, 360, 1024, 5040, 999_983] {
      assert_eq!(
        integer_divisors(n),
        divisors_by_brute_force(n),
        "divisors of {n}"
      );
    }
    // Zero has no divisor list to speak of; the caller only needs one entry.
    assert_eq!(integer_divisors(0), vec![1]);
  }

  #[test]
  fn memoizing_the_divisors_does_not_change_them() {
    // Including the numbers a `Limit` toward a pole asks about again and
    // again — the exact rationals of its probe points, up to 35 digits.
    for n in [
      0,
      1,
      -12,
      360,
      68_717_248_529,
      150_094_628_194_290_239,
      4_722_366_480_653_442_089_219,
      22_528_399_544_939_150_079_832_048_061_255_039,
    ] {
      let expected = integer_divisors_uncached(n);
      // The first call computes, the second answers from the cache, and
      // both must agree with the uncached result.
      assert_eq!(integer_divisors(n), expected, "first call for {n}");
      assert_eq!(integer_divisors(n), expected, "second call for {n}");
    }
  }
}

#[cfg(test)]
mod term_content_tests {
  use super::*;

  fn content_and_rest(term: &Expr) -> ((i128, i128), String) {
    (
      extract_rational_coeff(term).unwrap(),
      expr_to_string(&build_product(extract_non_numeric_factors(term))),
    )
  }

  // The coefficient read off a term and the factors kept beside it multiply
  // back to the term, in whatever shape it is written.
  #[test]
  fn coefficient_and_remaining_factors_split_a_term_exactly() {
    let (x, y) = (id_expr("x"), id_expr("y"));
    let int = Expr::Integer;
    let split = |c: (i128, i128), rest: &str| (c, rest.to_string());
    // (-x*y)/(10*z): the content -1/10 is gone from the rest.
    let quotient = div2(
      times2(neg1(x.clone()), y.clone()),
      times2(int(10), id_expr("z")),
    );
    assert_eq!(content_and_rest(&quotient), split((-1, 10), "(x*y)/z"));
    // A numeric denominator is content as a whole.
    let numeric = div2(times2(int(6), x.clone()), int(5));
    assert_eq!(content_and_rest(&numeric), split((6, 5), "x"));
    // The sign of a negated factor in a product is counted once.
    let negated = times(vec![int(3), neg1(x), y]);
    assert_eq!(content_and_rest(&negated), split((-3, 1), "x*y"));
  }
}
