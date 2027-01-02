#[allow(unused_imports)]
use super::*;
use crate::evaluator::evaluate_expr_to_expr;

/// PolynomialMod[poly, m] — reduce poly modulo m.
///
/// A numeric modulus reduces the integer coefficients; a polynomial modulus
/// divides poly and keeps the remainder. A list of moduli reduces modulo all
/// of them at once, i.e. modulo the ideal they generate — so
/// `PolynomialMod[7 x^2 + 3, {x^2 - 1, 5}]` is 0 (the polynomial reduces to
/// 10, which vanishes mod 5) and `PolynomialMod[7, {5, 3}]` is 0 (the
/// integers generate everything).
pub fn polynomial_mod_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  // PolynomialMod[poly, m, Modulus -> p] reduces modulo p as well, like
  // PolynomialMod[poly, {m, p}].
  if args.len() == 3
    && let Some((Expr::Identifier(o), value, false)) =
      crate::functions::expr_form::rule_parts(&args[2])
    && o == "Modulus"
    && matches!(value, Expr::Integer(p) if *p >= 0)
  {
    let mut moduli = match &args[1] {
      Expr::List(items) => items.to_vec(),
      other => vec![other.clone()],
    };
    moduli.push(value.clone());
    return polynomial_mod_ast(&[args[0].clone(), Expr::List(moduli.into())]);
  }
  if args.len() != 2 {
    return Ok(unevaluated("PolynomialMod", args));
  }

  // PolynomialMod is Listable in its first argument.
  if let Expr::List(items) = &args[0] {
    let mapped: Result<Vec<Expr>, InterpreterError> = items
      .iter()
      .map(|item| polynomial_mod_ast(&[item.clone(), args[1].clone()]))
      .collect();
    return Ok(Expr::List(mapped?.into()));
  }

  // Powers without an integer exponent are variables of their own.
  let mut powers: Vec<Expr> = Vec::new();
  let named = name_odd_powers(&args[0], &mut powers);
  if !powers.is_empty() {
    let reduced = polynomial_mod_ast(&[named, args[1].clone()])?;
    if matches!(&reduced, Expr::FunctionCall { name, .. }
      if name == "PolynomialMod")
    {
      return Ok(unevaluated("PolynomialMod", args));
    }
    let back = powers.iter().enumerate().fold(reduced, |e, (i, power)| {
      crate::syntax::substitute_variable(&e, &odd_power_name(i), power)
    });
    return evaluate_expr_to_expr(&back);
  }

  // A quotient is reduced above and below.
  {
    use crate::evaluator::evaluate_function_call_ast as evaluated;
    let (_, below) = super::together::extract_num_den(&args[0]);
    let mut names = std::collections::HashSet::new();
    super::collect_variables(&below, &mut names);
    let has_reciprocal = |e: &Expr| {
      super::coefficient::collect_additive_terms(e)
        .iter()
        .any(|t| {
          let (_, below) = super::together::extract_num_den(t);
          let mut names = std::collections::HashSet::new();
          super::collect_variables(&below, &mut names);
          !names.is_empty()
        })
    };
    if !names.is_empty() || has_reciprocal(&args[0]) {
      let together = evaluated("Together", &args[..1])?;
      let above = polynomial_mod_ast(&[
        evaluated("Numerator", std::slice::from_ref(&together))?,
        args[1].clone(),
      ])?;
      let below = polynomial_mod_ast(&[
        evaluated("Denominator", &[together])?,
        args[1].clone(),
      ])?;
      if [&above, &below].iter().any(|e| {
        matches!(e, Expr::FunctionCall { name, .. } if name == "PolynomialMod")
      }) {
        return Ok(unevaluated("PolynomialMod", args));
      }
      if matches!(below, Expr::Integer(0)) {
        let shown = unevaluated("PolynomialMod", args);
        crate::emit_message(&crate::syntax::format_message_slots(
          "PolynomialMod::polyi: {} is not valid input for PolynomialMod.",
          &[&shown],
        ));
        return Ok(shown);
      }
      return evaluate_expr_to_expr(&evaluated(
        "Cancel",
        &[div2(above, below)],
      )?);
    }
  }
  polynomial_mod_by_terms(args)
}

/// `PolynomialMod[expr, m]` with each term reduced on its own, those with
/// parameters in a denominator as well.
pub(super) fn polynomial_mod_by_terms(
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  let moduli: Vec<Expr> = match &args[1] {
    Expr::List(items) => items.to_vec(),
    other => vec![other.clone()],
  };

  let mut numeric_gcd: i128 = 0;
  let mut polynomial_moduli: Vec<Expr> = Vec::new();
  for modulus in &moduli {
    let modulus = evaluate_expr_to_expr(modulus)?;
    match &modulus {
      // A zero modulus reduces nothing.
      Expr::Integer(0) => {}
      Expr::Integer(n) => numeric_gcd = gcd_i128(numeric_gcd, *n),
      _ => {
        if crate::functions::math_ast::expr_to_f64(&modulus).is_some() {
          // A numeric modulus has to be an integer.
          let shown = match &modulus {
            Expr::Real(_) => crate::evaluator::evaluate_function_call_ast(
              "Rationalize",
              std::slice::from_ref(&modulus),
            )?,
            _ => modulus.clone(),
          };
          crate::emit_message(&crate::syntax::format_message_with_expr(
            "PolynomialMod::polym: Modulus ",
            &shown,
            " is not a positive integer.",
          ));
          return Ok(unevaluated("PolynomialMod", args));
        }
        let mut names = std::collections::HashSet::new();
        super::collect_variables(&modulus, &mut names);
        let mut is_quotient = false;
        for name in &names {
          is_quotient |=
            super::polynomial_division::has_denominator_in(&modulus, name)?;
        }
        if is_quotient {
          crate::emit_message(&crate::syntax::format_message_with_expr(
            "PolynomialMod::npoly: ",
            &modulus,
            " is not a polynomial with rational number coefficients.",
          ));
          return Ok(unevaluated("PolynomialMod", args));
        }
        polynomial_moduli.push(modulus);
      }
    }
  }

  let mut result =
    evaluate_expr_to_expr(&super::expand_ast(&[args[0].clone()])?)?;

  // Divide out each polynomial modulus, in the variable it is written in.
  for modulus in &polynomial_moduli {
    let vars =
      crate::functions::math_ast::variables_ast(std::slice::from_ref(modulus))?;
    let Expr::List(var_list) = &vars else {
      return Ok(unevaluated("PolynomialMod", args));
    };
    let Some(var) = var_list.first() else {
      return Ok(unevaluated("PolynomialMod", args));
    };
    // With an integer modulus too, divide over the integers mod it, where
    // a leading coefficient like the 2 of `2 x - 1` is invertible.
    if numeric_gcd > 1
      && !crate::functions::math_ast::is_prime_i128(numeric_gcd)
    {
      // Modulo a composite number only a leading coefficient without a
      // common factor can be divided out.
      let monic = monic_modulus(modulus, var, numeric_gcd)?;
      result = crate::evaluator::evaluate_function_call_ast(
        "PolynomialRemainder",
        &[result, monic, var.clone()],
      )?;
      continue;
    }
    if numeric_gcd > 1 {
      let modular = crate::evaluator::evaluate_function_call_ast(
        "PolynomialRemainder",
        &[
          result.clone(),
          modulus.clone(),
          var.clone(),
          Expr::Rule {
            pattern: Box::new(Expr::Identifier("Modulus".into())),
            replacement: Box::new(Expr::Integer(numeric_gcd)),
          },
        ],
      );
      if let Ok(modular) = modular
        && !matches!(&modular, Expr::FunctionCall { name, .. }
          if name == "PolynomialRemainder")
      {
        result = modular;
        continue;
      }
    }
    result = crate::evaluator::evaluate_function_call_ast(
      "PolynomialRemainder",
      &[result, modulus.clone(), var.clone()],
    )?;
  }

  if numeric_gcd == 1 {
    return Ok(Expr::Integer(0));
  }
  if numeric_gcd > 1 {
    match without_fractions(&result, numeric_gcd) {
      Ok(whole) => result = whole,
      Err(fraction) => {
        let is_number =
          crate::functions::math_ast::expr_to_rational(&result).is_some();
        if is_number || crate::functions::math_ast::is_prime_i128(numeric_gcd) {
          // (The number without an inverse is the common denominator.)
          let inverse = common_denominator(&result).map_or(fraction, |d| {
            crate::functions::math_ast::make_rational(1, d)
          });
          crate::emit_message(&crate::syntax::format_message_slots(
            "PolynomialMod::nmod: {} is not valid modulo {}.",
            &[&inverse, &Expr::Integer(numeric_gcd)],
          ));
        }
        let shown = unevaluated("PolynomialMod", args);
        if is_number {
          return Ok(shown);
        }
        crate::emit_message(&crate::syntax::format_message_slots(
          "PolynomialMod::polyi: {} is not valid input for PolynomialMod.",
          &[&shown],
        ));
        return Ok(shown);
      }
    }
    result = reduce_coefficients(&result, numeric_gcd)?;
  }
  evaluate_expr_to_expr(&result)
}

/// The name `name_odd_powers` gives to the power at `i`.
fn odd_power_name(i: usize) -> String {
  format!("woxi$power{i:04}")
}

/// `e` with names for its powers of variables that have no integer exponent,
/// which are collected in `powers`.
fn name_odd_powers(e: &Expr, powers: &mut Vec<Expr>) -> Expr {
  let map_all = |items: &[Expr], powers: &mut Vec<Expr>| -> Vec<Expr> {
    items.iter().map(|i| name_odd_powers(i, powers)).collect()
  };
  if let Some((base, exponent)) = crate::functions::symbolic_sums::as_power(e) {
    if matches!(exponent, Expr::Integer(_)) {
      return pow2(name_odd_powers(&base, powers), exponent);
    }
    let mut names = std::collections::HashSet::new();
    super::collect_variables(&base, &mut names);
    super::collect_variables(&exponent, &mut names);
    if names.is_empty() {
      return e.clone();
    }
    let i = powers
      .iter()
      .position(|p| crate::evaluator::expr_equal(p, e))
      .unwrap_or_else(|| {
        powers.push(e.clone());
        powers.len() - 1
      });
    return id_expr(&odd_power_name(i));
  }
  match e {
    Expr::FunctionCall { name, args }
      if matches!(name.as_str(), "Plus" | "Times") =>
    {
      call(name, map_all(args, powers))
    }
    Expr::BinaryOp { op, left, right } => Expr::BinaryOp {
      op: *op,
      left: Box::new(name_odd_powers(left, powers)),
      right: Box::new(name_odd_powers(right, powers)),
    },
    other => other.clone(),
  }
}

/// The least common denominator of the coefficients of a polynomial.
fn common_denominator(polynomial: &Expr) -> Option<i128> {
  let mut common: i128 = 1;
  for term in super::collect_additive_terms(polynomial) {
    for factor in super::collect_multiplicative_factors(&term) {
      if let Some((_, q)) =
        crate::functions::math_ast::expr_to_rational(&factor)
      {
        common = common.checked_mul(q / gcd_i128(common, q))?;
      }
    }
  }
  Some(common)
}

/// The equations of a system over the integers modulo `m` with their fractions
/// replaced by residues, as `polynomial == 0`. A fraction without a residue is
/// returned as the error.
fn equations_without_fractions(
  system: &Expr,
  m: i128,
  cleared: bool,
) -> Result<Option<Expr>, Expr> {
  use crate::syntax::ComparisonOp;
  match system {
    Expr::List(equations) => equations
      .iter()
      .map(|e| equations_without_fractions(e, m, cleared))
      .collect::<Result<Option<Vec<Expr>>, Expr>>()
      .map(|all| all.map(|all| Expr::List(all.into()))),
    Expr::FunctionCall { name, args } if name == "And" || name == "Or" => args
      .iter()
      .map(|e| equations_without_fractions(e, m, cleared))
      .collect::<Result<Option<Vec<Expr>>, Expr>>()
      .map(|all| all.map(|all| call(name, all))),
    Expr::Comparison {
      operands,
      operators,
    } if matches!(&operators[..], [ComparisonOp::Equal]) => {
      let Ok(difference) = super::expand_ast(&[crate::helpers::minus2(
        operands[0].clone(),
        operands[1].clone(),
      )]) else {
        return Ok(None);
      };
      if cleared {
        let whole = common_denominator(&difference).and_then(|d| {
          super::expand_ast(&[crate::helpers::times2(
            Expr::Integer(d),
            difference.clone(),
          )])
          .ok()
        });
        return Ok(whole.map(|whole| Expr::Comparison {
          operands: vec![whole, Expr::Integer(0)],
          operators: operators.clone(),
        }));
      }
      let without = without_fractions(&difference, m).map_err(|fraction| {
        // (With its sign.)
        let negative = super::collect_additive_terms(&difference)
          .iter()
          .flat_map(super::collect_multiplicative_factors)
          .filter_map(|f| crate::functions::math_ast::expr_to_rational(&f))
          .find(|(_, q)| gcd_i128(*q, m) != 1)
          .is_some_and(|(p, _)| p < 0);
        if negative {
          crate::helpers::neg1(fraction)
        } else {
          fraction
        }
      })?;
      Ok(Some(Expr::Comparison {
        operands: vec![without, Expr::Integer(0)],
        operators: operators.clone(),
      }))
    }
    _ => Ok(None),
  }
}

/// `Solve`, `Reduce` and `FindInstance` with `Modulus -> m` for equations with
/// fractions, which stand for residues. `Solve` clears the denominators; for
/// the others a fraction that has no residue is reported.
pub fn modular_system_with_fractions(
  name: &str,
  args: &[Expr],
) -> Option<Result<Expr, InterpreterError>> {
  let system = args.first()?;
  if !crate::functions::dsolve_tools::mentions_head(system, "Rational") {
    return None;
  }
  let m = args.iter().skip(1).find_map(|a| {
    match crate::functions::expr_form::rule_parts(a) {
      Some((Expr::Identifier(option), Expr::Integer(m @ 2..), false))
        if option == "Modulus" =>
      {
        Some(*m)
      }
      _ => None,
    }
  })?;
  let residues = match equations_without_fractions(system, m, name == "Solve") {
    Ok(residues) => residues?,
    Err(fraction) => {
      crate::emit_message(&crate::syntax::format_message_slots(
        &format!("{name}::nmod: {{}} is not valid modulo {{}}."),
        &[&fraction, &Expr::Integer(m)],
      ));
      return Some(Ok(unevaluated(name, args)));
    }
  };
  // (Other constants, `Sqrt[2]`, have fractions in them still.)
  if crate::functions::dsolve_tools::mentions_head(&residues, "Rational") {
    return None;
  }
  let mut whole = args.to_vec();
  whole[0] = residues;
  Some(
    crate::evaluator::evaluate_function_call_ast(name, &whole).map(|value| {
      match &value {
        Expr::FunctionCall { name: head, .. } if head == name => {
          unevaluated(name, args)
        }
        _ => value,
      }
    }),
  )
}

/// Whether a polynomial of `PolynomialGCD[…, Modulus -> m]` and the like has
/// a fraction without a residue modulo `m`, which is reported.
pub fn lacks_residues(name: &str, args: &[Expr]) -> bool {
  let Some(m) = args.iter().find_map(|a| {
    match crate::functions::expr_form::rule_parts(a) {
      Some((Expr::Identifier(option), Expr::Integer(m @ 2..), false))
        if option == "Modulus" =>
      {
        Some(*m)
      }
      _ => None,
    }
  }) else {
    return false;
  };
  for polynomial in args
    .iter()
    .filter(|a| !crate::syntax::is_rule_expr(a))
    // (Powers of whole polynomials can be long.)
    .filter(|a| crate::functions::dsolve_tools::mentions_head(a, "Rational"))
    .filter_map(|a| super::expand_ast(std::slice::from_ref(a)).ok())
  {
    let Err(fraction) = without_fractions(&polynomial, m) else {
      continue;
    };
    crate::emit_message(&crate::syntax::format_message_slots(
      "PolynomialMod::nmod: {} is not valid modulo {}.",
      &[&fraction, &Expr::Integer(m)],
    ));
    if !matches!(name, "PolynomialGCD" | "PolynomialLCM") {
      crate::emit_message(&crate::syntax::format_message_slots(
        "PolynomialMod::polyi: {} is not valid input for PolynomialMod.",
        &[&call("PolynomialMod", vec![polynomial, Expr::Integer(m)])],
      ));
    }
    return true;
  }
  false
}

/// `polynomial` with each fraction that is a coefficient replaced by its
/// residue modulo `m`; the first one that has none otherwise.
pub(super) fn without_fractions(
  polynomial: &Expr,
  m: i128,
) -> Result<Expr, Expr> {
  use crate::functions::math_ast::expr_to_rational;
  let residue = |e: &Expr| -> Option<Result<Expr, Expr>> {
    let (p, q) = expr_to_rational(e).filter(|(_, q)| *q != 1)?;
    let inverse = (gcd_i128(q, m) == 1)
      .then(|| {
        crate::evaluator::evaluate_function_call_ast(
          "PowerMod",
          &[Expr::Integer(q), Expr::Integer(-1), Expr::Integer(m)],
        )
        .ok()
      })
      .flatten();
    Some(match inverse {
      Some(Expr::Integer(i)) => {
        Ok(Expr::Integer(p.rem_euclid(m).checked_mul(i)?.rem_euclid(m)))
      }
      _ => Err(crate::functions::math_ast::make_rational(p.abs(), q)),
    })
  };
  let mut terms = Vec::new();
  let mut changed = false;
  for term in super::collect_additive_terms(polynomial) {
    let mut factors = Vec::new();
    for factor in super::collect_multiplicative_factors(&term) {
      match residue(&factor) {
        Some(value) => {
          changed = true;
          factors.push(value?);
        }
        None => factors.push(factor),
      }
    }
    terms.push(times(factors));
  }
  if !changed {
    return Ok(polynomial.clone());
  }
  evaluate_expr_to_expr(&plus(terms)).map_err(|_| polynomial.clone())
}

/// `modulus` times the inverse of its leading coefficient in `var` modulo
/// `m`, or `modulus` itself where there is none.
fn monic_modulus(
  modulus: &Expr,
  var: &Expr,
  m: i128,
) -> Result<Expr, InterpreterError> {
  let coefficients = crate::evaluator::evaluate_function_call_ast(
    "CoefficientList",
    &[modulus.clone(), var.clone()],
  )?;
  let Expr::List(coefficients) = &coefficients else {
    return Ok(modulus.clone());
  };
  let integers: Option<Vec<i128>> = coefficients
    .iter()
    .map(|c| match c {
      Expr::Integer(c) => Some(*c),
      _ => None,
    })
    .collect();
  let Some(integers) = integers else {
    return Ok(modulus.clone());
  };
  let Some(inverse) = integers.last().and_then(|lead| {
    if gcd_i128(*lead, m) != 1 {
      return None;
    }
    let inverse = crate::evaluator::evaluate_function_call_ast(
      "PowerMod",
      &[
        Expr::Integer(lead.rem_euclid(m)),
        Expr::Integer(-1),
        Expr::Integer(m),
      ],
    );
    match inverse {
      Ok(Expr::Integer(i)) => Some(i),
      _ => None,
    }
  }) else {
    // Without an inverse the higher powers are dropped.
    return crate::evaluator::evaluate_expr_to_expr(&pow(
      var.clone(),
      Expr::Integer(integers.len() as i128 - 1),
    ));
  };
  let terms = integers
    .iter()
    .enumerate()
    .map(|(power, c)| {
      let coefficient = c
        .rem_euclid(m)
        .checked_mul(inverse)
        .map_or(Expr::Integer(*c), |c| Expr::Integer(c.rem_euclid(m)));
      times2(
        coefficient,
        crate::helpers::pow(var.clone(), Expr::Integer(power as i128)),
      )
    })
    .collect();
  evaluate_expr_to_expr(&plus(terms))
}

/// Reduce every integer coefficient of an expanded polynomial modulo `m`,
/// taking the non-negative representative.
fn reduce_coefficients(expr: &Expr, m: i128) -> Result<Expr, InterpreterError> {
  let terms = collect_sum_terms(expr);
  let mut new_terms = Vec::new();
  for term in &terms {
    let (coeff, monomial) = extract_coefficient(term);
    let new_coeff = coeff.rem_euclid(m);
    if new_coeff != 0 {
      match monomial {
        Some(mon) => {
          if new_coeff == 1 {
            new_terms.push(mon);
          } else {
            new_terms.push(times2(Expr::Integer(new_coeff), mon));
          }
        }
        None => new_terms.push(Expr::Integer(new_coeff)),
      }
    }
  }

  if new_terms.is_empty() {
    return Ok(Expr::Integer(0));
  }
  let result = if new_terms.len() == 1 {
    new_terms.pop().unwrap()
  } else {
    plus(new_terms)
  };
  evaluate_expr_to_expr(&result)
}

/// Flatten a sum expression into individual terms.
fn collect_sum_terms(expr: &Expr) -> Vec<Expr> {
  match expr {
    Expr::BinaryOp {
      op: BinaryOperator::Plus,
      left,
      right,
    } => {
      let mut terms = collect_sum_terms(left);
      terms.extend(collect_sum_terms(right));
      terms
    }
    Expr::BinaryOp {
      op: BinaryOperator::Minus,
      left,
      right,
    } => {
      let mut terms = collect_sum_terms(left);
      // Negate the right side terms
      for t in collect_sum_terms(right) {
        let (coeff, mon) = extract_coefficient(&t);
        match mon {
          Some(m) => terms.push(times2(Expr::Integer(-coeff), m)),
          None => terms.push(Expr::Integer(-coeff)),
        }
      }
      terms
    }
    Expr::FunctionCall { name, args } if name == "Plus" => {
      args.iter().flat_map(collect_sum_terms).collect()
    }
    _ => vec![expr.clone()],
  }
}

/// Extract the integer coefficient and the monomial part from a term.
/// Returns (coefficient, Some(monomial)) or (coefficient, None) for pure numbers.
fn extract_coefficient(expr: &Expr) -> (i128, Option<Expr>) {
  match expr {
    Expr::Integer(n) => (*n, None),
    Expr::BinaryOp {
      op: BinaryOperator::Times,
      left,
      right,
    } => {
      if let Expr::Integer(n) = left.as_ref() {
        (*n, Some(*right.clone()))
      } else if let Expr::Integer(n) = right.as_ref() {
        (*n, Some(*left.clone()))
      } else {
        // No integer coefficient, implicit 1
        (1, Some(expr.clone()))
      }
    }
    Expr::FunctionCall { name, args } if name == "Times" => {
      // Look for an integer in the args
      for (i, arg) in args.iter().enumerate() {
        if let Expr::Integer(n) = arg {
          let remaining: Vec<Expr> = args
            .iter()
            .enumerate()
            .filter(|(j, _)| *j != i)
            .map(|(_, a)| a.clone())
            .collect();
          let monomial = if remaining.len() == 1 {
            remaining.into_iter().next().unwrap()
          } else {
            times(remaining)
          };
          return (*n, Some(monomial));
        }
      }
      // No integer factor, implicit coefficient 1
      (1, Some(expr.clone()))
    }
    // For identifiers, powers, etc. — implicit coefficient is 1
    _ => (1, Some(expr.clone())),
  }
}
