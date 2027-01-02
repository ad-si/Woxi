use super::*;

/// PolynomialGCD[p1, p2, ...] - greatest common divisor of polynomials
pub fn polynomial_gcd_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() < 2 {
    return Err(InterpreterError::EvaluationError(
      "PolynomialGCD expects at least 2 arguments".into(),
    ));
  }

  // Separate an optional `Modulus -> p` option from the polynomial arguments
  // (otherwise it is mistaken for a polynomial/variable, e.g. `Modulus` sorts
  // before `x` and the GCD is computed in the wrong variable).
  let mut polys: Vec<Expr> = Vec::new();
  let mut modulus: Option<i128> = None;
  for arg in args {
    if let Some(m) = extract_modulus_option(arg) {
      modulus = Some(m);
    } else {
      polys.push(arg.clone());
    }
  }
  if polys.len() < 2 {
    return Err(InterpreterError::EvaluationError(
      "PolynomialGCD expects at least 2 polynomial arguments".into(),
    ));
  }

  // Rational functions: the gcd of the numerators over the lcm of the
  // denominators, as for rational numbers (`PolynomialGCD[x/2, x/3]` is
  // `x/6`): `PolynomialGCD[x^2/(x + 1), x/(x - 1)]` is `x/((-1 + x) (1 + x))`.
  if modulus.is_none()
    && let Some(result) = gcd_of_rational_functions(&polys)?
  {
    return Ok(result);
  }

  if modulus.is_none()
    && let Some(result) = super::gaussian_factor::gaussian_gcd(&polys)
  {
    return Ok(result);
  }

  // A radical coefficient (`Sqrt[5]`) is a generator of its own, as in
  // Wolfram without `Extension`: the gcd is taken with it as a variable,
  // which also keeps the Euclidean steps from swelling with nested
  // radical arithmetic.
  if modulus.is_none()
    && let Some(result) = gcd_with_radicals_as_variables(&polys)
  {
    return result;
  }
  // So is any other kernel that is no symbol (`f[x]`, `Sin[x]`).
  if let Some(result) = gcd_with_kernels_as_variables(&polys, args) {
    return result;
  }

  // Detect variables from the polynomial expressions only
  let mut all_vars = std::collections::HashSet::new();
  for arg in &polys {
    collect_variables(arg, &mut all_vars);
  }

  // Remove known constants
  all_vars.remove("Pi");
  all_vars.remove("E");
  all_vars.remove("I");

  // Inexact coefficients: the gcd of the rationalized polynomials, monic
  // and numericized.
  if polys
    .iter()
    .any(crate::functions::math_ast::contains_inexact_real)
  {
    let exact: Vec<Expr> = polys
      .iter()
      .map(|p| {
        crate::evaluator::evaluate_function_call_ast(
          "Rationalize",
          &[p.clone(), Expr::Integer(0)],
        )
        .map(|e| expand_and_combine(&e))
      })
      .collect::<Result<_, _>>()?;
    if let Some(g) = super::mfactor::monic_machine_gcd(&exact) {
      return crate::evaluator::evaluate_expr_to_expr(&g);
    }
  }

  if all_vars.is_empty() {
    // All arguments are numeric - compute integer GCD
    return integer_gcd_multi(&polys);
  }

  // Sort variables alphabetically for deterministic behavior
  let mut var_list: Vec<_> = all_vars.into_iter().collect();
  var_list.sort();

  // For multivariate polynomials, use the first variable and recurse
  let var = &var_list[0];

  // With a modulus, compute the GCD over the field GF(p).
  if let Some(p) = modulus {
    // Complex coefficients need a field of Gaussian integers mod p.
    if polys.iter().any(has_imaginary_unit) {
      if p % 4 != 3 || !crate::functions::math_ast::is_prime_i128(p) {
        crate::emit_message(&format!(
          "PolynomialGCD::modgp: The value of the option Modulus -> {p} \
           should be a Gaussian prime number."
        ));
        return Ok(unevaluated("PolynomialGCD", args));
      }
      let gcd = (var_list.len() == 1)
        .then(|| gaussian_gcd_mod(&polys, var, p))
        .flatten();
      return match gcd {
        Some(g) => crate::evaluator::evaluate_expr_to_expr(&g),
        None => Ok(unevaluated("PolynomialGCD", args)),
      };
    }
    if var_list.len() > 1 {
      return Ok(
        multivariate_gcd_mod(&polys, &var_list, p)
          .unwrap_or_else(|| unevaluated("PolynomialGCD", args)),
      );
    }
    return polynomial_gcd_mod(&polys, var, p);
  }

  // Several variables: the gcd over all of them at once.
  if var_list.len() > 1 {
    let expanded: Vec<Expr> = polys
      .iter()
      .map(|p| {
        crate::evaluator::evaluate_expr_to_expr(p)
          .map(|e| expand_and_combine(&e))
      })
      .collect::<Result<_, _>>()?;
    if let Some(g) = super::mfactor::gcd_multivariate_polys(&expanded) {
      return crate::evaluator::evaluate_expr_to_expr(&g);
    }
  }

  // Fold pairwise GCD
  let mut result = crate::evaluator::evaluate_expr_to_expr(&polys[0])?;
  for arg in &polys[1..] {
    let arg_eval = crate::evaluator::evaluate_expr_to_expr(arg)?;
    result = poly_gcd_pair(&result, &arg_eval, var)?;
  }

  crate::evaluator::evaluate_expr_to_expr(&result)
}

/// `PolynomialGCD` of arguments of which at least one has a denominator
/// with a variable in it; `None` when every argument is a polynomial.
fn gcd_of_rational_functions(
  polys: &[Expr],
) -> Result<Option<Expr>, InterpreterError> {
  if polys.iter().all(|poly| {
    let (_, den) = super::together::extract_num_den(poly);
    crate::functions::predicate_ast::is_numeric_q(&den)
  }) {
    return Ok(None);
  }
  // Each argument over a single denominator, so the numerators and
  // denominators are polynomials.
  let mut nums = Vec::with_capacity(polys.len());
  let mut dens = Vec::with_capacity(polys.len());
  for poly in polys {
    let combined = super::together::together_expr(poly);
    crate::evaluator::check_limits()?;
    let (num, den) = super::together::extract_num_den(&combined);
    nums.push(num);
    dens.push(den);
  }
  let gcd = polynomial_gcd_ast(&nums)?;
  let lcm = if dens.len() == 1 {
    dens.pop().expect("one denominator")
  } else {
    super::gf_factor::polynomial_lcm_ast(&dens)?
  };
  crate::evaluator::evaluate_expr_to_expr(&Expr::FunctionCall {
    name: "Times".to_string(),
    args: vec![
      gcd,
      Expr::FunctionCall {
        name: "Power".to_string(),
        args: vec![lcm, Expr::Integer(-1)].into(),
      },
    ]
    .into(),
  })
  .map(Some)
}

/// Extract `Modulus -> n` (n > 1) from an option argument, in either the
/// `Expr::Rule` or `Rule[...]` form.
/// The arguments without a `Modulus -> 0`, which asks for no modulus.
pub(super) fn without_zero_modulus(args: &[Expr]) -> Vec<Expr> {
  args
    .iter()
    .filter(|a| {
      !matches!(crate::functions::expr_form::rule_parts(a),
        Some((Expr::Identifier(o), Expr::Integer(0), _)) if o == "Modulus")
    })
    .cloned()
    .collect()
}

pub(super) fn extract_modulus_option(opt: &Expr) -> Option<i128> {
  if let Expr::Rule {
    pattern,
    replacement,
  } = opt
    && let Expr::Identifier(s) = pattern.as_ref()
    && s == "Modulus"
  {
    // (The sign of a modulus does not matter.)
    return crate::functions::math_ast::expr_to_i128(replacement)
      .map(i128::abs)
      .filter(|&m| m > 1);
  }
  if let Expr::FunctionCall { name, args } = opt
    && (name == "Rule" || name == "RuleDelayed")
    && args.len() == 2
    && let Expr::Identifier(s) = &args[0]
    && s == "Modulus"
  {
    return crate::functions::math_ast::expr_to_i128(&args[1])
      .map(i128::abs)
      .filter(|&m| m > 1);
  }
  None
}

/// A polynomial in several variables over GF(p): the nonzero coefficients by
/// exponent vector.
type ModPoly = std::collections::BTreeMap<Vec<u32>, i128>;

fn mod_poly_mul(a: &ModPoly, b: &ModPoly, p: i128) -> ModPoly {
  let mut out = ModPoly::new();
  for (ea, ca) in a {
    for (eb, cb) in b {
      let e: Vec<u32> = ea.iter().zip(eb).map(|(x, y)| x + y).collect();
      let c = out.entry(e).or_insert(0);
      *c = (*c + ca * cb) % p;
    }
  }
  out.retain(|_, c| *c != 0);
  out
}

/// `a + factor * b`.
fn mod_poly_add(a: &ModPoly, factor: i128, b: &ModPoly, p: i128) -> ModPoly {
  let mut out = a.clone();
  for (e, cb) in b {
    let c = out.entry(e.clone()).or_insert(0);
    *c = mod_norm(*c + mod_norm(factor, p) * cb, p);
  }
  out.retain(|_, c| *c != 0);
  out
}

/// `poly` as a [`ModPoly`] in `vars`; `None` for anything but sums, products
/// and non-negative integer powers of them and rationals invertible mod `p`.
fn expr_to_mod_poly(poly: &Expr, vars: &[String], p: i128) -> Option<ModPoly> {
  if let Some(c) = coeffs_mod_direct(poly, "", p)
    && c.len() == 1
  {
    let mut out = ModPoly::new();
    if c[0] != 0 {
      out.insert(vec![0; vars.len()], c[0]);
    }
    return Some(out);
  }
  let sum = |a: &Expr, sign: i128, b: &Expr| {
    let (a, b) = (expr_to_mod_poly(a, vars, p)?, expr_to_mod_poly(b, vars, p)?);
    Some(mod_poly_add(&a, sign, &b, p))
  };
  let power = |base: &Expr, exponent: &Expr| {
    let Expr::Integer(k @ 0..=1000) = exponent else {
      return None;
    };
    let base = expr_to_mod_poly(base, vars, p)?;
    let mut out = ModPoly::from([(vec![0; vars.len()], 1)]);
    for _ in 0..*k {
      out = mod_poly_mul(&out, &base, p);
    }
    Some(out)
  };
  match poly {
    Expr::Identifier(name) => {
      let i = vars.iter().position(|v| v == name)?;
      let mut e = vec![0; vars.len()];
      e[i] = 1;
      Some(ModPoly::from([(e, 1)]))
    }
    Expr::UnaryOp {
      op: UnaryOperator::Minus,
      operand,
    } => Some(mod_poly_add(
      &ModPoly::new(),
      -1,
      &expr_to_mod_poly(operand, vars, p)?,
      p,
    )),
    Expr::FunctionCall { name, args } => match name.as_str() {
      "Plus" => args.iter().try_fold(ModPoly::new(), |acc, a| {
        Some(mod_poly_add(&acc, 1, &expr_to_mod_poly(a, vars, p)?, p))
      }),
      "Times" => args
        .iter()
        .try_fold(ModPoly::from([(vec![0; vars.len()], 1)]), |acc, a| {
          Some(mod_poly_mul(&acc, &expr_to_mod_poly(a, vars, p)?, p))
        }),
      "Power" if args.len() == 2 => power(&args[0], &args[1]),
      _ => None,
    },
    Expr::BinaryOp { op, left, right } => match op {
      BinaryOperator::Plus => sum(left, 1, right),
      BinaryOperator::Minus => sum(left, -1, right),
      BinaryOperator::Times => Some(mod_poly_mul(
        &expr_to_mod_poly(left, vars, p)?,
        &expr_to_mod_poly(right, vars, p)?,
        p,
      )),
      BinaryOperator::Divide => {
        let inverse = coeffs_mod_direct(right, "", p)?;
        let [c] = inverse.as_slice() else {
          return None;
        };
        if *c == 0 {
          return None;
        }
        let numerator = expr_to_mod_poly(left, vars, p)?;
        Some(mod_poly_add(&ModPoly::new(), mod_inv(*c, p), &numerator, p))
      }
      BinaryOperator::Power => power(left, right),
      _ => None,
    },
    _ => None,
  }
}

/// `a / b` where `b` divides `a`.
fn mod_poly_div_exact(a: &ModPoly, b: &ModPoly, p: i128) -> Option<ModPoly> {
  let (lead, lead_coeff) = b.last_key_value()?;
  let inverse = mod_inv(*lead_coeff, p);
  let (mut rest, mut quotient) = (a.clone(), ModPoly::new());
  while let Some((e, c)) = rest.last_key_value() {
    let shift: Option<Vec<u32>> =
      e.iter().zip(lead).map(|(x, y)| x.checked_sub(*y)).collect();
    let term = ModPoly::from([(shift?, c * inverse % p)]);
    rest = mod_poly_add(&rest, -1, &mod_poly_mul(&term, b, p), p);
    quotient.extend(term);
  }
  Some(quotient)
}

/// The coefficients of `a` by its power of variable `v`, highest first.
fn mod_poly_coefficients(a: &ModPoly, v: usize) -> Vec<(u32, ModPoly)> {
  let mut by_power: std::collections::BTreeMap<u32, ModPoly> =
    std::collections::BTreeMap::new();
  for (e, c) in a {
    let mut rest = e.clone();
    let k = std::mem::take(&mut rest[v]);
    by_power.entry(k).or_default().insert(rest, *c);
  }
  by_power.into_iter().rev().collect()
}

/// The gcd of two polynomials in the variables from `v` on, by primitive
/// remainder sequences: contents by recursion on the later variables.
fn mod_poly_gcd(
  a: &ModPoly,
  b: &ModPoly,
  v: usize,
  vars: usize,
  p: i128,
) -> Option<ModPoly> {
  if a.is_empty() || b.is_empty() {
    return Some(if a.is_empty() { b.clone() } else { a.clone() });
  }
  if v == vars {
    return Some(ModPoly::from([(vec![0; vars], 1)]));
  }
  let content = |poly: &ModPoly| {
    mod_poly_coefficients(poly, v)
      .iter()
      .try_fold(ModPoly::new(), |acc, (_, c)| {
        mod_poly_gcd(&acc, c, v + 1, vars, p)
      })
  };
  let (content_a, content_b) = (content(a)?, content(b)?);
  let shared = mod_poly_gcd(&content_a, &content_b, v + 1, vars, p)?;
  let mut a = mod_poly_div_exact(a, &content_a, p)?;
  let mut b = mod_poly_div_exact(b, &content_b, p)?;
  while !b.is_empty() {
    crate::evaluator::check_limits().ok()?;
    let (degree_b, lead_b) = mod_poly_coefficients(&b, v).swap_remove(0);
    let mut rest = a;
    while let Some((degree, lead)) =
      mod_poly_coefficients(&rest, v).into_iter().next()
    {
      if degree < degree_b {
        break;
      }
      let mut shift = vec![0; vars];
      shift[v] = degree - degree_b;
      let factor = mod_poly_mul(&lead, &ModPoly::from([(shift, 1)]), p);
      rest = mod_poly_add(
        &mod_poly_mul(&rest, &lead_b, p),
        -1,
        &mod_poly_mul(&b, &factor, p),
        p,
      );
    }
    a = b;
    b = if rest.is_empty() {
      rest
    } else {
      mod_poly_div_exact(&rest, &content(&rest)?, p)?
    };
  }
  Some(mod_poly_mul(&a, &shared, p))
}

/// PolynomialGCD over GF(p) in several variables. Factors the arguments
/// visibly share come out as written; the gcd of what is left is monic in
/// the lexicographic order of the variables.
fn multivariate_gcd_mod(
  polys: &[Expr],
  vars: &[String],
  p: i128,
) -> Option<Expr> {
  if !(2..1 << 62).contains(&p) {
    return None;
  }
  // The arguments as factors with their powers.
  let mut factored: Vec<Vec<(Expr, i128)>> = polys
    .iter()
    .map(|poly| {
      super::together::flatten_times_args(std::slice::from_ref(poly))
        .into_iter()
        .map(|factor| match extract_base_and_exp(&factor) {
          (base, Expr::Integer(k)) if k > 0 => (base, k),
          _ => (factor, 1),
        })
        .collect()
    })
    .collect();
  let mut result = Vec::new();
  for (base, power) in factored[0].clone() {
    let mut names = std::collections::HashSet::new();
    collect_variables(&base, &mut names);
    if names.is_empty() {
      continue;
    }
    let key = expr_to_string(&base);
    let find = |f: &[(Expr, i128)]| {
      f.iter()
        .position(|(b, k)| *k > 0 && expr_to_string(b) == key)
    };
    let Some(places) =
      factored.iter().map(|f| find(f)).collect::<Option<Vec<_>>>()
    else {
      continue;
    };
    let common = factored
      .iter()
      .zip(&places)
      .map(|(f, &i)| f[i].1)
      .min()?
      .min(power);
    for (f, &i) in factored.iter_mut().zip(&places) {
      f[i].1 -= common;
    }
    result.push(pow(base, Expr::Integer(common)));
  }
  let mut gcd = ModPoly::new();
  for factors in &factored {
    let product = factors.iter().map(|(base, k)| {
      expr_to_mod_poly(&pow(base.clone(), Expr::Integer(*k)), vars, p)
    });
    let mut poly = ModPoly::from([(vec![0; vars.len()], 1)]);
    for factor in product {
      poly = mod_poly_mul(&poly, &factor?, p);
    }
    gcd = mod_poly_gcd(&gcd, &poly, 0, vars.len(), p)?;
  }
  if let Some((_, lead)) = gcd.last_key_value() {
    gcd = mod_poly_add(&ModPoly::new(), mod_inv(*lead, p), &gcd, p);
  }
  let terms = gcd
    .iter()
    .map(|(e, c)| {
      let mut factors = vec![Expr::Integer(*c)];
      factors.extend(
        vars
          .iter()
          .zip(e)
          .map(|(v, k)| pow(id_expr(v), Expr::Integer(i128::from(*k)))),
      );
      call("Times", factors)
    })
    .collect();
  result.push(call("Plus", terms));
  crate::evaluator::evaluate_expr_to_expr(&call("Times", result)).ok()
}

/// PolynomialGCD over GF(p): fold the pairwise modular GCD of the coefficient
/// vectors and rebuild the resulting (monic) polynomial.
fn polynomial_gcd_mod(
  polys: &[Expr],
  var: &str,
  p: i128,
) -> Result<Expr, InterpreterError> {
  let mut acc = poly_to_coeffs_mod(&polys[0], var, p)?;
  for poly in &polys[1..] {
    let b = poly_to_coeffs_mod(poly, var, p)?;
    acc = poly_gcd_coeffs_mod(&acc, &b, p);
  }
  Ok(coeffs_to_poly(&acc, var, p))
}

fn has_imaginary_unit(e: &Expr) -> bool {
  match e {
    Expr::Identifier(s) => s == "I",
    Expr::FunctionCall { name, args } => {
      name == "Complex" || args.iter().any(has_imaginary_unit)
    }
    Expr::BinaryOp { left, right, .. } => {
      has_imaginary_unit(left) || has_imaginary_unit(right)
    }
    Expr::UnaryOp { operand, .. } => has_imaginary_unit(operand),
    _ => false,
  }
}

/// The monic gcd of univariate polynomials over the Gaussian integers
/// modulo a prime `p` that stays prime there (`p = 3 mod 4`). `None` for
/// coefficients that are no Gaussian rationals or have no inverse mod `p`.
fn gaussian_gcd_mod(polys: &[Expr], var: &str, p: i128) -> Option<Expr> {
  type G = (i128, i128);
  let inverse = |a: i128| {
    let (mut base, mut e, mut acc) = (mod_norm(a, p), p - 2, 1i128);
    while e > 0 {
      if e & 1 == 1 {
        acc = acc * base % p;
      }
      base = base * base % p;
      e >>= 1;
    }
    acc
  };
  let mul = |a: G, b: G| -> G {
    (
      mod_norm(a.0 * b.0 - a.1 * b.1, p),
      mod_norm(a.0 * b.1 + a.1 * b.0, p),
    )
  };
  let invert = |a: G| -> G {
    let n = inverse(mod_norm(a.0 * a.0 + a.1 * a.1, p));
    (mod_norm(a.0 * n, p), mod_norm(-a.1 * n, p))
  };
  let trim = |v: &mut Vec<G>| {
    while v.last() == Some(&(0, 0)) {
      v.pop();
    }
  };
  // Products of two residues have to fit.
  if p > 1 << 62 {
    return None;
  }
  let coefficients = |poly: &Expr| -> Option<Vec<G>> {
    let expanded = expand_and_combine(poly);
    let degree = max_power_int(&expanded, var)?;
    let mut out = Vec::with_capacity(degree as usize + 1);
    for i in 0..=degree {
      let c =
        coefficient_ast(&[expanded.clone(), id_expr(var), Expr::Integer(i)])
          .ok()?;
      let c = crate::evaluator::evaluate_expr_to_expr(&c).ok()?;
      let ((a, b), (c, d)) =
        crate::functions::math_ast::try_extract_complex_exact(&c)?;
      if b % p == 0 || d % p == 0 {
        return None;
      }
      out.push((
        mod_norm(mod_norm(a, p) * inverse(b), p),
        mod_norm(mod_norm(c, p) * inverse(d), p),
      ));
    }
    trim(&mut out);
    Some(out)
  };
  let mut acc: Vec<G> = Vec::new();
  for poly in polys {
    let mut a = std::mem::take(&mut acc);
    let mut b = coefficients(poly)?;
    while !b.is_empty() {
      let lead = invert(*b.last()?);
      while a.len() >= b.len() {
        let q = mul(*a.last()?, lead);
        let shift = a.len() - b.len();
        for (i, c) in b.iter().enumerate() {
          let t = mul(q, *c);
          let slot = &mut a[shift + i];
          *slot = (mod_norm(slot.0 - t.0, p), mod_norm(slot.1 - t.1, p));
        }
        trim(&mut a);
      }
      std::mem::swap(&mut a, &mut b);
    }
    acc = a;
  }
  let Some(&last) = acc.last() else {
    return Some(Expr::Integer(0));
  };
  let lead = invert(last);
  let terms = acc
    .iter()
    .enumerate()
    .map(|(i, c)| {
      let (re, im) = mul(*c, lead);
      times(vec![
        call("Complex", vec![Expr::Integer(re), Expr::Integer(im)]),
        pow(id_expr(var), Expr::Integer(i as i128)),
      ])
    })
    .collect();
  Some(plus(terms))
}

/// Coefficient vector (low-to-high, reduced mod p) of a univariate polynomial.
pub(super) fn poly_to_coeffs_mod(
  poly: &Expr,
  var: &str,
  p: i128,
) -> Result<Vec<i128>, InterpreterError> {
  // Reduced modulo p throughout: `g^2047` over Z has coefficients of
  // hundreds of digits that the mod-p arithmetic never needs.
  if let Some(mut coeffs) = coeffs_mod_direct(poly, var, p) {
    trim_high(&mut coeffs);
    return Ok(coeffs);
  }
  let expanded = expand_and_combine(poly);
  let deg = max_power_int(&expanded, var).unwrap_or(0);
  let mut coeffs = Vec::with_capacity((deg + 1) as usize);
  for i in 0..=deg {
    let c = coefficient_ast(&[poly.clone(), id_expr(var), Expr::Integer(i)])?;
    let c = crate::evaluator::evaluate_expr_to_expr(&c)?;
    let ci = crate::functions::math_ast::expr_to_i128(&c).ok_or_else(|| {
      InterpreterError::EvaluationError(
        "PolynomialGCD modulus form requires integer coefficients".into(),
      )
    })?;
    coeffs.push(mod_norm(ci, p));
  }
  Ok(coeffs)
}

/// The coefficients of `poly` in `var` modulo `p`, computed without
/// expanding over the integers; `None` for anything but sums, products,
/// non-negative integer powers, integers and rationals invertible mod `p`.
fn coeffs_mod_direct(poly: &Expr, var: &str, p: i128) -> Option<Vec<i128>> {
  // Products of coefficients below p (< 2^62) stay within i128.
  if !(2..1 << 62).contains(&p) {
    return None;
  }
  let mul = |a: &[i128], b: &[i128]| -> Vec<i128> {
    let mut out = vec![0i128; a.len() + b.len() - 1];
    for (i, &x) in a.iter().enumerate() {
      if x == 0 {
        continue;
      }
      for (j, &y) in b.iter().enumerate() {
        out[i + j] = (out[i + j] + x * y) % p;
      }
    }
    out
  };
  let add = |mut a: Vec<i128>, b: &[i128]| -> Vec<i128> {
    if a.len() < b.len() {
      a.resize(b.len(), 0);
    }
    for (i, &y) in b.iter().enumerate() {
      a[i] = (a[i] + y) % p;
    }
    a
  };
  let constant = |c: i128| vec![mod_norm(c, p)];
  match poly {
    Expr::Integer(n) => Some(constant(*n)),
    Expr::BigInteger(n) => {
      use num_traits::ToPrimitive;
      let r = n % num_bigint::BigInt::from(p);
      Some(constant(r.to_i128()?))
    }
    Expr::Identifier(name) if name == var => Some(vec![0, 1]),
    Expr::FunctionCall { name, args } => match name.as_str() {
      "Rational" if args.len() == 2 => {
        let (Expr::Integer(n), Expr::Integer(d)) = (&args[0], &args[1]) else {
          return None;
        };
        if mod_norm(*d, p) == 0 {
          return None;
        }
        Some(constant(mod_norm(*n, p) * mod_inv(*d, p) % p))
      }
      "Plus" => args.iter().try_fold(vec![0], |acc, a| {
        Some(add(acc, &coeffs_mod_direct(a, var, p)?))
      }),
      "Times" => args.iter().try_fold(vec![1], |acc, a| {
        Some(mul(&acc, &coeffs_mod_direct(a, var, p)?))
      }),
      "Power" if args.len() == 2 => {
        let Expr::Integer(k) = args[1] else {
          return None;
        };
        if k < 0 {
          return None;
        }
        let mut base = coeffs_mod_direct(&args[0], var, p)?;
        trim_high(&mut base);
        let mut result = vec![1];
        let mut k = k;
        while k > 0 {
          if k & 1 == 1 {
            result = mul(&result, &base);
            trim_high(&mut result);
          }
          k >>= 1;
          if k > 0 {
            base = mul(&base, &base);
            trim_high(&mut base);
          }
        }
        Some(result)
      }
      _ => None,
    },
    Expr::BinaryOp { op, left, right } => {
      let l = coeffs_mod_direct(left, var, p)?;
      let r = coeffs_mod_direct(right, var, p)?;
      match op {
        BinaryOperator::Plus => Some(add(l, &r)),
        BinaryOperator::Minus => Some(add(
          l,
          &r.iter().map(|c| mod_norm(-c, p)).collect::<Vec<_>>(),
        )),
        BinaryOperator::Times => Some(mul(&l, &r)),
        BinaryOperator::Power => coeffs_mod_direct(
          &Expr::FunctionCall {
            name: "Power".to_string(),
            args: vec![(**left).clone(), (**right).clone()].into(),
          },
          var,
          p,
        ),
        _ => None,
      }
    }
    Expr::UnaryOp {
      op: UnaryOperator::Minus,
      operand,
    } => Some(
      coeffs_mod_direct(operand, var, p)?
        .iter()
        .map(|c| mod_norm(-c, p))
        .collect(),
    ),
    _ => None,
  }
}

fn mod_norm(a: i128, p: i128) -> i128 {
  ((a % p) + p) % p
}

/// Modular inverse of `a` mod `p` via the extended Euclidean algorithm
/// (assumes gcd(a, p) = 1, which holds for p prime and a not a multiple of p).
fn mod_inv(a: i128, p: i128) -> i128 {
  let (mut old_r, mut r) = (mod_norm(a, p), p);
  let (mut old_s, mut s) = (1i128, 0i128);
  while r != 0 {
    let q = old_r / r;
    let tr = old_r - q * r;
    old_r = r;
    r = tr;
    let ts = old_s - q * s;
    old_s = s;
    s = ts;
  }
  mod_norm(old_s, p)
}

/// Drop high-degree zero coefficients, keeping at least `[0]`.
fn trim_high(c: &mut Vec<i128>) {
  while c.len() > 1 && *c.last().unwrap() == 0 {
    c.pop();
  }
}

fn is_zero_poly(c: &[i128]) -> bool {
  c.iter().all(|&x| x == 0)
}

/// Polynomial division `a = q*b + r` over GF(p), returning `(quotient,
/// remainder)`, coefficients low-to-high. A zero divisor yields `(0, a)`.
pub(super) fn poly_divmod_mod(
  a: &[i128],
  b: &[i128],
  p: i128,
) -> (Vec<i128>, Vec<i128>) {
  let mut r: Vec<i128> = a.iter().map(|&x| mod_norm(x, p)).collect();
  let mut b: Vec<i128> = b.iter().map(|&x| mod_norm(x, p)).collect();
  trim_high(&mut r);
  trim_high(&mut b);
  if is_zero_poly(&b) {
    return (vec![0], r);
  }
  let db = b.len();
  let inv = mod_inv(b[db - 1], p);
  let mut q = vec![0i128; if r.len() >= db { r.len() - db + 1 } else { 1 }];
  loop {
    trim_high(&mut r);
    if r.len() < db || is_zero_poly(&r) {
      break;
    }
    let dr = r.len();
    let factor = mod_norm(r[dr - 1] * inv, p);
    let shift = dr - db;
    q[shift] = mod_norm(q[shift] + factor, p);
    for i in 0..db {
      r[shift + i] = mod_norm(r[shift + i] - factor * b[i], p);
    }
  }
  trim_high(&mut q);
  trim_high(&mut r);
  (q, r)
}

/// Polynomial remainder `a mod b` over GF(p), coefficients low-to-high.
fn poly_rem_mod(a: &[i128], b: &[i128], p: i128) -> Vec<i128> {
  poly_divmod_mod(a, b, p).1
}

/// Product of two coefficient vectors over GF(p) (polynomial multiplication).
fn poly_mul_mod(a: &[i128], b: &[i128], p: i128) -> Vec<i128> {
  if is_zero_poly(a) || is_zero_poly(b) {
    return vec![0];
  }
  let mut res = vec![0i128; a.len() + b.len() - 1];
  for (i, &ai) in a.iter().enumerate() {
    for (j, &bj) in b.iter().enumerate() {
      res[i + j] = mod_norm(res[i + j] + ai * bj, p);
    }
  }
  trim_high(&mut res);
  res
}

/// Difference `a - b` of two coefficient vectors over GF(p).
fn poly_sub_mod(a: &[i128], b: &[i128], p: i128) -> Vec<i128> {
  let n = a.len().max(b.len());
  let mut res = vec![0i128; n];
  for (i, ri) in res.iter_mut().enumerate() {
    let ai = if i < a.len() { a[i] } else { 0 };
    let bi = if i < b.len() { b[i] } else { 0 };
    *ri = mod_norm(ai - bi, p);
  }
  trim_high(&mut res);
  res
}

/// Extended Euclidean algorithm over GF(p): returns `(g, s, t)` (coefficient
/// vectors) with `s*a + t*b == g` and `g` monic.
pub(super) fn poly_extended_gcd_mod(
  a: &[i128],
  b: &[i128],
  p: i128,
) -> (Vec<i128>, Vec<i128>, Vec<i128>) {
  let mut old_r: Vec<i128> = a.iter().map(|&x| mod_norm(x, p)).collect();
  let mut r: Vec<i128> = b.iter().map(|&x| mod_norm(x, p)).collect();
  trim_high(&mut old_r);
  trim_high(&mut r);
  let mut old_s = vec![1i128];
  let mut s = vec![0i128];
  let mut old_t = vec![0i128];
  let mut t = vec![1i128];
  while !is_zero_poly(&r) {
    let (quot, rem) = poly_divmod_mod(&old_r, &r, p);
    let new_s = poly_sub_mod(&old_s, &poly_mul_mod(&quot, &s, p), p);
    let new_t = poly_sub_mod(&old_t, &poly_mul_mod(&quot, &t, p), p);
    old_r = r;
    r = rem;
    old_s = s;
    s = new_s;
    old_t = t;
    t = new_t;
  }
  // Normalize so the GCD is monic, scaling s and t by the same inverse.
  trim_high(&mut old_r);
  if !is_zero_poly(&old_r) {
    let inv = mod_inv(*old_r.last().unwrap(), p);
    let scale = |v: &[i128]| -> Vec<i128> {
      v.iter().map(|&x| mod_norm(x * inv, p)).collect()
    };
    old_r = scale(&old_r);
    old_s = scale(&old_s);
    old_t = scale(&old_t);
  }
  (old_r, old_s, old_t)
}

/// GCD of two coefficient vectors over GF(p), returned monic.
pub(super) fn poly_gcd_coeffs_mod(
  a: &[i128],
  b: &[i128],
  p: i128,
) -> Vec<i128> {
  let mut a: Vec<i128> = a.iter().map(|&x| mod_norm(x, p)).collect();
  let mut b: Vec<i128> = b.iter().map(|&x| mod_norm(x, p)).collect();
  trim_high(&mut a);
  trim_high(&mut b);
  while !is_zero_poly(&b) {
    let r = poly_rem_mod(&a, &b, p);
    a = b;
    b = r;
    trim_high(&mut b);
  }
  trim_high(&mut a);
  if !is_zero_poly(&a) {
    let inv = mod_inv(*a.last().unwrap(), p);
    for x in &mut a {
      *x = mod_norm(*x * inv, p);
    }
  }
  a
}

/// Rebuild a polynomial Sum c_i var^i from a coefficient vector (mod p).
pub(super) fn coeffs_to_poly(coeffs: &[i128], var: &str, p: i128) -> Expr {
  let mut terms: Vec<Expr> = Vec::new();
  for (i, &c) in coeffs.iter().enumerate() {
    let c = mod_norm(c, p);
    if c == 0 {
      continue;
    }
    let term = if i == 0 {
      Expr::Integer(c)
    } else {
      let pow = if i == 1 {
        id_expr(var)
      } else {
        pow(id_expr(var), Expr::Integer(i as i128))
      };
      if c == 1 {
        pow
      } else {
        times(vec![Expr::Integer(c), pow])
      }
    };
    terms.push(term);
  }
  if terms.is_empty() {
    return Expr::Integer(0);
  }
  let expr = if terms.len() == 1 {
    terms.into_iter().next().unwrap()
  } else {
    plus(terms)
  };
  crate::evaluator::evaluate_expr_to_expr(&expr).unwrap_or(expr)
}

/// Compute GCD of two polynomials using the Euclidean algorithm
fn poly_gcd_pair(
  p: &Expr,
  q: &Expr,
  var: &str,
) -> Result<Expr, InterpreterError> {
  let p_str = expr_to_string(p);
  let q_str = expr_to_string(q);

  // Handle zero cases
  if p_str == "0" {
    return normalize_poly_sign(q, var);
  }
  if q_str == "0" {
    return normalize_poly_sign(p, var);
  }

  // Preserve exposed product/power boundaries. gcd(p, q*r) is
  // gcd(p,q) * gcd(p/gcd(p,q),r); consuming the quotient prevents counting
  // repeated factors more often than they occur in the other polynomial.
  let exposed_factors = |expr: &Expr| -> Option<Vec<(Expr, i128)>> {
    let factors = collect_multiplicative_factors(expr);
    if factors.len() > 1 {
      return Some(factors.into_iter().map(|factor| (factor, 1)).collect());
    }
    match expr {
      Expr::FunctionCall { name, args }
        if name == "Power" && args.len() == 2 =>
      {
        if let Expr::Integer(n) = args[1]
          && n > 1
        {
          return Some(vec![(args[0].clone(), n)]);
        }
      }
      Expr::BinaryOp {
        op: BinaryOperator::Power,
        left,
        right,
      } => {
        if let Expr::Integer(n) = right.as_ref()
          && *n > 1
        {
          return Some(vec![(*left.clone(), *n)]);
        }
      }
      _ => {}
    }
    None
  };
  let split = exposed_factors(p)
    .map(|factors| (factors, q))
    .or_else(|| exposed_factors(q).map(|factors| (factors, p)));
  if let Some((factors, other)) = split
    && super::polynomial_q::is_polynomial(p, var)
    && super::polynomial_q::is_polynomial(q, var)
  {
    let mut remaining = other.clone();
    let mut common = Vec::new();
    let mut exact = true;
    'factors: for (factor, multiplicity) in factors {
      for _ in 0..multiplicity {
        let part = poly_gcd_pair(&factor, &remaining, var)?;
        if matches!(part, Expr::Integer(1)) {
          break;
        }
        let Ok((quotient, remainder)) =
          poly_divide_symbolic(&remaining, &part, var)
        else {
          exact = false;
          break 'factors;
        };
        let remainder = crate::evaluator::evaluate_expr_to_expr(&remainder)?;
        if !matches!(remainder, Expr::Integer(0)) {
          exact = false;
          break 'factors;
        }
        remaining = crate::evaluator::evaluate_expr_to_expr(&quotient)?;
        common.push(part);
      }
    }
    if exact {
      return crate::evaluator::evaluate_expr_to_expr(&times(common));
    }
    // If symbolic division cannot certify a factor, use the ordinary
    // Euclidean path rather than returning an incomplete product.
  }

  // Check degrees in the main variable
  let p_deg = max_power_int(&expand_and_combine(p), var).unwrap_or(0);
  let q_deg = max_power_int(&expand_and_combine(q), var).unwrap_or(0);

  if p_deg == 0 && q_deg == 0 {
    // Both are constants w.r.t. this variable - compute numeric GCD
    return integer_gcd_two(p, q);
  }

  // Polynomials with rational coefficients: big-integer arithmetic
  // (heuristic gcd, then a primitive remainder sequence). The Euclidean
  // steps over Q below let the remainders' coefficients explode for higher
  // degrees.
  if let Some(g) = super::mfactor::gcd_multivariate_polys(&[
    expand_and_combine(p),
    expand_and_combine(q),
  ]) {
    return crate::evaluator::evaluate_expr_to_expr(&g);
  }

  // Extract integer content of both polynomials
  let p_content = poly_integer_content(p, var)?;
  let q_content = poly_integer_content(q, var)?;
  let content_gcd = integer_gcd_two(&p_content, &q_content)?;

  // Make both polynomials primitive (divide by content)
  let p_prim = poly_divide_by_constant(p, &p_content)?;
  let q_prim = poly_divide_by_constant(q, &q_content)?;

  // Euclidean algorithm on primitive parts
  let mut a = p_prim;
  let mut b = q_prim;

  for _ in 0..100 {
    let b_eval = crate::evaluator::evaluate_expr_to_expr(&b)?;
    let b_str = expr_to_string(&b_eval);
    if b_str == "0" {
      break;
    }

    // Try polynomial division; if it fails, the polynomials are coprime
    // (this handles multivariate cases where symbolic coefficients cause issues)
    match poly_divide_symbolic(&a, &b_eval, var) {
      Ok((_, remainder)) => {
        let remainder = crate::evaluator::evaluate_expr_to_expr(&remainder)?;
        a = b_eval;
        b = remainder;
      }
      Err(_) => {
        // Division failed - polynomials are likely coprime in this variable
        return Ok(content_gcd);
      }
    }
  }

  // Make result primitive with positive leading coefficient
  let a = crate::evaluator::evaluate_expr_to_expr(&a)?;

  // If the result has degree 0 in the main variable and is symbolic
  // (not a pure number), the polynomials are coprime in this variable
  // A remainder of degree 0 — symbolic, or a nonzero number left by the
  // Euclidean steps over Q (1/4 for x^2 and 1 - 4x^2) — means the primitive
  // parts are coprime.
  let a_deg = max_power_int(&expand_and_combine(&a), var).unwrap_or(0);
  if a_deg == 0 {
    return Ok(content_gcd);
  }

  let a_prim = make_primitive(&a, var)?;

  // Multiply by the content GCD
  let content_str = expr_to_string(&content_gcd);
  if content_str == "1" {
    return Ok(a_prim);
  }

  let result = times(vec![content_gcd, a_prim]);
  crate::evaluator::evaluate_expr_to_expr(&expand_and_combine(
    &crate::evaluator::evaluate_expr_to_expr(&result)?,
  ))
}

/// Extract the integer content (GCD of all numeric coefficients) of a polynomial.
/// For polynomials with symbolic coefficients, returns 1.
fn poly_integer_content(
  poly: &Expr,
  var: &str,
) -> Result<Expr, InterpreterError> {
  let expanded = expand_and_combine(poly);
  let deg = max_power_int(&expanded, var).unwrap_or(0);

  let mut int_coeffs = Vec::new();
  for i in 0..=deg {
    let c = coefficient_ast(&[poly.clone(), id_expr(var), Expr::Integer(i)])?;
    let c = crate::evaluator::evaluate_expr_to_expr(&c)?;
    let c_str = expr_to_string(&c);
    if c_str != "0" {
      // Only include if it's a pure integer or rational
      match &c {
        Expr::Integer(_) | Expr::BigInteger(_) => {
          let abs = call1("Abs", c);
          int_coeffs.push(crate::evaluator::evaluate_expr_to_expr(&abs)?);
        }
        Expr::BinaryOp {
          op: BinaryOperator::Divide,
          ..
        } => {
          // Rational number - include it
          let abs = call1("Abs", c);
          int_coeffs.push(crate::evaluator::evaluate_expr_to_expr(&abs)?);
        }
        // An evaluated rational coefficient (`x/2`) is a number too: the
        // content of `x/2` is 1/2, so PolynomialGCD[x/2, x/3] is x/6.
        Expr::FunctionCall { name, .. } if name == "Rational" => {
          let abs = call1("Abs", c);
          int_coeffs.push(crate::evaluator::evaluate_expr_to_expr(&abs)?);
        }
        _ => {
          // Symbolic coefficient - content is 1
          return Ok(Expr::Integer(1));
        }
      }
    }
  }

  if int_coeffs.is_empty() {
    return Ok(Expr::Integer(1));
  }
  if int_coeffs.len() == 1 {
    return Ok(int_coeffs.into_iter().next().unwrap());
  }

  let mut result = int_coeffs[0].clone();
  for c in &int_coeffs[1..] {
    result = integer_gcd_two(&result, c)?;
  }
  Ok(result)
}

/// Divide a polynomial by a constant
fn poly_divide_by_constant(
  poly: &Expr,
  constant: &Expr,
) -> Result<Expr, InterpreterError> {
  let c_str = expr_to_string(constant);
  if c_str == "1" {
    return Ok(poly.clone());
  }

  let div = times(vec![pow(constant.clone(), Expr::Integer(-1)), poly.clone()]);
  let result = crate::evaluator::evaluate_expr_to_expr(&div)?;
  crate::evaluator::evaluate_expr_to_expr(&expand_and_combine(&result))
}

/// Make a polynomial primitive (content = 1) with positive leading coefficient
fn make_primitive(poly: &Expr, var: &str) -> Result<Expr, InterpreterError> {
  let content = poly_integer_content(poly, var)?;
  let prim = poly_divide_by_constant(poly, &content)?;
  normalize_poly_sign(&prim, var)
}

/// Ensure polynomial has positive leading coefficient
fn normalize_poly_sign(
  poly: &Expr,
  var: &str,
) -> Result<Expr, InterpreterError> {
  let expanded = expand_and_combine(poly);
  let deg = max_power_int(&expanded, var).unwrap_or(0);

  let lead_coeff =
    coefficient_ast(&[poly.clone(), id_expr(var), Expr::Integer(deg)])?;
  let lead_coeff = crate::evaluator::evaluate_expr_to_expr(&lead_coeff)?;

  let is_negative = match &lead_coeff {
    Expr::Integer(n) => *n < 0,
    Expr::Real(f) => *f < 0.0,
    Expr::BinaryOp {
      op: BinaryOperator::Divide,
      left,
      ..
    } => matches!(left.as_ref(), Expr::Integer(n) if *n < 0),
    Expr::UnaryOp {
      op: UnaryOperator::Minus,
      ..
    } => true,
    _ => {
      let s = expr_to_string(&lead_coeff);
      s.starts_with('-')
    }
  };

  if is_negative {
    let neg = neg(poly.clone());
    crate::evaluator::evaluate_expr_to_expr(&neg)
  } else {
    Ok(poly.clone())
  }
}

/// Compute integer GCD of multiple values
fn integer_gcd_multi(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let mut result = args[0].clone();
  for arg in &args[1..] {
    result = integer_gcd_two(&result, arg)?;
  }
  Ok(result)
}

/// Compute GCD of two integer/rational expressions.
///
/// Constants that are not rational numbers (`24 - 8*Cos[Pi/8]`, `Sqrt[3]`)
/// have no content in common: `GCD` leaves them unevaluated, and that inert
/// `GCD[…]` taken for a coefficient nests into itself with every division
/// step that follows. Their gcd is 1.
fn integer_gcd_two(a: &Expr, b: &Expr) -> Result<Expr, InterpreterError> {
  if matches!(a, Expr::Integer(0)) {
    return Ok(b.clone());
  }
  if matches!(b, Expr::Integer(0)) {
    return Ok(a.clone());
  }
  let gcd_expr = call("GCD", vec![a.clone(), b.clone()]);
  let gcd = crate::evaluator::evaluate_expr_to_expr(&gcd_expr)?;
  if matches!(&gcd, Expr::FunctionCall { name, .. } if name == "GCD") {
    return Ok(Expr::Integer(1));
  }
  Ok(gcd)
}

/// The gcd with each kernel of the polynomials that is no symbol (`f[x]`,
/// `Sin[x]`, as `Variables` finds them) replaced by a fresh variable, and
/// put back in the result. `None` when every kernel is a symbol. `args`
/// are the original arguments, options included.
fn gcd_with_kernels_as_variables(
  polys: &[Expr],
  args: &[Expr],
) -> Option<Result<Expr, InterpreterError>> {
  let kernels: Vec<Expr> =
    crate::functions::math_ast::polynomial_kernels(polys)
      .into_iter()
      .filter(|v| !matches!(v, Expr::Identifier(_)))
      .collect();
  // A string is a generator too, though Variables leaves it out: kept as a
  // coefficient, it swelled every Euclidean step (seconds for a gcd of a
  // sum of eight terms with two strings).
  let mut kernels = kernels;
  fn strings(e: &Expr, out: &mut Vec<Expr>) {
    match e {
      Expr::String(s) => {
        if !out.iter().any(|o| matches!(o, Expr::String(t) if t == s)) {
          out.push(e.clone());
        }
      }
      Expr::FunctionCall { name, args } if name != "Hold" => {
        args.iter().for_each(|a| strings(a, out));
      }
      Expr::BinaryOp { left, right, .. } => {
        strings(left, out);
        strings(right, out);
      }
      Expr::UnaryOp { operand, .. } => strings(operand, out),
      Expr::List(items) => items.iter().for_each(|a| strings(a, out)),
      _ => {}
    }
  }
  let mut string_atoms = Vec::new();
  for p in polys {
    strings(p, &mut string_atoms);
  }
  // Kernels first: a string inside one (`f["a"]`) goes with it.
  kernels.extend(string_atoms);
  if kernels.is_empty() {
    return None;
  }
  let names: Vec<String> = (0..kernels.len())
    .map(|i| format!("Woxi`Kernel{i}"))
    .collect();
  let replace = |p: &Expr| {
    let mut e = p.clone();
    for (k, n) in kernels.iter().zip(&names) {
      e = super::solve::substitute_expr(&e, k, &Expr::Identifier(n.clone()));
    }
    e
  };
  // The options (`Modulus -> p`) go along unchanged.
  let replaced: Vec<Expr> = args
    .iter()
    .map(|a| {
      if extract_modulus_option(a).is_some() {
        a.clone()
      } else {
        replace(a)
      }
    })
    .collect();
  let gcd = match polynomial_gcd_ast(&replaced) {
    Ok(g) => g,
    Err(e) => return Some(Err(e)),
  };
  let mut back = gcd;
  for (k, n) in kernels.iter().zip(&names) {
    back =
      super::solve::substitute_expr(&back, &Expr::Identifier(n.clone()), k);
  }
  Some(crate::evaluator::evaluate_expr_to_expr(&back))
}

/// A power of a constant with an exponent that is no rational number
/// (`E^(2 Sin[10])`) as the generator it is a whole power of (`E^Sin[10]`)
/// with that whole number.
fn transcendental_power(e: &Expr) -> Option<(Expr, i128)> {
  use crate::functions::predicate_ast::is_numeric_q;
  let (base, exponent) = crate::functions::symbolic_sums::as_power(e)?;
  let rational = |e: &Expr| {
    matches!(e, Expr::Integer(_) | Expr::BigInteger(_))
      || matches!(e, Expr::FunctionCall { name, .. } if name == "Rational")
  };
  if rational(&exponent) || !is_numeric_q(&base) || !is_numeric_q(&exponent) {
    return None;
  }
  let (sign, positive) = match &exponent {
    Expr::UnaryOp {
      op: crate::syntax::UnaryOperator::Minus,
      operand,
    } => (-1, operand.as_ref().clone()),
    _ => (1, exponent),
  };
  let factors = super::collect_multiplicative_factors(&positive);
  let (count, rest) = match factors.split_first() {
    Some((Expr::Integer(n), rest)) if *n != 0 && !rest.is_empty() => {
      (*n, crate::helpers::times(rest.to_vec()))
    }
    _ => (1, positive),
  };
  let rest = crate::evaluator::evaluate_expr_to_expr(&rest).ok()?;
  Some((pow2(base, rest), sign * count))
}

/// `e` with the powers of the `generators` as powers of their `names`.
fn name_transcendental_powers(
  e: &Expr,
  generators: &[Expr],
  names: &[String],
) -> Expr {
  if let Some((generator, count)) = transcendental_power(e)
    && let Some(i) = generators
      .iter()
      .position(|g| crate::evaluator::expr_equal(g, &generator))
  {
    return pow2(Expr::Identifier(names[i].clone()), Expr::Integer(count));
  }
  crate::syntax::map_children(e, &|c| {
    name_transcendental_powers(c, generators, names)
  })
}

/// The gcd of `polys` with every radical of a rational number, `Pi` and `E`
/// replaced by a fresh variable and put back afterwards; None when there is
/// none of them.
fn gcd_with_radicals_as_variables(
  polys: &[Expr],
) -> Option<Result<Expr, InterpreterError>> {
  fn collect(e: &Expr, out: &mut Vec<Expr>) {
    if let Some((generator, _)) = transcendental_power(e) {
      if !out
        .iter()
        .any(|r| crate::evaluator::expr_equal(r, &generator))
      {
        out.push(generator);
      }
      return;
    }
    let is_radical = match e {
      Expr::FunctionCall { name, args }
        if name == "Power" && args.len() == 2 =>
      {
        matches!(&args[0], Expr::Integer(_) | Expr::BigInteger(_))
          || matches!(&args[0], Expr::FunctionCall { name: r, .. } if r == "Rational")
      }
      Expr::BinaryOp {
        op: BinaryOperator::Power,
        left,
        ..
      } => matches!(left.as_ref(), Expr::Integer(_) | Expr::BigInteger(_)),
      _ => false,
    } && match e {
      Expr::FunctionCall { args, .. } => {
        matches!(&args[1], Expr::FunctionCall { name: r, .. } if r == "Rational")
      }
      Expr::BinaryOp { right, .. } => {
        matches!(right.as_ref(), Expr::FunctionCall { name: r, .. } if r == "Rational")
      }
      _ => false,
    };
    // `Pi` and `E` are transcendental, so Wolfram treats them as
    // generators too: `PolynomialGCD[Pi x, Pi^2]` is `Pi`.
    let is_transcendental = matches!(
      e,
      Expr::Constant(c) | Expr::Identifier(c) if c == "Pi" || c == "E"
    );
    if is_radical || is_transcendental {
      let key = crate::syntax::expr_to_string(e);
      if !out.iter().any(|r| crate::syntax::expr_to_string(r) == key) {
        out.push(e.clone());
      }
      return;
    }
    for c in crate::syntax::expr_children(e) {
      collect(c, out);
    }
  }
  // (The arguments were evaluated already: their messages are not repeated.)
  let evaluated: Vec<Expr> = crate::quietly(|| {
    polys
      .iter()
      .map(|p| crate::evaluator::evaluate_expr_to_expr(p).ok())
      .collect::<Option<_>>()
  })?;
  let mut radicals = Vec::new();
  for p in &evaluated {
    collect(p, &mut radicals);
  }
  if radicals.is_empty() {
    return None;
  }
  let names: Vec<String> = (0..radicals.len())
    .map(|i| format!("Woxi`Radical{i}"))
    .collect();
  let replaced: Vec<Expr> = evaluated
    .iter()
    .map(|p| {
      let mut e = name_transcendental_powers(p, &radicals, &names);
      for (r, n) in radicals.iter().zip(&names) {
        e = super::solve::substitute_expr(&e, r, &Expr::Identifier(n.clone()));
      }
      e
    })
    .collect();
  let gcd = match polynomial_gcd_ast(&replaced) {
    Ok(g) => g,
    Err(e) => return Some(Err(e)),
  };
  let mut back = gcd;
  for (r, n) in radicals.iter().zip(&names) {
    back =
      super::solve::substitute_expr(&back, &Expr::Identifier(n.clone()), r);
  }
  Some(crate::evaluator::evaluate_expr_to_expr(&back))
}
