use super::coefficient::collect_additive_terms;
use super::coefficient::term_var_power_and_coeff;
use super::expand::expand_and_combine;
use super::*;

/// Decompose[poly, x] - decompose a polynomial into a composition of simpler polynomials.
/// Returns a list {g1, g2, ..., gn} such that poly(x) = g1(g2(...gn(x)...)).
pub fn decompose_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 2 {
    return Err(InterpreterError::EvaluationError(
      "Decompose expects exactly 2 arguments".into(),
    ));
  }

  let var = match &args[1] {
    Expr::Identifier(name) if name != "I" => name.clone(),
    Expr::List(vars) => {
      return vars
        .iter()
        .map(|var| decompose_ast(&[args[0].clone(), var.clone()]))
        .collect::<Result<Vec<_>, _>>()
        .map(|parts| Expr::List(parts.into()));
    }
    other
      if matches!(
        other,
        Expr::Integer(_)
          | Expr::Real(_)
          | Expr::BigInteger(_)
          | Expr::BigFloat(..)
      ) || matches!(other, Expr::FunctionCall { name, .. } if name == "Rational")
        || crate::functions::predicate_ast::is_complex_number(other) =>
    {
      crate::emit_message(&crate::syntax::format_message_with_expr(
        "General::ivar: ",
        other,
        " is not a valid variable.",
      ));
      return Ok(unevaluated("Decompose", args));
    }
    // Any other expression stands for a variable where it occurs.
    other => {
      let symbol = id_expr("variable$0");
      let written = super::solve::substitute_expr(&args[0], other, &symbol);
      if crate::evaluator::expr_equal(&written, &args[0]) {
        return Ok(Expr::List(vec![args[0].clone()].into()));
      }
      let parts = decompose_ast(&[written, symbol.clone()])?;
      return crate::evaluator::evaluate_expr_to_expr(
        &super::solve::substitute_expr(&parts, &symbol, other),
      );
    }
  };

  // Expand and combine the expression
  let expanded = expand_and_combine(&args[0]);

  // Extract polynomial coefficients as rationals
  let Some(coeffs) = extract_rational_poly_coeffs(&expanded, &var) else {
    if crate::syntax::contains_inexact(&args[0])
      || DECOMPOSE_MODULUS.with(std::cell::Cell::get).is_some()
    {
      return Ok(unevaluated("Decompose", args));
    }
    return decompose_with_coefficients(args, &expanded, &var);
  };

  let n = poly_degree(&coeffs);
  if n <= 0 {
    // Constant or linear polynomial: return {poly}
    let expr = rational_coeffs_to_expr(&coeffs, &var);
    return Ok(Expr::List(vec![expr].into()));
  }

  // Perform decomposition
  let decomposition = decompose_poly(&coeffs);

  // Convert each polynomial back to expression
  let exprs: Vec<Expr> = decomposition
    .iter()
    .map(|c| rational_coeffs_to_expr(c, &var))
    .collect();

  Ok(Expr::List(exprs.into()))
}

/// The decomposition of a polynomial whose coefficients are not all rational
/// numbers, in a power of the variable: `c + b y^3 + a y^6` is
/// `{c + b y + a y^2, y^3}`.
fn decompose_with_coefficients(
  args: &[Expr],
  expanded: &Expr,
  var: &str,
) -> Result<Expr, InterpreterError> {
  let variable = id_expr(var);
  // (A term that is no power of the variable is a coefficient.)
  let mut terms: Vec<(i128, Expr)> = Vec::new();
  for term in collect_additive_terms(expanded) {
    let term = crate::evaluator::evaluate_expr_to_expr(&term)?;
    let (power, coefficient) = match term_var_power_and_coeff(&term, var) {
      (power, coefficient)
        if power >= 0 && !super::contains_var(&coefficient, var) =>
      {
        (power, coefficient)
      }
      _ => {
        let (_, den) = super::together::extract_num_den(&term);
        let root = |e: &Expr| {
          matches!(e, Expr::FunctionCall { name, args }
            if (name == "Sqrt" || name == "Power" && args.len() == 2
              && matches!(&args[1], Expr::FunctionCall { name, .. } if name == "Rational"))
              && super::contains_var(&args[0], var))
        };
        if super::contains_var(&den, var)
          || super::collect_multiplicative_factors(&term)
            .iter()
            .any(root)
        {
          crate::emit_message(&crate::syntax::format_message_with_expr(
            "General::poly: ",
            &args[0],
            " is not a polynomial.",
          ));
          return Ok(unevaluated("Decompose", args));
        }
        (0, term)
      }
    };
    terms.push((power, coefficient));
  }
  let common = terms.iter().fold(0, |g, (power, _)| {
    crate::functions::math_ast::gcd_i128(g, *power)
  });
  let distinct = |p: i128| terms.iter().any(|(power, _)| *power != p);
  if common < 2 || !distinct(terms[0].0) {
    // (A single power stays.)
    if terms.len() > 1
      && let Some(parts) = decompose_symbolic(expanded, var)?
    {
      return Ok(Expr::List(parts.into()));
    }
    return Ok(Expr::List(vec![expanded.clone()].into()));
  }
  let outer = plus(
    terms
      .into_iter()
      .map(|(power, coefficient)| {
        times2(
          coefficient,
          pow2(variable.clone(), Expr::Integer(power / common)),
        )
      })
      .collect(),
  );
  let outer = crate::evaluator::evaluate_expr_to_expr(&outer)?;
  Ok(Expr::List(
    vec![outer, pow2(variable, Expr::Integer(common))].into(),
  ))
}

/// `poly` as a composition of polynomials in `var` with symbolic
/// coefficients: `(x^2 + a x)^2 + 3 (x^2 + a x)` is `{3 x + x^2, a x + x^2}`.
/// The leading coefficients of `poly` determine the inner polynomial (Kozen
/// and Landau); it is one where all digits of `poly` to that base are
/// constants.
fn decompose_symbolic(
  poly: &Expr,
  var: &str,
) -> Result<Option<Vec<Expr>>, InterpreterError> {
  let run = |name: &str, args: &[Expr]| {
    crate::evaluator::evaluate_expr_to_expr(&call(name, args.to_vec()))
  };
  let variable = id_expr(var);
  let together = |e: Expr| run("Together", &[e]);
  let Expr::List(ref coefficients) =
    run("CoefficientList", &[poly.clone(), variable.clone()])?
  else {
    return Ok(None);
  };
  let degree = coefficients.len().saturating_sub(1);
  let lead = &coefficients[degree];
  for inner_degree in 2..degree {
    if !degree.is_multiple_of(inner_degree) {
      continue;
    }
    let outer_degree = degree / inner_degree;
    // The inner polynomial, with leading coefficient 1 and no constant.
    let mut inner = pow2(variable.clone(), Expr::Integer(inner_degree as i128));
    for k in 1..inner_degree {
      let power = pow2(inner.clone(), Expr::Integer(outer_degree as i128));
      let have = run(
        "Coefficient",
        &[power, variable.clone(), Expr::Integer((degree - k) as i128)],
      )?;
      let wanted = div2(coefficients[degree - k].clone(), lead.clone());
      let next = together(div2(
        minus2(wanted, have),
        Expr::Integer(outer_degree as i128),
      ))?;
      inner = crate::evaluator::evaluate_expr_to_expr(&plus2(
        inner,
        times2(
          next,
          pow2(variable.clone(), Expr::Integer((inner_degree - k) as i128)),
        ),
      ))?;
    }
    // … and without denominators.
    let inner = run(
      "Collect",
      &[run("Numerator", &[together(inner)?])?, variable.clone()],
    )?;
    let mut rest = poly.clone();
    let mut digits = Vec::new();
    while digits.len() <= outer_degree {
      let split = run(
        "PolynomialQuotientRemainder",
        &[rest.clone(), inner.clone(), variable.clone()],
      )?;
      let Expr::List(ref pair) = split else {
        break;
      };
      let [quotient, remainder] = &pair[..] else {
        break;
      };
      let digit = together(remainder.clone())?;
      if super::contains_var(&digit, var) {
        break;
      }
      digits.push(digit);
      rest = quotient.clone();
    }
    if digits.len() != outer_degree + 1 {
      continue;
    }
    let outer = plus(
      digits
        .into_iter()
        .enumerate()
        .map(|(k, digit)| {
          times2(digit, pow2(variable.clone(), Expr::Integer(k as i128)))
        })
        .collect(),
    );
    let outer = run("Expand", &[outer])?;
    let mut parts = match decompose_ast(&[outer.clone(), variable.clone()])? {
      Expr::List(ref parts) => parts.to_vec(),
      _ => vec![outer],
    };
    parts.push(inner);
    return Ok(Some(parts));
  }
  Ok(None)
}

/// Decompose[poly, x, Modulus -> p] for a prime `p`: the same search as over
/// the rationals, with every coefficient taken in GF(p) (as its residue in
/// `0 … p-1`). `Decompose[x^4 + 4 x^3 + 6 x + 1, x, Modulus -> 7]` is
/// `{1 + 3 x + x^2, 2 x + x^2}`, which has no counterpart over Q.
pub fn decompose_modulo(
  poly: &Expr,
  var: &Expr,
  p: i128,
) -> Result<Expr, InterpreterError> {
  let previous = DECOMPOSE_MODULUS.with(|m| m.replace(Some(p)));
  let result = decompose_ast(&[poly.clone(), var.clone()]);
  DECOMPOSE_MODULUS.with(|m| m.set(previous));
  result
}

thread_local! {
  /// The prime the coefficients live modulo while `decompose_modulo` runs.
  static DECOMPOSE_MODULUS: std::cell::Cell<Option<i128>> =
    const { std::cell::Cell::new(None) };
}

/// Normalize `n/d`: reduced over Q, or the residue `n * d^-1 mod p` (as
/// `(residue, 1)`) under a modulus. A denominator divisible by `p` has no
/// inverse; callers avoid producing one (`try_decompose_step` skips outer
/// degrees divisible by `p`).
fn rat_reduce(n: i128, d: i128) -> Rat {
  match DECOMPOSE_MODULUS.with(std::cell::Cell::get) {
    None => crate::functions::math_ast::rat_reduce(n, d),
    Some(p) => {
      let inv = mod_inverse(d.rem_euclid(p), p).unwrap_or(0);
      ((n.rem_euclid(p) * inv).rem_euclid(p), 1)
    }
  }
}

fn mod_inverse(a: i128, p: i128) -> Option<i128> {
  let (mut old_r, mut r) = (a, p);
  let (mut old_s, mut s) = (1i128, 0i128);
  while r != 0 {
    let q = old_r / r;
    (old_r, r) = (r, old_r - q * r);
    (old_s, s) = (s, old_s - q * s);
  }
  (old_r == 1).then(|| old_s.rem_euclid(p))
}

// ──── Rational arithmetic helpers ────────────────────────────────────

type Rat = (i128, i128); // (numerator, denominator), always reduced

fn rat_add(a: Rat, b: Rat) -> Rat {
  rat_reduce(a.0 * b.1 + b.0 * a.1, a.1 * b.1)
}

fn rat_sub(a: Rat, b: Rat) -> Rat {
  rat_reduce(a.0 * b.1 - b.0 * a.1, a.1 * b.1)
}

fn rat_mul(a: Rat, b: Rat) -> Rat {
  rat_reduce(a.0 * b.0, a.1 * b.1)
}

fn rat_div(a: Rat, b: Rat) -> Rat {
  rat_reduce(a.0 * b.1, a.1 * b.0)
}

fn rat_is_zero(a: Rat) -> bool {
  a.0 == 0
}

const RAT_ZERO: Rat = (0, 1);
const RAT_ONE: Rat = (1, 1);

// ──── Polynomial arithmetic (rational coefficients) ──────────────────

/// Degree of polynomial (index of last non-zero coefficient), or -1 for zero poly
fn poly_degree(p: &[Rat]) -> i32 {
  for i in (0..p.len()).rev() {
    if !rat_is_zero(p[i]) {
      return i as i32;
    }
  }
  -1
}

/// Multiply two polynomials
fn poly_mul(a: &[Rat], b: &[Rat]) -> Vec<Rat> {
  if a.is_empty() || b.is_empty() {
    return vec![];
  }
  let da = poly_degree(a);
  let db = poly_degree(b);
  if da < 0 || db < 0 {
    return vec![RAT_ZERO];
  }
  let result_len = (da + db + 1) as usize;
  let mut result = vec![RAT_ZERO; result_len + 1];
  for i in 0..=da as usize {
    for j in 0..=db as usize {
      result[i + j] = rat_add(result[i + j], rat_mul(a[i], b[j]));
    }
  }
  result
}

/// Raise polynomial to a non-negative integer power
fn poly_pow(p: &[Rat], n: usize) -> Vec<Rat> {
  if n == 0 {
    return vec![RAT_ONE];
  }
  if n == 1 {
    return p.to_vec();
  }
  // Binary exponentiation
  let mut result = vec![RAT_ONE]; // 1
  let mut base = p.to_vec();
  let mut exp = n;
  while exp > 0 {
    if exp & 1 == 1 {
      result = poly_mul(&result, &base);
    }
    base = poly_mul(&base, &base);
    exp >>= 1;
  }
  result
}

/// Subtract b from a, extending with zeros if needed
fn poly_sub(a: &[Rat], b: &[Rat]) -> Vec<Rat> {
  let len = a.len().max(b.len());
  let mut result = vec![RAT_ZERO; len];
  for i in 0..len {
    let ai = if i < a.len() { a[i] } else { RAT_ZERO };
    let bi = if i < b.len() { b[i] } else { RAT_ZERO };
    result[i] = rat_sub(ai, bi);
  }
  result
}

/// Multiply polynomial by a scalar
fn poly_scale(p: &[Rat], s: Rat) -> Vec<Rat> {
  p.iter().map(|&c| rat_mul(c, s)).collect()
}

/// Check if polynomial is a monomial (only one non-zero coefficient, the leading one)
fn is_monomial(p: &[Rat]) -> bool {
  let deg = poly_degree(p);
  if deg < 0 {
    return true; // zero is considered monomial-like
  }
  for i in 0..deg as usize {
    if !rat_is_zero(p[i]) {
      return false;
    }
  }
  true
}

// ──── Coefficient extraction ────────────────────────────────────────

/// Extract polynomial coefficients as rationals from an expression.
/// Returns coeffs[i] = (num, den) for coefficient of var^i.
fn extract_rational_poly_coeffs(expr: &Expr, var: &str) -> Option<Vec<Rat>> {
  let terms = collect_additive_terms(expr);
  let mut max_pow: i128 = 0;
  let mut term_data: Vec<(i128, Rat)> = Vec::new();

  for term in &terms {
    let (power, coeff) = term_var_power_and_coeff(term, var);
    if power < 0 {
      return None;
    }
    let rat_coeff = expr_to_rat(&crate::functions::simplify(coeff))?;
    max_pow = max_pow.max(power);
    term_data.push((power, rat_coeff));
  }

  let mut coeffs = vec![RAT_ZERO; (max_pow + 1) as usize];
  for (power, c) in term_data {
    coeffs[power as usize] = rat_add(coeffs[power as usize], c);
  }

  Some(coeffs)
}

/// Try to convert an expression to a rational number
fn expr_to_rat(expr: &Expr) -> Option<Rat> {
  match expr {
    Expr::Integer(n) => Some((*n, 1)),
    Expr::FunctionCall { name, args }
      if name == "Rational" && args.len() == 2 =>
    {
      if let (Expr::Integer(n), Expr::Integer(d)) = (&args[0], &args[1]) {
        Some(rat_reduce(*n, *d))
      } else {
        None
      }
    }
    Expr::UnaryOp {
      op: UnaryOperator::Minus,
      operand,
    } => {
      let (n, d) = expr_to_rat(operand)?;
      Some(rat_reduce(-n, d))
    }
    Expr::BinaryOp {
      op: BinaryOperator::Times,
      left,
      right,
    } => {
      let l = expr_to_rat(left)?;
      let r = expr_to_rat(right)?;
      Some(rat_mul(l, r))
    }
    Expr::BinaryOp {
      op: BinaryOperator::Divide,
      left,
      right,
    } => {
      let l = expr_to_rat(left)?;
      let r = expr_to_rat(right)?;
      Some(rat_div(l, r))
    }
    _ => None,
  }
}

// ──── Coefficient-to-expression conversion ──────────────────────────

/// Convert rational polynomial coefficients to an expression.
fn rational_coeffs_to_expr(coeffs: &[Rat], var: &str) -> Expr {
  let mut terms: Vec<Expr> = Vec::new();

  for (i, &(n, d)) in coeffs.iter().enumerate() {
    if n == 0 {
      continue;
    }

    let coeff_expr = crate::functions::math_ast::make_rational(n, d);

    let var_part = if i == 0 {
      None
    } else if i == 1 {
      Some(id_expr(var))
    } else {
      Some(pow2(id_expr(var), Expr::Integer(i as i128)))
    };

    let term = match var_part {
      None => coeff_expr,
      Some(v) => {
        if n == d {
          // coefficient is 1
          v
        } else if n == -d {
          // coefficient is -1
          times2(Expr::Integer(-1), v)
        } else {
          times2(coeff_expr, v)
        }
      }
    };
    terms.push(term);
  }

  if terms.is_empty() {
    return Expr::Integer(0);
  }

  // Build the expression and evaluate to get canonical ordering
  let mut result = terms[0].clone();
  for term in &terms[1..] {
    result = plus2(result, term.clone());
  }
  crate::evaluator::evaluate_expr_to_expr(&result).unwrap_or(result)
}

// ──── Decomposition algorithm ───────────────────────────────────────

/// Find all divisors of n that are > 1 and < n, sorted from largest to smallest.
fn proper_divisors_desc(n: usize) -> Vec<usize> {
  let mut divs = Vec::new();
  for d in 2..n {
    if n.is_multiple_of(d) {
      divs.push(d);
    }
  }
  divs.sort_unstable_by(|a, b| b.cmp(a));
  divs
}

/// Try to decompose polynomial f = g(h) for a given inner degree s.
/// h is monic of degree s with h(0) = 0.
/// Returns Some((g_coeffs, h_coeffs)) if successful, None otherwise.
fn try_decompose_step(f: &[Rat], s: usize) -> Option<(Vec<Rat>, Vec<Rat>)> {
  let n = poly_degree(f) as usize;
  if n == 0 || s == 0 || !n.is_multiple_of(s) {
    return None;
  }
  let r = n / s;
  // Solving for h divides by the outer degree, which has no inverse modulo
  // a prime dividing it; there the (finitely many) monic inner candidates
  // are searched instead.
  if let Some(p) = DECOMPOSE_MODULUS.with(std::cell::Cell::get)
    && (r as i128) % p == 0
  {
    return search_inner_modulo(f, s, r);
  }

  let d_r = f[n]; // leading coefficient of f = leading coefficient of g

  // Determine h's coefficients (h is monic, degree s, h(0) = 0)
  // h[s] = 1 (monic), h[0] = 0 (no constant)
  let mut h = vec![RAT_ZERO; s + 1];
  h[s] = RAT_ONE;

  // Determine h[s-1], h[s-2], ..., h[1] from top coefficients of f
  for j in 1..s {
    // Compute h^r with current partial h
    let h_pow_r = poly_pow(&h, r);
    // The target coefficient at x^{n-j}
    let target = rat_div(f.get(n - j).copied().unwrap_or(RAT_ZERO), d_r);
    let current = h_pow_r.get(n - j).copied().unwrap_or(RAT_ZERO);
    let diff = rat_sub(target, current);
    // c_{s-j} = diff / r
    let c = rat_div(diff, (r as i128, 1));
    h[s - j] = c;
  }

  // Now h is fully determined (h[0] = 0)
  // Verify: express f in the h-basis using greedy division
  let g = try_express_in_h_basis(f, &h, r)?;

  // Verify g ∘ h = f (sanity check)
  let composed = poly_compose(&g, &h);
  let diff = poly_sub(f, &composed);
  if poly_degree(&diff) >= 0 {
    return None;
  }

  // Check that g is not the identity (g(y) = y)
  if poly_degree(&g) as usize == 1 && g[1] == RAT_ONE && rat_is_zero(g[0]) {
    return None;
  }

  // For r=1 (linear outer), only accept if h is a monomial.
  // Wolfram convention: decompositions with linear outer and non-monomial inner
  // are considered trivial (just adding/scaling a constant).
  if r == 1 && !is_monomial(&h) {
    return None;
  }

  Some((g, h))
}

/// `try_decompose_step` over GF(p) when `p` divides the outer degree `r`.
/// The inner polynomial cannot be solved for there, and wolframscript only
/// recognizes the monomial one: `f` is a polynomial in `x^s` when every
/// exponent it has is a multiple of `s` (`x^6 + x^2 + 2` modulo 3 is
/// `{2 + x + x^3, x^2}`, while the also-valid `(x^3 + x) ∘ (x^3 + x)` modulo
/// 3 is not found).
fn search_inner_modulo(
  f: &[Rat],
  s: usize,
  r: usize,
) -> Option<(Vec<Rat>, Vec<Rat>)> {
  let mut h = vec![RAT_ZERO; s + 1];
  h[s] = RAT_ONE;
  let g = try_express_in_h_basis(f, &h, r)?;
  if poly_degree(&poly_sub(f, &poly_compose(&g, &h))) >= 0 {
    return None;
  }
  Some((g, h))
}

/// Try to express f as g(h) by computing g's coefficients via h-basis division.
/// f = g_r * h^r + g_{r-1} * h^{r-1} + ... + g_0
fn try_express_in_h_basis(f: &[Rat], h: &[Rat], r: usize) -> Option<Vec<Rat>> {
  let s = poly_degree(h) as usize;
  let mut g = vec![RAT_ZERO; r + 1];
  let mut remainder = f.to_vec();

  for k in (0..=r).rev() {
    let deg_rem = poly_degree(&remainder);
    let target_deg = (k * s) as i32;

    if deg_rem < 0 {
      // remainder is zero, all remaining g_k = 0
      break;
    }
    if deg_rem > target_deg {
      // Can't express as polynomial in h
      return None;
    }
    if deg_rem == target_deg {
      let h_k = poly_pow(h, k);
      let lc_hk = h_k.get(k * s).copied().unwrap_or(RAT_ZERO);
      if rat_is_zero(lc_hk) {
        return None;
      }
      g[k] = rat_div(remainder[deg_rem as usize], lc_hk);
      let scaled = poly_scale(&h_k, g[k]);
      remainder = poly_sub(&remainder, &scaled);
    }
    // else: deg_rem < target_deg, so g[k] = 0 (already set)
  }

  // Check remainder is zero
  if poly_degree(&remainder) >= 0 {
    return None;
  }

  Some(g)
}

/// Compose two polynomials: compute g(h(x)).
fn poly_compose(g: &[Rat], h: &[Rat]) -> Vec<Rat> {
  // Horner's method: g(h) = g_r * h^r + ... + g_0
  // = ((...((g_r * h + g_{r-1}) * h + g_{r-2}) * h + ...) * h + g_0)
  let dg = poly_degree(g);
  if dg < 0 {
    return vec![RAT_ZERO];
  }

  let mut result = vec![g[dg as usize]];
  for i in (0..dg as usize).rev() {
    result = poly_mul(&result, h);
    // Add g[i]
    if result.is_empty() {
      result = vec![g[i]];
    } else {
      result[0] = rat_add(result[0], g[i]);
    }
  }
  result
}

/// Recursively decompose a polynomial.
/// Returns a list of polynomial coefficient vectors such that
/// f(x) = p1(p2(...pn(x)...)).
fn decompose_poly(f: &[Rat]) -> Vec<Vec<Rat>> {
  let n = poly_degree(f);
  if n <= 1 {
    return vec![f.to_vec()];
  }
  let n = n as usize;

  // Try decomposition with smallest inner degree s first (Wolfram convention).
  // Also try s = n (r=1, linear outer with monomial h) last.
  let mut candidates: Vec<usize> = Vec::new();
  // Add proper divisors in ascending order (smallest s first)
  let mut divs = proper_divisors_desc(n);
  divs.reverse(); // now ascending
  candidates.extend(divs);
  // Add s = n (for r = 1, linear outer - only valid with monomial h)
  candidates.push(n);

  for s in candidates {
    let r = n / s;
    if !n.is_multiple_of(s) {
      continue;
    }
    if r == 0 || s == 0 {
      continue;
    }

    if let Some((g, h)) = try_decompose_step(f, s) {
      let (g, h) = make_inner_integral(g, h);
      // Recursively decompose g and h
      let mut result = decompose_poly(&g);
      let h_decomp = decompose_poly(&h);
      result.extend(h_decomp);

      // Post-process: merge adjacent monomials
      result = merge_adjacent_monomials(result);

      return result;
    }
  }

  // No decomposition found - return as-is
  vec![f.to_vec()]
}

/// Wolfram gives the inner polynomial integer coefficients: a monic `h`
/// with rational coefficients is scaled by `d = ±lcm(denominators)`, which
/// makes it primitive, and the outer one is rescaled to match,
/// `g(y) → g(y/d)`. The sign of `d` makes the outer polynomial's
/// highest odd-degree coefficient positive (`d > 0` when it has none), so
/// `(2x² + x − 3)²` decomposes as `{9 + 6x + x², −x − 2x²}` and
/// `(2x² + x)³ − 3 (2x² + x)` as `{−3x + x³, x + 2x²}`. A monic `h` with
/// integer coefficients is kept as it is: `(x² + x − 1)²` is
/// `{1 − 2x + x², x + x²}`.
fn make_inner_integral(g: Vec<Rat>, h: Vec<Rat>) -> (Vec<Rat>, Vec<Rat>) {
  let d = h.iter().fold(1i128, |acc, &(_, den)| {
    acc / crate::functions::math_ast::gcd_i128(acc, den).max(1) * den
  });
  if d == 1 {
    return (g, h);
  }
  let rescale = |d: i128| -> Vec<Rat> {
    g.iter()
      .enumerate()
      .map(|(k, &c)| rat_div(c, rat_pow((d, 1), k)))
      .collect()
  };
  let positive = rescale(d);
  let top_odd_negative = positive
    .iter()
    .enumerate()
    .rev()
    .find(|(k, c)| k % 2 == 1 && !rat_is_zero(**c))
    .is_some_and(|(_, c)| c.0 < 0);
  let d = if top_odd_negative { -d } else { d };
  let g = if d < 0 { rescale(d) } else { positive };
  (g, poly_scale(&h, (d, 1)))
}

/// Merge adjacent monomial components.
/// If two adjacent polynomials are both monomials (a*x^p and b*x^q),
/// their composition is a*b^p * x^(p*q), which is also a monomial.
fn merge_adjacent_monomials(polys: Vec<Vec<Rat>>) -> Vec<Vec<Rat>> {
  if polys.len() <= 1 {
    return polys;
  }

  let mut result: Vec<Vec<Rat>> = Vec::new();
  for p in polys {
    if result.is_empty()
      || !is_monomial(&p)
      || !is_monomial(result.last().unwrap())
    {
      result.push(p);
    } else {
      // Compose the two monomials
      // prev = a*x^p, curr = b*x^q
      // composition: a * (b*x^q)^p = a * b^p * x^(pq)
      let prev = result.pop().unwrap();
      let dp = poly_degree(&prev) as usize;
      let dq = poly_degree(&p) as usize;
      let a = prev[dp];
      let b = p[dq];
      let new_deg = dp * dq;
      let new_coeff = rat_mul(a, rat_pow(b, dp));
      let mut merged = vec![RAT_ZERO; new_deg + 1];
      merged[new_deg] = new_coeff;
      result.push(merged);
    }
  }
  result
}

/// Rational power
fn rat_pow(base: Rat, exp: usize) -> Rat {
  if exp == 0 {
    return RAT_ONE;
  }
  let mut result = RAT_ONE;
  for _ in 0..exp {
    result = rat_mul(result, base);
  }
  result
}
