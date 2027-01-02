use super::*;
#[allow(unused_imports)]
use crate::functions::generating_sums::elementary_hypergeometric;

/// Collect the factors of a product into `out`, descending through nested
/// `Times` (both spellings) so that factors from separately evaluated parts
/// end up as siblings.
fn flatten_times(expr: &Expr, out: &mut Vec<Expr>) {
  match expr {
    Expr::FunctionCall { name, args } if name == "Times" => {
      for a in args {
        flatten_times(a, out);
      }
    }
    Expr::BinaryOp {
      op: BinaryOperator::Times,
      left,
      right,
    } => {
      flatten_times(left, out);
      flatten_times(right, out);
    }
    // A quotient is a product with a reciprocal factor; descending through it
    // is what puts BesselI's Sqrt[2/Pi] next to Gamma's Sqrt[Pi].
    Expr::BinaryOp {
      op: BinaryOperator::Divide,
      left,
      right,
    } => {
      flatten_times(left, out);
      out.push(pow2(*right.clone(), Expr::Integer(-1)));
    }
    other => out.push(other.clone()),
  }
}

/// Hypergeometric0F1[a, z] - confluent hypergeometric limit function
/// 0F1(a; z) = Σ z^k / (k! * Pochhammer(a,k)) for k = 0, 1, 2, ...
pub fn hypergeometric_0f1_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 2 {
    return Err(InterpreterError::EvaluationError(
      "Hypergeometric0F1 expects exactly 2 arguments".into(),
    ));
  }

  let a_expr = &args[0];
  let z_expr = &args[1];

  // Hypergeometric0F1[a, 0] = 1
  if is_expr_zero(z_expr) {
    return Ok(Expr::Integer(1));
  }

  // Numeric evaluation
  let a_val = try_eval_to_f64(a_expr);
  let z_val = try_eval_to_f64(z_expr);

  if let (Some(a), Some(z)) = (a_val, z_val)
    && (matches!(a_expr, Expr::Real(_)) || matches!(z_expr, Expr::Real(_)))
  {
    return Ok(Expr::Real(hypergeometric_0f1_f64(a, z)));
  }

  // The half-integer ones are elementary; a number keeps the call.
  if z_val.is_none()
    && matches!(expr_to_rational(a_expr), Some((1 | 3, 2)))
    && let Some(form) =
      elementary_hypergeometric(&[], std::slice::from_ref(a_expr), z_expr)
  {
    return Ok(form);
  }
  Ok(unevaluated("Hypergeometric0F1", args))
}

/// Compute 0F1(a; z) numerically via series expansion
fn hypergeometric_0f1_f64(a: f64, z: f64) -> f64 {
  if let Some(v) = pfq_f64_if_cancelling(&[], &[a], z) {
    return v;
  }
  let mut sum = 1.0;
  let mut term = 1.0;
  for k in 0..200 {
    let kf = k as f64;
    term *= z / ((kf + 1.0) * (a + kf));
    sum += term;
    if term.abs() < 1e-16 * sum.abs() {
      break;
    }
  }
  sum
}

/// Hypergeometric0F1Regularized[a, z] — regularized confluent hypergeometric limit function.
///
/// 0F1~(a; z) = sum_{k=0}^{inf} z^k / (Gamma(a + k) * k!)
pub fn hypergeometric_0f1_regularized_ast(
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  if args.len() != 2 {
    return Err(InterpreterError::EvaluationError(
      "Hypergeometric0F1Regularized expects exactly 2 arguments".into(),
    ));
  }

  let a_expr = &args[0];
  let z_expr = &args[1];

  // The first term alone is left at 0: 1/Gamma[a].
  if is_expr_zero(z_expr) {
    if matches!(a_expr, Expr::Integer(n) if *n <= 0) {
      return Ok(Expr::Integer(0));
    }
    return crate::evaluator::evaluate_expr_to_expr(&div2(
      Expr::Integer(1),
      call1("Gamma", a_expr.clone()),
    ));
  }
  if !matches!(z_expr, Expr::Real(_)) {
    // The first terms vanish at a non-positive integer a = 1 - m, leaving
    // z^m times the function of 1 + m.
    if let Expr::Integer(a) = a_expr
      && *a <= 0
    {
      let m = 1 - a;
      // (1/Gamma[2] is no factor to speak of.)
      let rest = if m == 1 {
        "Hypergeometric0F1"
      } else {
        "Hypergeometric0F1Regularized"
      };
      return crate::evaluator::evaluate_expr_to_expr(&times2(
        pow2(z_expr.clone(), Expr::Integer(m)),
        call(rest, vec![Expr::Integer(m + 1), z_expr.clone()]),
      ));
    }
    if try_eval_to_f64(z_expr).is_none()
      && matches!(expr_to_rational(a_expr), Some((1 | 3, 2)))
    {
      return crate::evaluator::evaluate_expr_to_expr(&div2(
        call("Hypergeometric0F1", args.to_vec()),
        call1("Gamma", a_expr.clone()),
      ));
    }
  }

  // Numeric evaluation
  let a_val = try_eval_to_f64(a_expr);
  let z_val = try_eval_to_f64(z_expr);

  if let (Some(a), Some(z)) = (a_val, z_val)
    && (matches!(a_expr, Expr::Real(_)) || matches!(z_expr, Expr::Real(_)))
  {
    return Ok(Expr::Real(hypergeometric_0f1_regularized_f64(a, z)));
  }

  Ok(unevaluated("Hypergeometric0F1Regularized", args))
}

/// Compute regularized 0F1~(a; z) = sum_{k=0}^{inf} z^k / (Gamma(a + k) * k!)
fn hypergeometric_0f1_regularized_f64(a: f64, z: f64) -> f64 {
  let mut sum = 0.0;
  let mut z_power = 1.0; // z^k
  let mut factorial = 1.0; // k!

  for k in 0..300 {
    if k > 0 {
      z_power *= z;
      factorial *= k as f64;
    }
    let ga_k = gamma_fn(a + k as f64);
    if ga_k.is_infinite() || ga_k.is_nan() {
      // Skip terms where Gamma(a+k) diverges (non-positive integer a+k)
      continue;
    }
    let term = z_power / (ga_k * factorial);
    sum += term;
    if k > 0 && term.abs() < 1e-16 * sum.abs().max(1e-300) {
      break;
    }
  }
  sum
}

/// HypergeometricPFQ[{a1,...,ap}, {b1,...,bq}, z]
/// Generalized hypergeometric function pFq
pub fn hypergeometric_pfq_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 3 {
    return Err(InterpreterError::EvaluationError(
      "HypergeometricPFQ expects exactly 3 arguments".into(),
    ));
  }

  let a_list = match &args[0] {
    Expr::List(v) => v.clone(),
    _ => {
      return Ok(unevaluated("HypergeometricPFQ", args));
    }
  };
  let b_list = match &args[1] {
    Expr::List(v) => v.clone(),
    _ => {
      return Ok(unevaluated("HypergeometricPFQ", args));
    }
  };
  let z = &args[2];
  if stays_at_infinity(&a_list, &b_list, z) {
    return Ok(unevaluated("HypergeometricPFQ", args));
  }

  // Without a series left, only its precision matters.
  if a_list.iter().any(|a| matches!(a, Expr::Integer(0)))
    && a_list
      .iter()
      .chain(b_list.iter())
      .chain(std::iter::once(z))
      .any(|e| matches!(e, Expr::Real(_)))
  {
    return Ok(Expr::Real(1.0));
  }

  // HypergeometricPFQ[{a...}, {b...}, 0] = 1
  match z {
    Expr::Integer(0) => return Ok(Expr::Integer(1)),
    Expr::Real(x) if *x == 0.0 => return Ok(Expr::Integer(1)),
    _ => {}
  }

  // If any upper parameter is exactly 0, (0)_n = 0 for n >= 1, so the series
  // collapses to its n = 0 term which is 1.
  if a_list.iter().any(|a| matches!(a, Expr::Integer(0))) {
    return Ok(Expr::Integer(1));
  }

  // HypergeometricPFQ[{}, {}, z] = E^z
  if a_list.is_empty() && b_list.is_empty() {
    return crate::evaluator::evaluate_expr_to_expr(&pow(
      id_expr("E"),
      z.clone(),
    ));
  }

  // HypergeometricPFQ[{a}, {}, z] = (1 - z)^(-a). Closed form via the
  // generalized binomial series. Lets z = 1 yield 0^(-a) → ComplexInfinity.
  if a_list.len() == 1 && b_list.is_empty() {
    // At z = 1 the value 0^(-a) depends on the sign of a, so a symbolic a
    // stays unevaluated, as in wolframscript.
    if matches!(z, Expr::Integer(1))
      && !crate::functions::predicate_ast::is_numeric_q(&a_list[0])
    {
      return Ok(unevaluated("HypergeometricPFQ", args));
    }
    if matches!(z, Expr::Integer(1))
      && try_eval_to_f64(&a_list[0]).is_some_and(|a| a > 0.0)
    {
      return Ok(id_expr("ComplexInfinity"));
    }
    let one_minus_z = plus(vec![Expr::Integer(1), neg(z.clone())]);
    let neg_a = neg(a_list[0].clone());
    let pow = pow(one_minus_z, neg_a);
    return crate::evaluator::evaluate_expr_to_expr(&pow);
  }

  // With at least two more upper than lower parameters the series diverges
  // everywhere but at 0, unless a nonpositive integer parameter ends it.
  // wolframscript gives every numeric case as ComplexInfinity.
  if a_list.len() >= b_list.len() + 2
    && crate::functions::predicate_ast::is_numeric_q(z)
    && a_list.iter().chain(b_list.iter()).all(|p| {
      crate::functions::predicate_ast::is_numeric_q(p)
        && !matches!(try_eval_to_f64(p), Some(v) if v <= 0.0 && v.fract() == 0.0)
    })
  {
    return Ok(id_expr("ComplexInfinity"));
  }

  // 1F2[1; 3/2, 2; z] = (Cosh[2 Sqrt[z]] - 1)/(2 z), as (3/2)_n (2)_n is
  // (2 n + 2)!/(2 4^n).
  if let ([Expr::Integer(1)], [b1, b2]) = (&a_list[..], &b_list[..])
    && !contains_inexact_real(z)
  {
    let half = |e: &Expr| expr_to_rational(e) == Some((3, 2));
    let two = |e: &Expr| matches!(e, Expr::Integer(2));
    if (half(b1) && two(b2)) || (two(b1) && half(b2)) {
      // With a negated argument the waves are circular.
      let form = |template: &str, z: &Expr| {
        let root = crate::functions::dsolve_tools::ev(
          "PowerExpand$Inner",
          vec![call1("Sqrt", z.clone())],
        );
        Ok(crate::functions::primitive_rules::form(
          template,
          &[("r$", &root), ("z$", z)],
        ))
      };
      return match try_extract_negated(z) {
        Some(positive)
          if try_eval_to_f64(&positive).is_none()
            && crate::functions::predicate_ast::is_numeric_q(&positive) =>
        {
          form("(-1 + Cos[2 r$])/(-2 z$)", &positive)
        }
        Some(positive) => form("(1 - Cos[2 r$])/(2 z$)", &positive),
        None => form("(-1 + Cosh[2 r$])/(2 z$)", z),
      };
    }
  }

  // HypergeometricPFQ[{}, {b}, z] = Gamma[b] z^(1/2 - b/2) BesselI[b-1, 2 Sqrt[z]]
  // (the 0F1 → modified Bessel relation). Reduced for a positive integer b, a
  // half-integer b (where BesselI collapses to Sinh/Cosh, e.g.
  // 0F1[; 3/2; z] = Sinh[2 Sqrt[z]]/(2 Sqrt[z])), or a purely symbolic b —
  // in each case the resulting form matches wolframscript. Other numeric b are
  // left symbolic.
  if a_list.is_empty() && b_list.len() == 1 {
    let is_number = |e: &Expr| {
      matches!(
        e,
        Expr::Integer(_)
          | Expr::BigInteger(_)
          | Expr::Real(_)
          | Expr::BigFloat(_, _)
      ) || matches!(e, Expr::FunctionCall { name, .. }
        if name == "Rational" || name == "Complex")
    };
    let b_expr = &b_list[0];
    // A negative half-integer over a symbolic argument is stepped up to the
    // positive ones by the downward recurrence
    //   0F1[; b; z] = 0F1[; b+1; z] + z/(b (b+1)) 0F1[; b+2; z],
    // which is the shape wolframscript prints down to b = -5/2 (below that it
    // keeps the nested Bessel form, which this collected one only differs
    // from in shape). A numeric argument stays on the Bessel path below,
    // where wolframscript leaves it too.
    if !is_number(z)
      && let Expr::FunctionCall { name, args } = b_expr
      && name == "Rational"
      && args.len() == 2
      && let (Expr::Integer(p), Expr::Integer(2)) = (&args[0], &args[1])
      && *p < 0
    {
      let step = |numerator: i128| {
        call(
          "HypergeometricPFQ",
          vec![
            Expr::List(vec![].into()),
            Expr::List(
              vec![call(
                "Rational",
                vec![Expr::Integer(numerator), Expr::Integer(2)],
              )]
              .into(),
            ),
            z.clone(),
          ],
        )
      };
      // b (b+1) = p (p+2) / 4, so the coefficient of the second term is
      // 4 z / (p (p+2)).
      let denominator = p * (p + 2);
      let coefficient = call(
        "Rational",
        vec![
          Expr::Integer(4 * denominator.signum()),
          Expr::Integer(denominator.abs()),
        ],
      );
      // `Together` collects the rational coefficients the recurrence
      // introduces over one denominator, as wolframscript prints them.
      let recurrence = call1(
        "Together",
        plus(vec![
          step(p + 2),
          times(vec![coefficient, z.clone(), step(p + 4)]),
        ]),
      );
      return crate::evaluator::evaluate_expr_to_expr(&recurrence);
    }
    let is_half_integer = matches!(
      b_expr,
      Expr::FunctionCall { name, args }
        if name == "Rational"
          && args.len() == 2
          && matches!(&args[1], Expr::Integer(2))
    );
    let reducible = matches!(b_expr, Expr::Integer(bn) if *bn >= 1)
      || is_half_integer
      || !is_number(b_expr);
    if reducible {
      let rational = |n: i128, d: i128| {
        call("Rational", vec![Expr::Integer(n), Expr::Integer(d)])
      };
      // A negative real argument goes to the J-Bessel of its magnitude,
      //   0F1[; b; -w] = Gamma[b] w^((1-b)/2) BesselJ[b-1, 2 Sqrt[w]],
      // which is what wolframscript prints. Keeping the I-form would make
      // `Sqrt[z]` imaginary and expand into a complex Sinh/Cosh product.
      let is_negative_real =
        is_number(z) && try_eval_to_f64(z).is_some_and(|v| v < 0.0);
      let negated = (!is_number(z)
        && !crate::functions::predicate_ast::is_numeric_q(z))
      .then(|| {
        // (A sum is turned around by its first term.)
        let terms = crate::functions::polynomial_ast::collect_additive_terms(z);
        match &terms[..] {
          [first, _, ..] => {
            try_extract_negated(first)?;
            crate::evaluator::evaluate_expr_to_expr(&call1(
              "Expand",
              neg(z.clone()),
            ))
            .ok()
          }
          _ => try_extract_negated(z),
        }
      })
      .flatten();
      let symbolic =
        !is_number(z) && !crate::functions::predicate_ast::is_numeric_q(z);
      let (radicand, bessel_name) = if let Some(positive) = negated {
        (positive, "BesselJ")
      } else if is_negative_real {
        (
          crate::evaluator::evaluate_expr_to_expr(&neg(z.clone()))?,
          "BesselJ",
        )
      } else {
        (z.clone(), "BesselI")
      };
      // (Roots of symbols are taken apart, `Sqrt[x^2]` is `x`.)
      let root = if symbolic {
        crate::functions::dsolve_tools::ev(
          "PowerExpand$Inner",
          vec![call1("Sqrt", radicand.clone())],
        )
      } else {
        call1("Sqrt", radicand.clone())
      };
      let rooted = |e: &Expr| {
        crate::functions::symbolic_sums::as_power(e).is_some_and(|(_, e)| {
          matches!(e, Expr::FunctionCall { ref name, .. } if name == "Rational")
        })
      };
      let plain = symbolic && !rooted(&root);
      let two_sqrt_z = times(vec![Expr::Integer(2), root.clone()]);
      let bessel = call(
        bessel_name,
        vec![plus(vec![Expr::Integer(-1), b_expr.clone()]), two_sqrt_z],
      );
      // z^(1/2 - b/2): keep the exponent expanded (as wolframscript does)
      // rather than folded to (1 - b)/2.
      let exponent = plus(vec![
        rational(1, 2),
        times(vec![rational(-1, 2), b_expr.clone()]),
      ]);
      let z_pow = if plain {
        pow(
          root.clone(),
          plus(vec![Expr::Integer(1), neg(b_expr.clone())]),
        )
      } else {
        pow(radicand, exponent)
      };
      let gamma = call1("Gamma", b_expr.clone());
      // Evaluate each part first and multiply the flattened factor lists: a
      // half-integer b expands BesselI into Sinh/Cosh with its own Sqrt[1/Pi]
      // prefactor, which only cancels against Gamma's Sqrt[Pi] when the two
      // meet as siblings of one Times rather than across nested products.
      let mut factors: Vec<Expr> = Vec::new();
      for part in [gamma, z_pow, bessel] {
        let v = crate::evaluator::evaluate_expr_to_expr(&part)?;
        flatten_times(&v, &mut factors);
      }
      let value = times_ast(&factors)?;
      // (Waves of squares and circular ones come over one denominator.)
      let over_one = is_half_integer
        && symbolic
        && (bessel_name == "BesselJ"
          || !crate::functions::polynomial_ast::collect_multiplicative_factors(
            &root,
          )
          .iter()
          .any(rooted));
      return if over_one {
        crate::evaluator::evaluate_expr_to_expr(&call1("Together", value))
      } else {
        Ok(value)
      };
    }
  }

  // When each upper parameter cancels a lower parameter (identical
  // multisets), (a)_n / (a)_n = 1 and the series reduces to Σ z^n/n! = E^z.
  if a_list.len() == b_list.len() && !a_list.is_empty() {
    let key = |e: &Expr| expr_to_string(e);
    let mut a_keys: Vec<String> = a_list.iter().map(key).collect();
    let mut b_keys: Vec<String> = b_list.iter().map(key).collect();
    a_keys.sort();
    b_keys.sort();
    if a_keys == b_keys {
      return crate::evaluator::evaluate_expr_to_expr(&pow(
        id_expr("E"),
        z.clone(),
      ));
    }
  }

  // Series-terminating case: a non-positive integer in `a_list` makes the
  // Pochhammer factor `(−n)_k` zero for k > n, so pFq becomes the length-
  // (n+1) polynomial via the recurrence
  //   term_{k+1} = term_k · (∏ᵢ (aᵢ+k)) / (∏ⱼ (bⱼ+k) · (k+1)) · z.
  // Evaluating the upper-parameter shift `∏ᵢ (aᵢ+k)` *alone* — before
  // combining with z, the lower factors, or the running term — lets a
  // step like `(-1) · (a+1)` collapse to `Plus[-1, -a]`. Once that Plus
  // joins a wider Times product, Times canonicalization no longer
  // distributes the −1 into it, so the result keeps Wolfram's canonical
  // `Times[−1, Plus[−1, −a], a, …]` shape rather than `Times[a, Plus[1,
  // a], …]`. Picks the smallest |negative integer| to keep the polynomial
  // degree minimal and handled before the p=q=1 → 1F1 delegation so this
  // closed form covers both PFQ and 1F1 inputs uniformly.
  if a_list
    .iter()
    .any(|e| matches!(e, Expr::Integer(v) if *v <= 0))
  {
    let n = a_list
      .iter()
      .filter_map(|e| {
        if let Expr::Integer(v) = e
          && *v <= 0
        {
          Some(-*v)
        } else {
          None
        }
      })
      .min()
      .unwrap_or(0);
    let mut terms: Vec<Expr> = Vec::with_capacity((n + 1) as usize);
    let mut term: Expr = Expr::Integer(1);
    terms.push(term.clone());
    for k in 0..n {
      // Build and *fully* evaluate the upper Pochhammer shift on its own
      // so a step like `(-1) * (a+1)` collapses to `Plus[-1, -a]` here,
      // before joining the wider running product.
      let upper_unevaluated = if a_list.len() == 1 {
        plus(vec![a_list[0].clone(), Expr::Integer(k)])
      } else {
        let factors: Vec<Expr> = a_list
          .iter()
          .map(|ai| plus(vec![ai.clone(), Expr::Integer(k)]))
          .collect();
        times(factors)
      };
      let upper = crate::evaluator::evaluate_expr_to_expr(&upper_unevaluated)?;
      let lower_unevaluated = if b_list.is_empty() {
        Expr::Integer(k + 1)
      } else {
        let mut factors: Vec<Expr> = Vec::with_capacity(b_list.len() + 1);
        factors.push(Expr::Integer(k + 1));
        for bj in &b_list {
          factors.push(plus(vec![bj.clone(), Expr::Integer(k)]));
        }
        times(factors)
      };
      let lower = crate::evaluator::evaluate_expr_to_expr(&lower_unevaluated)?;
      let factor = times(vec![upper, z.clone(), pow(lower, Expr::Integer(-1))]);
      term =
        crate::evaluator::evaluate_expr_to_expr(&times(vec![term, factor]))?;
      terms.push(term.clone());
    }
    let poly = if terms.len() == 1 {
      terms.remove(0)
    } else {
      plus(terms)
    };
    return crate::evaluator::evaluate_expr_to_expr(&poly);
  }

  // An upper parameter cancels an equal lower one.
  if a_list.len() + b_list.len() > 2
    && let Some((i, j)) = a_list.iter().enumerate().find_map(|(i, a)| {
      let j = b_list
        .iter()
        .position(|b| crate::evaluator::expr_equal(a, b))?;
      Some((i, j))
    })
  {
    let without = |list: &[Expr], at: usize| {
      let mut list = list.to_vec();
      list.remove(at);
      Expr::List(list.into())
    };
    return hypergeometric_pfq_ast(&[
      without(&a_list, i),
      without(&b_list, j),
      z.clone(),
    ]);
  }

  // p=q=1 form is just Hypergeometric1F1, which has its own closed-form
  // simplifications. Delegate so e.g. `HypergeometricPFQ[{6},{1},2]` →
  // `(719*E^2)/15` rather than the unsimplified series.
  if a_list.len() == 1 && b_list.len() == 1 {
    let reduced = hypergeometric1f1_impl(
      &[a_list[0].clone(), b_list[0].clone(), z.clone()],
      true,
    )?;
    if matches!(&reduced, Expr::FunctionCall { name, .. }
      if name == "Hypergeometric1F1")
    {
      return Ok(unevaluated("HypergeometricPFQ", args));
    }
    return Ok(reduced);
  }

  // p=2, q=1 form is exactly Hypergeometric2F1, which carries its own
  // closed-form reductions (e.g. 2F1[1,1,2,z] = -Log[1-z]/z). Delegate, but
  // only adopt the delegated result when 2F1 actually reduces to a closed
  // form: Wolfram does not auto-convert an un-reducible symbolic pFq to
  // Hypergeometric2F1, so in that case we fall through and keep the input as
  // HypergeometricPFQ.
  if a_list.len() == 2 && b_list.len() == 1 {
    let reduced = hypergeometric2f1_ast(&[
      a_list[0].clone(),
      a_list[1].clone(),
      b_list[0].clone(),
      z.clone(),
    ])?;
    let is_bare_2f1 = matches!(
      &reduced,
      Expr::FunctionCall { name, .. } if name == "Hypergeometric2F1"
    );
    if !is_bare_2f1 {
      // PFQ normalizes even-order rational poles to the (z-1) form;
      // odd-order poles retain the 2F1 sign convention.
      if let (Expr::Integer(a), Expr::Integer(b), Expr::Integer(c)) =
        (&a_list[0], &a_list[1], &b_list[0])
        && *a > 0
        && *b > 0
        && *c > 0
        && (*a > *c || *b > *c)
        && let Some(order) =
          a.checked_add(*b).and_then(|sum| sum.checked_sub(*c))
        && order > 0
        && order % 2 == 0
      {
        return crate::evaluator::evaluate_function_call_ast(
          "Together",
          &[reduced],
        );
      }
      return Ok(reduced);
    }
  }
  // 3F2[{1, 1, 2}, {3, 3}, z] closed form. Partial-fractioning the
  // collapsed series Σ 4·z^k/((k+1)(k+2)^2) over the standard sums
  //   Σ z^k/(k+1) = -Log[1-z]/z,
  //   Σ z^k/(k+2) = -Log[1-z]/z^2 - 1/z,
  //   Σ z^k/(k+2)^2 = PolyLog[2,z]/z^2 - 1/z
  // gives the closed form `4·(2z + Log[1-z] - z·Log[1-z] - PolyLog[2, z])/z^2`,
  // which Wolfram displays with a leading −4: the form below matches its
  // exact InputForm.
  if a_list.len() == 3
    && b_list.len() == 2
    && matches!(&a_list[0], Expr::Integer(1))
    && matches!(&a_list[1], Expr::Integer(1))
    && matches!(&a_list[2], Expr::Integer(2))
    && matches!(&b_list[0], Expr::Integer(3))
    && matches!(&b_list[1], Expr::Integer(3))
  {
    let log_one_minus_z =
      call1("Log", plus(vec![Expr::Integer(1), neg(z.clone())]));
    let polylog = call("PolyLog", vec![Expr::Integer(2), z.clone()]);
    // Build the negated inner sum so the leading `-4·(−2·z − Log[1−z] + z·Log[1−z] + PolyLog[2,z])`
    // matches wolframscript's exact InputForm rather than the mathematically
    // equivalent `4·(2·z + …)` factoring.
    let inner_neg = plus(vec![
      times(vec![Expr::Integer(-2), z.clone()]),
      neg(log_one_minus_z.clone()),
      times(vec![z.clone(), log_one_minus_z]),
      polylog,
    ]);
    return times_ast(&[
      Expr::Integer(-4),
      inner_neg,
      pow(pow(z.clone(), Expr::Integer(2)), Expr::Integer(-1)),
    ]);
  }
  // 3F2[{1, 1, 3}, {2, 2}, z] closed form. Derivation: collapsing the
  // Pochhammers gives Σ_{k≥0} (k+2)/(2(k+1)) z^k = (1/2)·(1/(1-z) - Log[1-z]/z).
  // Wolfram normalizes that to `(-z + Log[1-z] - z*Log[1-z])/(2*(-1+z)*z)`.
  if a_list.len() == 3
    && b_list.len() == 2
    && matches!(&a_list[0], Expr::Integer(1))
    && matches!(&a_list[1], Expr::Integer(1))
    && matches!(&a_list[2], Expr::Integer(3))
    && matches!(&b_list[0], Expr::Integer(2))
    && matches!(&b_list[1], Expr::Integer(2))
  {
    return Ok(times(vec![
      plus(vec![
        neg(z.clone()),
        call1("Log", plus(vec![Expr::Integer(1), neg(z.clone())])),
        times(vec![
          Expr::Integer(-1),
          z.clone(),
          call1("Log", plus(vec![Expr::Integer(1), neg(z.clone())])),
        ]),
      ]),
      pow(
        times(vec![
          Expr::Integer(2),
          plus(vec![Expr::Integer(-1), z.clone()]),
          z.clone(),
        ]),
        Expr::Integer(-1),
      ),
    ]));
  }

  // Exact arguments have a closed form or stay as they are.
  if !contains_inexact_real(&args[0])
    && !contains_inexact_real(&args[1])
    && !contains_inexact_real(z)
  {
    return Ok(
      elementary_hypergeometric(&a_list, &b_list, z)
        .unwrap_or_else(|| unevaluated("HypergeometricPFQ", args)),
    );
  }

  // Numeric evaluation: all parameters and z must be numeric
  let z_val = match z {
    Expr::Real(x) => Some(*x),
    Expr::Integer(n) => Some(*n as f64),
    _ => None,
  };
  let Some(z_val) = z_val else {
    return Ok(
      hypergeometric_pfq_complex_numeric(&a_list, &b_list, z)
        .unwrap_or_else(|| unevaluated("HypergeometricPFQ", args)),
    );
  };

  let a_vals: Option<Vec<f64>> = a_list
    .iter()
    .map(|e| match e {
      Expr::Real(x) => Some(*x),
      Expr::Integer(n) => Some(*n as f64),
      Expr::FunctionCall { name, args }
        if name == "Rational" && args.len() == 2 =>
      {
        if let (Expr::Integer(n), Expr::Integer(d)) = (&args[0], &args[1]) {
          Some(*n as f64 / *d as f64)
        } else {
          None
        }
      }
      _ => None,
    })
    .collect();
  let b_vals: Option<Vec<f64>> = b_list
    .iter()
    .map(|e| match e {
      Expr::Real(x) => Some(*x),
      Expr::Integer(n) => Some(*n as f64),
      Expr::FunctionCall { name, args }
        if name == "Rational" && args.len() == 2 =>
      {
        if let (Expr::Integer(n), Expr::Integer(d)) = (&args[0], &args[1]) {
          Some(*n as f64 / *d as f64)
        } else {
          None
        }
      }
      _ => None,
    })
    .collect();

  if let (Some(a_vals), Some(b_vals)) = (a_vals, b_vals) {
    // Convergence at the boundary |z|=1 is a concern only for p = q+1
    // (the 2F1-like balanced case): the series converges there iff
    // Re(Σb − Σa) > 0. For p ≤ q the series has infinite convergence radius,
    // so values at |z|=1 are finite (e.g. HypergeometricPFQ[{3},{2},1] = 3e/2).
    if z_val.abs() == 1.0 && a_vals.len() == b_vals.len() + 1 {
      let sum_a: f64 = a_vals.iter().sum();
      let sum_b: f64 = b_vals.iter().sum();
      if sum_b - sum_a <= 0.0 {
        return Ok(id_expr("Infinity"));
      }
    }
    // For p > q+1 and |z| >= 1, the series diverges
    if z_val.abs() >= 1.0 && a_vals.len() > b_vals.len() + 1 {
      return Ok(unevaluated("HypergeometricPFQ", args));
    }
    // Outside the unit disk the series diverges for p = q + 1: continue it
    // analytically, or leave the call alone.
    if z_val.abs() > 1.0 && a_vals.len() == b_vals.len() + 1 {
      return Ok(match pfq_continued(&a_vals, &b_vals, z_val) {
        Some(v) if v.is_finite() => Expr::Real(v),
        _ => unevaluated("HypergeometricPFQ", args),
      });
    }
    let result = hypergeometric_pfq_numeric(&a_vals, &b_vals, z_val);
    if result.is_infinite() {
      return Ok(id_expr("Infinity"));
    }
    return Ok(Expr::Real(result));
  }

  // Complex machine-precision evaluation: every parameter and z reduce to
  // a complex number and at least one of them is inexact. Only where the
  // series converges — everywhere for p ≤ q, inside the unit disk for
  // p = q + 1.
  if let Some(v) = hypergeometric_pfq_complex_numeric(&a_list, &b_list, z) {
    return Ok(v);
  }

  Ok(unevaluated("HypergeometricPFQ", args))
}

/// Inexact complex `pFq` for numeric (possibly complex) parameters, or
/// `None` when an argument is not numeric, all of them are exact, or the
/// series does not converge at `z`.
fn hypergeometric_pfq_complex_numeric(
  a_list: &[Expr],
  b_list: &[Expr],
  z: &Expr,
) -> Option<Expr> {
  let all = || a_list.iter().chain(b_list.iter()).chain(std::iter::once(z));
  if !all().any(crate::syntax::contains_inexact) {
    return None;
  }
  let a: Vec<(f64, f64)> = a_list
    .iter()
    .map(try_extract_complex_float)
    .collect::<Option<_>>()?;
  let b: Vec<(f64, f64)> = b_list
    .iter()
    .map(try_extract_complex_float)
    .collect::<Option<_>>()?;
  let zc = try_extract_complex_float(z)?;
  let z_abs = zc.0.hypot(zc.1);
  if a.len() > b.len() + 1 || (a.len() == b.len() + 1 && z_abs >= 1.0) {
    return None;
  }
  // A lower parameter at a non-positive integer is a pole of the series.
  if b
    .iter()
    .any(|&(re, im)| im == 0.0 && re <= 0.0 && re.fract() == 0.0)
  {
    return None;
  }
  let (re, im) = hypergeometric_pfq_complex(&a, &b, zc);
  if !re.is_finite() || !im.is_finite() {
    return None;
  }
  Some(build_complex_float_expr(re, im))
}

/// The `pFq(a; b; z)` series in double-precision complex arithmetic, with
/// the extended-precision fallback when its terms cancel.
pub(crate) fn hypergeometric_pfq_complex(
  a: &[(f64, f64)],
  b: &[(f64, f64)],
  z: (f64, f64),
) -> (f64, f64) {
  let cmul = |(ar, ai): (f64, f64), (br, bi): (f64, f64)| {
    (ar * br - ai * bi, ar * bi + ai * br)
  };
  let cdiv = |(ar, ai): (f64, f64), (br, bi): (f64, f64)| {
    let d = br * br + bi * bi;
    ((ar * br + ai * bi) / d, (ai * br - ar * bi) / d)
  };
  let cabs = |(r, i): (f64, f64)| r.hypot(i);
  if let Some(v) =
    super::hypergeometric_bigfloat::pfq_complex_f64_if_cancelling(a, b, z)
  {
    return v;
  }
  let mut sum = (1.0, 0.0);
  let mut term = (1.0, 0.0);
  for n in 0..10_000 {
    let nf = n as f64;
    let mut num = z;
    for &(ar, ai) in a {
      num = cmul(num, (ar + nf, ai));
    }
    let mut den = (nf + 1.0, 0.0);
    for &(br, bi) in b {
      den = cmul(den, (br + nf, bi));
    }
    term = cmul(term, cdiv(num, den));
    sum = (sum.0 + term.0, sum.1 + term.1);
    if cabs(term) <= 1e-17 * cabs(sum) || cabs(term) == 0.0 {
      break;
    }
    if !sum.0.is_finite() || !sum.1.is_finite() {
      break;
    }
  }
  sum
}

/// pFq(a; b; z) with p = q + 1 for real z < -1 (where it is real): 2F1 by
/// its own continuation, higher orders by Euler's integral
///   pFq(a; b; z) = Γ(b_j)/(Γ(a_i) Γ(b_j - a_i))
///       ∫_0^1 t^(a_i - 1) (1 - t)^(b_j - a_i - 1) p-1Fq-1(a'; b'; z t) dt
/// for a pair with b_j > a_i > 0, evaluated by tanh-sinh quadrature (which
/// copes with the endpoint singularities). None when no such pair exists.
fn pfq_continued(a: &[f64], b: &[f64], z: f64) -> Option<f64> {
  if z >= 1.0 {
    return None;
  }
  if a.len() == 2 && b.len() == 1 {
    return Some(hypergeometric2f1(a[0], a[1], b[0], z));
  }
  if a.len() < 2 || a.len() != b.len() + 1 {
    return None;
  }
  let (i, j) = (0..a.len())
    .flat_map(|i| (0..b.len()).map(move |j| (i, j)))
    .find(|&(i, j)| a[i] > 0.0 && b[j] > a[i])?;
  let (ai, bj) = (a[i], b[j]);
  let a_rest: Vec<f64> = a
    .iter()
    .enumerate()
    .filter(|(k, _)| *k != i)
    .map(|(_, v)| *v)
    .collect();
  let b_rest: Vec<f64> = b
    .iter()
    .enumerate()
    .filter(|(k, _)| *k != j)
    .map(|(_, v)| *v)
    .collect();
  let inner = |t: f64| -> Option<f64> {
    let zt = z * t;
    if zt.abs() < 0.9 {
      Some(hypergeometric_pfq_numeric(&a_rest, &b_rest, zt))
    } else {
      pfq_continued(&a_rest, &b_rest, zt)
    }
  };
  // tanh-sinh on (0, 1): t = (1 + tanh(π/2 sinh u))/2.
  let h = 1.0 / 32.0;
  let mut sum = 0.0;
  let mut k: i64 = -(6.0 / h) as i64;
  while (k as f64) * h <= 6.0 {
    let u = k as f64 * h;
    let s = std::f64::consts::FRAC_PI_2 * u.sinh();
    let c = std::f64::consts::FRAC_PI_2 * u.cosh();
    let ch = s.cosh();
    // t and 1 - t without cancellation.
    let e = (-2.0 * s.abs()).exp();
    let small = e / (1.0 + e);
    let (t, one_minus) = if s >= 0.0 {
      (1.0 - small, small)
    } else {
      (small, 1.0 - small)
    };
    k += 1;
    if t <= 0.0 || one_minus <= 0.0 {
      continue;
    }
    let weight = 0.5 * c / (ch * ch);
    let integrand =
      t.powf(ai - 1.0) * one_minus.powf(bj - ai - 1.0) * inner(t)?;
    if integrand.is_finite() {
      sum += weight * integrand;
    }
  }
  let norm = gamma_fn(bj) / (gamma_fn(ai) * gamma_fn(bj - ai));
  Some(norm * sum * h)
}

/// Compute generalized hypergeometric function pFq numerically via series
/// Uses Kahan compensated summation for improved precision.
fn hypergeometric_pfq_numeric(a: &[f64], b: &[f64], z: f64) -> f64 {
  if let Some(v) = pfq_f64_if_cancelling(a, b, z) {
    return v;
  }
  let mut sum = 1.0_f64;
  let mut comp = 0.0_f64; // Kahan compensation
  let mut term = 1.0_f64;

  for n in 0..1000 {
    // Multiply by (a1+n)(a2+n)...(ap+n) * z / ((b1+n)(b2+n)...(bq+n) * (n+1))
    let mut num = z;
    for &ai in a {
      num *= ai + n as f64;
    }
    let mut den = (n + 1) as f64;
    for &bi in b {
      let bi_n = bi + n as f64;
      if bi_n == 0.0 {
        return f64::INFINITY; // pole in denominator
      }
      den *= bi_n;
    }
    term *= num / den;
    // Kahan compensated addition
    let y = term - comp;
    let t = sum + y;
    comp = (t - sum) - y;
    sum = t;
    if term.abs() < 1e-16 * sum.abs() {
      break;
    }
    if !sum.is_finite() {
      break;
    }
  }
  sum
}

/// Convert an Expr to f64 when it is a real, integer, or exact rational.
fn expr_to_f64_real(e: &Expr) -> Option<f64> {
  match e {
    Expr::Real(x) => Some(*x),
    Expr::Integer(n) => Some(*n as f64),
    Expr::FunctionCall { name, args }
      if name == "Rational" && args.len() == 2 =>
    {
      if let (Expr::Integer(n), Expr::Integer(d)) = (&args[0], &args[1]) {
        Some(*n as f64 / *d as f64)
      } else {
        None
      }
    }
    _ => None,
  }
}

/// Numerical evaluation of HypergeometricPFQRegularized when at least one
/// b_j is a non-positive integer (so Γ(b_j) has a pole, but the regularized
/// series is still finite). The series 1/Γ(b_j + n) is zero for the first
/// few n, so we start the sum at `min_n = max(1 - b_j)` over the poles.
fn try_pfq_regularized_with_b_poles(
  a_arg: &Expr,
  b_list: &[Expr],
  z_arg: &Expr,
) -> Option<Expr> {
  let z = expr_to_f64_real(z_arg)?;
  let Expr::List(a_list) = a_arg else {
    return None;
  };
  let a_vals: Vec<f64> =
    a_list.iter().map(expr_to_f64_real).collect::<Option<_>>()?;
  let b_vals: Vec<f64> =
    b_list.iter().map(expr_to_f64_real).collect::<Option<_>>()?;

  // For each non-positive integer b_j = -k, 1/Γ(b_j + n) is zero for
  // n ≤ k and finite from n = k + 1 onward.
  let min_n = b_vals
    .iter()
    .filter_map(|&b| {
      if b <= 0.0 && b == b.trunc() {
        Some((1.0 - b) as i64)
      } else {
        None
      }
    })
    .max()
    .unwrap_or(0)
    .max(0);

  // Compute the first non-zero term at n = min_n directly.
  let mut term: f64 = 1.0;
  for &a in &a_vals {
    // (a)_min_n = a*(a+1)*...*(a+min_n-1)
    let mut p = 1.0;
    for k in 0..min_n {
      p *= a + k as f64;
    }
    term *= p;
  }
  for &b in &b_vals {
    // 1/Γ(b + min_n). For non-pos integer b, b + min_n ≥ 1.
    term /= gamma_fn(b + min_n as f64);
  }
  // z^min_n / min_n!
  let mut zpow_over_fact = 1.0;
  for k in 1..=min_n {
    zpow_over_fact *= z / k as f64;
  }
  term *= zpow_over_fact;

  let mut total = term;
  let max_iter = 200i64;
  let tol = 1e-16;
  for k in (min_n + 1)..=(min_n + max_iter) {
    // term_k = term_{k-1} * z * Π (a_i + k - 1) / k / Π (b_j + k - 1)
    let mut factor = z / k as f64;
    for &a in &a_vals {
      factor *= a + (k - 1) as f64;
    }
    for &b in &b_vals {
      factor /= b + (k - 1) as f64;
    }
    term *= factor;
    let prev = total;
    total += term;
    if !total.is_finite() {
      return None;
    }
    if (total - prev).abs() <= tol * total.abs().max(1e-300)
      && term.abs() <= tol * total.abs().max(1e-300)
    {
      break;
    }
  }

  Some(Expr::Real(total))
}

/// HypergeometricPFQRegularized[{a1,...,ap}, {b1,...,bq}, z]
/// = HypergeometricPFQ[{a1,...,ap}, {b1,...,bq}, z] / (Gamma[b1] * ... * Gamma[bq])
/// The regularized series with lower parameters among 0, -1, …: its first
/// `n = 1 - Min[b]` terms vanish, and what is left is
/// `z^n (a)_n` times the regularized series of `{a + n, 1}` over
/// `{b + n, n + 1}`.
fn regularized_past_poles(
  upper: &Expr,
  lower: &[Expr],
  z: &Expr,
) -> Result<Option<Expr>, InterpreterError> {
  let Expr::List(upper) = upper else {
    return Ok(None);
  };
  let Some(n) = lower
    .iter()
    .filter_map(|b| match b {
      Expr::Integer(b @ -200..=0) => Some(1 - b),
      _ => None,
    })
    .max()
  else {
    return Ok(None);
  };
  let ev = crate::evaluator::evaluate_expr_to_expr;
  let shift = |e: &Expr| ev(&plus2(e.clone(), Expr::Integer(n)));
  let mut factors = vec![pow2(z.clone(), Expr::Integer(n))];
  for a in upper {
    factors.extend((0..n).map(|k| plus2(a.clone(), Expr::Integer(k))));
  }
  let mut above = upper.iter().map(shift).collect::<Result<Vec<_>, _>>()?;
  let mut below = lower.iter().map(shift).collect::<Result<Vec<_>, _>>()?;
  below.push(Expr::Integer(n + 1));
  // The 1 above cancels one below (the pole that gave `n`).
  match below.iter().position(|b| matches!(b, Expr::Integer(1))) {
    Some(k) => {
      below.remove(k);
    }
    None => above.push(Expr::Integer(1)),
  }
  if above.is_empty()
    && let [b] = &below[..]
  {
    let head = if n == 1 {
      "Hypergeometric0F1"
    } else {
      "Hypergeometric0F1Regularized"
    };
    factors.push(call(head, vec![b.clone(), z.clone()]));
    return ev(&times(factors)).map(Some);
  }
  let named = |head: &str| {
    call(
      head,
      vec![
        Expr::List(above.clone().into()),
        Expr::List(below.clone().into()),
        z.clone(),
      ],
    )
  };
  if below.iter().all(|b| matches!(b, Expr::Integer(_))) {
    factors.push(named("HypergeometricPFQ"));
    factors.extend(
      below
        .iter()
        .map(|b| pow2(call1("Gamma", b.clone()), Expr::Integer(-1))),
    );
  } else {
    factors.push(named("HypergeometricPFQRegularized"));
  }
  ev(&times(factors)).map(Some)
}

pub fn hypergeometric_pfq_regularized_ast(
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  if args.len() != 3 {
    return Err(InterpreterError::EvaluationError(
      "HypergeometricPFQRegularized expects exactly 3 arguments".into(),
    ));
  }

  let b_list = match &args[1] {
    Expr::List(v) => v.clone(),
    _ => {
      return Ok(unevaluated("HypergeometricPFQRegularized", args));
    }
  };

  if let Some(value) = regularized_past_poles(&args[0], &b_list, &args[2])? {
    return Ok(value);
  }

  // Try to evaluate the underlying HypergeometricPFQ first
  let pfq_result = hypergeometric_pfq_ast(args)?;

  // If it stays symbolic, return regularized form
  match &pfq_result {
    Expr::FunctionCall { name, .. } if name == "HypergeometricPFQ" => {
      return Ok(unevaluated("HypergeometricPFQRegularized", args));
    }
    _ => {}
  }

  // Handle Infinity result (either symbolic `Infinity` or float ∞).
  let pfq_is_infinity = match &pfq_result {
    Expr::Identifier(s) if s == "Infinity" || s == "ComplexInfinity" => true,
    Expr::Real(x) if x.is_infinite() => true,
    _ => false,
  };
  if pfq_is_infinity {
    // Check if any denominator Gamma is infinite (non-positive integer b)
    let mut has_pole = false;
    for b_expr in &b_list {
      if let Some(n) = expr_to_f64_real(b_expr)
        && n <= 0.0
        && n.fract() == 0.0
      {
        has_pole = true;
        break;
      }
    }
    if has_pole {
      // The regularized form is a finite limit. Try a direct series sum
      // starting from the first index where every 1/Γ(b_j + n) is finite.
      if let Some(result) =
        try_pfq_regularized_with_b_poles(&args[0], &b_list, &args[2])
      {
        return Ok(result);
      }
      return Ok(unevaluated("HypergeometricPFQRegularized", args));
    }
    return Ok(pfq_result);
  }

  // Check if any argument is Real (to decide numeric vs symbolic evaluation)
  let has_real = matches!(&pfq_result, Expr::Real(_))
    || b_list.iter().any(|e| matches!(e, Expr::Real(_)));

  // Try numeric path: if pfq_result is numeric and all b values yield numeric gamma
  if has_real
    && let Some(pfq_val) = match &pfq_result {
      Expr::Real(x) => Some(*x),
      Expr::Integer(n) => Some(*n as f64),
      Expr::Identifier(s) if s == "Infinity" => Some(f64::INFINITY),
      _ => None,
    }
  {
    // Compute product of Gamma[b_i] numerically
    let b_vals: Option<Vec<f64>> = b_list
      .iter()
      .map(|e| match e {
        Expr::Real(x) => Some(*x),
        Expr::Integer(n) => Some(*n as f64),
        Expr::FunctionCall { name, args }
          if name == "Rational" && args.len() == 2 =>
        {
          if let (Expr::Integer(n), Expr::Integer(d)) = (&args[0], &args[1]) {
            Some(*n as f64 / *d as f64)
          } else {
            None
          }
        }
        _ => None,
      })
      .collect();

    if let Some(b_vals) = b_vals {
      let mut gamma_prod = 1.0_f64;
      for bv in &b_vals {
        gamma_prod *= gamma_fn(*bv);
      }
      if gamma_prod.is_infinite() {
        return Ok(Expr::Integer(0)); // 1/Γ(pole) = 0 for regularization
      }
      let result = pfq_val / gamma_prod;
      if result.is_infinite() {
        return Ok(id_expr("Infinity"));
      }
      return Ok(Expr::Real(result));
    }
  }

  // Symbolic path: construct the division
  let mut gamma_product = Expr::Integer(1);
  for b_expr in &b_list {
    let gamma_val = gamma_ast(std::slice::from_ref(b_expr))?;
    gamma_product = crate::evaluator::evaluate_expr_to_expr(&times2(
      gamma_product,
      gamma_val,
    ))?;
  }

  crate::evaluator::evaluate_expr_to_expr(&div2(pfq_result, gamma_product))
}

/// Hypergeometric2F1Regularized[a, b, c, z] = HypergeometricPFQRegularized[{a,b},{c},z]
pub fn hypergeometric_2f1_regularized_ast(
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  if args.len() != 4 {
    return Ok(unevaluated("Hypergeometric2F1Regularized", args));
  }
  // The first two parameters are interchangeable and go in order.
  if crate::functions::list_helpers_ast::canonical_cmp(&args[0], &args[1])
    == std::cmp::Ordering::Greater
  {
    let mut ordered = args.to_vec();
    ordered.swap(0, 1);
    return hypergeometric_2f1_regularized_ast(&ordered);
  }
  let a = args[0].clone();
  let b = args[1].clone();
  let c = args[2].clone();
  let z = args[3].clone();

  // Non-positive integer c = -m: route through the DLMF identity
  //   2F1Reg(a, b; -m; z)
  //     = (a)_{m+1} (b)_{m+1} / (m+1)! · z^{m+1}
  //       · 2F1(a + m + 1, b + m + 1; m + 2; z)
  // (https://dlmf.nist.gov/15.4.E1). The plain pFq series in the
  // general path drops the k ≤ m terms because Γ(c + k) has poles, so
  // attempting that path with c = -m loses the finite limit.
  if let Expr::Integer(c_i) = &c
    && *c_i <= 0
    && let Some(result) =
      hypergeometric_2f1_regularized_non_positive_c(&a, &b, *c_i, &z)?
  {
    return Ok(result);
  }

  let pfq_args =
    vec![Expr::List(vec![a, b].into()), Expr::List(vec![c].into()), z];
  let result = hypergeometric_pfq_regularized_ast(&pfq_args)?;

  // If the result stayed as HypergeometricPFQRegularized, convert back to 2F1 form
  if let Expr::FunctionCall { name, .. } = &result
    && name == "HypergeometricPFQRegularized"
  {
    return Ok(unevaluated("Hypergeometric2F1Regularized", args));
  }

  Ok(result)
}

/// 2F1Reg(a, b; -m; z) via the DLMF non-positive-c identity. `c_i` is
/// the integer value of c (≤ 0, so m = -c_i ≥ 0). Returns `Ok(None)`
/// if the closed form can't be assembled (e.g. m is unreasonably large),
/// in which case the caller falls back to the general pFq path.
fn hypergeometric_2f1_regularized_non_positive_c(
  a: &Expr,
  b: &Expr,
  c_i: i128,
  z: &Expr,
) -> Result<Option<Expr>, InterpreterError> {
  // m = -c, so c = -m. The shift is m + 1.
  let m = -c_i;
  // Guard against unreasonable shifts that would balloon the expression.
  // k! overflows i128 at k=34, so m > 32 is a problem.
  if !(0..=32).contains(&m) {
    return Ok(None);
  }
  let shift = m + 1;

  // Pochhammer (a)_{m+1} as a Times product of (a, a+1, ..., a+m).
  let pochhammer = |x: &Expr| -> Expr {
    let factors: Vec<Expr> = (0..shift)
      .map(|k| {
        if k == 0 {
          x.clone()
        } else {
          plus2(x.clone(), Expr::Integer(k))
        }
      })
      .collect();
    if factors.len() == 1 {
      factors.into_iter().next().unwrap()
    } else {
      times(factors)
    }
  };

  let poch_a = pochhammer(a);
  let poch_b = pochhammer(b);
  // (m+1)! as an Integer (m ≤ 32 keeps this in i128 range).
  let mut factorial: i128 = 1;
  for k in 2..=shift {
    factorial *= k;
  }
  let inv_factorial =
    call("Rational", vec![Expr::Integer(1), Expr::Integer(factorial)]);

  // z^{m+1}
  let z_pow = pow2(z.clone(), Expr::Integer(shift));

  // 2F1(a + m + 1, b + m + 1; m + 2; z)
  let inner_a = plus2(a.clone(), Expr::Integer(shift));
  let inner_b = plus2(b.clone(), Expr::Integer(shift));
  let inner_c = Expr::Integer(shift + 1);
  let inner_2f1 = call(
    "Hypergeometric2F1",
    vec![inner_a, inner_b, inner_c, z.clone()],
  );

  let product = times(vec![poch_a, poch_b, inv_factorial, z_pow, inner_2f1]);
  Ok(Some(crate::evaluator::evaluate_expr_to_expr(&product)?))
}

/// Hypergeometric1F1[a, b, z] - Kummer's confluent hypergeometric function
fn is_half(expr: &Expr) -> bool {
  match expr {
    Expr::FunctionCall { name, args }
      if name == "Rational" && args.len() == 2 =>
    {
      matches!(&args[0], Expr::Integer(1))
        && matches!(&args[1], Expr::Integer(2))
    }
    Expr::BinaryOp {
      op: BinaryOperator::Divide,
      left,
      right,
    } => {
      matches!(left.as_ref(), Expr::Integer(1))
        && matches!(right.as_ref(), Expr::Integer(2))
    }
    _ => false,
  }
}

/// An Integer or Rational as a reduced BigInt fraction (positive
/// denominator).
fn expr_fraction_big(e: &Expr) -> Option<(BigInt, BigInt)> {
  match e {
    Expr::Integer(n) => Some((BigInt::from(*n), BigInt::from(1))),
    Expr::BigInteger(n) => Some((n.clone(), BigInt::from(1))),
    Expr::FunctionCall { name, args }
      if name == "Rational" && args.len() == 2 =>
    {
      let part = |x: &Expr| match x {
        Expr::Integer(n) => Some(BigInt::from(*n)),
        Expr::BigInteger(n) => Some(n.clone()),
        _ => None,
      };
      Some((part(&args[0])?, part(&args[1])?))
    }
    _ => None,
  }
}

/// Integer polynomials P and Q such that the beta-integral reduction is
/// (P(z) Exp[z] + Q(z))/z^(b-1), before multiplication by 1/Beta[a,b-a].
/// Share the exact recurrence between rational and symbolic arguments.
fn hypergeometric1f1_integer_polynomials(
  a: i128,
  b: i128,
) -> (Vec<BigInt>, Vec<BigInt>) {
  let size = (b - 1) as usize;
  let mut exponential = vec![BigInt::from(0); size];
  let mut constant = exponential.clone();
  let mut p = vec![BigInt::from(1)];
  let mut q = BigInt::from(-1);
  for n in 0..size {
    if n > 0 {
      for c in &mut p {
        *c *= -(n as i128);
      }
      p.push(BigInt::from(1));
      q *= -(n as i128);
    }
    if n < (a - 1) as usize {
      continue;
    }
    let k = n as i128 - a + 1;
    let coefficient = crate::functions::binomial_coeff_big(b - a - 1, k)
      * BigInt::from(if k % 2 == 0 { 1 } else { -1 });
    let offset = size - 1 - n;
    for (i, c) in p.iter().enumerate() {
      exponential[offset + i] += &coefficient * c;
    }
    constant[offset] += &coefficient * &q;
  }
  (exponential, constant)
}

fn hypergeometric1f1_symbolic_z(
  a: i128,
  b: i128,
  z: &Expr,
) -> Result<Expr, InterpreterError> {
  let (p, q) = hypergeometric1f1_integer_polynomials(a, b);
  let eval = crate::evaluator::evaluate_function_call_ast;
  let exp = eval("Power", &[id_expr("E"), z.clone()])?;
  let mut terms = Vec::new();
  for (coefficients, factor) in [(&p, exp), (&q, Expr::Integer(1))] {
    for (i, c) in coefficients.iter().enumerate() {
      if *c != BigInt::from(0) {
        terms.push(eval(
          "Times",
          &[
            bigint_to_expr(c.clone()),
            factor.clone(),
            eval("Power", &[z.clone(), Expr::Integer(i as i128)])?,
          ],
        )?);
      }
    }
  }
  let numerator = eval("Plus", &terms)?;
  let (beta_num, beta_den) = beta_parts_big(a, b - a);
  eval(
    "Times",
    &[
      eval(
        "Rational",
        &[bigint_to_expr(beta_den), bigint_to_expr(beta_num)],
      )?,
      numerator,
      eval("Power", &[z.clone(), Expr::Integer(1 - b)])?,
    ],
  )
}

/// `1F1[a, b, z]` for integers `1 ≤ a < b` at a rational `z ≠ 0` (see the
/// caller), built as `A·E^z + C` and shaped like wolframscript's result:
/// the content comes out so that the `E^|z|` coefficient inside is a
/// positive integer — `2*(-1 + Sqrt[E])`, `-4*(-2 + Sqrt[E])` — and a
/// negative `z` puts everything over `E^|z|`: `(-1 + E)/E`.
fn hypergeometric1f1_rational_z(
  a: i128,
  b: i128,
  zp: &BigInt,
  zq: &BigInt,
  z: &Expr,
) -> Result<Expr, InterpreterError> {
  type Rat = (BigInt, BigInt);
  let reduce = |(n, d): Rat| -> Rat {
    let (n, d) = rat_reduce_bigint(&n, &d);
    if d < BigInt::from(0) {
      (-n, -d)
    } else {
      (n, d)
    }
  };
  let add = |x: &Rat, y: &Rat| reduce((&x.0 * &y.1 + &y.0 * &x.1, &x.1 * &y.1));
  let mul = |x: &Rat, y: &Rat| reduce((&x.0 * &y.0, &x.1 * &y.1));
  let int = |n: i128| -> Rat { (BigInt::from(n), BigInt::from(1)) };
  let zr: Rat = reduce((zp.clone(), zq.clone()));
  let (p, q) = hypergeometric1f1_integer_polynomials(a, b);
  let evaluate_polynomial = |coefficients: &[BigInt]| {
    coefficients.iter().rev().fold(int(0), |value, c| {
      add(&mul(&value, &zr), &(c.clone(), BigInt::from(1)))
    })
  };
  let mut inverse_power = int(1);
  for _ in 0..b - 1 {
    inverse_power = mul(&inverse_power, &reduce((zr.1.clone(), zr.0.clone())));
  }
  let (beta_num, beta_den) = beta_parts_big(a, b - a);
  let prefactor = mul(&reduce((beta_den, beta_num)), &inverse_power);
  let (e_coef, c_coef) = (
    mul(&evaluate_polynomial(&p), &prefactor),
    mul(&evaluate_polynomial(&q), &prefactor),
  );

  let eval = crate::evaluator::evaluate_function_call_ast;
  let rat_expr = |(n, d): &Rat| -> Result<Expr, InterpreterError> {
    if *d == BigInt::from(1) {
      Ok(bigint_to_expr(n.clone()))
    } else {
      eval(
        "Rational",
        &[bigint_to_expr(n.clone()), bigint_to_expr(d.clone())],
      )
    }
  };
  let negative_z = *zp < BigInt::from(0);
  // E^|z|: A·E^z + C is (A + C·E^|z|)/E^|z| for a negative z.
  let abs_z = eval("Abs", std::slice::from_ref(z))?;
  let exp_abs = eval("Power", &[id_expr("E"), abs_z])?;
  // (constant part, E^|z| part) of the numerator.
  let (lead, with_exp) = if negative_z {
    (e_coef, c_coef)
  } else {
    (c_coef, e_coef)
  };
  let zero = BigInt::from(0);
  let numerator = if with_exp.0 == zero {
    rat_expr(&lead)?
  } else if lead.0 == zero {
    eval("Times", &[rat_expr(&with_exp)?, exp_abs.clone()])?
  } else {
    // Content g with the sign of the E^|z| coefficient: g·(c' + e'·E^|z|).
    let den = {
      let g = gcd_bigint(&lead.1, &with_exp.1);
      &lead.1 / &g * &with_exp.1
    };
    let (ln, en) = (
      &lead.0 * (&den / &lead.1),
      &with_exp.0 * (&den / &with_exp.1),
    );
    let mut h = gcd_bigint(&ln, &en);
    if en < zero {
      h = -h;
    }
    let inner = eval(
      "Plus",
      &[
        bigint_to_expr(&ln / &h),
        eval("Times", &[bigint_to_expr(&en / &h), exp_abs.clone()])?,
      ],
    )?;
    let g = rat_expr(&reduce((h, den)))?;
    eval("Times", &[g, inner])?
  };
  if negative_z {
    eval(
      "Times",
      &[numerator, eval("Power", &[exp_abs, Expr::Integer(-1)])?],
    )
  } else {
    Ok(numerator)
  }
}

/// Whether a hypergeometric function of numeric parameters, none of which
/// cancels and none of which makes it a polynomial, is asked for at infinity:
/// it has no value there.
fn stays_at_infinity(upper: &[Expr], lower: &[Expr], z: &Expr) -> bool {
  crate::functions::calculus_ast::is_nonfinite_result(z)
    && !matches!(z, Expr::Identifier(name) if name == "Indeterminate")
    && upper
      .iter()
      .chain(lower)
      .all(crate::functions::predicate_ast::is_numeric_q)
    && !(upper.is_empty() && lower.is_empty())
    && !upper.iter().any(|a| {
      lower.iter().any(|b| crate::evaluator::expr_equal(a, b))
        || matches!(a, Expr::Integer(n) if *n <= 0)
    })
}

pub fn hypergeometric1f1_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  hypergeometric1f1_impl(args, false)
}

fn hypergeometric1f1_impl(
  args: &[Expr],
  collect_linear_content: bool,
) -> Result<Expr, InterpreterError> {
  if args.len() != 3 {
    return Err(InterpreterError::EvaluationError(
      "Hypergeometric1F1 expects exactly 3 arguments".into(),
    ));
  }

  if stays_at_infinity(&args[..1], &args[1..2], &args[2]) {
    return Ok(unevaluated("Hypergeometric1F1", args));
  }
  // A polynomial goes there with its leading term, `(-1)^n x^n` over
  // positive numbers.
  if let (Expr::Integer(a), Expr::Integer(b)) = (&args[0], &args[1])
    && *a <= 0
    && *b > 0
    && crate::functions::calculus_ast::is_nonfinite_result(&args[2])
    && !matches!(&args[2], Expr::Identifier(s) if s == "Indeterminate")
  {
    let leading = pow2(args[2].clone(), Expr::Integer(-a));
    return crate::evaluator::evaluate_expr_to_expr(&times2(
      Expr::Integer(if a % 2 == 0 { 1 } else { -1 }),
      leading,
    ));
  }

  // A zero lower parameter is singular even at z=0, except at a=0.
  if is_expr_zero(&args[1]) && is_expr_zero(&args[2]) && !is_expr_zero(&args[0])
  {
    return Ok(id_expr("Indeterminate"));
  }
  // 1F1[a, b, 0] = 1
  if is_expr_zero(&args[2]) {
    return Ok(if args.iter().any(|arg| matches!(arg, Expr::Real(_))) {
      Expr::Real(1.0)
    } else {
      Expr::Integer(1)
    });
  }

  let integer_parameter = |expr: &Expr| -> Option<BigInt> {
    use num_traits::FromPrimitive;
    match expr {
      Expr::Integer(n) => Some(BigInt::from(*n)),
      Expr::BigInteger(n) => Some(n.clone()),
      Expr::Real(n) if n.is_finite() && n.fract() == 0.0 => {
        BigInt::from_f64(*n)
      }
      _ => None,
    }
  };
  if let Some(b) = integer_parameter(&args[1])
    && b <= BigInt::from(0)
    && crate::functions::predicate_ast::is_numeric_q(&args[0])
  {
    let terminates_before_pole = integer_parameter(&args[0])
      .is_some_and(|a| a <= BigInt::from(0) && a >= b);
    if !terminates_before_pole {
      return Ok(id_expr("ComplexInfinity"));
    }
  }

  // Preserve the existing arbitrary-precision-zero convention; exact and
  // machine zero parameters use the shared terminating polynomial below.
  if is_expr_zero(&args[0])
    && is_expr_zero(&args[1])
    && matches!(&args[2], Expr::BigFloat(_, _))
  {
    return Ok(Expr::Real(1.0));
  }

  // 1F1[a, a, z] = E^z (the (a)_n factors cancel). Use Exp to trigger the
  // numeric-path evaluation when z is real and threading over lists.
  // A non-positive integer a is excluded: there the series terminates first,
  // giving a truncated-exponential polynomial (e.g. 1F1[-2, -2, z] =
  // 1 + z + z^2/2), handled by the terminating-series branch below.
  if expr_to_string(&args[0]) == expr_to_string(&args[1])
    && integer_parameter(&args[0]).is_none_or(|n| n > BigInt::from(0))
  {
    let exp_call = call1("Exp", args[2].clone());
    return crate::evaluator::evaluate_expr_to_expr(&exp_call);
  }

  // Kummer identity: 1F1[1/2, 1, z] = E^(z/2) * BesselI[0, z/2].
  if is_half(&args[0]) && matches!(&args[1], Expr::Integer(1)) {
    let z = &args[2];
    let half_z = div2(z.clone(), Expr::Integer(2));
    let exp_part = pow2(const_expr("E"), half_z.clone());
    let bessel = call("BesselI", vec![Expr::Integer(0), half_z]);
    return crate::evaluator::evaluate_function_call_ast(
      "Times",
      &[exp_part, bessel],
    );
  }

  // Identity: 1F1[1, 1/2, z] = 1 + E^z · √π · √z · Erf[√z].
  // Skip for machine-precision numeric z; the series/numeric path below
  // produces a plain Real there, matching wolframscript.
  if matches!(&args[0], Expr::Integer(1))
    && is_half(&args[1])
    && !matches!(&args[2], Expr::Real(_) | Expr::BigFloat(_, _))
  {
    let z = &args[2];
    let exp_z = pow2(const_expr("E"), z.clone());
    let sqrt_pi = call1("Sqrt", const_expr("Pi"));
    let sqrt_z = call1("Sqrt", z.clone());
    let erf = call1("Erf", sqrt_z.clone());
    let product = crate::evaluator::evaluate_function_call_ast(
      "Times",
      &[exp_z, sqrt_pi, sqrt_z, erf],
    )?;
    return crate::evaluator::evaluate_function_call_ast(
      "Plus",
      &[Expr::Integer(1), product],
    );
  }

  // Terminating series: 1F1[-n, b, z] for a non-positive integer first
  // argument `a = -n` is a degree-n polynomial in z,
  //   Σ_{k=0}^n (a)_k / ((b)_k · k!) · z^k,
  // valid for any b that is not a non-positive integer in (-n, 0] (which would
  // make a (b)_k factor vanish). Computed directly term-by-term so it also
  // works for symbolic b, e.g. 1F1[-1, b, x] = 1 - x/b. (The a == b case is
  // E^z and was already handled above.)
  if let Some(a_i) = integer_parameter(&args[0])
    .and_then(|n| num_traits::ToPrimitive::to_i128(&n))
    && a_i <= 0
    && !integer_parameter(&args[1])
      .is_some_and(|b| b <= BigInt::from(0) && b > BigInt::from(a_i))
  {
    let neg_n = a_i;
    let n = -neg_n;
    let b = integer_parameter(&args[1])
      .map_or_else(|| args[1].clone(), bigint_to_expr);
    let z = &args[2];
    let inexact_parameters =
      args.iter().any(|arg| matches!(arg, Expr::Real(_)));
    let numeric_z = crate::functions::predicate_ast::is_numeric_q(z);
    let mut terms: Vec<Expr> = Vec::new();
    let mut poch_a = BigInt::from(1); // (a)_0 = 1
    let mut k_fact = BigInt::from(1); // 0! = 1
    for k in 0..=n {
      if k > 0 {
        poch_a *= neg_n + (k - 1);
        k_fact *= k;
      }
      // term = (a)_k · z^k / (k! · (b)_k). The evaluator reduces the integer
      // ratio and the (b)_k product (numeric or symbolic).
      let mut factors: Vec<Expr> = vec![bigint_to_expr(poch_a.clone())];
      if k > 0 {
        factors.push(crate::evaluator::evaluate_function_call_ast(
          "Power",
          &[bigint_to_expr(k_fact.clone()), Expr::Integer(-1)],
        )?);
        for j in 0..k {
          let factor = if j == 0 {
            b.clone()
          } else {
            crate::evaluator::evaluate_function_call_ast(
              "Plus",
              &[b.clone(), Expr::Integer(j)],
            )?
          };
          factors.push(crate::evaluator::evaluate_function_call_ast(
            "Power",
            &[factor, Expr::Integer(-1)],
          )?);
        }
      }
      let mut coefficient = if factors.len() == 1 {
        factors.into_iter().next().unwrap()
      } else {
        crate::evaluator::evaluate_function_call_ast("Times", &factors)?
      };
      if inexact_parameters && let Some(value) = try_eval_to_f64(&coefficient) {
        coefficient = if numeric_z {
          Expr::Real(value)
        } else {
          crate::evaluator::evaluate_function_call_ast(
            "SetPrecision",
            &[
              Expr::Real(value),
              Expr::Real(f64::MANTISSA_DIGITS as f64 / 10.0_f64.log2()),
            ],
          )?
        };
      }
      let term = if k == 0 {
        coefficient
      } else {
        let z_power = crate::evaluator::evaluate_function_call_ast(
          "Power",
          &[z.clone(), Expr::Integer(k)],
        )?;
        crate::evaluator::evaluate_function_call_ast(
          "Times",
          &[coefficient, z_power],
        )?
      };
      terms.push(term);
    }
    return crate::evaluator::evaluate_function_call_ast("Plus", &terms);
  }

  // Closed form for 1F1[positive integer a > b, positive integer b, z]
  // via Kummer's transformation:
  //   1F1[a, b, z] = E^z · 1F1[b - a, b, -z]
  // The right-hand side has a negative integer first argument, so its
  // series terminates after `a - b` terms — we compute that polynomial
  // exactly using BigInt arithmetic, multiply by E^z, and return.
  //
  // Skip the immediate `a = b+1` case so the tighter `((b+z)/b)·E^z`
  // form below stays in effect.
  if let (Expr::Integer(a_i), Expr::Integer(b_i)) = (&args[0], &args[1])
    && *a_i >= 1
    && *b_i >= 1
    && *a_i > *b_i + 1
    && *a_i - *b_i <= 30
  {
    let n = *a_i - *b_i; // positive
    let b = *b_i;
    let z = &args[2];
    fn fact(n: i128) -> BigInt {
      let mut acc = BigInt::from(1);
      for i in 2..=n {
        acc *= i;
      }
      acc
    }
    // 1F1[-n, b, -z] = Σ_{k=0}^n n! / ((n-k)! · (b)_k · k!) · z^k
    // (b)_k = b · (b+1) · … · (b+k-1)
    let n_fact = fact(n);
    let mut terms: Vec<Expr> = Vec::with_capacity((n + 1) as usize);
    let mut b_pochhammer = BigInt::from(1);
    let mut k_fact = BigInt::from(1);
    for k in 0..=n {
      if k > 0 {
        b_pochhammer *= b + k - 1;
        k_fact *= k;
      }
      let denom = fact(n - k) * &b_pochhammer * &k_fact;
      // coeff = n! / denom (reduce GCD).
      let (cn, cd) = rat_reduce_bigint(&n_fact, &denom);
      let z_pow = if k == 0 {
        Expr::Integer(1)
      } else if k == 1 {
        z.clone()
      } else {
        crate::evaluator::evaluate_function_call_ast(
          "Power",
          &[z.clone(), Expr::Integer(k)],
        )?
      };
      let coeff_expr = if cd == BigInt::from(1) {
        bigint_to_expr(cn)
      } else {
        crate::evaluator::evaluate_function_call_ast(
          "Rational",
          &[bigint_to_expr(cn), bigint_to_expr(cd)],
        )?
      };
      let term = if matches!(coeff_expr, Expr::Integer(1)) {
        z_pow
      } else if matches!(z_pow, Expr::Integer(1)) {
        coeff_expr
      } else {
        crate::evaluator::evaluate_function_call_ast(
          "Times",
          &[coeff_expr, z_pow],
        )?
      };
      terms.push(term);
    }
    let polynomial =
      crate::evaluator::evaluate_function_call_ast("Plus", &terms)?;
    let exp_part = crate::evaluator::evaluate_function_call_ast(
      "Power",
      &[id_expr("E"), z.clone()],
    )?;
    return crate::evaluator::evaluate_function_call_ast(
      "Times",
      &[exp_part, polynomial],
    );
  }

  // Closed form: 1F1[b+1, b, z] = ((b + z) / b) · E^z for positive integer b.
  // (Subset of the a > b case above, but with a tighter form.)
  if let (Expr::Integer(a_i), Expr::Integer(b_i)) = (&args[0], &args[1])
    && *b_i >= 1
    && *a_i == *b_i + 1
  {
    let b_int = *b_i;
    let z = &args[2];
    let ratio = plus(vec![
      Expr::Integer(1),
      div2(z.clone(), Expr::Integer(b_int)),
    ]);
    // PFQ collects the linear polynomial's denominator; 1F1 retains
    // its unit constant term. Both use the same Kummer reduction.
    let ratio = if collect_linear_content {
      crate::functions::polynomial_ast::together_ast(&[ratio])?
    } else {
      ratio
    };
    let exp_z = pow(id_expr("E"), z.clone());
    let prod = times2(ratio, exp_z);
    return crate::evaluator::evaluate_expr_to_expr(&prod);
  }

  // Closed form for 1F1[positive integer a, positive integer b, rational z]
  // with 1 ≤ a < b. Uses the integral representation
  //   1F1[a, b, z] = Γ(b)/(Γ(a)·Γ(b-a))
  //                  · Σ_{k=0}^{b-a-1} (-1)^k · C(b-a-1, k) · I_{a-1+k}(z)
  // where I_n(z) = ∫_0^1 t^n · e^(zt) dt = (P_n(z)·e^z + Q_n) / z^(n+1)
  // with the recurrence P_n = z^n − n·P_{n-1}, P_0 = 1, Q_n = −n·Q_{n-1},
  // Q_0 = −1. The result is A·E^z + C with rational A and C.
  if let (Expr::Integer(a_i), Expr::Integer(b_i)) = (&args[0], &args[1])
    && *a_i >= 1
    && *b_i > *a_i
    && *b_i <= 30
  {
    if let Some((zp, zq)) = expr_fraction_big(&args[2])
      && zp != BigInt::from(0)
    {
      return hypergeometric1f1_rational_z(*a_i, *b_i, &zp, &zq, &args[2]);
    }
    if !crate::functions::math_ast::contains_float(&args[2]) {
      return hypergeometric1f1_symbolic_z(*a_i, *b_i, &args[2]);
    }
  }

  // Closed form for 1F1[positive integer a, 1, z]:
  //   E^z * Σ_{k=0}^{a-1} Binomial[a-1, k] z^k / k!
  // (Kummer's transformation plus the Laguerre identity 1F1[-n, 1, z] = L_n(z)
  // — folding the Laguerre polynomial back into its explicit form.)
  if let (Expr::Integer(a), Expr::Integer(b)) = (&args[0], &args[1])
    && *a >= 1
    && *b == 1
    && *a <= 34
  {
    let n = (*a - 1) as u32;
    let z = &args[2];
    let mut terms: Vec<Expr> = Vec::with_capacity((n + 1) as usize);
    // Binomial[n, k] / k! = (n! / k!) / (k! (n-k)!).
    // This (numer, denom) separation overflows above n=33.
    let mut numer: i128 = 1;
    for i in 2..=n {
      numer *= i as i128;
    }
    let mut denom = numer;
    for k in 0..=n {
      // numer(k) = n! / k! = (n! / (k-1)!) / k = numer(k-1) / k
      // denom(k) = k! (n-k)! = (k-1)! k (n-k+1)! / (n-k+1) = denom(k-1) k / (n-k+1)
      if k > 0 {
        numer /= k as i128;
        denom /= (n - k + 1) as i128;
        denom *= k as i128;
      }
      let coeff = rat_reduce(numer, denom);
      let z_pow = if k == 0 {
        Expr::Integer(1)
      } else if k == 1 {
        z.clone()
      } else {
        // Evaluate Power[z, k] eagerly so a numeric `z` collapses to its
        // value here instead of leaving `Times[3, Power[2, 2]]` in the
        // result. `evaluate_function_call_ast` does not descend into args.
        crate::evaluator::evaluate_function_call_ast(
          "Power",
          &[z.clone(), Expr::Integer(k as i128)],
        )?
      };
      let term = match coeff {
        (1, 1) => z_pow,
        (num, 1) => crate::evaluator::evaluate_function_call_ast(
          "Times",
          &[Expr::Integer(num), z_pow],
        )?,
        (num, den) => {
          let rat = make_rational(num, den);
          crate::evaluator::evaluate_function_call_ast("Times", &[rat, z_pow])?
        }
      };
      terms.push(term);
    }
    let polynomial =
      crate::evaluator::evaluate_function_call_ast("Plus", &terms)?;
    let exp_part = crate::evaluator::evaluate_function_call_ast(
      "Exp",
      std::slice::from_ref(z),
    )?;
    return crate::evaluator::evaluate_function_call_ast(
      "Times",
      &[exp_part, polynomial],
    );
  }

  // Numeric evaluation
  let a_val = expr_to_f64(&args[0]);
  let b_val = expr_to_f64(&args[1]);
  let z_val = expr_to_f64(&args[2]);

  if let (Some(a), Some(b), Some(z)) = (a_val, b_val, z_val) {
    let has_real = matches!(&args[0], Expr::Real(_))
      || matches!(&args[1], Expr::Real(_))
      || matches!(&args[2], Expr::Real(_));
    if has_real {
      return Ok(Expr::Real(hypergeometric_1f1(a, b, z)));
    }
  }

  // Complex numeric evaluation when at least one arg is inexact and all
  // args reduce to a complex `(re, im)` pair. Computes the series in
  // double-precision complex arithmetic — same convergence rules as the
  // real path.
  let any_inexact = args.iter().any(|a| {
    matches!(a, Expr::Real(_) | Expr::BigFloat(_, _))
      || try_extract_complex_float(a).is_some_and(|(_, im)| im != 0.0)
  });
  if any_inexact
    && let (Some(a), Some(b), Some(z)) = (
      try_extract_complex_float(&args[0]),
      try_extract_complex_float(&args[1]),
      try_extract_complex_float(&args[2]),
    )
  {
    let inexact_marker = matches!(&args[0], Expr::Real(_))
      || matches!(&args[1], Expr::Real(_))
      || matches!(&args[2], Expr::Real(_))
      || a.1 != 0.0
      || b.1 != 0.0
      || z.1 != 0.0;
    if inexact_marker {
      let (re, im) = hypergeometric_1f1_complex(a, b, z);
      return Ok(build_complex_float_expr(re, im));
    }
  }

  if let Some(form) =
    elementary_hypergeometric(&args[..1], &args[1..2], &args[2])
  {
    return Ok(form);
  }
  Ok(unevaluated("Hypergeometric1F1", args))
}

/// Accurate real U(a, b, z) for `b` a positive integer (b = n + 1, n ≥ 0)
/// and `z > 0`, using the cancellation-free Tricomi logarithmic series
/// (DLMF 13.2.9). The general connection formula
/// `hypergeometric_u_nonint` suffers catastrophic cancellation at integer
/// `b`; this series does not.
///
/// Returns `None` when the assumptions (positive-integer `b`, `z > 0`) do
/// not hold, so callers can fall back to the general routine.
fn hypergeometric_u_pos_int_b(a: f64, b: f64, z: f64) -> Option<f64> {
  let n_round = (b - 1.0).round();
  if (b - 1.0 - n_round).abs() > 1e-9 || n_round < 0.0 || z <= 0.0 {
    return None;
  }
  // Every branch below sums O(n) terms.
  if n_round > 100_000.0 {
    return None;
  }
  let n = n_round as i64; // b = n + 1

  // Polynomial case: a is a non-positive integer → U is a finite sum, exact.
  // Handled by the general series below as well, but the log-series needs
  // ψ(a+k) which is singular when a is a non-positive integer, so route
  // those through the Kummer-based closed form instead.
  let a_is_nonpos_int = (a - a.round()).abs() < 1e-12 && a <= 0.0;

  if a_is_nonpos_int {
    // a = -mm (mm ≥ 0): U(-mm, n+1, z) = (-1)^mm · mm! · L_mm^{(n)}(z),
    // a finite polynomial (no cancellation):
    //   L_mm^{(n)}(z) = Σ_{j=0}^{mm} (-1)^j C(mm+n, mm-j) z^j / j!
    let mm = (-a).round() as i64;
    // A polynomial of astronomical degree is not summed term by term.
    if mm > 100_000 {
      return None;
    }
    let binom = |top: i64, bot: i64| -> f64 {
      if bot < 0 || bot > top {
        return 0.0;
      }
      let mut r = 1.0;
      for i in 0..bot {
        r = r * (top - i) as f64 / (i + 1) as f64;
      }
      r
    };
    let mut laguerre = 0.0;
    let mut zj = 1.0; // z^j
    let mut jfact = 1.0; // j!
    for j in 0..=mm {
      let sign = if j % 2 == 0 { 1.0 } else { -1.0 };
      laguerre += sign * binom(mm + n, mm - j) * zj / jfact;
      zj *= z;
      jfact *= (j + 1) as f64;
    }
    let mut mm_fact = 1.0;
    for i in 1..=mm {
      mm_fact *= i as f64;
    }
    let sgn = if mm % 2 == 0 { 1.0 } else { -1.0 };
    return Some(sgn * mm_fact * laguerre);
  }

  let lnz = z.ln();
  // First (logarithmic) sum:
  //   S1 = Σ_{k≥0} (a)_k / (k! (n+1)_k) z^k
  //        · (ln z + ψ(a+k) − ψ(1+k) − ψ(1+n+k))
  // Prefactor: (-1)^{n+1} / (n! Γ(a-n)).
  let mut s1 = 0.0;
  // term_k = (a)_k z^k / (k! (n+1)_k)
  let mut term = 1.0;
  for k in 0..2000 {
    let kf = k as f64;
    let psi =
      digamma(a + kf) - digamma(1.0 + kf) - digamma(1.0 + n as f64 + kf);
    let contrib = term * (lnz + psi);
    s1 += contrib;
    // advance term: multiply by (a+k) z / ((k+1)(n+1+k))
    term *= (a + kf) * z / ((kf + 1.0) * (n as f64 + 1.0 + kf));
    if term.abs() < 1e-18 * s1.abs().max(1e-300) && k > 5 {
      break;
    }
  }
  let gamma_a_minus_n = gamma_fn(a - n as f64);
  let n_fact = {
    let mut f = 1.0;
    for i in 1..=n {
      f *= i as f64;
    }
    f
  };
  let sign = if (n + 1) % 2 == 0 { 1.0 } else { -1.0 };
  let part1 = sign / (n_fact * gamma_a_minus_n) * s1;

  // Second (finite) sum (only for n ≥ 1):
  //   S2 = Σ_{k=0}^{n-1} (a-n)_k / ((1-n)_k k!) z^{k-n}
  //   prefactor (n-1)! / Γ(a)
  let mut part2 = 0.0;
  if n >= 1 {
    let mut s2 = 0.0;
    let mut t = z.powf(-(n as f64)); // k=0 term base z^{0-n}, (a-n)_0/((1-n)_0 0!) = 1
    for k in 0..n {
      let kf = k as f64;
      s2 += t;
      // advance: multiply by (a-n+k)/((1-n+k)(k+1)) · z
      let denom = (1.0 - n as f64 + kf) * (kf + 1.0);
      if denom == 0.0 {
        break;
      }
      t *= (a - n as f64 + kf) / denom * z;
    }
    let nm1_fact = {
      let mut f = 1.0;
      for i in 1..n {
        f *= i as f64;
      }
      f
    };
    part2 = nm1_fact / gamma_fn(a) * s2;
  }

  Some(part1 + part2)
}

/// The machine series `pFq(a; b; z)` summed at extended precision when its
/// terms cancel (see [`super::hypergeometric_bigfloat`]); `None` when the
/// double-precision sum is accurate as it is.
fn pfq_f64_if_cancelling(a: &[f64], b: &[f64], z: f64) -> Option<f64> {
  if !super::hypergeometric_bigfloat::pfq_needs_extended(a, b, z) {
    return None;
  }
  super::hypergeometric_bigfloat::pfq_f64(a, b, z)
}

/// Compute 1F1(a, b; z) = Σ (a)_n z^n / ((b)_n n!)
pub fn hypergeometric_1f1(a: f64, b: f64, z: f64) -> f64 {
  if let Some(v) = pfq_f64_if_cancelling(&[a], &[b], z) {
    return v;
  }
  let mut sum = 1.0;
  let mut term = 1.0;

  for n in 0..1000 {
    let nf = n as f64;
    term *= (a + nf) * z / ((b + nf) * (nf + 1.0));
    sum += term;
    if term.abs() < 1e-16 * sum.abs().max(1e-300) {
      break;
    }
  }
  sum
}

/// Compute 1F1(a, b; z) for complex arguments via the same series, in
/// double-precision complex arithmetic. Inputs are `(re, im)` pairs.
pub(crate) fn hypergeometric_1f1_complex(
  a: (f64, f64),
  b: (f64, f64),
  z: (f64, f64),
) -> (f64, f64) {
  hypergeometric_pfq_complex(&[a], &[b], z)
}

/// `U(a, b, z)` of a symbol `z` (or a multiple of one) in closed form: for a
/// natural number `n = b - a - 1` it is
/// `z^-a Sum[Binomial[n, k] Pochhammer[a, k] z^-k, {k, 0, n}]`, and for
/// `b = 2 a` a modified Bessel function of `z/2`.
fn hypergeometric_u_elementary(
  args: &[Expr],
) -> Result<Option<Expr>, InterpreterError> {
  use crate::evaluator::evaluate_expr_to_expr as ev;
  let [a, b, z] = args else {
    return Ok(None);
  };
  let is_multiple_of_symbol = |e: &Expr| {
    let factors =
      crate::functions::polynomial_ast::collect_multiplicative_factors(e);
    let others: Vec<&Expr> = factors
      .iter()
      .filter(|f| !matches!(f, Expr::Integer(_)))
      .collect();
    matches!(others.as_slice(), [symbol @ Expr::Identifier(_)]
      if !crate::functions::predicate_ast::is_numeric_q(symbol))
  };
  if !is_multiple_of_symbol(z)
    || matches!(a, Expr::Integer(..=1))
    || args.iter().any(super::numeric_utils::contains_inexact_real)
  {
    return Ok(None);
  }
  let n = ev(&plus(vec![
    b.clone(),
    times(vec![Expr::Integer(-1), a.clone()]),
    Expr::Integer(-1),
  ]))?;
  let twice = ev(&times(vec![Expr::Integer(2), a.clone()]))?;
  let is_bessel = crate::evaluator::expr_equal(&twice, b);
  let Expr::Integer(n @ 0..=50) = n else {
    if !is_bessel {
      return Ok(None);
    }
    let order = ev(&plus(vec![
      a.clone(),
      crate::functions::math_ast::make_rational(-1, 2),
    ]))?;
    let half = times(vec![
      crate::functions::math_ast::make_rational(1, 2),
      z.clone(),
    ]);
    return ev(&times(vec![
      pow(const_expr("E"), half.clone()),
      pow(z.clone(), times(vec![Expr::Integer(-1), order.clone()])),
      call("BesselK", vec![order, half]),
      pow(call1("Sqrt", const_expr("Pi")), Expr::Integer(-1)),
    ]))
    .map(Some);
  };
  let mut rising = Expr::Integer(1);
  let mut coefficients = Vec::new();
  for k in 0..=n {
    coefficients.push(ev(&times(vec![
      Expr::Integer(crate::functions::binomial_coeff(n, k)),
      rising.clone(),
    ]))?);
    rising = ev(&times(vec![
      rising,
      plus(vec![a.clone(), Expr::Integer(k)]),
    ]))?;
  }
  // Over one denominator for a natural number `a`.
  let over_one = matches!(a, Expr::Integer(_)) && !is_bessel;
  let terms = coefficients
    .into_iter()
    .enumerate()
    .map(|(k, c)| {
      let power = if over_one {
        n - k as i128
      } else {
        -(k as i128)
      };
      times(vec![c, pow(z.clone(), Expr::Integer(power))])
    })
    .collect();
  let degree = if over_one {
    plus(vec![a.clone(), Expr::Integer(n)])
  } else {
    a.clone()
  };
  ev(&times(vec![
    ev(&plus(terms))?,
    pow(z.clone(), times(vec![Expr::Integer(-1), degree])),
  ]))
  .map(Some)
}

/// HypergeometricU[a, b, z] - confluent hypergeometric function of the second kind
pub fn hypergeometric_u_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 3 {
    return Err(InterpreterError::EvaluationError(
      "HypergeometricU expects exactly 3 arguments".into(),
    ));
  }

  // Special case: HypergeometricU[0, b, z] = 1
  if matches!(&args[0], Expr::Integer(0)) {
    return Ok(Expr::Integer(1));
  }

  // Special case: HypergeometricU[-n, b, z] for non-negative integer n
  // evaluates to a polynomial of degree n in z. Closed form (DLMF 13.2.7):
  //
  //   U(-n, b, z) = (-1)^n · (b)_n · M(-n, b, z)
  //              = Σ_{k=0}^n (-1)^(n+k) · C(n, k) · (b+k)_(n-k) · z^k
  //
  // The inner `(b+k)_(n-k)` is the rising-factorial `(b+k)(b+k+1)…(b+n-1)`.
  // For symbolic b this stays symbolic; for integer b it collapses.
  if let Expr::Integer(neg_n) = &args[0]
    && *neg_n < 0
  {
    let n = (-*neg_n) as usize;
    let b = &args[1];
    let z = &args[2];
    let mut terms: Vec<Expr> = Vec::with_capacity(n + 1);
    for k in 0..=n {
      let coeff_sign: i128 = if (n + k).is_multiple_of(2) { 1 } else { -1 };
      let binom = crate::functions::binomial_coeff(n as i128, k as i128);
      // (b+k)_(n-k): product b+k, b+k+1, …, b+n-1.
      let mut rising_factors: Vec<Expr> = Vec::new();
      for j in k..n {
        rising_factors.push(plus(vec![b.clone(), Expr::Integer(j as i128)]));
      }
      let rising = if rising_factors.is_empty() {
        Expr::Integer(1)
      } else if rising_factors.len() == 1 {
        rising_factors.remove(0)
      } else {
        times(rising_factors)
      };
      let coeff_int = coeff_sign * binom;
      let z_pow = if k == 0 {
        Expr::Integer(1)
      } else if k == 1 {
        z.clone()
      } else {
        pow(z.clone(), Expr::Integer(k as i128))
      };
      let term = times(vec![Expr::Integer(coeff_int), rising, z_pow]);
      terms.push(term);
    }
    let sum = plus(terms);
    return crate::evaluator::evaluate_expr_to_expr(&sum);
  }

  if let Some(closed) = hypergeometric_u_elementary(args)? {
    return Ok(closed);
  }

  // Numeric evaluation when at least one argument is Real and all are numeric.
  // Skip this fast-path when integer (a, b) match a symbolic closed-form
  // pattern below — the recurrence stays exact at machine precision, while
  // the Richardson extrapolation used for integer b loses ~3 sig figs.
  let a_val = expr_to_f64(&args[0]);
  let b_val = expr_to_f64(&args[1]);
  let z_val = expr_to_f64(&args[2]);

  let symbolic_path_applies = matches!(
    (&args[0], &args[1]),
    (Expr::Integer(_), Expr::Integer(b)) if *b == 2 || matches!(&args[0], Expr::Integer(a) if *b == *a + 1 || *a == 1 && *b >= 2)
  );

  if let (Some(a), Some(b), Some(z)) = (a_val, b_val, z_val) {
    let has_real = matches!(&args[0], Expr::Real(_))
      || matches!(&args[1], Expr::Real(_))
      || matches!(&args[2], Expr::Real(_));
    if has_real && !symbolic_path_applies {
      return Ok(Expr::Real(hypergeometric_u_f64(a, b, z)));
    }
  }

  // Special case: HypergeometricU[a, a, z] = E^z Gamma[1 - a, z] (Kummer's
  // second solution with equal first two parameters). Covers U[1, 1, z] =
  // E^z Gamma[0, z] and U[2, 2, z] = E^z Gamma[-1, z]; numeric real arguments
  // are handled by the fast path above.
  if crate::evaluator::pattern_matching::expr_equal(&args[0], &args[1]) {
    let z = args[2].clone();
    let one_minus_a = crate::evaluator::evaluate_expr_to_expr(&plus(vec![
      Expr::Integer(1),
      neg(args[0].clone()),
    ]))?;
    let exp_z = pow(id_expr("E"), z.clone());
    let gamma = call("Gamma", vec![one_minus_a, z]);
    return crate::evaluator::evaluate_expr_to_expr(&times(vec![exp_z, gamma]));
  }

  // Special case: HypergeometricU[a, a+1, z] = z^(-a)
  if let Expr::Integer(a) = &args[0]
    && let Expr::Integer(b) = &args[1]
    && *b == *a + 1
  {
    return crate::evaluator::evaluate_expr_to_expr(&pow(
      args[2].clone(),
      Expr::Integer(-*a),
    ));
  }

  // U[1, b, z] = z^{1-b} · E^z · Gamma[b-1, z] for integer b ≥ 2.
  // Combined with the integer-a Gamma closed form this collapses cases
  // like `HypergeometricU[1, 4, 8] → 41/256` exactly. Any other b but 1
  // has the same form with an incomplete Gamma function.
  if matches!(&args[0], Expr::Integer(1))
    && !matches!(&args[1], Expr::Integer(1))
  {
    let (b, z) = (&args[1], &args[2]);
    let pow_z = pow(z.clone(), minus2(Expr::Integer(1), b.clone()));
    let exp_z = pow(id_expr("E"), z.clone());
    let order = minus2(b.clone(), Expr::Integer(1));
    let gamma = call("Gamma", vec![order, z.clone()]);
    return crate::evaluator::evaluate_expr_to_expr(&times(vec![
      pow_z, exp_z, gamma,
    ]));
  }

  // U[a, b, z] for b = 1, 2 and integers a ≥ 2 is P + E^z Q Gamma[0, z] with
  // rational functions P and Q, by the contiguous relation
  //   a (a - b + 1) U[a+1] = (2 a + z - b) U[a] - U[a-1].
  if let Expr::Integer(a @ 2..=30) = &args[0]
    && let Expr::Integer(b @ 1..=2) = &args[1]
    && let Some(value) = hypergeometric_u_logarithmic(*a, *b, &args[2])
  {
    return crate::evaluator::evaluate_expr_to_expr(&value);
  }

  // Return unevaluated
  Ok(unevaluated("HypergeometricU", args))
}

/// Compute U(a, b, z) numerically using the relation:
/// U(a,b,z) = Γ(1-b)/Γ(a+1-b) * M(a,b,z) + Γ(b-1)/Γ(a) * z^(1-b) * M(a+1-b,2-b,z)
/// where M = 1F1. For integer b, use Richardson extrapolation on the b parameter.
fn hypergeometric_u_f64(a: f64, b: f64, z: f64) -> f64 {
  if let Some(v) = super::hypergeometric_bigfloat::hypergeometric_u_f64(a, b, z)
  {
    return v;
  }
  let b_int = b.round();
  let is_b_integer = (b - b_int).abs() < 1e-10;

  if is_b_integer {
    // Richardson extrapolation: evaluate U at b±h, b±2h, b±3h and combine
    // so the leading even-order error terms cancel. Integer b is a removable
    // singularity of the connection formula (Γ(1-b) ↔ Γ(a-b+1) cancellation),
    // so the limit is finite and the symmetric average is even in h.
    let h = 0.01;
    let u1 = hypergeometric_u_nonint(a, b + h, z);
    let u2 = hypergeometric_u_nonint(a, b - h, z);
    let u3 = hypergeometric_u_nonint(a, b + 2.0 * h, z);
    let u4 = hypergeometric_u_nonint(a, b - 2.0 * h, z);
    let u5 = hypergeometric_u_nonint(a, b + 3.0 * h, z);
    let u6 = hypergeometric_u_nonint(a, b - 3.0 * h, z);
    let avg1 = f64::midpoint(u1, u2);
    let avg2 = f64::midpoint(u3, u4);
    let avg3 = f64::midpoint(u5, u6);
    // 6th-order Richardson on the symmetric averages
    //   avg(k·h) = U + c2 (k·h)² + c4 (k·h)⁴ + O(h⁶)
    // Solving the 3×3 system at k = 1, 2, 3 for U eliminates the c2 and c4
    // error terms:
    //   U = (15 avg(h) − 6 avg(2h) + avg(3h)) / 10
    (15.0 * avg1 - 6.0 * avg2 + avg3) / 10.0
  } else {
    hypergeometric_u_nonint(a, b, z)
  }
}

fn hypergeometric_u_nonint(a: f64, b: f64, z: f64) -> f64 {
  let g1b = gamma_fn(1.0 - b);
  let ga1b = gamma_fn(a + 1.0 - b);
  let gb1 = gamma_fn(b - 1.0);
  let ga = gamma_fn(a);

  let term1 = if ga1b.is_infinite() || ga1b == 0.0 {
    0.0
  } else {
    g1b / ga1b * hypergeometric_1f1(a, b, z)
  };

  let term2 = if ga.is_infinite() || ga == 0.0 {
    0.0
  } else {
    gb1 / ga * z.powf(1.0 - b) * hypergeometric_1f1(a + 1.0 - b, 2.0 - b, z)
  };

  term1 + term2
}

/// Gauss's theorem: 2F1(a, b; c; 1) = Γ(c) Γ(c-a-b) / (Γ(c-a) Γ(c-b)) for
/// exact rational parameters with c - a - b > 0. At c - a - b = 0 the
/// series diverges to ±Infinity, below it to ComplexInfinity; when the Euler
/// transform (1-z)^(c-a-b) 2F1(c-a, c-b; c; z) terminates, Wolfram
/// evaluates its 0^(c-a-b) and reports Power::infy.
fn hypergeometric2f1_at_one(
  args: &[Expr],
) -> Result<Option<Expr>, InterpreterError> {
  let rational = |e: &Expr| match e {
    Expr::Integer(n) => Some((*n, 1)),
    Expr::FunctionCall { name, args } if name == "Rational" => {
      match args.as_slice() {
        [Expr::Integer(p), Expr::Integer(q)] => Some((*p, *q)),
        _ => None,
      }
    }
    _ => None,
  };
  let [a, b, c, Expr::Integer(1)] = args else {
    return Ok(None);
  };
  let (Some(ra), Some(rb), Some(rc)) = (rational(a), rational(b), rational(c))
  else {
    return Ok(None);
  };
  let nonpositive_integer = |(p, q): (i128, i128)| q == 1 && p <= 0;
  if [ra, rb, rc].into_iter().any(nonpositive_integer) {
    return Ok(None);
  }
  let eval = crate::evaluator::evaluate_expr_to_expr;
  let difference =
    |x: &Expr, y: &Expr| eval(&plus(vec![x.clone(), neg(y.clone())]));
  let c_minus_a = difference(c, a)?;
  let c_minus_b = difference(c, b)?;
  let delta = difference(&c_minus_a, b)?;
  let Some((dp, _)) = rational(&delta) else {
    return Ok(None);
  };
  if dp > 0 {
    return eval(&times(vec![
      call1("Gamma", c.clone()),
      call1("Gamma", delta),
      pow(call1("Gamma", c_minus_a), Expr::Integer(-1)),
      pow(call1("Gamma", c_minus_b), Expr::Integer(-1)),
    ]))
    .map(Some);
  }
  if dp == 0 {
    // The series grows like -Γ(c)/(Γ(a)Γ(b)) Log[1 - z].
    let gamma_sign = |(p, q): (i128, i128)| {
      if p > 0 {
        1
      } else if (p.unsigned_abs() / q.unsigned_abs()) % 2 == 0 {
        -1
      } else {
        1
      }
    };
    let sign = gamma_sign(rc) * gamma_sign(ra) * gamma_sign(rb);
    let infinity = id_expr("Infinity");
    return Ok(Some(if sign > 0 {
      infinity
    } else {
      eval(&neg(infinity))?
    }));
  }
  let terminates = [&c_minus_a, &c_minus_b]
    .into_iter()
    .any(|e| rational(e).is_some_and(nonpositive_integer));
  if terminates {
    return eval(&pow(Expr::Integer(0), delta)).map(Some);
  }
  Ok(Some(id_expr("ComplexInfinity")))
}

/// Gauss's theorem at an inexact z = 1 (or with inexact parameters): the
/// machine value of Γ(c) Γ(c-a-b) / (Γ(c-a) Γ(c-b)), ±Infinity at
/// c - a - b = 0, and ComplexInfinity below it, where a terminating Euler
/// transform evaluates its `0.^(c-a-b)` (with Power::infy).
fn hypergeometric2f1_inexact_at_one(
  args: &[Expr],
) -> Result<Option<Expr>, InterpreterError> {
  if !args.iter().any(|e| matches!(e, Expr::Real(_))) {
    return Ok(None);
  }
  let real = |e: &Expr| match e {
    Expr::Real(f) => Some(*f),
    Expr::Integer(n) => Some(*n as f64),
    Expr::FunctionCall { name, args } if name == "Rational" => {
      match args.as_slice() {
        [Expr::Integer(p), Expr::Integer(q)] => Some(*p as f64 / *q as f64),
        _ => None,
      }
    }
    _ => None,
  };
  let (Some(a), Some(b), Some(c), Some(1.0)) = (
    real(&args[0]),
    real(&args[1]),
    real(&args[2]),
    real(&args[3]),
  ) else {
    return Ok(None);
  };
  let nonpositive_integer = |x: f64| x <= 0.0 && x.fract() == 0.0;
  if [a, b, c].into_iter().any(nonpositive_integer) {
    return Ok(None);
  }
  let delta = c - a - b;
  let eval = crate::evaluator::evaluate_expr_to_expr;
  if delta > 0.0 {
    return eval(&times(vec![
      call1("Gamma", Expr::Real(c)),
      call1("Gamma", Expr::Real(delta)),
      pow(call1("Gamma", Expr::Real(c - a)), Expr::Integer(-1)),
      pow(call1("Gamma", Expr::Real(c - b)), Expr::Integer(-1)),
    ]))
    .map(Some);
  }
  if delta == 0.0 {
    let gamma_sign = |x: f64| {
      if x > 0.0 || (-x).floor() as i128 % 2 == 1 {
        1
      } else {
        -1
      }
    };
    let infinity = id_expr("Infinity");
    return Ok(Some(if gamma_sign(a) * gamma_sign(b) * gamma_sign(c) > 0 {
      infinity
    } else {
      eval(&neg(infinity))?
    }));
  }
  if nonpositive_integer(c - a) || nonpositive_integer(c - b) {
    return eval(&pow(Expr::Real(0.0), Expr::Real(delta))).map(Some);
  }
  Ok(Some(id_expr("ComplexInfinity")))
}

pub fn hypergeometric2f1_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 4 {
    return Err(InterpreterError::EvaluationError(
      "Hypergeometric2F1 expects exactly 4 arguments".into(),
    ));
  }
  // The first two parameters are interchangeable and go in order.
  if crate::functions::list_helpers_ast::canonical_cmp(&args[0], &args[1])
    == std::cmp::Ordering::Greater
  {
    let mut ordered = args.to_vec();
    ordered.swap(0, 1);
    return hypergeometric2f1_ast(&ordered);
  }

  let z = &args[3];
  if stays_at_infinity(&args[..2], &args[2..3], z) {
    return Ok(unevaluated("Hypergeometric2F1", args));
  }

  // Extract integer values for a, b, c if available. Treat Real arguments
  // that are exactly integer-valued as integers too, so closed-form
  // identities like the Euler transformation also fire for `2.`, `3.`, …
  let int_of = |e: &Expr| -> Option<i128> {
    match e {
      Expr::Integer(n) => Some(*n),
      Expr::Real(f) if f.fract() == 0.0 && f.abs() < 1e18 => Some(*f as i128),
      _ => None,
    }
  };
  let a_int = int_of(&args[0]);
  let b_int = int_of(&args[1]);
  let c_int = int_of(&args[2]);

  // a = 0 or b = 0 => 1
  if a_int == Some(0) || b_int == Some(0) {
    if args
      .iter()
      .all(crate::functions::predicate_ast::is_numeric_q)
    {
      let precision = precision_ast(&[Expr::List(args.to_vec().into())])?;
      if !matches!(&precision, Expr::Identifier(name) if name == "Infinity") {
        return n_ast(&[Expr::Integer(1), precision]);
      }
    }
    return Ok(Expr::Integer(1));
  }

  // A zero denominator parameter remains singular even at the origin,
  // unless a numerator parameter has already terminated the series at 0.
  if int_of(z) == Some(0) {
    return Ok(if c_int == Some(0) {
      Expr::Identifier("Indeterminate".into())
    } else if args.iter().any(|a| matches!(a, Expr::Real(_))) {
      Expr::Real(1.0)
    } else {
      Expr::Integer(1)
    });
  }

  // Use the shorter terminating numerator before canceling equal
  // parameters. Cancellation would discard termination at a denominator pole.
  let terminating = [a_int, b_int]
    .into_iter()
    .flatten()
    .filter(|n| *n < 0)
    .max();
  if let Some(c) = c_int
    && c <= 0
    && terminating.is_none_or(|n| n < c)
  {
    return Ok(Expr::Identifier("ComplexInfinity".into()));
  }
  if let Some(n) = terminating {
    // Real arguments are summed exactly and rounded once below.
    let complex = args
      .iter()
      .any(|a| try_extract_complex_float(a).is_some_and(|(_, im)| im != 0.0));
    if complex
      && let Some(value) =
        super::complex_special::inexact_special_value("Hypergeometric2F1", args)
    {
      return Ok(value);
    }
    let other = if a_int == Some(n) { &args[1] } else { &args[0] };
    if let Ok(degree) = usize::try_from(n.unsigned_abs()) {
      return hypergeometric2f1_polynomial(degree, other, &args[2], z);
    }
  }

  if let Some(result) = hypergeometric2f1_inexact_at_one(args)? {
    return Ok(result);
  }

  // 2F1(a, b, b, z) = (1-z)^(-a)
  if expr_to_string(&args[1]) == expr_to_string(&args[2]) {
    let neg_a = crate::evaluator::evaluate_expr_to_expr(&neg(args[0].clone()))?;
    return crate::evaluator::evaluate_expr_to_expr(&pow(
      plus(vec![Expr::Integer(1), neg(z.clone())]),
      neg_a,
    ));
  }

  // 2F1(a, b, a, z) = (1-z)^(-b)
  if expr_to_string(&args[0]) == expr_to_string(&args[2]) {
    let neg_b = crate::evaluator::evaluate_expr_to_expr(&neg(args[1].clone()))?;
    return crate::evaluator::evaluate_expr_to_expr(&pow(
      plus(vec![Expr::Integer(1), neg(z.clone())]),
      neg_b,
    ));
  }

  // Gauss's endpoint value must precede logarithmic representations, whose
  // separately evaluated terms can contain canceling infinities at z = 1.
  if let Some(result) = hypergeometric2f1_at_one(args)? {
    return Ok(result);
  }

  // 2F1(1, n, n+1, z) for positive integer n: closed form with Log
  if a_int == Some(1)
    && let (Some(b), Some(c)) = (b_int, c_int)
    && b > 0
    && c == b + 1
  {
    return hypergeometric2f1_1_n_np1(b, z);
  }
  // By symmetry: 2F1(n, 1, n+1, z)
  if b_int == Some(1)
    && let (Some(a), Some(c)) = (a_int, c_int)
    && a > 0
    && c == a + 1
  {
    return hypergeometric2f1_1_n_np1(a, z);
  }

  // 2F1(1, b, c, z) for positive integer b < c, c > b+1: partial fraction closed form
  if a_int == Some(1)
    && let (Some(b), Some(c)) = (b_int, c_int)
    && b > 0
    && c > b + 1
  {
    return hypergeometric2f1_1_b_c(b, c, z);
  }
  // By symmetry: 2F1(b, 1, c, z)
  if b_int == Some(1)
    && let (Some(a), Some(c)) = (a_int, c_int)
    && a > 0
    && c > a + 1
  {
    return hypergeometric2f1_1_b_c(a, c, z);
  }

  // Euler transformation: 2F1(a, b, c, z) = (1-z)^(c-a-b) * 2F1(c-a, c-b, c, z).
  // A nonpositive transformed numerator terminates as a polynomial.
  // When (c-a) or (c-b) lands on 1, the transformed form drops into the
  // closed-form 2F1(1, b', c, z) branch above. This covers cases like
  // 2F1(2, 3, 4, z) → (1-z)^(-1) * 2F1(2, 1, 4, z) = (1-z)^(-1) * 2F1(1, 2, 4, z).
  if let (Some(a), Some(b), Some(c)) = (a_int, b_int, c_int)
    && a > 0
    && b > 0
    && c > 0
    && (c - a <= 1 || c - b <= 1)
  {
    let new_a = c - a;
    let new_b = c - b;
    let exp_one_minus_z = c - a - b;
    let inner = crate::evaluator::evaluate_function_call_ast(
      "Hypergeometric2F1",
      &[
        Expr::Integer(new_a),
        Expr::Integer(new_b),
        Expr::Integer(c),
        z.clone(),
      ],
    )?;
    // wolframscript prefers the `(z-1)^k * positive` factoring whenever the
    // Euler-transformed inner has a negative leading integer coefficient and
    // the exponent on (1-z) is an odd negative integer. Flip both signs so
    // e.g. `(1-z)^(-1) * (-3*X)` becomes `(z-1)^(-1) * (3*X)`.
    let inner_lead_neg = inner_has_negative_int_coefficient(&inner);
    let flip = inner_lead_neg
      && exp_one_minus_z < 0
      && exp_one_minus_z.rem_euclid(2) != 0;
    let (base_expr, inner_for_combine) = if flip {
      let z_minus_one = plus(vec![Expr::Integer(-1), z.clone()]);
      let negated_inner = negate_leading_integer_coefficient(&inner);
      (z_minus_one, negated_inner)
    } else {
      let one_minus_z = plus(vec![Expr::Integer(1), neg(z.clone())]);
      (one_minus_z, inner)
    };
    let prefactor = pow(base_expr, Expr::Integer(exp_one_minus_z));
    let combined = times(vec![prefactor, inner_for_combine]);
    let evaluated = crate::evaluator::evaluate_expr_to_expr(&combined)?;
    // For numeric z, distribute via Expand so the result collapses to a
    // single complex value.
    if matches!(z, Expr::Real(_)) {
      return crate::evaluator::evaluate_function_call_ast(
        "Expand",
        &[evaluated],
      );
    }
    return Ok(evaluated);
  }

  if let Some(value) =
    super::complex_special::inexact_special_value("Hypergeometric2F1", args)
  {
    return Ok(value);
  }

  if let Some(form) =
    elementary_hypergeometric(&args[..2], &args[2..3], &args[3])
  {
    return Ok(form);
  }
  // Return unevaluated
  Ok(unevaluated("Hypergeometric2F1", args))
}

/// True if the expression has the surface form `Times[neg_int, …]` —
/// used by the Euler-transform branch to decide whether to flip
/// `(1-z)^k` to `(z-1)^k` for matching wolframscript's canonical sign.
fn inner_has_negative_int_coefficient(expr: &Expr) -> bool {
  match expr {
    Expr::FunctionCall { name, args }
      if name == "Times" && !args.is_empty() =>
    {
      matches!(&args[0], Expr::Integer(n) if *n < 0)
    }
    Expr::BinaryOp {
      op: BinaryOperator::Times,
      left,
      ..
    } => matches!(left.as_ref(), Expr::Integer(n) if *n < 0),
    _ => false,
  }
}

/// Negate the leading integer coefficient of a `Times[neg_int, …]`. The
/// caller already verified `inner_has_negative_int_coefficient` so the
/// match arms here are exhaustive for the inputs we produce.
fn negate_leading_integer_coefficient(expr: &Expr) -> Expr {
  match expr {
    Expr::FunctionCall { name, args }
      if name == "Times" && !args.is_empty() =>
    {
      let mut new_args = args.to_vec();
      if let Expr::Integer(n) = &new_args[0] {
        new_args[0] = Expr::Integer(-n);
      }
      times(new_args)
    }
    Expr::BinaryOp {
      op: BinaryOperator::Times,
      left,
      right,
    } => {
      let new_left = if let Expr::Integer(n) = left.as_ref() {
        Expr::Integer(-n)
      } else {
        (**left).clone()
      };
      times2(new_left, *right.clone())
    }
    _ => expr.clone(),
  }
}

/// Compute 2F1(a, b; c; z) for complex arguments, given as `(re, im)`
/// pairs: by the double-precision series where that is accurate, otherwise
/// from the arbitrary-precision core.
pub fn hypergeometric_2f1_complex(
  a: (f64, f64),
  b: (f64, f64),
  c: (f64, f64),
  z: (f64, f64),
) -> (f64, f64) {
  super::complex_special::special_function_f64(
    "Hypergeometric2F1",
    &[a, b, c, z],
  )
  .unwrap_or((f64::NAN, f64::NAN))
}

/// Compute 2F1(a, b; c; z) for real arguments (the real part of the value
/// below the branch cut for z > 1).
pub fn hypergeometric2f1(a: f64, b: f64, c: f64, z: f64) -> f64 {
  hypergeometric_2f1_complex((a, 0.0), (b, 0.0), (c, 0.0), (z, 0.0)).0
}

/// 2F1(a, b; c; z) in double precision where that is accurate: by its
/// series, or by the one in z/(z - 1) that Pfaff's transformation
/// `(1 - z)^-a 2F1(a, c - b; c; z/(z - 1))` leads to for z left of 1/2.
pub(crate) fn hypergeometric_2f1_machine(
  a: (f64, f64),
  b: (f64, f64),
  c: (f64, f64),
  z: (f64, f64),
) -> Option<(f64, f64)> {
  let rest = (1.0 - z.0, -z.1);
  if cabs(z) <= HYP2F1_SERIES_RADIUS
    && let Some(value) = hypergeometric_2f1_machine_series(a, b, c, z)
  {
    return Some(value);
  }
  let moved = cdiv(z, (-rest.0, -rest.1));
  if z.0 >= 0.5 || cabs(moved) > HYP2F1_SERIES_RADIUS {
    return None;
  }
  let log = (cabs(rest).ln(), rest.1.atan2(rest.0));
  let exponent = cmul((-a.0, -a.1), log);
  // The power's relative error is the absolute one of its exponent.
  if cabs(exponent) > 16.0 {
    return None;
  }
  let partner = (c.0 - b.0, c.1 - b.1);
  let value = hypergeometric_2f1_machine_series(a, partner, c, moved)?;
  let scale = exponent.0.exp();
  Some(cmul(
    (scale * exponent.1.cos(), scale * exponent.1.sin()),
    value,
  ))
}

/// The series of 2F1(a, b; c; z) in double precision; `None` when its terms
/// cancel. `z` is within [`HYP2F1_SERIES_RADIUS`].
fn hypergeometric_2f1_machine_series(
  a: (f64, f64),
  b: (f64, f64),
  c: (f64, f64),
  z: (f64, f64),
) -> Option<(f64, f64)> {
  if !super::hypergeometric_bigfloat::pfq_cancellation_bits_complex(
    &[a, b],
    &[c],
    z,
  )
  .is_some_and(|bits| bits <= 4.0)
  {
    return None;
  }
  let mut sum = (1.0, 0.0);
  let mut term = (1.0, 0.0);
  for n in 0..2000 {
    let nf = n as f64;
    let num = cmul(cmul((a.0 + nf, a.1), (b.0 + nf, b.1)), z);
    let den = ((c.0 + nf) * (nf + 1.0) - (c.1) * 0.0, (c.1) * (nf + 1.0));
    term = cmul(term, cdiv(num, den));
    sum = (sum.0 + term.0, sum.1 + term.1);
    if cabs(term) < 1e-16 * cabs(sum).max(1e-300) {
      break;
    }
  }
  Some(sum)
}

/// Evaluate 2F1(-n, b, c, z) as a finite polynomial (n terms).
/// sum_{k=0}^{n} (-n)_k (b)_k / (c)_k * z^k / k!
fn hypergeometric2f1_polynomial(
  n: usize,
  b: &Expr,
  c: &Expr,
  z: &Expr,
) -> Result<Expr, InterpreterError> {
  // A finite polynomial can be evaluated exactly at the binary machine
  // inputs, then rounded once. Reuse the same coefficient recurrence below.
  if [b, c, z].iter().any(|arg| matches!(arg, Expr::Real(_))) {
    let exact: Option<Vec<Expr>> = [b, c, z]
      .into_iter()
      .map(|arg| match arg {
        Expr::Real(value) => {
          let (num, den) = super::complex::f64_exact_ratio(*value)?;
          Some(call(
            "Rational",
            vec![bigint_to_expr(num), bigint_to_expr(den)],
          ))
        }
        _ if expr_to_big_rational(arg).is_some() => Some(arg.clone()),
        _ => None,
      })
      .collect();
    if let Some(exact) = exact {
      let result =
        hypergeometric2f1_polynomial(n, &exact[0], &exact[1], &exact[2])?;
      if let Some(value) = try_eval_to_f64(&result) {
        return Ok(Expr::Real(value));
      }
    }
  }
  // Advance exact coefficients by their ratio instead of forming k! in
  // a fixed-width integer. The evaluator promotes large integers as needed.
  let mut terms = vec![Expr::Integer(1)];
  let mut coefficient = Expr::Integer(1);
  let ni = n as i128;
  for k in 1..=n {
    let ki = k as i128;
    let offset = Expr::Integer(ki - 1);
    coefficient = crate::evaluator::evaluate_expr_to_expr(&times(vec![
      coefficient,
      Expr::Integer(-ni + ki - 1),
      plus(vec![b.clone(), offset.clone()]),
      pow(
        times(vec![plus(vec![c.clone(), offset]), Expr::Integer(ki)]),
        Expr::Integer(-1),
      ),
    ]))?;
    let zk = if k == 1 {
      z.clone()
    } else {
      pow(z.clone(), Expr::Integer(ki))
    };
    terms.push(times(vec![coefficient.clone(), zk]));
  }

  let sum = plus(terms);
  let evaluated = crate::evaluator::evaluate_expr_to_expr(&sum)?;
  // (Parameters in the denominators are brought together, too.)
  let head = if crate::evaluator::has_free_symbols(c)
    && !crate::syntax::contains_inexact(&evaluated)
  {
    "Together"
  } else {
    "FactorTerms"
  };
  crate::evaluator::evaluate_function_call_ast(head, &[evaluated])
}

/// Evaluate 2F1(1, n, n+1, z) for positive integer n.
/// Result: -(n/z^n) * (sum_{k=1}^{n-1} z^k/k + Log[1-z])
fn hypergeometric2f1_1_n_np1(
  n: i128,
  z: &Expr,
) -> Result<Expr, InterpreterError> {
  // Build: -(n/z^n) * (sum_{k=1}^{n-1} z^k/k + Log[1-z])
  let one_minus_z = plus(vec![Expr::Integer(1), neg(z.clone())]);
  let log_1mz = call1("Log", one_minus_z);

  // Build the polynomial sum: sum_{k=1}^{n-1} z^k / k
  let mut inner_terms: Vec<Expr> = Vec::new();
  for k in 1..n {
    let zk = if k == 1 {
      z.clone()
    } else {
      pow(z.clone(), Expr::Integer(k))
    };
    if k == 1 {
      inner_terms.push(zk);
    } else {
      inner_terms.push(times(vec![
        call("Rational", vec![Expr::Integer(1), Expr::Integer(k)]),
        zk,
      ]));
    }
  }
  inner_terms.push(log_1mz);

  let inner = crate::evaluator::evaluate_function_call_ast(
    "FactorTerms",
    &[plus(inner_terms)],
  )?;

  // -(n/z^n) * inner = Times[-n, Power[z, -n], inner]
  let result = times(vec![
    Expr::Integer(-n),
    pow(z.clone(), Expr::Integer(-n)),
    inner,
  ]);

  let result = crate::evaluator::evaluate_expr_to_expr(&result)?;
  factor_terms_at_rational_point(z, result)
}

/// At a rational point below the branch point a Log closed form is written
/// with its integer content pulled out: `Hypergeometric2F1[1, 2, 4, 1/2]`
/// is `-6*(-3 + 4*Log[2])`, not `-24*(-3/4 + Log[2])`. (Past z = 1 the
/// value is complex and keeps its form: `(-3*I)/4*Pi` at z = 2.)
fn factor_terms_at_rational_point(
  z: &Expr,
  result: Expr,
) -> Result<Expr, InterpreterError> {
  let rational = matches!(z, Expr::Integer(_))
    || matches!(z, Expr::FunctionCall { name, .. } if name == "Rational");
  if rational && try_eval_to_f64(z).is_some_and(|v| v < 1.0) {
    crate::evaluator::evaluate_function_call_ast("FactorTerms", &[result])
  } else {
    Ok(result)
  }
}

/// Evaluate 2F1(1, b, c, z) for positive integers b, c with c > b + 1.
/// Uses partial fraction decomposition of (b)_k/(c)_k.
///
/// The series 2F1(1,b,c,z) = sum_{k=0}^inf (b)_k/(c)_k * z^k is decomposed via
/// partial fractions into a sum involving Log(1-z) and polynomial terms, then
/// factored into the canonical form that matches Wolfram's output.
fn hypergeometric2f1_1_b_c(
  b: i128,
  c: i128,
  z: &Expr,
) -> Result<Expr, InterpreterError> {
  use std::collections::BTreeMap;

  let m = c - b; // >= 2

  // Compute prefactor = (c-1)! / (b-1)! = b * (b+1) * ... * (c-1)
  let mut prefactor: i128 = 1;
  for i in b..c {
    prefactor *= i;
  }

  // Compute C_j = prefactor * (-1)^j / (j! * (m-1-j)!) for j = 0..m-1
  let mut cj: Vec<(i128, i128)> = Vec::new(); // (numerator, denominator)
  for j in 0..m {
    let sign: i128 = if j % 2 == 0 { 1 } else { -1 };
    let mut j_fact: i128 = 1;
    for k in 1..=j {
      j_fact *= k;
    }
    let mut mj_fact: i128 = 1;
    for k in 1..=(m - 1 - j) {
      mj_fact *= k;
    }
    let (n, d) = (sign * prefactor, j_fact * mj_fact);
    cj.push(rat_reduce(n, d));
  }

  // Collect all distributed terms into (has_log, z_power) -> (num, den)
  // BTreeMap orders (false, _) before (true, _), and by z_power ascending,
  // which matches Wolfram's canonical Plus ordering.
  let mut collected: BTreeMap<(bool, i128), (i128, i128)> = BTreeMap::new();

  fn add_rational(
    map: &mut BTreeMap<(bool, i128), (i128, i128)>,
    key: (bool, i128),
    num: i128,
    den: i128,
  ) {
    let entry = map.entry(key).or_insert((0, 1));
    let new_num = entry.0 * den + num * entry.1;
    let new_den = entry.1 * den;
    if new_num == 0 {
      *entry = (0, 1);
    } else {
      *entry = rat_reduce(new_num, new_den);
    }
  }

  for j in 0..m {
    let (cn, cd) = cj[j as usize];

    // Log term: -C_j * z^{m-1-j} * Log[1-z]
    add_rational(&mut collected, (true, m - 1 - j), -cn, cd);

    // Poly terms: -C_j/i * z^{m-1-j+i} for i = 1..b+j-1
    for i in 1..(b + j) {
      let (num, den) = rat_reduce(-cn, cd * i);
      add_rational(&mut collected, (false, m - 1 - j + i), num, den);
    }
  }

  // Remove zero entries
  collected.retain(|_, (n, _)| *n != 0);

  // Find common denominator across all terms
  let common_den: i128 = collected.values().fold(1i128, |acc, &(_, d)| {
    let g = gcd_i128(acc, d);
    acc / g * d.abs()
  });

  // Scale all numerators to common denominator
  let scaled: Vec<((bool, i128), i128)> = collected
    .iter()
    .map(|(&key, &(n, d))| (key, n * (common_den / d)))
    .collect();

  // Find GCD of all scaled numerators
  let num_gcd = scaled.iter().map(|(_, n)| n.abs()).fold(0i128, gcd_i128);

  if num_gcd == 0 {
    return Ok(Expr::Integer(0));
  }

  // Sign convention: make the coefficient of the highest z-power polynomial term positive
  let max_poly_entry = scaled
    .iter()
    .filter(|((has_log, _), _)| !has_log)
    .max_by_key(|((_, power), _)| *power);

  let sign_adjust: i128 = match max_poly_entry {
    Some((_, coeff)) if *coeff < 0 => -1,
    _ => 1,
  };

  // Overall factor = sign_adjust * num_gcd / common_den
  let factor_num = sign_adjust * num_gcd;
  let factor_den = common_den;
  let (factor_n, factor_d) = rat_reduce(factor_num, factor_den);

  // Build Log[1-z]
  let one_minus_z = plus(vec![Expr::Integer(1), neg(z.clone())]);
  let log_1mz = call1("Log", one_minus_z);

  // Build the Plus terms with factored coefficients
  let mut plus_terms: Vec<Expr> = Vec::new();

  for &((has_log, power), scaled_num) in &scaled {
    // Factored coefficient: scaled_num / (sign_adjust * num_gcd)
    let (cn, cd) = (scaled_num * sign_adjust, num_gcd);
    let (cn, cd) = rat_reduce(cn, cd);

    let mut factors: Vec<Expr> = Vec::new();

    // Add coefficient (skip if coefficient is 1)
    if cn == -1 && cd == 1 {
      factors.push(Expr::Integer(-1));
    } else if !(cn == 1 && cd == 1) {
      if cd == 1 {
        factors.push(Expr::Integer(cn));
      } else {
        factors
          .push(call("Rational", vec![Expr::Integer(cn), Expr::Integer(cd)]));
      }
    }

    // Add z^power
    if power == 1 {
      factors.push(z.clone());
    } else if power > 1 {
      factors.push(pow(z.clone(), Expr::Integer(power)));
    }

    // Add Log[1-z] if this is a log term
    if has_log {
      factors.push(log_1mz.clone());
    }

    let term = if factors.is_empty() {
      Expr::Integer(cn) // constant term
    } else if factors.len() == 1 {
      factors.pop().unwrap()
    } else {
      times(factors)
    };

    plus_terms.push(term);
  }

  let inner = if plus_terms.len() == 1 {
    plus_terms.pop().unwrap()
  } else {
    plus(plus_terms)
  };

  // Build: factor * Power[z, -(c-1)] * inner
  let mut outer_factors: Vec<Expr> = Vec::new();

  if factor_d == 1 {
    if factor_n != 1 {
      outer_factors.push(Expr::Integer(factor_n));
    }
  } else {
    outer_factors.push(call(
      "Rational",
      vec![Expr::Integer(factor_n), Expr::Integer(factor_d)],
    ));
  }

  outer_factors.push(pow(z.clone(), Expr::Integer(-(c - 1))));

  outer_factors.push(inner);

  let result = if outer_factors.len() == 1 {
    outer_factors.pop().unwrap()
  } else {
    times(outer_factors)
  };

  // Evaluate to get canonical form
  let result = crate::evaluator::evaluate_expr_to_expr(&result)?;
  factor_terms_at_rational_point(z, result)
}

/// Where the double-precision series is summed; beyond it 2F1 comes from
/// the arbitrary-precision core.
const HYP2F1_SERIES_RADIUS: f64 = 0.95;

fn cmul((ar, ai): (f64, f64), (br, bi): (f64, f64)) -> (f64, f64) {
  (ar * br - ai * bi, ar * bi + ai * br)
}

fn cdiv((ar, ai): (f64, f64), (br, bi): (f64, f64)) -> (f64, f64) {
  let d = br * br + bi * bi;
  ((ar * br + ai * bi) / d, (ai * br - ar * bi) / d)
}

fn cabs((r, i): (f64, f64)) -> f64 {
  r.hypot(i)
}

/// Hypergeometric1F1Regularized[a, b, z] = Hypergeometric1F1[a, b, z] / Gamma[b]
pub fn hypergeometric_1f1_regularized_ast(
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  if args.len() != 3 {
    return Err(InterpreterError::EvaluationError(
      "Hypergeometric1F1Regularized expects exactly 3 arguments".into(),
    ));
  }

  // Numeric evaluation when all args are numeric and at least one is Real
  let a_val = expr_to_f64(&args[0]);
  let b_val = expr_to_f64(&args[1]);
  let z_val = expr_to_f64(&args[2]);
  let has_real = matches!(args[0], Expr::Real(_))
    || matches!(args[1], Expr::Real(_))
    || matches!(args[2], Expr::Real(_));

  if let Expr::Integer(..=0) = &args[1]
    && let Some(value) = regularized_past_poles(
      &Expr::List(vec![args[0].clone()].into()),
      &args[1..2],
      &args[2],
    )?
  {
    return Ok(value);
  }
  if has_real && b_val.is_some_and(|b| b <= 0.0 && b.fract() == 0.0) {
    let result = hypergeometric_pfq_regularized_ast(&[
      Expr::List(vec![args[0].clone()].into()),
      Expr::List(vec![args[1].clone()].into()),
      args[2].clone(),
    ])?;
    return Ok(
      if matches!(&result, Expr::FunctionCall { name, .. } if name == "HypergeometricPFQRegularized")
      {
        unevaluated("Hypergeometric1F1Regularized", args)
      } else {
        result
      },
    );
  }

  if let (Some(_a), Some(b), Some(_z)) = (a_val, b_val, z_val)
    && has_real
  {
    // Compute 1F1(a, b, z) then divide by Gamma(b)
    let h1f1 = crate::evaluator::evaluate_function_call_ast(
      "Hypergeometric1F1",
      &[
        Expr::Real(a_val.unwrap()),
        Expr::Real(b),
        Expr::Real(z_val.unwrap()),
      ],
    )?;
    if let Some(h_val) = expr_to_f64(&h1f1) {
      // Gamma[b] is negative on (-1, 0), (-3, -2), ...: divide by the
      // signed value (exp(lgamma) is only |Gamma[b]|). Past the overflow
      // threshold Gamma[b] is positive and the quotient is taken in logs.
      let gamma_b = crate::functions::math_ast::gamma::gamma_fn(b);
      if gamma_b.is_finite() {
        return Ok(Expr::Real(h_val / gamma_b));
      }
      return Ok(Expr::Real(
        h_val.signum() * (h_val.abs().ln() - lgamma(b)).exp(),
      ));
    }
  }

  // Unevaluated
  Ok(unevaluated("Hypergeometric1F1Regularized", args))
}

/// WhittakerM[k, m, z] - Whittaker M function.
///
/// Definition:
///   WhittakerM[k, m, z]
///     = E^(-z/2) · z^(m + 1/2) · Hypergeometric1F1[m - k + 1/2, 2 m + 1, z]
///
/// Numeric arguments are evaluated in double-precision complex arithmetic.
/// Exact symbolic arguments are left unevaluated, except the closed form at
/// `z = 0`, which depends on Re(m + 1/2):
///   * Re(m + 1/2) > 0  -> 0
///   * Re(m + 1/2) = 0  -> stays symbolic (m = -1/2 case)
///   * Re(m + 1/2) < 0  -> ComplexInfinity
pub fn whittaker_m_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 3 {
    return Err(InterpreterError::EvaluationError(
      "WhittakerM expects exactly 3 arguments".into(),
    ));
  }

  // z = 0 closed form, governed by the z^(m + 1/2) factor.
  if is_expr_zero(&args[2]) {
    // m + 1/2 as a complex float (real part is what matters here).
    if let Some((m_re, _m_im)) = try_extract_complex_float(&args[1]) {
      let re = m_re + 0.5;
      if re > 0.0 {
        // z^(m+1/2) -> 0. Return 0. (or 0 for exact args).
        return Ok(Expr::Integer(0));
      } else if re < 0.0 {
        return Ok(id_expr("ComplexInfinity"));
      }
      // re == 0 (m = -1/2): no closed-form simplification, fall through.
    }
    return Ok(unevaluated("WhittakerM", args));
  }

  // Numeric evaluation: complex double precision covers real & complex args.
  // An argument is "inexact" when it carries a machine-precision Real or a
  // non-zero imaginary part — that triggers numeric output (matching
  // wolframscript, which keeps all-exact input symbolic).
  let any_inexact = args.iter().any(|a| {
    matches!(a, Expr::Real(_) | Expr::BigFloat(_, _))
      || try_extract_complex_float(a).is_some_and(|(_, im)| im != 0.0)
  });

  if any_inexact
    && let (Some(k), Some(m), Some(z)) = (
      try_extract_complex_float(&args[0]),
      try_extract_complex_float(&args[1]),
      try_extract_complex_float(&args[2]),
    )
  {
    // All-real, with z > 0: use the real series and real-valued power so
    // the result tracks wolframscript's precision (z^(m+1/2) is real and
    // the 1F1 sum stays on the real axis).
    if k.1 == 0.0 && m.1 == 0.0 && z.1 == 0.0 && z.0 > 0.0 {
      let a = m.0 - k.0 + 0.5;
      let b = 2.0 * m.0 + 1.0;
      let h = hypergeometric_1f1(a, b, z.0);
      let value = (-z.0 / 2.0).exp() * z.0.powf(m.0 + 0.5) * h;
      return Ok(Expr::Real(value));
    }

    let (mut re, mut im) = whittaker_m_complex(k, m, z);
    // Snap a part to exact zero when it is negligible relative to the
    // magnitude — this clears floating-point roundoff (e.g. a ~1e-14 real
    // part on a purely imaginary result) so the display matches
    // wolframscript's `0. + b*I` / plain-real forms.
    let scale = (re * re + im * im).sqrt().max(1.0);
    if re.abs() <= 1e-12 * scale {
      re = 0.0;
    }
    if im.abs() <= 1e-12 * scale {
      im = 0.0;
    }
    if im == 0.0 {
      return Ok(build_complex_float_expr(re, 0.0));
    }
    return Ok(build_complex_float_expr_keep_real(re, im));
  }

  // Unevaluated symbolic form.
  Ok(unevaluated("WhittakerM", args))
}

/// WhittakerW[k, m, z] - Whittaker W function.
///
/// Definition:
///   WhittakerW[k, m, z]
///     = E^(-z/2) · z^(m + 1/2) · HypergeometricU[m - k + 1/2, 2 m + 1, z]
///
/// Numeric arguments are evaluated in double-precision complex arithmetic.
/// Exact symbolic arguments are left unevaluated, except the closed form at
/// `z = 0`, which depends on Re(m):
///   * Re(m) ∈ (-1/2, 1/2)  -> 0
///   * Re(m) = 1/2          -> Γ(2 m) / Γ(m - k + 1/2)   ( = 1/Γ(1-k) )
///   * Re(m) > 1/2          -> ComplexInfinity, unless m - k + 1/2 is a
///     non-positive integer (Γ pole), giving 0
///   * Re(m) < -1/2         -> ComplexInfinity
///   * Re(m) = -1/2         -> stays symbolic
pub fn whittaker_w_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 3 {
    return Err(InterpreterError::EvaluationError(
      "WhittakerW expects exactly 3 arguments".into(),
    ));
  }

  // z = 0 closed form.
  if is_expr_zero(&args[2]) {
    if let Some((m_re, m_im)) = try_extract_complex_float(&args[1]) {
      // Only handle real m (m_im == 0) in closed form; complex m at z=0
      // stays symbolic in wolframscript.
      if m_im == 0.0 {
        if m_re > -0.5 && m_re < 0.5 {
          return Ok(Expr::Integer(0));
        } else if m_re < -0.5 {
          return Ok(id_expr("ComplexInfinity"));
        } else if m_re > 0.5 {
          // ComplexInfinity unless m - k + 1/2 is a non-positive integer.
          if let Some((k_re, k_im)) = try_extract_complex_float(&args[0])
            && k_im == 0.0
          {
            let a = m_re - k_re + 0.5;
            let a_round = a.round();
            if (a - a_round).abs() < 1e-9 && a_round <= 0.0 {
              return Ok(Expr::Integer(0));
            }
          }
          return Ok(id_expr("ComplexInfinity"));
        }
        // m_re == 1/2: value = Γ(2 m) / Γ(m - k + 1/2) = 1/Γ(1 - k).
        if let Some((k_re, k_im)) = try_extract_complex_float(&args[0])
          && k_im == 0.0
        {
          let denom = gamma_fn(1.0 - k_re);
          if denom.is_infinite() {
            return Ok(Expr::Integer(0));
          }
          let value = 1.0 / denom;
          // Prefer an exact integer/rational when the inputs are exact.
          let all_exact = !args
            .iter()
            .any(|a| matches!(a, Expr::Real(_) | Expr::BigFloat(_, _)));
          if all_exact {
            // 1/Γ(1-k) for integer k is exact:
            //   k >= 1  -> Γ(1-k) = ∞  -> 0
            //   k <= 0  -> Γ(1-k) = (-k)!  -> 1/(-k)!
            if (k_re - k_re.round()).abs() < 1e-9 {
              let ki = k_re.round() as i128;
              if ki >= 1 {
                return Ok(Expr::Integer(0));
              }
              let mut fact: i128 = 1;
              for n in 1..=(-ki) {
                fact *= n;
              }
              return Ok(make_rational(1, fact));
            }
            let rounded = value.round();
            if (value - rounded).abs() < 1e-12 {
              return Ok(Expr::Integer(rounded as i128));
            }
          }
          return Ok(Expr::Real(value));
        }
      }
    }
    return Ok(unevaluated("WhittakerW", args));
  }

  // Numeric evaluation: an argument is "inexact" when it carries a
  // machine-precision Real or a non-zero imaginary part.
  let any_inexact = args.iter().any(|a| {
    matches!(a, Expr::Real(_) | Expr::BigFloat(_, _))
      || try_extract_complex_float(a).is_some_and(|(_, im)| im != 0.0)
  });

  if any_inexact
    && let (Some(k), Some(m), Some(z)) = (
      try_extract_complex_float(&args[0]),
      try_extract_complex_float(&args[1]),
      try_extract_complex_float(&args[2]),
    )
    // Parameters past 10^7 are beyond these series: unevaluated.
    && [k, m].iter().all(|p| p.0.abs().max(p.1.abs()) <= 1.0e7)
  {
    // All-real with z > 0: stay on the real axis. Non-integer b uses the
    // stable 1F1 connection formula; positive-integer b uses the
    // cancellation-free Tricomi log-series.
    if k.1 == 0.0 && m.1 == 0.0 && z.1 == 0.0 && z.0 > 0.0 {
      let a = m.0 - k.0 + 0.5;
      let b_real = 2.0 * m.0 + 1.0;
      let u = hypergeometric_u_pos_int_b(a, b_real, z.0)
        .unwrap_or_else(|| hypergeometric_u_nonint(a, b_real, z.0));
      let value = (-z.0 / 2.0).exp() * z.0.powf(m.0 + 0.5) * u;
      return Ok(Expr::Real(value));
    }

    let (mut re, mut im) = whittaker_w_complex(k, m, z);
    let scale = (re * re + im * im).sqrt().max(1.0);
    if re.abs() <= 1e-12 * scale {
      re = 0.0;
    }
    if im.abs() <= 1e-12 * scale {
      im = 0.0;
    }
    if im == 0.0 {
      return Ok(build_complex_float_expr(re, 0.0));
    }
    return Ok(build_complex_float_expr_keep_real(re, im));
  }

  // Unevaluated symbolic form.
  Ok(unevaluated("WhittakerW", args))
}

/// Evaluate WhittakerW[k, m, z] in double-precision complex arithmetic.
/// Inputs are `(re, im)` pairs; returns `(re, im)`.
fn whittaker_w_complex(
  k: (f64, f64),
  m: (f64, f64),
  z: (f64, f64),
) -> (f64, f64) {
  let cmul = |(ar, ai): (f64, f64), (br, bi): (f64, f64)| {
    (ar * br - ai * bi, ar * bi + ai * br)
  };
  let cexp = |(r, i): (f64, f64)| {
    let e = r.exp();
    (e * i.cos(), e * i.sin())
  };
  let cpow = |w: (f64, f64), p: (f64, f64)| {
    let r = (w.0 * w.0 + w.1 * w.1).sqrt();
    if r == 0.0 {
      return (0.0, 0.0);
    }
    let log_w = (r.ln(), w.1.atan2(w.0));
    cexp(cmul(p, log_w))
  };

  // a = m - k + 1/2, b = 2 m + 1
  let a = (m.0 - k.0 + 0.5, m.1 - k.1);
  let b = (2.0 * m.0 + 1.0, 2.0 * m.1);

  let u = hypergeometric_u_complex(a, b, z);

  let exp_part = cexp((-z.0 / 2.0, -z.1 / 2.0));
  let z_pow = cpow(z, (m.0 + 0.5, m.1));

  cmul(cmul(exp_part, z_pow), u)
}

/// HypergeometricU[a, b, z] in double-precision complex arithmetic.
/// Uses the connection formula in terms of two 1F1 series:
///   U(a,b,z) = Γ(1-b)/Γ(a-b+1) · 1F1(a, b, z)
///            + Γ(b-1)/Γ(a) · z^(1-b) · 1F1(a-b+1, 2-b, z)
/// For (near-)integer b the formula is singular, so we average over b ± h
/// to take the removable limit (mirrors the real `hypergeometric_u_f64`).
fn hypergeometric_u_complex(
  a: (f64, f64),
  b: (f64, f64),
  z: (f64, f64),
) -> (f64, f64) {
  // Analytic shortcuts that are exact and avoid any near-pole cancellation.
  // U(0, b, z) = 1.
  if a.0 == 0.0 && a.1 == 0.0 {
    return (1.0, 0.0);
  }
  // U(-mm, b, z) for a a non-positive integer (real): terminating polynomial
  //   U(-mm, b, z) = (-1)^mm Σ_{j=0}^{mm} C(mm, j) (b+j)_{mm-j} (-z)^j
  if a.1 == 0.0 && (a.0 - a.0.round()).abs() < 1e-12 && a.0 < 0.0 {
    let mm = (-a.0).round() as i64;
    let cmul = |(ar, ai): (f64, f64), (br, bi): (f64, f64)| {
      (ar * br - ai * bi, ar * bi + ai * br)
    };
    let binom = |top: i64, bot: i64| -> f64 {
      let mut r = 1.0;
      for i in 0..bot {
        r = r * (top - i) as f64 / (i + 1) as f64;
      }
      r
    };
    let mut sum = (0.0, 0.0);
    for j in 0..=mm {
      // (b + j)_{mm - j} as a complex Pochhammer rising product
      let mut poch = (1.0, 0.0);
      for t in 0..(mm - j) {
        poch = cmul(poch, (b.0 + j as f64 + t as f64, b.1));
      }
      // (-z)^j
      let mut zpow = (1.0, 0.0);
      for _ in 0..j {
        zpow = cmul(zpow, (-z.0, -z.1));
      }
      let coeff = binom(mm, j);
      let term = cmul((coeff, 0.0), cmul(poch, zpow));
      sum = (sum.0 + term.0, sum.1 + term.1);
    }
    let sgn = if mm % 2 == 0 { 1.0 } else { -1.0 };
    return (sgn * sum.0, sgn * sum.1);
  }

  let b_int = b.0.round();
  let is_b_near_integer = b.1.abs() < 1e-12 && (b.0 - b_int).abs() < 1e-9;
  if is_b_near_integer {
    // Integer b is a removable singularity of the connection formula (the two
    // Γ terms have canceling poles). Real-axis evaluation at b ± h suffers
    // catastrophic cancellation. Instead perturb b OFF the real axis into the
    // complex plane: U(a, b, z) is analytic in b, so evaluating at the pair
    // b₀ ± i·ε and averaging gives the real limit with error O(ε²) and no
    // pole-driven cancellation. Richardson-extrapolate over ε to remove the
    // O(ε²) term.
    let bi = b.0.round();
    let eval = |eps: f64| {
      let u1 = hypergeometric_u_complex_nonint(a, (bi, eps), z);
      let u2 = hypergeometric_u_complex_nonint(a, (bi, -eps), z);
      (f64::midpoint(u1.0, u2.0), f64::midpoint(u1.1, u2.1))
    };
    let e1 = eval(1e-3);
    let e2 = eval(2e-3);
    // U(ε) = U + c·ε² + O(ε⁴); U = (4·U(ε) − U(2ε)) / 3.
    return ((4.0 * e1.0 - e2.0) / 3.0, (4.0 * e1.1 - e2.1) / 3.0);
  }
  hypergeometric_u_complex_nonint(a, b, z)
}

fn hypergeometric_u_complex_nonint(
  a: (f64, f64),
  b: (f64, f64),
  z: (f64, f64),
) -> (f64, f64) {
  let cmul = |(ar, ai): (f64, f64), (br, bi): (f64, f64)| {
    (ar * br - ai * bi, ar * bi + ai * br)
  };
  let cdiv = |(ar, ai): (f64, f64), (br, bi): (f64, f64)| {
    let d = br * br + bi * bi;
    ((ar * br + ai * bi) / d, (ai * br - ar * bi) / d)
  };
  let cexp = |(r, i): (f64, f64)| {
    let e = r.exp();
    (e * i.cos(), e * i.sin())
  };
  let cpow = |w: (f64, f64), p: (f64, f64)| {
    let r = (w.0 * w.0 + w.1 * w.1).sqrt();
    if r == 0.0 {
      return (0.0, 0.0);
    }
    let log_w = (r.ln(), w.1.atan2(w.0));
    cexp(cmul(p, log_w))
  };

  // Γ(1-b)/Γ(a-b+1) · 1F1(a, b, z)
  let g_1mb = gamma_complex(1.0 - b.0, -b.1);
  let g_amb1 = gamma_complex(a.0 - b.0 + 1.0, a.1 - b.1);
  let coeff1 = cdiv(g_1mb, g_amb1);
  let h1 = hypergeometric_1f1_complex(a, b, z);
  let term1 = cmul(coeff1, h1);

  // Γ(b-1)/Γ(a) · z^(1-b) · 1F1(a-b+1, 2-b, z)
  let g_bm1 = gamma_complex(b.0 - 1.0, b.1);
  let g_a = gamma_complex(a.0, a.1);
  let coeff2 = cdiv(g_bm1, g_a);
  let zpow = cpow(z, (1.0 - b.0, -b.1));
  let h2 = hypergeometric_1f1_complex(
    (a.0 - b.0 + 1.0, a.1 - b.1),
    (2.0 - b.0, -b.1),
    z,
  );
  let term2 = cmul(cmul(coeff2, zpow), h2);

  (term1.0 + term2.0, term1.1 + term2.1)
}

/// Evaluate WhittakerM[k, m, z] in double-precision complex arithmetic.
/// Inputs are `(re, im)` pairs; returns `(re, im)`.
fn whittaker_m_complex(
  k: (f64, f64),
  m: (f64, f64),
  z: (f64, f64),
) -> (f64, f64) {
  let cmul = |(ar, ai): (f64, f64), (br, bi): (f64, f64)| {
    (ar * br - ai * bi, ar * bi + ai * br)
  };
  // Complex exponential: exp(re + i·im).
  let cexp = |(r, i): (f64, f64)| {
    let e = r.exp();
    (e * i.cos(), e * i.sin())
  };
  // Principal complex power w^p = exp(p · Log[w]).
  let cpow = |w: (f64, f64), p: (f64, f64)| {
    let r = (w.0 * w.0 + w.1 * w.1).sqrt();
    if r == 0.0 {
      return (0.0, 0.0);
    }
    let log_w = (r.ln(), w.1.atan2(w.0));
    cexp(cmul(p, log_w))
  };

  // a = m - k + 1/2, b = 2 m + 1
  let a = (m.0 - k.0 + 0.5, m.1 - k.1);
  let b = (2.0 * m.0 + 1.0, 2.0 * m.1);

  let h = hypergeometric_1f1_complex(a, b, z);

  // E^(-z/2)
  let exp_part = cexp((-z.0 / 2.0, -z.1 / 2.0));
  // z^(m + 1/2)
  let z_pow = cpow(z, (m.0 + 0.5, m.1));

  cmul(cmul(exp_part, z_pow), h)
}

/// `HypergeometricU[a, b, z]` for `b` 1 or 2 and an integer `a >= 2`, see
/// [`hypergeometric_u_ast`].
fn hypergeometric_u_logarithmic(a: i128, b: i128, z: &Expr) -> Option<Expr> {
  // The numerators over the common denominator `scale`, lowest power first;
  // for b = 2 those of P are over `z` as well.
  type Pair = (Vec<i128>, Vec<i128>, i128);
  let (mut previous, mut current): (Pair, Pair) = if b == 1 {
    ((vec![1], vec![], 1), (vec![], vec![1], 1))
  } else {
    ((vec![1], vec![], 1), (vec![1], vec![0, -1], 1))
  };
  // (For b = 2 the pair is U[1] = 1/z and U[2] = 1/z - E^z Gamma[0, z].)
  if b == 2 {
    current.1 = vec![-1];
  }
  for k in b..a {
    let step = |now: &[i128], before: &[i128], down: i128, up: i128| {
      let mut out = vec![0i128; (now.len() + 1).max(before.len())];
      for (i, c) in now.iter().enumerate() {
        let c = c.checked_mul(up)?;
        out[i] = out[i].checked_add(c.checked_mul(2 * k - b)?)?;
        out[i + 1] = out[i + 1].checked_add(c)?;
      }
      for (i, c) in before.iter().enumerate() {
        out[i] = out[i].checked_sub(c.checked_mul(down)?)?;
      }
      while out.last() == Some(&0) {
        out.pop();
      }
      Some(out)
    };
    // Both over scale(now) * scale(before).
    let scale = current
      .2
      .checked_mul(previous.2)?
      .checked_mul(k * (k - b + 1))?;
    let mut p = step(&current.0, &previous.0, current.2, previous.2)?;
    let mut q = step(&current.1, &previous.1, current.2, previous.2)?;
    let common = p.iter().chain(&q).fold(scale, |g, c| gcd_i128(g, *c)).abs();
    p.iter_mut().chain(q.iter_mut()).for_each(|c| *c /= common);
    previous = current;
    current = (p, q, scale / common);
  }
  let polynomial = |coefficients: &[i128], scale: i128| {
    let common = coefficients
      .iter()
      .fold(scale, |g, c| gcd_i128(g, *c))
      .abs()
      .max(1);
    let terms = coefficients
      .iter()
      .enumerate()
      .filter(|(_, c)| **c != 0)
      .map(|(i, c)| {
        times2(
          Expr::Integer(c / common),
          pow2(z.clone(), Expr::Integer(i as i128)),
        )
      })
      .collect();
    (plus(terms), scale / common)
  };
  let (p, p_scale) = polynomial(&current.0, current.2);
  let (q, q_scale) = polynomial(&current.1, current.2);
  let p_below = if b == 2 {
    times2(Expr::Integer(p_scale), z.clone())
  } else {
    Expr::Integer(p_scale)
  };
  Some(plus2(
    div2(p, p_below),
    div2(
      times(vec![
        pow2(id_expr("E"), z.clone()),
        q,
        call("Gamma", vec![Expr::Integer(0), z.clone()]),
      ]),
      Expr::Integer(q_scale),
    ),
  ))
}
