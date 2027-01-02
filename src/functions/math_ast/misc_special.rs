use super::*;

/// QPochhammer[a, q, n] — q-Pochhammer symbol.
/// Computes Product[(1 - a*q^k), {k, 0, n-1}] for non-negative integer n.
/// QPochhammer[a, q] — infinite q-Pochhammer Product[(1 - a*q^k), {k, 0, Inf}].
/// QPochhammer[q]    — Euler function, equal to QPochhammer[q, q].
pub fn q_pochhammer_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  // QPochhammer[q] = QPochhammer[q, q]
  if args.len() == 1 {
    return q_pochhammer_ast(&[args[0].clone(), args[0].clone()]);
  }
  // QPochhammer[a, q] = Product[(1 - a*q^k), {k, 0, Infinity}]
  if args.len() == 2 {
    return q_pochhammer_infinite(&args[0], &args[1]);
  }
  if args.len() != 3 {
    return Ok(unevaluated("QPochhammer", args));
  }

  let a = &args[0];
  let q = &args[1];
  let n_expr = &args[2];

  let is_zero = |e: &Expr| match e {
    Expr::Integer(0) => true,
    Expr::Real(f) => *f == 0.0,
    _ => false,
  };
  let number = |e: &Expr| {
    matches!(
      crate::evaluator::evaluate_function_call_ast("NumberQ", std::slice::from_ref(e)),
      Ok(Expr::Identifier(ref t)) if t == "True"
    )
  };
  let eval = |e: Expr| crate::evaluator::evaluate_expr_to_expr(&e);

  // An integer count past a machine integer only has the trivial values.
  let n = match n_expr {
    Expr::Integer(n) if i64::try_from(*n).is_ok() => *n as i64,
    Expr::Integer(_) | Expr::BigInteger(_) => {
      return if is_zero(a) {
        eval(plus(vec![
          Expr::Integer(1),
          times(vec![Expr::Integer(0), a.clone()]),
        ]))
      } else if is_zero(q) {
        eval(plus(vec![Expr::Integer(1), neg(a.clone())]))
      } else {
        Ok(unevaluated("QPochhammer", args))
      };
    }
    _ => {
      // A non-integer count is (a; q)_∞ / (a q^n; q)_∞, numerically.
      if let Some(v) =
        crate::functions::math_ast::orthogonal_bigfloat::inexact_orthogonal_value(
          "QPochhammer",
          args,
        )
      {
        return Ok(v);
      }
      return Ok(unevaluated("QPochhammer", args));
    }
  };

  // (a; q)_0 = 1, and (a; q)_1 = 1 - a, as is every count when q = 0.
  if n == 0 {
    let inexact = args.iter().any(crate::syntax::contains_inexact);
    return Ok(if inexact {
      Expr::Real(1.0)
    } else {
      Expr::Integer(1)
    });
  }
  if n > 0 && is_zero(a) {
    return eval(plus(vec![
      Expr::Integer(1),
      times(vec![Expr::Integer(0), a.clone()]),
    ]));
  }
  if n == 1 || (n > 0 && is_zero(q)) {
    return eval(plus(vec![Expr::Integer(1), neg(a.clone())]));
  }
  if n == -1 {
    // (a; q)_-1 = 1 / (1 - a/q).
    return eval(pow(
      plus(vec![
        Expr::Integer(1),
        neg(times(vec![a.clone(), pow(q.clone(), Expr::Integer(-1))])),
      ]),
      Expr::Integer(-1),
    ));
  }
  // Longer products are only multiplied out for numbers.
  if !number(a) || !number(q) {
    return Ok(unevaluated("QPochhammer", args));
  }
  // (a; q)_n = Π_{k<n} (1 - a q^k); (a; q)_-n = Π_{k=1..n} 1/(1 - a q^-k).
  let mut result = Expr::Integer(1);
  let ks: Box<dyn Iterator<Item = i64>> = if n > 0 {
    Box::new(0..n)
  } else {
    Box::new((1..=-n).map(|k| -k))
  };
  for k in ks {
    let factor = plus(vec![
      Expr::Integer(1),
      neg(times(vec![
        a.clone(),
        pow(q.clone(), Expr::Integer(k as i128)),
      ])),
    ]);
    let factor = if n > 0 {
      factor
    } else {
      pow(factor, Expr::Integer(-1))
    };
    result = eval(times(vec![result, factor]))?;
  }
  Ok(result)
}

/// Infinite q-Pochhammer symbol QPochhammer[a, q] = Product[(1 - a*q^k),
/// {k, 0, Infinity}]. Matches wolframscript: stays symbolic for exact/symbolic
/// arguments (no closed form), evaluates to a machine number only when an
/// argument is inexact (e.g. under N), and is 1 when a == 0.
fn q_pochhammer_infinite(a: &Expr, q: &Expr) -> Result<Expr, InterpreterError> {
  let unevaluated = || Ok(call("QPochhammer", vec![a.clone(), q.clone()]));

  // QPochhammer[0, q] = 1 (every factor is 1).
  if matches!(a, Expr::Integer(0)) {
    return Ok(Expr::Integer(1));
  }
  // Only the first factor is left for q = 0.
  if matches!(q, Expr::Integer(0)) || matches!(q, Expr::Real(f) if *f == 0.0) {
    return crate::evaluator::evaluate_expr_to_expr(&minus2(
      Expr::Integer(1),
      a.clone(),
    ));
  }
  // a = 1 with an explicit number q: the first factor 1 - a is 0.
  if (matches!(a, Expr::Integer(1)) || matches!(a, Expr::Real(f) if *f == 1.0))
    && matches!(
      crate::evaluator::evaluate_function_call_ast("NumberQ", std::slice::from_ref(q)),
      Ok(Expr::Identifier(ref t)) if t == "True"
    )
  {
    let inexact = super::elliptic::expr_is_inexact(a)
      || super::elliptic::expr_is_inexact(q);
    return Ok(if inexact {
      Expr::Real(0.0)
    } else {
      Expr::Integer(0)
    });
  }

  // Only evaluate numerically when at least one argument is inexact, exactly
  // like wolframscript (QPochhammer[1/2, 1/2] stays symbolic; the 0.5 form
  // and N[...] evaluate).
  if !super::elliptic::expr_is_inexact(a)
    && !super::elliptic::expr_is_inexact(q)
  {
    return unevaluated();
  }

  // Machine-complex a and/or q: multiply the factors (1 - a*q^k) in complex
  // arithmetic; a purely real result is returned as a plain Real.
  let (Some((a_re, a_im)), Some((q_re, q_im))) =
    (try_extract_complex_float(a), try_extract_complex_float(q))
  else {
    return unevaluated();
  };
  // The infinite product converges only for |q| < 1.
  if q_re.hypot(q_im) >= 1.0 {
    return unevaluated();
  }

  let mul = |x: (f64, f64), y: (f64, f64)| {
    (x.0 * y.0 - x.1 * y.1, x.0 * y.1 + x.1 * y.0)
  };
  let mut product = (1.0_f64, 0.0_f64);
  let mut aqk = (a_re, a_im); // a*q^k, starting at k = 0
  for _ in 0..1_000_000 {
    product = mul(product, (1.0 - aqk.0, -aqk.1));
    aqk = mul(aqk, (q_re, q_im));
    // Remaining factors are (1 - a*q^k); once a*q^k is below machine epsilon
    // they no longer change the product.
    if aqk.0.hypot(aqk.1) < 1e-18 {
      break;
    }
  }
  if product.1 == 0.0 && a_im == 0.0 && q_im == 0.0 {
    Ok(Expr::Real(product.0))
  } else {
    Ok(build_complex_float_expr(product.0, product.1))
  }
}

/// Return Some(n) when `e` is an exact integer (Integer, or a Rational that
/// reduces to an integer). Real values like `2.0` are deliberately rejected so
/// the symbolic closed forms only fire for exact integer parameters, matching
/// wolframscript (`MittagLefflerE[2.0, 1.0]` uses the numeric series, not the
/// `Cosh[Sqrt[z]]` closed form).
fn exact_integer_value(e: &Expr) -> Option<i128> {
  match e {
    Expr::Integer(n) => Some(*n),
    Expr::FunctionCall { name, args }
      if name == "Rational" && args.len() == 2 =>
    {
      if let (Expr::Integer(n), Expr::Integer(d)) = (&args[0], &args[1])
        && *d != 0
        && n % d == 0
      {
        Some(n / d)
      } else {
        None
      }
    }
    _ => None,
  }
}

/// MittagLefflerE[alpha, z] (two-arg) and MittagLefflerE[alpha, beta, z]
/// (three-arg) — the Mittag-Leffler function.
///
/// Two-arg:  E_alpha(z)        = Σ_{k≥0} z^k / Γ(alpha·k + 1)
/// Three-arg: E_{alpha,beta}(z) = Σ_{k≥0} z^k / Γ(alpha·k + beta)
///
/// For exact integer alpha ∈ {0, 1, 2} the two-arg form has the closed forms
///   E_0(z) = 1/(1 − z),  E_1(z) = E^z,  E_2(z) = Cosh[√z]
/// which wolframscript returns symbolically (and which also yield the correct
/// machine-precision value when z is Real). For other parameters with a Real
/// argument the series is summed in f64. Otherwise the call stays symbolic.
pub fn mittag_leffler_e_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  match args.len() {
    2 => mittag_leffler_two_arg(&args[0], &args[1]),
    3 => {
      // E_{alpha,beta=1}(z) == E_alpha(z): delegate to the two-arg form so the
      // closed forms apply (e.g. MittagLefflerE[2, 1, z] -> Cosh[Sqrt[z]]).
      if exact_integer_value(&args[1]) == Some(1) {
        return mittag_leffler_two_arg(&args[0], &args[2]);
      }
      if let Some(value) =
        mittag_leffler_negative_order(&args[0], &args[1..2], &args[2])?
      {
        return Ok(value);
      }
      mittag_leffler_three_arg(&args[0], &args[1], &args[2])
    }
    _ => Err(InterpreterError::EvaluationError(
      "MittagLefflerE expects 2 or 3 arguments".into(),
    )),
  }
}

/// `E_{-a, b}(z)` for an exact `a > 0` as `-E_{a, a + b}(1/z)/z`.
fn mittag_leffler_negative_order(
  alpha: &Expr,
  beta: &[Expr],
  z: &Expr,
) -> Result<Option<Expr>, InterpreterError> {
  use crate::evaluator::evaluate_expr_to_expr as ev;
  let half = match alpha {
    Expr::Integer(-34..=-1) => false,
    Expr::FunctionCall { name, args }
      if name == "Rational"
        && beta.is_empty()
        && matches!(args[..], [Expr::Integer(-1), Expr::Integer(2)]) =>
    {
      true
    }
    _ => return Ok(None),
  };
  if crate::syntax::contains_inexact(z)
    || beta.iter().any(crate::syntax::contains_inexact)
  {
    return Ok(None);
  }
  let order = ev(&neg(alpha.clone()))?;
  let reciprocal = || pow(z.clone(), Expr::Integer(-1));
  // (The closed forms are not all known: what is left alone is not reported.)
  let known = |order: &Expr, rest: &[Expr]| {
    let mut arguments = vec![order.clone()];
    arguments.extend(rest.iter().cloned());
    arguments.push(id_expr("z$"));
    mittag_leffler_e_ast(&arguments).ok().filter(|closed| {
      !crate::functions::dsolve_tools::mentions_head(closed, "MittagLefflerE")
    })
  };
  let at_reciprocal = |closed: &Expr| -> Result<Expr, InterpreterError> {
    Ok(crate::syntax::substitute_variable(
      closed,
      "z$",
      &ev(&reciprocal())?,
    ))
  };
  if half {
    let Some(closed) = known(&order, &[]) else {
      return Ok(None);
    };
    let value =
      ev(&plus(vec![Expr::Integer(1), neg(at_reciprocal(&closed)?)]))?;
    if is_expr_zero(z) {
      ev(&reciprocal())?;
    }
    return Ok(Some(value));
  }
  let beta = beta.first().cloned().unwrap_or(Expr::Integer(1));
  let Some(closed) = known(&order, &[ev(&plus(vec![order.clone(), beta]))?])
  else {
    return Ok(None);
  };
  let negated = ev(&neg(at_reciprocal(&closed)?))?;
  ev(&times(vec![negated, reciprocal()])).map(Some)
}

fn mittag_leffler_unevaluated(args: Vec<Expr>) -> Expr {
  call("MittagLefflerE", args)
}

fn mittag_leffler_two_arg(
  alpha: &Expr,
  z: &Expr,
) -> Result<Expr, InterpreterError> {
  // E_alpha(0) = 1 for any alpha (only the k = 0 term survives). A Real
  // argument makes the result a machine-precision `1.`.
  if let Some(value) = mittag_leffler_negative_order(alpha, &[], z)? {
    return Ok(value);
  }
  if is_expr_zero(z) {
    if matches!(alpha, Expr::Real(_)) || matches!(z, Expr::Real(_)) {
      return Ok(Expr::Real(1.0));
    }
    return Ok(Expr::Integer(1));
  }

  // Closed forms for exact integer alpha ∈ {0, 1, 2}.
  if let Some(a) = exact_integer_value(alpha)
    && (0..=2).contains(&a)
  {
    // With a Real argument the closed form reduces to a machine-precision
    // value computed directly in f64 (so e.g. E_2(-1.0) = Cos[1] evaluates
    // rather than getting stuck as Cosh[Sqrt[-1.]]).
    if let Expr::Real(zv) = z {
      let v = match a {
        0 => 1.0 / (1.0 - zv),
        1 => zv.exp(),
        // E_2(z) = Cosh[√z] = Cos[√(−z)] for z < 0.
        _ if *zv >= 0.0 => zv.sqrt().cosh(),
        _ => (-zv).sqrt().cos(),
      };
      // E^w past even arbitrary-precision range ($MaxNumber is about
      // 10^(1.6 10^15)) is wolframscript's Overflow[].
      let w = if a == 1 { *zv } else { zv.sqrt() };
      if v.is_infinite() && a > 0 && w > 3.6e15 {
        crate::emit_message("General::ovfl: Overflow occurred in computation.");
        return Ok(crate::helpers::call0("Overflow"));
      }
      return Ok(Expr::Real(v));
    }
    match a {
      0 => {
        // 1/(1 - z)
        let one_minus_z = plus(vec![Expr::Integer(1), neg(z.clone())]);
        return crate::evaluator::evaluate_expr_to_expr(&pow(
          one_minus_z,
          Expr::Integer(-1),
        ));
      }
      1 => {
        // E^z
        return crate::evaluator::evaluate_expr_to_expr(&pow(
          id_expr("E"),
          z.clone(),
        ));
      }
      2 => {
        // Cosh[Sqrt[z]]
        let sqrt_z = call1("Sqrt", z.clone());
        return crate::evaluator::evaluate_expr_to_expr(&call1("Cosh", sqrt_z));
      }
      _ => {}
    }
  }

  if let Some(v) = mittag_leffler_inexact(&[alpha.clone(), z.clone()]) {
    return Ok(v);
  }
  // Machine arguments out of reach of the series stay.
  if matches!(z, Expr::Real(x) if *x < 0.0) {
    return Ok(mittag_leffler_unevaluated(vec![alpha.clone(), z.clone()]));
  }

  // Integer orders are averages of exponentials of the roots of `z`, or a
  // hypergeometric series from 7 on; order 1/2 is an error function.
  let template = match alpha {
    Expr::Integer(3) => {
      "E^(z$^(1/3))/3 + 2 Cos[Sqrt[3] z$^(1/3)/2]/(3 E^(z$^(1/3)/2))"
    }
    Expr::Integer(4) => "(Cos[z$^(1/4)] + Cosh[z$^(1/4)])/2",
    Expr::Integer(5) => {
      "(E^(z$^(1/5))
        + 2 E^((-1 - Sqrt[5]) z$^(1/5)/4) Cos[Sqrt[5/8 - Sqrt[5]/8] z$^(1/5)]
        + 2 E^((-1 + Sqrt[5]) z$^(1/5)/4) Cos[Sqrt[5/8 + Sqrt[5]/8] z$^(1/5)]
       )/5"
    }
    Expr::Integer(6) => {
      "(E^(-z$^(1/6)) + E^(z$^(1/6))
        + 2 Cos[Sqrt[3] z$^(1/6)/2]/E^(z$^(1/6)/2)
        + 2 E^(z$^(1/6)/2) Cos[Sqrt[3] z$^(1/6)/2])/6"
    }
    Expr::Integer(7..=1000) => {
      "HypergeometricPFQ[{}, Range[n$ - 1]/n$, z$/n$^n$]"
    }
    Expr::FunctionCall { name, args }
      if name == "Rational"
        && matches!(args[..], [Expr::Integer(1), Expr::Integer(2)]) =>
    {
      "E^(z$^2) Erfc[-z$]"
    }
    _ => return Ok(mittag_leffler_unevaluated(vec![alpha.clone(), z.clone()])),
  };
  Ok(crate::functions::primitive_rules::form(
    template,
    &[("z$", z), ("n$", alpha)],
  ))
}

fn mittag_leffler_three_arg(
  alpha: &Expr,
  beta: &Expr,
  z: &Expr,
) -> Result<Expr, InterpreterError> {
  // E_{alpha,beta}(0) = 1/Γ(beta) (only the k = 0 term survives).
  if is_expr_zero(z) {
    return crate::evaluator::evaluate_expr_to_expr(&pow(
      call1("Gamma", beta.clone()),
      Expr::Integer(-1),
    ));
  }

  if let Some(v) =
    mittag_leffler_inexact(&[alpha.clone(), beta.clone(), z.clone()])
  {
    return Ok(v);
  }

  if let Some(closed) = mittag_leffler_closed_form(alpha, beta, z) {
    return crate::evaluator::evaluate_expr_to_expr(&closed);
  }
  Ok(mittag_leffler_unevaluated(vec![
    alpha.clone(),
    beta.clone(),
    z.clone(),
  ]))
}

/// `E_{alpha,beta}(z)` for the orders 0, 1 and 2 in elementary functions and
/// incomplete Gamma functions.
fn mittag_leffler_closed_form(
  alpha: &Expr,
  beta: &Expr,
  z: &Expr,
) -> Option<Expr> {
  let exp = |e: Expr| pow(const_expr("E"), e);
  let root = || call1("Sqrt", z.clone());
  let minus = |e: Expr| times(vec![Expr::Integer(-1), e]);
  Some(match (alpha, beta) {
    (Expr::Integer(0), _) => pow(
      times(vec![
        plus(vec![Expr::Integer(1), minus(z.clone())]),
        call1("Gamma", beta.clone()),
      ]),
      Expr::Integer(-1),
    ),
    (Expr::Integer(1), Expr::Integer(b)) if *b < 1 => {
      times(vec![exp(z.clone()), pow(z.clone(), Expr::Integer(1 - b))])
    }
    (Expr::Integer(1), Expr::Integer(2)) => times(vec![
      exp(z.clone()),
      plus(vec![Expr::Integer(1), minus(exp(minus(z.clone())))]),
      pow(z.clone(), Expr::Integer(-1)),
    ]),
    (Expr::Integer(1), _)
      if !crate::functions::predicate_ast::is_numeric_q(beta)
        || matches!(beta, Expr::Integer(_)) =>
    {
      let order = plus(vec![Expr::Integer(-1), beta.clone()]);
      times(vec![
        exp(z.clone()),
        pow(z.clone(), plus(vec![Expr::Integer(1), minus(beta.clone())])),
        call("GammaRegularized", vec![order, Expr::Integer(0), z.clone()]),
      ])
    }
    (Expr::Integer(2), Expr::Integer(0)) => {
      times(vec![root(), call1("Sinh", root())])
    }
    (Expr::Integer(2), Expr::Integer(2)) => {
      times(vec![call1("Sinh", root()), pow(root(), Expr::Integer(-1))])
    }
    // `E_{2, b}(z)` is `(E_{2, b - 2}(z) - 1/(b - 3)!)/z`.
    (Expr::Integer(2), Expr::Integer(b @ 3..=34)) => {
      let z_to = |n: i128, d: i128| pow(z.clone(), make_rational(n, d));
      let falling = exp(minus(root()));
      let waves = plus(vec![
        if b % 2 == 0 { minus(falling) } else { falling },
        exp(root()),
      ]);
      let mut terms =
        vec![times(vec![make_rational(1, 2), z_to(1 - b, 2), waves])];
      for j in 1..=(b - 1) / 2 {
        let factorial: i128 = (1..b - 2 * j).product();
        terms.push(times(vec![make_rational(-1, factorial), z_to(-j, 1)]));
      }
      plus(terms)
    }
    _ => return None,
  })
}

/// `MittagLefflerE[α, (β,) z]` once an argument is inexact: real arguments
/// through the arbitrary-precision series (`mittag_leffler_bigfloat`) — a
/// machine number when any argument is one, else at the lowest argument
/// precision — and a machine complex `z` through the complex series.
fn mittag_leffler_inexact(args: &[Expr]) -> Option<Expr> {
  if !args.iter().any(super::elliptic::expr_is_inexact) {
    return None;
  }
  let call = Expr::FunctionCall {
    name: "MittagLefflerE".to_string(),
    args: args.to_vec().into(),
  };
  if args.iter().all(is_real_numeric) {
    if args.iter().any(contains_machine_real) {
      let v: Vec<f64> =
        args.iter().map(try_eval_to_f64).collect::<Option<_>>()?;
      let (a, b, z) = match v.as_slice() {
        [a, z] => (*a, 1.0, *z),
        [a, b, z] => (*a, *b, *z),
        _ => return None,
      };
      if b == 1.0
        && let Some(v) = mittag_leffler_small_order(a, z)
      {
        return Some(v);
      }
      // Past 10^15 every series and quadrature here runs for hours:
      // such arguments stay unevaluated.
      if [a, b, z].iter().any(|x| x.abs() > 1.0e15) {
        return None;
      }
      // Without cancellation the machine series is exact enough; otherwise
      // the arbitrary-precision one absorbs it.
      if b == 1.0
        && z < -0.5
        && let Some(v) = mittag_leffler_negative_axis(a, -z)
      {
        return Some(Expr::Real(v));
      }
      if let Some((re, _)) = mittag_leffler_complex_f64(a, b, (z, 0.0), 2.0) {
        return Some(Expr::Real(re));
      }
      return machine_function_value(&call).map(Expr::Real);
    }
    let p = args
      .iter()
      .filter_map(|e| match e {
        Expr::BigFloat(_, p) => Some(*p),
        _ => None,
      })
      .reduce(f64::min)?;
    return bigfloat_function_value(&call, p);
  }
  let (a, b, z) = match args {
    [a, z] => (try_eval_to_f64(a)?, 1.0, try_extract_complex_float(z)?),
    [a, b, z] => (
      try_eval_to_f64(a)?,
      try_eval_to_f64(b)?,
      try_extract_complex_float(z)?,
    ),
    _ => return None,
  };
  let (re, im) = mittag_leffler_complex_f64(a, b, z, 1e6)?;
  Some(build_complex_float_expr(re, im))
}

/// `E_α(z)` for a machine order `0 ≤ α < 1` where the series is hopeless:
/// `E_0(z) = 1/(1 − z)`, and for `z > 1` with `z^(1/α)` past the machine
/// exponent range the leading asymptotic term `Exp[z^(1/α)]/α` (the
/// algebraic tail is far below its last digit), which is how wolframscript
/// evaluates it — an arbitrary-precision number past the machine range, and
/// `Overflow[]` past `$MaxNumber`. The series would need about `z^(1/α)`
/// terms: `MittagLefflerE[0.01, 2.]` never finished.
fn mittag_leffler_small_order(a: f64, z: f64) -> Option<Expr> {
  if a == 0.0 {
    return Some(Expr::Real(1.0 / (1.0 - z)));
  }
  if !(a > 0.0 && a < 1.0 && z > 1.0) {
    return None;
  }
  let t = z.powf(1.0 / a);
  if t < 700.0 {
    return None;
  }
  // Past the arbitrary-precision range, as in Power's overflow check.
  if t * std::f64::consts::LOG10_E
    > super::numerical::MAX_BIGFLOAT_DECIMAL_EXPONENT
  {
    crate::emit_message("General::ovfl: Overflow occurred in computation.");
    return Some(call0("Overflow"));
  }
  crate::evaluator::evaluate_expr_to_expr(&times(vec![
    call1("Exp", Expr::Real(t)),
    Expr::Real(1.0 / a),
  ]))
  .ok()
}

/// `E_α(-x)` for `0 < α < 1`, `x > 0`, where the power series cancels:
/// the Laplace-type representation (`u = s^α` in Gorenflo–Mainardi's)
/// `E_α(-x) = sin(απ)/(απ) ∫₀^∞ e^(-u^(1/α)) x / (u² + 2 x u cos(απ) + x²) du`,
/// summed by composite Gauss–Legendre quadrature.
fn mittag_leffler_negative_axis(alpha: f64, x: f64) -> Option<f64> {
  if !(alpha > 0.0 && alpha < 1.0 && x > 0.0) {
    return None;
  }
  let pi = std::f64::consts::PI;
  let c = (alpha * pi).cos();
  // e^(-u^(1/α)) < 1e-20 beyond u = 46^α.
  let upper = 46f64.powf(alpha);
  let f = |u: f64| {
    (-u.powf(1.0 / alpha)).exp() * x / (u * u + 2.0 * x * u * c + x * x)
  };
  // Panels fine enough for the peak of width ~ x sin(απ) near max(0, -x cos(απ)).
  let width = (x * (alpha * pi).sin()).clamp(1e-3, 1.0) / 4.0;
  let panels = ((upper / width).ceil() as usize).clamp(8, 20_000);
  let h = upper / panels as f64;
  let gl = |a: f64, b: f64| -> f64 {
    let (mid, half) = (f64::midpoint(a, b), (b - a) / 2.0);
    super::gamma::gauss_legendre_20()
      .iter()
      .map(|&(node, weight)| weight * half * f(mid + node * half))
      .sum()
  };
  // u^(1/α) is not smooth at 0 for non-integer 1/α: grade the first panel
  // geometrically toward 0.
  let mut sum = gl(0.0, h * 2f64.powi(-40));
  for j in (0..40).rev() {
    sum += gl(h * 2f64.powi(-j - 1), h * 2f64.powi(-j));
  }
  for k in 1..panels {
    sum += gl(k as f64 * h, (k + 1) as f64 * h);
  }
  let v = (alpha * pi).sin() / (alpha * pi) * sum;
  v.is_finite().then_some(v)
}

/// `E_{α,β}(z) = Σ_k z^k / Γ(α k + β)` for real `α > 0`, `β` and machine
/// complex `z`. `None` when the largest term exceeds the sum more than
/// `max_loss` times (the cancellation would eat the machine digits).
fn mittag_leffler_complex_f64(
  alpha: f64,
  beta: f64,
  z: (f64, f64),
  max_loss: f64,
) -> Option<(f64, f64)> {
  if alpha <= 0.0 {
    return None;
  }
  let (mut sr, mut si) = (0.0f64, 0.0f64);
  let (mut pr, mut pi) = (1.0f64, 0.0f64);
  let mut max_term = 0.0f64;
  for k in 0..20_000 {
    let x = alpha * k as f64 + beta;
    let g = gamma_fn(x);
    let rg = if g.is_finite() && g != 0.0 {
      1.0 / g
    } else {
      0.0
    };
    let (tr, ti) = (pr * rg, pi * rg);
    sr += tr;
    si += ti;
    let t = tr.hypot(ti);
    max_term = max_term.max(t);
    if k > 5 && x > 2.0 && t <= 1e-17 * sr.hypot(si) {
      break;
    }
    (pr, pi) = (pr * z.0 - pi * z.1, pr * z.1 + pi * z.0);
    if !pr.is_finite() || !pi.is_finite() {
      return None;
    }
  }
  (max_term <= max_loss * sr.hypot(si).max(1e-300)).then_some((sr, si))
}

/// ProductLog[z] - Lambert W function (principal branch)
/// Whether `e` is `E^(-1)` in either the BinaryOp or FunctionCall spelling.
fn is_e_pow_neg1(e: &Expr) -> bool {
  let is_e =
    |x: &Expr| matches!(x, Expr::Identifier(s) | Expr::Constant(s) if s == "E");
  match e {
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      left,
      right,
    } => is_e(left) && matches!(right.as_ref(), Expr::Integer(-1)),
    Expr::FunctionCall { name, args } if name == "Power" && args.len() == 2 => {
      is_e(&args[0]) && matches!(&args[1], Expr::Integer(-1))
    }
    _ => false,
  }
}

/// Whether `e` is the exact expression `-1/E` (the branch point of W). It is
/// represented as `Times[-1, Power[E, -1]]`, but also accept the `Divide[-1, E]`
/// spelling defensively.
fn is_neg_inv_e(e: &Expr) -> bool {
  match e {
    Expr::FunctionCall { name, args } if name == "Times" && args.len() == 2 => {
      matches!(&args[0], Expr::Integer(-1)) && is_e_pow_neg1(&args[1])
    }
    Expr::BinaryOp {
      op: BinaryOperator::Divide,
      left,
      right,
    } => {
      matches!(left.as_ref(), Expr::Integer(-1))
        && matches!(
          right.as_ref(),
          Expr::Identifier(s) | Expr::Constant(s) if s == "E"
        )
    }
    _ => false,
  }
}

/// Whether `e` contains an inexact (machine) number.
fn product_log_is_inexact(e: &Expr) -> bool {
  match e {
    Expr::Real(_) | Expr::BigFloat(_, _) => true,
    Expr::BinaryOp { left, right, .. } => {
      product_log_is_inexact(left) || product_log_is_inexact(right)
    }
    Expr::UnaryOp { operand, .. } => product_log_is_inexact(operand),
    Expr::FunctionCall { args, .. } | Expr::List(args) => {
      args.iter().any(product_log_is_inexact)
    }
    _ => false,
  }
}

/// The real branch W_{-1}(z) of the Lambert W function, defined for
/// z in [-1/e, 0), where it decreases from -1 (at -1/e) to -∞ (at 0⁻).
/// Solves w·e^w = z by Halley's method; returns None outside the real domain.
fn lambert_w_m1_real(z: f64) -> Option<f64> {
  let e = std::f64::consts::E;
  let inv_e = -1.0 / e;
  if !z.is_finite() || z >= 0.0 || z < inv_e - 1e-12 {
    return None;
  }
  if z <= inv_e + 1e-15 {
    return Some(-1.0);
  }
  // Initial guess: asymptotic form near 0, square-root series near -1/e.
  let mut w = if z > -0.3 {
    let l1 = (-z).ln();
    l1 - (-l1).ln()
  } else {
    -1.0 - (2.0 * (1.0 + e * z)).max(0.0).sqrt()
  };
  for _ in 0..100 {
    let ew = w.exp();
    let f = w * ew - z;
    if f.abs() < 1e-15 * z.abs().max(1e-16) {
      break;
    }
    let wp1 = w + 1.0;
    w -= f / (ew * wp1 - (w + 2.0) * f / (2.0 * wp1));
  }
  Some(w)
}

/// Branch `k` of the Lambert W function at the complex point `zr + i zi`,
/// by Halley's method from the asymptotic guess
/// `L1 - ln(L1)`, `L1 = ln z + 2πik`.
fn lambert_w_complex(k: i128, zr: f64, zi: f64) -> Option<(f64, f64)> {
  if !(zr.is_finite() && zi.is_finite()) || (zr == 0.0 && zi == 0.0) {
    return None;
  }
  let cmul = |a: (f64, f64), b: (f64, f64)| {
    (a.0 * b.0 - a.1 * b.1, a.0 * b.1 + a.1 * b.0)
  };
  let cdiv = |a: (f64, f64), b: (f64, f64)| {
    let d = b.0 * b.0 + b.1 * b.1;
    ((a.0 * b.0 + a.1 * b.1) / d, (a.1 * b.0 - a.0 * b.1) / d)
  };
  let cln =
    |a: (f64, f64)| ((a.0 * a.0 + a.1 * a.1).sqrt().ln(), a.1.atan2(a.0));
  let cexp = |a: (f64, f64)| {
    let m = a.0.exp();
    (m * a.1.cos(), m * a.1.sin())
  };
  let two_pi_k = 2.0 * std::f64::consts::PI * k as f64;
  let l1 = {
    let l = cln((zr, zi));
    (l.0, l.1 + two_pi_k)
  };
  let l2 = cln(l1);
  let mut w = (l1.0 - l2.0, l1.1 - l2.1);
  for _ in 0..200 {
    let ew = cexp(w);
    let f = {
      let p = cmul(w, ew);
      (p.0 - zr, p.1 - zi)
    };
    if (f.0 * f.0 + f.1 * f.1).sqrt() <= 1e-15 * (zr.hypot(zi)).max(1e-300) {
      break;
    }
    let wp1 = (w.0 + 1.0, w.1);
    let wp2 = (w.0 + 2.0, w.1);
    let d1 = cmul(ew, wp1);
    let d2 = cdiv(cmul(wp2, f), (2.0 * wp1.0, 2.0 * wp1.1));
    let step = cdiv(f, (d1.0 - d2.0, d1.1 - d2.1));
    if !(step.0.is_finite() && step.1.is_finite()) {
      return None;
    }
    w = (w.0 - step.0, w.1 - step.1);
  }
  Some(w)
}

/// The principal branch W_0(x) for real x >= -1/E, by Halley's method; NaN
/// below that.
pub(crate) fn lambert_w0(x: f64) -> f64 {
  if x < -1.0 / std::f64::consts::E {
    return f64::NAN;
  }
  // The branch point.
  if x <= -1.0 / std::f64::consts::E + 1e-16 {
    return -1.0;
  }
  let mut w = if x < 1.0 { x } else { x.ln() };
  for _ in 0..50 {
    let ew = w.exp();
    let delta = w * ew - x;
    if delta.abs() < 1e-15 {
      break;
    }
    w -= delta / (ew * (w + 1.0) - (w + 2.0) * delta / (2.0 * (w + 1.0)));
  }
  w
}

pub fn product_log_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.is_empty() || args.len() > 2 {
    return Err(InterpreterError::EvaluationError(
      "ProductLog expects 1 or 2 arguments".into(),
    ));
  }

  // Two-argument form: ProductLog[k, z] — branch k of Lambert W. `N` turns
  // the branch index into a machine real, so `-1.` names branch -1 too.
  if args.len() == 2 {
    let branch = match &args[0] {
      Expr::Integer(k) => Some(*k),
      Expr::Real(k) if k.fract() == 0.0 && k.abs() < 1e9 => Some(*k as i128),
      _ => None,
    };
    // ProductLog[0, z] == ProductLog[z] (principal branch)
    if branch == Some(0) {
      return product_log_ast(&args[1..]);
    }
    // Arbitrary-precision arguments.
    if let Some(precision) = args
      .iter()
      .filter_map(|e| match e {
        Expr::BigFloat(_, p) => Some(*p),
        _ => None,
      })
      .reduce(f64::min)
      && let Some(value) =
        bigfloat_function_value(&unevaluated("ProductLog", args), precision)
    {
      return Ok(value);
    }
    // Exact special value W_{-1}(-1/e) = -1.
    if branch == Some(-1) && is_neg_inv_e(&args[1]) {
      return Ok(Expr::Integer(-1));
    }
    // Numeric only for inexact arguments (matching wolframscript, which
    // keeps exact arguments symbolic).
    if let Some(k) = branch
      && (product_log_is_inexact(&args[1]) || product_log_is_inexact(&args[0]))
    {
      // W_{-1} is real on [-1/e, 0).
      if k == -1
        && let Some(z) = try_eval_to_f64(&args[1])
        && let Some(w) = lambert_w_m1_real(z)
      {
        return Ok(Expr::Real(w));
      }
      if let Some((zr, zi)) =
        crate::functions::math_ast::try_extract_complex_float(&args[1])
        && let Some((wr, wi)) = lambert_w_complex(k, zr, zi)
      {
        return Ok(build_complex_float_expr(wr, wi));
      }
    }
    // Otherwise return unevaluated
    return Ok(unevaluated("ProductLog", args));
  }

  // ProductLog[-1/E] = -1 (principal branch at the branch point).
  if is_neg_inv_e(&args[0]) {
    return Ok(Expr::Integer(-1));
  }

  // `ProductLog[n Log[n]]` is `Log[n]`.
  let (mut coefficient, mut logarithm) = (Vec::new(), None);
  for factor in
    crate::functions::polynomial_ast::collect_multiplicative_factors(&args[0])
  {
    match &factor {
      Expr::FunctionCall { name, args: of }
        if name == "Log" && of.len() == 1 && logarithm.is_none() =>
      {
        logarithm = Some(of[0].clone());
      }
      _ => coefficient.push(factor),
    }
  }
  if let Some(n @ Expr::Integer(2..)) = &logarithm
    && matches!(coefficient.as_slice(), [c] if crate::evaluator::expr_equal(c, n))
  {
    return Ok(call1("Log", n.clone()));
  }
  // (And that of 1/2 is above -1, still on this branch.)
  if let Some(Expr::Integer(2)) = &logarithm
    && matches!(coefficient.as_slice(), [c]
      if crate::functions::math_ast::expr_to_rational(c) == Some((-1, 2)))
  {
    return crate::evaluator::evaluate_expr_to_expr(&neg1(call1(
      "Log",
      Expr::Integer(2),
    )));
  }
  match &args[0] {
    // ProductLog[0] = 0
    Expr::Integer(0) => return Ok(Expr::Integer(0)),
    // ProductLog[E] = 1
    Expr::Identifier(s) if s == "E" => return Ok(Expr::Integer(1)),
    Expr::Constant(s) if s == "E" => return Ok(Expr::Integer(1)),
    // ProductLog[x.] for float
    Expr::Real(f) if *f >= -1.0 / std::f64::consts::E => {
      return Ok(Expr::Real(lambert_w0(*f)));
    }
    // ProductLog[x.] for x < -1/E — principal branch goes complex.
    // The series expansion W_0(z) = -1 + p - p²/3 + 11p³/72 - … with
    // p = ±sqrt(2(1+e·z)) gives the starting guess; refine with complex
    // Halley.
    Expr::Real(f) if !f.is_nan() && f.is_finite() => {
      let x = *f;
      let one_plus_ex = 1.0 + std::f64::consts::E * x;
      // p = i·sqrt(|2·(1+e·x)|) for x < -1/E.
      let p_im = (2.0 * one_plus_ex.abs()).sqrt();
      let mut wr: f64 = -1.0;
      let mut wi: f64 = p_im;
      for _ in 0..200 {
        // e^W = e^wr · (cos(wi) + I·sin(wi))
        let ewr = wr.exp();
        let ewre = ewr * wi.cos();
        let ewim = ewr * wi.sin();
        // W·e^W
        let wewre = wr * ewre - wi * ewim;
        let wewim = wr * ewim + wi * ewre;
        // delta = W·e^W − z (z = x + 0·I)
        let dre = wewre - x;
        let dim = wewim;
        let dmag2 = dre * dre + dim * dim;
        if dmag2 < 1e-36 {
          break;
        }
        // num1 = e^W · (W + 1)
        let wp1_re = wr + 1.0;
        let wp1_im = wi;
        let n1_re = ewre * wp1_re - ewim * wp1_im;
        let n1_im = ewre * wp1_im + ewim * wp1_re;
        // num2 = (W + 2) · delta / (2·(W + 1))
        let wp2_re = wr + 2.0;
        let wp2_im = wi;
        let prod_re = wp2_re * dre - wp2_im * dim;
        let prod_im = wp2_re * dim + wp2_im * dre;
        let denom_re = 2.0 * wp1_re;
        let denom_im = 2.0 * wp1_im;
        let denom_mag2 = denom_re * denom_re + denom_im * denom_im;
        let n2_re = (prod_re * denom_re + prod_im * denom_im) / denom_mag2;
        let n2_im = (prod_im * denom_re - prod_re * denom_im) / denom_mag2;
        // denom_total = num1 - num2
        let dt_re = n1_re - n2_re;
        let dt_im = n1_im - n2_im;
        let dt_mag2 = dt_re * dt_re + dt_im * dt_im;
        // step = delta / denom_total
        let step_re = (dre * dt_re + dim * dt_im) / dt_mag2;
        let step_im = (dim * dt_re - dre * dt_im) / dt_mag2;
        wr -= step_re;
        wi -= step_im;
      }
      return Ok(build_complex_float_expr(wr, wi));
    }
    _ => {}
  }
  Ok(unevaluated("ProductLog", args))
}

/// Helper: convert a list of Expr to Vec<f64>, returning None if any element is not numeric
fn expr_list_to_f64_vec(list: &[Expr]) -> Option<Vec<f64>> {
  list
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
    .collect()
}

/// MeijerG[{{a1,...,an}, {an+1,...,ap}}, {{b1,...,bm}, {bm+1,...,bq}}, z]
/// Meijer G-function
/// MeijerG[alist, blist, z, r] - the generalized Meijer G-function, whose
/// Mellin-Barnes integrand uses Gamma functions of r s. Substituting t = r s
/// gives MeijerG[alist, blist, z^(1/r)] for a positive real z and r > 0; a
/// list z is threaded over. Other arguments stay unevaluated.
fn meijer_g_scaled(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let (alist, blist, z, r) = (&args[0], &args[1], &args[2], &args[3]);
  if let Expr::List(zs) = z {
    return zs
      .iter()
      .map(|zi| {
        meijer_g_scaled(&[alist.clone(), blist.clone(), zi.clone(), r.clone()])
      })
      .collect::<Result<Vec<_>, _>>()
      .map(|v| Expr::List(v.into()));
  }
  if matches!(r, Expr::Integer(1)) {
    return meijer_g_ast(&args[..3]);
  }
  // r = n or r = 1/n: the closed forms in powers of z (see
  // meijer_g_closed_form).
  let scale = match r {
    Expr::Integer(n) if *n >= 2 => Some((1, *n)),
    Expr::FunctionCall { name, args: q } if name == "Rational" => {
      match q.as_slice() {
        [Expr::Integer(1), Expr::Integer(n)] if *n >= 2 => Some((*n, 1)),
        _ => None,
      }
    }
    _ => None,
  };
  if let Some(m) = scale
    && let Some(closed) = meijer_g_closed_form(alist, blist, z, m)?
  {
    return Ok(closed);
  }
  let positive = |e: &Expr| try_eval_to_f64(e).is_some_and(|v| v > 0.0);
  if !positive(r) || !positive(z) {
    return Ok(unevaluated("MeijerG", args));
  }
  let w = crate::evaluator::evaluate_expr_to_expr(&pow2(
    z.clone(),
    div2(Expr::Integer(1), r.clone()),
  ))?;
  let result = meijer_g_ast(&[alist.clone(), blist.clone(), w])?;
  if matches!(&result, Expr::FunctionCall { name, .. } if name == "MeijerG") {
    return Ok(unevaluated("MeijerG", args));
  }
  Ok(result)
}

/// The elementary and Bessel closed forms of the Meijer G-functions with
/// one pole series, as wolframscript writes them, for `MeijerG[…, z, r]`
/// with `1/r = m` given as `(numerator, denominator)`, one of them 1:
/// `G^{1,0}_{0,1}(b; z) = z^b/E^z`,
/// `G^{1,1}_{1,1}(a; b; z) = z^b*(1 + z)^(-1 + a - b)*Gamma[1 - a + b]`,
/// `G^{1,0}_{0,2}(a, b; z) = z^(a + (-a + b)/2)*BesselJ[a - b, 2*Sqrt[z]]`,
/// those of `z^m` written with powers of `z` (`z^(3*a)/E^z^3`). For an
/// integer `m >= 2` the Bessel form is
/// `z^(m a)*(z^(m/2))^(-a + b)*(z^m)^((a - b)/2 + (-a + b)/2)*
/// BesselJ[a - b, 2*z^(m/2)]`, for `m = 1/n` it is
/// `z^(a/n + (-a + b)/(2 n))*BesselJ[a - b, 2*z^(1/(2 n))]`. The argument
/// is a symbol, or an exact number for the elementary forms; `None` for
/// other shapes.
fn meijer_g_closed_form(
  alist: &Expr,
  blist: &Expr,
  z: &Expr,
  (m_num, m_den): (i128, i128),
) -> Result<Option<Expr>, InterpreterError> {
  use crate::evaluator::evaluate_expr_to_expr as eval;
  let lists = |e: &Expr| -> Option<(Vec<Expr>, Vec<Expr>)> {
    match e {
      Expr::List(v) if v.len() == 2 => match (&v[0], &v[1]) {
        (Expr::List(x), Expr::List(y)) => Some((x.to_vec(), y.to_vec())),
        _ => None,
      },
      _ => None,
    }
  };
  let (Some((an, ap)), Some((bm, bq))) = (lists(alist), lists(blist)) else {
    return Ok(None);
  };
  let symbol = matches!(z, Expr::Identifier(_));
  let exact_number = matches!(z, Expr::Integer(_))
    || matches!(z, Expr::FunctionCall { name, .. } if name == "Rational");
  // z = 0 is left to the residue evaluation (`G^{1,0}_{0,1}(0; 0) = 1`).
  if (!symbol && !exact_number) || matches!(z, Expr::Integer(0)) {
    return Ok(None);
  }
  let m = make_rational(m_num, m_den);
  let unit = m_num == 1 && m_den == 1;
  // G^{0,1}_{1,0}(z | a) = z^(a - 1) E^(-1/z).
  if unit
    && let [a] = &an[..]
    && ap.is_empty()
    && bm.is_empty()
    && bq.is_empty()
  {
    return eval(&times2(
      pow(z.clone(), plus2(Expr::Integer(-1), a.clone())),
      pow(
        const_expr("E"),
        times2(Expr::Integer(-1), pow(z.clone(), Expr::Integer(-1))),
      ),
    ))
    .map(Some);
  }
  // z^(m k).
  let zpow = |k: Expr| -> Expr {
    if unit {
      pow2(z.clone(), k)
    } else {
      pow2(z.clone(), times(vec![m.clone(), k]))
    }
  };
  // w = z^m and its square root.
  let w = if unit {
    z.clone()
  } else {
    pow2(z.clone(), m.clone())
  };
  let sqrt_w = if unit {
    call1("Sqrt", z.clone())
  } else {
    pow2(z.clone(), make_rational(m_num, 2 * m_den))
  };
  let neg = |e: Expr| times(vec![Expr::Integer(-1), e]);
  let result =
    match (an.as_slice(), ap.as_slice(), bm.as_slice(), bq.as_slice()) {
      ([], [], [b], []) => times(vec![zpow(b.clone()), call1("Exp", neg(w))]),
      ([a], [], [b], []) => times(vec![
        zpow(b.clone()),
        pow2(
          plus(vec![Expr::Integer(1), w]),
          plus(vec![Expr::Integer(-1), a.clone(), neg(b.clone())]),
        ),
        call1(
          "Gamma",
          plus(vec![Expr::Integer(1), neg(a.clone()), b.clone()]),
        ),
      ]),
      ([], [], [a], [b]) if symbol => {
        let scaled =
          |c: (i128, i128), e: Expr| times(vec![make_rational(c.0, c.1), e]);
        let b_minus_a = plus(vec![neg(a.clone()), b.clone()]);
        let bessel = call(
          "BesselJ",
          vec![
            plus(vec![a.clone(), neg(b.clone())]),
            times(vec![Expr::Integer(2), sqrt_w.clone()]),
          ],
        );
        if m_den == 1 && m_num >= 2 {
          times(vec![
            zpow(a.clone()),
            pow2(sqrt_w, b_minus_a.clone()),
            pow2(
              w,
              plus(vec![
                scaled((1, 2), plus(vec![a.clone(), neg(b.clone())])),
                scaled((1, 2), b_minus_a),
              ]),
            ),
            bessel,
          ])
        } else {
          times(vec![
            pow2(
              z.clone(),
              plus(vec![
                scaled((m_num, m_den), a.clone()),
                scaled((m_num, 2 * m_den), b_minus_a),
              ]),
            ),
            bessel,
          ])
        }
      }
      // One series of residues, in a regularized hypergeometric function.
      (an, ap, [b], bq)
        if (1..=2).contains(&bq.len())
          && an.len() + ap.len() <= 1 + bq.len()
          && (ap.is_empty() && !an.is_empty()
            || an.is_empty() && ap.len() == 1) =>
      {
        let from = |c: &Expr| {
          eval(&plus(vec![Expr::Integer(1), b.clone(), neg(c.clone())]))
        };
        let upper = an
          .iter()
          .chain(ap)
          .map(from)
          .collect::<Result<Vec<_>, _>>()?;
        let lower = bq.iter().map(from).collect::<Result<Vec<_>, _>>()?;
        let argument = if an.is_empty() { w } else { neg(w) };
        // (The Gamma function of a number is taken out.)
        let regular = lower.iter().all(|c| {
          try_eval_to_f64(c).is_some_and(|v| v > 0.0 || v.fract() != 0.0)
        });
        let function = match (&upper[..], &lower[..]) {
          ([a], [c]) if regular => div2(
            call("Hypergeometric1F1", vec![a.clone(), c.clone(), argument]),
            call1("Gamma", c.clone()),
          ),
          ([a, d], [c]) if regular => div2(
            call(
              "Hypergeometric2F1",
              vec![a.clone(), d.clone(), c.clone(), argument],
            ),
            call1("Gamma", c.clone()),
          ),
          ([a], [c]) => call(
            "Hypergeometric1F1Regularized",
            vec![a.clone(), c.clone(), argument],
          ),
          ([a, d], [c]) => call(
            "Hypergeometric2F1Regularized",
            vec![a.clone(), d.clone(), c.clone(), argument],
          ),
          _ => call(
            "HypergeometricPFQRegularized",
            vec![
              Expr::List(upper.clone().into()),
              Expr::List(lower.into()),
              argument,
            ],
          ),
        };
        let mut factors = vec![zpow(b.clone())];
        if an.is_empty() {
          factors.push(pow2(
            call1("Gamma", plus(vec![ap[0].clone(), neg(b.clone())])),
            Expr::Integer(-1),
          ));
        } else {
          factors.extend(upper.iter().map(|a| call1("Gamma", a.clone())));
        }
        factors.push(function);
        times(factors)
      }
      _ => return Ok(None),
    };
  Ok(Some(eval(&result)?))
}

/// The value of `G^{1,0}_{0,1}` and `G^{1,1}_{1,1}` at a machine number, from
/// their closed forms: the residue series diverges for `|z| >= 1`.
fn meijer_g_machine_closed_form(
  args: &[Expr],
) -> Result<Option<Expr>, InterpreterError> {
  let sizes = |e: &Expr| match e {
    Expr::List(v) => match &v[..] {
      [Expr::List(x), Expr::List(y)] => Some((x.len(), y.len())),
      _ => None,
    },
    _ => None,
  };
  let one_or_none = matches!(sizes(&args[0]), Some((0 | 1, 0)))
    && sizes(&args[1]) == Some((1, 0));
  if !one_or_none || !matches!(&args[2], Expr::Real(z) if *z > 0.0) {
    return Ok(None);
  }
  let z = "MeijerG$z";
  let Some(closed) =
    meijer_g_closed_form(&args[0], &args[1], &id_expr(z), (1, 1))?
  else {
    return Ok(None);
  };
  let value = crate::quietly(|| {
    crate::evaluator::evaluate_expr_to_expr(&call1(
      "N",
      crate::syntax::substitute_variable(&closed, z, &args[2]),
    ))
  })?;
  Ok(try_extract_complex_float(&value).map(|_| value))
}

pub fn meijer_g_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() == 4 {
    return meijer_g_scaled(args);
  }
  if args.len() != 3 {
    return Ok(unevaluated("MeijerG", args));
  }
  // `z^b E^(-z)` at the origin is the power alone.
  if let [Expr::List(a), Expr::List(b), Expr::Integer(0)] = args
    && matches!(&a[..], [Expr::List(p), Expr::List(q)]
      if p.is_empty() && q.is_empty())
    && let [Expr::List(first), Expr::List(second)] = &b[..]
    && let [exponent] = &first[..]
    && second.is_empty()
    && !matches!(exponent, Expr::Integer(0))
  {
    return crate::quietly(|| {
      crate::evaluator::evaluate_expr_to_expr(&pow2(
        Expr::Integer(0),
        exponent.clone(),
      ))
    });
  }
  if let Some(closed) =
    meijer_g_closed_form(&args[0], &args[1], &args[2], (1, 1))?
  {
    return Ok(closed);
  }
  if let Some(value) = meijer_g_machine_closed_form(args)? {
    return Ok(value);
  }
  // wolframscript emits `MeijerG::hdiv` when the upper/lower parameter
  // arguments aren't both nested length-2 lists. Trigger the same warning
  // at the entry point so callers like `MeijerG[1, 2, 3]` produce a
  // matching message.
  let upper_ok = matches!(&args[0], Expr::List(v) if v.len() == 2 && matches!(&v[0], Expr::List(_)) && matches!(&v[1], Expr::List(_)));
  let lower_ok = matches!(&args[1], Expr::List(v) if v.len() == 2 && matches!(&v[0], Expr::List(_)) && matches!(&v[1], Expr::List(_)));
  // Without a parameter in either first list there is no contour.
  let no_contour = |e: &Expr| {
    matches!(e, Expr::List(v)
      if matches!(v.first(), Some(Expr::List(l)) if l.is_empty()))
  };
  if !upper_ok || !lower_ok || no_contour(&args[0]) && no_contour(&args[1]) {
    crate::emit_message(&crate::syntax::format_message_pieces(&[
      crate::syntax::MessagePiece::Text("MeijerG::hdiv: MeijerG[".to_string()),
      crate::syntax::MessagePiece::Expr(&args[0]),
      crate::syntax::MessagePiece::Text(", ".to_string()),
      crate::syntax::MessagePiece::Expr(&args[1]),
      crate::syntax::MessagePiece::Text(", ".to_string()),
      crate::syntax::MessagePiece::Expr(&args[2]),
      crate::syntax::MessagePiece::Text(
        "] does not exist. Arguments are not consistent.".to_string(),
      ),
    ]));
    return Ok(unevaluated("MeijerG", args));
  }

  // Parse upper parameters: {{a1,...,an}, {an+1,...,ap}}
  let (upper_n, upper_rest) = match &args[0] {
    Expr::List(v) if v.len() == 2 => {
      let list_n = match &v[0] {
        Expr::List(l) => l.clone(),
        _ => {
          return Ok(unevaluated("MeijerG", args));
        }
      };
      let list_rest = match &v[1] {
        Expr::List(l) => l.clone(),
        _ => {
          return Ok(unevaluated("MeijerG", args));
        }
      };
      (list_n, list_rest)
    }
    _ => {
      return Ok(unevaluated("MeijerG", args));
    }
  };

  // Parse lower parameters: {{b1,...,bm}, {bm+1,...,bq}}
  let (lower_m, lower_rest) = match &args[1] {
    Expr::List(v) if v.len() == 2 => {
      let list_m = match &v[0] {
        Expr::List(l) => l.clone(),
        _ => {
          return Ok(unevaluated("MeijerG", args));
        }
      };
      let list_rest = match &v[1] {
        Expr::List(l) => l.clone(),
        _ => {
          return Ok(unevaluated("MeijerG", args));
        }
      };
      (list_m, list_rest)
    }
    _ => {
      return Ok(unevaluated("MeijerG", args));
    }
  };

  let z = &args[2];

  let n = upper_n.len(); // number of a parameters in first list
  let _p = n + upper_rest.len(); // total number of upper parameters
  let m = lower_m.len(); // number of b parameters in first list
  let _q = m + lower_rest.len(); // total number of lower parameters

  // Consistency check: need m > 0 or n > 0, and p+q < 2(m+n) or other conditions
  if m == 0 && n == 0 {
    // No poles to sum over - function doesn't exist
    return Ok(unevaluated("MeijerG", args));
  }

  // MeijerG[{{}, {}}, {{0}, {}}, 0] = 1
  if let Expr::Integer(0) = z
    && n == 0
    && m == 1
    && lower_rest.is_empty()
    && upper_n.is_empty()
    && upper_rest.is_empty()
    && let Some(b0) = expr_to_i128(&lower_m[0])
    && b0 == 0
  {
    return Ok(Expr::Integer(1));
  }

  // MeijerG[{{1, 2}, {}}, {{3}, {}}, 1.] (machine-precision z=1) routes
  // through the closed form `2 + 3·E·ExpIntegralEi[-1]` and evaluates
  // numerically — Wolfram's residue evaluation collapses to this exact
  // form, and using ExpIntegralEi keeps the result at machine precision
  // (the generic numeric residue path is only accurate to ~1e-7 here).
  // Stays within the Real-z branch so the symbolic form
  // `MeijerG[{{1, 2}, {}}, {{3}, {}}, 1]` (Integer z) keeps returning
  // unevaluated, matching wolframscript.
  let is_int_or_real = |e: &Expr, target: i128| -> bool {
    matches!(e, Expr::Integer(n) if *n == target)
      || matches!(e, Expr::Real(v) if (*v - target as f64).abs() < 1e-15)
  };
  if matches!(z, Expr::Real(v) if (*v - 1.0).abs() < 1e-15)
    && n == 2
    && m == 1
    && upper_rest.is_empty()
    && lower_rest.is_empty()
    && is_int_or_real(&upper_n[0], 1)
    && is_int_or_real(&upper_n[1], 2)
    && is_int_or_real(&lower_m[0], 3)
  {
    let exact = plus(vec![
      Expr::Integer(2),
      times(vec![
        Expr::Integer(3),
        id_expr("E"),
        call1("ExpIntegralEi", Expr::Integer(-1)),
      ]),
    ]);
    return crate::evaluator::evaluate_function_call_ast("N", &[exact]);
  }

  // Try numeric evaluation
  let z_val = match z {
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
  };

  let has_real = matches!(z, Expr::Real(_))
    || upper_n.iter().any(|e| matches!(e, Expr::Real(_)))
    || upper_rest.iter().any(|e| matches!(e, Expr::Real(_)))
    || lower_m.iter().any(|e| matches!(e, Expr::Real(_)))
    || lower_rest.iter().any(|e| matches!(e, Expr::Real(_)));

  if let Some(z_val) = z_val {
    let a_n_vals = expr_list_to_f64_vec(&upper_n);
    let a_rest_vals = expr_list_to_f64_vec(&upper_rest);
    let b_m_vals = expr_list_to_f64_vec(&lower_m);
    let b_rest_vals = expr_list_to_f64_vec(&lower_rest);

    if let (Some(a_n), Some(a_rest), Some(b_m), Some(b_rest)) =
      (a_n_vals, a_rest_vals, b_m_vals, b_rest_vals)
    {
      // Check hdiv condition: a_i - b_j must not be a positive integer
      // for i=1,...,n and j=1,...,m
      for &ai in &a_n {
        for &bj in &b_m {
          let diff = ai - bj;
          if diff > 0.0
            && (diff - diff.round()).abs() < 1e-14
            && diff.round() >= 1.0
          {
            // hdiv: function does not exist
            return Ok(unevaluated("MeijerG", args));
          }
        }
      }

      // All parameters are numeric - compute
      let mut all_a = a_n.clone();
      all_a.extend_from_slice(&a_rest);
      let mut all_b = b_m.clone();
      all_b.extend_from_slice(&b_rest);

      if has_real || matches!(z, Expr::Real(_)) {
        let result = meijer_g_numeric(n, m, &all_a, &all_b, z_val);
        if result.is_finite() {
          return Ok(Expr::Real(result));
        }
      } else {
        // Integer/rational args - only evaluate via N[]
        // Return unevaluated for pure integer/rational input
        return Ok(unevaluated("MeijerG", args));
      }
    }
  }

  Ok(unevaluated("MeijerG", args))
}

/// Numeric evaluation of MeijerG using residue series.
///
/// G^{m,n}_{p,q}(z | a_1,...,a_p; b_1,...,b_q) =
///   -Σ Res[integrand, s = b_h + k] for h=0..m-1, k=0,1,2,...
fn meijer_g_numeric(n: usize, m: usize, a: &[f64], b: &[f64], z: f64) -> f64 {
  let p = a.len();
  let q = b.len();

  // z = 0 special case
  if z == 0.0 {
    if m == 1 && b[0] == 0.0 && n == 0 && p == 0 {
      return 1.0;
    }
    return f64::NAN;
  }

  // Choose convergent series:
  // Left series (poles of Γ(b_j-s)) converges when q > p, or q = p and |z| < 1
  // Right series (poles of Γ(1-a_j+s)) converges when p > q, or p = q and |z| > 1
  // For right series, use the inversion formula: G^{m,n}_{p,q}(z) = G^{n,m}_{q,p}(1/z | ...)
  let use_left = if q > p {
    true
  } else if p > q {
    false
  } else {
    // p == q
    z.abs() <= 1.0
  };

  if use_left {
    meijer_g_direct_series(n, m, p, q, a, b, z)
  } else {
    // Apply inversion: G^{m,n}_{p,q}(z | a; b) = G^{n,m}_{q,p}(1/z | 1-b; 1-a)
    // The parameter order is preserved: new upper = {1-b_1,...,1-b_q}
    //                                   new lower = {1-a_1,...,1-a_p}
    // with new_n = m (first m upper params), new_m = n (first n lower params)
    let new_a: Vec<f64> = b.iter().map(|&bi| 1.0 - bi).collect();
    let new_b: Vec<f64> = a.iter().map(|&ai| 1.0 - ai).collect();
    let new_n = m;
    let new_m = n;
    let new_p = q;
    let new_q = p;
    meijer_g_direct_series(new_n, new_m, new_p, new_q, &new_a, &new_b, 1.0 / z)
  }
}

/// Direct residue series computation for MeijerG.
/// Computes residues numerically at each pole location, handling
/// coinciding poles and zero-pole cancellations automatically.
fn meijer_g_direct_series(
  n: usize,
  m: usize,
  p: usize,
  q: usize,
  a: &[f64],
  b: &[f64],
  z: f64,
) -> f64 {
  let max_terms = 500;

  // Evaluate the full MeijerG integrand at a point s (away from poles):
  // I(s) = ∏_{j<m} Γ(b_j-s) * ∏_{j<n} Γ(1-a_j+s) / ∏_{j≥n,j<p} Γ(a_j-s) / ∏_{j≥m,j<q} Γ(1-b_j+s) * z^s
  let eval_integrand = |s: f64| -> f64 {
    let mut val = z.powf(s);
    for j in 0..m {
      val *= gamma_fn(b[j] - s);
    }
    for j in 0..n {
      val *= gamma_fn(1.0 - a[j] + s);
    }
    for j in n..p {
      let g = gamma_fn(a[j] - s);
      if g.abs() < 1e-300 {
        return 0.0;
      }
      val /= g;
    }
    for j in m..q {
      let g = gamma_fn(1.0 - b[j] + s);
      if g.abs() < 1e-300 {
        return 0.0;
      }
      val /= g;
    }
    val
  };

  let mut total = 0.0;

  for h in 0..m {
    for k in 0..max_terms {
      let s0 = b[h] + k as f64;

      // Check if this pole location is already "owned" by a smaller h
      let mut already_counted = false;
      for j in 0..h {
        let diff = s0 - b[j];
        if diff >= -1e-14
          && (diff - diff.round()).abs() < 1e-10
          && diff.round() >= 0.0
        {
          already_counted = true;
          break;
        }
      }
      if already_counted {
        continue;
      }

      // Count apparent pole order from numerator Gamma functions
      let mut pole_order: usize = 0;
      for j in 0..m {
        let diff = s0 - b[j];
        if diff >= -1e-14 && (diff - diff.round()).abs() < 1e-10 {
          pole_order += 1;
        }
      }
      for j in 0..n {
        let arg = 1.0 - a[j] + s0;
        if arg <= 1e-14
          && (arg - arg.round()).abs() < 1e-10
          && arg.round() <= 0.0
        {
          pole_order += 1;
        }
      }

      // Count zeros from denominator 1/Γ functions
      let mut zero_order = 0;
      for j in n..p {
        let arg = a[j] - s0;
        if (arg - arg.round()).abs() < 1e-10 && arg.round() <= 0.0 {
          zero_order += 1;
        }
      }
      for j in m..q {
        let arg = 1.0 - b[j] + s0;
        if (arg - arg.round()).abs() < 1e-10 && arg.round() <= 0.0 {
          zero_order += 1;
        }
      }

      let effective_order = pole_order.saturating_sub(zero_order);

      if effective_order == 0 {
        continue; // no pole here
      }

      // Compute residue numerically using:
      // g(s) = (s-s₀)^{pole_order} * I(s)  [regularized integrand]
      // The effective pole is of order effective_order in g.
      // Residue of I at s₀ = g^{(pole_order-1)}(s₀) / (pole_order-1)!
      let res = meijer_g_numerical_residue(&eval_integrand, s0, pole_order);

      if !res.is_finite() || res.is_nan() {
        continue;
      }

      let prev_total = total;
      total -= res; // G = -Σ Res

      // Convergence check
      if k > 5 && res.abs() < 1e-14 * total.abs().max(1e-100) {
        break;
      }
      if k > 5
        && prev_total != 0.0
        && (total - prev_total).abs() < 1e-14 * total.abs().max(1e-100)
      {
        break;
      }
    }
  }

  total
}

/// Compute residue of f(s) at a pole of given apparent order using numerical differentiation.
/// Uses the regularized function g(s) = (s-s₀)^order * f(s).
/// Residue = g^{(order-1)}(s₀) / (order-1)!
///
/// IMPORTANT: We never evaluate g(s) at exactly s₀ because of 0*∞ issues.
/// Instead we use symmetric sample points offset from s₀.
fn meijer_g_numerical_residue(
  f: &dyn Fn(f64) -> f64,
  s0: f64,
  order: usize,
) -> f64 {
  let delta = 1e-4;

  let eval_g = |s: f64| -> f64 {
    let eps = s - s0;
    eps.powi(order as i32) * f(s)
  };

  let factorial = |n: usize| -> f64 {
    let mut fac = 1.0;
    for i in 2..=n {
      fac *= i as f64;
    }
    fac
  };

  if order == 1 {
    // Residue = g(s₀) = lim_{ε→0} ε * f(s₀+ε)
    // Use multiple points for Richardson extrapolation
    let g1 = eval_g(s0 + delta);
    let g2 = eval_g(s0 + delta / 2.0);
    let g3 = eval_g(s0 + delta / 4.0);
    // g should converge to the residue as δ→0
    // Use Richardson: 2*g2 - g1 (if linear error)
    let r1 = 2.0 * g2 - g1;
    let r2 = 2.0 * g3 - g2;
    // Second level Richardson
    let result = (4.0 * r2 - r1) / 3.0;
    if result.is_finite() { result } else { g3 }
  } else if order == 2 {
    // First derivative of g at s₀ using central difference (avoiding s₀)
    // g'(s₀) ≈ [g(s₀+δ) - g(s₀-δ)] / (2δ)
    // Use Richardson extrapolation for better accuracy
    let d1 = (eval_g(s0 + delta) - eval_g(s0 - delta)) / (2.0 * delta);
    let d2 = (eval_g(s0 + delta / 2.0) - eval_g(s0 - delta / 2.0)) / delta;
    // Richardson: (4*d2 - d1) / 3
    let result = (4.0 * d2 - d1) / 3.0;
    if result.is_finite() { result } else { d2 }
  } else {
    // Higher order: compute (order-1)-th derivative using finite differences
    // Use half-step offsets to avoid sampling at s₀ (where 0*∞ issues occur)
    let n_pts = order + 4;
    let values: Vec<f64> = (0..n_pts)
      .map(|i| {
        let s = s0 + (i as f64 - (n_pts as f64 - 1.0) / 2.0 + 0.5) * delta;
        eval_g(s)
      })
      .collect();

    let target_deriv = order - 1;
    let mut diff = values;
    for _ in 0..target_deriv {
      let new_len = diff.len() - 1;
      diff = (0..new_len)
        .map(|i| (diff[i + 1] - diff[i]) / delta)
        .collect();
    }

    let center = diff.len() / 2;
    diff[center] / factorial(target_deriv)
  }
}

/// StruveH[n, z] — Struve function H_n(z).
///
/// Series: H_n(z) = sum_{m=0}^{inf} (-1)^m / (Gamma(m + 3/2) * Gamma(m + n + 3/2)) * (z/2)^(2m+n+1)
/// Concrete real value of a Struve order/argument — Integer, Real, or an exact
/// Rational such as a half-integer order `1/2`. Symbolic values give None. The
/// Rational arm is what lets e.g. `StruveH[1/2, 2.0]` evaluate numerically.
fn struve_arg_to_f64(e: &Expr) -> Option<f64> {
  match e {
    Expr::Integer(n) => Some(*n as f64),
    Expr::Real(f) => Some(*f),
    Expr::FunctionCall { name, args }
      if name == "Rational" && args.len() == 2 =>
    {
      if let (Expr::Integer(p), Expr::Integer(q)) = (&args[0], &args[1]) {
        Some(*p as f64 / *q as f64)
      } else {
        None
      }
    }
    _ => None,
  }
}

/// Elementary closed form of StruveH/StruveL at half-integer order, matching
/// wolframscript's exact expression structure (so a symbolic argument renders
/// identically and a machine-Real argument evaluates to the same float). The
/// order is given as `two_nu` = 2*nu in {-3, -1, 1, 3}, e.g.
///   StruveH[ 1/2, z] = Sqrt[2 Pi]/(Pi Sqrt[z]) - Sqrt[2/Pi] Cos[z]/Sqrt[z]
///   StruveH[-1/2, z] = Sqrt[2/Pi] Sin[z]/Sqrt[z]
///   StruveH[ 3/2, z] = (Sqrt[2 Pi]/z^(3/2) + Sqrt[Pi/2] Sqrt[z])/Pi
///                      + Sqrt[2/Pi] (-(Cos[z]/z) - Sin[z])/Sqrt[z]
///   StruveH[-3/2, z] = -(Sqrt[2/Pi] (-Cos[z] + Sin[z]/z)/Sqrt[z])
/// (and the StruveL analogs with Cos/Sin -> Cosh/Sinh and the appropriate
/// signs). Returns None for orders this routine does not cover.
fn struve_half_integer_closed_form(
  is_l: bool,
  two_nu: i64,
  z: &Expr,
) -> Option<Result<Expr, InterpreterError>> {
  let int = Expr::Integer;
  let neg = |a: Expr| times2(int(-1), a);
  let pi = || const_expr("Pi");
  let sqrt = |e: Expr| call1("Sqrt", e);
  let z = || z.clone();
  let sqrt_z = || sqrt(z());
  let sqrt_2pi = || sqrt(times2(int(2), pi())); // Sqrt[2 Pi]
  let sqrt_2_over_pi = || sqrt(div2(int(2), pi())); // Sqrt[2/Pi]
  let sqrt_pi_over_2 = || sqrt(div2(pi(), int(2))); // Sqrt[Pi/2]
  // c(z), s(z): Cos/Sin for H, Cosh/Sinh for L.
  let cz = || call1(if is_l { "Cosh" } else { "Cos" }, z());
  let sz = || call1(if is_l { "Sinh" } else { "Sin" }, z());
  // z^(3/2)
  let z_32 = || pow2(z(), make_rational(3, 2));

  let expr = match two_nu {
    1 => {
      // +-Sqrt[2 Pi]/(Pi Sqrt[z]) -/+ Sqrt[2/Pi] c[z]/Sqrt[z]
      let a = div2(sqrt_2pi(), times2(pi(), sqrt_z()));
      let b = div2(times2(sqrt_2_over_pi(), cz()), sqrt_z());
      if is_l { plus2(neg(a), b) } else { minus2(a, b) }
    }
    -1 => {
      // Sqrt[2/Pi] s[z]/Sqrt[z]
      div2(times2(sqrt_2_over_pi(), sz()), sqrt_z())
    }
    3 if !is_l => {
      // (Sqrt[2 Pi]/z^(3/2) + Sqrt[Pi/2] Sqrt[z])/Pi
      //   + Sqrt[2/Pi] (-(Cos[z]/z) - Sin[z])/Sqrt[z]
      let a = div2(
        plus2(div2(sqrt_2pi(), z_32()), times2(sqrt_pi_over_2(), sqrt_z())),
        pi(),
      );
      let inner = minus2(neg(div2(cz(), z())), sz());
      let b = div2(times2(sqrt_2_over_pi(), inner), sqrt_z());
      plus2(a, b)
    }
    3 => {
      // L: -((-(Sqrt[2 Pi]/z^(3/2)) + Sqrt[Pi/2] Sqrt[z])/Pi)
      //      + ((-2 Cosh[z])/z + 2 Sinh[z])/(Sqrt[2 Pi] Sqrt[z])
      let a = neg(div2(
        plus2(
          neg(div2(sqrt_2pi(), z_32())),
          times2(sqrt_pi_over_2(), sqrt_z()),
        ),
        pi(),
      ));
      let b = div2(
        plus2(div2(times2(int(-2), cz()), z()), times2(int(2), sz())),
        times2(sqrt_2pi(), sqrt_z()),
      );
      plus2(a, b)
    }
    -3 if !is_l => {
      // -((Sqrt[2/Pi] (-Cos[z] + Sin[z]/z))/Sqrt[z])
      let inner = plus2(neg(cz()), div2(sz(), z()));
      neg(div2(times2(sqrt_2_over_pi(), inner), sqrt_z()))
    }
    -3 => {
      // (2 Cosh[z] - (2 Sinh[z])/z)/(Sqrt[2 Pi] Sqrt[z])
      let num = minus2(times2(int(2), cz()), div2(times2(int(2), sz()), z()));
      div2(num, times2(sqrt_2pi(), sqrt_z()))
    }
    _ => return None,
  };
  Some(crate::evaluator::evaluate_expr_to_expr(&expr))
}

pub fn struve_h_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 2 {
    return Err(InterpreterError::EvaluationError(
      "StruveH expects exactly 2 arguments".into(),
    ));
  }
  let n_expr = &args[0];
  let z_expr = &args[1];

  // Extract numeric values (an exact order like 1/3 included)
  let n_val = expr_to_f64(n_expr);
  let z_val = expr_to_f64(z_expr);

  // At 0 the function vanishes for every order above -1.
  if matches!(z_expr, Expr::Integer(0))
    && crate::functions::math_ast::expr_to_rational(n_expr)
      .is_some_and(|(n, d)| n > -d)
  {
    return Ok(Expr::Integer(0));
  }

  // Half-integer order +-1/2, +-3/2: elementary closed form.
  if let Some(order) = struve_arg_to_f64(n_expr) {
    let two = order * 2.0;
    if (two - two.round()).abs() < 1e-9 {
      let two_nu = two.round() as i64;
      if two_nu % 2 != 0
        && let Some(result) =
          struve_half_integer_closed_form(false, two_nu, z_expr)
      {
        return result;
      }
    }
  }

  // Numeric evaluation when both args are numeric and at least one is Real
  // Orders past 10^7 are beyond the series: they stay unevaluated.
  let is_numeric_eval = n_val.is_some_and(|n| n.abs() <= 1.0e7)
    && z_val.is_some()
    && (matches!(z_expr, Expr::Real(_)) || matches!(n_expr, Expr::Real(_)));

  if is_numeric_eval {
    let n = n_val.unwrap();
    let z = z_val.unwrap();
    let result = struve_h(n, z);
    return Ok(Expr::Real(result));
  }

  // A machine complex argument (and a real order): the power series, or
  // the real evaluation on the positive real axis (a complex number with
  // a zero imaginary part, like `0.5 + 0. I`), where it stays accurate
  // for large arguments too. There the value is real, and wolframscript
  // returns it as a plain real, without a `+ 0.*I`.
  if let Some(nu) = struve_arg_to_f64(n_expr).or(n_val)
    && crate::syntax::contains_inexact(z_expr)
    && let Some(z) =
      crate::functions::list_helpers_ast::sorting::expr_to_complex_parts(z_expr)
  {
    if z.1 == 0.0 && z.0 > 0.0 {
      let re = struve_h(nu, z.0);
      if re.is_finite() {
        return Ok(Expr::Real(re));
      }
    } else if let Some((re, im)) = struve_h_complex(nu, z) {
      return Ok(
      crate::functions::math_ast::numeric_utils::build_complex_float_expr_keep_real(
          re, im,
        ),
      );
    }
  }

  // Return unevaluated
  Ok(unevaluated("StruveH", args))
}

/// H_ν(z) for complex z by its power series
/// Σ_k (-1)^k (z/2)^(2k+ν+1) / (Γ(k+3/2) Γ(k+ν+3/2)), each term from the
/// last by the factor -(z/2)^2 / ((k+3/2)(k+ν+3/2)).
fn struve_h_complex(nu: f64, z: (f64, f64)) -> Option<(f64, f64)> {
  let g = crate::functions::math_ast::gamma::gamma_fn;
  let denom = g(1.5) * g(nu + 1.5);
  if !denom.is_finite() || denom == 0.0 {
    return None;
  }
  let mul = |a: (f64, f64), b: (f64, f64)| {
    (a.0 * b.0 - a.1 * b.1, a.0 * b.1 + a.1 * b.0)
  };
  let half = (z.0 / 2.0, z.1 / 2.0);
  // (z/2)^(ν+1) on the principal branch.
  let (r, theta) = (half.0.hypot(half.1), half.1.atan2(half.0));
  let p = nu + 1.0;
  let mag = r.powf(p);
  let mut term = (
    mag * (p * theta).cos() / denom,
    mag * (p * theta).sin() / denom,
  );
  let step = mul(half, half);
  let step = (-step.0, -step.1);
  let mut sum = term;
  for k in 0..500 {
    let k = k as f64;
    let f = 1.0 / ((k + 1.5) * (k + nu + 1.5));
    term = mul(term, (step.0 * f, step.1 * f));
    sum = (sum.0 + term.0, sum.1 + term.1);
    if term.0.hypot(term.1) <= 1e-17 * sum.0.hypot(sum.1) {
      return Some(sum);
    }
  }
  None
}

/// Machine Struve H_n(z) for real n and z (see [`struve_f64`]).
fn struve_h(n: f64, z: f64) -> f64 {
  if z == 0.0 {
    // For n < -1 with z = 0 the series diverges.
    return if n >= -1.0 { 0.0 } else { f64::NAN };
  }
  if z < 0.0 {
    // H_n(−z) = (−1)^(n+1) H_n(z) for integer n.
    if n.fract() != 0.0 {
      return f64::NAN;
    }
    let sign = if (n as i64) % 2 == 0 { -1.0 } else { 1.0 };
    return sign * struve_h(n, -z);
  }
  struve_f64(false, n, z).unwrap_or(f64::NAN)
}

/// StruveL[n, z] — Modified Struve function L_n(z).
///
/// Series: L_n(z) = sum_{m=0}^{inf} 1 / (Gamma(m + 3/2) * Gamma(m + n + 3/2)) * (z/2)^(2m+n+1)
pub fn struve_l_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 2 {
    return Err(InterpreterError::EvaluationError(
      "StruveL expects exactly 2 arguments".into(),
    ));
  }
  let n_expr = &args[0];
  let z_expr = &args[1];

  // Extract numeric values (an exact order like 1/3 included)
  let n_val = expr_to_f64(n_expr);
  let z_val = expr_to_f64(z_expr);

  // At 0 the function vanishes for every order above -1.
  if matches!(z_expr, Expr::Integer(0))
    && crate::functions::math_ast::expr_to_rational(n_expr)
      .is_some_and(|(n, d)| n > -d)
  {
    return Ok(Expr::Integer(0));
  }

  // Half-integer order +-1/2, +-3/2: elementary closed form.
  if let Some(order) = struve_arg_to_f64(n_expr) {
    let two = order * 2.0;
    if (two - two.round()).abs() < 1e-9 {
      let two_nu = two.round() as i64;
      if two_nu % 2 != 0
        && let Some(result) =
          struve_half_integer_closed_form(true, two_nu, z_expr)
      {
        return result;
      }
    }
  }

  // Numeric evaluation when both args are numeric and at least one is Real
  // Orders past 10^7 are beyond the series: they stay unevaluated.
  let is_numeric_eval = n_val.is_some_and(|n| n.abs() <= 1.0e7)
    && z_val.is_some()
    && (matches!(z_expr, Expr::Real(_)) || matches!(n_expr, Expr::Real(_)));

  if is_numeric_eval {
    let n = n_val.unwrap();
    let z = z_val.unwrap();
    let result = struve_l(n, z);
    return Ok(Expr::Real(result));
  }

  // Return unevaluated
  Ok(unevaluated("StruveL", args))
}

/// Machine modified Struve L_n(z) for real n and z (see [`struve_f64`]).
fn struve_l(n: f64, z: f64) -> f64 {
  if z == 0.0 {
    // For n < -1 with z = 0 the series diverges.
    return if n >= -1.0 { 0.0 } else { f64::NAN };
  }
  if z < 0.0 {
    // L_n(−z) = (−1)^(n+1) L_n(z) for integer n.
    if n.fract() != 0.0 {
      return f64::NAN;
    }
    let sign = if (n as i64) % 2 == 0 { -1.0 } else { 1.0 };
    return sign * struve_l(n, -z);
  }
  struve_f64(true, n, z).unwrap_or(f64::NAN)
}

/// SquareWave[t] - square wave with period 1: +1 for frac(t) in [0,1/2), -1 for [1/2,1)
/// SquareWave[{d1, d2, ...}, t] - generalized multi-level square wave
pub fn square_wave_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  match args.len() {
    1 => {
      // SquareWave[t]
      if let Some(t) = expr_to_f64(&args[0]) {
        let frac = t - t.floor();
        if frac < 0.5 {
          return Ok(Expr::Integer(1));
        }
        return Ok(Expr::Integer(-1));
      }
      // Exact rational input
      if let Expr::FunctionCall {
        name,
        args: rat_args,
      } = &args[0]
        && name == "Rational"
        && rat_args.len() == 2
        && let (Expr::Integer(n), Expr::Integer(d)) =
          (&rat_args[0], &rat_args[1])
      {
        let rem = n.rem_euclid(*d);
        // frac = rem/d, compare with 1/2 => 2*rem < d
        if 2 * rem < *d {
          return Ok(Expr::Integer(1));
        }
        return Ok(Expr::Integer(-1));
      }
      // An exact real constant (Pi, Sqrt[2]) by its numeric value.
      if crate::functions::predicate_ast::is_numeric_q(&args[0])
        && let Some(t) = crate::functions::math_ast::try_eval_to_f64(&args[0])
      {
        let frac = t - t.floor();
        return Ok(Expr::Integer(if frac < 0.5 { 1 } else { -1 }));
      }
      Ok(unevaluated("SquareWave", args))
    }
    2 => {
      // SquareWave[{min, max}, t]: max for the first half of each period,
      // min for the second; the levels are explicit numbers, and a real
      // one makes the result real.
      let number = |e: &Expr| match e {
        Expr::Integer(_)
        | Expr::BigInteger(_)
        | Expr::Real(_)
        | Expr::BigFloat(..) => true,
        Expr::FunctionCall { name, args } => {
          name == "Rational"
            && args.iter().all(|a| matches!(a, Expr::Integer(_)))
        }
        _ => false,
      };
      if let Expr::List(levels) = &args[0]
        && levels.len() == 2
        && levels.iter().all(number)
        && crate::functions::predicate_ast::is_numeric_q(&args[1])
      {
        let high = match square_wave_ast(&args[1..])? {
          Expr::Integer(s) => s > 0,
          Expr::Real(s) => s > 0.0,
          _ => match expr_to_f64(&args[1]) {
            Some(t) => t - t.floor() < 0.5,
            None => return Ok(unevaluated("SquareWave", args)),
          },
        };
        let level = &levels[usize::from(high)];
        let real = levels.iter().any(|l| matches!(l, Expr::Real(_)));
        return Ok(match (real, expr_to_f64(level)) {
          (true, Some(v)) => Expr::Real(v),
          _ => level.clone(),
        });
      }
      Ok(unevaluated("SquareWave", args))
    }
    _ => Err(InterpreterError::EvaluationError(
      "SquareWave expects 1 or 2 arguments".into(),
    )),
  }
}

/// TriangleWave[t] - triangle wave with period 1: linearly goes from 0 to 1 at t=1/4,
/// back to 0 at t=1/2, down to -1 at t=3/4, and back to 0 at t=1.
/// Formula: 4 * |frac(t + 3/4) - 1/2| - 1
/// TriangleWave[{min, max}, t] - scales output from [-1,1] to [min,max]
pub fn triangle_wave_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  match args.len() {
    1 => {
      // Integer input: TriangleWave[n] = 0 for all integers
      if let Expr::Integer(_) = &args[0] {
        return Ok(Expr::Integer(0));
      }
      // Exact rational input
      if let Expr::FunctionCall {
        name,
        args: rat_args,
      } = &args[0]
        && name == "Rational"
        && rat_args.len() == 2
        && let (Expr::Integer(n), Expr::Integer(d)) =
          (&rat_args[0], &rat_args[1])
      {
        // Compute triangle wave for n/d exactly
        // shifted = n/d + 3/4 = (4n + 3d) / (4d)
        let num = 4 * n + 3 * d;
        let den = 4 * d;
        // frac = num mod den / den (using Euclidean remainder)
        let rem = num.rem_euclid(den);
        // val = 4 * |rem/den - 1/2| - 1 = 4 * |rem - den/2| / den - 1
        // = (4 * |2*rem - den|) / (2*den) - 1
        // = (2 * |2*rem - den| - den) / den
        let two_rem_minus_den = 2 * rem - den;
        let abs_val = two_rem_minus_den.abs();
        let result_num = 2 * abs_val - den;
        let result_den = den;
        // Simplify result_num / result_den
        let (sn, sd) = rat_reduce(result_num, result_den);
        if sd == 1 {
          return Ok(Expr::Integer(sn));
        }
        return Ok(call(
          "Rational",
          vec![Expr::Integer(sn), Expr::Integer(sd)],
        ));
      }
      // Float input
      // wolframscript's rounding: f = t - Round[t - 1/4] (ties to even),
      // then 1 - |4 f - 1|, bit for bit.
      if let Some(t) = expr_to_f64(&args[0]) {
        let f = t - (t - 0.25).round_ties_even();
        return Ok(Expr::Real(1.0 - (4.0 * f - 1.0).abs()));
      }
      Ok(unevaluated("TriangleWave", args))
    }
    2 => {
      // TriangleWave[{min, max}, t]
      if let Expr::List(bounds) = &args[0]
        && bounds.len() == 2
      {
        // First compute base triangle wave value
        let base_args = [args[1].clone()];
        let base = triangle_wave_ast(&base_args)?;
        // Exact bounds and value scale exactly about the midpoint.
        if let Some(exact) =
          exact_wave_rescale(&bounds[0], &bounds[1], &base, true)
        {
          return exact;
        }
        if let Some(v) = expr_to_f64(&base)
          && let (Some(lo), Some(hi)) =
            (expr_to_f64(&bounds[0]), expr_to_f64(&bounds[1]))
        {
          // Scale from [-1, 1] to [min, max] about the midpoint, rounding
          // as wolframscript does.
          let result = f64::midpoint(lo, hi) + (hi - lo) / 2.0 * v;
          return Ok(Expr::Real(result));
        }
      }
      Ok(unevaluated("TriangleWave", args))
    }
    _ => Err(InterpreterError::EvaluationError(
      "TriangleWave expects 1 or 2 arguments".into(),
    )),
  }
}

/// A wave value rescaled to `{lo, hi}` exactly when all three are
/// rational: `lo + (hi - lo) v` for a value in [0, 1], or about the
/// midpoint, `(lo + hi)/2 + (hi - lo)/2 v`, for one in [-1, 1].
fn exact_wave_rescale(
  lo: &Expr,
  hi: &Expr,
  v: &Expr,
  symmetric: bool,
) -> Option<Result<Expr, InterpreterError>> {
  let exact = |e: &Expr| match e {
    Expr::Integer(_) | Expr::BigInteger(_) => true,
    Expr::FunctionCall { name, args } => {
      name == "Rational" && args.iter().all(|a| matches!(a, Expr::Integer(_)))
    }
    _ => false,
  };
  if !(exact(lo) && exact(hi) && exact(v)) {
    return None;
  }
  let neg = |e: &Expr| call("Times", vec![Expr::Integer(-1), e.clone()]);
  let width = call("Plus", vec![hi.clone(), neg(lo)]);
  let half = call("Rational", vec![Expr::Integer(1), Expr::Integer(2)]);
  let scaled = if symmetric {
    call(
      "Plus",
      vec![
        call(
          "Times",
          vec![half.clone(), call("Plus", vec![lo.clone(), hi.clone()])],
        ),
        call("Times", vec![half, width, v.clone()]),
      ],
    )
  } else {
    call(
      "Plus",
      vec![lo.clone(), call("Times", vec![width, v.clone()])],
    )
  };
  Some(crate::evaluator::evaluate_expr_to_expr(&scaled))
}

pub fn sawtooth_wave_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  match args.len() {
    1 => {
      // Integer input: SawtoothWave[n] = 0 for all integers
      if let Expr::Integer(_) = &args[0] {
        return Ok(Expr::Integer(0));
      }
      // Exact rational input: fractional part of n/d
      if let Expr::FunctionCall {
        name,
        args: rat_args,
      } = &args[0]
        && name == "Rational"
        && rat_args.len() == 2
        && let (Expr::Integer(n), Expr::Integer(d)) =
          (&rat_args[0], &rat_args[1])
      {
        // frac(n/d) = (n mod d) / d using Euclidean remainder
        let rem = n.rem_euclid(*d);
        if rem == 0 {
          return Ok(Expr::Integer(0));
        }
        let (sn, sd) = rat_reduce(rem, *d);
        if sd == 1 {
          return Ok(Expr::Integer(sn));
        }
        return Ok(call(
          "Rational",
          vec![Expr::Integer(sn), Expr::Integer(sd)],
        ));
      }
      // Float input
      if let Some(t) = expr_to_f64(&args[0]) {
        let frac = t - t.floor();
        return Ok(Expr::Real(frac));
      }
      Ok(unevaluated("SawtoothWave", args))
    }
    2 => {
      // SawtoothWave[{min, max}, t]
      if let Expr::List(bounds) = &args[0]
        && bounds.len() == 2
      {
        let base_args = [args[1].clone()];
        let base = sawtooth_wave_ast(&base_args)?;
        // Exact bounds and value scale exactly: min + (max - min) v.
        if let Some(exact) =
          exact_wave_rescale(&bounds[0], &bounds[1], &base, false)
        {
          return exact;
        }
        if let Some(v) = expr_to_f64(&base)
          && let (Some(lo), Some(hi)) =
            (expr_to_f64(&bounds[0]), expr_to_f64(&bounds[1]))
        {
          // Scale from [0,1] to [min,max]: result = min + (max-min)*v
          let result = lo + (hi - lo) * v;
          return Ok(Expr::Real(result));
        }
      }
      Ok(unevaluated("SawtoothWave", args))
    }
    _ => Err(InterpreterError::EvaluationError(
      "SawtoothWave expects 1 or 2 arguments".into(),
    )),
  }
}

/// ParabolicCylinderD[ν, z] - parabolic cylinder function D_ν(z)
pub fn parabolic_cylinder_d_ast(
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  if args.len() != 2 {
    return Err(InterpreterError::EvaluationError(
      "ParabolicCylinderD expects exactly 2 arguments".into(),
    ));
  }

  // Numeric evaluation when both arguments are numeric
  if let (Some(nu), Some(z)) = (expr_to_f64(&args[0]), expr_to_f64(&args[1]))
    && (matches!(&args[0], Expr::Real(_)) || matches!(&args[1], Expr::Real(_)))
  {
    return Ok(Expr::Real(parabolic_cylinder_d(nu, z)));
  }

  let (nu, z) = (&args[0], &args[1]);
  let inexact = args
    .iter()
    .any(crate::functions::math_ast::contains_inexact_real);
  if inexact
    && let (Some(nu), Some((re, im))) = (
      expr_to_f64(nu),
      crate::functions::math_ast::try_extract_complex_float(z),
    )
    && im != 0.0
  {
    // The two confluent series of `parabolic_cylinder_d`, for complex z.
    let z = crate::functions::math_ast::build_complex_float_expr(re, im);
    let half_square = div2(pow2(z.clone(), Expr::Integer(2)), Expr::Integer(2));
    let part = |a: f64, b: f64, factor: Expr, gamma: f64| {
      times(vec![
        factor,
        Expr::Real(1.0 / gamma_fn(gamma)),
        call(
          "Hypergeometric1F1",
          vec![Expr::Real(a), Expr::Real(b), half_square.clone()],
        ),
      ])
    };
    let scale = 2.0_f64.powf(nu / 2.0) * std::f64::consts::PI.sqrt();
    let value = times(vec![
      Expr::Real(scale),
      pow2(
        const_expr("E"),
        div2(neg(half_square.clone()), Expr::Integer(2)),
      ),
      plus2(
        part(-nu / 2.0, 0.5, Expr::Real(1.0), (1.0 - nu) / 2.0),
        part(
          (1.0 - nu) / 2.0,
          1.5,
          times2(Expr::Real(-std::f64::consts::SQRT_2), z),
          -nu / 2.0,
        ),
      ),
    ]);
    return crate::evaluator::evaluate_expr_to_expr(&value);
  }
  // D_n(0) == 2^(n/2) Sqrt[Pi]/Gamma[(1 - n)/2]
  if matches!(z, Expr::Integer(0)) {
    let value = div2(
      times2(
        pow2(Expr::Integer(2), div2(nu.clone(), Expr::Integer(2))),
        call1("Sqrt", const_expr("Pi")),
      ),
      call1(
        "Gamma",
        div2(minus2(Expr::Integer(1), nu.clone()), Expr::Integer(2)),
      ),
    );
    return crate::evaluator::evaluate_expr_to_expr(&value);
  }

  Ok(unevaluated("ParabolicCylinderD", args))
}

/// Compute D_ν(z) using the relation to confluent hypergeometric functions:
/// D_ν(z) = 2^(ν/2) * exp(-z²/4) * [
///   √π / Γ((1-ν)/2) * 1F1(-ν/2, 1/2, z²/2)
///   - √2 * z / Γ(-ν/2) * 1F1((1-ν)/2, 3/2, z²/2)
///     ]
fn parabolic_cylinder_d(nu: f64, z: f64) -> f64 {
  use std::f64::consts::PI;
  // For z > 0 the two 1F1 terms below cancel (each grows like e^(z²/2)
  // while D decays like e^(-z²/4)); there D_ν(z) = 2^(ν/2) e^(-z²/4)
  // U(-ν/2, 1/2, z²/2) (DLMF 12.7.14), with U accurate at any size.
  if z > 0.0
    && let Some(u) = super::hypergeometric_bigfloat::hypergeometric_u_f64(
      -nu / 2.0,
      0.5,
      z * z / 2.0,
    )
  {
    return 2.0_f64.powf(nu / 2.0) * (-z * z / 4.0).exp() * u;
  }
  let z2_half = z * z / 2.0;
  let prefactor = 2.0_f64.powf(nu / 2.0) * PI.sqrt() * (-z * z / 4.0).exp();

  let gamma_1 = gamma_fn((1.0 - nu) / 2.0);
  let gamma_2 = gamma_fn(-nu / 2.0);

  let term1 = if gamma_1.is_finite() && gamma_1.abs() > 1e-300 {
    hypergeometric_1f1(-nu / 2.0, 0.5, z2_half) / gamma_1
  } else {
    0.0
  };

  let term2 = if gamma_2.is_finite() && gamma_2.abs() > 1e-300 {
    -2.0_f64.sqrt() * z / gamma_2
      * hypergeometric_1f1((1.0 - nu) / 2.0, 1.5, z2_half)
  } else {
    0.0
  };

  prefactor * (term1 + term2)
}

/// AngerJ[nu, z] — Anger function.
///
/// For integer nu, AngerJ[n, z] = BesselJ[n, z].
/// For general nu, AngerJ[nu, z] = (1/Pi) * Integral[Cos[nu*t - z*Sin[t]], {t, 0, Pi}]
pub fn anger_j_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 2 {
    return Err(InterpreterError::EvaluationError(
      "AngerJ expects exactly 2 arguments".into(),
    ));
  }
  let nu_expr = &args[0];
  let z_expr = &args[1];

  // Extract numeric values (Integer/Real/Rational).
  let nu_val = expr_to_f64(nu_expr);
  let z_val = expr_to_f64(z_expr);

  // Special case: AngerJ[n, 0] for integer n
  if matches!(z_expr, Expr::Integer(0))
    && let Expr::Integer(n) = nu_expr
  {
    return if *n == 0 {
      Ok(Expr::Integer(1))
    } else {
      Ok(Expr::Integer(0))
    };
  }

  // AngerJ[ν, 0] for non-integer (symbolic or rational) ν:
  //   AngerJ[ν, 0] = Sin[ν*Pi] / (ν*Pi)
  if matches!(z_expr, Expr::Integer(0)) && !matches!(nu_expr, Expr::Integer(_))
  {
    let sym_form = anger_j_at_zero_symbolic(nu_expr);
    return crate::evaluator::evaluate_expr_to_expr(&sym_form);
  }

  // For integer nu, AngerJ[n, z] = BesselJ[n, z]
  if let Expr::Integer(_) = nu_expr {
    return bessel_j_ast(args);
  }

  // Numeric evaluation when both args are numeric and at least one is Real
  let is_numeric_eval = nu_val.is_some()
    && z_val.is_some()
    && (matches!(z_expr, Expr::Real(_)) || matches!(nu_expr, Expr::Real(_)));

  if is_numeric_eval {
    let nu = nu_val.unwrap();
    let z = z_val.unwrap();
    let result = anger_j(nu, z);
    return Ok(Expr::Real(result));
  }

  // Return unevaluated
  Ok(unevaluated("AngerJ", args))
}

/// AngerJ[ν, μ, z] and WeberE[ν, μ, z] — the associated Anger and Weber
/// functions
///   AngerJ[ν, μ, z] = (1/π) ∫_0^π (2 Sin[θ])^μ Cos[ν θ - z Sin[θ]] dθ
///   WeberE[ν, μ, z] = (1/π) ∫_0^π (2 Sin[θ])^μ Sin[ν θ - z Sin[θ]] dθ
/// Machine values come from that integral when every argument is real, at
/// least one is a machine number, and μ > -1 (where the integral converges;
/// the weight `Sin[θ]^μ` is singular at both endpoints for μ < 0, which the
/// tanh-sinh rule handles). Everything else stays
/// unevaluated.
pub fn associated_anger_weber_ast(
  name: &str,
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  let is_weber = name == "WeberE";
  if args.len() == 3
    && args.iter().any(|a| matches!(a, Expr::Real(_)))
    && let (Some(nu), Some(mu), Some(z)) = (
      try_eval_to_f64(&args[0]),
      try_eval_to_f64(&args[1]),
      try_eval_to_f64(&args[2]),
    )
    && mu > -1.0
    && let Some(v) = associated_anger_weber(nu, mu, z, is_weber)
  {
    return Ok(Expr::Real(v));
  }
  // At the origin only the power of the sine is left.
  if let [nu, mu, Expr::Integer(0)] = args
    && (!is_weber || matches!(nu, Expr::Integer(n) if n % 2 == 0))
  {
    // (The sine of the Weber function vanishes for even orders.)
    if is_weber {
      return Ok(Expr::Integer(0));
    }
    return crate::evaluator::evaluate_expr_to_expr(
      &crate::functions::primitive_rules::form(
        "(Cos[(n$ Pi)/2] m$!)/(Gamma[1 + (m$ - n$)/2] Gamma[1 + (m$ + n$)/2])",
        &[("n$", nu), ("m$", mu)],
      ),
    );
  }
  Ok(unevaluated(name, args))
}

fn associated_anger_weber(
  nu: f64,
  mu: f64,
  z: f64,
  is_weber: bool,
) -> Option<f64> {
  use std::f64::consts::PI;
  let trig = |t: f64| {
    let phase = nu * t - z * t.sin();
    if is_weber { phase.sin() } else { phase.cos() }
  };
  // Fold [Pi/2, Pi] onto [0, Pi/2] with θ -> Pi - θ (Sin is symmetric there),
  // so the only singular endpoint is θ = 0, where the tanh-sinh nodes keep
  // their full relative precision (near Pi, `Pi - tiny` rounds to Pi and the
  // singular part would be lost).
  let folded = |t: f64| trig(t) + trig(PI - t);
  let integral = if mu < 0.0 {
    // A weight `θ^μ` close to μ = -1 is too singular even for tanh-sinh;
    // s = θ^(μ + 1) absorbs it, leaving the bounded integrand
    //   2^μ (Sin[θ]/θ)^μ G(θ) / (μ + 1).
    let p = 1.0 / (mu + 1.0);
    let integrand = |s: f64| -> Option<f64> {
      let t = s.powf(p);
      let sinc = if t == 0.0 { 1.0 } else { t.sin() / t };
      Some(2f64.powf(mu) * sinc.powf(mu) * folded(t) * p)
    };
    crate::functions::calculus_ast::tanh_sinh(
      &integrand,
      0.0,
      (PI / 2.0).powf(mu + 1.0),
      1e-14,
      None,
    )?
  } else {
    let integrand =
      |t: f64| -> Option<f64> { Some((2.0 * t.sin()).powf(mu) * folded(t)) };
    crate::functions::calculus_ast::tanh_sinh(
      &integrand,
      0.0,
      PI / 2.0,
      1e-14,
      None,
    )?
  };
  Some(integral / PI)
}

/// Compute AngerJ[nu, z] numerically using Gauss-Legendre quadrature.
///
/// AngerJ[nu, z] = (1/Pi) * Integral[Cos[nu*t - z*Sin[t]], {t, 0, Pi}]
/// For integer nu, this equals BesselJ[n, z].
fn anger_j(nu: f64, z: f64) -> f64 {
  // For integer nu, delegate to BesselJ
  if nu == nu.floor() && nu.is_finite() {
    return bessel_j(nu, z);
  }

  // For z = 0: AngerJ[nu, 0] = Sin[nu*Pi] / (nu*Pi)
  if z == 0.0 {
    let x = nu * std::f64::consts::PI;
    return x.sin() / x;
  }

  // Gauss-Legendre quadrature on [0, Pi]
  // Transform: t = (Pi/2) * (u + 1) where u in [-1, 1]
  gauss_legendre_anger_j(nu, z)
}

/// Gauss-Legendre quadrature for the Anger function integral.
fn gauss_legendre_anger_j(nu: f64, z: f64) -> f64 {
  // Use 64-point Gauss-Legendre quadrature
  // Nodes and weights for [-1, 1]
  let nodes_weights = gauss_legendre_64();
  let half_pi = std::f64::consts::PI / 2.0;
  let inv_pi = 1.0 / std::f64::consts::PI;

  let mut sum = 0.0;
  for &(node, weight) in &nodes_weights {
    let t = half_pi * (node + 1.0); // Map [-1,1] to [0, Pi]
    let integrand = (nu * t - z * t.sin()).cos();
    sum += weight * integrand;
  }
  sum * half_pi * inv_pi
}

/// WeberE[nu, z] — Weber function.
///
/// E_nu(z) = (1/Pi) * Integral[Sin[nu*t - z*Sin[t]], {t, 0, Pi}]
pub fn weber_e_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 2 {
    return Err(InterpreterError::EvaluationError(
      "WeberE expects exactly 2 arguments".into(),
    ));
  }
  let nu_expr = &args[0];
  let z_expr = &args[1];

  let nu_val = expr_to_f64(nu_expr);
  let z_val = expr_to_f64(z_expr);

  // Special case: WeberE[0, 0] = 0
  if matches!(z_expr, Expr::Integer(0)) && matches!(nu_expr, Expr::Integer(0)) {
    return Ok(Expr::Integer(0));
  }

  // WeberE[n, 0] = 0 for any non-zero integer n (Sin[n*Pi/2]^2 path collapses
  // to 0 for even n; the closed form below covers odd n separately, but Woxi
  // returns the symbolic value for integer ν via the closed form too).
  // WeberE[ν, 0] = (1 - Cos[ν*Pi]) / (ν*Pi) for any non-zero ν.
  if matches!(z_expr, Expr::Integer(0)) && !matches!(nu_expr, Expr::Integer(0))
  {
    let sym_form = weber_e_at_zero_symbolic(nu_expr);
    return crate::evaluator::evaluate_expr_to_expr(&sym_form);
  }

  // Integer order with an exact (non-Real) argument: closed form
  //   WeberE[n, z] = (1/Pi) Sum_{k=0}^{floor((n-1)/2)}
  //                    Gamma[k+1/2] (z/2)^(n-2k-1) / Gamma[n-k+1/2]
  //                  - StruveH[n, z]    (for n >= 0),
  // with the reflection WeberE[-n, z] = (-1)^n WeberE[n, z]. The Struve term is
  // kept symbolic (matching wolframscript, e.g. WeberE[2, 3] = 2/Pi - StruveH[2, 3]).
  if let Expr::Integer(n) = nu_expr
    && !matches!(z_expr, Expr::Real(_))
  {
    return weber_e_integer_closed_form(*n, z_expr);
  }

  // Numeric evaluation when both args are numeric and at least one is Real
  let is_numeric_eval = nu_val.is_some()
    && z_val.is_some()
    && (matches!(z_expr, Expr::Real(_)) || matches!(nu_expr, Expr::Real(_)));

  if is_numeric_eval {
    let nu = nu_val.unwrap();
    let z = z_val.unwrap();
    let result = weber_e(nu, z);
    return Ok(Expr::Real(result));
  }

  // Return unevaluated
  Ok(unevaluated("WeberE", args))
}

// (2n)!/n! = (n+1)(n+2) ... (2n)
fn rising(n: i128) -> BigInt {
  let mut r = BigInt::from(1);
  for i in (n + 1)..=(2 * n) {
    r *= i;
  }
  r
}

/// WeberE[n, z] for an integer order n and exact argument z, as the finite
/// polynomial-in-z over Pi minus StruveH[|n|, z]. See [`weber_e_ast`].
fn weber_e_integer_closed_form(
  n: i128,
  z: &Expr,
) -> Result<Expr, InterpreterError> {
  let m = n.unsigned_abs() as i128; // |n|
  let pi = const_expr("Pi");
  let pi_inv = pow2(pi, Expr::Integer(-1));

  // Polynomial terms: c_k * z^(m-2k-1) / Pi with
  //   c_k = (2k)! (m-k)! 2^(m-2k+1) / [ (2(m-k))! k! ].
  let mut terms: Vec<Expr> = Vec::new();
  if m >= 1 {
    let kmax = (m - 1) / 2;
    for k in 0..=kmax {
      let raw_num = rising(k) * BigInt::from(2).pow((m - 2 * k + 1) as u32);
      let raw_den = rising(m - k);
      let coeff = make_rational_expr(&raw_num, &raw_den);
      let p = m - 2 * k - 1;
      let mut factors = vec![coeff];
      if p > 0 {
        // power_ast so an exact argument simplifies (e.g. 3^1 -> 3), letting
        // times_ast fold it into the coefficient (WeberE[2, 3] -> 2/Pi - ...).
        factors.push(power_ast(&[z.clone(), Expr::Integer(p)])?);
      }
      factors.push(pi_inv.clone());
      terms.push(times_ast(&factors)?);
    }
  }

  // - StruveH[|n|, z]
  let struve = call("StruveH", vec![Expr::Integer(m), z.clone()]);
  terms.push(times_ast(&[Expr::Integer(-1), struve])?);

  let mut result = plus_ast(&terms)?;
  // Reflection: WeberE[-n, z] = (-1)^n WeberE[n, z]; only an odd |n| flips sign.
  if n < 0 && m % 2 == 1 {
    result = times_ast(&[Expr::Integer(-1), result])?;
  }
  Ok(result)
}

/// AngerJ[ν, 0] closed form: Sin[ν*Pi] / (ν*Pi).
fn anger_j_at_zero_symbolic(nu: &Expr) -> Expr {
  let pi = const_expr("Pi");
  let nu_pi = times2(nu.clone(), pi.clone());
  call1("Sinc", nu_pi)
}

/// WeberE[ν, 0] closed form: (1 - Cos[ν*Pi]) / (ν*Pi), written with `Sinc`.
fn weber_e_at_zero_symbolic(nu: &Expr) -> Expr {
  let pi = const_expr("Pi");
  let nu_pi = times2(nu.clone(), pi.clone());
  let half = div2(nu_pi, Expr::Integer(2));
  times2(half.clone(), pow2(call1("Sinc", half), Expr::Integer(2)))
}

/// Compute WeberE[nu, z] numerically using Gauss-Legendre quadrature.
///
/// E_nu(z) = (1/Pi) * Integral[Sin[nu*t - z*Sin[t]], {t, 0, Pi}]
fn weber_e(nu: f64, z: f64) -> f64 {
  // For z = 0: WeberE[nu, 0] = (1 - Cos[nu*Pi]) / (nu*Pi)
  if z == 0.0 {
    if nu == 0.0 {
      return 0.0;
    }
    let x = nu * std::f64::consts::PI;
    return (1.0 - x.cos()) / x;
  }

  // Gauss-Legendre quadrature
  let nodes_weights = gauss_legendre_64();
  let half_pi = std::f64::consts::PI / 2.0;
  let inv_pi = 1.0 / std::f64::consts::PI;

  let mut sum = 0.0;
  for &(node, weight) in &nodes_weights {
    let t = half_pi * (node + 1.0);
    let integrand = (nu * t - z * t.sin()).sin();
    sum += weight * integrand;
  }
  sum * half_pi * inv_pi
}

/// WignerD[{j, m1, m2}, theta] — Wigner d-matrix element d^j_{m1,m2}(theta).
///
/// WignerD[{j, m1, m2}, phi, theta, psi] — full Wigner D-matrix element:
///   D^j_{m1,m2}(phi,theta,psi) = E^(-I*m1*phi) * d^j_{m1,m2}(theta) * E^(-I*m2*psi)
pub fn wigner_d_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  // Supported forms:
  // WignerD[{j, m1, m2}, theta]
  // WignerD[{j, m1, m2}, phi, theta, psi]
  if args.len() != 2 && args.len() != 4 {
    return Ok(unevaluated("WignerD", args));
  }

  let (j_val, m1_val, m2_val) = match &args[0] {
    Expr::List(items) if items.len() == 3 => {
      let Some(j) = try_eval_to_f64(&items[0]) else {
        return Ok(unevaluated("WignerD", args));
      };
      let Some(m1) = try_eval_to_f64(&items[1]) else {
        return Ok(unevaluated("WignerD", args));
      };
      let Some(m2) = try_eval_to_f64(&items[2]) else {
        return Ok(unevaluated("WignerD", args));
      };
      (j, m1, m2)
    }
    _ => {
      return Ok(unevaluated("WignerD", args));
    }
  };

  if args.len() == 2 {
    // WignerD[{j, m1, m2}, theta]: an exact angle gives the closed form.
    if !crate::functions::math_ast::numeric_utils::contains_inexact_real(
      &args[0],
    ) && !crate::functions::math_ast::numeric_utils::contains_inexact_real(
      &args[1],
    ) {
      let zero = Expr::Integer(0);
      if let Some(result) =
        wigner_d_symbolic(j_val, m1_val, m2_val, &zero, &args[1], &zero)
      {
        return crate::evaluator::evaluate_expr_to_expr(&result);
      }
      return Ok(unevaluated("WignerD", args));
    }
    let Some(theta) = try_eval_to_f64(&args[1]) else {
      // Check if at least one is Real
      if !matches!(&args[1], Expr::Real(_)) {
        return Ok(unevaluated("WignerD", args));
      }
      return Ok(unevaluated("WignerD", args));
    };
    let result = wigner_d_small(j_val, m1_val, m2_val, theta);
    Ok(Expr::Real(result))
  } else {
    // WignerD[{j, m1, m2}, phi, theta, psi]
    // Try numeric path first: all angles must be Real.
    let phi_n = try_eval_to_f64(&args[1]);
    let theta_n = try_eval_to_f64(&args[2]);
    let psi_n = try_eval_to_f64(&args[3]);
    let all_numeric = matches!(&args[1], Expr::Real(_))
      || matches!(&args[2], Expr::Real(_))
      || matches!(&args[3], Expr::Real(_));
    if !all_numeric || phi_n.is_none() || theta_n.is_none() || psi_n.is_none() {
      // Symbolic path: build d^j_{m1,m2}(theta) * E^(I*m1*phi) * E^(I*m2*psi).
      if let Some(result) =
        wigner_d_symbolic(j_val, m1_val, m2_val, &args[1], &args[2], &args[3])
      {
        return crate::evaluator::evaluate_expr_to_expr(&result);
      }
      return Ok(unevaluated("WignerD", args));
    }
    let phi = phi_n.unwrap();
    let theta = theta_n.unwrap();
    let psi = psi_n.unwrap();
    let d = wigner_d_small(j_val, m1_val, m2_val, theta);
    // Mathematica's convention: D = E^(I*m1*phi) * d * E^(I*m2*psi).
    // For real angles: d * (cos(m1*phi+m2*psi) + I*sin(m1*phi+m2*psi)).
    let phase = m1_val * phi + m2_val * psi;
    let re = d * phase.cos();
    let im = d * phase.sin();
    if im.abs() < 1e-15 {
      Ok(Expr::Real(re))
    } else {
      // Return Complex form
      Ok(plus(vec![
        Expr::Real(re),
        times(vec![Expr::Real(im), id_expr("I")]),
      ]))
    }
  }
}

/// Symbolic Wigner D-matrix element with symbolic angles.
/// D^j_{m1,m2}(phi, theta, psi) = E^(I*m1*phi) * d^j_{m1,m2}(theta) * E^(I*m2*psi)
fn wigner_d_symbolic(
  j: f64,
  m1: f64,
  m2: f64,
  phi: &Expr,
  theta: &Expr,
  psi: &Expr,
) -> Option<Expr> {
  // Require integer/half-integer j, m1, m2 such that j±m_i are integers.
  let j2 = (2.0 * j).round() as i64;
  let m1_2 = (2.0 * m1).round() as i64;
  let m2_2 = (2.0 * m2).round() as i64;
  if (j2 as f64 - 2.0 * j).abs() > 1e-10
    || (m1_2 as f64 - 2.0 * m1).abs() > 1e-10
    || (m2_2 as f64 - 2.0 * m2).abs() > 1e-10
  {
    return None;
  }
  // j and m_i must have the same parity (in 2x form).
  if (j2 - m1_2) % 2 != 0 || (j2 - m2_2) % 2 != 0 {
    return None;
  }
  // |m| > j has no element: wolframscript leaves the call unevaluated.
  if m1_2.abs() > j2 || m2_2.abs() > j2 {
    return None;
  }
  let d = wigner_d_small_symbolic(j2, m1_2, m2_2, theta);
  // Build E^(I*m1*phi) * E^(I*m2*psi).
  let exp_factor = |coef: f64, ang: &Expr| -> Option<Expr> {
    if coef == 0.0 {
      return Some(Expr::Integer(1));
    }
    let coef_expr = if coef.fract() == 0.0 {
      Expr::Integer(coef as i128)
    } else {
      // Half-integer case: represent as Rational.
      let num = (2.0 * coef).round() as i128;
      Some(call("Rational", vec![Expr::Integer(num), Expr::Integer(2)]))?
    };
    let exponent = times(vec![id_expr("I"), coef_expr, ang.clone()]);
    Some(pow(const_expr("E"), exponent))
  };
  let e1 = exp_factor(m1, phi)?;
  let e2 = exp_factor(m2, psi)?;
  Some(times(vec![e1, d, e2]))
}

/// Symbolic small d-matrix d^j_{m1,m2}(theta) in the Jacobi form
/// wolframscript gives: `±Sqrt[Binomial[2j-k, k+a]/Binomial[k+b, b]]
/// Sin[theta/2]^a Cos[theta/2]^b JacobiP[k, a, b, Cos[theta]]`, with
/// `k` the least of j ± m1, j ± m2, `a = |m1 - m2|` and `b = 2j - 2k - a`.
/// `j2 = 2j`, `m1_2 = 2*m1` and `m2_2 = 2*m2` are integers.
fn wigner_d_small_symbolic(
  j2: i64,
  m1_2: i64,
  m2_2: i64,
  theta: &Expr,
) -> Expr {
  let k = [j2 + m1_2, j2 - m1_2, j2 + m2_2, j2 - m2_2]
    .into_iter()
    .min()
    .unwrap_or(0)
    / 2;
  let a = (m1_2 - m2_2).abs() / 2;
  let b = j2 - 2 * k - a;
  fn binomial(n: i64, r: i64) -> i128 {
    (0..r).fold(1i128, |acc, i| acc * (n - i) as i128 / (i + 1) as i128)
  }
  let num = binomial(j2 - k, k + a);
  let den = binomial(k + b, b);
  // The sign follows the convention of the numeric element: compare the
  // unsigned form with it at a generic angle.
  let jacobi_at = |x: f64| -> f64 {
    (0..=k)
      .map(|s| {
        binomial(k + a, k - s) as f64
          * binomial(k + b, s) as f64
          * ((x - 1.0) / 2.0).powi(s as i32)
          * f64::midpoint(x, 1.0).powi((k - s) as i32)
      })
      .sum()
  };
  let t = 1.1f64;
  let unsigned = (num as f64 / den as f64).sqrt()
    * (t / 2.0).sin().powi(a as i32)
    * (t / 2.0).cos().powi(b as i32)
    * jacobi_at(t.cos());
  let reference =
    wigner_d_small(j2 as f64 / 2.0, m1_2 as f64 / 2.0, m2_2 as f64 / 2.0, t);
  let sign = if unsigned * reference < 0.0 { -1 } else { 1 };

  let half_theta = times(vec![
    call("Rational", vec![Expr::Integer(1), Expr::Integer(2)]),
    theta.clone(),
  ]);
  let power = |base: Expr, e: i64| pow(base, Expr::Integer(e as i128));
  times(vec![
    Expr::Integer(sign),
    call1(
      "Sqrt",
      call("Rational", vec![Expr::Integer(num), Expr::Integer(den)]),
    ),
    power(call1("Sin", half_theta.clone()), a),
    power(call1("Cos", half_theta), b),
    call(
      "JacobiP",
      vec![
        Expr::Integer(k as i128),
        Expr::Integer(a as i128),
        Expr::Integer(b as i128),
        call1("Cos", theta.clone()),
      ],
    ),
  ])
}

/// Compute the Wigner (small) d-matrix element d^j_{m1,m2}(theta).
fn wigner_d_small(j: f64, m1: f64, m2: f64, theta: f64) -> f64 {
  // Only handle half-integer/integer j, m1, m2
  let j2 = (2.0 * j).round() as i64;
  let m1_2 = (2.0 * m1).round() as i64;
  let m2_2 = (2.0 * m2).round() as i64;

  // Validate
  if (j2 as f64 - 2.0 * j).abs() > 1e-10
    || (m1_2 as f64 - 2.0 * m1).abs() > 1e-10
    || (m2_2 as f64 - 2.0 * m2).abs() > 1e-10
  {
    return f64::NAN;
  }

  if m1_2.abs() > j2 || m2_2.abs() > j2 {
    return 0.0;
  }

  // Use integer arithmetic for factorials
  // s ranges from max(0, m1-m2) to min(j+m1, j-m2)
  // Using half-integer labels: j+m1 = (j2+m1_2)/2, etc.
  let jpm1 = i64::midpoint(j2, m1_2);
  let jmm1 = (j2 - m1_2) / 2;
  let jpm2 = i64::midpoint(j2, m2_2);
  let jmm2 = (j2 - m2_2) / 2;
  let m1mm2 = (m1_2 - m2_2) / 2;

  let s_min = 0i64.max(m1mm2);
  let s_max = jpm1.min(jmm2);

  if s_min > s_max {
    return 0.0;
  }

  let half_theta = theta / 2.0;
  let cos_ht = half_theta.cos();
  let sin_ht = half_theta.sin();

  let prefactor = (factorial_f64(jpm1 as u64)
    * factorial_f64(jmm1 as u64)
    * factorial_f64(jpm2 as u64)
    * factorial_f64(jmm2 as u64))
  .sqrt();

  let mut sum = 0.0;
  for s in s_min..=s_max {
    let denom = factorial_f64((jpm1 - s) as u64)
      * factorial_f64(s as u64)
      * factorial_f64((s - m1mm2) as u64)
      * factorial_f64((jmm2 - s) as u64);

    // cos(theta/2)^(2j + m1 - m2 - 2s) * sin(theta/2)^(m2 - m1 + 2s)
    let cos_power = (2.0 * j + m1 - m2 - 2.0 * s as f64) as i64;
    let sin_power = (m2 - m1 + 2.0 * s as f64) as i64;

    // Wigner d-matrix sign: (-1)^(m1 - m2 + s). The m1-m2 offset matches
    // Mathematica's WignerD convention (cf. Edmonds), distinguishing it
    // from a naive (-1)^s formula.
    let sign_exp = m1mm2 + s;
    let sign = if sign_exp.rem_euclid(2) == 0 {
      1.0
    } else {
      -1.0
    };
    let term =
      sign * cos_ht.powi(cos_power as i32) * sin_ht.powi(sin_power as i32)
        / denom;
    sum += term;
  }

  prefactor * sum
}

/// Factorial as f64 for moderate n.
fn factorial_f64(n: u64) -> f64 {
  if n <= 1 {
    return 1.0;
  }
  let mut result = 1.0;
  for i in 2..=n {
    result *= i as f64;
  }
  result
}

/// 64-point Gauss-Legendre nodes and weights on [-1, 1].
fn gauss_legendre_64() -> Vec<(f64, f64)> {
  // Compute nodes and weights using the Golub-Welsch algorithm
  let n = 64;
  let mut nodes = vec![0.0_f64; n];
  let mut weights = vec![0.0_f64; n];

  for i in 0..n {
    // Initial guess using Chebyshev nodes
    let mut x =
      -(std::f64::consts::PI * (4 * i + 3) as f64 / (4 * n + 2) as f64).cos();

    // Newton's method to find roots of P_n(x)
    for _ in 0..100 {
      let (p, dp) = legendre_p_and_deriv(n, x);
      let dx = -p / dp;
      x += dx;
      if dx.abs() < 1e-16 {
        break;
      }
    }
    nodes[i] = x;
    let (_, dp) = legendre_p_and_deriv(n, x);
    weights[i] = 2.0 / ((1.0 - x * x) * dp * dp);
  }

  nodes.into_iter().zip(weights).collect()
}

/// Evaluate Legendre polynomial P_n(x) and its derivative P_n'(x).
fn legendre_p_and_deriv(n: usize, x: f64) -> (f64, f64) {
  let mut p0 = 1.0;
  let mut p1 = x;
  let mut dp0 = 0.0;
  let mut dp1 = 1.0;

  for k in 1..n {
    let kf = k as f64;
    let p2 = ((2.0 * kf + 1.0) * x * p1 - kf * p0) / (kf + 1.0);
    let dp2 = ((2.0 * kf + 1.0) * (p1 + x * dp1) - kf * dp0) / (kf + 1.0);
    p0 = p1;
    p1 = p2;
    dp0 = dp1;
    dp1 = dp2;
  }

  (p1, dp1)
}

/// NorlundB[n, a] - Nörlund generalized Bernoulli polynomial B_n^(a).
/// Computed via power series: (t/(e^t-1))^a = sum h_k t^k, B_n^(a) = n! * h_n.
/// Each h_k is a polynomial in a with rational coefficients.
pub fn norlund_b_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  // The order is a non-negative integer (or a symbol for one).
  if matches!(args.len(), 2 | 3)
    && !matches!(&args[0], Expr::Integer(n) if *n >= 0)
    && crate::functions::predicate_ast::is_numeric_q(&args[0])
  {
    let held = unevaluated("NorlundB", args);
    crate::emit_message(&crate::syntax::format_message_with_expr(
      "NorlundB::intnm: Non-negative machine-sized integer expected at \
       position 1 in ",
      &held,
      ".",
    ));
    return Ok(held);
  }
  if args.len() == 3 {
    return norlund_b_poly_ast(args);
  }
  if args.len() != 2 {
    return Ok(unevaluated("NorlundB", args));
  }

  let n = match &args[0] {
    Expr::Integer(n) if (0..=i64::MAX as i128).contains(n) => *n as usize,
    _ => {
      return Ok(unevaluated("NorlundB", args));
    }
  };
  // The polynomial in a has n + 1 coefficients, built in n^2 steps.
  crate::evaluator::reserve_memory((n as u128 + 1).pow(2) * 16)?;

  let a_expr = &args[1];

  // Compute B_n^(a) as polynomial in a: vec of (num, den) pairs for a^0, a^1, ..., a^n
  let poly = norlund_b_poly(n);

  // If a is numeric, evaluate the polynomial
  if let Some(a_val) = try_eval_to_f64(a_expr) {
    // Check if a is an integer for exact computation
    if a_val == a_val.round() && a_val.abs() < 1e15 {
      let a_int = a_val as i128;
      // Evaluate polynomial at integer a using exact arithmetic
      let mut result_n: i128 = 0;
      let mut result_d: i128 = 1;
      let mut a_pow: i128 = 1; // a^k
      for &(cn, cd) in &poly {
        if cn != 0 {
          // result += cn/cd * a^k
          let term_n = cn.checked_mul(a_pow);
          if let Some(tn) = term_n {
            let new_n = result_n
              .checked_mul(cd)
              .and_then(|x| x.checked_add(tn.checked_mul(result_d)?));
            let new_d = result_d.checked_mul(cd);
            if let (Some(nn), Some(nd)) = (new_n, new_d) {
              (result_n, result_d) = rat_reduce(nn, nd);
            } else {
              // Overflow - fall through to symbolic
              return evaluate_norlund_symbolic(&poly, a_expr);
            }
          } else {
            return evaluate_norlund_symbolic(&poly, a_expr);
          }
        }
        a_pow = match a_pow.checked_mul(a_int) {
          Some(v) => v,
          None => return evaluate_norlund_symbolic(&poly, a_expr),
        };
      }
      return Ok(make_rational(result_n, result_d));
    }
  }

  // Symbolic case: build the polynomial expression
  evaluate_norlund_symbolic(&poly, a_expr)
}

/// NorlundB[n, a, x] - Nörlund polynomial B_n^(a)(x).
/// Expressed through the generalized Bernoulli numbers B_k^(a) = NorlundB[k, a]:
///   B_n^(a)(x) = Sum_{k=0}^n Binomial[n, k] B_k^(a) x^(n-k).
fn norlund_b_poly_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let n = match &args[0] {
    Expr::Integer(n) if *n >= 0 => *n as usize,
    _ => {
      return Ok(unevaluated("NorlundB", args));
    }
  };
  let a = &args[1];
  let x = &args[2];

  // The coefficients of every order up to n, each in k^2 steps.
  crate::evaluator::reserve_memory((n as u128 + 1).saturating_pow(3) * 16)?;
  let mut terms: Vec<Expr> = Vec::with_capacity(n + 1);
  for k in 0..=n {
    let binom = call(
      "Binomial",
      vec![Expr::Integer(n as i128), Expr::Integer(k as i128)],
    );
    let nb = call("NorlundB", vec![Expr::Integer(k as i128), a.clone()]);
    let x_pow = pow(x.clone(), Expr::Integer((n - k) as i128));
    terms.push(times(vec![binom, nb, x_pow]));
  }
  let sum = plus(terms);
  crate::evaluator::evaluate_expr_to_expr(&sum)
}

/// Build the symbolic polynomial expression from coefficients.
fn evaluate_norlund_symbolic(
  poly: &[(i128, i128)],
  a: &Expr,
) -> Result<Expr, InterpreterError> {
  let mut terms: Vec<Expr> = Vec::new();
  for (k, &(cn, cd)) in poly.iter().enumerate() {
    if cn == 0 {
      continue;
    }
    let coeff = make_rational(cn, cd);
    let term = if k == 0 {
      coeff
    } else {
      let a_pow = if k == 1 {
        a.clone()
      } else {
        pow(a.clone(), Expr::Integer(k as i128))
      };
      times(vec![coeff, a_pow])
    };
    terms.push(term);
  }
  if terms.is_empty() {
    return Ok(Expr::Integer(0));
  }
  if terms.len() == 1 {
    return crate::evaluator::evaluate_expr_to_expr(&terms.pop().unwrap());
  }
  let sum = plus(terms);
  crate::evaluator::evaluate_expr_to_expr(&sum)
}

/// Compute B_n^(a) as polynomial in a: returns vec of (num, den) for coefficients of a^0, a^1, ..., a^n.
/// Uses power series: f(t) = t/(e^t-1), h_k = coeff of t^k in f(t)^a, B_n^(a) = n! * h_n.
/// Recurrence: h_0 = 1, h_k = (1/k) * sum_{j=1}^{k} ((a+1)*j - k) * s_j * h_{k-j}
/// where s_j = B_j / j! (Bernoulli number divided by factorial).
fn norlund_b_poly(n: usize) -> Vec<(i128, i128)> {
  // s_j = B_j / j! as (numerator, denominator)
  let mut s: Vec<(i128, i128)> = Vec::with_capacity(n + 1);
  let mut factorial: i128 = 1;
  for j in 0..=n {
    if j > 0 {
      factorial *= j as i128;
    }
    if let Some((bn, bd)) = bernoulli_number(j) {
      let g = gcd_i128(bn, factorial);
      s.push((bn / g, bd * (factorial / g)));
    } else {
      s.push((0, 1));
    }
  }
  // Simplify s values
  for sval in &mut s {
    *sval = rat_reduce(sval.0, sval.1);
  }

  // h_k is a polynomial in a of degree k, stored as Vec<(i128, i128)>
  // h_k[i] = coefficient of a^i
  let mut h: Vec<Vec<(i128, i128)>> = Vec::with_capacity(n + 1);
  h.push(vec![(1, 1)]); // h_0 = 1

  for k in 1..=n {
    // h_k = (1/k) * sum_{j=1}^{k} ((a+1)*j - k) * s_j * h_{k-j}
    //      = (1/k) * sum_{j=1}^{k} s_j * (j*a*h_{k-j} + (j-k)*h_{k-j})
    let max_deg = k;
    let mut hk = vec![(0i128, 1i128); max_deg + 1];

    for j in 1..=k {
      let (sn, sd) = s[j];
      if sn == 0 {
        continue;
      }
      let h_prev = &h[k - j];

      // Add s_j * (j-k) * h_{k-j} to hk (no shift in a)
      let scale = (j as i128) - (k as i128); // j - k
      if scale != 0 {
        for (i, &(pn, pd)) in h_prev.iter().enumerate() {
          if pn == 0 {
            continue;
          }
          // term = sn/sd * scale * pn/pd = (sn * scale * pn) / (sd * pd)
          let tn = sn * scale * pn;
          let td = sd * pd;
          rat_add_inplace(&mut hk[i], tn, td);
        }
      }

      // Add s_j * j * a * h_{k-j} to hk (shift by 1 in a)
      let j_val = j as i128;
      for (i, &(pn, pd)) in h_prev.iter().enumerate() {
        if pn == 0 {
          continue;
        }
        let tn = sn * j_val * pn;
        let td = sd * pd;
        rat_add_inplace(&mut hk[i + 1], tn, td);
      }
    }

    // Divide by k
    for coeff in &mut hk {
      coeff.1 *= k as i128;
      *coeff = rat_reduce(coeff.0, coeff.1);
    }

    h.push(hk);
  }

  // B_n^(a) = n! * h_n
  let mut factorial: i128 = 1;
  for i in 1..=n {
    factorial *= i as i128;
  }
  let mut result = h[n].clone();
  for coeff in &mut result {
    coeff.0 *= factorial;
    *coeff = rat_reduce(coeff.0, coeff.1);
  }
  result
}

/// Add rational tn/td to the value at *target in-place.
fn rat_add_inplace(target: &mut (i128, i128), tn: i128, td: i128) {
  let (rn, rd) = target;
  let new_n = *rn * td + tn * *rd;
  let new_d = *rd * td;
  (*rn, *rd) = rat_reduce(new_n, new_d);
}

/// AppellF1[a, b1, b2, c, x, y] - Appell hypergeometric function F1
/// F1(a, b1, b2; c; x, y) = Σ_{m,n≥0} (a)_{m+n} (b1)_m (b2)_n / ((c)_{m+n} m! n!) x^m y^n
pub fn appell_f1_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 6 {
    return Err(InterpreterError::EvaluationError(
      "AppellF1 expects exactly 6 arguments".into(),
    ));
  }

  // Numeric evaluation when all args are numeric and at least one is Real
  let vals: Vec<Option<f64>> = args.iter().map(expr_to_f64).collect();
  let has_real = args.iter().any(|a| matches!(a, Expr::Real(_)));

  if vals.iter().all(std::option::Option::is_some) && has_real {
    let a = vals[0].unwrap();
    let b1 = vals[1].unwrap();
    let b2 = vals[2].unwrap();
    let c = vals[3].unwrap();
    let x = vals[4].unwrap();
    let y = vals[5].unwrap();
    return Ok(Expr::Real(appell_f1_numeric(a, b1, b2, c, x, y)));
  }

  let zero = |e: &Expr| matches!(e, Expr::Integer(0));
  let same = exprs_structurally_equal;
  let gauss = |a: &Expr, b: Expr, c: Expr, z: Expr| {
    call("Hypergeometric2F1", vec![a.clone(), b, c, z])
  };
  let [a, b1, b2, c, x, y] = args else {
    return Ok(unevaluated("AppellF1", args));
  };
  let eval = crate::evaluator::evaluate_expr_to_expr;
  if zero(a) && zero(c) {
    return Ok(unevaluated("AppellF1", args));
  }
  if matches!(a, Expr::Integer(0) | Expr::Real(0.0)) {
    return Ok(match a {
      Expr::Real(_) => Expr::Real(1.0),
      _ => Expr::Integer(1),
    });
  }
  // A variable or parameter that drops out leaves a Hypergeometric2F1.
  if zero(b1) || zero(x) {
    return eval(&gauss(a, b2.clone(), c.clone(), y.clone()));
  }
  if zero(b2) || zero(y) {
    return eval(&gauss(a, b1.clone(), c.clone(), x.clone()));
  }

  // Symbolic reduction: F1(a, b1, b2; a; x, y) = 1 / ((1-x)^b1 * (1-y)^b2)
  if exprs_structurally_equal(&args[0], &args[3]) {
    let one = Expr::Integer(1);
    let one_minus_x = minus2(one.clone(), args[4].clone());
    let one_minus_y = minus2(one.clone(), args[5].clone());
    let factor_x = pow(one_minus_x, args[1].clone());
    let factor_y = pow(one_minus_y, args[2].clone());
    let denom = times2(factor_x, factor_y);
    let result = div2(one, denom);
    return crate::evaluator::evaluate_expr_to_expr(&result);
  }
  if same(x, y) {
    let b = plus2(b1.clone(), b2.clone());
    return eval(&gauss(a, b, c.clone(), x.clone()));
  }
  if matches!(x, Expr::Integer(1)) {
    return eval(&times2(
      gauss(a, b1.clone(), c.clone(), Expr::Integer(1)),
      gauss(a, b2.clone(), minus2(c.clone(), b1.clone()), y.clone()),
    ));
  }
  if same(&eval(&plus2(b1.clone(), b2.clone()))?, c) {
    let one_minus_y = minus2(Expr::Integer(1), y.clone());
    let z = div2(minus2(x.clone(), y.clone()), one_minus_y.clone());
    return eval(&div2(
      gauss(a, b1.clone(), c.clone(), z),
      pow(one_minus_y, a.clone()),
    ));
  }

  // Unevaluated
  Ok(unevaluated("AppellF1", args))
}

fn exprs_structurally_equal(a: &Expr, b: &Expr) -> bool {
  expr_to_string(a) == expr_to_string(b)
}

/// Compute F1(a, b1, b2; c; x, y) using double series
fn appell_f1_numeric(a: f64, b1: f64, b2: f64, c: f64, x: f64, y: f64) -> f64 {
  // F1 = Σ_{m=0}^∞ Σ_{n=0}^∞ (a)_{m+n} (b1)_m (b2)_n / ((c)_{m+n} m! n!) x^m y^n
  // We sum the outer m-loop, for each m summing over n
  let mut total = 0.0;

  // Pochhammer ratio terms for outer loop (m)
  // Let's use a different approach: compute each term incrementally
  // term(m, n) = (a)_{m+n} (b1)_m (b2)_n / ((c)_{m+n} m! n!) x^m y^n
  // term(m, n+1) / term(m, n) = (a+m+n)(b2+n) / ((c+m+n)(n+1)) * y
  // term(m+1, n) / term(m, n) = (a+m+n)(b1+m) / ((c+m+n)(m+1)) * x

  // For each m, sum over n
  let mut coeff_m = 1.0; // (a)_m * (b1)_m / ((c)_m * m!) * x^m for the m-th outer term at n=0
  // But (a)_{m+n} = (a)_m * (a+m)_n, and (c)_{m+n} = (c)_m * (c+m)_n

  for m in 0..200 {
    // Inner sum over n for this m
    // term(m, n) = coeff_m * (a+m)_n * (b2)_n / ((c+m)_n * n!) * y^n
    let mut inner_sum = 1.0; // n=0 term is 1
    let mut coeff_n = 1.0;

    for n in 1..200 {
      coeff_n *= (a + m as f64 + n as f64 - 1.0) * (b2 + n as f64 - 1.0)
        / ((c + m as f64 + n as f64 - 1.0) * n as f64)
        * y;
      inner_sum += coeff_n;
      if coeff_n.abs() < 1e-16 * inner_sum.abs().max(1e-300) {
        break;
      }
    }

    total += coeff_m * inner_sum;

    // Update coeff_m for m+1
    if m < 199 {
      coeff_m *= (a + m as f64) * (b1 + m as f64)
        / ((c + m as f64) * (m as f64 + 1.0))
        * x;
      if coeff_m.abs() < 1e-16 * total.abs().max(1e-300) {
        break;
      }
    }
  }

  total
}

/// AppellF2[a, b1, b2, c1, c2, x, y] - Appell hypergeometric function F2
/// F2(a, b1, b2; c1, c2; x, y) = Σ_{m,n≥0} (a)_{m+n} (b1)_m (b2)_n / ((c1)_m (c2)_n m! n!) x^m y^n
pub fn appell_f2_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 7 {
    return Err(InterpreterError::EvaluationError(
      "AppellF2 expects exactly 7 arguments".into(),
    ));
  }

  let a = &args[0];
  let b1 = &args[1];
  let b2 = &args[2];
  let c1 = &args[3];
  let c2 = &args[4];
  let x = &args[5];
  let y = &args[6];

  // a = 0 => 1
  if matches!(a, Expr::Integer(0)) || matches!(a, Expr::Real(v) if *v == 0.0) {
    return Ok(Expr::Integer(1));
  }

  // Check if x or y is zero
  let x_zero =
    matches!(x, Expr::Integer(0)) || matches!(x, Expr::Real(v) if *v == 0.0);
  let y_zero =
    matches!(y, Expr::Integer(0)) || matches!(y, Expr::Real(v) if *v == 0.0);

  // x = 0, y = 0 => 1
  if x_zero && y_zero {
    return Ok(Expr::Integer(1));
  }

  // b1 = 0 or x = 0 => Hypergeometric2F1[a, b2, c2, y]
  let b1_zero =
    matches!(b1, Expr::Integer(0)) || matches!(b1, Expr::Real(v) if *v == 0.0);
  if b1_zero || x_zero {
    return crate::evaluator::evaluate_function_call_ast(
      "Hypergeometric2F1",
      &[a.clone(), b2.clone(), c2.clone(), y.clone()],
    );
  }

  // b2 = 0 or y = 0 => Hypergeometric2F1[a, b1, c1, x]
  let b2_zero =
    matches!(b2, Expr::Integer(0)) || matches!(b2, Expr::Real(v) if *v == 0.0);
  if b2_zero || y_zero {
    return crate::evaluator::evaluate_function_call_ast(
      "Hypergeometric2F1",
      &[a.clone(), b1.clone(), c1.clone(), x.clone()],
    );
  }

  // Numeric evaluation when all args are numeric and at least one is Real
  let vals: Vec<Option<f64>> = args.iter().map(expr_to_f64).collect();
  let has_real = args.iter().any(|a| matches!(a, Expr::Real(_)));

  if vals.iter().all(std::option::Option::is_some) && has_real {
    let a = vals[0].unwrap();
    let b1 = vals[1].unwrap();
    let b2 = vals[2].unwrap();
    let c1 = vals[3].unwrap();
    let c2 = vals[4].unwrap();
    let x = vals[5].unwrap();
    let y = vals[6].unwrap();
    return Ok(Expr::Real(appell_f2_numeric(a, b1, b2, c1, c2, x, y)));
  }

  // Unevaluated
  Ok(unevaluated("AppellF2", args))
}

/// Compute F2(a, b1, b2; c1, c2; x, y) using double series
fn appell_f2_numeric(
  a: f64,
  b1: f64,
  b2: f64,
  c1: f64,
  c2: f64,
  x: f64,
  y: f64,
) -> f64 {
  // F2 = Σ_{m=0}^∞ Σ_{n=0}^∞ (a)_{m+n} (b1)_m (b2)_n / ((c1)_m (c2)_n m! n!) x^m y^n
  // term(m, n+1) / term(m, n) = (a+m+n)(b2+n) / ((c2+n)(n+1)) * y
  // For each m, the n=0 base term relative to (m-1, 0):
  //   coeff_m *= (a+m-1)(b1+m-1) / ((c1+m-1) * m) * x
  // But (a)_{m+n} = (a)_m * prod_{k=0..n-1}(a+m+k), so splitting:
  //   base_m = (a)_m (b1)_m / ((c1)_m m!) x^m
  //   inner_n = (a+m)_n (b2)_n / ((c2)_n n!) y^n

  let mut total = 0.0;
  let mut coeff_m = 1.0; // (a)_m (b1)_m / ((c1)_m m!) x^m

  for m in 0..200 {
    // Inner sum over n
    let mut inner_sum = 1.0; // n=0 term
    let mut coeff_n = 1.0;

    for n in 1..200 {
      coeff_n *= (a + m as f64 + n as f64 - 1.0) * (b2 + n as f64 - 1.0)
        / ((c2 + n as f64 - 1.0) * n as f64)
        * y;
      inner_sum += coeff_n;
      if coeff_n.abs() < 1e-16 * inner_sum.abs().max(1e-300) {
        break;
      }
    }

    total += coeff_m * inner_sum;

    // Update coeff_m for m+1
    if m < 199 {
      coeff_m *= (a + m as f64) * (b1 + m as f64)
        / ((c1 + m as f64) * (m as f64 + 1.0))
        * x;
      if coeff_m.abs() < 1e-16 * total.abs().max(1e-300) {
        break;
      }
    }
  }

  total
}

/// AppellF3[a1, a2, b1, b2, c, x, y] - Appell hypergeometric function F3
/// F3(a1, a2, b1, b2; c; x, y) = Σ_{m,n≥0} (a1)_m (a2)_n (b1)_m (b2)_n / ((c)_{m+n} m! n!) x^m y^n
pub fn appell_f3_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 7 {
    return Err(InterpreterError::EvaluationError(
      "AppellF3 expects exactly 7 arguments".into(),
    ));
  }

  let a1 = &args[0];
  let a2 = &args[1];
  let b1 = &args[2];
  let b2 = &args[3];
  let c = &args[4];
  let x = &args[5];
  let y = &args[6];

  let is_zero = |e: &Expr| -> bool {
    matches!(e, Expr::Integer(0)) || matches!(e, Expr::Real(v) if *v == 0.0)
  };

  let x_zero = is_zero(x);
  let y_zero = is_zero(y);

  // x = 0, y = 0 => 1
  if x_zero && y_zero {
    return Ok(Expr::Integer(1));
  }

  // a1 = 0 or b1 = 0 or x = 0 => Hypergeometric2F1[a2, b2, c, y]
  if is_zero(a1) || is_zero(b1) || x_zero {
    return crate::evaluator::evaluate_function_call_ast(
      "Hypergeometric2F1",
      &[a2.clone(), b2.clone(), c.clone(), y.clone()],
    );
  }

  // a2 = 0 or b2 = 0 or y = 0 => Hypergeometric2F1[a1, b1, c, x]
  if is_zero(a2) || is_zero(b2) || y_zero {
    return crate::evaluator::evaluate_function_call_ast(
      "Hypergeometric2F1",
      &[a1.clone(), b1.clone(), c.clone(), x.clone()],
    );
  }

  // Numeric evaluation when all args are numeric and at least one is Real
  let vals: Vec<Option<f64>> = args.iter().map(expr_to_f64).collect();
  let has_real = args.iter().any(|a| matches!(a, Expr::Real(_)));

  if vals.iter().all(std::option::Option::is_some) && has_real {
    let a1 = vals[0].unwrap();
    let a2 = vals[1].unwrap();
    let b1 = vals[2].unwrap();
    let b2 = vals[3].unwrap();
    let c = vals[4].unwrap();
    let x = vals[5].unwrap();
    let y = vals[6].unwrap();
    return Ok(Expr::Real(appell_f3_numeric(a1, a2, b1, b2, c, x, y)));
  }

  // Unevaluated
  Ok(unevaluated("AppellF3", args))
}

/// Compute F3(a1, a2, b1, b2; c; x, y) using double series
fn appell_f3_numeric(
  a1: f64,
  a2: f64,
  b1: f64,
  b2: f64,
  c: f64,
  x: f64,
  y: f64,
) -> f64 {
  // F3 = Σ_{m=0}^∞ Σ_{n=0}^∞ (a1)_m (a2)_n (b1)_m (b2)_n / ((c)_{m+n} m! n!) x^m y^n
  // The m-loop base (n=0): (a1)_m (b1)_m / ((c)_m m!) x^m
  // For each m, inner n: ratio = (a2+n-1)(b2+n-1) / ((c+m+n-1) n) * y

  let mut total = 0.0;
  let mut coeff_m = 1.0; // (a1)_m (b1)_m / ((c)_m m!) x^m

  for m in 0..200 {
    // Inner sum over n
    let mut inner_sum = 1.0;
    let mut coeff_n = 1.0;

    for n in 1..200 {
      coeff_n *= (a2 + n as f64 - 1.0) * (b2 + n as f64 - 1.0)
        / ((c + m as f64 + n as f64 - 1.0) * n as f64)
        * y;
      inner_sum += coeff_n;
      if coeff_n.abs() < 1e-16 * inner_sum.abs().max(1e-300) {
        break;
      }
    }

    total += coeff_m * inner_sum;

    // Update coeff_m for m+1
    if m < 199 {
      coeff_m *= (a1 + m as f64) * (b1 + m as f64)
        / ((c + m as f64) * (m as f64 + 1.0))
        * x;
      if coeff_m.abs() < 1e-16 * total.abs().max(1e-300) {
        break;
      }
    }
  }

  total
}

/// AppellF4[a, b, c1, c2, x, y] - Appell hypergeometric function F4
/// F4(a, b; c1, c2; x, y) = Σ_{m,n≥0} (a)_{m+n} (b)_{m+n} / ((c1)_m (c2)_n m! n!) x^m y^n
pub fn appell_f4_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 6 {
    return Err(InterpreterError::EvaluationError(
      "AppellF4 expects exactly 6 arguments".into(),
    ));
  }

  let a = &args[0];
  let b = &args[1];
  let c1 = &args[2];
  let c2 = &args[3];
  let x = &args[4];
  let y = &args[5];

  let is_zero = |e: &Expr| -> bool {
    matches!(e, Expr::Integer(0)) || matches!(e, Expr::Real(v) if *v == 0.0)
  };

  // a = 0 or b = 0 => 1
  if is_zero(a) || is_zero(b) {
    return Ok(Expr::Integer(1));
  }

  let x_zero = is_zero(x);
  let y_zero = is_zero(y);

  // x = 0, y = 0 => 1
  if x_zero && y_zero {
    return Ok(Expr::Integer(1));
  }

  // x = 0 => Hypergeometric2F1[a, b, c2, y]
  if x_zero {
    return crate::evaluator::evaluate_function_call_ast(
      "Hypergeometric2F1",
      &[a.clone(), b.clone(), c2.clone(), y.clone()],
    );
  }

  // y = 0 => Hypergeometric2F1[a, b, c1, x]
  if y_zero {
    return crate::evaluator::evaluate_function_call_ast(
      "Hypergeometric2F1",
      &[a.clone(), b.clone(), c1.clone(), x.clone()],
    );
  }

  // Numeric evaluation when all args are numeric and at least one is Real
  let vals: Vec<Option<f64>> = args.iter().map(expr_to_f64).collect();
  let has_real = args.iter().any(|a| matches!(a, Expr::Real(_)));

  if vals.iter().all(std::option::Option::is_some) && has_real {
    let a = vals[0].unwrap();
    let b = vals[1].unwrap();
    let c1 = vals[2].unwrap();
    let c2 = vals[3].unwrap();
    let x = vals[4].unwrap();
    let y = vals[5].unwrap();
    return Ok(Expr::Real(appell_f4_numeric(a, b, c1, c2, x, y)));
  }

  // Unevaluated
  Ok(unevaluated("AppellF4", args))
}

/// Compute F4(a, b; c1, c2; x, y) using double series
fn appell_f4_numeric(a: f64, b: f64, c1: f64, c2: f64, x: f64, y: f64) -> f64 {
  // F4 = Σ_{m=0}^∞ Σ_{n=0}^∞ (a)_{m+n} (b)_{m+n} / ((c1)_m (c2)_n m! n!) x^m y^n
  // Base at n=0: (a)_m (b)_m / ((c1)_m m!) x^m
  // Inner ratio n→n+1: (a+m+n)(b+m+n) / ((c2+n)(n+1)) * y

  let mut total = 0.0;
  let mut coeff_m = 1.0;

  for m in 0..200 {
    let mut inner_sum = 1.0;
    let mut coeff_n = 1.0;

    for n in 1..200 {
      coeff_n *= (a + m as f64 + n as f64 - 1.0)
        * (b + m as f64 + n as f64 - 1.0)
        / ((c2 + n as f64 - 1.0) * n as f64)
        * y;
      inner_sum += coeff_n;
      if coeff_n.abs() < 1e-16 * inner_sum.abs().max(1e-300) {
        break;
      }
    }

    total += coeff_m * inner_sum;

    if m < 199 {
      coeff_m *= (a + m as f64) * (b + m as f64)
        / ((c1 + m as f64) * (m as f64 + 1.0))
        * x;
      if coeff_m.abs() < 1e-16 * total.abs().max(1e-300) {
        break;
      }
    }
  }

  total
}

/// PolygonalNumber[n] - nth triangular number = n*(n+1)/2
/// PolygonalNumber[r, n] - nth r-gonal number = n*((r-2)*n - r + 4) / 2
pub fn polygonal_number_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let (r, n) = match args.len() {
    1 => (Expr::Integer(3), args[0].clone()),
    2 => (args[0].clone(), args[1].clone()),
    _ => {
      return Err(InterpreterError::EvaluationError(
        "PolygonalNumber expects 1 or 2 arguments".into(),
      ));
    }
  };

  // Rewrite to: n * ((r - 2) * n - r + 4) / 2
  // Evaluate: Times[n, Plus[Times[Plus[r, -2], n], Times[-1, r], 4], Power[2, -1]]
  let r_minus_2 = crate::evaluator::evaluate_function_call_ast(
    "Plus",
    &[r.clone(), Expr::Integer(-2)],
  )?;
  let r_minus_2_times_n = crate::evaluator::evaluate_function_call_ast(
    "Times",
    &[r_minus_2, n.clone()],
  )?;
  let neg_r = crate::evaluator::evaluate_function_call_ast(
    "Times",
    &[Expr::Integer(-1), r],
  )?;
  let inner = crate::evaluator::evaluate_function_call_ast(
    "Plus",
    &[r_minus_2_times_n, neg_r, Expr::Integer(4)],
  )?;
  let half = crate::evaluator::evaluate_function_call_ast(
    "Power",
    &[Expr::Integer(2), Expr::Integer(-1)],
  )?;
  crate::evaluator::evaluate_function_call_ast("Times", &[n, inner, half])
}

/// PerfectNumber[n] - gives the nth perfect number
/// Perfect numbers are 2^(p-1) * (2^p - 1) where 2^p - 1 is a Mersenne prime.
pub fn perfect_number_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 1 {
    return Err(InterpreterError::EvaluationError(
      "PerfectNumber expects exactly 1 argument".into(),
    ));
  }

  let n = match &args[0] {
    Expr::Integer(n) if *n >= 1 => *n as usize,
    // A list threads (PerfectNumber is not Listable, but maps over one).
    Expr::List(items) => {
      return Ok(Expr::List(
        items
          .iter()
          .map(|item| perfect_number_ast(std::slice::from_ref(item)))
          .collect::<Result<Vec<_>, _>>()?
          .into(),
      ));
    }
    _ => {
      use crate::syntax::MessagePiece;
      let call = unevaluated("PerfectNumber", args);
      crate::emit_message(&crate::syntax::format_message_pieces(&[
        MessagePiece::Text("PerfectNumber::pintprm: Parameter ".to_string()),
        MessagePiece::Expr(&args[0]),
        MessagePiece::Text(" at position 1 in ".to_string()),
        MessagePiece::Expr(&call),
        MessagePiece::Text(
          " is expected to be a positive integer.".to_string(),
        ),
      ]));
      return Ok(call);
    }
  };

  // Known Mersenne prime exponents (sufficient for the first 51 known perfect numbers)
  let mersenne_exponents: &[u32] = &[
    2, 3, 5, 7, 13, 17, 19, 31, 61, 89, 107, 127, 521, 607, 1279, 2203, 2281,
    3217, 4253, 4423, 9689, 9941, 11213, 19937, 21701, 23209, 44497, 86243,
    110503, 132049, 216091, 756839, 859433, 1257787, 1398269, 2976221, 3021377,
    6972593, 13466917, 20996011, 24036583, 25964951, 30402457, 32582657,
    37156667, 42643801, 43112609, 57885161, 74207281, 77232917, 82589933,
  ];

  if n > mersenne_exponents.len() {
    return Ok(unevaluated("PerfectNumber", args));
  }

  let p = mersenne_exponents[n - 1];

  // Compute 2^(p-1) * (2^p - 1) using BigInt
  let two = BigInt::from(2);
  let two_p = two.pow(p);
  let two_p_minus_1 = &two_p - BigInt::from(1);
  let two_p_minus_1_exp = two.pow(p - 1);
  let perfect = two_p_minus_1_exp * two_p_minus_1;

  // Try to fit in i128, otherwise use BigInteger
  use num_traits::ToPrimitive;
  if let Some(val) = perfect.to_i128() {
    Ok(Expr::Integer(val))
  } else {
    Ok(Expr::BigInteger(perfect))
  }
}

/// RamanujanTau[n] - Ramanujan tau function
/// τ(n) is the coefficient of q^n in q * ∏_{k=1}^∞ (1-q^k)^24
pub fn ramanujan_tau_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 1 {
    return Err(InterpreterError::EvaluationError(
      "RamanujanTau expects exactly 1 argument".into(),
    ));
  }

  match &args[0] {
    Expr::Integer(n) => {
      let n = *n;
      if n <= 0 {
        return Ok(Expr::Integer(0));
      }
      if n <= 1 << 16 {
        return Ok(bigint_to_expr(ramanujan_tau_big(n as usize)));
      }
      // τ is multiplicative, and on prime powers
      //   τ(p^(k+1)) = τ(p) τ(p^k) − p^11 τ(p^(k−1)),
      // so only τ at the prime factors needs the series.
      let Some(factors) =
        crate::functions::math_ast::number_theory::prime_factorization_u128(
          n as u128,
        )
      else {
        return Ok(unevaluated("RamanujanTau", args));
      };
      let mut tau = num_bigint::BigInt::from(1);
      for (p, e) in factors {
        // The series for τ(p) holds p big integers.
        crate::evaluator::reserve_memory(p.saturating_mul(64))?;
        let tau_p = ramanujan_tau_big(p as usize);
        let p11 = num_bigint::BigInt::from(p).pow(11);
        let (mut prev, mut cur) = (num_bigint::BigInt::from(1), tau_p.clone());
        for _ in 1..e {
          let next = &tau_p * &cur - &p11 * &prev;
          prev = std::mem::replace(&mut cur, next);
        }
        tau *= cur;
      }
      Ok(bigint_to_expr(tau))
    }
    _ => Ok(unevaluated("RamanujanTau", args)),
  }
}

/// τ(n) as a machine integer (it fits for every n a series is taken to).
pub(crate) fn ramanujan_tau_compute(n: usize) -> i128 {
  use num_traits::ToPrimitive;
  ramanujan_tau_big(n).to_i128().unwrap_or(0)
}

/// τ(n) exactly, from Ramanujan's identity
/// 756 τ(n) = 65 σ11(n) + 691 σ5(n) − 252·691 Σ_{k=1}^{n−1} σ5(k) σ5(n−k),
/// with big integers throughout: expanding q ∏ (1 − q^k)^24 instead
/// overflows machine integers in its intermediate coefficients long before
/// τ(n) itself does.
fn ramanujan_tau_big(n: usize) -> num_bigint::BigInt {
  use num_bigint::BigInt;
  // σ5(k) for k < n by a divisor sieve.
  let mut sigma5 = vec![BigInt::from(0); n];
  for d in 1..n {
    let d5 = BigInt::from(d).pow(5);
    for m in (d..n).step_by(d) {
      sigma5[m] += &d5;
    }
  }
  let mut convolution = BigInt::from(0);
  for k in 1..n {
    convolution += &sigma5[k] * &sigma5[n - k];
  }
  let (mut s5, mut s11) = (BigInt::from(0), BigInt::from(0));
  for d in (1..=n).filter(|d| n.is_multiple_of(*d)) {
    s5 += BigInt::from(d).pow(5);
    s11 += BigInt::from(d).pow(11);
  }
  (s11 * 65 + s5 * 691 - convolution * (252 * 691)) / 756
}

/// PowersRepresentations[n, k, p] gives all representations of n as a sum of
/// k non-negative integers each raised to the power p.
pub fn powers_representations_ast(
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  if args.len() != 3 {
    return Err(InterpreterError::EvaluationError(
      "PowersRepresentations expects 3 arguments".into(),
    ));
  }

  let n = match &args[0] {
    Expr::Integer(v) => *v,
    _ => {
      return Ok(unevaluated("PowersRepresentations", args));
    }
  };

  let k = match &args[1] {
    Expr::Integer(v) if *v >= 0 => *v as usize,
    Expr::Integer(_) => return Ok(Expr::List(vec![].into())),
    _ => {
      return Ok(unevaluated("PowersRepresentations", args));
    }
  };

  let p = match &args[2] {
    // Past u32 only 0 and 1 have a p-th power of at most n, as they do
    // for p = u32::MAX.
    Expr::Integer(v) if *v >= 1 => u32::try_from(*v).unwrap_or(u32::MAX),
    Expr::Integer(_) => {
      return Ok(unevaluated("PowersRepresentations", args));
    }
    _ => {
      return Ok(unevaluated("PowersRepresentations", args));
    }
  };

  // Negative numbers have no representations as sums of powers
  if n < 0 {
    return Ok(Expr::List(vec![].into()));
  }

  let n = n as u128;

  let mut results: Vec<Vec<u128>> = Vec::new();
  let mut current: Vec<u128> = Vec::new();
  powers_rep_search(n, k, p, 0, &mut current, &mut results);

  // Convert to Expr
  let expr_results: Vec<Expr> = results
    .into_iter()
    .map(|rep| {
      Expr::List(rep.into_iter().map(|v| Expr::Integer(v as i128)).collect())
    })
    .collect();

  Ok(Expr::List(expr_results.into()))
}

/// Recursive search for power representations.
/// Find all non-decreasing sequences of `remaining` non-negative integers,
/// each >= `min_val`, whose `p`-th powers sum to `target`.
fn powers_rep_search(
  target: u128,
  remaining: usize,
  p: u32,
  min_val: u128,
  current: &mut Vec<u128>,
  results: &mut Vec<Vec<u128>>,
) {
  if remaining == 0 {
    if target == 0 {
      results.push(current.clone());
    }
    return;
  }

  // Maximum value that could contribute
  // val^p <= target, so val <= target^(1/p)
  let max_val = if target == 0 {
    0
  } else {
    // Integer p-th root via binary search
    let mut lo = min_val;
    let mut hi = if p == 1 {
      target
    } else if p == 2 {
      (target as f64).sqrt() as u128 + 2
    } else {
      (target as f64).powf(1.0 / p as f64) as u128 + 2
    };
    while lo < hi {
      let mid = lo + (hi - lo).div_ceil(2);
      if let Some(power) = mid.checked_pow(p) {
        if power <= target {
          lo = mid;
        } else {
          hi = mid - 1;
        }
      } else {
        // Overflow means too large
        hi = mid - 1;
      }
    }
    lo
  };

  let start = min_val;
  let mut val = start;
  loop {
    if val > max_val {
      break;
    }
    let power = match val.checked_pow(p) {
      Some(v) if v <= target => v,
      _ => break,
    };
    // Pruning: remaining values are all >= val, so minimum sum is
    // remaining * val^p. If that exceeds target, stop.
    if let Some(min_remaining_sum) = power.checked_mul(remaining as u128)
      && min_remaining_sum > target
    {
      break;
    }
    current.push(val);
    powers_rep_search(target - power, remaining - 1, p, val, current, results);
    current.pop();
    val += 1;
  }
}

/// EffectiveInterest[r, p] - effective annual rate from a nominal annual rate
/// `r` compounded once every period `p` of a year. With p > 0 the formula
/// is (1 + p*r)^(1/p) - 1; the limit at p = 0 is E^r - 1 (continuous
/// compounding). Listable in `r`.
pub fn effective_interest_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  // EffectiveInterest[{r1, …, rn}]: the compound average growth rate of the
  // schedule, (Product[1 + ri])^(1/n) - 1.
  if let [Expr::List(rates)] = args
    && !rates.is_empty()
    && !rates
      .iter()
      .any(|r| matches!(r, Expr::List(_) | Expr::Rule { .. }))
  {
    let product = times(
      rates
        .iter()
        .map(|r| plus(vec![Expr::Integer(1), r.clone()]))
        .collect(),
    );
    let root = pow(
      product,
      crate::functions::math_ast::make_rational(1, rates.len() as i128),
    );
    return crate::evaluator::evaluate_expr_to_expr(&plus(vec![
      Expr::Integer(-1),
      root,
    ]));
  }
  if args.len() != 2 {
    return Ok(unevaluated("EffectiveInterest", args));
  }
  // Listable on the first argument.
  if let Expr::List(items) = &args[0] {
    let mut out = Vec::with_capacity(items.len());
    for item in items {
      out.push(effective_interest_ast(&[item.clone(), args[1].clone()])?);
    }
    return Ok(Expr::List(out.into()));
  }

  let r = &args[0];
  let p = &args[1];

  // p = 0 → E^r - 1 (continuous compounding).
  let p_is_zero = match p {
    Expr::Integer(0) => true,
    Expr::Real(f) => *f == 0.0,
    _ => false,
  };
  if p_is_zero {
    // -1 + E^r
    let e_r = pow(id_expr("E"), r.clone());
    let expr = plus(vec![Expr::Integer(-1), e_r]);
    return crate::evaluator::evaluate_expr_to_expr(&expr);
  }

  // General form: (1 + p*r)^(1/p) - 1.
  let pr = times(vec![p.clone(), r.clone()]);
  let one_plus_pr = plus(vec![Expr::Integer(1), pr]);
  let inv_p = pow(p.clone(), Expr::Integer(-1));
  let pow = pow(one_plus_pr, inv_p);
  let expr = plus(vec![Expr::Integer(-1), pow]);
  crate::evaluator::evaluate_expr_to_expr(&expr)
}

/// Entropy[list] — Shannon entropy (in nats) of the categorical
/// distribution of the elements of `list`.
/// Entropy[b, list] — Shannon entropy using logarithm base `b`.
///
/// For distinct elements with counts c_i and total n:
///   Entropy[list]    = Log[n] + (1/n) Sum[-c_i Log[c_i]]
///   Entropy[b, list] = Log[n]/Log[b] + (1/n) Sum[-c_i Log[c_i]/Log[b]]
/// The result is returned in exact symbolic form (matching wolframscript).
pub fn entropy_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  // Determine the base expression (None = natural log) and the list.
  let (base, list): (Option<&Expr>, &Expr) = match args.len() {
    1 => (None, &args[0]),
    2 => (Some(&args[0]), &args[1]),
    _ => {
      return Ok(unevaluated("Entropy", args));
    }
  };

  if let Some(base @ Expr::List(_)) = base {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      "Entropy::scalar: Argument ",
      base,
      " at position 1 is not a scalar.",
    ));
    return Ok(unevaluated("Entropy", args));
  }
  let Expr::List(items) = list else {
    // A sparse array has the entropy of its elements, a string that of
    // its characters.
    let elements = match list {
      Expr::FunctionCall { name, .. } if name == "SparseArray" => {
        Some("Normal")
      }
      Expr::String(_) => Some("Characters"),
      _ => None,
    };
    if let Some(f) = elements {
      let items = crate::evaluator::evaluate_function_call_ast(
        f,
        std::slice::from_ref(list),
      )?;
      if matches!(items, Expr::List(_)) {
        let mut new_args = args.to_vec();
        *new_args.last_mut().unwrap() = items;
        return entropy_ast(&new_args);
      }
    }
    crate::emit_message(&crate::syntax::format_message_with_expr(
      "Entropy::targ: Argument ",
      list,
      &format!(
        " at position {} should be a list, array or string.",
        args.len()
      ),
    ));
    return Ok(unevaluated("Entropy", args));
  };

  // Empty list -> 0 (matches wolframscript).
  if items.is_empty() {
    return Ok(Expr::Integer(0));
  }

  // Count occurrences of each distinct element, preserving first-seen order.
  use std::collections::HashMap;
  let mut counts: HashMap<String, i128> = HashMap::new();
  let mut order: Vec<String> = Vec::new();
  for item in items {
    let key = expr_to_string(item);
    if let Some(c) = counts.get_mut(&key) {
      *c += 1;
    } else {
      order.push(key.clone());
      counts.insert(key, 1);
    }
  }
  let n = items.len() as i128;
  let base_str = base.map(expr_to_string);

  // Build: Log[n] + (1/n) Sum[-c_i Log[c_i]], rebasing each Log to the given
  // base when one is supplied. Use the two-argument `Log[base, x]` form rather
  // than `Log[x]/Log[base]` so that exact powers collapse (`Log[2, 8] -> 3`)
  // while non-powers stay as the ratio (`Log[2, 6] -> Log[6]/Log[2]`), matching
  // wolframscript.
  let log = |x: String| -> String {
    match &base_str {
      Some(b) => format!("Log[{b}, {x}]"),
      None => format!("Log[{x}]"),
    }
  };

  let sum_terms: Vec<String> = order
    .iter()
    .map(|k| {
      let c = counts[k];
      format!("-{}*{}", c, log(c.to_string()))
    })
    .collect();

  let code = format!(
    "{} + (1/{})*({})",
    log(n.to_string()),
    n,
    sum_terms.join(" + ")
  );

  crate::interpret_to_expr(&code)
}

/// RealExponent[x] gives the base-10 real exponent of x, i.e. Log[10, Abs[x]].
/// RealExponent[x, b] gives the base-b real exponent, i.e. Log[b, Abs[x]].
///
/// The result is returned as a machine-precision real number. The base b must
/// be a real number greater than 1; otherwise the expression is left
/// unevaluated (matching wolframscript, which additionally prints a message).
/// An exact zero magnitude yields -Infinity.
pub fn real_exponent_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.is_empty() || args.len() > 2 {
    return Ok(unevaluated("RealExponent", args));
  }

  let unevaluated = || unevaluated("RealExponent", args);

  // Determine the base. Default is 10. The base must be a real number > 1.
  let base: f64 = if args.len() == 2 {
    match try_eval_to_f64(&args[1]) {
      Some(b) if b.is_finite() && b > 1.0 => b,
      _ => return Ok(unevaluated()),
    }
  } else {
    10.0
  };

  // Compute the magnitude Abs[x] and reduce it to a real number.
  let abs_expr =
    crate::evaluator::evaluate_function_call_ast("Abs", &[args[0].clone()])?;

  // Exact-zero magnitude → -Infinity.
  if matches!(&abs_expr, Expr::Integer(0))
    || matches!(&abs_expr, Expr::Real(f) if *f == 0.0)
  {
    return Ok(neg1(id_expr("Infinity")));
  }

  let magnitude = match try_eval_to_f64(&abs_expr) {
    Some(m) if m.is_finite() && m > 0.0 => m,
    _ => return Ok(unevaluated()),
  };

  // Log[b, Abs[x]] as a machine real, using the most direct primitive
  // available for common bases to best match wolframscript's output.
  let result = if base == 10.0 {
    magnitude.log10()
  } else if base == 2.0 {
    magnitude.log2()
  } else {
    magnitude.log2() / base.log2()
  };

  Ok(Expr::Real(result))
}
