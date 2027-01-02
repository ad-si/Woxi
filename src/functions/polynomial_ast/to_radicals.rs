use super::*;

/// ToRadicals[expr] — convert Root objects to explicit radical expressions.
pub fn to_radicals_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.is_empty() {
    return Err(InterpreterError::EvaluationError(
      "ToRadicals expects 1 argument".into(),
    ));
  }
  // Cubics -> False / Quartics -> False keep roots of polynomials of that
  // degree as Root objects.
  let mut keep = RootDegrees::default();
  for opt in &args[1..] {
    if let Expr::Rule {
      pattern,
      replacement,
    } = opt
      && let Expr::Identifier(name) = pattern.as_ref()
    {
      let off =
        matches!(replacement.as_ref(), Expr::Identifier(v) if v == "False");
      match name.as_str() {
        "Cubics" => keep.cubics = off,
        "Quartics" => keep.quartics = off,
        _ => {}
      }
    }
  }
  to_radicals_inner(&args[0], keep)
}

#[derive(Clone, Copy, Default)]
struct RootDegrees {
  cubics: bool,
  quartics: bool,
}

fn root_degree(func: &Expr) -> Option<usize> {
  let Expr::Function { body } = func else {
    return None;
  };
  extract_poly_coefficients(body)?.len().checked_sub(1)
}

/// `Root[f, k]` with fewer than `k` roots: no number.
pub(crate) fn is_missing_root(e: &Expr) -> bool {
  matches!(e, Expr::FunctionCall { name, args }
  if name == "Root"
    && match args.get(1) {
      Some(Expr::Integer(k)) => evaluated_root_degree(&args[0])
        .is_some_and(|d| *k > d as i128),
      // (`Root[f, k]` with a symbol names no root.)
      Some(_) => matches!(args[0], Expr::Function { .. }),
      None => false,
    })
}

/// The degree of the polynomial of a `Root`, as written.
fn evaluated_root_degree(func: &Expr) -> Option<usize> {
  let Expr::Function { body } = func else {
    return None;
  };
  let body = crate::evaluator::evaluate_expr_to_expr(body).ok()?;
  extract_poly_coefficients(&body)?.len().checked_sub(1)
}

fn to_radicals_inner(
  expr: &Expr,
  keep: RootDegrees,
) -> Result<Expr, InterpreterError> {
  let recurse = |e: &Expr| to_radicals_inner(e, keep);
  match expr {
    Expr::FunctionCall { name, args }
      if name == "Root"
        && (args.len() == 2 || args.len() == 3)
        && (keep.cubics || keep.quartics)
        && match root_degree(&args[0]) {
          Some(3) => keep.cubics,
          Some(4) => keep.quartics,
          _ => false,
        } =>
    {
      Ok(expr.clone())
    }
    Expr::FunctionCall { name, args } if name == "RootSum" => {
      match super::root_sum_terms(args)? {
        Some(sum) => recurse(&sum),
        None => Ok(expr.clone()),
      }
    }
    // (Of what is no polynomial, `Root[1, f &, k]`, nothing is left out.)
    Expr::FunctionCall { name, args }
      if name == "Root"
        && matches!(args.get(1), Some(Expr::Function { .. })) =>
    {
      Ok(expr.clone())
    }
    // Root[f&, k] or Root[f&, k, type] — evaluate to get the radical form.
    // Wolfram canonicalizes 2-arg Root to a 3-arg form with type 0; treat
    // both shapes the same here.
    Expr::FunctionCall { name, args }
      if name == "Root" && (args.len() == 2 || args.len() == 3) =>
    {
      let two_args = vec![args[0].clone(), args[1].clone()];
      // First try the standard root_ast solver
      let result = super::root_ast(&two_args)?;
      // If root_ast returned unevaluated Root[...], try our own radical extraction
      if let Expr::FunctionCall { name: rn, .. } = &result
        && rn == "Root"
      {
        if let Some(unity) = root_of_unity_radical(expr, &args[0]) {
          return Ok(unity);
        }
        return Ok(root_to_radical(&args[0], &args[1]));
      }
      Ok(result)
    }
    // Recurse into function calls; only what changed is evaluated again.
    Expr::FunctionCall { name, args } => {
      let new_args: Vec<Expr> =
        args.iter().map(recurse).collect::<Result<Vec<_>, _>>()?;
      if new_args
        .iter()
        .zip(args.iter())
        .all(|(n, o)| crate::evaluator::pattern_matching::expr_equal(n, o))
      {
        return Ok(expr.clone());
      }
      crate::evaluator::evaluate_expr_to_expr(&Expr::FunctionCall {
        name: name.clone(),
        args: new_args.into(),
      })
    }
    // Recurse into lists
    Expr::List(items) => {
      let new_items: Vec<Expr> =
        items.iter().map(recurse).collect::<Result<Vec<_>, _>>()?;
      Ok(Expr::List(new_items.into()))
    }
    // Recurse into binary ops
    Expr::BinaryOp { op, left, right } => {
      let l = recurse(left)?;
      let r = recurse(right)?;
      if crate::evaluator::pattern_matching::expr_equal(&l, left)
        && crate::evaluator::pattern_matching::expr_equal(&r, right)
      {
        return Ok(expr.clone());
      }
      crate::evaluator::evaluate_expr_to_expr(&binop(*op, l, r))
    }
    // Recurse into unary ops
    Expr::UnaryOp { op, operand } => {
      let o = recurse(operand)?;
      if crate::evaluator::pattern_matching::expr_equal(&o, operand) {
        return Ok(expr.clone());
      }
      crate::evaluator::evaluate_expr_to_expr(&Expr::UnaryOp {
        op: *op,
        operand: Box::new(o),
      })
    }
    _ => Ok(expr.clone()),
  }
}

/// A root of a factor of `x^N - 1` (a cyclotomic polynomial such as
/// `1 + x + x^2 + x^3 + x^4`) is a root of unity `E^(2 Pi I m/N)`, written
/// as Wolfram does: `(-1)^(2 m/N)`, which evaluates to forms like
/// `-(-1)^(1/5)`.
fn root_of_unity_radical(root: &Expr, func: &Expr) -> Option<Expr> {
  let body = match func {
    Expr::Function { body } => body.as_ref(),
    _ => return None,
  };
  let coeffs: Vec<i128> = extract_poly_coefficients(body)?
    .iter()
    .map(|c| match c {
      Expr::Integer(n) => Some(*n),
      _ => None,
    })
    .collect::<Option<_>>()?;
  let degree = coeffs.len().checked_sub(1)?;
  if degree < 2 || coeffs[degree] != 1 || coeffs[0].abs() != 1 {
    return None;
  }
  let value = crate::evaluator::evaluate_expr_to_expr(&Expr::FunctionCall {
    name: "N".to_string(),
    args: vec![root.clone()].into(),
  })
  .ok()?;
  let (re, im) =
    crate::functions::math_ast::numeric_utils::try_extract_complex_float(
      &value,
    )
    .or_else(|| {
      crate::functions::math_ast::try_eval_to_f64(&value).map(|v| (v, 0.0))
    })?;
  if (re.hypot(im) - 1.0).abs() > 1e-9 {
    return None;
  }
  // The order N: the smallest one for which the polynomial divides
  // x^N - 1, i.e. x^N leaves remainder 1 modulo it.
  let divides = |n: usize| -> bool {
    // Remainder of x^n modulo the monic polynomial, as coefficients.
    let mut rem = vec![0i128; degree];
    rem[0] = 1;
    for _ in 0..n {
      // rem *= x
      let top = rem[degree - 1];
      for i in (1..degree).rev() {
        rem[i] = rem[i - 1];
      }
      rem[0] = 0;
      for i in 0..degree {
        rem[i] -= top * coeffs[i];
        if rem[i].abs() > 1 << 60 {
          return false;
        }
      }
    }
    rem[0] == 1 && rem[1..].iter().all(|&c| c == 0)
  };
  let order =
    (degree + 1..=8 * degree.max(4) * degree).find(|&n| divides(n))?;
  let turns = im.atan2(re) / std::f64::consts::TAU;
  let m = ((turns * order as f64).round() as i128).rem_euclid(order as i128);
  crate::evaluator::evaluate_expr_to_expr(&Expr::FunctionCall {
    name: "Power".to_string(),
    args: vec![
      Expr::Integer(-1),
      crate::functions::math_ast::numeric_utils::make_rational(
        2 * m,
        order as i128,
      ),
    ]
    .into(),
  })
  .ok()
}

fn mk_plus(args: Vec<Expr>) -> Expr {
  if args.len() == 1 {
    args.into_iter().next().unwrap()
  } else {
    plus(args)
  }
}

/// Extract integer polynomial coefficients from a pure function body.
/// The body should be a polynomial in Slot[1]. Returns coefficients [a0, a1, a2, ...].
fn extract_poly_coefficients(body: &Expr) -> Option<Vec<Expr>> {
  // Collect terms into a map: degree -> coefficient
  let mut coeffs = std::collections::BTreeMap::new();

  let terms = match body {
    Expr::FunctionCall { name, args } if name == "Plus" => args.clone(),
    _ => vec![body.clone()].into(),
  };

  for term in &terms {
    if let Some((deg, coeff)) = classify_term(term) {
      coeffs.insert(deg, coeff);
    } else {
      return None;
    }
  }

  if coeffs.is_empty() {
    return None;
  }

  let max_deg = *coeffs.keys().max()?;
  let mut result = Vec::new();
  for i in 0..=max_deg {
    result.push(coeffs.get(&i).cloned().unwrap_or(mk_int(0)));
  }
  Some(result)
}

/// Check if expr is Power[Slot[1], n] and return n.
fn get_slot_power_degree(expr: &Expr) -> Option<usize> {
  match expr {
    Expr::FunctionCall { name, args } if name == "Power" && args.len() == 2 => {
      if let Expr::Slot(1) = &args[0]
        && let Expr::Integer(n) = &args[1]
      {
        return Some(*n as usize);
      }
      None
    }
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      left,
      right,
    } => {
      if let Expr::Slot(1) = left.as_ref()
        && let Expr::Integer(n) = right.as_ref()
      {
        return Some(*n as usize);
      }
      None
    }
    _ => None,
  }
}

/// Classify a single term: return (degree, coefficient).
fn classify_term(term: &Expr) -> Option<(usize, Expr)> {
  // Constant (no slot): degree 0
  if !contains_slot(term) {
    return Some((0, term.clone()));
  }

  // Slot[1] alone: degree 1, coefficient 1
  if let Expr::Slot(1) = term {
    return Some((1, mk_int(1)));
  }

  // Power[Slot[1], n] (FunctionCall or BinaryOp form): degree n, coefficient 1
  if let Some(deg) = get_slot_power_degree(term) {
    return Some((deg, mk_int(1)));
  }

  // Times[coeff, slot_term] — handle both FunctionCall and BinaryOp forms
  let times_args: Option<(&Expr, &Expr)> = match term {
    Expr::FunctionCall { name, args } if name == "Times" && args.len() == 2 => {
      Some((&args[0], &args[1]))
    }
    Expr::BinaryOp {
      op: BinaryOperator::Times,
      left,
      right,
    } => Some((left.as_ref(), right.as_ref())),
    _ => None,
  };

  if let Some((a, b)) = times_args {
    let (slot_part, coeff_part) = if contains_slot(a) && !contains_slot(b) {
      (a, b)
    } else if contains_slot(b) && !contains_slot(a) {
      (b, a)
    } else {
      return None;
    };

    if let Expr::Slot(1) = slot_part {
      return Some((1, coeff_part.clone()));
    }
    if let Some(deg) = get_slot_power_degree(slot_part) {
      return Some((deg, coeff_part.clone()));
    }
  }

  // Times with more than 2 args: Times[c1, c2, ..., slot_term]
  if let Expr::FunctionCall { name, args } = term
    && name == "Times"
    && args.len() > 2
  {
    // Find which arg contains the slot
    let slot_idx = args.iter().position(contains_slot);
    if let Some(idx) = slot_idx {
      // All other args should be non-slot (coefficient)
      if args
        .iter()
        .enumerate()
        .all(|(i, a)| i == idx || !contains_slot(a))
      {
        let slot_part = &args[idx];
        let coeff_parts: Vec<Expr> = args
          .iter()
          .enumerate()
          .filter(|&(i, _)| i != idx)
          .map(|(_, a)| a.clone())
          .collect();
        let coeff = if coeff_parts.len() == 1 {
          coeff_parts.into_iter().next().unwrap()
        } else {
          times(coeff_parts)
        };

        if let Expr::Slot(1) = slot_part {
          return Some((1, coeff));
        }
        if let Some(deg) = get_slot_power_degree(slot_part) {
          return Some((deg, coeff));
        }
      }
    }
  }

  None
}

/// Check if an expression contains Slot[1].
fn contains_slot(expr: &Expr) -> bool {
  match expr {
    Expr::Slot(1) => true,
    Expr::FunctionCall { args, .. } => args.iter().any(contains_slot),
    Expr::BinaryOp { left, right, .. } => {
      contains_slot(left) || contains_slot(right)
    }
    Expr::UnaryOp { operand, .. } => contains_slot(operand),
    Expr::List(items) => items.iter().any(contains_slot),
    _ => false,
  }
}

/// Convert Root[f&, k] to radical form.
fn root_to_radical(func: &Expr, k_expr: &Expr) -> Expr {
  let k = match k_expr {
    Expr::Integer(n) => *n,
    _ => {
      return call("Root", vec![func.clone(), k_expr.clone()]);
    }
  };

  let body_raw = match func {
    Expr::Function { body } => body.as_ref(),
    _ => {
      return call("Root", vec![func.clone(), k_expr.clone()]);
    }
  };
  // Evaluate the body to normalize it into FunctionCall form (Plus, Times, Power)
  let body_eval = crate::evaluator::evaluate_expr_to_expr(body_raw)
    .unwrap_or_else(|_| body_raw.clone());
  let body = &body_eval;

  let Some(coeffs) = extract_poly_coefficients(body) else {
    return call("Root", vec![func.clone(), k_expr.clone()]);
  };

  let degree = coeffs.len() - 1;

  // Generate all roots and sort them, then pick the k-th one
  // Check if it's a pure polynomial x^n + c = 0 (only leading and constant terms)
  let is_pure = coeffs[1..degree].iter().all(|c| expr_to_string(c) == "0");

  let roots = if is_pure && degree >= 1 {
    Some(solve_pure_nth(&coeffs[degree], &coeffs[0], degree as i128))
  } else {
    match degree {
      1 => Some(solve_linear(&coeffs)),
      2 => Some(solve_quadratic(&coeffs)),
      3 => Some(solve_cubic(&coeffs)),
      4 => solve_quartic(&coeffs),
      _ => None,
    }
  };

  match roots {
    Some(root_exprs) => {
      // Evaluate and sort roots like root_ast does
      let mut evaluated_roots: Vec<Expr> = root_exprs
        .into_iter()
        .filter_map(|r| crate::evaluator::evaluate_expr_to_expr(&r).ok())
        .collect();

      evaluated_roots.sort_by(super::solve::root_order);

      // The root that `Root[f, k]` numbers as its k-th.
      use crate::functions::list_helpers_ast::expr_to_complex_parts as parts;
      if evaluated_roots.len() == degree
        && let Some(value) =
          crate::functions::math_ast::numerical::root_n_eval(func, k_expr)
        && let Some((re, im)) = parts(&value)
      {
        let distance = |e: &Expr| {
          crate::evaluator::evaluate_expr_to_expr(&call1("N", e.clone()))
            .ok()
            .and_then(|n| parts(&n))
            .map_or(f64::INFINITY, |(a, b)| (a - re).hypot(b - im))
        };
        if let Some(at) = evaluated_roots
          .iter()
          .position(|e| distance(e) <= 1e-9 * (1.0 + re.hypot(im)))
        {
          return evaluated_roots.swap_remove(at);
        }
      }
      match usize::try_from(k - 1) {
        Ok(idx) if idx < evaluated_roots.len() => evaluated_roots.remove(idx),
        _ => call("Root", vec![func.clone(), k_expr.clone()]),
      }
    }
    None => call("Root", vec![func.clone(), k_expr.clone()]),
  }
}

/// Solve linear: a0 + a1*x = 0 → x = -a0/a1
fn solve_linear(coeffs: &[Expr]) -> std::vec::Vec<Expr> {
  vec![times(vec![
    mk_int(-1),
    coeffs[0].clone(),
    pow(coeffs[1].clone(), mk_int(-1)),
  ])]
}

/// Solve quadratic: a0 + a1*x + a2*x^2 = 0
fn solve_quadratic(coeffs: &[Expr]) -> std::vec::Vec<Expr> {
  let a = &coeffs[2];
  let b = &coeffs[1];
  let c = &coeffs[0];

  // discriminant = b^2 - 4*a*c
  let disc = mk_plus(vec![
    pow(b.clone(), mk_int(2)),
    mk_times(mk_int(-4), mk_times(a.clone(), c.clone())),
  ]);
  let sqrt_disc = pow(disc, mk_ratio(1, 2));
  let denom = mk_times(mk_int(2), a.clone());

  // (-b ± sqrt(disc)) / (2a)
  let root1 = mk_times(
    mk_plus(vec![
      mk_times(mk_int(-1), b.clone()),
      mk_times(mk_int(-1), sqrt_disc.clone()),
    ]),
    pow(denom.clone(), mk_int(-1)),
  );
  let root2 = mk_times(
    mk_plus(vec![mk_times(mk_int(-1), b.clone()), sqrt_disc]),
    pow(denom, mk_int(-1)),
  );

  vec![root1, root2]
}

/// Solve depressed cubic x^3 + px + q = 0 using Cardano's formula.
/// Then shift for general cubic a0 + a1*x + a2*x^2 + a3*x^3 = 0.
fn solve_cubic(coeffs: &[Expr]) -> std::vec::Vec<Expr> {
  // Normalize: divide by leading coefficient
  let a3 = &coeffs[3];
  let a2 = &coeffs[2];
  let a1 = &coeffs[1];
  let a0 = &coeffs[0];

  // For now, handle the common case: x^n - c = 0 (binomial)
  // Check if a2 == 0 and a1 == 0: pure cubic a3*x^3 + a0 = 0
  let a2_str = expr_to_string(a2);
  let a1_str = expr_to_string(a1);

  if a2_str == "0" && a1_str == "0" {
    return solve_pure_nth(a3, a0, 3);
  }

  // General cubic: use Cardano's formula
  // Substitute x = t - a2/(3*a3) to get depressed cubic t^3 + pt + q = 0
  // p = (3*a3*a1 - a2^2) / (3*a3^2)
  // q = (2*a2^3 - 9*a3*a2*a1 + 27*a3^2*a0) / (27*a3^3)
  let shift = mk_times(
    mk_times(mk_int(-1), a2.clone()),
    pow(mk_times(mk_int(3), a3.clone()), mk_int(-1)),
  );

  let p = mk_times(
    mk_plus(vec![
      mk_times(mk_int(3), mk_times(a3.clone(), a1.clone())),
      mk_times(mk_int(-1), pow(a2.clone(), mk_int(2))),
    ]),
    pow(mk_times(mk_int(3), pow(a3.clone(), mk_int(2))), mk_int(-1)),
  );

  let q = mk_times(
    mk_plus(vec![
      mk_times(mk_int(2), pow(a2.clone(), mk_int(3))),
      mk_times(mk_int(-9), times(vec![a3.clone(), a2.clone(), a1.clone()])),
      mk_times(mk_int(27), mk_times(pow(a3.clone(), mk_int(2)), a0.clone())),
    ]),
    pow(mk_times(mk_int(27), pow(a3.clone(), mk_int(3))), mk_int(-1)),
  );

  // Cardano: discriminant D = -(4p^3 + 27q^2)
  // Using cube root of unity: omega = (-1 + I*Sqrt[3])/2
  // The three roots of t^3 + pt + q = 0 are:
  // t_k = omega^k * cbrt(-q/2 + sqrt(q^2/4 + p^3/27))
  //      + omega^(-k) * cbrt(-q/2 - sqrt(q^2/4 + p^3/27))
  // for k = 0, 1, 2

  let omega = mk_times(
    mk_ratio(1, 2),
    mk_plus(vec![
      mk_int(-1),
      mk_times(id_expr("I"), pow(mk_int(3), mk_ratio(1, 2))),
    ]),
  );

  let inner = mk_plus(vec![
    mk_times(mk_ratio(1, 4), pow(q.clone(), mk_int(2))),
    mk_times(mk_ratio(1, 27), pow(p.clone(), mk_int(3))),
  ]);
  let sqrt_inner = pow(inner, mk_ratio(1, 2));

  let c_plus = pow(
    mk_plus(vec![
      mk_times(mk_ratio(-1, 2), q.clone()),
      sqrt_inner.clone(),
    ]),
    mk_ratio(1, 3),
  );
  let c_minus = pow(
    mk_plus(vec![
      mk_times(mk_ratio(-1, 2), q),
      mk_times(mk_int(-1), sqrt_inner),
    ]),
    mk_ratio(1, 3),
  );

  let mut roots = Vec::new();
  for k in 0..3 {
    let omega_k = if k == 0 {
      mk_int(1)
    } else {
      pow(omega.clone(), mk_int(k))
    };
    let omega_neg_k = if k == 0 {
      mk_int(1)
    } else {
      pow(omega.clone(), mk_int(-k))
    };

    let t = mk_plus(vec![
      mk_times(omega_k, c_plus.clone()),
      mk_times(omega_neg_k, c_minus.clone()),
    ]);

    let root = mk_plus(vec![t, shift.clone()]);
    roots.push(root);
  }

  roots
}

/// Solve pure nth degree: a_n * x^n + a_0 = 0 → x = (-a_0/a_n)^(1/n) * omega^k
fn solve_pure_nth(
  leading: &Expr,
  constant: &Expr,
  n: i128,
) -> std::vec::Vec<Expr> {
  // x^n = -a0/an
  let base = mk_times(
    mk_times(mk_int(-1), constant.clone()),
    pow(leading.clone(), mk_int(-1)),
  );

  // Over a rational number the roots are its real root times powers of -1:
  // `-(-2)^(1/3)`, `(-1)^(2/3) 2^(1/3)`.
  if let Ok(value) = crate::evaluator::evaluate_expr_to_expr(&base)
    && let Some((numerator, denominator)) =
      crate::functions::math_ast::expr_to_rational(&value)
    && numerator != 0
    && (n != 3 || numerator.abs() != denominator)
  {
    let negative = numerator < 0;
    let unit = numerator.abs() == denominator;
    // An even root of a negative number is kept as it is written.
    let keeps_sign = negative && n % 2 == 0 && !unit;
    let magnitude = if keeps_sign {
      mk_ratio(numerator, denominator)
    } else {
      mk_ratio(numerator.abs(), denominator)
    };
    let root = pow(magnitude, mk_ratio(1, n));
    return (0..n)
      .map(|k| {
        // The angle in units of `Pi/n`, from `1 - n` to `n`.
        let angle = 2 * k + i128::from(negative && !keeps_sign);
        let angle = if angle > n { angle - 2 * n } else { angle };
        let (sign, angle) = if angle < 0 {
          (-1, angle + n)
        } else {
          (1, angle)
        };
        times(vec![
          mk_int(sign),
          pow(mk_int(-1), mk_ratio(angle, n)),
          root.clone(),
        ])
      })
      .collect();
  }

  let root_base = pow(base, mk_ratio(1, n));

  // Build explicit roots of unity omega_k = exp(2*pi*i*k/n)
  let i_val = id_expr("I");
  let sqrt3 = pow(mk_int(3), mk_ratio(1, 2));

  let mut roots = Vec::new();
  for k in 0..n {
    let omega_k = nth_root_of_unity(k, n, &i_val, &sqrt3);
    if let Some(omega) = omega_k {
      roots.push(mk_times(omega, root_base.clone()));
    } else {
      roots.push(root_base.clone());
    }
  }

  roots
}

/// Compute the k-th n-th root of unity as an exact expression.
/// Returns None for k=0 (which is 1), Some(expr) otherwise.
fn nth_root_of_unity(
  k: i128,
  n: i128,
  i_val: &Expr,
  _sqrt3: &Expr,
) -> Option<Expr> {
  if k == 0 {
    return None; // 1, just use root_base directly
  }

  // Simplify common cases for exact representation
  // exp(2*pi*i*k/n)
  let (num, den) = simplify_fraction(2 * k, n);

  // cos(num*pi/den) + i*sin(num*pi/den)
  // Common exact values:
  {
    // General case: use cos + i*sin form which Wolfram can simplify
    let angle = if den == 1 {
      mk_times(mk_int(num), id_expr("Pi"))
    } else {
      mk_times(mk_ratio(num, den), id_expr("Pi"))
    };
    Some(mk_plus(vec![
      call1("Cos", angle.clone()),
      mk_times(i_val.clone(), call1("Sin", angle)),
    ]))
  }
}

/// Simplify a fraction n/d to lowest terms.
fn simplify_fraction(mut n: i128, mut d: i128) -> (i128, i128) {
  if d < 0 {
    n = -n;
    d = -d;
  }
  let g = gcd_i128(n, d);
  (n / g, d / g)
}

/// Solve quartic using Ferrari's method.
/// For now, only handle pure quartic: a4*x^4 + a0 = 0
fn solve_quartic(coeffs: &[Expr]) -> Option<Vec<Expr>> {
  let a4 = &coeffs[4];
  let a3 = &coeffs[3];
  let a2 = &coeffs[2];
  let a1 = &coeffs[1];
  let a0 = &coeffs[0];

  let a3_str = expr_to_string(a3);
  let a2_str = expr_to_string(a2);
  let a1_str = expr_to_string(a1);

  // Pure quartic: a4*x^4 + a0 = 0
  if a3_str == "0" && a2_str == "0" && a1_str == "0" {
    return Some(solve_pure_nth(a4, a0, 4));
  }

  // Biquadratic: the square roots of both solutions for x^2.
  if a3_str == "0" && a1_str == "0" {
    return Some(
      solve_quadratic(&[a0.clone(), a2.clone(), a4.clone()])
        .into_iter()
        .flat_map(|square| {
          let square = call1("Together", call1("Expand", square));
          let root = pow(square, mk_ratio(1, 2));
          [times(vec![mk_int(-1), root.clone()]), root]
        })
        .collect(),
    );
  }

  // General quartic is very complex; return None for now
  None
}
