//! TrigFactor[expr] — single-step trigonometric factoring for the
//! same-argument families, in wolframscript's printed forms:
//! Sin[u] + Cos[u] -> Sqrt[2]*Sin[u + Pi/4], 1 +- Cos[u] -> half-angle
//! squares, Sin/Cos double angles, and the Sin^2 - Cos^2 products.
//! Each Sin[v +- Pi/4] factor follows Wolfram's canonical term order:
//! v leads when its first symbol sorts before "Pi" (case-insensitive),
//! otherwise Pi/4 leads and a negative leading term pulls -1 out of
//! the (odd) sine. Anything else passes through unchanged, as
//! wolframscript does for already-factored or non-trig input.

#[allow(unused_imports)]
use super::*;

pub fn trig_factor_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let [sum] = args else {
    return Ok(unevaluated("TrigFactor", args));
  };
  if let Some(product) = over_named_angles(sum) {
    return Ok(product);
  }
  if let Some(product) = one_and_odd_sine(sum) {
    return Ok(product);
  }
  let factored =
    crate::evaluator::evaluate_expr_to_expr(&trig_factor_once(args)?)?;
  // The half of a multiple angle may be one itself: `1 - Cos[3 a]` is
  // `2*Sin[3 a/2]^2`, a product of functions of `a` and `a/2`.
  if crate::functions::polynomial_ast::collect_additive_terms(sum).len() == 2
    && crate::functions::polynomial_ast::collect_additive_terms(&factored).len()
      == 1
    && let Some(product) = factor_multiple_angles(&factored)
  {
    return Ok(product);
  }
  // A sum without factors has its products and powers of sines and cosines
  // as multiple angles, over a common denominator.
  if crate::functions::polynomial_ast::collect_additive_terms(&factored).len()
    > 1
    && !["Tan", "Cot", "Sec", "Csc", "Tanh", "Coth", "Sech", "Csch"]
      .iter()
      .any(|h| crate::functions::dsolve_tools::mentions_head(&factored, h))
  {
    let evaluate = crate::evaluator::evaluate_function_call_ast;
    let reduced = evaluate("TrigReduce", std::slice::from_ref(sum))?;
    if !crate::evaluator::expr_equal(&reduced, sum) {
      return evaluate("Factor", &[reduced]);
    }
  }
  Ok(factored)
}

/// `TrigFactor` with a symbol for every function or power in the angles, which
/// are as good as symbols: `Sin[x^2] + Sin[f[y]]`.
fn over_named_angles(e: &Expr) -> Option<Expr> {
  const HEADS: [&str; 12] = [
    "Sin", "Cos", "Tan", "Cot", "Sec", "Csc", "Sinh", "Cosh", "Tanh", "Coth",
    "Sech", "Csch",
  ];
  fn collect(e: &Expr, inside: bool, found: &mut Vec<Expr>) {
    let circular = matches!(e, Expr::FunctionCall { name, .. }
      if HEADS.contains(&name.as_str()));
    if !inside {
      for child in crate::syntax::expr_children(e) {
        collect(child, circular, found);
      }
      return;
    }
    for term in crate::functions::polynomial_ast::collect_additive_terms(e) {
      let symbolic: Vec<Expr> =
        crate::functions::polynomial_ast::collect_multiplicative_factors(&term)
          .into_iter()
          .filter(|f| !crate::functions::predicate_ast::is_numeric_q(f))
          .collect();
      // (A multiple of a sum has the symbols of the sum.)
      if let [] | [Expr::Identifier(_)] = &symbolic[..] {
        continue;
      }
      if let [sum] = &symbolic[..]
        && crate::functions::polynomial_ast::collect_additive_terms(sum).len()
          > 1
      {
        continue;
      }
      let Some(unit) = eval(&times(symbolic)) else {
        continue;
      };
      if !found.iter().any(|u| crate::evaluator::expr_equal(u, &unit)) {
        found.push(unit);
      }
    }
  }
  let mut units = Vec::new();
  collect(e, false, &mut units);
  if units.is_empty() {
    return None;
  }
  let names: Vec<String> =
    (0..units.len()).map(|i| format!("trig$Unit{i}")).collect();
  let named = eval(&units.iter().zip(&names).fold(
    e.clone(),
    |whole, (unit, name)| {
      crate::functions::string_ast::map_expr_tree(&whole, &|part| {
        let Expr::FunctionCall { name: head, args } = part else {
          return None;
        };
        if !HEADS.contains(&head.as_str()) || args.len() != 1 {
          return None;
        }
        let angle = plus(
          crate::functions::polynomial_ast::collect_additive_terms(&args[0])
            .into_iter()
            .map(|term| {
              let (numbers, symbolic): (Vec<Expr>, Vec<Expr>) =
                crate::functions::polynomial_ast::collect_multiplicative_factors(
                  &term,
                )
                .into_iter()
                .partition(crate::functions::predicate_ast::is_numeric_q);
              if !symbolic.is_empty()
                && eval(&times(symbolic))
                  .is_some_and(|u| crate::evaluator::expr_equal(&u, unit))
              {
                times(
                  numbers
                    .into_iter()
                    .chain(std::iter::once(id_expr(name)))
                    .collect(),
                )
              } else {
                term
              }
            })
            .collect(),
        );
        Some(call1(head, angle))
      })
    },
  ))?;
  let factored = trig_factor_ast(&[named]).ok()?;
  eval(
    &names
      .iter()
      .zip(&units)
      .fold(factored, |whole, (name, unit)| {
        crate::syntax::substitute_variable(&whole, name, unit)
      }),
  )
}

/// `k ± k Sin[n u]` with an odd `n` is `k ± k Cos[n v]` at `u = v + Pi/2`.
fn one_and_odd_sine(sum: &Expr) -> Option<Expr> {
  use crate::functions::math_ast::expr_to_rational;
  let terms = crate::functions::polynomial_ast::collect_additive_terms(sum);
  let [first, second] = terms.as_slice() else {
    return None;
  };
  let (constant, wave) = if expr_to_rational(first).is_some() {
    (first, second)
  } else {
    (second, first)
  };
  let (k, _) = expr_to_rational(constant)?;
  let factors =
    crate::functions::polynomial_ast::collect_multiplicative_factors(wave);
  let (sines, numbers): (Vec<_>, Vec<_>) = factors
    .into_iter()
    .partition(|f| expr_to_rational(f).is_none());
  let [Expr::FunctionCall { name, args }] = sines.as_slice() else {
    return None;
  };
  let [angle] = &args[..] else {
    return None;
  };
  if name != "Sin" || k == 0 {
    return None;
  }
  let ratio = eval(&div2(times(numbers), constant.clone()))?;
  let Expr::Integer(sign @ (1 | -1)) = ratio else {
    return None;
  };
  let mut n = None;
  let mut unit = Vec::new();
  for factor in
    crate::functions::polynomial_ast::collect_multiplicative_factors(angle)
  {
    match expr_to_rational(&factor) {
      Some((top, 1)) if top >= 3 && n.is_none() => {
        let twos = 1 << top.trailing_zeros();
        n = Some(top / twos);
        unit.push(Expr::Integer(twos));
      }
      Some(_) => return None,
      None => unit.push(factor),
    }
  }
  let n = n.filter(|n| *n > 1)?;
  let unit = eval(&times(unit))?;
  // Sin[n v + n Pi/2] is Cos[n v] or -Cos[n v].
  let sign = if n % 4 == 1 { sign } else { -sign };
  let shifted = "trig$Shifted";
  let cosine = call1("Cos", times2(Expr::Integer(n), id_expr(shifted)));
  let even = eval(&times2(
    constant.clone(),
    plus2(Expr::Integer(1), times2(Expr::Integer(sign), cosine)),
  ))?;
  let product = trig_factor_ast(&[eval(&call1("Expand", even))?]).ok()?;
  let back = minus2(unit, div2(const_expr("Pi"), Expr::Integer(2)));
  let factors =
    crate::functions::polynomial_ast::collect_multiplicative_factors(&product)
      .into_iter()
      .map(|factor| {
        // (Cos[v/2] is the sine of v/2 + Pi/2.)
        let power = crate::functions::symbolic_sums::as_power(&factor);
        let factor = match &power {
          Some((Expr::FunctionCall { name, args }, exponent))
            if name == "Cos" =>
          {
            pow(
              call1(
                "Sin",
                plus2(
                  args[0].clone(),
                  div2(const_expr("Pi"), Expr::Integer(2)),
                ),
              ),
              exponent.clone(),
            )
          }
          _ => factor,
        };
        let factor =
          crate::syntax::substitute_variable(&factor, shifted, &back);
        let Some((base, exponent)) =
          crate::functions::symbolic_sums::as_power(&factor)
        else {
          return Some(factor);
        };
        let base = eval(&with_expanded_angles(&base))?;
        // (Every factor is a square.)
        let base =
          if crate::functions::polynomial_ast::collect_additive_terms(&base)
            .len()
            > 1
            && negative_last_wave(&base)
          {
            eval(&call1("Expand", neg(base)))?
          } else {
            base
          };
        Some(pow(base, exponent))
      })
      .collect::<Option<Vec<_>>>()?;
  eval(&times(factors))
}

/// Whether the term of the highest angle in `sum` is negative.
fn negative_last_wave(sum: &Expr) -> bool {
  let multiple = |term: &Expr| {
    crate::functions::polynomial_ast::collect_multiplicative_factors(term)
      .iter()
      .find_map(|f| match f {
        Expr::FunctionCall { name, args }
          if matches!(name.as_str(), "Sin" | "Cos") && args.len() == 1 =>
        {
          Some(
            crate::functions::polynomial_ast::collect_multiplicative_factors(
              &args[0],
            )
            .iter()
            .find_map(crate::functions::math_ast::expr_to_rational)
            .map_or(1.0, |(top, bottom)| top as f64 / bottom as f64),
          )
        }
        _ => None,
      })
      .unwrap_or(0.0)
  };
  crate::functions::polynomial_ast::collect_additive_terms(sum)
    .iter()
    .max_by(|a, b| multiple(a).total_cmp(&multiple(b)))
    .is_some_and(|t| {
      crate::functions::math_ast::negate_if_negative(t).is_some()
    })
}

/// `e` with the arguments of its circular functions expanded.
fn with_expanded_angles(e: &Expr) -> Expr {
  match e {
    Expr::FunctionCall { name, args }
      if matches!(name.as_str(), "Sin" | "Cos") && args.len() == 1 =>
    {
      call1(name, call1("Expand", args[0].clone()))
    }
    _ => crate::syntax::map_children(e, &with_expanded_angles),
  }
}

fn trig_factor_once(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if let Some(product) = factor_multiple_angles(&args[0]) {
    return Ok(product);
  }
  if let Some(powers) =
    crate::functions::math_ast::trig_powers::trig_sum_as_powers(&args[0], false)
  {
    return Ok(powers);
  }
  // With complex coefficients, the factors of the polynomial in the
  // functions.
  if crate::functions::polynomial_ast::gaussian_factor::has_complex_number(
    &args[0],
  ) && let Ok(factored) =
    crate::evaluator::evaluate_function_call_ast("Factor", args)
    && !matches!(&factored, Expr::FunctionCall { name, .. } if name == "Plus")
  {
    return Ok(factored);
  }
  if let Some(product) = factor_squares(&args[0]) {
    return Ok(product);
  }
  if let Some(simpler) = combine_squares(&args[0]) {
    return trig_factor_ast(&[simpler]);
  }
  if let Some((content, rest)) = numeric_content(&args[0])
    && let Some(factored) = factor(&rest)
    && let Some(product) = eval(&times(vec![content, factored]))
  {
    return Ok(product);
  }
  if let Some(factored) = factor(&args[0]) {
    return Ok(factored);
  }
  if let Some(factored) = factor_reciprocal(&args[0]) {
    return Ok(factored);
  }
  if let Some(linear) = linear_squares(&args[0]) {
    return Ok(linear);
  }
  // A sum without circular functions is an ordinary polynomial.
  if crate::functions::polynomial_ast::collect_additive_terms(&args[0]).len()
    > 1
    && !holds_circular(&args[0])
  {
    return crate::evaluator::evaluate_function_call_ast("Factor", args);
  }
  Ok(args[0].clone())
}

/// Products of functions of multiple angles by functions of the angle
/// itself: `Sin[3 x]` is `(1 + 2*Cos[2*x])*Sin[x]`. `None` when there is no
/// such angle.
fn factor_multiple_angles(e: &Expr) -> Option<Expr> {
  let mut changed = false;
  let mut factors = Vec::new();
  let all = crate::functions::polynomial_ast::collect_multiplicative_factors(e);
  let several = all.len() > 1;
  for factor in all {
    let (base, exponent) = crate::functions::symbolic_sums::as_power(&factor)
      .unwrap_or((factor.clone(), Expr::Integer(1)));
    if let Some(product) = multiple_angle(&base) {
      changed = true;
      factors.extend(
        product
          .into_iter()
          .map(|(f, n)| pow(f, times2(Expr::Integer(n), exponent.clone()))),
      );
    } else if several
      && crate::functions::polynomial_ast::collect_additive_terms(&factor).len()
        > 1
    {
      factors.push(trig_factor_ast(&[factor]).ok()?);
    } else {
      factors.push(factor);
    }
  }
  if changed { eval(&times(factors)) } else { None }
}

/// The factors of `f[n u]`, with their powers. With `w = E^(2 I u)`,
/// `Sin[n u]/Sin[u]` is the product of the cyclotomic polynomials of the
/// divisors of `n` but 1, each over the power of `w` in its middle, and
/// `2 Cos[n u]` that of the divisors of `2 n` which do not divide `n`.
fn multiple_angle(f: &Expr) -> Option<Vec<(Expr, i128)>> {
  let Expr::FunctionCall { name, args } = f else {
    return None;
  };
  let [angle] = &args[..] else {
    return None;
  };
  let (circular, hyperbolic) = match name.strip_suffix('h') {
    Some(short) => (short, true),
    None => (name.as_str(), false),
  };
  let (sine, cosine) = match circular {
    "Sin" => (1, 0),
    "Cos" => (0, 1),
    "Tan" => (1, -1),
    "Cot" => (-1, 1),
    "Sec" => (0, -1),
    "Csc" => (-1, 0),
    _ => return None,
  };
  let number = crate::functions::math_ast::expr_to_rational(angle).is_some();
  // (Hyperbolic functions of numbers are exponentials.)
  if number && hyperbolic {
    return None;
  }
  let mut n = 0;
  for term in crate::functions::polynomial_ast::collect_additive_terms(angle) {
    let coefficient = eval(&times(
      crate::functions::polynomial_ast::collect_multiplicative_factors(&term)
        .into_iter()
        .filter(|f| crate::functions::math_ast::expr_to_rational(f).is_some())
        .collect(),
    ))?;
    let (top, _) = crate::functions::math_ast::expr_to_rational(&coefficient)?;
    n = crate::functions::gcd_i128(n, top).abs();
  }
  if !(2..=200).contains(&n) {
    return None;
  }
  let unit = eval(&call1("Expand", div2(angle.clone(), Expr::Integer(n))))?;
  let head = |short: &str| {
    if hyperbolic {
      format!("{short}h")
    } else {
      short.to_string()
    }
  };
  let wave = |short: &str, k: i128| {
    let angle = times2(Expr::Integer(k), unit.clone());
    // (`2*(a/2 + b/2)` is `a + b`.)
    call1(
      &head(short),
      eval(&call1("Expand", angle.clone())).unwrap_or(angle),
    )
  };
  let mut factors = Vec::new();
  if sine != 0 {
    factors.push((wave("Sin", 1), sine));
    for d in (2..=n).filter(|d| n % d == 0) {
      cyclotomic_wave(d, &wave, number, hyperbolic, sine, &mut factors)?;
    }
  }
  if cosine != 0 {
    factors.push((Expr::Integer(2), -cosine));
    for d in (2..=2 * n).filter(|d| 2 * n % d == 0 && n % d != 0) {
      cyclotomic_wave(d, &wave, number, hyperbolic, cosine, &mut factors)?;
    }
  }
  Some(factors)
}

/// The cyclotomic polynomial of `d` at `E^(2 I u)` over the power in its
/// middle, as factors in `wave(f, k) = f[k u]`.
fn cyclotomic_wave(
  d: i128,
  wave: &impl Fn(&str, i128) -> Expr,
  number: bool,
  hyperbolic: bool,
  power: i128,
  factors: &mut Vec<(Expr, i128)>,
) -> Option<()> {
  if d == 2 {
    factors.push((Expr::Integer(2), power));
    factors.push((wave("Cos", 1), power));
    return Some(());
  }
  // Those of multiples of 4 have two factors over the Gaussian integers.
  let gaussian = d % 4 == 0;
  let twos = d.trailing_zeros();
  let (order, scale) = if gaussian {
    (d >> twos, 1 << (twos - 2))
  } else {
    (d, 1)
  };
  let imaginary = |sign: i128, e: Expr| {
    if hyperbolic {
      times(vec![Expr::Integer(sign), id_expr("I"), e])
    } else {
      times2(Expr::Integer(sign), e)
    }
  };
  if order == 1 {
    factors.push((
      Expr::Integer(if number || hyperbolic { 2 } else { 4 }),
      power,
    ));
    for sign in [-1, 1] {
      let factor = if number || hyperbolic {
        plus2(wave("Cos", scale), imaginary(sign, wave("Sin", scale)))
      } else {
        let Expr::FunctionCall { ref args, .. } = wave("Sin", scale) else {
          return None;
        };
        call1(
          "Sin",
          plus2(
            div2(const_expr("Pi"), Expr::Integer(4)),
            times2(Expr::Integer(sign), args[0].clone()),
          ),
        )
      };
      factors.push((factor, power));
    }
    return Some(());
  }
  let variable = id_expr("wave$Factor");
  let Expr::List(ref coefficients) = eval(&call(
    "CoefficientList",
    vec![
      call("Cyclotomic", vec![Expr::Integer(order), variable.clone()]),
      variable,
    ],
  ))?
  else {
    return None;
  };
  let middle = coefficients.len() / 2;
  // `c[k] (w^k + w^-k)`, with `w` turned a quarter for the two factors.
  for turn in if gaussian { &[-1, 1][..] } else { &[0][..] } {
    let mut terms = vec![coefficients[middle].clone()];
    let (mut positive, mut on_sine) = (true, false);
    for k in 1..=middle {
      let Expr::Integer(c) = coefficients[middle + k] else {
        return None;
      };
      let quarter = (turn * k as i128).rem_euclid(4);
      let sign = if matches!(quarter, 1 | 2) { -1 } else { 1 };
      let at = 2 * scale * k as i128;
      positive = c * sign > 0;
      on_sine = quarter % 2 != 0;
      terms.push(if quarter % 2 == 0 {
        times2(Expr::Integer(2 * c * sign), wave("Cos", at))
      } else {
        imaginary(2 * c * sign, wave("Sin", at))
      });
    }
    let sum = plus(terms);
    if hyperbolic && on_sine {
      // `1 - 2 I Sinh[2 u]` is `-I (I + 2 Sinh[2 u])`.
      let unit = imaginary(if positive { 1 } else { -1 }, Expr::Integer(1));
      let sum = call1("Expand", times2(neg(unit.clone()), sum));
      factors.push((unit, power));
      factors.push((sum, power));
    } else if gaussian && !positive {
      factors.push((Expr::Integer(-1), power));
      factors.push((neg(sum), power));
    } else {
      factors.push((sum, power));
    }
  }
  Some(())
}

/// Whether `e` holds a circular or hyperbolic function of one argument.
fn holds_circular(e: &Expr) -> bool {
  matches!(e, Expr::FunctionCall { name, args }
  if args.len() == 1
    && matches!(
      name.as_str(),
      "Sin" | "Cos" | "Tan" | "Cot" | "Sec" | "Csc" | "Sinh" | "Cosh"
        | "Tanh" | "Coth" | "Sech" | "Csch"
    ))
    || crate::syntax::expr_children(e)
      .into_iter()
      .any(holds_circular)
}

/// A quotient of circular functions of an even multiple by its factored parts:
/// `Csc[2 t]` is `(Csc[t] Sec[t])/2`, and so for its powers.
fn factor_reciprocal(e: &Expr) -> Option<Expr> {
  if let Some((base, exponent)) = crate::functions::symbolic_sums::as_power(e)
    && matches!(&exponent, Expr::Integer(n) if *n != 1)
  {
    let base = factor_reciprocal(&base)?;
    return eval(&pow2(base, exponent));
  }
  let Expr::FunctionCall { name, args } = e else {
    return None;
  };
  let [u] = &args[..] else {
    return None;
  };
  let (above, below) = match name.as_str() {
    "Csc" => (None, "Sin"),
    "Sec" => (None, "Cos"),
    "Csch" => (None, "Sinh"),
    "Tan" => (Some("Sin"), "Cos"),
    "Cot" => (Some("Cos"), "Sin"),
    _ => return None,
  };
  let denominator = factor(&call1(below, u.clone()))?;
  let mut parts = vec![pow2(denominator, Expr::Integer(-1))];
  if let Some(above) = above {
    parts.push(factor(&call1(above, u.clone()))?);
  }
  eval(&times(parts))
}

/// The sum or difference of two squares of circular or hyperbolic functions
/// of independent arguments as a product: `Sin[x]^2 - Sin[y]^2` is
/// `Sin[x - y] Sin[x + y]`.
fn factor_squares(sum: &Expr) -> Option<Expr> {
  use crate::functions::polynomial_ast::{
    collect_additive_terms, collect_multiplicative_factors,
  };
  let terms = collect_additive_terms(sum);
  let [first, second] = &terms[..] else {
    return None;
  };
  // The coefficient, the head and the argument of a term.
  let split = |term: &Expr| -> Option<(Expr, String, Expr)> {
    let mut coefficient = collect_multiplicative_factors(term);
    let i = coefficient.iter().position(|f| {
      crate::functions::symbolic_sums::as_power(f).is_some_and(|(base, e)| {
        matches!(e, Expr::Integer(2))
          && matches!(&base, Expr::FunctionCall { name, args }
            if args.len() == 1
              && matches!(name.as_str(), "Sin" | "Cos" | "Sinh" | "Cosh"))
      })
    })?;
    let square = coefficient.remove(i);
    let (Expr::FunctionCall { name, args }, _) =
      &crate::functions::symbolic_sums::as_power(&square)?
    else {
      return None;
    };
    let coefficient = eval(&times(coefficient))?;
    Some((coefficient, name.clone(), args[0].clone()))
  };
  let (mut a, mut b) = (split(first)?, split(second)?);
  let names = |e: &Expr| {
    let mut found = std::collections::HashSet::new();
    crate::functions::polynomial_ast::collect_variables(e, &mut found);
    found
  };
  if !names(&a.2).is_disjoint(&names(&b.2)) {
    return None;
  }
  if crate::functions::list_helpers_ast::canonical_cmp(&a.2, &b.2).is_gt() {
    std::mem::swap(&mut a, &mut b);
  }
  // `c` times the first square plus `c` or `-c` times the second.
  let same = crate::evaluator::expr_equal(&a.0, &b.0);
  let opposite = crate::evaluator::expr_equal(&a.0, &eval(&neg1(b.0.clone()))?);
  let (head, sign) = match (a.1.as_str(), b.1.as_str()) {
    ("Sin", "Sin") if opposite => ("Sin", 1),
    ("Cos", "Cos") if opposite => ("Sin", -1),
    ("Cos", "Sin") if opposite => ("Cos", 1),
    ("Sin", "Cos") if opposite => ("Cos", -1),
    ("Sinh", "Sinh") | ("Cosh", "Cosh") if opposite => ("Sinh", 1),
    ("Sinh", "Cosh") | ("Cosh", "Sinh") if same => ("Cosh", 1),
    _ => return None,
  };
  eval(&times(vec![
    Expr::Integer(sign),
    a.0,
    call1(head, plus(vec![a.2.clone(), neg1(b.2.clone())])),
    call1(head, plus(vec![a.2, b.2])),
  ]))
}

fn eval(e: &Expr) -> Option<Expr> {
  crate::evaluator::evaluate_expr_to_expr(e).ok()
}

/// The common factor of the coefficients of two or more terms, a number or
/// what all terms share, and the rest. `None` when that is ±1.
fn numeric_content(sum: &Expr) -> Option<(Expr, Expr)> {
  use crate::functions::polynomial_ast::{
    collect_additive_terms, collect_multiplicative_factors,
  };
  let terms = collect_additive_terms(sum);
  if terms.len() < 2 || !holds_circular(sum) {
    return None;
  }
  let first = collect_multiplicative_factors(terms.last()?);
  let content =
    times(first.into_iter().filter(|f| !holds_circular(f)).collect());
  let content = eval(&content)?;
  if matches!(content, Expr::Integer(1 | -1)) {
    return None;
  }
  let rest = eval(&plus(
    terms
      .iter()
      .map(|t| div2(t.clone(), content.clone()))
      .collect(),
  ))?;
  // (Only when it divides them all.)
  crate::functions::polynomial_ast::collect_additive_terms(&rest)
    .iter()
    .all(|t| {
      collect_multiplicative_factors(t)
        .iter()
        .all(|f| holds_circular(f) || matches!(f, Expr::Integer(1 | -1)))
    })
    .then_some((content, rest))
}

/// `a f[u]^2 + b g[u]^2` and `c + a f[u]^2` by `Sin[u]^2 + Cos[u]^2 == 1`
/// and the like for the other functions. `None` when nothing combines.
fn combine_squares(sum: &Expr) -> Option<Expr> {
  use crate::functions::polynomial_ast::{
    collect_additive_terms, collect_multiplicative_factors,
  };
  let terms = collect_additive_terms(sum);
  if terms.len() < 2 {
    return None;
  }
  let split = |term: &Expr| -> Option<(Expr, String, Expr)> {
    let mut factors = collect_multiplicative_factors(term);
    let i = factors.iter().position(|f| {
      crate::functions::symbolic_sums::as_power(f).is_some_and(|(base, e)| {
        matches!(e, Expr::Integer(2)) && holds_circular(&base)
      })
    })?;
    let square = factors.remove(i);
    let (Expr::FunctionCall { name, args }, _) =
      &crate::functions::symbolic_sums::as_power(&square)?
    else {
      return None;
    };
    if factors.iter().any(holds_circular) || args.len() != 1 {
      return None;
    }
    Some((eval(&times(factors))?, name.clone(), args[0].clone()))
  };
  let squares: Vec<Option<(Expr, String, Expr)>> =
    terms.iter().map(split).collect();
  let equal = crate::evaluator::expr_equal;
  let negated =
    |a: &Expr, b: &Expr| eval(&neg1(b.clone())).is_some_and(|b| equal(a, &b));
  let without = |skip: &[usize], extra: Expr| {
    let mut rest: Vec<Expr> = terms
      .iter()
      .enumerate()
      .filter(|(i, _)| !skip.contains(i))
      .map(|(_, t)| t.clone())
      .collect();
    rest.push(extra);
    eval(&plus(rest))
  };
  for (i, first) in squares.iter().enumerate() {
    let Some((a, f, u)) = first else { continue };
    for (j, second) in squares.iter().enumerate() {
      let Some((b, g, v)) = second else { continue };
      if i == j || !equal(u, v) {
        continue;
      }
      let one = match (f.as_str(), g.as_str()) {
        ("Sin", "Cos") => equal(a, b),
        ("Cosh", "Sinh")
        | ("Sec", "Tan")
        | ("Csc", "Cot")
        | ("Coth", "Csch") => negated(a, b),
        ("Sech", "Tanh") => equal(a, b),
        _ => false,
      };
      if one {
        return without(&[i, j], a.clone());
      }
    }
    // `c - c Sin[u]^2` is `c Cos[u]^2`.
    let other = match f.as_str() {
      "Sin" => "Cos",
      "Cos" => "Sin",
      _ => continue,
    };
    if let Some(at) = terms.iter().position(|t| negated(t, a)) {
      return if terms.len() == 2 {
        // (Nothing is left to combine.)
        None
      } else {
        without(
          &[i, at],
          times(vec![
            terms[at].clone(),
            pow2(call1(other, u.clone()), Expr::Integer(2)),
          ]),
        )
      };
    }
  }
  None
}

/// What two squares or a number and a square come to: `2 - 2 Sin[x]^2` is
/// `2 Cos[x]^2`, `2 Sin[x]^2 + 3 Cos[x]^2` is `(5 + Cos[2 x])/2`.
fn linear_squares(sum: &Expr) -> Option<Expr> {
  use crate::functions::polynomial_ast::{
    collect_additive_terms, collect_multiplicative_factors,
  };
  let number = crate::functions::predicate_ast::is_numeric_q;
  let terms = collect_additive_terms(sum);
  let mut twice = Vec::new();
  let mut squares = 0;
  for term in &terms {
    if number(term) {
      twice.push(times2(Expr::Integer(2), term.clone()));
      continue;
    }
    let mut factors = collect_multiplicative_factors(term);
    let i = factors.iter().position(|f| {
      crate::functions::symbolic_sums::as_power(f).is_some_and(|(base, e)| {
        matches!(e, Expr::Integer(2))
          && matches!(&base, Expr::FunctionCall { name, args }
            if args.len() == 1 && matches!(name.as_str(), "Sin" | "Cos"))
      })
    })?;
    let square = factors.remove(i);
    if !factors.iter().all(number) {
      return None;
    }
    let (Expr::FunctionCall { name, args }, _) =
      &crate::functions::symbolic_sums::as_power(&square)?
    else {
      return None;
    };
    squares += 1;
    let sign = if name == "Sin" { -1 } else { 1 };
    let coefficient = times(factors);
    twice.push(coefficient.clone());
    twice.push(times(vec![
      Expr::Integer(sign),
      coefficient,
      call1("Cos", times2(Expr::Integer(2), args[0].clone())),
    ]));
  }
  if let [c, s] = &terms[..]
    && squares == 1
  {
    // `c - c Sin[u]^2`
    let (c, s) = if number(c) { (c, s) } else { (s, c) };
    let ratio = eval(&div2(s.clone(), c.clone()))?;
    let factors = collect_multiplicative_factors(&ratio);
    if let [Expr::Integer(-1), square] = &factors[..]
      && let (Expr::FunctionCall { name, args }, _) =
        &crate::functions::symbolic_sums::as_power(square)?
    {
      let other = if name == "Sin" { "Cos" } else { "Sin" };
      return eval(&times2(
        c.clone(),
        pow2(call1(other, args[0].clone()), Expr::Integer(2)),
      ));
    }
    return None;
  }
  if squares < 2 {
    return None;
  }
  eval(&div2(plus(twice), Expr::Integer(2)))
}

fn div(a: Expr, b: i128) -> Expr {
  div2(a, Expr::Integer(b))
}

/// Half-angle term `e/2`, printed as `e/2` (Wolfram's distributed form,
/// not the collapsed `(...)/2`).
fn half(e: &Expr) -> Expr {
  // An even coefficient is halved: `2*a` for `4*a`.
  let factors =
    crate::functions::polynomial_ast::collect_multiplicative_factors(e);
  if let [Expr::Integer(k), rest @ ..] = &factors[..]
    && k % 2 == 0
    && !rest.is_empty()
  {
    let mut all = rest.to_vec();
    if *k != 2 {
      all.insert(0, Expr::Integer(k / 2));
    }
    return if all.len() == 1 {
      all.remove(0)
    } else {
      times(all)
    };
  }
  div(e.clone(), 2)
}

/// The argument of the circular function in `wave` or `-wave`.
fn a_angle(wave: &Expr) -> &Expr {
  match negated(wave).unwrap_or(wave) {
    Expr::FunctionCall { args, .. } if args.len() == 1 => &args[0],
    other => other,
  }
}

/// `p/2 + q/2`.
fn half_sum(p: &Expr, q: &Expr) -> Expr {
  plus(vec![half(p), half(q)])
}

/// `p/2 - q/2`.
fn half_diff(p: &Expr, q: &Expr) -> Expr {
  plus(vec![half(p), neg1(half(q))])
}

fn square(e: Expr) -> Expr {
  pow2(e, Expr::Integer(2))
}

fn sqrt2() -> Expr {
  call1("Sqrt", Expr::Integer(2))
}

fn pi_quarter() -> Expr {
  div(const_expr("Pi"), 4)
}

/// First symbol of `v` in canonical term order, lowercased; decides
/// whether v sorts before Pi inside the printed sum.
fn leading_symbol(v: &Expr) -> Option<String> {
  match v {
    Expr::Identifier(s) | Expr::Constant(s) => Some(s.to_lowercase()),
    Expr::FunctionCall { name, args }
      if (name == "Plus" || name == "Times") && !args.is_empty() =>
    {
      args.iter().find_map(leading_symbol)
    }
    Expr::BinaryOp { left, right, .. } => {
      leading_symbol(left).or_else(|| leading_symbol(right))
    }
    Expr::UnaryOp { operand, .. } => leading_symbol(operand),
    _ => None,
  }
}

fn v_sorts_first(v: &Expr) -> bool {
  matches!(leading_symbol(v), Some(s) if s.as_str() < "pi")
}

/// Build the canonical Sin[v +- Pi/4] factor; returns (factor, sign)
/// where sign is -1 when -1 was pulled out of the sine.
fn sin_pm(v: &Expr, plus_quarter: bool) -> (Expr, i32) {
  if v_sorts_first(v) {
    let mut terms: Vec<Expr> = match v {
      Expr::FunctionCall { name, args } if name == "Plus" => args.to_vec(),
      _ => vec![v.clone()],
    };
    terms.push(if plus_quarter {
      pi_quarter()
    } else {
      neg1(pi_quarter())
    });
    (call1("Sin", plus(terms)), 1)
  } else if plus_quarter {
    // Sin[v + Pi/4] == Sin[Pi/4 + v]
    (call1("Sin", plus(vec![pi_quarter(), v.clone()])), 1)
  } else {
    // Sin[v - Pi/4] == -Sin[Pi/4 - v]
    (call1("Sin", plus(vec![pi_quarter(), neg1(v.clone())])), -1)
  }
}

/// Sqrt[2]*Sin[u +- Pi/4], with an overall sign applied per Wolfram's
/// pulled-out-minus print form.
fn sqrt2_sin(u: &Expr, plus_quarter: bool, sign: i32) -> Expr {
  let (factor, fsign) = sin_pm(u, plus_quarter);
  let product = times(vec![sqrt2(), factor]);
  if sign * fsign < 0 {
    neg1(product)
  } else {
    product
  }
}

/// 2*Sin[h +- Pi/4]^2 (the square absorbs any pulled-out sign).
fn two_sin_sq(h: &Expr, plus_quarter: bool) -> Expr {
  let (factor, _) = sin_pm(h, plus_quarter);
  times(vec![Expr::Integer(2), square(factor)])
}

/// sign*2*Sin[u - Pi/4]*Sin[u + Pi/4] in canonical form (the Cos[2u]
/// product family).
fn double_angle_product(u: &Expr, sign: i32) -> Expr {
  let (f1, s1) = sin_pm(u, false);
  let (f2, s2) = sin_pm(u, true);
  let coeff = sign * s1 * s2;
  times(vec![Expr::Integer(2 * coeff as i128), f1, f2])
}

/// Match Sin[u] / Cos[u] and return (is_sin, u).
fn trig_of(e: &Expr) -> Option<(bool, Expr)> {
  match e {
    Expr::FunctionCall { name, args } if args.len() == 1 => match name.as_str()
    {
      "Sin" => Some((true, args[0].clone())),
      "Cos" => Some((false, args[0].clone())),
      _ => None,
    },
    _ => None,
  }
}

/// Match Sinh[u] / Cosh[u] and return (is_sinh, u).
fn hyp_of(e: &Expr) -> Option<(bool, Expr)> {
  match e {
    Expr::FunctionCall { name, args } if args.len() == 1 => match name.as_str()
    {
      "Sinh" => Some((true, args[0].clone())),
      "Cosh" => Some((false, args[0].clone())),
      _ => None,
    },
    _ => None,
  }
}

/// Match Times[-1, inner] / UnaryMinus(inner).
fn negated(e: &Expr) -> Option<&Expr> {
  match e {
    Expr::UnaryOp {
      op: UnaryOperator::Minus,
      operand,
    } => Some(operand),
    Expr::FunctionCall { name, args }
      if name == "Times"
        && args.len() == 2
        && matches!(&args[0], Expr::Integer(-1)) =>
    {
      Some(&args[1])
    }
    _ => None,
  }
}

/// `f[x] + f[y]` with f one of Tan, Cot, Tanh, Coth, Csc, Csch, Sech, as
/// wolframscript factors it.
fn same_head_sum(a: &Expr, b: &Expr) -> Option<Expr> {
  let (
    Expr::FunctionCall { name: fa, args: xa },
    Expr::FunctionCall { name: fb, args: xb },
  ) = (a, b)
  else {
    return None;
  };
  if fa != fb || xa.len() != 1 || xb.len() != 1 || same(&xa[0], &xb[0]) {
    return None;
  }
  let template = match fa.as_str() {
    "Tan" => "Sec[fX] Sec[fY] Sin[fX + fY]",
    "Cot" => "Csc[fX] Csc[fY] Sin[fX + fY]",
    "Tanh" => "Sech[fX] Sech[fY] Sinh[fX + fY]",
    "Coth" => "Csch[fX] Csch[fY] Sinh[fX + fY]",
    "Csc" => {
      "(1/2) Cos[fX/2 - fY/2] Csc[fX/2] Csc[fY/2] Sec[fX/2] Sec[fY/2] \
       Sin[fX/2 + fY/2]"
    }
    "Csch" => {
      "(1/2) Cosh[fX/2 - fY/2] Csch[fX/2] Csch[fY/2] Sech[fX/2] Sech[fY/2] \
       Sinh[fX/2 + fY/2]"
    }
    "Sech" => {
      "(2 Cosh[fX/2 - fY/2] Cosh[fX/2 + fY/2])/((Cosh[fX/2] - I \
       Sinh[fX/2]) (Cosh[fX/2] + I Sinh[fX/2]) (Cosh[fY/2] - I Sinh[fY/2]) \
       (Cosh[fY/2] + I Sinh[fY/2]))"
    }
    _ => return None,
  };
  let parsed = crate::syntax::string_to_expr(template).ok()?;
  let rule = |v: &str, e: &Expr| Expr::Rule {
    pattern: Box::new(Expr::Identifier(v.to_string())),
    replacement: Box::new(e.clone()),
  };
  crate::evaluator::evaluate_expr_to_expr(&Expr::FunctionCall {
    name: "ReplaceAll".to_string(),
    args: vec![
      parsed,
      Expr::List(vec![rule("fX", &xa[0]), rule("fY", &xb[0])].into()),
    ]
    .into(),
  })
  .ok()
}

fn same(a: &Expr, b: &Expr) -> bool {
  expr_to_string(a) == expr_to_string(b)
}

/// `c T1 ± c T2` as `c` times the factored `T1 ± T2`, each `T` a trig call
/// or 1, and a product as the product of its factored sums.
fn factor_with_content(expr: &Expr) -> Option<Expr> {
  let eval = |e: &Expr| crate::evaluator::evaluate_expr_to_expr(e).ok();
  if let Expr::FunctionCall { name, args } = expr
    && name == "Times"
  {
    let mut changed = false;
    let parts = args
      .iter()
      .map(|a| match a {
        Expr::FunctionCall { name, .. } if name == "Plus" => factor(a)
          .inspect(|_f| {
            changed = true;
          })
          .unwrap_or_else(|| a.clone()),
        _ => a.clone(),
      })
      .collect();
    return changed.then(|| eval(&times(parts))).flatten();
  }
  let Expr::FunctionCall { name, args } = expr else {
    return None;
  };
  let ("Plus", [a, b]) = (name.as_str(), &args[..]) else {
    return None;
  };
  let split = |e: &Expr| -> (Expr, Expr) {
    let factors = collect_multiplicative_factors(e);
    match factors
      .iter()
      .position(|f| trig_of(f).is_some() || hyp_of(f).is_some())
    {
      Some(i) => {
        let mut rest = factors.clone();
        let call = rest.remove(i);
        (times(rest), call)
      }
      None => (e.clone(), Expr::Integer(1)),
    }
  };
  let (ca, ta) = split(a);
  let (cb, tb) = split(b);
  if matches!((&ta, &tb), (Expr::Integer(1), Expr::Integer(1))) {
    return None;
  }
  let content = eval(&ca)?;
  if matches!(content, Expr::Integer(1)) {
    return None;
  }
  let ratio = eval(&div2(cb, content.clone()))?;
  if !matches!(ratio, Expr::Integer(1 | -1)) {
    return None;
  }
  let normal = eval(&plus(vec![ta, times2(ratio, tb)]))?;
  eval(&times2(content, factor(&normal)?))
}

fn factor(expr: &Expr) -> Option<Expr> {
  factor_plain(expr).or_else(|| factor_with_content(expr))
}

fn factor_plain(expr: &Expr) -> Option<Expr> {
  // Double angles: Sin[2 u] and Cos[2 u]
  if let Some((is_sin, arg)) = trig_of(expr)
    && let Some(u) = halved(&arg)
  {
    return Some(if is_sin {
      // 2*Cos[u]*Sin[u]
      times(vec![
        Expr::Integer(2),
        call1("Cos", u.clone()),
        call1("Sin", u),
      ])
    } else {
      // Cos[2u] = 2*Sin[Pi/4 - u]*Sin[Pi/4 + u]
      //         = -2*Sin[u - Pi/4]*Sin[u + Pi/4]
      double_angle_product(&u, -1)
    });
  }

  // Hyperbolic double angle Sinh[2 u] = 2 Cosh[u] Sinh[u]. (Cosh[2 u] factors
  // over the complex numbers, so wolframscript uses I there; skip it.)
  if let Some((true, arg)) = hyp_of(expr)
    && let Some(u) = halved(&arg)
  {
    return Some(times(vec![
      Expr::Integer(2),
      call1("Cosh", u.clone()),
      call1("Sinh", u),
    ]));
  }

  let terms: Vec<&Expr> = match expr {
    Expr::FunctionCall { name, args } if name == "Plus" && args.len() == 2 => {
      args.iter().collect()
    }
    _ => return None,
  };
  let (a, b) = (terms[0], terms[1]);

  // f[x] + f[y] for the quotient functions: sums over a common
  // denominator, e.g. Tan[x] + Tan[y] -> Sec[x] Sec[y] Sin[x + y].
  if let Some(product) = same_head_sum(a, b) {
    return Some(product);
  }

  // 1 +- Cos[u] / 1 +- Sin[u]
  if matches!(a, Expr::Integer(1)) {
    let half = |u: &Expr| {
      halved(u).unwrap_or_else(|| match u {
        Expr::FunctionCall { name, args } if name == "Plus" => {
          plus(args.iter().map(half).collect())
        }
        _ => half(u),
      })
    };
    if let Some((is_sin, u)) = trig_of(b) {
      let h = half(&u);
      return Some(if is_sin {
        // 2*Sin[h + Pi/4]^2
        two_sin_sq(&h, true)
      } else {
        // 2*Cos[h]^2
        times(vec![Expr::Integer(2), square(call1("Cos", h))])
      });
    }
    if let Some(inner) = negated(b)
      && let Some((is_sin, u)) = trig_of(inner)
    {
      let h = half(&u);
      return Some(if is_sin {
        // 2*Sin[h - Pi/4]^2
        two_sin_sq(&h, false)
      } else {
        // 2*Sin[h]^2
        times(vec![Expr::Integer(2), square(call1("Sin", h))])
      });
    }
  }

  // Sin[u] +- Cos[u] (either Plus order, either negation)
  let classify = |e: &Expr| -> Option<(bool, bool, Expr)> {
    // (is_sin, negated, u)
    if let Some((is_sin, u)) = trig_of(e) {
      return Some((is_sin, false, u));
    }
    if let Some(inner) = negated(e)
      && let Some((is_sin, u)) = trig_of(inner)
    {
      return Some((is_sin, true, u));
    }
    None
  };
  if let (Some((sa, na, ua)), Some((sb, nb, ub))) = (classify(a), classify(b))
    && sa != sb
    && same(&ua, &ub)
  {
    let (sin_neg, cos_neg) = if sa { (na, nb) } else { (nb, na) };
    let u = ua;
    return match (sin_neg, cos_neg) {
      // Sin + Cos = Sqrt[2]*Sin[u + Pi/4]
      (false, false) => Some(sqrt2_sin(&u, true, 1)),
      // Sin - Cos = Sqrt[2]*Sin[u - Pi/4]
      (false, true) => Some(sqrt2_sin(&u, false, 1)),
      // Cos - Sin = -Sqrt[2]*Sin[u - Pi/4]
      (true, false) => Some(sqrt2_sin(&u, false, -1)),
      _ => None,
    };
  }

  // Sin[p] +- Sin[q] sum-to-product, restricted to distinct atomic
  // arguments where Wolfram yields the plain single-step factoring
  // (e.g. Sin[2 x] + Sin[4 x] factors further, so non-symbols are
  // deliberately excluded). The two factors carry different heads
  // (Cos and Sin), so Woxi's Times ordering already matches Wolfram.
  //   Sin[p] + Sin[q] = 2 Cos[p/2 - q/2] Sin[p/2 + q/2]
  //   Sin[p] - Sin[q] = 2 Cos[p/2 + q/2] Sin[p/2 - q/2]
  let atom = |e: &Expr| {
    matches!(e, Expr::Identifier(_) | Expr::Integer(_))
      || matches!(e, Expr::FunctionCall { name, .. } if name == "Rational")
  };
  // (At least one of the arguments holds a symbol; either may be a sum of
  // atoms, `x + 2`.)
  let terms_of = crate::functions::polynomial_ast::collect_additive_terms;
  let atoms = |p: &Expr, q: &Expr| {
    terms_of(p).iter().chain(&terms_of(q)).all(atom)
      && terms_of(p)
        .iter()
        .chain(&terms_of(q))
        .any(|t| matches!(t, Expr::Identifier(_)))
      && !same(p, q)
  };
  let expanded = |e: Expr| {
    if terms_of(a_angle(a)).len() + terms_of(a_angle(b)).len() > 2 {
      call1("Expand", e)
    } else {
      e
    }
  };
  let evaluated = |e: Expr| crate::evaluator::evaluate_expr_to_expr(&e).ok();
  //   Cos[p] + Cos[q] =  2 Cos[p/2 - q/2] Cos[p/2 + q/2]
  //   Cos[p] - Cos[q] = -2 Sin[p/2 - q/2] Sin[p/2 + q/2]
  if let (Some((false, na, ua)), Some((false, nb, ub))) =
    (classify(a), classify(b))
    && atoms(&ua, &ub)
  {
    let (head, sign) = if na == nb { ("Cos", 1) } else { ("Sin", -1) };
    return evaluated(times(vec![
      Expr::Integer(if na { -2 * sign } else { 2 * sign }),
      call1(head, expanded(half_diff(&ua, &ub))),
      call1(head, expanded(half_sum(&ua, &ub))),
    ]));
  }
  if let (Some((true, na, ua)), Some((true, nb, ub))) =
    (classify(a), classify(b))
    && atoms(&ua, &ub)
  {
    let hd = expanded(half_diff(&ua, &ub));
    let hs = expanded(half_sum(&ua, &ub));
    // Fold the overall sign into the leading coefficient (-2, not -(2 ...))
    // to match Wolfram's printed form.
    let cos_sin = |k: i128, c: Expr, s: Expr| {
      times(vec![Expr::Integer(k), call1("Cos", c), call1("Sin", s)])
    };
    return evaluated(match (na, nb) {
      (false, false) => cos_sin(2, hd, hs), // +Sin[p] +Sin[q]
      (false, true) => cos_sin(2, hs, hd),  // +Sin[p] -Sin[q]
      (true, false) => cos_sin(-2, hs, hd), // -Sin[p] +Sin[q]
      (true, true) => cos_sin(-2, hd, hs),  // -Sin[p] -Sin[q]
    });
  }

  // Sin[u]^2 - Cos[u]^2 and Cos[u]^2 - Sin[u]^2
  let squared_trig = |e: &Expr| -> Option<(bool, bool, Expr)> {
    let (inner, negd) = match negated(e) {
      Some(inner) => (inner, true),
      None => (e, false),
    };
    if let Expr::FunctionCall { name, args } = inner
      && name == "Power"
      && args.len() == 2
      && matches!(&args[1], Expr::Integer(2))
      && let Some((is_sin, u)) = trig_of(&args[0])
    {
      return Some((is_sin, negd, u));
    }
    if let Expr::BinaryOp {
      op: BinaryOperator::Power,
      left,
      right,
    } = inner
      && matches!(right.as_ref(), Expr::Integer(2))
      && let Some((is_sin, u)) = trig_of(left)
    {
      return Some((is_sin, negd, u));
    }
    None
  };
  if let (Some((sa, na, ua)), Some((sb, nb, ub))) =
    (squared_trig(a), squared_trig(b))
    && sa != sb
    && na != nb
    && same(&ua, &ub)
  {
    let sin_negated = if sa { na } else { nb };
    // Cos^2 - Sin^2 = Cos[2u]; Sin^2 - Cos^2 = -Cos[2u]
    return Some(double_angle_product(&ua, if sin_negated { -1 } else { 1 }));
  }

  // Hyperbolic 1 +- Cosh[u] / Cosh[u] +- 1 -> half-angle squares.
  //   1 + Cosh[u] = 2 Cosh[u/2]^2,   Cosh[u] - 1 = 2 Sinh[u/2]^2.
  let const_and_cosh = |c: &Expr, other: &Expr| -> Option<(i128, Expr)> {
    if let Expr::Integer(k @ (1 | -1)) = c
      && let Some((false, u)) = hyp_of(other)
    {
      return Some((*k, u));
    }
    None
  };
  let negated_cosh = |c: &Expr, other: &Expr| -> Option<(i128, Expr)> {
    let factors =
      crate::functions::polynomial_ast::collect_multiplicative_factors(other);
    match factors.as_slice() {
      [Expr::Integer(-1), wave] => const_and_cosh(c, wave),
      _ => None,
    }
  };
  if let Some((k, u)) = negated_cosh(a, b).or_else(|| negated_cosh(b, a)) {
    let h = halved(&u).unwrap_or_else(|| div(u.clone(), 2));
    let head = if k == 1 { "Sinh" } else { "Cosh" };
    return Some(times(vec![Expr::Integer(-2), square(call1(head, h))]));
  }
  if let Some((k, u)) = const_and_cosh(a, b).or_else(|| const_and_cosh(b, a)) {
    let h = halved(&u).unwrap_or_else(|| div(u.clone(), 2));
    return Some(if k == 1 {
      times(vec![Expr::Integer(2), square(call1("Cosh", h))])
    } else {
      times(vec![Expr::Integer(2), square(call1("Sinh", h))])
    });
  }

  // Hyperbolic sum-to-product for distinct atomic arguments:
  //   Sinh[x] + Sinh[y] = 2 Cosh[(x-y)/2] Sinh[(x+y)/2]
  //   Cosh[x] + Cosh[y] = 2 Cosh[(x-y)/2] Cosh[(x+y)/2]
  //   Cosh[x] - Cosh[y] = 2 Sinh[(x-y)/2] Sinh[(x+y)/2]
  let classify_hyp = |e: &Expr| -> Option<(bool, bool, Expr)> {
    // (is_sinh, negated, u)
    if let Some((is_sinh, u)) = hyp_of(e) {
      return Some((is_sinh, false, u));
    }
    if let Some(inner) = negated(e)
      && let Some((is_sinh, u)) = hyp_of(inner)
    {
      return Some((is_sinh, true, u));
    }
    None
  };
  if let (Some((sa, na, ua)), Some((sb, nb, ub))) =
    (classify_hyp(a), classify_hyp(b))
    && sa == sb
    && matches!(ua, Expr::Identifier(_))
    && matches!(ub, Expr::Identifier(_))
    && !same(&ua, &ub)
  {
    let hd = half_diff(&ua, &ub); // x/2 - y/2
    let hs = half_sum(&ua, &ub); // x/2 + y/2
    let prod = |k: i128, h1: &str, a1: Expr, h2: &str, a2: Expr| {
      times(vec![Expr::Integer(k), call1(h1, a1), call1(h2, a2)])
    };
    return Some(if sa {
      // Both Sinh: the product is Cosh * Sinh.
      match (na, nb) {
        (false, false) => prod(2, "Cosh", hd, "Sinh", hs),
        (false, true) => prod(2, "Cosh", hs, "Sinh", hd),
        (true, false) => prod(-2, "Cosh", hs, "Sinh", hd),
        (true, true) => prod(-2, "Cosh", hd, "Sinh", hs),
      }
    } else {
      // Both Cosh.
      match (na, nb) {
        (false, false) => prod(2, "Cosh", hd, "Cosh", hs),
        (false, true) => prod(2, "Sinh", hd, "Sinh", hs),
        (true, false) => prod(-2, "Sinh", hd, "Sinh", hs),
        (true, true) => prod(-2, "Cosh", hd, "Cosh", hs),
      }
    });
  }

  // Cosh[u]^2 - Sinh[u]^2 = 1 (and Sinh[u]^2 - Cosh[u]^2 = -1).
  let squared_hyp = |e: &Expr| -> Option<(bool, bool, Expr)> {
    let (inner, negd) = match negated(e) {
      Some(inner) => (inner, true),
      None => (e, false),
    };
    let base = match inner {
      Expr::FunctionCall { name, args }
        if name == "Power"
          && args.len() == 2
          && matches!(&args[1], Expr::Integer(2)) =>
      {
        &args[0]
      }
      Expr::BinaryOp {
        op: BinaryOperator::Power,
        left,
        right,
      } if matches!(right.as_ref(), Expr::Integer(2)) => left.as_ref(),
      _ => return None,
    };
    hyp_of(base).map(|(is_sinh, u)| (is_sinh, negd, u))
  };
  if let (Some((sa, na, ua)), Some((sb, nb, ub))) =
    (squared_hyp(a), squared_hyp(b))
    && sa != sb
    && na != nb
    && same(&ua, &ub)
  {
    // The result is +1 when the Cosh^2 term is the positive one.
    let cosh_negated = if sa { nb } else { na };
    return Some(Expr::Integer(if cosh_negated { -1 } else { 1 }));
  }

  None
}

/// Match an argument with an exact leading factor of 2 and return the
/// other half (2*x -> x, 2*(a + b) -> a + b).
fn halved(arg: &Expr) -> Option<Expr> {
  match arg {
    Expr::FunctionCall { name, args }
      if name == "Times"
        && args.len() >= 2
        && matches!(&args[0], Expr::Integer(2)) =>
    {
      let rest: Vec<Expr> = args[1..].to_vec();
      Some(if rest.len() == 1 {
        rest.into_iter().next().unwrap()
      } else {
        times(rest)
      })
    }
    Expr::BinaryOp {
      op: BinaryOperator::Times,
      left,
      right,
    } if matches!(left.as_ref(), Expr::Integer(2)) => Some((**right).clone()),
    _ => None,
  }
}
