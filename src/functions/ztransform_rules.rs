//! Z-transforms by rules and by summation, and inverse Z-transforms by the
//! residues of rational functions.

use crate::functions::dsolve_tools::{
  coefficients, ev, eval, is_zero, mentions_head, simplify, together,
};
use crate::functions::math_ast::try_eval_to_f64;
use crate::functions::polynomial_ast::{
  collect_additive_terms, collect_multiplicative_factors, contains_var,
  is_polynomial,
};
use crate::functions::rsolve_linear::{characteristic_roots, combined};
use crate::functions::symbolic_sums::{as_int, as_power, linear};
use crate::helpers::*;
use crate::syntax::{Expr, substitute_variable};

const MAX_SHIFT: i128 = 20;

fn int(n: i128) -> Expr {
  Expr::Integer(n)
}

fn neg(e: Expr) -> Expr {
  times2(int(-1), e)
}

fn transformed(f: Expr, n: &str, z: &str) -> Option<Expr> {
  let result = ev("ZTransform", vec![f, id_expr(n), id_expr(z)]);
  (!mentions_head(&result, "ZTransform")).then_some(result)
}

/// `F` as a quotient of polynomials in `z`, anything else as it is.
fn quotient(value: &Expr, z: &str) -> Expr {
  let whole = ev("Factor", vec![together(value.clone())]);
  let numerator = ev("Numerator", vec![whole.clone()]);
  let denominator = ev("Denominator", vec![whole.clone()]);
  if is_polynomial(&numerator, z) && is_polynomial(&denominator, z) {
    whole
  } else {
    eval(value)
  }
}

/// The transform of `f[n]`, where the table has none.
pub(crate) fn transform(f: &Expr, n: &str, z: &str) -> Option<Expr> {
  if contains_var(f, z) {
    return None;
  }
  shifted_sequence(f, n, z)
    .or_else(|| from_a_step(f, n, z))
    .or_else(|| of_waves(f, n, z))
    .or_else(|| times_index(f, n, z))
    .or_else(|| by_summation(f, n, z))
}

/// `a[n + k]` for an undefined sequence `a`.
fn shifted_sequence(f: &Expr, n: &str, z: &str) -> Option<Expr> {
  let mut unknown = Vec::new();
  crate::functions::calculus_ast::collect_unknown_function_calls(
    f,
    n,
    &mut unknown,
  );
  let Expr::FunctionCall { name, args } = f else {
    return None;
  };
  let [argument] = &args[..] else { return None };
  if unknown.is_empty() {
    return None;
  }
  let (one, k) = linear(argument, n)?;
  let k = as_int(&k)?;
  if as_int(&one) != Some(1) || k == 0 || k.abs() > MAX_SHIFT {
    return None;
  }
  let whole = call(
    "ZTransform",
    vec![call1(name, id_expr(n)), id_expr(n), id_expr(z)],
  );
  let power = |j: i128| pow2(id_expr(z), int(j));
  let mut terms = vec![times2(power(k), whole)];
  for j in 0..k {
    terms.push(neg(times2(power(k - j), call1(name, int(j)))));
  }
  for j in k..0 {
    terms.push(times2(power(k - j), call1(name, int(j))));
  }
  Some(eval(&plus(terms)))
}

/// `UnitStep[n - k] g[n]` as `z^-k Z{g[n + k]}`.
fn from_a_step(f: &Expr, n: &str, z: &str) -> Option<Expr> {
  let mut factors = collect_multiplicative_factors(f);
  let place = factors.iter().position(|g| {
    matches!(g, Expr::FunctionCall { name, args }
      if name == "UnitStep" && args.len() == 1)
  })?;
  let Expr::FunctionCall { ref args, .. } = factors.remove(place) else {
    return None;
  };
  let (one, k) = linear(&args[0], n)?;
  let k = -as_int(&k)?;
  if as_int(&one) != Some(1) || k.abs() > MAX_SHIFT {
    return None;
  }
  let rest = eval(&times(factors));
  let k = k.max(0);
  let moved = eval(&substitute_variable(&rest, n, &plus2(id_expr(n), int(k))));
  let value = transformed(moved, n, z)?;
  Some(quotient(&times2(pow2(id_expr(z), int(-k)), value), z))
}

/// Products of waves as sums, and hyperbolic functions.
fn of_waves(f: &Expr, n: &str, z: &str) -> Option<Expr> {
  if let Expr::FunctionCall { name, args } = f
    && matches!(name.as_str(), "Cosh" | "Sinh")
    && let [argument] = &args[..]
    && let Some((a, b)) = linear(argument, n)
    && is_zero(&b)
  {
    let cosh = call1("Cosh", a.clone());
    let numerator = if name == "Cosh" {
      minus2(id_expr(z), cosh.clone())
    } else {
      call1("Sinh", a)
    };
    let denominator = plus(vec![
      int(1),
      pow2(id_expr(z), int(2)),
      times(vec![int(-2), id_expr(z), cosh]),
    ]);
    return Some(eval(&div2(times2(id_expr(z), numerator), denominator)));
  }
  let reduced = ev("Expand", vec![ev("TrigReduce", vec![f.clone()])]);
  let terms = collect_additive_terms(&reduced);
  if terms.len() < 2 || !["Sin", "Cos"].iter().any(|h| mentions_head(f, h)) {
    return None;
  }
  let parts = terms
    .into_iter()
    .map(|t| transformed(t, n, z))
    .collect::<Option<Vec<_>>>()?;
  Some(simplify(plus(parts)))
}

/// `n g[n]` as `-z d/dz Z{g[n]}`.
fn times_index(f: &Expr, n: &str, z: &str) -> Option<Expr> {
  let mut factors = collect_multiplicative_factors(f);
  let place = factors.iter().position(|g| {
    let (base, k) = as_power(g).unwrap_or((g.clone(), int(1)));
    matches!(&base, Expr::Identifier(v) if v == n)
      && as_int(&k).is_some_and(|k| (1..10).contains(&k))
  })?;
  let power = factors.remove(place);
  if !factors.iter().any(|g| contains_var(g, n)) {
    return None;
  }
  factors.push(eval(&div2(power, id_expr(n))));
  let whole = transformed(eval(&times(factors)), n, z)?;
  let slope = ev("D", vec![whole, id_expr(z)]);
  Some(simplify(neg(times2(id_expr(z), slope))))
}

/// `Σ f[n] w^n` at `w = 1/z`.
fn by_summation(f: &Expr, n: &str, z: &str) -> Option<Expr> {
  let w = "w$ZTransform";
  let at_zero = crate::quietly(|| eval(&substitute_variable(f, n, &int(0))));
  if try_eval_to_f64(&at_zero).is_none_or(|x| !x.is_finite()) {
    return None;
  }
  let sum = crate::quietly(|| {
    ev(
      "Sum",
      vec![
        times2(f.clone(), pow2(id_expr(w), id_expr(n))),
        Expr::List(vec![id_expr(n), int(0), id_expr("Infinity")].into()),
      ],
    )
  });
  if [
    "Sum",
    "ConditionalExpression",
    "DifferenceRoot",
    "Piecewise",
  ]
  .iter()
  .any(|h| mentions_head(&sum, h))
    || contains_var(&sum, n)
  {
    return None;
  }
  let value = eval(&substitute_variable(&sum, w, &pow2(id_expr(z), int(-1))));
  Some(quotient(&value, z))
}

// ─── Inverse transforms ─────────────────────────────────────────────────────

/// The sequence with the transform `f`, for a rational function whose poles
/// are known, a constant power of `z` or a logarithm of one.
pub(crate) fn inverse(f: &Expr, z: &str, n: &str) -> Option<Expr> {
  if let Some(value) = inverse_of_logarithm(f, z, n) {
    return Some(value);
  }
  let whole = together(f.clone());
  let numerator = ev("Numerator", vec![whole.clone()]);
  let denominator = ev("Denominator", vec![whole]);
  let top = coefficients(&numerator, z)?;
  let bottom = coefficients(&denominator, z)?;
  if bottom.len() < 2 || top.len() > bottom.len() {
    return None;
  }
  let low = |c: &[Expr]| c.iter().take_while(|c| is_zero(c)).count();
  // The lowest power of `z` in front of a function without a pole at 0.
  let shift = low(&top) as i128 - low(&bottom) as i128;
  if low(&top) + 1 == top.len() && low(&bottom) + 1 == bottom.len() {
    let c = eval(&div2(top[low(&top)].clone(), bottom[low(&bottom)].clone()));
    let delta = call1("KroneckerDelta", minus2(int(-shift), id_expr(n)));
    return Some(eval(&times2(c, delta)));
  }
  if shift >= 1 {
    return rational_sequence(&numerator, &denominator, z, n);
  }
  // `z^-k G` is `g[n - k]` from `n = k` on.
  let k = 1 - shift;
  if k > MAX_SHIFT {
    return None;
  }
  let raised = together(times2(f.clone(), pow2(id_expr(z), int(k))));
  let numerator = ev("Expand", vec![ev("Numerator", vec![raised.clone()])]);
  let denominator = ev("Denominator", vec![raised]);
  if coefficients(&numerator, z)?.len() > coefficients(&denominator, z)?.len() {
    return None;
  }
  let sequence = rational_sequence(&numerator, &denominator, z, n)?;
  let place = plus2(int(-k), id_expr(n));
  Some(eval(&times2(
    eval(&substitute_variable(&sequence, n, &place)),
    call1("UnitStep", place),
  )))
}

/// `Σ Res P/Q z^(n - 1)` for a `P` that vanishes at 0.
fn rational_sequence(
  numerator: &Expr,
  denominator: &Expr,
  z: &str,
  n: &str,
) -> Option<Expr> {
  let roots = poles(denominator, z)?;
  let lead = coefficients(denominator, z)?.last()?.clone();
  let mut parts = Vec::new();
  for (i, (root, m)) in roots.iter().enumerate() {
    let others = roots
      .iter()
      .enumerate()
      .filter(|(j, _)| *j != i)
      .map(|(_, (r, m))| pow2(minus2(id_expr(z), r.clone()), int(-m)))
      .collect::<Vec<_>>();
    let mut near = vec![
      ev("Cancel", vec![div2(numerator.clone(), id_expr(z))]),
      pow2(lead.clone(), int(-1)),
    ];
    near.extend(others);
    let mut near = eval(&times(near));
    // `c/(z - r)^k` from the highest `k` on.
    let mut factorial = 1;
    let mut by_power: Vec<Expr> = vec![int(0); *m as usize];
    let single = roots.len() == 1;
    let mut found = Vec::new();
    for i in 0..*m {
      let k = m - i;
      let value = eval(&substitute_variable(&near, z, root));
      let c = eval(&div2(tidy_number(&value), int(factorial)));
      if !is_zero(&c) {
        found.push((c, k));
      }
      near = ev("D", vec![near, id_expr(z)]);
      factorial *= i + 1;
    }
    // A single term stays a product of falling factors.
    let falling = |k: i128| -> Expr {
      times((0..k - 1).map(|j| plus2(int(-j), id_expr(n))).collect())
    };
    let fact = |k: i128| int((1..=k).product());
    if single && found.len() == 1 {
      let (c, k) = found.pop()?;
      return Some(eval(&times(vec![
        c,
        pow2(fact(k - 1), int(-1)),
        pow2(root.clone(), plus2(int(1 - k), id_expr(n))),
        falling(k),
      ])));
    }
    for (c, k) in found {
      let polynomial =
        coefficients(&ev("Expand", vec![div2(falling(k), fact(k - 1))]), n)
          .unwrap_or(vec![int(1)]);
      for (j, p) in polynomial.into_iter().enumerate() {
        by_power[j] = plus2(
          by_power[j].clone(),
          times(vec![c.clone(), p, pow2(root.clone(), int(1 - k))]),
        );
      }
    }
    for (j, c) in by_power.into_iter().enumerate() {
      let c = tidy_number(&c);
      if !is_zero(&c) {
        parts.push((
          c,
          eval(&times2(
            pow2(root.clone(), id_expr(n)),
            pow2(id_expr(n), int(j as i128)),
          )),
        ));
      }
    }
  }
  let numeric = roots
    .iter()
    .all(|(r, _)| crate::functions::math_ast::expr_to_rational(r).is_some());
  if !numeric
    && roots.iter().any(|(r, _)| {
      let mut names = std::collections::BTreeSet::new();
      crate::functions::assumed_sign::parameters(r, &mut names);
      !names.is_empty()
    })
  {
    let sum = plus(parts.into_iter().map(|(c, b)| times2(c, b)).collect());
    return Some(together(eval(&sum)));
  }
  combined(parts, &roots, n)
}

fn tidy_number(e: &Expr) -> Expr {
  let e = eval(e);
  if crate::functions::math_ast::expr_to_rational(&e).is_some() {
    e
  } else {
    simplify(e)
  }
}

/// The zeros of a polynomial with their multiplicities.
fn poles(q: &Expr, z: &str) -> Option<Vec<(Expr, i128)>> {
  let all = coefficients(q, z)?;
  if all
    .iter()
    .all(|c| crate::functions::math_ast::expr_to_rational(c).is_some())
  {
    if all.len() == 2 {
      return Some(vec![(eval(&neg(div2(all[0].clone(), all[1].clone()))), 1)]);
    }
    return characteristic_roots(&all);
  }
  let mut roots = Vec::new();
  for f in collect_multiplicative_factors(&ev("Factor", vec![q.clone()])) {
    let (base, m) = as_power(&f).unwrap_or((f.clone(), int(1)));
    if !contains_var(&base, z) {
      continue;
    }
    let (a, b) = linear(&base, z)?;
    roots.push((eval(&neg(div2(b, a))), as_int(&m)?));
  }
  Some(roots)
}

/// `Log[Π (z - a)^e]` with exponents of the sum 0: `-Σ e a^n/n` from 1 on.
fn inverse_of_logarithm(f: &Expr, z: &str, n: &str) -> Option<Expr> {
  let (free, moving): (Vec<Expr>, Vec<Expr>) =
    collect_multiplicative_factors(f)
      .into_iter()
      .partition(|g| !contains_var(g, z));
  let [Expr::FunctionCall { name, args }] = &moving[..] else {
    return None;
  };
  if name != "Log" || args.len() != 1 {
    return None;
  }
  let whole = ev("Factor", vec![together(args[0].clone())]);
  let (mut terms, mut count) = (Vec::new(), 0);
  for (part, sign) in [("Numerator", 1), ("Denominator", -1)] {
    for g in collect_multiplicative_factors(&ev(part, vec![whole.clone()])) {
      let (base, e) = as_power(&g).unwrap_or((g.clone(), int(1)));
      let e = sign * as_int(&e)?;
      if as_int(&base) == Some(1) {
        continue;
      }
      let (one, b) = linear(&base, z)?;
      if as_int(&one) != Some(1) {
        return None;
      }
      count += e;
      if !is_zero(&b) {
        terms.push(times2(int(-e), pow2(eval(&neg(b)), id_expr(n))));
      }
    }
  }
  if count != 0 || terms.is_empty() {
    return None;
  }
  let mut factors = free;
  factors.push(eval(&plus(terms)));
  factors.push(call1("UnitStep", plus2(int(-1), id_expr(n))));
  factors.push(pow2(id_expr(n), int(-1)));
  Some(eval(&times(factors)))
}
