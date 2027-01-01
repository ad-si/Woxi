//! Linear recurrences: of first order with coefficients that depend on the
//! index, and of any order with constant coefficients and a forcing term of
//! polynomials times powers.

use crate::evaluator::pattern_matching::expr_equal;
use crate::functions::dsolve_tools::{
  coefficients, constant, ev, eval, is_zero, mentions_head, simplify, together,
};
use crate::functions::math_ast::{
  expr_to_rational, gcd_i128, make_rational, strip_negation,
};
use crate::functions::polynomial_ast::{
  collect_additive_terms, collect_multiplicative_factors, contains_var,
};
use crate::functions::symbolic_sums::{as_int, as_power, linear};
use crate::helpers::*;
use crate::syntax::{Expr, substitute_variable};

const ROOT: &str = "r$RSolve";

fn int(n: i128) -> Expr {
  Expr::Integer(n)
}

fn neg(e: Expr) -> Expr {
  times2(int(-1), e)
}

fn expand(e: Expr) -> Expr {
  ev("Expand", vec![e])
}

/// Whether `e` mentions an infinity or an indeterminate value.
fn is_singular(e: &Expr) -> bool {
  matches!(e, Expr::Identifier(s) | Expr::Constant(s)
    if matches!(s.as_str(), "Infinity" | "ComplexInfinity" | "Indeterminate"))
    || mentions_head(e, "DirectedInfinity")
    || crate::syntax::expr_children(e).into_iter().any(is_singular)
}

/// The recurrence `equation == 0` for `function[n]`, if it is linear.
pub(crate) fn recurrence(
  equation: &Expr,
  offsets: &[i128],
  function: &str,
  n: &str,
) -> Option<Recurrence> {
  let (lo, hi) = (*offsets.first()?, *offsets.last()?);
  if hi - lo < 1 || hi - lo > 12 {
    return None;
  }
  let index = |k: i128| eval(&plus2(id_expr(n), int(k)));
  let term = |k: i128| format!("Woxi`RSolveTerm{}", k - lo);
  let rules: Vec<Expr> = offsets
    .iter()
    .map(|&k| rule_expr(call1(function, index(k)), id_expr(&term(k))))
    .collect();
  let replaced = ev(
    "ReplaceAll",
    vec![equation.clone(), Expr::List(rules.into())],
  );
  if mentions_head(&replaced, function) {
    return None;
  }
  // From `a[n + lo], …` to `a[n], …`.
  let shifted = |e: &Expr| {
    let e = eval(&substitute_variable(e, n, &index(-lo)));
    if contains_var(&e, n) {
      ev("Factor", vec![e])
    } else {
      e
    }
  };
  let mut rest = expand(replaced);
  let mut found = Vec::new();
  for k in lo..=hi {
    let all = coefficients(&rest, &term(k))?;
    let c = all.get(1).cloned().unwrap_or(int(0));
    if all.len() > 2 || (lo..=hi).any(|j| contains_var(&c, &term(j))) {
      return None;
    }
    found.push(shifted(&c));
    rest = all.first().cloned().unwrap_or(int(0));
  }
  Some(Recurrence {
    coefficients: found,
    forcing: shifted(&expand(neg(rest))),
  })
}

/// `Σ c_i a[n + i] == forcing` for `i = 0, 1, …`.
pub(crate) struct Recurrence {
  pub coefficients: Vec<Expr>,
  pub forcing: Expr,
}

/// The solution, `None` where no closed form is known. `conditions` are
/// `a[k] == v`, none or one per order.
pub(crate) fn solve(
  recurrence: &Recurrence,
  n: &str,
  conditions: &[(Expr, Expr)],
) -> Option<Expr> {
  let order = recurrence.coefficients.len().checked_sub(1)?;
  if !conditions.is_empty() && conditions.len() != order {
    return None;
  }
  let varies = recurrence.coefficients.iter().any(|c| contains_var(c, n));
  match order {
    1 if varies || contains_var(&recurrence.forcing, n) => {
      first_order(recurrence, n, conditions)
    }
    2.. if !varies => constant_coefficients(recurrence, n, conditions),
    _ => None,
  }
}

// ─── First order ────────────────────────────────────────────────────────────

/// `a[n + 1] == p a[n] + q`: with `h[n + 1] == p h[n]` the solution is
/// `h[n] (Σ q[k]/h[k + 1] + C[1])`.
fn first_order(
  recurrence: &Recurrence,
  n: &str,
  conditions: &[(Expr, Expr)],
) -> Option<Expr> {
  let [c0, c1] = &recurrence.coefficients[..] else {
    return None;
  };
  let p = ev("Factor", vec![neg(div2(c0.clone(), c1.clone()))]);
  let q = ev("Factor", vec![div2(recurrence.forcing.clone(), c1.clone())]);
  if is_zero(&p) {
    return None;
  }
  let fixed = !contains_var(&p, n);
  // The solution of the homogeneous equation in front of `C[1]`, and in front
  // of the sum.
  let (free, h) = if fixed {
    (
      pow2(p.clone(), plus2(int(-1), id_expr(n))),
      pow2(p, id_expr(n)),
    )
  } else {
    let h = product_of(&p, n)?;
    (h.clone(), h)
  };
  let free = eval(&free);
  let h = eval(&h);
  let sum = if is_zero(&q) {
    int(0)
  } else {
    let next = substitute_variable(&h, n, &plus2(id_expr(n), int(1)));
    let mut summand = div2(q, next);
    if mentions_head(&summand, "Pochhammer") {
      summand = ev("FullSimplify", vec![ev("FunctionExpand", vec![summand])]);
      if ["Pochhammer", "Gamma", "Factorial"]
        .iter()
        .any(|h| mentions_head(&summand, h))
      {
        return None;
      }
    }
    sum_below(&powers_merged(&eval(&summand), n), n)?
  };
  let [(at, value)] = conditions else {
    return Some(eval(&plus2(times2(h, sum), times2(free, constant(1)))));
  };
  let there = |e: &Expr| eval(&substitute_variable(e, n, at));
  let start = there(&h);
  if is_zero(&start) || is_singular(&start) {
    return None;
  }
  if is_zero(&sum) {
    return Some(eval(&times2(h, div2(value.clone(), start))));
  }
  let first = there(&sum);
  if is_singular(&first) {
    return None;
  }
  if is_zero(&first)
    && is_zero(value)
    && (fixed_at_one(&h)
      || crate::functions::polynomial_ast::is_polynomial(&sum, n))
  {
    return Some(eval(&times2(h, sum)));
  }
  // `2^n P` for a polynomial `P`.
  if crate::functions::polynomial_ast::is_polynomial(&sum, n) {
    return Some(eval(&times2(
      h,
      together(plus2(minus2(sum, first), div2(value.clone(), start))),
    )));
  }
  Some(tidy(
    &plus2(
      times2(h.clone(), minus2(sum, first)),
      times2(h, div2(value.clone(), start)),
    ),
    n,
  ))
}

fn fixed_at_one(h: &Expr) -> bool {
  as_int(h) == Some(1)
}

/// `Π p[k]` for `k = 1, …, n - 1`, up to a constant where that is simpler.
fn product_of(p: &Expr, n: &str) -> Option<Expr> {
  let index = || id_expr(n);
  let mut number = Vec::new();
  let mut rest = Vec::new();
  // `(b, e)` for a factor `(n + b)^e`.
  let mut shifts: Vec<(Expr, i128)> = Vec::new();
  for f in quotient_factors(p) {
    if !contains_var(&f, n) {
      number.push(f);
      continue;
    }
    let (base, e) = as_power(&f).unwrap_or((f.clone(), int(1)));
    if !contains_var(&base, n) {
      let (a, b) = linear(&e, n)?;
      rest.push(pow2(
        base,
        ev(
          "Factor",
          vec![plus2(
            times(vec![
              a,
              make_rational(1, 2),
              index(),
              plus2(int(-1), index()),
            ]),
            times2(b, plus2(int(-1), index())),
          )],
        ),
      ));
      continue;
    }
    let e = as_int(&e)?;
    let (a, b) = linear(&base, n)?;
    let b = eval(&div2(b, a.clone()));
    number.push(pow2(a, int(e)));
    match shifts.iter_mut().find(|(c, _)| expr_equal(c, &b)) {
      Some(s) => s.1 += e,
      None => shifts.push((b, e)),
    }
  }
  let number = eval(&times(number));
  let mut steps = plus2(int(-1), index());
  let mut factors = rest;
  if let Some(ratio) = telescoped(&shifts, n) {
    factors.push(ratio);
  } else if let [(b, e)] = &shifts[..]
    && *e > 0
    && let Some(b) = as_int(b)
  {
    steps = plus2(int(b - 1), index());
    factors.push(pow2(
      call("Pochhammer", vec![int(1), steps.clone()]),
      int(*e),
    ));
  } else {
    for (b, e) in &shifts {
      factors.push(pow2(
        call(
          "Pochhammer",
          vec![plus2(int(1), b.clone()), plus2(int(-1), index())],
        ),
        int(*e),
      ));
    }
  }
  factors.push(pow2(number, steps));
  Some(eval(&times(factors)))
}

/// The factors of a quotient, those of its denominator inverted.
fn quotient_factors(p: &Expr) -> Vec<Expr> {
  let (num, den) = (
    ev("Numerator", vec![p.clone()]),
    ev("Denominator", vec![p.clone()]),
  );
  let mut factors = collect_multiplicative_factors(&num);
  for f in collect_multiplicative_factors(&den) {
    let (base, e) = as_power(&f).unwrap_or((f, int(1)));
    factors.push(eval(&pow2(base, neg(e))));
  }
  factors
}

/// `Π (k + b)^e` where the factors cancel up to a rational function of `n`.
fn telescoped(shifts: &[(Expr, i128)], n: &str) -> Option<Expr> {
  let (mut above, mut below) = (Vec::new(), Vec::new());
  for (b, e) in shifts {
    let b = expr_to_rational(b)?;
    let side = if *e > 0 { &mut above } else { &mut below };
    for _ in 0..e.abs() {
      side.push(b);
    }
  }
  if above.len() != below.len() {
    return None;
  }
  let order =
    |x: &(i128, i128), y: &(i128, i128)| (x.0 * y.1).cmp(&(y.0 * x.1));
  above.sort_by(order);
  below.sort_by(order);
  let mut factors = Vec::new();
  for (a, b) in above.iter().zip(&below) {
    if a.1 != b.1 || (a.0 - b.0) % a.1 != 0 {
      return None;
    }
    let steps = (a.0 - b.0) / a.1;
    if steps.abs() > 20 {
      return None;
    }
    let (low, power) = if steps > 0 { (b, 1) } else { (a, -1) };
    for j in 0..steps.abs() {
      factors.push(pow2(
        plus2(id_expr(n), make_rational(low.0 + j * low.1, low.1)),
        int(power),
      ));
    }
  }
  Some(times(factors))
}

/// `Σ f[k]` for `k < n`, from 0 or from 1 where `f` has a pole at 0.
fn sum_below(f: &Expr, n: &str) -> Option<Expr> {
  if let Some(sum) = sum_of_powers(f, n).or_else(|| sum_of_wave(f, n)) {
    return Some(sum);
  }
  let k = "k$RSolve";
  let at_zero = crate::quietly(|| eval(&substitute_variable(f, n, &int(0))));
  let start = i128::from(is_singular(&at_zero));
  let sum = ev(
    "Sum",
    vec![
      substitute_variable(f, n, &id_expr(k)),
      Expr::List(
        vec![id_expr(k), int(start), plus2(int(-1), id_expr(n))].into(),
      ),
    ],
  );
  if mentions_head(&sum, "Sum") || contains_var(&sum, k) {
    return None;
  }
  if crate::functions::polynomial_ast::is_polynomial(&sum, n) {
    return Some(eval(&powers_of_index_in_front(&sum, n).whole()));
  }
  Some(polygammas_for_harmonics(&sum))
}

/// `HarmonicNumber[n - 1]` as `EulerGamma + PolyGamma[0, n]`.
fn polygammas_for_harmonics(e: &Expr) -> Expr {
  fn turned(e: &Expr) -> Expr {
    if let Expr::FunctionCall { name, args } = e
      && name == "HarmonicNumber"
    {
      let next = plus2(args[0].clone(), int(1));
      match args.get(1).map_or(Some(1), as_int) {
        Some(1) => {
          return plus2(
            const_expr("EulerGamma"),
            call("PolyGamma", vec![int(0), next]),
          );
        }
        Some(2) => {
          return minus2(
            call1("Zeta", int(2)),
            call("PolyGamma", vec![int(1), next]),
          );
        }
        _ => {}
      }
    }
    crate::syntax::map_children(e, &turned)
  }
  eval(&turned(e))
}

/// `Σ P[k] r^k` for `0 <= k < n`, with a single `r != 1` or a constant next to
/// it, over a common denominator.
fn sum_of_powers(f: &Expr, n: &str) -> Option<Expr> {
  if crate::functions::polynomial_ast::is_polynomial(f, n) {
    return None;
  }
  let sum = particular(&[int(-1), int(1)], &[(int(1), 1)], f, n)?;
  let first = eval(&substitute_variable(&sum, n, &int(0)));
  if is_singular(&first) {
    return None;
  }
  // The number shared by all terms goes in front.
  let terms: Vec<Expr> = collect_additive_terms(&sum)
    .into_iter()
    .chain(std::iter::once(eval(&neg(first))))
    .filter(|t| !is_zero(t))
    .collect();
  let split = |t: &Expr| -> (Vec<Expr>, Vec<Expr>) {
    collect_multiplicative_factors(t)
      .into_iter()
      .partition(|g| {
        !contains_var(g, n)
          && as_int(g) != Some(-1)
          && expr_to_rational(g).is_none()
          || expr_to_rational(g).is_some_and(|r| r.1 != 1)
      })
  };
  let shared = terms
    .iter()
    .map(|t| eval(&times(split(t).0)))
    .reduce(|a, b| if expr_equal(&a, &b) { a } else { int(1) })?;
  let numbers: Vec<(i128, i128)> = terms.iter().map(number_of).collect();
  let shared = match numbers {
    numbers
      if as_int(&shared).is_some() || expr_to_rational(&shared).is_some() =>
    {
      let g = numbers.iter().fold(0, |g, c| gcd_i128(g, c.0.abs()));
      let l = numbers.iter().fold(1, |l, c| l / gcd_i128(l, c.1) * c.1);
      make_rational(g, l)
    }
    _ => shared,
  };
  let inner = plus(
    terms
      .into_iter()
      .map(|t| eval(&div2(t, shared.clone())))
      .collect(),
  );
  Some(eval(&times2(shared, eval(&inner))))
}

/// The rational factor of a product.
fn number_of(t: &Expr) -> (i128, i128) {
  collect_multiplicative_factors(t)
    .iter()
    .filter_map(expr_to_rational)
    .fold((1, 1), |(p, q), (a, b)| {
      let (p, q) = (p * a, q * b);
      let g = gcd_i128(p.abs(), q).max(1);
      (p / g, q / g)
    })
}

/// `Σ Sin[a k]` or `Σ Cos[a k]` for `0 <= k < n`.
fn sum_of_wave(f: &Expr, n: &str) -> Option<Expr> {
  let Expr::FunctionCall { name, args } = f else {
    return None;
  };
  let [arg] = &args[..] else { return None };
  let (a, b) = linear(arg, n)?;
  if !is_zero(&b) {
    return None;
  }
  let cot = || call1("Cot", div2(a.clone(), int(2)));
  let (sin, cos) = (call1("Sin", arg.clone()), call1("Cos", arg.clone()));
  let sum = match name.as_str() {
    "Cos" => plus(vec![int(1), neg(cos), times2(cot(), sin)]),
    "Sin" => plus(vec![cot(), neg(times2(cos, cot())), neg(sin)]),
    _ => return None,
  };
  Some(eval(&div2(sum, int(2))))
}

/// `±n^k P/d`.
struct Polynomial {
  negative: bool,
  size: Expr,
}

impl Polynomial {
  fn whole(self) -> Expr {
    if self.negative {
      neg(self.size)
    } else {
      self.size
    }
  }
}

/// `P/d` with the powers of `n` and the number in front of the polynomial.
fn powers_of_index_in_front(p: &Expr, n: &str) -> Polynomial {
  let Some(all) = coefficients(&expand(p.clone()), n) else {
    return Polynomial {
      negative: false,
      size: p.clone(),
    };
  };
  let low = all.iter().take_while(|c| is_zero(c)).count();
  let rest = plus(
    all
      .into_iter()
      .skip(low)
      .enumerate()
      .map(|(i, c)| times2(c, pow2(id_expr(n), int(i as i128))))
      .collect(),
  );
  let rest = together(rest);
  let power = pow2(id_expr(n), int(low as i128));
  let numerator = ev("Numerator", vec![rest.clone()]);
  let denominator = ev("Denominator", vec![rest]);
  let terms = collect_additive_terms(&numerator);
  let negative = terms.last().is_some_and(|t| strip_negation(t).is_some());
  let numerator = if negative {
    expand(neg(numerator))
  } else {
    numerator
  };
  Polynomial {
    negative,
    size: eval(&times(vec![pow2(denominator, int(-1)), power, numerator])),
  }
}

/// `3^k 2^(-1 - k)` as `(3/2)^k/2`: the powers with the index in the exponent
/// joined in one.
pub(crate) fn powers_merged(f: &Expr, k: &str) -> Expr {
  let terms = collect_additive_terms(&expand(f.clone()));
  let mut out = Vec::new();
  for t in &terms {
    let mut base = Vec::new();
    let mut rest = Vec::new();
    let mut count = 0;
    for g in collect_multiplicative_factors(t) {
      match as_power(&g) {
        Some((b, e))
          if !contains_var(&b, k)
            && contains_var(&e, k)
            && let Some((a, c)) = linear(&e, k) =>
        {
          count += 1;
          base.push(pow2(b.clone(), a));
          rest.push(pow2(b, c));
        }
        _ => rest.push(g),
      }
    }
    if count == 0 {
      out.push(t.clone());
    } else {
      rest.push(pow2(eval(&times(base)), id_expr(k)));
      out.push(eval(&times(rest)));
    }
  }
  eval(&plus(out))
}

// ─── Constant coefficients ──────────────────────────────────────────────────

fn constant_coefficients(
  recurrence: &Recurrence,
  n: &str,
  conditions: &[(Expr, Expr)],
) -> Option<Expr> {
  let c = &recurrence.coefficients;
  if c.len() > 12
    || !c.iter().all(|c| expr_to_rational(c).is_some())
    || is_zero(&c[0])
  {
    return None;
  }
  let roots = characteristic_roots(c)?;
  let golden = c.len() == 3
    && matches!(
      (
        &expr_to_rational(&eval(&div2(c[0].clone(), c[2].clone()))),
        &expr_to_rational(&eval(&div2(c[1].clone(), c[2].clone())))
      ),
      (Some((-1, 1)), Some((-1, 1)))
    );
  let basis: Vec<Expr> = if golden {
    vec![call1("Fibonacci", id_expr(n)), call1("LucasL", id_expr(n))]
  } else {
    let mut basis = Vec::new();
    for (root, m) in &roots {
      for j in 0..*m {
        // `(-Sqrt[2])^n` is `(-1)^n 2^(n/2)`.
        let power = match strip_negation(root) {
          Some(size)
            if expr_to_rational(root).is_none()
              && !crate::functions::assumed_sign::mentions_imaginary_unit(
                root,
              )
              && collect_additive_terms(root).len() == 1 =>
          {
            times2(pow2(int(-1), id_expr(n)), pow2(size, id_expr(n)))
          }
          _ => pow2(root.clone(), id_expr(n)),
        };
        basis.push(eval(&times2(power, pow2(id_expr(n), int(j)))));
      }
    }
    basis
  };
  let forced = if is_zero(&recurrence.forcing) {
    int(0)
  } else {
    particular(c, &roots, &recurrence.forcing, n)?
  };
  if conditions.is_empty() {
    let mut terms = vec![forced];
    for (i, b) in basis.into_iter().enumerate() {
      terms.push(times2(b, constant(i as i128 + 1)));
    }
    return Some(eval(&plus(terms)));
  }
  let mut rows = Vec::new();
  let mut values = Vec::new();
  for (at, value) in conditions {
    let there = |e: &Expr| eval(&substitute_variable(e, n, at));
    rows.push(Expr::List(
      basis.iter().map(there).collect::<Vec<_>>().into(),
    ));
    values.push(minus2(value.clone(), there(&forced)));
  }
  let solved = crate::quietly(|| {
    ev(
      "LinearSolve",
      vec![Expr::List(rows.into()), Expr::List(values.into())],
    )
  });
  let Expr::List(ref solved) = solved else {
    return None;
  };
  let mut parts: Vec<(Expr, Expr)> = solved
    .iter()
    .map(|c| ev("RootReduce", vec![c.clone()]))
    .zip(basis)
    .collect();
  if !is_zero(&forced) {
    for t in collect_additive_terms(&expand(forced)) {
      let number = ev("NumericalFactor", vec![t.clone()]);
      parts.push((number.clone(), eval(&div2(t, number))));
    }
  }
  combined(parts, &roots, n)
}

/// The roots of the characteristic polynomial with their multiplicities. The
/// roots of a pure power start from the positive one, all others ascend.
pub(crate) fn characteristic_roots(c: &[Expr]) -> Option<Vec<(Expr, i128)>> {
  let order = c.len() as i128 - 1;
  if c[1..c.len() - 1].iter().all(is_zero) {
    let power = eval(&neg(div2(c[0].clone(), c[c.len() - 1].clone())));
    let (p, q) = expr_to_rational(&power)?;
    let size = eval(&pow2(make_rational(p.abs(), q), make_rational(1, order)));
    let i = || const_expr("I");
    let third = |sign: i128| {
      plus2(
        make_rational(-1, 2),
        times(vec![make_rational(sign, 2), i(), call1("Sqrt", int(3))]),
      )
    };
    let units = match (order, p > 0) {
      (2, true) => vec![int(1), int(-1)],
      (2, false) => vec![i(), neg(i())],
      (3, true) => vec![int(1), third(1), third(-1)],
      (4, true) => vec![int(1), i(), int(-1), neg(i())],
      _ => return None,
    };
    return Some(
      units
        .into_iter()
        .map(|u| (eval(&times2(size.clone(), u)), 1))
        .collect(),
    );
  }
  let polynomial = plus(
    c.iter()
      .enumerate()
      .map(|(i, c)| times2(c.clone(), pow2(id_expr(ROOT), int(i as i128))))
      .collect(),
  );
  let Expr::List(ref factors) = ev("FactorList", vec![eval(&polynomial)])
  else {
    return None;
  };
  let mut roots: Vec<(Expr, i128)> = Vec::new();
  for f in factors {
    let Expr::List(pair) = f else { return None };
    let [factor, Expr::Integer(m)] = &pair[..] else {
      return None;
    };
    if !contains_var(factor, ROOT) {
      continue;
    }
    let coefs = coefficients(factor, ROOT)?;
    match &coefs[..] {
      [b, a] => roots.push((eval(&neg(div2(b.clone(), a.clone()))), *m)),
      [c, b, a] => {
        let two_a = times2(int(2), a.clone());
        let middle = eval(&neg(div2(b.clone(), two_a.clone())));
        let radical = eval(&div2(
          call1(
            "Sqrt",
            eval(&minus2(
              pow2(b.clone(), int(2)),
              times(vec![int(4), a.clone(), c.clone()]),
            )),
          ),
          call1("Abs", two_a),
        ));
        for sign in [-1, 1] {
          roots.push((
            eval(&plus2(middle.clone(), times2(int(sign), radical.clone()))),
            *m,
          ));
        }
      }
      _ => return None,
    }
  }
  let key = |e: &Expr| {
    crate::functions::math_ast::try_eval_to_f64(&ev("Re", vec![e.clone()]))
      .unwrap_or(0.0)
  };
  roots.sort_by(|x, y| key(&x.0).total_cmp(&key(&y.0)));
  Some(roots)
}

/// A solution for a forcing term of polynomials times powers.
fn particular(
  c: &[Expr],
  roots: &[(Expr, i128)],
  forcing: &Expr,
  n: &str,
) -> Option<Expr> {
  // The polynomial in front of each `r^n`.
  let mut parts: Vec<(Expr, Vec<Expr>)> = Vec::new();
  for t in collect_additive_terms(&powers_merged(forcing, n)) {
    let mut base = int(1);
    let mut rest = Vec::new();
    for g in collect_multiplicative_factors(&t) {
      match as_power(&g) {
        Some((b, e)) if contains_var(&e, n) => {
          let (a, c) = linear(&e, n)?;
          base = eval(&times2(base, pow2(b.clone(), a)));
          rest.push(pow2(b, c));
        }
        _ => rest.push(g),
      }
    }
    let rest = eval(&times(rest));
    if contains_var(&base, n)
      || !crate::functions::polynomial_ast::is_polynomial(&rest, n)
    {
      return None;
    }
    match parts.iter_mut().find(|(b, _)| expr_equal(b, &base)) {
      Some(p) => p.1.push(rest),
      None => parts.push((base, vec![rest])),
    }
  }
  let mut sum = Vec::new();
  for (base, polynomial) in parts {
    let m = roots
      .iter()
      .find(|(r, _)| is_zero(&simplify(minus2(r.clone(), base.clone()))))
      .map_or(0, |(_, m)| *m);
    let mut left = coefficients(&expand(plus(polynomial)), n)?;
    let mut solution = Vec::new();
    // `Σ c_i r^i (n + i)^j` for `n^j r^n`, over `r^n`.
    let applied = |j: i128| {
      expand(plus(
        c.iter()
          .enumerate()
          .map(|(i, c)| {
            times(vec![
              c.clone(),
              pow2(base.clone(), int(i as i128)),
              pow2(plus2(id_expr(n), int(i as i128)), int(j)),
            ])
          })
          .collect(),
      ))
    };
    let degree = left.len() - 1;
    for j in (0..=degree).rev() {
      if is_zero(&left[j]) {
        continue;
      }
      let power = m + j as i128;
      let image = coefficients(&applied(power), n)?;
      if image.len() != j + 1 {
        return None;
      }
      let u = together(div2(left[j].clone(), image[j].clone()));
      for (l, i) in left.iter_mut().zip(&image) {
        *l = together(minus2(l.clone(), times2(u.clone(), i.clone())));
      }
      solution.push(times2(u, pow2(id_expr(n), int(power))));
    }
    let one = as_int(&base) == Some(1);
    // Sums over the powers of a root leave multiples of the other roots.
    if !one && degree == 0 && m > 0 {
      let u = solution.pop()?;
      if m == 1 {
        let scale = eval(&div2(u.clone(), id_expr(n)));
        let mut extra = vec![u];
        let slope = |r: &Expr| {
          plus(
            c.iter()
              .enumerate()
              .skip(1)
              .map(|(i, c)| {
                times(vec![
                  int(i as i128),
                  c.clone(),
                  pow2(r.clone(), int(i as i128 - 1)),
                ])
              })
              .collect(),
          )
        };
        if roots.iter().all(|(_, m)| *m == 1) {
          let here = eval(&times(vec![scale, slope(&base), base.clone()]));
          for (s, _) in roots {
            if expr_equal(s, &base) {
              continue;
            }
            extra.push(div2(
              here.clone(),
              times2(minus2(base.clone(), s.clone()), slope(s)),
            ));
          }
        }
        solution.push(together(plus(extra)));
      } else {
        solution.push(times2(
          eval(&div2(u, id_expr(n))),
          plus2(id_expr(n), int(-1)),
        ));
      }
    }
    let polynomial = powers_of_index_in_front(&plus(solution), n);
    let power = pow2(base, id_expr(n));
    // The minus sign stays in front of the product.
    let size = eval(&times2(power, polynomial.size));
    sum.push(if polynomial.negative { neg(size) } else { size });
  }
  Some(eval(&plus(sum)))
}

// ─── Forms ──────────────────────────────────────────────────────────────────

/// `Σ c b` over a common denominator, with the common number, sign and power
/// in front.
pub(crate) fn combined(
  mut parts: Vec<(Expr, Expr)>,
  roots: &[(Expr, i128)],
  n: &str,
) -> Option<Expr> {
  parts.retain(|(c, _)| !is_zero(c));
  if parts.is_empty() {
    return Some(int(0));
  }
  // `Σ c_i (± r)^n P_i` as `r^n Σ …`.
  let mut front = int(1);
  let rational: Option<Vec<(i128, i128)>> =
    roots.iter().map(|(r, _)| expr_to_rational(r)).collect();
  if let Some(rational) = rational
    && let Some(&(p, q)) = rational.first()
    && (p.abs(), q) != (1, 1)
    && rational.iter().all(|r| r.0.abs() == p.abs() && r.1 == q)
    && parts.len() > 1
  {
    front = eval(&pow2(make_rational(p.abs(), q), id_expr(n)));
    for (_, b) in &mut parts {
      *b = ev(
        "PowerExpand$Inner",
        vec![eval(&div2(b.clone(), front.clone()))],
      );
      if contains_infinity_or_power(b, p.abs(), n) {
        return None;
      }
    }
  }
  let numbers: Option<Vec<(i128, i128)>> =
    parts.iter().map(|(c, _)| expr_to_rational(c)).collect();
  let Some(numbers) = numbers else {
    // Conjugates: `c (r^n - s^n)`.
    if let [(c, x), (d, y)] = &parts[..]
      && is_zero(&simplify(plus2(c.clone(), d.clone())))
    {
      return Some(eval(&times2(c.clone(), minus2(x.clone(), y.clone()))));
    }
    let sum = plus(parts.into_iter().map(|(c, b)| times2(c, b)).collect());
    let whole = expand(times2(front, sum));
    return Some(
      if crate::functions::polynomial_ast::is_polynomial(&whole, n) {
        together(whole)
      } else {
        simplify(whole)
      },
    );
  };
  let shared = numbers.iter().fold(0, |g, c| gcd_i128(g, c.0.abs()));
  let denominator = numbers.iter().fold(1, |l, c| l / gcd_i128(l, c.1) * c.1);
  // A sum without a plain number starts with a positive term.
  let plain = parts.iter().any(|(_, b)| as_int(b) == Some(1));
  let whole: Vec<Expr> = parts
    .iter()
    .zip(&numbers)
    .map(|((_, b), c)| {
      times2(int(c.0 / shared * (denominator / c.1)), b.clone())
    })
    .collect();
  let sum = eval(&plus(whole));
  let first = collect_additive_terms(&sum);
  let (shared, sum) = if parts.len() > 1
    && !plain
    && shared > 1
    && first.first().is_some_and(|t| strip_negation(t).is_some())
  {
    (-shared, expand(neg(sum)))
  } else {
    (shared, sum)
  };
  let sum = powers_with_numbers(&sum);
  Some(eval(&times(vec![
    make_rational(shared, denominator),
    front,
    sum,
  ])))
}

fn contains_infinity_or_power(e: &Expr, size: i128, n: &str) -> bool {
  collect_multiplicative_factors(e).iter().any(|f| {
    as_power(f).is_some_and(|(b, x)| {
      contains_var(&x, n) && as_int(&b).is_some_and(|b| b.abs() == size)
    })
  })
}

/// `6 2^n` as `3 2^(1 + n)` in the terms of a sum.
fn powers_with_numbers(sum: &Expr) -> Expr {
  let terms = collect_additive_terms(sum)
    .into_iter()
    .map(|t| {
      let factors = collect_multiplicative_factors(&t);
      let (mut number, mut rest) = (1, Vec::new());
      for f in factors {
        match as_int(&f) {
          Some(k) => number *= k,
          None => rest.push(f),
        }
      }
      for f in &mut rest {
        if let Some((b, e)) = as_power(f)
          && let Some(base) = as_int(&b)
          && base > 1
        {
          let mut k = 0;
          while number % base == 0 {
            number /= base;
            k += 1;
          }
          *f = eval(&pow2(b, plus2(int(k), e)));
        }
      }
      rest.push(int(number));
      eval(&times(rest))
    })
    .collect();
  eval(&plus(terms))
}

/// The solution with a condition: a polynomial over its denominator, anything
/// else simplified.
fn tidy(e: &Expr, n: &str) -> Expr {
  let e = expand(e.clone());
  if crate::functions::polynomial_ast::is_polynomial(&e, n) {
    return together(e);
  }
  let simplified = simplify(e.clone());
  let whole = together(e);
  let size =
    |e: &Expr| as_int(&ev("LeafCount", vec![e.clone()])).unwrap_or(i128::MAX);
  if size(&whole) < size(&simplified) {
    whole
  } else {
    simplified
  }
}
