//! Laplace transforms without an entry in the table of
//! `calculus_functions.rs`: products of waves, quotients by `t`, functions
//! with an elementary derivative, and the integral itself. And the inverse
//! transforms of repeated quadratic factors and of a few transcendental
//! functions.

use crate::functions::dsolve_tools::{
  coefficients, ev, eval, exponential, is_zero, mentions_head, simplify,
  together,
};
use crate::functions::polynomial_ast::{
  collect_additive_terms, collect_multiplicative_factors, contains_var,
  is_polynomial,
};
use crate::functions::symbolic_sums::{as_int, as_power, linear};
use crate::helpers::*;
use crate::syntax::{Expr, map_children, substitute_variable};

const S: &str = "s$Laplace";

fn int(n: i128) -> Expr {
  Expr::Integer(n)
}

fn neg(e: Expr) -> Expr {
  times2(int(-1), e)
}

fn unary<'a>(e: &'a Expr, head: &str) -> Option<&'a Expr> {
  match e {
    Expr::FunctionCall { name, args } if name == head && args.len() == 1 => {
      Some(&args[0])
    }
    _ => None,
  }
}

/// `c/(b + a t^2)` for positive rational `a` and `b`, by the integrals of the
/// sine and cosine at `Sqrt[b/a] s`.
fn of_quadratic_reciprocal(f: &Expr, t: &str) -> Option<Expr> {
  let (dependent, mut constants): (Vec<Expr>, Vec<Expr>) =
    collect_multiplicative_factors(f)
      .into_iter()
      .partition(|e| contains_var(e, t));
  let [factor] = dependent.as_slice() else {
    return None;
  };
  let (base, Expr::Integer(-1)) = as_power(factor)? else {
    return None;
  };
  let quadratic = coefficients(&base, t)?;
  let [b, linear, a] = quadratic.as_slice() else {
    return None;
  };
  let positive = |e: &Expr| {
    crate::functions::math_ast::expr_to_rational(e).is_some_and(|(n, _)| n > 0)
  };
  if !positive(a) || !positive(b) || !is_zero(linear) {
    return None;
  }
  let root = eval(&call1("Sqrt", div2(b.clone(), a.clone())));
  let at = eval(&times2(root.clone(), id_expr(S)));
  let sine = times2(call1("CosIntegral", at.clone()), call1("Sin", at.clone()));
  let cosine = times2(
    call1("Cos", at.clone()),
    plus2(const_expr("Pi"), times2(int(-2), call1("SinIntegral", at))),
  );
  if matches!((a, &root), (Expr::Integer(1), Expr::Integer(1))) {
    constants.push(plus2(sine, div2(cosine, int(2))));
  } else {
    constants.push(pow2(times(vec![int(2), a.clone(), root]), int(-1)));
    constants.push(plus2(times2(int(2), sine), cosine));
  }
  Some(times(constants))
}

/// `E^(k t) g[t]` for a reciprocal quadratic `g`: its transform at `s - k`.
/// A sum with such terms is transformed by its terms.
fn of_shifted_reciprocal(f: &Expr, t: &str) -> Option<Expr> {
  let terms = crate::functions::polynomial_ast::collect_additive_terms(f);
  if terms.len() > 1 {
    terms
      .iter()
      .any(|term| {
        of_quadratic_reciprocal(term, t)
          .or_else(|| of_shifted_reciprocal(term, t))
          .is_some()
      })
      .then_some(())?;
    let parts: Vec<Expr> = terms
      .iter()
      .map(|term| {
        ev(
          "LaplaceTransform",
          vec![term.clone(), id_expr(t), id_expr(S)],
        )
      })
      .collect();
    return (!parts.iter().any(|p| mentions_head(p, "LaplaceTransform")))
      .then(|| plus(parts));
  }
  let (exponentials, rest): (Vec<Expr>, Vec<Expr>) =
    collect_multiplicative_factors(f)
      .into_iter()
      .partition(|e| {
        contains_var(e, t)
          && as_power(e)
            .is_some_and(|(b, _)| matches!(&b, Expr::Constant(c) if c == "E"))
      });
  let [exponential] = exponentials.as_slice() else {
    return None;
  };
  let exponent = as_power(exponential)?.1;
  let [shift, rate] = &coefficients(&exponent, t)?[..] else {
    return None;
  };
  is_zero(shift).then_some(())?;
  let value = of_quadratic_reciprocal(&times(rest), t)?;
  let at = plus2(id_expr(S), neg(rate.clone()));
  Some(eval(&substitute_variable(&value, S, &at)))
}

/// The transform of `f` at `s`, `None` where none is known.
pub(crate) fn transform(f: &Expr, t: &str, s: &Expr) -> Option<Expr> {
  let value = of_quadratic_reciprocal(f, t)
    .or_else(|| of_shifted_reciprocal(f, t))
    .or_else(|| over_variable(f, t))
    .or_else(|| of_tables(f, t))
    .or_else(|| by_integral(f, t))
    .or_else(|| by_derivative(f, t))?;
  let value = eval(&substitute_variable(&value, S, s));
  // (At a number the digammas are elementary.)
  Some(
    if crate::functions::math_ast::expr_to_rational(s).is_some()
      && mentions_head(&value, "PolyGamma")
    {
      let known = eval(&call1("FunctionExpand", value.clone()));
      if mentions_head(&known, "PolyGamma") {
        value
      } else {
        eval(&call1("Expand", call1("PowerExpand", known)))
      }
    } else {
      value
    },
  )
}

/// `c f[a t]` as `(c, a)` for `f == head`.
fn scaled(e: &Expr, head: &str, t: &str) -> Option<Expr> {
  let (a, b) = linear(unary(e, head)?, t)?;
  is_zero(&b).then_some(a)
}

/// `Σ c g[a t]/t` for exponentials and waves whose sum vanishes at 0:
/// `-c Log[s - a]`, `-c Log[s^2 + a^2]/2` and `c ArcTan[a/s]`.
fn over_variable(f: &Expr, t: &str) -> Option<Expr> {
  let s = || id_expr(S);
  let whole = eval(&times2(f.clone(), id_expr(t)));
  if collect_multiplicative_factors(f)
    .iter()
    .all(|g| as_power(g).is_none_or(|(b, _)| !contains_var(&b, t)))
    && !contains_var(&ev("Denominator", vec![f.clone()]), t)
  {
    return None;
  }
  let reduced = ev("Expand", vec![ev("TrigReduce", vec![whole])]);
  let (mut at_zero, mut waves) = (Vec::new(), Vec::new());
  // `(c, q)` for `c Log[q]`, by the kind of the term.
  let mut exponentials: Vec<(Expr, Expr)> = Vec::new();
  let mut cosines: Vec<(Expr, Expr)> = Vec::new();
  let mut constant = Vec::new();
  for term in collect_additive_terms(&reduced) {
    let (free, moving): (Vec<Expr>, Vec<Expr>) =
      collect_multiplicative_factors(&term)
        .into_iter()
        .partition(|g| !contains_var(g, t));
    let c = eval(&times(free));
    let [g] = &moving[..] else {
      if moving.is_empty() {
        at_zero.push(c.clone());
        constant.push(c);
        continue;
      }
      return None;
    };
    if let Some(a) = scaled(g, "Sin", t) {
      waves.push(times2(c, call1("ArcTan", div2(a, s()))));
    } else if let Some(a) = scaled(g, "Sinh", t) {
      waves.push(times2(c, call1("ArcTanh", div2(a, s()))));
    } else if let Some(a) = scaled(g, "Cos", t) {
      at_zero.push(c.clone());
      cosines.push((c, plus2(pow2(s(), int(2)), pow2(a, int(2)))));
    } else if let Some(a) = scaled(g, "Cosh", t) {
      at_zero.push(c.clone());
      cosines.push((c, minus2(pow2(s(), int(2)), pow2(a, int(2)))));
    } else {
      let (base, e) = as_power(g)?;
      if !matches!(&base, Expr::Constant(c) | Expr::Identifier(c) if c == "E") {
        return None;
      }
      let (a, b) = linear(&e, t)?;
      if !is_zero(&b) {
        return None;
      }
      at_zero.push(c.clone());
      exponentials.push((c, minus2(s(), a)));
    }
  }
  if !is_zero(&simplify(plus(at_zero))) {
    return None;
  }
  let constant = eval(&plus(constant));
  if !is_zero(&constant) {
    if cosines.is_empty() {
      exponentials.push((constant, s()));
    } else {
      cosines.push((constant, pow2(s(), int(2))));
    }
  }
  let half = crate::functions::math_ast::make_rational(1, 2);
  let mut terms = waves;
  let numeric = exponentials.iter().all(|(_, q)| {
    crate::functions::math_ast::try_eval_to_f64(&substitute_variable(
      q,
      S,
      &int(0),
    ))
    .is_some()
  });
  if numeric {
    terms.extend(joined(&exponentials));
  } else {
    for part in &exponentials {
      terms.extend(joined(std::slice::from_ref(part)));
    }
  }
  terms.extend(
    joined(&cosines)
      .into_iter()
      .map(|l| times2(half.clone(), l)),
  );
  if terms.is_empty() {
    return None;
  }
  Some(together(plus(terms)))
}

/// `-Σ c Log[q]`, as a single logarithm for two opposite coefficients.
fn joined(parts: &[(Expr, Expr)]) -> Vec<Expr> {
  if let [(c, p), (d, q)] = parts
    && is_zero(&simplify(plus2(c.clone(), d.clone())))
  {
    let positive = crate::functions::math_ast::strip_negation(c).is_none();
    let (c, p, q) = if positive { (c, p, q) } else { (d, q, p) };
    // (`(1 + s)/s` is `1 + s^(-1)`.)
    let ratio = if is_zero(&eval(&substitute_variable(p, S, &int(0)))) {
      ev("Expand", vec![div2(q.clone(), p.clone())])
    } else {
      div2(q.clone(), p.clone())
    };
    return vec![times2(c.clone(), call1("Log", ratio))];
  }
  parts
    .iter()
    .map(|(c, q)| neg(times2(c.clone(), call1("Log", q.clone()))))
    .collect()
}

/// Functions of `Sqrt[t]`, `1/(a + t)` and the exponential integral.
fn of_tables(f: &Expr, t: &str) -> Option<Expr> {
  let s = || id_expr(S);
  let half = || crate::functions::math_ast::make_rational(1, 2);
  let (free, moving): (Vec<Expr>, Vec<Expr>) =
    collect_multiplicative_factors(f)
      .into_iter()
      .partition(|g| !contains_var(g, t));
  let scale = |value: Expr| {
    let mut factors = free.clone();
    factors.push(value);
    Some(eval(&times(factors)))
  };
  // `a Sqrt[t]`.
  let root = |e: &Expr| -> Option<Expr> {
    let a = eval(&div2(e.clone(), call1("Sqrt", id_expr(t))));
    (!contains_var(&a, t)).then_some(a)
  };
  let decay = |a: &Expr| {
    exponential(neg(div2(pow2(a.clone(), int(2)), times2(int(4), s()))))
  };
  // `Tanh[a t]`, `Sech[a t]` and `1/(1 + E^(a t))`.
  if let [g] = &moving[..] {
    let psi = |n: i128, a: &Expr| {
      let four = times2(int(4), a.clone());
      let place = if crate::functions::math_ast::try_eval_to_f64(a).is_some() {
        call1(
          "Together",
          div2(plus2(times2(int(n), a.clone()), s()), four),
        )
      } else if n <= 1 {
        div2(plus2(times2(int(n), a.clone()), s()), four)
      } else {
        div2(plus2(int(n), div2(s(), a.clone())), int(4))
      };
      call("PolyGamma", vec![int(0), place])
    };
    let number = |a: &Expr| {
      crate::functions::math_ast::expr_to_rational(a)
        .is_some_and(|(n, _)| n > 0)
        || matches!(a, Expr::Identifier(_))
    };
    if let Some(a) = scaled(g, "Tanh", t).filter(number) {
      let twice = times2(int(2), a.clone());
      if matches!(a, Expr::Identifier(_)) {
        let top = plus(vec![
          neg(twice.clone()),
          neg(times2(s(), psi(0, &a))),
          times2(s(), psi(2, &a)),
        ]);
        return scale(div2(top, times2(twice, s())));
      }
      let top = plus(vec![
        neg(div2(twice.clone(), s())),
        neg(psi(0, &a)),
        psi(2, &a),
      ]);
      return scale(div2(top, twice));
    }
    if let Some(a) = scaled(g, "Sech", t).filter(number) {
      let top = plus2(neg(psi(1, &a)), psi(3, &a));
      return scale(div2(top, times2(int(2), a)));
    }
    if let Some((base, Expr::Integer(-1))) = as_power(g)
      && let [one, power] = &collect_additive_terms(&base)[..]
      && matches!(one, Expr::Integer(1))
      && let Some((e, exponent)) = as_power(power)
      && matches!(&e, Expr::Constant(c) | Expr::Identifier(c) if c == "E")
      && let Some((a, b)) = linear(&exponent, t)
      && is_zero(&b)
      && let Expr::Integer(a @ 1..) = a
    {
      let number = |n: i128| {
        call1(
          "HarmonicNumber",
          call1("Together", div2(plus2(int(n), s()), int(2 * a))),
        )
      };
      let top = plus2(neg(number(-a)), number(0));
      return scale(div2(top, int(2 * a)));
    }
  }
  match &moving[..] {
    [g] => {
      if let Some(a) = unary(g, "Sin").and_then(root) {
        return scale(times(vec![
          a.clone(),
          half(),
          call1("Sqrt", const_expr("Pi")),
          decay(&a),
          pow2(s(), crate::functions::math_ast::make_rational(-3, 2)),
        ]));
      }
      if let Some(a) = unary(g, "Erf").and_then(root) {
        let square = pow2(a.clone(), int(2));
        return scale(times(vec![
          a,
          pow2(s(), int(-1)),
          pow2(plus2(square, s()), neg(half())),
        ]));
      }
      if let Expr::FunctionCall { name, args } = g
        && name == "BesselJ"
        && let [n, x] = &args[..]
        && is_zero(n)
        && let Some(a) = root(x)
      {
        return scale(div2(decay(&a), s()));
      }
      let (base, e) = as_power(g)?;
      if as_int(&e) == Some(-1) {
        let (a, b) = linear(&base, t)?;
        let start = eval(&div2(b, a.clone()));
        if crate::functions::math_ast::try_eval_to_f64(&start)
          .is_some_and(|x| x > 0.0)
        {
          let at = times2(start, s());
          return scale(neg(times(vec![
            pow2(a, int(-1)),
            exponential(at.clone()),
            call1("ExpIntegralEi", neg(at)),
          ])));
        }
      }
      None
    }
    [g, h] => {
      let (g, h) = if unary(g, "Cos").is_some() {
        (g, h)
      } else {
        (h, g)
      };
      let a = unary(g, "Cos").and_then(root)?;
      let r = eval(&times2(h.clone(), call1("Sqrt", id_expr(t))));
      if as_int(&r) != Some(1) {
        return None;
      }
      scale(times(vec![
        call1("Sqrt", const_expr("Pi")),
        decay(&a),
        pow2(s(), neg(half())),
      ]))
    }
    _ => None,
  }
}

/// `∫_0^∞ f E^(-s t) dt`, for an `s` where it converges.
fn by_integral(f: &Expr, t: &str) -> Option<Expr> {
  let mut calls = Vec::new();
  undefined_calls(f, t, &mut calls);
  if !calls.is_empty() || mentions_head(f, "BesselI") {
    return None;
  }
  let s = || id_expr(S);
  let integrand = eval(&times2(
    f.clone(),
    exponential(neg(times2(s(), id_expr(t)))),
  ));
  let range = Expr::List(vec![id_expr(t), int(0), id_expr("Infinity")].into());
  let positive = call("Greater", vec![s(), int(0)]);
  let value = crate::quietly(|| {
    ev(
      "Integrate",
      vec![
        integrand,
        range,
        rule_expr(id_expr("Assumptions"), positive.clone()),
      ],
    )
  });
  let value = match &value {
    Expr::FunctionCall { name, args }
      if name == "ConditionalExpression" && args.len() == 2 =>
    {
      args[0].clone()
    }
    _ => value,
  };
  if [
    "Integrate",
    "Limit",
    "Sum",
    "DirectedInfinity",
    "Piecewise",
    "ConditionalExpression",
  ]
  .iter()
  .any(|h| mentions_head(&value, h))
    || mentions_symbol(&value, &["Infinity", "ComplexInfinity"])
    || mentions_symbol(&value, &["Indeterminate"])
    || contains_var(&value, t)
    || is_zero(&value)
  {
    return None;
  }
  Some(formed(&value, f, t))
}

fn undefined_calls(e: &Expr, t: &str, out: &mut Vec<Expr>) {
  crate::functions::calculus_ast::collect_unknown_function_calls(e, t, out);
}

fn mentions_symbol(e: &Expr, symbols: &[&str]) -> bool {
  matches!(e, Expr::Identifier(s) | Expr::Constant(s)
    if symbols.contains(&s.as_str()))
    || crate::syntax::expr_children(e)
      .into_iter()
      .any(|c| mentions_symbol(c, symbols))
}

/// The value of the integral in the form of a transform: `Erfc` instead of
/// `Erf`, powers of `s` joined, a quotient of expanded polynomials or, where
/// it is a derivative of one, of factored ones.
fn formed(value: &Expr, f: &Expr, t: &str) -> Expr {
  let value = ev("PowerExpand$Inner", vec![value.clone()]);
  if mentions_head(&value, "Erf") {
    let swapped = map_erf(&value);
    return simplify(ev("Expand", vec![swapped]));
  }
  let whole = together(value.clone());
  let numerator = ev("Numerator", vec![whole.clone()]);
  let denominator = ev("Denominator", vec![whole]);
  if is_polynomial(&numerator, S) && is_polynomial(&denominator, S) {
    let power = collect_multiplicative_factors(f).iter().any(|g| {
      matches!(g, Expr::Identifier(v) if v == t)
        || as_power(g)
          .is_some_and(|(b, _)| matches!(&b, Expr::Identifier(v) if v == t))
    });
    if power {
      let factored = ev("Factor", vec![div2(numerator, denominator)]);
      let kept = squares_kept(&factored);
      // Only a number and powers of `s` are in front of the numerator.
      let numerator = ev("Expand", vec![ev("Numerator", vec![kept.clone()])]);
      return eval(&div2(
        number_and_power_in_front(&numerator),
        ev("Denominator", vec![kept]),
      ));
    }
    return eval(&div2(
      ev("Expand", vec![numerator]),
      ev("Expand", vec![denominator]),
    ));
  }
  if mentions_head(&value, "Log") {
    // `-((-1 + EulerGamma + Log[s])/s^2)` with the sign inside.
    let sum = ev("Expand", vec![numerator]);
    if collect_additive_terms(&sum)
      .iter()
      .any(|x| crate::functions::math_ast::expr_to_rational(x).is_some())
    {
      return eval(&div2(sum, denominator));
    }
  }
  value
}

fn number_and_power_in_front(p: &Expr) -> Expr {
  let Some(all) = coefficients(p, S) else {
    return p.clone();
  };
  let low = all.iter().take_while(|c| is_zero(c)).count() as i128;
  let rest = ev("Expand", vec![div2(p.clone(), pow2(id_expr(S), int(low)))]);
  let parts = ev("FactorTermsList", vec![rest.clone()]);
  let (number, rest) = match &parts {
    Expr::List(parts) if parts.len() == 2 => {
      (parts[0].clone(), parts[1].clone())
    }
    _ => (int(1), rest),
  };
  times(vec![number, pow2(id_expr(S), int(low)), rest])
}

/// `(-1 + s)^2 (1 + s)^2` as `(-1 + s^2)^2`.
fn squares_kept(e: &Expr) -> Expr {
  let numerator = ev("Numerator", vec![e.clone()]);
  let mut rest: Vec<(Expr, i128)> = Vec::new();
  let mut out = Vec::new();
  for g in collect_multiplicative_factors(&ev("Denominator", vec![e.clone()])) {
    let (base, n) = as_power(&g).unwrap_or((g.clone(), int(1)));
    let Some(n) = as_int(&n) else {
      return e.clone();
    };
    if let Some(i) = rest.iter().position(|(b, m)| {
      let mirrored = eval(&substitute_variable(b, S, &neg(id_expr(S))));
      *m == n
        && (is_zero(&simplify(plus2(mirrored.clone(), base.clone())))
          || is_zero(&simplify(minus2(mirrored, base.clone()))))
    }) && collect_additive_terms(&base).len() == 2
    {
      let (b, _) = rest.remove(i);
      out.push(pow2(ev("Expand", vec![times2(b, base)]), int(n)));
    } else {
      rest.push((base, n));
    }
  }
  out.extend(rest.into_iter().map(|(b, n)| pow2(b, int(n))));
  eval(&div2(numerator, times(out)))
}

fn map_erf(e: &Expr) -> Expr {
  if let Some(x) = unary(e, "Erf") {
    return minus2(int(1), call1("Erfc", x.clone()));
  }
  map_children(e, &map_erf)
}

/// `(f[0] + L[f'])/s` for a function with an elementary derivative.
fn by_derivative(f: &Expr, t: &str) -> Option<Expr> {
  if ![
    "SinIntegral",
    "Erf",
    "Log",
    "FresnelS",
    "FresnelC",
    "ArcTan",
  ]
  .iter()
  .any(|h| mentions_head(f, h))
    || collect_multiplicative_factors(f)
      .iter()
      .filter(|g| contains_var(g, t))
      .count()
      != 1
  {
    return None;
  }
  let start = crate::quietly(|| eval(&substitute_variable(f, t, &int(0))));
  if mentions_head(&start, "DirectedInfinity")
    || mentions_symbol(
      &start,
      &["Infinity", "ComplexInfinity", "Indeterminate"],
    )
  {
    return None;
  }
  let slope = eval(&sinc_as_quotient(&ev("D", vec![f.clone(), id_expr(t)])));
  let whole = over_variable(&slope, t)
    .or_else(|| of_tables(&slope, t))
    .or_else(|| by_integral(&slope, t))?;
  // (`ArcTan[1/s]` is written `ArcCot[s]` here.)
  let whole = match unary(&whole, "ArcTan") {
    Some(x) => call1("ArcCot", pow2(x.clone(), int(-1))),
    None => whole,
  };
  Some(eval(&div2(plus2(start, whole), id_expr(S))))
}

fn sinc_as_quotient(e: &Expr) -> Expr {
  if let Some(x) = unary(e, "Sinc") {
    return div2(call1("Sin", x.clone()), x.clone());
  }
  map_children(e, &sinc_as_quotient)
}

// ─── Inverse transforms ─────────────────────────────────────────────────────

/// The inverse transform of `(A s + B)/(s^2 + p s + q)^k`, `k >= 2`, for a
/// `q - p^2/4` that is not negative for all we know.
///
/// With `f_1 = Sin[w t]/w` and `g_(k+1) = t f_k/(2 k)` for `s/(s^2 + w^2)^(k+1)`
/// the next one is `f_(k+1) = (f_k - g_(k+1)')/w^2`.
pub(crate) fn inverse_of_repeated_quadratic(
  numerator: &Expr,
  quadratic: &Expr,
  k: i128,
  s: &str,
  t: &str,
) -> Option<Expr> {
  let coefs = coefficients(quadratic, s)?;
  let [c, b, a] = &coefs[..] else { return None };
  let top = coefficients(numerator, s)?;
  if top.len() > 2 || !(2..=8).contains(&k) {
    return None;
  }
  let half =
    |e: Expr| times2(crate::functions::math_ast::make_rational(1, 2), e);
  let shift = eval(&neg(half(div2(b.clone(), a.clone()))));
  let square = together(minus2(
    div2(c.clone(), a.clone()),
    pow2(shift.clone(), int(2)),
  ));
  if crate::functions::math_ast::try_eval_to_f64(&square).map_or_else(
    || crate::functions::math_ast::strip_negation(&square).is_some(),
    |x| x <= 0.0,
  ) {
    return None;
  }
  let w = ev(
    "PowerExpand$Inner",
    vec![crate::functions::math_ast::make_sqrt(square.clone())],
  );
  let time = || id_expr(t);
  let mut f = eval(&div2(call1("Sin", times2(w.clone(), time())), w.clone()));
  let mut g = eval(&call1("Cos", times2(w, time())));
  for j in 1..k {
    g = eval(&times(vec![
      crate::functions::math_ast::make_rational(1, 2 * j),
      time(),
      f.clone(),
    ]));
    let slope = ev("D", vec![g.clone(), time()]);
    f = ev("Expand", vec![div2(minus2(f, slope), square.clone())]);
  }
  let zero = int(0);
  let slope = top.get(1).unwrap_or(&zero);
  let constant =
    plus2(top.first()?.clone(), times2(slope.clone(), shift.clone()));
  let oscillation =
    together(plus2(times2(slope.clone(), g), times2(constant, f)));
  Some(eval(&times(vec![
    exponential(times2(shift, time())),
    pow2(a.clone(), int(-k)),
    oscillation,
  ])))
}

/// Inverse transforms of some transcendental functions.
pub(crate) fn inverse_of_tables(f: &Expr, s: &str, t: &str) -> Option<Expr> {
  let time = || id_expr(t);
  let (free, moving): (Vec<Expr>, Vec<Expr>) =
    collect_multiplicative_factors(f)
      .into_iter()
      .partition(|g| !contains_var(g, s));
  let scale = |value: Expr| {
    let mut factors = free.clone();
    factors.push(value);
    Some(eval(&times(factors)))
  };
  let rational = crate::functions::math_ast::make_rational;
  let root_pi = || call1("Sqrt", const_expr("Pi"));
  let positive = |a: &Expr| {
    crate::functions::math_ast::try_eval_to_f64(a).map_or_else(
      || crate::functions::math_ast::strip_negation(a).is_none(),
      |x| x > 0.0,
    )
  };
  // `a` for `E^(-a Sqrt[s])`.
  let decay = |g: &Expr| -> Option<Expr> {
    let (base, e) = as_power(g)?;
    if !matches!(&base, Expr::Constant(c) | Expr::Identifier(c) if c == "E") {
      return None;
    }
    let a = eval(&neg(div2(e, call1("Sqrt", id_expr(s)))));
    (!contains_var(&a, s) && positive(&a)).then_some(a)
  };
  // `r` for `s^r`.
  let power_of_s = |g: &Expr| -> Option<(i128, i128)> {
    let (base, e) = as_power(g).unwrap_or((g.clone(), int(1)));
    matches!(&base, Expr::Identifier(v) if v == s)
      .then(|| crate::functions::math_ast::expr_to_rational(&e))
      .flatten()
  };
  let bell = |a: &Expr| {
    exponential(neg(div2(pow2(a.clone(), int(2)), times2(int(4), time()))))
  };
  match &moving[..] {
    [g] => {
      if let Some(q) = unary(g, "Log") {
        // `Log[p/q]` with factors `s + a`: `Σ ± E^(-a t)/t`.
        let whole = together(q.clone());
        let mut terms = Vec::new();
        let mut count = 0;
        for (part, sign) in [("Numerator", -1), ("Denominator", 1)] {
          let part = ev("Factor", vec![ev(part, vec![whole.clone()])]);
          for factor in collect_multiplicative_factors(&part) {
            let (base, n) =
              as_power(&factor).unwrap_or((factor.clone(), int(1)));
            let n = as_int(&n)?;
            count += sign * n;
            match &coefficients(&base, s)?[..] {
              [b, a] if as_int(a) == Some(1) => terms.push(times2(
                int(sign * n),
                exponential(neg(times2(b.clone(), time()))),
              )),
              [b, m, a]
                if as_int(a) == Some(1) && is_zero(m) && positive(b) =>
              {
                count += sign * n;
                terms.push(times2(
                  int(2 * sign * n),
                  call1(
                    "Cos",
                    times2(
                      ev(
                        "PowerExpand$Inner",
                        vec![crate::functions::math_ast::make_sqrt(b.clone())],
                      ),
                      time(),
                    ),
                  ),
                ));
              }
              _ => return None,
            }
          }
        }
        if count != 0 {
          return None;
        }
        return scale(div2(eval(&plus(terms)), time()));
      }
      if let Some(q) = unary(g, "ArcTan") {
        let a = eval(&times2(q.clone(), id_expr(s)));
        if contains_var(&a, s) {
          return None;
        }
        return scale(div2(call1("Sin", times2(a, time())), time()));
      }
      if let Some(a) = decay(g) {
        return scale(times(vec![
          a.clone(),
          rational(1, 2),
          bell(&a),
          pow2(root_pi(), int(-1)),
          pow2(time(), rational(-3, 2)),
        ]));
      }
      let (base, e) = as_power(g)?;
      let order = eval(&neg(e));
      if contains_var(&order, s)
        || crate::functions::math_ast::expr_to_rational(&order).is_some()
      {
        return None;
      }
      let (a, b) = linear(&base, s)?;
      if as_int(&a) != Some(1) {
        return None;
      }
      scale(times(vec![
        pow2(time(), plus2(int(-1), order.clone())),
        exponential(neg(times2(b, time()))),
        pow2(call1("Gamma", order), int(-1)),
      ]))
    }
    [g, h] => {
      for (g, h) in [(g, h), (h, g)] {
        let Some(r) = power_of_s(h) else { continue };
        if let Some(a) = decay(g) {
          return match r {
            (-1, 1) => scale(call1(
              "Erfc",
              div2(a, times2(int(2), call1("Sqrt", time()))),
            )),
            (-1, 2) => {
              scale(div2(bell(&a), times2(root_pi(), call1("Sqrt", time()))))
            }
            _ => None,
          };
        }
        // `1/(Sqrt[s] (s - a))`.
        let (base, e) = as_power(g)?;
        if r == (-1, 2)
          && as_int(&e) == Some(-1)
          && let Some((one, b)) = linear(&base, s)
          && as_int(&one) == Some(1)
        {
          let a = eval(&neg(b));
          if !positive(&a) || is_zero(&a) {
            return None;
          }
          let root = eval(&crate::functions::math_ast::make_sqrt(a.clone()));
          return scale(times(vec![
            exponential(times2(a, time())),
            call1("Erf", times2(root.clone(), call1("Sqrt", time()))),
            pow2(root, int(-1)),
          ]));
        }
      }
      None
    }
    _ => None,
  }
}
