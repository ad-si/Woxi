//! `∫ x^m Cos[a/x + b] dx` and `∫ x^m Sin[a/x + b] dx` for whole `m >= -1`.
//!
//! Integrating by parts lowers the power by one and swaps sine and cosine,
//! down to `x^-1`, which gives a cosine and a sine integral of `a/x`.

use crate::functions::math_ast::{expr_to_rational, make_rational};
use crate::functions::polynomial_ast::collect_multiplicative_factors;
use crate::functions::symbolic_sums::linear;
use crate::helpers::*;
use crate::syntax::Expr;

/// `c a^power_of_a x^power_of_x` times a cosine or sine.
struct Part {
  c: (i128, i128),
  power_of_a: i128,
  power_of_x: i128,
  sine: bool,
}

fn eval(e: &Expr) -> Option<Expr> {
  crate::evaluator::evaluate_expr_to_expr(e).ok()
}

fn gcd(a: i128, b: i128) -> i128 {
  crate::functions::math_ast::gcd_i128(a, b)
}

/// The greatest rational that divides all of `values` to integers.
fn content(values: impl Iterator<Item = (i128, i128)>) -> Option<(i128, i128)> {
  values
    .into_iter()
    .try_fold((0i128, 1i128), |(n, d), (p, q)| {
      let common = (d / gcd(d, q)).checked_mul(q)?;
      let n = n.checked_mul(common / d)?;
      let p = p.checked_mul(common / q)?;
      Some((gcd(n.abs(), p.abs()), common))
    })
}

/// The argument `a/x + b` and `m`, with whether the wave is a sine, and the
/// constant factors.
fn wave(f: &Expr, var: &str) -> Option<(Expr, i128, bool, Vec<Expr>)> {
  let mut power = 0;
  let mut constants = Vec::new();
  let mut found = None;
  for factor in collect_multiplicative_factors(f) {
    match &factor {
      constant
        if crate::functions::calculus_ast::is_constant_wrt(constant, var) =>
      {
        constants.push(constant.clone());
      }
      Expr::Identifier(v) if v == var => power += 1,
      Expr::FunctionCall { name, args }
        if matches!(name.as_str(), "Sin" | "Cos")
          && args.len() == 1
          && found.is_none() =>
      {
        found = Some((args[0].clone(), name == "Sin"));
      }
      _ => match crate::functions::symbolic_sums::as_power(&factor)? {
        (Expr::Identifier(ref v), Expr::Integer(k)) if v == var => power += k,
        _ => return None,
      },
    }
  }
  let (argument, sine) = found?;
  Some((argument, power, sine, constants))
}

pub(crate) fn integrate_reciprocal_wave(f: &Expr, var: &str) -> Option<Expr> {
  let (argument, m, sine, mut constants) = wave(f, var)?;
  if !(-1..=40).contains(&m) {
    return None;
  }
  let x = || id_expr(var);
  // `a/x + b` is `a u + b` for `x = 1/u`.
  let inverted = eval(&crate::syntax::substitute_variable(
    &argument,
    var,
    &pow2(x(), Expr::Integer(-1)),
  ))?;
  let (a, b) = linear(&inverted, var)?;
  if matches!(a, Expr::Integer(0)) {
    return None;
  }
  let shifted = !matches!(b, Expr::Integer(0));
  // (Without a shift the two lowest powers have their own rules.)
  if !shifted && m < 2 {
    return None;
  }
  // `a` as an integer times a symbol.
  let (numbers, symbols): (Vec<Expr>, Vec<Expr>) =
    collect_multiplicative_factors(&a)
      .into_iter()
      .partition(|e| expr_to_rational(e).is_some());
  let Expr::Integer(whole) = eval(&times(numbers))? else {
    return None;
  };
  let symbolic = !symbols.is_empty();
  let symbol = times(symbols);

  let mut parts = Vec::new();
  let (mut c, mut power_of_a, mut now_sine) = ((1, 1), 0, sine);
  let scale = |c: (i128, i128), n: i128, d: i128| {
    let (n, d) = (c.0.checked_mul(n)?, c.1.checked_mul(d)?);
    let g = gcd(n.abs(), d.abs()).max(1);
    Some((n / g, d / g))
  };
  for k in (1..=m + 1).rev() {
    parts.push(Part {
      c: scale(c, 1, k)?,
      power_of_a,
      power_of_x: k,
      sine: now_sine,
    });
    c = scale(c, if now_sine { 1 } else { -1 }, k)?;
    c = scale(c, whole, 1)?;
    if symbolic {
      power_of_a += 1;
    }
    now_sine = !now_sine;
  }
  let divisor = content(parts.iter().map(|p| p.c).chain(std::iter::once(c)))?;
  let over = |c: (i128, i128)| scale(c, divisor.1, divisor.0);
  let factor = |c: (i128, i128), power_of_a: i128| {
    times2(
      make_rational(c.0, c.1),
      pow2(symbol.clone(), Expr::Integer(power_of_a)),
    )
  };

  let shown = if matches!(b, Expr::Integer(_)) && (!symbolic || whole == 1) {
    eval(&call1("Together", argument.clone()))?
  } else {
    argument.clone()
  };
  let trig =
    |sine: bool, at: &Expr| call1(if sine { "Sin" } else { "Cos" }, at.clone());
  let mut inside = Vec::new();
  if shifted {
    for p in &parts {
      inside.push(times(vec![
        factor(over(p.c)?, p.power_of_a),
        pow2(x(), Expr::Integer(p.power_of_x - 1)),
        trig(p.sine, &shown),
      ]));
    }
  } else {
    for sine in [false, true] {
      let own: Vec<&Part> = parts.iter().filter(|p| p.sine == sine).collect();
      let Some(last) = own.last() else { continue };
      let (low_x, low_a) = (last.power_of_x, own[0].power_of_a);
      let scaled: Vec<(i128, i128)> =
        own.iter().map(|p| over(p.c)).collect::<Option<_>>()?;
      let mut common = content(scaled.iter().copied())?;
      // A sum that starts and ends with a negative term gives up its sign
      // to a number or a symbol in front, and so does one that starts with
      // such a term to a lone symbol.
      let first = scaled.last()?.0 < 0;
      let last_too = scaled[0].0 < 0;
      let lone_symbol = low_a == 1 && low_x == 1 && common == (1, 1);
      let factored = (low_a > 0) != (common != (1, 1));
      if first && (last_too && factored || lone_symbol) {
        common.0 = -common.0;
      }
      let terms = own
        .iter()
        .zip(&scaled)
        .map(|(p, c)| {
          Some(times2(
            factor(scale(*c, common.1, common.0)?, p.power_of_a - low_a),
            pow2(x(), Expr::Integer(p.power_of_x - low_x)),
          ))
        })
        .collect::<Option<Vec<_>>>()?;
      inside.push(times(vec![
        factor(common, low_a),
        pow2(x(), Expr::Integer(low_x - 1)),
        plus(terms),
        trig(sine, &shown),
      ]));
    }
  }

  // `∫ Cos[a/x + b]/x dx` is `-Cos[b] Ci(a/x) + Sin[b] Si(a/x)`.
  let tail = factor(over(c)?, power_of_a);
  let small = eval(&div2(a.clone(), x()))?;
  let even = if whole < 0 {
    eval(&neg1(small.clone()))?
  } else {
    small.clone()
  };
  let sign = Expr::Integer(if now_sine { -1 } else { 1 });
  let mut sum = vec![
    times(vec![
      Expr::Integer(-1),
      tail.clone(),
      trig(now_sine, &b),
      call1("CosIntegral", even),
    ]),
    times(vec![
      sign,
      tail,
      trig(!now_sine, &b),
      call1("SinIntegral", small),
    ]),
  ];
  if m >= 0 {
    sum.push(times2(x(), plus(inside)));
  }
  constants.push(make_rational(divisor.0, divisor.1));
  constants.push(plus(sum));
  eval(&times(constants))
}
