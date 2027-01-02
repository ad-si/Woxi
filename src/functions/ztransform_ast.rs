//! ZTransform[expr, n, z] for sequences of the form c·n^k·a^n (and a^n/n!).
//!
//! The closed forms use the Eulerian polynomials A_k:
//!   Z{n^k a^n}(z) = z·E_k(a, z) / (z − a)^(k+1)
//! with E_0 = 1, E_1 = a, E_2 = a(a + z), E_3 = a(a² + 4az + z²),
//! E_4 = a(a³ + 11a²z + 11az² + z³).
//!
//! The result is constructed structurally (not via the generic simplifier)
//! so the printed output matches wolframscript's normalization exactly:
//! integer bases use the (-a + z)^(k+1) denominator, rational bases clear
//! denominators (and flip even powers to a positive constant term, e.g.
//! (1 - 3*z)^2), and symbolic bases keep (a - z)^(k+1) with an overall
//! minus sign for even k.

use super::*;
use crate::functions::calculus_ast::is_constant_wrt;
use crate::functions::math_ast::{gcd_i128, rat_reduce};

pub fn z_transform_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  // A number is no index, and a string is one that nothing depends on.
  match args {
    [_, Expr::Identifier(unit), _] if unit == "I" => {
      return Ok(unevaluated("ZTransform", args));
    }
    [f, Expr::String(_), point] => {
      let index = id_expr("System`Private`n");
      return z_transform_ast(&[f.clone(), index, point.clone()]);
    }
    _ => {}
  }
  // At anything but a symbol of its own, the transform is the one at a
  // symbol with the point put in its place.
  if let [f, n @ Expr::Identifier(index), point] = args
    && (!matches!(point, Expr::Identifier(_))
      || !is_constant_wrt(f, &expr_to_string(point)))
    && !matches!(point, Expr::List(_) | Expr::String(_) | Expr::Rule { .. })
    && !matches!(point, Expr::Identifier(z) if z == index)
  {
    let symbol = "System`Private`z";
    let general = z_transform_ast(&[f.clone(), n.clone(), id_expr(symbol)])?;
    return if is_z_transform(&general) {
      Ok(unevaluated("ZTransform", args))
    } else {
      crate::evaluator::evaluate_expr_to_expr(
        &crate::syntax::substitute_variable(&general, symbol, point),
      )
    };
  }
  let known = known_z_transform(args)?;
  if !is_z_transform(&known) {
    // (`Sin[Pi/2]` in it has a value.)
    return if ["Sin", "Cos"]
      .iter()
      .any(|h| crate::functions::dsolve_tools::mentions_head(&known, h))
    {
      crate::evaluator::evaluate_expr_to_expr(&known)
    } else {
      Ok(known)
    };
  }
  if let [f, Expr::Identifier(n), Expr::Identifier(z)] = args
    && n != z
    && let Some(result) = general_z_transform(f, n, z)
  {
    return Ok(expand_numerator_cofactor(&result));
  }
  if let [f, Expr::Identifier(n), Expr::Identifier(z)] = args
    && n != z
    && !crate::syntax::contains_inexact(f)
    && let Some(result) = crate::functions::ztransform_rules::transform(f, n, z)
  {
    return Ok(expand_numerator_cofactor(&result));
  }
  Ok(known)
}

fn is_z_transform(e: &Expr) -> bool {
  matches!(e, Expr::FunctionCall { name, .. } if name == "ZTransform")
}

/// The transform by its linearity and the rule
/// `Z{a^n f[n]}(z) = Z{f[n]}(z/a)`.
fn general_z_transform(f: &Expr, n: &str, z: &str) -> Option<Expr> {
  use crate::functions::integrate_kernels::{evaluate, linear};
  use crate::functions::polynomial_ast::{
    collect_additive_terms, collect_multiplicative_factors,
  };
  if !is_constant_wrt(f, z) {
    return None;
  }
  let z_expr = id_expr(z);
  let transform = |e: &Expr| {
    let result =
      z_transform_ast(&[e.clone(), id_expr(n), z_expr.clone()]).ok()?;
    (!is_z_transform(&result)).then_some(result)
  };
  let expanded = evaluate(&call1("Expand", f.clone()));
  let terms = collect_additive_terms(&expanded);
  if terms.len() > 1 {
    let sum = terms.iter().map(transform).collect::<Option<Vec<_>>>()?;
    let sum = plus(sum);
    // One fraction for numbers; symbols stay with their terms.
    let variables = evaluate(&call1("Variables", sum.clone()));
    let only_z = matches!(&variables, Expr::List(v) if v.len() == 1);
    let combine = if only_z { "Factor" } else { "Simplify" };
    return Some(evaluate(&call1(combine, sum)));
  }

  // `c b^(k n + m) rest`
  let mut constant = Vec::new();
  let mut bases = Vec::new();
  let mut rest = Vec::new();
  for factor in split_quotient(&expanded) {
    if is_constant_wrt(&factor, n) {
      constant.push(factor);
      continue;
    }
    if let Some((base, exponent)) = as_power(&factor)
      && is_constant_wrt(&base, n)
      && let Some((slope, offset)) = linear(&exponent, n)
    {
      bases.push(pow(base.clone(), slope));
      constant.push(pow(base, offset));
      continue;
    }
    rest.push(factor);
  }
  let constant = evaluate(&times(constant));
  let base = evaluate(&times(bases));
  let rest = evaluate(&times(rest));
  let scaled = |value: Expr| Some(evaluate(&times2(constant.clone(), value)));
  let one = |e: &Expr| matches!(e, Expr::Integer(1));

  if let Expr::FunctionCall { name, args } = &rest
    && matches!(name.as_str(), "DiscreteDelta" | "KroneckerDelta")
    && let [argument] = &args[..]
    && let Some((Expr::Integer(slope @ (1 | -1)), Expr::Integer(offset))) =
      linear(argument, n)
  {
    let offset = slope * offset;
    // The only term is at `n = -offset`.
    return scaled(if offset > 0 {
      Expr::Integer(0)
    } else {
      evaluate(&pow(div2(z_expr, base), Expr::Integer(offset)))
    });
  }
  if one(&rest) && !one(&base) {
    let factors = collect_multiplicative_factors(&base);
    let denominator = evaluate(&call1("Denominator", base.clone()));
    let value = if !one(&denominator) {
      // `(b*z)/(-a + b*z)` for the base `a/b`.
      let numerator = evaluate(&call1("Numerator", base));
      let bz = times2(denominator, z_expr);
      div2(bz.clone(), minus2(bz, numerator))
    } else if matches!(base, Expr::Integer(_))
      || crate::functions::math_ast::term_is_negative(&base)
      || factors.len() == 1
        && as_power(&base)
          .is_some_and(|(b, e)| !is_number(&b) || !is_number(&e))
        && !contains_imaginary_unit(&base)
    {
      div2(z_expr.clone(), minus2(z_expr, base))
    } else {
      neg1(div2(z_expr.clone(), minus2(base, z_expr)))
    };
    return scaled(evaluate(&value));
  }
  // `n^p` sums to a polylogarithm, or for a symbolic `p` to a Lerch
  // transcendent.
  if let Some((Expr::Identifier(index), p)) = as_power(&rest).as_ref()
    && index == n
    && is_constant_wrt(p, n)
    && !matches!(p, Expr::Integer(_))
  {
    let ratio = evaluate(&div2(base, z_expr));
    let order = evaluate(&neg1(p.clone()));
    return scaled(if is_number(p) {
      call("PolyLog", vec![order, ratio])
    } else {
      call("HurwitzLerchPhi", vec![ratio, order, Expr::Integer(0)])
    });
  }
  if one(&base) {
    return if one(&constant) || one(&rest) {
      None
    } else {
      scaled(transform(&rest)?)
    };
  }

  if is_inverse_factorial(&rest, n) {
    return scaled(evaluate(&pow(const_expr("E"), div2(base, z_expr))));
  }
  if let Expr::FunctionCall { name, args } = &rest
    && matches!(name.as_str(), "Sin" | "Cos")
    && let [argument] = &args[..]
    && let Some((angle, offset)) = linear(argument, n)
    && matches!(offset, Expr::Integer(0))
  {
    let cosine = call1("Cos", angle.clone());
    let denominator = plus(vec![
      power(base.clone(), 2),
      power(z_expr.clone(), 2),
      times(vec![
        Expr::Integer(-2),
        base.clone(),
        z_expr.clone(),
        cosine.clone(),
      ]),
    ]);
    let numerator = if name == "Sin" {
      times(vec![base, z_expr, call1("Sin", angle)])
    } else {
      times2(z_expr.clone(), minus2(z_expr, times2(base, cosine)))
    };
    return scaled(evaluate(&div2(numerator, denominator)));
  }
  let shifted = crate::syntax::substitute_variable(
    &transform(&rest)?,
    z,
    &div2(z_expr, base),
  );
  scaled(evaluate(&call1("Simplify", shifted)))
}

/// `(a z (a + z) (a^2 + 10 a z + z^2))/(a - z)^5` with the sums of the
/// numerator multiplied out.
fn expand_numerator_cofactor(value: &Expr) -> Expr {
  use crate::functions::integrate_kernels::evaluate;
  let numerator = evaluate(&call1("Numerator", value.clone()));
  let denominator = evaluate(&call1("Denominator", value.clone()));
  let (sums, monomials): (Vec<Expr>, Vec<Expr>) =
    crate::functions::polynomial_ast::collect_multiplicative_factors(
      &numerator,
    )
    .into_iter()
    .partition(|f| {
      crate::functions::polynomial_ast::collect_additive_terms(f).len() > 1
        || matches!(as_power(f), Some((b, Expr::Integer(_)))
          if crate::functions::polynomial_ast::collect_additive_terms(&b).len()
            > 1)
    });
  if sums.len() < 2 {
    // The powers of `z` that all terms share come out.
    if monomials.is_empty()
      && matches!(&sums[..], [sum] if as_power(sum).is_none())
      && let factored = evaluate(&call1("Factor", value.clone()))
      && !crate::evaluator::expr_equal(&factored, value)
      && !matches!(numerator, Expr::Integer(_))
      && matches!(as_power(&denominator), Some((_, Expr::Integer(_))))
    {
      return expand_numerator_cofactor(&factored);
    }
    return value.clone();
  }
  let product = evaluate(&call1("Expand", times(sums)));
  let mut factors = monomials;
  factors.push(product);
  div2(times(factors), denominator)
}

/// The factors of a product, those of a denominator as inverse powers.
fn split_quotient(e: &Expr) -> Vec<Expr> {
  crate::functions::polynomial_ast::collect_multiplicative_factors(e)
    .into_iter()
    .flat_map(|factor| match &factor {
      Expr::BinaryOp {
        op: BinaryOperator::Divide,
        left,
        right,
      } => {
        let mut factors = split_quotient(left);
        factors.extend(split_quotient(right).into_iter().map(|d| {
          crate::functions::integrate_kernels::evaluate(&pow(
            d,
            Expr::Integer(-1),
          ))
        }));
        factors
      }
      _ => vec![factor],
    })
    .collect()
}

fn is_number(e: &Expr) -> bool {
  crate::functions::math_ast::try_eval_to_f64(e).is_some()
    || contains_imaginary_unit(e)
}

fn contains_imaginary_unit(e: &Expr) -> bool {
  crate::functions::assumed_sign::mentions_imaginary_unit(e)
}

fn is_inverse_factorial(e: &Expr, n: &str) -> bool {
  as_power(e).is_some_and(|(base, exponent)| {
    matches!(exponent, Expr::Integer(-1))
      && matches!(&base, Expr::FunctionCall { name, args }
        if name == "Factorial"
          && matches!(&args[..], [Expr::Identifier(v)] if v == n))
  })
}

/// The transforms with a closed form of their own.
fn known_z_transform(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let unevaluated = |args: &[Expr]| unevaluated("ZTransform", args);
  if args.len() != 3 {
    return Ok(unevaluated(args));
  }
  let n_var = match &args[1] {
    Expr::Identifier(name) => name.clone(),
    _ => return Ok(unevaluated(args)),
  };
  let z_var = match &args[2] {
    Expr::Identifier(name) => name.clone(),
    _ => return Ok(unevaluated(args)),
  };
  let z = Expr::Identifier(z_var.clone());

  // Constant with respect to n: Z{c} = (c*z)/(-1 + z)
  if is_constant_wrt(&args[0], &n_var) {
    if !is_constant_wrt(&args[0], &z_var) {
      return Ok(unevaluated(args));
    }
    let num = match &args[0] {
      Expr::Integer(1) => z.clone(),
      c => times(vec![c.clone(), z.clone()]),
    };
    return Ok(div2(num, plus(vec![Expr::Integer(-1), z.clone()])));
  }

  // UnitStep[n] = 1 for n >= 0, so Z{UnitStep[n]} = z/(-1 + z).
  if matches!(&args[0], Expr::FunctionCall { name, args: fargs }
    if name == "UnitStep" && fargs.len() == 1
      && matches!(&fargs[0], Expr::Identifier(v) if *v == n_var))
  {
    return Ok(div2(z.clone(), plus(vec![Expr::Integer(-1), z.clone()])));
  }

  // Sin[a n] and Cos[a n] with a free of n and z:
  //   Z{Sin[a n]} = (z Sin[a]) / (1 + z^2 - 2 z Cos[a])
  //   Z{Cos[a n]} = (z (z - Cos[a])) / (1 + z^2 - 2 z Cos[a])
  if let Expr::FunctionCall { name, args: fargs } = &args[0]
    && (name == "Sin" || name == "Cos")
    && fargs.len() == 1
    && let Some(a) = linear_coeff_in_n(&fargs[0], &n_var)
    && is_constant_wrt(&a, &z_var)
  {
    let cos_a = call1("Cos", a.clone());
    // 1 + z^2 - 2 z Cos[a]
    let den = plus(vec![
      Expr::Integer(1),
      power(z.clone(), 2),
      times(vec![Expr::Integer(-2), z.clone(), cos_a.clone()]),
    ]);
    let num = if name == "Sin" {
      times(vec![z.clone(), call1("Sin", a)])
    } else {
      times(vec![z.clone(), plus(vec![z.clone(), neg(cos_a)])])
    };
    return Ok(div2(num, den));
  }

  // Decompose the product into c * n^k * a^n (* 1/n!)
  let mut parts = TermParts::default();
  if !collect_factors(&args[0], &n_var, false, &mut parts) {
    return Ok(unevaluated(args));
  }
  let TermParts {
    k,
    c,
    base_num: p,
    base_den: q,
    sym_base,
    inv_factorial,
  } = parts;

  // a^n / n!  →  E^(a/z)
  if inv_factorial {
    if k != 0 || c != 1 || sym_base.is_some() || q != 1 || p < 1 {
      return Ok(unevaluated(args));
    }
    let exponent = if p == 1 {
      pow(z.clone(), Expr::Integer(-1))
    } else {
      div2(Expr::Integer(p), z.clone())
    };
    return Ok(pow(id_expr("E"), exponent));
  }

  // Symbolic base: fixed templates for k = 0, 1, 2 (c must be 1)
  if let Some(a) = sym_base {
    if c != 1 || p != 1 || q != 1 {
      return Ok(unevaluated(args));
    }
    let a_minus_z = plus(vec![a.clone(), neg(z.clone())]);
    return Ok(match k {
      // -(z/(a - z))
      0 => neg1(div2(z.clone(), a_minus_z)),
      // (a*z)/(a - z)^2
      1 => div2(times(vec![a.clone(), z.clone()]), power(a_minus_z, 2)),
      // -((a*z*(a + z))/(a - z)^3)
      2 => neg1(div2(
        times(vec![a.clone(), z.clone(), plus(vec![a.clone(), z.clone()])]),
        power(a_minus_z, 3),
      )),
      _ => return Ok(unevaluated(args)),
    });
  }

  // Rational base a = p/q (positive, lowest terms), 0 <= k <= 4.
  // Numerator coefficients (ascending in z): c·q^(k+1)·E_k(p/q, z).
  if !(0..=4).contains(&k) || p < 1 || q < 1 || c < 1 {
    return Ok(unevaluated(args));
  }
  let coeffs: Vec<i128> = match k {
    0 => vec![c * q],
    1 => vec![c * p * q],
    2 => vec![c * p * p * q, c * p * q * q],
    3 => vec![c * p * p * p * q, 4 * c * p * p * q * q, c * p * q * q * q],
    4 => vec![
      c * p * p * p * p * q,
      11 * c * p * p * p * q * q,
      11 * c * p * p * q * q * q,
      c * p * q * q * q * q,
    ],
    _ => unreachable!(),
  };
  let content = coeffs.iter().fold(0i128, |acc, &x| gcd_i128(acc, x.abs()));
  let reduced: Vec<i128> = coeffs.iter().map(|&x| x / content).collect();

  // Numerator: content * z * (poly ascending in z)
  let mut num_factors: Vec<Expr> = Vec::new();
  if content != 1 {
    num_factors.push(Expr::Integer(content));
  }
  num_factors.push(z.clone());
  if reduced != [1] {
    let mut terms: Vec<Expr> = Vec::new();
    for (i, &coef) in reduced.iter().enumerate() {
      if coef == 0 {
        continue;
      }
      let z_pow = match i {
        0 => None,
        1 => Some(z.clone()),
        _ => Some(power(z.clone(), i as i128)),
      };
      terms.push(match (coef, z_pow) {
        (cf, None) => Expr::Integer(cf),
        (1, Some(zp)) => zp,
        (cf, Some(zp)) => times(vec![Expr::Integer(cf), zp]),
      });
    }
    num_factors.push(plus(terms));
  }
  let num = if num_factors.len() == 1 {
    num_factors.remove(0)
  } else {
    times(num_factors)
  };

  // Denominator: (−p + q·z)^(k+1); even powers with q > 1 flip to the
  // positive-constant form (p − q·z)^(k+1)
  let qz = if q == 1 {
    z.clone()
  } else {
    times(vec![Expr::Integer(q), z.clone()])
  };
  let base = if (k + 1) % 2 == 0 && q > 1 {
    plus(vec![
      Expr::Integer(p),
      times(vec![Expr::Integer(-q), z.clone()]),
    ])
  } else {
    plus(vec![Expr::Integer(-p), qz])
  };
  let den = if k == 0 { base } else { power(base, k + 1) };

  Ok(div2(num, den))
}

#[derive(Default)]
struct TermParts {
  k: i128,
  c: i128,
  base_num: i128,
  base_den: i128,
  sym_base: Option<Expr>,
  inv_factorial: bool,
}

impl TermParts {
  fn init(&mut self) {
    if self.c == 0 {
      self.c = 1;
      self.base_num = 1;
      self.base_den = 1;
    }
  }
}

/// Flatten the product structure of `expr` into TermParts.
/// `inverted` flags factors appearing in a denominator.
/// Returns false for any factor outside the supported c·n^k·a^n/n! shape.
fn collect_factors(
  expr: &Expr,
  n_var: &str,
  inverted: bool,
  parts: &mut TermParts,
) -> bool {
  parts.init();
  match expr {
    Expr::FunctionCall { name, args } if name == "Times" => args
      .iter()
      .all(|a| collect_factors(a, n_var, inverted, parts)),
    Expr::BinaryOp {
      op: BinaryOperator::Times,
      left,
      right,
    } => {
      collect_factors(left, n_var, inverted, parts)
        && collect_factors(right, n_var, inverted, parts)
    }
    Expr::BinaryOp {
      op: BinaryOperator::Divide,
      left,
      right,
    } => {
      collect_factors(left, n_var, inverted, parts)
        && collect_factors(right, n_var, !inverted, parts)
    }
    Expr::Identifier(name) if name == n_var => {
      if inverted {
        return false;
      }
      parts.k += 1;
      true
    }
    Expr::Integer(m) if *m >= 1 => {
      if inverted {
        return false;
      }
      parts.c *= m;
      true
    }
    _ => {
      if let Some((base, exp)) = as_power(expr) {
        // n^k
        if matches!(&base, Expr::Identifier(b) if b == n_var) {
          if let Expr::Integer(kk) = exp
            && kk >= 1
            && !inverted
          {
            parts.k += kk;
            return true;
          }
          return false;
        }
        // (n!)^(-1)
        if let Expr::FunctionCall { name, args } = &base
          && name == "Factorial"
          && args.len() == 1
          && matches!(&args[0], Expr::Identifier(b) if b == n_var)
          && matches!(exp, Expr::Integer(-1))
          && !inverted
        {
          parts.inv_factorial = true;
          return true;
        }
        // a^n / a^(-n)
        let flip = match &exp {
          Expr::Identifier(e) if e == n_var => false,
          Expr::FunctionCall { name, args }
            if name == "Times"
              && args.len() == 2
              && matches!(&args[0], Expr::Integer(-1))
              && matches!(&args[1], Expr::Identifier(e) if e == n_var) =>
          {
            true
          }
          Expr::UnaryOp {
            op: UnaryOperator::Minus,
            operand,
          } if matches!(operand.as_ref(), Expr::Identifier(e) if e == n_var) => {
            true
          }
          _ => return false,
        };
        let inv = inverted ^ flip;
        match &base {
          Expr::Integer(b) if *b >= 1 => {
            if inv {
              parts.base_den *= b;
            } else {
              parts.base_num *= b;
            }
            reduce_base(parts);
            true
          }
          Expr::FunctionCall { name, args }
            if name == "Rational" && args.len() == 2 =>
          {
            if let (Expr::Integer(bn), Expr::Integer(bd)) = (&args[0], &args[1])
              && *bn >= 1
              && *bd >= 1
            {
              if inv {
                parts.base_num *= bd;
                parts.base_den *= bn;
              } else {
                parts.base_num *= bn;
                parts.base_den *= bd;
              }
              reduce_base(parts);
              true
            } else {
              false
            }
          }
          Expr::Identifier(s) if s != n_var && !inv => {
            if parts.sym_base.is_some() {
              return false;
            }
            parts.sym_base = Some(Expr::Identifier(s.clone()));
            true
          }
          _ => false,
        }
      } else if let Expr::FunctionCall { name, args } = expr
        && name == "Factorial"
        && args.len() == 1
        && matches!(&args[0], Expr::Identifier(b) if b == n_var)
        && inverted
      {
        parts.inv_factorial = true;
        true
      } else {
        false
      }
    }
  }
}

fn reduce_base(parts: &mut TermParts) {
  (parts.base_num, parts.base_den) = rat_reduce(parts.base_num, parts.base_den);
}

fn as_power(expr: &Expr) -> Option<(Expr, Expr)> {
  match expr {
    Expr::FunctionCall { name, args } if name == "Power" && args.len() == 2 => {
      Some((args[0].clone(), args[1].clone()))
    }
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      left,
      right,
    } => Some(((**left).clone(), (**right).clone())),
    _ => None,
  }
}

fn power(base: Expr, exp: i128) -> Expr {
  pow2(base, Expr::Integer(exp))
}

/// If `arg` is exactly `a * n` — degree one in `n` with no constant term and
/// `a` free of `n` — return `a` (a plain `n` gives `a = 1`). Phase-shifted or
/// higher-degree arguments return None.
fn linear_coeff_in_n(arg: &Expr, n_var: &str) -> Option<Expr> {
  if matches!(arg, Expr::Identifier(v) if v == n_var) {
    return Some(Expr::Integer(1));
  }
  let mut n_count = 0;
  let mut rest: Vec<Expr> = Vec::new();
  for f in times_factors(arg) {
    if matches!(&f, Expr::Identifier(v) if v == n_var) {
      n_count += 1;
    } else if is_constant_wrt(&f, n_var) {
      rest.push(f);
    } else {
      return None;
    }
  }
  if n_count != 1 {
    return None;
  }
  Some(match rest.len() {
    0 => Expr::Integer(1),
    1 => rest.remove(0),
    _ => times(rest),
  })
}

// ─── InverseZTransform ───────────────────────────────────────────────

type Frac = (i128, i128); // (numerator, denominator), denominator > 0

fn frac(n: i128, d: i128) -> Frac {
  rat_reduce(n, d)
}

fn frac_add(a: Frac, b: Frac) -> Frac {
  frac(a.0 * b.1 + b.0 * a.1, a.1 * b.1)
}

fn frac_mul(a: Frac, b: Frac) -> Frac {
  frac(a.0 * b.0, a.1 * b.1)
}

fn frac_div(a: Frac, b: Frac) -> Option<Frac> {
  if b.0 == 0 {
    return None;
  }
  Some(frac(a.0 * b.1, a.1 * b.0))
}

/// Parse `expr` as a polynomial in `var` with rational coefficients.
/// Returns ascending coefficients, or None for non-polynomial input.
fn poly_coeffs(expr: &Expr, var: &str) -> Option<Vec<Frac>> {
  match expr {
    Expr::Integer(m) => Some(vec![(*m, 1)]),
    Expr::FunctionCall { name, args }
      if name == "Rational" && args.len() == 2 =>
    {
      if let (Expr::Integer(a), Expr::Integer(b)) = (&args[0], &args[1]) {
        Some(vec![frac(*a, *b)])
      } else {
        None
      }
    }
    Expr::Identifier(v) if v == var => Some(vec![(0, 1), (1, 1)]),
    Expr::UnaryOp {
      op: UnaryOperator::Minus,
      operand,
    } => Some(poly_neg(&poly_coeffs(operand, var)?)),
    Expr::FunctionCall { name, args } if name == "Plus" => {
      let mut acc = vec![(0i128, 1i128)];
      for a in args {
        acc = poly_add(&acc, &poly_coeffs(a, var)?);
      }
      Some(acc)
    }
    Expr::FunctionCall { name, args } if name == "Times" => {
      let mut acc = vec![(1i128, 1i128)];
      for a in args {
        acc = poly_mul(&acc, &poly_coeffs(a, var)?);
      }
      Some(acc)
    }
    Expr::BinaryOp { op, left, right } => match op {
      BinaryOperator::Plus => Some(poly_add(
        &poly_coeffs(left, var)?,
        &poly_coeffs(right, var)?,
      )),
      BinaryOperator::Minus => Some(poly_add(
        &poly_coeffs(left, var)?,
        &poly_neg(&poly_coeffs(right, var)?),
      )),
      BinaryOperator::Times => Some(poly_mul(
        &poly_coeffs(left, var)?,
        &poly_coeffs(right, var)?,
      )),
      BinaryOperator::Power => {
        if let Expr::Integer(k) = right.as_ref()
          && *k >= 1
        {
          let base = poly_coeffs(left, var)?;
          let mut acc = vec![(1i128, 1i128)];
          for _ in 0..*k {
            acc = poly_mul(&acc, &base);
          }
          Some(acc)
        } else {
          None
        }
      }
      _ => None,
    },
    _ => None,
  }
}

fn poly_neg(p: &[Frac]) -> Vec<Frac> {
  p.iter().map(|&(n, d)| (-n, d)).collect()
}

fn poly_add(a: &[Frac], b: &[Frac]) -> Vec<Frac> {
  let len = a.len().max(b.len());
  (0..len)
    .map(|i| {
      frac_add(*a.get(i).unwrap_or(&(0, 1)), *b.get(i).unwrap_or(&(0, 1)))
    })
    .collect()
}

fn poly_mul(a: &[Frac], b: &[Frac]) -> Vec<Frac> {
  let mut out = vec![(0i128, 1i128); a.len() + b.len() - 1];
  for (i, &ca) in a.iter().enumerate() {
    for (j, &cb) in b.iter().enumerate() {
      out[i + j] = frac_add(out[i + j], frac_mul(ca, cb));
    }
  }
  out
}

fn poly_trim(mut p: Vec<Frac>) -> Vec<Frac> {
  while p.len() > 1 && p.last() == Some(&(0, 1)) {
    p.pop();
  }
  p
}

/// Split expr into (sign, numerator, denominator) structurally.
/// Handles the evaluator's canonical Times[..., Power[den, -m]] form as
/// well as explicit Divide and unary minus.
fn split_fraction(expr: &Expr) -> (i128, Expr, Expr) {
  match expr {
    Expr::UnaryOp {
      op: UnaryOperator::Minus,
      operand,
    } => {
      let (s, n, d) = split_fraction(operand);
      (-s, n, d)
    }
    Expr::BinaryOp {
      op: BinaryOperator::Divide,
      left,
      right,
    } => {
      let (s, n, _) = split_fraction(left);
      (s, n, (**right).clone())
    }
    _ => {
      let mut sign = 1i128;
      let mut num: Vec<Expr> = Vec::new();
      let mut den: Vec<Expr> = Vec::new();
      for f in times_factors(expr) {
        if matches!(f, Expr::Integer(-1)) {
          sign = -sign;
          continue;
        }
        if let Some((base, exp)) = as_power(&f)
          && let Expr::Integer(e) = exp
          && e < 0
        {
          den.push(if e == -1 {
            base
          } else {
            pow2(base, Expr::Integer(-e))
          });
          continue;
        }
        num.push(f);
      }
      let num_expr = match num.len() {
        0 => Expr::Integer(1),
        1 => num.remove(0),
        _ => times(num),
      };
      let den_expr = match den.len() {
        0 => Expr::Integer(1),
        1 => den.remove(0),
        _ => times(den),
      };
      (sign, num_expr, den_expr)
    }
  }
}

/// Whether `e` has an irrational or complex number or a transform in it.
fn has_roots_or_integrals(e: &Expr) -> bool {
  let fractional = crate::functions::symbolic_sums::as_power(e).is_some_and(
    |(base, exponent)| {
      matches!(exponent, Expr::FunctionCall { ref name, .. }
        if name == "Rational")
        && crate::functions::predicate_ast::is_numeric_q(&base)
    },
  );
  fractional
    || crate::functions::predicate_ast::is_complex_number(e)
    || matches!(e, Expr::FunctionCall { name, .. }
    if matches!(name.as_str(), "InverseZTransform" | "Root" | "RootSum"
    ))
    || crate::syntax::any_child(e, has_roots_or_integrals)
}

/// InverseZTransform[expr, z, n] — inverse of the sequence shapes that
/// ZTransform produces: c·n^k·a^n monomial sequences, Binomial-type
/// z/(z-1)^m inputs, and exponential E^(a/z) forms.
pub fn inverse_z_transform_ast(
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  // Machine numbers are made exact, and the sequence machine numbers again.
  let inexact = args.len() == 3 && crate::syntax::contains_inexact(&args[0]);
  if inexact
    && let Ok(exact) = crate::evaluator::evaluate_function_call_ast(
      "Rationalize",
      &[args[0].clone(), Expr::Integer(0)],
    )
    && !crate::syntax::contains_inexact(&exact)
    && !is_constant_wrt(&exact, &expr_to_string(&args[1]))
  {
    let sequence =
      inverse_z_transform_ast(&[exact, args[1].clone(), args[2].clone()])?;
    if !has_roots_or_integrals(&sequence) {
      return crate::functions::math_ast::n_ast(&[sequence]);
    }
  }
  let mut result = inverse_z_transform_any(args)?;
  // Constant factors come out of a transform that stays.
  if let Expr::FunctionCall { name, args: parts } = &result
    && name == "InverseZTransform"
    && let [f, Expr::Identifier(z), _] = &parts[..]
  {
    let (constant, rest): (Vec<Expr>, Vec<Expr>) =
      crate::functions::polynomial_ast::collect_multiplicative_factors(f)
        .into_iter()
        .partition(|factor| {
          is_constant_wrt(factor, z) && !crate::syntax::contains_inexact(factor)
        });
    if !constant.is_empty() && !rest.is_empty() {
      let mut inner = parts.to_vec();
      inner[0] = crate::evaluator::evaluate_expr_to_expr(&times(rest))?;
      let mut factors = constant;
      factors.push(unevaluated("InverseZTransform", &inner));
      return crate::evaluator::evaluate_function_call_ast("Times", &factors);
    }
    return Ok(result);
  }
  // The power of `n` common to the terms of a polynomial comes out.
  if let [_, _, Expr::Identifier(n)] = args {
    let factors =
      crate::functions::polynomial_ast::collect_multiplicative_factors(&result);
    let split: Vec<Expr> = factors
      .iter()
      .map(|f| {
        let terms = crate::functions::polynomial_ast::collect_additive_terms(f);
        let divisible = terms.len() > 1
          && crate::functions::polynomial_ast::is_polynomial(f, n)
          && terms
            .iter()
            .all(|t| crate::functions::polynomial_ast::contains_var(t, n));
        if divisible {
          crate::evaluator::evaluate_function_call_ast(
            "Factor",
            std::slice::from_ref(f),
          )
          .unwrap_or_else(|_| f.clone())
        } else {
          f.clone()
        }
      })
      .collect();
    if factors.len() > 1 {
      result = crate::evaluator::evaluate_expr_to_expr(&times(split))?;
    }
  }
  Ok(result)
}

fn inverse_z_transform_any(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let result = inverse_z_transform_closed_form(args)?;
  if let [f, Expr::Identifier(z), Expr::Identifier(n)] = args
    && matches!(&result, Expr::FunctionCall { name, .. }
      if name == "InverseZTransform")
    && !crate::syntax::contains_inexact(f)
    && let Some(sequence) = crate::functions::ztransform_rules::inverse(f, z, n)
  {
    return Ok(sequence);
  }
  // The closed forms cover exact inputs only; a rational function with
  // machine-number coefficients is inverted through its numeric poles.
  if let Expr::FunctionCall { name, .. } = &result
    && name == "InverseZTransform"
    && args.len() == 3
    && crate::syntax::contains_inexact(&args[0])
    && let (Expr::Identifier(z), Expr::Identifier(n)) = (&args[1], &args[2])
    && let Some(numeric) = inverse_z_numeric_partial_fractions(&args[0], z, n)
  {
    return crate::evaluator::evaluate_expr_to_expr(&numeric);
  }
  Ok(result)
}

/// Numeric partial-fraction inversion of a rational function `P(z)/Q(z)`
/// with purely numeric (real) coefficients and `deg P <= deg Q`.
///
/// In `w = 1/z` the sequence is the Taylor expansion of `P'(w)/Q'(w)`:
/// the polynomial part contributes `c_k DiscreteDelta[n - k]` (this is
/// where poles at `z = 0` end up), and each simple root `s` of `Q'`
/// contributes `-(A/s) (1/s)^n` with `A = R'(s)/Q''(s)` the residue of the
/// proper remainder. Complex roots give complex powers, whose imaginary
/// parts cancel between conjugates for integer `n`.
///
/// Returns `None` when a coefficient isn't a real number, the function is
/// not causal (`deg P > deg Q`), or a nonzero pole is repeated.
fn inverse_z_numeric_partial_fractions(
  expr: &Expr,
  z: &str,
  n: &str,
) -> Option<Expr> {
  use crate::evaluator::dispatch::calculus_functions::{
    complex_div, eval_poly_complex, poly_divide_f64, polynomial_f64_coeffs,
  };

  let combined =
    crate::functions::together_ast(std::slice::from_ref(expr)).ok()?;
  let num_expr =
    crate::functions::numerator_ast(std::slice::from_ref(&combined)).ok()?;
  let den_expr = crate::functions::denominator_ast(&[combined]).ok()?;
  let z_id = Expr::Identifier(z.to_string());
  let trim = |mut p: Vec<f64>| {
    while p.len() > 1 && p.last() == Some(&0.0) {
      p.pop();
    }
    p
  };
  let num = trim(polynomial_f64_coeffs(&num_expr, &z_id)?);
  let den = trim(polynomial_f64_coeffs(&den_expr, &z_id)?);
  if num.iter().chain(&den).any(|c| !c.is_finite())
    || den.iter().all(|&c| c == 0.0)
    || num.len() > den.len()
  {
    return None;
  }

  // Coefficients in w = 1/z, lowest degree first: multiply both sides by
  // z^-deg(Q), which reverses the coefficient lists.
  let degree = den.len() - 1;
  let mut num_w = vec![0.0; degree + 1];
  for (k, &c) in num.iter().enumerate() {
    num_w[degree - k] = c;
  }
  let den_w: Vec<f64> = trim(den.iter().rev().copied().collect());

  let (quotient, remainder) = if num_w.len() >= den_w.len() {
    poly_divide_f64(&num_w, &den_w)
  } else {
    (Vec::new(), num_w)
  };

  let n_id = || Expr::Identifier(n.to_string());
  let mut terms: Vec<Expr> = quotient
    .iter()
    .enumerate()
    .filter(|&(_, &c)| c != 0.0)
    .map(|(k, &c)| {
      let shifted = match k {
        0 => n_id(),
        _ => plus(vec![Expr::Integer(-(k as i128)), n_id()]),
      };
      times(vec![Expr::Real(c), call1("DiscreteDelta", shifted)])
    })
    .collect();

  if den_w.len() > 1 {
    let roots =
      crate::functions::polynomial_ast::solve::durand_kerner_roots(&den_w);
    let scale = roots
      .iter()
      .fold(0.0_f64, |m, &(re, im)| m.max(re.hypot(im)));
    for i in 0..roots.len() {
      for j in (i + 1)..roots.len() {
        let (ar, ai) = roots[i];
        let (br, bi) = roots[j];
        if (ar - br).hypot(ai - bi) < 1e-6 * scale {
          return None;
        }
      }
    }
    let derivative: Vec<f64> =
      (1..den_w.len()).map(|k| den_w[k] * k as f64).collect();
    let number = |re: f64, im: f64, real: bool| {
      if real {
        Expr::Real(re)
      } else {
        call("Complex", vec![Expr::Real(re), Expr::Real(im)])
      }
    };
    for &(re, im) in &roots {
      let (pr, pi) = eval_poly_complex(&remainder, re, im);
      let (qr, qi) = eval_poly_complex(&derivative, re, im);
      if (qr == 0.0 && qi == 0.0) || (re == 0.0 && im == 0.0) {
        return None;
      }
      let (ar, ai) = complex_div(pr, pi, qr, qi);
      // -(A/s) and the pole 1/s
      let (cr, ci) = complex_div(-ar, -ai, re, im);
      let (br, bi) = complex_div(1.0, 0.0, re, im);
      let real = im.abs() < 1e-9 * scale;
      if cr == 0.0 && (real || ci == 0.0) {
        continue;
      }
      terms.push(times(vec![
        number(cr, ci, real),
        pow2(number(br, bi, real), n_id()),
      ]));
    }
  }

  Some(match terms.len() {
    0 => Expr::Real(0.0),
    _ => plus(terms),
  })
}

fn inverse_z_transform_closed_form(
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  let unevaluated = |args: &[Expr]| unevaluated("InverseZTransform", args);
  if args.len() != 3 {
    return Ok(unevaluated(args));
  }
  let z_var = match &args[1] {
    Expr::Identifier(name) => name.clone(),
    _ => return Ok(unevaluated(args)),
  };
  let n_var = match &args[2] {
    Expr::Identifier(name) => name.clone(),
    _ => return Ok(unevaluated(args)),
  };
  let n = Expr::Identifier(n_var.clone());
  let factorial_n = call1("Factorial", n.clone());

  // E^(1/z) → 1/n!, E^(c/z) → c^n/n!
  if let Some((base, exp)) = as_power(&args[0])
    && (matches!(&base, Expr::Identifier(e) if e == "E")
      || matches!(&base, Expr::Constant(e) if e == "E"))
  {
    // exponent c/z
    let c =
      crate::evaluator::evaluate_expr_to_expr(&times2(exp, args[1].clone()))?;
    if !is_constant_wrt(&c, &z_var) {
      return Ok(unevaluated(args));
    }
    return crate::evaluator::evaluate_expr_to_expr(&div2(
      pow2(c, n),
      factorial_n,
    ));
  }

  // Constant with respect to z: c → c*DiscreteDelta[n]
  if is_constant_wrt(&args[0], &z_var) {
    let delta = call1("DiscreteDelta", n.clone());
    return Ok(match &args[0] {
      Expr::Integer(1) => delta,
      c => times(vec![c.clone(), delta]),
    });
  }

  let (mut sign, num, den) = split_fraction(&args[0]);
  if matches!(den, Expr::Integer(1)) {
    return Ok(unevaluated(args));
  }

  // Denominator: linear^m
  let (den_base, m) = match as_power(&den) {
    Some((b, Expr::Integer(m))) if (2..=5).contains(&m) => (b, m as usize),
    Some(_) => return Ok(unevaluated(args)),
    None => (den.clone(), 1),
  };

  // Symbolic base: (a - z)^m or (z - a)^m with a an atom
  if let Some(a) = symbolic_linear_root(&den_base, &z_var) {
    // (z - a)^m = (-1)^m (a - z)^m
    let norm_sign = if matches!(&den_base, Expr::FunctionCall { name, args: pargs }
      if name == "Plus" && pargs.len() == 2
        && matches!(&pargs[1], Expr::Identifier(v) if *v == z_var))
    {
      // base is (-a + z)
      if m % 2 == 1 { -sign } else { sign }
    } else {
      sign
    };
    sign = norm_sign;
    let a_pow_n = pow2(a.clone(), n.clone());
    let factors = times_factors(&num);
    let fstr: Vec<String> = factors.iter().map(expr_to_string).collect();
    let a_str = expr_to_string(&a);
    let matches_multiset = |expected: &[String]| {
      let mut want = expected.to_vec();
      want.sort();
      let mut got = fstr.clone();
      got.sort();
      want == got
    };
    // -(z/(a - z)) → a^n
    if m == 1 && sign == -1 && matches_multiset(std::slice::from_ref(&z_var)) {
      return Ok(a_pow_n);
    }
    // (a*z)/(a - z)^2 → a^n*n
    if m == 2 && sign == 1 && matches_multiset(&[a_str.clone(), z_var.clone()])
    {
      return Ok(times(vec![a_pow_n, n.clone()]));
    }
    // -((a*z*(a + z))/(a - z)^3) → a^n*n^2
    if m == 3
      && sign == -1
      && matches_multiset(&[
        a_str.clone(),
        z_var.clone(),
        expr_to_string(&plus(vec![a.clone(), Expr::Identifier(z_var.clone())])),
      ])
    {
      return Ok(times(vec![a_pow_n, pow2(n.clone(), Expr::Integer(2))]));
    }
    return Ok(unevaluated(args));
  }

  // Constant rule: (w*z)/(-1 + z) with w free of z (e.g. symbol x)
  // handled before requiring rational coefficients
  let den_lin = poly_coeffs(&den_base, &z_var);
  if m == 1
    && den_lin == Some(vec![(-1, 1), (1, 1)])
    && let factors = times_factors(&num)
    && factors
      .iter()
      .filter(|f| matches!(f, Expr::Identifier(v) if **v == *z_var))
      .count()
      == 1
  {
    let rest: Vec<Expr> = factors
      .iter()
      .filter(|f| !matches!(f, Expr::Identifier(v) if **v == *z_var))
      .cloned()
      .collect();
    let all_free = rest
      .iter()
      .all(|f| is_constant_wrt(f, &z_var) && is_constant_wrt(f, &n_var));
    if all_free && !rest.iter().any(|f| poly_coeffs(f, &z_var).is_some()) {
      let w = match rest.len() {
        0 => Expr::Integer(1),
        1 => rest.into_iter().next().unwrap(),
        _ => times(rest),
      };
      return Ok(if sign == -1 { neg1(w) } else { w });
    }
  }

  // Numeric path: rational-coefficient numerator and linear denominator
  let den_lin = match den_lin {
    Some(p) if poly_trim(p.clone()).len() == 2 => poly_trim(p),
    _ => return Ok(unevaluated(args)),
  };
  let (alpha, beta) = (den_lin[0], den_lin[1]);
  let num_poly = match poly_coeffs(&num, &z_var) {
    Some(p) => poly_trim(p),
    None => return Ok(unevaluated(args)),
  };
  // numerator must be z·Q(z) with deg Q ≤ m−1
  if num_poly[0] != (0, 1) || num_poly.len() - 1 > m {
    return Ok(unevaluated(args));
  }
  let q_poly: Vec<Frac> = num_poly[1..].to_vec();

  // root r = -alpha/beta = p/q (positive only)
  let r = match frac_div((-alpha.0, alpha.1), beta) {
    Some(r) if r.0 >= 1 => r,
    _ => return Ok(unevaluated(args)),
  };
  let (p, q) = r;
  // lambda = beta/q: den = lambda^m * (-p + q*z)^m
  let lambda = frac(beta.0, beta.1 * q);

  // Forward basis: Z{n^j r^n} = z*C_j(z)/(-p + q*z)^(j+1)
  let basis: Vec<Vec<i128>> = vec![
    vec![q],
    vec![p * q],
    vec![p * p * q, p * q * q],
    vec![p * p * p * q, 4 * p * p * q * q, p * q * q * q],
    vec![
      p * p * p * p * q,
      11 * p * p * p * q * q,
      11 * p * p * q * q * q,
      p * q * q * q * q,
    ],
  ];

  // (-p + q*z)^e coefficients
  let lin_pow = |e: usize| -> Vec<Frac> {
    let mut acc = vec![(1i128, 1i128)];
    for _ in 0..e {
      acc = poly_mul(&acc, &[(-p, 1), (q, 1)]);
    }
    acc
  };

  // Solve sum_j d_j * C_j(z) * (-p+q*z)^(m-1-j) * lambda^m = sign * Q(z)
  let mut matrix: Vec<Vec<Frac>> = vec![vec![(0, 1); m]; m]; // [row=z power][col=j]
  for (j, c_j) in basis.iter().enumerate().take(m) {
    let cj: Vec<Frac> = c_j.iter().map(|&x| (x, 1)).collect();
    let col = poly_mul(&cj, &lin_pow(m - 1 - j));
    for (i, &coef) in col.iter().enumerate() {
      matrix[i][j] = coef;
    }
  }
  let mut lambda_m = (1i128, 1i128);
  for _ in 0..m {
    lambda_m = frac_mul(lambda_m, lambda);
  }
  let mut rhs: Vec<Frac> = (0..m)
    .map(|i| {
      let qc = *q_poly.get(i).unwrap_or(&(0, 1));
      frac_div(frac((sign * qc.0, qc.1).0, qc.1), lambda_m).unwrap_or((0, 1))
    })
    .collect();

  // Gaussian elimination (exact rational, m ≤ 5)
  let mut d = vec![(0i128, 1i128); m];
  {
    let mut a = matrix.clone();
    for col in 0..m {
      let pivot = (col..m).find(|&r0| a[r0][col].0 != 0);
      let Some(pivot) = pivot else {
        return Ok(unevaluated(args));
      };
      a.swap(col, pivot);
      rhs.swap(col, pivot);
      for row in (col + 1)..m {
        let Some(factor) = frac_div(a[row][col], a[col][col]) else {
          return Ok(unevaluated(args));
        };
        for kk in col..m {
          let sub = frac_mul(factor, a[col][kk]);
          a[row][kk] = frac_add(a[row][kk], (-sub.0, sub.1));
        }
        let sub = frac_mul(factor, rhs[col]);
        rhs[row] = frac_add(rhs[row], (-sub.0, sub.1));
      }
    }
    for i in (0..m).rev() {
      let mut acc = rhs[i];
      for j in (i + 1)..m {
        let sub = frac_mul(matrix_at(&a, i, j), d[j]);
        acc = frac_add(acc, (-sub.0, sub.1));
      }
      d[i] = match frac_div(acc, a[i][i]) {
        Some(v) => v,
        None => return Ok(unevaluated(args)),
      };
    }
  }

  format_inverse_result(&d, p, q, m, &n, &n_var)
    .map(|opt| opt.unwrap_or_else(|| unevaluated(args)))
}

fn matrix_at(a: &[Vec<Frac>], i: usize, j: usize) -> Frac {
  a[i][j]
}

/// Format sum_j d_j n^j p/q^n in wolframscript's style; None if the
/// coefficient vector is outside the verified output inventory.
fn format_inverse_result(
  d: &[Frac],
  p: i128,
  q: i128,
  m: usize,
  n: &Expr,
  _n_var: &str,
) -> Result<Option<Expr>, InterpreterError> {
  let nonzero: Vec<usize> = d
    .iter()
    .enumerate()
    .filter(|&(_, &c)| c.0 != 0)
    .map(|(i, _)| i)
    .collect();
  if nonzero.is_empty() {
    return Ok(Some(Expr::Integer(0)));
  }

  let n_pow = |j: usize| match j {
    1 => n.clone(),
    _ => pow2(n.clone(), Expr::Integer(j as i128)),
  };

  // Single monomial d_J * n^J * r^n
  if nonzero.len() == 1 {
    let j = nonzero[0];
    let coef = d[j];
    if coef == (1, 1) {
      // base r = p/q
      return Ok(Some(match (p, q, j) {
        (1, 1, 0) => Expr::Integer(1),
        (1, 1, _) => n_pow(j),
        (_, 1, 0) => pow2(Expr::Integer(p), n.clone()),
        (_, 1, _) => times(vec![pow2(Expr::Integer(p), n.clone()), n_pow(j)]),
        (1, _, 0) => pow2(Expr::Integer(q), neg1(n.clone())),
        (1, _, _) => div2(n_pow(j), pow2(Expr::Integer(q), n.clone())),
        _ => return Ok(None),
      }));
    }
    // Constant sequence c (r = 1, j = 0)
    if j == 0 && p == 1 && q == 1 {
      return Ok(Some(if coef.1 == 1 {
        Expr::Integer(coef.0)
      } else {
        call(
          "Rational",
          vec![Expr::Integer(coef.0), Expr::Integer(coef.1)],
        )
      }));
    }
    return Ok(None);
  }

  // Binomial[n, m-1] for z/(z-1)^m: d must equal the coefficients of
  // n(n-1)...(n-m+2)/(m-1)!
  if p == 1 && q == 1 && m >= 3 {
    let mut fall = vec![(0i128, 1i128), (1, 1)]; // n
    for i in 1..(m - 1) as i128 {
      fall = poly_mul(&fall, &[(-i, 1), (1, 1)]);
    }
    let mut fact = 1i128;
    for i in 2..(m as i128) {
      fact *= i;
    }
    let expected: Vec<Frac> =
      fall.iter().map(|&(a, b)| frac(a, b * fact)).collect();
    let mut padded = d.to_vec();
    while padded.len() < expected.len() {
      padded.push((0, 1));
    }
    if padded == expected {
      // ((-(m-2) + n)*...*(-1 + n)*n)/(m-1)!
      let mut factors: Vec<Expr> = Vec::new();
      for i in (1..=(m - 2) as i128).rev() {
        factors.push(plus(vec![Expr::Integer(-i), n.clone()]));
      }
      factors.push(n.clone());
      return Ok(Some(div2(times(factors), Expr::Integer(fact))));
    }
  }

  Ok(None)
}

/// If `expr` is linear in z with a symbolic atom root — (a - z) or
/// (-a + z) with `a` an identifier — return a.
fn symbolic_linear_root(expr: &Expr, z_var: &str) -> Option<Expr> {
  if let Expr::FunctionCall { name, args } = expr
    && name == "Plus"
    && args.len() == 2
  {
    // (a - z): Plus[a, Times[-1, z]]
    if let Expr::Identifier(a) = &args[0]
      && a != z_var
      && matches!(&args[1], Expr::FunctionCall { name: tn, args: targs }
        if tn == "Times" && targs.len() == 2
          && matches!(&targs[0], Expr::Integer(-1))
          && matches!(&targs[1], Expr::Identifier(v) if v == z_var))
    {
      return Some(Expr::Identifier(a.clone()));
    }
    // (-a + z): Plus[Times[-1, a], z]
    if matches!(&args[1], Expr::Identifier(v) if v == z_var)
      && let Expr::FunctionCall {
        name: tn,
        args: targs,
      } = &args[0]
      && tn == "Times"
      && targs.len() == 2
      && matches!(&targs[0], Expr::Integer(-1))
      && matches!(&targs[1], Expr::Identifier(a) if a != z_var)
      && let Expr::Identifier(a) = &targs[1]
    {
      return Some(Expr::Identifier(a.clone()));
    }
  }
  None
}

/// Flatten Times into a factor list (single non-Times expr → one factor).
fn times_factors(expr: &Expr) -> Vec<Expr> {
  match expr {
    Expr::FunctionCall { name, args } if name == "Times" => {
      args.iter().flat_map(times_factors).collect()
    }
    Expr::BinaryOp {
      op: BinaryOperator::Times,
      left,
      right,
    } => {
      let mut out = times_factors(left);
      out.extend(times_factors(right));
      out
    }
    _ => vec![expr.clone()],
  }
}

// ─── FourierCoefficient ──────────────────────────────────────────────

/// FourierCoefficient[f, t, n] for polynomials f of degree <= 3 with
/// rational coefficients, in wolframscript's closed forms:
/// the n = 0 piece carries the mean (constants and Pi^2/3 per t^2),
/// the general piece sums the per-monomial terms (I*(-1)^n)/n,
/// (2*(-1)^n)/n^2, (I*(-1)^n*(-6 + n^2*Pi^2))/n^3; a pure constant c
/// gives c*DiscreteDelta[n].
/// The Fourier coefficient of a polynomial with the given coefficients: by
/// parts, `t^k` gives
/// `(-1)^n Σ_j (-1)^j k!/(k - j)! Pi^(k-j-1) I^(j+1)/n^(j+1)` over the `j`
/// with `k - j` odd, all put over `n^d` for the degree `d`.
fn polynomial_fourier_coefficient(
  coeffs: &[Frac],
  n: &Expr,
) -> Result<Option<Expr>, InterpreterError> {
  let ev = crate::evaluator::evaluate_expr_to_expr;
  let degree = coeffs.iter().rposition(|c| c.0 != 0).unwrap_or(0);
  // The mean value, for n == 0.
  let mut mean = Vec::new();
  for (k, c) in coeffs.iter().enumerate().step_by(2) {
    mean.push(format!("({})/({}) Pi^{k}", c.0, c.1 * (k as i128 + 1)));
  }
  let form = |s: &str, n: &Expr| {
    crate::functions::primitive_rules::form(s, &[("n$", n)])
  };
  let zero = form(&format!("Factor[{}]", mean.join(" + ")), n);
  if matches!(n, Expr::Integer(0)) {
    return Ok(Some(zero));
  }
  // terms[e] holds the (power of Pi, value, imaginary) of n^e.
  let mut terms: Vec<Vec<(usize, Frac, bool)>> = vec![Vec::new(); degree];
  for (k, c) in coeffs.iter().enumerate().skip(1) {
    if c.0 == 0 {
      continue;
    }
    let mut falling = 1i128;
    for j in 0..k {
      if (k - j) % 2 == 1 {
        // (-1)^j I^(j+1): I, 1, -I, -1, …
        let (sign, imaginary) =
          [(1, true), (1, false), (-1, true), (-1, false)][j % 4];
        let Some(value) = c.0.checked_mul(falling * sign) else {
          return Ok(None);
        };
        terms[degree - j - 1].push((k - j - 1, frac(value, c.1), imaginary));
      }
      let Some(next) = falling.checked_mul((k - j) as i128) else {
        return Ok(None);
      };
      falling = next;
    }
  }
  let all = || terms.iter().flatten();
  let imaginary = all().all(|t| t.2);
  let mixed = !imaginary && all().any(|t| t.2);
  let den =
    all().fold(1i128, |d, t| crate::functions::math_ast::lcm_i128(d, t.1.1));
  let num = all().fold(0i128, |g, t| {
    crate::functions::math_ast::gcd_i128(g, t.1.0 * (den / t.1.1))
  });
  let mut sums = Vec::new();
  for (e, group) in terms.iter().enumerate() {
    let mut group = group.clone();
    group.sort_unstable_by_key(|t| t.0);
    let inner: Vec<String> = group
      .iter()
      .map(|(p, v, i)| {
        let unit = if *i && mixed { "I " } else { "" };
        format!("{unit}({}) Pi^{p}", v.0 * (den / v.1) / num)
      })
      .collect();
    if inner.is_empty() {
      continue;
    }
    sums.push(format!("n$^{e} ({})", inner.join(" + ")));
  }
  let unit = if imaginary { "I " } else { "" };
  let value = format!(
    "{unit}({num})/({den}) (-1)^n$ ({})/n$^{degree}",
    sums.join(" + ")
  );
  if matches!(n, Expr::Integer(_)) {
    let head = if mixed { "Expand" } else { "Factor" };
    return Ok(Some(form(&format!("{head}[{value}]"), n)));
  }
  if !matches!(n, Expr::Identifier(_)) {
    return Ok(None);
  }
  let at_zero = Expr::Comparison {
    operands: vec![n.clone(), Expr::Integer(0)],
    operators: vec![ComparisonOp::Equal],
  };
  ev(&call(
    "Piecewise",
    vec![
      Expr::List(vec![Expr::List(vec![zero, at_zero].into())].into()),
      form(&value, n),
    ],
  ))
  .map(Some)
}

pub fn fourier_coefficient_ast(
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  let unevaluated = |args: &[Expr]| unevaluated("FourierCoefficient", args);
  if args.len() != 3 {
    return Ok(unevaluated(args));
  }
  let t_var = match &args[1] {
    Expr::Identifier(v) => v.clone(),
    _ => return Ok(unevaluated(args)),
  };
  let n_arg = args[2].clone();
  if let Some(value) = with_constant_factor("FourierCoefficient", args, &t_var)?
  {
    return Ok(value);
  }
  if let Some(value) = wave_fourier_coefficient(&args[0], &t_var, &n_arg)? {
    return Ok(value);
  }
  if let Some(value) = with_constant_terms(args, &t_var)? {
    return Ok(value);
  }

  // The mean over a period, whatever the function.
  let mean = || -> Result<Expr, InterpreterError> {
    let pi = || const_expr("Pi");
    let range = Expr::List(vec![args[1].clone(), neg(pi()), pi()].into());
    let integral = crate::quietly(|| {
      crate::evaluator::evaluate_expr_to_expr(&call(
        "Integrate",
        vec![args[0].clone(), range],
      ))
    })?;
    if crate::functions::dsolve_tools::mentions_head(&integral, "Integrate") {
      return Ok(unevaluated(args));
    }
    crate::evaluator::evaluate_expr_to_expr(&div2(
      integral,
      times2(Expr::Integer(2), pi()),
    ))
  };
  // Polynomial in t with rational coefficients: the pure powers up to t^3
  // are written out below.
  let coeffs = match poly_coeffs(&args[0], &t_var) {
    Some(coeffs)
      if coeffs.len() > 4
        || coeffs.iter().skip(1).filter(|c| c.0 != 0).count() > 1
        || coeffs.len() > 1
          && coeffs[0].0 != 0
          && coeffs.iter().skip(2).any(|c| c.0 != 0)
        || coeffs.len() > 2 && matches!(n_arg, Expr::Integer(k) if k != 0) =>
    {
      return match polynomial_fourier_coefficient(&coeffs, &n_arg)? {
        Some(value) => Ok(value),
        None => Ok(unevaluated(args)),
      };
    }
    Some(coeffs) if coeffs.len() <= 4 => coeffs,
    _ if matches!(n_arg, Expr::Integer(0)) => return mean(),
    _ => return Ok(unevaluated(args)),
  };
  let coeff = |k: usize| *coeffs.get(k).unwrap_or(&(0, 1));
  let frac_expr = |f: Frac| -> Expr {
    let f = frac(f.0, f.1);
    if f.1 == 1 {
      Expr::Integer(f.0)
    } else {
      call("Rational", vec![Expr::Integer(f.0), Expr::Integer(f.1)])
    }
  };
  let pow = |b: Expr, e: i128| pow2(b, Expr::Integer(e));
  let i_unit = || id_expr("I");
  let pi = || const_expr("Pi");

  let (c0, c1, c2, c3) = (coeff(0), coeff(1), coeff(2), coeff(3));

  // Pure constant: c*DiscreteDelta[n]
  if c1.0 == 0 && c2.0 == 0 && c3.0 == 0 {
    let delta = call1("DiscreteDelta", n_arg.clone());
    let result = if c0 == (1, 1) {
      delta
    } else {
      times(vec![frac_expr(c0), delta])
    };
    return crate::evaluator::evaluate_expr_to_expr(&result);
  }

  // n == 0 piece: c0 + c2*Pi^2/3 (odd powers integrate to zero)
  let zero_piece: Expr = {
    let mut terms: Vec<Expr> = Vec::new();
    if c0.0 != 0 {
      terms.push(frac_expr(c0));
    }
    if c2.0 != 0 {
      let scaled = frac(c2.0, c2.1 * 3);
      terms.push(if scaled == (1, 1) {
        pow(pi(), 2)
      } else {
        // Pi^2/3-style quotient (or c*Pi^2 for integer multiples)
        match scaled {
          (p, 1) => times(vec![Expr::Integer(p), pow(pi(), 2)]),
          (1, q) => div2(pow(pi(), 2), Expr::Integer(q)),
          (p, q) => div2(
            times(vec![Expr::Integer(p), pow(pi(), 2)]),
            Expr::Integer(q),
          ),
        }
      });
    }
    match terms.len() {
      0 => Expr::Integer(0),
      1 => terms.remove(0),
      _ => plus(terms),
    }
  };

  // General piece: sum of the per-monomial closed forms.
  // Coefficient grouping: rational multiples of I print as (2*I).
  let coeff_i = |f: Frac| -> Option<Expr> {
    match frac(f.0, f.1) {
      (0, _) => None,
      (1, 1) => Some(i_unit()),
      (p, 1) => Some(times(vec![Expr::Integer(p), i_unit()])),
      (p, q) => Some(div2(
        times(vec![Expr::Integer(p), i_unit()]),
        Expr::Integer(q),
      )),
    }
  };
  let m1n = || pow2(Expr::Integer(-1), n_arg.clone());
  let n_expr = || n_arg.clone();

  let mut general_terms: Vec<Expr> = Vec::new();
  // t: (c1*I*(-1)^n)/n
  if let Some(ci) = coeff_i(c1) {
    general_terms.push(div2(times(vec![ci, m1n()]), n_expr()));
  }
  // t^2: (2*c2*(-1)^n)/n^2
  if c2.0 != 0 {
    let f = frac(2 * c2.0, c2.1);
    let lead = frac_expr(f);
    general_terms.push(div2(times(vec![lead, m1n()]), pow(n_expr(), 2)));
  }
  // t^3: (c3*I*(-1)^n*(-6 + n^2*Pi^2))/n^3
  if let Some(ci) = coeff_i(c3) {
    let bracket = plus(vec![
      Expr::Integer(-6),
      times(vec![pow(n_expr(), 2), pow(pi(), 2)]),
    ]);
    general_terms.push(div2(times(vec![ci, m1n(), bracket]), pow(n_expr(), 3)));
  }
  let general = match general_terms.len() {
    0 => Expr::Integer(0),
    1 => general_terms.remove(0),
    _ => plus(general_terms),
  };

  // Numeric n: pick the branch and evaluate
  if let Expr::Integer(n_val) = &n_arg {
    let chosen = if *n_val == 0 { zero_piece } else { general };
    return crate::evaluator::evaluate_expr_to_expr(&chosen);
  }
  if !matches!(&n_arg, Expr::Identifier(_)) {
    return Ok(unevaluated(args));
  }

  // Symbolic n: Piecewise[{{zero_piece, n == 0}}, general]
  let cond = Expr::Comparison {
    operands: vec![n_arg.clone(), Expr::Integer(0)],
    operators: vec![ComparisonOp::Equal],
  };
  Ok(call(
    "Piecewise",
    vec![
      Expr::List(vec![Expr::List(vec![zero_piece, cond].into())].into()),
      general,
    ],
  ))
}

/// The frequencies and coefficients of a trigonometric polynomial in `t`:
/// `Cos[t]` is `{(-1, 1/2), (1, 1/2)}`. `None` for any other function.
fn trigonometric_terms(e: &Expr, t_var: &str) -> Option<Vec<(i128, Expr)>> {
  let ev = |e: Expr| crate::evaluator::evaluate_expr_to_expr(&e).ok();
  let w = "$WoxiWave$";
  // With t = -I Log[w] a wave E^(I k t) is the power w^k.
  let powers = ev(crate::syntax::substitute_variable(
    &ev(call1("TrigToExp", e.clone()))?,
    t_var,
    &times2(neg(id_expr("I")), call1("Log", id_expr(w))),
  ))?;
  let powers = ev(call1("Expand", powers))?;
  let mut terms: Vec<(i128, Vec<Expr>)> = Vec::new();
  for term in super::polynomial_ast::collect_additive_terms(&powers) {
    let (waves, constants): (Vec<Expr>, Vec<Expr>) =
      super::polynomial_ast::together::flatten_times_args(
        std::slice::from_ref(&term),
      )
      .into_iter()
      .partition(|f| super::polynomial_ast::contains_var(f, w));
    let mut frequency = 0;
    for wave in &waves {
      if matches!(wave, Expr::Identifier(base) if base == w) {
        frequency += 1;
        continue;
      }
      match super::symbolic_sums::as_power(wave) {
        Some((Expr::Identifier(ref base), Expr::Integer(k))) if base == w => {
          frequency += k;
        }
        _ => return None,
      }
    }
    let constant = times(constants);
    match terms.iter_mut().find(|(k, _)| *k == frequency) {
      Some((_, sum)) => sum.push(constant),
      None => terms.push((frequency, vec![constant])),
    }
  }
  let mut out = Vec::new();
  for (k, sum) in terms {
    let value = if sum.len() > 1 {
      ev(call1("Together", plus(sum)))?
    } else {
      ev(plus(sum))?
    };
    if !matches!(value, Expr::Integer(0)) {
      out.push((k, value));
    }
  }
  Some(out)
}

/// `n` equal to one of `ks`, which are ascending: neighbors are a range.
fn among_integers(n: &Expr, ks: &[i128]) -> Expr {
  let mut runs: Vec<(i128, i128)> = Vec::new();
  for k in ks {
    match runs.last_mut() {
      Some((_, last)) if *last + 1 == *k => *last = *k,
      _ => runs.push((*k, *k)),
    }
  }
  runs
    .into_iter()
    .map(|(low, high)| {
      if low == high {
        call("Equal", vec![n.clone(), Expr::Integer(low)])
      } else {
        call(
          "Inequality",
          vec![
            Expr::Integer(low - 1),
            id_expr("Less"),
            n.clone(),
            id_expr("Less"),
            Expr::Integer(high + 1),
          ],
        )
      }
    })
    .reduce(|a, b| binop(BinaryOperator::Or, a, b))
    .unwrap_or_else(|| bool_expr(false))
}

/// The Fourier coefficient of a trigonometric polynomial.
fn wave_fourier_coefficient(
  f: &Expr,
  t_var: &str,
  n: &Expr,
) -> Result<Option<Expr>, InterpreterError> {
  use crate::functions::dsolve_tools::mentions_head;
  let trigonometric = mentions_head(f, "Cos") || mentions_head(f, "Sin");
  if crate::functions::calculus_ast::is_constant_wrt(f, t_var) {
    return Ok(None);
  }
  let Some(terms) = trigonometric_terms(f, t_var) else {
    return Ok(None);
  };
  if let Expr::Integer(n) = n {
    return Ok(Some(
      terms
        .into_iter()
        .find(|(k, _)| k == n)
        .map_or(Expr::Integer(0), |(_, value)| value),
    ));
  }
  if !matches!(n, Expr::Identifier(_)) {
    return Ok(None);
  }
  if !trigonometric {
    let waves = terms
      .into_iter()
      .map(|(k, value)| {
        let at = minus2(n.clone(), Expr::Integer(k));
        times2(value, call1("DiscreteDelta", at))
      })
      .collect();
    return crate::evaluator::evaluate_expr_to_expr(&plus(waves)).map(Some);
  }
  let mut groups: Vec<(Expr, Vec<i128>)> = Vec::new();
  for (k, value) in terms {
    match groups
      .iter_mut()
      .find(|(v, _)| crate::evaluator::expr_equal(v, &value))
    {
      Some((_, ks)) => ks.push(k),
      None => groups.push((value, vec![k])),
    }
  }
  groups.sort_by(|a, b| super::list_helpers_ast::canonical_cmp(&a.0, &b.0));
  let inexact = groups
    .iter()
    .any(|(v, _)| crate::syntax::contains_inexact(v));
  let pieces: Vec<Expr> = groups
    .into_iter()
    .map(|(value, mut ks)| {
      ks.sort_unstable();
      Expr::List(vec![value, among_integers(n, &ks)].into())
    })
    .collect();
  Ok(Some(call(
    "Piecewise",
    vec![
      Expr::List(pieces.into()),
      if inexact {
        Expr::Real(0.0)
      } else {
        Expr::Integer(0)
      },
    ],
  )))
}

/// The coefficient of a sum with terms that are free of `t` and no rational
/// numbers: they only belong to `n == 0`.
fn with_constant_terms(
  args: &[Expr],
  t_var: &str,
) -> Result<Option<Expr>, InterpreterError> {
  let (constants, rest): (Vec<Expr>, Vec<Expr>) =
    super::polynomial_ast::collect_additive_terms(&args[0])
      .into_iter()
      .partition(|t| crate::functions::calculus_ast::is_constant_wrt(t, t_var));
  if rest.is_empty()
    || constants
      .iter()
      .all(|c| crate::functions::math_ast::expr_to_rational(c).is_some())
  {
    return Ok(None);
  }
  let mut plain = args.to_vec();
  plain[0] = crate::evaluator::evaluate_expr_to_expr(&plus(rest))?;
  let value = fourier_coefficient_ast(&plain)?;
  let Expr::FunctionCall { name, args: parts } = &value else {
    return Ok(None);
  };
  if name != "Piecewise" {
    return Ok(None);
  }
  let [Expr::List(pieces), otherwise] = &parts[..] else {
    return Ok(None);
  };
  let [Expr::List(piece)] = &pieces[..] else {
    return Ok(None);
  };
  let mut mean = constants;
  mean.push(piece[0].clone());
  let mean = crate::evaluator::evaluate_expr_to_expr(&plus(mean))?;
  Ok(Some(call(
    "Piecewise",
    vec![
      Expr::List(vec![Expr::List(vec![mean, piece[1].clone()].into())].into()),
      otherwise.clone(),
    ],
  )))
}

/// The sine or cosine coefficient of a sum of sines and cosines of whole
/// multiples of `t`.
fn wave_half_range_coefficient(
  sine: bool,
  f: &Expr,
  t_var: &str,
  n: &Expr,
) -> Result<Option<Expr>, InterpreterError> {
  let terms = super::polynomial_ast::collect_additive_terms(f);
  let mut waves: Vec<(bool, i128, Expr)> = Vec::new();
  for term in &terms {
    let (waving, constants): (Vec<Expr>, Vec<Expr>) =
      super::polynomial_ast::together::flatten_times_args(
        std::slice::from_ref(term),
      )
      .into_iter()
      .partition(|f| super::polynomial_ast::contains_var(f, t_var));
    let (wave_is_sine, k) = match &waving[..] {
      [] if !sine => (false, 0),
      [Expr::FunctionCall { name, args: at }]
        if matches!(name.as_str(), "Sin" | "Cos") && at.len() == 1 =>
      {
        match super::symbolic_sums::linear(&at[0], t_var) {
          Some((Expr::Integer(k), Expr::Integer(0))) if k > 0 => {
            (name == "Sin", k)
          }
          _ => return Ok(None),
        }
      }
      _ => return Ok(None),
    };
    waves.push((wave_is_sine, k, times(constants)));
  }
  if waves.iter().all(|(_, k, _)| *k == 0)
    || waves.len() > 1 && waves.iter().any(|(s, ..)| *s != sine)
  {
    return Ok(None);
  }
  let coefficient = |(wave_is_sine, k, constant): (bool, i128, Expr)| {
    if wave_is_sine == sine {
      let scale = Expr::Integer(if k == 0 { 2 } else { 1 });
      let at = minus2(n.clone(), Expr::Integer(k));
      return times(vec![scale, constant, call1("DiscreteDelta", at)]);
    }
    let template = match (sine, k % 2 == 0) {
      (true, false) => "(2 (1 + (-1)^n$) n$)/((-k$^2 + n$^2) Pi)",
      (true, true) => "(-2 (-1 + (-1)^n$) n$)/((-k$^2 + n$^2) Pi)",
      (false, false) => "(-2 k$ (1 + (-1)^n$))/((-k$^2 + n$^2) Pi)",
      (false, true) => "(2 k$ (-1 + (-1)^n$))/((-k$^2 + n$^2) Pi)",
    };
    times2(
      constant,
      super::primitive_rules::form(
        template,
        &[("n$", n), ("k$", &Expr::Integer(k))],
      ),
    )
  };
  if let Expr::Integer(m) = n
    && waves.iter().any(|(s, k, _)| *s != sine && k == m)
  {
    return Ok(None);
  }
  if !matches!(n, Expr::Identifier(_) | Expr::Integer(_)) {
    return Ok(None);
  }
  crate::evaluator::evaluate_expr_to_expr(&plus(
    waves.into_iter().map(coefficient).collect(),
  ))
  .map(Some)
}

/// The coefficient `head[c f, t, n]` of a function with a factor `c` that is
/// no rational number but free of `t`: `c` times that of `f`.
fn with_constant_factor(
  head: &str,
  args: &[Expr],
  t_var: &str,
) -> Result<Option<Expr>, InterpreterError> {
  let (constants, rest): (Vec<Expr>, Vec<Expr>) =
    super::polynomial_ast::together::flatten_times_args(std::slice::from_ref(
      &args[0],
    ))
    .into_iter()
    .partition(|f| {
      crate::functions::math_ast::expr_to_rational(f).is_none()
        && !crate::syntax::contains_inexact(f)
        && crate::functions::calculus_ast::is_constant_wrt(f, t_var)
    });
  if constants.is_empty() {
    return Ok(None);
  }
  let ev = crate::evaluator::evaluate_expr_to_expr;
  let mut plain = args.to_vec();
  plain[0] = ev(&times(rest))?;
  let value = crate::evaluator::evaluate_function_call_ast(head, &plain)?;
  if crate::functions::dsolve_tools::mentions_head(&value, head) {
    return Ok(None);
  }
  let scaled = |e: &Expr| {
    let mut factors = constants.clone();
    factors.push(e.clone());
    ev(&times(factors))
  };
  if let Expr::FunctionCall { name, args: parts } = &value
    && name == "Piecewise"
    && let [Expr::List(pieces), otherwise] = &parts[..]
  {
    let pieces = pieces
      .iter()
      .map(|piece| match piece {
        Expr::List(pair) if pair.len() == 2 => {
          Ok(Expr::List(vec![scaled(&pair[0])?, pair[1].clone()].into()))
        }
        other => Ok(other.clone()),
      })
      .collect::<Result<Vec<_>, InterpreterError>>()?;
    return Ok(Some(call(
      "Piecewise",
      vec![Expr::List(pieces.into()), scaled(otherwise)?],
    )));
  }
  scaled(&value).map(Some)
}

// ─── FourierSinCoefficient / FourierCosCoefficient ───────────────────

/// Half-range Fourier sine/cosine coefficients over (0, Pi) for single
/// monomials c*t^k (k <= 3), in wolframscript's closed forms.
pub fn fourier_sin_cos_coefficient_ast(
  args: &[Expr],
  sine: bool,
) -> Result<Expr, InterpreterError> {
  let head = if sine {
    "FourierSinCoefficient"
  } else {
    "FourierCosCoefficient"
  };
  let unevaluated = |args: &[Expr]| unevaluated(head, args);
  if args.len() != 3 {
    return Ok(unevaluated(args));
  }
  let t_var = match &args[1] {
    Expr::Identifier(v) => v.clone(),
    _ => return Ok(unevaluated(args)),
  };
  let n_arg = args[2].clone();
  // The formula for a multiple of `t` takes any number.
  if sine
    && !matches!(&n_arg, Expr::Identifier(_) | Expr::Integer(_))
    && crate::functions::predicate_ast::is_numeric_q(&n_arg)
  {
    let (variable, constants): (Vec<Expr>, Vec<Expr>) =
      crate::functions::polynomial_ast::collect_multiplicative_factors(
        &args[0],
      )
      .into_iter()
      .partition(|f| crate::functions::polynomial_ast::contains_var(f, &t_var));
    if matches!(&variable[..], [Expr::Identifier(t)] if *t == t_var) {
      let mut factors = constants;
      factors.extend([
        Expr::Integer(-2),
        pow2(Expr::Integer(-1), n_arg.clone()),
        pow2(n_arg, Expr::Integer(-1)),
      ]);
      return crate::evaluator::evaluate_expr_to_expr(&times(factors));
    }
  }
  if !matches!(&n_arg, Expr::Identifier(_) | Expr::Integer(_)) {
    return Ok(unevaluated(args));
  }
  // On `(0, Pi)` an absolute value of `t` is `t` itself.
  let mut args = args.to_vec();
  if (sine || matches!(&n_arg, Expr::Integer(_)))
    && ["Abs", "Sign"]
      .iter()
      .any(|h| crate::functions::dsolve_tools::mentions_head(&args[0], h))
  {
    let positive = call("Greater", vec![args[1].clone(), Expr::Integer(0)]);
    let refined = crate::evaluator::evaluate_expr_to_expr(&call(
      "Refine",
      vec![args[0].clone(), positive],
    ))?;
    let given = std::mem::replace(&mut args[0], refined);
    let value = half_range_of_smooth(&args, sine, head, &t_var, &n_arg)?;
    if crate::functions::dsolve_tools::mentions_head(&value, head) {
      args[0] = given;
      return Ok(unevaluated(&args));
    }
    return Ok(value);
  }
  half_range_of_smooth(&args, sine, head, &t_var, &n_arg)
}

fn half_range_of_smooth(
  args: &[Expr],
  sine: bool,
  head: &str,
  t_var: &str,
  n_arg: &Expr,
) -> Result<Expr, InterpreterError> {
  let value = half_range_coefficient(args, sine, head, t_var, n_arg)?;
  // A given coefficient is an integral over (0, Pi) whatever the function.
  if let Expr::Integer(k) = n_arg
    && crate::functions::dsolve_tools::mentions_head(&value, head)
    && let Some(integral) = half_range_integral(sine, &args[0], &args[1], *k)?
  {
    return Ok(integral);
  }
  Ok(value)
}

/// `2/Pi` times the integral of `f Sin[k t]` or `f Cos[k t]` over `(0, Pi)`,
/// where `t` is positive.
fn half_range_integral(
  sine: bool,
  f: &Expr,
  t: &Expr,
  k: i128,
) -> Result<Option<Expr>, InterpreterError> {
  let ev = crate::evaluator::evaluate_expr_to_expr;
  if sine && k == 0 {
    return Ok(Some(Expr::Integer(0)));
  }
  let angle = times2(Expr::Integer(k), t.clone());
  let wave = call1(if sine { "Sin" } else { "Cos" }, angle);
  let range =
    Expr::List(vec![t.clone(), Expr::Integer(0), const_expr("Pi")].into());
  let integral = crate::quietly(|| {
    ev(&call("Integrate", vec![times2(f.clone(), wave), range]))
  })?;
  if !crate::functions::calculus_ast::is_constant_wrt(
    &integral,
    &crate::syntax::expr_to_string(t),
  ) || crate::functions::dsolve_tools::mentions_head(&integral, "Integrate")
  {
    return Ok(None);
  }
  let integral = match &integral {
    Expr::FunctionCall { name, args }
      if name == "ConditionalExpression" && args.len() == 2 =>
    {
      args[0].clone()
    }
    _ => integral,
  };
  let value = times(vec![div2(Expr::Integer(2), const_expr("Pi")), integral]);
  let t_name = crate::syntax::expr_to_string(t);
  let form = if poly_coeffs(f, &t_name).is_some() {
    "Expand"
  } else {
    "Simplify"
  };
  ev(&call1(form, value)).map(Some)
}

/// `2/Pi` times the integral of `c t^k` with `Sin[n t]` or `Cos[n t]` over
/// `(0, Pi)`. Integrating by parts leaves at `Pi` every other derivative of
/// the power, with alternating signs, and at 0 the last one, if the wave does
/// not vanish there.
fn power_half_range_coefficient(
  sine: bool,
  k: i128,
  c: Frac,
  n: &Expr,
) -> Option<Expr> {
  let pi = || const_expr("Pi");
  let alternating = || pow2(Expr::Integer(-1), n.clone());
  // k!/(k - j)!, the factor of the j-th derivative.
  let falling =
    |j: i128| (0..j).try_fold(1i128, |product, i| product.checked_mul(k - i));
  let first = i128::from(!sine);
  let lead = falling(first)?;
  let at_zero = (k - first) % 2 == 0;
  // In terms of (n Pi)^(k - j), from the last derivative down.
  let mut terms = Vec::new();
  let mut constant = None;
  let mut j = k - (k - first) % 2;
  while j >= first {
    let sign = if ((j - first) / 2) % 2 == 0 { 1 } else { -1 };
    let factor = Expr::Integer(sign * falling(j)? / lead);
    let degree = k - j;
    if degree == 0 {
      constant = Some(factor);
    } else {
      let mut factors = vec![factor];
      if at_zero {
        factors.push(alternating());
      }
      if degree > 1 || !at_zero {
        let rest = if at_zero { degree } else { degree - 1 };
        if rest > 0 {
          factors.push(pow2(n.clone(), Expr::Integer(rest)));
          factors.push(pow2(pi(), Expr::Integer(rest)));
        }
      }
      terms.push(times(factors));
    }
    j -= 2;
  }
  if let Some(factor) = constant {
    terms.insert(0, times2(factor, plus2(Expr::Integer(-1), alternating())));
  }
  let scale = frac(2 * if sine { -1 } else { 1 } * lead * c.0, c.1);
  let mut above =
    vec![crate::functions::math_ast::make_rational(scale.0, scale.1)];
  let mut below = vec![];
  if at_zero {
    below.push(pow2(n.clone(), Expr::Integer(k + 1)));
    below.push(pi());
  } else {
    above.push(alternating());
    below.push(pow2(n.clone(), Expr::Integer(k)));
  }
  above.push(plus(terms));
  let value = div2(times(above), times(below));
  crate::evaluator::evaluate_expr_to_expr(&value).ok()
}

fn half_range_coefficient(
  args: &[Expr],
  sine: bool,
  head: &str,
  t_var: &str,
  n_arg: &Expr,
) -> Result<Expr, InterpreterError> {
  let unevaluated = |args: &[Expr]| unevaluated(head, args);
  let (t_var, n_arg) = (t_var.to_string(), n_arg.clone());

  if (sine
    || !matches!(&n_arg, Expr::Identifier(_))
    || !crate::functions::calculus_ast::is_constant_wrt(&args[0], &t_var))
    && let Some(value) = with_constant_factor(head, args, &t_var)?
  {
    return Ok(value);
  }
  if let Some(value) =
    wave_half_range_coefficient(sine, &args[0], &t_var, &n_arg)?
  {
    return Ok(value);
  }
  // Nothing has no waves, and a constant only the zeroth cosine.
  if matches!(&args[0], Expr::Integer(0))
    || !sine
      && matches!(&n_arg, Expr::Identifier(_))
      && !matches!(&args[0], Expr::Integer(1))
      && crate::functions::calculus_ast::is_constant_wrt(&args[0], &t_var)
  {
    return Ok(Expr::Integer(0));
  }
  // Higher powers at a given cosine: the integral itself.
  if !sine
    && matches!(&n_arg, Expr::Integer(_))
    && poly_coeffs(&args[0], &t_var).is_some_and(|c| c.len() > 4)
  {
    let wave = call1("Cos", times2(n_arg.clone(), args[1].clone()));
    return crate::evaluator::evaluate_expr_to_expr(&call1(
      "Together",
      times(vec![
        div2(Expr::Integer(2), const_expr("Pi")),
        call(
          "Integrate",
          vec![
            times2(args[0].clone(), wave),
            Expr::List(
              vec![args[1].clone(), Expr::Integer(0), const_expr("Pi")].into(),
            ),
          ],
        ),
      ]),
    ));
  }

  // Single monomial c*t^k with rational c
  let Some(coeffs) = poly_coeffs(&args[0], &t_var) else {
    return Ok(unevaluated(args));
  };
  let nonzero: Vec<(usize, Frac)> = coeffs
    .iter()
    .enumerate()
    .filter(|(_, f)| f.0 != 0)
    .map(|(k, f)| (k, *f))
    .collect();
  if nonzero.len() != 1 {
    return Ok(unevaluated(args));
  }
  let (k, c) = nonzero[0];
  if k > 3 {
    return Ok(
      match power_half_range_coefficient(sine, k as i128, c, &n_arg) {
        Some(value) if matches!(&n_arg, Expr::Identifier(_)) => value,
        _ => unevaluated(args),
      },
    );
  }

  let pow = |b: Expr, e: i128| pow2(b, Expr::Integer(e));
  let pi = || const_expr("Pi");
  let n_e = || n_arg.clone();
  let m1 = || pow2(Expr::Integer(-1), n_arg.clone());
  let scaled = |base: i128| -> Expr {
    let f = frac(base * c.0, c.1);
    if f.1 == 1 {
      Expr::Integer(f.0)
    } else {
      call("Rational", vec![Expr::Integer(f.0), Expr::Integer(f.1)])
    }
  };
  // 2 - 2*(-1)^n + (-1)^n*n^2*Pi^2
  let bracket2 = || {
    plus(vec![
      Expr::Integer(2),
      times(vec![Expr::Integer(-2), m1()]),
      times(vec![m1(), pow(n_e(), 2), pow(pi(), 2)]),
    ])
  };

  // Cosine at n = 0: the mean integral (2/Pi) Integrate[f, {t, 0, Pi}]
  if !sine && matches!(&n_arg, Expr::Integer(0)) {
    let value = match k {
      0 => scaled(2),
      1 => times(vec![scaled(1), pi()]),
      2 => div2(times(vec![scaled(2), pow(pi(), 2)]), Expr::Integer(3)),
      3 => div2(times(vec![scaled(1), pow(pi(), 3)]), Expr::Integer(2)),
      _ => return Ok(unevaluated(args)),
    };
    return crate::evaluator::evaluate_expr_to_expr(&value);
  }

  let general: Expr = if sine {
    match k {
      // (-2*(-1 + (-1)^n))/(n*Pi)
      0 => div2(
        times(vec![scaled(-2), plus(vec![Expr::Integer(-1), m1()])]),
        times(vec![n_e(), pi()]),
      ),
      // (-2*(-1)^n)/n
      1 => div2(times(vec![scaled(-2), m1()]), n_e()),
      // (-2*(2 - 2*(-1)^n + (-1)^n*n^2*Pi^2))/(n^3*Pi)
      2 => div2(
        times(vec![scaled(-2), bracket2()]),
        times(vec![pow(n_e(), 3), pi()]),
      ),
      // (-2*(-1)^n*(-6 + n^2*Pi^2))/n^3
      3 => div2(
        times(vec![
          scaled(-2),
          m1(),
          plus(vec![
            Expr::Integer(-6),
            times(vec![pow(n_e(), 2), pow(pi(), 2)]),
          ]),
        ]),
        pow(n_e(), 3),
      ),
      _ => return Ok(unevaluated(args)),
    }
  } else {
    match k {
      // 2*DiscreteDelta[n]
      0 => times(vec![scaled(2), call1("DiscreteDelta", n_e())]),
      // (2*(-1 + (-1)^n))/(n^2*Pi)
      1 => div2(
        times(vec![scaled(2), plus(vec![Expr::Integer(-1), m1()])]),
        times(vec![pow(n_e(), 2), pi()]),
      ),
      // (4*(-1)^n)/n^2
      2 => div2(times(vec![scaled(4), m1()]), pow(n_e(), 2)),
      // (6*(2 - 2*(-1)^n + (-1)^n*n^2*Pi^2))/(n^4*Pi)
      3 => div2(
        times(vec![scaled(6), bracket2()]),
        times(vec![pow(n_e(), 4), pi()]),
      ),
      _ => return Ok(unevaluated(args)),
    }
  };

  match &n_arg {
    // Numeric order: evaluate the closed form (n = 0 for sine emits the
    // same division-by-zero messages wolframscript shows, then echoes
    // the call unevaluated)
    Expr::Integer(n_val) => {
      let evaluated = crate::evaluator::evaluate_expr_to_expr(&general)?;
      if *n_val == 0 {
        return Ok(unevaluated(args));
      }
      Ok(evaluated)
    }
    _ => Ok(general),
  }
}
