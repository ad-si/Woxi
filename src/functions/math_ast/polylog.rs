use super::*;
#[allow(unused_imports)]
use crate::functions::math_ast::bigfloat_fast::FastTranscendental;

/// PolyLog[s, z] - Polylogarithm function Li_s(z)
pub fn polylog_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 2 {
    return Err(InterpreterError::EvaluationError(
      "PolyLog expects exactly 2 arguments".into(),
    ));
  }

  let s_expr = &args[0];
  let z_expr = &args[1];

  // PolyLog[s, 0] = 0 for any s
  if matches!(z_expr, Expr::Integer(0)) {
    return Ok(Expr::Integer(0));
  }

  // PolyLog[s, 1] for integer s >= 2: return Zeta[s].
  // For symbolic s, Wolfram keeps PolyLog[s, 1] unevaluated — we match that.
  if matches!(z_expr, Expr::Integer(1))
    && let Expr::Integer(n) = s_expr
    && *n >= 2
  {
    return zeta_ast(&[Expr::Integer(*n)]);
  }

  // PolyLog[s, 1] for an exact rational s > 1 is Zeta[s].
  if matches!(z_expr, Expr::Integer(1))
    && matches!(s_expr, Expr::FunctionCall { name, .. } if name == "Rational")
    && try_eval_to_f64(s_expr).is_some_and(|sf| sf > 1.0)
  {
    return zeta_ast(std::slice::from_ref(s_expr));
  }

  // An exact rational order with an inexact argument evaluates numerically.
  if matches!(s_expr, Expr::FunctionCall { name, .. } if name == "Rational")
    && matches!(z_expr, Expr::Real(_))
    && let (Some(sf), Some(zf)) =
      (try_eval_to_f64(s_expr), try_eval_to_f64(z_expr))
  {
    return Ok(polylog_fractional_order(sf, zf));
  }

  // A non-real numeric order with an inexact order or argument evaluates
  // numerically.
  // So does a numeric order with a non-real inexact argument (an exact
  // order at most 1 has closed forms, handled below).
  if (contains_inexact_real(s_expr) || contains_inexact_real(z_expr))
    && !matches!(s_expr, Expr::Integer(n) if *n <= 1)
    && let Some(s) = try_extract_complex_float(s_expr)
    && let Some(z) = try_extract_complex_float(z_expr)
    && (s.1 != 0.0 || z.1 != 0.0)
    && let Some((re, im)) = polylog_complex_any(s, z)
  {
    return Ok(build_complex_float_expr(re, im));
  }

  match s_expr {
    Expr::Integer(s) => {
      return polylog_integer_s(*s, z_expr, args);
    }
    Expr::Real(sf)
      if sf.fract() != 0.0
        && let Some(z) = try_extract_complex_float(z_expr)
        && z.1 != 0.0
        && let Some((re, im)) = polylog_complex(*sf, z) =>
    {
      return Ok(build_complex_float_expr(re, im));
    }
    Expr::Real(sf) => {
      // A machine-real order numericizes the whole call, so the argument may be
      // any exact numeric (an integer, a Rational such as 1/2, or a constant
      // expression like Pi/4) — not only Integer/Real. `PolyLog[2., 1/2]` must
      // evaluate, matching wolframscript.
      if let Some(zf) = try_eval_to_f64(z_expr) {
        if sf.fract() != 0.0 {
          return Ok(polylog_fractional_order(*sf, zf));
        }
        // The logarithm -Log[1 - z] at its singularity, and its derivatives.
        if *sf <= 1.0 && zf == 1.0 {
          return Ok(id_expr(if *sf == 1.0 {
            "Indeterminate"
          } else {
            "ComplexInfinity"
          }));
        }
        if (2.0..=200.0).contains(sf)
          && let Some((re, im)) = polylog_integer_real_f64(*sf as usize, zf)
        {
          return Ok(if im == 0.0 {
            Expr::Real(re)
          } else {
            build_complex_float_expr(re, im)
          });
        }
        if sf.fract() == 0.0 && (2.0..=60.0).contains(sf) && zf > 1.0 {
          let (re, im) = polylog_integer_above_one(*sf as usize, zf);
          return Ok(build_complex_float_expr(re, im));
        }
        return Ok(Expr::Real(polylog_numeric(*sf, zf)));
      }
    }
    _ => {}
  }

  // PolyLog[s, -1] = -(1 - 2^(1 - s)) Zeta[s] for symbolic s (the alternating
  // zeta / Dirichlet-eta relation). Integer and real s are handled above.
  if matches!(z_expr, Expr::Integer(-1)) {
    return polylog_at_neg1_symbolic(s_expr);
  }

  Ok(unevaluated("PolyLog", args))
}

/// PolyLog[s, -1] = -(1 - 2^(1 - s)) Zeta[s] for a symbolic order `s`.
fn polylog_at_neg1_symbolic(s: &Expr) -> Result<Expr, InterpreterError> {
  // 2^(1 - s)
  let pow = pow(
    Expr::Integer(2),
    plus(vec![Expr::Integer(1), neg(s.clone())]),
  );
  // 1 - 2^(1 - s)
  let inner = plus(vec![Expr::Integer(1), neg(pow)]);
  // -(1 - 2^(1 - s)) Zeta[s]
  let result = times(vec![Expr::Integer(-1), inner, call1("Zeta", s.clone())]);
  crate::evaluator::evaluate_expr_to_expr(&result)
}

fn polylog_integer_s(
  s: i128,
  z_expr: &Expr,
  orig_args: &[Expr],
) -> Result<Expr, InterpreterError> {
  // s = 1: PolyLog[1, z] = -Log[1-z]
  if s == 1 {
    return polylog_s1(z_expr);
  }

  // s = 0: PolyLog[0, z] = z/(1-z)
  if s == 0 {
    return polylog_s0(z_expr);
  }

  // s < 0: rational function via Eulerian numbers
  if s < 0 {
    // The n Eulerian numbers of the closed form must fit in memory.
    crate::evaluator::reserve_memory(
      s.unsigned_abs()
        .saturating_mul(std::mem::size_of::<Expr>() as u128),
    )?;
    return polylog_negative_s((-s) as usize, z_expr);
  }

  // s >= 2: special values at z = 0, 1, -1, 1/2
  match z_expr {
    Expr::Integer(0) => return Ok(Expr::Integer(0)),
    Expr::Integer(1) => {
      // PolyLog[s, 1] = Zeta[s]
      return zeta_ast(&[Expr::Integer(s)]);
    }
    Expr::Integer(-1) => {
      // PolyLog[s, -1] = -(1 - 2^{1-s}) * Zeta[s]
      return Ok(polylog_at_neg1(s));
    }
    Expr::Real(f)
      if s <= 200
        && let Some((re, im)) = polylog_integer_real_f64(s as usize, *f) =>
    {
      return Ok(if im == 0.0 {
        Expr::Real(re)
      } else {
        build_complex_float_expr(re, im)
      });
    }
    Expr::Real(f) if *f > 1.0 && s <= 60 => {
      let (re, im) = polylog_integer_above_one(s as usize, *f);
      return Ok(build_complex_float_expr(re, im));
    }
    Expr::Real(f) => {
      return Ok(Expr::Real(polylog_numeric(s as f64, *f)));
    }
    Expr::FunctionCall {
      name: rname,
      args: rargs,
    } if rname == "Rational"
      && rargs.len() == 2
      && matches!(
        (&rargs[0], &rargs[1]),
        (Expr::Integer(1), Expr::Integer(2))
      ) =>
    {
      // Known closed forms at z = 1/2.
      if let Some(expr) = polylog_at_half(s) {
        return Ok(expr);
      }
    }
    _ => {}
  }

  Ok(unevaluated("PolyLog", orig_args))
}

/// PolyLog[1, z] = -Log[1-z]
fn polylog_s1(z_expr: &Expr) -> Result<Expr, InterpreterError> {
  match z_expr {
    Expr::Integer(0) => Ok(Expr::Integer(0)),
    Expr::Integer(1) => Ok(id_expr("Infinity")),
    Expr::Integer(z) => {
      // 1-z is an integer, construct -Log[1-z]
      let one_minus_z = Expr::Integer(1 - z);
      Ok(times2(Expr::Integer(-1), call1("Log", one_minus_z)))
    }
    Expr::FunctionCall {
      name,
      args: rat_args,
    } if name == "Rational" && rat_args.len() == 2 => {
      if let (Expr::Integer(p), Expr::Integer(q)) = (&rat_args[0], &rat_args[1])
      {
        // 1 - p/q = (q-p)/q
        let one_minus_z = make_rational(q - p, *q);
        // Evaluate Log to get simplification (e.g., Log[1/2] → -Log[2])
        let log_val = log_ast(&[one_minus_z])?;
        // Negate: -Log[1 - p/q], simplifying double negation
        match &log_val {
          Expr::BinaryOp {
            op: BinaryOperator::Times,
            left,
            right,
          } if matches!(left.as_ref(), Expr::Integer(-1)) => {
            // -(-expr) = expr
            Ok(*right.clone())
          }
          _ => Ok(times2(Expr::Integer(-1), log_val)),
        }
      } else {
        Ok(polylog_s1_symbolic(z_expr))
      }
    }
    Expr::Real(f) => {
      let result = -(1.0 - f).ln();
      Ok(Expr::Real(result))
    }
    _ => Ok(polylog_s1_symbolic(z_expr)),
  }
}

fn polylog_s1_symbolic(z_expr: &Expr) -> Expr {
  let one_minus_z = minus2(Expr::Integer(1), z_expr.clone());
  times2(Expr::Integer(-1), call1("Log", one_minus_z))
}

/// PolyLog[0, z] = z/(1-z)
fn polylog_s0(z_expr: &Expr) -> Result<Expr, InterpreterError> {
  match z_expr {
    Expr::Integer(0) => Ok(Expr::Integer(0)),
    Expr::Integer(1) => Ok(id_expr("ComplexInfinity")),
    Expr::Integer(z) => {
      // z/(1-z) as rational
      Ok(make_rational(*z, 1 - z))
    }
    Expr::Real(f) => Ok(Expr::Real(f / (1.0 - f))),
    _ => {
      // z/(1-z)
      let result =
        div2(z_expr.clone(), minus2(Expr::Integer(1), z_expr.clone()));
      // Fold an exact rational z (PolyLog[0, 1/2] = 1); keep symbolic z.
      if matches!(z_expr, Expr::FunctionCall { name, .. } if name == "Rational")
        || try_extract_complex_exact(z_expr).is_some()
      {
        crate::evaluator::evaluate_expr_to_expr(&result)
      } else {
        Ok(result)
      }
    }
  }
}

/// PolyLog[-n, z] for n >= 1 using Eulerian numbers
fn polylog_negative_s(
  n: usize,
  z_expr: &Expr,
) -> Result<Expr, InterpreterError> {
  match z_expr {
    Expr::Integer(0) => return Ok(Expr::Integer(0)),
    Expr::Integer(1) => {
      return Ok(id_expr("ComplexInfinity"));
    }
    // Inexact input → machine number.
    Expr::Real(f) => return Ok(Expr::Real(polylog_numeric(-(n as f64), *f))),
    _ => {}
  }
  // Exact numeric z (integer or rational) folds via the rational closed form
  // below — the analytic continuation is valid for any z != 1, unlike the
  // numeric series which diverges for |z| >= 1.
  // An exact Gaussian rational (`I`, `2 + I`) folds the same way.
  let exact_numeric = matches!(z_expr, Expr::Integer(_))
    || matches!(z_expr, Expr::FunctionCall { name, .. } if name == "Rational")
    || try_extract_complex_exact(z_expr).is_some();

  // Compute Eulerian numbers A(n, k) for k = 0..n-1
  let eulerian = eulerian_numbers(n);

  // Build numerator: Σ A(n, k) * x^{k+1}
  let mut terms: Vec<Expr> = Vec::new();
  for (k, a) in eulerian.into_iter().enumerate() {
    use num_traits::{One, Zero};
    if a.is_zero() {
      continue;
    }
    let x_power = if k + 1 == 1 {
      z_expr.clone()
    } else {
      pow2(z_expr.clone(), Expr::Integer((k + 1) as i128))
    };
    let term = if a.is_one() {
      x_power
    } else {
      times2(crate::functions::math_ast::bigint_to_expr(a), x_power)
    };
    terms.push(term);
  }

  let numerator = if terms.len() == 1 {
    terms.into_iter().next().unwrap()
  } else {
    plus(terms)
  };

  // Denominator: (1 - x)^{n+1}
  let one_minus_x = minus2(Expr::Integer(1), z_expr.clone());
  let denominator = pow2(one_minus_x, Expr::Integer((n + 1) as i128));

  let result = div2(numerator, denominator);
  // Exact numeric z: fold the rational expression to a number (e.g.
  // PolyLog[-1, 1/2] = 2). Symbolic z keeps the x/(1-x)^... display form.
  if exact_numeric {
    crate::evaluator::evaluate_expr_to_expr(&result)
  } else {
    Ok(result)
  }
}

/// Compute Eulerian numbers A(n, k) for k = 0, ..., n-1
/// (exactly: they leave the i128 range from n = 35 on).
fn eulerian_numbers(n: usize) -> Vec<BigInt> {
  use num_traits::{One, Zero};
  if n == 0 {
    return vec![];
  }
  let mut a = vec![BigInt::zero(); n];
  a[0] = BigInt::one();
  for m in 2..=n {
    let mut new_a = vec![BigInt::zero(); n];
    new_a[0] = BigInt::one();
    for k in 1..m {
      new_a[k] = (k + 1) * &a[k] + (m - k) * &a[k - 1];
    }
    a = new_a;
  }
  a
}

/// PolyLog[s, -1] = -(1 - 2^{1-s}) * Zeta[s] for s >= 2
fn polylog_at_neg1(s: i128) -> Expr {
  let s_usize = s as usize;

  if s % 2 == 0 {
    // Even s: Zeta[s] is exact
    if let Some((b_num, b_den)) = bernoulli_number(s_usize) {
      if b_num == 0 {
        return Expr::Integer(0);
      }

      // Compute Zeta coefficient: |B_{2n}| * 2^{2n-1} / (2n)!
      let mut znum = b_num.abs();
      let mut zden = b_den.abs();
      for _ in 0..(s_usize - 1) {
        znum = match znum.checked_mul(2) {
          Some(v) => v,
          None => return unevaluated_polylog(s, -1),
        };
        (znum, zden) = rat_reduce(znum, zden);
      }
      for k in 1..=s_usize {
        zden = match zden.checked_mul(k as i128) {
          Some(v) => v,
          None => return unevaluated_polylog(s, -1),
        };
        (znum, zden) = rat_reduce(znum, zden);
      }

      // Multiply by -(1 - 2^{1-s}) = (1 - 2^{s-1}) / 2^{s-1}
      let exp2 = 1_i128 << (s_usize - 1);
      let coeff_num = 1 - exp2; // negative
      let coeff_den = exp2;

      let Some(mut final_num) = coeff_num.checked_mul(znum) else {
        return unevaluated_polylog(s, -1);
      };
      let Some(mut final_den) = coeff_den.checked_mul(zden) else {
        return unevaluated_polylog(s, -1);
      };
      (final_num, final_den) = rat_reduce(final_num, final_den);

      // Build coefficient * Pi^s
      let pi_power = pow2(id_expr("Pi"), Expr::Integer(s));

      if final_num.abs() == 1 && final_den == 1 {
        if final_num == 1 {
          return pi_power;
        }
        return times2(Expr::Integer(-1), pi_power);
      } else if final_num.abs() == 1 {
        return times2(make_rational(final_num, final_den), pi_power);
      } else if final_den == 1 {
        return times2(Expr::Integer(final_num), pi_power);
      }
      return div2(
        times2(Expr::Integer(final_num), pi_power),
        Expr::Integer(final_den),
      );
    }
  } else {
    // Odd s >= 3: Zeta stays symbolic
    // PolyLog[s, -1] = cn/cd * Zeta[s] where cn < 0
    let exp2 = 1_i128 << (s_usize - 1);
    let coeff_num = 1 - exp2;
    let coeff_den = exp2;
    let (cn, cd) = rat_reduce(coeff_num, coeff_den);

    let zeta_expr = call1("Zeta", Expr::Integer(s));

    if cd == 1 {
      return times2(Expr::Integer(cn), zeta_expr);
    }
    // Use (cn*Zeta[s])/cd format
    return div2(times2(Expr::Integer(cn), zeta_expr), Expr::Integer(cd));
  }

  unevaluated_polylog(s, -1)
}

/// Known exact closed forms of `PolyLog[s, 1/2]`.
///
///   PolyLog[2, 1/2] = Pi^2/12 - Log[2]^2/2
///   PolyLog[3, 1/2] = (-2*Pi^2*Log[2] + 4*Log[2]^3 + 21*Zeta[3])/24
fn polylog_at_half(s: i128) -> Option<Expr> {
  let pi = id_expr("Pi");
  let log2 = call1("Log", Expr::Integer(2));

  if s == 2 {
    // Pi^2/12 - Log[2]^2/2
    let pi2 = pow2(pi, Expr::Integer(2));
    let log2_sq = pow2(log2, Expr::Integer(2));
    let lhs = div2(pi2, Expr::Integer(12));
    let rhs = div2(log2_sq, Expr::Integer(2));
    return Some(minus2(lhs, rhs));
  }

  if s == 3 {
    // (-2*Pi^2*Log[2] + 4*Log[2]^3 + 21*Zeta[3])/24
    let pi2 = pow2(pi, Expr::Integer(2));
    // -2*Pi^2*Log[2]
    let term1 = times(vec![Expr::Integer(-2), pi2, log2.clone()]);
    // 4*Log[2]^3
    let log2_cubed = pow2(log2, Expr::Integer(3));
    let term2 = times2(Expr::Integer(4), log2_cubed);
    // 21*Zeta[3]
    let zeta3 = call1("Zeta", Expr::Integer(3));
    let term3 = times2(Expr::Integer(21), zeta3);
    let numer = plus(vec![term1, term2, term3]);
    return Some(div2(numer, Expr::Integer(24)));
  }

  None
}

fn unevaluated_polylog(s: i128, z: i128) -> Expr {
  call("PolyLog", vec![Expr::Integer(s), Expr::Integer(z)])
}

/// `PolyLog[s, z]` for a machine order `s` that is not a whole number and a
/// real `z`: complex on the branch cut `z > 1`.
fn polylog_fractional_order(s: f64, z: f64) -> Expr {
  if z == 1.0 {
    return if s > 1.0 {
      Expr::Real(super::zeta_functions::zeta_real_f64(s))
    } else {
      id_expr("ComplexInfinity")
    };
  }
  match polylog_complex(s, (z, 0.0)) {
    Some((re, im)) if z > 1.0 => build_complex_float_expr(re, im),
    Some((re, _)) => Expr::Real(re),
    None => Expr::Real(polylog_numeric(s, z)),
  }
}

/// Compute polylogarithm numerically using series summation
fn polylog_numeric(s: f64, z: f64) -> f64 {
  if z == 0.0 {
    return 0.0;
  }
  if z.abs() <= 1.0 {
    let mut sum = 0.0;
    let mut correction = 0.0;
    let mut z_power = z;
    for k in 1..=10000 {
      let denominator =
        if s.fract() == 0.0 && s >= i32::MIN as f64 && s <= i32::MAX as f64 {
          (k as f64).powi(s as i32)
        } else {
          (k as f64).powf(s)
        };
      let term = z_power / denominator;
      let next = sum + term;
      correction += if sum.abs() >= term.abs() {
        (sum - next) + term
      } else {
        (term - next) + sum
      };
      sum = next;
      // For nonnegative order inside the unit disk the remaining terms
      // are bounded by a geometric tail. Do not stop merely because a
      // single term is small relative to the accumulated value.
      let tail = if z.abs() < 1.0 && s >= 0.0 {
        term.abs() * z.abs() / (1.0 - z.abs())
      } else {
        term.abs()
      };
      // Keep the tail below the second-order error of compensated
      // summation, including when the result is close to a rounding tie.
      if tail < f64::EPSILON.powi(2) * (sum + correction).abs().max(1e-300) {
        break;
      }
      z_power *= z;
    }
    sum + correction
  } else if s <= 0.0 && s.fract() == 0.0 {
    polylog_nonpositive_integer(-s as usize, z)
  } else if z < -1.0 && s > 0.0 {
    -fermi_dirac_integral(s, (-z).ln())
  } else {
    f64::NAN
  }
}

/// Li_n(x) for an integer order n >= 2 and a real x > 1, on the branch cut
/// that starts at 1. The inversion formula
/// Li_n(z) = -(-1)^n Li_n(1/z) - (2 Pi I)^n/n! BernoulliB[n, 1/2 + Log[-z]/(2 Pi I)]
/// with the principal Log[-x] = Log[x] + I Pi gives the value wolframscript
/// returns, e.g. PolyLog[2, 2.] = Pi^2/4 - I Pi Log[2].
fn polylog_integer_above_one(n: usize, x: f64) -> (f64, f64) {
  use num_traits::ToPrimitive;
  type C = (f64, f64);
  let mul = |a: C, b: C| (a.0 * b.0 - a.1 * b.1, a.0 * b.1 + a.1 * b.0);
  let two_pi = 2.0 * std::f64::consts::PI;
  // t = 1/2 + (Log[x] + I Pi)/(2 Pi I) = 1 - I Log[x]/(2 Pi)
  let t: C = (1.0, -x.ln() / two_pi);
  // BernoulliB[n, t] = Σ_k Binomial[n, k] B_k t^(n-k), by Horner in t.
  let mut b: C = (0.0, 0.0);
  let mut binom = 1.0;
  let mut coeffs = Vec::with_capacity(n + 1);
  for k in 0..=n {
    let (num, den) = super::number_theory::bernoulli_big(k);
    let bk = num.to_f64().unwrap_or(0.0) / den.to_f64().unwrap_or(1.0);
    coeffs.push(binom * bk);
    binom = binom * (n - k) as f64 / (k + 1) as f64;
  }
  // coeffs[k] multiplies t^(n-k): Horner from k = 0 (highest power).
  for c in &coeffs {
    b = mul(b, t);
    b.0 += c;
  }
  // (2 Pi I)^n / n!
  let mut factor: C = (1.0, 0.0);
  for k in 1..=n {
    factor = mul(factor, (0.0, two_pi / k as f64));
  }
  let tail = mul(factor, b);
  let sign = if n.is_multiple_of(2) { -1.0 } else { 1.0 };
  let inverse = polylog_numeric(n as f64, 1.0 / x);
  (sign * inverse - tail.0, -tail.1)
}

/// Li_{-n}(z) = Σ A(n, k) z^(k+1) / (1 - z)^(n+1), valid for every z != 1.
fn polylog_nonpositive_integer(n: usize, z: f64) -> f64 {
  if n == 0 {
    return z / (1.0 - z);
  }
  let numerator: f64 = eulerian_numbers(n)
    .iter()
    .enumerate()
    .map(|(k, a)| {
      num_traits::ToPrimitive::to_f64(a).unwrap_or(f64::INFINITY)
        * z.powi(k as i32 + 1)
    })
    .sum();
  numerator / (1.0 - z).powi(n as i32 + 1)
}

/// The complete Fermi–Dirac integral
/// `1/Gamma(s) * Integral[t^(s-1) / (Exp[t - mu] + 1), {t, 0, Infinity}]`
/// for `s > 0`, which equals `-PolyLog[s, -Exp[mu]]`. The substitution
/// `t = u^(2/s)` removes the endpoint singularity of `t^(s-1)`, and the
/// remaining smooth integrand is summed with composite Gauss–Legendre panels.
fn fermi_dirac_integral(s: f64, mu: f64) -> f64 {
  const NODES: usize = 24;
  const PANELS: usize = 256;
  let (xs, ws) = gauss_legendre_nodes(NODES);
  let p = 2.0 / s;
  let t_max = mu.max(0.0) + 45.0;
  let u_max = t_max.powf(1.0 / p);
  let h = u_max / PANELS as f64;
  let mut sum = 0.0;
  for panel in 0..PANELS {
    let a = panel as f64 * h;
    for (x, w) in xs.iter().zip(&ws) {
      let u = a + 0.5 * h * (x + 1.0);
      let t = u.powf(p);
      let weight = 0.5 * h * w * p * u.powf(p * s - 1.0);
      sum += weight / ((t - mu).exp() + 1.0);
    }
  }
  sum / super::gamma::gamma_fn(s)
}

/// Nodes and weights of the `n`-point Gauss–Legendre rule on [-1, 1].
fn gauss_legendre_nodes(n: usize) -> (Vec<f64>, Vec<f64>) {
  let mut xs = vec![0.0; n];
  let mut ws = vec![0.0; n];
  for i in 0..n {
    let mut x =
      (std::f64::consts::PI * (i as f64 + 0.75) / (n as f64 + 0.5)).cos();
    let mut dp = 1.0;
    for _ in 0..100 {
      let (mut p0, mut p1) = (1.0, x);
      for k in 2..=n {
        let p2 = ((2 * k - 1) as f64 * x * p1 - (k - 1) as f64 * p0) / k as f64;
        p0 = p1;
        p1 = p2;
      }
      dp = n as f64 * (x * p1 - p0) / (x * x - 1.0);
      let dx = p1 / dp;
      x -= dx;
      if dx.abs() < 1e-15 {
        break;
      }
    }
    xs[i] = x;
    ws[i] = 2.0 / ((1.0 - x * x) * dp * dp);
  }
  (xs, ws)
}

/// Li_s(z) for a real non-integer order `s` and complex `z` with |Log[z]| ≤ 5:
/// the power series near the origin, and otherwise the expansion in
/// μ = Log[z],  Li_s(e^μ) = Γ(1-s) (-μ)^(s-1) + Σ_k ζ(s-k) μ^k / k!,
/// which converges for |μ| < 2π and so covers the unit circle.
pub(crate) fn polylog_complex(s: f64, z: (f64, f64)) -> Option<(f64, f64)> {
  type C = (f64, f64);
  let mul = |a: C, b: C| (a.0 * b.0 - a.1 * b.1, a.0 * b.1 + a.1 * b.0);
  let r = z.0.hypot(z.1);
  if s.fract() == 0.0 {
    return None;
  }
  if r <= 0.5 {
    let mut sum = (0.0, 0.0);
    let mut zk = z;
    for k in 1..=200 {
      let term = mul(zk, ((k as f64).powf(-s), 0.0));
      sum = (sum.0 + term.0, sum.1 + term.1);
      if term.0.hypot(term.1) <= 1e-17 * sum.0.hypot(sum.1).max(1e-300) {
        break;
      }
      zk = mul(zk, z);
    }
    return Some(sum);
  }
  let mu: C = (r.ln(), z.1.atan2(z.0));
  if mu.0.hypot(mu.1) > 5.0 {
    return None;
  }
  // Γ(1-s) (-μ)^(s-1) with the principal power.
  // (Adding 0 turns -0 into 0: on the cut z > 1 the argument is +π.)
  let neg_mu = (-mu.0, -mu.1 + 0.0);
  let (m, arg) = (neg_mu.0.hypot(neg_mu.1), neg_mu.1.atan2(neg_mu.0));
  let mag = super::gamma::gamma_fn(1.0 - s) * m.powf(s - 1.0);
  let mut sum = (mag * ((s - 1.0) * arg).cos(), mag * ((s - 1.0) * arg).sin());
  let mut mu_k: C = (1.0, 0.0);
  let mut factorial = 1.0;
  // ζ(s - k) is nearly zero close to the trivial zeros, so one small term
  // does not mean convergence: stop after several in a row.
  let mut small = 0;
  for k in 0..400 {
    if k > 0 {
      mu_k = mul(mu_k, mu);
      factorial *= k as f64;
    }
    let zeta = super::zeta_functions::zeta_real_f64(s - k as f64);
    let term = (zeta * mu_k.0 / factorial, zeta * mu_k.1 / factorial);
    sum = (sum.0 + term.0, sum.1 + term.1);
    if term.0.hypot(term.1) <= 1e-17 * sum.0.hypot(sum.1).max(1e-300) {
      small += 1;
      if small >= 4 {
        break;
      }
    } else {
      small = 0;
    }
  }
  Some(sum)
}

/// Li_s(z) for any complex machine order `s` and argument `z`, as (re, im).
pub(crate) fn polylog_complex_any(
  s: (f64, f64),
  z: (f64, f64),
) -> Option<(f64, f64)> {
  if s.1 != 0.0 {
    return polylog_complex_order(s, z);
  }
  if s.0.fract() != 0.0 {
    return polylog_complex(s.0, z).or_else(|| polylog_complex_order(s, z));
  }
  if s.0 > 1.0 {
    return polylog_integer_complex(s.0 as usize, z);
  }
  if s.0 < i32::MIN as f64 {
    return None;
  }
  polylog_integer_at_most_one(-(s.0 as i64) as usize, z)
}

/// Li_(-n)(z) for n >= 0: -Log[1 - z] at n = -1 is handled as `n` wrapping
/// to `usize::MAX`, otherwise Σ A(n, k) z^(k+1) / (1 - z)^(n+1).
fn polylog_integer_at_most_one(n: usize, z: (f64, f64)) -> Option<(f64, f64)> {
  use super::zeta_functions::cmul;
  use num_traits::ToPrimitive;
  type C = (f64, f64);
  let cdiv = |a: C, b: C| {
    let d = b.0 * b.0 + b.1 * b.1;
    ((a.0 * b.0 + a.1 * b.1) / d, (a.1 * b.0 - a.0 * b.1) / d)
  };
  let one_minus_z = (1.0 - z.0, -z.1);
  if one_minus_z == (0.0, 0.0) {
    return None;
  }
  if n == usize::MAX {
    // Li_1(z) = -Log[1 - z]
    let l = (
      one_minus_z.0.hypot(one_minus_z.1).ln(),
      one_minus_z.1.atan2(one_minus_z.0),
    );
    return Some((-l.0, -l.1));
  }
  if n == 0 {
    return Some(cdiv(z, one_minus_z));
  }
  let mut numerator = (0.0, 0.0);
  let mut zk = z;
  for a in eulerian_numbers(n) {
    let a = a.to_f64()?;
    numerator = (numerator.0 + a * zk.0, numerator.1 + a * zk.1);
    zk = cmul(zk, z);
  }
  let mut denominator = (1.0, 0.0);
  for _ in 0..=n {
    denominator = cmul(denominator, one_minus_z);
  }
  let result = cdiv(numerator, denominator);
  (result.0.is_finite() && result.1.is_finite()).then_some(result)
}

/// Li_n(z) for an integer order n >= 2 and a complex `z`:
/// - |z| <= 1/2: the defining series Σ z^k/k^n.
/// - |z| <= 1: the series in μ = Log[z],
///   Li_n(e^μ) = μ^(n-1)/(n-1)! (H_(n-1) - Log[-μ]) + Σ_(k != n-1) ζ(n-k) μ^k/k!.
/// - |z| > 1: the inversion formula
///   Li_n(z) = -(-1)^n Li_n(1/z) - (2πi)^n/n! BernoulliB[n, 1/2 + Log[-z]/(2πi)].
fn polylog_integer_complex(n: usize, z: (f64, f64)) -> Option<(f64, f64)> {
  use super::zeta_functions::cmul;
  use num_traits::ToPrimitive;
  use std::f64::consts::PI;
  type C = (f64, f64);
  let add = |a: C, b: C| (a.0 + b.0, a.1 + b.1);
  let cln = |w: C| (w.0.hypot(w.1).ln(), w.1.atan2(w.0));
  if n > 200 {
    return None;
  }
  let r = z.0.hypot(z.1);
  if r == 0.0 {
    return Some((0.0, 0.0));
  }
  if r <= 0.5 {
    let mut sum = (0.0, 0.0);
    let mut zk = z;
    for k in 1..=200 {
      let term = cmul(zk, ((k as f64).powi(-(n as i32)), 0.0));
      sum = add(sum, term);
      if term.0.hypot(term.1) <= 1e-17 * sum.0.hypot(sum.1).max(1e-300) {
        break;
      }
      zk = cmul(zk, z);
    }
    return Some(sum);
  }
  if r <= 1.0 {
    if z == (1.0, 0.0) {
      return Some((super::zeta_functions::zeta_real_f64(n as f64), 0.0));
    }
    let mu = cln(z);
    let mut sum = (0.0, 0.0);
    let mut mu_k: C = (1.0, 0.0);
    let mut factorial = 1.0;
    let mut small = 0;
    for k in 0..400 {
      if k > 0 {
        mu_k = cmul(mu_k, mu);
        factorial *= k as f64;
      }
      let term = if k == n - 1 {
        let harmonic: f64 = (1..n).map(|j| 1.0 / j as f64).sum();
        let log_neg_mu = cln((-mu.0, -mu.1 + 0.0));
        let c = (harmonic - log_neg_mu.0, -log_neg_mu.1);
        let t = cmul(mu_k, c);
        (t.0 / factorial, t.1 / factorial)
      } else {
        let zeta = super::zeta_functions::zeta_real_f64(n as f64 - k as f64);
        (zeta * mu_k.0 / factorial, zeta * mu_k.1 / factorial)
      };
      sum = add(sum, term);
      if k >= n
        && term.0.hypot(term.1) <= 1e-17 * sum.0.hypot(sum.1).max(1e-300)
      {
        small += 1;
        if small >= 4 {
          break;
        }
      } else {
        small = 0;
      }
    }
    return Some(sum);
  }
  // |z| > 1: the inversion formula, with t = 1/2 + Log[-z]/(2πi).
  let d = z.0 * z.0 + z.1 * z.1;
  let inverse = polylog_integer_complex(n, (z.0 / d, -z.1 / d))?;
  let log_neg_z = cln((-z.0, -z.1));
  let t: C = (0.5 + log_neg_z.1 / (2.0 * PI), -log_neg_z.0 / (2.0 * PI));
  // BernoulliB[n, t] = Σ_k Binomial[n, k] B_k t^(n-k), by Horner in t.
  let mut bern: C = (0.0, 0.0);
  let mut binom = 1.0;
  for k in 0..=n {
    let (num, den) = super::number_theory::bernoulli_big(k);
    let bk = num.to_f64()? / den.to_f64()?;
    bern = cmul(bern, t);
    bern.0 += binom * bk;
    binom = binom * (n - k) as f64 / (k + 1) as f64;
  }
  // (2πi)^n / n!
  let mut factor: C = (1.0, 0.0);
  for k in 1..=n {
    factor = cmul(factor, (0.0, 2.0 * PI / k as f64));
  }
  let tail = cmul(factor, bern);
  let sign = if n.is_multiple_of(2) { -1.0 } else { 1.0 };
  let result = (sign * inverse.0 - tail.0, sign * inverse.1 - tail.1);
  (result.0.is_finite() && result.1.is_finite()).then_some(result)
}

/// Li_s(z) for a non-real complex order `s` and a complex `z`:
/// - |z| <= 1/2: the defining series Σ z^k/k^s.
/// - z off the positive real axis: Jonquière's formula
///   Li_s(z) = Γ(1-s)/(2π)^(1-s) [i^(1-s) ζ(1-s, 1/2 + Log[-z]/(2πi))
///                              + i^(s-1) ζ(1-s, 1/2 - Log[-z]/(2πi))],
///   whose Hurwitz parameters both have real part in (0, 1).
/// - positive real z > 1/2: the expansion in μ = Log[z],
///   Li_s(e^μ) = Γ(1-s) (-μ)^(s-1) + Σ_k ζ(s-k) μ^k / k!.
pub(crate) fn polylog_complex_order(
  s: (f64, f64),
  z: (f64, f64),
) -> Option<(f64, f64)> {
  use super::zeta_functions::{
    cmul, gamma_complex, hurwitz_zeta_complex, log_gamma_complex,
  };
  use std::f64::consts::PI;
  type C = (f64, f64);
  let cexp = |w: C| {
    let m = w.0.exp();
    (m * w.1.cos(), m * w.1.sin())
  };
  let cln = |w: C| (w.0.hypot(w.1).ln(), w.1.atan2(w.0));
  let add = |a: C, b: C| (a.0 + b.0, a.1 + b.1);
  let r = z.0.hypot(z.1);
  if r == 0.0 {
    return Some((0.0, 0.0));
  }
  let off_positive_axis = z.1 != 0.0 || z.0 < 0.0;
  // The series converges like |z|^k k^(-Re s). For Re(s) > 2 Jonquière's
  // Hurwitz zetas need extra precision, so the series is used further out.
  let series_radius = if s.0 > 2.0 { 0.9 } else { 0.5 };
  if r <= series_radius && (s.0 >= -1.0 || !off_positive_axis) {
    let mut sum = (0.0, 0.0);
    let mut zk = z;
    for k in 1..=2000 {
      // k^-s = Exp[-s Log[k]]
      let lk = (k as f64).ln();
      let term = cmul(zk, cexp((-s.0 * lk, -s.1 * lk)));
      sum = add(sum, term);
      if term.0.hypot(term.1) <= 1e-17 * sum.0.hypot(sum.1).max(1e-300) {
        break;
      }
      zk = cmul(zk, z);
    }
    return Some(sum);
  }
  let one_minus_s = (1.0 - s.0, -s.1);
  if off_positive_axis {
    // Log[-z]/(2πi) = (Arg[-z] - i Log|z|)/(2π)
    let log_neg_z = cln((-z.0, -z.1));
    let q = (log_neg_z.1 / (2.0 * PI), -log_neg_z.0 / (2.0 * PI));
    // The factors i^(±(1-s)) differ in size by e^(π |Im s|): far off the real
    // axis the smaller term is below machine precision and is skipped.
    let negligible = PI * s.1.abs() > 60.0;
    let zeta_plus = if negligible && s.1 < 0.0 {
      (0.0, 0.0)
    } else {
      hurwitz_zeta_complex(one_minus_s, (0.5 + q.0, q.1))?
    };
    let zeta_minus = if negligible && s.1 > 0.0 {
      (0.0, 0.0)
    } else {
      hurwitz_zeta_complex(one_minus_s, (0.5 - q.0, -q.1))?
    };
    // Combine Log[Γ(1-s)/(2π)^(1-s)] with the logarithms of i^(±(1-s)) before
    // exponentiating: far off the real axis the factors overflow separately.
    let lg = log_gamma_complex(one_minus_s.0, one_minus_s.1);
    let l2pi = (2.0 * PI).ln();
    let base = (lg.0 - one_minus_s.0 * l2pi, lg.1 - one_minus_s.1 * l2pi);
    // Log[i^(1-s)] = (1-s) iπ/2
    let half_pi_i = (-one_minus_s.1 * PI / 2.0, one_minus_s.0 * PI / 2.0);
    let f_plus = cexp(add(base, half_pi_i));
    let f_minus = cexp((base.0 - half_pi_i.0, base.1 - half_pi_i.1));
    let result = add(cmul(f_plus, zeta_plus), cmul(f_minus, zeta_minus));
    return (result.0.is_finite() && result.1.is_finite()).then_some(result);
  }
  // Positive real z > 1/2, approached from below on the cut z > 1.
  let mu: C = (r.ln(), 0.0);
  if mu.0.abs() > 5.0 {
    return None;
  }
  let neg_mu = (-mu.0, 0.0);
  let gamma = gamma_complex(one_minus_s.0, one_minus_s.1);
  let lead = if neg_mu.0 > 0.0 {
    let l = neg_mu.0.ln();
    cexp(((s.0 - 1.0) * l, s.1 * l))
  } else if neg_mu.0 < 0.0 {
    // (-μ)^(s-1) with Arg[-μ] = π
    let l: C = ((-neg_mu.0).ln(), PI);
    cexp(cmul((s.0 - 1.0, s.1), l))
  } else {
    return None;
  };
  let mut sum = cmul(gamma, lead);
  let mut mu_k = 1.0;
  let mut factorial = 1.0;
  let mut small = 0;
  for k in 0..400 {
    if k > 0 {
      mu_k *= mu.0;
      factorial *= k as f64;
    }
    let zeta = super::zeta_functions::zeta_complex_f64(s.0 - k as f64, s.1);
    let term = (zeta.0 * mu_k / factorial, zeta.1 * mu_k / factorial);
    sum = add(sum, term);
    if term.0.hypot(term.1) <= 1e-17 * sum.0.hypot(sum.1).max(1e-300) {
      small += 1;
      if small >= 4 {
        break;
      }
    } else {
      small = 0;
    }
  }
  (sum.0.is_finite() && sum.1.is_finite()).then_some(sum)
}

/// Li_n(x) for an integer order `n >= 2` and a real `x`, accurate to about
/// `bits` bits, as (re, im). The imaginary part is nonzero only for
/// `x > 1`, on the branch cut, where it is `-Pi Log[x]^(n-1)/(n-1)!` as in
/// wolframscript.
///
/// - |x| <= 1/2: the defining series Σ x^k/k^n.
/// - 1/2 < x <= 1: the series in μ = Log[x], with coefficients Zeta[n - k]:
///   Li_n(e^μ) = μ^(n-1)/(n-1)! (H_(n-1) - Log[-μ]) + Σ_(k != n-1) Zeta[n-k] μ^k/k!.
/// - -1 <= x < -1/2: Li_n(x) = 2^(1-n) Li_n(x^2) - Li_n(-x).
/// - |x| > 1: the inversion formula
///   Li_n(z) = -(-1)^n Li_n(1/z) - (2 Pi I)^n/n! BernoulliB[n, 1/2 + Log[-z]/(2 Pi I)].
pub(crate) fn polylog_integer_real_bigfloat(
  n: usize,
  x: &astro_float::BigFloat,
  bits: usize,
  rm: astro_float::RoundingMode,
  cc: &mut astro_float::Consts,
) -> Option<(astro_float::BigFloat, astro_float::BigFloat)> {
  use astro_float::BigFloat;
  if n < 2 || x.is_nan() || x.is_inf() {
    return None;
  }
  let w = bits + 64;
  let zero = || BigFloat::from_i32(0, w);
  let one = BigFloat::from_i32(1, w);
  let half = BigFloat::from_f64(0.5, w);
  if x.is_zero() {
    return Some((zero(), zero()));
  }
  let ax = x.abs();
  // astro-float's `cmp` gives the sign of the difference, not -1/0/1.
  if ax.cmp(&half).is_some_and(|c| c <= 0) {
    return Some((polylog_direct_series(n, x, w, rm), zero()));
  }
  if ax.cmp(&one).is_some_and(|c| c > 0) {
    return polylog_inversion_bigfloat(n, x, w, rm, cc);
  }
  if x.is_positive() {
    return Some((polylog_log_series(n, x, w, rm, cc)?, zero()));
  }
  // -1 <= x < -1/2: x^2 and -x both lie in (1/4, 1].
  let squared = x.mul(x, w, rm);
  let (a, _) = polylog_integer_real_bigfloat(n, &squared, w, rm, cc)?;
  let (b, _) = polylog_integer_real_bigfloat(n, &ax, w, rm, cc)?;
  let scale = BigFloat::from_i32(2, w).powi(n - 1, w, rm);
  Some((a.div(&scale, w, rm).sub(&b, bits, rm), zero()))
}

/// Σ_(k>=1) x^k/k^n for |x| <= 1/2.
fn polylog_direct_series(
  n: usize,
  x: &astro_float::BigFloat,
  w: usize,
  rm: astro_float::RoundingMode,
) -> astro_float::BigFloat {
  use astro_float::BigFloat;
  let mut sum = BigFloat::from_i32(0, w);
  let mut power = x.clone();
  let threshold = w as i64 + 8;
  for k in 1..=(4 * w + 16) {
    let denominator = BigFloat::from_u64(k as u64, w).powi(n, w, rm);
    let term = power.div(&denominator, w, rm);
    sum = sum.add(&term, w, rm);
    if term.is_zero()
      || (sum.exponent().unwrap_or(0) as i64
        - term.exponent().unwrap_or(0) as i64)
        > threshold
    {
      break;
    }
    power = power.mul(x, w, rm);
  }
  sum
}

/// Li_n(x) for 1/2 < x <= 1 from the series in μ = Log[x].
fn polylog_log_series(
  n: usize,
  x: &astro_float::BigFloat,
  w: usize,
  rm: astro_float::RoundingMode,
  cc: &mut astro_float::Consts,
) -> Option<astro_float::BigFloat> {
  use astro_float::BigFloat;
  let one = BigFloat::from_i32(1, w);
  let zeta = |m: i64, cc: &mut astro_float::Consts| -> Option<BigFloat> {
    if m >= 2 {
      crate::functions::math_ast::hurwitz_zeta_bigfloat(
        &BigFloat::from_i64(m, w),
        &BigFloat::from_i32(1, w),
        false,
        w,
        rm,
        cc,
      )
    } else if m == 0 {
      Some(BigFloat::from_f64(-0.5, w))
    } else {
      // Zeta[-j] = -BernoulliB[j + 1]/(j + 1)
      let j = (-m) as usize;
      let (num, den) = super::number_theory::bernoulli_big(j + 1);
      let b =
        crate::functions::math_ast::numerical::bigint_to_bigfloat(&num, w, rm)
          .div(
            &crate::functions::math_ast::numerical::bigint_to_bigfloat(
              &den, w, rm,
            ),
            w,
            rm,
          );
      Some(b.div(&BigFloat::from_u64(j as u64 + 1, w), w, rm).neg())
    }
  };
  if x.cmp(&one) == Some(0) {
    return zeta(n as i64, cc);
  }
  let mu = x.ln_fast(w, rm, cc);
  // μ^(n-1)/(n-1)! (H_(n-1) - Log[-μ])
  let mut harmonic = BigFloat::from_i32(0, w);
  let mut factorial = BigFloat::from_i32(1, w);
  for k in 1..n {
    harmonic =
      harmonic.add(&one.div(&BigFloat::from_u64(k as u64, w), w, rm), w, rm);
    factorial = factorial.mul(&BigFloat::from_u64(k as u64, w), w, rm);
  }
  let log_term = harmonic.sub(&mu.neg().ln_fast(w, rm, cc), w, rm);
  let mut sum = mu
    .powi(n - 1, w, rm)
    .div(&factorial, w, rm)
    .mul(&log_term, w, rm);
  // Σ_(k != n-1) Zeta[n - k] μ^k/k!
  let mut power = BigFloat::from_i32(1, w); // μ^k/k!
  let threshold = w as i64 + 8;
  for k in 0..(4 * w + 64) {
    if k != n - 1 {
      let z = zeta(n as i64 - k as i64, cc)?;
      if !z.is_zero() {
        let term = z.mul(&power, w, rm);
        sum = sum.add(&term, w, rm);
        if k > n
          && (term.is_zero()
            || (sum.exponent().unwrap_or(0) as i64
              - term.exponent().unwrap_or(0) as i64)
              > threshold)
        {
          break;
        }
      }
    }
    power =
      power
        .mul(&mu, w, rm)
        .div(&BigFloat::from_u64(k as u64 + 1, w), w, rm);
  }
  Some(sum)
}

/// Li_n(x) for |x| > 1 by the inversion formula, as (re, im).
fn polylog_inversion_bigfloat(
  n: usize,
  x: &astro_float::BigFloat,
  w: usize,
  rm: astro_float::RoundingMode,
  cc: &mut astro_float::Consts,
) -> Option<(astro_float::BigFloat, astro_float::BigFloat)> {
  use astro_float::BigFloat;
  type C = (BigFloat, BigFloat);
  let mul = |a: &C, b: &C| -> C {
    (
      a.0.mul(&b.0, w, rm).sub(&a.1.mul(&b.1, w, rm), w, rm),
      a.0.mul(&b.1, w, rm).add(&a.1.mul(&b.0, w, rm), w, rm),
    )
  };
  let one = BigFloat::from_i32(1, w);
  let two_pi = cc.pi(w, rm).mul(&BigFloat::from_i32(2, w), w, rm);
  // t = 1/2 + Log[-x]/(2 Pi I): 1 - I Log[x]/(2 Pi) for x > 1 (where
  // Log[-x] = Log[x] + I Pi), 1/2 - I Log[-x]/(2 Pi) for x < -1.
  let log_abs = x.abs().ln_fast(w, rm, cc);
  let t: C = (
    if x.is_positive() {
      one.clone()
    } else {
      BigFloat::from_f64(0.5, w)
    },
    log_abs.div(&two_pi, w, rm).neg(),
  );
  // BernoulliB[n, t] = Σ_k Binomial[n, k] B_k t^(n-k), by Horner.
  let mut b: C = (BigFloat::from_i32(0, w), BigFloat::from_i32(0, w));
  let mut binomial = num_bigint::BigInt::from(1);
  for k in 0..=n {
    let (num, den) = super::number_theory::bernoulli_big(k);
    let to_bf = |v: &num_bigint::BigInt| {
      crate::functions::math_ast::numerical::bigint_to_bigfloat(v, w, rm)
    };
    let coefficient = to_bf(&(&binomial * &num)).div(&to_bf(&den), w, rm);
    b = mul(&b, &t);
    b.0 = b.0.add(&coefficient, w, rm);
    binomial = binomial * num_bigint::BigInt::from(n - k)
      / num_bigint::BigInt::from(k + 1);
  }
  // (2 Pi I)^n/n!
  let mut factor: C = (one.clone(), BigFloat::from_i32(0, w));
  for k in 1..=n {
    factor = mul(
      &factor,
      &(
        BigFloat::from_i32(0, w),
        two_pi.div(&BigFloat::from_u64(k as u64, w), w, rm),
      ),
    );
  }
  let tail = mul(&factor, &b);
  let inverse_x = one.div(x, w, rm);
  let (inverse, _) =
    polylog_integer_real_bigfloat(n, &inverse_x, w - 64, rm, cc)?;
  let inverse = if n.is_multiple_of(2) {
    inverse.neg()
  } else {
    inverse
  };
  // Below -1 the value is real; the imaginary part is rounding residue.
  let im = if x.is_negative() {
    BigFloat::from_i32(0, w)
  } else {
    tail.1.neg()
  };
  Some((inverse.sub(&tail.0, w, rm), im))
}

/// Machine Li_n(x) for an integer order n >= 2 and a real x, rounded from
/// the arbitrary-precision core, as (re, im).
pub(crate) fn polylog_integer_real_f64(n: usize, x: f64) -> Option<(f64, f64)> {
  crate::functions::math_ast::with_thread_consts(|cc| {
    let rm = astro_float::RoundingMode::ToEven;
    let xb = crate::functions::math_ast::numerical::bigfloat_from_f64(x, 64);
    let (re, im) = polylog_integer_real_bigfloat(n, &xb, 64, rm, cc)?;
    Some((
      crate::functions::math_ast::bigfloat_to_f64_approx(&re)?,
      crate::functions::math_ast::bigfloat_to_f64_approx(&im)?,
    ))
  })
}
