use super::*;
use crate::functions::math_ast::bigfloat_fast::FastTranscendental;
use contains_inexact_real as contains_real;
use std::borrow::Cow;

/// Combine `SeriesData[var, x0, coeffs, nmin, nmax, denom]` summands that
/// share the same `(var, x0, denom)` into a single SeriesData. The result
/// truncates to `min(nmax_i)` so the O(…) order matches Wolfram's behavior
/// when adding two truncated series. Returns `None` if no two SeriesData
/// summands are present.
/// If `e` is a polynomial term `c * var^n` (or `var^n`, `var`, or a
/// constant w.r.t. `var`), return a singleton `SeriesData[var, x0, {c}, n,
/// n+1, 1]` — used by `try_series_data_plus` to absorb plain polynomial
/// summands into a SeriesData. Returns `None` for shapes that don't fit
/// (e.g. terms in a different variable, fractional exponents, products
/// containing the var more than once).
fn polynomial_term_to_series_data(
  e: &Expr,
  var_name: &str,
  sd_var: &Expr,
  sd_x0: &Expr,
  sd_nmax: &Expr,
) -> Option<Expr> {
  let make_sd = |coeff: Expr, n: i128| {
    // Pad with zeros so the singleton spans `[n, sd_nmax)` — this keeps the
    // truncation point at the original SeriesData's `nmax` rather than the
    // polynomial term's degree+1.
    let nmax_int = match sd_nmax {
      Expr::Integer(m) => *m,
      _ => n + 1,
    };
    let span = (nmax_int - n).max(1);
    let mut coeffs: Vec<Expr> = Vec::with_capacity(span as usize);
    coeffs.push(coeff);
    for _ in 1..span {
      coeffs.push(Expr::Integer(0));
    }
    let data = vec![
      sd_var.clone(),
      sd_x0.clone(),
      Expr::List(coeffs.into()),
      Expr::Integer(n),
      Expr::Integer(nmax_int),
      Expr::Integer(1),
    ];
    call("SeriesData", data)
  };
  // Constant w.r.t. var → coeff at order 0
  if !crate::functions::polynomial_ast::contains_var(e, var_name) {
    return Some(make_sd(e.clone(), 0));
  }
  // Bare `var` → coeff 1 at order 1
  if matches!(e, Expr::Identifier(s) if s == var_name) {
    return Some(make_sd(Expr::Integer(1), 1));
  }
  // `var^n` for non-negative integer n
  let parse_pow = |base: &Expr, exp: &Expr| -> Option<i128> {
    let is_var = matches!(base, Expr::Identifier(s) if s == var_name);
    if !is_var {
      return None;
    }
    if let Expr::Integer(n) = exp
      && *n >= 0
    {
      return Some(*n);
    }
    None
  };
  if let Expr::BinaryOp {
    op: BinaryOperator::Power,
    left,
    right,
  } = e
    && let Some(n) = parse_pow(left, right)
  {
    return Some(make_sd(Expr::Integer(1), n));
  }
  if let Expr::FunctionCall { name, args } = e
    && name == "Power"
    && args.len() == 2
    && let Some(n) = parse_pow(&args[0], &args[1])
  {
    return Some(make_sd(Expr::Integer(1), n));
  }
  // `-var` and `-var^n`
  if let Expr::UnaryOp {
    op: UnaryOperator::Minus,
    operand,
  } = e
  {
    let inner = polynomial_term_to_series_data(
      operand, var_name, sd_var, sd_x0, sd_nmax,
    )?;
    if let Expr::FunctionCall { args: sa, .. } = &inner
      && let Expr::List(coeffs) = &sa[2]
    {
      let negated: Vec<Expr> = coeffs
        .iter()
        .map(|c| match c {
          Expr::Integer(n) => Expr::Integer(-n),
          other => neg1(other.clone()),
        })
        .collect();
      let data = vec![
        sa[0].clone(),
        sa[1].clone(),
        Expr::List(negated.into()),
        sa[3].clone(),
        sa[4].clone(),
        sa[5].clone(),
      ];
      return Some(call("SeriesData", data));
    }
    return None;
  }
  // `c * var^n`, `c * var`, `var * c`, etc. — Times of one var-bearing
  // factor and any number of var-free factors.
  let times_args: Option<Vec<Expr>> = match e {
    Expr::FunctionCall { name, args } if name == "Times" => Some(args.to_vec()),
    Expr::BinaryOp {
      op: BinaryOperator::Times,
      left,
      right,
    } => Some(vec![*left.clone(), *right.clone()]),
    _ => None,
  };
  if let Some(factors) = times_args {
    let mut coeff_factors: Vec<Expr> = Vec::new();
    let mut var_order: Option<i128> = None;
    for f in &factors {
      if !crate::functions::polynomial_ast::contains_var(f, var_name) {
        coeff_factors.push(f.clone());
        continue;
      }
      // The var-bearing factor must be `var` or `var^n`.
      let n = if matches!(f, Expr::Identifier(s) if s == var_name) {
        1
      } else if let Expr::BinaryOp {
        op: BinaryOperator::Power,
        left,
        right,
      } = f
      {
        parse_pow(left, right)?
      } else if let Expr::FunctionCall { name, args: pargs } = f
        && name == "Power"
        && pargs.len() == 2
      {
        parse_pow(&pargs[0], &pargs[1])?
      } else {
        return None;
      };
      if var_order.is_some() {
        return None; // more than one var-bearing factor
      }
      var_order = Some(n);
    }
    let n = var_order.unwrap_or(0);
    let coeff = if coeff_factors.is_empty() {
      Expr::Integer(1)
    } else if coeff_factors.len() == 1 {
      coeff_factors.remove(0)
    } else {
      times(coeff_factors)
    };
    return Some(make_sd(coeff, n));
  }
  None
}

fn try_series_data_plus(
  args: &[Expr],
) -> Result<Option<Expr>, InterpreterError> {
  // Nothing to combine if there are 0 or 1 summands total.
  // Guards against infinite recursion when called on a single SeriesData via
  // the single-SeriesData lifting branch below (lifted = args = [SD]).
  if args.len() < 2 {
    return Ok(None);
  }

  // Collect indices of SeriesData arguments grouped by (var, x0).
  // Different denoms are merged by lcm.
  let series_indices: Vec<usize> = args
    .iter()
    .enumerate()
    .filter_map(|(i, a)| match a {
      Expr::FunctionCall { name, args: sa }
        if name == "SeriesData" && sa.len() == 6 =>
      {
        Some(i)
      }
      _ => None,
    })
    .collect();
  if series_indices.is_empty() {
    return Ok(None);
  }

  // When there is exactly one SeriesData but other args are polynomial
  // terms in the same `(var, x0)` (constant, `c*x^n`, `c*x`, `x^n`, `x`),
  // lift each polynomial term to a singleton SeriesData and merge — that's
  // wolframscript's behavior for e.g.
  // `Series[Exp[x],{x,0,3}] - 1 - x - x^2`
  // → `SeriesData[x, 0, {-1/2, 1/6}, 2, 4, 1]`.
  // Polynomials are exact (no truncation), so the lifted singleton uses the
  // SeriesData's own `nmax` instead of the polynomial term's degree+1.
  if series_indices.len() == 1 {
    let only_idx = series_indices[0];
    let (sd_var, sd_x0, sd_nmax, sd_den) =
      if let Expr::FunctionCall { args: sa, .. } = &args[only_idx] {
        (sa[0].clone(), sa[1].clone(), sa[4].clone(), sa[5].clone())
      } else {
        return Ok(None);
      };
    // A non-symbol variable (`p[t]`) stands for an atom: combine in a fresh
    // symbol put in its place, then put it back, as Series does.
    if matches!(
      &sd_var,
      Expr::FunctionCall { .. } | Expr::CurriedCall { .. }
    ) {
      use crate::functions::calculus_ast::replace_subexpr_simple;
      let fresh = Expr::Identifier("$__SeriesPlusVar__".to_string());
      let swapped: Vec<Expr> = args
        .iter()
        .map(|a| replace_subexpr_simple(a, &sd_var, &fresh))
        .collect();
      return Ok(match try_series_data_plus(&swapped)? {
        Some(combined) => Some(crate::evaluator::evaluate_expr_to_expr(
          &replace_subexpr_simple(&combined, &fresh, &sd_var),
        )?),
        None => None,
      });
    }
    let var_name = match &sd_var {
      Expr::Identifier(s) => s.clone(),
      _ => return Ok(None),
    };
    // An equation does not join the series, but each of its sides in the
    // variable is expanded one order beyond it, as wolframscript does:
    // `(Sin[x] + y == 0) + O[x]^2` is
    // `(SeriesData[x, 0, {y, 1}, 0, 3, 1] == 0) + O[x]^2`.
    // (A relation free of the variable is a constant like any other.)
    let in_var =
      |a: &Expr| crate::functions::polynomial_ast::contains_var(a, &var_name);
    let is_equation = |a: &Expr| {
      in_var(a)
        && matches!(a, Expr::Comparison { operators, .. }
          if operators.iter().all(|o| matches!(o, crate::syntax::ComparisonOp::Equal)))
    };
    // Any other relation in the variable stays out of the series,
    // unexpanded: `(Sin[x] + y > 0) + O[x]^2`.
    if args.iter().any(|a| {
      matches!(a, Expr::Comparison { .. }) && in_var(a) && !is_equation(a)
    }) {
      return Ok(None);
    }
    if args.iter().any(is_equation) {
      let Expr::Integer(nmax) = &sd_nmax else {
        return Ok(None);
      };
      let is_series = |e: &Expr| matches!(e, Expr::FunctionCall { name, .. } if name == "SeriesData");
      let mut expanded_any = false;
      let mut out: Vec<Expr> = Vec::with_capacity(args.len());
      for a in args {
        let Expr::Comparison {
          operands,
          operators,
        } = a
        else {
          out.push(a.clone());
          continue;
        };
        if !is_equation(a) {
          out.push(a.clone());
          continue;
        }
        let mut sides = Vec::with_capacity(operands.len());
        for side in operands {
          if is_series(side)
            || !crate::functions::polynomial_ast::contains_var(side, &var_name)
          {
            sides.push(side.clone());
            continue;
          }
          let series = crate::evaluator::evaluate_function_call_ast(
            "Series",
            &[
              side.clone(),
              Expr::List(
                vec![sd_var.clone(), sd_x0.clone(), Expr::Integer(*nmax)]
                  .into(),
              ),
            ],
          )?;
          if !is_series(&series) {
            return Ok(None);
          }
          expanded_any = true;
          sides.push(series);
        }
        out.push(Expr::Comparison {
          operands: sides,
          operators: operators.clone(),
        });
      }
      if !expanded_any {
        return Ok(None);
      }
      return crate::evaluator::evaluate_function_call_ast("Plus", &out)
        .map(Some);
    }
    // Any other term in the variable is expanded to the series' order
    // (`(1 + x)^2/(1 - x) + O[x]^3`), as wolframscript does.
    if let (Expr::Integer(nmax), Expr::Integer(1)) = (&sd_nmax, &sd_den)
      && args.iter().enumerate().any(|(i, a)| {
        i != only_idx
          && crate::functions::polynomial_ast::contains_var(a, &var_name)
          && polynomial_term_to_series_data(
            a, &var_name, &sd_var, &sd_x0, &sd_nmax,
          )
          .is_none()
      })
    {
      let mut lifted: Vec<Expr> = Vec::with_capacity(args.len());
      for (i, a) in args.iter().enumerate() {
        if i == only_idx
          || !crate::functions::polynomial_ast::contains_var(a, &var_name)
        {
          lifted.push(a.clone());
          continue;
        }
        let series = crate::evaluator::evaluate_function_call_ast(
          "Series",
          &[
            a.clone(),
            Expr::List(
              vec![sd_var.clone(), sd_x0.clone(), Expr::Integer(nmax - 1)]
                .into(),
            ),
          ],
        )?;
        if !matches!(&series, Expr::FunctionCall { name, .. } if name == "SeriesData")
        {
          return Ok(None);
        }
        lifted.push(series);
      }
      return crate::evaluator::evaluate_function_call_ast("Plus", &lifted)
        .map(Some);
    }
    // About another center only constants lift (`Log[2] + SeriesData[x,
    // Infinity, …]`); a power of x would have to be rewritten in `x - x0`
    // (or `1/x`) first.
    if !matches!(&sd_x0, Expr::Integer(0))
      && args.iter().enumerate().any(|(i, a)| {
        i != only_idx
          && crate::functions::polynomial_ast::contains_var(a, &var_name)
      })
    {
      return Ok(None);
    }
    let mut lifted: Vec<Expr> = Vec::with_capacity(args.len());
    for (i, a) in args.iter().enumerate() {
      if i == only_idx {
        lifted.push(a.clone());
        continue;
      }
      match polynomial_term_to_series_data(
        a, &var_name, &sd_var, &sd_x0, &sd_nmax,
      ) {
        Some(sd) => lifted.push(sd),
        None => return Ok(None),
      }
    }
    return try_series_data_plus(&lifted);
  }

  // Extract var and x0 from the first SeriesData; require all others to match.
  let first = &args[series_indices[0]];
  let (var0, x0_0) = match first {
    Expr::FunctionCall { args: sa, .. } => (sa[0].clone(), sa[1].clone()),
    _ => return Ok(None),
  };
  for &idx in &series_indices[1..] {
    if let Expr::FunctionCall { args: sa, .. } = &args[idx] {
      let var_eq = expr_to_string(&sa[0]) == expr_to_string(&var0);
      let x0_eq = expr_to_string(&sa[1]) == expr_to_string(&x0_0);
      if !var_eq || !x0_eq {
        return Ok(None);
      }
    }
  }

  // Common denom = lcm of all denoms; require Integer denoms.
  let denom_of = |sa: &[Expr]| -> Option<i128> {
    if let Expr::Integer(d) = &sa[5] {
      Some(*d)
    } else {
      None
    }
  };
  let mut common_denom: i128 = 1;
  for &idx in &series_indices {
    if let Expr::FunctionCall { args: sa, .. } = &args[idx] {
      let d = denom_of(sa).ok_or_else(|| {
        InterpreterError::EvaluationError(
          "SeriesData denom must be Integer".into(),
        )
      })?;
      let g = gcd_i128(common_denom, d);
      if g == 0 {
        return Ok(None);
      }
      common_denom = (common_denom / g).saturating_mul(d.abs());
    }
  }

  // For each SeriesData, find its (nmin, nmax) in units of 1/common_denom.
  // Also collect the coefficient lists.
  let mut nmins: Vec<i128> = Vec::new();
  let mut nmaxs: Vec<i128> = Vec::new();
  let mut coeff_lists: Vec<Vec<Expr>> = Vec::new();
  for &idx in &series_indices {
    if let Expr::FunctionCall { args: sa, .. } = &args[idx] {
      let nmin = match &sa[3] {
        Expr::Integer(n) => *n,
        _ => return Ok(None),
      };
      let nmax = match &sa[4] {
        Expr::Integer(n) => *n,
        _ => return Ok(None),
      };
      let denom = denom_of(sa).unwrap();
      let scale = common_denom / denom;
      nmins.push(nmin * scale);
      nmaxs.push(nmax * scale);
      let coeffs = match &sa[2] {
        Expr::List(items) => items.clone(),
        _ => return Ok(None),
      };
      coeff_lists.push(coeffs.to_vec());
    }
  }
  // Every term at or past the common order: only the order remains
  // (`3 + SeriesData[x, 0, {}, -1, -1, 1]`).
  let new_nmax = *nmaxs.iter().min().unwrap();
  let new_nmin = (*nmins.iter().min().unwrap()).min(new_nmax);
  let m_new = (new_nmax - new_nmin) as usize;
  let mut new_coeffs: Vec<Expr> = vec![Expr::Integer(0); m_new];

  for (idx_i, &orig_idx) in series_indices.iter().enumerate() {
    let denom_i = if let Expr::FunctionCall { args: sa, .. } = &args[orig_idx] {
      denom_of(sa).unwrap()
    } else {
      return Ok(None);
    };
    let scale_i = common_denom / denom_i;
    let nmin_i_scaled = nmins[idx_i];
    let coeffs_i = &coeff_lists[idx_i];
    for (k, c) in coeffs_i.iter().enumerate() {
      let exp_scaled = nmin_i_scaled + (k as i128) * scale_i;
      if exp_scaled >= new_nmax {
        break;
      }
      let pos = (exp_scaled - new_nmin) as usize;
      // Only fill positions that align with the common-denom grid.
      // (When scale_i > 1, intermediate slots stay at 0.)
      if pos < m_new {
        new_coeffs[pos] = plus_ast(&[new_coeffs[pos].clone(), c.clone()])?;
      }
    }
  }

  // Strip leading zero coefficients (advancing `nmin`) so cancellation
  // collapses to wolframscript's canonical form — e.g.
  // `Series[Exp[x],{x,0,3}] - 1 - x - x^2` reduces from
  // `SeriesData[x, 0, {0, 0, -1/2, 1/6}, 0, 4, 1]` to
  // `SeriesData[x, 0, {-1/2, 1/6}, 2, 4, 1]`.
  let mut adjusted_nmin = new_nmin;
  while !new_coeffs.is_empty() && matches!(&new_coeffs[0], Expr::Integer(0)) {
    new_coeffs.remove(0);
    adjusted_nmin += 1;
  }
  // Strip trailing zero coefficients too (keeping `new_nmax`), so a
  // cancellation at the top order collapses to wolframscript's form — e.g.
  // Series[Exp[x],…] + Series[Sin[x],…] where the x^3 terms cancel.
  while !new_coeffs.is_empty()
    && matches!(new_coeffs.last(), Some(Expr::Integer(0)))
  {
    new_coeffs.pop();
  }

  // Collect non-SeriesData summands and prepend the unified SeriesData.
  let series_idx_set: std::collections::HashSet<usize> =
    series_indices.iter().copied().collect();
  let other: Vec<Expr> = args
    .iter()
    .enumerate()
    .filter(|(i, _)| !series_idx_set.contains(i))
    .map(|(_, a)| a.clone())
    .collect();
  let data = vec![
    var0,
    x0_0,
    Expr::List(new_coeffs.into()),
    Expr::Integer(adjusted_nmin),
    Expr::Integer(new_nmax),
    Expr::Integer(common_denom),
  ];
  let merged = call("SeriesData", data);
  if other.is_empty() {
    Ok(Some(merged))
  } else {
    let mut new_args = vec![merged];
    new_args.extend(other);
    Ok(Some(plus_ast(&new_args)?))
  }
}

/// Combine two SeriesData factors into one via Cauchy product. Both must
/// share the same `(var, x0)`. The new denom is `lcm(d1, d2)`, the new
/// `nmin` is the sum of starting orders (in common-denom units), and the
/// new `nmax` is `min(n1max+n2min, n2max+n1min)` so the truncation matches
/// the tighter of the two `O(…)` orders. Returns `None` if no two
/// SeriesData factors are present.
fn try_series_data_times(
  args: &[Expr],
) -> Result<Option<Expr>, InterpreterError> {
  let series_indices: Vec<usize> = args
    .iter()
    .enumerate()
    .filter_map(|(i, a)| match a {
      Expr::FunctionCall { name, args: sa }
        if name == "SeriesData" && sa.len() == 6 =>
      {
        Some(i)
      }
      _ => None,
    })
    .collect();
  // One series times factors that depend on its variable (`f''[x]`,
  // `Sin[x]`): each such factor is expanded to the series' order first, as
  // wolframscript does, and the product is taken of the series.
  if series_indices.len() == 1 {
    let only_idx = series_indices[0];
    let Expr::FunctionCall { args: sa, .. } = &args[only_idx] else {
      return Ok(None);
    };
    let (Expr::Identifier(var_name), Expr::Integer(nmax), Expr::Integer(1)) =
      (&sa[0], &sa[4], &sa[5])
    else {
      return Ok(None);
    };
    // At Infinity a factor such as `E^(-x^2)` has no power series; the
    // product stays as it is.
    if crate::functions::math_ast::try_eval_to_f64(&sa[1]).is_none() {
      return Ok(None);
    }
    let dependent: Vec<usize> = (0..args.len())
      .filter(|&i| {
        i != only_idx
          && crate::functions::polynomial_ast::contains_var(&args[i], var_name)
      })
      .collect();
    // `E^SeriesData[…]` has no expansion to join.
    if dependent.is_empty()
      || dependent
        .iter()
        .any(|&i| expr_contains_head(&args[i], "SeriesData"))
    {
      return Ok(None);
    }
    let mut lifted: Vec<Expr> = args.to_vec();
    let expand = |e: &Expr, order: i128| {
      crate::evaluator::evaluate_function_call_ast(
        "Series",
        &[
          e.clone(),
          Expr::List(
            vec![sa[0].clone(), sa[1].clone(), Expr::Integer(order)].into(),
          ),
        ],
      )
    };
    for i in dependent {
      let mut series = expand(&args[i], nmax - 1)?;
      // A factor vanishing to order v at the center carries the product v
      // orders further, so it is expanded that much further too
      // (`Series[f[x], {x, 0, 3}] Sin[x]` is good to O[x]^5).
      if let Expr::FunctionCall { name, args: fa } = &series
        && name == "SeriesData"
        && let Expr::Integer(v) = &fa[3]
        && *v > 0
      {
        series = expand(&args[i], nmax - 1 + v)?;
      }
      if !matches!(&series, Expr::FunctionCall { name, .. } if name == "SeriesData")
      {
        return Ok(None);
      }
      lifted[i] = series;
    }
    return crate::evaluator::evaluate_function_call_ast("Times", &lifted)
      .map(Some);
  }
  if series_indices.len() < 2 {
    return Ok(None);
  }

  let first = &args[series_indices[0]];
  let (var0, x0_0) = match first {
    Expr::FunctionCall { args: sa, .. } => (sa[0].clone(), sa[1].clone()),
    _ => return Ok(None),
  };
  for &idx in &series_indices[1..] {
    if let Expr::FunctionCall { args: sa, .. } = &args[idx] {
      let var_eq = expr_to_string(&sa[0]) == expr_to_string(&var0);
      let x0_eq = expr_to_string(&sa[1]) == expr_to_string(&x0_0);
      if !var_eq || !x0_eq {
        return Ok(None);
      }
    }
  }

  let denom_of = |sa: &[Expr]| -> Option<i128> {
    if let Expr::Integer(d) = &sa[5] {
      Some(*d)
    } else {
      None
    }
  };
  let mut common_denom: i128 = 1;
  for &idx in &series_indices {
    if let Expr::FunctionCall { args: sa, .. } = &args[idx] {
      let d = denom_of(sa).ok_or_else(|| {
        InterpreterError::EvaluationError(
          "SeriesData denom must be Integer".into(),
        )
      })?;
      let g = gcd_i128(common_denom, d);
      if g == 0 {
        return Ok(None);
      }
      common_denom = (common_denom / g).saturating_mul(d.abs());
    }
  }

  // Multiply the SeriesData factors pairwise. Start with the first
  // SeriesData rescaled to the common denom, then fold subsequent factors
  // in via a Cauchy product.
  let to_common = |sa: &[Expr]| -> Option<(i128, i128, Vec<Expr>)> {
    let nmin = match &sa[3] {
      Expr::Integer(n) => *n,
      _ => return None,
    };
    let nmax = match &sa[4] {
      Expr::Integer(n) => *n,
      _ => return None,
    };
    let denom = denom_of(sa)?;
    let scale = common_denom / denom;
    let coeffs = match &sa[2] {
      Expr::List(items) => items.clone(),
      _ => return None,
    };
    Some((nmin * scale, nmax * scale, coeffs.to_vec()))
  };

  let mut acc: Option<(i128, i128, Vec<Expr>, i128)> = None; // (nmin, nmax, coeffs, scale_used)
  for &idx in &series_indices {
    if let Expr::FunctionCall { args: sa, .. } = &args[idx] {
      let denom_i = denom_of(sa).unwrap();
      let scale_i = common_denom / denom_i;
      let Some((nmin_i, nmax_i, coeffs_i)) = to_common(sa) else {
        return Ok(None);
      };
      acc = Some(match acc {
        None => (nmin_i, nmax_i, coeffs_i, scale_i),
        Some((nmin_a, nmax_a, coeffs_a, scale_a)) => {
          // Cauchy product: c_k_new = sum_{i+j*scale_a*scale_i = k_new} a_i * b_j
          // After rescaling, slot k corresponds to exponent (nmin_*+k)/D.
          // Acc occupies slots [0..coeffs_a.len()-1] mapping to scaled
          // exponents nmin_a + k * scale_a (only k where slot is filled
          // with non-zero data; intermediate slots are 0).
          // Same for b: occupies slots at nmin_i + j*scale_i.
          let nmin_new = nmin_a + nmin_i;
          let nmax_new = (nmax_a + nmin_i).min(nmax_i + nmin_a);
          // An empty factor (no terms below its order, `O[x]^2`) leaves
          // only the order: the empty series at nmin_a + nmin_i.
          if nmax_new == nmin_new {
            (nmin_new, nmax_new, Vec::new(), 1)
          } else {
            if nmax_new < nmin_new {
              return Ok(None);
            }
            let m_new = (nmax_new - nmin_new) as usize;
            let mut coeffs_new: Vec<Expr> = vec![Expr::Integer(0); m_new];
            for (i, ai) in coeffs_a.iter().enumerate() {
              let exp_a = nmin_a + (i as i128) * scale_a;
              for (j, bj) in coeffs_i.iter().enumerate() {
                let exp_b = nmin_i + (j as i128) * scale_i;
                let exp_total = exp_a + exp_b;
                if exp_total >= nmax_new {
                  continue;
                }
                let pos = (exp_total - nmin_new) as usize;
                if pos < m_new {
                  let prod = times_ast(&[ai.clone(), bj.clone()])?;
                  coeffs_new[pos] = plus_ast(&[coeffs_new[pos].clone(), prod])?;
                }
              }
            }
            (nmin_new, nmax_new, coeffs_new, 1)
          }
        }
      });
    }
  }
  let (mut nmin_f, nmax_f, mut coeffs_f, _) = acc.unwrap();
  // Trim leading zeros (advancing nmin) and trailing zeros (keeping nmax),
  // matching wolframscript — e.g. a Cauchy product whose top-order term cancels.
  while !coeffs_f.is_empty() && matches!(&coeffs_f[0], Expr::Integer(0)) {
    coeffs_f.remove(0);
    nmin_f += 1;
  }
  while !coeffs_f.is_empty()
    && matches!(coeffs_f.last(), Some(Expr::Integer(0)))
  {
    coeffs_f.pop();
  }
  let data = vec![
    var0,
    x0_0,
    Expr::List(coeffs_f.into()),
    Expr::Integer(nmin_f),
    Expr::Integer(nmax_f),
    Expr::Integer(common_denom),
  ];
  let merged = call("SeriesData", data);

  let series_idx_set: std::collections::HashSet<usize> =
    series_indices.iter().copied().collect();
  let other: Vec<Expr> = args
    .iter()
    .enumerate()
    .filter(|(i, _)| !series_idx_set.contains(i))
    .map(|(_, a)| a.clone())
    .collect();
  if other.is_empty() {
    Ok(Some(merged))
  } else {
    let mut new_args = vec![merged];
    new_args.extend(other);
    Ok(Some(times_ast(&new_args)?))
  }
}

/// Plus[args...] - Sum of arguments, with list threading
/// Which listable operation a `Threaded` broadcast is threading through.
#[derive(Clone, Copy)]
pub enum ThreadedOp {
  Plus,
  Times,
}

/// View `e` as the inner expression of a `Threaded[x]` wrapper.
fn as_threaded(e: &Expr) -> Option<&Expr> {
  match e {
    Expr::FunctionCall { name, args }
      if name == "Threaded" && args.len() == 1 =>
    {
      Some(&args[0])
    }
    _ => None,
  }
}

fn make_threaded(inner: Expr) -> Expr {
  call1("Threaded", inner)
}

/// The dimensions of a (rectangular) nested list, read along first elements.
fn rect_dims(e: &Expr) -> Vec<usize> {
  let mut dims = Vec::new();
  let mut cur = e;
  while let Expr::List(items) = cur {
    dims.push(items.len());
    match items.first() {
      Some(first) => cur = first,
      None => break,
    }
  }
  dims
}

/// Array nesting depth: 0 for an atom, 1 + max child depth for a list.
fn list_rank(e: &Expr) -> usize {
  match e {
    Expr::List(items) => 1 + items.iter().map(list_rank).max().unwrap_or(0),
    _ => 0,
  }
}

fn apply_threaded_op(
  op: ThreadedOp,
  a: &Expr,
  b: &Expr,
) -> Result<Expr, InterpreterError> {
  match op {
    ThreadedOp::Plus => plus_ast(&[a.clone(), b.clone()]),
    ThreadedOp::Times => times_ast(&[a.clone(), b.clone()]),
  }
}

/// Broadcast `inner` (the content of a `Threaded[...]`) against the trailing
/// axes of `plain`. Returns `Ok(None)` when `plain` is shallower than `inner`
/// (WL's `Threaded::thrdts` "too shallow" error).
fn broadcast_threaded(
  plain: &Expr,
  inner: &Expr,
  op: ThreadedOp,
) -> Result<Option<Expr>, InterpreterError> {
  let dp = list_rank(plain);
  let di = list_rank(inner);
  if dp == 0 {
    // A scalar keeps the wrapper: Threaded[scalar op inner].
    return Ok(Some(make_threaded(apply_threaded_op(op, plain, inner)?)));
  }
  if dp < di {
    return Ok(None); // too shallow for the requested threading
  }
  if dp == di {
    // Same rank: combine element-wise and drop the wrapper.
    return Ok(Some(apply_threaded_op(op, plain, inner)?));
  }
  // Deeper: map over the outer axis, broadcasting into each sub-array.
  let Expr::List(items) = plain else {
    return Ok(None);
  };
  let mut out = Vec::with_capacity(items.len());
  for it in items {
    match broadcast_threaded(it, inner, op)? {
      Some(r) => out.push(r),
      None => return Ok(None),
    }
  }
  Ok(Some(Expr::List(out.into())))
}

/// Combine two operands of a `Threaded`-aware operation. Returns `Ok(None)` if
/// the broadcast is too shallow.
fn threaded_binary(
  a: &Expr,
  b: &Expr,
  op: ThreadedOp,
) -> Result<Option<Expr>, InterpreterError> {
  match (as_threaded(a), as_threaded(b)) {
    // Two Threaded operands combine their contents at the lowest level (the
    // shallower one broadcast into the deeper) and keep the wrapper.
    (Some(ia), Some(ib)) => {
      let combined = if list_rank(ia) >= list_rank(ib) {
        broadcast_threaded(ia, ib, op)?
      } else {
        broadcast_threaded(ib, ia, op)?
      };
      Ok(combined.map(|c| match as_threaded(&c) {
        Some(_) => c,
        None => make_threaded(c),
      }))
    }
    (Some(ia), None) => broadcast_threaded(b, ia, op),
    (None, Some(ib)) => broadcast_threaded(a, ib, op),
    (None, None) => Ok(Some(apply_threaded_op(op, a, b)?)),
  }
}

/// Handle a `Plus`/`Times` whose arguments include at least one `Threaded[...]`
/// wrapper, applying right-aligned (trailing-axis) broadcasting. Returns `None`
/// when no argument is `Threaded`, so callers fall through to normal threading.
pub fn try_threaded_op(
  args: &[Expr],
  op: ThreadedOp,
) -> Option<Result<Expr, InterpreterError>> {
  if !args.iter().any(|a| as_threaded(a).is_some()) {
    return None;
  }
  // SparseArray operands (bare or threaded) are combined as their dense
  // forms; the result is sparse again when one of them was.
  let is_sparse = |e: &Expr| matches!(e, Expr::FunctionCall { name, .. } if name == "SparseArray");
  let any_sparse = args
    .iter()
    .any(|a| is_sparse(a) || as_threaded(a).is_some_and(is_sparse));
  if any_sparse {
    let densify = |e: &Expr| -> Expr {
      match e {
        Expr::FunctionCall { name, args: sa } if name == "SparseArray" => {
          crate::functions::list_helpers_ast::sparse_array_ast(sa)
            .unwrap_or_else(|_| e.clone())
        }
        other => other.clone(),
      }
    };
    let dense: Vec<Expr> = args
      .iter()
      .map(|a| match as_threaded(a) {
        Some(inner) => make_threaded(densify(inner)),
        None => densify(a),
      })
      .collect();
    if dense
      .iter()
      .any(|a| is_sparse(a) || as_threaded(a).is_some_and(is_sparse))
    {
      return None;
    }
    return Some(try_threaded_op(&dense, op)?.map(|r| {
      if matches!(r, Expr::List(_)) {
        crate::evaluator::dispatch::list_operations::dense_to_sparse_array_with_default(
          &r,
          &Expr::Integer(0),
        )
        .unwrap_or(r)
      } else {
        r
      }
    }));
  }
  // A list with parts of different depths or lengths takes no threading.
  if args.iter().any(|a| {
    let array = as_threaded(a).unwrap_or(a);
    matches!(array, Expr::List(_))
      && crate::functions::calculus_ast::is_ragged(array)
  }) {
    let name = match op {
      ThreadedOp::Plus => "Plus",
      ThreadedOp::Times => "Times",
    };
    let shown = unevaluated(name, args);
    crate::emit_message(&crate::syntax::format_message_with_expr(
      "Threaded::thrra: Threaded combined with nonrectangular list arguments \
       encountered in ",
      &shown,
      ".",
    ));
    let mut sorted = args.to_vec();
    sorted.sort_by(crate::functions::list_helpers_ast::sorting::canonical_cmp);
    return Some(Ok(unevaluated(name, &sorted)));
  }
  // The threaded array must match the lowest-level dimensions of every
  // array it is combined with.
  let plain_dims: Vec<Vec<usize>> = args
    .iter()
    .filter(|a| as_threaded(a).is_none() && list_rank(a) > 0)
    .map(rect_dims)
    .collect();
  for t in args.iter().filter_map(as_threaded) {
    let td = rect_dims(t);
    if plain_dims
      .iter()
      .any(|pd| pd.len() >= td.len() && pd[pd.len() - td.len()..] != td[..])
    {
      let bin_op = match op {
        ThreadedOp::Plus => BinaryOperator::Plus,
        ThreadedOp::Times => BinaryOperator::Times,
      };
      let mut folded = args[0].clone();
      for a in &args[1..] {
        folded = binop(bin_op, folded, a.clone());
      }
      crate::emit_message(&crate::syntax::format_message_with_expr(
        "Threaded::thrdims: Instances of Threaded with different argument \
         dimensions encountered in ",
        &folded,
        ".",
      ));
      return Some(Ok(folded));
    }
  }
  let mut acc = args[0].clone();
  for b in &args[1..] {
    match threaded_binary(&acc, b, op) {
      Ok(Some(r)) => acc = r,
      Ok(None) => {
        // "Too shallow" — emit the message and leave the operation
        // unevaluated as a left-folded BinaryOp (which is not re-evaluated).
        let bin_op = match op {
          ThreadedOp::Plus => BinaryOperator::Plus,
          ThreadedOp::Times => BinaryOperator::Times,
        };
        let mut folded = args[0].clone();
        for a in &args[1..] {
          folded = binop(bin_op, folded, a.clone());
        }
        let pos = args
          .iter()
          .position(|a| as_threaded(a).is_some())
          .map_or(0, |i| i + 1);
        crate::emit_message(&crate::syntax::format_message_pieces(&[
          crate::syntax::MessagePiece::Text(format!(
            "Threaded::thrdts: The level specified for threading the argument at position {pos} in "
          )),
          crate::syntax::MessagePiece::Expr(&folded),
          crate::syntax::MessagePiece::Text(" is too shallow.".to_string()),
        ]));
        return Some(Ok(folded));
      }
      Err(e) => return Some(Err(e)),
    }
  }
  Some(Ok(acc))
}

/// Numeric literal usable as a Complex[re, im] component.
fn is_numeric_literal_part(e: &Expr) -> bool {
  match e {
    Expr::Integer(_)
    | Expr::BigInteger(_)
    | Expr::Real(_)
    | Expr::BigFloat(_, _) => true,
    Expr::FunctionCall { name, args } => {
      name == "Rational"
        && args.len() == 2
        && matches!(args[0], Expr::Integer(_) | Expr::BigInteger(_))
        && matches!(args[1], Expr::Integer(_) | Expr::BigInteger(_))
    }
    _ => false,
  }
}

/// Split a numeric-complex `re - im*I` summand (the BinaryOp Minus shape
/// built by `build_complex_float_expr` for complex Times/Power results) into
/// `(re, (-im)*I)` so plus_ast can fold it with other complex terms. Symbolic
/// differences return None and keep their opaque shape.
fn split_numeric_complex_minus(e: &Expr) -> Option<(Expr, Expr)> {
  let Expr::BinaryOp {
    op: BinaryOperator::Minus,
    left,
    right,
  } = e
  else {
    return None;
  };
  // Only numeric complex literals; the negation below keeps exact components
  // exact (no float coercion happens).
  try_extract_complex_float(e)?;
  let is_i = |x: &Expr| matches!(x, Expr::Identifier(s) if s == "I");
  let neg_imag = match right.as_ref() {
    Expr::BinaryOp {
      op: BinaryOperator::Times,
      left: coeff,
      right: i,
    } if is_i(i) => {
      let neg_coeff = match coeff.as_ref() {
        Expr::Real(f) => Expr::Real(-f),
        Expr::Integer(n) => Expr::Integer(-n),
        _ => return None,
      };
      times2(neg_coeff, *i.clone())
    }
    i if is_i(i) => times2(Expr::Integer(-1), id_expr("I")),
    _ => return None,
  };
  Some(((**left).clone(), neg_imag))
}

/// Wolfram's machine-precision fold: the operands combine as a balanced
/// divide-and-conquer tree with ceil split (left half gets the extra
/// element), not left-to-right. Total[Table[0.1, 10]] is exactly 1.
/// (a left-to-right fold gives 0.9999999999999999) and
/// Plus[22, -59, 34, 14.6] is 11.600000000000001 because 22-59 and
/// 34+14.6 combine first. The same tree shape applies to Times
/// (Times[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7] → 0.000504).
fn machine_tree_fold(xs: &[f64], op: fn(f64, f64) -> f64) -> f64 {
  match xs.len() {
    1 => xs[0],
    2 => op(xs[0], xs[1]),
    n => {
      let m = n.div_ceil(2);
      op(
        machine_tree_fold(&xs[..m], op),
        machine_tree_fold(&xs[m..], op),
      )
    }
  }
}

/// Machine-precision Plus over the numeric terms, in input order, as the
/// balanced machine tree (see `coeff_tree_fold`): Plus[2^60, 1, -2^60, 0.5]
/// is 0. and Plus[22, -59, 34, 14.6] is 11.600000000000001, not
/// (-3 + 14.6) = 11.6, while adjacent exact terms combine exactly
/// (Plus[19/27, 49/3, 0.1, 0.2] is 17.33703703703704, one ulp away from
/// the per-term f64 sum).
fn machine_sum(terms: &[Coeff]) -> f64 {
  if terms.is_empty() {
    return 0.0;
  }
  coeff_tree_fold(terms, Coeff::add).to_f64()
}

/// Balanced machine tree fold over numeric Plus/Times operands in input
/// order: the left half takes ceil(n/2) operands. A node whose two sides
/// are both exact combines exactly (with BigInt promotion); a node mixing
/// exact and Real converts the exact side to f64. Mirrors wolframscript's
/// n-ary numeric folding (verified over random batches by the
/// differential fuzzer).
fn coeff_tree_fold(xs: &[Coeff], op: fn(&Coeff, &Coeff) -> Coeff) -> Coeff {
  match xs.len() {
    1 => xs[0].clone(),
    2 => op(&xs[0], &xs[1]),
    n => {
      let m = n.div_ceil(2);
      op(
        &coeff_tree_fold(&xs[..m], op),
        &coeff_tree_fold(&xs[m..], op),
      )
    }
  }
}

/// Whether a summand of a Plus is (a multiple of, or a sum holding) a
/// `Music…` object. Shallow on purpose: it runs for every Plus.
fn args_mention_music_object(args: &[Expr]) -> bool {
  fn is_music(e: &Expr, depth: usize) -> bool {
    match e {
      Expr::FunctionCall { name, args } => {
        name.starts_with("Music")
          || (depth > 0
            && matches!(name.as_str(), "Times" | "Plus")
            && args.iter().any(|a| is_music(a, depth - 1)))
      }
      Expr::BinaryOp { left, right, .. } if depth > 0 => {
        is_music(left, depth - 1) || is_music(right, depth - 1)
      }
      Expr::UnaryOp { operand, .. } if depth > 0 => {
        is_music(operand, depth - 1)
      }
      _ => false,
    }
  }
  args.iter().any(|a| is_music(a, 2))
}

/// Arithmetic on images is pixelwise: `img1 + img2`, `2 img`, `img + 0.1`
/// and `img^2` are images whose pixels combine under `op`, as in
/// wolframscript (where the result is a Real32 image). Operands are images
/// of one size or real numbers; a one-channel image combines with every
/// channel of a multi-channel one. `None` when the operands are anything
/// else.
pub(crate) fn image_arithmetic(
  args: &[Expr],
  op: impl Fn(f64, f64) -> f64,
) -> Option<Expr> {
  image_arithmetic_rounded(args, op, true)
}

/// [`image_arithmetic`], choosing whether each result is rounded to single
/// precision: sums and products are (a Real32 image), while wolframscript's
/// `img^p` is a Real64 image of the double-precision power.
pub(crate) fn image_arithmetic_rounded(
  args: &[Expr],
  op: impl Fn(f64, f64) -> f64,
  round_result: bool,
) -> Option<Expr> {
  if args.len() < 2 || !args.iter().any(|a| matches!(a, Expr::Image { .. })) {
    return None;
  }
  enum Operand<'a> {
    Scalar(f64),
    Pixels { data: &'a [f64], channels: usize },
  }
  let mut size: Option<(u32, u32)> = None;
  let mut channels = 1usize;
  let mut color_space = None;
  let mut operands = Vec::with_capacity(args.len());
  for a in args {
    match a {
      Expr::Image {
        width,
        height,
        channels: ch,
        data,
        color_space: cs,
        ..
      } => {
        if size.is_some_and(|s| s != (*width, *height)) {
          return None;
        }
        size = Some((*width, *height));
        let ch = *ch as usize;
        if ch != 1 && channels != 1 && ch != channels {
          return None;
        }
        if ch > channels {
          channels = ch;
          color_space = *cs;
        }
        operands.push(Operand::Pixels { data, channels: ch });
      }
      Expr::Integer(_) | Expr::Real(_) | Expr::BigFloat(..) => {
        operands.push(Operand::Scalar(try_eval_to_f64(a)?));
      }
      Expr::FunctionCall { name, .. } if name == "Rational" => {
        operands.push(Operand::Scalar(try_eval_to_f64(a)?));
      }
      _ => return None,
    }
  }
  let (width, height) = size?;
  let pixels = width as usize * height as usize;
  let value = |o: &Operand, pixel: usize, channel: usize| match o {
    Operand::Scalar(v) => *v,
    Operand::Pixels { data, channels: 1 } => data[pixel],
    Operand::Pixels { data, channels: ch } => data[pixel * ch + channel],
  };
  // Real32 arithmetic: every operand and every partial result is rounded
  // to single precision, so `0.8 + 0.1` is the Real32 sum 0.90000004.
  let f32r = |v: f64| v as f32 as f64;
  let mut out = Vec::with_capacity(pixels * channels);
  for pixel in 0..pixels {
    for channel in 0..channels {
      let mut acc = f32r(value(&operands[0], pixel, channel));
      for o in &operands[1..] {
        acc = op(acc, f32r(value(o, pixel, channel)));
        if round_result {
          acc = f32r(acc);
        }
      }
      out.push(acc);
    }
  }
  Some(Expr::Image {
    width,
    height,
    channels: channels as u8,
    data: std::sync::Arc::new(out),
    image_type: if round_result {
      crate::syntax::ImageType::Real32
    } else {
      crate::syntax::ImageType::Real64
    },
    color_space,
    display_size: None,
  })
}

/// Wolfram's machine fold of `args` (see `machine_tree_fold`) when every
/// one is a machine real and the sum is finite.
/// Sum of machine reals in `Plus`'s balanced tree order, so callers that
/// fold big numeric vectors directly in `f64` (statistics on 10^7 samples)
/// agree bit-for-bit with evaluating `Plus` over the same terms.
pub fn machine_real_total(xs: &[f64]) -> f64 {
  if xs.is_empty() {
    return 0.0;
  }
  machine_tree_fold(xs, |a, b| a + b)
}

fn machine_real_sum(args: &[Expr]) -> Option<f64> {
  let reals: Vec<f64> = args
    .iter()
    .map(|a| match a {
      Expr::Real(r) => Some(*r),
      _ => None,
    })
    .collect::<Option<_>>()?;
  let sum = machine_tree_fold(&reals, |a, b| a + b);
  sum.is_finite().then_some(sum)
}

/// Elementwise machine-real arithmetic on two (possibly nested) lists, or a
/// list and a scalar, evaluated directly in `f64`. Large numeric arrays (e.g.
/// simulation grids) otherwise go through the general threading machinery per
/// element. Returns `None` — leaving everything to the general path — unless
/// the shapes agree, every leaf is a number, no leaf pair is all-exact
/// (`2 + 2` must stay an integer) and every result is finite.
pub fn machine_tensor_binary(
  a: &Expr,
  b: &Expr,
  op: fn(f64, f64) -> f64,
) -> Option<Expr> {
  fn leaf(e: &Expr) -> Option<(f64, bool)> {
    match e {
      Expr::Real(r) => Some((*r, true)),
      Expr::Integer(i) => Some((*i as f64, false)),
      _ => None,
    }
  }
  match (a, b) {
    (Expr::List(xs), Expr::List(ys)) => {
      if xs.len() != ys.len() {
        return None;
      }
      xs.iter()
        .zip(ys)
        .map(|(x, y)| machine_tensor_binary(x, y, op))
        .collect::<Option<Vec<_>>>()
        .map(|v| Expr::List(v.into()))
    }
    (Expr::List(xs), y) => xs
      .iter()
      .map(|x| machine_tensor_binary(x, y, op))
      .collect::<Option<Vec<_>>>()
      .map(|v| Expr::List(v.into())),
    (x, Expr::List(ys)) => ys
      .iter()
      .map(|y| machine_tensor_binary(x, y, op))
      .collect::<Option<Vec<_>>>()
      .map(|v| Expr::List(v.into())),
    (x, y) => {
      let ((xv, xr), (yv, yr)) = (leaf(x)?, leaf(y)?);
      let v = op(xv, yv);
      (xr || yr)
        .then_some(v)
        .filter(|v| v.is_finite())
        .map(Expr::Real)
    }
  }
}

/// Elementwise `op` over a (possibly nested) list whose leaves are all machine
/// reals, or `None` (leaving the general path to it) for anything else,
/// including a non-finite result.
pub fn machine_tensor_map(e: &Expr, op: fn(f64) -> f64) -> Option<Expr> {
  match e {
    Expr::List(items) => items
      .iter()
      .map(|x| machine_tensor_map(x, op))
      .collect::<Option<Vec<_>>>()
      .map(|v| Expr::List(v.into())),
    Expr::Real(r) => Some(op(*r)).filter(|v| v.is_finite()).map(Expr::Real),
    _ => None,
  }
}

/// A sum of three or more arrays/scalars whose leaves are all machine reals,
/// folded per element in the balanced machine order of `machine_real_sum`.
fn machine_tensor_sum(args: &[&Expr], op: fn(f64, f64) -> f64) -> Option<Expr> {
  if args.iter().any(|a| matches!(a, Expr::List(_))) {
    let len = args.iter().find_map(|a| match a {
      Expr::List(items) => Some(items.len()),
      _ => None,
    })?;
    let mut rows = Vec::with_capacity(len);
    for i in 0..len {
      let column = args
        .iter()
        .map(|a| match a {
          Expr::List(items) if items.len() == len => Some(&items[i]),
          Expr::List(_) => None,
          scalar => Some(*scalar),
        })
        .collect::<Option<Vec<_>>>()?;
      rows.push(machine_tensor_sum(&column, op)?);
    }
    return Some(Expr::List(rows.into()));
  }
  let reals = args
    .iter()
    .map(|a| match a {
      Expr::Real(r) => Some(*r),
      _ => None,
    })
    .collect::<Option<Vec<_>>>()?;
  Some(machine_tree_fold(&reals, op))
    .filter(|v| v.is_finite())
    .map(Expr::Real)
}

/// `machine_tensor_binary` for a two-argument call with at least one list.
pub fn machine_tensor_call(
  args: &[Expr],
  op: fn(f64, f64) -> f64,
) -> Option<Expr> {
  match args {
    [_, _, _, ..] if args.iter().any(|a| matches!(a, Expr::List(_))) => {
      machine_tensor_sum(&args.iter().collect::<Vec<_>>(), op)
    }
    [a, b] if matches!(a, Expr::List(_)) || matches!(b, Expr::List(_)) => {
      machine_tensor_binary(a, b, op)
    }
    _ => None,
  }
}

pub fn plus_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  // Native CAS loops (Integrate, Expand) run on these primitives rather
  // than through the evaluator, so they are resource-limit checkpoints too.
  crate::evaluator::check_limits()?;
  if args.is_empty() {
    return Ok(Expr::Integer(0));
  }
  // A sum of machine reals alone is folded directly, in the general machine
  // path's tree order; a non-finite result takes that path for its overflow
  // handling.
  if args.len() >= 2
    && let Some(sum) = machine_real_sum(args)
  {
    return Ok(Expr::Real(sum));
  }
  if let Some(image) = image_arithmetic(args, |a, b| a + b) {
    return Ok(image);
  }
  // Overflow[] plus numbers, Underflow[] included, is Overflow[]
  // (wolframscript; Underflow[] plus numbers stays a term of its own).
  if args.iter().any(|a| {
    matches!(a, Expr::FunctionCall { name, args } if name == "Overflow" && args.is_empty())
  }) && args.iter().all(|a| {
    matches!(a, Expr::FunctionCall { name, args } if (name == "Overflow" || name == "Underflow") && args.is_empty())
      || matches!(
        a,
        Expr::Integer(_) | Expr::BigInteger(_) | Expr::Real(_) | Expr::BigFloat(..)
      )
      || matches!(a, Expr::FunctionCall { name, args } if name == "Rational" && args.len() == 2)
  }) {
    return Ok(call0("Overflow"));
  }
  if let Some(sum) = super::canonical_polynomial::canonical_polynomial_sum(args)
  {
    return Ok(sum);
  }
  if let Some(sum) = super::canonical_polynomial::plain_call_sum(args) {
    return Ok(sum);
  }

  // Sums of plain numbers (the hot path of numeric loops) can never involve
  // Threaded, dates, series, quantities, intervals, music objects or Around,
  // so skip those probes — several of them flatten and clone the arguments.
  let plain_numbers = args.iter().all(|a| match a {
    Expr::Integer(_)
    | Expr::BigInteger(_)
    | Expr::Real(_)
    | Expr::BigFloat(..) => true,
    Expr::FunctionCall { name, args: parts }
      if name == "Complex" || name == "Rational" =>
    {
      parts.iter().all(is_numeric_literal_part)
    }
    // Machine complex numbers are `re + im*I` / `re - im*I` expressions, and
    // internal re-sums see their pieces (`I`, `im*I`, …) on their own.
    _ => try_extract_complex_float(a).is_some(),
  });
  if !plain_numbers {
    // Threaded[...] broadcasting takes precedence over ordinary list threading.
    if let Some(result) = try_threaded_op(args, ThreadedOp::Plus) {
      return result;
    }

    // Handle DateObject subtraction: DateObject[...] - DateObject[...] → Quantity[n, "Days"]
    if let Some(result) = try_date_object_subtraction(args) {
      return result;
    }

    // Handle DateObject + Quantity[n, unit]: shift the date by the time span
    // (commutatively, and for any number of calendar-unit quantities).
    if let Some(result) = try_date_object_plus_quantity(args) {
      return result;
    }

    // Handle TimeObject + Quantity[n, time-unit]: shift the time of day.
    if let Some(result) = try_time_object_plus_quantity(args) {
      return result;
    }

    // Combine multiple `SeriesData[var, x0, …]` summands sharing the same
    // (var, x0) into a single SeriesData. Truncates to the minimum order.
    if let Some(result) = try_series_data_plus(args)? {
      return Ok(result);
    }

    // A time-series operand keeps the series, combining the values.
    if let Some(result) =
      crate::functions::timeseries_ast::try_series_arithmetic("Plus", args)
    {
      return Ok(result);
    }

    if let Some(result) =
      crate::functions::linear_algebra_ast::structured_matrix_call("Plus", args)
    {
      return result;
    }

    // A SparseArray summand keeps the sum sparse (the background shifts).
    if let Some(result) =
      crate::functions::list_helpers_ast::try_sparse_array_arithmetic(
        "Plus", args,
      )
    {
      return Ok(result);
    }
    // Handle Quantity arithmetic before anything else
    if let Some(result) =
      crate::functions::quantity_ast::try_quantity_plus(args)
    {
      return result;
    }

    // Handle Interval arithmetic
    if let Some(result) =
      crate::functions::interval_ast::try_interval_plus(args)
    {
      return result;
    }

    // Music arithmetic (WL 15) only applies when a summand is a music
    // object; the handlers flatten and clone every term, so they are not
    // run for ordinary sums.
    if args_mention_music_object(args) {
      // Handle MusicChord transposition (WL 15): `MusicChord[{…}] + MusicInterval[…]`
      // shifts every chord tone by the interval span. Checked before the pitch sum
      // since a chord summand is not itself a pitch.
      if let Some(result) =
        crate::functions::music_ast::try_music_chord_plus_interval(args)
      {
        return Ok(result);
      }

      // Handle music container/event transposition (WL 15): adding a MusicInterval
      // to a MusicNote/MusicMeasure/MusicVoice/MusicScore/MusicScale shifts every
      // pitch it contains by the interval span.
      if let Some(result) =
        crate::functions::music_ast::try_music_container_plus_interval(args)
      {
        return Ok(result);
      }

      // Handle MusicPitch arithmetic (WL 15): adding/subtracting pitch objects
      // combines them along the diatonic-position and MIDI-number axes; adding a
      // MusicInterval transposes the pitch.
      if let Some(result) =
        crate::functions::music_ast::try_music_pitch_plus(args)
      {
        return Ok(result);
      }

      // Handle MusicDuration arithmetic (WL 15): a sum of (scaled) durations
      // combines their rhythmic values, e.g. `3 MusicDuration[1/2] + MusicDuration[1/4]`
      // → `MusicDuration[<|"Duration" -> 7/4|>]`.
      if let Some(products) =
        crate::functions::music_ast::music_duration_plus_terms(args)
      {
        // Evaluate each `Times[coeff, value]` product before summing, then add the
        // resulting rhythmic values exactly.
        let values: Result<Vec<Expr>, _> = products
          .iter()
          .map(crate::evaluator::evaluate_expr_to_expr)
          .collect();
        let total =
          crate::evaluator::evaluate_function_call_ast("Plus", &values?)?;
        return Ok(crate::functions::music_ast::music_duration_from_value(
          total,
        ));
      }
    }

    // Around (uncertain-value) error propagation.
    if let Some(result) = try_around_plus(args) {
      return Ok(result);
    }
    if let Some(result) = symbolic_around_plus(args) {
      return result;
    }
  }

  // Flatten nested Plus arguments (recursive to handle deeply nested Plus).
  // Both `FunctionCall { name: "Plus", … }` and `BinaryOp::Plus` are
  // unwrapped so that, for example, `Plus[1., Plus[0., 0.*I]]` (the
  // second summand built as a BinaryOp by `times_ast` for `0. I`)
  // collapses to `Plus[1., 0., 0.*I]` rather than leaving the inner
  // BinaryOp intact and printing `1. + (0. + 0.*I)`.
  let mut flat_args: Vec<Expr> = Vec::new();
  let mut stack: Vec<Expr> = args.iter().rev().cloned().collect();
  while let Some(arg) = stack.pop() {
    match arg {
      Expr::FunctionCall {
        ref name,
        args: ref inner_args,
      } if name == "Plus" => {
        for inner in inner_args.iter().rev() {
          stack.push(inner.clone());
        }
      }
      Expr::BinaryOp {
        op: BinaryOperator::Plus,
        ref left,
        ref right,
      } => {
        stack.push((**right).clone());
        stack.push((**left).clone());
      }
      // Split a numeric `Complex[re, im]` summand (as produced by complex
      // Times/Power results) into `re + im*I` so the ordinary
      // real/imaginary-term combining below folds it with other terms;
      // otherwise `(1.5 + 2.5 I) + Complex[2., -3.75]` stays uncombined.
      Expr::FunctionCall {
        ref name,
        args: ref cargs,
      } if name == "Complex"
        && cargs.len() == 2
        && cargs.iter().all(is_numeric_literal_part) =>
      {
        flat_args.push(cargs[0].clone());
        stack.push(times2(cargs[1].clone(), id_expr("I")));
      }
      other => {
        if let Some((re, imag)) = split_numeric_complex_minus(&other) {
          flat_args.push(re);
          flat_args.push(imag);
        } else {
          flat_args.push(other);
        }
      }
    }
  }

  // Propagate Indeterminate through addition.
  for arg in &flat_args {
    if matches!(arg, Expr::Identifier(n) if n == "Indeterminate") {
      return Ok(id_expr("Indeterminate"));
    }
  }
  if flat_args.iter().any(is_undefined) {
    return Ok(id_expr("Undefined"));
  }

  // An infinite term swallows every finite one. Two infinities in the same
  // direction collapse to that direction, exactly opposite ones (and any
  // ComplexInfinity meeting another infinity) are Indeterminate, and two
  // different-but-not-opposite directions stay unevaluated — wolframscript
  // does not choose between them.
  {
    let infinite: Vec<Option<Expr>> =
      flat_args.iter().filter_map(infinity_direction).collect();
    if !infinite.is_empty() {
      // Terms with an infinity inside are not finite: `Infinity + x Infinity`
      // stays.
      let (kept, absorbed): (Vec<Expr>, Vec<Expr>) = flat_args
        .iter()
        .cloned()
        .partition(|a| infinity_direction(a).is_none() && mentions_infinity(a));
      if !kept.is_empty() {
        let mut terms = Vec::new();
        for part in [plus_ast(&absorbed)?, plus_ast(&kept)?] {
          match &part {
            Expr::FunctionCall { name, args } if name == "Plus" => {
              terms.extend(args.iter().cloned());
            }
            Expr::Identifier(n) if n == "Indeterminate" => {
              return Ok(id_expr("Indeterminate"));
            }
            _ => terms.push(part),
          }
        }
        crate::functions::list_helpers_ast::sort_by_tolerant(
          &mut terms,
          compare_plus_terms,
        );
        return Ok(unevaluated("Plus", &terms));
      }
      let complex_inf = infinite.iter().any(std::option::Option::is_none);
      let mut directions: Vec<Expr> = Vec::new();
      for dir in infinite.iter().flatten() {
        let shown = expr_to_string(dir);
        if !directions.iter().any(|d| expr_to_string(d) == shown) {
          directions.push(dir.clone());
        }
      }
      // ComplexInfinity alone (with finite terms) keeps its direction.
      if complex_inf && directions.is_empty() && infinite.len() == 1 {
        return Ok(id_expr("ComplexInfinity"));
      }
      let opposite = directions.len() == 2
        && matches!(
          crate::evaluator::evaluate_expr_to_expr(&plus(vec![
            directions[0].clone(),
            directions[1].clone()
          ])),
          Ok(Expr::Integer(0))
        );
      if complex_inf || opposite {
        let unit = opposite
          && directions
            .iter()
            .all(crate::functions::predicate_ast::is_complex_number);
        crate::emit_message(if unit {
          "Infinity::indet: Indeterminate expression -I Infinity + I Infinity \
           encountered."
        } else {
          "Infinity::indet: Indeterminate expression -Infinity + Infinity \
           encountered."
        });
        return Ok(id_expr("Indeterminate"));
      }
      if directions.len() == 1 {
        return crate::evaluator::evaluate_expr_to_expr(&call1(
          "DirectedInfinity",
          directions[0].clone(),
        ));
      }
      // Several unrelated directions: leave the sum alone.
      // (Finite terms are gone all the same.)
      if directions.len() > 1 {
        directions
          .sort_by(crate::functions::list_helpers_ast::sorting::canonical_cmp);
        let terms = directions
          .into_iter()
          .map(|d| {
            crate::evaluator::evaluate_expr_to_expr(&call1(
              "DirectedInfinity",
              d,
            ))
          })
          .collect::<Result<Vec<_>, _>>()?;
        return Ok(unevaluated("Plus", &terms));
      }
    }
  }

  // Check for list threading
  let has_list = flat_args.iter().any(|a| matches!(a, Expr::List(_)));
  if has_list && flat_args.len() == 1 {
    return Ok(flat_args[0].clone());
  }
  if has_list {
    // Delegate each element sum to plus_ast so rationals, bigints, symbolic
    // terms, etc. are handled consistently with the non-list path.
    return thread_listable_over_lists("Plus", &flat_args, plus_ast);
  }

  // Check if any argument needs BigInt arithmetic (BigInteger or large Integer exceeding f64 precision)
  let has_bigint = flat_args.iter().any(needs_bigint_arithmetic);

  // The integer-only fast path below cannot combine Rational terms (it would
  // drop them into the symbolic list). When any rational is present, fall
  // through to the general exact path, which is BigInt-aware via expr_to_coeff.
  let has_rational = flat_args.iter().any(|a| {
    matches!(a, Expr::FunctionCall { name, args }
      if name == "Rational" && args.len() == 2)
  });
  // Likewise a machine Real forces the general machine fold (which is
  // BigInt-aware via expr_to_coeff): Plus[2^60, 1, -2^60, 0.5] is 0.
  // because every term converts to f64 individually — the fast path
  // would sum the integers exactly and leave `1 + 0.5` uncombined. An
  // arbitrary-precision number goes to `bigfloat_plus` the same way.
  let has_real_arg = flat_args
    .iter()
    .any(|a| matches!(a, Expr::Real(_) | Expr::BigFloat(..)));

  if has_bigint && !has_rational && !has_real_arg {
    let mut big_sum = BigInt::from(0);
    let mut all_int = true;
    let mut symbolic_args: Vec<Expr> = Vec::new();

    for arg in &flat_args {
      match arg {
        Expr::Integer(n) => big_sum += BigInt::from(*n),
        Expr::BigInteger(n) => big_sum += n,
        _ => {
          all_int = false;
          symbolic_args.push(arg.clone());
        }
      }
    }

    if all_int {
      return Ok(bigint_to_expr(big_sum));
    }

    // The other terms combine and order among themselves like in any sum;
    // the integer leads.
    let rest = plus_ast(&symbolic_args)?;
    if big_sum == BigInt::from(0) {
      return Ok(rest);
    }
    let constant = bigint_to_expr(big_sum);
    return Ok(match rest {
      Expr::FunctionCall { ref name, ref args } if name == "Plus" => {
        let mut final_args = vec![constant];
        final_args.extend(args.iter().cloned());
        plus(final_args)
      }
      other if is_numeric_literal_part(&other) => {
        return plus_ast(&[constant, other]);
      }
      other => plus(vec![constant, other]),
    });
  }

  // Classify arguments: exact (Integer/Rational), real (Real), bigfloat, or symbolic
  let mut has_real = false;
  let mut has_bigfloat = false;
  let mut all_numeric = true;
  for arg in &flat_args {
    match arg {
      Expr::Real(_) => has_real = true,
      Expr::BigFloat(_, _) => has_bigfloat = true,
      Expr::Integer(_) | Expr::BigInteger(_) => {}
      // Rational with Integer or BigInteger numerator/denominator (the
      // BigInteger case arises once denominators exceed i128, e.g. Egyptian
      // fraction expansions). expr_to_coeff handles both exactly.
      Expr::FunctionCall { name, args: rargs }
        if name == "Rational"
          && rargs.len() == 2
          && matches!(rargs[0], Expr::Integer(_) | Expr::BigInteger(_))
          && matches!(rargs[1], Expr::Integer(_) | Expr::BigInteger(_)) => {}
      _ => {
        all_numeric = false;
      }
    }
  }

  // A machine number makes the whole sum machine precision: an
  // arbitrary-precision summand — or the coefficient of an arbitrary-
  // precision imaginary term — joins the machine fold as the f64 it rounds
  // to (`1.5 + 2.5`30` → `4.`, `2. I - 2.`30 I` → `0. + 0.*I`).
  // Regression: such summands used to be dropped from the sum.
  let is_machine_imaginary = |e: &Expr| match e {
    Expr::FunctionCall { name, args } if name == "Times" && args.len() == 2 => {
      matches!(args[0], Expr::Real(_))
        && matches!(&args[1], Expr::Identifier(s) if s == "I")
    }
    _ => false,
  };
  let is_bigfloat_number = |e: &Expr| match e {
    Expr::BigFloat(..) => true,
    Expr::FunctionCall { name, args } if name == "Times" && args.len() == 2 => {
      matches!(args[0], Expr::BigFloat(..))
        && matches!(&args[1], Expr::Identifier(s) if s == "I")
    }
    _ => false,
  };
  if (has_real || flat_args.iter().any(is_machine_imaginary))
    && flat_args.iter().any(is_bigfloat_number)
  {
    let demote = |e: &Expr| match e {
      Expr::BigFloat(digits, _) => digits
        .parse::<f64>()
        .ok()
        .filter(|v| v.is_finite())
        .map(Expr::Real),
      _ => None,
    };
    for arg in &mut flat_args {
      if let Some(r) = demote(arg) {
        *arg = r;
      } else if let Expr::FunctionCall { name, args } = arg
        && name == "Times"
        && args.len() == 2
        && matches!(&args[1], Expr::Identifier(s) if s == "I")
        && let Some(r) = demote(&args[0])
      {
        *arg = times2(r, id_expr("I"));
      }
    }
    has_real = flat_args.iter().any(|a| matches!(a, Expr::Real(_)));
    // A BigFloat beyond the machine range cannot join the machine fold and
    // keeps the sum arbitrary precision.
    has_bigfloat = flat_args.iter().any(|a| matches!(a, Expr::BigFloat(..)));
  }

  // If all numeric and no Reals/BigFloats, use exact rational arithmetic.
  // Uses Coeff::add which transparently promotes to BigInt on i128 overflow.
  if all_numeric && !has_real && !has_bigfloat {
    let mut sum = Coeff::Exact(0, 1);
    for arg in &flat_args {
      if let Some(c) = expr_to_coeff(arg) {
        sum = sum.add(&c);
      }
    }
    return Ok(sum.to_expr());
  }

  // If all numeric with BigFloat, use precision-tracked arithmetic. With a
  // machine Real in the sum (its BigFloats past the machine range) the
  // result is machine precision, as for Times.
  if all_numeric && has_bigfloat {
    if has_real {
      return Ok(with_machine_overflow_precision(bigfloat_plus(
        &at_machine_precision(&flat_args),
      )));
    }
    return Ok(bigfloat_plus(&flat_args));
  }
  // An exact numeric term (`Sqrt[5]`, `Pi`) joins an arbitrary-precision
  // sum as a number: numericized with guard digits it carries no error of
  // its own, so `3.5`50 + Sqrt[5]` is one number of about 50 digits.
  if has_bigfloat
    && !has_real
    && let Some(precision) = flat_args
      .iter()
      .filter_map(|a| match a {
        Expr::BigFloat(_, p) => Some(*p),
        _ => None,
      })
      .reduce(f64::min)
    && flat_args.iter().all(|a| {
      matches!(a, Expr::BigFloat(..))
        || expr_to_coeff(a).is_some()
        || (crate::functions::predicate_ast::is_numeric_q(a)
          && !contains_imaginary_unit(a))
    })
  {
    let numericized: Vec<Expr> = flat_args
      .iter()
      .map(|a| {
        if matches!(a, Expr::BigFloat(..)) || expr_to_coeff(a).is_some() {
          Ok(a.clone())
        } else {
          crate::functions::math_ast::n_ast(&[
            a.clone(),
            Expr::Real(precision + 20.0),
          ])
        }
      })
      .collect::<Result<_, _>>()?;
    if numericized
      .iter()
      .all(|a| matches!(a, Expr::BigFloat(..)) || expr_to_coeff(a).is_some())
    {
      return Ok(bigfloat_plus(&numericized));
    }
  }

  // Exact numeric terms (`Sqrt[2]`, `Cosh[1]`, `E^I`) beside
  // arbitrary-precision numbers are numericized and the numbers summed to
  // one, also next to symbolic terms (`x + 3.`30 + Sqrt[2]` is
  // `4.414…`30.17 + x`). Beside a complex sum the exact terms are taken
  // to the accuracy of the other numbers' sum plus $MachinePrecision +
  // Log10[2], as wolframscript does (`Pi + 1.`30 I` has a real part of
  // accuracy 46.2556), else with 20 guard digits.
  if let Some(sum) = sum_numericizing_exact_terms(&flat_args)? {
    return Ok(sum);
  }

  // If all numeric but has Reals, fold to f64 as the balanced machine
  // tree over the terms in input order (see machine_sum).
  if all_numeric && !has_bigfloat {
    let mut terms: Vec<Coeff> = Vec::new();
    for arg in &flat_args {
      if let Expr::Real(f) = arg {
        terms.push(Coeff::Real(*f));
      } else if let Some(c) = expr_to_coeff(arg) {
        terms.push(c);
      }
    }
    let sum = machine_sum(&terms);
    // Finite numbers that add up past the machine range, or lie past it
    // themselves (`10^400 + 1.5`), promote to an arbitrary-precision sum
    // rather than overflowing to `Infinity`.
    if !sum.is_finite()
      && flat_args
        .iter()
        .all(|a| !matches!(a, Expr::Real(f) if !f.is_finite()))
    {
      return Ok(with_machine_overflow_precision(bigfloat_plus(&flat_args)));
    }
    return Ok(Expr::Real(sum));
  }
  if all_numeric {
    let mut sum = 0.0;
    for arg in &flat_args {
      if let Some(n) = expr_to_num(arg) {
        sum += n;
      }
    }
    return Ok(Expr::Real(sum));
  }

  {
    // Separate numeric and symbolic terms. numeric_terms keeps every
    // numeric operand as f64 in input order (for the machine tree fold
    // when a Real is present); exact_sum keeps the exact rational sum
    // (used when NO Real is present, so 1 + 1/2 + x stays 3/2 + x).
    let mut symbolic_args: Vec<Expr> = Vec::new();
    let mut has_exact = false;
    let mut exact_sum = Coeff::Exact(0, 1);
    let mut numeric_terms: Vec<Coeff> = Vec::new();
    let mut has_real_term = false;

    for arg in &flat_args {
      if let Some(c) = expr_to_coeff(arg) {
        // Coeff::add promotes to BigInt on i128 overflow.
        exact_sum = exact_sum.add(&c);
        has_exact = true;
        numeric_terms.push(c);
      } else if let Expr::Real(f) = arg {
        numeric_terms.push(Coeff::Real(*f));
        has_real_term = true;
      } else {
        symbolic_args.push(arg.clone());
      }
    }

    // Detect any `Times[Real, I]` symbolic summand. When present, the
    // sum is in the machine-precision Complex form (`Complex[r, im]`)
    // and we keep a leading `0.` real coefficient when real_sum is 0
    // so the output reads `0. + r*I` rather than dropping the `0.`.
    // This covers both `0. + 0. I` and `0. + 1. I`.
    let is_inexact_imaginary = |e: &Expr| {
      matches!(
        e,
        Expr::FunctionCall { name, args }
          if name == "Times"
            && args.len() == 2
            && matches!(args[0], Expr::Real(_))
            && matches!(&args[1], Expr::Identifier(s) if s == "I")
      ) || matches!(
        e,
        Expr::BinaryOp {
          op: BinaryOperator::Times,
          left,
          right,
        } if matches!(left.as_ref(), Expr::Real(_))
          && matches!(right.as_ref(), Expr::Identifier(s) if s == "I")
      )
    };
    let has_inexact_zero_imag = symbolic_args.iter().any(is_inexact_imaginary);

    // Numeric contagion: a machine Real summand — or a machine imaginary
    // one, which is a Complex number in Wolfram — numericizes every summand
    // that is a number (`NumericQ`): `2. + Pi` → `5.14159…`,
    // `2. + Sqrt[2] I` → `2. + 1.41421…*I`, `1.5 I + Sqrt[2]` →
    // `1.41421… + 1.5*I`. A summand that is not a number keeps its exact
    // parts: `2. + Pi x` and `2. + (x-3)^2` stay as they are.
    // The numerified constants fold AFTER the literal terms, one at a
    // time in canonical order — Wolfram's machine fold never combines the
    // symbolic terms first (Plus[0.1, 0.2, Pi, -Pi] →
    // 0.2999999999999998, Plus[1.*10^16, Pi, -1.*10^16] → 3.14159…), and
    // it takes them as sorted: `E` before `2 Pi`, `-3 Pi` before `2 Pi`
    // (Plus[0.1, 2 Pi, E] → 9.101467135638632).
    let contagion = has_real_term || has_inexact_zero_imag;
    let mut numerified_tail: Vec<f64> = Vec::new();
    // The tail's terms whose machine values overflow, as numbers.
    let mut tail_beyond_range: Vec<Expr> = Vec::new();
    if contagion {
      // Complex numbers keep their places; an insertion sort, as the term
      // order is not strictly transitive on every input, which a library
      // sort may reject.
      let slots = numeric_constant_slots(&symbolic_args);
      for i in 1..slots.len() {
        let mut j = i;
        while j > 0
          && compare_plus_terms(
            &symbolic_args[slots[j - 1]],
            &symbolic_args[slots[j]],
          ) == std::cmp::Ordering::Greater
        {
          symbolic_args.swap(slots[j - 1], slots[j]);
          j -= 1;
        }
      }
      let mut remaining_symbolic: Vec<Expr> = Vec::new();
      for arg in symbolic_args.drain(..) {
        if let Some(f) = try_eval_to_f64(&arg) {
          // Whole term reduces to a Real (e.g. Pi, E, Sqrt[2]).
          if f.is_infinite() {
            tail_beyond_range.push(match &arg {
              Expr::BigFloat(..) | Expr::Real(_) => arg,
              _ => super::numerical::n_eval_beyond_machine_range(&arg)
                .unwrap_or(Expr::Real(f)),
            });
          }
          numerified_tail.push(f);
        } else if !is_inexact_imaginary(&arg)
          && crate::functions::predicate_ast::is_numeric_q(&arg)
          && let Ok(n_val) = n_eval(&arg)
        {
          // A complex value (`E^I` → `0.54… + 0.84…*I`) splits into its
          // real part, which joins the machine fold, and its imaginary term.
          match try_extract_complex_float(&n_val) {
            Some((re, im)) => {
              if re != 0.0 {
                numerified_tail.push(re);
              }
              remaining_symbolic.push(times2(Expr::Real(im), id_expr("I")));
            }
            // A call that gives no number (`Sin[1, 2]`) stays exact.
            _ => remaining_symbolic.push(match n_val {
              Expr::BigFloat(..) => n_val,
              _ => arg,
            }),
          }
        } else {
          remaining_symbolic.push(arg);
        }
      }
      symbolic_args = remaining_symbolic;
    }

    // Without a machine number, arbitrary-precision summands combine with
    // the exact ones under precision tracking, wherever they stand:
    // `x + 1.5`30 + 2.5`20` → `4.`20.2 + x`, `x + 1.5`30 + 1` → `2.5`30.2 + x`.
    let mut bigfloat_total: Option<Expr> = None;
    if !contagion
      && symbolic_args
        .iter()
        .any(|a| matches!(a, Expr::BigFloat(..)))
    {
      let mut parts: Vec<Expr> = Vec::new();
      if has_exact && !exact_sum.is_zero() {
        parts.push(exact_sum.to_expr());
      }
      symbolic_args.retain(|a| {
        let is_bigfloat = matches!(a, Expr::BigFloat(..));
        if is_bigfloat {
          parts.push(a.clone());
        }
        !is_bigfloat
      });
      // A lone arbitrary-precision number is already a sum: re-adding it
      // would round its digits to its precision afresh.
      bigfloat_total = Some(match parts.as_slice() {
        [single @ Expr::BigFloat(..)] => single.clone(),
        _ => bigfloat_plus(&parts),
      });
    }

    // Build final args: numeric sum first (if non-zero), then symbolic terms sorted
    let mut final_args: Vec<Expr> = Vec::new();

    // With any machine Real present, fold to f64 in Wolfram's order: the
    // literal numeric terms (exact and real alike, each converted to f64
    // individually) combine as the balanced machine tree, then the
    // numerified constants fold one at a time.
    if contagion {
      let mut total = machine_sum(&numeric_terms);
      for f in &numerified_tail {
        total += f;
      }
      // A machine zero stays as the numeric term of a symbolic sum, as in
      // Wolfram (`x + 0.` → `0. + x`); only a sum whose sole inexact part
      // is an imaginary term has no real part to keep.
      let has_real_part =
        has_real_term || has_exact || !numerified_tail.is_empty();
      let numbers = || {
        flat_args
          .iter()
          .filter(|a| matches!(a, Expr::Real(_)) || expr_to_coeff(a).is_some())
          .cloned()
          .chain(
            numerified_tail
              .iter()
              .filter(|f| !f.is_infinite())
              .map(|f| Expr::Real(*f)),
          )
          .chain(tail_beyond_range.iter().cloned())
          .collect::<Vec<_>>()
      };
      if !total.is_finite()
        && numbers()
          .iter()
          .all(|a| !matches!(a, Expr::Real(f) if !f.is_finite()))
      {
        // As in the all-numeric fold: finite numbers whose sum lies past
        // the machine range.
        let sum = bigfloat_plus(&at_machine_precision(&numbers()));
        final_args.push(with_machine_overflow_precision(match sum {
          Expr::BigFloat(..) => sum,
          // Only exact numbers beside a machine imaginary part.
          exact => super::numerical::n_eval_beyond_machine_range(&exact)
            .unwrap_or(exact),
        }));
      } else if total != 0.0 || has_real_part {
        final_args.push(Expr::Real(total));
      }
    } else if let Some(total) = bigfloat_total {
      final_args.push(total);
    } else if has_exact && !exact_sum.is_zero() {
      final_args.push(exact_sum.to_expr());
    }

    // wolframscript's canonical Plus order treats a pure-imaginary numeric
    // term as a number, sorting it ahead of the symbolic terms — e.g.
    // `x + 3*I` → `3*I + x`, `a + b + 3*I` → `3*I + a + b`. Woxi keeps the
    // imaginary term in its native `k*I` form (so the renderer stays happy)
    // but reorders it to the front. Only when there is no real numeric
    // prefix: with a nonzero real part wolframscript folds both into a single
    // Complex atom `(re + im*I)`, which Woxi cannot represent inside a Plus.
    let hoist_imaginary = !has_real_term
      && exact_sum.is_zero()
      && !flat_args.iter().any(|a| matches!(a, Expr::BigFloat(_, _)));

    // When the sum has a machine Real component, promote the
    // integer/rational coefficient of any imaginary symbolic term to a
    // Real. Wolfram's `1. + 2 I` evaluates to `Complex[1., 2.]`, not
    // `Plus[1., Times[2, I]]`; the closest we can get without a Complex
    // node is `Plus[1., Times[2., I]]`. An arbitrary-precision real part
    // keeps an exact imaginary one: `1.5`30 + 2 I` is `1.5`30 + 2*I`.
    let needs_complex_promotion =
      has_real_term && symbolic_args.iter().any(is_integer_times_i);
    let symbolic_args = if needs_complex_promotion {
      symbolic_args
        .into_iter()
        .map(promote_integer_times_i_to_real)
        .collect()
    } else {
      symbolic_args
    };

    // Collect like terms: group symbolic terms by their base expression
    // e.g. E + E → 2*E, 3*x + 2*x → 5*x
    let collected =
      collect_like_terms(&combine_bigfloat_coefficients(symbolic_args));
    let collected = combine_complex_coefficients(collected)?;

    // Sort symbolic terms: polynomial-like terms first, then transcendental functions
    // This gives Mathematica-like ordering where x^2 comes before Sin[x].
    // For alphabetical comparison, strip the leading "-" from negated terms
    // so that -x sorts next to x rather than before everything.
    let mut sorted_symbolic = collected;
    // `compare_plus_terms` is, in rare cases involving deeply nested mixed-
    // priority expressions, not strictly transitive — Rust's sort then panics
    // with "comparison function does not correctly implement a total order".
    // Catch the panic and fall back to a stable string-based sort instead, so
    // these inputs simply lose the fine-grained Wolfram-flavored ordering
    // rather than aborting the program.
    //
    // Both sorts permute indices, not the terms themselves: a panicking sort
    // leaves `sorted_symbolic` untouched without a defensive deep copy, and
    // the string keys of the fallback are only rendered when it is needed.
    // Each costs time proportional to the size of the whole subtree, and
    // every level of a nested sum re-evaluates its terms, so paying them
    // unconditionally made re-evaluating a sum quadratic in its depth.
    let mut order: Vec<usize> = (0..sorted_symbolic.len()).collect();
    // Sorting a huge sum can take seconds, so the comparisons are
    // resource-limit checkpoints: once a limit runs out the rest of the
    // sort is skipped and the evaluation unwinds.
    let limit_reached = std::cell::Cell::new(false);
    let prev_hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(|_| {}));
    // `a[[i, j]]` orders as the call `Part[a, i, j]`, as in `Sort` and
    // `Times` (`y + 3*x[[1]] + 2*x[[2]] + x[[10]] + x[[1,1]]`); the terms
    // holding one are sorted by that spelling, converted once up front.
    let part_keys: Option<Vec<Expr>> = sorted_symbolic
      .iter()
      .any(term_has_top_level_part)
      .then(|| {
        sorted_symbolic
          .iter()
          .map(top_level_parts_as_calls)
          .collect()
      });
    let sort_terms: &[Expr] = part_keys.as_deref().unwrap_or(&sorted_symbolic);
    let sort_result =
      std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        with_plus_term_factor_memo(sort_terms, || {
          order.sort_by(|&i, &j| {
            if limit_reached.get() || crate::evaluator::check_limits().is_err()
            {
              limit_reached.set(true);
              return std::cmp::Ordering::Equal;
            }
            compare_plus_terms(&sort_terms[i], &sort_terms[j])
          });
        });
      }));
    std::panic::set_hook(prev_hook);
    if limit_reached.get() {
      return Err(InterpreterError::Abort);
    }
    if sort_result.is_err() {
      order = (0..sorted_symbolic.len()).collect();
      order.sort_by_cached_key(|&i| term_sort_key(&sorted_symbolic[i]));
    }
    let mut slots: Vec<Option<Expr>> =
      sorted_symbolic.into_iter().map(Some).collect();
    sorted_symbolic = order
      .into_iter()
      .map(|i| slots[i].take().expect("sort order is a permutation"))
      .collect();

    // Hoist a pure-imaginary numeric term to the front so it sorts like the
    // number it is (`x + 3*I` → `3*I + x`). See `hoist_imaginary` above.
    if hoist_imaginary
      && let Some(idx) = sorted_symbolic.iter().position(|t| {
        let (c, base) = decompose_term(t);
        matches!(&base, Expr::Identifier(s) if s == "I")
          && !matches!(c, Coeff::Real(_))
      })
      && idx != 0
    {
      let term = sorted_symbolic.remove(idx);
      sorted_symbolic.insert(0, term);
    }

    // Underflow[] floats ahead of the numeric coefficient too — Wolfram
    // prints `1 - Underflow[]` as `Underflow[] + 1`. Splice any Underflow[]
    // term out of the symbolic list and prepend it to final_args before
    // the numeric coefficient lands.
    if let Some(idx) = sorted_symbolic.iter().position(is_underflow_term) {
      let term = sorted_symbolic.remove(idx);
      final_args.insert(0, term);
    }

    final_args.extend(sorted_symbolic);

    if final_args.is_empty() {
      Ok(Expr::Integer(0))
    } else if final_args.len() == 1 {
      Ok(final_args.remove(0))
    } else {
      Ok(plus(final_args))
    }
  }
}

/// Recognize an exact-coefficient imaginary term that should be promoted
/// to Real form when combined with an inexact value via Plus.
/// Matches `I`, `Times[Integer|Rational, I]` (FunctionCall or BinaryOp),
/// `Complex[Integer|Rational, Integer|Rational]`.
fn is_integer_times_i(e: &Expr) -> bool {
  let exact_numeric = |x: &Expr| -> bool {
    match x {
      Expr::Integer(_) | Expr::BigInteger(_) => true,
      Expr::FunctionCall { name: n, args: r }
        if n == "Rational" && r.len() == 2 =>
      {
        true
      }
      _ => false,
    }
  };
  match e {
    Expr::Identifier(s) if s == "I" => true,
    Expr::FunctionCall { name, args } if name == "Times" => {
      let mut has_i = false;
      for a in args {
        match a {
          Expr::Identifier(s) if s == "I" => has_i = true,
          Expr::Integer(_) | Expr::BigInteger(_) => {}
          Expr::FunctionCall { name: n, args: r }
            if n == "Rational" && r.len() == 2 => {}
          _ => return false,
        }
      }
      has_i
    }
    Expr::BinaryOp {
      op: BinaryOperator::Times,
      left,
      right,
    } => {
      let is_i = |x: &Expr| matches!(x, Expr::Identifier(s) if s == "I");
      (is_i(left) && exact_numeric(right))
        || (is_i(right) && exact_numeric(left))
    }
    Expr::FunctionCall { name, args }
      if name == "Complex" && args.len() == 2 =>
    {
      exact_numeric(&args[0]) && exact_numeric(&args[1])
    }
    Expr::UnaryOp {
      op: UnaryOperator::Minus,
      operand,
    } => is_integer_times_i(operand),
    _ => false,
  }
}

/// Convert exact (Integer/Rational) coefficients in a `Times[…, I]` or
/// `Complex[a, b]` term to Real. Used when combining with an inexact
/// Real/BigFloat in Plus.
fn promote_integer_times_i_to_real(e: Expr) -> Expr {
  let to_real = |x: &Expr| -> Option<Expr> {
    match x {
      Expr::Integer(n) => Some(Expr::Real(*n as f64)),
      Expr::BigInteger(n) => {
        use num_traits::ToPrimitive;
        Some(Expr::Real(n.to_f64().unwrap_or(f64::INFINITY)))
      }
      Expr::FunctionCall { name: n, args: r }
        if n == "Rational" && r.len() == 2 =>
      {
        if let (Expr::Integer(num), Expr::Integer(den)) = (&r[0], &r[1]) {
          Some(Expr::Real(*num as f64 / *den as f64))
        } else {
          None
        }
      }
      _ => None,
    }
  };
  if matches!(&e, Expr::Identifier(s) if s == "I") {
    return times(vec![Expr::Real(1.0), id_expr("I")]);
  }
  if let Expr::FunctionCall { name, args } = &e
    && name == "Times"
  {
    let mut new_args: Vec<Expr> = Vec::with_capacity(args.len());
    for a in args {
      if let Some(r) = to_real(a) {
        new_args.push(r);
      } else {
        new_args.push(a.clone());
      }
    }
    return times(new_args);
  }
  if let Expr::BinaryOp {
    op: BinaryOperator::Times,
    left,
    right,
  } = &e
  {
    let left_new = to_real(left).unwrap_or((**left).clone());
    let right_new = to_real(right).unwrap_or((**right).clone());
    return times(vec![left_new, right_new]);
  }
  // Complex[a, b] → Times[Real(b), I] is an oversimplification when a != 0;
  // for the simple `Complex[0, n]` case we expand to `Times[Real(n), I]`,
  // and for general Complex we replace the components with their Real
  // equivalents so downstream code can fold them with the leading Real.
  if let Expr::FunctionCall { name, args } = &e
    && name == "Complex"
    && args.len() == 2
  {
    let to_real = |x: &Expr| -> Expr {
      match x {
        Expr::Integer(n) => Expr::Real(*n as f64),
        Expr::BigInteger(n) => {
          use num_traits::ToPrimitive;
          Expr::Real(n.to_f64().unwrap_or(f64::INFINITY))
        }
        Expr::FunctionCall { name: n, args: r }
          if n == "Rational" && r.len() == 2 =>
        {
          if let (Expr::Integer(num), Expr::Integer(den)) = (&r[0], &r[1]) {
            Expr::Real(*num as f64 / *den as f64)
          } else {
            x.clone()
          }
        }
        _ => x.clone(),
      }
    };
    let re = to_real(&args[0]);
    let im = to_real(&args[1]);
    let zero_re = matches!(&re, Expr::Real(f) if *f == 0.0)
      || matches!(&re, Expr::Integer(0));
    if zero_re {
      return times(vec![im, id_expr("I")]);
    }
    return plus(vec![re, times(vec![im, id_expr("I")])]);
  }
  // `-I` (and `-(k I)`) is stored as a unary minus: promote the operand and
  // fold the sign into its Real coefficient, so 2.5 - I reads 2.5 - 1.*I.
  if let Expr::UnaryOp {
    op: UnaryOperator::Minus,
    operand,
  } = &e
    && let promoted = promote_integer_times_i_to_real((**operand).clone())
    && let Expr::FunctionCall { name, args } = &promoted
    && name == "Times"
    && let [Expr::Real(c), rest @ ..] = args.as_slice()
  {
    let mut negated = vec![Expr::Real(-c)];
    negated.extend(rest.iter().cloned());
    return times(negated);
  }
  e
}

/// Coefficient: either exact rational (i128 or BigInt) or approximate real
#[derive(Clone)]
pub enum Coeff {
  Exact(i128, i128),        // (numer, denom)
  BigExact(BigInt, BigInt), // (numer, denom)
  Real(f64),
}

impl Coeff {
  pub(super) fn is_zero(&self) -> bool {
    match self {
      Self::Exact(n, _) => *n == 0,
      Self::BigExact(n, _) => n.sign() == Sign::NoSign,
      Self::Real(f) => *f == 0.0,
    }
  }
  pub(super) fn is_one(&self) -> bool {
    match self {
      Self::Exact(n, d) => *n == 1 && *d == 1,
      Self::BigExact(n, d) => {
        use num_traits::One;
        n.is_one() && d.is_one()
      }
      Self::Real(f) => *f == 1.0,
    }
  }
  fn is_negative(&self) -> bool {
    match self {
      Self::Exact(n, d) => (*n < 0) != (*d < 0),
      Self::BigExact(n, d) => {
        (n.sign() == Sign::Minus) != (d.sign() == Sign::Minus)
      }
      Self::Real(f) => *f < 0.0,
    }
  }
  fn to_f64(&self) -> f64 {
    match self {
      Self::Exact(n, d) => *n as f64 / *d as f64,
      Self::BigExact(n, d) => {
        use num_traits::ToPrimitive;
        n.to_f64().unwrap_or(f64::INFINITY) / d.to_f64().unwrap_or(1.0)
      }
      Self::Real(f) => *f,
    }
  }
  fn to_big(n: i128, d: i128) -> (BigInt, BigInt) {
    (BigInt::from(n), BigInt::from(d))
  }
  fn add(&self, other: &Self) -> Self {
    match (self, other) {
      (Self::Exact(n1, d1), Self::Exact(n2, d2)) => {
        // Try i128 first; on overflow, promote to BigInt
        if let (Some(a), Some(b), Some(c)) = (
          n1.checked_mul(*d2),
          n2.checked_mul(*d1),
          d1.checked_mul(*d2),
        ) && let Some(sn) = a.checked_add(b)
        {
          let (sn, sd) = rat_reduce(sn, c);
          return Self::Exact(sn, sd);
        }
        // Overflow: promote to BigInt
        let (n1, d1) = Self::to_big(*n1, *d1);
        let (n2, d2) = Self::to_big(*n2, *d2);
        let (mut sn, mut sd) = (&n1 * &d2 + &n2 * &d1, d1 * d2);
        (sn, sd) = rat_reduce_bigint(&sn, &sd);
        Self::BigExact(sn, sd)
      }
      (Self::BigExact(n1, d1), Self::BigExact(n2, d2)) => {
        let (mut sn, mut sd) = (n1 * d2 + n2 * d1, d1 * d2);
        (sn, sd) = rat_reduce_bigint(&sn, &sd);
        Self::BigExact(sn, sd)
      }
      (Self::Exact(n, d), Self::BigExact(..))
      | (Self::BigExact(..), Self::Exact(n, d)) => {
        let big_self;
        let big_other;
        if let Self::BigExact(bn, bd) = self {
          big_self = Self::BigExact(bn.clone(), bd.clone());
          big_other = Self::BigExact(BigInt::from(*n), BigInt::from(*d));
        } else {
          let (bn, bd) = Self::to_big(*n, *d);
          big_self = Self::BigExact(bn, bd);
          big_other = other.clone();
        }
        big_self.add(&big_other)
      }
      _ => Self::Real(self.to_f64() + other.to_f64()),
    }
  }
  pub(super) fn mul(&self, other: &Self) -> Self {
    match (self, other) {
      (Self::Exact(n1, d1), Self::Exact(n2, d2)) => {
        if let (Some(sn), Some(sd)) = (n1.checked_mul(*n2), d1.checked_mul(*d2))
        {
          let (sn, sd) = rat_reduce(sn, sd);
          return Self::Exact(sn, sd);
        }
        let (n1, d1) = Self::to_big(*n1, *d1);
        let (n2, d2) = Self::to_big(*n2, *d2);
        let (mut sn, mut sd) = (&n1 * &n2, d1 * d2);
        (sn, sd) = rat_reduce_bigint(&sn, &sd);
        Self::BigExact(sn, sd)
      }
      (Self::BigExact(n1, d1), Self::BigExact(n2, d2)) => {
        let (mut sn, mut sd) = (n1 * n2, d1 * d2);
        (sn, sd) = rat_reduce_bigint(&sn, &sd);
        Self::BigExact(sn, sd)
      }
      (Self::Exact(n, d), Self::BigExact(..))
      | (Self::BigExact(..), Self::Exact(n, d)) => {
        let big_self;
        let big_other;
        if let Self::BigExact(bn, bd) = self {
          big_self = Self::BigExact(bn.clone(), bd.clone());
          big_other = Self::BigExact(BigInt::from(*n), BigInt::from(*d));
        } else {
          let (bn, bd) = Self::to_big(*n, *d);
          big_self = Self::BigExact(bn, bd);
          big_other = other.clone();
        }
        big_self.mul(&big_other)
      }
      _ => Self::Real(self.to_f64() * other.to_f64()),
    }
  }
  pub(super) fn negate(&self) -> Self {
    match self {
      Self::Exact(n, d) => Self::Exact(-n, *d),
      Self::BigExact(n, d) => Self::BigExact(-n, d.clone()),
      Self::Real(f) => Self::Real(-f),
    }
  }
  pub(super) fn to_expr(&self) -> Expr {
    match self {
      Self::Exact(n, d) => make_rational(*n, *d),
      Self::BigExact(n, d) => {
        use num_traits::{One, ToPrimitive};
        if d.is_one() {
          bigint_to_expr(n.clone())
        } else if let (Some(ni), Some(di)) = (n.to_i128(), d.to_i128()) {
          make_rational(ni, di)
        } else {
          call(
            "Rational",
            vec![bigint_to_expr(n.clone()), bigint_to_expr(d.clone())],
          )
        }
      }
      Self::Real(f) => Expr::Real(*f),
    }
  }
}

/// Extract an exact `Coeff` (BigInt-aware) from a numeric expression:
/// `Integer`, `BigInteger`, or `Rational[…]` whose parts are Integer or
/// BigInteger. Unlike `expr_to_rational` (which is limited to i128) this
/// preserves rationals whose numerator/denominator exceed i128, so Plus and
/// friends can combine them instead of leaving them as symbolic summands.
pub(super) fn expr_to_coeff(arg: &Expr) -> Option<Coeff> {
  match arg {
    Expr::Integer(n) => Some(Coeff::Exact(*n, 1)),
    Expr::BigInteger(n) => Some(Coeff::BigExact(n.clone(), BigInt::from(1))),
    Expr::FunctionCall { name, args }
      if name == "Rational" && args.len() == 2 =>
    {
      if let (Expr::Integer(n), Expr::Integer(d)) = (&args[0], &args[1]) {
        Some(Coeff::Exact(*n, *d))
      } else {
        let n = expr_to_bigint(&args[0])?;
        let d = expr_to_bigint(&args[1])?;
        Some(Coeff::BigExact(n, d))
      }
    }
    _ => None,
  }
}

/// Decompose a term into (coefficient, base_expression).
/// E.g. `3*x` → (Exact(3,1), x), `x` → (Exact(1,1), x), `-x` → (Exact(-1,1), x),
/// `1.5*x` → (Real(1.5), x), `Rational[3,4]*x` → (Exact(3,4), x).
fn decompose_term(e: &Expr) -> (Coeff, Expr) {
  let (coeff, base) = decompose_term_ref(e);
  (coeff, term_base_expr(base))
}

/// `decompose_term` without building the base: it is returned as the factors
/// it is the product of, borrowed from `e` — a single expression, or the
/// arguments of a `Times` after its numeric coefficient. Ordering a sum calls
/// this for every comparison, and cloning the base each time dominated it.
fn decompose_term_ref(e: &Expr) -> (Coeff, &[Expr]) {
  match e {
    Expr::FunctionCall { name, args } if name == "Times" && args.len() >= 2 => {
      if let Some(outer) = leading_coeff(&args[0]) {
        return decompose_factor_tail(&outer, &args[1..]);
      }
    }
    Expr::BinaryOp {
      op: BinaryOperator::Times,
      left,
      right,
    } => {
      if let Some(outer) = leading_coeff(left) {
        let (inner, base) = decompose_term_ref(right);
        return (outer.mul(&inner), base);
      }
    }
    Expr::BinaryOp {
      op: BinaryOperator::Divide,
      left,
      right,
    } => {
      // expr / integer → coefficient 1/d, recursively decompose expr
      if let Some((n, d)) = expr_to_rational(right)
        && n != 0
      {
        let (inner, base) = decompose_term_ref(left);
        // Multiply inner coefficient by (d/n) since we're dividing by (n/d)
        return (inner.mul(&Coeff::Exact(d, n)), base);
      }
    }
    Expr::UnaryOp {
      op: UnaryOperator::Minus,
      operand,
    } => {
      let (c, base) = decompose_term_ref(operand);
      return (c.negate(), base);
    }
    _ => {}
  }
  (Coeff::Exact(1, 1), std::slice::from_ref(e))
}

/// The remaining factors `rest` of a product whose numeric coefficient so
/// far is `outer`.
fn decompose_factor_tail<'a>(
  outer: &Coeff,
  rest: &'a [Expr],
) -> (Coeff, &'a [Expr]) {
  let (inner, base) = if rest.len() == 1 {
    decompose_term_ref(&rest[0])
  } else if let Some(c) = leading_coeff(&rest[0]) {
    decompose_factor_tail(&c, &rest[1..])
  } else {
    (Coeff::Exact(1, 1), rest)
  };
  (outer.mul(&inner), base)
}

/// A numeric factor `decompose_term` splits off as a coefficient.
fn leading_coeff(e: &Expr) -> Option<Coeff> {
  if let Some((n, d)) = expr_to_rational(e) {
    return Some(Coeff::Exact(n, d));
  }
  match e {
    Expr::Real(f) => Some(Coeff::Real(*f)),
    // Including a rational past i128 (`(1671628867869824893*Sqrt[3])/
    // 30573401263885152387530371538553652802`), so like terms over it
    // still combine.
    _ => expr_to_coeff(e),
  }
}

/// The base `decompose_term_ref` returns as an expression.
fn term_base_expr(base: &[Expr]) -> Expr {
  match base {
    [single] => single.clone(),
    factors => times(factors.to_vec()),
  }
}

/// Collect like terms: group symbolic terms by their base expression
/// and sum their coefficients. E.g. [E, E] → [2*E], [3*x, 2*x] → [5*x].
/// Combines the terms `c base` with an arbitrary-precision coefficient `c`
/// that share their `base`, summing the coefficients with
/// [`bigfloat_plus`]'s precision tracking: `1.5`30 I + 1.5`30 I` →
/// `3.`30 I`. `Coeff` has no arbitrary-precision variant, so
/// `collect_like_terms` would otherwise read `1.5`30 I` as an opaque base
/// and double it to `2*1.5`30*I`.
fn combine_bigfloat_coefficients(terms: Vec<Expr>) -> Vec<Expr> {
  let split_bigfloat = |term: &Expr| -> Option<(Expr, Expr)> {
    match term {
      Expr::FunctionCall { name, args }
        if name == "Times"
          && args.len() >= 2
          && matches!(args[0], Expr::BigFloat(..)) =>
      {
        let base = if args.len() == 2 {
          args[1].clone()
        } else {
          times(args[1..].to_vec())
        };
        Some((args[0].clone(), base))
      }
      _ => None,
    }
  };
  // Bases that carry an arbitrary-precision coefficient somewhere; an exact
  // coefficient of the same base joins that sum (`2 I - 2.`30 I`).
  let bigfloat_bases: Vec<String> = terms
    .iter()
    .filter_map(|t| split_bigfloat(t).map(|(_, base)| expr_to_string(&base)))
    .collect();
  if bigfloat_bases.is_empty() {
    return terms;
  }
  let split = |term: &Expr| -> Option<(Expr, Expr)> {
    if let Some(parts) = split_bigfloat(term) {
      return Some(parts);
    }
    let (coeff, base) = decompose_term(term);
    (!matches!(coeff, Coeff::Real(_))
      && bigfloat_bases.contains(&expr_to_string(&base)))
    .then(|| (coeff.to_expr(), base))
  };
  // Per base: its key, the base, the coefficients and the first term.
  let mut groups: Vec<(String, Expr, Vec<Expr>, Expr)> = Vec::new();
  let mut slots: Vec<Result<usize, Expr>> = Vec::new();
  for term in terms {
    match split(&term) {
      Some((coeff, base)) => {
        let key = expr_to_string(&base);
        let idx = if let Some(idx) = groups.iter().position(|(k, ..)| *k == key)
        {
          idx
        } else {
          groups.push((key, base, Vec::new(), term.clone()));
          slots.push(Ok(groups.len() - 1));
          groups.len() - 1
        };
        groups[idx].2.push(coeff);
      }
      None => slots.push(Err(term)),
    }
  }
  slots
    .into_iter()
    .map(|slot| match slot {
      Err(term) => term,
      Ok(idx) => {
        let (_, base, coeffs, first) = &groups[idx];
        if coeffs.len() == 1 {
          return first.clone();
        }
        let coeff = bigfloat_plus(coeffs);
        let mut factors = vec![coeff];
        match base {
          Expr::FunctionCall { name, args } if name == "Times" => {
            factors.extend(args.iter().cloned());
          }
          _ => factors.push(base.clone()),
        }
        times(factors)
      }
    })
    .collect()
}

/// Like terms whose coefficients are complex numbers combine into one term
/// with the complex sum as its coefficient, as in wolframscript:
/// `x + I x` is `(1 + I) x` and `1/Sqrt[2] - I/Sqrt[2]` is `(1 - I)/Sqrt[2]`.
/// `collect_like_terms` keeps `I` with the base, so it never sees these.
fn combine_complex_coefficients(
  terms: Vec<Expr>,
) -> Result<Vec<Expr>, InterpreterError> {
  let is_number = |f: &Expr| {
    matches!(f, Expr::Integer(_) | Expr::BigInteger(_) | Expr::Real(_))
      || matches!(f, Expr::FunctionCall { name, args } if name == "Rational" && args.len() == 2)
      || crate::functions::predicate_ast::is_complex_number(f)
  };
  let is_complex = |f: &Expr| {
    crate::functions::predicate_ast::is_complex_number(f)
      && !matches!(f, Expr::Integer(_) | Expr::Real(_))
      && !matches!(f, Expr::FunctionCall { name, .. } if name == "Rational")
  };
  // (coefficient factors, the rest)
  let split = |t: &Expr| -> (Vec<Expr>, Vec<Expr>) {
    match t {
      Expr::FunctionCall { name, args } if name == "Times" => {
        let (numbers, rest): (Vec<Expr>, Vec<Expr>) =
          args.iter().cloned().partition(|f| is_number(f));
        (numbers, rest)
      }
      _ => (Vec::new(), vec![t.clone()]),
    }
  };
  let parts: Vec<(Vec<Expr>, Vec<Expr>)> = terms.iter().map(split).collect();
  if !parts.iter().any(|(c, _)| c.iter().any(is_complex)) {
    return Ok(terms);
  }
  // Group by the rest; keep the first position of each group.
  let mut groups: Vec<(String, Vec<Expr>, Vec<usize>)> = Vec::new();
  for (i, (_, rest)) in parts.iter().enumerate() {
    if rest.is_empty() {
      groups.push((String::new(), Vec::new(), vec![i]));
      continue;
    }
    let key = rest
      .iter()
      .map(expr_to_string)
      .collect::<Vec<_>>()
      .join("\u{1}");
    match groups.iter_mut().find(|g| !g.0.is_empty() && g.0 == key) {
      Some(g) => g.2.push(i),
      None => groups.push((key, rest.clone(), vec![i])),
    }
  }
  let mut out = Vec::with_capacity(terms.len());
  for (_, rest, members) in groups {
    let any_complex =
      members.iter().any(|&i| parts[i].0.iter().any(is_complex));
    if members.len() < 2 || !any_complex {
      out.extend(members.iter().map(|&i| terms[i].clone()));
      continue;
    }
    let coefficients: Vec<Expr> = members
      .iter()
      .map(|&i| match parts[i].0.as_slice() {
        [] => Ok(Expr::Integer(1)),
        [one] => Ok(one.clone()),
        many => times_ast(many),
      })
      .collect::<Result<_, _>>()?;
    let sum = plus_ast(&coefficients)?;
    if matches!(sum, Expr::Integer(0)) {
      continue;
    }
    let mut factors = vec![sum];
    factors.extend(rest);
    out.push(times_ast(&factors)?);
  }
  Ok(out)
}

fn collect_like_terms(terms: &[Expr]) -> Vec<Expr> {
  use std::collections::{BTreeMap, HashMap};

  // Group by base → sum of coefficients. Also track the original expression
  // and count for groups with a single term.
  let mut groups: Vec<(Expr, Coeff, Option<Expr>, usize)> = Vec::new();
  let mut add_term =
    |group: Option<usize>, c: Coeff, base: &[Expr], term: &Expr| {
      if let Some(idx) = group {
        let entry = &mut groups[idx];
        entry.1 = entry.1.add(&c);
        entry.2 = None; // Multiple terms combined, can't preserve original
        entry.3 += 1;
        idx
      } else {
        groups.push((term_base_expr(base), c, Some(term.clone()), 1));
        groups.len() - 1
      }
    };
  let decomposed: Vec<(Coeff, &[Expr])> =
    terms.iter().map(decompose_term_ref).collect();
  if decomposed
    .iter()
    .all(|(_, base)| product_factors(base).iter().all(prints_injectively))
    && !crate::evaluator::contexts::contexts_active()
  {
    // Bases that print alike only when they are structurally equal group
    // without being printed: on a large sum, printing every base was most of
    // the cost of adding it up.
    let mut index: HashMap<u64, Vec<(usize, &[Expr])>> = HashMap::new();
    for (term, (c, base)) in terms.iter().zip(decomposed) {
      let factors = product_factors(base);
      let bucket = index.entry(factors_hash(factors)).or_default();
      let found = bucket
        .iter()
        .find(|(_, other)| factors_equal(other, factors))
        .map(|(idx, _)| *idx);
      let idx = add_term(found, c, base, term);
      if found.is_none() {
        bucket.push((idx, factors));
      }
    }
  } else if decomposed
    .iter()
    .all(|(_, base)| product_factors(base).iter().all(is_canonical_tree))
    && !crate::evaluator::contexts::contexts_active()
  {
    // Evaluated bases built only from calls and exact atoms print alike
    // exactly when they are structurally equal too, so they group by a
    // structural hash: printing every base of a large sum at every level
    // of a nested one cost far more than adding it up.
    let mut index: HashMap<u64, Vec<(usize, &[Expr])>> = HashMap::new();
    for (term, (c, base)) in terms.iter().zip(decomposed) {
      let factors = product_factors(base);
      let bucket = index.entry(tree_factors_hash(factors)).or_default();
      let found = bucket
        .iter()
        .find(|(_, other)| tree_factors_equal(other, factors))
        .map(|(idx, _)| *idx);
      let idx = add_term(found, c, base, term);
      if found.is_none() {
        bucket.push((idx, factors));
      }
    }
  } else {
    // Group by string representation of base
    let mut index: BTreeMap<String, usize> = BTreeMap::new();
    // A term with a data factor is keyed apart from every term without
    // one, so when it is the only such term of the sum (`c - f[t]`, `f` an
    // InterpolatingFunction) it has nothing to be grouped with and its
    // table is not even hashed.
    let holds_data: Vec<bool> = decomposed
      .iter()
      .map(|(_, base)| product_factors(base).iter().any(is_data_factor))
      .collect();
    let data_terms = holds_data.iter().filter(|d| **d).count();
    for ((term, (c, base)), holds_data) in
      terms.iter().zip(decomposed).zip(holds_data)
    {
      let factors = product_factors(base);
      let key = if !holds_data {
        expr_to_string(&term_base_expr(base))
      } else if data_terms == 1 {
        "\u{F8FF}".to_string()
      } else {
        // A factor carrying a large table (an InterpolatingFunction's
        // data, say) is keyed by its structure: printing it for every
        // term was most of the cost of the sum.
        factors
          .iter()
          .map(|f| match data_factor_hash(f) {
            Some(h) => format!("\u{F8FF}{h:x}"),
            None => expr_to_string(f),
          })
          .collect::<Vec<_>>()
          .join("\u{1}")
      };
      let found = index.get(&key).copied();
      let idx = add_term(found, c, base, term);
      index.insert(key, idx);
    }
  }

  let mut result = Vec::new();
  let mut renormalized = false;
  for (base, c, original, count) in groups {
    if c.is_zero() {
      // Preserve `Real(0.0) * I` as the imaginary marker of an inexact
      // Complex form. Wolfram's `1. + 0. I` evaluates to `Complex[1., 0.]`
      // displayed as `1. + 0.*I`; without keeping the `0.*I` here, the
      // imaginary component would silently disappear after Plus flattening
      // of the BinaryOp::Plus form produced by `times_ast` for `0. I`. A
      // sum of machine Complex numbers is one too, so this holds when
      // machine coefficients cancel (`2. I - 2. I` → `0. + 0.*I`); exact
      // ones (`I + (-I)`) still collapse to 0.
      if matches!(&c, Coeff::Real(_))
        && matches!(&base, Expr::Identifier(s) if s == "I")
      {
        result.push(times(vec![c.to_expr(), base]));
      }
      continue;
    }
    // If only one term contributed and wasn't combined, AND the coefficient is the same
    // as what decompose_term extracted (meaning no simplification happened), preserve original form.
    // This avoids changing e.g. BinaryOp::Divide(x, 2) to Times[Rational[1,2], x] which
    // would affect sorting and display.
    // But if coefficient is 1 and base differs from original (e.g. Times[1, I] → I),
    // we should still simplify.
    if count == 1
      && !c.is_one()
      && let Some(orig) = original
    {
      result.push(orig);
      continue;
    }
    // `Coeff::Real(1.0)` is the inexact one — keep it as `1.*base` (just
    // like `times_ast` preserves `1.*x` for the same precision-tracking
    // reason). Without this, `0. + 1. I` would collapse to `I` instead
    // of `Complex[0., 1.]` ≡ `0. + 1.*I`.
    if matches!(&c, Coeff::Real(_)) && c.is_one() {
      result.push(times(vec![c.to_expr(), base]));
      continue;
    }
    if c.is_one() {
      result.push(base);
    } else {
      // Reconstruct as flat Times[coefficient, base_args...] to preserve formatting
      let coeff = c.to_expr();
      let mut times_args = vec![coeff];
      // Flatten base if it's already a Times
      match &base {
        Expr::FunctionCall { name, args: bargs } if name == "Times" => {
          times_args.extend(bargs.clone());
        }
        _ => {
          times_args.push(base);
        }
      }
      // An infinity takes the coefficient up: `x Infinity + x Infinity` is
      // `x Infinity`.
      if times_args[1..]
        .iter()
        .any(|f| infinity_direction(f).is_some())
        && let Ok(product) = times_ast(&times_args)
      {
        result.push(product);
        continue;
      }
      // A coefficient merged onto a numeric radical (`x/Sqrt[3] -
      // x/(4 Sqrt[3])` is `3/4 x 3^(-1/2)`) folds into it, as in any
      // product: the term is `(Sqrt[3] x)/4`, which can now be a like
      // term of another one in the sum (`- (Sqrt[3] x)/4` cancels it).
      if matches!(&c, Coeff::Exact(..) | Coeff::BigExact(..))
        && times_args[1..].iter().any(is_numeric_radical_factor)
        && let Ok(folded) = times_ast(&times_args)
      {
        let raw = times(times_args);
        if expr_to_string(&folded) != expr_to_string(&raw) {
          renormalized = true;
        }
        result.push(folded);
      } else {
        result.push(times(times_args));
      }
    }
  }
  if renormalized {
    return collect_like_terms(&result);
  }
  result
}

/// `Power[r, q]` with a positive rational base and a non-integer rational
/// exponent: a radical such as `Sqrt[3]` or `3^(-1/2)` that an exact
/// coefficient multiplied onto it folds into.
fn is_numeric_radical_factor(e: &Expr) -> bool {
  let (base, exponent) = match e {
    Expr::FunctionCall { name, args } if name == "Power" && args.len() == 2 => {
      (&args[0], &args[1])
    }
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      left,
      right,
    } => (left.as_ref(), right.as_ref()),
    _ => return false,
  };
  let positive_rational = match base {
    Expr::Integer(n) => *n > 1,
    Expr::FunctionCall { name, args } if name == "Rational" => {
      matches!(args.as_slice(), [Expr::Integer(p), Expr::Integer(_)] if *p > 0)
    }
    _ => false,
  };
  positive_rational
    && matches!(exponent, Expr::FunctionCall { name, args }
      if name == "Rational" && args.len() == 2)
}

/// The factors of a `decompose_term_ref` base: a product stands for its
/// factors, so `Times[a, b]` and the factor list `[a, b]` read alike.
fn product_factors(base: &[Expr]) -> &[Expr] {
  match base {
    [Expr::FunctionCall { name, args }]
      if name == "Times" && args.len() >= 2 =>
    {
      args
    }
    _ => base,
  }
}

/// A factor from the class of expressions whose printed forms differ
/// whenever they differ structurally: symbols outside any context,
/// non-negative integers, calls with a plain (non-built-in) head of such
/// arguments, integer powers of symbols and such calls, and rational powers
/// of positive rationals (`Sqrt[13]`, `1/Sqrt[21/230]`). Like terms over
/// these bases can be grouped structurally instead of by printed form.
fn prints_injectively(e: &Expr) -> bool {
  fn atom_or_call(e: &Expr) -> bool {
    match e {
      Expr::Identifier(name) => !name.contains('`') && name != "I",
      Expr::Integer(n) => *n >= 0,
      Expr::FunctionCall { name, args } => {
        crate::functions::math_ast::canonical_polynomial::is_plain_symbol(name)
          && args.iter().all(atom_or_call)
      }
      _ => false,
    }
  }
  match e {
    Expr::Identifier(_) | Expr::FunctionCall { .. } if atom_or_call(e) => true,
    Expr::FunctionCall { name, args } if name == "Power" && args.len() == 2 => {
      let positive_rational = |e: &Expr| match e {
        Expr::Integer(n) => *n > 0,
        Expr::FunctionCall { name, args } if name == "Rational" => {
          matches!(args.as_slice(), [Expr::Integer(p), Expr::Integer(q)] if *p > 0 && *q > 1)
        }
        _ => false,
      };
      let radical = positive_rational(&args[0])
        && matches!(&args[1], Expr::FunctionCall { name, args }
          if name == "Rational"
            && matches!(args.as_slice(), [Expr::Integer(_), Expr::Integer(q)] if *q > 1));
      let integer_power = !matches!(&args[0], Expr::Integer(_))
        && atom_or_call(&args[0])
        && matches!(&args[1], Expr::Integer(n) if *n >= 2);
      integer_power || radical
    }
    _ => false,
  }
}

/// Walk a factor built only from atoms, lists and calls — whose printed
/// forms are equal exactly when the factors are structurally equal —
/// counting its `leaves` and, given a hasher, hashing its structure.
/// `false` as soon as anything else is met.
fn data_factor_walk(
  e: &Expr,
  h: &mut Option<std::collections::hash_map::DefaultHasher>,
  leaves: &mut usize,
) -> bool {
  use std::hash::Hash;
  *leaves += 1;
  match e {
    Expr::Integer(n) => {
      if let Some(h) = h {
        (0u8, n).hash(h);
      }
    }
    Expr::Real(x) => {
      // -0. prints as 0.
      let x = if *x == 0.0 { 0.0 } else { *x };
      if let Some(h) = h {
        (1u8, x.to_bits()).hash(h);
      }
    }
    Expr::Identifier(s) => {
      if let Some(h) = h {
        (2u8, s).hash(h);
      }
    }
    Expr::Constant(s) => {
      if let Some(h) = h {
        (3u8, s).hash(h);
      }
    }
    Expr::String(s) => {
      if let Some(h) = h {
        (4u8, s).hash(h);
      }
    }
    Expr::List(items) => {
      if let Some(h) = h {
        (5u8, items.len()).hash(h);
      }
      return items.iter().all(|i| data_factor_walk(i, h, leaves));
    }
    Expr::FunctionCall { name, args } => {
      if let Some(h) = h {
        (6u8, name, args.len()).hash(h);
      }
      return args.iter().all(|a| data_factor_walk(a, h, leaves));
    }
    Expr::CurriedCall { func, args } => {
      if let Some(h) = h {
        (7u8, args.len()).hash(h);
      }
      return data_factor_walk(func, h, leaves)
        && args.iter().all(|a| data_factor_walk(a, h, leaves));
    }
    _ => return false,
  }
  true
}

/// The least number of leaves that makes a factor a "large" one, keyed by
/// its structure rather than by its printed form.
const DATA_FACTOR_LEAVES: usize = 100;

/// Whether `e` is a large factor built only from atoms, lists and calls
/// (see [`data_factor_hash`]), told without hashing it.
fn is_data_factor(e: &Expr) -> bool {
  let mut leaves = 0;
  data_factor_walk(e, &mut None, &mut leaves) && leaves > DATA_FACTOR_LEAVES
}

/// For a large factor built only from atoms, lists and calls — whose
/// printed forms are equal exactly when the factors are structurally equal
/// — a hash of its structure; `None` for small or other factors.
fn data_factor_hash(e: &Expr) -> Option<u64> {
  use std::hash::Hasher;
  let mut h = Some(std::collections::hash_map::DefaultHasher::new());
  let mut leaves = 0;
  (data_factor_walk(e, &mut h, &mut leaves) && leaves > DATA_FACTOR_LEAVES)
    .then(|| h.map_or(0, |h| h.finish()))
}

/// A hash of a factor list consistent with `factors_equal`.
fn factors_hash(factors: &[Expr]) -> u64 {
  use std::hash::{Hash, Hasher};
  fn go(e: &Expr, h: &mut std::collections::hash_map::DefaultHasher) {
    match e {
      Expr::Integer(n) => (0u8, n).hash(h),
      Expr::Identifier(s) => (1u8, s).hash(h),
      Expr::FunctionCall { name, args } => {
        (2u8, name, args.len()).hash(h);
        for a in args {
          go(a, h);
        }
      }
      _ => 3u8.hash(h),
    }
  }
  let mut h = std::collections::hash_map::DefaultHasher::new();
  factors.len().hash(&mut h);
  for f in factors {
    go(f, &mut h);
  }
  h.finish()
}

/// An evaluated expression built only from calls of canonical heads, the
/// operator nodes `+`, `*`, `/`, `^` and unary `-`, and exact atoms (no
/// machine numbers, context-qualified symbols or `I`): two of them that
/// print alike are equal as trees once a product or sum is read flat and
/// `a/b` as `a*b^-1`, `-a` as `-1*a` (see `TreeView`). Heads with a second
/// spelling of the same printed form (`Sqrt` for `Power[_, 1/2]`,
/// `Complex`, `Minus`, …) are excluded.
fn is_canonical_tree(e: &Expr) -> bool {
  match e {
    Expr::Integer(_) | Expr::BigInteger(_) | Expr::Constant(_) => true,
    Expr::Identifier(name) => !name.contains('`') && name != "I",
    Expr::FunctionCall { name, args } => {
      !name.contains('`')
        && !matches!(
          name.as_str(),
          "Sqrt"
            | "Complex"
            | "Minus"
            | "Subtract"
            | "Divide"
            | "Exp"
            | "CubeRoot"
            | "Surd"
            | "HoldForm"
            | "Hold"
            | "Defer"
            | "InterpolatingFunction"
        )
        && args.iter().all(is_canonical_tree)
    }
    Expr::BinaryOp {
      op:
        BinaryOperator::Plus
        | BinaryOperator::Times
        | BinaryOperator::Divide
        | BinaryOperator::Power,
      left,
      right,
    } => is_canonical_tree(left) && is_canonical_tree(right),
    Expr::UnaryOp {
      op: UnaryOperator::Minus,
      operand,
    } => is_canonical_tree(operand),
    // Lists, rules and parts print by their elements too: `{a, b}`,
    // `a -> b`, `s[[1, 2]]` (a failed part of a large SparseArray, summed
    // over a table of them, was printed for every term).
    Expr::List(items) => items.iter().all(is_canonical_tree),
    Expr::Rule {
      pattern,
      replacement,
    }
    | Expr::RuleDelayed {
      pattern,
      replacement,
    } => is_canonical_tree(pattern) && is_canonical_tree(replacement),
    Expr::Part { expr, index } => {
      is_canonical_tree(expr) && is_canonical_tree(index)
    }
    _ => false,
  }
}

/// A canonical tree read the way it prints: a head and its operands, sums
/// and products flattened whichever node spells them.
#[derive(Clone, Copy)]
enum TreeView<'a> {
  /// The expression itself.
  Node(&'a Expr),
  /// `e^-1`, the divisor of an `a/b` node.
  Reciprocal(&'a Expr),
  /// The `-1` of a `-a` node.
  MinusOne,
}

impl<'a> TreeView<'a> {
  /// The head of a compound view (`None` for an atom) and its operands.
  fn parts(self) -> Option<(&'a str, Vec<TreeView<'a>>)> {
    fn flatten<'a>(e: &'a Expr, head: &str, out: &mut Vec<TreeView<'a>>) {
      match e {
        Expr::FunctionCall { name, args } if name == head => {
          for a in args {
            flatten(a, head, out);
          }
        }
        Expr::BinaryOp {
          op: BinaryOperator::Plus,
          left,
          right,
        } if head == "Plus" => {
          flatten(left, head, out);
          flatten(right, head, out);
        }
        Expr::BinaryOp {
          op: BinaryOperator::Times,
          left,
          right,
        } if head == "Times" => {
          flatten(left, head, out);
          flatten(right, head, out);
        }
        Expr::BinaryOp {
          op: BinaryOperator::Divide,
          left,
          right,
        } if head == "Times" => {
          flatten(left, head, out);
          out.push(TreeView::Reciprocal(right));
        }
        Expr::UnaryOp {
          op: UnaryOperator::Minus,
          operand,
        } if head == "Times" => {
          out.push(TreeView::MinusOne);
          flatten(operand, head, out);
        }
        other => out.push(TreeView::Node(other)),
      }
    }
    let e = match self {
      TreeView::MinusOne => return None,
      TreeView::Reciprocal(b) => {
        return Some(("Power", vec![TreeView::Node(b), TreeView::MinusOne]));
      }
      TreeView::Node(e) => e,
    };
    match e {
      Expr::List(items) => {
        return Some(("List", items.iter().map(TreeView::Node).collect()));
      }
      Expr::Rule {
        pattern,
        replacement,
      } => {
        return Some((
          "Rule",
          vec![TreeView::Node(pattern), TreeView::Node(replacement)],
        ));
      }
      Expr::RuleDelayed {
        pattern,
        replacement,
      } => {
        return Some((
          "RuleDelayed",
          vec![TreeView::Node(pattern), TreeView::Node(replacement)],
        ));
      }
      // `s[[i]][[j]]` chains print as one `s[[i, j]]`: `Part[s, i, j]`.
      Expr::Part { .. } => {
        let mut operands = Vec::new();
        let mut base = e;
        while let Expr::Part { expr, index } = base {
          operands.push(TreeView::Node(index));
          base = expr;
        }
        operands.push(TreeView::Node(base));
        operands.reverse();
        return Some(("Part", operands));
      }
      _ => {}
    }
    let head = match e {
      Expr::FunctionCall { name, .. } => name.as_str(),
      Expr::BinaryOp {
        op: BinaryOperator::Plus,
        ..
      } => "Plus",
      Expr::BinaryOp {
        op: BinaryOperator::Times | BinaryOperator::Divide,
        ..
      }
      | Expr::UnaryOp { .. } => "Times",
      Expr::BinaryOp {
        op: BinaryOperator::Power,
        left,
        right,
      } => {
        return Some((
          "Power",
          vec![TreeView::Node(left), TreeView::Node(right)],
        ));
      }
      _ => return None,
    };
    let mut out = Vec::new();
    match (head, e) {
      ("Plus" | "Times", _) => flatten(e, head, &mut out),
      (_, Expr::FunctionCall { args, .. }) => {
        out.extend(args.iter().map(TreeView::Node));
      }
      _ => {}
    }
    Some((head, out))
  }

  /// An atom's integer value, when it is a machine integer (`-1` for
  /// `MinusOne`).
  fn integer(self) -> Option<i128> {
    match self {
      TreeView::Node(Expr::Integer(n)) => Some(*n),
      TreeView::MinusOne => Some(-1),
      _ => None,
    }
  }

  fn atom(self) -> Option<&'a Expr> {
    match self {
      TreeView::Node(e) => Some(e),
      _ => None,
    }
  }

  fn hash(self, h: &mut std::collections::hash_map::DefaultHasher) {
    use std::hash::Hash;
    match self.parts() {
      Some((head, operands)) => {
        (2u8, head, operands.len()).hash(h);
        for o in operands {
          o.hash(h);
        }
      }
      None => match (self.integer(), self.atom()) {
        (Some(n), _) => (0u8, n).hash(h),
        (_, Some(Expr::BigInteger(n))) => (0u8, n.to_string()).hash(h),
        (_, Some(Expr::Identifier(s) | Expr::Constant(s))) => (1u8, s).hash(h),
        _ => 3u8.hash(h),
      },
    }
  }

  fn equal(self, other: TreeView<'_>) -> bool {
    match (self.parts(), other.parts()) {
      (Some((h1, o1)), Some((h2, o2))) => {
        h1 == h2
          && o1.len() == o2.len()
          && o1.iter().zip(&o2).all(|(a, b)| a.equal(*b))
      }
      (None, None) => match (self.integer(), other.integer()) {
        (Some(a), Some(b)) => a == b,
        (None, None) => match (self.atom(), other.atom()) {
          (Some(Expr::BigInteger(a)), Some(Expr::BigInteger(b))) => a == b,
          (
            Some(Expr::Identifier(a) | Expr::Constant(a)),
            Some(Expr::Identifier(b) | Expr::Constant(b)),
          ) => a == b,
          _ => false,
        },
        _ => false,
      },
      _ => false,
    }
  }
}

/// A hash of canonical trees (see `is_canonical_tree`) consistent with
/// `tree_factors_equal`.
fn tree_factors_hash(factors: &[Expr]) -> u64 {
  use std::hash::{Hash, Hasher};
  let mut h = std::collections::hash_map::DefaultHasher::new();
  factors.len().hash(&mut h);
  for f in factors {
    TreeView::Node(f).hash(&mut h);
  }
  h.finish()
}

fn tree_factors_equal(a: &[Expr], b: &[Expr]) -> bool {
  a.len() == b.len()
    && a
      .iter()
      .zip(b)
      .all(|(x, y)| TreeView::Node(x).equal(TreeView::Node(y)))
}

fn factors_equal(a: &[Expr], b: &[Expr]) -> bool {
  a.len() == b.len()
    && a
      .iter()
      .zip(b)
      .all(|(x, y)| crate::evaluator::pattern_matching::expr_equal(x, y))
}

/// Extract the earliest (alphabetically first) variable name from an expression.
/// True if `e` contains any transcendental-typed sub-expression (Sin, Cos,
/// Log, Exp, …) anywhere — including inside Plus/Times/Power. Used as a
/// guard in `compare_plus_terms` to detect hybrid terms whose
/// `term_priority` would otherwise misclassify the whole product as
/// algebraic when only one of its factors is a Plus of transcendentals.
fn has_transcendental_subexpr(e: &Expr) -> bool {
  if term_priority(e) >= 1 {
    return true;
  }
  match e {
    Expr::FunctionCall { args, .. } => {
      args.iter().any(has_transcendental_subexpr)
    }
    Expr::List(items) => items.iter().any(has_transcendental_subexpr),
    Expr::BinaryOp { left, right, .. } => {
      has_transcendental_subexpr(left) || has_transcendental_subexpr(right)
    }
    Expr::UnaryOp { operand, .. } => has_transcendental_subexpr(operand),
    _ => false,
  }
}

/// Whether a symbol name starting with `c` can be a variable: a letter,
/// or one of the formal letters (`\[FormalX]`, private use U+F800–U+F8FF).
fn starts_variable_name(c: char) -> bool {
  c.is_alphabetic() || ('\u{F800}'..='\u{F8FF}').contains(&c)
}

fn extract_earliest_variable(e: &Expr) -> Option<String> {
  match e {
    Expr::Identifier(s)
      if !matches!(
        s.as_str(),
        "Pi"
          | "E"
          | "I"
          | "Infinity"
          | "True"
          | "False"
          | "Null"
          | "None"
          | "All"
          | "Automatic"
          | "ComplexInfinity"
          | "Indeterminate"
          | "EulerGamma"
          | "GoldenRatio"
          | "Degree"
          | "Catalan"
      ) && s.chars().next().is_some_and(starts_variable_name) =>
    {
      Some(s.clone())
    }
    Expr::FunctionCall { args, .. } => args
      .iter()
      .filter_map(extract_earliest_variable)
      .min_by(|a, b| plus_var_name_cmp(a, b)),
    Expr::BinaryOp { left, right, .. } => {
      let l = extract_earliest_variable(left);
      let r = extract_earliest_variable(right);
      match (l, r) {
        (Some(a), Some(b)) => Some(if plus_var_name_cmp(&a, &b).is_le() {
          a
        } else {
          b
        }),
        (Some(a), None) => Some(a),
        (None, Some(b)) => Some(b),
        (None, None) => None,
      }
    }
    Expr::UnaryOp { operand, .. } => extract_earliest_variable(operand),
    _ => None,
  }
}

/// Count distinct free (symbolic) variables in an expression.
fn count_free_variables(e: &Expr) -> usize {
  collect_free_vars(e).len()
}

/// Collect the set of free symbolic variables in an expression. Excludes
/// known math constants (`Pi`, `E`, etc.) and non-alphabetic identifiers.
fn collect_free_vars(e: &Expr) -> std::collections::BTreeSet<String> {
  fn collect(e: &Expr, vars: &mut std::collections::BTreeSet<String>) {
    match e {
      Expr::Identifier(s)
        if !matches!(
          s.as_str(),
          "Pi"
            | "E"
            | "I"
            | "Infinity"
            | "True"
            | "False"
            | "Null"
            | "None"
            | "All"
            | "Automatic"
            | "ComplexInfinity"
            | "Indeterminate"
            | "EulerGamma"
            | "GoldenRatio"
            | "Degree"
            | "Catalan"
        ) && s.chars().next().is_some_and(starts_variable_name) =>
      {
        vars.insert(s.clone());
      }
      Expr::FunctionCall { args, .. } => {
        for arg in args {
          collect(arg, vars);
        }
      }
      Expr::BinaryOp { left, right, .. } => {
        collect(left, vars);
        collect(right, vars);
      }
      Expr::UnaryOp { operand, .. } => collect(operand, vars),
      _ => {}
    }
  }
  let mut vars = std::collections::BTreeSet::new();
  collect(e, &mut vars);
  vars
}

/// Extract the latest (alphabetically greatest) free variable in an expression.
fn extract_latest_variable(e: &Expr) -> Option<String> {
  match e {
    Expr::Identifier(s)
      if !matches!(
        s.as_str(),
        "Pi"
          | "E"
          | "I"
          | "Infinity"
          | "True"
          | "False"
          | "Null"
          | "None"
          | "All"
          | "Automatic"
          | "ComplexInfinity"
          | "Indeterminate"
          | "EulerGamma"
          | "GoldenRatio"
          | "Degree"
          | "Catalan"
      ) && s.chars().next().is_some_and(starts_variable_name) =>
    {
      Some(s.clone())
    }
    Expr::FunctionCall { args, .. } => args
      .iter()
      .filter_map(extract_latest_variable)
      .max_by(|a, b| plus_var_name_cmp(a, b)),
    Expr::BinaryOp { left, right, .. } => {
      let l = extract_latest_variable(left);
      let r = extract_latest_variable(right);
      match (l, r) {
        (Some(a), Some(b)) => Some(if plus_var_name_cmp(&a, &b).is_ge() {
          a
        } else {
          b
        }),
        (Some(a), None) => Some(a),
        (None, Some(b)) => Some(b),
        (None, None) => None,
      }
    }
    Expr::UnaryOp { operand, .. } => extract_latest_variable(operand),
    _ => None,
  }
}

/// Extract sort key for a Plus term (fallback for non-polynomial terms).
/// Strip the numeric coefficient so that e.g. `3*Sin[x]` and `5*Cos[x]` sort by
/// their base rather than by the coefficient digits.
fn term_sort_key(e: &Expr) -> String {
  let (_, base) = decompose_term(e);
  let s = expr_to_string(&base);
  s.strip_prefix('-').unwrap_or(&s).to_string()
}

/// Check if an expression is purely numeric (no symbolic variables).
/// E.g. `5`, `Rational[1,2]`, `Power[5, Rational[-1, 2]]` are all numeric.
fn is_numeric_factor(e: &Expr) -> bool {
  match e {
    Expr::Integer(_) | Expr::Real(_) => true,
    Expr::FunctionCall { name, args } if name == "Rational" => {
      args.iter().all(is_numeric_factor)
    }
    Expr::FunctionCall { name, args } if name == "Power" && args.len() == 2 => {
      is_numeric_factor(&args[0]) && is_numeric_factor(&args[1])
    }
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      left,
      right,
    } => is_numeric_factor(left) && is_numeric_factor(right),
    _ => false,
  }
}

/// Extract (variable_name, exponent) pairs from a polynomial-like expression base.
/// Returns None if the expression is not a simple polynomial term.
/// E.g. `x` → [(x, 1.0)], `x^2` → [(x, 2.0)], `a*b` → [(a, 1.0), (b, 1.0)]
/// Numeric factors in Times (like `5^(-1/2)` in `x/Sqrt[5]`) are skipped.
/// Whether a FunctionCall behaves like an indexed variable (x[1], f[2], ...)
/// for Plus-ordering purposes: an unknown (non-builtin) head applied to
/// atomic arguments. Builtin heads (Sin, Log, ...) keep their existing
/// transcendental-priority ordering.
fn is_indexed_variable(e: &Expr) -> bool {
  // A slot `#n` is the compound `Slot[n]`: a polynomial variable that sorts
  // after every symbol (`c + b*#1 + #1^3`).
  if matches!(e, Expr::Slot(n) if *n >= 1) {
    return true;
  }
  if let Expr::FunctionCall { name, args } = e
    && !args.is_empty()
    && crate::evaluator::dispatch::arg_count::get_arg_count_range(name)
      .is_none()
    && !matches!(
      name.as_str(),
      "Times"
        | "Plus"
        | "Power"
        | "Rational"
        | "Complex"
        | "List"
        | "Sequence"
        | "Cycles"
        | "Missing"
        | "Span"
        | "DirectedInfinity"
        | "Overflow"
        | "Underflow"
    )
  {
    // Numeric/string arguments only (x[1], f[2], C[1]): symbol arguments
    // like h[c] keep the pre-existing opaque ordering rules.
    args
      .iter()
      .all(|a| matches!(a, Expr::Integer(_) | Expr::Real(_) | Expr::String(_)))
  } else {
    false
  }
}

/// Plus-ordering key for an indexed variable: integer arguments are
/// zero-padded so that plain lexicographic comparison sorts them
/// numerically (x[2] < x[10]), matching Wolfram. Symbol names themselves
/// stay plainly lexicographic (x10 < x2).
fn indexed_var_key(e: &Expr) -> String {
  if let Expr::Slot(n) = e {
    // Past every letter under `plus_var_name_cmp`, and all-indexed.
    return format!("\u{E000}Slot[{n:020}]");
  }
  if let Expr::FunctionCall { name, args } = e {
    let parts: Vec<String> = args
      .iter()
      .map(|a| match a {
        Expr::Integer(n) if *n >= 0 => format!("{n:020}"),
        other => expr_to_string(other),
      })
      .collect();
    format!("{}[{}]", name, parts.join(", "))
  } else {
    expr_to_string(e)
  }
}

fn extract_var_exp_pairs(e: &Expr) -> Option<Vec<(String, f64)>> {
  match e {
    Expr::Identifier(s) => Some(vec![(s.clone(), 1.0)]),
    // Indexed variables (x[1], f[2], ...) sort as polynomial variables
    // keyed by their padded string form, matching wolframscript.
    e if is_indexed_variable(e) => Some(vec![(indexed_var_key(e), 1.0)]),
    // Named constants (Pi, E, EulerGamma, …) sort alphabetically among the
    // ordinary (lowercase) variables, matching Wolfram: `a - Pi/6` but
    // `Pi/8 - x`, `a + E` but `E + x`. The lowercase key gives the
    // case-insensitive order under the byte-wise pair comparison.
    Expr::Constant(c) => Some(vec![(c.to_lowercase(), 1.0)]),
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      left,
      right,
    } => {
      if let Expr::Identifier(s) = left.as_ref() {
        // Symbolic exponent (e.g. `a^n`): sort as a polynomial in `a` with
        // a sentinel exponent above any concrete one, so `a < a^2 < a^n`
        // and the term sits next to other powers of `a`. Final disambiguation
        // among differing symbolic exponents falls through to term_sort_key.
        let exp = expr_to_f64(right).unwrap_or(f64::INFINITY);
        return Some(vec![(s.clone(), exp)]);
      }
      if let Expr::Constant(c) = left.as_ref() {
        // Named numeric constants (Pi, E, …) raised to a power sort like
        // polynomial variables, so `Pi^2 + 3*Pi` lands as `3*Pi + Pi^2`;
        // a symbolic exponent (`E^t`) is above every concrete one, so the
        // power sits among the symbols by its base: `a + E^t`, `E^t + t`,
        // `p + Pi^t` (all matching wolframscript).
        let exp = expr_to_f64(right).unwrap_or(f64::INFINITY);
        return Some(vec![(c.to_lowercase(), exp)]);
      }
      if is_indexed_variable(left) {
        let exp = expr_to_f64(right).unwrap_or(f64::INFINITY);
        return Some(vec![(indexed_var_key(left), exp)]);
      }
      None
    }
    Expr::FunctionCall { name, args } if name == "Power" && args.len() == 2 => {
      if let Expr::Identifier(s) = &args[0] {
        let exp = expr_to_f64(&args[1]).unwrap_or(f64::INFINITY);
        return Some(vec![(s.clone(), exp)]);
      }
      if let Expr::Constant(c) = &args[0] {
        let exp = expr_to_f64(&args[1]).unwrap_or(f64::INFINITY);
        return Some(vec![(c.to_lowercase(), exp)]);
      }
      if is_indexed_variable(&args[0]) {
        let exp = expr_to_f64(&args[1]).unwrap_or(f64::INFINITY);
        return Some(vec![(indexed_var_key(&args[0]), exp)]);
      }
      None
    }
    expr if is_sqrt(expr).is_some() => {
      let sqrt_arg = is_sqrt(expr).unwrap();
      if let Expr::Identifier(s) = sqrt_arg {
        return Some(vec![(s.clone(), 0.5)]);
      }
      None
    }
    Expr::BinaryOp {
      op: BinaryOperator::Divide,
      left,
      right,
    } => {
      // left / right = left * right^(-1)
      let mut pairs = Vec::new();
      if !is_numeric_factor(left) {
        pairs.extend(extract_var_exp_pairs(left)?);
      }
      if !is_numeric_factor(right) {
        let mut right_pairs = extract_var_exp_pairs(right)?;
        for pair in &mut right_pairs {
          pair.1 = -pair.1;
        }
        pairs.extend(right_pairs);
      }
      Some(pairs)
    }
    Expr::BinaryOp {
      op: BinaryOperator::Times,
      left,
      right,
    } => {
      let mut pairs = Vec::new();
      if !is_numeric_factor(left) {
        pairs.extend(extract_var_exp_pairs(left)?);
      }
      if !is_numeric_factor(right) {
        pairs.extend(extract_var_exp_pairs(right)?);
      }
      Some(pairs)
    }
    Expr::FunctionCall { name, args } if name == "Times" => {
      let mut pairs = Vec::new();
      for arg in args {
        if !is_numeric_factor(arg) {
          pairs.extend(extract_var_exp_pairs(arg)?);
        }
      }
      Some(pairs)
    }
    _ => None,
  }
}

/// Convert an expression to an f64 if it represents a number.
/// Returns true if `e` contains free variables (identifiers that are not
/// well-known constants like I, Infinity).  Used to distinguish transcendental
/// expressions-of-variables (e.g. Sin[2*x]) from pure numeric constants
/// (e.g. Log[15], Sqrt[6]) when sorting Plus terms.
fn has_free_variables(e: &Expr) -> bool {
  match e {
    Expr::Identifier(name) => {
      // I and Infinity are well-known constants, not free variables
      name != "I" && name != "Infinity"
    }
    Expr::Constant(_) => false,
    Expr::Integer(_) | Expr::Real(_) => false,
    Expr::FunctionCall { args, .. } => args.iter().any(has_free_variables),
    Expr::BinaryOp { left, right, .. } => {
      has_free_variables(left) || has_free_variables(right)
    }
    Expr::UnaryOp { operand, .. } => has_free_variables(operand),
    _ => false,
  }
}

/// Returns true if `e` contains a non-standard function call (not in the common
/// algebraic/transcendental set) that has at least one non-numeric argument.
/// This identifies expressions like `Dt[y, x]` or `Derivative[1][f][x]` that
/// represent unevaluated derivatives or opaque functions with free variables.
fn contains_opaque_fn_call(e: &Expr) -> bool {
  match e {
    Expr::FunctionCall { name, args } => {
      let is_known = matches!(
        name.as_str(),
        "Times"
          | "Plus"
          | "Minus"
          | "Power"
          | "Rational"
          | "Sqrt"
          | "Abs"
          | "Sin"
          | "Cos"
          | "Tan"
          | "Cot"
          | "Sec"
          | "Csc"
          | "Sinh"
          | "Cosh"
          | "Tanh"
          | "Coth"
          | "Sech"
          | "Csch"
          | "ArcSin"
          | "ArcCos"
          | "ArcTan"
          | "ArcCot"
          | "ArcSec"
          | "ArcCsc"
          | "ArcSinh"
          | "ArcCosh"
          | "ArcTanh"
          | "ArcCoth"
          | "ArcSech"
          | "ArcCsch"
          | "Exp"
          | "Log"
          | "Erf"
          | "Erfc"
          | "InverseErf"
          | "Factorial"
          | "Binomial"
          | "Re"
          | "Im"
          | "Conjugate"
          | "Floor"
          | "Ceiling"
          | "Round"
          | "Sign"
          | "Gamma"
          | "Beta"
      );
      if !is_known && args.iter().any(|a| !is_numeric_factor(a)) {
        return true;
      }
      args.iter().any(contains_opaque_fn_call)
    }
    Expr::BinaryOp { left, right, .. } => {
      contains_opaque_fn_call(left) || contains_opaque_fn_call(right)
    }
    Expr::UnaryOp { operand, .. } => contains_opaque_fn_call(operand),
    _ => false,
  }
}

/// Returns true if `e` is a purely numeric/known-constant expression with
/// no symbolic function calls. Unlike `has_free_variables`, this treats
/// `f[0]` as non-numeric (it is a symbolic call even though its argument
/// is numeric). Used for Plus term sorting to identify true constants like
/// `512 * Rational[-1, 24]` or `(1 + Pi) / 2`.
fn is_numeric_constant(e: &Expr) -> bool {
  match e {
    Expr::Integer(_) | Expr::Real(_) | Expr::BigInteger(_) => true,
    Expr::BigFloat(_, _) => true,
    Expr::Constant(_) => true,
    Expr::Identifier(name) => {
      matches!(name.as_str(), "I" | "Infinity")
    }
    Expr::FunctionCall { name, args } => {
      matches!(
        name.as_str(),
        "Rational"
          | "Complex"
          | "Times"
          | "Plus"
          | "Power"
          | "Sqrt"
          | "Log"
          | "Exp"
          | "DirectedInfinity"
      ) && args.iter().all(is_numeric_constant)
    }
    Expr::BinaryOp { left, right, .. } => {
      is_numeric_constant(left) && is_numeric_constant(right)
    }
    Expr::UnaryOp { operand, .. } => is_numeric_constant(operand),
    _ => false,
  }
}

/// If `base` (already coefficient-stripped) is a named symbolic constant
/// (Pi, E, EulerGamma, Degree, …) or a power of one, return its name.
/// Wolfram sorts such Plus terms alphabetically among the polynomial
/// monomials (`a - Pi/6` but `Pi/8 - x`), not as leading numeric constants.
/// The imaginary unit is excluded — complex terms keep their own ordering.
fn constant_symbol_name(base: &Expr) -> Option<&str> {
  match base {
    Expr::Constant(name) if name != "I" => Some(name),
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      left,
      ..
    } => constant_symbol_name(left),
    Expr::FunctionCall { name, args } if name == "Power" && args.len() == 2 => {
      constant_symbol_name(&args[0])
    }
    _ => None,
  }
}

/// True if `e`'s base (sign-stripped) is exactly `Underflow[]`, which
/// Wolfram floats to the front of any Plus regardless of the other terms'
/// shape (e.g. `1 - Underflow[]` prints as `Underflow[] + 1`).
fn is_underflow_term(e: &Expr) -> bool {
  let (_, base) = decompose_term_ref(e);
  matches!(base, [Expr::FunctionCall { name, args }] if name == "Underflow" && args.is_empty())
}

/// Drop a pure-imaginary literal factor (`I` or `Complex[0, n]`) from a `Times`
/// term, leaving the rest of the product. Returns `None` when the term carries
/// no such factor, or when nothing but the imaginary literal is left (a bare
/// imaginary number, which the numeric ordering rules already handle).
fn strip_imaginary_literal_coeff(e: &Expr) -> Option<Expr> {
  fn is_imaginary_literal(f: &Expr) -> bool {
    match f {
      Expr::Identifier(s) | Expr::Constant(s) => s == "I",
      Expr::FunctionCall { name, args }
        if name == "Complex" && args.len() == 2 =>
      {
        matches!(&args[0], Expr::Integer(0))
          || matches!(&args[0], Expr::Real(v) if *v == 0.0)
      }
      _ => false,
    }
  }
  let Expr::FunctionCall { name, args } = e else {
    return None;
  };
  if name != "Times" || !args.iter().any(is_imaginary_literal) {
    return None;
  }
  let mut rest: Vec<Expr> = Vec::with_capacity(args.len());
  let mut found = false;
  for f in args {
    if !found && is_imaginary_literal(f) {
      found = true;
    } else {
      rest.push(f.clone());
    }
  }
  if !found || rest.is_empty() {
    return None;
  }
  Some(if rest.len() == 1 {
    rest.into_iter().next().unwrap()
  } else {
    times(rest)
  })
}

/// Whether `e` is a sum, or a power of one (`1 + x`, `Sqrt[1 - x^(-2)]`).
fn is_sum_based(e: &Expr) -> bool {
  let is_plus = |x: &Expr| {
    matches!(x, Expr::FunctionCall { name, .. } if name == "Plus")
      || matches!(
        x,
        Expr::BinaryOp {
          op: BinaryOperator::Plus | BinaryOperator::Minus,
          ..
        }
      )
  };
  if is_plus(e) {
    return true;
  }
  match e {
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      left,
      ..
    } => is_plus(left),
    Expr::FunctionCall { name, args } if name == "Sqrt" && args.len() == 1 => {
      is_plus(&args[0])
    }
    Expr::FunctionCall { name, args } if name == "Power" && args.len() == 2 => {
      is_plus(&args[0])
    }
    _ => false,
  }
}

/// Compare two Plus terms using Wolfram-compatible canonical ordering.
/// For polynomial-like terms, sorts by (variable, exponent) pairs in reverse-lex order:
/// each term's pairs are sorted by variable name descending, then compared
/// lexicographically (variable ascending, exponent ascending, shorter first).
/// The factor a Plus term is ordered by: the last one of a product (any
/// leading factor acts as a coefficient), the term itself otherwise.
fn last_plus_factor(e: &Expr) -> &Expr {
  match e {
    Expr::FunctionCall { name, args }
      if name == "Times" && !args.is_empty() =>
    {
      args.last().unwrap()
    }
    Expr::BinaryOp {
      op: BinaryOperator::Times,
      right,
      ..
    } => right,
    other => other,
  }
}

/// `(base, exponent)` of a power whose exponent is not a number.
fn symbolic_power(e: &Expr) -> Option<(&Expr, &Expr)> {
  let (base, exp) = match e {
    Expr::FunctionCall { name, args } if name == "Power" && args.len() == 2 => {
      (&args[0], &args[1])
    }
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      left,
      right,
    } => (left.as_ref(), right.as_ref()),
    _ => return None,
  };
  expr_to_f64(exp).is_none().then_some((base, exp))
}

/// Two variable names in the order a sum lists them: by character ignoring
/// case, a lowercase letter before its uppercase form on a tie (`-n + N`,
/// `a + Sin`, as in `Sort`), except that the formal letters (`\[FormalX]`,
/// private use U+F800–U+F8FF) come before every other character.
fn plus_var_name_cmp(a: &str, b: &str) -> std::cmp::Ordering {
  let key = |c: char| match c {
    '\u{F800}'..='\u{F8FF}' => c as u32 - 0xF800,
    other => other.to_lowercase().next().unwrap_or(other) as u32 + 0x100,
  };
  a.chars().map(key).cmp(b.chars().map(key)).then_with(|| {
    a.chars()
      .map(char::is_uppercase)
      .cmp(b.chars().map(char::is_uppercase))
  })
}

/// The order of two Plus terms that are, past numeric coefficients and sum
/// factors, powers of one symbol with different integer exponents, at least
/// one of them carrying a sum factor: the lower power first, as when the
/// sums are plain coefficients. `None` for every other pair.
fn sum_coefficient_power_order(
  a: &Expr,
  b: &Expr,
) -> Option<std::cmp::Ordering> {
  let is_sum = |e: &Expr| {
    matches!(e, Expr::FunctionCall { name, .. } if name == "Plus")
      || matches!(
        e,
        Expr::BinaryOp {
          op: BinaryOperator::Plus | BinaryOperator::Minus,
          ..
        }
      )
  };
  // (symbol, exponent, has a sum factor)
  let split = |e: &Expr| -> Option<(String, i128, bool)> {
    let (_, factors) = wl_coeff_and_factors(e);
    let mut with_sum = false;
    let mut monomial: Option<(String, i128)> = None;
    for f in &factors {
      if is_sum(f) {
        // Only a sum ahead of the power acts as its coefficient: in
        // `a*(a + b + c)` the sum is the last factor and the term sorts
        // after `a^2`.
        if monomial.is_some() {
          return None;
        }
        with_sum = true;
        continue;
      }
      // A numeric constant ahead of the power is a coefficient too:
      // `(1 + Pi)*z - Pi*z^2`.
      if monomial.is_none() && crate::functions::predicate_ast::is_numeric_q(f)
      {
        continue;
      }
      if monomial.is_some() {
        return None;
      }
      let (base, exp) = wl_base_exp(f);
      match (base, exp.as_ref()) {
        (Expr::Identifier(s), Expr::Integer(k)) if *k >= 1 => {
          monomial = Some((s.clone(), *k));
        }
        (Expr::Slot(n), Expr::Integer(k)) if *k >= 1 => {
          monomial = Some((format!("#{n}"), *k));
        }
        _ => return None,
      }
    }
    monomial.map(|(s, k)| (s, k, with_sum))
  };
  let (sa, ka, wa) = split(a)?;
  let (sb, kb, wb) = split(b)?;
  if !(wa || wb) || sa != sb || ka == kb {
    return None;
  }
  Some(ka.cmp(&kb))
}

/// A (numerically scaled) sum against a (numerically scaled) symbol in a
/// Plus: by the symbol against the sum's last term, a tie going to the
/// symbol unless that term is negated. wolframscript:
/// `(a + b)/2 + c`, `c + (b + c)/2`, `0.5*(b - c) + c`,
/// `b + 0.5*(2*a - b - c) + c`. `None` for other pairs.
fn scaled_sum_vs_symbol_order(
  a: &Expr,
  b: &Expr,
) -> Option<std::cmp::Ordering> {
  use std::cmp::Ordering;
  let is_sum =
    |e: &Expr| matches!(e, Expr::FunctionCall { name, .. } if name == "Plus");
  // Numeric constants scale a term like a number does (`Pi*y`, `Sqrt[2]*z`
  // order as `y`, `z`), while a bare constant orders as the symbol it is
  // named by: `2*(a + b) + Pi` but `Pi + 2*(y + z)`.
  let single = |e: &Expr| -> Option<Expr> {
    let (_, factors) = wl_coeff_and_factors(e);
    let symbolic: Vec<&Expr> = factors
      .iter()
      .map(std::convert::AsRef::as_ref)
      .filter(|f| !crate::functions::predicate_ast::is_numeric_q(f))
      .collect();
    match (symbolic.as_slice(), factors.as_slice()) {
      ([f], _) => Some((*f).clone()),
      ([], [f]) => match f.as_ref() {
        Expr::Constant(c) | Expr::Identifier(c) => {
          Some(Expr::Identifier(c.clone()))
        }
        _ => None,
      },
      _ => None,
    }
  };
  let (fa, fb) = (single(a)?, single(b)?);
  let (sum, sym, sum_first_if_less) = match (&fa, &fb) {
    (s, Expr::Identifier(y)) if is_sum(s) => (s, y.clone(), true),
    (Expr::Identifier(y), s) if is_sum(s) => (s, y.clone(), false),
    _ => return None,
  };
  let Expr::FunctionCall { args: terms, .. } = sum else {
    return None;
  };
  let top = terms.last()?;
  let (top_coeff, top_factors) = wl_coeff_and_factors(top);
  let [top_base] = top_factors.as_slice() else {
    return None;
  };
  let Expr::Identifier(t) = top_base.as_ref() else {
    return None;
  };
  // Ordering of the sum relative to the symbol.
  let sum_vs_symbol =
    match crate::functions::list_helpers_ast::rendered_form_order(t, &sym) {
      o if o > 0 => Ordering::Less,
      o if o < 0 => Ordering::Greater,
      _ if top_coeff < 0.0 => Ordering::Less,
      _ => Ordering::Greater,
    };
  Some(if sum_first_if_less {
    sum_vs_symbol
  } else {
    sum_vs_symbol.reverse()
  })
}

/// Products compare from their last factor, an exponential `E^g` taking its
/// place among the factors as a power of the symbol `E`:
/// `k^2 + E^t*k^2 + 4*Pi^2 + 4*E^t*Pi^2` (the `E^t` sits before `k^2`) and
/// `a*E^(b*x) + c*E^(b*x) + a*E^(d*x) + c*E^(d*x)` (it sits last). When the
/// factors agree as far as the shorter product goes, that one is first.
/// `None` when neither term has an exponential, or the factors all agree.
fn exponential_factor_order(a: &Expr, b: &Expr) -> Option<std::cmp::Ordering> {
  let is_exp = |f: &Expr| {
    let (base, exp) = match f {
      Expr::FunctionCall { name, args }
        if name == "Power" && args.len() == 2 =>
      {
        (&args[0], &args[1])
      }
      Expr::BinaryOp {
        op: BinaryOperator::Power,
        left,
        right,
      } => (left.as_ref(), right.as_ref()),
      _ => return false,
    };
    (matches!(base, Expr::Constant(c) if c == "E")
      || matches!(base, Expr::Identifier(c) if c == "E"))
      && !crate::functions::predicate_ast::is_numeric_q(exp)
  };
  // The non-literal factors, in the product's (canonical) order.
  let factors = |e: &Expr| -> (Vec<Expr>, usize) {
    let all: Vec<Expr> = match e {
      Expr::FunctionCall { name, args } if name == "Times" => args.to_vec(),
      other => vec![other.clone()],
    };
    let literal = |f: &Expr| {
      matches!(f, Expr::Integer(_) | Expr::Real(_) | Expr::BigInteger(_))
        || matches!(f, Expr::FunctionCall { name, .. } if name == "Rational")
    };
    let rest: Vec<Expr> = all.into_iter().filter(|f| !literal(f)).collect();
    let exps = rest.iter().filter(|f| is_exp(f)).count();
    (rest, exps)
  };
  let (fa, ea) = factors(a);
  let (fb, eb) = factors(b);
  if ea == 0 && eb == 0 {
    return None;
  }
  // Only when something besides numbers and exponentials is on both sides.
  if fa.len() == ea || fb.len() == eb {
    return None;
  }
  for (x, y) in fa.iter().rev().zip(fb.iter().rev()) {
    let ord = if is_exp(x) || is_exp(y) {
      crate::functions::list_helpers_ast::sorting::canonical_cmp(x, y)
    } else {
      compare_plus_terms(x, y)
    };
    if ord != std::cmp::Ordering::Equal {
      return Some(ord);
    }
  }
  (fa.len() != fb.len()).then(|| fa.len().cmp(&fb.len()))
}

/// A (numerically scaled) sum against a product of non-numeric factors that
/// contains a function call: `Order` compares the sum's last term with the
/// product's last factor — `C[1]*Cos[x] + C[2]*Sin[x] + (… + Sin[x]*Sin[2*x])/4`,
/// `C[1]/E^(2*x) + C[2]/E^x + (-3*Cos[x] + Sin[x])/10` (the constants'
/// `C[k]` against `Sin[x]`). `None` when that comparison ties or the pair
/// is of another shape.
fn scaled_sum_vs_product_order(
  a: &Expr,
  b: &Expr,
) -> Option<std::cmp::Ordering> {
  let is_sum =
    |e: &Expr| matches!(e, Expr::FunctionCall { name, .. } if name == "Plus");
  let factors_of = |e: &Expr| -> Vec<Expr> {
    let (_, factors) = wl_coeff_and_factors(e);
    factors.iter().map(|f| f.as_ref().clone()).collect()
  };
  let (fa, fb) = (factors_of(a), factors_of(b));
  let has_call = |p: &[Expr]| {
    p.iter()
      .any(|f| matches!(f, Expr::FunctionCall { name, .. } if name != "Power"))
  };
  // A product that has a sum among other factors (`E^x*(Cos[x]^2 +
  // Sin[x]^2)`) against a sum-free product with a call: `Order` of the two
  // products (`C[1]*Cos[x] + … + (E^x*(Cos[x]^2 + Sin[x]^2))/2`).
  let mixed = |f: &[Expr]| f.len() >= 2 && f.iter().any(is_sum);
  let plain = |f: &[Expr]| f.len() >= 2 && !f.iter().any(is_sum) && has_call(f);
  if (mixed(&fa) && plain(&fb)) || (plain(&fa) && mixed(&fb)) {
    let ord = crate::functions::list_helpers_ast::sorting::canonical_cmp(
      &times(fa.clone()),
      &times(fb.clone()),
    );
    return (ord != std::cmp::Ordering::Equal).then_some(ord);
  }
  let (sum, product, sum_is_a) = match (fa.as_slice(), fb.as_slice()) {
    ([s], p) if is_sum(s) && p.len() >= 2 => (s.clone(), p.to_vec(), true),
    (p, [s]) if is_sum(s) && p.len() >= 2 => (s.clone(), p.to_vec(), false),
    _ => return None,
  };
  if product.iter().any(is_sum)
    || !product
      .iter()
      .any(|f| matches!(f, Expr::FunctionCall { name, .. } if name != "Power"))
  {
    return None;
  }
  // As `Sort` orders the sum against the product (`C[2]*Sin[x]` before
  // `(… + Sin[x])/4`, `x^2*ArcTan[x]` before `(-x + ArcTan[x])/2`).
  let ord = crate::functions::list_helpers_ast::sorting::canonical_cmp(
    &sum,
    &times(product),
  );
  if ord == std::cmp::Ordering::Equal {
    return None;
  }
  Some(if sum_is_a { ord } else { ord.reverse() })
}

/// Two terms that are the same product apart from their numeric factor,
/// one a plain number and the other a numeric constant (`Sqrt[2]`, `Pi`):
/// the plain number first, as the product with fewer factors —
/// `-2*y + Sqrt[2]*y`, `-4*y + Pi*y`.
fn literal_vs_constant_coefficient_order(
  a: &Expr,
  b: &Expr,
) -> Option<std::cmp::Ordering> {
  let split = |e: &Expr| -> Option<(bool, Vec<Expr>)> {
    let factors: Vec<Expr> = match e {
      Expr::FunctionCall { name, args } if name == "Times" => args.to_vec(),
      _ => return None,
    };
    let mut literal = false;
    let mut constant = false;
    let mut rest = Vec::new();
    for f in factors {
      let is_literal = matches!(f, Expr::Integer(_) | Expr::Real(_))
        || matches!(&f, Expr::FunctionCall { name, .. } if name == "Rational");
      if is_literal {
        literal = true;
      } else if crate::functions::predicate_ast::is_numeric_q(&f)
        && !crate::functions::math_ast::contains_imaginary_unit(&f)
      {
        constant = true;
      } else {
        rest.push(f);
      }
    }
    if rest.is_empty() {
      return None;
    }
    match (literal, constant) {
      (true, false) => Some((true, rest)),
      (_, true) => Some((false, rest)),
      _ => None,
    }
  };
  let (la, ra) = split(a)?;
  let (lb, rb) = split(b)?;
  if la == lb
    || ra.len() != rb.len()
    || !ra
      .iter()
      .zip(&rb)
      .all(|(x, y)| crate::evaluator::pattern_matching::expr_equal(x, y))
  {
    return None;
  }
  Some(if la {
    std::cmp::Ordering::Less
  } else {
    std::cmp::Ordering::Greater
  })
}

/// Whether a Plus term is a single power (times a numeric coefficient)
/// whose innermost base is a string: `"c"^n`, `2/"c"`, `("c"^(-1))^n`.
fn string_based_power(e: &Expr) -> bool {
  let (_, factors) = wl_coeff_and_factors(e);
  let [factor] = factors.as_slice() else {
    return false;
  };
  let (mut base, exp) = wl_base_exp(factor);
  if matches!(exp.as_ref(), Expr::Integer(1)) {
    return false;
  }
  loop {
    let (inner, inner_exp) = wl_base_exp(base);
    if matches!(inner_exp.as_ref(), Expr::Integer(1)) {
      break;
    }
    base = inner;
  }
  matches!(base, Expr::String(_))
}

/// The base of a Plus term that is a power of a power (`(a^-1)^n`, `2
/// (a^2)^n`), i.e. the inner power, if the term is one.
fn power_of_power_base(e: &Expr) -> Option<&Expr> {
  let is_power =
    |f: &Expr| !matches!(wl_base_exp(f).1.as_ref(), Expr::Integer(1));
  let factor: &Expr = match e {
    Expr::FunctionCall { name, args } if name == "Times" && args.len() == 2 => {
      if crate::functions::predicate_ast::is_numeric_q(&args[0]) {
        &args[1]
      } else {
        return None;
      }
    }
    other => other,
  };
  let (base, _) = wl_base_exp(factor);
  (is_power(factor) && is_power(base)).then_some(base)
}

fn contains_string(e: &Expr) -> bool {
  matches!(e, Expr::String(_))
    || crate::syntax::expr_children(e)
      .into_iter()
      .any(contains_string)
}

/// An expression with `#n`, rules and the like as the calls they are
/// (`Slot[n]`, `Rule[a, b]`), at every level.
fn as_calls(e: &Expr) -> Expr {
  use crate::functions::list_helpers_ast::sorting::{
    rule_as_call, slot_as_call,
  };
  if let Some(c) = slot_as_call(e).or_else(|| rule_as_call(e)) {
    return match &c {
      Expr::FunctionCall { name, args } => Expr::FunctionCall {
        name: name.clone(),
        args: args.iter().map(as_calls).collect(),
      },
      _ => c,
    };
  }
  match e {
    Expr::FunctionCall { name, args } => Expr::FunctionCall {
      name: name.clone(),
      args: args.iter().map(as_calls).collect(),
    },
    Expr::BinaryOp { op, left, right } => Expr::BinaryOp {
      op: *op,
      left: Box::new(as_calls(left)),
      right: Box::new(as_calls(right)),
    },
    Expr::UnaryOp { op, operand } => Expr::UnaryOp {
      op: *op,
      operand: Box::new(as_calls(operand)),
    },
    _ => e.clone(),
  }
}

/// Whether a slot, or a power of one, is among the factors of a term.
fn has_slot_factor(e: &Expr) -> bool {
  match e {
    Expr::Slot(_) => true,
    // (A function is the call `Function[…]`.)
    Expr::Function { .. } | Expr::NamedFunction { .. } => true,
    Expr::FunctionCall { name, args } => match name.as_str() {
      "Times" => args.iter().any(has_slot_factor),
      "Power" => args.first().is_some_and(has_slot_factor),
      _ => false,
    },
    Expr::BinaryOp {
      op: BinaryOperator::Times | BinaryOperator::Divide,
      left,
      right,
    } => has_slot_factor(left) || has_slot_factor(right),
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      left,
      ..
    } => has_slot_factor(left),
    _ => false,
  }
}

/// The symbol `Undefined`, which every arithmetic operation passes on.
pub(crate) fn is_undefined(e: &Expr) -> bool {
  matches!(e, Expr::Identifier(s) if s == "Undefined")
}

/// The string of `"s"`, `-"s"` or `2 "s"`.
fn scaled_string(e: &Expr) -> Option<&Expr> {
  match e {
    Expr::String(_) => Some(e),
    Expr::FunctionCall { name, args } if name == "Times" => match &args[..] {
      [number, string @ Expr::String(_)]
        if crate::functions::predicate_ast::is_atomic_number(number)
          || matches!(number, Expr::Integer(_) | Expr::Real(_)) =>
      {
        Some(string)
      }
      _ => None,
    },
    Expr::BinaryOp {
      op: BinaryOperator::Times,
      left,
      right,
    } if matches!(left.as_ref(), Expr::Integer(_) | Expr::Real(_))
      && matches!(right.as_ref(), Expr::String(_)) =>
    {
      Some(right)
    }
    Expr::UnaryOp {
      op: UnaryOperator::Minus,
      operand,
    } => scaled_string(operand),
    _ => None,
  }
}

/// The last string of `"s"`, `"s"^n` or a product of strings, with its
/// exponent.
fn last_string(e: &Expr) -> Option<(&Expr, i128)> {
  if let Some(string) = scaled_string(e).or_else(|| string_product_end(e)) {
    return Some((string, 1));
  }
  match wl_base_exp(e) {
    (base @ Expr::String(_), exp) => match exp.as_ref() {
      Expr::Integer(n) => Some((base, *n)),
      _ => None,
    },
    _ => None,
  }
}

/// The last factor of a product of strings.
fn string_product_end(e: &Expr) -> Option<&Expr> {
  match e {
    Expr::FunctionCall { name, args } if name == "Times" => {
      let strings =
        args.iter().filter(|a| matches!(a, Expr::String(_))).count();
      (strings > 1 && strings == args.len())
        .then(|| args.last())
        .flatten()
    }
    _ => None,
  }
}

/// `Infinity`, `-Infinity` or `ComplexInfinity` as the `DirectedInfinity[…]`
/// call it orders as.
fn infinity_call(e: &Expr) -> Option<Expr> {
  let direction = match e {
    Expr::Identifier(s) | Expr::Constant(s) if s == "Infinity" => {
      vec![Expr::Integer(1)]
    }
    Expr::Identifier(s) | Expr::Constant(s) if s == "ComplexInfinity" => {
      vec![]
    }
    _ if is_neg_infinity(e) => vec![Expr::Integer(-1)],
    _ => return None,
  };
  Some(call("DirectedInfinity", direction))
}

/// Whether an infinity is anywhere in `e`.
fn mentions_infinity(e: &Expr) -> bool {
  infinity_direction(e).is_some()
    || crate::syntax::any_child(e, mentions_infinity)
}

fn compare_plus_terms(a: &Expr, b: &Expr) -> std::cmp::Ordering {
  // A power of a number comes before a string: `3^y + "a"`.
  {
    fn base(e: &Expr) -> &Expr {
      match e {
        Expr::FunctionCall { name, args }
          if name == "Times" && !args.is_empty() =>
        {
          base(&args[args.len() - 1])
        }
        Expr::FunctionCall { name, args }
          if name == "Power" && args.len() == 2 =>
        {
          &args[0]
        }
        Expr::BinaryOp {
          op: BinaryOperator::Times,
          right,
          ..
        } => base(right),
        Expr::BinaryOp {
          op: BinaryOperator::Power,
          left,
          ..
        } => left,
        _ => e,
      }
    }
    let string = |e: &Expr| matches!(base(e), Expr::String(_));
    let number_power = |e: &Expr| {
      !std::ptr::eq(base(e), e)
        && !crate::functions::predicate_ast::is_numeric_q(e)
        && (matches!(
          base(e),
          Expr::Integer(_)
            | Expr::BigInteger(_)
            | Expr::Real(_)
            | Expr::BigFloat(..)
        ) || matches!(base(e), Expr::FunctionCall { name, .. }
          if name == "Rational")
          || crate::functions::predicate_ast::is_complex_number(base(e)))
    };
    // (Strings among other factors do not count.)
    let without_strings = |e: &Expr| match e {
      Expr::FunctionCall { name, args }
        if name == "Times" && args.iter().any(string) && !string(e) =>
      {
        let mut rest: Vec<Expr> =
          args.iter().filter(|f| !string(f)).cloned().collect();
        Some(if rest.len() == 1 {
          rest.remove(0)
        } else {
          times(rest)
        })
      }
      _ => None,
    };
    if number_power(b)
      && let Some(rest) = without_strings(a)
    {
      return compare_plus_terms(&rest, b);
    }
    if number_power(a)
      && let Some(rest) = without_strings(b)
    {
      return compare_plus_terms(a, &rest);
    }
    if string(a) && number_power(b) {
      return std::cmp::Ordering::Greater;
    }
    if string(b) && number_power(a) {
      return std::cmp::Ordering::Less;
    }
  }
  // `#n` orders as the call `Slot[n]` it is: `-#1 + x*#1^3`.
  if has_slot_factor(a) || has_slot_factor(b) {
    return compare_plus_terms(&as_calls(a), &as_calls(b));
  }
  // An infinite factor orders as the `DirectedInfinity[…]` call it is:
  // `y + x*Infinity`, `x*Infinity + f[x]`.
  {
    fn as_call(e: &Expr) -> Option<Expr> {
      if let Some(call) = infinity_call(e) {
        return Some(call);
      }
      let Expr::FunctionCall { name, args } = e else {
        return None;
      };
      if name != "Times" || !args.iter().any(|f| infinity_call(f).is_some()) {
        return None;
      }
      Some(Expr::FunctionCall {
        name: name.clone(),
        args: args
          .iter()
          .map(|f| infinity_call(f).unwrap_or_else(|| f.clone()))
          .collect(),
      })
    }
    match (as_call(a), as_call(b)) {
      (Some(ca), Some(cb)) => return compare_plus_terms(&ca, &cb),
      (Some(ca), None) => return compare_plus_terms(&ca, b),
      (None, Some(cb)) => return compare_plus_terms(a, &cb),
      (None, None) => {}
    }
  }
  // A relation orders as the call it is (`Equal[a, b]`): `(a == b) + f[x]`,
  // `f[x] + (a > b)`, `x + (a == b)`.
  // (Also with a coefficient: `-(x == 1) + (x == 2)`.)
  // So does `!a`.
  let is_relation = |e: &Expr| {
    matches!(
      e,
      Expr::Comparison { .. }
        | Expr::UnaryOp {
          op: UnaryOperator::Not,
          ..
        }
    )
  };
  let has_relation = |e: &Expr| match e {
    Expr::FunctionCall { name, args } if name == "Times" => {
      args.iter().any(is_relation)
    }
    _ => is_relation(e),
  };
  if has_relation(a) || has_relation(b) {
    let relation_call = |e: &Expr| match e {
      Expr::Comparison {
        operands,
        operators,
      } => {
        let (head, args) =
          crate::syntax::comparison_head_and_args(operands, operators);
        Expr::FunctionCall {
          name: head,
          args: args.into(),
        }
      }
      Expr::UnaryOp {
        op: UnaryOperator::Not,
        operand,
      } => call1("Not", (**operand).clone()),
      other => other.clone(),
    };
    let as_call = |e: &Expr| match e {
      Expr::FunctionCall { name, .. } if name == "Times" => {
        crate::syntax::map_children(e, &relation_call)
      }
      other => relation_call(other),
    };
    return compare_plus_terms(&as_call(a), &as_call(b));
  }
  // Underflow[] always sorts to the front of a Plus, ahead of constants
  // and every other term shape.
  match (is_underflow_term(a), is_underflow_term(b)) {
    (true, false) => return std::cmp::Ordering::Less,
    (false, true) => return std::cmp::Ordering::Greater,
    _ => {}
  }
  // A string comes after the numbers but before every symbolic term, as in
  // `Sort`: `1 + "s"`, `"s" + x`, `"s" + 2*x`, `"s" + f[x]`.
  // (`Pi` and the like are symbols here: `"s" + Pi^2`.)
  let numeric = |e: &Expr| {
    crate::functions::predicate_ast::is_numeric_q(e)
      && !crate::syntax::contains_constant(e)
  };
  // Powers and products of strings among each other and next to strings go
  // by their last string and then its exponent: `"a"^(-1) + "a" + "a"^2`.
  if let (Some((x, p)), Some((y, q))) = (last_string(a), last_string(b)) {
    let order = crate::functions::list_helpers_ast::sorting::canonical_cmp;
    let same = order(x, y).then_with(|| p.cmp(&q));
    if same.is_ne() {
      return same;
    }
    match (string_product_end(a), string_product_end(b)) {
      (Some(_), None) => return std::cmp::Ordering::Greater,
      (None, Some(_)) => return std::cmp::Ordering::Less,
      _ => {}
    }
  }
  match (string_product_end(a), string_product_end(b)) {
    (Some(_), None)
      if !contains_string(b) && !matches!(b, Expr::Integer(_)) =>
    {
      return std::cmp::Ordering::Less;
    }
    (None, Some(_))
      if !contains_string(a) && !matches!(a, Expr::Integer(_)) =>
    {
      return std::cmp::Ordering::Greater;
    }
    _ => {}
  }
  match (scaled_string(a), scaled_string(b)) {
    (Some(x), Some(y)) => {
      return crate::functions::list_helpers_ast::sorting::canonical_cmp(x, y);
    }
    (Some(_), None) if !numeric(b) => {
      return std::cmp::Ordering::Less;
    }
    (None, Some(_)) if !numeric(a) => {
      return std::cmp::Ordering::Greater;
    }
    _ => {}
  }
  // A power of a string (`"c"^n`, `1/"c"`, `("c"^-1)^n`) orders by its base
  // like any power does, and a string base comes before every symbol:
  // `"c"^n + n`, `("c"^(-1))^n + n`, `"c"^2 + x^3`.
  match (string_based_power(a), string_based_power(b)) {
    (true, false) if !numeric(b) && !contains_string(b) => {
      return std::cmp::Ordering::Less;
    }
    (false, true) if !numeric(a) && !contains_string(a) => {
      return std::cmp::Ordering::Greater;
    }
    _ => {}
  }
  // A power of a power (`(a^-1)^n`, `(a^2)^n`) orders by its base, itself a
  // power, against a term that is no such power: `(a^(-1))^n + b`,
  // `(a^2)^n + n`, but `a + (b^(-1))^n`.
  match (power_of_power_base(a), power_of_power_base(b)) {
    (Some(base), None) if !numeric(b) => {
      let ord = compare_plus_terms(base, b);
      if ord != std::cmp::Ordering::Equal {
        return ord;
      }
    }
    (None, Some(base)) if !numeric(a) => {
      let ord = compare_plus_terms(a, base);
      if ord != std::cmp::Ordering::Equal {
        return ord;
      }
    }
    _ => {}
  }
  // An arbitrary-precision coefficient (`2.`30*x`, `0``0.5*x`) is a
  // coefficient like any other number: the terms order by what it
  // multiplies first (`2.`30*x + x^2`).
  let strip_bigfloat = |e: &Expr| -> Option<Expr> {
    match e {
      Expr::FunctionCall { name, args }
        if name == "Times"
          && args.len() >= 2
          && matches!(args[0], Expr::BigFloat(..)) =>
      {
        Some(if args.len() == 2 {
          args[1].clone()
        } else {
          Expr::FunctionCall {
            name: "Times".to_string(),
            args: args[1..].to_vec().into(),
          }
        })
      }
      _ => None,
    }
  };
  let (stripped_a, stripped_b) = (strip_bigfloat(a), strip_bigfloat(b));
  if stripped_a.is_some() || stripped_b.is_some() {
    let order = compare_plus_terms(
      stripped_a.as_ref().unwrap_or(a),
      stripped_b.as_ref().unwrap_or(b),
    );
    if order != std::cmp::Ordering::Equal {
      return order;
    }
  }
  // Plus is Orderless, so its terms stand in canonical order; for terms
  // built from numbers, symbols, sums, products and powers alone `Sort`'s
  // order is that order: `Sqrt[-y] + y`, `Sqrt[1 - y] + a*y`,
  // `(b - x)/2 + b*x^2`.
  if is_purely_algebraic(a) && is_purely_algebraic(b) {
    let ord = crate::functions::list_helpers_ast::sorting::canonical_cmp(a, b);
    if ord != std::cmp::Ordering::Equal {
      return ord;
    }
  }
  // A product containing a function-valued sum compares through that
  // compound factor, just as Sort does. Looking only for bare call
  // factors misses expressions such as x*(Sin[x] + Sec[x]^2).
  fn has_call_sum_factor(e: &Expr) -> bool {
    let factors = plus_term_factors(std::slice::from_ref(e));
    // A numeric multiple of a sum still compares as a sum, including
    // coefficients such as Sqrt[Pi] in incomplete-gamma expansions.
    factors.iter().any(|f| {
      matches!(f.as_ref(), Expr::FunctionCall { name, args }
        if name == "Plus" && args.iter().any(|a| !is_purely_algebraic(a)))
    }) && factors
      .iter()
      .filter(|f| !crate::functions::predicate_ast::is_numeric_q(f))
      .count()
      > 1
  }
  // A numeric multiple of a sum of calls stands where the sum's last call
  // does: `-Sin[y]/(2*y) + (Cos[y] - Sin[3*y])/2`.
  let last_call_of_sum = |e: &Expr| -> Option<Expr> {
    let factors = plus_term_factors(std::slice::from_ref(e));
    let mut symbolic = factors
      .iter()
      .filter(|f| !crate::functions::predicate_ast::is_numeric_q(f));
    match (symbolic.next()?.as_ref(), symbolic.next()) {
      (Expr::FunctionCall { name, args }, None)
        if name == "Plus"
          && args.iter().all(|t| plus_term_call_head(t).is_some()) =>
      {
        args.last().cloned()
      }
      _ => None,
    }
  };
  // A term led by that same call comes first, whatever else it holds:
  // `x*g[y] + (f[y] + g[y])/2`, `g[y]^2 + (f[y] + g[y])/2`.
  let term_before_sum = |term: &Expr, last: &Expr| -> Option<bool> {
    let term_factors = plus_term_factors(std::slice::from_ref(term));
    let last_factors = plus_term_factors(std::slice::from_ref(last));
    let (ct, _) =
      call_factor_parts(&term_factors[last_call_factor(&term_factors)?])?;
    let (cl, _) =
      call_factor_parts(&last_factors[last_call_factor(&last_factors)?])?;
    let one = || Cow::Owned(Expr::Integer(1));
    let order = compare_call_factors(&(ct, one()), &(cl, one()));
    // A negated last call falls behind the term: `(a - f[y])/2 + f[y]/y`.
    Some(if negative_numeric_coefficient(last) {
      order.is_lt()
    } else {
      order.is_le()
    })
  };
  match (last_call_of_sum(a), last_call_of_sum(b)) {
    (Some(last), None) if plus_term_call_head(b).is_some() => {
      if let Some(term_first) = term_before_sum(b, &last) {
        return if term_first {
          std::cmp::Ordering::Greater
        } else {
          std::cmp::Ordering::Less
        };
      }
    }
    (None, Some(last)) if plus_term_call_head(a).is_some() => {
      if let Some(term_first) = term_before_sum(a, &last) {
        return if term_first {
          std::cmp::Ordering::Less
        } else {
          std::cmp::Ordering::Greater
        };
      }
    }
    _ => {}
  }
  // (`x + (-1 + Log[x])/2`.)
  let scaled_call_sum = |e: &Expr| {
    let factors = plus_term_factors(std::slice::from_ref(e));
    let mut symbolic = factors.iter().filter(|f| {
      plus_call_args(f).is_some()
        || !crate::functions::predicate_ast::is_numeric_q(f)
    });
    matches!((symbolic.next().map(AsRef::as_ref), symbolic.next()),
      (Some(Expr::FunctionCall { name, args }), None)
        if name == "Plus" && args.iter().any(|a| !is_purely_algebraic(a)))
  };
  if has_call_sum_factor(a)
    || has_call_sum_factor(b)
    || is_purely_algebraic(a) && scaled_call_sum(b)
    || is_purely_algebraic(b) && scaled_call_sum(a)
  {
    match (is_purely_algebraic(a), is_purely_algebraic(b)) {
      (true, false) => return std::cmp::Ordering::Less,
      (false, true) => return std::cmp::Ordering::Greater,
      _ => {}
    }
    let order =
      crate::functions::list_helpers_ast::sorting::canonical_cmp(a, b);
    if order != std::cmp::Ordering::Equal {
      return order;
    }
  }
  // A positive power of a sum against a monomial in other symbols orders
  // as `Order` does: `(a + x)^2 + 2*a*y` (Expand[…, patt] output).
  if let Some(ord) = sum_power_vs_foreign_monomial_order(a, b) {
    return ord;
  }
  // Two terms scaled by the same sums order by what else they hold, as the
  // cofactors alone would: `(a + b)*c^2 + 2*(a + b)*c*d*x`.
  if let Some(ord) = shared_sum_factor_order(a, b) {
    return ord;
  }
  // A quotient over a sum against a term with no sum in it at all orders as
  // `Sort` does: `y^3/(c - y) + y^4` but `y^4 + y^3/(c^2 - y^2)`, and
  // `Sin[x]^2 + Sin[x]/(Cos[x]^2 - Sin[x]^2)` (TrigExpand output).
  if let Some(ord) = quotient_over_sum_vs_sum_free_order(a, b) {
    return ord;
  }
  // Symbols times a power of a sum free of them (`a/(1 + c)`, `z Sqrt[2 +
  // c]`) order as `Order` does — from the last factor back, so the power
  // decides and then the symbols: `-(a/(1 + c)) + x/(1 + c)`, `a/(2 + c) +
  // z/(1 + c)`.
  // The same holds for two terms over one and the same power of a sum,
  // whatever algebraic numerators they have: `a/(1 + c) + (x + y)/(1 + c)`,
  // `-(a/(-a + b)) + x/(-a + b)`.
  if (symbols_times_power_of_sum(a) && symbols_times_power_of_sum(b))
    || same_power_of_sum(a, b)
  {
    match crate::functions::list_helpers_ast::sorting::compare_exprs(a, b) {
      1 => return std::cmp::Ordering::Less,
      -1 => return std::cmp::Ordering::Greater,
      _ => {}
    }
  }
  // Products are compared from their last factor, so a sum standing in front
  // of a power of a symbol is a coefficient: `(a + b)*x + x^2`,
  // `(a + b)*x^2 + x^3`, `-((a + b)*x) + x^2` (the order of Collect and
  // Apart output).
  if let Some(ord) = sum_coefficient_power_order(a, b) {
    return ord;
  }
  if let Some(ord) = scaled_sum_vs_symbol_order(a, b) {
    return ord;
  }
  if let Some(ord) = literal_vs_constant_coefficient_order(a, b) {
    return ord;
  }
  if let Some(ord) = scaled_sum_vs_product_order(a, b) {
    return ord;
  }
  if let Some(ord) = exponential_factor_order(a, b) {
    return ord;
  }
  // Powers of one base, one with a numeric and one with a symbolic exponent,
  // order by the exponents, the number first: `E^(-2) - E^(-y)`,
  // `Pi^2 + Pi^y`, `Sqrt[3] + 3^y`.
  {
    let ((_, fa), (_, fb)) = (wl_coeff_and_factors(a), wl_coeff_and_factors(b));
    if let ([pa], [pb]) = (fa.as_slice(), fb.as_slice()) {
      let ((base_a, exp_a), (base_b, exp_b)) =
        (wl_base_exp(pa), wl_base_exp(pb));
      let number = crate::functions::math_ast::is_concrete_number;
      if crate::evaluator::pattern_matching::expr_equal(base_a, base_b) {
        match (number(&exp_a), number(&exp_b)) {
          (true, false) => return std::cmp::Ordering::Less,
          (false, true) => return std::cmp::Ordering::Greater,
          // `Sqrt[f[x]] + f[x]`, `Sin[x] + Sin[x]^(3/2)`.
          (true, true)
            if matches!(base_a, Expr::FunctionCall { name, .. }
              if !is_arithmetic_head(name)) =>
          {
            if let (Some(ea), Some(eb)) =
              (expr_to_f64(&exp_a), expr_to_f64(&exp_b))
              && ea != eb
            {
              return ea.total_cmp(&eb);
            }
          }
          _ => {}
        }
      }
    }
  }
  // Two terms ending in powers of one base with symbolic exponents order by
  // those exponents, whatever leads them: `c^(-1 + n) + c^n`, `b c^n + a
  // c^(1 + n)`. (Rendered as text they would compare `(` against `n`.)
  if let (Some((base_a, exp_a)), Some((base_b, exp_b))) = (
    symbolic_power(last_plus_factor(a)),
    symbolic_power(last_plus_factor(b)),
  ) && crate::evaluator::pattern_matching::expr_equal(base_a, base_b)
  {
    let ord =
      crate::functions::list_helpers_ast::sorting::canonical_cmp(exp_a, exp_b);
    if ord != std::cmp::Ordering::Equal {
      return ord;
    }
  }
  // The same power of a symbol and of a sum order by their bases, as
  // `Order` does: `-3*(-1/3 + x)^2 + x^2` but `x^2 + (1 + x)^2`.
  {
    let ((_, fa), (_, fb)) = (wl_coeff_and_factors(a), wl_coeff_and_factors(b));
    if let ([pa], [pb]) = (fa.as_slice(), fb.as_slice()) {
      let ((base_a, exp_a), (base_b, exp_b)) =
        (wl_base_exp(pa), wl_base_exp(pb));
      let is_sum = |e: &Expr| {
        matches!(e, Expr::FunctionCall { name, .. } if name == "Plus")
          || matches!(
            e,
            Expr::BinaryOp {
              op: BinaryOperator::Plus | BinaryOperator::Minus,
              ..
            }
          )
      };
      // Only for sums in that same symbol, raised to positive integer powers.
      let shares = |sym: &Expr, sum: &Expr| match sym {
        Expr::Identifier(_) => {
          crate::functions::polynomial_ast::solve::expr_contains_expr(sum, sym)
        }
        _ => false,
      };
      let positive_power = |e: &Expr| matches!(e, Expr::Integer(k) if *k >= 1);
      let symbol_and_sum = positive_power(&exp_a)
        && positive_power(&exp_b)
        && ((matches!(base_a, Expr::Identifier(_))
          && is_sum(base_b)
          && shares(base_a, base_b))
          || (matches!(base_b, Expr::Identifier(_))
            && is_sum(base_a)
            && shares(base_b, base_a)));
      if symbol_and_sum
        && !matches!(exp_a.as_ref(), Expr::Integer(1))
        && crate::evaluator::pattern_matching::expr_equal(&exp_a, &exp_b)
      {
        let ord = wl_arg_order(base_a, base_b);
        if ord != std::cmp::Ordering::Equal {
          return ord;
        }
      }
      // A power of a sum against a symbol or a sum: `Order` decides it, by
      // the power's base (`-1 + (1 - x)^2 + x`), for a fractional or
      // negative exponent too (`-Sqrt[x - y] + y` but `y + Sqrt[x + y]`,
      // `-(x - y)^(-1) + y`).
      let power_of_sum = |base: &Expr, exp: &Expr| {
        is_sum(base)
          && (matches!(exp, Expr::Integer(k) if *k != 1)
            || matches!(exp, Expr::FunctionCall { name, .. }
              if name == "Rational"))
      };
      let plain = |base: &Expr, exp: &Expr| {
        matches!(exp, Expr::Integer(1))
          && (matches!(base, Expr::Identifier(_)) || is_sum(base))
      };
      if (power_of_sum(base_a, &exp_a) && plain(base_b, &exp_b))
        || (power_of_sum(base_b, &exp_b) && plain(base_a, &exp_a))
      {
        let ord =
          crate::functions::list_helpers_ast::sorting::canonical_cmp(pa, pb);
        if ord != std::cmp::Ordering::Equal {
          return ord;
        }
      }
    }
    // The same for a product ending in such a power against a symbol:
    // `a (1 + E^y)^2 + x`, `-((1 + E^y)^2/(2 + E^y)) + x`.
    let sum_power = |f: &Expr| {
      let (base, exp) = wl_base_exp(f);
      matches!(base, Expr::FunctionCall { name, .. } if name == "Plus")
        && !matches!(exp.as_ref(), Expr::Integer(1))
    };
    let symbol = |f: &[std::borrow::Cow<Expr>]| matches!(f, [x] if matches!(x.as_ref(), Expr::Identifier(_)));
    let product_led = |f: &[std::borrow::Cow<Expr>]| {
      f.len() >= 2 && f.last().is_some_and(|l| sum_power(l))
    };
    // And for a power of a sum alone against calls and their products:
    // `f[1] + (f[1] + f[2])^2`, `(1 + f[1])^2 + f[1]*f[2]`.
    let call_term = |f: &[std::borrow::Cow<Expr>]| {
      !f.is_empty()
        && f.iter().all(|x| {
          let (base, exp) = wl_base_exp(x);
          matches!(exp.as_ref(), Expr::Integer(_))
            && match base {
              Expr::Identifier(_) => true,
              Expr::FunctionCall { name, .. } => {
                !matches!(name.as_str(), "Plus" | "Times" | "Power")
              }
              _ => false,
            }
        })
        && f
          .iter()
          .any(|x| matches!(wl_base_exp(x).0, Expr::FunctionCall { .. }))
    };
    let lone_sum_power = |f: &[std::borrow::Cow<Expr>]| {
      matches!(f, [x] if sum_power(x)
        && matches!(wl_base_exp(x).1.as_ref(), Expr::Integer(_)))
    };
    if (lone_sum_power(&fa) && call_term(&fb))
      || (lone_sum_power(&fb) && call_term(&fa))
    {
      let ord =
        crate::functions::list_helpers_ast::sorting::canonical_cmp(a, b);
      if ord != std::cmp::Ordering::Equal {
        return ord;
      }
    }
    // Two terms ending in sums, one in a power of a sum, too:
    // `(b + E^y)^2 + a (c + E^(3 y))`.
    let sum_led = |f: &[std::borrow::Cow<Expr>]| {
      f.last().is_some_and(|l| {
        matches!(wl_base_exp(l).0, Expr::FunctionCall { name, .. }
          if name == "Plus")
      })
    };
    let last_is_power =
      |f: &[std::borrow::Cow<Expr>]| f.last().is_some_and(|l| sum_power(l));
    if (product_led(&fa) && symbol(&fb))
      || (product_led(&fb) && symbol(&fa))
      || (sum_led(&fa)
        && sum_led(&fb)
        && (fa.len() >= 2 || fb.len() >= 2)
        && (last_is_power(&fa) || last_is_power(&fb)))
    {
      let ord =
        crate::functions::list_helpers_ast::sorting::canonical_cmp(a, b);
      if ord != std::cmp::Ordering::Equal {
        return ord;
      }
    }
  }
  // Two real numeric terms (`E`, `Sqrt[8 + E^2]`) are in canonical order:
  // `-E + Sqrt[8 + E^2]`, `Pi + Sqrt[2 + Pi]`, `Sqrt[2] + Pi`.
  // Kept to small terms: canonical_cmp of two large numeric sums (the
  // radicals of a triangle-center formula) made every Plus sort crawl.
  fn small(e: &Expr, budget: &mut usize) -> bool {
    if *budget == 0 {
      return false;
    }
    *budget -= 1;
    crate::syntax::expr_children(e)
      .into_iter()
      .all(|c| small(c, budget))
  }
  let real_numeric = |e: &Expr| {
    small(e, &mut 24)
      && crate::functions::predicate_ast::is_numeric_q(e)
      && !matches!(
        e,
        Expr::Integer(_)
          | Expr::Real(_)
          | Expr::BigInteger(_)
          | Expr::BigFloat(..)
      )
      && !contains_imaginary_unit(e)
      && !has_complex_literal(e)
  };
  fn has_complex_literal(e: &Expr) -> bool {
    crate::functions::predicate_ast::is_complex_number(e)
      || crate::syntax::expr_children(e)
        .into_iter()
        .any(has_complex_literal)
  }
  if real_numeric(a) && real_numeric(b) {
    let ord = crate::functions::list_helpers_ast::sorting::canonical_cmp(a, b);
    if ord != std::cmp::Ordering::Equal {
      return ord;
    }
  }

  // Pure-imaginary symbolic Times terms sort to the END of a Plus when both
  // terms have the same `term_priority` — Wolfram's
  // `Cosh[y] Sin[x] + I Cos[x] Sinh[y]` displays the real product first, the
  // imaginary product second. We restrict to "same priority" so that
  // priority-driven cases like `Log[-2]` → `I*Pi + Log[2]` (priority 0 vs 1)
  // keep their natural ordering — Log[2] (transcendental, priority 1) comes
  // after the polynomial-priority `I*Pi` term.
  fn is_i_factor(f: &Expr) -> bool {
    if matches!(f, Expr::Identifier(s) if s == "I") {
      return true;
    }
    if let Expr::FunctionCall { name, args } = f
      && name == "Complex"
      && args.len() == 2
    {
      let re_zero = matches!(&args[0], Expr::Integer(0))
        || matches!(&args[0], Expr::Real(v) if *v == 0.0);
      return re_zero;
    }
    false
  }
  fn has_complex_i_factor(e: &Expr) -> bool {
    match e {
      Expr::FunctionCall { name, args } if name == "Times" => {
        args.iter().any(is_i_factor)
      }
      Expr::BinaryOp {
        op: BinaryOperator::Times,
        left,
        right,
      } => {
        is_i_factor(left)
          || is_i_factor(right)
          || has_complex_i_factor(left)
          || has_complex_i_factor(right)
      }
      _ => false,
    }
  }
  // A pure-imaginary literal (`I`, `2 I`, `Complex[0, n]`) is as much a
  // coefficient as a real one, and Wolfram orders a Plus by the terms with
  // their coefficients stripped: `x + 2 Pi I` prints as `(2*I)*Pi + x`, and
  // `y + I x` as `I*x + y`. Compare the stripped terms first; the
  // "imaginary product sorts last" rule below only decides the leftovers.
  let stripped_a = strip_imaginary_literal_coeff(a);
  let stripped_b = strip_imaginary_literal_coeff(b);
  if stripped_a.is_some() || stripped_b.is_some() {
    let sa = stripped_a.as_ref().unwrap_or(a);
    let sb = stripped_b.as_ref().unwrap_or(b);
    // Terms built on a sum against a reciprocal (`Sqrt[1 - x^(-2)]` against
    // `I/x`) are left to the rule below: Woxi's ordering of a reciprocal
    // monomial against a power of a sum does not yet match Wolfram, and the
    // stripped comparison would surface that. A plain monomial against a
    // power of a sum compares as usual: `I z + Sqrt[1 - z^2]`, like
    // `z + Sqrt[1 - z^2]`.
    let reciprocal = |e: &Expr| {
      crate::syntax::expr_to_string(e).contains("^(-")
        || matches!(e, Expr::FunctionCall { name, .. } if name == "Rational")
    };
    let sum_vs_reciprocal = (is_sum_based(sa) || is_sum_based(sb))
      && (reciprocal(sa) || reciprocal(sb) || {
        let (sa_s, sb_s) = (
          crate::syntax::expr_to_string(sa),
          crate::syntax::expr_to_string(sb),
        );
        sa_s.contains('/') || sb_s.contains('/')
      });
    if !sum_vs_reciprocal {
      let cmp = compare_plus_terms(sa, sb);
      if cmp != std::cmp::Ordering::Equal {
        return cmp;
      }
    }
  }

  if term_priority(a) == term_priority(b) {
    match (has_complex_i_factor(a), has_complex_i_factor(b)) {
      (true, false) => return std::cmp::Ordering::Greater,
      (false, true) => return std::cmp::Ordering::Less,
      _ => {}
    }
  }

  let pa = term_priority(a);
  let pb = term_priority(b);
  // Two call-led terms order by head name whatever their priority class,
  // then from their last factor: `Log[c] + Subst[a, b]`, `f[c] + Gamma[y]`,
  // `Log[c] + x*Zeta[y]`, `Cos[b]*Sin[a] + Sin[a]^2`.
  if let Some(ord) = call_led_order(a, b) {
    return ord;
  }
  {
    // A term built only from numbers, symbols, sums, products and powers
    // sorts before a call-led term: `E^y + f[c]`,
    // `E^(-t) + Derivative[1][f][t]`, `(x*Sqrt[1 + x^2])/2 + ArcSinh[x]/2`.
    // (A sum that hides calls, `d^e*(Log[b] + Log[c])`, is not algebraic
    // and keeps the leading-variable rule below.)
    let (_, base_a) = decompose_term(a);
    let (_, base_b) = decompose_term(b);
    match (
      is_purely_algebraic(&base_a) && plus_term_call_head(&base_b).is_some(),
      is_purely_algebraic(&base_b) && plus_term_call_head(&base_a).is_some(),
    ) {
      (true, false) => return std::cmp::Ordering::Less,
      (false, true) => return std::cmp::Ordering::Greater,
      _ => {}
    }
  }
  if pa != pb {
    // Different priorities normally means transcendental terms (priority 1)
    // sort after polynomial-like ones (priority 0). However, when one term
    // is a Times product whose `Plus` factor hides transcendental sub-
    // expressions (e.g. `d^e*(Log[b] + Log[c])`), our `term_priority`
    // returns 0 for that whole product even though it's logically a
    // transcendental term. wolframscript orders such hybrid terms by
    // leading variable rather than priority class — `Log[a] +
    // d^e*(Log[b]+Log[c]) + Log[f]` keeps `Log[a]` first because `a < b`.
    // Detect this hybrid by checking whether the lower-priority term has
    // a transcendental sub-expression and, if so, defer to leading-variable
    // ordering before falling back to the priority gap.
    let lower = if pa < pb { a } else { b };
    if has_transcendental_subexpr(lower) {
      let av = extract_earliest_variable(a);
      let bv = extract_earliest_variable(b);
      if let (Some(av), Some(bv)) = (av, bv) {
        let cmp = plus_var_name_cmp(&av, &bv);
        if cmp != std::cmp::Ordering::Equal {
          return cmp;
        }
      }
    }
    return pa.cmp(&pb);
  }

  // A reciprocal-of-a-sum term orders against other univariate terms in
  // the same variable by base polynomial (see the helper).
  if let Some(ord) = sum_recip_vs_univar_order(a, b) {
    return ord;
  }

  // Two rational terms over reciprocal-sum denominators (the quotient-rule
  // shape C/Q + A*B/Q^2) compare by exponent vectors (see the helper).
  if let Some(ord) = quotient_sum_terms_vector_order(a, b) {
    return ord;
  }

  let (_, base_a) = decompose_term(a);
  let (_, base_b) = decompose_term(b);

  let pairs_a = extract_var_exp_pairs(&base_a);
  let pairs_b = extract_var_exp_pairs(&base_b);
  // Indexed-variable-only pair sets (f[0], C[1], x[1]^2*x[2]^2 — recognized
  // by the zero-padded key) participate in polynomial ordering only when
  // BOTH terms have pairs; against pair-less terms they keep the
  // pre-existing opaque ordering rules (wolframscript puts e.g.
  // GeneratingFunction[f[n], n, x] before -f[0]).
  let only_indexed = |ps: &Option<Vec<(String, f64)>>| {
    ps.as_ref().is_some_and(|v| {
      !v.is_empty() && v.iter().all(|p| p.0.contains("[0000000000"))
    })
  };
  let (pairs_a, pairs_b) = if pairs_a.is_some() == pairs_b.is_some() {
    (pairs_a, pairs_b)
  } else if only_indexed(&pairs_a) {
    (None, pairs_b)
  } else if only_indexed(&pairs_b) {
    (pairs_a, None)
  } else {
    (pairs_a, pairs_b)
  };
  let a_has_pairs = pairs_a.is_some();
  let b_has_pairs = pairs_b.is_some();

  if let (Some(mut va), Some(mut vb)) = (pairs_a, pairs_b) {
    // A term built from "real" variables (bare symbols and their powers)
    // always sorts before an all-indexed term (`C[1]`, `x[3]`), regardless
    // of head name: wolframscript gives `x + C[1]`, `x^2 + C[1]`,
    // `y + x[3]`, `x + x[2]`, `z + a[1]`. Indexed-vs-indexed and
    // real-vs-real fall through to the usual pair comparison.
    let all_indexed =
      |v: &[(String, f64)]| v.iter().all(|p| p.0.contains("[0000000000"));
    match (all_indexed(&va), all_indexed(&vb)) {
      (true, false) => return std::cmp::Ordering::Greater,
      (false, true) => return std::cmp::Ordering::Less,
      _ => {}
    }
    // Sort each term's pairs by variable name descending
    va.sort_by(|x, y| plus_var_name_cmp(&y.0, &x.0));
    vb.sort_by(|x, y| plus_var_name_cmp(&y.0, &x.0));
    // Compare pair-by-pair: variable ascending, then exponent ascending
    for (ap, bp) in va.iter().zip(vb.iter()) {
      let cmp = plus_var_name_cmp(&ap.0, &bp.0);
      if cmp != std::cmp::Ordering::Equal {
        return cmp;
      }
      let cmp = ap.1.partial_cmp(&bp.1).unwrap_or(std::cmp::Ordering::Equal);
      if cmp != std::cmp::Ordering::Equal {
        return cmp;
      }
    }
    // If all compared pairs equal, shorter comes first
    let cmp = va.len().cmp(&vb.len());
    if cmp != std::cmp::Ordering::Equal {
      return cmp;
    }
    // Tiebreaker: positive coefficients before negative
    let (coeff_a, _) = decompose_term(a);
    let (coeff_b, _) = decompose_term(b);
    coeff_a.is_negative().cmp(&coeff_b.is_negative())
  } else {
    // If exactly one term has polynomial pairs and the other doesn't,
    // sort the polynomial term first when the non-polynomial term is a
    // transcendental function (priority 1), e.g.
    // Sin[2*x] (sort after x/2), Times[-1, Sin[x]/4], or
    // numeric transcendental constants like Log[15], Sqrt[6].
    // For compound algebraic terms like 4*(3+2*x) vs 8*x, compare by
    // earliest variable: same variable → monomial first.
    if a_has_pairs != b_has_pairs {
      let pair_term = if a_has_pairs { a } else { b };
      let none_term = if b_has_pairs { a } else { b };
      let (_, none_base) = decompose_term(none_term);
      // Symbolic powers of numeric bases ((-1)^n, 2^b) sort before any
      // polynomial-like term — wolframscript: (-1)^n + C[1], 2^b + x[3].
      if is_numeric_base_symbolic_power(&none_base) {
        return if a_has_pairs {
          std::cmp::Ordering::Greater
        } else {
          std::cmp::Ordering::Less
        };
      }
      if contains_opaque_fn_call(none_term)
        || term_priority(&none_base) >= 1
        || plus_term_call_head(&none_base).is_some()
      {
        return if a_has_pairs {
          std::cmp::Ordering::Less
        } else {
          std::cmp::Ordering::Greater
        };
      }
      // A named-constant monomial (Pi, E, EulerGamma, or a power of one)
      // sorts ALPHABETICALLY among the polynomial monomials, matching
      // Wolfram: `a - Pi/6` but `Pi/8 - x`, `a + E` but `E + x`.
      if let Some(cname) = constant_symbol_name(&none_base) {
        let (_, pair_base) = decompose_term(pair_term);
        if let Some(pv) = extract_earliest_variable(&pair_base) {
          let ord =
            crate::functions::list_helpers_ast::rendered_form_order(cname, &pv);
          if ord != 0 {
            let const_first = ord > 0;
            return if const_first == a_has_pairs {
              std::cmp::Ordering::Greater
            } else {
              std::cmp::Ordering::Less
            };
          }
        }
      }
      // Purely numeric constant non-pair term sorts before pair terms
      // (e.g. (1+Pi)/2 comes before x, matching Wolfram).
      // Uses is_numeric_constant (not just !has_free_variables) so that
      // symbolic function calls like f[0] are not treated as constants.
      if is_numeric_constant(&none_base) {
        return if a_has_pairs {
          std::cmp::Ordering::Greater
        } else {
          std::cmp::Ordering::Less
        };
      }
      // When the non-pair term's base is a Plus (e.g. `c*(5+a+b)` after
      // stripping the numeric coefficient) AND the two terms have
      // different free-variable sets, defer to canonical Order. This
      // matches Wolfram's `Times[2, Plus[…]]` vs `Times[a, q]` →
      // `Plus[…]` first (its sorted args put `2` before `a`).
      // We restrict the check to differing variable sets so cases like
      // `8*x + 4*(3+2*x)` (same variables) still hit the monomial-first
      // rule below — that ordering matches Wolfram for shared-variable
      // pairs.
      let none_base_is_plus = matches!(&none_base,
        Expr::FunctionCall { name, .. } if name == "Plus")
        || matches!(
          &none_base,
          Expr::BinaryOp {
            op: BinaryOperator::Plus | BinaryOperator::Minus,
            ..
          }
        );
      if none_base_is_plus {
        let (_, pair_base) = decompose_term(pair_term);
        let pair_vars = collect_free_vars(&pair_base);
        let none_vars = collect_free_vars(&none_base);
        if pair_vars != none_vars {
          let cmp = crate::functions::list_helpers_ast::compare_exprs(
            pair_term, none_term,
          );
          if cmp != 0 {
            return if cmp > 0 {
              std::cmp::Ordering::Less
            } else {
              std::cmp::Ordering::Greater
            };
          }
        }
      }
      // A sum times other factors (`(a + b)/x`, `(a + b)*y`) against a
      // product of several factors (`c/y`, `c*x`): products compare from
      // their last factor, as in `Sort` — `(a + b)/x + c/y`,
      // `c*x + (a + b)*y`.
      {
        let (_, none_factors) = wl_coeff_and_factors(none_term);
        let (_, pair_factors) = wl_coeff_and_factors(pair_term);
        let sum_factor = none_factors.iter().any(|f| {
          matches!(f.as_ref(), Expr::FunctionCall { name, .. } if name == "Plus")
        });
        if sum_factor && none_factors.len() >= 2 && pair_factors.len() >= 2 {
          let ord =
            crate::functions::list_helpers_ast::sorting::canonical_cmp(a, b);
          if ord != std::cmp::Ordering::Equal {
            return ord;
          }
        }
      }
      // For compound algebraic terms with free variables, compare by
      // latest variable relative to the monomial's variable:
      //   latest > monomial → monomial first (e.g. b + Sqrt[a*c])
      //   latest < monomial → compound first (e.g. Sqrt[a] + b)
      //   latest == monomial → monomial first if compound has extra
      //     variables (e.g. b + Sqrt[a+b]), compound first otherwise
      //     (e.g. Sqrt[x] + x)
      if has_free_variables(&none_base) {
        let (_, pair_base) = decompose_term(pair_term);
        let pair_earliest = extract_earliest_variable(&pair_base);
        let none_latest = extract_latest_variable(&none_base);
        if let (Some(pv), Some(nlv)) = (&pair_earliest, &none_latest) {
          if plus_var_name_cmp(nlv, pv).is_gt() {
            // Non-pair has a later variable → monomial first
            return if a_has_pairs {
              std::cmp::Ordering::Less
            } else {
              std::cmp::Ordering::Greater
            };
          }
          if nlv == pv && count_free_variables(&none_base) > 1 {
            // Same latest variable but compound has extra vars → monomial first
            return if a_has_pairs {
              std::cmp::Ordering::Less
            } else {
              std::cmp::Ordering::Greater
            };
          }
        }
        let none_earliest = extract_earliest_variable(&none_base);
        if let (Some(pv), Some(nv)) = (&pair_earliest, &none_earliest)
          && plus_var_name_cmp(nv, pv).is_lt()
        {
          // All non-pair variables < monomial's → non-pair first
          return if a_has_pairs {
            std::cmp::Ordering::Greater
          } else {
            std::cmp::Ordering::Less
          };
        }
      }
      // Fall back: pair term sorts first (before the non-pair term).
      // This is consistent with the "no free vars → non-pair first"
      // early return above: constants are the only terms that sort
      // before polynomials; all other non-pair terms sort after.
      // Using a simple consistent rule here prevents transitivity
      // violations that occur when canonical comparison disagrees
      // with the early returns above.
      return if a_has_pairs {
        std::cmp::Ordering::Less
      } else {
        std::cmp::Ordering::Greater
      };
    }
    // When both terms lack polynomial pairs, sort purely numeric
    // constants before non-constant terms. This mirrors the
    // asymmetric block's "numeric constant → non-pair first" rule
    // and prevents transitivity cycles: without it, a constant C,
    // a polynomial P, and a non-pair term T with free vars can form
    // C < P (asymmetric), T > P (asymmetric fallback), C > T
    // (canonical), violating C < P < T ↔ C < T.
    if !a_has_pairs && !b_has_pairs && pa == 0 {
      let a_const = is_numeric_constant(&base_a);
      let b_const = is_numeric_constant(&base_b);
      // Named-constant monomials (Pi, E, …) sort alphabetically against
      // free-variable terms instead of leading unconditionally.
      if a_const != b_const {
        let (cbase, obase, a_is_const) = if a_const {
          (&base_a, &base_b, true)
        } else {
          (&base_b, &base_a, false)
        };
        if let Some(cname) = constant_symbol_name(cbase)
          && let Some(ov) = extract_earliest_variable(obase)
        {
          let ord =
            crate::functions::list_helpers_ast::rendered_form_order(cname, &ov);
          if ord != 0 {
            let const_first = ord > 0;
            return if const_first == a_is_const {
              std::cmp::Ordering::Less
            } else {
              std::cmp::Ordering::Greater
            };
          }
        }
      }
      if a_const && !b_const {
        return std::cmp::Ordering::Less;
      }
      if b_const && !a_const {
        return std::cmp::Ordering::Greater;
      }
    }
    // When both terms lack polynomial pairs, are algebraic (priority 0),
    // and have free variables, compare by earliest variable name
    // (Wolfram sorts by leading variable). Skip for transcendental
    // functions where function-name ordering takes priority.
    // Also skip when both bases are function calls with the same name
    // (e.g. f[x] vs f[h+x]) — structural comparison is more accurate there.
    let same_fn_head = matches!(
      (&base_a, &base_b),
      (Expr::FunctionCall { name: na, .. }, Expr::FunctionCall { name: nb, .. }) if na == nb
    );
    if !a_has_pairs && !b_has_pairs && pa == 0 && pb == 0 && !same_fn_head {
      let a_var = extract_earliest_variable(&base_a);
      let b_var = extract_earliest_variable(&base_b);
      if let (Some(av), Some(bv)) = (&a_var, &b_var) {
        let cmp = av.cmp(bv);
        if cmp != std::cmp::Ordering::Equal {
          return cmp;
        }
      }
    }
    // When both terms are transcendental (priority >= 1) and lack polynomial pairs,
    // compare by primary function name. With matching primary names,
    // sort by:
    // (a) number of distinct transcendental factors (ascending — `Cos[x]^2`
    //     before `Cos[x]*Sin[x]`),
    // (b) exponent of the primary function (ascending — `2*a*Sin[x]`
    //     before `Sin[x]^2`),
    // (c) polynomial degree among the non-transcendental factors.
    if !a_has_pairs && !b_has_pairs && pa >= 1 && pb >= 1 {
      let fn_a = extract_primary_fn_name(&base_a);
      let fn_b = extract_primary_fn_name(&base_b);
      if let (Some(ref na), Some(ref nb)) = (fn_a, fn_b) {
        let cmp =
          match crate::functions::list_helpers_ast::rendered_form_order(na, nb)
          {
            0 => std::cmp::Ordering::Equal,
            ord if ord > 0 => std::cmp::Ordering::Less,
            _ => std::cmp::Ordering::Greater,
          };
        if cmp != std::cmp::Ordering::Equal {
          return cmp;
        }
        // Tie-break by number of distinct trig factors (fewer first).
        let trig_a = count_distinct_trig_factors(&base_a);
        let trig_b = count_distinct_trig_factors(&base_b);
        let cmp = trig_a.cmp(&trig_b);
        if cmp != std::cmp::Ordering::Equal {
          return cmp;
        }
        // Same trig-factor count: compare exponents reverse-lex over trig
        // function names (Wolfram treats trig functions like polynomial
        // variables). Use the alphabetically-last trig present, ascending.
        // Examples:
        //   `a*Sin[x]` (Sin^1) before `Sin[x]^2` (Sin^2) — same single trig.
        //   `Cos[x]^3*Sin[x]` (Sin^1) before `Cos[x]*Sin[x]^3` (Sin^3) —
        //   sorted by Sin exponent ascending despite higher Cos exponent.
        let last_trig = {
          let mut names: Vec<String> = extract_trig_factors(&base_a)
            .into_iter()
            .map(|(n, _, _)| n)
            .chain(extract_trig_factors(&base_b).into_iter().map(|(n, _, _)| n))
            .collect();
          names.sort();
          names.dedup();
          names.last().cloned()
        };
        if let Some(last) = last_trig {
          let exp_la = extract_primary_fn_exponent(&base_a, &last);
          let exp_lb = extract_primary_fn_exponent(&base_b, &last);
          let cmp = exp_la
            .partial_cmp(&exp_lb)
            .unwrap_or(std::cmp::Ordering::Equal);
          if cmp != std::cmp::Ordering::Equal {
            return cmp;
          }
        }
        // Fallback: primary-fn exponent ascending.
        let exp_a = extract_primary_fn_exponent(&base_a, na);
        let exp_b = extract_primary_fn_exponent(&base_b, na);
        let cmp = exp_a
          .partial_cmp(&exp_b)
          .unwrap_or(std::cmp::Ordering::Equal);
        if cmp != std::cmp::Ordering::Equal {
          return cmp;
        }
        // Same function: compare by polynomial degree (lower degree first)
        let deg_a = extract_poly_degree_in_product(&base_a);
        let deg_b = extract_poly_degree_in_product(&base_b);
        let cmp = deg_a
          .partial_cmp(&deg_b)
          .unwrap_or(std::cmp::Ordering::Equal);
        if cmp != std::cmp::Ordering::Equal {
          return cmp;
        }
        // For products of transcendental functions (e.g. Cos[b]*Sin[a] vs
        // Cos[a]*Sin[b]), Wolfram sorts by the highest-alphabetical trig factor
        // first, then by argument, then by exponent.
        let cmp = compare_trig_products(&base_a, &base_b);
        if cmp != std::cmp::Ordering::Equal {
          return cmp;
        }
      }
    }
    // For Times terms with complex-number-literal coefficients (e.g. (1+I)*f[x]),
    // compare by the non-coefficient part first, matching Wolfram's behavior.
    if let (Some(stripped_a), Some(stripped_b)) = (
      strip_complex_literal_coeff(&base_a),
      strip_complex_literal_coeff(&base_b),
    ) {
      let cmp = compare_expr_canonical(&stripped_a, &stripped_b);
      if cmp != std::cmp::Ordering::Equal {
        return cmp;
      }
    }
    // When one term is a Times-product containing a `FunctionCall[..]`
    // factor whose head matches the other term's `FunctionCall` head,
    // compare via that shared FunctionCall factor instead of falling
    // back to type-tag comparison. Matches Wolfram's `C[1] + a*C[2]`
    // ordering (C[1] first, since C[1] < C[2]).
    let cmp = compare_via_shared_fn_call_factor(&base_a, &base_b);
    if cmp != std::cmp::Ordering::Equal {
      return cmp;
    }
    // Fall back: try structural comparison of function call arguments,
    // then string comparison for non-polynomial terms.
    // This ensures e.g. Log[1 - x] sorts before Log[1 + x] to match Wolfram.
    let cmp = compare_expr_canonical(&base_a, &base_b);
    if cmp != std::cmp::Ordering::Equal {
      return cmp;
    }
    let sa = term_sort_key(a);
    let sb = term_sort_key(b);
    let cmp = sa.cmp(&sb);
    if cmp != std::cmp::Ordering::Equal {
      return cmp;
    }
    // Tiebreaker: positive coefficients before negative
    let (coeff_a, _) = decompose_term(a);
    let (coeff_b, _) = decompose_term(b);
    coeff_a.is_negative().cmp(&coeff_b.is_negative())
  }
}

/// Collect each FunctionCall factor of a Times product (or the expression
/// itself if it isn't a Times). Used by [`compare_via_shared_fn_call_factor`]
/// so that `(-1)^n*C[2]` exposes its `C[2]` factor for matching against a
/// peer `C[1]` term in canonical Plus ordering.
fn collect_fn_call_factors(e: &Expr) -> Vec<&Expr> {
  let mut out = Vec::new();
  fn walk<'a>(e: &'a Expr, out: &mut Vec<&'a Expr>) {
    match e {
      Expr::FunctionCall { name, args } if name == "Times" => {
        for arg in args {
          walk(arg, out);
        }
      }
      Expr::BinaryOp {
        op: BinaryOperator::Times,
        left,
        right,
      } => {
        walk(left, out);
        walk(right, out);
      }
      Expr::FunctionCall { .. } => out.push(e),
      _ => {}
    }
  }
  walk(e, &mut out);
  out
}

/// When one Plus term is a Times-product containing a `FunctionCall[..]`
/// factor whose head matches the other Plus term's `FunctionCall` head,
/// compare them via that shared factor. Returns `Equal` if the rule
/// doesn't apply.
///
/// E.g. comparing `a*C[2]` vs `C[1]`: the Times product carries `C[2]`,
/// and the bare term is `C[1]` — both share head `"C"`, so we recurse on
/// `C[2]` vs `C[1]` (yielding `Greater`, i.e. `C[1]` sorts first).
fn compare_via_shared_fn_call_factor(a: &Expr, b: &Expr) -> std::cmp::Ordering {
  fn try_match<'a>(
    times_term: &'a Expr,
    bare_call: &'a Expr,
  ) -> Option<&'a Expr> {
    let Expr::FunctionCall {
      name: bare_name, ..
    } = bare_call
    else {
      return None;
    };
    let factors = collect_fn_call_factors(times_term);
    factors.into_iter().find(
      |f| matches!(f, Expr::FunctionCall { name, .. } if name == bare_name),
    )
  }
  // Two sums compare as Sort orders them, from their last terms:
  // `(1 - 2*a)/9 + (1 + a)/3`.
  let cmp_factor = |x: &Expr, y: &Expr| {
    let is_sum =
      |e: &Expr| matches!(e, Expr::FunctionCall { name, .. } if name == "Plus");
    if is_sum(x) && is_sum(y) {
      crate::functions::list_helpers_ast::sorting::canonical_cmp(x, y)
    } else {
      compare_expr_canonical(x, y)
    }
  };
  if let Some(matching) = try_match(a, b) {
    let cmp = cmp_factor(matching, b);
    if cmp != std::cmp::Ordering::Equal {
      return cmp;
    }
    // The matching factor inside `a` equals the bare term `b`, meaning
    // `a` is `b` decorated with extra factors. Wolfram sorts the bare
    // term first: `C[1] + (-1)^n*C[1]` (not the reverse).
    return std::cmp::Ordering::Greater;
  }
  if let Some(matching) = try_match(b, a) {
    let cmp = cmp_factor(a, matching);
    if cmp != std::cmp::Ordering::Equal {
      return cmp;
    }
    return std::cmp::Ordering::Less;
  }
  std::cmp::Ordering::Equal
}

/// Strip a leading complex-number-literal factor from a Times expression.
/// E.g. Times[(1+I), Sqrt[Pi/2], DiracDelta[w]] → Times[Sqrt[Pi/2], DiracDelta[w]]
/// Returns None if no complex literal is found.
fn strip_complex_literal_coeff(e: &Expr) -> Option<Expr> {
  fn is_complex_literal(e: &Expr) -> bool {
    match e {
      Expr::FunctionCall { name, args } if name == "Plus" => {
        args.iter().all(|a| match a {
          Expr::Integer(_) | Expr::Real(_) => true,
          Expr::Constant(s) if s == "I" => true,
          Expr::FunctionCall { name: tn, args: ta } if tn == "Times" => {
            ta.iter().all(|t| {
              matches!(t, Expr::Integer(_) | Expr::Real(_))
                || matches!(t, Expr::Constant(s) if s == "I")
            })
          }
          _ => false,
        })
      }
      _ => false,
    }
  }

  if let Expr::FunctionCall { name, args } = e
    && name == "Times"
    && args.len() >= 2
    && is_complex_literal(&args[0])
  {
    let rest = &args[1..];
    return Some(if rest.len() == 1 {
      rest[0].clone()
    } else {
      times(rest.to_vec())
    });
  }
  None
}

/// Heads that make an expression arithmetic rather than a "function call"
/// for Plus ordering purposes.
fn is_arithmetic_head(name: &str) -> bool {
  matches!(
    name,
    "Plus"
      | "Times"
      | "Power"
      | "Sqrt"
      | "Rational"
      | "Complex"
      | "Minus"
      | "Subtract"
      | "Divide"
      | "Pattern"
      | "Blank"
      | "BlankSequence"
      | "BlankNullSequence"
      | "Optional"
      | "PatternTest"
      | "Condition"
      | "Alternatives"
      | "HoldPattern"
      | "List"
      | "Sequence"
      | "Underflow"
      | "Overflow"
      | "Interval"
  )
}

/// Head key of a curried call (`Derivative[1][f][x]`) for Plus ordering:
/// Wolfram sorts them after every symbol-headed call, so the key collates
/// after any symbol name.
const CURRIED_HEAD_KEY: &str = "\u{10FFFF}";

/// Wolfram's symbol order on two Plus-term head keys, with curried heads
/// last.
fn call_head_cmp(a: &str, b: &str) -> std::cmp::Ordering {
  match (a == CURRIED_HEAD_KEY, b == CURRIED_HEAD_KEY) {
    (true, true) => std::cmp::Ordering::Equal,
    (true, false) => std::cmp::Ordering::Greater,
    (false, true) => std::cmp::Ordering::Less,
    (false, false) => {
      match crate::functions::list_helpers_ast::rendered_form_order(a, b) {
        0 => std::cmp::Ordering::Equal,
        ord if ord > 0 => std::cmp::Ordering::Less,
        _ => std::cmp::Ordering::Greater,
      }
    }
  }
}

/// Numbers, symbols and constants combined only by sums, products and
/// powers — no function call anywhere inside.
/// `compare_plus_terms` for a numeric multiple of positive powers of sums
/// against a monomial, both free of calls, when the monomial has a symbol
/// the sums lack: `Order` decides. `None` otherwise.
fn sum_power_vs_foreign_monomial_order(
  a: &Expr,
  b: &Expr,
) -> Option<std::cmp::Ordering> {
  fn sums(e: &Expr) -> Vec<Expr> {
    plus_term_factors(std::slice::from_ref(e))
      .iter()
      .filter_map(|f| {
        let (base, exponent) = extract_base_exponent_ref(f.as_ref());
        let positive = match exponent.as_ref() {
          Expr::Integer(n) => *n > 0,
          _ => false,
        };
        (positive
          && matches!(base.as_ref(), Expr::FunctionCall { name, .. } if name == "Plus"))
        .then(|| base.into_owned())
      })
      .collect()
  }
  fn symbols(e: &Expr, out: &mut Vec<String>) {
    match e {
      Expr::Identifier(n) if !out.contains(n) => out.push(n.clone()),
      _ => {
        for c in crate::syntax::expr_children(e) {
          symbols(c, out);
        }
      }
    }
  }
  let one_way = |with_sum: &Expr,
                 monomial: &Expr|
   -> Option<std::cmp::Ordering> {
    if !is_purely_algebraic(with_sum) || !is_purely_algebraic(monomial) {
      return None;
    }
    let sum_bases = sums(with_sum);
    if sum_bases.is_empty() || !sums(monomial).is_empty() {
      return None;
    }
    // Only sums and a number: `(a + x)^2`, `2 (a + b)^2 (c + d)`.
    if plus_term_factors(std::slice::from_ref(with_sum))
      .iter()
      .any(|f| {
        let (base, _) = extract_base_exponent_ref(f.as_ref());
        !matches!(base.as_ref(), Expr::FunctionCall { name, .. } if name == "Plus")
          && !crate::functions::predicate_ast::is_numeric_q(f.as_ref())
      })
    {
      return None;
    }
    if plus_term_factors(std::slice::from_ref(monomial))
      .iter()
      .any(|f| matches!(f.as_ref(), Expr::FunctionCall { name, .. } if name == "Plus"))
    {
      return None;
    }
    let mut in_sums = Vec::new();
    for base in &sum_bases {
      symbols(base, &mut in_sums);
    }
    let mut in_monomial = Vec::new();
    symbols(monomial, &mut in_monomial);
    if in_monomial.iter().all(|v| in_sums.contains(v)) {
      return None;
    }
    match crate::functions::list_helpers_ast::sorting::compare_exprs(
      with_sum, monomial,
    ) {
      1 => Some(std::cmp::Ordering::Less),
      -1 => Some(std::cmp::Ordering::Greater),
      _ => None,
    }
  };
  one_way(a, b).or_else(|| one_way(b, a).map(std::cmp::Ordering::reverse))
}

/// `compare_plus_terms` for two call-free terms whose sum factors (powers
/// included) are the same and not all they hold: by their other factors.
fn shared_sum_factor_order(a: &Expr, b: &Expr) -> Option<std::cmp::Ordering> {
  if !is_purely_algebraic(a) || !is_purely_algebraic(b) {
    return None;
  }
  let is_sum_factor = |f: &Expr| {
    let (base, _) = extract_base_exponent_ref(f);
    matches!(base.as_ref(), Expr::FunctionCall { name, .. } if name == "Plus")
  };
  let split = |e: &Expr| {
    let factors = plus_term_factors(std::slice::from_ref(e));
    let (sums, rest): (Vec<_>, Vec<_>) = factors
      .into_iter()
      .map(std::borrow::Cow::into_owned)
      .partition(|f| is_sum_factor(f));
    (sums, rest)
  };
  let (sums_a, rest_a) = split(a);
  let (sums_b, rest_b) = split(b);
  if sums_a.is_empty()
    || sums_a.len() != sums_b.len()
    || !sums_a
      .iter()
      .zip(&sums_b)
      .all(|(x, y)| crate::evaluator::pattern_matching::expr_equal(x, y))
  {
    return None;
  }
  let cofactor = |rest: Vec<Expr>| match rest.len() {
    0 => Expr::Integer(1),
    1 => rest.into_iter().next().unwrap(),
    _ => Expr::FunctionCall {
      name: "Times".to_string(),
      args: rest.into(),
    },
  };
  let (ca, cb) = (cofactor(rest_a), cofactor(rest_b));
  if crate::functions::predicate_ast::is_numeric_q(&ca)
    && crate::functions::predicate_ast::is_numeric_q(&cb)
  {
    return None;
  }
  let ord = compare_plus_terms(&ca, &cb);
  (ord != std::cmp::Ordering::Equal).then_some(ord)
}

fn is_purely_algebraic(e: &Expr) -> bool {
  match e {
    Expr::Integer(_)
    | Expr::BigInteger(_)
    | Expr::Real(_)
    | Expr::BigFloat(..)
    | Expr::Identifier(_)
    | Expr::Constant(_) => true,
    Expr::FunctionCall { name, args } => {
      matches!(
        name.as_str(),
        "Plus" | "Times" | "Power" | "Sqrt" | "Rational" | "Complex"
      ) && args.iter().all(is_purely_algebraic)
    }
    Expr::BinaryOp { op, left, right } => {
      matches!(
        op,
        BinaryOperator::Plus
          | BinaryOperator::Minus
          | BinaryOperator::Times
          | BinaryOperator::Divide
          | BinaryOperator::Power
      ) && is_purely_algebraic(left)
        && is_purely_algebraic(right)
    }
    Expr::UnaryOp {
      op: UnaryOperator::Minus,
      operand,
    } => is_purely_algebraic(operand),
    _ => false,
  }
}

/// `E^x`, `2^n`, `(-1)^k`: a numeric base with a symbolic exponent. Sorts
/// before polynomial terms and before calls (`E^x + f[x]`, `2^b + x[3]`).
fn is_numeric_base_symbolic_power(e: &Expr) -> bool {
  let (base, exp): (&Expr, &Expr) = match e {
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      left,
      right,
    } => (left, right),
    Expr::FunctionCall { name, args } if name == "Power" && args.len() == 2 => {
      (&args[0], &args[1])
    }
    _ => return false,
  };
  (expr_to_f64(base).is_some() || matches!(base, Expr::Constant(_)))
    && expr_to_f64(exp).is_none()
}

/// The factors of the product of `parts`, with `a/b` read as `a*b^-1`; a
/// non-product is its own single factor. Borrowed where they already exist.
fn plus_term_factors(parts: &[Expr]) -> Vec<Cow<'_, Expr>> {
  fn go<'a>(e: &'a Expr, out: &mut Vec<Cow<'a, Expr>>) {
    match e {
      Expr::FunctionCall { name, args } if name == "Times" => {
        for a in args {
          go(a, out);
        }
      }
      Expr::BinaryOp {
        op: BinaryOperator::Times,
        left,
        right,
      } => {
        go(left, out);
        go(right, out);
      }
      Expr::BinaryOp {
        op: BinaryOperator::Divide,
        left,
        right,
      } => {
        go(left, out);
        out.push(Cow::Owned(pow(right.as_ref().clone(), Expr::Integer(-1))));
      }
      other => out.push(Cow::Borrowed(other)),
    }
  }
  let mut out = Vec::new();
  for part in parts {
    go(part, &mut out);
  }
  out
}

/// A call (or curried call) that is not an arithmetic form.
fn is_bare_call(e: &Expr) -> bool {
  matches!(e, Expr::CurriedCall { .. })
    || matches!(e, Expr::FunctionCall { name, .. } if !is_arithmetic_head(name))
}

/// An evaluated `Derivative[1][f][x]` is stored flat as
/// `Derivative[1, f, x]`; it orders like the curried call it prints as.
fn is_curried_derivative(e: &Expr) -> bool {
  matches!(e, Expr::CurriedCall { .. })
    || matches!(e, Expr::FunctionCall { name, args } if name == "Derivative" && args.len() >= 2)
}

/// Split a factor into its call and exponent: `Sin[x]` → (`Sin[x]`, 1),
/// `Sin[x]^n` → (`Sin[x]`, `n`); `None` for factors that are not calls.
fn call_factor_parts(f: &Expr) -> Option<(&Expr, Cow<'_, Expr>)> {
  match f {
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      left,
      right,
    } => is_bare_call(left).then(|| (left.as_ref(), Cow::Borrowed(&**right))),
    Expr::FunctionCall { name, args } if name == "Power" && args.len() == 2 => {
      is_bare_call(&args[0]).then(|| (&args[0], Cow::Borrowed(&args[1])))
    }
    Expr::FunctionCall { name, .. } if !is_arithmetic_head(name) => {
      Some((f, Cow::Owned(Expr::Integer(1))))
    }
    Expr::CurriedCall { .. } => Some((f, Cow::Owned(Expr::Integer(1)))),
    _ => None,
  }
}

/// Coarse class of an expression in Wolfram's canonical order: numbers,
/// then strings, then symbols, then everything else.
fn wl_order_rank(e: &Expr) -> u8 {
  match e {
    Expr::Integer(_)
    | Expr::BigInteger(_)
    | Expr::Real(_)
    | Expr::BigFloat(..) => 0,
    Expr::FunctionCall { name, args }
      if (name == "Rational" || name == "Complex") && args.len() == 2 =>
    {
      0
    }
    Expr::String(_) => 1,
    Expr::Identifier(_) | Expr::Constant(_) => 2,
    _ => 3,
  }
}

/// Sums, products, powers and their atoms: the expressions Wolfram
/// compares as polynomials.
fn wl_poly_like(e: &Expr) -> bool {
  match e {
    Expr::Integer(_)
    | Expr::BigInteger(_)
    | Expr::Real(_)
    | Expr::BigFloat(..)
    | Expr::Identifier(_)
    | Expr::Constant(_) => true,
    Expr::FunctionCall { name, args } => {
      matches!(name.as_str(), "Plus" | "Times" | "Power")
        || ((name == "Rational" || name == "Complex") && args.len() == 2)
    }
    Expr::BinaryOp { op, .. } => matches!(
      op,
      BinaryOperator::Plus
        | BinaryOperator::Minus
        | BinaryOperator::Times
        | BinaryOperator::Divide
        | BinaryOperator::Power
    ),
    Expr::UnaryOp {
      op: UnaryOperator::Minus,
      ..
    } => true,
    _ => false,
  }
}

/// The summands of a sum (a non-sum is its own single summand).
fn wl_summands(e: &Expr) -> Vec<Cow<'_, Expr>> {
  fn go<'a>(e: &'a Expr, out: &mut Vec<Cow<'a, Expr>>) {
    match e {
      Expr::FunctionCall { name, args } if name == "Plus" => {
        for a in args {
          go(a, out);
        }
      }
      Expr::BinaryOp {
        op: BinaryOperator::Plus,
        left,
        right,
      } => {
        go(left, out);
        go(right, out);
      }
      Expr::BinaryOp {
        op: BinaryOperator::Minus,
        left,
        right,
      } => {
        go(left, out);
        out.push(Cow::Owned(times2(
          Expr::Integer(-1),
          right.as_ref().clone(),
        )));
      }
      other => out.push(Cow::Borrowed(other)),
    }
  }
  let mut out = Vec::new();
  go(e, &mut out);
  out
}

/// A product's numeric coefficient (as a machine number, for ordering
/// only) and its remaining non-numeric factors in canonical order; a bare
/// number has no factors at all. The factors are re-sorted here rather than
/// taken as stored, so "the last factor" means the same thing on both sides
/// of a comparison even where Woxi's own `Times` order strays from Wolfram's.
/// A product of symbols and one power of a sum (any exponent but 1) that
/// mentions none of them, with a numeric coefficient at most:
/// `-(a/(1 + c))`, `z Sqrt[1 + c]`. Not `x/(1 + x)`, `(a + b)/(1 + c)`.
/// `Sort` order for a term with a factor `sum^(-n)` against a term free of
/// sums; `None` for any other pair.
fn quotient_over_sum_vs_sum_free_order(
  a: &Expr,
  b: &Expr,
) -> Option<std::cmp::Ordering> {
  fn contains_sum(e: &Expr) -> bool {
    match e {
      Expr::FunctionCall { name, args } => {
        name == "Plus" || args.iter().any(contains_sum)
      }
      Expr::BinaryOp {
        op: BinaryOperator::Plus | BinaryOperator::Minus,
        ..
      } => true,
      Expr::BinaryOp { left, right, .. } => {
        contains_sum(left) || contains_sum(right)
      }
      Expr::UnaryOp { operand, .. } => contains_sum(operand),
      _ => false,
    }
  }
  fn over_sum(e: &Expr) -> bool {
    let (_, factors) = wl_coeff_and_factors(e);
    factors.len() > 1
      && factors.iter().any(|f| {
        let (base, exp) = wl_base_exp(f);
        contains_sum(base) && matches!(exp.as_ref(), Expr::Integer(k) if *k < 0)
      })
  }
  // Numbers and bare symbols keep their own rules (and `Sort` itself still
  // misplaces a symbol against `1/(E^x*(1 + E^x))`).
  let excluded = |e: &Expr| {
    crate::functions::predicate_ast::is_numeric_q(e)
      || matches!(e, Expr::Identifier(_))
  };
  if excluded(a) || excluded(b) {
    return None;
  }
  let applies =
    (over_sum(a) && !contains_sum(b)) || (over_sum(b) && !contains_sum(a));
  if !applies {
    return None;
  }
  let order = crate::functions::list_helpers_ast::sorting::canonical_cmp(a, b);
  (order != std::cmp::Ordering::Equal).then_some(order)
}

fn symbols_times_power_of_sum(e: &Expr) -> bool {
  if !algebraic_only(e) {
    return false;
  }
  let (_, factors) = wl_coeff_and_factors(e);
  let is_sum = |e: &Expr| {
    matches!(e, Expr::FunctionCall { name, args } if name == "Plus" && args.len() >= 2)
      || matches!(
        e,
        Expr::BinaryOp {
          op: BinaryOperator::Plus | BinaryOperator::Minus,
          ..
        }
      )
  };
  let mut sum_base: Option<Expr> = None;
  let mut symbols: Vec<&Expr> = Vec::new();
  for f in &factors {
    let f: &Expr = f;
    if matches!(f, Expr::Identifier(_)) {
      symbols.push(f);
      continue;
    }
    let (base, exp) = wl_base_exp(f);
    if sum_base.is_some()
      || !is_sum(base)
      || matches!(exp.as_ref(), Expr::Integer(1))
    {
      return false;
    }
    sum_base = Some(base.clone());
  }
  let Some(base) = sum_base else {
    return false;
  };
  !symbols.is_empty()
    && symbols.iter().all(|sym| {
      !crate::functions::polynomial_ast::solve::expr_contains_expr(&base, sym)
    })
    && algebraic_only(&base)
}

/// Whether `a` and `b` are algebraic products that both carry the same
/// power of a sum (exponent other than 1) and otherwise differ.
fn same_power_of_sum(a: &Expr, b: &Expr) -> bool {
  let power_of_sum = |e: &Expr| -> Option<Expr> {
    if !algebraic_only(e) {
      return None;
    }
    let (_, factors) = wl_coeff_and_factors(e);
    let powers: Vec<&Expr> = factors
      .iter()
      .map(|f| -> &Expr { f })
      .filter(|f| {
        let (base, exp) = wl_base_exp(f);
        let sum = matches!(base, Expr::FunctionCall { name, args }
          if name == "Plus" && args.len() >= 2)
          || matches!(
            base,
            Expr::BinaryOp {
              op: BinaryOperator::Plus | BinaryOperator::Minus,
              ..
            }
          );
        sum && !matches!(exp.as_ref(), Expr::Integer(1))
      })
      .collect();
    match powers.as_slice() {
      [p] if factors.len() >= 2 => Some((*p).clone()),
      _ => None,
    }
  };
  match (power_of_sum(a), power_of_sum(b)) {
    (Some(pa), Some(pb)) => {
      crate::evaluator::pattern_matching::expr_equal(&pa, &pb)
    }
    _ => false,
  }
}

/// Built only from numbers, symbols and Plus/Times/Power/Rational.
fn algebraic_only(e: &Expr) -> bool {
  match e {
    Expr::Integer(_) | Expr::BigInteger(_) | Expr::Real(_) => true,
    // The imaginary unit counts as a number to Plus (complex terms lead).
    Expr::Identifier(name) => name != "I",
    Expr::FunctionCall { name, args } => {
      matches!(name.as_str(), "Plus" | "Times" | "Power" | "Rational")
        && args.iter().all(algebraic_only)
    }
    Expr::BinaryOp { left, right, .. } => {
      algebraic_only(left) && algebraic_only(right)
    }
    Expr::UnaryOp { operand, .. } => algebraic_only(operand),
    _ => false,
  }
}

fn wl_coeff_and_factors(e: &Expr) -> (f64, Vec<Cow<'_, Expr>>) {
  let (coeff, base) = decompose_term_ref(e);
  let mut c = coeff.to_f64();
  let mut factors = Vec::new();
  for f in plus_term_factors(base) {
    match expr_to_f64(&f) {
      Some(v) => c *= v,
      None => factors.push(f),
    }
  }
  let key = std::ptr::from_ref::<Expr>(e) as usize;
  let cached = PLUS_TERM_FACTOR_ORDER.with(|m| match m.borrow().get(&key) {
    Some(Some(order)) if order.len() == factors.len() => {
      Some(Some(order.clone()))
    }
    Some(_) => Some(None),
    None => None,
  });
  if let Some(order) = cached {
    // A term of the sum being sorted: its factors are ordered once.
    let order = order.unwrap_or_else(|| {
      let mut order: Vec<usize> = (0..factors.len()).collect();
      order.sort_by(|&i, &j| wl_arg_order(&factors[i], &factors[j]));
      PLUS_TERM_FACTOR_ORDER.with(|m| {
        m.borrow_mut().insert(key, Some(order.clone()));
      });
      order
    });
    let mut slots: Vec<Option<Cow<'_, Expr>>> =
      factors.into_iter().map(Some).collect();
    let factors = order
      .into_iter()
      .map(|i| slots[i].take().expect("factor order is a permutation"))
      .collect();
    (c, factors)
  } else {
    factors.sort_by(|a, b| wl_arg_order(a, b));
    (c, factors)
  }
}

type FactorOrderMemo = std::collections::HashMap<usize, Option<Vec<usize>>>;

thread_local! {
  /// While a sum's terms are sorted, the canonical order of each term's
  /// factors (`wl_coeff_and_factors`), keyed by the term's address: every
  /// comparison of the sort asks for it again, and sorting the factors was
  /// most of the cost of ordering a large expansion. Only the terms being
  /// sorted are registered (their addresses stay put for the sort), so a
  /// temporary built during a comparison is never mistaken for one.
  static PLUS_TERM_FACTOR_ORDER: std::cell::RefCell<FactorOrderMemo> =
    std::cell::RefCell::new(FactorOrderMemo::new());
}

/// Run `sort` with the factor orders of `terms` memoized (see
/// `PLUS_TERM_FACTOR_ORDER`); a nested sort keeps its own.
fn with_plus_term_factor_memo<R>(
  terms: &[Expr],
  sort: impl FnOnce() -> R,
) -> R {
  struct Restore(Option<FactorOrderMemo>);
  impl Drop for Restore {
    fn drop(&mut self) {
      if let Some(previous) = self.0.take() {
        PLUS_TERM_FACTOR_ORDER.with(|m| *m.borrow_mut() = previous);
      }
    }
  }
  struct RestoreRest(
    Option<
      std::collections::HashMap<(usize, usize), Option<std::rc::Rc<Expr>>>,
    >,
  );
  impl Drop for RestoreRest {
    fn drop(&mut self) {
      if let Some(previous) = self.0.take() {
        PLUS_TERM_REST.with(|m| *m.borrow_mut() = previous);
      }
    }
  }
  let registered: FactorOrderMemo = terms
    .iter()
    .map(|t| (std::ptr::from_ref::<Expr>(t) as usize, None))
    .collect();
  // Declared after it, the kept rests are restored (and freed) first; their
  // addresses stay keys of the factor-order memo only until it is restored
  // right after, with no lookup in between.
  let _restore = Restore(Some(
    PLUS_TERM_FACTOR_ORDER
      .with(|m| std::mem::replace(&mut *m.borrow_mut(), registered)),
  ));
  let _restore_rest = RestoreRest(Some(
    PLUS_TERM_REST.with(|m| std::mem::take(&mut *m.borrow_mut())),
  ));
  sort()
}

/// Whether a Plus term is a `Part` or a product or power with one as a
/// factor or base (`3*x[[1]]`, `x[[1]]^2`).
fn term_has_top_level_part(term: &Expr) -> bool {
  match term {
    Expr::Part { .. } => true,
    Expr::FunctionCall { name, args } if name == "Times" => {
      args.iter().any(term_has_top_level_part)
    }
    Expr::FunctionCall { name, args } if name == "Power" && args.len() == 2 => {
      term_has_top_level_part(&args[0])
    }
    Expr::BinaryOp {
      op: BinaryOperator::Times | BinaryOperator::Divide,
      left,
      right,
    } => term_has_top_level_part(left) || term_has_top_level_part(right),
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      left,
      ..
    } => term_has_top_level_part(left),
    Expr::UnaryOp {
      op: UnaryOperator::Minus,
      operand,
    } => term_has_top_level_part(operand),
    _ => false,
  }
}

/// A Plus term with the `Part`s `term_has_top_level_part` finds spelled as
/// the `Part[a, i, …]` calls they are.
fn top_level_parts_as_calls(term: &Expr) -> Expr {
  if !term_has_top_level_part(term) {
    return term.clone();
  }
  match term {
    Expr::Part { .. } => {
      crate::functions::list_helpers_ast::sorting::slot_as_call(term)
        .unwrap_or_else(|| term.clone())
    }
    Expr::FunctionCall { name, args } => Expr::FunctionCall {
      name: name.clone(),
      args: args.iter().map(top_level_parts_as_calls).collect(),
    },
    Expr::BinaryOp { op, left, right } => Expr::BinaryOp {
      op: *op,
      left: Box::new(top_level_parts_as_calls(left)),
      right: Box::new(top_level_parts_as_calls(right)),
    },
    Expr::UnaryOp { op, operand } => Expr::UnaryOp {
      op: *op,
      operand: Box::new(top_level_parts_as_calls(operand)),
    },
    other => other.clone(),
  }
}

/// Base and exponent of a factor (`x` → (`x`, 1)).
fn wl_base_exp(f: &Expr) -> (&Expr, Cow<'_, Expr>) {
  match f {
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      left,
      right,
    } => (left, Cow::Borrowed(right)),
    Expr::FunctionCall { name, args } if name == "Power" && args.len() == 2 => {
      (&args[0], Cow::Borrowed(&args[1]))
    }
    other => (other, Cow::Owned(Expr::Integer(1))),
  }
}

/// Wolfram's canonical order (`Order`, as `Sort` uses it) on two call
/// arguments, as far as Plus-term ordering needs it: numbers, then strings,
/// then symbols, then compound expressions. Sums and products compare as
/// polynomials from their last (highest) term — `a*b < a + b < c`,
/// `-1 + x < x < 1 + x < x + y`, `x < 2*x < x^2` — and calls by head, then
/// arity, then arguments left to right (`f[x] < f[y] < f[x, x]`). All
/// wolframscript-verified (`h[a*b] + h[c]`, `Log[-1 + x] + Log[x]`,
/// `f[2*x] + f[1 + x]`, `Conjugate[a*b] + 2*Conjugate[c]`).
pub(super) fn wl_arg_order(a: &Expr, b: &Expr) -> std::cmp::Ordering {
  wl_arg_order_pass(a, b, false)
}

fn wl_arg_order_pass(
  a: &Expr,
  b: &Expr,
  shape_only: bool,
) -> std::cmp::Ordering {
  use std::cmp::Ordering;
  let (ra, rb) = (wl_order_rank(a), wl_order_rank(b));
  let compound_poly = |e: &Expr| wl_order_rank(e) == 3 && wl_poly_like(e);
  // A sum, product or power against anything but a number compares as a
  // polynomial, with calls as atoms: `-x < x`, `a*b < c`, `Log[x] < 1 + Log[x]`.
  if ra.min(rb) >= 2 && (compound_poly(a) || compound_poly(b)) {
    let o = wl_shape_order(a, b);
    if o != Ordering::Equal || shape_only {
      return o;
    }
    return wl_full_order(a, b);
  }
  if ra != rb {
    return ra.cmp(&rb);
  }
  let by_name = |x: &str, y: &str| -> Ordering {
    match crate::functions::list_helpers_ast::rendered_form_order(x, y) {
      0 => Ordering::Equal,
      o if o > 0 => Ordering::Less,
      _ => Ordering::Greater,
    }
  };
  let args_order = |xa: &[Expr], xb: &[Expr]| -> Ordering {
    xa.len().cmp(&xb.len()).then_with(|| {
      xa.iter()
        .zip(xb.iter())
        .map(|(x, y)| wl_arg_order_pass(x, y, shape_only))
        .find(|o| *o != Ordering::Equal)
        .unwrap_or(Ordering::Equal)
    })
  };
  match ra {
    0 => {
      let (Some(x), Some(y)) = (expr_to_f64(a), expr_to_f64(b)) else {
        return compare_expr_canonical(a, b);
      };
      x.partial_cmp(&y).unwrap_or(Ordering::Equal)
    }
    1 | 2 => match (a, b) {
      // A symbol outside any context prints as its name; skip rendering it.
      (Expr::Identifier(x), Expr::Identifier(y))
        if !x.contains('`') && !y.contains('`') =>
      {
        by_name(x, y)
      }
      _ => by_name(&expr_to_string(a), &expr_to_string(b)),
    },
    _ => match (a, b) {
      (
        Expr::FunctionCall { name: na, args: xa },
        Expr::FunctionCall { name: nb, args: xb },
      ) => by_name(na, nb).then_with(|| args_order(xa, xb)),
      (Expr::FunctionCall { .. }, Expr::CurriedCall { .. }) => Ordering::Less,
      (Expr::CurriedCall { .. }, Expr::FunctionCall { .. }) => {
        Ordering::Greater
      }
      (
        Expr::CurriedCall { func: fa, args: xa },
        Expr::CurriedCall { func: fb, args: xb },
      ) => {
        wl_arg_order_pass(fa, fb, shape_only).then_with(|| args_order(xa, xb))
      }
      (Expr::List(xa), Expr::List(xb)) => args_order(xa, xb),
      _ => compare_expr_canonical(a, b),
    },
  }
}

/// Numeric exponent of a factor's base, if concrete.
fn wl_poly_exponent(f: &Expr) -> Cow<'_, Expr> {
  wl_base_exp(f).1
}

/// First pass of the polynomial comparison behind `wl_arg_order`: the
/// *shapes* of two polynomials — summands from the last, then the bases of
/// a monomial's factors from the last — ignoring exponents and numeric
/// coefficients. A leftover summand on the longer side sorts it first only
/// when that summand is a negative number (`-1 + x < x < 1 + x`,
/// `b + c < a + b + c`, `2*x < 1 + x`, `x^2 < 1 + x`).
fn wl_shape_order(a: &Expr, b: &Expr) -> std::cmp::Ordering {
  use std::cmp::Ordering;
  let sa = wl_summands(a);
  let sb = wl_summands(b);
  if sa.len() > 1 || sb.len() > 1 {
    // A product whose factors are exactly the other side's summands sorts
    // first: `a*b < a + b`, `a*x < a + x`.
    let product_of_summands = |prod: &Expr, terms: &[Cow<Expr>]| -> bool {
      let (coeff, factors) = wl_coeff_and_factors(prod);
      coeff == 1.0
        && factors.len() == terms.len()
        && factors
          .iter()
          .zip(terms.iter())
          .all(|(f, t)| wl_arg_order(f, t) == Ordering::Equal)
    };
    if sa.len() == 1 && product_of_summands(&sa[0], &sb) {
      return Ordering::Less;
    }
    if sb.len() == 1 && product_of_summands(&sb[0], &sa) {
      return Ordering::Greater;
    }
    for (x, y) in sa.iter().rev().zip(sb.iter().rev()) {
      let o = wl_shape_order(x, y);
      if o != Ordering::Equal {
        return o;
      }
    }
    return match sa.len().cmp(&sb.len()) {
      Ordering::Equal => Ordering::Equal,
      Ordering::Less => {
        let leftover = &sb[sb.len() - sa.len() - 1];
        if expr_to_f64(leftover).is_some_and(|v| v < 0.0) {
          Ordering::Greater
        } else {
          Ordering::Less
        }
      }
      Ordering::Greater => {
        let leftover = &sa[sa.len() - sb.len() - 1];
        if expr_to_f64(leftover).is_some_and(|v| v < 0.0) {
          Ordering::Less
        } else {
          Ordering::Greater
        }
      }
    };
  }
  let (ca, fa) = wl_coeff_and_factors(a);
  let (cb, fb) = wl_coeff_and_factors(b);
  for (x, y) in fa.iter().rev().zip(fb.iter().rev()) {
    let (base_x, _) = wl_base_exp(x);
    let (base_y, _) = wl_base_exp(y);
    let o = wl_base_order(base_x, base_y, wl_shape_order);
    if o != Ordering::Equal {
      return o;
    }
  }
  let o = fa.len().cmp(&fb.len());
  if o != Ordering::Equal {
    return o;
  }
  // The sign of a monomial is part of its shape (`1 - x < x`, `-x < x`);
  // its magnitude is not (`2*x < 1 + x`, but `x < 2*x`).
  (ca < 0.0).cmp(&(cb < 0.0)).reverse()
}

/// Second pass: two polynomials of the same shape order by exponents from
/// the last factor, then by numeric coefficient (`x < x^2`, `-x < x < 2*x`).
fn wl_full_order(a: &Expr, b: &Expr) -> std::cmp::Ordering {
  use std::cmp::Ordering;
  let sa = wl_summands(a);
  let sb = wl_summands(b);
  if sa.len() > 1 || sb.len() > 1 {
    for (x, y) in sa.iter().rev().zip(sb.iter().rev()) {
      let o = wl_full_order(x, y);
      if o != Ordering::Equal {
        return o;
      }
    }
    return Ordering::Equal;
  }
  let (ca, fa) = wl_coeff_and_factors(a);
  let (cb, fb) = wl_coeff_and_factors(b);
  for (x, y) in fa.iter().rev().zip(fb.iter().rev()) {
    let (base_x, _) = wl_base_exp(x);
    let (base_y, _) = wl_base_exp(y);
    let o = wl_base_order(base_x, base_y, wl_full_order);
    if o != Ordering::Equal {
      return o;
    }
    let o = compare_call_exponents(&wl_poly_exponent(x), &wl_poly_exponent(y));
    if o != Ordering::Equal {
      return o;
    }
  }
  ca.partial_cmp(&cb).unwrap_or(Ordering::Equal)
}

/// Order two factor bases: compound polynomials by the given pass, atoms
/// and calls by `wl_arg_order`.
fn wl_base_order(
  a: &Expr,
  b: &Expr,
  poly_pass: fn(&Expr, &Expr) -> std::cmp::Ordering,
) -> std::cmp::Ordering {
  let compound_poly = |e: &Expr| wl_order_rank(e) == 3 && wl_poly_like(e);
  if compound_poly(a) || compound_poly(b) {
    if wl_order_rank(a).min(wl_order_rank(b)) < 2 {
      return wl_order_rank(a).cmp(&wl_order_rank(b));
    }
    poly_pass(a, b)
  } else {
    wl_arg_order(a, b)
  }
}

/// Exponents compare numerically, numeric before symbolic, symbolic ones
/// canonically: `Sin[x] + Sin[x]^2 + Sin[x]^m + Sin[x]^n`.
fn compare_call_exponents(a: &Expr, b: &Expr) -> std::cmp::Ordering {
  match (expr_to_f64(a), expr_to_f64(b)) {
    (Some(x), Some(y)) => {
      x.partial_cmp(&y).unwrap_or(std::cmp::Ordering::Equal)
    }
    (Some(_), None) => std::cmp::Ordering::Less,
    (None, Some(_)) => std::cmp::Ordering::Greater,
    (None, None) => wl_arg_order(a, b),
  }
}

/// Order two call factors as Wolfram's canonical `Times` does: by head,
/// then by the call itself (its arguments), then by exponent.
fn compare_call_factors(
  (ca, ea): &(&Expr, Cow<Expr>),
  (cb, eb): &(&Expr, Cow<Expr>),
) -> std::cmp::Ordering {
  let ha = plus_term_call_head(ca).unwrap_or_default();
  let hb = plus_term_call_head(cb).unwrap_or_default();
  call_head_cmp(ha, hb)
    .then_with(|| {
      crate::functions::list_helpers_ast::sorting::canonical_cmp(ca, cb)
    })
    .then_with(|| compare_call_exponents(ea, eb))
}

/// The index of the last call factor of a call-led term base, given as its
/// factors.
fn last_call_factor(factors: &[Cow<Expr>]) -> Option<usize> {
  let mut last: Option<(usize, (&Expr, Cow<Expr>))> = None;
  for (i, f) in factors.iter().enumerate() {
    if let Some(parts) = call_factor_parts(f)
      && !last
        .as_ref()
        .is_some_and(|(_, l)| compare_call_factors(&parts, l).is_lt())
    {
      last = Some((i, parts));
    }
  }
  last.map(|(i, _)| i)
}

/// The product of `factors` other than the one at `skip`, if any.
fn product_without(factors: &[Cow<Expr>], skip: usize) -> Option<Expr> {
  let mut rest: Vec<Expr> = factors
    .iter()
    .enumerate()
    .filter(|&(i, _)| i != skip)
    .map(|(_, f)| f.as_ref().clone())
    .collect();
  match rest.len() {
    0 => None,
    1 => rest.pop(),
    _ => Some(times(rest)),
  }
}

/// Wolfram orders two call-led Plus terms (`Sin[x]`, `x*Log[x]`,
/// `f[x]^2*g[x]`, `Derivative[1][f][x]`) from their last factor: by head
/// name, then by that call's arguments, then by its exponent, and only
/// then by the remaining factors — `Cos[b]*Sin[a] + Sin[a]^2`,
/// `Sin[a] + x*Sin[b]`, `x*Sin[a] + y*Sin[a]`, `Sin[x] + Sin[x]/x`.
/// `None` when either term is not call-led or the two are tied.
fn call_led_order(a: &Expr, b: &Expr) -> Option<std::cmp::Ordering> {
  let (_, base_a) = decompose_term_ref(a);
  let (_, base_b) = decompose_term_ref(b);
  let ha = plus_term_call_head_of(base_a)?;
  let hb = plus_term_call_head_of(base_b)?;
  let ord = call_head_cmp(ha, hb);
  if ord != std::cmp::Ordering::Equal {
    return Some(ord);
  }
  let factors_a = plus_term_factors(base_a);
  let factors_b = plus_term_factors(base_b);
  let ia = last_call_factor(&factors_a)?;
  let ib = last_call_factor(&factors_b)?;
  let ord = compare_call_factors(
    &call_factor_parts(&factors_a[ia])?,
    &call_factor_parts(&factors_b[ib])?,
  );
  if ord != std::cmp::Ordering::Equal {
    return Some(ord);
  }
  match (
    term_product_without(a, &factors_a, ia),
    term_product_without(b, &factors_b, ib),
  ) {
    (None, None) => None,
    (None, Some(_)) => Some(std::cmp::Ordering::Less),
    (Some(_), None) => Some(std::cmp::Ordering::Greater),
    (Some(ra), Some(rb)) => {
      let ord =
        crate::functions::list_helpers_ast::sorting::canonical_cmp(&ra, &rb);
      (ord != std::cmp::Ordering::Equal).then_some(ord)
    }
  }
}

thread_local! {
  /// `product_without` of a term of the sum being sorted, kept for the sort
  /// (see `PLUS_TERM_FACTOR_ORDER`): its address then stays put, so its own
  /// factor order is memoized too.
  static PLUS_TERM_REST: std::cell::RefCell<
    std::collections::HashMap<(usize, usize), Option<std::rc::Rc<Expr>>>,
  > = std::cell::RefCell::new(std::collections::HashMap::new());
}

/// `product_without(factors, skip)` of the Plus term `term`, memoized while
/// `term` is one of the terms being sorted.
fn term_product_without(
  term: &Expr,
  factors: &[Cow<Expr>],
  skip: usize,
) -> Option<std::rc::Rc<Expr>> {
  let address = std::ptr::from_ref::<Expr>(term) as usize;
  let registered =
    PLUS_TERM_FACTOR_ORDER.with(|m| m.borrow().contains_key(&address));
  if !registered {
    return product_without(factors, skip).map(std::rc::Rc::new);
  }
  if let Some(rest) =
    PLUS_TERM_REST.with(|m| m.borrow().get(&(address, skip)).cloned())
  {
    return rest;
  }
  let rest = product_without(factors, skip).map(std::rc::Rc::new);
  if let Some(r) = &rest {
    let key = std::rc::Rc::as_ptr(r) as usize;
    PLUS_TERM_FACTOR_ORDER.with(|m| {
      m.borrow_mut().entry(key).or_insert(None);
    });
  }
  PLUS_TERM_REST.with(|m| {
    m.borrow_mut().insert((address, skip), rest.clone());
  });
  rest
}

/// The function call a Plus term is "led" by: the call itself, the base of
/// a power of a call, or — for a product — the call factor that sorts last
/// in canonical `Times` order (Wolfram compares products from their last
/// factor, and `Times` puts calls in symbol order). `None` for purely
/// arithmetic terms.
///
/// Wolfram sorts every such term after the symbols, powers and products
/// (`z^2 + ArcTanh[y]`, `x + C[1]`) and orders the calls among themselves
/// by head name in symbol order (`Log[c] + Subst[a, b]`, `f[c] + Gamma[y]`).
fn plus_term_call_head(e: &Expr) -> Option<&str> {
  match e {
    Expr::FunctionCall { name, args } if name == "Times" => {
      plus_term_call_head_of(args)
    }
    Expr::FunctionCall { name, args }
      if name == "Power" && !args.is_empty() =>
    {
      plus_term_call_head(&args[0])
    }
    e if is_curried_derivative(e) => Some(CURRIED_HEAD_KEY),
    // `#n` is the call `Slot[n]`: `c + (a + b)*#1`.
    Expr::Slot(_) => Some("Slot"),
    Expr::FunctionCall { name, .. } if !is_arithmetic_head(name) => Some(name),
    Expr::BinaryOp {
      op: BinaryOperator::Times | BinaryOperator::Divide,
      left,
      right,
    } => later_call_head(plus_term_call_head(left), plus_term_call_head(right)),
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      left,
      ..
    } => plus_term_call_head(left),
    _ => None,
  }
}

/// `plus_term_call_head` of the product of `factors`.
fn plus_term_call_head_of(factors: &[Expr]) -> Option<&str> {
  factors
    .iter()
    .fold(None, |acc, f| later_call_head(acc, plus_term_call_head(f)))
}

/// The head that sorts later of two (optional) call heads.
fn later_call_head<'a>(
  a: Option<&'a str>,
  b: Option<&'a str>,
) -> Option<&'a str> {
  match (a, b) {
    (Some(a), Some(b)) => Some(if call_head_cmp(a, b).is_gt() { a } else { b }),
    (a, None) => a,
    (None, b) => b,
  }
}

/// Extract the primary transcendental function name from a term.
/// For `Sin[x]` → Some("Sin"), for `x*Cos[x]` → Some("Cos") (looking inside Times).
/// Returns None for non-transcendental terms.
fn extract_primary_fn_name(e: &Expr) -> Option<String> {
  match e {
    // Look inside Times products for the transcendental factor that sorts
    // last in canonical `Times` order — Wolfram compares products from
    // their last factor: `Cosh[y]*Sin[x]` is a `Sin` term, so it precedes
    // `Cos[x]*Sinh[y]`, a `Sinh` term.
    Expr::FunctionCall { name, args } if name == "Times" => {
      let mut best: Option<String> = None;
      for arg in args {
        if let Some(n) = extract_primary_fn_name(arg) {
          best = Some(match best {
            Some(b)
              if crate::functions::list_helpers_ast::rendered_form_order(
                &b, &n,
              ) < 0 =>
            {
              b
            }
            _ => n,
          });
        }
      }
      best
    }
    // Power[f, n] — look inside the base
    Expr::FunctionCall { name, args }
      if name == "Power" && !args.is_empty() =>
    {
      extract_primary_fn_name(&args[0])
    }
    // Bare transcendental function
    Expr::FunctionCall { name, .. } if term_priority(e) >= 1 => {
      Some(name.clone())
    }
    Expr::BinaryOp {
      op: BinaryOperator::Times,
      left,
      right,
    } => {
      let l = extract_primary_fn_name(left);
      let r = extract_primary_fn_name(right);
      match (l, r) {
        (Some(a), Some(b)) => Some(
          if crate::functions::list_helpers_ast::rendered_form_order(&a, &b) < 0
          {
            a
          } else {
            b
          },
        ),
        (Some(a), None) => Some(a),
        (None, b) => b,
      }
    }
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      left,
      ..
    } => extract_primary_fn_name(left),
    _ => None,
  }
}

/// Extract the exponent of the named transcendental function within a
/// term. For `Sin[x]^2` returns 2; for `2*a*Sin[x]` returns 1; for any
/// term that doesn't contain `name` as a function call returns 0.
fn extract_primary_fn_exponent(e: &Expr, name: &str) -> f64 {
  match e {
    Expr::FunctionCall { name: n, .. } if n == name => 1.0,
    Expr::FunctionCall { name: n, args } if n == "Power" && args.len() == 2 => {
      if let Expr::FunctionCall { name: inner, .. } = &args[0]
        && inner == name
      {
        match &args[1] {
          Expr::Integer(k) => *k as f64,
          Expr::Real(f) => *f,
          _ => 1.0,
        }
      } else {
        0.0
      }
    }
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      left,
      right,
    } => {
      if let Expr::FunctionCall { name: inner, .. } = left.as_ref()
        && inner == name
      {
        match right.as_ref() {
          Expr::Integer(k) => *k as f64,
          Expr::Real(f) => *f,
          _ => 1.0,
        }
      } else {
        0.0
      }
    }
    Expr::FunctionCall { name: tn, args } if tn == "Times" => {
      let mut total = 0.0;
      for a in args {
        total += extract_primary_fn_exponent(a, name);
      }
      total
    }
    Expr::BinaryOp {
      op: BinaryOperator::Times,
      left,
      right,
    } => {
      extract_primary_fn_exponent(left, name)
        + extract_primary_fn_exponent(right, name)
    }
    _ => 0.0,
  }
}

/// Count the number of distinct transcendental function names in a term.
/// `Cos[x]^2` → 1, `Cos[x]*Sin[x]` → 2, `Cos[x]^2*Sin[x]` → 2, `a*Sin[x]` → 1.
fn count_distinct_trig_factors(e: &Expr) -> usize {
  let factors = extract_trig_factors(e);
  let mut names: Vec<String> = factors.into_iter().map(|(n, _, _)| n).collect();
  names.sort();
  names.dedup();
  names.len()
}

/// Extract (function_name, argument, exponent) triples from a product of transcendental
/// functions. For `Cos[x]^2*Sin[x]` → [("Cos", x, 2), ("Sin", x, 1)].
fn extract_trig_factors(e: &Expr) -> Vec<(String, Expr, i64)> {
  let mut factors = Vec::new();
  let extract_one = |e: &Expr, factors: &mut Vec<(String, Expr, i64)>| match e {
    Expr::FunctionCall { name, args }
      if term_priority(e) >= 1 && args.len() == 1 =>
    {
      factors.push((name.clone(), args[0].clone(), 1));
    }
    Expr::FunctionCall { name, args } if name == "Power" && args.len() == 2 => {
      if let Expr::FunctionCall {
        name: fn_name,
        args: fn_args,
      } = &args[0]
        && term_priority(&args[0]) >= 1
        && fn_args.len() == 1
      {
        let exp = match &args[1] {
          Expr::Integer(n) => *n as i64,
          _ => 0,
        };
        factors.push((fn_name.clone(), fn_args[0].clone(), exp));
      }
    }
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      left,
      right,
    } => {
      if let Expr::FunctionCall {
        name: fn_name,
        args: fn_args,
      } = left.as_ref()
        && term_priority(left) >= 1
        && fn_args.len() == 1
      {
        let exp = match right.as_ref() {
          Expr::Integer(n) => *n as i64,
          _ => 0,
        };
        factors.push((fn_name.clone(), fn_args[0].clone(), exp));
      }
    }
    _ => {}
  };
  match e {
    Expr::FunctionCall { name, args } if name == "Times" => {
      for arg in args {
        extract_one(arg, &mut factors);
      }
    }
    Expr::BinaryOp {
      op: BinaryOperator::Times,
      left,
      right,
    } => {
      extract_one(left, &mut factors);
      extract_one(right, &mut factors);
    }
    _ => extract_one(e, &mut factors),
  }
  // Sort by function name descending (highest-alphabetical first)
  factors.sort_by(|a, b| b.0.cmp(&a.0));
  factors
}

/// Compare two transcendental product terms by their trig factors.
/// Wolfram sorts by the highest-alphabetical function factor first (e.g., Sin before Cos),
/// then by argument, then by exponent.
fn compare_trig_products(a: &Expr, b: &Expr) -> std::cmp::Ordering {
  let fa = extract_trig_factors(a);
  let fb = extract_trig_factors(b);
  if fa.is_empty() || fb.is_empty() {
    return std::cmp::Ordering::Equal;
  }
  for (ta, tb) in fa.iter().zip(fb.iter()) {
    // Compare function name (descending sort means we compare in ascending for position)
    let cmp = ta.0.cmp(&tb.0);
    if cmp != std::cmp::Ordering::Equal {
      return cmp;
    }
    // Compare argument
    let cmp = compare_expr_canonical(&ta.1, &tb.1);
    if cmp != std::cmp::Ordering::Equal {
      return cmp;
    }
    // Compare exponent (lower first)
    let cmp = ta.2.cmp(&tb.2);
    if cmp != std::cmp::Ordering::Equal {
      return cmp;
    }
  }
  fa.len().cmp(&fb.len())
}

/// Extract the maximum polynomial degree from a Times product's variable factors.
/// For `x*Cos[x]` → 1.0, `x^2*Sin[x]` → 2.0, `Sin[x]` → 0.0.
fn extract_poly_degree_in_product(e: &Expr) -> f64 {
  match e {
    Expr::FunctionCall { name, args } if name == "Times" => {
      let mut max_deg = 0.0f64;
      for arg in args {
        if let Some(pairs) = extract_var_exp_pairs(arg) {
          for (_, exp) in pairs {
            max_deg = max_deg.max(exp);
          }
        }
      }
      max_deg
    }
    Expr::BinaryOp {
      op: BinaryOperator::Times,
      left,
      right,
    } => {
      let mut deg: f64 = 0.0;
      if let Some(pairs) = extract_var_exp_pairs(left) {
        for (_, exp) in pairs {
          deg = deg.max(exp);
        }
      }
      if let Some(pairs) = extract_var_exp_pairs(right) {
        for (_, exp) in pairs {
          deg = deg.max(exp);
        }
      }
      deg
    }
    _ => 0.0,
  }
}

/// Compare two expressions using Wolfram-compatible canonical ordering.
/// Used as a tie-breaker when Plus term sorting can't distinguish terms
/// via polynomial structure alone.
///
/// Rules:
///   - Integers: by value
///   - Identifiers: alphabetically
///   - FunctionCall with same name: compare arguments element by element
///   - BinaryOp::Plus/Times: compare left then right
///   - UnaryOp::Minus(x) < x (negative sorts before positive)
///   - Fall back to string comparison
///     Factor is a call-like expression (opaque function call, pure function)
///     that overrides the shared-denominator exponent ordering rules.
fn cmp_is_call_like(e: &Expr) -> bool {
  match e {
    Expr::FunctionCall { name, args } => {
      !matches!(
        name.as_str(),
        "Power" | "Plus" | "Times" | "Rational" | "Complex"
      ) || args.iter().any(cmp_is_call_like)
    }
    Expr::BinaryOp { left, right, .. } => {
      cmp_is_call_like(left) || cmp_is_call_like(right)
    }
    Expr::UnaryOp { operand, .. } => cmp_is_call_like(operand),
    Expr::Function { .. } | Expr::NamedFunction { .. } => true,
    _ => false,
  }
}

/// `Power[base, n]` with a negative integer exponent, in either the
/// FunctionCall or BinaryOp representation.
/// A reciprocal-of-a-sum term (2/(-1+x), (1+x)^(-1)) orders against
/// another univariate term in the same variable by comparing the BASE
/// polynomials: lower degree first, then coefficients from the LEADING
/// term down by signed value (missing coefficients count as 0), a bare
/// `x^m` base flattening to the coefficients of plain `x`. All
/// wolframscript-verified: `(-1+x)^(-1) + x` and `(1-2*x)^(-1) + x` keep
/// the reciprocal first (negative constant / leading term sorts early),
/// `x + (1+x)^(-1)` and `x + (-5+2*x)^(-1)` keep x first (positive
/// constant, larger leading coefficient), `2/(-1+x) + x^2` leads with the
/// reciprocal while `x^2/2 + 15/(8(1+2x))` trails it, and any degree-≥2
/// base ((1+x^2)^(-1)) trails every monomial. Equal bases return None so
/// the existing shared-denominator exponent rules decide.
/// Order two univariate rational Plus terms that BOTH carry a
/// reciprocal-sum factor — the quotient-rule shape `C/Q + A*B/Q^2` — by
/// their exponent vectors over the canonically ordered bases (the bare
/// variable and every sum factor), comparing the LAST (canonically
/// greatest) base first with exponents ascending. wolframscript-verified:
/// (-2+8x)/(-5-4x+4x^2) precedes ((-4+8x)*(5-2x+4x^2))/(-5-4x+4x^2)^2
/// (the greatest base 5-2x+4x^2 carries exponent 0 vs 1) while
/// (-4+8x)/(-5-4x+4x^2)^2 precedes (-2+8x)/(-5-4x+4x^2) (that base is
/// absent from both, so the denominator exponents -2 < -1 decide) —
/// differential fuzzer, seed 4040222378236757762. Returns None when the
/// shapes don't fit or every exponent ties.
fn quotient_sum_terms_vector_order(
  a: &Expr,
  b: &Expr,
) -> Option<std::cmp::Ordering> {
  use std::cmp::Ordering;
  fn collect_factors(e: &Expr, out: &mut Vec<Expr>) {
    match e {
      Expr::FunctionCall { name, args } if name == "Times" => {
        for x in args {
          collect_factors(x, out);
        }
      }
      Expr::BinaryOp {
        op: BinaryOperator::Times,
        left,
        right,
      } => {
        collect_factors(left, out);
        collect_factors(right, out);
      }
      other => out.push(other.clone()),
    }
  }
  // (variable, per-base [ascending coeffs → exponent], saw a negative-exp
  // sum base).
  type BaseVec = Vec<(Vec<i128>, i128)>;
  fn term_vector(e: &Expr) -> Option<(String, BaseVec, bool)> {
    let (_, base) = decompose_term(e);
    let mut factors = Vec::new();
    collect_factors(&base, &mut factors);
    let mut var: Option<String> = None;
    let mut items: BaseVec = Vec::new();
    let mut has_neg_sum = false;
    for f in &factors {
      let (fb, n): (&Expr, i128) = match f {
        Expr::FunctionCall { name, args }
          if name == "Power"
            && args.len() == 2
            && matches!(&args[1], Expr::Integer(_)) =>
        {
          match &args[1] {
            Expr::Integer(n) => (&args[0], *n),
            _ => unreachable!(),
          }
        }
        Expr::BinaryOp {
          op: BinaryOperator::Power,
          left,
          right,
        } if matches!(right.as_ref(), Expr::Integer(_)) => match right.as_ref()
        {
          Expr::Integer(n) => (left.as_ref(), *n),
          _ => unreachable!(),
        },
        other => (other, 1),
      };
      let (v, coeffs, is_sum) = if let Some(v) = sym_var_name(fb) {
        (v.to_string(), vec![0, 1], false)
      } else if cmp_is_sum_base(fb) {
        let (v, c) = univar_int_coeffs(fb)?;
        (v, c, true)
      } else {
        return None;
      };
      match &var {
        None => var = Some(v),
        Some(v0) if *v0 == v => {}
        _ => return None,
      }
      if is_sum && n < 0 {
        has_neg_sum = true;
      }
      if let Some(entry) = items.iter_mut().find(|(k, _)| *k == coeffs) {
        entry.1 += n;
      } else {
        items.push((coeffs, n));
      }
    }
    Some((var?, items, has_neg_sum))
  }
  let (va, ia, na) = term_vector(a)?;
  let (vb, ib, nb) = term_vector(b)?;
  if va != vb || !na || !nb {
    return None;
  }
  // Canonical base order: degree ascending, then the PRESENT terms from
  // the leading one down as (degree, coefficient) pairs — smaller term
  // degree first, then coefficient ascending, zero coefficients skipped.
  // 1+x^2 precedes 3-x+x^2 (its second term is the constant, degree 0,
  // vs -x at degree 1), while -5-4x+4x^2 precedes 5-2x+4x^2 on the
  // shared-slot coefficients -4 < -2 (wolframscript-verified).
  let base_cmp = |x: &Vec<i128>, y: &Vec<i128>| -> Ordering {
    let deg = |c: &Vec<i128>| c.iter().rposition(|&k| k != 0).unwrap_or(0);
    let (dx, dy) = (deg(x), deg(y));
    if dx != dy {
      return dx.cmp(&dy);
    }
    let terms = |c: &Vec<i128>| -> Vec<(usize, i128)> {
      (0..c.len())
        .rev()
        .filter(|&i| c[i] != 0)
        .map(|i| (i, c[i]))
        .collect()
    };
    let (tx, ty) = (terms(x), terms(y));
    for (a, b) in tx.iter().zip(ty.iter()) {
      match a.0.cmp(&b.0) {
        Ordering::Equal => {}
        o => return o,
      }
      match a.1.cmp(&b.1) {
        Ordering::Equal => {}
        o => return o,
      }
    }
    tx.len().cmp(&ty.len())
  };
  let mut bases: Vec<Vec<i128>> = Vec::new();
  for (k, _) in ia.iter().chain(ib.iter()) {
    if !bases.contains(k) {
      bases.push(k.clone());
    }
  }
  bases.sort_by(|x, y| base_cmp(x, y));
  // Walk the bases from the canonically GREATEST down. The term whose
  // greatest base is smaller comes first — a zero exponent (base absent)
  // beats any nonzero one — and on a shared leading base the exponents
  // compare ascending (1/Q^2 before 1/Q, x before x^2).
  for key in bases.iter().rev() {
    let ea = ia.iter().find(|(k, _)| k == key).map_or(0, |(_, n)| *n);
    let eb = ib.iter().find(|(k, _)| k == key).map_or(0, |(_, n)| *n);
    if ea == eb {
      continue;
    }
    if ea == 0 {
      return Some(Ordering::Less);
    }
    if eb == 0 {
      return Some(Ordering::Greater);
    }
    return Some(ea.cmp(&eb));
  }
  None
}

fn sum_recip_vs_univar_order(a: &Expr, b: &Expr) -> Option<std::cmp::Ordering> {
  use std::cmp::Ordering;
  // (var, ascending base-polynomial coeffs, is_sum_reciprocal).
  fn base_info(e: &Expr) -> Option<(String, Vec<(i128, i128)>, bool)> {
    let (_, base) = decompose_term(e);
    if let Some((inner, _)) = cmp_neg_pow(&base) {
      if cmp_is_sum_base(inner) {
        let (v, c) = univar_rat_coeffs(inner)?;
        return Some((v, c, true));
      }
      if let Some(v) = sym_var_name(inner) {
        return Some((v.to_string(), vec![(0, 1), (1, 1)], false));
      }
      return None;
    }
    let var_power = |b: &Expr, e: &Expr| -> Option<String> {
      match (sym_var_name(b), e) {
        (Some(v), Expr::Integer(n)) if *n > 0 => Some(v.to_string()),
        _ => None,
      }
    };
    if let Some(v) = sym_var_name(&base) {
      return Some((v.to_string(), vec![(0, 1), (1, 1)], false));
    }
    match &base {
      Expr::FunctionCall { name, args }
        if name == "Power" && args.len() == 2 =>
      {
        var_power(&args[0], &args[1]).map(|v| (v, vec![(0, 1), (1, 1)], false))
      }
      Expr::BinaryOp {
        op: BinaryOperator::Power,
        left,
        right,
      } => var_power(left, right).map(|v| (v, vec![(0, 1), (1, 1)], false)),
      _ => None,
    }
  }
  let (va, ca, ra) = base_info(a)?;
  let (vb, cb, rb) = base_info(b)?;
  if (!ra && !rb) || va != vb {
    return None;
  }
  let degree =
    |c: &[(i128, i128)]| c.iter().rposition(|&(n, _)| n != 0).unwrap_or(0);
  let (da, db) = (degree(&ca), degree(&cb));
  if da != db {
    return Some(da.cmp(&db));
  }
  for i in (0..=da).rev() {
    let x = ca.get(i).copied().unwrap_or((0, 1));
    let y = cb.get(i).copied().unwrap_or((0, 1));
    match rat_cmp(x, y) {
      Ordering::Equal => {}
      ord => return Some(ord),
    }
  }
  None
}

/// Orders two shared-sum-base terms with pure-power numerators of the SAME
/// variable, `x^αs/Q^s` (shallow) vs `x^αd/Q^d` (deep, d > s), by comparing
/// the leading monomials over the common denominator Q^d: the shallow term's
/// key is x^αs · (leading addend of Q)^(d-s), the deep term's is x^αd.
/// Smaller total degree first; on a degree tie a key in a LATER variable is
/// larger, and same-monomial keys compare by signed coefficient (deep first
/// on a coefficient tie). All wolframscript-verified:
/// x/(1+x) + x^2/(1+x)^2 reorders deep-first while x/(1-x) + x^2/(1-x)^2
/// stays put (negative leading coefficient), p1/(1-p1-p2) trails
/// p1^2/(1-p1-p2)^2 but p2/(1-p1-p2) leads p2^2/(1-p1-p2)^2 (p2 is the
/// base's last variable), x^2/(1-x) leads x^3/(1-x)^2, and
/// x/(1+x^2) + x^2/(1+x^2)^2 reorders deep-first (squared leading addend).
/// Returns None when the shapes don't fit so the caller falls back to the
/// plain ascending-exponent rule.
fn same_var_sum_base_order(
  num_a: &Expr,
  ea: i128,
  num_b: &Expr,
  eb: i128,
  base: &Expr,
) -> Option<std::cmp::Ordering> {
  use std::cmp::Ordering;
  // A numerator factor as (var, positive degree).
  fn var_power(e: &Expr) -> Option<(&str, i128)> {
    match e {
      Expr::Identifier(v) => Some((v, 1)),
      Expr::FunctionCall { name, args }
        if name == "Power" && args.len() == 2 =>
      {
        match (&args[0], &args[1]) {
          (Expr::Identifier(v), Expr::Integer(k)) if *k > 0 => Some((v, *k)),
          _ => None,
        }
      }
      Expr::BinaryOp {
        op: BinaryOperator::Power,
        left,
        right,
      } => match (left.as_ref(), right.as_ref()) {
        (Expr::Identifier(v), Expr::Integer(k)) if *k > 0 => Some((v, *k)),
        _ => None,
      },
      _ => None,
    }
  }
  // The last addend of the sum base with its accumulated sign.
  fn last_addend(e: &Expr) -> (i128, &Expr) {
    match e {
      Expr::FunctionCall { name, args }
        if name == "Plus" && !args.is_empty() =>
      {
        last_addend(args.last().unwrap())
      }
      Expr::BinaryOp {
        op: BinaryOperator::Plus,
        right,
        ..
      } => last_addend(right),
      Expr::BinaryOp {
        op: BinaryOperator::Minus,
        right,
        ..
      } => {
        let (s, t) = last_addend(right);
        (-s, t)
      }
      Expr::UnaryOp {
        op: UnaryOperator::Minus,
        operand,
      } => {
        let (s, t) = last_addend(operand);
        (-s, t)
      }
      _ => (1, e),
    }
  }
  // An addend as (integer coefficient, var, positive degree).
  fn monom(e: &Expr) -> Option<(i128, &str, i128)> {
    if let Some((v, k)) = var_power(e) {
      return Some((1, v, k));
    }
    let (c, inner) = match e {
      Expr::FunctionCall { name, args }
        if name == "Times" && args.len() == 2 =>
      {
        match &args[0] {
          Expr::Integer(c) => (*c, &args[1]),
          _ => return None,
        }
      }
      Expr::BinaryOp {
        op: BinaryOperator::Times,
        left,
        right,
      } => match left.as_ref() {
        Expr::Integer(c) => (*c, right.as_ref()),
        _ => return None,
      },
      _ => return None,
    };
    var_power(inner).map(|(v, k)| (c, v, k))
  }

  let (va, da) = var_power(num_a)?;
  let (vb, db) = var_power(num_b)?;
  if va != vb || ea == eb {
    return None;
  }
  // Shallow = exponent closer to 0 (both are negative).
  let ((alpha_s, es, a_is_shallow), (alpha_d, ed)) = if ea > eb {
    ((da, ea, true), (db, eb))
  } else {
    ((db, eb, false), (da, ea))
  };
  let delta = es - ed;
  if delta > 8 {
    return None;
  }
  let (sign, term) = last_addend(base);
  let (c, vl, m) = monom(term)?;
  let c = c.checked_mul(sign)?;
  let shallow_first = |sf: bool| {
    Some(if sf == a_is_shallow {
      Ordering::Less
    } else {
      Ordering::Greater
    })
  };
  let deg_s = alpha_s + m * delta;
  if deg_s != alpha_d {
    return shallow_first(deg_s < alpha_d);
  }
  if vl != va {
    // The shallow key ends in a later variable, so it is larger.
    return shallow_first(false);
  }
  let c_key = c.checked_pow(u32::try_from(delta).ok()?)?;
  if c_key == 1 {
    return shallow_first(false);
  }
  shallow_first(c_key < 1)
}

fn cmp_neg_pow(f: &Expr) -> Option<(&Expr, i128)> {
  match f {
    Expr::FunctionCall { name, args } if name == "Power" && args.len() == 2 => {
      match &args[1] {
        Expr::Integer(e) if *e < 0 => Some((&args[0], *e)),
        _ => None,
      }
    }
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      left,
      right,
    } => match right.as_ref() {
      Expr::Integer(e) if *e < 0 => Some((left.as_ref(), *e)),
      _ => None,
    },
    _ => None,
  }
}

fn cmp_is_sum_base(e: &Expr) -> bool {
  matches!(e, Expr::FunctionCall { name, .. } if name == "Plus")
    || matches!(
      e,
      Expr::BinaryOp {
        op: BinaryOperator::Plus | BinaryOperator::Minus,
        ..
      }
    )
}

/// The name of a symbol-like atom for univariate polynomial ordering: a
/// bare Identifier or a named constant (Pi, E, …), which Wolfram orders
/// exactly like a symbol (`Pi + (1 + Pi)^(-1)` keeps Pi first just as
/// `x + (1 + x)^(-1)` keeps x first). The imaginary unit is excluded —
/// sums containing I are complex numbers, not univariate polynomials.
fn sym_var_name(e: &Expr) -> Option<&str> {
  match e {
    Expr::Identifier(v) => Some(v),
    Expr::Constant(v) if v != "I" => Some(v),
    _ => None,
  }
}

/// A rational number literal as (numerator, denominator > 0), covering
/// Integer and evaluated Rational[a, b] atoms.
fn rat_literal(e: &Expr) -> Option<(i128, i128)> {
  match e {
    Expr::Integer(n) => Some((*n, 1)),
    Expr::FunctionCall { name, args }
      if name == "Rational" && args.len() == 2 =>
    {
      match (&args[0], &args[1]) {
        (Expr::Integer(a), Expr::Integer(b)) if *b != 0 => {
          Some(if *b < 0 { (-a, -b) } else { (*a, *b) })
        }
        _ => None,
      }
    }
    _ => None,
  }
}

/// Ascending rational coefficients (numerator, denominator > 0, reduced) of
/// a univariate polynomial with number coefficients (sums of number /
/// k*var / k*var^n terms, or a bare monomial). Returns (var, coeffs) or
/// None for anything else.
/// Largest degree [`univar_rat_coeffs`] lays out as a dense list.
const MAX_DENSE_ORDERING_DEGREE: usize = 1 << 16;

fn univar_rat_coeffs(e: &Expr) -> Option<(String, Vec<(i128, i128)>)> {
  fn monomial(e: &Expr) -> Option<(Option<String>, usize, (i128, i128))> {
    if let Some(c) = rat_literal(e) {
      return Some((None, 0, c));
    }
    match e {
      _ if sym_var_name(e).is_some() => {
        Some((Some(sym_var_name(e)?.to_string()), 1, (1, 1)))
      }
      Expr::FunctionCall { name, args }
        if name == "Power" && args.len() == 2 =>
      {
        match (sym_var_name(&args[0]), &args[1]) {
          (Some(v), Expr::Integer(n)) if *n > 0 => {
            Some((Some(v.to_string()), *n as usize, (1, 1)))
          }
          _ => None,
        }
      }
      Expr::BinaryOp {
        op: BinaryOperator::Power,
        left,
        right,
      } => match (sym_var_name(left), right.as_ref()) {
        (Some(v), Expr::Integer(n)) if *n > 0 => {
          Some((Some(v.to_string()), *n as usize, (1, 1)))
        }
        _ => None,
      },
      Expr::FunctionCall { name, args }
        if name == "Times" && args.len() == 2 =>
      {
        match (rat_literal(&args[0]), monomial(&args[1])) {
          (Some((kn, kd)), Some((v, d, (cn, cd)))) => {
            Some((v, d, (kn.checked_mul(cn)?, kd.checked_mul(cd)?)))
          }
          _ => None,
        }
      }
      Expr::BinaryOp {
        op: BinaryOperator::Times,
        left,
        right,
      } => match (rat_literal(left), monomial(right)) {
        (Some((kn, kd)), Some((v, d, (cn, cd)))) => {
          Some((v, d, (kn.checked_mul(cn)?, kd.checked_mul(cd)?)))
        }
        _ => None,
      },
      Expr::UnaryOp {
        op: UnaryOperator::Minus,
        operand,
      } => {
        let (v, d, (cn, cd)) = monomial(operand)?;
        Some((v, d, (cn.checked_neg()?, cd)))
      }
      _ => None,
    }
  }
  fn gcd(mut a: i128, mut b: i128) -> i128 {
    while b != 0 {
      (a, b) = (b, a % b);
    }
    a.abs().max(1)
  }
  // Reduced form with denominator > 0, so coefficient vectors compare
  // consistently by value.
  fn rat_norm((n, d): (i128, i128)) -> (i128, i128) {
    let g = gcd(n, d);
    let (n, d) = (n / g, d / g);
    if d < 0 { (-n, -d) } else { (n, d) }
  }
  fn rat_add(a: (i128, i128), b: (i128, i128)) -> Option<(i128, i128)> {
    Some(rat_norm((
      a.0.checked_mul(b.1)?.checked_add(b.0.checked_mul(a.1)?)?,
      a.1.checked_mul(b.1)?,
    )))
  }
  let terms: Vec<&Expr> = match e {
    Expr::FunctionCall { name, args } if name == "Plus" => {
      args.iter().collect()
    }
    other => vec![other],
  };
  let mut var: Option<String> = None;
  let mut coeffs: Vec<(i128, i128)> = Vec::new();
  for t in terms {
    let (v, d, c) = monomial(t)?;
    if let Some(v) = v {
      match &var {
        None => var = Some(v),
        Some(existing) if *existing == v => {}
        _ => return None,
      }
    }
    // The coefficient list is dense: a sparse polynomial of huge degree
    // (`a x^(10^20)`) is not one of the polynomials ordered this way.
    if d > MAX_DENSE_ORDERING_DEGREE {
      return None;
    }
    if coeffs.len() <= d {
      coeffs.resize(d + 1, (0, 1));
    }
    coeffs[d] = rat_add(coeffs[d], rat_norm(c))?;
  }
  Some((var?, coeffs))
}

/// Compare two rationals in (numerator, denominator > 0) form by value.
fn rat_cmp(a: (i128, i128), b: (i128, i128)) -> std::cmp::Ordering {
  (a.0 * b.1).cmp(&(b.0 * a.1))
}

/// Ascending integer coefficients of a univariate polynomial with number
/// coefficients (sums of Integer / k*var / k*var^n terms, or a bare
/// monomial). Returns (var, coeffs) or None for anything else (including
/// polynomials with non-integer rational coefficients).
fn univar_int_coeffs(e: &Expr) -> Option<(String, Vec<i128>)> {
  let (var, rats) = univar_rat_coeffs(e)?;
  let ints: Option<Vec<i128>> = rats
    .iter()
    .map(|&(n, d)| if d == 1 { Some(n) } else { None })
    .collect();
  Some((var, ints?))
}

/// WL polynomial term order for two univariate polynomials in the same
/// variable: higher degree sorts larger; equal degrees compare
/// coefficients ascending from the top monomial down ((5-4x) < (1+4x),
/// (2+x) < (3+x), (1-2x) < x). Returns None when the polynomials aren't
/// comparable this way.
fn compare_univar_polys(a: &Expr, b: &Expr) -> Option<std::cmp::Ordering> {
  use std::cmp::Ordering;
  let (va, ca) = univar_int_coeffs(a)?;
  let (vb, cb) = univar_int_coeffs(b)?;
  if va != vb {
    return None;
  }
  let dc = ca.len().cmp(&cb.len());
  if dc != Ordering::Equal {
    return Some(dc);
  }
  for i in (0..ca.len()).rev() {
    let c = ca[i].cmp(&cb[i]);
    if c != Ordering::Equal {
      return Some(c);
    }
  }
  Some(Ordering::Equal)
}

/// Bare `Power[sum, -n]` vs a product containing `Power[sum, -m]` with the
/// same sum base: WL orders by ascending exponent when the product-side
/// numerator N sorts below the base (1/(1+x) + x/(1+x)^2 → x-term first,
/// (1+x)^-2 + x/(1+x) and (1+x)^-2 + (2+x)/(3+x) keep the bare power
/// first), but the BARE side leads outright when N sorts above the base
/// ((5-4x)^(-1) + (1+4x)/(5-4x)^2, (1-2x)^(-1) + x/(1-2x)^2 — decoded
/// from the intra-Times sort + trailing-factor scan). Both input orders
/// canonicalize. Returns None when the shape doesn't apply.
fn cross_shape_shared_denom_order(
  a: &Expr,
  b: &Expr,
) -> Option<std::cmp::Ordering> {
  use std::cmp::Ordering;
  fn is_product(e: &Expr) -> bool {
    matches!(e, Expr::FunctionCall { name, .. } if name == "Times")
      || matches!(
        e,
        Expr::BinaryOp {
          op: BinaryOperator::Times,
          ..
        }
      )
  }
  fn collect_factors<'a>(e: &'a Expr, out: &mut Vec<&'a Expr>) {
    match e {
      Expr::FunctionCall { name, args } if name == "Times" => {
        args.iter().for_each(|x| collect_factors(x, out));
      }
      Expr::BinaryOp {
        op: BinaryOperator::Times,
        left,
        right,
      } => {
        collect_factors(left, out);
        collect_factors(right, out);
      }
      _ => out.push(e),
    }
  }
  let (pow_expr, prod_expr, pow_is_a) = if !is_product(a) && is_product(b) {
    (a, b, true)
  } else if is_product(a) && !is_product(b) {
    (b, a, false)
  } else {
    return None;
  };
  let (base_p, ep) = cmp_neg_pow(pow_expr)?;
  if !cmp_is_sum_base(base_p) || cmp_is_call_like(prod_expr) {
    return None;
  }
  let mut factors = Vec::new();
  collect_factors(prod_expr, &mut factors);
  for f in &factors {
    if let Some((base_t, et)) = cmp_neg_pow(f)
      && et != ep
      && compare_expr_canonical(base_p, base_t) == Ordering::Equal
    {
      // The product's single non-numeric numerator sorting ABOVE the base
      // puts the bare power first regardless of exponents.
      let numerators: Vec<&&Expr> = factors
        .iter()
        .filter(|g| cmp_neg_pow(g).is_none() && !is_numeric_literal_part(g))
        .collect();
      if numerators.len() == 1
        && compare_univar_polys(numerators[0], base_p)
          == Some(Ordering::Greater)
      {
        return Some(if pow_is_a {
          Ordering::Less
        } else {
          Ordering::Greater
        });
      }
      return Some(if pow_is_a { ep.cmp(&et) } else { et.cmp(&ep) });
    }
  }
  None
}

/// The value of a plain number — Integer, BigInteger, Real or Rational — for
/// canonical ordering. Anything else (a numeric radical, say) is excluded:
/// those have their own base-then-exponent rule.
fn plain_number_value(e: &Expr) -> Option<f64> {
  use num_traits::ToPrimitive;
  match e {
    Expr::Integer(n) => Some(*n as f64),
    Expr::Real(v) => Some(*v),
    Expr::BigInteger(n) => n.to_f64(),
    Expr::FunctionCall { name, args }
      if name == "Rational" && args.len() == 2 =>
    {
      match (&args[0], &args[1]) {
        (Expr::Integer(n), Expr::Integer(d)) if *d != 0 => {
          Some(*n as f64 / *d as f64)
        }
        _ => None,
      }
    }
    _ => None,
  }
}

fn compare_expr_canonical(a: &Expr, b: &Expr) -> std::cmp::Ordering {
  use std::cmp::Ordering;

  // Two compatible Quantities sort by their physical value (converting to a
  // common unit), so Sort[{3 m, 100 cm, 2 m}] -> {100 cm, 2 m, 3 m}. A tie in
  // value falls through to the structural comparison below.
  if let Some(ord) = crate::functions::quantity_ast::try_quantity_compare(a, b)
    && ord != Ordering::Equal
  {
    return ord;
  }

  if let Some(ord) = cross_shape_shared_denom_order(a, b) {
    return ord;
  }

  if let Some(ord) =
    crate::functions::list_helpers_ast::sorting::complex_sums_order(a, b)
    && ord != Ordering::Equal
  {
    return ord;
  }

  // Numeric radicals compare by base ascending, then exponent ascending —
  // Sqrt[5/3] + Sqrt[3] keeps Sqrt[5/3] first because 5/3 < 3
  // (wolframscript-verified). The type-tag/argument comparison below would
  // order the Integer-based Sqrt[3] ahead of the Rational-based Sqrt[5/3].
  if let Some(ord) =
    crate::functions::list_helpers_ast::sorting::numeric_base_power_cmp(a, b)
    && ord != Ordering::Equal
  {
    return ord;
  }

  // Assign a type tag for top-level ordering
  fn type_tag(e: &Expr) -> u8 {
    match e {
      Expr::Integer(_) => 0,
      Expr::Real(_) => 1,
      Expr::Constant(_) => 2,
      Expr::Identifier(_) => 3,
      Expr::UnaryOp { .. } => 4,
      Expr::BinaryOp { .. } => 5,
      Expr::FunctionCall { .. } => 6,
      _ => 7,
    }
  }

  // Wolfram's canonical Order treats `Pattern[name, Blank[]]` etc. as
  // FunctionCalls with head "Pattern" (or "Optional"/"PatternTest"), so
  // these compound atoms sort against other compound terms by alphabetical
  // head name. Return the implied head when `e` is a pattern-like atom.
  fn pattern_compound_head(e: &Expr) -> Option<&'static str> {
    match e {
      // An anonymous pattern is the bare blank (`_` is `Blank[]`).
      Expr::Pattern {
        name, blank_type, ..
      } if name.is_empty() => Some(match blank_type {
        2 => "BlankSequence",
        3 => "BlankNullSequence",
        _ => "Blank",
      }),
      Expr::Pattern { .. } => Some("Pattern"),
      Expr::PatternOptional { .. } => Some("Optional"),
      Expr::PatternTest { .. } => Some("PatternTest"),
      _ => None,
    }
  }

  // Normalize a top-level BinaryOp head to the canonical FunctionCall name.
  fn binop_head(op: BinaryOperator) -> &'static str {
    match op {
      BinaryOperator::Plus | BinaryOperator::Minus => "Plus",
      BinaryOperator::Times | BinaryOperator::Divide => "Times",
      BinaryOperator::Power => "Power",
      BinaryOperator::And => "And",
      BinaryOperator::Or => "Or",
      BinaryOperator::StringJoin => "StringJoin",
      BinaryOperator::Alternatives => "Alternatives",
    }
  }

  // Cross-type rule: pattern atoms compare against any compound term
  // (BinaryOp / FunctionCall) by alphabetical head, matching Wolfram's
  // `Order[a_, b_*c_] = 1` (Pattern < Times) and
  // `Order[a_, B[c_]] = -1` (Pattern > B) results.
  let cross_head = |x: &Expr| -> Option<&'static str> {
    if let Some(h) = pattern_compound_head(x) {
      return Some(h);
    }
    match x {
      Expr::FunctionCall { name, .. } => {
        // Static-string ergonomics: compare via Box::leak isn't safe for our
        // closure return — fall back to None and let the regular FunctionCall
        // branch handle these cases.
        let _ = name;
        None
      }
      Expr::BinaryOp { op, .. } => Some(binop_head(*op)),
      _ => None,
    }
  };
  // Heads compare as Wolfram orders symbol names (`f` < `Pattern`).
  let head_cmp = call_head_cmp;
  match (pattern_compound_head(a), pattern_compound_head(b)) {
    (Some(ha), None) => {
      if let Some(hb) = cross_head(b) {
        let cmp = head_cmp(ha, hb);
        if cmp != Ordering::Equal {
          return cmp;
        }
      } else if let Expr::FunctionCall { name: nb, .. } = b {
        let cmp = head_cmp(ha, nb);
        if cmp != Ordering::Equal {
          return cmp;
        }
      }
    }
    (None, Some(hb)) => {
      if let Some(ha) = cross_head(a) {
        let cmp = head_cmp(ha, hb);
        if cmp != Ordering::Equal {
          return cmp;
        }
      } else if let Expr::FunctionCall { name: na, .. } = a {
        let cmp = head_cmp(na, hb);
        if cmp != Ordering::Equal {
          return cmp;
        }
      }
    }
    _ => {}
  }

  // Sum vs non-sum: Wolfram compares the term sequences from the highest
  // (last) canonical term backwards, so `Gamma[a - s]` sorts before
  // `Gamma[s]` (last term -s < s by coefficient) while `Gamma[s]` sorts
  // before `Gamma[-s + x]` (last term x > s). When the compared suffix
  // ties, the operand with FEWER terms sorts first (`s < 2 + s`).
  if pattern_compound_head(a).is_none() && pattern_compound_head(b).is_none() {
    // Only a sum against a non-sum is decided here, so check the shapes
    // before flattening (which would otherwise run for every comparison of
    // two sums, deep inside nested radicals).
    if is_sum_expr(a) != is_sum_expr(b) {
      let av =
        sum_term_list(a).unwrap_or_else(|| vec![std::borrow::Cow::Borrowed(a)]);
      let bv =
        sum_term_list(b).unwrap_or_else(|| vec![std::borrow::Cow::Borrowed(b)]);
      for (x, y) in av.iter().rev().zip(bv.iter().rev()) {
        let cmp = compare_expr_canonical(x, y);
        if cmp != Ordering::Equal {
          return cmp;
        }
      }
      return av.len().cmp(&bv.len());
    }
  }

  // Two plain numbers compare by value, whatever type they are written as:
  // `Order[2, 3/2]` is -1 because 3/2 < 2, where the type tags below would
  // put the Integer before the Rational. This is what makes
  // `Log[5/4] + Log[3/2] + Log[2]` ascend in the argument rather than in its
  // spelling.
  if let (Some(x), Some(y)) = (plain_number_value(a), plain_number_value(b))
    && let Some(ord) = x.partial_cmp(&y)
    && ord != Ordering::Equal
  {
    return ord;
  }

  let ta = type_tag(a);
  let tb = type_tag(b);

  match (a, b) {
    (Expr::Integer(x), Expr::Integer(y)) => x.cmp(y),
    (Expr::Real(x), Expr::Real(y)) => {
      x.partial_cmp(y).unwrap_or(Ordering::Equal)
    }
    (Expr::String(x), Expr::String(y)) => {
      crate::functions::list_helpers_ast::wolfram_string_cmp(x, y)
    }
    (Expr::Identifier(x), Expr::Identifier(y)) => {
      let ord = crate::functions::list_helpers_ast::rendered_form_order(x, y);
      if ord > 0 {
        Ordering::Less
      } else if ord < 0 {
        Ordering::Greater
      } else {
        Ordering::Equal
      }
    }
    (Expr::Constant(x), Expr::Constant(y)) => {
      let ord = crate::functions::list_helpers_ast::rendered_form_order(x, y);
      if ord > 0 {
        Ordering::Less
      } else if ord < 0 {
        Ordering::Greater
      } else {
        Ordering::Equal
      }
    }
    // Cross-compare Constants and Identifiers using case-insensitive ordering
    // (Wolfram doesn't separate these by type in Times ordering)
    (Expr::Constant(x), Expr::Identifier(y))
    | (Expr::Identifier(x), Expr::Constant(y)) => {
      let ord = crate::functions::list_helpers_ast::rendered_form_order(x, y);
      if ord > 0 {
        Ordering::Less
      } else if ord < 0 {
        Ordering::Greater
      } else {
        Ordering::Equal
      }
    }
    (
      Expr::FunctionCall { name: na, args: aa },
      Expr::FunctionCall { name: nb, args: ab },
    ) => {
      // `Derivative[n, f, x]` and similar 3+-arg `Derivative` forms are
      // really the flattened representation of the curried call
      // `Derivative[n][f][x]`. In Wolfram's canonical Times ordering, this
      // 3-level curried call sorts AFTER any single-level FunctionCall like
      // `g[w]`, regardless of head-name comparison. Detect the curried form
      // (Derivative with at least one non-integer arg) and treat it as
      // higher-priority (sorts later) than non-Derivative FunctionCalls.
      let is_curried_derivative = |n: &str, args: &[Expr]| -> bool {
        n == "Derivative"
          && args.len() >= 3
          && args.iter().any(|a| !matches!(a, Expr::Integer(_)))
      };
      let a_curried = is_curried_derivative(na, aa);
      let b_curried = is_curried_derivative(nb, ab);
      if a_curried && !b_curried && nb != "Derivative" {
        return Ordering::Greater;
      }
      if b_curried && !a_curried && na != "Derivative" {
        return Ordering::Less;
      }
      let cmp = na.cmp(nb);
      if cmp != Ordering::Equal {
        return cmp;
      }
      // For Plus and Times (both Orderless), Wolfram's canonical ordering
      // compares the highest-key argument first (the last argument, since
      // args are stored in ascending canonical order). When lengths differ
      // and all compared terms match, the one with MORE terms sorts FIRST.
      //
      // Example (Plus): Order[1+n, -1+3*n+3*n^2] = 1 (1+n first), because
      // the leading term `n` of `1+n` has lower degree than `3*n^2`.
      //
      // Example (Times): Order[x^2*(1+x^2)^-1, x^4*(1+x^2)^-2] = -1
      // (the x^4*(1+x^2)^-2 term sorts first, because the trailing factor
      // (1+x^2)^-2 has a smaller exponent than (1+x^2)^-1).
      // Times terms sharing a denominator base order by ascending exponent
      // regardless of the other polynomial factors: Order puts
      // (c+d)*(1+x)^-2 before (a+b)*(1+x)^-1 ((a+b)/(1+x) + (c+d)/(1+x)^2
      // → (c+d)/(1+x)^2 + (a+b)/(1+x)), which the trailing-factor scan
      // below misses because the sum numerators sort after the Power
      // factors and get compared first. Function-call factors override the
      // exponent rule (f[x]/y + g[x]/y^2 and Dt[x]/y - (x*Dt[y])/y^2 keep
      // the call order), so the rule only fires for call-free terms.
      if na == "Times" {
        fn contains_expr(hay: &Expr, needle: &Expr) -> bool {
          if compare_expr_canonical(hay, needle) == Ordering::Equal {
            return true;
          }
          match hay {
            Expr::FunctionCall { args, .. } => {
              args.iter().any(|a| contains_expr(a, needle))
            }
            Expr::List(items) => items.iter().any(|a| contains_expr(a, needle)),
            Expr::BinaryOp { left, right, .. } => {
              contains_expr(left, needle) || contains_expr(right, needle)
            }
            Expr::UnaryOp { operand, .. } => contains_expr(operand, needle),
            _ => false,
          }
        }
        fn collect_symbols(e: &Expr, out: &mut Vec<String>) {
          match e {
            Expr::Identifier(s) => {
              if !out.contains(s) {
                out.push(s.clone());
              }
            }
            Expr::FunctionCall { args, .. } => {
              args.iter().for_each(|a| collect_symbols(a, out));
            }
            Expr::List(items) => {
              items.iter().for_each(|a| collect_symbols(a, out));
            }
            Expr::BinaryOp { left, right, .. } => {
              collect_symbols(left, out);
              collect_symbols(right, out);
            }
            Expr::UnaryOp { operand, .. } => collect_symbols(operand, out),
            _ => {}
          }
        }
        if !aa.iter().any(cmp_is_call_like) && !ab.iter().any(cmp_is_call_like)
        {
          for fa in aa {
            if let Some((base_a, ea)) = cmp_neg_pow(fa) {
              for fb in ab {
                if let Some((base_b, eb)) = cmp_neg_pow(fb)
                  && ea != eb
                  && compare_expr_canonical(base_a, base_b) == Ordering::Equal
                {
                  if cmp_is_sum_base(base_a) {
                    // Sum bases: a numerator sharing a variable with the
                    // base sorts before one that doesn't; two sharing
                    // numerators compare as polynomials (the generic
                    // highest-term-first scan); ties and non-sharing
                    // pairs order by ascending exponent, e.g.
                    // (2+x)/(3+x) - (5+x)/(3+x)^2 but
                    // (c+d)/(1+x)^2 + (a+b)/(1+x).
                    let mut base_vars: Vec<String> = Vec::new();
                    collect_symbols(base_a, &mut base_vars);
                    fn numerators(args: &[Expr]) -> Vec<&Expr> {
                      args
                        .iter()
                        .filter(|f| {
                          cmp_neg_pow(f).is_none()
                            && !is_numeric_literal_part(f)
                        })
                        .collect()
                    }
                    let na_f = numerators(aa);
                    let nb_f = numerators(ab);
                    let shares = |fs: &[&Expr]| {
                      fs.iter().any(|f| {
                        base_vars.iter().any(|v| {
                          contains_expr(f, &Expr::Identifier(v.clone()))
                        })
                      })
                    };
                    // A numeric-only term (no non-numeric numerator, e.g.
                    // 4/(5-4x)) against a sharing product follows the
                    // bare-power rule: the numeric side leads when the
                    // sharing numerator sorts ABOVE the base
                    // (4/(5-4x) + (4*(1+4x))/(5-4x)^2), ascending
                    // exponent otherwise ((2+x)/(3+x)^2 + 4/(3+x)).
                    let numeric_vs_sharing = |shared: &[&Expr]| {
                      if shared.len() == 1
                        && compare_univar_polys(shared[0], base_a)
                          == Some(Ordering::Greater)
                      {
                        Some(())
                      } else {
                        None
                      }
                    };
                    match (shares(&na_f), shares(&nb_f)) {
                      (true, false) => {
                        if nb_f.is_empty()
                          && numeric_vs_sharing(&na_f).is_some()
                        {
                          return Ordering::Greater;
                        }
                        if nb_f.is_empty() {
                          return ea.cmp(&eb);
                        }
                        return Ordering::Less;
                      }
                      (false, true) => {
                        if na_f.is_empty()
                          && numeric_vs_sharing(&nb_f).is_some()
                        {
                          return Ordering::Less;
                        }
                        if na_f.is_empty() {
                          return ea.cmp(&eb);
                        }
                        return Ordering::Greater;
                      }
                      (true, true) => {
                        if na_f.len() == 1 && nb_f.len() == 1 {
                          // Two monomial numerators (no sum factor) follow
                          // the leading-monomial-over-common-denominator
                          // rule (ascending exponent when the shapes don't
                          // fit it): x/(1+x) + x^2/(1+x)^2 reorders to
                          // x^2/(1+x)^2 + x/(1+x). Only sum numerators
                          // compare as polynomials ((2+x)/(3+x) stays
                          // before (5+x)/(3+x)^2).
                          if !cmp_is_sum_base(na_f[0])
                            && !cmp_is_sum_base(nb_f[0])
                          {
                            if let Some(ord) = same_var_sum_base_order(
                              na_f[0], ea, nb_f[0], eb, base_a,
                            ) {
                              return ord;
                            }
                            return ea.cmp(&eb);
                          }
                          let cmp = compare_expr_canonical(na_f[0], nb_f[0]);
                          if cmp != Ordering::Equal {
                            return cmp;
                          }
                        }
                        return ea.cmp(&eb);
                      }
                      (false, false) => return ea.cmp(&eb),
                    }
                  }
                  // Numerators containing the base itself are like-powers
                  // of it; WL keeps their input order instead of applying
                  // the exponent rule ((1-4x)/(5x) + (x-2x^2)/(5x^2) both
                  // input orders stay put).
                  let other_contains_base = aa
                    .iter()
                    .chain(ab.iter())
                    .filter(|f| cmp_neg_pow(f).is_none())
                    .any(|f| contains_expr(f, base_a));
                  if !other_contains_base {
                    return ea.cmp(&eb);
                  }
                }
              }
            }
          }
        }
      }
      if na == "Plus" || na == "Times" {
        let mut ia = aa.iter().rev();
        let mut ib = ab.iter().rev();
        loop {
          match (ia.next(), ib.next()) {
            (Some(x), Some(y)) => {
              let cmp = compare_expr_canonical(x, y);
              if cmp != Ordering::Equal {
                return cmp;
              }
            }
            (Some(_), None) => return Ordering::Less, // more terms = first
            (None, Some(_)) => return Ordering::Greater,
            (None, None) => return Ordering::Equal,
          }
        }
      }
      // Compare arguments element by element
      for (arg_a, arg_b) in aa.iter().zip(ab.iter()) {
        let cmp = compare_expr_canonical(arg_a, arg_b);
        if cmp != Ordering::Equal {
          return cmp;
        }
      }
      aa.len().cmp(&ab.len())
    }
    (
      Expr::BinaryOp {
        op: op_a,
        left: la,
        right: ra,
      },
      Expr::BinaryOp {
        op: op_b,
        left: lb,
        right: rb,
      },
    ) => {
      // Normalize Minus→Plus and Divide→Times for comparison,
      // matching Wolfram's canonical form.
      let (norm_op_a, norm_ra) = if *op_a == BinaryOperator::Minus {
        (
          BinaryOperator::Plus,
          Expr::UnaryOp {
            op: UnaryOperator::Minus,
            operand: ra.clone(),
          },
        )
      } else if *op_a == BinaryOperator::Divide {
        (BinaryOperator::Times, pow2(*ra.clone(), Expr::Integer(-1)))
      } else {
        (*op_a, *ra.clone())
      };
      let (norm_op_b, norm_rb) = if *op_b == BinaryOperator::Minus {
        (
          BinaryOperator::Plus,
          Expr::UnaryOp {
            op: UnaryOperator::Minus,
            operand: rb.clone(),
          },
        )
      } else if *op_b == BinaryOperator::Divide {
        (BinaryOperator::Times, pow2(*rb.clone(), Expr::Integer(-1)))
      } else {
        (*op_b, *rb.clone())
      };
      // Compare by canonical operator name (alphabetical) rather than
      // enum discriminant, so Power sorts before Times, matching Wolfram.
      let op_name = |op: &BinaryOperator| -> &str {
        match op {
          BinaryOperator::Plus => "Plus",
          BinaryOperator::Minus => "Plus",
          BinaryOperator::Times => "Times",
          BinaryOperator::Divide => "Times",
          BinaryOperator::Power => "Power",
          BinaryOperator::And => "And",
          BinaryOperator::Or => "Or",
          BinaryOperator::StringJoin => "StringJoin",
          BinaryOperator::Alternatives => "Alternatives",
        }
      };
      let cmp = op_name(&norm_op_a).cmp(op_name(&norm_op_b));
      if cmp != Ordering::Equal {
        return cmp;
      }
      let cmp = compare_expr_canonical(la, lb);
      if cmp != Ordering::Equal {
        return cmp;
      }
      compare_expr_canonical(&norm_ra, &norm_rb)
    }
    (
      Expr::UnaryOp { op: _, operand: oa },
      Expr::UnaryOp { op: _, operand: ob },
    ) => compare_expr_canonical(oa, ob),
    // Negated vs non-negated: -x sorts before x
    // Handle both UnaryOp::Minus and Times[-1, x] / Times[negative, x]
    _ if is_negated_form(a) && !is_negated_form(b) => {
      let inner_a = strip_negation(a);
      let inner_cmp = compare_expr_canonical(&inner_a, b);
      if inner_cmp == Ordering::Equal {
        Ordering::Less // -x < x
      } else {
        inner_cmp
      }
    }
    _ if !is_negated_form(a) && is_negated_form(b) => {
      let inner_b = strip_negation(b);
      let inner_cmp = compare_expr_canonical(a, &inner_b);
      if inner_cmp == Ordering::Equal {
        Ordering::Greater // x > -x
      } else {
        inner_cmp
      }
    }
    _ => {
      // When one side is a Power and the other is its base, treat the bare
      // base as `Power[base, 1]` so they compare consistently by exponent.
      // This matters for Times canonical ordering where e.g. `K2` (bare)
      // and `K2^2` appear side-by-side in different Times products.
      if let Some((b_base, b_exp)) = extract_power_base_exp(b)
        && exprs_equal_canonically(a, &b_base)
      {
        let exp_cmp = compare_expr_canonical(&Expr::Integer(1), &b_exp);
        if exp_cmp != Ordering::Equal {
          return exp_cmp;
        }
      }
      if let Some((a_base, a_exp)) = extract_power_base_exp(a)
        && exprs_equal_canonically(&a_base, b)
      {
        let exp_cmp = compare_expr_canonical(&a_exp, &Expr::Integer(1));
        if exp_cmp != Ordering::Equal {
          return exp_cmp;
        }
      }
      if ta == tb {
        // Fall back to comparing the printed forms (rendering only as much
        // of them as the comparison needs).
        crate::syntax::printed_order(a, b)
      } else {
        ta.cmp(&tb)
      }
    }
  }
}

/// Flatten a sum expression (FunctionCall "Plus" or BinaryOp Plus/Minus
/// chains) into its term list, preserving the stored (canonical) order.
/// Returns None when `e` is not a sum.
fn sum_term_list(e: &Expr) -> Option<Vec<std::borrow::Cow<'_, Expr>>> {
  use std::borrow::Cow;
  fn collect<'a>(e: &'a Expr, out: &mut Vec<Cow<'a, Expr>>) {
    match e {
      Expr::FunctionCall { name, args }
        if name == "Plus" && args.len() >= 2 =>
      {
        for a in args {
          collect(a, out);
        }
      }
      Expr::BinaryOp {
        op: BinaryOperator::Plus,
        left,
        right,
      } => {
        collect(left, out);
        collect(right, out);
      }
      Expr::BinaryOp {
        op: BinaryOperator::Minus,
        left,
        right,
      } => {
        collect(left, out);
        out.push(Cow::Owned(Expr::UnaryOp {
          op: UnaryOperator::Minus,
          operand: right.clone(),
        }));
      }
      _ => out.push(Cow::Borrowed(e)),
    }
  }
  is_sum_expr(e).then(|| {
    let mut out = Vec::new();
    collect(e, &mut out);
    out
  })
}

/// True if `e` is a sum in either the `Plus[...]` or the `+`/`-` operator
/// spelling, the shapes [`sum_term_list`] flattens.
fn is_sum_expr(e: &Expr) -> bool {
  match e {
    Expr::FunctionCall { name, args } => name == "Plus" && args.len() >= 2,
    Expr::BinaryOp { op, .. } => {
      matches!(op, BinaryOperator::Plus | BinaryOperator::Minus)
    }
    _ => false,
  }
}

/// Extract (base, exponent) from a Power expression. Returns None for non-Powers.
fn extract_power_base_exp(e: &Expr) -> Option<(Expr, Expr)> {
  match e {
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      left,
      right,
    } => Some(((**left).clone(), (**right).clone())),
    Expr::FunctionCall { name, args } if name == "Power" && args.len() == 2 => {
      Some((args[0].clone(), args[1].clone()))
    }
    _ => None,
  }
}

/// Structural equality check using canonical comparison.
fn exprs_equal_canonically(a: &Expr, b: &Expr) -> bool {
  compare_expr_canonical(a, b) == std::cmp::Ordering::Equal
}

/// Check if an expression is a negated form: UnaryOp::Minus(x), Times[-1, x],
/// Times[negative_integer, x], or BinaryOp::Times with -1.
/// A product `c*rest` with a negative number `c` and no other numeric or
/// symbolic coefficient: `-x`, `-2*x^2`, `-x/2`, but not `-b*x`.
fn negative_numeric_coefficient(e: &Expr) -> bool {
  let product = match e {
    Expr::UnaryOp {
      op: UnaryOperator::Minus,
      operand,
    } => return collect_multiplicative_factors_count(operand) == 1,
    other => other,
  };
  let factors = crate::functions::collect_multiplicative_factors(product);
  let (coeffs, rest): (Vec<_>, Vec<_>) =
    factors.iter().partition(|f| expr_to_coeff(f).is_some());
  rest.len() == 1
    && coeffs.len() == 1
    && expr_to_coeff(coeffs[0]).is_some_and(|c| c.is_negative())
}

/// A product `c*rest` of a number `c` whose real part is less than 1 and a
/// single other factor: `-2*x`, `0.5*x`, `x^2/2`, `I*x`, but not `b*x/2`.
fn numeric_coefficient_below_one(e: &Expr) -> bool {
  let (product, sign) = match e {
    Expr::UnaryOp {
      op: UnaryOperator::Minus,
      operand,
    } => (operand.as_ref(), -1.0),
    other => (other, 1.0),
  };
  let factors = crate::functions::collect_multiplicative_factors(product);
  let is_number = |f: &Expr| {
    expr_to_coeff(f).is_some()
      || matches!(f, Expr::Real(_) | Expr::BigFloat(..))
      || matches!(f, Expr::Constant(s) | Expr::Identifier(s) if s == "I")
      || matches!(f, Expr::FunctionCall { name, .. } if name == "Complex")
  };
  let (numbers, rest): (Vec<Expr>, Vec<Expr>) =
    factors.into_iter().partition(is_number);
  let coefficient = match numbers.as_slice() {
    [] => Some((1.0, 0.0)),
    [number] => try_extract_complex_f64(number),
    _ => try_extract_complex_f64(&times(numbers)),
  };
  rest.len() == 1 && coefficient.is_some_and(|(re, _)| sign * re < 1.0)
}

fn collect_multiplicative_factors_count(e: &Expr) -> usize {
  crate::functions::collect_multiplicative_factors(e)
    .iter()
    .filter(|f| expr_to_coeff(f).is_none())
    .count()
}

fn is_negated_form(e: &Expr) -> bool {
  match e {
    Expr::UnaryOp {
      op: UnaryOperator::Minus,
      ..
    } => true,
    Expr::FunctionCall { name, args } if name == "Times" && args.len() >= 2 => {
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

/// Strip negation from a negated form, returning the positive inner expression.
fn strip_negation(e: &Expr) -> Expr {
  match e {
    Expr::UnaryOp {
      op: UnaryOperator::Minus,
      operand,
    } => *operand.clone(),
    Expr::FunctionCall { name, args } if name == "Times" && args.len() >= 2 => {
      if let Expr::Integer(n) = &args[0] {
        let pos_n = -n;
        if pos_n == 1 && args.len() == 2 {
          args[1].clone()
        } else {
          let mut new_args = args.clone();
          new_args[0] = Expr::Integer(pos_n);
          Expr::FunctionCall {
            name: "Times".to_string(),
            args: new_args,
          }
        }
      } else {
        e.clone()
      }
    }
    Expr::BinaryOp {
      op: BinaryOperator::Times,
      left,
      right,
    } => {
      if let Expr::Integer(n) = left.as_ref() {
        let pos_n = -n;
        if pos_n == 1 {
          *right.clone()
        } else {
          times2(Expr::Integer(pos_n), *right.clone())
        }
      } else {
        e.clone()
      }
    }
    _ => e.clone(),
  }
}

/// Sort symbolic factors in Times using the same ordering as Wolfram:
/// polynomial-like terms first (variables, powers), then transcendental functions,
/// with alphabetical ordering within each group.
/// Compute term priority for sorting: 0 = polynomial-like, 1 = transcendental.
/// The head of a plain function call — one that is not an arithmetic or
/// pattern structure, whose ordering rules live elsewhere.
fn plain_call_head(e: &Expr) -> Option<&str> {
  match e {
    Expr::FunctionCall { name, .. }
      if !matches!(
        name.as_str(),
        "Plus" | "Times" | "Power" | "Rational" | "Complex" | "List"
          // Derivative[n][f][x] is stored flat here, but its head is really
          // the compound Derivative[n][f], which orders after a symbol-headed
          // call: wolframscript gives `g[w]*Derivative[1][f][0]`.
          | "Derivative"
      ) =>
    {
      Some(name.as_str())
    }
    _ => None,
  }
}

pub fn term_priority(e: &Expr) -> i32 {
  match e {
    Expr::Identifier(_) => 0,
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      left,
      ..
    } => term_priority(left),
    Expr::BinaryOp {
      op: BinaryOperator::Divide,
      left,
      ..
    } => term_priority(left),
    Expr::BinaryOp {
      op: BinaryOperator::Times,
      left,
      right,
    } => term_priority(left).max(term_priority(right)),
    Expr::FunctionCall { name, args } => match name.as_str() {
      "Times" => args.iter().map(term_priority).max().unwrap_or(0),
      "Power" if !args.is_empty() => term_priority(&args[0]),
      "Plus" | "Rational" => 0,
      "Sin" | "Cos" | "Tan" | "Cot" | "Sec" | "Csc" | "Sinh" | "Cosh"
      | "Tanh" | "Coth" | "Sech" | "Csch" | "ArcSin" | "ArcCos" | "ArcTan"
      | "ArcCot" | "ArcSec" | "ArcCsc" | "Exp" | "Log" | "Factorial"
      | "Gamma" | "Erf" | "Erfc" | "Erfi" | "PolyLog" | "LogIntegral"
      | "SinIntegral" | "CosIntegral" | "SinhIntegral" | "CoshIntegral"
      | "ExpIntegralEi" | "ExpIntegralE" | "FresnelS" | "FresnelC" => 1,
      _ => 0,
    },
    Expr::UnaryOp { operand, .. } => term_priority(operand),
    // CurriedCall like Derivative[1][f][x] — treat as algebraic (priority 0)
    Expr::CurriedCall { .. } => 0,
    _ => 0,
  }
}

/// Sub-priority for Times factor ordering: identifiers before compound expressions.
/// This ensures simple symbols sort before sums/products, matching Wolfram behavior.
fn times_factor_subpriority(e: &Expr) -> i32 {
  match e {
    // Arbitrary-precision numerics survive in `symbolic_args` rather
    // than being absorbed into the integer coefficient, so they pass
    // through the Times canonical sort. Wolfram puts them BEFORE the
    // imaginary unit (e.g. `N[Pi, 30]*I` displays as `<BigFloat>*I`,
    // not `I*<BigFloat>`), hence the priority below `I`'s −2.
    Expr::BigFloat(_, _) | Expr::BigInteger(_) => -3,
    // Imaginary unit I sorts before all other symbolic factors
    Expr::Identifier(name) if name == "I" => -2,
    Expr::Identifier(_) | Expr::Constant(_) => 0,
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      left,
      ..
    } => {
      let base_sp = times_factor_subpriority(left);
      // Power[Plus[...], n] sorts alongside identifiers (subpriority 0),
      // not after them (subpriority 1). Wolfram puts (1+x)^2 before plain s.
      // Power[func_call, n] (e.g. Sin[x]^2) keeps the function call subpriority
      // so it sorts alongside other function calls.
      if base_sp == 1 { 0 } else { base_sp }
    }
    Expr::BinaryOp {
      op: BinaryOperator::Plus | BinaryOperator::Minus,
      ..
    } => 1,
    Expr::FunctionCall { name, args } => match name.as_str() {
      "Times" => args.iter().map(times_factor_subpriority).max().unwrap_or(0),
      "Rational" => 0,
      // Complex number literals (1 + I, 1 - I, etc.) sort like numeric constants
      "Plus"
        if args.iter().all(|a| match a {
          Expr::Integer(_) | Expr::Real(_) => true,
          Expr::Constant(s) if s == "I" => true,
          Expr::FunctionCall { name: tn, args: ta } if tn == "Times" => {
            ta.iter().all(|t| {
              matches!(t, Expr::Integer(_) | Expr::Real(_))
                || matches!(t, Expr::Constant(s) if s == "I")
            })
          }
          _ => false,
        }) =>
      {
        -1
      }
      "Plus" => 1,
      // Power[base, exp] and Sqrt[base] sort like their base (same as BinaryOp::Power)
      "Sqrt" if args.len() == 1 => {
        let base_sp = times_factor_subpriority(&args[0]);
        if base_sp == 1 { 0 } else { base_sp }
      }
      "Power" if args.len() == 2 => {
        let base_sp = times_factor_subpriority(&args[0]);
        if base_sp == 1 { 0 } else { base_sp }
      }
      // Numeric-constant function calls (e.g. Log[2], Sqrt[3]) sort before variables
      // but after the imaginary unit I. Only applies to known math functions.
      // (`Sqrt[2, 3]` is no root.)
      "Log" | "Sin" | "Cos" | "Tan" | "Exp" | "Abs"
        if args.iter().all(|a| {
          matches!(a, Expr::Integer(_) | Expr::Real(_) | Expr::Constant(_))
        }) =>
      {
        -1
      }
      _ => 2,
    },
    // CurriedCall (e.g. Derivative[1][y][x]) sorts after regular function
    // calls — except curried `Derivative[n][expr]`, which gets the same
    // subpriority as the equivalent flat `Derivative[n, expr]` form
    // (FunctionCall, subpriority 2). Without this, mixed `Derivative[1][f]`
    // (flat) and `Derivative[1][string]` (curried) factors don't share
    // a sort bucket and can't be compared structurally for canonical Times
    // ordering.
    Expr::CurriedCall { func, .. }
      if matches!(func.as_ref(),
        Expr::FunctionCall { name, .. } if name == "Derivative") =>
    {
      2
    }
    Expr::CurriedCall { .. } => 3,
    _ => 0,
  }
}

/// Base and numeric exponent of a Times/Plus term for canonical-order
/// comparisons: sees through unary minus and numeric Times coefficients
/// (`-2*f[x]^3` → base `f[x]`, exponent 3). A symbolic exponent
/// (e.g. `E^(2*mu + sigma^2)`) yields None.
fn times_term_base_exp(e: &Expr) -> (Expr, Option<f64>) {
  match e {
    Expr::UnaryOp {
      op: UnaryOperator::Minus,
      operand,
    } => times_term_base_exp(operand),
    Expr::FunctionCall { name, args }
      if name == "Times" && !args.is_empty() =>
    {
      times_term_base_exp(args.last().unwrap())
    }
    Expr::BinaryOp {
      op: BinaryOperator::Times,
      right,
      ..
    } => times_term_base_exp(right),
    _ => {
      let (base, exp) = extract_base_exponent_ref(e);
      let (base, exp) = (base.as_ref(), exp.as_ref());
      let exp_num = match &exp {
        Expr::Integer(n) => Some(*n as f64),
        Expr::Real(r) => Some(*r),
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
      (base.clone(), exp_num)
    }
  }
}

/// If `e` is a canonical `Plus[...]` function call, return its args.
fn plus_call_args(e: &Expr) -> Option<&[Expr]> {
  match e {
    Expr::FunctionCall { name, args } if name == "Plus" && !args.is_empty() => {
      Some(args)
    }
    _ => None,
  }
}

/// The additive base of a positive power, for factors like `Sqrt[1 + x]` and
/// `(1 + x)^2` whose ordering follows the sum they wrap. A negative exponent
/// puts the factor in a denominator, where the existing reciprocal-power
/// comparison already has Wolfram's ordering decoded, so those are excluded.
fn power_additive_base(e: &Expr) -> Option<&Expr> {
  let is_positive_exp = |x: &Expr| match x {
    Expr::Integer(n) => *n > 0,
    Expr::Real(r) => *r > 0.0,
    Expr::FunctionCall { name, args }
      if name == "Rational" && args.len() == 2 =>
    {
      matches!(&args[0], Expr::Integer(n) if *n > 0)
        && matches!(&args[1], Expr::Integer(d) if *d > 0)
    }
    _ => false,
  };
  // A symbolic exponent counts as positive too, unless it is written as a
  // negation — `r*(1 + r)^t` orders like `r*(1 + r)^2`, `r/(1 + r)^t` like a
  // reciprocal — but only over a sum of plain monomials: the rule cannot
  // weigh a sum like `1 - x^a`, whose own powers are symbolic
  // (`x^(-1 + a)*(1 - x^a)^(-1 + b)` keeps its order).
  let has_symbolic_power = |sum: &Expr| {
    plus_call_args(sum).is_some_and(|terms| {
      terms.iter().any(|t| {
        crate::syntax::expr_children(t).into_iter().chain([t]).any(|f| {
          matches!(f, Expr::BinaryOp { op: BinaryOperator::Power, right, .. }
              if crate::functions::math_ast::try_eval_to_f64(right).is_none())
            || matches!(f, Expr::FunctionCall { name, args }
              if name == "Power" && args.len() == 2
                && crate::functions::math_ast::try_eval_to_f64(&args[1]).is_none())
        })
      })
    })
  };
  let symbolic_positive = |x: &Expr, base: &Expr| {
    !matches!(
      x,
      Expr::Integer(_)
        | Expr::Real(_)
        | Expr::BigInteger(_)
        | Expr::BigFloat(..)
    ) && crate::functions::math_ast::try_eval_to_f64(x).is_none()
      && crate::functions::math_ast::complex::negate_if_negative(x).is_none()
      && !has_symbolic_power(base)
  };
  let is_positive_exp_over =
    |x: &Expr, base: &Expr| is_positive_exp(x) || symbolic_positive(x, base);
  let base = match e {
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      left,
      right,
    } if is_positive_exp_over(right, left) => left.as_ref(),
    Expr::FunctionCall { name, args } if name == "Sqrt" && args.len() == 1 => {
      &args[0]
    }
    Expr::FunctionCall { name, args }
      if name == "Power"
        && args.len() == 2
        && is_positive_exp_over(&args[1], &args[0]) =>
    {
      &args[0]
    }
    _ => return None,
  };
  plus_call_args(base).is_some().then_some(base)
}

/// Order a non-additive Times factor against an additive (Plus) factor
/// the way Wolfram does: compare the factor's base with the base of the
/// Plus's highest (last) term — the smaller base sorts first, so
/// `f[x]*(1 + g[x])` but `(1 + f[x])*g[x]`. When the bases tie, the
/// factor sorts first (`f[x]*(1 + f[x])`, `x*(-3 + x^2)`) unless its
/// exponent is >= the top term's and the Plus starts with a negative
/// number or ends in a negated term (`(-1 + x)*x^2`, `(2 - f[x])*f[x]`).
/// Returns Less when the factor sorts first.
fn order_factor_vs_additive(
  factor: &Expr,
  plus_args: &[Expr],
) -> std::cmp::Ordering {
  use std::cmp::Ordering;
  let top = plus_args.last().unwrap();
  let (fb, fe) = times_term_base_exp(factor);
  // A variable-power factor against a univariate polynomial sum in the
  // SAME variable compares by coefficient vector, the factor flattening
  // to plain-x coefficients [0, 1] whatever its positive exponent:
  // degree ascending, then coefficients from the leading term down, a
  // full tie keeping the factor first. All wolframscript-verified:
  // x^2*(1 + x), x^3*(-1 + x^2), (-1 + x)*x^2, x^2*(-1 + x^2),
  // (-2 + x)*x^2, x^2*(-1 + 2*x), (-1/2 + x)*x^2, Pi^2*(-1 + Pi^2).
  // A plain-symbol exponent (`a^i` against `-1 + a`) flattens the same way:
  // `(-1 + a)^n*a^i`.
  let symbol_exponent = fe.is_none() && symbolic_power(factor).is_some();
  if let Some(v) = sym_var_name(&fb)
    && (fe.is_some_and(|e| e > 0.0) || symbol_exponent)
  {
    let sum_expr = plus(plus_args.to_vec());
    if let Some((sv, coeffs)) = univar_rat_coeffs(&sum_expr)
      && sv == v
    {
      let deg = coeffs.iter().rposition(|&(n, _)| n != 0).unwrap_or(0);
      match 1.cmp(&deg) {
        Ordering::Equal => {}
        ord => return ord,
      }
      let fvec = [(0i128, 1i128), (1, 1)];
      for i in (0..=deg).rev() {
        let x = fvec.get(i).copied().unwrap_or((0, 1));
        let y = coeffs.get(i).copied().unwrap_or((0, 1));
        match rat_cmp(x, y) {
          Ordering::Equal => {}
          ord => return ord,
        }
      }
      return Ordering::Less;
    }
  }
  let (hb, he) = times_term_base_exp(top);
  // A multiple of a sum of calls on top stands for that sum's own top term:
  // `y*(f[y]/y + (f[1] - g[2])/2)`.
  if he == Some(1.0)
    && let Some(inner) = plus_call_args(&hb)
    && inner.iter().all(|t| plus_term_call_head(t).is_some())
  {
    return order_factor_vs_additive(factor, inner);
  }
  // Atom bases compare by name only — compare_exprs would evaluate
  // constants numerically and order Pi (numeric) before I (non-numeric),
  // but Wolfram writes `(2 + I)*Pi`.
  let ord = if matches!(fb, Expr::Identifier(_) | Expr::Constant(_))
    && matches!(hb, Expr::Identifier(_) | Expr::Constant(_))
  {
    crate::functions::list_helpers_ast::rendered_form_order(
      &expr_to_string(&fb),
      &expr_to_string(&hb),
    )
  } else {
    crate::functions::list_helpers_ast::compare_exprs(&fb, &hb)
  };
  if ord > 0 {
    return Ordering::Less;
  }
  if ord < 0 {
    return Ordering::Greater;
  }
  // A top term with a numeric coefficient below 1 decides by its own
  // exponent, whatever the factor's: the sum leads when that is at most 1,
  // the factor when it is larger — `(a - x)*Sqrt[x]`, `(a + 0.5*x)*x`,
  // `(a + I*x)*x`, `(a - x^(4/5))*x^3`,
  // `(a - Sqrt[x])*x^(1/3)`, but `x^3*(a - x^2)`, `x^(1/4)*(a - x^(5/4))`
  // (wolframscript-verified). A symbolic coefficient is another factor
  // (`Sqrt[x]*(a - b*x)`), handled below.
  if let (Some(_), Some(h)) = (fe, he)
    && numeric_coefficient_below_one(top)
  {
    return if h <= 1.0 {
      Ordering::Greater
    } else {
      Ordering::Less
    };
  }
  // A top term under a root (exponent strictly between 0 and 1) puts the
  // sum first, whatever its coefficient: `(a + Sqrt[y])*y`,
  // `(a + Sqrt[y])*y^(1/3)`, `(a + b*y^(1/3))*Sqrt[y]` — but
  // `y^2*(a + y)` (wolframscript-verified).
  if let (Some(_), Some(h)) = (fe, he)
    && h > 0.0
    && h < 1.0
  {
    return Ordering::Greater;
  }
  if let (Some(f), Some(h)) = (fe, he)
    && f < h
    // `(-1 + f[x])*Sqrt[f[x]]`.
    && !(f > 0.0
      && h == 1.0
      && plus_args.len() == 2
      && !is_negated_form(top)
      && crate::evaluator::expr_equal(top, &hb)
      && expr_to_rational(&plus_args[0]).is_some_and(|(n, _)| n < 0))
  {
    return Ordering::Less;
  }
  // A sum topped by a reciprocal power of a positive power's base leads
  // it: `(a + b/k)*k`, `(a + (b*c)/Sqrt[k])*Sqrt[k]`, `(a + b/k)*Sqrt[k]`
  // — but `k^2*(a + b*k)` (wolframscript-verified).
  if let (Some(f), Some(h)) = (fe, he)
    && f > 0.0
    && h < 0.0
  {
    return Ordering::Greater;
  }
  // A sum topped by a reciprocal power leads a symbolic power of the same
  // base: `(1 + n^(-1))*n^a`, `(1 + 1/(12*n))*n^(1/2 + n)`
  // (wolframscript-verified; `n^n*(1 + n)` keeps the factor first).
  if fe.is_none()
    && he.is_some_and(|h| h < 0.0)
    && symbolic_power(factor).is_some()
  {
    return Ordering::Greater;
  }
  // The same base under symbolic exponents on both sides: the factor leads,
  // whatever the exponents — `c^n*(1 - c^(-n))`, `c^n*(1 + c^n)`,
  // `x^a*(1 + x^b)` (wolframscript-verified).
  if fe.is_none()
    && he.is_none()
    && symbolic_power(factor).is_some()
    && symbolic_power(last_plus_factor(top)).is_some()
  {
    return Ordering::Less;
  }
  // A symbolic coefficient is another factor, not a negative numeric
  // coefficient of the tied base: y*(1 - x*y), but (1 - 2*y)*y.
  let top_product = match top {
    Expr::UnaryOp {
      op: UnaryOperator::Minus,
      operand,
    } => operand.as_ref(),
    other => other,
  };
  if crate::functions::collect_multiplicative_factors(top_product)
    .iter()
    .filter(|part| {
      expr_to_coeff(part).is_none()
        && !matches!(part, Expr::Real(_) | Expr::BigFloat(..))
    })
    .count()
    > 1
  {
    return Ordering::Less;
  }
  if is_negated_form(top) {
    return Ordering::Greater;
  }
  // A negative leading constant pulls the additive forward only in the
  // exact `Plus[negative number, base^n]` shape with numeric exponents:
  // `(-3 + x)*x` and `(-1 + x)*x^2`, but `x*(-4 + 11*x)` (coefficient on
  // the top term), `b*(-1 + a + b)` (extra terms), and
  // `E^(2*mu + sigma^2)*(-1 + E^sigma^2)` (symbolic exponents).
  let neg_leading = match plus_args.first() {
    Some(Expr::Integer(n)) => *n < 0,
    Some(Expr::Real(r)) => *r < 0.0,
    Some(Expr::FunctionCall { name, args }) if name == "Rational" => {
      matches!(args.first(), Some(Expr::Integer(n)) if *n < 0)
    }
    _ => false,
  };
  let top_is_bare = !matches!(
    top,
    Expr::UnaryOp { .. }
      | Expr::BinaryOp {
        op: BinaryOperator::Times,
        ..
      }
  ) && !matches!(top, Expr::FunctionCall { name, .. } if name == "Times");
  if neg_leading
    && top_is_bare
    && plus_args.len() == 2
    && (fe.is_some() || symbolic_power(factor).is_some())
    && he.is_some()
  {
    Ordering::Greater
  } else {
    Ordering::Less
  }
}

/// The decoded WL ordering of an identifier-based factor against a
/// canonical Plus factor in a Times product, or None when the pair is not
/// of that shape. Lets Factor put its display factors in canonical order
/// without a full re-sort (which would disturb sum-vs-sum order).
pub fn order_monomial_vs_sum(
  factor: &Expr,
  sum: &Expr,
) -> Option<std::cmp::Ordering> {
  // Factored displays build sums as BinaryOp Plus chains, which
  // plus_call_args does not see; flatten both representations. Minus
  // chains are left alone (their construction order already matches).
  fn flatten_plus(e: &Expr, out: &mut Vec<Expr>) {
    match e {
      Expr::FunctionCall { name, args } if name == "Plus" => {
        for a in args {
          flatten_plus(a, out);
        }
      }
      Expr::BinaryOp {
        op: BinaryOperator::Plus,
        left,
        right,
      } => {
        flatten_plus(left, out);
        flatten_plus(right, out);
      }
      other => out.push(other.clone()),
    }
  }
  let is_plus = matches!(sum, Expr::FunctionCall { name, .. } if name == "Plus")
    || matches!(
      sum,
      Expr::BinaryOp {
        op: BinaryOperator::Plus,
        ..
      }
    );
  if !is_plus {
    return None;
  }
  let mut terms = Vec::new();
  flatten_plus(sum, &mut terms);
  if terms.len() < 2 {
    return None;
  }
  if power_const_base(factor).is_some() {
    return None;
  }
  if !matches!(
    times_term_base_exp(factor).0,
    Expr::Identifier(_) | Expr::Constant(_)
  ) {
    return None;
  }
  Some(order_factor_vs_additive(factor, &terms))
}

/// The positions of the numeric constants (`Pi`, `2 E`, `Sqrt[2]`) among
/// the terms of a machine-precision sum or product: those Wolfram folds in
/// canonical order. Complex numbers are not among them.
fn numeric_constant_slots(terms: &[Expr]) -> Vec<usize> {
  terms
    .iter()
    .enumerate()
    .filter(|(_, t)| {
      crate::functions::predicate_ast::is_numeric_q(t)
        && !matches!(t, Expr::FunctionCall { name, .. } if name == "Complex")
        && try_extract_complex_float(t).is_none_or(|(_, im)| im == 0.0)
    })
    .map(|(i, _)| i)
    .collect()
}

pub fn sort_symbolic_factors(symbolic_args: &mut [Expr]) {
  // `#n`, `a[[i]]`, `a -> b` and `a == b` order as the `Slot[n]` /
  // `Part[a, i]` / `Rule[a, b]` / `Equal[a, b]` calls they are (`a*#1`,
  // `f[x]*#1`, `b*a[[1]]`, `x*(a == b)`), so they take part in the sort in
  // that form and are put back afterwards.
  fn has_special(e: &Expr) -> bool {
    match e {
      Expr::Slot(_)
      | Expr::SlotSequence(_)
      | Expr::Part { .. }
      | Expr::Pattern { .. }
      | Expr::Rule { .. }
      | Expr::RuleDelayed { .. }
      | Expr::Comparison { .. } => true,
      Expr::FunctionCall { args, .. } => args.iter().any(has_special),
      Expr::BinaryOp { left, right, .. } => {
        has_special(left) || has_special(right)
      }
      Expr::UnaryOp { operand, .. } => has_special(operand),
      _ => false,
    }
  }
  if !symbolic_args.iter().any(has_special) {
    sort_symbolic_factors_inner(symbolic_args);
    return;
  }
  let mut keyed: Vec<(Expr, Expr)> = symbolic_args
    .iter()
    .map(|e| (as_calls(e), e.clone()))
    .collect();
  crate::functions::list_helpers_ast::sort_by_tolerant(&mut keyed, |a, b| {
    times_factor_order(&a.0, &b.0)
  });
  for (slot, (_, original)) in symbolic_args.iter_mut().zip(keyed) {
    *slot = original;
  }
}

fn sort_symbolic_factors_inner(symbolic_args: &mut [Expr]) {
  crate::functions::list_helpers_ast::sort_by_tolerant(
    symbolic_args,
    times_factor_order,
  );
}

/// `times_factor_order` of two calls of the same head: by their arguments
/// in canonical order, then the shorter one first.
fn same_head_args_order(aa: &[Expr], ab: &[Expr]) -> std::cmp::Ordering {
  for (arg_a, arg_b) in aa.iter().zip(ab.iter()) {
    let ord = crate::functions::list_helpers_ast::compare_exprs(arg_a, arg_b);
    if ord > 0 {
      return std::cmp::Ordering::Less;
    }
    if ord < 0 {
      return std::cmp::Ordering::Greater;
    }
  }
  aa.len().cmp(&ab.len())
}

/// Canonical order of two symbolic factors of a product, the order
/// `Times` sorts them into.
/// A sum's numeric (possibly complex) constant, as machine numbers, and its
/// other terms.
fn sum_constant_and_rest(e: &Expr) -> Option<((f64, f64), Vec<&Expr>)> {
  let Expr::FunctionCall { name, args } = e else {
    return None;
  };
  if name != "Plus" {
    return None;
  }
  let (mut re, mut im) = (0.0, 0.0);
  let mut rest = Vec::new();
  let mut any_constant = false;
  for t in args {
    let numeric =
      matches!(t, Expr::Integer(_) | Expr::BigInteger(_) | Expr::Real(_))
        || matches!(t, Expr::FunctionCall { name, .. } if name == "Rational")
        || crate::functions::predicate_ast::is_complex_number(t);
    if numeric && let Some((r, i)) = try_extract_complex_float(t) {
      re += r;
      im += i;
      any_constant = true;
    } else {
      rest.push(t);
    }
  }
  (any_constant && !rest.is_empty()).then_some(((re, im), rest))
}

/// Whether `e` is a power whose exponent is no number.
fn symbolic_exponent(e: &Expr) -> bool {
  let (_, exponent) = extract_base_exponent_ref(e);
  !crate::functions::predicate_ast::is_numeric_q(exponent.as_ref())
}

/// Whether `e` is a complex number with an inexact part.
fn is_inexact_complex(e: &Expr) -> bool {
  let sum = match e {
    Expr::FunctionCall { name, .. } => name == "Plus" || name == "Complex",
    Expr::BinaryOp { op, .. } => {
      matches!(op, BinaryOperator::Plus | BinaryOperator::Minus)
    }
    _ => false,
  };
  sum
    && crate::functions::predicate_ast::is_complex_number(e)
    && super::numeric_utils::contains_inexact_real(e)
}

pub(super) fn times_factor_order(a: &Expr, b: &Expr) -> std::cmp::Ordering {
  // An inexact complex number is the coefficient: `(0.5 - 0.6*I)*a`.
  match (is_inexact_complex(a), is_inexact_complex(b)) {
    (true, false) => return std::cmp::Ordering::Less,
    (false, true) => return std::cmp::Ordering::Greater,
    _ => {}
  }
  // Strings and their powers order as Sort orders them: the rules below
  // are for algebraic factors, and mixing them with the string order made
  // the comparison intransitive (and the factor sort panic).
  {
    let stringy = |e: &Expr| {
      matches!(extract_base_exponent_ref(e).0.as_ref(), Expr::String(_))
    };
    if stringy(a) || stringy(b) {
      return crate::functions::list_helpers_ast::sorting::canonical_cmp(a, b);
    }
  }
  // Sums with complex numbers: `(I + x)*(-2*I + x)`.
  if let Some(ord) =
    crate::functions::list_helpers_ast::sorting::complex_sums_order(a, b)
    && ord != std::cmp::Ordering::Equal
  {
    return ord;
  }
  // `!a` orders as the call it is: `x*(!a)`.
  {
    let call = |e: &Expr| match e {
      Expr::UnaryOp {
        op: UnaryOperator::Not,
        operand,
      } => Some(call1("Not", (**operand).clone())),
      _ => None,
    };
    match (call(a), call(b)) {
      (None, None) => {}
      (ca, cb) => {
        return times_factor_order(
          ca.as_ref().unwrap_or(a),
          cb.as_ref().unwrap_or(b),
        );
      }
    }
  }
  // An infinity orders as the `DirectedInfinity[…]` call it is: after `x`,
  // `x^2` and `(1 + x)`, before `f[x]`.
  {
    match (infinity_call(a), infinity_call(b)) {
      (Some(ca), None) => return times_factor_order(&ca, b),
      (None, Some(cb)) => return times_factor_order(a, &cb),
      _ => {}
    }
  }
  // A sum with an infinite term follows the symbols: its greatest term ends
  // in the call (`x*(a + b*Infinity)`).
  {
    let infinite_sum = |e: &Expr| {
      plus_call_args(e).is_some_and(|terms| {
        terms.iter().any(|t| {
          crate::functions::polynomial_ast::collect_multiplicative_factors(t)
            .iter()
            .any(|f| infinity_call(f).is_some())
        })
      })
    };
    let symbol = |e: &Expr| {
      matches!(extract_base_exponent_ref(e).0.as_ref(), Expr::Identifier(s)
        if s != "I" && s != "Infinity" && s != "ComplexInfinity")
    };
    if symbol(a) && infinite_sum(b) {
      return std::cmp::Ordering::Less;
    }
    if infinite_sum(a) && symbol(b) {
      return std::cmp::Ordering::Greater;
    }
  }
  // Powers of exact numbers, one of them complex, order by their bases as
  // numbers, as Sort orders them: `I^n*2^(1 + n)`, `(1 + 2*I)^n*2^(-1 - n)`.
  {
    let number_power = |e: &Expr| {
      let (base, exp) = extract_base_exponent_ref(e);
      if matches!(exp.as_ref(), Expr::Integer(1)) {
        return None;
      }
      crate::functions::math_ast::try_extract_complex_exact(base.as_ref())
        .map(|(_, (im, _))| im != 0)
    };
    if let (Some(ca), Some(cb)) = (number_power(a), number_power(b))
      && (ca || cb)
    {
      let ord =
        crate::functions::list_helpers_ast::sorting::canonical_cmp(a, b);
      if ord != std::cmp::Ordering::Equal {
        return ord;
      }
    }
  }
  // A power of a named constant, or of a product, against a sum or
  // a power of a sum orders as in Sort: `(1 - E^(-1))^(-1)*E^(-x)`,
  // `1/(Sqrt[2*Pi]*(f[1] - f[2]))`.
  {
    let constant_power = |e: &Expr| {
      let (base, exponent) = extract_base_exponent_ref(e);
      !matches!(exponent.as_ref(), Expr::Integer(1))
        && match base.as_ref() {
          Expr::Constant(_) => true,
          Expr::FunctionCall { name, .. } => name == "Times",
          Expr::BinaryOp { op, .. } => *op == BinaryOperator::Times,
          _ => false,
        }
    };
    let sum_power = |e: &Expr| {
      plus_call_args(extract_base_exponent_ref(e).0.as_ref()).is_some()
    };
    if (constant_power(a) && sum_power(b))
      || (constant_power(b) && sum_power(a))
    {
      let ord =
        crate::functions::list_helpers_ast::sorting::canonical_cmp(a, b);
      if ord != std::cmp::Ordering::Equal {
        return ord;
      }
    }
  }
  // A power of a power of a sum orders as in Sort: `x*y*Sqrt[(x + y)^2]`,
  // `x*Sqrt[(a + x)^2]*y`.
  {
    let nested = |e: &Expr| {
      let (base, exponent) = extract_base_exponent_ref(e);
      let (inner, power) = extract_base_exponent_ref(base.as_ref());
      !matches!(exponent.as_ref(), Expr::Integer(1))
        && !matches!(power.as_ref(), Expr::Integer(1))
        && plus_call_args(inner.as_ref()).is_some()
    };
    let symbol = |e: &Expr| {
      matches!(extract_base_exponent_ref(e).0.as_ref(), Expr::Identifier(_))
    };
    if nested(a) && symbol(b) || symbol(a) && nested(b) {
      let ord =
        crate::functions::list_helpers_ast::sorting::canonical_cmp(a, b);
      if ord != std::cmp::Ordering::Equal {
        return ord;
      }
    }
  }
  // The root of a product with numeric calls or sums orders as in Sort, by
  // the last factor under it: `Erf[x]*Sqrt[2*Log[2]]`,
  // `Sqrt[Pi/Log[2]]*Zeta[x]`, `x*Sqrt[2*(1 + Log[2])]`.
  {
    fn holds_call(e: &Expr) -> bool {
      is_positive_numeric_call(e)
        || matches!(e, Expr::FunctionCall { name, args }
          if name == "Plus" && args.iter().any(holds_call))
    }
    let numeric_root = |e: &Expr| {
      let (base, exponent) = extract_base_exponent_ref(e);
      matches!(exponent.as_ref(), Expr::FunctionCall { name, .. }
        if name == "Rational")
        && matches!(base.as_ref(), Expr::FunctionCall { name, args }
          if name == "Times"
            && args.iter().any(holds_call)
            && crate::functions::predicate_ast::is_numeric_q(base.as_ref()))
    };
    if numeric_root(a) || numeric_root(b) {
      let ord =
        crate::functions::list_helpers_ast::sorting::canonical_cmp(a, b);
      if ord != std::cmp::Ordering::Equal {
        return ord;
      }
    }
  }
  // A power of a named constant compares with a polynomial in that
  // constant by the same coefficient-vector rule as a plain symbol.
  for (factor, sum, reverse) in [(a, b, false), (b, a, true)] {
    if let Some(base) = power_const_base(factor)
      && let Some(terms) = plus_call_args(sum)
      && let Some((variable, _)) = univar_rat_coeffs(sum)
      && base == variable
    {
      let (base, _) = extract_base_exponent_ref(factor);
      let order = order_factor_vs_additive(base.as_ref(), terms);
      return if reverse { order.reverse() } else { order };
    }
  }
  // A reciprocal power of a sum and (a power of) a symbol compare as Sort
  // compares them, by their bases: the sum's greatest term `y^-1` puts
  // `(1 + y^-1)^-1` before `y^-1`, and `z` stands before `(a - b*z)^-1`.
  {
    let negative_power = |e: &Expr| {
      (matches!(e, Expr::FunctionCall { name, .. } if name == "Power")
        || matches!(
          e,
          Expr::BinaryOp {
            op: BinaryOperator::Power,
            ..
          }
        ))
        && times_term_base_exp(e).1.is_some_and(|x| x < 0.0)
    };
    let sum_base = |e: &Expr| {
      plus_call_args(extract_base_exponent_ref(e).0.as_ref()).is_some()
    };
    let symbol_base = |e: &Expr| {
      matches!(extract_base_exponent_ref(e).0.as_ref(), Expr::Identifier(_))
    };
    // (So do those with a symbolic exponent: `x*(a + b*x^n)^p`.)
    let negative_power = |e: &Expr| negative_power(e) || symbolic_exponent(e);
    if (negative_power(a) && sum_base(a) && symbol_base(b))
      || (negative_power(b) && sum_base(b) && symbol_base(a))
    {
      let ord =
        crate::functions::list_helpers_ast::sorting::canonical_cmp(a, b);
      if ord != std::cmp::Ordering::Equal {
        return ord;
      }
    }
  }
  // Calls and powers of calls use the same argument-first comparison
  // as call-led Plus terms; an exponent does not precede the base call.
  if let (Some(a), Some(b)) = (call_factor_parts(a), call_factor_parts(b)) {
    return compare_call_factors(&a, &b);
  }
  // A power of `-s` against a power of the symbol `s` orders by the bases,
  // as `Order` does, and `-s` comes first: `(-p)^(3/2)*p`, `Sqrt[-p]*p`.
  {
    // Borrowed: cloning both bases on every comparison made sorting the
    // factors of a large product slow.
    fn base_of(e: &Expr) -> &Expr {
      match e {
        Expr::FunctionCall { name, args }
          if (name == "Power" && args.len() == 2)
            || (name == "Sqrt" && args.len() == 1) =>
        {
          &args[0]
        }
        Expr::BinaryOp {
          op: BinaryOperator::Power,
          left,
          ..
        } => left,
        other => other,
      }
    }
    let negated_symbol = |e: &Expr| -> Option<String> {
      match e {
        Expr::FunctionCall { name, args }
          if name == "Times"
            && args.len() == 2
            && matches!(&args[0], Expr::Integer(-1)) =>
        {
          match &args[1] {
            Expr::Identifier(s) => Some(s.clone()),
            _ => None,
          }
        }
        _ => None,
      }
    };
    let is_power = |e: &Expr| {
      matches!(e, Expr::FunctionCall { name, .. } if name == "Power" || name == "Sqrt")
        || matches!(
          e,
          Expr::BinaryOp {
            op: BinaryOperator::Power,
            ..
          }
        )
    };
    let (ba, bb) = (base_of(a), base_of(b));
    if is_power(a)
      && let Some(s) = negated_symbol(ba)
      && matches!(bb, Expr::Identifier(t) if *t == s)
    {
      return std::cmp::Ordering::Less;
    }
    if is_power(b)
      && let Some(s) = negated_symbol(bb)
      && matches!(ba, Expr::Identifier(t) if *t == s)
    {
      return std::cmp::Ordering::Greater;
    }
  }
  // A power of a power against (a power of) a symbol orders by the bases, as
  // in Sort: `x*Sqrt[x^2]`, `Sqrt[x^2]*x^3`.
  {
    let is_atom_or_call = |e: &Expr| {
      matches!(e, Expr::Identifier(_)) || call_factor_parts(e).is_some()
    };
    let nested = |e: &Expr| {
      let (base, _) = extract_base_exponent_ref(e);
      is_power_call(base.as_ref())
        && is_atom_or_call(extract_base_exponent_ref(base.as_ref()).0.as_ref())
    };
    let symbolic =
      |e: &Expr| is_atom_or_call(extract_base_exponent_ref(e).0.as_ref());
    if (nested(a) && symbolic(b)) || (nested(b) && symbolic(a)) {
      let ord =
        crate::functions::list_helpers_ast::sorting::canonical_cmp(a, b);
      if ord != std::cmp::Ordering::Equal {
        return ord;
      }
    }
  }
  // Sums that differ only in their numeric constant (a complex number is a
  // single number to wolframscript, though Woxi spreads `1 - I` over the
  // sum): by that number, real part first — `((1 - I) + s)*((1 + I) + s)*
  // ((2 - I) + s)`.
  if let (Some((ca, ra)), Some((cb, rb))) =
    (sum_constant_and_rest(a), sum_constant_and_rest(b))
    && ra.len() == rb.len()
    && ra
      .iter()
      .zip(&rb)
      .all(|(x, y)| crate::evaluator::pattern_matching::expr_equal(x, y))
    && let Some(ord) = ca
      .0
      .partial_cmp(&cb.0)
      .filter(|o| o.is_ne())
      .or_else(|| ca.1.partial_cmp(&cb.1).filter(|o| o.is_ne()))
  {
    return ord;
  }
  // Two calls of the same head without built-in meaning: none of the
  // special cases below concern them, and they end up comparing argument
  // by argument.
  if let (
    Expr::FunctionCall { name: na, args: aa },
    Expr::FunctionCall { name: nb, args: ab },
  ) = (a, b)
    && na == nb
    && super::canonical_polynomial::is_plain_symbol(na)
  {
    return same_head_args_order(aa, ab);
  }
  // Radicals of integer bases where at least one base is negative — the
  // shape left behind by `(-2)^(1/3) (-1)^(2/3)`, which wolframscript keeps
  // unmerged. They order by base ascending, then exponent ascending, the
  // same rule canonical Sort uses.
  let signed_radical_parts = |e: &Expr| -> Option<(i128, (i128, i128))> {
    let (base, exp) = match e {
      Expr::BinaryOp {
        op: BinaryOperator::Power,
        left,
        right,
      } => (left.as_ref(), right.as_ref()),
      Expr::FunctionCall { name, args }
        if name == "Power" && args.len() == 2 =>
      {
        (&args[0], &args[1])
      }
      _ => return None,
    };
    let Expr::Integer(b) = base else { return None };
    let Expr::FunctionCall { name, args } = exp else {
      return None;
    };
    if name != "Rational" || args.len() != 2 {
      return None;
    }
    let (Expr::Integer(p), Expr::Integer(q)) = (&args[0], &args[1]) else {
      return None;
    };
    Some((*b, (*p, *q)))
  };
  // A complex number is a number: it leads the product like any other
  // numeric coefficient — `(1 + 2*I)*Sqrt[2]`, `(1 + 2*I)*E`.
  // (Pure imaginary factors keep their own subpriority below.)
  let is_complex_number = |e: &Expr| matches!(try_extract_complex_exact(e), Some(((re_n, _), (im_n, _))) if re_n != 0 && im_n != 0);
  // A power of an integer or rational sorts by that number, i.e. ahead of
  // every symbolic factor: `Sqrt[3/2]*E^x`, `(3/2)^x*E^y`. Only the numbers
  // themselves (the imaginary unit, a BigFloat) come first.
  let is_number_base_power = |e: &Expr| {
    let (base, exp) = extract_base_exponent_ref(e);
    !matches!(exp.as_ref(), Expr::Integer(1))
      && (matches!(base.as_ref(), Expr::Integer(_))
        || matches!(base.as_ref(), Expr::FunctionCall { name, .. } if name == "Rational"))
  };
  let is_number = |e: &Expr| {
    matches!(
      e,
      Expr::Integer(_)
        | Expr::BigInteger(_)
        | Expr::Real(_)
        | Expr::BigFloat(..)
    ) || matches!(e, Expr::Identifier(s) | Expr::Constant(s) if s == "I")
      || try_extract_complex_exact(e).is_some()
  };
  match (is_complex_number(a), is_complex_number(b)) {
    (true, false) => return std::cmp::Ordering::Less,
    (false, true) => return std::cmp::Ordering::Greater,
    _ => {}
  }
  match (is_number_base_power(a), is_number_base_power(b)) {
    (true, false) if !is_number(b) => return std::cmp::Ordering::Less,
    (false, true) if !is_number(a) => return std::cmp::Ordering::Greater,
    // Two radicals of numbers order by base, then exponent, as in Sort:
    // `(3/5)^(1/3)*2^(2/3)`, `(-1/2)^(1/3)*3^(2/3)`.
    (true, true) => {
      if let Some(ord) =
        crate::functions::list_helpers_ast::sorting::numeric_base_power_cmp(
          a, b,
        )
        && ord != std::cmp::Ordering::Equal
      {
        return ord;
      }
    }
    _ => {}
  }
  if let (Some((ba, (pa, qa))), Some((bb, (pb, qb)))) =
    (signed_radical_parts(a), signed_radical_parts(b))
    && (ba < 0 || bb < 0)
  {
    if ba != bb {
      return ba.cmp(&bb);
    }
    let left = pa as f64 / qa as f64;
    let right = pb as f64 / qb as f64;
    if let Some(ord) = left.partial_cmp(&right)
      && ord != std::cmp::Ordering::Equal
    {
      return ord;
    }
  }
  // Two plain function calls with different heads are ordered by those
  // heads, the way canonical order does: `Gamma[x]*Zeta[x]`, `f[x]*Zeta[x]`,
  // `Erf[x]*LogGamma[x]`. Without this they fall into the priority buckets
  // below, which only coincidentally agree with the head order — every head
  // outside the transcendental list sorted first, however late its name.
  // A power of a call orders by that call, its base: `Gamma[n]^-1 h[n]^-1`,
  // `Csc[n] h[n]^-1`.
  let call_head = |e: &Expr| -> Option<String> {
    plain_call_head(e).map(str::to_string).or_else(|| {
      let (base, _) = wl_base_exp(e);
      if std::ptr::eq(base, e) {
        return None;
      }
      plain_call_head(base).map(str::to_string)
    })
  };
  if let (Some(na), Some(nb)) = (call_head(a), call_head(b))
    && na != nb
  {
    let (na, nb) = (na.as_str(), nb.as_str());
    // rendered_form_order returns 1 when the first name comes first.
    let ord = crate::functions::list_helpers_ast::rendered_form_order(na, nb);
    if ord > 0 {
      return std::cmp::Ordering::Less;
    }
    if ord < 0 {
      return std::cmp::Ordering::Greater;
    }
  }
  // Sums and powers of sums share the structural comparator. Priority
  // buckets and printed keys lose reciprocal and coefficient ordering.
  let (base_a, _) = extract_base_exponent_ref(a);
  let (base_b, _) = extract_base_exponent_ref(b);
  if plus_call_args(&base_a).is_some() && plus_call_args(&base_b).is_some() {
    return crate::functions::list_helpers_ast::sorting::canonical_cmp(a, b);
  }
  // A call (or a power of one) against a sum orders by the sum's top
  // term, whatever bucket either falls in: `Cos[x]*(1 + g[x])` but
  // `(1 + g[x])*Log[x]`, `Cos[x y]*(y + x Dt[y, x])`.
  if call_head(a).is_some()
    && let Some(pargs) = plus_call_args(b)
  {
    return order_factor_vs_additive(a, pargs);
  }
  if call_head(b).is_some()
    && let Some(pargs) = plus_call_args(a)
  {
    return order_factor_vs_additive(b, pargs).reverse();
  }
  // The same against a power of the sum: `Cos[t]*(a + Sin[t])^2` but
  // `(a + Cos[t])^2*Sin[t]`, `1/(f[x]*(1 + f[x]))`.
  if call_head(a).is_some()
    && let Some(pargs) = plus_call_args(&base_b)
  {
    return order_factor_vs_additive(a, pargs);
  }
  if call_head(b).is_some()
    && let Some(pargs) = plus_call_args(&base_a)
  {
    return order_factor_vs_additive(b, pargs).reverse();
  }
  // A Plus factor takes the max priority of its terms (like Times) so a
  // transcendental sum such as (Cos[x]+Sin[x]) shares the bucket with
  // Sin[x] and gets ordered by the top-term rule below. term_priority
  // itself keeps Plus at 0 because other callers rely on that.
  let eff_priority = |e: &Expr| match plus_call_args(e) {
    Some(args) => args.iter().map(term_priority).max().unwrap_or(0),
    None => term_priority(e),
  };
  let pa = eff_priority(a);
  let pb = eff_priority(b);
  if pa != pb {
    return pa.cmp(&pb);
  }
  // Within same priority, identifiers before function calls
  let sa = times_factor_subpriority(a);
  let sb = times_factor_subpriority(b);
  if sa != sb {
    // Special case: an additive expression sorts BEFORE an identifier when:
    // 1. The identifier appears with a negative coefficient: (x-y)*y not y*(x-y)
    // 2. The additive is Plus[n, var] where n < 0 and var is the same identifier:
    //    (-3+x)*x not x*(-3+x)   (monic linear factor with negative constant)
    // This matches Wolfram's canonical ordering.
    let is_bare_identifier =
      |e: &Expr| matches!(e, Expr::Identifier(_) | Expr::Constant(_));
    // An identifier (or power of one) vs a canonical Plus: order by the
    // Plus's top term. This takes precedence over the negated-containment
    // checks below because Wolfram gives `x*(-x + f[x])` — the negated -x
    // inside the sum doesn't matter when the top term is a function call.
    // Powers with a constant base (E^a) keep their dedicated sort-key
    // comparison below.
    let ident_base_factor = |e: &Expr| {
      power_const_base(e).is_none()
        && matches!(
          times_term_base_exp(e).0,
          Expr::Identifier(_) | Expr::Constant(_)
        )
    };
    // A positive power of a sum against a bare sum orders by the two sums,
    // the power's exponent breaking a tie: `(-1 + x)*(1 + x)^2` and
    // `(1 + x)*(2 + x)^2` (wolframscript-verified).
    if sa == 0
      && sb == 1
      && plus_call_args(b).is_some()
      && let Some(base) = power_additive_base(a)
    {
      let ord =
        crate::functions::list_helpers_ast::sorting::canonical_cmp(base, b);
      if ord != std::cmp::Ordering::Equal {
        return ord;
      }
    }
    if sa == 1
      && sb == 0
      && plus_call_args(a).is_some()
      && let Some(base) = power_additive_base(b)
    {
      let ord =
        crate::functions::list_helpers_ast::sorting::canonical_cmp(a, base);
      if ord != std::cmp::Ordering::Equal {
        return ord;
      }
    }
    // A power of a named constant against a sum of constants follows the
    // same top-term rule: `(1 + E)/Pi` is `Times[1 + E, Pi^-1]`,
    // `(1 + E)/Catalan` is `Times[Catalan^-1, 1 + E]`.
    let constant_power_vs_constant_sum = |factor: &Expr, sum: &Expr| {
      matches!(
        extract_base_exponent_ref(factor).0.as_ref(),
        Expr::Constant(_)
      ) && power_const_base(factor).is_some()
        && !has_free_variables(sum)
    };
    if sa == 0
      && sb == 1
      && let Some(pargs) = plus_call_args(b)
      && (ident_base_factor(a) || constant_power_vs_constant_sum(a, b))
    {
      return order_factor_vs_additive(a, pargs);
    }
    if sa == 1
      && sb == 0
      && let Some(pargs) = plus_call_args(a)
      && (ident_base_factor(b) || constant_power_vs_constant_sum(b, a))
    {
      return order_factor_vs_additive(b, pargs).reverse();
    }
    // Plain function-call factors (and their powers / curried calls) vs a
    // canonical Plus: same top-term rule, so `f[x]*(1 + f[x])` keeps f[x]
    // first while `(1 + f[x])*g[x]` stays additive-first.
    if (sa == 2 || sa == 3)
      && sb == 1
      && let Some(pargs) = plus_call_args(b)
    {
      return order_factor_vs_additive(a, pargs);
    }
    if sa == 1
      && (sb == 2 || sb == 3)
      && let Some(pargs) = plus_call_args(a)
    {
      return order_factor_vs_additive(b, pargs).reverse();
    }
    if sa == 0 && sb == 1 {
      // a is Identifier, b is additive
      if additive_contains_negated(b, a)
        || additive_is_neg_const_plus_ident(b, a)
      {
        return std::cmp::Ordering::Greater; // b (additive) before a (identifier)
      }
      // Power with constant base (e.g. E^a) vs additive polynomial:
      // compare by sort key so polynomial sorts before E^a when its
      // variable comes before 'E' alphabetically (case-insensitive).
      // Only applies when the Power base is a constant (E, Pi, etc.)
      // and the additive has free variables (is a polynomial, not numeric).
      if let Some(base) = power_const_base(a)
        && has_free_variables(b)
      {
        let bk = crate::functions::list_helpers_ast::sorting::expr_sort_key(b);
        let ord =
          crate::functions::list_helpers_ast::rendered_form_order(&base, &bk);
        if ord != 0 {
          return if ord > 0 {
            std::cmp::Ordering::Less
          } else {
            std::cmp::Ordering::Greater
          };
        }
      }
      // Bare identifier vs additive: the additive sorts BEFORE the
      // identifier when its highest-key arg is alphabetically smaller
      // (matches Wolfram `Order[Plus[2,a,b], z] = 1`). Only applies
      // for true bare identifiers — Power[x, n] keeps its existing
      // comparison behavior against additives.
      if is_bare_identifier(a) {
        let ak = crate::functions::list_helpers_ast::sorting::expr_sort_key(a);
        let bk = crate::functions::list_helpers_ast::sorting::expr_sort_key(b);
        let ord =
          crate::functions::list_helpers_ast::rendered_form_order(&bk, &ak);
        if ord > 0 {
          return std::cmp::Ordering::Greater; // additive first
        }
        if ord < 0 {
          return std::cmp::Ordering::Less; // identifier first
        }
      }
    } else if sa == 1 && sb == 0 {
      // a is additive, b is Identifier
      if additive_contains_negated(a, b)
        || additive_is_neg_const_plus_ident(a, b)
      {
        return std::cmp::Ordering::Less; // a (additive) before b (identifier)
      }
      // Additive polynomial vs Power with constant base (e.g. E^a):
      // compare by sort key.
      if let Some(base) = power_const_base(b)
        && has_free_variables(a)
      {
        let ak = crate::functions::list_helpers_ast::sorting::expr_sort_key(a);
        let ord =
          crate::functions::list_helpers_ast::rendered_form_order(&ak, &base);
        if ord != 0 {
          return if ord > 0 {
            std::cmp::Ordering::Less
          } else {
            std::cmp::Ordering::Greater
          };
        }
      }
      // Mirror of the (identifier, additive) case above — only applies
      // when b is a bare identifier so Power factors keep their
      // existing comparison behavior.
      if is_bare_identifier(b) {
        let ak = crate::functions::list_helpers_ast::sorting::expr_sort_key(a);
        let bk = crate::functions::list_helpers_ast::sorting::expr_sort_key(b);
        let ord =
          crate::functions::list_helpers_ast::rendered_form_order(&ak, &bk);
        if ord > 0 {
          return std::cmp::Ordering::Less; // additive first
        }
        if ord < 0 {
          return std::cmp::Ordering::Greater; // identifier first
        }
      }
    }
    return sa.cmp(&sb);
  }
  // A power of a sum (`Sqrt[1 + x]`, `(1 + x)^2`) deliberately shares the
  // identifier sub-priority, so the additive top-term rule above never sees
  // it. Apply that same rule here, against the sum inside the power:
  // `x*Sqrt[1 + x]` and `x*(1 + x)^2`, but `Sqrt[1 - x]*x` and `(1 + x)^2*y`.
  if sa == 0 && sb == 0 {
    // A sum holding the negation of the other factor's base (`(x - y)^-1`
    // against `y^-1`) has its own rule further down; leave it to that.
    let applies = |factor: &Expr, base: &Expr| {
      power_const_base(factor).is_none()
        && matches!(
          times_term_base_exp(factor).0,
          Expr::Identifier(_) | Expr::Constant(_)
        )
        && (times_term_base_exp(factor).1.is_some_and(|x| x > 0.0)
          || !additive_contains_negated(base, &times_term_base_exp(factor).0))
    };
    match (power_additive_base(a), power_additive_base(b)) {
      (None, Some(base)) if applies(a, base) => {
        if let Some(pargs) = plus_call_args(base) {
          return order_factor_vs_additive(a, pargs);
        }
      }
      (Some(base), None) if applies(b, base) => {
        if let Some(pargs) = plus_call_args(base) {
          return order_factor_vs_additive(b, pargs).reverse();
        }
      }
      _ => {}
    }
  }
  // For FunctionCall with same head, compare arguments structurally
  if let (
    Expr::FunctionCall { name: na, args: aa },
    Expr::FunctionCall { name: nb, args: ab },
  ) = (a, b)
    && na == nb
  {
    // For Power, use sort-key comparison on bases to match Wolfram's
    // Times ordering (e.g. Power[Plus[a,b],-2] before Power[s,-1]
    // because sort key "b" < "s")
    if na == "Power" && aa.len() == 2 && ab.len() == 2 {
      let ak =
        crate::functions::list_helpers_ast::sorting::expr_sort_key(&aa[0]);
      let bk =
        crate::functions::list_helpers_ast::sorting::expr_sort_key(&ab[0]);
      let ord =
        crate::functions::list_helpers_ast::rendered_form_order(&ak, &bk);
      if ord > 0 {
        return std::cmp::Ordering::Less;
      }
      if ord < 0 {
        return std::cmp::Ordering::Greater;
      }
      // Equal sort keys: tie-break with full base string comparison
      // e.g. Plus[-1, x] vs Plus[1, x] both have sort key "x"
      // but "-1 + x" < "1 + x" lexicographically
      let full_a = expr_to_string(&aa[0]);
      let full_b = expr_to_string(&ab[0]);
      let full_ord = crate::functions::list_helpers_ast::rendered_form_order(
        &full_a, &full_b,
      );
      if full_ord > 0 {
        return std::cmp::Ordering::Less;
      }
      if full_ord < 0 {
        return std::cmp::Ordering::Greater;
      }
      // Equal bases: compare exponents
      let exp_ord =
        crate::functions::list_helpers_ast::compare_exprs(&aa[1], &ab[1]);
      if exp_ord > 0 {
        return std::cmp::Ordering::Less;
      }
      if exp_ord < 0 {
        return std::cmp::Ordering::Greater;
      }
      return std::cmp::Ordering::Equal;
    }
    // Same head: compare arguments using Wolfram canonical ordering.
    // For Plus (Orderless), Wolfram compares the highest-degree term first.
    // Since Plus args are stored in ascending-degree order, we iterate in
    // reverse. When one Plus runs out of terms, it sorts AFTER (the Plus
    // with more terms comes first).
    if na == "Plus" {
      let mut ia = aa.iter().rev();
      let mut ib = ab.iter().rev();
      loop {
        match (ia.next(), ib.next()) {
          (Some(x), Some(y)) => {
            let ord = crate::functions::list_helpers_ast::compare_exprs(x, y);
            if ord > 0 {
              return std::cmp::Ordering::Less;
            }
            if ord < 0 {
              return std::cmp::Ordering::Greater;
            }
          }
          (Some(_), None) => return std::cmp::Ordering::Less,
          (None, Some(_)) => return std::cmp::Ordering::Greater,
          (None, None) => return std::cmp::Ordering::Equal,
        }
      }
    }
    return same_head_args_order(aa, ab);
  }
  // For power-like expressions, use sort-key comparison on bases
  // to match Wolfram's Times ordering. This handles both same-variant
  // (e.g. both BinaryOp::Power) and cross-variant (BinaryOp vs FunctionCall) cases.
  let is_power_like = |e: &Expr| -> bool {
    matches!(
      e,
      Expr::BinaryOp {
        op: BinaryOperator::Power,
        ..
      }
    ) || matches!(e, Expr::FunctionCall { name, args } if (name == "Power" && args.len() == 2))
      || is_sqrt(e).is_some()
  };
  if is_power_like(a) && is_power_like(b) {
    // If both bases are integers, compare them numerically (not lexically).
    // Wolfram orders Power[2, 1/4] before Power[15, 1/2], but lex string
    // order treats "2" > "15" because '2' > '1'.
    let (base_a_pre, _) = extract_base_exponent_ref(a);
    let base_a_pre = base_a_pre.as_ref();
    let (base_b_pre, _) = extract_base_exponent_ref(b);
    let base_b_pre = base_b_pre.as_ref();
    if let (Expr::Integer(ia), Expr::Integer(ib)) = (&base_a_pre, &base_b_pre) {
      match ia.cmp(ib) {
        std::cmp::Ordering::Less => return std::cmp::Ordering::Less,
        std::cmp::Ordering::Greater => return std::cmp::Ordering::Greater,
        std::cmp::Ordering::Equal => {}
      }
    }
    let ak = crate::functions::list_helpers_ast::sorting::expr_sort_key(a);
    let bk = crate::functions::list_helpers_ast::sorting::expr_sort_key(b);
    let ord = crate::functions::list_helpers_ast::rendered_form_order(&ak, &bk);
    if ord > 0 {
      return std::cmp::Ordering::Less;
    } else if ord < 0 {
      return std::cmp::Ordering::Greater;
    }
    // Equal sort keys: when both bases are function calls with the same head
    // (e.g. f[1] vs f[2]), compare structurally to disambiguate.
    // This matches Wolfram's ordering where Power[f[1], -2] sorts before
    // Power[f[2], 2] (base argument 1 < 2).
    let (base_a, exp_a) = extract_base_exponent(a);
    let (base_b, exp_b) = extract_base_exponent(b);
    let same_fn_base = matches!(
      (&base_a, &base_b),
      (Expr::FunctionCall { name: na, .. }, Expr::FunctionCall { name: nb, .. })
        if na == nb && na != "Plus" && na != "Times"
    );
    // For Plus bases with the same arity, compare structurally.
    // e.g. Plus[-1, x] vs Plus[1, x]: both have sort key "x" and same
    // arg count, but -1 < 1 so (-1+x)^(-1/2) should sort before (1+x)^(-1/2).
    // Don't do this for different arities — let string-length fallback handle
    // e.g. Plus[a, b] vs Plus[1, a, b] where shorter is "simpler".
    let same_arity_plus_base = matches!(
      (&base_a, &base_b),
      (Expr::FunctionCall { name: na, args: aa }, Expr::FunctionCall { name: nb, args: ab })
        if na == "Plus" && nb == "Plus" && aa.len() == ab.len()
    ) || matches!(
      (&base_a, &base_b),
      (
        Expr::BinaryOp {
          op: BinaryOperator::Plus,
          ..
        },
        Expr::BinaryOp {
          op: BinaryOperator::Plus,
          ..
        }
      )
    );
    if same_fn_base || same_arity_plus_base {
      let base_cmp = compare_expr_canonical(&base_a, &base_b);
      if base_cmp != std::cmp::Ordering::Equal {
        return base_cmp;
      }
      // Same base: compare exponents
      let exp_ord =
        crate::functions::list_helpers_ast::compare_exprs(&exp_a, &exp_b);
      if exp_ord > 0 {
        return std::cmp::Ordering::Less;
      } else if exp_ord < 0 {
        return std::cmp::Ordering::Greater;
      }
    }
    // Tiebreak when one Power-like factor's base is an Identifier and the
    // other's base is an additive expression that contains the negation of
    // that identifier (or has the form Plus[neg_const, ident]). Wolfram
    // sorts the additive base FIRST so e.g. `(x-y)^-1 * y^-1` displays as
    // `1/((x-y)*y)`, not `1/(y*(x-y))`. Without this rule, the two factors
    // share sort key "y" and string-length fallback puts the shorter one
    // (y^-1) first, which is wrong.
    let base_a_is_ident =
      matches!(&base_a, Expr::Identifier(_) | Expr::Constant(_));
    let base_b_is_ident =
      matches!(&base_b, Expr::Identifier(_) | Expr::Constant(_));
    let is_additive = |e: &Expr| -> bool {
      matches!(
        e,
        Expr::BinaryOp {
          op: BinaryOperator::Plus | BinaryOperator::Minus,
          ..
        }
      ) || matches!(e, Expr::FunctionCall { name, .. } if name == "Plus")
    };
    let base_a_is_additive = is_additive(&base_a);
    let base_b_is_additive = is_additive(&base_b);
    if base_a_is_ident
      && base_b_is_additive
      && (additive_contains_negated(&base_b, &base_a)
        || additive_is_neg_const_plus_ident(&base_b, &base_a))
    {
      return std::cmp::Ordering::Greater; // additive base first
    }
    if base_b_is_ident
      && base_a_is_additive
      && (additive_contains_negated(&base_a, &base_b)
        || additive_is_neg_const_plus_ident(&base_a, &base_b))
    {
      return std::cmp::Ordering::Less; // additive base first
    }
    // Fall back to string length then alphabetical
    let as_str = expr_to_string(a);
    let bs_str = expr_to_string(b);
    let len_cmp = as_str.len().cmp(&bs_str.len());
    if len_cmp != std::cmp::Ordering::Equal {
      return len_cmp;
    }
    let str_ord =
      crate::functions::list_helpers_ast::rendered_form_order(&as_str, &bs_str);
    if str_ord > 0 {
      return std::cmp::Ordering::Less;
    } else if str_ord < 0 {
      return std::cmp::Ordering::Greater;
    }
    // Exactly equal: fall through
  }
  if std::mem::discriminant(a) == std::mem::discriminant(b) {
    compare_expr_canonical(a, b)
  } else {
    // Use sort-key based comparison with rendered_form_order (case-insensitive)
    // to avoid ASCII case artifacts (e.g. 'S' < 'a' in ASCII would incorrectly
    // put Sqrt[x] before identifier a).
    let ak = crate::functions::list_helpers_ast::sorting::expr_sort_key(a);
    let bk = crate::functions::list_helpers_ast::sorting::expr_sort_key(b);
    let ord = crate::functions::list_helpers_ast::rendered_form_order(&ak, &bk);
    if ord > 0 {
      std::cmp::Ordering::Less
    } else if ord < 0 {
      std::cmp::Ordering::Greater
    } else {
      // Equal sort keys: a power of a product orders canonically against
      // the symbol it ends with, as in Wolfram (`w*(m*w)^(1/4)`); anything
      // else by its printed form (`Sqrt[1 - x]*x`).
      let product_power = |e: &Expr| {
        matches!(
          extract_base_exponent_ref(e).0.as_ref(),
          Expr::FunctionCall { name, .. } if name == "Times"
        )
      };
      let canonical = if product_power(a) || product_power(b) {
        crate::functions::list_helpers_ast::compare_exprs(a, b)
      } else {
        0
      };
      match canonical {
        o if o > 0 => std::cmp::Ordering::Less,
        o if o < 0 => std::cmp::Ordering::Greater,
        _ => expr_to_string(a).cmp(&expr_to_string(b)),
      }
    }
  }
}

/// If the expression is a Power with a constant base (e.g. E^a, Pi^x, 2^n),
/// return the sort key of the base. Returns None if the base is a variable.
fn power_const_base(e: &Expr) -> Option<String> {
  let base = match e {
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      left,
      ..
    } => left.as_ref(),
    Expr::FunctionCall { name, args } if name == "Power" && args.len() == 2 => {
      &args[0]
    }
    _ => return None,
  };
  match base {
    Expr::Constant(c) => Some(c.clone()),
    Expr::Integer(_) | Expr::Real(_) => Some(expr_to_string(base)),
    _ => None,
  }
}

/// Check if an additive expression contains a given identifier with a negative coefficient.
/// For example, `(x - y)` contains `y` negated, but `(x + y)` does not.
fn additive_contains_negated(additive: &Expr, ident: &Expr) -> bool {
  let ident_name = match ident {
    Expr::Identifier(name) => name.as_str(),
    Expr::Constant(name) => name.as_str(),
    _ => return false,
  };
  match additive {
    Expr::BinaryOp {
      op: BinaryOperator::Minus,
      right,
      ..
    } => {
      // a - b: check if b == ident
      matches!(right.as_ref(), Expr::Identifier(name) if name == ident_name)
    }
    Expr::BinaryOp {
      op: BinaryOperator::Plus,
      left,
      right,
    } => {
      // Check if either side is -ident (UnaryMinus(ident) or Times(-1, ident))
      has_negated_ident(left, ident_name)
        || has_negated_ident(right, ident_name)
    }
    Expr::FunctionCall { name, args } if name == "Plus" => {
      args.iter().any(|arg| has_negated_ident(arg, ident_name))
    }
    _ => false,
  }
}

/// Check if an expression is a negated form of the given identifier.
fn has_negated_ident(expr: &Expr, ident_name: &str) -> bool {
  match expr {
    Expr::UnaryOp {
      op: UnaryOperator::Minus,
      operand,
    } => {
      matches!(operand.as_ref(), Expr::Identifier(name) if name == ident_name)
    }
    Expr::BinaryOp {
      op: BinaryOperator::Times,
      left,
      right,
    } => {
      (matches!(left.as_ref(), Expr::Integer(n) if *n < 0)
        && matches!(right.as_ref(), Expr::Identifier(name) if name == ident_name))
        || (matches!(right.as_ref(), Expr::Integer(n) if *n < 0)
          && matches!(left.as_ref(), Expr::Identifier(name) if name == ident_name))
    }
    Expr::FunctionCall { name, args }
      if name == "Times"
        && args.len() == 2
        && args.iter().any(|a| matches!(a, Expr::Integer(n) if *n < 0))
        && args
          .iter()
          .any(|a| matches!(a, Expr::Identifier(n) if n == ident_name)) =>
    {
      true
    }
    _ => false,
  }
}

/// Check if `additive` is Plus[n, var] where n is a negative number
/// and var is the same identifier as `ident`.
/// This handles the case (-3 + x)*x where the constant is negative
/// but x itself is not negated in the Plus.
pub fn additive_is_neg_const_plus_ident(additive: &Expr, ident: &Expr) -> bool {
  let ident_name = match ident {
    Expr::Identifier(name) | Expr::Constant(name) => name.as_str(),
    _ => return false,
  };

  let is_same_ident = |a: &Expr| -> bool {
    matches!(a, Expr::Identifier(n) | Expr::Constant(n) if n == ident_name)
  };

  // Negative rationals and reals count like negative integers:
  // wolframscript writes (-67/2 + x)*x and (-17.5 + x)*x, sum first,
  // while positive constants keep the factor first (x*(17/2 + x)).
  let is_neg_num = |a: &Expr| -> bool {
    match a {
      Expr::Integer(n) => *n < 0,
      Expr::Real(r) => *r < 0.0,
      Expr::FunctionCall { name, args }
        if name == "Rational" && args.len() == 2 =>
      {
        matches!(&args[0], Expr::Integer(n) if *n < 0)
      }
      _ => false,
    }
  };

  // Check for FunctionCall Plus with exactly 2 args: negative number and same variable
  if let Expr::FunctionCall { name, args } = additive
    && name == "Plus"
    && args.len() == 2
  {
    let has_neg_num = args.iter().any(is_neg_num);
    let has_ident = args.iter().any(&is_same_ident);
    return has_neg_num && has_ident;
  }

  // Check for BinaryOp Plus with negative number and same variable
  if let Expr::BinaryOp {
    op: BinaryOperator::Plus,
    left,
    right,
  } = additive
  {
    let (l, r) = (left.as_ref(), right.as_ref());
    let has_neg_num = is_neg_num(l) || is_neg_num(r);
    let has_ident = is_same_ident(l) || is_same_ident(r);
    return has_neg_num && has_ident;
  }

  false
}

/// Multiply two exponent expressions, simplifying common cases.
/// E.g. Rational[1,2] * Integer(-1) → Rational[-1,2]
fn multiply_exponents(a: &Expr, b: &Expr) -> Expr {
  match (a, b) {
    (Expr::Integer(x), Expr::Integer(y)) => Expr::Integer(x * y),
    (Expr::FunctionCall { name, args }, Expr::Integer(m))
    | (Expr::Integer(m), Expr::FunctionCall { name, args })
      if name == "Rational" && args.len() == 2 =>
    {
      if let (Expr::Integer(n), Expr::Integer(d)) = (&args[0], &args[1]) {
        make_rational(n * m, *d)
      } else {
        times2(a.clone(), b.clone())
      }
    }
    _ => times2(a.clone(), b.clone()),
  }
}

/// Extract (base, exponent) from an expression for power combining in Times.
/// Check if an expression is "numeric-like" — consists only of integers,
/// constants (E, Pi), rationals, and products/powers thereof.
/// Used to decide whether Sqrt merging is safe (avoids merging Sqrt[x]*Sqrt[y]).
fn is_numeric_like(expr: &Expr) -> bool {
  match expr {
    Expr::Integer(_) | Expr::BigInteger(_) | Expr::Real(_) => true,
    Expr::Constant(_) => true,
    Expr::FunctionCall { name, args }
      if name == "Rational" && args.len() == 2 =>
    {
      true
    }
    Expr::FunctionCall { name, args } if name == "Times" => {
      args.iter().all(is_numeric_like)
    }
    Expr::BinaryOp {
      op: BinaryOperator::Times,
      left,
      right,
    } => is_numeric_like(left) && is_numeric_like(right),
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      left,
      right,
    } => is_numeric_like(left) && is_numeric_like(right),
    _ => is_positive_numeric_call(expr),
  }
}

/// Whether `e` is a function at numbers with a positive value (`Log[2]`,
/// `Gamma[1/3]`), or an integer power of one. Under a radical it is a
/// constant like `Pi`: `Sqrt[2] Sqrt[Log[2]]` is `Sqrt[2 Log[2]]`.
fn is_positive_numeric_call(e: &Expr) -> bool {
  let (base, exp) = match e {
    Expr::FunctionCall { name, args } if name == "Power" && args.len() == 2 => {
      (&args[0], Some(&args[1]))
    }
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      left,
      right,
    } => (left.as_ref(), Some(right.as_ref())),
    _ => (e, None),
  };
  exp.is_none_or(|k| matches!(k, Expr::Integer(_)))
    && matches!(base, Expr::FunctionCall { name, .. } if !matches!(
      name.as_str(),
      "Plus" | "Times" | "Power" | "Sqrt" | "Rational" | "Complex"
        | "Root" | "AlgebraicNumber" | "Quantity"
    ))
    && crate::functions::predicate_ast::is_numeric_q(base)
    && try_eval_to_f64(base).is_some_and(|v| v > 0.0)
}

thread_local! {
  /// Set while a radical merged with a numeric sum is being built.
  static SUM_RADICAL_MERGE: std::cell::Cell<bool> =
    const { std::cell::Cell::new(false) };
}

/// x → (x, 1), x^n → (x, n), Sqrt[x] → (x, 1/2)
/// Power[Sqrt[x], n] → (x, n/2), Power[x^a, b] → (x, a*b)
pub(crate) fn extract_base_exponent(expr: &Expr) -> (Expr, Expr) {
  let (base, exp) = extract_base_exponent_ref(expr);
  (base.into_owned(), exp.into_owned())
}

/// `extract_base_exponent`, borrowing the parts of `expr` it returns as they
/// are: `Times` splits every factor this way, and copying each base was a
/// large part of multiplying products of calls.
fn extract_base_exponent_ref(expr: &Expr) -> (Cow<'_, Expr>, Cow<'_, Expr>) {
  match expr {
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      left,
      right,
    } => {
      // Only recurse into nested powers when the outer exponent is an integer.
      // For symbolic exponents like (x^(-1))^(1+n/2), keep the inner Power
      // as the base to match Wolfram's canonical form.
      if matches!(right.as_ref(), Expr::Integer(_)) {
        let (inner_base, inner_exp) = extract_base_exponent_ref(left);
        if matches!(inner_exp.as_ref(), Expr::Integer(1)) {
          (Cow::Borrowed(&**left), Cow::Borrowed(&**right))
        } else {
          (
            inner_base,
            Cow::Owned(multiply_exponents(&inner_exp, right)),
          )
        }
      } else {
        (Cow::Borrowed(&**left), Cow::Borrowed(&**right))
      }
    }
    expr if is_sqrt(expr).is_some() => (
      Cow::Borrowed(is_sqrt(expr).unwrap()),
      Cow::Owned(make_rational(1, 2)),
    ),
    Expr::FunctionCall { name, args } if name == "Power" && args.len() == 2 => {
      // Only recurse when outer exponent is integer
      if matches!(&args[1], Expr::Integer(_)) {
        let (inner_base, inner_exp) = extract_base_exponent_ref(&args[0]);
        if matches!(inner_exp.as_ref(), Expr::Integer(1)) {
          (Cow::Borrowed(&args[0]), Cow::Borrowed(&args[1]))
        } else {
          (
            inner_base,
            Cow::Owned(multiply_exponents(&inner_exp, &args[1])),
          )
        }
      } else {
        (Cow::Borrowed(&args[0]), Cow::Borrowed(&args[1]))
      }
    }
    _ => (Cow::Borrowed(expr), Cow::Owned(Expr::Integer(1))),
  }
}

/// Reciprocal trig/hyperbolic head → its primary partner (Csc → Sin, …).
fn reciprocal_trig_primary(head: &str) -> Option<&'static str> {
  Some(match head {
    "Csc" => "Sin",
    "Sec" => "Cos",
    "Cot" => "Tan",
    "Csch" => "Sinh",
    "Sech" => "Cosh",
    "Coth" => "Tanh",
    _ => return None,
  })
}

/// Primary trig/hyperbolic head → its reciprocal partner (Sin → Csc, …).
fn primary_trig_reciprocal(head: &str) -> Option<&'static str> {
  Some(match head {
    "Sin" => "Csc",
    "Cos" => "Sec",
    "Tan" => "Cot",
    "Sinh" => "Csch",
    "Cosh" => "Sech",
    "Tanh" => "Coth",
    _ => return None,
  })
}

/// A trig or hyperbolic head → the head of its reciprocal (both ways).
fn trig_reciprocal_partner(head: &str) -> Option<&'static str> {
  reciprocal_trig_primary(head).or_else(|| primary_trig_reciprocal(head))
}

/// Wolfram's automatic reductions of two trig (or hyperbolic) factors of
/// the same argument in a product: the pair on the left combines into the
/// head on the right (`None` cancels to 1), one power at a time —
/// `Cos[x]*Csc[x]` is `Cot[x]`, `Cos[x]^2*Csc[x]` is `Cos[x]*Cot[x]`,
/// `Sin[x]*Csc[x]` is 1. wolframscript-verified for every pair.
const TRIG_PAIR_RULES: &[(&str, &str, Option<&str>)] = &[
  ("Sin", "Csc", None),
  ("Cos", "Sec", None),
  ("Tan", "Cot", None),
  ("Cos", "Csc", Some("Cot")),
  ("Sin", "Sec", Some("Tan")),
  ("Tan", "Csc", Some("Sec")),
  ("Cot", "Sec", Some("Csc")),
  ("Tan", "Cos", Some("Sin")),
  ("Cot", "Sin", Some("Cos")),
  ("Sinh", "Csch", None),
  ("Cosh", "Sech", None),
  ("Tanh", "Coth", None),
  ("Cosh", "Csch", Some("Coth")),
  ("Sinh", "Sech", Some("Tanh")),
  ("Tanh", "Csch", Some("Sech")),
  ("Coth", "Sech", Some("Csch")),
  ("Tanh", "Cosh", Some("Sinh")),
  ("Coth", "Sinh", Some("Cosh")),
];

/// Apply `TRIG_PAIR_RULES` to the factors of a product: trig factors with
/// positive integer exponents are grouped by argument and reduced until no
/// rule applies (`Cos[x]^2/Sin[x]^3` → `Cot[x]^2*Csc[x]`,
/// `Tan[x]*Cos[x]*Csc[x]` → 1). Everything else passes through untouched.
fn combine_trig_pairs(args: Vec<Expr>) -> Vec<Expr> {
  const TRIG_HEADS: &[&str] = &[
    "Sin", "Cos", "Tan", "Cot", "Sec", "Csc", "Sinh", "Cosh", "Tanh", "Coth",
    "Sech", "Csch",
  ];
  // (argument key, argument, head → exponent)
  let mut groups: Vec<(String, Expr, Vec<(&'static str, i128)>)> = Vec::new();
  let mut passthrough: Vec<usize> = Vec::new();
  for (i, arg) in args.iter().enumerate() {
    let (base, exp) = extract_base_exponent_ref(arg);
    let entry = match (base.as_ref(), exp.as_ref()) {
      (Expr::FunctionCall { name, args: fa }, Expr::Integer(n))
        if fa.len() == 1 && *n > 0 =>
      {
        TRIG_HEADS
          .iter()
          .find(|h| **h == name.as_str())
          .map(|h| (*h, fa[0].clone(), *n))
      }
      _ => None,
    };
    let Some((head, farg, n)) = entry else {
      passthrough.push(i);
      continue;
    };
    let key = expr_to_string(&farg);
    let group = if let Some(g) = groups.iter_mut().find(|g| g.0 == key) {
      g
    } else {
      groups.push((key, farg, Vec::new()));
      groups.last_mut().unwrap()
    };
    match group.2.iter_mut().find(|(h, _)| *h == head) {
      Some(slot) => slot.1 += n,
      None => group.2.push((head, n)),
    }
  }
  if groups.iter().all(|g| g.2.len() < 2) {
    return args;
  }
  let mut out: Vec<Expr> =
    passthrough.into_iter().map(|i| args[i].clone()).collect();
  for (_, farg, mut heads) in groups {
    let mut changed = true;
    while changed {
      changed = false;
      for (x, y, z) in TRIG_PAIR_RULES {
        let ex = heads.iter().find(|(h, _)| h == x).map(|(_, n)| *n);
        let ey = heads.iter().find(|(h, _)| h == y).map(|(_, n)| *n);
        let (Some(ex), Some(ey)) = (ex, ey) else {
          continue;
        };
        let m = ex.min(ey);
        if m <= 0 {
          continue;
        }
        for (h, n) in &mut heads {
          if h == x || h == y {
            *n -= m;
          }
        }
        if let Some(z) = z {
          match heads.iter_mut().find(|(h, _)| h == z) {
            Some(slot) => slot.1 += m,
            None => heads.push((z, m)),
          }
        }
        heads.retain(|(_, n)| *n != 0);
        changed = true;
      }
    }
    for (head, n) in heads {
      let f = call1(head, farg.clone());
      out.push(if n == 1 { f } else { pow(f, Expr::Integer(n)) });
    }
  }
  out
}

/// Primary trig/hyperbolic head → itself as a 'static string.
fn primary_trig_self(head: &str) -> Option<&'static str> {
  Some(match head {
    "Sin" => "Sin",
    "Cos" => "Cos",
    "Tan" => "Tan",
    "Sinh" => "Sinh",
    "Cosh" => "Cosh",
    "Tanh" => "Tanh",
    _ => return None,
  })
}

/// Combine a trig/hyperbolic function with its own reciprocal in a product:
/// Sin[x]^a Csc[x]^b → Sin[x]^(a-b), rendered as Csc[x]^(b-a) when the net
/// power is a negative integer. This mirrors Wolfram's automatic reduction
/// (e.g. Sin[x] Csc[x] → 1, Sin[x]^2 Csc[x] → Sin[x], Csc[x]/Sin[x] → Csc[x]^2).
///
/// Only a genuine reciprocal PAIR is touched: a family group must hold at
/// least two factors and at least one reciprocal head. Lone factors
/// (Csc[x], 1/Sin[x]) and cross-function quotients (Cos[x]/Sin[x] → Cot[x])
/// are deliberately left as-is — Wolfram's broader trig-power canonicalization
/// is a separate, form-divergent concern.
fn combine_reciprocal_trig(
  args: Vec<Expr>,
) -> Result<Vec<Expr>, InterpreterError> {
  struct Grp {
    primary: &'static str,
    arg: Expr,
    key: String,
    count: usize,
    exps: Vec<Expr>,
    has_recip: bool,
  }
  let negate_exp = |e: &Expr| -> Expr {
    match e {
      Expr::Integer(n) => Expr::Integer(-n),
      _ => times_ast(&[Expr::Integer(-1), e.clone()])
        .unwrap_or_else(|_| neg(e.clone())),
    }
  };

  let mut groups: Vec<Grp> = Vec::new();
  let mut group_of: Vec<Option<usize>> = vec![None; args.len()];
  for (i, arg) in args.iter().enumerate() {
    let (base, exp) = extract_base_exponent_ref(arg);
    let (head, farg) = match base.as_ref() {
      Expr::FunctionCall { name, args: fargs } if fargs.len() == 1 => {
        (name.as_str(), &fargs[0])
      }
      _ => continue,
    };
    let (primary, is_recip) = if let Some(p) = reciprocal_trig_primary(head) {
      (p, true)
    } else if let Some(p) = primary_trig_self(head) {
      (p, false)
    } else {
      continue;
    };
    // (Powers that are no whole numbers are `absorb_into_trig_powers`'.)
    if !matches!(exp.as_ref(), Expr::Integer(_)) {
      continue;
    }
    let signed = if is_recip {
      negate_exp(&exp)
    } else {
      exp.into_owned()
    };
    let key = format!("{}|{}", primary, expr_to_string(farg));
    if let Some(gi) = groups.iter().position(|g| g.key == key) {
      groups[gi].count += 1;
      groups[gi].exps.push(signed);
      groups[gi].has_recip |= is_recip;
      group_of[i] = Some(gi);
    } else {
      group_of[i] = Some(groups.len());
      groups.push(Grp {
        primary,
        arg: farg.clone(),
        key,
        count: 1,
        exps: vec![signed],
        has_recip: is_recip,
      });
    }
  }

  // A group qualifies for combining only with ≥2 factors and a reciprocal head.
  let qualifies: Vec<bool> =
    groups.iter().map(|g| g.count >= 2 && g.has_recip).collect();
  if !qualifies.iter().any(|q| *q) {
    return Ok(args);
  }

  let mut combined: Vec<Expr> = Vec::new();
  for (gi, g) in groups.iter().enumerate() {
    if !qualifies[gi] {
      continue;
    }
    let net = plus_ast(&g.exps)?;
    match &net {
      Expr::Integer(0) => {} // Sin[x]^0 = 1, contributes nothing
      Expr::Integer(n) if *n < 0 => {
        let recip = primary_trig_reciprocal(g.primary).unwrap();
        let f = call1(recip, g.arg.clone());
        combined.push(if *n == -1 {
          f
        } else {
          power_two(&f, &Expr::Integer(-n))?
        });
      }
      _ => {
        let f = call1(g.primary, g.arg.clone());
        combined.push(if matches!(&net, Expr::Integer(1)) {
          f
        } else {
          power_two(&f, &net)?
        });
      }
    }
  }

  let mut out: Vec<Expr> = Vec::new();
  for (i, a) in args.into_iter().enumerate() {
    let keep = match group_of[i] {
      Some(gi) => !qualifies[gi],
      None => true,
    };
    if keep {
      out.push(a);
    }
  }
  out.extend(combined);
  Ok(out)
}

/// Whole powers of circular (or hyperbolic) functions go into a power of the
/// same argument that is none: `Sec[x]^(3/2) Tan[x]` is
/// `Sec[x]^(5/2)*Sin[x]`, `Sqrt[Cos[x]] Sec[x]` is `1/Sqrt[Cos[x]]` and
/// `Sqrt[Csc[x]] Tan[x]` `Sec[x]/Sqrt[Csc[x]]`. Such powers of different
/// functions stay apart.
fn absorb_into_trig_powers(
  args: Vec<Expr>,
) -> Result<Vec<Expr>, InterpreterError> {
  const FAMILIES: [[&str; 6]; 2] = [
    ["Sin", "Cos", "Tan", "Csc", "Sec", "Cot"],
    ["Sinh", "Cosh", "Tanh", "Csch", "Sech", "Coth"],
  ];
  struct Group {
    family: usize,
    arg: Expr,
    key: String,
    members: Vec<usize>,
    powers: Vec<(usize, Expr)>,
    sine: i128,
    cosine: i128,
  }
  let classify = |f: &Expr| -> Option<(usize, usize, Expr, Expr)> {
    let (base, exp) = extract_base_exponent_ref(f);
    let Expr::FunctionCall { name, args } = base.as_ref() else {
      return None;
    };
    let [arg] = args.as_slice() else {
      return None;
    };
    FAMILIES.iter().enumerate().find_map(|(family, heads)| {
      let head = heads.iter().position(|h| h == name)?;
      Some((family, head, arg.clone(), exp.as_ref().clone()))
    })
  };
  let classified: Vec<_> = args.iter().map(classify).collect();
  let fractional = classified
    .iter()
    .flatten()
    .any(|(_, _, _, exp)| !matches!(exp, Expr::Integer(_)));
  if !fractional || classified.iter().flatten().nth(1).is_none() {
    return Ok(args);
  }
  let mut groups: Vec<Group> = Vec::new();
  for (i, entry) in classified.into_iter().enumerate() {
    let Some((family, head, arg, exp)) = entry else {
      continue;
    };
    let key = expr_to_string(&arg);
    let at = groups
      .iter()
      .position(|g| g.family == family && g.key == key)
      .unwrap_or_else(|| {
        groups.push(Group {
          family,
          arg,
          key,
          members: Vec::new(),
          powers: Vec::new(),
          sine: 0,
          cosine: 0,
        });
        groups.len() - 1
      });
    let group = &mut groups[at];
    group.members.push(i);
    let Expr::Integer(n) = exp else {
      if let Some((_, total)) =
        group.powers.iter_mut().find(|(h, _)| *h == head)
      {
        *total = plus_ast(&[total.clone(), exp])?;
      } else {
        group.powers.push((head, exp));
      }
      continue;
    };
    let n = if head > 2 { -n } else { n };
    match head % 3 {
      0 => group.sine += n,
      1 => group.cosine += n,
      _ => {
        group.sine += n;
        group.cosine -= n;
      }
    }
  }
  let mut replaced = vec![false; args.len()];
  let mut added: Vec<Expr> = Vec::new();
  for mut group in groups {
    let mut changed = false;
    for kind in 0..3 {
      let share = match kind {
        0 => group.sine,
        1 => group.cosine,
        _ if group.sine == -group.cosine => group.sine,
        _ => 0,
      };
      let Some((head, exp)) =
        group.powers.iter_mut().find(|(h, _)| h % 3 == kind)
      else {
        continue;
      };
      if share == 0 {
        continue;
      }
      let share = if *head > 2 { -share } else { share };
      *exp = plus_ast(&[exp.clone(), Expr::Integer(share)])?;
      changed = true;
      match kind {
        0 => group.sine = 0,
        1 => group.cosine = 0,
        _ => (group.sine, group.cosine) = (0, 0),
      }
    }
    if !changed {
      continue;
    }
    for i in group.members {
      replaced[i] = true;
    }
    let heads = FAMILIES[group.family];
    for (head, exp) in group.powers {
      added.push(power_two(&call1(heads[head], group.arg.clone()), &exp)?);
    }
    for (kind, n) in [(0, group.sine), (1, group.cosine)] {
      if n != 0 {
        let head = heads[if n > 0 { kind } else { kind + 3 }];
        added.push(power_two(
          &call1(head, group.arg.clone()),
          &Expr::Integer(n.abs()),
        )?);
      }
    }
  }
  let mut out: Vec<Expr> = args
    .into_iter()
    .zip(replaced)
    .filter(|(_, gone)| !gone)
    .map(|(f, _)| f)
    .collect();
  out.extend(added.into_iter().filter(|f| !matches!(f, Expr::Integer(1))));
  Ok(out)
}

/// Combine like bases in a list of symbolic factors: x^a * x^b → x^(a+b)
/// The standard Wolfram symbols that denote a positive real constant.
pub fn is_pos_real_const(name: &str) -> bool {
  matches!(
    name,
    "Pi"
      | "E"
      | "EulerGamma"
      | "GoldenRatio"
      | "Catalan"
      | "Degree"
      | "Glaisher"
      | "Khinchin"
  )
}

/// A positive exact value split into its rational part and the named positive
/// constants multiplying it: `2 Pi` → `(2, 1, [Pi])`, `Pi/18` → `(1, 18,
/// [Pi])`, `3/2` → `(3, 2, [])`.
///
/// Radical canonicalization uses this to fold a rational coefficient into a
/// radicand while leaving the constants inside, the way wolframscript prints
/// `Sqrt[2 Pi]/2` as `Sqrt[Pi/2]`. Only named constants qualify: for a free
/// symbol wolframscript splits the radical instead (the Sqrt product-split
/// divergence), so rewriting those here would drift further from it.
fn split_positive_rational_and_constants(
  expr: &Expr,
) -> Option<(i128, i128, Vec<Expr>)> {
  fn rational_part(e: &Expr) -> Option<(i128, i128)> {
    match e {
      Expr::Integer(n) if *n > 0 => Some((*n, 1i128)),
      Expr::FunctionCall { name, args }
        if name == "Rational" && args.len() == 2 =>
      {
        match (&args[0], &args[1]) {
          (Expr::Integer(n), Expr::Integer(d)) if *n > 0 && *d > 0 => {
            Some((*n, *d))
          }
          _ => None,
        }
      }
      _ => None,
    }
  }
  if let Some((n, d)) = rational_part(expr) {
    return Some((n, d, Vec::new()));
  }
  let Expr::FunctionCall { name, args } = expr else {
    return None;
  };
  if name != "Times" {
    return None;
  }
  let (mut n, mut d) = (1i128, 1i128);
  let mut constants: Vec<Expr> = Vec::new();
  for factor in args {
    if let Some((fnum, fden)) = rational_part(factor) {
      n = n.checked_mul(fnum)?;
      d = d.checked_mul(fden)?;
    } else if matches!(factor,
      Expr::Identifier(name) | Expr::Constant(name)
        if is_pos_real_const(name))
      || reciprocal_pos_real_const(factor).is_some()
      || is_positive_numeric_call(factor)
    {
      constants.push(factor.clone());
    } else {
      return None;
    }
  }
  (!constants.is_empty()).then_some((n, d, constants))
}

/// The constant `c` of a reciprocal `c^-1` of a named positive constant
/// (`1/Pi`).
fn reciprocal_pos_real_const(e: &Expr) -> Option<&Expr> {
  let (base, exp) = match e {
    Expr::FunctionCall { name, args } if name == "Power" && args.len() == 2 => {
      (&args[0], &args[1])
    }
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      left,
      right,
    } => (left.as_ref(), right.as_ref()),
    _ => return None,
  };
  (matches!(exp, Expr::Integer(-1))
    && (matches!(base, Expr::Identifier(n) | Expr::Constant(n) if is_pos_real_const(n))
      || is_positive_numeric_call(base)))
  .then_some(base)
}

/// A radicand that is a unit fraction times reciprocal constants,
/// `c^-1/q`, as the `q c` a root of it flips to: `(1/(2 Pi))^(n/d)` is
/// `(2 Pi)^(-n/d)`, so `Sqrt[1/(2 Pi)]` is `1/Sqrt[2 Pi]` the way
/// `Sqrt[1/2]` is `1/Sqrt[2]`.
pub fn flip_unit_fraction_radicand(
  base: &Expr,
) -> Result<Option<Expr>, InterpreterError> {
  let Some((1, q, constants)) = split_positive_rational_and_constants(base)
  else {
    return Ok(None);
  };
  if q <= 1
    || constants.is_empty()
    || !constants
      .iter()
      .all(|c| reciprocal_pos_real_const(c).is_some())
  {
    return Ok(None);
  }
  let mut factors = vec![Expr::Integer(q)];
  for c in &constants {
    factors.extend(reciprocal_pos_real_const(c).cloned());
  }
  Ok(Some(times_ast(&factors)?))
}

/// A value known to be a positive real: a positive integer or rational, one of
/// the standard positive real constants (Pi, E, …), or a positive product or
/// power of those. Free symbols are excluded, since nothing is known about
/// their sign. Identities that need a positive base — `Sqrt[a]/Sqrt[b]` =
/// `Sqrt[a/b]`, `(a^p)^q` = `a^(p q)` — are gated on this.
/// Whether `e` is, structurally, an explicit real number: a numeric literal,
/// a positive constant expression ([`is_pos_numeric`]), or a sum, product or
/// negation of those. A symbol is never one, even if it might hold a real.
pub fn is_real_numeric(e: &Expr) -> bool {
  match e {
    Expr::Integer(_) | Expr::BigInteger(_) | Expr::BigFloat(_, _) => true,
    Expr::Real(r) => r.is_finite(),
    Expr::FunctionCall { name, args }
      if name == "Rational" && args.len() == 2 =>
    {
      true
    }
    Expr::FunctionCall { name, args } if name == "Times" || name == "Plus" => {
      args.iter().all(is_real_numeric)
    }
    Expr::BinaryOp {
      op: BinaryOperator::Times | BinaryOperator::Plus | BinaryOperator::Minus,
      left,
      right,
    } => is_real_numeric(left) && is_real_numeric(right),
    Expr::UnaryOp {
      op: UnaryOperator::Minus,
      operand,
    } => is_real_numeric(operand),
    _ => is_pos_numeric(e),
  }
}

pub fn is_pos_numeric(e: &Expr) -> bool {
  match e {
    Expr::Integer(n) => *n > 0,
    Expr::FunctionCall { name, args }
      if name == "Rational" && args.len() == 2 =>
    {
      matches!(&args[0], Expr::Integer(n) if *n > 0)
        && matches!(&args[1], Expr::Integer(d) if *d > 0)
    }
    Expr::Constant(c) | Expr::Identifier(c) => is_pos_real_const(c),
    Expr::FunctionCall { name, args } if name == "Times" => {
      args.iter().all(is_pos_numeric)
    }
    Expr::BinaryOp {
      op: BinaryOperator::Times,
      left,
      right,
    } => is_pos_numeric(left) && is_pos_numeric(right),
    // A positive base stays positive only under a real exponent: `E^x` is
    // not known to be positive (or even real).
    Expr::FunctionCall { name, args } if name == "Power" && args.len() == 2 => {
      is_pos_numeric(&args[0]) && is_real_numeric(&args[1])
    }
    Expr::FunctionCall { name, args } if name == "Sqrt" && args.len() == 1 => {
      is_pos_numeric(&args[0])
    }
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      left,
      right,
    } => is_pos_numeric(left) && is_real_numeric(right),
    _ => is_positive_numeric_call(e),
  }
}

/// The factors of a product, flattened; a non-product is its own only factor.
fn product_factors_of(expr: &Expr) -> Vec<Expr> {
  let mut out = Vec::new();
  fn walk(e: &Expr, out: &mut Vec<Expr>) {
    match e {
      Expr::FunctionCall { name, args } if name == "Times" => {
        for a in args {
          walk(a, out);
        }
      }
      Expr::BinaryOp {
        op: BinaryOperator::Times,
        left,
        right,
      } => {
        walk(left, out);
        walk(right, out);
      }
      _ => out.push(e.clone()),
    }
  }
  walk(expr, &mut out);
  out
}

/// The base (positive integer or fraction, as numerator and denominator) and
/// fractional exponent of a numeric radical factor like `Sqrt[7/3]` or
/// `5^(-1/5)`.
fn numeric_radical_parts(f: &Expr) -> Option<(u128, u128, Expr)> {
  let (base, exp) = extract_base_exponent_ref(f);
  if !matches!(exp.as_ref(), Expr::FunctionCall { name, args }
    if name == "Rational" && args.len() == 2)
  {
    return None;
  }
  let (n, d) = match base.as_ref() {
    Expr::Integer(n) if *n > 1 => (*n as u128, 1),
    Expr::FunctionCall { name, args }
      if name == "Rational" && args.len() == 2 =>
    {
      match (&args[0], &args[1]) {
        (Expr::Integer(n), Expr::Integer(d)) if *n > 0 && *d > 0 => {
          (*n as u128, *d as u128)
        }
        _ => return None,
      }
    }
    _ => return None,
  };
  Some((n, d, exp.into_owned()))
}

/// The prime factorization of `n`, or `None` past trial-division range.
fn small_prime_factors(mut n: u128) -> Option<Vec<(u128, i128)>> {
  let mut out = Vec::new();
  let mut p = 2u128;
  while p * p <= n {
    if p > 1_000_000 {
      return None;
    }
    let mut k = 0;
    while n.is_multiple_of(p) {
      n /= p;
      k += 1;
    }
    if k > 0 {
      out.push((p, k));
    }
    p += if p == 2 { 1 } else { 2 };
  }
  if n > 1 {
    out.push((n, 1));
  }
  Some(out)
}

/// A root of a negative integer next to a radical that shares a prime with
/// it: the powers of the shared primes are taken out, so that they combine
/// with the other radical. `(-10)^(2/3) 2^(1/3)` is `2 (-5)^(2/3)`.
fn split_negative_radicals(
  args: Vec<Expr>,
) -> Result<Vec<Expr>, InterpreterError> {
  let negative = |f: &Expr| {
    let (base, exponent) = extract_base_exponent_ref(f);
    match (base.as_ref(), exponent.as_ref()) {
      (Expr::Integer(n), Expr::FunctionCall { name, args })
        if *n < -1 && name == "Rational" && args.len() == 2 =>
      {
        Some((n.unsigned_abs(), exponent.clone().into_owned()))
      }
      _ => None,
    }
  };
  if args.len() < 2 || !args.iter().any(|f| negative(f).is_some()) {
    return Ok(args);
  }
  let mut out = Vec::with_capacity(args.len() + 2);
  for (i, factor) in args.iter().enumerate() {
    let Some((n, exponent)) = negative(factor) else {
      out.push(factor.clone());
      continue;
    };
    let Some(primes) = small_prime_factors(n) else {
      out.push(factor.clone());
      continue;
    };
    let shared = |p: u128| {
      args.iter().enumerate().any(|(j, other)| {
        j != i
          && (numeric_radical_parts(other).is_some_and(|(m, d, _)| {
            m.is_multiple_of(p) || d.is_multiple_of(p)
          }) || negative(other).is_some_and(|(m, _)| m.is_multiple_of(p)))
      })
    };
    let mut rest = n;
    for (p, k) in primes {
      if shared(p) {
        rest /= p.pow(k as u32);
        let e = multiply_exponents(&exponent, &Expr::Integer(k));
        out.push(power_two(&Expr::Integer(p as i128), &e)?);
      }
    }
    out.push(if rest == n {
      factor.clone()
    } else {
      power_two(&Expr::Integer(-(rest as i128)), &exponent)?
    });
  }
  Ok(out)
}

/// Numeric radicals of different exponents that share a prime split into
/// prime powers so the shared prime's exponents add up, as wolframscript
/// does: `Sqrt[7/3] 3^(-1/5)` is `Sqrt[7]/3^(7/10)`, `Sqrt[6] 2^(1/3)` is
/// `2^(5/6) Sqrt[3]`. Radicals with the same exponent are merged elsewhere.
fn split_shared_prime_radicals(
  args: Vec<Expr>,
) -> Result<Vec<Expr>, InterpreterError> {
  let radicals: Vec<(usize, u128, u128, Expr)> = args
    .iter()
    .enumerate()
    .filter_map(|(i, f)| numeric_radical_parts(f).map(|(n, d, e)| (i, n, d, e)))
    .collect();
  if radicals.len() < 2 {
    return Ok(args);
  }
  let gcd = |mut a: u128, mut b: u128| {
    while b != 0 {
      (a, b) = (b, a % b);
    }
    a
  };
  let mut split = vec![false; args.len()];
  for (a, (i, ni, di, ei)) in radicals.iter().enumerate() {
    for (j, nj, dj, ej) in &radicals[a + 1..] {
      let shares = gcd(ni * di, nj * dj) > 1;
      if shares && expr_to_string(ei) != expr_to_string(ej) {
        split[*i] = true;
        split[*j] = true;
      }
    }
  }
  if !split.iter().any(|s| *s) {
    return Ok(args);
  }
  let mut out = Vec::with_capacity(args.len() + 2);
  for (i, f) in args.into_iter().enumerate() {
    let Some((n, d, exp)) =
      split[i].then(|| numeric_radical_parts(&f)).flatten()
    else {
      out.push(f);
      continue;
    };
    let (Some(num_primes), Some(den_primes)) =
      (small_prime_factors(n), small_prime_factors(d))
    else {
      out.push(f);
      continue;
    };
    for (primes, sign) in [(num_primes, 1), (den_primes, -1)] {
      for (p, k) in primes {
        let e = multiply_exponents(&exp, &Expr::Integer(sign * k));
        out.push(power_two(&Expr::Integer(p as i128), &e)?);
      }
    }
  }
  Ok(out)
}

/// A power `(q s)^k` of a positive rational `q` times something that stays
/// whole (`(-1 + Sqrt[5])/2`) splits into `q^k s^k` when another factor
/// is a number or a power of one sharing a prime with `q`, so the powers of
/// that prime combine, as in wolframscript:
/// `1/2 ((-1 + Sqrt[5])/2)^(-1 - n)` is `2^n*(-1 + Sqrt[5])^(-1 - n)`, while
/// `3 ((-1 + Sqrt[5])/2)^(-1 - n)` stays.
/// A power of a Gaussian rational `c = g u` (`g` its positive rational
/// content, `u` a Gaussian integer with coprime parts) to a symbolic
/// exponent, in a product, as wolframscript writes it:
///
/// - the part `s` of `g` made of primes that the other number factors
///   share splits off: `(6 I)^n/4` is `(3*I)^n*2^(-2 + n)`, `2 (2 I)^n`
///   is `I^n*2^(1 + n)`, `(2 I)^n 2^m` is `I^n*2^(m + n)`;
/// - otherwise, when the coefficient is `u` itself,
///   all of `g` does: `I (2 I)^n` is `I^(1 + n)*2^n` (but `I/2 (-3 I)^n`
///   stays).
///
/// `3 (2 I)^n` and `2 (3 + 4 I)^n` stay. `None` when nothing splits.
fn split_gaussian_powers(
  args: &[Expr],
) -> Result<Option<Vec<Expr>>, InterpreterError> {
  use crate::functions::math_ast::{
    build_complex_expr, expr_to_rational, try_extract_complex_exact,
  };
  let gcd = |mut a: i128, mut b: i128| {
    (a, b) = (a.abs(), b.abs());
    while b != 0 {
      (a, b) = (b, a % b);
    }
    a
  };
  let gcd_u = |mut a: u128, mut b: u128| {
    while b != 0 {
      (a, b) = (b, a % b);
    }
    a
  };
  // The largest divisor of `g` made of primes that divide `r`.
  let shared_part = |g: u128, r: u128| {
    let (mut rest, mut shared) = (g, 1u128);
    loop {
      let h = gcd_u(rest, r);
      if h <= 1 {
        return shared;
      }
      while rest % h == 0 {
        rest /= h;
        shared = shared.saturating_mul(h);
      }
    }
  };
  let gaussian =
    |e: &Expr| try_extract_complex_exact(e).filter(|(_, (im, _))| *im != 0);
  let symbolic_power = |f: &Expr| {
    let (base, exp) = extract_base_exponent_ref(f);
    if crate::functions::predicate_ast::is_numeric_q(exp.as_ref()) {
      return None;
    }
    gaussian(base.as_ref()).map(|parts| (parts, exp.into_owned()))
  };
  if !args.iter().any(|f| symbolic_power(f).is_some()) {
    return Ok(None);
  }
  // Nested products take part with their factors: the -1 of
  // `Times[-1, 2^(-1 + n)]` belongs to the coefficient.
  let flattened: Vec<Expr>;
  let args = if args
    .iter()
    .any(|f| matches!(f, Expr::FunctionCall { name, .. } if name == "Times"))
  {
    flattened = args
      .iter()
      .flat_map(|f| match f {
        Expr::FunctionCall { name, args } if name == "Times" => args.to_vec(),
        other => vec![other.clone()],
      })
      .collect();
    &flattened[..]
  } else {
    args
  };
  // A coefficient equal to the base is one more factor of it, before any
  // split: `-I (-I)^n` is `(-I)^(1 + n)`, `2 I (2 I)^n` is `(2*I)^(1 + n)`.
  let whole_coefficient = {
    let is_number =
      |f: &Expr| expr_to_rational(f).is_some() || gaussian(f).is_some();
    let numbers: Vec<Expr> =
      args.iter().filter(|f| is_number(f)).cloned().collect();
    let reduce = |((a, b), (c, d)): ((i128, i128), (i128, i128))| {
      let r = |(n, d): (i128, i128)| {
        let g = gcd(n, d).max(1);
        (n / g * d.signum(), d.abs() / g)
      };
      (r((a, b)), r((c, d)))
    };
    let coefficient = match numbers.as_slice() {
      [] => None,
      [one] => try_extract_complex_exact(one),
      many => try_extract_complex_exact(&Expr::FunctionCall {
        name: "Times".to_string(),
        args: many.to_vec().into(),
      }),
    }
    .map(reduce);
    if let Some(coefficient) = coefficient
      && let Some(index) = args.iter().position(|f| {
        symbolic_power(f).is_some_and(|(parts, _)| reduce(parts) == coefficient)
      })
    {
      let (base, exp) = extract_base_exponent_ref(&args[index]);
      let merged = power_two(
        base.as_ref(),
        &plus_ast(&[Expr::Integer(1), exp.into_owned()])?,
      )?;
      let mut out = vec![merged];
      out.extend(
        args
          .iter()
          .enumerate()
          .filter(|(j, f)| *j != index && !is_number(f))
          .map(|(_, f)| f.clone()),
      );
      return Ok(Some(out));
    }
    coefficient
  };
  // The primes of the other number factors (a power of a positive rational
  // counts with its base), and the complex part of the coefficient.
  let mut sign = 1i128;
  let mut rational_part: u128 = 1;
  let mut complex_part = ((1i128, 1i128), (0i128, 1i128));
  for f in args {
    if let Some((n, d)) = expr_to_rational(f) {
      sign *= n.signum() * d.signum();
      rational_part = rational_part
        .saturating_mul(n.unsigned_abs())
        .saturating_mul(d.unsigned_abs());
    } else if let Some(((rn, rd), (inn, id))) = gaussian(f) {
      let (re, im) = (rn.checked_mul(id), inn.checked_mul(rd));
      let (Some(re), Some(im)) = (re, im) else {
        return Ok(None);
      };
      let g = gcd(re, im);
      rational_part = rational_part
        .saturating_mul(g.unsigned_abs())
        .saturating_mul((rd * id).unsigned_abs());
      let ((ar, ad), (ai, aid)) = complex_part;
      let (br, bi) = (re / g, im / g);
      complex_part = (
        (ar * aid * br - ai * ad * bi, ad * aid),
        (ar * aid * bi + ai * ad * br, ad * aid),
      );
    } else {
      let (base, _) = extract_base_exponent_ref(f);
      if let Some((n, d)) = expr_to_rational(base.as_ref())
        && n > 0
        && d > 0
      {
        rational_part = rational_part
          .saturating_mul(n.unsigned_abs())
          .saturating_mul(d.unsigned_abs());
      }
    }
  }
  let normalize = |(n, d): (i128, i128)| {
    let g = gcd(n, d).max(1);
    (n / g * d.signum(), d.abs() / g)
  };
  let complex_part = (
    normalize((complex_part.0.0 * sign, complex_part.0.1)),
    normalize((complex_part.1.0 * sign, complex_part.1.1)),
  );
  let normalize_parts =
    |(re, im): ((i128, i128), (i128, i128))| (normalize(re), normalize(im));
  // The content of each Gaussian power's base, which the powers of other
  // Gaussian bases share primes with too: `(2 I)^n (-2 I)^n` is
  // `(-I)^n*I^n*2^(2*n)` (while `(2 I)^n (2 I)^m` only combines).
  let contents: Vec<Option<(((i128, i128), (i128, i128)), u128)>> = args
    .iter()
    .map(|f| {
      let (parts, _) = symbolic_power(f)?;
      let ((rn, rd), (inn, id)) = parts;
      let (re, im, den) = (
        rn.checked_mul(id)?,
        inn.checked_mul(rd)?,
        rd.checked_mul(id)?,
      );
      let (gn, gd) = normalize((gcd(re, im), den));
      Some((
        normalize_parts(parts),
        gn.unsigned_abs().saturating_mul(gd.unsigned_abs()),
      ))
    })
    .collect();
  // The primitive part `u` of each Gaussian power's base.
  let primitives: Vec<
    Option<(((i128, i128), (i128, i128)), ((i128, i128), (i128, i128)))>,
  > = args
    .iter()
    .map(|f| {
      let (parts, _) = symbolic_power(f)?;
      let ((rn, rd), (inn, id)) = parts;
      let (re, im) = (rn.checked_mul(id)?, inn.checked_mul(rd)?);
      let content = gcd(re, im);
      Some((
        normalize_parts(parts),
        ((re / content, 1), (im / content, 1)),
      ))
    })
    .collect();
  let mut out = Vec::with_capacity(args.len() + 1);
  let mut changed = false;
  for (i, f) in args.iter().enumerate() {
    let rational_part =
      contents
        .iter()
        .enumerate()
        .fold(rational_part, |acc, (j, c)| match (c, &contents[i]) {
          (Some((base, content)), Some((own, _))) if j != i && base != own => {
            acc.saturating_mul(*content)
          }
          _ => acc,
        });
    let split = symbolic_power(f).and_then(|(((rn, rd), (inn, id)), exp)| {
      // c = (re + im i)/den = (gn/gd) u
      let (re, im, den) = (
        rn.checked_mul(id)?,
        inn.checked_mul(rd)?,
        rd.checked_mul(id)?,
      );
      let content = gcd(re, im);
      let (gn, gd) = normalize((content, den));
      if (gn, gd) == (1, 1) {
        return None;
      }
      let u = ((re / content, 1), (im / content, 1));
      // Another power of a different base with the same primitive part:
      // all of `g` splits off so the `u` powers combine: `(2 I)^n (3 I)^m`
      // is `I^(m + n)*2^n*3^m`.
      let shares_u = primitives.iter().enumerate().any(|(j, p)| {
        j != i
          && p.as_ref().is_some_and(|(base, pu)| {
            *pu == u && contents[i].as_ref().is_some_and(|(own, _)| own != base)
          })
      });
      if shares_u {
        // `g` itself splits by the primes the other factors share:
        // `(2 I)^n (6 I)^m` is `(2*I)^(m + n)*3^m`.
        let (sn, sd) = (
          shared_part(gn.unsigned_abs(), rational_part) as i128,
          shared_part(gd.unsigned_abs(), rational_part) as i128,
        );
        let mut pieces = vec![make_rational(sn, sd)];
        if (sn, sd) != (gn, gd) {
          pieces.push(make_rational(gn / sn, gd / sd));
        }
        pieces.push(build_complex_expr(u.0.0, 1, u.1.0, 1));
        return Some((pieces, exp));
      }
      let (sn, sd) = (
        shared_part(gn.unsigned_abs(), rational_part) as i128,
        shared_part(gd.unsigned_abs(), rational_part) as i128,
      );
      let (sn, sd) = if (sn, sd) != (1, 1) {
        (sn, sd)
      } else if complex_part == u && whole_coefficient == Some(u) {
        (gn, gd)
      } else {
        return None;
      };
      // c/s = (re sd + im sd i)/(den sn)
      let rest_den = den.checked_mul(sn)?;
      let rest = build_complex_expr(
        re.checked_mul(sd)?,
        rest_den,
        im.checked_mul(sd)?,
        rest_den,
      );
      Some((vec![make_rational(sn, sd), rest], exp))
    });
    match split {
      Some((pieces, exp)) => {
        for piece in pieces {
          if !matches!(piece, Expr::Integer(1)) {
            out.push(power_two(&piece, &exp)?);
          }
        }
        changed = true;
      }
      None => out.push(f.clone()),
    }
  }
  if !changed {
    return Ok(None);
  }
  // The rational factors are absorbed into the split-off powers first, as
  // `2^n I^n` would otherwise fold back into `(2 I)^n`: `2 (2 I)^n` is
  // `I^n*2^(1 + n)`.
  // A complex number factor takes part with its content: `I/2` as `1/2`
  // and `I`.
  let mut numbers = Vec::new();
  let mut rest = Vec::new();
  for f in out {
    let (base, _) = extract_base_exponent_ref(&f);
    if expr_to_rational(base.as_ref()).is_some() {
      numbers.push(f);
    } else if let Some(((rn, rd), (inn, id))) = gaussian(&f)
      && let (Some(re), Some(im), Some(den)) =
        (rn.checked_mul(id), inn.checked_mul(rd), rd.checked_mul(id))
    {
      let content = gcd(re, im);
      numbers.push(make_rational(content, den));
      rest.push(build_complex_expr(re / content, 1, im / content, 1));
    } else {
      rest.push(f);
    }
  }
  let mut out = rest;
  if !numbers.is_empty() {
    out.insert(0, times_ast(&numbers)?);
  }
  Ok(Some(out))
}

fn split_scaled_powers_sharing_a_prime(
  args: Vec<Expr>,
) -> Result<Vec<Expr>, InterpreterError> {
  if args.len() < 2 {
    return Ok(args);
  }
  let positive_rational = |e: &Expr| -> Option<(u128, u128)> {
    match e {
      Expr::Integer(n) if *n > 1 => Some((*n as u128, 1)),
      Expr::FunctionCall { name, args }
        if name == "Rational" && args.len() == 2 =>
      {
        match (&args[0], &args[1]) {
          (Expr::Integer(n), Expr::Integer(d)) if *n > 0 && *d > 0 => {
            Some((*n as u128, *d as u128))
          }
          _ => None,
        }
      }
      _ => None,
    }
  };
  // The (numerator * denominator) of a number factor (of either sign) or a
  // power of a positive one.
  let number_part = |e: &Expr| -> Option<u128> {
    let magnitude = match e {
      Expr::Integer(n) => Some((n.unsigned_abs(), 1)),
      Expr::FunctionCall { name, args }
        if name == "Rational" && args.len() == 2 =>
      {
        match (&args[0], &args[1]) {
          (Expr::Integer(n), Expr::Integer(d)) if *d > 0 => {
            Some((n.unsigned_abs(), *d as u128))
          }
          _ => None,
        }
      }
      _ => None,
    };
    if let Some((n, d)) = magnitude {
      return Some(n * d);
    }
    let (base, _) = extract_base_exponent_ref(e);
    positive_rational(base.as_ref()).map(|(n, d)| n * d)
  };
  // (index, q, rest, exponent) of each `(q rest)^k`.
  let scaled: Vec<(usize, Expr, Expr, Expr)> = args
    .iter()
    .enumerate()
    .filter_map(|(i, f)| {
      let (base, exp) = extract_base_exponent_ref(f);
      if crate::functions::predicate_ast::is_numeric_q(exp.as_ref()) {
        return None;
      }
      let Expr::FunctionCall { name, args: fs } = base.as_ref() else {
        return None;
      };
      if name != "Times" || fs.len() != 2 {
        return None;
      }
      positive_rational(&fs[0])?;
      Some((i, fs[0].clone(), fs[1].clone(), exp.into_owned()))
    })
    .collect();
  let gcd = |mut a: u128, mut b: u128| {
    while b != 0 {
      (a, b) = (b, a % b);
    }
    a
  };
  if scaled.is_empty() {
    return Ok(args);
  }
  let mut out = args.clone();
  let mut changed = false;
  for (i, q, rest, exp) in scaled.iter().rev() {
    let (qn, qd) = positive_rational(q).unwrap_or((1, 1));
    let shares = args.iter().enumerate().any(|(j, f)| {
      j != *i && number_part(f).is_some_and(|m| gcd(m, qn * qd) > 1)
    });
    if shares {
      out.remove(*i);
      out.push(power_two(q, exp)?);
      out.push(power_two(rest, exp)?);
      changed = true;
    }
  }
  if !changed {
    return Ok(args);
  }
  Ok(out)
}

thread_local! {
  /// The numerator times the denominator of the exact coefficient of the
  /// product whose factors are being combined (1 when there is none).
  static MERGE_COEFFICIENT: std::cell::Cell<u128> =
    const { std::cell::Cell::new(1) };
  /// Whether that coefficient is exactly 1 (it is when there is none).
  static MERGE_COEFFICIENT_IS_ONE: std::cell::Cell<bool> =
    const { std::cell::Cell::new(true) };
}

/// [`combine_like_bases`] for the factors of a product whose exact numeric
/// coefficient is `numer/denom`.
fn combine_like_bases_with_coefficient(
  args: Vec<Expr>,
  numer: &BigInt,
  denom: &BigInt,
) -> Result<Vec<Expr>, InterpreterError> {
  let part =
    num_traits::ToPrimitive::to_u128((numer * denom).magnitude()).unwrap_or(0);
  let previous = MERGE_COEFFICIENT.with(|c| c.replace(part));
  let is_one = *numer == *denom;
  let previous_is_one = MERGE_COEFFICIENT_IS_ONE.with(|c| c.replace(is_one));
  let result = combine_like_bases(args);
  MERGE_COEFFICIENT.with(|c| c.set(previous));
  MERGE_COEFFICIENT_IS_ONE.with(|c| c.set(previous_is_one));
  result
}

/// Whether the rational `base` shares a prime with the coefficient of the
/// product being combined (an unknown, too large coefficient counts as
/// sharing one).
fn merged_base_shares_coefficient_prime(base: &Expr) -> bool {
  let coefficient = MERGE_COEFFICIENT.with(std::cell::Cell::get);
  if coefficient == 1 {
    return false;
  }
  let part = match base {
    Expr::Integer(n) => n.unsigned_abs(),
    Expr::FunctionCall { name, args }
      if name == "Rational" && args.len() == 2 =>
    {
      match (&args[0], &args[1]) {
        (Expr::Integer(p), Expr::Integer(q)) => {
          p.unsigned_abs().saturating_mul(q.unsigned_abs())
        }
        _ => return false,
      }
    }
    _ => return false,
  };
  if coefficient == 0 {
    return true;
  }
  let (mut a, mut b) = (coefficient, part);
  while b != 0 {
    (a, b) = (b, a % b);
  }
  a > 1
}

fn combine_like_bases(args: Vec<Expr>) -> Result<Vec<Expr>, InterpreterError> {
  combine_like_bases_depth(args, 0)
}

/// `x^2 Sqrt[x^2]` is `(x^2)^(3/2)` and `Sqrt[x^2]/x^2` is `1/Sqrt[x^2]`:
/// a factor that is the base of another one's power, or its reciprocal,
/// joins that power.
fn absorb_powers_into_their_radicals(
  mut args: Vec<Expr>,
) -> Result<Vec<Expr>, InterpreterError> {
  let mut i = 0;
  while i < args.len() {
    let (base, exponent) = {
      let (base, exponent) = extract_base_exponent_ref(&args[i]);
      if matches!(exponent.as_ref(), Expr::Integer(_)) || !is_power_call(&base)
      {
        i += 1;
        continue;
      }
      (base.into_owned(), exponent.into_owned())
    };
    let (inner, n) = {
      let (inner, n) = extract_base_exponent_ref(&base);
      (inner.into_owned(), n.into_owned())
    };
    let Expr::Integer(n) = n else {
      i += 1;
      continue;
    };
    let same = crate::evaluator::pattern_matching::expr_equal;
    let partner = args.iter().enumerate().find_map(|(j, other)| {
      let (b, e) = extract_base_exponent_ref(other);
      match e.as_ref() {
        Expr::Integer(k)
          if j != i
            && n
              .checked_abs()
              .is_some_and(|size| k.checked_abs() == Some(size))
            && same(b.as_ref(), &inner) =>
        {
          Some((j, if *k == n { 1 } else { -1 }))
        }
        _ => None,
      }
    });
    let Some((j, step)) = partner else {
      i += 1;
      continue;
    };
    args[i] = power_two(&base, &plus_ast(&[exponent, Expr::Integer(step)])?)?;
    args.remove(j);
    i = 0;
  }
  Ok(args)
}

/// A radical of a product gives up a constant that is a factor of its own as
/// well, so that their exponents add up: `Pi Sqrt[2 Pi]` is
/// `Sqrt[2] Pi^(3/2)`, `Log[2]/Sqrt[2 Log[2]]` is `Sqrt[Log[2]/2]`.
fn split_radicals_sharing_a_constant(
  mut args: Vec<Expr>,
) -> Result<Vec<Expr>, InterpreterError> {
  let is_rational = |e: &Expr| matches!(e, Expr::FunctionCall { name, .. } if name == "Rational");
  let radical = |e: &Expr| -> Option<Vec<Expr>> {
    let (base, exp) = extract_base_exponent_ref(e);
    if !is_rational(exp.as_ref()) {
      return None;
    }
    match base.as_ref() {
      Expr::FunctionCall { name, args }
        if name == "Times" && args.iter().all(is_pos_numeric) =>
      {
        Some(args.to_vec())
      }
      _ => None,
    }
  };
  let named = |e: &Expr| matches!(e, Expr::Identifier(n) | Expr::Constant(n) if is_pos_real_const(n));
  let mut i = 0;
  while i < args.len() {
    let Some(factors) = radical(&args[i]) else {
      i += 1;
      continue;
    };
    let found = factors.iter().enumerate().find_map(|(k, f)| {
      let (inner, power) = extract_base_exponent_ref(f);
      let Expr::Integer(power) = *power else {
        return None;
      };
      let constant = named(&inner);
      if !constant && !is_positive_numeric_call(&inner) {
        return None;
      }
      let shared = args.iter().enumerate().any(|(j, g)| {
        let (outer, outside) = extract_base_exponent_ref(g);
        j != i
          && (constant
            || matches!(*outside, Expr::Integer(o)
              if o == 1 || o == -1 && power == 1))
          && crate::evaluator::pattern_matching::expr_equal(&outer, &inner)
      });
      shared.then(|| (k, inner.into_owned(), power))
    });
    let Some((k, inner, power)) = found else {
      i += 1;
      continue;
    };
    let (_, exp) = extract_base_exponent(&args[i]);
    let mut rest = factors.clone();
    rest.remove(k);
    args[i] = power_two(&times_ast(&rest)?, &exp)?;
    let own = multiply_exponents(&exp, &Expr::Integer(power));
    args.push(power_two(&inner, &own)?);
  }
  Ok(args)
}

/// The root of a product of constants takes their higher powers out:
/// `Sqrt[2 Pi^3]` is `Sqrt[2] Pi^(3/2)`, `(2 Log[2]^3)^(1/3)` is
/// `2^(1/3) Log[2]`. `None` when there is none.
pub(crate) fn root_of_constant_powers(
  base: &Expr,
  exp: &Expr,
) -> Result<Option<Expr>, InterpreterError> {
  let Expr::FunctionCall { name, args } = base else {
    return Ok(None);
  };
  if name != "Times"
    || !matches!(exp, Expr::FunctionCall { name, .. } if name == "Rational")
  {
    return Ok(None);
  }
  let higher = |f: &Expr| {
    let (inner, power) = extract_base_exponent_ref(f);
    matches!(*power, Expr::Integer(k) if k.abs() > 1)
      && (matches!(&*inner, Expr::Identifier(n) | Expr::Constant(n)
        if is_pos_real_const(n))
        || is_positive_numeric_call(&inner))
  };
  if !args.iter().any(higher) || !args.iter().all(is_pos_numeric) {
    return Ok(None);
  }
  let (powers, rest): (Vec<Expr>, Vec<Expr>) =
    args.iter().cloned().partition(higher);
  let mut parts = vec![power_two(&times_ast(&rest)?, exp)?];
  for f in powers {
    let (inner, power) = extract_base_exponent(&f);
    parts.push(power_two(&inner, &multiply_exponents(exp, &power))?);
  }
  times_ast(&parts).map(Some)
}

thread_local! {
  /// Set while [`regroup_sum_radicals`] multiplies its regrouped factors.
  static REGROUPING_SUM_RADICALS: std::cell::Cell<bool> =
    const { std::cell::Cell::new(false) };
}

/// A product with a root of a positive numeric sum, its numbers, constants
/// and sums collected by their total exponents: those of the same or the
/// opposite fractional exponent share one root with the sum, so that
/// `Sqrt[2 (1 + Sqrt[2])]/2` is `Sqrt[(1 + Sqrt[2])/2]` and
/// `Sqrt[2 (1 + Sqrt[2])]*Sqrt[2]` is `2*Sqrt[1 + Sqrt[2]]`. `None` when no
/// such root meets another factor.
fn regroup_sum_radicals(
  numerator: i128,
  denominator: i128,
  factors: &[Expr],
) -> Result<Option<Expr>, InterpreterError> {
  let is_sum =
    |e: &Expr| matches!(e, Expr::FunctionCall { name, .. } if name == "Plus");
  let is_product = |e: &Expr| {
    matches!(e, Expr::FunctionCall { name, .. } if name == "Times")
      || matches!(
        e,
        Expr::BinaryOp {
          op: BinaryOperator::Times | BinaryOperator::Divide,
          ..
        }
      )
  };
  // (Roots of a sum and of a product with one; other powers of numbers.)
  let (mut composite, mut roots, mut others) = (false, false, 0);
  for f in factors {
    let (base, exp) = extract_base_exponent_ref(f);
    if is_sum(&base) {
      roots |= rational_parts(&exp).is_some();
      others += 1;
    } else if rational_parts(&exp).is_some() {
      others += 1;
      composite |= is_product(&base)
        && crate::functions::polynomial_ast::collect_multiplicative_factors(
          &base,
        )
        .iter()
        .any(|g| is_sum(&extract_base_exponent_ref(g).0));
    }
  }
  if !(composite && (factors.len() > 1 || (numerator, denominator) != (1, 1))
    || roots && others > 1)
    || numerator == 0
    || REGROUPING_SUM_RADICALS.with(std::cell::Cell::get)
  {
    return Ok(None);
  }
  // Primes, and everything else, with their total exponents.
  let mut primes: Vec<(u128, (i128, i128))> = Vec::new();
  let mut atoms: Vec<(Expr, (i128, i128))> = Vec::new();
  let mut rest: Vec<Expr> = Vec::new();
  let add = |(a, b): (i128, i128), (c, d): (i128, i128)| {
    Some(rat_reduce(
      a.checked_mul(d)?.checked_add(c.checked_mul(b)?)?,
      b.checked_mul(d)?,
    ))
  };
  let mut count = |n: i128, (a, b): (i128, i128)| -> Option<()> {
    for (prime, k) in small_prime_factors(n.unsigned_abs())? {
      let share = (k.checked_mul(a)?, b);
      if let Some((_, m)) = primes.iter_mut().find(|(r, _)| *r == prime) {
        *m = add(*m, share)?;
      } else {
        primes.push((prime, rat_reduce(share.0, share.1)));
      }
    }
    Some(())
  };
  let counted =
    count(numerator, (1, 1)).is_some() && count(denominator, (-1, 1)).is_some();
  if !counted {
    return Ok(None);
  }
  for f in factors {
    let (base, exp) = extract_base_exponent_ref(f);
    let numeric = crate::functions::predicate_ast::is_numeric_q(&base)
      && !super::numeric_utils::contains_inexact_real(&base);
    let Some((p, q)) = expr_to_rational(&exp).filter(|_| numeric) else {
      rest.push(f.clone());
      continue;
    };
    let parts = if is_product(&base) {
      crate::functions::polynomial_ast::collect_multiplicative_factors(&base)
    } else {
      vec![base.into_owned()]
    };
    let positive = parts
      .iter()
      .all(|g| try_eval_to_f64(g).is_some_and(|v| v > 0.0));
    if !positive {
      if parts.iter().any(is_sum) {
        return Ok(None);
      }
      rest.push(f.clone());
      continue;
    }
    for g in parts {
      let (inner, power) = extract_base_exponent(&g);
      let Some((a, b)) = expr_to_rational(&power) else {
        return Ok(None);
      };
      let (Some(n), Some(d)) = (a.checked_mul(p), b.checked_mul(q)) else {
        return Ok(None);
      };
      let total = rat_reduce(n, d);
      if let Some((n, d)) = expr_to_rational(&inner) {
        if n <= 0
          || count(n, total).is_none()
          || count(d, (-total.0, total.1)).is_none()
        {
          return Ok(None);
        }
        continue;
      }
      if let Some((_, m)) = atoms.iter_mut().find(|(e, _)| {
        crate::evaluator::pattern_matching::expr_equal(e, &inner)
      }) {
        let Some(sum) = add(*m, total) else {
          return Ok(None);
        };
        *m = sum;
      } else {
        atoms.push((inner, total));
      }
    }
  }
  let mut parts = rest;
  let (mut whole_n, mut whole_d) = (numerator.signum(), 1i128);
  // What stays under a root: the bases with the exponents below one.
  let mut under: Vec<(Expr, (i128, i128))> = Vec::new();
  for (prime, (n, d)) in primes {
    let Ok(prime) = i128::try_from(prime) else {
      return Ok(None);
    };
    let whole = n / d;
    let Some(power) = u32::try_from(whole.unsigned_abs())
      .ok()
      .and_then(|k| prime.checked_pow(k))
    else {
      return Ok(None);
    };
    let side = if whole > 0 {
      &mut whole_n
    } else {
      &mut whole_d
    };
    let Some(product) = side.checked_mul(power) else {
      return Ok(None);
    };
    *side = product;
    if n % d != 0 {
      under.push((Expr::Integer(prime), (n % d, d)));
    }
  }
  parts.push(make_rational(whole_n, whole_d));
  for (atom, (n, d)) in atoms {
    if n == 0 {
      continue;
    }
    if d > 1 && n.abs() < d {
      under.push((atom, (n, d)));
    } else {
      parts.push(power_two(&atom, &make_rational(n, d))?);
    }
  }
  let is_shared = |(n, d): (i128, i128)| {
    under
      .iter()
      .any(|(e, (m, k))| is_sum(e) && m.abs() == n.abs() && *k == d)
  };
  let mut done: Vec<(i128, i128)> = Vec::new();
  for (base, (n, d)) in &under {
    if !is_shared((*n, *d)) {
      parts.push(power_two(base, &make_rational(*n, *d))?);
      continue;
    }
    if done.contains(&(n.abs(), *d)) {
      continue;
    }
    done.push((n.abs(), *d));
    let group: Vec<&(Expr, (i128, i128))> = under
      .iter()
      .filter(|(_, (m, k))| m.abs() == n.abs() && k == d)
      .collect();
    let positive = group.iter().any(|(_, (m, _))| *m > 0);
    let bases = group
      .iter()
      .map(|(e, (m, _))| {
        if positive && *m < 0 {
          power_two(e, &Expr::Integer(-1))
        } else {
          Ok(e.clone())
        }
      })
      .collect::<Result<Vec<_>, _>>()?;
    let exponent = make_rational(if positive { n.abs() } else { -n.abs() }, *d);
    parts.push(match &bases[..] {
      [one] => power_two(one, &exponent)?,
      _ => pow2(times_ast(&bases)?, exponent),
    });
  }
  REGROUPING_SUM_RADICALS.with(|r| r.set(true));
  let product = times_ast(&parts);
  REGROUPING_SUM_RADICALS.with(|r| r.set(false));
  product.map(Some)
}

/// A root of a product of numbers with a numeric sum or a radical in it,
/// `(12 (1 + Sqrt[2]))^(3/4)` or `(6 Sqrt[2])^(1/3)`. The primes that occur
/// once stay with the sums, the others come out:
/// `2*Sqrt[2]*(3*(1 + Sqrt[2]))^(3/4)`, `Sqrt[2]*3^(1/3)`; beyond an exponent
/// of 1 all of them come out. A sum below zero is negated, and a square root
/// takes `I` out: `Sqrt[2 (1 - Sqrt[2])]` is `I*Sqrt[2*(-1 + Sqrt[2])]`.
/// `None` for any other base.
pub(crate) fn root_of_scaled_numeric_sum(
  base: &Expr,
  exp: &Expr,
) -> Result<Option<Expr>, InterpreterError> {
  if !matches!(
    base,
    Expr::FunctionCall { name, .. } if name == "Times"
  ) && !matches!(
    base,
    Expr::BinaryOp {
      op: BinaryOperator::Times | BinaryOperator::Divide,
      ..
    }
  ) {
    return Ok(None);
  }
  let Some((p, q)) = rational_parts(exp) else {
    return Ok(None);
  };
  if q < 2 || p == 0 {
    return Ok(None);
  }
  let is_sum =
    |e: &Expr| matches!(e, Expr::FunctionCall { name, .. } if name == "Plus");
  let factors =
    crate::functions::polynomial_ast::collect_multiplicative_factors(base);
  let mut negative = false;
  // The primes with their multiplicities, as fractions.
  let mut primes: Vec<(u128, (i128, i128))> = Vec::new();
  let mut rest: Vec<Expr> = Vec::new();
  let mut special = false;
  let mut inverted = false;
  let mut count = |n: i128, (a, b): (i128, i128)| -> Option<()> {
    for (prime, k) in small_prime_factors(n.unsigned_abs())? {
      let share = (k.checked_mul(a)?, b);
      if let Some((_, m)) = primes.iter_mut().find(|(r, _)| *r == prime) {
        *m = rat_reduce(
          m.0
            .checked_mul(share.1)?
            .checked_add(share.0.checked_mul(m.1)?)?,
          m.1.checked_mul(share.1)?,
        );
      } else {
        primes.push((prime, rat_reduce(share.0, share.1)));
      }
    }
    Some(())
  };
  for f in &factors {
    if let Some((n, d)) = expr_to_rational(f) {
      if n == 0 {
        return Ok(None);
      }
      negative ^= (n < 0) != (d < 0);
      if count(n, (1, 1)).is_none() || count(d, (-1, 1)).is_none() {
        return Ok(None);
      }
      continue;
    }
    let (inner, power) = extract_base_exponent_ref(f);
    let power = expr_to_rational(&power);
    if let (Some((n, d)), Some((a, b))) = (expr_to_rational(&inner), power)
      && n > 0
      && d > 0
      && b > 1
    {
      if count(n, (a, b)).is_none() || count(d, (-a, b)).is_none() {
        return Ok(None);
      }
      special = true;
      continue;
    }
    if !crate::functions::predicate_ast::is_numeric_q(f)
      || super::numeric_utils::contains_inexact_real(f)
    {
      return Ok(None);
    }
    let Some(value) = try_eval_to_f64(f) else {
      return Ok(None);
    };
    if is_sum(&inner)
      && let Some((k, 1)) = power
    {
      special = true;
      inverted |= k < 0;
      if try_eval_to_f64(&inner).is_some_and(|v| v < 0.0) {
        negative ^= k % 2 != 0;
        let negated = times_ast(&[Expr::Integer(-1), inner.into_owned()])?;
        rest.push(power_two(&negated, &Expr::Integer(k))?);
        continue;
      }
    }
    if value <= 0.0 {
      return Ok(None);
    }
    rest.push(f.clone());
  }
  if !special || (primes.is_empty() && !negative) {
    return Ok(None);
  }
  let below_one = p.abs() < q;
  let mut outside: Vec<Expr> = Vec::new();
  let (mut numerator, mut denominator) = (1i128, 1i128);
  let mut taken = false;
  for (prime, (a, b)) in primes {
    if a == 0 {
      taken = true;
      continue;
    }
    let (Ok(prime), Some(ap), Some(bq)) =
      (i128::try_from(prime), a.checked_mul(p), b.checked_mul(q))
    else {
      return Ok(None);
    };
    let (n, d) = rat_reduce(ap, bq);
    // What is left of the exponent past whole powers.
    let whole = n / d;
    let single = b == 1 && a.abs() == 1;
    let residue = rat_reduce(n - whole * d, d);
    let side = if single && (below_one || rest.is_empty()) {
      a
    } else if residue == rat_reduce(p, q) && below_one {
      taken = true;
      outside.push(power_two(&Expr::Integer(prime), &Expr::Integer(whole))?);
      1
    } else if residue == rat_reduce(-p, q) && below_one {
      taken = true;
      outside.push(power_two(&Expr::Integer(prime), &Expr::Integer(whole))?);
      -1
    } else {
      taken = true;
      outside.push(power_two(&Expr::Integer(prime), &make_rational(n, d))?);
      continue;
    };
    let into = if side > 0 {
      &mut numerator
    } else {
      &mut denominator
    };
    let Some(product) = into.checked_mul(prime) else {
      return Ok(None);
    };
    *into = product;
  }
  if negative && q == 2 {
    outside.push(power_two(&id_expr("I"), &Expr::Integer(p))?);
    negative = false;
    taken = true;
  }
  let content =
    make_rational(if negative { -numerator } else { numerator }, denominator);
  if rest.is_empty() {
    outside.push(power_two(&content, exp)?);
    return times_ast(&outside).map(Some);
  }
  if matches!(content, Expr::Integer(1))
    || negative && numerator == 1 && denominator == 1 && below_one
  {
    rest.push(content);
    let product = times_ast(&rest)?;
    // (A lone `-(1 + Sqrt[2])` is a sum again.)
    if !taken && crate::evaluator::pattern_matching::expr_equal(&product, base)
    {
      return Ok(None);
    }
    outside.push(power_two(&product, exp)?);
    return times_ast(&outside).map(Some);
  }
  if !below_one {
    outside.push(power_two(&content, exp)?);
    for factor in rest {
      outside.push(power_two(&factor, exp)?);
    }
    return times_ast(&outside).map(Some);
  }
  rest.push(content);
  let product = times_ast(&rest)?;
  // A negative root of a quotient is the root of the inverse.
  let root = if p < 0 && (denominator > 1 || inverted) {
    pow2(
      power_two(&product, &Expr::Integer(-1))?,
      make_rational(-p, q),
    )
  } else {
    pow2(product, make_rational(p, q))
  };
  if outside.is_empty() {
    return Ok(Some(root));
  }
  outside.push(root);
  times_ast(&outside).map(Some)
}

/// Whether `e` is a power, however it is written.
fn is_power_call(e: &Expr) -> bool {
  matches!(e, Expr::FunctionCall { name, args }
    if name == "Power" && args.len() == 2)
    || matches!(
      e,
      Expr::BinaryOp {
        op: BinaryOperator::Power,
        ..
      }
    )
}

/// How often the grouping may re-run after a merged power splits back into
/// factors. Each round strictly simplifies a product base into its parts, so
/// a handful of rounds is plenty; the cap only guards against a `power_two`
/// that hands back a product the grouping would rebuild.
const COMBINE_LIKE_BASES_MAX_ROUNDS: usize = 4;

/// A positive numeric sum (`1 + Sqrt[5]`), which joins numeric radicals
/// into one: `Sqrt[2] Sqrt[1 + Sqrt[5]]` is `Sqrt[2 (1 + Sqrt[5])]`.
/// (Not while such a merge is being built: its radical may split again.)
/// So does a positive numeric product or quotient of such sums:
/// `Sqrt[2] Sqrt[2/(3 (1 + Sqrt[5]))]` is `2/Sqrt[3 (1 + Sqrt[5])]`.
fn positive_numeric_sum(e: &Expr) -> bool {
  !SUM_RADICAL_MERGE.with(std::cell::Cell::get)
    && is_positive_numeric_sum_product(e)
}

/// A positive numeric sum, or a positive numeric product or integer power
/// with such a sum among its factors.
pub fn is_positive_numeric_sum_product(e: &Expr) -> bool {
  fn has_sum_factor(e: &Expr) -> bool {
    match e {
      Expr::FunctionCall { name, args } => match name.as_str() {
        "Plus" => true,
        "Times" => args.iter().any(has_sum_factor),
        "Power" => {
          args.len() == 2
            && matches!(&args[1], Expr::Integer(_))
            && has_sum_factor(&args[0])
        }
        _ => false,
      },
      Expr::BinaryOp {
        op: BinaryOperator::Times,
        left,
        right,
      } => has_sum_factor(left) || has_sum_factor(right),
      Expr::BinaryOp {
        op: BinaryOperator::Power,
        left,
        right,
      } => matches!(right.as_ref(), Expr::Integer(_)) && has_sum_factor(left),
      _ => false,
    }
  }
  has_sum_factor(e)
    && crate::functions::predicate_ast::is_numeric_q(e)
    && try_eval_to_f64(e).is_some_and(|v| v > 0.0)
}

/// The number of radical factors (powers with a non-integer rational
/// exponent) of a product.
pub fn radical_factor_count(e: &Expr) -> usize {
  product_factors_of(e)
    .iter()
    .filter(|f| {
      let (_, exp) = extract_base_exponent_ref(f);
      matches!(exp.as_ref(), Expr::FunctionCall { name, .. } if name == "Rational")
    })
    .count()
}

fn combine_like_bases_depth(
  args: Vec<Expr>,
  depth: usize,
) -> Result<Vec<Expr>, InterpreterError> {
  if args.len() <= 1 {
    return Ok(args);
  }
  let args = if depth == 0 {
    split_radicals_sharing_a_constant(split_scaled_powers_sharing_a_prime(
      split_shared_prime_radicals(split_negative_radicals(args)?)?,
    )?)?
  } else {
    args
  };
  let args = absorb_powers_into_their_radicals(args)?;
  let args = absorb_into_trig_powers(args)?;
  let args = combine_reciprocal_trig(args)?;
  let args = combine_trig_pairs(args);
  if args.len() <= 1 {
    return Ok(args);
  }

  // (printed key of a raw operator base, base, exponents)
  let mut groups: Vec<(String, Expr, Vec<Expr>)> = Vec::new();
  let mut non_combinable: Vec<Expr> = Vec::new();

  // I counts as (-1)^(1/2) while powers of one base are collected, which is
  // how wolframscript folds I (-1)^(1/4) into (-1)^(3/4). Only alongside
  // another power of -1 though: I I^n stays I^(1 + n), not (-1)^(1/2 + n/2).
  let rational_exponent = |exp: &Expr| matches!(exp, Expr::FunctionCall { name, args } if name == "Rational" && args.len() == 2);
  let merges_with_neg_one = args.iter().any(|arg| {
    let (base, exp) = extract_base_exponent_ref(arg);
    matches!(base.as_ref(), Expr::Integer(-1)) && rational_exponent(&exp)
  });
  // With another numeric coefficient `I` is part of a complex number,
  // which a power of `I` with a symbolic exponent does not absorb:
  // `I I^n` is `I^(1 + n)` but `I/2 I^n` and `-I I^n` stay as they are.
  let is_unit_i =
    |e: &Expr| matches!(e, Expr::Identifier(s) | Expr::Constant(s) if s == "I");
  let keep_i_apart = !MERGE_COEFFICIENT_IS_ONE.with(std::cell::Cell::get)
    && args.iter().any(|arg| {
      let (base, exp) = extract_base_exponent_ref(arg);
      is_unit_i(base.as_ref())
        && crate::functions::math_ast::try_eval_to_f64(&exp).is_none()
    });
  for arg in &args {
    if keep_i_apart && is_unit_i(arg) {
      non_combinable.push(arg.clone());
      continue;
    }
    // Don't combine Plus, Times, or complex expressions - only identifiers, constants, and powers thereof
    let (base, exp) = extract_base_exponent_ref(arg);
    let (base, exp) = if merges_with_neg_one
      && matches!(base.as_ref(), Expr::Identifier(s) | Expr::Constant(s) if s == "I")
      && (matches!(exp.as_ref(), Expr::Integer(_)) || rational_exponent(&exp))
    {
      (
        Cow::Owned(Expr::Integer(-1)),
        Cow::Owned(multiply_exponents(&exp, &make_rational(1, 2))),
      )
    } else {
      (base, exp)
    };
    let combinable = match base.as_ref() {
      Expr::Identifier(_) | Expr::Constant(_) => true,
      // Exact numbers too: b^r b^s = b^(r+s) holds for a fixed base whatever
      // its sign, so (-1)^(1/3) (-1)^(2/3) folds to -1 and 2^(1/3) 2^(1/2)
      // to 2^(5/6). Merging different bases under one exponent is a separate,
      // branch-sensitive rule handled in the second pass.
      Expr::Integer(_) | Expr::BigInteger(_) => true,
      // A string is an atom like a symbol: `"a" "a"` is `"a"^2`.
      Expr::String(_) => true,
      // A machine real too: `2. 2.^x` is `2.^(1 + x)`.
      Expr::Real(_) => true,
      Expr::FunctionCall { .. } => true,
      // A curried call too: `g[1][x] g[1][x]` is `g[1][x]^2`, and
      // `f'[x]/(f[x] f'[x])` is `1/f[x]`.
      Expr::CurriedCall { .. } => true,
      // A rendered picture is a base like any other expression:
      // `g g` is `g^2` for a `Graphics3D` as it is for a `Graphics`.
      Expr::Graphics { .. } => true,
      // A power base too: `Sqrt[E^x] Sqrt[E^x]` is `E^x`.
      Expr::BinaryOp {
        op: BinaryOperator::Plus | BinaryOperator::Minus | BinaryOperator::Power,
        ..
      } => true,
      // A product node too, as its `Times[…]` call is: `(2 I)^n (2 I)^m` is
      // `(2*I)^(m + n)`.
      Expr::BinaryOp {
        op: BinaryOperator::Times,
        ..
      } => true,
      _ => false,
    };
    if !combinable {
      non_combinable.push(arg.clone());
      continue;
    }
    // Evaluated bases (atoms and calls) are compared structurally; only a
    // raw operator node, which may print the same as a call, needs its
    // printed form. Printing every base was the cost of multiplying large
    // numeric expressions.
    let raw =
      |e: &Expr| matches!(e, Expr::BinaryOp { .. } | Expr::UnaryOp { .. });
    let base_key = if raw(&base) {
      expr_to_string(&base)
    } else {
      String::new()
    };
    let found = groups.iter_mut().find(|(k, b, _)| {
      if raw(&base) || raw(b) {
        let other = if k.is_empty() {
          expr_to_string(b)
        } else {
          k.clone()
        };
        let mine = if base_key.is_empty() {
          expr_to_string(&base)
        } else {
          base_key.clone()
        };
        other == mine
      } else {
        crate::evaluator::pattern_matching::expr_equal(b, &base)
      }
    });
    if let Some(group) = found {
      group.2.push(exp.into_owned());
    } else {
      groups.push((base_key, base.into_owned(), vec![exp.into_owned()]));
    }
  }

  let mut result: Vec<Expr> = Vec::new();
  // Merging a power of a PRODUCT base can hand back a product of its own:
  // `(2 Pi)^(-1/2) (2 Pi)^(-1/2)` merges to `(2 Pi)^-1`, which distributes
  // into `1/2 · Pi^-1`. Those new factors have bases of their own that may
  // merge with groups already formed (here `Pi^(1/2)`), so the grouping has
  // to run again over the spliced factors — otherwise
  // `Sqrt[Pi]/(2 Pi)` and even the unreduced `Pi/(2 Pi)` survive.
  let mut split_into_factors = false;
  for (_key, base, exponents) in groups {
    if exponents.len() == 1 {
      // Single occurrence — no combining needed, reconstruct original form
      if matches!(&exponents[0], Expr::Integer(1)) {
        result.push(base);
      } else {
        result.push(power_two(&base, &exponents[0])?);
      }
    } else {
      // Multiple occurrences — add exponents
      let combined_exp = plus_ast(&exponents)?;
      if matches!(&combined_exp, Expr::Integer(0)) {
        // x^0 = 1, skip (will be absorbed into coefficient)
        // But Infinity^0 and ComplexInfinity^0 are Indeterminate
        let is_inf = matches!(&base, Expr::Identifier(s) if s == "Infinity" || s == "ComplexInfinity");
        if is_inf {
          return Ok(vec![id_expr("Indeterminate")]);
        }
        // A machine base leaves the machine one: `2.^x 2.^-x` is `1.`.
        if matches!(base, Expr::Real(_)) {
          result.push(Expr::Real(1.0));
        }
        continue;
      }
      let merged = power_two(&base, &combined_exp)?;
      // Only a PRODUCT base can split into factors with bases the grouping
      // has not already seen. A plain base must not be spliced: `2^(3/2)`
      // comes back as `2 Sqrt[2]`, which would regroup straight back into
      // `2^(3/2)` and spin forever.
      let merged_factors = product_factors_of(&merged);
      if merged_factors.len() > 1
        && (product_factors_of(&base).len() > 1
          // (`E^(-Log[2] - Log[Pi])` is `1/(2 Pi)`.)
          || matches!(&base, Expr::Constant(e) | Expr::Identifier(e)
            if e == "E"))
        && depth < COMBINE_LIKE_BASES_MAX_ROUNDS
      {
        split_into_factors = true;
        result.extend(merged_factors);
      } else {
        result.push(merged);
      }
    }
  }
  result.extend(non_combinable);
  if split_into_factors {
    return combine_like_bases_depth(result, depth + 1);
  }

  // Second pass: combine bases with the same fractional exponent
  // e.g. Sqrt[2] * Sqrt[3] = 2^(1/2) * 3^(1/2) → 6^(1/2) = Sqrt[6]
  // Also handles Sqrt[E] * Sqrt[2] → Sqrt[2*E], etc.
  let mut combined: Vec<Expr> = Vec::new();
  let mut used = vec![false; result.len()];
  for i in 0..result.len() {
    if used[i] {
      continue;
    }
    let (base_i, exp_i) = extract_base_exponent_ref(&result[i]);
    // Pi and the other constants may be identifiers rather than `Constant`s.
    fn numeric_like_with_idents(e: &Expr) -> bool {
      match e {
        Expr::Identifier(name) => matches!(
          name.as_str(),
          "Pi"
            | "E"
            | "EulerGamma"
            | "GoldenRatio"
            | "Catalan"
            | "Degree"
            | "Glaisher"
            | "Khinchin"
        ),
        Expr::FunctionCall { name, args } if name == "Times" => {
          args.iter().all(numeric_like_with_idents)
        }
        other => is_numeric_like(other),
      }
    }
    // Only combine bases that are numeric-like (integers, constants, or products thereof)
    // This avoids combining purely symbolic expressions like Sqrt[x]*Sqrt[y]
    // A positive numeric sum (`1 + Sqrt[5]`) joins a radical too:
    // Sqrt[2] Sqrt[1 + Sqrt[5]] is Sqrt[2 (1 + Sqrt[5])].
    // (Not while such a merge is being built: its radical may split again.)
    fn numeric_sum(e: &Expr) -> bool {
      !SUM_RADICAL_MERGE.with(std::cell::Cell::get)
        && matches!(e, Expr::FunctionCall { name, .. } if name == "Plus")
        && crate::functions::predicate_ast::is_numeric_q(e)
        && try_eval_to_f64(e).is_some_and(|v| v != 0.0)
    }
    let is_negative = |e: &Expr| {
      negative_number_magnitude(e).is_some()
        || numeric_sum(e) && try_eval_to_f64(e).is_some_and(|v| v < 0.0)
    };
    fn positive_numeric_sum(e: &Expr) -> bool {
      !SUM_RADICAL_MERGE.with(std::cell::Cell::get)
        && matches!(e, Expr::FunctionCall { name, .. } if name == "Plus")
        && crate::functions::predicate_ast::is_numeric_q(e)
        && try_eval_to_f64(e).is_some_and(|v| v > 0.0)
    }
    let is_combinable_base = is_numeric_like(&base_i)
      || numeric_sum(&base_i)
      || numeric_like_with_idents(&base_i);
    let is_rational_exp = matches!(
      exp_i.as_ref(),
      Expr::FunctionCall { name, args } if name == "Rational" && args.len() == 2
    );
    // Numeric bases under one symbolic exponent multiply: `2^x 3^x` is
    // `6^x`, `E^x 2.^x` is `5.43656365691809^x`, and an opposite exponent
    // divides, `2^x 3^x 5^(-x)` being `(6/5)^x`. As for a rational
    // exponent, at most one base may be negative.
    let numeric_base = |b: &Expr| {
      numeric_like_with_idents(b)
        || matches!(b, Expr::Identifier(s) | Expr::Constant(s) if s == "I")
    };
    if numeric_base(&base_i)
      && !crate::functions::predicate_ast::is_numeric_q(&exp_i)
    {
      let exp_i = exp_i.into_owned();
      let neg_exp_i = times_ast(&[Expr::Integer(-1), exp_i.clone()])?;
      let mut negative_bases =
        usize::from(negative_number_magnitude(&base_i).is_some());
      let mut bases = vec![base_i.into_owned()];
      let mut taken: Vec<usize> = Vec::new();
      for j in (i + 1)..result.len() {
        if used[j] {
          continue;
        }
        let (base_j, exp_j) = extract_base_exponent(&result[j]);
        if !numeric_base(&base_j) {
          continue;
        }
        let same =
          crate::evaluator::pattern_matching::expr_equal(&exp_j, &exp_i);
        if !same
          && !crate::evaluator::pattern_matching::expr_equal(&exp_j, &neg_exp_i)
        {
          continue;
        }
        if negative_number_magnitude(&base_j).is_some() {
          if negative_bases > 0 {
            continue;
          }
          negative_bases += 1;
        }
        bases.push(if same {
          base_j
        } else {
          power_two(&base_j, &Expr::Integer(-1))?
        });
        taken.push(j);
      }
      if bases.len() == 1 {
        combined.push(result[i].clone());
        continue;
      }
      let product = times_ast(&bases)?;
      // A coefficient sharing a prime with the merged base splits it again
      // (`3 (2/3)^n` is `2^n 3^(1 - n)`), so such a merge is not made.
      if merged_base_shares_coefficient_prime(&product) {
        combined.push(result[i].clone());
        continue;
      }
      for j in taken {
        used[j] = true;
      }
      combined.push(power_two(&product, &exp_i)?);
      continue;
    }
    if !is_combinable_base || !is_rational_exp {
      combined.push(result[i].clone());
      continue;
    }
    let exp_key = expr_to_string(&exp_i);
    // a^r b^r = (a b)^r only holds while the arguments of the principal
    // values still add up inside (-Pi, Pi], so at most one of the bases may
    // be negative. (-1)^(1/3) (-1)^(1/3) is (-1)^(2/3), not 1^(1/3).
    let mut negative_bases = usize::from(is_negative(&base_i));
    let exp_i = exp_i.into_owned();
    let mut bases_to_multiply = vec![base_i.into_owned()];
    let mut merged_js: Vec<usize> = Vec::new();
    // A sum also joins a radical of the opposite exponent:
    // `Sqrt[2]/Sqrt[1 + Sqrt[2]]` is `Sqrt[2/(1 + Sqrt[2])]`.
    let opposite_key = rational_parts(&exp_i)
      .map(|(p, q)| expr_to_string(&make_rational(-p, q)));
    for j in (i + 1)..result.len() {
      if used[j] {
        continue;
      }
      let (base_j, exp_j) = extract_base_exponent(&result[j]);
      if (positive_numeric_sum(&base_j)
        || positive_numeric_sum(&bases_to_multiply[0]))
        && (is_pos_numeric(&base_j) || positive_numeric_sum(&base_j))
        && (is_pos_numeric(&bases_to_multiply[0])
          || positive_numeric_sum(&bases_to_multiply[0]))
        && opposite_key.as_ref() == Some(&expr_to_string(&exp_j))
      {
        bases_to_multiply.push(power_two(&base_j, &Expr::Integer(-1))?);
        used[j] = true;
        merged_js.push(j);
        continue;
      }
      let combinable_j = is_numeric_like(&base_j)
        || numeric_sum(&base_j)
        || numeric_like_with_idents(&base_j);
      if combinable_j && expr_to_string(&exp_j) == exp_key {
        if is_negative(&base_j) {
          if negative_bases > 0 {
            continue;
          }
          negative_bases += 1;
        }
        bases_to_multiply.push(base_j);
        used[j] = true;
        merged_js.push(j);
      }
    }
    if bases_to_multiply.len() == 1 {
      combined.push(result[i].clone());
    } else {
      let product = times_ast(&bases_to_multiply)?;
      // A merged radicand that is a perfect square (integer square times
      // even powers of named constants, e.g. 4 Pi^2) extracts fully:
      // 1/(Sqrt[Pi] Sqrt[4 Pi]) → 1/Sqrt[4 Pi^2] → 1/(2 Pi).
      let extracted = (|| -> Option<Expr> {
        let half = match &exp_i {
          Expr::FunctionCall { name, args }
            if name == "Rational" && args.len() == 2 =>
          {
            match (&args[0], &args[1]) {
              (Expr::Integer(n), Expr::Integer(2)) if n.abs() == 1 => *n,
              _ => return None,
            }
          }
          _ => return None,
        };
        let mut int_part: i128 = 1;
        let mut const_pows: Vec<(String, i128)> = Vec::new();
        let mut stack = vec![product.clone()];
        while let Some(f) = stack.pop() {
          match &f {
            Expr::Integer(n) if *n > 0 => {
              int_part = int_part.checked_mul(*n)?;
            }
            Expr::Identifier(name) | Expr::Constant(name) => {
              match const_pows.iter_mut().find(|(n, _)| n == name) {
                Some((_, k)) => *k += 1,
                None => const_pows.push((name.clone(), 1)),
              }
            }
            Expr::FunctionCall { name, args } if name == "Times" => {
              stack.extend(args.iter().cloned());
            }
            Expr::FunctionCall { name, args }
              if name == "Power"
                && args.len() == 2
                && matches!(&args[1], Expr::Integer(k) if *k > 0) =>
            {
              let Expr::Integer(k) = args[1] else {
                return None;
              };
              match &args[0] {
                Expr::Identifier(name) | Expr::Constant(name) => {
                  match const_pows.iter_mut().find(|(n, _)| n == name) {
                    Some((_, kk)) => *kk += k,
                    None => const_pows.push((name.clone(), k)),
                  }
                }
                _ => return None,
              }
            }
            Expr::BinaryOp {
              op: BinaryOperator::Times,
              left,
              right,
            } => {
              stack.push(left.as_ref().clone());
              stack.push(right.as_ref().clone());
            }
            Expr::BinaryOp {
              op: BinaryOperator::Power,
              left,
              right,
            } if matches!(right.as_ref(), Expr::Integer(k) if *k > 0) => {
              let Expr::Integer(k) = right.as_ref() else {
                return None;
              };
              match left.as_ref() {
                Expr::Identifier(name) | Expr::Constant(name) => {
                  match const_pows.iter_mut().find(|(n, _)| n == name) {
                    Some((_, kk)) => *kk += k,
                    None => const_pows.push((name.clone(), *k)),
                  }
                }
                _ => return None,
              }
            }
            _ => return None,
          }
        }
        let root = (int_part as f64).sqrt().round() as i128;
        if root * root != int_part || const_pows.iter().any(|(_, k)| k % 2 != 0)
        {
          return None;
        }
        let mut factors: Vec<Expr> = Vec::new();
        if root != 1 {
          factors.push(Expr::Integer(root));
        }
        for (name, k) in const_pows {
          let base = Expr::Identifier(name);
          factors.push(if k == 2 {
            base
          } else {
            power_two(&base, &Expr::Integer(k / 2)).ok()?
          });
        }
        let extracted = match factors.len() {
          0 => Expr::Integer(1),
          1 => factors.into_iter().next().unwrap(),
          _ => times_ast(&factors).ok()?,
        };
        if half > 0 {
          Some(extracted)
        } else {
          power_two(&extracted, &Expr::Integer(-1)).ok()
        }
      })();
      // A negative merged radicand goes through the shared negative-base rule
      // rather than power_two, which would split the sign back off and hand
      // the pieces straight back to this merge.
      let merged_negative =
        match (negative_number_magnitude(&product), rational_parts(&exp_i)) {
          (Some(magnitude), Some((p, q))) => {
            Some(negative_base_rational_power(&magnitude, p, q)?)
          }
          _ => None,
        };
      match (extracted, merged_negative) {
        (Some(e), _) => combined.push(e),
        (None, Some(e)) => combined.push(e),
        (None, None)
          if bases_to_multiply.iter().any(|b| {
            matches!(&*extract_base_exponent_ref(b).0,
              Expr::FunctionCall { name, .. } if name == "Plus")
          }) =>
        {
          // A merged sum stands only as one radical of the product; when
          // the power splits it again, the factors stay as they were.
          SUM_RADICAL_MERGE.with(|m| m.set(true));
          let merged = power_two(&product, &exp_i);
          SUM_RADICAL_MERGE.with(|m| m.set(false));
          let merged = merged?;
          let merged_exp = extract_base_exponent_ref(&merged).1;
          let equal = crate::evaluator::pattern_matching::expr_equal;
          let inverse = || {
            rational_parts(&exp_i).is_some_and(|(p, q)| {
              p < 0 && equal(&merged_exp, &make_rational(-p, q))
            })
          };
          if equal(&merged_exp, &exp_i) || inverse() {
            combined.push(merged);
          } else {
            combined.push(result[i].clone());
            combined.extend(merged_js.iter().map(|&j| result[j].clone()));
          }
        }
        (None, None) => combined.push(power_two(&product, &exp_i)?),
      }
    }
  }

  // Third pass: pair Power[a, e] with Power[b, -e] for positive numeric a, b
  // and rational e — merging into Power[a/b, e]. E.g. Sqrt[2]/Sqrt[6] →
  // Sqrt[2/6] = Sqrt[1/3] = 1/Sqrt[3]. Avoids leaving the expression in
  // the unsimplified Times[Sqrt[a], Power[Sqrt[b], -1]] form.
  // A base for which Sqrt[a]/Sqrt[b] = Sqrt[a/b] holds: positive integers,
  // positive rationals, the standard positive real constants (Pi, E, …), and
  // positive products/powers of those. wolframscript combines
  // Sqrt[2]/Sqrt[Pi] → Sqrt[2/Pi] and Sqrt[Pi]/Sqrt[2] → Sqrt[Pi/2], so the
  // constants must be admitted here (not just plain numbers). Free symbols are
  // excluded, leaving Sqrt[x]/Sqrt[y] split like wolframscript.
  // First scan for pairs (i positive, j negative) and mark consumed.
  let mut consumed = vec![false; combined.len()];
  let mut pairs: Vec<(usize, usize)> = Vec::new(); // (pos_idx, neg_idx)
  for i in 0..combined.len() {
    if consumed[i] {
      continue;
    }
    let (base_i, exp_i) = extract_base_exponent_ref(&combined[i]);
    let (base_i, exp_i) = (base_i.as_ref(), exp_i.as_ref());
    let exp_i_is_pos_rat = matches!(
      &exp_i,
      Expr::FunctionCall { name, args } if name == "Rational" && args.len() == 2
        && matches!(&args[0], Expr::Integer(n) if *n > 0)
    );
    // A positive numeric sum pairs up too: `Sqrt[2]/Sqrt[1 + Sqrt[5]]` is
    // `Sqrt[2/(1 + Sqrt[5])]` (at most one of the two may be a sum).
    let sum_i = positive_numeric_sum(base_i);
    if !(is_pos_numeric(base_i) || sum_i) || !exp_i_is_pos_rat {
      continue;
    }
    let neg_exp_i = times_ast(&[Expr::Integer(-1), exp_i.clone()])?;
    let neg_exp_key = expr_to_string(&neg_exp_i);
    for j in 0..combined.len() {
      if j == i || consumed[j] {
        continue;
      }
      let (base_j, exp_j) = extract_base_exponent(&combined[j]);
      let sum_j = !sum_i && positive_numeric_sum(&base_j);
      if (is_pos_numeric(&base_j) || sum_j)
        && expr_to_string(&exp_j) == neg_exp_key
      {
        if sum_i || sum_j {
          // The quotient stands only as one radical; when its power splits
          // again, the factors stay as they were.
          SUM_RADICAL_MERGE.with(|m| m.set(true));
          let quotient = divide_two(base_i, &base_j).and_then(|r| {
            let r = crate::evaluator::evaluate_expr_to_expr(&r)?;
            power_two(&r, exp_i).map(|m| (r, m))
          });
          SUM_RADICAL_MERGE.with(|m| m.set(false));
          let (_, merged) = quotient?;
          if radical_factor_count(&merged) >= 2 {
            continue;
          }
        }
        pairs.push((i, j));
        consumed[i] = true;
        consumed[j] = true;
        break;
      }
    }
  }
  // Build merged: keep original order, replacing each pair's pos-index slot
  // with the merged Sqrt[a/b] and skipping the neg-index slot.
  let mut merged: Vec<Expr> = Vec::new();
  let mut neg_indices: std::collections::HashSet<usize> =
    std::collections::HashSet::new();
  let mut pos_replacements: std::collections::HashMap<usize, Expr> =
    std::collections::HashMap::new();
  for (pi, ni) in &pairs {
    let (base_p, exp_p) = extract_base_exponent(&combined[*pi]);
    let (base_n, _) = extract_base_exponent(&combined[*ni]);
    // Normalize the radicand: divide_two leaves a base like 2/Pi over 5 as the
    // unreduced (2*Pi^(-1))/5, so re-evaluate it to the canonical 2/(5*Pi)
    // before wrapping it back up — matching wolframscript's Sqrt[2/(5*Pi)].
    // The bases are positive numerics/constants here, so this never recurses
    // back into a Sqrt-product.
    let ratio =
      crate::evaluator::evaluate_expr_to_expr(&divide_two(&base_p, &base_n)?)?;
    pos_replacements.insert(*pi, power_two(&ratio, &exp_p)?);
    neg_indices.insert(*ni);
  }
  for i in 0..combined.len() {
    if neg_indices.contains(&i) {
      continue;
    }
    if let Some(replacement) = pos_replacements.remove(&i) {
      merged.push(replacement);
    } else {
      merged.push(combined[i].clone());
    }
  }

  Ok(merged)
}

/// `SeriesData[var, x0, coeffs, nmin, nmax, denom] * var^k` →
/// shift the series's exponent range by `k`. `k` may be Integer,
/// `Rational[p, q]`, or `BinaryOp Divide` of two integers. Returns
/// `None` if `series` isn't a SeriesData, `power` isn't a recognized
/// `var^k` form, or the variables don't match.
fn try_series_data_times_var_power(
  series: &Expr,
  power: &Expr,
) -> std::option::Option<Expr> {
  // Match a SeriesData head.
  let (var, x0, coeffs, nmin, nmax, denom) = match series {
    Expr::FunctionCall { name, args }
      if name == "SeriesData" && args.len() == 6 =>
    {
      let nmin = match &args[3] {
        Expr::Integer(n) => *n,
        _ => return None,
      };
      let nmax = match &args[4] {
        Expr::Integer(n) => *n,
        _ => return None,
      };
      let denom = match &args[5] {
        Expr::Integer(d) if *d > 0 => *d,
        _ => return None,
      };
      let coeffs = match &args[2] {
        Expr::List(items) => items.clone(),
        _ => return None,
      };
      (args[0].clone(), args[1].clone(), coeffs, nmin, nmax, denom)
    }
    _ => return None,
  };

  // Match `var^k`. Accept the bare variable (k = 1), Power[var, Integer],
  // Power[var, Rational], or Power[var, BinaryOp Divide of integers].
  let var_name = match &var {
    Expr::Identifier(n) => n.clone(),
    _ => return None,
  };
  let same_var = |e: &Expr| matches!(e, Expr::Identifier(n) if *n == var_name);
  let extract_pq = |exp: &Expr| -> Option<(i128, i128)> {
    match exp {
      Expr::Integer(n) => Some((*n, 1)),
      Expr::FunctionCall { name, args }
        if name == "Rational" && args.len() == 2 =>
      {
        if let (Expr::Integer(p), Expr::Integer(q)) = (&args[0], &args[1])
          && *q > 0
        {
          Some((*p, *q))
        } else {
          None
        }
      }
      Expr::BinaryOp {
        op: BinaryOperator::Divide,
        left,
        right,
      } => {
        if let (Expr::Integer(p), Expr::Integer(q)) =
          (left.as_ref(), right.as_ref())
          && *q > 0
        {
          Some((*p, *q))
        } else {
          None
        }
      }
      _ => None,
    }
  };
  let (p, q) = match power {
    e if same_var(e) => (1i128, 1i128),
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      left,
      right,
    } if same_var(left) => extract_pq(right)?,
    Expr::FunctionCall { name, args }
      if name == "Power" && args.len() == 2 && same_var(&args[0]) =>
    {
      extract_pq(&args[1])?
    }
    _ => return None,
  };

  // At infinity the series is one in 1/x; about another point than 0 the
  // power is a series itself.
  let at_infinity = crate::functions::calculus_ast::is_infinity(&x0)
    || is_neg_infinity(&x0)
    || matches!(&x0, Expr::Identifier(s) if s == "ComplexInfinity");
  if !at_infinity
    && crate::functions::math_ast::try_eval_to_f64(&x0)
      .is_some_and(|center| center != 0.0)
  {
    return None;
  }
  let p = if at_infinity { -p } else { p };

  // Lift to the common denominator d = lcm(denom, q).
  let g = gcd_i128(denom, q);
  if g == 0 {
    return None;
  }
  let d = (denom / g).saturating_mul(q);
  let scale_old = d / denom;
  let shift = p * (d / q);
  let new_nmin = nmin * scale_old + shift;

  // For an integer-power shift (q == 1), keep all original coefficients
  // and shift `nmax` by `p` directly. For a fractional shift the
  // resulting series loses one term of precision: wolframscript
  // truncates exactly at the new slot of the original's last
  // coefficient, dropping it. So `len(coefs)` shrinks by one and
  // `nmax = (orig_nmax - 1) * scale + new-denom shift`.
  let (new_nmax, new_coeffs) = if q == 1 || at_infinity {
    let mut out: Vec<Expr> = Vec::new();
    for (i, c) in coeffs.iter().enumerate() {
      if i > 0 {
        for _ in 0..(scale_old - 1) {
          out.push(Expr::Integer(0));
        }
      }
      out.push(c.clone());
    }
    (nmax * scale_old + shift, out)
  } else {
    // Drop the last original coefficient, then lift the rest.
    let trunc_nmax = (nmax - 1) * scale_old + shift;
    if coeffs.is_empty() {
      return None;
    }
    let kept: Vec<Expr> = coeffs[..coeffs.len() - 1].to_vec();
    let mut out: Vec<Expr> = Vec::new();
    for (i, c) in kept.iter().enumerate() {
      if i > 0 {
        for _ in 0..(scale_old - 1) {
          out.push(Expr::Integer(0));
        }
      }
      out.push(c.clone());
    }
    (trunc_nmax, out)
  };
  let data = vec![
    var,
    x0,
    Expr::List(new_coeffs.into()),
    Expr::Integer(new_nmin),
    Expr::Integer(new_nmax),
    Expr::Integer(d),
  ];
  Some(call("SeriesData", data))
}

/// Times[args...] - Product of arguments, with list threading
/// Machine fold for a Times whose arguments include a machine Real and a
/// NESTED exact-times-constant product (Times[-35, Pi]): wolframscript
/// keeps the nested product out of the outer coefficient pool —
/// Times[39, Times[-35, Pi], r] = ((39 * r) * -35) * N[Pi], one ulp away
/// from the flat Times[39, -35, Pi, r] = (-1365 * r) * N[Pi]
/// (wolframscript-verified; differential fuzzer, seed
/// 4134943276941009607). Returns None unless the argument list is exactly
/// this shape: only machine reals, exact numbers, numeric-constant
/// expressions, and at least one real-free nested product carrying both an
/// exact coefficient and a constant part.
pub fn nested_exact_const_machine_times(args: &[Expr]) -> Option<Expr> {
  fn exact_val(e: &Expr) -> Option<(i128, i128)> {
    match e {
      Expr::Integer(n) => Some((*n, 1)),
      Expr::FunctionCall { name, args }
        if name == "Rational" && args.len() == 2 =>
      {
        match (&args[0], &args[1]) {
          (Expr::Integer(n), Expr::Integer(d)) if *d != 0 => {
            if *d < 0 {
              Some((-n, -d))
            } else {
              Some((*n, *d))
            }
          }
          _ => None,
        }
      }
      _ => None,
    }
  }
  fn contains_real(e: &Expr) -> bool {
    match e {
      Expr::Real(_) | Expr::BigFloat(..) => true,
      Expr::BinaryOp { left, right, .. } => {
        contains_real(left) || contains_real(right)
      }
      Expr::UnaryOp { operand, .. } => contains_real(operand),
      Expr::FunctionCall { args, .. } | Expr::List(args) => {
        args.iter().any(contains_real)
      }
      _ => false,
    }
  }
  fn times_factors(e: &Expr) -> Option<Vec<Expr>> {
    match e {
      Expr::FunctionCall { name, args } if name == "Times" => {
        Some(args.to_vec())
      }
      Expr::BinaryOp {
        op: BinaryOperator::Times,
        left,
        right,
      } => {
        let mut v =
          times_factors(left).unwrap_or_else(|| vec![(**left).clone()]);
        v.extend(
          times_factors(right).unwrap_or_else(|| vec![(**right).clone()]),
        );
        Some(v)
      }
      _ => None,
    }
  }
  let mul_exact = |a: (i128, i128), b: (i128, i128)| -> Option<(i128, i128)> {
    let n = a.0.checked_mul(b.0)?;
    let d = a.1.checked_mul(b.1)?;
    let g = {
      // `unsigned_abs`: `-2^127` is an i128 whose negation is not.
      let (mut x, mut y) = (n.unsigned_abs(), d.unsigned_abs());
      while y != 0 {
        let t = x % y;
        x = y;
        y = t;
      }
      i128::try_from(x.max(1)).ok()?
    };
    Some((n / g, d / g))
  };

  // Only a machine real next to a nested product folds here; anything else
  // is left alone before any factor is evaluated numerically.
  if !args.iter().any(|a| matches!(a, Expr::Real(_)))
    || !args.iter().any(|a| times_factors(a).is_some())
  {
    return None;
  }
  let mut outer_exact: Option<(i128, i128)> = None;
  let mut first_numeric_exact: Option<bool> = None;
  let mut reals: Vec<f64> = Vec::new();
  let mut nested_coeffs: Vec<f64> = Vec::new();
  let mut const_tail: Vec<f64> = Vec::new();
  let mut has_nested = false;

  for arg in args {
    if let Some(v) = exact_val(arg) {
      first_numeric_exact.get_or_insert(true);
      outer_exact = Some(mul_exact(outer_exact.unwrap_or((1, 1)), v)?);
    } else if let Expr::Real(r) = arg {
      first_numeric_exact.get_or_insert(false);
      reals.push(*r);
    } else if let Some(factors) = times_factors(arg) {
      if contains_real(arg) {
        return None;
      }
      let mut exact: Option<(i128, i128)> = None;
      let mut consts: Vec<f64> = Vec::new();
      for f in &factors {
        if let Some(v) = exact_val(f) {
          exact = Some(mul_exact(exact.unwrap_or((1, 1)), v)?);
        } else {
          consts.push(try_eval_to_f64(f)?);
        }
      }
      if consts.is_empty() {
        return None;
      }
      has_nested = true;
      if let Some(e) = exact {
        nested_coeffs.push(e.0 as f64 / e.1 as f64);
        const_tail.extend(consts);
      } else {
        // A constant-only product folds its factors in canonical order:
        // `Times[Pi/Sqrt[2], 0.1]` is `(0.1*2^(-1/2))*Pi`, and
        // `Times[(42 + Pi)/(Pi - 10), r]` takes `(-10 + Pi)^-1` before
        // `42 + Pi` (wolframscript-verified on 140 products).
        const_tail.extend(consts);
      }
    } else if !contains_real(arg)
      && let Some(v) = try_eval_to_f64(arg)
    {
      const_tail.push(v);
    } else {
      return None;
    }
  }
  if reals.is_empty() || !has_nested {
    return None;
  }

  let exact_f = outer_exact.map_or(1.0, |(n, d)| n as f64 / d as f64);
  let mut fold: Vec<f64> = Vec::new();
  if outer_exact.is_some() && first_numeric_exact == Some(true) {
    fold.push(exact_f);
  }
  fold.extend_from_slice(&reals);
  let mut total = machine_tree_fold(&fold, |a, b| a * b);
  if outer_exact.is_some() && first_numeric_exact != Some(true) {
    total *= exact_f;
  }
  for c in &nested_coeffs {
    total *= c;
  }
  for c in &const_tail {
    total *= c;
  }
  Some(Expr::Real(total))
}

/// True for an exponent that is a real number (`2`, `1/2`, `0.5`) — those
/// powers keep their own canonical form in `Times` — as opposed to a
/// symbolic or complex one (`x`, `Pi`, `I`), which absorbs coefficients.
fn is_real_number_exponent(exp: &Expr) -> bool {
  match exp {
    Expr::Integer(_)
    | Expr::BigInteger(_)
    | Expr::Real(_)
    | Expr::BigFloat(_, _) => true,
    Expr::FunctionCall { name, args } => name == "Rational" && args.len() == 2,
    _ => false,
  }
}

/// A power of an integer base with a non-real exponent absorbs the part of
/// the rational coefficient built from the base's primes (see
/// `absorb_coefficient_into_power`): 12*2^x → 3*2^(2 + x),
/// 2^x/12 → 2^(-2 + x)/3, 6^x/4 → 2^(-2 + x)*3^x. A real exponent keeps its
/// own canonical form: 4*Sqrt[2] stays as it is. Returns the re-multiplied
/// product when anything was absorbed.
fn absorb_coefficient_into_powers(
  coeff: &Expr,
  symbolic_args: &[Expr],
) -> Result<Option<Expr>, InterpreterError> {
  let big_coeff = match coeff {
    Expr::Integer(_) | Expr::BigInteger(_) => {
      crate::functions::math_ast::expr_to_bigint(coeff)
        .map(|n| (n, BigInt::from(1)))
    }
    Expr::FunctionCall { name, args }
      if name == "Rational" && args.len() == 2 =>
    {
      crate::functions::math_ast::expr_to_bigint(&args[0])
        .zip(crate::functions::math_ast::expr_to_bigint(&args[1]))
    }
    _ => None,
  };
  if let Some((cn, cd)) = big_coeff
    && cn != BigInt::ZERO
  {
    let mut negative = cn < BigInt::ZERO;
    let mut num = cn.magnitude().clone();
    let mut den = cd.magnitude().clone();
    let mut rebuilt: Vec<Expr> = Vec::with_capacity(symbolic_args.len());
    let mut changed = false;
    for factor in symbolic_args {
      let (base, exp) = extract_base_exponent(factor);
      // A positive rational base p/q whose primes the coefficient shares
      // splits into p^e q^-e, whose integer powers then absorb it:
      // 3*(2/3)^x → 2^x*3^(1 - x).
      if let Expr::FunctionCall { name, args: rargs } = &base
        && name == "Rational"
        && rargs.len() == 2
        && !is_real_number_exponent(&exp)
        && let (Some(p), Some(q)) = (
          crate::functions::math_ast::expr_to_bigint(&rargs[0]),
          crate::functions::math_ast::expr_to_bigint(&rargs[1]),
        )
        && p > BigInt::from(1)
        && q > BigInt::from(1)
      {
        // A coefficient equal to the base is one more factor of it:
        // 3/2*(3/2)^x → (3/2)^(1 + x) (but 9/4*(3/2)^x → (2/3)^(-2 - x)).
        if !negative && num == *p.magnitude() && den == *q.magnitude() {
          rebuilt.push(power_two(&base, &plus_ast(&[Expr::Integer(1), exp])?)?);
          num = Nat::from(1u8);
          den = Nat::from(1u8);
          changed = true;
          continue;
        }
        let pq = (&p * &q).magnitude().clone();
        if !is_one_big(&gcd_big(&pq, &num)) || !is_one_big(&gcd_big(&pq, &den))
        {
          rebuilt.push(power_two(&rargs[0], &exp)?);
          rebuilt.push(power_two(
            &rargs[1],
            &times_ast(&[Expr::Integer(-1), exp])?,
          )?);
          changed = true;
          continue;
        }
      }
      let Some(b) = (match &base {
        Expr::Integer(_) | Expr::BigInteger(_) => {
          crate::functions::math_ast::expr_to_bigint(&base)
        }
        _ => None,
      }) else {
        rebuilt.push(factor.clone());
        continue;
      };
      let m = b.magnitude().clone();
      if m < Nat::from(2u8) || is_real_number_exponent(&exp) {
        rebuilt.push(factor.clone());
        continue;
      }
      let base_negative = b < BigInt::ZERO;
      // A coefficient equal to a negative base is one more factor of it:
      // -2*(-2)^x → (-2)^(1 + x).
      if base_negative && negative && num == m && is_one_big(&den) {
        rebuilt.push(power_two(&base, &plus_ast(&[Expr::Integer(1), exp])?)?);
        num = Nat::from(1u8);
        negative = false;
        changed = true;
        continue;
      }
      if is_one_big(&gcd_big(&m, &num)) && is_one_big(&gcd_big(&m, &den)) {
        rebuilt.push(factor.clone());
        continue;
      }
      changed = true;
      let mut parts: Vec<(Nat, Expr)> = Vec::new();
      if base_negative {
        // The sign stays with the part of the base the coefficient shares
        // no prime with: 2*(-6)^x → (-3)^x*2^(1 + x), and becomes (-1)^x
        // when there is none: 2*(-2)^x → (-1)^x*2^(1 + x).
        let shared = shared_prime_part(&m, &num, &den);
        rebuilt.push(power_two(&biguint_expr(&(&m / &shared), true), &exp)?);
        absorb_coefficient_into_power(
          shared, exp, &mut num, &mut den, &mut parts,
        )?;
      } else {
        absorb_coefficient_into_power(m, exp, &mut num, &mut den, &mut parts)?;
      }
      for (g, e) in parts {
        rebuilt.push(power_two(&biguint_expr(&g, false), &e)?);
      }
    }
    if changed {
      // Re-multiply so the new powers merge with any other power of the
      // same base: 2*6^x*3^y → 2^(1 + x)*3^(x + y). The coefficient now
      // shares no prime with any base, so this does not come back here.
      let num = BigInt::from(num);
      let num = if negative { -num } else { num };
      let mut all = vec![crate::functions::math_ast::make_rational_expr(
        &num,
        &BigInt::from(den),
      )];
      all.extend(rebuilt);
      return times_ast(&all).map(Some);
    }
  }
  Ok(None)
}

/// Arbitrary-size natural number for the coefficient absorption below.
type Nat = num_bigint::BigUint;

/// Powers of numbers whose bases share prime factors, at least one of them
/// with a symbolic exponent, as powers of numbers that share none:
/// `2^b 6^a` is `2^(a + b) 3^a`, `6^a (2/3)^b` is `2^(a + b) 3^(a - b)`.
fn split_shared_power_bases(
  coeff: &Expr,
  symbolic_args: &[Expr],
) -> Result<Option<Expr>, InterpreterError> {
  struct Power {
    at: usize,
    negative: bool,
    num: Nat,
    den: Nat,
    exp: Expr,
  }
  if symbolic_args.len() < 2 {
    return Ok(None);
  }
  let one = || Nat::from(1u8);
  let mut powers: Vec<Power> = Vec::new();
  for (at, factor) in symbolic_args.iter().enumerate() {
    let (base, exp) = extract_base_exponent_ref(factor);
    let (num, den) = match base.as_ref() {
      Expr::Integer(_) | Expr::BigInteger(_) => {
        (crate::functions::math_ast::expr_to_bigint(&base), None)
      }
      Expr::FunctionCall { name, args }
        if name == "Rational" && args.len() == 2 =>
      {
        (
          crate::functions::math_ast::expr_to_bigint(&args[0]),
          crate::functions::math_ast::expr_to_bigint(&args[1]),
        )
      }
      _ => continue,
    };
    let Some(num) = num else { continue };
    if crate::syntax::contains_inexact(&exp)
      || matches!(exp.as_ref(), Expr::Integer(_))
    {
      continue;
    }
    powers.push(Power {
      at,
      negative: num < BigInt::ZERO,
      num: num.magnitude().clone(),
      den: den.map_or_else(one, |d| d.magnitude().clone()),
      exp: exp.into_owned(),
    });
  }
  if powers.len() < 2 {
    return Ok(None);
  }
  let share = |a: &Power, b: &Power| {
    [&a.num, &a.den]
      .iter()
      .any(|p| [&b.num, &b.den].iter().any(|q| !is_one_big(&gcd_big(p, q))))
  };
  // (Two roots of numbers are combined elsewhere.)
  let splits: Vec<bool> = powers
    .iter()
    .enumerate()
    .map(|(i, a)| {
      powers.iter().enumerate().any(|(j, b)| {
        i != j
          && !(is_real_number_exponent(&a.exp)
            && is_real_number_exponent(&b.exp))
          && share(a, b)
      })
    })
    .collect();
  if !splits.contains(&true) {
    return Ok(None);
  }
  // The bases apart from their common divisors, until no two share any.
  let mut parts: Vec<Nat> = Vec::new();
  let mut waiting: Vec<Nat> = powers
    .iter()
    .zip(&splits)
    .filter(|(_, s)| **s)
    .flat_map(|(p, _)| [p.num.clone(), p.den.clone()])
    .collect();
  while let Some(n) = waiting.pop() {
    if is_one_big(&n) {
      continue;
    }
    let Some(at) = parts.iter().position(|p| !is_one_big(&gcd_big(p, &n)))
    else {
      parts.push(n);
      continue;
    };
    let other = parts.swap_remove(at);
    let common = gcd_big(&other, &n);
    if common == other && common == n {
      parts.push(n);
      continue;
    }
    waiting.extend([&other / &common, &n / &common, common]);
  }
  let mut factors = vec![coeff.clone()];
  for (at, factor) in symbolic_args.iter().enumerate() {
    let Some((power, _)) =
      powers.iter().zip(&splits).find(|(p, s)| p.at == at && **s)
    else {
      factors.push(factor.clone());
      continue;
    };
    let mut signed = power.negative;
    let mut own: Vec<(Nat, bool, u32)> = Vec::new();
    for (number, inverse) in [(&power.num, false), (&power.den, true)] {
      let mut rest = number.clone();
      for part in &parts {
        let mut count = 0;
        while divides_big(part, &rest) {
          rest /= part;
          count += 1;
        }
        if count > 0 {
          own.push((part.clone(), inverse, count));
        }
      }
    }
    // The sign stays with a part that no other power has.
    let alone = own.iter().position(|(part, inverse, count)| {
      !inverse
        && *count == 1
        && powers.iter().zip(&splits).all(|(p, s)| {
          p.at == at
            || !*s
            || !divides_big(part, &p.num) && !divides_big(part, &p.den)
        })
    });
    for (i, (part, inverse, count)) in own.iter().enumerate() {
      let negative = signed && alone == Some(i);
      signed = signed && !negative;
      let mut exp = scale_exponent(*count, &power.exp)?;
      if *inverse {
        exp = crate::evaluator::evaluate_function_call_ast(
          "Expand",
          &[times_ast(&[Expr::Integer(-1), exp])?],
        )?;
      }
      factors.push(power_two(&biguint_expr(part, negative), &exp)?);
    }
    if signed {
      factors.push(power_two(&Expr::Integer(-1), &power.exp)?);
    }
  }
  times_ast(&factors).map(Some)
}

fn gcd_big(a: &Nat, b: &Nat) -> Nat {
  let (mut a, mut b) = (a.clone(), b.clone());
  while b != Nat::ZERO {
    let r = &a % &b;
    a = b;
    b = r;
  }
  a
}

fn is_one_big(n: &Nat) -> bool {
  *n == Nat::from(1u8)
}

fn divides_big(d: &Nat, n: &Nat) -> bool {
  (n % d) == Nat::ZERO
}

fn biguint_expr(n: &Nat, negative: bool) -> Expr {
  let n = BigInt::from(n.clone());
  crate::functions::math_ast::bigint_to_expr(if negative { -n } else { n })
}

/// The largest divisor of `g` made only of primes that also divide `num` or
/// `den` — for `g = 60` against a coefficient `2` that is `4`.
fn shared_prime_part(g: &Nat, num: &Nat, den: &Nat) -> Nat {
  let mut rest = g.clone();
  let mut shared = Nat::from(1u8);
  loop {
    let mut h = gcd_big(&rest, num);
    if is_one_big(&h) {
      h = gcd_big(&rest, den);
    }
    if is_one_big(&h) {
      return shared;
    }
    while divides_big(&h, &rest) {
      rest /= &h;
      shared *= &h;
    }
  }
}

/// `g = r^t` with the largest such `t`, if `t > 1`.
fn perfect_power_root(g: &Nat) -> Option<(Nat, u32)> {
  let bits = g.bits() as u32;
  (2..bits).rev().find_map(|t| {
    let r = g.nth_root(t);
    (r.pow(t) == *g && r > Nat::from(1u8)).then_some((r, t))
  })
}

/// `t * exp` with the integer distributed over a sum, the way wolframscript
/// writes a split exponent: 2*(1 + x) → 2 + 2*x.
fn scale_exponent(t: u32, exp: &Expr) -> Result<Expr, InterpreterError> {
  let t = Expr::Integer(t as i128);
  match exp {
    Expr::FunctionCall { name, args } if name == "Plus" => {
      let terms = args
        .iter()
        .map(|a| times_ast(&[t.clone(), a.clone()]))
        .collect::<Result<Vec<_>, _>>()?;
      plus_ast(&terms)
    }
    _ => times_ast(&[t, exp.clone()]),
  }
}

/// Absorb the rational coefficient `num/den` into `g^exp` (`g >= 2`, `exp`
/// not a real number), wolframscript's canonical form for `c*g^exp`:
///
/// 1. Whole powers of `g` move into the exponent: 12*2^x → 3*2^(2 + x),
///    2^x/8 → 2^(-3 + x).
/// 2. If what is left still shares a prime with `g`, the part of `g` it
///    shares nothing with splits off unchanged, and the rest is absorbed on
///    its own: 2*30^x → 2^(1 + x)*15^x, 4*12^x → 3^x*4^(1 + x).
/// 3. Otherwise a perfect power is rewritten over its root:
///    2*4^x → 2^(1 + 2*x), 6*36^x → 6^(1 + 2*x).
/// 4. Otherwise `g` splits into its prime-power parts:
///    6*72^x → 2^(1 + 3*x)*3^(1 + 2*x).
///
/// The resulting `(base, exponent)` pairs are appended to `out`.
fn absorb_coefficient_into_power(
  g: Nat,
  exp: Expr,
  num: &mut Nat,
  den: &mut Nat,
  out: &mut Vec<(Nat, Expr)>,
) -> Result<(), InterpreterError> {
  let mut k: i128 = 0;
  while divides_big(&g, num) {
    *num /= &g;
    k += 1;
  }
  if k == 0 {
    while divides_big(&g, den) {
      *den /= &g;
      k -= 1;
    }
  }
  let exp = if k == 0 {
    exp
  } else {
    plus_ast(&[Expr::Integer(k), exp])?
  };
  if is_one_big(&gcd_big(&g, num)) && is_one_big(&gcd_big(&g, den)) {
    out.push((g, exp));
    return Ok(());
  }
  let shared = shared_prime_part(&g, num, den);
  if shared < g {
    out.push((&g / &shared, exp.clone()));
    return absorb_coefficient_into_power(shared, exp, num, den, out);
  }
  if let Some((root, t)) = perfect_power_root(&g) {
    let exp = scale_exponent(t, &exp)?;
    return absorb_coefficient_into_power(root, exp, num, den, out);
  }
  let factors =
    crate::functions::math_ast::number_theory::factor_integer_ast(&[
      biguint_expr(&g, false),
    ])?;
  let Expr::List(pairs) = &factors else {
    out.push((g, exp));
    return Ok(());
  };
  for pair in pairs {
    if let Expr::List(pe) = pair
      && let [p, Expr::Integer(e)] = &pe[..]
      && let Some(p) = crate::functions::math_ast::expr_to_bigint(p)
      && let Some(p) = p.to_biguint()
    {
      absorb_coefficient_into_power(
        p.pow(*e as u32),
        exp.clone(),
        num,
        den,
        out,
      )?;
    }
  }
  Ok(())
}

pub fn times_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  crate::evaluator::check_limits()?;
  // Two machine-complex numbers (the elements of a complex matrix product)
  // multiply directly.
  if let [l, r] = args
    && let Some(product) =
      super::fast_machine_complex_binop(BinaryOperator::Times, l, r)
  {
    return Ok(product);
  }
  if let Some(image) = image_arithmetic(args, |a, b| a * b) {
    return Ok(image);
  }
  if let Some(indeterminate) = zero_times_infinity(args) {
    return Ok(indeterminate);
  }
  if let Some(split) = split_gaussian_powers(args)? {
    return times_ast(&split);
  }
  if let Some(product) = fold_complex_coefficient(args)? {
    return Ok(product);
  }
  if let Some(product) =
    super::canonical_polynomial::canonical_monomial_product(args)
  {
    return Ok(product);
  }
  let mut product = times_ast_inner(args)?;
  if let Some(merged) = merge_into_nonreal_radical(&product)? {
    product = merged;
  }
  // Finite machine reals whose product overflows the machine range promote
  // to an arbitrary-precision number (`1.*^200 * 1.*^200` is `1.*^400`)
  // rather than becoming `Infinity`.
  if matches!(product, Expr::Real(r) if r.is_infinite())
    && args.iter().all(|a| match a {
      Expr::Real(r) => r.is_finite(),
      other => expr_to_coeff(other).is_some(),
    })
  {
    // The product of machine numbers is good to the machine mantissa,
    // whatever its size (`Precision[1.*^200 * 1.*^200]` is
    // `15.954589770191005`).
    let promoted: Vec<Expr> = args
      .iter()
      .map(|a| match a {
        // The binary value itself, not its shortest decimal digits.
        Expr::Real(r) => {
          let decimals = if r.abs() >= 2f64.powi(53) { 0 } else { 1074 };
          let digits = format!("{r:.decimals$}");
          let digits = match digits.split_once('.') {
            Some(_) => digits.trim_end_matches('0').to_string(),
            None => digits + ".",
          };
          Expr::BigFloat(digits, MACHINE_PRECISION_DIGITS)
        }
        other => other.clone(),
      })
      .collect();
    return bigfloat_times(&promoted).map(with_machine_overflow_precision);
  }
  if let Expr::Real(r) = product
    && r.abs() < f64::MIN_POSITIVE
  {
    warn_machine_product_underflow(args);
  }
  Ok(flip_unit_negative_rational_product(product))
}

/// `General::munfl` for a product of nonzero machine numbers that falls
/// below `$MinMachineNumber` (`1.*^-200 * 1.*^-200` is `0.`). The product is
/// folded from the left, and the message names the two factors whose
/// product first left the normalized range, as in wolframscript:
/// `2 * 1.*^-300 * 1.*^-30` reports `2.*^-300*1.*^-30`.
fn warn_machine_product_underflow(args: &[Expr]) {
  if !args.iter().any(|a| matches!(a, Expr::Real(_))) {
    return;
  }
  // Only the numeric factors multiply out (`1.*^-300*1.*^-30 x` is `0.`).
  let values: Vec<f64> = args
    .iter()
    .filter_map(|a| match a {
      Expr::Real(r) => Some(*r),
      other => expr_to_coeff(other).and_then(|_| try_eval_to_f64(other)),
    })
    .collect();
  if values.len() < 2 || values.iter().any(|v| *v == 0.0 || !v.is_finite()) {
    return;
  }
  let mut acc = values[0];
  for &v in &values[1..] {
    let next = acc * v;
    if next.abs() < f64::MIN_POSITIVE {
      super::trigonometric::emit_machine_underflow(&Expr::FunctionCall {
        name: "Times".to_string(),
        args: vec![Expr::Real(acc), Expr::Real(v)].into(),
      });
      return;
    }
    acc = next;
  }
}

/// A complex number among other numeric factors of a symbolic product folds
/// with them into one coefficient, as in wolframscript: `2 (1 + I) x` is
/// `(2 + 2 I) x` and `(1 - I)/(2 Sqrt[2])` is `(1/2 - I/2)/Sqrt[2]`.
fn fold_complex_coefficient(
  args: &[Expr],
) -> Result<Option<Expr>, InterpreterError> {
  let is_nonreal_complex = |e: &Expr| {
    crate::functions::predicate_ast::is_complex_number(e)
      && !matches!(e, Expr::Integer(_) | Expr::BigInteger(_) | Expr::Real(_))
      && !matches!(e, Expr::FunctionCall { name, .. } if name == "Rational")
  };
  let is_number = |e: &Expr| {
    matches!(e, Expr::Integer(_) | Expr::BigInteger(_) | Expr::Real(_))
      || matches!(e, Expr::FunctionCall { name, args } if name == "Rational" && args.len() == 2)
      || is_nonreal_complex(e)
  };
  let mut factors: Vec<&Expr> = Vec::with_capacity(args.len());
  for a in args {
    match a {
      Expr::FunctionCall { name, args: inner } if name == "Times" => {
        factors.extend(inner.iter());
      }
      other => factors.push(other),
    }
  }
  // Beside a machine real, an exact numeric factor with a complex value
  // (`Log[1 + I]`, `E^I`) is a number too: `2.5 x Log[1 + I]` is
  // `(0.866… + 1.963… I) x`.
  let machine = factors.iter().any(|f| matches!(f, Expr::Real(_)))
    && !factors.iter().any(|f| matches!(f, Expr::BigFloat(..)));
  let complex_valued = |e: &Expr| {
    machine
      && super::numeric_utils::real_constant_f64(e).is_none()
      && crate::functions::predicate_ast::is_numeric_q(e)
      && crate::evaluator::evaluate_function_call_ast(
        "N",
        std::slice::from_ref(e),
      )
      .ok()
      .and_then(|n| try_extract_complex_float(&n))
      .is_some_and(|(_, im)| im != 0.0)
  };
  let is_nonreal_complex =
    |e: &Expr| is_nonreal_complex(e) || complex_valued(e);
  // (So is an exact real one beside an inexact complex number.)
  let inexact_complex = factors.iter().any(|f| is_inexact_complex(f));
  let is_number = |e: &Expr| {
    is_number(e)
      || complex_valued(e)
      || (inexact_complex && crate::functions::predicate_ast::is_numeric_q(e))
  };
  let numbers: Vec<Expr> = factors
    .iter()
    .filter(|f| is_number(f))
    .map(|f| (*f).clone())
    .collect();
  if numbers.len() < 2
    || numbers.len() == factors.len()
    || !numbers.iter().any(is_nonreal_complex)
  {
    return Ok(None);
  }
  let coefficient = times_ast(&numbers)?;
  // Only a product that came out one number replaces its factors (`2 I`
  // with the symbol `I` stays a product).
  if matches!(&coefficient, Expr::FunctionCall { name, .. } if name == "Times")
    || matches!(
      &coefficient,
      Expr::BinaryOp {
        op: BinaryOperator::Times,
        ..
      }
    )
  {
    return Ok(None);
  }
  let mut rest = vec![coefficient];
  rest.extend(factors.into_iter().filter(|f| !is_number(f)).cloned());
  times_ast(&rest).map(Some)
}

/// The symbolic factors of an infinity that has taken up a number: each
/// stands for its direction, so `Pi x^2 Infinity` is `Infinity Sign[x]^2`.
/// Where only the sign of a factor is left, the factor stands for it.
fn signs_of_factors(factors: Vec<Expr>) -> Result<Vec<Expr>, InterpreterError> {
  factors
    .into_iter()
    .map(|factor| {
      let sign = sign_ast(std::slice::from_ref(&factor))?;
      Ok(match &sign {
        Expr::FunctionCall { name, args } if name == "Sign" => args[0].clone(),
        _ => sign,
      })
    })
    .collect()
}

/// A zero (exact or machine) times an infinity is Indeterminate, reported
/// as wolframscript writes the product: the zero, the other factors in
/// canonical order, then the infinity.
fn zero_times_infinity(args: &[Expr]) -> Option<Expr> {
  let mut factors: Vec<&Expr> = Vec::with_capacity(args.len());
  for a in args {
    match a {
      Expr::FunctionCall { name, args: inner } if name == "Times" => {
        factors.extend(inner.iter());
      }
      other => factors.push(other),
    }
  }
  let is_zero = |e: &Expr| {
    matches!(e, Expr::Integer(0))
      || matches!(e, Expr::Real(r) if *r == 0.0)
      || is_machine_complex_zero(e)
  };
  let zero = factors.iter().position(|e| is_zero(e))?;
  let infinity = factors.iter().position(|e| is_infinity_like(e))?;
  let mut others: Vec<&Expr> = factors
    .iter()
    .enumerate()
    .filter(|(i, _)| *i != zero && *i != infinity)
    .map(|(_, e)| *e)
    .collect();
  crate::functions::list_helpers_ast::stable_sort_by(&mut others, |a, b| {
    crate::functions::list_helpers_ast::sorting::canonical_cmp(a, b)
  });
  let infinity_text = match factors[infinity] {
    Expr::Identifier(name) => name.clone(),
    Expr::FunctionCall { args: dir, .. } if dir.len() == 1 => match &dir[0] {
      Expr::Integer(1) => "Infinity".to_string(),
      Expr::Integer(-1) => "(-Infinity)".to_string(),
      d @ Expr::Identifier(_) => {
        format!("({} Infinity)", crate::syntax::expr_to_output(d))
      }
      d => format!("(({}) Infinity)", crate::syntax::expr_to_output(d)),
    },
    Expr::UnaryOp { .. } => "(-Infinity)".to_string(),
    other => crate::syntax::expr_to_output(other),
  };
  let mut words = vec![if is_machine_complex_zero(factors[zero]) {
    format!("({MACHINE_COMPLEX_ZERO})")
  } else {
    crate::syntax::expr_to_output(factors[zero])
  }];
  words.extend(others.iter().map(|e| crate::syntax::expr_to_output(e)));
  words.push(infinity_text);
  crate::emit_message(&format!(
    "Infinity::indet: Indeterminate expression {} encountered.",
    words.join(" ")
  ));
  Some(id_expr("Indeterminate"))
}

thread_local! {
  /// Set while a product with a merged radical is put together.
  static NONREAL_RADICAL_MERGE: std::cell::Cell<bool> =
    const { std::cell::Cell::new(false) };
}

/// The positive factors of a product under the exponent `r` or `-r` join the
/// first number under `r` that is not real, for a fraction `r`:
/// `Sqrt[2] Sqrt[1 + I]` is `Sqrt[2 + 2 I]`, `Sqrt[Pi]/Sqrt[1 + I Sqrt[3]]` is
/// `1/Sqrt[(1 + I Sqrt[3])/Pi]`. `None` when there is nothing to join.
fn merge_into_nonreal_radical(
  product: &Expr,
) -> Result<Option<Expr>, InterpreterError> {
  use crate::functions::math_ast::{
    build_complex_expr, expr_to_rational, try_extract_complex_exact,
    try_extract_complex_float,
  };
  use crate::functions::predicate_ast::is_numeric_q;
  let may_be_nonreal = |e: &Expr| {
    let (base, exponent) = extract_base_exponent_ref(e);
    rational_parts(&exponent).is_some_and(|(_, q)| q > 1)
      && matches!(base.as_ref(), Expr::FunctionCall { name, .. }
        if matches!(name.as_str(), "Plus" | "Times" | "Complex"))
  };
  let candidate = match product {
    Expr::FunctionCall { name, args } if name == "Times" => {
      args.iter().any(may_be_nonreal)
    }
    Expr::BinaryOp {
      op: BinaryOperator::Times | BinaryOperator::Divide,
      ..
    } => true,
    _ => false,
  };
  if !candidate || NONREAL_RADICAL_MERGE.with(std::cell::Cell::get) {
    return Ok(None);
  }
  let factors = product_factors_of(product);
  if factors.len() < 2 || !factors.iter().any(may_be_nonreal) {
    return Ok(None);
  }
  let nonreal = |e: &Expr| {
    (matches!(e, Expr::FunctionCall { name, .. } if name == "Plus")
      || try_extract_complex_exact(e).is_some_and(|(_, (im, _))| im != 0))
      && is_numeric_q(e)
      && !crate::syntax::contains_inexact(e)
      && try_extract_complex_float(e).is_some_and(|(_, im)| im.abs() > 1e-12)
  };
  let positive = |e: &Expr| {
    is_pos_numeric(e)
      || is_numeric_q(e)
        && !crate::syntax::contains_inexact(e)
        && try_eval_to_f64(e).is_some_and(|v| v > 0.0)
  };
  // The nonreal factor of the radicand, and its positive ones.
  let mut found = None;
  for (i, factor) in factors.iter().enumerate() {
    if !may_be_nonreal(factor) {
      continue;
    }
    let (base, exponent) = extract_base_exponent_ref(factor);
    let parts = product_factors_of(&base);
    let (mut numbers, rest): (Vec<Expr>, Vec<Expr>) =
      parts.into_iter().partition(|p| nonreal(p));
    if numbers.len() == 1 && rest.iter().all(positive) {
      found = Some((i, numbers.remove(0), rest, exponent.into_owned()));
      break;
    }
  }
  let Some((place, number, mut radicand, r)) = found else {
    return Ok(None);
  };
  let Some((p, q)) = rational_parts(&r) else {
    return Ok(None);
  };
  let mut others: Vec<Expr> = Vec::new();
  let already = radicand.len();
  for (i, factor) in factors.iter().enumerate() {
    if i == place {
      continue;
    }
    let (base, exponent) = extract_base_exponent_ref(factor);
    match rational_parts(&exponent) {
      Some((n, d)) if d == q && n.abs() == p.abs() && positive(&base) => {
        for part in product_factors_of(&base) {
          radicand.push(if n == p {
            part
          } else {
            power_two(&part, &Expr::Integer(-1))?
          });
        }
      }
      _ => others.push(factor.clone()),
    }
  }
  if radicand.len() == already {
    return Ok(None);
  }
  // What a rational `c` leaves outside of `c^r`, and what stays under `r`.
  let split =
    |power: &Expr| -> Result<(Vec<Expr>, Option<Expr>), InterpreterError> {
      let mut outside = Vec::new();
      let mut inside = None;
      for factor in product_factors_of(power) {
        let (base, exponent) = extract_base_exponent_ref(&factor);
        match rational_parts(&exponent) {
          Some((n, d)) if d == q && n.abs() == p.abs() && inside.is_none() => {
            inside = Some(if n == p {
              base.into_owned()
            } else {
              power_two(&base, &Expr::Integer(-1))?
            });
          }
          _ => outside.push(factor.clone()),
        }
      }
      Ok((outside, inside))
    };
  let was = NONREAL_RADICAL_MERGE.with(|m| m.replace(true));
  let merged = (|| {
    let (rational, constants): (Vec<Expr>, Vec<Expr>) = radicand
      .into_iter()
      .partition(|e| expr_to_rational(e).is_some());
    let content = times_ast(&rational)?;
    let (outside, inside) = if let Some(((a, b), (c, d))) =
      try_extract_complex_exact(&number)
      && let Some((n, m)) = expr_to_rational(&content)
    {
      let number = build_complex_expr(a * n, b * m, c * n, d * m);
      split(&power_two(&number, &r)?)?
    } else {
      let (outside, inside) = split(&power_two(&content, &r)?)?;
      let inside = match inside {
        Some(c) => times_ast(&[c, number.clone()])?,
        None => number.clone(),
      };
      (outside, Some(inside))
    };
    let Some(inside) = inside else {
      return Ok(None);
    };
    let mut under = vec![inside];
    under.extend(constants);
    others.extend(outside);
    others.push(crate::helpers::unevaluated(
      "Power",
      &[times_ast(&under)?, r.clone()],
    ));
    times_ast(&others).map(Some)
  })();
  NONREAL_RADICAL_MERGE.with(|m| m.set(was));
  merged
}

fn times_ast_inner(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.is_empty() {
    return Ok(Expr::Integer(1));
  }

  // Threaded[...] broadcasting takes precedence over ordinary list threading.
  if let Some(result) = try_threaded_op(args, ThreadedOp::Times) {
    return result;
  }

  // Times is Flat: a factor that is itself a product splices into the outer
  // one. Nested products reach here whenever a factor simplifies into a
  // product of its own, and a `Times[-1/2, Times[I, Sqrt[21]]]` that
  // survived would go on to print (and compare, and sort) as something no
  // canonical product ever is.
  if args.iter().any(|a| {
    matches!(a, Expr::FunctionCall { name, .. } if name == "Times")
      || matches!(
        a,
        Expr::BinaryOp {
          op: BinaryOperator::Times,
          ..
        }
      )
  }) {
    let mut flat: Vec<Expr> = Vec::with_capacity(args.len() + 2);
    fn splice(e: &Expr, out: &mut Vec<Expr>) {
      match e {
        Expr::FunctionCall { name, args } if name == "Times" => {
          for a in args {
            splice(a, out);
          }
        }
        Expr::BinaryOp {
          op: BinaryOperator::Times,
          left,
          right,
        } => {
          splice(left, out);
          splice(right, out);
        }
        other => out.push(other.clone()),
      }
    }
    for a in args {
      splice(a, &mut flat);
    }
    return times_ast(&flat);
  }

  if let Some(product) = super::canonical_polynomial::plain_factor_product(args)
  {
    return Ok(product);
  }
  if let Some(sum) = super::canonical_polynomial::negated_plain_call_sum(args) {
    return Ok(sum);
  }

  // An exact zero times a machine number is the machine zero: `0*1.5` and
  // `Times[0, 2.5, x]` are `0.` (wolframscript 15). Lists (which thread) and
  // infinite / indeterminate factors (where `0*x` is not 0) are left to the
  // general path. Arbitrary-precision factors keep the exact zero, since
  // their product has no machine precision to carry.
  if args.iter().any(|a| matches!(a, Expr::Integer(0)))
    && args.iter().any(|a| {
      matches!(a, Expr::Real(_) | Expr::BigFloat(..))
        || (super::numeric_utils::contains_inexact_real(a)
          && !crate::functions::math_ast::jacobi::contains_machine_real(a)
          && crate::functions::predicate_ast::is_complex_number(a))
    })
    && !args.iter().any(|a| match a {
      Expr::List(_) => true,
      Expr::Identifier(n) => {
        matches!(n.as_str(), "Infinity" | "ComplexInfinity" | "Indeterminate")
      }
      Expr::FunctionCall { name, .. } => {
        matches!(name.as_str(), "DirectedInfinity" | "Indeterminate")
      }
      _ => false,
    })
  {
    return Ok(if args.iter().any(|a| matches!(a, Expr::Real(_))) {
      Expr::Real(0.0)
    } else {
      Expr::Integer(0)
    });
  }

  // Exact numeric product: when every factor is an Integer, BigInteger, or
  // Rational, multiply them with BigInt-aware Coeff arithmetic and return a
  // single reduced number. Without this, a product of rationals whose parts
  // exceed i128 was left as an unreduced Times — both wrong and a formatter
  // panic (denominator_form on a non-Power factor). Mirrors plus_ast.
  if args.iter().all(|a| expr_to_coeff(a).is_some()) {
    let mut prod = Coeff::Exact(1, 1);
    for a in args {
      if let Some(c) = expr_to_coeff(a) {
        prod = prod.mul(&c);
      }
    }
    return Ok(prod.to_expr());
  }

  // Integer-1 factors are the identity: return the remaining factor
  // structurally unchanged. Rebuilding it would re-normalize forms the
  // formatter treats specially (1*Cos[Pi/4] used to print (Sqrt[2])^(-1)
  // instead of 1/Sqrt[2]).
  {
    let non_unit: Vec<&Expr> = args
      .iter()
      .filter(|a| !matches!(a, Expr::Integer(1)))
      .collect();
    if non_unit.len() == 1 && args.len() > 1 {
      return Ok(non_unit[0].clone());
    }
  }

  // SeriesData[var, x0, coeffs, nmin, nmax, denom] times var^k (k integer
  // or rational): shift the series exponent range by k. With k = p/q,
  // pick a common denominator d = lcm(denom, q) and scale all exponents
  // and the coefficient slots accordingly.
  // E.g. `Series[Exp[x], {x, 0, 2}] * x^(1/3)` →
  // `SeriesData[x, 0, {1, 0, 0, 1}, 1, 7, 3]`.
  if args.len() == 2 {
    if let Some(result) = try_series_data_times_var_power(&args[0], &args[1]) {
      return Ok(result);
    }
    if let Some(result) = try_series_data_times_var_power(&args[1], &args[0]) {
      return Ok(result);
    }
  }

  // Combine two-or-more `SeriesData[var, x0, …]` factors sharing the same
  // (var, x0) into a single SeriesData via Cauchy product. Truncates to the
  // tightest achievable order. Runs before the one-SeriesData distribution
  // path below.
  if let Some(result) = try_series_data_times(args)? {
    return Ok(result);
  }

  // Distribute a constant factor into a SeriesData expansion. When `args`
  // contains exactly one `SeriesData[var, x0, {coeffs...}, nmin, nmax, denom]`
  // and all other factors are constant w.r.t. `var`, fold the product of
  // those factors into each coefficient. Matches wolframscript:
  // `Series[f[x],{x,0,2}] * g[w]` →
  // `SeriesData[x, 0, {f[0]*g[w], g[w]*Derivative[1][f][0],
  //                    (g[w]*Derivative[2][f][0])/2}, 0, 3, 1]`.
  if args.len() >= 2 {
    let series_idx = args.iter().position(|a| {
      matches!(
        a,
        Expr::FunctionCall { name, args }
          if name == "SeriesData" && args.len() == 6
      )
    });
    if let Some(idx) = series_idx
      && let Expr::FunctionCall { args: sd_args, .. } = &args[idx]
      && let Expr::Identifier(var_name) = &sd_args[0]
    {
      let other_factors: Vec<&Expr> = args
        .iter()
        .enumerate()
        .filter(|(i, _)| *i != idx)
        .map(|(_, a)| a)
        .collect();
      let all_indep = other_factors
        .iter()
        .all(|f| crate::functions::calculus_ast::is_constant_wrt(f, var_name));
      if all_indep && !other_factors.is_empty() {
        let coeff_list = match &sd_args[2] {
          Expr::List(items) => items.clone(),
          _ => Vec::new().into(),
        };
        if !coeff_list.is_empty() {
          let mut product = other_factors[0].clone();
          for f in &other_factors[1..] {
            product = times_ast(&[product, (*f).clone()])?;
          }
          let new_coeffs: Result<Vec<Expr>, _> = coeff_list
            .iter()
            .map(|c| times_ast(&[product.clone(), c.clone()]))
            .collect();
          let new_coeffs = new_coeffs?;
          let data = vec![
            sd_args[0].clone(),
            sd_args[1].clone(),
            Expr::List(new_coeffs.into()),
            sd_args[3].clone(),
            sd_args[4].clone(),
            sd_args[5].clone(),
          ];
          return Ok(call("SeriesData", data));
        }
      }
    }
  }

  // A time-series operand keeps the series, combining the values.
  if let Some(result) =
    crate::functions::timeseries_ast::try_series_arithmetic("Times", args)
  {
    return Ok(result);
  }

  if let Some(result) =
    crate::functions::linear_algebra_ast::structured_matrix_call("Times", args)
  {
    return result;
  }

  // A SparseArray factor keeps the product sparse.
  if let Some(result) =
    crate::functions::list_helpers_ast::try_sparse_array_arithmetic(
      "Times", args,
    )
  {
    return Ok(result);
  }

  // Handle Quantity arithmetic before anything else
  if let Some(result) = crate::functions::quantity_ast::try_quantity_times(args)
  {
    return result;
  }

  // Handle Interval arithmetic
  if let Some(result) = crate::functions::interval_ast::try_interval_times(args)
  {
    return result;
  }

  // Around (uncertain-value) error propagation.
  if let Some((value, mut others)) =
    crate::functions::music_ast::scaled_music_duration(args)
  {
    let scaled = crate::functions::music_ast::music_duration_from_value(
      crate::evaluator::evaluate_expr_to_expr(&value)?,
    );
    if others.is_empty() {
      return Ok(scaled);
    }
    others.push(scaled);
    return times_ast(&others);
  }
  if let Some(result) = try_around_times(args) {
    return Ok(result);
  }
  if let Some(result) = symbolic_around_times(args) {
    return result;
  }

  // A NESTED exact-times-constant product multiplying a machine Real does
  // not flatten into the outer coefficient pool: wolframscript computes
  // Times[39, Times[-35, Pi], -51.3 + Pi] as ((39 * real) * -35) * N[Pi]
  // — the outer exacts fold with the reals first, each nested product's
  // exact coefficient multiplies next, and the symbolic constants convert
  // last — while the flat Times[39, -35, Pi, -51.3 + Pi] folds
  // (-1365 * real) * N[Pi]. One ulp apart; wolframscript-verified
  // (differential fuzzer, seed 4134943276941009607).
  if let Some(result) = nested_exact_const_machine_times(args) {
    return Ok(result);
  }

  // Flatten nested Times arguments (including BinaryOp forms)
  let mut flat_args: Vec<Expr> = Vec::new();
  fn flatten_times(expr: &Expr, out: &mut Vec<Expr>) {
    match expr {
      Expr::FunctionCall {
        name,
        args: inner_args,
      } if name == "Times" => {
        for a in inner_args {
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
      Expr::BinaryOp {
        op: BinaryOperator::Divide,
        left,
        right,
      } => {
        // a/b → a * b^(-1)
        flatten_times(left, out);
        out.push(pow2(*right.clone(), Expr::Integer(-1)));
      }
      // (`-Infinity` is one factor, the infinity in that direction.)
      Expr::UnaryOp {
        op: UnaryOperator::Minus,
        operand,
      } if !is_neg_infinity(expr) => {
        // -x → (-1) * x
        out.push(Expr::Integer(-1));
        flatten_times(operand, out);
      }
      _ => out.push(expr.clone()),
    }
  }
  for arg in args {
    flatten_times(arg, &mut flat_args);
  }

  // Propagate Indeterminate and ComplexInfinity through multiplication
  for arg in &flat_args {
    if matches!(arg, Expr::Identifier(n) if n == "Indeterminate") {
      return Ok(id_expr("Indeterminate"));
    }
  }
  if flat_args.iter().any(is_undefined) {
    return Ok(id_expr("Undefined"));
  }

  // ComplexInfinity * x = ComplexInfinity (a zero factor is handled first)
  let has_complex_inf = flat_args
    .iter()
    .any(|a| matches!(a, Expr::Identifier(n) if n == "ComplexInfinity"));
  if has_complex_inf {
    return Ok(id_expr("ComplexInfinity"));
  }

  // Times[…, complex_number, Infinity-like, …] → fold the complex factor
  // into the Infinity direction and let `DirectedInfinity[…]` normalize the
  // result. Without this, a complex literal multiplied by `Infinity` stayed
  // as the unevaluated `Times[<complex>, Infinity]` form. wolframscript:
  //   (-1 + 2 I) Infinity  →  DirectedInfinity[(-1 + 2*I)/Sqrt[5]]
  // Triggers for both numeric complex factors (`-1 + 2 I`) and symbolic
  // ones with real-valued components (`-1 + 2 Pi I` → magnitude `Sqrt[1
  // + 4 Pi^2]`). Real-coefficient × Infinity is handled by the existing
  // numeric coefficient path further down.
  // A DirectedInfinity with a general (non-real) direction absorbs the other
  // factors: their product multiplies into the direction, which
  // `DirectedInfinity` then re-normalizes. Two directed infinities multiply
  // their directions the same way (`DirectedInfinity[I]^2` is `-Infinity`).
  // Plain ±Infinity with real factors keeps the dedicated paths below.
  {
    let mut dirs: Vec<Expr> = Vec::new();
    let mut rest: Vec<Expr> = Vec::new();
    let mut complex_inf = false;
    for a in &flat_args {
      match infinity_direction(a) {
        Some(Some(d)) => dirs.push(d),
        Some(None) => complex_inf = true,
        None => rest.push(a.clone()),
      }
    }
    let general = dirs.len() > 1
      || dirs.iter().any(
        |d| !matches!(try_eval_to_f64(d), Some(v) if v == 1.0 || v == -1.0),
      );
    // (Only checked with an infinity present, so that no factor is
    // evaluated numerically for nothing.)
    let rest_is_nonzero_numeric = || {
      rest.iter().all(|r| {
        matches!(try_extract_complex_float(r), Some((re, im)) if re != 0.0 || im != 0.0)
      })
    };
    if !complex_inf
      && !dirs.is_empty()
      && (general
        || rest.iter().any(|r| {
          matches!(try_extract_complex_float(r), Some((_, im)) if im != 0.0)
        }))
      && (dirs.len() > 1 || !rest.is_empty())
      && rest_is_nonzero_numeric()
    {
      let mut factors = dirs;
      factors.extend(rest);
      let combined = times_ast(&factors)?;
      return crate::evaluator::evaluate_function_call_ast(
        "DirectedInfinity",
        &[combined],
      );
    }
    // Next to symbolic factors, only the numbers turn the infinity:
    // `I Pi x Infinity` is `x DirectedInfinity[I]`.
    let is_nonzero_numeric = |r: &Expr| matches!(try_extract_complex_float(r), Some((re, im)) if re != 0.0 || im != 0.0);
    if !complex_inf
      && !dirs.is_empty()
      && (general
        || rest.iter().any(|r| {
          matches!(try_extract_complex_float(r), Some((_, im)) if im != 0.0)
        }))
    {
      let (mut numbers, symbolic): (Vec<Expr>, Vec<Expr>) =
        rest.into_iter().partition(is_nonzero_numeric);
      numbers.append(&mut dirs);
      if numbers.len() > 1 && !symbolic.is_empty() {
        let mut factors = signs_of_factors(symbolic)?;
        factors.push(crate::evaluator::evaluate_function_call_ast(
          "DirectedInfinity",
          &[times_ast(&numbers)?],
        )?);
        return times_ast(&factors);
      }
    }
  }

  let complex_idx = flat_args.iter().position(|a| {
    if let Some(((_re_n, _re_d), (im_n, _im_d))) = try_extract_complex_exact(a)
    {
      return im_n != 0;
    }
    // Symbolic complex: `Plus[real, Times[real, I]]` or similar.
    if let Some((_re, im)) =
      crate::evaluator::dispatch::complex_and_special::split_real_imag_symbolic(
        a,
      )
      && !matches!(im, Expr::Integer(0))
    {
      return true;
    }
    false
  });
  let inf_idx = flat_args.iter().position(|a| {
    matches!(a, Expr::Identifier(n) if n == "Infinity")
      || matches!(a, Expr::UnaryOp {
          op: UnaryOperator::Minus,
          operand,
        } if matches!(operand.as_ref(), Expr::Identifier(n) if n == "Infinity"))
      || matches!(a, Expr::FunctionCall { name, args } if name == "DirectedInfinity" && args.len() == 1)
  });
  if let (Some(ci), Some(ii)) = (complex_idx, inf_idx)
    && ci != ii
  {
    let direction: Expr = match &flat_args[ii] {
      Expr::Identifier(_) => Expr::Integer(1),
      Expr::UnaryOp { .. } => Expr::Integer(-1),
      Expr::FunctionCall { args, .. } => args[0].clone(),
      _ => unreachable!(),
    };
    let complex_factor = flat_args[ci].clone();
    let combined = times_ast(&[complex_factor, direction])?;
    let new_inf = crate::evaluator::evaluate_function_call_ast(
      "DirectedInfinity",
      &[combined],
    )?;
    let mut rest: Vec<Expr> = flat_args
      .iter()
      .enumerate()
      .filter(|(i, _)| *i != ci && *i != ii)
      .map(|(_, a)| a.clone())
      .collect();
    rest.push(new_inf);
    return times_ast(&rest);
  }

  // Real-signed scalar × (±Infinity) collapses to ±Infinity. wolframscript:
  //   2.5 Infinity → Infinity,  Pi Infinity → Infinity,  Sqrt[2] Infinity →
  //   Infinity,  -2.5 Infinity → -Infinity. Only fires when every non-Infinity
  //   factor has a known real sign (numeric, positive named constants, and
  //   their products / negations), so symbolic factors like `x Infinity` are
  //   left untouched. Integer/rational coefficients already collapsed above;
  //   this extends the same rule to reals and positive constants.
  {
    // Known real sign of a factor: Some(1) positive, Some(-1) negative,
    // None when the sign can't be determined (symbolic).
    fn real_factor_sign(e: &Expr) -> Option<i8> {
      if is_strictly_positive_real(e) {
        return Some(1);
      }
      match e {
        Expr::Integer(n) if *n < 0 => Some(-1),
        Expr::Real(f) if *f < 0.0 => Some(-1),
        Expr::BigInteger(n) => {
          use num_traits::Signed;
          if n.is_negative() { Some(-1) } else { None }
        }
        Expr::FunctionCall { name, args }
          if name == "Rational" && args.len() == 2 =>
        {
          match (&args[0], &args[1]) {
            (Expr::Integer(n), Expr::Integer(d)) if (*n < 0) ^ (*d < 0) => {
              Some(-1)
            }
            _ => None,
          }
        }
        Expr::UnaryOp {
          op: UnaryOperator::Minus,
          operand,
        } => real_factor_sign(operand).map(|s| -s),
        Expr::FunctionCall { name, args } if name == "Times" => {
          let mut sign = 1i8;
          for a in args {
            sign *= real_factor_sign(a)?;
          }
          Some(sign)
        }
        Expr::BinaryOp {
          op: BinaryOperator::Times,
          left,
          right,
        } => Some(real_factor_sign(left)? * real_factor_sign(right)?),
        // Any other exact real number (`Cot[2]`, `1 - Sqrt[2]`) has the sign
        // of its value, as long as that is clear of rounding.
        _ if crate::functions::predicate_ast::is_numeric_q(e) => {
          match try_extract_complex_float(e) {
            Some((re, 0.0)) if re > 1e-9 => Some(1),
            Some((re, 0.0)) if re < -1e-9 => Some(-1),
            _ => None,
          }
        }
        _ => None,
      }
    }
    let is_plain_infinity = |a: &Expr| -> Option<i8> {
      match a {
        Expr::Identifier(n) if n == "Infinity" => Some(1),
        Expr::UnaryOp {
          op: UnaryOperator::Minus,
          operand,
        } if matches!(operand.as_ref(), Expr::Identifier(n) if n == "Infinity") => {
          Some(-1)
        }
        _ => None,
      }
    };
    let inf_positions: Vec<(usize, i8)> = flat_args
      .iter()
      .enumerate()
      .filter_map(|(i, a)| is_plain_infinity(a).map(|s| (i, s)))
      .collect();
    if inf_positions.len() == 1 {
      let (ii, inf_sign) = inf_positions[0];
      let others: Vec<&Expr> = flat_args
        .iter()
        .enumerate()
        .filter(|(i, _)| *i != ii)
        .map(|(_, a)| a)
        .collect();
      if !others.is_empty()
        && let Some(mut sign) = others
          .iter()
          .try_fold(inf_sign, |acc, a| real_factor_sign(a).map(|s| acc * s))
      {
        if sign == 0 {
          sign = 1; // defensive; real_factor_sign never yields 0
        }
        let inf = id_expr("Infinity");
        return Ok(if sign > 0 { inf } else { neg1(inf) });
      }
      // With symbolic factors too, the factors of known sign still only
      // give the infinity its direction: `2 x Infinity` is `x Infinity`,
      // `-2 x Infinity` is `x (-Infinity)`.
      let (known, symbolic): (Vec<&Expr>, Vec<&Expr>) =
        others.iter().partition(|a| real_factor_sign(a).is_some());
      // (Numbers that multiply to 1 are gone before they meet it.)
      let unit = !known.is_empty()
        && matches!(
          times_ast(&known.iter().map(|a| (*a).clone()).collect::<Vec<_>>())?,
          Expr::Integer(1)
        );
      if unit && !symbolic.is_empty() {
        let mut rest: Vec<Expr> = symbolic.into_iter().cloned().collect();
        rest.push(flat_args[ii].clone());
        return times_ast(&rest);
      }
      if !known.is_empty() && !symbolic.is_empty() {
        let sign = known
          .iter()
          .fold(inf_sign, |acc, a| acc * real_factor_sign(a).unwrap_or(1));
        let inf = id_expr("Infinity");
        let mut rest =
          signs_of_factors(symbolic.into_iter().cloned().collect())?;
        rest.push(if sign > 0 { inf } else { neg1(inf) });
        return times_ast(&rest);
      }
    }
  }

  // Underflow[] / Overflow[] absorb non-zero numeric factors (Wolfram
  // keeps them symbolic when multiplied by symbols). 0 * Underflow[] = 0.
  let is_underflow = |a: &Expr| matches!(a, Expr::FunctionCall { name, args } if name == "Underflow" && args.is_empty());
  let is_overflow = |a: &Expr| matches!(a, Expr::FunctionCall { name, args } if name == "Overflow" && args.is_empty());
  if flat_args.iter().any(|a| is_underflow(a) || is_overflow(a)) {
    let has_zero = flat_args.iter().any(|a| matches!(a, Expr::Integer(0)));
    if has_zero {
      return Ok(Expr::Integer(0));
    }
    let all_numeric_or_flag = flat_args.iter().all(|a| {
      is_underflow(a)
        || is_overflow(a)
        || matches!(
          a,
          Expr::Integer(_)
            | Expr::Real(_)
            | Expr::BigInteger(_)
            | Expr::BigFloat(_, _)
        )
        || matches!(a, Expr::FunctionCall { name, args: ra }
          if name == "Rational" && ra.len() == 2)
    });
    if all_numeric_or_flag {
      // A number too large times one too small could be anything.
      if flat_args.iter().any(&is_overflow)
        && flat_args.iter().any(&is_underflow)
      {
        return Ok(id_expr("Indeterminate"));
      }
      let tag = if flat_args.iter().any(&is_overflow) {
        "Overflow"
      } else {
        "Underflow"
      };
      return Ok(call0(tag));
    }
  }

  // ProductLog identity: W(z) · E^W(z) ≡ z. When `Times[…]` contains
  // matching `ProductLog[z]` and `Power[E, ProductLog[z]]` factors (for
  // identical `z`), drop both and substitute `z` in their place. The
  // pair check tolerates the optional 2-arg form `ProductLog[k, z]` too,
  // matching wolframscript's reduction.
  {
    fn extract_product_log(e: &Expr) -> Option<Expr> {
      if let Expr::FunctionCall { name, args } = e
        && name == "ProductLog"
      {
        match args.len() {
          1 => return Some(args[0].clone()),
          2 => return Some(args[1].clone()),
          _ => {}
        }
      }
      None
    }
    fn extract_e_to_product_log(e: &Expr) -> Option<Expr> {
      let exp_arg = match e {
        Expr::FunctionCall { name, args }
          if name == "Power"
            && args.len() == 2
            && (matches!(args[0], Expr::Identifier(ref s) if s == "E")
              || matches!(args[0], Expr::Constant(ref s) if s == "E")) =>
        {
          &args[1]
        }
        Expr::BinaryOp {
          op: BinaryOperator::Power,
          left,
          right,
        } if matches!(left.as_ref(), Expr::Identifier(s) if s == "E")
          || matches!(left.as_ref(), Expr::Constant(s) if s == "E") =>
        {
          right.as_ref()
        }
        _ => return None,
      };
      extract_product_log(exp_arg)
    }
    if flat_args.len() >= 2 {
      let pl_z: Vec<(usize, Expr)> = flat_args
        .iter()
        .enumerate()
        .filter_map(|(i, e)| extract_product_log(e).map(|z| (i, z)))
        .collect();
      let exp_pl_z: Vec<(usize, Expr)> = flat_args
        .iter()
        .enumerate()
        .filter_map(|(i, e)| extract_e_to_product_log(e).map(|z| (i, z)))
        .collect();
      let mut consumed: std::collections::HashSet<usize> =
        std::collections::HashSet::new();
      let mut replacements: Vec<Expr> = Vec::new();
      for (pi, pz) in &pl_z {
        if consumed.contains(pi) {
          continue;
        }
        for (ei, ez) in &exp_pl_z {
          if pi == ei || consumed.contains(ei) {
            continue;
          }
          if expr_to_string(pz) == expr_to_string(ez) {
            consumed.insert(*pi);
            consumed.insert(*ei);
            replacements.push(pz.clone());
            break;
          }
        }
      }
      if !consumed.is_empty() {
        let mut new_args: Vec<Expr> = flat_args
          .iter()
          .enumerate()
          .filter(|(i, _)| !consumed.contains(i))
          .map(|(_, e)| e.clone())
          .collect();
        new_args.extend(replacements);
        if new_args.len() == flat_args.len() {
          // No-op (shouldn't happen), fall through
        } else {
          return times_ast(&new_args);
        }
      }
    }
  }

  let args = &flat_args;

  // An exact numeric factor that is not real though it shows no imaginary
  // unit (`(-1)^(1/3)`, `Erf[I]`) is numericized beside inexact numbers:
  // beside a machine real to a machine number (`2. Erf[I]` is
  // `0. + 3.3008…*I`), beside arbitrary-precision numbers to well beyond
  // their precision, which makes the product one complex number:
  // `ArcSin[2] 1.`20` is `1.5707…`20 - 1.3169…`20 I`.
  let machine = args.iter().any(|a| matches!(a, Expr::Real(_)));
  let least_precision = args
    .iter()
    .filter_map(|a| match a {
      Expr::BigFloat(_, p) => Some(*p),
      _ => None,
    })
    .reduce(f64::min);
  if args.len() >= 2
    && (machine
      || (least_precision.is_some()
        && !args
          .iter()
          .any(crate::functions::math_ast::jacobi::contains_machine_real)))
  {
    let hidden_complex = |a: &Expr| {
      !super::numeric_utils::contains_inexact_real(a)
        && !matches!(a, Expr::Integer(_) | Expr::BigInteger(_))
        && !crate::functions::list_helpers_ast::sorting::mentions_imaginary_unit(
          a,
        )
        && crate::functions::predicate_ast::is_numeric_q(a)
        && !try_eval_to_f64(a).is_some_and(f64::is_finite)
    };
    if args.iter().any(hidden_complex) {
      let mut numeric = Vec::with_capacity(args.len());
      for a in args {
        numeric.push(if hidden_complex(a) {
          let mut n_args = vec![a.clone()];
          if let (false, Some(precision)) = (machine, least_precision) {
            n_args.push(Expr::Real(2.0 * precision + 10.0));
          }
          crate::evaluator::evaluate_function_call_ast("N", &n_args)?
        } else {
          a.clone()
        });
      }
      // (A call that gives no number, `Sin[1, 2]`, stays exact.)
      let same_call = |a: &Expr, b: &Expr| {
        matches!((a, b),
          (Expr::FunctionCall { name: f, .. }, Expr::FunctionCall { name: g, .. })
            if f == g && !matches!(f.as_str(), "Plus" | "Times" | "Power"))
      };
      let unknown = args
        .iter()
        .zip(&numeric)
        .any(|(a, n)| hidden_complex(a) && same_call(a, n));
      if !unknown && numeric.iter().all(|a| !hidden_complex(a)) {
        return crate::evaluator::evaluate_expr_to_expr(&Expr::FunctionCall {
          name: "Times".to_string(),
          args: numeric.into(),
        });
      }
    }
  }

  // A product of arbitrary-precision complex numbers (and other numeric
  // factors) is one such number: `(1.`30 + 2.`30 I) (2.1`30 + 0.3`30 I)`.
  // The canonical `im*I` monomial itself is left alone.
  let canonical_imaginary = args.len() == 2
    && args.iter().any(|a| matches!(a, Expr::BigFloat(_, _)))
    && args
      .iter()
      .any(|a| matches!(a, Expr::Identifier(n) if n == "I"));
  if args.len() >= 2
    && !canonical_imaginary
    && let Some(value) =
      super::numerical::fold_complex_bigfloat(&Expr::FunctionCall {
        name: "Times".to_string(),
        args: args.clone().into(),
      })
  {
    return Ok(value);
  }

  // Try complex multiplication: if all args can be extracted as exact complex
  // numbers (and at least one has nonzero imaginary part), multiply them.
  if args.len() >= 2 {
    let complex_parts: Vec<_> =
      args.iter().map(try_extract_complex_exact).collect();
    if complex_parts.iter().all(std::option::Option::is_some) {
      let has_imaginary = complex_parts.iter().any(|c| {
        if let Some((_, (im, _))) = c {
          *im != 0
        } else {
          false
        }
      });
      if has_imaginary {
        // Multiply all complex parts
        let mut re_n: i128 = complex_parts[0].unwrap().0.0;
        let mut re_d: i128 = complex_parts[0].unwrap().0.1;
        let mut im_n: i128 = complex_parts[0].unwrap().1.0;
        let mut im_d: i128 = complex_parts[0].unwrap().1.1;
        let mut ok = true;
        for cp in &complex_parts[1..] {
          let ((cn, cd), (dn, dd)) = cp.unwrap();
          // (re + im*i) * (cn/cd + dn/dd*i)
          let new_re = (|| {
            let a = re_n.checked_mul(cn)?.checked_mul(im_d)?.checked_mul(dd)?;
            let b = im_n.checked_mul(dn)?.checked_mul(re_d)?.checked_mul(cd)?;
            let num = a.checked_sub(b)?;
            let den =
              re_d.checked_mul(cd)?.checked_mul(im_d)?.checked_mul(dd)?;
            Some((num, den))
          })();
          let new_im = (|| {
            let a = re_n.checked_mul(dn)?.checked_mul(im_d)?.checked_mul(cd)?;
            let b = im_n.checked_mul(cn)?.checked_mul(re_d)?.checked_mul(dd)?;
            let num = a.checked_add(b)?;
            let den =
              re_d.checked_mul(dd)?.checked_mul(im_d)?.checked_mul(cd)?;
            Some((num, den))
          })();
          if let (Some((rn, rd)), Some((in_, id))) = (new_re, new_im) {
            re_n = rn;
            re_d = rd;
            im_n = in_;
            im_d = id;
          } else {
            ok = false;
            break;
          }
        }
        if ok {
          return Ok(complex_rational_to_expr(re_n, re_d, im_n, im_d));
        }
      }
    }
  }

  // The same product once a part passes i128 (a factor with BigInteger
  // parts, or an overflowing product of small ones).
  if args.len() >= 2 {
    let big_parts: Option<Vec<_>> =
      args.iter().map(try_extract_complex_exact_big).collect();
    if let Some(parts) = big_parts
      && parts
        .iter()
        .any(|(_, im)| !num_traits::Zero::is_zero(&im.0))
    {
      let product = parts[1..]
        .iter()
        .fold(parts[0].clone(), |acc, c| big_complex_mul(&acc, c));
      return Ok(big_complex_to_expr(&product));
    }
  }

  // Float complex multiplication: when every factor extracts as a machine
  // complex number, at least one factor is inexact (Real/BigFloat), and at
  // least one factor has a nonzero imaginary part, fold into a single machine
  // complex number. The exact path above handles purely exact complex
  // products; this covers the inexact case wolframscript also collapses:
  //   2.*(3 + 4 I) → 6. + 8. I,  Pi*(2. + I) → 6.283… + 3.141…*I.
  // Symbolic factors (e.g. `x`) make try_extract_complex_float return None, so
  // `x*(2. + I)` is left untouched; an all-exact product like `Pi*(2 + I)`
  // lacks an inexact factor and stays symbolic.
  if args.len() >= 2 {
    // An exact numeric factor with a complex value (`Log[1 + I]`) beside a
    // machine number is taken numerically too: `2.5 Log[1 + I]` is
    // `0.866… + 1.963… I`, as `2.5 Sqrt[2]` is `3.535…`.
    let inexact_present = args.iter().any(|a| {
      super::numeric_utils::contains_inexact_real(a)
        && crate::functions::predicate_ast::is_numeric_q(a)
    });
    let float_parts: Vec<Option<(f64, f64)>> = args
      .iter()
      .map(|a| {
        try_extract_complex_float(a).or_else(|| {
          if !inexact_present
            || !crate::functions::predicate_ast::is_numeric_q(a)
          {
            return None;
          }
          if let Some(v) = super::numeric_utils::real_constant_f64(a) {
            return Some((v, 0.0));
          }
          let n = crate::evaluator::evaluate_function_call_ast(
            "N",
            std::slice::from_ref(a),
          )
          .ok()?;
          try_extract_complex_float(&n)
        })
      })
      .collect();
    if float_parts.iter().all(std::option::Option::is_some) {
      // A machine complex number keeps its imaginary part even when it is
      // `0.` (`-2.2 + 0.*I`), so such a factor still makes the product
      // complex: `(-2.2 + 0.*I)/2` is `-1.1 + 0.*I`, not an unevaluated
      // quotient.
      let any_imag = float_parts.iter().any(|c| c.unwrap().1 != 0.0)
        || args.iter().any(super::numeric_utils::has_inexact_imag_term);
      // Trigger on a machine Real (so the product is genuinely machine
      // precision), but bail if any factor carries a precision-tagged
      // BigFloat — collapsing those to f64 would silently drop precision
      // (e.g. ArcCosh[0``38.] = high-precision Pi/2 * I).
      fn has_machine_real(e: &Expr) -> bool {
        match e {
          Expr::Real(_) => true,
          Expr::UnaryOp { operand, .. } => has_machine_real(operand),
          Expr::BinaryOp { left, right, .. } => {
            has_machine_real(left) || has_machine_real(right)
          }
          Expr::FunctionCall { args, .. } => args.iter().any(has_machine_real),
          _ => false,
        }
      }
      fn has_bigfloat(e: &Expr) -> bool {
        match e {
          Expr::BigFloat(_, _) => true,
          Expr::UnaryOp { operand, .. } => has_bigfloat(operand),
          Expr::BinaryOp { left, right, .. } => {
            has_bigfloat(left) || has_bigfloat(right)
          }
          Expr::FunctionCall { args, .. } => args.iter().any(has_bigfloat),
          _ => false,
        }
      }
      let any_machine_real = args.iter().any(has_machine_real);
      let any_bigfloat = args.iter().any(has_bigfloat);
      // A factor that is itself a machine number makes the whole product
      // machine precision, arbitrary-precision factors included:
      // `2. (0.5`30 + 0.25`30 I)` is `1. + 0.5 I`.
      let machine_factor = args.iter().any(|a| {
        matches!(a, Expr::Real(_))
          || matches!(a, Expr::FunctionCall { name, args: ca }
            if name == "Complex"
              && ca.iter().all(|p| matches!(p, Expr::Real(_))))
          || (has_machine_real(a)
            && !has_bigfloat(a)
            && try_extract_complex_float(a).is_some())
      });
      if any_imag && any_machine_real && (!any_bigfloat || machine_factor) {
        let (mut re, mut im) = float_parts[0].unwrap();
        for cp in &float_parts[1..] {
          let (c, d) = cp.unwrap();
          let (a, b) = (re, im);
          re = a * c - b * d;
          im = a * d + b * c;
        }
        // Only collapse when the product has a nonzero real part. A pure
        // imaginary product (re == 0) is left as the `c*I` monomial so it
        // still merges inside an enclosing Plus (`2. + Pi I` stays
        // `2. + 3.14…*I`, not `2. + (0. + 3.14…*I)`). When re != 0 keep both
        // parts as machine reals, matching wolframscript's `6. + 8.*I` and
        // `-2. + 0.*I`.
        // A factor that already is a machine complex with its own real part
        // (`Complex[0., 1.3]`) makes the product one too: `4. (0. + 1.3 I)`
        // is `0. + 5.2 I`.
        let explicit_complex = args.iter().any(|a| match a {
          Expr::FunctionCall { name, args: parts } if name == "Plus" => {
            parts.iter().any(|p| matches!(p, Expr::Real(_)))
          }
          Expr::BinaryOp {
            op: BinaryOperator::Plus,
            left,
            right,
          } => {
            matches!(left.as_ref(), Expr::Real(_))
              || matches!(right.as_ref(), Expr::Real(_))
          }
          _ => false,
        });
        if re != 0.0 || explicit_complex {
          return Ok(build_complex_float_expr_keep_real(re, im));
        }
        // A machine zero times a complex number is the machine complex
        // zero: `0. (2 - 3 I)` is `0. + 0.*I`.
        if im == 0.0 {
          return Ok(super::numeric_utils::machine_complex_result(re, im));
        }
      }
    }
  }

  // Check for list threading
  let has_list = args.iter().any(|a| matches!(a, Expr::List(_)));
  if has_list {
    // Delegate each element product to times_ast so rationals, bigints,
    // symbolic factors, etc. are handled consistently with the non-list path.
    return thread_listable_over_lists("Times", args, times_ast);
  }

  // Times is exempt from the dispatch Orderless pre-sort so the machine
  // fold below sees the original argument order (it is order-sensitive:
  // Times[3, 1/7, 0.1, 0.2, 0.3] ≠ Times[0.1, 0.2, 3, 1/7, 0.3]).
  // Without a machine Real the product is order-insensitive (exact
  // arithmetic commutes), so restore the canonical order here — the
  // exact/symbolic paths below rely on canonically sorted input. This
  // runs AFTER the container handlers above (Quantity, SeriesData, …),
  // which pick their result forms from the original order.
  let canonical = |a: &Expr, b: &Expr| {
    let ord = crate::functions::list_helpers_ast::compare_exprs(a, b);
    if ord > 0 {
      std::cmp::Ordering::Less
    } else if ord < 0 {
      std::cmp::Ordering::Greater
    } else {
      std::cmp::Ordering::Equal
    }
  };
  let sorted_storage;
  let args: &[Expr] = if args.iter().any(|a| matches!(a, Expr::Real(_))) {
    args
  } else if let [a, b] = args.as_slice() {
    // One comparison decides a pair; the sorts below would make two.
    if canonical(b, a).is_lt() {
      sorted_storage = vec![b.clone(), a.clone()];
      &sorted_storage
    } else {
      args
    }
  } else if args.windows(2).all(|w| !canonical(&w[1], &w[0]).is_lt()) {
    // Arguments already in order (as evaluated products mostly are) need no
    // copy: a stable sort leaves them as they are. The test is the sort's
    // own — no element less than the one before it.
    args
  } else {
    let mut sorted = args.clone();
    crate::functions::list_helpers_ast::sort_by_tolerant(
      &mut sorted,
      canonical,
    );
    sorted_storage = sorted;
    &sorted_storage
  };

  // A machine number makes the whole product machine precision: an
  // arbitrary-precision factor joins it as the f64 it rounds to
  // (`2.5`50 * 0.5` is `1.25`), as in Plus.
  // A machine zero is that even against a number past the machine range:
  // `0. * 1.5`12*^1806` is `0.`, as in wolframscript.
  if args.iter().any(|a| matches!(a, Expr::Real(r) if *r == 0.0))
    && args.iter().any(|a| matches!(a, Expr::BigFloat(..)))
    && args.iter().all(|a| {
      matches!(
        a,
        Expr::Real(_)
          | Expr::BigFloat(..)
          | Expr::Integer(_)
          | Expr::BigInteger(_)
      ) || matches!(a, Expr::FunctionCall { name, .. } if name == "Rational")
    })
  {
    return Ok(Expr::Real(0.0));
  }
  if args.iter().any(|a| matches!(a, Expr::Real(_)))
    && args.iter().any(|a| matches!(a, Expr::BigFloat(..)))
  {
    let demoted: Vec<Expr> = args
      .iter()
      .map(|a| match a {
        Expr::BigFloat(digits, _) => digits
          .parse::<f64>()
          .ok()
          .filter(|v| v.is_finite())
          .map_or_else(|| a.clone(), Expr::Real),
        other => other.clone(),
      })
      .collect();
    if demoted.iter().all(|a| !matches!(a, Expr::BigFloat(..))) {
      return times_ast(&demoted);
    }
    // A factor past the machine range keeps the product arbitrary
    // precision, but a machine factor still makes it machine precision:
    // `2. Exp[1000.]` has 15.95 digits, though `Exp[1000.]` has 12.95.
    if demoted
      .iter()
      .all(|a| matches!(a, Expr::Real(_)) || is_bigfloat_evaluable_factor(a))
    {
      return bigfloat_times(&at_machine_precision(&demoted))
        .map(with_machine_overflow_precision);
    }
  }

  // BigFloat-aware product. When any factor is a precision-tagged
  // BigFloat and every factor evaluates to a BigFloat (via expr_to_bigfloat
  // — Integer, Rational, BigFloat, or one of the math constants E / Pi /
  // Degree / GoldenRatio / EulerGamma / Catalan / Glaisher / Khinchin),
  // compute the product with astro-float so e.g. `N[Pi, 30] * E` returns
  // a single high-precision BigFloat instead of a symbolic Times.
  let has_bigfloat = args.iter().any(|a| matches!(a, Expr::BigFloat(_, _)));
  if has_bigfloat && args.iter().all(is_bigfloat_evaluable_factor) {
    return bigfloat_times(args);
  }
  // Any other exact numeric factor (`Sqrt[2]`, `Log[3]`) is numericized to
  // the BigFloat's precision first, so `N[Pi, 30] Sqrt[2]` is one number.
  if has_bigfloat
    && let Some(precision) = args
      .iter()
      .filter_map(|a| match a {
        Expr::BigFloat(_, p) => Some(*p),
        _ => None,
      })
      .reduce(f64::min)
    && args.iter().all(|a| {
      is_bigfloat_evaluable_factor(a)
        || (crate::functions::predicate_ast::is_numeric_q(a)
          && !contains_imaginary_unit(a))
    })
  {
    // An exact factor has no error of its own: it is numericized with
    // guard digits, and the product keeps the precision the inexact
    // factors alone give it.
    let numericized: Vec<Expr> = args
      .iter()
      .map(|a| {
        if is_bigfloat_evaluable_factor(a) {
          Ok(a.clone())
        } else {
          crate::functions::math_ast::n_ast(&[
            a.clone(),
            Expr::Real(precision + 20.0),
          ])
        }
      })
      .collect::<Result<_, _>>()?;
    if numericized.iter().all(is_bigfloat_evaluable_factor) {
      let combined = crate::combined_error_digits(
        args.iter().filter_map(factor_precision_contribution),
      );
      let product = bigfloat_times(&numericized)?;
      return Ok(match (&product, combined) {
        (Expr::BigFloat(digits, _), Some(prec)) => {
          Expr::BigFloat(digits.clone(), crate::clamp_to_precision_bounds(prec))
        }
        _ => product,
      });
    }
  }

  // Numbers alongside symbolic factors: the numeric factors are multiplied
  // on their own, so the arbitrary-precision number absorbs the exact ones,
  // `3 (2.`30 I)` → `6.`30 I`, `Pi 1.`20 x` → `3.1415…`20 x`. (Only when
  // that takes factors together, so the product is not taken apart again.)
  if has_bigfloat {
    let (numeric, rest): (Vec<Expr>, Vec<Expr>) = args
      .iter()
      .cloned()
      .partition(crate::functions::predicate_ast::is_numeric_q);
    if numeric.len() >= 2 && !rest.is_empty() {
      let product = times_ast(&numeric)?;
      let product_factors = match &product {
        Expr::FunctionCall { name, args } if name == "Times" => args.len(),
        _ => 1,
      };
      if product_factors < numeric.len() {
        let mut factors = vec![product];
        factors.extend(rest);
        return times_ast(&factors);
      }
    }
  }

  // Check if any argument needs BigInt arithmetic (BigInteger or large Integer
  // exceeding f64 precision), alone or as a part of a Rational.
  let has_bigint = args.iter().any(|a| {
    needs_bigint_arithmetic(a)
      || matches!(a, Expr::FunctionCall { name, args: ra }
        if name == "Rational" && ra.iter().any(needs_bigint_arithmetic))
  });

  if has_bigint {
    use num_traits::ToPrimitive;
    // Track the numeric coefficient as an exact BigInt fraction so that a
    // Rational factor's denominator cancels against a large integer (e.g.
    // `Times[3*10^16, Rational[1, 10^16], x]` → `(3*x)/2`, not the unreduced
    // `(3*10^16 x)/10^16`). Folding Rationals here was previously skipped —
    // they fell through to `symbolic_args`, leaving the fraction unreduced.
    let mut big_numer = BigInt::from(1);
    let mut big_denom = BigInt::from(1);
    let mut all_int = true;
    let mut real_product: f64 = 1.0;
    let mut has_real = false;
    let mut symbolic_args: Vec<Expr> = Vec::new();

    // Pull (p, q) out of a Rational[p, q] whose parts are Integer/BigInteger.
    let rational_parts = |e: &Expr| -> Option<(BigInt, BigInt)> {
      if let Expr::FunctionCall { name, args: ra } = e
        && name == "Rational"
        && ra.len() == 2
      {
        let to_big = |x: &Expr| -> Option<BigInt> {
          match x {
            Expr::Integer(v) => Some(BigInt::from(*v)),
            Expr::BigInteger(v) => Some(v.clone()),
            _ => None,
          }
        };
        if let (Some(p), Some(q)) = (to_big(&ra[0]), to_big(&ra[1])) {
          return Some((p, q));
        }
      }
      None
    };

    for arg in args {
      match arg {
        Expr::Integer(n) => big_numer *= BigInt::from(*n),
        Expr::BigInteger(n) => big_numer *= n,
        Expr::Real(f) => {
          real_product *= *f;
          has_real = true;
          all_int = false;
        }
        // Power[Integer|BigInteger base, Integer exponent] folds into the exact
        // coefficient fraction — a negative exponent (a reciprocal such as
        // `(10^40)^(-1)`) is otherwise left symbolic and never cancels against a
        // large integer numerator (the BigInteger analog of the Rational case).
        Expr::BinaryOp {
          op: BinaryOperator::Power,
          left: base,
          right: exp,
        } if matches!(
          base.as_ref(),
          Expr::Integer(_) | Expr::BigInteger(_)
        ) && matches!(exp.as_ref(), Expr::Integer(_)) =>
        {
          let base_big = match base.as_ref() {
            Expr::Integer(v) => BigInt::from(*v),
            Expr::BigInteger(v) => v.clone(),
            _ => unreachable!(),
          };
          let e = match exp.as_ref() {
            Expr::Integer(v) => *v,
            _ => unreachable!(),
          };
          if e >= 0 {
            big_numer *= base_big.pow(e as u32);
          } else {
            big_denom *= base_big.pow((-e) as u32);
          }
          all_int = false;
        }
        _ => {
          if let Some((p, q)) = rational_parts(arg) {
            big_numer *= p;
            big_denom *= q;
            all_int = false;
          } else {
            all_int = false;
            symbolic_args.push(arg.clone());
          }
        }
      }
    }

    // Symbolic power factors sharing a base can collapse into a pure number
    // (e.g. `2^(-1/2)*2^(-1/2) → 1/2`, `Sqrt[2]*Sqrt[2] → 2`). Combine them
    // now and fold any resulting exact number back into the coefficient
    // fraction, so a product like `-1 * 2^(-1/2) * 2^(-1/2)` reduces to
    // `Rational[-1, 2]` rather than the unfolded `Times[-1, 1/2]`.
    if symbolic_args.len() >= 2 {
      symbolic_args = combine_like_bases_with_coefficient(
        symbolic_args,
        &big_numer,
        &big_denom,
      )?;
      symbolic_args.retain(|a| match a {
        Expr::Integer(n) => {
          big_numer *= BigInt::from(*n);
          false
        }
        Expr::BigInteger(n) => {
          big_numer *= n;
          false
        }
        _ => {
          if let Some((p, q)) = rational_parts(a) {
            big_numer *= p;
            big_denom *= q;
            false
          } else {
            true
          }
        }
      });
    }

    // Reduce the fraction by gcd and fix the sign onto the numerator.
    (big_numer, big_denom) = rat_reduce_bigint(&big_numer, &big_denom);
    let coeff_is_int = big_denom == BigInt::from(1);

    if all_int && coeff_is_int {
      return Ok(bigint_to_expr(big_numer));
    }

    // 0 * anything = 0
    if big_numer == BigInt::from(0) {
      return Ok(Expr::Integer(0));
    }

    // Build the exact coefficient expression (Integer or reduced Rational).
    let coeff_expr = if coeff_is_int {
      bigint_to_expr(big_numer.clone())
    } else {
      call(
        "Rational",
        vec![
          bigint_to_expr(big_numer.clone()),
          bigint_to_expr(big_denom.clone()),
        ],
      )
    };

    // If any Real factor is present, collapse the exact coefficient × Real to a
    // single Real (matches wolframscript: 2.5 * 10^20 → 2.5*^20).
    if has_real {
      let coeff_f = big_numer.to_f64().unwrap_or(f64::INFINITY)
        / big_denom.to_f64().unwrap_or(f64::INFINITY);
      let numeric = Expr::Real(coeff_f * real_product);
      if symbolic_args.is_empty() {
        return Ok(numeric);
      }
      symbolic_args = combine_like_bases(symbolic_args)?;
      sort_symbolic_factors(&mut symbolic_args);
      let mut final_args: Vec<Expr> = vec![numeric];
      final_args.extend(symbolic_args);
      return Ok(times(final_args));
    }

    if symbolic_args.is_empty() {
      return Ok(coeff_expr);
    }

    symbolic_args = combine_like_bases_with_coefficient(
      symbolic_args,
      &big_numer,
      &big_denom,
    )?;
    if let Some(product) =
      absorb_coefficient_into_powers(&coeff_expr, &symbolic_args)?
    {
      return Ok(product);
    }
    if let Some(product) =
      absorb_coefficient_into_roots(&coeff_expr, &symbolic_args)?
    {
      return Ok(product);
    }
    if let Some(product) =
      split_shared_power_bases(&coeff_expr, &symbolic_args)?
    {
      return Ok(product);
    }
    sort_symbolic_factors(&mut symbolic_args);
    if let Some(merged) =
      merge_coefficient_into_radical(&coeff_expr, &symbolic_args)?
    {
      return Ok(merged);
    }
    let mut final_args: Vec<Expr> = Vec::new();
    if !(coeff_is_int && big_numer == BigInt::from(1)) {
      final_args.push(coeff_expr);
    }
    final_args.extend(symbolic_args);
    if final_args.len() == 1 {
      return Ok(final_args.remove(0));
    }
    return Ok(times(final_args));
  }

  // Separate into: integers, rationals, reals, and symbolic arguments.
  // num_factors keeps EVERY numeric factor in input order (exact ones as
  // exact Coeffs) — when a machine Real is present the product folds as
  // the balanced machine tree over these factors (see coeff_tree_fold):
  // Times[68, 63.599999999999994, 57] is (68*63.6)*57 =
  // 246513.59999999995, one ulp away from the coalesced (68*57)*63.6
  // (wolframscript-verified; differential fuzzer).
  let mut int_product: i128 = 1;
  let mut int_overflow = false;
  let mut has_int = false;
  let mut rat_numer: i128 = 1;
  let mut rat_denom: i128 = 1;
  let mut has_rational = false;
  let mut any_real = false;
  let mut num_factors: Vec<Coeff> = Vec::new();
  let mut symbolic_args: Vec<Expr> = Vec::new();

  // Pre-check: is there an explicit Rational or non-unity Integer coefficient among the args?
  // If so, we can absorb integer denominators from (expr/d) terms into the coefficient.
  // This simplifies e.g. Times[Rational(-1,2), x^3/3] → Rational(-1,6)*x^3
  // but leaves Times[I, Pi/2] intact (no explicit rational coefficient).
  let has_rational_coeff_in_args = args.iter().any(|a| {
    matches!(a, Expr::FunctionCall { name, .. } if name == "Rational")
      || matches!(a, Expr::Integer(n) if *n != 1)
  });

  for arg in args {
    match arg {
      Expr::Integer(n) => {
        if let Some(result) = int_product.checked_mul(*n) {
          int_product = result;
        } else {
          int_overflow = true;
        }
        has_int = true;
        num_factors.push(Coeff::Exact(*n, 1));
      }
      Expr::Real(f) => {
        any_real = true;
        num_factors.push(Coeff::Real(*f));
      }
      Expr::FunctionCall { name, args: rargs }
        if name == "Rational" && rargs.len() == 2 =>
      {
        if let (Expr::Integer(n), Expr::Integer(d)) = (&rargs[0], &rargs[1]) {
          if let (Some(rn), Some(rd)) =
            (rat_numer.checked_mul(*n), rat_denom.checked_mul(*d))
          {
            rat_numer = rn;
            rat_denom = rd;
          } else {
            int_overflow = true;
          }
          has_rational = true;
          num_factors.push(Coeff::Exact(*n, *d));
        } else {
          symbolic_args.push(arg.clone());
        }
      }
      // Power[Integer(n), Integer(neg)] → absorb into rational coefficient
      // e.g. 2^(-1) → rat_denom *= 2, or 3^(-2) → rat_denom *= 9
      Expr::BinaryOp {
        op: BinaryOperator::Power,
        left: base,
        right: exp,
      } if matches!(base.as_ref(), Expr::Integer(n) if *n != 0)
        && matches!(exp.as_ref(), Expr::Integer(e) if *e < 0) =>
      {
        if let (Expr::Integer(n), Expr::Integer(e)) =
          (base.as_ref(), exp.as_ref())
        {
          let abs_e = (-e) as u32;
          if let Some(pow) = n.checked_pow(abs_e) {
            if let Some(rd) = rat_denom.checked_mul(pow) {
              rat_denom = rd;
              has_rational = true;
              num_factors.push(Coeff::Exact(1, pow));
            } else {
              int_overflow = true;
            }
          } else {
            symbolic_args.push(arg.clone());
          }
        }
      }
      _ => {
        // If arg is (symbolic_expr / Integer(d)) AND there is already a rational or
        // non-unity integer coefficient among the args, absorb d into the coefficient.
        // E.g. Times[Rational(-1,2), x^3/3] → Rational(-1,6)*x^3
        // But leave Times[I, Pi/2] unchanged (no explicit rational coefficient).
        if has_rational_coeff_in_args
          && let Expr::BinaryOp {
            op: BinaryOperator::Divide,
            left: num_expr,
            right: den_expr,
          } = arg
          && let Expr::Integer(d) = den_expr.as_ref()
          && *d != 0
          && expr_to_num(num_expr).is_none()
        {
          if let Some(rd) = rat_denom.checked_mul(*d) {
            rat_denom = rd;
            has_rational = true;
            num_factors.push(Coeff::Exact(1, *d));
            symbolic_args.push(*num_expr.clone());
          } else {
            symbolic_args.push(arg.clone());
          }
        } else if let Some(n) = expr_to_num(arg) {
          any_real = true;
          num_factors.push(Coeff::Real(n));
        } else {
          symbolic_args.push(arg.clone());
        }
      }
    }
  }

  // If overflow detected, fall back to BigInt arithmetic
  if int_overflow {
    let mut big_product = BigInt::from(1);
    let mut sym_args: Vec<Expr> = Vec::new();
    for arg in args {
      match arg {
        Expr::Integer(n) => big_product *= BigInt::from(*n),
        Expr::BigInteger(n) => big_product *= n,
        _ => sym_args.push(arg.clone()),
      }
    }
    if sym_args.is_empty() {
      return Ok(bigint_to_expr(big_product));
    }
    if big_product == BigInt::from(0) {
      return Ok(Expr::Integer(0));
    }
    sym_args = combine_like_bases_with_coefficient(
      sym_args,
      &big_product,
      &BigInt::from(1),
    )?;
    sort_symbolic_factors(&mut sym_args);
    let mut final_args: Vec<Expr> = Vec::new();
    if big_product != BigInt::from(1) {
      final_args.push(bigint_to_expr(big_product));
    }
    final_args.extend(sym_args);
    if final_args.len() == 1 {
      return Ok(final_args.remove(0));
    }
    return Ok(times(final_args));
  }

  // If any Real, try to convert symbolic constants (Pi, E, etc.) to floats.
  // They fold LAST, one at a time in canonical order (Times[0.1, Pi, 0.3,
  // -Pi] multiplies 0.1*0.3 first, Times[0.1, Pi, E] takes E before Pi) —
  // mirroring the numerified-constant tail in Plus.
  if any_real {
    // Times is Flat: a nested product's factors fold one at a time like
    // the others (`Times[Pi/Sqrt[2], 0.1]` multiplies 0.1 by 2^(-1/2),
    // then by Pi), not as one precomputed value.
    if symbolic_args
      .iter()
      .any(|a| matches!(a, Expr::FunctionCall { name, .. } if name == "Times"))
    {
      symbolic_args = symbolic_args
        .drain(..)
        .flat_map(|a| match &a {
          Expr::FunctionCall { name, args } if name == "Times" => args.to_vec(),
          _ => vec![a],
        })
        .collect();
    }
    let slots = numeric_constant_slots(&symbolic_args);
    let mut constants: Vec<Expr> =
      slots.iter().map(|&i| symbolic_args[i].clone()).collect();
    sort_symbolic_factors(&mut constants);
    for (&i, c) in slots.iter().zip(constants) {
      symbolic_args[i] = c;
    }
    let mut numerified_tail: Vec<f64> = Vec::new();
    let mut remaining_symbolic: Vec<Expr> = Vec::new();
    for arg in symbolic_args.drain(..) {
      if let Some(f) = try_eval_to_f64(&arg) {
        numerified_tail.push(f);
      } else {
        remaining_symbolic.push(arg);
      }
    }
    symbolic_args = remaining_symbolic;

    // Machine fold in Wolfram's order: the balanced machine tree over
    // every numeric factor in input order (exact subtrees combine
    // exactly — see coeff_tree_fold); the numerified constants come
    // last, one at a time.
    let mut total = if num_factors.is_empty() {
      1.0
    } else {
      coeff_tree_fold(&num_factors, Coeff::mul).to_f64()
    };
    for f in &numerified_tail {
      total *= f;
    }
    if symbolic_args.is_empty() {
      return Ok(Expr::Real(total));
    }
    if total == 0.0 {
      // Check if any remaining symbolic arg involves I (imaginary unit)
      let has_imag = symbolic_args
        .iter()
        .any(|a| matches!(a, Expr::Identifier(s) if s == "I"));
      if has_imag {
        // 0.0 * I → 0. + 0.*I (Complex form)
        return Ok(plus2(
          Expr::Real(0.0),
          times2(Expr::Real(0.0), id_expr("I")),
        ));
      }
      // 0.0 * x → 0. (approximate zero, not exact)
      return Ok(Expr::Real(0.0));
    }
    symbolic_args = combine_like_bases(symbolic_args)?;
    // The symbolic factors may cancel (`1.5 y 0.6666666666666666 / y`).
    if symbolic_args.is_empty() {
      return Ok(Expr::Real(total));
    }
    sort_symbolic_factors(&mut symbolic_args);
    let mut final_args: Vec<Expr> = Vec::new();
    // Keep the Real coefficient even when it equals 1.0, so `1. * a` stays
    // as `1.*a` rather than collapsing to `a`. Wolfram preserves the
    // `1.*x` form because the multiplication carries machine-precision
    // information that affects downstream Real promotion (e.g. an
    // Inverse over a matrix with one Real entry should produce `1./a`,
    // not `a^(-1)`). The only exception: when there are no symbolic
    // factors, return the bare `total`.
    if !symbolic_args.is_empty() || total != 1.0 {
      final_args.push(Expr::Real(total));
    }
    final_args.extend(symbolic_args);
    return if final_args.len() == 1 {
      Ok(final_args.remove(0))
    } else {
      Ok(times(final_args))
    };
  }

  // Exact arithmetic: combine integer * rational
  // Result is (int_product * rat_numer) / rat_denom.
  // Fall back to BigInt arithmetic if the final multiply overflows.
  let Some(combined_numer) = int_product.checked_mul(rat_numer) else {
    let big_numer = BigInt::from(int_product) * BigInt::from(rat_numer);
    let big_denom = BigInt::from(rat_denom);
    let (sn, sd) = rat_reduce_bigint(&big_numer, &big_denom);
    let coeff_expr = {
      use num_traits::One;
      if sd.is_one() {
        bigint_to_expr(sn)
      } else {
        call("Rational", vec![bigint_to_expr(sn), bigint_to_expr(sd)])
      }
    };
    if symbolic_args.is_empty() {
      return Ok(coeff_expr);
    }
    let mut final_args = vec![coeff_expr];
    symbolic_args = combine_like_bases(symbolic_args)?;
    sort_symbolic_factors(&mut symbolic_args);
    final_args.extend(symbolic_args);
    if final_args.len() == 1 {
      return Ok(final_args.remove(0));
    }
    return Ok(times(final_args));
  };
  let combined_denom = rat_denom;
  if let Some(product) =
    regroup_sum_radicals(combined_numer, combined_denom, &symbolic_args)?
  {
    return Ok(product);
  }
  let mut coeff = if has_rational || (has_int && combined_denom != 1) {
    make_rational(combined_numer, combined_denom)
  } else {
    Expr::Integer(int_product)
  };

  // If all arguments are numeric, return the product
  if symbolic_args.is_empty() {
    return Ok(coeff);
  }

  // 0 * anything = 0
  if combined_numer == 0 {
    return Ok(Expr::Integer(0));
  }

  // Handle Infinity in symbolic args: n * Infinity = ±Infinity
  if symbolic_args.len() == 1 {
    let is_pos_inf =
      matches!(&symbolic_args[0], Expr::Identifier(s) if s == "Infinity");
    let is_neg_inf = match &symbolic_args[0] {
      Expr::UnaryOp {
        op: UnaryOperator::Minus,
        operand,
      } => matches!(operand.as_ref(), Expr::Identifier(s) if s == "Infinity"),
      _ => false,
    };
    if is_pos_inf || is_neg_inf {
      let coeff_positive = combined_numer > 0;
      // Positive * Infinity or Negative * (-Infinity) → Infinity
      // Negative * Infinity or Positive * (-Infinity) → -Infinity
      let result_positive = coeff_positive == is_pos_inf;
      if result_positive {
        return Ok(id_expr("Infinity"));
      }
      return Ok(neg1(id_expr("Infinity")));
    }
  }

  // Times[-1, Plus[args...]] distributes: -1*(a+b+c) → (-a)+(-b)+(-c)
  // This only applies when coefficient is exactly -1 and the sole symbolic arg is Plus
  if matches!(&coeff, Expr::Integer(-1))
    && symbolic_args.len() == 1
    && matches!(&symbolic_args[0], Expr::FunctionCall { name, .. } if name == "Plus")
    && let Expr::FunctionCall {
      name: _,
      args: plus_args,
    } = &symbolic_args[0]
  {
    let negated: Result<Vec<Expr>, InterpreterError> = plus_args
      .iter()
      .map(|a| times_ast(&[Expr::Integer(-1), a.clone()]))
      .collect();
    return plus_ast(&negated?);
  }

  // A number coefficient sharing a prime with the q of a `(q s)^k` factor
  // takes part in that prime's powers: `1/2 ((-1 + Sqrt[5])/2)^(-1 - n)` is
  // `2^n*(-1 + Sqrt[5])^(-1 - n)`.
  if !matches!(&coeff, Expr::Integer(1 | -1)) {
    let mut with_coeff = vec![coeff.clone()];
    with_coeff.extend(symbolic_args.iter().cloned());
    let split = split_scaled_powers_sharing_a_prime(with_coeff.clone())?;
    if split.len() != with_coeff.len() {
      return times_ast(&split);
    }
  }

  // Combine like bases: x^a * x^b → x^(a+b)
  symbolic_args = combine_like_bases_with_coefficient(
    symbolic_args,
    &BigInt::from(combined_numer),
    &BigInt::from(combined_denom),
  )?;

  // combine_like_bases can collapse symbolic powers into a pure number
  // (`2^(-1/2)*2^(-1/2) → 1/2`, `Sqrt[2]*Sqrt[2] → 2`). Fold any such exact
  // factor back into the coefficient so e.g. `-1*2^(-1/2)*2^(-1/2)` reduces to
  // `Rational[-1, 2]` and `3*Sqrt[2]*Sqrt[2]` to `6`, rather than the unfolded
  // `Times[-1, 1/2]` / `Times[3, 2]`. All-or-nothing: if any multiply would
  // overflow i128 the fold is abandoned and every factor stays in place.
  {
    let as_int_rational = |a: &Expr| -> Option<(i128, i128)> {
      match a {
        Expr::Integer(n) => Some((*n, 1)),
        Expr::FunctionCall { name, args: ra }
          if name == "Rational" && ra.len() == 2 =>
        {
          match (&ra[0], &ra[1]) {
            (Expr::Integer(p), Expr::Integer(q)) => Some((*p, *q)),
            _ => None,
          }
        }
        _ => None,
      }
    };
    // A merged factor can itself be a product carrying a numeric
    // coefficient (Sqrt[46]*Sqrt[10/3] → Times[2, Sqrt[115/3]] via the
    // square extraction in sqrt_ast). Splice those inline so the numeric
    // fold below absorbs the coefficient and the product stays flat
    // (otherwise `3*Sqrt[46]*Sqrt[10/3]` printed as `3*2*Sqrt[115/3]`).
    let mut i = 0;
    while i < symbolic_args.len() {
      let inner: Option<Vec<Expr>> = match &symbolic_args[i] {
        Expr::FunctionCall { name, args: ta }
          if name == "Times"
            && ta.iter().any(|a| as_int_rational(a).is_some()) =>
        {
          Some(ta.iter().cloned().collect())
        }
        Expr::BinaryOp {
          op: BinaryOperator::Times,
          left,
          right,
        } if as_int_rational(left).is_some()
          || as_int_rational(right).is_some() =>
        {
          Some(vec![left.as_ref().clone(), right.as_ref().clone()])
        }
        _ => None,
      };
      if let Some(inner) = inner {
        symbolic_args.splice(i..=i, inner);
      } else {
        i += 1;
      }
    }
    let mut fold_num = combined_numer;
    let mut fold_den = combined_denom;
    let mut any = false;
    let mut overflow = false;
    for a in &symbolic_args {
      if let Some((p, q)) = as_int_rational(a) {
        if let (Some(nn), Some(dd)) =
          (fold_num.checked_mul(p), fold_den.checked_mul(q))
        {
          fold_num = nn;
          fold_den = dd;
          any = true;
        } else {
          overflow = true;
          break;
        }
      }
    }
    if any && !overflow {
      symbolic_args.retain(|a| as_int_rational(a).is_none());
      coeff = make_rational(fold_num, fold_den);
    }
  }

  // Try to combine the coefficient's numerator with a same-base power with
  // a negative exponent in symbolic args. Only absorb one factor of the base
  // so the result stays in canonical form:
  // E.g. 2 * 2^(-1/2) → 1 * 2^(1/2) = Sqrt[2]
  // E.g. -2 * 2^(-1/2) → -1 * Sqrt[2]
  // E.g. 4 * 2^(-1/2) → 2 * Sqrt[2]  (absorb one factor of 2)
  // E.g. (90/67) * 5^(-1/5) → (18/67) * 5^(4/5)
  let coeff_parts = match &coeff {
    Expr::Integer(c) => Some((*c, 1i128)),
    Expr::FunctionCall { name, args: rargs }
      if name == "Rational" && rargs.len() == 2 =>
    {
      match (&rargs[0], &rargs[1]) {
        (Expr::Integer(n), Expr::Integer(d)) => Some((*n, *d)),
        _ => None,
      }
    }
    _ => None,
  };
  if let Some((cv, cd)) = coeff_parts {
    let abs_cv = cv.unsigned_abs();
    if abs_cv > 1 {
      for i in 0..symbolic_args.len() {
        let (base, exp) = extract_base_exponent_ref(&symbolic_args[i]);
        let (base, exp) = (base.as_ref(), exp.as_ref());
        if let Expr::Integer(b) = &base {
          let bv = *b;
          // Only absorb when exponent is negative — this converts e.g.
          // 2 * 2^(-1/2) → Sqrt[2], 4 * 2^(-1/2) → 2*Sqrt[2]
          // but leaves 2 * Sqrt[2] (exp=1/2) alone to avoid cycles.
          let exp_is_negative = match &exp {
            Expr::Integer(n) => *n < 0,
            Expr::FunctionCall { name, args: rargs }
              if name == "Rational" && rargs.len() == 2 =>
            {
              matches!(&rargs[0], Expr::Integer(n) if *n < 0)
            }
            _ => false,
          };
          if bv > 1 && abs_cv % (bv as u128) == 0 && exp_is_negative {
            // Only absorb one factor of base into the power
            let new_exp = plus_ast(&[Expr::Integer(1), exp.clone()])?;
            if matches!(&new_exp, Expr::Integer(0)) {
              symbolic_args.remove(i);
            } else if matches!(&new_exp, Expr::FunctionCall { name, args } if name == "Rational" && args.len() == 2 && matches!((&args[0], &args[1]), (Expr::Integer(1), Expr::Integer(2))))
            {
              symbolic_args[i] = sqrt_ast(std::slice::from_ref(base))?;
            } else if matches!(&new_exp, Expr::Integer(1)) {
              symbolic_args[i] = base.clone();
            } else {
              symbolic_args[i] = pow2(base.clone(), new_exp);
            }
            let sign = if cv < 0 { -1i128 } else { 1i128 };
            let remainder = (abs_cv / bv as u128) as i128;
            coeff = make_rational(sign * remainder, cd);
            break;
          }
          // A composite base sharing only some primes with the coefficient
          // splits off the shared part, which absorbs one factor:
          // 10/6^(1/5) → 5*2^(4/5)/3^(1/5). Square roots are left to the
          // radicand merge below (2/Sqrt[30] is Sqrt[2/15]).
          let root_beyond_square = matches!(&exp, Expr::FunctionCall { name, args: rargs }
            if name == "Rational" && rargs.len() == 2
              && !matches!(&rargs[1], Expr::Integer(2)));
          let shared = if bv <= 1 || !exp_is_negative || !root_beyond_square {
            1
          } else {
            let (mut rest, mut part) = (bv as u128, 1u128);
            let mut p = 2u128;
            while p * p <= rest {
              if rest % p == 0 {
                let mut pk = 1u128;
                while rest % p == 0 {
                  rest /= p;
                  pk *= p;
                }
                if abs_cv % p == 0 {
                  part *= pk;
                }
              }
              p += 1;
            }
            if rest > 1 && abs_cv % rest == 0 {
              part *= rest;
            }
            part
          };
          if bv > 1
            && exp_is_negative
            && root_beyond_square
            && shared > 1
            && shared < bv as u128
            && abs_cv % shared == 0
          {
            let new_exp = plus_ast(&[Expr::Integer(1), exp.clone()])?;
            let other = Expr::Integer(bv / shared as i128);
            let shared_part = Expr::Integer(shared as i128);
            let replaced =
              vec![power_two(&shared_part, &new_exp)?, power_two(&other, exp)?];
            symbolic_args.splice(i..=i, replaced);
            let sign = if cv < 0 { -1i128 } else { 1i128 };
            coeff = make_rational(sign * (abs_cv / shared) as i128, cd);
            break;
          }
        }
      }
    }
  }

  // Try to combine Rational coefficient with same-base positive power in symbolic args.
  // This absorbs the base factor from the denominator, converting positive exponent to negative.
  // E.g. Rational[1,6] * 2^(1/2) → Rational[1,3] * 2^(-1/2)  (since 6 = 2*3)
  // E.g. Rational[1,2] * 2^(1/2) → 2^(-1/2)
  if let Expr::FunctionCall {
    name: rname,
    args: rargs,
  } = &coeff
    && rname == "Rational"
    && rargs.len() == 2
    && let (Expr::Integer(cn), Expr::Integer(cd)) = (&rargs[0], &rargs[1])
  {
    let cd_abs = cd.unsigned_abs();
    if cd_abs > 1 {
      for i in 0..symbolic_args.len() {
        let (base, exp) = extract_base_exponent(&symbolic_args[i]);
        if let Expr::Integer(bv) = &base {
          let bv_abs = bv.unsigned_abs();
          // Only for positive fractional exponents and when denominator is divisible by base
          let exp_is_positive_frac = match &exp {
            Expr::FunctionCall { name: en, args: ea }
              if en == "Rational" && ea.len() == 2 =>
            {
              matches!(&ea[0], Expr::Integer(n) if *n > 0)
            }
            _ => false,
          };
          if bv_abs > 1 && exp_is_positive_frac && cd_abs % bv_abs == 0 {
            // Absorb one factor of base from denominator into the power
            let new_exp = plus_ast(&[Expr::Integer(-1), exp])?;
            if matches!(&new_exp, Expr::Integer(0)) {
              symbolic_args.remove(i);
            } else {
              symbolic_args[i] = power_two(&base, &new_exp)?;
            }
            let new_cd = *cd / *bv;
            coeff = make_rational(*cn, new_cd);
            break;
          }
        }
      }
    }
  }

  if let Some(product) = absorb_coefficient_into_powers(&coeff, &symbolic_args)?
  {
    return Ok(product);
  }
  if let Some(product) = absorb_coefficient_into_roots(&coeff, &symbolic_args)?
  {
    return Ok(product);
  }
  if let Some(product) = split_shared_power_bases(&coeff, &symbolic_args)? {
    return Ok(product);
  }

  // If all symbolic args canceled (e.g. x^2 * x^(-2)), return coefficient
  if symbolic_args.is_empty() {
    return Ok(coeff);
  }

  // Build final args: coefficient (if not 1) + sorted symbolic terms
  sort_symbolic_factors(&mut symbolic_args);

  if let Some(merged) = merge_coefficient_into_radical(&coeff, &symbolic_args)?
  {
    return Ok(merged);
  }

  // Drop multiplicative-identity factors left behind by radical cancellation,
  // e.g. Sqrt[1/3]*Sqrt[3] collapses to Sqrt[1] = 1 in combine_like_bases. Left
  // in place it survives into the product as a stray factor, so
  // `(-1/2)*Sqrt[1/3]*Sqrt[3]` printed `-1/2*1` instead of `-1/2`.
  symbolic_args.retain(|f| !matches!(f, Expr::Integer(1)));

  let mut final_args: Vec<Expr> = Vec::new();
  let is_unit = matches!(&coeff, Expr::Integer(1));
  if !is_unit {
    final_args.push(coeff);
  }
  final_args.extend(symbolic_args);

  if final_args.is_empty() {
    return Ok(Expr::Integer(1));
  }

  if final_args.len() == 1 {
    Ok(final_args.remove(0))
  } else {
    Ok(times(final_args))
  }
}

/// `(cn/cd) Sqrt[rn/rd]` as `(s/t) Sqrt[p1/q1]` in lowest terms with
/// square-free radicands (for positive `cn`, `cd`, `rn`, `rd`, `cn/cd` and
/// `rn/rd` reduced). Only the radicand is factored: squaring the
/// coefficient into it and pulling the square back out by trial division
/// cost 100,000 big-integer divisions per product once the coefficient
/// passed i128 (a long exact recurrence over `Sqrt[3]`).
fn coefficient_radical_parts(
  cn: &BigInt,
  cd: &BigInt,
  rn: &BigInt,
  rd: &BigInt,
) -> (BigInt, BigInt, BigInt, BigInt) {
  let gcd = |a: &BigInt, b: &BigInt| {
    crate::functions::math_ast::numeric_utils::gcd_bigint(a, b)
  };
  let (o1, i1) = extract_square_factor_big(rn);
  let (o2, i2) = extract_square_factor_big(rd);
  // X^2 i1 / (Y^2 i2), i1 and i2 square-free and coprime.
  let (mut x, mut y) = (cn * o1, cd * o2);
  let g = gcd(&x, &y);
  x /= &g;
  y /= &g;
  // A factor k of i2 dividing X: X^2/i2 = (X/k)^2 k/(i2/k).
  let k = gcd(&x, &i2);
  x /= &k;
  let (mut n_in, mut d_in) = (&i1 * &k, &i2 / &k);
  // A factor m of the numerator radicand dividing Y, the same way round.
  let m = gcd(&y, &n_in);
  y /= &m;
  n_in /= &m;
  d_in *= &m;
  (x, n_in, y, d_in)
}

/// A rational coefficient sharing a prime with a numeric root beyond the
/// square root (`6^(1/3)/2`, `4 (3/2)^(1/3)`) is merged prime by prime, as
/// wolframscript does: the prime's total exponent `E` (the coefficient's
/// integer power plus the root's fraction) splits into `trunc(E)`, kept in
/// the coefficient, and the fraction `E - trunc(E)`, kept as the root:
///   6^(1/3)/2 → 3^(1/3)/2^(2/3)     4/2^(1/3)      → 2 2^(2/3)
///   12^(1/3)/6 → 1/(2^(1/3) 3^(2/3)) (3/2)^(1/3)/2 → (3/2)^(1/3)/2
/// A root whose shared primes already have the coefficient's sign, like
/// `2 6^(1/3)`, stays as it is. Returns the rebuilt product, or `None` when
/// nothing changes.
fn absorb_coefficient_into_roots(
  coeff: &Expr,
  symbolic_args: &[Expr],
) -> Result<Option<Expr>, InterpreterError> {
  let (cn, cd) = match coeff {
    Expr::Integer(n) if *n != 0 => (*n, 1i128),
    Expr::FunctionCall { name, args }
      if name == "Rational" && args.len() == 2 =>
    {
      match (&args[0], &args[1]) {
        (Expr::Integer(n), Expr::Integer(d)) if *n != 0 && *d > 0 => (*n, *d),
        _ => return Ok(None),
      }
    }
    _ => return Ok(None),
  };
  // The roots: their positions and their primes' fractional exponents.
  let mut roots: Vec<usize> = Vec::new();
  let mut fractions: Vec<(u128, i128, i128)> = Vec::new(); // (p, num, den)
  let add =
    |fractions: &mut Vec<(u128, i128, i128)>, p: u128, n: i128, d: i128| {
      if let Some(entry) = fractions.iter_mut().find(|(q, _, _)| *q == p) {
        let num = entry.1 * d + n * entry.2;
        let den = entry.2 * d;
        let g =
          crate::functions::math_ast::numeric_utils::gcd_i128(num.abs(), den)
            .max(1);
        *entry = (p, num / g, den / g);
      } else {
        fractions.push((p, n, d));
      }
    };
  for (i, f) in symbolic_args.iter().enumerate() {
    let Some((bn, bd, exp)) = numeric_radical_parts(f) else {
      continue;
    };
    let Expr::FunctionCall { args: ea, .. } = &exp else {
      continue;
    };
    let (Expr::Integer(en), Expr::Integer(ed)) = (&ea[0], &ea[1]) else {
      continue;
    };
    if *ed < 3 || en.abs() >= *ed {
      continue;
    }
    let (Some(num_primes), Some(den_primes)) =
      (small_prime_factors(bn), small_prime_factors(bd))
    else {
      return Ok(None);
    };
    roots.push(i);
    for (p, k) in num_primes {
      add(&mut fractions, p, en * k, *ed);
    }
    for (p, k) in den_primes {
      add(&mut fractions, p, -en * k, *ed);
    }
  }
  if roots.is_empty() {
    return Ok(None);
  }
  let (Some(cn_primes), Some(cd_primes)) = (
    small_prime_factors(cn.unsigned_abs()),
    small_prime_factors(cd as u128),
  ) else {
    return Ok(None);
  };
  let coeff_power = |p: u128| -> i128 {
    cn_primes
      .iter()
      .find(|(q, _)| *q == p)
      .map_or(0, |(_, k)| *k)
      - cd_primes
        .iter()
        .find(|(q, _)| *q == p)
        .map_or(0, |(_, k)| *k)
  };
  // Nothing to do unless a shared prime has opposite signs (or the root
  // spans a whole power).
  let changes = fractions.iter().any(|&(p, n, d)| {
    let k = coeff_power(p);
    n != 0 && k != 0 && ((k > 0) != (n > 0) || n.abs() >= d)
  });
  if !changes {
    return Ok(None);
  }
  // Rebuild: the coefficient with every root prime's truncated total, and
  // one root per prime for the fractions.
  let mut num = cn.signum();
  let mut den: i128 = 1;
  let mut powers: Vec<(u128, i128)> = Vec::new();
  for &(p, k) in &cn_primes {
    powers.push((p, k));
  }
  for &(p, k) in &cd_primes {
    powers.push((p, -k));
  }
  let mut rebuilt: Vec<Expr> = Vec::new();
  for &(p, n, d) in &fractions {
    let k = coeff_power(p);
    // E = k + n/d = (k d + n)/d, truncated toward zero.
    let total = k * d + n;
    let whole = total / d;
    let frac = total - whole * d;
    powers.retain(|(q, _)| *q != p);
    powers.push((p, whole));
    if frac != 0 {
      let g =
        crate::functions::math_ast::numeric_utils::gcd_i128(frac.abs(), d)
          .max(1);
      rebuilt.push(power_two(
        &Expr::Integer(p as i128),
        &make_rational(frac / g, d / g),
      )?);
    }
  }
  for (p, k) in powers {
    let Some(pk) = (p as i128).checked_pow(k.unsigned_abs() as u32) else {
      return Ok(None);
    };
    if k > 0 {
      let Some(n) = num.checked_mul(pk) else {
        return Ok(None);
      };
      num = n;
    } else if k < 0 {
      let Some(d) = den.checked_mul(pk) else {
        return Ok(None);
      };
      den = d;
    }
  }
  let mut factors = vec![make_rational(num, den)];
  factors.extend(rebuilt);
  factors.extend(
    symbolic_args
      .iter()
      .enumerate()
      .filter(|(i, _)| !roots.contains(i))
      .map(|(_, f)| f.clone()),
  );
  times_ast(&factors).map(Some)
}

/// Final-pass canonicalization: a rational coefficient times a square root
/// of a positive rational merges into one canonical radical, wolframscript
/// style — square the coefficient into the radicand, reduce the fraction,
/// then pull the largest square factor back out of the numerator and the
/// denominator separately:
///   30*Sqrt[23/15] → 2*Sqrt[345]      2/Sqrt[30]        → Sqrt[2/15]
///   6*Sqrt[5/3]    → 2*Sqrt[15]       (1/3)*Sqrt[15/11] → Sqrt[5/33]
///   (2/5)/Sqrt[14] → Sqrt[2/7]/5     (13/35)*Sqrt[35/6] → 13/Sqrt[210]
/// Already-canonical shapes are fixed points (2*Sqrt[3], 2/Sqrt[3],
/// Sqrt[5/3]/2, (1/3)*Sqrt[5/11] all reproduce themselves) and are left
/// untouched to avoid rewrite recursion. Other factors ride along
/// unchanged: `Sqrt[6] x/4` → `(Sqrt[3/2] x)/2`.
/// Returns the rewritten product, or None when nothing changes.
fn merge_coefficient_into_radical(
  coeff: &Expr,
  symbolic_args: &[Expr],
) -> Result<Option<Expr>, InterpreterError> {
  let radical_positions: Vec<usize> = symbolic_args
    .iter()
    .enumerate()
    .filter(|(_, f)| {
      let (base, exp) = extract_base_exponent_ref(f);
      let (base, exp) = (base.as_ref(), exp.as_ref());
      matches!(&exp, Expr::FunctionCall { name, args }
        if name == "Rational"
          && args.len() == 2
          && matches!(&args[0], Expr::Integer(1 | -1))
          && matches!(&args[1], Expr::Integer(2)))
        && split_positive_rational_and_constants(base).is_some()
    })
    .map(|(i, _)| i)
    .collect();
  // In big integers: squaring a coefficient past ~10^19 leaves i128.
  if let [radical_idx] = radical_positions[..]
    && let Some((cn, cd)) = expr_to_big_rational(coeff)
    && !num_traits::Zero::is_zero(&cn)
  {
    let others: Vec<Expr> = symbolic_args
      .iter()
      .enumerate()
      .filter(|&(i, _)| i != radical_idx)
      .map(|(_, f)| f.clone())
      .collect();
    let with_others =
      |mut factors: Vec<Expr>| -> Result<Expr, InterpreterError> {
        if others.is_empty() && factors.len() == 1 {
          return Ok(factors.remove(0));
        }
        factors.extend(others.iter().cloned());
        times_ast(&factors)
      };
    let (base, exp) = extract_base_exponent(&symbolic_args[radical_idx]);
    let half = match &exp {
      Expr::FunctionCall { name, args }
        if name == "Rational" && args.len() == 2 =>
      {
        match (&args[0], &args[1]) {
          (Expr::Integer(1), Expr::Integer(2)) => Some(1),
          (Expr::Integer(-1), Expr::Integer(2)) => Some(-1),
          _ => None,
        }
      }
      _ => None,
    };
    if let (Some(half), Some((bn, bd, rest))) =
      (half, split_positive_rational_and_constants(&base))
    {
      // Radicand of the whole product squared: cn^2*bn / (cd^2*bd), with
      // the base fraction inverted for a -1/2 exponent.
      let (rn, rd) = if half > 0 { (bn, bd) } else { (bd, bn) };
      let one = BigInt::from(1);
      {
        let (s, p1, t, q1) = coefficient_radical_parts(
          &num_traits::Signed::abs(&cn),
          &cd,
          &BigInt::from(rn),
          &BigInt::from(rd),
        );
        let s = if cn.sign() == num_bigint::Sign::Minus {
          -s
        } else {
          s
        };
        let new_coeff = make_rational_expr(&s, &t);
        if p1 == one && q1 == one && rest.is_empty() {
          // The radical vanished entirely — c*Sqrt[r] is exactly rational.
          return with_others(vec![new_coeff]).map(Some);
        }
        // A radicand that would come out a pure reciprocal keeps the
        // reciprocal-radical spelling instead: wolframscript writes
        // `3/Sqrt[2 Pi]`, not `3 Sqrt[1/(2 Pi)]`, and only flips once the
        // numerator carries something (`6/Sqrt[2 Pi]` → `3 Sqrt[2/Pi]`).
        let pure_reciprocal =
          !rest.is_empty() && half < 0 && p1 == one && q1 > one;
        if !pure_reciprocal {
          let radicand = make_rational_expr(&p1, &q1);
          let rebuilt: Expr = if rest.is_empty() {
            sqrt_ast(&[radicand])?
          } else {
            // A -1/2 exponent inverted the rational part above; the constants
            // that rode along with it invert here, so `4/Sqrt[2 Pi]` reaches
            // wolframscript's `2 Sqrt[2/Pi]`.
            let mut factors: Vec<Expr> = rest
              .into_iter()
              .map(|c| {
                if half > 0 {
                  c
                } else {
                  power_two(&c, &Expr::Integer(-1)).unwrap_or(c)
                }
              })
              .collect();
            if !matches!(radicand, Expr::Integer(1)) {
              factors.insert(0, radicand);
            }
            sqrt_ast(&[times_ast(&factors)?])?
          };
          // Only rewrite when something actually changed; canonical inputs
          // are fixed points and must return through the generic path.
          // The structural check settles the common fixed-point case without
          // rendering four expressions to text on every `c * Sqrt[r]`
          // product; the textual comparison stays the arbiter otherwise.
          let unchanged_structurally =
            crate::evaluator::pattern_matching::expr_equal(coeff, &new_coeff)
              && crate::evaluator::pattern_matching::expr_equal(
                &symbolic_args[radical_idx],
                &rebuilt,
              );
          if !unchanged_structurally
            && (expr_to_string(coeff) != expr_to_string(&new_coeff)
              || expr_to_string(&symbolic_args[radical_idx])
                != expr_to_string(&rebuilt))
          {
            if matches!(&new_coeff, Expr::Integer(1)) {
              return with_others(vec![rebuilt]).map(Some);
            }
            return with_others(vec![new_coeff, rebuilt]).map(Some);
          }
        }
      }
    }
  }
  Ok(None)
}

/// Minus[a] - Unary negation only
/// Note: Minus with 2 arguments is not valid in Wolfram Language
/// (use Subtract for that)
pub fn minus_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() == 1 {
    // Minus[a] = -1 * a; user-defined rules on Times apply first.
    if let Some(result) =
      crate::evaluator::expand_arith_shorthand("Minus", args)
    {
      return result;
    }
    // Use times_ast for proper distribution: -(a+b) → -a - b
    times_ast(&[Expr::Integer(-1), args[0].clone()])
  } else {
    // Return unevaluated (like Wolfram) — error message emitted by centralized arg_count check
    Ok(unevaluated("Minus", args))
  }
}

/// Divide[a, b] - Division with list threading
pub fn divide_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 2 {
    return Err(InterpreterError::EvaluationError(
      "Divide expects exactly 2 arguments".into(),
    ));
  }

  // Divide[a, b] = a * b^-1; user-defined rules on Times/Power win over the
  // built-in quotient handling.
  if let Some(result) = crate::evaluator::expand_arith_shorthand("Divide", args)
  {
    return result;
  }

  // Check for list threading
  let has_list = args.iter().any(|a| matches!(a, Expr::List(_)));
  if has_list {
    return thread_binary_over_lists(args, divide_two);
  }

  divide_two(&args[0], &args[1])
}

/// Evaluate the explicit `Divide[a, b]` head. This differs from the `/`
/// operator only when dividing a *numeric* numerator by zero: wolframscript
/// then reports the message tagged `Divide::infy` / `Divide::indet`, keeping
/// the literal numerator in the rendered fraction (e.g. `Divide[5, 0]` → `5/0`,
/// `Divide[0, 0]` → indeterminate). A symbolic numerator (`Divide[x, 0]`)
/// decays to `x*(1/0)` and emits the `Power::infy` form, so it — like the `/`
/// operator — falls through to the shared `divide_ast` path.
pub fn divide_head_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  // Evaluate the operands first: quotient rewrites like a/(b/c) -> a*c/b
  // must see the inner quotient in evaluated (sign-normalized) form, or
  // Divide[-3, Divide[(Pi + 54)*(-1), -42]] lands on 126/(-54 - Pi)
  // instead of wolframscript's -126/(54 + Pi).
  let evaluated: Vec<Expr>;
  let args = if args.len() == 2 {
    evaluated = vec![
      crate::evaluator::evaluate_expr_to_expr(&args[0])?,
      crate::evaluator::evaluate_expr_to_expr(&args[1])?,
    ];
    evaluated.as_slice()
  } else {
    args
  };
  if args.len() == 2 {
    // The explicit head propagates Indeterminate before expanding to
    // Times/Power, so Divide[Indeterminate, 0] emits no reciprocal message.
    if args.iter().any(
      |arg| matches!(arg, Expr::Identifier(name) if name == "Indeterminate"),
    ) {
      return Ok(id_expr("Indeterminate"));
    }
    let denom_is_zero = matches!(&args[1], Expr::Integer(0))
      || matches!(&args[1], Expr::Real(z) if *z == 0.0);
    // Integers and Reals render single-line; Rationals render as a
    // stacked fraction inside the message box (Divide[-13/2, 0] shows
    // -(13/2) as a nested 2D fraction, matching wolframscript).
    let num_is_number = matches!(&args[0], Expr::Integer(_) | Expr::Real(_))
      || matches!(&args[0], Expr::FunctionCall { name, args }
        if name == "Rational" && args.len() == 2
          && matches!((&args[0], &args[1]), (Expr::Integer(_), Expr::Integer(_))));
    let complex = |e: &Expr| {
      super::numeric_utils::machine_complex_parts(e).is_some()
        || try_extract_complex_exact(e).is_some()
    };
    if (is_machine_complex_zero(&args[1])
      && (num_is_number || complex(&args[0])))
      || (denom_is_zero && !num_is_number && complex(&args[0]))
    {
      let zero = |e: &Expr| {
        matches!(e, Expr::Integer(0) | Expr::Real(0.0))
          || is_machine_complex_zero(e)
      };
      let (tag, value) = if zero(&args[0]) {
        ("indet: Indeterminate", "Indeterminate")
      } else {
        ("infy: Infinite", "ComplexInfinity")
      };
      let numerator = if num_is_number {
        numerator_box_lines(&args[0])
      } else {
        vec![output_number_text(&args[0])]
      };
      crate::emit_message(&format_infy_fraction_2d_block(
        &format!("Divide::{tag} expression "),
        &numerator,
        &output_number_text(&args[1]),
      ));
      return Ok(id_expr(value));
    }
    if denom_is_zero && num_is_number {
      let num_lines = numerator_box_lines(&args[0]);
      let denom = expr_to_string(&args[1]);
      let num_is_zero = matches!(&args[0], Expr::Integer(0))
        || matches!(&args[0], Expr::Real(z) if *z == 0.0);
      if num_is_zero {
        crate::emit_message(&format_infy_fraction_2d_block(
          "Divide::indet: Indeterminate expression ",
          &num_lines,
          &denom,
        ));
        return Ok(id_expr("Indeterminate"));
      }
      crate::emit_message(&format_infy_fraction_2d_block(
        "Divide::infy: Infinite expression ",
        &num_lines,
        &denom,
      ));
      return Ok(id_expr("ComplexInfinity"));
    }
  }
  // wolframscript compiles the explicit `Divide[a, b]` head over machine
  // numbers into a single IEEE division. The `/` operator is different: its
  // Times[a, Power[b, -1]] form multiplies by the rounded reciprocal (see
  // divide_two), which lands one ULP away for roughly half of all operand
  // pairs — Divide[37, 1.8] is 20.555555555555554 while 37/1.8 is
  // 20.555555555555557. Only an explicit Real denominator with a plain
  // numeric numerator takes the direct path; symbolic numerators and inexact
  // constants like Pi still evaluate through the reciprocal, and lists
  // thread element-wise with the same head semantics.
  if args.len() == 2 {
    // Divide[a, b] = a * b^-1: user-defined rules on Times/Power apply before
    // the built-in quotient handling (but after the `Divide::infy` /
    // `Divide::indet` messages above, which are specific to this head).
    if let Some(result) =
      crate::evaluator::expand_arith_shorthand("Divide", args)
    {
      return result;
    }
    if args.iter().any(|a| matches!(a, Expr::List(_))) {
      return thread_binary_over_lists(args, divide_two_head);
    }
    return divide_two_head(&args[0], &args[1]);
  }
  divide_ast(args)
}

/// Division with explicit-`Divide`-head semantics: a plain-number numerator
/// over an explicit machine-Real denominator divides directly (single
/// rounding); everything else shares the operator path in `divide_two`.
fn divide_two_head(a: &Expr, b: &Expr) -> Result<Expr, InterpreterError> {
  if let Some(r) = direct_real_divide(a, b) {
    return Ok(r);
  }
  if let (Expr::Real(x), Expr::Real(y)) = (a, b)
    && let Some(r) = super::numerical::machine_quotient_overflow(*x, *y)
  {
    return Ok(r);
  }
  // An exact symbolic numerator over a machine real is the quotient the
  // `/` operator builds, `Times[a, Power[b, -1]]`, rounded the same way:
  // wolframscript's `Divide[-46/Pi, 11.7]` and `(-46/Pi)/11.7` agree in
  // every bit.
  if matches!(b, Expr::Real(y) if *y != 0.0)
    && !contains_real(a)
    && !matches!(
      a,
      Expr::Integer(_) | Expr::BigInteger(_) | Expr::FunctionCall { .. }
        if expr_to_rational(a).is_some()
    )
  {
    return crate::evaluator::evaluate_expr_to_expr(&times(vec![
      a.clone(),
      pow(b.clone(), Expr::Integer(-1)),
    ]));
  }
  divide_two(a, b)
}

/// `Divide[number, Real]` as a single IEEE division, or None when the
/// operands don't qualify for the direct machine path.
fn direct_real_divide(a: &Expr, b: &Expr) -> Option<Expr> {
  // An inexact complex numerator divides component-wise, one IEEE division
  // each: `Divide[3. + 4. I, 5.]` is `0.6 + 0.8 I`, where the reciprocal
  // multiply the general path takes would make the real part
  // `0.6000000000000001`. An exact numerator over an exact denominator
  // stays exact (`(3 + 4 I)/5` is `3/5 + 4/5 I`), so this only applies
  // once either side carries a machine real.
  let denom = match b {
    Expr::Real(y) if *y != 0.0 => Some(*y),
    Expr::Integer(n) if *n != 0 => Some(*n as f64),
    _ => None,
  };
  if let Some(y) = denom
    && (contains_real(a) || matches!(b, Expr::Real(_)))
    && let Some((re, im)) =
      crate::functions::list_helpers_ast::expr_to_complex_parts(a)
    && im != 0.0
    && re.is_finite()
    && im.is_finite()
  {
    // Built through Plus/Times so it lands on the same canonical form as
    // the operator path (`Divide[I, -2.5]` is `0. - 0.4*I`, not a raw sum
    // with a negative coefficient).
    let product = times_ast(&[Expr::Real(im / y), id_expr("I")]).ok()?;
    return plus_ast(&[Expr::Real(re / y), product]).ok();
  }
  // A machine real over an exact number divides once by the divisor's
  // machine value (`Divide[7., 10]` is `0.7`), where `7./10` multiplies by
  // the rounded reciprocal.
  if let Expr::Real(x) = a
    && (matches!(b, Expr::Integer(_))
      || matches!(b, Expr::FunctionCall { name, .. } if name == "Rational"))
    && let Some(y) = expr_to_num(b)
    && y != 0.0
  {
    return machine_quotient(*x, y);
  }
  let Expr::Real(y) = b else { return None };
  if *y == 0.0 {
    return None;
  }
  let x = match a {
    Expr::Integer(_) | Expr::Real(_) => expr_to_num(a)?,
    Expr::FunctionCall { name, args }
      if name == "Rational" && args.len() == 2 =>
    {
      expr_to_num(a)?
    }
    Expr::BigInteger(n) => {
      use num_traits::ToPrimitive;
      n.to_f64()?
    }
    // An exact symbolic numerator is the operator's quotient
    // `Times[a, Power[b, -1]]` (see `divide_two_head`).
    _ => return None,
  };
  machine_quotient(x, *y)
}

/// `x / y` as a machine real, or None when the quotient leaves the normal
/// machine range: the reciprocal path in `divide_two` then promotes an
/// overflow to arbitrary precision and reports an underflow, as
/// wolframscript does for `Divide[1.*^300, 1.*^-10]`.
fn machine_quotient(x: f64, y: f64) -> Option<Expr> {
  let q = x / y;
  if x.is_finite()
    && y.is_finite()
    && (q.is_infinite() || (x != 0.0 && q.abs() < f64::MIN_POSITIVE))
  {
    return None;
  }
  Some(Expr::Real(q))
}

/// The 2D box lines for a message numerator: one line for integers and
/// reals, a three-line stacked fraction for rationals — wrapped in
/// `-(…)` when negative, e.g. -13/2 renders as
/// ```text
///   13
/// -(--)
///   2
/// ```
/// Machine numerators use the shared six-significant-digit display
/// conversion, retaining their decimal point even when rounding to an integer.
fn numerator_box_lines(e: &Expr) -> Vec<String> {
  if matches!(e, Expr::Real(_)) {
    let shown = expr_to_string(&crate::to_display_precision(e));
    if let Some((mantissa, exponent)) = shown.split_once("*^") {
      let baseline = format!("{mantissa} 10");
      return vec![
        format!("{}{exponent}", " ".repeat(baseline.len())),
        baseline,
      ];
    }
    return vec![shown];
  }
  if let Expr::FunctionCall { name, args } = e
    && name == "Rational"
    && args.len() == 2
    && let (Expr::Integer(n), Expr::Integer(d)) = (&args[0], &args[1])
  {
    let neg = *n < 0;
    let ns = n.abs().to_string();
    let ds = d.to_string();
    let w = ns.len().max(ds.len());
    let center =
      |s: &str| -> String { format!("{}{}", " ".repeat((w - s.len()) / 2), s) };
    if neg {
      return vec![
        format!("  {}", center(&ns)),
        format!("-({})", "-".repeat(w)),
        format!("  {}", center(&ds)),
      ];
    }
    return vec![center(&ns), "-".repeat(w), center(&ds)];
  }
  vec![expr_to_string(e)]
}

/// Like `format_infy_fraction_2d`, but the numerator may span several
/// lines (a stacked-fraction box). The block is centered over the main
/// fraction bar, whose width is the wider of the block and denominator.
fn format_infy_fraction_2d_block(
  prefix: &str,
  num_lines: &[String],
  denom: &str,
) -> String {
  let base_lead = prefix.len();
  let block_w = num_lines
    .iter()
    .map(|l| l.chars().count())
    .max()
    .unwrap_or(0);
  let width = block_w.max(denom.chars().count());
  let dashes = "-".repeat(width);
  let block_off = base_lead + (width - block_w) / 2;
  let denom_pad = base_lead + (width - denom.chars().count()) / 2;
  let mut out = String::new();
  for l in num_lines {
    out.push_str(&" ".repeat(block_off));
    out.push_str(l);
    out.push('\n');
  }
  out.push_str(prefix);
  out.push_str(&dashes);
  out.push_str(" encountered.\n");
  out.push_str(&" ".repeat(denom_pad));
  out.push_str(denom);
  out
}

/// Check if an expression represents an infinite quantity
fn is_infinity_like(expr: &Expr) -> bool {
  match expr {
    Expr::Identifier(name) => name == "Infinity" || name == "ComplexInfinity",
    Expr::FunctionCall { name, .. } => name == "DirectedInfinity",
    Expr::UnaryOp {
      op: UnaryOperator::Minus,
      operand,
    } => matches!(operand.as_ref(), Expr::Identifier(n) if n == "Infinity"),
    _ => false,
  }
}

/// Render a `num/denom` "Infinite/Indeterminate expression" warning in
/// wolframscript's 2D layout, e.g. `Divide[5, 0]` produces:
///
/// ```text
///                                   5
/// Divide::infy: Infinite expression - encountered.
///                                   0
/// ```
///
/// `prefix` is the full leading text up to (and including) the trailing space
/// before the box, e.g. `"Power::infy: Infinite expression "`. The numerator
/// and denominator are centered within a box whose width is the longer of the
/// two, and the dash run spans that width.
fn format_infy_fraction_2d(prefix: &str, num: &str, denom: &str) -> String {
  let base_lead = prefix.len();
  let width = num.chars().count().max(denom.chars().count());
  let dashes = "-".repeat(width);
  let num_pad = base_lead + (width - num.chars().count()) / 2;
  let denom_pad = base_lead + (width - denom.chars().count()) / 2;
  format!(
    "{}{}\n{}{} encountered.\n{}{}",
    " ".repeat(num_pad),
    num,
    prefix,
    dashes,
    " ".repeat(denom_pad),
    denom,
  )
}

/// How messages show the machine complex zero.
const MACHINE_COMPLEX_ZERO: &str = "0. + 0. I";

/// A number as a message shows it: `-1. + 1. I`, `-(3/2)`.
fn output_number_text(e: &Expr) -> String {
  let text =
    expr_to_string(&crate::to_display_precision(e)).replace("*I", " I");
  match (e, text.strip_prefix('-')) {
    (Expr::FunctionCall { name, .. }, Some(magnitude))
      if name == "Rational" =>
    {
      format!("-({magnitude})")
    }
    _ => text,
  }
}

/// Whether `e` is the machine complex number `0. + 0.*I`.
fn is_machine_complex_zero(e: &Expr) -> bool {
  !matches!(e, Expr::Real(_) | Expr::Integer(_))
    && super::numeric_utils::machine_complex_parts(e) == Some((0.0, 0.0))
}

/// Result of dividing a value by zero in the shared `/`-operator / Divide path.
/// wolframscript treats `x/0` as `x*(1/0)`, so it emits the Power::infy message
/// for the reciprocal `1/0` sub-expression (rendered as a 2D fraction) and
/// returns ComplexInfinity — or Indeterminate for `0/0`, with an additional
/// Infinity::indet message naming the dividend (`0` or `0.`).
fn divide_by_zero_result(a: &Expr, divisor: &Expr) -> Expr {
  // A machine zero divisor shows as `0.` under the fraction bar.
  let zero = if is_machine_complex_zero(divisor) {
    MACHINE_COMPLEX_ZERO
  } else if contains_real(divisor) {
    "0."
  } else {
    "0"
  };
  crate::emit_message(&format_infy_fraction_2d(
    "Power::infy: Infinite expression ",
    "1",
    zero,
  ));
  let zero_dividend = match a {
    Expr::Integer(0) => Some("0".to_string()),
    Expr::Real(z) if *z == 0.0 => Some("0.".to_string()),
    _ if is_machine_complex_zero(a) => {
      Some(format!("({MACHINE_COMPLEX_ZERO})"))
    }
    _ => None,
  };
  if let Some(zero) = zero_dividend {
    crate::emit_message(&format!(
      "Infinity::indet: Indeterminate expression {zero} ComplexInfinity \
       encountered."
    ));
    return id_expr("Indeterminate");
  }
  if matches!(a, Expr::Identifier(name) if name == "Indeterminate") {
    return a.clone();
  }
  id_expr("ComplexInfinity")
}

/// Helper for division of two arguments
/// Machine value of `x / b` for an exact symbolic divisor `b` carrying
/// numeric content, following wolframscript's fold: the divisor's integer
/// and rational factors combine with its denominator into ONE exact
/// rational whose machine value multiplies `x` first, and each remaining
/// symbolic factor contributes a reciprocal — 19.6/((145*(63+Pi))/86) is
/// (19.6*N[86/145])*(1/N[63+Pi]). None when `b` has no symbolic factor or
/// no numeric content to fold (those keep the plain reciprocal path), or
/// when the exact fraction overflows.
fn real_over_exact_quotient(x: f64, b: &Expr) -> Option<f64> {
  use crate::functions::polynomial_ast::together::{
    extract_num_den, flatten_times_args,
  };
  let (bn, bd) = extract_num_den(b);
  let frac_of = |e: &Expr| -> Option<(i128, i128)> {
    match e {
      Expr::Integer(n) => Some((*n, 1)),
      Expr::FunctionCall { name, args }
        if name == "Rational" && args.len() == 2 =>
      {
        if let (Expr::Integer(p), Expr::Integer(q)) = (&args[0], &args[1]) {
          Some((*p, *q))
        } else {
          None
        }
      }
      _ => None,
    }
  };
  // Dividing by n/d with a rational n multiplies by its exact reciprocal
  // first, then by the symbolic denominator. Rounding n/d and inverting
  // that machine value introduces an extra rounding step.
  if let Some((n, d)) = frac_of(&bn)
    && n != 0
    && frac_of(&bd).is_none()
  {
    return Some(x * (d as f64 / n as f64) * try_eval_to_f64(&bd)?);
  }
  let (bd_n, bd_d) = frac_of(&bd)?;
  let mut num_n: i128 = 1;
  let mut num_d: i128 = 1;
  let mut syms: Vec<Expr> = Vec::new();
  for f in flatten_times_args(std::slice::from_ref(&bn)) {
    match frac_of(&f) {
      Some((p, q)) => {
        num_n = num_n.checked_mul(p)?;
        num_d = num_d.checked_mul(q)?;
      }
      None => syms.push(f),
    }
  }
  if syms.is_empty() || num_n == 0 {
    return None;
  }
  // 1/b = (bd/1) * (num_d/num_n) * (1/S): fold the exact rational.
  let r_n = bd_n.checked_mul(num_d)?;
  let r_d = bd_d.checked_mul(num_n)?;
  if r_n == 1 && r_d == 1 {
    return None;
  }
  let r = (r_n as f64) / (r_d as f64);
  let mut s = 1.0f64;
  for f in &syms {
    s *= try_eval_to_f64(f)?;
  }
  if s == 0.0 {
    return None;
  }
  Some(x * r * (1.0 / s))
}

pub fn divide_two(a: &Expr, b: &Expr) -> Result<Expr, InterpreterError> {
  // A machine-complex divisor (the elements of a complex matrix quotient)
  // divides directly.
  if let Some(quotient) =
    super::fast_machine_complex_binop(BinaryOperator::Divide, a, b)
  {
    return Ok(quotient);
  }
  // 0 / expr → 0 (Real if either operand is Real, else Integer).
  let b_is_zero =
    matches!(b, Expr::Integer(0)) || matches!(b, Expr::Real(z) if *z == 0.0);
  if !b_is_zero {
    let a_is_int_zero = matches!(a, Expr::Integer(0));
    let a_is_real_zero = matches!(a, Expr::Real(f) if *f == 0.0);
    if a_is_int_zero || a_is_real_zero {
      // Promote to Real(0.) when either side carries a Real anywhere in the
      // expression — including symbolic mixtures like `Times[-4., a]` from
      // an Inverse over a matrix with Real entries. Without this, a Real
      // determinant divided into an Integer-zero cofactor produced
      // Integer(0) and broke Wolfram-canonical Real-promotion.
      // (Only machine reals: `0/2.`20` is the exact 0.)
      let either_real = a_is_real_zero
        || crate::functions::math_ast::jacobi::contains_machine_real(b);
      return Ok(if either_real {
        Expr::Real(0.0)
      } else {
        Expr::Integer(0)
      });
    }
  }

  if is_machine_complex_zero(b) {
    return Ok(divide_by_zero_result(a, b));
  }

  // Infinity / Infinity → Indeterminate (the indeterminate 0 Infinity form)
  if is_infinity_like(a) && is_infinity_like(b) {
    crate::emit_message(
      "Infinity::indet: Indeterminate expression 0 Infinity encountered.",
    );
    return Ok(id_expr("Indeterminate"));
  }

  // Finite / infinity is zero with the numerator's numeric type.
  // Delegate contagion (including machine complex zero) to Times.
  if is_infinity_like(b) && !is_infinity_like(a) {
    return times_ast(&[Expr::Integer(0), a.clone()]);
  }

  // Infinity / positive_finite → Infinity. Wolfram absorbs any
  // known-positive scalar divisor; if we can prove the divisor is
  // positive (numeric, named constants like Pi/E, or Log[c>1]), the
  // result is Infinity. Negative divisors flip to -Infinity.
  fn is_known_positive_local(e: &Expr) -> Option<bool> {
    match e {
      Expr::Integer(n) => Some(*n > 0),
      Expr::Real(f) => Some(*f > 0.0),
      Expr::Constant(c) => match c.as_str() {
        "Pi" | "E" | "Degree" => Some(true),
        _ => None,
      },
      Expr::FunctionCall { name, args }
        if name == "Rational" && args.len() == 2 =>
      {
        if let (Expr::Integer(n), Expr::Integer(d)) = (&args[0], &args[1]) {
          Some((*n > 0 && *d > 0) || (*n < 0 && *d < 0))
        } else {
          None
        }
      }
      Expr::FunctionCall { name, args } if name == "Log" && args.len() == 1 => {
        match &args[0] {
          Expr::Integer(n) => Some(*n > 1),
          Expr::Real(f) => Some(*f > 1.0),
          Expr::Constant(c) if c == "E" || c == "Pi" => Some(true),
          _ => None,
        }
      }
      _ => None,
    }
  }
  if is_infinity_like(a) && !is_infinity_like(b) && !b_is_zero {
    if let Some(true) = is_known_positive_local(b) {
      return Ok(a.clone());
    }
    if let Some(false) = is_known_positive_local(b) {
      // A negative divisor reverses directed infinities, while an
      // undirected ComplexInfinity keeps its lack of direction.
      return times_ast(&[Expr::Integer(-1), a.clone()]);
    }
  }

  // A time-series operand keeps the series, combining the values.
  if let Some(result) = crate::functions::timeseries_ast::try_series_arithmetic(
    "Divide",
    &[a.clone(), b.clone()],
  ) {
    return Ok(result);
  }

  if let Some(result) =
    crate::functions::linear_algebra_ast::structured_matrix_call(
      "Divide",
      &[a.clone(), b.clone()],
    )
  {
    return result;
  }

  // A SparseArray dividend/divisor divides elementwise and stays sparse.
  if let Some(result) =
    crate::functions::list_helpers_ast::try_sparse_array_divide(a, b)
  {
    return Ok(result);
  }

  // Handle Quantity division
  if let Some(result) =
    crate::functions::quantity_ast::try_quantity_divide(a, b)
  {
    return result;
  }

  // Handle Interval division
  if let Some(result) =
    crate::functions::interval_ast::try_interval_divide(a, b)
  {
    return result;
  }

  // expr / 1 → expr
  if matches!(b, Expr::Integer(1)) {
    return Ok(a.clone());
  }

  // x / 0 → ComplexInfinity (or Indeterminate for 0/0), for any dividend type
  // (Integer, Real, Rational, symbolic). Handled uniformly here so reals no
  // longer raise a hard "Division by zero" error.
  if b_is_zero {
    return Ok(divide_by_zero_result(a, b));
  }

  // For two integers, keep as Rational (fraction)
  if let (Expr::Integer(numer), Expr::Integer(denom)) = (a, b) {
    return Ok(make_rational(*numer, *denom));
  }

  // For BigInteger / BigInteger (or mixed Integer/BigInteger), reduce by GCD
  {
    let a_big = expr_to_bigint(a);
    let b_big = expr_to_bigint(b);
    if let (Some(numer), Some(denom)) = (a_big, b_big) {
      use num_traits::Zero;
      if denom.is_zero() {
        return Ok(divide_by_zero_result(a, b));
      }
      let (rn, rd) = rat_reduce_bigint(&numer, &denom);
      if rd == BigInt::from(1) {
        return Ok(bigint_to_expr(rn));
      }
      return Ok(call(
        "Rational",
        vec![bigint_to_expr(rn), bigint_to_expr(rd)],
      ));
    }
  }

  // (n * expr) / d with integers n, d: the product with n/d, through
  // times_ast so the result is canonical (2 Sqrt[5]/5 → 2/Sqrt[5]).
  if let Expr::Integer(d) = b
    && *d != 0
  {
    let factors: Option<Vec<Expr>> = match a {
      Expr::BinaryOp {
        op: BinaryOperator::Times,
        left,
        right,
      } if matches!(left.as_ref(), Expr::Integer(_))
        || matches!(right.as_ref(), Expr::Integer(_)) =>
      {
        Some(vec![(**left).clone(), (**right).clone()])
      }
      Expr::FunctionCall { name, args: targs }
        if name == "Times"
          && targs.iter().any(|t| matches!(t, Expr::Integer(_))) =>
      {
        Some(targs.to_vec())
      }
      _ => None,
    };
    if let Some(mut factors) = factors {
      factors.push(make_rational(1, *d));
      return times_ast(&factors);
    }
  }

  // n / Sqrt[m] → delegate to times_ast so coefficient combining works
  // E.g. 2/Sqrt[2] → Sqrt[2], 4/Sqrt[2] → 2*Sqrt[2]
  // Skip for |n|<=1 since 1/Sqrt[m] is already the canonical display form
  if let Expr::Integer(n) = a
    && n.unsigned_abs() > 1
    && is_sqrt(b).is_some()
    && matches!(is_sqrt(b).unwrap(), Expr::Integer(m) if *m > 0)
  {
    let b_inv = pow2(b.clone(), Expr::Integer(-1));
    return times_ast(&[Expr::Integer(*n), b_inv]);
  }

  // A radical (or c times one) over an integer: times_ast owns the
  // coefficient-into-radical merge (Sqrt[6]/2 → Sqrt[3/2], Sqrt[15/11]/3 →
  // Sqrt[5/33]) and keeps the sign of a negative divisor (Sqrt[2]/(-1) is
  // -Sqrt[2]; a former Sqrt[n/d^2] shortcut dropped it).
  if let Expr::Integer(d) = b
    && *d != 0
  {
    let is_radical = |e: &Expr| {
      is_sqrt(e).is_some_and(|r| {
        matches!(r, Expr::Integer(n) if *n > 0)
          || matches!(r, Expr::FunctionCall { name, args }
            if name == "Rational" && args.len() == 2
              && matches!(&args[0], Expr::Integer(p) if *p > 0))
      })
    };
    let coefficient_times_radical = matches!(a, Expr::FunctionCall { name, args: targs }
      if name == "Times" && targs.len() == 2
        && (matches!(&targs[0], Expr::Integer(_))
          || matches!(&targs[0], Expr::FunctionCall { name: rn, .. } if rn == "Rational"))
        && is_radical(&targs[1]));
    if is_radical(a) || coefficient_times_radical {
      return times_ast(&[a.clone(), make_rational(1, *d)]);
    }
  }

  // Complex number division: (a + b*I) / integer → simplify
  if let Expr::Integer(d) = b
    && *d != 0
    && let Some(((re_n, re_d), (im_n, im_d))) = try_extract_complex_exact(a)
    && im_n != 0
  {
    // (re + im*I) / d = re/d + (im/d)*I
    let new_re_n = re_n;
    let new_re_d = re_d * *d;
    let new_im_n = im_n;
    let new_im_d = im_d * *d;
    return Ok(complex_rational_to_expr(
      new_re_n, new_re_d, new_im_n, new_im_d,
    ));
  }

  // Complex / complex division: (a + b*I) / (c + d*I)
  // Multiply by conjugate: ((a+bi)(c-di)) / (c² + d²)
  if let (Some(((an, ad), (bn, bd))), Some(((cn, cd), (dn, dd)))) =
    (try_extract_complex_exact(a), try_extract_complex_exact(b))
  {
    // Only proceed if denominator has nonzero imaginary part
    if dn != 0 {
      // Compute denominator magnitude squared: c² + d² (as rational)
      // |denom|² = (cn/cd)² + (dn/dd)² = (cn²·dd² + dn²·cd²) / (cd²·dd²)
      if let (Some(cn2), Some(cd2), Some(dn2), Some(dd2)) = (
        cn.checked_mul(cn),
        cd.checked_mul(cd),
        dn.checked_mul(dn),
        dd.checked_mul(dd),
      ) && let (Some(t1), Some(t2), Some(mag_den)) = (
        cn2.checked_mul(dd2),
        dn2.checked_mul(cd2),
        cd2.checked_mul(dd2),
      ) && let Some(mag_num) = t1.checked_add(t2)
        && mag_num != 0
      {
        // Real part of result: (an·cn·bd·dd + bn·dn·ad·cd) / (ad·bd·mag)
        // Actually, let's compute properly:
        // num_real = (an/ad)*(cn/cd) + (bn/bd)*(dn/dd)
        //          = (an*cn*bd*dd + bn*dn*ad*cd) / (ad*cd*bd*dd)
        // num_imag = (bn/bd)*(cn/cd) - (an/ad)*(dn/dd)
        //          = (bn*cn*ad*dd - an*dn*bd*cd) / (ad*cd*bd*dd)
        // result = (num_real + num_imag*I) / (mag_num / mag_den)
        //        = (num_real * mag_den + num_imag * mag_den * I) / (common_den * mag_num)
        if let (Some(nr1), Some(nr2)) = (
          an.checked_mul(cn)
            .and_then(|v| v.checked_mul(bd))
            .and_then(|v| v.checked_mul(dd)),
          bn.checked_mul(dn)
            .and_then(|v| v.checked_mul(ad))
            .and_then(|v| v.checked_mul(cd)),
        ) && let (Some(ni1), Some(ni2)) = (
          bn.checked_mul(cn)
            .and_then(|v| v.checked_mul(ad))
            .and_then(|v| v.checked_mul(dd)),
          an.checked_mul(dn)
            .and_then(|v| v.checked_mul(bd))
            .and_then(|v| v.checked_mul(cd)),
        ) && let (Some(num_re), Some(num_im)) =
          (nr1.checked_add(nr2), ni1.checked_sub(ni2))
        {
          let common_den = ad
            .checked_mul(cd)
            .and_then(|v| v.checked_mul(bd))
            .and_then(|v| v.checked_mul(dd));
          if let Some(cden) = common_den {
            // result = (num_re / cden + num_im / cden * I) / (mag_num / mag_den)
            //        = (num_re * mag_den) / (cden * mag_num) + (num_im * mag_den) / (cden * mag_num) * I
            if let (Some(final_re_n), Some(final_im_n), Some(final_den)) = (
              num_re.checked_mul(mag_den),
              num_im.checked_mul(mag_den),
              cden.checked_mul(mag_num),
            ) {
              return Ok(complex_rational_to_expr(
                final_re_n, final_den, final_im_n, final_den,
              ));
            }
          }
        }
      }
    }
  }

  // The same quotient once a part passes i128 (BigInteger parts, or an
  // overflowing intermediate product — repeated Newton steps on an exact
  // complex grid point get there in a few iterations).
  if let (Some(x), Some(y)) = (
    try_extract_complex_exact_big(a),
    try_extract_complex_exact_big(b),
  ) && (!num_traits::Zero::is_zero(&x.1.0)
    || !num_traits::Zero::is_zero(&y.1.0))
    && let Some(q) = big_complex_div(&x, &y)
  {
    return Ok(big_complex_to_expr(&q));
  }

  // Exact rational division: Rational/Rational, Rational/Integer, Integer/Rational
  // (a_n/a_d) / (b_n/b_d) = (a_n * b_d) / (a_d * b_n)
  if let (Some((a_n, a_d)), Some((b_n, b_d))) =
    (try_as_rational(a), try_as_rational(b))
  {
    if let (Some(n), Some(d)) = (a_n.checked_mul(b_d), a_d.checked_mul(b_n)) {
      if d == 0 {
        // A zero rational divisor: same as x/0.
        return Ok(divide_by_zero_result(a, b));
      }
      return Ok(make_rational(n, d));
    }
    use num_traits::Zero;
    let numer = BigInt::from(a_n) * BigInt::from(b_d);
    let denom = BigInt::from(a_d) * BigInt::from(b_n);
    if denom.is_zero() {
      return Ok(divide_by_zero_result(a, b));
    }
    let (rn, rd) = rat_reduce_bigint(&numer, &denom);
    if rd == BigInt::from(1) {
      return Ok(bigint_to_expr(rn));
    }
    return Ok(call(
      "Rational",
      vec![bigint_to_expr(rn), bigint_to_expr(rd)],
    ));
  }

  // A machine real over (or under) an arbitrary-precision number outside the
  // machine range (an overflowed `Exp[1000.]`) cannot be divided in f64:
  // take the product with the reciprocal, which keeps the full range.
  if matches!(
    (a, b),
    (Expr::Real(_), Expr::BigFloat(..)) | (Expr::BigFloat(..), Expr::Real(_))
  ) && let Expr::BigFloat(digits, _) = if matches!(a, Expr::BigFloat(..)) {
    a
  } else {
    b
  } && !digits
    .parse::<f64>()
    .is_ok_and(|v| v.is_finite() && v != 0.0)
  {
    let reciprocal = power_two(b, &Expr::Integer(-1))?;
    return times_ast(&[a.clone(), reciprocal]);
  }

  // A subnormal machine divisor (an underflowed `Exp[-725.]`) has a
  // reciprocal past the machine range. Wolfram divides as
  // `Times[a, Power[b, -1]]`, so the reciprocal promotes to arbitrary
  // precision and the product comes back into range: `x/x` is `1.`, not
  // `Infinity`.
  if let Expr::Real(y) = b
    && *y != 0.0
    && y.is_finite()
    && (1.0 / y).is_infinite()
    && !matches!(a, Expr::Real(x) if !x.is_finite())
  {
    let reciprocal = power_two(b, &Expr::Integer(-1))?;
    if matches!(reciprocal, Expr::BigFloat(..)) {
      return times_ast(&[a.clone(), reciprocal]);
    }
  }

  // A quotient of machine reals past the machine range multiplies by the
  // reciprocal instead, whose product promotes to arbitrary precision (or,
  // below the range, reports General::munfl).
  if let (Expr::Real(x), Expr::Real(y)) = (a, b)
    && *y != 0.0
    && x.is_finite()
    && ((x / y).is_infinite()
      || (*x != 0.0 && (x / y).abs() < f64::MIN_POSITIVE))
  {
    let reciprocal = power_two(b, &Expr::Integer(-1))?;
    if matches!(reciprocal, Expr::Real(r) if r.is_finite()) {
      return times_ast(&[a.clone(), reciprocal]);
    }
  }

  // Fold an exact product's rational coefficient with the machine
  // reciprocal before rounding its symbolic factors, just as Times does.
  if matches!(b, Expr::Real(y) if *y != 0.0) && !contains_real(a) {
    let (_, den) =
      crate::functions::polynomial_ast::together::extract_num_den(a);
    let factors =
      crate::functions::polynomial_ast::together::flatten_times_args(
        std::slice::from_ref(a),
      );
    if expr_to_rational(&den).is_some()
      && factors.len() > 1
      && factors
        .iter()
        .any(|factor| expr_to_rational(factor).is_some())
    {
      let reciprocal = power_two(b, &Expr::Integer(-1))?;
      return times_ast(&[a.clone(), reciprocal]);
    }
  }

  // For reals, perform floating-point division
  // Use try_eval_to_f64 when at least one operand is Real to handle constants like Pi/4.0
  let has_real = matches!(a, Expr::Real(_)) || matches!(b, Expr::Real(_));
  let eval_fn = if has_real {
    |e: &Expr| try_eval_to_f64(e)
  } else {
    |e: &Expr| expr_to_num(e)
  };
  if let (Some(x), Some(y)) = (eval_fn(a), eval_fn(b)) {
    if y == 0.0 {
      Ok(divide_by_zero_result(a, b))
    } else {
      // Wolfram evaluates division a/b as Times[a, Power[b, -1]], so the
      // product is taken with the reciprocal rounded to a machine real:
      // `x/10` with `x = 7.` is `7. * 0.1 = 0.7000000000000001`, one ULP
      // from the direct division (only `Divide[x, 10]` divides directly).
      // An exact denominator's reciprocal is the exact rational 1/b, rounded
      // once. An inexact denominator — a machine Real, or an irrational
      // constant like Pi or Sqrt[2] — has its reciprocal rounded the same way
      // (e.g. 15.9/Pi, 13.52.../84.75...).
      let exact_reciprocal = match b {
        Expr::Integer(n) => Some(1.0 / *n as f64),
        Expr::FunctionCall { name, args }
          if name == "Rational" && args.len() == 2 =>
        {
          match (&args[0], &args[1]) {
            (Expr::Integer(p), Expr::Integer(q)) => Some(*q as f64 / *p as f64),
            _ => None,
          }
        }
        _ => None,
      };
      if let Some(r) = exact_reciprocal {
        let q = x * r;
        // Past the machine range the product with the exact reciprocal
        // promotes to arbitrary precision (or reports General::munfl).
        if x.is_finite()
          && (q.is_infinite() || (x != 0.0 && q.abs() < f64::MIN_POSITIVE))
        {
          let reciprocal = power_two(b, &Expr::Integer(-1))?;
          return times_ast(&[a.clone(), reciprocal]);
        }
        Ok(Expr::Real(q))
      } else if matches!(a, Expr::Real(_))
        && !contains_real(b)
        && let Some(r) = real_over_exact_quotient(x, b)
      {
        // A machine-Real dividend over an EXACT symbolic quotient folds
        // the divisor's numeric content into one exact rational and
        // multiplies through left-to-right:
        // 19.6/((145*(63+Pi))/86) is (19.6*N[86/145])*(1/N[63+Pi]) =
        // 0.17575669287388962, matching wolframscript (differential
        // fuzzer, seed 14911319143061223866; wolframscript-verified).
        Ok(Expr::Real(r))
      } else {
        // An exact QUOTIENT dividend folds its symbolic denominator with
        // the machine divisor and divides ONCE:
        // ((42+Pi)/(Pi-10))/(-92.7) is N[42+Pi]/(N[Pi-10]*(-92.7)) =
        // 0.07100253709778288, never the reciprocal-multiply ...287.
        // Non-quotient dividends keep the reciprocal path (Sqrt[2]/1.8,
        // 37/1.8 land one ULP from the direct division, matching
        // wolframscript). Differential fuzzer, seed
        // 15033838239546199922; wolframscript-verified.
        if matches!(b, Expr::Real(_)) {
          let (p, q) =
            crate::functions::polynomial_ast::together::extract_num_den(a);
          let q_is_number = matches!(
            &q,
            Expr::Integer(_) | Expr::Real(_) | Expr::BigInteger(_)
          ) || matches!(&q, Expr::FunctionCall { name, .. } if name == "Rational");
          if !q_is_number
            && let (Some(xp), Some(xq)) =
              (try_eval_to_f64(&p), try_eval_to_f64(&q))
            && xq != 0.0
          {
            return Ok(Expr::Real(xp / (xq * y)));
          }
        }
        Ok(Expr::Real(x * (1.0 / y)))
      }
    }
  } else {
    // Indeterminate does not cancel against itself: Indeterminate /
    // Indeterminate stays Indeterminate, not 1.
    if matches!(a, Expr::Identifier(s) if s == "Indeterminate")
      || matches!(b, Expr::Identifier(s) if s == "Indeterminate")
    {
      return Ok(id_expr("Indeterminate"));
    }

    // x / x → 1 for identical symbolic expressions (compared structurally:
    // printing both on every division was the cost of dividing big
    // symbolic matrices). An inexact number, or a product with one, divides
    // numerically: `0.75`10/0.75`10` is `1.`9.699`, `(1.5 y)/(1.5 y)` is
    // `1.`.
    // A quotient of arbitrary-precision numbers divides in one step: the
    // reciprocal rounded on its own showed in the last digit
    // (`0.75`10/0.75`10` was `1.000…001`).
    if matches!(b, Expr::BigFloat(..))
      && is_bigfloat_evaluable_factor(a)
      && is_bigfloat_evaluable_factor(b)
      && !matches!(a, Expr::Real(_))
      && !is_big_zero(b)
      && let Ok(quotient) = bigfloat_times(&[
        a.clone(),
        Expr::FunctionCall {
          name: "Power".to_string(),
          args: vec![b.clone(), Expr::Integer(-1)].into(),
        },
      ])
    {
      return Ok(quotient);
    }
    let inexact_factor = |e: &Expr| match e {
      Expr::Real(_) | Expr::BigFloat(..) => true,
      Expr::FunctionCall { name, args } if name == "Times" => args
        .iter()
        .any(|f| matches!(f, Expr::Real(_) | Expr::BigFloat(..))),
      Expr::BinaryOp {
        op: BinaryOperator::Times,
        left,
        right,
      } => [left, right]
        .iter()
        .any(|f| matches!(f.as_ref(), Expr::Real(_) | Expr::BigFloat(..))),
      _ => false,
    };
    if !inexact_factor(a)
      && crate::evaluator::pattern_matching::expr_equal(a, b)
    {
      return Ok(Expr::Integer(1));
    }

    // Canonicalize: a/b → Times[a, Power[b, -1]]
    let den_inv = power_two(b, &Expr::Integer(-1))?;
    times_ast(&[a.clone(), den_inv])
  }
}

/// Rewrite `Times[Rational[-1, d], sum]` into `Times[Rational[1, d], -sum]`
/// (each term negated); anything else passes through unchanged.
///
/// A numeric factor whose numerator is exactly `-1` carries its sign into the
/// sum in Wolfram — `-(1/5)*(1 - 2 x)` is `Times[Rational[1, 5], Plus[-1,
/// 2 x]]` — while any other negative coefficient stays where it is
/// (`-3*(1 - 2 x)` and `-(3/5)*(1 - 2 x)` keep theirs). A product with more
/// than the two factors is left alone, which is what keeps the `Rational[-1,
/// 2]` in a normal distribution's PDF where the sum sits inside a `Power`.
fn flip_unit_negative_rational_product(expr: Expr) -> Expr {
  let is_additive = |e: &Expr| {
    matches!(e, Expr::FunctionCall { name, .. } if name == "Plus")
      || matches!(
        e,
        Expr::BinaryOp {
          op: BinaryOperator::Plus | BinaryOperator::Minus,
          ..
        }
      )
  };
  let Expr::FunctionCall { name, args } = &expr else {
    return expr;
  };
  if name != "Times" || args.len() != 2 {
    return expr;
  }
  let Expr::FunctionCall {
    name: cname,
    args: cargs,
  } = &args[0]
  else {
    return expr;
  };
  if cname != "Rational"
    || cargs.len() != 2
    || !matches!(&cargs[0], Expr::Integer(-1))
  {
    return expr;
  }
  let Expr::Integer(cd) = &cargs[1] else {
    return expr;
  };
  if !is_additive(&args[1]) {
    return expr;
  }
  let Ok(negated) = times_ast_inner(&[Expr::Integer(-1), args[1].clone()])
  else {
    return expr;
  };
  if !is_additive(&negated) {
    return expr;
  }
  times(vec![make_rational(1, *cd), negated])
}

/// Build the canonical form of `a / b` structurally (without evaluation).
/// Returns `Times[a, Power[b, -1]]` as a FunctionCall.
/// Use this when constructing symbolic results; for evaluated division use `divide_two`.
pub fn make_divide(a: Expr, b: Expr) -> Expr {
  // a / 1 → a
  if matches!(&b, Expr::Integer(1)) {
    return a;
  }
  // 0 / b → 0
  if matches!(&a, Expr::Integer(0)) {
    return Expr::Integer(0);
  }
  // 1 / b → Power[b, -1]
  if matches!(&a, Expr::Integer(1)) {
    // 1 / (c * rest) → (1/c) * rest^(-1): the integer content shows as a
    // rational coefficient rather than staying inside the reciprocal base.
    // Wolfram never displays (2*(-1+2*x))^(-1); it is 1/(2*(-1+2*x)) — the
    // same form the evaluator yields for Power[c*rest, -1]. Cancel/Together
    // build this quotient directly (via make_divide) without re-evaluating,
    // so the split has to happen here.
    if let Expr::FunctionCall { name, args } = &b
      && name == "Times"
    {
      let mut int_prod: i128 = 1;
      let mut rest: Vec<Expr> = Vec::new();
      for f in args {
        match f {
          Expr::Integer(n) => int_prod = int_prod.saturating_mul(*n),
          other => rest.push(other.clone()),
        }
      }
      if int_prod != 0 && int_prod.unsigned_abs() != 1 && !rest.is_empty() {
        let rest_expr = if rest.len() == 1 {
          rest.remove(0)
        } else {
          times(rest)
        };
        let rest_inv = pow(rest_expr, Expr::Integer(-1));
        // Sign is carried on the rational's numerator (Rational[-1, |c|]).
        let coeff = call(
          "Rational",
          vec![
            Expr::Integer(int_prod.signum()),
            Expr::Integer(int_prod.abs()),
          ],
        );
        return times(vec![coeff, rest_inv]);
      }
    }
    return pow(b, Expr::Integer(-1));
  }
  let b_inv = pow(b, Expr::Integer(-1));
  // Flatten: if a is already Times, merge b_inv into its args
  if let Expr::FunctionCall { name, args } = &a
    && name == "Times"
  {
    let mut new_args = args.clone();
    new_args.push(b_inv);
    return Expr::FunctionCall {
      name: "Times".to_string(),
      args: new_args,
    };
  }
  times(vec![a, b_inv])
}

/// True iff `exp` is a numeric constant whose absolute value is strictly
/// less than 1. Used to decide whether `(a^p)^q` with Real `q` may combine
/// exponents under Wolfram's branch-safety rule.
pub fn inner_exp_abs_lt_one(exp: &Expr) -> bool {
  match exp {
    Expr::Integer(0) => true,
    Expr::Real(f) => f.abs() < 1.0,
    Expr::FunctionCall { name, args }
      if name == "Rational" && args.len() == 2 =>
    {
      if let (Expr::Integer(p), Expr::Integer(q)) = (&args[0], &args[1]) {
        *q != 0 && p.abs() < q.abs()
      } else {
        false
      }
    }
    _ => false,
  }
}

/// Power[a, b] - Exponentiation with list threading
/// The two-line `<tag>::indet` report wolframscript prints for an
/// indeterminate power: the exponent is set above the baseline where it would
/// be typeset, e.g. `0^0` gives
/// ```text
///                                         0
/// Power::indet: Indeterminate expression 0  encountered.
/// ```
pub(super) fn emit_power_indet(tag: &str, base: &str, exp: &str) {
  // A base that is not a single positive atom is parenthesized, the way it
  // would be typeset: `(-1)^Infinity`, not `-1^Infinity`.
  let needs_parens = !base.starts_with('(')
    && (base.starts_with('-')
      || base.contains(' ')
      || base.contains('+')
      || base.contains('*')
      || base.contains('/'));
  let base = if needs_parens {
    format!("({base})")
  } else {
    base.to_string()
  };
  let prefix = format!("{tag}::indet: Indeterminate expression ");
  let width = prefix.len() + base.len() + exp.len();
  crate::emit_message(&format!(
    "{exp:>width$}\n{prefix}{base}{} encountered.",
    " ".repeat(exp.len())
  ));
}

/// The direction of an infinite expression: `Some(dir)` for a `DirectedInfinity`
/// with that direction (`Infinity` is 1, `-Infinity` is -1), `None` for
/// `ComplexInfinity` (an infinity of unknown direction), and no result at all
/// for a finite expression.
pub(crate) fn infinity_direction(expr: &Expr) -> Option<Option<Expr>> {
  if matches!(expr, Expr::Identifier(n) | Expr::Constant(n) if n == "Infinity")
  {
    return Some(Some(Expr::Integer(1)));
  }
  if is_neg_infinity(expr) {
    return Some(Some(Expr::Integer(-1)));
  }
  if matches!(expr, Expr::Identifier(n) if n == "ComplexInfinity") {
    return Some(None);
  }
  match expr {
    Expr::FunctionCall { name, args } if name == "DirectedInfinity" => {
      match args.len() {
        0 => Some(None),
        1 => Some(Some(args[0].clone())),
        _ => None,
      }
    }
    _ => None,
  }
}

/// `base^exp` when either side is infinite, following wolframscript:
///
/// * an infinite base with a finite exponent `p` raises its direction,
///   `DirectedInfinity[d]^p` = `DirectedInfinity[d^p]` for real `p > 0` and `0`
///   for real `p < 0`; a genuinely complex `p` gives `Indeterminate` when it is
///   purely imaginary and `ComplexInfinity` / `0` as its real part is positive /
///   negative;
/// * a finite base with an infinite exponent depends on the modulus: `|z| > 1`
///   diverges (to `Infinity` for a positive real `z`, else `ComplexInfinity`),
///   `|z| < 1` vanishes, and any unit-modulus base (including `1`) is
///   `Indeterminate`; a negative exponent direction swaps the two divergent
///   cases;
/// * both infinite gives `ComplexInfinity` for a positive and `0` for a
///   negative exponent direction.
fn infinite_power(base: &Expr, exp: &Expr) -> Option<Expr> {
  let complex_inf = || id_expr("ComplexInfinity");
  let indet = || id_expr("Indeterminate");
  let directed = |dir: Expr| {
    crate::evaluator::evaluate_expr_to_expr(&call1("DirectedInfinity", dir))
      .ok()
  };
  let base_dir = infinity_direction(base);
  let exp_dir = infinity_direction(exp);

  // Both sides infinite: only the exponent's direction matters.
  if base_dir.is_some() && exp_dir.is_some() {
    return match exp_dir? {
      Some(d) => match try_eval_to_f64(&d) {
        Some(v) if v > 0.0 => Some(complex_inf()),
        Some(v) if v < 0.0 => Some(Expr::Integer(0)),
        _ => None,
      },
      None => None,
    };
  }

  // An infinite power of something that is no number, or a symbolic power
  // of an infinity, has no value.
  let symbolic = |e: &Expr| !crate::functions::predicate_ast::is_numeric_q(e);
  if (exp_dir.is_some() && symbolic(base))
    || (base_dir.is_some() && symbolic(exp))
  {
    // A complex direction reads as `I Infinity` in the message text.
    let text = |e: &Expr| match e {
      Expr::FunctionCall { name, args }
        if name == "DirectedInfinity"
          && args.len() == 1
          && !matches!(args[0], Expr::Integer(1 | -1)) =>
      {
        let d = crate::syntax::expr_to_output(&args[0]);
        if d.contains(' ') {
          format!("({d}) Infinity")
        } else {
          format!("{d} Infinity")
        }
      }
      other => expr_to_string(other),
    };
    emit_power_indet("Infinity", &text(base), &text(exp));
    return Some(indet());
  }

  // Infinite base, finite exponent.
  if let Some(dir) = base_dir {
    let (re, im) = try_extract_complex_float(exp)?;
    if im != 0.0 {
      if re == 0.0 {
        emit_power_indet(
          "Infinity",
          &expr_to_string(base),
          &crate::syntax::expr_to_message_form(exp),
        );
        return Some(indet());
      }
      return Some(if re > 0.0 {
        complex_inf()
      } else {
        Expr::Integer(0)
      });
    }
    if re < 0.0 {
      return Some(Expr::Integer(0));
    }
    if re == 0.0 {
      return None; // x^0 is handled (as Indeterminate) by the caller
    }
    return match dir {
      // ComplexInfinity keeps its unknown direction.
      None => Some(complex_inf()),
      Some(d) => directed(power_two(&d, exp).ok()?),
    };
  }

  // Finite base, infinite exponent.
  let dir = exp_dir?;
  // z^ComplexInfinity is handled by the caller.
  let d = dir.as_ref()?;
  let sign = match try_eval_to_f64(d) {
    Some(v) if v > 0.0 => 1.0,
    Some(v) if v < 0.0 => -1.0,
    // A complex exponent direction is left alone.
    _ => return None,
  };
  // A real numeric constant the complex extractor does not know
  // (`GoldenRatio`, `EulerGamma`) is measured by its machine value.
  let (re, im) = try_extract_complex_float(base).or_else(|| {
    try_eval_to_f64(base)
      .filter(|v| v.is_finite())
      .map(|v| (v, 0.0))
  })?;
  let modulus = (re * re + im * im).sqrt();
  let positive_real = im == 0.0 && re > 0.0;
  if modulus == 0.0 {
    return Some(if sign > 0.0 {
      Expr::Integer(0)
    } else {
      complex_inf()
    });
  }
  // Every unit-modulus base — 1 included — is Indeterminate: the power keeps
  // circling the unit circle without settling.
  if (modulus - 1.0).abs() < f64::EPSILON {
    emit_power_indet("Infinity", &expr_to_string(base), &expr_to_string(exp));
    return Some(indet());
  }
  let diverges = (modulus > 1.0) == (sign > 0.0);
  Some(if !diverges {
    Expr::Integer(0)
  } else if positive_real {
    id_expr("Infinity")
  } else {
    complex_inf()
  })
}

/// `(a + b I)^(c + d I)` in machine arithmetic, as `exp(w log z)` with
/// `log z = ln|z| + i arg(z)` (`z` nonzero). A part that is rounding noise
/// next to the result's size comes back as `0.`; the threshold is relative,
/// so `z^(-1/3)` of a huge `z` keeps its tiny parts.
pub(crate) fn machine_complex_powf(
  a: f64,
  b: f64,
  c: f64,
  d: f64,
) -> (f64, f64) {
  let ln_abs = a.hypot(b).ln();
  let arg_z = b.atan2(a);
  let re_exp = c * ln_abs - d * arg_z;
  let im_exp = d * ln_abs + c * arg_z;
  let mag = re_exp.exp();
  let re = mag * im_exp.cos();
  let im = mag * im_exp.sin();
  let re = if re.abs() < 1e-15 * mag { 0.0 } else { re };
  let im = if im.abs() < 1e-15 * mag { 0.0 } else { im };
  (re, im)
}

pub fn power_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  // Power[] = 1, Power[x] = x, and Power[a, b, c, ...] folds right-
  // associatively to a^(b^(c^...)) (e.g. Power[2, 3, 2] = 2^(3^2) = 512).
  match args.len() {
    0 => return Ok(Expr::Integer(1)),
    1 => return Ok(args[0].clone()),
    2 => {}
    _ => {
      let tail = power_ast(&args[1..])?;
      if matches!(&args[0], Expr::List(_)) || matches!(&tail, Expr::List(_)) {
        return thread_binary_over_lists(&[args[0].clone(), tail], power_two);
      }
      return power_two(&args[0], &tail);
    }
  }

  // Threading over lists and associations is Listable's: unequal lengths
  // report Thread::tdlen and keep the call, an association threads over its
  // values (`2^<|"a" -> 3|>` is `<|"a" -> 8|>`).
  if args
    .iter()
    .any(|a| matches!(a, Expr::List(_) | Expr::Association(_)))
    && let Some(threaded) =
      crate::evaluator::listable::thread_listable("Power", args)?
  {
    return Ok(threaded);
  }
  let has_list = args.iter().any(|a| matches!(a, Expr::List(_)));
  if has_list {
    return thread_binary_over_lists(args, power_two);
  }

  power_two(&args[0], &args[1])
}

/// The value of a literal real number as an `f64`, or `None` when the
/// expression is not one. Only used to size a power against `$MaxNumber`, so
/// an approximation — including an `inf` for a bignum past `f64`'s range — is
/// exactly what is wanted.
fn literal_real_f64(expr: &Expr) -> Option<f64> {
  match expr {
    Expr::Integer(n) => Some(*n as f64),
    Expr::BigInteger(n) => n.to_string().parse::<f64>().ok(),
    Expr::Real(f) => Some(*f),
    Expr::BigFloat(digits, _) => digits.parse::<f64>().ok(),
    Expr::FunctionCall { name, args }
      if name == "Rational" && args.len() == 2 =>
    {
      Some(literal_real_f64(&args[0])? / literal_real_f64(&args[1])?)
    }
    Expr::UnaryOp {
      op: UnaryOperator::Minus,
      operand,
    } => Some(-literal_real_f64(operand)?),
    _ => None,
  }
}

/// Claims the memory an exact power of a rational base will occupy before
/// it is built. Below `$MaxNumber` (see [`try_power_overflow`]) an exact
/// power can still need far more than the machine has — `2^(10^12)` has
/// 10^12 bits — and the allocator would abort the process. wolframscript
/// reports `General::nomem` there, or fires an enclosing
/// `MemoryConstrained`.
fn reserve_exact_power(
  base: &Expr,
  exp: &Expr,
) -> Result<(), InterpreterError> {
  // log2 of an integer's magnitude: from its f64 value where that is
  // finite, from its bit length past that.
  let log2_of = |e: &Expr| -> Option<f64> {
    match e {
      Expr::Integer(n) => Some((n.unsigned_abs() as f64).log2()),
      Expr::BigInteger(n) => Some(n.bits() as f64),
      _ => None,
    }
  };
  let base_bits = match base {
    Expr::Integer(_) | Expr::BigInteger(_) => log2_of(base),
    Expr::FunctionCall { name, args }
      if name == "Rational" && args.len() == 2 =>
    {
      log2_of(&args[0])
        .zip(log2_of(&args[1]))
        .map(|(p, q)| p.max(0.0) + q)
    }
    _ => None,
  };
  let (Some(base_bits), Some(e)) = (base_bits, literal_real_f64(exp)) else {
    return Ok(());
  };
  if !matches!(exp, Expr::Integer(_) | Expr::BigInteger(_))
    || base_bits.is_nan()
    || base_bits <= 0.0
  {
    return Ok(());
  }
  let bytes = (base_bits * e.abs()) / 8.0;
  // Small results are not worth the bookkeeping.
  if bytes < 1.0e6 {
    return Ok(());
  }
  crate::evaluator::resource_limits::reserve_memory(bytes as u128)
}

/// `Overflow[]`/`Underflow[]` for a numeric power whose magnitude leaves the
/// representable range, matching wolframscript's `$MaxNumber` of about
/// `1.605*10^1355718576299609` (and, by symmetry, `$MinNumber`).
fn try_power_overflow(base: &Expr, exp: &Expr) -> Option<Expr> {
  const MAX_LOG10: f64 = 1.3557185762996092e15;
  // The decimal magnitude of the base. An arbitrary-precision base may lie
  // outside the machine range, so it is read from its digit string.
  let log10_base = if let Expr::BigFloat(..) = base {
    let (mantissa, exponent) = scaled_parts(base)?;
    if mantissa == 0.0 {
      return None;
    }
    mantissa.abs().log10() + exponent as f64
  } else {
    let b = literal_real_f64(base)?;
    if b == 0.0 || !b.is_finite() {
      return None;
    }
    b.abs().log10()
  };
  let e = literal_real_f64(exp)?;
  if e.is_nan() {
    return None;
  }
  // `|b| == 1` never leaves the range however large the exponent — and with
  // an `inf` exponent that product is `NaN`, which the negated comparison
  // (rather than `<=`) correctly treats as "not an overflow".
  // An inexact power past Woxi's own arbitrary-precision range (see
  // MAX_BIGFLOAT_DECIMAL_EXPONENT) would overflow to infinity (a hard error
  // when printed) or flush to zero. An exact power stays exact.
  let inexact = |x: &Expr| matches!(x, Expr::Real(_) | Expr::BigFloat(..));
  let limit = if inexact(base) || inexact(exp) {
    crate::functions::math_ast::numerical::MAX_BIGFLOAT_DECIMAL_EXPONENT
  } else {
    MAX_LOG10
  };
  let magnitude = e * log10_base;
  #[allow(clippy::neg_cmp_op_on_partial_ord)]
  if !(magnitude.abs() > limit) {
    return None;
  }
  // A machine number this small is 0.
  if magnitude < 0.0
    && matches!((base, exp), (Expr::Real(_), _) | (_, Expr::Real(_)))
    && !matches!(base, Expr::BigFloat(..))
    && !matches!(exp, Expr::BigFloat(..))
  {
    super::trigonometric::emit_machine_underflow(&pow(
      base.clone(),
      exp.clone(),
    ));
    return Some(Expr::Real(0.0));
  }
  // The numerator and the denominator of a fraction overflow apart.
  if let Expr::FunctionCall { name, args } = base
    && name == "Rational"
    && let Some(Expr::Integer(numerator)) = args.first()
    && numerator.unsigned_abs() > 1
    && !inexact(exp)
    && e.abs() * (numerator.unsigned_abs() as f64).log10() > limit
  {
    crate::emit_message("General::ovfl: Overflow occurred in computation.");
    crate::emit_message("General::ovfl: Overflow occurred in computation.");
    return Some(call0("Overflow"));
  }
  let (head, message) = if magnitude > 0.0 {
    (
      "Overflow",
      "General::ovfl: Overflow occurred in computation.",
    )
  } else {
    (
      "Underflow",
      // (An exact power overflows in its denominator.)
      if inexact(base) || inexact(exp) {
        "General::unfl: Underflow occurred in computation."
      } else {
        "General::ovfl: Overflow occurred in computation."
      },
    )
  };
  crate::emit_message(message);
  Some(call0(head))
}

/// Helper for Power of two arguments
/// A machine complex power's value: a zero imaginary part stays as
/// `0.*I` (`(-1. + 0. I)^4` is `1. + 0.*I`), never an exact integer.
/// An arbitrary-precision zero (`0``15`, what a cancellation leaves).
fn is_big_zero(e: &Expr) -> bool {
  matches!(e, Expr::BigFloat(d, _)
    if crate::functions::math_ast::numeric_utils::bigfloat_digits_are_zero(d))
}

/// When `exp` is `Log[x]/Log[base]` (the evaluated form of `Log[base, x]`),
/// the `x` it takes the logarithm of.
fn log_quotient_for_base(base: &Expr, exp: &Expr) -> Option<Expr> {
  let factors: Vec<&Expr> = match exp {
    Expr::FunctionCall { name, args } if name == "Times" => {
      args.iter().collect()
    }
    Expr::BinaryOp {
      op: BinaryOperator::Times,
      left,
      right,
    } => vec![left.as_ref(), right.as_ref()],
    _ => return None,
  };
  // `Log[5/7]` evaluates to `-Log[7/5]`, so `Log[b, 5/7]` carries a
  // leading `-1`: the power is then the reciprocal of the log's argument.
  let (negated, factors) = match factors.as_slice() {
    [Expr::Integer(-1), rest @ ..] => (true, rest.to_vec()),
    _ => (false, factors),
  };
  if factors.len() != 2 {
    return None;
  }
  let log_arg = |e: &Expr| match e {
    Expr::FunctionCall { name, args } if name == "Log" && args.len() == 1 => {
      Some(args[0].clone())
    }
    _ => None,
  };
  let reciprocal_log_arg = |e: &Expr| match e {
    Expr::FunctionCall { name, args }
      if name == "Power"
        && args.len() == 2
        && matches!(args[1], Expr::Integer(-1)) =>
    {
      log_arg(&args[0])
    }
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      left,
      right,
    } if matches!(right.as_ref(), Expr::Integer(-1)) => log_arg(left),
    _ => None,
  };
  let same = |a: &Expr, b: &Expr| {
    crate::syntax::expr_to_string(a) == crate::syntax::expr_to_string(b)
  };
  for (num, den) in [(factors[0], factors[1]), (factors[1], factors[0])] {
    if let (Some(x), Some(b)) = (log_arg(num), reciprocal_log_arg(den))
      && same(&b, base)
    {
      if negated {
        return power_two(&x, &Expr::Integer(-1)).ok();
      }
      return Some(x);
    }
  }
  None
}

/// The arbitrary-precision real `c` of a purely imaginary `c I`.
fn bigfloat_imaginary_coefficient(e: &Expr) -> Option<&Expr> {
  let is_i = |x: &Expr| matches!(x, Expr::Identifier(n) if n == "I");
  let (a, b) = match e {
    Expr::FunctionCall { name, args } if name == "Times" && args.len() == 2 => {
      (&args[0], &args[1])
    }
    Expr::BinaryOp {
      op: BinaryOperator::Times,
      left,
      right,
    } => (left.as_ref(), right.as_ref()),
    _ => return None,
  };
  match (a, b) {
    (c @ Expr::BigFloat(..), i) | (i, c @ Expr::BigFloat(..)) if is_i(i) => {
      Some(c)
    }
    _ => None,
  }
}

/// How a zero-base power message shows its exponent: a number as it is,
/// an exact numeric expression (`I - Pi`) numericized to machine precision
/// (`-3.141592653589793 + 1.000000000000000 I`).
fn zero_power_message_exponent(exp: &Expr) -> String {
  // Anything but numbers and `I` (a constant, a function) makes it exact
  // numeric rather than a number.
  fn symbolic(e: &Expr) -> bool {
    match e {
      Expr::Identifier(n) | Expr::Constant(n) => n != "I",
      Expr::BinaryOp {
        op: BinaryOperator::Power,
        ..
      } => true,
      Expr::FunctionCall { name, .. }
        if !matches!(
          name.as_str(),
          "Rational" | "Complex" | "Times" | "Plus"
        ) =>
      {
        true
      }
      _ => crate::syntax::expr_children(e).iter().any(|c| symbolic(c)),
    }
  }
  if !symbolic(exp) || super::numeric_utils::contains_inexact_real(exp) {
    return crate::syntax::expr_to_message_form(exp);
  }
  crate::evaluator::evaluate_function_call_ast(
    "N",
    &[
      exp.clone(),
      Expr::Real(
        crate::functions::math_ast::numerical::MACHINE_PRECISION_DIGITS,
      ),
    ],
  )
  .and_then(|n| crate::functions::string_ast::to_string_ast(&[n]))
  .ok()
  .and_then(|s| match &s {
    Expr::String(s) => Some(s.clone()),
    _ => None,
  })
  .unwrap_or_else(|| expr_to_string(exp))
}

/// The machine coefficient `c` of an imaginary number `c I`.
fn machine_imaginary_coefficient(e: &Expr) -> Option<f64> {
  let is_i = |x: &Expr| matches!(x, Expr::Identifier(s) if s == "I");
  match e {
    Expr::FunctionCall { name, args }
      if name == "Times" && args.len() == 2 && is_i(&args[1]) =>
    {
      match &args[0] {
        Expr::Real(c) => Some(*c),
        _ => None,
      }
    }
    Expr::BinaryOp {
      op: BinaryOperator::Times,
      left,
      right,
    } if is_i(right) => match left.as_ref() {
      Expr::Real(c) => Some(*c),
      _ => None,
    },
    _ => None,
  }
}

/// A product with a negative numeric factor and a sum, its sign moved into
/// the rest of the product (which distributes it over a sum) so that a root
/// of it takes no imaginary unit: `-2 (-1 + x)` is `2 (1 - x)` under
/// `Sqrt`, and `Sqrt[-133 (-3 + Sqrt[5])]` is `Sqrt[133 (3 - Sqrt[5])]`.
/// `None` for any other base.
pub(crate) fn negative_content_into_sum(
  base: &Expr,
) -> Result<Option<Expr>, InterpreterError> {
  let Expr::FunctionCall {
    name,
    args: factors,
  } = base
  else {
    return Ok(None);
  };
  if name != "Times" || factors.len() < 2 {
    return Ok(None);
  }
  let Some(idx) = factors.iter().position(|f| match f {
    Expr::Integer(n) => *n <= -2,
    Expr::FunctionCall { name, args } if name == "Rational" => {
      args.len() == 2 && matches!(&args[0], Expr::Integer(p) if *p < 0)
    }
    _ => false,
  }) else {
    return Ok(None);
  };
  if !factors
    .iter()
    .any(|f| matches!(f, Expr::FunctionCall { name, .. } if name == "Plus"))
  {
    return Ok(None);
  }
  let magnitude = times_ast(&[Expr::Integer(-1), factors[idx].clone()])?;
  let mut rest = vec![Expr::Integer(-1)];
  rest.extend(
    factors
      .iter()
      .enumerate()
      .filter(|(i, _)| *i != idx)
      .map(|(_, f)| f.clone()),
  );
  let negated = times_ast(&rest)?;
  let flipped = times_ast(&[magnitude, negated])?;
  // The flip must settle: a product that still carries a negative number
  // stays as it is.
  let still_negative = matches!(&flipped, Expr::FunctionCall { name, args }
    if name == "Times"
      && args.iter().any(|a| matches!(a, Expr::Integer(n) if *n < 0)
        || matches!(a, Expr::FunctionCall { name, args }
          if name == "Rational"
            && matches!(args.first(), Some(Expr::Integer(p)) if *p < 0))));
  Ok((!still_negative).then_some(flipped))
}

/// `(r^e)^(p/q t)` for a rational number to a multiple of something that is
/// no rational number: every prime of the base takes its multiplicity into
/// the exponent, so `4^(n/2)` is `2^n` and `12^(n/3)` `2^((2 n)/3) 3^(n/3)`.
/// The sign of the base becomes a power of `I` in a square root, and else
/// goes with the primes that occur once. `None` when nothing changes.
fn split_rational_base(base: &Expr, exp: &Expr) -> Option<Vec<(Expr, Expr)>> {
  use super::numeric_utils::{contains_inexact_real, expr_to_rational};
  if !matches!(exp, Expr::FunctionCall { .. } | Expr::BinaryOp { .. }) {
    return None;
  }
  let (above, below) = match base {
    Expr::Integer(n) => (*n, 1),
    Expr::FunctionCall { name, .. } if name == "Rational" => {
      expr_to_rational(base)?
    }
    _ => return None,
  };
  if above == 0 {
    return None;
  }
  let (mut p, mut q) = (1i128, 1i128);
  let mut rest = Vec::new();
  for factor in
    crate::functions::polynomial_ast::collect_multiplicative_factors(exp)
  {
    match expr_to_rational(&factor) {
      Some((n, d)) => {
        p = p.checked_mul(n)?;
        q = q.checked_mul(d)?;
      }
      None => rest.push(factor),
    }
  }
  let common = super::numeric_utils::gcd_i128(p, q).abs().max(1);
  let (p, q) = (p / common, q / common);
  if q < 2 || rest.is_empty() || contains_inexact_real(exp) {
    return None;
  }
  let rest = if rest.len() == 1 {
    rest.remove(0)
  } else {
    times_ast(&rest).ok()?
  };
  if crate::functions::predicate_ast::is_numeric_q(&rest)
    && try_eval_to_f64(&rest).is_none()
  {
    return None;
  }
  // The primes by how often they occur, those of the denominator below.
  let mut groups: std::collections::BTreeMap<i128, (i128, i128)> =
    std::collections::BTreeMap::new();
  for (number, is_above) in [(above.abs(), true), (below.abs(), false)] {
    let mut left = number;
    let mut take = |prime: i128, times: i128| {
      let group = groups.entry(times).or_insert((1, 1));
      let side = if is_above { &mut group.0 } else { &mut group.1 };
      *side *= prime;
    };
    let mut d = 2i128;
    while d < 1000 && d * d <= left {
      let mut times = 0;
      while left % d == 0 {
        left /= d;
        times += 1;
      }
      if times > 0 {
        take(d, times);
      }
      d += 1;
    }
    if left > 1 {
      let root = (left as f64).sqrt().round() as i128;
      if root.checked_mul(root) == Some(left) {
        take(root, 2);
      } else {
        take(left, 1);
      }
    }
  }
  let negative = (above < 0) != (below < 0);
  if groups.keys().all(|times| *times == 1) && !(negative && q == 2) {
    return None;
  }
  let signed_group = if q == 2 { 2 } else { 1 };
  if negative {
    groups.entry(signed_group).or_insert((1, 1));
  }
  groups
    .into_iter()
    .map(|(times, (n, d))| {
      let mut share = make_rational(p.checked_mul(times)?, q);
      let base = if negative && times == signed_group {
        let number = make_rational(n, d);
        if q == 2 {
          times_ast(&[number, Expr::Identifier("I".to_string())]).ok()?
        } else {
          times_ast(&[Expr::Integer(-1), number]).ok()?
        }
      } else if n < d {
        share = make_rational(-p.checked_mul(times)?, q);
        make_rational(d, n)
      } else {
        make_rational(n, d)
      };
      Some((base, times_ast(&[share, rest.clone()]).ok()?))
    })
    .collect()
}

/// The positive numbers in a product raised to a power that is no integer,
/// and what is left: `(-1.5 p)^n` is `1.5^n*(-p)^n` and `(Pi p)^n` is
/// `p^n*Pi^n`. Products of rational numbers alone are [`power_two`]'s own.
fn inexact_or_constant_factor(base: &Expr, exp: &Expr) -> Option<(Expr, Expr)> {
  if matches!(
    exp,
    Expr::Integer(_) | Expr::BigInteger(_) | Expr::Real(_) | Expr::BigFloat(..)
  ) {
    return None;
  }
  let Expr::FunctionCall {
    name,
    args: factors,
  } = base
  else {
    return None;
  };
  if name != "Times" {
    return None;
  }
  let is_rational = |e: &Expr| {
    matches!(e, Expr::Integer(_) | Expr::BigInteger(_))
      || matches!(e, Expr::FunctionCall { name, .. } if name == "Rational")
  };
  let mut numbers = Vec::new();
  let mut rest = Vec::new();
  let mut beyond_rational = false;
  for factor in factors {
    let value = crate::functions::predicate_ast::is_numeric_q(factor)
      .then(|| try_eval_to_f64(factor))
      .flatten();
    match value {
      Some(v) if v > 0.0 => {
        beyond_rational |= !is_rational(factor);
        numbers.push(factor.clone());
      }
      None if crate::functions::predicate_ast::is_numeric_q(factor) => {
        return None;
      }
      Some(v)
        if v < 0.0
          && (is_rational(factor) || matches!(factor, Expr::Real(_))) =>
      {
        beyond_rational |= !is_rational(factor);
        rest.push(Expr::Integer(-1));
        if !matches!(factor, Expr::Integer(-1)) {
          numbers.push(times_ast(&[Expr::Integer(-1), factor.clone()]).ok()?);
        }
      }
      _ => rest.push(factor.clone()),
    }
  }
  if !beyond_rational
    || !rest
      .iter()
      .any(|f| !crate::functions::predicate_ast::is_numeric_q(f))
  {
    return None;
  }
  Some((times_ast(&numbers).ok()?, times_ast(&rest).ok()?))
}

/// The numerator and denominator of `p` in `-(-1)^p` with `0 < p < 1`.
pub(crate) fn negated_root_of_unity(e: &Expr) -> Option<(i128, i128)> {
  let inner = match e {
    Expr::FunctionCall { name, args } if name == "Times" => {
      match args.as_slice() {
        [Expr::Integer(-1), power] => power,
        _ => return None,
      }
    }
    Expr::BinaryOp {
      op: BinaryOperator::Times,
      left,
      right,
    } if matches!(left.as_ref(), Expr::Integer(-1)) => right,
    Expr::UnaryOp {
      op: UnaryOperator::Minus,
      operand,
    } => operand,
    _ => return None,
  };
  root_of_unity_exponent(inner)
}

/// The numerator and denominator of `p` in `(-1)^p` with `0 < p < 1`.
pub(crate) fn root_of_unity_exponent(e: &Expr) -> Option<(i128, i128)> {
  let (Expr::Integer(-1), exp) = wl_base_exp(e) else {
    return None;
  };
  let (n, d) = expr_to_rational(exp.as_ref())?;
  (0 < n && n < d).then_some((n, d))
}

pub fn power_two(base: &Expr, exp: &Expr) -> Result<Expr, InterpreterError> {
  crate::evaluator::check_limits()?;
  if is_undefined(base) || is_undefined(exp) {
    // (`Indeterminate^Undefined` keeps its base.)
    let indeterminate =
      matches!(base, Expr::Identifier(s) if s == "Indeterminate");
    return Ok(id_expr(if indeterminate {
      "Indeterminate"
    } else {
      "Undefined"
    }));
  }
  // `-(-1)^p` is `(-1)^(p - 1)`: `Sqrt[-(-1)^(2/3)]` is `-(-1)^(5/6)`.
  if let (Some((n, d)), Some((p, q))) =
    (negated_root_of_unity(base), expr_to_rational(exp))
    && q > 1
    && let (Some(top), Some(bottom)) =
      ((n - d).checked_mul(p), d.checked_mul(q))
  {
    return power_two(&Expr::Integer(-1), &make_rational(top, bottom));
  }
  // An inexact real base makes an exact numeric exponent inexact at its
  // precision: `2.^Pi` is `8.824977827076287`, `2.``30^Pi` keeps 30 digits'
  // worth of it.
  if matches!(base, Expr::Real(_) | Expr::BigFloat(..))
    && !matches!(exp, Expr::Integer(_) | Expr::BigInteger(_))
    && !matches!(exp, Expr::FunctionCall { name, .. } if name == "Rational")
    && !super::numeric_utils::contains_inexact_real(exp)
    && crate::functions::predicate_ast::is_numeric_q(exp)
    // An exact Gaussian rational exponent stays exact (`2.`10^I` has the
    // error of the base alone).
    && try_extract_complex_exact(exp).is_none()
  {
    // An arbitrary-precision base numericizes the exponent so that its
    // error, magnified by Log[base], matches the base's own:
    // `Precision[2.``30^Pi]` is `30 - Log10[2 Pi]`.
    let precision = match base {
      Expr::BigFloat(digits, p) => {
        let log_base = digits.parse::<f64>().map(|x| x.abs().ln().abs());
        Some(match log_base {
          Ok(l) if l > 0.0 && l.is_finite() => p + l.log10(),
          _ => p + 20.0,
        })
      }
      _ => None,
    };
    let numeric = match precision {
      Some(p) => crate::evaluator::evaluate_function_call_ast(
        "N",
        &[exp.clone(), Expr::Real(p.max(1.0))],
      )?,
      None => crate::evaluator::evaluate_function_call_ast(
        "N",
        std::slice::from_ref(exp),
      )?,
    };
    if super::numeric_utils::contains_inexact_real(&numeric) {
      return power_two(base, &numeric);
    }
  }
  // A machine-number exponent makes an exact numeric base a machine number:
  // `Sin[2]^2.` is `0.826821810431806`, `Sqrt[2]^2.` `2.0000000000000004`.
  if matches!(exp, Expr::Real(e) if e.is_finite() && *e != 0.0)
    && matches!(
      base,
      Expr::FunctionCall { .. } | Expr::BinaryOp { .. } | Expr::UnaryOp { .. }
    )
    && !matches!(base, Expr::FunctionCall { name, .. } if name == "Rational")
    && !super::numeric_utils::contains_inexact_real(base)
    && try_extract_complex_exact(base).is_none()
    && crate::functions::predicate_ast::is_numeric_q(base)
  {
    let numeric = crate::evaluator::evaluate_function_call_ast(
      "N",
      std::slice::from_ref(base),
    )?;
    if super::numeric_utils::contains_inexact_real(&numeric) {
      return power_two(&numeric, exp);
    }
  }
  // The numeric factors of a product come out of a machine-number power:
  // `(2 x)^2.` is `4.*x^2.` and `(-2 a)^2.` `4.*(-a)^2.`.
  if matches!(exp, Expr::Real(e) if e.is_finite() && *e != 0.0)
    && matches!(base, Expr::FunctionCall { name, .. } if name == "Times")
    || matches!(exp, Expr::Real(e) if e.is_finite() && *e != 0.0)
      && matches!(
        base,
        Expr::BinaryOp {
          op: BinaryOperator::Times | BinaryOperator::Divide,
          ..
        }
      )
  {
    let (numbers, mut rest): (Vec<Expr>, Vec<Expr>) =
      crate::functions::polynomial_ast::collect_multiplicative_factors(base)
        .into_iter()
        .partition(|f| try_eval_to_f64(f).is_some_and(|v| v != 0.0));
    let factor: f64 = numbers.iter().filter_map(try_eval_to_f64).product();
    if factor.is_finite()
      && factor.abs() != 1.0
      && factor != 0.0
      && !rest.is_empty()
    {
      if factor < 0.0 {
        rest.insert(0, Expr::Integer(-1));
      }
      let rest = times_ast(&rest)?;
      return times_ast(&[
        power_two(&Expr::Real(factor.abs()), exp)?,
        power_two(&rest, exp)?,
      ]);
    }
  }
  // So does the positive rational content for an exact exponent that is
  // numeric but not rational: `(x/2)^Pi` is `x^Pi/2^Pi`.
  if matches!(
    base,
    Expr::FunctionCall { name, .. } if name == "Times"
  ) || matches!(
    base,
    Expr::BinaryOp {
      op: BinaryOperator::Times | BinaryOperator::Divide,
      ..
    } | Expr::UnaryOp { .. }
  ) {
    let irrational = !matches!(exp, Expr::Integer(_) | Expr::BigInteger(_))
      && expr_to_rational(exp).is_none()
      && !matches!(exp, Expr::FunctionCall { name, .. } if name == "Rational")
      && !super::numeric_utils::contains_inexact_real(exp)
      && crate::functions::predicate_ast::is_numeric_q(exp);
    if irrational {
      let (numbers, mut rest): (Vec<Expr>, Vec<Expr>) =
        crate::functions::polynomial_ast::collect_multiplicative_factors(base)
          .into_iter()
          .partition(|f| try_eval_to_f64(f).is_some_and(|v| v != 0.0));
      let mut content = times_ast(&numbers)?;
      let negative = try_eval_to_f64(&content).is_some_and(|v| v < 0.0);
      if negative {
        content = times_ast(&[Expr::Integer(-1), content])?;
      }
      // A product of positive numbers alone stays as it is.
      if rest.is_empty() && !negative {
        return Ok(pow2(base.clone(), exp.clone()));
      }
      if !rest
        .iter()
        .all(crate::functions::predicate_ast::is_numeric_q)
        && !matches!(content, Expr::Integer(1))
      {
        if negative {
          rest.insert(0, Expr::Integer(-1));
        }
        let rest = times_ast(&rest)?;
        return times_ast(&[power_two(&content, exp)?, power_two(&rest, exp)?]);
      }
    }
  }
  // The machine complex zero, like any inexact zero, has no reciprocal and
  // no zeroth power.
  if is_machine_complex_zero(base)
    && let Some((c, _)) = try_extract_complex_float(exp)
  {
    if c > 0.0 {
      return Ok(super::numeric_utils::machine_complex_result(0.0, 0.0));
    }
    if matches!(exp, Expr::Integer(-1)) {
      return Ok(divide_by_zero_result(&Expr::Integer(1), base));
    }
    let shown = output_number_text(exp);
    if shown == "-(1/2)" {
      crate::emit_message(&format_infy_fraction_2d(
        "Power::infy: Infinite expression ",
        "1",
        &format!("Sqrt[{MACHINE_COMPLEX_ZERO}]"),
      ));
      return Ok(id_expr("ComplexInfinity"));
    }
    if c < 0.0 {
      crate::emit_message(&format_power_infy_2d(
        &format!("({MACHINE_COMPLEX_ZERO})"),
        &shown,
      ));
      return Ok(id_expr("ComplexInfinity"));
    }
    emit_power_indet("Power", MACHINE_COMPLEX_ZERO, &shown);
    return Ok(id_expr("Indeterminate"));
  }
  // A machine-complex power (`2^m` or `m^2` over a complex matrix) is taken
  // directly.
  if let Some(power) =
    super::fast_machine_complex_binop(BinaryOperator::Power, base, exp)
  {
    return Ok(power);
  }
  // Over a half-integer exponent an exact square root of a Gaussian
  // rational base is raised to the numerator: `(2 I)^(3/2)` is `-2 + 2*I`,
  // `(2/3 I)^(3/2)` is `(-2/3 + (2*I)/3)/Sqrt[3]`.
  if let Expr::FunctionCall { name, args: rargs } = exp
    && name == "Rational"
    && rargs.len() == 2
    && let (Expr::Integer(num), Expr::Integer(2)) = (&rargs[0], &rargs[1])
    && let Some(root) = super::elementary::try_sqrt_gaussian(base)
  {
    return power_two(&root, &Expr::Integer(*num));
  }
  // A Gaussian rational base `c u` (`c` its positive rational content, `u`
  // a primitive Gaussian integer) to a fractional power beyond 1 in
  // magnitude is `c^r u^r`: `(6 + 2 I)^(3/2)` is `2*Sqrt[2]*(3 + I)^(3/2)`,
  // `(1/2 + I/3)^(4/3)` is `(3 + 2*I)^(4/3)/(6*6^(1/3))` (while
  // `(6 + 2 I)^(1/2)` stays).
  if let Expr::FunctionCall { name, args: rargs } = exp
    && name == "Rational"
    && rargs.len() == 2
    && let (Expr::Integer(rn), Expr::Integer(rd)) = (&rargs[0], &rargs[1])
    && rn.abs() > rd.abs()
    && let Some(((re_n, re_d), (im_n, im_d))) =
      crate::functions::math_ast::try_extract_complex_exact(base)
    && re_n != 0
    && im_n != 0
    && let (Some(a), Some(b), Some(den)) = (
      re_n.checked_mul(im_d),
      im_n.checked_mul(re_d),
      re_d.checked_mul(im_d),
    )
  {
    let g = {
      let (mut x, mut y) = (a.abs(), b.abs());
      while y != 0 {
        (x, y) = (y, x % y);
      }
      x
    };
    let den_sign = den.signum();
    let content = make_rational(g, den.abs());
    if !matches!(content, Expr::Integer(1)) {
      let unit = crate::functions::math_ast::build_complex_expr(
        a / g * den_sign,
        1,
        b / g * den_sign,
        1,
      );
      return times_ast(&[power_two(&content, exp)?, power_two(&unit, exp)?]);
    }
  }
  // Otherwise an exact imaginary base `c I` to a fractional power is
  // `|c|^r (±I)^r`: `(2 I)^(1/3)` is `(-1)^(1/6)*2^(1/3)`, `(-3 I)^(-2/3)`
  // is `(-1)^(1/3)/3^(2/3)`.
  if let Expr::FunctionCall { name, args: rargs } = exp
    && name == "Rational"
    && rargs.len() == 2
    && let Some(((0, _), (im_n, im_d))) =
      crate::functions::math_ast::try_extract_complex_exact(base)
    && im_n != 0
    && (im_n.abs(), im_d.abs()) != (1, 1)
  {
    let sign = im_n.signum() * im_d.signum();
    let magnitude = make_rational(im_n.abs(), im_d.abs());
    let unit = if sign > 0 {
      Expr::Identifier("I".to_string())
    } else {
      times(vec![Expr::Integer(-1), Expr::Identifier("I".to_string())])
    };
    let unit = crate::evaluator::evaluate_expr_to_expr(&unit)?;
    return times_ast(&[power_two(&magnitude, exp)?, power_two(&unit, exp)?]);
  }
  // A machine imaginary base `c I` is a complex number: to an integer
  // power it stays complex, `(1.5 I)^2` is `-2.25 + 0.*I` (not the real
  // `c^n I^n`).
  if let Expr::Integer(n) = exp
    && *n != 0
    && *n != 1
    && let Some(c) = machine_imaginary_coefficient(base)
  {
    let (re, im) = wolfram_powi_complex(0.0, c, *n);
    return Ok(machine_complex_result(re, im));
  }
  // An arbitrary-precision imaginary base `c I` to an integer power is
  // `c^n I^n`, its precision that of the real power:
  // `(0.5`30 I)^2` is `-0.25`29.699`.
  if let Expr::Integer(_) = exp
    && let Some(c) = bigfloat_imaginary_coefficient(base)
  {
    let real_power = power_two(c, exp)?;
    let unit_power = power_two(&Expr::Identifier("I".to_string()), exp)?;
    return times_ast(&[real_power, unit_power]);
  }
  // A negative real base to an arbitrary-precision real power that is no
  // integer is `(-b)^w (Cos[Pi w] + I Sin[Pi w])`, the phase in real
  // arithmetic, as the kernel takes it: `(-2)^0.5`20` is
  // `0``19.65 + 1.414…`19.72 I`.
  if super::numeric_utils::contains_inexact_real(exp)
    && !crate::functions::math_ast::jacobi::contains_machine_real(base)
    && !crate::functions::math_ast::jacobi::contains_machine_real(exp)
    && try_eval_to_f64(base).is_some_and(|b| b < 0.0)
    && try_eval_to_f64(exp).is_some_and(|w| w.fract() != 0.0)
  {
    let negated = crate::evaluator::evaluate_expr_to_expr(&times(vec![
      Expr::Integer(-1),
      base.clone(),
    ]))?;
    let magnitude = power_two(&negated, exp)?;
    let angle = times(vec![const_expr("Pi"), exp.clone()]);
    let phase = plus(vec![
      call1("Cos", angle.clone()),
      times(vec![id_expr("I"), call1("Sin", angle)]),
    ]);
    return crate::evaluator::evaluate_expr_to_expr(&times(vec![
      magnitude, phase,
    ]));
  }
  // An arbitrary-precision complex base keeps its precision:
  // `(2.1`30 + 0.3`30 I)^-1`; so does an exact base to an
  // arbitrary-precision complex exponent (`2^(1.`20 + 1.`20 I)`).
  if (super::numeric_utils::contains_inexact_real(base)
    || super::numeric_utils::contains_inexact_real(exp))
    && crate::functions::predicate_ast::is_numeric_q(base)
    && crate::functions::predicate_ast::is_numeric_q(exp)
    && let Some(value) =
      super::numerical::fold_complex_bigfloat(&Expr::FunctionCall {
        name: "Power".to_string(),
        args: vec![base.clone(), exp.clone()].into(),
      })
  {
    return Ok(value);
  }
  // Zero to a complex power with a positive real part vanishes: exactly when
  // everything is exact (`0^(1/2 + I/3)` is 0), else as the machine complex
  // zero (`0.^(1/2 + I/3)`, `0^(1. + I)` are `0. + 0.*I`).
  if (matches!(base, Expr::Integer(0))
    || matches!(base, Expr::Real(z) if *z == 0.0))
    && let Some((re, im)) =
      crate::functions::list_helpers_ast::sorting::expr_to_complex_parts(exp)
    && im != 0.0
    && re != 0.0
  {
    // A negative real part divides by zero.
    if re < 0.0 {
      crate::emit_message(&format_power_infy_2d(
        &expr_to_string(base),
        &zero_power_message_exponent(exp),
      ));
      return Ok(id_expr("ComplexInfinity"));
    }
    let inexact = matches!(base, Expr::Real(_))
      || super::numeric_utils::contains_inexact_real(exp);
    return Ok(if inexact {
      super::numeric_utils::machine_complex_result(0.0, 0.0)
    } else {
      Expr::Integer(0)
    });
  }
  if let Some(image) =
    image_arithmetic_rounded(&[base.clone(), exp.clone()], f64::powf, false)
  {
    return Ok(image);
  }
  // Zero to a numeric exponent that is no number literal (`Pi`,
  // `1 - Sqrt[2]`, `Pi I`) decides by the sign of the exponent's real
  // part, as a number would: 0, ComplexInfinity, or Indeterminate for a
  // purely imaginary one. The messages show the exponent numericized.
  if (matches!(base, Expr::Integer(0))
    || matches!(base, Expr::Real(z) if *z == 0.0))
    && crate::functions::predicate_ast::is_numeric_q(exp)
    && !matches!(
      exp,
      Expr::Integer(_)
        | Expr::BigInteger(_)
        | Expr::Real(_)
        | Expr::BigFloat(..)
    )
    && !matches!(exp, Expr::FunctionCall { name, .. } if name == "Rational" || name == "Complex")
    && let Ok(n_exp) = crate::evaluator::evaluate_function_call_ast(
      "N",
      std::slice::from_ref(exp),
    )
    && let Some((re, im)) = try_extract_complex_float(&n_exp)
  {
    let base_str = expr_to_string(base);
    if re > 0.0 {
      return Ok(if matches!(base, Expr::Real(_)) {
        Expr::Real(0.0)
      } else {
        Expr::Integer(0)
      });
    }
    if re < 0.0 {
      crate::emit_message(&format_power_infy_2d(
        &base_str,
        &zero_power_message_exponent(exp),
      ));
      return Ok(id_expr("ComplexInfinity"));
    }
    if im != 0.0 {
      emit_power_indet("Power", &base_str, &zero_power_message_exponent(exp));
      return Ok(id_expr("Indeterminate"));
    }
  }
  // No reciprocal of an arbitrary-precision zero either: the zero rules
  // below, before the arbitrary-precision power (which has no value to
  // give).
  // A positive power of a zero of accuracy a is a zero of accuracy a·n
  // (`0``1^2` is `0``2.`), a machine exponent gives the machine zero, and
  // the zeroth power is indeterminate.
  if let Expr::BigFloat(_, accuracy) = base
    && is_big_zero(base)
  {
    if matches!(exp, Expr::Real(_)) {
      if expr_to_num(exp).is_some_and(|e| e > 0.0) {
        return Ok(Expr::Real(0.0));
      }
    } else if let Some(n) = expr_to_num(exp)
      && matches!(exp, Expr::Integer(_))
        | matches!(exp, Expr::FunctionCall { name, .. } if name == "Rational")
    {
      if n > 0.0 {
        return Ok(Expr::BigFloat("0".to_string(), accuracy * n));
      }
      if n == 0.0 {
        emit_power_indet("Power", "0.", "0");
        return Ok(id_expr("Indeterminate"));
      }
    }
  }
  if is_big_zero(base) && expr_to_num(exp).is_some_and(|e| e < 0.0) {
    // (A zero of any accuracy is typeset `0.` in the message.)
    let base_str = "0.".to_string();
    if expr_to_num(exp) == Some(-1.0) {
      crate::emit_message(&format_infy_fraction_2d(
        "Power::infy: Infinite expression ",
        "1",
        &base_str,
      ));
    } else {
      crate::emit_message(&format_power_infy_2d(
        &base_str,
        &expr_to_string(exp),
      ));
    }
    return Ok(id_expr("ComplexInfinity"));
  }
  // E raised to a power series is a power series (`Exp[s]`).
  let is_series = |e: &Expr| matches!(e, Expr::FunctionCall { name, .. } if name == "SeriesData");
  if is_series(exp)
    && let Some(series) = if matches!(base, Expr::Constant(c) | Expr::Identifier(c) if c == "E")
    {
      crate::functions::calculus_ast::function_of_series("Exp", exp)
    } else {
      crate::functions::calculus_ast::power_to_series(base, exp)
    }
  {
    return Ok(series);
  }
  if is_series(base)
    && !matches!(exp, Expr::Integer(n) if *n >= 0)
    && let Some(series) =
      crate::functions::calculus_ast::power_of_series(base, exp)
  {
    return Ok(series);
  }
  // A negative integer power of a trig or hyperbolic function is its
  // reciprocal partner raised to the positive power: `Sin[x]^-1` is
  // `Csc[x]`, `Cot[x]^-2` is `Tan[x]^2`, `Sech[x]^-1` is `Cosh[x]`
  // (wolframscript-verified; fractional, real and symbolic exponents stay).
  if let Expr::Integer(n) = exp
    && *n < 0
    && let Expr::FunctionCall { name, args } = base
    && args.len() == 1
    && let Some(partner) = trig_reciprocal_partner(name)
  {
    return power_two(&call(partner, args.to_vec()), &Expr::Integer(-n));
  }

  // A time-series operand keeps the series, combining the values.
  if let Some(result) = crate::functions::timeseries_ast::try_series_arithmetic(
    "Power",
    &[base.clone(), exp.clone()],
  ) {
    return Ok(result);
  }

  if let Some(result) =
    crate::functions::linear_algebra_ast::structured_matrix_call(
      "Power",
      &[base.clone(), exp.clone()],
    )
  {
    return result;
  }

  // A SparseArray base (or exponent) raises elementwise and stays sparse.
  if let Some(result) =
    crate::functions::list_helpers_ast::try_sparse_array_arithmetic(
      "Power",
      &[base.clone(), exp.clone()],
    )
  {
    return Ok(result);
  }

  // Handle Quantity^n
  if let Some(result) =
    crate::functions::quantity_ast::try_quantity_power(base, exp)
  {
    return result;
  }

  // Handle Interval^n
  if let Some(result) =
    crate::functions::interval_ast::try_interval_power(base, exp)
  {
    return result;
  }

  // Around[a, δ]^n error propagation.
  if let Some(result) = try_around_power(base, exp) {
    return Ok(result);
  }
  if let Some((value, sides)) = symbolic_around(base)
    && let [side] = &sides[..]
    && (around_literal(&value).is_none() || around_literal(side).is_none())
    && around_literal(exp).is_some()
  {
    let slope = call1(
      "Abs",
      times2(
        exp.clone(),
        pow2(value.clone(), plus2(exp.clone(), Expr::Integer(-1))),
      ),
    );
    return Ok(call(
      "Around",
      vec![
        power_two(&value, exp)?,
        crate::evaluator::evaluate_expr_to_expr(&times2(
          if around_literal(side).is_some() {
            side.clone()
          } else {
            call1("Abs", side.clone())
          },
          slope,
        ))?,
      ],
    ));
  }

  // x^1 -> x
  if matches!(exp, Expr::Integer(1)) {
    return Ok(base.clone());
  }

  // A machine zero exponent gives the machine one (`x^0.`, `(a + b)^0.`)
  // and the exact base 1 raised to a machine real is `1.` — wolframscript.
  // Zero, infinite and indeterminate bases (`0^0.` is Indeterminate) and
  // lists (which thread) take the general path.
  let special_base = || {
    matches!(base, Expr::List(_))
      || crate::functions::predicate_ast::is_directed_infinity(base)
      || matches!(base, Expr::Identifier(s) if s == "Indeterminate" || s == "ComplexInfinity")
      || try_eval_to_f64(base).is_some_and(|b| b == 0.0)
  };
  if matches!(exp, Expr::Real(e) if *e == 0.0) && !special_base() {
    return Ok(Expr::Real(1.0));
  }
  if matches!(base, Expr::Integer(1))
    && matches!(exp, Expr::Real(e) if e.is_finite())
  {
    return Ok(Expr::Real(1.0));
  }
  // A machine one to a symbolic power is the machine one, as `1^x` is 1
  // (`0.5^x 2.^x` merges to it).
  if matches!(base, Expr::Real(b) if *b == 1.0)
    && !crate::functions::predicate_ast::is_numeric_q(exp)
    && !matches!(exp, Expr::Identifier(s) | Expr::Constant(s)
      if matches!(s.as_str(), "Infinity" | "ComplexInfinity" | "Indeterminate"))
  {
    return Ok(Expr::Real(1.0));
  }

  // A power past what wolframscript can represent is `Overflow[]` (or
  // `Underflow[]` on the way to zero), with a message — not a symbolic
  // result, and certainly not an attempt to materialize a number with 10^17
  // digits. `2^(10^18/3)` used to stay symbolic and `2^(10^20)` used to hang.
  if let Some(result) = try_power_overflow(base, exp) {
    return Ok(result);
  }
  reserve_exact_power(base, exp)?;

  // Arbitrary-precision base (BigFloat) raised to a real power: compute the
  // value and track precision, instead of leaving `2.`30.^2` unevaluated.
  if let Some(result) = try_bigfloat_power(base, exp) {
    return result;
  }
  // E raised to an arbitrary-precision exponent: E^N[1,30] = Exp[N[1,30]].
  if matches!(base, Expr::Constant(c) if c == "E")
    && matches!(exp, Expr::BigFloat(_, _))
  {
    return exp_ast(std::slice::from_ref(exp));
  }

  // An inexact complex base (a machine float with a nonzero imaginary part)
  // raised to a non-integer power numericizes, matching wolframscript:
  // `Sqrt[2.0 + 3.0 I]` gives `1.674… + 0.896… I`, not a symbolic `Sqrt`.
  // Without this the many exact-radical rewrites below would intercept a
  // rational exponent like 1/2 and leave the machine-complex base wrapped in
  // `Sqrt[…]`, so plots of e.g. `Im[Sqrt[…]]` sampled nothing (all-white).
  // Exact bases (`Sqrt[2 + 3 I]`) lack a Real component and stay symbolic;
  // positive integer exponents fall through to the more precise
  // repeated-multiplication path further down.
  // A zero imaginary part (`Complex[1., 0.]`) is still a complex number:
  // `Complex[1., 0.]^0.5` is `1. + 0.*I`, not the exact `1` the real-base
  // rules below would give.
  if !matches!(exp, Expr::Integer(_))
    && let Some((a, b)) = machine_complex_parts(base)
    && let Some((c, d)) = try_extract_complex_float(exp)
  {
    // z^w = exp(w * log z), with log z = ln|z| + i*arg(z).
    let (re, im) = machine_complex_powf(a, b, c, d);
    // A machine complex result keeps both parts (`0. + 2.*I`).
    return Ok(build_complex_float_expr_keep_real(re, im));
  }

  // SeriesData ^ n (positive integer n): repeated Cauchy product, so e.g.
  // (Series[…])^2 squares the series. A pure O-term (empty coefficients) just
  // scales its order: O[x^(a/d)]^n = O[x^(n*a/d)].
  if let Expr::FunctionCall { name, args: sa } = base
    && name == "SeriesData"
    && sa.len() == 6
    && let Expr::Integer(n) = exp
    && (2..=1024).contains(n)
  {
    if let (Expr::List(coeffs), Expr::Integer(nmin), Expr::Integer(nmax)) =
      (&sa[2], &sa[3], &sa[4])
      && coeffs.is_empty()
    {
      let data = vec![
        sa[0].clone(),
        sa[1].clone(),
        Expr::List(vec![].into()),
        Expr::Integer(nmin * n),
        Expr::Integer(nmax * n),
        sa[5].clone(),
      ];
      return Ok(call("SeriesData", data));
    }
    let copies: Vec<Expr> =
      std::iter::repeat_n(base.clone(), *n as usize).collect();
    let product = times(copies);
    return crate::evaluator::evaluate_expr_to_expr(&product);
  }

  // Rational[n, d] ^ integer k — compute exactly with big integers so it works
  // for BigInteger components. Without this, `(1/big)^(-1)` (a reciprocal with
  // a large denominator) stayed unevaluated, so e.g. IntegerQ[1/(1/big)] was
  // wrongly False. k < 0 takes the reciprocal.
  if let Expr::FunctionCall { name, args: rargs } = base
    && name == "Rational"
    && rargs.len() == 2
    && let Expr::Integer(k) = exp
    && let (Some(n), Some(d)) =
      (expr_to_bigint(&rargs[0]), expr_to_bigint(&rargs[1]))
  {
    let absk = k.unsigned_abs() as u32;
    // Powers of coprime integers are coprime, so reducing the base is
    // enough: a GCD of the powers takes seconds for `(194/77)^59999`.
    let (n, d) = if *k >= 0 {
      rat_reduce_bigint(&n, &d)
    } else {
      rat_reduce_bigint(&d, &n)
    };
    return Ok(reduced_rational_expr(n.pow(absk), d.pow(absk)));
  }

  // (-I)^(p/q) → -(-1)^((2q - p)/(2q) mod 2). Wolfram canonicalizes a
  // negative-imaginary base raised to a rational power into a sign · (-1)^y
  // form by lining up the principal branch
  //   (-I)^x  = e^(-iπx/2)
  //   -(-1)^y = e^(iπ(1 + y))
  // which gives y ≡ 1 − x/2 (mod 2).
  let is_neg_i = match base {
    Expr::FunctionCall { name, args: cargs }
      if name == "Complex"
        && cargs.len() == 2
        && matches!(cargs[0], Expr::Integer(0))
        && matches!(cargs[1], Expr::Integer(-1)) =>
    {
      true
    }
    Expr::UnaryOp {
      op: UnaryOperator::Minus,
      operand,
    } if matches!(operand.as_ref(), Expr::Identifier(s) if s == "I") => true,
    _ => false,
  };
  if is_neg_i
    && let Expr::FunctionCall {
      name: rn,
      args: rargs,
    } = exp
    && rn == "Rational"
    && rargs.len() == 2
    && let (Expr::Integer(p), Expr::Integer(q)) = (&rargs[0], &rargs[1])
    && *q > 0
  {
    let p = *p;
    let q = *q;
    // y_num/y_den = 1 - p/(2q) = (2q - p) / (2q), reduced mod 2.
    let two_q = 2 * q;
    let mut y_num = two_q - p;
    let y_den = two_q;
    // Reduce mod 2*y_den (since y mod 2 means y_num mod 2*y_den).
    let modulus = 2 * y_den;
    y_num = y_num.rem_euclid(modulus);
    let (yn, yd) = rat_reduce(y_num, y_den);
    // Build -(-1)^Rational[yn, yd]. If yn == 0, (-1)^0 = 1, so result = -1.
    if yn == 0 {
      return Ok(Expr::Integer(-1));
    }
    let y_expr = if yd == 1 {
      Expr::Integer(yn)
    } else {
      make_rational(yn, yd)
    };
    let neg_one_pow = pow(Expr::Integer(-1), y_expr);
    return crate::evaluator::evaluate_function_call_ast(
      "Times",
      &[Expr::Integer(-1), neg_one_pow],
    );
  }

  // I^(p/q) → (-1)^(p/(2q)). Since I = (-1)^(1/2), Wolfram canonicalizes a
  // non-integer rational power of the imaginary unit into a (-1)^y form,
  // pulling out a sign when y lands in [1, 2):  (-1)^y = -(-1)^(y-1).
  if matches!(base, Expr::Identifier(s) if s == "I")
    && let Expr::FunctionCall {
      name: rn,
      args: rargs,
    } = exp
    && rn == "Rational"
    && rargs.len() == 2
    && let (Expr::Integer(p), Expr::Integer(q)) = (&rargs[0], &rargs[1])
    && *q > 0
  {
    let (p, q) = (*p, *q);
    // y = p / (2q), reduced mod 2 into [0, 2).
    let y_den = 2 * q;
    let y_num = p.rem_euclid(2 * y_den);
    let (mut yn, mut yd) = rat_reduce(y_num, y_den);
    let mut sign = 1i128;
    if yn >= yd {
      // y in [1, 2): (-1)^y = -(-1)^(y-1).
      yn -= yd;
      sign = -1;
      (yn, yd) = rat_reduce(yn, yd);
    }
    if yn == 0 {
      return Ok(Expr::Integer(sign)); // (-1)^0 = 1
    }
    let y_expr = if yd == 1 {
      Expr::Integer(yn)
    } else {
      make_rational(yn, yd)
    };
    let neg_one_pow = pow(Expr::Integer(-1), y_expr);
    return if sign == 1 {
      Ok(neg_one_pow)
    } else {
      crate::evaluator::evaluate_function_call_ast(
        "Times",
        &[Expr::Integer(-1), neg_one_pow],
      )
    };
  }

  // Reciprocals of Underflow[] / Overflow[] swap to the other:
  //   1 / Underflow[] -> Overflow[]
  //   1 / Overflow[]  -> Underflow[]
  if matches!(exp, Expr::Integer(-1))
    && let Expr::FunctionCall { name, args: inner } = base
    && inner.is_empty()
  {
    if name == "Underflow" {
      return Ok(call0("Overflow"));
    }
    if name == "Overflow" {
      return Ok(call0("Underflow"));
    }
  }
  // Overflow[] against a number (wolframscript): `Overflow[]^p` is
  // Overflow[] for p > 0 and Underflow[] for p < 0; `b^Overflow[]` is
  // Overflow[] for a positive b other than 1, `b^Underflow[]` is 1. — so a
  // power tower that leaves machine range stays Overflow[] instead of
  // growing a symbolic `1.5^1.5^…^Overflow[]`.
  fn flag(e: &Expr) -> Option<&str> {
    match e {
      Expr::FunctionCall { name, args } if args.is_empty() => {
        matches!(name.as_str(), "Overflow" | "Underflow")
          .then_some(name.as_str())
      }
      _ => None,
    }
  }
  let positive_number = |e: &Expr| {
    (matches!(e, Expr::Integer(_) | Expr::Real(_) | Expr::BigInteger(_) | Expr::BigFloat(..))
      || matches!(e, Expr::FunctionCall { name, args } if name == "Rational" && args.len() == 2)
      || matches!(e, Expr::Constant(c) | Expr::Identifier(c) if c == "E" || c == "Pi"))
      .then(|| try_eval_to_f64(e))
      .flatten()
  };
  if flag(base) == Some("Overflow")
    && let Some(p) = positive_number(exp)
    && p != 0.0
  {
    return Ok(call0(if p > 0.0 { "Overflow" } else { "Underflow" }));
  }
  if let Some(which) = flag(exp)
    && let Some(b) = positive_number(base)
    && b > 0.0
    && b != 1.0
  {
    return Ok(if which == "Overflow" {
      call0("Overflow")
    } else {
      Expr::Real(1.0)
    });
  }

  // E^(Plus[terms]) with at least one Log term: pull out E^Log[z] = z and
  // E^(c Log[z]) = z^c as factors, leaving the remaining terms together under
  // E^(rest). E.g. E^(Log[x] + Log[y]) = x y, E^(Log[2] + 1) = 2 E. A Plus
  // with no Log term is left untouched (E^(a + b) stays). Matches wolframscript.
  if matches!(base, Expr::Identifier(s) if s == "E")
    || matches!(base, Expr::Constant(s) if s == "E")
  {
    fn term_has_log(term: &Expr) -> bool {
      match term {
        Expr::FunctionCall { name, args }
          if name == "Log" && args.len() == 1 =>
        {
          true
        }
        // Only a numeric multiple of a logarithm comes out of the sum.
        Expr::FunctionCall { name, args } if name == "Times" => {
          args.iter().filter(|a| term_has_log(a)).count() == 1
            && args.iter().all(|a| {
              term_has_log(a)
                || is_number_literal(a)
                || matches!(a, Expr::Identifier(i) if i == "I")
            })
        }
        Expr::BinaryOp {
          op: BinaryOperator::Times,
          left,
          right,
        } => {
          (term_has_log(left) && is_number_literal(right))
            || (is_number_literal(left) && term_has_log(right))
        }
        Expr::UnaryOp {
          op: UnaryOperator::Minus,
          operand,
        } => term_has_log(operand),
        _ => false,
      }
    }
    let terms: Option<Vec<&Expr>> = match exp {
      Expr::FunctionCall { name, args } if name == "Plus" => {
        Some(args.iter().collect())
      }
      Expr::BinaryOp {
        op: BinaryOperator::Plus,
        left,
        right,
      } => Some(vec![left.as_ref(), right.as_ref()]),
      _ => None,
    };
    if let Some(terms) = terms
      && terms.iter().any(|t| term_has_log(t))
    {
      let e = const_expr("E");
      let mut factors: Vec<Expr> = Vec::new();
      let mut rest: Vec<Expr> = Vec::new();
      for t in &terms {
        if term_has_log(t) {
          factors.push(power_two(&e, t)?);
        } else {
          rest.push((*t).clone());
        }
      }
      if !rest.is_empty() {
        let rest_sum = if rest.len() == 1 {
          rest.into_iter().next().unwrap()
        } else {
          plus(rest)
        };
        factors.push(power_two(&e, &rest_sum)?);
      }
      let result = if factors.len() == 1 {
        factors.into_iter().next().unwrap()
      } else {
        times(factors)
      };
      return crate::evaluator::evaluate_expr_to_expr(&result);
    }
  }

  // E^Log[x] -> x (inverse function identity)
  if (matches!(base, Expr::Identifier(s) if s == "E")
    || matches!(base, Expr::Constant(s) if s == "E"))
    && let Expr::FunctionCall {
      name,
      args: log_args,
    } = exp
    && name == "Log"
    && log_args.len() == 1
  {
    return Ok(log_args[0].clone());
  }

  // b^Log[b, x] -> x: `Log[b, x]` evaluates to `Log[x]/Log[b]`, so a power
  // whose exponent is exactly that quotient undoes the logarithm.
  if let Some(x) = log_quotient_for_base(base, exp) {
    return Ok(x);
  }
  // Also with an integer factor, and as a term of the exponent.
  if let Expr::FunctionCall { name, args } = exp
    && name == "Times"
    && let [Expr::Integer(k), rest @ ..] = &args[..]
    && rest.len() == 2
    && let Some(x) = log_quotient_for_base(base, &times(rest.to_vec()))
  {
    return power_two(&x, &Expr::Integer(*k));
  }
  if let Expr::FunctionCall { name, args } = exp
    && name == "Plus"
    && args
      .iter()
      .any(|t| log_quotient_for_base(base, t).is_some())
  {
    let factors = args
      .iter()
      .map(|t| power_two(base, t))
      .collect::<Result<Vec<_>, _>>()?;
    return crate::evaluator::evaluate_expr_to_expr(&times(factors));
  }

  // E^(n*Log[x]) -> x^n (generalized inverse)
  if (matches!(base, Expr::Identifier(s) if s == "E")
    || matches!(base, Expr::Constant(s) if s == "E"))
  {
    // Extract coefficient and Log argument from Times[..., Log[x]]
    let factors: Option<Vec<&Expr>> = match exp {
      Expr::FunctionCall { name, args: targs } if name == "Times" => {
        Some(targs.iter().collect())
      }
      Expr::BinaryOp {
        op: BinaryOperator::Times,
        left,
        right,
      } => Some(vec![left.as_ref(), right.as_ref()]),
      _ => None,
    };
    if let Some(factors) = factors {
      // Find the Log[x] factor
      let mut log_arg = None;
      let mut coeff_factors: Vec<&Expr> = Vec::new();
      for f in &factors {
        if log_arg.is_none()
          && let Expr::FunctionCall { name, args: la } = f
          && name == "Log"
          && la.len() == 1
        {
          log_arg = Some(&la[0]);
          continue;
        }
        coeff_factors.push(f);
      }
      // (Two logarithms: neither is the exponent of the other.)
      if let Some(x) = log_arg
        && !coeff_factors.iter().any(|f| {
          matches!(f, Expr::FunctionCall { name, args }
            if name == "Log" && args.len() == 1)
        })
      {
        let coeff = if coeff_factors.len() == 1 {
          coeff_factors[0].clone()
        } else {
          times(coeff_factors.iter().map(|e| (*e).clone()).collect())
        };
        return power_two(x, &coeff);
      }
    }
  }

  // 1^x -> 1 for any finite x (1^Infinity and 1^Indeterminate are
  // Indeterminate, handled below)
  if matches!(base, Expr::Integer(1))
    && !matches!(exp, Expr::Identifier(s) if s == "Infinity"
      || s == "ComplexInfinity"
      || s == "Indeterminate")
    && !is_neg_infinity(exp)
  {
    return Ok(Expr::Integer(1));
  }

  // x^0 -> 1 (for non-zero finite x; 0^0, Infinity^0 and Indeterminate^0 are
  // Indeterminate)
  if matches!(exp, Expr::Integer(0))
    && !matches!(base, Expr::Integer(0))
    && !matches!(base, Expr::Real(f) if *f == 0.0)
    && !matches!(base, Expr::Identifier(s) if s == "Infinity"
      || s == "ComplexInfinity"
      || s == "Indeterminate")
    && infinity_direction(base).is_none()
  {
    // A raw inexact numeric base gives an inexact 1: 2.0^0 -> 1. and an
    // inexact complex -> 1. + 0.*I. Symbolic expressions merely
    // containing inexact numbers still give the exact 1 ((2.0*x)^0 -> 1),
    // matching wolframscript.
    if matches!(base, Expr::Real(_)) {
      return Ok(Expr::Real(1.0));
    }
    if contains_real(base)
      && matches!(
        try_extract_complex_float(base),
        Some((_, im)) if im != 0.0
      )
    {
      return crate::evaluator::evaluate_expr_to_expr(&call(
        "Complex",
        vec![Expr::Real(1.0), Expr::Real(0.0)],
      ));
    }
    return Ok(Expr::Integer(1));
  }

  // Handle Power with Infinity in base or exponent
  let base_is_pos_inf = matches!(base, Expr::Identifier(s) if s == "Infinity");
  let base_is_neg_inf = is_neg_infinity(base);
  let exp_is_pos_inf = matches!(exp, Expr::Identifier(s) if s == "Infinity");
  let exp_is_neg_inf = is_neg_infinity(exp);
  let base_is_complex_inf =
    matches!(base, Expr::Identifier(s) if s == "ComplexInfinity");
  let exp_is_complex_inf =
    matches!(exp, Expr::Identifier(s) if s == "ComplexInfinity");

  // Infinity^0 and ComplexInfinity^0 → Indeterminate
  if (matches!(exp, Expr::Integer(0))
    || matches!(exp, Expr::Real(e) if *e == 0.0))
    && (base_is_pos_inf || base_is_neg_inf || base_is_complex_inf)
  {
    emit_power_indet("Infinity", &expr_to_string(base), &expr_to_string(exp));
    return Ok(id_expr("Indeterminate"));
  }
  if matches!(exp, Expr::Integer(0))
    && let Some(Some(direction)) = infinity_direction(base)
  {
    let shown = format!("({} Infinity)", expr_to_string(&direction));
    emit_power_indet("Infinity", &shown, "0");
    return Ok(id_expr("Indeterminate"));
  }

  // Any Indeterminate operand makes the whole power Indeterminate — including
  // Indeterminate^0 and 1^Indeterminate, which are not 1.
  if matches!(base, Expr::Identifier(s) if s == "Indeterminate")
    || matches!(exp, Expr::Identifier(s) if s == "Indeterminate")
  {
    return Ok(id_expr("Indeterminate"));
  }

  // The general rules for an infinite base or exponent.
  if let Some(result) = infinite_power(base, exp) {
    return Ok(result);
  }

  // E^Infinity → Infinity, E^(-Infinity) → 0
  let base_is_e = matches!(base, Expr::Constant(c) if c == "E")
    || matches!(base, Expr::Identifier(s) if s == "E");
  if base_is_e {
    if exp_is_pos_inf {
      return Ok(id_expr("Infinity"));
    }
    if exp_is_neg_inf {
      return Ok(Expr::Integer(0));
    }
    // E^Real → numeric Real (matches Wolfram behavior: a machine-precision
    // exponent forces numeric evaluation). Does not apply to integer or
    // symbolic exponents, which stay symbolic (e.g. E^2, E^x).
    if matches!(exp, Expr::Real(_)) {
      return crate::functions::math_ast::exp_ast(std::slice::from_ref(exp));
    }
  }

  // An exponent of no known direction settles nothing, whatever the base.
  if exp_is_complex_inf {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      "Infinity::indet: Indeterminate expression ",
      &pow2(base.clone(), exp.clone()),
      " encountered.",
    ));
    return Ok(id_expr("Indeterminate"));
  }

  // (-x)^n → (-1)^n * x^n for integer n. A `UnaryOp` minus base (e.g. the
  // `-Sin[t]` that D produces for the Cos derivative) is otherwise not picked
  // up by the Times-distribution below, so `(-Sin[t])^2` would mis-evaluate to
  // `-Sin[t]^2` instead of `Sin[t]^2`.
  if let Expr::Integer(n) = exp
    && let Expr::UnaryOp {
      op: UnaryOperator::Minus,
      operand,
    } = base
  {
    let inner_pow = power_two(operand, &Expr::Integer(*n))?;
    let sign = if n.rem_euclid(2) == 0 {
      Expr::Integer(1)
    } else {
      Expr::Integer(-1)
    };
    return times_ast(&[sign, inner_pow]);
  }

  // (a * b * ...)^n → Times[a^n, b^n, ...] for integer n
  // This matches Wolfram's normalization: Power[Times[...], n] distributes
  if let Expr::Integer(n) = exp {
    let factors: Option<Vec<&Expr>> = match base {
      Expr::FunctionCall { name, args: targs }
        if name == "Times" && targs.len() >= 2 =>
      {
        Some(targs.iter().collect())
      }
      Expr::BinaryOp {
        op: BinaryOperator::Times,
        left,
        right,
      } => Some(vec![left.as_ref(), right.as_ref()]),
      _ => None,
    };
    if let Some(factors) = factors {
      let pow_factors: Result<Vec<Expr>, InterpreterError> = factors
        .into_iter()
        .map(|f| power_two(f, &Expr::Integer(*n)))
        .collect();
      return times_ast(&pow_factors?);
    }
  }

  if let Some(powers) = split_rational_base(base, exp) {
    let powers = powers
      .iter()
      .map(|(base, exp)| power_two(base, exp))
      .collect::<Result<Vec<_>, _>>()?;
    return match &powers[..] {
      [one] => Ok(one.clone()),
      _ => times_ast(&powers),
    };
  }
  if let Some((number, rest)) = inexact_or_constant_factor(base, exp) {
    return times_ast(&[power_two(&number, exp)?, power_two(&rest, exp)?]);
  }

  // (c * rest)^n for a symbolic n and a rational c: c^n * rest^n, a negative
  // c leaving its sign with the rest — `(2 p)^n` is `2^n*p^n`, `(-2 p)^n`
  // is `2^n*(-p)^n` — when the rest is not a number (`(2 Pi)^n` stays).
  if !matches!(exp, Expr::Integer(_) | Expr::BigInteger(_) | Expr::Real(_))
    && !matches!(exp, Expr::FunctionCall { name, .. } if name == "Rational")
    && !crate::functions::predicate_ast::is_numeric_q(exp)
    && let Expr::FunctionCall { name, args: targs } = base
    && name == "Times"
    && targs.len() >= 2
    && let Some(idx) = targs.iter().position(|f| {
      matches!(f, Expr::Integer(n) if n.abs() >= 2)
        || matches!(f, Expr::FunctionCall { name, args }
          if name == "Rational" && args.len() == 2)
    })
    && targs.iter().enumerate().any(|(i, f)| {
      i != idx && !crate::functions::predicate_ast::is_numeric_q(f)
    })
  {
    let c = &targs[idx];
    let negative = match c {
      Expr::Integer(n) => *n < 0,
      Expr::FunctionCall { args, .. } => {
        matches!(args.first(), Some(Expr::Integer(p)) if *p < 0)
      }
      _ => false,
    };
    let magnitude = if negative {
      times_ast(&[Expr::Integer(-1), c.clone()])?
    } else {
      c.clone()
    };
    let mut rest: Vec<Expr> = if negative {
      vec![Expr::Integer(-1)]
    } else {
      Vec::new()
    };
    rest.extend(
      targs
        .iter()
        .enumerate()
        .filter(|(i, _)| *i != idx)
        .map(|(_, f)| f.clone()),
    );
    let rest_expr = times_ast(&rest)?;
    return times_ast(&[
      power_two(&magnitude, exp)?,
      power_two(&rest_expr, exp)?,
    ]);
  }

  // (1/b)^(p/q) → b^(-p/q) for a positive numeric b: `Sqrt[1/(5 - Sqrt[5])]`
  // is `1/Sqrt[5 - Sqrt[5]]` (a symbolic b stays: `Sqrt[1/(1 + x)]`).
  if let Expr::FunctionCall {
    name: rname,
    args: rargs,
  } = exp
    && rname == "Rational"
    && rargs.len() == 2
    && let Some(b) = match base {
      Expr::BinaryOp {
        op: BinaryOperator::Power,
        left,
        right,
      } if matches!(right.as_ref(), Expr::Integer(-1)) => Some(left.as_ref()),
      Expr::FunctionCall { name, args }
        if name == "Power"
          && args.len() == 2
          && matches!(&args[1], Expr::Integer(-1)) =>
      {
        Some(&args[0])
      }
      _ => None,
    }
    // Only a numeric sum: `1/Sqrt[2 Pi]`-style radicands have their own
    // normalization, which this flip would fight forever.
    && matches!(b, Expr::FunctionCall { name, .. } if name == "Plus")
    && crate::functions::math_ast::try_eval_to_f64(b).is_some_and(|v| v > 0.0)
    && let (Expr::Integer(p), Expr::Integer(q)) = (&rargs[0], &rargs[1])
  {
    return power_two(b, &make_rational(-p, *q));
  }

  if let Some(root) = root_of_scaled_numeric_sum(base, exp)? {
    return Ok(root);
  }
  if let Some(split) = root_of_constant_powers(base, exp)? {
    return Ok(split);
  }

  // A negative root of a quotient of constants is the root of the inverse:
  // `1/Sqrt[2/Pi]` is `Sqrt[Pi/2]`, while `1/Sqrt[2 Pi]` stays.
  if let Expr::FunctionCall { name, args: parts } = exp
    && name == "Rational"
    && let [Expr::Integer(p), Expr::Integer(q)] = parts.as_slice()
    && *p < 0
    && let Some((_, d, constants)) = split_positive_rational_and_constants(base)
    && !constants.is_empty()
    && (d > 1
      || constants
        .iter()
        .any(|c| reciprocal_pos_real_const(c).is_some()))
  {
    let inverse = power_two(base, &Expr::Integer(-1))?;
    return power_two(&inverse, &make_rational(-p, *q));
  }

  // (c * rest)^(p/q) → c^(p/q) * rest^(p/q) when c is a positive numeric
  // factor (Integer ≥ 2 or positive Rational) and `rest` contains at least
  // one non-numeric factor. This matches Wolfram's behavior of pulling
  // positive numeric factors out of radicals, e.g.
  //   (2*x)^(3/2) → 2*Sqrt[2]*x^(3/2)
  //   (8*x)^(1/3) → 2*x^(1/3)
  //   ((1/2)*x)^(3/2) → x^(3/2)/(2*Sqrt[2])
  // The non-numeric guard is critical: `(2*Pi)^(1/2)` stays as `Sqrt[2*Pi]`
  // (otherwise `Sqrt[2]*Sqrt[Pi]` recombines back via the Times Sqrt-merge
  // pass, looping). Negative numeric factors are left alone (branch-cut
  // sensitive).
  if let Expr::FunctionCall {
    name: rname,
    args: rargs,
  } = exp
    && rname == "Rational"
    && rargs.len() == 2
    && matches!(&rargs[0], Expr::Integer(_))
    && matches!(&rargs[1], Expr::Integer(_))
  {
    let factors: Option<Vec<&Expr>> = match base {
      Expr::FunctionCall { name, args: targs }
        if name == "Times" && targs.len() >= 2 =>
      {
        Some(targs.iter().collect())
      }
      Expr::BinaryOp {
        op: BinaryOperator::Times,
        left,
        right,
      } => Some(vec![left.as_ref(), right.as_ref()]),
      _ => None,
    };
    if let Some(flipped) = negative_content_into_sum(base)? {
      return power_two(&flipped, exp);
    }
    if let Some(factors) = factors {
      // Find a positive numeric factor (Integer ≥ 2 or positive Rational).
      let is_positive_numeric = |e: &Expr| -> bool {
        match e {
          Expr::Integer(n) => *n >= 2,
          Expr::FunctionCall { name, args } if name == "Rational" => {
            args.len() == 2
              && matches!(&args[0], Expr::Integer(p) if *p > 0)
              && matches!(&args[1], Expr::Integer(q) if *q > 0)
          }
          _ => false,
        }
      };
      if let Some(idx) = factors.iter().position(|f| is_positive_numeric(f)) {
        let numeric = factors[idx].clone();
        let rest: Vec<Expr> = factors
          .iter()
          .enumerate()
          .filter(|(i, _)| *i != idx)
          .map(|(_, f)| (*f).clone())
          .collect();
        let pow_numeric = power_two(&numeric, exp)?;
        // To avoid infinite recursion via the Sqrt-merge pass when ALL the
        // remaining factors are numeric-like (e.g. `(2*Pi)^(1/2)` or
        // `(2/Pi)^(1/2)` = Times[2, Power[Pi,-1]]^(1/2)), only distribute
        // when either the rest contains a non-numeric factor OR when
        // `c^(p/q)` produces a non-radical coefficient (so the distributed
        // form is a real simplification rather than a renaming).
        // `is_numeric_like` doesn't cover Power-as-FunctionCall or
        // Identifier("Pi"/"E"/...), so check those locally too. Some code
        // paths (e.g. half-integer Bessel) build constants as Identifier
        // rather than Constant.
        fn is_numeric_like_extended(e: &Expr) -> bool {
          match e {
            Expr::Integer(_) | Expr::BigInteger(_) | Expr::Real(_) => true,
            Expr::Constant(_) => true,
            Expr::Identifier(s) => matches!(
              s.as_str(),
              "Pi"
                | "E"
                | "EulerGamma"
                | "Degree"
                | "GoldenRatio"
                | "Catalan"
                | "Glaisher"
                | "Khinchin"
                | "I"
            ),
            Expr::FunctionCall { name, args }
              if name == "Rational" && args.len() == 2 =>
            {
              true
            }
            Expr::FunctionCall { name, args } if name == "Times" => {
              args.iter().all(is_numeric_like_extended)
            }
            Expr::FunctionCall { name, args }
              if name == "Power" && args.len() == 2 =>
            {
              is_numeric_like_extended(&args[0])
                && is_numeric_like_extended(&args[1])
            }
            Expr::BinaryOp {
              op: BinaryOperator::Times,
              left,
              right,
            } => {
              is_numeric_like_extended(left) && is_numeric_like_extended(right)
            }
            Expr::BinaryOp {
              op: BinaryOperator::Power,
              left,
              right,
            } => {
              is_numeric_like_extended(left) && is_numeric_like_extended(right)
            }
            _ => is_positive_numeric_call(e),
          }
        }
        // A fully numeric radicand containing a sum (e.g. 5*(5 + 2*Sqrt[5]))
        // does not distribute under Sqrt: wolframscript only extracts the
        // perfect-square part of the numeric factor and keeps the residue
        // merged inside the radical — Sqrt[12*(1 + Sqrt[2])] gives
        // 2*Sqrt[3*(1 + Sqrt[2])] and Sqrt[5*(5 + 2*Sqrt[5])] stays put,
        // while (2*(1 + Sqrt[2]))^(3/2) still distributes fully.
        fn is_numeric_with_sums(e: &Expr) -> bool {
          match e {
            // A power or product of numeric sums (`1/(5 - Sqrt[5])`) is
            // numeric too.
            Expr::FunctionCall { name, args }
              if matches!(
                name.as_str(),
                "Plus" | "Sqrt" | "Times" | "Power"
              ) =>
            {
              args.iter().all(is_numeric_with_sums)
            }
            Expr::BinaryOp {
              op: BinaryOperator::Plus | BinaryOperator::Minus,
              left,
              right,
            } => is_numeric_with_sums(left) && is_numeric_with_sums(right),
            Expr::BinaryOp {
              op: BinaryOperator::Power | BinaryOperator::Times,
              left,
              right,
            } => is_numeric_with_sums(left) && is_numeric_with_sums(right),
            Expr::UnaryOp {
              op: UnaryOperator::Minus,
              operand,
            } => is_numeric_with_sums(operand),
            _ => is_numeric_like_extended(e),
          }
        }
        fn contains_sum(e: &Expr) -> bool {
          match e {
            Expr::FunctionCall { name, args } => {
              name == "Plus" || args.iter().any(contains_sum)
            }
            Expr::BinaryOp {
              op: BinaryOperator::Plus | BinaryOperator::Minus,
              ..
            } => true,
            Expr::BinaryOp { left, right, .. } => {
              contains_sum(left) || contains_sum(right)
            }
            Expr::UnaryOp { operand, .. } => contains_sum(operand),
            _ => false,
          }
        }
        // The same holds for a rational factor and any root `1/d`:
        // `Sqrt[(3 + Sqrt[17])/2]` and `((3 + Sqrt[17])/2)^(1/3)` stay
        // merged, `Sqrt[9/16 (-15 - 2 Sqrt[70])]`... gives `3/4 Sqrt[…]`.
        // A reciprocal root `-1/d` keeps it merged as well:
        // `1/Sqrt[2 (1 + Sqrt[5])]` stays one radical.
        let root_index = match (&rargs[0], &rargs[1]) {
          (Expr::Integer(1 | -1), Expr::Integer(d)) if *d >= 2 && *d <= 16 => {
            Some(*d as u32)
          }
          _ => None,
        };
        let reciprocal_root = matches!(&rargs[0], Expr::Integer(-1));
        let (Expr::Integer(p_exp), Expr::Integer(d_exp)) =
          (&rargs[0], &rargs[1])
        else {
          unreachable!("checked to be integers above")
        };
        let (p_exp, d_exp) = (*p_exp, *d_exp);
        let numeric_parts = match &numeric {
          Expr::Integer(c) => Some((*c, 1)),
          Expr::FunctionCall { name, args: ra }
            if name == "Rational" && ra.len() == 2 =>
          {
            match (&ra[0], &ra[1]) {
              (Expr::Integer(p), Expr::Integer(q)) => Some((*p, *q)),
              _ => None,
            }
          }
          _ => None,
        };
        if let (Some(d), Some((p, q))) = (root_index, numeric_parts)
          && p > 0
          && q > 0
          && p <= 1_000_000_000_000
          && q <= 1_000_000_000_000
          && rest.iter().all(is_numeric_with_sums)
          && rest
            .iter()
            .any(|f| contains_sum(f) || is_positive_numeric_call(f))
        {
          // Largest s with s^d | c, and the residue.
          let extract = |c: i128| -> (i128, i128) {
            let mut s: i128 = 1;
            let mut m = c;
            let mut k: i128 = 2;
            while k.checked_pow(d).is_some_and(|kd| kd <= m) {
              let kd = k.pow(d);
              while m % kd == 0 {
                m /= kd;
                s *= k;
              }
              k += 1;
            }
            (s, m)
          };
          let (sp, rp) = extract(p);
          let (sq, rq) = extract(q);
          // The extracted factor leaves a reciprocal root in the denominator.
          let coefficient = if reciprocal_root {
            make_rational(sq, sp)
          } else {
            make_rational(sp, sq)
          };
          // A radicand that is only the reciprocal of positive numeric sums
          // is a reciprocal root: `Sqrt[1/(3 (1 + Sqrt[5]))]` is
          // `1/Sqrt[3 (1 + Sqrt[5])]`, `Sqrt[4/(1 + Sqrt[2])]` is
          // `2/Sqrt[1 + Sqrt[2]]`.
          let reciprocal_sums: Option<Vec<Expr>> = rest
            .iter()
            .map(|f| match f {
              Expr::FunctionCall { name, args }
                if name == "Power"
                  && args.len() == 2
                  && matches!(&args[1], Expr::Integer(-1))
                  && is_positive_numeric_sum_product(&args[0]) =>
              {
                Some(args[0].clone())
              }
              Expr::BinaryOp {
                op: BinaryOperator::Power,
                left,
                right,
              } if matches!(right.as_ref(), Expr::Integer(-1))
                && is_positive_numeric_sum_product(left) =>
              {
                Some(left.as_ref().clone())
              }
              _ => None,
            })
            .collect();
          if rp == 1
            && let Some(mut denominator) = reciprocal_sums
          {
            if rq != 1 {
              denominator.insert(0, Expr::Integer(rq));
            }
            let denominator = if denominator.len() == 1 {
              denominator.into_iter().next().unwrap()
            } else {
              times(denominator)
            };
            let root = power_two(&denominator, &make_rational(-p_exp, d_exp))?;
            return times_ast(&[coefficient, root]);
          }
          if sp == 1 && sq == 1 {
            // Nothing to extract: keep the radical merged (skip the
            // distribution below and every later rewrite of this power).
            // As the canonical power node, so that evaluating the result
            // again gives it back unchanged.
            return Ok(pow2(base.clone(), exp.clone()));
          }
          let mut radicand_factors: Vec<Expr> = Vec::new();
          if rp != 1 || rq != 1 {
            radicand_factors.push(make_rational(rp, rq));
          }
          radicand_factors.extend(rest.iter().cloned());
          let radicand = if radicand_factors.len() == 1 {
            radicand_factors.into_iter().next().unwrap()
          } else {
            times(radicand_factors)
          };
          let lone_reciprocal = rp == 1
            && rq == 1
            && matches!(&radicand, Expr::BinaryOp { op: BinaryOperator::Power, right, .. }
              if matches!(right.as_ref(), Expr::Integer(-1)));
          let root = if lone_reciprocal {
            // `4/Log[2]` leaves `1/Log[2]` under the root, which is the
            // reciprocal of a root.
            power_two(&radicand, exp)?
          } else {
            pow2(radicand, exp.clone())
          };
          return times_ast(&[coefficient, root]);
        }
        let rest_has_nonnumeric =
          rest.iter().any(|f| !is_numeric_like_extended(f));
        let pow_numeric_has_coeff = match &pow_numeric {
          Expr::Integer(n) => n.abs() > 1,
          Expr::FunctionCall { name, args }
            if name == "Times" && !args.is_empty() =>
          {
            matches!(
              &args[0],
              Expr::Integer(n) if n.abs() > 1
            ) || matches!(
              &args[0],
              Expr::FunctionCall { name: rn, args: ra }
                if rn == "Rational" && ra.len() == 2
            )
          }
          _ => false,
        };
        if rest_has_nonnumeric || pow_numeric_has_coeff {
          let rest_expr = if rest.len() == 1 {
            rest.into_iter().next().unwrap()
          } else {
            times(rest)
          };
          let pow_rest = power_two(&rest_expr, exp)?;
          return times_ast(&[pow_numeric, pow_rest]);
        }
      }
      // A negative numeric factor gives up its magnitude and leaves its sign
      // with the symbolic rest: `(-2 p)^(3/2)` is `2*Sqrt[2]*(-p)^(3/2)`,
      // `(-3 p)^(1/3)` is `3^(1/3)*(-p)^(1/3)`, as in wolframscript.
      let negative_magnitude = |e: &Expr| -> Option<Expr> {
        match e {
          Expr::Integer(n) if *n <= -2 => Some(Expr::Integer(-n)),
          Expr::FunctionCall { name, args }
            if name == "Rational"
              && args.len() == 2
              && matches!(&args[0], Expr::Integer(p) if *p < 0)
              && matches!(&args[1], Expr::Integer(q) if *q > 0) =>
          {
            let (Expr::Integer(p), Expr::Integer(q)) = (&args[0], &args[1])
            else {
              return None;
            };
            Some(make_rational(-p, *q))
          }
          _ => None,
        }
      };
      if let Some(idx) =
        factors.iter().position(|f| negative_magnitude(f).is_some())
        && factors.iter().enumerate().any(|(i, f)| {
          i != idx && !crate::functions::predicate_ast::is_numeric_q(f)
        })
      {
        let magnitude = negative_magnitude(factors[idx]).unwrap();
        let mut rest = vec![Expr::Integer(-1)];
        rest.extend(
          factors
            .iter()
            .enumerate()
            .filter(|(i, _)| *i != idx)
            .map(|(_, f)| (*f).clone()),
        );
        let negated_rest = times_ast(&rest)?;
        return times_ast(&[
          power_two(&magnitude, exp)?,
          power_two(&negated_rest, exp)?,
        ]);
      }
    }
  }

  // Sqrt[x]^n → x^(n/2)
  if is_sqrt(base).is_some()
    && let Expr::Integer(n) = exp
  {
    let sqrt_arg = is_sqrt(base).unwrap();
    if *n == 2 {
      return Ok(sqrt_arg.clone());
    }
    // Sqrt[x]^n = x^(n/2)
    return power_two(sqrt_arg, &make_rational(*n, 2));
  }

  // (base^exp1)^exp2 -> base^(exp1*exp2) when outer exponent is integer
  // Handles both BinaryOp::Power and FunctionCall Power forms
  if let Expr::Integer(e2) = exp {
    let inner = match base {
      Expr::BinaryOp {
        op: BinaryOperator::Power,
        left,
        right,
      } => Some((left.as_ref(), right.as_ref())),
      Expr::FunctionCall { name, args: fargs }
        if name == "Power" && fargs.len() == 2 =>
      {
        Some((&fargs[0], &fargs[1]))
      }
      _ => None,
    };
    if let Some((inner_base, inner_exp)) = inner {
      match inner_exp {
        Expr::Integer(e1) => {
          let combined = *e1 * *e2;
          return power_two(inner_base, &Expr::Integer(combined));
        }
        // (base^(p/q))^n → base^(p*n/q)
        Expr::FunctionCall { name, args: ra }
          if name == "Rational"
            && ra.len() == 2
            && matches!(&ra[0], Expr::Integer(_))
            && matches!(&ra[1], Expr::Integer(_)) =>
        {
          if let (Expr::Integer(p), Expr::Integer(q)) = (&ra[0], &ra[1]) {
            let new_p = p * e2;
            let new_exp = make_rational(new_p, *q);
            return power_two(inner_base, &new_exp);
          }
        }
        // (base^symbolic_exp)^n → base^(symbolic_exp * n)
        // Wolfram combines whenever the outer exponent is an integer,
        // regardless of the inner exponent or base.
        _ => {
          let new_exp = times_ast(&[inner_exp.clone(), Expr::Integer(*e2)])?;
          return power_two(inner_base, &new_exp);
        }
      }
    }
  }

  // (base^inner_exp)^outer_exp where the outer exponent is a machine Real or an
  // exact non-integer rational, and the inner exponent is numeric with absolute
  // value strictly less than 1. Wolfram only combines exponents under these
  // conditions so the result stays on the principal branch of the complex
  // power: `Sqrt[Sqrt[z]]` → `z^(1/4)` and `(z^(-3/4))^(1/2)` → `z^(-3/8)`,
  // while inner exponents with |p| ≥ 1 are left as-is (`(a^2)^3.` stays
  // `(a^2)^3.`, `Sqrt[z^(5/4)]` stays `Sqrt[z^(5/4)]`).
  // Any other outer exponent — symbolic, irrational or complex — combines
  // under the same conditions: `(x^(1/3))^y` is `x^(y/3)` and
  // `(2^(1/3))^x` is `2^(x/3)`, while `(2^x)^(1/3)` stays put.
  if !matches!(exp, Expr::Integer(_) | Expr::BigInteger(_)) {
    let inner = match base {
      Expr::BinaryOp {
        op: BinaryOperator::Power,
        left,
        right,
      } => Some((left.as_ref(), right.as_ref())),
      Expr::FunctionCall { name, args: fargs }
        if name == "Power" && fargs.len() == 2 =>
      {
        Some((&fargs[0], &fargs[1]))
      }
      _ => None,
    };
    // `Sqrt[x]` is stored as its own head, so expose its 1/2 exponent too.
    let half = make_rational(1, 2);
    let inner = inner.or_else(|| is_sqrt(base).map(|arg| (arg, &half)));
    // A base known to be a positive real has a single real power, so the
    // exponents always combine there (`Sqrt[Pi^(-1)]` = `Pi^(-1/2)`,
    // `Sqrt[Pi^2]` = `Pi`) — the |p| < 1 restriction only guards bases whose
    // sign is unknown.
    if let Some((inner_base, inner_exp)) = inner
      && (inner_exp_abs_lt_one(inner_exp)
        || is_pos_numeric(inner_base) && is_real_numeric(inner_exp))
    {
      let new_exp = times_ast(&[inner_exp.clone(), exp.clone()])?;
      return power_two(inner_base, &new_exp);
    }
  }

  // (Power[-1, Rational[p,q]])^n → simplify (-1)^(p*n/q)
  // Handles both FunctionCall and BinaryOp representations of Power
  if let Expr::Integer(n) = exp {
    let (inner_base, inner_exp) = match base {
      Expr::FunctionCall { name, args: fargs }
        if name == "Power" && fargs.len() == 2 =>
      {
        (Some(&fargs[0]), Some(&fargs[1]))
      }
      Expr::BinaryOp {
        op: BinaryOperator::Power,
        left,
        right,
      } => (Some(left.as_ref()), Some(right.as_ref())),
      _ => (None, None),
    };
    if let (Some(ib), Some(ie)) = (inner_base, inner_exp)
      && matches!(ib, Expr::Integer(-1))
      && let Some((p, q)) = expr_to_rational(ie)
    {
      let new_p = p * n;
      let new_q = q;
      return simplify_neg1_rational_power(new_p, new_q);
    }
  }

  // (Times[-1, Power[-1, Rational[p,q]]])^n or (UnaryMinus[Power[-1, Rational[p,q]]])^n
  // → (-1)^n * ((-1)^(p/q))^n = (-1)^(n + n*p/q) = (-1)^(n*(q+p)/q)
  // Handles both FunctionCall and BinaryOp representations of the inner Power
  if let Expr::Integer(n) = exp {
    let inner_power = match base {
      Expr::FunctionCall { name, args: targs }
        if name == "Times"
          && targs.len() == 2
          && matches!(&targs[0], Expr::Integer(-1)) =>
      {
        Some(&targs[1])
      }
      Expr::UnaryOp {
        op: UnaryOperator::Minus,
        operand,
      } => Some(operand.as_ref()),
      _ => None,
    };
    if let Some(inner) = inner_power {
      let (inner_base, inner_exp) = match inner {
        Expr::FunctionCall {
          name: pname,
          args: pargs,
        } if pname == "Power" && pargs.len() == 2 => {
          (Some(&pargs[0]), Some(&pargs[1]))
        }
        Expr::BinaryOp {
          op: BinaryOperator::Power,
          left,
          right,
        } => (Some(left.as_ref()), Some(right.as_ref())),
        _ => (None, None),
      };
      if let (Some(ib), Some(ie)) = (inner_base, inner_exp)
        && matches!(ib, Expr::Integer(-1))
        && let Some((p, q)) = expr_to_rational(ie)
      {
        let new_p = n * (q + p);
        let new_q = q;
        return simplify_neg1_rational_power(new_p, new_q);
      }
    }
  }

  // I^n cycles with period 4: I^0=1, I^1=I, I^2=-1, I^3=-I
  if let Expr::Identifier(name) = base
    && name == "I"
    && let Expr::Integer(n) = exp
  {
    let r = ((*n % 4) + 4) % 4; // always non-negative mod
    return Ok(match r {
      0 => Expr::Integer(1),
      1 => id_expr("I"),
      2 => Expr::Integer(-1),
      3 => negate_expr(id_expr("I")),
      _ => unreachable!(),
    });
  }

  // (a + b*I)^n for an exact complex base and an integer exponent. A
  // negative exponent raises |n| here and hands the reciprocal to
  // `divide_two`, which owns the exact complex division — the reason
  // `1/(1 + I)` evaluated long before `(1 + I)^(-1)` did.
  if let Expr::Integer(n) = exp
    && (*n >= 2 || *n <= -1)
    && let Some(base_c) = try_extract_complex_exact_big(base)
    && !num_traits::Zero::is_zero(&base_c.1.0)
  {
    // Exponentiation by squaring in exact big rationals.
    let one = (BigInt::from(1), BigInt::from(1));
    let mut result = (one, (BigInt::from(0), BigInt::from(1)));
    let mut square = base_c;
    let mut remaining = n.unsigned_abs();
    while remaining > 0 {
      if remaining & 1 == 1 {
        result = big_complex_mul(&result, &square);
      }
      remaining >>= 1;
      if remaining > 0 {
        square = big_complex_mul(&square, &square);
      }
    }
    let raised = big_complex_to_expr(&result);
    return if *n < 0 {
      divide_two(&Expr::Integer(1), &raised)
    } else {
      Ok(raised)
    };
  }

  // E^(k*I*Pi) → Cos[k*Pi] + I*Sin[k*Pi] for integer and half-integer multiples of Pi.
  // Wolfram only evaluates Exp[I*k*Pi] using Euler's formula when k has denominator 1 or 2
  // (i.e., multiples of Pi or Pi/2). For other rational multiples like Pi/3, Pi/4, Pi/6,
  // the expression is left unevaluated.
  if matches!(base, Expr::Constant(c) if c == "E")
    && let Some((numer, denom)) = try_extract_i_pi_rational_multiple(exp)
    && (denom == 1 || denom == 2)
  {
    // Build the symbolic argument k*Pi
    let k_pi = make_rational_times_pi(numer, denom);
    // Evaluate Cos[k*Pi] and Sin[k*Pi] symbolically
    let cos_val = cos_ast(std::slice::from_ref(&k_pi))?;
    let sin_val = sin_ast(&[k_pi])?;
    // Build result: cos_val + I*sin_val
    let sin_is_zero = matches!(&sin_val, Expr::Integer(0));
    let cos_is_zero = matches!(&cos_val, Expr::Integer(0));
    if sin_is_zero {
      return Ok(cos_val);
    }
    let i_expr = id_expr("I");
    let imag_term = if matches!(&sin_val, Expr::Integer(1)) {
      i_expr
    } else if matches!(&sin_val, Expr::Integer(-1)) {
      negate_expr(i_expr)
    } else {
      times(vec![sin_val, i_expr])
    };
    if cos_is_zero {
      return Ok(imag_term);
    }
    return Ok(plus(vec![cos_val, imag_term]));
  }

  if matches!(base, Expr::Constant(c) if c == "E")
    && let Some(turned) = exp_of_complex_turn(exp)?
  {
    return Ok(turned);
  }

  // E^(a + k*I*Pi) → E^a * E^(k*I*Pi), when k*I*Pi appears as a Plus term
  // and has denominator 1 or 2 (so E^(k*I*Pi) evaluates to ±1 or ±I).
  // This keeps the non-Pi part symbolic rather than forcing a numeric f64 value
  // (e.g. E^(3 + I*Pi) → -E^3 instead of ≈ -20.0855 + 2.46e-15 I).
  // When the exponent contains a Real, skip this split so the numeric complex
  // Euler path below can fully evaluate (e.g. E^(log2 + I*Pi) → -2.).
  if matches!(base, Expr::Constant(c) if c == "E") && !contains_real(exp) {
    let plus_args: Option<Vec<&Expr>> = match exp {
      Expr::FunctionCall { name, args }
        if name == "Plus" && args.len() >= 2 =>
      {
        Some(args.iter().collect())
      }
      Expr::BinaryOp {
        op: BinaryOperator::Plus,
        left,
        right,
      } => Some(vec![left.as_ref(), right.as_ref()]),
      _ => None,
    };
    if let Some(terms) = plus_args {
      let mut i_pi_term: Option<&Expr> = None;
      let mut other_terms: Vec<&Expr> = Vec::new();
      for t in &terms {
        if i_pi_term.is_none()
          && let Some((_, d)) = try_extract_i_pi_rational_multiple(t)
          && (d == 1 || d == 2)
        {
          i_pi_term = Some(*t);
        } else {
          other_terms.push(*t);
        }
      }
      if let Some(ipi) = i_pi_term
        && !other_terms.is_empty()
        // Only split when the remaining terms are fully numeric (matches
        // Wolfram): e.g. E^(2+I*Pi)→-E^2 but E^(a+I*Pi) stays unevaluated.
        && other_terms.iter().all(|t| {
          is_numeric_constant(t)
            || crate::functions::predicate_ast::is_numeric_q(t)
        })
        // A second imaginary part keeps the exponent together
        // (`E^(2 I + I Pi)`).
        && !other_terms.iter().any(|t| {
          crate::functions::assumed_sign::mentions_imaginary_unit(t)
        })
      {
        let rest_exp = if other_terms.len() == 1 {
          other_terms[0].clone()
        } else {
          plus(other_terms.into_iter().cloned().collect())
        };
        let e_sym = base.clone();
        let e_rest = power_two(&e_sym, &rest_exp)?;
        let e_ipi = power_two(&e_sym, ipi)?;
        return crate::functions::times_ast(&[e_rest, e_ipi]);
      }
    }
  }

  // E^(complex) → Euler's formula: E^(a + b*I) = E^a * (Cos[b] + I*Sin[b])
  // Only apply for purely numeric exponents that contain at least one inexact
  // (Real/BigFloat) component. For exact symbolic complex exponents like `I`
  // or `I*Pi/3`, leave the expression symbolic (Wolfram does the same).
  if matches!(base, Expr::Constant(c) if c == "E")
    && try_extract_i_pi_rational_multiple(exp).is_none()
    && contains_real(exp)
  {
    // Try float complex extraction for the exponent
    if let Some((re, im)) = try_extract_complex_float(exp)
      && im != 0.0
    {
      let mag = re.exp();
      let cos_val = im.cos();
      let sin_val = im.sin();
      let real_part = mag * cos_val;
      let imag_part = mag * sin_val;
      if imag_part == 0.0 {
        return Ok(Expr::Real(real_part));
      }
      if real_part == 0.0 {
        return Ok(times2(Expr::Real(imag_part), id_expr("I")));
      }
      return Ok(build_complex_float_expr(real_part, imag_part));
    }
  }

  // Special case: 0^0 is Indeterminate (matches Wolfram)
  let base_is_zero = matches!(base, Expr::Integer(0))
    || matches!(base, Expr::Real(f) if *f == 0.0);
  let exp_is_zero = matches!(exp, Expr::Integer(0))
    || matches!(exp, Expr::Real(f) if *f == 0.0);
  if base_is_zero && exp_is_zero {
    emit_power_indet("Power", &expr_to_string(base), &expr_to_string(exp));
    return Ok(id_expr("Indeterminate"));
  }

  // Special case: 0^(negative) = ComplexInfinity (with warning).
  // wolframscript renders the warning two different ways: `0^-1` (exponent
  // exactly -1) is the reciprocal `1/0`, shown as a stacked fraction, while
  // `0^-n` for any other negative exponent is shown as `0` with a superscript
  // exponent.
  if base_is_zero
    && let Some(e) = expr_to_num(exp)
    && e < 0.0
  {
    let base_str = expr_to_string(base);
    let rational_exp = match exp {
      Expr::FunctionCall { name, args } if name == "Rational" => {
        match args.as_slice() {
          [Expr::Integer(p), Expr::Integer(q)] => Some((*p, *q)),
          _ => None,
        }
      }
      _ => None,
    };
    // (Only an exact -1: `0^-1.` keeps its superscript.)
    if matches!(exp, Expr::Integer(-1)) {
      crate::emit_message(&format_infy_fraction_2d(
        "Power::infy: Infinite expression ",
        "1",
        &base_str,
      ));
    } else if rational_exp == Some((-1, 2)) {
      // `0^(-1/2)` is typeset as the reciprocal square root `1/Sqrt[0]`.
      crate::emit_message(&format_infy_fraction_2d(
        "Power::infy: Infinite expression ",
        "1",
        &format!("Sqrt[{base_str}]"),
      ));
    } else if let Some((p, q)) = rational_exp {
      // A negative fraction in a superscript is parenthesized: `0^-(3/2)`.
      crate::emit_message(&format_power_infy_2d(
        &base_str,
        &format!("-({}/{q})", -p),
      ));
    } else {
      let exp_str = expr_to_string(exp);
      crate::emit_message(&format_power_infy_2d(&base_str, &exp_str));
    }
    return Ok(id_expr("ComplexInfinity"));
  }

  // Special case: integer base with negative integer exponent -> Rational
  if let (Expr::Integer(b), Expr::Integer(e)) = (base, exp)
    && *e < 0
  {
    // b^(-n) = 1 / b^n = Rational[1, b^n]
    let pos_exp = (-*e) as u32;
    if let Some(denom) = b.checked_pow(pos_exp) {
      return Ok(make_rational(1, denom));
    }
  }

  // BigInteger base with negative integer exponent -> Rational. Mirrors the
  // Integer case above so a reciprocal like `Power[BigInteger(6), -1]` folds to
  // `1/6` rather than lingering as an unevaluated Power. Without this, a
  // polynomial-over-factorial such as LaguerreL[3, x] (denominator built as a
  // BigInteger) left a `Power[6, -1]` factor that failed to cancel after a
  // numeric substitution, e.g. `LaguerreL[3, x] /. x -> 3` printing `6/6`.
  if let (Expr::BigInteger(b), Expr::Integer(e)) = (base, exp)
    && *e < 0
    && *b != BigInt::from(0)
  {
    let pos_exp = (-*e) as u32;
    let denom = num_traits::pow::pow(b.clone(), pos_exp as usize);
    return Ok(make_rational_expr(&BigInt::from(1), &denom));
  }

  // Special case: Rational^Integer -> exact rational result
  if let Expr::FunctionCall {
    name: rname,
    args: rargs,
  } = base
    && rname == "Rational"
    && rargs.len() == 2
    && let (Expr::Integer(num), Expr::Integer(den)) = (&rargs[0], &rargs[1])
    && let Expr::Integer(e) = exp
  {
    if *e > 0 {
      let pe = *e as u32;
      if let (Some(new_num), Some(new_den)) =
        (num.checked_pow(pe), den.checked_pow(pe))
      {
        return Ok(make_rational(new_num, new_den));
      }
    } else if *e < 0 {
      // (a/b)^(-n) = (b/a)^n = b^n / a^n
      let pe = (-*e) as u32;
      if let (Some(new_num), Some(new_den)) =
        (den.checked_pow(pe), num.checked_pow(pe))
      {
        return Ok(make_rational(new_num, new_den));
      }
    }
  }

  // `(r c)^(-n/d)` for a positive rational `r` and named positive constants
  // `c` flips to `(c^-1/r)^(n/d)`, the same rule the plain-rational base
  // takes below: `1/Sqrt[Pi/2]` prints as `Sqrt[2/Pi]`. Only a base that is a
  // genuine fraction flips — wolframscript leaves `1/Sqrt[2 Pi]` alone, just
  // as it leaves `1/Sqrt[3]` alone, and flipping it would bounce against the
  // reciprocal normalization forever.
  if let Expr::FunctionCall {
    name: ename,
    args: eargs,
  } = exp
    && ename == "Rational"
    && eargs.len() == 2
    && let (Expr::Integer(n), Expr::Integer(d)) = (&eargs[0], &eargs[1])
    && *n < 0
    && *d > 0
    && let Some((p, q, constants)) = split_positive_rational_and_constants(base)
    && q > 1
  {
    let mut factors = vec![make_rational(q, p)];
    for c in constants {
      factors.push(power_two(&c, &Expr::Integer(-1))?);
    }
    let flipped_base = times_ast(&factors)?;
    return power_two(&flipped_base, &make_rational(-*n, *d));
  }

  // A unit-fraction base flips to its denominator: `(1/2)^x` is `2^(-x)`,
  // `(1/4)^(1/3)` is `2^(-2/3)`. Integer exponents compute directly, and a
  // complex number exponent keeps the fraction (`(1/2)^I`, though
  // `(1/2)^(I x)` is `2^(-I x)`).
  if let Expr::FunctionCall { name, args: rargs } = base
    && name == "Rational"
    && rargs.len() == 2
    && let (Expr::Integer(1), Expr::Integer(q)) = (&rargs[0], &rargs[1])
    && *q > 1
    && !matches!(
      exp,
      Expr::Integer(_)
        | Expr::BigInteger(_)
        | Expr::Real(_)
        | Expr::BigFloat(..)
    )
    && !(matches!(exp, Expr::Identifier(i) if i == "I")
      || matches!(try_extract_complex_exact(exp), Some((_, (im_n, _))) if im_n != 0))
  {
    let negated = times_ast(&[Expr::Integer(-1), exp.clone()])?;
    return power_two(&Expr::Integer(*q), &negated);
  }

  // Any other fraction below 1 flips to its reciprocal to drop a bare
  // minus sign from the exponent: `(2/3)^(-x)` is `(3/2)^x`,
  // `(2/3)^(-a b)` is `(3/2)^(a b)`. Other coefficients stay —
  // `(2/3)^(-2 x)` — and so does a fraction above 1: `(3/2)^(-x)`.
  if let Expr::FunctionCall { name, args: rargs } = base
    && name == "Rational"
    && rargs.len() == 2
    && let (Expr::Integer(p), Expr::Integer(q)) = (&rargs[0], &rargs[1])
    && *p > 1
    && p < q
    && let Expr::FunctionCall {
      name: ename,
      args: eargs,
    } = exp
    && ename == "Times"
    && eargs.len() >= 2
    && matches!(&eargs[0], Expr::Integer(-1))
  {
    let rest = if eargs.len() == 2 {
      eargs[1].clone()
    } else {
      times(eargs[1..].to_vec())
    };
    return power_two(&make_rational(*q, *p), &rest);
  }

  // `(c^-1/q)^(n/d)` — see `flip_unit_fraction_radicand`.
  if let Expr::FunctionCall {
    name: ename,
    args: eargs,
  } = exp
    && ename == "Rational"
    && eargs.len() == 2
    && let (Expr::Integer(n), Expr::Integer(d)) = (&eargs[0], &eargs[1])
    && *n > 0
    && *d > 0
    && let Some(flipped_base) = flip_unit_fraction_radicand(base)?
  {
    return power_two(&flipped_base, &make_rational(-*n, *d));
  }

  // The same for a fraction whose parts do not both fit a machine integer.
  if let Expr::FunctionCall { name, args: parts } = base
    && name == "Rational"
    && let [p, q] = &parts[..]
    && parts.iter().any(|e| matches!(e, Expr::BigInteger(_)))
    && let (Some(p), Some(q)) = (expr_to_bigint(p), expr_to_bigint(q))
    && p > BigInt::from(0)
    && q > BigInt::from(0)
    && let Expr::FunctionCall { name, args: parts } = exp
    && name == "Rational"
    && let [Expr::Integer(n), Expr::Integer(d)] = &parts[..]
    && *d > 2
    && let Some(result) = rational_base_radical(&p, &q, *n, *d)
  {
    return result;
  }

  // Special case: Rational^Rational — keep the result exact/symbolic
  // rather than falling through to numeric evaluation.
  if let Expr::FunctionCall {
    name: rname,
    args: rargs,
  } = base
    && rname == "Rational"
    && rargs.len() == 2
    && let (Expr::Integer(p), Expr::Integer(q)) = (&rargs[0], &rargs[1])
    && *q > 0
    && let Expr::FunctionCall {
      name: ename,
      args: eargs,
    } = exp
    && ename == "Rational"
    && eargs.len() == 2
    && let (Expr::Integer(n), Expr::Integer(d)) = (&eargs[0], &eargs[1])
    && *d > 0
  {
    // Negative rational base: route through the shared negative-base rule so
    // (-1/8)^(1/3) stays exact as (-1)^(1/3)/2 instead of going numeric.
    if *p < 0 {
      return negative_base_rational_power(&make_rational(-*p, *q), *n, *d);
    }
    if *p > 0
      && *d > 2
      && let Some(result) =
        rational_base_radical(&BigInt::from(*p), &BigInt::from(*q), *n, *d)
    {
      return result;
    }
    // For a negative exponent, flip the base: (p/q)^(-n/d) = (q/p)^(n/d).
    // Only do this flip when p > 0 so the flipped base is still a plain
    // positive rational (handling signs of p is tricky and uncommon).
    if *n < 0 && *p > 0 {
      let flipped_base = make_rational(*q, *p);
      let flipped_exp = make_rational(-*n, *d);
      return power_two(&flipped_base, &flipped_exp);
    }
    // Positive rational exponent with p > 0 and n > 1: rewrite as
    // ((p/q)^n)^(1/d). (p/q)^n is an exact rational, then raising to
    // 1/d delegates to the Integer^Rational / Sqrt simplifier.
    if *n > 1 && *p > 0 {
      let base_to_n = power_two(base, &Expr::Integer(*n))?;
      // Only recurse further if the integer power actually simplified
      // down to a plain rational/integer (otherwise we risk recursion).
      let simplified =
        matches!(&base_to_n, Expr::Integer(_) | Expr::BigInteger(_))
          || matches!(
            &base_to_n,
            Expr::FunctionCall { name, .. } if name == "Rational"
          );
      if simplified {
        let one_over_d = make_rational(1, *d);
        return power_two(&base_to_n, &one_over_d);
      }
    }
    // n == 1 with d == 2: delegate to sqrt_ast for exact simplification.
    if *n == 1 && *d == 2 && *p > 0 {
      return crate::functions::sqrt_ast(std::slice::from_ref(base));
    }
    // n == 1 with d > 2 (e.g. (8/27)^(1/3)): try to extract the d-th root
    // of the numerator and denominator separately. If both simplify to
    // plain integers/rationals, the quotient is the exact answer;
    // otherwise keep the expression unevaluated.
    if *n == 1 && *d > 2 && *p > 0 {
      let exp_1d = make_rational(1, *d);
      let p_root = power_two(&Expr::Integer(*p), &exp_1d)?;
      let q_root = power_two(&Expr::Integer(*q), &exp_1d)?;
      let is_plain = |e: &Expr| -> bool {
        matches!(e, Expr::Integer(_) | Expr::BigInteger(_))
          || matches!(e,
            Expr::FunctionCall { name, .. } if name == "Rational")
      };
      if is_plain(&p_root) && is_plain(&q_root) {
        return divide_ast(&[p_root, q_root]);
      }
      return Ok(pow2(base.clone(), exp.clone()));
    }
  }

  // Perfect rational root for an integer/BigInteger base, handling bases
  // beyond i128: with gcd(numer, denom) == 1, b^(numer/denom) is an integer
  // iff b is a perfect denom-th power r^denom, giving r^numer. Covers e.g.
  // (10^60)^(1/2) = 10^30 and GeometricMean[{10^20, 10^20, 10^20}] = 10^20.
  if let Expr::FunctionCall { name, args: rargs } = exp
    && name == "Rational"
    && rargs.len() == 2
    && let (Expr::Integer(numer), Expr::Integer(denom)) = (&rargs[0], &rargs[1])
    && *numer > 0
    && *denom > 0
    && *denom <= u32::MAX as i128
    && *numer <= u32::MAX as i128
  {
    // b >= 0 so 0^(p/q) = 0 and 1^(p/q) = 1 are also simplified (nth_root(0)
    // = 0 and nth_root(1) = 1 are perfect powers of themselves).
    let bb_opt: Option<BigInt> = match base {
      Expr::Integer(b) if *b >= 0 => Some(BigInt::from(*b)),
      Expr::BigInteger(b) if *b >= BigInt::from(0) => Some(b.clone()),
      _ => None,
    };
    if let Some(bb) = bb_opt {
      let r = bb.nth_root(*denom as u32);
      if r.pow(*denom as u32) == bb {
        return Ok(bigint_to_expr(r.pow(*numer as u32)));
      }
    }
  }

  // Negative BigInteger base with a rational exponent: same sign-splitting
  // rule as the Integer case below, for bases beyond i128.
  if let Expr::BigInteger(b) = base
    && *b < BigInt::from(0)
    && let Expr::FunctionCall { name, args: rargs } = exp
    && name == "Rational"
    && rargs.len() == 2
    && let (Expr::Integer(numer), Expr::Integer(denom)) = (&rargs[0], &rargs[1])
    && *denom > 0
  {
    let magnitude = bigint_to_expr(-b.clone());
    return negative_base_rational_power(&magnitude, *numer, *denom);
  }

  // A positive base beyond i128 splits like any other, `(10^41)^(1/3)` is
  // `10^13 10^(2/3)`.
  if let Expr::BigInteger(b) = base
    && let Expr::FunctionCall { name, args: rargs } = exp
    && name == "Rational"
    && let [Expr::Integer(numer), Expr::Integer(denom)] = &rargs[..]
    && *denom > 0
    && let Some(split) = integer_radical(b, numer.abs(), *denom)
  {
    let split = split?;
    return if *numer > 0 {
      Ok(split)
    } else {
      crate::evaluator::evaluate_function_call_ast(
        "Power",
        &[split, Expr::Integer(-1)],
      )
    };
  }

  // Special case: Integer^Rational — keep symbolic unless result is exact integer
  if let Expr::Integer(b) = base
    && let Expr::FunctionCall { name, args: rargs } = exp
    && name == "Rational"
    && rargs.len() == 2
    && let (Expr::Integer(numer), Expr::Integer(denom)) = (&rargs[0], &rargs[1])
  {
    // (Exact perfect-power roots are handled by the unified BigInt block
    // above, before reaching here.)
    // (-1)^(p/q) → simplify via simplify_neg1_rational_power
    if *b == -1 {
      return simplify_neg1_rational_power(*numer, *denom);
    }
    // Negative base (other than -1): (-n)^(p/q) = (-1)^(p/q) * n^(p/q),
    // re-merged into the radicand where wolframscript keeps it merged.
    if *b < -1 && *denom > 0 {
      return negative_base_rational_power(&Expr::Integer(-*b), *numer, *denom);
    }
    // Handle negative rational exponents for integer bases: b^(-p/q) = 1 / b^(p/q)
    // This allows the positive prime factorization code below to simplify the radical.
    // Only applies when base is a positive integer (not symbolic expressions).
    if *numer < 0 && *denom > 0 && *b > 1 {
      let pos_exp = make_rational(-*numer, *denom);
      let pos_result = power_two(base, &pos_exp)?;
      // Only simplify if the positive power actually reduced
      // (avoid infinite recursion when the positive power stays symbolic)
      if !matches!(
        &pos_result,
        Expr::BinaryOp {
          op: BinaryOperator::Power,
          ..
        }
      ) && !matches!(&pos_result, Expr::FunctionCall { name, .. } if name == "Power")
        && is_sqrt(&pos_result).is_none()
      {
        return divide_ast(&[Expr::Integer(1), pos_result]);
      }
      // A perfect-power base reduced to a single smaller power
      // (`4^(1/3)` → `2^(2/3)`): the reciprocal is that power negated,
      // `4^(-1/3)` → `2^(-2/3)`.
      let (new_base, new_exp) = extract_base_exponent(&pos_result);
      if let (Expr::Integer(nb), Expr::FunctionCall { name, args: ea }) =
        (&new_base, &new_exp)
        && *nb != *b
        && name == "Rational"
        && ea.len() == 2
        && let (Expr::Integer(en), Expr::Integer(ed)) = (&ea[0], &ea[1])
      {
        return Ok(pow2(new_base.clone(), make_rational(-*en, *ed)));
      }
    }
    if *numer > 0
      && *denom > 0
      && *b > 0
      && let Some(split) = integer_radical(&BigInt::from(*b), *numer, *denom)
    {
      return split;
    }

    // Not exact — keep symbolic
    return Ok(pow2(base.clone(), exp.clone()));
  }

  // Integer^Integer with non-negative exponent: use exact BigInt arithmetic
  if let (Expr::Integer(b), Expr::Integer(e)) = (base, exp)
    && *e >= 0
  {
    let base_big = BigInt::from(*b);
    let result = num_traits::pow::pow(base_big, *e as usize);
    return Ok(bigint_to_expr(result));
  }

  // BigInteger base with integer exponent
  if let (Expr::BigInteger(b), Expr::Integer(e)) = (base, exp)
    && *e >= 0
  {
    let result = num_traits::pow::pow(b.clone(), *e as usize);
    return Ok(bigint_to_expr(result));
  }

  // An integer raised to a negative power is the exact reciprocal. Without
  // this the call fell through to the f64 path, which held exactness only
  // while the denominator fitted in an i128: `10^-50` came back as the
  // machine real `1.*^-50`, and `10^-400` underflowed all the way to the
  // integer `0`, making `10^-400 == 0` answer True.
  {
    let big_base = match base {
      Expr::Integer(b) => Some(BigInt::from(*b)),
      Expr::BigInteger(b) => Some(b.clone()),
      _ => None,
    };
    if let (Some(b), Expr::Integer(e)) = (big_base, exp)
      && *e < 0
      && !num_traits::Zero::is_zero(&b)
    {
      let den = num_traits::pow::pow(b, e.unsigned_abs() as usize);
      return Ok(make_rational_expr(&BigInt::from(1), &den));
    }
  }

  // x^(1/2) → delegate to sqrt_ast for symbolic simplification
  // This must come before the numeric evaluation to preserve exact results.
  if is_half(exp) {
    return crate::functions::sqrt_ast(std::slice::from_ref(base));
  }

  // A real-valued symbolic constant base (Pi, GoldenRatio, EulerGamma, …)
  // raised to an inexact (machine-real) exponent numericizes under contagion,
  // matching wolframscript (`Pi^0.5` = 1.7724…, `Pi^2.0` = 9.8696…). The numeric
  // path below uses `expr_to_num`, which does not resolve named constants, so
  // substitute the base's value here. E is handled by the exp/BigFloat paths.
  if matches!(exp, Expr::Real(_))
    && matches!(base, Expr::Constant(_) | Expr::Identifier(_))
    && !matches!(base, Expr::Constant(c) if c == "E")
    && let Some(bv) = try_eval_to_f64(base)
  {
    return power_two(&Expr::Real(bv), exp);
  }

  // If either operand is Real, result is Real (even if whole number)
  let has_real = matches!(base, Expr::Real(_)) || matches!(exp, Expr::Real(_));

  if let (Some(a), Some(b)) = (expr_to_num(base), expr_to_num(exp)) {
    // A machine-real base with an exact Integer exponent must use
    // wolframscript's multiplication chains rather than libm pow — the
    // two round differently in the last ULP.
    // A machine real to an exact half-integer power: see
    // `machine_half_power`.
    let half_power = match exp {
      Expr::FunctionCall { name, args }
        if name == "Rational" && has_real && a > 0.0 =>
      {
        match args.as_slice() {
          [Expr::Integer(p), Expr::Integer(2)] => Some(
            crate::functions::math_ast::numeric_utils::machine_half_power(
              a, *p,
            ),
          ),
          _ => None,
        }
      }
      _ => None,
    };
    let result = if let Some(v) = half_power {
      v
    } else if let (true, Expr::Integer(e)) = (has_real, exp) {
      wolfram_powi(a, *e)
    } else {
      a.powf(b)
    };
    if result.is_nan() && a < 0.0 {
      // Negative base with fractional exponent: use complex arithmetic
      // (-x)^r = x^r * e^(i*pi*r) = x^r * (cos(pi*r) + i*sin(pi*r))
      let pos_base = a.abs();
      let half_power = match exp {
        Expr::FunctionCall { name, args } if name == "Rational" => {
          match args.as_slice() {
            [Expr::Integer(p), Expr::Integer(2)] => Some(
              crate::functions::math_ast::numeric_utils::machine_half_power(
                pos_base, *p,
              ),
            ),
            _ => None,
          }
        }
        _ => None,
      };
      let angle = std::f64::consts::PI * b;
      let (re, im) = if let Some(magnitude) = half_power {
        let re = magnitude * angle.cos();
        let im = magnitude * angle.sin();
        // Round components that are noise next to the result's size.
        (
          if re.abs() < 1e-15 * magnitude {
            0.0
          } else {
            re
          },
          if im.abs() < 1e-15 * magnitude {
            0.0
          } else {
            im
          },
        )
      } else {
        // Wolfram keeps the cosine's rounding noise, so `(-2.)^0.5` is
        // `8.659560562354932*^-17 + 1.414213562373095*I`. An inexact
        // exponent takes the magnitude as Exp[b Log[|a|]], an exact one
        // as a correctly rounded power (`(-8.)^(1/3)` has magnitude 2).
        let magnitude = if matches!(exp, Expr::Real(_)) {
          (b * pos_base.ln()).exp()
        } else {
          pos_base.powf(b)
        };
        (magnitude * angle.cos(), magnitude * angle.sin())
      };
      if im == 0.0 {
        Ok(Expr::Real(re))
      } else {
        // A machine complex number keeps both parts: `0. + 1.*I`.
        Ok(build_complex_float_expr_keep_real(re, im))
      }
    } else if has_real {
      // A power past the machine range is promoted to an arbitrary-
      // precision number rather than collapsing to `Infinity`.
      if result.is_infinite()
        && let Some(promoted) =
          crate::functions::math_ast::numerical::machine_power_out_of_range(
            a,
            b,
            matches!(exp, Expr::Integer(_) | Expr::BigInteger(_)),
          )
      {
        return promoted;
      }
      if result.abs() < f64::MIN_POSITIVE
        && a != 0.0
        && a.is_finite()
        && b.is_finite()
      {
        super::trigonometric::emit_machine_underflow(&Expr::FunctionCall {
          name: "Power".to_string(),
          args: vec![base.clone(), exp.clone()].into(),
        });
      }
      Ok(Expr::Real(result))
    } else {
      // Both were integers - use num_to_expr to get Integer when result is whole
      Ok(num_to_expr(result))
    }
  } else {
    // Exact Integer exponent on a complex float: wolframscript uses the
    // same multiplication chains as for real bases (and a scaled fused
    // reciprocal for negative exponents), which the log/exp path below
    // misses by a ULP.
    // A machine complex base whose imaginary part is `0.` stays complex:
    // `(-1. + 0. I)^4` is `1. + 0.*I`, never the exact `1` a log/exp
    // round trip would give.
    if let Expr::Integer(n) = exp
      && *n != 0
      && *n != 1
      && contains_real(base)
      && let Some((a, b)) = try_extract_complex_float(base)
      && (b != 0.0 || contains_imaginary_unit(base))
    {
      let (re, im) = wolfram_powi_complex(a, b, *n);
      return Ok(machine_complex_result(re, im));
    }
    // Try complex float evaluation: z^w = exp(w * log(z))
    // Only apply when at least one operand contains an actual Real (float),
    // to avoid prematurely converting exact symbolic forms like E^(I*Pi/3).
    if (contains_real(base) || contains_real(exp))
      && let (Some((a, b)), Some((c, d))) = (
        try_extract_complex_float(base),
        try_extract_complex_float(exp),
      )
      && (b != 0.0
        || d != 0.0
        || contains_imaginary_unit(base)
        || contains_imaginary_unit(exp))
    {
      // log(z) = ln|z| + i*arg(z); `hypot` stays finite for parts past
      // 1e154, whose squares overflow.
      let abs_z = a.hypot(b);
      if abs_z == 0.0 {
        // 0^w with complex w: return 0 if Re(w)>0, else Indeterminate
        return if c > 0.0 {
          Ok(Expr::Integer(0))
        } else {
          Ok(id_expr("Indeterminate"))
        };
      }
      let (re, im) = machine_complex_powf(a, b, c, d);
      return Ok(machine_complex_result(re, im));
    }
    Ok(pow2(base.clone(), exp.clone()))
  }
}

/// Numeric payload of an `Around`: the central value together with the
/// downward/upward uncertainties. A symmetric `Around[v, d]` has
/// `minus == plus`; the asymmetric `Around[v, {δ₋, δ₊}]` form sets `asym` so
/// propagated results stay in list form.
struct AroundNum {
  value: f64,
  minus: f64,
  plus: f64,
  asym: bool,
}

/// Whether `e` is a number with an uncertainty.
pub(crate) fn is_around(e: &Expr) -> bool {
  as_around(e).is_some()
}

fn as_around(e: &Expr) -> Option<AroundNum> {
  let Expr::FunctionCall { name, args } = e else {
    return None;
  };
  // (A third argument is lost in sums, products and powers.)
  if name != "Around" || !(2..=3).contains(&args.len()) {
    return None;
  }
  let value = around_literal(&args[0])?;
  match &args[1] {
    Expr::List(items) if items.len() == 2 => {
      let minus = around_literal(&items[0])?;
      let plus = around_literal(&items[1])?;
      Some(AroundNum {
        value,
        minus,
        plus,
        asym: true,
      })
    }
    d => {
      let d = around_literal(d)?;
      Some(AroundNum {
        value,
        minus: d,
        plus: d,
        asym: false,
      })
    }
  }
}

/// f64 value of a literal number (Integer/Real/Rational), excluding symbolic
/// constants like Pi so they don't get numerically folded into an Around.
fn around_literal(e: &Expr) -> Option<f64> {
  match e {
    Expr::Integer(n) => Some(*n as f64),
    Expr::Real(f) => Some(*f),
    Expr::FunctionCall { name, args }
      if name == "Rational" && args.len() == 2 =>
    {
      match (&args[0], &args[1]) {
        (Expr::Integer(n), Expr::Integer(d)) if *d != 0 => {
          Some(*n as f64 / *d as f64)
        }
        _ => None,
      }
    }
    _ => None,
  }
}

/// A number beside an `Around`: a literal one or a numeric expression such as
/// `Pi` and `Sqrt[2]`.
fn around_number(e: &Expr) -> Option<f64> {
  around_literal(e).or_else(|| {
    crate::functions::predicate_ast::is_numeric_q(e)
      .then(|| crate::functions::math_ast::try_eval_to_f64(e))
      .flatten()
      .filter(|v| v.is_finite())
  })
}

fn make_around(value: f64, uncertainty: f64) -> Expr {
  // A zero uncertainty collapses to the bare value (matching wolframscript,
  // e.g. Cos[Around[0, 0.1]] -> 1. since the propagated uncertainty is 0).
  if uncertainty == 0.0 {
    return Expr::Real(value);
  }
  call("Around", vec![Expr::Real(value), Expr::Real(uncertainty)])
}

/// Assemble a propagated result: list-form uncertainty iff any input was
/// asymmetric, and a vanishing uncertainty collapses to the bare value.
fn make_around_general(value: f64, minus: f64, plus: f64, asym: bool) -> Expr {
  if !asym {
    return make_around(value, minus);
  }
  if minus == 0.0 && plus == 0.0 {
    return Expr::Real(value);
  }
  call(
    "Around",
    vec![
      Expr::Real(value),
      Expr::List(vec![Expr::Real(minus), Expr::Real(plus)].into()),
    ],
  )
}

/// Contribution of one argument to the (minus, plus) sides of a result,
/// through the partial derivative `c`: a positive coefficient keeps the
/// sides aligned, a negative one swaps them (the value's downward excursion
/// pushes the result upward).
fn side_contributions(c: f64, a: &AroundNum) -> (f64, f64) {
  if c >= 0.0 {
    (c * a.minus, c * a.plus)
  } else {
    (-c * a.plus, -c * a.minus)
  }
}

/// Around[a, δa] + Around[b, δb] + c = Around[a+b+c, Sqrt[δa²+δb²]] —
/// first-order error propagation treating each Around as independent. Returns
/// None unless at least one argument is an Around and every other argument is a
/// literal number (a symbolic term leaves the sum unevaluated).
fn try_around_plus(args: &[Expr]) -> Option<Expr> {
  if !args.iter().any(|a| as_around(a).is_some()) {
    return None;
  }
  let around_literal = around_number;
  let mut value = 0.0;
  let mut var_minus = 0.0;
  let mut var_plus = 0.0;
  let mut asym = false;
  for a in args {
    if let Some(ar) = as_around(a) {
      value += ar.value;
      var_minus += ar.minus * ar.minus;
      var_plus += ar.plus * ar.plus;
      asym |= ar.asym;
    } else {
      value += around_literal(a)?;
    }
  }
  Some(make_around_general(
    value,
    var_minus.sqrt(),
    var_plus.sqrt(),
    asym,
  ))
}

/// Product of Around values and literal scalars, with the absolute partial
/// uncertainties added in quadrature: Sqrt[Σ ((Π/a_i)·δ_i)²]. Computing the
/// absolute partials (rather than scaling a relative sum) keeps the float
/// result aligned with wolframscript, e.g. Around[5,1]*Around[3,1] gives
/// exactly Sqrt[34].
fn try_around_times(args: &[Expr]) -> Option<Expr> {
  if !args.iter().any(|a| as_around(a).is_some()) {
    return None;
  }
  let around_literal = around_number;
  let mut value = 1.0;
  let mut arounds: Vec<AroundNum> = Vec::new();
  let mut asym = false;
  for a in args {
    if let Some(ar) = as_around(a) {
      if ar.value == 0.0 {
        return None; // partial (Π/a_i) undefined at 0
      }
      value *= ar.value;
      asym |= ar.asym;
      arounds.push(ar);
    } else {
      value *= around_literal(a)?;
    }
  }
  let mut var_minus = 0.0;
  let mut var_plus = 0.0;
  for ar in &arounds {
    let (m, p) = side_contributions(value / ar.value, ar);
    var_minus += m * m;
    var_plus += p * p;
  }
  Some(make_around_general(
    value,
    var_minus.sqrt(),
    var_plus.sqrt(),
    asym,
  ))
}

/// The value and the sides of the uncertainty of `Around[value, δ]` or
/// `Around[value, {δ₋, δ₊}]`, each of which may be symbolic.
fn symbolic_around(e: &Expr) -> Option<(Expr, Vec<Expr>)> {
  let Expr::FunctionCall { name, args } = e else {
    return None;
  };
  let [value, uncertainty] = &args[..] else {
    return None;
  };
  if name != "Around" {
    return None;
  }
  let sides = match uncertainty {
    Expr::List(sides) if sides.len() == 2 => sides.to_vec(),
    Expr::List(_) | Expr::String(_) => return None,
    one => vec![one.clone()],
  };
  Some((value.clone(), sides))
}

/// Whether any of `args` is an `Around` with a symbolic value or uncertainty.
fn has_symbolic_around(args: &[Expr]) -> bool {
  args.iter().any(|a| {
    symbolic_around(a).is_some_and(|(v, sides)| {
      around_literal(&v).is_none()
        || sides.iter().any(|s| around_literal(s).is_none())
    })
  })
}

/// A sum of numbers and `Around`s, some of symbolic values:
/// `Around[a, 1.] + Around[3., 2.]` is `Around[3. + a, Sqrt[5.]]`.
fn symbolic_around_plus(
  args: &[Expr],
) -> Option<Result<Expr, InterpreterError>> {
  if args.len() < 2 || !has_symbolic_around(args) {
    return None;
  }
  let mut values = Vec::with_capacity(args.len());
  let mut variances: Vec<Vec<Expr>> = Vec::new();
  for a in args {
    if let Some((value, sides)) = symbolic_around(a) {
      values.push(value);
      variances.push(sides);
    } else {
      around_literal(a)?;
      values.push(a.clone());
    }
  }
  let sides = variances.iter().map(Vec::len).max()?;
  let total: Vec<Expr> = (0..sides)
    .map(|i| {
      let side = |v: &Vec<Expr>| v.get(i).unwrap_or(&v[0]).clone();
      if let [only] = &variances[..] {
        return Ok(side(only));
      }
      let squares = variances
        .iter()
        .map(|v| pow2(side(v), Expr::Integer(2)))
        .collect();
      crate::evaluator::evaluate_expr_to_expr(&call1("Sqrt", plus(squares)))
    })
    .collect::<Result<_, InterpreterError>>()
    .ok()?;
  let uncertainty = match &total[..] {
    [one] => one.clone(),
    _ => Expr::List(total.into()),
  };
  Some(plus_ast(&values).map(|value| call("Around", vec![value, uncertainty])))
}

/// A product of numbers and `Around`s, some of symbolic values:
/// `2 Around[a, 1.]` is `Around[2*a, 2.]`.
fn symbolic_around_times(
  args: &[Expr],
) -> Option<Result<Expr, InterpreterError>> {
  if args.len() < 2 || !has_symbolic_around(args) {
    return None;
  }
  let mut numbers = Vec::new();
  let mut arounds: Vec<(Expr, Expr)> = Vec::new();
  for a in args {
    match symbolic_around(a) {
      Some((value, sides)) if sides.len() == 1 => {
        arounds.push((value, sides[0].clone()));
      }
      Some(_) => return None,
      None => {
        around_literal(a)?;
        numbers.push(a.clone());
      }
    }
  }
  let factor = times_ast(&numbers).ok()?;
  let mut values = numbers;
  values.extend(arounds.iter().map(|(v, _)| v.clone()));
  let uncertainty = if let [(_, d)] = &arounds[..] {
    times2(call1("Abs", factor), d.clone())
  } else {
    let squares = arounds
      .iter()
      .enumerate()
      .map(|(i, (_, d))| {
        let square = |e: &Expr| pow2(e.clone(), Expr::Integer(2));
        let mut factors = vec![square(&factor), square(d)];
        factors.extend(
          arounds
            .iter()
            .enumerate()
            .filter(|(j, _)| *j != i)
            .map(|(_, (v, _))| pow2(v.clone(), Expr::Integer(2))),
        );
        times(factors)
      })
      .collect();
    pow2(plus(squares), make_rational(1, 2))
  };
  Some(times_ast(&values).and_then(|value| {
    let uncertainty = crate::evaluator::evaluate_expr_to_expr(&uncertainty)?;
    Ok(call("Around", vec![value, uncertainty]))
  }))
}

/// Around[a, δ]^n = Around[a^n, |n·a^(n-1)|·δ] for a literal exponent n.
/// Unlike Plus/Times, wolframscript does not swap the asymmetric sides for a
/// negative derivative here — it scales both sides by the absolute partial and
/// keeps their `{minus, plus}` order.
fn try_around_power(base: &Expr, exp: &Expr) -> Option<Expr> {
  if let Some(ar) = as_around(exp) {
    // b^Around[a, δ] = Around[b^a, Log[b] b^a δ]
    let b = around_number(base).filter(|b| *b > 0.0)?;
    let natural =
      matches!(base, Expr::Constant(s) | Expr::Identifier(s) if s == "E");
    let value = if natural {
      ar.value.exp()
    } else {
      b.powf(ar.value)
    };
    let (m, p) = side_contributions(b.ln() * value, &ar);
    if !value.is_finite() || !m.is_finite() || !p.is_finite() {
      return None;
    }
    return Some(make_around_general(value, m, p, ar.asym));
  }
  let ar = as_around(base)?;
  let n = around_number(exp)?;
  let value = ar.value.powf(n);
  let c = (n * ar.value.powf(n - 1.0)).abs();
  let (m, p) = (c * ar.minus, c * ar.plus);
  if !value.is_finite() || !m.is_finite() || !p.is_finite() {
    return None;
  }
  Some(make_around_general(value, m, p, ar.asym))
}

/// (f(a), f'(a)) for an elementary unary function, used to propagate an
/// Around through it. None for functions without a smooth real derivative here.
fn around_func_and_deriv(name: &str, a: f64) -> Option<(f64, f64)> {
  let v = match name {
    // |a| with derivative Sign(a); at a == 0 the slope is 0 (Sign[0] == 0), so
    // the uncertainty collapses: Abs[Around[0, δ]] -> Around[0, 0].
    "Abs" | "RealAbs" => (a.abs(), if a == 0.0 { 0.0 } else { a.signum() }),
    "Sqrt" => (a.sqrt(), 0.5 / a.sqrt()),
    "Exp" => (a.exp(), a.exp()),
    "Log" => (a.ln(), 1.0 / a),
    "Sin" => (a.sin(), a.cos()),
    "Cos" => (a.cos(), -a.sin()),
    "Tan" => (a.tan(), 1.0 / (a.cos() * a.cos())),
    "Cot" => (1.0 / a.tan(), -1.0 / (a.sin() * a.sin())),
    "Sinh" => (a.sinh(), a.cosh()),
    "Cosh" => (a.cosh(), a.sinh()),
    "Tanh" => (a.tanh(), 1.0 - a.tanh() * a.tanh()),
    "Coth" => (1.0 / a.tanh(), -1.0 / (a.sinh() * a.sinh())),
    "Sec" => (1.0 / a.cos(), a.tan() / a.cos()),
    "Csc" => (1.0 / a.sin(), -1.0 / (a.sin() * a.tan())),
    "Sech" => (1.0 / a.cosh(), -a.tanh() / a.cosh()),
    "Csch" => (1.0 / a.sinh(), -1.0 / (a.sinh() * a.tanh())),
    "Gudermannian" => (2.0 * (a / 2.0).tanh().atan(), 1.0 / a.cosh()),
    "SinDegrees" | "CosDegrees" | "TanDegrees" | "CotDegrees"
    | "SecDegrees" | "CscDegrees" => {
      let k = std::f64::consts::PI / 180.0;
      let (f, d) =
        around_func_and_deriv(name.trim_end_matches("Degrees"), a * k)?;
      (f, d * k)
    }
    "ArcSin" => (a.asin(), 1.0 / (1.0 - a * a).sqrt()),
    "ArcCos" => (a.acos(), -1.0 / (1.0 - a * a).sqrt()),
    "ArcTan" => (a.atan(), 1.0 / (1.0 + a * a)),
    "ArcSinh" => (a.asinh(), 1.0 / (a * a + 1.0).sqrt()),
    "ArcCosh" => (a.acosh(), 1.0 / (a * a - 1.0).sqrt()),
    "ArcTanh" => (a.atanh(), 1.0 / (1.0 - a * a)),
    _ => return None,
  };
  Some(v)
}

/// f[Around[a, δ]] = Around[f(a), |f'(a)|·δ] for an elementary unary f.
/// Returns None unless `args` is a single Around and `name` is supported, so
/// normal dispatch handles everything else.
pub fn try_around_unary(
  name: &str,
  args: &[Expr],
) -> Option<Result<Expr, InterpreterError>> {
  if args.len() != 1 {
    return None;
  }
  let ar = as_around(&args[0]).filter(
    |_| matches!(&args[0], Expr::FunctionCall { args, .. } if args.len() == 2),
  )?;
  let (fa, fpa) = around_func_and_deriv(name, ar.value)?;
  if !fa.is_finite() || !fpa.is_finite() {
    return None;
  }
  let (m, p) = side_contributions(fpa, &ar);
  Some(Ok(make_around_general(fa, m, p, ar.asym)))
}

/// The sum of `terms` with its exact numeric terms that are not Gaussian
/// rationals numericized beside its arbitrary-precision numbers, and the
/// numbers summed to one (see the call in `plus_ast`); `None` when that
/// does not apply.
fn sum_numericizing_exact_terms(
  terms: &[Expr],
) -> Result<Option<Expr>, InterpreterError> {
  if !terms.iter().any(needs_numericizing) {
    return Ok(None);
  }
  let (numeric, symbolic): (Vec<&Expr>, Vec<&Expr>) = terms
    .iter()
    .partition(|t| crate::functions::predicate_ast::is_numeric_q(t));
  let (exact, inexact): (Vec<&Expr>, Vec<&Expr>) =
    numeric.into_iter().partition(|t| needs_numericizing(t));
  if inexact.is_empty() || inexact.iter().any(|t| has_machine_real(t)) {
    return Ok(None);
  }
  // All numeric and real: the dedicated path above handles it.
  // (An exact term can be complex without showing `I`: `ArcSin[2]`.)
  let complex = inexact.iter().any(|t| contains_imaginary_unit(t))
    || exact.iter().any(|t| {
      contains_imaginary_unit(t)
        || !crate::functions::math_ast::try_eval_to_f64(t)
          .is_some_and(f64::is_finite)
    });
  if symbolic.is_empty() && !complex {
    return Ok(None);
  }
  let inexact: Vec<Expr> = inexact.into_iter().cloned().collect();
  let inexact_sum = if inexact.len() == 1 {
    inexact[0].clone()
  } else {
    plus_ast(&inexact)?
  };
  let Some(least_accuracy) =
    least_bigfloat_accuracy(std::slice::from_ref(&inexact_sum))
  else {
    return Ok(None);
  };
  let least_precision = least_bigfloat_precision(&inexact_sum);
  let mut numbers = vec![inexact_sum];
  for term in exact {
    // The accuracy of the zero real part a purely imaginary term is given.
    let mut zero_real_accuracy = None;
    let precision = if complex {
      // The value, through `N` for a term that shows no `I` (`ArcSin[2]`,
      // `Erf[I]`, `(-8)^(1/3)`).
      let (re, im) =
        crate::functions::list_helpers_ast::sorting::expr_to_complex_parts(
          term,
        )
        .filter(|(re, im)| re.is_finite() && im.is_finite())
        .or_else(|| {
          let value = crate::quietly(|| {
            crate::functions::math_ast::n_ast(std::slice::from_ref(term))
          })
          .ok()?;
          crate::functions::math_ast::try_extract_complex_float(&value)
        })
        .unwrap_or((1.0, 0.0));
      let magnitude = re.hypot(im);
      // A purely imaginary term is still tagged as a complex number, its
      // error shared by two parts: √2 more digits than `N` gives it.
      let pure_imaginary = re == 0.0 && im != 0.0;
      let magnitude_digits = if magnitude > 0.0 && magnitude.is_finite() {
        magnitude.log10()
      } else {
        0.0
      };
      let precision = least_accuracy
        + crate::functions::math_ast::numerical::MACHINE_PRECISION_DIGITS
        + 2f64.log10()
        + magnitude_digits
        + if pure_imaginary {
          0.5 * 2f64.log10()
        } else {
          0.0
        };
      if pure_imaginary {
        zero_real_accuracy = Some(precision - magnitude_digits);
      }
      precision
    } else {
      least_precision.unwrap_or(least_accuracy) + 20.0
    };
    let mut value = crate::functions::math_ast::n_ast(&[
      term.clone(),
      Expr::Real(precision),
    ])?;
    // Its real part is a zero known to the term's accuracy:
    // `Sqrt[2] I + 1.`20 I` is `0``36.4061… + 2.4142…`20.38*I`.
    if let Some(accuracy) = zero_real_accuracy {
      value = plus_ast(&[Expr::BigFloat("0".to_string(), accuracy), value])?;
    }
    if needs_numericizing(&value) {
      return Ok(None);
    }
    numbers.push(value);
  }
  let numeric_sum = plus_ast(&numbers)?;
  if symbolic.is_empty() {
    return Ok(Some(numeric_sum));
  }
  let mut all = vec![numeric_sum];
  all.extend(symbolic.into_iter().cloned());
  plus_ast(&all).map(Some)
}

/// The least precision among the arbitrary-precision numbers in `e`.
fn least_bigfloat_precision(e: &Expr) -> Option<f64> {
  match e {
    Expr::BigFloat(_, p) => Some(*p),
    _ => crate::syntax::expr_children(e)
      .into_iter()
      .filter_map(least_bigfloat_precision)
      .reduce(f64::min),
  }
}

/// An exact numeric term that is not a Gaussian rational (`Sqrt[2]`,
/// `Cosh[1]`, `E^I`): one an arbitrary-precision sum numericizes.
fn needs_numericizing(e: &Expr) -> bool {
  fn gaussian_rational(e: &Expr) -> bool {
    match e {
      Expr::Integer(_) | Expr::BigInteger(_) => true,
      Expr::Identifier(n) => n == "I",
      Expr::FunctionCall { name, args } => match name.as_str() {
        "Rational" => true,
        "Complex" => args.iter().all(gaussian_rational),
        "Times" => args.iter().all(gaussian_rational),
        _ => false,
      },
      _ => crate::functions::math_ast::try_extract_complex_exact(e).is_some(),
    }
  }
  fn inexact(e: &Expr) -> bool {
    matches!(e, Expr::Real(_) | Expr::BigFloat(..))
      || crate::syntax::expr_children(e).into_iter().any(inexact)
  }
  !gaussian_rational(e)
    && !inexact(e)
    && crate::functions::predicate_ast::is_numeric_q(e)
}

/// Whether a machine real occurs anywhere in `e`.
fn has_machine_real(e: &Expr) -> bool {
  matches!(e, Expr::Real(_))
    || crate::syntax::expr_children(e)
      .into_iter()
      .any(has_machine_real)
}

/// The least accuracy (-log10 of the absolute error) among the
/// arbitrary-precision numbers in `terms`.
fn least_bigfloat_accuracy(terms: &[Expr]) -> Option<f64> {
  fn walk(e: &Expr, least: &mut Option<f64>) {
    if let Expr::BigFloat(digits, p) = e {
      let magnitude = digits.parse::<f64>().map_or(0.0, f64::abs);
      let accuracy = if magnitude > 0.0 {
        p - magnitude.log10()
      } else {
        *p
      };
      *least = Some(least.map_or(accuracy, |l: f64| l.min(accuracy)));
      return;
    }
    for child in crate::syntax::expr_children(e) {
      walk(child, least);
    }
  }
  let mut least = None;
  for t in terms {
    walk(t, &mut least);
  }
  least
}

/// Structurally complex: the expression mentions the imaginary unit, even
/// when its numeric imaginary part works out to `0.` (as in `0.5 + 0.*I`).
/// Such operands must still numericize in the complex power path of
/// `power_two` — the zero imaginary part alone is no reason to leave
/// `E^(0.5 + 0.*I)` symbolic.
pub(crate) fn contains_imaginary_unit(e: &Expr) -> bool {
  match e {
    Expr::Identifier(name) => name == "I",
    Expr::BinaryOp { left, right, .. } => {
      contains_imaginary_unit(left) || contains_imaginary_unit(right)
    }
    Expr::UnaryOp { operand, .. } => contains_imaginary_unit(operand),
    Expr::FunctionCall { args, .. } | Expr::List(args) => {
      args.iter().any(contains_imaginary_unit)
    }
    _ => false,
  }
}

/// Try to extract rational coefficient k = numer/denom from an expression
/// of the form `k * I * Pi`.
///
/// Recognizes these internal forms:
/// - `Times[I, Pi]`              → k = 1/1
/// - `Times[n, I, Pi]`           → k = n/1
/// - `Times[Rational[p,q], I, Pi]` → k = p/q
/// - `Times[k, Times[I, Pi]]`    → recursive
/// - `Times[-1, I, Pi]`          → k = -1/1
fn try_extract_i_pi_rational_multiple(expr: &Expr) -> Option<(i128, i128)> {
  // Flatten nested Times so that left-associative parses such as
  // `2 Pi I` → Times[Times[2, Pi], I] are handled the same as the already-
  // flattened `2 I Pi` → Times[Complex[0, 2], Pi].
  fn flatten<'a>(e: &'a Expr, out: &mut Vec<&'a Expr>) {
    match e {
      Expr::FunctionCall { name, args } if name == "Times" => {
        for a in args {
          flatten(a, out);
        }
      }
      Expr::BinaryOp {
        op: BinaryOperator::Times,
        left,
        right,
      } => {
        flatten(left, out);
        flatten(right, out);
      }
      _ => out.push(e),
    }
  }
  let is_times = matches!(expr, Expr::FunctionCall { name, .. } if name == "Times")
    || matches!(
      expr,
      Expr::BinaryOp {
        op: BinaryOperator::Times,
        ..
      }
    );
  if !is_times {
    return None;
  }
  let mut factors: Vec<&Expr> = Vec::new();
  flatten(expr, &mut factors);

  let mut has_i = false;
  let mut has_pi = false;
  // Coefficients accumulate by multiplication so the factor order doesn't
  // matter and a numeric coefficient can ride alongside a Complex `I` factor.
  let mut coeff_numer: i128 = 1;
  let mut coeff_denom: i128 = 1;

  for factor in &factors {
    match factor {
      Expr::Identifier(s) if s == "I" => {
        if has_i {
          return None;
        } // Two I factors
        has_i = true;
      }
      // Pi may arrive as either a Constant or an Identifier depending on the
      // parse order (e.g. `2 I Pi` stores Constant("Pi") but `2 Pi I` stores
      // Identifier("Pi")); accept both spellings.
      Expr::Constant(s) | Expr::Identifier(s) if s == "Pi" => {
        if has_pi {
          return None;
        } // Two Pi factors
        has_pi = true;
      }
      Expr::Integer(n) => {
        coeff_numer *= n;
      }
      Expr::FunctionCall { name, args }
        if name == "Rational"
          && args.len() == 2
          && matches!(&args[0], Expr::Integer(_))
          && matches!(&args[1], Expr::Integer(_)) =>
      {
        if let (Expr::Integer(p), Expr::Integer(q)) = (&args[0], &args[1]) {
          coeff_numer *= *p;
          coeff_denom *= *q;
        }
      }
      // Pure imaginary `Complex[0, b] = b*I`. Woxi folds an integer coefficient
      // of I into a Complex atom (e.g. `2 I` → Complex[0, 2]), so `2 Pi I`
      // arrives as Times[Complex[0, 2], Pi] with no standalone I factor.
      Expr::FunctionCall { name, args }
        if name == "Complex"
          && args.len() == 2
          && matches!(&args[0], Expr::Integer(0)) =>
      {
        if has_i {
          return None;
        }
        has_i = true;
        match &args[1] {
          Expr::Integer(n) => coeff_numer *= *n,
          Expr::FunctionCall { name: rn, args: ra }
            if rn == "Rational" && ra.len() == 2 =>
          {
            if let (Expr::Integer(p), Expr::Integer(q)) = (&ra[0], &ra[1]) {
              coeff_numer *= *p;
              coeff_denom *= *q;
            } else {
              return None;
            }
          }
          _ => return None,
        }
      }
      // Nested Times (e.g., Times[Rational[2,3], Times[I, Pi]])
      nested => {
        if let Some((n, d)) = try_extract_i_pi_rational_multiple(nested) {
          if has_i || has_pi {
            return None;
          }
          has_i = true;
          has_pi = true;
          coeff_numer *= n;
          coeff_denom *= d;
        } else {
          return None; // Unknown factor
        }
      }
    }
  }

  if has_i && has_pi {
    Some((coeff_numer, coeff_denom))
  } else {
    None
  }
}

/// `E^(z Pi + rest)` for a complex rational `z = a + b I` with `a != 0` and
/// a real numeric `rest`: a half-integer `b` turns the value by a power of
/// `I`, and any other power of `E^Pi` alone is one of -1,
/// `E^((1/2 + I/4) Pi)` = `(-1)^(1/4 - I/2)`.
fn exp_of_complex_turn(exp: &Expr) -> Result<Option<Expr>, InterpreterError> {
  let is_pi = |e: &Expr| matches!(e, Expr::Constant(s) | Expr::Identifier(s) if s == "Pi");
  let terms = crate::functions::polynomial_ast::collect_additive_terms(exp);
  let mut turn = None;
  let mut rest = Vec::new();
  for term in terms {
    let factors =
      crate::functions::polynomial_ast::collect_multiplicative_factors(&term);
    if turn.is_none()
      && let [z, pi] = factors.as_slice()
      && is_pi(pi)
      && let Some(((an, ad), (bn, bd))) = try_extract_complex_exact(z)
      && an != 0
      && bn != 0
    {
      turn = Some(((an, ad), (bn, bd)));
    } else {
      rest.push(term);
    }
  }
  let Some(((an, ad), (bn, bd))) = turn else {
    return Ok(None);
  };
  if bd <= 2 {
    if !rest.iter().all(|t| {
      crate::functions::predicate_ast::is_numeric_q(t)
        && !crate::functions::assumed_sign::mentions_imaginary_unit(t)
    }) {
      return Ok(None);
    }
    let unit = simplify_neg1_rational_power(bn, bd)?;
    rest.push(times2(make_rational(an, ad), const_expr("Pi")));
    let size = pow2(const_expr("E"), plus(rest));
    return crate::evaluator::evaluate_expr_to_expr(&times2(unit, size))
      .map(Some);
  }
  if !rest.is_empty() {
    return Ok(None);
  }
  // b reduced modulo 2 to (-1, 1].
  let mut p = bn.rem_euclid(2 * bd);
  if p > bd {
    p -= 2 * bd;
  }
  let exponent = plus2(
    make_rational(p, bd),
    times(vec![make_rational(-an, ad), id_expr("I")]),
  );
  Ok(Some(pow2(
    Expr::Integer(-1),
    crate::evaluator::evaluate_expr_to_expr(&exponent)?,
  )))
}

/// Simplify (-1)^(p/q) where p and q are integers.
/// Reduces p mod 2q to the canonical range, then builds the expression.
fn simplify_neg1_rational_power(
  p: i128,
  q: i128,
) -> Result<Expr, InterpreterError> {
  let (mut p, q) = rat_reduce(p, q);
  // Reduce p mod 2q to canonical range [0, 2q)
  let period = 2 * q;
  p = ((p % period) + period) % period;

  // (-1)^0 = 1
  if p == 0 {
    return Ok(Expr::Integer(1));
  }
  // (-1)^1 = -1
  if p == q {
    return Ok(Expr::Integer(-1));
  }
  // If p > q, factor out (-1)^1 = -1: (-1)^(p/q) = -(-1)^((p-q)/q).
  // The remainder goes back through this function so that a half-integer
  // leftover still collapses to I, e.g. (-1)^(3/2) = -I rather than
  // -Sqrt[-1].
  if p > q {
    let inner = simplify_neg1_rational_power(p - q, q)?;
    return Ok(negate_expr(inner));
  }
  // (-1)^(1/2) = I
  if p == 1 && q == 2 {
    return Ok(id_expr("I"));
  }
  // 0 < p < q: return (-1)^(p/q)
  Ok(pow(Expr::Integer(-1), make_rational(p, q)))
}

/// Numerator and denominator of a `Rational[p, q]` expression.
fn rational_parts(expr: &Expr) -> Option<(i128, i128)> {
  match expr {
    Expr::FunctionCall { name, args }
      if name == "Rational" && args.len() == 2 =>
    {
      match (&args[0], &args[1]) {
        (Expr::Integer(p), Expr::Integer(q)) => Some((*p, *q)),
        _ => None,
      }
    }
    _ => None,
  }
}

/// Magnitude of a negative exact number, or `None` when the expression is not
/// a negative Integer/BigInteger/Rational.
fn negative_number_magnitude(expr: &Expr) -> Option<Expr> {
  match expr {
    Expr::Integer(n) if *n < 0 => Some(Expr::Integer(-*n)),
    Expr::BigInteger(n) if *n < BigInt::from(0) => {
      Some(bigint_to_expr(-n.clone()))
    }
    Expr::FunctionCall { name, args }
      if name == "Rational"
        && args.len() == 2
        && matches!(&args[0], Expr::Integer(n) if *n < 0) =>
    {
      let (Expr::Integer(n), Expr::Integer(d)) = (&args[0], &args[1]) else {
        return None;
      };
      Some(make_rational(-*n, *d))
    }
    _ => None,
  }
}

/// `b^(n/d)` with a positive exponent for an integer above 1, its powers
/// taken out of the radical: `n = p1^k1 p2^k2 …` gives each prime the
/// exponent `k n/d`, the whole part of which leaves the radical, and the
/// factors with the same remaining exponent share one. `None` when that is
/// the power as it stands (or its whole part is too large to write out).
fn integer_radical(
  b: &BigInt,
  n: i128,
  d: i128,
) -> Option<Result<Expr, InterpreterError>> {
  const MAX_EXTRACTED_EXPONENT: i128 = 100_000;
  let mut outside = BigInt::from(1);
  let mut radicals: Vec<((i128, i128), BigInt)> = Vec::new();
  for (factor, count) in super::numeric_utils::radicand_factors(b) {
    let total = i128::from(count).checked_mul(n)?;
    let (whole, rest) = (total / d, total % d);
    if whole > MAX_EXTRACTED_EXPONENT {
      return None;
    }
    outside *= factor.pow(whole as u32);
    if rest == 0 {
      continue;
    }
    let exponent = rat_reduce(rest, d);
    if let Some((_, base)) = radicals.iter_mut().find(|(e, _)| *e == exponent) {
      *base *= factor;
    } else {
      radicals.push((exponent, factor));
    }
  }
  if let [(_, radicand)] = &radicals[..]
    && radicand == b
    && outside == BigInt::from(1)
  {
    return None;
  }
  let mut factors = Vec::new();
  if outside > BigInt::from(1) || radicals.is_empty() {
    factors.push(bigint_to_expr(outside));
  }
  factors.extend(
    radicals
      .into_iter()
      .map(|((n, d), base)| pow2(bigint_to_expr(base), make_rational(n, d))),
  );
  Some(if factors.len() == 1 {
    Ok(factors.remove(0))
  } else {
    times_ast(&factors)
  })
}

/// Canonical form of `(-m)^(p/q)` for a positive `magnitude`.
///
/// wolframscript splits the sign off as `(-1)^(p/q)` and then lets the
/// equal-exponent radical merge fold it back into the radicand. Both steps
/// happen here so that the two rules cannot bounce an expression between each
/// other forever: `(-2)^(1/3)` stays put, `(-8)^(1/3)` becomes
/// `2 (-1)^(1/3)` because the positive part is exact, `(-12)^(1/3)` becomes
/// `(-3)^(1/3) 2^(2/3)` because only the leftover cube root can absorb the
/// sign, and `(-2)^(5/3)` becomes `-2 (-2)^(2/3)`.
/// `(p/q)^(n/d)` for a positive fraction, the way wolframscript writes it:
/// each prime's exponent splits into an integer part (truncated toward zero)
/// and a fractional part, and the primes whose fractional exponents agree in
/// magnitude share one radical — `(4/5)^(1/3)` is `2^(2/3)/5^(1/3)`,
/// `(12/5)^(1/3)` is `(3/5)^(1/3)*2^(2/3)`, `(2/3)^(1/3)` stays and
/// `(3/4)^(2/3)` is `3^(2/3)/(2*2^(1/3))`. `None` for factors too large to
/// split by trial division.
fn rational_base_radical(
  p: &BigInt,
  q: &BigInt,
  n: i128,
  d: i128,
) -> Option<Result<Expr, InterpreterError>> {
  let primes = super::numeric_utils::radicand_factors(p)
    .into_iter()
    .map(|(f, k)| (f, i128::from(k)))
    .chain(
      super::numeric_utils::radicand_factors(q)
        .into_iter()
        .map(|(f, k)| (f, -i128::from(k))),
    );

  // The integer parts form an exact rational; the fractional parts group by
  // magnitude into (numerator, denominator) radicands.
  let mut outside_num = BigInt::from(1);
  let mut outside_den = BigInt::from(1);
  let mut groups: Vec<((i128, i128), BigInt, BigInt)> = Vec::new();
  for (prime, k) in primes {
    let total = k.checked_mul(n)?;
    let whole = total / d; // truncates toward zero
    let (fn_, fd) = rat_reduce(total - whole * d, d);
    if whole.unsigned_abs() > 10_000 {
      return None;
    }
    let factor = prime.pow(whole.unsigned_abs() as u32);
    if whole > 0 {
      outside_num *= factor;
    } else {
      outside_den *= factor;
    }
    if fn_ == 0 {
      continue;
    }
    let key = (fn_.abs(), fd);
    let idx = if let Some(i) = groups.iter().position(|(k, _, _)| *k == key) {
      i
    } else {
      groups.push((key, BigInt::from(1), BigInt::from(1)));
      groups.len() - 1
    };
    if fn_ > 0 {
      groups[idx].1 *= prime;
    } else {
      groups[idx].2 *= prime;
    }
  }
  // A single radical with nothing outside is the input itself.
  if groups.len() == 1
    && outside_num == BigInt::from(1)
    && outside_den == BigInt::from(1)
  {
    let ((en, ed), num, den) = &groups[0];
    if num == p && den == q && *en == n && *ed == d {
      return Some(Ok(pow2(make_rational_expr(p, q), make_rational(n, d))));
    }
  }
  let mut factors: Vec<Expr> = Vec::new();
  if outside_num != outside_den {
    factors.push(call(
      "Rational",
      vec![bigint_to_expr(outside_num), bigint_to_expr(outside_den)],
    ));
  }
  for ((en, ed), num, den) in groups {
    let e = make_rational(en, ed);
    factors.push(if den == BigInt::from(1) {
      pow2(bigint_to_expr(num), e)
    } else if num == BigInt::from(1) {
      pow2(bigint_to_expr(den), make_rational(-en, ed))
    } else {
      pow2(make_rational_expr(&num, &den), e)
    });
  }
  let factors: Vec<Expr> = factors
    .into_iter()
    .map(|f| match &f {
      // Normalize an exact outside factor to Integer/Rational.
      Expr::FunctionCall { name, args } if name == "Rational" => {
        divide_ast(&[args[0].clone(), args[1].clone()]).unwrap_or(f)
      }
      _ => f,
    })
    .collect();
  Some(match factors.len() {
    0 => Ok(Expr::Integer(1)),
    1 => Ok(factors.into_iter().next().unwrap()),
    _ => times_ast(&factors),
  })
}

fn negative_base_rational_power(
  magnitude: &Expr,
  p: i128,
  q: i128,
) -> Result<Expr, InterpreterError> {
  fn flatten(expr: &Expr, out: &mut Vec<Expr>) {
    match expr {
      Expr::FunctionCall { name, args } if name == "Times" => {
        for a in args {
          flatten(a, out);
        }
      }
      Expr::BinaryOp {
        op: BinaryOperator::Times,
        left,
        right,
      } => {
        flatten(left, out);
        flatten(right, out);
      }
      other => out.push(other.clone()),
    }
  }

  let (p, q) = rat_reduce(p, q);
  if q == 1 {
    let negated = negate_expr(magnitude.clone());
    return power_two(&negated, &Expr::Integer(p));
  }
  // (-1)^(p/q) = outer * (-1)^(rp/rq) with 0 <= rp/rq < 1.
  let period = 2 * q;
  let mut pn = ((p % period) + period) % period;
  let mut outer = 1i128;
  if pn >= q {
    pn -= q;
    outer = -1;
  }
  let (rp, rq) = rat_reduce(pn, q);

  let pos_part = power_two(magnitude, &make_rational(p, q))?;
  let mut factors = Vec::new();
  flatten(&pos_part, &mut factors);

  if rp != 0 {
    if rq == 2 {
      // (-1)^(1/2) is I, which never merges into a radicand.
      factors.push(id_expr("I"));
    } else {
      let root_exp = make_rational(rp, rq);
      let root_key = expr_to_string(&root_exp);
      let mut merged = false;
      // The sign joins a radical with the same exponent: a positive integer
      // or fraction radicand (`(-2/9)^(1/3)` is `(-2)^(1/3)/3^(2/3)`,
      // `(-12/5)^(1/3)` is `(-3/5)^(1/3)*2^(2/3)`), or — for a positive
      // unit exponent or as the only radical — a reciprocal one read as a
      // fraction (`(-9/2)^(1/3)` is `(-1/2)^(1/3)*3^(2/3)`, `(-8/5)^(2/3)`
      // is `4*(-1/5)^(2/3)`). wolframscript keeps `(-4/5)^(-1/3)` as
      // `-(((-1)^(2/3)*5^(1/3))/2^(2/3))` and `(-4/5)^(2/3)` as
      // `(2*(-1)^(2/3)*2^(1/3))/5^(2/3)`.
      let neg_root_key = expr_to_string(&make_rational(-rp, rq));
      let radical_count = factors
        .iter()
        .filter(|f| {
          let (_, e) = extract_base_exponent(f);
          matches!(&e, Expr::FunctionCall { name, .. } if name == "Rational")
        })
        .count();
      for factor in &mut factors {
        let (fbase, fexp) = extract_base_exponent(factor);
        let positive_int = match &fbase {
          Expr::Integer(n) => *n > 1,
          Expr::BigInteger(n) => *n > BigInt::from(1),
          _ => false,
        };
        let positive_fraction = matches!(&fbase,
          Expr::FunctionCall { name, args } if name == "Rational"
            && matches!(args[0], Expr::Integer(a) if a > 0));
        let fexp_key = expr_to_string(&fexp);
        if (positive_int || positive_fraction) && fexp_key == root_key {
          *factor = pow(negate_expr(fbase), root_exp.clone());
          merged = true;
          break;
        }
        if p > 0
          && (rp == 1 || radical_count == 1)
          && positive_int
          && fexp_key == neg_root_key
        {
          let reciprocal = divide_ast(&[Expr::Integer(-1), fbase.clone()])?;
          *factor = pow(reciprocal, root_exp.clone());
          merged = true;
          break;
        }
      }
      if !merged {
        factors.push(pow(Expr::Integer(-1), root_exp));
      }
    }
  }
  if outer < 0 {
    factors.insert(0, Expr::Integer(-1));
  }
  match factors.len() {
    0 => Ok(Expr::Integer(1)),
    1 => Ok(factors.remove(0)),
    _ => times_ast(&factors),
  }
}

/// Thread a Listable, Orderless head (`Plus`, `Times`) over its list
/// arguments in one step, the way the Wolfram Language threads a Listable
/// function: element `i` of the result is `head` applied to element `i` of
/// every list argument, with the non-list arguments broadcast unchanged.
///
/// Lists of unequal length raise `Thread::tdlen` and leave the whole call
/// unevaluated (in canonical order, as an Orderless head prints). Folding
/// the arguments pairwise instead recursed without bound: the unevaluated
/// `{a} + {b, c}` flattened back into `{a} + {b, c} + {d, e, f}`, which
/// folded into itself again.
fn thread_listable_over_lists<F>(
  head: &str,
  args: &[Expr],
  op: F,
) -> Result<Expr, InterpreterError>
where
  F: Fn(&[Expr]) -> Result<Expr, InterpreterError>,
{
  let folded = if args.iter().any(|a| matches!(a, Expr::List(_))) {
    crate::evaluator::listable::fold_scalar_numbers(head, args)?
  } else {
    None
  };
  let args = folded.as_deref().unwrap_or(args);
  let mut lengths = args.iter().filter_map(|a| match a {
    Expr::List(items) => Some(items.len()),
    _ => None,
  });
  let Some(len) = lengths.next() else {
    return op(args);
  };
  // A list is not threaded against a NumericArray.
  if crate::evaluator::listable::has_numeric_array(args) {
    let mut sorted = args.to_vec();
    crate::functions::list_helpers_ast::stable_sort_by(&mut sorted, |a, b| {
      crate::functions::list_helpers_ast::compare_exprs(b, a).cmp(&0)
    });
    return Ok(unevaluated(head, &sorted));
  }
  if lengths.any(|l| l != len) {
    crate::functions::list_helpers_ast::emit_thread_tdlen(&unevaluated(
      head, args,
    ));
    let mut sorted = args.to_vec();
    crate::functions::list_helpers_ast::stable_sort_by(&mut sorted, |a, b| {
      crate::functions::list_helpers_ast::compare_exprs(b, a).cmp(&0)
    });
    return Ok(unevaluated(head, &sorted));
  }
  let results: Result<Vec<Expr>, _> = (0..len)
    .map(|i| {
      let elements: Vec<Expr> = args
        .iter()
        .map(|a| match a {
          Expr::List(items) => items[i].clone(),
          scalar => scalar.clone(),
        })
        .collect();
      op(&elements)
    })
    .collect();
  Ok(Expr::List(results?.into()))
}

/// Thread a binary operation over lists
fn thread_binary_over_lists<F>(
  args: &[Expr],
  op: F,
) -> Result<Expr, InterpreterError>
where
  F: Fn(&Expr, &Expr) -> Result<Expr, InterpreterError>,
{
  if args.len() != 2 {
    return Err(InterpreterError::EvaluationError(
      "Binary operation expects 2 arguments".into(),
    ));
  }
  if args
    .iter()
    .any(crate::evaluator::listable::is_nonthreadable)
  {
    return Ok(unevaluated("Power", args));
  }

  match (&args[0], &args[1]) {
    (Expr::List(left), Expr::List(right)) => {
      // List + List: element-wise operation
      if left.len() != right.len() {
        return Err(InterpreterError::EvaluationError(
          "Lists must have the same length".into(),
        ));
      }
      let results: Result<Vec<Expr>, _> = left
        .iter()
        .zip(right.iter())
        .map(|(l, r)| op(l, r))
        .collect();
      Ok(Expr::List(results?.into()))
    }
    (Expr::List(items), scalar) => {
      // List + scalar: broadcast scalar
      let results: Result<Vec<Expr>, _> =
        items.iter().map(|item| op(item, scalar)).collect();
      Ok(Expr::List(results?.into()))
    }
    (scalar, Expr::List(items)) => {
      // scalar + List: broadcast scalar
      let results: Result<Vec<Expr>, _> =
        items.iter().map(|item| op(scalar, item)).collect();
      Ok(Expr::List(results?.into()))
    }
    _ => op(&args[0], &args[1]),
  }
}

/// Subtract[a, b] - Returns a - b
pub fn subtract_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 2 {
    return Ok(unevaluated("Subtract", args));
  }
  // Subtract is Listable: lists are threaded over before any arithmetic,
  // and lists of different lengths leave the call as it is (so it prints
  // `{1, 2} - {a, b, c}`, unlike the operator form, which becomes a Plus).
  match (&args[0], &args[1]) {
    (Expr::List(a), Expr::List(b)) => {
      if a.len() != b.len() {
        crate::functions::list_helpers_ast::emit_thread_tdlen(&unevaluated(
          "Subtract", args,
        ));
        return Ok(unevaluated("Subtract", args));
      }
      let items = a
        .iter()
        .zip(b.iter())
        .map(|(x, y)| subtract_ast(&[x.clone(), y.clone()]))
        .collect::<Result<Vec<_>, _>>()?;
      return Ok(Expr::List(items.into()));
    }
    (Expr::List(a), y) => {
      let items = a
        .iter()
        .map(|x| subtract_ast(&[x.clone(), y.clone()]))
        .collect::<Result<Vec<_>, _>>()?;
      return Ok(Expr::List(items.into()));
    }
    (x, Expr::List(b)) => {
      let items = b
        .iter()
        .map(|y| subtract_ast(&[x.clone(), y.clone()]))
        .collect::<Result<Vec<_>, _>>()?;
      return Ok(Expr::List(items.into()));
    }
    _ => {}
  }
  // Subtract[a, b] = a + (-1 * b)
  if let Some(result) =
    crate::evaluator::expand_arith_shorthand("Subtract", args)
  {
    return result;
  }
  let negated_b = times_ast(&[Expr::Integer(-1), args[1].clone()])?;
  plus_ast(&[args[0].clone(), negated_b])
}

/// Recursively flatten all List arguments for Max/Min — including lists
/// held as association values (Max[<|x -> {1, 2}|>] is 2).
fn flatten_lists(args: &[Expr]) -> Vec<&Expr> {
  let mut result = Vec::new();
  for arg in args {
    match arg {
      Expr::List(items) => result.extend(flatten_lists(items)),
      Expr::Association(pairs) => {
        for (_, v) in pairs {
          result.extend(flatten_lists(std::slice::from_ref(v)));
        }
      }
      _ => result.push(arg),
    }
  }
  result
}

/// Like try_eval_to_f64 but also handles Infinity/-Infinity (for Max/Min)
pub fn try_eval_to_f64_with_infinity(expr: &Expr) -> Option<f64> {
  // `Infinity` and `-Infinity` in the forms they are stored in. Matching
  // the structure rather than the printed form keeps this O(1): sorting
  // compares numbers through here, and rendering every operand made a sort
  // of large expressions crawl.
  let infinity = |e: &Expr| matches!(e, Expr::Identifier(s) | Expr::Constant(s) if s == "Infinity");
  if infinity(expr) {
    return Some(f64::INFINITY);
  }
  if let Expr::FunctionCall { name, args } = expr
    && name == "DirectedInfinity"
    && let [Expr::Integer(d @ (1 | -1))] = args.as_slice()
  {
    return Some(if *d == 1 {
      f64::INFINITY
    } else {
      f64::NEG_INFINITY
    });
  }
  if is_neg_infinity(expr) {
    return Some(f64::NEG_INFINITY);
  }
  try_eval_to_f64(expr)
}

/// If any argument is a SparseArray, return the argument list with every
/// SparseArray replaced by its dense form (so Max/Min compare over the
/// expanded elements). Returns `None` when no argument is a SparseArray.
fn densify_sparse_args(args: &[Expr]) -> Option<Vec<Expr>> {
  // A ByteArray, at any depth of the lists, is compared over its bytes.
  fn bytes_as_lists(e: &Expr) -> Option<Expr> {
    match e {
      Expr::List(items) => {
        let mapped: Vec<Option<Expr>> =
          items.iter().map(bytes_as_lists).collect();
        mapped.iter().any(Option::is_some).then(|| {
          Expr::List(
            items
              .iter()
              .zip(mapped)
              .map(|(a, m)| m.unwrap_or_else(|| a.clone()))
              .collect(),
          )
        })
      }
      Expr::FunctionCall { name, .. } if name == "ByteArray" => {
        crate::functions::string_ast::byte_array_bytes(e).map(|bytes| {
          Expr::List(
            bytes.into_iter().map(|b| Expr::Integer(b.into())).collect(),
          )
        })
      }
      _ => None,
    }
  }
  let bytes: Vec<Option<Expr>> = args.iter().map(bytes_as_lists).collect();
  if bytes.iter().any(Option::is_some) {
    return Some(
      args
        .iter()
        .zip(bytes)
        .map(|(a, m)| m.unwrap_or_else(|| a.clone()))
        .collect(),
    );
  }
  if !args.iter().any(
    |a| matches!(a, Expr::FunctionCall { name, .. } if name == "SparseArray"),
  ) {
    return None;
  }
  let mut out = Vec::with_capacity(args.len());
  let mut changed = false;
  for a in args {
    match crate::functions::list_helpers_ast::densify_sparse_array(a) {
      Some(dense) => {
        out.push(dense);
        changed = true;
      }
      None => out.push(a.clone()),
    }
  }
  changed.then_some(out)
}

/// Is `expr` `Indeterminate`, or a list containing it at any depth?
fn contains_indeterminate(expr: &Expr) -> bool {
  match expr {
    Expr::Identifier(s) | Expr::Constant(s) => s == "Indeterminate",
    Expr::List(items) => items.iter().any(contains_indeterminate),
    _ => false,
  }
}

/// Max[args...] or Max[list] - Maximum value
pub fn max_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  extremum_ast(args, true)
}

/// Min[args...] or Min[list] - Minimum value
pub fn min_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  extremum_ast(args, false)
}

/// The text `::nord` shows for an item Max/Min cannot order, or `None` when
/// the item is a real number or a symbolic quantity that may still become
/// one. ComplexInfinity and the non-real DirectedInfinity[z] read as
/// `ComplexInfinity` / `z Infinity`; other non-real numbers (`I`, `1 + I`,
/// `I Sqrt[2]`) are shown as expressions.
pub(crate) fn unorderable_display(
  e: &Expr,
) -> Option<crate::syntax::MessagePiece<'_>> {
  use crate::syntax::MessagePiece;
  match e {
    Expr::Identifier(s) | Expr::Constant(s) if s == "ComplexInfinity" => {
      return Some(MessagePiece::Text("ComplexInfinity".to_string()));
    }
    Expr::FunctionCall { name, args } if name == "DirectedInfinity" => {
      return match args.as_slice() {
        [] => Some(MessagePiece::Text("ComplexInfinity".to_string())),
        [dir]
          if crate::functions::predicate_ast::is_numeric_q(dir)
            && try_eval_to_f64(dir).is_none() =>
        {
          Some(MessagePiece::Text(format!(
            "{} Infinity",
            expr_to_string(dir)
          )))
        }
        _ => None,
      };
    }
    _ => {}
  }
  if crate::functions::predicate_ast::is_complex_number(e) {
    return Some(MessagePiece::Expr(e));
  }
  // A numeric quantity with a non-zero imaginary part (I Sqrt[2]).
  if try_eval_to_f64(e).is_none()
    && crate::functions::predicate_ast::is_numeric_q(e)
    && let Ok(n) = crate::quietly(|| {
      crate::evaluator::evaluate_expr_to_expr(&call1("N", e.clone()))
    })
    && crate::functions::predicate_ast::is_complex_number(&n)
  {
    return Some(MessagePiece::Expr(e));
  }
  None
}

/// Whether `item` replaces `best`, an explicit number of equal value: Max
/// and Min are Orderless, and of equal numbers Max gives the last in
/// canonical order and Min the first (`Max[0, 0.]` is `0.`, `Min[0., 0]`
/// is `0`, `Max[1/2, 0.5]` is `1/2`).
fn breaks_tie(item: &Expr, best: &Expr, is_max: bool) -> bool {
  let explicit = |e: &Expr| {
    matches!(
      e,
      Expr::Integer(_)
        | Expr::BigInteger(_)
        | Expr::Real(_)
        | Expr::BigFloat(..)
    ) || matches!(e, Expr::FunctionCall { name, .. } if name == "Rational")
  };
  if !explicit(item) || !explicit(best) {
    return false;
  }
  // Machine values that agree are not enough for an arbitrary-precision
  // number: `0.99999999999999999999`37` is below 1.
  if (matches!(item, Expr::BigFloat(..)) || matches!(best, Expr::BigFloat(..)))
    && !crate::evaluator::evaluate_expr_to_expr(&plus(vec![
      item.clone(),
      times(vec![Expr::Integer(-1), best.clone()]),
    ]))
    .is_ok_and(|d| match &d {
      Expr::Integer(0) => true,
      Expr::Real(f) => *f == 0.0,
      Expr::BigFloat(digits, _) => digits.trim_start_matches('-') == "0",
      _ => false,
    })
  {
    return false;
  }
  let order =
    crate::functions::list_helpers_ast::sorting::canonical_cmp(item, best);
  if is_max {
    order == std::cmp::Ordering::Greater
  } else {
    order == std::cmp::Ordering::Less
  }
}

/// Shared implementation of Max (`is_max`) and Min.
/// The first largest (`is_max`) or smallest item when every item is an
/// `Integer` or a finite `Real`, or `None` when any item is anything else.
fn plain_number_extremum<'a>(
  items: &[&'a Expr],
  is_max: bool,
  orderless_ties: bool,
) -> Option<&'a Expr> {
  let value = |e: &Expr| match e {
    // Integers that convert to f64 exactly, so ties stay ties.
    Expr::Integer(n) if n.unsigned_abs() <= 1 << 53 => Some(*n as f64),
    Expr::Real(f) if f.is_finite() => Some(*f),
    _ => None,
  };
  let mut best: Option<(&'a Expr, f64)> = None;
  for &item in items {
    let v = value(item)?;
    let better = match best {
      None => true,
      Some((e, b)) => {
        (if is_max { v > b } else { v < b })
          || (orderless_ties && v == b && breaks_tie(item, e, is_max))
      }
    };
    if better {
      best = Some((item, v));
    }
  }
  best.map(|(e, _)| e)
}

fn extremum_ast(args: &[Expr], is_max: bool) -> Result<Expr, InterpreterError> {
  let head = if is_max { "Max" } else { "Min" };
  let identity = || {
    if is_max {
      // The evaluated `-Infinity`, not a symbol spelled that way.
      times2(Expr::Integer(-1), id_expr("Infinity"))
    } else {
      id_expr("Infinity")
    }
  };
  // An Indeterminate argument (at any depth, since lists are flattened)
  // makes the extremum Indeterminate: it cannot be ordered against anything.
  if args.iter().any(contains_indeterminate) {
    return Ok(id_expr("Indeterminate"));
  }
  if args.is_empty() {
    return Ok(identity());
  }

  // Any SparseArray argument is compared over its dense elements.
  if let Some(dense) = densify_sparse_args(args) {
    return extremum_ast(&dense, is_max);
  }

  let interval = if is_max {
    crate::functions::interval_ast::try_interval_max(args)
  } else {
    crate::functions::interval_ast::try_interval_min(args)
  };
  if let Some(result) = interval {
    return result;
  }

  // Flatten all nested lists
  let identity_value = identity();
  let mut items = flatten_lists(args);
  if items.is_empty() {
    return Ok(identity());
  }
  // An empty list contributes the identity, which a number absorbs:
  // `Min[{}, x]` is `Min[x, Infinity]`, `Min[{}, x, 1]` is `Min[1, x]`.
  fn has_empty_list(e: &Expr) -> bool {
    matches!(e, Expr::List(items)
      if items.is_empty() || items.iter().any(has_empty_list))
  }
  if args.iter().any(has_empty_list) {
    items.push(&identity_value);
  }

  // Only machine integers and reals (an image's pixel data, a list of
  // samples): one linear pass picks the first extreme item, as the general
  // path below does, without its canonical sorting of every item.
  // (Ties among list elements are not settled by the canonical order:
  // `Max[{0}, {0.}]` is `0`; see conformance_gaps.md.)
  let orderless_ties = !args.iter().any(|a| matches!(a, Expr::List(_)));
  if let Some(best) = plain_number_extremum(&items, is_max, orderless_ties) {
    return Ok(best.clone());
  }

  // All-Quantity case: compare magnitudes after unit conversion and return the
  // extreme quantity in its original unit.
  if let Some(result) =
    crate::functions::quantity_ast::try_quantity_extreme(&items, is_max)
  {
    return Ok(result);
  }

  let emit_nord = |display: crate::syntax::MessagePiece| {
    crate::emit_message(&crate::syntax::format_message_pieces(&[
      crate::syntax::MessagePiece::Text(format!(
        "{head}::nord: Invalid comparison with "
      )),
      display,
      crate::syntax::MessagePiece::Text(" attempted.".to_string()),
    ]));
  };
  let is_complex_infinity = |e: &Expr| {
    matches!(
      unorderable_display(e),
      Some(crate::syntax::MessagePiece::Text(t)) if t == "ComplexInfinity"
    )
  };
  let canonical = |v: &mut Vec<Expr>| {
    crate::functions::list_helpers_ast::stable_sort_by(
      v,
      crate::functions::list_helpers_ast::sorting::canonical_cmp,
    );
  };

  // A non-real number (I, 1 + I, I Sqrt[2], DirectedInfinity[I]) cannot be
  // ordered: the whole call stays unevaluated, lists unflattened, with one
  // ::nord per unorderable item, in canonical order for Max and in reverse
  // canonical order for Min (wolframscript-verified).
  if items.len() >= 2 {
    let is_complex = crate::functions::predicate_ast::is_complex_number;
    let is_explicit_real = |e: &Expr| {
      matches!(
        e,
        Expr::Integer(_)
          | Expr::BigInteger(_)
          | Expr::Real(_)
          | Expr::BigFloat(..)
      ) || matches!(e, Expr::FunctionCall { name, .. } if name == "Rational")
    };
    fn in_scan_order(mut v: Vec<&Expr>, is_max: bool) -> Vec<&Expr> {
      crate::functions::list_helpers_ast::stable_sort_by(&mut v, |a, b| {
        crate::functions::list_helpers_ast::sorting::canonical_cmp(a, b)
      });
      if !is_max {
        v.reverse();
      }
      v
    }
    // Max and Min are Orderless: the arguments, lists unflattened, are
    // compared in canonical order (Min reads it backwards), a list's
    // elements in turn. A non-real item met before any real number is
    // reported by itself, while a complex argument met after one fails
    // the comparison of the whole call, which is named and stays as
    // written (`Max[1, 2 + I]` names `Max[1, 2 + I]`, `Max[2 + I, 3]` names
    // `2 + I`, `Min[{1/2}, I]` names `Min[I, {1/2}]`). A complex number
    // inside a list is only reported (`Max[{1}, {2 + I}]`).
    let mut seen_real = false;
    let mut whole_call = false;
    let mut unorderable: Vec<crate::syntax::MessagePiece> = Vec::new();
    for arg in in_scan_order(args.iter().collect(), is_max) {
      if matches!(arg, Expr::List(_)) {
        for e in in_scan_order(flatten_lists(std::slice::from_ref(arg)), is_max)
        {
          if is_explicit_real(e) {
            seen_real = true;
          } else if let Some(display) = unorderable_display(e) {
            unorderable.push(display);
          }
        }
        continue;
      }
      if seen_real && is_complex(arg) {
        whole_call = true;
        break;
      }
      if is_explicit_real(arg) {
        seen_real = true;
      } else if let Some(display) = unorderable_display(arg) {
        unorderable.push(display);
      }
    }
    let has_non_real = whole_call
      || unorderable.iter().any(|d| {
        !matches!(d, crate::syntax::MessagePiece::Text(t) if t == "ComplexInfinity")
      });
    if has_non_real && args.iter().any(|a| matches!(a, Expr::List(_))) {
      // Each list is compared within itself first. One that holds a
      // non-real number among other elements fails there and is reported
      // whole, and the call stays as written (sorted); otherwise the lists
      // dissolve into their elements: `Max[{f[x]}, I]` is `Max[I, f[x]]`.
      // Nested lists are compared first, innermost out, and the first
      // that fails is named: one holding a non-real number fails if it has
      // other elements to compare it with, or took it from a nested list
      // (`Max[{{1, I}, {2}}]` names `{1, I}`, `Max[{{I}}, 1]` names
      // `{{I}}`, while `Max[{I}, 1]` dissolves).
      fn failing_list(list: &Expr) -> Result<bool, &Expr> {
        let Expr::List(items) = list else {
          return Ok(false);
        };
        let (mut non_real, mut nested) = (false, false);
        for item in items {
          if matches!(item, Expr::List(_)) {
            if failing_list(item)? {
              non_real = true;
              nested = true;
            }
          } else if unorderable_display(item).is_some() {
            non_real = true;
          }
        }
        if non_real && (items.len() >= 2 || nested) {
          Err(list)
        } else {
          Ok(non_real)
        }
      }
      let failing: Vec<&Expr> =
        args.iter().filter_map(|a| failing_list(a).err()).collect();
      if failing.is_empty() && whole_call {
        let mut kept = args.to_vec();
        canonical(&mut kept);
        let result = call(head, kept);
        emit_nord(crate::syntax::MessagePiece::Expr(&result));
        return Ok(result);
      }
      if failing.is_empty() {
        // The given call reports its non-real items, and the flattened one,
        // its real numbers reduced to their extreme one, reports them
        // again: `Max[{I}, 1/2]` and `Max[{1/2, 2.5}, I]` warn twice.
        for display in unorderable {
          if !matches!(&display, crate::syntax::MessagePiece::Text(t) if t == "ComplexInfinity")
          {
            emit_nord(display);
          }
        }
        let reals: Vec<(usize, f64)> = items
          .iter()
          .enumerate()
          .filter(|(_, e)| is_explicit_real(e))
          .filter_map(|(i, e)| try_eval_to_f64(e).map(|v| (i, v)))
          .collect();
        let best = reals
          .iter()
          .copied()
          .reduce(|acc, cur| {
            let better = if is_max { cur.1 > acc.1 } else { cur.1 < acc.1 };
            if better { cur } else { acc }
          })
          .map(|(i, _)| i);
        let flat: Vec<Expr> = items
          .iter()
          .enumerate()
          .filter(|(i, _)| {
            Some(*i) == best || !reals.iter().any(|(j, _)| j == i)
          })
          .map(|(_, e)| (*e).clone())
          .collect();
        return extremum_ast(&flat, is_max);
      }
      for list in failing {
        emit_nord(crate::syntax::MessagePiece::Expr(list));
      }
      let mut kept = args.to_vec();
      canonical(&mut kept);
      return Ok(call(head, kept));
    }
    if has_non_real {
      let mut kept = args.to_vec();
      canonical(&mut kept);
      let mut ci_reported = false;
      for display in unorderable {
        if matches!(&display, crate::syntax::MessagePiece::Text(t) if t == "ComplexInfinity")
        {
          if ci_reported {
            continue;
          }
          ci_reported = true;
        }
        emit_nord(display);
      }
      if whole_call {
        let result = call(head, kept);
        emit_nord(crate::syntax::MessagePiece::Expr(&result));
        return Ok(result);
      }
      // The real numbers still reduce to their extreme one, and the smaller
      // call is evaluated again, reporting the non-real items a second
      // time: `Max[I, 1, 2]` is `Max[I, 2]` with two messages.
      if !args.iter().any(|a| matches!(a, Expr::List(_))) {
        let reals: Vec<(usize, f64)> = args
          .iter()
          .enumerate()
          .filter_map(|(i, a)| try_eval_to_f64_with_infinity(a).map(|v| (i, v)))
          .collect();
        if reals.len() >= 2 {
          let best = reals
            .iter()
            .copied()
            .reduce(|acc, cur| {
              let better = if is_max { cur.1 > acc.1 } else { cur.1 < acc.1 };
              if better { cur } else { acc }
            })
            .map(|(i, _)| i);
          let reduced: Vec<Expr> = args
            .iter()
            .enumerate()
            .filter(|(i, _)| {
              Some(*i) == best || !reals.iter().any(|(j, _)| j == i)
            })
            .map(|(_, a)| a.clone())
            .collect();
          return extremum_ast(&reduced, is_max);
        }
      }
      return Ok(call(head, kept));
    }
  }

  // Separate numeric and symbolic arguments
  let mut best_val: Option<f64> = None;
  let mut best_expr: Option<&Expr> = None;
  let mut symbolic: Vec<Expr> = Vec::new();
  for item in &items {
    if let Some(n) = try_eval_to_f64_with_infinity(item) {
      let better = match (best_val, best_expr) {
        (Some(m), Some(e)) => {
          use std::cmp::Ordering::{Greater, Less};
          let exact = crate::evaluator::core_eval::exact_real_ord(item, e);
          match (exact, is_max) {
            (Some(Greater), _) => is_max,
            (Some(Less), _) => !is_max,
            _ => {
              (if is_max { n > m } else { n < m })
                || (orderless_ties && n == m && breaks_tie(item, e, is_max))
            }
          }
        }
        _ => true,
      };
      if better {
        best_val = Some(n);
        best_expr = Some(item);
      }
    } else {
      symbolic.push((*item).clone());
    }
  }

  // Max/Min are idempotent: Max[a, a] == a. Drop duplicate symbolic
  // arguments (numeric duplicates already collapse into the single best
  // value).
  {
    let mut seen = std::collections::HashSet::new();
    symbolic.retain(|e| seen.insert(expr_to_string(e)));
  }

  let mut result_args: Vec<Expr> = Vec::new();
  if let Some(expr) = best_expr {
    result_args.push((*expr).clone());
  }
  result_args.extend(symbolic);
  // Orderless: the kept arguments are in canonical order, so a real
  // infinity sorts after the symbols (Max[x, y, Infinity]).
  canonical(&mut result_args);

  // ComplexInfinity stays beside the real extremum. wolframscript reports
  // one ::nord for every evaluation of a call that compares it: the given
  // call (unless it is a lone list, which is only flattened), and once more
  // when a changed result is re-evaluated — Min[1, ComplexInfinity] warns
  // once, Min[1, 2, ComplexInfinity] twice.
  if items.len() >= 2 && items.iter().any(|e| is_complex_infinity(e)) {
    let mut given = args.to_vec();
    canonical(&mut given);
    let reevaluated = result_args.len() >= 2
      && result_args.iter().any(is_complex_infinity)
      && (given.len() != result_args.len()
        || given
          .iter()
          .zip(&result_args)
          .any(|(a, b)| expr_to_string(a) != expr_to_string(b)));
    let count = usize::from(args.len() >= 2) + usize::from(reevaluated);
    for _ in 0..count {
      emit_nord(crate::syntax::MessagePiece::Text(
        "ComplexInfinity".to_string(),
      ));
    }
  }

  match result_args.len() {
    0 => Ok(identity()),
    1 => Ok(result_args.remove(0)),
    _ => Ok(call(head, result_args)),
  }
}

use super::numerical::MACHINE_PRECISION_DIGITS;

/// Split a numeric expression into `(m, k)` with value `m·10^k`, so that
/// arbitrary-precision numbers beyond the f64 range (whose digit strings
/// run to hundreds of digits) can still be compared and combined.
pub(crate) fn scaled_parts(e: &Expr) -> Option<(f64, i64)> {
  let decompose = |f: f64| {
    if f == 0.0 || !f.is_finite() {
      (f, 0)
    } else {
      let k = f.abs().log10().floor() as i64;
      (f / 10f64.powi(k as i32), k)
    }
  };
  match e {
    Expr::BigFloat(digits, _) => {
      if let Some((mantissa, exponent)) =
        crate::functions::math_ast::numerical::split_compact_digits(digits)
      {
        return Some((mantissa.parse::<f64>().ok()?, exponent));
      }
      let (neg, abs) = match digits.strip_prefix('-') {
        Some(rest) => (true, rest),
        None => (false, digits.as_str()),
      };
      let (int_part, frac_part) = abs.split_once('.').unwrap_or((abs, ""));
      let int_trim = int_part.trim_start_matches('0');
      let (sig, k) = if int_trim.is_empty() {
        let frac_trim = frac_part.trim_start_matches('0');
        if frac_trim.is_empty() {
          return Some((0.0, 0));
        }
        let zeros = (frac_part.len() - frac_trim.len()) as i64;
        (frac_trim.to_string(), -(zeros + 1))
      } else {
        (format!("{int_trim}{frac_part}"), int_trim.len() as i64 - 1)
      };
      let lead: String = sig.chars().take(17).collect();
      let m: f64 = format!("{}.{}", &lead[..1], &lead[1..]).parse().ok()?;
      Some((if neg { -m } else { m }, k))
    }
    // Integers past the machine range (`2^2000`) are split from their
    // digits; their f64 value is infinite.
    Expr::BigInteger(n) => scaled_parts(&Expr::BigFloat(n.to_string(), 0.0)),
    Expr::FunctionCall { name, args }
      if name == "Rational"
        && args.len() == 2
        && args.iter().any(|a| matches!(a, Expr::BigInteger(_))) =>
    {
      let (mn, kn) = scaled_parts(&args[0])?;
      let (md, kd) = scaled_parts(&args[1])?;
      if md == 0.0 {
        return None;
      }
      let (m, k) = decompose(mn / md);
      Some((m, k + kn - kd))
    }
    other => try_eval_to_f64(other).map(decompose),
  }
}

/// Sum BigFloat (precision-tagged) numbers with precision tracking.
/// Handles BigFloat + BigFloat and BigFloat + Integer/Rational.
/// The operands of machine-precision arithmetic past the machine range: no
/// arbitrary-precision operand below machine precision. Machine reals stay
/// as they are, so a subnormal one keeps its exact binary value.
fn at_machine_precision(args: &[Expr]) -> Vec<Expr> {
  args
    .iter()
    .map(|a| match a {
      Expr::BigFloat(digits, p) => {
        Expr::BigFloat(digits.clone(), p.max(MACHINE_PRECISION_DIGITS))
      }
      other => other.clone(),
    })
    .collect()
}

/// A result of machine-precision arithmetic: a machine number when it is
/// back in the machine range (`8.^-345 * 10.^310`), else an
/// arbitrary-precision one with the precision wolframscript gives a machine
/// number past the range.
fn with_machine_overflow_precision(result: Expr) -> Expr {
  match &result {
    Expr::BigFloat(digits, _) => match digits.parse::<f64>() {
      Ok(f) if f.is_finite() => Expr::Real(f),
      _ => Expr::BigFloat(
        super::numerical::round_long_digits(digits),
        super::numerical::MACHINE_OVERFLOW_PRECISION,
      ),
    },
    _ => result,
  }
}

fn bigfloat_plus(args: &[Expr]) -> Expr {
  // The summands may lie far outside the machine range (an overflowed
  // `Exp[1000.]` is `1.97*^434`), so the error and precision bookkeeping is
  // done on mantissas scaled by the largest decimal exponent `scale`; the
  // precision of a sum only depends on ratios, which the scaling keeps.
  let parts: Vec<Option<(f64, i64)>> = args.iter().map(scaled_parts).collect();
  let scale = parts
    .iter()
    .flatten()
    .filter(|(m, _)| *m != 0.0)
    .map(|(_, k)| *k)
    .max()
    .unwrap_or(0);
  let at_scale = |(m, k): (f64, i64)| {
    let d = k - scale;
    if d < -300 {
      0.0
    } else {
      m * 10f64.powi(d as i32)
    }
  };
  // Absolute error of the sum: each inexact summand contributes |v|·10^-p;
  // exact summands (Integer, BigInteger, Rational) contribute none. It is
  // kept as a base-10 logarithm (scaled by `10^-scale`), because the error
  // of a summand far below the largest one is still what limits the
  // precision of the sum when that one is exact: `N[1/2, 30] + 2^2000` has
  // an error of 10^-633 at scale 10^602.
  let mut sum_val: f64 = 0.0;
  let mut log_error = f64::NEG_INFINITY;
  for (arg, part) in args.iter().zip(&parts) {
    sum_val += part.map_or(0.0, at_scale);
    let prec = match arg {
      Expr::BigFloat(_, prec) => *prec,
      Expr::Real(_) => MACHINE_PRECISION_DIGITS,
      _ => continue,
    };
    let Some((m, k)) = *part else { continue };
    // A zero of accuracy a errs by 10^-a.
    let term = if m == 0.0 && is_big_zero(arg) {
      -prec - scale as f64
    } else if m == 0.0 || !m.is_finite() {
      continue;
    } else {
      m.abs().log10() + (k - scale) as f64 - prec
    };
    let (hi, lo) = (log_error.max(term), log_error.min(term));
    log_error = hi + (1.0 + 10f64.powf(lo - hi)).log10();
  }
  let has_error = log_error.is_finite();
  let min_prec = || {
    args
      .iter()
      .filter_map(|a| match a {
        Expr::BigFloat(_, p) => Some(*p),
        Expr::Real(_) => Some(MACHINE_PRECISION_DIGITS),
        _ => None,
      })
      .reduce(f64::min)
      .unwrap_or(1.0)
  };
  // Precision of a sum whose (scaled) magnitude is `10^log_v`: the digits
  // its error leaves. Magnitudes are logarithms, so a result far below the
  // scale (`N[1/2, 30] + 2^2000 - 2^2000` at scale 10^602) does not flush
  // to zero.
  let precision_of = |log_v: f64| {
    crate::clamp_to_precision_bounds(if !log_v.is_finite() || !has_error {
      min_prec()
    } else {
      // (A sum below its error is a zero, decided before this.)
      (log_v - log_error).max(f64::MIN_POSITIVE)
    })
  };
  let log_abs = |v: f64| v.abs().log10();

  // Compute the value itself. When every summand can be evaluated to an
  // astro-float BigFloat (numeric literals, exact constants), sum in
  // arbitrary precision so digits past the machine-double limit are correct
  // (e.g. N[Pi,30] - 3 keeps ~28 accurate digits, not just 16) — and so the
  // precision comes from the true sum, which the f64 one loses to
  // cancellation (N[Pi,30]*10^25 - 31415926535897932384626433). Otherwise
  // fall back to the f64 approximation.
  if args.iter().all(is_bigfloat_evaluable_factor) {
    use astro_float::{BigFloat, RoundingMode};
    let rm = RoundingMode::ToEven;
    // Enough bits for the most precise summand at its magnitude, so the
    // exact parts of a canceling sum survive.
    let max_mag = scale as f64;
    let max_prec = args
      .iter()
      .filter_map(|a| match a {
        Expr::BigFloat(_, p) => Some(*p),
        Expr::Real(_) => Some(MACHINE_PRECISION_DIGITS),
        _ => None,
      })
      .fold(0.0f64, f64::max)
      .max(precision_of(log_abs(sum_val)))
      + max_mag.max(0.0);
    // Digits below the error of the sum carry no information, so a sum
    // whose largest summand is far outside the machine range needs no
    // more than the digits that summand resolves.
    let max_prec = if has_error {
      max_prec.min((-log_error).max(0.0) + 20.0)
    } else {
      max_prec
    };
    // One more word than the digits need: wolframscript keeps whole words
    // below the binary point, above the integer bits.
    let bits = nominal_bits(max_prec.ceil() as usize) + 64;
    if let Ok(mut cc) = crate::functions::math_ast::numerical::astro_consts() {
      let mut sum = BigFloat::from_i32(0, bits);
      let mut ok = true;
      for arg in args {
        if let Ok(v) = expr_to_bigfloat(arg, bits, rm, &mut cc) {
          sum = sum.add(&v, bits, rm);
        } else {
          ok = false;
          break;
        }
      }
      if ok {
        let mut sum_str =
          bigfloat_to_string(&sum, None, rm, &mut cc).unwrap_or_default();
        let log_value = scaled_parts(&Expr::BigFloat(sum_str.clone(), 0.0))
          .map_or(log_abs(sum_val), |(m, k)| log_abs(m) + (k - scale) as f64);
        // A sum below its own error is a zero of that accuracy:
        // N[Pi, 30] - N[Pi, 20] is 0``19.5.
        // The error is scaled by `10^-scale`.
        if has_error && log_value <= log_error {
          return Expr::BigFloat("0".to_string(), -log_error - scale as f64);
        }
        let result_prec = precision_of(log_value);
        let digits = wl_fraction_digits(&sum, result_prec);
        let limbs = crate::functions::math_ast::numerical::wl_fraction_limbs(
          &sum,
          result_prec,
        );
        if limbs > 0 {
          sum = sum.round(64 * limbs as usize, rm);
        }
        if let Ok(s) = bigfloat_to_string(&sum, Some(digits), rm, &mut cc) {
          sum_str = s;
          return Expr::BigFloat(sum_str, result_prec);
        }
      }
    }
  }

  // Fallback: format the f64 approximation to the result precision.
  let result_prec = precision_of(log_abs(sum_val));
  let display_prec = (result_prec.round() as usize).max(1);
  let result_str = format_bigfloat_value(sum_val, display_prec);
  Expr::BigFloat(result_str, result_prec)
}

/// True if `e` can be evaluated to an `astro_float::BigFloat` via
/// [`expr_to_bigfloat`] for use in [`bigfloat_times`]. Mirrors the input
/// shapes that `expr_to_bigfloat` accepts: numeric literals, the math
/// constants Wolfram tracks at arbitrary precision, and a sign-only
/// `UnaryOp::Minus` wrapper.
fn is_bigfloat_evaluable_factor(e: &Expr) -> bool {
  match e {
    Expr::Integer(_) | Expr::BigInteger(_) | Expr::Real(_) => true,
    Expr::BigFloat(_, _) => true,
    Expr::Constant(name) => {
      matches!(name.as_str(), "Pi" | "-Pi" | "E" | "Degree")
    }
    Expr::Identifier(name) => matches!(
      name.as_str(),
      "GoldenRatio" | "EulerGamma" | "Catalan" | "Glaisher" | "Khinchin"
    ),
    Expr::FunctionCall { name, args }
      if name == "Rational" && args.len() == 2 =>
    {
      args.iter().all(is_bigfloat_evaluable_factor)
    }
    Expr::FunctionCall { name, args } if name == "Power" && args.len() == 2 => {
      is_bigfloat_evaluable_factor(&args[0])
        && bigfloat_int_exponent(&args[1]).is_some()
    }
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      left,
      right,
    } => {
      is_bigfloat_evaluable_factor(left)
        && bigfloat_int_exponent(right).is_some()
    }
    Expr::UnaryOp {
      op: UnaryOperator::Minus,
      operand,
    } => is_bigfloat_evaluable_factor(operand),
    _ => false,
  }
}

/// Extract a small signed integer exponent (`Integer(n)` or `-Integer(n)`).
/// Used to recognize `Power[base, integer]` factors as bigfloat-evaluable.
fn bigfloat_int_exponent(e: &Expr) -> Option<i128> {
  match e {
    Expr::Integer(n) => Some(*n),
    Expr::UnaryOp {
      op: UnaryOperator::Minus,
      operand,
    } => {
      if let Expr::Integer(n) = operand.as_ref() {
        Some(-n)
      } else {
        None
      }
    }
    _ => None,
  }
}

/// Relative-error contribution of a [`bigfloat_times`] factor, expressed as
/// `-log10(rel_err)` so contributions can be combined via the
/// log-sum-exp formula. Returns `None` for exact (infinite-precision) factors.
fn factor_precision_contribution(e: &Expr) -> Option<f64> {
  match e {
    Expr::BigFloat(_, p) if *p > 0.0 => Some(*p),
    Expr::UnaryOp {
      op: UnaryOperator::Minus,
      operand,
    } => factor_precision_contribution(operand),
    Expr::FunctionCall { name, args } if name == "Power" && args.len() == 2 => {
      let p = factor_precision_contribution(&args[0])?;
      let n = bigfloat_int_exponent(&args[1])?;
      let abs_n = (n.unsigned_abs() as f64).max(1.0);
      Some(p - abs_n.log10())
    }
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      left,
      right,
    } => {
      let p = factor_precision_contribution(left)?;
      let n = bigfloat_int_exponent(right)?;
      let abs_n = (n.unsigned_abs() as f64).max(1.0);
      Some(p - abs_n.log10())
    }
    _ => None,
  }
}

/// Numeric value of an exponent expression as f64, for the precision formula
/// `result_prec = base_prec - log10(|exp|)`. Handles the exact-number shapes a
/// Power exponent can take (Integer, BigInteger, Rational, Real, BigFloat).
fn exponent_f64(exp: &Expr) -> Option<f64> {
  match exp {
    Expr::Integer(n) => Some(*n as f64),
    Expr::BigInteger(n) => n.to_string().parse::<f64>().ok(),
    Expr::Real(f) => Some(*f),
    Expr::BigFloat(s, _) => s.parse::<f64>().ok(),
    Expr::FunctionCall { name, args }
      if name == "Rational" && args.len() == 2 =>
    {
      let a = exponent_f64(&args[0])?;
      let b = exponent_f64(&args[1])?;
      if b == 0.0 { None } else { Some(a / b) }
    }
    Expr::UnaryOp {
      op: UnaryOperator::Minus,
      operand,
    } => exponent_f64(operand).map(|v| -v),
    _ => None,
  }
}

/// `base^exp` where `base` is a precision-tagged BigFloat and `exp` is a real
/// number. Computes the value in astro-float and tracks the result precision as
/// `base_prec - log10(|exp|)` (matching wolframscript: N[2,30]^2 has precision
/// 30 - log10(2), Sqrt[N[2,30]] has 30 - log10(1/2)). Returns None (deferring to
/// the symbolic/complex path) when the exponent is not a plain real, or the
/// base is negative with a non-integer exponent (a complex result).
fn try_bigfloat_power(
  base: &Expr,
  exp: &Expr,
) -> Option<Result<Expr, InterpreterError>> {
  use astro_float::RoundingMode;

  // A machine number on either side makes the power a machine number:
  // `1.5`30^1.3` and `1.3^1.5`30` are both machine reals.
  if let (Expr::BigFloat(b, _), Expr::Real(_))
  | (Expr::Real(_), Expr::BigFloat(b, _)) = (base, exp)
  {
    let machine = |e: &Expr| match e {
      Expr::BigFloat(..) => b.parse::<f64>().ok().map(Expr::Real),
      other => Some(other.clone()),
    };
    return Some(power_two(&machine(base)?, &machine(exp)?));
  }
  let base_prec = match base {
    Expr::BigFloat(_, p) if *p > 0.0 => *p,
    _ => return exact_base_bigfloat_power(base, exp),
  };
  let exp_val = exponent_f64(exp)?;
  if exp_val == 0.0 {
    return Some(Ok(Expr::Integer(1)));
  }
  let int_exp = match exp {
    Expr::Integer(n) => Some(*n),
    Expr::UnaryOp {
      op: UnaryOperator::Minus,
      operand,
    } => match operand.as_ref() {
      Expr::Integer(n) => Some(-n),
      _ => None,
    },
    _ => None,
  };

  let rm = RoundingMode::ToEven;
  // The base's relative error contributes |y| times itself; an inexact
  // exponent's error contributes |Log[x]| times its absolute error.
  let result_prec = crate::clamp_to_precision_bounds(match exp {
    Expr::BigFloat(_, exp_prec) => {
      let log_base = match base {
        Expr::BigFloat(digits, _) => {
          digits.parse::<f64>().map_or(0.0, |x| x.abs().ln().abs())
        }
        _ => 0.0,
      };
      let y = exp_val.abs();
      // -log10(y·10^-p_base + |Log[x]|·y·10^-p_exp).
      let from_exp = if log_base > 0.0 {
        *exp_prec - (log_base * y).log10()
      } else {
        f64::INFINITY
      };
      crate::combined_error_digits([base_prec - y.log10(), from_exp])
        .unwrap_or(f64::INFINITY)
    }
    _ => base_prec - exp_val.abs().log10(),
  });
  let bits = nominal_bits(base_prec.max(result_prec).ceil() as usize);
  let mut cc = match crate::functions::math_ast::numerical::astro_consts() {
    Ok(c) => c,
    Err(e) => {
      return Some(Err(InterpreterError::EvaluationError(format!("{e}"))));
    }
  };
  let base_bf = match expr_to_bigfloat(base, bits, rm, &mut cc) {
    Ok(b) => b,
    Err(e) => return Some(Err(e)),
  };

  let result = if let Some(n) = int_exp {
    bigfloat_powi(&base_bf, n, bits, rm)
  } else {
    // A negative base under a real non-integer exponent is the principal
    // value |b|^p (Cos[p Pi] + I Sin[p Pi]).
    if base_bf.is_negative()
      && let Expr::BigFloat(_, exp_prec) = exp
    {
      return Some(negative_base_inexact_power(
        &base_bf.abs(),
        base_prec,
        exp,
        *exp_prec,
        bits,
        &mut cc,
      ));
    }
    if base_bf.is_negative() {
      return Some(bigfloat_negative_base_power(
        &base_bf.abs(),
        exp,
        exp_val,
        base_prec - exp_val.abs().log10(),
        bits,
        &mut cc,
      ));
    }
    // Square roots go through the dedicated routine: `pow` never terminates
    // when the root is exact (e.g. Sqrt[4.`3.]) since the rounding test
    // cannot be decided.
    if exp_val == 0.5 {
      base_bf.sqrt(bits, rm)
    } else {
      let exp_bf = match expr_to_bigfloat(exp, bits, rm, &mut cc) {
        Ok(e) => e,
        Err(e) => return Some(Err(e)),
      };
      base_bf.pow_fast(&exp_bf, bits, rm, &mut cc)
    }
  };

  let digits = wl_fraction_digits(&result, result_prec);
  let result_str = match bigfloat_to_string(&result, Some(digits), rm, &mut cc)
  {
    Ok(s) => s,
    Err(e) => return Some(Err(e)),
  };
  Some(Ok(Expr::BigFloat(result_str, result_prec)))
}

/// An exact positive number raised to an arbitrary-precision exponent:
/// `10^0.5`20` is a number whose precision is the exponent's less the digits
/// `y Log[x]` magnifies its error by, as in Wolfram.
fn exact_base_bigfloat_power(
  base: &Expr,
  exp: &Expr,
) -> Option<Result<Expr, InterpreterError>> {
  use astro_float::RoundingMode;
  let Expr::BigFloat(_, exp_prec) = exp else {
    return None;
  };
  // `E^y` is `Exp[y]`, handled on its own.
  if *exp_prec <= 0.0
    || matches!(base, Expr::Constant(c) | Expr::Identifier(c) if c == "E")
    || crate::functions::math_ast::contains_inexact_real(base)
    || !crate::functions::predicate_ast::is_numeric_q(base)
  {
    return None;
  }
  let x = try_eval_to_f64(base).filter(|x| *x > 0.0 && *x != 1.0)?;
  let y = exponent_f64(exp)?;
  // A rational base is exact; any other numeric base is first numericized
  // at the exponent's precision, so its own error adds `y` to the factor.
  let rational = matches!(base, Expr::Integer(_) | Expr::BigInteger(_))
    || matches!(base, Expr::FunctionCall { name, .. } if name == "Rational");
  let magnification = (y * x.ln()).abs() + if rational { 0.0 } else { y.abs() };
  if magnification == 0.0 || !magnification.is_finite() {
    return None;
  }
  let result_prec = exp_prec - magnification.log10();
  let rm = RoundingMode::ToEven;
  let bits = nominal_bits(exp_prec.max(result_prec).ceil() as usize + 10);
  let mut cc = match crate::functions::math_ast::numerical::astro_consts() {
    Ok(c) => c,
    Err(e) => {
      return Some(Err(InterpreterError::EvaluationError(format!("{e}"))));
    }
  };
  let base_digits = if rational {
    exp_prec.max(result_prec) + 10.0
  } else {
    *exp_prec
  };
  let base_n =
    match crate::functions::math_ast::n_eval_arbitrary(base, base_digits) {
      Ok(b) => b,
      Err(e) => return Some(Err(e)),
    };
  let base_bf = match expr_to_bigfloat(&base_n, bits, rm, &mut cc) {
    Ok(b) => b,
    Err(e) => return Some(Err(e)),
  };
  let exp_bf = match expr_to_bigfloat(exp, bits, rm, &mut cc) {
    Ok(e) => e,
    Err(e) => return Some(Err(e)),
  };
  let result = base_bf.pow_fast(&exp_bf, bits, rm, &mut cc);
  let digits = wl_fraction_digits(&result, result_prec);
  Some(
    bigfloat_to_string(&result, Some(digits), rm, &mut cc)
      .map(|s| Expr::BigFloat(s, result_prec)),
  )
}

/// `(-a)^y` for arbitrary-precision `a > 0` and `y`: wolframscript's
/// `Exp[y Log[-a]]`. The exponent `w = y Log[a] + y Pi I` is off by
/// `|Log[a]| e_y + |y| e_a / a` in its real part and `Pi e_y` in its
/// imaginary part, and the exponential carries those errors through its
/// Jacobian (see `bigfloat_complex_function`).
fn negative_base_inexact_power(
  magnitude: &astro_float::BigFloat,
  base_prec: f64,
  exp: &Expr,
  exp_prec: f64,
  bits: usize,
  cc: &mut astro_float::Consts,
) -> Result<Expr, InterpreterError> {
  use astro_float::RoundingMode;
  let rm = RoundingMode::ToEven;
  // Guard digits: the parts are rounded to their own precision at the end.
  let bits = bits + 128;
  let y = expr_to_bigfloat(exp, bits, rm, cc)?;
  let modulus = magnitude.pow_fast(&y, bits, rm, cc);
  let angle = y.mul(&cc.pi(bits, rm), bits, rm);
  let u = modulus.mul(&angle.cos(bits, rm, cc), bits, rm);
  let v = modulus.mul(&angle.sin(bits, rm, cc), bits, rm);

  let f64_of = |x: &astro_float::BigFloat| {
    crate::functions::math_ast::numerical::bigfloat_to_f64_approx(x)
      .unwrap_or(0.0)
  };
  let (a, y_val) = (f64_of(magnitude), f64_of(&y));
  // Accuracies (-log10 of the absolute errors) of the exponent's parts.
  let acc_y = exp_prec - y_val.abs().log10();
  let rel_a = base_prec; // -log10(e_a / a)
  let acc_wu = crate::combined_error_digits([
    acc_y - a.ln().abs().log10(),
    rel_a - y_val.abs().log10(),
  ])
  .unwrap_or(f64::INFINITY);
  let acc_wv = acc_y - std::f64::consts::PI.log10();
  // e_u = |Re f| e_wu + |Im f| e_wv, e_v = |Im f| e_wu + |Re f| e_wv.
  let term = |c: f64, acc: f64| {
    if c == 0.0 {
      f64::INFINITY
    } else {
      acc - c.abs().log10()
    }
  };
  let (re, im) = (f64_of(&u), f64_of(&v));
  let acc_u =
    crate::combined_error_digits([term(re, acc_wu), term(im, acc_wv)])
      .unwrap_or(f64::INFINITY);
  let acc_v =
    crate::combined_error_digits([term(im, acc_wu), term(re, acc_wv)])
      .unwrap_or(f64::INFINITY);
  crate::functions::math_ast::numerical::complex_bigfloat_with_accuracies(
    &u, &v, acc_u, acc_v, cc,
  )
}

/// `(-a)^p` for an arbitrary-precision `a > 0` and a real non-integer `p`:
/// `a^p (Cos[p Pi] + I Sin[p Pi])`, with no real part when `p` is a
/// half-integer (`(-2.5`20)^(1/2)` is `1.58…`20 I`).
fn bigfloat_negative_base_power(
  magnitude: &astro_float::BigFloat,
  exp: &Expr,
  exp_val: f64,
  precision: f64,
  bits: usize,
  cc: &mut astro_float::Consts,
) -> Result<Expr, InterpreterError> {
  use astro_float::{BigFloat, RoundingMode};
  let rm = RoundingMode::ToEven;
  let modulus = if exp_val.abs() == 0.5 {
    let root = magnitude.sqrt(bits, rm);
    if exp_val < 0.0 {
      BigFloat::from_i32(1, bits).div(&root, bits, rm)
    } else {
      root
    }
  } else {
    magnitude.pow_fast(&expr_to_bigfloat(exp, bits, rm, cc)?, bits, rm, cc)
  };
  let to_expr = |v: &BigFloat, cc: &mut astro_float::Consts| {
    let digits = wl_fraction_digits(v, precision);
    bigfloat_to_string(v, Some(digits), rm, cc)
      .map(|s| Expr::BigFloat(s, precision))
  };
  let twice = 2.0 * exp_val;
  let (re, im) = if twice.fract() == 0.0 {
    // Half-integer p = k + 1/2: Sin[p Pi] = (-1)^k, Cos[p Pi] = 0.
    let k = (exp_val - 0.5).round() as i64;
    let im = if k.rem_euclid(2) == 0 {
      modulus
    } else {
      modulus.neg()
    };
    (None, im)
  } else {
    let angle =
      expr_to_bigfloat(exp, bits, rm, cc)?.mul(&cc.pi(bits, rm), bits, rm);
    (
      Some(modulus.mul(&angle.cos(bits, rm, cc), bits, rm)),
      modulus.mul(&angle.sin(bits, rm, cc), bits, rm),
    )
  };
  let im_term = times(vec![to_expr(&im, cc)?, Expr::Identifier("I".into())]);
  Ok(match re {
    Some(re) => plus(vec![to_expr(&re, cc)?, im_term]),
    None => im_term,
  })
}

/// Multiply BigFloat-tagged numbers with precision tracking. Mirrors
/// [`bigfloat_plus`] but for products: the value is computed in
/// astro-float at the full bit budget, and the result precision is
/// tracked via the per-factor relative-error formula
/// `1/p_result = sum 1/p_i`.
fn bigfloat_times(args: &[Expr]) -> Result<Expr, InterpreterError> {
  use astro_float::{BigFloat, RoundingMode};

  // A zero of accuracy a times anything is a zero: its error 10^-a scales
  // with the other factors (`0``1 * 3.`20` is `0``0.52…`), and two zeros
  // multiply their errors (`0``1 * 0``2` is `0``3.`).
  if args.iter().any(is_big_zero) {
    let mut accuracy = 0.0;
    for arg in args {
      match arg {
        Expr::BigFloat(_, a) if is_big_zero(arg) => accuracy += a,
        other => match crate::functions::math_ast::try_eval_to_f64(other) {
          Some(v) if v != 0.0 && v.is_finite() => accuracy -= v.abs().log10(),
          _ => {
            return Err(InterpreterError::EvaluationError(
              "bigfloat_times: no magnitude for a factor of a zero".into(),
            ));
          }
        },
      }
    }
    return Ok(Expr::BigFloat("0".to_string(), accuracy));
  }

  // Combine per-factor relative errors. Each finite-precision factor
  // contributes `10^(-p)` to the result's total relative error; the
  // result precision is `-log10(Σ 10^(-p_i))`. Exact factors (Integer,
  // Rational, exact constants) contribute zero error and don't bound
  // the result. Power[bf, n] contributes `|n|·10^(-p)` because the
  // relative error of `x^n` scales linearly with `|n|`.
  let contribs: Vec<f64> = args
    .iter()
    .filter_map(factor_precision_contribution)
    .collect();
  if contribs.is_empty() {
    return Err(InterpreterError::EvaluationError(
      "bigfloat_times called without any BigFloat operand".into(),
    ));
  }
  let min_contrib = contribs.iter().copied().fold(f64::INFINITY, f64::min);
  let result_prec = crate::clamp_to_precision_bounds(
    crate::combined_error_digits(contribs.iter().copied())
      .unwrap_or(min_contrib),
  );

  // One more word than the digits need, so the product rounded to
  // wolframscript's limb grid below the binary point is correct there.
  let bits = nominal_bits(min_contrib.max(result_prec).ceil() as usize) + 64;
  let rm = RoundingMode::ToEven;
  let mut cc = crate::functions::math_ast::numerical::astro_consts()
    .map_err(|e| InterpreterError::EvaluationError(format!("{e}")))?;

  let mut product = BigFloat::from_i32(1, bits);
  for arg in args {
    let factor = expr_to_bigfloat(arg, bits, rm, &mut cc)?;
    product = product.mul(&factor, bits, rm);
  }
  let limbs = crate::functions::math_ast::numerical::wl_fraction_limbs(
    &product,
    result_prec,
  );
  if limbs > 0 && !product.is_inf() {
    product = product.round(64 * limbs as usize, rm);
  }
  // Past the range of the number type itself.
  if product.is_inf() {
    return Ok(crate::functions::math_ast::numerical::out_of_range_result(
      true,
    ));
  }

  let digits = wl_fraction_digits(&product, result_prec);
  let result_str = bigfloat_to_string(&product, Some(digits), rm, &mut cc)?;
  Ok(Expr::BigFloat(result_str, result_prec))
}

/// Check if Plus args represent DateObject subtraction (d1 - d2) and handle it.
/// Returns Some(Ok(Quantity[n, "Days"])) if applicable.
fn try_date_object_subtraction(
  args: &[Expr],
) -> Option<Result<Expr, InterpreterError>> {
  if args.len() != 2 {
    return None;
  }

  fn is_date_object(e: &Expr) -> bool {
    matches!(e, Expr::FunctionCall { name, .. } if name == "DateObject")
  }

  fn extract_negated_date(e: &Expr) -> Option<&Expr> {
    // Matches Times[-1, DateObject[...]] or UnaryOp(Minus, DateObject[...])
    match e {
      Expr::BinaryOp {
        op: BinaryOperator::Times,
        left,
        right,
      } => {
        if matches!(left.as_ref(), Expr::Integer(-1)) && is_date_object(right) {
          Some(right)
        } else if matches!(right.as_ref(), Expr::Integer(-1))
          && is_date_object(left)
        {
          Some(left)
        } else {
          None
        }
      }
      Expr::FunctionCall { name, args: fargs }
        if name == "Times" && fargs.len() == 2 =>
      {
        if matches!(&fargs[0], Expr::Integer(-1)) && is_date_object(&fargs[1]) {
          Some(&fargs[1])
        } else if matches!(&fargs[1], Expr::Integer(-1))
          && is_date_object(&fargs[0])
        {
          Some(&fargs[0])
        } else {
          None
        }
      }
      Expr::UnaryOp {
        op: UnaryOperator::Minus,
        operand,
      } if is_date_object(operand) => Some(operand),
      _ => None,
    }
  }

  // Pattern: DateObject[...] + Times[-1, DateObject[...]]
  // i.e. d1 - d2
  if is_date_object(&args[0])
    && let Some(d2) = extract_negated_date(&args[1])
  {
    return Some(crate::functions::datetime_ast::date_difference_ast(&[
      d2.clone(),
      args[0].clone(),
    ]));
  }
  if is_date_object(&args[1])
    && let Some(d1) = extract_negated_date(&args[0])
  {
    return Some(crate::functions::datetime_ast::date_difference_ast(&[
      args[1].clone(),
      d1.clone(),
    ]));
  }

  None
}

/// Adds one or more calendar-unit `Quantity` time spans to a single
/// `TimeObject[{h, m, s}, ...] + Quantity[n, unit]` shifts the time of day by
/// the given duration (Seconds/Minutes/Hours/Days), wrapping around a 24-hour
/// day. Subtraction arrives as a negated quantity. The result keeps the input's
/// granularity (from its field count) and carries a `0.` time-zone field, e.g.
/// `TimeObject[{14, 30, 0}, ...] + Quantity[90, "Minutes"]` ->
/// `TimeObject[{16, 0, 0}, Instant, 0.]`.
fn try_time_object_plus_quantity(
  args: &[Expr],
) -> Option<Result<Expr, InterpreterError>> {
  if args.len() < 2 {
    return None;
  }
  // (total seconds since midnight, number of fields) for a TimeObject.
  fn time_object_seconds(e: &Expr) -> Option<(f64, usize)> {
    if let Expr::FunctionCall { name, args } = e
      && name == "TimeObject"
      && !args.is_empty()
      && let Expr::List(items) = &args[0]
      && (1..=3).contains(&items.len())
    {
      let mut comps = Vec::with_capacity(items.len());
      for it in items {
        match it {
          Expr::Integer(n) => comps.push(*n as f64),
          Expr::Real(r) => comps.push(*r),
          _ => return None,
        }
      }
      let total = comps.first().copied().unwrap_or(0.0) * 3600.0
        + comps.get(1).copied().unwrap_or(0.0) * 60.0
        + comps.get(2).copied().unwrap_or(0.0);
      return Some((total, comps.len()));
    }
    None
  }
  // A time-valued Quantity (possibly negated via Times[-1, ...]) in seconds.
  fn time_quantity_seconds(e: &Expr) -> Option<f64> {
    if let Expr::FunctionCall { name, args: ta } = e
      && name == "Times"
      && ta.len() == 2
      && matches!(&ta[0], Expr::Integer(-1))
    {
      return time_quantity_seconds(&ta[1]).map(|s| -s);
    }
    if let Expr::FunctionCall { name, args: qa } = e
      && name == "Quantity"
      && qa.len() == 2
      && let Expr::String(unit) = &qa[1]
    {
      let val = match &qa[0] {
        Expr::Integer(n) => *n as f64,
        Expr::Real(r) => *r,
        _ => return None,
      };
      let factor = match unit.as_str() {
        "Seconds" | "Second" => 1.0,
        "Minutes" | "Minute" => 60.0,
        "Hours" | "Hour" => 3600.0,
        "Days" | "Day" => 86400.0,
        _ => return None,
      };
      return Some(val * factor);
    }
    None
  }

  let mut to_idx = None;
  for (i, a) in args.iter().enumerate() {
    if matches!(a, Expr::FunctionCall { name, .. } if name == "TimeObject") {
      if to_idx.is_some() {
        return None; // more than one TimeObject
      }
      to_idx = Some(i);
    }
  }
  let to_idx = to_idx?;
  let (base, fields) = time_object_seconds(&args[to_idx])?;
  let mut delta = 0.0;
  for (i, a) in args.iter().enumerate() {
    if i == to_idx {
      continue;
    }
    delta += time_quantity_seconds(a)?; // any non-time summand aborts
  }
  let total = (base + delta).rem_euclid(86400.0);

  let field = |v: f64| -> Expr {
    if v.fract() == 0.0 {
      Expr::Integer(v as i128)
    } else {
      Expr::Real(v)
    }
  };
  let (comps, granularity): (Vec<Expr>, &str) = match fields {
    1 => (
      vec![Expr::Integer((total / 3600.0).floor() as i128)],
      "Hour",
    ),
    2 => {
      let tm = (total / 60.0).floor();
      let h = (tm / 60.0).floor();
      (
        vec![
          Expr::Integer(h as i128),
          Expr::Integer((tm - h * 60.0) as i128),
        ],
        "Minute",
      )
    }
    _ => {
      let h = (total / 3600.0).floor();
      let rem = total - h * 3600.0;
      let m = (rem / 60.0).floor();
      (
        vec![
          Expr::Integer(h as i128),
          Expr::Integer(m as i128),
          field(rem - m * 60.0),
        ],
        "Instant",
      )
    }
  };
  Some(Ok(call(
    "TimeObject",
    vec![
      Expr::List(comps.into()),
      str_expr(granularity),
      Expr::Real(0.0),
    ],
  )))
}

/// `DateObject`: e.g. `DateObject[{2024, 7, 4}] + Quantity[1, "Days"]` shifts
/// the date to July 5. Subtraction arrives here as a negated quantity
/// (`Quantity[-n, unit]`). Only the calendar units Days/Weeks/Months/Years are
/// handled (the ones DatePlus resolves correctly); other units, or symbolic
/// summands, leave the sum for ordinary Plus handling.
fn try_date_object_plus_quantity(
  args: &[Expr],
) -> Option<Result<Expr, InterpreterError>> {
  if args.len() < 2 {
    return None;
  }

  fn is_date_object(e: &Expr) -> bool {
    matches!(e, Expr::FunctionCall { name, .. } if name == "DateObject")
  }
  fn is_calendar_quantity(e: &Expr) -> bool {
    if let Expr::FunctionCall { name, args: qa } = e
      && name == "Quantity"
      && qa.len() == 2
      && let Expr::String(unit) = &qa[1]
    {
      matches!(
        unit.as_str(),
        "Days"
          | "Day"
          | "Weeks"
          | "Week"
          | "Months"
          | "Month"
          | "Years"
          | "Year"
      )
    } else {
      false
    }
  }

  // Exactly one DateObject summand; every other summand a calendar quantity.
  let mut date_idx = None;
  for (i, a) in args.iter().enumerate() {
    if is_date_object(a) {
      if date_idx.is_some() {
        return None; // more than one DateObject: not a simple shift
      }
      date_idx = Some(i);
    }
  }
  let date_idx = date_idx?;
  let quantities: Vec<&Expr> = args
    .iter()
    .enumerate()
    .filter(|(i, _)| *i != date_idx)
    .map(|(_, a)| a)
    .collect();
  if quantities.is_empty()
    || !quantities.iter().all(|q| is_calendar_quantity(q))
  {
    return None;
  }

  // Fold the shifts through DatePlus, one quantity at a time.
  let mut date = args[date_idx].clone();
  for q in quantities {
    match crate::functions::datetime_ast::date_plus_ast(&[
      date.clone(),
      (*q).clone(),
    ]) {
      Ok(next) if is_date_object(&next) => date = next,
      _ => return None, // DatePlus did not yield a date: leave for Plus
    }
  }
  Some(Ok(date))
}
