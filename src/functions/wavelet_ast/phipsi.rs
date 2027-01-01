//! WaveletPhi and WaveletPsi: scaling and wavelet functions.
//!
//! - HaarWavelet and ShannonWavelet have explicit formulas (returned
//!   symbolically for any x).
//! - The continuous families (MexicanHat, Morlet, Paul, DGaussian, Gabor)
//!   have explicit psi formulas; their phi does not exist.
//! - The compactly supported discrete families evaluate numerically via the
//!   cascade recursion phi(x) = 2 Sum_k a_k phi(2x - k) on a dyadic grid;
//!   symbolic arguments stay unevaluated (Wolfram returns an
//!   InterpolatingFunction there).
//! - MeyerWavelet and BattleLemarieWavelet evaluate numerically from their
//!   Fourier-domain definitions.

use super::continuous::{ContinuousWaveletSpec, parse_continuous_wavelet};
use super::data::{WaveletSpec, parse_discrete_wavelet};
use super::filters::{meyer_nu, wavelet_filters};
#[allow(unused_imports)]
use super::*;

fn num(e: &Expr) -> Option<f64> {
  crate::functions::math_ast::expr_to_num(e)
}

fn eval(e: Expr) -> Expr {
  crate::evaluator::evaluate_expr_to_expr(&e).unwrap_or(e)
}

/// Parse and evaluate an internally generated Wolfram Language template with
/// `#x#` replaced by the rendered argument expression.
fn formula(template: &str, x: &Expr) -> Expr {
  let code = template.replace("#x#", &format!("({})", expr_to_string(x)));
  match crate::syntax::string_to_expr(&code) {
    Ok(e) => eval(e),
    Err(_) => fail_expr(),
  }
}

/// A formula taken at a number is a machine number.
fn numeric_at_numbers(x: &Expr, value: Expr) -> Expr {
  if num(x).is_none() {
    return value;
  }
  eval(call1("N", value))
}

fn wrap_real_if_numeric(x: &Expr, v: f64) -> Expr {
  // Match precision behavior: numeric input gives machine reals.
  let _ = x;
  Expr::Real(v)
}

pub fn wavelet_psi_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  Ok(wavelet_phi_psi_ast(args, false))
}

pub fn wavelet_phi_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  Ok(wavelet_phi_psi_ast(args, true))
}

fn wavelet_phi_psi_ast(args: &[Expr], phi: bool) -> Expr {
  let fname = if phi { "WaveletPhi" } else { "WaveletPsi" };
  let positional: Vec<&Expr> = args
    .iter()
    .filter(|a| !matches!(a, Expr::Rule { .. }))
    .collect();
  if positional.is_empty() || positional.len() > 3 {
    crate::emit_message(&format!(
      "{fname}::argt: {fname} called with an invalid number of arguments."
    ));
    return unevaluated(fname, args);
  }
  let wave = positional[0];
  // The pure-function form WaveletPhi[wave] would be an
  // InterpolatingFunction; only the explicit-formula families produce one.
  let Some(x) = positional.get(1) else {
    let has_formula = !phi && parse_continuous_wavelet(wave).is_some()
      || matches!(
        parse_discrete_wavelet(wave),
        Some(WaveletSpec::Haar | WaveletSpec::Shannon(_))
      );
    if has_formula {
      let mut at_slot = args.to_vec();
      at_slot.insert(1, Expr::Slot(1));
      let body = wavelet_phi_psi_ast(&at_slot, phi);
      if !matches!(&body, Expr::FunctionCall { name, .. } if name == fname) {
        return Expr::Function {
          body: Box::new(body),
        };
      }
    }
    return unevaluated(fname, args);
  };
  let dual = matches!(positional.get(2), Some(Expr::String(s)) if s == "Dual");
  if let Some(property) = positional.get(2)
    && !matches!(property, Expr::String(s) if s == "Dual" || s == "Primal")
  {
    crate::emit_message(&format!(
      "{fname}::wprop: The third argument must be one of Dual or Primal."
    ));
    return unevaluated(fname, args);
  }
  if dual
    && parse_discrete_wavelet(wave).is_some()
    && !matches!(wave, Expr::FunctionCall { name, .. }
      if name.contains("Biorthogonal") || name == "CDFWavelet"
        || name.contains("ReverseBiorthogonal"))
  {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      &format!("{fname}::invpro: Property Dual is not applicable to "),
      wave,
      ".",
    ));
    return unevaluated(fname, args);
  }

  // Continuous families: explicit psi, no phi.
  if let Some(cspec) = parse_continuous_wavelet(wave) {
    if phi {
      crate::emit_message(&crate::syntax::format_message_with_expr(
        &format!("{fname}::nophi: The wavelet "),
        wave,
        " has no scaling function.",
      ));
      return unevaluated(fname, args);
    }
    if let ContinuousWaveletSpec::MexicanHat(width) = &cspec
      && !num(width).is_some_and(|w| w > 0.0)
    {
      crate::emit_message(&crate::syntax::format_message_with_expr(
        "MexicanHatWavelet::width: The specified width parameter ",
        width,
        " should be a positive machine number.",
      ));
      return unevaluated(fname, args);
    }
    let result = continuous_psi(&cspec, x);
    return numeric_at_numbers(x, result);
  }

  let Some(spec) = parse_discrete_wavelet(wave) else {
    // A symbol may still name a wavelet later.
    // (A wrong number of arguments has been reported.)
    let miscounted = matches!(wave, Expr::FunctionCall { name, args }
    if crate::evaluator::dispatch::arg_count::too_many_arguments(
      name,
      args.len(),
    ));
    if !matches!(wave, Expr::Identifier(_) | Expr::String(_))
      && !miscounted
      && !crate::functions::predicate_ast::is_numeric_q(wave)
      && !super::data::report_wavelet_order(wave)
    {
      crate::emit_message(&crate::syntax::format_message_with_expr(
        &format!("{fname}::bbdwave: The specification "),
        wave,
        " is not a valid wavelet specification recognized by the system.",
      ));
    }
    return unevaluated(fname, args);
  };

  match &spec {
    WaveletSpec::Haar => numeric_at_numbers(x, haar_phi_psi(x, phi)),
    WaveletSpec::Shannon(_) => numeric_at_numbers(x, shannon_phi_psi(x, phi)),
    WaveletSpec::Meyer(n, _) => match num(x) {
      Some(t) => wrap_real_if_numeric(x, meyer_phi_psi_numeric(*n, t, phi)),
      None => unevaluated(fname, args),
    },
    WaveletSpec::BattleLemarie(_, _) => match num(x) {
      Some(t) => {
        let filters = wavelet_filters(&spec).unwrap();
        wrap_real_if_numeric(x, cascade_eval(&filters, t, phi, dual))
      }
      None => unevaluated(fname, args),
    },
    _ => match num(x) {
      Some(t) => {
        let Some(filters) = wavelet_filters(&spec) else {
          return unevaluated(fname, args);
        };
        wrap_real_if_numeric(x, cascade_eval(&filters, t, phi, dual))
      }
      None => unevaluated(fname, args),
    },
  }
}

fn haar_phi_psi(x: &Expr, phi: bool) -> Expr {
  if phi {
    formula("Piecewise[{{1, 0 <= #x# < 1}}]", x)
  } else {
    formula("Piecewise[{{-1, 1/2 < #x# < 1}, {1, 0 < #x# < 1/2}}]", x)
  }
}

fn shannon_phi_psi(x: &Expr, phi: bool) -> Expr {
  if phi {
    // sinc(pi x)
    formula("Sinc[Pi #x#]", x)
  } else {
    // (Sin[2 Pi x] - Cos[Pi x]) / (Pi (1/2 - x))  — the doc formula
    // 2 (Sin[2 Pi x] - Cos[Pi x]) / (Pi - 2 Pi x)
    formula("(2 (Sin[2 Pi #x#] - Cos[Pi #x#]))/(Pi - 2 Pi #x#)", x)
  }
}

fn continuous_psi(spec: &ContinuousWaveletSpec, x: &Expr) -> Expr {
  match spec {
    ContinuousWaveletSpec::MexicanHat(sigma) => {
      let s = expr_to_string(sigma);
      let template = format!(
        "-2/(Sqrt[3 ({s})] Pi^(1/4)) (-1 + #x#^2/({s})^2) Exp[-#x#^2/(2 ({s})^2)]"
      );
      formula(&template, x)
    }
    ContinuousWaveletSpec::Morlet => {
      formula("Cos[Pi Sqrt[2/Log[2]] #x#]/(E^(#x#^2/2) Pi^(1/4))", x)
    }
    ContinuousWaveletSpec::Gabor(omega) => {
      let w = expr_to_string(omega);
      let template = format!("Exp[I ({w}) #x# - #x#^2/2]/Pi^(1/4)");
      formula(&template, x)
    }
    ContinuousWaveletSpec::DGaussian(order) => {
      // (-1)^(n+1)/Sqrt[Gamma[n + 1/2]] D[Exp[-t^2/2], {t, n}], the
      // derivative being a Hermite polynomial times the exponential.
      let Expr::Integer(n) = order else {
        return call(
          "WaveletPsi",
          vec![call1("DGaussianWavelet", order.clone()), x.clone()],
        );
      };
      let odd = n.rem_euclid(2);
      let template = format!(
        "-1/Sqrt[Gamma[{n} + 1/2]] ((wpsivar^{odd} Expand[2^(-{n}/2) HermiteH[{n}, wpsivar/Sqrt[2]]/wpsivar^{odd}]) /. wpsivar -> #x#) Exp[-#x#^2/2]"
      );
      formula(&template, x)
    }
    ContinuousWaveletSpec::Paul(order) => {
      let m = expr_to_string(order);
      let template = format!(
        "(2^({m}) I^({m}) ({m})!)/Sqrt[Pi (2 ({m}))!] * (1 - I #x#)^(-(({m}) + 1))"
      );
      formula(&template, x)
    }
  }
}

/// Meyer scaling/wavelet function at a numeric point via the inverse
/// Fourier integral of the piecewise-defined transform.
fn meyer_phi_psi_numeric(order: u32, t: f64, phi: bool) -> f64 {
  let pi = std::f64::consts::PI;
  let steps = 6000;
  if phi {
    // PhiHat: 1 on |w| <= 2pi/3, cos(pi/2 nu(3|w|/(2pi) - 1)) in the band.
    // phi(t) = (1/pi) [ Integral_0^{2pi/3} cos(w t) dw
    //                 + Integral_{2pi/3}^{4pi/3} PhiHat cos(w t) dw ]
    let flat = if t.abs() < 1e-12 {
      2.0 * pi / 3.0
    } else {
      (2.0 * pi / 3.0 * t).sin() / t
    };
    let a = 2.0 * pi / 3.0;
    let b = 4.0 * pi / 3.0;
    let dw = (b - a) / steps as f64;
    let mut acc = 0.0;
    for i in 0..=steps {
      let w = a + i as f64 * dw;
      let weight = if i == 0 || i == steps { 0.5 } else { 1.0 };
      let m = (pi / 2.0 * meyer_nu(order, 3.0 * w / (2.0 * pi) - 1.0)).cos();
      acc += weight * m * (w * t).cos();
    }
    (flat + acc * dw) / pi
  } else {
    // PsiHat(w) = E^{i w/2} sin(pi/2 nu(3|w|/(2pi)-1)) on 2pi/3..4pi/3
    //           = E^{i w/2} cos(pi/2 nu(3|w|/(4pi)-1)) on 4pi/3..8pi/3.
    // psi(t) = (1/pi) Re Integral_0^inf PsiHat(w) e^{i w t} dw
    //        = (1/pi) Integral band m(w) cos(w (t + 1/2)) dw.
    let tt = t + 0.5;
    let mut acc = 0.0;
    let (a1, b1) = (2.0 * pi / 3.0, 4.0 * pi / 3.0);
    let dw1 = (b1 - a1) / steps as f64;
    for i in 0..=steps {
      let w = a1 + i as f64 * dw1;
      let weight = if i == 0 || i == steps { 0.5 } else { 1.0 };
      let m = (pi / 2.0 * meyer_nu(order, 3.0 * w / (2.0 * pi) - 1.0)).sin();
      acc += weight * m * (w * tt).cos() * dw1;
    }
    let (a2, b2) = (4.0 * pi / 3.0, 8.0 * pi / 3.0);
    let dw2 = (b2 - a2) / steps as f64;
    for i in 0..=steps {
      let w = a2 + i as f64 * dw2;
      let weight = if i == 0 || i == steps { 0.5 } else { 1.0 };
      let m = (pi / 2.0 * meyer_nu(order, 3.0 * w / (4.0 * pi) - 1.0)).cos();
      acc += weight * m * (w * tt).cos() * dw2;
    }
    acc / pi
  }
}

thread_local! {
  /// Dyadic phi grids per lowpass filter, so plotting many points of one
  /// wavelet builds the grid once.
  static GRID_CACHE: std::cell::RefCell<
    std::collections::HashMap<Vec<(i64, u64)>, std::rc::Rc<Vec<f64>>>,
  > = std::cell::RefCell::new(std::collections::HashMap::new());
}

/// Evaluate phi (or psi) at a numeric point via the cascade algorithm on a
/// dyadic grid of spacing 2^-8 (the documented MaxRecursion default).
fn cascade_eval(
  filters: &super::filters::WaveletFilters,
  t: f64,
  phi: bool,
  dual: bool,
) -> f64 {
  let lo: Vec<(i64, f64)> = if dual {
    filters.dual_lo.clone()
  } else {
    filters.primal_lo.clone()
  };
  let hi: Vec<(i64, f64)> = if dual {
    super::filters::highpass_from(&filters.primal_lo)
  } else {
    super::filters::highpass_from(&filters.dual_lo)
  };
  let imin = lo.first().map_or(0, |p| p.0);
  let imax = lo.last().map_or(1, |p| p.0);
  let j = 8; // MaxRecursion
  let step = 1.0 / (1 << j) as f64;
  let len = ((imax - imin) as usize) << j;
  if len == 0 {
    return 0.0;
  }
  let key: Vec<(i64, u64)> =
    lo.iter().map(|&(i, c)| (i, c.to_bits())).collect();
  let phi_vals = GRID_CACHE.with(|cache| {
    cache
      .borrow_mut()
      .entry(key)
      .or_insert_with(|| std::rc::Rc::new(cascade_grid(&lo, imin, imax, j)))
      .clone()
  });
  fn grid_of(vals: &[f64], imin: i64, step: f64, x: f64) -> f64 {
    // Linear interpolation of the grid values at point x.
    let len = vals.len() - 1;
    let pos = (x - imin as f64) / step;
    if pos < 0.0 || pos > len as f64 {
      return 0.0;
    }
    let k = pos.floor() as usize;
    let frac = pos - k as f64;
    if k >= len {
      return vals[len];
    }
    vals[k] * (1.0 - frac) + vals[k + 1] * frac
  }
  if phi {
    return grid_of(&phi_vals, imin, step, t);
  }
  // psi(x) = 2 Sum_k g_k phi(2x - k)
  let mut acc = 0.0;
  for &(i, c) in &hi {
    acc += c * grid_of(&phi_vals, imin, step, 2.0 * t - i as f64);
  }
  2.0 * acc
}

/// Values of phi on the dyadic grid imin + k 2^-j (k = 0..=(imax-imin) 2^j).
/// The values at the integers are the eigenvalue-1 eigenvector of the
/// refinement matrix (normalized to sum 1); finer levels follow from the
/// two-scale relation. Unlike iterating the cascade from a box function,
/// this stays bounded for rough scaling functions whose cascade diverges.
fn cascade_grid(lo: &[(i64, f64)], imin: i64, imax: i64, j: u32) -> Vec<f64> {
  let n = (imax - imin + 1) as usize;
  let coef =
    |i: i64| -> f64 { lo.iter().find(|p| p.0 == i).map_or(0.0, |p| p.1) };
  // Rows: (M - I) phi = 0 for every integer node, plus the sum constraint;
  // solved in the least-squares sense through the normal equations.
  let mut rows: Vec<Vec<f64>> = Vec::with_capacity(n + 1);
  for k in 0..n {
    let mut row = vec![0.0; n];
    for (l, r) in row.iter_mut().enumerate() {
      *r = 2.0 * coef(2 * (imin + k as i64) - (imin + l as i64));
    }
    row[k] -= 1.0;
    rows.push(row);
  }
  rows.push(vec![1.0; n]);
  let mut ata = vec![vec![0.0; n + 1]; n];
  for (a, arow) in ata.iter_mut().enumerate() {
    for b in 0..n {
      arow[b] = rows.iter().map(|r| r[a] * r[b]).sum();
    }
    arow[n] = rows[n][a];
  }
  for col in 0..n {
    let piv = (col..n)
      .max_by(|&x, &y| ata[x][col].abs().total_cmp(&ata[y][col].abs()))
      .unwrap_or(col);
    ata.swap(col, piv);
    let d = ata[col][col];
    if d.abs() < 1e-14 {
      continue;
    }
    for r in 0..n {
      if r != col {
        let f = ata[r][col] / d;
        for c in col..=n {
          ata[r][c] -= f * ata[col][c];
        }
      }
    }
  }
  let mut cur: Vec<f64> = (0..n)
    .map(|k| {
      if ata[k][k].abs() < 1e-14 {
        0.0
      } else {
        ata[k][n] / ata[k][k]
      }
    })
    .collect();
  // Refine: level r holds phi at imin + k 2^-r.
  for r in 1..=j {
    let len = ((imax - imin) as usize) << r;
    let prev = cur;
    let at = |idx: i64| -> f64 {
      if idx < 0 || idx as usize >= prev.len() {
        0.0
      } else {
        prev[idx as usize]
      }
    };
    let mut next = vec![0.0; len + 1];
    for (k, nv) in next.iter_mut().enumerate() {
      // 2x - i lies on the coarser grid at index k + (imin - i) 2^(r-1).
      let acc: f64 = lo
        .iter()
        .map(|&(i, c)| c * at(k as i64 + ((imin - i) << (r - 1))))
        .sum();
      *nv = 2.0 * acc;
    }
    cur = next;
  }
  cur
}
