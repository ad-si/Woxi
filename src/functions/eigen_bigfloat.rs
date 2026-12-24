//! Eigensystems of real symmetric arbitrary-precision matrices.
//!
//! The machine eigensystem fixes the order, the signs and the basis of every
//! degenerate eigenspace, exactly as for a machine matrix. Its vectors are
//! then made orthonormal at the working precision, the matrix is expressed
//! in that basis (where it is diagonal up to machine rounding) and cyclic
//! Jacobi rotations remove what is left off the diagonal. The rotations
//! converge quadratically from there, so a sweep or two gives every digit.
//! Inside a degenerate eigenspace the rotations may turn the basis freely;
//! the machine vectors projected onto the refined eigenspace restore it.

use crate::functions::math_ast::numerical::{
  bigfloat_from_f64, expr_to_bigfloat, with_astro_consts,
};
use crate::functions::math_ast::{
  bigfloat_to_f64_approx, bigfloat_to_string, try_eval_to_f64,
  wl_fraction_digits,
};
use crate::syntax::Expr;
use astro_float::{BigFloat, RoundingMode};

const RM: RoundingMode = RoundingMode::ToEven;

/// Eigenvalues and eigenvectors (as rows) of a real symmetric matrix whose
/// inexact entries are all arbitrary-precision numbers, each number marked
/// with the lowest precision among the entries. `None` for any other matrix
/// (a machine number among the entries, a symbolic or complex entry, an
/// asymmetric matrix, or no arbitrary-precision entry at all).
pub(crate) fn symmetric_bigfloat_eigensystem(
  matrix: &[Vec<Expr>],
) -> Option<(Vec<Expr>, Vec<Expr>)> {
  let n = matrix.len();
  if n < 2 || matrix.iter().any(|row| row.len() != n) {
    return None;
  }
  let mut precision = f64::INFINITY;
  for e in matrix.iter().flatten() {
    match e {
      Expr::BigFloat(_, p) => precision = precision.min(*p),
      Expr::Integer(_) | Expr::BigInteger(_) => {}
      Expr::FunctionCall { name, .. } if name == "Rational" => {}
      _ => return None,
    }
  }
  if !precision.is_finite() || precision <= 0.0 {
    return None;
  }
  let bits = (precision * std::f64::consts::LOG2_10).ceil() as usize + 160;

  let a: Vec<Vec<BigFloat>> = with_astro_consts(|cc| {
    matrix
      .iter()
      .map(|row| {
        row
          .iter()
          .map(|e| expr_to_bigfloat(e, bits, RM, cc).ok())
          .collect::<Option<Vec<_>>>()
      })
      .collect::<Option<Vec<_>>>()
  })
  .ok()??;
  for i in 0..n {
    for j in 0..i {
      if a[i][j] != a[j][i] {
        return None;
      }
    }
  }

  // The machine eigensystem: order, signs and degenerate bases.
  let machine = Expr::List(
    matrix
      .iter()
      .map(|row| {
        row
          .iter()
          .map(|e| try_eval_to_f64(e).map(Expr::Real))
          .collect::<Option<Vec<_>>>()
          .map(|r| Expr::List(r.into()))
      })
      .collect::<Option<Vec<_>>>()?
      .into(),
  );
  let values =
    super::linear_algebra_ast::eigenvalues_ast(std::slice::from_ref(&machine))
      .ok()?;
  let vectors = super::linear_algebra_ast::eigenvectors_ast(&[machine]).ok()?;
  let reals = |e: &Expr| -> Option<Vec<f64>> {
    let Expr::List(items) = e else { return None };
    items
      .iter()
      .map(|x| match x {
        Expr::Real(v) => Some(*v),
        Expr::Integer(v) => Some(*v as f64),
        _ => None,
      })
      .collect()
  };
  let machine_values = reals(&values)?;
  let Expr::List(vector_rows) = &vectors else {
    return None;
  };
  let machine_vectors: Vec<Vec<f64>> =
    vector_rows.iter().map(reals).collect::<Option<_>>()?;
  if machine_values.len() != n
    || machine_vectors.len() != n
    || machine_vectors.iter().any(|v| v.len() != n)
  {
    return None;
  }

  let zero = || BigFloat::from_i32(0, bits);
  let dot = |x: &[BigFloat], y: &[BigFloat]| {
    x.iter()
      .zip(y)
      .fold(zero(), |s, (p, q)| s.add(&p.mul(q, bits, RM), bits, RM))
  };
  let orthonormalize = |vs: &mut Vec<Vec<BigFloat>>| -> Option<()> {
    // Modified Gram–Schmidt, twice for machine-rounded input.
    for _ in 0..2 {
      for k in 0..vs.len() {
        for j in 0..k {
          let c = dot(&vs[k], &vs[j]);
          let (head, tail) = vs.split_at_mut(k);
          for (x, y) in tail[0].iter_mut().zip(&head[j]) {
            *x = x.sub(&c.mul(y, bits, RM), bits, RM);
          }
        }
        let norm = dot(&vs[k], &vs[k]).sqrt(bits, RM);
        if norm.is_zero() {
          return None;
        }
        for x in &mut vs[k] {
          *x = x.div(&norm, bits, RM);
        }
      }
    }
    Some(())
  };

  let mut v: Vec<Vec<BigFloat>> = machine_vectors
    .iter()
    .map(|r| r.iter().map(|&x| bigfloat_from_f64(x, bits)).collect())
    .collect();
  orthonormalize(&mut v)?;
  let reference = v.clone();

  // B = V A Vᵀ, nearly diagonal.
  let av: Vec<Vec<BigFloat>> = v
    .iter()
    .map(|row| (0..n).map(|i| dot(&a[i], row)).collect())
    .collect();
  let mut b: Vec<Vec<BigFloat>> = (0..n)
    .map(|i| (0..n).map(|j| dot(&v[i], &av[j])).collect())
    .collect();

  // Cyclic Jacobi on B, rotating the rows of V along.
  let scale = machine_values.iter().fold(0.0f64, |m, x| m.max(x.abs()));
  let limit = scale.max(f64::MIN_POSITIVE) * 2f64.powi(-(bits as i32 - 16));
  let tiny = BigFloat::from_f64(limit, bits);
  let one = BigFloat::from_i32(1, bits);
  let two = BigFloat::from_i32(2, bits);
  for _sweep in 0..50 {
    let mut rotated = false;
    for p in 0..n {
      for q in p + 1..n {
        if b[p][q].abs() <= tiny {
          continue;
        }
        rotated = true;
        // tan of the angle that zeroes b[p][q]: the smaller root of
        // t² + 2θt − 1 = 0, θ = (b_qq − b_pp)/(2 b_pq).
        let theta = b[q][q].sub(&b[p][p], bits, RM).div(
          &two.mul(&b[p][q], bits, RM),
          bits,
          RM,
        );
        let root = theta
          .mul(&theta, bits, RM)
          .add(&one, bits, RM)
          .sqrt(bits, RM);
        let mut t = one.div(&theta.abs().add(&root, bits, RM), bits, RM);
        if theta.is_negative() {
          t = t.neg();
        }
        let c = one.div(
          &t.mul(&t, bits, RM).add(&one, bits, RM).sqrt(bits, RM),
          bits,
          RM,
        );
        let s = t.mul(&c, bits, RM);
        let rot = |x: &BigFloat, y: &BigFloat| {
          (
            c.mul(x, bits, RM).sub(&s.mul(y, bits, RM), bits, RM),
            s.mul(x, bits, RM).add(&c.mul(y, bits, RM), bits, RM),
          )
        };
        for k in 0..n {
          let (x, y) = rot(&b[k][p], &b[k][q]);
          b[k][p] = x;
          b[k][q] = y;
        }
        for k in 0..n {
          let (x, y) = rot(&b[p][k], &b[q][k]);
          b[p][k] = x;
          b[q][k] = y;
        }
        for k in 0..n {
          let (x, y) = rot(&v[p][k], &v[q][k]);
          v[p][k] = x;
          v[q][k] = y;
        }
      }
    }
    if !rotated {
      break;
    }
  }
  let mut eigenvalues: Vec<BigFloat> =
    (0..n).map(|i| b[i][i].clone()).collect();

  // Degenerate eigenspaces (by the machine values) get the machine basis
  // back; every other vector the machine vector's sign.
  let close = |x: f64, y: f64| (x - y).abs() <= 1e-9 * scale.max(1e-300);
  let mut k = 0;
  while k < n {
    let mut end = k + 1;
    while end < n && close(machine_values[k], machine_values[end]) {
      end += 1;
    }
    if end - k > 1 {
      let space: Vec<Vec<BigFloat>> = v[k..end].to_vec();
      let mut projected: Vec<Vec<BigFloat>> = reference[k..end]
        .iter()
        .map(|r| {
          let mut p = vec![zero(); n];
          for u in &space {
            let c = dot(r, u);
            for (x, y) in p.iter_mut().zip(u) {
              *x = x.add(&c.mul(y, bits, RM), bits, RM);
            }
          }
          p
        })
        .collect();
      orthonormalize(&mut projected)?;
      // The eigenvalue of the space is the mean of its refined values.
      let count = BigFloat::from_u64((end - k) as u64, bits);
      let mean = eigenvalues[k..end]
        .iter()
        .fold(zero(), |s, x| s.add(x, bits, RM))
        .div(&count, bits, RM);
      for (i, p) in projected.into_iter().enumerate() {
        v[k + i] = p;
        eigenvalues[k + i] = mean.clone();
      }
    } else if dot(&v[k], &reference[k]).is_negative() {
      for x in &mut v[k] {
        *x = x.neg();
      }
    }
    k = end;
  }

  // Numbers below the precision of the result are zeros of that accuracy.
  let to_expr = |x: &BigFloat, magnitude: f64| -> Option<Expr> {
    let accuracy = precision - magnitude.max(f64::MIN_POSITIVE).log10();
    let value = bigfloat_to_f64_approx(x)?;
    if value.abs() < 10f64.powf(-accuracy) {
      return Some(Expr::BigFloat("0".into(), accuracy));
    }
    let digits = wl_fraction_digits(x, precision);
    let s = with_astro_consts(|cc| bigfloat_to_string(x, Some(digits), RM, cc))
      .ok()?
      .ok()?;
    Some(Expr::BigFloat(s, precision))
  };
  let values = eigenvalues
    .iter()
    .map(|x| to_expr(x, scale))
    .collect::<Option<Vec<_>>>()?;
  let vectors = v
    .iter()
    .map(|row| {
      row
        .iter()
        .map(|x| to_expr(x, 1.0))
        .collect::<Option<Vec<_>>>()
        .map(|r| Expr::List(r.into()))
    })
    .collect::<Option<Vec<_>>>()?;
  Some((values, vectors))
}
