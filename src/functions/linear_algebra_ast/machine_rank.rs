//! `RowReduce`, `MatrixRank` and `NullSpace` of matrices of machine numbers,
//! where a rounding residue must not count as a pivot.

use super::jacobi_svd_with_tolerance;
use crate::functions::math_ast::{
  build_complex_float_expr_keep_real, contains_inexact_real,
  try_extract_complex_f64,
};
use crate::syntax::Expr;

type Complex = (f64, f64);
type Matrix = Vec<Vec<Complex>>;

const ZERO: Complex = (0.0, 0.0);
const ONE: Complex = (1.0, 0.0);

/// Singular values below this times the largest one count as zero.
const RANK_TOLERANCE: f64 = 100.0 * f64::EPSILON;

fn mul(a: Complex, b: Complex) -> Complex {
  (a.0 * b.0 - a.1 * b.1, a.0 * b.1 + a.1 * b.0)
}

fn sub(a: Complex, b: Complex) -> Complex {
  (a.0 - b.0, a.1 - b.1)
}

fn div(a: Complex, b: Complex) -> Complex {
  if b.1 == 0.0 {
    return (a.0 / b.0, a.1 / b.0);
  }
  let norm = b.0 * b.0 + b.1 * b.1;
  let (re, im) = mul(a, conj(b));
  (re / norm, im / norm)
}

fn conj(a: Complex) -> Complex {
  (a.0, -a.1)
}

fn abs(a: Complex) -> f64 {
  a.0.hypot(a.1)
}

fn norm(v: &[Complex]) -> f64 {
  v.iter().fold(0.0, |sum, x| abs(*x).hypot(sum))
}

/// A matrix of numbers of which at least one is a machine number.
pub(super) struct MachineMatrix {
  rows: Matrix,
  columns: usize,
  complex: bool,
}

impl MachineMatrix {
  /// `None` unless all entries are numbers, one of them is a machine number
  /// and none is an arbitrary-precision one.
  pub(super) fn new(matrix: &[Vec<Expr>]) -> Option<Self> {
    let entries = || matrix.iter().flatten();
    if !entries().any(contains_inexact_real) || entries().any(has_big_float) {
      return None;
    }
    let rows: Matrix = matrix
      .iter()
      .map(|row| row.iter().map(machine_number).collect())
      .collect::<Option<_>>()?;
    let columns = rows.first()?.len();
    if columns == 0 || rows.iter().any(|r| r.len() != columns) {
      return None;
    }
    let complex = entries()
      .any(|e| crate::functions::math_ast::try_eval_to_f64(e).is_none());
    Some(Self {
      rows,
      columns,
      complex,
    })
  }

  fn number(&self, x: Complex) -> Expr {
    if self.complex {
      build_complex_float_expr_keep_real(x.0, x.1)
    } else {
      Expr::Real(x.0)
    }
  }

  /// The number of singular values above `tolerance` times the largest.
  pub(super) fn rank(&self, tolerance: Option<f64>) -> Option<usize> {
    // A complex matrix `A + I B` has each singular value of `{{A, -B}, {B,
    // A}}` once where that has it twice.
    let real: Vec<Vec<f64>> = if self.complex {
      let block = |f: &dyn Fn(Complex) -> (f64, f64)| -> Vec<Vec<f64>> {
        self
          .rows
          .iter()
          .map(|row| {
            let (left, right): (Vec<f64>, Vec<f64>) =
              row.iter().map(|x| f(*x)).unzip();
            [left, right].concat()
          })
          .collect()
      };
      [block(&|x| (x.0, -x.1)), block(&|x| (x.1, x.0))].concat()
    } else {
      self
        .rows
        .iter()
        .map(|row| row.iter().map(|x| x.0).collect())
        .collect()
    };
    let (_, sigma, _) = jacobi_svd_with_tolerance(&real, 0.0)?;
    let values: Vec<f64> = sigma
      .iter()
      .enumerate()
      .filter_map(|(i, row)| row.get(i).copied())
      .collect();
    let largest = values.iter().copied().fold(0.0, f64::max);
    let bound = tolerance.unwrap_or(RANK_TOLERANCE) * largest;
    let rank = values.iter().filter(|v| **v > bound).count();
    Some(if self.complex { rank.div_ceil(2) } else { rank })
  }

  /// The reduced row echelon form, and whether a pivot is so small that its
  /// digits are doubtful.
  pub(super) fn row_reduce(&self, tolerance: Option<f64>) -> (Expr, bool) {
    let (m, n) = (self.rows.len(), self.columns);
    let mut a = self.rows.clone();
    let mut pivots: Vec<(usize, usize)> = Vec::new();
    let mut largest_pivot = 0.0_f64;
    for column in 0..n {
      let row = pivots.len();
      if row == m {
        break;
      }
      let best = (row..m).fold(row, |best, i| {
        if abs(a[i][column]) > abs(a[best][column]) {
          i
        } else {
          best
        }
      });
      let size = abs(a[best][column]);
      largest_pivot = largest_pivot.max(size);
      let bound =
        tolerance.unwrap_or(m.max(n) as f64 * f64::EPSILON * largest_pivot);
      if size <= bound {
        for line in &mut a[row..] {
          line[column] = ZERO;
        }
        continue;
      }
      a.swap(row, best);
      let (done, below) = a.split_at_mut(row + 1);
      let pivot_row = &done[row];
      for line in below {
        let factor = div(line[column], pivot_row[column]);
        eliminate(line, pivot_row, column, factor);
      }
      pivots.push((row, column));
    }
    let largest = a.iter().flatten().map(|x| abs(*x)).fold(0.0, f64::max);
    let doubtful = pivots
      .iter()
      .any(|&(i, j)| abs(a[i][j]) < 1e6 * f64::EPSILON * largest);
    for &(row, column) in &pivots {
      let pivot = a[row][column];
      for x in &mut a[row][column..] {
        *x = div(*x, pivot);
      }
    }
    for &(row, column) in pivots.iter().rev() {
      let (above, rest) = a.split_at_mut(row);
      for line in above {
        let factor = line[column];
        eliminate(line, &rest[0], column, factor);
      }
    }
    // What lies left of a pivot and the pivots themselves are exact.
    let rows = a
      .iter()
      .enumerate()
      .map(|(i, line)| {
        let pivot = pivots.get(i).map_or(n, |p| p.1);
        let entries = line.iter().enumerate().map(|(j, x)| {
          if j < pivot {
            Expr::Integer(0)
          } else if j == pivot {
            Expr::Integer(1)
          } else {
            self.number(*x)
          }
        });
        Expr::List(entries.collect())
      })
      .collect();
    (Expr::List(rows), doubtful)
  }

  /// An orthonormal basis of the null space.
  pub(super) fn null_space(&self, tolerance: Option<f64>) -> Option<Expr> {
    let (m, n) = (self.rows.len(), self.columns);
    let rank = self.rank(tolerance)?;
    let basis: Matrix = if rank == n {
      vec![]
    } else if rank == 0 {
      identity(n)
    } else if rank == m {
      // Full row rank: the right reflections leave the other columns of
      // their product free.
      let reflections = if n >= 11 * m / 6 {
        row_reflections(&self.rows, n)
      } else {
        bidiagonalize(self.rows.clone(), n).1
      };
      columns(&reflections, m..n)
    } else if rank + 1 == n && m >= n {
      let (b, p) = if m >= 11 * n / 6 && m > n {
        bidiagonalize(triangular_factor(self.rows.clone(), n), n)
      } else {
        bidiagonalize(self.rows.clone(), n)
      };
      match bidiagonal_null_vector(&b, &p, n) {
        Some(vector) => vec![vector],
        None => orthogonal_complement(&self.rows, n, rank),
      }
    } else {
      orthogonal_complement(&self.rows, n, rank)
    };
    Some(Expr::List(
      basis
        .into_iter()
        .map(|v| Expr::List(v.into_iter().map(|x| self.number(x)).collect()))
        .collect(),
    ))
  }
}

fn has_big_float(e: &Expr) -> bool {
  matches!(e, Expr::BigFloat(..))
    || crate::syntax::expr_children(e)
      .into_iter()
      .any(has_big_float)
}

fn machine_number(e: &Expr) -> Option<Complex> {
  if !crate::functions::predicate_ast::is_numeric_q(e) {
    return None;
  }
  let value = crate::functions::math_ast::try_eval_to_f64(e)
    .map(|x| (x, 0.0))
    .or_else(|| try_extract_complex_f64(e))?;
  (value.0.is_finite() && value.1.is_finite()).then_some(value)
}

/// `line - factor row` from `column` on, where it cancels.
fn eliminate(
  line: &mut [Complex],
  row: &[Complex],
  column: usize,
  factor: Complex,
) {
  if factor == ZERO {
    return;
  }
  for (x, p) in line.iter_mut().zip(row).skip(column + 1) {
    *x = sub(*x, mul(factor, *p));
  }
  line[column] = ZERO;
}

fn identity(n: usize) -> Matrix {
  (0..n)
    .map(|i| (0..n).map(|j| if i == j { ONE } else { ZERO }).collect())
    .collect()
}

fn columns(matrix: &Matrix, range: std::ops::Range<usize>) -> Matrix {
  range
    .map(|j| matrix.iter().map(|row| row[j]).collect())
    .collect()
}

/// The Householder reflection `H = 1 - tau v v'` with `v[0] == 1` for which
/// `H' x` is a real multiple of the first unit vector, as in LAPACK.
fn reflection(x: &[Complex]) -> (Vec<Complex>, Complex) {
  let alpha = x[0];
  if norm(&x[1..]) == 0.0 && alpha.1 == 0.0 {
    let mut v = vec![ZERO; x.len()];
    v[0] = ONE;
    return (v, ZERO);
  }
  let beta = -norm(x).copysign(alpha.0);
  let tau = ((beta - alpha.0) / beta, -alpha.1 / beta);
  let scale = sub(alpha, (beta, 0.0));
  let mut v: Vec<Complex> = x.iter().map(|x| div(*x, scale)).collect();
  v[0] = ONE;
  (v, tau)
}

/// `row (1 - tau v v')` for every row, acting on the columns from `start`.
fn reflect_columns(
  rows: &mut [Vec<Complex>],
  start: usize,
  (v, tau): &(Vec<Complex>, Complex),
) {
  for row in rows {
    let dot = row[start..].iter().zip(v).fold(ZERO, |sum, (x, v)| {
      let p = mul(*x, *v);
      (sum.0 + p.0, sum.1 + p.1)
    });
    let factor = mul(dot, *tau);
    for (x, v) in row[start..].iter_mut().zip(v) {
      *x = sub(*x, mul(factor, conj(*v)));
    }
  }
}

/// `(1 - tau v v')' rows`, acting on the columns from `start`.
fn reflect_rows(
  rows: &mut [Vec<Complex>],
  start: usize,
  (v, tau): &(Vec<Complex>, Complex),
) {
  for j in start..rows[0].len() {
    let dot = rows.iter().zip(v).fold(ZERO, |sum, (row, v)| {
      let p = mul(conj(*v), row[j]);
      (sum.0 + p.0, sum.1 + p.1)
    });
    let factor = mul(dot, conj(*tau));
    for (row, v) in rows.iter_mut().zip(v) {
      row[j] = sub(row[j], mul(factor, *v));
    }
  }
}

fn reflect_row_to_axis(a: &mut Matrix, p: &mut Matrix, i: usize, j: usize) {
  let row: Vec<Complex> = a[i][j..].iter().map(|x| conj(*x)).collect();
  let h = reflection(&row);
  reflect_columns(&mut a[i..], j, &h);
  reflect_columns(p, j, &h);
}

fn reflect_column_to_axis(a: &mut Matrix, i: usize, j: usize) {
  let column: Vec<Complex> = a[i..].iter().map(|row| row[j]).collect();
  let h = reflection(&column);
  reflect_rows(&mut a[i..], j, &h);
}

/// The product of the reflections that make the matrix lower triangular.
fn row_reflections(rows: &Matrix, n: usize) -> Matrix {
  let mut a = rows.clone();
  let mut p = identity(n);
  for i in 0..a.len() {
    reflect_row_to_axis(&mut a, &mut p, i, i);
  }
  p
}

/// The triangular factor of a QR decomposition.
fn triangular_factor(mut a: Matrix, n: usize) -> Matrix {
  for i in 0..n {
    reflect_column_to_axis(&mut a, i, i);
  }
  a.truncate(n);
  for (i, row) in a.iter_mut().enumerate() {
    row[..i].fill(ZERO);
  }
  a
}

/// Reflections on both sides that leave a bidiagonal matrix, upper if it has
/// at least as many rows as columns and lower otherwise, and the product of
/// those on the right.
fn bidiagonalize(mut a: Matrix, n: usize) -> (Matrix, Matrix) {
  let m = a.len();
  let mut p = identity(n);
  if m >= n {
    for i in 0..n {
      reflect_column_to_axis(&mut a, i, i);
      if i + 1 < n {
        reflect_row_to_axis(&mut a, &mut p, i, i + 1);
      }
    }
  } else {
    for i in 0..m {
      reflect_row_to_axis(&mut a, &mut p, i, i);
      if i + 1 < m {
        reflect_column_to_axis(&mut a, i + 1, i);
      }
    }
  }
  (a, p)
}

/// The unit null vector of `B P'` for an upper bidiagonal `B` whose last
/// diagonal element is the only one that vanishes; `None` for others.
fn bidiagonal_null_vector(
  b: &Matrix,
  p: &Matrix,
  n: usize,
) -> Option<Vec<Complex>> {
  let largest = (0..n).map(|i| abs(b[i][i])).fold(0.0, f64::max);
  let mut y = vec![ZERO; n];
  y[n - 1] = ONE;
  for i in (0..n - 1).rev() {
    if abs(b[i][i]) <= RANK_TOLERANCE * largest {
      return None;
    }
    let next = div(mul(b[i][i + 1], y[i + 1]), b[i][i]);
    y[i] = (-next.0, -next.1);
  }
  let length = norm(&y);
  Some(
    p.iter()
      .map(|row| {
        let sum = row.iter().zip(&y).fold(ZERO, |sum, (p, y)| {
          let x = mul(*p, *y);
          (sum.0 + x.0, sum.1 + x.1)
        });
        (sum.0 / length, sum.1 / length)
      })
      .collect(),
  )
}

/// An orthonormal basis of the vectors that the rows, which span a space of
/// dimension `rank`, all map to zero: reflections take the largest remaining
/// row at each step.
fn orthogonal_complement(rows: &Matrix, n: usize, rank: usize) -> Matrix {
  let mut a = rows.clone();
  let mut p = identity(n);
  for i in 0..rank {
    let largest = (i..a.len()).fold(i, |best, k| {
      if norm(&a[k][i..]) > norm(&a[best][i..]) {
        k
      } else {
        best
      }
    });
    a.swap(i, largest);
    reflect_row_to_axis(&mut a, &mut p, i, i);
  }
  columns(&p, rank..n)
}
