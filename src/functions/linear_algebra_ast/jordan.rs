//! Jordan forms of exact matrices of any size, and the matrix functions
//! they give: `f(A) == s . f(J) . s^-1`.

use super::*;
use crate::functions::dsolve_tools::{ev, is_zero};

/// `A == s . J . s^-1`: the columns of `s`, and the eigenvalue and size of
/// each block of `J`.
pub(super) struct JordanForm {
  pub columns: Vec<Vec<Expr>>,
  pub blocks: Vec<(Expr, usize)>,
}

fn columns_matrix(columns: &[Vec<Expr>]) -> Expr {
  let n = columns.len();
  matrix_to_expr(
    (0..n)
      .map(|i| columns.iter().map(|c| c[i].clone()).collect())
      .collect(),
  )
}

impl JordanForm {
  /// `{s, J}`.
  pub(super) fn into_expr(self) -> Expr {
    let n = self.columns.len();
    let s = columns_matrix(&self.columns);
    Expr::List(vec![s, build_jordan_matrix(&self.blocks, n)].into())
  }
}

fn list_items(e: &Expr) -> Option<Vec<Expr>> {
  match e {
    Expr::List(items) => Some(items.to_vec()),
    _ => None,
  }
}

/// The eigenvalues with their multiplicities, in `Eigenvalues` order.
fn distinct_eigenvalues(matrix: &[Vec<Expr>]) -> Option<Vec<(Expr, usize)>> {
  let values =
    list_items(&eigenvalues_ast(&[matrix_to_expr(matrix.to_vec())]).ok()?)?;
  if values.len() != matrix.len()
    || values.iter().any(|v| expr_contains_head(v, "Root"))
  {
    return None;
  }
  let mut distinct: Vec<(Expr, usize)> = Vec::new();
  for v in values {
    match distinct
      .iter_mut()
      .find(|(d, _)| crate::evaluator::expr_equal(d, &v))
    {
      Some(entry) => entry.1 += 1,
      None => distinct.push((v, 1)),
    }
  }
  Some(distinct)
}

/// Ascending by real, then imaginary part; symbolic values in canonical
/// order.
fn sort_eigenvalues(distinct: &mut Vec<(Expr, usize)>) -> Option<()> {
  let keys: Option<Vec<(f64, f64)>> =
    distinct.iter().map(|(e, _)| numeric_re_im(e)).collect();
  if let Some(keys) = keys {
    let mut keyed: Vec<_> = keys.into_iter().zip(distinct.drain(..)).collect();
    keyed.sort_by(|a, b| a.0.0.total_cmp(&b.0.0).then(a.0.1.total_cmp(&b.0.1)));
    distinct.extend(keyed.into_iter().map(|(_, entry)| entry));
    return Some(());
  }
  let sorted = list_items(&ev(
    "Sort",
    vec![Expr::List(
      distinct
        .iter()
        .map(|(e, _)| e.clone())
        .collect::<Vec<_>>()
        .into(),
    )],
  ))?;
  *distinct = sorted
    .into_iter()
    .map(|e| {
      let m = distinct
        .iter()
        .find(|(d, _)| crate::evaluator::expr_equal(d, &e))?
        .1;
      Some((e, m))
    })
    .collect::<Option<_>>()?;
  Some(())
}

fn apply(m: &Expr, v: &[Expr]) -> Option<Vec<Expr>> {
  list_items(&ev(
    "Together",
    vec![ev("Dot", vec![m.clone(), Expr::List(v.to_vec().into())])],
  ))
}

/// The chains of one eigenvalue: `v` in the null space of `shifted`, then
/// solutions `w` of `shifted . w == v`, with the free unknowns zero.
fn chains(shifted: &Expr, multiplicity: usize) -> Option<Vec<Vec<Vec<Expr>>>> {
  let null = list_items(&ev("NullSpace", vec![shifted.clone()]))?;
  let mut out = Vec::new();
  let mut total = 0;
  for v in &null {
    let mut chain = vec![list_items(v)?];
    while total + chain.len() < multiplicity {
      let last = Expr::List(chain.last()?.clone().into());
      let next =
        crate::quietly(|| ev("LinearSolve", vec![shifted.clone(), last]));
      match list_items(&next) {
        Some(w) => chain.push(w),
        None => break,
      }
    }
    total += chain.len();
    out.push(chain);
  }
  if total == multiplicity {
    return Some(out);
  }
  chains_from_the_top(shifted, multiplicity, &null)
}

/// Chains whose first vectors only combinations of the null space reach:
/// each starts from a unit vector that `shifted` maps to zero last.
fn chains_from_the_top(
  shifted: &Expr,
  multiplicity: usize,
  null: &[Expr],
) -> Option<Vec<Vec<Vec<Expr>>>> {
  let independent = |bottoms: &[Vec<Expr>]| {
    let rows = Expr::List(
      bottoms
        .iter()
        .map(|v| Expr::List(v.clone().into()))
        .collect::<Vec<_>>()
        .into(),
    );
    matches!(ev("MatrixRank", vec![rows]),
      Expr::Integer(r) if r as usize == bottoms.len())
  };
  // Vectors spanning the generalized eigenspace, with their chains.
  let mut power = shifted.clone();
  for _ in 1..multiplicity {
    power = ev("Together", vec![ev("Dot", vec![power, shifted.clone()])]);
  }
  let mut candidates: Vec<Vec<Vec<Expr>>> = Vec::new();
  for top in list_items(&ev("NullSpace", vec![power]))? {
    let mut chain = vec![list_items(&top)?];
    loop {
      let next = apply(shifted, chain.last()?)?;
      if next.iter().all(is_zero) {
        break;
      }
      if chain.len() == multiplicity {
        return None;
      }
      chain.push(next);
    }
    chain.reverse();
    candidates.push(chain);
  }
  for v in null {
    candidates.push(vec![list_items(v)?]);
  }
  candidates.sort_by_key(|chain| std::cmp::Reverse(chain.len()));
  let mut chosen: Vec<Vec<Vec<Expr>>> = Vec::new();
  let mut bottoms: Vec<Vec<Expr>> = Vec::new();
  for chain in candidates {
    bottoms.push(chain[0].clone());
    if independent(&bottoms) {
      chosen.push(chain);
    } else {
      bottoms.pop();
    }
  }
  chosen.reverse();
  (chosen.iter().map(Vec::len).sum::<usize>() == multiplicity).then_some(chosen)
}

/// The Jordan form of an exact square matrix whose eigenvalues are explicit.
/// A diagonalizable matrix keeps the order and the vectors of
/// `Eigensystem`; the eigenvalues of a defective one ascend.
pub(super) fn jordan_form(matrix: &[Vec<Expr>]) -> Option<JordanForm> {
  let n = matrix.len();
  let inexact = matrix
    .iter()
    .flatten()
    .any(crate::functions::math_ast::contains_inexact_real);
  let mut distinct = distinct_eigenvalues(matrix)?;
  let whole = matrix_to_expr(matrix.to_vec());
  let vectors =
    list_items(&eigenvectors_ast(std::slice::from_ref(&whole)).ok()?)
      .and_then(|vs| vs.iter().map(list_items).collect::<Option<Vec<_>>>());
  if let Some(vectors) = vectors
    && vectors.len() == n
    && vectors.iter().all(|v| !v.iter().all(is_zero))
    // Clusters of machine eigenvalues are not told apart.
    && (!inexact || distinct.len() == n)
  {
    let values = list_items(&eigenvalues_ast(&[whole]).ok()?)?;
    return Some(JordanForm {
      columns: vectors,
      blocks: values.into_iter().map(|v| (v, 1)).collect(),
    });
  }
  if inexact {
    return None;
  }
  sort_eigenvalues(&mut distinct)?;
  let mut form = JordanForm {
    columns: Vec::with_capacity(n),
    blocks: Vec::new(),
  };
  for (value, multiplicity) in distinct {
    let shifted = subtract_scalar_from_diagonal(matrix, &value)?;
    let shifted = ev("Together", vec![matrix_to_expr(shifted)]);
    for chain in chains(&shifted, multiplicity)? {
      form.blocks.push((value.clone(), chain.len()));
      form.columns.extend(chain);
    }
  }
  (form.columns.len() == n).then_some(form)
}

fn is_triangular(matrix: &[Vec<Expr>]) -> bool {
  let zero_where = |test: &dyn Fn(usize, usize) -> bool| {
    matrix.iter().enumerate().all(|(i, row)| {
      row
        .iter()
        .enumerate()
        .all(|(j, e)| !test(i, j) || is_zero_expr(e))
    })
  };
  zero_where(&|i, j| i > j) || zero_where(&|i, j| i < j)
}

/// `f(A)`, where `term(l, k)` is the `k`-th derivative of `f` at `l` over
/// `k!`. Every entry is a sum over the eigenvalues; an exponential has it
/// combined for a triangular matrix, factored for a defective symbolic one
/// and in circular functions for symbolic multiples of complex eigenvalues.
pub(super) fn jordan_matrix_function(
  matrix: &[Vec<Expr>],
  exponential: bool,
  term: &dyn Fn(&Expr, usize) -> Option<Expr>,
) -> Option<Expr> {
  let n = matrix.len();
  let form = jordan_form(matrix)?;
  let inverse =
    crate::quietly(|| ev("Inverse", vec![columns_matrix(&form.columns)]));
  let inverse: Vec<Vec<Expr>> = list_items(&inverse)?
    .iter()
    .map(list_items)
    .collect::<Option<_>>()?;
  let symbolic = !matrix
    .iter()
    .flatten()
    .all(crate::functions::predicate_ast::is_numeric_q);
  let numeric_rational =
    |e: &Expr| crate::functions::math_ast::expr_to_rational(e).is_some();
  let tidy = |e: Expr| {
    let e = ev("Plus", vec![e]);
    if numeric_rational(&e) {
      e
    } else {
      ev("Simplify", vec![e])
    }
  };
  // Each eigenvalue's coefficients of f, f', …
  let mut groups: Vec<(Expr, Vec<(usize, usize)>)> = Vec::new();
  let mut position = 0;
  for (value, size) in &form.blocks {
    match groups
      .iter_mut()
      .find(|(v, _)| crate::evaluator::expr_equal(v, value))
    {
      Some(group) => group.1.push((position, *size)),
      None => groups.push((value.clone(), vec![(position, *size)])),
    }
    position += size;
  }
  // Conjugate exponentials with numeric weights combine to circular
  // functions: `{{0, w}, {-w, 0}}`, but not `{{0, 1}, {-w^2, 0}}`.
  let circular = exponential
    && symbolic
    && form
      .columns
      .iter()
      .flatten()
      .all(crate::functions::predicate_ast::is_numeric_q)
    && form.blocks.iter().all(|(_, size)| *size == 1)
    && groups
      .iter()
      .any(|(value, _)| mentions_imaginary_unit(value));
  let mut rows = vec![vec![Vec::new(); n]; n];
  // With circular functions, the entries a single eigenvalue reaches keep
  // its plain exponential: `E^(I t)`, not `Cos[t] + I Sin[t]`.
  let mut plain = vec![vec![Vec::new(); n]; n];
  let mut reached = vec![vec![0usize; n]; n];
  for (value, blocks) in &groups {
    let plain_factor = if circular {
      Some(term(value, 0)?)
    } else {
      None
    };
    let deepest = blocks.iter().map(|(_, size)| *size).max()?;
    // A defective eigenvalue of a symbolic matrix keeps its exponential
    // outside: `E^(2 t) (1 + t)`.
    let outside = exponential && symbolic && deepest > 1;
    let mut inside = vec![vec![Vec::new(); n]; n];
    for k in 0..deepest {
      let factor = if outside {
        ev(
          "Divide",
          vec![
            Expr::Integer(1),
            ev("Factorial", vec![Expr::Integer(k as i128)]),
          ],
        )
      } else if circular {
        circular_exponential(value)
      } else {
        term(value, k)?
      };
      if is_nonfinite(&factor) {
        return None;
      }
      for (r, row) in rows.iter_mut().enumerate() {
        for (c, cell) in row.iter_mut().enumerate() {
          let parts: Vec<Expr> = blocks
            .iter()
            .flat_map(|(at, size)| {
              (0..size.saturating_sub(k)).map(move |i| (at + i, at + i + k))
            })
            .map(|(p, q)| {
              times(vec![form.columns[p][r].clone(), inverse[q][c].clone()])
            })
            .collect();
          let coefficient = tidy(plus(parts));
          if !is_zero_expr(&coefficient) {
            if let Some(plain_factor) = &plain_factor {
              plain[r][c]
                .push(times(vec![coefficient.clone(), plain_factor.clone()]));
              reached[r][c] += 1;
            }
            let part = times(vec![coefficient, factor.clone()]);
            if outside {
              inside[r][c].push(part);
            } else {
              cell.push(part);
            }
          }
        }
      }
    }
    if outside {
      let exponential = term(value, 0)?;
      for (row, parts) in rows.iter_mut().zip(inside) {
        for (cell, parts) in row.iter_mut().zip(parts) {
          if !parts.is_empty() {
            cell.push(times(vec![plus(parts), exponential.clone()]));
          }
        }
      }
    }
  }
  let combined = exponential && is_triangular(matrix);
  let rows = rows
    .into_iter()
    .zip(plain.into_iter().zip(reached))
    .map(|(row, (plain_row, reached_row))| {
      row
        .into_iter()
        .zip(plain_row.into_iter().zip(reached_row))
        .map(|(terms, (plain_terms, reached))| {
          if terms.is_empty() {
            return Expr::Integer(0);
          }
          if reached == 1 {
            return ev("Plus", plain_terms);
          }
          let entry = ev("Plus", terms);
          if combined && symbolic {
            ev("Factor", vec![entry])
          } else if combined {
            ev("Together", vec![entry])
          } else if circular {
            ev("Expand", vec![entry])
          } else {
            entry
          }
        })
        .collect()
    })
    .collect();
  Some(matrix_to_expr(rows))
}

/// `E^(a + b I)` as `E^a (Cos[b] + I Sin[b])`.
fn circular_exponential(value: &Expr) -> Expr {
  let part = |head: &str| ev("ComplexExpand", vec![call1(head, value.clone())]);
  let (real, angle) = (part("Re"), part("Im"));
  let i = call("Complex", vec![Expr::Integer(0), Expr::Integer(1)]);
  times(vec![
    call1("Exp", real),
    plus(vec![
      call1("Cos", angle.clone()),
      times(vec![i, call1("Sin", angle)]),
    ]),
  ])
}

fn is_nonfinite(e: &Expr) -> bool {
  crate::functions::calculus_ast::is_nonfinite_result(e)
}

/// `f^(k)(l)/k!` for the function `head`, a name or a pure function.
pub(super) fn taylor_term(f: &Expr, l: &Expr, k: usize) -> Option<Expr> {
  if matches!(f, Expr::Identifier(name) if name == "Exp") || k == 0 {
    let value =
      crate::evaluator::function_application::apply_function_to_arg(f, l)
        .ok()?;
    let factorial = ev("Factorial", vec![Expr::Integer(k as i128)]);
    return Some(ev("Divide", vec![value, factorial]));
  }
  let z = "System`Private`z";
  let body = crate::evaluator::function_application::apply_function_to_arg(
    f,
    &id_expr(z),
  )
  .ok()?;
  let mut derivative = body;
  for _ in 0..k {
    derivative = ev("D", vec![derivative, id_expr(z)]);
  }
  let value = crate::syntax::substitute_variable(&derivative, z, l);
  let factorial = ev("Factorial", vec![Expr::Integer(k as i128)]);
  Some(ev("Divide", vec![value, factorial]))
}
