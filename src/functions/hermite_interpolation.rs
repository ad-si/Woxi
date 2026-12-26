//! `Interpolation[{{{x1}, f1, f1', …}, {{x2}, f2, …}, …}]`: interpolation of
//! values together with derivatives (Hermite data), stored as
//! `InterpolatingFunction[{{xmin, xmax}}, rows, order]` with the rows kept in
//! their `{{x}, f, f', …}` form.
//!
//! As in wolframscript, the piece used on `[x_i, x_{i+1}]` is the polynomial
//! that matches every value and derivative given at both ends. While that is
//! fewer than `order + 1` conditions, whole neighboring points join it, the
//! right-hand one first and then alternating sides. Plain values on four
//! points thus give the familiar centered cubic, and `f, f'` at each end give
//! the cubic Hermite piece whatever the `InterpolationOrder`.

use crate::InterpreterError;
use crate::evaluator::evaluate_function_call_ast;
use crate::functions::math_ast::numerical::{
  expr_to_bigfloat, nominal_bits, with_astro_consts,
};
use crate::functions::math_ast::{
  bigfloat_to_f64_approx, bigfloat_to_string, wl_fraction_digits,
};
use crate::functions::ode_ast::is_exact_number;
use crate::syntax::Expr;
use astro_float::{BigFloat, RoundingMode};

/// One data point: its coordinate and `f, f', f'', …` there.
#[derive(Clone)]
pub struct Row {
  x: Expr,
  values: Vec<Expr>,
}

/// The `{{x}, f, f', …}` rows of `data`, sorted by `x`; `None` unless every
/// row has that shape with a numeric coordinate and at least one value.
pub fn parse_rows(data: &[Expr]) -> Option<Vec<Row>> {
  let mut rows: Vec<(f64, Row)> = data
    .iter()
    .map(|item| {
      let Expr::List(parts) = item else {
        return None;
      };
      let (Expr::List(coord), values) = parts.split_first()? else {
        return None;
      };
      let [x] = coord.as_slice() else {
        return None;
      };
      if values.is_empty() {
        return None;
      }
      let xf = to_f64(x)?;
      Some((
        xf,
        Row {
          x: x.clone(),
          values: values.to_vec(),
        },
      ))
    })
    .collect::<Option<_>>()?;
  rows
    .sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
  Some(rows.into_iter().map(|(_, r)| r).collect())
}

/// Whether some row carries a derivative, i.e. the data needs this module
/// rather than plain value interpolation.
pub fn has_derivatives(rows: &[Row]) -> bool {
  rows.iter().any(|r| r.values.len() > 1)
}

pub fn rows_expr(rows: &[Row]) -> Expr {
  Expr::List(
    rows
      .iter()
      .map(|r| {
        let mut parts = vec![Expr::List(vec![r.x.clone()].into())];
        parts.extend(r.values.iter().cloned());
        Expr::List(parts.into())
      })
      .collect(),
  )
}

/// `InterpolatingFunction[{{xmin, xmax}}, rows, order]`.
pub fn build(rows: &[Row], order: usize) -> Expr {
  let domain = Expr::List(
    vec![Expr::List(
      vec![rows[0].x.clone(), rows[rows.len() - 1].x.clone()].into(),
    )]
    .into(),
  );
  Expr::FunctionCall {
    name: "InterpolatingFunction".into(),
    args: vec![domain, rows_expr(rows), Expr::Integer(order as i128)].into(),
  }
}

fn to_f64(e: &Expr) -> Option<f64> {
  crate::functions::math_ast::try_eval_to_f64(e)
}

/// The number type the polynomial is built in: machine reals,
/// arbitrary-precision numbers, or exact numbers through the evaluator.
trait Field: Clone {
  fn from_expr(e: &Expr) -> Option<Self>;
  fn int(n: i128) -> Self;
  fn add(&self, o: &Self) -> Self;
  fn sub(&self, o: &Self) -> Self;
  fn mul(&self, o: &Self) -> Self;
  fn div(&self, o: &Self) -> Self;
  fn same(&self, o: &Self) -> bool;
  fn into_expr(self) -> Expr;
}

impl Field for f64 {
  fn from_expr(e: &Expr) -> Option<Self> {
    to_f64(e)
  }
  fn int(n: i128) -> Self {
    n as f64
  }
  fn add(&self, o: &Self) -> Self {
    self + o
  }
  fn sub(&self, o: &Self) -> Self {
    self - o
  }
  fn mul(&self, o: &Self) -> Self {
    self * o
  }
  fn div(&self, o: &Self) -> Self {
    self / o
  }
  fn same(&self, o: &Self) -> bool {
    self == o
  }
  fn into_expr(self) -> Expr {
    Expr::Real(self)
  }
}

#[derive(Clone)]
struct Exact(Expr);

impl Exact {
  fn op(name: &str, a: &Expr, b: &Expr) -> Self {
    Exact(
      evaluate_function_call_ast(name, &[a.clone(), b.clone()])
        .unwrap_or(Expr::Identifier("Indeterminate".into())),
    )
  }
}

impl Field for Exact {
  fn from_expr(e: &Expr) -> Option<Self> {
    is_exact_number(e).then(|| Exact(e.clone()))
  }
  fn int(n: i128) -> Self {
    Exact(Expr::Integer(n))
  }
  fn add(&self, o: &Self) -> Self {
    Self::op("Plus", &self.0, &o.0)
  }
  fn sub(&self, o: &Self) -> Self {
    Self::op("Subtract", &self.0, &o.0)
  }
  fn mul(&self, o: &Self) -> Self {
    Self::op("Times", &self.0, &o.0)
  }
  fn div(&self, o: &Self) -> Self {
    Self::op("Divide", &self.0, &o.0)
  }
  fn same(&self, o: &Self) -> bool {
    matches!(
      evaluate_function_call_ast("SameQ", &[self.0.clone(), o.0.clone()]),
      Ok(Expr::Identifier(ref t)) if t == "True"
    )
  }
  fn into_expr(self) -> Expr {
    self.0
  }
}

/// An arbitrary-precision number. The bits of an operation are the most any
/// of its operands has.
#[derive(Clone)]
struct Big(BigFloat);

const RM: RoundingMode = RoundingMode::ToEven;

impl Big {
  fn bits(&self, o: &Self) -> usize {
    let own = |b: &BigFloat| b.mantissa_max_bit_len().unwrap_or(0);
    own(&self.0).max(own(&o.0)).max(128)
  }

  /// `e` read at `bits`.
  fn read(e: &Expr, bits: usize) -> Option<BigFloat> {
    with_astro_consts(|cc| expr_to_bigfloat(e, bits, RM, cc).ok())
      .ok()
      .flatten()
      .filter(|v| !v.is_nan() && !v.is_inf())
  }
}

impl Field for Big {
  fn from_expr(e: &Expr) -> Option<Self> {
    // The digits stored and as many again: the divided differences of
    // many derivatives cancel.
    let digits = match e {
      Expr::BigFloat(digits, _) => digits.len(),
      _ => 0,
    };
    Self::read(e, (7 * digits).max(128)).map(Self)
  }
  fn int(n: i128) -> Self {
    Self(BigFloat::from_i128(n, 128))
  }
  fn add(&self, o: &Self) -> Self {
    Self(self.0.add(&o.0, self.bits(o), RM))
  }
  fn sub(&self, o: &Self) -> Self {
    Self(self.0.sub(&o.0, self.bits(o), RM))
  }
  fn mul(&self, o: &Self) -> Self {
    Self(self.0.mul(&o.0, self.bits(o), RM))
  }
  fn div(&self, o: &Self) -> Self {
    Self(self.0.div(&o.0, self.bits(o), RM))
  }
  fn same(&self, o: &Self) -> bool {
    self.0 == o.0
  }
  fn into_expr(self) -> Expr {
    bigfloat_to_f64_approx(&self.0)
      .map_or(Expr::Identifier("Indeterminate".into()), Expr::Real)
  }
}

/// The lowest precision among the arbitrary-precision numbers of a piece;
/// `None` when it has none, or a machine number (or anything else that is
/// not a number) among them.
fn piece_precision(piece: &[Row]) -> Option<f64> {
  let mut lowest = f64::INFINITY;
  for e in piece.iter().flat_map(|r| r.values.iter().chain([&r.x])) {
    match e {
      Expr::BigFloat(_, p) => lowest = lowest.min(*p),
      e if is_exact_number(e) => {}
      _ => return None,
    }
  }
  (lowest.is_finite() && lowest > 0.0).then_some(lowest)
}

/// The value of an arbitrary-precision piece at `x`: a machine number at a
/// machine `x`, else one of the lower of the two precisions.
fn big_piece_value(
  piece: &[Row],
  precision: f64,
  x: &Expr,
  derivative: usize,
) -> Option<Expr> {
  let precision = match x {
    Expr::BigFloat(_, p) => precision.min(*p),
    _ => precision,
  };
  let bits = 2 * nominal_bits(precision.ceil() as usize);
  let at = Big(Big::read(x, bits)?);
  let value = piece_value(piece, &at, derivative)?;
  if matches!(x, Expr::Real(_)) {
    return Some(value.into_expr());
  }
  if value.0.is_zero() {
    return Some(Expr::Integer(0));
  }
  let digits = wl_fraction_digits(&value.0, precision);
  with_astro_consts(|cc| {
    bigfloat_to_string(&value.0, Some(digits), RM, cc).ok()
  })
  .ok()
  .flatten()
  .map(|s| Expr::BigFloat(s, precision))
}

/// The rows the piece around `x` is built from (see the module docs), given
/// how many values each row holds and the rows' coordinates.
fn stencil(
  value_counts: &[usize],
  xs: &[f64],
  x: f64,
  order: usize,
) -> std::ops::Range<usize> {
  let n = value_counts.len();
  if n == 1 {
    return 0..1;
  }
  // Interval [idx, idx + 1] containing x (the end ones outside the data).
  let idx = xs
    .windows(2)
    .position(|w| x <= w[1])
    .unwrap_or(n - 2)
    .min(n - 2);
  let (mut lo, mut hi) = (idx, idx + 1);
  let conds =
    |lo: usize, hi: usize| -> usize { value_counts[lo..=hi].iter().sum() };
  // A repeated abscissa (where an NDSolve solution has a kink, at a
  // switch of a `Piecewise` right-hand side) ends one piece and starts the
  // next: the stencil does not grow across it.
  let can_left = |lo: usize| lo > 0 && xs[lo - 1] != xs[lo];
  let can_right = |hi: usize| hi + 1 < n && xs[hi + 1] != xs[hi];
  let mut right_next = true;
  while conds(lo, hi) < order + 1 && (can_left(lo) || can_right(hi)) {
    if (right_next && can_right(hi)) || !can_left(lo) {
      hi += 1;
    } else {
      lo -= 1;
    }
    right_next = !right_next;
  }
  lo..hi + 1
}

/// `f^(derivative)(x)` of the piece through `rows`, by confluent divided
/// differences and a shift of the Newton form to Taylor form at `x`.
fn piece_value<F: Field>(rows: &[Row], x: &F, derivative: usize) -> Option<F> {
  let mut z: Vec<F> = Vec::new();
  // For each expanded node, the row it came from.
  let mut owner: Vec<usize> = Vec::new();
  for (k, r) in rows.iter().enumerate() {
    let xr = F::from_expr(&r.x)?;
    for _ in 0..r.values.len() {
      z.push(xr.clone());
      owner.push(k);
    }
  }
  let m = z.len();
  // factorial(j) as F
  let fact = |j: usize| {
    // 33! is the last factorial a machine integer holds.
    let head = F::int((1..=j.min(33) as i128).product::<i128>());
    (34..=j).fold(head, |f, k| f.mul(&F::int(k as i128)))
  };
  let mut table: Vec<Vec<F>> = Vec::with_capacity(m);
  for i in 0..m {
    table.push(vec![F::from_expr(&rows[owner[i]].values[0])?]);
  }
  for j in 1..m {
    for i in (j..m).rev() {
      let v = if owner[i] == owner[i - j] {
        let d = rows[owner[i]].values.get(j)?;
        F::from_expr(d)?.div(&fact(j))
      } else {
        table[i][j - 1]
          .sub(&table[i - 1][j - 1])
          .div(&z[i].sub(&z[i - j]))
      };
      table[i].push(v);
    }
  }
  let coeff = |k: usize| table[k][k].clone();
  // p = c[m-1]; p = p*(t - z_k) + c_k, kept as coefficients in (t - x).
  let mut p: Vec<F> = vec![coeff(m - 1)];
  for k in (0..m - 1).rev() {
    let shift = x.sub(&z[k]);
    let mut next = vec![F::int(0); p.len() + 1];
    for (j, c) in p.iter().enumerate() {
      next[j + 1] = next[j + 1].add(c);
      next[j] = next[j].add(&c.mul(&shift));
    }
    next[0] = next[0].add(&coeff(k));
    p = next;
  }
  Some(match p.get(derivative) {
    Some(c) => c.mul(&fact(derivative)),
    None => F::int(0),
  })
}

/// The value (or `derivative`-th derivative) at `x_expr`; `None` when `x`
/// is not a number.
pub fn evaluate(
  rows: &[Row],
  order: usize,
  derivative: usize,
  x_expr: &Expr,
) -> Result<Option<Expr>, InterpreterError> {
  let Some(x) = to_f64(x_expr) else {
    return Ok(None);
  };
  let xs: Vec<f64> = rows
    .iter()
    .map(|r| to_f64(&r.x).unwrap_or(f64::NAN))
    .collect();
  if crate::functions::ode_ast::outside_interpolation_domain(
    x,
    xs[0],
    xs[xs.len() - 1],
  ) {
    crate::functions::ode_ast::emit_dmval(std::slice::from_ref(x_expr));
  }
  let counts: Vec<usize> = rows.iter().map(|r| r.values.len()).collect();
  let piece = &rows[stencil(&counts, &xs, x, order)];
  let exact = is_exact_number(x_expr)
    && piece
      .iter()
      .all(|r| is_exact_number(&r.x) && r.values.iter().all(is_exact_number));
  if exact && let Some(xe) = Exact::from_expr(x_expr) {
    // A data point's own value (or stored derivative) comes back as given.
    if let Some(r) = piece
      .iter()
      .find(|r| Exact::from_expr(&r.x).is_some_and(|v| v.same(&xe)))
      && let Some(v) = r.values.get(derivative)
    {
      return Ok(Some(v.clone()));
    }
    if let Some(v) = piece_value(piece, &xe, derivative) {
      return Ok(Some(v.into_expr()));
    }
  }
  if let Some(precision) = piece_precision(piece)
    && let Some(v) = big_piece_value(piece, precision, x_expr, derivative)
  {
    return Ok(Some(v));
  }
  Ok(piece_value(piece, &x, derivative).map(Field::into_expr))
}

/// [`evaluate`] at a machine `x` inside the data, for rows already sorted
/// by a machine coordinate (as [`build`] and `NDSolve` store them): the
/// interval is found by bisection and only the rows around it are read, so
/// sampling a long `NDSolve` solution does not copy its whole table for
/// every point. `None` when the data does not have that form or `x` lies
/// outside it, leaving the general path to handle (and warn about) it.
pub fn evaluate_sorted_machine(
  data: &[Expr],
  order: usize,
  derivative: usize,
  x: f64,
) -> Option<f64> {
  let coord = |item: &Expr| -> Option<f64> {
    let Expr::List(parts) = item else {
      return None;
    };
    match parts.first()? {
      Expr::List(c) => match c.as_slice() {
        [Expr::Real(v)] => Some(*v),
        _ => None,
      },
      _ => None,
    }
  };
  let n = data.len();
  if n < 2 || !x.is_finite() {
    return None;
  }
  let (first, last) = (coord(&data[0])?, coord(&data[n - 1])?);
  if !(first..=last).contains(&x) {
    return None;
  }
  // The first interval [i, i + 1] with x <= x_{i+1}, as in `stencil`.
  let idx = data[1..]
    .partition_point(|item| coord(item).is_some_and(|c| c < x))
    .min(n - 2);
  // Each row adds at least one condition, so the stencil never reaches
  // further than `order + 1` rows to either side.
  let lo = idx.saturating_sub(order + 1);
  let hi = (idx + order + 3).min(n);
  let window = &data[lo..hi];
  let xs: Vec<f64> = window.iter().map(coord).collect::<Option<_>>()?;
  if xs.windows(2).any(|w| w[0] > w[1]) {
    return None;
  }
  let counts: Vec<usize> = window
    .iter()
    .map(|item| match item {
      Expr::List(parts) if parts.len() >= 2 => Some(parts.len() - 1),
      _ => None,
    })
    .collect::<Option<_>>()?;
  // Only the rows the piece is built from are read.
  let piece = parse_rows(&window[stencil(&counts, &xs, x, order)])?;
  piece_value(&piece, &x, derivative)
}

/// `"Domain"`, `"Grid"`, `"ValuesOnGrid"`, `"Coordinates"` and
/// `"InterpolationOrder"`.
pub fn property(rows: &[Row], order: usize, prop: &str) -> Option<Expr> {
  let xs = || rows.iter().map(|r| r.x.clone());
  Some(match prop {
    "Domain" => Expr::List(
      vec![Expr::List(
        vec![rows[0].x.clone(), rows[rows.len() - 1].x.clone()].into(),
      )]
      .into(),
    ),
    "Grid" => Expr::List(xs().map(|x| Expr::List(vec![x].into())).collect()),
    "Coordinates" => Expr::List(vec![Expr::List(xs().collect())].into()),
    "ValuesOnGrid" => {
      Expr::List(rows.iter().map(|r| r.values[0].clone()).collect())
    }
    "InterpolationOrder" => {
      Expr::List(vec![Expr::Integer(order as i128)].into())
    }
    _ => return None,
  })
}
