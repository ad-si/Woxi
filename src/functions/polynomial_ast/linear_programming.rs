//! LinearProgramming[c, m, b] / LinearProgramming[c, m, b, l] — exact linear
//! program solver.
//!
//! Minimizes `c · x` subject to the constraints encoded by `m` and `b` and
//! (by default) `x >= 0`. Each constraint row `m[[i]] · x` is compared to
//! `b[[i]]`; when `b[[i]]` is a bare number the relation is `>=`, and when it
//! is a pair `{value, sign}` the sign selects `>=` (1), `==` (0) or `<=` (-1).
//!
//! `l` replaces the default `x >= 0` bounds: a scalar lower bound for every
//! variable, a vector of lower bounds, or a matrix of `{lower, upper}` pairs
//! whose entries may be `Infinity` or `-Infinity`. A finite lower bound is
//! removed by substituting `x = lower + y` with `y >= 0`, a variable with no
//! lower bound is split into the difference of two non-negative ones, and a
//! finite upper bound becomes one more `<=` constraint — so the simplex below
//! only ever sees non-negative variables.
//!
//! `LinearProgramming[c, m, b, l, dom]` restricts variables to `Integers`
//! (`dom` is `Reals`, `Integers` or a per-variable list of them). The integer
//! variables are found by best-first branch and bound over the same exact
//! simplex: a node branches on its first fractional integer variable, both
//! children are solved straight away (the `<=` side first), and an integral
//! child only replaces the incumbent when it is strictly better.
//!
//! The solver is an exact two-phase simplex over `BigInt` rationals. It uses
//! Dantzig's entering rule — which reproduces the vertex wolframscript reports
//! when a problem has multiple optima — and falls back to Bland's rule after a
//! generous iteration budget so it can never cycle on degenerate problems.

#[allow(unused_imports)]
use super::*;
use num_traits::{One, Signed, Zero};

/// An exact rational number with a `BigInt` numerator/denominator, kept in
/// lowest terms with a positive denominator.
#[derive(Clone, PartialEq, Eq)]
struct Rat {
  num: BigInt,
  den: BigInt,
}

impl Rat {
  fn new(num: BigInt, den: BigInt) -> Self {
    let mut r = Self { num, den };
    r.reduce();
    r
  }
  fn from_int(n: BigInt) -> Self {
    Self {
      num: n,
      den: BigInt::one(),
    }
  }
  fn zero() -> Self {
    Self::from_int(BigInt::zero())
  }
  fn one() -> Self {
    Self::from_int(BigInt::one())
  }
  fn reduce(&mut self) {
    (self.num, self.den) = rat_reduce_bigint(&self.num, &self.den);
  }
  fn is_zero(&self) -> bool {
    self.num.is_zero()
  }
  fn is_negative(&self) -> bool {
    self.num.is_negative()
  }
  fn is_positive(&self) -> bool {
    self.num.is_positive()
  }
  fn neg(&self) -> Self {
    Self {
      num: -&self.num,
      den: self.den.clone(),
    }
  }
  fn add(&self, o: &Self) -> Self {
    Self::new(&self.num * &o.den + &o.num * &self.den, &self.den * &o.den)
  }
  fn sub(&self, o: &Self) -> Self {
    Self::new(&self.num * &o.den - &o.num * &self.den, &self.den * &o.den)
  }
  fn mul(&self, o: &Self) -> Self {
    Self::new(&self.num * &o.num, &self.den * &o.den)
  }
  fn div(&self, o: &Self) -> Self {
    Self::new(&self.num * &o.den, &self.den * &o.num)
  }
  fn cmp(&self, o: &Self) -> std::cmp::Ordering {
    // den is always positive, so cross-multiplication preserves the order.
    (&self.num * &o.den).cmp(&(&o.num * &self.den))
  }
  fn to_expr(&self) -> Expr {
    if self.den.is_one() {
      bigint_to_expr(&self.num)
    } else {
      call(
        "Rational",
        vec![bigint_to_expr(&self.num), bigint_to_expr(&self.den)],
      )
    }
  }
}

/// The arithmetic the simplex needs: exact rationals for exact input, or
/// machine reals (with a tolerance) when any input is inexact, as Wolfram
/// solves such problems in machine precision.
trait LpNum: Clone {
  fn zero() -> Self;
  fn one() -> Self;
  fn is_zero(&self) -> bool;
  /// Zero without any tolerance: an entry the elimination may skip because
  /// subtracting a multiple of it changes nothing.
  fn is_exactly_zero(&self) -> bool;
  fn is_negative(&self) -> bool;
  fn is_positive(&self) -> bool;
  fn neg(&self) -> Self;
  fn add(&self, o: &Self) -> Self;
  fn sub(&self, o: &Self) -> Self;
  fn mul(&self, o: &Self) -> Self;
  fn div(&self, o: &Self) -> Self;
  fn cmp(&self, o: &Self) -> std::cmp::Ordering;
  /// Whether the value counts as an integer for branch and bound.
  fn is_integral(&self) -> bool;
  fn floor(&self) -> Self;
  fn from_rat(r: &Rat) -> Self;
}

impl LpNum for Rat {
  fn zero() -> Self {
    Rat::zero()
  }
  fn one() -> Self {
    Rat::one()
  }
  fn is_zero(&self) -> bool {
    Rat::is_zero(self)
  }
  fn is_exactly_zero(&self) -> bool {
    Rat::is_zero(self)
  }
  fn is_negative(&self) -> bool {
    Rat::is_negative(self)
  }
  fn is_positive(&self) -> bool {
    Rat::is_positive(self)
  }
  fn neg(&self) -> Self {
    Rat::neg(self)
  }
  fn add(&self, o: &Self) -> Self {
    Rat::add(self, o)
  }
  fn sub(&self, o: &Self) -> Self {
    Rat::sub(self, o)
  }
  fn mul(&self, o: &Self) -> Self {
    Rat::mul(self, o)
  }
  fn div(&self, o: &Self) -> Self {
    Rat::div(self, o)
  }
  fn cmp(&self, o: &Self) -> std::cmp::Ordering {
    Rat::cmp(self, o)
  }
  fn is_integral(&self) -> bool {
    self.den.is_one()
  }
  fn floor(&self) -> Self {
    rat_floor(self)
  }
  fn from_rat(r: &Rat) -> Self {
    r.clone()
  }
}

/// Values this close to zero count as zero in machine-precision pivoting.
const LP_EPS: f64 = 1e-9;

impl LpNum for f64 {
  fn zero() -> Self {
    0.0
  }
  fn one() -> Self {
    1.0
  }
  fn is_zero(&self) -> bool {
    self.abs() <= LP_EPS
  }
  fn is_exactly_zero(&self) -> bool {
    *self == 0.0
  }
  fn is_negative(&self) -> bool {
    *self < -LP_EPS
  }
  fn is_positive(&self) -> bool {
    *self > LP_EPS
  }
  fn neg(&self) -> Self {
    -*self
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
  fn cmp(&self, o: &Self) -> std::cmp::Ordering {
    if (self - o).abs() <= LP_EPS * (1.0 + self.abs().max(o.abs())) {
      std::cmp::Ordering::Equal
    } else {
      self.total_cmp(o)
    }
  }
  fn is_integral(&self) -> bool {
    (self - self.round()).abs() <= LP_INTEGRALITY_EPS
  }
  fn floor(&self) -> Self {
    f64::floor(*self)
  }
  fn from_rat(r: &Rat) -> Self {
    rat_to_f64(r)
  }
}

/// How far from an integer a machine-precision branch-and-bound value may be
/// and still count as integral.
const LP_INTEGRALITY_EPS: f64 = 1e-6;

fn bigint_to_expr(n: &BigInt) -> Expr {
  match i128::try_from(n.clone()) {
    Ok(small) => Expr::Integer(small),
    Err(_) => Expr::BigInteger(n.clone()),
  }
}

/// Convert a numeric expression to an exact rational, or None when it is not a
/// (real) exact number.
fn expr_to_rat(e: &Expr) -> Option<Rat> {
  match e {
    Expr::Integer(n) => Some(Rat::from_int(BigInt::from(*n))),
    Expr::BigInteger(n) => Some(Rat::from_int(n.clone())),
    Expr::Real(f) => rat_from_f64(*f),
    Expr::UnaryOp {
      op: UnaryOperator::Minus,
      operand,
    } => expr_to_rat(operand).map(|r| r.neg()),
    Expr::FunctionCall { name, args }
      if name == "Rational" && args.len() == 2 =>
    {
      let n = expr_to_rat(&args[0])?;
      let d = expr_to_rat(&args[1])?;
      if d.is_zero() { None } else { Some(n.div(&d)) }
    }
    _ => {
      // Fall back to evaluating (handles e.g. 1/2 parsed as Times/Power).
      let ev = crate::evaluator::evaluate_expr_to_expr(e).ok()?;
      match &ev {
        Expr::Integer(_) | Expr::BigInteger(_) | Expr::Real(_) => {
          expr_to_rat(&ev)
        }
        Expr::FunctionCall { name, .. } if name == "Rational" => {
          expr_to_rat(&ev)
        }
        _ => None,
      }
    }
  }
}

fn rat_from_f64(f: f64) -> Option<Rat> {
  if !f.is_finite() {
    return None;
  }
  if f == 0.0 {
    return Some(Rat::zero());
  }
  // Decompose the IEEE-754 double into mantissa * 2^exp exactly.
  let bits = f.to_bits();
  let sign = if bits >> 63 == 1 { -1i8 } else { 1 };
  let exponent = ((bits >> 52) & 0x7ff) as i64;
  let mantissa = if exponent == 0 {
    (bits & 0xf_ffff_ffff_ffff) << 1
  } else {
    (bits & 0xf_ffff_ffff_ffff) | 0x10_0000_0000_0000
  };
  let exp = exponent - 1075;
  let mut num = BigInt::from(mantissa);
  if sign < 0 {
    num = -num;
  }
  let mut den = BigInt::one();
  if exp >= 0 {
    num <<= exp as usize;
  } else {
    den <<= (-exp) as usize;
  }
  Some(Rat::new(num, den))
}

/// A single constraint relation.
#[derive(Clone, Copy, PartialEq)]
enum Rel {
  Ge,
  Eq,
  Le,
}

/// One variable's bound, which may be infinite in either direction.
#[derive(Clone)]
enum Bound {
  Finite(Rat),
  PosInf,
  NegInf,
}

/// Why a bound specification was refused, and which message wolframscript
/// emits for it.
enum BoundError {
  /// `::lprank012` — not a scalar, a vector, or a matrix with two columns.
  Rank,
  /// `::lpdim` — the right shape but the wrong number of variables.
  Dim,
  /// `::lpbd` — an entry that is neither a real number nor +/-Infinity.
  Value,
  /// `::lpsbnn` — a variable whose lower and upper bound are both Infinity.
  BothInfinite,
}

/// A single lower/upper bound entry. Infinities are recognized through the
/// printed form, which is where the several internal shapes of `-Infinity`
/// (`DirectedInfinity`, a negated symbol, `Times[-1, Infinity]`) are already
/// normalized to one token.
fn parse_bound(e: &Expr) -> Option<Bound> {
  if let Some(r) = expr_to_rat(e) {
    return Some(Bound::Finite(r));
  }
  match crate::syntax::format_expr(e, crate::syntax::ExprForm::Output).as_str()
  {
    "Infinity" => Some(Bound::PosInf),
    "-Infinity" => Some(Bound::NegInf),
    _ => None,
  }
}

/// Read the `l` argument of `LinearProgramming` into one `(lower, upper)` pair
/// per variable. Shape is checked before length, and length before the entries,
/// matching the order wolframscript reports the three problems in.
fn parse_bounds(l: &Expr, n: usize) -> Result<Vec<(Bound, Bound)>, BoundError> {
  let entries: Vec<(Bound, Bound)> = match l {
    Expr::List(items) => {
      let rows = items
        .iter()
        .filter(|it| matches!(it, Expr::List(_)))
        .count();
      if rows == items.len() && !items.is_empty() {
        // A matrix: every row must hold exactly a lower and an upper bound.
        if items
          .iter()
          .any(|it| !matches!(it, Expr::List(p) if p.len() == 2))
        {
          return Err(BoundError::Rank);
        }
        if items.len() != n {
          return Err(BoundError::Dim);
        }
        let mut out = Vec::with_capacity(n);
        for it in items {
          let Expr::List(pair) = it else { unreachable!() };
          let (Some(lo), Some(hi)) =
            (parse_bound(&pair[0]), parse_bound(&pair[1]))
          else {
            return Err(BoundError::Value);
          };
          out.push((lo, hi));
        }
        out
      } else if rows == 0 {
        // A vector of lower bounds, with no upper bounds.
        if items.len() != n {
          return Err(BoundError::Dim);
        }
        let mut out = Vec::with_capacity(n);
        for it in items {
          match parse_bound(it) {
            Some(lo) => out.push((lo, Bound::PosInf)),
            None => return Err(BoundError::Value),
          }
        }
        out
      } else {
        return Err(BoundError::Rank);
      }
    }
    // `None`: every variable is unbounded.
    Expr::Identifier(none) if none == "None" => {
      vec![(Bound::NegInf, Bound::PosInf); n]
    }
    // A scalar lower bound shared by every variable.
    scalar => match parse_bound(scalar) {
      Some(lo) => vec![(lo, Bound::PosInf); n],
      None => return Err(BoundError::Value),
    },
  };
  if entries
    .iter()
    .any(|(lo, hi)| matches!((lo, hi), (Bound::PosInf, Bound::PosInf)))
  {
    return Err(BoundError::BothInfinite);
  }
  Ok(entries)
}

/// How an original variable is expressed in the non-negative variables the
/// simplex works with.
enum VarMap {
  /// `x = offset + y[col]`, with `y[col] >= 0`.
  Shifted { col: usize, offset: Rat },
  /// `x = y[pos] - y[neg]`, both non-negative — a variable with no lower bound.
  Free { pos: usize, neg: usize },
}

/// `::lpnn` for three arguments that are no numbers in the right shape.
fn report_invalid_input(args: &[Expr]) {
  let empty = || Expr::List(Vec::new().into());
  crate::emit_message(&crate::syntax::format_message_slots(
    "LinearProgramming::lpnn: Input data to linear programming algorithm \
         {} contains elements that are empty matrices, invalid vectors or \
         matrices or not real numbers.",
    &[&Expr::List(
      vec![
        args[0].clone(),
        args[1].clone(),
        args[2].clone(),
        Expr::List(vec![empty()].into()),
        empty(),
      ]
      .into(),
    )],
  ));
}

pub fn linear_programming_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let call = || Ok(unevaluated("LinearProgramming", args));
  let lpdim = || {
    crate::emit_message(
      "LinearProgramming::lpdim: Invalid input: the dimensions of the input \
       vectors or matrices must match.",
    );
  };
  if !(3..=5).contains(&args.len()) {
    return call();
  }
  // Sparse operands (the constraint matrix of a large problem, typically)
  // are solved as their dense form.
  if args.iter().any(
    |a| matches!(a, Expr::FunctionCall { name, .. } if name == "SparseArray"),
  ) {
    let dense: Option<Vec<Expr>> = args
      .iter()
      .map(|a| match a {
        Expr::FunctionCall { name, .. } if name == "SparseArray" => {
          crate::functions::list_helpers_ast::densify_sparse_array(a)
        }
        other => Some(other.clone()),
      })
      .collect();
    return match dense {
      Some(d) if !d.iter().any(|a| matches!(a, Expr::FunctionCall { name, .. } if name == "SparseArray")) => {
        linear_programming_ast(&d)
      }
      _ => call(),
    };
  }
  let (Expr::List(c_items), Expr::List(m_rows), Expr::List(b_items)) =
    (&args[0], &args[1], &args[2])
  else {
    let list = |e: &Expr| matches!(e, Expr::List(_));
    let message = if !list(&args[0]) {
      "LinearProgramming::lprank1: {} is not a vector."
    } else if !list(&args[1]) {
      "LinearProgramming::lprank2: {} is not a matrix."
    } else {
      "LinearProgramming::lprank12: {} must be a vector or a matrix with 2 \
       columns."
    };
    let bad = args[..3].iter().find(|a| !list(a)).unwrap_or(&args[2]);
    crate::emit_message(&crate::syntax::format_message_slots(message, &[bad]));
    return call();
  };
  if !m_rows.is_empty() && !m_rows.iter().any(|r| matches!(r, Expr::List(_))) {
    crate::emit_message(&crate::syntax::format_message_slots(
      "LinearProgramming::lprank2: {} is not a matrix.",
      &[&args[1]],
    ));
    return call();
  }
  let rows = b_items
    .iter()
    .filter(|b| matches!(b, Expr::List(_)))
    .count();
  if rows > 0 {
    let message = if rows < b_items.len() {
      None
    } else if b_items
      .iter()
      .any(|b| matches!(b, Expr::List(pair) if pair.len() != 2))
    {
      Some(crate::syntax::format_message_slots(
        "LinearProgramming::lprank12: {} must be a vector or a matrix with 2 \
         columns.",
        &[&args[2]],
      ))
    } else {
      Some(String::new())
    };
    match message {
      Some(text) if text.is_empty() => {}
      Some(text) => {
        crate::emit_message(&text);
        return call();
      }
      None if args.len() == 3 => {
        report_invalid_input(args);
        return call();
      }
      None => return call(),
    }
  }
  // Symbols are no coefficients.
  let symbolic = |e: &Expr| {
    let entries: Vec<&Expr> = match e {
      Expr::List(items) => items.iter().collect(),
      one => vec![one],
    };
    entries
      .into_iter()
      .any(|e| !matches!(e, Expr::List(_)) && try_eval_to_f64(e).is_none())
  };
  if c_items
    .iter()
    .chain(m_rows.iter())
    .chain(b_items.iter())
    .any(symbolic)
  {
    if args.len() == 3 {
      report_invalid_input(args);
    }
    return call();
  }
  if matches!(args.get(3), Some(Expr::Identifier(n))
    if !matches!(n.as_str(), "Automatic" | "None" | "Infinity"))
  {
    crate::emit_message(
      "LinearProgramming::lpbd: The input that specifies lower/upper bounds \
       contains elements that are not real numbers, Infinity or -Infinity.",
    );
    return call();
  }

  let widths: Vec<Option<usize>> = m_rows
    .iter()
    .map(|row| match row {
      Expr::List(entries) => Some(entries.len()),
      _ => None,
    })
    .collect();
  if widths.iter().any(Option::is_some)
    && widths.iter().any(|width| *width != widths[0])
  {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      "LinearProgramming::lprank2: ",
      &args[1],
      " is not a matrix.",
    ));
    return call();
  }

  // `{{}}` with no right-hand sides is the empty constraint matrix.
  let no_constraints = m_rows.len() == 1
    && matches!(&m_rows[0], Expr::List(r) if r.is_empty())
    && b_items.is_empty();
  let m_rows: &[Expr] = if no_constraints { &[] } else { m_rows };
  let n = c_items.len();
  let k = m_rows.len();
  if n == 0 || (k == 0 && !no_constraints) {
    return call();
  }
  if b_items.len() != k {
    // (The warning about the numbers comes first.)
    if args
      .get(4)
      .is_some_and(|d| parse_domains(d, n).contains(&true))
      && !args[..args.len() - 1]
        .iter()
        .any(crate::functions::predicate_ast::contains_real_literal)
    {
      crate::emit_message(
        "LinearProgramming::lpip: Warning: integer linear programming will \
         use a machine-precision approximation of the inputs.",
      );
    }
    lpdim();
    return call();
  }

  // Objective coefficients.
  let mut c = Vec::with_capacity(n);
  for ci in c_items {
    match expr_to_rat(ci) {
      Some(r) => c.push(r),
      None => return call(),
    }
  }

  // Constraint matrix.
  let mut a: Vec<Vec<Rat>> = Vec::with_capacity(k);
  for row in m_rows {
    let Expr::List(row_items) = row else {
      return call();
    };
    if row_items.len() != n {
      lpdim();
      return call();
    }
    let mut r = Vec::with_capacity(n);
    for e in row_items {
      match expr_to_rat(e) {
        Some(v) => r.push(v),
        None => return call(),
      }
    }
    a.push(r);
  }

  // Right-hand sides with their relation. A bare number means `>=`; a pair
  // {value, sign} selects the relation from the sign.
  let mut b = Vec::with_capacity(k);
  let mut rel = Vec::with_capacity(k);
  for item in b_items {
    match item {
      Expr::List(pair) if pair.len() == 2 => {
        let (Some(val), Some(sign)) =
          (expr_to_rat(&pair[0]), expr_to_rat(&pair[1]))
        else {
          return call();
        };
        rel.push(if sign.is_zero() {
          Rel::Eq
        } else if sign.is_negative() {
          Rel::Le
        } else {
          Rel::Ge
        });
        b.push(val);
      }
      _ => match expr_to_rat(item) {
        Some(v) => {
          b.push(v);
          rel.push(Rel::Ge);
        }
        None => return call(),
      },
    }
  }

  // Variable bounds. Without `l` every variable is simply non-negative, which
  // the substitution below reproduces as a zero shift.
  let bounds =
    match args.get(3) {
      None => vec![(Bound::Finite(Rat::zero()), Bound::PosInf); n],
      // Automatic is the default bound x >= 0.
      Some(Expr::Identifier(a)) if a == "Automatic" => {
        vec![(Bound::Finite(Rat::zero()), Bound::PosInf); n]
      }
      Some(l) => match parse_bounds(l, n) {
        Ok(bounds) => bounds,
        Err(err) => {
          let message = match err {
          BoundError::Rank => format!(
            "LinearProgramming::lprank012: {} must be a scalar, a vector or a \
             matrix with 2 columns.",
            crate::syntax::format_expr(l, crate::syntax::ExprForm::Output)
          ),
          BoundError::Dim => "LinearProgramming::lpdim: Invalid input: the \
                              dimensions of the input vectors or matrices must \
                              match."
            .to_string(),
          BoundError::Value =>
            "LinearProgramming::lpbd: The input that specifies lower/upper \
             bounds contains elements that are not real numbers, Infinity or \
             -Infinity."
              .to_string(),
          BoundError::BothInfinite =>
            "LinearProgramming::lpsbnn: Found lower bound and upper bound both \
             set at Infinity."
              .to_string(),
        };
          crate::emit_message(&message);
          return call();
        }
      },
    };

  // A lower bound of +Infinity, or an upper bound of -Infinity, excludes every
  // real value; there is nothing for the simplex to find.
  let unsatisfiable = bounds
    .iter()
    .any(|(lo, hi)| matches!(lo, Bound::PosInf) || matches!(hi, Bound::NegInf));

  // Substitute the bounds away: shift each finite lower bound to zero, split
  // each variable without one into a difference of two non-negative variables,
  // and turn each finite upper bound into one more `<=` row.
  let mut maps: Vec<VarMap> = Vec::with_capacity(n);
  let mut width = 0usize;
  for (lo, _) in &bounds {
    match lo {
      Bound::Finite(offset) => {
        maps.push(VarMap::Shifted {
          col: width,
          offset: offset.clone(),
        });
        width += 1;
      }
      // A +Infinity lower bound is already known to be unsatisfiable; treat it
      // as free here so the tableau still has consistent dimensions.
      Bound::NegInf | Bound::PosInf => {
        maps.push(VarMap::Free {
          pos: width,
          neg: width + 1,
        });
        width += 2;
      }
    }
  }
  let mut c2 = vec![Rat::zero(); width];
  for (j, map) in maps.iter().enumerate() {
    match map {
      VarMap::Shifted { col, .. } => c2[*col] = c[j].clone(),
      VarMap::Free { pos, neg } => {
        c2[*pos] = c[j].clone();
        c2[*neg] = c[j].neg();
      }
    }
  }
  let mut a2: Vec<Vec<Rat>> = Vec::with_capacity(k + n);
  let mut b2: Vec<Rat> = Vec::with_capacity(k + n);
  let mut rel2: Vec<Rel> = Vec::with_capacity(k + n);
  for i in 0..k {
    let mut row = vec![Rat::zero(); width];
    let mut rhs = b[i].clone();
    for (j, map) in maps.iter().enumerate() {
      match map {
        VarMap::Shifted { col, offset } => {
          row[*col] = a[i][j].clone();
          rhs = rhs.sub(&a[i][j].mul(offset));
        }
        VarMap::Free { pos, neg } => {
          row[*pos] = a[i][j].clone();
          row[*neg] = a[i][j].neg();
        }
      }
    }
    a2.push(row);
    b2.push(rhs);
    rel2.push(rel[i]);
  }
  for (j, map) in maps.iter().enumerate() {
    let Bound::Finite(hi) = &bounds[j].1 else {
      continue;
    };
    let mut row = vec![Rat::zero(); width];
    let rhs = match map {
      VarMap::Shifted { col, offset } => {
        row[*col] = Rat::one();
        hi.sub(offset)
      }
      VarMap::Free { pos, neg } => {
        row[*pos] = Rat::one();
        row[*neg] = Rat::one().neg();
        hi.clone()
      }
    };
    a2.push(row);
    b2.push(rhs);
    rel2.push(Rel::Le);
  }

  let integer = match args.get(4) {
    Some(dom) => parse_domains(dom, n),
    None => vec![false; n],
  };
  let any_integer = integer.iter().any(|&b| b);
  if any_integer
    && !args[..args.len() - 1]
      .iter()
      .any(crate::functions::predicate_ast::contains_real_literal)
  {
    crate::emit_message(
      "LinearProgramming::lpip: Warning: integer linear programming will use \
       a machine-precision approximation of the inputs.",
    );
  }

  // Inexact input is solved in machine precision and answered in machine
  // reals, as in Wolfram; this also keeps large problems tractable (exact
  // pivots grow without bound).
  let inexact = args
    .iter()
    .take(4)
    .any(crate::functions::predicate_ast::contains_real_literal);
  let outcome: LpResult<Expr> = if unsatisfiable {
    LpResult::Infeasible
  } else if inexact && !any_integer {
    let to_f = |v: &[Rat]| v.iter().map(rat_to_f64).collect::<Vec<f64>>();
    let a3: Vec<Vec<f64>> = a2.iter().map(|r| to_f(r)).collect();
    match solve_simplex(&to_f(&c2), &a3, &to_f(&b2), &rel2, width) {
      LpResult::Optimal(y) => LpResult::Optimal(
        maps
          .iter()
          .map(|map| Expr::Real(original_value(map, &y)))
          .collect(),
      ),
      LpResult::Unbounded => LpResult::Unbounded,
      LpResult::Infeasible => LpResult::Infeasible,
    }
  } else {
    let exact = if inexact && any_integer {
      // Wolfram solves an inexact integer program in machine precision.
      // The search runs on machine reals — exact pivots over the rationals
      // of decimal inputs grow without bound, and a thousand-variable
      // problem took minutes — and the continuous variables, if any, are
      // then solved for exactly with the integer ones fixed, so they come
      // out as the vertex the exact search would report.
      let to_f = |v: &[Rat]| v.iter().map(rat_to_f64).collect::<Vec<f64>>();
      let a3: Vec<Vec<f64>> = a2.iter().map(|r| to_f(r)).collect();
      match solve_branch_and_bound(
        &to_f(&c2),
        &a3,
        &to_f(&b2),
        &rel2,
        width,
        &maps,
        &integer,
      ) {
        LpResult::Optimal(y) => {
          let fixed: Vec<Rat> = maps
            .iter()
            .map(|map| {
              let v: f64 = original_value(map, &y);
              rat_from_f64(v.round()).unwrap_or_else(Rat::zero)
            })
            .collect();
          if integer.iter().all(|&b| b) {
            // Every variable is an integer: report them directly.
            LpResult::Optimal(fixed)
          } else {
            let (mut a4, mut b4, mut rel4) =
              (a2.clone(), b2.clone(), rel2.clone());
            for (j, map) in maps.iter().enumerate() {
              if !integer[j] {
                continue;
              }
              let mut row = vec![Rat::zero(); width];
              let rhs = match map {
                VarMap::Shifted { col, offset } => {
                  row[*col] = Rat::one();
                  fixed[j].sub(offset)
                }
                VarMap::Free { pos, neg } => {
                  row[*pos] = Rat::one();
                  row[*neg] = Rat::one().neg();
                  fixed[j].clone()
                }
              };
              a4.push(row);
              b4.push(rhs);
              rel4.push(Rel::Eq);
            }
            match solve_simplex(&c2, &a4, &b4, &rel4, width) {
              LpResult::Optimal(z) => LpResult::Optimal(
                maps.iter().map(|map| original_value(map, &z)).collect(),
              ),
              _ => LpResult::Optimal(
                maps
                  .iter()
                  .map(|map| {
                    let v: f64 = original_value(map, &y);
                    rat_from_f64(v).unwrap_or_else(Rat::zero)
                  })
                  .collect(),
              ),
            }
          }
        }
        LpResult::Unbounded => LpResult::Unbounded,
        LpResult::Infeasible => LpResult::Infeasible,
      }
    } else if any_integer {
      solve_branch_and_bound(&c2, &a2, &b2, &rel2, width, &maps, &integer)
        .map_values(&maps)
    } else {
      solve_simplex(&c2, &a2, &b2, &rel2, width).map_values(&maps)
    };
    match exact {
      LpResult::Optimal(values) => LpResult::Optimal(
        values
          .iter()
          .zip(&integer)
          .map(|(value, &is_int)| {
            // A mixed problem is solved in machine precision in Wolfram, so
            // its continuous variables come back as machine reals.
            if any_integer && !is_int {
              Expr::Real(rat_to_f64(value))
            } else {
              value.to_expr()
            }
          })
          .collect(),
      ),
      LpResult::Unbounded => LpResult::Unbounded,
      LpResult::Infeasible => LpResult::Infeasible,
    }
  };
  match outcome {
    LpResult::Optimal(values) => Ok(Expr::List(values.into())),
    LpResult::Unbounded => {
      crate::emit_message(
        "LinearProgramming::lpsub: This problem is unbounded.",
      );
      let inds: Vec<Expr> = (0..n).map(|_| id_expr("Indeterminate")).collect();
      Ok(Expr::List(inds.into()))
    }
    LpResult::Infeasible => {
      crate::emit_message(
        "LinearProgramming::lpsnf: No solution can be found that satisfies the constraints.",
      );
      call()
    }
  }
}

/// Which variables the domain argument restricts to the integers. A list
/// shorter than the variable count leaves the rest real; anything that is not
/// `Reals`, `Integers` or a list of them is reported and ignored.
fn parse_domains(dom: &Expr, n: usize) -> Vec<bool> {
  let single = |e: &Expr| match e {
    Expr::Identifier(s) if s == "Integers" => Some(true),
    Expr::Identifier(s) if s == "Reals" => Some(false),
    _ => None,
  };
  let parsed = match dom {
    Expr::List(items) => {
      items.iter().map(single).collect::<Option<Vec<bool>>>().map(
        |mut flags| {
          flags.resize(n, false);
          flags
        },
      )
    }
    other => single(other).map(|flag| vec![flag; n]),
  };
  parsed.unwrap_or_else(|| {
    crate::emit_message(&crate::syntax::format_message_pieces(&[
crate::syntax::MessagePiece::Text("LinearProgramming::lpdom: Warning: ".to_string()),
crate::syntax::MessagePiece::Expr(dom),
crate::syntax::MessagePiece::Text(" is not a valid domain specification and is ignored. Domain specification must be Reals, Integers or of the form {dom1, dom2, ...}, where dom1, dom2, etc. are either Reals or Integers.".to_string()),
]));
    vec![false; n]
  })
}

/// The value of an original variable given the simplex's non-negative ones.
fn original_value<T: LpNum>(map: &VarMap, y: &[T]) -> T {
  match map {
    VarMap::Shifted { col, offset } => T::from_rat(offset).add(&y[*col]),
    VarMap::Free { pos, neg } => y[*pos].sub(&y[*neg]),
  }
}

fn rat_to_f64(r: &Rat) -> f64 {
  use num_traits::ToPrimitive;
  let (n, d) = (r.num.to_f64(), r.den.to_f64());
  match (n, d) {
    (Some(n), Some(d)) if n.is_finite() && d.is_finite() => n / d,
    // Too large for f64 on its own: scale both down first.
    _ => {
      let shift = r.num.bits().max(r.den.bits()).saturating_sub(1000);
      let n = (&r.num >> shift).to_f64().unwrap_or(f64::NAN);
      let d = (&r.den >> shift).to_f64().unwrap_or(f64::NAN);
      n / d
    }
  }
}

fn rat_floor(r: &Rat) -> Rat {
  // The denominator is positive, so only a negative numerator rounds the
  // truncating quotient the wrong way.
  let q = &r.num / &r.den;
  if r.num.is_negative() && (&q * &r.den != r.num) {
    Rat::from_int(q - 1)
  } else {
    Rat::from_int(q)
  }
}

/// Best-first branch and bound for the integer-restricted variables. Each node
/// is the root problem plus a list of branching rows over the simplex columns.
fn solve_branch_and_bound<T: LpNum>(
  c: &[T],
  a: &[Vec<T>],
  b: &[T],
  rel: &[Rel],
  width: usize,
  maps: &[VarMap],
  integer: &[bool],
) -> LpResult<T> {
  /// Wolfram gives up on a hard integer program too; this bounds the work.
  const MAX_NODES: usize = 20_000;
  type Branch<T> = (Vec<T>, T, Rel);
  let objective = |y: &[T]| {
    c.iter()
      .zip(y)
      .fold(T::zero(), |acc, (ci, yi)| acc.add(&ci.mul(yi)))
  };
  let solve = |extra: &[Branch<T>]| {
    let mut a2 = a.to_vec();
    let mut b2 = b.to_vec();
    let mut rel2 = rel.to_vec();
    for (row, rhs, r) in extra {
      a2.push(row.clone());
      b2.push(rhs.clone());
      rel2.push(*r);
    }
    solve_simplex(c, &a2, &b2, &rel2, width)
  };
  // The first integer variable whose value is fractional, with that value.
  let fractional = |y: &[T]| {
    maps
      .iter()
      .zip(integer)
      .enumerate()
      .filter(|(_, (_, is_int))| **is_int)
      .map(|(j, (map, _))| (j, original_value(map, y)))
      .find(|(_, v)| !v.is_integral())
  };

  let root = match solve(&[]) {
    LpResult::Optimal(y) => y,
    other => return other,
  };
  if fractional(&root).is_none() {
    return LpResult::Optimal(root);
  }
  let mut incumbent: Option<(T, Vec<T>)> = None;
  // Open nodes: (bound, branching rows, relaxed solution).
  let mut open: Vec<(T, Vec<Branch<T>>, Vec<T>)> =
    vec![(objective(&root), Vec::new(), root)];
  let mut nodes = 0usize;
  while !open.is_empty() && nodes < MAX_NODES {
    // Lowest bound first; the earliest-opened node wins a tie.
    let best = (0..open.len())
      .min_by(|&i, &j| open[i].0.cmp(&open[j].0).then(i.cmp(&j)))
      .unwrap();
    let (bound, rows, y) = open.remove(best);
    if incumbent
      .as_ref()
      .is_some_and(|(inc, _)| bound.cmp(inc) != std::cmp::Ordering::Less)
    {
      continue;
    }
    let Some((j, value)) = fractional(&y) else {
      continue;
    };
    let mut var_row = vec![T::zero(); width];
    let shift = match &maps[j] {
      VarMap::Shifted { col, offset } => {
        var_row[*col] = T::one();
        T::from_rat(offset)
      }
      VarMap::Free { pos, neg } => {
        var_row[*pos] = T::one();
        var_row[*neg] = T::one().neg();
        T::zero()
      }
    };
    let down = value.floor();
    let up = down.add(&T::one());
    for (limit, r) in [(down, Rel::Le), (up, Rel::Ge)] {
      nodes += 1;
      let mut child = rows.clone();
      child.push((var_row.clone(), limit.sub(&shift), r));
      let LpResult::Optimal(cy) = solve(&child) else {
        continue;
      };
      let obj = objective(&cy);
      if incumbent
        .as_ref()
        .is_some_and(|(inc, _)| obj.cmp(inc) != std::cmp::Ordering::Less)
      {
        continue;
      }
      if fractional(&cy).is_none() {
        incumbent = Some((obj, cy));
      } else {
        open.push((obj, child, cy));
      }
    }
  }
  match incumbent {
    Some((_, y)) => LpResult::Optimal(y),
    None => LpResult::Infeasible,
  }
}

enum LpResult<T = Rat> {
  Optimal(Vec<T>),
  Unbounded,
  Infeasible,
}

impl LpResult<Rat> {
  /// The original variables' values from the simplex columns'.
  fn map_values(self, maps: &[VarMap]) -> LpResult<Rat> {
    match self {
      LpResult::Optimal(y) => LpResult::Optimal(
        maps.iter().map(|map| original_value(map, &y)).collect(),
      ),
      LpResult::Unbounded => LpResult::Unbounded,
      LpResult::Infeasible => LpResult::Infeasible,
    }
  }
}

/// Two-phase simplex. Columns `0..n` are the structural (non-negative)
/// variables, followed by one slack/surplus per inequality and one artificial
/// per `>=`/`==` constraint. Each tableau row stores all column coefficients
/// plus a trailing right-hand-side entry.
fn solve_simplex<T: LpNum>(
  c: &[T],
  a: &[Vec<T>],
  b: &[T],
  rel: &[Rel],
  n: usize,
) -> LpResult<T> {
  let k = a.len();

  // Normalize each constraint to a non-negative right-hand side, flipping the
  // row and relation when b_i < 0.
  let mut rows: Vec<Vec<T>> = Vec::with_capacity(k);
  let mut rhs: Vec<T> = Vec::with_capacity(k);
  let mut rels: Vec<Rel> = Vec::with_capacity(k);
  for i in 0..k {
    if b[i].is_negative() {
      rows.push(a[i].iter().map(T::neg).collect());
      rhs.push(b[i].neg());
      rels.push(match rel[i] {
        Rel::Ge => Rel::Le,
        Rel::Le => Rel::Ge,
        Rel::Eq => Rel::Eq,
      });
    } else {
      rows.push(a[i].clone());
      rhs.push(b[i].clone());
      rels.push(rel[i]);
    }
  }

  let n_slack = rels
    .iter()
    .filter(|r| matches!(r, Rel::Ge | Rel::Le))
    .count();
  let n_art = rels
    .iter()
    .filter(|r| matches!(r, Rel::Ge | Rel::Eq))
    .count();
  let slack_base = n;
  let art_base = n + n_slack;
  let total = n + n_slack + n_art;
  let rhs_col = total; // index of the RHS entry in each row

  let mut tab: Vec<Vec<T>> = Vec::with_capacity(k);
  let mut basis: Vec<usize> = Vec::with_capacity(k);
  let mut slack_i = 0usize;
  let mut art_i = 0usize;
  for i in 0..k {
    let mut row = vec![T::zero(); total + 1];
    for (j, v) in rows[i].iter().enumerate() {
      row[j] = v.clone();
    }
    row[rhs_col] = rhs[i].clone();
    match rels[i] {
      Rel::Le => {
        row[slack_base + slack_i] = T::one();
        basis.push(slack_base + slack_i);
        slack_i += 1;
      }
      Rel::Ge => {
        row[slack_base + slack_i] = T::one().neg();
        slack_i += 1;
        row[art_base + art_i] = T::one();
        basis.push(art_base + art_i);
        art_i += 1;
      }
      Rel::Eq => {
        row[art_base + art_i] = T::one();
        basis.push(art_base + art_i);
        art_i += 1;
      }
    }
    tab.push(row);
  }

  // Phase I: minimize the sum of the artificial variables.
  if n_art > 0 {
    let mut phase1_cost = vec![T::zero(); total];
    for cost in phase1_cost.iter_mut().take(total).skip(art_base) {
      *cost = T::one();
    }
    match run_simplex(&mut tab, &mut basis, &phase1_cost, total, rhs_col) {
      SimplexOutcome::Optimal(obj) => {
        if obj.is_positive() {
          return LpResult::Infeasible;
        }
      }
      // Phase I is bounded below by 0, so it can never be unbounded.
      SimplexOutcome::Unbounded => return LpResult::Infeasible,
    }
    // Drive any artificial still in the basis (at value 0) out of it.
    for i in 0..k {
      if basis[i] >= art_base {
        // Find a non-artificial, non-basic column with a nonzero pivot entry.
        let pivot_col = (0..art_base).find(|&j| !tab[i][j].is_zero());
        if let Some(j) = pivot_col {
          pivot(&mut tab, &mut basis, i, j, rhs_col);
        }
        // Otherwise the row is redundant; leaving the zero artificial basic is
        // harmless because Phase II ignores artificial columns.
      }
    }
  }

  // Phase II: minimize the true objective c·x. Artificial columns keep a large
  // implicit cost by being excluded from entering (their cost stays 0 but we
  // never let them re-enter — they are zeroed and pinned below).
  let mut cost = vec![T::zero(); total];
  for (j, cj) in c.iter().enumerate() {
    cost[j] = cj.clone();
  }
  // Forbid artificials from re-entering by giving them no reduced-cost appeal:
  // we restrict the entering search to columns `0..art_base`.
  match run_simplex_restricted(
    &mut tab, &mut basis, &cost, total, art_base, rhs_col,
  ) {
    SimplexOutcome::Optimal(_) => {}
    SimplexOutcome::Unbounded => return LpResult::Unbounded,
  }

  // Read the structural variable values from the final basis.
  let mut x = vec![T::zero(); n];
  for i in 0..k {
    if basis[i] < n {
      x[basis[i]] = tab[i][rhs_col].clone();
    }
  }
  LpResult::Optimal(x)
}

enum SimplexOutcome<T> {
  Optimal(T),
  Unbounded,
}

fn run_simplex<T: LpNum>(
  tab: &mut [Vec<T>],
  basis: &mut [usize],
  cost: &[T],
  total: usize,
  rhs_col: usize,
) -> SimplexOutcome<T> {
  run_simplex_restricted(tab, basis, cost, total, total, rhs_col)
}

/// Primal simplex with Bland's rule. Only columns `0..entering_limit` are
/// considered for entering the basis (used to exclude artificial columns in
/// Phase II). Returns the optimal objective value or reports unboundedness.
fn run_simplex_restricted<T: LpNum>(
  tab: &mut [Vec<T>],
  basis: &mut [usize],
  cost: &[T],
  total: usize,
  entering_limit: usize,
  rhs_col: usize,
) -> SimplexOutcome<T> {
  let k = tab.len();
  // Dantzig's rule matches wolframscript's vertex choice among multiple
  // optima, but can cycle on degenerate problems; after a generous iteration
  // budget we switch to Bland's rule, which is guaranteed to terminate.
  let bland_after = 20 * (total + k + 1);
  // Reduced costs `cost[j] - sum_i cost[basis[i]] * tab[i][j]`, computed once
  // and then kept current by every pivot (the objective row of the tableau),
  // so choosing the entering column costs one pass over the columns rather
  // than a pass over the whole tableau.
  let mut rc: Vec<T> = (0..entering_limit)
    .map(|j| {
      let mut r = cost[j].clone();
      for i in 0..k {
        let cb = &cost[basis[i]];
        if !cb.is_zero() {
          r = r.sub(&cb.mul(&tab[i][j]));
        }
      }
      r
    })
    .collect();
  let mut iter = 0usize;
  loop {
    let use_bland = iter >= bland_after;
    iter += 1;
    // Dantzig's rule: pick the column with the most negative reduced cost,
    // breaking ties toward the lowest index. This matches the vertex
    // wolframscript reports when a problem has multiple optima. Under Bland's
    // fallback we instead take the first column with a negative reduced cost.
    let mut entering = None;
    let mut best_rc: Option<&T> = None;
    for (j, r) in rc.iter().enumerate() {
      if r.is_negative() {
        if use_bland {
          entering = Some(j);
          break;
        }
        if best_rc.is_none_or(|b| r.cmp(b) == std::cmp::Ordering::Less) {
          best_rc = Some(r);
          entering = Some(j);
        }
      }
    }
    let Some(col) = entering else {
      // Optimal: compute the objective value.
      let mut obj = T::zero();
      for i in 0..k {
        let cb = &cost[basis[i]];
        if !cb.is_zero() {
          obj = obj.add(&cb.mul(&tab[i][rhs_col]));
        }
      }
      return SimplexOutcome::Optimal(obj);
    };

    // Ratio test: minimize rhs_i / tab[i][col] over rows with tab[i][col] > 0.
    // Bland's rule breaks ties by the smallest leaving basic-variable index.
    let mut leaving: Option<usize> = None;
    let mut best_ratio: Option<T> = None;
    for i in 0..k {
      if tab[i][col].is_positive() {
        let ratio = tab[i][rhs_col].div(&tab[i][col]);
        let take = match &best_ratio {
          None => true,
          Some(br) => match ratio.cmp(br) {
            std::cmp::Ordering::Less => true,
            std::cmp::Ordering::Equal => basis[i] < basis[leaving.unwrap()],
            std::cmp::Ordering::Greater => false,
          },
        };
        if take {
          best_ratio = Some(ratio);
          leaving = Some(i);
        }
      }
    }
    let Some(row) = leaving else {
      return SimplexOutcome::Unbounded;
    };
    let support = pivot(tab, basis, row, col, rhs_col);
    // The objective row is eliminated like any other row.
    let factor = rc[col].clone();
    for &j in &support {
      if j < entering_limit {
        rc[j] = rc[j].sub(&factor.mul(&tab[row][j]));
      }
    }
    let _ = total;
  }
}

/// Gauss-Jordan pivot on `tab[row][col]`, updating the basis. Returns the
/// columns where the (normalized) pivot row is nonzero — the only columns any
/// other row changes in, so the elimination skips the rest of each row.
fn pivot<T: LpNum>(
  tab: &mut [Vec<T>],
  basis: &mut [usize],
  row: usize,
  col: usize,
  rhs_col: usize,
) -> Vec<usize> {
  let width = rhs_col + 1;
  let piv = tab[row][col].clone();
  for entry in tab[row].iter_mut().take(width) {
    *entry = entry.div(&piv);
  }
  let support: Vec<usize> = (0..width)
    .filter(|&j| !tab[row][j].is_exactly_zero())
    .collect();
  let pivot_row = tab[row].clone();
  for (i, tab_i) in tab.iter_mut().enumerate() {
    if i == row {
      continue;
    }
    let factor = tab_i[col].clone();
    if factor.is_zero() {
      continue;
    }
    for &j in &support {
      tab_i[j] = tab_i[j].sub(&factor.mul(&pivot_row[j]));
    }
  }
  basis[row] = col;
  support
}

/// `LinearOptimization[c, {a, b}]` and `LinearOptimization[c, {a, b},
/// {aeq, beq}]` — minimize `c . x` over real `x` subject to `a . x + b >= 0`
/// (and `aeq . x + beq == 0`), the matrix forms. Solved as the equivalent
/// `LinearProgramming` problem with unbounded variables; returns the
/// minimizing `x`.
pub fn linear_optimization_ast(
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  let call = || Ok(unevaluated("LinearOptimization", args));
  let (operands, property) = match args {
    [first @ .., last]
      if first.len() >= 2
        && (matches!(last, Expr::String(_))
          || matches!(last, Expr::List(names) if !names.is_empty()
            && names.iter().all(|n| matches!(n, Expr::String(_))))) =>
    {
      (first, Some(last))
    }
    _ => (args, None),
  };
  let program = match operands {
    [c, rest @ ..] if matches!(densified(c), Expr::List(_)) => {
      matrix_program(c, rest)
    }
    [f, constraints, vars] => symbolic_program(f, constraints, vars, args),
    _ => None,
  };
  let Some(program) = program else {
    return call();
  };
  let n = program.c.len();
  let infinity = |sign: i128| {
    crate::functions::math_ast::times_ast(&[
      Expr::Integer(sign),
      id_expr("Infinity"),
    ])
  };
  let free: Vec<Expr> = (0..n)
    .map(|_| Ok(Expr::List(vec![infinity(-1)?, infinity(1)?].into())))
    .collect::<Result<_, InterpreterError>>()?;
  // Without constraints a row that always holds stands in.
  let (rows, b) = if program.rows.is_empty() {
    (
      vec![Expr::List(vec![Expr::Integer(0); n].into())],
      vec![Expr::Integer(0)],
    )
  } else {
    (program.rows.clone(), program.b.clone())
  };
  let domains: Vec<Expr> = program
    .integer
    .iter()
    .map(|i| id_expr(if *i { "Integers" } else { "Reals" }))
    .collect();
  let mixed = program.integer.contains(&true)
    && (program.integer.contains(&false)
      || rows.iter().chain(&b).any(contains_real));
  let solve = |c: Vec<Expr>| {
    crate::quietly(|| {
      linear_programming_ast(&[
        Expr::List(c.into()),
        Expr::List(rows.clone().into()),
        Expr::List(b.clone().into()),
        Expr::List(free.clone().into()),
        Expr::List(domains.clone().into()),
      ])
    })
  };
  let result = solve(program.c.clone())?;
  let mut point = match &result {
    Expr::List(point) => point.to_vec(),
    // Numbers beyond the simplex are left alone; else there is no solution.
    _ if program
      .c
      .iter()
      .chain(&rows)
      .chain(&b)
      .all(is_rational_data) =>
    {
      vec![id_expr("Indeterminate"); n]
    }
    _ => return call(),
  };
  let undecided =
    |p: &[Expr]| matches!(p, [Expr::Identifier(s), ..] if s == "Indeterminate");
  let mut minimum = None;
  if undecided(&point) {
    // Without an objective only an empty set of points has no solution.
    let feasible = solve(vec![Expr::Integer(0); n])?;
    let empty = !matches!(&feasible, Expr::List(p) if !undecided(p));
    crate::emit_message(if empty {
      "LinearOptimization::nsolc: There are no points that satisfy the constraints."
    } else {
      "LinearOptimization::ubnd: The problem is unbounded."
    });
    minimum = Some(infinity(if empty { 1 } else { -1 })?);
  } else if mixed {
    crate::emit_message(
      "LinearOptimization::lpip: Warning: integer linear programming will use a machine-precision approximation of the inputs.",
    );
    for (value, integer) in point.iter_mut().zip(&program.integer) {
      if !integer {
        *value = crate::evaluator::evaluate_function_call_ast(
          "N",
          std::slice::from_ref(value),
        )?;
      }
    }
  }
  let rules = || {
    Expr::List(
      program
        .vars
        .iter()
        .zip(&point)
        .map(|(v, x)| rule_expr(v.clone(), x.clone()))
        .collect::<Vec<_>>()
        .into(),
    )
  };
  let vector = || Expr::List(point.clone().into());
  let value = |name: &Expr| -> Result<Option<Expr>, InterpreterError> {
    let Expr::String(text) = name else {
      return Ok(None);
    };
    Ok(Some(match text.as_str() {
      "PrimalMinimizer" | "PrimalMinimizerVector" => vector(),
      "PrimalMinimizerRules" if !program.vars.is_empty() => rules(),
      "PrimalMinimumValue" | "DualMaximumValue" => {
        if let Some(m) = &minimum {
          m.clone()
        } else {
          let mut terms = vec![program.constant.clone()];
          terms.extend(
            program
              .c
              .iter()
              .zip(&point)
              .map(|(c, x)| times2(c.clone(), x.clone())),
          );
          crate::evaluator::evaluate_expr_to_expr(&plus(terms))?
        }
      }
      "DualityGap" if minimum.is_none() => Expr::Integer(0),
      "DualMaximizer"
      | "DualityGap"
      | "Slack"
      | "ConstraintSensitivity"
      | "ObjectiveVector"
      | "ConicOptimizationSensitivity"
      | "ObjectiveFunction"
      | "PrimalMinimizerRules" => return Ok(None),
      _ => {
        crate::emit_message(&format!(
          "LinearOptimization::bdprop: {text} is not a solution property"
        ));
        crate::helpers::call("Missing", vec![str_expr("Unknown"), name.clone()])
      }
    }))
  };
  match property {
    None if program.vars.is_empty() => Ok(vector()),
    None => Ok(rules()),
    Some(Expr::List(names)) => {
      let values: Option<Vec<Expr>> =
        names.iter().map(value).collect::<Result<_, _>>()?;
      values.map_or_else(call, |v| Ok(Expr::List(v.into())))
    }
    Some(name) => value(name)?.map_or_else(call, Ok),
  }
}

/// A linear program with free variables: minimize `c.x + constant` subject
/// to the rows, whose right sides are `{value, sign}` as `LinearProgramming`
/// reads them. The matrix forms have no names for the variables.
struct Program {
  c: Vec<Expr>,
  constant: Expr,
  rows: Vec<Expr>,
  b: Vec<Expr>,
  vars: Vec<Expr>,
  integer: Vec<bool>,
}

fn densified(e: &Expr) -> Expr {
  crate::functions::list_helpers_ast::densify_sparse_array(e)
    .unwrap_or_else(|| e.clone())
}

fn is_rational_data(e: &Expr) -> bool {
  match e {
    Expr::List(items) => items.iter().all(is_rational_data),
    _ => expr_to_rat(e).is_some(),
  }
}

fn contains_real(e: &Expr) -> bool {
  match e {
    Expr::Real(_) => true,
    Expr::List(items) => items.iter().any(contains_real),
    _ => false,
  }
}

/// `LinearOptimization[c, {a, b}]` with `a.x + b >= 0`, and a pair with
/// `aeq.x + beq == 0`.
fn matrix_program(c: &Expr, pairs: &[Expr]) -> Option<Program> {
  let c = densified(c);
  let Expr::List(ref c) = c else {
    return None;
  };
  if c.is_empty() || !(1..=2).contains(&pairs.len()) {
    return None;
  }
  let mut rows = Vec::new();
  let mut b = Vec::new();
  for (pair, sign) in pairs.iter().zip([1, 0]) {
    let Expr::List(pair) = pair else { return None };
    let [matrix, vector] = pair.as_slice() else {
      return None;
    };
    // `{matrix, vector}` with as many rows as entries.
    let (Expr::List(ref m), Expr::List(ref v)) =
      (densified(matrix), densified(vector))
    else {
      return None;
    };
    if m.len() != v.len() {
      return None;
    }
    rows.extend(m.iter().cloned());
    for value in v {
      let opposite = crate::functions::math_ast::times_ast(&[
        Expr::Integer(-1),
        value.clone(),
      ])
      .ok()?;
      b.push(Expr::List(vec![opposite, Expr::Integer(sign)].into()));
    }
  }
  (!rows.is_empty()).then(|| Program {
    c: c.to_vec(),
    constant: Expr::Integer(0),
    integer: vec![false; c.len()],
    rows,
    b,
    vars: Vec::new(),
  })
}

/// The coefficients of `vars` in `e` and its constant, when it is linear
/// with numeric coefficients.
fn linear_form(e: &Expr, vars: &[Expr]) -> Option<(Vec<Expr>, Expr)> {
  let zeros: Vec<Expr> = vars
    .iter()
    .map(|v| rule_expr(v.clone(), Expr::Integer(0)))
    .collect();
  let numeric =
    |e: Expr| crate::functions::predicate_ast::is_numeric_q(&e).then_some(e);
  let eval = |name: &str, args: &[Expr]| {
    crate::evaluator::evaluate_function_call_ast(name, args).ok()
  };
  let coefficients = vars
    .iter()
    .map(|v| numeric(eval("D", &[e.clone(), v.clone()])?))
    .collect::<Option<Vec<_>>>()?;
  let constant =
    numeric(eval("ReplaceAll", &[e.clone(), Expr::List(zeros.into())])?)?;
  Some((coefficients, constant))
}

/// `LinearOptimization[f, constraints, vars]`, the variables possibly as
/// `Element[x, Integers]`.
fn symbolic_program(
  f: &Expr,
  constraints: &Expr,
  vars: &Expr,
  whole: &[Expr],
) -> Option<Program> {
  let specs: Vec<Expr> = match vars {
    Expr::List(items) => items.to_vec(),
    other => vec![other.clone()],
  };
  let mut names = Vec::new();
  let mut integer = Vec::new();
  for spec in specs {
    let (variables, whole_numbers) = match &spec {
      Expr::FunctionCall { name, args }
        if name == "Element" && args.len() == 2 =>
      {
        let whole_numbers = match &args[1] {
          Expr::Identifier(d) if d == "Integers" => true,
          Expr::Identifier(d) if d == "Reals" => false,
          _ => return None,
        };
        let variables = match &args[0] {
          Expr::FunctionCall { name, args } if name == "Alternatives" => {
            args.to_vec()
          }
          Expr::BinaryOp {
            op: BinaryOperator::Alternatives,
            left,
            right,
          } => {
            let mut parts = vec![right.as_ref().clone()];
            let mut rest = left.as_ref().clone();
            while let Expr::BinaryOp {
              op: BinaryOperator::Alternatives,
              left,
              right,
            } = &rest
            {
              parts.push(right.as_ref().clone());
              rest = left.as_ref().clone();
            }
            parts.push(rest);
            parts.reverse();
            parts
          }
          Expr::List(items) => items.to_vec(),
          one => vec![one.clone()],
        };
        (variables, whole_numbers)
      }
      _ => (vec![spec.clone()], false),
    };
    for v in variables {
      if crate::functions::predicate_ast::is_numeric_q(&v)
        || matches!(v, Expr::String(_) | Expr::List(_))
      {
        return None;
      }
      names.push(v);
      integer.push(whole_numbers);
    }
  }
  if names.is_empty() {
    return None;
  }
  let Some((c, constant)) = linear_form(f, &names) else {
    use crate::syntax::MessagePiece::{Expr as Shown, Text};
    crate::emit_message(&crate::syntax::format_message_pieces(&[
      Text("LinearOptimization::linobj: The objective function ".into()),
      Shown(f),
      Text(" is not a numeric-valued linear function of the variables ".into()),
      Shown(whole.get(2).unwrap_or(vars)),
      Text(".".into()),
    ]));
    return None;
  };
  let mut rows = Vec::new();
  let mut b = Vec::new();
  let mut open = vec![constraints.clone()];
  while let Some(constraint) = open.pop() {
    match &constraint {
      Expr::List(items) => open.extend(items.iter().rev().cloned()),
      Expr::FunctionCall { name, args } if name == "And" => {
        open.extend(args.iter().rev().cloned());
      }
      Expr::Identifier(t) if t == "True" => {}
      Expr::Comparison {
        operands,
        operators,
      } => {
        for (pair, op) in operands.windows(2).zip(operators) {
          let sign = match op {
            ComparisonOp::GreaterEqual | ComparisonOp::Greater => 1,
            ComparisonOp::LessEqual | ComparisonOp::Less => -1,
            ComparisonOp::Equal => 0,
            _ => return None,
          };
          let difference = minus2(pair[0].clone(), pair[1].clone());
          let (row, constant) = linear_form(&difference, &names)?;
          let value = crate::functions::math_ast::times_ast(&[
            Expr::Integer(-1),
            constant,
          ])
          .ok()?;
          rows.push(Expr::List(row.into()));
          b.push(Expr::List(vec![value, Expr::Integer(sign)].into()));
        }
      }
      _ => return None,
    }
  }
  Some(Program {
    c,
    constant,
    rows,
    b,
    vars: names,
    integer,
  })
}

/// DualLinearProgramming[c, m, b, l] — `{x, y, z, w}`: `x` solves the
/// primal `LinearProgramming[c, m, b, l]`, and `y`, `z`, `w` the dual
/// problem, maximize `b.y + l.z - u.w` subject to `y.m + z - w == c`, where
/// `y[[i]]` is non-negative for a `>=` row, non-positive for a `<=` row and
/// free for an `==` row, and `z[[j]]` (`w[[j]]`) is non-negative when the
/// variable has a finite lower (upper) bound and zero otherwise. The dual is
/// solved by the same simplex as the primal. `Method -> "InteriorPoint"`
/// gives machine numbers.
pub fn dual_linear_programming_ast(
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  let held = || Ok(unevaluated("DualLinearProgramming", args));
  let (positional, options): (Vec<&Expr>, Vec<&Expr>) =
    args.iter().partition(|a| !matches!(a, Expr::Rule { .. }));
  if !(3..=4).contains(&positional.len()) {
    return held();
  }
  let dense: Vec<Expr> = positional
    .iter()
    .map(|a| {
      crate::functions::list_helpers_ast::densify_sparse_array(a)
        .unwrap_or_else(|| (*a).clone())
    })
    .collect();
  let (Expr::List(c), Expr::List(m), Expr::List(b)) =
    (&dense[0], &dense[1], &dense[2])
  else {
    return held();
  };
  let (n, k) = (c.len(), m.len());
  if n == 0 || k == 0 || b.len() != k {
    return held();
  }
  let Ok(bounds) = (match dense.get(3) {
    Some(l) => parse_bounds(l, n),
    None => Ok(vec![(Bound::Finite(Rat::zero()), Bound::PosInf); n]),
  }) else {
    return held();
  };
  let x = linear_programming_ast(&dense)?;
  if !matches!(&x, Expr::List(_)) {
    return held();
  }

  let infinity = Expr::Identifier("Infinity".to_string());
  let neg_infinity = call("DirectedInfinity", vec![Expr::Integer(-1)]);
  let zero = Expr::Integer(0);
  let negate = |e: &Expr| call("Times", vec![Expr::Integer(-1), e.clone()]);
  let pair =
    |lo: &Expr, hi: &Expr| Expr::List(vec![lo.clone(), hi.clone()].into());
  let mut objective: Vec<Expr> = Vec::with_capacity(k + 2 * n);
  let mut var_bounds: Vec<Expr> = Vec::with_capacity(k + 2 * n);
  for item in b {
    let (value, sign) = match item {
      Expr::List(p) if p.len() == 2 => match expr_to_rat(&p[1]) {
        Some(s) => (p[0].clone(), s),
        None => return held(),
      },
      v => (v.clone(), Rat::one()),
    };
    objective.push(negate(&value));
    var_bounds.push(if sign.is_zero() {
      pair(&neg_infinity, &infinity)
    } else if sign.is_negative() {
      pair(&neg_infinity, &zero)
    } else {
      pair(&zero, &infinity)
    });
  }
  for (lo, _) in &bounds {
    if let Bound::Finite(r) = lo {
      objective.push(r.neg().to_expr());
      var_bounds.push(pair(&zero, &infinity));
    } else {
      objective.push(zero.clone());
      var_bounds.push(pair(&zero, &zero));
    }
  }
  for (_, hi) in &bounds {
    if let Bound::Finite(r) = hi {
      objective.push(r.to_expr());
      var_bounds.push(pair(&zero, &infinity));
    } else {
      objective.push(zero.clone());
      var_bounds.push(pair(&zero, &zero));
    }
  }
  // One equality row per primal variable: column j of m, then +z_j, -w_j.
  let mut rows: Vec<Expr> = Vec::with_capacity(n);
  for j in 0..n {
    let mut row: Vec<Expr> = Vec::with_capacity(k + 2 * n);
    for r in m {
      let Expr::List(entries) = r else {
        return held();
      };
      let Some(e) = entries.get(j) else {
        return held();
      };
      row.push(e.clone());
    }
    row.extend((0..n).map(|i| Expr::Integer(i128::from(i == j))));
    row.extend((0..n).map(|i| Expr::Integer(-i128::from(i == j))));
    rows.push(Expr::List(row.into()));
  }
  let rhs: Vec<Expr> = c.iter().map(|cj| pair(cj, &Expr::Integer(0))).collect();
  let evaluated = |e: Expr| crate::evaluator::evaluate_expr_to_expr(&e);
  let dual = linear_programming_ast(&[
    evaluated(Expr::List(objective.into()))?,
    Expr::List(rows.into()),
    Expr::List(rhs.into()),
    evaluated(Expr::List(var_bounds.into()))?,
  ])?;
  let Expr::List(ref dual) = dual else {
    return held();
  };
  let result = Expr::List(
    vec![
      x,
      Expr::List(dual[..k].to_vec().into()),
      Expr::List(dual[k..k + n].to_vec().into()),
      Expr::List(dual[k + n..].to_vec().into()),
    ]
    .into(),
  );
  let interior_point = options.iter().any(|o| {
    matches!(o, Expr::Rule { pattern, replacement }
      if matches!(pattern.as_ref(), Expr::Identifier(p) if p == "Method")
        && matches!(replacement.as_ref(), Expr::String(s) if s == "InteriorPoint"))
  });
  if interior_point {
    // Its interior-point solution of an exact problem is a machine one.
    let exact = |e: &Expr| !crate::syntax::contains_inexact(e);
    if dense.iter().take(3).all(exact) {
      crate::emit_message(
        "DualLinearProgramming::lpipp: Warning: Method -> InteriorPoint \
         specified for non-machine-precision problem. A machine-precision \
         result will be given. If a non-machine-precision result is needed, \
         set the option to Method -> Simplex.",
      );
    }
    return crate::evaluator::evaluate_expr_to_expr(&call("N", vec![result]));
  }
  Ok(result)
}
