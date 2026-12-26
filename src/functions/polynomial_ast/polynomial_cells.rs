//! Cylindrical algebraic decomposition of polynomial inequalities in several
//! real variables.
//!
//! The polynomials of the formula are projected variable by variable
//! (coefficients, discriminants, resultants). Lifting then cuts the line of
//! each variable at the real roots over the cell below it, and the formula is
//! decided at one sample point per cell. Neighboring cells are joined where
//! one description covers both.

use super::real_cells::{Formula, Parser};
use super::*;
use crate::functions::math_ast::try_eval_to_f64;
use crate::helpers::{call, call1, id_expr, minus2, plus2, pow2, times2};

const MOST_POLYNOMIALS: usize = 14;

/// A polynomial as its coefficients in one variable, lowest first.
type Coefficients = Vec<Expr>;

/// A polynomial for numeric sampling: exponents and factor of each term.
type Terms = Vec<(Vec<i32>, f64)>;

/// One end of an interval, and whether it belongs to it.
#[derive(Clone)]
struct End {
  at: Expr,
  /// The polynomial of the level that vanishes there.
  from: usize,
  closed: bool,
}

#[derive(Clone)]
enum Span {
  Point(Expr),
  Interval(Option<End>, Option<End>),
}

/// A range of one variable with what holds for the later ones over it.
#[derive(Clone)]
struct Piece {
  span: Span,
  /// A value inside the span.
  sample: f64,
  /// `None` after the last variable.
  then: Option<Vec<Piece>>,
}

fn eval(name: &str, args: &[Expr]) -> Option<Expr> {
  crate::quietly(|| {
    crate::evaluator::evaluate_expr_to_expr(&call(name, args.to_vec()))
  })
  .ok()
}

fn evaluated(e: &Expr) -> Option<Expr> {
  crate::evaluator::evaluate_expr_to_expr(e).ok()
}

fn close(a: f64, b: f64) -> bool {
  (a - b).abs() <= 1e-9 * (1.0 + a.abs().max(b.abs()))
}

fn mentions(e: &Expr, var: &str) -> bool {
  !crate::functions::calculus_ast::is_constant_wrt(e, var)
}

struct Decomposition<'a> {
  vars: &'a [String],
  /// The polynomials whose last variable is `vars[level]`.
  levels: Vec<Vec<Coefficients>>,
  atoms: Vec<(Terms, CompOp)>,
  formula: Formula,
  /// Whether the formula holds the first variable only in even powers.
  even: bool,
}

/// Replaces every comparison holding an `Abs` by its two sign cases.
fn split_absolute_values(
  formula: Formula,
  atoms: &mut Vec<(Expr, CompOp)>,
) -> Formula {
  let mut all = |fs: Vec<Formula>| {
    fs.into_iter()
      .map(|f| split_absolute_values(f, atoms))
      .collect::<Vec<_>>()
  };
  match formula {
    Formula::Const(b) => Formula::Const(b),
    Formula::And(fs) => Formula::And(all(fs)),
    Formula::Or(fs) => Formula::Or(all(fs)),
    Formula::Xor(fs) => Formula::Xor(all(fs)),
    Formula::Nand(fs) => Formula::Nand(all(fs)),
    Formula::Nor(fs) => Formula::Nor(all(fs)),
    Formula::Equivalent(fs) => Formula::Equivalent(all(fs)),
    Formula::Not(f) => Formula::Not(Box::new(split_absolute_values(*f, atoms))),
    Formula::Implies(a, b) => Formula::Implies(
      Box::new(split_absolute_values(*a, atoms)),
      Box::new(split_absolute_values(*b, atoms)),
    ),
    Formula::Atom(i) => {
      let (diff, op) = atoms[i].clone();
      let Some(inner) = first_absolute_value(&diff) else {
        return Formula::Atom(i);
      };
      let abs = call1("Abs", inner.clone());
      // Both cases stand in for the comparison, which no longer counts.
      atoms[i].0 = Expr::Integer(1);
      let mut case = |value: Expr, side: CompOp| {
        let rule = Expr::Rule {
          pattern: Box::new(abs.clone()),
          replacement: Box::new(value),
        };
        let replaced = eval("ReplaceAll", &[diff.clone(), rule])
          .unwrap_or_else(|| diff.clone());
        atoms.push((inner.clone(), side));
        atoms.push((replaced, op));
        let side = Formula::Atom(atoms.len() - 2);
        let rest = split_absolute_values(Formula::Atom(atoms.len() - 1), atoms);
        Formula::And(vec![side, rest])
      };
      Formula::Or(vec![
        case(inner.clone(), CompOp::GreaterEqual),
        case(times2(Expr::Integer(-1), inner.clone()), CompOp::Less),
      ])
    }
  }
}

fn first_absolute_value(e: &Expr) -> Option<Expr> {
  match e {
    Expr::FunctionCall { name, args } => {
      if name == "Abs" && args.len() == 1 {
        return Some(args[0].clone());
      }
      args.iter().find_map(first_absolute_value)
    }
    Expr::BinaryOp { left, right, .. } => {
      first_absolute_value(left).or_else(|| first_absolute_value(right))
    }
    Expr::UnaryOp { operand, .. } => first_absolute_value(operand),
    _ => None,
  }
}

/// Clears the denominator `q` of `p/q op 0`: `p q op 0 && q != 0`. The
/// polynomials whose signs decide the comparisons go into `parts`.
fn clear_denominators(
  formula: Formula,
  atoms: &mut Vec<(Expr, CompOp)>,
  parts: &mut Vec<Expr>,
) -> Option<Formula> {
  let given = atoms.len();
  let mut poles = vec![None; given];
  for (i, slot) in poles.iter_mut().enumerate() {
    let together = eval("Together", std::slice::from_ref(&atoms[i].0))?;
    let (p, q) = super::together::extract_num_den(&together);
    if try_eval_to_f64(&q).is_none() {
      parts.push(p.clone());
      atoms[i].0 = times2(p, q.clone());
      atoms.push((q, CompOp::NotEqual));
      *slot = Some(atoms.len() - 1);
    } else {
      parts.push(together.clone());
      atoms[i].0 = together;
    }
  }
  if poles.iter().all(Option::is_none) {
    return Some(formula);
  }
  // Only a positive use keeps its meaning when it fails at the pole.
  fn guarded(f: Formula, poles: &[Option<usize>]) -> Option<Formula> {
    let all = |fs: Vec<Formula>| {
      fs.into_iter()
        .map(|f| guarded(f, poles))
        .collect::<Option<Vec<_>>>()
    };
    Some(match f {
      Formula::Atom(i) => match poles.get(i).copied().flatten() {
        Some(q) => Formula::And(vec![Formula::Atom(i), Formula::Atom(q)]),
        None => Formula::Atom(i),
      },
      Formula::Const(b) => Formula::Const(b),
      Formula::And(fs) => Formula::And(all(fs)?),
      Formula::Or(fs) => Formula::Or(all(fs)?),
      _ => return None,
    })
  }
  guarded(formula, &poles)
}

/// The coefficients of `p` in `var`, lowest first.
fn coefficients(p: &Expr, var: &str) -> Option<Coefficients> {
  match eval("CoefficientList", &[p.clone(), id_expr(var)])? {
    Expr::List(ref items) if !items.is_empty() => Some(items.to_vec()),
    _ => None,
  }
}

fn terms_of(p: &Expr, vars: &[String]) -> Option<Terms> {
  let list = Expr::List(vars.iter().map(|v| id_expr(v)).collect());
  let rules = eval("CoefficientRules", &[p.clone(), list])?;
  let Expr::List(ref rules) = rules else {
    return None;
  };
  rules
    .iter()
    .map(|rule| {
      let Expr::Rule {
        pattern,
        replacement,
      } = rule
      else {
        return None;
      };
      let Expr::List(exponents) = pattern.as_ref() else {
        return None;
      };
      let exponents = exponents
        .iter()
        .map(|e| match e {
          Expr::Integer(n) => i32::try_from(*n).ok(),
          _ => None,
        })
        .collect::<Option<Vec<_>>>()?;
      Some((exponents, try_eval_to_f64(replacement)?))
    })
    .collect()
}

/// The sign of a polynomial at a sample point.
fn sign_at(terms: &Terms, sample: &[f64]) -> i8 {
  let (mut sum, mut size) = (0.0, 0.0);
  for (exponents, factor) in terms {
    let term = exponents
      .iter()
      .zip(sample)
      .fold(*factor, |acc, (n, x)| acc * x.powi(*n));
    sum += term;
    size += term.abs();
  }
  if sum.abs() <= 1e-10 * size {
    0
  } else if sum > 0.0 {
    1
  } else {
    -1
  }
}

/// The irreducible factors of `p` that hold a variable. Two factors whose
/// roots are opposite stay together, as `y^2 - x^2`.
fn factors_of(p: &Expr, vars: &[String]) -> Option<Vec<Expr>> {
  let list = eval("FactorList", std::slice::from_ref(p))?;
  let Expr::List(ref pairs) = list else {
    return None;
  };
  let mut factors: Vec<Expr> = Vec::new();
  for pair in pairs {
    let Expr::List(pair) = pair else {
      return None;
    };
    if vars.iter().any(|v| mentions(&pair[0], v)) {
      factors.push(pair[0].clone());
    }
  }
  let mut out: Vec<Expr> = Vec::new();
  'factors: for factor in factors {
    if let Some(var) = last_variable(&factor, vars)
      && let Some(root) = linear_root(&factor, var)
      && try_eval_to_f64(&root).is_none()
    {
      for other in &mut out {
        if last_variable(other, vars) == Some(var)
          && let Some(opposite) = linear_root(other, var)
          && let Some(Expr::Integer(0)) =
            eval("Together", &[plus2(root.clone(), opposite)])
        {
          *other = eval("Expand", &[times2(other.clone(), factor)])?;
          continue 'factors;
        }
      }
    }
    out.push(factor);
  }
  Some(out)
}

fn last_variable<'a>(p: &Expr, vars: &'a [String]) -> Option<&'a str> {
  vars
    .iter()
    .rev()
    .find(|v| mentions(p, v))
    .map(String::as_str)
}

fn linear_root(p: &Expr, var: &str) -> Option<Expr> {
  let [c0, c1] = <[Expr; 2]>::try_from(coefficients(p, var)?).ok()?;
  eval("Together", &[negated_quotient(&c0, &c1)])
}

fn negated_quotient(a: &Expr, b: &Expr) -> Expr {
  times2(
    Expr::Integer(-1),
    times2(a.clone(), pow2(b.clone(), Expr::Integer(-1))),
  )
}

/// Files the factors of `p` under their last variable, each once.
fn file_factors(
  p: &Expr,
  vars: &[String],
  levels: &mut [Vec<Expr>],
) -> Option<()> {
  for factor in factors_of(p, vars)? {
    let var = last_variable(&factor, vars)?;
    let level = vars.iter().position(|v| v == var)?;
    let known = levels[level].iter().any(|q| {
      [
        plus2(factor.clone(), q.clone()),
        minus2(factor.clone(), q.clone()),
      ]
      .into_iter()
      .any(|e| matches!(eval("Expand", &[e]), Some(Expr::Integer(0))))
    });
    if !known {
      levels[level].push(factor);
    }
    if levels[level].len() > MOST_POLYNOMIALS {
      return None;
    }
  }
  Some(())
}

/// Whether the roots of a polynomial with these coefficients are written
/// down directly: degree one, two, or `a y^n + b` for an even `n`.
fn has_plain_roots(c: &Coefficients) -> bool {
  let n = c.len() - 1;
  n <= 2
    || (n.is_multiple_of(2)
      && c[1..n].iter().all(|c| matches!(c, Expr::Integer(0))))
}

/// `e` as one fraction, with an expanded numerator over a constant.
fn over_constant(e: &Expr) -> Option<Expr> {
  let together = eval("Together", std::slice::from_ref(e))?;
  let (p, q) = super::together::extract_num_den(&together);
  if try_eval_to_f64(&q).is_none() {
    return Some(together);
  }
  let p = eval("Expand", &[p])?;
  evaluated(&times2(p, pow2(q, Expr::Integer(-1))))
}

impl Decomposition<'_> {
  /// The real roots of `c` over a cell, in increasing order. `at` holds the
  /// exact value of every earlier variable that is fixed there.
  fn roots(
    &self,
    c: &Coefficients,
    at: &[(String, Expr)],
    sample: &[f64],
  ) -> Option<Vec<(f64, Expr)>> {
    let mut exact = Vec::new();
    let mut values = Vec::new();
    for c in c {
      let mut e = c.clone();
      for (var, value) in at {
        e = crate::syntax::substitute_variable(&e, var, value);
      }
      let mut number = c.clone();
      for (var, x) in self.vars.iter().zip(sample) {
        number =
          crate::syntax::substitute_variable(&number, var, &Expr::Real(*x));
      }
      let number = try_eval_to_f64(&evaluated(&number)?)?;
      let zero = number.abs() <= 1e-9;
      values.push(if zero { 0.0 } else { number });
      // A coefficient that still varies over the cell keeps its form.
      let e = evaluated(&e)?;
      let fixed = !self.vars.iter().any(|v| mentions(&e, v));
      exact.push(if zero && fixed { Expr::Integer(0) } else { e });
    }
    while values.last() == Some(&0.0) {
      values.pop();
      exact.pop();
    }
    let int = Expr::Integer;
    match exact.as_slice() {
      [] | [_] => Some(Vec::new()),
      [c0, c1] => {
        let root = over_constant(&negated_quotient(c0, c1))?;
        Some(vec![(-values[0] / values[1], root)])
      }
      [c0, c1, c2] if !matches!(c1, Expr::Integer(0)) => {
        let (a, b, c) = (values[2], values[1], values[0]);
        let disc = b * b - 4.0 * a * c;
        let small = 1e-9 * (b * b + (4.0 * a * c).abs());
        if disc < -small {
          return Some(Vec::new());
        }
        let center = eval(
          "Expand",
          &[negated_quotient(c1, &times2(int(2), c2.clone()))],
        )?;
        if disc <= small {
          return Some(vec![(-b / (2.0 * a), center)]);
        }
        let square = minus2(
          pow2(c1.clone(), int(2)),
          times2(int(4), times2(c0.clone(), c2.clone())),
        );
        // The content comes out of the root, and a symbolic leading
        // coefficient stays under the root.
        let distance = if try_eval_to_f64(c2).is_some() {
          let parts = eval("FactorTermsList", &[square])?;
          let Expr::List(ref parts) = parts else {
            return None;
          };
          // The content keeps the root real.
          let sign = if parts.first().and_then(try_eval_to_f64)? < 0.0 {
            -1
          } else {
            1
          };
          let half = || crate::functions::math_ast::make_rational(1, 2);
          let root = parts
            .iter()
            .map(|part| eval("Expand", &[times2(int(sign), part.clone())]))
            .collect::<Option<Vec<_>>>()?
            .into_iter()
            .map(|part| pow2(part, half()))
            .reduce(times2)?;
          times2(
            root,
            pow2(times2(int(2), call1("Abs", c2.clone())), int(-1)),
          )
        } else {
          let ratio =
            eval("Together", &[times2(square, pow2(c2.clone(), int(-2)))])?;
          times2(
            pow2(ratio, crate::functions::math_ast::make_rational(1, 2)),
            crate::functions::math_ast::make_rational(1, 2),
          )
        };
        let half = disc.sqrt() / (2.0 * a).abs();
        let middle = -b / (2.0 * a);
        Some(vec![
          (
            middle - half,
            evaluated(&minus2(center.clone(), distance.clone()))?,
          ),
          (middle + half, evaluated(&plus2(center, distance))?),
        ])
      }
      [c0, middle @ .., last] => {
        let n = middle.len() + 1;
        if n % 2 == 1 || middle.iter().any(|c| !matches!(c, Expr::Integer(0))) {
          return None;
        }
        let power = -values[0] / values[n];
        if power < 0.0 {
          return Some(Vec::new());
        }
        if power == 0.0 {
          return Some(vec![(0.0, int(0))]);
        }
        let ratio = over_constant(&negated_quotient(c0, last))?;
        let (p, q) = super::together::extract_num_den(&ratio);
        let root = |e: Expr| {
          pow2(e, crate::functions::math_ast::make_rational(1, n as i128))
        };
        let positive = if try_eval_to_f64(&q).is_some() {
          let p = eval("Expand", &[p])?;
          times2(root(p), pow2(root(q), int(-1)))
        } else {
          root(ratio)
        };
        let positive = evaluated(&positive)?;
        let negative = evaluated(&times2(int(-1), positive.clone()))?;
        let x = power.powf(1.0 / n as f64);
        Some(vec![(-x, negative), (x, positive)])
      }
    }
  }

  /// What holds for the variables from `sample.len()` on over a cell.
  fn lift(
    &self,
    at: &mut Vec<(String, Expr)>,
    sample: &mut Vec<f64>,
  ) -> Option<Vec<Piece>> {
    let level = sample.len();
    let var = &self.vars[level];
    let mut roots: Vec<(f64, Expr, usize)> = Vec::new();
    for (from, c) in self.levels[level].iter().enumerate() {
      let found = if level == 0 {
        constant_roots(c, var)?
      } else {
        self.roots(c, at, sample)?
      };
      for (x, e) in found {
        if !roots.iter().any(|(y, ..)| close(x, *y)) {
          roots.push((x, e, from));
        }
      }
    }
    roots.sort_by(|a, b| a.0.total_cmp(&b.0));
    let last = level + 1 == self.vars.len();
    let mut cells: Vec<(Option<usize>, f64)> = Vec::new();
    for i in 0..=roots.len() {
      let before = i.checked_sub(1).map(|i| roots[i].0);
      let after = roots.get(i).map(|r| r.0);
      // Off the middle, where nothing vanishes by accident.
      let inside = match (before, after) {
        (None, None) => 0.3719,
        (None, Some(b)) => b.floor() - 1.0719,
        (Some(a), None) => a.ceil() + 1.0719,
        (Some(a), Some(b)) => a + 0.4619 * (b - a),
      };
      cells.push((None, inside));
      if let Some(b) = after {
        cells.push((Some(i), b));
      }
    }
    let mut pieces: Vec<Option<Piece>> = Vec::new();
    for (i, (root, x)) in cells.iter().enumerate() {
      sample.push(*x);
      if let Some(r) = root {
        at.push((var.clone(), roots[*r].1.clone()));
      }
      let then = if last {
        self.holds(sample).then_some(None)
      } else {
        let found = self.lift(at, sample)?;
        (!found.is_empty()).then_some(Some(found))
      };
      if root.is_some() {
        at.pop();
      }
      sample.pop();
      pieces.push(then.map(|then| Piece {
        span: if let Some(r) = root {
          Span::Point(roots[*r].1.clone())
        } else {
          let end = |r: Option<usize>| {
            r.and_then(|r| roots.get(r)).map(|(_, at, from)| End {
              at: at.clone(),
              from: *from,
              closed: false,
            })
          };
          Span::Interval(end((i / 2).checked_sub(1)), end(Some(i / 2)))
        },
        sample: *x,
        then,
      }));
    }
    Some(self.joined(pieces, sample))
  }

  fn holds(&self, sample: &[f64]) -> bool {
    let truths: Vec<Option<bool>> = self
      .atoms
      .iter()
      .map(|(terms, op)| {
        let sign = sign_at(terms, sample);
        Some(match op {
          CompOp::Equal => sign == 0,
          CompOp::NotEqual => sign != 0,
          CompOp::Less => sign < 0,
          CompOp::LessEqual => sign <= 0,
          CompOp::Greater => sign > 0,
          CompOp::GreaterEqual => sign >= 0,
        })
      })
      .collect();
    self.formula.holds(&truths) == Some(true)
  }

  /// Joins neighboring cells that share a description. A point goes to the
  /// interval on its left when that one's description covers it, else to the
  /// one on its right.
  fn joined(
    &self,
    cells: Vec<Option<Piece>>,
    sample: &mut Vec<f64>,
  ) -> Vec<Piece> {
    let mut out: Vec<Piece> = Vec::new();
    // Whether the last piece reaches the current cell.
    let mut open = false;
    let mut cells = cells.into_iter().peekable();
    while let Some(cell) = cells.next() {
      let Some(mut cell) = cell else {
        open = false;
        continue;
      };
      let point = matches!(cell.span, Span::Point(_));
      // A formula in `x^2` is split over `x^2`, whose lower cell is on the
      // right of a negative `x`.
      let inward = self.even && sample.is_empty() && cell.sample < 0.0;
      if open && let Some(piece) = out.last_mut() {
        if point {
          sample.push(cell.sample);
          let covered = self.covers(
            piece.then.as_deref(),
            cell.then.as_deref(),
            sample,
          ) && !(inward
            && matches!(cells.peek(), Some(Some(next))
                if self.covers(next.then.as_deref(), cell.then.as_deref(), sample)));
          sample.pop();
          if covered && let Span::Interval(_, Some(upper)) = &mut piece.span {
            upper.closed = true;
            continue;
          }
        } else if let (Span::Interval(lower, upper), Span::Interval(_, end)) =
          (&mut piece.span, &cell.span)
          && upper.as_ref().is_some_and(|e| e.closed)
          && self.same(piece.then.as_deref(), cell.then.as_deref())
        {
          upper.clone_from(end);
          if lower.is_none() && upper.is_none() {
            piece.sample = 0.0;
          }
          continue;
        }
      }
      if point && let Some(Some(next)) = cells.peek_mut() {
        sample.push(cell.sample);
        let covered =
          self.covers(next.then.as_deref(), cell.then.as_deref(), sample);
        sample.pop();
        if covered && let Span::Interval(Some(lower), _) = &mut next.span {
          lower.closed = true;
          open = false;
          continue;
        }
      }
      open = matches!(cell.span, Span::Interval(..));
      if let Span::Interval(_, upper) = &mut cell.span
        && let Some(end) = upper
      {
        end.closed = false;
      }
      out.push(cell);
    }
    out
  }

  /// Whether two descriptions read the same.
  fn same(&self, a: Option<&[Piece]>, b: Option<&[Piece]>) -> bool {
    match (a, b) {
      (None, None) => true,
      (Some(a), Some(b)) => {
        let text = |pieces: &[Piece]| {
          crate::syntax::expr_to_string(&self.described(
            pieces,
            usize::MAX,
            false,
          ))
        };
        a.len() == b.len() && text(a) == text(b)
      }
      _ => false,
    }
  }

  /// Whether the description `general` over an interval also gives `special`
  /// at the sample on its border.
  fn covers(
    &self,
    general: Option<&[Piece]>,
    special: Option<&[Piece]>,
    sample: &mut Vec<f64>,
  ) -> bool {
    let (Some(general), Some(special)) = (general, special) else {
      return general.is_none() && special.is_none();
    };
    let last = sample.len() + 1 == self.vars.len();
    let below = sample.clone();
    let number = |e: &Expr| -> Option<f64> {
      let mut e = e.clone();
      for (var, x) in self.vars.iter().zip(&below) {
        e = crate::syntax::substitute_variable(&e, var, &Expr::Real(*x));
      }
      let value = crate::quietly(|| evaluated(&e))?;
      try_eval_to_f64(&value)
        .or_else(|| {
          // A radicand that vanishes there may come out slightly negative.
          let magnitude = try_eval_to_f64(&eval("Abs", &[value])?)?;
          (magnitude < 1e-7).then_some(0.0)
        })
        .filter(|x| x.is_finite())
    };
    let near = |a: f64, b: f64| (a - b).abs() <= 1e-7 * (1.0 + b.abs());
    // The spans at the border: values with whether each end is included.
    type Ends = (Option<(f64, bool)>, Option<(f64, bool)>);
    let ends = |span: &Span| -> Option<Ends> {
      Some(match span {
        Span::Point(p) => {
          let x = number(p)?;
          (Some((x, true)), Some((x, true)))
        }
        Span::Interval(a, b) => {
          let end = |e: &Option<End>| match e {
            None => Some(None),
            Some(e) => Some(Some((number(&e.at)?, e.closed))),
          };
          (end(a)?, end(b)?)
        }
      })
    };
    let mut at_border: Vec<(Ends, &Piece)> = Vec::new();
    let mut before: Option<usize> = None;
    for piece in general {
      let Some(mut found) = ends(&piece.span) else {
        return false;
      };
      if let (Span::Interval(..), (Some((a, x)), Some((b, y)))) =
        (&piece.span, found)
        && (near(a, b) || a > b)
      {
        if near(a, b) && x && y {
          // A closed interval whose ends meet is the point where they do:
          // `x <= y <= 1` at `x == 1` gives `y == 1`.
          found = (Some((a, true)), Some((a, true)));
        } else if last || x || y {
          // An interval shrunk to a point is another description, unless it
          // is open and drops out before the last variable.
          return false;
        } else {
          continue;
        }
      }
      if !last
        && matches!(piece.span, Span::Point(_))
        && at_border.last().is_some_and(|(before, p)| {
          matches!(p.span, Span::Point(_))
            && match (before.0, found.0) {
              (Some((a, _)), Some((b, _))) => near(a, b),
              _ => false,
            }
        })
      {
        continue;
      }
      // Two pieces that meet in a value they include are one there, such as
      // `y <= -Sqrt[x] || y >= Sqrt[x]` at 0.
      let (from, until) = match &piece.span {
        Span::Interval(a, b) => {
          (a.as_ref().map(|e| e.from), b.as_ref().map(|e| e.from))
        }
        Span::Point(_) => (None, None),
      };
      let ended = std::mem::replace(&mut before, until);
      if last
        && let Some((earlier, _)) = at_border.last_mut()
        && let (Some((b, y)), Some((a, x))) = (earlier.1, found.0)
        && near(a, b)
        && (x || y)
        && matches!(piece.span, Span::Interval(..))
      {
        let opposite = ended == from
          && from.is_some_and(|from| {
            let c = &self.levels[below.len()][from];
            c[1..c.len() - 1]
              .iter()
              .all(|c| matches!(c, Expr::Integer(0)))
          });
        if !opposite {
          return false;
        }
        earlier.1 = found.1;
        continue;
      }
      at_border.push((found, piece));
    }
    if at_border.len() != special.len() {
      return false;
    }
    for ((ours, piece), wanted) in at_border.iter().zip(special) {
      let Some(theirs) = ends(&wanted.span) else {
        return false;
      };
      let agree = |a: Option<(f64, bool)>, b: Option<(f64, bool)>| match (a, b)
      {
        (None, None) => true,
        (Some((a, x)), Some((b, y))) => near(a, b) && x == y,
        _ => false,
      };
      if !agree(ours.0, theirs.0) || !agree(ours.1, theirs.1) {
        return false;
      }
      sample.push(wanted.sample);
      let covered =
        self.covers(piece.then.as_deref(), wanted.then.as_deref(), sample);
      sample.pop();
      if !covered {
        return false;
      }
    }
    true
  }

  /// The pieces as a formula. `level` is their variable (`usize::MAX`
  /// numbers it from the end); `real` tells to state `Element[x, Reals]` for
  /// a variable without a condition.
  fn described(&self, pieces: &[Piece], level: usize, real: bool) -> Expr {
    fn depth(pieces: &[Piece]) -> usize {
      1 + pieces
        .first()
        .and_then(|p| p.then.as_deref())
        .map_or(0, depth)
    }
    let level = if level == usize::MAX {
      self.vars.len() - depth(pieces)
    } else {
      level
    };
    let var = id_expr(&self.vars[level]);
    let condition = |span: &Span| -> Option<Expr> {
      let compare =
        |name: &str, at: &Expr| call(name, vec![var.clone(), at.clone()]);
      Some(match span {
        Span::Point(p) => compare("Equal", p),
        Span::Interval(None, None) if real => {
          call("Element", vec![var.clone(), id_expr("Reals")])
        }
        Span::Interval(None, None) => return None,
        Span::Interval(Some(a), None) => {
          compare(if a.closed { "GreaterEqual" } else { "Greater" }, &a.at)
        }
        Span::Interval(None, Some(b)) => {
          compare(if b.closed { "LessEqual" } else { "Less" }, &b.at)
        }
        Span::Interval(Some(a), Some(b)) => {
          let op =
            |closed: bool| id_expr(if closed { "LessEqual" } else { "Less" });
          call(
            "Inequality",
            vec![
              a.at.clone(),
              op(a.closed),
              var.clone(),
              op(b.closed),
              b.at.clone(),
            ],
          )
        }
      })
    };
    let joined =
      |name: &str, mut parts: Vec<Expr>, none: &str| match parts.len() {
        0 => id_expr(none),
        1 => parts.remove(0),
        _ => call(name, parts),
      };
    let both = |first: Option<Expr>, rest: Option<Expr>| {
      let mut parts: Vec<Expr> = first.into_iter().collect();
      match rest {
        Some(Expr::FunctionCall { ref name, ref args }) if name == "And" => {
          parts.extend(args.iter().cloned());
        }
        Some(Expr::Identifier(ref t)) if t == "True" => {}
        Some(rest) => parts.push(rest),
        None => {}
      }
      joined("And", parts, "True")
    };
    // One equation shared by all pieces is stated once.
    if let [first, others @ ..] = pieces
      && !others.is_empty()
      && matches!(
        first.then.as_deref(),
        Some([Piece {
          span: Span::Point(_),
          then: None,
          ..
        }])
      )
      && others
        .iter()
        .all(|p| self.same(p.then.as_deref(), first.then.as_deref()))
    {
      let conditions =
        pieces.iter().filter_map(|p| condition(&p.span)).collect();
      let rest = first
        .then
        .as_ref()
        .map(|then| self.described(then, level + 1, real));
      return both(Some(joined("Or", conditions, "False")), rest);
    }
    let parts = pieces
      .iter()
      .map(|piece| {
        let rest = piece
          .then
          .as_ref()
          .map(|then| self.described(then, level + 1, real));
        both(condition(&piece.span), rest)
      })
      .collect();
    joined("Or", parts, "False")
  }
}

/// The real roots of a polynomial in the first variable.
fn constant_roots(c: &Coefficients, var: &str) -> Option<Vec<(f64, Expr)>> {
  let p = c
    .iter()
    .enumerate()
    .map(|(n, c)| {
      times2(c.clone(), pow2(id_expr(var), Expr::Integer(n as i128)))
    })
    .reduce(plus2)?;
  let roots = super::real_cells::rational_roots(&evaluated(&p)?, var)?;
  Some(roots.into_iter().map(|(x, e, _)| (x, e)).collect())
}

/// Whether a variable of the piece ranges over the whole line.
fn has_free_variable(piece: &Piece) -> bool {
  matches!(piece.span, Span::Interval(None, None))
    || piece
      .then
      .as_ref()
      .is_some_and(|then| then.iter().any(has_free_variable))
}

/// `formula` over real `vars` as cylindrical cells. `None` when it is not a
/// boolean combination of polynomial comparisons whose cell borders can be
/// written with square roots.
pub(super) fn cylindrical_cells(
  formula: &Expr,
  vars: &[String],
  real: bool,
) -> Option<Expr> {
  let (decomposition, pieces) = decomposed(formula, vars)?;
  if real && pieces.len() > 1 && pieces.iter().any(has_free_variable) {
    return None;
  }
  evaluated(&decomposition.described(&pieces, 0, real))
}

/// The limits of the iterated integrals over the region of `formula`: for
/// each cell of full dimension the range of every variable, in terms of the
/// ones before it.
pub fn iterated_ranges(
  formula: &Expr,
  vars: &[String],
) -> Option<Vec<Vec<(Expr, Expr)>>> {
  fn walk(
    pieces: &[Piece],
    path: &mut Vec<(Expr, Expr)>,
    out: &mut Vec<Vec<(Expr, Expr)>>,
  ) {
    for piece in pieces {
      let Span::Interval(lower, upper) = &piece.span else {
        continue;
      };
      let infinity = || id_expr("Infinity");
      path.push((
        lower.as_ref().map_or_else(
          || times2(Expr::Integer(-1), infinity()),
          |e| e.at.clone(),
        ),
        upper.as_ref().map_or_else(infinity, |e| e.at.clone()),
      ));
      match &piece.then {
        Some(then) => walk(then, path, out),
        None => out.push(path.clone()),
      }
      path.pop();
    }
  }
  let (_, pieces) = decomposed(formula, vars)?;
  let mut out = Vec::new();
  walk(&pieces, &mut Vec::new(), &mut out);
  Some(out)
}

fn decomposed<'a>(
  formula: &Expr,
  vars: &'a [String],
) -> Option<(Decomposition<'a>, Vec<Piece>)> {
  if vars.len() < 2 || vars.len() > 4 {
    return None;
  }
  let mut parser = Parser { atoms: Vec::new() };
  let tree = parser.parse(formula)?;
  let mut atoms = parser.atoms;
  if atoms.is_empty()
    || atoms.len() > 12
    || atoms
      .iter()
      .any(|(e, _)| crate::functions::math_ast::contains_inexact_real(e))
  {
    return None;
  }
  for (diff, _) in &mut atoms {
    *diff = evaluated(diff)?;
  }
  let tree = split_absolute_values(tree, &mut atoms);
  let given = atoms.len();
  let mut parts = Vec::new();
  let tree = clear_denominators(tree, &mut atoms, &mut parts)?;
  parts.extend(atoms[given..].iter().map(|(q, _)| q.clone()));
  let mut levels: Vec<Vec<Expr>> = vec![Vec::new(); vars.len()];
  let mut sampled = Vec::new();
  let variables = Expr::List(vars.iter().map(|v| id_expr(v)).collect());
  for (diff, op) in &atoms {
    let diff = eval("Expand", std::slice::from_ref(diff))?;
    if !matches!(
      eval("PolynomialQ", &[diff.clone(), variables.clone()]),
      Some(Expr::Identifier(ref t)) if t == "True"
    ) {
      return None;
    }
    sampled.push((terms_of(&diff, vars)?, *op));
  }
  for part in &parts {
    file_factors(part, vars, &mut levels)?;
  }
  let mut lists: Vec<Vec<Coefficients>> = vec![Vec::new(); vars.len()];
  for level in (0..vars.len()).rev() {
    let var = &vars[level];
    let polynomials = std::mem::take(&mut levels[level]);
    let list: Vec<Coefficients> = polynomials
      .iter()
      .map(|p| coefficients(p, var))
      .collect::<Option<_>>()?;
    if level > 0 {
      if !list.iter().all(has_plain_roots) {
        return None;
      }
      let mut projected = Vec::new();
      for (p, c) in polynomials.iter().zip(&list) {
        let (lead, lower) = c.split_last()?;
        projected.push(lead.clone());
        if try_eval_to_f64(lead).is_none() {
          projected.extend(lower.iter().cloned());
        }
        if c.len() > 2 {
          projected.push(eval("Discriminant", &[p.clone(), id_expr(var)])?);
        }
      }
      for (i, p) in polynomials.iter().enumerate() {
        for q in &polynomials[..i] {
          projected
            .push(eval("Resultant", &[p.clone(), q.clone(), id_expr(var)])?);
        }
      }
      for p in projected {
        if try_eval_to_f64(&p).is_none() {
          file_factors(&p, vars, &mut levels)?;
        }
      }
    }
    lists[level] = list;
  }
  let decomposition = Decomposition {
    vars,
    levels: lists,
    even: sampled
      .iter()
      .all(|(terms, _)| terms.iter().all(|(n, _)| n[0] % 2 == 0)),
    atoms: sampled,
    formula: tree,
  };
  let pieces = decomposition.lift(&mut Vec::new(), &mut Vec::new())?;
  Some((decomposition, pieces))
}
