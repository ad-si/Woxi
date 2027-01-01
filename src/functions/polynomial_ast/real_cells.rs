//! Decide a boolean combination of univariate real inequalities by sign
//! tests: the real roots and poles of every comparison (and the breakpoints
//! of the `Abs` terms in it) cut the line into open intervals and points, on
//! each of which every comparison keeps one truth value.
//!
//! `Reduce` presents the pieces where the formula holds as a disjunction of
//! intervals; `Probability` measures them under a distribution.

use super::*;
use crate::functions::math_ast::try_eval_to_f64;

/// A boolean formula over the comparison atoms.
pub(super) enum Formula {
  Const(bool),
  Atom(usize),
  And(Vec<Formula>),
  Or(Vec<Formula>),
  Not(Box<Formula>),
  Xor(Vec<Formula>),
  Nand(Vec<Formula>),
  Nor(Vec<Formula>),
  Implies(Box<Formula>, Box<Formula>),
  Equivalent(Vec<Formula>),
}

impl Formula {
  /// The truth of the formula; `None` is a comparison without a value (a
  /// pole, the logarithm of a negative number). Such a comparison does not
  /// hold and neither does its negation.
  pub(super) fn holds(&self, atoms: &[Option<bool>]) -> Option<bool> {
    let all = |fs: &[Formula]| {
      let mut undefined = false;
      for f in fs {
        match f.holds(atoms) {
          Some(false) => return Some(false),
          None => undefined = true,
          Some(true) => {}
        }
      }
      (!undefined).then_some(true)
    };
    let any = |fs: &[Formula]| {
      let mut undefined = false;
      for f in fs {
        match f.holds(atoms) {
          Some(true) => return Some(true),
          None => undefined = true,
          Some(false) => {}
        }
      }
      (!undefined).then_some(false)
    };
    let values = |fs: &[Formula]| -> Option<Vec<bool>> {
      fs.iter().map(|f| f.holds(atoms)).collect()
    };
    match self {
      Formula::Const(b) => Some(*b),
      Formula::Atom(i) => atoms[*i],
      Formula::And(fs) => all(fs),
      Formula::Or(fs) => any(fs),
      Formula::Not(f) => f.holds(atoms).map(|v| !v),
      Formula::Xor(fs) => {
        Some(values(fs)?.iter().filter(|v| **v).count() % 2 == 1)
      }
      Formula::Nand(fs) => all(fs).map(|v| !v),
      Formula::Nor(fs) => any(fs).map(|v| !v),
      Formula::Implies(a, b) => match (a.holds(atoms), b.holds(atoms)) {
        (Some(false), _) | (_, Some(true)) => Some(true),
        (Some(true), Some(false)) => Some(false),
        _ => None,
      },
      Formula::Equivalent(fs) => {
        let values = values(fs)?;
        Some(values.iter().all(|v| *v) || values.iter().all(|v| !*v))
      }
    }
  }
}

/// One comparison `diff op 0`, with the poles of `diff` and the conditions
/// under which it is real.
struct Atom {
  diff: Expr,
  op: CompOp,
  poles: Vec<f64>,
  requirements: Vec<(Expr, Requirement)>,
}

/// Where a function of a real argument `u` has a real value.
#[derive(Clone, Copy)]
enum Requirement {
  NonZero,
  NonNegative,
  Positive,
  /// `-1 <= u <= 1`
  ClosedUnit,
  /// `-1 < u < 1`
  OpenUnit,
  /// `u >= 1`
  AtLeastOne,
}

impl Requirement {
  fn met(self, u: f64) -> bool {
    match self {
      Requirement::NonZero => u != 0.0,
      Requirement::NonNegative => u >= 0.0,
      Requirement::Positive => u > 0.0,
      Requirement::ClosedUnit => (-1.0..=1.0).contains(&u),
      Requirement::OpenUnit => u > -1.0 && u < 1.0,
      Requirement::AtLeastOne => u >= 1.0,
    }
  }

  /// The values of `u` at which the requirement starts or stops holding.
  fn borders(self) -> &'static [i128] {
    match self {
      Requirement::NonZero
      | Requirement::NonNegative
      | Requirement::Positive => &[0],
      Requirement::ClosedUnit | Requirement::OpenUnit => &[-1, 1],
      Requirement::AtLeastOne => &[1],
    }
  }
}

/// The conditions under which the transcendental and algebraic functions in
/// `e` are real, innermost first. `None` when `e` holds a function of `var`
/// that isn't an elementary one.
fn requirements(
  e: &Expr,
  var: &str,
  out: &mut Vec<(Expr, Requirement)>,
) -> Option<()> {
  if crate::functions::calculus_ast::is_constant_wrt(e, var) {
    return Some(());
  }
  if let Some(radicand) = is_sqrt(e) {
    requirements(radicand, var, out)?;
    out.push((radicand.clone(), Requirement::NonNegative));
    return Some(());
  }
  let power = |base: &Expr,
               exponent: &Expr,
               out: &mut Vec<(Expr, Requirement)>|
   -> Option<()> {
    requirements(base, var, out)?;
    requirements(exponent, var, out)?;
    if crate::functions::calculus_ast::is_constant_wrt(base, var) {
      return (try_eval_to_f64(base)? > 0.0).then_some(());
    }
    if !crate::functions::calculus_ast::is_constant_wrt(exponent, var) {
      out.push((base.clone(), Requirement::Positive));
      return Some(());
    }
    let value = try_eval_to_f64(exponent)?;
    let whole = matches!(exponent, Expr::Integer(_));
    match (whole, value < 0.0) {
      (true, false) => {}
      (true, true) => out.push((base.clone(), Requirement::NonZero)),
      (false, false) => out.push((base.clone(), Requirement::NonNegative)),
      (false, true) => out.push((base.clone(), Requirement::Positive)),
    }
    Some(())
  };
  match e {
    Expr::Identifier(_) => Some(()),
    Expr::UnaryOp {
      op: UnaryOperator::Minus,
      operand,
    } => requirements(operand, var, out),
    Expr::BinaryOp { op, left, right } => match op {
      BinaryOperator::Power => power(left, right, out),
      BinaryOperator::Plus | BinaryOperator::Minus | BinaryOperator::Times => {
        requirements(left, var, out)?;
        requirements(right, var, out)
      }
      BinaryOperator::Divide => {
        requirements(left, var, out)?;
        requirements(right, var, out)?;
        if !crate::functions::calculus_ast::is_constant_wrt(right, var) {
          out.push((right.as_ref().clone(), Requirement::NonZero));
        }
        Some(())
      }
      _ => None,
    },
    Expr::FunctionCall { name, args } => match (name.as_str(), args.as_slice())
    {
      ("Plus" | "Times", terms) => {
        terms.iter().try_for_each(|t| requirements(t, var, out))
      }
      ("Power", [base, exponent]) => power(base, exponent, out),
      (
        "Exp" | "Abs" | "Sin" | "Cos" | "Sinh" | "Cosh" | "Tanh" | "Sech"
        | "ArcTan" | "ArcSinh" | "Erf" | "Erfc",
        [u],
      ) => requirements(u, var, out),
      _ => {
        let [u] = args.as_slice() else { return None };
        requirements(u, var, out)?;
        let requirement = match name.as_str() {
          "Log" => Requirement::Positive,
          "ArcSin" | "ArcCos" => Requirement::ClosedUnit,
          "ArcTanh" => Requirement::OpenUnit,
          "ArcCosh" => Requirement::AtLeastOne,
          "Coth" | "Csch" => Requirement::NonZero,
          // Tangent and secant have the cosine's zeros as poles.
          "Tan" | "Sec" => {
            out.push((call1("Cos", u.clone()), Requirement::NonZero));
            return Some(());
          }
          "Cot" | "Csc" => {
            out.push((call1("Sin", u.clone()), Requirement::NonZero));
            return Some(());
          }
          _ => return None,
        };
        out.push((u.clone(), requirement));
        Some(())
      }
    },
    _ => None,
  }
}

/// The numeric bounds that the top-level conjuncts of `formula` put on
/// `var` (`0 < x < 10`, `x > 1 && x < 5`), as comparisons.
fn bounds_of(formula: &Expr, var: &str, out: &mut Vec<Expr>) {
  match formula {
    Expr::BinaryOp {
      op: BinaryOperator::And,
      left,
      right,
    } => {
      bounds_of(left, var, out);
      bounds_of(right, var, out);
    }
    Expr::FunctionCall { name, args } if name == "And" => {
      args.iter().for_each(|a| bounds_of(a, var, out));
    }
    _ => {
      let operands: Vec<&Expr> = match formula {
        Expr::Comparison {
          operands,
          operators,
        } if operators.iter().all(|o| {
          matches!(
            o,
            ComparisonOp::Less
              | ComparisonOp::LessEqual
              | ComparisonOp::Greater
              | ComparisonOp::GreaterEqual
          )
        }) =>
        {
          operands.iter().collect()
        }
        Expr::FunctionCall { name, args } if name == "Inequality" => {
          args.iter().step_by(2).collect()
        }
        _ => return,
      };
      if operands.iter().all(|o| {
        matches!(o, Expr::Identifier(v) if v == var)
          || try_eval_to_f64(o).is_some()
      }) {
        out.push(formula.clone());
      }
    }
  }
}

/// The real roots (and poles) of `e`: of its numerator when it is rational
/// in `var`, else the ones `Solve` finds — within the `bounds` when there
/// are infinitely many.
fn real_roots(
  e: &Expr,
  var: &str,
  bounds: &[Expr],
) -> Option<Vec<(f64, Expr, bool)>> {
  let mut needs = Vec::new();
  let rational = super::exact_optimize::is_rational_in(e, &[var.to_string()]);
  if rational {
    return rational_roots(e, var);
  }
  requirements(e, var, &mut needs)?;
  // A product vanishes where a factor does.
  let factors: Vec<Expr> = collect_multiplicative_factors(e)
    .into_iter()
    .filter(|f| !crate::functions::calculus_ast::is_constant_wrt(f, var))
    .collect();
  if factors.len() > 1 {
    let mut all = Vec::new();
    for factor in &factors {
      all.extend(real_roots(factor, var, bounds)?);
    }
    return Some(all);
  }
  let equation = make_equality(e, &Expr::Integer(0));
  let solve = |condition: Expr| -> Option<Vec<(f64, Expr, bool)>> {
    let _head = super::solve::IfunHead::new("Reduce");
    crate::push_quiet();
    let solved = crate::evaluator::evaluate_function_call_ast(
      "Solve",
      &[condition, id_expr(var), id_expr("Reals")],
    );
    crate::pop_quiet();
    let Ok(Expr::List(ref solutions)) = solved else {
      return None;
    };
    let mut roots = Vec::new();
    for solution in solutions {
      let Expr::List(rules) = solution else {
        return None;
      };
      let [Expr::Rule { replacement, .. }] = rules.as_slice() else {
        return None;
      };
      roots.push((
        try_eval_to_f64(replacement)?,
        replacement.as_ref().clone(),
        false,
      ));
    }
    Some(roots)
  };
  solve(equation.clone()).or_else(|| {
    if bounds.is_empty() {
      return None;
    }
    let mut parts = vec![equation];
    parts.extend_from_slice(bounds);
    solve(call("And", parts))
  })
}

fn comp_op(op: ComparisonOp) -> Option<CompOp> {
  Some(match op {
    ComparisonOp::Equal => CompOp::Equal,
    ComparisonOp::NotEqual => CompOp::NotEqual,
    ComparisonOp::Less => CompOp::Less,
    ComparisonOp::LessEqual => CompOp::LessEqual,
    ComparisonOp::Greater => CompOp::Greater,
    ComparisonOp::GreaterEqual => CompOp::GreaterEqual,
    _ => return None,
  })
}

fn comp_op_named(name: &str) -> Option<CompOp> {
  Some(match name {
    "Equal" => CompOp::Equal,
    "Unequal" => CompOp::NotEqual,
    "Less" => CompOp::Less,
    "LessEqual" => CompOp::LessEqual,
    "Greater" => CompOp::Greater,
    "GreaterEqual" => CompOp::GreaterEqual,
    _ => return None,
  })
}

pub(super) struct Parser {
  pub(super) atoms: Vec<(Expr, CompOp)>,
}

impl Parser {
  fn chain(&mut self, operands: &[Expr], ops: &[CompOp]) -> Formula {
    let mut parts: Vec<Formula> = Vec::new();
    for (i, op) in ops.iter().enumerate() {
      self.atoms.push((
        call(
          "Plus",
          vec![
            operands[i].clone(),
            call("Times", vec![Expr::Integer(-1), operands[i + 1].clone()]),
          ],
        ),
        *op,
      ));
      parts.push(Formula::Atom(self.atoms.len() - 1));
    }
    if parts.len() == 1 {
      parts.pop().unwrap()
    } else {
      Formula::And(parts)
    }
  }

  fn all(&mut self, args: &[Expr]) -> Option<Vec<Formula>> {
    args.iter().map(|a| self.parse(a)).collect()
  }

  pub(super) fn parse(&mut self, e: &Expr) -> Option<Formula> {
    match e {
      Expr::Identifier(b) if b == "True" => Some(Formula::Const(true)),
      Expr::Identifier(b) if b == "False" => Some(Formula::Const(false)),
      Expr::Comparison {
        operands,
        operators,
      } if operands.len() >= 2 && operators.len() + 1 == operands.len() => {
        let ops: Option<Vec<CompOp>> =
          operators.iter().copied().map(comp_op).collect();
        Some(self.chain(operands, &ops?))
      }
      Expr::BinaryOp { op, left, right } => {
        let parts = vec![self.parse(left)?, self.parse(right)?];
        match op {
          BinaryOperator::And => Some(Formula::And(parts)),
          BinaryOperator::Or => Some(Formula::Or(parts)),
          _ => None,
        }
      }
      Expr::UnaryOp {
        op: UnaryOperator::Not,
        operand,
      } => Some(Formula::Not(Box::new(self.parse(operand)?))),
      Expr::FunctionCall { name, args } => match name.as_str() {
        "And" => Some(Formula::And(self.all(args)?)),
        "Or" => Some(Formula::Or(self.all(args)?)),
        "Xor" => Some(Formula::Xor(self.all(args)?)),
        "Nand" => Some(Formula::Nand(self.all(args)?)),
        "Nor" => Some(Formula::Nor(self.all(args)?)),
        "Equivalent" => Some(Formula::Equivalent(self.all(args)?)),
        "Not" if args.len() == 1 => {
          Some(Formula::Not(Box::new(self.parse(&args[0])?)))
        }
        "Implies" if args.len() == 2 => Some(Formula::Implies(
          Box::new(self.parse(&args[0])?),
          Box::new(self.parse(&args[1])?),
        )),
        "Inequality" if args.len() >= 3 && args.len() % 2 == 1 => {
          let mut operands = Vec::new();
          let mut ops = Vec::new();
          for (i, a) in args.iter().enumerate() {
            if i % 2 == 0 {
              operands.push(a.clone());
            } else if let Expr::Identifier(n) = a {
              ops.push(comp_op_named(n)?);
            } else {
              return None;
            }
          }
          Some(self.chain(&operands, &ops))
        }
        _ if args.len() >= 2 => {
          let op = comp_op_named(name)?;
          Some(self.chain(args, &vec![op; args.len() - 1]))
        }
        _ => None,
      },
      _ => None,
    }
  }
}

/// The distinct `Abs[u]` subexpressions of `e` that involve `var`.
fn abs_terms(e: &Expr, var: &str, out: &mut Vec<Expr>) {
  if let Expr::FunctionCall { name, args } = e
    && name == "Abs"
    && args.len() == 1
    && !crate::functions::calculus_ast::is_constant_wrt(&args[0], var)
  {
    let key = crate::syntax::expr_to_string(e);
    if !out.iter().any(|o| crate::syntax::expr_to_string(o) == key) {
      out.push(e.clone());
    }
    return;
  }
  match e {
    Expr::FunctionCall { args, .. } => {
      args.iter().for_each(|a| abs_terms(a, var, out));
    }
    Expr::List(items) => items.iter().for_each(|a| abs_terms(a, var, out)),
    Expr::BinaryOp { left, right, .. } => {
      abs_terms(left, var, out);
      abs_terms(right, var, out);
    }
    Expr::UnaryOp { operand, .. } => abs_terms(operand, var, out),
    _ => {}
  }
}

/// The real roots and poles of the rational function `e` of `var`.
pub(super) fn rational_roots(
  e: &Expr,
  var: &str,
) -> Option<Vec<(f64, Expr, bool)>> {
  let together = crate::evaluator::evaluate_function_call_ast(
    "Together",
    std::slice::from_ref(e),
  )
  .ok()?;
  let (numerator, denominator) = super::together::extract_num_den(&together);
  let numerator = expand_and_combine(&numerator);
  let denominator = expand_and_combine(&denominator);
  let numerator_degree = max_power_int(&numerator, var)?;
  let denominator_degree = max_power_int(&denominator, var)?;
  if numerator_degree < 0 || denominator_degree < 0 {
    return None;
  }
  real_roots_and_poles(
    &numerator,
    numerator_degree,
    &denominator,
    denominator_degree,
    var,
  )
}

/// The pieces of the real line for a formula: the critical points in
/// increasing order (numeric value and exact form) and whether the formula
/// holds on each piece — interval 0, point 0, interval 1, …, point n-1,
/// interval n.
pub struct RealCells {
  pub points: Vec<(f64, Expr)>,
  pub holds: Vec<bool>,
}

/// Decide `formula`, a boolean combination of comparisons between exact
/// elementary functions of `var` (possibly with `Abs`), on every piece of the
/// real line. `None` when the formula has another shape, mentions another
/// symbol or an inexact number, or a root can't be found.
pub fn univariate_real_cells(formula: &Expr, var: &str) -> Option<RealCells> {
  let mut parser = Parser { atoms: Vec::new() };
  let tree = parser.parse(formula)?;
  let mut bounds = Vec::new();
  bounds_of(formula, var, &mut bounds);
  let mut points: Vec<(f64, Expr)> = Vec::new();
  let mut add_point = |x: f64, e: Expr| {
    if !points
      .iter()
      .any(|(p, _)| (p - x).abs() <= 1e-12 * (1.0 + x.abs()))
    {
      points.push((x, e));
    }
  };
  let mut atoms: Vec<Atom> = Vec::new();
  let mut all_rational = true;
  for (diff, op) in parser.atoms {
    let diff = crate::evaluator::evaluate_expr_to_expr(&diff).ok()?;
    let mut symbols = Vec::new();
    constraint_variables(&diff, &mut symbols);
    if symbols.iter().any(|s| s != var)
      || crate::functions::math_ast::contains_inexact_real(&diff)
    {
      return None;
    }
    let mut abs = Vec::new();
    abs_terms(&diff, var, &mut abs);
    if abs.len() > 4 {
      return None;
    }
    let mut poles = Vec::new();
    // The breakpoints of each `Abs`, then the roots of every sign choice.
    for a in &abs {
      if let Expr::FunctionCall { args, .. } = a {
        for (x, e, pole) in real_roots(&args[0], var, &bounds)? {
          if !pole {
            add_point(x, e);
          }
        }
      }
    }
    let mut needs = Vec::new();
    let mut transcendental = false;
    for signs in 0..(1u32 << abs.len()) {
      let rules: Vec<Expr> = abs
        .iter()
        .enumerate()
        .map(|(i, a)| {
          let Expr::FunctionCall { args, .. } = a else {
            unreachable!()
          };
          let value = if signs & (1 << i) == 0 {
            args[0].clone()
          } else {
            call("Times", vec![Expr::Integer(-1), args[0].clone()])
          };
          Expr::Rule {
            pattern: Box::new(a.clone()),
            replacement: Box::new(value),
          }
        })
        .collect();
      let variant = if rules.is_empty() {
        diff.clone()
      } else {
        crate::evaluator::evaluate_expr_to_expr(&call(
          "ReplaceAll",
          vec![diff.clone(), Expr::List(rules.into())],
        ))
        .ok()?
      };
      let rational =
        super::exact_optimize::is_rational_in(&variant, &[var.to_string()]);
      transcendental |= !rational;
      for (x, e, pole) in real_roots(&variant, var, &bounds)? {
        if pole {
          poles.push(x);
        }
        add_point(x, e);
      }
      if !rational {
        // Where a function in the comparison starts or stops being real.
        let mut variant_needs = Vec::new();
        requirements(&variant, var, &mut variant_needs)?;
        for (u, requirement) in variant_needs {
          for border in requirement.borders() {
            let at = crate::evaluator::evaluate_expr_to_expr(&minus2(
              u.clone(),
              Expr::Integer(*border),
            ))
            .ok()?;
            for (x, e, _) in real_roots(&at, var, &bounds)? {
              add_point(x, e);
            }
          }
        }
      }
    }
    if transcendental {
      all_rational = false;
      requirements(&diff, var, &mut needs)?;
    }
    atoms.push(Atom {
      diff,
      op,
      poles,
      requirements: needs,
    });
  }
  points
    .sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));

  let near_zero = |v: f64, x: f64| v.abs() <= 1e-9 * (1.0 + x.abs());
  let value_at = |e: &Expr, x: f64| {
    try_eval_to_f64(&crate::syntax::substitute_variable(e, var, &Expr::Real(x)))
  };
  // The sign of an atom at `x`, `Some(None)` where it has no real value.
  let sign_of = |atom: &Atom, x: f64, at_point: bool| -> Option<Option<i8>> {
    if at_point
      && atom
        .poles
        .iter()
        .any(|p| (p - x).abs() <= 1e-12 * (1.0 + x.abs()))
    {
      return Some(None);
    }
    for (u, requirement) in &atom.requirements {
      let mut v = value_at(u, x)?;
      if at_point {
        for border in requirement.borders() {
          if near_zero(v - *border as f64, x) {
            v = *border as f64;
          }
        }
      }
      if !requirement.met(v) {
        return Some(None);
      }
    }
    let v = value_at(&atom.diff, x)?;
    if v.is_nan() {
      return None;
    }
    Some(Some(if at_point && near_zero(v, x) || v == 0.0 {
      0
    } else if v > 0.0 {
      1
    } else {
      -1
    }))
  };
  // The truth of every atom at `x`.
  let atom_values = |x: f64, at_point: bool| -> Option<Vec<Option<bool>>> {
    atoms
      .iter()
      .map(|atom| {
        let sign = sign_of(atom, x, at_point)?;
        Some(sign.map(|s| match atom.op {
          CompOp::Equal => s == 0,
          CompOp::NotEqual => s != 0,
          CompOp::Less => s < 0,
          CompOp::LessEqual => s <= 0,
          CompOp::Greater => s > 0,
          CompOp::GreaterEqual => s >= 0,
        }))
      })
      .collect()
  };

  let n = points.len();
  // Between the points no comparison may change: a change there is a root
  // that `Solve` missed. Outside the bounds the formula is false anyway.
  if !all_rational {
    let inside = |x: f64| {
      bounds.iter().all(|b| {
        let at = crate::syntax::substitute_variable(b, var, &Expr::Real(x));
        !matches!(crate::evaluator::evaluate_expr_to_expr(&at),
          Ok(Expr::Identifier(ref t)) if t == "False")
      })
    };
    for i in 0..=n {
      let samples: Vec<f64> = match (i, n) {
        (_, 0) => vec![-30.0, -7.3, -1.1, -0.2, 0.0, 0.3, 1.2, 8.1, 40.0],
        (0, _) => [0.01, 0.4, 1.0, 5.3, 30.0]
          .iter()
          .map(|d| points[0].0 - d)
          .collect(),
        (i, n) if i == n => [0.01, 0.4, 1.0, 5.3, 30.0]
          .iter()
          .map(|d| points[n - 1].0 + d)
          .collect(),
        (i, _) => (1..12)
          .map(|k| {
            let t = f64::from(k) / 12.0;
            points[i - 1].0 + (points[i].0 - points[i - 1].0) * t
          })
          .collect(),
      };
      let mut seen: Vec<Option<Option<i8>>> = vec![None; atoms.len()];
      for x in samples.into_iter().filter(|x| inside(*x)) {
        for (atom, seen) in atoms.iter().zip(seen.iter_mut()) {
          let sign = sign_of(atom, x, false)?;
          if seen.replace(sign).is_some_and(|before| before != sign) {
            return None;
          }
        }
      }
    }
  }
  let mut holds = Vec::with_capacity(2 * n + 1);
  for i in 0..=n {
    let x = match (i, n) {
      (_, 0) => 0.0,
      (0, _) => points[0].0 - 1.0,
      (i, n) if i == n => points[n - 1].0 + 1.0,
      (i, _) => f64::midpoint(points[i - 1].0, points[i].0),
    };
    holds.push(tree.holds(&atom_values(x, false)?) == Some(true));
    if i < n {
      holds.push(tree.holds(&atom_values(points[i].0, true)?) == Some(true));
    }
  }
  Some(RealCells { points, holds })
}

impl RealCells {
  /// The maximal runs of pieces where the formula holds, as index ranges.
  fn runs(&self) -> Vec<(usize, usize)> {
    let mut runs = Vec::new();
    let mut i = 0;
    while i < self.holds.len() {
      if !self.holds[i] {
        i += 1;
        continue;
      }
      let first = i;
      while i + 1 < self.holds.len() && self.holds[i + 1] {
        i += 1;
      }
      runs.push((first, i));
      i += 1;
    }
    runs
  }

  /// The solution set as `Reduce` writes it: `True`, `False`, or the
  /// disjunction of its intervals and points in increasing order.
  pub fn to_condition(&self, var: &str) -> Expr {
    if self.holds.iter().all(|h| *h) {
      return bool_expr(true);
    }
    build_or(
      self
        .runs()
        .into_iter()
        .map(|(first, last)| run_condition(var, first, last, &self.points))
        .collect(),
    )
  }

  /// The solution set as intervals: each end is `None` when unbounded, or
  /// the end point and whether it is included. A single point is an interval
  /// with equal closed ends.
  pub fn intervals(&self) -> Vec<RealInterval> {
    let n = self.points.len();
    self
      .runs()
      .into_iter()
      .map(|(first, last)| {
        let lower = if first % 2 == 1 {
          Some((self.points[first / 2].1.clone(), true))
        } else if first == 0 {
          None
        } else {
          Some((self.points[first / 2 - 1].1.clone(), false))
        };
        let upper = if last % 2 == 1 {
          Some((self.points[last / 2].1.clone(), true))
        } else if last / 2 == n {
          None
        } else {
          Some((self.points[last / 2].1.clone(), false))
        };
        RealInterval { lower, upper }
      })
      .collect()
  }
}

/// An interval of the real line; see [`RealCells::intervals`].
pub struct RealInterval {
  pub lower: Option<(Expr, bool)>,
  pub upper: Option<(Expr, bool)>,
}
