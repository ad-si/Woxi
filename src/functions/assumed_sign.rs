//! The sign of a symbolic real expression under assumptions.
//!
//! [`AssumedSigns`] collects the inequalities and the domain statements of an
//! assumption (`s > 0 && a > b && Element[w, Reals]`) and decides the sign of
//! an expression from them: products and powers factor by factor, sums as a
//! linear consequence of the inequalities (Fourier–Motzkin elimination, with
//! every nonlinear monomial an unknown of its own). An undecided sign is
//! `None`, never a guess.

use std::collections::{BTreeMap, BTreeSet};

use crate::functions::math_ast::{NumericSign, numeric_real_sign};
use crate::functions::polynomial_ast::collect_additive_terms;
use crate::helpers::*;
use crate::syntax::{
  BinaryOperator, ComparisonOp, Expr, UnaryOperator, expr_children,
  expr_to_string,
};

/// `sum coefficients[k] k + constant`, the keys being printed monomials.
#[derive(Clone, Debug, Default)]
struct LinearForm {
  coefficients: BTreeMap<String, f64>,
  constant: f64,
}

/// A linear form that is positive (`strict`) or non-negative.
#[derive(Clone, Debug)]
struct Inequality {
  form: LinearForm,
  strict: bool,
}

/// Rows beyond which the elimination gives up.
const MAX_ROWS: usize = 120;
/// Nesting of sign questions (a factor of a factor, …).
const MAX_DEPTH: usize = 8;

#[derive(Clone, Debug, Default)]
pub struct AssumedSigns {
  inequalities: Vec<Inequality>,
  reals: BTreeSet<String>,
  real_parts: BTreeSet<String>,
}

fn evaluate(e: &Expr) -> Expr {
  crate::evaluator::evaluate_expr_to_expr(e).unwrap_or_else(|_| e.clone())
}

/// The names of the symbols of `e` that are not numeric constants.
pub fn parameters(e: &Expr, out: &mut BTreeSet<String>) {
  if let Expr::Identifier(n) = e {
    if !is_constant_name(n) {
      out.insert(n.clone());
    }
    return;
  }
  for c in expr_children(e) {
    parameters(c, out);
  }
}

fn is_constant_name(n: &str) -> bool {
  matches!(
    n,
    "I"
      | "E"
      | "Pi"
      | "Infinity"
      | "ComplexInfinity"
      | "Indeterminate"
      | "True"
      | "False"
      | "EulerGamma"
      | "GoldenRatio"
      | "Degree"
      | "Catalan"
      | "Glaisher"
      | "Khinchin"
  )
}

pub fn mentions_imaginary_unit(e: &Expr) -> bool {
  matches!(e, Expr::Identifier(s) | Expr::Constant(s) if s == "I")
    || matches!(e, Expr::FunctionCall { name, .. } if name == "Complex")
    || expr_children(e).into_iter().any(mentions_imaginary_unit)
}

fn has_parameters(e: &Expr) -> bool {
  matches!(e, Expr::Identifier(n) if !is_constant_name(n))
    || expr_children(e).into_iter().any(has_parameters)
}

/// `(base, exponent)` of a power in any of its spellings.
fn as_power(e: &Expr) -> Option<(&Expr, Expr)> {
  match e {
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      left,
      right,
    } => Some((left, (**right).clone())),
    Expr::FunctionCall { name, args } if name == "Power" && args.len() == 2 => {
      Some((&args[0], args[1].clone()))
    }
    Expr::FunctionCall { name, args } if name == "Sqrt" && args.len() == 1 => {
      Some((&args[0], crate::functions::math_ast::make_rational(1, 2)))
    }
    _ => None,
  }
}

impl LinearForm {
  fn of(e: &Expr) -> LinearForm {
    let expanded = evaluate(&call1("Expand", e.clone()));
    let mut form = LinearForm::default();
    for term in collect_additive_terms(&expanded) {
      let factors =
        crate::functions::polynomial_ast::collect_multiplicative_factors(&term);
      let mut coefficient = 1.0;
      let mut symbolic = Vec::new();
      for f in &factors {
        match crate::functions::math_ast::try_eval_to_f64(f) {
          Some(v) if !has_parameters(f) => coefficient *= v,
          _ => symbolic.push(expr_to_string(&evaluate(f))),
        }
      }
      if symbolic.is_empty() {
        form.constant += coefficient;
      } else {
        symbolic.sort();
        *form.coefficients.entry(symbolic.join("*")).or_insert(0.0) +=
          coefficient;
      }
    }
    form.coefficients.retain(|_, c| c.abs() > 1e-12);
    form
  }

  fn scaled_sum(a: &LinearForm, x: f64, b: &LinearForm, y: f64) -> LinearForm {
    let mut coefficients = BTreeMap::new();
    for (form, scale) in [(a, x), (b, y)] {
      for (k, v) in &form.coefficients {
        *coefficients.entry(k.clone()).or_insert(0.0) += v * scale;
      }
    }
    coefficients.retain(|_, c: &mut f64| c.abs() > 1e-9);
    LinearForm {
      coefficients,
      constant: a.constant * x + b.constant * y,
    }
  }

  fn negated(&self) -> LinearForm {
    LinearForm::scaled_sum(self, -1.0, self, 0.0)
  }
}

/// Whether no real point satisfies all the inequalities.
fn infeasible(mut rows: Vec<Inequality>) -> bool {
  loop {
    if rows.iter().any(|r| {
      r.form.coefficients.is_empty()
        && (r.form.constant < -1e-12
          || (r.strict && r.form.constant.abs() <= 1e-12))
    }) {
      return true;
    }
    let Some(variable) = rows
      .iter()
      .flat_map(|r| r.form.coefficients.keys())
      .next()
      .cloned()
    else {
      return false;
    };
    let (with, mut next): (Vec<_>, Vec<_>) = rows
      .into_iter()
      .partition(|r| r.form.coefficients.contains_key(&variable));
    for lower in &with {
      let a = lower.form.coefficients[&variable];
      if a <= 0.0 {
        continue;
      }
      for upper in &with {
        let b = upper.form.coefficients[&variable];
        if b >= 0.0 {
          continue;
        }
        let mut form =
          LinearForm::scaled_sum(&lower.form, 1.0 / a, &upper.form, -1.0 / b);
        form.coefficients.remove(&variable);
        next.push(Inequality {
          form,
          strict: lower.strict || upper.strict,
        });
      }
    }
    if next.len() > MAX_ROWS {
      return false;
    }
    rows = next;
  }
}

impl AssumedSigns {
  /// The facts of the active `$Assumptions`.
  pub fn active() -> AssumedSigns {
    let mut facts = AssumedSigns::default();
    if let Some(a) = crate::functions::polynomial_ast::current_assumptions() {
      facts.assume(&a);
    }
    facts
  }

  pub fn is_empty(&self) -> bool {
    self.inequalities.is_empty() && self.reals.is_empty()
  }

  /// Whether `symbol` is known to be real.
  pub fn is_real_symbol(&self, symbol: &str) -> bool {
    self.reals.contains(symbol)
  }

  pub fn declare_real(&mut self, symbol: &str) {
    self.reals.insert(symbol.to_string());
  }

  pub fn is_real(&self, e: &Expr) -> bool {
    if mentions_imaginary_unit(e) {
      return false;
    }
    let mut names = BTreeSet::new();
    parameters(e, &mut names);
    names.iter().all(|n| self.reals.contains(n))
      && match e {
        Expr::FunctionCall { name, args } => {
          matches!(
            name.as_str(),
            "Plus" | "Times" | "Sin" | "Cos" | "Abs" | "Re" | "Im" | "Rational"
          ) || (name == "Power"
            && args.len() == 2
            && matches!(args[1], Expr::Integer(_)))
        }
        _ => as_power(e).is_none_or(|(_, p)| matches!(p, Expr::Integer(_))),
      }
  }

  /// Adds everything `assumption` states; what it cannot use is ignored.
  pub fn assume(&mut self, assumption: &Expr) {
    match assumption {
      Expr::List(items) => items.iter().for_each(|a| self.assume(a)),
      Expr::FunctionCall { name, args } if name == "And" => {
        args.iter().for_each(|a| self.assume(a));
      }
      Expr::Comparison {
        operands,
        operators,
      } => {
        for (pair, op) in operands.windows(2).zip(operators) {
          self.assume_comparison(&pair[0], *op, &pair[1]);
        }
      }
      Expr::FunctionCall { name, args }
        if name == "Inequality" && args.len() % 2 == 1 =>
      {
        for i in (0..args.len() - 1).step_by(2) {
          if let Some(op) = comparison_named(&args[i + 1]) {
            self.assume_comparison(&args[i], op, &args[i + 2]);
          }
        }
      }
      Expr::FunctionCall { name, args } if args.len() == 2 => {
        if let Some(op) = comparison_named(&id_expr(name)) {
          self.assume_comparison(&args[0], op, &args[1]);
        } else if name == "Element"
          && let Expr::Identifier(domain) = &args[1]
        {
          let members: Vec<Expr> = match &args[0] {
            Expr::List(items) => items.to_vec(),
            Expr::FunctionCall { name, args } if name == "Alternatives" => {
              args.to_vec()
            }
            e => vec![e.clone()],
          };
          let real = domain == "Primes"
            || domain.ends_with("Reals")
            || domain.ends_with("Integers")
            || domain.ends_with("Rationals");
          for m in members {
            if real {
              parameters(&m, &mut self.reals);
            }
            let (sign, strict) = match domain.as_str() {
              d if d.starts_with("Positive") => (1.0, true),
              d if d.starts_with("NonNegative") => (1.0, false),
              d if d.starts_with("Negative") => (-1.0, true),
              d if d.starts_with("NonPositive") => (-1.0, false),
              "Primes" => (1.0, true),
              _ => continue,
            };
            let form = LinearForm::of(&m);
            self.inequalities.push(Inequality {
              form: LinearForm::scaled_sum(&form, sign, &form, 0.0),
              strict,
            });
          }
        }
      }
      _ => {}
    }
  }

  fn assume_comparison(&mut self, l: &Expr, op: ComparisonOp, r: &Expr) {
    let (greater, less, strict) = match op {
      ComparisonOp::Greater => (l, r, true),
      ComparisonOp::GreaterEqual => (l, r, false),
      ComparisonOp::Less => (r, l, true),
      ComparisonOp::LessEqual => (r, l, false),
      ComparisonOp::Equal => {
        self.assume_comparison(l, ComparisonOp::GreaterEqual, r);
        self.assume_comparison(l, ComparisonOp::LessEqual, r);
        return;
      }
      _ => return,
    };
    for side in [l, r] {
      self.note_reals(side);
    }
    self.inequalities.push(Inequality {
      form: LinearForm::of(&minus2(greater.clone(), less.clone())),
      strict,
    });
  }

  /// An inequality holds between reals only, so its symbols are real, but
  /// `Re[s] > 0` says nothing about `s` itself.
  fn note_reals(&mut self, side: &Expr) {
    match side {
      Expr::Identifier(n) if !is_constant_name(n) => {
        self.reals.insert(n.clone());
      }
      Expr::FunctionCall { name, args }
        if matches!(name.as_str(), "Re" | "Im" | "Abs" | "Arg") =>
      {
        if name == "Re"
          && let Expr::Identifier(n) = &args[0]
        {
          self.real_parts.insert(n.clone());
        }
      }
      _ => {
        for c in expr_children(side) {
          self.note_reals(c);
        }
      }
    }
  }

  /// `e` with every symbol whose real part is constrained replaced by that
  /// real part, when `e` is linear in it: the real part of `e`.
  pub fn real_part_by_facts(&self, e: &Expr) -> Option<Expr> {
    let mut out = e.clone();
    let mut changed = false;
    for s in self.real_parts.difference(&self.reals) {
      if !crate::functions::polynomial_ast::contains_var(e, s) {
        continue;
      }
      let slope = evaluate(&call("D", vec![e.clone(), id_expr(s)]));
      if crate::functions::polynomial_ast::contains_var(&slope, s)
        || mentions_imaginary_unit(&slope)
      {
        return None;
      }
      out =
        crate::syntax::substitute_variable(&out, s, &call1("Re", id_expr(s)));
      changed = true;
    }
    changed.then(|| evaluate(&out))
  }

  /// `1`, `0` or `-1` when the sign of the (evaluated) `e` follows from the
  /// facts.
  pub fn sign(&self, e: &Expr) -> Option<i8> {
    self.sign_at(e, 0)
  }

  /// Whether the facts leave no point where `e` is negative.
  pub fn is_nonnegative(&self, e: &Expr) -> bool {
    if matches!(self.sign(e), Some(0 | 1)) {
      return true;
    }
    if self.inequalities.is_empty() || !self.is_real(e) {
      return false;
    }
    let mut rows = self.inequalities.clone();
    rows.push(Inequality {
      form: LinearForm::of(&evaluate(&call1("Expand", e.clone()))).negated(),
      strict: true,
    });
    infeasible(rows)
  }

  fn sign_at(&self, e: &Expr, depth: usize) -> Option<i8> {
    if depth > MAX_DEPTH {
      return None;
    }
    if !has_parameters(e) {
      return match numeric_real_sign(e) {
        Some(NumericSign::Known(s)) => Some(s),
        _ => None,
      };
    }
    if let Some((base, exponent)) = as_power(e) {
      let base_sign = self.sign_at(base, depth + 1);
      return match (&exponent, base_sign) {
        (_, Some(1)) if !mentions_imaginary_unit(&exponent) => Some(1),
        (Expr::Integer(n), Some(-1)) => Some(if n % 2 == 0 { 1 } else { -1 }),
        (Expr::Integer(n), None) if n % 2 == 0 && self.is_real(base) => Some(1),
        _ => None,
      };
    }
    match e {
      Expr::UnaryOp {
        op: UnaryOperator::Minus,
        operand,
      } => return self.sign_at(operand, depth + 1).map(|s| -s),
      Expr::BinaryOp {
        op: BinaryOperator::Times | BinaryOperator::Divide,
        left,
        right,
      } => {
        return Some(
          self.sign_at(left, depth + 1)? * self.sign_at(right, depth + 1)?,
        );
      }
      Expr::FunctionCall { name, args } if name == "Times" => {
        // A product the facts bound as a whole (`r s > 0`).
        let mut product = 1;
        for a in args {
          match self.sign_at(a, depth + 1) {
            Some(s) => product *= s,
            None => return self.linear_sign(e, depth),
          }
        }
        return Some(product);
      }
      Expr::FunctionCall { name, args } if name == "Log" && args.len() == 1 => {
        if self.sign_at(&args[0], depth + 1) == Some(1) {
          let above = evaluate(&minus2(args[0].clone(), Expr::Integer(1)));
          return self.sign_at(&above, depth + 1);
        }
      }
      Expr::FunctionCall { name, args } if name == "Abs" && args.len() == 1 => {
        return matches!(self.sign_at(&args[0], depth + 1), Some(1 | -1))
          .then_some(1);
      }
      _ => {}
    }
    self.linear_sign(e, depth)
  }

  /// The sign of a sum: that of its terms when they agree, otherwise what
  /// the inequalities imply for it.
  fn linear_sign(&self, e: &Expr, depth: usize) -> Option<i8> {
    let expanded = evaluate(&call1("Expand", e.clone()));
    let terms = collect_additive_terms(&expanded);
    let mut facts = self.inequalities.clone();
    // `Log[a] - Log[b]` has the sign of `a - b`.
    if let [x, y] = terms.as_slice() {
      let logarithm = |e: &Expr| match e {
        Expr::FunctionCall { name, args }
          if name == "Log" && args.len() == 1 =>
        {
          Some(args[0].clone())
        }
        _ => None,
      };
      let negated = |e: &Expr| logarithm(&evaluate(&neg(e.clone())));
      for (x, y) in [(x, y), (y, x)] {
        if let (Some(a), Some(b)) = (logarithm(x), negated(y))
          && self.sign_at(&a, depth + 1) == Some(1)
          && self.sign_at(&b, depth + 1) == Some(1)
        {
          return self.sign_at(&evaluate(&minus2(a, b)), depth + 1);
        }
      }
    }
    if terms.len() > 1 {
      let signs: Vec<Option<i8>> =
        terms.iter().map(|t| self.sign_at(t, depth + 1)).collect();
      if signs.iter().all(|s| matches!(s, Some(0 | 1))) {
        return Some(i8::from(signs.contains(&Some(1))));
      }
      if signs.iter().all(|s| matches!(s, Some(0 | -1))) {
        return Some(if signs.contains(&Some(-1)) { -1 } else { 0 });
      }
      for (term, sign) in terms.iter().zip(&signs) {
        if let Some(s @ (1 | -1)) = sign {
          let form = LinearForm::of(term);
          facts.push(Inequality {
            form: LinearForm::scaled_sum(&form, f64::from(*s), &form, 0.0),
            strict: true,
          });
        }
      }
    }
    if facts.is_empty() {
      return None;
    }
    let form = LinearForm::of(&expanded);
    for sign in [1i8, -1] {
      let opposite = if sign == 1 {
        form.negated()
      } else {
        form.clone()
      };
      let mut rows = facts.clone();
      rows.push(Inequality {
        form: opposite,
        strict: false,
      });
      if infeasible(rows) {
        return Some(sign);
      }
    }
    // A factored form may show what the sum hides (`a^2 - a` for `a > 1`).
    if terms.len() > 1 && depth < 2 {
      let factored = evaluate(&call1("Factor", expanded.clone()));
      if crate::functions::polynomial_ast::collect_multiplicative_factors(
        &factored,
      )
      .len()
        > 1
      {
        return self.sign_at(&factored, depth + 2);
      }
    }
    None
  }
}

fn comparison_named(e: &Expr) -> Option<ComparisonOp> {
  let Expr::Identifier(name) = e else {
    return None;
  };
  Some(match name.as_str() {
    "Less" => ComparisonOp::Less,
    "LessEqual" => ComparisonOp::LessEqual,
    "Greater" => ComparisonOp::Greater,
    "GreaterEqual" => ComparisonOp::GreaterEqual,
    "Equal" => ComparisonOp::Equal,
    _ => return None,
  })
}
