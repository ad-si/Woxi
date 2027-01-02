use super::*;
use crate::functions::integrate_kernels::{as_power, evaluate};
use crate::functions::polynomial_ast::coefficient::coefficient_ast;
use crate::functions::polynomial_ast::exponent::max_power_int;
use crate::syntax::{expr_children, map_children};

/// `HornerForm[f, vars, denominator vars]`: a polynomial with its powers
/// nested, `c0 + x (c1 + x (c2 + …))`, and the coefficients nested in the
/// variables after the first. A rational function has its numerator and its
/// denominator in this form.
pub fn horner_form_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let [f, specifications @ ..] = args else {
    return Ok(unevaluated("HornerForm", args));
  };
  let given = |i: usize| -> Option<Vec<Expr>> {
    specifications.get(i).map(|spec| match spec {
      Expr::List(items) => items.to_vec(),
      single => vec![single.clone()],
    })
  };
  // Numbers are no variables: nothing to nest.
  if !matches!(f, Expr::List(_))
    && specifications
      .first()
      .is_some_and(crate::functions::predicate_ast::is_numeric_q)
  {
    return horner_in_number(f, args);
  }
  // Nor are lists.
  if specifications.iter().any(|spec| {
    matches!(spec, Expr::List(items)
      if items.iter().any(|i| matches!(i, Expr::List(_))))
  }) {
    return Ok(unevaluated("HornerForm", args));
  }
  let vars = given(0);
  if matches!(f, Expr::List(_))
    || vars
      .as_ref()
      .is_some_and(|vars| vars.iter().any(|var| has_symbolic_power(f, var)))
  {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      "HornerForm::poly: ",
      f,
      " is not a polynomial.",
    ));
    return Ok(unevaluated("HornerForm", args));
  }

  let combined = evaluate(&call1("Together", f.clone()));
  let denominator = evaluate(&call1("Denominator", combined.clone()));
  // `x^2/2 + x/3` keeps its fractions.
  if crate::functions::predicate_ast::is_numeric_q(&denominator) {
    return nested(f, vars);
  }
  let numerator = evaluate(&call1("Numerator", combined));
  let denominator_vars = given(1).or_else(|| vars.clone());
  crate::evaluator::evaluate_expr_to_expr(&div2(
    nested(&numerator, vars)?,
    nested(&denominator, denominator_vars)?,
  ))
}

/// `HornerForm[f, number]`: a machine number makes the coefficients of the
/// numerator inexact, an integer is refused.
fn horner_in_number(f: &Expr, args: &[Expr]) -> Result<Expr, InterpreterError> {
  match &args[1] {
    Expr::Integer(_) => {
      let denominator = evaluate(&call1("Denominator", f.clone()));
      let named = if crate::functions::predicate_ast::is_numeric_q(&denominator)
      {
        f
      } else {
        &denominator
      };
      // (Only a sum has anything to nest.)
      if crate::functions::polynomial_ast::collect_additive_terms(named).len()
        < 2
      {
        return Ok(f.clone());
      }
      crate::emit_message(&crate::syntax::format_message_with_expr(
        "HornerForm::poly: ",
        named,
        " is not a polynomial.",
      ));
      Ok(unevaluated("HornerForm", args))
    }
    Expr::Real(_) if !matches!(f, Expr::Integer(0)) => {
      crate::evaluator::evaluate_expr_to_expr(&times2(
        Expr::Real(1.0),
        f.clone(),
      ))
    }
    _ => Ok(f.clone()),
  }
}

/// Whether `f` has a power of `var` with a symbol in the exponent.
fn has_symbolic_power(f: &Expr, var: &Expr) -> bool {
  if let Some((base, exponent)) = as_power(f)
    && crate::evaluator::expr_equal(base, var)
    && !crate::functions::predicate_ast::is_numeric_q(&exponent)
  {
    return true;
  }
  expr_children(f).iter().any(|e| has_symbolic_power(e, var))
}

/// The base and the denominator of the exponent of a root like `x^(2/3)`.
fn as_root(e: &Expr) -> Option<(&Expr, i128)> {
  let (base, exponent) = as_power(e)?;
  match &exponent {
    Expr::FunctionCall { name, args } if name == "Rational" => match &args[1] {
      Expr::Integer(q) => Some((base, *q)),
      _ => None,
    },
    _ => None,
  }
}

/// Symbols that stand for the parts of an expression that are not built by
/// arithmetic, so that it is a polynomial in symbols.
#[derive(Default)]
struct Symbols {
  parts: Vec<Expr>,
  /// Bases with a root taken, and the least common root index.
  roots: Vec<(Expr, i128)>,
}

impl Symbols {
  fn name(i: usize) -> String {
    format!("$Horner{i}")
  }

  /// The symbol for `part`.
  fn symbol(&mut self, part: &Expr) -> String {
    let same = |p: &Expr| crate::evaluator::expr_equal(p, part);
    let i = self.parts.iter().position(same).unwrap_or_else(|| {
      self.parts.push(part.clone());
      self.parts.len() - 1
    });
    Self::name(i)
  }

  /// The symbol for the generator that `var` is a power of, and that power.
  fn generator(&mut self, var: &Expr) -> (String, i128) {
    let (base, power) = as_root(var).unwrap_or((var, 1));
    let root = self
      .roots
      .iter()
      .find(|(b, _)| crate::evaluator::expr_equal(b, base))
      .map_or(power, |(_, q)| *q);
    if root == 1 {
      return (self.symbol(base), 1);
    }
    let generator = pow2(
      base.clone(),
      crate::functions::math_ast::make_rational(1, root),
    );
    (self.symbol(&evaluate(&generator)), root)
  }

  fn collect_roots(&mut self, e: &Expr) {
    if let Some((base, q)) = as_root(e) {
      let gcd = crate::functions::math_ast::gcd_i128;
      match self
        .roots
        .iter_mut()
        .find(|(b, _)| crate::evaluator::expr_equal(b, base))
      {
        Some((_, lcm)) => *lcm = *lcm / gcd(*lcm, q) * q,
        None => self.roots.push((base.clone(), q)),
      }
      return;
    }
    if is_arithmetic(e) {
      for child in expr_children(e) {
        self.collect_roots(child);
      }
    }
  }

  fn abstracted(&mut self, e: &Expr) -> Expr {
    if crate::functions::predicate_ast::is_numeric_q(e) {
      return e.clone();
    }
    let rooted = as_root(e).map_or(e, |(base, _)| base);
    let (is_root, steps) = match as_power(e) {
      Some((_, exponent)) if !std::ptr::eq(rooted, e) => (true, exponent),
      _ => (
        self
          .roots
          .iter()
          .any(|(b, _)| crate::evaluator::expr_equal(b, e)),
        Expr::Integer(1),
      ),
    };
    if is_root {
      let (symbol, root) = self.generator(rooted);
      return pow2(id_expr(&symbol), times2(steps, Expr::Integer(root)));
    }
    if is_arithmetic(e) {
      let this = std::cell::RefCell::new(self);
      return map_children(e, &|child| {
        if matches!(child, Expr::Integer(_)) {
          child.clone()
        } else {
          this.borrow_mut().abstracted(child)
        }
      });
    }
    id_expr(&self.symbol(e))
  }

  fn restored(&self, e: &Expr) -> Expr {
    self
      .parts
      .iter()
      .enumerate()
      .fold(e.clone(), |e, (i, part)| {
        crate::syntax::substitute_variable(&e, &Self::name(i), part)
      })
  }
}

/// A sum, a product, or a power with a whole exponent.
fn is_arithmetic(e: &Expr) -> bool {
  match as_power(e) {
    Some((_, exponent)) => matches!(exponent, Expr::Integer(_)),
    None => match e {
      Expr::FunctionCall { name, .. } => {
        matches!(name.as_str(), "Plus" | "Times")
      }
      Expr::BinaryOp { op, .. } => matches!(
        op,
        BinaryOperator::Plus
          | BinaryOperator::Minus
          | BinaryOperator::Times
          | BinaryOperator::Divide
      ),
      Expr::UnaryOp { op, .. } => matches!(op, UnaryOperator::Minus),
      _ => false,
    },
  }
}

/// The polynomial `f` nested in `vars`, or in all of its variables.
fn nested(f: &Expr, vars: Option<Vec<Expr>>) -> Result<Expr, InterpreterError> {
  if !is_arithmetic(f) {
    return Ok(f.clone());
  }
  let vars = match vars {
    Some(vars) => vars,
    None => match evaluate(&call1("Variables", f.clone())) {
      Expr::List(ref vars) => vars.to_vec(),
      _ => Vec::new(),
    },
  };
  let mut symbols = Symbols::default();
  symbols.collect_roots(f);
  let polynomial = if has_machine_number(f) {
    symbols.abstracted(&fractions_as_reals(f))
  } else {
    symbols.abstracted(f)
  };
  let mut names = Vec::new();
  for var in &vars {
    if crate::functions::predicate_ast::is_numeric_q(var) {
      continue;
    }
    let (name, _) = symbols.generator(var);
    if !names.contains(&name) {
      names.push(name);
    }
  }
  let result = nested_in(&expand_and_combine(&evaluate(&polynomial)), &names)?;
  crate::evaluator::evaluate_expr_to_expr(&symbols.restored(&result))
}

fn has_machine_number(e: &Expr) -> bool {
  matches!(e, Expr::Real(_))
    || expr_children(e).into_iter().any(has_machine_number)
}

/// `f` with machine numbers for the fractions among its coefficients.
fn fractions_as_reals(f: &Expr) -> Expr {
  match f {
    Expr::FunctionCall { name, .. } if name == "Rational" => {
      crate::functions::math_ast::try_eval_to_f64(f)
        .map_or_else(|| f.clone(), Expr::Real)
    }
    _ if as_power(f).is_none() && is_arithmetic(f) => {
      evaluate(&map_children(f, &fractions_as_reals))
    }
    _ => f.clone(),
  }
}

/// Horner form with respect to `vars[0]`, the coefficients of its powers in
/// Horner form with respect to the remaining variables.
fn nested_in(
  polynomial: &Expr,
  vars: &[String],
) -> Result<Expr, InterpreterError> {
  let Some((var, rest)) = vars.split_first() else {
    return crate::evaluator::evaluate_expr_to_expr(polynomial);
  };
  let degree = max_power_int(polynomial, var).unwrap_or(0).max(0);
  let mut result: Option<Expr> = None;
  for power in (0..=degree).rev() {
    let coefficient =
      crate::evaluator::evaluate_expr_to_expr(&coefficient_ast(&[
        polynomial.clone(),
        id_expr(var),
        Expr::Integer(power),
      ])?)?;
    let coefficient = nested_in(&coefficient, rest)?;
    result = Some(match result {
      None => coefficient,
      Some(inner) => plus2(coefficient, times2(id_expr(var), inner)),
    });
  }
  crate::evaluator::evaluate_expr_to_expr(&result.unwrap_or(Expr::Integer(0)))
}
