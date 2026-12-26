use super::together::negate_expr;
use super::*;
use crate::functions::calculus_ast::{is_constant_wrt, simplify};

/// Eliminate[{eq1, eq2, ...}, var]  or  Eliminate[{eq1, eq2, ...}, {v1, v2, ...}]
/// Eliminates variables from a system of equations.
pub fn eliminate_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 2 {
    return Err(InterpreterError::EvaluationError(
      "Eliminate expects exactly 2 arguments".into(),
    ));
  }

  let mut equations = Vec::new();
  match collect_equations(&args[0], &mut equations) {
    None => {
      fn malformed(e: &Expr) -> Option<&Expr> {
        match e {
          Expr::List(items) => items.iter().find_map(malformed),
          Expr::FunctionCall { name, args } if name == "And" => {
            args.iter().find_map(malformed)
          }
          other => collect_equations(other, &mut Vec::new())
            .is_none()
            .then_some(other),
        }
      }
      if let Some(bad) = malformed(&args[0])
        && !matches!(bad, Expr::Comparison { .. })
      {
        crate::emit_message(&crate::syntax::format_message_with_expr(
          "Eliminate::eqf: ",
          bad,
          " is not a well-formed equation.",
        ));
      }
      return Ok(unevaluated("Eliminate", args));
    }
    Some(false) => return Ok(bool_expr(false)),
    Some(true) if equations.is_empty() => return Ok(bool_expr(true)),
    Some(true) => {}
  }

  // Extract variables to eliminate
  let vars_to_eliminate: Vec<String> = match &args[1] {
    Expr::Identifier(name) => vec![name.clone()],
    Expr::List(items) => {
      let mut vars = Vec::new();
      for item in items {
        if let Expr::Identifier(name) = item {
          vars.push(name.clone());
        } else {
          return Ok(unevaluated("Eliminate", args));
        }
      }
      vars
    }
    _ => {
      return Ok(unevaluated("Eliminate", args));
    }
  };

  if let Some(result) = eliminate_by_basis(&equations, &vars_to_eliminate) {
    return Ok(result);
  }

  let mut eqs = equations;

  // Eliminate each variable one at a time
  for var in &vars_to_eliminate {
    eqs = eliminate_one_variable(&eqs, var);
    if eqs.is_empty() {
      return Ok(bool_expr(true));
    }
  }

  // Post-process: normalize result equations
  let eqs: Vec<Expr> = eqs
    .into_iter()
    .map(|eq| {
      primitive_relation(&eq)
        .unwrap_or_else(|| normalize_eliminate_result(&eq, &vars_to_eliminate))
    })
    .collect();

  // Return the result
  if eqs.len() == 1 {
    Ok(eqs.into_iter().next().unwrap())
  } else {
    // Multiple equations: join with And
    Ok(call("And", eqs))
  }
}

/// The single equations of a system written with lists, `&&` and equations
/// between lists. `Some(false)` for a system holding `False`, `None` when
/// something else than an equation is found.
fn collect_equations(system: &Expr, out: &mut Vec<Expr>) -> Option<bool> {
  fn all(items: &[Expr], out: &mut Vec<Expr>) -> Option<bool> {
    let mut consistent = true;
    for item in items {
      consistent &= collect_equations(item, out)?;
    }
    Some(consistent)
  }
  match system {
    Expr::Identifier(s) if s == "True" => return Some(true),
    Expr::Identifier(s) if s == "False" => return Some(false),
    Expr::List(items) => return all(items, out),
    Expr::FunctionCall { name, args } if name == "And" => {
      return all(args, out);
    }
    Expr::BinaryOp {
      op: BinaryOperator::And,
      left,
      right,
    } => {
      return all(&[left.as_ref().clone(), right.as_ref().clone()], out);
    }
    _ => {}
  }
  let (lhs, rhs) = extract_eq_sides(system)?;
  if let (Expr::List(left), Expr::List(right)) = (&lhs, &rhs) {
    if left.len() != right.len() {
      return Some(false);
    }
    let pairs: Vec<Expr> = left
      .iter()
      .zip(right.iter())
      .map(|(l, r)| equation(l.clone(), r.clone()))
      .collect();
    all(&pairs, out)
  } else {
    out.push(equation(lhs, rhs));
    Some(true)
  }
}

fn equation(lhs: Expr, rhs: Expr) -> Expr {
  Expr::Comparison {
    operands: vec![lhs, rhs],
    operators: vec![ComparisonOp::Equal],
  }
}

/// Elimination by a Gröbner basis of the numerators of the equations.
/// Radicals of the eliminated variables become variables of their own, and
/// so do their sines, cosines and exponentials, which counts as using
/// inverse functions. `None` for a system that is not algebraic even then.
fn eliminate_by_basis(equations: &[Expr], vars: &[String]) -> Option<Expr> {
  let eval = |e: Expr| crate::evaluator::evaluate_expr_to_expr(&e).ok();
  // Indexed variables such as f[1] get a plain name while solving.
  let all = Expr::List(
    equations
      .iter()
      .filter_map(extract_eq_sides)
      .map(|(l, r)| minus2(l, r))
      .collect::<Vec<_>>()
      .into(),
  );
  let mut kernels = EliminationKernels::default();
  let mut polynomials = Vec::new();
  let mut denominators = false;
  for eq in equations {
    let (lhs, rhs) = extract_eq_sides(eq)?;
    let fraction =
      eval(call1("Together", kernels.replace(&minus2(lhs, rhs), vars)?))?;
    let below = eval(call1("Denominator", fraction.clone()))?;
    denominators |= vars.iter().any(|v| contains_var(&below, v));
    polynomials.push(eval(call1("Numerator", fraction))?);
  }
  polynomials.append(&mut kernels.relations);
  let mut eliminated: Vec<Expr> = kernels
    .names
    .iter()
    .map(|n| Expr::Identifier(n.clone()))
    .collect();
  if kernels.inverse {
    // `t` next to `Sin[t]` is not algebraic.
    if kernels.angles.len() > 1
      || polynomials
        .iter()
        .any(|p| vars.iter().any(|v| contains_var(p, v)))
    {
      return None;
    }
  } else {
    eliminated.extend(vars.iter().map(|v| Expr::Identifier(v.clone())));
  }
  let variables =
    eval(call1("Variables", Expr::List(polynomials.clone().into())))?;
  let Expr::List(variables) = &variables else {
    return None;
  };
  let same = |a: &Expr, b: &Expr| expr_to_string(a) == expr_to_string(b);
  let kept: Vec<Expr> = variables
    .iter()
    .filter(|v| !eliminated.iter().any(|e| same(e, v)))
    .cloned()
    .collect();
  let plain: Vec<Expr> = kept
    .iter()
    .enumerate()
    .map(|(i, v)| match v {
      Expr::Identifier(_) => v.clone(),
      _ => Expr::Identifier(format!("$Kept{i}$")),
    })
    .collect();
  for (v, name) in kept.iter().zip(&plain) {
    if !same(v, name) {
      for p in &mut polynomials {
        *p = eval(call(
          "ReplaceAll",
          vec![p.clone(), rule_expr(v.clone(), name.clone())],
        ))?;
      }
    }
  }
  let symbols: Vec<Expr> = eliminated.iter().chain(&plain).cloned().collect();
  let is_polynomial = |p: &Expr| {
    matches!(
      eval(call(
        "PolynomialQ",
        vec![p.clone(), Expr::List(symbols.clone().into())],
      )),
      Some(Expr::Identifier(ref b)) if b == "True"
    )
  };
  if !polynomials.iter().all(is_polynomial)
    || polynomials.iter().any(contains_real)
  {
    return None;
  }
  let announce = |inverse: bool| {
    if inverse {
      crate::emit_message(
        "Eliminate::ifun: Inverse functions are being used by Eliminate, so \
         some solutions may not be found; use Reduce for complete solution \
         information.",
      );
    }
  };
  let form = |p: &Expr| EliminationForm::of(p, &plain, &kept);

  // A linear system in the echelon form of the kept variables.
  if let Some(rows) = eliminate_linear(&polynomials, &eliminated, &plain) {
    announce(kernels.inverse);
    let rows = match rows {
      None => return Some(bool_expr(false)),
      Some(rows) if rows.is_empty() => return Some(bool_expr(true)),
      Some(rows) => rows,
    };
    let single = rows.len() == 1;
    let results: Vec<Expr> = rows
      .iter()
      .map(|row| form(row)?.linear(single))
      .collect::<Option<_>>()?;
    return Some(joined(results));
  }

  let basis = eval(call(
    "GroebnerBasis",
    vec![
      Expr::List(polynomials.into()),
      Expr::List(plain.clone().into()),
      Expr::List(eliminated.into()),
    ],
  ))?;
  let Expr::List(basis) = &basis else {
    return None;
  };
  announce(kernels.inverse);
  let basis: Vec<&Expr> = basis
    .iter()
    .filter(|p| !matches!(p, Expr::Integer(0)))
    .collect();
  match basis.as_slice() {
    [] => return Some(bool_expr(true)),
    [Expr::Integer(_)] => return Some(bool_expr(false)),
    _ => {}
  }
  let mut forms: Vec<EliminationForm> =
    basis.into_iter().rev().map(form).collect::<Option<_>>()?;
  if let [only] = forms.as_mut_slice() {
    if (kernels.inverse || denominators)
      && let Some(result) = only.isolated(&expr_to_string(&all))
    {
      return Some(result);
    }
    if only.degree == 1 {
      return only.linear(true);
    }
    let result = only.vanishing();
    return Some(match substitution_sign(equations, vars, &result) {
      Some(-1) => only.with_sign(-1),
      _ => result,
    });
  }
  forms.sort_by_key(|f| (f.degree, f.variable_count()));
  Some(joined(
    forms.iter().map(EliminationForm::vanishing).collect(),
  ))
}

/// A nonlinear polynomial relation without fractions, as `p == 0`.
fn primitive_relation(eq: &Expr) -> Option<Expr> {
  let eval = |e: Expr| crate::evaluator::evaluate_expr_to_expr(&e).ok();
  let (lhs, rhs) = extract_eq_sides(eq)?;
  let polynomial =
    eval(call1("Numerator", call1("Together", minus2(lhs, rhs))))?;
  let variables = eval(call1("Variables", polynomial.clone()))?;
  let Expr::List(vars) = &variables else {
    return None;
  };
  if contains_real(&polynomial)
    || vars.iter().any(|v| !matches!(v, Expr::Identifier(_)))
  {
    return None;
  }
  let form = EliminationForm::of(&polynomial, vars, vars)?;
  (form.degree > 1).then(|| form.vanishing())
}

fn joined(mut results: Vec<Expr>) -> Expr {
  if results.len() == 1 {
    results.remove(0)
  } else {
    call("And", results)
  }
}

/// Forward elimination on a linear system with rational coefficients: the
/// variables `eliminated` go first and then the `kept` ones, each by the
/// shortest equation that holds it. `None` for another kind of
/// system, `Some(None)` for an inconsistent one.
#[allow(clippy::type_complexity)]
fn eliminate_linear(
  polynomials: &[Expr],
  eliminated: &[Expr],
  kept: &[Expr],
) -> Option<Option<Vec<Expr>>> {
  let vars: Vec<Expr> = eliminated.iter().chain(kept).cloned().collect();
  let reduce = |row: &mut Vec<i128>| {
    let content = row
      .iter()
      .fold(0i128, |g, &c| crate::functions::math_ast::gcd_i128(g, c));
    if content > 1 {
      for c in row.iter_mut() {
        *c /= content;
      }
    }
  };
  let mut rows: Vec<Vec<i128>> = Vec::new();
  for p in polynomials {
    let form = EliminationForm::of(p, &vars, &vars)?;
    if form.degree > 1 {
      return None;
    }
    let mut common = 1i128;
    let mut entries = Vec::new();
    for (exponents, c) in &form.terms {
      let (n, d) = crate::functions::math_ast::expr_to_rational(c)?;
      common = common
        .checked_mul(d / crate::functions::math_ast::gcd_i128(common, d))?;
      let column = exponents.iter().position(|&e| e > 0).unwrap_or(vars.len());
      entries.push((column, n, d));
    }
    let mut row = vec![0i128; vars.len() + 1];
    for (column, n, d) in entries {
      row[column] = n.checked_mul(common / d)?;
    }
    reduce(&mut row);
    rows.push(row);
  }
  let mut echelon = Vec::new();
  for column in 0..vars.len() {
    let size = |row: &Vec<i128>| row.iter().filter(|&&c| c != 0).count();
    let Some(pivot) = (0..rows.len())
      .filter(|&i| rows[i][column] != 0)
      .min_by_key(|&i| size(&rows[i]))
    else {
      continue;
    };
    let pivot = rows.remove(pivot);
    for row in &mut rows {
      let (a, b) = (pivot[column], row[column]);
      if b == 0 {
        continue;
      }
      for (c, p) in row.iter_mut().zip(&pivot) {
        *c = c.checked_mul(a)?.checked_sub(p.checked_mul(b)?)?;
      }
      reduce(row);
    }
    if column >= eliminated.len() {
      echelon.push(pivot);
    }
  }
  if rows.iter().any(|row| row.iter().any(|&c| c != 0)) {
    return Some(None);
  }
  Some(Some(
    echelon
      .into_iter()
      .map(|row| {
        let terms = row
          .iter()
          .enumerate()
          .filter(|(_, c)| **c != 0)
          .map(|(i, c)| match vars.get(i) {
            Some(v) => times2(Expr::Integer(*c), v.clone()),
            None => Expr::Integer(*c),
          })
          .collect();
        crate::evaluator::evaluate_expr_to_expr(&plus(terms))
          .unwrap_or(Expr::Integer(0))
      })
      .collect(),
  ))
}

/// The sign of the polynomial of `result` (an equation `p == 0`) relative to
/// what substituting the solution of one equation leaves of the other, right
/// side minus left side. This is the sign `Eliminate` prints for two
/// equations defining a variable each.
fn substitution_sign(
  equations: &[Expr],
  vars: &[String],
  result: &Expr,
) -> Option<i128> {
  let eval = |e: Expr| crate::evaluator::evaluate_expr_to_expr(&e).ok();
  let ([first, second], [var]) = (equations, vars) else {
    return None;
  };
  let (polynomial, _) = extract_eq_sides(result)?;
  for (solved, other) in [(first, second), (second, first)] {
    let (l, r) = extract_eq_sides(solved)?;
    let (value_l, value_r) = extract_eq_sides(other)?;
    if crate::functions::math_ast::try_eval_to_f64(&value_r).is_some()
      || max_power_int(&expand_and_combine(&minus2(l.clone(), r.clone())), var)
        != Some(1)
    {
      continue;
    }
    let slope =
      eval(call("D", vec![minus2(l, r), Expr::Identifier(var.clone())]))?;
    let difference =
      expand_and_combine(&minus2(value_l.clone(), value_r.clone()));
    if max_power_int(&difference, var) == Some(1)
      && crate::functions::math_ast::try_eval_to_f64(&slope).is_none()
    {
      return None;
    }
    let value = solve_for_var(solved, var)?;
    let rest = crate::syntax::substitute_variable(
      &minus2(value_r, value_l),
      var,
      &value,
    );
    let rest = eval(call1("Numerator", call1("Together", rest)))?;
    let ratio = eval(call1("Cancel", div2(rest, polynomial)))?;
    let ratio = crate::functions::math_ast::try_eval_to_f64(&ratio)?;
    return Some(if ratio < 0.0 { -1 } else { 1 });
  }
  None
}

fn contains_real(e: &Expr) -> bool {
  match e {
    Expr::Real(_) | Expr::BigFloat(..) => true,
    Expr::FunctionCall { args, .. } => args.iter().any(contains_real),
    Expr::BinaryOp { left, right, .. } => {
      contains_real(left) || contains_real(right)
    }
    Expr::UnaryOp { operand, .. } => contains_real(operand),
    _ => false,
  }
}

/// New variables standing for non-polynomial functions of the eliminated
/// variables, with the polynomial relations between them.
#[derive(Default)]
struct EliminationKernels {
  names: Vec<String>,
  seen: Vec<(String, Expr)>,
  relations: Vec<Expr>,
  /// The arguments of the sines, cosines and exponentials met.
  angles: Vec<String>,
  inverse: bool,
}

impl EliminationKernels {
  fn fresh(&mut self) -> Expr {
    let name = format!("$Eliminate{}$", self.names.len());
    self.names.push(name.clone());
    Expr::Identifier(name)
  }

  /// The variable standing for `kernel`, made with `relation` when new.
  fn variable(&mut self, kernel: &Expr) -> (Expr, bool) {
    let key = expr_to_string(kernel);
    if let Some((_, v)) = self.seen.iter().find(|(k, _)| *k == key) {
      return (v.clone(), false);
    }
    let v = self.fresh();
    self.seen.push((key, v.clone()));
    (v, true)
  }

  fn use_inverse_at(&mut self, argument: &Expr) {
    self.inverse = true;
    let key = expr_to_string(argument);
    if !self.angles.contains(&key) {
      self.angles.push(key);
    }
  }

  fn replace(&mut self, e: &Expr, vars: &[String]) -> Option<Expr> {
    if !vars.iter().any(|v| contains_var(e, v)) {
      return Some(e.clone());
    }
    match e {
      Expr::Identifier(_) => Some(e.clone()),
      Expr::UnaryOp { op, operand } => Some(Expr::UnaryOp {
        op: *op,
        operand: Box::new(self.replace(operand, vars)?),
      }),
      Expr::BinaryOp {
        op: BinaryOperator::Power,
        left,
        right,
      } => self.replace_power(left, right, vars),
      Expr::BinaryOp { op, left, right } => Some(Expr::BinaryOp {
        op: *op,
        left: Box::new(self.replace(left, vars)?),
        right: Box::new(self.replace(right, vars)?),
      }),
      Expr::FunctionCall { name, args } => match (name.as_str(), &args[..]) {
        ("Plus" | "Times", _) => Some(call(
          name,
          args
            .iter()
            .map(|a| self.replace(a, vars))
            .collect::<Option<_>>()?,
        )),
        ("Power", [base, exponent]) => self.replace_power(base, exponent, vars),
        ("Sqrt", [base]) => {
          self.replace_power(base, &make_rational(1, 2), vars)
        }
        ("Sin" | "Cos", [argument]) => {
          self.use_inverse_at(argument);
          let (cosine, new) = self.variable(&call1("Cos", argument.clone()));
          let (sine, _) = self.variable(&call1("Sin", argument.clone()));
          if new {
            self.relations.push(plus(vec![
              pow2(cosine.clone(), Expr::Integer(2)),
              pow2(sine.clone(), Expr::Integer(2)),
              Expr::Integer(-1),
            ]));
          }
          Some(if name == "Cos" { cosine } else { sine })
        }
        _ => None,
      },
      _ => None,
    }
  }

  fn replace_power(
    &mut self,
    base: &Expr,
    exponent: &Expr,
    vars: &[String],
  ) -> Option<Expr> {
    let eval = |e: Expr| crate::evaluator::evaluate_expr_to_expr(&e).ok();
    let depends = |e: &Expr| vars.iter().any(|v| contains_var(e, v));
    if !depends(exponent) {
      if let Expr::Integer(_) = exponent {
        return Some(pow2(self.replace(base, vars)?, exponent.clone()));
      }
      // base^(p/q) is w^p with w^q = base.
      let (p, q) = crate::functions::math_ast::expr_to_rational(exponent)?;
      let (root, new) = self.variable(&pow2(base.clone(), make_rational(1, q)));
      if new {
        let inner = self.replace(base, vars)?;
        let power = pow2(root.clone(), Expr::Integer(q));
        self.relations.push(eval(call1(
          "Numerator",
          call1("Together", minus2(power, inner)),
        ))?);
      }
      return Some(pow2(root, Expr::Integer(p)));
    }
    // b^(k t) is (b^t)^k for whole k.
    if depends(base) {
      return None;
    }
    let [var] = vars
      .iter()
      .filter(|v| contains_var(exponent, v))
      .collect::<Vec<_>>()[..]
    else {
      return None;
    };
    let quotient = eval(div2(exponent.clone(), Expr::Identifier(var.clone())))?;
    let Expr::Integer(k) = quotient else {
      return None;
    };
    let unit = pow2(base.clone(), Expr::Identifier(var.clone()));
    self.use_inverse_at(&unit);
    let (unit, _) = self.variable(&unit);
    Some(pow2(unit, Expr::Integer(k)))
  }
}

/// A polynomial relation left over by an elimination, as terms with integer
/// coefficients and exponents of `vars`.
struct EliminationForm {
  vars: Vec<Expr>,
  terms: Vec<(Vec<i128>, Expr)>,
  degree: i128,
}

impl EliminationForm {
  /// The terms of `polynomial` in the plain names `symbols` of `vars`.
  fn of(polynomial: &Expr, symbols: &[Expr], vars: &[Expr]) -> Option<Self> {
    let eval = |e: Expr| crate::evaluator::evaluate_expr_to_expr(&e).ok();
    let rules = eval(call(
      "CoefficientRules",
      vec![polynomial.clone(), Expr::List(symbols.to_vec().into())],
    ))?;
    let Expr::List(rules) = &rules else {
      return None;
    };
    let mut terms = Vec::new();
    for rule in rules {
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
      let exponents: Vec<i128> = exponents
        .iter()
        .map(|e| match e {
          Expr::Integer(n) => Some(*n),
          _ => None,
        })
        .collect::<Option<_>>()?;
      terms.push((exponents, replacement.as_ref().clone()));
    }
    let degree = terms.iter().map(|(e, _)| e.iter().sum()).max()?;
    Some(Self {
      vars: vars.to_vec(),
      terms,
      degree,
    })
  }

  fn sum(&self, terms: &[(Vec<i128>, Expr)], sign: i128) -> Option<Expr> {
    let products = terms
      .iter()
      .map(|(exponents, coefficient)| {
        let mut factors = vec![Expr::Integer(sign), coefficient.clone()];
        for (v, e) in self.vars.iter().zip(exponents) {
          factors.push(pow2(v.clone(), Expr::Integer(*e)));
        }
        times(factors)
      })
      .collect();
    crate::evaluator::evaluate_expr_to_expr(&plus(products)).ok()
  }

  fn variable_count(&self) -> usize {
    (0..self.vars.len())
      .filter(|&i| self.terms.iter().any(|(e, _)| e[i] > 0))
      .count()
  }

  /// The term of the highest total degree.
  fn leading(&self) -> Option<&(Vec<i128>, Expr)> {
    self
      .terms
      .iter()
      .filter(|(e, _)| e.iter().sum::<i128>() == self.degree)
      .max_by(|a, b| a.0.cmp(&b.0))
  }

  /// `p == 0` with a positive leading term.
  fn vanishing(&self) -> Expr {
    self.with_sign(1)
  }

  /// `p == 0` with a leading term of the given sign.
  fn with_sign(&self, sign: i128) -> Expr {
    let sign = match self.leading() {
      Some((_, c)) if is_negative_number(c) => -sign,
      _ => sign,
    };
    let sum = self
      .sum(&self.terms, sign)
      .unwrap_or_else(|| Expr::Integer(0));
    equation(sum, Expr::Integer(0))
  }

  /// A linear relation with its first variable alone on one side: on the
  /// right for a relation of its own (`7 + 2 y == x`), on the left within a
  /// system or when it is the only variable.
  fn linear(&self, single: bool) -> Option<Expr> {
    let first = (0..self.vars.len())
      .find(|&i| self.terms.iter().any(|(e, _)| e[i] > 0))?;
    let (own, rest): (Vec<_>, Vec<_>) =
      self.terms.iter().cloned().partition(|(e, _)| e[first] > 0);
    let sign = if is_negative_number(&own[0].1) { -1 } else { 1 };
    let own = self.sum(&own, sign)?;
    let constant = rest.iter().all(|(e, _)| e.iter().all(|&n| n == 0));
    let other = self.sum(&rest, -sign)?;
    let other = if rest.len() > 1 {
      crate::evaluator::evaluate_expr_to_expr(&call1("FactorTerms", other))
        .ok()?
    } else {
      other
    };
    Some(if !single || constant {
      equation(own, other)
    } else {
      equation(other, own)
    })
  }

  /// `rest == v^n` or `v == rest` for a variable that occurs in one term
  /// only, a linear one first and else the first one mentioned in `system`;
  /// the leading term alone when there is none.
  fn isolated(&self, system: &str) -> Option<Expr> {
    let lone = |i: usize| {
      let mut with = self.terms.iter().filter(|(e, _)| e[i] > 0);
      let term = with.next()?;
      let pure = term.0.iter().filter(|&&n| n > 0).count() == 1;
      (with.next().is_none() && pure).then(|| (i, term.0[i]))
    };
    let mut candidates: Vec<(usize, i128)> =
      (0..self.vars.len()).filter_map(lone).collect();
    let names: Vec<String> = self.vars.iter().map(expr_to_string).collect();
    candidates.sort_by_key(|&(i, n)| {
      (n != 1, system.find(&names[i]).unwrap_or(usize::MAX))
    });
    let (own, n) = match candidates.first() {
      Some(&(i, n)) => (self.terms.iter().find(|(e, _)| e[i] > 0)?, n),
      None => (self.leading()?, 1),
    };
    let rest: Vec<_> = self
      .terms
      .iter()
      .filter(|t| t.0 != own.0)
      .cloned()
      .collect();
    let sign = if is_negative_number(&own.1) { -1 } else { 1 };
    let own = self.sum(std::slice::from_ref(own), sign)?;
    let other = self.sum(&rest, -sign)?;
    Some(if n == 1 && self.degree > 1 {
      equation(own, other)
    } else {
      equation(other, own)
    })
  }
}

fn is_negative_number(e: &Expr) -> bool {
  crate::functions::math_ast::try_eval_to_f64(e).is_some_and(|v| v < 0.0)
}

/// Solve an equation for a variable, returning the value expression.
/// For `lhs == rhs`, rearranges to isolate `var`:
///   a*var + rest = 0 → var = -rest/a
fn solve_for_var(eq: &Expr, var: &str) -> Option<Expr> {
  let (lhs, rhs) = extract_eq_sides(eq)?;

  // Convert to standard form: lhs - rhs = 0
  let poly = minus2(lhs, rhs);
  let expanded = expand_and_combine(&poly);

  // Check degree
  let degree = max_power_int(&expanded, var)?;
  if degree != 1 {
    // For non-linear, fall back to Solve
    let solutions = solve_ast(&[eq.clone(), id_expr(var)]).ok()?;
    if let Expr::List(outer) = &solutions {
      for item in outer {
        if let Expr::List(inner) = item {
          for rule in inner {
            if let Expr::Rule { replacement, .. } = rule {
              return Some(simplify(expand_and_combine(replacement)));
            }
          }
        }
      }
    }
    return None;
  }

  // Linear: extract coefficient of var and constant part
  let terms = collect_additive_terms(&expanded);
  let mut coeff = Expr::Integer(0);
  let mut rest = Expr::Integer(0);

  for term in &terms {
    if let Some(c) = extract_coefficient_of_power(term, var, 1) {
      coeff = add_exprs(&coeff, &c);
    }
    if let Some(c) = extract_coefficient_of_power(term, var, 0) {
      rest = add_exprs(&rest, &c);
    }
  }

  let coeff = simplify(coeff);
  let rest = simplify(rest);

  // var = -rest / coeff
  let neg_rest = negate_expr(&rest);
  let neg_rest = simplify(expand_and_combine(&neg_rest));

  // Simplify division
  match &coeff {
    Expr::Integer(1) => Some(neg_rest),
    Expr::Integer(-1) => {
      Some(simplify(expand_and_combine(&negate_expr(&neg_rest))))
    }
    _ => Some(simplify(solve_divide(&neg_rest, &coeff))),
  }
}

/// Extract (lhs, rhs) from an equation expression
fn extract_eq_sides(eq: &Expr) -> Option<(Expr, Expr)> {
  match eq {
    Expr::Comparison {
      operands,
      operators,
    } if operands.len() == 2
      && operators.len() == 1
      && operators[0] == ComparisonOp::Equal =>
    {
      Some((operands[0].clone(), operands[1].clone()))
    }
    Expr::FunctionCall { name, args } if name == "Equal" && args.len() == 2 => {
      Some((args[0].clone(), args[1].clone()))
    }
    _ => None,
  }
}

/// Check if an expression contains a variable
pub fn contains_var(expr: &Expr, var: &str) -> bool {
  !is_constant_wrt(expr, var)
}

/// Eliminate one variable from a system of equations
fn eliminate_one_variable(
  equations: &[Expr],
  var: &str,
) -> std::vec::Vec<Expr> {
  // Find an equation containing the variable, preferring linear ones
  let mut solve_idx = None;
  let mut solve_degree = i128::MAX;

  for (i, eq) in equations.iter().enumerate() {
    if let Some((lhs, rhs)) = extract_eq_sides(eq) {
      let diff = minus2(lhs, rhs);
      let expanded = expand_and_combine(&diff);
      if contains_var(&expanded, var)
        && let Some(d) = max_power_int(&expanded, var)
        && d < solve_degree
      {
        solve_degree = d;
        solve_idx = Some(i);
        if d == 1 {
          break; // Prefer linear equations
        }
      }
    }
  }

  let Some(solve_idx) = solve_idx else {
    // Variable not found in any equation — return equations unchanged
    return equations.to_vec();
  };

  // Solve the chosen equation for the variable directly
  let chosen_eq = &equations[solve_idx];
  let Some(val) = solve_for_var(chosen_eq, var) else {
    return equations.to_vec();
  };

  // Substitute into all other equations
  let mut result = Vec::new();
  for (i, eq) in equations.iter().enumerate() {
    if i == solve_idx {
      continue; // Skip the equation we solved
    }
    let substituted = crate::syntax::substitute_variable(eq, var, &val);
    // Simplify the substituted equation
    let simplified = simplify_equation(&substituted);
    // Skip trivially true equations (True, or a == a)
    if is_trivially_true(&simplified) {
      continue;
    }
    result.push(simplified);
  }

  result
}

/// Simplify an equation by evaluating both sides
fn simplify_equation(eq: &Expr) -> Expr {
  match eq {
    Expr::Comparison {
      operands,
      operators,
    } if operands.len() == 2
      && operators.len() == 1
      && operators[0] == ComparisonOp::Equal =>
    {
      let lhs = simplify(expand_and_combine(&operands[0]));
      let rhs = simplify(expand_and_combine(&operands[1]));
      Expr::Comparison {
        operands: vec![lhs, rhs],
        operators: vec![ComparisonOp::Equal],
      }
    }
    Expr::FunctionCall { name, args } if name == "Equal" && args.len() == 2 => {
      let lhs = simplify(expand_and_combine(&args[0]));
      let rhs = simplify(expand_and_combine(&args[1]));
      Expr::Comparison {
        operands: vec![lhs, rhs],
        operators: vec![ComparisonOp::Equal],
      }
    }
    other => simplify(expand_and_combine(other)),
  }
}

/// Check if an equation is trivially true (e.g., True, or 0 == 0)
fn is_trivially_true(eq: &Expr) -> bool {
  match eq {
    Expr::Identifier(s) if s == "True" => true,
    Expr::Comparison {
      operands,
      operators,
    } if operands.len() == 2
      && operators.len() == 1
      && operators[0] == ComparisonOp::Equal =>
    {
      expr_to_string(&operands[0]) == expr_to_string(&operands[1])
    }
    _ => false,
  }
}

/// SolveAlways[eqn, vars] - find conditions on parameters for equation to hold for all values of vars
pub fn solve_always_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 2 {
    return Err(InterpreterError::EvaluationError(
      "SolveAlways expects exactly 2 arguments".into(),
    ));
  }

  let eqn = &args[0];
  let vars_arg = &args[1];

  // Extract variables: can be a single symbol or a list
  let vars: Vec<String> = match vars_arg {
    Expr::Identifier(s) => vec![s.clone()],
    Expr::List(items) => items
      .iter()
      .filter_map(|e| {
        if let Expr::Identifier(s) = e {
          Some(s.clone())
        } else {
          None
        }
      })
      .collect(),
    _ => {
      return Ok(unevaluated("SolveAlways", args));
    }
  };

  if vars.is_empty() {
    return Ok(unevaluated("SolveAlways", args));
  }

  // Handle True/False (e.g. 0 == 0 evaluates to True before reaching us)
  match eqn {
    Expr::Identifier(s) if s == "True" => {
      return Ok(Expr::List(vec![Expr::List(vec![].into())].into()));
    }
    Expr::Identifier(s) if s == "False" => {
      return Ok(Expr::List(vec![].into()));
    }
    _ => {}
  }

  // Extract the polynomial expression (LHS - RHS from equation)
  let poly_expr = match eqn {
    Expr::Comparison {
      operands,
      operators,
    } if operands.len() == 2
      && operators.len() == 1
      && operators[0] == ComparisonOp::Equal =>
    {
      // lhs == rhs => lhs - rhs
      let lhs_str = expr_to_string(&operands[0]);
      let rhs_str = expr_to_string(&operands[1]);
      format!("Expand[({lhs_str}) - ({rhs_str})]")
    }
    _ => {
      // Treat expression itself as the polynomial = 0
      let s = expr_to_string(eqn);
      format!("Expand[{s}]")
    }
  };

  // Recursively extract all leaf coefficients by expanding through each variable.
  // Start with the polynomial expression string, then for each variable extract
  // CoefficientList and recurse on the remaining variables.
  let mut leaf_coeffs: Vec<String> = Vec::new();
  extract_leaf_coefficients(&poly_expr, &vars, 0, &mut leaf_coeffs)?;

  // Filter out zeros
  leaf_coeffs.retain(|s| s != "0");

  if leaf_coeffs.is_empty() {
    return Ok(Expr::List(vec![Expr::List(vec![].into())].into()));
  }

  // Now solve: each leaf coefficient must equal zero.
  // Process sequentially, substituting already-found solutions.
  let mut rules: Vec<Expr> = Vec::new();
  let mut solved_vars = std::collections::HashSet::new();

  for coeff_str in &leaf_coeffs {
    // Parse the coefficient expression
    let Ok(coeff_expr) = crate::syntax::string_to_expr(coeff_str) else {
      continue;
    };

    // Simple case: coefficient is a single variable
    if let Expr::Identifier(s) = &coeff_expr {
      if !solved_vars.contains(s) && !vars.contains(s) {
        solved_vars.insert(s.clone());
        rules.push(rule_expr(Expr::Identifier(s.clone()), Expr::Integer(0)));
      }
      continue;
    }

    // Find free variables (parameters, not the quantified vars)
    let mut free_vars_here = std::collections::BTreeSet::new();
    collect_free_vars_sa(&coeff_expr, &vars, &mut free_vars_here);

    // Remove already-solved variables
    for sv in &solved_vars {
      free_vars_here.remove(sv);
    }

    if free_vars_here.is_empty() {
      // No free variables — nonzero constant, impossible
      // But first substitute solved values and check if it becomes zero
      let mut sub_code = format!("({coeff_str})");
      for rule in &rules {
        if let Expr::Rule {
          pattern,
          replacement,
        } = rule
        {
          let p = expr_to_string(pattern);
          let r = expr_to_string(replacement);
          sub_code = format!("({sub_code} /. {p} -> ({r}))");
        }
      }
      if let Ok(result) = crate::interpret(&sub_code)
        && result.trim() == "0"
      {
        continue;
      }
      return Ok(Expr::List(vec![].into()));
    } else if free_vars_here.len() == 1 {
      // Single free variable, try Solve
      let fv = free_vars_here.iter().next().unwrap().clone();
      let mut sub_code = format!("({coeff_str})");
      for rule in &rules {
        if let Expr::Rule {
          pattern,
          replacement,
        } = rule
        {
          let p = expr_to_string(pattern);
          let r = expr_to_string(replacement);
          sub_code = format!("({sub_code} /. {p} -> ({r}))");
        }
      }
      let solve_code = format!("Solve[({sub_code}) == 0, {fv}]");
      if let Ok(solve_result) = crate::interpret(&solve_code)
        && let Ok(result_expr) = crate::syntax::string_to_expr(&solve_result)
        && let Expr::List(outer) = &result_expr
        && let Some(Expr::List(inner)) = outer.first()
      {
        for rule_expr in inner {
          if let Expr::Rule { pattern, .. } = rule_expr
            && let Expr::Identifier(s) = pattern.as_ref()
          {
            solved_vars.insert(s.clone());
          }
          rules.push(rule_expr.clone());
        }
        continue;
      }
      // Fallback: set variable to 0
      solved_vars.insert(fv.clone());
      rules.push(rule_expr(Expr::Identifier(fv), Expr::Integer(0)));
    } else {
      // Multiple free variables: solve one at a time
      // Substitute known solutions first
      let mut sub_code = format!("({coeff_str})");
      for rule in &rules {
        if let Expr::Rule {
          pattern,
          replacement,
        } = rule
        {
          let p = expr_to_string(pattern);
          let r = expr_to_string(replacement);
          sub_code = format!("({sub_code} /. {p} -> ({r}))");
        }
      }
      // Try to solve for the first free variable
      let fv = free_vars_here.iter().next().unwrap().clone();
      let solve_code = format!("Solve[({sub_code}) == 0, {fv}]");
      if let Ok(solve_result) = crate::interpret(&solve_code)
        && let Ok(result_expr) = crate::syntax::string_to_expr(&solve_result)
        && let Expr::List(outer) = &result_expr
        && let Some(Expr::List(inner)) = outer.first()
      {
        for rule_expr in inner {
          if let Expr::Rule { pattern, .. } = rule_expr
            && let Expr::Identifier(s) = pattern.as_ref()
          {
            solved_vars.insert(s.clone());
          }
          rules.push(rule_expr.clone());
        }
        continue;
      }
      // Fallback: set all free vars to 0
      for fv in &free_vars_here {
        if !solved_vars.contains(fv) {
          solved_vars.insert(fv.clone());
          rules.push(rule_expr(Expr::Identifier(fv.clone()), Expr::Integer(0)));
        }
      }
    }
  }

  // Sort rules alphabetically by variable name to match Wolfram's ordering
  rules.sort_by(|a, b| {
    let a_name = if let Expr::Rule { pattern, .. } = a {
      if let Expr::Identifier(s) = pattern.as_ref() {
        s.as_str()
      } else {
        ""
      }
    } else {
      ""
    };
    let b_name = if let Expr::Rule { pattern, .. } = b {
      if let Expr::Identifier(s) = pattern.as_ref() {
        s.as_str()
      } else {
        ""
      }
    } else {
      ""
    };
    a_name.cmp(b_name)
  });

  Ok(Expr::List(vec![Expr::List(rules.into())].into()))
}

/// Recursively extract leaf coefficients from a polynomial expression.
/// For each variable in vars (starting at var_idx), extract CoefficientList,
/// then recurse on remaining variables for each coefficient.
fn extract_leaf_coefficients(
  poly_str: &str,
  vars: &[String],
  var_idx: usize,
  result: &mut Vec<String>,
) -> Result<(), InterpreterError> {
  if var_idx >= vars.len() {
    // No more variables to extract — this is a leaf coefficient
    // Simplify it
    let simplified = crate::interpret(&format!("Expand[{poly_str}]"))?;
    result.push(simplified.trim().to_string());
    return Ok(());
  }

  let var = &vars[var_idx];
  let coeffs_code = format!("CoefficientList[{poly_str}, {var}]");
  let coeffs_str = crate::interpret(&coeffs_code)?;
  let coeffs_expr = crate::syntax::string_to_expr(&coeffs_str)
    .unwrap_or(Expr::Identifier(coeffs_str));

  if let Expr::List(coeffs) = &coeffs_expr {
    for coeff in coeffs {
      let coeff_s = expr_to_string(coeff);
      extract_leaf_coefficients(&coeff_s, vars, var_idx + 1, result)?;
    }
  } else {
    let s = expr_to_string(&coeffs_expr);
    extract_leaf_coefficients(&s, vars, var_idx + 1, result)?;
  }
  Ok(())
}

/// Collect all identifiers from an expression that are NOT in the excluded set
fn collect_free_vars_sa(
  expr: &Expr,
  excluded: &[String],
  result: &mut std::collections::BTreeSet<String>,
) {
  match expr {
    Expr::Identifier(s)
      if !excluded.contains(s)
        && !is_builtin_constant_sa(s)
        && s.chars().next().is_some_and(char::is_alphabetic) =>
    {
      result.insert(s.clone());
    }
    Expr::List(items) => {
      for item in items {
        collect_free_vars_sa(item, excluded, result);
      }
    }
    Expr::FunctionCall { args, .. } => {
      for arg in args {
        collect_free_vars_sa(arg, excluded, result);
      }
    }
    Expr::BinaryOp { left, right, .. } => {
      collect_free_vars_sa(left, excluded, result);
      collect_free_vars_sa(right, excluded, result);
    }
    Expr::UnaryOp { operand, .. } => {
      collect_free_vars_sa(operand, excluded, result);
    }
    Expr::Comparison { operands, .. } => {
      for op in operands {
        collect_free_vars_sa(op, excluded, result);
      }
    }
    _ => {}
  }
}

pub fn is_builtin_constant_sa(s: &str) -> bool {
  matches!(
    s,
    "Pi"
      | "E"
      | "I"
      | "Infinity"
      | "True"
      | "False"
      | "Null"
      | "None"
      | "All"
      | "Automatic"
      | "ComplexInfinity"
      | "Indeterminate"
      | "EulerGamma"
      | "GoldenRatio"
      | "Degree"
      | "Catalan"
  )
}

/// Normalize an Eliminate result equation to match Wolfram's canonical form.
/// - Single variable, linear: solve for the variable → var == value
/// - Multi-variable, linear: isolate alphabetically first variable on RHS
/// - Non-linear: move everything to LHS → poly == 0
fn normalize_eliminate_result(eq: &Expr, _eliminated_vars: &[String]) -> Expr {
  let Some((lhs, rhs)) = extract_eq_sides(eq) else {
    return eq.clone();
  };

  // Convert to standard form: lhs - rhs = 0
  let diff = minus2(lhs.clone(), rhs.clone());
  let expanded = simplify(expand_and_combine(&diff));

  // Collect free variables in the result
  let mut vars_in_result = Vec::new();
  collect_free_vars(&expanded, &mut vars_in_result);
  vars_in_result.sort();
  vars_in_result.dedup();

  // Collect additive terms
  let terms = collect_additive_terms(&expanded);

  // Check if the equation is linear: each term involves at most one variable to power 1
  let is_linear = terms.iter().all(|term| {
    let mut term_vars = Vec::new();
    collect_free_vars(term, &mut term_vars);
    term_vars.sort();
    term_vars.dedup();
    if term_vars.is_empty() {
      return true; // constant term
    }
    if term_vars.len() > 1 {
      return false; // product of variables
    }
    max_power_int(term, &term_vars[0]).is_some_and(|d| d <= 1)
  });

  // Single variable, linear: solve for it → var == value
  if vars_in_result.len() == 1 && is_linear {
    let var = &vars_in_result[0];
    let mut coeff = Expr::Integer(0);
    let mut rest = Expr::Integer(0);

    for term in &terms {
      if let Some(c) = extract_coefficient_of_power(term, var, 1) {
        coeff = add_exprs(&coeff, &c);
      }
      if let Some(c) = extract_coefficient_of_power(term, var, 0) {
        rest = add_exprs(&rest, &c);
      }
    }

    let coeff = simplify(coeff);
    let rest = simplify(rest);

    // With integer coefficients, Wolfram keeps the eliminated equation as a
    // primitive polynomial (content-reduced, positive leading coefficient)
    // rather than solving for the variable: `2 x == 3`, not `x == 3/2`. Only
    // when the content divides the constant evenly does it become `x == k`.
    if let (Expr::Integer(c), Expr::Integer(r)) = (&coeff, &rest) {
      let (r, c) = rat_reduce(*r, *c);
      // c*var + r == 0  =>  c*var == -r
      let lhs = if c == 1 {
        Expr::Identifier(var.clone())
      } else {
        times2(Expr::Integer(c), Expr::Identifier(var.clone()))
      };
      return Expr::Comparison {
        operands: vec![lhs, Expr::Integer(-r)],
        operators: vec![ComparisonOp::Equal],
      };
    }

    let neg_rest = simplify(expand_and_combine(&negate_expr(&rest)));

    let val = match &coeff {
      Expr::Integer(1) => neg_rest,
      Expr::Integer(-1) => {
        simplify(expand_and_combine(&negate_expr(&neg_rest)))
      }
      _ => simplify(solve_divide(&neg_rest, &coeff)),
    };

    return Expr::Comparison {
      operands: vec![Expr::Identifier(var.clone()), val],
      operators: vec![ComparisonOp::Equal],
    };
  }

  // Multi-variable, linear: isolate alphabetically first variable on RHS
  if is_linear && vars_in_result.len() > 1 {
    let first_var = vars_in_result[0].clone();

    // Get the coefficient of first_var in the polynomial
    let mut first_coeff = Expr::Integer(0);
    for term in &terms {
      if let Some(c) = extract_coefficient_of_power(term, &first_var, 1) {
        first_coeff = add_exprs(&first_coeff, &c);
      }
    }
    let first_coeff = simplify(first_coeff);

    // We want the first_var to have a negative coefficient in the polynomial,
    // so that when we move it to the RHS and negate, it becomes positive.
    let coeff_is_positive = matches!(&first_coeff, Expr::Integer(n) if *n > 0);

    let final_terms: Vec<Expr> = if coeff_is_positive {
      terms.iter().map(negate_expr).collect()
    } else {
      terms
    };

    // Split into first_var terms and other terms
    let mut lhs_terms: Vec<Expr> = Vec::new();
    let mut rhs_neg_terms: Vec<Expr> = Vec::new();

    for term in &final_terms {
      if contains_var(term, &first_var) {
        rhs_neg_terms.push(term.clone());
      } else {
        lhs_terms.push(term.clone());
      }
    }

    // Build LHS: sum of non-first_var terms
    let lhs_expr = if lhs_terms.is_empty() {
      Expr::Integer(0)
    } else {
      let mut result = lhs_terms[0].clone();
      for term in &lhs_terms[1..] {
        result = plus2(result, term.clone());
      }
      simplify(expand_and_combine(&result))
    };

    // Build RHS: negate the first_var terms (moving from LHS to RHS)
    let rhs_sum = if rhs_neg_terms.is_empty() {
      Expr::Integer(0)
    } else {
      let mut result = rhs_neg_terms[0].clone();
      for term in &rhs_neg_terms[1..] {
        result = plus2(result, term.clone());
      }
      result
    };
    let rhs_expr = simplify(expand_and_combine(&negate_expr(&rhs_sum)));

    return Expr::Comparison {
      operands: vec![lhs_expr, rhs_expr],
      operators: vec![ComparisonOp::Equal],
    };
  }

  // Non-linear: (rhs - lhs) == 0
  let neg_diff = minus2(rhs, lhs);
  let expanded_neg = simplify(expand_and_combine(&neg_diff));

  Expr::Comparison {
    operands: vec![expanded_neg, Expr::Integer(0)],
    operators: vec![ComparisonOp::Equal],
  }
}

/// Collect free variable names from an expression
fn collect_free_vars(expr: &Expr, vars: &mut Vec<String>) {
  match expr {
    Expr::Identifier(name) if !is_builtin_constant_sa(name) => {
      vars.push(name.clone());
    }
    Expr::FunctionCall { args, .. } => {
      for arg in args {
        collect_free_vars(arg, vars);
      }
    }
    Expr::BinaryOp { left, right, .. } => {
      collect_free_vars(left, vars);
      collect_free_vars(right, vars);
    }
    Expr::UnaryOp { operand, .. } => collect_free_vars(operand, vars),
    Expr::List(items) => {
      for item in items {
        collect_free_vars(item, vars);
      }
    }
    Expr::CompoundExpr(items) => {
      for item in items {
        collect_free_vars(item, vars);
      }
    }
    _ => {}
  }
}
