//! Resolve[Exists[...]/ForAll[...], Reals] — quantifier elimination for
//! univariate polynomial conditions, matching wolframscript:
//! parameter-free formulas decide via Reduce (with complex solutions
//! discarded over the reals), and the parametrized doc-example families
//! Exists[x, x^even == c] -> c >= 0 and ForAll[x, x^even + c > 0] ->
//! c > 0 return their conditions.

#[allow(unused_imports)]
use super::*;
use crate::functions::math_ast::rat_reduce;

fn relation_name(op: ComparisonOp) -> Option<&'static str> {
  match op {
    ComparisonOp::Less => Some("Less"),
    ComparisonOp::LessEqual => Some("LessEqual"),
    ComparisonOp::Greater => Some("Greater"),
    ComparisonOp::GreaterEqual => Some("GreaterEqual"),
    _ => None,
  }
}

/// `Exists[x, f[x] == c]` for a symbol `c`: the condition on `c` for being a
/// value of `f`.
fn attained_values(var: &str, cond: &Expr, over_reals: bool) -> Option<Expr> {
  use crate::evaluator::evaluate_function_call_ast as call_fn;
  use crate::functions::polynomial_ast::{is_polynomial, max_power_int};
  let Expr::Comparison {
    operands,
    operators,
  } = cond
  else {
    return None;
  };
  let ([lhs, rhs], [ComparisonOp::Equal]) =
    (operands.as_slice(), operators.as_slice())
  else {
    return None;
  };
  let (f, c) = match (lhs, rhs) {
    (f, c @ Expr::Identifier(name)) | (c @ Expr::Identifier(name), f)
      if name != var && !has_free_symbol(f, var) =>
    {
      (f, c)
    }
    _ => return None,
  };
  let zero = Expr::Integer(0);
  let unequal = |lhs: Expr| Expr::Comparison {
    operands: vec![lhs, zero.clone()],
    operators: vec![ComparisonOp::NotEqual],
  };
  let together = call_fn("Together", std::slice::from_ref(f)).ok()?;
  let num = call_fn("Numerator", std::slice::from_ref(&together)).ok()?;
  let den = call_fn("Denominator", std::slice::from_ref(&together)).ok()?;
  if is_polynomial(&num, var) && is_polynomial(&den, var) {
    let degree = |e: &Expr| max_power_int(e, var).unwrap_or(0);
    let (n, d) = (degree(&num), degree(&den));
    // Every value but the one at infinity.
    if d == 1 && n <= 1 {
      let lead = |e: &Expr| {
        call_fn("Coefficient", &[e.clone(), id_expr(var), Expr::Integer(1)])
          .ok()
      };
      let limit = crate::evaluator::evaluate_expr_to_expr(&div2(
        lead(&num)?,
        lead(&den)?,
      ))
      .ok()?;
      return crate::evaluator::evaluate_expr_to_expr(&unequal(minus2(
        c.clone(),
        limit,
      )))
      .ok();
    }
    if !over_reals {
      return match (n, d) {
        (1.., 0) => Some(bool_expr(true)),
        (0, 1..) => Some(unequal(c.clone())),
        _ => None,
      };
    }
  } else if !over_reals {
    return None;
  }
  let range = crate::quietly(|| {
    call_fn("FunctionRange", &[f.clone(), id_expr(var), c.clone()])
  })
  .ok()?;
  // A chain is written as `Inequality[-1, LessEqual, c, LessEqual, 1]`.
  if let Expr::Comparison {
    operands,
    operators,
  } = &range
    && let ([low, middle, high], [first, second]) =
      (operands.as_slice(), operators.as_slice())
    && let (Some(first), Some(second)) =
      (relation_name(*first), relation_name(*second))
  {
    return Some(call(
      "Inequality",
      vec![
        low.clone(),
        id_expr(first),
        middle.clone(),
        id_expr(second),
        high.clone(),
      ],
    ));
  }
  (!matches!(&range, Expr::FunctionCall { name, .. } if name == "FunctionRange"))
    .then_some(range)
}

/// Whether a power with a fraction for its exponent occurs in `e`.
fn has_fractional_power(e: &Expr) -> bool {
  crate::functions::symbolic_sums::as_power(e).is_some_and(|(base, power)| {
    !crate::functions::predicate_ast::is_numeric_q(&base)
      && crate::functions::math_ast::expr_to_rational(&power)
        .is_some_and(|(_, q)| q != 1)
  }) || crate::syntax::any_child(e, &mut has_fractional_power)
}

pub fn resolve_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let unevaluated = |args: &[Expr]| unevaluated("Resolve", args);
  if args.is_empty() || args.len() > 2 {
    return Ok(unevaluated(args));
  }
  // Without a quantifier there is nothing to eliminate: the condition comes
  // back as it is (`Resolve[x > 0 && x < -1]` stays a conjunction).
  if !has_quantifier(&args[0]) {
    return Ok(args[0].clone());
  }
  // Machine numbers are made exact and back.
  if crate::syntax::contains_inexact(&args[0]) {
    let mut exact = args.to_vec();
    exact[0] = crate::evaluator::evaluate_function_call_ast(
      "Rationalize",
      &[args[0].clone(), Expr::Integer(0)],
    )?;
    if !crate::syntax::contains_inexact(&exact[0]) {
      let result = crate::quietly(|| resolve_ast(&exact))?;
      if matches!(&result, Expr::FunctionCall { name, .. } if name == "Resolve")
      {
        return Ok(unevaluated(args));
      }
      if has_fractional_power(&exact[0]) {
        crate::emit_message(
          "Resolve::ratnz: Resolve was unable to eliminate quantifiers from \
           the system with inexact coefficients. The answer was obtained by \
           eliminating quantifiers from a corresponding exact system and \
           numericizing the result.",
        );
      }
      return Ok(
        crate::functions::polynomial_ast::numericized(result.clone())
          .unwrap_or(result),
      );
    }
  }
  // A condition on the variables is part of the statement.
  if let Expr::FunctionCall { name, args: parts } = &args[0]
    && matches!(name.as_str(), "Exists" | "ForAll")
    && let [variables, condition, statement] = &parts[..]
  {
    let whole = if name == "Exists" {
      call("And", vec![condition.clone(), statement.clone()])
    } else {
      call(
        "Or",
        vec![call1("Not", condition.clone()), statement.clone()],
      )
    };
    let whole = crate::evaluator::evaluate_expr_to_expr(&whole)?;
    let mut simpler = args.to_vec();
    simpler[0] = call(name, vec![variables.clone(), whole]);
    let resolved = resolve_ast(&simpler)?;
    return Ok(
      if matches!(&resolved, Expr::FunctionCall { name, .. } if name == "Resolve")
      {
        unevaluated(args)
      } else {
        resolved
      },
    );
  }
  // Quantifiers over variables used only as truth values (no domain, or the
  // domain `Booleans`) are eliminated by expanding them over True and False.
  if (args.len() == 1
    || matches!(&args[1], Expr::Identifier(d) if d == "Booleans"))
    && let Some(result) = eliminate_boolean_quantifiers(&args[0])?
  {
    return Ok(result);
  }
  if let Some(result) =
    crate::functions::polynomial_ast::try_linear_rational_resolve(args)
  {
    return Ok(result);
  }
  if let Some(result) =
    crate::functions::polynomial_ast::try_linear_integer_resolve(args)
  {
    return Ok(result);
  }
  // Optional domain: only Reals (or omitted, which defaults to complexes
  // in Wolfram, but the rules below are domain-agnostic for the
  // supported families)
  if args.len() == 2 && !matches!(&args[1], Expr::Identifier(d) if d == "Reals")
  {
    return Ok(unevaluated(args));
  }
  let over_reals = args.len() == 2;

  let (head, vars, cond) = match &args[0] {
    Expr::FunctionCall { name, args: qargs }
      if (name == "Exists" || name == "ForAll") && qargs.len() == 2 =>
    {
      let vars = match &qargs[0] {
        Expr::Identifier(v) => vec![v.clone()],
        Expr::List(items) => {
          let mut vs = Vec::with_capacity(items.len());
          for it in items {
            match it {
              Expr::Identifier(v) => vs.push(v.clone()),
              _ => return Ok(unevaluated(args)),
            }
          }
          vs
        }
        _ => return Ok(unevaluated(args)),
      };
      if vars.is_empty() {
        return Ok(unevaluated(args));
      }
      (name.as_str(), vars, qargs[1].clone())
    }
    _ => return Ok(unevaluated(args)),
  };

  if let Some(result) = parametric_bound(head, &vars, &cond, over_reals) {
    return Ok(result);
  }

  // Several bound variables: use the separable-interval decision procedure.
  if vars.len() > 1 {
    return Ok(
      resolve_multivar(head, &vars, &cond, over_reals)
        .unwrap_or_else(|| unevaluated(args)),
    );
  }
  let var = vars[0].clone();

  let truth = |b: bool| Ok(bool_expr(b));

  // Parametrized templates
  if let Some(result) = parametric_template(head, &var, &cond) {
    return Ok(result);
  }

  if head == "Exists"
    && let Some(result) = attained_values(&var, &cond, over_reals)
  {
    return Ok(result);
  }

  // Parameter-free path: decide via Reduce
  if has_free_symbol(&cond, &var) {
    return Ok(unevaluated(args));
  }
  match head {
    "Exists" => {
      let reduced = crate::evaluator::evaluate_expr_to_expr(&call(
        "Reduce",
        if over_reals {
          vec![
            cond.clone(),
            Expr::Identifier(var.clone()),
            Expr::Identifier("Reals".to_string()),
          ]
        } else {
          vec![cond.clone(), Expr::Identifier(var.clone())]
        },
      ))?;
      match &reduced {
        Expr::Identifier(s) if s == "False" => truth(false),
        Expr::Identifier(s) if s == "True" => truth(true),
        Expr::FunctionCall { name, .. } if name == "Reduce" => {
          Ok(unevaluated(args))
        }
        solution => {
          if over_reals {
            // Discard complex solution branches
            truth(any_real_branch(solution))
          } else {
            truth(true)
          }
        }
      }
    }
    "ForAll" => {
      // ForAll[x, cond] == !Exists[x, !cond] for invertible comparisons
      let Some(negated) = negate_comparison(&cond) else {
        return Ok(unevaluated(args));
      };
      let reduced = crate::evaluator::evaluate_expr_to_expr(&call(
        "Reduce",
        vec![negated, Expr::Identifier(var.clone())],
      ))?;
      match &reduced {
        Expr::Identifier(s) if s == "False" => truth(true),
        Expr::Identifier(s) if s == "True" => truth(false),
        Expr::FunctionCall { name, .. } if name == "Reduce" => {
          Ok(unevaluated(args))
        }
        solution => {
          if over_reals {
            truth(!any_real_branch(solution))
          } else {
            truth(false)
          }
        }
      }
    }
    _ => Ok(unevaluated(args)),
  }
}

/// Does `e` contain an `Exists` or `ForAll`?
fn has_quantifier(e: &Expr) -> bool {
  matches!(e, Expr::FunctionCall { name, .. }
    if name == "Exists" || name == "ForAll")
    || crate::syntax::expr_children(e)
      .into_iter()
      .any(has_quantifier)
}

/// Heads whose arguments are all truth values.
const LOGICAL_HEADS: &[&str] = &[
  "And",
  "Or",
  "Not",
  "Xor",
  "Xnor",
  "Nand",
  "Nor",
  "Implies",
  "Equivalent",
  "Majority",
];

/// Does `var` occur in `expr` at all?
fn mentions(expr: &Expr, var: &str) -> bool {
  match expr {
    Expr::Identifier(s) => s == var,
    _ => crate::syntax::expr_children(expr)
      .into_iter()
      .any(|c| mentions(c, var)),
  }
}

/// Every occurrence of `var` in `expr` stands where a truth value belongs:
/// an argument of a logical connective, of an applied `BooleanFunction`, or
/// the body of a nested quantifier. `boolean_pos` says whether `expr` itself
/// is in such a position.
fn only_boolean_uses(expr: &Expr, var: &str, boolean_pos: bool) -> bool {
  match expr {
    Expr::Identifier(s) if s == var => boolean_pos,
    Expr::FunctionCall { name, args }
      if LOGICAL_HEADS.contains(&name.as_str()) =>
    {
      args.iter().all(|a| only_boolean_uses(a, var, true))
    }
    Expr::FunctionCall { name, args }
      if (name == "Exists" || name == "ForAll")
        && (2..=3).contains(&args.len()) =>
    {
      args[1..].iter().all(|a| only_boolean_uses(a, var, true))
    }
    Expr::BinaryOp {
      op: BinaryOperator::And | BinaryOperator::Or,
      left,
      right,
    } => {
      only_boolean_uses(left, var, true) && only_boolean_uses(right, var, true)
    }
    Expr::UnaryOp {
      op: UnaryOperator::Not,
      operand,
    } => only_boolean_uses(operand, var, true),
    Expr::CurriedCall { func, args }
      if matches!(&**func, Expr::FunctionCall { name, .. }
        if name == "BooleanFunction") =>
    {
      !mentions(func, var)
        && args.iter().all(|a| only_boolean_uses(a, var, true))
    }
    _ => !mentions(expr, var),
  }
}

/// Eliminate every `Exists`/`ForAll` in `expr` whose bound variables are
/// used only as truth values, by expanding it into a disjunction (resp.
/// conjunction) over True and False. Quantifiers may be nested and may sit
/// inside logical connectives. `None` when some quantifier is not of that
/// kind (or appears in a non-logical position).
fn eliminate_boolean_quantifiers(
  expr: &Expr,
) -> Result<Option<Expr>, InterpreterError> {
  let eval = crate::evaluator::evaluate_expr_to_expr;
  let Some(expanded) = expand_boolean_quantifiers(expr)? else {
    return Ok(None);
  };
  let result = eval(&expanded)?;
  if matches!(&result, Expr::Identifier(s) if s == "True" || s == "False") {
    return Ok(Some(result));
  }
  // A formula left in the free variables comes back in minimal
  // disjunctive form, as Wolfram's Resolve gives it.
  let minimized = eval(&call("BooleanMinimize", vec![result.clone()]))?;
  Ok(Some(match &minimized {
    Expr::FunctionCall { name, .. } if name == "BooleanMinimize" => result,
    _ => minimized,
  }))
}

fn expand_boolean_quantifiers(
  expr: &Expr,
) -> Result<Option<Expr>, InterpreterError> {
  let eval = crate::evaluator::evaluate_expr_to_expr;
  match expr {
    Expr::FunctionCall { name, args }
      if (name == "Exists" || name == "ForAll")
        && (2..=3).contains(&args.len()) =>
    {
      let vars: Vec<String> = match &args[0] {
        Expr::Identifier(v) => vec![v.clone()],
        Expr::List(items) if !items.is_empty() => {
          let mut vs = Vec::with_capacity(items.len());
          for it in items {
            match it {
              Expr::Identifier(v) => vs.push(v.clone()),
              _ => return Ok(None),
            }
          }
          vs
        }
        _ => return Ok(None),
      };
      // Inner quantifiers first.
      let mut parts = Vec::with_capacity(args.len() - 1);
      for a in &args[1..] {
        match expand_boolean_quantifiers(a)? {
          Some(e) => parts.push(e),
          None => return Ok(None),
        }
      }
      if !vars
        .iter()
        .all(|v| parts.iter().all(|p| only_boolean_uses(p, v, true)))
      {
        return Ok(None);
      }
      let exists = name == "Exists";
      // Exists[x, cond, body] ranges over the x satisfying cond.
      let mut body = match parts.as_slice() {
        [b] => b.clone(),
        [cond, b] if exists => call("And", vec![cond.clone(), b.clone()]),
        [cond, b] => call("Implies", vec![cond.clone(), b.clone()]),
        _ => return Ok(None),
      };
      let joiner = if exists { "Or" } else { "And" };
      for v in vars.iter().rev() {
        let cases = [true, false]
          .iter()
          .map(|&b| crate::syntax::substitute_variable(&body, v, &bool_expr(b)))
          .collect();
        body = eval(&call(joiner, cases))?;
      }
      Ok(Some(body))
    }
    Expr::FunctionCall { name, args }
      if LOGICAL_HEADS.contains(&name.as_str()) =>
    {
      let mut new_args = Vec::with_capacity(args.len());
      for a in args {
        match expand_boolean_quantifiers(a)? {
          Some(e) => new_args.push(e),
          None => return Ok(None),
        }
      }
      Ok(Some(call(name, new_args)))
    }
    Expr::BinaryOp {
      op: op @ (BinaryOperator::And | BinaryOperator::Or),
      left,
      right,
    } => {
      let (Some(l), Some(r)) = (
        expand_boolean_quantifiers(left)?,
        expand_boolean_quantifiers(right)?,
      ) else {
        return Ok(None);
      };
      Ok(Some(Expr::BinaryOp {
        op: *op,
        left: Box::new(l),
        right: Box::new(r),
      }))
    }
    Expr::UnaryOp {
      op: UnaryOperator::Not,
      operand,
    } => Ok(expand_boolean_quantifiers(operand)?.map(|o| Expr::UnaryOp {
      op: UnaryOperator::Not,
      operand: Box::new(o),
    })),
    other if has_quantifier(other) => Ok(None),
    other => Ok(Some(other.clone())),
  }
}

/// The documented parametrized families:
/// Exists[x, x^even == c] -> c >= 0
/// ForAll[x, x^even + c > 0] -> c > 0 (and >= 0 for GreaterEqual)
fn parametric_template(head: &str, var: &str, cond: &Expr) -> Option<Expr> {
  let (operands, op) = match cond {
    Expr::Comparison {
      operands,
      operators,
    } if operands.len() == 2 && operators.len() == 1 => {
      (operands, operators[0])
    }
    _ => return None,
  };
  let is_even_power_of_var = |e: &Expr| -> bool {
    let (base, exp) = match e {
      Expr::FunctionCall { name, args }
        if name == "Power" && args.len() == 2 =>
      {
        (&args[0], &args[1])
      }
      Expr::BinaryOp {
        op: BinaryOperator::Power,
        left,
        right,
      } => (&**left as &Expr, &**right as &Expr),
      _ => return false,
    };
    matches!(base, Expr::Identifier(v) if v == var)
      && matches!(exp, Expr::Integer(k) if *k >= 2 && k % 2 == 0)
  };
  let free_symbol = |e: &Expr| -> Option<Expr> {
    match e {
      Expr::Identifier(s) if s != var => Some(e.clone()),
      _ => None,
    }
  };

  match head {
    // Exists[x, x^even == c]
    "Exists" if op == ComparisonOp::Equal => {
      let c = if is_even_power_of_var(&operands[0]) {
        free_symbol(&operands[1])?
      } else if is_even_power_of_var(&operands[1]) {
        free_symbol(&operands[0])?
      } else {
        return None;
      };
      Some(Expr::Comparison {
        operands: vec![c, Expr::Integer(0)],
        operators: vec![ComparisonOp::GreaterEqual],
      })
    }
    // ForAll[x, x^even + c > 0] (Plus arrives canonically as c + x^even)
    "ForAll"
      if (op == ComparisonOp::Greater || op == ComparisonOp::GreaterEqual)
        && matches!(&operands[1], Expr::Integer(0)) =>
    {
      let terms: Vec<&Expr> = match &operands[0] {
        Expr::FunctionCall { name, args }
          if name == "Plus" && args.len() == 2 =>
        {
          args.iter().collect()
        }
        _ => return None,
      };
      let c = if is_even_power_of_var(terms[1]) {
        free_symbol(terms[0])?
      } else if is_even_power_of_var(terms[0]) {
        free_symbol(terms[1])?
      } else {
        return None;
      };
      Some(Expr::Comparison {
        operands: vec![c, Expr::Integer(0)],
        operators: vec![op],
      })
    }
    _ => None,
  }
}

/// Any identifier other than `var` (and protected constants)?
fn has_free_symbol(expr: &Expr, var: &str) -> bool {
  match expr {
    Expr::Identifier(s) => {
      s != var && !matches!(s.as_str(), "True" | "False" | "Pi" | "E" | "I")
    }
    Expr::Constant(_) => false,
    Expr::FunctionCall { args, .. } | Expr::List(args) => {
      args.iter().any(|a| has_free_symbol(a, var))
    }
    Expr::Comparison { operands, .. } => {
      operands.iter().any(|a| has_free_symbol(a, var))
    }
    Expr::BinaryOp { left, right, .. } => {
      has_free_symbol(left, var) || has_free_symbol(right, var)
    }
    Expr::UnaryOp { operand, .. } => has_free_symbol(operand, var),
    _ => false,
  }
}

/// Negate a simple comparison (chains and equations stay unsupported).
fn negate_comparison(cond: &Expr) -> Option<Expr> {
  match cond {
    Expr::Comparison {
      operands,
      operators,
    } if operands.len() == 2 && operators.len() == 1 => {
      let flipped = match operators[0] {
        ComparisonOp::Less => ComparisonOp::GreaterEqual,
        ComparisonOp::LessEqual => ComparisonOp::Greater,
        ComparisonOp::Greater => ComparisonOp::LessEqual,
        ComparisonOp::GreaterEqual => ComparisonOp::Less,
        _ => return None,
      };
      Some(Expr::Comparison {
        operands: operands.clone(),
        operators: vec![flipped],
      })
    }
    _ => None,
  }
}

/// Does any Or-branch of a Reduce solution avoid the imaginary unit?
fn any_real_branch(solution: &Expr) -> bool {
  let branches: Vec<&Expr> = match solution {
    Expr::FunctionCall { name, args } if name == "Or" => args.iter().collect(),
    other => vec![other],
  };
  branches.iter().any(|b| !contains_imaginary(b))
}

fn contains_imaginary(expr: &Expr) -> bool {
  match expr {
    Expr::Identifier(s) | Expr::Constant(s) => s == "I",
    Expr::FunctionCall { args, .. } | Expr::List(args) => {
      args.iter().any(contains_imaginary)
    }
    Expr::Comparison { operands, .. } => {
      operands.iter().any(contains_imaginary)
    }
    Expr::BinaryOp { left, right, .. } => {
      contains_imaginary(left) || contains_imaginary(right)
    }
    Expr::UnaryOp { operand, .. } => contains_imaginary(operand),
    _ => false,
  }
}

// ─── Multivariate, parameter-free quantifier elimination ───────────────
//
// Decides `Resolve[Exists[{x, y, ...}, cond]]` and the `ForAll` dual for a
// single polynomial comparison whose polynomial is *additively separable*:
// every bound variable occurs in exactly one monomial term, e.g.
// `x^2 + y^2 - 1`. The achievable value set of such a polynomial is the
// Minkowski sum of the per-term ranges, which is a single real interval, so
// existence/universality reduce to interval membership/containment.
//
// Semantics matched against wolframscript:
//  * inequalities (<, <=, >, >=) are always decided over the reals — the
//    order relation forces real values regardless of the stated domain;
//  * equations (==, !=) use the stated domain: the complexes by default,
//    the reals when `Reals` is given. Over the algebraically closed
//    complexes a non-constant polynomial always has zeros (and a non-empty
//    complement), so those collapse without needing separability.

/// Extract a rational literal (`Integer` or `Rational[n, d]`) from a leaf.
fn expr_to_rational(e: &Expr) -> Option<(i128, i128)> {
  match e {
    Expr::Integer(n) => Some((*n, 1)),
    Expr::FunctionCall { name, args }
      if name == "Rational" && args.len() == 2 =>
    {
      match (&args[0], &args[1]) {
        (Expr::Integer(n), Expr::Integer(d)) if *d != 0 => Some((*n, *d)),
        _ => None,
      }
    }
    _ => None,
  }
}

/// Normalized rational (sign kept in the numerator).
#[derive(Clone, Copy)]
struct Q {
  n: i128,
  d: i128,
}

impl Q {
  fn int(n: i128) -> Self {
    Self { n, d: 1 }
  }
  fn new(n: i128, d: i128) -> Self {
    let (n, d) = rat_reduce(n, d);
    Self { n, d }
  }
  fn add(self, o: Self) -> Self {
    Self::new(self.n * o.d + o.n * self.d, self.d * o.d)
  }
  fn mul(self, o: Self) -> Self {
    Self::new(self.n * o.n, self.d * o.d)
  }
  fn neg(self) -> Self {
    Self {
      n: -self.n,
      d: self.d,
    }
  }
  fn is_zero(self) -> bool {
    self.n == 0
  }
  fn sign(self) -> i32 {
    self.n.signum() as i32
  }
  fn cmp(self, o: Self) -> std::cmp::Ordering {
    (self.n * o.d).cmp(&(o.n * self.d))
  }
}

/// A real interval. `None` on a side means unbounded (±∞); the `bool` flags
/// whether a finite endpoint is included (closed).
struct Interval {
  lo: Option<(Q, bool)>,
  hi: Option<(Q, bool)>,
}

/// A quantified inequality between a polynomial in the bound variables, each
/// in terms of its own, and an expression of parameters: the condition on the
/// parameters from the range of the polynomial.
fn parametric_bound(
  head: &str,
  vars: &[String],
  cond: &Expr,
  over_reals: bool,
) -> Option<Expr> {
  use crate::functions::polynomial_ast::{
    collect_additive_terms, contains_var, is_polynomial,
  };
  let eval = |name: &str, args: &[Expr]| {
    crate::quietly(|| crate::evaluator::evaluate_function_call_ast(name, args))
      .ok()
  };
  let Expr::Comparison {
    operands,
    operators,
  } = cond
  else {
    return None;
  };
  let ([lhs, rhs], [op]) = (&operands[..], &operators[..]) else {
    return None;
  };
  let difference = eval("Expand", &[minus2(lhs.clone(), rhs.clone())])?;
  // A term of parameters goes to `free`, one of a bound variable to `bound`,
  // a number to neither.
  let mut parameters: Vec<String> = Vec::new();
  let mut free = Vec::new();
  let mut constant = Vec::new();
  let mut bound: Vec<Vec<Expr>> = vec![Vec::new(); vars.len()];
  for term in collect_additive_terms(&difference) {
    let used: Vec<usize> = (0..vars.len())
      .filter(|&i| contains_var(&term, &vars[i]))
      .collect();
    match &used[..] {
      [] if crate::functions::predicate_ast::is_numeric_q(&term) => {
        constant.push(term);
      }
      [] => {
        let variables = eval("Variables", std::slice::from_ref(&term))?;
        let Expr::List(names) = &variables else {
          return None;
        };
        for name in names {
          let Expr::Identifier(name) = name else {
            return None;
          };
          if !parameters.contains(name) {
            parameters.push(name.clone());
          }
        }
        free.push(term);
      }
      [i] => {
        if !is_polynomial(&term, &vars[*i]) || has_free_symbol(&term, &vars[*i])
        {
          return None;
        }
        bound[*i].push(term);
      }
      _ => return None,
    }
  }
  if parameters.is_empty() || bound.iter().any(Vec::is_empty) {
    return None;
  }
  parameters.sort();
  let truth = |b: bool| Some(bool_expr(b));
  // Over the complex numbers a polynomial takes every value.
  let equation = matches!(op, ComparisonOp::Equal | ComparisonOp::NotEqual);
  if equation && !over_reals {
    return truth(head == "Exists");
  }
  if matches!((head, op), ("Exists", ComparisonOp::NotEqual))
    || matches!((head, op), ("ForAll", ComparisonOp::Equal))
  {
    return truth(head == "Exists");
  }
  let end = |name: &str| -> Option<Expr> {
    let ends = vars
      .iter()
      .zip(&bound)
      .map(|(v, terms)| eval(name, &[plus(terms.clone()), id_expr(v)]))
      .collect::<Option<Vec<_>>>()?;
    let total = eval("Plus", &ends)?;
    (crate::functions::predicate_ast::is_numeric_q(&total)
      || crate::functions::calculus_ast::is_infinity(&total)
      || crate::functions::calculus_ast::is_negative_infinity(&total))
    .then_some(total)
  };
  // The relation that has to hold between the end of the range and 0.
  let (name, relation) = match (head, op) {
    ("Exists", ComparisonOp::Less | ComparisonOp::LessEqual)
    | ("ForAll", ComparisonOp::Greater | ComparisonOp::GreaterEqual) => {
      ("MinValue", *op)
    }
    ("Exists", ComparisonOp::Greater | ComparisonOp::GreaterEqual)
    | ("ForAll", ComparisonOp::Less | ComparisonOp::LessEqual) => {
      ("MaxValue", *op)
    }
    // (Every value on one side of the polynomial's.)
    ("ForAll", ComparisonOp::NotEqual) => {
      let (low, high) = (end("MinValue")?, end("MaxValue")?);
      let bounded_below =
        !crate::functions::calculus_ast::is_negative_infinity(&low);
      let bounded_above = !crate::functions::calculus_ast::is_infinity(&high);
      match (bounded_below, bounded_above) {
        (false, false) => return truth(false),
        (true, false) => ("MinValue", ComparisonOp::Greater),
        (false, true) => ("MaxValue", ComparisonOp::Less),
        (true, true) => return None,
      }
    }
    _ => return None,
  };
  let at_end = end(name)?;
  if !crate::functions::predicate_ast::is_numeric_q(&at_end) {
    if head == "ForAll" {
      return truth(false);
    }
    return Some(if over_reals {
      bool_expr(true)
    } else {
      reals_of(&parameters)
    });
  }
  let mut side = free;
  side.push(at_end);
  side.extend(constant);
  let side = eval("Plus", &side)?;
  let condition = Expr::Comparison {
    operands: vec![side.clone(), Expr::Integer(0)],
    operators: vec![relation],
  };
  let upper = matches!(relation, ComparisonOp::Less | ComparisonOp::LessEqual);
  if let [parameter] = &parameters[..]
    && (vars.len() == 1 || !upper)
  {
    let reduced =
      eval("Reduce", &[condition, id_expr(parameter), id_expr("Reals")])?;
    return Some(
      if matches!(&reduced, Expr::Identifier(t) if t == "True") && !over_reals {
        reals_of(&parameters)
      } else {
        reduced
      },
    );
  }
  // wolframscript writes the condition as `… < 0`.
  let condition = if upper {
    condition
  } else {
    Expr::Comparison {
      operands: vec![
        eval("Expand", &[times2(Expr::Integer(-1), side)])?,
        Expr::Integer(0),
      ],
      operators: vec![if matches!(relation, ComparisonOp::Greater) {
        ComparisonOp::Less
      } else {
        ComparisonOp::LessEqual
      }],
    }
  };
  Some(if over_reals {
    condition
  } else {
    call("And", vec![reals_of(&parameters), condition])
  })
}

/// `Element[a | b, Reals]`
fn reals_of(parameters: &[String]) -> Expr {
  let mut names: Vec<Expr> = parameters.iter().map(|p| id_expr(p)).collect();
  let of = if names.len() == 1 {
    names.remove(0)
  } else {
    call("Alternatives", names)
  };
  call("Element", vec![of, id_expr("Reals")])
}

fn resolve_multivar(
  head: &str,
  vars: &[String],
  cond: &Expr,
  over_reals: bool,
) -> Option<Expr> {
  // Only single (non-chained) comparisons are supported.
  let (operands, op) = match cond {
    Expr::Comparison {
      operands,
      operators,
    } if operands.len() == 2 && operators.len() == 1 => {
      (operands, operators[0])
    }
    _ => return None,
  };

  // Move everything to one side: `lhs - rhs` compared against 0.
  let diff = call("Subtract", vec![operands[0].clone(), operands[1].clone()]);
  let expanded =
    crate::evaluator::evaluate_expr_to_expr(&call1("Expand", diff)).ok()?;

  // Free (non-bound) symbols ⇒ a parametric multivariate form: leave it.
  if has_free_symbol_multi(&expanded, vars) {
    return None;
  }

  let is_equation = matches!(op, ComparisonOp::Equal | ComparisonOp::NotEqual);
  // Inequalities force real values; equations honor the stated domain.
  let use_reals = over_reals || !is_equation;

  // Complex equation with a non-constant polynomial: a non-constant
  // polynomial has zeros and a non-empty complement over the complexes, so
  // `Exists` is True and `ForAll` is False for both `==` and `!=`.
  if is_equation && !use_reals && contains_any_bound_var(&expanded, vars) {
    return Some(bool_expr(head == "Exists"));
  }

  let range = separable_range(&expanded, vars)?;
  Some(bool_expr(decide(head, op, &range)))
}

/// Range of an additively separable polynomial over the reals, as a single
/// interval. Returns `None` if the polynomial isn't separable (a variable
/// appears in more than one term, two variables share a term, a non-rational
/// coefficient, etc.) so the caller can leave the expression unevaluated.
fn separable_range(expr: &Expr, vars: &[String]) -> Option<Interval> {
  let mut terms: Vec<&Expr> = Vec::new();
  collect_plus(expr, &mut terms);

  let mut lo: Option<(Q, bool)> = Some((Q::int(0), true));
  let mut hi: Option<(Q, bool)> = Some((Q::int(0), true));
  let mut used: Vec<String> = Vec::new();

  // (Several irrational numbers may cancel.)
  let numbers = |t: &&&Expr| crate::functions::predicate_ast::is_numeric_q(t);
  if terms.iter().filter(numbers).count() > 1 {
    return None;
  }

  for t in terms {
    let (coeff, vp) = monomial(t, vars)?;
    if coeff.is_zero() {
      continue;
    }
    match vp {
      None => {
        lo = add_bound(lo, Some((coeff, true)));
        hi = add_bound(hi, Some((coeff, true)));
      }
      Some((v, exp)) => {
        if used.contains(&v) {
          return None; // same variable in two terms ⇒ not separable
        }
        used.push(v);
        let (tlo, thi) = monomial_range(coeff, exp);
        lo = add_bound(lo, tlo);
        hi = add_bound(hi, thi);
      }
    }
  }
  Some(Interval { lo, hi })
}

/// Range of a single term `coeff * x^exp` (exp ≥ 1) over the reals.
fn monomial_range(
  coeff: Q,
  exp: i128,
) -> (Option<(Q, bool)>, Option<(Q, bool)>) {
  if exp % 2 == 0 {
    // x^even ranges over [0, ∞); the coefficient's sign orients it.
    if coeff.sign() > 0 {
      (Some((Q::int(0), true)), None)
    } else {
      (None, Some((Q::int(0), true)))
    }
  } else {
    // x^odd ranges over all reals.
    (None, None)
  }
}

/// Minkowski-sum two interval endpoints (both lower, or both upper). Any
/// unbounded side stays unbounded; a finite sum is closed iff both are.
fn add_bound(a: Option<(Q, bool)>, b: Option<(Q, bool)>) -> Option<(Q, bool)> {
  match (a, b) {
    (Some((av, ac)), Some((bv, bc))) => Some((av.add(bv), ac && bc)),
    _ => None,
  }
}

/// Parse a term into `(coefficient, Some((var, exponent)) | None)`.
/// `None` for the variable part marks a constant term. Returns `None`
/// overall if the term isn't a clean rational-coefficient monomial in the
/// bound variables.
fn monomial(
  term: &Expr,
  vars: &[String],
) -> Option<(Q, Option<(String, i128)>)> {
  let mut coeff = Q::int(1);
  let mut vp: Option<(String, i128)> = None;
  walk_monomial(term, vars, &mut coeff, &mut vp)?;
  Some((coeff, vp))
}

fn walk_monomial(
  e: &Expr,
  vars: &[String],
  coeff: &mut Q,
  vp: &mut Option<(String, i128)>,
) -> Option<()> {
  if let Some((n, d)) = expr_to_rational(e) {
    *coeff = coeff.mul(Q::new(n, d));
    return Some(());
  }
  // Only the sign of a number such as Pi matters.
  if crate::functions::predicate_ast::is_numeric_q(e)
    && let Some(value) = crate::functions::math_ast::try_eval_to_f64(e)
    && (1e-3..1e6).contains(&value.abs())
  {
    *coeff = coeff.mul(Q::new((value * 1e6).round() as i128, 1_000_000));
    return Some(());
  }
  match e {
    Expr::Identifier(s) => {
      if vars.iter().any(|v| v == s) {
        add_var_power(vp, s, 1)
      } else {
        None // free symbol or constant ⇒ not a bound monomial
      }
    }
    Expr::FunctionCall { name, args } if name == "Times" => {
      for a in args {
        walk_monomial(a, vars, coeff, vp)?;
      }
      Some(())
    }
    Expr::FunctionCall { name, args } if name == "Power" && args.len() == 2 => {
      power_term(&args[0], &args[1], vars, vp)
    }
    Expr::BinaryOp {
      op: BinaryOperator::Times,
      left,
      right,
    } => {
      walk_monomial(left, vars, coeff, vp)?;
      walk_monomial(right, vars, coeff, vp)
    }
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      left,
      right,
    } => power_term(left, right, vars, vp),
    Expr::UnaryOp {
      op: UnaryOperator::Minus,
      operand,
    } => {
      *coeff = coeff.neg();
      walk_monomial(operand, vars, coeff, vp)
    }
    _ => None,
  }
}

fn power_term(
  base: &Expr,
  exp: &Expr,
  vars: &[String],
  vp: &mut Option<(String, i128)>,
) -> Option<()> {
  let n = match exp {
    Expr::Integer(k) if *k >= 1 => *k,
    _ => return None,
  };
  match base {
    Expr::Identifier(v) if vars.iter().any(|x| x == v) => {
      add_var_power(vp, v, n)
    }
    _ => None,
  }
}

fn add_var_power(
  vp: &mut Option<(String, i128)>,
  v: &str,
  n: i128,
) -> Option<()> {
  match vp {
    None => {
      *vp = Some((v.to_string(), n));
      Some(())
    }
    Some((existing, e)) => {
      if existing == v {
        *e += n;
        Some(())
      } else {
        None // two distinct variables in one term ⇒ not separable
      }
    }
  }
}

fn collect_plus<'a>(e: &'a Expr, out: &mut Vec<&'a Expr>) {
  match e {
    Expr::FunctionCall { name, args } if name == "Plus" => {
      for a in args {
        collect_plus(a, out);
      }
    }
    Expr::BinaryOp {
      op: BinaryOperator::Plus,
      left,
      right,
    } => {
      collect_plus(left, out);
      collect_plus(right, out);
    }
    _ => out.push(e),
  }
}

/// Decide an `Exists`/`ForAll` over an interval `iv` for `expr OP 0`.
fn decide(head: &str, op: ComparisonOp, iv: &Interval) -> bool {
  let contains_zero = point_in(iv, Q::int(0));
  let contains_lt0 = match &iv.lo {
    None => true,
    Some((l, _)) => l.sign() < 0,
  };
  let contains_gt0 = match &iv.hi {
    None => true,
    Some((h, _)) => h.sign() > 0,
  };
  let is_point_zero = matches!(&iv.lo, Some((l, true)) if l.is_zero())
    && matches!(&iv.hi, Some((h, true)) if h.is_zero());

  match head {
    "Exists" => match op {
      ComparisonOp::Less => contains_lt0,
      ComparisonOp::LessEqual => contains_lt0 || contains_zero,
      ComparisonOp::Greater => contains_gt0,
      ComparisonOp::GreaterEqual => contains_gt0 || contains_zero,
      ComparisonOp::Equal => contains_zero,
      ComparisonOp::NotEqual => !is_point_zero,
      _ => false,
    },
    "ForAll" => match op {
      // S ⊆ (-∞, 0)
      ComparisonOp::Less => match &iv.hi {
        Some((h, c)) => h.sign() < 0 || (h.is_zero() && !*c),
        None => false,
      },
      // S ⊆ (-∞, 0]
      ComparisonOp::LessEqual => match &iv.hi {
        Some((h, _)) => h.sign() <= 0,
        None => false,
      },
      // S ⊆ (0, ∞)
      ComparisonOp::Greater => match &iv.lo {
        Some((l, c)) => l.sign() > 0 || (l.is_zero() && !*c),
        None => false,
      },
      // S ⊆ [0, ∞)
      ComparisonOp::GreaterEqual => match &iv.lo {
        Some((l, _)) => l.sign() >= 0,
        None => false,
      },
      ComparisonOp::Equal => is_point_zero,
      ComparisonOp::NotEqual => !contains_zero,
      _ => false,
    },
    _ => false,
  }
}

fn point_in(iv: &Interval, x: Q) -> bool {
  use std::cmp::Ordering;
  let lo_ok = match &iv.lo {
    None => true,
    Some((l, c)) => match x.cmp(*l) {
      Ordering::Greater => true,
      Ordering::Equal => *c,
      Ordering::Less => false,
    },
  };
  let hi_ok = match &iv.hi {
    None => true,
    Some((h, c)) => match x.cmp(*h) {
      Ordering::Less => true,
      Ordering::Equal => *c,
      Ordering::Greater => false,
    },
  };
  lo_ok && hi_ok
}

/// Any identifier that is neither a bound variable nor a protected constant.
fn has_free_symbol_multi(expr: &Expr, vars: &[String]) -> bool {
  match expr {
    Expr::Identifier(s) => {
      !vars.iter().any(|v| v == s)
        && !matches!(s.as_str(), "True" | "False" | "Pi" | "E" | "I")
    }
    Expr::Constant(_) => false,
    Expr::FunctionCall { args, .. } | Expr::List(args) => {
      args.iter().any(|a| has_free_symbol_multi(a, vars))
    }
    Expr::Comparison { operands, .. } => {
      operands.iter().any(|a| has_free_symbol_multi(a, vars))
    }
    Expr::BinaryOp { left, right, .. } => {
      has_free_symbol_multi(left, vars) || has_free_symbol_multi(right, vars)
    }
    Expr::UnaryOp { operand, .. } => has_free_symbol_multi(operand, vars),
    _ => false,
  }
}

fn contains_any_bound_var(expr: &Expr, vars: &[String]) -> bool {
  match expr {
    Expr::Identifier(s) => vars.iter().any(|v| v == s),
    Expr::FunctionCall { args, .. } | Expr::List(args) => {
      args.iter().any(|a| contains_any_bound_var(a, vars))
    }
    Expr::Comparison { operands, .. } => {
      operands.iter().any(|a| contains_any_bound_var(a, vars))
    }
    Expr::BinaryOp { left, right, .. } => {
      contains_any_bound_var(left, vars) || contains_any_bound_var(right, vars)
    }
    Expr::UnaryOp { operand, .. } => contains_any_bound_var(operand, vars),
    _ => false,
  }
}

/// Whether `Exists`/`ForAll` take `e` as a variable. Numbers (other than
/// `I`), strings, constants such as `Pi`, lists, rules, relations, logical
/// connectives and arithmetic compounds are none; a power is one only with
/// a fractional exponent (`Sqrt[x]`, not `x^2`).
fn is_quantifier_variable(e: &Expr) -> bool {
  let e = crate::evaluator::strip_unevaluated_ref(e);
  match e {
    Expr::Integer(_)
    | Expr::BigInteger(_)
    | Expr::Real(_)
    | Expr::BigFloat(_, _)
    | Expr::String(_)
    | Expr::List(_)
    | Expr::Rule { .. }
    | Expr::RuleDelayed { .. }
    | Expr::Comparison { .. } => return false,
    Expr::Identifier(s) | Expr::Constant(s) => {
      return !matches!(
        s.as_str(),
        "Pi"
          | "E"
          | "Degree"
          | "GoldenRatio"
          | "EulerGamma"
          | "Catalan"
          | "Glaisher"
          | "Khinchin"
      );
    }
    _ => {}
  }
  if crate::functions::predicate_ast::is_complex_number(e) {
    return matches!(e, Expr::Identifier(s) if s == "I")
      || matches!(e, Expr::FunctionCall { name, args }
        if name == "Complex"
          && matches!(args.as_slice(), [Expr::Integer(0), Expr::Integer(1)]));
  }
  let exponent = match e {
    Expr::FunctionCall { name, args } if name == "Power" && args.len() == 2 => {
      Some(&args[1])
    }
    Expr::BinaryOp {
      op: crate::syntax::BinaryOperator::Power,
      right,
      ..
    } => Some(right.as_ref()),
    _ => None,
  };
  if let Some(exponent) = exponent {
    return matches!(exponent, Expr::FunctionCall { name, args }
      if name == "Rational" && args.len() == 2)
      || matches!(exponent, Expr::BinaryOp {
        op: crate::syntax::BinaryOperator::Divide,
        left,
        right,
      } if matches!(left.as_ref(), Expr::Integer(_))
        && matches!(right.as_ref(), Expr::Integer(d) if *d != 1));
  }
  let head =
    match crate::functions::predicate_ast::head_ast(std::slice::from_ref(e)) {
      Ok(Expr::Identifier(ref h)) => h.clone(),
      _ => return true,
    };
  !matches!(
    head.as_str(),
    "Plus"
      | "Times"
      | "Rational"
      | "List"
      | "Rule"
      | "RuleDelayed"
      | "Equal"
      | "Unequal"
      | "Less"
      | "LessEqual"
      | "Greater"
      | "GreaterEqual"
      | "Inequality"
      | "And"
      | "Or"
      | "Not"
      | "Xor"
      | "Nand"
      | "Nor"
      | "Implies"
      | "Equivalent"
  )
}

/// `Exists[vars, expr]` and `ForAll[vars, expr]`: a variable that is none
/// gives `::ivar`; variables `expr` is free of drop out, and with none left
/// the quantifier is `expr` itself. A condition (third argument) keeps every
/// variable it or `expr` mentions. Returns `None` to leave the call as it is.
pub fn quantifier_ast(name: &str, args: &[Expr]) -> Option<Expr> {
  if !(2..=3).contains(&args.len()) {
    return None;
  }
  let (vars, listed): (Vec<&Expr>, bool) = match &args[0] {
    Expr::List(items) => (items.iter().collect(), true),
    other => (vec![other], false),
  };
  if let Some(bad) = vars.iter().find(|v| !is_quantifier_variable(v)) {
    crate::functions::calculus_ast::emit_invalid_variable(name, bad);
    return None;
  }
  fn contains(hay: &Expr, needle: &Expr) -> bool {
    crate::evaluator::pattern_matching::expr_equal(hay, needle)
      || crate::syntax::expr_children(hay)
        .into_iter()
        .any(|c| contains(c, needle))
  }
  let occurs = |v: &Expr| args[1..].iter().any(|body| contains(body, v));
  let mut kept: Vec<Expr> = Vec::new();
  for v in vars {
    if occurs(v)
      && !kept
        .iter()
        .any(|k| crate::evaluator::pattern_matching::expr_equal(k, v))
    {
      kept.push(v.clone());
    }
  }
  if kept.is_empty() {
    return (args.len() == 2).then(|| args[1].clone());
  }
  let new_vars = if listed {
    Expr::List(kept.into())
  } else {
    kept.remove(0)
  };
  if crate::evaluator::pattern_matching::expr_equal(&new_vars, &args[0]) {
    return None;
  }
  let mut new_args = vec![new_vars];
  new_args.extend(args[1..].iter().cloned());
  Some(Expr::FunctionCall {
    name: name.to_string(),
    args: new_args.into(),
  })
}

/// Evaluates a held `Exists`/`ForAll`: the body (and condition) evaluate
/// with the symbol variables blocked, the way wolframscript keeps `x = 5;
/// Exists[x, x > 0]` about a fresh `x`; then `quantifier_ast` simplifies.
pub fn evaluate_quantifier(
  name: &str,
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  let vars: Vec<&Expr> = match &args[0] {
    Expr::List(items) => items.iter().collect(),
    other => vec![other],
  };
  let mut symbols: Vec<&str> = Vec::new();
  for v in &vars {
    if let Expr::Identifier(s) = v
      && !symbols.contains(&s.as_str())
    {
      symbols.push(s);
    }
  }
  // Values the variables carry are set aside, as in a Block, but the body
  // is not evaluated again once they are back.
  let saved: Vec<_> = symbols
    .iter()
    .map(|s| crate::evaluator::symbol_values::take_symbol_values(s))
    .collect();
  // The messages of a condition are summed up in one of the quantifier's.
  let evaluated: Result<Vec<Expr>, InterpreterError> = args[1..]
    .iter()
    .map(|condition| {
      let mut names: Vec<String> = Vec::new();
      let value = crate::quietly(|| {
        let before = crate::message_list_names().len();
        let value = crate::evaluator::evaluate_expr_to_expr(condition);
        for name in crate::message_list_names().into_iter().skip(before) {
          if !names.contains(&name) {
            names.push(name);
          }
        }
        value
      });
      if !names.is_empty() {
        names.sort();
        crate::emit_message(&crate::syntax::format_message_with_expr(
          &format!("{name}::msgs: Evaluation of "),
          condition,
          &format!(" generated message(s) {{{}}}.", names.join(", ")),
        ));
      }
      value
    })
    .collect();
  for values in saved.into_iter().rev() {
    crate::evaluator::symbol_values::restore_symbol_values(values);
  }
  let mut new_args = vec![args[0].clone()];
  new_args.extend(evaluated?);
  // Several conditions on the variables hold together.
  if new_args.len() == 3
    && let Expr::List(conditions) = &new_args[1]
  {
    new_args[1] =
      crate::evaluator::evaluate_function_call_ast("And", conditions)?;
  }
  Ok(
    quantifier_ast(name, &new_args).unwrap_or(Expr::FunctionCall {
      name: name.to_string(),
      args: new_args.into(),
    }),
  )
}
