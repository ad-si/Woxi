//! Assumptions that cannot hold together: Refine, Simplify and the other
//! functions with an `Assumptions` option warn about them.

#[allow(unused_imports)]
use super::*;
use std::cell::RefCell;
use std::collections::HashMap;

/// How a set of assumptions fails.
#[derive(Clone, Copy, PartialEq)]
enum Conflict {
  /// One of them is `False`.
  False,
  /// They contradict each other.
  Contradiction,
}

thread_local! {
  /// The verdicts on the assumptions seen so far.
  static VERDICTS: RefCell<HashMap<String, Option<Conflict>>> =
    RefCell::new(HashMap::new());
}

/// Warns about the assumptions of `name[args…]` when they cannot hold, also
/// about those of an enclosing `Assuming`. Whether any warning was given.
pub fn report_conflicting_assumptions(name: &str, args: &[Expr]) -> bool {
  let mut own: Vec<Expr> = Vec::new();
  let mut replaces = false;
  for arg in args.iter().skip(1) {
    match arg {
      Expr::Rule {
        pattern,
        replacement,
      } => {
        if matches!(pattern.as_ref(), Expr::Identifier(o) if o == "Assumptions")
        {
          own.push(replacement.as_ref().clone());
          replaces = true;
        }
      }
      // The other arguments of a calculus function are no assumptions.
      _ if matches!(
        name,
        "Refine" | "Simplify" | "FullSimplify" | "FunctionExpand"
      ) =>
      {
        own.push(arg.clone());
      }
      _ => {}
    }
  }
  let outer = if replaces {
    None
  } else {
    crate::functions::polynomial_ast::current_assumptions()
  };
  let mut reported = false;
  if let Some(outer) = &outer {
    reported |= report("$Assumptions", std::slice::from_ref(outer));
  }
  if !own.is_empty() {
    own.extend(outer);
    reported |= report(name, &own);
  }
  reported
}

fn report(name: &str, assumptions: &[Expr]) -> bool {
  let mut facts = Vec::new();
  for assumption in assumptions {
    collect(assumption, &mut facts);
  }
  let all = match facts.as_slice() {
    [one] => one.clone(),
    _ => call("And", facts),
  };
  let Some(conflict) = conflict(&all) else {
    return false;
  };
  crate::emit_message(&match conflict {
    Conflict::False => format!(
      "{name}::fas: Warning: one or more assumptions evaluated to False."
    ),
    Conflict::Contradiction => crate::syntax::format_message_with_expr(
      &format!("{name}::cas: Warning: contradictory assumption(s) "),
      &all,
      " encountered.",
    ),
  });
  true
}

/// The conjuncts of an assumption; a list stands for all its elements.
fn collect(assumption: &Expr, facts: &mut Vec<Expr>) {
  match assumption {
    Expr::List(items) => items.iter().for_each(|i| collect(i, facts)),
    Expr::FunctionCall { name, args } if name == "And" => {
      args.iter().for_each(|a| collect(a, facts));
    }
    Expr::BinaryOp {
      op: crate::syntax::BinaryOperator::And,
      left,
      right,
    } => {
      collect(left, facts);
      collect(right, facts);
    }
    other => facts.push(other.clone()),
  }
}

fn conflict(all: &Expr) -> Option<Conflict> {
  let key = crate::syntax::expr_to_string(all);
  if let Some(known) = VERDICTS.with_borrow(|v| v.get(&key).copied()) {
    return known;
  }
  // Working out the verdict may simplify something under the assumptions.
  VERDICTS.with_borrow_mut(|v| v.insert(key.clone(), None));
  let verdict = crate::quietly(|| find_conflict(all));
  VERDICTS.with_borrow_mut(|v| {
    if v.len() > 1000 {
      v.clear();
    }
    v.insert(key, verdict);
  });
  verdict
}

/// Whether the assumptions have a fact beside its opposite, `a && !a`.
pub fn holds_opposites(assumptions: &Expr) -> bool {
  let mut facts = Vec::new();
  collect(assumptions, &mut facts);
  opposed(&facts)
}

fn opposed(facts: &[Expr]) -> bool {
  let stated = |e: &Expr| {
    facts
      .iter()
      .any(|fact| crate::evaluator::expr_equal(fact, e))
  };
  facts.iter().any(|fact| match fact {
    Expr::FunctionCall { name, args } => {
      name == "Not" && args.len() == 1 && stated(&args[0])
    }
    Expr::UnaryOp {
      op: crate::syntax::UnaryOperator::Not,
      operand,
    } => stated(operand),
    _ => false,
  })
}

fn find_conflict(all: &Expr) -> Option<Conflict> {
  let is_false = |e: &Expr| matches!(e, Expr::Identifier(b) if b == "False");
  let evaluated = crate::evaluator::evaluate_expr_to_expr(all).ok()?;
  if is_false(&evaluated) {
    return Some(Conflict::False);
  }
  let mut facts = Vec::new();
  collect(&evaluated, &mut facts);
  if opposed(&facts) {
    return Some(Conflict::Contradiction);
  }
  let mut kernels = Kernels::default();
  let mut conditions: Vec<Expr> = facts
    .iter()
    .filter_map(|fact| kernels.condition(fact))
    .collect();
  // Without an order nothing is concluded from an inequation.
  let inequation = facts.iter().any(|f| match f {
    Expr::Comparison { operators, .. } => {
      operators.contains(&crate::syntax::ComparisonOp::NotEqual)
    }
    Expr::FunctionCall { name, .. } => name == "Unequal",
    _ => false,
  });
  if conditions.is_empty()
    || kernels.names.len() > 4
    || inequation && !kernels.ordered
  {
    return None;
  }
  // One linear condition can always be met.
  if conditions.len() == 1 && !kernels.nonlinear {
    return None;
  }
  conditions.append(&mut kernels.known);
  let variables = kernels
    .names
    .iter()
    .map(|(_, symbol)| Expr::Identifier(symbol.clone()))
    .collect::<Vec<_>>();
  let mut arguments =
    vec![call("And", conditions), Expr::List(variables.into())];
  if kernels.ordered {
    arguments.push(Expr::Identifier("Reals".to_string()));
  }
  let reduced =
    crate::evaluator::evaluate_function_call_ast("Reduce", &arguments).ok()?;
  is_false(&reduced).then_some(Conflict::Contradiction)
}

/// The symbols standing for the variables and the non-polynomial parts of
/// the assumptions.
#[derive(Default)]
struct Kernels {
  names: Vec<(String, String)>,
  /// What is known of a part from its form (`Abs[x] >= 0`).
  known: Vec<Expr>,
  /// Whether an order relation makes the variables real.
  ordered: bool,
  nonlinear: bool,
}

impl Kernels {
  /// `fact` as a polynomial condition on the kernels, if it is one.
  fn condition(&mut self, fact: &Expr) -> Option<Expr> {
    match fact {
      Expr::Comparison {
        operands,
        operators,
      } => {
        use crate::syntax::ComparisonOp;
        if operators
          .iter()
          .any(|o| !matches!(o, ComparisonOp::Equal | ComparisonOp::NotEqual))
        {
          self.ordered = true;
        }
        let operands = operands
          .iter()
          .map(|o| self.polynomial(o))
          .collect::<Option<Vec<_>>>()?;
        Some(Expr::Comparison {
          operands,
          operators: operators.clone(),
        })
      }
      Expr::FunctionCall { name, args } => match name.as_str() {
        "Equal" | "Unequal" | "Less" | "LessEqual" | "Greater"
        | "GreaterEqual" | "Inequality" => {
          self.ordered |= !matches!(name.as_str(), "Equal" | "Unequal");
          let args = args
            .iter()
            .map(|a| match a {
              Expr::Identifier(s)
                if name == "Inequality"
                  && matches!(
                    s.as_str(),
                    "Less" | "LessEqual" | "Greater" | "GreaterEqual" | "Equal"
                  ) =>
              {
                Some(a.clone())
              }
              _ => self.polynomial(a),
            })
            .collect::<Option<Vec<_>>>()?;
          Some(call(name, args))
        }
        "Or" | "And" | "Not" => {
          let args = args
            .iter()
            .map(|a| self.condition(a))
            .collect::<Option<Vec<_>>>()?;
          Some(call(name, args))
        }
        _ => None,
      },
      Expr::BinaryOp {
        op: crate::syntax::BinaryOperator::Or,
        left,
        right,
      } => Some(call(
        "Or",
        vec![self.condition(left)?, self.condition(right)?],
      )),
      _ => None,
    }
  }

  fn symbol(&mut self, kernel: &Expr) -> Expr {
    let key = crate::syntax::expr_to_string(kernel);
    if let Some((_, symbol)) = self.names.iter().find(|(k, _)| *k == key) {
      return Expr::Identifier(symbol.clone());
    }
    let symbol = format!("assumed{}", self.names.len());
    let result = Expr::Identifier(symbol.clone());
    self.names.push((key, symbol));
    let magnitude = match kernel {
      Expr::FunctionCall { name, .. } => name == "Abs" || name == "Sqrt",
      _ => false,
    };
    if magnitude || is_sqrt(kernel).is_some() {
      self.nonlinear = true;
      self
        .known
        .push(call("GreaterEqual", vec![result.clone(), Expr::Integer(0)]));
    }
    result
  }

  /// `e` with a symbol in place of each part that is no polynomial.
  fn polynomial(&mut self, e: &Expr) -> Option<Expr> {
    if crate::functions::predicate_ast::is_numeric_q(e) {
      return Some(e.clone());
    }
    match e {
      Expr::BinaryOp { op, left, right } => {
        use crate::syntax::BinaryOperator as Op;
        match op {
          Op::Plus | Op::Minus => Some(Expr::BinaryOp {
            op: *op,
            left: Box::new(self.polynomial(left)?),
            right: Box::new(self.polynomial(right)?),
          }),
          Op::Times => self.product(&[(**left).clone(), (**right).clone()]),
          Op::Power => self.power(e, left, right),
          Op::Divide
            if crate::functions::predicate_ast::is_numeric_q(right) =>
          {
            Some(Expr::BinaryOp {
              op: *op,
              left: Box::new(self.polynomial(left)?),
              right: right.clone(),
            })
          }
          _ => Some(self.symbol(e)),
        }
      }
      Expr::UnaryOp { op, operand } => Some(Expr::UnaryOp {
        op: *op,
        operand: Box::new(self.polynomial(operand)?),
      }),
      Expr::FunctionCall { name, args } => match name.as_str() {
        "Plus" => Some(call(
          "Plus",
          args
            .iter()
            .map(|a| self.polynomial(a))
            .collect::<Option<Vec<_>>>()?,
        )),
        "Times" => self.product(args),
        "Power" if args.len() == 2 => self.power(e, &args[0], &args[1]),
        _ => Some(self.symbol(e)),
      },
      Expr::Identifier(s) if s == "Infinity" => None,
      Expr::Identifier(_) | Expr::Constant(_) => Some(self.symbol(e)),
      _ => None,
    }
  }

  fn power(&mut self, whole: &Expr, base: &Expr, exp: &Expr) -> Option<Expr> {
    match exp {
      Expr::Integer(n @ 2..=4) => {
        self.nonlinear = true;
        Some(call(
          "Power",
          vec![self.polynomial(base)?, Expr::Integer(*n)],
        ))
      }
      _ => Some(self.symbol(whole)),
    }
  }

  /// A product of several symbolic factors is one kernel: what matters is
  /// that it occurs again.
  fn product(&mut self, factors: &[Expr]) -> Option<Expr> {
    let (numbers, symbolic): (Vec<Expr>, Vec<Expr>) = factors
      .iter()
      .cloned()
      .partition(crate::functions::predicate_ast::is_numeric_q);
    let rest = match symbolic.as_slice() {
      [one] => self.polynomial(one)?,
      _ => self.symbol(&call("Times", symbolic)),
    };
    let mut all = numbers;
    all.push(rest);
    Some(call("Times", all))
  }
}
