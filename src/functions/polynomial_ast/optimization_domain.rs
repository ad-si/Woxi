//! The domain statements among the constraints of the optimizers: integer
//! variables, signs and geometric regions.

use super::solve::expand_region_membership;
use crate::syntax::{BinaryOperator, ComparisonOp, Expr};

/// The constraints without domain statements, and which variables they
/// declared to be integers.
pub(super) struct Domains {
  pub constraints: Vec<Expr>,
  pub integer: Vec<bool>,
}

/// A domain statement the optimizers cannot take into account.
pub(super) enum Unsupported {
  /// The domain of something else than a variable.
  Subject { statement: Expr, subject: Expr },
  /// A domain other than the reals and the integers.
  Domain { statement: Expr, domain: Expr },
  /// Nothing known about the region.
  Region(Expr),
}

impl Unsupported {
  pub(super) fn report(&self, func_name: &str) {
    let exact = matches!(func_name, "Minimize" | "Maximize");
    let local = func_name.starts_with("Find");
    let show = crate::syntax::format_message_with_expr;
    let message = match self {
      Self::Subject { statement, .. } if exact => show(
        &format!("{func_name}::consf: Invalid constraint "),
        statement,
        " encountered. Constraints should be equations, inequalities or \
         variable domain specifications.",
      ),
      Self::Subject { subject, .. } => show(
        &format!("{func_name}::belt: Invalid integer elements: {{"),
        subject,
        "}. Currently only variables may have a specified domain.",
      ),
      Self::Domain { domain, .. } if exact => show(
        &format!("{func_name}::vdom: Variable domain "),
        domain,
        " should be either Reals or Integers.",
      ),
      Self::Domain { statement, .. } if local => show(
        &format!("{func_name}::eqineq: Constraints in {{"),
        statement,
        "} are not all equality or inequality constraints. With the \
         exception of integer domain constraints for linear programming, \
         domain constraints or constraints with Unequal (!=) are not \
         supported.",
      ),
      Self::Domain { domain, .. } => show(
        &format!(
          "{func_name}::vedom: The constraints include restrictions of some \
           variables to the domain "
        ),
        domain,
        ". Currently there is only support for the Reals.",
      ),
      Self::Region(statement) => show(
        &format!(
          "{func_name}::elemc: Unable to resolve the domain or region \
           membership condition "
        ),
        statement,
        ".",
      ),
    };
    crate::emit_message(&message);
  }
}

/// The elements of the left side of `Element`: a list, alternatives or a
/// single one.
fn subjects(e: &Expr) -> Vec<Expr> {
  match e {
    Expr::List(items) => items.to_vec(),
    Expr::FunctionCall { name, args } if name == "Alternatives" => {
      args.to_vec()
    }
    Expr::BinaryOp {
      op: BinaryOperator::Alternatives,
      left,
      right,
    } => {
      let mut all = subjects(left);
      all.extend(subjects(right));
      all
    }
    other => vec![other.clone()],
  }
}

/// Whether a domain symbol stands for integers, and the side of zero its
/// elements are on. `None` for a domain that is neither real nor integer.
fn number_domain(name: &str) -> Option<(bool, Option<ComparisonOp>)> {
  let (integer, sign) = if let Some(sign) = name.strip_suffix("Integers") {
    (true, sign)
  } else {
    (false, name.strip_suffix("Reals")?)
  };
  let side = match sign {
    "" => None,
    "Positive" => Some(ComparisonOp::Greater),
    "NonNegative" => Some(ComparisonOp::GreaterEqual),
    "Negative" => Some(ComparisonOp::Less),
    "NonPositive" => Some(ComparisonOp::LessEqual),
    _ => return None,
  };
  Some((integer, side))
}

/// Takes the domain statements out of `constraints` (a list of conditions
/// that hold together).
pub(super) fn resolve_domains(
  constraints: &[Expr],
  vars: &[Expr],
) -> Result<Domains, Box<Unsupported>> {
  let mut resolved = Domains {
    constraints: Vec::with_capacity(constraints.len()),
    integer: vec![false; vars.len()],
  };
  for c in constraints {
    let Expr::FunctionCall { name, args } = c else {
      resolved.constraints.push(without_regions(c)?);
      continue;
    };
    let (true, [subject, Expr::Identifier(domain)]) =
      (name == "Element", args.as_slice())
    else {
      resolved.constraints.push(without_regions(c)?);
      continue;
    };
    let Some((integer, side)) = number_domain(domain) else {
      let error = if crate::evaluator::functions::is_builtin_symbol(domain) {
        Unsupported::Domain {
          statement: c.clone(),
          domain: args[1].clone(),
        }
      } else {
        Unsupported::Region(c.clone())
      };
      return Err(Box::new(error));
    };
    for element in subjects(subject) {
      let index = vars.iter().position(|v| {
        crate::evaluator::pattern_matching::expr_equal(v, &element)
      });
      if let Some(i) = index {
        resolved.integer[i] |= integer;
      } else if integer {
        return Err(Box::new(Unsupported::Subject {
          statement: c.clone(),
          subject: element,
        }));
      }
      if let Some(op) = side {
        resolved.constraints.push(Expr::Comparison {
          operands: vec![element, Expr::Integer(0)],
          operators: vec![op],
        });
      }
    }
  }
  Ok(resolved)
}

/// `c` with the membership in regions written as inequalities.
fn without_regions(c: &Expr) -> Result<Expr, Box<Unsupported>> {
  let c = expand_region_membership(c).unwrap_or_else(|| c.clone());
  match membership(&c) {
    Some(statement) => Err(Box::new(Unsupported::Region(statement))),
    None => Ok(c),
  }
}

/// A statement about a domain or region in a logical combination.
fn membership(e: &Expr) -> Option<Expr> {
  match e {
    Expr::FunctionCall { name, args } => match name.as_str() {
      "Element" | "NotElement" => Some(e.clone()),
      "And" | "Or" | "Not" => args.iter().find_map(membership),
      _ => None,
    },
    Expr::BinaryOp {
      op: BinaryOperator::And | BinaryOperator::Or,
      left,
      right,
    } => membership(left).or_else(|| membership(right)),
    Expr::UnaryOp { operand, .. } => membership(operand),
    Expr::List(items) => items.iter().find_map(membership),
    _ => None,
  }
}

/// `Minimize[f, Element[vars, domain]]` as `Minimize[{f, Element[vars,
/// domain]}, vars]`, for any of the optimizers. `None` for other arguments.
pub(crate) fn variables_in_domain(args: &[Expr]) -> Option<Vec<Expr>> {
  let [objective, statement, rest @ ..] = args else {
    return None;
  };
  let Expr::FunctionCall {
    name,
    args: element,
  } = statement
  else {
    return None;
  };
  let (true, [subject, _]) = (name == "Element", element.as_slice()) else {
    return None;
  };
  let mut problem = match objective {
    Expr::List(items) => items.to_vec(),
    other => vec![other.clone()],
  };
  problem.push(statement.clone());
  let vars = match subjects(subject).as_slice() {
    [one] if !matches!(subject, Expr::List(_)) => one.clone(),
    several => Expr::List(several.to_vec().into()),
  };
  let mut rewritten = vec![Expr::List(problem.into()), vars];
  rewritten.extend(rest.iter().cloned());
  Some(rewritten)
}
