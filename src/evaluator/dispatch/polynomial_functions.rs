use super::*;
use crate::functions::math_ast::rat_reduce;
use crate::functions::polynomial_ast::gaussian_content::with_content_taken_out;

/// The optimization family takes an optional domain as its third argument.
/// `Reals` is the default, so it is dropped here — which also lets the
/// two-argument fast paths (the closed-form disk and linear cases) match, since
/// they only fire on a two-argument call. `Integers` is left in place for the
/// solver, which turns it into `Element[var, Integers]` constraints.
fn strip_default_domain<'a>(
  name: &str,
  args: &'a [Expr],
) -> std::borrow::Cow<'a, [Expr]> {
  if args.len() == 3
    && matches!(
      name,
      "Minimize" | "Maximize" | "MinValue" | "MaxValue" | "ArgMin" | "ArgMax"
    )
    && matches!(&args[2], Expr::Identifier(d) if d == "Reals")
  {
    return std::borrow::Cow::Owned(args[..2].to_vec());
  }
  std::borrow::Cow::Borrowed(args)
}

/// `a <= b <= c` as `a <= b` and `b <= c`, any other constraint as it is.
fn single_relations(constraint: &Expr) -> Vec<Expr> {
  match constraint {
    Expr::Comparison {
      operands,
      operators,
    } if operands.len() > 2 => operands
      .windows(2)
      .zip(operators)
      .map(|(pair, op)| Expr::Comparison {
        operands: pair.to_vec(),
        operators: vec![*op],
      })
      .collect(),
    other => vec![other.clone()],
  }
}

/// The constraints of an optimization call — the rest of an `{f, cons…}`
/// objective list, or the middle argument of `NMinValue[f, cons, x]` — split
/// at `And`, with `True` dropped.
fn optimization_constraints(name: &str, args: &[Expr]) -> Vec<Expr> {
  fn conjuncts(e: &Expr, out: &mut Vec<Expr>) {
    match e {
      Expr::FunctionCall { name, args } if name == "And" => {
        for a in args {
          conjuncts(a, out);
        }
      }
      Expr::BinaryOp {
        op: crate::syntax::BinaryOperator::And,
        left,
        right,
      } => {
        conjuncts(left, out);
        conjuncts(right, out);
      }
      // A list of constraints is their conjunction.
      Expr::List(items) => {
        for a in items {
          conjuncts(a, out);
        }
      }
      Expr::Identifier(t) if t == "True" => {}
      other => out.push(other.clone()),
    }
  }
  let mut out = Vec::new();
  if let Some(Expr::List(items)) = args.first()
    && items.len() >= 2
  {
    for c in items.iter().skip(1) {
      conjuncts(c, &mut out);
    }
  }
  if args.len() == 3
    && matches!(
      name,
      "NMinimize"
        | "NMaximize"
        | "NMinValue"
        | "NMaxValue"
        | "NArgMin"
        | "NArgMax"
    )
    && !matches!(&args[0], Expr::List(_))
    && !matches!(&args[2], Expr::Identifier(d)
      if matches!(d.as_str(), "Reals" | "Integers" | "Complexes"))
  {
    conjuncts(&args[1], &mut out);
  }
  out
}

/// Whether `e` is a constraint an optimizer accepts: an equation, an
/// inequality or a domain statement, or a logical combination of them.
pub(crate) fn is_valid_constraint(e: &Expr) -> bool {
  match e {
    Expr::Comparison { .. } => true,
    Expr::Identifier(t) => t == "True" || t == "False",
    Expr::List(items) => items.iter().all(is_valid_constraint),
    Expr::BinaryOp {
      op: crate::syntax::BinaryOperator::And | crate::syntax::BinaryOperator::Or,
      left,
      right,
    } => is_valid_constraint(left) && is_valid_constraint(right),
    Expr::UnaryOp {
      op: crate::syntax::UnaryOperator::Not,
      operand,
    } => is_valid_constraint(operand),
    Expr::FunctionCall { name, args } => match name.as_str() {
      "Equal" | "Unequal" | "Less" | "LessEqual" | "Greater"
      | "GreaterEqual" | "Inequality" | "Element" | "NotElement" => true,
      "And" | "Or" | "Not" | "Xor" | "Implies" => {
        args.iter().all(is_valid_constraint)
      }
      _ => false,
    },
    _ => false,
  }
}

/// Whether a complex number occurs in `e`.
fn contains_imaginary(e: &Expr) -> bool {
  crate::functions::predicate_ast::is_complex_number(e)
    || matches!(e, Expr::Identifier(i) if i == "I")
    || crate::syntax::any_child(e, contains_imaginary)
}

/// An optimization call with a constraint that is no equation, inequality
/// or domain statement is reported and stays unevaluated: the numerical
/// optimizers list all the constraints (`NMinimize::bcons`), the exact ones
/// name the first bad one (`Minimize::consf`).
fn reject_invalid_constraints(
  name: &str,
  args: &[Expr],
) -> Option<Result<Expr, InterpreterError>> {
  let numerical = matches!(
    name,
    "NMinimize"
      | "NMaximize"
      | "NMinValue"
      | "NMaxValue"
      | "NArgMin"
      | "NArgMax"
  );
  let exact = matches!(
    name,
    "Minimize" | "Maximize" | "MinValue" | "MaxValue" | "ArgMin" | "ArgMax"
  );
  if !(numerical || exact) || args.len() < 2 {
    return None;
  }
  let is_domain = |e: &Expr| {
    matches!(e, Expr::Identifier(d)
      if matches!(d.as_str(), "Reals" | "Integers" | "Complexes"))
  };
  // `Minimize[f, cons, vars, dom]`: the variables come third unless a domain
  // does.
  let named_domain = |e: &Expr| matches!(e, Expr::Identifier(d) if matches!(d.as_str(), "Reals" | "Integers"));
  let other_domain = |e: &Expr| matches!(e, Expr::Identifier(d) if matches!(d.as_str(), "Rationals" | "Primes" | "Algebraics" | "Booleans"));
  if exact
    && let [_, _, .., last] = args
    && (args.len() == 4
      || args.len() == 3
        && (other_domain(last)
          || !is_domain(last)
            && matches!(&args[1], Expr::List(_) | Expr::Identifier(_))
            && matches!(&args[0], Expr::List(items) if items.len() == 2)))
    && !named_domain(last)
    && crate::functions::expr_form::rule_parts(last).is_none()
  {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      &format!("{name}::vdom: Variable domain "),
      last,
      " should be either Reals or Integers.",
    ));
    return Some(Ok(unevaluated(name, args)));
  }
  // Nonreal numbers have no order.
  if exact {
    let (objective, constraint) = match args {
      [Expr::List(items), ..] if items.len() == 2 => {
        (&items[0], Some(&items[1]))
      }
      [f, c, vars, ..]
        if !is_domain(vars)
          && crate::functions::expr_form::rule_parts(vars).is_none() =>
      {
        (f, Some(c))
      }
      [f, ..] => (f, None),
      [] => return None,
    };
    let variables = match args.last() {
      Some(Expr::List(vars)) => vars.to_vec(),
      Some(v) => vec![v.clone()],
      None => Vec::new(),
    };
    let mentions_one = |c: &Expr| {
      variables.iter().any(|v| match v {
        Expr::Identifier(v) => {
          crate::functions::polynomial_ast::contains_var(c, v)
        }
        _ => true,
      })
    };
    // (Nothing is said of a variable that is a nonreal number, or of a
    // condition on something else.)
    if let Some(c) = constraint
      && nonreal_subexpression(c).is_some()
      && (!mentions_one(c)
        || matches!(c, Expr::Comparison { operands, operators }
        if operators[..] == [ComparisonOp::Equal]
          && variables.iter().any(|v| {
            crate::evaluator::expr_equal(v, &operands[0])
          })))
    {
      return Some(Ok(unevaluated(name, args)));
    }
    // (A constant objective is its own extremum, whatever it is.)
    let constant = crate::functions::predicate_ast::is_numeric_q(objective)
      || matches!(objective, Expr::Comparison { .. });
    let parts = [
      (
        (!constant).then_some(objective),
        "objc: The objective function",
      ),
      (constraint, "consc: The constraint"),
    ];
    for (part, text) in parts {
      if let Some(part) = part
        && let Some(number) = nonreal_subexpression(part)
      {
        // (Reported twice for numbers inside a function.)
        fn inside_function(e: &Expr) -> bool {
          matches!(e, Expr::FunctionCall { name, .. }
            if !matches!(
              name.as_str(),
              "Plus" | "Times" | "Power" | "Rational" | "Complex"
            ) && nonreal_subexpression(e).is_some())
            || crate::syntax::any_child(e, inside_function)
        }
        let inside = inside_function(part);
        for _ in 0..if inside { 2 } else { 1 } {
          crate::emit_message(&crate::syntax::format_message_slots(
            &format!("{name}::{text} {{}} contains a nonreal constant {{}}."),
            &[part, &number],
          ));
        }
        return Some(Ok(unevaluated(name, args)));
      }
    }
  }
  if exact
    && let [_, constraint, vars] = args
    && !is_domain(vars)
    && crate::functions::expr_form::rule_parts(vars).is_none()
  {
    let bad_variable =
      crate::functions::polynomial_ast::solve::minimize_first_invalid_var(vars)
        .is_some();
    if bad_variable {
      crate::emit_message(&crate::syntax::format_message_with_expr(
        &format!("{name}::ivar: "),
        vars,
        " is not a valid variable.",
      ));
      return Some(Ok(unevaluated(name, args)));
    }
    if !is_valid_constraint(constraint) || is_domain(constraint) {
      crate::emit_message(&crate::syntax::format_message_with_expr(
        &format!("{name}::consf: Invalid constraint "),
        constraint,
        " encountered. Constraints should be equations, inequalities or \
         variable domain specifications.",
      ));
      return Some(Ok(unevaluated(name, args)));
    }
  }
  let is_option = |e: &Expr| {
    matches!(e, Expr::Rule { .. } | Expr::RuleDelayed { .. })
      || matches!(e, Expr::List(items) if !items.is_empty()
        && items.iter().all(|i| matches!(i, Expr::Rule { .. } | Expr::RuleDelayed { .. })))
  };
  if numerical && args.len() == 3 && !is_option(&args[2]) {
    if let Expr::List(items) = &args[0]
      && items.len() >= 2
    {
      // The objective already carries the constraints: a third argument
      // can only be an option.
      crate::emit_message(&crate::syntax::format_message_pieces(&[
        crate::syntax::MessagePiece::Text(format!(
          "{name}::nonopt: Options expected (instead of "
        )),
        crate::syntax::MessagePiece::Expr(&args[2]),
        crate::syntax::MessagePiece::Text(
          ") beyond position 2 in ".to_string(),
        ),
        crate::syntax::MessagePiece::Expr(&unevaluated(name, args)),
        crate::syntax::MessagePiece::Text(
          ". An option must be a rule or a list of rules.".to_string(),
        ),
      ]));
      return Some(Ok(unevaluated(name, args)));
    }
    // `NMinimize[f, cons, vars]` is `NMinimize[{f, cons}, vars]`.
    if !matches!(&args[0], Expr::List(_))
      && !is_domain(&args[2])
      && is_valid_constraint(&args[1])
      && !matches!(&args[1], Expr::Identifier(_))
    {
      return Some(crate::evaluator::evaluate_function_call_ast(
        name,
        &[
          Expr::List(vec![args[0].clone(), args[1].clone()].into()),
          args[2].clone(),
        ],
      ));
    }
  }
  // An invalid variable is reported first (the third argument of
  // `NMinimize[f, cons, vars]`).
  let vars = if numerical
    && args.len() == 3
    && !matches!(&args[0], Expr::List(_))
    && !is_domain(&args[2])
  {
    &args[2]
  } else {
    &args[1]
  };
  let invalid = if numerical {
    crate::functions::polynomial_ast::solve::numeric_minimize_first_invalid_var(
      vars,
    )
  } else {
    crate::functions::polynomial_ast::solve::minimize_first_invalid_var(vars)
  };
  if let Some(bad) = invalid {
    if exact
      && matches!(bad, Expr::FunctionCall { name, .. }
        if name == "Tree" || name == "Graph")
    {
      crate::emit_message(&crate::syntax::format_message_with_expr(
        &format!("{name}::ivar: "),
        bad,
        " is not a valid variable.",
      ));
      return Some(Ok(unevaluated(name, args)));
    }
    return None;
  }
  let constraints = optimization_constraints(name, args);
  // Nor one with another symbol besides the variables.
  let plain_variables: Vec<Expr> = match vars {
    Expr::List(items) => items.to_vec(),
    one => vec![one.clone()],
  };
  let undetermined = |c: &Expr| {
    if !numerical
      || !matches!(c, Expr::Comparison { .. })
      || !plain_variables.iter().all(|v| {
        matches!(v, Expr::Identifier(_) | Expr::FunctionCall { .. })
          && !matches!(v, Expr::FunctionCall { name, .. } if name == "Element")
      })
    {
      return false;
    }
    let rules = plain_variables
      .iter()
      .map(|v| rule_expr(v.clone(), Expr::Real(0.6180339887)))
      .collect();
    let Ok(at_a_point) = crate::quietly(|| {
      crate::evaluator::evaluate_expr_to_expr(&call(
        "ReplaceAll",
        vec![c.clone(), Expr::List(rules)],
      ))
    }) else {
      return false;
    };
    // (Only a polynomial relation; a function may wait for its argument.)
    matches!(at_a_point, Expr::Comparison { ref operands, .. }
      if operands.iter().all(is_plain_arithmetic)
        && !crate::evaluator::contexts::symbols_in(&at_a_point)
          .iter()
          .all(|s| crate::evaluator::functions::is_builtin_symbol(s)))
  };
  // The numerical optimizers accept none with a symbol but no variable.
  let mut variables = std::collections::HashSet::new();
  crate::functions::polynomial_ast::collect_variables(vars, &mut variables);
  let foreign = |c: &Expr| {
    let Expr::Comparison { operands, .. } = c else {
      return false;
    };
    let mut found = std::collections::HashSet::new();
    for side in operands {
      crate::functions::polynomial_ast::collect_variables(side, &mut found);
    }
    // (Nor is anything more or less than a complex number.)
    if numerical
      && matches!(c, Expr::Comparison { operators, .. }
      if operators.iter().any(|op| !matches!(
        op,
        crate::syntax::ComparisonOp::Equal
          | crate::syntax::ComparisonOp::NotEqual
      )))
      && operands
        .iter()
        .any(crate::functions::predicate_ast::is_complex_number)
    {
      return true;
    }
    // (A relation between numbers that is neither true nor false.)
    if numerical
      && operands
        .iter()
        .all(crate::functions::predicate_ast::is_numeric_q)
    {
      return true;
    }
    numerical
      && !variables.is_empty()
      && !found.is_empty()
      && found.is_disjoint(&variables)
      && !found
        .iter()
        .any(|s| crate::evaluator::functions::is_builtin_symbol(s))
  };
  let bad = constraints
    .iter()
    .find(|c| !is_valid_constraint(c) || foreign(c) || undetermined(c))?;
  // The exact optimizers name all the constraints together
  // (`x^2 <= 4 && y`), not the part of them that is bad.
  let written = match args.first() {
    Some(Expr::List(items)) if exact && items.len() > 1 => {
      crate::evaluator::evaluate_expr_to_expr(&call("And", items[1..].to_vec()))
        .ok()
    }
    _ => None,
  };
  let bad = written.as_ref().unwrap_or(bad);
  // With machine numbers they leave the problem to the numerical ones.
  let inexact = exact
    && matches!(name, "Minimize" | "Maximize")
    && args.iter().any(crate::syntax::contains_inexact);
  if numerical || inexact {
    let name = if inexact {
      format!("N{name}")
    } else {
      name.to_string()
    };
    let relations =
      Expr::List(constraints.iter().flat_map(single_relations).collect());
    // (Relations with a complex number in them keep their order.)
    let sorted = if contains_imaginary(&relations) {
      relations
    } else {
      crate::evaluator::evaluate_function_call_ast(
        "Sort",
        std::slice::from_ref(&relations),
      )
      .unwrap_or(relations)
    };
    crate::emit_message(&crate::syntax::format_message_with_expr(
      &format!("{name}::bcons: The following constraints are not valid: "),
      &sorted,
      ". Constraints should be equalities, inequalities or domain \
       specifications involving the variables.",
    ));
  } else {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      &format!("{name}::consf: Invalid constraint "),
      bad,
      " encountered. Constraints should be equations, inequalities or \
       variable domain specifications.",
    ));
  }
  Some(Ok(unevaluated(name, args)))
}

/// Runs an optimizer quietly and reports the messages it raised that `keep`
/// selects under `head` in place of `Maximize`/`Minimize` (and their
/// numeric counterparts).
struct RenamedOptimizerMessages<'a, F: Fn(&str) -> bool> {
  head: &'a str,
  keep: F,
}

fn optimizer_messages_as<F: Fn(&str) -> bool>(
  head: &str,
  keep: F,
) -> RenamedOptimizerMessages<'_, F> {
  RenamedOptimizerMessages { head, keep }
}

impl<F: Fn(&str) -> bool> RenamedOptimizerMessages<'_, F> {
  fn run<T>(&self, f: impl FnOnce() -> T) -> T {
    let before = crate::snapshot_warnings();
    let seen = before.messages().len();
    crate::push_quiet();
    let result = f();
    // Read before leaving the quiet block, which drops them.
    let raised = crate::snapshot_warnings().messages()[seen..].to_vec();
    crate::pop_quiet();
    crate::restore_warnings(before);
    for message in raised.iter().filter(|m| (self.keep)(m)) {
      let renamed = ["NMaximize::", "NMinimize::", "Maximize::", "Minimize::"]
        .iter()
        .find(|from| message.contains(*from))
        .map_or_else(
          || message.clone(),
          |from| message.replacen(from, &format!("{}::", self.head), 1),
        );
      crate::emit_message(&renamed);
    }
    result
  }
}

/// The specifications of a minimizer call with each bare variable `x` or
/// `{x}` written out as `{x, 1}`, when there is one to rewrite: as one of
/// several specification arguments, or as the only one given as `{x}`.
fn normalize_bare_minimizer_specs(args: &[Expr]) -> Option<Vec<Expr>> {
  let (positional, options) = split_trailing_options(args);
  let specs = &positional[1..];
  let start = |v: &Expr| Expr::List(vec![v.clone(), Expr::Integer(1)].into());
  // An indexed variable (`x[1]`, `f[x]`) is a call of no built-in.
  let indexed = |e: &Expr| {
    matches!(e, Expr::FunctionCall { name, .. }
      if !crate::evaluator::functions::is_builtin_symbol(name))
  };
  let symbol = |e: &Expr| matches!(e, Expr::Identifier(_)) || indexed(e);
  let rewritten: Vec<Expr> = match specs {
    [Expr::List(items)] if items.len() == 1 && symbol(&items[0]) => {
      vec![start(&items[0])]
    }
    [v] if indexed(v) => vec![start(v)],
    [_] | [] => return None,
    many => {
      let bare = |e: &Expr| {
        symbol(e)
          || matches!(e, Expr::List(items) if items.len() == 1 && symbol(&items[0]))
      };
      if !many.iter().any(bare)
        || !many.iter().all(|e| bare(e) || matches!(e, Expr::List(_)))
      {
        return None;
      }
      many
        .iter()
        .map(|e| match e {
          Expr::List(items) if items.len() == 1 => start(&items[0]),
          Expr::List(_) => e.clone(),
          other => start(other),
        })
        .collect()
    }
  };
  let mut out = vec![positional[0].clone()];
  out.extend(rewritten);
  out.extend(args[positional.len()..].iter().cloned());
  let _ = options;
  Some(out)
}

/// The checks wolframscript makes of the search specification of `FindRoot`
/// and of the `FindMinimum` family (`FindMaximum`, `FindMinValue`,
/// `FindMaxValue`, `FindArgMin`, `FindArgMax`) before it searches, as the
/// message to give (the call then stays unevaluated). In its order:
///
/// - `::fdss`/`::fdssnv`: a specification that is no list (other than a
///   variable, for the minimizers), an empty list, a one-element list of a
///   non-variable, or (FindRoot) a list longer than five;
/// - `::fdin`: several specifications that start differently — one starting
///   value against two (`{x, 1}` and `{y, 2, 3}`; `{1}` and `{2, 3}` without
///   variables);
/// - `::eqineq`: a `{f, cons…}` problem with constraints that are numbers or
///   strings;
/// - `::ivar`: a variable list that holds a non-variable (`{x, 1, 2, 3, 4, 5}`
///   is a list of six variables).
///
/// A specification without variables (`FindRoot[f, {x0}]`) applies `f` as a
/// function; when `f` is no function, FindRoot gives `::nlnum1`.
/// The message for an invalid search specification, and through `repeats`
/// how often Wolfram reports it: a start that is no number, once per attempt
/// (four times, the last as General::stop) when the specification names a
/// variable.
/// Report an invalid search specification of the numeric search `name`
/// (as [`find_search_spec_message`] finds it), giving the call unevaluated.
/// `::fmgz` for a local search of the `FindMinimum` family whose objective
/// has a gradient that is effectively zero at the starting point (where
/// the search then stays): `FindMinimum[x^2, {x, 0}]`, `FindMaxValue[0, x]`.
/// Constrained problems and two-start (derivative-free) searches are left
/// alone.
fn warn_zero_start_gradient(name: &str, args: &[Expr]) {
  let (positional, _) = split_trailing_options(args);
  if positional.len() < 2 || matches!(&positional[0], Expr::List(_)) {
    return;
  }
  let is_var = |e: &Expr| {
    matches!(e, Expr::Identifier(_))
      || matches!(e, Expr::FunctionCall { name, .. }
        if !crate::evaluator::functions::is_builtin_symbol(name))
  };
  // `{x, x0}` or `{x, x0, xmin, xmax}`; a bare variable starts at 1.
  let one = |spec: &Expr| -> Option<(Expr, Expr)> {
    match spec {
      Expr::List(items)
        if (items.len() == 2 || items.len() == 4) && is_var(&items[0]) =>
      {
        Some((items[0].clone(), items[1].clone()))
      }
      v if is_var(v) => Some((v.clone(), Expr::Integer(1))),
      _ => None,
    }
  };
  let specs: Option<Vec<(Expr, Expr)>> = match &positional[1..] {
    [Expr::List(items)]
      if !items.is_empty()
        && items.iter().all(|i| matches!(i, Expr::List(_))) =>
    {
      items.iter().map(one).collect()
    }
    many => many.iter().map(one).collect(),
  };
  let Some(specs) = specs else {
    return;
  };
  let symbols: Vec<Expr> = specs
    .iter()
    .filter(|(v, _)| matches!(v, Expr::Identifier(_)))
    .map(|(v, _)| v.clone())
    .collect();
  // The objective's value comes first: one that is no number (`__`) is
  // reported by the search itself.
  let gradient = Expr::List(
    std::iter::once(positional[0].clone())
      .chain(
        specs
          .iter()
          .map(|(v, _)| call("D", vec![positional[0].clone(), v.clone()])),
      )
      .collect(),
  );
  let at_start = Expr::List(
    specs
      .iter()
      .map(|(v, s)| Expr::Rule {
        pattern: Box::new(v.clone()),
        replacement: Box::new(s.clone()),
      })
      .collect(),
  );
  let probe = call(
    "Block",
    vec![
      Expr::List(symbols.into()),
      call1("N", call("ReplaceAll", vec![gradient, at_start])),
    ],
  );
  // A tiny gradient over a curvature just as tiny still leads somewhere.
  let moves = || {
    let [(variable, start)] = &specs[..] else {
      return false;
    };
    let second = Expr::List(vec![variable.clone(), Expr::Integer(2)].into());
    let step = div2(
      call("D", vec![positional[0].clone(), variable.clone()]),
      call("D", vec![positional[0].clone(), second]),
    );
    let step = call(
      "ReplaceAll",
      vec![step, rule_expr(variable.clone(), start.clone())],
    );
    crate::quietly(|| {
      crate::evaluator::evaluate_expr_to_expr(&call1("N", step))
    })
    .ok()
    .and_then(|s| crate::functions::math_ast::try_eval_to_f64(&s))
    .is_some_and(|s| s.is_finite() && s.abs() > 1e-8)
  };
  let zero = crate::quietly(|| crate::evaluator::evaluate_expr_to_expr(&probe))
    .is_ok_and(|g| match &g {
      Expr::List(items) => {
        let real = |c: &Expr| {
          crate::functions::predicate_ast::is_numeric_q(c)
            && crate::functions::math_ast::try_eval_to_f64(c).is_some()
        };
        real(&items[0])
          && items[1..].iter().all(|c| {
            real(c)
              && crate::functions::math_ast::try_eval_to_f64(c)
                .is_some_and(|v| v.abs() < 1e-14)
          })
      }
      _ => false,
    });
  if zero && !moves() {
    let (is, other) =
      if matches!(name, "FindMaximum" | "FindMaxValue" | "FindArgMax") {
        ("maximum", "minimum")
      } else {
        ("minimum", "maximum")
      };
    crate::emit_message(&format!(
      "{name}::fmgz: Encountered a gradient that is effectively zero. The \
       result returned may not be a {is}; it may be a {other} or a saddle \
       point."
    ));
  }
}

/// `::nsmet` for a transcendental equation or system over the complex numbers
/// that stayed as it was without any message since `before`.
fn report_if_unsolvable(args: &[Expr], solved: &Expr, before: usize) {
  let [system, unknowns] = args else { return };
  if !matches!(solved, Expr::FunctionCall { name, .. }
    if name == "Solve" || name == "NSolve")
    || crate::snapshot_warnings().messages.len() != before
  {
    return;
  }
  let equations = match system {
    Expr::List(items) => items.to_vec(),
    one => vec![one.clone()],
  };
  let unknowns = match unknowns {
    Expr::List(items) => items.to_vec(),
    one => vec![one.clone()],
  };
  let names: Vec<String> = unknowns
    .iter()
    .filter_map(|u| match u {
      Expr::Identifier(name) => Some(name.clone()),
      _ => None,
    })
    .collect();
  if names.len() == unknowns.len()
    && equations.iter().all(|e| {
      matches!(e, Expr::Comparison { operators, .. }
        if matches!(operators[..], [crate::syntax::ComparisonOp::Equal]))
    })
    && crate::functions::polynomial_ast::is_transcendental_system(
      &equations, &names,
    )
  {
    let head = if matches!(solved, Expr::FunctionCall { name, .. }
      if name == "NSolve")
    {
      "NSolve"
    } else {
      "Solve"
    };
    crate::functions::polynomial_ast::solve::report_unsolvable_by(head);
  }
}

/// `Solve` of equations of which some hold machine numbers and others, in
/// other variables, do not: the exact ones have exact solutions
/// (`{x == 5, y == 1.5}`). `None` where the equations do not fall apart so.
fn solve_exact_part_apart(args: &[Expr]) -> Option<Expr> {
  let [system, Expr::List(variables)] = args else {
    return None;
  };
  if variables.len() < 2 || !crate::syntax::contains_inexact(system) {
    return None;
  }
  let names = variables
    .iter()
    .map(|v| match v {
      Expr::Identifier(n) => Some(n.clone()),
      _ => None,
    })
    .collect::<Option<Vec<_>>>()?;
  // The equations, those between lists element by element.
  let mut equations: Vec<Expr> = Vec::new();
  let mut open = vec![system.clone()];
  while let Some(e) = open.pop() {
    match &e {
      Expr::List(items) => open.extend(items.iter().cloned()),
      Expr::FunctionCall { name, args } if name == "And" => {
        open.extend(args.iter().cloned());
      }
      Expr::BinaryOp {
        op: crate::syntax::BinaryOperator::And,
        left,
        right,
      } => open.extend([(**left).clone(), (**right).clone()]),
      Expr::Comparison {
        operands,
        operators,
      } if matches!(operators[..], [crate::syntax::ComparisonOp::Equal]) => {
        match (&operands[0], &operands[1]) {
          (Expr::List(a), Expr::List(b)) if a.len() == b.len() => {
            open.extend(a.iter().zip(b.iter()).map(|(l, r)| {
              Expr::Comparison {
                operands: vec![l.clone(), r.clone()],
                operators: operators.clone(),
              }
            }));
          }
          (Expr::List(_), _) | (_, Expr::List(_)) => return None,
          _ => equations.push(e.clone()),
        }
      }
      _ => return None,
    }
  }
  // The groups of variables that equations connect.
  let mut groups: Vec<(Vec<String>, Vec<Expr>)> = Vec::new();
  for equation in equations {
    let mut own: Vec<String> = names
      .iter()
      .filter(|n| crate::functions::polynomial_ast::contains_var(&equation, n))
      .cloned()
      .collect();
    let mut symbols = std::collections::BTreeSet::new();
    crate::functions::assumed_sign::parameters(&equation, &mut symbols);
    if own.is_empty() || symbols.iter().any(|s| !names.contains(s)) {
      return None;
    }
    let mut members = vec![equation];
    let (joined, apart): (Vec<_>, Vec<_>) = groups
      .into_iter()
      .partition(|(v, _)| v.iter().any(|n| own.contains(n)));
    groups = apart;
    for (v, e) in joined {
      own.extend(v);
      members.extend(e);
    }
    groups.push((own, members));
  }
  let inexact =
    |equations: &[Expr]| equations.iter().any(crate::syntax::contains_inexact);
  if groups.len() < 2
    || groups.iter().all(|(_, e)| inexact(e))
    || names
      .iter()
      .any(|n| !groups.iter().any(|(v, _)| v.contains(n)))
  {
    return None;
  }
  // (In the order of the variables; every solution of one group goes with
  // every one of the others.)
  groups.sort_by_key(|(own, _)| names.iter().position(|n| own.contains(n)));
  let mut whole: Vec<Vec<Expr>> = vec![Vec::new()];
  for (own, members) in groups {
    let wanted: Vec<Expr> = names
      .iter()
      .filter(|n| own.contains(n))
      .map(|n| Expr::Identifier(n.clone()))
      .collect();
    let solved = crate::quietly(|| {
      crate::evaluator::evaluate_function_call_ast(
        "Solve",
        &[
          Expr::List(members.into()),
          Expr::List(wanted.clone().into()),
        ],
      )
    })
    .ok()?;
    let Expr::List(ref solutions) = solved else {
      return None;
    };
    let mut next = Vec::new();
    for rules in &whole {
      for solution in solutions {
        let Expr::List(found) = solution else {
          return None;
        };
        if found.len() != wanted.len() {
          return None;
        }
        let mut rules = rules.clone();
        rules.extend(found.iter().cloned());
        next.push(rules);
      }
    }
    whole = next;
  }
  let place = |rule: &Expr| {
    crate::functions::expr_form::rule_parts(rule)
      .and_then(|(key, ..)| {
        variables
          .iter()
          .position(|v| crate::evaluator::expr_equal(v, key))
      })
      .unwrap_or(usize::MAX)
  };
  Some(Expr::List(
    whole
      .into_iter()
      .map(|mut rules| {
        rules.sort_by_key(place);
        Expr::List(rules.into())
      })
      .collect(),
  ))
}

/// The constraints of `FindMinimum[{f, cons…}, specs…]` that hold a symbol
/// other than the variables.
fn holds_foreign_constraint(args: &[Expr]) -> bool {
  let (positional, _) = split_trailing_options(args);
  let [Expr::List(problem), specs @ ..] = positional else {
    return false;
  };
  if problem.len() < 2 || specs.is_empty() {
    return false;
  }
  let mut variables = std::collections::HashSet::new();
  for spec in specs {
    crate::functions::polynomial_ast::collect_variables(spec, &mut variables);
  }
  let mut found = std::collections::HashSet::new();
  for constraint in &problem[1..] {
    let Expr::Comparison { operands, .. } = constraint else {
      continue;
    };
    for side in operands {
      crate::functions::polynomial_ast::collect_variables(side, &mut found);
    }
  }
  found.iter().any(|symbol| {
    !variables.contains(symbol)
      && !crate::evaluator::functions::is_builtin_symbol(symbol)
  })
}

pub(crate) fn reject_search_spec(name: &str, args: &[Expr]) -> Option<Expr> {
  let mut repeats = 1;
  let message = find_search_spec_message(name, args, &mut repeats)?;
  for _ in 0..repeats {
    crate::emit_message(&message);
  }
  Some(unevaluated(name, args))
}

/// `::dupv` for a variable that two of the search specifications start with.
fn repeated_variable(
  name: &str,
  specs: &[Expr],
  call_expr: &Expr,
) -> Option<String> {
  let variables: Vec<&Expr> = specs
    .iter()
    .filter_map(|s| match s {
      Expr::List(items) => items.first(),
      v => Some(v),
    })
    .filter(|v| {
      matches!(v, Expr::Identifier(_) | Expr::FunctionCall { .. })
        && !crate::functions::predicate_ast::is_numeric_q(v)
    })
    .collect();
  let twice = variables.iter().enumerate().find_map(|(i, v)| {
    variables[..i]
      .iter()
      .any(|w| crate::evaluator::expr_equal(v, w))
      .then_some(*v)
  })?;
  Some(crate::syntax::format_message_slots(
    &format!("{name}::dupv: Duplicate variable {{}} found in {{}}."),
    &[twice, call_expr],
  ))
}

fn find_search_spec_message(
  name: &str,
  args: &[Expr],
  repeats: &mut usize,
) -> Option<String> {
  *repeats = 1;
  let root = name == "FindRoot";
  let (positional, _) = split_trailing_options(args);
  // A rule in second place is the search specification, not an option.
  let positional = if positional.len() == 1 && args.len() >= 2 {
    &args[..2]
  } else {
    positional
  };
  if positional.len() < 2 {
    return None;
  }
  let call_expr = unevaluated(name, args);
  let fdss = |e: &Expr| {
    crate::syntax::format_message_with_expr(
      &format!("{name}::fdss: Search specification "),
      e,
      " should be a list with 1 to 5 elements.",
    )
  };
  let fdssnv = |e: &Expr| {
    crate::syntax::format_message_with_expr(
      &format!("{name}::fdssnv: Search specification "),
      e,
      " without variables should be a list with 1 to 4 elements.",
    )
  };
  let is_var = |e: &Expr| match e {
    Expr::Identifier(s) => {
      !matches!(
        s.as_str(),
        "Infinity" | "ComplexInfinity" | "Indeterminate" | "True" | "False"
      ) && !crate::functions::predicate_ast::is_numeric_q(e)
    }
    Expr::FunctionCall { name, .. }
      if matches!(
        name.as_str(),
        "Rational" | "Complex" | "DirectedInfinity"
      ) =>
    {
      false
    }
    // Indexed variables such as `x[1]` and `T[0][t]`.
    Expr::FunctionCall { .. } | Expr::CurriedCall { .. } => {
      !crate::functions::predicate_ast::is_numeric_q(e)
    }
    _ => false,
  };
  // A call of a built-in function cannot stand for a variable.
  let system_call = |e: &Expr| {
    matches!(e, Expr::FunctionCall { name, .. }
      if crate::evaluator::functions::is_builtin_symbol(name))
  };
  // FindRoot holds its arguments; a specification that is no list is
  // reported evaluated (`10^20` as `100000000000000000000`). Lists are left
  // alone, as their variables are localized.
  let evaluated_specs: Vec<Expr> = positional[1..]
    .iter()
    .map(|spec| match spec {
      Expr::List(_) => spec.clone(),
      other if root => crate::evaluator::evaluate_expr_to_expr(other)
        .unwrap_or_else(|_| other.clone()),
      other => other.clone(),
    })
    .collect();
  let specs = &evaluated_specs[..];
  if let [spec] = specs {
    match spec {
      Expr::List(items) if items.is_empty() => {
        return Some(if root { fdss(spec) } else { fdssnv(spec) });
      }
      Expr::List(items) => {
        if root && items.len() > 5 && !matches!(items[0], Expr::List(_)) {
          return Some(fdss(spec));
        }
        if items.iter().all(|i| matches!(i, Expr::List(_))) {
          if let Some(empty) = items
            .iter()
            .find(|i| matches!(i, Expr::List(l) if l.is_empty()))
          {
            return Some(if root { fdss(empty) } else { fdssnv(empty) });
          }
          if let Some(message) = repeated_variable(name, items, &call_expr) {
            return Some(message);
          }
        } else if !root && items.len() == 1 && !is_var(&items[0]) {
          return Some(fdssnv(&items[0]));
        } else if !root
          && items.iter().all(is_var)
          && let Some(message) = repeated_variable(name, items, &call_expr)
        {
          // (`{x, y}` is a list of variables to an optimizer.)
          return Some(message);
        }
      }
      other if is_var(other) => {
        if root {
          return Some(fdss(other));
        }
        if system_call(other) {
          return Some(fdssnv(other));
        }
      }
      other => return Some(if root { fdss(other) } else { fdssnv(other) }),
    }
  } else {
    // Without any variable named, a specification that is neither a list
    // nor a variable is one without variables; with one, every list must
    // start with a variable too.
    let names_variable = specs.iter().any(|s| match s {
      Expr::List(items) => {
        items.first().is_some_and(|v| is_var(v) && !system_call(v))
      }
      other => is_var(other),
    });
    if !root
      && !names_variable
      && let Some(odd) = specs
        .iter()
        .find(|s| !matches!(s, Expr::List(_)) && !is_var(s))
    {
      return Some(fdssnv(odd));
    }
    for spec in specs {
      match spec {
        Expr::List(items) if items.is_empty() => {
          return Some(if root { fdss(spec) } else { fdssnv(spec) });
        }
        Expr::List(items)
          if names_variable
            && if root {
              crate::functions::predicate_ast::is_numeric_q(&items[0])
            } else {
              !is_var(&items[0]) || system_call(&items[0])
            } =>
        {
          return Some(crate::syntax::format_message_with_expr(
            &format!("{name}::ivar: "),
            &items[0],
            " is not a valid variable.",
          ));
        }
        Expr::List(_) => {}
        other if is_var(other) && !root && !system_call(other) => {}
        other if !root => {
          return Some(crate::syntax::format_message_with_expr(
            &format!("{name}::ivar: "),
            other,
            " is not a valid variable.",
          ));
        }
        // (Counted by whether another specification has a variable.)
        other => {
          let listed = specs.iter().any(|s| {
            matches!(s, Expr::List(items)
              if items.first().is_some_and(is_var))
          });
          return Some(if listed { fdss(other) } else { fdssnv(other) });
        }
      }
    }
    // One starting value or two: `{x, x0, x1}` and `{x, x0, x1, xmin,
    // xmax}`, or without a variable `{x0, x1}`/`{x0, x1, xmin, xmax}`.
    let two_starts = |spec: &Expr| match spec {
      Expr::List(items) if is_var(&items[0]) => {
        items.len() == 3 || items.len() == 5
      }
      Expr::List(items) => items.len() == 2 || items.len() == 4,
      _ => false,
    };
    if !root && let Some(message) = repeated_variable(name, specs, &call_expr) {
      return Some(message);
    }
    let first = two_starts(&specs[0]);
    if let Some(odd) = specs.iter().find(|s| two_starts(s) != first) {
      // A number stands where the variable belongs.
      if let (Expr::List(items), Expr::List(before)) = (odd, &specs[0])
        && !is_var(&items[0])
        && is_var(&before[0])
      {
        return Some(crate::syntax::format_message_with_expr(
          &format!("{name}::ivar: "),
          &items[0],
          " is not a valid variable.",
        ));
      }
      return Some(crate::syntax::format_message_pieces(&[
        crate::syntax::MessagePiece::Text(format!(
          "{name}::fdin: The form of start specification "
        )),
        crate::syntax::MessagePiece::Expr(odd),
        crate::syntax::MessagePiece::Text(" in ".to_string()),
        crate::syntax::MessagePiece::Expr(&call_expr),
        crate::syntax::MessagePiece::Text(
          " is inconsistent with other start specifications.".to_string(),
        ),
      ]));
    }
  }
  if !root
    && let Expr::List(problem) = &positional[0]
    && problem.len() >= 2
  {
    fn flatten(e: &Expr, out: &mut Vec<Expr>) {
      match e {
        Expr::List(items) => items.iter().for_each(|i| flatten(i, out)),
        other => out.push(other.clone()),
      }
    }
    let mut constraints = Vec::new();
    problem[1..]
      .iter()
      .for_each(|c| flatten(c, &mut constraints));
    // Equations, inequalities, domain statements and logical combinations
    // of them; anything else (a number, a symbol, `f[x]`) is none.
    let not_a_constraint = |c: &Expr| match c {
      Expr::Identifier(s) => s != "True" && s != "False",
      Expr::Comparison { .. } => false,
      Expr::FunctionCall { name, .. } => !matches!(
        name.as_str(),
        "Equal"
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
          | "Element"
          | "NotElement"
      ),
      Expr::BinaryOp { op, .. } => !matches!(
        op,
        crate::syntax::BinaryOperator::And | crate::syntax::BinaryOperator::Or
      ),
      Expr::UnaryOp { op, .. } => {
        !matches!(op, crate::syntax::UnaryOperator::Not)
      }
      _ => true,
    };
    if constraints.iter().any(not_a_constraint) {
      return Some(crate::syntax::format_message_with_expr(
        &format!("{name}::eqineq: Constraints in "),
        &Expr::List(constraints.into()),
        " are not all equality or inequality constraints. With the exception \
         of integer domain constraints for linear programming, domain \
         constraints or constraints with Unequal (!=) are not supported.",
      ));
    }
  }
  // `::srect`: a starting value that is no number. A specification whose
  // first element is no variable has none (`{x0, x1}`); FindRoot also reads
  // `{e}` that way.
  // A spec list `{{x, x0}, {y, y0}}` holds one specification per variable.
  let spec_lists: Vec<&[Expr]> = match specs {
    [Expr::List(items)]
      if !items.is_empty()
        && !items.iter().any(|i| matches!(i, Expr::List(_))) =>
    {
      vec![&items[..]]
    }
    [Expr::List(items)] if items.iter().all(|i| matches!(i, Expr::List(_))) => {
      items
        .iter()
        .filter_map(|i| match i {
          Expr::List(inner)
            if !inner.is_empty()
              && !inner.iter().any(|e| matches!(e, Expr::List(_))) =>
          {
            Some(&inner[..])
          }
          _ => None,
        })
        .collect()
    }
    several => several
      .iter()
      .filter_map(|spec| match spec {
        Expr::List(items)
          if !items.is_empty()
            && !items.iter().any(|i| matches!(i, Expr::List(_))) =>
        {
          Some(&items[..])
        }
        _ => None,
      })
      .collect(),
  };
  for items in spec_lists {
    let no_variable = !is_var(&items[0]) || (root && items.len() == 1);
    let starts = if no_variable { items } else { &items[1..] };
    // FindRoot holds its arguments, so a starting value may still be a
    // computation (`N[x0]`).
    let numeric = |e: &Expr| {
      crate::functions::predicate_ast::is_numeric_q(e)
        || crate::evaluator::evaluate_expr_to_expr(e)
          .is_ok_and(|v| crate::functions::predicate_ast::is_numeric_q(&v))
    };
    // `{x, y}` and `{x, y, z, …}` name variables for the optimizers; a
    // start that is no variable (`{x, -Infinity}`), or any value of a
    // longer spec that is not all variables, is checked.
    let computed = |e: &Expr| {
      crate::functions::symbolic_sums::as_power(e).is_some()
        || matches!(e, Expr::BinaryOp { .. } | Expr::UnaryOp { .. })
        || matches!(e, Expr::FunctionCall { name, .. }
          if matches!(name.as_str(), "Plus" | "Times"))
    };
    let several = !matches!(specs, [Expr::List(only)]
      if !matches!(only.first(), Some(Expr::List(_))));
    let checked = no_variable
      || root
      || items.len() == 2 && (several || computed(&items[1]))
      || (items.len() >= 3 && !items[1..].iter().all(is_var))
      || (items.len() == 2
        && !is_var(&items[1])
        // (Any non-numeric symbol counts, `Infinity` included.)
        && (!matches!(items[1], Expr::Identifier(_))
          || crate::functions::predicate_ast::is_numeric_q(&items[1])));
    if !root
      && matches!(specs, [Expr::List(only)] if only.len() == 2)
      && let [number, start] = items
      && numeric(number)
      && !numeric(start)
    {
      *repeats = 1;
      return Some(crate::syntax::format_message_with_expr(
        &format!("{name}::ivar: "),
        number,
        " is not a valid variable.",
      ));
    }
    // A starting value alone among several is in a variable's place.
    if !root
      && let [Expr::List(several)] = specs
      && several.len() > 1
      && let [only] = items
      && numeric(only)
    {
      *repeats = 1;
      return Some(crate::syntax::format_message_with_expr(
        &format!("{name}::ivar: "),
        only,
        " is not a valid variable.",
      ));
    }
    // The bounds of `{x, x0, x1, low, high}` are checked with the search.
    let starts = if !root && items.len() == 5 {
      &starts[..2]
    } else {
      starts
    };
    if checked && let Some(bad) = starts.iter().find(|v| !numeric(v)) {
      *repeats = if no_variable { 1 } else { 4 };
      return Some(crate::syntax::format_message_pieces(&[
        crate::syntax::MessagePiece::Text(format!("{name}::srect: Value ")),
        // (The optimizers have made a machine number of it.)
        crate::syntax::MessagePiece::Expr(&if root {
          bad.clone()
        } else {
          crate::functions::math_ast::n_eval(bad)
            .unwrap_or_else(|_| bad.clone())
        }),
        crate::syntax::MessagePiece::Text(
          " in search specification ".to_string(),
        ),
        crate::syntax::MessagePiece::Expr(&Expr::List(items.to_vec().into())),
        crate::syntax::MessagePiece::Text(
          " is not a number or array of numbers.".to_string(),
        ),
      ]));
    }
    // The optimizers start from real numbers only (`::fmns`).
    if checked && !root {
      let values: Vec<Expr> = starts
        .iter()
        .map(|v| {
          crate::evaluator::evaluate_expr_to_expr(&Expr::FunctionCall {
            name: "N".to_string(),
            args: vec![v.clone()].into(),
          })
          .unwrap_or_else(|_| v.clone())
        })
        .collect();
      let complex = values.iter().any(|v| {
        crate::functions::math_ast::try_extract_complex_float(v)
          .is_some_and(|(_, im)| im != 0.0)
      });
      if complex {
        let values = Expr::List(values.into());
        *repeats = 4;
        use crate::syntax::MessagePiece;
        return Some(crate::syntax::format_message_pieces(&[
          MessagePiece::Text(format!("{name}::fmns: Starting value ")),
          MessagePiece::Expr(&values),
          MessagePiece::Text(" contains numbers that are not real.".into()),
        ]));
      }
    }
  }
  // Without variables the first argument is applied to the starting
  // values, which only a function can take.
  {
    let first_start = |spec: &Expr| match spec {
      Expr::List(items)
        if !items.is_empty()
          && !is_var(&items[0])
          && (root || !matches!(items[0], Expr::List(_))) =>
      {
        Some(items[0].clone())
      }
      _ => None,
    };
    let starts: Option<Vec<Expr>> = match specs {
      [Expr::List(items)]
        if !items.is_empty()
          && items.iter().all(|i| matches!(i, Expr::List(_))) =>
      {
        items.iter().map(first_start).collect()
      }
      [spec] => first_start(spec).map(|s| vec![s]),
      many => many.iter().map(first_start).collect(),
    };
    if let Some(starts) = starts {
      let n = |e: &Expr| {
        crate::evaluator::evaluate_function_call_ast(
          "N",
          std::slice::from_ref(e),
        )
        .unwrap_or_else(|_| e.clone())
      };
      // A minimizer's objective may come with constraints.
      let objective = match &positional[0] {
        Expr::List(problem) if !root && !problem.is_empty() => &problem[0],
        other => other,
      };
      // A maximizer minimizes the negated function (`(-f)[x0]`), which no
      // function can take.
      let f = if matches!(name, "FindMaximum" | "FindMaxValue" | "FindArgMax") {
        crate::evaluator::evaluate_function_call_ast(
          "Times",
          &[Expr::Integer(-1), objective.clone()],
        )
        .unwrap_or_else(|_| objective.clone())
      } else {
        n(objective)
      };
      let values: Vec<Expr> = starts.iter().map(n).collect();
      let applied = Expr::CurriedCall {
        func: Box::new(f),
        args: values.clone(),
      };
      let real = |e: &Expr| {
        crate::functions::predicate_ast::is_numeric_q(e)
          && !matches!(e, Expr::FunctionCall { name, .. } if name == "Complex")
      };
      let numeric = |e: &Expr| {
        if root {
          crate::functions::predicate_ast::is_numeric_q(e)
            || matches!(e, Expr::List(items)
              if items.iter().all(crate::functions::predicate_ast::is_numeric_q))
        } else {
          real(e)
        }
      };
      let value =
        crate::quietly(|| crate::evaluator::evaluate_expr_to_expr(&applied));
      if !value.as_ref().is_ok_and(numeric) {
        let arguments = Expr::List(values.clone().into());
        return Some(if root {
          crate::syntax::format_message_pieces(&[
            crate::syntax::MessagePiece::Text(
              "FindRoot::nlnum1: The function value ".to_string(),
            ),
            crate::syntax::MessagePiece::Expr(&Expr::List(
              vec![applied.clone()].into(),
            )),
            crate::syntax::MessagePiece::Text(format!(
              " is not a list of numbers with dimensions {{{}}} when the \
               arguments are ",
              values.len()
            )),
            crate::syntax::MessagePiece::Expr(&arguments),
            crate::syntax::MessagePiece::Text(".".to_string()),
          ])
        } else {
          crate::syntax::format_message_pieces(&[
            crate::syntax::MessagePiece::Text(format!(
              "{name}::nrnum1: The function value "
            )),
            crate::syntax::MessagePiece::Expr(&applied),
            crate::syntax::MessagePiece::Text(
              " is not a real number when the arguments are ".to_string(),
            ),
            crate::syntax::MessagePiece::Expr(&arguments),
            crate::syntax::MessagePiece::Text(".".to_string()),
          ])
        });
      }
    }
  }
  if !root && let [Expr::List(items)] = specs {
    let ivar = |e: &Expr| {
      crate::syntax::format_message_with_expr(
        &format!("{name}::ivar: "),
        e,
        " is not a valid variable.",
      )
    };
    if items.iter().any(|i| matches!(i, Expr::List(_))) {
      for item in items {
        match item {
          Expr::List(sub) if !sub.is_empty() && !is_var(&sub[0]) => {
            if is_var(&items[0])
              || matches!(&items[0], Expr::List(f) if !f.is_empty() && is_var(&f[0]))
            {
              return Some(ivar(&sub[0]));
            }
          }
          Expr::List(_) => {}
          other if !is_var(other) => return Some(ivar(other)),
          _ => {}
        }
      }
    } else if items.len() > 5
      && is_var(&items[0])
      && let Some(bad) = items.iter().find(|i| !is_var(i))
    {
      return Some(ivar(bad));
    }
  }
  None
}

/// `FindRoot[f, {x0}]`, `FindMinimum[f, {x0, x1}]`, ...: specifications
/// without variables search over the arguments of the function `f`. The
/// call is solved for fresh variables `f` is applied to, and the variables'
/// values are reported in place of rules.
fn find_without_variables(
  name: &str,
  args: &[Expr],
) -> Option<Result<Expr, InterpreterError>> {
  let root = name == "FindRoot";
  if matches!(&args[0], Expr::Comparison { .. } | Expr::List(_)) {
    return None;
  }
  let (positional, _) = split_trailing_options(args);
  let options = &args[positional.len()..];
  // A symbol is a variable even when it has a value (`th = 0.3; FindRoot[f,
  // {th, 1}]`); only numeric constants such as Pi are starting values.
  let numeric = |e: &Expr| {
    crate::functions::predicate_ast::is_numeric_q(e)
      || !matches!(e, Expr::Identifier(_))
        && crate::evaluator::evaluate_expr_to_expr(e)
          .is_ok_and(|v| crate::functions::predicate_ast::is_numeric_q(&v))
  };
  // FindRoot also reads `{x0}` this way; for the minimizers it takes two
  // starting values, with or without bounds.
  let starts_only = |spec: &Expr| match spec {
    Expr::List(items)
      if (if root {
        (1..=4).contains(&items.len())
      } else {
        items.len() == 2 || items.len() == 4
      }) && items.iter().all(numeric) =>
    {
      Some(items.to_vec())
    }
    _ => None,
  };
  let specs: Vec<Vec<Expr>> = match &positional[1..] {
    [Expr::List(items)]
      if !items.is_empty()
        && items.iter().all(|i| matches!(i, Expr::List(_))) =>
    {
      items.iter().map(starts_only).collect::<Option<_>>()?
    }
    many if !many.is_empty() => {
      many.iter().map(starts_only).collect::<Option<_>>()?
    }
    _ => return None,
  };
  let vars: Vec<Expr> = (1..=specs.len())
    .map(|i| Expr::Identifier(format!("{name}$x{i}")))
    .collect();
  let mut inner = vec![Expr::CurriedCall {
    func: Box::new(args[0].clone()),
    args: vars.clone(),
  }];
  for (var, starts) in vars.iter().zip(specs) {
    let mut spec = vec![var.clone()];
    spec.extend(starts);
    inner.push(Expr::List(spec.into()));
  }
  inner.extend(options.iter().cloned());
  let result = crate::evaluator::evaluate_function_call_ast(name, &inner);
  let values = |rules: &Expr| match rules {
    Expr::List(rules) => rules
      .iter()
      .map(|r| match r {
        Expr::Rule { replacement, .. } => Some(replacement.as_ref().clone()),
        _ => None,
      })
      .collect::<Option<Vec<_>>>()
      .map(|v| Expr::List(v.into())),
    _ => None,
  };
  Some(result.map(|found| match (name, &found) {
    ("FindRoot", rules) => values(rules),
    ("FindMinimum", Expr::List(parts)) if parts.len() == 2 => values(&parts[1])
      .map(|v| Expr::List(vec![parts[0].clone(), v].into())),
    ("FindMinValue" | "FindArgMin", value) if !matches!(value, Expr::FunctionCall { name: n, .. } if n == name) => {
      Some(found.clone())
    }
    _ => None,
  }
  .unwrap_or_else(|| unevaluated(name, args))))
}

/// `system` with the inequalities `Positive[x]`, `Negative[x]`, … stand for
/// in place of them; `None` where there are none.
fn signs_as_inequalities(system: &Expr) -> Option<Expr> {
  use crate::syntax::ComparisonOp;
  let changed = std::cell::Cell::new(false);
  fn go(e: &Expr, changed: &std::cell::Cell<bool>) -> Expr {
    match e {
      Expr::FunctionCall { name, args } if args.len() == 1 => {
        let operator = match name.as_str() {
          "Positive" => ComparisonOp::Greater,
          "Negative" => ComparisonOp::Less,
          "NonNegative" => ComparisonOp::GreaterEqual,
          "NonPositive" => ComparisonOp::LessEqual,
          "Not" => {
            return crate::syntax::map_children(e, &|c| go(c, changed));
          }
          _ => return e.clone(),
        };
        changed.set(true);
        Expr::Comparison {
          operands: vec![args[0].clone(), Expr::Integer(0)],
          operators: vec![operator],
        }
      }
      Expr::FunctionCall { name, .. }
        if !matches!(
          name.as_str(),
          "And"
            | "Or"
            | "Not"
            | "Xor"
            | "Nand"
            | "Nor"
            | "Implies"
            | "Equivalent"
            | "Exists"
            | "ForAll"
        ) =>
      {
        e.clone()
      }
      Expr::FunctionCall { .. }
      | Expr::List(_)
      | Expr::BinaryOp { .. }
      | Expr::UnaryOp { .. } => {
        crate::syntax::map_children(e, &|c| go(c, changed))
      }
      _ => e.clone(),
    }
  }
  let written = go(system, &changed);
  changed.get().then_some(written)
}

pub fn dispatch_polynomial_functions(
  name: &str,
  args: &[Expr],
) -> Option<Result<Expr, InterpreterError>> {
  let args = &*strip_default_domain(name, args);
  // `Positive[x]` is the inequality `x > 0` to what solves or optimizes.
  if matches!(
    name,
    "Solve"
      | "SolveValues"
      | "NSolve"
      | "NSolveValues"
      | "Reduce"
      | "Resolve"
      | "FindInstance"
      | "Minimize"
      | "Maximize"
      | "MinValue"
      | "MaxValue"
      | "ArgMin"
      | "ArgMax"
      | "NMinimize"
      | "NMaximize"
      | "NMinValue"
      | "NMaxValue"
      | "NArgMin"
      | "NArgMax"
  ) && let [system, rest @ ..] = args
    && let Some(written) = signs_as_inequalities(system)
  {
    let mut given =
      vec![match crate::evaluator::evaluate_expr_to_expr(&written) {
        Ok(system) => system,
        Err(e) => return Some(Err(e)),
      }];
    given.extend(rest.iter().cloned());
    return Some(
      crate::evaluator::evaluate_function_call_ast(name, &given).map(|value| {
        if matches!(&value, Expr::FunctionCall { name: head, .. } if head == name)
        {
          unevaluated(name, args)
        } else {
          value
        }
      }),
    );
  }
  // A variable named twice is one.
  if matches!(name, "Minimize" | "Maximize")
    && let [f, Expr::List(variables), rest @ ..] = args
  {
    let mut distinct: Vec<Expr> = Vec::new();
    for v in variables {
      if !distinct.iter().any(|d| crate::evaluator::expr_equal(d, v)) {
        distinct.push(v.clone());
      }
    }
    if distinct.len() < variables.len() {
      let mut single = vec![f.clone(), Expr::List(distinct.into())];
      single.extend(rest.iter().cloned());
      return dispatch_polynomial_functions(name, &single);
    }
  }
  // `Minimize[f, Element[{x, y}, reg]]` names the variables by their domain.
  if matches!(
    name,
    "Minimize"
      | "Maximize"
      | "MinValue"
      | "MaxValue"
      | "ArgMin"
      | "ArgMax"
      | "NMinimize"
      | "NMaximize"
      | "NMinValue"
      | "NMaxValue"
      | "NArgMin"
      | "NArgMax"
  ) && let Some(rewritten) =
    crate::functions::polynomial_ast::variables_in_domain(args)
  {
    let result = dispatch_polynomial_functions(name, &rewritten);
    return Some(match result {
      Some(Ok(Expr::FunctionCall { name: ref head, .. })) if head == name => {
        Ok(unevaluated(name, args))
      }
      Some(result) => result,
      None => Ok(unevaluated(name, args)),
    });
  }
  if let Some(result) = reject_invalid_constraints(name, args) {
    return Some(result);
  }
  match name {
    "HornerForm" if (1..=3).contains(&args.len()) => {
      return Some(crate::functions::polynomial_ast::horner_form_ast(args));
    }
    "Distribute" if !args.is_empty() && args.len() <= 5 => {
      return Some(distribute_ast(args));
    }
    "Solve" | "Reduce" | "FindInstance"
      if let Some(value) =
        crate::functions::polynomial_ast::polynomial_mod::modular_system_with_fractions(
          name, args,
        ) =>
    {
      return Some(value);
    }
    // Fractions without a value modulo the number leave the call alone.
    "PolynomialRemainder"
    | "PolynomialQuotient"
    | "PolynomialQuotientRemainder"
    | "PolynomialGCD"
    | "PolynomialLCM"
      if crate::functions::polynomial_ast::polynomial_mod::lacks_residues(
        name, args,
      ) =>
    {
      return Some(Ok(unevaluated(name, args)));
    }
    "PolynomialRemainder" if args.len() >= 3 => {
      return Some(crate::functions::polynomial_ast::polynomial_remainder_ast(
        args,
      ));
    }
    "PolynomialQuotient" if args.len() >= 3 => {
      return Some(crate::functions::polynomial_ast::polynomial_quotient_ast(
        args,
      ));
    }
    "PolynomialQuotientRemainder" if args.len() >= 3 => {
      return Some(
        crate::functions::polynomial_ast::polynomial_quotient_remainder_ast(
          args,
        ),
      );
    }
    // An inequality with a list on a side holds for each element.
    "Reduce" | "Resolve"
      if let Some(statement) = args.first()
        && let Some(threaded) = inequalities_by_element(statement) =>
    {
      let mut args = args.to_vec();
      args[0] = match crate::evaluator::evaluate_expr_to_expr(&threaded) {
        Ok(statement) => statement,
        Err(e) => return Some(Err(e)),
      };
      return Some(crate::evaluator::evaluate_function_call_ast(name, &args));
    }
    // A quantifier over something that is no variable is dropped.
    "Reduce" | "Resolve"
      if let Some(statement) = args.first()
        && let Some(plain) = without_invalid_quantifiers(statement) =>
    {
      let mut rewritten = args.to_vec();
      rewritten[0] = match crate::evaluator::evaluate_expr_to_expr(&plain) {
        Ok(statement) => statement,
        Err(e) => return Some(Err(e)),
      };
      return Some(
        crate::evaluator::evaluate_function_call_ast(name, &rewritten).map(
          |result| match &result {
            Expr::FunctionCall { name: head, .. } if head == name => {
              if name == "Reduce" {
                unevaluated(name, args)
              } else {
                rewritten.swap_remove(0)
              }
            }
            _ => result,
          },
        ),
      );
    }
    "Reduce" | "Resolve"
      if let Some(result) = reduce_argument_checks(name, args) =>
    {
      return Some(result);
    }
    "Resolve" if args.len() == 1 || args.len() == 2 => {
      return Some(crate::functions::resolve_ast::resolve_ast(args));
    }
    "Subresultants" if args.len() == 3 || args.len() == 4 => {
      return Some(crate::functions::polynomial_ast::subresultants_ast(args));
    }
    "SubresultantPolynomials" if args.len() == 3 || args.len() == 4 => {
      return Some(
        crate::functions::polynomial_ast::subresultant_polynomials_ast(args),
      );
    }
    "SubresultantPolynomialRemainders"
      if args.len() == 3 || args.len() == 4 =>
    {
      return Some(
        crate::functions::polynomial_ast::subresultant_polynomial_remainders_ast(
          args,
        ),
      );
    }
    "SymmetricReduction" if args.len() == 2 || args.len() == 3 => {
      use crate::syntax::{MessagePiece, format_message_pieces};
      let Expr::List(vars) = &args[1] else {
        crate::emit_message(&format_message_pieces(&[
          MessagePiece::Text("SymmetricReduction::nvarl: ".to_string()),
          MessagePiece::Expr(&args[1]),
          MessagePiece::Text(" is not a list of variables.".to_string()),
        ]));
        return Some(Ok(unevaluated(name, args)));
      };
      // The names of the symmetric polynomials pair with the variables.
      if let Some(names) = args.get(2)
        && !matches!(names, Expr::List(ns) if ns.len() == vars.len())
      {
        crate::emit_message(&format_message_pieces(&[
          MessagePiece::Text("SymmetricReduction::neql: Lists ".to_string()),
          MessagePiece::Expr(&args[1]),
          MessagePiece::Text(" and ".to_string()),
          MessagePiece::Expr(names),
          MessagePiece::Text(" have different lengths.".to_string()),
        ]));
        return Some(Ok(unevaluated(name, args)));
      }
      return Some(crate::functions::polynomial_ast::symmetric_reduction_ast(
        args,
      ));
    }
    "TrigFactor" if args.len() == 1 => {
      return Some(crate::functions::trig_factor_ast::trig_factor_ast(args));
    }
    // Without variables, the basis is taken in all of them.
    "GroebnerBasis" if args.len() == 1 => {
      let polys = match &args[0] {
        Expr::List(_) => args[0].clone(),
        other => Expr::List(vec![other.clone()].into()),
      };
      let vars = match crate::evaluator::evaluate_function_call_ast(
        "Variables",
        std::slice::from_ref(&polys),
      ) {
        Ok(v) => v,
        Err(e) => return Some(Err(e)),
      };
      return Some(crate::evaluator::evaluate_function_call_ast(
        "GroebnerBasis",
        &[polys, vars],
      ));
    }
    "GroebnerBasis" if args.len() == 2 || args.len() == 3 => {
      // Every variable (and every one to eliminate) must be one.
      let bad = args[1..]
        .iter()
        .filter(|a| !matches!(a, Expr::Rule { .. } | Expr::RuleDelayed { .. }))
        .flat_map(|a| match a {
          Expr::List(vs) => vs.iter().collect::<Vec<_>>(),
          v => vec![v],
        })
        .find(|v| crate::functions::calculus_ast::is_invalid_variable(v));
      if let Some(bad) = bad {
        crate::functions::calculus_ast::emit_invalid_variable("General", bad);
        return Some(Ok(unevaluated(name, args)));
      }
      return Some(crate::functions::groebner_ast::groebner_basis_ast(args));
    }
    // A lone polynomial is its own gcd, normalized like `PolynomialGCD[p, p]`.
    "PolynomialGCD" | "PolynomialLCM"
      if args.len() == 1 && !matches!(&args[0], Expr::Rule { .. }) =>
    {
      return Some(crate::evaluator::evaluate_function_call_ast(
        name,
        &[args[0].clone(), args[0].clone()],
      ));
    }
    "PolynomialGCD" if args.len() >= 2 => {
      return Some(crate::functions::polynomial_ast::polynomial_gcd_ast(args));
    }
    // Several polynomials are reduced one by one.
    "PolynomialReduce"
      if (2..=3).contains(&args.len())
        && matches!(&args[0], Expr::List(_)) =>
    {
      let Expr::List(items) = &args[0] else {
        return None;
      };
      let mut rest = args[1..].to_vec();
      // Without variables they are those of all the polynomials.
      if rest.len() == 1 {
        rest.push(
          crate::evaluator::evaluate_function_call_ast(
            "Variables",
            &[Expr::List(args.to_vec().into())],
          )
          .ok()?,
        );
      }
      let reduced: Result<Vec<Expr>, InterpreterError> = items
        .iter()
        .map(|item| {
          let mut call_args = vec![item.clone()];
          call_args.extend(rest.iter().cloned());
          crate::evaluator::evaluate_function_call_ast(name, &call_args)
        })
        .collect();
      return Some(reduced.map(|items| Expr::List(items.into())));
    }
    // A lone divisor is a list of one, in the variables of the two.
    "PolynomialReduce" if args.len() == 2 => {
      let divisors = match &args[1] {
        Expr::List(_) => args[1].clone(),
        other => Expr::List(vec![other.clone()].into()),
      };
      let variables = crate::evaluator::evaluate_function_call_ast(
        "Variables",
        &[Expr::List(vec![args[0].clone(), divisors.clone()].into())],
      )
      .ok()?;
      // Without variables the first divisor divides it all.
      if let (Expr::List(vars), Expr::List(ds)) = (&variables, &divisors)
        && vars.is_empty()
        && let Some(first) = ds.first()
        && !matches!(first, Expr::Integer(0)) && !matches!(first, Expr::Real(r) if *r == 0.0)
      {
        let eval = |name: &str, a: Vec<Expr>| {
          crate::evaluator::evaluate_function_call_ast(name, &a)
        };
        let quotient = match eval("Divide", vec![args[0].clone(), first.clone()]) {
          Ok(q) => q,
          Err(e) => return Some(Err(e)),
        };
        let product = eval("Times", vec![quotient.clone(), first.clone()]).ok()?;
        let remainder = eval("Subtract", vec![args[0].clone(), product]).ok()?;
        let mut quotients = vec![quotient];
        quotients.extend(ds.iter().skip(1).map(|_| Expr::Integer(0)));
        return Some(Ok(Expr::List(
          vec![Expr::List(quotients.into()), remainder].into(),
        )));
      }
      return Some(crate::functions::polynomial_ast::polynomial_reduce_ast(&[
        args[0].clone(),
        divisors,
        variables,
      ]));
    }
    // (Nothing is said about more symbols after the variables.)
    "PolynomialReduce"
      if args.len() == 4
        && (matches!(&args[3], Expr::Identifier(_))
          || matches!(&args[3], Expr::List(items)
            if items.iter().all(|i| matches!(i, Expr::Identifier(_))))) =>
    {
      return Some(crate::functions::polynomial_ast::polynomial_reduce_ast(
        &args[..3],
      ));
    }
    // A numeric power is a variable nothing depends on: the first
    // divisor divides everything.
    "PolynomialReduce"
      if args.len() == 3
        && let Expr::List(divisors) = &args[1]
        && let Some(first) = divisors.first()
        && crate::functions::symbolic_sums::as_power(&args[2]).is_some()
        && crate::functions::predicate_ast::is_numeric_q(&args[2]) =>
    {
      let quotient = match crate::evaluator::evaluate_function_call_ast(
        "Divide",
        &[args[0].clone(), first.clone()],
      ) {
        Ok(q) => q,
        Err(e) => return Some(Err(e)),
      };
      let mut quotients = vec![quotient];
      quotients.resize(divisors.len(), Expr::Integer(0));
      return Some(Ok(Expr::List(
        vec![Expr::List(quotients.into()), Expr::Integer(0)].into(),
      )));
    }
    "PolynomialReduce" if args.len() == 3 => {
      return Some(crate::functions::polynomial_ast::polynomial_reduce_ast(
        args,
      ));
    }
    "ToNumberField" if (1..=3).contains(&args.len()) => {
      return Some(crate::functions::polynomial_ast::to_number_field_ast(args));
    }
    "AlgebraicNumber" if args.len() == 2 => {
      return Some(crate::functions::polynomial_ast::algebraic_number_ast(args));
    }
    // Numbers have a greatest common divisor whatever the variable is.
    "PolynomialExtendedGCD"
      if let [a, b, variable] = args
        && !matches!(
          variable,
          Expr::Identifier(_) | Expr::Rule { .. } | Expr::RuleDelayed { .. }
        )
        && crate::functions::math_ast::expr_to_rational(a).is_some()
        && crate::functions::math_ast::expr_to_rational(b).is_some() =>
    {
      let x = id_expr("x");
      return Some(crate::functions::polynomial_ast::polynomial_extended_gcd_ast(
        &[a.clone(), b.clone(), x],
      ));
    }
    "PolynomialExtendedGCD" if args.len() >= 2 => {
      return Some(
        crate::functions::polynomial_ast::polynomial_extended_gcd_ast(args),
      );
    }
    // An empty list of options.
    "Expand" | "ExpandAll"
      if matches!(args, [_, Expr::List(options)] if options.is_empty()) =>
    {
      return dispatch_polynomial_functions(name, &args[..1]);
    }
    "Expand" if args.len() == 1 || args.len() == 2 => {
      // A sum with lists in it is put together anew, and reports again what
      // does not fit.
      let _unsettled =
        crate::functions::ode_ast::mentions_list(&args[0])
          .then(crate::UnsettledMessages::new);
      return Some(crate::functions::polynomial_ast::expand_ast(args));
    }
    "Solve"
      if let Some(result) =
        crate::functions::polynomial_ast::solve::solve_without_variables(args)
          .transpose() =>
    {
      return Some(result);
    }
    "Solve"
      if let Some(result) =
        crate::functions::polynomial_ast::reduce::solve_beside_unknown_functions(
          args,
        ) =>
    {
      return Some(result);
    }
    "Solve" if let Some(result) = solve_exact_part_apart(args) => {
      return Some(Ok(result));
    }
    "Solve"
      if let [equation @ Expr::Comparison { .. }, Expr::Identifier(var), Expr::Identifier(d)] = args
        && d == "Reals"
        && let Some(result) =
          crate::functions::polynomial_ast::solve_periodic::solve_real_nonlinear_exponential(equation, var) =>
    {
      return Some(Ok(result));
    }
    "Reduce" | "Solve"
      if args.len() == 3
        && let Some(message) = modulus_message(name, &args[0], &args[2]) =>
    {
      crate::emit_message(&message);
      return Some(Ok(unevaluated(name, args)));
    }
    // A complex number in an inequality of no given domain.
    "Reduce"
      if args.len() == 2
        && let Some(constant) =
          crate::functions::polynomial_ast::nonreal_coefficient(&args[0]) =>
    {
      crate::emit_message(&crate::syntax::format_message_slots(
        "Reduce::nric: The system {} contains a nonreal constant {} inside an \
         inequality. With no domain argument given, all constants appearing \
         in inequalities should be real.",
        &[&args[0], &constant],
      ));
      return Some(Ok(unevaluated(name, args)));
    }
    // (A polynomial equation is solved first; its roots then fail there.)
    "Solve" | "NSolve"
      if (args.len() == 2
        || matches!(args.get(2), Some(Expr::Identifier(d)) if d == "Reals"))
        && let Expr::Identifier(var) = &args[1]
        && let Some(constant) =
          crate::functions::polynomial_ast::nonreal_coefficient(&args[0])
        && let Some(polynomial) =
          crate::functions::polynomial_ast::reduce::has_polynomial_equation(
            &args[0], var,
          )
        && (polynomial || args.len() == 2) =>
    {
      if polynomial || name == "NSolve" {
        return Some(Ok(Expr::List(vec![].into())));
      }
      crate::emit_message(&crate::syntax::format_message_slots(
        &format!(
          "{name}::nric: The system {{}} contains a nonreal constant {{}} \
           inside an inequality. With no domain argument given, all constants \
           appearing in inequalities should be real."
        ),
        &[&args[0], &constant],
      ));
      return Some(Ok(unevaluated(name, args)));
    }
    // Equations between lists hold part by part, and a false one decides.
    "Reduce"
      if args.len() >= 3
        && let Some(system) =
          crate::functions::polynomial_ast::reduce::by_parts(&args[0]) =>
    {
      let mut args = args.to_vec();
      args[0] = system;
      return dispatch_polynomial_functions("Reduce", &args);
    }
    // Over the reals and integers, no constant may be complex.
    "Reduce" | "Solve" | "NSolve" | "FindInstance"
      if args.len() == 3
        && let Expr::Identifier(domain) = &args[2]
        && (domain == "Reals" || domain == "Integers")
        && let Some(constant) =
          crate::functions::polynomial_ast::nonreal_constant(&args[0]) =>
    {
      let system = match &args[0] {
        Expr::List(items) => unevaluated("And", items),
        other => other.clone(),
      };
      crate::emit_message(&crate::syntax::format_message_slots(
        &format!(
          "{}::nddc: The system {{}} contains a nonreal constant {{}}. \
           With the domain {domain} specified, all constants should be real.",
          if name == "Solve" {
            crate::functions::polynomial_ast::solve::solver_head()
          } else {
            name
          }
        ),
        &[&system, &constant],
      ));
      return Some(Ok(unevaluated(name, args)));
    }
    "FindInstance"
      if args.len() == 3
        && let Some(reduced) =
          try_reduce_modulus(&args[0], &args[1], &args[2])
        && let Some(instance) = modular_instance(&reduced, &args[1]) =>
    {
      return Some(Ok(instance));
    }
    // Over the integers, the parts of an equation that go with different
    // irrational numbers hold by themselves: `Sqrt[2] x == y` means
    // `x == 0 && y == 0`.
    "Reduce" | "Solve" | "FindInstance"
      if args.len() >= 3
        && matches!(&args[2], Expr::Identifier(d) if d == "Integers")
        && let Some(parts) =
          crate::functions::polynomial_ast::split_irrational_equations(
            &args[0], &args[1],
          ) =>
    {
      let mut rational = args.to_vec();
      rational[0] = parts;
      return Some(crate::evaluator::evaluate_function_call_ast(
        name, &rational,
      ));
    }
    // Decompose[poly, x, Modulus -> p]: the decomposition over GF(p).
    "Decompose"
      if args.len() == 3
        && let Some(p) =
          crate::functions::linear_algebra_ast::extract_modulus_option_la(
            &args[2],
          ) =>
    {
      if p == 0 {
        return dispatch_polynomial_functions(name, &args[..2]);
      }
      let prime =
        p > 1 && (2..p).take_while(|d| d * d <= p).all(|d| p % d != 0);
      if !prime {
        crate::emit_message(&format!(
          "Decompose::modp: The value of the option Modulus -> {p} should be \
           a prime number or zero."
        ));
        return Some(Ok(unevaluated(name, args)));
      }
      return Some(crate::functions::polynomial_ast::decompose_modulo(
        &args[0], &args[1], p,
      ));
    }
    // Without a variable, in the first of the polynomial.
    "Decompose" if args.len() == 1 => {
      let variables =
        crate::evaluator::evaluate_function_call_ast("Variables", args);
      return Some(match variables {
        Ok(Expr::List(ref vars)) => match vars.first() {
          Some(var) => crate::evaluator::evaluate_function_call_ast(
            name,
            &[args[0].clone(), var.clone()],
          )
          .map(|parts| match parts {
            Expr::List(_) => parts,
            _ => unevaluated(name, args),
          }),
          None => Ok(Expr::List(args.to_vec().into())),
        },
        Ok(_) => Ok(unevaluated(name, args)),
        Err(e) => Err(e),
      });
    }
    "Decompose" if args.len() == 2 => {
      return Some(crate::functions::polynomial_ast::decompose_ast(args));
    }
    // `Trig -> True|False` as the last option of the algebraic
    // transformations. With False (the default) the option is dropped; with
    // True the trigonometric functions are treated as rational functions of
    // Sin and Cos.
    "Factor"
    | "FactorList"
    | "FactorSquareFree"
    | "FactorSquareFreeList"
    | "Together"
    | "Cancel"
      if args.len() >= 2
        && let Some((Expr::Identifier(o), Expr::Identifier(v), false)) =
          crate::functions::expr_form::rule_parts(&args[args.len() - 1])
        && o == "Trig"
        && (v == "True" || v == "False") =>
    {
      let rest = &args[..args.len() - 1];
      if v == "False" {
        return Some(crate::evaluator::evaluate_function_call_ast(name, rest));
      }
      if rest.len() != 1 {
        return Some(Ok(unevaluated(name, args)));
      }
      return Some(trig_rational_transform(name, &rest[0]));
    }
    // A rational number extends nothing.
    "Factor"
      if let [expr, Expr::Rule {
        pattern,
        replacement,
      }] = args
        && matches!(pattern.as_ref(), Expr::Identifier(n) if n == "Extension")
        && let generators = match replacement.as_ref() {
          Expr::List(items) => items.to_vec(),
          one => vec![one.clone()],
        }
        && let left = generators
          .iter()
          .filter(|g| {
            crate::functions::math_ast::expr_to_rational(g).is_none()
          })
          .cloned()
          .collect::<Vec<_>>()
        && left.len() < generators.len() =>
    {
      let mut rest = vec![expr.clone()];
      match left.len() {
        0 => {}
        1 => rest.push(rule_expr(id_expr("Extension"), left[0].clone())),
        _ => rest
          .push(rule_expr(id_expr("Extension"), Expr::List(left.into()))),
      }
      return Some(crate::evaluator::evaluate_function_call_ast(name, &rest));
    }
    // Rational operations over a quadratic field: [expr, Extension -> …].
    "Together"
    | "Cancel"
    | "Factor"
    | "FactorSquareFree"
    | "FactorSquareFreeList"
      if args.len() == 2
        && let Expr::Rule { pattern, .. } = &args[1]
        && matches!(pattern.as_ref(), Expr::Identifier(n) if n == "Extension") =>
    {
      match crate::functions::polynomial_ast::extension_rational_operation(
        name, args,
      ) {
        Ok(Some(e)) => return Some(Ok(e)),
        Ok(None) if name == "Factor" => {
          return Some(crate::functions::polynomial_ast::factor_ast(args));
        }
        Ok(None) => return Some(Ok(unevaluated(name, args))),
        Err(e) => return Some(Err(e)),
      }
    }
    // A coefficient with a denominator that the modulus divides.
    "Together" | "Cancel"
      if let [expr, option] = args
        && let Some(p) =
          crate::functions::linear_algebra_ast::extract_modulus_option_la(
            option,
          )
        && p > 1
        && (2..p).take_while(|d| d * d <= p).all(|d| p % d != 0)
        && let Some(bad) = part_not_valid_modulo(expr, p) =>
    {
      let head = if crate::functions::math_ast::expr_to_rational(&bad).is_some()
      {
        "PolynomialMod"
      } else {
        "Together"
      };
      crate::emit_message(&crate::syntax::format_message_slots(
        &format!("{head}::nmod: {{}} is not valid modulo {p}."),
        &[&bad],
      ));
      return Some(Ok(expr.clone()));
    }
    "Together" | "Cancel"
      if let [e] = args
        && let Some(e) =
          crate::functions::polynomial_ast::together::without_machine_zeros(
            e,
          ) =>
    {
      return Some(crate::evaluator::evaluate_function_call_ast(name, &[e]));
    }
    // The sides of a relation and the values of rules one by one.
    "Together" | "Cancel" | "Apart"
      if !args.is_empty()
        && !args[1..]
          .iter()
          .any(crate::functions::predicate_ast::is_numeric_q)
        && let Some(threaded) =
          crate::functions::polynomial_ast::through_statements(&args[0], &|e| {
            let mut args = args.to_vec();
            args[0] = e.clone();
            crate::evaluator::evaluate_function_call_ast(name, &args)
          }) =>
    {
      return Some(
        threaded.and_then(|e| crate::evaluator::evaluate_expr_to_expr(&e)),
      );
    }
    "Factor" if args.len() == 1 || args.len() == 2 => {
      return Some(
        crate::functions::polynomial_ast::factor_builtin_ast(args)
          .map(|r| with_content_taken_out(name, &args[0], r))
          .and_then(|r| {
            if args.len() == 1 {
              crate::functions::polynomial_ast::with_square_free_radicands(&r)
            } else {
              Ok(r)
            }
          }),
      );
    }
    "FactorSquareFree" if args.len() == 1 => {
      return Some(crate::functions::polynomial_ast::factor_square_free_ast(
        args,
      ));
    }
    // FactorSquareFreeList[poly, Modulus -> p]: the square-free
    // factorization modulo p (see `factor_square_free_list_mod`).
    "FactorSquareFreeList"
      if args.len() == 2
        && matches!(&args[1], Expr::Rule { pattern, replacement }
          if matches!(pattern.as_ref(), Expr::Identifier(o) if o == "Modulus")
            && matches!(replacement.as_ref(), Expr::Integer(p) if *p >= 0)) =>
    {
      let Expr::Rule { replacement, .. } = &args[1] else {
        return None;
      };
      let Expr::Integer(p) = replacement.as_ref() else {
        return None;
      };
      if *p == 0 {
        return Some(
          crate::functions::polynomial_ast::factor_square_free_list_ast(
            &args[..1],
          ),
        );
      }
      return Some(
        factor_square_free_list_mod(&args[0], *p).map(|r| {
          r.unwrap_or_else(|| unevaluated(name, args))
        }),
      );
    }
    "FactorSquareFreeList" if args.len() == 1 => {
      return Some(
        crate::functions::polynomial_ast::factor_square_free_list_ast(args),
      );
    }
    "FactorTermsList" if !args.is_empty() && args.len() <= 2 => {
      // (Evaluated for the order of the factors: `Sqrt[2]*x`.)
      return Some(
        crate::functions::polynomial_ast::factor_terms_list_ast(args)
          .and_then(|r| {
            // (A call that stays must not be evaluated again.)
            if crate::functions::dsolve_tools::mentions_head(&r, name) {
              return Ok(r);
            }
            crate::evaluator::evaluate_expr_to_expr(&r)
          }),
      );
    }
    "FactorTerms" if !args.is_empty() && args.len() <= 2 => {
      return Some(
        crate::functions::polynomial_ast::factor_terms_ast(args)
          .map(|r| with_content_taken_out(name, &args[0], r))
          .and_then(|r| {
            // (A call that stays must not be evaluated again.)
            if crate::functions::dsolve_tools::mentions_head(&r, name) {
              return Ok(r);
            }
            crate::evaluator::evaluate_expr_to_expr(&r)
          }),
      );
    }
    "FactorList" if args.len() == 1 || args.len() == 2 => {
      return Some(crate::functions::polynomial_ast::factor_list_ast(args));
    }
    "IrreduciblePolynomialQ" if args.len() == 1 || args.len() == 2 => {
      return Some(
        crate::functions::polynomial_ast::irreducible_polynomial_q_ast(args),
      );
    }
    "PrimitivePolynomialQ" if args.len() == 2 => {
      return Some(
        crate::functions::polynomial_ast::primitive_polynomial_q_ast(args),
      );
    }
    // A number among the assumptions is no assumption: it is reported and
    // left out (`Simplify[x, 2]` is `x`).
    "Simplify" | "FullSimplify" | "Refine" | "FunctionExpand"
      if args.len() >= 2 && non_assumption(&args[1]).is_some() =>
    {
      let culprit = non_assumption(&args[1]).unwrap();
      crate::emit_message(&crate::syntax::format_message_with_expr(
        &format!("{name}::bass: "),
        culprit,
        " is not a well-formed assumption.",
      ));
      let mut kept = args.to_vec();
      kept[1] = Expr::Identifier("True".to_string());
      return Some(crate::evaluator::evaluate_function_call_ast(name, &kept));
    }
    // An assumption that is no condition on anything, such as `x` or
    // `f[x]`, says that it is True: `Simplify[x + 1, x]` is `1 + True`.
    "Simplify" | "FullSimplify" | "Refine"
      if args.len() >= 2
        && let facts = assumed_facts(&args[1])
        && !crate::functions::assumption_conflicts::holds_opposites(&args[1])
        && facts.iter().any(|f| contains_subexpression(&args[0], f)) =>
    {
      let rules: Vec<Expr> = facts
        .into_iter()
        .map(|fact| Expr::Rule {
          // (As written: `f[a..]` is no pattern here.)
          pattern: Box::new(unevaluated("Verbatim", &[fact])),
          replacement: Box::new(Expr::Identifier("True".to_string())),
        })
        .collect();
      let replaced = match crate::evaluator::evaluate_expr_to_expr(&Expr::FunctionCall {
        name: "ReplaceAll".to_string(),
        args: vec![args[0].clone(), Expr::List(rules.into())].into(),
      }) {
        Ok(e) => e,
        Err(e) => return Some(Err(e)),
      };
      let mut kept = args.to_vec();
      kept[0] = replaced;
      return Some(crate::evaluator::evaluate_function_call_ast(name, &kept));
    }
    // Contradictory assumptions are reported; Refine does nothing then.
    // From them every statement follows.
    "Simplify" | "FullSimplify" | "Refine"
      if !args.is_empty()
        && crate::functions::assumption_conflicts::report_conflicting_assumptions(name, args)
        && (name == "Refine" || holds_statement(&args[0])) =>
    {
      if name == "Refine" {
        return Some(Ok(args[0].clone()));
      }
      let mut kept = args.to_vec();
      kept[0] = with_statements_true(&args[0]);
      if matches!(&kept[0], Expr::Identifier(t) if t == "True") {
        return Some(Ok(kept.remove(0)));
      }
      return Some(crate::quietly(|| {
        crate::evaluator::evaluate_function_call_ast(name, &kept)
      }));
    }
    // The complexity Simplify and FullSimplify minimize.
    "Simplify`SimplifyCount" if args.len() == 1 => {
      return Some(Ok(Expr::Integer(i128::from(
        crate::functions::polynomial_ast::wl_simplify_count(&args[0]),
      ))));
    }
    // (A `Piecewise` without pairs is left alone.)
    "Simplify" | "FullSimplify" | "Refine"
      if args.len() == 2
        && crate::functions::calculus_ast::has_malformed_piecewise(
          &args[0],
        ) =>
    {
      return Some(Ok(args[0].clone()));
    }
    "Simplify" if !args.is_empty() => {
      return Some(reevaluate_simplified(
        args,
        crate::functions::polynomial_ast::simplify_ast,
      ));
    }
    "FullSimplify"
      if args.len() <= 2
        || args.len() == 3
          && matches!(&args[2], Expr::Rule { pattern, .. }
            if matches!(pattern.as_ref(), Expr::Identifier(o) if o == "Assumptions")) =>
    {
      return Some(reevaluate_simplified(
        args,
        crate::functions::polynomial_ast::full_simplify_ast,
      ));
    }
    "Refine"
      if args.len() <= 2
        || args.len() == 3
          && matches!(&args[2], Expr::Rule { pattern, .. }
            if matches!(pattern.as_ref(), Expr::Identifier(o) if o == "Assumptions")) =>
    {
      return Some(crate::functions::polynomial_ast::refine_ast(args));
    }
    "Coefficient" if args.len() >= 2 && args.len() <= 3 => {
      return Some(crate::functions::polynomial_ast::coefficient_ast(args));
    }
    // A list of polynomials: the monomials of each (an invalid order is
    // reported once, for the whole call).
    "MonomialList"
      if (1..=3).contains(&args.len())
        && matches!(&args[0], Expr::List(_))
        && args.get(2).is_none_or(
          crate::functions::polynomial_ast::coefficient::is_monomial_order,
        ) =>
    {
      let Expr::List(items) = &args[0] else {
        unreachable!()
      };
      let mut out = Vec::with_capacity(items.len());
      for item in items {
        let mut call = vec![item.clone()];
        call.extend(args[1..].iter().cloned());
        match crate::evaluator::evaluate_function_call_ast("MonomialList", &call)
        {
          Ok(r) => out.push(r),
          Err(e) => return Some(Err(e)),
        }
      }
      return Some(Ok(Expr::List(out.into())));
    }
    "MonomialList" if args.len() == 2 || args.len() == 3 => {
      return Some(crate::functions::polynomial_ast::monomial_list_ast(args));
    }
    // MonomialList[poly] — auto-detect the variables: equivalent to
    // MonomialList[poly, Variables[poly]].
    "MonomialList" if args.len() == 1 => {
      let vars =
        match crate::functions::math_ast::variables_ast(&[args[0].clone()]) {
          Ok(v) => v,
          Err(e) => return Some(Err(e)),
        };
      // A constant is its own only term.
      if matches!(&vars, Expr::List(v) if v.is_empty())
        && crate::functions::predicate_ast::is_numeric_q(&args[0])
      {
        return Some(Ok(Expr::List(vec![args[0].clone()].into())));
      }
      return Some(crate::functions::polynomial_ast::monomial_list_ast(&[
        args[0].clone(),
        vars,
      ]));
    }
    "CoefficientRules" if (1..=3).contains(&args.len()) => {
      return Some(crate::functions::polynomial_ast::coefficient_rules_ast(
        args,
      ));
    }
    "FromCoefficientRules" if args.len() == 2 => {
      return Some(
        crate::functions::polynomial_ast::from_coefficient_rules_ast(args),
      );
    }
    "CoefficientArrays" if (1..=2).contains(&args.len()) => {
      return Some(crate::functions::polynomial_ast::coefficient_arrays_ast(
        args,
      ));
    }
    "Exponent" if args.len() >= 2 && args.len() <= 3 => {
      return Some(crate::functions::polynomial_ast::exponent_ast(args));
    }
    "RationalExpressionQ" if args.len() == 2 => {
      return Some(crate::functions::polynomial_ast::rational_expression_q_ast(
        args,
      ));
    }
    "PolynomialQ" if !args.is_empty() && args.len() <= 2 => {
      return Some(crate::functions::polynomial_ast::polynomial_q_ast(args));
    }
    // A third argument that is neither a domain nor a symbol holds variables
    // to eliminate: a list quietly, anything else after bdomv.
    "Solve"
      if args.get(2).is_some_and(|d| {
        !matches!(
          d,
          Expr::Identifier(_) | Expr::Rule { .. } | Expr::RuleDelayed { .. }
        ) && !crate::functions::predicate_ast::is_numeric_q(d)
      }) && eliminates_invalid_variable(args) =>
    {
      return Some(Ok(unevaluated("Solve", args)));
    }
    "Solve"
      if args.len() == 3
        && let Some(solutions) =
          crate::functions::polynomial_ast::solve_integer_parameters::solve_with_integer_parameters(args) =>
    {
      return Some(Ok(solutions));
    }
    "NSolve"
      if args.len() == 3
        && crate::functions::math_ast::has_nonreal_numeric_value(&args[2]) =>
    {
      crate::emit_message(&crate::syntax::format_message_with_expr(
        "NSolve::precbd: Requested precision ",
        &args[2],
        " is not a machine-sized real number between $MinPrecision and \
         $MaxPrecision.",
      ));
      return Some(Ok(unevaluated("NSolve", args)));
    }
    "NSolve"
      if let [equations, variables, Expr::Identifier(eliminated)] = args
        && !solve_domain_name(eliminated)
        && !matches!(
          eliminated.as_str(),
          "Automatic" | "MachinePrecision" | "Infinity"
        )
        && let Some(result) =
          nsolve_eliminating(equations, variables, eliminated) =>
    {
      return Some(result);
    }
    "NSolve"
      if args.len() == 3
        && !matches!(
          args[2],
          Expr::Rule { .. } | Expr::RuleDelayed { .. }
        )
        && !matches!(&args[2], Expr::Identifier(domain)
          if matches!(
            domain.as_str(),
            "Reals"
              | "Complexes"
              | "Integers"
              | "Rationals"
              | "Algebraics"
              | "Primes"
              | "Booleans"
              | "Automatic"
              | "MachinePrecision"
              | "Infinity"
          ))
        && !crate::functions::predicate_ast::is_numeric_q(&args[2])
        && !matches!(&args[2], Expr::List(items)
          if items.iter().any(crate::syntax::is_rule_expr))
        && reports_invalid_elimination("NSolve", &args[2], has_domain(args)) =>
    {
      return Some(Ok(unevaluated("NSolve", args)));
    }
    // Without variables, a truth value over a domain has one or no solution.
    "Solve"
      if args.len() == 2
        && matches!(&args[0], Expr::Identifier(t) if t == "True" || t == "False")
        && matches!(&args[1], Expr::Identifier(d) if solve_domain_name(d)) =>
    {
      let solutions = if matches!(&args[0], Expr::Identifier(t) if t == "True")
      {
        vec![Expr::List(vec![].into())]
      } else {
        vec![]
      };
      return Some(Ok(Expr::List(solutions.into())));
    }
    // No variables are all variables.
    "Solve"
      if let [equations, Expr::List(variables)] = args
        && (variables.is_empty()
          || matches!(variables.as_slice(), [Expr::List(none)]
            if none.is_empty())) =>
    {
      if matches!(equations, Expr::Identifier(t) if t == "True")
        || matches!(equations, Expr::List(none) if none.is_empty())
      {
        return Some(Ok(Expr::List(
          vec![Expr::List(vec![].into())].into(),
        )));
      }
      return Some(crate::evaluator::evaluate_function_call_ast(
        name,
        std::slice::from_ref(equations),
      ));
    }
    // Before a domain comes another domain, which says nothing, or a variable
    // to eliminate, which need not occur.
    "Solve"
      if let [equations, variables, Expr::Identifier(other), domain] = args
        && matches!(domain, Expr::Identifier(d) if solve_domain_name(d))
        && (solve_domain_name(other)
          || crate::functions::calculus_ast::is_constant_wrt(
            equations, other,
          )) =>
    {
      return Some(crate::evaluator::evaluate_function_call_ast(
        name,
        &[equations.clone(), variables.clone(), domain.clone()],
      ));
    }
    // Solve[eqns, vars, (dom,) opts…]: `WorkingPrecision -> p` solves
    // exactly and numericizes to p digits; a third argument that is no
    // domain is a variable to eliminate (Solve::bdomv), dropped when the
    // equations do not mention it.
    "Solve"
      if args.len() >= 2
        && (args.iter().skip(2).any(|a| matches!(a, Expr::Rule { pattern, .. }
            if matches!(pattern.as_ref(), Expr::Identifier(n) if n == "WorkingPrecision")))
          || matches!(args.get(2), Some(Expr::Identifier(d))
            if !solve_domain_name(d))
          || args.get(2).is_some_and(crate::functions::predicate_ast::is_numeric_q)) =>
    {
      let no_variable = |e: &Expr| {
        crate::functions::predicate_ast::is_numeric_q(e)
          || crate::functions::calculus_ast::is_infinity(e)
      };
      // A number is no domain and no variable to eliminate either: after
      // bdomv, the first number among the variables is ivar.
      if let Some(d) = args.get(2)
        && no_variable(d)
      {
        let head = crate::functions::polynomial_ast::solve::solver_head();
        crate::emit_message(&crate::syntax::format_message_with_expr(
          &format!("{head}::bdomv: Warning: "),
          d,
          " is not a valid domain specification. Assuming it is a variable to eliminate.",
        ));
        let vars: Vec<&Expr> = match &args[1] {
          Expr::List(items) => items.iter().collect(),
          v => vec![v],
        };
        if let Some(bad) = vars
          .into_iter()
          .chain(std::iter::once(d))
          .find(|v| no_variable(v))
        {
          crate::emit_message(&crate::syntax::format_message_with_expr(
            &format!("{head}::ivar: "),
            bad,
            " is not a valid variable.",
          ));
        }
        return Some(Ok(unevaluated("Solve", args)));
      }
      let mut positional: Vec<Expr> = Vec::new();
      let mut precision: Option<Expr> = None;
      for (i, a) in args.iter().enumerate() {
        match a {
          Expr::Rule {
            pattern,
            replacement,
          } if i >= 2 => {
            if matches!(pattern.as_ref(), Expr::Identifier(n) if n == "WorkingPrecision")
            {
              precision = Some(replacement.as_ref().clone());
            } else {
              positional.push(a.clone());
            }
          }
          _ => positional.push(a.clone()),
        }
      }
      let mut left_out = false;
      if let Some(d) = positional.get(2).and_then(|e| match e {
        Expr::Identifier(d) => Some(d.clone()),
        _ => None,
      }) && !solve_domain_name(&d)
      {
        crate::emit_message(&format!(
          "{}::bdomv: Warning: {d} is not a valid domain specification. Assuming it is a variable to eliminate.",
          crate::functions::polynomial_ast::solve::solver_head()
        ));
        let wanted = match &positional[1] {
          Expr::List(items) => items.to_vec(),
          one => vec![one.clone()],
        };
        if wanted
          .iter()
          .any(|v| matches!(v, Expr::Identifier(v) if *v == d))
        {
          crate::emit_message(&crate::syntax::format_message_slots(
            &format!(
              "{}::disj: Variable lists {{}} and {{}} should be disjoint.",
              crate::functions::polynomial_ast::solve::solver_head()
            ),
            &[
              &Expr::List(wanted.into()),
              &Expr::List(vec![Expr::Identifier(d)].into()),
            ],
          ));
          return Some(Ok(unevaluated("Solve", args)));
        }
        if crate::syntax::expr_to_string(&positional[0])
          .split(|c: char| !(c.is_alphanumeric() || c == '$' || c == '`'))
          .any(|tok| tok == d)
        {
          positional[2] = Expr::List(vec![Expr::Identifier(d)].into());
        } else {
          // (The call is left with it when a variable is none.)
          let numbers = match &args[1] {
            Expr::List(items) => items
              .iter()
              .any(crate::functions::predicate_ast::is_numeric_q),
            v => crate::functions::predicate_ast::is_numeric_q(v),
          };
          left_out = matches!(args[1], Expr::BinaryOp { .. })
            || numbers
            || matches!(&args[1], Expr::FunctionCall { name, .. }
              if name == "Plus");
          positional.remove(2);
        }
      }
      // The remaining arguments (other options included) go through
      // Solve as usual.
      let solved = match crate::evaluator::evaluate_function_call_ast(
        "Solve",
        &positional,
      ) {
        Ok(s) => s,
        Err(e) => return Some(Err(e)),
      };
      // With all variables eliminated nothing is left to solve for.
      if let (Expr::FunctionCall { name, args: left }, Some(Expr::Identifier(d))) =
        (&solved, args.get(2))
        && name == "Solve"
        && !solve_domain_name(d)
        && matches!(left.first(), Some(Expr::Identifier(t)) if t == "True")
      {
        // (An equation of a higher degree in it leaves several conditions.)
        if let Some(equation) = crate::functions::polynomial_ast::sparse_roots::equation_difference(&args[0])
          && crate::functions::polynomial_ast::is_polynomial(&equation, d)
          && crate::functions::polynomial_ast::exponent::max_power_int(&equation, d)
            .is_some_and(|degree| degree > 1)
        {
          crate::emit_message(
            "Solve::fulldim: The solution set contains a full-dimensional \
             component; use Reduce for complete solution information.",
          );
        }
        let no_solution: Vec<Expr> = Vec::new();
        return Some(Ok(Expr::List(
          vec![Expr::List(no_solution.into())].into(),
        )));
      }
      // A Solve that stays unevaluated is returned as it was called,
      // `WorkingPrecision` option included.
      if (precision.is_some() || left_out)
        && matches!(&solved, Expr::FunctionCall { name, .. } if name == "Solve")
      {
        return Some(Ok(unevaluated("Solve", args)));
      }
      return Some(match precision {
        Some(p) => {
          crate::evaluator::evaluate_function_call_ast("N", &[solved, p])
        }
        None => Ok(solved),
      });
    }
    // The integer roots of a polynomial of high degree with few terms are
    // found among the divisors of its last coefficient.
    "Solve" | "Reduce"
      if let [
        Expr::Comparison {
          operands,
          operators,
        },
        variable,
        Expr::Identifier(domain),
      ] = args
        && domain == "Integers"
        && operators[..] == [ComparisonOp::Equal]
        && let Some(x @ Expr::Identifier(v)) = match variable {
          Expr::List(vars) if vars.len() == 1 => vars.first(),
          Expr::List(_) => None,
          other => Some(other),
        }
        && let Some(roots) =
          sparse_integer_roots(&operands[0], &operands[1], v) =>
    {
      if name == "Solve" {
        return Some(Ok(Expr::List(
          roots
            .into_iter()
            .map(|root| Expr::List(vec![rule_expr(x.clone(), root)].into()))
            .collect(),
        )));
      }
      let equations: Vec<Expr> = roots
        .into_iter()
        .map(|root| call("Equal", vec![x.clone(), root]))
        .collect();
      return Some(crate::evaluator::evaluate_function_call_ast(
        "Or", &equations,
      ));
    }
    "Solve" if !args.is_empty() && args.len() <= 4 => {
      // A system with something other than an equation, inequality or
      // logical combination of them is naqs.
      // (After the variables are checked.)
      let numeric_variable = args.get(1).is_some_and(|vars| match vars {
        Expr::List(items) => {
          items.iter().any(crate::functions::predicate_ast::is_numeric_q)
        }
        v => crate::functions::predicate_ast::is_numeric_q(v),
      });
      if !numeric_variable && !is_logical_system(&args[0]) {
        let shown = match &args[0] {
          Expr::List(items) if items.len() == 1 => items[0].clone(),
          Expr::List(items) => Expr::FunctionCall {
            name: "And".into(),
            args: items
              .iter()
              .filter(|e| !matches!(e, Expr::Identifier(s) if s == "True"))
              .cloned()
              .collect::<Vec<_>>()
              .into(),
          },
          other => other.clone(),
        };
        // The third argument is to be eliminated.
        let shown = match args.get(2) {
          Some(eliminated @ Expr::List(items)) if !items.is_empty() => {
            call("Exists", vec![eliminated.clone(), shown])
          }
          _ => shown,
        };
        crate::emit_message(&crate::syntax::format_message_with_expr(
          &format!(
            "{}::naqs: ",
            crate::functions::polynomial_ast::solve::solver_head()
          ),
          &shown,
          " is not a quantified system of equations and inequalities.",
        ));
        return Some(Ok(unevaluated(name, args)));
      }
      let before = crate::snapshot_warnings().messages.len();
      // 1-arg Solve[eqns] auto-detects the variables.
      let as_roots =
        crate::functions::polynomial_ast::solve::wants_root_objects(args);
      if let Some(solutions) =
        crate::functions::polynomial_ast::solve::solve_equal_powers(args)
      {
        return Some(Ok(solutions));
      }
      // (Not for the equations other solvers build up.)
      if let [equation @ Expr::Comparison { .. }, Expr::Identifier(var)] = args
        && let Some(families) =
          crate::functions::polynomial_ast::solve_periodic::solve_nonlinear_exponential(equation, var)
      {
        return Some(Ok(families));
      }
      let solved = match crate::functions::polynomial_ast::solve::solve_inexact_parametric_polynomial(args) {
        Ok(Some(solved)) => Ok(solved),
        Ok(None) => match crate::functions::polynomial_ast::solve::solve_inexact_rational(args) {
          Ok(Some(solved)) => Ok(solved),
          Ok(None) => crate::functions::polynomial_ast::solve_ast(args),
          Err(e) => Err(e),
        },
        Err(e) => Err(e),
      };
      return Some(solved.map(|s| {
        if as_roots {
          crate::functions::polynomial_ast::solve::real_solutions_with_roots(s)
        } else {
          s
        }
      }).map(
        |solved| {
          let solved = crate::functions::polynomial_ast::inverse_ranges::restrict_to_inverse_range(
            args, solved,
          );
          let solved =
            crate::functions::polynomial_ast::solve::without_cancellation(
              args, solved,
            );
          report_if_unsolvable(args, &solved, before);
          crate::functions::polynomial_ast::solve::with_content_in_front(
            args, solved,
          )
        },
      ));
    }
    "SolveValues" if args.len() == 2 || args.len() == 3 => {
      return Some(crate::functions::polynomial_ast::solve_values_ast(args).map(
        |solved| {
          if let [equation, Expr::Identifier(var)] = args
            && let Expr::List(values) = &solved
            && let [first, second] = &values[..]
            && let Some(roots) =
              crate::functions::polynomial_ast::solve::stable_quadratic_roots(
                equation, var, first, second,
              )
          {
            return Expr::List(roots.to_vec().into());
          }
          crate::functions::polynomial_ast::solve::with_content_in_front(
            args, solved,
          )
        },
      ));
    }
    // A precision below zero is replaced by zero, with which no solution
    // over the complex numbers has a correct digit.
    "NSolve"
      if args.len() <= 4
        && let [front @ .., precision] = args
        && crate::functions::math_ast::try_eval_to_f64(precision).is_some_and(
          |p| p < 0.0 || (p == 0.0 && args.len() > 1),
        ) =>
    {
      if crate::functions::math_ast::try_eval_to_f64(precision)
        .is_some_and(|p| p < 0.0)
      {
        crate::emit_message(&crate::syntax::format_message_slots(
          "NSolve::precsm: Requested precision {} is smaller than \
           $MinPrecision. Using $MinPrecision instead.",
          &[precision],
        ));
      }
      if let [_, _, Expr::Identifier(domain)] = front
        && domain == "Reals"
      {
        return Some(crate::functions::polynomial_ast::nsolve_ast(front));
      }
      return Some(Ok(Expr::List(vec![].into())));
    }
    // NSolve at a working precision: `WorkingPrecision -> p`, or a number
    // as the last positional argument (`NSolve[eqns, vars, p]`,
    // `NSolve[eqns, vars, dom, p]`, `NSolve[eqns, p]`).
    "NSolve"
      if args.len() >= 2
        && let Some((positional, p)) = nsolve_working_precision(args) =>
    {
      return Some(nsolve_at_precision(&positional, p));
    }
    "NSolve" if !args.is_empty() && args.len() <= 3 => {
      // 1-arg NSolve[eqns] auto-detects the variables, as Solve does.
      let before = crate::snapshot_warnings().messages.len();
      return Some(crate::functions::polynomial_ast::nsolve_ast(args).inspect(
        |solved| report_if_unsolvable(args, solved, before),
      ));
    }
    // A number is no variable, and leaves none.
    "NSolveValues"
      if args.len() >= 2
        && crate::functions::predicate_ast::is_numeric_q(&args[1]) =>
    {
      crate::emit_message(
        "NSolveValues::novars: No variables specified in NSolveValues.",
      );
      return Some(Ok(unevaluated(name, args)));
    }
    "NSolveValues"
      if args.len() == 2
        || args.len() == 3
        || (args.len() == 4
          && matches!(&args[3], Expr::Integer(_) | Expr::Real(_))
          && matches!(&args[2], Expr::Identifier(_))) =>
    {
      return Some(crate::functions::polynomial_ast::nsolve_values_ast(args));
    }
    "SolveAlways" if args.len() == 2 => {
      return Some(crate::functions::polynomial_ast::solve_always_ast(args));
    }
    "Roots" if args.len() >= 2 => {
      return Some(crate::functions::polynomial_ast::roots_ast(args));
    }
    "NRoots" if matches!(args.len(), 2 | 3) => {
      return Some(crate::functions::polynomial_ast::nroots_ast(args));
    }
    // `Root[Function[x, f], k]` is `Root[f /. x -> #1 &, k]`.
    "Root"
      if (1..=3).contains(&args.len())
        && let Expr::NamedFunction {
          params,
          body,
          bracketed,
        } = &args[0]
        && params.len() == 1 =>
    {
      let shown = if *bracketed {
        Expr::List(vec![id_expr(&params[0])].into())
      } else {
        id_expr(&params[0])
      };
      let mut new_args = args.to_vec();
      new_args[0] = Expr::Function {
        body: Box::new(crate::syntax::substitute_variable(
          body,
          &params[0],
          &Expr::Slot(1),
        )),
      };
      // What names no root stays the way it was written.
      let messages = crate::epoch::side_effect_count();
      let root = crate::functions::polynomial_ast::solve::with_root_variable(
        shown,
        || crate::functions::polynomial_ast::root_ast(&new_args),
      );
      if messages != crate::epoch::side_effect_count()
        && matches!(&root, Ok(Expr::FunctionCall { name, args })
          if name == "Root"
            && crate::evaluator::expr_equal(&args[0], &new_args[0]))
      {
        return Some(Ok(unevaluated("Root", args)));
      }
      return Some(root);
    }
    // The third argument only tells how to evaluate the root.
    "Root"
      if args.len() == 3
        && matches!(args[0], Expr::Function { .. })
        && !matches!(args[2], Expr::Integer(0 | 1)) =>
    {
      return Some(crate::functions::polynomial_ast::root_ast(&args[..2]));
    }
    "Root" if (1..=3).contains(&args.len()) => {
      return Some(crate::functions::polynomial_ast::root_ast(args));
    }
    // An `AlgebraicNumber` is the number it stands for, c0 + c1 θ + ….
    "RootReduce" | "ToRadicals"
      if !args.is_empty()
        && let Some(expanded) =
          crate::functions::polynomial_ast::expand_algebraic_numbers(
            &args[0],
          ) =>
    {
      let mut new_args = args.to_vec();
      new_args[0] = expanded;
      if name == "ToRadicals" {
        return Some(Ok(new_args.remove(0)));
      }
      return Some(crate::evaluator::evaluate_function_call_ast(
        name, &new_args,
      ));
    }
    // The method only chooses how the reduction is found.
    "RootReduce"
      if args.len() > 1
        && args[1..].iter().all(|a| {
          matches!(a, Expr::Rule { pattern, .. }
            if matches!(pattern.as_ref(), Expr::Identifier(n) if n == "Method"))
        }) =>
    {
      return Some(crate::evaluator::evaluate_function_call_ast(
        "RootReduce",
        &args[..1],
      ));
    }
    "RootReduce" if args.len() == 1 => {
      return Some(crate::functions::polynomial_ast::root_reduce_ast(args));
    }
    "NumberFieldSignature" if (1..=3).contains(&args.len()) => {
      return Some(
        crate::functions::polynomial_ast::number_field_signature_ast(args),
      );
    }
    "AlgebraicUnitQ" if args.len() == 1 => {
      return Some(crate::functions::polynomial_ast::algebraic_unit_q_ast(
        args,
      ));
    }
    "AlgebraicNumberNorm" | "AlgebraicNumberTrace"
      if args.len() == 2
        && let Expr::Rule {
          pattern,
          replacement,
        } = &args[1]
        && matches!(pattern.as_ref(), Expr::Identifier(n) if n == "Extension")
        && !matches!(replacement.as_ref(), Expr::List(_))
        && !matches!(replacement.as_ref(), Expr::Identifier(field)
          if field == "Automatic" || field == "None") =>
    {
      return Some(
        crate::functions::polynomial_ast::algebraic_number_trace_norm_in_field(
          name,
          args,
          replacement,
        ),
      );
    }
    "AlgebraicNumberNorm" if args.len() == 1 => {
      return Some(
        crate::functions::polynomial_ast::algebraic_number_norm_ast(args),
      );
    }
    "AlgebraicNumberTrace" if args.len() == 1 => {
      return Some(
        crate::functions::polynomial_ast::algebraic_number_trace_ast(args),
      );
    }
    "AlgebraicNumberDenominator" if args.len() == 1 => {
      return Some(
        crate::functions::polynomial_ast::algebraic_number_denominator_ast(
          args,
        ),
      );
    }
    "RootSum" if args.len() == 2 => {
      return Some(crate::functions::polynomial_ast::root_sum_ast(args));
    }
    "FunctionExpand"
      if args.len() == 2
        && crate::functions::assumption_conflicts::report_conflicting_assumptions(name, args) =>
    {
      return Some(crate::evaluator::evaluate_function_call_ast(name, &args[..1]));
    }
    "FunctionExpand" if args.len() == 1 || args.len() == 2 => {
      return Some(crate::functions::polynomial_ast::function_expand_ast(args));
    }
    "ToRadicals"
      if !args.is_empty()
        && args[1..].iter().all(|o| {
          matches!(o, Expr::Rule { pattern, .. }
            if matches!(pattern.as_ref(), Expr::Identifier(n)
              if n == "Cubics" || n == "Quartics"))
        }) =>
    {
      return Some(crate::functions::polynomial_ast::to_radicals_ast(args));
    }
    "ToRules" if args.len() == 1 => {
      return Some(crate::functions::polynomial_ast::to_rules_ast(args));
    }
    "Eliminate" if args.len() == 2 => {
      return Some(crate::functions::polynomial_ast::eliminate_ast(args));
    }
    "Resultant" if (3..=5).contains(&args.len()) => {
      return Some(crate::functions::polynomial_ast::resultant_ast(args));
    }
    "Discriminant" if args.len() == 2 || args.len() == 3 => {
      return Some(crate::functions::polynomial_ast::discriminant_ast(args));
    }
    "Cyclotomic" if args.len() == 2 => {
      return Some(crate::functions::polynomial_ast::cyclotomic_ast(args));
    }
    "Reduce"
      if let Some(ranges) =
        crate::functions::polynomial_ast::reduce::integers_within_bounds(
          args,
        ) =>
    {
      return Some(Ok(ranges));
    }
    // `Backsubstitution -> True` substitutes each solved variable into the
    // equations of the ones after it; `False` is the default form.
    "Reduce"
      if args.len() >= 2
        && args[1..].iter().any(|a| {
          matches!(a, Expr::Rule { pattern, .. }
            if matches!(pattern.as_ref(), Expr::Identifier(n) if n == "Backsubstitution"))
        }) =>
    {
      let mut backsubstitute = false;
      let rest: Vec<Expr> = args
        .iter()
        .filter(|a| match a {
          Expr::Rule {
            pattern,
            replacement,
          } if matches!(pattern.as_ref(), Expr::Identifier(n) if n == "Backsubstitution") =>
          {
            backsubstitute =
              matches!(replacement.as_ref(), Expr::Identifier(b) if b == "True");
            false
          }
          _ => true,
        })
        .cloned()
        .collect();
      let reduced = crate::evaluator::evaluate_function_call_ast("Reduce", &rest);
      return Some(match reduced {
        Ok(r) if backsubstitute => {
          crate::functions::polynomial_ast::backsubstitute(&r)
        }
        other => other,
      });
    }
    "Reduce"
      if let Some(reduced) =
        crate::functions::polynomial_ast::reduce_beside_parameters(args) =>
    {
      return Some(reduced);
    }
    // A condition on a single other symbol is reduced for that one.
    "Reduce"
      if args.len() == 3
        && matches!(&args[2], Expr::Identifier(d) if d == "Reals")
        && matches!(&args[0], Expr::Comparison { .. }
          | Expr::FunctionCall { .. } | Expr::BinaryOp { .. })
        && let Expr::Identifier(var) = &args[1]
        && let Some(only) = {
          let mut names = std::collections::BTreeSet::new();
          crate::functions::assumed_sign::parameters(&args[0], &mut names);
          (names.len() == 1 && !names.contains(var))
            .then(|| names.into_iter().next())
            .flatten()
        } =>
    {
      return Some(crate::evaluator::evaluate_function_call_ast(
        "Reduce",
        &[args[0].clone(), Expr::Identifier(only), args[2].clone()],
      ));
    }
    // Of several domains the last one counts.
    "Reduce"
      if args.len() == 4
        && args[2..].iter().all(|d| {
          matches!(d, Expr::Identifier(d) if matches!(
            d.as_str(),
            "Reals" | "Integers" | "Rationals" | "Complexes" | "Primes"
          ))
        }) =>
    {
      return Some(crate::evaluator::evaluate_function_call_ast(
        "Reduce",
        &[args[0].clone(), args[1].clone(), args[3].clone()],
      ));
    }
    // Without variables to solve for an absolute value stays.
    "Reduce"
      if (args.len() == 1
        || args.len() == 2
          && matches!(&args[1], Expr::Identifier(d) if solve_domain_name(d)))
        && matches!(&args[0], Expr::Comparison { operands, operators }
          if operators.len() == 1
            && !matches!(operators[0], crate::syntax::ComparisonOp::Equal)
            && matches!(&operands[0], Expr::FunctionCall { name, args }
              if name == "Abs" && matches!(&args[..], [Expr::Identifier(_)]))
            && crate::functions::predicate_ast::is_numeric_q(&operands[1])) =>
    {
      return Some(Ok(args[0].clone()));
    }
    // Alternatives about different variables are reduced one by one.
    "Reduce"
      if args.len() <= 2
        && let Some(reduced) = reduce_separate_alternatives(args) =>
    {
      return Some(reduced);
    }
    // A quantified statement without free variables is true or false.
    "Reduce"
      if matches!(args, [Expr::FunctionCall { name: q, .. }, ..]
        if q == "Exists" || q == "ForAll")
        && args.len() <= 3
        && let Some(value) = {
          let mut statement = vec![args[0].clone()];
          statement.extend(args.get(2).cloned());
          crate::quietly(|| {
            crate::evaluator::evaluate_function_call_ast("Resolve", &statement)
          })
          .ok()
          .filter(|v| {
            matches!(v, Expr::Identifier(t) if t == "True" || t == "False")
          })
        } =>
    {
      return Some(Ok(value));
    }
    "Reduce" if args.len() == 3 => {
      // Reduce[expr, vars, Modulus -> n]: brute-force enumerate
      // solutions in Z/nZ. Falls through to the generic reduce_ast
      // when the third arg isn't a Modulus rule.
      if let Some(result) = try_reduce_modulus(&args[0], &args[1], &args[2]) {
        return Some(Ok(result));
      }
      return Some(
        crate::functions::polynomial_ast::reduce_ast(args)
          .map(|reduced| radical_borders_as_roots(args, reduced)),
      );
    }
    // `Reduce[expr]` names no variables and eliminates all of them.
    "Reduce" if args.len() == 1 || args.len() == 2 => {
      return Some(crate::functions::polynomial_ast::reduce_ast(args).map(
        |reduced| {
          radical_borders_as_roots(
            args,
            crate::functions::polynomial_ast::solve::disjunction_without_cancellation(
              args, reduced,
            ),
          )
        },
      ));
    }
    "CylindricalDecomposition" if args.len() == 2 => {
      return Some(
        crate::functions::polynomial_ast::cylindrical_decomposition_ast(args),
      );
    }
    "FindInstance" if args.len() >= 2 && args.len() <= 4 => {
      return Some(crate::functions::polynomial_ast::find_instance_ast(args));
    }
    "FindRoot" | "FindMinimum" | "FindMaximum" | "FindMinValue"
    | "FindMaxValue" | "FindArgMin" | "FindArgMax"
      if args.len() >= 2
        && let Some(rejected) = reject_search_spec(name, args).or_else(|| {
          (matches!(name, "FindMinimum" | "FindMaximum")
            && holds_foreign_constraint(args))
          .then(|| unevaluated(name, args))
        }) =>
    {
      return Some(Ok(rejected));
    }
    "FindMinimum" | "FindMaximum" | "FindMinValue" | "FindMaxValue"
    | "FindArgMin" | "FindArgMax" | "NMinimize" | "NMaximize"
    | "NMinValue" | "NMaxValue" | "NArgMin" | "NArgMax"
      if args.len() >= 3
        && crate::functions::polynomial_ast::parse_max_iterations(
          name,
          &args[2..],
        )
        .is_err() =>
    {
      return Some(Ok(unevaluated(name, args)));
    }
    // (Only reports a gradient that vanishes at the start; never matches.)
    "FindMinimum" | "FindMaximum" | "FindMinValue" | "FindMaxValue"
    | "FindArgMin" | "FindArgMax"
      if args.len() >= 2
        && normalize_bare_minimizer_specs(args).is_none()
        && {
          warn_zero_start_gradient(name, args);
          false
        } =>
    {
      unreachable!()
    }
    "FindRoot" | "FindMinimum" | "FindMinValue" | "FindArgMin"
      if args.len() >= 2
        && let Some(result) = find_without_variables(name, args) =>
    {
      return Some(result);
    }
    "FindRoot" if args.len() >= 2 => {
      // Catch "cannot evaluate numerically" errors and return unevaluated
      // with a FindRoot::nlnum warning (matches wolframscript).
      match crate::functions::polynomial_ast::find_root_ast(args) {
        Err(InterpreterError::EvaluationError(msg))
          if msg.contains("cannot evaluate expression numerically") =>
        {
          if let Some(Ok(result)) =
            crate::functions::polynomial_ast::find_root_complex_retry(args)
          {
            return Some(Ok(result));
          }
          crate::functions::polynomial_ast::emit_find_root_nlnum(args);
          return Some(Ok(unevaluated("FindRoot", args)));
        }
        other => return Some(other),
      }
    }
    // A bare variable, or one alone in a list, starts at 1: in a list of
    // separate specifications (`FindMinimum[f, x, {y, 2}]`) and as the only
    // one (`FindArgMin[f, {x}]`).
    "FindMinimum" | "FindMaximum" | "FindMinValue" | "FindMaxValue"
    | "FindArgMin" | "FindArgMax"
      if args.len() >= 2
        && let Some(normalized) = normalize_bare_minimizer_specs(args) =>
    {
      return Some(crate::evaluator::evaluate_function_call_ast(
        name,
        &normalized,
      ));
    }
    "FindMinimum" if args.len() >= 2 => {
      return Some(crate::functions::polynomial_ast::find_minimum_ast(
        args, false,
      ));
    }
    "FindMaximum" if args.len() >= 2 => {
      return Some(crate::functions::polynomial_ast::find_minimum_ast(
        args, true,
      ));
    }
    "FindMinValue" if args.len() >= 2 => {
      return Some(crate::functions::polynomial_ast::find_min_value_ast(
        args, false,
      ));
    }
    "FindMaxValue" if args.len() >= 2 => {
      return Some(crate::functions::polynomial_ast::find_min_value_ast(
        args, true,
      ));
    }
    // FindArgMin / FindArgMax: the position FindMinimum / FindMaximum finds,
    // as the list of the variables' values.
    "FindArgMin" | "FindArgMax" if args.len() >= 2 => {
      let head = if name == "FindArgMax" {
        "FindArgMax"
      } else {
        "FindArgMin"
      };
      let found = match crate::functions::polynomial_ast::find_minimum_as(
        head,
        args,
        name == "FindArgMax",
      ) {
        Ok(v) => v,
        Err(e) => return Some(Err(e)),
      };
      if let Expr::List(parts) = &found
        && let [_, Expr::List(rules)] = parts.as_slice()
      {
        let values: Option<Vec<Expr>> = rules
          .iter()
          .map(|r| match r {
            Expr::Rule { replacement, .. } => {
              Some(replacement.as_ref().clone())
            }
            _ => None,
          })
          .collect();
        if let Some(values) = values {
          return Some(Ok(Expr::List(values.into())));
        }
      }
      return Some(Ok(unevaluated(name, args)));
    }
    "LinearOptimization" if (2..=4).contains(&args.len()) => {
      return Some(crate::functions::polynomial_ast::linear_optimization_ast(
        args,
      ));
    }
    "DualLinearProgramming" if args.len() >= 3 => {
      return Some(
        crate::functions::polynomial_ast::dual_linear_programming_ast(args),
      );
    }
    "LinearProgramming" if (3..=5).contains(&args.len()) => {
      return Some(crate::functions::polynomial_ast::linear_programming_ast(
        args,
      ));
    }
    "Minimize" if args.len() == 2 || args.len() == 3 => {
      return Some(minimize_or_numeric_fallback(args, false));
    }
    "Maximize" if args.len() == 2 || args.len() == 3 => {
      return Some(minimize_or_numeric_fallback(args, true));
    }
    // MinValue[f, x] / MaxValue[f, x] — the extremum value from the exact
    // optimizer's `{value, rules}` result. Unlike Maximize/Minimize these
    // emit no messages in Wolfram (e.g. no natt for unbounded objectives),
    // so the optimizer runs quietly with the message buffers restored.
    "MinValue" | "MaxValue" if args.len() == 2 || args.len() == 3 => {
      let maximize = name == "MaxValue";
      // Of the optimizer's messages only a bad variable and contradictory
      // constraints are reported (`MaxValue::ivar`, `MaxValue::infeas`).
      let renamed = optimizer_messages_as(name, |m| {
        m.contains("::ivar:") || m.contains("::infeas:")
      });
      let optimized = renamed
        .run(|| crate::functions::polynomial_ast::minimize_ast(args, maximize));
      match optimized {
        Ok(Expr::List(ref result)) if result.len() == 2 => {
          return Some(Ok(result[0].clone()));
        }
        _ => {} // optimizer failed or stayed symbolic; fall through
      }
      // Single sinusoid c0 + c1*Sin/Cos[...]: the extremum value is
      // c0 ± |c1| regardless of the inner argument. (Only the value —
      // Minimize/Maximize stay unevaluated for trig objectives since
      // wolframscript's reported locations are solver artifacts like
      // (-97*Pi)/2.)
      if let Expr::Identifier(var) = &args[1]
        && let Some(value) = sinusoid_extremum(&args[0], var, maximize)
      {
        return Some(Ok(value));
      }
    }
    // ArgMax[f, x] / ArgMin[f, x] — exact (symbolic) optimizing argument(s).
    // Delegates to the same exact optimizer as Maximize/Minimize and then
    // extracts the argument value(s) from the returned `{value, {x -> a, ...}}`
    // structure. A single variable yields a bare scalar; multiple variables
    // yield a list `{a1, a2, ...}`.
    "ArgMax" | "ArgMin" if args.len() == 2 || args.len() == 3 => {
      let maximize = name == "ArgMax";
      // The optimizer's messages are the call's own (`ArgMax::natt`).
      let renamed = optimizer_messages_as(name, |_| true);
      // Determine how many variables were requested, so we know whether to
      // return a scalar (single variable) or a list (multiple variables).
      let single_var = matches!(&args[1], Expr::Identifier(_));
      let optimized = renamed
        .run(|| crate::functions::polynomial_ast::minimize_ast(args, maximize));
      match optimized {
        Ok(Expr::List(ref result)) if result.len() == 2 => {
          if let Expr::List(rules) = &result[1] {
            let arg_vals: Vec<Expr> = rules
              .iter()
              .filter_map(|r| match r {
                Expr::Rule { replacement, .. } => {
                  Some(replacement.as_ref().clone())
                }
                Expr::FunctionCall { name, args }
                  if name == "Rule" && args.len() == 2 =>
                {
                  Some(args[1].clone())
                }
                _ => None,
              })
              .collect();
            if arg_vals.len() == rules.len() && !arg_vals.is_empty() {
              if single_var && arg_vals.len() == 1 {
                return Some(Ok(arg_vals.into_iter().next().unwrap()));
              }
              return Some(Ok(Expr::List(arg_vals.into())));
            }
          }
          // Optimizer did not produce extractable rules; stay symbolic.
        }
        _ => {}
      }
    }
    "NMinimize" | "NMaximize" | "NMinValue" | "NMaxValue" | "NArgMin"
    | "NArgMax"
      if matches!(args.get(1), Some(Expr::List(vars))
        if vars.iter().enumerate().any(|(i, v)| {
          matches!(v, Expr::Identifier(_))
            && vars[..i].iter().any(|w| crate::evaluator::expr_equal(v, w))
        })) =>
    {
      return Some(Ok(unevaluated(name, args)));
    }
    "NMinimize" if args.len() >= 2 => {
      return Some(crate::functions::polynomial_ast::nminimize_ast(
        args, false,
      ));
    }
    "NMaximize" if args.len() >= 2 => {
      return Some(crate::functions::polynomial_ast::nminimize_ast(args, true));
    }
    // A number or string where a variable belongs is reported first.
    "NMaxValue" | "NMinValue" | "NArgMax" | "NArgMin"
      if args.len() == 2
        && let Some(bad) =
          crate::functions::polynomial_ast::solve::numeric_minimize_first_invalid_var(
            &args[1],
          ) =>
    {
      crate::functions::calculus_ast::emit_invalid_variable(name, bad);
      return Some(Ok(unevaluated(name, args)));
    }
    // The optimum value or position of the NMinimize / NMaximize problem.
    "NMaxValue" | "NMinValue" | "NArgMax" | "NArgMin" if args.len() >= 2 => {
      return Some(numeric_optimum_part(name, args));
    }
    "Tuples" if args.len() == 1 || args.len() == 2 => {
      return Some(crate::functions::list_helpers_ast::tuples_ast(args));
    }
    "ExpandAll" if args.len() == 1 || args.len() == 2 => {
      return Some(crate::functions::polynomial_ast::expand_all_ast(args));
    }
    // ExpandNumerator / ExpandDenominator / Cancel with Modulus -> p (and,
    // for the two Expand… functions, Trig -> True): handled term by term,
    // with the options passed on to Expand (or Together for Cancel).
    "ExpandNumerator" | "ExpandDenominator" | "Cancel"
      if args.len() >= 2
        && args[1..].iter().all(|o| {
          matches!(
            crate::functions::expr_form::rule_parts(o),
            Some((Expr::Identifier(n), _, false))
              if n == "Modulus" || (n == "Trig" && name != "Cancel")
          )
        }) =>
    {
      return Some(rational_parts_with_options(name, &args[0], &args[1..]));
    }
    // ExpandNumerator[expr, patt] / ExpandDenominator[expr, patt] expand
    // only the terms of a sum that contain `patt`.
    "ExpandNumerator" | "ExpandDenominator" if args.len() == 2 => {
      let expand_term = |t: &Expr| -> Result<Expr, InterpreterError> {
        let free = crate::evaluator::evaluate_expr_to_expr(&Expr::FunctionCall {
          name: "FreeQ".to_string(),
          args: vec![t.clone(), args[1].clone()].into(),
        })?;
        if matches!(&free, Expr::Identifier(b) if b == "True") {
          return Ok(t.clone());
        }
        // The part is expanded as Expand[part, patt] does.
        let (above, below) =
          crate::functions::polynomial_ast::together::extract_num_den(t);
        let expand = |part: Expr| {
          crate::evaluator::evaluate_function_call_ast(
            "Expand",
            &[part, args[1].clone()],
          )
        };
        let (above, below) = if name == "ExpandNumerator" {
          (expand(above)?, below)
        } else {
          (above, expand(below)?)
        };
        crate::evaluator::evaluate_expr_to_expr(&div2(above, below))
      };
      let result = match &args[0] {
        Expr::FunctionCall { name: plus, args: terms } if plus == "Plus" => {
          terms
            .iter()
            .map(expand_term)
            .collect::<Result<Vec<_>, _>>()
            .and_then(|terms| {
              crate::evaluator::evaluate_function_call_ast("Plus", &terms)
            })
        }
        other => expand_term(other),
      };
      return Some(result);
    }
    "ExpandNumerator" if args.len() == 1 => {
      return Some(crate::functions::polynomial_ast::expand_numerator_ast(
        args,
      ));
    }
    "ExpandDenominator" if args.len() == 1 => {
      return Some(crate::functions::polynomial_ast::expand_denominator_ast(
        args,
      ));
    }
    "Cancel" if args.len() == 1 => {
      return Some(crate::functions::polynomial_ast::cancel_ast(args).map(
        |r| {
          let r = with_content_taken_out(name, &args[0], r);
          // (A reciprocal is canceled as it is.)
          let (above, below) =
            crate::functions::polynomial_ast::together::extract_num_den(&r);
          if matches!(above, Expr::Integer(1)) {
            let product =
              crate::functions::polynomial_ast::collect_multiplicative_factors(
                &below,
              )
              .len()
                > 1;
            return product
              .then(|| {
                crate::functions::polynomial_ast::radical_sign::with_positive_irrational_lead(
                  &r,
                )
              })
              .flatten()
              .unwrap_or(r);
          }
          let r =
            crate::functions::polynomial_ast::machine_fractions::machine_fraction(
              &r,
            )
            .unwrap_or(r);
          let r = over_roots_and_powers(&r).unwrap_or(r);
          crate::functions::polynomial_ast::radical_sign::with_positive_irrational_lead(
            &r,
          )
          .unwrap_or(r)
        },
      ));
    }
    "Collect" if args.len() == 2 || args.len() == 3 => {
      // A series is collected as the polynomial it holds.
      if matches!(&args[0], Expr::FunctionCall { name, .. }
        if name == "SeriesData")
      {
        let normal = match crate::evaluator::evaluate_function_call_ast(
          "Normal",
          std::slice::from_ref(&args[0]),
        ) {
          Ok(normal) => normal,
          Err(e) => return Some(Err(e)),
        };
        let mut of_normal = args.to_vec();
        of_normal[0] = normal;
        return Some(crate::functions::polynomial_ast::collect_ast(
          &of_normal,
        ));
      }
      return Some(crate::functions::polynomial_ast::collect_ast(args));
    }
    "Together" if args.len() == 1 || args.len() == 2 => {
      let result = crate::functions::polynomial_ast::together_ast(args);
      return Some(if args.len() == 1 {
        result
          .map(|r| with_content_taken_out(name, &args[0], r))
          .map(|r| {
            crate::functions::polynomial_ast::machine_fractions::machine_fraction(&r)
              .unwrap_or(r)
          })
          .map(|r| {
            crate::functions::polynomial_ast::radical_sign::with_positive_irrational_lead(&r)
              .unwrap_or(r)
          })
          .and_then(|r| {
            match crate::functions::polynomial_ast::radical_sign::with_expanded_radicands(&r) {
              Some(expanded) => {
                crate::evaluator::evaluate_expr_to_expr(&expanded)
              }
              None => Ok(r),
            }
          })
          .and_then(|r| {
            // Over a large integer the quotient is a multiple of its sum.
            let large = matches!(&r, Expr::BinaryOp {
              op: crate::syntax::BinaryOperator::Divide,
              right,
              ..
            } if matches!(right.as_ref(), Expr::BigInteger(_)));
            if large {
              crate::evaluator::evaluate_expr_to_expr(&r)
            } else {
              Ok(r)
            }
          })
      } else {
        result
      });
    }
    // Apart / ApartSquareFree / FactorSquareFree [expr, (x,) Modulus -> p]
    // over GF(p) for univariate integer rational functions.
    "Apart" | "ApartSquareFree" | "FactorSquareFree"
      if (args.len() == 2 || args.len() == 3 && name != "FactorSquareFree")
        && let Some(p) =
          crate::functions::linear_algebra_ast::extract_modulus_option_la(
            &args[args.len() - 1],
          ) =>
    {
      use crate::functions::polynomial_ast as pa;
      if p == 0 {
        return dispatch_polynomial_functions(name, &args[..args.len() - 1]);
      }
      let result = match name {
        "Apart" => pa::apart_modulus(&args[0], p, false),
        "ApartSquareFree" => pa::apart_modulus(&args[0], p, true),
        _ => pa::factor_square_free_modulus(&args[0], p),
      };
      return Some(match result {
        Ok(Some(e)) => Ok(e),
        Ok(None) => Ok(unevaluated(name, args)),
        Err(e) => Err(e),
      });
    }
    "Apart" if !args.is_empty() && args.len() <= 2 => {
      return Some(
        crate::functions::polynomial_ast::apart_ast(args)
          .map(|r| with_content_taken_out(name, &args[0], r)),
      );
    }
    "ApartSquareFree" if !args.is_empty() && args.len() <= 2 => {
      return Some(crate::functions::polynomial_ast::apart_square_free_ast(
        args,
      ));
    }
    "PolynomialMod" if args.len() == 2 || args.len() == 3 => {
      return Some(crate::functions::polynomial_ast::polynomial_mod_ast(args));
    }
    "InterpolatingPolynomial" if args.len() == 2 => {
      return Some(
        crate::functions::polynomial_ast::interpolating_polynomial_ast(args),
      );
    }
    "NumberFieldFundamentalUnits" if args.len() == 1 => {
      return Some(
        crate::functions::polynomial_ast::number_field_fundamental_units_ast(
          args,
        ),
      );
    }
    "NumberFieldClassNumber" if args.len() == 1 => {
      return Some(
        crate::functions::polynomial_ast::number_field_class_number_ast(args),
      );
    }
    "NumberFieldDiscriminant" if args.len() == 1 => {
      return Some(crate::functions::number_field_discriminant_ast(args));
    }
    "MinimalPolynomial" if args.len() == 1 => {
      return Some(
        crate::functions::polynomial_ast::minimal_polynomial_pure_ast(&args[0]),
      );
    }
    "MinimalPolynomial" if args.len() == 3 => {
      if matches!(&args[0], Expr::List(_)) {
        crate::emit_message(&crate::syntax::format_message_with_expr(
          "MinimalPolynomial::nalg: ",
          &args[0],
          " is not an explicit algebraic number.",
        ));
        return Some(Ok(unevaluated(name, args)));
      }
      crate::emit_message(&crate::syntax::format_message_with_expr(
        "MinimalPolynomial::elem: ",
        &args[0],
        " is not a valid FiniteFieldElement object.",
      ));
      return Some(Ok(unevaluated(name, args)));
    }
    "MinimalPolynomial" if args.len() == 2 => {
      return Some(crate::functions::polynomial_ast::minimal_polynomial_ast(
        args,
      ));
    }
    "PowerSymmetricPolynomial" if args.len() == 1 || args.len() == 2 => {
      return Some(
        crate::functions::polynomial_ast::power_symmetric_polynomial_ast(args),
      );
    }
    "AugmentedSymmetricPolynomial" if args.len() == 2 => {
      return Some(
        crate::functions::polynomial_ast::augmented_symmetric_polynomial_ast(
          args,
        ),
      );
    }
    // The degree is a non-negative machine integer at most the number of
    // variables.
    "SymmetricPolynomial"
      if args.len() == 2
        && !matches!(&args[0], Expr::Integer(k) if *k >= 0
          && i64::try_from(*k).is_ok()) =>
    {
      crate::emit_message(&crate::syntax::format_message_with_expr(
        "SymmetricPolynomial::nmint: ",
        &args[0],
        " is not a non-negative machine integer.",
      ));
      return Some(Ok(unevaluated("SymmetricPolynomial", args)));
    }
    "SymmetricPolynomial"
      if args.len() == 2
        && let (Expr::Integer(k), Expr::List(vars)) = (&args[0], &args[1])
        && *k as usize > vars.len() =>
    {
      crate::emit_message(&crate::syntax::format_message_pieces(&[
        crate::syntax::MessagePiece::Text(format!(
          "SymmetricPolynomial::hideg: The degree {k} of an elementary \
           symmetric polynomial cannot be higher than the number of \
           variables "
        )),
        crate::syntax::MessagePiece::Expr(&args[1]),
        crate::syntax::MessagePiece::Text(".".to_string()),
      ]));
      return Some(Ok(unevaluated("SymmetricPolynomial", args)));
    }
    "SymmetricPolynomial"
      if args.len() == 2 && !matches!(&args[1], Expr::List(_)) =>
    {
      crate::emit_message(&crate::syntax::format_message_with_expr(
        "SymmetricPolynomial::nvarl: ",
        &args[1],
        " is not a list of variables.",
      ));
      return Some(Ok(unevaluated("SymmetricPolynomial", args)));
    }
    "SymmetricPolynomial" if args.len() == 2 => {
      // SymmetricPolynomial[k, {x1, x2, ..., xn}] = e_k(x1,...,xn)
      // The k-th elementary symmetric polynomial
      if let (Some(k), Expr::List(vars)) = (expr_to_i128(&args[0]), &args[1]) {
        let k = k as usize;
        let n = vars.len();
        if k == 0 {
          return Some(Ok(Expr::Integer(1)));
        }
        if k > n {
          return Some(Ok(Expr::Integer(0)));
        }
        // Generate all k-element subsets of vars and multiply elements in each
        let mut terms: Vec<Expr> = Vec::new();
        let mut indices: Vec<usize> = (0..k).collect();
        loop {
          // Build product of vars[indices[0]] * vars[indices[1]] * ...
          let mut product = vars[indices[0]].clone();
          for &idx in &indices[1..] {
            product = times2(product, vars[idx].clone());
          }
          terms.push(product);
          // Next k-combination
          let mut i = k;
          loop {
            if i == 0 {
              // All combinations exhausted
              // Build sum of all terms
              let mut result = terms[0].clone();
              for term in &terms[1..] {
                result = plus2(result, term.clone());
              }
              return Some(evaluate_expr_to_expr(&result));
            }
            i -= 1;
            indices[i] += 1;
            if indices[i] <= n - k + i {
              // Fill remaining indices
              for j in (i + 1)..k {
                indices[j] = indices[j - 1] + 1;
              }
              break;
            }
          }
        }
      }
    }
    // FromCoefficientRules[{{e1, ..., ek} -> coeff, ...}, var-or-vars]
    // Reconstructs a polynomial from its exponent-vector rules. The variable
    // specification is either a single symbol (k == 1) or a list of symbols.
    "FromCoefficientRules" if args.len() == 2 => {
      if let Expr::List(rules) = &args[0] {
        // Collect the variable symbols.
        let vars: Option<Vec<String>> = match &args[1] {
          Expr::Identifier(v) => Some(vec![v.clone()]),
          Expr::List(vs) => vs
            .iter()
            .map(|v| match v {
              Expr::Identifier(s) => Some(s.clone()),
              _ => None,
            })
            .collect(),
          _ => None,
        };
        if let Some(vars) = vars {
          let mut terms: Vec<Expr> = Vec::new();
          let mut ok = true;
          for rule in rules {
            let Expr::Rule {
              pattern,
              replacement,
            } = rule
            else {
              ok = false;
              break;
            };
            let Expr::List(exps) = pattern.as_ref() else {
              ok = false;
              break;
            };
            if exps.len() != vars.len() {
              ok = false;
              break;
            }
            // term = coeff * v1^e1 * v2^e2 * ... (exponent-0 factors dropped).
            let mut term = replacement.as_ref().clone();
            for (var, exp) in vars.iter().zip(exps.iter()) {
              let factor = match exp {
                Expr::Integer(0) => continue,
                Expr::Integer(1) => Expr::Identifier(var.clone()),
                _ => pow2(Expr::Identifier(var.clone()), exp.clone()),
              };
              term = times2(term, factor);
            }
            terms.push(term);
          }
          if ok {
            // Empty rule list reconstructs to 0.
            let mut result = Expr::Integer(0);
            for (i, term) in terms.into_iter().enumerate() {
              result = if i == 0 { term } else { plus2(result, term) };
            }
            return Some(crate::evaluator::evaluate_expr_to_expr(&result));
          }
        }
      }
    }
    _ => {}
  }
  None
}

/// Closed-form solver for `Op[{f, cons}, {v1, v2}]` where:
/// Flatten the first argument of a modular `Reduce` into the `(lhs, rhs)`
/// pairs that all have to hold: a single `lhs == rhs`, a `{eq, …}` list, or an
/// `eq && …` conjunction (nested in any combination). `None` for anything the
/// residue enumeration cannot decide (an Or, an inequality, a bare symbol).
/// Why `condition` cannot be solved modulo a number: it has an inequality,
/// a function other than arithmetic, or an irrational constant.
fn modulus_message(
  name: &str,
  condition: &Expr,
  option: &Expr,
) -> Option<String> {
  use crate::functions::polynomial_ast::comparisons_of;
  let Expr::Rule {
    pattern,
    replacement,
  } = option
  else {
    return None;
  };
  if !matches!(pattern.as_ref(), Expr::Identifier(s) if s == "Modulus")
    || !matches!(replacement.as_ref(), Expr::Integer(n) if *n >= 2)
  {
    return None;
  }
  let comparisons = comparisons_of(condition);
  if comparisons.iter().any(|(_, inequality)| *inequality) {
    return Some(crate::syntax::format_message_slots(
      &format!(
        "{name}::mineq: Cannot use inequalities with option setting {{}}."
      ),
      &[option],
    ));
  }
  // The first constant that is not rational, or that something is no
  // rational function of the unknowns (`Err`).
  fn check(e: &Expr) -> Result<Option<Expr>, ()> {
    if crate::functions::math_ast::expr_to_rational(e).is_some()
      && !crate::syntax::contains_inexact(e)
    {
      return Ok(None);
    }
    if crate::functions::predicate_ast::is_numeric_q(e) {
      return Ok(Some(e.clone()));
    }
    let first = |parts: Vec<&Expr>| {
      let mut found = None;
      for part in parts {
        let constant = check(part)?;
        found = found.or(constant);
      }
      Ok(found)
    };
    let integer = |e: &Expr| matches!(e, Expr::Integer(_));
    match e {
      Expr::Identifier(_) => Ok(None),
      Expr::BinaryOp {
        op: BinaryOperator::Power,
        left,
        right,
      } => {
        if integer(right) {
          check(left)
        } else {
          Err(())
        }
      }
      Expr::BinaryOp {
        op:
          BinaryOperator::Plus
          | BinaryOperator::Minus
          | BinaryOperator::Times
          | BinaryOperator::Divide,
        left,
        right,
      } => first(vec![left.as_ref(), right.as_ref()]),
      Expr::UnaryOp {
        op: UnaryOperator::Minus,
        operand,
      } => check(operand),
      Expr::FunctionCall { name, args } => match name.as_str() {
        "Plus" | "Times" => first(args.iter().collect()),
        "Power" if args.len() == 2 && integer(&args[1]) => check(&args[0]),
        _ => Err(()),
      },
      _ => Err(()),
    }
  }
  let mut constant = None;
  for (comparison, _) in &comparisons {
    let sides = match comparison {
      Expr::Comparison { operands, .. } => operands.clone(),
      Expr::FunctionCall { args, .. } => args.to_vec(),
      _ => continue,
    };
    for side in &sides {
      match check(side) {
        Ok(found) => constant = constant.or(found),
        Err(()) => {
          return Some(format!(
            "{name}::nsmet: This system cannot be solved with the methods \
             available to {name}.{}",
            if name == "Solve" {
              " Try Reduce or FindInstance instead."
            } else {
              ""
            }
          ));
        }
      }
    }
  }
  Some(crate::syntax::format_message_slots(
    &format!(
      "{name}::mcoef: The system {{}} contains a nonrational constant {{}}. \
       With {{}}, all constants should be integers or rational numbers with \
       denominators invertible modulo {{}}."
    ),
    &[condition, &constant?, option, replacement],
  ))
}

/// The one equation in one unknown `expr` states with that unknown in a
/// denominator, as the equation of its numerator and the denominator.
fn rational_equation(expr: &Expr, vars: &Expr) -> Option<(Expr, Expr)> {
  let var = match vars {
    Expr::Identifier(v) => v,
    Expr::List(items) => match items.as_slice() {
      [Expr::Identifier(v)] => v,
      _ => return None,
    },
    _ => return None,
  };
  let system = modulus_equation_system(expr)?;
  let [(lhs, rhs)] = system.as_slice() else {
    return None;
  };
  let mut names = std::collections::HashSet::new();
  crate::functions::polynomial_ast::collect_variables(lhs, &mut names);
  crate::functions::polynomial_ast::collect_variables(rhs, &mut names);
  if names.len() != 1 || !names.contains(var) {
    return None;
  }
  let eval = |name: &str, e: &Expr| {
    crate::evaluator::evaluate_function_call_ast(name, std::slice::from_ref(e))
      .ok()
  };
  let quotient = eval("Together", &minus2(lhs.clone(), rhs.clone()))?;
  let denominator = eval("Denominator", &quotient)?;
  if !crate::functions::polynomial_ast::contains_var(&denominator, var) {
    return None;
  }
  let numerator = eval("Numerator", &quotient)?;
  Some((
    call("Equal", vec![numerator, Expr::Integer(0)]),
    denominator,
  ))
}

/// The solutions of `reduced` (`x == a || x == b`, modulo `modulus`) where
/// `denominator` can be inverted.
fn without_poles(
  reduced: Expr,
  denominator: &Expr,
  modulus: &Expr,
) -> Option<Expr> {
  let clauses = match &reduced {
    Expr::Identifier(_) => return Some(reduced),
    Expr::FunctionCall { name, args } if name == "Or" => args.to_vec(),
    _ => vec![reduced.clone()],
  };
  let mut kept = Vec::new();
  for clause in clauses {
    let (lhs, value) = modulus_equation_system(&clause)?.pop()?;
    let Expr::Identifier(var) = &lhs else {
      return None;
    };
    let at = crate::evaluator::evaluate_expr_to_expr(&call(
      "GCD",
      vec![
        crate::syntax::substitute_variable(denominator, var, &value),
        modulus.clone(),
      ],
    ))
    .ok()?;
    if matches!(at, Expr::Integer(1)) {
      kept.push(clause);
    }
  }
  Some(match kept.len() {
    0 => bool_expr(false),
    1 => kept.pop()?,
    _ => call("Or", kept),
  })
}

fn modulus_equation_system(expr: &Expr) -> Option<Vec<(Expr, Expr)>> {
  match expr {
    Expr::FunctionCall { name, args } if name == "Equal" && args.len() == 2 => {
      Some(vec![(args[0].clone(), args[1].clone())])
    }
    Expr::Comparison {
      operands,
      operators,
    } if operands.len() == 2
      && operators.len() == 1
      && matches!(operators[0], ComparisonOp::Equal) =>
    {
      Some(vec![(operands[0].clone(), operands[1].clone())])
    }
    Expr::List(items) => {
      let mut all = Vec::with_capacity(items.len());
      for item in items {
        all.extend(modulus_equation_system(item)?);
      }
      (!all.is_empty()).then_some(all)
    }
    Expr::FunctionCall { name, args } if name == "And" && !args.is_empty() => {
      let mut all = Vec::with_capacity(args.len());
      for arg in args {
        all.extend(modulus_equation_system(arg)?);
      }
      Some(all)
    }
    Expr::BinaryOp {
      op: BinaryOperator::And,
      left,
      right,
    } => {
      let mut all = modulus_equation_system(left)?;
      all.extend(modulus_equation_system(right)?);
      Some(all)
    }
    _ => None,
  }
}

/// The roots in `[0, n)` of `lhs - rhs`, a polynomial in `var` with
/// integer coefficients, modulo `n`, in increasing order. `None` when the
/// equation is not such a polynomial, `n` has a prime factor too large to
/// search, or the arithmetic would overflow.
fn univariate_roots_mod(
  lhs: &Expr,
  rhs: &Expr,
  var: &str,
  n: i128,
) -> Option<Vec<i128>> {
  if n > 1_000_000_000_000_000_000 {
    return None;
  }
  let coeffs = crate::evaluator::evaluate_expr_to_expr(&call(
    "CoefficientList",
    vec![
      call(
        "Plus",
        vec![
          lhs.clone(),
          call("Times", vec![Expr::Integer(-1), rhs.clone()]),
        ],
      ),
      Expr::Identifier(var.to_string()),
    ],
  ))
  .ok()?;
  let Expr::List(items) = &coeffs else {
    return None;
  };
  let coeffs: Vec<i128> = items
    .iter()
    .map(|c| match c {
      Expr::Integer(k) => Some(*k),
      _ => None,
    })
    .collect::<Option<_>>()?;
  // f(x) mod m by Horner (all values below m <= 10^18, products in i128).
  let eval = |x: i128, m: i128| -> i128 {
    coeffs
      .iter()
      .rev()
      .fold(0i128, |acc, &c| (acc * x + c.rem_euclid(m)).rem_euclid(m))
  };
  // Prime power factorization of n by trial division.
  let mut factors: Vec<(i128, u32)> = Vec::new();
  let mut rest = n;
  let mut p = 2i128;
  while p * p <= rest {
    if rest % p == 0 {
      let mut k = 0;
      while rest % p == 0 {
        rest /= p;
        k += 1;
      }
      factors.push((p, k));
    }
    p += if p == 2 { 1 } else { 2 };
    if p > 10_000_000 {
      return None;
    }
  }
  if rest > 1 {
    factors.push((rest, 1));
  }
  // Roots modulo each prime power, lifted one power at a time over all p
  // candidates (which also covers repeated roots).
  let mut combined: Vec<i128> = vec![0];
  let mut modulus = 1i128;
  for (p, k) in factors {
    if p > 10_000_000 {
      return None;
    }
    let mut roots: Vec<i128> = (0..p).filter(|&r| eval(r, p) == 0).collect();
    let mut pj = p;
    for _ in 1..k {
      let next = pj * p;
      let mut lifted = Vec::new();
      for &r in &roots {
        for t in 0..p {
          let c = r + t * pj;
          if eval(c, next) == 0 {
            lifted.push(c);
          }
        }
      }
      roots = lifted;
      pj = next;
      if roots.len() > 100_000 {
        return None;
      }
    }
    // Chinese remainder: x = a (mod modulus), x = r (mod pj).
    let inv = mod_inverse_i128(modulus.rem_euclid(pj), pj)?;
    let mut next_combined = Vec::with_capacity(combined.len() * roots.len());
    for &a in &combined {
      for &r in &roots {
        let t = ((r - a).rem_euclid(pj) * inv).rem_euclid(pj);
        next_combined.push(a + modulus * t);
      }
    }
    combined = next_combined;
    modulus *= pj;
    if combined.len() > 100_000 {
      return None;
    }
  }
  combined.sort_unstable();
  Some(combined)
}

/// `name[expr, Trig -> True]`. The factoring functions factor with
/// `TrigFactor`; `Together` and `Cancel` expand multiple angles and work on
/// the expression as a rational function of `Sin[a]` and `Cos[a]`.
fn trig_rational_transform(
  name: &str,
  expr: &Expr,
) -> Result<Expr, InterpreterError> {
  let eval = |e: Expr| crate::evaluator::evaluate_expr_to_expr(&e);
  match name {
    "Factor" | "FactorSquareFree" => eval(call1("TrigFactor", expr.clone())),
    "FactorList" | "FactorSquareFreeList" => {
      let factored = eval(call1("TrigFactor", expr.clone()))?;
      eval(call1(name, factored))
    }
    _ => {
      // Sin and Cos become the inert heads below, so that 1/Sin[x] does not
      // turn back into Csc[x] before the rational operation.
      let (s, c) = ("TrigSin$Inert", "TrigCos$Inert");
      let a = || Expr::Identifier("a".into());
      let pat = || Expr::Pattern {
        name: "a".into(),
        head: None,
        blank_type: 1,
      };
      let sin = || call(s, vec![a()]);
      let cos = || call(c, vec![a()]);
      let inv = |e: Expr| call("Power", vec![e, Expr::Integer(-1)]);
      let rule = |head: &str, rhs: Expr| Expr::RuleDelayed {
        pattern: Box::new(call(head, vec![pat()])),
        replacement: Box::new(rhs),
      };
      let to_inert = Expr::List(
        vec![
          rule("Sin", sin()),
          rule("Cos", cos()),
          rule("Tan", call("Times", vec![sin(), inv(cos())])),
          rule("Cot", call("Times", vec![cos(), inv(sin())])),
          rule("Sec", inv(cos())),
          rule("Csc", inv(sin())),
        ]
        .into(),
      );
      let back = Expr::List(
        vec![rule(s, call1("Sin", a())), rule(c, call1("Cos", a()))].into(),
      );
      let expanded = eval(call1("TrigExpand", expr.clone()))?;
      let inert = eval(call("ReplaceAll", vec![expanded, to_inert]))?;
      let combined = eval(call1(name, inert))?;
      eval(call("ReplaceAll", vec![combined, back]))
    }
  }
}

/// A statement with its inequalities between lists, or lists and single
/// values, as those of the elements. `None` if it holds none.
fn inequalities_by_element(statement: &Expr) -> Option<Expr> {
  use crate::syntax::ComparisonOp;
  match statement {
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
      let mut length = None;
      for operand in operands {
        if let Expr::List(items) = operand {
          if length.is_some_and(|n| n != items.len()) {
            return None;
          }
          length = Some(items.len());
        }
      }
      let statements = (0..length?)
        .map(|i| {
          let statement = Expr::Comparison {
            operands: operands
              .iter()
              .map(|o| match o {
                Expr::List(items) => items[i].clone(),
                single => single.clone(),
              })
              .collect(),
            operators: operators.clone(),
          };
          inequalities_by_element(&statement).unwrap_or(statement)
        })
        .collect();
      Some(call("And", statements))
    }
    Expr::FunctionCall { name, args }
      if matches!(name.as_str(), "And" | "Or" | "Not") =>
    {
      let parts: Vec<Option<Expr>> =
        args.iter().map(inequalities_by_element).collect();
      parts.iter().any(Option::is_some).then(|| {
        call(
          name,
          parts
            .into_iter()
            .zip(args.iter())
            .map(|(part, whole)| part.unwrap_or_else(|| whole.clone()))
            .collect(),
        )
      })
    }
    Expr::BinaryOp {
      op:
        op @ (crate::syntax::BinaryOperator::And
        | crate::syntax::BinaryOperator::Or),
      left,
      right,
    } => {
      let (l, r) = (
        inequalities_by_element(left),
        inequalities_by_element(right),
      );
      (l.is_some() || r.is_some()).then(|| Expr::BinaryOp {
        op: *op,
        left: Box::new(l.unwrap_or_else(|| (**left).clone())),
        right: Box::new(r.unwrap_or_else(|| (**right).clone())),
      })
    }
    _ => None,
  }
}

/// The inverse of `a` modulo `m` (gcd 1), or `None`.
fn mod_inverse_i128(a: i128, m: i128) -> Option<i128> {
  if m == 1 {
    return Some(0);
  }
  let (mut old_r, mut r) = (a, m);
  let (mut old_s, mut s) = (1i128, 0i128);
  while r != 0 {
    let q = old_r / r;
    (old_r, r) = (r, old_r - q * r);
    (old_s, s) = (s, old_s - q * s);
  }
  (old_r == 1).then(|| old_s.rem_euclid(m))
}

/// The first solution of a modular system, with all parameters zero.
fn modular_instance(reduced: &Expr, vars: &Expr) -> Option<Expr> {
  if matches!(reduced, Expr::Identifier(s) if s == "False") {
    return Some(Expr::List(Vec::new().into()));
  }
  let first = match reduced {
    Expr::FunctionCall { name, args } if name == "Or" => &args[0],
    other => other,
  };
  let clauses = match first {
    Expr::FunctionCall { name, args } if name == "And" => args.to_vec(),
    other => vec![other.clone()],
  };
  let vars = match vars {
    Expr::List(items) => items.to_vec(),
    single => vec![single.clone()],
  };
  let mut rules = Vec::new();
  for clause in &clauses {
    let Expr::Comparison { operands, .. } = clause else {
      return None;
    };
    let [var, value] = &operands[..] else {
      return None;
    };
    if !vars.iter().any(|v| crate::evaluator::expr_equal(v, var)) {
      return None;
    }
    let point = crate::functions::string_ast::map_expr_tree(value, &|e| {
      matches!(e, Expr::FunctionCall { name, .. } if name == "C")
        .then_some(Expr::Integer(0))
    });
    rules.push(crate::helpers::rule_expr(
      var.clone(),
      crate::evaluator::evaluate_expr_to_expr(&point).ok()?,
    ));
  }
  Some(Expr::List(vec![Expr::List(rules.into())].into()))
}

/// The solutions of linear equations modulo `m`, with parameters `C[i]` for
/// what is free: `x == 1 + 2 C[1] && y == C[1]` for `x + y == 1` modulo 3.
fn reduce_linear_modulus(
  equations: &[(Expr, Expr)],
  vars: &[String],
  m: i128,
) -> Option<Expr> {
  let eval = |e: &Expr| crate::evaluator::evaluate_expr_to_expr(e).ok();
  let mut matrix = Vec::with_capacity(equations.len());
  let mut rhs = Vec::with_capacity(equations.len());
  for (left, right) in equations {
    let difference = call(
      "Expand",
      vec![plus(vec![
        left.clone(),
        times(vec![Expr::Integer(-1), right.clone()]),
      ])],
    );
    let poly = eval(&difference)?;
    // The value where all variables vanish but at most one, which is 1.
    let value = |one: Option<usize>| -> Option<i128> {
      let at = vars.iter().enumerate().fold(poly.clone(), |e, (i, v)| {
        crate::syntax::substitute_variable(
          &e,
          v,
          &Expr::Integer(i128::from(one == Some(i))),
        )
      });
      match crate::quietly(|| eval(&at))? {
        Expr::Integer(n) => Some(n),
        _ => None,
      }
    };
    let constant = value(None)?;
    let row: Vec<i128> = (0..vars.len())
      .map(|i| value(Some(i))?.checked_sub(constant))
      .collect::<Option<_>>()?;
    let linear = plus(
      std::iter::once(Expr::Integer(constant))
        .chain(row.iter().zip(vars).map(|(c, v)| {
          times(vec![Expr::Integer(*c), Expr::Identifier(v.clone())])
        }))
        .collect(),
    );
    let rest = call(
      "Expand",
      vec![plus(vec![poly, times(vec![Expr::Integer(-1), linear])])],
    );
    if !matches!(eval(&rest)?, Expr::Integer(0)) {
      return None;
    }
    matrix.push(row.iter().map(|c| c.rem_euclid(m)).collect::<Vec<_>>());
    rhs.push((-constant).rem_euclid(m));
  }
  if matrix.iter().flatten().all(|c| *c == 0) {
    return Some(bool_expr(rhs.iter().all(|r| *r == 0)));
  }
  let Some((point, basis)) =
    crate::functions::polynomial_ast::linear_congruence_lattice(
      &matrix, &rhs, m,
    )?
  else {
    return Some(bool_expr(false));
  };
  let clauses: Vec<Expr> = vars
    .iter()
    .enumerate()
    .map(|(i, v)| {
      let mut terms = vec![Expr::Integer(point[i])];
      terms.extend(basis.iter().enumerate().map(|(k, row)| {
        times(vec![
          Expr::Integer(row[i]),
          call("C", vec![Expr::Integer(k as i128 + 1)]),
        ])
      }));
      Some(Expr::Comparison {
        operands: vec![Expr::Identifier(v.clone()), eval(&plus(terms))?],
        operators: vec![ComparisonOp::Equal],
      })
    })
    .collect::<Option<_>>()?;
  Some(match <[Expr; 1]>::try_from(clauses) {
    Ok([single]) => single,
    Err(clauses) => call("And", clauses),
  })
}

/// `Reduce[equation, vars, Modulus -> n]` — enumerate all integer
/// solutions in `[0, n)^k`. The third argument must be a `Modulus -> n`
/// Rule with a positive integer modulus; otherwise returns None and the
/// caller falls through to the generic Reduce.
fn try_reduce_modulus(expr: &Expr, vars: &Expr, opt: &Expr) -> Option<Expr> {
  // Parse Modulus -> n option.
  let modulus = match opt {
    Expr::Rule {
      pattern,
      replacement,
    } => {
      if !matches!(pattern.as_ref(), Expr::Identifier(s) if s == "Modulus") {
        return None;
      }
      match replacement.as_ref() {
        Expr::Integer(n) if *n >= 2 => *n,
        _ => return None,
      }
    }
    _ => return None,
  };

  if let Some((equation, denominator)) = rational_equation(expr, vars) {
    let reduced = try_reduce_modulus(&equation, vars, opt)?;
    return without_poles(reduced, &denominator, &Expr::Integer(modulus));
  }

  // Collect variable names: either a single Identifier or a list of them.
  let var_names: Vec<String> = match vars {
    Expr::Identifier(s) => vec![s.clone()],
    Expr::List(items) => {
      let mut v = Vec::with_capacity(items.len());
      for it in items {
        match it {
          Expr::Identifier(s) if v.contains(s) => {}
          Expr::Identifier(s) => v.push(s.clone()),
          _ => return None,
        }
      }
      v
    }
    _ => return None,
  };
  if var_names.is_empty() || var_names.len() > 4 {
    // Cap at 4 variables to avoid runaway 256^4 explosions.
    return None;
  }

  // A system is a `{eq1, eq2, …}` list or an `eq1 && eq2` conjunction; every
  // equation has to hold at once. Anything else (Or, an inequality) is left
  // for the generic reducer.
  let equations = modulus_equation_system(expr)?;
  // Symbols that are no variables are solved for as well, before the others.
  let mut mentioned = std::collections::HashSet::new();
  for (lhs, rhs) in &equations {
    crate::functions::polynomial_ast::collect_variables(lhs, &mut mentioned);
    crate::functions::polynomial_ast::collect_variables(rhs, &mut mentioned);
  }
  let mut parameters: Vec<String> = mentioned
    .iter()
    .filter(|name| !var_names.contains(name) && *name != "I")
    .cloned()
    .collect();
  parameters.sort();
  let var_names: Vec<String> =
    parameters.into_iter().chain(var_names).collect();
  if let Some(result) = reduce_linear_modulus(&equations, &var_names, modulus) {
    return Some(result);
  }
  // Variables no equation mentions are left out.
  let var_names: Vec<String> = var_names
    .into_iter()
    .filter(|name| mentioned.contains(name))
    .collect();
  if var_names.is_empty() || var_names.len() > 4 {
    return None;
  }

  // One polynomial equation in one variable: roots modulo each prime
  // power by lifting the roots modulo the prime, then combined — instead
  // of trying every residue (7^12 of them for a p-adic expansion).
  if let ([(lhs, rhs)], [var]) = (equations.as_slice(), var_names.as_slice())
    && let Some(roots) = univariate_roots_mod(lhs, rhs, var, modulus)
  {
    if roots.is_empty() {
      return Some(bool_expr(false));
    }
    let clauses: Vec<Expr> = roots
      .iter()
      .map(|v| Expr::Comparison {
        operands: vec![Expr::Identifier(var.clone()), Expr::Integer(*v)],
        operators: vec![ComparisonOp::Equal],
      })
      .collect();
    return Some(if clauses.len() == 1 {
      clauses.into_iter().next().unwrap()
    } else {
      call("Or", clauses)
    });
  }

  // Iterate over all assignments in [0, n)^k.
  let n = modulus as usize;
  let k = var_names.len();
  let mut indices = vec![0usize; k];
  let mut solutions: Vec<Vec<i128>> = Vec::new();
  loop {
    let mut all_hold = true;
    for (lhs, rhs) in &equations {
      // Substitute each variable with its current integer value.
      let mut sub_lhs = lhs.clone();
      let mut sub_rhs = rhs.clone();
      for (i, name) in var_names.iter().enumerate() {
        sub_lhs = crate::syntax::substitute_variable(
          &sub_lhs,
          name,
          &Expr::Integer(indices[i] as i128),
        );
        sub_rhs = crate::syntax::substitute_variable(
          &sub_rhs,
          name,
          &Expr::Integer(indices[i] as i128),
        );
      }
      // Evaluate both sides; require integer results so we can take them mod n.
      let l_eval = crate::evaluator::evaluate_expr_to_expr(&sub_lhs).ok()?;
      let r_eval = crate::evaluator::evaluate_expr_to_expr(&sub_rhs).ok()?;
      let (Expr::Integer(li), Expr::Integer(ri)) = (&l_eval, &r_eval) else {
        return None;
      };
      if li.rem_euclid(modulus) != ri.rem_euclid(modulus) {
        all_hold = false;
        break;
      }
    }
    if all_hold {
      solutions.push(indices.iter().map(|&x| x as i128).collect());
    }
    // Increment counters like an odometer: the LAST variable changes
    // fastest, matching wolframscript's lexicographic enumeration.
    let mut carry = true;
    for i in (0..k).rev() {
      if !carry {
        break;
      }
      indices[i] += 1;
      if indices[i] < n {
        carry = false;
      } else {
        indices[i] = 0;
      }
    }
    if carry {
      break;
    }
  }

  if solutions.is_empty() {
    return Some(bool_expr(false));
  }

  // Build (x == v1 && y == w1) || (x == v2 && y == w2) || ...
  let mut clauses: Vec<Expr> = Vec::with_capacity(solutions.len());
  for sol in &solutions {
    let eqs: Vec<Expr> = sol
      .iter()
      .zip(var_names.iter())
      .map(|(v, name)| Expr::Comparison {
        operands: vec![Expr::Identifier(name.clone()), Expr::Integer(*v)],
        operators: vec![ComparisonOp::Equal],
      })
      .collect();
    let clause = if eqs.len() == 1 {
      eqs.into_iter().next().unwrap()
    } else {
      call("And", eqs)
    };
    clauses.push(clause);
  }
  let result = if clauses.len() == 1 {
    clauses.into_iter().next().unwrap()
  } else {
    call("Or", clauses)
  };
  Some(result)
}

/// Match `c0 + c1*Sin[...]` / `c0 + c1*Cos[...]` (rational c0, c1, with
/// the trig factor the only term containing `var`) and return the exact
/// extremum value c0 + |c1| (maximize) or c0 - |c1| (minimize).
fn sinusoid_extremum(expr: &Expr, var: &str, maximize: bool) -> Option<Expr> {
  type Frac = (i128, i128);
  fn add(a: Frac, b: Frac) -> Frac {
    rat_reduce(a.0 * b.1 + b.0 * a.1, a.1 * b.1)
  }
  fn as_frac(e: &Expr) -> Option<Frac> {
    match e {
      Expr::Integer(n) => Some((*n, 1)),
      Expr::FunctionCall { name, args }
        if name == "Rational" && args.len() == 2 =>
      {
        if let (Expr::Integer(n), Expr::Integer(d)) = (&args[0], &args[1]) {
          Some(rat_reduce(*n, *d))
        } else {
          None
        }
      }
      _ => None,
    }
  }
  fn is_trig_of_var(e: &Expr, var: &str) -> bool {
    matches!(e, Expr::FunctionCall { name, args }
      if (name == "Sin" || name == "Cos")
        && args.len() == 1
        && !crate::functions::calculus_ast::is_constant_wrt(&args[0], var))
  }

  let terms: Vec<&Expr> = match expr {
    Expr::FunctionCall { name, args } if name == "Plus" => {
      args.iter().collect()
    }
    other => vec![other],
  };

  let mut c0: Frac = (0, 1);
  let mut amplitude: Option<Frac> = None;
  for term in terms {
    if let Some(c) = as_frac(term) {
      c0 = add(c0, c);
      continue;
    }
    if amplitude.is_some() {
      return None; // more than one var-dependent term
    }
    if is_trig_of_var(term, var) {
      amplitude = Some((1, 1));
      continue;
    }
    // c * Sin/Cos[...] (flat Times or BinaryOp forms)
    let factors: Vec<&Expr> = match term {
      Expr::FunctionCall { name, args } if name == "Times" => {
        args.iter().collect()
      }
      Expr::BinaryOp {
        op: BinaryOperator::Times,
        left,
        right,
      } => vec![left, right],
      _ => return None,
    };
    if factors.len() != 2 {
      return None;
    }
    let (coeff, trig) = if is_trig_of_var(factors[1], var) {
      (as_frac(factors[0])?, factors[1])
    } else if is_trig_of_var(factors[0], var) {
      (as_frac(factors[1])?, factors[0])
    } else {
      return None;
    };
    let _ = trig;
    if coeff.0 == 0 {
      return None;
    }
    amplitude = Some(coeff);
  }

  let amp = amplitude?;
  let abs_amp = (amp.0.abs(), amp.1);
  let value = if maximize {
    add(c0, abs_amp)
  } else {
    add(c0, (-abs_amp.0, abs_amp.1))
  };
  Some(if value.1 == 1 {
    Expr::Integer(value.0)
  } else {
    crate::functions::math_ast::make_rational(value.0, value.1)
  })
}

/// `NMinValue`, `NMaxValue`, `NArgMin` and `NArgMax`: the value or the
/// position (a list of numbers, for a single bare variable one number) of
/// the optimum `NMinimize`/`NMaximize` finds, its messages raised under the
/// calling head.
fn numeric_optimum_part(
  name: &str,
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  let maximize = matches!(name, "NMaxValue" | "NArgMax");
  let solved = optimizer_messages_as(name, |_| true)
    .run(|| crate::functions::polynomial_ast::nminimize_ast(args, maximize))?;
  let Expr::List(parts) = &solved else {
    return Ok(unevaluated(name, args));
  };
  let [value, Expr::List(rules)] = parts.as_slice() else {
    return Ok(unevaluated(name, args));
  };
  if name.ends_with("Value") {
    return Ok(value.clone());
  }
  let mut position: Vec<Expr> = rules
    .iter()
    .filter_map(|r| match r {
      Expr::Rule { replacement, .. } => Some((**replacement).clone()),
      _ => None,
    })
    .collect();
  let one_number = match &args[1] {
    Expr::List(spec) => {
      crate::functions::polynomial_ast::solve::is_single_region_spec(spec)
    }
    _ => true,
  };
  Ok(if one_number && position.len() == 1 {
    position.remove(0)
  } else {
    Expr::List(position.into())
  })
}

/// Whether a machine real appears anywhere in `expr`, constraints (`x + y
/// == 1.`) included.
pub(crate) fn contains_machine_real(expr: &Expr) -> bool {
  match expr {
    Expr::Real(_) => true,
    _ => crate::syntax::expr_children(expr)
      .into_iter()
      .any(contains_machine_real),
  }
}

/// Exact Minimize/Maximize; when the exact optimizer leaves the call
/// unevaluated for an objective with machine-precision coefficients,
/// Wolfram falls back to numerical optimization, so delegate to the
/// canonical NMinimize/NMaximize implementation.
fn minimize_or_numeric_fallback(
  args: &[Expr],
  maximize: bool,
) -> Result<Expr, InterpreterError> {
  // NMinimize itself consults the exact optimizer, so a guard stops the
  // two from delegating to each other forever.
  thread_local! {
    static IN_NUMERIC_FALLBACK: std::cell::Cell<bool> =
      const { std::cell::Cell::new(false) };
  }
  // The real domain is the numeric optimizer's own, so `Reals` given as a
  // third argument leaves it a candidate.
  let over_reals = args.len() == 2
    || (args.len() == 3
      && matches!(args.get(2), Some(Expr::Identifier(d)) if d == "Reals"));
  let candidate = over_reals
    && contains_machine_real(&args[0])
    && !IN_NUMERIC_FALLBACK.with(std::cell::Cell::get);
  if !candidate {
    return crate::functions::polynomial_ast::minimize_ast(args, maximize);
  }

  // The exact attempt is only a probe: its complaints (natt, infy, ...) are
  // replayed only if the numeric fallback does not take over.
  let before = crate::snapshot_warnings();
  let seen = before.messages().len();
  crate::push_quiet();
  let exact = crate::functions::polynomial_ast::minimize_ast(args, maximize);
  // Read before leaving the quiet block, which drops them.
  let raised = crate::snapshot_warnings().messages()[seen..].to_vec();
  crate::pop_quiet();
  crate::restore_warnings(before);

  let unevaluated = matches!(
    &exact,
    Ok(Expr::FunctionCall { name, .. })
      if name == if maximize { "Maximize" } else { "Minimize" }
  );
  if unevaluated {
    // NMinimize re-enters the exact optimizer internally; those probes'
    // complaints are not part of this call's answer.
    let numeric_before = crate::snapshot_warnings();
    IN_NUMERIC_FALLBACK.with(|f| f.set(true));
    crate::push_quiet();
    let numeric =
      crate::functions::polynomial_ast::nminimize_ast(&args[..2], maximize);
    crate::pop_quiet();
    IN_NUMERIC_FALLBACK.with(|f| f.set(false));
    crate::restore_warnings(numeric_before);
    if let Ok(numeric) = numeric
      && matches!(&numeric, Expr::List(items) if items.len() == 2)
    {
      return Ok(numeric);
    }
  }
  for message in raised {
    crate::emit_message(&message);
  }
  exact
}

/// `ExpandNumerator[expr, opts]`, `ExpandDenominator[expr, opts]` and
/// `Cancel[expr, Modulus -> p]`: each term of a sum (and each element of a
/// list) is split into numerator and denominator; the numerator or the
/// denominator is expanded by `Expand[…, opts]`, or the term is canceled by
/// `Together[…, Modulus -> p]`.
fn rational_parts_with_options(
  name: &str,
  expr: &Expr,
  opts: &[Expr],
) -> Result<Expr, InterpreterError> {
  use crate::evaluator::evaluate_function_call_ast as eval;
  match expr {
    Expr::List(items) => {
      let mapped = items
        .iter()
        .map(|it| rational_parts_with_options(name, it, opts))
        .collect::<Result<Vec<_>, _>>()?;
      return Ok(Expr::List(mapped.into()));
    }
    Expr::FunctionCall { name: head, args } if head == "Plus" => {
      let mapped = args
        .iter()
        .map(|it| rational_parts_with_options(name, it, opts))
        .collect::<Result<Vec<_>, _>>()?;
      return eval("Plus", &mapped);
    }
    _ => {}
  }
  let with_opts = |e: Expr| -> Vec<Expr> {
    let mut v = Vec::with_capacity(opts.len() + 1);
    v.push(e);
    v.extend(opts.iter().cloned());
    v
  };
  if name == "Cancel" {
    return eval("Together", &with_opts(expr.clone()));
  }
  let num = eval("Numerator", std::slice::from_ref(expr))?;
  let den = eval("Denominator", std::slice::from_ref(expr))?;
  let (num, den) = if name == "ExpandNumerator" {
    (eval("Expand", &with_opts(num))?, den)
  } else {
    (num, eval("Expand", &with_opts(den))?)
  };
  let reciprocal = eval("Power", &[den, Expr::Integer(-1)])?;
  eval("Times", &[num, reciprocal])
}

/// Whether `name` is a domain `Solve` takes as its third argument.
pub(super) fn solve_domain_name(name: &str) -> bool {
  matches!(
    name,
    "Reals"
      | "Integers"
      | "Complexes"
      | "Rationals"
      | "Algebraics"
      | "Booleans"
      | "Primes"
      | "PositiveReals"
      | "NegativeReals"
      | "NonNegativeReals"
      | "NonPositiveReals"
      | "PositiveIntegers"
      | "NegativeIntegers"
      | "NonNegativeIntegers"
      | "NonPositiveIntegers"
  )
}

/// `FactorSquareFreeList[poly, Modulus -> p]` for a prime-or-not modulus
/// p > 0. An explicit product keeps its factors: each base is decomposed on
/// its own, its multiplicities scaled by the exponent, and factors that
/// coincide modulo p are merged. Within one expanded polynomial, the
/// irreducible factors of each multiplicity are multiplied together, except
/// that a bare variable (the monomial part) is listed on its own. The
/// factors are listed in canonical order after the constant. `None` when
/// the factorization does not decompose.
fn factor_square_free_list_mod(
  poly: &Expr,
  p: i128,
) -> Result<Option<Expr>, InterpreterError> {
  let eval = |e: Expr| crate::evaluator::evaluate_expr_to_expr(&e);
  let modulus = Expr::Rule {
    pattern: Box::new(Expr::Identifier("Modulus".to_string())),
    replacement: Box::new(Expr::Integer(p)),
  };
  // The (base, exponent) factors of an explicit product.
  let bases: Vec<(Expr, i128)> = match poly {
    Expr::FunctionCall { name, args } if name == "Times" => {
      let mut out = Vec::with_capacity(args.len());
      for f in args {
        match f {
          Expr::FunctionCall { name, args: pe }
            if name == "Power" && pe.len() == 2 =>
          {
            match &pe[1] {
              Expr::Integer(k) if *k > 0 => out.push((pe[0].clone(), *k)),
              _ => return Ok(None),
            }
          }
          other => out.push((other.clone(), 1)),
        }
      }
      out
    }
    Expr::FunctionCall { name, args: pe }
      if name == "Power"
        && pe.len() == 2
        && matches!(&pe[1], Expr::Integer(k) if *k > 0) =>
    {
      let Expr::Integer(k) = &pe[1] else {
        unreachable!()
      };
      vec![(pe[0].clone(), *k)]
    }
    other => vec![(other.clone(), 1)],
  };
  let mut constant = Expr::Integer(1);
  let mut entries: Vec<(Expr, i128)> = Vec::new();
  let add_entry = |entries: &mut Vec<(Expr, i128)>, f: Expr, k: i128| {
    let key = crate::syntax::expr_to_string(&f);
    match entries
      .iter_mut()
      .find(|(g, _)| crate::syntax::expr_to_string(g) == key)
    {
      Some((_, m)) => *m += k,
      None => entries.push((f, k)),
    }
  };
  for (base, exponent) in bases {
    let factors = eval(call("FactorList", vec![base, modulus.clone()]))?;
    let Expr::List(pairs) = &factors else {
      return Ok(None);
    };
    let mut by_multiplicity: Vec<(i128, Vec<Expr>)> = Vec::new();
    for (i, pair) in pairs.iter().enumerate() {
      let Expr::List(fe) = pair else {
        return Ok(None);
      };
      let (Some(f), Some(Expr::Integer(k))) = (fe.first(), fe.get(1)) else {
        return Ok(None);
      };
      if i == 0 && crate::functions::predicate_ast::is_numeric_q(f) {
        let c =
          eval(call("Power", vec![f.clone(), Expr::Integer(k * exponent)]))?;
        constant = eval(call(
          "Mod",
          vec![call("Times", vec![constant, c]), Expr::Integer(p)],
        ))?;
        continue;
      }
      if matches!(f, Expr::Identifier(_)) {
        add_entry(&mut entries, f.clone(), k * exponent);
        continue;
      }
      match by_multiplicity.iter_mut().find(|(m, _)| m == k) {
        Some((_, fs)) => fs.push(f.clone()),
        None => by_multiplicity.push((*k, vec![f.clone()])),
      }
    }
    for (k, fs) in by_multiplicity {
      let product = if fs.len() == 1 {
        fs[0].clone()
      } else {
        eval(call(
          "PolynomialMod",
          vec![call1("Expand", call("Times", fs)), Expr::Integer(p)],
        ))?
      };
      add_entry(&mut entries, product, k * exponent);
    }
  }
  let listed: Vec<Expr> = entries
    .into_iter()
    .map(|(f, k)| Expr::List(vec![f, Expr::Integer(k)].into()))
    .collect();
  let sorted = eval(call(
    "SortBy",
    vec![
      Expr::List(listed.into()),
      Expr::Identifier("First".to_string()),
    ],
  ))?;
  let Expr::List(sorted) = &sorted else {
    return Ok(None);
  };
  let mut out = vec![Expr::List(vec![constant, Expr::Integer(1)].into())];
  out.extend(sorted.iter().cloned());
  Ok(Some(Expr::List(out.into())))
}

/// A simplified result is evaluated once more, as Wolfram evaluates the
/// value every built-in returns: a candidate assembled from parts can hold
/// factors that cancel (`(2 (1 + Sqrt[5]))/(1 + Sqrt[5])^2` is
/// `2/(1 + Sqrt[5])`). What that evaluation produces is simplified again,
/// so the answer does not depend on the form the input came in.
fn reevaluate_simplified(
  args: &[Expr],
  simplify: fn(&[Expr]) -> Result<Expr, InterpreterError>,
) -> Result<Expr, InterpreterError> {
  let evaluate =
    |e: Expr| crate::evaluator::evaluate_expr_to_expr(&e).unwrap_or(e);
  let working = args.first().and_then(working_precision);
  let simplify = |args: &[Expr]| {
    simplify(args)
      .map(|e| crate::functions::polynomial_ast::with_factored_arguments(&e))
  };
  let result = simplify(args)?;
  let evaluated = evaluate(result.clone());
  if crate::syntax::expr_to_string(&evaluated)
    == crate::syntax::expr_to_string(&result)
  {
    // (The value may be put together from nested products.)
    return Ok(at_working_precision(evaluated, working));
  }
  let mut again = args.to_vec();
  again[0] = evaluated;
  Ok(at_working_precision(evaluate(simplify(&again)?), working))
}

/// The precision `Simplify` works at for an expression whose numbers are all
/// arbitrary-precision: the lowest precision among them. `None` when the
/// expression has no arbitrary-precision number or has a machine number,
/// which makes the whole computation machine precision.
fn working_precision(expr: &Expr) -> Option<f64> {
  fn walk(expr: &Expr, min: &mut Option<f64>) -> bool {
    match expr {
      Expr::Real(_) => false,
      // `0``a` carries an accuracy, not a precision.
      Expr::BigFloat(digits, p) => {
        if digits
          .trim_start_matches('-')
          .chars()
          .any(|c| c.is_ascii_digit() && c != '0')
        {
          *min = Some(min.map_or(*p, |m| m.min(*p)));
        }
        true
      }
      _ => crate::syntax::expr_children(expr)
        .into_iter()
        .all(|child| walk(child, min)),
    }
  }
  let mut min = None;
  if walk(expr, &mut min) { min } else { None }
}

/// `Simplify` of arbitrary-precision input computes at the working precision
/// rather than tracking each coefficient's error: rearranging the terms
/// (expanding `a (1 - t)^2 + b (1 - t) t`) does not lose digits, so a
/// coefficient left small by cancellation still shows as many digits as the
/// input had (`5.845 t^2 - 0.1455 t + 3.711`, not `-0.15 t`).
fn at_working_precision(expr: Expr, working: Option<f64>) -> Expr {
  let Some(precision) = working else {
    return expr;
  };
  fn set(expr: &Expr, precision: f64) -> Expr {
    match expr {
      Expr::BigFloat(digits, p)
        if digits
          .trim_start_matches('-')
          .chars()
          .any(|c| c.is_ascii_digit() && c != '0') =>
      {
        Expr::BigFloat(digits.clone(), precision)
      }
      _ => crate::syntax::map_children(expr, &|child| set(child, precision)),
    }
  }
  set(&expr, precision)
}

/// The precision an NSolve call asks for, with the arguments that remain
/// once it is taken out. A machine precision asks for none.
fn nsolve_working_precision(args: &[Expr]) -> Option<(Vec<Expr>, Expr)> {
  let is_precision = |e: &Expr| match e {
    Expr::Integer(n) => *n > 0,
    Expr::Real(r) => *r > 0.0,
    _ => false,
  };
  let mut positional = Vec::with_capacity(args.len());
  let mut precision = None;
  for (i, a) in args.iter().enumerate() {
    match a {
      Expr::Rule {
        pattern,
        replacement,
      } if matches!(pattern.as_ref(), Expr::Identifier(n) if n == "WorkingPrecision") => {
        if is_precision(replacement) {
          precision = Some(replacement.as_ref().clone());
        }
      }
      e if i >= 1
        && i == args.len() - 1
        && i <= 3
        && is_precision(e)
        && !matches!(args.get(1), Some(Expr::Rule { .. })) =>
      {
        precision = Some(e.clone());
      }
      e => positional.push(e.clone()),
    }
  }
  precision.map(|p| (positional, p))
}

/// NSolve at precision `p`: the exact solutions numericized to `p` digits,
/// listed in the order of the machine-precision solutions they refine.
fn nsolve_at_precision(
  positional: &[Expr],
  p: Expr,
) -> Result<Expr, InterpreterError> {
  let machine = crate::functions::polynomial_ast::nsolve_ast(positional)?;
  // No solutions (`NSolve["abc", 2]`) or no solving: nothing to refine.
  if !matches!(&machine, Expr::List(sols) if !sols.is_empty()) {
    return Ok(machine);
  }
  // `NSolve[x, p]` solves `x == 0`, as the machine solver does.
  let mut positional = positional.to_vec();
  if let Some(eqs) =
    crate::functions::polynomial_ast::solve::equations_from_bare_polynomials(
      &positional[0],
    )
  {
    positional[0] = eqs;
  }
  let positional = positional.as_slice();
  let exact =
    crate::evaluator::evaluate_function_call_ast("Solve", positional)?;
  let Expr::List(exact_sols) = &exact else {
    return Ok(machine);
  };
  if crate::functions::math_ast::numeric_utils::expr_contains_head(
    &exact, "Solve",
  ) {
    return Ok(machine);
  }
  let refined = crate::evaluator::evaluate_function_call_ast(
    "N",
    &[Expr::List(exact_sols.clone()), p],
  )?;
  // A Root that N could not resolve (a complex root at arbitrary
  // precision) leaves the machine solutions.
  if crate::functions::math_ast::numeric_utils::expr_contains_head(
    &refined, "Root",
  ) {
    return Ok(machine);
  }
  let (Expr::List(machine_sols), Expr::List(refined_sols)) =
    (&machine, &refined)
  else {
    return Ok(refined);
  };
  let (machine_sols, refined_sols) =
    (machine_sols.clone(), refined_sols.clone());
  if machine_sols.len() != refined_sols.len() {
    return Ok(refined);
  }
  // Each solution as its values, in the order of its rules' variables.
  let values = |sol: &Expr| -> Option<Vec<(String, (f64, f64))>> {
    let Expr::List(rules) = sol else { return None };
    let mut out = Vec::with_capacity(rules.len());
    for r in rules {
      let Expr::Rule {
        pattern,
        replacement,
      } = r
      else {
        return None;
      };
      let z =
        crate::functions::list_helpers_ast::sorting::expr_to_complex_parts(
          replacement,
        )?;
      out.push((crate::syntax::expr_to_string(pattern), z));
    }
    out.sort_by(|a, b| a.0.cmp(&b.0));
    Some(out)
  };
  let distance = |a: &[(String, (f64, f64))], b: &[(String, (f64, f64))]| {
    a.iter()
      .zip(b)
      .map(|((_, (ar, ai)), (_, (br, bi)))| (ar - br).hypot(ai - bi))
      .sum::<f64>()
  };
  let mut pool: Vec<Option<(Vec<(String, (f64, f64))>, Expr)>> = Vec::new();
  for sol in &refined_sols {
    let Some(v) = values(sol) else {
      return Ok(refined);
    };
    pool.push(Some((v, sol.clone())));
  }
  let mut ordered = Vec::with_capacity(pool.len());
  for sol in &machine_sols {
    let Some(v) = values(sol) else {
      return Ok(refined);
    };
    let best = pool
      .iter()
      .enumerate()
      .filter_map(|(i, c)| c.as_ref().map(|(cv, _)| (i, distance(&v, cv))))
      .min_by(|a, b| a.1.total_cmp(&b.1))
      .map(|(i, _)| i);
    let Some(i) = best else {
      return Ok(refined);
    };
    ordered.push(pool[i].take().unwrap().1);
  }
  Ok(Expr::List(ordered.into()))
}

/// An equation, inequality, domain statement or truth value, or a logical
/// combination (or list) of them: what `Solve` takes as its system.
fn is_logical_system(e: &Expr) -> bool {
  match e {
    Expr::Comparison { .. } => true,
    Expr::Identifier(t) => t == "True" || t == "False",
    Expr::List(items) => items.iter().all(is_logical_system),
    Expr::BinaryOp {
      op: crate::syntax::BinaryOperator::And | crate::syntax::BinaryOperator::Or,
      left,
      right,
    } => is_logical_system(left) && is_logical_system(right),
    Expr::UnaryOp {
      op: crate::syntax::UnaryOperator::Not,
      operand,
    } => is_logical_system(operand),
    Expr::FunctionCall { name, args } => match name.as_str() {
      "Equal" | "Unequal" | "Less" | "Greater" | "LessEqual"
      | "GreaterEqual" | "Inequality" | "Element" | "NotElement" | "ForAll"
      | "Exists" => true,
      "And" | "Or" | "Not" | "Xor" | "Nand" | "Nor" | "Implies"
      | "Equivalent" => args.iter().all(is_logical_system),
      _ => false,
    },
    _ => false,
  }
}

/// Is a term where a condition is due: a number, a string, a symbol or an
/// arithmetic expression, or a combination of conditions with one of those?
fn is_no_condition(e: &Expr) -> bool {
  match e {
    Expr::Identifier(t) => t != "True" && t != "False",
    Expr::Integer(_)
    | Expr::BigInteger(_)
    | Expr::Real(_)
    | Expr::BigFloat(..)
    | Expr::String(_)
    | Expr::Constant(_) => true,
    Expr::List(items) => items.iter().any(is_no_condition),
    Expr::BinaryOp { op, left, right } => match op {
      crate::syntax::BinaryOperator::And
      | crate::syntax::BinaryOperator::Or => {
        is_no_condition(left) || is_no_condition(right)
      }
      _ => true,
    },
    Expr::FunctionCall { name, args } => match name.as_str() {
      "And" | "Or" | "Not" | "Xor" | "Nand" | "Nor" | "Implies"
      | "Equivalent" => args.iter().any(is_no_condition),
      "Plus" | "Times" | "Power" | "Rational" => true,
      _ if name.ends_with("Distribution") => true,
      // Relations, quantifiers and tests may hold; no other call does.
      _ => {
        !name.ends_with('Q')
          && !matches!(
            name.as_str(),
            "Equal"
              | "Unequal"
              | "SameQ"
              | "Less"
              | "LessEqual"
              | "Greater"
              | "GreaterEqual"
              | "Inequality"
              | "VectorLess"
              | "VectorLessEqual"
              | "VectorGreater"
              | "VectorGreaterEqual"
              | "Element"
              | "NotElement"
              | "Exists"
              | "ForAll"
              | "Divisible"
              | "RegionMember"
              | "ConditionalExpression"
              | "Piecewise"
              | "If"
              | "Which"
              | "Boole"
              | "Majority"
              | "BooleanFunction"
              | "BooleanCountingFunction"
              | "Positive"
              | "Negative"
              | "NonPositive"
              | "NonNegative"
          )
      }
    },
    _ => false,
  }
}

/// The integers where `left == right`, a polynomial equation in `x` (up to a
/// power of it) of a degree above 60 with at most 40 terms, in order.
fn sparse_integer_roots(
  left: &Expr,
  right: &Expr,
  x: &str,
) -> Option<Vec<Expr>> {
  use num_bigint::BigInt;
  let difference = minus2(left.clone(), right.clone());
  let mut terms: Vec<(BigInt, i128)> = Vec::new();
  for term in
    crate::functions::polynomial_ast::collect_additive_terms(&difference)
  {
    let (mut coefficient, mut degree) = (BigInt::from(1), 0_i128);
    for factor in
      crate::functions::polynomial_ast::collect_multiplicative_factors(&term)
    {
      let variable = |e: &Expr| matches!(e, Expr::Identifier(v) if v == x);
      match crate::functions::symbolic_sums::as_power(&factor) {
        _ if variable(&factor) => degree += 1,
        Some((base, Expr::Integer(n))) if variable(&base) => degree += n,
        _ => match &factor {
          Expr::Integer(c) => coefficient *= *c,
          Expr::BigInteger(c) => coefficient *= c,
          _ => return None,
        },
      }
    }
    match terms.iter_mut().find(|(_, d)| *d == degree) {
      Some((c, _)) => *c += coefficient,
      None => terms.push((coefficient, degree)),
    }
  }
  terms.retain(|(c, _)| *c != BigInt::from(0));
  terms.sort_by_key(|(_, degree)| *degree);
  let (last, lowest) = terms.first().cloned()?;
  let highest = terms.last()?.1 - lowest;
  if !(61..=1_000_000).contains(&highest) || terms.len() > 40 {
    return None;
  }
  let last = i128::try_from(&last).ok()?.unsigned_abs();
  if last > 1_000_000_000_000 {
    return None;
  }
  let divisors: Vec<i128> = (1..=last.isqrt())
    .filter(|d| last % d == 0)
    .flat_map(|d| [d as i128, (last / d) as i128])
    .collect();
  let mut roots: Vec<i128> = divisors
    .into_iter()
    .flat_map(|d| [-d, d])
    // (Modulo a prime first, which rules out nearly all.)
    .filter(|root| {
      const PRIME: i128 = (1 << 61) - 1;
      let modulus = BigInt::from(PRIME);
      let value: BigInt = terms
        .iter()
        .map(|(c, degree)| {
          c * BigInt::from(root.rem_euclid(PRIME))
            .modpow(&BigInt::from(degree - lowest), &modulus)
        })
        .sum();
      value % modulus == BigInt::from(0)
    })
    .filter(|root| {
      root.abs() < 2
        || highest < 100_000 && {
          let value: BigInt = terms
            .iter()
            .map(|(c, degree)| {
              c * BigInt::from(*root).pow((degree - lowest) as u32)
            })
            .sum();
          value == BigInt::from(0)
        }
    })
    .collect();
  if lowest > 0 {
    roots.push(0);
  }
  roots.sort_unstable();
  roots.dedup();
  Some(roots.into_iter().map(Expr::Integer).collect())
}

/// `statement` with each `Exists[v, c]` and `ForAll[v, c]` whose `v` is no
/// variable replaced by its condition `c`. `None` when there is none.
fn without_invalid_quantifiers(statement: &Expr) -> Option<Expr> {
  if let Expr::UnaryOp {
    op: crate::syntax::UnaryOperator::Not,
    operand,
  } = statement
  {
    return without_invalid_quantifiers(&call1("Not", (**operand).clone()));
  }
  let Expr::FunctionCall { name, args } = statement else {
    let found = std::cell::Cell::new(false);
    let plain = crate::syntax::map_children(statement, &|part| {
      without_invalid_quantifiers(part).map_or_else(
        || part.clone(),
        |plain| {
          found.set(true);
          plain
        },
      )
    });
    return found.get().then_some(plain);
  };
  let is_quantifier = |name: &str| matches!(name, "Exists" | "ForAll");
  if name == "Not"
    && let [
      Expr::FunctionCall {
        name: inner,
        args: parts,
      },
    ] = &args[..]
    && is_quantifier(inner)
    && let Some(plain) = without_invalid_quantifiers(&args[0])
  {
    // (Negated, it is the other quantifier.)
    crate::emit_message(&crate::syntax::format_message_with_expr(
      &format!(
        "{}::ivar: ",
        if inner == "Exists" {
          "ForAll"
        } else {
          "Exists"
        }
      ),
      &parts[0],
      " is not a valid variable.",
    ));
    return Some(call1("Not", plain));
  }
  if !is_quantifier(name) {
    if !matches!(name.as_str(), "And" | "Or" | "Not" | "Implies") {
      return None;
    }
    let plain: Vec<Option<Expr>> =
      args.iter().map(without_invalid_quantifiers).collect();
    return plain.iter().any(Option::is_some).then(|| {
      call(
        name,
        plain
          .into_iter()
          .zip(args.iter())
          .map(|(plain, part)| plain.unwrap_or_else(|| part.clone()))
          .collect(),
      )
    });
  }
  let no_variable = |v: &Expr| {
    crate::functions::predicate_ast::is_numeric_q(v)
      || matches!(
        v,
        Expr::String(_) | Expr::Comparison { .. } | Expr::BinaryOp { .. }
      )
      || matches!(v, Expr::FunctionCall { name, .. }
      if matches!(
        name.as_str(),
        "And" | "Or" | "Not" | "Plus" | "Times" | "Power"
      ))
  };
  let invalid = match args.first()? {
    Expr::List(items) => items.iter().any(no_variable),
    v => no_variable(v),
  };
  if !invalid || !(2..=3).contains(&args.len()) {
    return None;
  }
  let conditions = args[1..]
    .iter()
    .flat_map(|c| match c {
      Expr::List(items) => items.to_vec(),
      c => vec![c.clone()],
    })
    .collect();
  Some(call("And", conditions))
}

/// The domain and variable checks of `Reduce` and `Resolve`
/// (wolframscript-verified). A domain argument that is none (`Reduce[e, x,
/// Foo]`) is a variable to eliminate, with a warning; past the domain
/// position it is refused. A number or a string is no variable.
fn reduce_argument_checks(
  name: &str,
  args: &[Expr],
) -> Option<Result<Expr, InterpreterError>> {
  use crate::syntax::format_message_with_expr as with_expr;
  let positional: Vec<&Expr> = args
    .iter()
    .take_while(|a| !matches!(a, Expr::Rule { .. } | Expr::RuleDelayed { .. }))
    .collect();
  let is_domain = |e: &Expr, booleans: bool| {
    matches!(e, Expr::Identifier(d) if matches!(d.as_str(),
      "Complexes" | "Reals" | "Algebraics" | "Rationals" | "Integers"
        | "Primes" | "Automatic") || (booleans && d == "Booleans"))
  };
  let domains = |booleans: bool| {
    if booleans {
      "Complexes, Reals, Algebraics, Rationals, Integers, Primes, Booleans \
       or Automatic"
    } else {
      "Complexes, Reals, Algebraics, Rationals, Integers, Primes or Automatic"
    }
  };
  let bddom = |domain: &Expr, booleans: bool| {
    crate::emit_message(&with_expr(
      &format!("{name}::bddom: Value "),
      domain,
      &format!(" of the domain argument should be {}.", domains(booleans)),
    ));
    Some(Ok(unevaluated(name, args)))
  };
  // The domain position: Reduce[expr, vars, elims, dom] or the third
  // argument of Resolve.
  match (name, positional.as_slice()) {
    ("Reduce", [_, _, _, domain]) if !is_domain(domain, true) => {
      return bddom(domain, false);
    }
    ("Resolve", [_, _, domain]) if !is_domain(domain, true) => {
      return bddom(domain, true);
    }
    _ => {}
  }
  let no_variable = |v: &Expr| {
    crate::functions::predicate_ast::is_numeric_q(v)
      || matches!(v, Expr::String(_) | Expr::Comparison { .. })
      || matches!(v, Expr::FunctionCall { name, .. }
        if matches!(name.as_str(), "And" | "Or" | "Not"))
      || matches!(
        v,
        Expr::BinaryOp {
          op: crate::syntax::BinaryOperator::And
            | crate::syntax::BinaryOperator::Or,
          ..
        }
      )
  };
  let candidates = |e: &Expr| -> Vec<Expr> {
    match e {
      Expr::List(items) => items.to_vec(),
      other => vec![other.clone()],
    }
  };
  let mut variables: Vec<Expr> =
    positional.get(1).map_or_default(|v| candidates(v));
  if name == "Reduce"
    && let [_, _, third] = positional.as_slice()
    && !is_domain(third, true)
  {
    crate::emit_message(&with_expr(
      "Reduce::bdomv: Warning: ",
      third,
      " is not a valid domain specification. Assuming it is a variable to \
       eliminate.",
    ));
    variables.extend(candidates(third));
    if !variables.iter().any(no_variable) {
      // Nothing of it occurs: there is nothing to eliminate.
      if !crate::functions::polynomial_ast::contains_var(
        &args[0],
        &crate::syntax::expr_to_string(third),
      ) {
        return Some(crate::evaluator::evaluate_function_call_ast(
          name,
          &args[..2],
        ));
      }
      return Some(Ok(unevaluated(name, args)));
    }
  }
  if let Some(bad) = variables.iter().find(|v| no_variable(v)) {
    crate::emit_message(&with_expr(
      &format!("{name}::ivar: "),
      bad,
      " is not a valid variable.",
    ));
    return Some(Ok(unevaluated(name, args)));
  }
  if name == "Reduce" && !positional.is_empty() && is_no_condition(&args[0]) {
    let shown = match &args[0] {
      Expr::List(items) if items.len() == 1 => items[0].clone(),
      Expr::List(items) => Expr::FunctionCall {
        name: "And".to_string(),
        args: items.clone(),
      },
      other => other.clone(),
    };
    crate::emit_message(&with_expr(
      "Reduce::naqs: ",
      &shown,
      " is not a quantified system of equations and inequalities.",
    ));
    return Some(Ok(unevaluated(name, args)));
  }
  None
}

/// The assumptions among `assumption` (its conjuncts, or the elements of a
/// list of them) that are no condition — a symbol other than True or False,
/// or a call of a head that is no relation or connective — and so assert
/// themselves.
fn assumed_facts(assumption: &Expr) -> Vec<Expr> {
  let mut facts = Vec::new();
  fn walk(e: &Expr, facts: &mut Vec<Expr>) {
    match e {
      Expr::List(items) => items.iter().for_each(|i| walk(i, facts)),
      Expr::FunctionCall { name, args } if name == "And" => {
        args.iter().for_each(|a| walk(a, facts));
      }
      Expr::BinaryOp {
        op: crate::syntax::BinaryOperator::And,
        left,
        right,
      } => {
        walk(left, facts);
        walk(right, facts);
      }
      Expr::Identifier(name)
        if !matches!(name.as_str(), "True" | "False" | "Null") =>
      {
        facts.push(e.clone());
      }
      Expr::FunctionCall { name, .. }
        if !matches!(
          name.as_str(),
          "Equal"
            | "Unequal"
            | "Less"
            | "LessEqual"
            | "Greater"
            | "GreaterEqual"
            | "Inequality"
            | "Element"
            | "NotElement"
            | "Or"
            | "Not"
            | "Xor"
            | "Nand"
            | "Nor"
            | "Implies"
            | "Equivalent"
            | "SameQ"
            | "UnsameQ"
            | "Exists"
            | "ForAll"
            | "Distributed"
            | "Rational"
            | "Complex"
            | "DirectedInfinity"
        ) =>
      {
        facts.push(e.clone());
      }
      _ => {}
    }
  }
  walk(assumption, &mut facts);
  facts
}

/// Whether `part` occurs in `expr`, compared as written. (Only a node of
/// the same kind and head is rendered to compare.)
fn contains_subexpression(expr: &Expr, part: &Expr) -> bool {
  fn same(e: &Expr, part: &Expr, target: &str) -> bool {
    match (e, part) {
      (Expr::Identifier(a), Expr::Identifier(b)) => a == b,
      (
        Expr::FunctionCall { name: a, .. },
        Expr::FunctionCall { name: b, .. },
      ) if a == b => crate::syntax::expr_to_string(e) == target,
      _ => false,
    }
  }
  fn walk(e: &Expr, part: &Expr, target: &str) -> bool {
    if same(e, part, target) {
      return true;
    }
    let inner = |x: &Expr| walk(x, part, target);
    match e {
      Expr::FunctionCall { args, .. } => args.iter().any(inner),
      Expr::List(items) => items.iter().any(inner),
      Expr::BinaryOp { left, right, .. } => inner(left) || inner(right),
      Expr::UnaryOp { operand, .. } => inner(operand),
      Expr::Comparison { operands, .. } => operands.iter().any(inner),
      Expr::CurriedCall { func, args } => inner(func) || args.iter().any(inner),
      Expr::Rule {
        pattern,
        replacement,
      }
      | Expr::RuleDelayed {
        pattern,
        replacement,
      } => inner(pattern) || inner(replacement),
      _ => false,
    }
  }
  walk(expr, part, &crate::syntax::expr_to_string(part))
}

/// The number standing in an assumption argument, alone or as an element of
/// a list of assumptions: no condition, so not a well-formed assumption.
fn non_assumption(assumption: &Expr) -> Option<&Expr> {
  let number = crate::functions::predicate_ast::is_numeric_q;
  match assumption {
    Expr::List(items) => items.iter().find(|i| number(i)),
    other => number(other).then_some(other),
  }
}

/// `Reduce` writes the ends of the intervals that solve an inequality as
/// `Root` objects once they are of degree 3 or more: `x^4 < 2` holds between
/// `Root[-2 + #1^4 &, 1, 0]` and `Root[-2 + #1^4 &, 2, 0]`. Those that are
/// already in the question stay as they are.
fn radical_borders_as_roots(args: &[Expr], reduced: Expr) -> Expr {
  use crate::syntax::{ComparisonOp as Op, map_children};
  fn has_order(e: &Expr) -> bool {
    let here = match e {
      Expr::Comparison { operators, .. } => operators
        .iter()
        .any(|op| !matches!(op, Op::Equal | Op::SameQ)),
      Expr::FunctionCall { name, .. } => matches!(
        name.as_str(),
        "Less"
          | "LessEqual"
          | "Greater"
          | "GreaterEqual"
          | "Unequal"
          | "Inequality"
      ),
      _ => false,
    };
    here || crate::syntax::any_child(e, &mut has_order)
  }
  fn has_radical(e: &Expr) -> bool {
    crate::functions::integrate_kernels::as_power(e).is_some_and(
      |(_, exponent)| {
        matches!(&exponent, Expr::FunctionCall { name, .. }
          if name == "Rational")
      },
    ) || crate::functions::is_sqrt(e).is_some()
      || crate::syntax::any_child(e, &mut has_radical)
  }
  // (With an equation in the question the solutions keep their radicals.)
  if !has_order(&args[0]) || has_equation(&args[0]) {
    return reduced;
  }
  // The numbers under the roots of `e`.
  fn radicands(e: &Expr, out: &mut Vec<String>) {
    let base = match crate::functions::is_sqrt(e) {
      Some(base) => Some(base.clone()),
      None => crate::functions::integrate_kernels::as_power(e)
        .filter(|(_, exponent)| {
          matches!(exponent, Expr::FunctionCall { name, .. }
            if name == "Rational")
        })
        .map(|(base, _)| base.clone()),
    };
    if let Some(base) = base
      && crate::functions::predicate_ast::is_numeric_q(&base)
    {
      out.push(crate::syntax::expr_to_string(&base));
    }
    crate::syntax::any_child(e, |c| {
      radicands(c, out);
      false
    });
  }
  fn has_equation(e: &Expr) -> bool {
    matches!(e, Expr::Comparison { operators, .. }
      if operators.contains(&Op::Equal))
      || matches!(e, Expr::FunctionCall { name, .. } if name == "Equal")
      || crate::syntax::any_child(e, &mut has_equation)
  }
  let mut given = Vec::new();
  radicands(&args[0], &mut given);
  let as_root = |e: &Expr| -> Expr {
    if !has_radical(e)
      || !crate::functions::predicate_ast::is_numeric_q(e)
      || crate::syntax::contains_inexact(e)
      || {
        let mut own = Vec::new();
        radicands(e, &mut own);
        own.iter().any(|r| given.contains(r))
      }
    {
      return e.clone();
    }
    match crate::evaluator::evaluate_function_call_ast(
      "RootReduce",
      std::slice::from_ref(e),
    ) {
      Ok(ref root @ Expr::FunctionCall { ref name, .. }) if name == "Root" => {
        root.clone()
      }
      _ => e.clone(),
    }
  };
  fn rewrite(e: &Expr, as_root: &dyn Fn(&Expr) -> Expr) -> Expr {
    match e {
      Expr::Comparison {
        operands,
        operators,
      } => Expr::Comparison {
        operands: operands.iter().map(as_root).collect(),
        operators: operators.clone(),
      },
      Expr::FunctionCall { name, args } if name == "Inequality" => {
        call(name, args.iter().map(as_root).collect())
      }
      Expr::FunctionCall { name, .. } if name == "And" || name == "Or" => {
        map_children(e, &|c| rewrite(c, as_root))
      }
      Expr::BinaryOp { .. } => map_children(e, &|c| rewrite(c, as_root)),
      other => other.clone(),
    }
  }
  rewrite(&reduced, &as_root)
}

/// Reports `Solve::bdomv` for a third argument that is no list, and
/// `Solve::ivar` for the first item that is no variable. Is there one?
fn eliminates_invalid_variable(args: &[Expr]) -> bool {
  let head = crate::functions::polynomial_ast::solve::solver_head();
  reports_invalid_elimination(head, &args[2], has_domain(args))
}

/// Whether a domain follows the variables to eliminate.
fn has_domain(args: &[Expr]) -> bool {
  matches!(args.get(3), Some(Expr::Identifier(d)) if solve_domain_name(d))
}

/// Whether `e` consists of numbers, symbols and arithmetic.
fn is_plain_arithmetic(e: &Expr) -> bool {
  match e {
    Expr::FunctionCall { name, args } => {
      matches!(name.as_str(), "Plus" | "Times" | "Power" | "Rational")
        && args.iter().all(is_plain_arithmetic)
    }
    Expr::BinaryOp { left, right, .. } => {
      is_plain_arithmetic(left) && is_plain_arithmetic(right)
    }
    Expr::UnaryOp { operand, .. } => is_plain_arithmetic(operand),
    Expr::Integer(_)
    | Expr::BigInteger(_)
    | Expr::Real(_)
    | Expr::Identifier(_)
    | Expr::Constant(_) => true,
    _ => false,
  }
}

/// The first factor of `expr`, those below the fraction first, that has a
/// coefficient with a denominator divisible by `p`.
fn part_not_valid_modulo(expr: &Expr, p: i128) -> Option<Expr> {
  use crate::functions::polynomial_ast as pa;
  let mut parts: [Vec<Expr>; 2] = [Vec::new(), Vec::new()];
  for factor in pa::collect_multiplicative_factors(expr) {
    let (base, exponent) = pa::extract_base_and_exp(&factor);
    match exponent {
      Expr::Integer(n) if n < 0 => parts[0].push(base),
      Expr::Integer(_) => parts[1].push(base),
      _ => return None,
    }
  }
  let divisible = |e: &Expr| {
    crate::functions::math_ast::expr_to_rational(e)
      .is_some_and(|(_, d)| d % p == 0)
  };
  parts.into_iter().flatten().find(|part| {
    pa::collect_additive_terms(part).iter().any(|term| {
      pa::collect_multiplicative_factors(term)
        .iter()
        .any(divisible)
    })
  })
}

/// `NSolve[eqns, vars, v]` with a variable `v` to eliminate: reported, and
/// refused when it is one of the variables. `None` without `v` in `eqns`.
fn nsolve_eliminating(
  equations: &Expr,
  variables: &Expr,
  eliminated: &str,
) -> Option<Result<Expr, InterpreterError>> {
  let wanted = match variables {
    Expr::List(items) => items.to_vec(),
    one => vec![one.clone()],
  };
  let named = |v: &Expr| matches!(v, Expr::Identifier(v) if v == eliminated);
  let among = wanted.iter().any(named);
  if !among
    && !crate::evaluator::contexts::symbols_in(equations)
      .iter()
      .any(|s| s == eliminated)
  {
    return None;
  }
  crate::emit_message(&format!(
    "NSolve::bdomv: Warning: {eliminated} is not a valid domain \
     specification. Assuming it is a variable to eliminate."
  ));
  let eliminated = Expr::List(vec![id_expr(eliminated)].into());
  if among {
    crate::emit_message(&crate::syntax::format_message_slots(
      "NSolve::disj: Variable lists {} and {} should be disjoint.",
      &[&Expr::List(wanted.into()), &eliminated],
    ));
    return Some(Ok(unevaluated(
      "NSolve",
      &[
        equations.clone(),
        variables.clone(),
        wanted_back(&eliminated),
      ],
    )));
  }
  Some(crate::evaluator::evaluate_expr_to_expr(&call1(
    "N",
    call(
      "Solve",
      vec![equations.clone(), variables.clone(), eliminated],
    ),
  )))
}

/// The one element of a list.
fn wanted_back(list: &Expr) -> Expr {
  match list {
    Expr::List(items) if items.len() == 1 => items[0].clone(),
    other => other.clone(),
  }
}

/// `has_domain`: a domain follows, so `eliminated` can only be variables.
fn reports_invalid_elimination(
  head: &str,
  eliminated: &Expr,
  has_domain: bool,
) -> bool {
  let items = match eliminated {
    Expr::List(items) => &items[..],
    other if has_domain => std::slice::from_ref(other),
    other => {
      crate::emit_message(&crate::syntax::format_message_with_expr(
        &format!("{head}::bdomv: Warning: "),
        other,
        " is not a valid domain specification. Assuming it is a variable to eliminate.",
      ));
      std::slice::from_ref(other)
    }
  };
  let invalid = items.iter().find(|v| {
    matches!(v, Expr::Comparison { .. })
      || crate::functions::calculus_ast::is_invalid_variable(v)
  });
  if let Some(bad) = invalid {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      &format!("{head}::ivar: "),
      bad,
      " is not a valid variable.",
    ));
  }
  invalid.is_some()
}

/// The first nonreal number in `expr`, with all the numbers next to it in a
/// product: `2 I` in `2 I x`.
fn nonreal_subexpression(expr: &Expr) -> Option<Expr> {
  use crate::functions::predicate_ast::is_numeric_q;
  if !crate::functions::polynomial_ast::contains_var(expr, "I") {
    return None;
  }
  let nonreal = |e: &Expr| {
    crate::functions::math_ast::try_extract_complex_float(e)
      .is_some_and(|(_, im)| im != 0.0)
  };
  if is_numeric_q(expr) {
    return nonreal(expr).then(|| expr.clone());
  }
  let factors =
    crate::functions::polynomial_ast::collect_multiplicative_factors(expr);
  if factors.len() > 1 {
    let numbers: Vec<Expr> = factors
      .iter()
      .filter(|f| is_numeric_q(f))
      .cloned()
      .collect();
    if !numbers.is_empty() {
      let product =
        crate::evaluator::evaluate_expr_to_expr(&times(numbers)).ok()?;
      if nonreal(&product) {
        return Some(product);
      }
    }
    return factors.iter().find_map(nonreal_subexpression);
  }
  crate::syntax::expr_children(expr)
    .into_iter()
    .find_map(nonreal_subexpression)
}

/// `Reduce[p || q, vars]` where every alternative is about one variable and
/// not all about the same: `a^2 < 4 || x > 1` is `-2 < a < 2 || x > 1`.
fn reduce_separate_alternatives(
  args: &[Expr],
) -> Option<Result<Expr, InterpreterError>> {
  let Expr::FunctionCall { name, args: parts } = &args[0] else {
    return None;
  };
  if name != "Or" {
    return None;
  }
  let mut groups: Vec<(String, Vec<Expr>)> = Vec::new();
  for part in parts {
    let Ok(Expr::List(variables)) =
      &crate::evaluator::evaluate_function_call_ast(
        "Variables",
        &[Expr::List(
          crate::syntax::expr_children(part)
            .into_iter()
            .cloned()
            .collect(),
        )],
      )
    else {
      return None;
    };
    let [Expr::Identifier(variable)] = &variables[..] else {
      return None;
    };
    match groups.iter_mut().find(|(v, _)| v == variable) {
      Some((_, group)) => group.push(part.clone()),
      None => groups.push((variable.clone(), vec![part.clone()])),
    }
  }
  if groups.len() < 2 {
    return None;
  }
  let order: Vec<String> = match args.get(1) {
    Some(Expr::List(items)) => items
      .iter()
      .map(|v| match v {
        Expr::Identifier(v) => Some(v.clone()),
        _ => None,
      })
      .collect::<Option<_>>()?,
    Some(_) => return None,
    None => {
      let mut names: Vec<String> =
        groups.iter().map(|(v, _)| v.clone()).collect();
      names.sort();
      names
    }
  };
  if groups.iter().any(|(v, _)| !order.contains(v)) {
    return None;
  }
  let mut reduced = Vec::new();
  for variable in &order {
    let Some((_, group)) = groups.iter().find(|(v, _)| v == variable) else {
      continue;
    };
    let statement = if group.len() == 1 {
      group[0].clone()
    } else {
      unevaluated("Or", group)
    };
    let part = crate::quietly(|| {
      crate::evaluator::evaluate_function_call_ast(
        "Reduce",
        &[statement, id_expr(variable)],
      )
    })
    .ok()?;
    if crate::functions::dsolve_tools::mentions_head(&part, "Reduce") {
      return None;
    }
    reduced.push(part);
  }
  Some(crate::evaluator::evaluate_function_call_ast("Or", &reduced))
}

/// Whether `e` is a statement or a list that holds one.
fn holds_statement(e: &Expr) -> bool {
  match e {
    Expr::List(items) => items.iter().any(holds_statement),
    _ => is_statement(e),
  }
}

fn is_statement(e: &Expr) -> bool {
  matches!(
    e,
    Expr::Comparison { .. }
      | Expr::BinaryOp {
        op: crate::syntax::BinaryOperator::And
          | crate::syntax::BinaryOperator::Or,
        ..
      }
      | Expr::UnaryOp {
        op: crate::syntax::UnaryOperator::Not,
        ..
      }
  ) || matches!(e, Expr::FunctionCall { name, .. } if matches!(
    name.as_str(),
    "And" | "Or" | "Not" | "Equal" | "Unequal" | "Less" | "LessEqual"
      | "Greater" | "GreaterEqual" | "Inequality"
  ))
}

/// `e` with `True` for its statements, also in lists.
fn with_statements_true(e: &Expr) -> Expr {
  match e {
    Expr::List(items) => Expr::List(
      items
        .iter()
        .map(with_statements_true)
        .collect::<Vec<_>>()
        .into(),
    ),
    _ if is_statement(e) => id_expr("True"),
    _ => e.clone(),
  }
}

/// A product with a sum over roots or symbolic powers, `(a + 1/Sqrt[x])/y`,
/// as one fraction. `None` for anything else.
fn over_roots_and_powers(e: &Expr) -> Option<Expr> {
  use crate::functions::polynomial_ast::{
    collect_additive_terms, collect_multiplicative_factors,
  };
  use crate::functions::symbolic_sums::as_power;
  let factors = collect_multiplicative_factors(e);
  let (numerator, denominator) =
    crate::functions::polynomial_ast::together::extract_num_den(e);
  if factors.len() < 2 && matches!(denominator, Expr::Integer(1)) {
    return None;
  }
  let divides = |factor: &Expr| {
    as_power(factor).is_some_and(|(base, exponent)| {
      !crate::functions::predicate_ast::is_numeric_q(&base)
        && !matches!(exponent, Expr::Integer(_))
        && crate::functions::math_ast::expr_to_rational(&exponent)
          .is_some_and(|(n, _)| n < 0)
        || !crate::functions::predicate_ast::is_numeric_q(&exponent)
          && collect_multiplicative_factors(&exponent).iter().any(|f| {
            crate::functions::math_ast::try_eval_to_f64(f)
              .is_some_and(|v| v < 0.0)
          })
    })
  };
  let sums_over = collect_multiplicative_factors(&numerator).iter().any(|f| {
    let terms = collect_additive_terms(f);
    terms.len() > 1
      && terms
        .iter()
        .any(|t| collect_multiplicative_factors(t).iter().any(divides))
  });
  sums_over
    .then(|| {
      crate::functions::polynomial_ast::together_ast(std::slice::from_ref(e))
        .ok()
    })
    .flatten()
}
