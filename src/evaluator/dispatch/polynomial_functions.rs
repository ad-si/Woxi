use super::*;
use crate::functions::math_ast::rat_reduce;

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
  // The numerical optimizers read `{x, a, b}` as the one variable `x`
  // searched over [a, b], as `{{x, a, b}}`.
  if args.len() == 2
    && matches!(
      name,
      "NMinimize"
        | "NMaximize"
        | "NMinValue"
        | "NMaxValue"
        | "NArgMin"
        | "NArgMax"
    )
    && let Expr::List(items) = &args[1]
    && let [Expr::Identifier(_), a, b] = items.as_slice()
    && crate::functions::predicate_ast::is_numeric_q(a)
    && crate::functions::predicate_ast::is_numeric_q(b)
  {
    return std::borrow::Cow::Owned(vec![
      args[0].clone(),
      Expr::List(vec![args[1].clone()].into()),
    ]);
  }
  std::borrow::Cow::Borrowed(args)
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
  if invalid.is_some() {
    return None;
  }
  let constraints = optimization_constraints(name, args);
  let bad = constraints.iter().find(|c| !is_valid_constraint(c))?;
  // The exact optimizers name the whole constraint as written
  // (`x > 1 && f`), not the part of it that is bad.
  let written = match args.first() {
    Some(Expr::List(items)) if exact => items
      .iter()
      .skip(1)
      .find(|c| !is_valid_constraint(c))
      .cloned(),
    _ => None,
  };
  let bad = written.as_ref().unwrap_or(bad);
  if numerical {
    let sorted = crate::evaluator::evaluate_function_call_ast(
      "Sort",
      &[Expr::List(constraints.clone().into())],
    )
    .unwrap_or_else(|_| Expr::List(constraints.clone().into()));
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
/// selects under `head` in place of `Maximize`/`Minimize`.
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
      let renamed = ["Maximize::", "Minimize::"]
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
  if zero {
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

pub(crate) fn reject_search_spec(name: &str, args: &[Expr]) -> Option<Expr> {
  let mut repeats = 1;
  let message = find_search_spec_message(name, args, &mut repeats)?;
  for _ in 0..repeats {
    crate::emit_message(&message);
  }
  Some(unevaluated(name, args))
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
        } else if !root && items.len() == 1 && !is_var(&items[0]) {
          return Some(fdssnv(&items[0]));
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
          if !root
            && names_variable
            && (!is_var(&items[0]) || system_call(&items[0])) =>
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
        other => return Some(fdssnv(other)),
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
    let first = two_starts(&specs[0]);
    if let Some(odd) = specs.iter().find(|s| two_starts(s) != first) {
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
    _ => Vec::new(),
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
    // `{x, y}` names two variables for the optimizers; a start that is no
    // variable (`{x, -Infinity}`), or any value of a longer spec, is
    // checked.
    let checked = no_variable
      || root
      || items.len() >= 3
      || (items.len() == 2
        && !is_var(&items[1])
        // (Any non-numeric symbol counts, `Infinity` included.)
        && (!matches!(items[1], Expr::Identifier(_))
          || crate::functions::predicate_ast::is_numeric_q(&items[1])));
    if checked && let Some(bad) = starts.iter().find(|v| !numeric(v)) {
      *repeats = if no_variable { 1 } else { 4 };
      return Some(crate::syntax::format_message_pieces(&[
        crate::syntax::MessagePiece::Text(format!("{name}::srect: Value ")),
        crate::syntax::MessagePiece::Expr(bad),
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

pub fn dispatch_polynomial_functions(
  name: &str,
  args: &[Expr],
) -> Option<Result<Expr, InterpreterError>> {
  let args = &*strip_default_domain(name, args);
  if let Some(result) = reject_invalid_constraints(name, args) {
    return Some(result);
  }
  match name {
    "HornerForm" if args.len() == 1 || args.len() == 2 => {
      return Some(crate::functions::polynomial_ast::horner_form_ast(args));
    }
    "Distribute" if !args.is_empty() && args.len() <= 5 => {
      return Some(distribute_ast(args));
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
    "PolynomialReduce" if args.len() == 3 => {
      return Some(crate::functions::polynomial_ast::polynomial_reduce_ast(
        args,
      ));
    }
    "PolynomialExtendedGCD" if args.len() >= 3 => {
      return Some(
        crate::functions::polynomial_ast::polynomial_extended_gcd_ast(args),
      );
    }
    "Expand" if args.len() == 1 || args.len() == 2 => {
      return Some(crate::functions::polynomial_ast::expand_ast(args));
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
    "Factor" if args.len() == 1 || args.len() == 2 => {
      return Some(crate::functions::polynomial_ast::factor_builtin_ast(args));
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
      return Some(crate::functions::polynomial_ast::factor_terms_list_ast(
        args,
      ));
    }
    "FactorTerms" if !args.is_empty() && args.len() <= 2 => {
      return Some(crate::functions::polynomial_ast::factor_terms_ast(args));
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
      // PrimitivePolynomialQ[poly, p] with a bare prime modulus p.
      if let Some(p) = expr_to_i128(&args[1]) {
        return Some(
          match crate::functions::polynomial_ast::primitive_polynomial_q_modulus(
            &args[0], p,
          ) {
            Ok(Some(result)) => Ok(result),
            Ok(None) => Ok(unevaluated("PrimitivePolynomialQ", args)),
            Err(e) => Err(e),
          },
        );
      }
      return Some(Ok(unevaluated("PrimitivePolynomialQ", args)));
    }
    // A number among the assumptions is no assumption: it is reported and
    // left out (`Simplify[x, 2]` is `x`).
    "Simplify" | "FullSimplify" | "Refine"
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
        && facts.iter().any(|f| contains_subexpression(&args[0], f)) =>
    {
      let rules: Vec<Expr> = facts
        .into_iter()
        .map(|fact| Expr::Rule {
          pattern: Box::new(fact),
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
    "PolynomialQ" if !args.is_empty() && args.len() <= 2 => {
      return Some(crate::functions::polynomial_ast::polynomial_q_ast(args));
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
      // A number is no domain and no variable to eliminate either: after
      // bdomv, the first number among the variables is ivar.
      if let Some(d) = args.get(2)
        && crate::functions::predicate_ast::is_numeric_q(d)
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
          .find(|v| crate::functions::predicate_ast::is_numeric_q(v))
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
      if let Some(d) = positional.get(2).and_then(|e| match e {
        Expr::Identifier(d) => Some(d.clone()),
        _ => None,
      }) && !solve_domain_name(&d)
      {
        crate::emit_message(&format!(
          "{}::bdomv: Warning: {d} is not a valid domain specification. Assuming it is a variable to eliminate.",
          crate::functions::polynomial_ast::solve::solver_head()
        ));
        if crate::syntax::expr_to_string(&positional[0])
          .split(|c: char| !(c.is_alphanumeric() || c == '$' || c == '`'))
          .any(|tok| tok == d)
        {
          positional[2] = Expr::List(vec![Expr::Identifier(d)].into());
        } else {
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
      // A Solve that stays unevaluated is returned as it was called,
      // `WorkingPrecision` option included.
      if precision.is_some()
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
          Expr::List(items) => Expr::FunctionCall {
            name: "And".into(),
            args: items.clone(),
          },
          other => other.clone(),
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
      // 1-arg Solve[eqns] auto-detects the variables.
      return Some(crate::functions::polynomial_ast::solve_ast(args).map(
        |solved| {
          crate::functions::polynomial_ast::inverse_ranges::restrict_to_inverse_range(
            args, solved,
          )
        },
      ));
    }
    "SolveValues" if args.len() == 2 || args.len() == 3 => {
      return Some(crate::functions::polynomial_ast::solve_values_ast(args));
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
      return Some(crate::functions::polynomial_ast::nsolve_ast(args));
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
    "NRoots" if args.len() == 2 => {
      return Some(crate::functions::polynomial_ast::nroots_ast(args));
    }
    // `Root[Function[x, f], k]` is `Root[f /. x -> #1 &, k]`.
    "Root"
      if (1..=3).contains(&args.len())
        && let Expr::NamedFunction { params, body, .. } = &args[0]
        && params.len() == 1 =>
    {
      let mut new_args = args.to_vec();
      new_args[0] = Expr::Function {
        body: Box::new(crate::syntax::substitute_variable(
          body,
          &params[0],
          &Expr::Slot(1),
        )),
      };
      return Some(crate::functions::polynomial_ast::root_ast(&new_args));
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
        && !matches!(
          replacement.as_ref(),
          Expr::List(_) | Expr::Identifier(_)
        ) =>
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
      // Evaluates to an exact power-sum value for polynomial f with numeric
      // coefficients and polynomial form; otherwise returns unevaluated.
      return Some(crate::functions::polynomial_ast::root_sum_ast(args));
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
    "Reduce" if args.len() == 3 => {
      // Reduce[expr, vars, Modulus -> n]: brute-force enumerate
      // solutions in Z/nZ. Falls through to the generic reduce_ast
      // when the third arg isn't a Modulus rule.
      if let Some(result) = try_reduce_modulus(&args[0], &args[1], &args[2]) {
        return Some(Ok(result));
      }
      return Some(crate::functions::polynomial_ast::reduce_ast(args));
    }
    // `Reduce[expr]` names no variables and eliminates all of them.
    "Reduce" if args.len() == 1 || args.len() == 2 => {
      return Some(crate::functions::polynomial_ast::reduce_ast(args));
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
        && let Some(rejected) = reject_search_spec(name, args) =>
    {
      return Some(Ok(rejected));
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
    "Minimize" | "Maximize"
      if args.len() == 2
        && matches!(
          &args[0],
          Expr::List(items) if items.len() == 2
        )
        && matches!(
          &args[1],
          Expr::List(items) if items.len() == 2
            && items.iter().all(|v| matches!(v, Expr::Identifier(_)))
        ) =>
    {
      if let Some(result) = try_constrained_linear_disk_symbolic(name, args) {
        return Some(Ok(result));
      }
      return Some(minimize_or_numeric_fallback(args, name == "Maximize"));
    }
    "LinearOptimization" if (2..=3).contains(&args.len()) => {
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
      let opt_name = if maximize { "Maximize" } else { "Minimize" };
      // Of the optimizer's messages only a bad variable is reported
      // (`MaxValue::ivar`).
      let renamed = optimizer_messages_as(name, |m| m.contains("::ivar:"));
      let optimized = renamed.run(|| if args.len() == 2
        && matches!(&args[0], Expr::List(items) if items.len() == 2)
        && matches!(
          &args[1],
          Expr::List(items) if items.len() == 2
            && items.iter().all(|v| matches!(v, Expr::Identifier(_)))
        ) {
        if let Some(result) =
          try_constrained_linear_disk_symbolic(opt_name, args)
        {
          Ok(result)
        } else {
          crate::functions::polynomial_ast::minimize_ast(args, maximize)
        }
      } else {
        crate::functions::polynomial_ast::minimize_ast(args, maximize)
      });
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
      // Reuse the exact optimizer used by Maximize/Minimize. For the
      // constrained `{f, cons}, {v1, v2}` form, the same closed-form
      // disk/linear path that Maximize uses is tried first.
      let opt_name = if maximize { "Maximize" } else { "Minimize" };
      let optimized = renamed.run(|| if args.len() == 2
        && matches!(&args[0], Expr::List(items) if items.len() == 2)
        && matches!(
          &args[1],
          Expr::List(items) if items.len() == 2
            && items.iter().all(|v| matches!(v, Expr::Identifier(_)))
        ) {
        if let Some(result) =
          try_constrained_linear_disk_symbolic(opt_name, args)
        {
          Ok(result)
        } else {
          crate::functions::polynomial_ast::minimize_ast(args, maximize)
        }
      } else {
        crate::functions::polynomial_ast::minimize_ast(args, maximize)
      });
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
    // NMaxValue/NMinValue/NArgMax/NArgMin/FindArgMax/FindArgMin with a
    // constrained form: `{f, cons}, {v1, v2}`. Currently only the
    // closed-form case "linear objective on a unit-disk-like quadratic
    // constraint" is recognized; other inputs fall through.
    "NMaxValue" | "NMinValue" | "NArgMax" | "NArgMin" | "FindArgMax"
    | "FindArgMin"
      if args.len() == 2
        && matches!(
          &args[0],
          Expr::List(items) if items.len() == 2
        )
        && matches!(
          &args[1],
          Expr::List(items) if items.len() == 2
            && items.iter().all(|v| matches!(v, Expr::Identifier(_)))
        ) =>
    {
      if let Some(result) = try_constrained_linear_disk(name, args) {
        return Some(Ok(result));
      }
      if matches!(name, "NArgMax" | "NArgMin" | "FindArgMax" | "FindArgMin")
        && let Some(result) = numeric_arg_extremum(name, args)
      {
        return Some(Ok(result));
      }
      if matches!(name, "NMaxValue" | "NMinValue")
        && let Some(value) = numeric_optimum_value(name, args)
      {
        return Some(Ok(value));
      }
    }
    // Single-variable constrained arg-optimization: `NArgMax[{f, cons}, x]`.
    // Return the *location* of the optimum (as a machine real), mirroring the
    // value-returning NMaxValue/NMinValue path. `ArgMax`/`ArgMin` handle the
    // exact case; this numeric sweep covers objectives (e.g. transcendental)
    // that the exact optimizer leaves unevaluated.
    "NArgMax" | "NArgMin"
      if args.len() == 2
        && matches!(&args[0], Expr::List(items) if items.len() == 2)
        && matches!(&args[1], Expr::Identifier(_)) =>
    {
      let maximize = name == "NArgMax";
      if let (Expr::List(items), Expr::Identifier(var)) = (&args[0], &args[1])
        && let Some((arg, _)) =
          try_bounded_1d_extremum(&items[0], &items[1], var, maximize)
      {
        return Some(Ok(Expr::Real(arg)));
      }
      if let Some(result) = numeric_arg_extremum(name, args) {
        return Some(Ok(result));
      }
    }
    // NArgMin/NArgMax in general: solve the (possibly constrained) problem
    // and report where the optimum sits. The closed-form arms above have
    // already had their chance.
    "NArgMin" | "NArgMax" if args.len() == 2 => {
      return numeric_arg_extremum(name, args).map(Ok);
    }
    // A list of variables (or of variables with their search regions) is
    // the NMinimize problem, whose optimum value this is.
    "NMinValue" | "NMaxValue"
      if args.len() == 2 && matches!(&args[1], Expr::List(_)) =>
    {
      if let Some(value) = numeric_optimum_value(name, args) {
        return Some(Ok(value));
      }
    }
    "NMinValue" if args.len() == 2 => {
      // NMinValue[f, x] => calls FindMinimum[f, {x, 0}] and extracts the value
      if let Expr::Identifier(var) = &args[1] {
        // Constrained form `NMinValue[{f, cons}, x]`: minimize f over the
        // interval that `cons` (e.g. `0 <= x <= 20`) bounds x to.
        if let Expr::List(items) = &args[0]
          && items.len() == 2
          && let Some((_, v)) =
            try_bounded_1d_extremum(&items[0], &items[1], var, false)
        {
          return Some(Ok(Expr::Real(v)));
        }
        let find_args = vec![
          args[0].clone(),
          Expr::List(
            vec![Expr::Identifier(var.clone()), Expr::Integer(0)].into(),
          ),
        ];
        if let Ok(Expr::List(ref result)) =
          crate::functions::polynomial_ast::find_minimum_ast(&find_args, false)
          && !result.is_empty()
        {
          return Some(Ok(result[0].clone()));
        }
      }
    }
    "NMaxValue" if args.len() == 2 => {
      if let Expr::Identifier(var) = &args[1] {
        if let Expr::List(items) = &args[0]
          && items.len() == 2
          && let Some((_, v)) =
            try_bounded_1d_extremum(&items[0], &items[1], var, true)
        {
          return Some(Ok(Expr::Real(v)));
        }
        let find_args = vec![
          args[0].clone(),
          Expr::List(
            vec![Expr::Identifier(var.clone()), Expr::Integer(0)].into(),
          ),
        ];
        if let Ok(Expr::List(ref result)) =
          crate::functions::polynomial_ast::find_minimum_ast(&find_args, true)
          && !result.is_empty()
        {
          return Some(Ok(result[0].clone()));
        }
      }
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
        crate::evaluator::evaluate_function_call_ast(name, std::slice::from_ref(t))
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
      return Some(crate::functions::polynomial_ast::cancel_ast(args));
    }
    "Collect" if args.len() == 2 || args.len() == 3 => {
      return Some(crate::functions::polynomial_ast::collect_ast(args));
    }
    "Together" if args.len() == 1 || args.len() == 2 => {
      return Some(crate::functions::polynomial_ast::together_ast(args));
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
      return Some(crate::functions::polynomial_ast::apart_ast(args));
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

  // Collect variable names: either a single Identifier or a list of them.
  let var_names: Vec<String> = match vars {
    Expr::Identifier(s) => vec![s.clone()],
    Expr::List(items) => {
      let mut v = Vec::with_capacity(items.len());
      for it in items {
        match it {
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

/// Extract the numeric interval `[lo, hi]` that a constraint bounds `var` to,
/// for the single-variable forms used by `NMinValue[{f, cons}, x]`. Handles
/// chained `lo <= x <= hi` (parsed as `LessEqual[lo, x, hi]`), its strict and
/// reversed variants, and `And`-joined one-sided bounds. Returns `None` when
/// the constraint does not resolve to a finite interval in `var`.
fn constraint_interval(cons: &Expr, var: &str) -> Option<(f64, f64)> {
  let is_var = |e: &Expr| matches!(e, Expr::Identifier(s) if s == var);
  let num = |e: &Expr| crate::functions::math_ast::try_eval_to_f64(e);
  let mut lo: Option<f64> = None;
  let mut hi: Option<f64> = None;
  // Fold a single relation into the running (lo, hi) bounds. `flip` swaps the
  // comparison direction so `>=`/`>` reuse the `<=`/`<` logic.
  let mut apply = |a: &Expr, b: &Expr| {
    // a <= b (or a < b): if a is var, b bounds it above; if b is var, a bounds
    // it below.
    if is_var(a)
      && let Some(v) = num(b)
    {
      hi = Some(hi.map_or(v, |h: f64| h.min(v)));
    } else if is_var(b)
      && let Some(v) = num(a)
    {
      lo = Some(lo.map_or(v, |l: f64| l.max(v)));
    }
  };
  fn collect(cons: &Expr, apply: &mut impl FnMut(&Expr, &Expr)) -> bool {
    match cons {
      Expr::FunctionCall { name, args }
        if matches!(name.as_str(), "LessEqual" | "Less") =>
      {
        // Chain a1 <= a2 <= … <= an: each adjacent pair is a relation.
        for w in args.windows(2) {
          apply(&w[0], &w[1]);
        }
        true
      }
      Expr::FunctionCall { name, args }
        if matches!(name.as_str(), "GreaterEqual" | "Greater") =>
      {
        // a1 >= a2 >= … : reverse each pair into the `<=` orientation.
        for w in args.windows(2) {
          apply(&w[1], &w[0]);
        }
        true
      }
      Expr::FunctionCall { name, args } if name == "And" => {
        args.iter().all(|c| collect(c, apply))
      }
      // Chained comparisons parse to `Expr::Comparison` rather than a
      // LessEqual/Greater FunctionCall (e.g. `0 <= x <= 20`).
      Expr::Comparison {
        operands,
        operators,
      } => {
        let mut ok = true;
        for (i, op) in operators.iter().enumerate() {
          match op {
            ComparisonOp::LessEqual | ComparisonOp::Less => {
              apply(&operands[i], &operands[i + 1]);
            }
            ComparisonOp::GreaterEqual | ComparisonOp::Greater => {
              apply(&operands[i + 1], &operands[i]);
            }
            _ => ok = false,
          }
        }
        ok
      }
      _ => false,
    }
  }
  if !collect(cons, &mut apply) {
    return None;
  }
  match (lo, hi) {
    (Some(l), Some(h)) if l < h => Some((l, h)),
    _ => None,
  }
}

/// Minimize (or maximize) a one-variable objective `obj` over the interval
/// that `cons` bounds `var` to. Used for `NMinValue[{f, a <= x <= b}, x]` and
/// `NMaxValue`. The objective may be non-convex/oscillatory, so a dense sweep
/// locates the global basin and a golden-section search refines the best
/// point. Returns `None` if the constraint has no finite interval or the
/// objective can't be evaluated numerically.
/// Optimize a 1-D objective `obj` over the interval that `cons` bounds `var`
/// to, by a dense sweep plus golden-section refinement. Returns
/// `(argument, value)` — the location of the optimum and the (correctly
/// oriented) optimal value.
fn try_bounded_1d_extremum(
  obj: &Expr,
  cons: &Expr,
  var: &str,
  maximize: bool,
) -> Option<(f64, f64)> {
  let (lo, hi) = constraint_interval(cons, var)?;
  // Evaluate the objective at a point, returning it oriented so we always
  // minimize (negate when maximizing).
  let eval = |x: f64| -> Option<f64> {
    let sub = crate::syntax::substitute_variable(obj, var, &Expr::Real(x));
    let v = crate::functions::math_ast::try_eval_to_f64(
      &crate::evaluator::evaluate_expr_to_expr(&sub).ok()?,
    )?;
    if v.is_finite() {
      Some(if maximize { -v } else { v })
    } else {
      None
    }
  };
  // Dense sweep to find the global basin.
  const SWEEP: usize = 4000;
  let mut best_x = lo;
  let mut best_v = f64::INFINITY;
  let mut any = false;
  for i in 0..=SWEEP {
    let x = lo + (hi - lo) * (i as f64) / (SWEEP as f64);
    if let Some(v) = eval(x) {
      any = true;
      if v < best_v {
        best_v = v;
        best_x = x;
      }
    }
  }
  if !any {
    return None;
  }
  // Golden-section refine within one sweep step either side of the best point.
  let step = (hi - lo) / (SWEEP as f64);
  let mut a = (best_x - step).max(lo);
  let mut b = (best_x + step).min(hi);
  const INV_PHI: f64 = 0.618_033_988_749_895;
  let mut c = b - (b - a) * INV_PHI;
  let mut d = a + (b - a) * INV_PHI;
  let mut fc = eval(c).unwrap_or(best_v);
  let mut fd = eval(d).unwrap_or(best_v);
  for _ in 0..100 {
    if (b - a).abs() < 1e-12 {
      break;
    }
    if fc < fd {
      b = d;
      d = c;
      fd = fc;
      c = b - (b - a) * INV_PHI;
      fc = eval(c).unwrap_or(best_v);
    } else {
      a = c;
      c = d;
      fc = fd;
      d = a + (b - a) * INV_PHI;
      fd = eval(d).unwrap_or(best_v);
    }
  }
  // Pick the smallest of the three tracked points, keeping its location.
  let mut refined_v = best_v;
  let mut refined_x = best_x;
  if fc < refined_v {
    refined_v = fc;
    refined_x = c;
  }
  if fd < refined_v {
    refined_v = fd;
    refined_x = d;
  }
  let value = if maximize { -refined_v } else { refined_v };
  Some((refined_x, value))
}

///   * f is linear in v1, v2 with numeric coefficients,
///   * cons is `v1^2 + v2^2 op R^2` (with op being `LessEqual`, `Less`,
///     `GreaterEqual`, `Greater`, or `Equal`),
///     returning the optimum value or argument depending on `name`. Linear
///     objective on a disk has the closed form `R * sqrt(a^2 + b^2)`.
fn try_constrained_linear_disk(name: &str, args: &[Expr]) -> Option<Expr> {
  let (f, cons) = match &args[0] {
    Expr::List(items) if items.len() == 2 => (&items[0], &items[1]),
    _ => return None,
  };
  let (v1, v2) = match &args[1] {
    Expr::List(items) if items.len() == 2 => match (&items[0], &items[1]) {
      (Expr::Identifier(a), Expr::Identifier(b)) => (a.clone(), b.clone()),
      _ => return None,
    },
    _ => return None,
  };

  // Linearity check: f must have zero second partial derivatives in v1, v2.
  // Coefficients: a = ∂f/∂v1|origin, b = ∂f/∂v2|origin.
  let zero_at = |expr: &Expr| -> Option<f64> {
    let with_v1 =
      crate::syntax::substitute_variable(expr, &v1, &Expr::Integer(0));
    let with_v2 =
      crate::syntax::substitute_variable(&with_v1, &v2, &Expr::Integer(0));
    let evaluated = crate::evaluator::evaluate_expr_to_expr(&with_v2).ok()?;
    crate::functions::math_ast::expr_to_f64(&evaluated)
  };
  let diff = |expr: &Expr, var: &str| -> Option<Expr> {
    crate::functions::calculus_ast::differentiate_expr(expr, var).ok()
  };
  let df_dv1 = diff(f, &v1)?;
  let df_dv2 = diff(f, &v2)?;
  let d2f_dv1 = diff(&df_dv1, &v1)?;
  let d2f_dv2 = diff(&df_dv2, &v2)?;
  let d2f_mixed = diff(&df_dv1, &v2)?;
  if zero_at(&d2f_dv1)? != 0.0
    || zero_at(&d2f_dv2)? != 0.0
    || zero_at(&d2f_mixed)? != 0.0
  {
    return None;
  }
  let a = zero_at(&df_dv1)?;
  let b = zero_at(&df_dv2)?;
  let c0 = zero_at(f)?;

  // Constraint must be `g op c` where g = v1^2 + v2^2 (plus possible
  // linear/constant term we leave out for now) and c is a real number.
  let (g_expr, c_val) = match cons {
    Expr::Comparison {
      operands,
      operators,
    } if operands.len() == 2
      && operators.len() == 1
      && matches!(
        operators[0],
        ComparisonOp::LessEqual
          | ComparisonOp::Less
          | ComparisonOp::GreaterEqual
          | ComparisonOp::Greater
          | ComparisonOp::Equal
      ) =>
    {
      let c = crate::functions::math_ast::expr_to_f64(&operands[1])?;
      (operands[0].clone(), c)
    }
    Expr::FunctionCall {
      name: cn,
      args: cargs,
    } if matches!(
      cn.as_str(),
      "LessEqual" | "Less" | "GreaterEqual" | "Greater" | "Equal"
    ) && cargs.len() == 2 =>
    {
      let c = crate::functions::math_ast::expr_to_f64(&cargs[1])?;
      (cargs[0].clone(), c)
    }
    _ => return None,
  };
  // Quadratic form: ∂²g/∂v1² = 2, ∂²g/∂v2² = 2, mixed = 0,
  // and g(0,0) = 0, ∂g/∂v1(0,0) = 0, ∂g/∂v2(0,0) = 0.
  let dg_dv1 = diff(&g_expr, &v1)?;
  let dg_dv2 = diff(&g_expr, &v2)?;
  let d2g_dv1 = diff(&dg_dv1, &v1)?;
  let d2g_dv2 = diff(&dg_dv2, &v2)?;
  let d2g_mixed = diff(&dg_dv1, &v2)?;
  if zero_at(&d2g_dv1)? != 2.0
    || zero_at(&d2g_dv2)? != 2.0
    || zero_at(&d2g_mixed)? != 0.0
    || zero_at(&dg_dv1)? != 0.0
    || zero_at(&dg_dv2)? != 0.0
    || zero_at(&g_expr)? != 0.0
  {
    return None;
  }

  // c_val is the upper (or lower) bound on g, equal to R^2.
  if c_val < 0.0 {
    return None;
  }
  let radius = c_val.sqrt();
  let norm = (a * a + b * b).sqrt();
  if norm == 0.0 {
    // Constant objective: every feasible point is optimal; return c0 or {0, 0}.
    return Some(match name {
      "NMaxValue" | "NMinValue" => Expr::Real(c0),
      _ => Expr::List(vec![Expr::Real(0.0), Expr::Real(0.0)].into()),
    });
  }
  let max_val = c0 + radius * norm;
  let min_val = c0 - radius * norm;
  let max_pt = (radius * a / norm, radius * b / norm);
  let min_pt = (-max_pt.0, -max_pt.1);

  let result = match name {
    "NMaxValue" => Expr::Real(max_val),
    "NMinValue" => Expr::Real(min_val),
    "NArgMax" | "FindArgMax" => {
      Expr::List(vec![Expr::Real(max_pt.0), Expr::Real(max_pt.1)].into())
    }
    "NArgMin" | "FindArgMin" => {
      Expr::List(vec![Expr::Real(min_pt.0), Expr::Real(min_pt.1)].into())
    }
    _ => return None,
  };
  Some(result)
}

/// Symbolic closed form for Minimize/Maximize on a linear objective with a
/// disk constraint: `{a*v1 + b*v2 + c0, v1^2 + v2^2 <= R^2}`. Returns
/// `{value, {v1 -> px, v2 -> py}}` evaluated through the AST evaluator so
/// perfect-square radicals collapse to rationals.
fn try_constrained_linear_disk_symbolic(
  name: &str,
  args: &[Expr],
) -> Option<Expr> {
  let (f, cons) = match &args[0] {
    Expr::List(items) if items.len() == 2 => (&items[0], &items[1]),
    _ => return None,
  };
  let (v1, v2) = match &args[1] {
    Expr::List(items) if items.len() == 2 => match (&items[0], &items[1]) {
      (Expr::Identifier(a), Expr::Identifier(b)) => (a.clone(), b.clone()),
      _ => return None,
    },
    _ => return None,
  };

  let diff = |expr: &Expr, var: &str| -> Option<Expr> {
    crate::functions::calculus_ast::differentiate_expr(expr, var).ok()
  };
  let zero_at = |expr: &Expr| -> Option<Expr> {
    let with_v1 =
      crate::syntax::substitute_variable(expr, &v1, &Expr::Integer(0));
    let with_v2 =
      crate::syntax::substitute_variable(&with_v1, &v2, &Expr::Integer(0));
    crate::evaluator::evaluate_expr_to_expr(&with_v2).ok()
  };

  // Linearity check on f.
  let df_dv1 = diff(f, &v1)?;
  let df_dv2 = diff(f, &v2)?;
  let d2_11 = diff(&df_dv1, &v1)?;
  let d2_22 = diff(&df_dv2, &v2)?;
  let d2_12 = diff(&df_dv1, &v2)?;
  let is_zero = |e: &Expr| matches!(e, Expr::Integer(0));
  if !is_zero(&zero_at(&d2_11)?)
    || !is_zero(&zero_at(&d2_22)?)
    || !is_zero(&zero_at(&d2_12)?)
  {
    return None;
  }
  let a_expr = zero_at(&df_dv1)?;
  let b_expr = zero_at(&df_dv2)?;
  let c0_expr = zero_at(f)?;

  // Constraint: relational form with rhs equal to R^2.
  let (g_expr, rhs) = match cons {
    Expr::Comparison {
      operands,
      operators,
    } if operands.len() == 2
      && operators.len() == 1
      && matches!(
        operators[0],
        ComparisonOp::LessEqual
          | ComparisonOp::Less
          | ComparisonOp::GreaterEqual
          | ComparisonOp::Greater
          | ComparisonOp::Equal
      ) =>
    {
      (operands[0].clone(), operands[1].clone())
    }
    Expr::FunctionCall {
      name: cn,
      args: cargs,
    } if matches!(
      cn.as_str(),
      "LessEqual" | "Less" | "GreaterEqual" | "Greater" | "Equal"
    ) && cargs.len() == 2 =>
    {
      (cargs[0].clone(), cargs[1].clone())
    }
    _ => return None,
  };

  // Standard x^2+y^2 form check.
  let dg_dv1 = diff(&g_expr, &v1)?;
  let dg_dv2 = diff(&g_expr, &v2)?;
  let d2g_11 = diff(&dg_dv1, &v1)?;
  let d2g_22 = diff(&dg_dv2, &v2)?;
  let d2g_12 = diff(&dg_dv1, &v2)?;
  let is_two = |e: &Expr| matches!(e, Expr::Integer(2));
  if !is_two(&zero_at(&d2g_11)?)
    || !is_two(&zero_at(&d2g_22)?)
    || !is_zero(&zero_at(&d2g_12)?)
    || !is_zero(&zero_at(&dg_dv1)?)
    || !is_zero(&zero_at(&dg_dv2)?)
    || !is_zero(&zero_at(&g_expr)?)
  {
    return None;
  }
  let r2_expr = crate::evaluator::evaluate_expr_to_expr(&rhs).ok()?;

  let eval = |e: Expr| -> Expr {
    crate::evaluator::evaluate_expr_to_expr(&e).unwrap_or(Expr::Integer(0))
  };
  let plus = |x: Expr, y: Expr| -> Expr { eval(plus2(x, y)) };
  let minus = |x: Expr, y: Expr| -> Expr { eval(minus2(x, y)) };
  let times = |x: Expr, y: Expr| -> Expr { eval(times2(x, y)) };
  let div = |x: Expr, y: Expr| -> Expr { eval(div2(x, y)) };
  let neg = |x: Expr| -> Expr { eval(minus2(Expr::Integer(0), x)) };
  let square = |x: Expr| -> Expr { times(x.clone(), x) };
  let sqrt_e = |e: Expr| -> Expr { eval(call1("Sqrt", e)) };

  let radius = sqrt_e(r2_expr);
  let norm_sq = plus(square(a_expr.clone()), square(b_expr.clone()));
  let norm = sqrt_e(norm_sq);
  if matches!(&norm, Expr::Integer(0)) {
    return None;
  }

  let want_max = name == "Maximize";
  let r_times_norm = times(radius.clone(), norm.clone());
  let value = if want_max {
    plus(c0_expr.clone(), r_times_norm)
  } else {
    minus(c0_expr.clone(), r_times_norm)
  };
  let r_over_norm = div(radius, norm);
  let x_coord = times(r_over_norm.clone(), a_expr);
  let y_coord = times(r_over_norm, b_expr);
  let (px, py) = if want_max {
    (x_coord, y_coord)
  } else {
    (neg(x_coord), neg(y_coord))
  };

  let rule =
    |var: &str, val: Expr| -> Expr { call("Rule", vec![id_expr(var), val]) };
  let argmap = Expr::List(vec![rule(&v1, px), rule(&v2, py)].into());
  Some(Expr::List(vec![value, argmap].into()))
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

/// `NArgMin[f, vars]` / `NArgMax[…]` in general: solve the (possibly
/// constrained) problem with the numeric optimizer and report where the
/// optimum sits — one value for a single variable, a list for several.
/// The optimum value of `NMinValue`/`NMaxValue`: that of the NMinimize
/// (NMaximize) problem.
fn numeric_optimum_value(name: &str, args: &[Expr]) -> Option<Expr> {
  let solved = crate::quietly(|| {
    crate::functions::polynomial_ast::nminimize_ast(args, name == "NMaxValue")
  });
  match &solved {
    Ok(Expr::List(parts)) => match parts.as_slice() {
      [value, Expr::List(_)] => Some(value.clone()),
      _ => None,
    },
    _ => None,
  }
}

fn numeric_arg_extremum(name: &str, args: &[Expr]) -> Option<Expr> {
  let maximize = name == "NArgMax" || name == "FindArgMax";
  let vars =
    crate::functions::polynomial_ast::optimization_variable_names(&args[1])?;
  if vars.is_empty() {
    return None;
  }
  let solved = crate::functions::polynomial_ast::nminimize_ast(
    &[
      args[0].clone(),
      Expr::List(
        vars
          .iter()
          .cloned()
          .map(Expr::Identifier)
          .collect::<Vec<_>>()
          .into(),
      ),
    ],
    maximize,
  );
  let Ok(Expr::List(ref parts)) = solved else {
    return None;
  };
  let Some(Expr::List(rules)) = parts.get(1) else {
    return None;
  };
  let mut values: Vec<Expr> = Vec::with_capacity(vars.len());
  for var in &vars {
    let value = rules.iter().find_map(|r| match r {
      Expr::Rule {
        pattern,
        replacement,
      } if matches!(pattern.as_ref(), Expr::Identifier(v) if v == var) => {
        Some((**replacement).clone())
      }
      _ => None,
    })?;
    values.push(value);
  }
  Some(if values.len() == 1 {
    values.remove(0)
  } else {
    Expr::List(values.into())
  })
}

/// True iff `expr` contains a machine-precision `Real` leaf.
/// Whether a machine real appears anywhere in `expr`, constraints (`x + y
/// == 1.`) included.
fn contains_machine_real(expr: &Expr) -> bool {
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
      && matches!(&args[2], Expr::Identifier(d) if d == "Reals"));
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
fn solve_domain_name(name: &str) -> bool {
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
  let result = simplify(args)?;
  let evaluated = evaluate(result.clone());
  if crate::syntax::expr_to_string(&evaluated)
    == crate::syntax::expr_to_string(&result)
  {
    return Ok(at_working_precision(result, working));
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
      || matches!(v, Expr::String(_))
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
  let number = |e: &Expr| {
    matches!(
      e,
      Expr::Integer(_)
        | Expr::BigInteger(_)
        | Expr::Real(_)
        | Expr::BigFloat(..)
    ) || matches!(e, Expr::FunctionCall { name, args }
      if name == "Rational" && args.len() == 2)
  };
  match assumption {
    Expr::List(items) => items.iter().find(|i| number(i)),
    other => number(other).then_some(other),
  }
}
