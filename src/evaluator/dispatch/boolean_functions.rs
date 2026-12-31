#[allow(unused_imports)]
use super::*;

pub fn dispatch_boolean_functions(
  name: &str,
  args: &[Expr],
) -> Option<Result<Expr, InterpreterError>> {
  // A `BooleanFunction[bdd][v1, …, vn]` application is opaque to the
  // evaluator, so the Boolean-algebra functions first rewrite it to the
  // explicit expression in those variables and work on that.
  let expanded: Vec<Expr>;
  let args = if matches!(
    name,
    "BooleanConvert"
      | "BooleanMinimize"
      | "BooleanVariables"
      | "SatisfiableQ"
      | "SatisfiabilityCount"
      | "SatisfiabilityInstances"
      | "TautologyQ"
      | "UnateQ"
      | "LogicalExpand"
  ) {
    expanded = args
      .iter()
      .map(crate::functions::boolean_ast::expand_boolean_function_objects)
      .map(|e| crate::functions::boolean_ast::expand_conditionals(&e))
      .collect();
    &expanded[..]
  } else {
    args
  };
  match name {
    "And" => {
      return Some(crate::functions::boolean_ast::and_ast(args));
    }
    "Or" => {
      return Some(crate::functions::boolean_ast::or_ast(args));
    }
    "Not" if args.len() == 1 => {
      return Some(crate::functions::boolean_ast::not_ast(args));
    }
    "Xor" => {
      return Some(crate::functions::boolean_ast::xor_ast(args));
    }
    "Xnor" => {
      return Some(crate::functions::boolean_ast::xnor_ast(args));
    }
    "Equivalent" => {
      return Some(crate::functions::boolean_ast::equivalent_ast(args));
    }
    "Majority" => {
      return Some(crate::functions::majority_ast(args));
    }
    "BooleanMinterms" if args.len() == 2 => {
      return Some(crate::functions::boolean_minterms_ast(args));
    }
    // BooleanMinterms[k, vars, form] / BooleanMaxterms[k, vars, form]: the
    // terms combined in the given form. The minterms already are a DNF and
    // the maxterms a CNF; any other form converts the expression.
    "BooleanMinterms" | "BooleanMaxterms"
      if args.len() == 3 && matches!(&args[2], Expr::String(_)) =>
    {
      let terms = crate::evaluator::evaluate_expr_to_expr(&call(
        name,
        args[..2].to_vec(),
      ));
      let native = if name == "BooleanMinterms" {
        ["DNF", "SOP"]
      } else {
        ["CNF", "POS"]
      };
      return Some(terms.and_then(|t| match &args[2] {
        Expr::String(f) if native.contains(&f.as_str()) => Ok(t),
        _ => crate::evaluator::evaluate_expr_to_expr(&call(
          "BooleanConvert",
          vec![t, args[2].clone()],
        )),
      }));
    }
    // A bare BooleanMinterms[spec] / BooleanMaxterms[spec] is the inert
    // representation of a Boolean function; its spec is a list.
    "BooleanMinterms" | "BooleanMaxterms" if args.len() == 1 => {
      // (Vectors of exponents may still get their variables.)
      if !matches!(&args[0], Expr::List(rows) if !rows.is_empty()
        && rows.iter().all(|r| matches!(r, Expr::List(_))))
      {
        crate::emit_message(&crate::syntax::format_message_with_expr(
          &format!("{name}::bspec: "),
          &unevaluated(name, args),
          &format!(" is not a valid {name} specification."),
        ));
      }
      return Some(Ok(unevaluated(name, args)));
    }
    "BooleanVariables" if args.len() == 1 => {
      return Some(crate::functions::boolean_variables_ast(args));
    }
    // A compound expression is no variable.
    "SatisfiableQ"
    | "SatisfiabilityCount"
    | "SatisfiabilityInstances"
    | "TautologyQ"
      if let Some(variables) = args.get(1)
        && let Some(bad) = match variables {
          Expr::List(items) => items.iter().find(|v| is_connective(v)),
          one => is_connective(one).then_some(one),
        } =>
    {
      crate::emit_message(&crate::syntax::format_message_with_expr(
        &format!("{name}::bvar: "),
        bad,
        " is not a valid Boolean variable.",
      ));
      return Some(Ok(unevaluated(name, args)));
    }
    "SatisfiableQ" if args.len() == 1 || args.len() == 2 => {
      return Some(crate::functions::satisfiable_q_ast(args));
    }
    "SatisfiabilityCount" if args.len() == 1 || args.len() == 2 => {
      return Some(crate::functions::satisfiability_count_ast(args));
    }
    "SatisfiabilityInstances" if !args.is_empty() && args.len() <= 3 => {
      return Some(crate::functions::satisfiability_instances_ast(args));
    }
    "TautologyQ" if args.len() == 1 || args.len() == 2 => {
      return Some(crate::functions::boolean_ast::tautology_q_ast(args));
    }
    "Return" if args.len() <= 2 => {
      return Some(Ok(unevaluated("Return", args)));
    }
    // ControlActive[activeform, normalform] displays as `activeform` only
    // while it appears inside a control that is being actively manipulated,
    // and as `normalform` otherwise. In script mode (and any non-interactive
    // evaluation) nothing is ever actively manipulated, so it evaluates to
    // its inactive form `normalform`, matching wolframscript. The form is
    // evaluated here because a notebook's saved definitions restore the
    // `HoldAll` attribute on `ControlActive`, which leaves its arguments raw.
    "ControlActive" if args.len() == 2 => {
      return Some(crate::evaluator::evaluate_expr_to_expr(&args[1]));
    }
    // ControlActive[] with no arguments queries whether a control is currently
    // being actively manipulated. Outside an interactive notebook nothing is,
    // so it evaluates to False, matching wolframscript in script mode.
    "ControlActive" if args.is_empty() => {
      return Some(Ok(bool_expr(false)));
    }
    // A structural comparison consumes its arguments, so the `Unevaluated`
    // wrapper comes off first: `SameQ[Unevaluated[x], x]` is True. It is
    // what WLX's `With[{s = Extract[…, Unevaluated]}, s === Symbol]` asks.
    "SameQ" => {
      let bare: Vec<Expr> = args
        .iter()
        .map(crate::evaluator::strip_unevaluated)
        .collect();
      return Some(crate::functions::boolean_ast::same_q_ast(&bare));
    }
    "UnsameQ" => {
      let bare: Vec<Expr> = args
        .iter()
        .map(crate::evaluator::strip_unevaluated)
        .collect();
      return Some(crate::functions::boolean_ast::unsame_q_ast(&bare));
    }
    "Which" => {
      // which_ast handles all arities: Which[] -> Null, even counts process
      // the test/value pairs, and an odd count warns Which::argct(u).
      return Some(crate::functions::boolean_ast::which_ast(args));
    }
    "While" if args.len() == 1 || args.len() == 2 => {
      return Some(crate::evaluator::core_eval::loop_result(
        crate::functions::boolean_ast::while_ast(args),
      ));
    }
    "Until" if args.len() == 1 || args.len() == 2 => {
      return Some(crate::evaluator::core_eval::loop_result(
        crate::functions::boolean_ast::until_ast(args),
      ));
    }
    "Equal" => {
      return Some(crate::functions::boolean_ast::equal_ast(args));
    }
    "Unequal" if args.len() >= 2 => {
      return Some(crate::functions::boolean_ast::unequal_ast(args));
    }
    // 0- or 1-arg Unequal is trivially True (no pair of unequal items).
    "Unequal" if args.len() < 2 => {
      return Some(Ok(bool_expr(true)));
    }
    // Route the functional forms through the same comparison
    // as the operator syntax, so e.g. the ComplexInfinity `nord` messages
    // fire identically for LessEqual[1/0, 0] and 1/0 <= 0.
    "Less" | "Greater" | "LessEqual" | "GreaterEqual" if args.len() >= 2 => {
      let op = match name {
        "Less" => ComparisonOp::Less,
        "Greater" => ComparisonOp::Greater,
        "LessEqual" => ComparisonOp::LessEqual,
        _ => ComparisonOp::GreaterEqual,
      };
      // The arguments are evaluated already.
      return Some(crate::evaluator::core_eval::compare_values(
        args.to_vec(),
        &vec![op; args.len() - 1],
      ));
    }
    "Boole" if args.len() == 1 => {
      return Some(crate::functions::boolean_ast::boole_ast(args));
    }
    "TrueQ" if args.len() == 1 => {
      return Some(crate::functions::boolean_ast::true_q_ast(args));
    }
    "Implies" if args.len() == 2 => {
      return Some(crate::functions::boolean_ast::implies_ast(args));
    }
    "Nand" => {
      return Some(crate::functions::boolean_ast::nand_ast(args));
    }
    "Nor" => {
      return Some(crate::functions::boolean_ast::nor_ast(args));
    }
    "LogicalExpand" if args.len() == 1 => {
      return Some(crate::functions::boolean_ast::logical_expand_ast(args));
    }
    "BooleanTable" => {
      return Some(crate::functions::boolean_ast::boolean_table_ast(args));
    }
    // BooleanFunction[spec, vars], [spec, vars, form] and
    // [k, n, vars, form]: the function written out.
    "BooleanFunction"
      if (args.len() == 2 || args.len() == 3)
        && matches!(&args[1], Expr::List(_))
        || args.len() == 4 =>
    {
      return Some(crate::functions::boolean_ast::boolean_function_of_ast(
        args,
      ));
    }
    "BooleanFunction"
      if args.len() == 1 && matches!(&args[0], Expr::List(_)) =>
    {
      return Some(crate::functions::boolean_ast::boolean_function_rules_ast(
        args,
      ));
    }
    "BooleanFunction" if matches!(args, [Expr::Integer(k)] if *k != 0) => {
      return Some(crate::functions::boolean_ast::boolean_function_ast(args));
    }
    // A symbol specifies no Boolean function, nor does any other number.
    "BooleanFunction"
      if args.len() == 1
        && (matches!(&args[0], Expr::Identifier(_) | Expr::String(_))
          || crate::functions::predicate_ast::is_numeric_q(&args[0])) =>
    {
      let call = unevaluated("BooleanFunction", args);
      crate::emit_message(&crate::syntax::format_message_with_expr(
        "BooleanFunction::bspec: ",
        &call,
        " is not a valid BooleanFunction specification.",
      ));
      return Some(Ok(call));
    }
    "BooleanFunction" if args.len() == 2 || args.len() == 3 => {
      return Some(crate::functions::boolean_ast::boolean_function_ast(args));
    }
    "BooleanMinimize" if !args.is_empty() && args.len() <= 3 => {
      return Some(crate::functions::boolean_ast::boolean_minimize_ast(args));
    }
    "BooleanCountingFunction" if args.len() == 2 || args.len() == 3 => {
      return Some(
        crate::functions::boolean_ast::boolean_counting_function_ast(args),
      );
    }
    "BooleanConvert" if !args.is_empty() && args.len() <= 3 => {
      if let Expr::List(items) = &args[0] {
        return Some(
          items
            .iter()
            .map(|item| {
              let mut each = args.to_vec();
              each[0] = item.clone();
              crate::evaluator::evaluate_function_call_ast(name, &each)
            })
            .collect::<Result<Vec<_>, _>>()
            .map(|all| Expr::List(all.into())),
        );
      }
      return Some(crate::functions::boolean_ast::boolean_convert_ast(args));
    }
    "UnateQ" if !args.is_empty() && args.len() <= 2 => {
      return Some(crate::functions::boolean_ast::unate_q_ast(args));
    }
    "BooleanMaxterms" if args.len() == 2 => {
      return Some(crate::functions::boolean_ast::boolean_maxterms_ast(args));
    }
    "Conjunction" if args.len() == 2 => {
      return Some(crate::functions::boolean_ast::conjunction_ast(args));
    }
    "Disjunction" if args.len() == 2 => {
      return Some(crate::functions::boolean_ast::disjunction_ast(args));
    }
    "VectorLess" if args.len() == 1 => {
      return Some(crate::functions::boolean_ast::vector_less_ast(args));
    }
    "VectorLessEqual" if args.len() == 1 => {
      return Some(crate::functions::boolean_ast::vector_less_equal_ast(args));
    }
    _ => {}
  }
  None
}

/// Whether `e` combines statements: `a && b`, `!a`, `Xor[a, b]`, …
fn is_connective(e: &Expr) -> bool {
  match e {
    Expr::BinaryOp { op, .. } => {
      matches!(
        op,
        crate::syntax::BinaryOperator::And | crate::syntax::BinaryOperator::Or
      )
    }
    Expr::UnaryOp { op, .. } => *op == crate::syntax::UnaryOperator::Not,
    Expr::FunctionCall { name, .. } => matches!(
      name.as_str(),
      "And" | "Or" | "Not" | "Xor" | "Nand" | "Nor" | "Implies" | "Equivalent"
    ),
    _ => false,
  }
}
