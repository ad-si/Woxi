use super::*;

/// Result of decomposing an expression into its canonical form.
pub enum ExprForm {
  /// An atomic expression (leaf node in the tree).
  Atom(String),
  /// A composite expression with a head and children.
  Composite { head: String, children: Vec<Expr> },
}

/// Format a floating-point number for FullForm display.
fn format_real_helper(f: f64) -> String {
  if f.fract() == 0.0 && f.abs() < 1e15 {
    format!("{f:.1}")
  } else {
    format!("{f}")
  }
}

/// Collect all operands for an associative binary operator (Plus, Times),
/// flattening nested applications of the same operator.
fn collect_children(expr: &Expr, target_op: BinaryOperator) -> Vec<Expr> {
  match expr {
    Expr::BinaryOp { op, left, right } if *op == target_op => {
      let mut parts = collect_children(left, target_op);
      parts.extend(collect_children(right, target_op));
      parts
    }
    _ => vec![expr.clone()],
  }
}

/// Collect the terms of a `+`/`-` chain into one flat Plus argument list.
/// The right operand of each `-` becomes `Times[-1, operand]` (itself a flat
/// product), so `a - x y + b` gives `{a, Times[-1, x, y], b}`.
pub(crate) fn collect_additive_children(expr: &Expr) -> Vec<Expr> {
  match expr {
    Expr::BinaryOp {
      op: BinaryOperator::Plus,
      left,
      right,
    } => {
      let mut parts = collect_additive_children(left);
      parts.extend(collect_additive_children(right));
      parts
    }
    Expr::BinaryOp {
      op: BinaryOperator::Minus,
      left,
      right,
    } => {
      let mut parts = collect_additive_children(left);
      parts.push(negated_term(right));
      parts
    }
    _ => vec![expr.clone()],
  }
}

/// The term a parsed `-x` stands for: `Times[-1, x]`, except that the parser
/// folds the sign into an unsigned number literal (`a - 2` is `Plus[a, -2]`,
/// `-(0.)` is `0.`). A literal written with its own sign is negated like
/// anything else: `-(-2)` is `Times[-1, -2]`.
pub fn negated_term(x: &Expr) -> Expr {
  match x {
    Expr::Integer(n) if *n >= 0 => Expr::Integer(-n),
    Expr::BigInteger(n) if n.sign() != num_bigint::Sign::Minus => {
      Expr::BigInteger(-n)
    }
    // Wolfram has no negative zero: `-0.` is `0.`.
    Expr::Real(r) if *r >= 0.0 => Expr::Real(if *r == 0.0 { 0.0 } else { -r }),
    Expr::BigFloat(digits, prec) if !digits.starts_with('-') => {
      Expr::BigFloat(format!("-{digits}"), *prec)
    }
    other => times2(Expr::Integer(-1), other.clone()),
  }
}

/// Whether `expr` holds a parsed subtraction or negation (`a - b`, `-b`):
/// only unevaluated (held) code keeps those as operator nodes.
pub fn contains_subtraction(expr: &Expr) -> bool {
  match expr {
    Expr::BinaryOp {
      op: BinaryOperator::Minus,
      ..
    }
    | Expr::UnaryOp {
      op: UnaryOperator::Minus,
      ..
    } => true,
    // The bulk of a large evaluated expression (a table of numbers) is
    // walked in place, without collecting each node's children first.
    Expr::Integer(_)
    | Expr::Real(_)
    | Expr::String(_)
    | Expr::Identifier(_) => false,
    Expr::List(items) => items.iter().any(contains_subtraction),
    Expr::FunctionCall { args, .. } => args.iter().any(contains_subtraction),
    _ => crate::syntax::expr_children(expr)
      .into_iter()
      .any(contains_subtraction),
  }
}

/// Rewrite every parsed subtraction and negation into the expression it
/// stands for — `a - b` into `Plus[a, Times[-1, b]]`, `-b` into
/// `Times[-1, b]` — so structural operations see Wolfram's tree.
pub fn canonicalize_subtractions(expr: &Expr) -> Expr {
  // `a - b + c` is one sum, a subtraction somewhere in its chain.
  fn subtracts(expr: &Expr) -> bool {
    match expr {
      Expr::BinaryOp {
        op: BinaryOperator::Minus,
        ..
      } => true,
      Expr::BinaryOp {
        op: BinaryOperator::Plus,
        left,
        right,
      } => subtracts(left) || subtracts(right),
      _ => false,
    }
  }
  match expr {
    Expr::BinaryOp { .. } if subtracts(expr) => crate::helpers::call(
      "Plus",
      collect_additive_children(expr)
        .iter()
        .map(canonicalize_subtractions)
        .collect(),
    ),
    Expr::UnaryOp {
      op: UnaryOperator::Minus,
      operand,
    } => match negated_term(operand) {
      Expr::BinaryOp { .. } => crate::helpers::call(
        "Times",
        vec![Expr::Integer(-1), canonicalize_subtractions(operand)],
      ),
      folded => folded,
    },
    _ => crate::syntax::map_children(expr, &canonicalize_subtractions),
  }
}

/// Flatten nested Part expressions into (base_expr, [index1, index2, ...]).
fn flatten_part(expr: &Expr) -> (&Expr, Vec<Expr>) {
  let mut indices = Vec::new();
  let mut base = expr;
  while let Expr::Part {
    expr: inner_expr,
    index: inner_index,
  } = base
  {
    indices.push(inner_index.as_ref().clone());
    base = inner_expr.as_ref();
  }
  indices.reverse();
  (base, indices)
}

/// Decompose an expression into its canonical FullForm representation.
///
/// Returns either an `Atom` (leaf label) or a `Composite` (head name + children).
/// This handles all canonical transformations (Minus→Plus, Divide→Times, etc.)
/// and associative flattening (Plus, Times).
/// The terms of a sum as its FullForm shows them. Woxi keeps the numeric
/// terms of `x + 2 + 3 I` apart (`Plus[2, x, 3 I]`), but a sum holds one
/// complex number, `Plus[Complex[2, 3], x]`, so the numeric terms are merged
/// and lead when one of them is non-real.
pub(crate) fn merge_complex_terms(args: &[Expr]) -> Vec<Expr> {
  use crate::functions::predicate_ast::is_complex_number;
  let is_number = |e: &Expr| {
    matches!(
      e,
      Expr::Integer(_)
        | Expr::BigInteger(_)
        | Expr::Real(_)
        | Expr::BigFloat(..)
    ) || matches!(e, Expr::FunctionCall { name, .. } if name == "Rational")
      || is_complex_number(e)
  };
  let (numbers, rest): (Vec<&Expr>, Vec<&Expr>) =
    args.iter().partition(|e| is_number(e));
  if numbers.len() < 2 || !numbers.iter().any(|e| is_complex_number(e)) {
    return args.to_vec();
  }
  let numbers: Vec<Expr> = numbers.into_iter().cloned().collect();
  let Ok(merged) = crate::functions::math_ast::plus_ast(&numbers) else {
    return args.to_vec();
  };
  std::iter::once(merged)
    .chain(rest.into_iter().cloned())
    .collect()
}

/// Rebuild `expr` with `children` in place of its parts and evaluate the
/// result. `head` is the head [`decompose_expr`] rendered for `expr`; a
/// compound head (`s[a]` in `s[a][1, 2]`) is taken from `expr` itself, since
/// calling its rendering would make a symbol named `s[a]`, which prints the
/// same but matches no pattern for `s[a][…]`.
pub fn evaluate_with_head_of(
  expr: &Expr,
  head: &str,
  children: Vec<Expr>,
) -> Result<Expr, crate::InterpreterError> {
  let func = match expr {
    Expr::CurriedCall { func, .. }
    | Expr::PrefixApply { func, .. }
    | Expr::Postfix { func, .. } => Some(func.as_ref()),
    _ => None,
  };
  match func {
    Some(func) if !matches!(func, Expr::Identifier(_)) => {
      crate::evaluator::evaluate_expr_to_expr(&Expr::CurriedCall {
        func: Box::new(func.clone()),
        args: children,
      })
    }
    _ => evaluate_rebuilt_call(head, children),
  }
}

/// Evaluate the new call `expr` if it has a wrong number of arguments, which
/// is reported for it once more.
pub fn report_arg_count(expr: Expr) -> Result<Expr, crate::InterpreterError> {
  match &expr {
    Expr::FunctionCall { name, args }
      if !crate::evaluator::dispatch::arg_count::takes_arg_count(
        name,
        args.len(),
      ) =>
    {
      let _unsettled = crate::UnsettledMessages::new();
      crate::evaluator::evaluate_expr_to_expr(&expr)
    }
    _ => Ok(expr),
  }
}

/// `head[children…]` put together from evaluated parts. A wrong number of
/// arguments is reported for the new call as for any other.
pub fn evaluate_rebuilt_call(
  head: &str,
  children: Vec<Expr>,
) -> Result<Expr, crate::InterpreterError> {
  if crate::evaluator::dispatch::arg_count::takes_arg_count(
    head,
    children.len(),
  ) {
    crate::evaluator::evaluate_function_call_ast(head, &children)
  } else {
    crate::evaluator::evaluate_expr_to_expr(&crate::helpers::call(
      head, children,
    ))
  }
}

/// The arguments of the DirectedInfinity call that `Infinity`, `-Infinity`
/// and `ComplexInfinity` stand for, whichever way Woxi spells them.
pub fn infinity_children(expr: &Expr) -> Option<Vec<Expr>> {
  match expr {
    Expr::Identifier(s) | Expr::Constant(s) if s == "ComplexInfinity" => {
      Some(vec![])
    }
    Expr::Identifier(s) | Expr::Constant(s) if s == "Infinity" => {
      Some(vec![Expr::Integer(1)])
    }
    Expr::FunctionCall { name, .. } if name == "DirectedInfinity" => None,
    _ if crate::functions::calculus_ast::is_negative_infinity(expr) => {
      Some(vec![Expr::Integer(-1)])
    }
    _ => None,
  }
}

pub fn decompose_expr(expr: &Expr) -> ExprForm {
  match expr {
    // --- Atoms ---
    Expr::Integer(n) => ExprForm::Atom(n.to_string()),
    Expr::BigInteger(n) => ExprForm::Atom(n.to_string()),
    Expr::Real(f) => ExprForm::Atom(format_real_helper(*f)),
    Expr::BigFloat(digits, prec) => {
      ExprForm::Atom(crate::syntax::format_bigfloat(digits, *prec))
    }
    Expr::String(s) => ExprForm::Atom(format!("\"{s}\"")),
    // FullForm shows the internal DirectedInfinity[] representation for
    // the symbolic infinity constants, matching Wolfram.
    Expr::Identifier(s) | Expr::Constant(s) if s == "ComplexInfinity" => {
      ExprForm::Composite {
        head: "DirectedInfinity".to_string(),
        children: vec![],
      }
    }
    Expr::Identifier(s) | Expr::Constant(s) if s == "Infinity" => {
      ExprForm::Composite {
        head: "DirectedInfinity".to_string(),
        children: vec![Expr::Integer(1)],
      }
    }
    // -Infinity is the single DirectedInfinity[-1], not Times[-1, …].
    Expr::FunctionCall { name, args }
      if name == "Times"
        && args.len() == 2
        && matches!(args[0], Expr::Integer(-1))
        && matches!(&args[1], Expr::Identifier(s) | Expr::Constant(s) if s == "Infinity") =>
    {
      ExprForm::Composite {
        head: "DirectedInfinity".to_string(),
        children: vec![Expr::Integer(-1)],
      }
    }
    Expr::UnaryOp {
      op: UnaryOperator::Minus,
      operand,
    } if matches!(operand.as_ref(), Expr::Identifier(s) | Expr::Constant(s) if s == "Infinity") => {
      ExprForm::Composite {
        head: "DirectedInfinity".to_string(),
        children: vec![Expr::Integer(-1)],
      }
    }
    Expr::Identifier(s) => ExprForm::Atom(s.clone()),
    Expr::Constant(c) => ExprForm::Atom(c.clone()),
    Expr::Raw(s) => ExprForm::Atom(s.clone()),
    Expr::Image { .. } => ExprForm::Atom("-Image-".to_string()),
    Expr::Graphics { is_3d, .. } => ExprForm::Atom(
      if *is_3d { "-Graphics3D-" } else { "-Graphics-" }.to_string(),
    ),

    // --- Slot/SlotSequence ---
    Expr::Slot(n) => ExprForm::Composite {
      head: "Slot".to_string(),
      children: vec![Expr::Integer(*n as i128)],
    },
    Expr::SlotSequence(n) => ExprForm::Composite {
      head: "SlotSequence".to_string(),
      children: vec![Expr::Integer(*n as i128)],
    },

    // --- Simple composites ---
    Expr::List(items) => ExprForm::Composite {
      head: "List".to_string(),
      children: items.to_vec(),
    },
    Expr::FunctionCall { name, args } if name == "Plus" => {
      ExprForm::Composite {
        head: name.clone(),
        children: merge_complex_terms(args),
      }
    }
    Expr::FunctionCall { name, args } => ExprForm::Composite {
      head: name.clone(),
      children: args.to_vec(),
    },
    Expr::Rule {
      pattern,
      replacement,
    } => ExprForm::Composite {
      head: "Rule".to_string(),
      children: vec![pattern.as_ref().clone(), replacement.as_ref().clone()],
    },
    Expr::RuleDelayed {
      pattern,
      replacement,
    } => ExprForm::Composite {
      head: "RuleDelayed".to_string(),
      children: vec![pattern.as_ref().clone(), replacement.as_ref().clone()],
    },
    Expr::ReplaceAll { expr, rules } => ExprForm::Composite {
      head: "ReplaceAll".to_string(),
      children: vec![expr.as_ref().clone(), rules.as_ref().clone()],
    },
    Expr::ReplaceRepeated { expr, rules } => ExprForm::Composite {
      head: "ReplaceRepeated".to_string(),
      children: vec![expr.as_ref().clone(), rules.as_ref().clone()],
    },
    Expr::Map { func, list } => ExprForm::Composite {
      head: "Map".to_string(),
      children: vec![func.as_ref().clone(), list.as_ref().clone()],
    },
    Expr::Apply { func, list } => ExprForm::Composite {
      head: "Apply".to_string(),
      children: vec![func.as_ref().clone(), list.as_ref().clone()],
    },
    Expr::MapApply { func, list } => ExprForm::Composite {
      head: "MapApply".to_string(),
      children: vec![func.as_ref().clone(), list.as_ref().clone()],
    },
    Expr::CompoundExpr(exprs) => ExprForm::Composite {
      head: "CompoundExpression".to_string(),
      children: exprs.clone(),
    },
    Expr::Function { body } => ExprForm::Composite {
      head: "Function".to_string(),
      children: vec![body.as_ref().clone()],
    },

    // --- Binary operators ---
    Expr::BinaryOp { op, left, right } => match op {
      // Associative: flatten nested Plus/Times
      // `a - b + c` is one sum, `Plus[a, Times[-1, b], c]`: a `-` in the
      // chain negates its right operand and continues the same Plus.
      BinaryOperator::Plus | BinaryOperator::Minus => ExprForm::Composite {
        head: "Plus".to_string(),
        children: collect_additive_children(expr),
      },
      BinaryOperator::Times => ExprForm::Composite {
        head: "Times".to_string(),
        children: collect_children(expr, BinaryOperator::Times),
      },
      BinaryOperator::Divide => {
        // Structural decomposition only: a/b → Times[a, Power[b, -1]]
        // No evaluation — canonicalization happens during Divide evaluation
        if matches!(left.as_ref(), Expr::Integer(1)) {
          // 1/b → Power[b, -1]
          ExprForm::Composite {
            head: "Power".to_string(),
            children: vec![right.as_ref().clone(), Expr::Integer(-1)],
          }
        } else {
          ExprForm::Composite {
            head: "Times".to_string(),
            children: vec![
              left.as_ref().clone(),
              pow2(*right.clone(), Expr::Integer(-1)),
            ],
          }
        }
      }
      // Simple binary → named head
      BinaryOperator::Power => ExprForm::Composite {
        head: "Power".to_string(),
        children: vec![left.as_ref().clone(), right.as_ref().clone()],
      },
      // `a && b && c` is `And[a, b, c]` (likewise `||` and `<>`).
      BinaryOperator::And => ExprForm::Composite {
        head: "And".to_string(),
        children: collect_children(expr, BinaryOperator::And),
      },
      BinaryOperator::Or => ExprForm::Composite {
        head: "Or".to_string(),
        children: collect_children(expr, BinaryOperator::Or),
      },
      BinaryOperator::StringJoin => ExprForm::Composite {
        head: "StringJoin".to_string(),
        children: collect_children(expr, BinaryOperator::StringJoin),
      },
      BinaryOperator::Alternatives => ExprForm::Composite {
        head: "Alternatives".to_string(),
        children: collect_children(expr, BinaryOperator::Alternatives),
      },
    },

    // --- Unary operators ---
    Expr::UnaryOp { op, operand } => match op {
      UnaryOperator::Minus => match negated_term(operand) {
        Expr::BinaryOp { .. } => ExprForm::Composite {
          head: "Times".to_string(),
          children: vec![Expr::Integer(-1), operand.as_ref().clone()],
        },
        folded => decompose_expr(&folded),
      },
      UnaryOperator::Not => ExprForm::Composite {
        head: "Not".to_string(),
        children: vec![operand.as_ref().clone()],
      },
    },

    // --- Comparison ---
    Expr::Comparison {
      operands,
      operators,
    } => {
      let op_name = |op: &ComparisonOp| match op {
        ComparisonOp::Equal => "Equal",
        ComparisonOp::NotEqual => "Unequal",
        ComparisonOp::Less => "Less",
        ComparisonOp::LessEqual => "LessEqual",
        ComparisonOp::Greater => "Greater",
        ComparisonOp::GreaterEqual => "GreaterEqual",
        ComparisonOp::SameQ => "SameQ",
        ComparisonOp::UnsameQ => "UnsameQ",
      };
      let all_same =
        operators.windows(2).all(|w| w[0] == w[1]) && !operators.is_empty();
      if all_same {
        ExprForm::Composite {
          head: op_name(&operators[0]).to_string(),
          children: operands.clone(),
        }
      } else {
        // Inequality[a, LessEqual, b, Less, c] — interleave operands and operators
        let mut children = Vec::with_capacity(operands.len() + operators.len());
        for (i, op) in operands.iter().enumerate() {
          children.push(op.clone());
          if i < operators.len() {
            children.push(id_expr(op_name(&operators[i])));
          }
        }
        ExprForm::Composite {
          head: "Inequality".to_string(),
          children,
        }
      }
    }

    // --- Association ---
    // A delayed entry `k :> v` is stored with the whole RuleDelayed as its
    // value; it is the entry itself, not the value of a Rule.
    Expr::Association(items) => ExprForm::Composite {
      head: "Association".to_string(),
      children: items
        .iter()
        .map(|(k, v)| match v {
          Expr::RuleDelayed { .. } => v.clone(),
          _ => rule_expr(k.clone(), v.clone()),
        })
        .collect(),
    },

    // --- Part (flatten nested) ---
    Expr::Part { .. } => {
      let (base, indices) = flatten_part(expr);
      let mut children = vec![base.clone()];
      children.extend(indices);
      ExprForm::Composite {
        head: "Part".to_string(),
        children,
      }
    }

    // --- PrefixApply, Postfix, CurriedCall: head is the rendered function ---
    Expr::PrefixApply { func, arg } => ExprForm::Composite {
      head: render_full_form(func),
      children: vec![arg.as_ref().clone()],
    },
    Expr::Postfix { expr, func } => ExprForm::Composite {
      head: render_full_form(func),
      children: vec![expr.as_ref().clone()],
    },
    Expr::CurriedCall { func, args } => ExprForm::Composite {
      head: render_full_form(func),
      children: args.clone(),
    },

    // --- NamedFunction ---
    Expr::NamedFunction {
      params,
      body,
      bracketed,
    } => {
      let params_expr = if params.len() == 1 && !bracketed {
        Expr::Identifier(params[0].clone())
      } else {
        Expr::List(params.iter().map(|p| Expr::Identifier(p.clone())).collect())
      };
      ExprForm::Composite {
        head: "Function".to_string(),
        children: vec![params_expr, body.as_ref().clone()],
      }
    }

    // --- Pattern matching ---
    Expr::Pattern {
      name,
      head,
      blank_type,
    } => {
      let blank_func_name = match blank_type {
        2 => "BlankSequence",
        3 => "BlankNullSequence",
        _ => "Blank",
      };
      let blank_args: Vec<Expr> = head
        .as_ref()
        .map_or_default(|h| vec![Expr::Identifier(h.clone())]);
      // An anonymous pattern is the bare blank: `_Integer` is
      // `Blank[Integer]`, not `Pattern[, Blank[Integer]]`.
      if name.is_empty() {
        return ExprForm::Composite {
          head: blank_func_name.to_string(),
          children: blank_args,
        };
      }
      ExprForm::Composite {
        head: "Pattern".to_string(),
        children: vec![
          Expr::Identifier(name.clone()),
          call(blank_func_name, blank_args),
        ],
      }
    }
    Expr::PatternOptional {
      name,
      head,
      default,
    } => {
      let blank = call(
        "Blank",
        head
          .as_ref()
          .map_or_default(|h| vec![Expr::Identifier(h.clone())]),
      );
      // `_.` is `Optional[Blank[]]`; only a named `x_.` wraps in `Pattern`.
      let pattern = if name.is_empty() {
        blank
      } else {
        call("Pattern", vec![Expr::Identifier(name.clone()), blank])
      };
      let mut children = vec![pattern];
      if let Some(d) = default {
        children.push(d.as_ref().clone());
      }
      ExprForm::Composite {
        head: "Optional".to_string(),
        children,
      }
    }
    Expr::PatternTest {
      name,
      head,
      blank_type,
      test,
    } => {
      let blank_name = match blank_type {
        2 => "BlankSequence",
        3 => "BlankNullSequence",
        _ => "Blank",
      };
      let blank_args = match head {
        Some(h) => vec![Expr::Identifier(h.clone())],
        None => vec![],
      };
      let blank_part = if name.is_empty() {
        call(blank_name, blank_args)
      } else {
        call(
          "Pattern",
          vec![Expr::Identifier(name.clone()), call(blank_name, blank_args)],
        )
      };
      ExprForm::Composite {
        head: "PatternTest".to_string(),
        children: vec![blank_part, test.as_ref().clone()],
      }
    }
  }
}

/// The two sides of a rule, in whichever spelling it arrives in.
///
/// `a -> b` parses to `Expr::Rule`, but a rule assembled head-first —
/// `Rule @@ {a, b}`, or the `RuleDelayed[lhs, rhs]` a `ReplacePart` on a rule
/// rebuilds — is a plain call by the same name. Both are the same expression,
/// so anything that reads rules has to accept either. The flag says whether
/// the rule is delayed (`:>`).
pub fn rule_parts(expr: &Expr) -> Option<(&Expr, &Expr, bool)> {
  match expr {
    Expr::Rule {
      pattern,
      replacement,
    } => Some((pattern, replacement, false)),
    Expr::RuleDelayed {
      pattern,
      replacement,
    } => Some((pattern, replacement, true)),
    Expr::FunctionCall { name, args }
      if args.len() == 2 && (name == "Rule" || name == "RuleDelayed") =>
    {
      Some((&args[0], &args[1], name == "RuleDelayed"))
    }
    _ => None,
  }
}

/// Rebuild an expression from the `head` / `children` pair that
/// `decompose_expr` produces, restoring the dedicated `Expr` variant whenever
/// one exists.
///
/// `Expr::FunctionCall` is the generic fallback, but it is not always
/// interchangeable with the dedicated variant: `FunctionCall { name: "List" }`
/// renders as `List[1, 2]` while `Expr::List` renders as `{1, 2}`. Rebuilding
/// through this function keeps a recomposed expression printing exactly like
/// the original one.
///
/// Associative arithmetic (`Plus`, `Times`, `Power`, …) is deliberately left
/// as a `FunctionCall`: `decompose_expr` flattens those, so there is no unique
/// binary tree to restore, and the flat form already renders in operator
/// notation (`Plus[8, 5]` → `8 + 5`).
pub fn compose_expr(head: &str, children: &[Expr]) -> Expr {
  let two = |f: fn(Box<Expr>, Box<Expr>) -> Expr| {
    f(Box::new(children[0].clone()), Box::new(children[1].clone()))
  };
  let comparison = |op: ComparisonOp| Expr::Comparison {
    operands: children.to_vec(),
    operators: vec![op; children.len() - 1],
  };

  match (head, children.len()) {
    ("List", _) => Expr::List(children.to_vec().into()),
    ("CompoundExpression", _) => Expr::CompoundExpr(children.to_vec()),
    ("Rule", 2) => two(|pattern, replacement| Expr::Rule {
      pattern,
      replacement,
    }),
    ("RuleDelayed", 2) => two(|pattern, replacement| Expr::RuleDelayed {
      pattern,
      replacement,
    }),
    ("ReplaceAll", 2) => two(|expr, rules| Expr::ReplaceAll { expr, rules }),
    ("ReplaceRepeated", 2) => {
      two(|expr, rules| Expr::ReplaceRepeated { expr, rules })
    }
    ("Map", 2) => two(|func, list| Expr::Map { func, list }),
    ("Apply", 2) => two(|func, list| Expr::Apply { func, list }),
    ("MapApply", 2) => two(|func, list| Expr::MapApply { func, list }),
    ("Not", 1) => Expr::UnaryOp {
      op: UnaryOperator::Not,
      operand: Box::new(children[0].clone()),
    },
    // Part[expr, i, j, …] re-nests into expr[[i]][[j]]…, the shape
    // `flatten_part` collapsed.
    ("Part", n) if n >= 2 => {
      children[1..]
        .iter()
        .fold(children[0].clone(), |base, index| Expr::Part {
          expr: Box::new(base),
          index: Box::new(index.clone()),
        })
    }
    ("Equal", n) if n >= 2 => comparison(ComparisonOp::Equal),
    ("Unequal", n) if n >= 2 => comparison(ComparisonOp::NotEqual),
    ("Less", n) if n >= 2 => comparison(ComparisonOp::Less),
    ("LessEqual", n) if n >= 2 => comparison(ComparisonOp::LessEqual),
    ("Greater", n) if n >= 2 => comparison(ComparisonOp::Greater),
    ("GreaterEqual", n) if n >= 2 => comparison(ComparisonOp::GreaterEqual),
    ("SameQ", n) if n >= 2 => comparison(ComparisonOp::SameQ),
    ("UnsameQ", n) if n >= 2 => comparison(ComparisonOp::UnsameQ),
    _ => unevaluated(head, children),
  }
}

/// The real and imaginary parts of a complex number, as FullForm sees it.
///
/// Woxi stores `2 + 3 I` as a Plus/Times tree, but its head is `Complex`
/// and its FullForm is `Complex[2, 3]`. Every consumer that reports the
/// canonical structure — the FullForm renderer below and the structured
/// (Python) expression tree — recognizes one through this function, so the
/// two cannot disagree about what counts as a complex number.
///
/// Returns exact parts as `(numerator, denominator)` pairs, or machine
/// floats, mirroring the two shapes Woxi stores.
pub enum ComplexParts {
  Exact { re: Expr, im: Expr },
  Float { re: f64, im: f64 },
}

pub fn complex_full_form_parts(expr: &Expr) -> Option<ComplexParts> {
  // Exact: a + b*I with rational a and b.
  if let Some((re, im)) =
    crate::functions::math_ast::try_extract_complex_exact(expr)
    && im.0 != 0
  {
    return Some(ComplexParts::Exact {
      re: make_rational(re.0, re.1),
      im: make_rational(im.0, im.1),
    });
  }
  if let Some(((rn, rd), (in_, id))) =
    crate::functions::math_ast::try_extract_complex_exact_beyond_i128(expr)
  {
    use crate::functions::math_ast::make_rational_expr;
    return Some(ComplexParts::Exact {
      re: make_rational_expr(&rn, &rd),
      im: make_rational_expr(&in_, &id),
    });
  }
  // Machine-precision: `Real + Real*I`, including `0. + 0.*I`. Requires a
  // syntactic `I` and at least one Real component, so pure Reals are not
  // mistaken for complex numbers.
  if expr_contains_imag_unit(expr)
    && expr_contains_real(expr)
    && let Some((re, im)) =
      crate::functions::math_ast::try_extract_complex_float(expr)
  {
    return Some(ComplexParts::Float { re, im });
  }
  None
}

/// Recursively render an expression in FullForm notation.
/// The text of `FullForm[expr]`: the structural form, written in ASCII.
pub fn full_form_text(expr: &Expr) -> String {
  crate::syntax::ascii_character_escapes(&render_full_form(expr)).into_owned()
}

/// The control characters InputForm leaves raw, the way FullForm writes
/// them: three octal digits (`\000` … `\037`, `\177`), except ESC, which
/// has a name.
fn full_form_control_escapes(s: &str) -> String {
  let mut out = String::with_capacity(s.len());
  for c in s.chars() {
    match c {
      '\u{1b}' => out.push_str("\\[RawEscape]"),
      '\u{0}'..='\u{1f}' | '\u{7f}' => {
        out.push_str(&format!("\\{:03o}", c as u32));
      }
      c => out.push(c),
    }
  }
  out
}

pub fn render_full_form(expr: &Expr) -> String {
  // Complex numbers are stored as Plus/Times trees internally but display
  // as Complex[re, im], so this must come before the general decomposition.
  match complex_full_form_parts(expr) {
    Some(ComplexParts::Exact { re, im }) => {
      let re = render_full_form(&re);
      let im = render_full_form(&im);
      return format!("Complex[{re}, {im}]");
    }
    Some(ComplexParts::Float { re, im }) => {
      return format!(
        "Complex[{}, {}]",
        format_real_full_form(re),
        format_real_full_form(im)
      );
    }
    None => {}
  }

  // Machine-precision Reals get the `1.\`` / `0.2\`` precision-marker
  // shape in FullForm — Wolfram's `ToString[FullForm[1.0]]` returns
  // `"1.\`"`, distinct from the bare `1.` it shows in OutputForm.
  if let Expr::Real(f) = expr {
    return format_real_full_form(*f);
  }
  // A string is written as its quoted, escaped literal: `f["a\"b"]`.
  if let Expr::String(s) = expr {
    let escaped = crate::syntax::escape_string_for_input_form(s);
    return format!("\"{}\"", full_form_control_escapes(&escaped));
  }
  if let Some(graph) = crate::functions::graph::graph_display_form(expr) {
    return render_full_form(&graph);
  }

  match decompose_expr(expr) {
    ExprForm::Atom(label) => label,
    ExprForm::Composite { head, children } => {
      let parts: Vec<String> = children.iter().map(render_full_form).collect();
      format!("{}[{}]", head, parts.join(", "))
    }
  }
}

/// Does `expr` syntactically reference the imaginary-unit symbol `I`?
fn expr_contains_imag_unit(expr: &Expr) -> bool {
  match expr {
    Expr::Identifier(s) => s == "I",
    Expr::List(items) => items.iter().any(expr_contains_imag_unit),
    Expr::FunctionCall { args, .. } => args.iter().any(expr_contains_imag_unit),
    Expr::BinaryOp { left, right, .. } => {
      expr_contains_imag_unit(left) || expr_contains_imag_unit(right)
    }
    Expr::UnaryOp { operand, .. } => expr_contains_imag_unit(operand),
    _ => false,
  }
}

/// Does `expr` contain at least one machine-precision Real? Used
/// together with `expr_contains_imag_unit` to decide whether a sum
/// like `Real + Real*I` should collapse to `Complex[re\`, im\`]` in
/// FullForm.
use crate::functions::math_ast::expr_contains_real;

/// Render a machine-precision Real for FullForm/InputForm output:
/// integer values lose their trailing zero (`1.0` → `1.`) and every
/// machine-precision Real picks up the trailing backtick marker.
fn format_real_full_form(f: f64) -> String {
  if f.fract() == 0.0 && f.abs() < 1e15 {
    format!("{}.`", f as i64)
  } else {
    format!("{f}`")
  }
}

/// The factors of `2 I x` with its complex coefficient as one of them,
/// `{2 I, x}`. A product keeps the real coefficient and the imaginary unit
/// apart (`Times[2, I, x]`), but its parts are those of
/// `Times[Complex[0, 2], x]`. `None` when there is nothing to merge.
pub fn with_complex_coefficient(args: &[Expr]) -> Option<Vec<Expr>> {
  let [number, Expr::Identifier(unit), rest @ ..] = args else {
    return None;
  };
  if unit != "I" || rest.is_empty() {
    return None;
  }
  let real = matches!(
    number,
    Expr::Integer(_) | Expr::BigInteger(_) | Expr::Real(_) | Expr::BigFloat(..)
  ) || matches!(number, Expr::FunctionCall { name, .. } if name == "Rational");
  if !real {
    return None;
  }
  let coefficient = crate::functions::math_ast::times_ast(&args[..2]).ok()?;
  crate::functions::predicate_ast::is_complex_number(&coefficient).then(|| {
    std::iter::once(coefficient)
      .chain(rest.iter().cloned())
      .collect()
  })
}

/// Whether the walks below go into `expr` (a held product keeps the factors
/// that were written, tabulated data has none).
fn may_hold_complex_factors(expr: &Expr) -> bool {
  !matches!(expr, Expr::FunctionCall { name, .. } if matches!(name.as_str(),
    "Hold" | "HoldForm" | "HoldComplete" | "Unevaluated"
      | "InterpolatingFunction"))
}

fn has_split_complex_factors(expr: &Expr) -> bool {
  match expr {
    Expr::Integer(_)
    | Expr::Real(_)
    | Expr::String(_)
    | Expr::Identifier(_)
    | Expr::Constant(_) => false,
    Expr::List(items) => items.iter().any(has_split_complex_factors),
    Expr::FunctionCall { name, args } => {
      name == "Times" && with_complex_coefficient(args).is_some()
        || may_hold_complex_factors(expr)
          && args.iter().any(has_split_complex_factors)
    }
    _ => crate::syntax::expr_children(expr)
      .into_iter()
      .any(has_split_complex_factors),
  }
}

/// `expr` with the complex coefficient of every product as one factor, for
/// the functions that look at the parts of an expression; `None` when it has
/// no such product. See [`with_complex_coefficient`].
pub fn join_complex_factors(expr: &Expr) -> Option<Expr> {
  fn join(expr: &Expr) -> Expr {
    if !may_hold_complex_factors(expr) {
      return expr.clone();
    }
    if let Expr::FunctionCall { name, args } = expr
      && name == "Times"
      && let Some(factors) = with_complex_coefficient(args)
    {
      return crate::helpers::call(name, factors.iter().map(join).collect());
    }
    crate::syntax::map_children(expr, &join)
  }
  has_split_complex_factors(expr).then(|| join(expr))
}

/// The products of `expr` the way evaluation leaves them, after
/// [`join_complex_factors`].
pub fn split_complex_factors(expr: &Expr) -> Expr {
  let expr = crate::syntax::map_children(expr, &split_complex_factors);
  match &expr {
    Expr::FunctionCall { name, args } if name == "Times" => {
      let [first, rest @ ..] = &args[..] else {
        return expr;
      };
      let factors = match first {
        Expr::FunctionCall { name, args } if name == "Times" => args.to_vec(),
        Expr::BinaryOp {
          op: BinaryOperator::Times,
          ..
        } => collect_children(first, BinaryOperator::Times),
        _ => return expr,
      };
      if rest.is_empty()
        || !crate::functions::predicate_ast::is_complex_number(first)
      {
        return expr;
      }
      crate::helpers::call(
        "Times",
        factors.into_iter().chain(rest.iter().cloned()).collect(),
      )
    }
    _ => expr,
  }
}

/// Whether a position (or one of a list of them) leads into a product such as
/// `2 I x`. Anything but a list of integers may.
fn positions_meet_complex_factors(subject: &Expr, positions: &Expr) -> bool {
  let step = |node: &Expr, index: i128| -> Option<Expr> {
    let args = match node {
      Expr::List(items) => items,
      Expr::FunctionCall { args, .. } => args,
      _ => return None,
    };
    let index = if index < 0 {
      usize::try_from(index + args.len() as i128 + 1)
    } else {
      usize::try_from(index)
    };
    args.get(index.ok()?.checked_sub(1)?).cloned()
  };
  let meets = |path: &[Expr]| -> bool {
    let mut node: Option<Expr> = None;
    for index in path {
      let current = node.as_ref().unwrap_or(subject);
      if matches!(current, Expr::FunctionCall { name, args }
        if name == "Times" && with_complex_coefficient(args).is_some())
      {
        return true;
      }
      let Expr::Integer(i) = index else {
        return true;
      };
      match step(current, *i) {
        Some(next) => node = Some(next),
        None => return false,
      }
    }
    false
  };
  match positions {
    Expr::Integer(_) => meets(std::slice::from_ref(positions)),
    Expr::List(items) if items.iter().all(|i| matches!(i, Expr::List(_))) => {
      items
        .iter()
        .any(|i| matches!(i, Expr::List(path) if meets(path)))
    }
    Expr::List(path) => meets(path),
    _ => true,
  }
}

/// A call of a function that looks at the parts of an expression with a
/// product such as `2 I x` among its arguments; `None` for any other call.
pub fn complex_factor_call(
  name: &str,
  args: &[Expr],
) -> Option<Result<Expr, crate::InterpreterError>> {
  // `_` and `_h` do not look inside, and are often asked of large lists.
  if name == "MatchQ"
    && let [Expr::List(_), Expr::Pattern { .. } | Expr::Identifier(_)] = args
  {
    return None;
  }
  // `Extract` only looks along its positions.
  if name == "Extract"
    && let [subject, positions, ..] = args
    && !positions_meet_complex_factors(subject, positions)
  {
    return None;
  }
  // The first ones only look at the factors of a product itself.
  let shallow = matches!(
    name,
    "Length"
      | "First"
      | "Last"
      | "Rest"
      | "Most"
      | "Take"
      | "Drop"
      | "Append"
      | "Prepend"
      | "Reverse"
      | "Fold"
      | "FoldList"
      | "Select"
      | "Partition"
  );
  let deep = matches!(
    name,
    "Level"
      | "Cases"
      | "FirstCase"
      | "Position"
      | "FirstPosition"
      | "Count"
      | "FreeQ"
      | "MemberQ"
      | "DeleteCases"
      | "Map"
      | "MapAll"
      | "MapIndexed"
      | "MapAt"
      | "Apply"
      | "Scan"
      | "Insert"
      | "Delete"
      | "Extract"
      | "ReplacePart"
      | "ReplaceAt"
      | "MatchQ"
      | "Replace"
      | "ReplaceAll"
      | "ReplaceRepeated"
      | "ReplaceList"
  );
  let joined: Vec<Option<Expr>> = if shallow {
    args
      .iter()
      .map(|a| match a {
        Expr::FunctionCall { name, args } if name == "Times" => {
          with_complex_coefficient(args)
            .map(|factors| crate::helpers::call(name, factors))
        }
        _ => None,
      })
      .collect()
  } else if deep {
    args.iter().map(join_complex_factors).collect()
  } else {
    return None;
  };
  if joined.iter().all(Option::is_none) {
    return None;
  }
  let args: Vec<Expr> = joined
    .into_iter()
    .zip(args)
    .map(|(joined, arg)| joined.unwrap_or_else(|| arg.clone()))
    .collect();
  Some(
    crate::evaluator::evaluate_function_call_ast(name, &args)
      .map(|result| split_complex_factors(&result)),
  )
}
