#[allow(unused_imports)]
use super::*;

/// AST-based Distribute implementation
/// Distribute[f[x1, x2, ...]] distributes f over Plus in the xi
/// Distribute[expr, g] distributes over g instead of Plus
/// Distribute[expr, g, f] only distributes if outer head is f
/// Distribute[expr, g, f, gp, fp] writes gp and fp for g and f in the result
pub fn distribute_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let expr = &args[0];
  // Any expression is a head here: `Distribute[f[3[a, b]], 3]` splits the
  // `3[…]` factors. The default inner head is Plus.
  let plus = Expr::Identifier("Plus".to_string());
  let distribute_over = args.get(1).unwrap_or(&plus);

  // The outer call, or the expression itself when it has no parts.
  let Some((outer_head, outer_args)) = distribute_head_args(expr) else {
    return Ok(expr.clone());
  };

  // Distribute[expr, g, f, …] distributes only an `f[…]`.
  if let Some(required) = args.get(2)
    && !distribute_heads_equal(&outer_head, required)
  {
    return Ok(expr.clone());
  }

  // Split each argument into its parts based on distribute_over head
  let arg_lists: Vec<Vec<Expr>> = outer_args
    .iter()
    .map(|arg| split_by_head_expr(arg, distribute_over))
    .collect();

  // Compute cartesian product
  let mut combinations: Vec<Vec<Expr>> = vec![vec![]];
  for parts in &arg_lists {
    let mut new_combinations = Vec::new();
    for combo in &combinations {
      for part in parts {
        let mut new_combo = combo.clone();
        new_combo.push(part.clone());
        new_combinations.push(new_combo);
      }
    }
    combinations = new_combinations;
  }

  // Distribute[expr, g, f, gp, fp] writes the result with gp in place of g
  // and fp in place of f.
  let outer_head = args.get(4).cloned().unwrap_or(outer_head);
  let inner_head = args.get(3).unwrap_or(distribute_over);

  let terms: Vec<Expr> = combinations
    .into_iter()
    .map(|combo| distribute_apply_head(&outer_head, combo))
    .collect();
  evaluate_expr_to_expr(&distribute_apply_head(inner_head, terms))
}

/// The head and the parts of a normal expression; None for an atom.
fn distribute_head_args(expr: &Expr) -> Option<(Expr, Vec<Expr>)> {
  match expr {
    Expr::FunctionCall { name, args } => {
      Some((Expr::Identifier(name.clone()), args.to_vec()))
    }
    Expr::List(items) => {
      Some((Expr::Identifier("List".to_string()), items.to_vec()))
    }
    Expr::CurriedCall { func, args } => Some(((**func).clone(), args.clone())),
    // Operator forms such as `a -> b` through their `Head[args…]` shape.
    _ => crate::functions::list_helpers_ast::expr_to_head_args(expr)
      .map(|(name, parts)| (Expr::Identifier(name), parts.clone())),
  }
}

fn distribute_heads_equal(a: &Expr, b: &Expr) -> bool {
  match (a, b) {
    (Expr::Identifier(x), Expr::Identifier(y)) => x == y,
    _ => crate::syntax::expr_to_string(a) == crate::syntax::expr_to_string(b),
  }
}

/// `head[args…]`, with a symbol head as an ordinary call.
fn distribute_apply_head(head: &Expr, args: Vec<Expr>) -> Expr {
  match head {
    Expr::Identifier(name) if name == "List" => Expr::List(args.into()),
    Expr::Identifier(name) => Expr::FunctionCall {
      name: name.clone(),
      args: args.into(),
    },
    other => Expr::CurriedCall {
      func: Box::new(other.clone()),
      args,
    },
  }
}

/// The parts of `expr` when its head is `head`, else `expr` alone.
fn split_by_head_expr(expr: &Expr, head: &Expr) -> Vec<Expr> {
  if let Expr::Identifier(name) = head {
    return split_by_head(expr, name);
  }
  match distribute_head_args(expr) {
    Some((h, parts)) if distribute_heads_equal(&h, head) => parts,
    _ => vec![expr.clone()],
  }
}

thread_local! {
  /// Non-zero while a plotting head evaluates its body with the plot
  /// variables unbound (see `eval_body_vars_symbolic`).
  pub(crate) static SYMBOLIC_PLOT_PROBE: std::cell::Cell<usize> =
    const { std::cell::Cell::new(0) };
}

/// Largest slot index `n` referenced by `#n`/`##n` in `expr`. Returns 0 when
/// the body uses no slots. SlotSequence `##` (== `##1`) counts as slot 1.
/// The name of one `Compile` argument spec and whether its declared element
/// type is `_Real`. A bare name (`x`) defaults to `_Real`, matching the
/// Wolfram Language — unless `body` uses it as a repetition count
/// (`NestList[…, x]`, a bare `{x}` iterator), in which case real Compile's
/// usage-based type inference settles on `_Integer` instead, the same as an
/// explicit `{s, _Integer, 0}` spec.
fn compile_arg_spec(spec: &Expr, body: &Expr) -> Option<(String, bool)> {
  match spec {
    Expr::Identifier(name) => {
      let real = !compile_param_used_as_integer_count(name, body);
      Some((name.clone(), real))
    }
    Expr::List(items) if !items.is_empty() => {
      let Expr::Identifier(name) = &items[0] else {
        return None;
      };
      let real = match items.get(1) {
        Some(Expr::Pattern { head, .. }) => head.as_deref() != Some("Integer"),
        // The explicit `Blank[Integer]` form a saved notebook stores for
        // `_Integer`.
        Some(Expr::FunctionCall { name: blank, args })
          if blank == "Blank"
            && matches!(args.as_slice(), [Expr::Identifier(t)] if t == "Integer") =>
        {
          false
        }
        // No declared type — infer from usage, defaulting to `_Real`.
        _ => !compile_param_used_as_integer_count(name, body),
      };
      Some((name.clone(), real))
    }
    _ => None,
  }
}

/// The declared array rank of a `Compile` argument spec: 0 for a scalar
/// position (a bare name, or `{name}`/`{name, _Type}`), or the explicit
/// rank in `{name, _Type, rank}`.
/// Whether a `Compile` argument spec declares the type `ty`
/// (`{c, _Complex}`).
fn compile_spec_declares(spec: &Expr, ty: &str) -> bool {
  match spec {
    Expr::List(items) => match items.get(1) {
      Some(Expr::Pattern { head, .. }) => head.as_deref() == Some(ty),
      Some(Expr::FunctionCall { name, args }) if name == "Blank" => {
        matches!(args.as_slice(), [Expr::Identifier(t)] if t == ty)
      }
      _ => false,
    },
    _ => false,
  }
}

/// The (name, type, rank) of each `Compile` argument for the machine
/// evaluator: the declared type, or for an undeclared one the type
/// `compile_arg_spec` infers.
pub(crate) fn compile_vm_params(
  specs: &[&Expr],
  body: &Expr,
) -> Option<Vec<(String, crate::functions::compile_vm::Ty, usize)>> {
  use crate::functions::compile_vm::Ty;
  specs
    .iter()
    .map(|spec| {
      let (name, real) = compile_arg_spec(spec, body)?;
      let declared = match spec {
        Expr::List(items) => match items.get(1) {
          Some(Expr::Pattern { head, .. }) => head.clone(),
          Some(Expr::FunctionCall { name, args }) if name == "Blank" => {
            match args.as_slice() {
              [Expr::Identifier(t)] => Some(t.clone()),
              _ => None,
            }
          }
          _ => None,
        },
        _ => None,
      };
      let ty = match declared.as_deref() {
        Some("Integer") => Ty::Integer,
        Some("Complex") => Ty::Complex,
        Some("Real") => Ty::Real,
        Some("True" | "False") => Ty::Boolean,
        Some(_) => return None,
        None if real => Ty::Real,
        None => Ty::Integer,
      };
      Some((name, ty, compile_spec_rank(spec)))
    })
    .collect()
}

/// Whether a compiled function's argument still holds a free symbol: a
/// symbol or an unevaluated call, or an array with one among its entries
/// (`{x, y, z}` while a plot probes its body with the variables unbound).
fn holds_free_symbol(arg: &Expr) -> bool {
  match arg {
    Expr::Identifier(_) => true,
    Expr::FunctionCall { name, .. } => name != "Rational" && name != "Complex",
    Expr::List(items) => items.iter().any(holds_free_symbol),
    _ => false,
  }
}

fn compile_spec_rank(spec: &Expr) -> usize {
  match spec {
    Expr::List(items) if items.len() >= 3 => match &items[2] {
      Expr::Integer(n) if *n >= 0 => *n as usize,
      _ => 0,
    },
    _ => 0,
  }
}

/// Rank of a parameter in the serialized `{Blank[Real], rank}` argument
/// pattern list of a `CompiledFunction` restored from a saved notebook.
/// For a serialized `CompiledFunction[…]`, whether each parameter is
/// declared `_Real` or `_Complex` (possibly with a rank, `{_Real, 1}`). The
/// argument patterns are the first list whose entries are all `Blank[type]`
/// or `{Blank[type], rank}` (after the version tuple in newer dumps).
fn serialized_real_params(func_args: &[Expr]) -> Vec<bool> {
  fn blank_type(e: &Expr) -> Option<&str> {
    match e {
      Expr::FunctionCall { name, args } if name == "Blank" => {
        match args.as_slice() {
          [Expr::Identifier(t)] => Some(t.as_str()),
          _ => None,
        }
      }
      Expr::Pattern { name, head, .. } if name.is_empty() => head.as_deref(),
      Expr::List(items) if items.len() == 2 => blank_type(&items[0]),
      _ => None,
    }
  }
  func_args
    .iter()
    .take(2)
    .find_map(|a| match a {
      Expr::List(items) if items.iter().all(|i| blank_type(i).is_some()) => {
        Some(
          items
            .iter()
            .map(|i| matches!(blank_type(i), Some("Real" | "Complex")))
            .collect(),
        )
      }
      _ => None,
    })
    .unwrap_or_default()
}

/// A saved `CompiledFunction[…]` run through the machine evaluator: the
/// parameters of its embedded `Function[params, body]`, typed by its
/// `Blank[type]` / `{Blank[type], rank}` argument patterns.
fn serialized_vm_run(
  func_args: &[Expr],
  pure_fn: &Expr,
  args: &[Expr],
) -> Option<Expr> {
  let (params, body, real_arg) = serialized_vm_signature(func_args, pure_fn)?;
  let result = crate::functions::compile_vm::run(&params, body, args)?;
  Some(if real_arg {
    coerce_to_real(&result)
  } else {
    result
  })
}

/// The machine-evaluator parameters, body and "has a real argument" flag of
/// a saved `CompiledFunction[…]` with its embedded `pure_fn`.
#[allow(clippy::type_complexity)]
fn serialized_vm_signature<'a>(
  func_args: &[Expr],
  pure_fn: &'a Expr,
) -> Option<(
  Vec<(String, crate::functions::compile_vm::Ty, usize)>,
  &'a Expr,
  bool,
)> {
  use crate::functions::compile_vm::Ty;
  let Expr::FunctionCall { name, args: fargs } = pure_fn else {
    return None;
  };
  if name != "Function" || fargs.len() < 2 {
    return None;
  }
  let names: Vec<String> = match &fargs[0] {
    Expr::Identifier(n) => vec![n.clone()],
    Expr::List(items) => items
      .iter()
      .map(|i| match i {
        Expr::Identifier(n) => Some(n.clone()),
        _ => None,
      })
      .collect::<Option<_>>()?,
    _ => return None,
  };
  let Some(Expr::List(patterns)) = func_args.get(1) else {
    return None;
  };
  if patterns.len() != names.len() {
    return None;
  }
  let blank = |e: &Expr| -> Option<String> {
    match e {
      Expr::FunctionCall { name, args } if name == "Blank" => {
        match args.as_slice() {
          [Expr::Identifier(t)] => Some(t.clone()),
          _ => None,
        }
      }
      Expr::Pattern { name, head, .. } if name.is_empty() => head.clone(),
      Expr::List(items) if items.len() == 2 => match &items[0] {
        Expr::FunctionCall { name, args } if name == "Blank" => {
          match args.as_slice() {
            [Expr::Identifier(t)] => Some(t.clone()),
            _ => None,
          }
        }
        Expr::Pattern { name, head, .. } if name.is_empty() => head.clone(),
        _ => None,
      },
      _ => None,
    }
  };
  let mut params = Vec::with_capacity(names.len());
  let mut real_arg = false;
  for (n, p) in names.into_iter().zip(patterns.iter()) {
    let ty = match blank(p)?.as_str() {
      "Integer" => Ty::Integer,
      "Real" => {
        real_arg = true;
        Ty::Real
      }
      "Complex" => Ty::Complex,
      "True" | "False" => Ty::Boolean,
      _ => return None,
    };
    params.push((n, ty, serialized_spec_rank(p)));
  }
  Some((params, &fargs[1], real_arg))
}

/// Whether `CompiledFunction[args…]` is Woxi's own form of a compiled
/// function: the argument specs and the body, optionally followed by a
/// runtime attribute (`Listable`), as `Compile` returns it.
pub(crate) fn is_own_compiled_function_form(args: &[Expr]) -> bool {
  matches!(
    args,
    [Expr::List(_) | Expr::Identifier(_), _]
      | [Expr::List(_) | Expr::Identifier(_), _, Expr::Identifier(_)]
  )
}

/// The machine program of a `CompiledFunction[…]` value (Woxi's own
/// two-part form or one saved in a notebook), for compiled numerics that
/// call it at every sample point.
pub(crate) fn compiled_function_program(
  f: &Expr,
) -> Option<crate::functions::compile_vm::Program> {
  let Expr::FunctionCall { name, args } = f else {
    return None;
  };
  if name != "CompiledFunction" {
    return None;
  }
  if is_own_compiled_function_form(args) {
    let specs: Vec<&Expr> = match &args[0] {
      Expr::List(items) => items.iter().collect(),
      other => vec![other],
    };
    let params = compile_vm_params(&specs, &args[1])?;
    return crate::functions::compile_vm::Program::compile(&params, &args[1]);
  }
  let pure_fn = args.iter().find(
    |a| matches!(a, Expr::FunctionCall { name, .. } if name == "Function"),
  )?;
  let plain;
  let pure_fn = match pure_fn {
    Expr::FunctionCall { name, args: fargs } if fargs.len() == 3 => {
      plain = Expr::FunctionCall {
        name: name.clone(),
        args: fargs[..2].to_vec().into(),
      };
      &plain
    }
    other => other,
  };
  let (params, body, _) = serialized_vm_signature(args, pure_fn)?;
  crate::functions::compile_vm::Program::compile(&params, body)
}

fn serialized_spec_rank(spec: &Expr) -> usize {
  match spec {
    Expr::List(items) if items.len() == 2 => match &items[1] {
      Expr::Integer(n) if *n >= 0 => *n as usize,
      _ => 0,
    },
    _ => 0,
  }
}

/// Reports what is no attribute in the third argument of a `Function`.
pub(crate) fn report_unknown_attributes(attrs: &Expr) -> bool {
  let all = match attrs {
    Expr::List(items) => &items[..],
    one => std::slice::from_ref(one),
  };
  let unknown: Vec<&Expr> = all
    .iter()
    .filter(|a| {
      !matches!(a, Expr::Identifier(n)
        if crate::evaluator::attributes::Attributes::mask(n)
          != crate::evaluator::attributes::Attributes::None)
    })
    .collect();
  for a in &unknown {
    crate::emit_message(&format!(
      "Attributes::attnf: {} is not a known attribute.",
      crate::syntax::expr_to_output(a)
    ));
  }
  !unknown.is_empty()
}

/// Whether the attribute argument of `Function[params, body, attrs]` (a
/// symbol or a list of symbols) contains `Listable`.
fn function_attrs_listable(attrs: &Expr) -> bool {
  match attrs {
    Expr::Identifier(s) => s == "Listable",
    Expr::List(items) => items
      .iter()
      .any(|i| matches!(i, Expr::Identifier(s) if s == "Listable")),
    _ => false,
  }
}

/// Listable threading: for the arguments flagged in `threads`, peel one list
/// dimension and return one argument vector per element, broadcasting the
/// other arguments. `None` when no flagged argument is a list or the lengths
/// of the flagged lists disagree.
fn listable_thread_args(
  args: &[Expr],
  threads: &[bool],
) -> Option<Vec<Vec<Expr>>> {
  let len = args.iter().zip(threads).find_map(|(a, &t)| match a {
    Expr::List(items) if t => Some(items.len()),
    _ => None,
  })?;
  let consistent = args.iter().zip(threads).all(|(a, &t)| match a {
    Expr::List(items) if t => items.len() == len,
    _ => true,
  });
  if !consistent {
    return None;
  }
  Some(
    (0..len)
      .map(|i| {
        args
          .iter()
          .zip(threads)
          .map(|(a, &t)| match a {
            Expr::List(items) if t => items[i].clone(),
            _ => a.clone(),
          })
          .collect()
      })
      .collect(),
  )
}

/// The nesting depth of a rectangular list expression: 0 for a non-list
/// value, otherwise 1 + the depth of its first element. `Compile`'s
/// arguments are always rectangular arrays in practice, so checking just
/// the first element (rather than every element) is enough.
fn expr_array_depth(expr: &Expr) -> usize {
  match expr {
    Expr::List(items) => 1 + items.first().map_or(0, expr_array_depth),
    _ => 0,
  }
}

/// Whether `body` uses the bare parameter `name` in a fixed count
/// *position* — the 3rd argument of `Nest`/`NestList`/`FixedPointList`, the
/// 2nd of `Array`, or a bare `{name}` iterator spec in one of `Do`'s/
/// `Table`'s/`Sum`'s/`Product`'s own iterator arguments (`Do[…, {name}]`).
/// Compile infers such a parameter as `_Integer` even without an explicit
/// type declaration, matching real Mathematica's usage-based inference.
fn compile_param_used_as_integer_count(name: &str, expr: &Expr) -> bool {
  match expr {
    Expr::FunctionCall { name: fname, args } => {
      // Each of these has a fixed count *position*, not just a trailing
      // one: `FixedPointList[f, expr]` (2-arg) ends in `expr`, not a count,
      // and `Array[f, n, r, …]`'s count `n` is always the 2nd argument,
      // never the last once an index origin/head follows it. `NestWhile`/
      // `NestWhileList` have no count argument at all in their base form
      // (they iterate until `test` fails), so they are excluded entirely.
      let is_count_position = match fname.as_str() {
        // Nest[f, expr, n] / NestList[f, expr, n] — always exactly 3
        // args, with the count last.
        "Nest" | "NestList" if args.len() == 3 => {
          matches!(args.last(), Some(Expr::Identifier(n)) if n == name)
        }
        // FixedPointList[f, expr, max] — only the 3-arg form has a count,
        // and it is last.
        "FixedPointList" if args.len() == 3 => {
          matches!(args.last(), Some(Expr::Identifier(n)) if n == name)
        }
        // Array[f, n, …] — the count is always the 2nd argument.
        "Array" if args.len() >= 2 => {
          matches!(args.get(1), Some(Expr::Identifier(n)) if n == name)
        }
        // Do/Table/Sum/Product's iterator arguments (everything after the
        // body/summand) may each be a bare `{name}` repetition-count spec
        // — but only there: `name` appearing in a `{name}` list anywhere
        // else (e.g. `Total[{x}]`, data rather than an iterator) is not a
        // count.
        "Do" | "Table" | "Sum" | "Product" if args.len() >= 2 => {
          args[1..].iter().any(|it| {
            matches!(it, Expr::List(items) if items.len() == 1
              && matches!(items.first(), Some(Expr::Identifier(n)) if n == name))
          })
        }
        _ => false,
      };
      if is_count_position {
        return true;
      }
      args
        .iter()
        .any(|a| compile_param_used_as_integer_count(name, a))
    }
    Expr::List(items) => items
      .iter()
      .any(|it| compile_param_used_as_integer_count(name, it)),
    Expr::BinaryOp { left, right, .. } => {
      compile_param_used_as_integer_count(name, left)
        || compile_param_used_as_integer_count(name, right)
    }
    Expr::UnaryOp { operand, .. } => {
      compile_param_used_as_integer_count(name, operand)
    }
    Expr::CompoundExpr(items)
    | Expr::Comparison {
      operands: items, ..
    } => items
      .iter()
      .any(|it| compile_param_used_as_integer_count(name, it)),
    Expr::Rule {
      pattern,
      replacement,
    }
    | Expr::RuleDelayed {
      pattern,
      replacement,
    } => {
      compile_param_used_as_integer_count(name, pattern)
        || compile_param_used_as_integer_count(name, replacement)
    }
    Expr::Part { expr, index } => {
      compile_param_used_as_integer_count(name, expr)
        || compile_param_used_as_integer_count(name, index)
    }
    Expr::Function { body } => compile_param_used_as_integer_count(name, body),
    Expr::NamedFunction { body, .. } => {
      compile_param_used_as_integer_count(name, body)
    }
    _ => false,
  }
}

/// The names of a compiled function's integer-typed arguments: declared
/// `_Integer`, or undeclared and used as a repetition count.
fn compile_integer_params(specs: &[&Expr], body: &Expr) -> Vec<String> {
  specs
    .iter()
    .filter_map(|spec| {
      let (name, real) = compile_arg_spec(spec, body)?;
      (!real
        && !compile_spec_declares(spec, "Complex")
        && !compile_spec_declares(spec, "True")
        && !compile_spec_declares(spec, "False"))
      .then_some(name)
    })
    .collect()
}

/// Whether Compile's type inference gives `expr` an integer type (a
/// machine integer, or a tensor of them) whatever the types of the real
/// arguments, with `ints` the names known to be integer-typed. A compiled
/// result of integer type stays exact even when some arguments are real:
/// `Compile[{x}, If[x < 2, 1, 0]][1.]` is `1`, not `1.`. Conservative: an
/// expression it cannot type is not integer.
fn compiled_expr_is_integer(expr: &Expr, ints: &[String]) -> bool {
  let int = |e: &Expr| compiled_expr_is_integer(e, ints);
  // The variables a Table/Do/Sum iterator spec binds to integers, with the
  // iterator's own bounds integer-typed.
  let iterator_var = |it: &Expr| -> Option<String> {
    let Expr::List(items) = it else { return None };
    match items.as_slice() {
      [Expr::Identifier(v), bounds @ ..]
        if !bounds.is_empty()
          && bounds.len() <= 3
          && bounds.iter().all(int) =>
      {
        Some(v.clone())
      }
      _ => None,
    }
  };
  match expr {
    Expr::Integer(_) | Expr::BigInteger(_) => true,
    Expr::Identifier(n) => ints.iter().any(|i| i == n),
    Expr::List(items) => items.iter().all(int),
    Expr::BinaryOp { op, left, right } => match op {
      BinaryOperator::Plus | BinaryOperator::Minus | BinaryOperator::Times => {
        int(left) && int(right)
      }
      BinaryOperator::Power => {
        int(left) && matches!(**right, Expr::Integer(k) if k >= 0)
      }
      _ => false,
    },
    Expr::UnaryOp {
      op: UnaryOperator::Minus,
      operand,
    } => int(operand),
    Expr::CompoundExpr(items) => items.last().is_some_and(int),
    Expr::FunctionCall { name, args } => match name.as_str() {
      "Plus" | "Times" | "Subtract" | "Minus" | "Max" | "Min" | "Abs"
      | "Mod" | "Quotient" => !args.is_empty() && args.iter().all(int),
      "Power" => {
        args.len() == 2
          && int(&args[0])
          && matches!(args[1], Expr::Integer(k) if k >= 0)
      }
      // `NestWhileList` is not compiled: it is evaluated outside the
      // compiled code, whose results come back typed real (as in the
      // machine evaluator).
      "Length" => {
        args.len() == 1
          && !matches!(&args[0], Expr::FunctionCall { name, .. }
            if name == "NestWhileList")
      }
      "Floor" | "Ceiling" | "Round" | "IntegerPart" | "Boole" => {
        args.len() == 1
      }
      "If" => args.len() == 3 && int(&args[1]) && int(&args[2]),
      "Which" => args.len() % 2 == 0 && args.iter().skip(1).step_by(2).all(int),
      "Total" | "Reverse" | "First" | "Last" | "Rest" | "Most" => {
        args.len() == 1 && int(&args[0])
      }
      "Table" | "Sum" | "Product" if args.len() >= 2 => {
        let mut scope = ints.to_vec();
        for it in &args[1..] {
          match it {
            Expr::List(items) if items.len() == 1 && int(&items[0]) => {}
            _ => match iterator_var(it) {
              Some(v) => scope.push(v),
              None => {
                // A variable over non-integer bounds is real; the body
                // may still not depend on it.
                if let Expr::List(items) = it
                  && let Some(Expr::Identifier(v)) = items.first()
                {
                  scope.retain(|n| n != v);
                } else {
                  return false;
                }
              }
            },
          }
        }
        compiled_expr_is_integer(&args[0], &scope)
      }
      "Module" | "Block" | "With" if args.len() == 2 => {
        let Expr::List(locals) = &args[0] else {
          return false;
        };
        let mut scope = ints.to_vec();
        for local in locals {
          match local {
            Expr::Identifier(v) => scope.retain(|n| n != v),
            Expr::FunctionCall { name, args: set }
              if name == "Set" && set.len() == 2 =>
            {
              let Expr::Identifier(v) = &set[0] else {
                return false;
              };
              let init_int = compiled_expr_is_integer(&set[1], &scope);
              scope.retain(|n| n != v);
              if init_int {
                scope.push(v.clone());
              }
            }
            _ => return false,
          }
        }
        compiled_expr_is_integer(&args[1], &scope)
      }
      _ => false,
    },
    _ => false,
  }
}

/// Convert exact numbers to machine reals, descending into lists so a
/// rank-n `_Real` argument arrives numeric throughout — the sample grid a
/// compiled Mandelbrot iteration is handed is full of exact rationals.
fn coerce_to_real(expr: &Expr) -> Expr {
  match expr {
    Expr::Integer(n) => Expr::Real(*n as f64),
    Expr::BigInteger(n) => {
      use std::str::FromStr;
      Expr::Real(f64::from_str(&n.to_string()).unwrap_or(f64::NAN))
    }
    Expr::FunctionCall { name, args }
      if name == "Rational" && args.len() == 2 =>
    {
      if let (Expr::Integer(n), Expr::Integer(d)) = (&args[0], &args[1]) {
        Expr::Real(*n as f64 / *d as f64)
      } else {
        expr.clone()
      }
    }
    Expr::List(items) => Expr::List(items.iter().map(coerce_to_real).collect()),
    // Any other exact number — a complex `2 + I`, a radical — is a machine
    // number in compiled code too.
    other
      if crate::functions::predicate_ast::is_numeric_q(other)
        && !crate::functions::math_ast::numeric_utils::contains_inexact_real(
          other,
        ) =>
    {
      crate::functions::math_ast::n_eval(other).unwrap_or_else(|_| other.clone())
    }
    other => other.clone(),
  }
}

pub(crate) fn max_slot_index(expr: &Expr) -> usize {
  fn walk(e: &Expr, max: &mut usize) {
    match e {
      Expr::Slot(n) | Expr::SlotSequence(n) if *n > *max => {
        *max = *n;
      }
      Expr::List(items) => items.iter().for_each(|i| walk(i, max)),
      Expr::FunctionCall { args, .. } => args.iter().for_each(|i| walk(i, max)),
      Expr::BinaryOp { left, right, .. } => {
        walk(left, max);
        walk(right, max);
      }
      Expr::UnaryOp { operand, .. } => walk(operand, max),
      Expr::Function { body } => walk(body, max),
      Expr::NamedFunction { body, .. } => walk(body, max),
      Expr::CurriedCall { func, args } => {
        walk(func, max);
        for i in args {
          walk(i, max);
        }
      }
      Expr::Rule {
        pattern,
        replacement,
      }
      | Expr::RuleDelayed {
        pattern,
        replacement,
      } => {
        walk(pattern, max);
        walk(replacement, max);
      }
      Expr::Association(items) => items.iter().for_each(|(k, v)| {
        walk(k, max);
        walk(v, max);
      }),
      Expr::CompoundExpr(items) => items.iter().for_each(|i| walk(i, max)),
      _ => {}
    }
  }
  let mut m = 0;
  walk(expr, &mut m);
  m
}

/// Emit Function::slot1 / Function::slota messages for named slots (`#key`)
/// in an anonymous-function body that cannot be filled from `args`, matching
/// wolframscript: one message per unfillable named-slot occurrence.
/// `Function::slotn` for every numbered slot the arguments cannot fill, in
/// the order they appear: `(#1 + #2 &)[10]` stays `10 + #2` with that
/// message. A slot sequence `##n` takes the arguments from the n-th on, so
/// it needs at least n - 1 of them; `({##3} &)[1]` stays `{##3}` with
/// `Function::slots`. Each occurrence gets its own message, repeated slots
/// included, until `General::stop` cuts them off.
fn emit_unfilled_slot_message(body: &Expr, args: &[Expr]) {
  enum Unfilled {
    Slot(usize),
    Sequence(usize),
  }
  fn collect_unfilled(e: &Expr, available: usize, out: &mut Vec<Unfilled>) {
    match e {
      // A shared inert list (e.g. a large array bound through `With`) holds
      // no slots; walking it on every call made `/@` over it quadratic.
      Expr::List(items) if crate::evaluator::is_shared_inert_list(items) => {}
      Expr::Slot(n) => {
        if *n > available {
          out.push(Unfilled::Slot(*n));
        }
      }
      Expr::SlotSequence(n) => {
        if *n > available + 1 {
          out.push(Unfilled::Sequence(*n));
        }
      }
      Expr::FunctionCall { name, args }
        if (name == "Slot" || name == "SlotSequence") && args.len() == 1 =>
      {
        if let Expr::Integer(n) = &args[0]
          && *n > 0
        {
          let n = *n as usize;
          if name == "Slot" && n > available {
            out.push(Unfilled::Slot(n));
          } else if name == "SlotSequence" && n > available + 1 {
            out.push(Unfilled::Sequence(n));
          }
        }
      }
      // A nested pure function's slots are its own.
      Expr::Function { .. } => {}
      Expr::FunctionCall { name, .. } if name == "Function" => {}
      _ => {
        for c in crate::syntax::expr_children(e) {
          collect_unfilled(c, available, out);
        }
      }
    }
  }
  let mut unfilled = Vec::new();
  collect_unfilled(body, args.len(), &mut unfilled);
  if unfilled.is_empty() {
    return;
  }
  let function = Expr::Function {
    body: Box::new(body.clone()),
  };
  let application = Expr::CurriedCall {
    func: Box::new(function.clone()),
    args: args.to_vec(),
  };
  use crate::syntax::MessagePiece;
  for slot in unfilled {
    crate::emit_message(&crate::syntax::format_message_pieces(&[
      MessagePiece::Text(match slot {
        Unfilled::Slot(n) => format!("Function::slotn: Slot number {n} in "),
        Unfilled::Sequence(n) => {
          format!("Function::slots: SlotSequence[{n}] in ")
        }
      }),
      MessagePiece::Expr(&function),
      MessagePiece::Text(" cannot be filled from ".to_string()),
      MessagePiece::Expr(&application),
      MessagePiece::Text(".".to_string()),
    ]));
  }
}

fn emit_named_slot_messages(body: &Expr, args: &[Expr]) {
  emit_unfilled_slot_message(body, args);
  let mut keys = Vec::new();
  crate::syntax::collect_named_slot_keys(body, &mut keys);
  if keys.is_empty() {
    return;
  }
  let body_str = crate::syntax::expr_to_message_form(body);
  if let Some(Expr::Association(items)) = args.first() {
    let assoc_str = crate::syntax::format_expr(
      args.first().unwrap(),
      crate::syntax::ExprForm::Output,
    );
    for key in keys {
      let filled = items
        .iter()
        .any(|(k, _)| matches!(k, Expr::String(s) if s == &key));
      if !filled {
        crate::emit_message(&format!(
          "Function::slota: Named slot {key} in {body_str} &  cannot be filled from {assoc_str}."
        ));
      }
    }
  } else {
    let args_str: Vec<String> = args
      .iter()
      .map(crate::syntax::expr_to_message_form)
      .collect();
    for _ in keys {
      crate::emit_message(&format!(
        "Function::slot1: ({} & )[{}] is expected to have an Association as the first argument.",
        body_str,
        args_str.join(", ")
      ));
    }
  }
}

/// Apply `Derivative[n1, …, nk]` to a pure function body symbolically.
///
/// For each slot index `i` with `n_i > 0` we substitute `Slot(i)` for a fresh
/// dummy and try to factor the current expression as `c * dummy_i^p` where
/// `c` is constant in `dummy_i`. If the factorization succeeds we replace
/// the `dummy_i^p` part with the wolframscript-style right-nested chain
/// `p*((p-1)*…*dummy_i^(p-n_i))` (or `0` when `n_i > p`). When the body
/// can't be peeled apart that way we fall back to `differentiate_expr`
/// repeated `n_i` times, which yields the simplified derivative.
///
/// Returns `None` if a fallback differentiation step fails (e.g. unknown
/// function head), letting the caller keep the unevaluated form.
pub(crate) fn differentiate_function_body(
  body: &Expr,
  orders: &[i128],
) -> Option<Expr> {
  use crate::evaluator::dispatch::calculus_functions::{
    build_var_power_derivative_chain, extract_var_power_factor,
  };

  // Every slot of the body gets a dummy — also those not differentiated —
  // so the result's factors are ordered as the symbols order, the way
  // wolframscript builds it (`Derivative[1][#2 Sin[#1] + Cos[#2] &]` is
  // `#2*Cos[#1] &`), not as bare slots would.
  let dummies: Vec<String> = (0..orders.len().max(max_slot_index(body)))
    .map(|i| format!("__d_slot_{}__", i + 1))
    .collect();
  let dummy_exprs: Vec<Expr> = dummies
    .iter()
    .map(|d| Expr::Identifier(d.clone()))
    .collect();
  let mut current = crate::syntax::substitute_slots(body, &dummy_exprs);

  for (i, &n_i) in orders.iter().enumerate() {
    // A negative order integrates.
    for _ in n_i..0 {
      current = crate::evaluator::evaluate_function_call_ast(
        "Integrate",
        &[current, dummy_exprs[i].clone()],
      )
      .ok()?;
      if crate::functions::dsolve_tools::mentions_head(&current, "Integrate") {
        return None;
      }
    }
    if n_i <= 0 {
      continue;
    }
    let dummy = &dummies[i];
    let dummy_expr = &dummy_exprs[i];
    if let Some((factor, p)) = extract_var_power_factor(&current, dummy)
      && let Some(chain) = build_var_power_derivative_chain(dummy_expr, p, n_i)
    {
      // Wolframscript keeps the literal `1` factor that appears when an
      // earlier slot's chain reduced to `1` (e.g.
      // `Derivative[1,2][#1*#2^3 &]` → `1*(3*(2*#2)) &`), so preserve `factor`
      // even when it's `Integer(1)` — as long as it is an actual factor of a
      // product, not the implicit one of a bare power
      // (`Derivative[2][#^3 &]` → `3*(2*#1) &`).
      let is_product = matches!(&current, Expr::FunctionCall { name, .. } if name == "Times")
        || matches!(
          &current,
          Expr::BinaryOp {
            op: BinaryOperator::Times,
            ..
          }
        );
      current = if matches!(chain, Expr::Integer(0)) {
        Expr::Integer(0)
      } else if matches!(factor, Expr::Integer(1)) && !is_product {
        chain
      } else {
        times2(factor, chain)
      };
      continue;
    }
    for _ in 0..n_i {
      current = match crate::functions::calculus_ast::differentiate_expr(
        &current, dummy,
      ) {
        Ok(v) => v,
        Err(_) => return None,
      };
    }
  }

  for (i, dummy) in dummies.iter().enumerate() {
    current =
      crate::syntax::substitute_variable(&current, dummy, &Expr::Slot(i + 1));
  }
  Some(current)
}

/// Apply `Derivative[n1, …, nk]` to a named-parameter pure function
/// (`Function[{x1, …, xk}, body]`) symbolically. Mirrors
/// `differentiate_function_body` above, but differentiates directly with
/// respect to the function's own parameter names — no dummy/slot
/// substitution is needed since the parameters are already unique
/// identifiers naming their positions.
fn differentiate_named_function_body(
  body: &Expr,
  params: &[String],
  orders: &[i128],
) -> Option<Expr> {
  use crate::evaluator::dispatch::calculus_functions::{
    build_var_power_derivative_chain, extract_var_power_factor,
  };

  let mut current = body.clone();

  for (param, &n_i) in params.iter().zip(orders.iter()) {
    // A negative order integrates.
    for _ in n_i..0 {
      current = crate::evaluator::evaluate_function_call_ast(
        "Integrate",
        &[current, Expr::Identifier(param.clone())],
      )
      .ok()?;
      if crate::functions::dsolve_tools::mentions_head(&current, "Integrate") {
        return None;
      }
    }
    if n_i <= 0 {
      continue;
    }
    let var_expr = Expr::Identifier(param.clone());
    if let Some((factor, p)) = extract_var_power_factor(&current, param)
      && let Some(chain) = build_var_power_derivative_chain(&var_expr, p, n_i)
    {
      current = if matches!(chain, Expr::Integer(0)) {
        Expr::Integer(0)
      } else {
        times2(factor, chain)
      };
      continue;
    }
    for _ in 0..n_i {
      current = match crate::functions::calculus_ast::differentiate_expr(
        &current, param,
      ) {
        Ok(v) => v,
        Err(_) => return None,
      };
    }
  }

  Some(current)
}

/// Split an expression by its head. E.g., split_by_head(a + b, "Plus") = [a, b]
fn split_by_head(expr: &Expr, head: &str) -> Vec<Expr> {
  // Operators like `|` (Alternatives) or `+` (Plus) are stored as (possibly
  // nested) BinaryOp nodes rather than FunctionCall nodes. Map the operator to
  // its head name so Distribute can split e.g. `a | b | c` into {a, b, c}.
  let binop_head = |op: &BinaryOperator| -> Option<&'static str> {
    match op {
      BinaryOperator::Plus => Some("Plus"),
      BinaryOperator::Times => Some("Times"),
      BinaryOperator::And => Some("And"),
      BinaryOperator::Or => Some("Or"),
      BinaryOperator::StringJoin => Some("StringJoin"),
      BinaryOperator::Alternatives => Some("Alternatives"),
      _ => None,
    }
  };
  match expr {
    Expr::FunctionCall { name, args } if name == head => args.to_vec(),
    Expr::List(items) if head == "List" => items.to_vec(),
    Expr::BinaryOp { op, left, right } if binop_head(op) == Some(head) => {
      let mut parts = split_by_head(left, head);
      parts.extend(split_by_head(right, head));
      parts
    }
    _ => vec![expr.clone()],
  }
}

/// Apply Apply operation on AST (func @@ list)
pub fn apply_apply_ast(
  func: &Expr,
  list: &Expr,
) -> Result<Expr, InterpreterError> {
  // Delegate the "what are this expression's parts" question to the same
  // helper the bracket form `Apply[f, list]` uses (`apply_ast` below), so a
  // head this operator doesn't special-case itself — notably `Rule`/
  // `RuleDelayed` (`f @@ (a -> b)` -> `f[a, b]`) and `Association` — still
  // gets the same parts both forms agree are its children.
  let items: crate::ExprList = if let Expr::Association(pairs) = list {
    pairs.iter().map(|(_, v)| v.clone()).collect()
  } else {
    match crate::functions::list_helpers_ast::expr_children(list) {
      Some(items) => items.into(),
      // Atoms have no children; Apply on an atom returns the atom unchanged
      None => return Ok(list.clone()),
    }
  };

  // Apply converts List[a, b, c] to func[a, b, c]
  match func {
    Expr::Identifier(func_name) => {
      // Resolve variable holding a function name: f = Plus; f @@ {1,2} → 3
      let name = resolve_identifier_to_func_name(func_name)
        .unwrap_or_else(|| func_name.clone());
      // Build `name[items]` and evaluate it through the full pipeline so the
      // new head's attributes govern argument evaluation: a non-holding head
      // evaluates items the source head kept unevaluated
      // (List @@ Hold[1 + 1] -> {2}), while a holding head leaves them
      // untouched (Hold @@ Hold[1 + 1] -> Hold[1 + 1]).
      evaluate_expr_to_expr(&Expr::FunctionCall { name, args: items })
    }
    Expr::Function { body } => {
      // Anonymous function applied to a list
      // For single-arg anonymous functions, apply to first element
      if items.len() == 1 {
        apply_function_to_arg(func, &items[0])
      } else {
        // Multiple args - substitute each slot
        let substituted = crate::syntax::apply_slots(func, body, &items);
        evaluate_expr_to_expr(&substituted)
      }
    }
    Expr::NamedFunction { params, body, .. } => {
      // Named-parameter function applied to list items
      let bindings: Vec<(&str, &Expr)> = params
        .iter()
        .zip(items.iter())
        .map(|(p, a)| (p.as_str(), a))
        .collect();
      let substituted = crate::syntax::substitute_parameters(body, &bindings);
      evaluate_expr_to_expr(&substituted)
    }
    // Apply replaces the head of `list` with the whole `func`, whatever it
    // is: `g[a] @@ {1, 2}` → `g[a][1, 2]`, `Composition[f, g] @@ {1, 2}` →
    // `f[g[1, 2]]`. Build the curried application and evaluate it so
    // applicable heads reduce while inert heads stay symbolic.
    _ => apply_curried_call(func, &items),
  }
}

/// Apply MapApply operation on AST (f @@@ {{a, b}, {c, d}} -> {f[a, b], f[c, d]})
pub fn apply_map_apply_ast(
  func: &Expr,
  list: &Expr,
) -> Result<Expr, InterpreterError> {
  let items = match list {
    Expr::List(items) => items.clone(),
    // `f @@@ expr` is `Apply[f, expr, {1}]`: it replaces the head of each
    // element of any expression, not just of a list.
    _ => {
      return crate::functions::list_helpers_ast::apply_at_level_ast(
        func,
        list,
        &Expr::List(vec![Expr::Integer(1)].into()),
      );
    }
  };

  // MapApply applies func to each sublist
  let results: Result<Vec<Expr>, InterpreterError> = items
    .iter()
    .map(|item| apply_apply_ast(func, item))
    .collect();

  Ok(Expr::List(results?.into()))
}

/// Apply Postfix operation on AST (expr // func)
pub fn apply_postfix_ast(
  expr: &Expr,
  func: &Expr,
) -> Result<Expr, InterpreterError> {
  // `expr // f` is `f[expr]`, so a `Sequence` argument spreads into f's
  // arguments the way it would if the call had been written out.
  if let Expr::FunctionCall { name, args } = expr
    && name == "Sequence"
    && let Expr::Identifier(head) = func
  {
    return evaluate_function_call_ast(
      head,
      &args.iter().cloned().collect::<Vec<_>>(),
    );
  }
  apply_function_to_arg(func, expr)
}

/// Apply a function to an argument (helper for Map, Postfix, etc.)
fn is_sequence_call(e: &Expr) -> bool {
  matches!(e, Expr::FunctionCall { name, .. } if name == "Sequence")
}

/// `args` with every `Sequence[…]` replaced by its elements.
fn splice_sequence_args(args: &[Expr]) -> Vec<Expr> {
  let mut out = Vec::with_capacity(args.len());
  for a in args {
    match a {
      Expr::FunctionCall { name, args: inner } if name == "Sequence" => {
        out.extend(inner.iter().cloned());
      }
      other => out.push(other.clone()),
    }
  }
  out
}

/// [`apply_function_to_arg`] for an argument that is not needed anymore: a
/// symbol without rules wraps it instead of copying it, which made
/// `Nest[f, x, n]` quadratic in `n`.
pub(crate) fn apply_function_to_owned_arg(
  func: &Expr,
  arg: Expr,
) -> Result<Expr, InterpreterError> {
  if let Expr::Identifier(name) = func
    && ENV.with(|e| !e.borrow().contains_key(name))
  {
    let resolved = resolve_identifier_to_func_name(name);
    let name = resolved.as_deref().unwrap_or(name);
    return crate::evaluator::dispatch::evaluate_function_call_owned(
      name,
      vec![arg],
    );
  }
  apply_function_to_arg(func, &arg)
}

pub fn apply_function_to_arg(
  func: &Expr,
  arg: &Expr,
) -> Result<Expr, InterpreterError> {
  // `FixedPoint[1, x]` builds the curried calls `1[1[x]]` without evaluating
  // any of them, so an enclosing TimeConstrained limit is checked here.
  crate::evaluator::resource_limits::check_limits()?;
  // A `Sequence` argument may fill several slots, and an `Unevaluated`
  // one loses its wrapper: both are handled by the general application.
  if matches!(func, Expr::Function { .. } | Expr::NamedFunction { .. })
    && (is_sequence_call(arg)
      || matches!(arg, Expr::FunctionCall { name, args }
        if name == "Unevaluated" && args.len() == 1))
  {
    return apply_curried_call(func, std::slice::from_ref(arg));
  }
  match func {
    Expr::Identifier(name) => {
      // Check if this identifier is a variable holding another function/value.
      // The symbol is evaluated rather than its stored body applied as it
      // stands: a delayed value (`tpl := tpl = StringTemplate[…]`, the
      // memoization idiom) yields the function it computes, not the `Set`.
      let resolved = ENV.with(|e| e.borrow().get(name).cloned());
      match &resolved {
        Some(StoredValue::ExprVal(expr)) if !matches!(expr, Expr::Identifier(n) if n == name) =>
        {
          let value = evaluate_expr_to_expr(func)?;
          if !matches!(&value, Expr::Identifier(n) if n == name) {
            return apply_function_to_arg(&value, arg);
          }
        }
        _ => {}
      }
      // Resolve variable holding a function name: t = Flatten; t @ x → Flatten[x]
      if let Some(resolved_name) = resolve_identifier_to_func_name(name) {
        return evaluate_function_call_ast(
          &resolved_name,
          std::slice::from_ref(arg),
        );
      }
      // Simple function name: f applied to arg
      evaluate_function_call_ast(name, std::slice::from_ref(arg))
    }
    Expr::Function { body } => {
      // Anonymous function: first substitute #0 with the whole function (to
      // support recursion like If[#1<=1, 1, #1 #0[#1-1]]&), then substitute
      // the remaining numeric slots with arg. Skip the self-substitution
      // pass when #0 is absent — avoids a full tree clone per call.
      emit_named_slot_messages(body, std::slice::from_ref(arg));
      let substituted = if crate::syntax::contains_slot_zero(body) {
        let self_substituted =
          crate::syntax::substitute_slot_zero_with_self(body, func);
        crate::syntax::substitute_slots(
          &self_substituted,
          std::slice::from_ref(arg),
        )
      } else {
        crate::syntax::substitute_slots(body, std::slice::from_ref(arg))
      };
      evaluate_expr_to_expr(&substituted)
    }
    Expr::NamedFunction { params, body, .. } => {
      // Named-parameter function: substitute params with arg
      if params.len() > 1 {
        // Too many parameters for a single argument — return unevaluated
        crate::emit_message(&crate::syntax::format_message_pieces(&[
          crate::syntax::MessagePiece::Text(format!(
            "Function::fpct: Too many parameters in {{{}}} to be filled from Function[{{{}}}, ",
            params.join(", "),
            params.join(", ")
          )),
          crate::syntax::MessagePiece::Expr(body),
          crate::syntax::MessagePiece::Text("][".to_string()),
          crate::syntax::MessagePiece::Expr(arg),
          crate::syntax::MessagePiece::Text("].".to_string()),
        ]));
        return Ok(Expr::CurriedCall {
          func: Box::new(func.clone()),
          args: vec![arg.clone()],
        });
      }
      let mut substituted = (**body).clone();
      if let Some(param) = params.first() {
        substituted = crate::syntax::substitute_parameters(
          &substituted,
          &[(param.as_str(), arg)],
        );
      }
      evaluate_expr_to_expr(&substituted)
    }
    Expr::FunctionCall { name, args } => {
      // Operator forms that evaluate to an actual function: evaluate the head
      // first, then apply the result. `FindSequenceFunction[seq]` becomes a
      // pure function, so `FindSequenceFunction[seq][k]` must apply it rather
      // than flatten to the (erroring) 2-arg `FindSequenceFunction[seq, k]`.
      if name == "FindSequenceFunction" && args.len() == 1 {
        let evaluated = evaluate_function_call_ast(name, args)?;
        if !matches!(&evaluated, Expr::FunctionCall { name: n, .. } if n == name)
        {
          return apply_function_to_arg(&evaluated, arg);
        }
      }
      // A `Function[params, body]` written as a FunctionCall (e.g. the named
      // form `Function[i, body]`) must be *applied* to the argument — binding
      // its parameters — not have the argument appended as another part.
      // This is what makes `Function[i, body] /@ list` work (Map applies the
      // function to each element).
      if name == "Function" && args.len() >= 2 {
        return apply_curried_call(func, std::slice::from_ref(arg));
      }
      // Composition[f, g, …][x] = f[g[…[x]]] and the left-to-right
      // RightComposition variant. apply_curried_call already reduces these;
      // without this, the generic fallback below would append the argument
      // (producing the unreduced Composition[f, g, x]), so e.g.
      // `Map[Length@*Union, …]` or `MaximalBy[…, Length@*Union]` failed.
      if (name == "Composition" || name == "RightComposition")
        && !args.is_empty()
      {
        return apply_curried_call(func, std::slice::from_ref(arg));
      }
      // MapAt[f, pos] / SubsetMap[f, pos] operator form: the applied
      // expression goes in the middle.
      if (name == "MapAt" || name == "SubsetMap") && args.len() == 2 {
        let new_args = vec![args[0].clone(), arg.clone(), args[1].clone()];
        return apply_operator_form(
          func,
          std::slice::from_ref(arg),
          name,
          &new_args,
        );
      }
      // Insert[elem, pos] operator form: prepend the applied expression
      if name == "Insert" && args.len() == 2 {
        let new_args = vec![arg.clone(), args[0].clone(), args[1].clone()];
        return apply_operator_form(
          func,
          std::slice::from_ref(arg),
          name,
          &new_args,
        );
      }
      // Nest[f, n][x] -> Nest[f, x, n]: the applied expression goes in the
      // middle (likewise NestList[f, n][x] -> NestList[f, x, n]).
      if (name == "Nest" || name == "NestList") && args.len() == 2 {
        let new_args = vec![args[0].clone(), arg.clone(), args[1].clone()];
        return apply_operator_form(
          func,
          std::slice::from_ref(arg),
          name,
          &new_args,
        );
      }
      // StringReplacePart[snew, pos][s] -> StringReplacePart[s, snew, pos]
      if name == "StringReplacePart" && args.len() == 2 {
        let new_args = vec![arg.clone(), args[0].clone(), args[1].clone()];
        return apply_operator_form(
          func,
          std::slice::from_ref(arg),
          name,
          &new_args,
        );
      }
      // Fold[f][list] -> Fold[f, list] (and likewise FoldList): the operator
      // form appends the applied list after the accumulating function.
      if (name == "Fold" || name == "FoldList") && args.len() == 1 {
        let new_args = vec![args[0].clone(), arg.clone()];
        return apply_operator_form(
          func,
          std::slice::from_ref(arg),
          name,
          &new_args,
        );
      }
      // NearestTo[x][data] -> Nearest[data, x] (operator form of Nearest),
      // so `Map[NearestTo[x], lists]` finds the nearest in each list.
      if name == "NearestTo"
        && (args.len() == 1 || args.len() == 2)
        && !crate::evaluator::dispatch::argument_messages::is_invalid_nearest_to(
          args,
        )
      {
        let mut new_args = vec![arg.clone()];
        new_args.extend(args.iter().cloned());
        return apply_operator_form(
          func,
          std::slice::from_ref(arg),
          "Nearest",
          &new_args,
        );
      }
      // A wolframscript NearestFunction[…, Hold[Nearest[spec…]]] (as stored
      // in a notebook) is the NearestFunction of its recorded construction.
      if let Some(recorded) = recorded_nearest(name, args) {
        return apply_nearest_function(
          func,
          &recorded,
          std::slice::from_ref(arg),
        );
      }
      // Nearest[data, opts…] is a NearestFunction; applying it forwards to the
      // direct form: Nearest[data, opts…][x] -> Nearest[data, x, opts…].
      if name == "Nearest" && is_nearest_function_head(args) {
        let mut new_args = vec![args[0].clone(), arg.clone()];
        new_args.extend(args[1..].iter().cloned());
        let result = evaluate_function_call_ast("Nearest", &new_args)?;
        return Ok(keep_nearest_function_applied(
          result,
          name,
          args,
          std::slice::from_ref(arg),
        ));
      }
      // Distribution operator forms: CDF[dist][x] -> CDF[dist, x], and the
      // same for PDF / Quantile / InverseCDF / SurvivalFunction /
      // HazardFunction. The applied argument is appended. Guarded so the head
      // already holds a distribution object (a FunctionCall like
      // NormalDistribution[0, 1]).
      if matches!(
        name.as_str(),
        "CDF"
          | "PDF"
          | "Quantile"
          | "InverseCDF"
          | "SurvivalFunction"
          | "HazardFunction"
      ) && args.len() == 1
        && matches!(&args[0], Expr::FunctionCall { .. })
      {
        let new_args = vec![args[0].clone(), arg.clone()];
        return evaluate_function_call_ast(name, &new_args);
      }
      // LinearSolve[m][b] -> LinearSolve[m, b] (operator form), and
      // LinearSolve[m, opts][b] -> LinearSolve[m, b, opts] when the
      // trailing arguments are options (e.g. Method -> "Cholesky") rather
      // than the right-hand side.
      if name == "LinearSolve"
        && let Some(new_args) = linear_solve_operator_args(args, arg)
      {
        return evaluate_function_call_ast(name, &new_args);
      }
      // Curried function: f[a] applied to b becomes f[a, b]
      // Special case: operator forms where f[x][y] becomes f[y, x]
      // (the applied argument becomes the first parameter)
      if is_subject_first_operator(name)
        && args.len() == 1
        && operator_form_accepts_subject(name, arg)
      {
        // Operator form: prepend the argument instead of appending
        let new_args = vec![arg.clone(), args[0].clone()];
        apply_operator_form(func, std::slice::from_ref(arg), name, &new_args)
      } else {
        // A composite head h[…] applied to an argument is a curried call
        // h[…][arg] (e.g. `g[a] /@ {1, 2}` → {g[a][1], g[a][2]}), not the
        // flattened h[…, arg]. apply_curried_call reduces operator heads
        // (Composition, OperatorApplied, …) and leaves inert heads symbolic.
        apply_curried_call(func, std::slice::from_ref(arg))
      }
    }
    Expr::Association(_) => {
      // An association used as a function is a key lookup: `assoc[key]`.
      // Needed when an association is the function in Map etc.
      // (`assoc /@ {k1, k2}` → {assoc[k1], assoc[k2]}). apply_curried_call
      // already implements the lookup (and Missing[…] for absent keys).
      apply_curried_call(func, std::slice::from_ref(arg))
    }
    Expr::CurriedCall { .. } => {
      // A curried operator used as a mapping function, e.g.
      // `Map[Curry[Power][2], list]` or `OperatorApplied[f][a] /@ list`.
      // Route through apply_curried_call so a partially-applied curry
      // operator fires once its final argument arrives, and any other
      // curried head accumulates the extra argument.
      apply_curried_call(func, std::slice::from_ref(arg))
    }
    // A compound arithmetic/relational head stays an inert curried call,
    // e.g. `(f + g) @ x` → `(f + g)[x]`. Stringifying it would mistake
    // "f + g" for a function name.
    Expr::BinaryOp { .. }
    | Expr::UnaryOp { .. }
    | Expr::Comparison { .. }
    | Expr::String(_)
    | Expr::Integer(_)
    | Expr::BigInteger(_)
    | Expr::Real(_)
    | Expr::BigFloat(..) => Ok(Expr::CurriedCall {
      func: Box::new(func.clone()),
      args: vec![arg.clone()],
    }),
    _ => {
      // Fallback: create a function call expression
      let func_str = expr_to_string(func);
      if let Some(name) = func_str.strip_suffix('&') {
        // It's an anonymous function like "#^2&"
        let body = string_to_expr(name)?;
        let substituted =
          crate::syntax::substitute_slots(&body, std::slice::from_ref(arg));
        evaluate_expr_to_expr(&substituted)
      } else {
        // Treat as a function name
        evaluate_function_call_ast(&func_str, std::slice::from_ref(arg))
      }
    }
  }
}

/// Parse a `Curry[...]` operator form — possibly mid-accumulation — into its
/// target function `f`, the slot permutation, and any already-collected args.
/// Returns `None` when `func` is not a Curry form.
///
/// The permutation is 1-indexed in application order: output position `i`
/// receives the `perm[i]`-th argument supplied (so `arranged[i] =
/// collected[perm[i] - 1]`). A bare `Curry[f]` reverses two arguments
/// (`{2, 1}`); `Curry[f, n]` collects `n` arguments in order (`{1, …, n}`);
/// `Curry[f, {p1, …}]` uses the explicit permutation.
fn parse_curry_form(func: &Expr) -> Option<(Expr, Vec<usize>, Vec<Expr>)> {
  let parse_base = |name: &str, cargs: &[Expr]| -> Option<(Expr, Vec<usize>)> {
    match cargs.len() {
      // A bare `Curry[f]` / `OperatorApplied[f]` reverses two arguments, but
      // `CurryApplied[f]` (no count) does not curry — it stays inert.
      1 if name == "CurryApplied" => None,
      1 => Some((cargs[0].clone(), vec![2, 1])),
      2 => {
        let perm = match &cargs[1] {
          Expr::Integer(n) if *n >= 1 => (1..=*n as usize).collect(),
          Expr::List(items) if !items.is_empty() => {
            // (None of `OperatorApplied` is empty: that is `f[]` already.)
            let mut p = Vec::with_capacity(items.len());
            for it in items {
              match it {
                Expr::Integer(k) if *k >= 1 => p.push(*k as usize),
                _ => return None,
              }
            }
            p
          }
          _ => return None,
        };
        Some((cargs[0].clone(), perm))
      }
      _ => None,
    }
  };
  // `OperatorApplied` is the public-facing spelling of the same operator:
  // `OperatorApplied[f]` reverses two args, `OperatorApplied[f, n]` collects n
  // in order, `OperatorApplied[f, {perm}]` uses the explicit permutation.
  let is_curry =
    |n: &str| n == "Curry" || n == "OperatorApplied" || n == "CurryApplied";
  match func {
    Expr::FunctionCall { name, args } if is_curry(name) => {
      parse_base(name, args).map(|(f, perm)| (f, perm, Vec::new()))
    }
    Expr::CurriedCall { func: inner, args } => match inner.as_ref() {
      Expr::FunctionCall { name, args: cargs } if is_curry(name) => {
        parse_base(name, cargs).map(|(f, perm)| (f, perm, args.clone()))
      }
      _ => None,
    },
    _ => None,
  }
}

/// Handle application of a `Curry[...]` operator form to `new_args`.
/// Returns `None` when `func` is not a Curry form (so normal dispatch runs).
fn try_apply_curry(
  func: &Expr,
  new_args: &[Expr],
) -> Option<Result<Expr, InterpreterError>> {
  // The arity alone waits for the function: `CurryApplied[2][f]`.
  if let Expr::FunctionCall { name, args } = func
    && name == "CurryApplied"
    && let [arity @ (Expr::Integer(_) | Expr::List(_))] = args.as_slice()
    && let [target, rest @ ..] = new_args
  {
    let curried = evaluate_expr_to_expr(&call(
      "CurryApplied",
      vec![target.clone(), arity.clone()],
    ));
    return Some(match curried {
      Ok(curried) if !rest.is_empty() => apply_curried_call(&curried, rest),
      other => other,
    });
  }
  let (f, perm, acc) = parse_curry_form(func)?;
  // As many arguments as the highest slot, which may appear repeatedly.
  let n = perm.iter().copied().max()?;
  let mut collected = acc;
  collected.extend_from_slice(new_args);

  if collected.len() < n {
    // Not enough arguments yet: keep accumulating under the bare `Curry[…]`
    // head (so `Head[Curry[f][a]]` stays `Curry[f]`).
    let base = match func {
      Expr::CurriedCall { func: inner, .. } => (**inner).clone(),
      other => other.clone(),
    };
    return Some(Ok(Expr::CurriedCall {
      func: Box::new(base),
      args: collected,
    }));
  }

  // Arrange the first `n` collected arguments by the permutation.
  let mut head_args = Vec::with_capacity(perm.len());
  for &src in &perm {
    if src < 1 || src > collected.len() {
      // Out-of-range slot: leave unevaluated.
      let base = match func {
        Expr::CurriedCall { func: inner, .. } => (**inner).clone(),
        other => other.clone(),
      };
      return Some(Ok(Expr::CurriedCall {
        func: Box::new(base),
        args: collected,
      }));
    }
    head_args.push(collected[src - 1].clone());
  }
  let leftover = collected[n..].to_vec();

  let applied = match apply_curried_call(&f, &head_args) {
    Ok(e) => e,
    Err(e) => return Some(Err(e)),
  };
  if leftover.is_empty() {
    Some(Ok(applied))
  } else {
    Some(apply_curried_call(&applied, &leftover))
  }
}

/// Apply a curried call: f[a][b, c] applies function result f[a] to args [b, c]
/// Handle application of a `ReverseApplied[f]` / `ReverseApplied[f, n]`
/// operator to `new_args`. `ReverseApplied[f]` reverses all supplied
/// arguments (`ReverseApplied[f][x1, …, xn]` = `f[xn, …, x1]`); the `n` form
/// reverses only the first `n`. Unlike Curry it does not accumulate — it
/// fires on the first application with whatever arguments are given.
fn try_apply_reverse_applied(
  func: &Expr,
  new_args: &[Expr],
) -> Option<Result<Expr, InterpreterError>> {
  let Expr::FunctionCall { name, args } = func else {
    return None;
  };
  if name != "ReverseApplied" {
    return None;
  }
  // n > 0 reverses the first n arguments, n < 0 the last -n.
  let (f, n) = match args.len() {
    1 => (&args[0], None),
    2 => match &args[1] {
      Expr::Integer(k) => (&args[0], Some(*k)),
      _ => return None,
    },
    _ => return None,
  };
  let mut head_args = new_args.to_vec();
  match n {
    None => head_args.reverse(),
    Some(n) if n >= 0 => {
      let k = (n as usize).min(head_args.len());
      head_args[..k].reverse();
    }
    Some(n) => {
      let len = head_args.len();
      let k = (n.unsigned_abs() as usize).min(len);
      head_args[len - k..].reverse();
    }
  }
  Some(apply_curried_call(f, &head_args))
}

/// Whether an operator form may fire on this subject. `Merge`'s only does on a
/// list of associations or rules; anything else reports `Merge::list1` and
/// stays a curried call, so `Merge[{<|a -> 1|>}][Total]` is not rewritten to
/// `Merge[Total, {<|a -> 1|>}]`.
fn operator_form_accepts_subject(name: &str, subject: &Expr) -> bool {
  if name != "Merge" {
    return true;
  }
  let is_rule =
    |e: &Expr| matches!(e, Expr::Rule { .. } | Expr::RuleDelayed { .. });
  let is_assoc_like = |e: &Expr| {
    matches!(e, Expr::Association(_))
      || is_rule(e)
      || matches!(e, Expr::List(items) if items.iter().all(&is_rule))
  };
  let accepted =
    matches!(subject, Expr::List(items) if items.iter().all(is_assoc_like));
  if !accepted {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      "Merge::list1: The argument ",
      subject,
      " is not a valid list of Associations or rules or lists of rules.",
    ));
  }
  accepted
}

/// Whether `func_args` is an opaque `LinearSolve[m]` / `LinearSolve[m,
/// opts]` object (a `LinearSolveFunction`) that `applied` (the right-hand
/// side vector) can be plugged into — and if so, the full `LinearSolve[m,
/// b, opts]` argument list to evaluate. `opts` are trailing
/// `Rule`/`RuleDelayed` options (e.g. `Method -> "Cholesky"`), distinct
/// from the right-hand side, which is always a bare `List`.
fn linear_solve_operator_args(
  func_args: &[Expr],
  applied: &Expr,
) -> Option<Vec<Expr>> {
  if func_args.is_empty()
    || !(matches!(&func_args[0], Expr::List(_))
      || matches!(&func_args[0], Expr::FunctionCall { name, .. } if name == "SparseArray"))
  {
    return None;
  }
  if !func_args[1..]
    .iter()
    .all(|a| matches!(a, Expr::Rule { .. } | Expr::RuleDelayed { .. }))
  {
    return None;
  }
  // A method that can't handle the matrix already failed (with its
  // message) when the operator was created; applying it stays unevaluated,
  // as wolframscript's `LinearSolve[m, Method -> "Cholesky"][b]` does.
  if !crate::functions::linear_algebra_ast::linear_solve_method_ok(
    &func_args[0],
    &func_args[1..],
    false,
  ) {
    return None;
  }
  let mut new_args = vec![func_args[0].clone(), applied.clone()];
  new_args.extend(func_args[1..].iter().cloned());
  Some(new_args)
}

/// Functions whose one-argument call is an operator form that takes the
/// subject *first* once applied: `f[spec][expr]` is `f[expr, spec]`
/// (`Select[EvenQ][list]` → `Select[list, EvenQ]`). Both application paths
/// consult this one list so they cannot drift apart.
/// Applies the operator form `func[args]`, which stands for the call
/// `name[call_args]`. A call that stays as it is leaves the form as written.
fn apply_operator_form(
  func: &Expr,
  args: &[Expr],
  name: &str,
  call_args: &[Expr],
) -> Result<Expr, InterpreterError> {
  // (`SubsetMap` leaves the ordinary call, and names it in its messages.)
  if name == "SubsetMap" {
    return evaluate_function_call_ast(name, call_args);
  }
  let _messages = crate::OperatorFormMessages::new(
    call(name, call_args.to_vec()),
    curried_call(func, args),
  );
  let result = evaluate_function_call_ast(name, call_args)?;
  // (Exceptions are `Fold[f][{}]`, which leaves `Fold[f, {}]`, and `Between`.)
  let leaves_call = name == "Between"
    || name == "Fold"
      && matches!(call_args.last(), Some(Expr::List(items)) if items.is_empty());
  Ok(if !leaves_call && is_same_call(&result, name, call_args) {
    curried_call(func, args)
  } else {
    result
  })
}

/// Did the call `name[args]` stay as it is?
fn is_same_call(result: &Expr, name: &str, args: &[Expr]) -> bool {
  matches!(result, Expr::FunctionCall { name: head, args: kept }
  if head == name
    && kept.len() == args.len()
    && kept.iter().zip(args).all(|(a, b)| {
      crate::evaluator::pattern_matching::expr_equal(a, b)
    }))
}

fn curried_call(func: &Expr, args: &[Expr]) -> Expr {
  Expr::CurriedCall {
    func: Box::new(func.clone()),
    args: args.to_vec(),
  }
}

fn is_subject_first_operator(name: &str) -> bool {
  matches!(
    name,
    "ReplaceAll"
      | "ReplaceRepeated"
      | "StringStartsQ"
      | "StringEndsQ"
      | "StringContainsQ"
      | "StringFreeQ"
      | "StringMatchQ"
      | "StringReplace"
      | "StringCases"
      | "StringPosition"
      | "StringDelete"
      | "SequenceReplace"
      | "MemberQ"
      | "Select"
      | "SelectFirst"
      | "AllTrue"
      | "AnyTrue"
      | "NoneTrue"
      | "Discard"
      | "KeyTake"
      | "KeyDrop"
      | "KeySelect"
      | "KeySortBy"
      | "Merge"
      | "Lookup"
      | "TakeLargest"
      | "TakeSmallest"
      | "SortBy"
      | "OrderingBy"
      | "GroupBy"
      | "CountsBy"
      | "MaximalBy"
      | "MinimalBy"
      | "Cases"
      | "DeleteCases"
      | "Position"
      | "FirstPosition"
      | "FreeQ"
      | "MatchQ"
      | "Count"
      | "AllMatch"
      | "AnyMatch"
      | "FlattenAt"
      | "Delete"
      | "ReplacePart"
      | "Extract"
      | "Append"
      | "Prepend"
      | "FirstCase"
      | "SubsetReplace"
      | "ContainsAll"
      | "ContainsAny"
      | "ContainsNone"
      | "ContainsOnly"
      | "ContainsExactly"
      | "GatherBy"
      | "SplitBy"
      | "DeleteDuplicatesBy"
      | "CountDistinctBy"
      | "KeyExistsQ"
      | "KeyMemberQ"
      | "KeyFreeQ"
      | "ReverseSortBy"
      | "ReplaceList"
      | "AllSameBy"
      | "DateSelect"
      | "Between"
  )
}

/// One-argument operator forms whose application to anything but a single
/// subject is an `argx` error in wolframscript (verified for zero and two
/// subjects). Operator forms with their own message (`Lookup::luarg`,
/// `MaximalBy::argb`, `MapThread::argt`) or none (`ContainsAll`, `SplitBy`)
/// are not listed.
fn is_one_subject_operator(name: &str) -> bool {
  (is_subject_first_operator(name)
    && !matches!(
      name,
      "Lookup"
        | "MaximalBy"
        | "MinimalBy"
        | "SubsetReplace"
        | "ContainsAll"
        | "ContainsAny"
        | "ContainsNone"
        | "ContainsOnly"
        | "ContainsExactly"
        | "SplitBy"
        | "CountDistinctBy"
        | "ReplaceList"
        | "AllSameBy"
        | "DateSelect"
    ))
    || matches!(
      name,
      "GreaterThan"
        | "LessThan"
        | "GreaterEqualThan"
        | "LessEqualThan"
        | "Map"
        | "Apply"
        | "MapIndexed"
        | "MapApply"
        | "Scan"
        | "Comap"
        | "ComapApply"
        | "KeyMap"
        | "AssociationMap"
        | "KeyValueMap"
        | "IntervalMemberQ"
    )
}

/// `DateObject[…]["Granularity"]`, and the clock components of a
/// `TimeObject[{h, m, s}, …]`. `None` for anything the caller should resolve
/// through `DateValue` instead.
fn date_object_tag_property(
  head: &str,
  obj_args: &[Expr],
  property: &str,
) -> Option<Expr> {
  if property == "Granularity" {
    return Some(match obj_args.get(1) {
      Some(Expr::String(tag)) => Expr::String(tag.clone()),
      // An untagged DateObject list is as fine-grained as its length.
      _ => Expr::String(
        match obj_args.first() {
          Some(Expr::List(items)) => match items.len() {
            1 => "Year",
            2 => "Month",
            3 => "Day",
            4 => "Hour",
            5 => "Minute",
            _ => "Instant",
          },
          _ => return None,
        }
        .to_string(),
      ),
    });
  }
  if head != "TimeObject" {
    return None;
  }
  let Some(Expr::List(components)) = obj_args.first() else {
    return None;
  };
  let index = match property {
    "Hour" => 0,
    "Minute" => 1,
    "Second" => 2,
    _ => return None,
  };
  components.get(index).cloned()
}

/// Whether a SubValue rule's instantiated body is the call it matched.
/// Structural comparison first; the rendered form decides only between two
/// curried calls with the same head (a held operator node and its call form
/// print alike), so a body that plainly differs costs no formatting — the
/// common case, and a hot one in recursive SubValue code.
fn rewrites_to_itself(raw: &Expr, actual: &Expr) -> bool {
  if crate::evaluator::pattern_matching::expr_equal(raw, actual) {
    return true;
  }
  match (raw, actual) {
    (
      Expr::CurriedCall { func: f1, args: a1 },
      Expr::CurriedCall { func: f2, args: a2 },
    ) if a1.len() == a2.len()
      && crate::evaluator::pattern_matching::expr_equal(f1, f2) =>
    {
      expr_to_string(raw) == expr_to_string(actual)
    }
    _ => false,
  }
}

/// Try to match `func[args...]` against a SubValue rule registered via
/// `f[a][b] := …` (also deeper curried nestings like `f[a][b][c] := …`).
/// Reconstructs the full curried call and matches it against each rule
/// stored under the outermost head; on a match, substitutes the bindings
/// into the body. `None` when there's no head to key on or no rule matches
/// (the caller then falls back to preserving the call symbolically).
fn try_sub_value_curried_match(
  func: &Expr,
  args: &[Expr],
) -> Option<Result<Expr, InterpreterError>> {
  let outer_head = {
    let mut inner: &Expr = func;
    loop {
      match inner {
        Expr::CurriedCall { func: f2, .. } => inner = f2.as_ref(),
        Expr::FunctionCall { name, .. } => break Some(name.clone()),
        _ => break None,
      }
    }
  };
  let head = outer_head?;
  let actual = Expr::CurriedCall {
    func: Box::new(func.clone()),
    args: args.to_vec(),
  };
  // Only the rules that can match are copied out: a pattern-free left-hand
  // side with a different atom where the call has one cannot, and a
  // thousand `Subscript[x, i, j][t] = …` definitions were each copied and
  // matched on every call. Neither can a rule with more or fewer argument
  // groups than the call, which every head `f[i][j]` of a memoized
  // `f[i_][j_][x_] := f[i][j][x] = …` is looked up against.
  let depth = curry_depth(&actual);
  let rules: Vec<(Expr, Expr)> = crate::evaluator::assignment::SUB_VALUES
    .with(|m| {
      m.borrow().get(&head).map(|rules| {
        rules
          .iter()
          .filter(|(lhs, ..)| {
            let same_depth = match (depth, curry_depth(lhs)) {
              (Some(call), Some(rule)) => call == rule,
              _ => true,
            };
            same_depth && !literal_atoms_rule_out(&actual, lhs)
          })
          .map(|(lhs, body, _)| (lhs.clone(), body.clone()))
          .collect()
      })
    })?;
  for (lhs, body) in &rules {
    if let Some(bindings) =
      crate::evaluator::pattern_matching::match_pattern(&actual, lhs)
    {
      // `f[a_][t_] := rhs /; test` applies only where the test, with the
      // bindings in place, comes out True; otherwise the next rule is tried.
      let body = match body {
        Expr::FunctionCall { name, args: cargs }
          if name == "Condition" && cargs.len() == 2 =>
        {
          match crate::evaluator::pattern_matching::apply_bindings(
            &cargs[1], &bindings,
          ) {
            Ok(Expr::Identifier(ref t)) if t == "True" => &cargs[0],
            Ok(_) => continue,
            Err(e) => return Some(Err(e)),
          }
        }
        _ => body,
      };
      // A rule that rewrites the call to itself is a fixed point when it is
      // literal (`Subscript[l, a][x] = Subscript[l, a][x]`); one with
      // patterns (`Subscript[l, a][x_] := Subscript[l, a][x]`) is applied
      // again and again until `$IterationLimit` stops it.
      if let Ok(raw) =
        crate::evaluator::pattern_matching::substitute_bindings_unevaluated(
          body, &bindings,
        )
        && rewrites_to_itself(&raw, &actual)
      {
        if crate::evaluator::pattern_matching::contains_pattern(lhs) {
          return Some(Ok(
            crate::evaluator::dispatch::evaluate_functions::iteration_limit_exceeded(),
          ));
        }
        return Some(Ok(raw));
      }
      // The rule body is a definition body: a `Return` in it ends the call
      // with its value.
      return Some(
        crate::evaluator::pattern_matching::apply_bindings(body, &bindings)
          .map(crate::evaluator::take_return),
      );
    }
  }
  None
}

/// How many argument groups a curried call `f[a…][b…]…` applies to its head
/// symbol; `None` when the innermost head is not a plain call.
fn curry_depth(e: &Expr) -> Option<usize> {
  let mut depth = 1;
  let mut cur = e;
  loop {
    match cur {
      Expr::CurriedCall { func, .. } => {
        depth += 1;
        cur = func;
      }
      Expr::FunctionCall { .. } => return Some(depth),
      _ => return None,
    }
  }
}

/// Whether two curried calls `f[a…][b…]…` of the same shape hold different
/// atoms (numbers, strings, symbols) in some argument position: then a
/// pattern-free one cannot match the other.
pub(crate) fn literal_atoms_differ(a: &Expr, b: &Expr) -> bool {
  fn atom(e: &Expr) -> bool {
    matches!(
      e,
      Expr::Integer(_) | Expr::String(_) | Expr::Identifier(_) | Expr::Real(_)
    )
  }
  fn args_differ(x: &[Expr], y: &[Expr]) -> bool {
    x.len() == y.len()
      && x.iter().zip(y).any(|(p, q)| {
        atom(p)
          && atom(q)
          && !match (p, q) {
            (Expr::Integer(x), Expr::Integer(y)) => x == y,
            (Expr::Real(x), Expr::Real(y)) => x == y,
            (Expr::String(x), Expr::String(y))
            | (Expr::Identifier(x), Expr::Identifier(y)) => x == y,
            _ => false,
          }
      })
  }
  match (a, b) {
    (
      Expr::CurriedCall { func: f1, args: a1 },
      Expr::CurriedCall { func: f2, args: a2 },
    ) => args_differ(a1, a2) || literal_atoms_differ(f1, f2),
    (
      Expr::FunctionCall { name: n1, args: a1 },
      Expr::FunctionCall { name: n2, args: a2 },
    ) => n1 == n2 && args_differ(a1, a2),
    _ => false,
  }
}

/// Whether a rule with left-hand side `lhs` (patterns allowed) cannot match
/// the curried call `actual` because a literal atom of `lhs` sits where
/// `actual` holds a different one. Only argument lists that line up
/// position by position count: none of a lhs's arguments may stand for a
/// sequence (or be optional), and the head may not be Orderless or Flat.
pub(crate) fn literal_atoms_rule_out(actual: &Expr, lhs: &Expr) -> bool {
  fn sequence_like(e: &Expr) -> bool {
    match e {
      Expr::Pattern { blank_type, .. }
      | Expr::PatternTest { blank_type, .. } => *blank_type != 1,
      Expr::PatternOptional { .. } => true,
      Expr::FunctionCall { name, args } => match name.as_str() {
        "BlankSequence"
        | "BlankNullSequence"
        | "Repeated"
        | "RepeatedNull"
        | "PatternSequence"
        | "Optional"
        | "Alternatives"
        | "OrderlessPatternSequence"
        | "Longest"
        | "Shortest" => true,
        "Pattern" | "Condition" | "PatternTest" => {
          args.first().is_some_and(sequence_like)
        }
        _ => false,
      },
      _ => false,
    }
  }
  fn atom(e: &Expr) -> bool {
    matches!(
      e,
      Expr::Integer(_) | Expr::String(_) | Expr::Identifier(_) | Expr::Real(_)
    )
  }
  fn same_atom(p: &Expr, q: &Expr) -> bool {
    match (p, q) {
      (Expr::Integer(x), Expr::Integer(y)) => x == y,
      (Expr::Real(x), Expr::Real(y)) => x == y,
      (Expr::String(x), Expr::String(y))
      | (Expr::Identifier(x), Expr::Identifier(y)) => x == y,
      _ => false,
    }
  }
  fn args_rule_out(actual: &[Expr], lhs: &[Expr]) -> bool {
    actual.len() == lhs.len()
      && !lhs.iter().any(sequence_like)
      && actual
        .iter()
        .zip(lhs)
        .any(|(p, q)| atom(p) && atom(q) && !same_atom(p, q))
  }
  match (actual, lhs) {
    (
      Expr::CurriedCall { func: f1, args: a1 },
      Expr::CurriedCall { func: f2, args: a2 },
    ) => args_rule_out(a1, a2) || literal_atoms_rule_out(f1, f2),
    (
      Expr::FunctionCall { name: n1, args: a1 },
      Expr::FunctionCall { name: n2, args: a2 },
    ) => {
      n1 == n2
        && !crate::evaluator::listable::is_builtin_orderless(n1)
        && !crate::evaluator::listable::is_builtin_flat(n1)
        && !crate::func_attrs_contains(
          n1,
          crate::evaluator::Attributes::Orderless,
        )
        && !crate::func_attrs_contains(n1, crate::evaluator::Attributes::Flat)
        && args_rule_out(a1, a2)
    }
    _ => false,
  }
}

/// Nest `funcs` around `args` in the order given and evaluate the result.
///
/// `Composition[f, g][x]` is the *expression* `f[g[x]]`, so it is assembled
/// whole and evaluated once: applying the functions one at a time would
/// evaluate `g[x]` before `f`'s hold attributes could reach it, and WLX's
/// `ToExpression[…, InputForm, FakeHold @* ToString]` depends on the
/// `ToString` staying unevaluated inside the `HoldAll` `FakeHold`.
fn compose_and_evaluate<'a>(
  funcs: impl Iterator<Item = &'a Expr>,
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  let mut built: Vec<Expr> = args.to_vec();
  for func in funcs {
    built = vec![crate::evaluator::pattern_matching::rebuild_call_with_head(
      func.clone(),
      built,
    )];
  }
  crate::evaluator::evaluate_expr_to_expr(&built[0])
}

/// `Derivative[n1, …, nk][Max | Min][x1, …, xk]`. `Max` and `Min` are
/// piecewise linear, so a first-order partial is `1` where its slot holds
/// the *first* extremal argument and `0` elsewhere, and any higher total
/// order is `0`. Written as wolframscript writes it: slot `j` is the first
/// maximum when `x_i - x_j < 0` for every earlier `i` and `x_j - x_i >= 0`
/// for every later one (reversed for `Min`), and the partial for slot `k`
/// is `Piecewise[{{0, C_1 || … || C_(k-1)}, {1, C_k}}, 0]` — the first case
/// dropped for k = 1, the second folded into the default for the last slot.
fn apply_extremum_partial_derivative(
  func_name: &str,
  orders: &[i128],
  args: &[Expr],
) -> Option<Result<Expr, InterpreterError>> {
  let total: i128 = orders.iter().sum();
  if total == 0 {
    return None;
  }
  if total > 1 {
    return Some(Ok(Expr::Integer(0)));
  }
  let slot = orders.iter().position(|n| *n == 1)?;
  let n = args.len();
  let is_max = func_name == "Max";
  let difference = |a: &Expr, b: &Expr| {
    plus(vec![a.clone(), times(vec![Expr::Integer(-1), b.clone()])])
  };
  let all = |mut conds: Vec<Expr>| {
    if conds.len() == 1 {
      conds.remove(0)
    } else {
      call("And", conds)
    }
  };
  let any = |mut conds: Vec<Expr>| {
    if conds.len() == 1 {
      conds.remove(0)
    } else {
      call("Or", conds)
    }
  };
  let first_extremum = |j: usize| -> Expr {
    let mut conds = Vec::with_capacity(n - 1);
    for i in 0..n {
      if i < j {
        let head = if is_max { "Less" } else { "Greater" };
        conds.push(call(
          head,
          vec![difference(&args[i], &args[j]), Expr::Integer(0)],
        ));
      } else if i > j {
        let head = if is_max { "GreaterEqual" } else { "LessEqual" };
        conds.push(call(
          head,
          vec![difference(&args[j], &args[i]), Expr::Integer(0)],
        ));
      }
    }
    all(conds)
  };
  let case = |value: i128, cond: Expr| {
    Expr::List(vec![Expr::Integer(value), cond].into())
  };
  let piecewise = |cases: Vec<Expr>, default: i128| {
    call(
      "Piecewise",
      vec![Expr::List(cases.into()), Expr::Integer(default)],
    )
  };
  let result = if n == 1 {
    Expr::Integer(1)
  } else if slot == 0 {
    piecewise(vec![case(1, first_extremum(0))], 0)
  } else {
    let earlier = any((0..slot).map(first_extremum).collect());
    if slot == n - 1 {
      piecewise(vec![case(0, earlier)], 1)
    } else {
      piecewise(vec![case(0, earlier), case(1, first_extremum(slot))], 0)
    }
  };
  Some(evaluate_expr_to_expr(&result))
}

/// `Derivative[n1, …, nk][f][x1, …, xk]` for a symbol `f` defined by a
/// `f[p1_, …, pk_] := body` rule: its partial derivative (see
/// `multi_derivative_of_definition`) at the arguments. Returns
/// `None` (leaving the expression inert) when `f` has no such definition.
fn try_apply_multi_derivative_of_definition(
  func: &Expr,
  args: &[Expr],
) -> Option<Result<Expr, InterpreterError>> {
  let Expr::CurriedCall {
    func: head,
    args: targets,
  } = func
  else {
    return None;
  };
  let Expr::FunctionCall {
    name,
    args: order_exprs,
  } = head.as_ref()
  else {
    return None;
  };
  let [Expr::Identifier(func_name)] = targets.as_slice() else {
    return None;
  };
  if name != "Derivative"
    || order_exprs.len() < 2
    || order_exprs.len() != args.len()
  {
    return None;
  }
  let orders: Vec<i128> = order_exprs
    .iter()
    .map(|o| match o {
      Expr::Integer(n) if *n >= 0 => Some(*n),
      _ => None,
    })
    .collect::<Option<_>>()?;
  if matches!(func_name.as_str(), "Max" | "Min") {
    return apply_extremum_partial_derivative(func_name, &orders, args);
  }
  let (dummies, current) =
    match multi_derivative_of_definition(func_name, &orders)? {
      Ok(found) => found,
      Err(e) => return Some(Err(e)),
    };
  let bindings: Vec<(&str, &Expr)> = dummies
    .iter()
    .zip(args.iter())
    .map(|(p, a)| (p.as_str(), a))
    .collect();
  Some(evaluate_expr_to_expr(&crate::syntax::substitute_variables(
    &current, &bindings,
  )))
}

/// The partial derivative `Derivative[n1, …, nk]` of a symbol `f` defined by
/// a `f[p1_, …, pk_] := body` rule, as an expression in dummy variables
/// standing for its arguments (returned alongside). What `f` evaluates to at
/// the dummies is differentiated, not its stored body: a body such as
/// `With[{k = a}, k t^2]` is a scoping construct whose value (`a t^2`) is
/// what has a derivative. `None` when `f` has no such definition or the
/// derivative cannot be taken.
fn multi_derivative_of_definition(
  func_name: &str,
  orders: &[i128],
) -> Option<Result<(Vec<String>, Expr), InterpreterError>> {
  if orders.len() < 2 {
    return None;
  }
  let Some(overloads) =
    crate::FUNC_DEFS.with(|m| m.borrow().get(func_name).cloned())
  else {
    return multi_derivative_of_builtin(func_name, orders);
  };
  overloads
    .iter()
    .map(crate::evaluator::stored_rule::StoredRule::parts)
    .find(|(params, conditions, ..)| {
      params.len() == orders.len()
        && conditions.iter().all(std::option::Option::is_none)
    })?;
  let (dummies, at_dummies) = call_at_dummies(func_name, orders.len());
  let mut current = match evaluate_expr_to_expr(&at_dummies) {
    Ok(value) => value,
    Err(e) => return Some(Err(e)),
  };
  if matches!(&current, Expr::FunctionCall { name, .. } if name == func_name) {
    return None;
  }
  for (dummy, &n) in dummies.iter().zip(orders) {
    for _ in 0..n {
      current =
        crate::functions::calculus_ast::differentiate_expr(&current, dummy)
          .ok()?;
    }
  }
  Some(Ok((dummies, current)))
}

/// `count` dummy variables and the call of `func_name` on them.
fn call_at_dummies(func_name: &str, count: usize) -> (Vec<String>, Expr) {
  let dummies: Vec<String> = (0..count)
    .map(|i| format!("__derivative_var_{i}__"))
    .collect();
  let at_dummies = call(
    func_name,
    dummies
      .iter()
      .map(|d| Expr::Identifier(d.clone()))
      .collect(),
  );
  (dummies, at_dummies)
}

thread_local! {
  /// The built-in functions whose partial derivatives are being taken. `D`
  /// writes a derivative it does not know as `Derivative[1, 0][f][…]`,
  /// which must not be looked up in turn.
  static BUILTIN_DERIVATIVES: std::cell::RefCell<Vec<String>> =
    const { std::cell::RefCell::new(Vec::new()) };
}

/// [`multi_derivative_of_definition`] for a built-in function: its partial
/// derivative as `D` knows it. `None` when `D` has no rule for it.
fn multi_derivative_of_builtin(
  func_name: &str,
  orders: &[i128],
) -> Option<Result<(Vec<String>, Expr), InterpreterError>> {
  if !crate::evaluator::functions::is_builtin_symbol(func_name)
    || orders.iter().all(|&n| n == 0)
    || BUILTIN_DERIVATIVES.with(|b| b.borrow().iter().any(|f| f == func_name))
  {
    return None;
  }
  let (dummies, mut current) = call_at_dummies(func_name, orders.len());
  if matches!(func_name, "Max" | "Min") {
    let arguments: Vec<Expr> = dummies.iter().map(|d| id_expr(d)).collect();
    let partial =
      apply_extremum_partial_derivative(func_name, orders, &arguments)?;
    return Some(partial.map(|body| (dummies, body)));
  }
  BUILTIN_DERIVATIVES.with(|b| b.borrow_mut().push(func_name.to_string()));
  let derived = crate::quietly(|| {
    for (dummy, &n) in dummies.iter().zip(orders) {
      for _ in 0..n {
        current =
          crate::functions::calculus_ast::differentiate_expr(&current, dummy)
            .ok()?;
        if ["Derivative", "D"]
          .iter()
          .any(|h| crate::functions::calculus_ast::contains_call(&current, h))
        {
          return None;
        }
      }
    }
    evaluate_expr_to_expr(&current).ok()
  });
  BUILTIN_DERIVATIVES.with(|b| b.borrow_mut().pop());
  Some(Ok((dummies, derived?)))
}

pub fn apply_curried_call(
  func: &Expr,
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  // A pure function's arguments are spliced like any call's:
  // `f[0, Sequence @@ {1, 2, 3}]` fills four parameters.
  if matches!(func, Expr::Function { .. } | Expr::NamedFunction { .. })
    && args.iter().any(is_sequence_call)
  {
    let spliced = splice_sequence_args(args);
    return apply_curried_call(func, &spliced);
  }
  // Comparison operator forms: `GreaterThan[y][x]` is `x > y` (the form
  // itself stays as it is until applied).
  if let Expr::FunctionCall {
    name,
    args: func_args,
  } = func
    && func_args.len() == 1
    && (args.len() == 1 || matches!(name.as_str(), "EqualTo" | "UnequalTo"))
  {
    use crate::syntax::ComparisonOp;
    let op = match name.as_str() {
      "EqualTo" => Some(ComparisonOp::Equal),
      "UnequalTo" => Some(ComparisonOp::NotEqual),
      "GreaterThan" => Some(ComparisonOp::Greater),
      "LessThan" => Some(ComparisonOp::Less),
      "GreaterEqualThan" => Some(ComparisonOp::GreaterEqual),
      "LessEqualThan" => Some(ComparisonOp::LessEqual),
      _ => None,
    };
    if args.len() != 1 {
      let mut operands = args.to_vec();
      operands.push(func_args[0].clone());
      return crate::evaluator::evaluate_function_call_ast(
        if name == "EqualTo" {
          "Equal"
        } else {
          "Unequal"
        },
        &operands,
      );
    }
    if let Some(op) = op {
      return crate::evaluator::evaluate_expr_to_expr(&Expr::Comparison {
        operands: vec![args[0].clone(), func_args[0].clone()],
        operators: vec![op],
      });
    }
  }
  // An operator form takes exactly one subject: `Map[f][]` and
  // `Select[p][a, b]` report Map::argx / Select::argx and stay unevaluated
  // (flattening them into `Map[f, a, b]` would read `b` as a level spec).
  if let Expr::FunctionCall {
    name,
    args: func_args,
  } = func
    && func_args.len() == 1
    && args.len() != 1
    && is_one_subject_operator(name)
  {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      &format!("{name}::argx: "),
      func,
      &format!(
        " called with {} arguments; 1 argument is expected.",
        args.len()
      ),
    ));
    return Ok(Expr::CurriedCall {
      func: Box::new(func.clone()),
      args: args.to_vec(),
    });
  }
  // A call that is no operator form because its first argument is no subject
  // takes what follows for options, or for too many arguments.
  if let Expr::FunctionCall {
    name,
    args: func_args,
  } = func
    && let [_, second] = &func_args[..]
    && args.len() == 1
  {
    if matches!(
      name.as_str(),
      "StringFreeQ"
        | "StringContainsQ"
        | "StringStartsQ"
        | "StringEndsQ"
        | "StringMatchQ"
    ) && !crate::syntax::is_rule_expr(second)
    {
      crate::functions::string_ast::emit_operator_options(name, func_args);
      return Ok(curried_call(func, args));
    }
    if matches!(
      name.as_str(),
      "Append"
        | "Prepend"
        | "Delete"
        | "KeyTake"
        | "KeyDrop"
        | "KeySelect"
        | "KeyMap"
        | "KeySortBy"
        | "Select"
        | "GroupBy"
        | "SortBy"
    ) {
      crate::emit_message(&format!(
        "{name}::argx: {name} called with 2 arguments; 1 argument is expected."
      ));
      return Ok(curried_call(func, args));
    }
  }
  if let Expr::FunctionCall {
    name,
    args: func_args,
  } = func
    && name == "Lookup"
    && func_args.len() > 1
  {
    let whole = curried_call(func, args);
    crate::emit_message(&crate::syntax::format_message_with_expr(
      "Lookup::luarg: ",
      &whole,
      " has an incorrect number of arguments.",
    ));
    return Ok(whole);
  }
  if let Some(result) = try_apply_curry(func, args) {
    return result;
  }
  // An unevaluated `Derivative[n][f]` is held curried; applied to
  // arguments it is the flattened operator `Derivative[n, f]` again, which
  // every derivative rule below is written for.
  if let Expr::CurriedCall {
    func: derivative,
    args: targets,
  } = func
    && let Expr::FunctionCall {
      name: d_name,
      args: orders,
    } = derivative.as_ref()
    && d_name == "Derivative"
    && orders.len() == 1
    && targets.len() == 1
  {
    let flat = call("Derivative", vec![orders[0].clone(), targets[0].clone()]);
    return apply_curried_call(&flat, args);
  }
  // `Derivative[k][BSplineFunction[…]][t]`: the k-th derivative curve.
  if let Expr::CurriedCall {
    func: derivative,
    args: inner,
  } = func
    && let Expr::FunctionCall {
      name: d_name,
      args: d_args,
    } = derivative.as_ref()
    && d_name == "Derivative"
    && let [Expr::Integer(k)] = d_args.as_slice()
    && *k >= 0
    && let [
      Expr::FunctionCall {
        name: s_name,
        args: spline,
      },
    ] = inner.as_slice()
    && s_name == "BSplineFunction"
    && spline.len() == 9
    && args
      .iter()
      .all(|a| crate::functions::math_ast::try_eval_to_f64(a).is_some())
    && let Some(derived) = bspline_curve_derivative(spline, *k as usize)
  {
    return Ok(evaluate_bspline_function(&derived, args));
  }
  if let Some(result) = try_apply_reverse_applied(func, args) {
    return result;
  }
  match func {
    Expr::Identifier(name) => {
      // Simple function name applied to args
      evaluate_function_call_ast(name, args)
    }
    Expr::Function { body } => {
      // Anonymous function: substitute #0 with the whole function first,
      // then # with args and evaluate. Skip the self-substitution pass
      // when #0 is absent — avoids a full tree clone per call.
      let args = &strip_unevaluated_args(args);
      emit_named_slot_messages(body, args);
      let substituted = if crate::syntax::contains_slot_zero(body) {
        let self_substituted =
          crate::syntax::substitute_slot_zero_with_self(body, func);
        crate::syntax::substitute_slots(&self_substituted, args)
      } else {
        crate::syntax::substitute_slots(body, args)
      };
      evaluate_expr_to_expr(&substituted)
    }
    Expr::NamedFunction { params, body, .. } => {
      // Named-parameter function: substitute each param with corresponding arg
      let args = &strip_unevaluated_args(args);
      if params.len() > args.len() {
        // Too many parameters for the given arguments — return unevaluated
        let args_str: Vec<String> = args.iter().map(expr_to_string).collect();
        crate::emit_message(&crate::syntax::format_message_with_expr(
&format!("Function::fpct: Too many parameters in {{{}}} to be filled from Function[{{{}}}, ", params.join(", "), params.join(", ")),
body,
&format!("][{}].", args_str.join(", ")),
));
        return Ok(Expr::CurriedCall {
          func: Box::new(func.clone()),
          args: args.clone(),
        });
      }
      let bindings: Vec<(&str, &Expr)> = params
        .iter()
        .zip(args.iter())
        .map(|(p, a)| (p.as_str(), a))
        .collect();
      let substituted = crate::syntax::substitute_parameters(body, &bindings);
      evaluate_expr_to_expr(&substituted)
    }
    // TemplateObject[…][args…] fills the template's slots with the arguments.
    Expr::FunctionCall {
      name,
      args: func_args,
    } if name == "TemplateObject" && !func_args.is_empty() => {
      crate::functions::string_ast::template_apply(func, args, &[])
    }
    Expr::FunctionCall {
      name,
      args: func_args,
    } if name == "Query" && args.len() == 1 => {
      // Query[ops...][data] — successive-level query application. A Dataset
      // subject goes through the Dataset query so the answer keeps (or drops)
      // the wrapper the same way `ds[ops…]` does.
      if let Expr::FunctionCall {
        name: ds_name,
        args: ds_args,
      } = &args[0]
        && ds_name == "Dataset"
        && !ds_args.is_empty()
      {
        return crate::functions::dataset_ast::dataset_query(
          ds_args, func_args,
        );
      }
      crate::functions::query_ast::apply_query(func_args, &args[0])
    }
    Expr::FunctionCall {
      name,
      args: func_args,
    } if name == "Entity" && func_args.len() == 2 => {
      // Entity["type", "name"]["property"] — property access on entities
      crate::functions::entity_ast::entity_property_access(func_args, args)
    }
    // GeometricScene[{{sym -> value, ...}, {}}, {primitives...}, {}]
    // ["Graphics"] — substitute point symbols into the primitives and return
    // an ordinary Graphics[{...}] expression. ["Points"] returns the point
    // definitions. Unknown properties keep the curried form unevaluated.
    Expr::FunctionCall {
      name,
      args: func_args,
    } if name == "GeometricScene"
      && (func_args.len() == 2 || func_args.len() == 3)
      && args.len() == 1
      && matches!(&args[0], Expr::String(_)) =>
    {
      let Expr::String(prop) = &args[0] else {
        unreachable!();
      };
      match prop.as_str() {
        "Graphics" => {
          crate::functions::graphics::geometric_scene_graphics(func_args)
        }
        "Points" => {
          crate::functions::graphics::geometric_scene_points(func_args)
        }
        _ => Ok(Expr::CurriedCall {
          func: Box::new(func.clone()),
          args: args.to_vec(),
        }),
      }
    }
    // Around[x, δ]["Value"] / ["Uncertainty"] — property extraction on an
    // uncertain value. Unknown properties keep the curried form unevaluated.
    Expr::FunctionCall {
      name,
      args: func_args,
    } if name == "Around"
      && func_args.len() == 2
      && args.len() == 1
      && matches!(&args[0], Expr::String(_)) =>
    {
      let Expr::String(prop) = &args[0] else {
        unreachable!();
      };
      match prop.as_str() {
        "Value" => Ok(func_args[0].clone()),
        "Uncertainty" => Ok(func_args[1].clone()),
        _ => Ok(Expr::CurriedCall {
          func: Box::new(func.clone()),
          args: args.to_vec(),
        }),
      }
    }
    // EchoFunction[f][expr] — print ">> f[expr]" (or ">> label f[expr]"
    // for EchoFunction[label, f], or the expression itself for
    // EchoFunction[]) and return expr unchanged, like Echo.
    Expr::FunctionCall {
      name,
      args: func_args,
    } if name == "EchoFunction" && func_args.len() <= 2 && args.len() == 1 => {
      let expr = &args[0];
      let f = match func_args.len() {
        0 => None,
        1 => Some(&func_args[0]),
        _ => Some(&func_args[1]),
      };
      let display = match f {
        None => expr.clone(),
        Some(Expr::Identifier(f_name)) => {
          evaluate_function_call_ast(f_name, std::slice::from_ref(expr))?
        }
        Some(other) => apply_curried_call(other, std::slice::from_ref(expr))?,
      };
      let line = if func_args.len() == 2 {
        format!(
          ">> {} {}",
          expr_to_output(&func_args[0]),
          expr_to_output(&display)
        )
      } else {
        format!(">> {}", expr_to_output(&display))
      };
      println!("{line}");
      crate::capture_stdout(&line);
      Ok(expr.clone())
    }
    // EchoLabel[label][expr] — print ">> label expr" and return expr,
    // exactly Echo[expr, label] in operator form.
    Expr::FunctionCall {
      name,
      args: func_args,
    } if name == "EchoLabel" && func_args.len() == 1 && args.len() == 1 => {
      let line = format!(
        ">> {} {}",
        expr_to_output(&func_args[0]),
        expr_to_output(&args[0])
      );
      println!("{line}");
      crate::capture_stdout(&line);
      Ok(args[0].clone())
    }
    // DateObject[…]["Granularity"] / TimeObject[…]["Granularity"] report the
    // granularity tag itself, and a TimeObject's components come from its
    // {hour, minute, second} list.
    Expr::FunctionCall {
      name,
      args: obj_args,
    } if (name == "DateObject" || name == "TimeObject")
      && args.len() == 1
      && matches!(&args[0], Expr::String(p)
        if date_object_tag_property(name, obj_args, p).is_some()) =>
    {
      let Expr::String(property) = &args[0] else {
        unreachable!();
      };
      Ok(
        date_object_tag_property(name, obj_args, property)
          .expect("guarded above"),
      )
    }
    // DateObject[...]["property"] — extract a date component (e.g. "Day",
    // "DayName", "Week"). Delegates to DateValue, which already resolves every
    // such property; if it cannot, the curried form is kept unevaluated.
    Expr::FunctionCall { name, .. }
      if name == "DateObject"
        && args.len() == 1
        && matches!(&args[0], Expr::String(_)) =>
    {
      let result = evaluate_function_call_ast(
        "DateValue",
        &[func.clone(), args[0].clone()],
      )?;
      if matches!(&result, Expr::FunctionCall { name, .. } if name == "DateValue")
      {
        Ok(Expr::CurriedCall {
          func: Box::new(func.clone()),
          args: args.to_vec(),
        })
      } else {
        Ok(result)
      }
    }
    // HTTPRequest[…][prop] — property access on the symbolic HTTP request
    // object: a property string ("Method", "URL", …), the Method symbol, or
    // a list of those (yielding an association). Unknown properties emit
    // HTTPRequest::notprop and keep the curried form unevaluated.
    Expr::FunctionCall {
      name,
      args: func_args,
    } if name == "HTTPRequest"
      && args.len() == 1
      && matches!(
        &args[0],
        Expr::String(_) | Expr::Identifier(_) | Expr::List(_)
      ) =>
    {
      match crate::functions::http_ast::http_request_extract(
        func_args, &args[0],
      ) {
        Some(result) => Ok(result),
        None => Ok(Expr::CurriedCall {
          func: Box::new(func.clone()),
          args: args.to_vec(),
        }),
      }
    }
    // Success[tag, assoc]["prop"] / Exception[tags, assoc]["prop"] — plain
    // association lookups. They differ from Failure (and from each other) in
    // what an absent key reports.
    Expr::FunctionCall {
      name,
      args: func_args,
    } if (name == "Success" || name == "Exception")
      && args.len() == 1
      && matches!(&args[0], Expr::String(_)) =>
    {
      let Expr::String(prop) = &args[0] else {
        unreachable!()
      };
      let looked_up = if name == "Success" {
        crate::functions::confirm_ast::success_property(func_args, prop)
      } else {
        crate::functions::confirm_ast::exception_property(func_args, prop)
      };
      match looked_up {
        Some(result) => Ok(result),
        None => Ok(Expr::CurriedCall {
          func: Box::new(func.clone()),
          args: args.to_vec(),
        }),
      }
    }
    // Failure[tag, assoc]["property"] — the tag, the message with its
    // parameters filled in, the standard property list, or any key of the
    // association. An unknown property gives Missing["NotAvailable", prop].
    Expr::FunctionCall {
      name,
      args: func_args,
    } if name == "Failure"
      && args.len() == 1
      && matches!(&args[0], Expr::String(_)) =>
    {
      let Expr::String(prop) = &args[0] else {
        unreachable!()
      };
      match crate::functions::confirm_ast::failure_property(func_args, prop) {
        Some(result) => Ok(result),
        None => Ok(Expr::CurriedCall {
          func: Box::new(func.clone()),
          args: args.to_vec(),
        }),
      }
    }
    // Molecule[…]["property"] — property access on a molecule object
    // (e.g. "AtomCount", "MolecularFormula"). Unsupported properties and
    // invalid molecules keep the curried form unevaluated.
    Expr::FunctionCall {
      name,
      args: func_args,
    } if name == "Molecule"
      && args.len() == 1
      && matches!(&args[0], Expr::String(_)) =>
    {
      let Expr::String(prop) = &args[0] else {
        unreachable!()
      };
      match crate::functions::molecule_ast::molecule_property(func_args, prop) {
        Some(result) => Ok(result),
        None => Ok(Expr::CurriedCall {
          func: Box::new(func.clone()),
          args: args.to_vec(),
        }),
      }
    }
    // TimeSeries[…][t] — value lookup at time `t` (a date or number) or, for a
    // string argument, a path-property accessor (e.g. ts["Values"], ts["Path"]).
    Expr::FunctionCall { name, .. }
      if (name == "TimeSeries" || name == "EventSeries") && args.len() == 1 =>
    {
      crate::functions::timeseries_ast::apply_time_series(func, &args[0])
    }
    Expr::FunctionCall { name, .. }
      if name == "TemporalData"
        && args.len() == 1
        && crate::functions::timeseries_ast::temporal_paths(func).is_some() =>
    {
      crate::functions::timeseries_ast::apply_multi_path_temporal_data(
        func, &args[0],
      )
    }
    Expr::FunctionCall {
      name,
      args: func_args,
    } if name == "Interpreter" && func_args.len() == 1 => {
      // Interpreter["Country"][input] — resolve input to an Entity.
      crate::functions::country_data::apply_interpreter(&func_args[0], args)
    }
    // DiscreteWaveletData[…][wind | All | Automatic | "prop"(, form)] —
    // wavelet coefficient and property access.
    Expr::FunctionCall { name, .. }
      if name == "DiscreteWaveletData"
        && !args.is_empty()
        && args.len() <= 2 =>
    {
      crate::functions::wavelet_ast::data::apply_dwd(func, args)
    }
    // ContinuousWaveletData[…][{oct,voc} | All | "prop"(, form)]
    Expr::FunctionCall { name, .. }
      if name == "ContinuousWaveletData"
        && !args.is_empty()
        && args.len() <= 2 =>
    {
      crate::functions::wavelet_ast::continuous::apply_cwd(func, args)
    }
    // LiftingFilterData[wave]["prop"] — filter properties of the wavelet
    // the lifting data was derived from.
    Expr::FunctionCall {
      name,
      args: func_args,
    } if name == "LiftingFilterData"
      && func_args.len() == 1
      && args.len() == 1
      && matches!(&args[0], Expr::String(_)) =>
    {
      let Expr::String(prop) = &args[0] else {
        unreachable!()
      };
      match prop.as_str() {
        "Wavelet" => Ok(func_args[0].clone()),
        "PrimalLowpass" | "PrimalHighpass" | "DualLowpass" | "DualHighpass" => {
          Ok(crate::functions::wavelet_ast::filters::wavelet_filter_coefficients_ast(&[
            func_args[0].clone(),
            args[0].clone(),
          ]))
        }
        _ => Ok(Expr::CurriedCall {
          func: Box::new(func.clone()),
          args: args.to_vec(),
        }),
      }
    }
    // ShortTimeFourierData[…]["property"] — property access on the data
    // object produced by ShortTimeFourier (e.g. "Data", "SampleRate").
    Expr::FunctionCall { name, .. }
      if name == "ShortTimeFourierData"
        && args.len() == 1
        && crate::functions::audio_ast::spectral::stfd_property(
          func, &args[0],
        )
        .is_some() =>
    {
      Ok(
        crate::functions::audio_ast::spectral::stfd_property(func, &args[0])
          .unwrap(),
      )
    }
    // AssessmentFunction[spec][answer] — grade the answer, returning an
    // AssessmentResultObject.
    Expr::FunctionCall {
      name,
      args: func_args,
    } if name == "AssessmentFunction" && args.len() == 1 => {
      crate::functions::assessment_ast::apply_assessment_function(
        func_args, &args[0],
      )
    }
    // One answer is graded at a time.
    Expr::FunctionCall {
      name,
      args: func_args,
    } if name == "AssessmentFunction"
      && func_args.len() == 1
      && args.len() > 1 =>
    {
      Ok(crate::functions::assessment_ast::too_many_answers(args.len()))
    }
    // QuestionObject[q, assess][answer] — grade the answer through the
    // embedded assessment.
    Expr::FunctionCall {
      name,
      args: func_args,
    } if name == "QuestionObject" && args.len() == 1 => {
      crate::functions::assessment_ast::apply_question_object(
        func_args, &args[0],
      )
    }
    // AssessmentResultObject[<|…|>]["property"] — property access
    // (e.g. "Score", "AnswerCorrect", or All for the whole association).
    Expr::FunctionCall {
      name,
      args: func_args,
    } if name == "AssessmentResultObject" && args.len() == 1 => {
      crate::functions::assessment_ast::apply_result_object(func_args, &args[0])
    }
    // HypothesisTestData[<|…|>]["property"(, testName)] — property access on
    // the object DistributionFitTest[…, "HypothesisTestData"] returns (e.g.
    // "FittedDistribution", "AllTests", "TestDataTable").
    Expr::FunctionCall {
      name,
      args: func_args,
    } if name == "HypothesisTestData"
      && (args.len() == 1 || args.len() == 2) =>
    {
      match crate::functions::math_ast::apply_hypothesis_test_data(
        func_args, args,
      ) {
        Some(result) => Ok(result),
        None => Ok(Expr::CurriedCall {
          func: Box::new(func.clone()),
          args: args.to_vec(),
        }),
      }
    }
    // BooleanFunction[bdd][b1, …, bn] — the Boolean-function object applied
    // to n arguments. Literal True/False (or 1/0) arguments are substituted
    // in: all n of them give True or False outright, and a proper subset
    // leaves the restricted function of the remaining arguments, which is
    // itself a BooleanFunction object. Extra arguments past the n the
    // function takes are dropped; too few emit ::argr and leave the call as
    // it stands, all matching wolframscript.
    Expr::FunctionCall { name, .. }
      if name == "BooleanFunction"
        && crate::functions::boolean_ast::bdd_from_object(func).is_some() =>
    {
      let (n, table) =
        crate::functions::boolean_ast::bdd_from_object(func).unwrap();
      if args.len() < n {
        crate::emit_message(&format!(
          "BooleanFunction::{}: BooleanFunction[<{}>] called with {} \
           argument{}; {n} arguments are expected.",
          if args.len() == 1 { "argr" } else { "argrx" },
          n,
          args.len(),
          if args.len() == 1 { "" } else { "s" },
        ));
        return Ok(Expr::CurriedCall {
          func: Box::new(func.clone()),
          args: args.to_vec(),
        });
      }
      let args = &args[..n];
      let literal = |a: &Expr| match a {
        Expr::Identifier(s) if s == "True" => Some(true),
        Expr::Identifier(s) if s == "False" => Some(false),
        Expr::Integer(1) => Some(true),
        Expr::Integer(0) => Some(false),
        _ => None,
      };
      let fixed: Vec<Option<bool>> = args.iter().map(literal).collect();
      let free: Vec<usize> = (0..n).filter(|i| fixed[*i].is_none()).collect();
      if free.len() == n && !table.iter().all(|v| *v == table[0]) {
        return Ok(Expr::CurriedCall {
          func: Box::new(func.clone()),
          args: args.to_vec(),
        });
      }
      // The table is indexed by the assignment read with the first variable
      // most significant, so a variable's bit sits at position n - 1 - i.
      let restricted: Vec<bool> = (0..(1usize << free.len()))
        .map(|assignment| {
          let mut index = 0usize;
          for (i, value) in fixed.iter().enumerate() {
            let bit = if let Some(b) = value {
              *b
            } else {
              let slot = free.iter().position(|f| *f == i).unwrap();
              (assignment >> (free.len() - 1 - slot)) & 1 == 1
            };
            if bit {
              index |= 1 << (n - 1 - i);
            }
          }
          table[index]
        })
        .collect();
      // A function that no longer depends on anything is just its value,
      // whether or not any argument was literal.
      if restricted.iter().all(|v| *v == restricted[0]) {
        return Ok(bool_expr(restricted[0]));
      }
      Ok(Expr::CurriedCall {
        func: Box::new(crate::functions::boolean_ast::bdd_object(
          &restricted,
          free.len(),
        )),
        args: free.iter().map(|i| args[*i].clone()).collect(),
      })
    }
    // BooleanCountingFunction[spec, n][b1, …] — True when the number of True
    // arguments is one of the counts the spec names. Only literal arguments
    // decide it; a symbolic one leaves the call as it stands.
    Expr::FunctionCall {
      name,
      args: func_args,
    } if name == "BooleanCountingFunction"
      && func_args.len() == 2
      && matches!(&func_args[1], Expr::Integer(k) if *k >= 0) =>
    {
      let Expr::Integer(n) = &func_args[1] else {
        unreachable!()
      };
      if (args.len() as i128) < *n {
        let (tag, noun) = if args.len() == 1 {
          ("argr", "argument")
        } else {
          ("argrx", "arguments")
        };
        crate::emit_message(&crate::syntax::format_message_slots(
          &format!(
            "BooleanCountingFunction::{tag}: {{}} called with {} {noun}; {n} \
             arguments are expected.",
            args.len()
          ),
          &[func],
        ));
        return Ok(Expr::CurriedCall {
          func: Box::new(func.clone()),
          args: args.to_vec(),
        });
      }
      // (Arguments past the variables are dropped.)
      let args = &args[..*n as usize];
      let mut true_count = 0usize;
      let mut literal = true;
      for a in args {
        match a {
          Expr::Identifier(s) if s == "True" => true_count += 1,
          Expr::Identifier(s) if s == "False" => {}
          _ => {
            literal = false;
            break;
          }
        }
      }
      if literal
        && let Some(counts) =
          crate::functions::boolean_ast::counting_spec_counts(
            &func_args[0],
            *n as usize,
          )
      {
        return Ok(bool_expr(counts.contains(&true_count)));
      }
      // Of one variable it is the variable or its negation.
      if let [variable] = args
        && let Some(counts) =
          crate::functions::boolean_ast::counting_spec_counts(&func_args[0], 1)
      {
        match counts[..] {
          [1] => return Ok(variable.clone()),
          [0] => {
            return evaluate_function_call_ast(
              "Not",
              std::slice::from_ref(variable),
            );
          }
          _ => {}
        }
      }
      Ok(Expr::CurriedCall {
        func: Box::new(func.clone()),
        args: args.to_vec(),
      })
    }
    // Distribution operator forms: CDF[dist][x] -> CDF[dist, x] (and PDF,
    // Quantile, InverseCDF, SurvivalFunction, HazardFunction). Guarded so the
    // head holds a distribution object (a FunctionCall).
    Expr::FunctionCall {
      name,
      args: func_args,
    } if matches!(
      name.as_str(),
      "CDF"
        | "PDF"
        | "Quantile"
        | "InverseCDF"
        | "SurvivalFunction"
        | "HazardFunction"
    ) && func_args.len() == 1
      && matches!(&func_args[0], Expr::FunctionCall { .. }) =>
    {
      let mut new_args = func_args.to_vec();
      new_args.extend(args.iter().cloned());
      let messages = crate::epoch::side_effect_count();
      let value = evaluate_function_call_ast(name, &new_args)?;
      // What is refused stays the way it was written.
      let is_distribution = matches!(&func_args[0],
        Expr::FunctionCall { name, args } if name.ends_with("Distribution")
          && crate::evaluator::dispatch::arg_count::takes_arg_count(
            name,
            args.len(),
          ));
      if (messages != crate::epoch::side_effect_count() || !is_distribution)
        && matches!(&value, Expr::FunctionCall { name: head, args }
          if head == name && args.len() == new_args.len())
      {
        return Ok(Expr::CurriedCall {
          func: Box::new(func.clone()),
          args: args.to_vec(),
        });
      }
      Ok(value)
    }
    // Region operator forms: RegionMember[reg][pt] -> RegionMember[reg, pt]
    // (and the analogous RegionDistance / RegionNearest / SignedRegionDistance
    // one-argument operators). The head holds a region object (a FunctionCall).
    Expr::FunctionCall {
      name,
      args: func_args,
    } if matches!(
      name.as_str(),
      "RegionMember"
        | "RegionDistance"
        | "RegionNearest"
        | "SignedRegionDistance"
    ) && func_args.len() == 1
      && matches!(&func_args[0], Expr::FunctionCall { .. }) =>
    {
      let mut new_args = func_args.to_vec();
      new_args.extend(args.iter().cloned());
      evaluate_function_call_ast(name, &new_args)
    }
    // LinearSolve operator form: LinearSolve[m][b] -> LinearSolve[m, b],
    // and LinearSolve[m, opts][b] -> LinearSolve[m, b, opts] when the
    // trailing arguments are options (e.g. Method -> "Cholesky") rather
    // than the right-hand side. (The bare LinearSolveFunction is
    // wolframscript's opaque object, which Woxi keeps unevaluated, but the
    // application solves the system.)
    Expr::FunctionCall {
      name,
      args: func_args,
    } if name == "LinearSolve"
      && args.len() == 1
      && linear_solve_operator_args(func_args, &args[0]).is_some() =>
    {
      evaluate_function_call_ast(
        name,
        &linear_solve_operator_args(func_args, &args[0]).unwrap(),
      )
    }
    // The second argument takes the matrix as it is, transposed or
    // conjugated.
    Expr::FunctionCall {
      name,
      args: func_args,
    } if name == "LinearSolve"
      && args.len() == 2
      && linear_solve_operator_args(func_args, &args[0]).is_some() =>
    {
      let form = match &args[1] {
        Expr::String(form) => form.as_str(),
        _ => "",
      };
      let head = match form {
        "N" => None,
        "T" => Some("Transpose"),
        "C" => Some("ConjugateTranspose"),
        "J" => Some("Conjugate"),
        _ => {
          crate::emit_message(
            "LinearSolve::notrhsm: Incorrect value of the second argument. \
             Only the strings \"N\", \"T\", \"C\" or \"J\" are valid.",
          );
          return Ok(curried_call(func, args));
        }
      };
      let mut matrix = func_args.to_vec();
      if let Some(head) = head {
        matrix[0] =
          evaluate_function_call_ast(head, std::slice::from_ref(&matrix[0]))?;
      }
      evaluate_function_call_ast(
        name,
        &linear_solve_operator_args(&matrix, &args[0]).unwrap_or(matrix),
      )
    }
    // TreeFold/TreeMap operator form: T[f][tree] -> T[f, tree].
    Expr::FunctionCall {
      name,
      args: func_args,
    } if (name == "TreeFold" || name == "TreeMap") && func_args.len() == 1 => {
      let mut new_args = func_args.to_vec();
      new_args.extend(args.iter().cloned());
      evaluate_function_call_ast(name, &new_args)
    }
    // TreeReplacePart / TreeSelect operator form: T[spec][tree] ->
    // T[tree, spec] (the tree argument comes first).
    Expr::FunctionCall {
      name,
      args: func_args,
    } if (name == "TreeReplacePart" || name == "TreeSelect")
      && func_args.len() == 1 =>
    {
      let mut new_args = args.to_vec();
      new_args.extend(func_args.iter().cloned());
      evaluate_function_call_ast(name, &new_args)
    }
    Expr::FunctionCall {
      name,
      args: func_args,
    } if name == "EntityStore" && func_args.len() == 1 => {
      // EntityStore[...][Entity["type", "name"], "property"] — callable store form
      crate::functions::entity_ast::entity_store_property_access(
        func_args, args,
      )
    }
    // SymmetrizedArray[…]["property"]
    Expr::FunctionCall { name, .. }
      if name == "SymmetrizedArray"
        && let [Expr::String(property)] = args
        && let Some(value) =
          crate::functions::linear_algebra_ast::symmetrized_array_property(
            func, property,
          ) =>
    {
      Ok(value)
    }
    // SparseArray[…]["property"] — grid metadata queries.
    Expr::FunctionCall {
      name,
      args: sa_args,
    } if name == "SparseArray"
      && args.len() == 1
      && matches!(&args[0], Expr::String(_)) =>
    {
      let Expr::String(prop) = &args[0] else {
        unreachable!()
      };
      if let Some(result) =
        crate::functions::list_helpers_ast::sparse_array_property(sa_args, prop)
      {
        Ok(result)
      } else if crate::functions::list_helpers_ast::densify_sparse_array(func)
        .is_none_or(|d| !matches!(d, Expr::List(_)))
      {
        // (No array, no properties.)
        Ok(curried_call(func, args))
      } else {
        crate::emit_message(&format!(
          "SparseArray::nomthd: There is no method {prop} for SparseArray objects."
        ));
        Ok(Expr::CurriedCall {
          func: Box::new(func.clone()),
          args: args.to_vec(),
        })
      }
    }
    // SocketObject[uuid][{"p1", "p2", …}] / SocketListener[id][{…}] —
    // several properties at once.
    Expr::FunctionCall {
      name,
      args: obj_args,
    } if (name == "SocketObject" || name == "SocketListener")
      && obj_args.len() == 1
      && args.len() == 1
      && matches!(&args[0], Expr::List(_)) =>
    {
      let Expr::List(names) = &args[0] else {
        unreachable!()
      };
      let names: Vec<Expr> = names.iter().cloned().collect();
      let value = match (name.as_str(), &obj_args[0]) {
        ("SocketObject", Expr::String(uuid)) => {
          crate::functions::socket_ast::socket_property_list(uuid, &names)
        }
        ("SocketListener", Expr::Integer(id)) => {
          crate::functions::socket_ast::listener_property_list(*id, &names)
        }
        _ => None,
      };
      Ok(value.unwrap_or_else(|| Expr::CurriedCall {
        func: Box::new(func.clone()),
        args: args.to_vec(),
      }))
    }
    // SocketObject[uuid]["property"] / SocketListener[id]["property"].
    Expr::FunctionCall {
      name,
      args: obj_args,
    } if (name == "SocketObject" || name == "SocketListener")
      && obj_args.len() == 1
      && args.len() == 1
      && matches!(&args[0], Expr::String(_)) =>
    {
      let Expr::String(property) = &args[0] else {
        unreachable!()
      };
      let value = match (name.as_str(), &obj_args[0]) {
        ("SocketObject", Expr::String(uuid)) => {
          crate::functions::socket_ast::socket_property(uuid, property)
        }
        ("SocketListener", Expr::Integer(id)) => {
          crate::functions::socket_ast::listener_property(*id, property)
        }
        _ => None,
      };
      Ok(value.unwrap_or_else(|| Expr::CurriedCall {
        func: Box::new(func.clone()),
        args: args.to_vec(),
      }))
    }
    Expr::FunctionCall {
      name,
      args: func_args,
    } if name == "InterpolatingFunction"
      && (2..=5).contains(&func_args.len()) =>
    {
      // InterpolatingFunction[domain, data][x] — interpolate at x
      crate::functions::ode_ast::evaluate_interpolating_function(
        func_args, args,
      )
    }
    // ParametricFunction[Function[{p1, ...}, solve]][v1, ...] — the solve
    // only runs once every parameter value is numeric; with symbolic
    // parameters (e.g. while `FindFit` inspects its model) it stays inert.
    Expr::FunctionCall {
      name,
      args: func_args,
    } if name == "ParametricFunction" && func_args.len() == 1 => {
      let numeric = args
        .iter()
        .all(crate::functions::predicate_ast::is_numeric_q);
      if let Expr::NamedFunction { params, body, .. } = &func_args[0]
        && params.len() != args.len()
      {
        let head = match body.as_ref() {
          Expr::FunctionCall { name, .. } if name == "NDSolveValue" => {
            "ParametricNDSolveValue"
          }
          _ => "ParametricNDSolve",
        };
        let names = params.iter().map(|p| id_expr(p)).collect();
        crate::emit_message(&crate::syntax::format_message_slots(
          &format!(
            "{head}::fpct: Too many parameters in {{}} to be filled from {{}}."
          ),
          &[&Expr::List(names), &Expr::List(args.to_vec().into())],
        ));
      }
      match &func_args[0] {
        // The functions `ParametricNDSolve` returns for the unknowns of
        // one system (`{x -> ParametricFunction[…], y -> …}`) each pick
        // their own unknown out of the same solve. That solve is taken
        // through a function of its own, so the unknowns share one
        // integration per set of parameter values instead of repeating
        // it for each of them.
        Expr::NamedFunction {
          params,
          body,
          bracketed,
        } if numeric
          && params.len() == args.len()
          && matches!(body.as_ref(), Expr::FunctionCall { name, args: pick }
            if name == "ReplaceAll"
              && pick.len() == 2
              && matches!(&pick[0], Expr::Identifier(_))
              && matches!(&pick[1], Expr::FunctionCall { name, args: solve }
                if name == "First"
                  && matches!(solve.as_slice(), [Expr::FunctionCall { name, .. }]
                    if name == "NDSolve"))) =>
        {
          let Expr::FunctionCall { args: pick, .. } = body.as_ref() else {
            unreachable!("guarded by the match arm")
          };
          let shared = Expr::FunctionCall {
            name: "ParametricFunction".into(),
            args: vec![Expr::NamedFunction {
              params: params.clone(),
              body: Box::new(pick[1].clone()),
              bracketed: *bracketed,
            }]
            .into(),
          };
          let solution = apply_curried_call(&shared, args)?;
          // The solution is a list of rules `unknown -> function`; the
          // unknown's own rule is read off as it stands, without
          // evaluating the (large) solution again.
          let picked = match &solution {
            Expr::List(rules) => rules.iter().find_map(|rule| match rule {
              Expr::Rule {
                pattern,
                replacement,
              } if crate::evaluator::pattern_matching::expr_equal(
                pattern, &pick[0],
              ) =>
              {
                Some(replacement.as_ref().clone())
              }
              _ => None,
            }),
            _ => None,
          };
          match picked {
            Some(function) => Ok(function),
            None => {
              crate::evaluator::evaluate_expr_to_expr(&Expr::FunctionCall {
                name: "ReplaceAll".into(),
                args: vec![pick[0].clone(), solution].into(),
              })
            }
          }
        }
        Expr::NamedFunction { params, .. }
          if numeric && params.len() == args.len() =>
        {
          // A fit evaluates each set of parameter values (the current
          // estimate and its finite-difference neighbors) at every data
          // point in turn, so the latest few solves are kept instead of
          // repeating the integration per point. The keys are compared as
          // expressions (formatting the function at every call cost more
          // than the lookups saved), and a result's large lists are shared,
          // so that handing out a solution of a large system copies
          // pointers rather than every tabulated point.
          type Recent = Vec<(Expr, Vec<Expr>, Expr)>;
          thread_local! {
            static RECENT_PARAMETRIC: std::cell::RefCell<Recent> =
              const { std::cell::RefCell::new(Vec::new()) };
          }
          let same = crate::evaluator::pattern_matching::expr_equal;
          if let Some(hit) = RECENT_PARAMETRIC.with(|c| {
            c.borrow()
              .iter()
              .find(|(f, vals, _)| {
                vals.len() == args.len()
                  && vals.iter().zip(args).all(|(a, b)| same(a, b))
                  && same(f, &func_args[0])
              })
              .map(|(_, _, v)| v.clone())
          }) {
            return Ok(hit);
          }
          let mut result = apply_curried_call(&func_args[0], args)?;
          crate::evaluator::core_eval::share_large_lists(&mut result, 0);
          RECENT_PARAMETRIC.with(|c| {
            let mut recent = c.borrow_mut();
            if recent.len() >= 8 {
              recent.remove(0);
            }
            recent.push((func_args[0].clone(), args.to_vec(), result.clone()));
          });
          Ok(result)
        }
        _ => Ok(Expr::CurriedCall {
          func: Box::new(func.clone()),
          args: args.to_vec(),
        }),
      }
    }
    Expr::FunctionCall { name, .. }
      if name == "TransferFunctionModel"
        && let Some(result) =
          crate::functions::control_systems::apply_transfer_function_model(
            func, args,
          ) =>
    {
      result
    }
    Expr::FunctionCall {
      name,
      args: func_args,
    } if name == "ClassifierFunction"
      || name == "ClassifierMeasurementsObject" =>
    {
      let applied = if name == "ClassifierFunction" {
        crate::functions::classify::apply_classifier(func_args, args)
      } else {
        crate::functions::classify::apply_measurements(func_args, args)
      };
      Ok(applied.unwrap_or_else(|| Expr::CurriedCall {
        func: Box::new(func.clone()),
        args: args.to_vec(),
      }))
    }
    Expr::FunctionCall {
      name,
      args: func_args,
    } if name == "SurvivalModel" && func_args.len() == 1 => {
      Ok(
        crate::functions::survival_ast::apply_survival_model(func_args, args)
          .unwrap_or_else(|| Expr::CurriedCall {
            func: Box::new(func.clone()),
            args: args.to_vec(),
          }),
      )
    }
    // SurvivalModel[…]["PointwiseBands"][x]
    Expr::CurriedCall {
      func: model,
      args: property,
    } if matches!(model.as_ref(), Expr::FunctionCall { name, .. }
        if name == "SurvivalModel")
      && matches!(property.as_slice(), [Expr::String(_)]) =>
    {
      let (Expr::FunctionCall { args: func_args, .. }, [Expr::String(p)]) =
        (model.as_ref(), property.as_slice())
      else {
        unreachable!()
      };
      Ok(
        crate::functions::survival_ast::apply_survival_bands(
          func_args, p, args,
        )
        .unwrap_or_else(|| Expr::CurriedCall {
          func: Box::new(func.clone()),
          args: args.to_vec(),
        }),
      )
    }
    Expr::FunctionCall {
      name,
      args: func_args,
    } if name == "FittedModel" && func_args.len() == 1 => {
      // FittedModel[assoc][x] — evaluate model or query property
      crate::functions::linear_algebra_ast::evaluate_fitted_model(
        func_args, args,
      )
    }
    // ResourceFunction["Name"][args…] / ResourceFunction["Name", "Function"][args…]
    // — fetch the named resource from the Wolfram Function Repository (its
    // public, unauthenticated pages) on first use and evaluate its published
    // "Definition" cell, the same way `Get` loads a package. No bundled
    // catalog: any resource whose definition Woxi's language subset can
    // evaluate works, not just specific hardcoded names. No network access,
    // an unknown name, or a definition that fails to evaluate all leave the
    // call as a held CurriedCall, matching a real kernel offline.
    Expr::FunctionCall {
      name,
      args: func_args,
    } if name == "ResourceFunction"
      && (1..=2).contains(&func_args.len())
      && matches!(&func_args[0], Expr::String(_)) =>
    {
      #[cfg(not(target_arch = "wasm32"))]
      let resolved = {
        let Expr::String(resource_name) = &func_args[0] else {
          unreachable!()
        };
        crate::functions::resource_function_ast::load_resource_function(
          resource_name,
        )
      };
      #[cfg(target_arch = "wasm32")]
      let resolved: Option<String> = None;
      match resolved {
        Some(symbol_name) => evaluate_function_call_ast(&symbol_name, args),
        None => Ok(Expr::CurriedCall {
          func: Box::new(func.clone()),
          args: args.to_vec(),
        }),
      }
    }
    Expr::FunctionCall {
      name,
      args: func_args,
    } if (name == "FoldWhile" || name == "FoldWhileList")
      && (func_args.len() == 2
        || (func_args.len() == 4
          && matches!(&func_args[2], Expr::Integer(_))
          && matches!(&func_args[3], Expr::Integer(_))))
      && (args.len() == 1 || args.len() == 2) =>
    {
      // FoldWhile[f, test][list] / FoldWhile[f, test][x, list] (and the
      // forms with explicit m, n) — the operator form folds the given list,
      // from x or from its first element.
      let mut full = vec![func_args[0].clone()];
      full.extend(args.iter().cloned());
      full.extend(func_args[1..].iter().cloned());
      evaluate_function_call_ast(name, &full)
    }
    Expr::FunctionCall {
      name,
      args: func_args,
    } if name == "TuringMachine" && func_args.len() == 1 && args.len() == 1 => {
      // TuringMachine[rule][init] — the operator form is one step.
      crate::functions::turing_machine_ast::turing_machine_ast(&[
        func_args[0].clone(),
        args[0].clone(),
      ])
    }
    Expr::FunctionCall {
      name,
      args: func_args,
    } if name == "SubstitutionSystem"
      && func_args.len() == 1
      && args.len() == 1 =>
    {
      // SubstitutionSystem[rules][init] — the operator form is one step.
      evaluate_function_call_ast(
        "SubstitutionSystem",
        &[func_args[0].clone(), args[0].clone()],
      )
    }
    Expr::FunctionCall {
      name,
      args: func_args,
    } if name == "CellularAutomaton"
      && func_args.len() == 1
      && args.len() == 1 =>
    {
      // CellularAutomaton[rule][init] — the operator form is one step. (A
      // call that stays as it is gets evaluated once more.)
      let whole = [func_args[0].clone(), args[0].clone()];
      let value =
        crate::functions::cellular_automaton_ast::cellular_automaton_ast(
          &whole,
        )?;
      if matches!(&value, Expr::FunctionCall { name, .. }
        if name == "CellularAutomaton")
      {
        return crate::evaluator::evaluate_function_call_ast(
          "CellularAutomaton",
          &whole,
        );
      }
      Ok(value)
    }
    Expr::FunctionCall {
      name,
      args: func_args,
    } if name == "Dataset" && func_args.len() == 3 => {
      // Dataset[data, type, meta][args...] — dataset querying
      crate::functions::dataset_ast::dataset_query(func_args, args)
    }
    Expr::FunctionCall {
      name,
      args: func_args,
    } if name == "ColorDataFunction" && func_args.len() == 4 => {
      // ColorDataFunction[scheme, "Gradients", range, blend][t] — apply the
      // stored blend function (the structured form ColorData["scheme"]
      // evaluates to) at t.
      apply_curried_call(&func_args[3], args)
    }
    Expr::FunctionCall {
      name,
      args: func_args,
    } if name == "BezierFunction"
      && !func_args.is_empty()
      && func_args[1..]
        .iter()
        .all(|o| matches!(o, Expr::Rule { .. })) =>
    {
      // BezierFunction[{{p1}, {p2}, ...}, opts][t] — evaluate the Bezier
      // curve at t. Wolfram ignores a `SplineDegree` here: the curve has
      // the full degree n - 1 whatever is given.
      let refused = crate::quietly(|| {
        evaluate_function_call_ast("BezierFunction", func_args)
      })?;
      if !bezier_parameter_is_numeric(args)
        || is_same_call(&refused, "BezierFunction", func_args)
          && func_args.len() > 1
      {
        return Ok(Expr::CurriedCall {
          func: Box::new(func.clone()),
          args: args.to_vec(),
        });
      }
      Ok(
        evaluate_bezier_function(&func_args[0], args)
          .unwrap_or_else(|| curried_call(func, args)),
      )
    }
    Expr::FunctionCall {
      name,
      args: func_args,
    } if name == "BezierFunction" && func_args.len() == 7 => {
      // Structured form: BezierFunction[degree, knots, {n}, {points, {}}, ...]
      // The control points live in args[3][0]. Wrap them in a 1-arg
      // BezierFunction and reuse the standard evaluator.
      if !bezier_parameter_is_numeric(args) {
        return Ok(Expr::CurriedCall {
          func: Box::new(func.clone()),
          args: args.to_vec(),
        });
      }
      if let Expr::List(slot) = &func_args[3]
        && !slot.is_empty()
      {
        Ok(
          evaluate_bezier_function(&slot[0], args)
            .unwrap_or_else(|| curried_call(func, args)),
        )
      } else {
        Err(InterpreterError::EvaluationError(
          "BezierFunction: invalid structured form".into(),
        ))
      }
    }
    Expr::FunctionCall {
      name,
      args: func_args,
    } if crate::functions::splines_package::is_splines_head(
      name,
      "SplineFunction",
    ) =>
    {
      Ok(
        crate::functions::splines_package::apply_spline_function(
          func_args, args,
        )?
        .unwrap_or_else(|| Expr::CurriedCall {
          func: Box::new(func.clone()),
          args: args.to_vec(),
        }),
      )
    }
    Expr::FunctionCall {
      name,
      args: func_args,
    } if name == "DifferenceRoot" && func_args.len() == 1 => Ok(
      crate::functions::difference_root::apply_difference_root(
        &func_args[0],
        args,
      )
      .unwrap_or_else(|| Expr::CurriedCall {
        func: Box::new(func.clone()),
        args: args.to_vec(),
      }),
    ),
    Expr::FunctionCall {
      name,
      args: func_args,
    } if name == "BSplineFunction" && func_args.len() == 9 => {
      // BSplineFunction[dim, ranges, degrees, closed, {net, Automatic},
      // knots, orders, ...][params] — evaluate the spline (or the
      // derivative its orders slot asks for) at the given parameters.
      if let Expr::List(orders) = &func_args[6]
        && let [Expr::Integer(k)] = orders.as_slice()
        && *k > 0
      {
        let mut base = func_args.to_vec();
        base[6] = Expr::List(vec![Expr::Integer(0)].into());
        if args
          .iter()
          .all(|a| crate::functions::math_ast::try_eval_to_f64(a).is_some())
          && let Some(derived) = bspline_curve_derivative(&base, *k as usize)
        {
          return Ok(evaluate_bspline_function(&derived, args));
        }
        return Ok(Expr::CurriedCall {
          func: Box::new(func.clone()),
          args: args.to_vec(),
        });
      }
      Ok(evaluate_bspline_function(func_args, args))
    }
    Expr::FunctionCall {
      name,
      args: func_args,
    } if name == "TransformationFunction" && func_args.len() == 1 => {
      // TransformationFunction[matrix][{x, y, ...}] — apply affine transformation
      apply_transformation_function(&func_args[0], args)
    }
    Expr::FunctionCall {
      name,
      args: func_args,
    } if name == "CompiledFunction"
      && func_args.len() == 3
      && matches!(&func_args[2], Expr::Identifier(s) if s == "Listable") =>
    {
      // `Compile[…, RuntimeAttributes -> {Listable}]` makes the resulting
      // CompiledFunction itself Listable: a call with an array deeper than
      // a parameter's declared rank (e.g. `f[{1+I, 2+I}, y]` where `x` is
      // declared `_Complex`, i.e. rank 0; or an `{x,_Real,2}` parameter
      // called with a list of matrices) threads element-wise over the
      // outermost excess dimension, broadcasting the other arguments — the
      // idiom Wolfram Demonstrations Project notebooks lean on to evaluate
      // a `Compile`d kernel over a batch of inputs in one call. Without
      // this, the list was passed straight into the body as one opaque
      // value, so a body using it at its declared rank (e.g.
      // `NestWhileList[…, x, …]`, or `Partition[line, 2, 1]` expecting one
      // point list) silently computed the wrong thing instead of a
      // per-element result. When the excess is more than one dimension
      // (e.g. a `{name,_Real,2}` parameter fed a rank-4 array), peeling
      // off one dimension here and recursing through `apply_curried_call`
      // below threads over the remaining excess dimensions in turn, just
      // as real Mathematica's Listable does.
      let specs: Vec<&Expr> = match &func_args[0] {
        Expr::List(items) => items.iter().collect(),
        other => vec![other],
      };
      let ranks: Vec<usize> =
        specs.iter().map(|s| compile_spec_rank(s)).collect();
      let threads: Vec<bool> = args
        .iter()
        .zip(ranks.iter())
        .map(|(a, &r)| expr_array_depth(a) > r)
        .collect();
      match listable_thread_args(args, &threads) {
        Some(rows) => {
          let mut results = Vec::with_capacity(rows.len());
          for threaded_args in &rows {
            results.push(apply_curried_call(func, threaded_args)?);
          }
          Ok(Expr::List(results.into()))
        }
        // No listed threading argument (or mismatched lengths) — behave
        // exactly like the plain 2-argument CompiledFunction.
        _ => apply_curried_call(
          &call(
            "CompiledFunction",
            vec![func_args[0].clone(), func_args[1].clone()],
          ),
          args,
        ),
      }
    }
    Expr::FunctionCall {
      name,
      args: func_args,
    } if name == "CompiledFunction" && func_args.len() == 2 => {
      // CompiledFunction[specs, body][args…] — bind each argument at its
      // declared type and evaluate the body.
      let specs: Vec<&Expr> = match &func_args[0] {
        Expr::List(items) => items.iter().collect(),
        other => vec![other],
      };
      let body = &func_args[1];
      // While a plot probes its body with the plot variables still free,
      // running the compiled body on those symbols would unroll every
      // iteration symbolically (exponential in the iteration count). Leave
      // the call unevaluated; it is evaluated per numeric sample instead.
      if SYMBOLIC_PLOT_PROBE.with(|p| p.get() > 0)
        && specs.iter().zip(args.iter()).any(|(spec, arg)| {
          if compile_spec_rank(spec) == 0 {
            matches!(arg, Expr::Identifier(_) | Expr::FunctionCall { .. })
          } else {
            holds_free_symbol(arg)
          }
        })
      {
        return Ok(Expr::CurriedCall {
          func: Box::new(func.clone()),
          args: args.to_vec(),
        });
      }
      let any_real = specs.iter().zip(args.iter()).any(|(spec, _)| {
        matches!(compile_arg_spec(spec, body), Some((_, true)))
      });
      // Machine evaluation of the body first; the symbolic evaluation below
      // covers everything it cannot do (as Wolfram evaluates uncompilable
      // code outside the compiled function, its results typed real). In
      // compiled code a `_Complex` argument does not make an integer result
      // real: `Compile[{{c, _Complex}}, 1][2.]` is `1`.
      if let Some(params) = compile_vm_params(&specs, body)
        && let Some(result) =
          crate::functions::compile_vm::run(&params, body, args)
      {
        let real_arg = specs.iter().any(|spec| {
          matches!(compile_arg_spec(spec, body), Some((_, true)))
            && !compile_spec_declares(spec, "Complex")
        }) && !compiled_expr_is_integer(
          body,
          &compile_integer_params(&specs, body),
        );
        return Ok(if real_arg {
          coerce_to_real(&result)
        } else {
          result
        });
      }
      let bound: Vec<(String, Expr)> = specs
        .iter()
        .zip(args.iter())
        .filter_map(|(spec, arg)| {
          let (name, real) = compile_arg_spec(spec, body)?;
          Some((
            name,
            if real {
              coerce_to_real(arg)
            } else {
              arg.clone()
            },
          ))
        })
        .collect();
      let bindings: Vec<(&str, &Expr)> =
        bound.iter().map(|(p, a)| (p.as_str(), a)).collect();
      let substituted = crate::syntax::substitute_parameters(body, &bindings);
      let result = evaluate_expr_to_expr(&substituted)?;
      // A compiled function whose arguments include a real works in machine
      // reals throughout, so exact numbers that leaked in from literals come
      // back inexact: `Compile[{{x, _Real, 0}}, Clip[x, {-4, 4}]][-5.]` is
      // `-4.`, not the exact bound. An all-integer signature keeps its exact
      // result.
      Ok(
        if any_real
          && !compiled_expr_is_integer(
            body,
            &compile_integer_params(&specs, body),
          )
        {
          coerce_to_real(&result)
        } else {
          result
        },
      )
    }
    Expr::FunctionCall {
      name,
      args: func_args,
    } if name == "CompiledFunction" => {
      // A `CompiledFunction[…]` restored from a saved notebook (e.g. a
      // Demonstration's `SaveDefinitions -> True` dump) carries Mathematica's
      // full serialized form — id tuple, argument patterns, type/constant
      // tables, raw bytecode, the uncompiled pure function, and a trailing
      // evaluation flag — not the 2-argument `[specs, body]` shape woxi's own
      // `Compile` produces above. woxi has no bytecode VM to run the middle
      // arguments, but real Mathematica always embeds an uncompiled
      // `Function[…]` alongside the bytecode as a correctness fallback (it's
      // what runs when the compiled code can't handle an argument); applying
      // that instead gives the same result the bytecode would. Without this,
      // the call falls through to the generic case below and returns
      // unevaluated — which then never collapses to a number and blows up
      // any surrounding computation that reruns it (e.g. a Manipulate whose
      // body composes it dozens of times).
      // `CompiledFunction` holds its arguments (like `Compile`), so an
      // embedded `Function[…]` is still the literal, unevaluated
      // `FunctionCall` AST here, not the `NamedFunction`/`Function` value
      // `Function[…]` evaluates to — evaluate it first to get something
      // `apply_curried_call` can invoke.
      // While a plot probes its body with the plot variables still free, the
      // fallback would unroll every iteration on those symbols (exponential
      // in the iteration count), so the call stays unevaluated until it is
      // sampled with numbers — as with the 2-argument form above.
      // Arguments declared `_Real`/`_Complex` enter the compiled code as
      // machine numbers (an exact `87/5` must not turn the body's iteration
      // into exact rational arithmetic), and a real signature makes the
      // result a machine number too — as in the 2-argument form above.
      let real_params = serialized_real_params(func_args);
      let any_real = real_params.iter().any(|&r| r);
      let coerced: Vec<Expr> = args
        .iter()
        .enumerate()
        .map(|(i, a)| {
          if real_params.get(i).copied().unwrap_or(false) {
            coerce_to_real(a)
          } else {
            a.clone()
          }
        })
        .collect();
      let args = coerced.as_slice();
      // A compiled result is a homogeneous tensor: a list that mixes reals
      // with integers is a real tensor (`{4.2, 17.4, 1.}`), while an
      // all-integer list or an integer stays integer (an index list the
      // caller then uses with Part).
      fn contains_real(e: &Expr) -> bool {
        match e {
          Expr::Real(_) => true,
          Expr::List(items) => items.iter().any(contains_real),
          _ => false,
        }
      }
      let finish = |result: Expr| {
        if any_real && matches!(result, Expr::List(_)) && contains_real(&result)
        {
          coerce_to_real(&result)
        } else {
          result
        }
      };
      let probing_symbolically = SYMBOLIC_PLOT_PROBE.with(|p| p.get() > 0)
        && args.iter().any(holds_free_symbol);
      match func_args.iter().find(|a| {
        matches!(a, Expr::NamedFunction { .. } | Expr::Function { .. })
          || matches!(a, Expr::FunctionCall { name, .. } if name == "Function")
      }) {
        Some(_) if probing_symbolically => Ok(Expr::CurriedCall {
          func: Box::new(func.clone()),
          args: args.to_vec(),
        }),
        Some(pure_fn) => {
          // A `Compile[…, RuntimeAttributes -> {Listable}]` dump embeds
          // `Function[params, body, Listable]`; threading it over *every*
          // list argument would also split arguments that are declared
          // with a rank (`{Blank[Real], 1}` is a whole vector). Thread only
          // over the excess depth, as the plain `Compile` form does, then
          // apply the function without its attribute.
          if let Expr::FunctionCall {
            name: fname,
            args: fargs,
          } = pure_fn
            && fname == "Function"
            && fargs.len() == 3
            && function_attrs_listable(&fargs[2])
          {
            let ranks: Vec<usize> = match func_args.get(1) {
              Some(Expr::List(items)) => {
                items.iter().map(serialized_spec_rank).collect()
              }
              _ => Vec::new(),
            };
            let threads: Vec<bool> = args
              .iter()
              .zip(ranks.iter())
              .map(|(a, &r)| expr_array_depth(a) > r)
              .collect();
            return if let Some(rows) = listable_thread_args(args, &threads) {
              let mut results = Vec::with_capacity(rows.len());
              for row in &rows {
                results.push(apply_curried_call(func, row)?);
              }
              Ok(Expr::List(results.into()))
            } else {
              let plain = call("Function", fargs[..2].to_vec());
              if let Some(result) = serialized_vm_run(func_args, &plain, args) {
                return Ok(result);
              }
              let plain = evaluate_expr_to_expr(&plain)?;
              apply_curried_call(&plain, args).map(finish)
            };
          }
          if let Some(result) = serialized_vm_run(func_args, pure_fn, args) {
            return Ok(result);
          }
          let pure_fn = evaluate_expr_to_expr(pure_fn)?;
          apply_curried_call(&pure_fn, args).map(finish)
        }
        None => Ok(Expr::CurriedCall {
          func: Box::new(func.clone()),
          args: args.to_vec(),
        }),
      }
    }
    Expr::FunctionCall {
      name,
      args: func_args,
    } => {
      // Property access on a canonical music object, e.g.
      // MusicNote[<|…|>]["Pitch"] or MusicChord[<|…|>]["PitchList"].
      if let Some(result) = crate::functions::music_ast::music_property_access(
        name, func_args, args,
      ) {
        return Ok(result);
      }
      // Curried function: f[a][b] becomes f[a, b]
      // Special case: operator forms where f[x][y] becomes f[y, x]
      if (name == "MapAt" || name == "SubsetMap")
        && func_args.len() == 2
        && args.len() == 1
      {
        let new_args =
          vec![func_args[0].clone(), args[0].clone(), func_args[1].clone()];
        return apply_operator_form(func, args, name, &new_args);
      }
      if name == "Insert" && func_args.len() == 2 && args.len() == 1 {
        let new_args =
          vec![args[0].clone(), func_args[0].clone(), func_args[1].clone()];
        return apply_operator_form(func, args, name, &new_args);
      }
      // TakeLargestBy[f, n][list] -> TakeLargestBy[list, f, n] (and likewise
      // TakeSmallestBy): the applied list becomes the first argument.
      if (name == "TakeLargestBy" || name == "TakeSmallestBy")
        && func_args.len() == 2
        && args.len() == 1
      {
        let new_args =
          vec![args[0].clone(), func_args[0].clone(), func_args[1].clone()];
        return apply_operator_form(func, args, name, &new_args);
      }
      // NearestTo[x][data] -> Nearest[data, x];
      // NearestTo[x, n][data] -> Nearest[data, x, n].
      if name == "NearestTo"
        && args.len() == 1
        && (func_args.len() == 1 || func_args.len() == 2)
        && !crate::evaluator::dispatch::argument_messages::is_invalid_nearest_to(
          func_args,
        )
      {
        let mut new_args = args.to_vec();
        new_args.extend(func_args.iter().cloned());
        return apply_operator_form(func, args, "Nearest", &new_args);
      }
      if let Some(recorded) = recorded_nearest(name, func_args) {
        return apply_nearest_function(func, &recorded, args);
      }
      // Nearest[data] is a NearestFunction; applying it forwards to the direct
      // form: Nearest[data][x] -> Nearest[data, x], and
      // Nearest[data][x, n] -> Nearest[data, x, n].
      if name == "Nearest"
        && is_nearest_function_head(func_args)
        && (1..=2).contains(&args.len())
      {
        let mut new_args = vec![func_args[0].clone()];
        new_args.extend(args.iter().cloned());
        new_args.extend(func_args[1..].iter().cloned());
        let result = evaluate_function_call_ast("Nearest", &new_args)?;
        return Ok(keep_nearest_function_applied(
          result, name, func_args, args,
        ));
      }
      // AlphabeticOrder[][s1, s2] and AlphabeticOrder[lang][s1, s2] ->
      // AlphabeticOrder[s1, s2] / AlphabeticOrder[s1, s2, lang].
      if name == "AlphabeticOrder" && func_args.len() <= 1 && args.len() == 2 {
        let mut new_args = args.to_vec();
        new_args.extend(func_args.iter().cloned());
        let result = evaluate_function_call_ast(name, &new_args)?;
        return Ok(if is_same_call(&result, name, &new_args) {
          curried_call(func, args)
        } else {
          result
        });
      }
      // (`Merge[f, g]` has reported its data already.)
      if name == "Merge" && func_args.len() > 1 {
        crate::emit_message(&format!(
          "Merge::argx: Merge called with {} arguments; 1 argument is expected.",
          func_args.len()
        ));
      }
      if is_subject_first_operator(name)
        && func_args.len() == 1
        && args.len() == 1
        && operator_form_accepts_subject(name, &args[0])
      {
        // Operator form: prepend the argument instead of appending
        let new_args = vec![args[0].clone(), func_args[0].clone()];
        apply_operator_form(func, args, name, &new_args)
      } else if name == "StringReplacePart"
        && func_args.len() == 2
        && args.len() == 1
      {
        // StringReplacePart[snew, pos][s] -> StringReplacePart[s, snew, pos]
        let new_args =
          vec![args[0].clone(), func_args[0].clone(), func_args[1].clone()];
        apply_operator_form(func, args, name, &new_args)
      } else if (name == "Nest" || name == "NestList")
        && func_args.len() == 2
        && args.len() == 1
      {
        // Nest[f, n][x] -> Nest[f, x, n] (likewise NestList)
        let new_args =
          vec![func_args[0].clone(), args[0].clone(), func_args[1].clone()];
        apply_operator_form(func, args, name, &new_args)
      } else if (name == "Fold" || name == "FoldList")
        && func_args.len() == 1
        && (args.len() == 1 || args.len() == 2)
      {
        // Fold[f][list] -> Fold[f, list] and Fold[f][x, list] ->
        // Fold[f, x, list] (likewise FoldList)
        let mut new_args = vec![func_args[0].clone()];
        new_args.extend(args.iter().cloned());
        apply_operator_form(func, args, name, &new_args)
      } else if name == "Composition" && !func_args.is_empty() {
        // Composition[f, g, h][x] applies functions right-to-left: f[g[h[x]]]
        Ok(compose_and_evaluate(func_args.iter().rev(), args)?)
      } else if name == "RightComposition" && !func_args.is_empty() {
        // RightComposition[f, g, h][x] applies functions left-to-right: h[g[f[x]]]
        Ok(compose_and_evaluate(func_args.iter(), args)?)
      } else if (name == "MapAt" || name == "SubsetMap")
        && func_args.len() == 2
        && args.len() == 1
      {
        // MapAt[f, pos][expr] -> MapAt[f, expr, pos] (likewise SubsetMap)
        let new_args =
          vec![func_args[0].clone(), args[0].clone(), func_args[1].clone()];
        apply_operator_form(func, args, name, &new_args)
      } else if name == "ReplaceAt" && func_args.len() == 2 && args.len() == 1 {
        // ReplaceAt[rules, pos][expr] -> ReplaceAt[expr, rules, pos]. Unlike
        // MapAt, ReplaceAt takes the subject as its FIRST argument.
        let new_args =
          vec![args[0].clone(), func_args[0].clone(), func_args[1].clone()];
        apply_operator_form(func, args, name, &new_args)
      } else if name == "Key" && func_args.len() == 1 && args.len() != 1 {
        crate::emit_message(&crate::syntax::format_message_with_expr(
          "Key::argx: ",
          func,
          &format!(
            " called with {} arguments; 1 argument is expected.",
            args.len()
          ),
        ));
        Ok(curried_call(func, args))
      } else if name == "Key" && func_args.len() == 1 && args.len() == 1 {
        // Key[k][assoc] — extract value for key k from association
        let key = &func_args[0];
        let key_str = expr_to_string(key);
        if let Expr::Association(pairs) = &args[0] {
          for (k, v) in pairs {
            if expr_to_string(k) == key_str {
              return Ok(
                crate::functions::association_ast::assoc_entry_value(k, v),
              );
            }
          }
          // Key not found: return Missing["KeyAbsent", k]
          Ok(call("Missing", vec![str_expr("KeyAbsent"), key.clone()]))
        } else {
          // Not an association: return unevaluated
          crate::emit_message(&crate::syntax::format_message_with_expr(
            "Key::invak: The argument ",
            &args[0],
            " is not a valid Association.",
          ));
          Ok(Expr::CurriedCall {
            func: Box::new(func.clone()),
            args: args.to_vec(),
          })
        }
      } else if name == "Derivative"
        && let Some(result) = try_sub_value_curried_match(func, args)
      {
        // A definition made for a derivative (`w' = …`, which stores the
        // rule for `Derivative[1]` of w's value) comes before the built-in
        // rules, as in wolframscript.
        result
      } else if name == "Derivative"
        && func_args.len() == 1
        && args.len() == 1
        && let Expr::Integer(n) = &func_args[0]
        && *n >= 0
        && let Expr::NamedFunction {
          params,
          body,
          bracketed,
        } = &args[0]
        && params.len() == 1
        && let Ok(result) = crate::evaluator::evaluate_function_call_ast(
          "D",
          &[
            body.as_ref().clone(),
            Expr::List(
              vec![Expr::Identifier(params[0].clone()), Expr::Integer(*n)]
                .into(),
            ),
          ],
        )
        && !matches!(&result, Expr::FunctionCall { name, .. } if name == "D")
      {
        // `Derivative[n][Function[{q}, body]]` (or `Function[q, body]`) is
        // the function of the n-th derivative of its body.
        Ok(Expr::NamedFunction {
          params: params.clone(),
          body: Box::new(result),
          bracketed: *bracketed,
        })
      } else if name == "Derivative"
        && func_args.len() > 1
        && func_args.iter().all(|a| matches!(a, Expr::Integer(_)))
      {
        // If every derivative order is 0, the derivative is the identity:
        // Derivative[0, 0, ..., 0][f] simplifies to f (or f applied to args,
        // if this is Derivative[0, ...][f][x, y, ...]).
        if func_args.iter().all(|a| matches!(a, Expr::Integer(0))) {
          if args.is_empty() {
            return Ok(args.first().cloned().unwrap_or_else(|| func.clone()));
          }
          if args.len() == 1 {
            return Ok(args[0].clone());
          }
          // Multi-arg: apply the body to the args.
          return evaluate_function_call_ast("CompoundExpression", args);
        }
        // `Derivative[n1, ..., nk][List]` — fold to a Function that
        // returns a `List` of length `k`. Each entry is `D[#i, #1^n1, …,
        // #k^nk]`: 1 when exactly that position has order 1 and every
        // other position has order 0, otherwise 0.
        if args.len() == 1
          && matches!(&args[0], Expr::Identifier(s) if s == "List")
        {
          let orders: Vec<i128> = func_args
            .iter()
            .map(|a| match a {
              Expr::Integer(n) => *n,
              _ => 0,
            })
            .collect();
          let any_high = orders.iter().any(|n| *n > 1 || *n < 0);
          let ones: Vec<usize> = orders
            .iter()
            .enumerate()
            .filter_map(|(i, n)| if *n == 1 { Some(i) } else { None })
            .collect();
          let body: Expr = if any_high || ones.len() > 1 {
            Expr::List(orders.iter().map(|_| Expr::Integer(0)).collect())
          } else if ones.len() == 1 {
            let target = ones[0];
            Expr::List(
              (0..orders.len())
                .map(|i| {
                  if i == target {
                    Expr::Integer(1)
                  } else {
                    Expr::Integer(0)
                  }
                })
                .collect(),
            )
          } else {
            // Every order is zero — this branch is unreachable because
            // the all-zeros guard above caught it, but keep the fallback
            // for completeness.
            Expr::List((0..orders.len()).map(|i| Expr::Slot(i + 1)).collect())
          };
          return Ok(Expr::Function {
            body: Box::new(body),
          });
        }
        // `Derivative[n1, …, nk][body &]` where the body only uses slots
        // up to index `k_max`: any non-zero order beyond `k_max`
        // differentiates with respect to a slot that doesn't appear, so
        // the result is `0 &`. Matches wolframscript: `Derivative[0, 1][# &]`
        // → `0 &`.
        if args.len() == 1
          && let Expr::Function { body } = &args[0]
        {
          let max_slot = max_slot_index(body);
          let orders: Vec<i128> = func_args
            .iter()
            .map(|a| match a {
              Expr::Integer(n) => *n,
              _ => 0,
            })
            .collect();
          let beyond_zero = orders
            .iter()
            .enumerate()
            .any(|(i, n)| (i + 1) > max_slot && *n > 0);
          if beyond_zero {
            return Ok(Expr::Function {
              body: Box::new(Expr::Integer(0)),
            });
          }
          // Try to evaluate `Derivative[n1, …, nk][body &]` symbolically.
          // For each slot k with order n_k > 0 we either factor the current
          // expression as `c * dummy_k^p` (constant `c` × pure power) and
          // splice in the right-nested chain `p*((p-1)*…*dummy_k^(p-n_k))`,
          // or fall back to ordinary `differentiate_expr` repeated n_k
          // times. The chain branch is what makes wolframscript's preserved
          // multiplication structure (e.g. `Cos[#1]*(3*(2*#2)) &`) come
          // through unsimplified.
          if let Some(result) = differentiate_function_body(body, &orders) {
            return Ok(Expr::Function {
              body: Box::new(result),
            });
          }
        }
        // `Derivative[n1, …, nk][Function[{x1, …, xk}, body]]` — the
        // named-parameter analog of the slot-based case above. Each
        // order lines up with the parameter at the same position, so no
        // slot renumbering is needed; a mismatched parameter count is left
        // unevaluated (falls through to the generic CurriedCall below).
        if args.len() == 1
          && let Expr::NamedFunction {
            params,
            body,
            bracketed,
          } = &args[0]
          && params.len() == func_args.len()
        {
          let orders: Vec<i128> = func_args
            .iter()
            .map(|a| match a {
              Expr::Integer(n) => *n,
              _ => 0,
            })
            .collect();
          if let Some(result) =
            differentiate_named_function_body(body, params, &orders)
          {
            return Ok(Expr::NamedFunction {
              params: params.clone(),
              body: Box::new(result),
              bracketed: *bracketed,
            });
          }
        }
        // `Derivative[d1, …, dn][InterpolatingFunction[…]]` of an n-D grid
        // interpolation is the same interpolation tagged with its partial
        // derivative orders, which the evaluator differentiates exactly.
        let orders: Option<Vec<i128>> = func_args
          .iter()
          .map(|d| match d {
            Expr::Integer(k) if *k >= 0 => Some(*k),
            _ => None,
          })
          .collect();
        // A kernel-layout grid (as wolframscript stores it) is read into
        // that form first.
        let native_grid = match args.first() {
          Some(Expr::FunctionCall {
            name: interp_name,
            args: interp_args,
          }) if interp_name == "InterpolatingFunction" => {
            crate::functions::ode_ast::kernel_grid_interpolating_function(
              interp_args,
            )
            .map(|a| call("InterpolatingFunction", a))
          }
          _ => None,
        };
        if args.len() == 1
          && let Some(orders) = orders
          && let Expr::FunctionCall {
            name: interp_name,
            args: interp_args,
          } = native_grid.as_ref().unwrap_or(&args[0])
          && interp_name == "InterpolatingFunction"
          && matches!(interp_args.len(), 4 | 5)
          && matches!(&interp_args[2], Expr::List(o) if o.len() == orders.len())
          && matches!(&interp_args[3], Expr::List(c) if c.len() == orders.len())
        {
          let previous: Vec<i128> = match interp_args.get(4) {
            Some(Expr::List(prev)) if prev.len() == orders.len() => prev
              .iter()
              .map(|p| match p {
                Expr::Integer(k) => *k,
                _ => 0,
              })
              .collect(),
            _ => vec![0; orders.len()],
          };
          let mut new_args: Vec<Expr> = interp_args[..4].to_vec();
          new_args.push(Expr::List(
            orders
              .iter()
              .zip(&previous)
              .map(|(a, b)| Expr::Integer(a + b))
              .collect(),
          ));
          return Ok(call("InterpolatingFunction", new_args));
        }
        // `Derivative[n1, …, nk][f]` of a defined `f` is the pure function
        // of the derivative: `2*#1*#2 &` for `f[a_, t_] := a t^2`.
        if let [Expr::Identifier(func_name)] = args
          && let Some(orders) = func_args
            .iter()
            .map(|o| match o {
              Expr::Integer(n) if *n >= 0 => Some(*n),
              _ => None,
            })
            .collect::<Option<Vec<i128>>>()
          && let Some(derivative) =
            multi_derivative_of_definition(func_name, &orders)
        {
          let (dummies, body) = derivative?;
          let slots: Vec<Expr> =
            (1..=dummies.len()).map(Expr::Slot).collect();
          let bindings: Vec<(&str, &Expr)> = dummies
            .iter()
            .map(String::as_str)
            .zip(slots.iter())
            .collect();
          return Ok(Expr::Function {
            body: Box::new(crate::syntax::substitute_variables(
              &body, &bindings,
            )),
          });
        }
        // Multi-index derivative: Derivative[n1, n2, ...][f] — keep as
        // CurriedCall since the flattened form is ambiguous with
        // Derivative[n, f, x] (nth derivative of f at x).
        Ok(Expr::CurriedCall {
          func: Box::new(func.clone()),
          args: args.to_vec(),
        })
      } else if !args.is_empty()
        && matches!(
        name.as_str(),
        "Derivative"
          | "Apply"
          | "Map"
          | "MapIndexed"
          | "MapApply"
          | "MapThread"
          | "Scan"
          | "Append"
          | "Prepend"
          | "Take"
          | "Drop"
          | "IntervalMemberQ"
          | "Comap"
          | "ComapApply"
          | "KeyMap"
          | "AssociationMap"
          | "KeyValueMap"
      ) {
        // `Derivative[n][const]` → `0&` for n ≥ 1, `const&` for n == 0.
        // Caught here (before flattening) so the multi-index `Derivative[1, 0]`
        // form, which goes through evaluate_function_call_ast directly, stays
        // symbolic. Constants are atomic numerics that can't be a derivative
        // order interpretation: Real, Rational, Constant, BigFloat, Complex,
        // and Integer (since `Derivative[1, 0][f]` already routed through the
        // multi-index branch above and never reaches here).
        // `Derivative[n][InterpolatingFunction[…]]` is another
        // InterpolatingFunction that carries the derivative order, so `f'`
        // stays an interpolating function the way wolframscript reports it.
        // A kernel-layout one (as stored by wolframscript) is read into
        // Woxi's own form first.
        let native_interp = match &args[0] {
          Expr::FunctionCall {
            name: interp_name,
            args: interp_args,
          } if name == "Derivative"
            && interp_name == "InterpolatingFunction"
            && interp_args.len() == 5 =>
          {
            crate::functions::ode_ast::kernel_interpolating_function_to_native(
              interp_args,
            )
            .map(|a| call("InterpolatingFunction", a))
          }
          _ => None,
        };
        if name == "Derivative"
          && func_args.len() == 1
          && args.len() == 1
          && let Expr::Integer(extra) = &func_args[0]
          && *extra >= 0
          && let Expr::FunctionCall {
            name: interp_name,
            args: interp_args,
          } = native_interp.as_ref().unwrap_or(&args[0])
          && interp_name == "InterpolatingFunction"
          && crate::functions::ode_ast::is_native_1d_interpolation(interp_args)
        {
          // A periodic function keeps its trailing periodicity marker.
          let periodic =
            crate::functions::ode_ast::periodic_interpolation_base(interp_args);
          let base = periodic.unwrap_or(interp_args);
          let mut new_args: Vec<Expr> = base.to_vec();
          while new_args.len() < 3 {
            new_args.push(Expr::Integer(1));
          }
          let previous = match new_args.get(3) {
            Some(Expr::Integer(n)) => *n,
            _ => 0,
          };
          let total = previous + extra;
          if new_args.len() == 4 {
            new_args[3] = Expr::Integer(total);
          } else {
            new_args.push(Expr::Integer(total));
          }
          if periodic.is_some() {
            new_args.push(interp_args[4].clone());
          }
          return Ok(call("InterpolatingFunction", new_args));
        }
        // `Derivative[k…][BSplineFunction[…]]` is the spline object again,
        // with the derivative orders it is to be evaluated at in its
        // seventh slot.
        if name == "Derivative"
          && args.len() == 1
          && let Expr::FunctionCall {
            name: spline_name,
            args: spline,
          } = &args[0]
          && spline_name == "BSplineFunction"
          && spline.len() == 9
          && let Expr::List(orders) = &spline[6]
          && orders.len() == func_args.len()
          && func_args
            .iter()
            .all(|k| matches!(k, Expr::Integer(n) if *n >= 0))
        {
          let summed: Vec<Expr> = orders
            .iter()
            .zip(func_args.iter())
            .map(|(o, k)| match (o, k) {
              (Expr::Integer(a), Expr::Integer(b)) => Expr::Integer(a + b),
              _ => o.clone(),
            })
            .collect();
          let mut new_args = spline.to_vec();
          new_args[6] = Expr::List(summed.into());
          return Ok(call("BSplineFunction", new_args));
        }
        // The zeroth derivative is the function itself.
        if name == "Derivative"
          && args.len() == 1
          && matches!(func_args.as_slice(), [Expr::Integer(0)])
        {
          return Ok(args[0].clone());
        }
        if name == "Derivative" && func_args.len() == 1 && args.len() == 1 {
          let arg0 = &args[0];
          let is_constant_arg = matches!(
            arg0,
            Expr::Integer(_)
              | Expr::Real(_)
              | Expr::BigFloat(_, _)
              | Expr::BigInteger(_)
              | Expr::Constant(_)
          ) || matches!(
            arg0,
            Expr::FunctionCall { name: rn, .. }
              if rn == "Rational" || rn == "Complex"
          ) || matches!(
            arg0,
            Expr::Identifier(s) if s == "I"
              || crate::functions::predicate_ast::is_numeric_q(arg0)
          );
          if is_constant_arg {
            // Integer order: 0 -> const&, otherwise 0&. Non-integer order:
            // wolframscript also folds to 0& (treating the order as nonzero).
            let body = match &func_args[0] {
              Expr::Integer(0) => arg0.clone(),
              _ => Expr::Integer(0),
            };
            return Ok(Expr::Function {
              body: Box::new(body),
            });
          }
        }
        // A single order differentiates a single function.
        if name == "Derivative"
          && func_args.len() == 1
          && args.len() > 1
          && matches!(&func_args[0], Expr::Integer(_))
        {
          return Ok(Expr::CurriedCall {
            func: Box::new(func.clone()),
            args: args.to_vec(),
          });
        }
        // `Derivative[n][f][a]` is held flat as `Derivative[n, f, a]`; a
        // further application (`Derivative[1][f][a][x]`, the derivative of
        // a curried function) is a new call, not more arguments of `f'`.
        // (With two orders, `Derivative[1/2, 1][f]`, it is that call.)
        if name == "Derivative"
          && (func_args.len() >= 3
            || matches!(func_args.as_slice(), [_, second]
              if crate::evaluator::dispatch::calculus_functions::is_derivative_order(second)))
        {
          return Ok(Expr::CurriedCall {
            func: Box::new(func.clone()),
            args: args.to_vec(),
          });
        }
        // Away from 0 there is nothing of a `DiracDelta`.
        if name == "Derivative"
          && let [Expr::Integer(1..), Expr::Identifier(delta)] =
            func_args.as_slice()
          && delta == "DiracDelta"
          && let [at] = args
          && crate::functions::math_ast::try_eval_to_f64(at)
            .is_some_and(|v| v.abs() > 1e-12)
        {
          return Ok(Expr::Integer(0));
        }
        // Known operator-form functions: flatten curried call
        let mut new_args = func_args.clone();
        new_args.extend(args.iter().cloned());
        if matches!(name.as_str(), "Derivative" | "Take" | "Drop" | "MapThread")
        {
          let result = evaluate_function_call_ast(name, &new_args)?;
          // Only a call with one argument is held flat: `f'[x, y]` is
          // `Derivative[1][f][x, y]`.
          if let (
            "Derivative",
            [order, target],
            [_, _, ..],
            Expr::FunctionCall { name: head, args: kept },
          ) = (name.as_str(), func_args.as_slice(), args, &result)
            && head == "Derivative"
            && kept.len() == new_args.len()
          {
            return Ok(Expr::CurriedCall {
              func: Box::new(Expr::CurriedCall {
                func: Box::new(call("Derivative", vec![order.clone()])),
                args: vec![target.clone()],
              }),
              args: args.to_vec(),
            });
          }
          Ok(result)
        } else {
          apply_operator_form(func, args, name, &new_args)
        }
      } else if matches!(
        name.as_str(),
        "ReplaceAll" | "ReplaceRepeated"
      ) && args.len() == 1
        && func_args.len() == 2
      {
        // A failed replacement is no operator.
        crate::emit_message(&format!(
          "{name}::argx: {name} called with 2 arguments; 1 argument is \
           expected."
        ));
        Ok(Expr::CurriedCall {
          func: Box::new(func.clone()),
          args: args.to_vec(),
        })
      } else if matches!(
        name.as_str(),
        "Replace" | "ReplaceAll" | "ReplaceRepeated"
      ) && args.len() == 1
      {
        // Curried replacement: Replace[rules][expr] = Replace[expr, rules].
        // The expr argument comes FIRST in the uncurried form — the opposite
        // of Map/Apply-style operator forms.
        let mut new_args = args.to_vec();
        new_args.extend(func_args.iter().cloned());
        evaluate_function_call_ast(name, &new_args)
      } else if name == "Function"
        && (func_args.len() == 2
          && crate::evaluator::dispatch::structural::report_invalid_parameters(
            func_args,
          )
          || func_args.len() == 3
            // (A list is taken apart first.)
            && !(function_attrs_listable(&func_args[2])
              && args.iter().any(|a| matches!(a, Expr::List(_))))
            && report_unknown_attributes(&func_args[2]))
      {
        Ok(Expr::CurriedCall {
          func: Box::new(func.clone()),
          args: args.to_vec(),
        })
      } else if name == "Function" && func_args.len() >= 2 {
        // Function[{params...}, body, attrs?][args...] — substitute params
        // with args in body and evaluate. Hold attributes on the 3rd arg
        // are honored by the caller (see function_hold_attributes); here
        // we just bind and evaluate.
        let params: Vec<String> = match &func_args[0] {
          Expr::List(items) => items
            .iter()
            .filter_map(|e| match e {
              Expr::Identifier(n) => Some(n.clone()),
              _ => None,
            })
            .collect(),
          Expr::Identifier(n) => vec![n.clone()],
          _ => Vec::new(),
        };
        if func_args.len() == 3 && function_attrs_listable(&func_args[2]) {
          let threads = vec![true; args.len()];
          if let Some(rows) = listable_thread_args(args, &threads) {
            let mut results = Vec::with_capacity(rows.len());
            for row in &rows {
              results.push(apply_curried_call(func, row)?);
            }
            return Ok(Expr::List(results.into()));
          }
        }
        let body = &func_args[1];
        if params.is_empty() {
          let substituted = crate::syntax::apply_slots(func, body, args);
          evaluate_expr_to_expr(&substituted)
        } else {
          let bindings: Vec<(&str, &Expr)> = params
            .iter()
            .zip(args.iter())
            .map(|(p, a)| (p.as_str(), a))
            .collect();
          let substituted =
            crate::syntax::substitute_parameters(body, &bindings);
          evaluate_expr_to_expr(&substituted)
        }
      } else if let Some(result) = try_sub_value_curried_match(func, args) {
        result
      } else {
        // Unknown/symbolic curried call: preserve the CurriedCall form
        // e.g. f[g][x] stays as f[g][x], not f[g, x]
        Ok(Expr::CurriedCall {
          func: Box::new(func.clone()),
          args: args.to_vec(),
        })
      }
    }
    Expr::Association(pairs) => {
      // assoc["key"] — association lookup, one lookup per key, exactly as
      // for an association a symbol holds.
      if args.is_empty() {
        Ok(Expr::CurriedCall {
          func: Box::new(func.clone()),
          args: args.to_vec(),
        })
      } else {
        Ok(
          crate::evaluator::pattern_matching::association_lookup_chain(
            pairs, args,
          ),
        )
      }
    }
    Expr::List(_) => {
      // {f, g}[x] stays unevaluated as a CurriedCall in Wolfram Language
      Ok(Expr::CurriedCall {
        func: Box::new(func.clone()),
        args: args.to_vec(),
      })
    }
    Expr::CurriedCall { .. } => {
      if let Some(result) = try_apply_multi_derivative_of_definition(func, args)
      {
        return result;
      }
      // Nested curried call: `s[a][b][c]` arrives here as
      // `apply_curried_call(CurriedCall{s[a], [b]}, [c])`. A SubValue rule
      // spanning this many curry levels (`y[3][i_][t_] := …`, where the
      // first level's argument is a literal rather than itself a pattern)
      // only becomes matchable once every level has been applied, so check
      // for one here before falling back to preserving the bare structure —
      // otherwise `func` (itself already a CurriedCall from the previous,
      // unmatched level) never reaches a SubValue lookup at all.
      if let Some(result) = try_sub_value_curried_match(func, args) {
        return result;
      }
      // Preserve the structure rather than collapsing the head to a
      // string-named FunctionCall (which loses the AST shape that
      // pattern-matchers rely on, e.g. `s[a][b][c] /. s[x_][y_][z_] -> …`).
      Ok(Expr::CurriedCall {
        func: Box::new(func.clone()),
        args: args.to_vec(),
      })
    }
    // A compound arithmetic/relational head stays an inert curried call,
    // e.g. `(f + g)[x]`, rather than being stringified to a function name.
    // Rules and patterns are heads in the same sense: `(u -> v)[x]` has head
    // `u -> v`, so collapsing it to a symbol named "u -> v" both misprints it
    // and makes `Head[Head[…]]` report Symbol instead of Rule.
    Expr::BinaryOp { .. }
    | Expr::UnaryOp { .. }
    | Expr::Comparison { .. }
    | Expr::Rule { .. }
    | Expr::RuleDelayed { .. }
    | Expr::Pattern { .. }
    | Expr::PatternOptional { .. }
    // A string or number head is no symbol either: `"a"[1]` has head
    // `"a"` (a String), so stringifying it would make its head a symbol
    // named `"a"` that `_String[…]` and `StringLength` no longer see.
    | Expr::String(_)
    | Expr::Integer(_)
    | Expr::BigInteger(_)
    | Expr::Real(_)
    | Expr::BigFloat(..) => Ok(Expr::CurriedCall {
      func: Box::new(func.clone()),
      args: args.to_vec(),
    }),
    _ => {
      // Fallback: try to convert to string and evaluate
      let func_str = expr_to_string(func);
      if let Some(name) = func_str.strip_suffix('&') {
        // It's an anonymous function like "#^2&"
        let body = string_to_expr(name)?;
        let substituted = crate::syntax::apply_slots(func, &body, args);
        evaluate_expr_to_expr(&substituted)
      } else if args.len() == 1 {
        // Treat as a function name with single arg
        evaluate_function_call_ast(&func_str, args)
      } else {
        // Multiple args - treat as curried
        evaluate_function_call_ast(&func_str, args)
      }
    }
  }
}

/// Evaluate BezierFunction[{control_points}][t] using de Casteljau's algorithm.
/// Whether a BezierFunction is applied to one number; otherwise the call
/// stays as it is (`BezierFunction[…][t]`).
fn bezier_parameter_is_numeric(args: &[Expr]) -> bool {
  matches!(args, [Expr::Real(_) | Expr::Integer(_)])
    || matches!(args, [Expr::FunctionCall { name, .. }] if name == "Rational")
}

/// The point of the Bezier curve of the control points `points` at `args`;
/// `None` when these are no points of one dimension or no numbers.
fn evaluate_bezier_function(points: &Expr, args: &[Expr]) -> Option<Expr> {
  let number = crate::functions::math_ast::try_eval_to_f64;
  let ([t], Expr::List(points)) = (args, points) else {
    return None;
  };
  let t = number(t)?;
  // (Plain numbers are points on a line.)
  let plain = points.iter().all(|p| !matches!(p, Expr::List(_)));
  let mut work: Vec<Vec<f64>> = points
    .iter()
    .map(|point| match point {
      Expr::List(coordinates) => coordinates.iter().map(number).collect(),
      one if plain => number(one).map(|x| vec![x]),
      _ => None,
    })
    .collect::<Option<_>>()?;
  let dimension = work.first()?.len();
  if work.iter().any(|p| p.len() != dimension) {
    return None;
  }
  // De Casteljau's algorithm
  let n = work.len();
  for r in 1..n {
    for i in 0..n - r {
      for d in 0..dimension {
        work[i][d] = (1.0 - t) * work[i][d] + t * work[i + 1][d];
      }
    }
  }
  if plain {
    return work[0].first().copied().map(Expr::Real);
  }
  Some(Expr::List(work[0].iter().map(|&v| Expr::Real(v)).collect()))
}

/// Knot span index `k` with `knots[k] <= u < knots[k+1]` (clamped at the
/// right end), for `n+1` control points of degree `p`. Standard binary
/// search from The NURBS Book.
fn bspline_find_span(n: usize, p: usize, u: f64, knots: &[f64]) -> usize {
  if u >= knots[n + 1] {
    return n;
  }
  if u <= knots[p] {
    return p;
  }
  let (mut low, mut high) = (p, n + 1);
  let mut mid = usize::midpoint(low, high);
  while u < knots[mid] || u >= knots[mid + 1] {
    if u < knots[mid] {
      high = mid;
    } else {
      low = mid;
    }
    mid = usize::midpoint(low, high);
  }
  mid
}

/// Evaluate a B-spline of degree `p` with the given `knots` and `n + 1`
/// control points at parameter `u`, using de Boor's algorithm. Control points
/// are fetched on demand through `ctrl`, so only the `p + 1` points that
/// influence `u` are ever touched (large control nets stay cheap to sample).
fn de_boor(
  p: usize,
  knots: &[f64],
  n: usize,
  ctrl: &dyn Fn(usize) -> Vec<f64>,
  u: f64,
) -> Vec<f64> {
  let span = bspline_find_span(n, p, u, knots);
  let mut d: Vec<Vec<f64>> = (0..=p).map(|j| ctrl(span - p + j)).collect();
  let dim = d[0].len();
  for r in 1..=p {
    for j in (r..=p).rev() {
      let i = j + span - p;
      let denom = knots[i + 1 + p - r] - knots[i];
      let alpha = if denom.abs() < 1e-12 {
        0.0
      } else {
        (u - knots[i]) / denom
      };
      for c in 0..dim {
        d[j][c] = (1.0 - alpha) * d[j - 1][c] + alpha * d[j][c];
      }
    }
  }
  d[p].clone()
}

/// Extract a numeric coordinate vector from a control point: a list of
/// numbers, or a bare number (a scalar-valued spline).
fn bspline_point_coords(e: &Expr) -> Option<Vec<f64>> {
  match e {
    Expr::List(coords) => coords
      .iter()
      .map(crate::functions::math_ast::try_eval_to_f64)
      .collect(),
    _ => crate::functions::math_ast::try_eval_to_f64(e).map(|v| vec![v]),
  }
}

/// The structured form of the k-th derivative of a (non-rational) B-spline
/// curve: degree p - k, control points `p (P[i+1] - P[i])/(u[i+p+1] -
/// u[i+1])` taken k times, and the knot vector without its end knots.
/// Past the degree the derivative is the zero curve.
fn bspline_curve_derivative(spline: &[Expr], k: usize) -> Option<Vec<Expr>> {
  if !matches!(&spline[0], Expr::Integer(1)) {
    return None;
  }
  let Expr::List(degrees) = &spline[2] else {
    return None;
  };
  let [Expr::Integer(p)] = degrees.as_slice() else {
    return None;
  };
  let Expr::List(slot) = &spline[4] else {
    return None;
  };
  if !matches!(slot.get(1), Some(Expr::Identifier(w)) if w == "Automatic") {
    return None;
  }
  let Expr::List(net) = slot.first()? else {
    return None;
  };
  let scalar = !matches!(net.first()?, Expr::List(_));
  let mut points: Vec<Vec<f64>> = net
    .iter()
    .map(bspline_point_coords)
    .collect::<Option<_>>()?;
  let Expr::List(knot_sets) = &spline[5] else {
    return None;
  };
  let Expr::List(knots) = knot_sets.first()? else {
    return None;
  };
  let mut knots: Vec<f64> = knots
    .iter()
    .map(crate::functions::math_ast::try_eval_to_f64)
    .collect::<Option<_>>()?;
  let mut degree = *p as usize;
  for _ in 0..k {
    if degree == 0 || points.len() < 2 {
      let width = points.first().map_or(1, Vec::len);
      points = vec![vec![0.0; width]];
      knots = vec![knots[0], *knots.last()?];
      degree = 0;
      break;
    }
    points = (0..points.len() - 1)
      .map(|i| {
        let span = knots[i + degree + 1] - knots[i + 1];
        points[i + 1]
          .iter()
          .zip(&points[i])
          .map(|(b, a)| {
            if span == 0.0 {
              0.0
            } else {
              degree as f64 * (b - a) / span
            }
          })
          .collect()
      })
      .collect();
    knots = knots[1..knots.len() - 1].to_vec();
    degree -= 1;
  }
  let to_expr = |pt: &Vec<f64>| {
    if scalar {
      Expr::Real(pt[0])
    } else {
      Expr::List(pt.iter().map(|v| Expr::Real(*v)).collect::<Vec<_>>().into())
    }
  };
  let mut derived = spline.to_vec();
  derived[2] = Expr::List(vec![Expr::Integer(degree as i128)].into());
  derived[4] = Expr::List(
    vec![
      Expr::List(points.iter().map(to_expr).collect::<Vec<_>>().into()),
      Expr::Identifier("Automatic".into()),
    ]
    .into(),
  );
  derived[5] = Expr::List(
    vec![Expr::List(
      knots
        .iter()
        .map(|v| Expr::Real(*v))
        .collect::<Vec<_>>()
        .into(),
    )]
    .into(),
  );
  Some(derived)
}

/// Evaluate the structured `BSplineFunction[...]` object at the supplied
/// parameters (one per spline dimension). Curves take a single parameter and
/// surfaces take two; the control points are evaluated via (tensor-product)
/// de Boor. Non-numeric parameters leave the application unevaluated.
fn evaluate_bspline_function(func_args: &[Expr], args: &[Expr]) -> Expr {
  // When the spline can't be sampled (symbolic parameters, malformed form),
  // echo the object applied to its parameters: `BSplineFunction[...][params]`.
  let unevaluated = || Expr::CurriedCall {
    func: Box::new(unevaluated("BSplineFunction", func_args)),
    args: args.to_vec(),
  };

  let dim = match &func_args[0] {
    Expr::Integer(d) => *d as usize,
    _ => return unevaluated(),
  };
  if args.len() != dim {
    return unevaluated();
  }

  // Parameters must be numeric to sample the spline.
  let params: Option<Vec<f64>> = args
    .iter()
    .map(crate::functions::math_ast::try_eval_to_f64)
    .collect();
  let Some(params) = params else {
    return unevaluated();
  };
  // A curve that is not closed has no points outside its domain.
  if let (Expr::List(domain), Expr::List(closed)) =
    (&func_args[1], &func_args[3])
    && domain.len() == dim
    && params
      .iter()
      .zip(domain)
      .zip(closed)
      .any(|((u, range), closed)| {
        matches!(closed, Expr::Identifier(c) if c == "False")
          && matches!(range, Expr::List(ends) if ends.len() == 2
          && [(0, -1.0), (1, 1.0)].iter().any(|(k, side)| {
            crate::functions::math_ast::try_eval_to_f64(&ends[*k])
              .is_some_and(|end| (u - end) * side > 0.0)
          }))
      })
  {
    return unevaluated();
  }

  // Degrees, control net and knot vectors from the structured form.
  let degrees: Vec<usize> = match &func_args[2] {
    Expr::List(ds) => ds
      .iter()
      .filter_map(|d| match d {
        Expr::Integer(n) => Some(*n as usize),
        _ => None,
      })
      .collect(),
    _ => return unevaluated(),
  };
  let net = match &func_args[4] {
    Expr::List(slot) if !slot.is_empty() => &slot[0],
    _ => return unevaluated(),
  };
  let knot_sets: Vec<Vec<f64>> = match &func_args[5] {
    Expr::List(ks) => ks
      .iter()
      .map(|k| match k {
        Expr::List(vs) => vs
          .iter()
          .map(crate::functions::math_ast::try_eval_to_f64)
          .collect::<Option<Vec<f64>>>(),
        _ => None,
      })
      .collect::<Option<Vec<_>>>()
      .unwrap_or_default(),
    _ => return unevaluated(),
  };

  if degrees.len() != dim || knot_sets.len() != dim {
    return unevaluated();
  }
  let Expr::List(net_rows) = net else {
    return unevaluated();
  };
  if net_rows.is_empty() {
    return unevaluated();
  }

  // Control points are converted lazily; a malformed one sets `bad`.
  let bad = std::cell::Cell::new(false);
  let point = |e: &Expr| {
    bspline_point_coords(e).unwrap_or_else(|| {
      bad.set(true);
      vec![0.0]
    })
  };
  // A net of bare numbers is a scalar-valued spline.
  let scalar_valued = |e: &Expr| !matches!(e, Expr::List(_));

  let (result, scalar) = match dim {
    1 => {
      let scalar = scalar_valued(&net_rows[0]);
      let ctrl = |i: usize| point(&net_rows[i]);
      (
        de_boor(
          degrees[0],
          &knot_sets[0],
          net_rows.len() - 1,
          &ctrl,
          params[0],
        ),
        scalar,
      )
    }
    2 => {
      // Tensor-product surface: collapse the v-direction of each row that
      // influences `u`, then the u-direction across the resulting points.
      let Expr::List(first) = &net_rows[0] else {
        return unevaluated();
      };
      if first.is_empty() {
        return unevaluated();
      }
      let scalar = scalar_valued(&first[0]);
      let row_at = |i: usize| -> Vec<f64> {
        let Expr::List(row) = &net_rows[i] else {
          bad.set(true);
          return vec![0.0];
        };
        let ctrl = |j: usize| {
          row.get(j).map_or_else(
            || {
              bad.set(true);
              vec![0.0]
            },
            point,
          )
        };
        de_boor(degrees[1], &knot_sets[1], row.len() - 1, &ctrl, params[1])
      };
      (
        de_boor(
          degrees[0],
          &knot_sets[0],
          net_rows.len() - 1,
          &row_at,
          params[0],
        ),
        scalar,
      )
    }
    _ => return unevaluated(),
  };

  if bad.get() {
    return unevaluated();
  }
  if scalar {
    return Expr::Real(result[0]);
  }
  Expr::List(result.into_iter().map(Expr::Real).collect())
}

/// A matrix of machine reals applied to a point of plain integer or real
/// coordinates, in machine arithmetic: every component of the image is a
/// machine real then, and building and evaluating a symbolic dot product
/// per component is what made a loop transforming thousands of points
/// slow. `None` for anything else (exact or symbolic entries, a
/// homogeneous coordinate of zero), which the general construction handles.
fn apply_machine_transformation(
  rows: &[Expr],
  coords: &[Expr],
) -> Option<Expr> {
  let n = coords.len();
  if n == 0 || rows.len() != n + 1 {
    return None;
  }
  let mut hom = Vec::with_capacity(n + 1);
  for c in coords {
    hom.push(match c {
      Expr::Real(f) => *f,
      Expr::Integer(i) => *i as f64,
      _ => return None,
    });
  }
  hom.push(1.0);
  let mut image = Vec::with_capacity(n + 1);
  for row in rows {
    let Expr::List(cells) = row else {
      return None;
    };
    if cells.len() != n + 1 {
      return None;
    }
    let mut sum = 0.0;
    for (cell, x) in cells.iter().zip(&hom) {
      let Expr::Real(a) = cell else {
        return None;
      };
      sum += a * x;
    }
    if !sum.is_finite() {
      return None;
    }
    image.push(sum);
  }
  let h = image.pop()?;
  if h == 0.0 {
    return None;
  }
  Some(Expr::List(
    image
      .into_iter()
      .map(|v| Expr::Real(if h == 1.0 { v } else { v / h }))
      .collect::<Vec<_>>()
      .into(),
  ))
}

/// Apply TransformationFunction[matrix] to a point vector.
/// The matrix is an (n+1)x(n+1) augmented matrix for affine transformation.
/// Given point {x1, ..., xn}, computes matrix . {x1, ..., xn, 1} and returns
/// the first n components.
fn apply_transformation_function(
  matrix: &Expr,
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  if args.len() != 1 {
    let function = call1("TransformationFunction", matrix.clone());
    crate::emit_message(&crate::syntax::format_message_with_expr(
      "TransformationFunction::argx: ",
      &function,
      &format!(
        " called with {} arguments; 1 argument is expected.",
        args.len()
      ),
    ));
    return Ok(Expr::CurriedCall {
      func: Box::new(function),
      args: args.to_vec(),
    });
  }
  let point = &args[0];
  if let Expr::FunctionCall { name, args: prim } = point
    && let Some(mapped) = transform_geometric_region(matrix, name, prim)?
  {
    return Ok(mapped);
  }
  let Expr::List(coords) = point else {
    // A region of another dimension has no image.
    if let Expr::FunctionCall { .. } = point
      && let Expr::List(rows) = matrix
      && let Ok(Expr::Integer(dimension)) = crate::quietly(|| {
        crate::evaluator::evaluate_function_call_ast(
          "RegionEmbeddingDimension",
          std::slice::from_ref(point),
        )
      })
      && dimension + 1 != rows.len() as i128
    {
      crate::emit_message(&crate::syntax::format_message_slots(
        "TransformedRegion::vfunc: {} evaluated at a list of length {} should \
         give a nonempty list.",
        &[
          &call1("TransformationFunction", matrix.clone()),
          &Expr::Integer(dimension),
        ],
      ));
    }
    return Ok(Expr::CurriedCall {
      func: Box::new(call1("TransformationFunction", matrix.clone())),
      args: args.to_vec(),
    });
  };

  let Expr::List(rows) = matrix else {
    return Ok(Expr::CurriedCall {
      func: Box::new(call1("TransformationFunction", matrix.clone())),
      args: args.to_vec(),
    });
  };

  // An (n+1)×(n+1) matrix acts on length-n points, or on a list of them.
  let dim = rows.len().saturating_sub(1);
  let fits = |c: &Expr| matches!(c, Expr::List(v) if v.len() == dim);
  let is_point =
    coords.len() == dim && !coords.iter().any(|c| matches!(c, Expr::List(_)));
  if !is_point && (coords.is_empty() || !coords.iter().all(fits)) {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      "TransformationFunction::fdim: ",
      point,
      &format!(
        " is not a vector of length {dim} or a list of length {dim} vectors."
      ),
    ));
    return Ok(Expr::CurriedCall {
      func: Box::new(call1("TransformationFunction", matrix.clone())),
      args: args.to_vec(),
    });
  }

  // `point` may instead be a *list of points* (each itself a coordinate
  // list), e.g. `RotationTransform[angle, axis][{{x1,y1,z1}, {x2,y2,z2}}]`.
  // A genuine point's own coordinates are never themselves lists, so treat
  // this case as listable: apply the transform to each point separately.
  if !coords.is_empty() && coords.iter().all(|c| matches!(c, Expr::List(_))) {
    let mapped: Result<Vec<Expr>, InterpreterError> = coords
      .iter()
      .map(|pt| apply_transformation_function(matrix, std::slice::from_ref(pt)))
      .collect();
    let mapped = Expr::List(mapped?.into());
    // Numeric points are machine numbers as soon as one coordinate is.
    let entries = || match &mapped {
      Expr::List(points) => points.iter().flat_map(|p| match p {
        Expr::List(cells) => cells.to_vec(),
        other => vec![other.clone()],
      }),
      _ => unreachable!(),
    };
    if entries().any(|e| matches!(e, Expr::Real(_)))
      && entries().all(|e| crate::functions::predicate_ast::is_numeric_q(&e))
    {
      return evaluate_expr_to_expr(&call1("N", mapped));
    }
    return Ok(mapped);
  }

  if let Some(mapped) = apply_machine_transformation(rows, coords) {
    return Ok(mapped);
  }

  let n = coords.len();
  // Build homogeneous coordinate vector: {x1, ..., xn, 1}
  let mut hom = coords.clone();
  hom.push(Expr::Integer(1));

  // Multiply: take first n rows, dot with homogeneous vector
  let mut result = Vec::with_capacity(n);
  for i in 0..n {
    let Expr::List(row) = &rows[i] else {
      return Ok(Expr::CurriedCall {
        func: Box::new(call1("TransformationFunction", matrix.clone())),
        args: args.to_vec(),
      });
    };
    // Dot product of row with homogeneous vector
    let dot = plus(
      row
        .iter()
        .zip(hom.iter())
        .map(|(a, b)| times(vec![a.clone(), b.clone()]))
        .collect(),
    );
    result.push(evaluate_expr_to_expr(&dot)?);
  }

  // Homogeneous coordinate from the last row (rows[n]). For affine
  // transforms this row is {0, ..., 0, 1}, so h = 1 and the division below is
  // a no-op. For projective transforms (e.g. LinearFractionalTransform) the
  // last row is {w1, ..., wn, b}, so h = w.point + b rescales the result.
  if rows.len() > n
    && let Expr::List(last) = &rows[n]
    && last.len() == hom.len()
  {
    let h = evaluate_expr_to_expr(&plus(
      last
        .iter()
        .zip(hom.iter())
        .map(|(a, b)| times(vec![a.clone(), b.clone()]))
        .collect(),
    ))?;
    // Only rescale when the homogeneous coordinate is not the constant 1.
    if !matches!(&h, Expr::Integer(1))
      && !matches!(&h, Expr::Real(v) if *v == 1.0)
    {
      for comp in &mut result {
        *comp = evaluate_expr_to_expr(&div2(comp.clone(), h.clone()))?;
      }
    }
  }

  Ok(Expr::List(result.into()))
}

/// The uniform scale factor `s` of a numeric affine matrix whose linear
/// part is `s` times an orthogonal matrix (a rotation, reflection or
/// translation, possibly combined with a uniform scaling), so that a round
/// primitive stays round under it. `None` for a shearing, non-uniform or
/// projective transform, or a symbolic matrix.
fn similarity_scale(matrix: &Expr) -> Option<f64> {
  let Expr::List(rows) = matrix else {
    return None;
  };
  let n = rows.len().checked_sub(1).filter(|&n| n > 0)?;
  let mut m = vec![vec![0.0; n + 1]; n + 1];
  for (i, row) in rows.iter().enumerate() {
    let Expr::List(cells) = row else {
      return None;
    };
    if cells.len() != n + 1 {
      return None;
    }
    for (j, c) in cells.iter().enumerate() {
      m[i][j] = crate::functions::math_ast::try_eval_to_f64(c)?;
    }
  }
  // An affine (not projective) last row: {0, …, 0, 1}.
  let tol = 1e-9;
  if (0..n).any(|j| m[n][j].abs() > tol) || (m[n][n] - 1.0).abs() > tol {
    return None;
  }
  // Columns of the linear part must be mutually orthogonal with equal norms.
  let dot = |a: usize, b: usize| (0..n).map(|k| m[k][a] * m[k][b]).sum::<f64>();
  let s2 = dot(0, 0);
  if s2 <= tol {
    return None;
  }
  for a in 0..n {
    for b in 0..n {
      let expected = if a == b { s2 } else { 0.0 };
      if (dot(a, b) - expected).abs() > tol * s2.max(1.0) {
        return None;
      }
    }
  }
  Some(s2.sqrt())
}

/// `TransformationFunction[m][region]` for a geometric region primitive:
/// the same primitive with its points mapped through the transform, as
/// Wolfram does (e.g. `RotationTransform[θ, axis][Cylinder[{p1, p2}, r]]`
/// is the cylinder between the rotated end points). Primitives defined by
/// points only (`Point`, `Line`, `Polygon`, `Triangle`, `Simplex`,
/// `Tetrahedron`) map under any affine transform; round ones (`Sphere`,
/// `Ball`, `Disk`, `Circle`, `Cylinder`, `Cone`, `CapsuleShape`) only under
/// a similarity, which scales their radius uniformly. `Ok(None)` leaves
/// anything else applied unevaluated.
fn transform_geometric_region(
  matrix: &Expr,
  name: &str,
  prim: &[Expr],
) -> Result<Option<Expr>, InterpreterError> {
  let Expr::List(rows) = matrix else {
    return Ok(None);
  };
  let dim = rows.len().saturating_sub(1);
  let is_point = |e: &Expr| matches!(e, Expr::List(v) if v.len() == dim && !v.iter().any(|c| matches!(c, Expr::List(_))));
  let is_point_list = |e: &Expr| matches!(e, Expr::List(v) if !v.is_empty() && v.iter().all(is_point));
  let map = |e: &Expr| -> Result<Expr, InterpreterError> {
    apply_transformation_function(matrix, std::slice::from_ref(e))
  };
  let rebuild = |args: Vec<Expr>| -> Result<Option<Expr>, InterpreterError> {
    Ok(Some(evaluate_expr_to_expr(&Expr::FunctionCall {
      name: name.to_string(),
      args: args.into(),
    })?))
  };
  // The exact scale factor: the norm of the linear part's first column.
  let scale_radius = |r: &Expr, s: f64| -> Result<Expr, InterpreterError> {
    if (s - 1.0).abs() < 1e-12 {
      return Ok(r.clone());
    }
    let column: Vec<Expr> = rows[..dim]
      .iter()
      .filter_map(|row| match row {
        Expr::List(cells) => cells.first().cloned(),
        _ => None,
      })
      .map(|c| Expr::FunctionCall {
        name: "Power".to_string(),
        args: vec![c, Expr::Integer(2)].into(),
      })
      .collect();
    let norm = Expr::FunctionCall {
      name: "Sqrt".to_string(),
      args: vec![plus(column)].into(),
    };
    evaluate_expr_to_expr(&times(vec![norm, r.clone()]))
  };
  match name {
    // One line becomes a list of them.
    "Line" if prim.len() == 1 && is_point_list(&prim[0]) => {
      rebuild(vec![Expr::List(vec![map(&prim[0])?].into())])
    }
    "Point" | "Line" | "Polygon" | "Triangle" | "Simplex" | "Tetrahedron"
      if prim.len() == 1 && (is_point(&prim[0]) || is_point_list(&prim[0])) =>
    {
      rebuild(vec![map(&prim[0])?])
    }
    // A ball or disk under anything but a translation is an ellipsoid
    // `Ellipsoid[c', A.DiagonalMatrix[r^2].Transpose[A]]`, `A` the linear
    // part — except a disk under a similarity, which stays a disk of radius
    // `Sqrt[s^2 r^2]` (`2 Sqrt[r^2]`). Spheres and circles map under a
    // similarity only.
    "Sphere" | "Ball" | "Disk" | "Circle"
      if (name == "Disk" || name == "Circle") <= (dim == 2)
        && (name == "Sphere") <= (dim == 3)
        && (dim == 2 || dim == 3)
        && prim.len() <= 2 =>
    {
      let center = match prim.first() {
        Some(c) if is_point(c) => c.clone(),
        Some(_) => return Ok(None),
        None => Expr::List(vec![Expr::Integer(0); dim].into()),
      };
      let radius = prim.get(1).cloned().unwrap_or(Expr::Integer(1));
      let radii: Vec<Expr> = match &radius {
        Expr::List(rs) if rs.len() == dim && name == "Disk" => rs.to_vec(),
        Expr::List(_) => return Ok(None),
        r => vec![r.clone(); dim],
      };
      let Some(linear) = rows[..dim]
        .iter()
        .map(|row| match row {
          Expr::List(cells) if cells.len() == dim + 1 => {
            Some(cells[..dim].to_vec())
          }
          _ => None,
        })
        .collect::<Option<Vec<Vec<Expr>>>>()
      else {
        return Ok(None);
      };
      let identity = linear.iter().enumerate().all(|(i, row)| {
        row.iter().enumerate().all(
          |(j, c)| matches!(c, Expr::Integer(k) if *k == i128::from(i == j)),
        )
      });
      if identity {
        return rebuild(vec![map(&center)?, radius]);
      }
      let square = |e: Expr| Expr::FunctionCall {
        name: "Power".to_string(),
        args: vec![e, Expr::Integer(2)].into(),
      };
      if similarity_scale(matrix).is_some()
        && !matches!(radius, Expr::List(_))
        && name != "Ball"
      {
        // The squared scale is that of the first column.
        let column: Vec<Expr> =
          linear.iter().map(|row| square(row[0].clone())).collect();
        let scaled = evaluate_expr_to_expr(&Expr::FunctionCall {
          name: "Sqrt".to_string(),
          args: vec![times(vec![plus(column), square(radius.clone())])].into(),
        })?;
        return rebuild(vec![map(&center)?, scaled]);
      }
      if name != "Ball" && name != "Disk" {
        return Ok(None);
      }
      let a =
        Expr::List(linear.into_iter().map(|r| Expr::List(r.into())).collect());
      let squares = Expr::List(radii.into_iter().map(square).collect());
      let shape = evaluate_expr_to_expr(&Expr::FunctionCall {
        name: "Dot".to_string(),
        args: vec![
          a.clone(),
          Expr::FunctionCall {
            name: "DiagonalMatrix".to_string(),
            args: vec![squares].into(),
          },
          Expr::FunctionCall {
            name: "Transpose".to_string(),
            args: vec![a].into(),
          },
        ]
        .into(),
      })?;
      Ok(Some(evaluate_expr_to_expr(&Expr::FunctionCall {
        name: "Ellipsoid".to_string(),
        args: vec![map(&center)?, shape].into(),
      })?))
    }
    "Cylinder" | "Cone" | "CapsuleShape"
      if dim == 3
        && (1..=2).contains(&prim.len())
        && matches!(&prim[0], Expr::List(v) if v.len() == 2)
        && is_point_list(&prim[0]) =>
    {
      let radius = prim.get(1).cloned().unwrap_or(Expr::Integer(1));
      if matches!(radius, Expr::List(_)) {
        return Ok(None);
      }
      let Some(s) = similarity_scale(matrix) else {
        return Ok(None);
      };
      rebuild(vec![map(&prim[0])?, scale_radius(&radius, s)?])
    }
    _ => Ok(None),
  }
}

/// A `NearestFunction` applied to a target it cannot measure (a symbolic
/// point) stays applied — `Nearest[data][x]` — instead of decaying into the
/// unevaluated direct form `Nearest[data, x]`, whose first part would be the
/// data rather than the target.
fn keep_nearest_function_applied(
  result: Expr,
  name: &str,
  head_args: &[Expr],
  call_args: &[Expr],
) -> Expr {
  match &result {
    Expr::FunctionCall { name: n, .. } if n == "Nearest" => Expr::CurriedCall {
      func: Box::new(Expr::FunctionCall {
        name: name.to_string(),
        args: head_args.to_vec().into(),
      }),
      args: call_args.to_vec(),
    },
    _ => result,
  }
}

/// `NearestFunction[Hold[Nearest[data, opts…]]][x]` is
/// `Nearest[data, x, opts…]`; what that cannot do stays.
fn apply_nearest_function(
  func: &Expr,
  recorded: &[Expr],
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  let mut new_args = vec![recorded[0].clone()];
  new_args.extend(args.iter().cloned());
  new_args.extend(recorded[1..].iter().cloned());
  let stays = || Expr::CurriedCall {
    func: Box::new(func.clone()),
    args: args.to_vec(),
  };
  if let Some(message) =
    crate::evaluator::dispatch::argument_messages::argument_message(
      "NearestFunction",
      &new_args,
    )
  {
    crate::emit_message(&message);
    return Ok(stays());
  }
  let result = evaluate_function_call_ast("Nearest", &new_args)?;
  Ok(match &result {
    Expr::FunctionCall { name, .. } if name == "Nearest" => stays(),
    _ => result,
  })
}

/// True for the arguments of a `NearestFunction`-style head
/// `Nearest[data, opts…]`: the data followed only by options, so applying it
/// to a target forwards to `Nearest[data, x, opts…]`.
pub(crate) fn is_nearest_function_head(args: &[Expr]) -> bool {
  !args.is_empty()
    && args[1..].iter().all(|a| {
      matches!(a, Expr::Rule { .. } | Expr::RuleDelayed { .. })
        || matches!(a, Expr::FunctionCall { name, args }
          if (name == "Rule" || name == "RuleDelayed") && args.len() == 2)
    })
}

/// The `Nearest[spec…]` a wolframscript `NearestFunction[…]` object records
/// as its last argument, `Hold[Nearest[spec…]]`.
fn recorded_nearest(name: &str, args: &[Expr]) -> Option<Vec<Expr>> {
  if name != "NearestFunction" {
    return None;
  }
  match args.last()? {
    Expr::FunctionCall {
      name: hold,
      args: held,
    } if hold == "Hold"
      && held.len() == 1
      && matches!(&held[0], Expr::FunctionCall { name, .. } if name == "Nearest") =>
    {
      match &held[0] {
        Expr::FunctionCall { args, .. } if is_nearest_function_head(args) => {
          Some(args.to_vec())
        }
        _ => None,
      }
    }
    _ => None,
  }
}

/// The arguments a pure function binds: an `Unevaluated[x]` argument
/// passes `x` itself, unevaluated, as for any function whose definition
/// applies (`(Hold[#] &)[Unevaluated[1 + 1]]` is `Hold[1 + 1]`). Only one
/// layer comes off, so `Unevaluated[Unevaluated[x]]` binds `Unevaluated[x]`.
fn strip_unevaluated_args(args: &[Expr]) -> Vec<Expr> {
  args
    .iter()
    .map(crate::evaluator::core_eval::strip_unevaluated)
    .collect()
}
