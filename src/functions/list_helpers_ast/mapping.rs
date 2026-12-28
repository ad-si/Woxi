#[allow(unused_imports)]
use super::utilities::*;
#[allow(unused_imports)]
use super::*;

/// The elements of `{f[a], f[b], …}` once the list itself is evaluated: a
/// `Sequence[…]` result splices into the list and an `Unevaluated[x]`
/// result evaluates to `x` (`If[c, Unevaluated[Sequence[]], …]` drops an
/// element). A pure function whose body is literally `Unevaluated[…]` keeps
/// the wrapper, as wolframscript does.
pub(crate) fn splice_mapped_results(
  func: &Expr,
  results: Vec<Expr>,
) -> Result<Vec<Expr>, InterpreterError> {
  let keeps_unevaluated = matches!(func, Expr::Function { body } | Expr::NamedFunction { body, .. }
    if matches!(body.as_ref(), Expr::FunctionCall { name, args } if name == "Unevaluated" && args.len() == 1));
  let needs_work = results.iter().any(|r| {
    matches!(r, Expr::FunctionCall { name, .. }
      if name == "Sequence" || (name == "Unevaluated" && !keeps_unevaluated))
  });
  if !needs_work {
    return Ok(results);
  }
  let mut out = Vec::with_capacity(results.len());
  for r in results {
    let r = match r {
      Expr::FunctionCall { ref name, ref args }
        if name == "Unevaluated" && args.len() == 1 && !keeps_unevaluated =>
      {
        crate::evaluator::evaluate_expr_to_expr(&args[0])?
      }
      other => other,
    };
    match r {
      Expr::FunctionCall { ref name, ref args } if name == "Sequence" => {
        out.extend(args.iter().cloned());
      }
      other => out.push(other),
    }
  }
  Ok(out)
}

/// AST-based Map: apply function to each element of a list or association.
/// Map[f, {a, b, c}] -> {f[a], f[b], f[c]}
/// Map[f, <|a -> 1, b -> 2|>] -> <|a -> f[1], b -> f[2]|>
pub fn map_ast(func: &Expr, list: &Expr) -> Result<Expr, InterpreterError> {
  // A tree is an atom: there is nothing to map over. (A SparseArray keeps
  // its array behavior and is handled by the caller.)
  if crate::functions::predicate_ast::is_fully_atomic_object(list) {
    return Ok(list.clone());
  }
  // A function applied many times shares the large arrays in its body
  // once, so no call copies them (`(Extract[data, #] &) /@ positions`).
  let shared_func;
  let func = if matches!(list, Expr::List(items) if items.len() > 1)
    && matches!(func, Expr::Function { .. } | Expr::NamedFunction { .. })
  {
    let mut f = func.clone();
    crate::evaluator::share_large_lists(&mut f, 0);
    shared_func = f;
    &shared_func
  } else {
    func
  };
  match list {
    Expr::List(items) => {
      let results: Result<Vec<Expr>, _> = items
        .iter()
        .map(|item| apply_func_ast(func, item))
        .collect();
      let results: Vec<Expr> =
        results?.into_iter().filter(|e| !is_nothing(e)).collect();
      Ok(Expr::List(splice_mapped_results(func, results)?.into()))
    }
    Expr::Association(items) => {
      // Map over association applies function to values only. When the value
      // is a RuleDelayed marker (`{pattern == key, replacement}`) — denoting
      // the original entry was `key :> v` — apply func to the replacement and
      // re-wrap the marker so the `:>` form survives.
      let results: Result<Vec<(Expr, Expr)>, InterpreterError> = items
        .iter()
        .map(|(key, val)| {
          if let Expr::RuleDelayed {
            pattern,
            replacement,
          } = val
            && crate::syntax::assoc_marker_matches(key, pattern)
          {
            let new_repl = apply_func_ast(func, replacement)?;
            return Ok((
              key.clone(),
              rule_delayed_expr(*pattern.clone(), new_repl),
            ));
          }
          let new_val = apply_func_ast(func, val)?;
          Ok((key.clone(), new_val))
        })
        .collect();
      Ok(Expr::Association(results?))
    }
    // Map over a rank-1 SparseArray applies f to each element while keeping the
    // sparse structure: f is applied to every stored value and to the default
    // value (Map[f, SparseArray[..]] -> SparseArray[.., f[default], {.., {f[v1],
    // ..}}]), matching Wolfram. Without this, the generic head branch below would
    // map f over the internal representation (Automatic, dims, ...) and corrupt
    // it. Higher-rank arrays map over their (sub-array) rows, so we densify and
    // map as a list — value-correct via Normal.
    Expr::FunctionCall {
      name,
      args: sa_args,
    } if name == "SparseArray" => {
      let canonical =
        crate::functions::list_helpers_ast::sparse_array_normalize_ast(
          sa_args,
        )?;
      if let Expr::FunctionCall { name: cn, args: ca } = &canonical
        && cn == "SparseArray"
        && ca.len() == 4
        && matches!(&ca[0], Expr::Identifier(s) if s == "Automatic")
        && let Expr::List(dims) = &ca[1]
        && dims.len() == 1
        && let Expr::List(structure) = &ca[3]
        && structure.len() == 3
        && let Expr::List(values) = &structure[2]
      {
        let new_default = apply_func_ast(func, &ca[2])?;
        let new_values: Result<Vec<Expr>, _> =
          values.iter().map(|v| apply_func_ast(func, v)).collect();
        let new_structure = Expr::List(
          vec![
            structure[0].clone(),
            structure[1].clone(),
            Expr::List(new_values?.into()),
          ]
          .into(),
        );
        return Ok(call(
          "SparseArray",
          vec![ca[0].clone(), ca[1].clone(), new_default, new_structure],
        ));
      }
      // Rank >= 2 (or an unrecognized structure): densify and map as a list.
      let dense =
        crate::functions::list_helpers_ast::sparse_array_ast(sa_args)?;
      // What is no array (`SparseArray[3]`) is an expression like any other.
      if matches!(&dense, Expr::FunctionCall { name, .. }
        if name == "SparseArray")
      {
        let mapped = sa_args
          .iter()
          .map(|a| apply_func_ast(func, a))
          .collect::<Result<Vec<_>, _>>()?;
        return crate::evaluator::evaluate_function_call_ast(
          "SparseArray",
          &mapped,
        );
      }
      map_ast(func, &dense)
    }
    // Rational / Complex are atoms: Map at level 1 returns them unchanged.
    _ if crate::functions::predicate_ast::is_atomic_number(list) => {
      Ok(list.clone())
    }
    _ => {
      // For any compound expression, decompose into head + children,
      // apply func to each child, and reconstruct.
      // E.g. Map[f, Power[x, 2]] -> Power[f[x], f[2]]
      use crate::functions::expr_form::{ExprForm, decompose_expr};
      match decompose_expr(list) {
        ExprForm::Composite { head, children } => {
          // A child the head holds gets `f[child]` left unevaluated, the way
          // Map rebuilds the expression before evaluating it:
          // `Reverse /@ Hold[m]` is `Hold[Reverse[m]]`, with no message.
          let mapped: Result<Vec<Expr>, _> = children
            .iter()
            .enumerate()
            .map(|(i, child)| {
              if crate::evaluator::holds_argument_at(&head, i) {
                Ok(match func {
                  Expr::Identifier(f) => call(f, vec![child.clone()]),
                  _ => Expr::CurriedCall {
                    func: Box::new(func.clone()),
                    args: vec![child.clone()],
                  },
                })
              } else {
                apply_func_ast(func, child)
              }
            })
            .collect();
          crate::functions::expr_form::evaluate_with_head_of(
            list, &head, mapped?,
          )
        }
        ExprForm::Atom(_) => {
          // Atomic expression: Map[f, atom] returns atom unchanged
          Ok(list.clone())
        }
      }
    }
  }
}

/// Map[f, expr, levelspec] - apply f at specified levels
pub fn map_with_level_ast(
  func: &Expr,
  expr: &Expr,
  level_spec: &Expr,
) -> Result<Expr, InterpreterError> {
  map_with_level_heads_ast(func, expr, level_spec, false)
}

/// Map[f, expr, levelspec, Heads -> h] - apply f at specified levels,
/// including the heads of the subexpressions when `heads` is true (the head
/// of a part at level n sits at level n + 1).
pub fn map_with_level_heads_ast(
  func: &Expr,
  expr: &Expr,
  level_spec: &Expr,
  heads: bool,
) -> Result<Expr, InterpreterError> {
  // Check for Infinity identifier
  let is_infinity = |e: &Expr| -> bool {
    matches!(e, Expr::Identifier(s) if s == "Infinity" || s == "DirectedInfinity")
      || matches!(e, Expr::FunctionCall { name, args }
        if name == "DirectedInfinity" && args.len() == 1
        && matches!(&args[0], Expr::Integer(1)))
  };

  // Parse level spec: {n} = exactly level n, {min, max} = range, n = {1, n}
  // Infinity means all levels, negative levels count from leaves
  // Also handle Heads -> True option
  let (min_level, max_level, _heads) = match level_spec {
    Expr::Integer(n) => (1i64, *n as i64, false),
    _ if is_infinity(level_spec) => (1i64, i64::MAX, false),
    Expr::List(items) if items.len() == 1 => {
      if is_infinity(&items[0]) {
        (1i64, i64::MAX, false)
      } else if let Some(n) = expr_to_i128(&items[0]) {
        (n as i64, n as i64, false)
      } else {
        return Ok(call(
          "Map",
          vec![func.clone(), expr.clone(), level_spec.clone()],
        ));
      }
    }
    Expr::List(items) if items.len() == 2 => {
      let min = expr_to_i128(&items[0]).unwrap_or(0) as i64;
      let max = if is_infinity(&items[1]) {
        i64::MAX
      } else {
        expr_to_i128(&items[1]).unwrap_or(0) as i64
      };
      (min, max, false)
    }
    // Heads -> True option (Expr::Rule variant from -> syntax)
    Expr::Rule {
      pattern,
      replacement,
    } => {
      if matches!(pattern.as_ref(), Expr::Identifier(s) if s == "Heads")
        && matches!(replacement.as_ref(), Expr::Identifier(v) if v == "True")
      {
        return map_with_heads(func, expr);
      }
      // Heads -> False is the default level {1} without heads.
      if matches!(pattern.as_ref(), Expr::Identifier(s) if s == "Heads")
        && matches!(replacement.as_ref(), Expr::Identifier(v) if v == "False")
      {
        return map_ast(func, expr);
      }
      return Ok(call(
        "Map",
        vec![func.clone(), expr.clone(), level_spec.clone()],
      ));
    }
    // Also handle FunctionCall("Rule", ...) form
    Expr::FunctionCall { name, args } if name == "Rule" && args.len() == 2 => {
      if let Expr::Identifier(s) = &args[0]
        && s == "Heads"
        && matches!(&args[1], Expr::Identifier(v) if v == "True")
      {
        return map_with_heads(func, expr);
      }
      if matches!(&args[0], Expr::Identifier(s) if s == "Heads")
        && matches!(&args[1], Expr::Identifier(v) if v == "False")
      {
        return map_ast(func, expr);
      }
      return Ok(call(
        "Map",
        vec![func.clone(), expr.clone(), level_spec.clone()],
      ));
    }
    _ => {
      return Ok(call(
        "Map",
        vec![func.clone(), expr.clone(), level_spec.clone()],
      ));
    }
  };

  // If any level bound is negative, we need depth-aware traversal
  if min_level < 0 || max_level < 0 {
    map_at_depth_negative(func, expr, 0, min_level, max_level, heads)
  } else if heads {
    map_at_depth_heads(func, expr, 0, min_level, max_level)
  } else {
    map_at_depth(func, expr, 0, min_level, max_level)
  }
}

/// Positive-level Map that also visits heads: the head of a composite at
/// depth d is mapped as a part at depth d + 1 (position 0).
fn map_at_depth_heads(
  func: &Expr,
  expr: &Expr,
  current_depth: i64,
  min_level: i64,
  max_level: i64,
) -> Result<Expr, InterpreterError> {
  let in_range = |d: i64| d >= min_level && d <= max_level;
  // Heads and parts below the deepest mapped level are left untouched.
  let parts = if current_depth >= max_level {
    None
  } else {
    map_decompose(expr)
  };
  let result = match parts {
    None => expr.clone(),
    Some((head, children)) => {
      let mapped: Vec<Expr> = children
        .iter()
        .map(|c| {
          map_at_depth_heads(func, c, current_depth + 1, min_level, max_level)
        })
        .collect::<Result<_, _>>()?;
      if in_range(current_depth + 1) {
        let new_head = apply_func_ast(func, &head)?;
        Expr::CurriedCall {
          func: Box::new(new_head),
          args: mapped,
        }
      } else {
        rewrap(&head, mapped)
      }
    }
  };
  if in_range(current_depth) {
    apply_func_ast(func, &result)
  } else {
    Ok(result)
  }
}

/// Canonical (head, children) for Map's level traversal.
///
/// Returns `None` for atoms — including Rational/Complex (which are atomic)
/// and Associations (whose keys are not child elements, handled separately).
/// Everything else is decomposed to its FullForm so operator and special
/// forms (`x^2` = Power[x, 2], `a == b` = Equal[a, b], `a -> b` = Rule[a, b],
/// `!a` = Not[a], …) are descended into, just like Level and Depth.
///
/// The head is an expression: a compound head such as the `h[1]` of
/// `h[1][2]` must survive the round trip as that expression, not as a symbol
/// named `"h[1]"`, or the rebuilt part never evaluates again.
fn map_decompose(expr: &Expr) -> Option<(Expr, Vec<Expr>)> {
  use crate::functions::expr_form::{ExprForm, decompose_expr};
  if crate::functions::predicate_ast::is_atomic_number(expr)
    || matches!(expr, Expr::Association(_))
  {
    return None;
  }
  match expr {
    Expr::CurriedCall { func, args } => {
      return Some((func.as_ref().clone(), args.clone()));
    }
    Expr::PrefixApply { func, arg } => {
      return Some((func.as_ref().clone(), vec![arg.as_ref().clone()]));
    }
    Expr::Postfix { expr, func } => {
      return Some((func.as_ref().clone(), vec![expr.as_ref().clone()]));
    }
    _ => {}
  }
  match decompose_expr(expr) {
    ExprForm::Atom(_) => None,
    ExprForm::Composite { head, children } => {
      Some((Expr::Identifier(head), children))
    }
  }
}

/// Rebuild a mapped composite from its canonical head and new children.
fn rewrap(head: &Expr, children: Vec<Expr>) -> Expr {
  let Expr::Identifier(head) = head else {
    return Expr::CurriedCall {
      func: Box::new(head.clone()),
      args: children,
    };
  };
  let head = head.as_str();
  // Relational heads must be rebuilt as `Expr::Comparison` so they render
  // infix (`f[a] == f[b]`), not as `Equal[f[a], f[b]]`.
  let cmp_op = match head {
    "Equal" => Some(ComparisonOp::Equal),
    "Unequal" => Some(ComparisonOp::NotEqual),
    "Less" => Some(ComparisonOp::Less),
    "LessEqual" => Some(ComparisonOp::LessEqual),
    "Greater" => Some(ComparisonOp::Greater),
    "GreaterEqual" => Some(ComparisonOp::GreaterEqual),
    "SameQ" => Some(ComparisonOp::SameQ),
    "UnsameQ" => Some(ComparisonOp::UnsameQ),
    _ => None,
  };
  if let Some(op) = cmp_op
    && children.len() >= 2
  {
    let operators = vec![op; children.len() - 1];
    return Expr::Comparison {
      operands: children,
      operators,
    };
  }
  if head == "List" {
    Expr::List(children.into())
  } else if let ("Slot" | "SlotSequence", [Expr::Integer(n)]) =
    (head, children.as_slice())
    && *n >= 1
  {
    if head == "Slot" {
      Expr::Slot(*n as usize)
    } else {
      Expr::SlotSequence(*n as usize)
    }
  } else if head == "Function"
    && let [body] = children.as_slice()
  {
    Expr::Function {
      body: Box::new(body.clone()),
    }
  } else {
    call(head, children)
  }
}

/// Whether a composite with this head keeps its parts unevaluated
/// (`Function`, `Hold`, …): a Map below it builds `f[part]` without
/// evaluating it, as Wolfram does.
fn holds_parts(head: &Expr) -> bool {
  use crate::evaluator::{Attributes as A, get_builtin_attributes};
  let Expr::Identifier(head) = head else {
    return false;
  };
  get_builtin_attributes(head).contains(A::HoldAll | A::HoldAllComplete)
}

/// `f[x]`, unevaluated.
fn held_application(func: &Expr, x: Expr) -> Expr {
  match func {
    Expr::Identifier(name) => call(name, vec![x]),
    other => Expr::CurriedCall {
      func: Box::new(other.clone()),
      args: vec![x],
    },
  }
}

/// `map_at_depth` inside a held expression: the same traversal, with every
/// application left unevaluated.
fn map_at_depth_held(
  func: &Expr,
  expr: &Expr,
  current_depth: i64,
  min_level: i64,
  max_level: i64,
) -> Expr {
  let result = match map_decompose(expr) {
    None => expr.clone(),
    Some((head, children)) => rewrap(
      &head,
      children
        .iter()
        .map(|c| {
          map_at_depth_held(func, c, current_depth + 1, min_level, max_level)
        })
        .collect(),
    ),
  };
  if current_depth >= min_level && current_depth <= max_level {
    held_application(func, result)
  } else {
    result
  }
}

/// Compute the Wolfram-style depth of an expression.
/// Atoms have depth 1, compound expressions have depth 1 + max child depth.
fn expr_depth(expr: &Expr) -> i64 {
  match map_decompose(expr) {
    None => 1,
    Some((_, children)) => {
      1 + children.iter().map(expr_depth).max().unwrap_or(0)
    }
  }
}

/// Map with negative level support. Negative levels count from leaves:
/// level -1 = atoms, level -2 = expressions whose max child depth is 1, etc.
/// The negative level of a node is -depth(node).
fn map_at_depth_negative(
  func: &Expr,
  expr: &Expr,
  current_depth: i64,
  min_level: i64,
  max_level: i64,
  heads: bool,
) -> Result<Expr, InterpreterError> {
  let neg_level = -(expr_depth(expr));
  let selected = |depth: i64, neg_level: i64| {
    let at = |bound: i64| if bound >= 0 { depth } else { neg_level };
    at(min_level) >= min_level && at(max_level) <= max_level
  };

  // Atoms (incl. Rational/Complex) and Associations are not descended into;
  // operator/special forms are decomposed to their canonical FullForm.
  let result = if let Some((head, kids)) = map_decompose(expr) {
    let mapped: Result<Vec<Expr>, _> = kids
      .iter()
      .map(|item| {
        map_at_depth_negative(
          func,
          item,
          current_depth + 1,
          min_level,
          max_level,
          heads,
        )
      })
      .collect();
    // A head is a part of the next level.
    if heads && selected(current_depth + 1, -expr_depth(&head)) {
      Expr::CurriedCall {
        func: Box::new(apply_func_ast(func, &head)?),
        args: mapped?,
      }
    } else {
      rewrap(&head, mapped?)
    }
  } else {
    expr.clone()
  };

  // Check if this node should have f applied.
  // Each node has both a positive level (current_depth from root) and
  // a negative level (neg_level = -depth, counting from leaves).
  // A node matches if its level falls within [min_level, max_level]
  // using the appropriate sign convention for each bound.
  if selected(current_depth, neg_level) {
    apply_func_ast(func, &result)
  } else {
    Ok(result)
  }
}

/// Recursively map at specified levels (bottom-up)
fn map_at_depth(
  func: &Expr,
  expr: &Expr,
  current_depth: i64,
  min_level: i64,
  max_level: i64,
) -> Result<Expr, InterpreterError> {
  // Recurse into composite expression children. `Rule`/`RuleDelayed` need
  // their own arms so a `Map[f, _, {2}]` can reach the pattern/replacement
  // pair (level 2 of `Q[a->1, b->2]` is `a, 1, b, 2`, not just `a->1, b->2`).
  let recurse = |child: &Expr| -> Result<Expr, InterpreterError> {
    map_at_depth(func, child, current_depth + 1, min_level, max_level)
  };
  let result = match expr {
    // Rational / Complex are atoms: do not descend into their parts.
    _ if crate::functions::predicate_ast::is_atomic_number(expr) => {
      expr.clone()
    }
    // No part below the deepest mapped level can change, so the subtree is
    // kept as is instead of being rebuilt node by node. Descending would
    // walk the whole payload of large parts, e.g. the data arrays of every
    // `InterpolatingFunction` in `Map[#[t] &, {{if1, if2}, …}, {2}]`.
    _ if current_depth >= max_level => expr.clone(),
    // A held expression keeps what Map builds inside it unevaluated.
    _ if let Some((head, children)) = map_decompose(expr)
      && holds_parts(&head) =>
    {
      rewrap(
        &head,
        children
          .iter()
          .map(|c| {
            map_at_depth_held(func, c, current_depth + 1, min_level, max_level)
          })
          .collect(),
      )
    }
    Expr::List(items) => {
      let mapped: Result<Vec<Expr>, _> = items.iter().map(recurse).collect();
      Expr::List(splice_mapped_results(func, mapped?)?.into())
    }
    Expr::FunctionCall { name, args } => {
      let mapped: Result<Vec<Expr>, _> = args.iter().map(recurse).collect();
      Expr::FunctionCall {
        name: name.clone(),
        args: mapped?.into(),
      }
    }
    Expr::Rule {
      pattern,
      replacement,
    } => rule_expr(recurse(pattern)?, recurse(replacement)?),
    Expr::RuleDelayed {
      pattern,
      replacement,
    } => rule_delayed_expr(recurse(pattern)?, recurse(replacement)?),
    Expr::Association(items) => {
      // Recurse through values; the key is not a child element of the
      // Association (matches Wolfram's level numbering where `<|a->1|>`
      // has only `1` at level 1, not `a`). When the value is a
      // RuleDelayed marker, descend into the replacement and re-wrap.
      let mapped: Result<Vec<(Expr, Expr)>, InterpreterError> = items
        .iter()
        .map(|(k, v)| {
          if let Expr::RuleDelayed {
            pattern,
            replacement,
          } = v
            && crate::syntax::assoc_marker_matches(k, pattern)
          {
            let new_repl = recurse(replacement)?;
            return Ok((
              k.clone(),
              rule_delayed_expr(*pattern.clone(), new_repl),
            ));
          }
          Ok((k.clone(), recurse(v)?))
        })
        .collect();
      Expr::Association(mapped?)
    }
    // Operator and special forms (Power/Sqrt, Comparison, Not, …) are
    // decomposed to their FullForm so Map descends into them.
    _ => match map_decompose(expr) {
      None => expr.clone(),
      Some((head, children)) => {
        let mapped: Result<Vec<Expr>, _> =
          children.iter().map(recurse).collect();
        rewrap(&head, mapped?)
      }
    },
  };

  // Apply f at this depth if in range
  if current_depth >= min_level && current_depth <= max_level {
    apply_func_ast(func, &result)
  } else {
    Ok(result)
  }
}

/// Map[f, expr, Heads -> True]: apply f to head and all level-1 elements
fn map_with_heads(func: &Expr, expr: &Expr) -> Result<Expr, InterpreterError> {
  match expr {
    Expr::List(items) => {
      let mapped: Result<Vec<Expr>, _> = items
        .iter()
        .map(|item| apply_func_ast(func, item))
        .collect();
      // Apply f to the head (List)
      let new_head = apply_func_ast(func, &id_expr("List"))?;
      Ok(Expr::CurriedCall {
        func: Box::new(new_head),
        args: mapped?,
      })
    }
    Expr::FunctionCall { name, args } => {
      let mapped: Result<Vec<Expr>, _> =
        args.iter().map(|item| apply_func_ast(func, item)).collect();
      // Apply f to the head
      let new_head = apply_func_ast(func, &Expr::Identifier(name.clone()))?;
      Ok(Expr::CurriedCall {
        func: Box::new(new_head),
        args: mapped?,
      })
    }
    _ => apply_func_ast(func, expr),
  }
}

/// MapAt[f, expr, spec] — apply f at the given positions. Supports
/// integer positions (0 wraps the head: f[List][a, b, c]), nested paths,
/// lists of paths, All, and Span; invalid positions emit MapAt::partw
/// (always the full path with braces and the original expression) and
/// non-position specs emit MapAt::psl, both staying unevaluated.
/// Extract the target key from a MapAt position specification for an
/// association: `Key[k]`, a bare key (`String`/`Identifier`), or a
/// single-element wrapper `{Key[k]}` / `{k}`. Integer positions return `None`
/// (they are handled positionally).
fn extract_assoc_key(spec: &Expr) -> Option<&Expr> {
  match spec {
    Expr::FunctionCall { name, args } if name == "Key" && args.len() == 1 => {
      Some(&args[0])
    }
    Expr::String(_) | Expr::Identifier(_) => Some(spec),
    Expr::List(items) if items.len() == 1 => extract_assoc_key(&items[0]),
    _ => None,
  }
}

pub fn map_at_ast(
  func: &Expr,
  list: &Expr,
  pos_spec: &Expr,
) -> Result<Expr, InterpreterError> {
  map_at_ast_named("MapAt", func, list, pos_spec)
}

/// Like [`map_at_ast`], but `caller` names the symbol used in emitted
/// diagnostics (`caller::partw` / `caller::psl`). Delegates such as
/// `ReplaceAt`, which are implemented as `MapAt[Replace[#, rules] &, …]`,
/// pass their own name so messages read `ReplaceAt::partw` rather than
/// `MapAt::partw`.
pub fn map_at_ast_named(
  caller: &str,
  func: &Expr,
  list: &Expr,
  pos_spec: &Expr,
) -> Result<Expr, InterpreterError> {
  // A rendered graphic is mapped through its symbolic form
  // (`Graphics3D[{…}, opts]`, as Part reads it) and drawn again.
  if matches!(list, Expr::Graphics { .. })
    && let Some(symbolic) =
      crate::evaluator::part_extraction::graphics_symbolic_form(list)
  {
    return map_at_ast_named(caller, func, &symbolic, pos_spec);
  }
  let result = map_at_rebuilt(caller, func, list, pos_spec)?;
  // The rebuilt expression is handed back evaluated, so a head that has an
  // operator form (Equal, Plus, …) prints the way wolframscript reports it:
  // MapAt[f, a == b, 1] is `f[a] == b`, not `Equal[f[a], b]`. An unevaluated
  // MapAt result would re-enter this function, so it is passed through.
  if matches!(&result, Expr::FunctionCall { name, .. }
    if name == caller || name == "MapAt")
  {
    return Ok(result);
  }
  crate::evaluator::evaluate_expr_to_expr(&result)
}

/// The two ends of the range `m ;; n (;; s)` among `len` parts as 1-based
/// positions with the step, or as the `Err` positions it cannot take. A
/// range that ends right before it starts is empty but valid.
fn span_positions(
  span: &[Expr],
  len: i128,
) -> Option<Result<(i128, i128, i128), (i128, i128)>> {
  let step = match span.get(2) {
    Some(s) => expr_to_i128(s)?,
    None => 1,
  };
  if step == 0 {
    return None;
  }
  let end = |e: &Expr, last: i128| match e {
    Expr::Identifier(s) if s == "All" => Some(last),
    other => expr_to_i128(other),
  };
  let (first, last) = if step > 0 { (1, len) } else { (len, 1) };
  let (from, to) = (end(&span[0], first)?, end(&span[1], last)?);
  let at = |i: i128| if i < 0 { len + i + 1 } else { i };
  let (m, n) = (at(from), at(to));
  let inside = |i: i128| (1..=len).contains(&i);
  let valid = if n == m - step.signum() {
    inside(m) || inside(n) || len == 0
  } else {
    inside(m) && inside(n) && (n - m).signum() * step.signum() >= 0
  };
  Some(if valid {
    Ok((m, n, step))
  } else {
    Err((from, to))
  })
}

/// Reports a range of positions that a specification cannot take.
fn emit_cannot_take(from: i128, to: i128, expr: &Expr) {
  crate::emit_message(&crate::syntax::format_message_with_expr(
    &format!("MapAt::take: Cannot take positions {from} through {to} in "),
    expr,
    ".",
  ));
}

fn map_at_rebuilt(
  caller: &str,
  func: &Expr,
  list: &Expr,
  pos_spec: &Expr,
) -> Result<Expr, InterpreterError> {
  let unevaluated =
    || call("MapAt", vec![func.clone(), list.clone(), pos_spec.clone()]);
  // The reported part is the specification as written, so an `All` or a Span
  // is echoed rather than one of the positions it expanded to.
  let partw_parts = |parts: &[String]| {
    // (ReplaceAt names the whole call.)
    if caller == "ReplaceAt" {
      let rules = match func {
        Expr::Function { body } => match body.as_ref() {
          Expr::FunctionCall { args, .. } if args.len() == 2 => &args[1],
          _ => func,
        },
        _ => func,
      };
      crate::emit_message(&crate::syntax::format_message_slots(
        "ReplaceAt::partw: Part {} of {} does not exist.",
        &[
          pos_spec,
          &call(
            "ReplaceAt",
            vec![list.clone(), rules.clone(), pos_spec.clone()],
          ),
        ],
      ));
      return;
    }
    crate::emit_message(&crate::syntax::format_message_with_expr(
      &format!("{caller}::partw: Part {{{}}} of ", parts.join(", ")),
      list,
      " does not exist.",
    ));
  };
  let partw = |path: &[i128]| {
    partw_parts(
      &path
        .iter()
        .map(std::string::ToString::to_string)
        .collect::<Vec<_>>(),
    );
  };
  let psl = || {
    crate::emit_message(&crate::syntax::format_message_pieces(&[
      crate::syntax::MessagePiece::Text(format!(
        "{caller}::psl: Position specification "
      )),
      crate::syntax::MessagePiece::Expr(pos_spec),
      crate::syntax::MessagePiece::Text(" in ".to_string()),
      crate::syntax::MessagePiece::Expr(&unevaluated()),
      crate::syntax::MessagePiece::Text(
        " is not a machine-sized integer or a list of machine-sized integers."
          .to_string(),
      ),
    ]));
  };

  // A range between ends that are no integers is reported before anything
  // is looked up.
  let as_span = |e: &Expr| match e {
    Expr::FunctionCall { name, args } if name == "Span" => Some(args.clone()),
    _ => None,
  };
  let spans: Vec<&Expr> = match pos_spec {
    Expr::List(items) => items.iter().collect(),
    other => vec![other],
  };
  if let Some(bad) = spans.into_iter().find(|s| {
    as_span(s).is_some_and(|ends| {
      ends.iter().any(|e| {
        !matches!(e, Expr::Integer(_))
          && !matches!(e, Expr::Identifier(s) if s == "All")
      })
    })
  }) {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      "MapAt::span: ",
      bad,
      " is not a valid Span specification. A Span specification should be 1, \
       2 or 3 machine-sized integers separated by ;;. (Any of the integers \
       can be omitted or replaced with All.)",
    ));
    return Ok(unevaluated());
  }

  // An atom has no parts.
  if let Expr::List(steps) = pos_spec
    && let Some(first) = steps.first()
    && matches!(
      list,
      Expr::Integer(_)
        | Expr::BigInteger(_)
        | Expr::Real(_)
        | Expr::Identifier(_)
        | Expr::Constant(_)
    )
  {
    let path = if matches!(first, Expr::List(_)) {
      first
    } else {
      pos_spec
    };
    if !matches!(path, Expr::List(p) if p.is_empty()) {
      crate::emit_message(&crate::syntax::format_message_slots(
        &format!("{caller}::partw: Part {{}} of {{}} does not exist."),
        &[path, list],
      ));
      return Ok(unevaluated());
    }
  }

  // Paths and numbers do not go together: the first part that does not
  // exist is named, or else the whole specification.
  if let Expr::List(paths) = pos_spec
    && !matches!(list, Expr::Association(_))
    && paths.iter().any(|p| matches!(p, Expr::List(_)))
    && paths.iter().any(|p| matches!(p, Expr::Integer(_)))
    && paths
      .iter()
      .all(|p| matches!(p, Expr::List(_) | Expr::Integer(_)))
  {
    let missing = |path: &Expr| {
      let Expr::List(steps) = path else {
        return false;
      };
      let mut at = list.clone();
      for step in steps {
        let children = match &at {
          Expr::List(items) => items.to_vec(),
          Expr::FunctionCall { args, .. } => args.to_vec(),
          _ => return true,
        };
        let Expr::Integer(k) = step else {
          return false;
        };
        let n = children.len() as i128;
        let k = if *k < 0 { n + 1 + k } else { *k };
        if k == 0 {
          return false;
        }
        if k < 0 || k > n {
          return true;
        }
        at = children[(k - 1) as usize].clone();
      }
      false
    };
    let absent = if matches!(paths[0], Expr::Integer(_)) {
      Some(pos_spec)
    } else {
      paths.iter().find(|p| missing(p))
    };
    crate::emit_message(&if let Some(part) = absent {
      crate::syntax::format_message_slots(
        &format!("{caller}::partw: Part {{}} of {{}} does not exist."),
        &[part, list],
      )
    } else {
      let sorted = crate::evaluator::evaluate_function_call_ast(
        "Sort",
        std::slice::from_ref(pos_spec),
      )?;
      crate::syntax::format_message_slots(
        &format!(
          "{caller}::psl: Position specification {{}} in {{}} is not a \
           machine-sized integer or a list of machine-sized integers."
        ),
        &[&sorted, &unevaluated()],
      )
    });
    return Ok(unevaluated());
  }

  // A path with a step that is no part specification, or that names a key
  // where there is no association.
  let unusable = |path: &[Expr]| {
    let odd = path.iter().find(|e| {
      expr_to_i128(e).is_none()
        && !matches!(e, Expr::String(_))
        && !matches!(e, Expr::Identifier(s) if s == "All")
        && !matches!(e, Expr::FunctionCall { name, .. }
          if name == "Key" || name == "Span")
    });
    match odd {
      Some(step) => {
        crate::emit_message(&crate::syntax::format_message_with_expr(
          &format!("{caller}::pkspec1: The expression "),
          step,
          " cannot be used as a part specification.",
        ));
      }
      None => partw_parts(
        &path
          .iter()
          .map(|e| {
            crate::syntax::format_expr(e, crate::syntax::ExprForm::Output)
          })
          .collect::<Vec<_>>(),
      ),
    }
  };

  // An integer beyond machine size is no part specification (within a
  // path it is a part that does not exist).
  let oversized = match pos_spec {
    Expr::Integer(n) => i64::try_from(*n).is_err(),
    Expr::BigInteger(_) => true,
    _ => false,
  };
  if oversized {
    let big = pos_spec;
    crate::emit_message(&crate::syntax::format_message_with_expr(
      &format!("{caller}::pkspec1: The expression "),
      big,
      " cannot be used as a part specification.",
    ));
    return Ok(unevaluated());
  }

  // Association: integer-position MapAt transforms the value at that position.
  if let Expr::Association(pairs) = list
    && let Some(n) = expr_to_i128(pos_spec)
  {
    let len = pairs.len() as i128;
    if n == 0 || n == -len - 1 {
      return Ok(Expr::CurriedCall {
        func: Box::new(apply_func_ast(func, &id_expr("Association"))?),
        args: pairs.iter().map(|(_, v)| v.clone()).collect(),
      });
    }
    let idx = if n < 0 { len + n } else { n - 1 };
    if !(0..len).contains(&idx) {
      partw(&[n]);
      return Ok(unevaluated());
    }
    let idx = idx as usize;
    let mut new_pairs = pairs.clone();
    let new_value = apply_func_ast(func, &new_pairs[idx].1)?;
    new_pairs[idx].1 = new_value;
    return Ok(Expr::Association(new_pairs));
  }

  // Association: key-based MapAt transforms the value stored at that key.
  // Accepts `Key[k]`, a bare key, and single-element wrappers `{Key[k]}` /
  // `{k}`.
  // `All` and Span select positions rather than name a key, so a spec like
  // `{All}` must not be read as a lookup of the key `All`.
  let selects_positions = |e: &Expr| {
    matches!(e, Expr::Identifier(s) if s == "All")
      || matches!(e, Expr::FunctionCall { name, .. } if name == "Span")
  };
  if let Expr::Association(pairs) = list
    && let Some(key) = extract_assoc_key(pos_spec)
    && !selects_positions(key)
  {
    let key_str = expr_to_string(key);
    if let Some(idx) =
      pairs.iter().position(|(k, _)| expr_to_string(k) == key_str)
    {
      let mut new_pairs = pairs.clone();
      new_pairs[idx].1 = apply_func_ast(func, &new_pairs[idx].1)?;
      return Ok(Expr::Association(new_pairs));
    }
    // Key not present: emit partw and leave unevaluated. A symbol is no
    // key specification to begin with.
    if matches!(pos_spec, Expr::Identifier(_)) {
      psl();
      return Ok(unevaluated());
    }
    let shown = match pos_spec {
      Expr::List(_) => pos_spec.clone(),
      other => Expr::List(vec![other.clone()].into()),
    };
    crate::emit_message(&crate::syntax::format_message_pieces(&[
      crate::syntax::MessagePiece::Text(format!("{caller}::partw: Part ")),
      crate::syntax::MessagePiece::Expr(&shown),
      crate::syntax::MessagePiece::Text(" of ".to_string()),
      crate::syntax::MessagePiece::Expr(list),
      crate::syntax::MessagePiece::Text(" does not exist.".to_string()),
    ]));
    return Ok(unevaluated());
  }

  // Parts a path descends into. An association contributes its values, so a
  // positional path addresses them in order, like Part does.
  fn path_parts(expr: &Expr) -> Option<Vec<Expr>> {
    match expr {
      Expr::Association(pairs) => {
        Some(pairs.iter().map(|(_, v)| v.clone()).collect())
      }
      // A compound head leaves its own arguments addressable, and a rule has
      // its two sides: MapAt[f, g[x][y], {1}] is g[x][f[y]].
      Expr::CurriedCall { args, .. } => Some(args.clone()),
      Expr::Rule {
        pattern,
        replacement,
      }
      | Expr::RuleDelayed {
        pattern,
        replacement,
      } => Some(vec![(**pattern).clone(), (**replacement).clone()]),
      _ => super::element_access::parts_and_head(expr).map(|(items, _)| items),
    }
  }

  /// The head of an expression as an expression, so that a compound head
  /// (`g[x]` in `g[x][y]`) can be transformed like any other part.
  fn head_expr(expr: &Expr) -> Expr {
    match expr {
      Expr::CurriedCall { func, .. } => (**func).clone(),
      Expr::Rule { .. } => id_expr("Rule"),
      Expr::RuleDelayed { .. } => id_expr("RuleDelayed"),
      other => Expr::Identifier(
        super::element_access::parts_and_head(other)
          .and_then(|(_, h)| h)
          .unwrap_or_else(|| "List".to_string()),
      ),
    }
  }

  // Put transformed parts back, keeping the head (or the association's keys).
  fn rebuild(expr: &Expr, parts: Vec<Expr>) -> Expr {
    match expr {
      Expr::Association(pairs) => Expr::Association(
        pairs
          .iter()
          .zip(parts)
          .map(|((k, _), v)| (k.clone(), v))
          .collect(),
      ),
      Expr::CurriedCall { func, .. } => Expr::CurriedCall {
        func: func.clone(),
        args: parts,
      },
      Expr::Rule { .. } | Expr::RuleDelayed { .. } if parts.len() == 2 => {
        let mut parts = parts;
        let replacement = Box::new(parts.pop().unwrap());
        let pattern = Box::new(parts.pop().unwrap());
        if matches!(expr, Expr::Rule { .. }) {
          Expr::Rule {
            pattern,
            replacement,
          }
        } else {
          Expr::RuleDelayed {
            pattern,
            replacement,
          }
        }
      }
      _ => match super::element_access::parts_and_head(expr) {
        Some((_, Some(h))) => Expr::FunctionCall {
          name: h,
          args: parts.into(),
        },
        _ => Expr::List(parts.into()),
      },
    }
  }

  // The index standing for a range already reported as impossible.
  const CANNOT_TAKE: i128 = i128::MIN;

  // The 1-based indices one level of a position specification selects.
  // `None` means the entry is not a usable position (→ ::psl).
  fn level_indices(expr: &Expr, entry: &Expr) -> Option<Vec<i128>> {
    let len = || path_parts(expr).map(|p| p.len() as i128);
    match entry {
      Expr::Identifier(s) if s == "All" => Some((1..=len()?).collect()),
      Expr::FunctionCall { name, args }
        if name == "Span" && (args.len() == 2 || args.len() == 3) =>
      {
        match span_positions(args, len()?)? {
          Ok((from, to, step)) => Some(
            std::iter::successors(Some(from), |i| Some(i + step))
              .take_while(|i| (to - i) * step.signum() >= 0)
              .collect(),
          ),
          Err((from, to)) => {
            emit_cannot_take(from, to, expr);
            Some(vec![CANNOT_TAKE])
          }
        }
      }
      // On an association a level may also name a key.
      _ if matches!(expr, Expr::Association(_)) => {
        let Expr::Association(pairs) = expr else {
          unreachable!()
        };
        if let Some(n) = expr_to_i128(entry) {
          return Some(vec![n]);
        }
        let key = extract_assoc_key(entry)?;
        let key_str = expr_to_string(key);
        pairs
          .iter()
          .position(|(k, _)| expr_to_string(k) == key_str)
          .map(|i| vec![i as i128 + 1])
      }
      other => expr_to_i128(other).map(|n| vec![n]),
    }
  }

  // Expand a position specification whose levels may be `All`, a `Span` or an
  // association key into the concrete integer paths it denotes. A level that
  // runs past the end still yields its path, so the caller reports ::partw.
  fn expand_spec(
    expr: &Expr,
    spec: &[Expr],
    prefix: &mut Vec<i128>,
    out: &mut Vec<Vec<i128>>,
  ) -> Option<()> {
    if spec.is_empty() {
      out.push(prefix.clone());
      return Some(());
    }
    // An integer level of a list reaches its part without copying the
    // siblings, which would make expanding many positions quadratic.
    if let Expr::List(items) = expr
      && let Some(i) = expr_to_i128(&spec[0])
      && i != 0
    {
      let len = items.len() as i128;
      let idx = if i > 0 { i - 1 } else { len + i };
      prefix.push(i);
      match usize::try_from(idx).ok().and_then(|u| items.get(u)) {
        Some(c) => expand_spec(c, &spec[1..], prefix, out)?,
        None => out.push(prefix.clone()),
      }
      prefix.pop();
      return Some(());
    }
    let parts = path_parts(expr);
    for i in level_indices(expr, &spec[0])? {
      prefix.push(i);
      // Index 0 addresses the head, which a longer specification then
      // descends into: {0, 1} of g[x][y] reaches the x inside g[x].
      let child: Option<Expr> = if i == 0 {
        Some(head_expr(expr))
      } else {
        parts.as_ref().and_then(|items| {
          let idx = if i > 0 {
            i - 1
          } else {
            items.len() as i128 + i
          };
          usize::try_from(idx)
            .ok()
            .and_then(|u| items.get(u))
            .cloned()
        })
      };
      match &child {
        Some(c) => expand_spec(c, &spec[1..], prefix, out)?,
        None => out.push(prefix.clone()),
      }
      prefix.pop();
    }
    Some(())
  }

  // The slot a level index addresses among `len` parts: 0 is the head, `i`
  // the i-th part. One before the first part from the end is the head too
  // (`MapAt[f, {a}, -2]` is `f[List][a]`). `None` runs past an end.
  fn part_slot(n: i128, len: usize) -> Option<usize> {
    let len = len as i128;
    let slot = if n < 0 { len + n + 1 } else { n };
    (0..=len).contains(&slot).then_some(slot as usize)
  }

  type SlotGroups<'a> =
    std::collections::BTreeMap<usize, Vec<(usize, &'a [i128])>>;

  // Sort paths (each with the index it was listed under) by the slot of
  // `len` parts their first level addresses. The first listed path that
  // addresses none is returned as an error.
  fn group_by_slot<'a>(
    paths: &[(usize, &'a [i128])],
    len: Option<usize>,
  ) -> Result<SlotGroups<'a>, usize> {
    let mut groups = SlotGroups::new();
    for &(listed, path) in paths {
      let Some((&first, rest)) = path.split_first() else {
        continue;
      };
      match len.and_then(|len| part_slot(first, len)) {
        Some(slot) => groups.entry(slot).or_default().push((listed, rest)),
        None => return Err(listed),
      }
    }
    Ok(groups)
  }

  // The first listed path that addresses no part of `expr`. Nothing is
  // applied when there is one.
  fn first_missing(expr: &Expr, paths: &[(usize, &[i128])]) -> Option<usize> {
    if paths.iter().all(|(_, path)| path.is_empty()) {
      return None;
    }
    let parts = path_parts(expr);
    let groups = match group_by_slot(paths, parts.as_ref().map(Vec::len)) {
      Ok(groups) => groups,
      Err(listed) => return Some(listed),
    };
    let parts = parts.unwrap_or_default();
    groups
      .iter()
      .filter_map(|(&slot, sub)| match slot {
        0 => first_missing(&head_expr(expr), sub),
        _ => first_missing(&parts[slot - 1], sub),
      })
      .min()
  }

  // Apply f at every path in a single walk, in the order wolframscript
  // does whatever order the paths are listed in: the head, the parts from
  // left to right, and the expression itself last. A position listed n
  // times is transformed n times. The paths have to address parts.
  fn apply_at(
    func: &Expr,
    expr: &Expr,
    paths: &[(usize, &[i128])],
  ) -> Result<Expr, InterpreterError> {
    let own = paths.iter().filter(|(_, path)| path.is_empty()).count();
    let mut result = expr.clone();
    if own < paths.len()
      && let Some(mut parts) = path_parts(expr)
      && let Ok(groups) = group_by_slot(paths, Some(parts.len()))
    {
      let mut head = None;
      for (slot, sub) in &groups {
        if *slot == 0 {
          head = Some(apply_at(func, &head_expr(expr), sub)?);
        } else {
          parts[slot - 1] = apply_at(func, &parts[slot - 1], sub)?;
        }
      }
      result = match head {
        Some(head) => Expr::CurriedCall {
          func: Box::new(head),
          args: parts,
        },
        None => rebuild(expr, parts),
      };
    }
    for _ in 0..own {
      result = apply_func_ast(func, &result)?;
    }
    Ok(result)
  }

  // Apply f at every expanded path. Each path carries the specification it
  // came from, which is handed back when it addresses no part.
  fn apply_paths(
    func: &Expr,
    expr: &Expr,
    paths: &[(Vec<i128>, Vec<String>)],
  ) -> Result<Result<Expr, Vec<String>>, InterpreterError> {
    let listed: Vec<(usize, &[i128])> = paths
      .iter()
      .enumerate()
      .map(|(i, (path, _))| (i, path.as_slice()))
      .collect();
    if let Some(missing) = first_missing(expr, &listed) {
      return Ok(Err(paths[missing].1.clone()));
    }
    apply_at(func, expr, &listed).map(Ok)
  }

  // How a position specification is written, for diagnostics.
  fn spec_display(spec: &[Expr]) -> Vec<String> {
    spec
      .iter()
      .map(|e| crate::syntax::format_expr(e, crate::syntax::ExprForm::Output))
      .collect()
  }

  // Associations take part in the positional forms too, with a level index
  // addressing their values in order.
  let items: Vec<Expr> = if let Some(p) = path_parts(list) {
    p
  } else {
    // Atomic subject: partw with the spec (when it is positional)
    match pos_spec {
      Expr::Integer(n) => partw(&[*n]),
      Expr::List(parts) => {
        if let Some(path) = parts
          .iter()
          .map(expr_to_i128)
          .collect::<Option<Vec<i128>>>()
        {
          partw(&path);
        } else {
          psl();
        }
      }
      _ => psl(),
    }
    return Ok(unevaluated());
  };
  let items = items.as_slice();
  let len = items.len() as i128;
  let wrap = |v: Vec<Expr>| rebuild(list, v);

  match pos_spec {
    // All: map every top-level element
    Expr::Identifier(s) if s == "All" => {
      let mut new_items = Vec::with_capacity(items.len());
      for item in items {
        new_items.push(apply_func_ast(func, item)?);
      }
      Ok(wrap(new_items))
    }
    Expr::Integer(_) | Expr::BigInteger(_) => {
      let n = expr_to_i128(pos_spec).unwrap();
      let path = [n];
      let listed = [(0, path.as_slice())];
      if first_missing(list, &listed).is_some() {
        partw(&path);
        return Ok(unevaluated());
      }
      apply_at(func, list, &listed)
    }
    // An empty position list selects nothing, so the expression is unchanged.
    Expr::List(pos_list) if pos_list.is_empty() => Ok(list.clone()),
    Expr::List(pos_list) => {
      let all_lists = pos_list.iter().all(|p| matches!(p, Expr::List(_)));
      if all_lists {
        // Several position specifications, each expanded on its own.
        let mut paths: Vec<(Vec<i128>, Vec<String>)> = Vec::new();
        for p in pos_list {
          let Expr::List(inner) = p else { unreachable!() };
          let mut expanded = Vec::new();
          if expand_spec(list, inner, &mut Vec::new(), &mut expanded).is_none()
          {
            unusable(inner);
            return Ok(unevaluated());
          }
          if expanded.iter().any(|p| p.contains(&CANNOT_TAKE)) {
            return Ok(unevaluated());
          }
          let shown = spec_display(inner);
          paths.extend(expanded.into_iter().map(|p| (p, shown.clone())));
        }
        match apply_paths(func, list, &paths)? {
          Ok(v) => Ok(v),
          Err(spec) => {
            partw_parts(&spec);
            Ok(unevaluated())
          }
        }
      } else if let Some(paths) = {
        let mut expanded = Vec::new();
        expand_spec(list, pos_list, &mut Vec::new(), &mut expanded).map(|()| {
          let shown = spec_display(pos_list);
          expanded
            .into_iter()
            .map(|p| (p, shown.clone()))
            .collect::<Vec<_>>()
        })
      } {
        if paths.iter().any(|(p, _)| p.contains(&CANNOT_TAKE)) {
          return Ok(unevaluated());
        }
        match apply_paths(func, list, &paths)? {
          Ok(v) => Ok(v),
          Err(spec) => {
            partw_parts(&spec);
            Ok(unevaluated())
          }
        }
      } else {
        unusable(pos_list);
        Ok(unevaluated())
      }
    }
    // Span[start, end] or Span[start, end, step]
    Expr::FunctionCall {
      name,
      args: span_args,
    } if name == "Span" && (span_args.len() == 2 || span_args.len() == 3) => {
      let (from, to, step) = match span_positions(span_args, len) {
        Some(Ok(range)) => range,
        Some(Err((from, to))) => {
          emit_cannot_take(from, to, list);
          return Ok(unevaluated());
        }
        None => {
          psl();
          return Ok(unevaluated());
        }
      };
      let mut new_items = items.to_vec();
      let mut i = from;
      while (to - i) * step.signum() >= 0 {
        let at = (i - 1) as usize;
        new_items[at] = apply_func_ast(func, &items[at])?;
        i += step;
      }
      Ok(wrap(new_items))
    }
    _ => {
      psl();
      Ok(unevaluated())
    }
  }
}

/// AST-based MapIndexed: apply function with index to each element.
/// MapIndexed[f, {a, b, c}] -> {f[a, {1}], f[b, {2}], f[c, {3}]}
pub fn map_indexed_ast(
  func: &Expr,
  list: &Expr,
) -> Result<Expr, InterpreterError> {
  // The infinities are DirectedInfinity calls.
  if let Some(children) = crate::functions::expr_form::infinity_children(list) {
    return map_indexed_ast(func, &directed_infinity(children));
  }
  // A Rational, Complex or other atomic object has no parts to thread over.
  if crate::functions::predicate_ast::is_atomic_number(list)
    || crate::functions::predicate_ast::is_fully_atomic_object(list)
  {
    return Ok(list.clone());
  }
  // MapIndexed threads over any non-atomic head, keeping it: List gives a
  // List, and a general head[...] gives head[f[e1, {1}], f[e2, {2}], ...].
  let (head, items): (Option<&String>, &[Expr]) = match list {
    Expr::List(items) => (None, items),
    Expr::FunctionCall { name, args } => (Some(name), args),
    // On an association, f is applied to each value with the index {Key[key]},
    // keeping the keys: <|k -> f[v, {Key[k]}], ...|>.
    Expr::Association(pairs) => {
      let new_pairs: Result<Vec<(Expr, Expr)>, _> = pairs
        .iter()
        .map(|(k, v)| {
          let index = Expr::List(vec![call1("Key", k.clone())].into());
          apply_func_to_two_args(func, v, &index).map(|r| (k.clone(), r))
        })
        .collect();
      return Ok(Expr::Association(new_pairs?));
    }
    // An atom has no parts to thread over, so it maps to itself.
    Expr::Identifier(_)
    | Expr::Integer(_)
    | Expr::BigInteger(_)
    | Expr::Real(_)
    | Expr::BigFloat(_, _)
    | Expr::String(_) => return Ok(list.clone()),
    // Any other compound expression (a rule, a pattern, …) is taken apart
    // into its head and parts like Map does: `MapIndexed[f, a -> b]` is
    // `f[a, {1}] -> f[b, {2}]`.
    _ => {
      use crate::functions::expr_form::{ExprForm, decompose_expr};
      let ExprForm::Composite { head, children } = decompose_expr(list) else {
        return Ok(list.clone());
      };
      let mapped: Result<Vec<Expr>, _> = children
        .iter()
        .enumerate()
        .map(|(i, child)| {
          let index = Expr::List(vec![Expr::Integer((i + 1) as i128)].into());
          apply_func_to_two_args(func, child, &index)
        })
        .collect();
      return crate::functions::expr_form::evaluate_with_head_of(
        list, &head, mapped?,
      );
    }
  };

  let results: Result<Vec<Expr>, _> = items
    .iter()
    .enumerate()
    .map(|(i, item)| {
      let index = Expr::List(vec![Expr::Integer((i + 1) as i128)].into());
      apply_func_to_two_args(func, item, &index)
    })
    .collect();
  match head {
    // `Nothing` is auto-removed only from Lists, not general heads.
    None => {
      let results: Vec<Expr> =
        results?.into_iter().filter(|e| !is_nothing(e)).collect();
      Ok(Expr::List(splice_mapped_results(func, results)?.into()))
    }
    Some(h) => Ok(Expr::FunctionCall {
      name: h.clone(),
      args: results?.into(),
    }),
  }
}

/// A Rational or Complex number, or another atomic object stored as a call.
fn is_atom_for_mapping(expr: &Expr) -> bool {
  crate::functions::predicate_ast::is_atomic_number(expr)
    || crate::functions::predicate_ast::is_fully_atomic_object(expr)
}

/// `DirectedInfinity[children…]`, the call an infinity stands for.
fn directed_infinity(children: Vec<Expr>) -> Expr {
  Expr::FunctionCall {
    name: "DirectedInfinity".to_string(),
    args: children.into(),
  }
}

/// Detect a Heads -> True option, either as Expr::Rule or Expr::FunctionCall.
fn is_heads_true_option(e: &Expr) -> bool {
  match e {
    Expr::Rule {
      pattern,
      replacement,
    } => {
      matches!(pattern.as_ref(), Expr::Identifier(s) if s == "Heads")
        && matches!(replacement.as_ref(), Expr::Identifier(v) if v == "True")
    }
    Expr::FunctionCall { name, args } if name == "Rule" && args.len() == 2 => {
      matches!(&args[0], Expr::Identifier(s) if s == "Heads")
        && matches!(&args[1], Expr::Identifier(v) if v == "True")
    }
    _ => false,
  }
}

/// MapIndexed with level spec: MapIndexed[f, expr, levelspec]
/// Applies f to elements at the specified level, passing {position indices} as second arg.
/// Also accepts a bare 'Heads -> True' as the 3rd argument, in which case the
/// default level {1} is used but the head is included with index 0 appended.
/// As a 4th argument, 'Heads -> True' combines with the levelspec.
pub fn map_indexed_with_level_ast(
  func: &Expr,
  expr: &Expr,
  level_spec: &Expr,
) -> Result<Expr, InterpreterError> {
  // 'Heads -> True' as the 3rd arg ⇒ default level {1}, with heads.
  if is_heads_true_option(level_spec) {
    return map_indexed_at_depth_heads(func, expr, 0, 1, 1, &[]);
  }
  let Some((min_level, max_level)) = parse_map_indexed_levels(level_spec)
  else {
    return Ok(call(
      "MapIndexed",
      vec![func.clone(), expr.clone(), level_spec.clone()],
    ));
  };
  map_indexed_at_depth(func, expr, 0, min_level, max_level, &[])
}

/// Parse a MapIndexed level specification: `n` = `{1, n}`, `{n}` = exactly
/// level `n`, `{min, max}`. A bound is either a level counted from the root
/// or, when negative, a depth counted from the leaves; Infinity is only
/// ever an upper bound.
fn parse_map_indexed_levels(level_spec: &Expr) -> Option<(i64, i64)> {
  let bound = |e: &Expr| -> Option<i64> {
    match e {
      Expr::Identifier(s) | Expr::Constant(s) if s == "Infinity" => {
        Some(i64::MAX)
      }
      Expr::FunctionCall { name, args }
        if name == "DirectedInfinity"
          && args.len() == 1
          && matches!(&args[0], Expr::Integer(n) if *n == 1) =>
      {
        Some(i64::MAX)
      }
      other => expr_to_i128(other).map(|n| n as i64),
    }
  };
  match level_spec {
    Expr::List(items) if items.len() == 1 => {
      let n = bound(&items[0])?;
      Some((n, n))
    }
    Expr::List(items) if items.len() == 2 => {
      Some((bound(&items[0])?, bound(&items[1])?))
    }
    Expr::List(_) => None,
    other => Some((1, bound(other)?)),
  }
}

/// The depth of an expression in the sense of `Depth`: 1 for an atom, and
/// one more than its deepest part otherwise. A negative level `-k` names
/// the parts whose own depth is `k`, so this is what those bounds are
/// compared against.
fn expression_depth(expr: &Expr) -> i64 {
  match expr {
    Expr::List(items) => {
      1 + items.iter().map(expression_depth).max().unwrap_or(0)
    }
    Expr::FunctionCall { args, .. } => {
      1 + args.iter().map(expression_depth).max().unwrap_or(0)
    }
    Expr::CurriedCall { args, .. } => {
      1 + args.iter().map(expression_depth).max().unwrap_or(0)
    }
    _ => 1,
  }
}

/// Whether a part sitting `level` steps below the root, with its own
/// depth `depth`, falls inside the level specification. A non-negative
/// bound constrains the level from the root; a negative bound `-k`
/// constrains the part's own depth, `-k` as a lower bound meaning
/// `depth <= k` and as an upper bound `depth >= k`.
fn level_in_range(
  level: i64,
  depth: i64,
  min_level: i64,
  max_level: i64,
) -> bool {
  let above_min = if min_level < 0 {
    depth <= -min_level
  } else {
    level >= min_level
  };
  let below_max = if max_level < 0 {
    depth >= -max_level
  } else {
    level <= max_level
  };
  above_min && below_max
}

/// Detect the special `{-1}` levelspec (atomic leaves). Negative levels in
/// general count "depth from leaves", but `{-1}` is by far the common
/// case in the mathics doctest suite, so we special-case it without a
/// full depth-from-leaves traversal.
fn is_neg_one_levelspec(level_spec: &Expr) -> bool {
  match level_spec {
    Expr::List(items) if items.len() == 1 => {
      matches!(&items[0], Expr::Integer(n) if *n == -1)
    }
    _ => false,
  }
}

/// Apply `func` to every atomic leaf, threading the position index list.
/// When `with_heads` is true the head of every compound node is also
/// visited, with `0` appended to its position — matching `Heads -> True`.
fn map_indexed_atoms(
  func: &Expr,
  expr: &Expr,
  position: &[i128],
  with_heads: bool,
) -> Result<Expr, InterpreterError> {
  let (children, head_name_opt): (Option<&[Expr]>, Option<String>) = match expr
  {
    Expr::List(items) => (Some(items.as_slice()), Some("List".to_string())),
    Expr::FunctionCall { name, args } => {
      (Some(args.as_slice()), Some(name.clone()))
    }
    _ => (None, None),
  };
  if let (Some(items), Some(head_name)) = (children, head_name_opt) {
    let mut mapped: Vec<Expr> = Vec::with_capacity(items.len());
    for (i, item) in items.iter().enumerate() {
      let mut child_pos = position.to_vec();
      child_pos.push((i + 1) as i128);
      mapped.push(map_indexed_atoms(func, item, &child_pos, with_heads)?);
    }
    if !with_heads {
      return Ok(if head_name == "List" {
        Expr::List(mapped.into())
      } else {
        Expr::FunctionCall {
          name: head_name,
          args: mapped.into(),
        }
      });
    }
    // Heads-True: rewrite the head as `func[head, append(position, 0)]`.
    let mut head_pos = position.to_vec();
    head_pos.push(0);
    let head_index =
      Expr::List(head_pos.iter().map(|&i| Expr::Integer(i)).collect());
    let head_expr = apply_func_to_two_args(
      func,
      &Expr::Identifier(head_name.clone()),
      &head_index,
    )?;
    // If the rewritten head reduced to a bare Identifier, splice it as
    // the function head; otherwise wrap as `head_expr[mapped...]` so
    // the head expression is still visible in the result.
    return Ok(match &head_expr {
      Expr::Identifier(n) if n == "List" => Expr::List(mapped.into()),
      Expr::Identifier(n) => Expr::FunctionCall {
        name: n.clone(),
        args: mapped.into(),
      },
      _ => Expr::CurriedCall {
        func: Box::new(head_expr),
        args: mapped,
      },
    });
  }
  // Atomic leaf — apply `func` with the position index list.
  let index = Expr::List(position.iter().map(|&i| Expr::Integer(i)).collect());
  apply_func_to_two_args(func, expr, &index)
}

/// MapIndexed[f, expr, levelspec, Heads -> True | False].
pub fn map_indexed_with_level_heads_ast(
  func: &Expr,
  expr: &Expr,
  level_spec: &Expr,
  heads_opt: &Expr,
) -> Result<Expr, InterpreterError> {
  let uneval = || {
    Ok(call(
      "MapIndexed",
      vec![
        func.clone(),
        expr.clone(),
        level_spec.clone(),
        heads_opt.clone(),
      ],
    ))
  };
  if !is_heads_true_option(heads_opt) {
    if is_heads_false_option(heads_opt) {
      return map_indexed_with_level_ast(func, expr, level_spec);
    }
    return uneval();
  }
  // `{-1}` selects every atomic leaf; with `Heads -> True` each compound
  // node's head is also rewritten with `0` appended to its position.
  if is_neg_one_levelspec(level_spec) {
    return map_indexed_atoms(func, expr, &[], true);
  }
  let Some((min_level, max_level)) = parse_map_indexed_levels(level_spec)
  else {
    return uneval();
  };
  map_indexed_at_depth_heads(func, expr, 0, min_level, max_level, &[])
}

fn is_heads_false_option(e: &Expr) -> bool {
  match e {
    Expr::Rule {
      pattern,
      replacement,
    } => {
      matches!(pattern.as_ref(), Expr::Identifier(s) if s == "Heads")
        && matches!(replacement.as_ref(), Expr::Identifier(v) if v == "False")
    }
    _ => false,
  }
}

/// Recursively apply MapIndexed at specified depth levels, tracking position indices.
fn map_indexed_at_depth(
  func: &Expr,
  expr: &Expr,
  current_depth: i64,
  min_level: i64,
  max_level: i64,
  position: &[i128],
) -> Result<Expr, InterpreterError> {
  // The infinities are DirectedInfinity calls.
  if let Some(children) = crate::functions::expr_form::infinity_children(expr) {
    return map_indexed_at_depth(
      func,
      &directed_infinity(children),
      current_depth,
      min_level,
      max_level,
      position,
    );
  }
  let children = match expr {
    Expr::List(items) => Some((items.as_slice(), true)),
    // A Rational or Complex number and the other atomic objects are atoms.
    _ if is_atom_for_mapping(expr) => None,
    Expr::FunctionCall { name: _, args } => Some((args.as_slice(), false)),
    _ => None,
  };

  if let Some((items, is_list)) = children {
    // Recurse into children
    let mapped: Result<Vec<Expr>, _> = items
      .iter()
      .enumerate()
      .map(|(i, item)| {
        let mut child_pos = position.to_vec();
        child_pos.push((i + 1) as i128);
        map_indexed_at_depth(
          func,
          item,
          current_depth + 1,
          min_level,
          max_level,
          &child_pos,
        )
      })
      .collect();
    let mapped = mapped?;
    let result = if is_list {
      Expr::List(splice_mapped_results(func, mapped)?.into())
    } else if let Expr::FunctionCall { name, .. } = expr {
      Expr::FunctionCall {
        name: name.clone(),
        args: mapped.into(),
      }
    } else {
      unreachable!()
    };
    // Apply at this level if within range
    if level_in_range(
      current_depth,
      expression_depth(expr),
      min_level,
      max_level,
    ) {
      let index =
        Expr::List(position.iter().map(|&i| Expr::Integer(i)).collect());
      apply_func_to_two_args(func, &result, &index)
    } else {
      Ok(result)
    }
  } else {
    // Atom — apply if at the right level
    if level_in_range(current_depth, 1, min_level, max_level) {
      let index =
        Expr::List(position.iter().map(|&i| Expr::Integer(i)).collect());
      apply_func_to_two_args(func, expr, &index)
    } else {
      Ok(expr.clone())
    }
  }
}

/// MapIndexed variant that also applies f to heads, with index position 0 appended.
/// Each compound node first has its head rewritten as f[head, {position..., 0}]
/// (if within the level range), then its children are recursed with their own
/// position suffixes. The resulting head is the transformed head expression itself
/// (Mathematica style: f[List, {0}] becomes the head of the outer list).
fn map_indexed_at_depth_heads(
  func: &Expr,
  expr: &Expr,
  current_depth: i64,
  min_level: i64,
  max_level: i64,
  position: &[i128],
) -> Result<Expr, InterpreterError> {
  let index_of = |pos: &[i128]| -> Expr {
    Expr::List(pos.iter().map(|&i| Expr::Integer(i)).collect())
  };
  // Split a compound node into its head (an expression in its own right,
  // compound for curried calls like `p[x][a, b]`) and its arguments.
  let (head, items): (Expr, &[Expr]) = match expr {
    Expr::List(items) => (Expr::Identifier("List".to_string()), items),
    Expr::FunctionCall { name, args } if !is_atom_for_mapping(expr) => {
      (Expr::Identifier(name.clone()), args)
    }
    Expr::CurriedCall { func: h, args } => ((**h).clone(), args),
    _ => {
      // Atom: apply f if the current level is in range.
      if level_in_range(current_depth, 1, min_level, max_level) {
        return apply_func_to_two_args(func, expr, &index_of(position));
      }
      return Ok(expr.clone());
    }
  };

  // The head sits at position {..., 0}, one level below the node, and is
  // itself mapped over (recursively, when it is compound).
  let mut head_pos = position.to_vec();
  head_pos.push(0);
  let head_expr = map_indexed_at_depth_heads(
    func,
    &head,
    current_depth + 1,
    min_level,
    max_level,
    &head_pos,
  )?;

  // Recurse into the arguments (bottom-up).
  let mut mapped: Vec<Expr> = Vec::with_capacity(items.len());
  for (i, item) in items.iter().enumerate() {
    let mut child_pos = position.to_vec();
    child_pos.push((i + 1) as i128);
    mapped.push(map_indexed_at_depth_heads(
      func,
      item,
      current_depth + 1,
      min_level,
      max_level,
      &child_pos,
    )?);
  }

  let inner_expr = match &head_expr {
    Expr::Identifier(n) if n == "List" => Expr::List(mapped.into()),
    Expr::Identifier(n) => Expr::FunctionCall {
      name: n.clone(),
      args: mapped.into(),
    },
    _ => Expr::CurriedCall {
      func: Box::new(head_expr),
      args: mapped,
    },
  };

  if level_in_range(current_depth, expression_depth(expr), min_level, max_level)
  {
    apply_func_to_two_args(func, &inner_expr, &index_of(position))
  } else {
    Ok(inner_expr)
  }
}

/// AST-based MapThread: apply function to corresponding elements.
/// MapThread[f, {{a, b}, {c, d}}] -> {f[a, c], f[b, d]}
pub fn map_thread_ast(
  func: &Expr,
  lists: &Expr,
  level: Option<usize>,
) -> Result<Expr, InterpreterError> {
  // The original call, for the messages below and as the unevaluated result.
  let original = || {
    let mut args = vec![func.clone(), lists.clone()];
    if let Some(n) = level {
      args.push(Expr::Integer(n as i128));
    }
    call("MapThread", args)
  };
  let show =
    |e: &Expr| crate::syntax::format_expr(e, crate::syntax::ExprForm::Output);

  let Expr::List(outer_items) = lists else {
    crate::emit_message(&format!(
      "MapThread::list: List expected at position 2 in {}.",
      show(&original())
    ));
    return Ok(original());
  };

  // Level 0: no threading — apply the function directly to the top-level
  // elements, i.e. MapThread[f, {a1, …, ak}, 0] = f[a1, …, ak]. The elements
  // need not be lists in this case.
  if level == Some(0) {
    return apply_func_to_n_args(func, outer_items);
  }

  if outer_items.is_empty() {
    return Ok(Expr::List(vec![].into()));
  }

  // Get each sublist. An element that is not a list has no dimension to
  // thread over, which wolframscript reports rather than treating as an
  // error.
  let required = level.unwrap_or(1);
  // Every object needs as many list levels as are threaded over; the first
  // one short of them is reported with how many it has.
  let list_depth = |e: &Expr| -> usize {
    let mut depth = 0;
    let mut cur = e;
    while depth < required
      && let Expr::List(items) = cur
    {
      depth += 1;
      match items.first() {
        Some(first) => cur = first,
        // An empty list says nothing about deeper levels; the length
        // comparison below decides it.
        None => return required,
      }
    }
    depth
  };
  for (i, item) in outer_items.iter().enumerate() {
    let depth = list_depth(item);
    if depth < required {
      crate::emit_message(&crate::syntax::format_message_pieces(&[
        crate::syntax::MessagePiece::Text(
          "MapThread::mptd: Object ".to_string(),
        ),
        crate::syntax::MessagePiece::Expr(item),
        crate::syntax::MessagePiece::Text(format!(
          " at position {{2, {}}} in ",
          i + 1
        )),
        crate::syntax::MessagePiece::Expr(&original()),
        crate::syntax::MessagePiece::Text(format!(
          " has only {depth} of required {required} dimensions."
        )),
      ]));
      return Ok(original());
    }
  }
  let mut sublists: Vec<Vec<Expr>> = Vec::new();
  for item in outer_items {
    if let Expr::List(items) = item {
      sublists.push(items.to_vec());
    } else {
      return Ok(original());
    }
  }
  // Check all sublists have the same length
  let len = sublists[0].len();
  for sublist in &sublists {
    if sublist.len() != len {
      return Err(InterpreterError::EvaluationError(
        "MapThread: all lists must have the same length".into(),
      ));
    }
  }

  let depth = level.unwrap_or(1);

  if depth <= 1 {
    // Apply function to corresponding elements
    let mut results = Vec::new();
    for i in 0..len {
      let args: Vec<Expr> = sublists.iter().map(|sl| sl[i].clone()).collect();
      let result = apply_func_to_n_args(func, &args)?;
      if !is_nothing(&result) {
        results.push(result);
      }
    }
    Ok(Expr::List(results.into()))
  } else {
    // Recurse: thread at this level, then recurse into sublists
    let mut results = Vec::new();
    for i in 0..len {
      let inner_lists: Vec<Expr> =
        sublists.iter().map(|sl| sl[i].clone()).collect();
      let inner_arg = Expr::List(inner_lists.into());
      let result = map_thread_ast(func, &inner_arg, Some(depth - 1))?;
      results.push(result);
    }
    Ok(Expr::List(results.into()))
  }
}

/// AST-based Thread: thread a function over lists.
/// Thread[f[{a, b}, {c, d}]] -> {f[a, c], f[b, d]}
pub fn thread_ast(
  expr: &Expr,
  thread_head: Option<&str>,
) -> Result<Expr, InterpreterError> {
  thread_ast_positions(expr, thread_head, None)
}

/// Thread over the parts of `expr`. When `positions` is `Some`, only the
/// arguments at those 1-based positions are threaded over; every other
/// argument is held constant (the three-argument `Thread[expr, h, n]` form).
pub fn thread_ast_positions(
  expr: &Expr,
  thread_head: Option<&str>,
  positions: Option<&[usize]>,
) -> Result<Expr, InterpreterError> {
  match expr {
    // The threaded expression's head can itself be List:
    // Thread[{{a, b}, {c, d}}] -> {{a, c}, {b, d}} (a transpose), with
    // non-list elements repeated: Thread[{{a, b}, x}] -> {{a, x}, {b, x}}.
    Expr::List(elements) => {
      let mut list_indices: Vec<usize> = Vec::new();
      let mut list_len: Option<usize> = None;

      for (i, el) in elements.iter().enumerate() {
        if let Some(pos) = positions
          && !pos.contains(&(i + 1))
        {
          continue;
        }
        let matching_len: Option<usize> = match thread_head {
          None => match el {
            Expr::List(items) => Some(items.len()),
            _ => None,
          },
          Some(head) => match el {
            Expr::FunctionCall {
              name: el_name,
              args: el_args,
            } if el_name == head => Some(el_args.len()),
            Expr::List(items) if head == "List" => Some(items.len()),
            _ => None,
          },
        };
        if let Some(n) = matching_len {
          if let Some(len) = list_len {
            if n != len {
              return Err(InterpreterError::EvaluationError(
                "Thread: all lists must have the same length".into(),
              ));
            }
          } else {
            list_len = Some(n);
          }
          list_indices.push(i);
        }
      }

      let Some(len) = list_len else {
        return Ok(expr.clone());
      };

      let mut results = Vec::with_capacity(len);
      for j in 0..len {
        let new_elements: Vec<Expr> = elements
          .iter()
          .enumerate()
          .map(|(i, el)| {
            if list_indices.contains(&i) {
              match el {
                Expr::List(items) => items[j].clone(),
                Expr::FunctionCall { args: el_args, .. } => el_args[j].clone(),
                _ => el.clone(),
              }
            } else {
              el.clone()
            }
          })
          .collect();
        results.push(Expr::List(new_elements.into()));
      }

      // Wrap the result in the thread head (List by default).
      match thread_head {
        None => Ok(Expr::List(results.into())),
        Some("List") => Ok(Expr::List(results.into())),
        Some(head) => {
          crate::evaluator::evaluate_function_call_ast(head, &results)
        }
      }
    }
    Expr::FunctionCall { name, args } => {
      // Find which args contain the target head (List by default, or specified head)
      let mut list_indices: Vec<usize> = Vec::new();
      let mut list_len: Option<usize> = None;

      for (i, arg) in args.iter().enumerate() {
        // With an explicit position set, only thread over those positions.
        if let Some(pos) = positions
          && !pos.contains(&(i + 1))
        {
          continue;
        }
        let matching_items: Option<&crate::ExprList> = match thread_head {
          None => {
            // Default: thread over List
            if let Expr::List(items) = arg {
              Some(items)
            } else {
              None
            }
          }
          Some(head) => {
            // Thread over specified head
            if let Expr::FunctionCall {
              name: arg_name,
              args: arg_args,
            } = arg
            {
              if arg_name == head {
                Some(arg_args)
              } else {
                None
              }
            } else if head == "List" {
              if let Expr::List(items) = arg {
                Some(items)
              } else {
                None
              }
            } else {
              None
            }
          }
        };

        if let Some(items) = matching_items {
          if let Some(len) = list_len {
            if items.len() != len {
              return Err(InterpreterError::EvaluationError(
                "Thread: all lists must have the same length".into(),
              ));
            }
          } else {
            list_len = Some(items.len());
          }
          list_indices.push(i);
        }
      }

      if list_indices.is_empty() {
        return Ok(expr.clone());
      }

      let len = list_len.unwrap();
      let mut results = Vec::new();

      for j in 0..len {
        let new_args: Vec<Expr> = args
          .iter()
          .enumerate()
          .map(|(i, arg)| {
            if list_indices.contains(&i) {
              match thread_head {
                None => {
                  if let Expr::List(items) = arg {
                    items[j].clone()
                  } else {
                    arg.clone()
                  }
                }
                Some(_) => {
                  if let Expr::FunctionCall { args: arg_args, .. } = arg {
                    arg_args[j].clone()
                  } else if let Expr::List(items) = arg {
                    items[j].clone()
                  } else {
                    arg.clone()
                  }
                }
              }
            } else {
              arg.clone()
            }
          })
          .collect();
        let result =
          crate::evaluator::evaluate_function_call_ast(name, &new_args)?;
        results.push(result);
      }

      // Wrap result in the thread head
      match thread_head {
        None => Ok(Expr::List(results.into())),
        Some(head) => {
          if head == "List" {
            Ok(Expr::List(results.into()))
          } else {
            crate::evaluator::evaluate_function_call_ast(head, &results)
          }
        }
      }
    }
    Expr::Comparison {
      operands,
      operators,
    } => {
      // Thread over list operands in a comparison, e.g. Thread[{a,b} >= 0] -> {a>=0, b>=0}
      let mut list_index: Option<usize> = None;
      let mut list_len: Option<usize> = None;
      for (i, op) in operands.iter().enumerate() {
        if let Expr::List(items) = op {
          match list_len {
            None => {
              list_len = Some(items.len());
              list_index = Some(i);
            }
            Some(len) if len != items.len() => {
              return Err(InterpreterError::EvaluationError(
                "Thread: all lists must have the same length".into(),
              ));
            }
            _ => {}
          }
        }
      }
      match (list_index, list_len) {
        (Some(_), Some(len)) => {
          let results: Vec<Expr> = (0..len)
            .map(|j| {
              let new_operands: Vec<Expr> = operands
                .iter()
                .map(|op| {
                  if let Expr::List(items) = op {
                    items[j].clone()
                  } else {
                    op.clone()
                  }
                })
                .collect();
              let new_cmp = Expr::Comparison {
                operands: new_operands,
                operators: operators.clone(),
              };
              crate::evaluator::evaluate_expr_to_expr(&new_cmp)
            })
            .collect::<Result<_, _>>()?;
          Ok(Expr::List(results.into()))
        }
        _ => Ok(expr.clone()),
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
      // Thread[{a,b} -> {c,d}] -> {a -> c, b -> d}
      let is_delayed = matches!(expr, Expr::RuleDelayed { .. });
      let lhs_items = match pattern.as_ref() {
        Expr::List(items) => Some(items),
        _ => None,
      };
      let rhs_items = match replacement.as_ref() {
        Expr::List(items) => Some(items),
        _ => None,
      };
      match (lhs_items, rhs_items) {
        (Some(lhs), Some(rhs)) => {
          if lhs.len() != rhs.len() {
            return Err(InterpreterError::EvaluationError(
              "Thread: all lists must have the same length".into(),
            ));
          }
          let results: Vec<Expr> = lhs
            .iter()
            .zip(rhs.iter())
            .map(|(l, r)| {
              if is_delayed {
                rule_delayed_expr(l.clone(), r.clone())
              } else {
                rule_expr(l.clone(), r.clone())
              }
            })
            .collect();
          Ok(Expr::List(results.into()))
        }
        (Some(lhs), None) => {
          // Thread[{a,b} -> c] -> {a -> c, b -> c}
          let results: Vec<Expr> = lhs
            .iter()
            .map(|l| {
              if is_delayed {
                rule_delayed_expr(l.clone(), *replacement.clone())
              } else {
                rule_expr(l.clone(), *replacement.clone())
              }
            })
            .collect();
          Ok(Expr::List(results.into()))
        }
        (None, Some(rhs)) => {
          // Thread[a -> {c,d}] -> {a -> c, a -> d}
          let results: Vec<Expr> = rhs
            .iter()
            .map(|r| {
              if is_delayed {
                Expr::RuleDelayed {
                  pattern: pattern.clone(),
                  replacement: Box::new(r.clone()),
                }
              } else {
                Expr::Rule {
                  pattern: pattern.clone(),
                  replacement: Box::new(r.clone()),
                }
              }
            })
            .collect();
          Ok(Expr::List(results.into()))
        }
        (None, None) => Ok(expr.clone()),
      }
    }
    _ => Ok(expr.clone()),
  }
}

/// If `head` is (or evaluates to) a List or a compound FunctionCall head
/// like `Plus[f, g]`, return its Wolfram head name and its elements/args —
/// the `(h, {f1, f2, ...})` pair `Through` distributes over.
fn resolve_through_head(head: &Expr) -> Option<(String, Vec<Expr>)> {
  match head {
    Expr::FunctionCall { name, args } => Some((name.clone(), args.to_vec())),
    Expr::List(items) => Some(("List".to_string(), items.to_vec())),
    // `Rule`/`RuleDelayed` have dedicated AST nodes rather than being
    // `FunctionCall`s, but are ordinary two-argument heads for `Through`.
    Expr::Rule {
      pattern,
      replacement,
    } => Some((
      "Rule".to_string(),
      vec![pattern.as_ref().clone(), replacement.as_ref().clone()],
    )),
    Expr::RuleDelayed {
      pattern,
      replacement,
    } => Some((
      "RuleDelayed".to_string(),
      vec![pattern.as_ref().clone(), replacement.as_ref().clone()],
    )),
    _ => None,
  }
}

/// AST-based Through: apply multiple functions.
/// Through[{f, g}[x]] -> {f[x], g[x]}
/// Through[f[g][x]] -> f[g[x]]
/// Through[Plus[f, g][x]] -> f[x] + g[x]
pub fn through_ast(
  expr: &Expr,
  head_filter: Option<&str>,
) -> Result<Expr, InterpreterError> {
  // Through operates on `h[f1, f2, ...][args...]`. Depending on how the
  // `h[f1, f2, ...]` part was written, it parses as one of two shapes:
  //   - CurriedCall, when the head token was itself a compound expression
  //     (`{f, g}[x]`, `Plus[f, g][x]`), or a variable bound to one written
  //     the same way it would need parens to re-apply (`t = {f, g}; t[x]`
  //     still parses as a *plain* call — see below — so this path mainly
  //     covers literal heads and `f[g][x]`-style chains).
  //   - a plain FunctionCall, when the head token was a bare identifier
  //     (`rots[pt]`) — Wolfram's `f[x]` syntax doesn't distinguish "call
  //     built-in f" from "apply whatever f is bound to" at parse time, so
  //     `rots[pt]` with `rots = {r1, r2, …}` parses exactly like a normal
  //     function call and only resolves to a list-application once `rots`
  //     is looked up.
  let (outer_args, resolved): (&[Expr], Option<(String, Vec<Expr>)>) =
    match expr {
      Expr::CurriedCall { func, args } => {
        let evaluated_func;
        let func_ref: &Expr = match func.as_ref() {
          Expr::List(_)
          | Expr::FunctionCall { .. }
          | Expr::Rule { .. }
          | Expr::RuleDelayed { .. } => func.as_ref(),
          _ => {
            evaluated_func = crate::evaluator::evaluate_expr_to_expr(func)?;
            &evaluated_func
          }
        };
        (args.as_slice(), resolve_through_head(func_ref))
      }
      Expr::FunctionCall { name, args } => {
        let bound = crate::ENV.with(|e| {
          e.borrow().get(name).and_then(|v| match v {
            crate::StoredValue::ExprVal(bound_expr) => Some(bound_expr.clone()),
            _ => None,
          })
        });
        (
          args.as_slice(),
          bound.as_ref().and_then(resolve_through_head),
        )
      }
      _ => (&[], None),
    };

  let Some((head_name, functions)) = resolved else {
    return if head_filter.is_some() {
      // With head filter and no resolvable head: return expression as-is
      Ok(expr.clone())
    } else {
      // Not a curried call - return unevaluated
      Ok(call1("Through", expr.clone()))
    };
  };

  // Check head filter if provided
  if let Some(filter) = head_filter
    && head_name != filter
  {
    // Head doesn't match filter - return the inner expression unchanged
    return Ok(expr.clone());
  }

  // Thread: build `f[args...]` for each function *unevaluated* and let the
  // final evaluation of the wrapped head apply them. This keeps held heads
  // lazy (`Through[And[f, g][x]]` must not evaluate `g[x]` once `f[x]` is
  // `False`) and lets compound function values (e.g.
  // `TransformationFunction[matrix]`) be invoked by the evaluator rather
  // than stringified into a bogus function name.
  let threaded: Vec<Expr> = functions
    .iter()
    .map(|f| match f {
      Expr::Identifier(name) => Expr::FunctionCall {
        name: name.clone(),
        args: outer_args.to_vec().into(),
      },
      _ => Expr::CurriedCall {
        func: Box::new(f.clone()),
        args: outer_args.to_vec(),
      },
    })
    .collect();

  // Wrap in the head and evaluate, so `Through[And[f, g][x]]` collapses
  // `And[True, False]` instead of leaving the threaded call inert.
  if head_name == "List" {
    crate::evaluator::evaluate_expr_to_expr(&Expr::List(threaded.into()))
  } else {
    crate::evaluator::evaluate_expr_to_expr(&call(&head_name, threaded))
  }
}

/// Comap[funs, x] applies each element of `funs` to `x`, preserving the
/// structure of `funs`. Equivalent to `Map[#[x]&, funs, lev]` with a default
/// level spec of `{1}`.
///
/// Examples:
///   Comap[{f, g, h}, x]            -> {f[x], g[x], h[x]}
///   Comap[<|a -> f, b -> g|>, x]   -> <|a -> f[x], b -> g[x]|>
///   Comap[h[f, g], x]             -> h[f[x], g[x]]
///   Comap[f, x]                   -> f   (atomic: unchanged)
pub fn comap_ast(
  funs: &Expr,
  arg: &Expr,
  level_spec: Option<&Expr>,
) -> Result<Expr, InterpreterError> {
  // Synthetic pure function `#1[arg]` applied to each element of `funs`.
  let applier = Expr::Function {
    body: Box::new(Expr::CurriedCall {
      func: Box::new(Expr::Slot(1)),
      args: vec![arg.clone()],
    }),
  };
  match level_spec {
    Some(lev) => map_with_level_ast(&applier, funs, lev),
    None => map_ast(&applier, funs),
  }
}

/// ComapApply[funs, args] applies each element of `funs` to the sequence of
/// `args` (like `Apply`), preserving the structure of `funs`. Equivalent to
/// `Map[Apply[#, args]&, funs]` at level `{1}`.
///
/// Examples:
///   ComapApply[{f, g}, {1, 2}]           -> {f[1, 2], g[1, 2]}
///   ComapApply[<|a -> f, b -> g|>, {1}]  -> <|a -> f[1], b -> g[1]|>
///   ComapApply[h[f, g], {1, 2}]          -> h[f[1, 2], g[1, 2]]
///   ComapApply[f, {1, 2}]               -> f   (atomic: unchanged)
pub fn comap_apply_ast(
  funs: &Expr,
  args: &Expr,
) -> Result<Expr, InterpreterError> {
  // Synthetic pure function `Apply[#1, args]` applied to each element of `funs`.
  let applier = Expr::Function {
    body: Box::new(call("Apply", vec![Expr::Slot(1), args.clone()])),
  };
  map_ast(&applier, funs)
}

/// ComposeList[{f, g, h}, x] -> {x, f[x], g[f[x]], h[g[f[x]]]}
pub fn compose_list_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 2 {
    return Err(InterpreterError::EvaluationError(
      "ComposeList expects exactly 2 arguments".into(),
    ));
  }
  let Expr::List(funcs) = &args[0] else {
    return Ok(unevaluated("ComposeList", args));
  };

  let mut result = vec![args[1].clone()];
  let mut current = args[1].clone();
  for func in funcs {
    current = apply_func_ast(func, &current)?;
    result.push(current.clone());
  }
  Ok(Expr::List(result.into()))
}
