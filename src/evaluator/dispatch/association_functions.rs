#[allow(unused_imports)]
use super::*;

pub fn dispatch_association_functions(
  name: &str,
  args: &[Expr],
) -> Option<Result<Expr, InterpreterError>> {
  match name {
    "Keys" if args.len() == 1 || args.len() == 2 => {
      return Some(crate::functions::association_ast::keys_ast(args));
    }
    "Values" if args.len() == 1 || args.len() == 2 => {
      return Some(crate::functions::association_ast::values_ast(args));
    }
    "KeyDropFrom" if args.len() == 2 => {
      return Some(crate::functions::association_ast::key_drop_from_ast(args));
    }
    "KeyExistsQ" if args.len() == 2 => {
      return Some(crate::functions::association_ast::key_exists_q_ast(args));
    }
    "Lookup" if args.len() >= 2 => {
      return Some(lookup_held(args));
    }
    "KeySort" if args.len() == 1 || args.len() == 2 => {
      return Some(crate::functions::association_ast::key_sort_ast(args));
    }
    "KeyUnion" if !args.is_empty() && args.len() <= 2 => {
      return Some(crate::functions::association_ast::key_union_ast(args));
    }
    "KeyIntersection" if args.len() == 1 => {
      return Some(crate::functions::association_ast::key_intersection_ast(
        args,
      ));
    }
    "KeyComplement" if args.len() == 1 => {
      return Some(crate::functions::association_ast::key_complement_ast(args));
    }
    "KeyValueMap" if args.len() == 2 => {
      return Some(crate::functions::association_ast::key_value_map_ast(args));
    }
    "FilterRules" if args.len() == 2 => {
      return Some(filter_rules_ast(&args[0], &args[1]));
    }
    "Dataset" if !args.is_empty() => {
      return Some(Ok(crate::functions::dataset_ast::dataset_ast(args)));
    }
    "Tabular" if !args.is_empty() => {
      return Some(Ok(crate::functions::tabular_ast::tabular_ast(args)));
    }
    "ToTabular" if !args.is_empty() => {
      return Some(Ok(crate::functions::tabular_ast::to_tabular_ast(args)));
    }
    "AssociationMap" if args.len() == 2 => {
      return Some(crate::functions::association_ast::association_map_ast(
        args,
      ));
    }
    "AssociationThread" if args.len() == 1 || args.len() == 2 => {
      return Some(
        match crate::functions::association_ast::association_thread_ast(args) {
          Err(InterpreterError::EvaluationError(msg))
            if msg.contains("same length") =>
          {
            let keys_str = if args.is_empty() {
              String::new()
            } else {
              expr_to_string(&args[0])
            };
            let vals_str = if args.len() >= 2 {
              expr_to_string(&args[1])
            } else {
              String::new()
            };
            crate::emit_message(&format!(
              "AssociationThread::idim: {keys_str} and {vals_str} must have the same length.",
            ));
            Ok(unevaluated("AssociationThread", args))
          }
          other => other,
        },
      );
    }
    "Merge" if args.len() == 2 => {
      return Some(crate::functions::association_ast::merge_ast(args));
    }
    "KeyMap" if args.len() == 2 => {
      return Some(crate::functions::association_ast::key_map_ast(args));
    }
    "KeySelect" if args.len() == 2 => {
      return Some(crate::functions::association_ast::key_select_ast(args));
    }
    "KeyTake" if args.len() == 2 => {
      return Some(crate::functions::association_ast::key_take_ast(args));
    }
    "KeyDrop" if args.len() == 2 => {
      return Some(crate::functions::association_ast::key_drop_ast(args));
    }
    // Association[{a -> 1, b -> 2}] or Association[a -> 1, b -> 2]
    "Association" => {
      return Some(association_constructor(args));
    }
    _ => {}
  }
  None
}

/// Insert a key-value pair into an association, deduplicating by key (last value wins).
fn assoc_insert_dedup(pairs: &mut Vec<(Expr, Expr)>, key: Expr, val: Expr) {
  if let Some(pos) = pairs
    .iter()
    .position(|(k, _)| crate::evaluator::pattern_matching::expr_equal(k, &key))
  {
    pairs[pos].1 = val;
  } else {
    pairs.push((key, val));
  }
}

/// Convert Association[...] function call to Expr::Association.
///
/// Each arg may be a Rule/RuleDelayed (added directly), an Association
/// (whose pairs are spliced in), or a List (whose elements are recursively
/// flattened). Later keys override earlier ones. Matches Wolfram:
/// `Association[a -> 1, {<||>, a -> 2}]` → `<|a -> 2|>`.
pub fn association_constructor(
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  fn ingest(
    pairs: &mut Vec<(Expr, Expr)>,
    item: &Expr,
  ) -> Result<bool, InterpreterError> {
    match item {
      Expr::Rule {
        pattern,
        replacement,
      } => {
        assoc_insert_dedup(pairs, *pattern.clone(), *replacement.clone());
        Ok(true)
      }
      Expr::RuleDelayed {
        pattern,
        replacement,
      } => {
        // Convention from Expr::Association: a value of
        // `RuleDelayed { pattern == key, replacement }` marks an entry
        // that was originally `key :> value` (formatter renders `:>`).
        let key = *pattern.clone();
        let marker = rule_delayed_expr(key.clone(), *replacement.clone());
        assoc_insert_dedup(pairs, key, marker);
        Ok(true)
      }
      Expr::Association(inner_pairs) => {
        for (k, v) in inner_pairs {
          assoc_insert_dedup(pairs, k.clone(), v.clone());
        }
        Ok(true)
      }
      Expr::List(inner) => {
        for sub in inner {
          if !ingest(pairs, sub)? {
            return Ok(false);
          }
        }
        Ok(true)
      }
      _ => Ok(false),
    }
  }

  let mut pairs = Vec::new();
  for arg in args {
    if !ingest(&mut pairs, arg)? {
      return Ok(unevaluated("Association", args));
    }
  }
  Ok(Expr::Association(pairs))
}

/// `Lookup[subject, key, default, h]` with its arguments as written: the
/// key is read once the subject is a table, and the default only where a
/// key is missing.
fn lookup_held(args: &[Expr]) -> Result<Expr, InterpreterError> {
  use crate::evaluator::evaluate_expr_to_expr;
  use crate::functions::association_ast::lookup_ast;
  let subject = evaluate_expr_to_expr(&args[0])?;
  let probe = Expr::Identifier("Lookup`$probe".to_string());
  let is_table = crate::quietly(|| lookup_ast(&[subject.clone(), probe]))
    .is_ok_and(
      |r| !matches!(&r, Expr::FunctionCall { name, .. } if name == "Lookup"),
    );
  let mut evaluated = vec![subject];
  if !is_table {
    evaluated.extend(args[1..].iter().cloned());
    // (The message names only the subject.)
    let _ = lookup_ast(&evaluated);
    return Ok(Expr::FunctionCall {
      name: "Lookup".to_string(),
      args: evaluated.into(),
    });
  }
  evaluated.push(evaluate_expr_to_expr(&args[1])?);
  let Some(default) = args.get(2) else {
    return lookup_ast(&evaluated);
  };
  const MARKER: &str = "Lookup`$default";
  evaluated.push(Expr::Identifier(MARKER.to_string()));
  for extra in &args[3..] {
    evaluated.push(evaluate_expr_to_expr(extra)?);
  }
  let found = lookup_ast(&evaluated)?;
  if !crate::functions::polynomial_ast::coefficient::expr_contains_identifier(
    &found, MARKER,
  ) {
    return Ok(found);
  }
  let value = evaluate_expr_to_expr(default)?;
  Ok(crate::syntax::replace_identifier_in_expr(
    &found, MARKER, &value,
  ))
}
