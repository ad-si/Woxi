//! Query[op1, op2, ...][data] — successive-level data queries over
//! lists and associations. Each operator works at its level:
//! descending operators (All, integer parts, string keys, and list
//! operators like Select/SortBy/Take/Drop) transform on the way down,
//! everything else (Total, Mean, arbitrary functions) applies on the
//! way up to the results of the deeper levels.

use super::*;

/// Inside a query a bare string names a key, so `GroupBy["a"]` groups by the
/// value stored at "a" rather than applying the string as a function.
fn key_extractor_strings(op: &Expr) -> Expr {
  match op {
    Expr::FunctionCall { name, args }
      if (name == "GroupBy" || name == "SortBy" || name == "CountsBy")
        && args.len() == 1
        && matches!(&args[0], Expr::String(_)) =>
    {
      Expr::FunctionCall {
        name: name.clone(),
        args: vec![call1("Key", args[0].clone())].into(),
      }
    }
    other => other.clone(),
  }
}

/// A rule among the operators is an option to `Query`, not a spec for a level:
/// it is reported once (not once per row) and then dropped. `MissingBehavior`
/// is the only option Wolfram knows, and it validates its value.
fn strip_query_options(ops: &[Expr]) -> Vec<Expr> {
  let show =
    |e: &Expr| crate::syntax::format_expr(e, crate::syntax::ExprForm::Output);
  ops
    .iter()
    .filter(|op| {
      let (Expr::Rule { pattern: lhs, replacement: rhs } | Expr::RuleDelayed { pattern: lhs, replacement: rhs }) = op else { return true };
      if matches!(&**lhs, Expr::Identifier(s) if s == "MissingBehavior") {
        if !matches!(&**rhs, Expr::Identifier(s) if s == "Automatic" || s == "None")
        {
          crate::emit_message(&format!(
            "Query::invmb: The value of MissingBehavior -> {} should be \
             Automatic or None.",
            show(rhs)
          ));
        }
      } else {
        crate::emit_message(&format!(
          "OptionValue::nodef: Unknown option {} for Query.",
          show(lhs)
        ));
      }
      false
    })
    .cloned()
    .collect()
}

pub fn apply_query(
  ops: &[Expr],
  data: &Expr,
) -> Result<Expr, InterpreterError> {
  apply_query_inner(&strip_query_options(ops), data)
}

fn apply_query_inner(
  ops: &[Expr],
  data: &Expr,
) -> Result<Expr, InterpreterError> {
  let Some((op, rest)) = ops.split_first() else {
    return Ok(data.clone());
  };
  let eval = crate::evaluator::evaluate_expr_to_expr;
  let op = &key_extractor_strings(op);
  match op {
    Expr::Identifier(s) if s == "All" => map_rest(rest, data),
    Expr::FunctionCall { name, .. } if name == "Span" => {
      let part = eval(&call("Part", vec![data.clone(), op.clone()]))?;
      map_rest(rest, &part)
    }
    // A part or key that is not there ends the query.
    Expr::Integer(n) => {
      let len = match data {
        Expr::List(items) => items.len(),
        Expr::Association(pairs) => pairs.len(),
        _ => return Ok(missing("PartInvalid", op)),
      };
      if *n != 0 && resolve_index(*n, len).is_none() {
        return Ok(missing("PartAbsent", op));
      }
      let part = eval(&call("Part", vec![data.clone(), op.clone()]))?;
      apply_query_inner(rest, &part)
    }
    Expr::String(_) => {
      if !holds_keys(data) {
        return Ok(missing("PartInvalid", op));
      }
      let value = eval(&call("Lookup", vec![data.clone(), op.clone()]))?;
      if exprs_equal(&value, &missing("KeyAbsent", op)) {
        return Ok(value);
      }
      apply_query_inner(rest, &value)
    }
    Expr::FunctionCall { name, args } if name == "Key" && args.len() == 1 => {
      if !holds_keys(data) {
        return Ok(missing("PartInvalid", op));
      }
      let value = eval(&call("Lookup", vec![data.clone(), args[0].clone()]))?;
      if exprs_equal(&value, &missing("KeyAbsent", &args[0])) {
        return Ok(missing("KeyAbsent", op));
      }
      apply_query_inner(rest, &value)
    }
    // `Query[{s1, s2, …}]` picks several parts at this level, keeping the
    // container type, then queries on inside each of them.
    // Rules pick a part each and go on with their own operator.
    Expr::List(specs)
      if !specs.is_empty()
        && holds_keys(data)
        && specs.iter().all(|s| {
          matches!(s, Expr::Rule { pattern, .. }
            if matches!(pattern.as_ref(), Expr::String(_)))
        }) =>
    {
      let mut results = Vec::with_capacity(specs.len());
      for spec in specs {
        let Expr::Rule {
          pattern,
          replacement,
        } = spec
        else {
          unreachable!("only rules come here")
        };
        let mut inner = vec![(**pattern).clone(), (**replacement).clone()];
        inner.extend(rest.iter().cloned());
        results.push(((**pattern).clone(), apply_query_inner(&inner, data)?));
      }
      Ok(Expr::Association(results))
    }
    // An association of operators gives one of their results.
    Expr::Association(specs) => {
      let mut results = Vec::with_capacity(specs.len());
      for (key, operator) in specs {
        let mut inner = vec![operator.clone()];
        inner.extend(rest.iter().cloned());
        results.push((key.clone(), apply_query_inner(&inner, data)?));
      }
      Ok(Expr::Association(results))
    }
    // Operators among the parts are each applied to what is there.
    Expr::List(specs) if specs.iter().any(|s| !names_one_part(s)) => {
      let mut results = Vec::with_capacity(specs.len());
      for spec in specs {
        let mut inner = vec![spec.clone()];
        inner.extend(rest.iter().cloned());
        results.push(apply_query_inner(&inner, data)?);
      }
      Ok(Expr::List(results.into()))
    }
    Expr::List(specs) => {
      if let Some(picked) = query_take_parts(data, specs) {
        map_rest(rest, &picked)
      } else {
        let deeper = map_rest(rest, data)?;
        eval(&Expr::CurriedCall {
          func: Box::new(op.clone()),
          args: vec![deeper],
        })
      }
    }
    Expr::FunctionCall { name, .. }
      if matches!(
        name.as_str(),
        "Select"
          | "SortBy"
          | "TakeLargest"
          | "TakeSmallest"
          | "TakeLargestBy"
          | "TakeSmallestBy"
          | "DeleteDuplicates"
          | "DeleteMissing"
      ) =>
    {
      // Descending list operator: apply it here (data prepended to
      // its held arguments, sidestepping per-function curried support),
      // then run the rest of the spec over the surviving elements
      let (op_name, op_args) = match op {
        Expr::FunctionCall { name, args } => (name.clone(), args.to_vec()),
        _ => unreachable!("guarded by the match arm"),
      };
      let mut full_args = vec![data.clone()];
      full_args.extend(op_args);
      let transformed = eval(&Expr::FunctionCall {
        name: op_name,
        args: full_args.into(),
      })?;
      map_rest(rest, &transformed)
    }
    _ => {
      // Ascending: deeper levels first, then apply the operator. (What has
      // no parts gives none.)
      let mut deeper = map_rest(rest, data)?;
      if matches!(rest.first(), Some(Expr::Integer(_)))
        && let Expr::List(items) = &deeper
        && let kept = items
          .iter()
          .filter(|i| !exprs_equal(i, &missing("PartInvalid", &rest[0])))
          .cloned()
          .collect::<Vec<_>>()
        && kept.len() < items.len()
      {
        deeper = Expr::List(kept.into());
      }
      eval(&Expr::CurriedCall {
        func: Box::new(op.clone()),
        args: vec![deeper],
      })
    }
  }
}

/// Whether an operator of a query names a single part: a position or a key.
fn names_one_part(op: &Expr) -> bool {
  match op {
    Expr::FunctionCall { name, args } => name == "Key" && args.len() == 1,
    _ => matches!(op, Expr::Integer(_) | Expr::String(_)),
  }
}

/// Whether keys can be looked up in `data`: an association or a nonempty
/// list of rules.
fn holds_keys(data: &Expr) -> bool {
  match data {
    Expr::Association(_) => true,
    Expr::List(items) => {
      !items.is_empty()
        && items
          .iter()
          .all(|i| matches!(i, Expr::Rule { .. } | Expr::RuleDelayed { .. }))
    }
    _ => false,
  }
}

fn exprs_equal(a: &Expr, b: &Expr) -> bool {
  crate::evaluator::pattern_matching::expr_equal(a, b)
}

/// `Missing[tag, detail]`.
fn missing(tag: &str, detail: &Expr) -> Expr {
  call("Missing", vec![str_expr(tag), detail.clone()])
}

/// Resolve a 1-based (possibly negative) index against a container of `len`
/// elements, returning the 0-based offset.
fn resolve_index(n: i128, len: usize) -> Option<usize> {
  let len = len as i128;
  let i = if n < 0 { len + n } else { n - 1 };
  (n != 0 && i >= 0 && i < len).then_some(i as usize)
}

/// `Query[{s1, s2, …}][data]` gathers the parts named by the sub-specs, in
/// the order given, keeping the container type: a list of elements for list
/// data, a sub-association for association data. Where `Part` would report
/// `Part::partw` / `Part::pspec1`, Query is lenient and leaves a `Missing[…]`
/// in place instead. Returns `None` for data that is neither a list nor an
/// association, so the caller can treat the spec as an ordinary operator.
fn query_take_parts(data: &Expr, specs: &[Expr]) -> Option<Expr> {
  match data {
    Expr::List(items) => {
      let picked = specs
        .iter()
        .map(|s| match s {
          Expr::Integer(n) => match resolve_index(*n, items.len()) {
            Some(i) => items[i].clone(),
            None => missing("PartAbsent", s),
          },
          _ => missing("PartInvalid", s),
        })
        .collect::<Vec<_>>();
      Some(Expr::List(picked.into()))
    }
    Expr::Association(pairs) => {
      let mut picked: Vec<(Expr, Expr)> = Vec::with_capacity(specs.len());
      for s in specs {
        // An integer names a position; anything else names a key.
        let (key, value) = if let Expr::Integer(n) = s {
          // An out-of-range position fails the whole query here, unlike the
          // per-element Missing a list spec produces.
          match resolve_index(*n, pairs.len()) {
            Some(i) => pairs[i].clone(),
            None => {
              return Some(missing(
                "PartAbsent",
                &Expr::List(specs.to_vec().into()),
              ));
            }
          }
        } else {
          let s = match s {
            Expr::FunctionCall { name, args }
              if name == "Key" && args.len() == 1 =>
            {
              &args[0]
            }
            s => s,
          };
          let found = pairs
            .iter()
            .find(|(k, _)| expr_to_string(k) == expr_to_string(s))
            .map(|(_, v)| v.clone());
          (s.clone(), found.unwrap_or_else(|| missing("KeyAbsent", s)))
        };
        // Repeating a key does not repeat the entry.
        if !picked
          .iter()
          .any(|(k, _)| expr_to_string(k) == expr_to_string(&key))
        {
          picked.push((key, value));
        }
      }
      Some(Expr::Association(picked))
    }
    _ => None,
  }
}

/// Apply the remaining spec one level down: mapped over list elements
/// and association values, or directly when the data is atomic.
fn map_rest(rest: &[Expr], data: &Expr) -> Result<Expr, InterpreterError> {
  if rest.is_empty() {
    return Ok(data.clone());
  }
  match data {
    Expr::List(items) => {
      let mapped: Result<Vec<Expr>, InterpreterError> =
        items.iter().map(|e| apply_query_inner(rest, e)).collect();
      Ok(Expr::List(mapped?.into()))
    }
    // Association literal `<|k -> v, …|>`: map the rest of the spec over the
    // values, keeping the keys and the association structure.
    Expr::Association(pairs) => {
      let mapped: Result<Vec<(Expr, Expr)>, InterpreterError> = pairs
        .iter()
        .map(|(k, v)| Ok((k.clone(), apply_query_inner(rest, v)?)))
        .collect();
      Ok(Expr::Association(mapped?))
    }
    Expr::FunctionCall { name, args } if name == "Association" => {
      let mapped: Result<Vec<Expr>, InterpreterError> = args
        .iter()
        .map(|rule| match rule {
          Expr::Rule {
            pattern,
            replacement,
          } => Ok(Expr::Rule {
            pattern: pattern.clone(),
            replacement: Box::new(apply_query_inner(rest, replacement)?),
          }),
          other => Ok(other.clone()),
        })
        .collect();
      Ok(call("Association", mapped?))
    }
    other => apply_query_inner(rest, other),
  }
}
