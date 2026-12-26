#[allow(unused_imports)]
use super::utilities::*;
#[allow(unused_imports)]
use super::*;

/// Identity key for the set operations in this file: the displayed form plus
/// the renderings of any graphics inside (see `graphics_identity_suffix`).
fn expr_to_string(expr: &Expr) -> String {
  crate::syntax::data_to_string(expr)
    .unwrap_or_else(|| crate::syntax::expr_to_string(expr))
    + &crate::syntax::graphics_identity_suffix(expr)
}

/// AST-based Tally: count occurrences of each element.
/// Tally[{a, b, a, c, b, a}] -> {{a, 3}, {b, 2}, {c, 1}}
pub fn tally_ast(list: &Expr) -> Result<Expr, InterpreterError> {
  // On an association, tally the values.
  if let Expr::Association(pairs) = list {
    let values: Vec<Expr> = pairs.iter().map(|(_, v)| v.clone()).collect();
    return tally_ast(&Expr::List(values.into()));
  }
  let Expr::List(items) = list else {
    let call = call1("Tally", list.clone());
    crate::emit_message(&crate::syntax::format_message_with_expr(
      "Tally::listrp: List, SparseArray object or structured array expected \
       at position 1 in ",
      &call,
      ".",
    ));
    return Ok(call);
  };

  use std::collections::HashMap;
  let mut counts: HashMap<String, (Expr, i128)> = HashMap::new();
  let mut order: Vec<String> = Vec::new();

  for item in items {
    let key_str = expr_to_string(item);
    if let Some((_, count)) = counts.get_mut(&key_str) {
      *count += 1;
    } else {
      order.push(key_str.clone());
      counts.insert(key_str, (item.clone(), 1));
    }
  }

  let pairs: Vec<Expr> = order
    .into_iter()
    .map(|k| {
      let (expr, count) = counts.remove(&k).unwrap();
      Expr::List(vec![expr, Expr::Integer(count)].into())
    })
    .collect();

  Ok(Expr::List(pairs.into()))
}

/// AST-based Tally with a custom equivalence test.
/// Tally[list, test] groups elements using `test[a, b]` to decide
/// whether `b` joins the group represented by `a` (the first element
/// seen for that group). Groups are reported in first-seen order.
pub fn tally_with_test_ast(
  list: &Expr,
  test: &Expr,
) -> Result<Expr, InterpreterError> {
  // On an association, tally the values.
  if let Expr::Association(pairs) = list {
    let values: Vec<Expr> = pairs.iter().map(|(_, v)| v.clone()).collect();
    return tally_with_test_ast(&Expr::List(values.into()), test);
  }
  let Expr::List(items) = list else {
    let call = call("Tally", vec![list.clone(), test.clone()]);
    crate::emit_message(&crate::syntax::format_message_with_expr(
      "Tally::listrp: List, SparseArray object or structured array expected \
       at position 1 in ",
      &call,
      ".",
    ));
    return Ok(call);
  };

  // Representatives keep insertion order; parallel counts vector.
  let mut reps: Vec<Expr> = Vec::new();
  let mut counts: Vec<i128> = Vec::new();

  'outer: for item in items {
    for (i, rep) in reps.iter().enumerate() {
      let result = apply_func_to_two_args(test, rep, item)?;
      if matches!(result, Expr::Identifier(ref s) if s == "True") {
        counts[i] += 1;
        continue 'outer;
      }
      // A SameTest that does not reduce to True/False draws Tally::smtst from
      // wolframscript (the pair is then treated as distinct). The standard
      // General::stop suppression caps the repeats.
      if !matches!(result, Expr::Identifier(ref s) if s == "False") {
        let shown =
          crate::syntax::format_expr(&result, crate::syntax::ExprForm::Output);
        crate::emit_message(&format!(
          "Tally::smtst: Application of the SameTest function yielded {shown}, \
           which evaluates to {shown}. The SameTest function must evaluate to \
           True or False at every pair of elements."
        ));
      }
    }
    reps.push(item.clone());
    counts.push(1);
  }

  let pairs: Vec<Expr> = reps
    .into_iter()
    .zip(counts)
    .map(|(rep, count)| Expr::List(vec![rep, Expr::Integer(count)].into()))
    .collect();

  Ok(Expr::List(pairs.into()))
}

///// Counts[list] - Returns association of distinct elements with their counts
/// Counts[{a, b, a, c, b, a}] -> <|a -> 3, b -> 2, c -> 1|>
pub fn counts_ast(list: &Expr) -> Result<Expr, InterpreterError> {
  // On an association, count the values.
  if let Expr::Association(pairs) = list {
    let values: Vec<Expr> = pairs.iter().map(|(_, v)| v.clone()).collect();
    return counts_ast(&Expr::List(values.into()));
  }
  let Expr::List(items) = list else {
    return Ok(call1("Counts", list.clone()));
  };

  use std::collections::HashMap;
  let mut counts: HashMap<String, (Expr, i128)> = HashMap::new();
  let mut order: Vec<String> = Vec::new();

  for item in items {
    let key_str = expr_to_string(item);
    if let Some((_, count)) = counts.get_mut(&key_str) {
      *count += 1;
    } else {
      order.push(key_str.clone());
      counts.insert(key_str, (item.clone(), 1));
    }
  }

  let pairs: Vec<(Expr, Expr)> = order
    .into_iter()
    .map(|k| {
      let (expr, count) = counts.remove(&k).unwrap();
      (expr, Expr::Integer(count))
    })
    .collect();

  Ok(Expr::Association(pairs))
}

/// Counts[list, {e1, e2, …}]: an association keyed by the ei, in the order
/// given, with the number of times each occurs in list (0 when absent).
/// Elements of list not among the ei are not counted.
pub fn counts_with_keys_ast(
  list: &Expr,
  keys: &Expr,
) -> Result<Expr, InterpreterError> {
  let items: Vec<Expr> = match list {
    Expr::List(items) => items.to_vec(),
    Expr::Association(pairs) => pairs.iter().map(|(_, v)| v.clone()).collect(),
    _ => return Ok(call("Counts", vec![list.clone(), keys.clone()])),
  };
  let Expr::List(keys) = keys else {
    return Ok(call("Counts", vec![list.clone(), keys.clone()]));
  };
  use std::collections::HashMap;
  let mut index: HashMap<String, usize> = HashMap::new();
  let mut pairs: Vec<(Expr, Expr)> = Vec::new();
  for k in keys {
    let ks = expr_to_string(k);
    if let std::collections::hash_map::Entry::Vacant(e) = index.entry(ks) {
      e.insert(pairs.len());
      pairs.push((k.clone(), Expr::Integer(0)));
    }
  }
  for item in &items {
    if let Some(&i) = index.get(&expr_to_string(item))
      && let Expr::Integer(n) = &mut pairs[i].1
    {
      *n += 1;
    }
  }
  Ok(Expr::Association(pairs))
}

/// AST-based DeleteDuplicates: remove duplicate elements.
/// DeleteDuplicates[{a, b, a, c, b}] -> {a, b, c}
/// DeleteDuplicates[list, test] uses `test[a, b]` to decide if `b`
/// collapses into an already-kept representative `a`.
pub fn delete_duplicates_ast(
  list: &Expr,
  test: Option<&Expr>,
) -> Result<Expr, InterpreterError> {
  // On an association, deduplicate by value, keeping the first key->value pair
  // for each distinct value.
  if let Expr::Association(pairs) = list {
    if let Some(test_fn) = test {
      let mut kept: Vec<(Expr, Expr)> = Vec::new();
      'outer: for (k, v) in pairs {
        for (_, rep_v) in &kept {
          let r = apply_func_to_two_args(test_fn, rep_v, v)?;
          if matches!(r, Expr::Identifier(ref s) if s == "True") {
            continue 'outer;
          }
        }
        kept.push((k.clone(), v.clone()));
      }
      return Ok(Expr::Association(kept));
    }
    use std::collections::HashSet;
    let mut seen: HashSet<String> = HashSet::new();
    let mut result: Vec<(Expr, Expr)> = Vec::new();
    for (k, v) in pairs {
      if seen.insert(expr_to_string(v)) {
        result.push((k.clone(), v.clone()));
      }
    }
    return Ok(Expr::Association(result));
  }

  // DeleteDuplicates works on any expression with parts, preserving the head
  // (DeleteDuplicates[f[1, 2, 2, 3]] -> f[1, 2, 3]).
  let (items, head_name): (&[Expr], Option<String>) = match list {
    Expr::List(items) => (items.as_slice(), None),
    Expr::FunctionCall { name, args } => (args.as_slice(), Some(name.clone())),
    _ => {
      let mut call_args = vec![list.clone()];
      if let Some(t) = test {
        call_args.push(t.clone());
      }
      // An atomic argument is invalid: emit ::normal, matching WL.
      if is_atomic_arg(list) {
        emit_nonatomic_normal_message("DeleteDuplicates", &call_args);
      }
      return Ok(call("DeleteDuplicates", call_args));
    }
  };

  let kept: Vec<Expr> = if let Some(test_fn) = test {
    // Custom equivalence: keep the first element from each equivalence
    // class, in first-seen order.
    let mut reps: Vec<Expr> = Vec::new();
    'outer: for item in items {
      for rep in &reps {
        let r = apply_func_to_two_args(test_fn, rep, item)?;
        if matches!(r, Expr::Identifier(ref s) if s == "True") {
          continue 'outer;
        }
      }
      reps.push(item.clone());
    }
    reps
  } else {
    use std::collections::HashSet;
    let mut seen: HashSet<String> = HashSet::new();
    let mut result = Vec::new();
    for item in items {
      if seen.insert(expr_to_string(item)) {
        result.push(item.clone());
      }
    }
    result
  };

  // Preserve the original head, then evaluate the rebuilt expression so a
  // head with its own rules reduces; inert heads stay symbolic.
  match head_name {
    Some(name) => {
      crate::evaluator::evaluate_expr_to_expr(&Expr::FunctionCall {
        name,
        args: kept.into(),
      })
    }
    None => Ok(Expr::List(kept.into())),
  }
}

/// AST-based Union: combine lists and remove duplicates.
///
/// Supports `Union[l1, l2, ..., SameTest -> f]`. When `SameTest` is
/// specified, elements are combined and sorted first, then the result is
/// deduplicated by keeping the first occurrence of each equivalence class
/// under `f[#1, #2]`.
/// Split Union/Intersection/Complement arguments into subject element
/// slices, their common head and an optional SameTest function. Atomic
/// subjects emit ::normal and mismatched heads emit ::heads; in both
/// cases the unevaluated call is returned as the Err value.
#[allow(clippy::type_complexity)]
fn collect_set_subjects<'a>(
  fname: &str,
  args: &'a [Expr],
) -> Result<(Vec<&'a [Expr]>, Option<&'a str>, Option<&'a Expr>), Expr> {
  let unevaluated = || unevaluated(fname, args);

  // A pattern or an association has elements too: a head of one that
  // differs from the first subject's (before any atom) is reported.
  let mut first: Option<(usize, String)> = None;
  for (i, a) in args.iter().enumerate() {
    let head = match a {
      Expr::Rule { pattern, .. } | Expr::RuleDelayed { pattern, .. } if matches!(pattern.as_ref(), Expr::Identifier(s) if s == "SameTest") =>
      {
        continue;
      }
      Expr::List(_) => "List".to_string(),
      Expr::FunctionCall { name, .. } => name.clone(),
      other
        if crate::functions::list_helpers_ast::sorting::is_atomic_arg(
          other,
        ) =>
      {
        break;
      }
      other => match crate::evaluator::evaluate_function_call_ast(
        "Head",
        std::slice::from_ref(other),
      ) {
        Ok(Expr::Identifier(ref h)) => h.clone(),
        _ => break,
      },
    };
    match &first {
      None => first = Some((i, head)),
      Some((first_pos, first_head)) if *first_head != head => {
        if matches!(a, Expr::List(_) | Expr::FunctionCall { .. })
          && matches!(
            &args[*first_pos],
            Expr::List(_) | Expr::FunctionCall { .. }
          )
        {
          break;
        }
        crate::emit_message(&format!(
          "{}::heads: Heads {} and {} at positions {} and {} are expected to be the same.",
          fname,
          head,
          first_head,
          i + 1,
          first_pos + 1
        ));
        return Err(unevaluated());
      }
      _ => {}
    }
  }

  let mut same_test: Option<&Expr> = None;
  let mut slices: Vec<&[Expr]> = Vec::new();
  let mut heads: Vec<(usize, Option<&str>)> = Vec::new();
  for (i, a) in args.iter().enumerate() {
    match a {
      Expr::Rule {
        pattern,
        replacement,
      }
      | Expr::RuleDelayed {
        pattern,
        replacement,
      } if matches!(pattern.as_ref(), Expr::Identifier(s) if s == "SameTest") =>
      {
        same_test = Some(replacement.as_ref());
      }
      Expr::List(items) => {
        slices.push(items.as_slice());
        heads.push((i, None));
      }
      Expr::FunctionCall {
        name,
        args: fc_args,
      } if !crate::functions::list_helpers_ast::sorting::is_atomic_arg(a) => {
        slices.push(fc_args.as_slice());
        heads.push((i, Some(name.as_str())));
      }
      _ => {
        // A head differing from the first is reported before an atom
        // further on.
        if let Some(err) = mismatched_head(fname, &heads, &unevaluated) {
          return Err(err);
        }
        crate::emit_message(&crate::syntax::format_message_with_expr(
          &format!(
            "{fname}::normal: Nonatomic expression expected at position {} in ",
            i + 1
          ),
          &unevaluated(),
          ".",
        ));
        return Err(unevaluated());
      }
    }
  }
  if let Some(err) = mismatched_head(fname, &heads, &unevaluated) {
    return Err(err);
  }
  let head = heads.first().and_then(|(_, h)| *h);
  Ok((slices, head, same_test))
}

/// The `::heads` complaint about the first subject whose head differs from
/// the first subject's, with the unevaluated call to return.
fn mismatched_head(
  fname: &str,
  heads: &[(usize, Option<&str>)],
  unevaluated: &dyn Fn() -> Expr,
) -> Option<Expr> {
  let (first_pos, first_head) = heads.first().copied()?;
  let (i, h) = heads.iter().skip(1).find(|(_, h)| *h != first_head)?;
  crate::emit_message(&format!(
    "{}::heads: Heads {} and {} at positions {} and {} are expected to be the same.",
    fname,
    h.unwrap_or("List"),
    first_head.unwrap_or("List"),
    i + 1,
    first_pos + 1
  ));
  Some(unevaluated())
}

/// Sort canonically. Union/Intersection/Complement follow Sort's canonical
/// order (which differs from Order for same-base powers and sums):
/// Union[{Pi}, {1/Pi}] = {Pi^(-1), Pi} even though Order[Pi, 1/Pi] = -1.
fn sort_canonical(items: &mut [Expr]) {
  crate::functions::list_helpers_ast::stable_sort_by(
    items,
    super::sorting::canonical_cmp,
  );
}

/// If every argument is an Association, return their `(key, value)` pair
/// slices; otherwise None. Used by the set operations, which on associations
/// operate on key->value pairs (Intersection/Complement) or key-merge (Union)
/// and return an association rather than a list.
fn all_association_pairs(lists: &[Expr]) -> Option<Vec<&[(Expr, Expr)]>> {
  if lists.is_empty() {
    return None;
  }
  let mut out = Vec::with_capacity(lists.len());
  for l in lists {
    match l {
      Expr::Association(pairs) => out.push(pairs.as_slice()),
      _ => return None,
    }
  }
  Some(out)
}

/// True if `pairs` contains a key->value pair structurally equal to (k, v).
fn pairs_contain(pairs: &[(Expr, Expr)], k: &Expr, v: &Expr) -> bool {
  let (ks, vs) = (expr_to_string(k), expr_to_string(v));
  pairs
    .iter()
    .any(|(k2, v2)| expr_to_string(k2) == ks && expr_to_string(v2) == vs)
}

/// Whether a machine real occurs anywhere in `e`: only then can two
/// differently spelled expressions still be `SameQ`.
fn contains_machine_real(e: &Expr) -> bool {
  match e {
    Expr::Real(_) => true,
    Expr::Integer(_) | Expr::String(_) | Expr::Identifier(_) => false,
    _ => crate::syntax::expr_children(e)
      .iter()
      .any(|c| contains_machine_real(c)),
  }
}

pub fn union_ast(lists: &[Expr]) -> Result<Expr, InterpreterError> {
  use std::collections::HashSet;

  // On associations, Union merges by key (the last association's value wins for
  // a shared key) preserving first-seen key order, and returns an association.
  if let Some(assocs) = all_association_pairs(lists) {
    use std::collections::HashMap;
    let mut order: Vec<String> = Vec::new();
    let mut map: HashMap<String, (Expr, Expr)> = HashMap::new();
    for pairs in &assocs {
      for (k, v) in *pairs {
        let ks = expr_to_string(k);
        if !map.contains_key(&ks) {
          order.push(ks.clone());
        }
        map.insert(ks, (k.clone(), v.clone()));
      }
    }
    let result: Vec<(Expr, Expr)> =
      order.iter().map(|ks| map[ks].clone()).collect();
    return Ok(Expr::Association(result));
  }

  let (slices, head, same_test) = match collect_set_subjects("Union", lists) {
    Ok(t) => t,
    Err(unevaluated) => return Ok(unevaluated),
  };
  let wrap = |v: Vec<Expr>| -> Expr {
    match head {
      Some(h) => call(h, v),
      None => Expr::List(v.into()),
    }
  };

  let mut result = Vec::new();

  if same_test.is_none() {
    let mut seen: HashSet<String> = HashSet::new();
    for items in &slices {
      for item in *items {
        let key_str = expr_to_string(item);
        if seen.insert(key_str) {
          result.push(item.clone());
        }
      }
    }
  } else {
    // Collect every element from every list, without plain
    // deduplication -- equivalence is decided later by SameTest.
    for items in &slices {
      result.extend(items.iter().cloned());
    }
  }

  // Union sorts its result in Mathematica
  sort_canonical(&mut result);

  // Distinct spellings can still be `SameQ`: machine reals one ulp apart
  // (`Norm` of two vectors of the same length can land on neighboring
  // floats) are one element. Sorting puts them side by side; each is
  // compared with the last element kept.
  if same_test.is_none() {
    result.dedup_by(|item, kept| {
      contains_machine_real(item)
        && contains_machine_real(kept)
        && crate::functions::boolean_ast::same_q_pair(kept, item)
    });
  }

  if let Some(test) = same_test {
    // Deduplicate by equivalence. Each sorted element is compared
    // against every already-kept representative; the first
    // representative that `test[item, rep]` is True for absorbs it.
    // The new candidate goes on the *left* of `test` to match
    // wolframscript: `Union[{1,2,3,4}, SameTest->Greater]` yields
    // `{1}` because `Greater[2,1]`, `Greater[3,1]`, `Greater[4,1]`
    // all hold, while `Less` keeps every element since
    // `Less[k, 1]` is False for every later `k`.
    let mut reps: Vec<Expr> = Vec::new();
    'outer: for item in result {
      for rep in &reps {
        let r = apply_func_to_two_args(test, &item, rep)?;
        if matches!(r, Expr::Identifier(ref s) if s == "True") {
          continue 'outer;
        }
      }
      reps.push(item);
    }
    return Ok(wrap(reps));
  }

  Ok(wrap(result))
}

/// AST-based Intersection: find common elements.
/// Report a set operation called with no arguments and return it unevaluated.
/// `Union[]` is the identity for the union and is legitimately `{}`, but an
/// intersection or a difference has no such starting point.
fn require_one_argument(
  name: &str,
  lists: &[Expr],
) -> Option<Result<Expr, InterpreterError>> {
  if !lists.is_empty() {
    return None;
  }
  crate::emit_message(&format!(
    "{name}::argm: {name} called with 0 arguments; 1 or more arguments are expected."
  ));
  Some(Ok(unevaluated(name, lists)))
}

pub fn intersection_ast(lists: &[Expr]) -> Result<Expr, InterpreterError> {
  if let Some(msg) = require_one_argument("Intersection", lists) {
    return msg;
  }

  // On associations, Intersection keeps the key->value pairs of the first
  // association that appear (as pairs) in every other association, in the first
  // association's order, and returns an association.
  if let Some(assocs) = all_association_pairs(lists) {
    let result: Vec<(Expr, Expr)> = assocs[0]
      .iter()
      .filter(|(k, v)| assocs[1..].iter().all(|p| pairs_contain(p, k, v)))
      .cloned()
      .collect();
    return Ok(Expr::Association(result));
  }

  // SameTest -> fn makes two elements "equal" iff `fn[a, b]` evaluates
  // to True. Matches wolframscript's
  // `Intersection[{1,2,3}, {2,3,4}, SameTest->Less]` → `{3}` (Less[1,2]
  // is True so 1 collapses with 2; Less[2,3] is True so 2 collapses with
  // 3; net result is whatever remains after pairwise SameTest dedup).
  let (slices, head, same_test) =
    match collect_set_subjects("Intersection", lists) {
      Ok(t) => t,
      Err(unevaluated) => return Ok(unevaluated),
    };
  let wrap = |v: Vec<Expr>| -> Expr {
    match head {
      Some(h) => call(h, v),
      None => Expr::List(v.into()),
    }
  };

  if let Some(test) = same_test {
    return Ok(wrap(intersection_with_same_test(&slices, test)));
  }

  use std::collections::HashSet;

  let Some(first_items) = slices.first() else {
    return Ok(wrap(Vec::new()));
  };

  let mut common: HashSet<String> =
    first_items.iter().map(expr_to_string).collect();

  // Intersect with each subsequent list
  for items in slices.iter().skip(1) {
    let list_set: HashSet<String> = items.iter().map(expr_to_string).collect();
    common = common.intersection(&list_set).cloned().collect();
  }

  // Collect matching elements and sort canonically (like Mathematica)
  let mut result: Vec<Expr> = first_items
    .iter()
    .filter(|item| common.contains(&expr_to_string(item)))
    .cloned()
    .collect();
  sort_canonical(&mut result);
  result.dedup_by(|a, b| expr_to_string(a) == expr_to_string(b));

  Ok(wrap(result))
}

/// Intersection with a custom SameTest function. Two elements `a` and `b`
/// from different lists count as equal iff `test[a, b]` evaluates to True.
/// Within the result, elements are deduplicated pairwise via the same
/// test. Element order in the result follows the first list.
fn intersection_with_same_test(
  slices: &[&[Expr]],
  test: &Expr,
) -> std::vec::Vec<Expr> {
  // The result comes out in canonical order, as without a SameTest.
  let mut first_items: Vec<Expr> = match slices.first() {
    Some(items) => items.to_vec(),
    None => return Vec::new(),
  };
  sort_canonical(&mut first_items);

  let test_eq = |a: &Expr, b: &Expr| -> bool {
    let call = call(
      "Apply",
      vec![test.clone(), Expr::List(vec![a.clone(), b.clone()].into())],
    );
    matches!(
      crate::evaluator::evaluate_expr_to_expr(&call).ok(),
      Some(Expr::Identifier(ref s)) if s == "True"
    )
  };

  // Filter first list down to elements that have a test-match in every
  // subsequent list.
  let mut filtered: Vec<Expr> = Vec::new();
  for item in &first_items {
    let keep = slices
      .iter()
      .skip(1)
      .all(|other| other.iter().any(|o| test_eq(item, o)));
    if keep {
      filtered.push(item.clone());
    }
  }

  // Pairwise dedup the result using the same test. Keep the LAST element
  // of each equivalence class so `{1,2,3}` with `Less` collapses left to
  // right and leaves `3` (Less[1,2] = True drops 1, Less[2,3] = True drops 2).
  let mut deduped: Vec<Expr> = Vec::new();
  for item in &filtered {
    let mut replaced = false;
    for existing in &mut deduped {
      if test_eq(existing, item) {
        *existing = item.clone();
        replaced = true;
        break;
      }
    }
    if !replaced {
      deduped.push(item.clone());
    }
  }

  deduped
}

/// AST-based Complement: elements in first list not in others.
pub fn complement_ast(lists: &[Expr]) -> Result<Expr, InterpreterError> {
  if let Some(msg) = require_one_argument("Complement", lists) {
    return msg;
  }

  // On associations, Complement keeps the first association's key->value pairs
  // that appear (as pairs) in none of the other associations, in the first
  // association's order, and returns an association.
  if let Some(assocs) = all_association_pairs(lists) {
    let result: Vec<(Expr, Expr)> = assocs[0]
      .iter()
      .filter(|(k, v)| !assocs[1..].iter().any(|p| pairs_contain(p, k, v)))
      .cloned()
      .collect();
    return Ok(Expr::Association(result));
  }

  use std::collections::HashSet;

  let (slices, head, same_test) =
    match collect_set_subjects("Complement", lists) {
      Ok(t) => t,
      Err(unevaluated) => return Ok(unevaluated),
    };

  if let Some(test) = same_test {
    let result = complement_with_same_test(&slices, test)?;
    return Ok(match head {
      Some(name) => call(name, result),
      None => Expr::List(result.into()),
    });
  }

  let Some(first_items) = slices.first() else {
    return Ok(Expr::List(vec![].into()));
  };

  // Get elements to exclude from all lists after the first
  let mut exclude: HashSet<String> = HashSet::new();
  for items in slices.iter().skip(1) {
    for item in *items {
      exclude.insert(expr_to_string(item));
    }
  }

  // Filter first list, also remove duplicates and sort canonically.
  // (Accent collation — å/ä/ö after z — lives in wolfram_string_order,
  // so `Complement[Alphabet["Swedish"], Alphabet["English"]]` lands on
  // `{å, ä, ö}` rather than the codepoint-sorted `{ä, å, ö}`.)
  let mut seen = HashSet::new();
  let mut result: Vec<Expr> = first_items
    .iter()
    .filter(|item| {
      let s = expr_to_string(item);
      !exclude.contains(&s) && seen.insert(s)
    })
    .cloned()
    .collect();
  sort_canonical(&mut result);

  match head {
    Some(name) => Ok(call(name, result)),
    None => Ok(Expr::List(result.into())),
  }
}

/// Complement with a custom SameTest: keep the elements of the first list
/// that have no test-match in any later list, sort canonically, and
/// deduplicate with the candidate on the left of the test (like Union).
fn complement_with_same_test(
  slices: &[&[Expr]],
  test: &Expr,
) -> Result<Vec<Expr>, InterpreterError> {
  let Some(first_items) = slices.first() else {
    return Ok(Vec::new());
  };
  let mut kept: Vec<Expr> = Vec::new();
  'items: for item in *first_items {
    for other in slices.iter().skip(1) {
      for o in *other {
        let r = apply_func_to_two_args(test, item, o)?;
        if matches!(r, Expr::Identifier(ref s) if s == "True") {
          continue 'items;
        }
      }
    }
    kept.push(item.clone());
  }
  sort_canonical(&mut kept);
  let mut reps: Vec<Expr> = Vec::new();
  'dedup: for item in kept {
    for rep in &reps {
      let r = apply_func_to_two_args(test, &item, rep)?;
      if matches!(r, Expr::Identifier(ref s) if s == "True") {
        continue 'dedup;
      }
    }
    reps.push(item);
  }
  Ok(reps)
}

/// AST-based DeleteElements: multiset difference with multiplicity control.
///
/// - `DeleteElements[list, {e1, e2, …}]` removes all instances of each `ei`.
/// - `DeleteElements[list, n -> {e1, …}]` removes up to `n` instances of each.
/// - `DeleteElements[list, {n1, …} -> {e1, …}]` removes up to `ni` of each `ei`.
///
/// Matching uses SameQ semantics (so `1.` ≠ `1`); order and duplicates of the
/// surviving elements are preserved, and the head of the first argument is
/// retained (e.g. `f[a, b, a]`).
pub fn delete_elements_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  use std::collections::HashMap;

  let unevaluated = || unevaluated("DeleteElements", args);

  // Subject must be a List or a general expression with a head.
  let (items, head): (&[Expr], Option<&str>) = match &args[0] {
    Expr::List(it) => (it, None),
    Expr::FunctionCall { name, args: it } => (it, Some(name.as_str())),
    _ => return Ok(unevaluated()),
  };

  // Split spec into a multiplicity part and an element-list part.
  let (mult_expr, elems_expr): (Option<&Expr>, &Expr) = match &args[1] {
    Expr::Rule {
      pattern,
      replacement,
    } => (Some(pattern), replacement),
    other => (None, other),
  };

  // The element part must be a list; otherwise emit DeleteElements::invl and
  // return the canonicalized `Infinity -> arg` form wolframscript produces.
  let Expr::List(elems) = elems_expr else {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      "DeleteElements::invl: The argument ",
      elems_expr,
      " is not a list.",
    ));
    let rhs = match mult_expr {
      Some(m) => m.clone(),
      None => id_expr("Infinity"),
    };
    return Ok(call(
      "DeleteElements",
      vec![args[0].clone(), rule_expr(rhs, elems_expr.clone())],
    ));
  };

  // Resolve per-element budgets.
  let is_infinity = |e: &Expr| matches!(e, Expr::Identifier(s) | Expr::Constant(s) if s == "Infinity");
  // A positive machine integer, or None for anything invalid.
  let pos_int = |e: &Expr| -> Option<usize> {
    match e {
      Expr::Integer(n) if *n > 0 => Some(*n as usize),
      _ => None,
    }
  };
  let ilsmp = |bad: &Expr| {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      "DeleteElements::ilsmp: Single or list of positive machine-sized integers expected at position 1 of ",
      bad,
      ".",
    ));
  };

  let budgets: Vec<usize> = match mult_expr {
    None => vec![usize::MAX; elems.len()],
    Some(m) if is_infinity(m) => vec![usize::MAX; elems.len()],
    Some(Expr::List(ns)) => {
      let mut out = Vec::with_capacity(ns.len());
      for n in ns {
        if let Some(v) = pos_int(n) {
          out.push(v);
        } else {
          ilsmp(n);
          return Ok(unevaluated());
        }
      }
      // A multiplicity list pairs with the element list by index.
      if out.len() != elems.len() {
        return Ok(unevaluated());
      }
      out
    }
    Some(m) => {
      if let Some(v) = pos_int(m) {
        vec![v; elems.len()]
      } else {
        ilsmp(m);
        return Ok(unevaluated());
      }
    }
  };

  // Map each element (by SameQ string key) to its remaining removal budget.
  let mut remaining: HashMap<String, usize> = HashMap::new();
  for (e, b) in elems.iter().zip(budgets.iter()) {
    let key = expr_to_string(e);
    let slot = remaining.entry(key).or_insert(0);
    *slot = slot.saturating_add(*b);
  }

  let result: Vec<Expr> = items
    .iter()
    .filter(|item| {
      let key = expr_to_string(item);
      if let Some(b) = remaining.get_mut(&key)
        && *b > 0
      {
        *b -= 1;
        return false; // delete this instance
      }
      true
    })
    .cloned()
    .collect();

  Ok(match head {
    Some(name) => call(name, result),
    None => Expr::List(result.into()),
  })
}

/// AST-based DeleteDuplicatesBy: remove duplicates by key function.
pub fn delete_duplicates_by_ast(
  list: &Expr,
  func: &Expr,
) -> Result<Expr, InterpreterError> {
  use std::collections::HashSet;
  let mut seen: HashSet<String> = HashSet::new();
  let mut is_new = |item: &Expr| -> Result<bool, InterpreterError> {
    Ok(seen.insert(expr_to_string(&apply_func_ast(func, item)?)))
  };
  // An association is thinned by its values.
  if let Expr::Association(pairs) = list {
    let mut kept = Vec::new();
    for (key, value) in pairs {
      if is_new(value)? {
        kept.push((key.clone(), value.clone()));
      }
    }
    return Ok(Expr::Association(kept));
  }
  let Some(items) = expr_children(list) else {
    let held = call("DeleteDuplicatesBy", vec![list.clone(), func.clone()]);
    crate::emit_message(&crate::syntax::format_message_with_expr(
      "DeleteDuplicatesBy::normal: Nonatomic expression expected at position \
       1 in ",
      &held,
      ".",
    ));
    return Ok(held);
  };
  let mut result = Vec::new();
  for item in &items {
    if is_new(item)? {
      result.push(item.clone());
    }
  }
  if matches!(list, Expr::List(_)) {
    return Ok(Expr::List(result.into()));
  }
  // Any normal expression keeps its head (`f[1, 1]` becomes `f[1]`).
  if result.len() == items.len() {
    return Ok(list.clone());
  }
  let head = crate::evaluator::evaluate_function_call_ast(
    "Head",
    std::slice::from_ref(list),
  )?;
  match &head {
    Expr::Identifier(h) => {
      crate::evaluator::evaluate_function_call_ast(h, &result)
    }
    _ => crate::evaluator::evaluate_expr_to_expr(&Expr::CurriedCall {
      func: Box::new(head.clone()),
      args: result,
    }),
  }
}

/// `DeleteAdjacentDuplicates[list]` keeps the first element of each run of
/// identical elements. `DeleteAdjacentDuplicates[list, test]` decides what
/// counts as a run by applying `test` to consecutive elements — the same
/// grouping `Split[list, test]` makes, keeping each run's first element. On
/// an association the runs are formed from the values and the first key of
/// each run is kept.
pub fn delete_adjacent_duplicates_ast(
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  if args.is_empty() || args.len() > 2 {
    return Err(InterpreterError::EvaluationError(
      "DeleteAdjacentDuplicates expects 1 or 2 arguments".into(),
    ));
  }
  let test = args.get(1);
  // True when `b` continues the run `a` starts.
  let same = |a: &Expr, b: &Expr| -> Result<bool, InterpreterError> {
    match test {
      None => Ok(expr_to_string(a) == expr_to_string(b)),
      Some(t) => {
        let r = apply_func_to_two_args(t, a, b)?;
        Ok(matches!(&r, Expr::Identifier(s) if s == "True"))
      }
    }
  };
  // Indices of the elements that start a run.
  let run_starts = |values: &[Expr]| -> Result<Vec<usize>, InterpreterError> {
    let mut keep = Vec::new();
    for (i, v) in values.iter().enumerate() {
      if i == 0 || !same(&values[i - 1], v)? {
        keep.push(i);
      }
    }
    Ok(keep)
  };

  match &args[0] {
    Expr::List(items) => {
      let keep = run_starts(items)?;
      Ok(Expr::List(
        keep.into_iter().map(|i| items[i].clone()).collect(),
      ))
    }
    Expr::Association(pairs) => {
      let values: Vec<Expr> = pairs.iter().map(|(_, v)| v.clone()).collect();
      let keep = run_starts(&values)?;
      Ok(Expr::Association(
        keep.into_iter().map(|i| pairs[i].clone()).collect(),
      ))
    }
    // Any other nonatomic expression keeps its head.
    Expr::FunctionCall { name, args: items }
      if !crate::functions::list_helpers_ast::sorting::is_atomic_arg(
        &args[0],
      ) =>
    {
      let keep = run_starts(items)?;
      Ok(Expr::FunctionCall {
        name: name.clone(),
        args: keep.into_iter().map(|i| items[i].clone()).collect(),
      })
    }
    _ => Ok(unevaluated("DeleteAdjacentDuplicates", args)),
  }
}

/// Commonest[list] - returns the most common element(s)
/// Commonest[list, n] - returns the n most common elements
pub fn commonest_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.is_empty() || args.len() > 2 {
    return Err(InterpreterError::EvaluationError(
      "Commonest expects 1 or 2 arguments".into(),
    ));
  }
  // A SparseArray argument is handled via its dense form.
  if let Some(dense) = super::densify_sparse_array(&args[0]) {
    let mut new_args = args.to_vec();
    new_args[0] = dense;
    return commonest_ast(&new_args);
  }
  let Expr::List(items) = &args[0] else {
    crate::emit_message(
      "Commonest::arg1: The first argument is expected to be a list.",
    );
    return Ok(unevaluated("Commonest", args));
  };

  // Asking for more elements than there are distinct ones returns them all
  // with Commonest::dstlms (an `UpTo` asks for at most that many).
  if let Some(Expr::Integer(n)) = args.get(1)
    && *n >= 0
  {
    let mut seen = std::collections::HashSet::new();
    let distinct = items
      .iter()
      .filter(|e| seen.insert(expr_to_string(e)))
      .count();
    if *n as usize > distinct {
      crate::emit_message(&format!(
        "Commonest::dstlms: The requested number of elements {n} is greater \
         than the number of distinct elements {distinct}. Only {distinct} \
         elements will be returned."
      ));
    }
  }

  if items.is_empty() {
    return Ok(Expr::List(vec![].into()));
  }

  // Default form Commonest[list] is equivalent to picking the single
  // most common count tier (all elements tied at the maximum count).
  let mut tier_mode = false;
  let n = if args.len() == 2 {
    match &args[1] {
      Expr::Integer(n) if *n >= 0 => *n as usize,
      // UpTo[n] caps at min(n, distinct_count).
      Expr::FunctionCall { name, args: a }
        if name == "UpTo" && a.len() == 1 =>
      {
        match &a[0] {
          Expr::Integer(n) if *n >= 0 => *n as usize,
          _ => {
            return Ok(unevaluated("Commonest", args));
          }
        }
      }
      other => {
        crate::emit_message(&crate::syntax::format_message_pieces(&[
          crate::syntax::MessagePiece::Text(
            "Commonest::arg2: The second argument ".to_string(),
          ),
          crate::syntax::MessagePiece::Expr(other),
          crate::syntax::MessagePiece::Text(
            " is expected to be a non-negative integer.".to_string(),
          ),
        ]));
        return Ok(unevaluated("Commonest", args));
      }
    }
  } else {
    tier_mode = true;
    usize::MAX
  };

  // Count occurrences, recording first-appearance index for stable ordering.
  // counts: Vec<(key, item, count, first_appearance)>
  // A hash index keeps this linear for lists with many distinct elements.
  let mut counts: Vec<(String, &Expr, usize, usize)> = Vec::new();
  let mut index: std::collections::HashMap<String, usize> =
    std::collections::HashMap::new();
  for (idx, item) in items.iter().enumerate() {
    let key = expr_to_string(item);
    if let Some(&slot) = index.get(&key) {
      counts[slot].2 += 1;
    } else {
      index.insert(key.clone(), counts.len());
      counts.push((key, item, 1, idx));
    }
  }

  // Sort by (-count, first_appearance) so the highest-count elements come
  // first and ties break by where they first appeared in the input.
  let mut ranked = counts.clone();
  ranked.sort_by(|a, b| b.2.cmp(&a.2).then(a.3.cmp(&b.3)));

  // Default form returns just the top count tier.
  let limit = if tier_mode {
    let max_count = ranked.first().map_or(0, |t| t.2);
    ranked.iter().take_while(|t| t.2 == max_count).count()
  } else {
    n.min(ranked.len())
  };

  // Mark the top `limit` elements (by first-appearance index) as chosen,
  // then emit them in input order.
  let mut chosen: std::collections::HashSet<usize> =
    std::collections::HashSet::new();
  for (_, _, _, fa) in ranked.iter().take(limit) {
    chosen.insert(*fa);
  }
  let mut result: Vec<Expr> = counts
    .iter()
    .filter(|(_, _, _, fa)| chosen.contains(fa))
    .map(|(_, item, _, _)| (*item).clone())
    .collect();
  // `counts` was already built in first-appearance order, so `result`
  // is too — but we kept the iteration explicit for clarity.
  let _ = &mut result; // satisfy clippy if ever flipped
  Ok(Expr::List(result.into()))
}

/// AST-based UniqueElements: for a list of lists, give the elements that are
/// unique to each list (i.e. appear in that list but in none of the others).
///
/// `UniqueElements[{l1, l2, …}]` returns `{u1, u2, …}` where `ui` holds the
/// elements of `li` that do not appear in any `lj` (`j != i`). Within each
/// `ui`, elements keep their first-appearance order and duplicates are removed
/// (multiplicity is not preserved). Each list's own head is preserved.
///
/// `UniqueElements[lists, test]` uses `test[a, b]` to decide whether two
/// elements are equivalent, replacing the default SameQ comparison.
pub fn unique_elements_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let unevaluated = || unevaluated("UniqueElements", args);

  // The sole subject is a list of lists; an atom in its place, or among
  // its elements, is notnorm.
  let notnorm = |atom: &Expr| {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      "UniqueElements::notnorm: Argument ",
      atom,
      " must be a nonatomic expression.",
    ));
    Ok(unevaluated())
  };
  let Expr::List(lists) = &args[0] else {
    return Ok(unevaluated());
  };
  if let Some(atom) = lists
    .iter()
    .find(|l| crate::functions::list_helpers_ast::sorting::is_atomic_arg(l))
  {
    return notnorm(atom);
  }
  let test = args.get(1);

  // Extract the elements and preserved head of each inner list. The inner
  // lists need not have `List` as their head.
  let mut slices: Vec<(&[Expr], Option<&str>)> =
    Vec::with_capacity(lists.len());
  for l in lists {
    match l {
      Expr::List(items) => slices.push((items.as_slice(), None)),
      Expr::FunctionCall { name, args: a } => {
        slices.push((a.as_slice(), Some(name.as_str())));
      }
      _ => return Ok(unevaluated()),
    }
  }

  let wrap = |items: Vec<Expr>, head: Option<&str>| -> Expr {
    match head {
      Some(h) => call(h, items),
      None => Expr::List(items.into()),
    }
  };

  match test {
    None => {
      use std::collections::HashSet;
      // Precompute the set of keys present in each list.
      let key_sets: Vec<HashSet<String>> = slices
        .iter()
        .map(|(items, _)| items.iter().map(expr_to_string).collect())
        .collect();

      let mut result = Vec::with_capacity(slices.len());
      for (i, (items, head)) in slices.iter().enumerate() {
        let mut seen: HashSet<String> = HashSet::new();
        let mut unique = Vec::new();
        for item in *items {
          let key = expr_to_string(item);
          let in_other = key_sets
            .iter()
            .enumerate()
            .any(|(j, ks)| j != i && ks.contains(&key));
          if !in_other && seen.insert(key) {
            unique.push(item.clone());
          }
        }
        result.push(wrap(unique, *head));
      }
      Ok(Expr::List(result.into()))
    }
    Some(test_fn) => {
      let mut result = Vec::with_capacity(slices.len());
      for (i, (items, head)) in slices.iter().enumerate() {
        let mut unique: Vec<Expr> = Vec::new();
        for item in *items {
          // Skip if equivalent to any element of another list.
          let mut in_other = false;
          'others: for (j, (other, _)) in slices.iter().enumerate() {
            if j == i {
              continue;
            }
            for o in *other {
              let r = apply_func_to_two_args(test_fn, item, o)?;
              if matches!(r, Expr::Identifier(ref s) if s == "True") {
                in_other = true;
                break 'others;
              }
            }
          }
          if in_other {
            continue;
          }
          // Skip if equivalent to an already-kept element (dedup within ui).
          let mut dup = false;
          for kept in &unique {
            let r = apply_func_to_two_args(test_fn, item, kept)?;
            if matches!(r, Expr::Identifier(ref s) if s == "True") {
              dup = true;
              break;
            }
          }
          if !dup {
            unique.push(item.clone());
          }
        }
        result.push(wrap(unique, *head));
      }
      Ok(Expr::List(result.into()))
    }
  }
}

/// AST-based SymmetricDifference: elements in an odd number of the input lists.
/// Result is sorted and deduplicated.
pub fn symmetric_difference_ast(
  lists: &[Expr],
) -> Result<Expr, InterpreterError> {
  use std::collections::HashMap;

  if lists.is_empty() {
    return Ok(Expr::List(vec![].into()));
  }
  // Every argument (but a trailing option) must be an expression with
  // elements.
  // (An infinity is a DirectedInfinity call, not an atom.)
  if let Some(atom) = lists.iter().find(|l| {
    !matches!(l, Expr::Rule { .. })
      && crate::functions::expr_form::infinity_children(l).is_none()
      && crate::functions::list_helpers_ast::sorting::is_atomic_arg(l)
  }) {
    crate::emit_message(&crate::syntax::format_message_pieces(&[
      crate::syntax::MessagePiece::Text(
        "SymmetricDifference::notnorm: Argument ".to_string(),
      ),
      crate::syntax::MessagePiece::Expr(atom),
      crate::syntax::MessagePiece::Text(
        " must be a nonatomic expression.".to_string(),
      ),
    ]));
    return Ok(unevaluated("SymmetricDifference", lists));
  }
  // A lone expression under another head than List comes back as it is.
  if let [single] = lists
    && !matches!(single, Expr::List(_))
  {
    return Ok(single.clone());
  }

  // Expressions with one common head other than List: work on their
  // elements as lists and give the result that head.
  if let Some(Expr::FunctionCall { name: head, .. }) = lists.first()
    && lists.iter().all(|l| {
      matches!(l, Expr::FunctionCall { name, .. } if name == head)
        && !crate::functions::list_helpers_ast::sorting::is_atomic_arg(l)
    })
  {
    let as_lists: Vec<Expr> = lists
      .iter()
      .map(|l| match l {
        Expr::FunctionCall { args, .. } => Expr::List(args.clone()),
        other => other.clone(),
      })
      .collect();
    let result = symmetric_difference_ast(&as_lists)?;
    return Ok(match &result {
      Expr::List(items) => Expr::FunctionCall {
        name: head.clone(),
        args: items.clone(),
      },
      _ => unevaluated("SymmetricDifference", lists),
    });
  }

  // Otherwise every subject (but a trailing option) shares one head:
  // `SymmetricDifference[{1}, f[1]]` names List and f.
  let head_of = |e: &Expr| -> Option<String> {
    match e {
      Expr::List(_) => Some("List".to_string()),
      Expr::Rule { .. } | Expr::RuleDelayed { .. } => None,
      Expr::FunctionCall { name, .. } => Some(name.clone()),
      _ if crate::functions::expr_form::infinity_children(e).is_some() => {
        Some("DirectedInfinity".to_string())
      }
      _ => None,
    }
  };
  let heads: Vec<(usize, String)> = lists
    .iter()
    .enumerate()
    .filter_map(|(i, l)| head_of(l).map(|h| (i, h)))
    .collect();
  if let Some((first_pos, first_head)) = heads.first()
    && let Some((i, h)) = heads.iter().skip(1).find(|(_, h)| h != first_head)
  {
    crate::emit_message(&format!(
      "SymmetricDifference::heads: Heads {first_head} and {h} at positions \
       {} and {} are expected to be the same.",
      first_pos + 1,
      i + 1
    ));
    return Ok(unevaluated("SymmetricDifference", lists));
  }

  // A trailing `SameTest -> f` decides which elements are the same: keep
  // the elements that f matches in an odd number of the lists.
  if let Some(Expr::Rule {
    pattern,
    replacement,
  }) = lists.last()
    && matches!(pattern.as_ref(), Expr::Identifier(n) if n == "SameTest")
  {
    let test = replacement.as_ref();
    let lists = &lists[..lists.len() - 1];
    let mut slices: Vec<&[Expr]> = Vec::with_capacity(lists.len());
    for l in lists {
      let Expr::List(items) = l else {
        return Ok(unevaluated("SymmetricDifference", lists));
      };
      slices.push(items);
    }
    let same = |a: &Expr, b: &Expr| -> Result<bool, InterpreterError> {
      Ok(matches!(
        apply_func_to_two_args(test, a, b)?,
        Expr::Identifier(ref s) if s == "True"
      ))
    };
    let mut kept: Vec<Expr> = Vec::new();
    for (k, items) in slices.iter().enumerate() {
      for item in *items {
        let mut count = 1;
        for (m, other) in slices.iter().enumerate() {
          if m == k {
            continue;
          }
          for o in *other {
            if same(item, o)? {
              count += 1;
              break;
            }
          }
        }
        if count % 2 == 1 {
          kept.push(item.clone());
        }
      }
    }
    sort_canonical(&mut kept);
    let mut reps: Vec<Expr> = Vec::new();
    'dedup: for item in kept {
      for rep in &reps {
        if same(&item, rep)? {
          continue 'dedup;
        }
      }
      reps.push(item);
    }
    return Ok(Expr::List(reps.into()));
  }

  // Count how many lists contain each element (dedup within each list)
  let mut membership_count: HashMap<String, (usize, Expr)> = HashMap::new();

  for list in lists {
    let Expr::List(items) = list else {
      return Ok(unevaluated("SymmetricDifference", lists));
    };

    // Deduplicate within this list
    let mut seen_in_list = std::collections::HashSet::new();
    for item in items {
      let key = expr_to_string(item);
      if seen_in_list.insert(key.clone()) {
        membership_count
          .entry(key)
          .and_modify(|(count, _)| *count += 1)
          .or_insert((1, item.clone()));
      }
    }
  }

  // Keep elements that appear in an odd number of lists
  let mut result: Vec<Expr> = membership_count
    .into_values()
    .filter(|(count, _)| count % 2 == 1)
    .map(|(_, expr)| expr)
    .collect();

  // Sort canonically (matching Complement/Union behavior)
  result.sort_by_key(expr_to_string);

  Ok(Expr::List(result.into()))
}
