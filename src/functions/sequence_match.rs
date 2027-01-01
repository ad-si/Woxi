//! `SequenceCases`, `SequenceCount`, `SequencePosition`, `SequenceReplace` and
//! `SequenceSplit`: the runs of consecutive elements that match a pattern.
//!
//! All five go through [`matches_in`], so they agree on what matches.

use crate::InterpreterError;
use crate::evaluator::pattern_matching::{
  contains_pattern, instantiate_replacement, match_pattern,
};
use crate::functions::string_ast::{Overlaps, parse_overlaps_option};
use crate::helpers::*;
use crate::syntax::{
  Expr, MessagePiece, expr_to_string, format_message_pieces,
};

/// A pattern for a run, taken as a list, and what a match turns into.
struct SequenceRule<'a> {
  pattern: &'a Expr,
  replacement: Option<&'a Expr>,
}

struct SequenceMatch {
  start: usize,
  len: usize,
  /// The value of the rule's right side, if it has one.
  value: Option<Expr>,
}

/// The two sides of a rule.
fn as_rule(e: &Expr) -> Option<(&Expr, &Expr)> {
  match e {
    Expr::Rule {
      pattern,
      replacement,
    }
    | Expr::RuleDelayed {
      pattern,
      replacement,
    } => Some((pattern, replacement)),
    Expr::FunctionCall { name, args }
      if matches!(name.as_str(), "Rule" | "RuleDelayed") && args.len() == 2 =>
    {
      Some((&args[0], &args[1]))
    }
    _ => None,
  }
}

/// The pattern inside a name (`x : p`) and conditions (`p /; test`).
fn unwrapped(mut pattern: &Expr) -> &Expr {
  loop {
    match pattern {
      Expr::FunctionCall { name, args }
        if name == "Pattern" && args.len() == 2 =>
      {
        pattern = &args[1];
      }
      Expr::FunctionCall { name, args }
        if name == "Condition" && args.len() == 2 =>
      {
        pattern = &args[0];
      }
      _ => return pattern,
    }
  }
}

fn alternatives(pattern: &Expr) -> Option<Vec<&Expr>> {
  match pattern {
    Expr::FunctionCall { name, args } if name == "Alternatives" => {
      Some(args.iter().collect())
    }
    Expr::BinaryOp {
      op: crate::syntax::BinaryOperator::Alternatives,
      left,
      right,
    } => {
      let side = |e| alternatives(e).unwrap_or_else(|| vec![e]);
      Some(side(left).into_iter().chain(side(right)).collect())
    }
    _ => None,
  }
}

/// Whether a list can match at all: it is one, or has a pattern in it.
fn may_match_a_list(pattern: &Expr) -> bool {
  let inner = unwrapped(pattern);
  matches!(inner, Expr::List(_))
    || contains_pattern(inner)
    || alternatives(inner).is_some()
}

/// The fewest and most list elements an element of a list pattern takes.
fn element_lengths(element: &Expr) -> (usize, usize) {
  const MANY: usize = usize::MAX;
  match element {
    Expr::Pattern { blank_type, .. } | Expr::PatternTest { blank_type, .. } => {
      match blank_type {
        3 => (0, MANY),
        2 => (1, MANY),
        _ => (1, 1),
      }
    }
    Expr::PatternOptional { .. } => (0, 1),
    Expr::FunctionCall { name, args } => match name.as_str() {
      "BlankSequence" => (1, MANY),
      "BlankNullSequence" => (0, MANY),
      "Repeated" | "RepeatedNull" | "PatternSequence" | "OptionsPattern"
      | "Alternatives" => (0, MANY),
      "Optional" => (0, 1),
      "Shortest" | "Longest" | "HoldPattern" if !args.is_empty() => {
        element_lengths(&args[0])
      }
      "Pattern" | "Condition" | "PatternTest" => {
        element_lengths(&args[usize::from(name == "Pattern").min(args.len())])
      }
      _ => (1, 1),
    },
    _ => (1, 1),
  }
}

/// The lengths of the runs the pattern may match.
fn run_lengths(pattern: &Expr) -> (usize, usize) {
  let inner = unwrapped(pattern);
  if let Expr::List(items) = inner {
    return items
      .iter()
      .map(element_lengths)
      .fold((0, 0), |a, b| (a.0 + b.0, a.1.saturating_add(b.1)));
  }
  match alternatives(inner) {
    Some(options) => options
      .into_iter()
      .map(run_lengths)
      .reduce(|a, b| (a.0.min(b.0), a.1.max(b.1)))
      .unwrap_or((0, usize::MAX)),
    None => (0, usize::MAX),
  }
}

/// Whether the shortest match at a position is wanted: `{Shortest[x__]}`.
fn prefers_short(pattern: &Expr) -> bool {
  matches!(unwrapped(pattern), Expr::List(items)
  if items.iter().map(|e| (e, element_lengths(e)))
    .find(|(_, (min, max))| min != max)
    .is_some_and(|(e, _)| {
      matches!(e, Expr::FunctionCall { name, .. } if name == "Shortest")
    }))
}

/// The number of ways in which the blanks of a list of patterns share a run.
fn ways_to_match(run: &[Expr], pattern: &Expr) -> usize {
  let Expr::List(items) = pattern else {
    return 1;
  };
  let open = items
    .iter()
    .filter(|e| {
      let (min, max) = element_lengths(e);
      min != max
    })
    .count();
  if open < 2 {
    return 1;
  }
  let count = crate::quietly(|| {
    crate::evaluator::evaluate_expr_to_expr(&call1(
      "Length",
      call(
        "ReplaceList",
        vec![
          Expr::List(run.to_vec().into()),
          rule_expr(pattern.clone(), Expr::Integer(1)),
        ],
      ),
    ))
  });
  match count {
    Ok(Expr::Integer(n)) if n > 1 => n as usize,
    _ => 1,
  }
}

/// The matches of the rules in `list`, at most `limit`. At each position the
/// rules are tried in order, and longer runs before shorter ones.
fn matches_in(
  list: &[Expr],
  rules: &[SequenceRule],
  mode: Overlaps,
  limit: usize,
) -> Result<Vec<SequenceMatch>, InterpreterError> {
  let mut found = Vec::new();
  // `{}` on its own matches nowhere.
  let rules: Vec<_> = rules
    .iter()
    .filter(|r| !matches!(unwrapped(r.pattern), Expr::List(l) if l.is_empty()))
    .map(|r| {
      let literal = match r.pattern {
        Expr::List(items) if !items.iter().any(contains_pattern) => {
          Some(items.iter().map(expr_to_string).collect::<Vec<_>>())
        }
        _ => None,
      };
      (r, run_lengths(r.pattern), prefers_short(r.pattern), literal)
    })
    .collect();
  let mut start = 0;
  // The end of the last match that took an element: an empty run right after
  // it does not count.
  let mut last_end = None;
  while start <= list.len() && found.len() < limit {
    let mut next = start + 1;
    'rules: for (rule, (min, max), short, literal) in &rules {
      let max = (*max).min(list.len() - start);
      if *min > max {
        continue;
      }
      for step in 0..=max - min {
        let len = if *short { min + step } else { max - step };
        if len == 0 && last_end == Some(start) && !mode.overlapping() {
          continue;
        }
        let run = &list[start..start + len];
        let bindings = match literal {
          Some(literal) => run
            .iter()
            .zip(literal)
            .all(|(e, l)| expr_to_string(e) == *l)
            .then(Vec::new),
          None => match_pattern(&Expr::List(run.to_vec().into()), rule.pattern),
        };
        let Some(bindings) = bindings else {
          continue;
        };
        let value = match rule.replacement {
          Some(replacement) => {
            match instantiate_replacement(replacement, &bindings)? {
              Some(value) => {
                Some(crate::evaluator::evaluate_expr_to_expr(&value)?)
              }
              // A condition on the right side failed: no match.
              None => continue,
            }
          }
          None => None,
        };
        // Every way in which the parts share the run counts.
        if mode == Overlaps::All
          && let Some(replacement) = rule.replacement
          && ways_to_match(run, rule.pattern) > 1
        {
          let all = crate::evaluator::evaluate_function_call_ast(
            "ReplaceList",
            &[
              Expr::List(run.to_vec().into()),
              Expr::RuleDelayed {
                pattern: Box::new(rule.pattern.clone()),
                replacement: Box::new(replacement.clone()),
              },
            ],
          )?;
          if let Expr::List(values) = &all {
            for value in values.iter().rev() {
              found.push(SequenceMatch {
                start,
                len,
                value: Some(value.clone()),
              });
              if found.len() >= limit {
                return Ok(found);
              }
            }
            continue;
          }
        }
        let ways = if mode == Overlaps::All && value.is_none() {
          ways_to_match(run, rule.pattern)
        } else {
          1
        };
        for _ in 1..ways {
          found.push(SequenceMatch {
            start,
            len,
            value: None,
          });
          if found.len() >= limit {
            return Ok(found);
          }
        }
        found.push(SequenceMatch { start, len, value });
        if found.len() >= limit {
          return Ok(found);
        }
        if mode == Overlaps::All {
          continue;
        }
        if mode == Overlaps::No && len > 0 {
          next = start + len;
          last_end = Some(next);
        }
        break 'rules;
      }
    }
    start = next;
  }
  Ok(found)
}

/// `value` as elements of the list it is put into.
fn push_spliced(value: Expr, into: &mut Vec<Expr>) {
  match value {
    Expr::Identifier(ref s) if s == "Nothing" => {}
    Expr::FunctionCall { ref name, ref args } if name == "Sequence" => {
      into.extend(args.iter().cloned());
    }
    value => into.push(value),
  }
}

/// Report `text`, where `call` is followed by a period, and give the call back.
fn refuse(text: String, call: Expr) -> Expr {
  crate::emit_message(&format_message_pieces(&[
    MessagePiece::Text(text),
    MessagePiece::Expr(&call),
    MessagePiece::Text(".".to_string()),
  ]));
  call
}

fn refuse_pattern(name: &str, args: &[Expr]) -> Expr {
  refuse(
    format!(
      "{name}::lstpat: List or pattern matching a list expected at position 2 \
       in "
    ),
    unevaluated(name, args),
  )
}

fn refuse_subject(name: &str, args: &[Expr]) -> Expr {
  refuse(
    format!("{name}::list: List expected at position 1 in "),
    unevaluated(name, args),
  )
}

/// The count limit at position 3, and the options after it.
fn limit_and_options<'a>(
  name: &str,
  args: &'a [Expr],
) -> Result<(usize, &'a [Expr]), Expr> {
  let is_option = |e: &Expr| as_rule(e).is_some() || matches!(e, Expr::List(_));
  match args.get(2) {
    None => Ok((usize::MAX, &[])),
    Some(Expr::Integer(n)) if *n >= 0 => Ok((*n as usize, &args[3..])),
    Some(Expr::Identifier(s)) if s == "Infinity" => {
      Ok((usize::MAX, &args[3..]))
    }
    Some(option) if is_option(option) => Ok((usize::MAX, &args[2..])),
    Some(_) => Err(refuse(
      format!(
        "{name}::innf: Non-negative integer or Infinity expected at \
         position 3 in "
      ),
      unevaluated(name, args),
    )),
  }
}

/// `SequenceCases[list, pattern, n, Overlaps -> …]`, where the pattern may be
/// the left side of a rule.
pub fn sequence_cases_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  const NAME: &str = "SequenceCases";
  let Expr::List(list) = &args[0] else {
    return Ok(refuse_subject(NAME, args));
  };
  let (pattern, replacement) = match as_rule(&args[1]) {
    Some((pattern, replacement)) => (pattern, Some(replacement)),
    None => (&args[1], None),
  };
  if !may_match_a_list(pattern) {
    return Ok(refuse_pattern(NAME, args));
  }
  let (limit, options) = match limit_and_options(NAME, args) {
    Ok(parsed) => parsed,
    Err(refused) => return Ok(refused),
  };
  let rule = SequenceRule {
    pattern,
    replacement,
  };
  let mode = parse_overlaps_option(options, Overlaps::No);
  let mut cases = Vec::new();
  for m in matches_in(list, &[rule], mode, limit)? {
    match m.value {
      Some(value) => push_spliced(value, &mut cases),
      None => {
        cases.push(Expr::List(list[m.start..m.start + m.len].to_vec().into()));
      }
    }
  }
  Ok(Expr::List(cases.into()))
}

/// `SequencePosition[list, pattern, n]`: `{start, end}` of each match,
/// overlapping ones included by default.
pub fn sequence_position_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  const NAME: &str = "SequencePosition";
  let Expr::List(list) = &args[0] else {
    return Ok(refuse_subject(NAME, args));
  };
  if as_rule(&args[1]).is_some() || !may_match_a_list(&args[1]) {
    return Ok(refuse_pattern(NAME, args));
  }
  let (limit, options) = match limit_and_options(NAME, args) {
    Ok(parsed) => parsed,
    Err(refused) => return Ok(refused),
  };
  let rule = SequenceRule {
    pattern: &args[1],
    replacement: None,
  };
  let mode = parse_overlaps_option(options, Overlaps::Yes);
  let integer = |n: usize| Expr::Integer(n as i128);
  let positions: Vec<Expr> = matches_in(list, &[rule], mode, limit)?
    .iter()
    .map(|m| {
      Expr::List(vec![integer(m.start + 1), integer(m.start + m.len)].into())
    })
    .collect();
  Ok(Expr::List(positions.into()))
}

/// `SequenceCount[list, pattern]`. There is no count limit: anything after
/// the pattern has to be an option.
pub fn sequence_count_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  const NAME: &str = "SequenceCount";
  if let Some(option) = args.get(2)
    && as_rule(option).is_none()
    && !matches!(option, Expr::List(_))
  {
    let call = unevaluated(NAME, args);
    crate::emit_message(&format_message_pieces(&[
      MessagePiece::Text(
        "SequenceCount::nonopt: Options expected (instead of ".to_string(),
      ),
      MessagePiece::Expr(option),
      MessagePiece::Text(") beyond position 2 in ".to_string()),
      MessagePiece::Expr(&call),
      MessagePiece::Text(
        ". An option must be a rule or a list of rules.".to_string(),
      ),
    ]));
    return Ok(call);
  }
  let Expr::List(list) = &args[0] else {
    return Ok(refuse_subject(NAME, args));
  };
  if as_rule(&args[1]).is_some() || !may_match_a_list(&args[1]) {
    return Ok(refuse_pattern(NAME, args));
  }
  let rule = SequenceRule {
    pattern: &args[1],
    replacement: None,
  };
  let mode = parse_overlaps_option(&args[2..], Overlaps::No);
  let count = matches_in(list, &[rule], mode, usize::MAX)?.len();
  Ok(Expr::Integer(count as i128))
}

/// The rules in `e`: a rule or a list of rules.
fn rules_in(e: &Expr) -> Option<Vec<SequenceRule<'_>>> {
  let rule = |e| {
    as_rule(e).map(|(pattern, replacement)| SequenceRule {
      pattern,
      replacement: Some(replacement),
    })
  };
  match e {
    Expr::List(items) if !items.is_empty() => items.iter().map(rule).collect(),
    single => rule(single).map(|r| vec![r]),
  }
}

/// `SequenceReplace[list, rules, n]`.
pub fn sequence_replace_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  const NAME: &str = "SequenceReplace";
  let Expr::List(list) = &args[0] else {
    return Ok(refuse_subject(NAME, args));
  };
  let Some(rules) = rules_in(&args[1]) else {
    crate::emit_message(&format_message_pieces(&[
      MessagePiece::Text("SequenceReplace::reps: ".to_string()),
      MessagePiece::Expr(&args[1]),
      MessagePiece::Text(
        " is neither a rule nor a list of replacement rules, and so cannot \
         be used for replacing."
          .to_string(),
      ),
    ]));
    return Ok(unevaluated(NAME, args));
  };
  if !rules.iter().all(|r| may_match_a_list(r.pattern)) {
    crate::emit_message(
      "SequenceReplace::lstpat: List or pattern matching a list expected for \
       the left-hand side of the rules.",
    );
    return Ok(unevaluated(NAME, args));
  }
  let limit = match args.get(2) {
    Some(Expr::Identifier(s)) if s == "All" => usize::MAX,
    _ => match limit_and_options(NAME, args) {
      Ok((limit, _)) => limit,
      Err(refused) => return Ok(refused),
    },
  };
  let mut result = Vec::new();
  let mut end = 0;
  let mut replaced = 0;
  for m in matches_in(list, &rules, Overlaps::No, usize::MAX)? {
    // An empty run has nothing to replace.
    if m.len == 0 {
      continue;
    }
    if replaced == limit {
      break;
    }
    replaced += 1;
    result.extend(list[end..m.start].iter().cloned());
    if let Some(value) = m.value {
      push_spliced(value, &mut result);
    }
    end = m.start + m.len;
  }
  result.extend(list[end..].iter().cloned());
  Ok(Expr::List(result.into()))
}

/// `SequenceSplit[list, pattern, n]`: the parts of the list between the
/// matches. A rule puts its right side between them; empty parts are dropped.
pub fn sequence_split_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  const NAME: &str = "SequenceSplit";
  let Expr::List(list) = &args[0] else {
    return Ok(refuse_subject(NAME, args));
  };
  let parts_limit = match args.get(2) {
    None => None,
    Some(Expr::Integer(n)) if *n >= 1 => Some(*n as usize),
    Some(Expr::Identifier(s)) if s == "Infinity" => None,
    Some(_) => {
      return Ok(refuse(
        "SequenceSplit::ipnf: Positive integer or Infinity expected at \
         position 3 in "
          .to_string(),
        unevaluated(NAME, args),
      ));
    }
  };
  let rules = rules_in(&args[1]).unwrap_or_else(|| {
    vec![SequenceRule {
      pattern: &args[1],
      replacement: None,
    }]
  });
  if !rules.iter().all(|r| may_match_a_list(r.pattern)) {
    return Ok(refuse_pattern(NAME, args));
  }
  let matches = matches_in(list, &rules, Overlaps::No, usize::MAX)?;
  // No match: the whole list is a single part, even an empty one.
  if matches.is_empty() {
    return Ok(Expr::List(vec![Expr::List(list.clone())].into()));
  }
  // An empty part at the start does not count toward the number of parts,
  // the later ones do.
  let mut parts = Vec::new();
  let mut end = 0;
  let mut count = 0;
  for (i, m) in matches.into_iter().enumerate() {
    if parts_limit == Some(count + 1) {
      break;
    }
    if m.start > end {
      parts.push(Expr::List(list[end..m.start].to_vec().into()));
      count += 1;
    } else if i > 0 {
      count += 1;
    }
    if let Some(value) = m.value {
      push_spliced(value, &mut parts);
    }
    end = m.start + m.len;
  }
  if end < list.len() {
    parts.push(Expr::List(list[end..].to_vec().into()));
  }
  Ok(Expr::List(parts.into()))
}
