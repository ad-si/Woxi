//! `f::optx` for an option a function does not have.
//!
//! `known_options.txt` lists, for the functions that check their options
//! before anything else, the option names wolframscript's `Options[f]`
//! gives, and how its message shows the bad option: by name
//! (`Unknown option Foo in f[x, Foo -> 1].`) or as the whole rule
//! (`Unknown option Foo -> 1 in f[x, Foo -> 1].`), or without the call
//! (`bare`: `Unknown option Foo in f.`). Those marked `nodef` only mention
//! it (`OptionValue::nodef`) and go on without the option.
//!
//! Left out: functions that accept options their `Options[f]` does not
//! list (`EdgeDetect[…, StraightEdges -> s]`), and the music functions,
//! whose `MusicNotation` option is Woxi's own.

use crate::InterpreterError;
use crate::syntax::{Expr, MessagePiece};
use std::collections::{HashMap, HashSet};
use std::sync::OnceLock;

#[derive(Clone, Copy, PartialEq)]
enum Report {
  Name,
  WholeRule,
  Bare,
  /// Without the call, whose first argument is the value.
  First,
  GoesOn,
}

struct KnownOptions {
  report: Report,
  names: HashSet<&'static str>,
}

fn table() -> &'static HashMap<&'static str, KnownOptions> {
  static TABLE: OnceLock<HashMap<&'static str, KnownOptions>> = OnceLock::new();
  TABLE.get_or_init(|| {
    include_str!("known_options.txt")
      .lines()
      .filter_map(|line| {
        let mut fields = line.split('\t');
        let head = fields.next()?;
        let report = match fields.next()? {
          "rule" => Report::WholeRule,
          "bare" => Report::Bare,
          "first" => Report::First,
          "nodef" => Report::GoesOn,
          _ => Report::Name,
        };
        let names = fields
          .next()
          .unwrap_or("")
          .split(',')
          .filter(|n| !n.is_empty())
          .collect();
        Some((head, KnownOptions { report, names }))
      })
      .collect()
  })
}

/// The option rules among `arg` (a rule or a list of rules), or `None` when
/// it is something else.
fn option_rules(arg: &Expr) -> Option<Vec<&Expr>> {
  match arg {
    Expr::Rule { .. } | Expr::RuleDelayed { .. } => Some(vec![arg]),
    Expr::List(items) if !items.is_empty() => items
      .iter()
      .map(|item| {
        matches!(item, Expr::Rule { .. } | Expr::RuleDelayed { .. })
          .then_some(item)
      })
      .collect(),
    _ => None,
  }
}

/// The name an option rule sets: a symbol or a string.
fn option_name(rule: &Expr) -> Option<&str> {
  let (Expr::Rule { pattern, .. } | Expr::RuleDelayed { pattern, .. }) = rule
  else {
    return None;
  };
  match pattern.as_ref() {
    Expr::Identifier(name) | Expr::String(name) => Some(name.as_str()),
    _ => None,
  }
}

/// The charts and list plots that read a lone rule (`BarChart[x -> 1]`) as
/// an option given without data: one they do not have is `optx`, shown as
/// the whole rule.
const SOLE_RULE_IS_OPTION: &[&str] = &[
  "BarChart",
  "BarChart3D",
  "BarLegend",
  "BoxWhiskerChart",
  "BubbleChart",
  "BubbleChart3D",
  "BubbleHistogram",
  "CandlestickChart",
  "ComplexListPlot",
  "DateListLogPlot",
  "DateListPlot",
  "DensityHistogram",
  "Histogram",
  "Histogram3D",
  "ListContourPlot",
  "ListContourPlot3D",
  "ListDensityPlot",
  "ListFitPlot",
  "ListLinePlot3D",
  "ListLogLinearPlot",
  "ListLogLogPlot",
  "ListLogPlot",
  "ListPlot3D",
  "ListPointPlot3D",
  "ListPolarPlot",
  "ListStepPlot",
  "ListStreamPlot",
  "ListSurfacePlot3D",
  "ListVectorPlot",
  "PieChart",
  "PieChart3D",
  "PlotGrid",
  "RectangleChart",
  "RectangleChart3D",
  "SectorChart",
  "SectorChart3D",
  "StackedDateListPlot",
  "StackedListPlot",
  "TernaryListPlot",
  "TimelinePlot",
];

/// The functions with an argument before their options that a rule is taken
/// for, and what they say about it.
const TAKEN_FOR_ARGUMENT: &[(&str, &str)] = &[
  (
    "StringCases",
    "innf: Non-negative integer or Infinity expected at position 3 in {}.",
  ),
  (
    "StringReplace",
    "innf: Non-negative integer or Infinity expected at position 3 in {}.",
  ),
  (
    "StringSplit",
    "slen: Positive integer, All or Automatic expected at position 3 in {}.",
  ),
  (
    "FirstCase",
    "level: Level specification {} is not of the form n, {n} or {m, n}.",
  ),
  (
    "FirstPosition",
    "level: Level specification {} is not of the form n, {n} or {m, n}.",
  ),
];

/// `f::optx` and the unevaluated call when a trailing option of `f[args]`
/// (one past the arguments `f` needs) is none of `f`'s options.
pub(crate) fn check_unknown_options(
  name: &str,
  args: &[Expr],
) -> Option<Result<Expr, InterpreterError>> {
  let known = table().get(name)?;
  // The legacy package adds options of its own to the plots.
  if known.report == Report::WholeRule
    && crate::packages_list().iter().any(|p| p == "PlotLegends`")
  {
    return None;
  }
  if let [rule @ (Expr::Rule { .. } | Expr::RuleDelayed { .. })] = args
    && SOLE_RULE_IS_OPTION.contains(&name)
    && let Some(option) = option_name(rule)
    && !known.names.contains(option)
  {
    let call = Expr::FunctionCall {
      name: name.to_string(),
      args: args.to_vec().into(),
    };
    crate::emit_message(&crate::syntax::format_message_pieces(&[
      MessagePiece::Text(format!("{name}::optx: Unknown option ")),
      MessagePiece::Expr(rule),
      MessagePiece::Text(" in ".into()),
      MessagePiece::Expr(&call),
      MessagePiece::Text(".".into()),
    ]));
    return Some(Ok(call));
  }
  let min = match name {
    // (The rule to apply is no option.)
    "Replace" | "ReplaceRepeated" | "ReplaceAll" | "Cases" | "Count"
    | "DeleteCases" | "Position" | "FreeQ" | "MemberQ" | "Scan"
    | "MapIndexed" | "FixedPoint" | "Level" | "StringReplaceList" => 2,
    "StringCases" | "StringReplace" | "StringSplit" | "MovingMap" => 3,
    "FirstCase" | "FirstPosition" => 4,
    _ => super::arg_count::get_arg_count_range(name).map_or(1, |(min, _)| min),
  };
  // A count or a level comes before the options, and what is no option of
  // these functions is taken for one.
  if args.len() == min
    && (!name.starts_with("String")
      || match &args[0] {
        Expr::String(_) => true,
        Expr::List(items) => items.iter().all(|e| matches!(e, Expr::String(_))),
        _ => false,
      })
    && let Some((_, message)) =
      TAKEN_FOR_ARGUMENT.iter().find(|(head, _)| *head == name)
    && option_rules(&args[min - 1]).is_some_and(|rules| {
      rules
        .iter()
        .any(|r| option_name(r).is_some_and(|o| !known.names.contains(o)))
    })
  {
    let call = crate::helpers::unevaluated(name, args);
    crate::emit_message(&crate::syntax::format_message_slots(
      &format!("{name}::{message}"),
      &[if message.starts_with("level") {
        &args[min - 1]
      } else {
        &call
      }],
    ));
    return Some(Ok(call));
  }
  let trailing = args
    .iter()
    .rev()
    .take_while(|a| option_rules(a).is_some())
    .count()
    .min(args.len().saturating_sub(min));
  for arg in &args[args.len() - trailing..] {
    for rule in option_rules(arg)? {
      let Some(option) = option_name(rule) else {
        continue;
      };
      if known.names.contains(option) {
        continue;
      }
      match known.report {
        Report::Bare => {
          crate::emit_message(&format!(
            "{name}::optx: Unknown option {option} in {name}."
          ));
          return Some(Ok(crate::helpers::unevaluated(name, args)));
        }
        Report::First => {
          crate::emit_message(&crate::syntax::format_message_slots(
            &format!("{name}::optx: Unknown option {{}} in {name}."),
            &[rule],
          ));
          return Some(Ok(args[0].clone()));
        }
        Report::GoesOn => {
          crate::emit_message(&format!(
            "OptionValue::nodef: Unknown option {option} for {name}."
          ));
          let rest: Vec<Expr> = args
            .iter()
            .filter_map(|a| match a {
              Expr::List(items) if std::ptr::eq(a, arg) => {
                let kept: Vec<Expr> = items
                  .iter()
                  .filter(|r| option_name(r) != Some(option))
                  .cloned()
                  .collect();
                (!kept.is_empty()).then(|| Expr::List(kept.into()))
              }
              a => (!std::ptr::eq(a, arg)).then(|| a.clone()),
            })
            .collect();
          return Some(crate::evaluator::evaluate_function_call_ast(
            name, &rest,
          ));
        }
        Report::Name | Report::WholeRule => {}
      }
      let shown = if known.report == Report::WholeRule {
        rule.clone()
      } else {
        Expr::Identifier(option.to_string())
      };
      let call = Expr::FunctionCall {
        name: name.to_string(),
        args: args.to_vec().into(),
      };
      crate::emit_message(&crate::syntax::format_message_pieces(&[
        MessagePiece::Text(format!("{name}::optx: Unknown option ")),
        MessagePiece::Expr(&shown),
        MessagePiece::Text(" in ".into()),
        MessagePiece::Expr(
          super::arg_count::call_on_first_side(name, args)
            .as_ref()
            .unwrap_or(&call),
        ),
        MessagePiece::Text(".".into()),
      ]));
      return Some(Ok(call));
    }
  }
  None
}
