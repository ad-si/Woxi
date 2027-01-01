//! `f::optx` for an option a function does not have.
//!
//! `known_options.txt` lists, for the functions that check their options
//! before anything else, the option names wolframscript's `Options[f]`
//! gives, and how its message shows the bad option: by name
//! (`Unknown option Foo in f[x, Foo -> 1].`) or as the whole rule
//! (`Unknown option Foo -> 1 in f[x, Foo -> 1].`).
//!
//! Left out: functions that accept options their `Options[f]` does not
//! list (`EdgeDetect[…, StraightEdges -> s]`), and the music functions,
//! whose `MusicNotation` option is Woxi's own.

use crate::InterpreterError;
use crate::syntax::{Expr, MessagePiece};
use std::collections::{HashMap, HashSet};
use std::sync::OnceLock;

struct KnownOptions {
  whole_rule: bool,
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
        let whole_rule = fields.next()? == "rule";
        let names = fields
          .next()
          .unwrap_or("")
          .split(',')
          .filter(|n| !n.is_empty())
          .collect();
        Some((head, KnownOptions { whole_rule, names }))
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

/// `f::optx` and the unevaluated call when a trailing option of `f[args]`
/// (one past the arguments `f` needs) is none of `f`'s options.
pub(crate) fn check_unknown_options(
  name: &str,
  args: &[Expr],
) -> Option<Result<Expr, InterpreterError>> {
  let known = table().get(name)?;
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
    "Replace" => 2,
    _ => super::arg_count::get_arg_count_range(name).map_or(1, |(min, _)| min),
  };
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
      let shown = if known.whole_rule {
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
        MessagePiece::Expr(&call),
        MessagePiece::Text(".".into()),
      ]));
      return Some(Ok(call));
    }
  }
  None
}
