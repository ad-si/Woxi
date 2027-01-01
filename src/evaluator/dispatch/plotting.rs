#[allow(unused_imports)]
use super::*;

/// Wrap a plot function call in Quiet mode so that messages emitted during
/// function sampling (e.g. Power::indet for 0^0) are suppressed and discarded.
/// This matches Wolfram Language behavior where Plot internally uses Quiet[Check[…]].
fn quiet_plot(
  f: impl FnOnce() -> Result<Expr, InterpreterError>,
) -> Result<Expr, InterpreterError> {
  let snapshot = crate::snapshot_warnings();
  crate::push_quiet();
  let _memo = crate::functions::ode_ast::NDSolveMemoScope::new();
  let result = f();
  crate::pop_quiet();
  crate::restore_warnings(snapshot);
  // Running out of memory ends the evaluation: its messages are no plot
  // noise.
  // The sampler may have dropped the failing point, but the termination
  // it started is still in flight.
  if crate::termination_in_flight()
    == Some(crate::evaluator::resource_limits::OUT_OF_MEMORY)
  {
    crate::evaluator::resource_limits::report_out_of_memory();
  }
  result
}

/// `head::lpn` for data that is no list, shown as wolframscript does:
/// numerically, at 16 digits (`5.000000000000000`).
fn emit_lpn(name: &str, data: &Expr) {
  let shown = crate::evaluator::evaluate_function_call_ast(
    "N",
    &[data.clone(), Expr::Integer(16)],
  )
  .unwrap_or_else(|_| data.clone());
  use crate::syntax::MessagePiece;
  crate::emit_message(&crate::syntax::format_message_pieces(&[
    MessagePiece::Text(format!("{name}::lpn: ")),
    MessagePiece::Expr(&shown),
    MessagePiece::Text(
      " is not a list of numbers or pairs of numbers.".to_string(),
    ),
  ]));
}

/// Data that is no list (once every data form the plot accepts has been
/// tried) leaves the call unevaluated with `head::lpn`, as in
/// wolframscript, rather than the plot's internal error.
fn lpn_for_non_list(
  name: &str,
  args: &[Expr],
  result: Result<Expr, InterpreterError>,
) -> Result<Expr, InterpreterError> {
  match result {
    Err(InterpreterError::EvaluationError(msg))
      if msg == "ListPlot: first argument must be a list" =>
    {
      emit_lpn(name, &args[0]);
      Ok(unevaluated(name, args))
    }
    other => other,
  }
}

/// The options of `ListPlot` and `ListLinePlot` (`Options[ListPlot]` in
/// Wolfram).
const LIST_PLOT_OPTIONS: &[&str] = &[
  "AlignmentPoint",
  "AspectRatio",
  "Axes",
  "AxesLabel",
  "AxesOrigin",
  "AxesStyle",
  "Background",
  "BaselinePosition",
  "BaseStyle",
  "ClippingStyle",
  "ColorFunction",
  "ColorFunctionScaling",
  "ColorOutput",
  "ContentSelectable",
  "CoordinatesToolOptions",
  "DataRange",
  "DisplayFunction",
  "Epilog",
  "Filling",
  "FillingStyle",
  "FormatType",
  "Frame",
  "FrameLabel",
  "FrameStyle",
  "FrameTicks",
  "FrameTicksStyle",
  "GridLines",
  "GridLinesStyle",
  "ImageMargins",
  "ImagePadding",
  "ImageSize",
  "ImageSizeRaw",
  "InterpolationOrder",
  "IntervalMarkers",
  "IntervalMarkersStyle",
  "Joined",
  "LabelingFunction",
  "LabelingSize",
  "LabelingTarget",
  "LabelStyle",
  "MaxPlotPoints",
  "Mesh",
  "MeshFunctions",
  "MeshShading",
  "MeshStyle",
  "Method",
  "MultiaxisArrangement",
  "PerformanceGoal",
  "PlotFit",
  "PlotFitElements",
  "PlotHighlighting",
  "PlotInteractivity",
  "PlotLabel",
  "PlotLabels",
  "PlotLayout",
  "PlotLegends",
  "PlotMarkers",
  "PlotRange",
  "PlotRangeClipping",
  "PlotRangePadding",
  "PlotRegion",
  "PlotStyle",
  "PlotTheme",
  "PreserveImageOptions",
  "Prolog",
  "RotateLabel",
  "ScalingFunctions",
  "TargetUnits",
  "Ticks",
  "TicksStyle",
];

/// `ListPlot`/`ListLinePlot` given an option where the data belongs, or an
/// option they do not have. A sole option is data that is no list (`lpn`,
/// naming the option), or `optx` with the whole rule for an unknown one;
/// after the data, an unknown option is `optx`. The call stays unevaluated.
fn list_plot_option_misuse(name: &str, args: &[Expr]) -> Option<Expr> {
  let option_name = |e: &Expr| match e {
    Expr::Rule { pattern, .. } | Expr::RuleDelayed { pattern, .. } => {
      match pattern.as_ref() {
        Expr::Identifier(s) | Expr::String(s) => Some(s.clone()),
        _ => None,
      }
    }
    _ => None,
  };
  let known = |n: &str| LIST_PLOT_OPTIONS.contains(&n);
  use crate::syntax::MessagePiece;
  let optx = |shown: &Expr| {
    crate::emit_message(&crate::syntax::format_message_pieces(&[
      MessagePiece::Text(format!("{name}::optx: Unknown option ")),
      MessagePiece::Expr(shown),
      MessagePiece::Text(" in ".into()),
      MessagePiece::Expr(&unevaluated(name, args)),
      MessagePiece::Text(".".into()),
    ]));
  };
  if let [only] = args
    && let Expr::Rule { pattern, .. } = only
    && let Expr::Identifier(option) = pattern.as_ref()
  {
    if known(option) {
      emit_lpn(name, pattern);
    } else {
      optx(only);
    }
    return Some(unevaluated(name, args));
  }
  if args.len() < 2 {
    return None;
  }
  // Only a trailing run of options (rules and lists of rules) is read.
  let mut rules = Vec::new();
  for a in &args[1..] {
    match a {
      Expr::Rule { .. } | Expr::RuleDelayed { .. } => rules.push(a),
      Expr::List(items)
        if !items.is_empty()
          && items.iter().all(|i| {
            matches!(i, Expr::Rule { .. } | Expr::RuleDelayed { .. })
          }) =>
      {
        rules.extend(items.iter());
      }
      _ => return None,
    }
  }
  let unknown = rules
    .iter()
    .find_map(|r| option_name(r).filter(|n| !known(n)))?;
  optx(&Expr::Identifier(unknown));
  Some(unevaluated(name, args))
}

/// `General::prng` for a `PlotRange` that names no range — a limit that is
/// neither a number nor `All`, `Full` or `Automatic`
/// (`PlotRange -> {0, 1.01 max}` with `max` unset). The plot is then drawn
/// with its automatic range.
fn invalid_plot_range_message(args: &[Expr]) {
  fn names_a_range(value: &Expr) -> bool {
    match value {
      Expr::Identifier(s) => {
        matches!(s.as_str(), "All" | "Full" | "Automatic" | "Infinity")
      }
      Expr::List(items) => items.iter().all(names_a_range),
      Expr::FunctionCall { name, .. } if name == "DirectedInfinity" => true,
      Expr::UnaryOp { operand, .. } => names_a_range(operand),
      other => crate::functions::math_ast::try_eval_to_f64(other).is_some(),
    }
  }
  // The first setting of an option is the one in effect.
  let Some(value) = args.iter().skip(1).find_map(|a| match a {
    Expr::Rule {
      pattern,
      replacement,
    } if matches!(pattern.as_ref(), Expr::Identifier(n) if n == "PlotRange") => {
      Some(replacement.as_ref())
    }
    _ => None,
  }) else {
    return;
  };
  let value = crate::evaluator::evaluate_expr_to_expr(value)
    .unwrap_or_else(|_| value.clone());
  if !names_a_range(&value) {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      "General::prng: The value of the option PlotRange -> ",
      &value,
      " is not All, Full, Automatic, a positive machine number or an appropriate list of range specifications.",
    ));
  }
}

/// Data that is no list at all for an array plot: `head::arrayerr`
/// (issued outside the plot's own `Quiet`) and the call left unevaluated.
/// `more` extends the message for heads that also take a list of arrays.
fn not_an_array(name: &str, args: &[Expr], more: &str) -> Option<Expr> {
  let data = if matches!(args[0], Expr::List(_)) {
    args[0].clone()
  } else {
    crate::evaluator::evaluate_expr_to_expr(&args[0])
      .unwrap_or_else(|_| args[0].clone())
  };
  if !is_no_dataset(&data) {
    return None;
  }
  // The data is shown numerically: `{1, 2}` as `{1., 2.}`.
  let shown = crate::evaluator::evaluate_function_call_ast(
    "N",
    std::slice::from_ref(&data),
  )
  .unwrap_or(data);
  crate::emit_message(&crate::syntax::format_message_with_expr(
    &format!("{name}::arrayerr: "),
    &shown,
    &format!(" must be a valid array{more}."),
  ));
  Some(unevaluated(name, args))
}

/// A density or contour plot of `{}` is an empty picture in wolframscript,
/// not an error.
fn empty_list_draws_nothing(
  args: &[Expr],
  result: Result<Expr, InterpreterError>,
) -> Result<Expr, InterpreterError> {
  match result {
    Err(InterpreterError::EvaluationError(_)) if matches!(&args[0], Expr::List(items) if items.is_empty()) => {
      Ok(crate::graphics_result(
        "<svg xmlns=\"http://www.w3.org/2000/svg\"></svg>".to_string(),
      ))
    }
    other => other,
  }
}

/// Data that is neither a list nor holds any list — `x`, or a flat vector
/// `{1, 2}` where a plot of points, an array or a vector field needs rows.
/// An empty list is valid data for these plots: they draw nothing.
fn is_no_dataset(data: &Expr) -> bool {
  match data {
    Expr::List(items) => {
      !items.is_empty() && !items.iter().any(|i| matches!(i, Expr::List(_)))
    }
    _ => true,
  }
}

/// `ListPointPlot3D`, `ListLinePlot3D`, `ListVectorPlot` and
/// `ListStreamPlot` of data that is no dataset leave the call unevaluated
/// with `head::<tag>`, as wolframscript does, and data with no drawable
/// point is an empty picture rather than an aborted evaluation.
fn invalid_dataset(
  name: &str,
  args: &[Expr],
  tag: &str,
  text: &str,
  three_d: bool,
  plot: impl FnOnce() -> Result<Expr, InterpreterError>,
) -> Result<Expr, InterpreterError> {
  let data = crate::evaluator::evaluate_expr_to_expr(&args[0])
    .unwrap_or_else(|_| args[0].clone());
  let reject = || {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      &format!("{name}::{tag}: "),
      &data,
      &format!(" {text}"),
    ));
    Ok(unevaluated(name, args))
  };
  // Labeled (`data -> labels`) and keyed data are for the plot to judge.
  let atomic = !matches!(
    data,
    Expr::List(_)
      | Expr::Rule { .. }
      | Expr::Association(_)
      | Expr::FunctionCall { .. }
  );
  if atomic || is_no_dataset(&data) && matches!(data, Expr::List(_)) {
    return reject();
  }
  match plot() {
    Err(InterpreterError::EvaluationError(_))
      if !matches!(data, Expr::List(_)) =>
    {
      reject()
    }
    Err(InterpreterError::EvaluationError(_)) => Ok(if three_d {
      Expr::FunctionCall {
        name: "Graphics3D".to_string(),
        args: vec![Expr::List(vec![].into())].into(),
      }
    } else {
      crate::graphics_result(
        "<svg xmlns=\"http://www.w3.org/2000/svg\"></svg>".to_string(),
      )
    }),
    other => other,
  }
}

/// The value of a range's variable that is a number or a string, which
/// cannot be one. A symbol is the variable even when it has a value (plots
/// hold it).
fn non_variable_value(var: &Expr) -> Option<Expr> {
  if matches!(var, Expr::Identifier(_)) {
    return None;
  }
  let value = crate::evaluator::evaluate_expr_to_expr(var).ok()?;
  (matches!(
    value,
    Expr::Integer(_)
      | Expr::BigInteger(_)
      | Expr::Real(_)
      | Expr::BigFloat(..)
      | Expr::String(_)
  ) || matches!(&value, Expr::FunctionCall { name, .. }
      if name == "Rational" || name == "Complex"))
  .then_some(value)
}

/// The variables of `SliceDensityPlot3D` / `SliceContourPlot3D` after the
/// function and the surfaces: `vars ∈ region` or three `{x, xmin, xmax}`.
/// Anything else is `invlvar` (repeated for a limit that is no number, as
/// on each attempt), a number in a variable's place `itraw`; the call stays
/// unevaluated.
fn slice_plot_bad_variables(name: &str, args: &[Expr]) -> Option<Expr> {
  let positional: Vec<&Expr> = args
    .iter()
    .take_while(|a| !matches!(a, Expr::Rule { .. } | Expr::RuleDelayed { .. }))
    .collect();
  if positional.len() < 2 || positional.len() > 5 {
    return None;
  }
  if let Some(Expr::FunctionCall { name: head, .. }) = positional.get(2)
    && head == "Element"
  {
    return None;
  }
  let invlvar = format!(
    "{name}::invlvar: A sequence of variables of the form {{x, xmin, xmax}} \
     or vars ∈ region is expected beyond position 2."
  );
  let iterators: Option<Vec<&[Expr]>> =
    positional.get(2..5).and_then(|specs| {
      specs
        .iter()
        .map(|s| match s {
          Expr::List(items) if items.len() == 3 => Some(&items[..]),
          _ => None,
        })
        .collect()
    });
  let Some(iterators) = iterators else {
    crate::emit_message(&invlvar);
    return Some(unevaluated(name, args));
  };
  if let Some(raw) = iterators.iter().map(|it| &it[0]).find(|v| {
    matches!(v, Expr::Integer(_) | Expr::BigInteger(_) | Expr::Real(_))
  }) {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      &format!("{name}::itraw: Raw object "),
      raw,
      " cannot be used as an iterator.",
    ));
    return Some(unevaluated(name, args));
  }
  let numeric = |e: &Expr| {
    crate::evaluator::evaluate_expr_to_expr(e).is_ok_and(|v| {
      crate::functions::math_ast::try_eval_to_f64(&v)
        .is_some_and(f64::is_finite)
    })
  };
  if iterators
    .iter()
    .any(|it| !numeric(&it[1]) || !numeric(&it[2]))
  {
    for _ in 0..3 {
      crate::emit_message(&invlvar);
    }
    return Some(unevaluated(name, args));
  }
  None
}

/// A plot range limit that is not a number (`Plot[f, {x, a, 1}]` with `a`
/// unset) is `head::plln` with the call left unevaluated, as in
/// wolframscript, not an aborted evaluation.
pub fn non_numeric_limit_is_plln(
  name: &str,
  args: &[Expr],
  result: Result<Expr, InterpreterError>,
) -> Result<Expr, InterpreterError> {
  let Err(InterpreterError::EvaluationError(msg)) = &result else {
    return result;
  };
  // A logarithmic x axis over a range with no positive value: the limit
  // is the logarithm of the first end, reported for the internal iterator
  // the plot samples in on each of four attempts (the last as
  // General::stop).
  if msg.contains("outside the domain of the x scaling")
    && let Some(Expr::List(items)) = args.get(1)
    && items.len() >= 3
  {
    let low = crate::evaluator::evaluate_expr_to_expr(&items[1])
      .and_then(|m| crate::evaluator::evaluate_function_call_ast("Log", &[m]));
    if let Ok(log) = low {
      let var = crate::evaluator::evaluate_function_call_ast(
        "Unique",
        &[Expr::Identifier("pvar".into())],
      )
      .map_or_else(
        |_| "Charting`Private`pvar".into(),
        |v| format!("Charting`Private`{}", expr_to_string(&v)),
      );
      let spec = Expr::List(
        vec![Expr::Identifier(var), log.clone(), log.clone()].into(),
      );
      use crate::syntax::MessagePiece;
      let message = crate::syntax::format_message_pieces(&[
        MessagePiece::Text(format!("{name}::plln: Limiting value ")),
        MessagePiece::Expr(&log),
        MessagePiece::Text(" in ".into()),
        MessagePiece::Expr(&spec),
        MessagePiece::Text(" is not a machine-sized real number.".into()),
      ]);
      for _ in 0..4 {
        crate::emit_message(&message);
      }
      return Ok(unevaluated(name, args));
    }
  }
  let limit_error = msg.contains("cannot evaluate")
    && ["xmin", "xmax", "iterator min", "iterator max"]
      .iter()
      .any(|w| msg.contains(w));
  if !limit_error {
    return result;
  }
  // The first iterator `{var, min, max}` with a limit that is no number.
  for spec in args.iter().skip(1) {
    let Expr::List(items) = spec else { continue };
    if items.len() < 3 {
      continue;
    }
    for limit in &items[1..3] {
      let value = crate::evaluator::evaluate_expr_to_expr(limit)
        .unwrap_or_else(|_| limit.clone());
      if crate::functions::math_ast::try_eval_to_f64(&value).is_none() {
        let spec_shown = crate::evaluator::evaluate_expr_to_expr(spec)
          .unwrap_or_else(|_| spec.clone());
        crate::emit_message(&crate::syntax::format_message_pieces(&[
          crate::syntax::MessagePiece::Text(format!(
            "{name}::plln: Limiting value "
          )),
          crate::syntax::MessagePiece::Expr(&value),
          crate::syntax::MessagePiece::Text(" in ".to_string()),
          crate::syntax::MessagePiece::Expr(&spec_shown),
          crate::syntax::MessagePiece::Text(
            " is not a machine-sized real number.".to_string(),
          ),
        ]));
        return Ok(unevaluated(name, args));
      }
    }
  }
  result
}

/// A function plot whose function never evaluates to a number draws
/// nothing: wolframscript returns the empty picture (`Graphics3D[{{}, {}}]`
/// for `ParametricPlot3D[pos[t], {t, 0, 5}]` with `pos` undefined), not an
/// error, so a Manipulate shows its axes and frame instead of failing.
pub fn empty_plot_for_nothing_to_draw(
  name: &str,
  args: &[Expr],
  result: Result<Expr, InterpreterError>,
) -> Result<Expr, InterpreterError> {
  let Err(InterpreterError::EvaluationError(msg)) = &result else {
    return result;
  };
  let nothing_drawn = [
    "no finite values",
    "no renderable",
    "has no points",
    "evaluates to no points",
  ]
  .iter()
  .any(|m| msg.contains(m));
  let function_plot = !name.starts_with("List") && name.contains("Plot");
  if !nothing_drawn || !function_plot {
    return result;
  }
  let options: Vec<Expr> = args
    .iter()
    .filter(|a| matches!(a, Expr::Rule { .. } | Expr::RuleDelayed { .. }))
    .cloned()
    .collect();
  let mut gargs = vec![Expr::List(
    vec![Expr::List(vec![].into()), Expr::List(vec![].into())].into(),
  )];
  gargs.extend(options);
  if name.contains("3D") {
    // The empty picture still carries the plot's own defaults: a 3-D
    // function plot draws its axes (a bare `Graphics3D` does not), and a
    // `Plot3D` box is flattened to `{1, 1, 0.4}`. A `Show` combining it
    // with other pictures takes those options from it.
    let given = |key: &str| {
      gargs[1..].iter().any(|o| {
        matches!(o, Expr::Rule { pattern, .. } | Expr::RuleDelayed { pattern, .. }
          if matches!(pattern.as_ref(), Expr::Identifier(k) if k == key))
      })
    };
    let rule = |key: &str, value: Expr| Expr::Rule {
      pattern: Box::new(Expr::Identifier(key.to_string())),
      replacement: Box::new(value),
    };
    let (has_axes, has_box_ratios) = (given("Axes"), given("BoxRatios"));
    if !has_axes {
      gargs.push(rule("Axes", Expr::Identifier("True".to_string())));
    }
    if name == "Plot3D" && !has_box_ratios {
      gargs.push(rule(
        "BoxRatios",
        Expr::List(
          vec![Expr::Integer(1), Expr::Integer(1), Expr::Real(0.4)].into(),
        ),
      ));
    }
    crate::functions::plot3d::graphics3d_ast(&gargs)
  } else {
    crate::functions::graphics::graphics_ast(&gargs)
  }
}

/// The plot heads that refuse an iterator whose endpoints coincide. Wolfram
/// reports `head::plld` for each of these and leaves the call unevaluated.
/// (`DensityPlot` prints the message under its own name but files it under
/// an internal context, so it is missing from `$MessageList` there.)
const PLLD_HEADS: &[&str] = &[
  "Plot",
  "ParametricPlot",
  "PolarPlot",
  "Plot3D",
  "ParametricPlot3D",
  "ContourPlot",
  "ContourPlot3D",
  "RegionPlot",
  "RegionPlot3D",
  "VectorPlot",
  "VectorPlot3D",
  "StreamPlot",
  "StreamDensityPlot",
  "VectorDensityPlot",
  "DensityPlot",
  "ReImPlot",
  "AbsArgPlot",
  "LogPlot",
  "LogLinearPlot",
  "LogLogPlot",
  "RevolutionPlot3D",
];

/// The head a plot reports `plld` under: the log plots are `Plot` inside,
/// and `RevolutionPlot3D` is a `ParametricPlot3D`.
fn plld_message_head(name: &str) -> &str {
  match name {
    "LogPlot" | "LogLinearPlot" | "LogLogPlot" => "Plot",
    "RevolutionPlot3D" => "ParametricPlot3D",
    other => other,
  }
}

/// A plot whose iterator names a compound variable (`{Subscript[w, f], 0,
/// 1}`, `{x[1], 0, 1}`) runs with each such variable replaced by a fresh
/// symbol, in the iterator and in the plotted expression alike. `None` when
/// every variable is already a symbol.
fn with_symbol_iterators(args: &[Expr]) -> Option<Vec<Expr>> {
  let mut out = args.to_vec();
  let mut renamed = false;
  for (k, spec) in args.iter().enumerate().skip(1) {
    let Expr::List(items) = spec else { continue };
    if items.len() < 2 {
      continue;
    }
    let var = &items[0];
    if !matches!(var, Expr::FunctionCall { .. })
      || crate::functions::predicate_ast::is_numeric_q(var)
    {
      continue;
    }
    let fresh = Expr::Identifier(format!("Plot$var{k}"));
    out[0] =
      crate::functions::polynomial_ast::substitute_expr(&out[0], var, &fresh);
    let mut items = items.to_vec();
    items[0] = fresh;
    out[k] = Expr::List(items.into());
    renamed = true;
  }
  renamed.then_some(out)
}

/// The arguments with every `opt -> value` option value evaluated, or
/// `None` when evaluation changes none of them. The function plots hold
/// their arguments, but Wolfram evaluates a `->` option's value once up
/// front: `Axes -> ax` with `ax = False` hides the axes, and the
/// `Evaluate[…]` in a `ColorFunction -> (Evaluate[…] &)` runs once, not at
/// every sample point. (A pure function whose body is not wrapped in
/// `Evaluate` evaluates to itself; `:>` options stay held.)
fn with_evaluated_options(args: &[Expr]) -> Option<Vec<Expr>> {
  let mut out = args.to_vec();
  let mut changed = false;
  for arg in out.iter_mut().skip(1) {
    let Expr::Rule {
      pattern,
      replacement,
    } = arg
    else {
      continue;
    };
    if let Ok(value) =
      crate::evaluator::evaluate_expr_to_expr(replacement.as_ref())
      && !crate::evaluator::pattern_matching::expr_equal(&value, replacement)
    {
      *arg = Expr::Rule {
        pattern: pattern.clone(),
        replacement: Box::new(value),
      };
      changed = true;
    }
  }
  changed.then_some(out)
}

/// A plot drawn once shows an option set to `Dynamic[v]` (as a
/// `Manipulate` writes `Axes -> Dynamic[show]`) with the current value of
/// `v`, so the plot is drawn from the plain values; its symbolic form keeps
/// the `Dynamic` options as written, as in Wolfram.
fn with_dynamic_options_unwrapped(
  name: &str,
  args: &[Expr],
) -> Option<Result<Expr, InterpreterError>> {
  let is_dynamic_option = |arg: &Expr| {
    matches!(arg, Expr::Rule { replacement, .. } | Expr::RuleDelayed { replacement, .. }
      if matches!(replacement.as_ref(), Expr::FunctionCall { name, args }
        if name == "Dynamic" && !args.is_empty()))
  };
  if !args.iter().skip(1).any(is_dynamic_option) {
    return None;
  }
  let originals: Vec<Expr> = args
    .iter()
    .skip(1)
    .filter(|a| is_dynamic_option(a))
    .cloned()
    .collect();
  let plain: Vec<Expr> = args
    .iter()
    .enumerate()
    .map(|(i, a)| {
      if i == 0 {
        a.clone()
      } else {
        crate::functions::graphics::unwrap_dynamic_option(a.clone())
      }
    })
    .collect();
  let result = dispatch_plotting(name, &plain)?;
  Some(result.map(|mut drawn| {
    if let Expr::Graphics {
      structure, source, ..
    } = &mut drawn
    {
      let option_name = |e: &Expr| match e {
        Expr::Rule { pattern, .. } | Expr::RuleDelayed { pattern, .. } => {
          match pattern.as_ref() {
            Expr::Identifier(n) => Some(n.clone()),
            _ => None,
          }
        }
        _ => None,
      };
      fn restore(
        opt: &mut Expr,
        originals: &[Expr],
        option_name: &dyn Fn(&Expr) -> Option<String>,
      ) {
        if let Expr::List(items) = opt {
          let mut items: Vec<Expr> = items.to_vec();
          for item in &mut items {
            restore(item, originals, option_name);
          }
          *opt = Expr::List(items.into());
        } else if let Some(n) = option_name(opt)
          && let Some(orig) = originals
            .iter()
            .find(|o| option_name(o).as_deref() == Some(n.as_str()))
        {
          *opt = orig.clone();
        }
      }
      if let Some(structure) = structure
        && let Expr::FunctionCall { args: opts, .. } = structure.as_mut()
      {
        let mut kept: Vec<Expr> = opts.to_vec();
        for opt in kept.iter_mut().skip(1) {
          restore(opt, &originals, &option_name);
        }
        *opts = kept.into();
      }
      if let Some(source) = source {
        for opt in &mut source.options {
          restore(opt, &originals, &option_name);
        }
      }
    }
    drawn
  }))
}

/// `PlotLegends -> BarLegend[…]` on a plot gives `Legended[plot,
/// Placed[BarLegend[…], After]]`, as in Wolfram: the plot is drawn without
/// the option and the color bar set beside it by `Legended`, so every plot
/// shares the one `BarLegend` renderer.
fn with_bar_legend(
  name: &str,
  args: &[Expr],
) -> Option<Result<Expr, InterpreterError>> {
  if !(name.ends_with("Plot") || name.ends_with("Plot3D")) {
    return None;
  }
  let pos = args.iter().position(|a| {
    matches!(a, Expr::Rule { pattern, .. } | Expr::RuleDelayed { pattern, .. }
      if matches!(pattern.as_ref(), Expr::Identifier(n) if n == "PlotLegends"))
  })?;
  let (Expr::Rule { replacement, .. } | Expr::RuleDelayed { replacement, .. }) =
    &args[pos]
  else {
    return None;
  };
  let mut legend = match replacement.as_ref() {
    e @ Expr::FunctionCall { name, .. } if name == "BarLegend" => e.clone(),
    // A legend kept in a variable (`PlotLegends -> leg`) of a held plot.
    Expr::Identifier(_) => {
      let e = crate::evaluator::evaluate_expr_to_expr(replacement).ok()?;
      if !matches!(&e, Expr::FunctionCall { name, .. } if name == "BarLegend") {
        return None;
      }
      e
    }
    _ => return None,
  };
  // `BarLegend[Automatic | All, …]` takes the colors and value range of a
  // density or contour plot, which draws that color bar itself.
  if matches!(name, "DensityPlot" | "ContourPlot")
    && let Expr::FunctionCall {
      args: legend_args, ..
    } = &legend
    && legend_args
      .first()
      .is_some_and(crate::functions::field_plot::is_automatic_bar_spec)
  {
    return None;
  }
  if let Expr::FunctionCall {
    args: legend_args, ..
  } = &mut legend
  {
    let defaults = [
      ("LabelStyle", Expr::List(Vec::new().into())),
      ("LegendLayout", Expr::String("Column".into())),
      ("LegendMarkerSize", Expr::Integer(150)),
      ("Charting`AxisLabel", id_expr("None")),
      ("Charting`TickSide", id_expr("Right")),
      ("ColorFunctionScaling", id_expr("True")),
    ];
    let existing: Vec<&Expr> = legend_args
      .iter()
      .skip(1)
      .flat_map(|e| match e {
        Expr::List(items) => items.iter().collect::<Vec<_>>(),
        other => vec![other],
      })
      .collect();
    let options: Vec<Expr> = defaults.into_iter().filter(|(key, _)| {
      !existing.iter().any(|e| matches!(e, Expr::Rule { pattern, .. } | Expr::RuleDelayed { pattern, .. } if matches!(pattern.as_ref(), Expr::Identifier(k) if k == key)))
    }).map(|(key, value)| Expr::Rule { pattern: Box::new(id_expr(key)), replacement: Box::new(value) }).collect();
    if let Some(Expr::List(items)) = legend_args.last_mut()
      && items
        .iter()
        .all(|e| matches!(e, Expr::Rule { .. } | Expr::RuleDelayed { .. }))
    {
      items.extend(options);
    } else {
      legend_args.push(Expr::List(options.into()));
    }
  }
  let mut rest = args.to_vec();
  rest.remove(pos);
  Some(
    crate::evaluator::evaluate_function_call_ast(name, &rest).map(|plot| {
      call(
        "Legended",
        vec![
          plot,
          call(
            "Placed",
            vec![legend, id_expr("After"), id_expr("Identity")],
          ),
        ],
      )
    }),
  )
}

/// The `Placed[BarLegend[…], pos, Identity]` of `ComplexPlot3D`'s default
/// coloring: a bar over the phase, labeled from `-π` to `π`. It does not
/// depend on the plotted values. Only the placement changes it: an edge
/// above or below lays the bar out in a `Row`, and the side its ticks go
/// on follows [`bar_legend_ticks_left`].
fn complex_phase_bar_legend(position: &Expr) -> Option<Expr> {
  let row = is_vertical_edge(match position {
    Expr::List(items) if !items.is_empty() => &items[0],
    other => other,
  });
  let (layout, size) = if row { ("Row", 225) } else { ("Column", 150) };
  let tick_side = if bar_legend_ticks_left(position, row) {
    "Left"
  } else {
    "Right"
  };
  let ticks = (0..5)
    .map(|i| {
      let group = (0..5)
        .map(|j| format!("{}/20", 4 * i + j))
        .collect::<Vec<_>>()
        .join(", ");
      format!("{{{group}}}")
    })
    .collect::<Vec<_>>()
    .join(", ");
  let source = format!(
    "BarLegend[{{ColorDataFunction[\"MidShiftBalancedHue\", \
     \"ThemeGradients\", {{0, 1}}, \
     Blend[\"MidShiftBalancedHue\", #1] &][#1] &, {{0, 1}}}}, \
     LabelStyle -> {{}}, LegendLayout -> \"{layout}\", \
     LegendMarkerSize -> {size}, \"ColorFunctionShading\" -> None, \
     OpacityFunction -> None, \"OpacityFunctionTicks\" -> None, \
     \"OpacityFunctionSize\" -> Scaled[0.5], \
     \"OpacityFunctionRange\" -> {{0, 1}}, \
     Charting`TickLabels -> {{\"-π\", \"-π/2\", \"0\", \"π/2\", \"π\"}}, \
     Ticks -> {{{{0., 0.25, 0.5, 0.75, 1.}}, {{{ticks}}}}}, \
     Charting`TickSide -> {tick_side}, ColorFunctionScaling -> True]"
  );
  let bar = crate::syntax::string_to_expr(&source).ok()?;
  let bar = crate::evaluator::evaluate_expr_to_expr(&bar).ok()?;
  Some(call(
    "Placed",
    vec![bar, position.clone(), id_expr("Identity")],
  ))
}

/// `Above`, `Top`, `Below` or `Bottom`: a placement on the edge above or
/// below the plot.
fn is_vertical_edge(e: &Expr) -> bool {
  matches!(e, Expr::Identifier(s)
    if matches!(s.as_str(), "Above" | "Top" | "Below" | "Bottom"))
}

/// Whether a placed bar legend puts its ticks on its left side. Beside the
/// plot (a `Column`), the placement is read as a point `{h, v}` of the
/// plot's unit square (`Left`/`Before` 0, `Center` 0.5, `Right`/`After`
/// 1; `Bottom`/`Below` 0, `Top`/`Above` 1, and the first point of a
/// `{pos, anchor}` pair or of `Scaled[…]`): the ticks go left above the
/// diagonal, `v > h`, and on it in its lower-left half. Above or below the
/// plot (a `Row`, whose first coordinate is the vertical edge) they go
/// left on the top edge.
fn bar_legend_ticks_left(position: &Expr, row: bool) -> bool {
  let coordinate = |e: &Expr, vertical: bool| -> Option<f64> {
    match e {
      Expr::Identifier(s) => match s.as_str() {
        "Left" | "Before" if !vertical => Some(0.0),
        "Right" | "After" if !vertical => Some(1.0),
        "Bottom" | "Below" if vertical => Some(0.0),
        "Top" | "Above" if vertical => Some(1.0),
        "Center" => Some(0.5),
        _ => None,
      },
      other => crate::functions::math_ast::try_eval_to_f64(other),
    }
  };
  let point = |e: &Expr| -> Option<(f64, f64)> {
    let pair = match e {
      Expr::Identifier(s) => {
        let h = if matches!(s.as_str(), "Left" | "Before") {
          0.0
        } else {
          1.0
        };
        return Some((h, 0.5));
      }
      Expr::FunctionCall { name, args }
        if name == "Scaled" && args.len() == 1 =>
      {
        &args[0]
      }
      // `{pos, anchor}`: where the legend's anchor point is put.
      Expr::List(items)
        if items.len() == 2 && matches!(&items[0], Expr::List(_)) =>
      {
        &items[0]
      }
      other => other,
    };
    let Expr::List(p) = pair else { return None };
    if p.len() != 2 {
      return None;
    }
    Some((coordinate(&p[0], false)?, coordinate(&p[1], true)?))
  };
  if row {
    let edge = match position {
      Expr::List(items) if !items.is_empty() => &items[0],
      other => other,
    };
    return matches!(edge, Expr::Identifier(s) if s == "Above" || s == "Top");
  }
  match point(position) {
    Some((h, v)) => v > h || (v == h && h < 0.5),
    None => false,
  }
}

/// The arguments with every option list (`{PlotStyle -> Red, …}`, possibly
/// nested) after the first argument spliced in as separate options, or
/// `None` when there is none. A plot's `OptionsPattern[]` accepts its
/// options grouped in lists, as in `ListPlot[data, {PlotStyle -> Red}]`.
/// A function plot's first range comes before any options: a list of rules
/// there is a malformed range, not options (`skip` is 2 then).
fn with_spliced_option_lists(args: &[Expr], skip: usize) -> Option<Vec<Expr>> {
  fn is_option_list(e: &Expr) -> bool {
    match e {
      Expr::List(items) => {
        !items.is_empty()
          && items.iter().all(|i| {
            matches!(i, Expr::Rule { .. } | Expr::RuleDelayed { .. })
              || is_option_list(i)
          })
      }
      _ => false,
    }
  }
  fn splice(e: &Expr, out: &mut Vec<Expr>) {
    match e {
      Expr::List(items) => items.iter().for_each(|i| splice(i, out)),
      other => out.push(other.clone()),
    }
  }
  if !args.iter().skip(skip).any(is_option_list) {
    return None;
  }
  let mut out = args[..skip].to_vec();
  for arg in &args[skip..] {
    if is_option_list(arg) {
      splice(arg, &mut out);
    } else {
      out.push(arg.clone());
    }
  }
  Some(out)
}

/// The first range of a function plot that is not of the form
/// `{x, xmin, xmax}`, as written, for `head::pllim`. Only the positions
/// before the options are ranges: one for the 1D plots, two for the 2D ones
/// (one or two for a parametric plot's parameters).
fn malformed_range(name: &str, args: &[Expr]) -> Option<Expr> {
  let ranges = match name {
    "Plot" | "LogPlot" | "LogLinearPlot" | "LogLogPlot" | "PolarPlot"
    | "DiscretePlot" | "ComplexPlot" | "ComplexPlot3D" => 1,
    "Plot3D" | "ContourPlot" | "DensityPlot" | "RegionPlot" | "VectorPlot"
    | "StreamPlot" | "VectorDensityPlot" | "StreamDensityPlot"
    | "SphericalPlot3D" | "ParametricPlot" | "ParametricPlot3D" => 2,
    "DiscretePlot3D" | "RevolutionPlot3D" => 2,
    "ContourPlot3D" | "VectorPlot3D" | "StreamPlot3D" | "DensityPlot3D"
    | "RegionPlot3D" => 3,
    _ => return None,
  };
  // A parametric plot's second parameter is optional.
  let optional_from = if matches!(name, "ParametricPlot" | "ParametricPlot3D") {
    1
  } else {
    ranges
  };
  // A discrete plot also takes `{n, max}` and `{n, min, max, step}`. A
  // region `x ∈ reg` is a range too (not drawn by Woxi yet).
  let discrete = matches!(name, "DiscretePlot" | "DiscretePlot3D");
  let lengths = if discrete { 2..=4 } else { 3..=3 };
  let check = |(i, spec): (usize, &Expr)| {
    let value = match spec {
      Expr::Rule { .. } | Expr::RuleDelayed { .. } => return None,
      Expr::List(_) => spec.clone(),
      _ => crate::evaluator::evaluate_expr_to_expr(spec)
        .unwrap_or_else(|_| spec.clone()),
    };
    match &value {
      // A parametric plot's surplus argument is no range at all.
      _ if i >= optional_from && !matches!(spec, Expr::List(_)) => None,
      Expr::List(items)
        if lengths.contains(&items.len())
          && (!discrete || matches!(&items[0], Expr::Identifier(_))) =>
      {
        None
      }
      Expr::FunctionCall { name, .. } if name == "Element" => None,
      // DiscretePlot3D reports a list that is too long as `itform`
      // itself.
      Expr::List(items) if name == "DiscretePlot3D" && items.len() > 4 => None,
      // A list is shown evaluated; anything else as written.
      Expr::List(_) => Some(value),
      _ => Some(spec.clone()),
    }
  };
  let specs = args.iter().skip(1).take(ranges).enumerate();
  // DiscretePlot3D checks its ranges from the last one.
  if name == "DiscretePlot3D" {
    specs.rev().find_map(check)
  } else {
    specs.clone().find_map(check)
  }
}

pub fn dispatch_plotting(
  name: &str,
  args: &[Expr],
) -> Option<Result<Expr, InterpreterError>> {
  // The legacy `PlotLegends`` package's `PlotLegend` option, once loaded.
  if crate::packages_list().iter().any(|p| p == "PlotLegends`")
    && let Some(result) =
      crate::functions::plot_legends_package::plot_with_legend(name, args)
  {
    return Some(result);
  }
  if matches!(name, "ListPlot" | "ListLinePlot")
    && let Some(unevaluated) = list_plot_option_misuse(name, args)
  {
    return Some(Ok(unevaluated));
  }
  if (name.ends_with("Plot") || name.ends_with("Plot3D"))
    && args.len() >= 2
    && let Some(spliced) = with_spliced_option_lists(
      args,
      if PLLD_HEADS.contains(&name) { 2 } else { 1 },
    )
  {
    // A call that stays unevaluated keeps its option lists as written.
    let result = dispatch_plotting(name, &spliced)?;
    return Some(match result {
      Ok(Expr::FunctionCall {
        name: ref head,
        args: ref kept,
      }) if head == name
        && kept.len() == spliced.len()
        && kept.iter().zip(&spliced).all(|(a, b)| {
          crate::evaluator::pattern_matching::expr_equal(a, b)
        }) =>
      {
        Ok(unevaluated(name, args))
      }
      other => other,
    });
  }
  if (name.ends_with("Plot") || name.ends_with("Plot3D"))
    && args.len() >= 2
    && let Some(result) = with_dynamic_options_unwrapped(name, args)
  {
    return Some(result);
  }
  if PLLD_HEADS.contains(&name)
    && args.len() >= 2
    && let Some(renamed) = with_symbol_iterators(args)
  {
    return dispatch_plotting(name, &renamed);
  }
  // The function plots hold their arguments, but Wolfram evaluates their
  // options once up front (see `with_evaluated_options`).
  if PLLD_HEADS.contains(&name)
    && args.len() >= 2
    && let Some(evaluated) = with_evaluated_options(args)
  {
    return dispatch_plotting(name, &evaluated);
  }
  // A range like `{x, 1, 1}` has nothing to sample. The check sits here,
  // ahead of `quiet_plot`, because the plot bodies run with messages
  // suppressed — and in one place, so every plot head refuses alike.
  if PLLD_HEADS.contains(&name)
    && args.len() >= 2
    && args.iter().skip(1).any(|a| {
      crate::functions::plot::degenerate_iterator(
        plld_message_head(name),
        a,
        name == "RegionPlot3D",
      )
    })
  {
    // RevolutionPlot3D gives up with `$Failed` rather than staying
    // unevaluated.
    if name == "RevolutionPlot3D" {
      return Some(Ok(fail_expr()));
    }
    return Some(Ok(call(name, args.to_vec())));
  }
  // `{z, r}` is the square `{z, -|r| (1 + I), |r| (1 + I)}`.
  if matches!(name, "ComplexPlot" | "ComplexPlot3D")
    && let Some(Expr::List(items)) = args.get(1)
    && items.len() == 2
    && matches!(&items[0], Expr::Identifier(_))
  {
    let half = crate::evaluator::evaluate_expr_to_expr(&times(vec![
      call1("Abs", items[1].clone()),
      plus(vec![Expr::Integer(1), id_expr("I")]),
    ]))
    .ok()?;
    let low =
      crate::evaluator::evaluate_expr_to_expr(&neg(half.clone())).ok()?;
    let mut expanded = args.to_vec();
    expanded[1] = Expr::List(vec![items[0].clone(), low, half].into());
    return dispatch_plotting(name, &expanded);
  }
  // A range spec held by the plot (all of them are HoldAll) that is not
  // written as a list is evaluated to the one it names:
  // `Plot[f, range /. settings]` with `range` a stored `{x, 0, 2}`.
  if matches!(
    name,
    "Plot"
      | "LogPlot"
      | "LogLinearPlot"
      | "LogLogPlot"
      | "ParametricPlot"
      | "PolarPlot"
      | "Plot3D"
      | "ContourPlot"
      | "DensityPlot"
      | "ParametricPlot3D"
      | "RegionPlot"
  ) && args.len() >= 2
  {
    let is_option =
      |e: &Expr| matches!(e, Expr::Rule { .. } | Expr::RuleDelayed { .. });
    // Only options after the function: no range at all.
    if is_option(&args[1]) && name == "Plot" {
      crate::emit_message(&format!(
        "{name}::argr: {name} called with 1 argument; 2 arguments are expected."
      ));
      return Some(Ok(call(name, args.to_vec())));
    }
    let mut expanded = args.to_vec();
    let mut changed = false;
    for spec in expanded.iter_mut().skip(1) {
      if is_option(spec) {
        break;
      }
      if !matches!(spec, Expr::List(_))
        && let Ok(value @ Expr::List(_)) =
          crate::evaluator::evaluate_expr_to_expr(spec)
      {
        *spec = value;
        changed = true;
      }
    }
    if changed {
      return dispatch_plotting(name, &expanded);
    }
  }
  // A range that is no list at all (`Plot[f, Infinity]`, `Plot3D[f, 2, 3]`)
  // is `head::pllim`, and the call stays unevaluated.
  if let Some(shown) = malformed_range(name, args) {
    use crate::syntax::MessagePiece;
    // RegionPlot3D gives up silently, leaving its internal call behind.
    if name == "RegionPlot3D" {
      return Some(Ok(call(
        "System`SampledPlotsDump`iRegionPlot3D",
        args.to_vec(),
      )));
    }
    // DensityPlot3D names no range: any malformed one is `invlvar`.
    if name == "DensityPlot3D" {
      crate::emit_message(
        "DensityPlot3D::invlvar: A sequence of variables of the form {x, \
         xmin, xmax} or vars ∈ region is expected beyond position 1.",
      );
      return Some(Ok(call(name, args.to_vec())));
    }
    crate::emit_message(&crate::syntax::format_message_pieces(&[
      MessagePiece::Text(format!("{name}::pllim: Range specification ")),
      MessagePiece::Expr(&shown),
      MessagePiece::Text(" is not of the form {x, xmin, xmax}.".to_string()),
    ]));
    // RevolutionPlot3D leaves its internal implementation call behind.
    if name == "RevolutionPlot3D" {
      return Some(Ok(call(
        "Graphics`RevolutionPlot3DDump`revolutionPlot3D",
        args.to_vec(),
      )));
    }
    return Some(Ok(call(name, args.to_vec())));
  }
  // A number or a string in place of a range's variable makes the plots
  // that localize their variables report it (`novar`, whose text asks for a
  // second item that the message never gets) and fail.
  let localizing = matches!(
    name,
    "Plot3D"
      | "ContourPlot"
      | "DensityPlot"
      | "RegionPlot"
      | "VectorPlot"
      | "StreamPlot"
      | "VectorDensityPlot"
      | "StreamDensityPlot"
      | "LineIntegralConvolutionPlot"
      | "RevolutionPlot3D"
      | "SphericalPlot3D"
      | "LogPlot"
      | "LogLinearPlot"
      | "LogLogPlot"
      | "PolarPlot"
  ) || (matches!(name, "ParametricPlot" | "ParametricPlot3D")
    && matches!(args.get(2), Some(Expr::List(_))));
  if localizing
    && let Some(var) = args
      .iter()
      .skip(1)
      .take(2)
      .filter_map(|range| match range {
        Expr::List(range) if range.len() == 3 => Some(&range[0]),
        _ => None,
      })
      .find_map(non_variable_value)
  {
    use crate::syntax::MessagePiece;
    crate::emit_message(
      "StringForm::sfr: Item 2 requested in \"`1` cannot be interpreted. The \
       operator `2` requires a subscript with a variable specification.\" out \
       of range; 1 items available.",
    );
    crate::emit_message(&crate::syntax::format_message_pieces(&[
      MessagePiece::Text("Internal`LocalizedBlock::novar: ".into()),
      MessagePiece::Expr(&var),
      MessagePiece::Text(
        " cannot be interpreted. The operator `2` requires a subscript \
         with a variable specification."
          .into(),
      ),
    ]));
    return Some(Ok(fail_expr()));
  }
  // A one-range plot whose variable is a number or a string gives up:
  // `$Failed` for the real plots, unevaluated for the complex ones.
  if matches!(
    name,
    "Plot"
      | "ParametricPlot"
      | "ParametricPlot3D"
      | "ComplexPlot"
      | "ComplexPlot3D"
  ) && let Some(Expr::List(range)) = args.get(1)
    && range.len() == 3
    && non_variable_value(&range[0]).is_some()
  {
    return Some(Ok(if name.starts_with("Complex") {
      call(name, args.to_vec())
    } else {
      fail_expr()
    }));
  }
  // A complex plot's two corners must differ in both their real and their
  // imaginary part, or they span no rectangle.
  if matches!(name, "ComplexPlot" | "ComplexPlot3D")
    && args.len() >= 2
    && crate::functions::plot::degenerate_complex_corners(name, &args[1])
  {
    return Some(Ok(call(name, args.to_vec())));
  }
  if let Some(result) = with_bar_legend(name, args) {
    return Some(result);
  }
  match name {
    #[cfg(not(target_arch = "wasm32"))]
    "Run" if args.len() == 1 => {
      if let Expr::String(cmd) = &args[0] {
        use std::process::Command;
        let status = Command::new("sh").arg("-c").arg(cmd).status();
        Some(match status {
          Ok(s) => {
            let code = s.code().unwrap_or(-1) as i128;
            Ok(Expr::Integer(code * 256))
          }
          Err(e) => Err(InterpreterError::EvaluationError(format!(
            "Run: failed to execute command: {e}"
          ))),
        })
      } else {
        Some(Err(InterpreterError::EvaluationError(
          "Run expects a string argument".into(),
        )))
      }
    }
    "Plot" if args.len() >= 2 => {
      Some(quiet_plot(|| crate::functions::plot::plot_ast(args)))
    }
    // RulePlot[CellularAutomaton[rule]] draws each neighborhood and its
    // result. The other systems (substitution systems, Turing machines)
    // still produce an empty Graphics placeholder so the expected
    // `-Graphics-` output renders; anything that is not a system
    // (`RulePlot[x]`, a bare rule number) stays unevaluated, as in WL.
    "RulePlot"
      if matches!(args.first(), Some(Expr::FunctionCall { name, .. })
      if matches!(
        name.as_str(),
        "CellularAutomaton"
          | "SubstitutionSystem"
          | "TuringMachine"
          | "MultiwaySystem"
      )) =>
    {
      Some(quiet_plot(|| {
        if let Some(result) =
          crate::functions::rule_plot::rule_plot_graphics(args)
        {
          return result;
        }
        crate::functions::graphics::show_ast(&[call1(
          "Graphics",
          Expr::List(vec![].into()),
        )])
      }))
    }
    "RulePlot" if !args.is_empty() => Some(Ok(unevaluated(name, args))),
    // ReImPlot[f, {x, xmin, xmax}, opts...] plots Re[f] and Im[f] on the
    // same axes. We forward to Plot[{Re[f], Im[f]}, …]. When f is a list,
    // splat the real and imaginary parts across all entries. Falls through
    // to the symbolic form when the second argument isn't a valid plot
    // range spec.
    "ReImPlot"
      if args.len() >= 2
        && matches!(
          &args[1],
          Expr::List(items) if items.len() == 3 && matches!(&items[0], Expr::Identifier(_))
        ) =>
    {
      let reim_list = match &args[0] {
        Expr::List(items) => {
          let mut out: Vec<Expr> = Vec::with_capacity(items.len() * 2);
          for it in items {
            out.push(call1("Re", it.clone()));
            out.push(call1("Im", it.clone()));
          }
          Expr::List(out.into())
        }
        f => Expr::List(
          vec![call1("Re", f.clone()), call1("Im", f.clone())].into(),
        ),
      };
      let functions = match &args[0] {
        Expr::List(items) => items.len(),
        _ => 1,
      };
      let mut new_args = Vec::with_capacity(args.len() + 1);
      new_args.push(reim_list);
      new_args.extend(args[1..].iter().cloned());
      // Wolfram draws each function's real and imaginary parts in the
      // function's color, the imaginary part dotted.
      let styled = args[2..].iter().any(|opt| {
        crate::functions::graphics::option_name_value(opt)
          .is_some_and(|(name, _)| name == "PlotStyle")
      });
      if !styled {
        let palette = crate::functions::plot::PLOT_COLORS_RGB;
        let mut styles = Vec::with_capacity(2 * functions);
        for k in 0..functions {
          let (r, g, b) = palette[k % palette.len()];
          let color = Expr::FunctionCall {
            name: "RGBColor".into(),
            args: vec![Expr::Real(r), Expr::Real(g), Expr::Real(b)].into(),
          };
          styles.push(color.clone());
          styles.push(Expr::FunctionCall {
            name: "Directive".into(),
            args: vec![
              color,
              call1(
                "Dashing",
                Expr::List(
                  vec![Expr::Integer(0), Expr::Identifier("Small".into())]
                    .into(),
                ),
              ),
            ]
            .into(),
          });
        }
        new_args.push(Expr::Rule {
          pattern: Box::new(Expr::Identifier("PlotStyle".into())),
          replacement: Box::new(Expr::List(styles.into())),
        });
      }
      Some(quiet_plot(|| crate::functions::plot::plot_ast(&new_args)))
    }
    // ComplexContourPlot[f, {z, zmin, zmax}, opts...] is ContourPlot of f
    // over the rectangle zmin..zmax of the complex plane, with z = x + I y.
    // A real-valued f (or list of them, or equations) gives its level
    // curves directly.
    "ComplexContourPlot"
      if args.len() >= 2
        && matches!(
          &args[1],
          Expr::List(items) if items.len() == 3 && matches!(&items[0], Expr::Identifier(_))
        ) =>
    {
      let Expr::List(iter) = &args[1] else {
        unreachable!()
      };
      let Expr::Identifier(zvar) = &iter[0] else {
        unreachable!()
      };
      let corner = |e: &Expr| {
        let v = crate::evaluator::evaluate_expr_to_expr(e).ok()?;
        crate::functions::math_ast::try_extract_complex_f64(&v)
      };
      let (Some((re0, im0)), Some((re1, im1))) =
        (corner(&iter[1]), corner(&iter[2]))
      else {
        return Some(Ok(unevaluated(name, args)));
      };
      let (xs, ys) = (
        Expr::Identifier("ComplexContourPlot`x".into()),
        Expr::Identifier("ComplexContourPlot`y".into()),
      );
      let z = Expr::FunctionCall {
        name: "Plus".into(),
        args: vec![
          xs.clone(),
          Expr::FunctionCall {
            name: "Times".into(),
            args: vec![Expr::Identifier("I".into()), ys.clone()].into(),
          },
        ]
        .into(),
      };
      let body = crate::functions::plot::substitute_var(&args[0], zvar, &z);
      let range = |v: Expr, lo: f64, hi: f64| {
        Expr::List(vec![v, Expr::Real(lo), Expr::Real(hi)].into())
      };
      let mut new_args = vec![body, range(xs, re0, re1), range(ys, im0, im1)];
      new_args.extend(args[2..].iter().cloned());
      Some(quiet_plot(|| {
        crate::functions::field_plot::contour_plot_ast(&new_args)
      }))
    }
    // AbsArgPlot[f, {x, xmin, xmax}, opts...] plots Abs[f] colored by
    // Arg[f] on the cyclic "MidShiftBalancedHue" gradient (red where f is
    // positive, cyan where it is negative), as Wolfram does: it is Plot of
    // Abs[f] with that ColorFunction.
    "AbsArgPlot"
      if args.len() >= 2
        && matches!(
          &args[1],
          Expr::List(items) if items.len() == 3 && matches!(&items[0], Expr::Identifier(_))
        ) =>
    {
      let Expr::List(iter) = &args[1] else {
        unreachable!()
      };
      let var = iter[0].clone();
      let stops: Vec<Expr> =
        crate::functions::field_plot::MID_SHIFT_BALANCED_HUE
          .iter()
          .map(|&(l, a, b)| Expr::FunctionCall {
            name: "LABColor".into(),
            args: vec![Expr::Real(l), Expr::Real(a), Expr::Real(b)].into(),
          })
          .collect();
      let pi = Expr::Identifier("Pi".into());
      // (Arg[f] + Pi) / (2 Pi)
      let t = Expr::FunctionCall {
        name: "Times".into(),
        args: vec![
          Expr::FunctionCall {
            name: "Plus".into(),
            args: vec![call1("Arg", args[0].clone()), pi.clone()].into(),
          },
          Expr::FunctionCall {
            name: "Power".into(),
            args: vec![
              Expr::FunctionCall {
                name: "Times".into(),
                args: vec![Expr::Integer(2), pi].into(),
              },
              Expr::Integer(-1),
            ]
            .into(),
          },
        ]
        .into(),
      };
      let color_function = Expr::FunctionCall {
        name: "Function".into(),
        args: vec![
          Expr::List(vec![var, Expr::Identifier("AbsArgPlot`y".into())].into()),
          Expr::FunctionCall {
            name: "Blend".into(),
            args: vec![Expr::List(stops.into()), t].into(),
          },
        ]
        .into(),
      };
      let rule = |name: &str, value: Expr| Expr::Rule {
        pattern: Box::new(Expr::Identifier(name.into())),
        replacement: Box::new(value),
      };
      let mut new_args = vec![call1("Abs", args[0].clone())];
      new_args.extend(args[1..].iter().cloned());
      new_args.push(rule("ColorFunction", color_function));
      new_args.push(rule(
        "ColorFunctionScaling",
        Expr::Identifier("False".into()),
      ));
      Some(quiet_plot(|| crate::functions::plot::plot_ast(&new_args)))
    }
    // Manipulate holds its arguments (see core_eval.rs) and, in a text
    // front-end, simply echoes itself back with the body and variable
    // specs preserved. A non-list variable spec emits a Manipulate::vsform
    // message but the expression is still returned unchanged.
    "Manipulate" => Some(crate::functions::graphics::manipulate_ast(args)),
    // Animate is a Manipulate with animator controls (wolframscript
    // evaluates it to one).
    "Animate" => crate::functions::graphics::animate_to_manipulate(args).map(
      |m| match &m {
        Expr::FunctionCall { args, .. } => {
          crate::functions::graphics::manipulate_ast(args)
        }
        _ => Ok(m),
      },
    ),
    // ControllerManipulate is a Manipulate run from a controller alone.
    "ControllerManipulate" => {
      let mut full = args.to_vec();
      for (option, value) in [
        ("AppearanceElements", "None"),
        ("ControllerMethod", "Automatic"),
        ("ControlType", "None"),
        ("Paneled", "False"),
        ("SynchronousUpdating", "True"),
      ] {
        full.push(Expr::Rule {
          pattern: Box::new(Expr::Identifier(option.to_string())),
          replacement: Box::new(Expr::Identifier(value.to_string())),
        });
      }
      Some(crate::functions::graphics::manipulate_ast(&full))
    }
    // Control holds its argument (see core_eval.rs) and echoes itself back
    // with the variable spec's bounds evaluated. Playground / Studio detect
    // the held Control[…] and render an interactive control widget.
    "Control" => Some(crate::functions::graphics::control_ast(args)),
    // GeometricScene holds its arguments (see core_eval.rs) and evaluates
    // the point-definition rules in order, leaving the primitives symbolic
    // until a `["Graphics"]` property call resolves them (see
    // apply_curried_call in function_application.rs).
    "GeometricScene" if args.len() == 2 || args.len() == 3 => {
      Some(crate::functions::graphics::geometric_scene_ast(args))
    }
    "Plot3D" if args.len() >= 3 => {
      let domain = crate::functions::fem2d::region_domain_args(args);
      let args = domain.as_deref().unwrap_or(args);
      Some(quiet_plot(|| crate::functions::plot3d::plot3d_ast(args)))
    }
    "ParametricPlot3D" if args.len() >= 2 => Some(quiet_plot(|| {
      crate::functions::plot3d::parametric_plot3d_ast(args)
    })),
    "Graphics" if !args.is_empty() => {
      // Keep Graphics as a FunctionCall during evaluation so that Show[]
      // can merge primitives from multiple Graphics expressions.
      // Rendering to SVG happens at the output stage via render_graphics_fc_if_needed.
      None
    }
    "GeoGraphics" if !args.is_empty() => Some(quiet_plot(|| {
      crate::functions::geographics::geographics_ast(args)
    })),
    "GeoRegionValuePlot" if !args.is_empty() => Some(quiet_plot(|| {
      crate::functions::geographics::geo_region_value_plot_ast(args)
    })),
    "GeoHistogram" if !args.is_empty() => Some(quiet_plot(|| {
      crate::functions::geographics::geo_histogram_ast(args)
    })),
    "Show" if !args.is_empty() => {
      Some(crate::functions::graphics::show_ast(args))
    }
    "GraphicsRow" if !args.is_empty() => {
      use crate::functions::graphics::{graphics_row_ast, layout_at_show_size};
      Some(layout_at_show_size(args, graphics_row_ast))
    }
    "GraphicsColumn" if !args.is_empty() => {
      use crate::functions::graphics::{
        graphics_column_ast, layout_at_show_size,
      };
      Some(layout_at_show_size(args, graphics_column_ast))
    }
    "GraphicsGrid" if !args.is_empty() => {
      use crate::functions::graphics::{
        graphics_grid_ast, layout_at_show_size,
      };
      Some(layout_at_show_size(args, graphics_grid_ast))
    }
    // The pre-6 `GraphicsArray` is laid out by `GraphicsGrid`, which
    // superseded it.
    "GraphicsArray" if !args.is_empty() => {
      use crate::functions::graphics::{
        graphics_array_ast, layout_at_show_size,
      };
      Some(layout_at_show_size(args, graphics_array_ast))
    }
    // Overlay is a display wrapper, not a picture: `Head[Overlay[…]]` is
    // `Overlay`, and it echoes as `Overlay[{-Graphics-, …}]`. Returning
    // None keeps it symbolic; the output stage composes the stacked
    // picture (see `expr_to_svg`'s `Overlay` arm).
    "Overlay" if !args.is_empty() => None,
    "PlotGrid" if !args.is_empty() => {
      Some(crate::functions::graphics::plot_grid_ast(args))
    }
    "TreeForm" if !args.is_empty() => {
      // TreeForm stays as a wrapper in OutputForm (matching wolframscript)
      Some(Ok(unevaluated("TreeForm", args)))
    }
    "TreeGraph" if !args.is_empty() => {
      Some(crate::functions::tree_form::tree_graph_ast(args))
    }
    // Like `Graphics`, `Graphics3D[…]` stays symbolic while it is
    // evaluated: it is drawn where it is shown (the output stage, a
    // layout, an inset or `Show`), not once for every intermediate piece.
    "Graphics3D" if !args.is_empty() => None,
    "KochCurve" if !args.is_empty() => {
      Some(crate::functions::graphics::koch_curve_ast(args))
    }
    "HilbertCurve" if !args.is_empty() => {
      Some(crate::functions::graphics::hilbert_curve_ast(args))
    }
    "PeanoCurve" if !args.is_empty() => {
      Some(crate::functions::graphics::peano_curve_ast(args))
    }
    "SierpinskiCurve" if !args.is_empty() => {
      Some(crate::functions::graphics::sierpinski_curve_ast(args))
    }
    "LinearGradientFilling" => Some(
      crate::functions::graphics::linear_gradient_filling_ast(args),
    ),
    "DropShadowing" => {
      Some(crate::functions::graphics::drop_shadowing_ast(args))
    }
    "ListPlot3D" if !args.is_empty() => Some(
      not_an_array(name, args, " or a list of valid arrays").map_or_else(
        || {
          crate::functions::plot3d::list_plot3d_report_invalid_data_range(args);
          match quiet_plot(|| crate::functions::plot3d::list_plot3d_ast(args)) {
            // Data with no surface to draw (`{}`, `{{}}`) is no array either.
            Err(InterpreterError::EvaluationError(_)) => {
              let shown = crate::evaluator::evaluate_function_call_ast(
                "N",
                std::slice::from_ref(&args[0]),
              )
              .unwrap_or_else(|_| args[0].clone());
              crate::emit_message(&crate::syntax::format_message_with_expr(
                "ListPlot3D::arrayerr: ",
                &shown,
                " must be a valid array or a list of \
               valid arrays.",
              ));
              Ok(unevaluated(name, args))
            }
            other => other,
          }
        },
        Ok,
      ),
    ),
    "ListSurfacePlot3D" if !args.is_empty() => Some(quiet_plot(|| {
      crate::functions::plot3d::list_surface_plot3d_ast(args)
    })),
    "ListContourPlot3D" if !args.is_empty() => Some(quiet_plot(|| {
      crate::functions::plot3d::list_contour_plot3d_ast(args)
    })),
    "ListPointPlot3D" if !args.is_empty() => Some(invalid_dataset(
      name,
      args,
      "ldata",
      "is not a valid dataset or list of datasets.",
      true,
      || quiet_plot(|| crate::functions::plot3d::list_point_plot3d_ast(args)),
    )),
    "ListLinePlot3D" if !args.is_empty() => Some(invalid_dataset(
      name,
      args,
      "ldata",
      "is not a valid dataset or list of datasets.",
      true,
      || quiet_plot(|| crate::functions::plot3d::list_line_plot3d_ast(args)),
    )),
    "RevolutionPlot3D" if args.len() >= 2 => Some(quiet_plot(|| {
      crate::functions::plot3d::revolution_plot3d_ast(args)
    })),
    "RegionPlot3D" if args.len() >= 4 => Some(quiet_plot(|| {
      crate::functions::plot3d::region_plot3d_ast(args)
    })),
    "SphericalPlot3D" if args.len() >= 3 => Some(quiet_plot(|| {
      crate::functions::plot3d::spherical_plot3d_ast(args)
    })),
    // A list of datasets that also holds a bare atom (`Null` from an `If`
    // without an else branch) is no valid data: unevaluated with
    // `head::lpn`, as in wolframscript.
    "ListPlot" | "ListLinePlot" | "ListLogPlot" | "ListLogLogPlot"
    | "ListLogLinearPlot"
      if !args.is_empty()
        && crate::functions::list_plot::datasets_mixed_with_atoms(&args[0]) =>
    {
      invalid_plot_range_message(args);
      emit_lpn(name, &args[0]);
      Some(Ok(unevaluated(name, args)))
    }
    "ListPlot" | "ListLinePlot"
      if !args.is_empty()
        && let Some(rewritten) =
          crate::functions::list_plot::expand_highlighted_data(args) =>
    {
      Some(crate::evaluator::evaluate_function_call_ast(
        name, &rewritten,
      ))
    }
    "ListPlot" if !args.is_empty() => {
      // Data that is no list (once every data form ListPlot accepts has been
      // tried) leaves the call unevaluated with ListPlot::lpn, as in
      // wolframscript.
      invalid_plot_range_message(args);
      Some(lpn_for_non_list(
        name,
        args,
        quiet_plot(|| crate::functions::list_plot::list_plot_ast(args)),
      ))
    }
    "DiscretePlot" if args.len() >= 2 => Some(
      match crate::functions::list_plot::discrete_plot_bad_iterator(args) {
        Some(unevaluated) => Ok(unevaluated),
        None => {
          quiet_plot(|| crate::functions::list_plot::discrete_plot_ast(args))
        }
      },
    ),
    "DiscretePlot3D" if args.len() >= 3 => Some(
      match crate::functions::plot3d::discrete_plot3d_bad_iterator(args) {
        Some(unevaluated) => Ok(unevaluated),
        None => {
          quiet_plot(|| crate::functions::plot3d::discrete_plot3d_ast(args))
        }
      },
    ),
    "ListLinePlot" if !args.is_empty() => {
      // Match wolframscript: if the first argument doesn't evaluate
      // to a List, emit `ListLinePlot::lpn` (outside Quiet) and
      // return the call unevaluated. wolframscript on
      // `ListLinePlot[list]` prints the message and leaves the
      // expression symbolic.
      invalid_plot_range_message(args);
      match crate::evaluator::evaluate_expr_to_expr(&args[0]) {
        // A TimeSeries / TemporalData, an Association or labeled
        // `data -> labels` is a valid (non-List) data source, and so is a display wrapper
        // (`Tooltip`, `Style`, ...) around any of those.
        Ok(evaluated)
          if {
            let stripped =
              crate::functions::list_plot::strip_plot_data_display_wrapper(
                &evaluated,
              );
            // `data -> labels` labels the points.
            !matches!(
              stripped,
              Expr::List(_) | Expr::Association(_) | Expr::Rule { .. }
            ) && crate::functions::timeseries_ast::temporal_paths(&stripped)
              .is_none()
              && crate::functions::list_plot::interpolating_function_points(
                &stripped,
              )
              .is_none()
          } =>
        {
          emit_lpn("ListLinePlot", &evaluated);
          Some(Ok(unevaluated("ListLinePlot", args)))
        }
        _ => Some(quiet_plot(|| {
          crate::functions::list_plot::list_line_plot_ast(args)
        })),
      }
    }
    "ListFitPlot" if !args.is_empty() => {
      crate::functions::list_plot::list_fit_plot_method_message(args);
      Some(quiet_plot(|| {
        crate::functions::list_plot::list_fit_plot_ast(args)
      }))
    }
    // Data are a list (of data sets) or a distribution; a symbol, `Null`
    // and `Disk[]` are neither.
    "ProbabilityPlot"
      if !args.is_empty()
        && !matches!(&args[0], Expr::List(_))
        && !matches!(&args[0], Expr::FunctionCall { name, .. }
            if name.ends_with("Distribution")) =>
    {
      crate::emit_message(&crate::syntax::format_message_with_expr(
        &format!("{name}::ldata: "),
        &args[0],
        " is not a valid dataset, distribution or a valid list of datasets \
         and distributions.",
      ));
      Some(Ok(unevaluated(name, args)))
    }
    "QuantilePlot" if !args.is_empty() => Some(quiet_plot(|| {
      crate::functions::quantile_plot::quantile_plot_ast(args)
    })),
    "ProbabilityPlot" if !args.is_empty() => Some(quiet_plot(|| {
      crate::functions::quantile_plot::probability_plot_ast(args)
    })),
    // The reference scale is one of the seven named distributions.
    "ProbabilityScalePlot"
      if args.len() >= 2
        && !matches!(
          &args[1],
          Expr::Rule { .. } | Expr::RuleDelayed { .. }
        )
        && !matches!(&args[1], Expr::String(d) if matches!(d.as_str(),
          "Normal" | "Weibull" | "Exponential" | "LogNormal" | "Rayleigh"
            | "Frechet" | "Gumbel")) =>
    {
      crate::emit_message(&crate::syntax::format_message_pieces(&[
        crate::syntax::MessagePiece::Text(
          "ProbabilityScalePlot::ref: The reference distribution ".to_string(),
        ),
        crate::syntax::MessagePiece::Expr(&args[1]),
        crate::syntax::MessagePiece::Text(
          " is not \"Normal\", \"Weibull\", \"Exponential\", \"LogNormal\", \
           \"Rayleigh\", \"Frechet\" or \"Gumbel\"."
            .to_string(),
        ),
      ]));
      Some(Ok(unevaluated(name, args)))
    }
    "ProbabilityScalePlot" if !args.is_empty() => Some(quiet_plot(|| {
      crate::functions::quantile_plot::probability_scale_plot_ast(args)
    })),
    "AudioPlot" if !args.is_empty() => Some(quiet_plot(|| {
      crate::functions::list_plot::audio_plot_ast(args)
    })),
    "ListLogPlot" if !args.is_empty() => Some(lpn_for_non_list(
      name,
      args,
      quiet_plot(|| crate::functions::list_plot::list_log_plot_ast(args)),
    )),
    "ListLogLogPlot" if !args.is_empty() => Some(lpn_for_non_list(
      name,
      args,
      quiet_plot(|| crate::functions::list_plot::list_log_log_plot_ast(args)),
    )),
    "ListLogLinearPlot" if !args.is_empty() => Some(lpn_for_non_list(
      name,
      args,
      quiet_plot(|| {
        crate::functions::list_plot::list_log_linear_plot_ast(args)
      }),
    )),
    "ListPolarPlot" if !args.is_empty() => Some(lpn_for_non_list(
      name,
      args,
      quiet_plot(|| crate::functions::list_plot::list_polar_plot_ast(args)),
    )),
    // The step specification is checked before the data.
    "ListStepPlot"
      if args.len() >= 2
        && !matches!(
          &args[1],
          Expr::Rule { .. } | Expr::RuleDelayed { .. }
        )
        && !matches!(&args[1], Expr::Identifier(s)
          if matches!(s.as_str(), "Left" | "Right" | "Center")) =>
    {
      crate::emit_message(&crate::syntax::format_message_with_expr(
        "ListStepPlot::step: The step specification ",
        &args[1],
        " should be Right, Left or Center.",
      ));
      Some(Ok(unevaluated(name, args)))
    }
    "ListStepPlot" if !args.is_empty() => Some(lpn_for_non_list(
      name,
      args,
      quiet_plot(|| crate::functions::list_plot::list_step_plot_ast(args)),
    )),
    // Data that is no list is shown as the one dataset it would be.
    "StackedListPlot"
      if !args.is_empty() && !matches!(&args[0], Expr::List(_)) =>
    {
      emit_lpn(name, &Expr::List(vec![args[0].clone()].into()));
      Some(Ok(unevaluated(name, args)))
    }
    "StackedListPlot" if !args.is_empty() => Some(quiet_plot(|| {
      crate::functions::list_plot::stacked_list_plot_ast(args)
    })),
    "LogLogPlot" if args.len() >= 2 => Some(quiet_plot(|| {
      crate::functions::plot::log_log_plot_ast(args)
    })),
    "LogPlot" if args.len() >= 2 => {
      Some(quiet_plot(|| crate::functions::plot::log_plot_ast(args)))
    }
    "LogLinearPlot" if args.len() >= 2 => Some(quiet_plot(|| {
      crate::functions::plot::log_linear_plot_ast(args)
    })),
    "ParametricPlot" if args.len() >= 2 => Some(quiet_plot(|| {
      crate::functions::parametric_plot::parametric_plot_ast(args)
    })),
    "PolarPlot" if args.len() >= 2 => Some(quiet_plot(|| {
      crate::functions::parametric_plot::polar_plot_ast(args)
    })),
    "ComplexPlot" if args.len() >= 2 => Some(quiet_plot(|| {
      crate::functions::field_plot::complex_plot_ast(args)
    })),
    "ComplexListPlot" if !args.is_empty() => {
      match quiet_plot(|| {
        crate::functions::list_plot::complex_list_plot_ast(args)
      }) {
        // Data that is no list is `::ldata`, as in wolframscript.
        Err(InterpreterError::EvaluationError(msg))
          if msg == "ListPlot: first argument must be a list" =>
        {
          let shown = crate::evaluator::evaluate_expr_to_expr(&args[0])
            .unwrap_or_else(|_| args[0].clone());
          crate::emit_message(&crate::syntax::format_message_with_expr(
            "ComplexListPlot::ldata: ",
            &shown,
            " is not a valid dataset or list of \
             datasets.",
          ));
          Some(Ok(unevaluated(name, args)))
        }
        other => Some(other),
      }
    }
    // ComplexPlot3D[f, {z, zmin, zmax}] — plot |f(x + i y)| as a 3D
    // surface over the rectangle in the complex plane. We forward to
    // Plot3D with f's modulus and reuse its rendering. Falls through
    // when the iterator isn't a valid `{var, zmin, zmax}` triple.
    "ComplexPlot3D"
      if args.len() >= 2
        && matches!(
          &args[1],
          Expr::List(items) if items.len() == 3 && matches!(&items[0], Expr::Identifier(_))
        ) =>
    {
      let (zvar, z_lo, z_hi) = match &args[1] {
        Expr::List(items) => match &items[0] {
          Expr::Identifier(name) => {
            (name.clone(), items[1].clone(), items[2].clone())
          }
          _ => unreachable!(),
        },
        _ => unreachable!(),
      };
      let xv = "x".to_string();
      let yv = "y".to_string();
      // Substitute z -> x + I*y in f.
      let xy_expr = plus2(
        Expr::Identifier(xv.clone()),
        times2(id_expr("I"), Expr::Identifier(yv.clone())),
      );
      let body = crate::syntax::substitute_variable(&args[0], &zvar, &xy_expr);
      // A body that reaches `z` only through a stored value (`h = z^2`
      // plotted as `h`) is untouched by the substitution, so `z` is also
      // bound around it, the way Wolfram's `Block` localization does.
      let body = call(
        "Block",
        vec![
          Expr::List(
            vec![call("Set", vec![Expr::Identifier(zvar.clone()), xy_expr])]
              .into(),
          ),
          body,
        ],
      );
      // A mesh function of ComplexPlot3D takes the point z and the value
      // f[z], not Plot3D's {x, y, |f|}.
      let mesh_body = body.clone();
      let (mesh_x, mesh_y) = (xv.clone(), yv.clone());
      let complex_mesh_function = move |g: &Expr| {
        call(
          "Function",
          vec![
            Expr::List(
              vec![
                Expr::Identifier(mesh_x.clone()),
                Expr::Identifier(mesh_y.clone()),
                Expr::Identifier("ComplexPlot3D`h".to_string()),
              ]
              .into(),
            ),
            Expr::CurriedCall {
              func: Box::new(g.clone()),
              args: vec![
                plus2(
                  Expr::Identifier(mesh_x.clone()),
                  times2(id_expr("I"), Expr::Identifier(mesh_y.clone())),
                ),
                mesh_body.clone(),
              ],
            },
          ],
        )
      };
      let modulus = call1("Abs", body.clone());
      // Plot ranges: Re(zmin)..Re(zmax) and Im(zmin)..Im(zmax).
      // Evaluate them to concrete numbers so Plot3D's iterator parser
      // accepts them.
      let eval_part = |e: &Expr, part: &str| -> Expr {
        let wrapped = call1(part, e.clone());
        crate::evaluator::evaluate_expr_to_expr(&wrapped).unwrap_or(wrapped)
      };
      let mut plot_args = vec![
        modulus,
        Expr::List(
          vec![
            Expr::Identifier(xv),
            eval_part(&z_lo, "Re"),
            eval_part(&z_hi, "Re"),
          ]
          .into(),
        ),
        Expr::List(
          vec![
            Expr::Identifier(yv),
            eval_part(&z_lo, "Im"),
            eval_part(&z_hi, "Im"),
          ]
          .into(),
        ),
      ];
      // `PlotLegends` is not Plot3D's (which would legend the modulus):
      // it is taken off here and, for the default phase coloring, becomes
      // the phase color bar Wolfram attaches.
      let mut legend_position = None;
      let mut default_colors = true;
      for opt in &args[2..] {
        if let Expr::Rule {
          pattern,
          replacement,
        }
        | Expr::RuleDelayed {
          pattern,
          replacement,
        } = opt
          && let Expr::Identifier(key) = &**pattern
        {
          match key.as_str() {
            "PlotLegends" => {
              // The plot holds its options: `Placed[Automatic, p]` in a
              // `Table` over `p` is evaluated to the placement it names.
              let value = crate::evaluator::evaluate_expr_to_expr(replacement)
                .unwrap_or_else(|_| (**replacement).clone());
              legend_position =
                crate::functions::field_plot::automatic_legend_position(&value);
              continue;
            }
            "ColorFunction" => {
              default_colors = matches!(&**replacement,
                Expr::Identifier(v) if v == "Automatic");
            }
            "MeshFunctions" => {
              let value = crate::evaluator::evaluate_expr_to_expr(replacement)
                .unwrap_or_else(|_| (**replacement).clone());
              let fns = match &value {
                Expr::List(items) => {
                  items.iter().map(&complex_mesh_function).collect()
                }
                other => vec![complex_mesh_function(other)],
              };
              plot_args.push(Expr::Rule {
                pattern: pattern.clone(),
                replacement: Box::new(Expr::List(fns.into())),
              });
              continue;
            }
            _ => {}
          }
        }
        plot_args.push(opt.clone());
      }
      let legend = legend_position
        .filter(|_| default_colors)
        .and_then(|pos| complex_phase_bar_legend(&pos));
      Some(quiet_plot(|| {
        let plot = match crate::functions::plot3d::plot3d_ast(&plot_args) {
          Ok(g) => g,
          // When the function isn't numerically evaluable (e.g. symbolic
          // special functions), fall back to an empty Graphics3D so the
          // caller still gets a placeholder, matching wolframscript's
          // `-Graphics3D-` output.
          Err(_) => crate::functions::plot3d::graphics3d_ast(&[Expr::List(
            vec![].into(),
          )])?,
        };
        Ok(match &legend {
          Some(placed) => call("Legended", vec![plot, placed.clone()]),
          None => plot,
        })
      }))
    }
    // ComplexRegionPlot[pred, {z, zmin, zmax}] — plot the region in the
    // complex plane where pred holds. We substitute z → x + i·y and
    // forward to RegionPlot. `{z, r}` is treated as `{z, -r - r I, r + r I}`.
    "ComplexRegionPlot"
      if args.len() >= 2
        && matches!(
          &args[1],
          Expr::List(items) if (items.len() == 2 || items.len() == 3)
            && matches!(&items[0], Expr::Identifier(_))
        ) =>
    {
      // Limits must be machine complex numbers (`plln`) spanning a box with
      // distinct corners (`plld`); `{z, r}` names its half-width.
      if let Expr::List(items) = &args[1] {
        let spec =
          crate::syntax::format_expr(&args[1], crate::syntax::ExprForm::Output);
        let parts = |e: &Expr| {
          crate::evaluator::evaluate_function_call_ast(
            "N",
            std::slice::from_ref(e),
          )
          .ok()
          .and_then(|v| {
            crate::functions::list_helpers_ast::expr_to_complex_parts(&v)
          })
          .filter(|(re, im)| re.is_finite() && im.is_finite())
        };
        let plld = |shown: &Expr| {
          crate::emit_message(&crate::syntax::format_message_pieces(&[
            crate::syntax::MessagePiece::Text(
              "ComplexRegionPlot::plld: Corners for ".to_string(),
            ),
            crate::syntax::MessagePiece::Expr(shown),
            crate::syntax::MessagePiece::Text(format!(
              " in {spec} must have distinct machine-precision real and imaginary parts."
            )),
          ]));
          Some(Ok(unevaluated(name, args)))
        };
        if items.len() == 3 {
          let mut corners = Vec::new();
          for limit in &items[1..] {
            if let Some(c) = parts(limit) {
              corners.push(c);
            } else {
              crate::emit_message(&crate::syntax::format_message_pieces(&[
                crate::syntax::MessagePiece::Text(
                  "ComplexRegionPlot::plln: Limiting value ".to_string(),
                ),
                crate::syntax::MessagePiece::Expr(limit),
                crate::syntax::MessagePiece::Text(format!(
                  " in {spec} is not a machine-sized complex number."
                )),
              ]));
              return Some(Ok(unevaluated(name, args)));
            }
          }
          if corners[0].0 == corners[1].0 || corners[0].1 == corners[1].1 {
            return plld(&items[0]);
          }
        } else if parts(&items[1]).is_none_or(|(re, im)| re == 0.0 && im == 0.0)
        {
          return plld(&items[1]);
        }
      }
      let (zvar, z_lo, z_hi) = match &args[1] {
        Expr::List(items) => match &items[0] {
          Expr::Identifier(name) => {
            if items.len() == 3 {
              (name.clone(), items[1].clone(), items[2].clone())
            } else {
              // {z, r} → corners (-r - r·I, r + r·I)
              let r = items[1].clone();
              let neg_r = call1("Minus", r.clone());
              let corner_lo =
                plus2(neg_r.clone(), times2(neg_r.clone(), id_expr("I")));
              let corner_hi = plus2(r.clone(), times2(r, id_expr("I")));
              (name.clone(), corner_lo, corner_hi)
            }
          }
          _ => unreachable!(),
        },
        _ => unreachable!(),
      };
      let xv = "x".to_string();
      let yv = "y".to_string();
      let xy_expr = plus2(
        Expr::Identifier(xv.clone()),
        times2(id_expr("I"), Expr::Identifier(yv.clone())),
      );
      let pred = crate::syntax::substitute_variable(&args[0], &zvar, &xy_expr);
      let eval_part = |e: &Expr, part: &str| -> Expr {
        let wrapped = call1(part, e.clone());
        crate::evaluator::evaluate_expr_to_expr(&wrapped).unwrap_or(wrapped)
      };
      let mut region_args = vec![
        pred,
        Expr::List(
          vec![
            Expr::Identifier(xv),
            eval_part(&z_lo, "Re"),
            eval_part(&z_hi, "Re"),
          ]
          .into(),
        ),
        Expr::List(
          vec![
            Expr::Identifier(yv),
            eval_part(&z_lo, "Im"),
            eval_part(&z_hi, "Im"),
          ]
          .into(),
        ),
      ];
      for opt in &args[2..] {
        if let Expr::Rule { pattern, .. } = opt
          && matches!(&**pattern, Expr::Identifier(s) if s == "PlotLegends")
        {
          continue;
        }
        region_args.push(opt.clone());
      }
      Some(quiet_plot(|| {
        crate::functions::field_plot::region_plot_ast(&region_args)
      }))
    }
    "DensityPlot" if args.len() >= 3 => Some(quiet_plot(|| {
      let domain = crate::functions::fem2d::region_domain_args(args);
      let args = domain.as_deref().unwrap_or(args);
      crate::functions::field_plot::density_plot_ast(
        &crate::functions::field_plot::with_evaluated_options(args, 3)?,
      )
    })),
    "ContourPlot" if args.len() >= 3 => Some(quiet_plot(|| {
      let domain = crate::functions::fem2d::region_domain_args(args);
      let args = domain.as_deref().unwrap_or(args);
      crate::functions::field_plot::contour_plot_ast(
        &crate::functions::field_plot::with_evaluated_options(args, 3)?,
      )
    })),
    // ContourPlot3D[f == c, {x, x0, x1}, {y, y0, y1}, {z, z0, z1}, opts…] —
    // extracts the level-set surface with marching tetrahedra.
    "ContourPlot3D"
      if args.len() >= 4
        && matches!(
          &args[1],
          Expr::List(items) if items.len() == 3 && matches!(&items[0], Expr::Identifier(_))
        )
        && matches!(
          &args[2],
          Expr::List(items) if items.len() == 3 && matches!(&items[0], Expr::Identifier(_))
        )
        && matches!(
          &args[3],
          Expr::List(items) if items.len() == 3 && matches!(&items[0], Expr::Identifier(_))
        ) =>
    {
      Some(quiet_plot(|| {
        crate::functions::plot3d::contour_plot3d_ast(args)
      }))
    }
    // Too few iterators: reported outside the plot's own quiet evaluation.
    "DensityPlot3D"
      if (2..4).contains(
        &args
          .iter()
          .take_while(|a| {
            !matches!(a, Expr::Rule { .. } | Expr::RuleDelayed { .. })
          })
          .count(),
      ) =>
    {
      crate::functions::volume_plots::density_plot3d_ast(args)
        .map(|_| unevaluated(name, args))
        .into()
    }
    "SliceDensityPlot3D" | "SliceContourPlot3D"
      if let Some(unevaluated) = slice_plot_bad_variables(name, args) =>
    {
      Some(Ok(unevaluated))
    }
    "DensityPlot3D" | "SliceDensityPlot3D" | "SliceContourPlot3D"
      if args.len() >= 4 =>
    {
      use crate::functions::volume_plots as vp;
      Some(quiet_plot(|| {
        let plotted = match name {
          "DensityPlot3D" => vp::density_plot3d_ast(args)?,
          "SliceDensityPlot3D" => vp::slice_density_plot3d_ast(args)?,
          _ => vp::slice_contour_plot3d_ast(args)?,
        };
        Ok(plotted.unwrap_or_else(|| unevaluated(name, args)))
      }))
    }
    "ListDensityPlot3D"
    | "ListSliceDensityPlot3D"
    | "ListSliceContourPlot3D"
      if !args.is_empty() =>
    {
      use crate::functions::volume_plots as vp;
      Some(quiet_plot(|| {
        let plotted = match name {
          "ListDensityPlot3D" => vp::list_density_plot3d_ast(args)?,
          "ListSliceDensityPlot3D" => vp::list_slice_density_plot3d_ast(args)?,
          _ => vp::list_slice_contour_plot3d_ast(args)?,
        };
        Ok(plotted.unwrap_or_else(|| unevaluated(name, args)))
      }))
    }
    "RegionPlot" if args.len() >= 3 => Some(quiet_plot(|| {
      crate::functions::field_plot::region_plot_ast(
        &crate::functions::field_plot::with_evaluated_options(args, 3)?,
      )
    })),
    "VectorPlot" if args.len() >= 3 => Some(quiet_plot(|| {
      crate::functions::field_plot::vector_plot_ast(args)
    })),
    "ListVectorPlot" if !args.is_empty() => Some(invalid_dataset(
      name,
      args,
      "vfldata",
      "is not a valid vector field dataset or a valid list of datasets.",
      false,
      || {
        quiet_plot(|| crate::functions::field_plot::list_vector_plot_ast(args))
      },
    )),
    // A field with no vector to draw is an empty picture.
    "VectorPlot3D" if args.len() >= 4 => Some(
      match quiet_plot(|| crate::functions::plot3d::vector_plot3d_ast(args)) {
        Err(InterpreterError::EvaluationError(_)) => {
          Ok(call("Graphics3D", vec![Expr::List(vec![].into())]))
        }
        other => other,
      },
    ),
    // A field with no vector to draw is an empty picture.
    "StreamPlot3D" if args.len() >= 4 => Some(
      match quiet_plot(|| crate::functions::plot3d::stream_plot3d_ast(args)) {
        Err(InterpreterError::EvaluationError(_)) => {
          Ok(call("Graphics3D", vec![Expr::List(vec![].into())]))
        }
        other => other,
      },
    ),
    "ListStreamPlot" if !args.is_empty() => Some(invalid_dataset(
      name,
      args,
      "vfldata",
      "is not a valid vector field dataset or a valid list of datasets.",
      false,
      || {
        quiet_plot(|| crate::functions::field_plot::list_stream_plot_ast(args))
      },
    )),
    "StreamPlot" if args.len() >= 2 => Some(quiet_plot(|| {
      // `StreamPlot[field, Element[{x, y}, region], …]`.
      let domain = crate::functions::fem2d::region_domain_args(args);
      let args = domain.as_deref().unwrap_or(args);
      if args.len() < 3 {
        return Ok(unevaluated(name, args));
      }
      crate::functions::field_plot::stream_plot_ast(args)
    })),
    "StreamDensityPlot" if args.len() >= 3 => Some(quiet_plot(|| {
      crate::functions::field_plot::stream_density_plot_ast(args)
    })),
    "VectorDensityPlot" if args.len() >= 3 => Some(quiet_plot(|| {
      crate::functions::field_plot::vector_density_plot_ast(args)
    })),
    "ListDensityPlot" if !args.is_empty() => {
      Some(not_an_array(name, args, "").map_or_else(
        || {
          empty_list_draws_nothing(
            args,
            quiet_plot(|| {
              crate::functions::field_plot::list_density_plot_ast(args)
            }),
          )
        },
        Ok,
      ))
    }
    "SmoothHistogram" if !args.is_empty() => {
      Some(crate::functions::field_plot::smooth_histogram_ast(args))
    }
    "SmoothDensityHistogram" if !args.is_empty() => Some(quiet_plot(|| {
      crate::functions::field_plot::smooth_density_histogram_ast(args)
    })),
    "SmoothHistogram3D" if !args.is_empty() => Some(quiet_plot(|| {
      crate::functions::field_plot::smooth_histogram_3d_ast(args)
    })),
    "ReliefPlot" if !args.is_empty() => Some(quiet_plot(|| {
      crate::functions::field_plot::relief_plot_ast(args)
    })),
    "ListContourPlot" if !args.is_empty() => {
      Some(not_an_array(name, args, "").map_or_else(
        || {
          empty_list_draws_nothing(
            args,
            quiet_plot(|| {
              crate::functions::field_plot::list_contour_plot_ast(args)
            }),
          )
        },
        Ok,
      ))
    }
    "ArrayPlot" | "MatrixPlot" if !args.is_empty() => Some(
      match crate::functions::field_plot::array_plot_argument_error(name, args)
      {
        Some(unevaluated) => Ok(unevaluated),
        None if name == "ArrayPlot" => {
          quiet_plot(|| crate::functions::field_plot::array_plot_ast(args))
        }
        None => {
          quiet_plot(|| crate::functions::field_plot::matrix_plot_ast(args))
        }
      },
    ),
    "BarChart" if !args.is_empty() => {
      Some(crate::functions::chart::bar_chart_ast(args))
    }
    // A pair of datasets is needed: one alone (or a lone rule) is a count
    // that is too small, whatever options follow it.
    "PairedBarChart" | "PairedHistogram"
      if args
        .iter()
        .filter(|a| !matches!(a, Expr::Rule { .. } | Expr::RuleDelayed { .. }))
        .count()
        <= 1
        && !args.is_empty() =>
    {
      crate::emit_message(&if name == "PairedBarChart" {
        "PairedBarChart::argr: PairedBarChart called with 1 argument; 2 \
         arguments are expected."
          .to_string()
      } else {
        "PairedHistogram::argbu: PairedHistogram called with 1 argument; \
         between 2 and 4 arguments are expected."
          .to_string()
      });
      Some(Ok(unevaluated(name, args)))
    }
    "PairedBarChart" | "PairedHistogram" if args.len() >= 2 => {
      Some(crate::functions::chart::paired_chart_ast(name, args))
    }
    "DensityHistogram" if !args.is_empty() => {
      // A bare count or rule name for both axes is checked (and reported)
      // outside the quieted drawing; a list may give one per axis.
      let mut args = args.to_vec();
      if let Some(spec) = args.get(1)
        && !matches!(spec, Expr::List(_) | Expr::Rule { .. })
      {
        use crate::functions::list_helpers_ast::BinCheck;
        match crate::functions::list_helpers_ast::check_bin_spec_2d(
          "DensityHistogram",
          spec,
        ) {
          BinCheck::Rejected => {
            return Some(Ok(unevaluated("DensityHistogram", &args)));
          }
          BinCheck::Automatic => {
            args[1] = Expr::Identifier("Automatic".to_string());
          }
          BinCheck::Valid => {}
        }
      }
      Some(quiet_plot(|| {
        crate::functions::density_histogram::density_histogram_ast(&args)
      }))
    }
    "PairedSmoothHistogram" if args.len() >= 2 => Some(quiet_plot(|| {
      crate::functions::chart::paired_smooth_histogram_ast(args)
    })),
    // Association, temporal and `Quantity` data become plain list data
    // (keys filling the `Automatic` labels and legends) through the one
    // shared rewrite. BubbleChart reads its (point-level) associations
    // itself.
    "BarChart3D" | "PieChart3D" | "SectorChart" | "SectorChart3D"
    | "RectangleChart" | "RectangleChart3D" | "BubbleChart"
      if !args.is_empty()
        && (name != "BubbleChart"
          || !matches!(&args[0], Expr::Association(_)))
        && let Some(new_args) =
          crate::functions::chart::chart_data_args(args, false) =>
    {
      Some(crate::evaluator::evaluate_function_call_ast(
        name, &new_args,
      ))
    }
    // The 3-D charts render quietly, but a first argument that is no
    // dataset still reports `head::ldata` and stays unevaluated.
    "BarChart3D" | "PieChart3D" | "SectorChart3D"
      if !args.is_empty() && !matches!(&args[0], Expr::List(_)) =>
    {
      Some(Ok(crate::functions::chart::invalid_dataset(name, args)))
    }
    "BarChart3D" if !args.is_empty() => Some(quiet_plot(|| {
      crate::functions::chart::bar_chart_3d_ast(args)
    })),
    "PieChart" if !args.is_empty() => {
      Some(crate::functions::chart::pie_chart_ast(args))
    }
    "PieChart3D" if !args.is_empty() => Some(quiet_plot(|| {
      crate::functions::chart::pie_chart_3d_ast(args)
    })),
    "Histogram3D" if !args.is_empty() => {
      // As for DensityHistogram: a bare bin specification is checked
      // outside the quieted drawing.
      let mut args = args.to_vec();
      if let Some(spec) = args.get(1)
        && !matches!(spec, Expr::List(_) | Expr::Rule { .. })
      {
        use crate::functions::list_helpers_ast::BinCheck;
        match crate::functions::list_helpers_ast::check_bin_spec_2d(
          "Histogram3D",
          spec,
        ) {
          BinCheck::Rejected => {
            return Some(Ok(unevaluated("Histogram3D", &args)));
          }
          BinCheck::Automatic => {
            args[1] = Expr::Identifier("Automatic".to_string());
          }
          BinCheck::Valid => {}
        }
      }
      Some(quiet_plot(|| {
        crate::functions::chart::histogram_3d_ast(&args)
      }))
    }
    "Histogram" if !args.is_empty() => {
      Some(crate::functions::chart::histogram_ast(args))
    }
    // The legacy `Histograms`` package spelling: `HistogramCategories` gave
    // the bin edges and `HistogramRange` the plotted range, both folded into
    // the modern bin specification.
    "Histograms`Histogram" if !args.is_empty() => {
      let mut new_args = vec![args[0].clone()];
      let mut bins = None;
      for opt in &args[1..] {
        match super::list_operations::as_rule(opt) {
          Some((Expr::Identifier(key), value))
            if key == "Histograms`HistogramCategories" =>
          {
            // A plain list of category boundaries is `{{e1, e2, ...}}`
            // in the modern bin specification.
            bins = Some(match value {
              Expr::List(_) => Expr::List(vec![value.clone()].into()),
              _ => value.clone(),
            });
          }
          Some((Expr::Identifier(key), _))
            if key == "Histograms`HistogramRange" => {}
          _ => new_args.push(opt.clone()),
        }
      }
      if let Some(bins) = bins {
        new_args.insert(1, bins);
      }
      Some(crate::functions::chart::histogram_ast(&new_args))
    }
    // Data that is no list reports `::ldata` (outside the plot's `Quiet`).
    "LineIntegralConvolutionPlot" if args.len() >= 3 => {
      Some(quiet_plot(|| {
        Ok(
          crate::functions::lic_plot::line_integral_convolution_plot_ast(args)?
            .unwrap_or_else(|| unevaluated(name, args)),
        )
      }))
    }
    "BulletGauge"
      if let Some(bad) = args
        .iter()
        .skip(3)
        .find(|a| !super::arg_count::is_option_arg(a)) =>
    {
      crate::emit_message(&crate::syntax::format_message_slots(
        "BulletGauge::nonopt: Options expected (instead of {}) beyond position \
         3 in {}. An option must be a rule or a list of rules.",
        &[bad, &unevaluated(name, args)],
      ));
      Some(Ok(unevaluated(name, args)))
    }
    "BulletGauge" if args.len() >= 3 => Some(
      crate::functions::bullet_gauge::bullet_gauge_ast(args)
        .map(|g| g.unwrap_or_else(|| unevaluated(name, args))),
    ),
    "JuliaSetPlot" if !args.is_empty() => Some(quiet_plot(|| {
      Ok(
        crate::functions::julia_set::julia_set_plot_ast(args)?
          .unwrap_or_else(|| unevaluated(name, args)),
      )
    })),
    "DistributionChart"
      if !args.is_empty() && !matches!(&args[0], Expr::List(_)) =>
    {
      Some(Ok(crate::functions::chart::invalid_dataset(name, args)))
    }
    "ChartElementData" => Some(Ok(
      crate::functions::distribution_chart::chart_element_data_ast(args),
    )),
    "DistributionChart" if !args.is_empty() => Some(quiet_plot(|| {
      crate::functions::distribution_chart::distribution_chart_ast(args)
    })),
    "BoxWhiskerChart" if !args.is_empty() => Some(
      crate::functions::box_whisker_chart::box_whisker_chart_ast(args),
    ),
    "RectangleChart" if !args.is_empty() => Some(
      crate::functions::rectangle_chart::rectangle_chart_ast(args, false),
    ),
    "BarCharts`BarChart" if !args.is_empty() => Some(
      crate::functions::rectangle_chart::legacy_bar_chart_ast(args),
    ),
    "BarCharts`GeneralizedBarChart" if !args.is_empty() => {
      Some(crate::functions::rectangle_chart::generalized_bar_chart_ast(args))
    }
    "RectangleChart3D" if !args.is_empty() => Some(
      crate::functions::rectangle_chart::rectangle_chart_ast(args, true),
    ),
    "BubbleChart" if !args.is_empty() => {
      Some(crate::functions::bubble_chart::bubble_chart_ast(args))
    }
    "BubbleChart3D" if !args.is_empty() => Some(quiet_plot(|| {
      crate::functions::chart3d::bubble_chart_3d_ast(args)
    })),
    "BubbleHistogram" if !args.is_empty() => {
      Some(crate::functions::chart::bubble_histogram_ast(args))
    }
    "SectorChart" if !args.is_empty() => {
      Some(crate::functions::chart::sector_chart_ast(args))
    }
    "SectorChart3D" if !args.is_empty() => Some(quiet_plot(|| {
      crate::functions::chart::sector_chart_3d_ast(args)
    })),
    "DateListPlot" if !args.is_empty() => {
      Some(crate::functions::chart::date_list_plot_ast(args))
    }
    "CandlestickChart" if !args.is_empty() => Some(quiet_plot(|| {
      crate::functions::chart::candlestick_chart_ast(args)
    })),
    "StackedDateListPlot" if !args.is_empty() => {
      Some(crate::functions::chart::stacked_date_list_plot_ast(args))
    }
    "DateListLogPlot" if !args.is_empty() => {
      Some(crate::functions::chart::date_list_log_plot_ast(args))
    }
    "NumberLinePlot" if !args.is_empty() => Some(
      crate::functions::number_line_plot::number_line_plot_ast(args),
    ),
    "TimelinePlot" if !args.is_empty() => {
      Some(crate::functions::timeline_plot::timeline_plot_ast(args))
    }
    "Dendrogram" if !args.is_empty() => {
      Some(crate::functions::dendrogram::dendrogram_ast(args))
    }
    // A rule that labels no data reads as an unknown option.
    "TernaryListPlot"
      if matches!(args.first(), Some(Expr::Rule { pattern, .. } | Expr::RuleDelayed { pattern, .. })
        if !matches!(pattern.as_ref(), Expr::List(_))) =>
    {
      use crate::syntax::MessagePiece;
      let call = unevaluated(name, args);
      crate::emit_message(&crate::syntax::format_message_pieces(&[
        MessagePiece::Text(
          "TernaryListPlot::optx: Unknown option ".to_string(),
        ),
        MessagePiece::Expr(&args[0]),
        MessagePiece::Text(" in ".to_string()),
        MessagePiece::Expr(&call),
        MessagePiece::Text(".".to_string()),
      ]));
      Some(Ok(call))
    }
    "TernaryListPlot"
      if !args.is_empty()
        && !matches!(
          &args[0],
          Expr::List(_) | Expr::Association(_) | Expr::Rule { .. }
        ) =>
    {
      use crate::syntax::MessagePiece;
      crate::emit_message(&crate::syntax::format_message_pieces(&[
        MessagePiece::Text("TernaryListPlot::ldata: ".to_string()),
        MessagePiece::Expr(&args[0]),
        MessagePiece::Text(
          " is not a valid dataset or list of datasets.".to_string(),
        ),
      ]));
      Some(Ok(unevaluated(name, args)))
    }
    "TernaryListPlot" if !args.is_empty() => Some(quiet_plot(|| {
      crate::functions::ternary_list_plot::ternary_list_plot_ast(args)
    })),
    // Not quiet_plot: the elmntav/inpt argument messages must reach the
    // user, exactly as they do in wolframscript.
    "PeriodicTablePlot" => {
      Some(crate::functions::periodic_table_plot::periodic_table_plot_ast(args))
    }
    "WordCloud" if !args.is_empty() => {
      Some(crate::functions::chart::word_cloud_ast(args))
    }
    // PrintTemporary prints like Print in script mode (the notebook
    // "temporary cell" behavior does not apply) and returns Null.
    "Print" | "PrintTemporary" => {
      if args.is_empty() {
        if !crate::is_quiet_print() {
          println!();
        }
        crate::capture_stdout("");
        return Some(Ok(null_expr()));
      }
      // Printing consumes its arguments, so an `Unevaluated[…]` wrapper
      // comes off first: `Print[Unevaluated[Symbol]]` writes `Symbol`.
      let display_str: String = args
        .iter()
        .map(|arg| printed(&crate::evaluator::strip_unevaluated(arg)))
        .collect::<String>();
      if !crate::is_quiet_print() {
        println!("{display_str}");
      }
      crate::capture_stdout(&display_str);
      Some(Ok(null_expr()))
    }
    _ => None,
  }
}

/// The text `Print` writes for one argument. A notebook shows a display
/// wrapper as the form it asks for (`Print[FullForm[1/2]]` writes
/// `Rational[1, 2]`), while `wolframscript`, and so the command line and a
/// script, writes the wrapper itself.
fn printed(arg: &Expr) -> String {
  if crate::is_visual_mode()
    && !crate::is_script()
    && let Expr::FunctionCall { name, args } = arg
    && args.len() == 1
  {
    match name.as_str() {
      "StandardForm" | "OutputForm" => return printed(&args[0]),
      "InputForm" | "FullForm" => {
        let text = crate::evaluator::evaluate_function_call_ast(
          "ToString",
          std::slice::from_ref(arg),
        );
        if let Ok(Expr::String(text)) = &text {
          return text.clone();
        }
      }
      _ => {}
    }
  }
  expr_to_output(arg)
}
