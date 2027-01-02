use super::*;
use crate::functions::math_ast::{
  expr_to_rational, is_sqrt, make_sqrt, rat_reduce,
};

pub fn dispatch_complex_and_special(
  name: &str,
  args: &[Expr],
) -> Option<Result<Expr, InterpreterError>> {
  match name {
    "Unitize" if args.len() == 1 || args.len() == 2 => {
      return Some(crate::functions::math_ast::unitize_ast(args));
    }
    "Ramp" if args.len() == 1 => {
      return Some(crate::functions::math_ast::ramp_ast(args));
    }
    // Dispatch[<|k -> v, …|>] is the dispatch table of the association's
    // rules: Dispatch[{k -> v, …}].
    "Dispatch"
      if args.len() == 1 && matches!(&args[0], Expr::Association(_)) =>
    {
      let Expr::Association(pairs) = &args[0] else {
        unreachable!();
      };
      let rules: Vec<Expr> = pairs
        .iter()
        .map(|(k, v)| match v {
          Expr::RuleDelayed { .. } => v.clone(),
          _ => Expr::Rule {
            pattern: Box::new(k.clone()),
            replacement: Box::new(v.clone()),
          },
        })
        .collect();
      return Some(Ok(call1("Dispatch", Expr::List(rules.into()))));
    }
    // (Another argument means nothing.)
    "Dispatch" if args.len() == 2 => {
      return Some(crate::evaluator::evaluate_function_call_ast(
        "Dispatch",
        &args[..1],
      ));
    }
    // Nothing as a head reduces any expression to Nothing.
    "Nothing" if !args.is_empty() => {
      return Some(Ok(Expr::Identifier("Nothing".to_string())));
    }
    "KroneckerDelta" => {
      return Some(crate::functions::math_ast::kronecker_delta_ast(args));
    }
    "UnitStep" if !args.is_empty() => {
      return Some(crate::functions::math_ast::unit_step_ast(args));
    }
    // These step/impulse functions thread element-wise over a single list
    // argument in wolframscript (HeavisideTheta and DiracDelta are Listable;
    // the others thread the same way). Map the scalar form over the elements.
    "HeavisideTheta" | "DiracDelta" | "UnitBox" | "UnitTriangle"
    | "HeavisidePi" | "HeavisideLambda"
      if args.len() == 1 && matches!(&args[0], Expr::List(_)) =>
    {
      let Expr::List(items) = &args[0] else {
        unreachable!();
      };
      let results: Result<Vec<Expr>, InterpreterError> = items
        .iter()
        .map(|x| {
          crate::evaluator::evaluate_expr_to_expr(&call1(name, x.clone()))
        })
        .collect();
      return Some(results.map(|v| Expr::List(v.into())));
    }
    "HeavisideTheta" if !args.is_empty() => {
      return Some(crate::functions::math_ast::heaviside_theta_ast(args));
    }
    "DiracDelta" if !args.is_empty() => {
      return Some(crate::functions::math_ast::dirac_delta_ast(args));
    }
    "DiscreteDelta" => {
      return Some(crate::functions::math_ast::discrete_delta_ast(args));
    }
    // An exact numeric argument that is not a rational (Pi, Sqrt[2]/4, …)
    // is placed against the support by its numeric value; inside the
    // support of UnitTriangle/HeavisideLambda the value is 1 - Abs[x].
    "UnitBox" | "UnitTriangle" | "HeavisidePi" | "HeavisideLambda"
      if args.len() == 1
        && !matches!(
          &args[0],
          Expr::Integer(_)
            | Expr::BigInteger(_)
            | Expr::Real(_)
            | Expr::List(_)
        )
        && !matches!(&args[0], Expr::FunctionCall { name: r, .. } if r == "Rational")
        && crate::functions::math_ast::try_eval_to_f64(&args[0]).is_some() =>
    {
      let v = crate::functions::math_ast::try_eval_to_f64(&args[0])
        .unwrap_or(0.0)
        .abs();
      let edge = if matches!(name, "UnitBox" | "HeavisidePi") {
        0.5
      } else {
        1.0
      };
      if (v - edge).abs() < 1e-12 || v < 1e-12 {
        return Some(Ok(unevaluated(name, args)));
      }
      if v > edge {
        return Some(Ok(Expr::Integer(0)));
      }
      return Some(if edge == 0.5 {
        Ok(Expr::Integer(1))
      } else {
        crate::evaluator::evaluate_expr_to_expr(&call(
          "Plus",
          vec![
            Expr::Integer(1),
            call(
              "Times",
              vec![Expr::Integer(-1), call1("Abs", args[0].clone())],
            ),
          ],
        ))
      });
    }
    // UnitBox[x1, x2, …] (likewise UnitTriangle, HeavisidePi and
    // HeavisideLambda) is the product of the one-variable functions. Every
    // numeric argument is split off as its own one-variable factor
    // (`UnitTriangle[x, 1/2]` is `UnitTriangle[x]/2`, `HeavisidePi[x, 1/2]`
    // is `HeavisidePi[1/2] HeavisidePi[x]`); the symbolic arguments stay
    // together in one call.
    "UnitBox" | "UnitTriangle" | "HeavisidePi" | "HeavisideLambda"
      if args.len() > 1 =>
    {
      // Only UnitBox splits off a complex number; the others keep it in
      // the call.
      let (numeric, symbolic): (Vec<&Expr>, Vec<&Expr>) =
        args.iter().partition(|x| {
          crate::functions::predicate_ast::is_numeric_q(x)
            && (name == "UnitBox"
              || crate::functions::math_ast::try_eval_to_f64(x).is_some())
        });
      if numeric.is_empty() {
        return Some(Ok(unevaluated(name, args)));
      }
      let mut factors = Vec::with_capacity(numeric.len() + 1);
      for x in numeric {
        match crate::evaluator::evaluate_function_call_ast(
          name,
          std::slice::from_ref(x),
        ) {
          Ok(v) => factors.push(v),
          Err(e) => return Some(Err(e)),
        }
      }
      if !symbolic.is_empty() {
        let rest: Vec<Expr> = symbolic.into_iter().cloned().collect();
        match crate::evaluator::evaluate_function_call_ast(name, &rest) {
          Ok(v) => factors.push(v),
          Err(e) => return Some(Err(e)),
        }
      }
      return Some(crate::evaluator::evaluate_function_call_ast(
        "Times", &factors,
      ));
    }
    "UnitBox" if args.len() == 1 => {
      return Some(crate::functions::math_ast::unit_box_ast(args));
    }
    // HeavisidePi and HeavisideLambda are even: F[-x] is F[x].
    "HeavisidePi" | "HeavisideLambda"
      if args.len() == 1
        && !crate::functions::predicate_ast::is_numeric_q(&args[0])
        && let Some(positive) =
          crate::functions::math_ast::try_extract_negated(&args[0]) =>
    {
      return Some(crate::evaluator::evaluate_function_call_ast(
        name,
        &[positive],
      ));
    }
    "HeavisidePi" if args.len() == 1 => {
      return Some(crate::functions::math_ast::heaviside_pi_ast(args));
    }
    "UnitTriangle" if args.len() == 1 => {
      return Some(crate::functions::math_ast::unit_triangle_ast(args));
    }
    "HeavisideLambda" if args.len() == 1 => {
      return Some(crate::functions::math_ast::heaviside_lambda_ast(args));
    }
    "Complex" if args.len() == 2 => {
      // A pattern such as `Complex[a_, b_]` stays structural: it is matched
      // against complex numbers, not rewritten to `a_ + b_ I`.
      if args
        .iter()
        .any(crate::evaluator::pattern_matching::contains_pattern)
      {
        return None;
      }
      // Only numbers make a complex number: `Complex[Pi, 0]` and
      // `Complex[x, 1]` stay as they are.
      if !args
        .iter()
        .all(crate::functions::predicate_ast::is_numeric_expr)
      {
        return Some(Ok(unevaluated("Complex", args)));
      }
      // Complex[a, b] -> a + b*I, evaluated to simplify iterated Complex
      let real = &args[0];
      let imag = &args[1];
      // If imaginary part is 0 (integer), return just the real part
      if matches!(imag, Expr::Integer(0)) {
        return Some(Ok(real.clone()));
      }
      if contains_i(real) {
        return Some(evaluate_expr_to_expr(&plus2(
          real.clone(),
          times2(imag.clone(), id_expr("I")),
        )));
      }
      // If real part is 0 and imaginary is 1, return I
      if matches!(real, Expr::Integer(0)) && matches!(imag, Expr::Integer(1)) {
        return Some(Ok(id_expr("I")));
      }
      // If either component is inexact (Real/BigFloat) and the other is an
      // exact Integer/Rational, coerce the exact one to Real so the formed
      // a + b*I is fully inexact (matches Wolfram).
      fn is_inexact(e: &Expr) -> bool {
        matches!(e, Expr::Real(_) | Expr::BigFloat(_, _))
      }
      let need_coerce = is_inexact(real) ^ is_inexact(imag);
      let (real_owned, imag_owned);
      let (real, imag) = if need_coerce {
        let to_real = |e: &Expr| -> Expr {
          match e {
            Expr::Integer(n) => Expr::Real(*n as f64),
            Expr::FunctionCall { name, args }
              if name == "Rational" && args.len() == 2 =>
            {
              if let (Expr::Integer(n), Expr::Integer(d)) = (&args[0], &args[1])
              {
                Expr::Real(*n as f64 / *d as f64)
              } else {
                e.clone()
              }
            }
            _ => e.clone(),
          }
        };
        real_owned = if is_inexact(real) {
          real.clone()
        } else {
          to_real(real)
        };
        imag_owned = if is_inexact(imag) {
          imag.clone()
        } else {
          to_real(imag)
        };
        (&real_owned, &imag_owned)
      } else {
        (real, imag)
      };
      // Check if both parts are purely real numbers (no I involved) for non-evaluated path
      let imag_has_i = contains_i(imag);
      if !imag_has_i {
        // If real part is 0, return b*I
        if matches!(real, Expr::Integer(0)) {
          return Some(Ok(times2(imag.clone(), id_expr("I"))));
        }
        // If imaginary is 1, return a + I
        if matches!(imag, Expr::Integer(1)) {
          return Some(Ok(plus2(real.clone(), id_expr("I"))));
        }
        // General case without I in imag. For concrete numeric components,
        // build a + b*I and EVALUATE it so the result lands in the canonical
        // Plus form — a raw Minus/Plus BinaryOp is opaque to plus_ast's
        // flattening, so `(1.5 + 2.5 I) + Complex[2., -3.75]` never combined.
        let numeric_part = |x: &Expr| {
          matches!(
            x,
            Expr::Integer(_)
              | Expr::BigInteger(_)
              | Expr::Real(_)
              | Expr::BigFloat(_, _)
          ) || matches!(x, Expr::FunctionCall { name, args }
               if name == "Rational" && args.len() == 2)
        };
        if numeric_part(real) && numeric_part(imag) {
          let bi = match evaluate_function_call_ast(
            "Times",
            &[imag.clone(), id_expr("I")],
          ) {
            Ok(v) => v,
            Err(e) => return Some(Err(e)),
          };
          return Some(evaluate_function_call_ast("Plus", &[real.clone(), bi]));
        }
        // Symbolic components (e.g. the pattern Complex[a_, b_]) keep the
        // raw a + b*I BinaryOp shape so structural pattern matching against
        // Plus/Times complex trees still works.
        return Some(Ok(plus2(
          real.clone(),
          times2(imag.clone(), id_expr("I")),
        )));
      }
      // The imaginary part is complex itself: `a + b I` is exact.
      let bi = match evaluate_function_call_ast(
        "Times",
        &[imag.clone(), id_expr("I")],
      ) {
        Ok(v) => v,
        Err(e) => return Some(Err(e)),
      };
      return Some(evaluate_function_call_ast("Plus", &[real.clone(), bi]));
    }
    "ConditionalExpression" if args.len() == 2 => match &args[1] {
      Expr::Identifier(name) if name == "True" => {
        return Some(Ok(args[0].clone()));
      }
      Expr::Identifier(name) if name == "False" => {
        return Some(Ok(id_expr("Undefined")));
      }
      _ => {
        return Some(Ok(unevaluated("ConditionalExpression", args)));
      }
    },
    "DirectedInfinity" if args.len() <= 1 => {
      if args.is_empty() {
        // DirectedInfinity[] = ComplexInfinity
        return Some(Ok(id_expr("ComplexInfinity")));
      }
      match &args[0] {
        Expr::Integer(1) => {
          return Some(Ok(id_expr("Infinity")));
        }
        Expr::Integer(-1) => {
          return Some(Ok(neg1(id_expr("Infinity"))));
        }
        Expr::Integer(0) => {
          return Some(Ok(id_expr("ComplexInfinity")));
        }
        _ => {
          // Real numeric arguments collapse to ±Infinity by sign.
          // Sqrt[3], Pi, 2*Sqrt[3], etc. evaluate to a real f64, so we can
          // decide directly without going through the rational complex path.
          if let Some(v) = crate::functions::math_ast::try_eval_to_f64(&args[0])
            && v.is_finite()
          {
            if v > 0.0 {
              return Some(Ok(id_expr("Infinity")));
            }
            if v < 0.0 {
              return Some(Ok(neg1(id_expr("Infinity"))));
            }
            return Some(Ok(id_expr("ComplexInfinity")));
          }
          // A direction is given by its sign: DirectedInfinity[(1 + I) a] is
          // DirectedInfinity[((1 + I) Sign[a])/Sqrt[2]]. Where only the sign
          // of something is left, that stands for it: DirectedInfinity[2 a]
          // is DirectedInfinity[a].
          let sign = match crate::functions::math_ast::sign_ast(
            std::slice::from_ref(&args[0]),
          ) {
            Ok(sign) => sign,
            Err(e) => return Some(Err(e)),
          };
          let direction = match &sign {
            Expr::FunctionCall { name, args } if name == "Sign" => {
              args[0].clone()
            }
            _ => sign,
          };
          return Some(match &direction {
            Expr::Integer(1) => Ok(id_expr("Infinity")),
            Expr::Integer(-1) => Ok(neg1(id_expr("Infinity"))),
            Expr::Integer(0) => Ok(id_expr("ComplexInfinity")),
            _ => Ok(call1("DirectedInfinity", direction)),
          });
        }
      }
    }

    // Echo[expr] - prints ">> expr" and returns expr
    // Echo[expr, label] - prints ">> label expr" and returns expr
    // Echo[expr, label, f] - prints ">> label f[expr]" and returns expr
    // EchoFunction[…] and EchoLabel[…] are operator forms: they stay
    // symbolic until applied to an argument (handled in apply_curried_call).
    "EchoFunction" if args.len() <= 2 => {
      return Some(Ok(unevaluated("EchoFunction", args)));
    }
    "EchoLabel" if args.len() <= 1 => {
      return Some(Ok(unevaluated("EchoLabel", args)));
    }
    "Echo" if !args.is_empty() && args.len() <= 3 => {
      let label = if args.len() >= 2 {
        expr_to_output(&args[1])
      } else {
        ">> ".to_string()
      };
      let display_expr = if args.len() == 3 {
        let f_applied = match &args[2] {
          Expr::Identifier(f_name) => Expr::FunctionCall {
            name: f_name.clone(),
            args: vec![args[0].clone()].into(),
          },
          other => call("Apply", vec![other.clone(), args[0].clone()]),
        };
        let result = match evaluate_expr_to_expr(&f_applied) {
          Ok(v) => v,
          Err(e) => return Some(Err(e)),
        };
        expr_to_output(&result)
      } else {
        expr_to_output(&args[0])
      };
      let line = if args.len() >= 2 {
        format!(">> {label} {display_expr}")
      } else {
        format!(">> {display_expr}")
      };
      println!("{line}");
      crate::capture_stdout(&line);
      return Some(Ok(args[0].clone()));
    }

    // MemoryConstrained[body, b] / MemoryConstrained[body, b, fallback]
    // evaluates `body`, aborting it once it has allocated more than `b`
    // bytes beyond what was in use when it started; the result is then
    // $Aborted, or the evaluated fallback. Only `body` and `fallback` stay
    // held: the budget is evaluated first.
    "MemoryConstrained" if args.len() == 2 || args.len() == 3 => {
      let limit = match crate::evaluator::evaluate_expr_to_expr(&args[1]) {
        Ok(v) => v,
        Err(e) => return Some(Err(e)),
      };
      let budget = match &limit {
        Expr::Integer(n) if *n > 0 => i64::try_from(*n).ok(),
        e if is_positive_infinity(e) => Some(i64::MAX),
        _ => None,
      };
      let Some(budget) = budget else {
        crate::emit_message(&crate::syntax::format_message_with_expr(
          "MemoryConstrained::ipnfm: Positive machine-sized integer or \
           Infinity expected at position 2 in ",
          &unevaluated("MemoryConstrained", args),
          ".",
        ));
        return Some(Ok(unevaluated("MemoryConstrained", args)));
      };
      let (result, fired) = crate::evaluator::with_memory_limit(budget, || {
        crate::evaluator::evaluate_expr_to_expr(&args[0])
      });
      return Some(constrained_result(result, fired, args.get(2)));
    }
    // Monitor[expr, mon] evaluates `expr` and returns it; the monitored
    // display is a front-end affair. Without one, wolframscript says so; a
    // notebook front end shows the monitor while `expr` runs and then
    // nothing. Rubi shows its loading progress with it.
    // (Any count: the monitor and surplus arguments are never looked at.)
    "Monitor" if !args.is_empty() => {
      if !crate::is_visual_mode() {
        crate::emit_message(
          "FrontEndObject::notavail: A front end is not available; certain \
           operations require a front end.",
        );
      }
      return Some(crate::evaluator::evaluate_expr_to_expr(&args[0]));
    }
    // MousePosition[…] — where the pointer is over a graphic. In a
    // notebook the pointer is over nothing yet, which a front end reports
    // as None; without one, wolframscript's notavail and $Failed.
    // CurrentValue[…] reads a front end setting; without a front end
    // there is none to read.
    // `Cells[]` lists the cells of the evaluation notebook: none without a
    // front end (`Cells[nb]` stays, there is no notebook object).
    "CurrentValue" | "Cells" | "SelectedNotebook"
      if !crate::is_visual_mode()
        && (name == "CurrentValue" || args.is_empty()) =>
    {
      crate::emit_message(
        "FrontEndObject::notavail: A front end is not available; certain \
         operations require a front end.",
      );
      return Some(Ok(id_expr("$Failed")));
    }
    // `NotebookClose[opts]` closes the evaluation notebook, which without
    // a front end is `$Failed`: it becomes the first argument, and what
    // follows it is one argument too many unless it is options (an empty
    // list is no option).
    "NotebookClose"
      if !crate::is_visual_mode()
        && args.iter().all(|a| {
          matches!(a, Expr::Rule { .. } | Expr::RuleDelayed { .. })
            || matches!(a, Expr::List(items) if items.iter().all(|r| {
              matches!(r, Expr::Rule { .. } | Expr::RuleDelayed { .. })
            }))
        }) =>
    {
      crate::emit_message(
        "FrontEndObject::notavail: A front end is not available; certain \
         operations require a front end.",
      );
      let mut closed = vec![id_expr("$Failed")];
      closed.extend(args.iter().cloned());
      let positional = closed
        .iter()
        .filter(|a| {
          !matches!(a, Expr::Rule { .. } | Expr::RuleDelayed { .. })
            && !matches!(a, Expr::List(items) if !items.is_empty())
        })
        .count();
      if positional > 1 {
        crate::emit_message(&format!(
          "NotebookClose::argt: NotebookClose called with {positional} \
           arguments; 0 or 1 arguments are expected."
        ));
      }
      return Some(Ok(Expr::FunctionCall {
        name: "NotebookClose".to_string(),
        args: closed.into(),
      }));
    }
    "MousePosition" => {
      // A live widget delivering a mouse event over a graphic sets the
      // pointer's graphics coordinates for the event's action.
      let graphics_form =
        matches!(args.first(), Some(Expr::String(f)) if f == "Graphics");
      if graphics_form && let Some((x, y)) = crate::mouse_position() {
        return Some(Ok(Expr::List(vec![Expr::Real(x), Expr::Real(y)].into())));
      }
      if crate::is_visual_mode() {
        // `MousePosition[form, default]` gives `default` when the
        // position is not available.
        if args.len() == 2 {
          return Some(crate::evaluator::evaluate_expr_to_expr(&args[1]));
        }
        return Some(Ok(id_expr("None")));
      }
      crate::emit_message(
        "FrontEndObject::notavail: A front end is not available; certain \
         operations require a front end.",
      );
      return Some(Ok(id_expr("$Failed")));
    }
    // `MouseAnnotation[]` / `MouseAnnotation[default]` is the annotation of
    // the `Annotation[…, data, "Mouse"]` under the pointer, `Null` (or
    // `default`) when there is none — as in a rendered widget, which has no
    // pointer over it.
    "MouseAnnotation" if args.len() <= 1 => {
      if crate::is_visual_mode() {
        return Some(match args.first() {
          Some(default) => crate::evaluator::evaluate_expr_to_expr(default),
          None => Ok(id_expr("Null")),
        });
      }
      crate::emit_message(
        "FrontEndObject::notavail: A front end is not available; certain \
         operations require a front end.",
      );
      return Some(Ok(id_expr("$Failed")));
    }
    // TimeConstrained[body, t] / TimeConstrained[body, t, fallback]
    // evaluates `body`, aborting it once `t` seconds have passed; the
    // result is then $Aborted, or the evaluated fallback. Only `body` and
    // `fallback` stay held: the time limit is evaluated first.
    "TimeConstrained" if args.len() == 2 || args.len() == 3 => {
      let limit = match crate::evaluator::evaluate_expr_to_expr(&args[1]) {
        Ok(v) => v,
        Err(e) => return Some(Err(e)),
      };
      let secs = if is_positive_infinity(&limit) {
        Some(f64::INFINITY)
      } else {
        crate::functions::math_ast::try_eval_to_f64(&limit)
          .filter(|t| !t.is_nan())
      };
      let Some(secs) = secs else {
        crate::emit_message(&crate::syntax::format_message_with_expr(
          "TimeConstrained::timspc: ",
          &limit,
          " is not a valid time specification.",
        ));
        return Some(Ok(unevaluated("TimeConstrained", args)));
      };
      if secs <= 0.0 {
        // The time is up before the body starts.
        return Some(constrained_result(
          Err(InterpreterError::Abort),
          true,
          args.get(2),
        ));
      }
      if secs == f64::INFINITY {
        return Some(crate::evaluator::evaluate_expr_to_expr(&args[0]));
      }
      let (result, fired) = crate::evaluator::with_time_limit(secs, || {
        crate::evaluator::evaluate_expr_to_expr(&args[0])
      });
      return Some(constrained_result(result, fired, args.get(2)));
    }
    // Information[symbol] or Information[symbol, LongForm -> True]
    // `?symbol` parses as Information[Unevaluated[symbol], LongForm -> False]
    // `??symbol` parses as Information[Unevaluated[symbol], LongForm -> True]
    // The Unevaluated wrapper is what makes the REPL shortcuts inspect the
    // symbol even when its OwnValue would otherwise replace it. Strip it
    // here before classifying the argument.
    // Legacy "Full" string form is still accepted for backward compatibility.
    "Information"
      if args.len() == 2
        && crate::functions::math_ast::categorical::is_categorical(
          &args[0],
        ) =>
    {
      return Some(
        crate::functions::math_ast::categorical::categorical_information(
          &args[0], &args[1],
        )
        .unwrap_or_else(|| Ok(unevaluated("Information", args))),
      );
    }
    "Information" if args.len() == 1 || args.len() == 2 => {
      let is_full = args.len() == 2
        && (matches!(&args[1], Expr::String(s) if s == "Full")
          || matches!(&args[1],
            Expr::Rule { pattern, replacement }
              if matches!(pattern.as_ref(), Expr::Identifier(p) if p == "LongForm")
                && matches!(replacement.as_ref(),
                  Expr::Identifier(v) if v == "True")));

      // The `?sym` REPL shortcut wraps its argument in `Unevaluated[…]`;
      // wolframscript returns `Missing[UnknownSymbol, …]` for the shortcut
      // on a never-defined user symbol, but the bare `Information[sym]`
      // form returns a default `InformationData` record. Distinguish the
      // two paths by whether the original argument was wrapped.
      // `Information[sym, "Property"]` answers with that one field of the
      // record rather than the record itself. An unknown property name is
      // `Missing["UnknownProperty", name]`, as in wolframscript.
      if args.len() == 2
        && let Expr::String(property) = &args[1]
        && property != "Full"
        && let Expr::Identifier(sym) = &args[0]
      {
        return Some(Ok(information_property(sym, property)));
      }

      let was_unevaluated_wrap = matches!(&args[0],
        Expr::FunctionCall { name: n, args: ua }
          if n == "Unevaluated" && ua.len() == 1);
      let first_arg = match &args[0] {
        Expr::FunctionCall { name: n, args: ua }
          if n == "Unevaluated" && ua.len() == 1 =>
        {
          &ua[0]
        }
        other => other,
      };

      if let Expr::Identifier(sym) = first_arg {
        // Check if this is a built-in function (in functions.csv)
        let builtin_info = crate::evaluator::get_builtin_function_info(sym);
        let builtin_attrs = get_builtin_attributes(sym);

        if builtin_info.is_some() || !builtin_attrs.is_empty() {
          // Built-in symbol
          return Some(Ok(format_builtin_information(
            sym,
            builtin_info,
            builtin_attrs,
            is_full,
          )));
        }

        // User-defined symbol: check OwnValues, DownValues, Attributes
        let own_value = crate::ENV.with(|e| {
          let env = e.borrow();
          env.get(sym).cloned()
        });
        let user_attrs =
          crate::FUNC_ATTRS.with(|m| m.borrow().get(sym).copied());

        let has_own = own_value.is_some();
        let has_down =
          !crate::evaluator::definitions::down_values(sym).is_empty();
        let has_attrs = user_attrs.as_ref().is_some_and(|a| !a.is_empty());

        // The `?sym` REPL form returns `Missing[UnknownSymbol, sym]` when
        // the symbol has no definition, attributes, or values — matching
        // wolframscript. The bare `Information[sym]` call falls through
        // to the default-record path below.
        if was_unevaluated_wrap && !has_own && !has_down && !has_attrs {
          return Some(Ok(call(
            "Missing",
            vec![str_expr("UnknownSymbol"), Expr::String(sym.clone())],
          )));
        }

        // Wolfram returns a default InformationData record (with all
        // value-set fields = None and Attributes = {}) for unknown
        // user-context symbols, rather than `Missing[…]`.
        return Some(Ok(format_user_information(
          sym, own_value, user_attrs, is_full,
        )));
      }
      // String form `Information["sym"]` (without wildcards): treat as a
      // Global` symbol lookup and return the default InformationData record
      // (matching wolframscript when the symbol has been mentioned in the
      // current session). Wildcard strings like "Plot*" are handled below.
      if let Expr::String(sym) = first_arg
        && !sym.contains('*')
      {
        let own_value = crate::ENV.with(|e| e.borrow().get(sym).cloned());
        let user_attrs =
          crate::FUNC_ATTRS.with(|m| m.borrow().get(sym).copied());
        return Some(Ok(format_user_information(
          sym, own_value, user_attrs, is_full,
        )));
      }

      // Pattern query: ?Plot* or ?*Plot* — first arg is a String with wildcards
      if let Expr::String(pattern) = first_arg
        && pattern.contains('*')
      {
        let regex_pattern =
          format!("^{}$", pattern.replace('.', "\\.").replace('*', ".*"));
        if let Ok(re) = regex::Regex::new(&regex_pattern) {
          // Collect all known names: built-in + user-defined
          let builtin_names = crate::evaluator::get_builtin_function_names();
          let user_names = crate::get_defined_names();
          let mut all_names: Vec<String> = builtin_names
            .into_iter()
            .map(std::string::ToString::to_string)
            .collect();
          for name in user_names {
            if !all_names.contains(&name) {
              all_names.push(name);
            }
          }
          all_names.sort();

          let matching_names: Vec<String> =
            all_names.into_iter().filter(|n| re.is_match(n)).collect();
          let matching: Vec<Expr> = matching_names
            .iter()
            .cloned()
            .map(Expr::Identifier)
            .collect();

          // Capture a graphical SVG card alongside the textual result.
          let groups = vec![("System`".to_string(), matching_names.clone())];
          if let Some(svg) =
            crate::functions::information_render::render_information_grid_svg(
              &groups,
            )
          {
            crate::capture_graphics(&svg);
          }
          let grid = vec![
            Expr::List(
              vec![call(
                "Rule",
                vec![id_expr("System`"), Expr::List(matching.into())],
              )]
              .into(),
            ),
            bool_expr(is_full),
          ];
          return Some(Ok(call("InformationDataGrid", grid)));
        }
      }

      // Non-identifier argument — return unevaluated
      return Some(Ok(unevaluated("Information", args)));
    }

    // Definition[symbol] - show definition of a symbol
    // `Definition[sym]` stays unevaluated the way wolframscript keeps it
    // (`Head` is `Definition`, part 1 the symbol); the definition text is
    // produced by the formatter via `definition_text`.
    "Definition" if !args.is_empty() => {
      return Some(Ok(unevaluated("Definition", args)));
    }

    // FullDefinition[symbol] - show definition of a symbol and all its dependencies
    // Held like wolframscript keeps it; the text comes from the formatter.
    "FullDefinition" if !args.is_empty() => {
      match &args[0] {
        Expr::Identifier(_) => {}
        // A string names the symbol.
        Expr::String(sym) if args.len() == 1 => {
          return Some(Ok(unevaluated(
            "FullDefinition",
            &[Expr::Identifier(sym.clone())],
          )));
        }
        // Anything else has no definitions to show: it is reported when
        // it is formatted.
        _ => {}
      }
      return Some(Ok(unevaluated("FullDefinition", args)));
    }

    // Sow[expr] or Sow[expr, tag] - adds expr to the current Reap collection
    "Sow" if args.len() == 1 || args.len() == 2 => {
      // Sow[val, {tag1, tag2, ...}] emits one (val, tag_i) pair per tag;
      // with a single tag or 1-arg form, emits one pair.
      let tags: Vec<Expr> = match args.get(1) {
        Some(Expr::List(items)) => items.to_vec(),
        Some(t) => vec![t.clone()],
        None => vec![id_expr("None")],
      };
      crate::epoch::note_side_effect();
      crate::SOW_STACK.with(|stack| {
        let mut stack = stack.borrow_mut();
        if let Some(last) = stack.last_mut() {
          for tag in &tags {
            last.push((args[0].clone(), tag.clone()));
          }
        }
      });
      return Some(Ok(args[0].clone()));
    }

    // Reap[expr] or Reap[expr, pattern] - evaluates expr, collecting all Sow'd values
    "Reap" if (1..=3).contains(&args.len()) => {
      // Push a new collection
      crate::SOW_STACK.with(|stack| {
        stack.borrow_mut().push(Vec::new());
      });
      // Evaluate the expression
      let result = match evaluate_expr_to_expr(&args[0]) {
        Ok(v) => v,
        Err(e) => return Some(Err(e)),
      };
      // Pop the collection
      let sowed = crate::SOW_STACK
        .with(|stack| stack.borrow_mut().pop().unwrap_or_default());

      if args.len() == 1 {
        // Reap[expr] - group by unique tags, preserving order of first appearance
        if sowed.is_empty() {
          return Some(Ok(Expr::List(
            vec![result, Expr::List(vec![].into())].into(),
          )));
        }
        let mut tag_order: Vec<Expr> = Vec::new();
        let mut tag_groups: Vec<Vec<Expr>> = Vec::new();
        for (val, tag) in &sowed {
          if let Some(idx) = tag_order
            .iter()
            .position(|t| expr_to_string(t) == expr_to_string(tag))
          {
            tag_groups[idx].push(val.clone());
          } else {
            tag_order.push(tag.clone());
            tag_groups.push(vec![val.clone()]);
          }
        }
        let groups: Vec<Expr> = tag_groups
          .into_iter()
          .map(|v| Expr::List(v.into()))
          .collect();
        return Some(Ok(Expr::List(
          vec![result, Expr::List(groups.into())].into(),
        )));
      }
      // Reap[expr, patt] / Reap[expr, {patt1, ...}] / Reap[expr, patt, f]
      let patt_arg = match evaluate_expr_to_expr(&args[1]) {
        Ok(v) => v,
        Err(e) => return Some(Err(e)),
      };
      let patterns = match &patt_arg {
        Expr::List(pats) => pats.clone(),
        _ => vec![patt_arg.clone()].into(),
      };
      let is_list_form = matches!(&patt_arg, Expr::List(_));
      let wrap_fn: Option<Expr> = if args.len() == 3 {
        match evaluate_expr_to_expr(&args[2]) {
          Ok(f) => Some(f),
          Err(e) => return Some(Err(e)),
        }
      } else {
        None
      };

      // Build per-pattern groups: for each pattern, find all matching
      // tags (in order of first sow), and for each unique tag collect
      // its sowed values. Sows whose tags do not match any of the given
      // patterns are propagated to the enclosing Reap scope (if any),
      // matching Wolfram's behavior.
      let mut matched_indices: std::collections::HashSet<usize> =
        std::collections::HashSet::new();
      let mut result_groups: Vec<Expr> = Vec::new();
      for patt in &patterns {
        let mut tag_order: Vec<Expr> = Vec::new();
        let mut tag_groups: Vec<Vec<Expr>> = Vec::new();
        for (i, (val, tag)) in sowed.iter().enumerate() {
          if !tag_matches_pattern(tag, patt) {
            continue;
          }
          matched_indices.insert(i);
          if let Some(idx) = tag_order
            .iter()
            .position(|t| expr_to_string(t) == expr_to_string(tag))
          {
            tag_groups[idx].push(val.clone());
          } else {
            tag_order.push(tag.clone());
            tag_groups.push(vec![val.clone()]);
          }
        }
        // Build the group list for this pattern.
        let per_pattern: Vec<Expr> = tag_order
          .into_iter()
          .zip(tag_groups)
          .map(|(tag, vals)| {
            let vals_list = Expr::List(vals.into());
            if let Some(f) = &wrap_fn {
              // Apply f[tag, {values}] — handles named heads, anonymous
              // functions (Function[body]), and NamedFunction forms.
              crate::evaluator::function_application::apply_curried_call(
                f,
                &[tag, vals_list],
              )
              .unwrap_or(call0("List"))
            } else {
              vals_list
            }
          })
          .collect();

        if is_list_form {
          // {patt1, patt2, ...} form: each pattern contributes a list,
          // even if empty.
          result_groups.push(Expr::List(per_pattern.into()));
        } else {
          // Single-pattern form: the result groups are the per-tag
          // entries directly (flattened — no extra wrapping).
          result_groups.extend(per_pattern);
        }
      }
      // Forward unmatched sows to the enclosing Reap scope (if any) so
      // nested Reap[..., patt] expressions propagate sows that did not
      // match the inner pattern upward.
      let unmatched: Vec<(Expr, Expr)> = sowed
        .iter()
        .enumerate()
        .filter(|(i, _)| !matched_indices.contains(i))
        .map(|(_, pair)| pair.clone())
        .collect();
      if !unmatched.is_empty() {
        crate::SOW_STACK.with(|stack| {
          let mut stack = stack.borrow_mut();
          if let Some(parent) = stack.last_mut() {
            parent.extend(unmatched);
          }
        });
      }
      return Some(Ok(Expr::List(
        vec![result, Expr::List(result_groups.into())].into(),
      )));
    }

    // ReplaceAll and ReplaceRepeated function call forms
    "ReplaceAll" if args.len() == 2 => {
      let rules = unwrap_dispatch(&args[1]);
      if let Some(results) =
        crate::evaluator::core_eval::replace_by_each_list(name, &args[0], rules)
      {
        return Some(results);
      }
      // Same rules-shape validation as the `/.` operator form.
      if crate::evaluator::core_eval::reject_invalid_replace_rules(
        "ReplaceAll",
        rules,
      ) {
        return Some(Ok(unevaluated("ReplaceAll", args)));
      }
      // Re-evaluate the result so e.g. {1 + 2} becomes {3} after substitution.
      // This matches the /. operator form, which re-evaluates via TailCall.
      // Nothing replaced: the (evaluated) expression is the result, and
      // evaluating it again would repeat its messages.
      return Some(apply_replace_all_ast(&args[0], rules).and_then(|r| {
        if crate::evaluator::core_eval::identical_exprs(&r, &args[0]) {
          Ok(r)
        } else {
          evaluate_expr_to_expr(&r)
        }
      }));
    }
    "ReplaceRepeated" if args.len() == 2 || args.len() == 3 => {
      let rules = unwrap_dispatch(&args[1]);
      if crate::evaluator::core_eval::reject_invalid_replace_rules(
        "ReplaceRepeated",
        rules,
      ) {
        return Some(Ok(unevaluated("ReplaceRepeated", args)));
      }
      // Optional third argument: MaxIterations -> n (default 65536).
      let max_iterations = if args.len() == 3 {
        extract_max_iterations(&args[2])?
      } else {
        crate::evaluator::pattern_matching::REPLACE_REPEATED_DEFAULT_MAX
      };
      return Some(
        crate::evaluator::pattern_matching::apply_replace_repeated_ast_with_max(
          &args[0],
          rules,
          max_iterations,
        ),
      );
    }
    "Replace" if args.len() == 2 => {
      let rules = unwrap_dispatch(&args[1]);
      if let Some(results) =
        crate::evaluator::core_eval::replace_by_each_list(name, &args[0], rules)
      {
        return Some(results);
      }
      if crate::evaluator::core_eval::reject_invalid_replace_rules(
        "Replace", rules,
      ) {
        return Some(Ok(unevaluated("Replace", args)));
      }
      return Some(
        apply_replace_ast(&args[0], rules)
          .and_then(|r| evaluate_expr_to_expr(&r)),
      );
    }
    // ReplaceList[expr, rules] / ReplaceList[expr, rules, n]
    // Enumerates all distinct bindings that match a list-shaped sequence rule
    // like `{___, x__, ___} -> {x}`. Falls back to the single-match path for
    // other rule shapes.
    "ReplaceList" if args.len() == 2 || args.len() == 3 => {
      let n_arg = args.get(2).cloned();
      let max_matches: Option<i128> = match &n_arg {
        Some(Expr::Integer(n)) => Some(*n),
        Some(Expr::Identifier(s)) if s == "Infinity" => None,
        None => None,
        _ => Some(-1),
      };
      if max_matches.is_some_and(|n| n < 0) {
        crate::emit_message(&crate::syntax::format_message_slots(
          "ReplaceList::innf: Non-negative integer or Infinity expected at \
           position 3 in {}.",
          &[&unevaluated("ReplaceList", args)],
        ));
        return Some(Ok(unevaluated("ReplaceList", args)));
      }
      if max_matches == Some(0) {
        return Some(Ok(Expr::List(vec![].into())));
      }

      let rules = unwrap_dispatch(&args[1]);
      if !matches!(rules, Expr::List(items)
        if items.iter().all(|i| matches!(i, Expr::List(_))))
        && crate::evaluator::core_eval::reject_invalid_replace_rules(
          name, rules,
        )
      {
        return Some(Ok(unevaluated(name, args)));
      }

      // ReplaceList[expr, Dispatch[rules], ...] behaves like the plain rules.
      if matches!(unwrap_dispatch(&args[1]), r if !std::ptr::eq(r, &raw const args[1]))
      {
        let mut inner_args = args.to_vec();
        inner_args[1] = unwrap_dispatch(&args[1]).clone();
        return Some(evaluate_expr_to_expr(&call("ReplaceList", inner_args)));
      }

      // ReplaceList[expr, {{rules1}, {rules2}, ...}, n] form: when every
      // top-level element of the rules argument is itself a list (with the
      // first element being a Rule/RuleDelayed), apply each rules-list
      // separately and collect the per-rules-list results into an outer list.
      if let Expr::List(rule_groups) = &args[1]
        && !rule_groups.is_empty()
        && rule_groups.iter().all(|g| {
          matches!(g, Expr::List(items) if items.iter().all(|it| matches!(it, Expr::Rule { .. } | Expr::RuleDelayed { .. })))
        })
      {
        let mut outer: Vec<Expr> = Vec::new();
        for group in rule_groups {
          let group_args: Vec<Expr> = if args.len() == 3 {
            vec![args[0].clone(), group.clone(), args[2].clone()]
          } else {
            vec![args[0].clone(), group.clone()]
          };
          let inner_call = call("ReplaceList", group_args);
          match evaluate_expr_to_expr(&inner_call) {
            Ok(r) => outer.push(r),
            Err(e) => return Some(Err(e)),
          }
        }
        return Some(Ok(Expr::List(outer.into())));
      }

      // ReplaceList[expr, {rule1, rule2, ...}, n]: a flat list of rules.
      // Apply each rule via the single-rule path and concatenate the
      // results, capping the total at `n`.
      if let Expr::List(rules) = &args[1]
        && !rules.is_empty()
        && rules
          .iter()
          .all(|r| matches!(r, Expr::Rule { .. } | Expr::RuleDelayed { .. }))
      {
        let mut combined: Vec<Expr> = Vec::new();
        'outer: for rule in rules {
          let inner_args: Vec<Expr> = if args.len() == 3 {
            vec![args[0].clone(), rule.clone(), args[2].clone()]
          } else {
            vec![args[0].clone(), rule.clone()]
          };
          let inner_call = call("ReplaceList", inner_args);
          let result = match evaluate_expr_to_expr(&inner_call) {
            Ok(r) => r,
            Err(e) => return Some(Err(e)),
          };
          if let Expr::List(items) = &result {
            for it in items {
              combined.push(it.clone());
              if let Some(n) = max_matches
                && combined.len() as i128 >= n
              {
                break 'outer;
              }
            }
          } else {
            combined.push(result);
            if let Some(n) = max_matches
              && combined.len() as i128 >= n
            {
              break 'outer;
            }
          }
        }
        return Some(Ok(Expr::List(combined.into())));
      }
      // Try the list-sequence enumerator first. Both `->` (Rule) and `:>`
      // (RuleDelayed) carry the same pattern/replacement shape here; the
      // replacement is substituted then evaluated either way. A condition
      // on the pattern moves onto the replacement, where
      // `instantiate_replacement` drops the matches that fail it.
      let rule_parts = match &args[1] {
        Expr::Rule {
          pattern,
          replacement,
        }
        | Expr::RuleDelayed {
          pattern,
          replacement,
        } => Some(move_pattern_condition(pattern, replacement)),
        _ => None,
      };
      if let Expr::List(expr_elems) = &args[0]
        && let Some((pattern, replacement)) = &rule_parts
        && let Expr::List(pat_elems) = pattern
        && let Some(all_bindings) =
          enumerate_list_sequence_matches(expr_elems, pat_elems)
      {
        let mut results: Vec<Expr> = Vec::new();
        for bindings in all_bindings {
          // A failing `/;` guard on the replacement drops this match.
          let evaluated =
            match crate::evaluator::pattern_matching::instantiate_replacement(
              replacement,
              &bindings,
            ) {
              Ok(Some(r)) => r,
              Ok(None) => continue,
              Err(e) => return Some(Err(e)),
            };
          results.push(evaluated);
          if let Some(n) = max_matches
            && results.len() as i128 >= n
          {
            break;
          }
        }
        return Some(Ok(Expr::List(results.into())));
      }
      // Flat partition enumerator: e.g. ReplaceList[a+b+c, x_+y_ -> {x,y}]
      // enumerates all Flat partitions of the expression args into
      // pat_args.len() non-empty groups. Handles both Rule and RuleDelayed,
      // and both the FunctionCall and the parsed BinaryOp forms of the
      // expression / pattern (e.g. `a b c` and `x_ y_` parse as BinaryOp Times,
      // not FunctionCall Times).
      if let Some((pattern, replacement)) = &rule_parts {
        // Normalize FunctionCall and operator-BinaryOp forms to (head, args).
        let head_args = |e: &Expr| -> Option<(String, Vec<Expr>)> {
          match e {
            Expr::FunctionCall { name, args } => {
              Some((name.clone(), args.to_vec()))
            }
            _ => crate::functions::expr_to_head_args(e),
          }
        };
        if let (Some((expr_head, expr_fargs)), Some((pat_head, pat_fargs))) =
          (head_args(&args[0]), head_args(pattern))
          && expr_head == pat_head
          && !pat_fargs.is_empty()
          && pat_fargs.len() <= expr_fargs.len()
        {
          let has_flat =
            crate::evaluator::listable::is_builtin_flat(&expr_head)
              || crate::func_attrs_contains(&expr_head, Attributes::Flat);
          if has_flat {
            let all_bindings =
              crate::evaluator::pattern_matching::enumerate_flat_partition_matches(
                &expr_head, &pat_fargs, &expr_fargs,
              );
            if !all_bindings.is_empty() {
              let mut results: Vec<Expr> = Vec::new();
              for bindings in all_bindings {
                // A failing `/;` guard on the replacement drops this match.
                let evaluated = match crate::evaluator::pattern_matching::instantiate_replacement(
                  replacement,
                  &bindings,
                ) {
                  Ok(Some(r)) => r,
                  Ok(None) => continue,
                  Err(e) => return Some(Err(e)),
                };
                results.push(evaluated);
                if let Some(n) = max_matches
                  && results.len() as i128 >= n
                {
                  break;
                }
              }
              return Some(Ok(Expr::List(results.into())));
            }
          } else if crate::evaluator::listable::is_builtin_orderless(&expr_head)
            || crate::func_attrs_contains(&expr_head, Attributes::Orderless)
          {
            // Orderless without Flat: every assignment of the arguments to
            // the pattern slots, e.g. `g[x_, y_]` on `g[a, b]` gives both
            // `{a, b}` and `{b, a}`.
            let all_bindings =
              crate::evaluator::pattern_matching::enumerate_orderless_matches(
                &pat_fargs,
                &expr_fargs,
              );
            let mut results: Vec<Expr> = Vec::new();
            for bindings in all_bindings {
              let evaluated = match crate::evaluator::pattern_matching::instantiate_replacement(
                replacement,
                &bindings,
              ) {
                Ok(Some(r)) => r,
                Ok(None) => continue,
                Err(e) => return Some(Err(e)),
              };
              results.push(evaluated);
              if let Some(n) = max_matches
                && results.len() as i128 >= n
              {
                break;
              }
            }
            return Some(Ok(Expr::List(results.into())));
          }
        }
      }
      // Fallback: ReplaceList matches the rule against the WHOLE expression
      // (level 0) only — it does not descend into subparts. Test the single
      // top-level match directly with the pattern matcher so that a rule
      // whose result equals the input (e.g. `x_ -> x`) is still reported,
      // instead of inferring "no match" from string equality.
      let rule_top = match &args[1] {
        Expr::Rule {
          pattern,
          replacement,
        }
        | Expr::RuleDelayed {
          pattern,
          replacement,
        } => Some((pattern.clone(), replacement.clone())),
        _ => None,
      };
      if let Some((pattern, replacement)) = rule_top {
        match crate::evaluator::pattern_matching::match_pattern(
          &args[0], &pattern,
        ) {
          Some(bindings) => {
            // A failing `/;` guard on the replacement is no match.
            return Some(
              crate::evaluator::pattern_matching::instantiate_replacement(
                &replacement,
                &bindings,
              )
              .map(|r| Expr::List(r.into_iter().collect::<Vec<_>>().into())),
            );
          }
          None => return Some(Ok(Expr::List(vec![].into()))),
        }
      }
      // Second argument is not a rule — leave unevaluated.
      return Some(Ok(unevaluated("ReplaceList", args)));
    }
    "Replace" if args.len() == 3 || args.len() == 4 => {
      // Replace[expr, rules, levelspec] or
      // Replace[expr, rules, levelspec, Heads -> True]
      // `Replace[expr, rules, Heads -> True]`: the option stands in the
      // level slot, which keeps its default `{0}`.
      let option_in_level_slot = matches!(&args[2], Expr::Rule { .. });
      let level = if option_in_level_slot {
        Expr::List(vec![Expr::Integer(0)].into())
      } else {
        args[2].clone()
      };
      let heads_on = args
        .get(if option_in_level_slot { 2 } else { 3 })
        .is_some_and(|opt| {
          matches!(opt,
            Expr::Rule { pattern, replacement }
              if matches!(pattern.as_ref(), Expr::Identifier(n) if n == "Heads")
                 && matches!(replacement.as_ref(), Expr::Identifier(s) if s == "True"))
        });
      let rules = unwrap_dispatch(&args[1]);
      if crate::evaluator::core_eval::reject_invalid_replace_rules(
        "Replace", rules,
      ) {
        return Some(Ok(unevaluated("Replace", args)));
      }
      return Some(
        apply_replace_with_level_ast(&args[0], rules, &level, heads_on)
          .and_then(|r| evaluate_expr_to_expr(&r)),
      );
    }

    "OutputForm" if args.len() == 1 => {
      // `wolframscript -code 'OutputForm[expr]'` returns the unevaluated
      // wrapper `OutputForm[<expr>]`; preserve it. Graphics/Graphics3D
      // arguments still collapse to the abbreviated `-Graphics-` /
      // `-Graphics3D-` form inside the wrapper, matching wolframscript.
      let inner = match &args[0] {
        Expr::FunctionCall { name: head, .. } if head == "Graphics" => {
          Expr::Raw("-Graphics-".to_string())
        }
        Expr::FunctionCall { name: head, .. } if head == "Graphics3D" => {
          Expr::Raw("-Graphics3D-".to_string())
        }
        other => other.clone(),
      };
      return Some(Ok(call1("OutputForm", inner)));
    }
    // ToBoxes[expr] / ToBoxes[expr, form] — convert expression to box form
    // StandardForm boxes, or TraditionalForm ones wrapped in their FormBox;
    // other forms stay unevaluated.
    "ToBoxes" if args.len() == 1 || args.len() == 2 => {
      return Some(Ok(match args.get(1) {
        None => with_text_glyphs(&expr_to_box_form(&args[0])),
        Some(Expr::Identifier(f)) if f == "StandardForm" => {
          with_text_glyphs(&expr_to_box_form(&args[0]))
        }
        Some(Expr::Identifier(f)) if f == "TraditionalForm" => call(
          "FormBox",
          vec![
            with_text_glyphs(&expr_to_box_form_traditional_text(&args[0])),
            args[1].clone(),
          ],
        ),
        Some(_) => unevaluated(name, args),
      }));
    }
    // MakeBoxes[expr] / MakeBoxes[expr, form] — convert unevaluated expression to box form
    // MakeBoxes has HoldAllComplete so its argument is not evaluated first.
    // Boxes are made for the forms in $BoxForms.
    "MakeBoxes"
      if args.len() == 2
        && !matches!(&args[1], Expr::Identifier(f)
          if f == "StandardForm" || f == "TraditionalForm")
        && !crate::functions::string_ast::TEX_BOXES
          .with(std::cell::Cell::get) =>
    {
      let call = unevaluated("MakeBoxes", args);
      crate::emit_message(&crate::syntax::format_message_pieces(&[
        crate::syntax::MessagePiece::Text("MakeBoxes::boxfmt: ".to_string()),
        crate::syntax::MessagePiece::Expr(&args[1]),
        crate::syntax::MessagePiece::Text(" in ".to_string()),
        crate::syntax::MessagePiece::Expr(&call),
        crate::syntax::MessagePiece::Text(
          " is not a box formatting type. A box formatting type is any \
           member of $BoxForms."
            .to_string(),
        ),
      ]));
      return Some(Ok(call));
    }
    "MakeBoxes" if args.len() == 1 || args.len() == 2 => {
      if was_asked_for_user_boxes(args) {
        return Some(Ok(unevaluated("MakeBoxes", args)));
      }
      if matches!(args.get(1), Some(Expr::Identifier(f)) if f == "TraditionalForm")
      {
        return Some(Ok(with_text_glyphs(&with_tf_box_text(|| {
          default_tf(&args[0])
        }))));
      }
      return Some(Ok(with_text_glyphs(&default_box_form(&args[0]))));
    }
    // RawBoxes[boxes] — wrapper that tells the display system to render boxes directly
    // It simply returns itself; the rendering pipeline in generate_output_svg() handles it.
    "RawBoxes" if args.len() == 1 => {
      return Some(Ok(unevaluated("RawBoxes", args)));
    }
    // DisplayForm[boxes] — wrapper that causes box expressions to be rendered visually.
    // It stays unevaluated; the rendering pipeline handles it like RawBoxes.
    "DisplayForm" if args.len() == 1 => {
      return Some(Ok(unevaluated("DisplayForm", args)));
    }
    // Low-level typesetting box constructors — these are inert and return themselves.
    "FractionBox" if args.len() == 2 || args.len() == 3 => {
      return Some(Ok(unevaluated(name, args)));
    }
    "SqrtBox" if args.len() == 1 || args.len() == 2 => {
      return Some(Ok(unevaluated(name, args)));
    }
    "SuperscriptBox" if args.len() == 2 => {
      return Some(Ok(unevaluated(name, args)));
    }
    "SubscriptBox" if args.len() == 2 => {
      return Some(Ok(unevaluated(name, args)));
    }
    "SubsuperscriptBox" if args.len() == 3 => {
      return Some(Ok(unevaluated(name, args)));
    }
    "OverscriptBox" if args.len() == 2 || args.len() == 3 => {
      return Some(Ok(unevaluated(name, args)));
    }
    "UnderscriptBox" if args.len() == 2 || args.len() == 3 => {
      return Some(Ok(unevaluated(name, args)));
    }
    "UnderoverscriptBox" if args.len() == 3 || args.len() == 4 => {
      return Some(Ok(unevaluated(name, args)));
    }
    "RadicalBox" if args.len() == 2 || args.len() == 3 => {
      return Some(Ok(unevaluated(name, args)));
    }
    "FrameBox" if !args.is_empty() => {
      return Some(Ok(unevaluated(name, args)));
    }
    "StyleBox" if !args.is_empty() => {
      return Some(Ok(unevaluated(name, args)));
    }
    "GridBox" if !args.is_empty() => {
      return Some(Ok(unevaluated(name, args)));
    }
    "TagBox" if args.len() == 2 => {
      return Some(Ok(unevaluated(name, args)));
    }
    // TemplateBox[{…}, "name"] — a front-end display template (a `Row` is
    // `TemplateBox[{…}, "RowDefault"]`). Inert.
    "TemplateBox" if args.len() >= 2 => {
      return Some(Ok(unevaluated(name, args)));
    }
    "InterpretationBox" if args.len() == 2 => {
      return Some(Ok(unevaluated(name, args)));
    }
    // FormBox[content, form] — inert box wrapper tagging the
    // content with a form (e.g. TraditionalForm). Stays unevaluated.
    "FormBox" if args.len() == 2 => {
      return Some(Ok(unevaluated(name, args)));
    }
    // The mesh objects ConvexHullMesh/DelaunayMesh/VoronoiMesh build are read
    // through their own accessors.
    "MeshCoordinates"
    | "MeshCells"
    | "MeshPrimitives"
    | "MeshCellCount"
    | "ConnectedMeshComponents"
      if !args.is_empty()
        && crate::functions::mesh_region::is_mesh_region(&args[0]) =>
    {
      return Some(crate::functions::mesh_region::mesh_accessor_ast(
        name, args,
      ));
    }
    // `RegionMeasure[region, d]` asks for the d-dimensional measure; below the
    // region's own dimension that is unbounded.
    "RegionMeasure"
      if args.len() == 2
        && crate::functions::mesh_region::is_mesh_region(&args[0]) =>
    {
      return Some(Ok(
        match (
          crate::functions::mesh_region::parse_mesh(&args[0]),
          &args[1],
        ) {
          (Some(mesh), Expr::Integer(d)) if *d >= 0 => {
            if *d as usize == mesh.dimension() {
              crate::functions::mesh_region::mesh_measure(&mesh)
                .unwrap_or_else(|| unevaluated(name, args))
            } else if (*d as usize) < mesh.dimension() {
              id_expr("Infinity")
            } else {
              Expr::Integer(0)
            }
          }
          _ => unevaluated(name, args),
        },
      ));
    }
    // A mesh region measures like the polygons it covers, or — a solid —
    // the volume they enclose.
    "RegionMeasure"
      if args.len() == 1
        && crate::functions::mesh_region::is_mesh_region(&args[0]) =>
    {
      return Some(Ok(
        crate::functions::mesh_region::parse_mesh(&args[0])
          .as_ref()
          .and_then(crate::functions::mesh_region::mesh_measure)
          .unwrap_or_else(|| unevaluated(name, args)),
      ));
    }
    "Area" | "Volume"
      if args.len() == 1
        && crate::functions::mesh_region::is_mesh_region(&args[0]) =>
    {
      return Some(Ok(
        crate::functions::mesh_region::parse_mesh(&args[0])
          .as_ref()
          .and_then(|mesh| {
            crate::functions::mesh_region::mesh_named_measure(mesh, name)
          })
          .unwrap_or_else(|| unevaluated(name, args)),
      ));
    }
    "SurfaceArea"
      if args.len() == 1
        && crate::functions::mesh_region::is_mesh_region(&args[0]) =>
    {
      return Some(Ok(
        crate::functions::mesh_region::parse_mesh(&args[0])
          .as_ref()
          .and_then(crate::functions::mesh_region::mesh_surface_area)
          .unwrap_or_else(|| unevaluated(name, args)),
      ));
    }
    "Perimeter"
      if args.len() == 1
        && crate::functions::mesh_region::is_mesh_region(&args[0]) =>
    {
      return Some(Ok(
        crate::functions::mesh_region::parse_mesh(&args[0])
          .as_ref()
          .and_then(crate::functions::mesh_region::mesh_perimeter)
          .unwrap_or_else(|| unevaluated(name, args)),
      ));
    }
    "RegionCentroid"
      if args.len() == 1
        && crate::functions::mesh_region::is_mesh_region(&args[0]) =>
    {
      return Some(Ok(
        crate::functions::mesh_region::parse_mesh(&args[0])
          .as_ref()
          .and_then(crate::functions::mesh_region::mesh_centroid)
          .unwrap_or_else(|| unevaluated(name, args)),
      ));
    }
    "RegionMember"
      if args.len() == 2
        && crate::functions::mesh_region::is_mesh_region(&args[0]) =>
    {
      return Some(Ok(
        crate::functions::mesh_region::mesh_region_member(&args[0], &args[1])
          .unwrap_or_else(|| unevaluated(name, args)),
      ));
    }
    "RegionDimension"
      if args.len() == 1
        && crate::functions::mesh_region::is_mesh_region(&args[0]) =>
    {
      return Some(Ok(
        match crate::functions::mesh_region::parse_mesh(&args[0]) {
          Some(mesh) => Expr::Integer(mesh.dimension() as i128),
          None => unevaluated(name, args),
        },
      ));
    }
    "RegionEmbeddingDimension"
      if args.len() == 1
        && crate::functions::mesh_region::is_mesh_region(&args[0]) =>
    {
      return Some(Ok(
        match crate::functions::mesh_region::parse_mesh(&args[0]).and_then(
          |mesh| match mesh.coordinates.first() {
            Some(Expr::List(pt)) => Some(pt.len()),
            _ => None,
          },
        ) {
          Some(n) => Expr::Integer(n as i128),
          None => unevaluated(name, args),
        },
      ));
    }
    "BoundedRegionQ"
      if args.len() == 1
        && crate::functions::mesh_region::is_mesh_region(&args[0]) =>
    {
      return Some(Ok(bool_expr(true)));
    }
    "RegionBounds"
      if args.len() == 1
        && crate::functions::mesh_region::is_mesh_region(&args[0]) =>
    {
      return Some(Ok(
        crate::functions::mesh_region::parse_mesh(&args[0])
          .as_ref()
          .and_then(crate::functions::mesh_region::mesh_bounds)
          .unwrap_or_else(|| unevaluated(name, args)),
      ));
    }
    // Area[…, opts] and Volume[…, opts]: AccuracyGoal, PerformanceGoal and
    // Assumptions leave an exact measure exact. A PrecisionGoal (an integer)
    // asks for the measure to that many digits, and so does a
    // WorkingPrecision when there is no PrecisionGoal (`Volume[Ball[],
    // PrecisionGoal -> 5]` is `4.18879…`5.`, MachinePrecision gives a machine
    // number). Any other PrecisionGoal leaves the call unevaluated.
    "Area" | "Volume"
      if args.len() > 1
        && matches!(args.last(), Some(Expr::Rule { pattern, .. })
          if matches!(pattern.as_ref(), Expr::Identifier(_))) =>
    {
      let (positional, opts) = super::split_trailing_options(args);
      if positional.is_empty() {
        return Some(Ok(unevaluated(name, args)));
      }
      let option =
        |key: &str| opts.iter().find(|(k, _)| k == key).map(|(_, v)| v.clone());
      let is_default = |v: &Expr| matches!(v, Expr::Identifier(n) if n == "Automatic" || n == "Infinity");
      let digits = match (option("PrecisionGoal"), option("WorkingPrecision")) {
        (Some(goal @ Expr::Integer(_)), _) => Some(goal),
        (Some(goal), _) if !is_default(&goal) => {
          return Some(Ok(unevaluated(name, args)));
        }
        (_, Some(p @ (Expr::Integer(_) | Expr::Real(_)))) => Some(p),
        (_, Some(m @ Expr::Identifier(_))) if matches!(&m, Expr::Identifier(n) if n == "MachinePrecision") => {
          Some(m)
        }
        _ => None,
      };
      let result =
        crate::evaluator::evaluate_function_call_ast(name, positional);
      return Some(match result {
        Ok(Expr::FunctionCall { name: ref head, .. }) if head == name => {
          Ok(unevaluated(name, args))
        }
        Ok(measure) => match digits {
          Some(Expr::Identifier(_)) => {
            evaluate_expr_to_expr(&call1("N", measure))
          }
          Some(p) => evaluate_expr_to_expr(&call("N", vec![measure, p])),
          None => Ok(measure),
        },
        other => other,
      });
    }
    // Area[region] — compute the area of a geometric region
    "Area" | "Volume" | "RegionMeasure"
      if args.len() == 1
        && let Some(measure) =
          crate::functions::region_integral::formula_measure(
            strip_region_wrapper(&args[0]),
            match name {
              "Area" => Some(2),
              "Volume" => Some(3),
              _ => None,
            },
          ) =>
    {
      return Some(Ok(measure));
    }
    "RegionCentroid"
      if args.len() == 1
        && let Some(centroid) =
          crate::functions::region_integral::formula_centroid(
            strip_region_wrapper(&args[0]),
          ) =>
    {
      return Some(Ok(centroid));
    }
    "RegionBounds"
      if args.len() == 1
        && let Some(bounds) =
          crate::functions::region_integral::formula_bounds(
            strip_region_wrapper(&args[0]),
          ) =>
    {
      return Some(Ok(bounds));
    }
    "Area" if args.len() == 1 => {
      return Some(
        compute_area(strip_region_wrapper(&args[0]))
          .map(|measure| at_region_precision(measure, &args[0])),
      );
    }
    // Area[{x[u, v], …}, {u, …}, {v, …}] and Volume[{x[u, v, w], …}, {u, …},
    // {v, …}, {w, …}]: the measure of a parametrized surface or solid
    "Area" if args.len() == 3 => {
      return Some(compute_parametric_measure("Area", args));
    }
    "Volume" if args.len() == 4 => {
      return Some(compute_parametric_measure("Volume", args));
    }
    // Volume[region] — n-dimensional measure of a geometric region
    "Volume" if args.len() == 1 => {
      return Some(
        compute_volume(strip_region_wrapper(&args[0]))
          .map(|measure| at_region_precision(measure, &args[0])),
      );
    }
    // SurfaceArea[region] — total boundary area of a 3-D solid
    "SurfaceArea" if args.len() == 1 => {
      return Some(compute_surface_area(strip_region_wrapper(&args[0])));
    }
    // RegionMeasure[…, WorkingPrecision -> p]: the measure evaluated to p
    // digits (to machine precision for MachinePrecision).
    "RegionMeasure"
      if args.len() >= 2
        && matches!(
          crate::functions::expr_form::rule_parts(&args[args.len() - 1]),
          Some((Expr::Identifier(n), _, _)) if n == "WorkingPrecision"
        ) =>
    {
      let (_, precision, _) =
        crate::functions::expr_form::rule_parts(&args[args.len() - 1])?;
      let precision = precision.clone();
      let measure = match evaluate_expr_to_expr(&call(
        "RegionMeasure",
        args[..args.len() - 1].to_vec(),
      )) {
        Ok(m) => m,
        Err(e) => return Some(Err(e)),
      };
      if matches!(&measure, Expr::FunctionCall { name: h, .. } if h == "RegionMeasure")
      {
        return Some(Ok(unevaluated(name, args)));
      }
      let numeric = match &precision {
        Expr::Identifier(m) if m == "MachinePrecision" => call1("N", measure),
        Expr::Integer(_) | Expr::Real(_) => {
          call("N", vec![measure, precision.clone()])
        }
        _ => return Some(Ok(unevaluated(name, args))),
      };
      return Some(evaluate_expr_to_expr(&numeric));
    }
    // RegionMeasure[{x1[u…], …}, {{u, umin, umax}, …}] — the measure of a
    // parametrized region; with a coordinate chart ("Polar", "Cylindrical",
    // …) as third argument the xi are coordinates in that chart.
    "RegionMeasure"
      if (args.len() == 2 || args.len() == 3)
        && matches!(&args[0], Expr::List(_))
        && matches!(&args[1], Expr::List(iters)
          if !iters.is_empty() && iters.iter().all(|i| matches!(i, Expr::List(spec) if spec.len() == 3)))
        && args.get(2).is_none_or(|c| matches!(c, Expr::String(_))) =>
    {
      let map = match args.get(2) {
        None => args[0].clone(),
        Some(chart) => match evaluate_expr_to_expr(&call(
          "CoordinateTransform",
          vec![
            Expr::Rule {
              pattern: Box::new(chart.clone()),
              replacement: Box::new(Expr::String("Cartesian".to_string())),
            },
            args[0].clone(),
          ],
        )) {
          Ok(m @ Expr::List(_)) => m,
          Ok(_) => return Some(Ok(unevaluated(name, args))),
          Err(e) => return Some(Err(e)),
        },
      };
      let Expr::List(iters) = &args[1] else {
        return None;
      };
      let mut measure_args = vec![map];
      measure_args.extend(iters.iter().cloned());
      return Some(
        compute_parametric_measure("RegionMeasure", &measure_args).map(|r| {
          match &r {
            Expr::FunctionCall { name: h, .. } if h == "RegionMeasure" => {
              unevaluated(name, args)
            }
            _ => r,
          }
        }),
      );
    }
    // RegionMeasure[region] — n-dim measure for explicit regions
    "RegionMeasure" if args.len() == 1 => {
      return Some(
        compute_region_measure(strip_region_wrapper(&args[0]))
          .map(|measure| at_region_precision(measure, &args[0])),
      );
    }
    // RegionMoment[region, {i1, …, in}] — the polynomial moment
    // Integrate[x1^i1 ⋯ xn^in, region]
    "RegionMoment" if args.len() == 2 => {
      return Some(compute_region_moment(
        strip_region_wrapper(&args[0]),
        &args[1],
      ));
    }
    // MomentOfInertia[reg] / [reg, pt] / [reg, pt, v]
    "MomentOfInertia" if (1..=3).contains(&args.len()) => {
      return Some(compute_moment_of_inertia(
        strip_region_wrapper(&args[0]),
        args,
      ));
    }
    "ShiftRegisterSequence" if !args.is_empty() => {
      return Some(
        crate::functions::shift_register::shift_register_sequence_ast(args),
      );
    }
    "RegionConvert" if args.len() == 2 => {
      return Some(crate::functions::region_convert::region_convert_ast(args));
    }
    "RegionMember"
      if args.len() == 2
        && let Some(member) =
          crate::functions::region_integral::membership_formula(
            strip_region_wrapper(&args[0]),
            &args[1],
          ) =>
    {
      return Some(Ok(member));
    }
    "RegionMember" if args.len() == 2 => {
      return Some(compute_region_member(
        strip_region_wrapper(&args[0]),
        &args[1],
      ));
    }
    "RegionDisjoint" => {
      return Some(Ok(compute_region_disjoint(args)));
    }
    "RegionIntersection"
    | "RegionUnion"
    | "RegionDifference"
    | "RegionSymmetricDifference" => {
      // A union or intersection of a list of regions is that of the regions.
      if matches!(name, "RegionIntersection" | "RegionUnion")
        && let [Expr::List(regions)] = args
      {
        return Some(compute_region_set_op(name, regions));
      }
      return Some(compute_region_set_op(name, args));
    }
    "RegionProduct" => {
      return Some(Ok(compute_region_product(args)));
    }
    "RegionDistance" if args.len() == 2 => {
      return Some(compute_region_distance(
        strip_region_wrapper(&args[0]),
        &args[1],
      ));
    }
    "RegionNearest" if args.len() == 2 => {
      return Some(compute_region_nearest(
        strip_region_wrapper(&args[0]),
        &args[1],
      ));
    }
    "SignedRegionDistance" if args.len() == 2 => {
      return Some(compute_signed_region_distance(
        strip_region_wrapper(&args[0]),
        &args[1],
      ));
    }
    "FindShortestCurve" if args.len() == 3 => {
      return Some(compute_find_shortest_curve(&args[0], &args[1], &args[2]));
    }
    "ShortestCurveDistance" if args.len() == 3 => {
      return Some(compute_shortest_curve_distance(
        &args[0], &args[1], &args[2],
      ));
    }
    "RegionBounds" if args.len() == 1 => {
      let region = strip_region_wrapper(&args[0]);
      if let Err(e) = claim_region_bounds(region) {
        return Some(Err(e));
      }
      return Some(Ok(compute_region_bounds(region)));
    }
    "RegionBounds" if args.len() == 2 => {
      let region = strip_region_wrapper(&args[0]);
      if let Err(e) = claim_region_bounds(region) {
        return Some(Err(e));
      }
      return Some(Ok(
        compute_region_bounds_typed(region, &args[1])
          .unwrap_or_else(|| unevaluated("RegionBounds", args)),
      ));
    }
    "RegionBoundary" if args.len() == 1 => {
      return Some(Ok(
        crate::functions::mesh_region::region_boundary(&args[0])
          .unwrap_or_else(|| unevaluated("RegionBoundary", args)),
      ));
    }
    "RegionDimension" if args.len() == 1 => {
      return Some(compute_region_dimension(strip_region_wrapper(&args[0])));
    }
    "RegionEmbeddingDimension" if args.len() == 1 => {
      return Some(Ok(compute_region_embedding_dimension(
        strip_region_wrapper(&args[0]),
      )));
    }
    "RegionCentroid" if args.len() == 1 => {
      return Some(compute_region_centroid(strip_region_wrapper(&args[0])));
    }
    // Three points of one dimension make a triangle.
    "ArcLength"
      if let [
        Expr::FunctionCall {
          name: head,
          args: own,
        },
      ] = args
        && head == "Triangle"
        && let [points] = own.as_slice()
        && !matches!(points, Expr::List(p) if p.len() == 3
          && p.iter().all(|q| matches!((q, &p[0]),
            (Expr::List(a), Expr::List(b)) if a.len() == b.len()))) =>
    {
      return Some(Ok(unevaluated(name, args)));
    }
    "ArcLength" if args.len() == 1 => {
      return Some(
        compute_arc_length(strip_region_wrapper(&args[0]))
          .map(|measure| at_region_precision(measure, &args[0])),
      );
    }
    "ArcLength" if args.len() == 2 => {
      return Some(compute_arc_length_curve(&args[0], &args[1], args));
    }
    // ArcLength[{q1, …}, {t, a, b}, "chart"]: the curve given in polar,
    // cylindrical or spherical coordinates.
    "ArcLength"
      if args.len() == 3
        && matches!(&args[2], Expr::String(c)
          if matches!(c.as_str(), "Cartesian" | "Polar" | "Cylindrical" | "Spherical")) =>
    {
      return Some(compute_arc_length_curve(&args[0], &args[1], args));
    }
    "Perimeter" if args.len() == 1 => {
      return Some(compute_perimeter(strip_region_wrapper(&args[0])));
    }
    "Insphere" if args.len() == 1 => {
      return Some(compute_insphere(&args[0]));
    }
    "Circumsphere" if args.len() == 1 => {
      return Some(compute_circumsphere(&args[0]));
    }
    "CircularArcThrough" if (1..=3).contains(&args.len()) => {
      return Some(compute_circular_arc_through(args));
    }
    "CaputoD" if args.len() == 2 => {
      return Some(crate::functions::caputo_d::caputo_d_ast(args));
    }
    // AngleBisector[{q1, p, q2}] — the interior-angle bisector at p, as an
    // InfiniteLine through p (2-D points only).
    "AngleBisector" if args.len() == 1 => {
      return Some(compute_angle_bisector(&args[0], false));
    }
    // "Interior" names the default bisector explicitly; "Exterior" bisects
    // the exterior angle at p.
    "AngleBisector"
      if args.len() == 2
        && matches!(&args[1], Expr::String(k) if k == "Interior" || k == "Exterior") =>
    {
      let exterior = matches!(&args[1], Expr::String(k) if k == "Exterior");
      return Some(
        compute_angle_bisector(&args[0], exterior).map(|r| {
          if matches!(&r, Expr::FunctionCall { name, .. } if name == "AngleBisector") {
            unevaluated("AngleBisector", args)
          } else {
            r
          }
        }),
      );
    }
    // PerpendicularBisector[{p1, p2}] — the perpendicular bisector of the
    // segment, as an InfiniteLine through its midpoint (2-D points only).
    "PerpendicularBisector" if args.len() == 1 => {
      return Some(compute_perpendicular_bisector(&args[0]));
    }
    // TriangleCenter[tri] / TriangleCenter[tri, ctype] — named triangle center
    "TriangleCenter" if args.len() == 1 || args.len() == 2 => {
      return Some(compute_triangle_center(args));
    }
    // TriangleConstruct[tri, construction] — lines and circles of a triangle
    "TriangleConstruct" if args.len() == 1 || args.len() == 2 => {
      return Some(compute_triangle_construct(args));
    }
    // TriangleMeasurement[tri] / TriangleMeasurement[tri, prop] — scalar
    // triangle measurements (Area default, Perimeter, radii, …)
    "TriangleMeasurement" if args.len() == 1 || args.len() == 2 => {
      return Some(crate::functions::math_ast::triangle_measurement_ast(args));
    }
    // BoundingRegion[pts] — smallest axis-aligned bounding box of a point list:
    // Rectangle for 2D points, Cuboid for 1D or >=3D. Named-method and region
    // forms are left unevaluated.
    "BoundingRegion" if args.len() == 1 || args.len() == 2 => {
      return Some(compute_bounding_region(args));
    }
    // CircumscribedBall[pts] — the smallest ball enclosing the points.
    "CircumscribedBall" if args.len() == 1 => {
      return Some(compute_circumscribed_ball(&args[0]));
    }
    "RegionWithin" if args.len() == 2 => {
      return Some(region_within(
        strip_region_wrapper(&args[0]),
        strip_region_wrapper(&args[1]),
        args,
      ));
    }
    // PlanarAngle is a planar (2-D) construct: every point must be a pair, and
    // higher-dimensional or malformed input stays unevaluated (matching
    // wolframscript, which leaves e.g. 3-D points unevaluated).
    "PlanarAngle" if args.len() == 1 || args.len() == 2 => {
      let is_2d = |e: &Expr| matches!(e, Expr::List(c) if c.len() == 2);
      // PlanarAngle[{q1, p, q2}] — angle at the middle vertex p;
      // PlanarAngle[p -> {q1, q2}] — angle at p between the half-lines
      // through q1 and q2.
      let points = match &args[0] {
        Expr::List(pts) if pts.len() == 3 && pts.iter().all(&is_2d) => {
          Some((pts[0].clone(), pts[1].clone(), pts[2].clone()))
        }
        Expr::Rule {
          pattern,
          replacement,
        } if is_2d(pattern) => match replacement.as_ref() {
          Expr::List(rays) if rays.len() == 2 && rays.iter().all(is_2d) => {
            Some((rays[0].clone(), (**pattern).clone(), rays[1].clone()))
          }
          _ => None,
        },
        _ => None,
      };
      let Some((q1, p, q2)) = points else {
        return Some(Ok(unevaluated("PlanarAngle", args)));
      };
      return Some(match args.get(1) {
        None => compute_planar_angle(&q1, &p, &q2),
        Some(Expr::String(kind)) => planar_angle_of_kind(&q1, &p, &q2, kind)
          .map(|r| r.unwrap_or_else(|| unevaluated("PlanarAngle", args))),
        Some(_) => Ok(unevaluated("PlanarAngle", args)),
      });
    }
    // PolygonCoordinates[poly] — the vertices of a 2-D polygon in canonical
    // (sorted) order. Degenerate (zero-area / collinear) polygons and non-2-D
    // vertex lists are left unevaluated, matching wolframscript.
    "PolygonCoordinates" if args.len() == 1 => {
      return Some(polygon_coordinates(strip_region_wrapper(&args[0]), args));
    }
    // PolygonAngle[poly] — interior angles at each vertex;
    // PolygonAngle[poly, vertex] — interior angle at one vertex.
    "PolygonAngle" if args.len() == 1 || args.len() == 2 => {
      return Some(compute_polygon_angle(args));
    }
    // QBinomial[n, k, q] — Gaussian binomial coefficient (q-binomial)
    "QBinomial" if args.len() == 3 => {
      if let (Expr::Integer(n), Expr::Integer(k)) = (&args[0], &args[1]) {
        let n = *n;
        let k = *k;
        // (Below the diagonal it takes a number for `q` to see the zero.)
        if k > n
          && n >= 0
          && !crate::functions::predicate_ast::is_numeric_q(&args[2])
        {
          return Some(Ok(unevaluated("QBinomial", args)));
        }
        if n < 0 && k > 0 {
          return Some(q_binomial_below_zero(args, n, k));
        }
        if k < 0 || (k > n && n >= 0) {
          return Some(Ok(Expr::Integer(0)));
        }
        if k == 0 || k == n {
          return Some(Ok(Expr::Integer(1)));
        }
        let q = &args[2];
        if matches!(q, Expr::Integer(1)) {
          return Some(crate::evaluator::evaluate_function_call_ast(
            "Binomial",
            &args[..2],
          ));
        }
        // Only evaluate for numeric q
        let is_numeric = matches!(q, Expr::Integer(_) | Expr::Real(_))
          || matches!(q, Expr::FunctionCall { name, .. } if name == "Rational");
        if !is_numeric {
          return Some(Ok(unevaluated("QBinomial", args)));
        }
        // Product[(1 - q^(n-i)) / (1 - q^(i+1)), {i, 0, k-1}]
        let mut result = Expr::Integer(1);
        for i in 0..k {
          let num = plus(vec![
            Expr::Integer(1),
            neg(pow(q.clone(), Expr::Integer(n - i))),
          ]);
          let den = plus(vec![
            Expr::Integer(1),
            neg(pow(q.clone(), Expr::Integer(i + 1))),
          ]);
          result =
            times(vec![result, times(vec![num, pow(den, Expr::Integer(-1))])]);
        }
        return Some(crate::evaluator::evaluate_expr_to_expr(&result));
      }
      return Some(match &args[2] {
        Expr::Integer(0) => Ok(Expr::Integer(1)),
        Expr::Integer(1) => {
          crate::evaluator::evaluate_function_call_ast("Binomial", &args[..2])
        }
        _ => Ok(unevaluated("QBinomial", args)),
      });
    }
    // RegionEqual[r1, r2, ...] — test whether regions are equal
    "RegionEqual" => {
      return Some(Ok(compute_region_equal(args)));
    }
    // FindSequenceFunction[list, var] — find a formula for an integer sequence
    "FindSequenceFunction"
      if args.len() == 2 && matches!(args[1], Expr::List(_)) =>
    {
      return Some(Ok(unevaluated("FindSequenceFunction", args)));
    }
    "FindSequenceFunction" if args.len() == 2 => {
      return Some(find_sequence_function(&args[0], &args[1]));
    }
    // Operator form: `FindSequenceFunction[seq]` returns a pure function such
    // that `FindSequenceFunction[seq][k]` is the k-th term. We build the
    // formula over a temporary variable and rewrite it to a `#1`-slot
    // function so it composes with Map etc.
    "FindSequenceFunction" if args.len() == 1 => {
      if !matches!(&args[0], Expr::List(_)) {
        crate::emit_message(&crate::syntax::format_message_with_expr(
          "FindSequenceFunction::list: List expected at position 1 in ",
          &unevaluated("FindSequenceFunction", args),
          ".",
        ));
        return Some(Ok(unevaluated("FindSequenceFunction", args)));
      }
      let formula =
        match find_sequence_function(&args[0], &id_expr("\u{f3a7}fsfvar")) {
          Ok(f) => f,
          Err(e) => return Some(Err(e)),
        };
      // If the formula couldn't be found it comes back as the unevaluated
      // 2-arg call; keep the operator form unevaluated in that case.
      if let Expr::FunctionCall {
        name: fname,
        args: _,
      } = &formula
        && fname == "FindSequenceFunction"
      {
        return Some(Ok(unevaluated("FindSequenceFunction", args)));
      }
      let body = crate::syntax::substitute_variable(
        &formula,
        "\u{f3a7}fsfvar",
        &Expr::Slot(1),
      );
      return Some(Ok(Expr::Function {
        body: Box::new(body),
      }));
    }
    // Activate[expr] — replace Inactive[f][args...] with f[args...] and evaluate
    "Activate" if args.len() == 1 || args.len() == 2 => {
      // Activate[expr, patt]: only heads that match the symbol pattern
      // (f, f | g, _, …) are activated.
      let filter = args.get(1);
      if let Some(patt) = filter
        && !is_symbol_pattern(patt)
      {
        crate::emit_message(&crate::syntax::format_message_with_expr(
          "Activate::sympatt: Symbol or symbol pattern expected at position 2 \
           in ",
          &unevaluated("Activate", args),
          ".",
        ));
        return Some(Ok(unevaluated("Activate", args)));
      }
      let activated = activate_expr(&args[0], filter);
      return Some(crate::evaluator::evaluate_expr_to_expr(&activated));
    }
    // Inactivate[expr] wraps every head H in `expr` with Inactive[H];
    // Inactivate[expr, h] only wraps heads named `h`. The first argument is
    // held (HoldFirst), so e.g. Inactivate[1 + 1] = Inactive[Plus][1, 1].
    "Inactivate" if !args.is_empty() => {
      // A trailing `Heads -> False` leaves compound heads like the `f[x]`
      // of `f[x][y]` alone.
      let all_args = args;
      let mut args = args;
      let mut heads = true;
      if let Some(last) = args.last()
        && let Some((Expr::Identifier(o), Expr::Identifier(v), _)) =
          crate::functions::expr_form::rule_parts(last)
        && o == "Heads"
        && (v == "True" || v == "False")
      {
        heads = v == "True";
        args = &args[..args.len() - 1];
      }
      if args.is_empty() || args.len() > 2 {
        return Some(Ok(unevaluated("Inactivate", all_args)));
      }
      // The second argument is a pattern the head symbols are matched
      // against (`g`, `g | h`, `Except[Integrate]`, …).
      let filter: Option<&Expr> = if args.len() == 2 {
        match &args[1] {
          // A list of heads is rejected by Wolfram (Inactivate::sympatt);
          // keep the call unevaluated to mirror that non-result.
          Expr::List(_) => {
            return Some(Ok(unevaluated("Inactivate", args)));
          }
          patt => Some(patt),
        }
      } else {
        None
      };
      INACTIVATE_HEADS.with(|h| h.set(heads));
      let result = inactivate_expr(&args[0], filter);
      INACTIVATE_HEADS.with(|h| h.set(true));
      return Some(Ok(result));
    }
    // Form wrappers -- keep as wrappers (matching wolframscript OutputForm behavior)
    "MathMLForm" | "StandardForm" | "InputForm" if !args.is_empty() => {
      return Some(Ok(unevaluated(name, args)));
    }
    // TraditionalForm[expr] — keep as-is (formatting wrapper, not eagerly evaluated)
    "TraditionalForm" if args.len() == 1 => {
      return Some(Ok(unevaluated("TraditionalForm", args)));
    }
    // Format[expr] / Format[expr, fmt] — look up user-defined rules in
    // FORMAT_VALUES (registered by `Format[pat] := body` and
    // `Format[pat, fmt] := body`). 1-arg rules (form-name = "") apply
    // to every form. With no matching rule the call is transparent and
    // returns the inner expression unchanged.
    // (A third argument is the width.)
    "Format" if args.len() == 3 => {
      if matches!(&args[2], Expr::Integer(n) if *n > 0) {
        return Some(crate::evaluator::evaluate_function_call_ast(
          "Format",
          &args[..2],
        ));
      }
      if !matches!(&args[1], Expr::Identifier(f) if f.ends_with("Form")) {
        return Some(Ok(unevaluated("Format", args)));
      }
      crate::emit_message(&crate::syntax::format_message_slots(
        "Format::intpm: Positive machine-sized integer expected at position 3 \
         in {}.",
        &[&unevaluated("Format", args)],
      ));
      return Some(Ok(unevaluated("Format", args)));
    }
    "Format" if !args.is_empty() && args.len() <= 2 => {
      let target_form = if args.len() >= 2 {
        if let Expr::Identifier(form) = &args[1] {
          Some(form.as_str())
        } else {
          None
        }
      } else {
        None
      };
      if let Some(formatted) = lookup_format_rule(&args[0], target_form) {
        return Some(formatted);
      }
      // No user rule matched. With `Format[expr, OutputForm]`, wolframscript
      // returns the 2D ASCII rendering of the expression.
      if args.len() == 2
        && matches!(&args[1], Expr::Identifier(f) if f == "OutputForm")
      {
        let rendered = crate::syntax::expr_to_output_form_2d(&args[0]);
        return Some(Ok(Expr::Raw(rendered)));
      }
      // A second argument that names no form leaves the call as it is.
      if args.len() == 2
        && !matches!(&args[1], Expr::Identifier(f) if f.ends_with("Form"))
      {
        return Some(Ok(unevaluated("Format", args)));
      }
      return Some(Ok(args[0].clone()));
    }

    // MeanAround[{x1, ..., xn}] = Around[N[Mean], N[StandardDeviation/Sqrt[n]]]
    "MeanAround" if args.len() == 1 => {
      let Expr::List(items) = &args[0] else {
        return Some(Ok(unevaluated("MeanAround", args)));
      };
      let n = items.len();
      if n == 0 {
        return Some(Ok(unevaluated("MeanAround", args)));
      }
      // Mean
      let mean_expr = call1("Mean", args[0].clone());
      let mean_n = call1("N", mean_expr);
      // StandardError = StandardDeviation / Sqrt[n]
      let std_dev = call1("StandardDeviation", args[0].clone());
      let sqrt_n = call1("Sqrt", Expr::Integer(n as i128));
      let std_err = div2(std_dev, sqrt_n);
      let std_err_n = call1("N", std_err);
      let mean_val = crate::evaluator::evaluate_expr_to_expr(&mean_n).ok();
      let err_val = crate::evaluator::evaluate_expr_to_expr(&std_err_n).ok();
      match (mean_val, err_val) {
        (Some(m), Some(e)) => {
          return Some(Ok(call("Around", vec![m, e])));
        }
        _ => {
          return Some(Ok(unevaluated("MeanAround", args)));
        }
      }
    }

    // Around[dist] — an approximate number from a distribution:
    // Around[N[Mean[dist]], N[StandardDeviation[dist]]].
    // Around[Interval[{a, b}]] treats the interval as a uniform distribution:
    // Around[(a+b)/2, (b-a)/(2 Sqrt[3])].
    "Around" if args.len() == 1 => {
      let unevaluated = || Some(Ok(unevaluated("Around", args)));
      return match &args[0] {
        Expr::FunctionCall {
          name: iname,
          args: iargs,
        } if iname == "Interval" && iargs.len() == 1 => {
          if let Expr::List(bounds) = &iargs[0]
            && bounds.len() == 2
            && let (Some(a), Some(b)) = (
              crate::functions::math_ast::try_eval_to_f64(&bounds[0]),
              crate::functions::math_ast::try_eval_to_f64(&bounds[1]),
            )
          {
            let value = f64::midpoint(a, b);
            // Around[Interval[{a, b}]] uses the interval half-width as the
            // uncertainty (wolframscript), not the uniform-distribution std.
            let uncertainty = (b - a).abs() / 2.0;
            if uncertainty == 0.0 {
              // Degenerate interval collapses to its exact bound value.
              return Some(Ok(bounds[0].clone()));
            }
            return Some(Ok(call(
              "Around",
              vec![Expr::Real(value), Expr::Real(uncertainty)],
            )));
          }
          unevaluated()
        }
        Expr::FunctionCall { name: dname, .. }
          if dname.ends_with("Distribution") =>
        {
          use crate::functions::math_ast::is_discrete_distribution;
          let invalid = crate::quietly(|| {
            crate::evaluator::evaluate_expr_to_expr(&call1(
              "DistributionParameterQ",
              args[0].clone(),
            ))
          })
          .is_ok_and(|q| matches!(&q, Expr::Identifier(f) if f == "False"));
          if invalid || is_discrete_distribution(&args[0]) {
            return unevaluated();
          }
          // A symmetric distribution has its mean and standard deviation.
          if matches!(
            dname.as_str(),
            "NormalDistribution" | "UniformDistribution"
          ) && crate::evaluator::has_free_symbols(&args[0])
          {
            return Some(evaluate_expr_to_expr(&call(
              "Around",
              vec![
                call1("Mean", args[0].clone()),
                call1(
                  "Simplify",
                  call1(
                    "PowerExpand$Inner",
                    call1("StandardDeviation", args[0].clone()),
                  ),
                ),
              ],
            )));
          }
          let number = |expr: Expr| -> Option<f64> {
            let value = crate::quietly(|| {
              crate::evaluator::evaluate_expr_to_expr(&call1("N", expr))
            })
            .ok()?;
            crate::functions::math_ast::try_eval_to_f64(&value)
          };
          let numeric_of = |stat: &str| number(call1(stat, args[0].clone()));
          // Another one has its median, and the distances to the quantiles
          // one standard deviation of a normal distribution away from it.
          let quantile = |sigmas: i128| {
            number(call(
              "Quantile",
              vec![
                args[0].clone(),
                call1(
                  "N",
                  call(
                    "CDF",
                    vec![
                      call("NormalDistribution", vec![]),
                      Expr::Integer(sigmas),
                    ],
                  ),
                ),
              ],
            ))
          };
          if let (Some(median), Some(low), Some(high)) =
            (quantile(0), quantile(-1), quantile(1))
          {
            let (below, above) = (median - low, high - median);
            let scale = below.abs().max(above.abs());
            let deviation = numeric_of("StandardDeviation");
            if (below - above).abs() > 1e-6 * scale {
              return Some(Ok(call(
                "Around",
                vec![
                  Expr::Real(median),
                  Expr::List(vec![Expr::Real(below), Expr::Real(above)].into()),
                ],
              )));
            }
            if deviation.is_none() {
              return Some(Ok(call(
                "Around",
                vec![Expr::Real(median), Expr::Real(above)],
              )));
            }
          }
          if let (Some(mean), Some(sd)) =
            (numeric_of("Mean"), numeric_of("StandardDeviation"))
          {
            if sd == 0.0 {
              return Some(Ok(Expr::Real(mean)));
            }
            return Some(Ok(call(
              "Around",
              vec![Expr::Real(mean), Expr::Real(sd)],
            )));
          }
          unevaluated()
        }
        // Repeated measurements: their mean and how far they scatter.
        Expr::List(items) if items.len() == 1 => {
          Some(crate::evaluator::evaluate_function_call_ast(
            "Around",
            items.as_slice(),
          ))
        }
        Expr::List(items) if items.len() > 1 => {
          let statistic = |head: &str| {
            crate::evaluator::evaluate_function_call_ast(head, args)
          };
          Some(statistic("Mean").and_then(|mean| {
            crate::evaluator::evaluate_function_call_ast(
              "Around",
              &[mean, statistic("StandardDeviation")?],
            )
          }))
        }
        // A number alone is taken to be exact.
        number if crate::functions::predicate_ast::is_numeric_q(number) => {
          Some(Ok(number.clone()))
        }
        _ => unevaluated(),
      };
    }

    // Around[value, uncertainty] — convert integer value to real when uncertainty is real
    // Around[{v1, v2, …}, u] threads over the list of central values, giving
    // each the same uncertainty: {Around[v1, u], Around[v2, u], …}.
    "Around" if args.len() == 2 && matches!(&args[0], Expr::List(_)) => {
      let Expr::List(values) = &args[0] else {
        unreachable!();
      };
      let results: Result<Vec<Expr>, InterpreterError> = values
        .iter()
        .map(|v| {
          crate::evaluator::evaluate_expr_to_expr(&call(
            "Around",
            vec![v.clone(), args[1].clone()],
          ))
        })
        .collect();
      return Some(results.map(|r| Expr::List(r.into())));
    }
    // An infinite or indeterminate value has no uncertainty to carry.
    "Around" if args.len() == 2 && infinite_value(&args[0]) => {
      return Some(Ok(args[0].clone()));
    }
    "Around" if args.len() >= 2 => {
      let mut new_args = args.to_vec();
      // Around[x, Scaled[s]] → Around[x, x*s] when both numeric.
      if let Expr::FunctionCall {
        name: sname,
        args: sargs,
      } = &new_args[1]
        && sname == "Scaled"
        && sargs.len() == 1
      {
        let x_num = crate::functions::math_ast::try_eval_to_f64(&new_args[0]);
        let s_num = crate::functions::math_ast::try_eval_to_f64(&sargs[0]);
        if let (Some(x), Some(s)) = (x_num, s_num) {
          new_args[1] = Expr::Real(x.abs() * s);
          if matches!(&new_args[0], Expr::Integer(_)) {
            new_args[0] = Expr::Real(x);
          }
          return Some(Ok(call("Around", new_args)));
        }
        // A fraction of a symbolic value.
        if s_num.is_none_or(|s| s >= 0.0)
          && x_num.is_none_or(|x| x >= 0.0)
          && !matches!(&sargs[0], Expr::List(_))
        {
          let share =
            crate::helpers::times2(new_args[0].clone(), sargs[0].clone());
          new_args[1] =
            crate::evaluator::evaluate_expr_to_expr(&share).unwrap_or(share);
        }
      }
      // A zero uncertainty collapses to the bare value (Around[5, 0] -> 5,
      // Around[5., 0.] -> 5.), matching wolframscript. The asymmetric
      // Around[x, {0, 0}] collapses the same way.
      fn is_zero_num(e: &Expr) -> bool {
        matches!(e, Expr::Integer(0)) || matches!(e, Expr::Real(z) if *z == 0.0)
      }
      let zero_uncertainty = new_args.len() == 2
        && match &new_args[1] {
          Expr::List(items) => {
            items.len() == 2 && items.iter().all(is_zero_num)
          }
          other => is_zero_num(other),
        };
      if zero_uncertainty {
        return Some(Ok(new_args[0].clone()));
      }
      // Around stores its central value and uncertainty as machine reals, so
      // exact arguments are promoted to Real: Around[5, 1] -> Around[5., 1.],
      // Around[3/4, 1/8] -> Around[0.75, 0.125] (matching wolframscript). The
      // components of an asymmetric {δ₋, δ₊} uncertainty are promoted the same
      // way. Symbolic arguments are left untouched.
      fn promote_to_real(a: &mut Expr) {
        match a {
          Expr::Integer(n) => *a = Expr::Real(*n as f64),
          Expr::FunctionCall { name, args }
            if name == "Rational" && args.len() == 2 =>
          {
            if let (Expr::Integer(n), Expr::Integer(d)) = (&args[0], &args[1])
              && *d != 0
            {
              *a = Expr::Real(*n as f64 / *d as f64);
            }
          }
          // A numeric constant expression (Sqrt[3], Pi/4) is its value.
          Expr::FunctionCall { .. }
          | Expr::Constant(_)
          | Expr::BinaryOp { .. }
            if crate::functions::math_ast::is_real_numeric(a) =>
          {
            if let Some(v) = crate::functions::math_ast::try_eval_to_f64(a) {
              *a = Expr::Real(v);
            }
          }
          _ => {}
        }
      }
      fn drop_sign(a: &mut Expr) {
        if let Expr::Real(v) = a {
          *v = v.abs();
        }
      }
      // A list that is no pair, or a sum or product with symbols, is no
      // uncertainty, and nothing changes.
      if let Expr::Integer(_) = &new_args[0]
        && match &new_args[1] {
          Expr::List(items) => items.len() != 2,
          other => {
            !crate::functions::predicate_ast::is_numeric_q(other)
              && !matches!(other, Expr::Identifier(n) if n == "Automatic")
              && !matches!(other, Expr::FunctionCall { name, .. }
                if name == "Quantity" || name == "Scaled")
          }
        }
      {
        return Some(Ok(call("Around", new_args)));
      }
      // (Anything beyond the uncertainty is carried along as it is.)
      for a in new_args.iter_mut().take(2) {
        if let Expr::List(items) = a {
          if items.len() == 2 {
            let mut promoted = items.to_vec();
            for item in &mut promoted {
              promote_to_real(item);
            }
            *a = Expr::List(promoted.into());
          }
        } else {
          promote_to_real(a);
        }
      }
      match &mut new_args[1] {
        Expr::List(items) if items.len() == 2 => {
          let mut sides = items.to_vec();
          sides.iter_mut().for_each(drop_sign);
          new_args[1] = Expr::List(sides.into());
        }
        one => drop_sign(one),
      }
      return Some(Ok(call("Around", new_args)));
    }

    // Symbolic operators with no built-in meaning -- just return as-is with evaluated args
    "Therefore" | "Because" | "TableForm" | "MatrixForm" | "Row" | "Grid"
    | "TextGrid" | "Column" | "Framed" | "Highlighted" => {
      return Some(Ok(unevaluated(name, args)));
    }

    // `In[k]` re-evaluates the input entered on line k; `In[]` and `In[-N]`
    // count back from the current line, i.e. `In[$Line - N]`. A line with
    // no recorded input — every line in script mode, where no history is
    // kept — stays unevaluated as `In[k]`, with the index clamped at 0.
    "In" => {
      let Some((_, index)) =
        super::evaluation_control::history_line_index("In", args)
      else {
        return Some(Ok(unevaluated("In", args)));
      };
      if index > 0
        && let Some((source, _guard)) = crate::begin_input_expansion(index)
      {
        return Some(crate::interpret_to_expr(&source));
      }
      return Some(Ok(call1("In", Expr::Integer(index.max(0)))));
    }

    // SequenceForm[a, b, c, ...] prints the concatenated string forms of
    // its arguments (strings are printed without surrounding quotes).
    "SequenceForm" => {
      let rendered = args
        .iter()
        .map(|a| match a {
          Expr::String(s) => s.clone(),
          _ => expr_to_string(a),
        })
        .collect::<String>();
      return Some(Ok(Expr::Raw(rendered)));
    }

    // A string names the symbol.
    "Default"
      if let Some(Expr::String(symbol)) = args.first()
        && symbol.starts_with(|c: char| c.is_alphabetic() || c == '$')
        && symbol
          .chars()
          .all(|c| c.is_alphanumeric() || matches!(c, '$' | '`')) =>
    {
      let mut named = args.to_vec();
      named[0] = Expr::Identifier(symbol.clone());
      return Some(evaluate_expr_to_expr(&call("Default", named)));
    }
    // Default[symbol] - return the default value for a built-in symbol
    "Default" if args.len() == 1 => {
      if let Expr::Identifier(sym) = &args[0]
        && let Some(val) = builtin_default_value(sym)
      {
        return Some(Ok(val));
      }
      // Return unevaluated for symbols without defaults
      return Some(Ok(unevaluated("Default", args)));
    }

    // Default[f, n] / Default[f, n, m] — when the user hasn't installed a
    // specific multi-argument Default[f, n] DownValue, fall through to the
    // single-argument Default[f] (matching Wolfram's lookup chain).
    "Default" if (args.len() == 2 || args.len() == 3) => {
      let positions = args[1..]
        .iter()
        .all(|p| matches!(p, Expr::Integer(n) if *n > 0));
      if let Expr::Identifier(sym) = &args[0]
        && positions
      {
        // First try the position-less form.
        let one_arg_call = call1("Default", args[0].clone());
        if let Ok(result) = evaluate_expr_to_expr(&one_arg_call) {
          let original = expr_to_string(&one_arg_call);
          let after = expr_to_string(&result);
          if after != original {
            return Some(Ok(result));
          }
        }
        // Try the builtin per-position default.
        if let Expr::Integer(pos) = &args[1]
          && *pos > 0
          && let Some(val) =
            builtin_default_value_at_position(sym, *pos as usize)
        {
          return Some(Ok(val));
        }
      }
      return Some(Ok(unevaluated("Default", args)));
    }

    _ => {}
  }
  None
}

/// Enumerate all ways a list of sequence-pattern slots can match a list of
/// expression elements. Each pattern slot is a `Pattern[name, BlankSequence]`
/// or `Pattern[name, BlankNullSequence]` (possibly with an empty name).
/// Returns `None` if the pattern structure isn't recognized.
/// Reap tag matching: a bare `_`-style pattern matches any tag via the
/// pattern matcher; any other expression compares structurally against the
/// tag. Keeps the behavior consistent with Wolfram's `Reap[expr, form]`,
/// where `form` is a symbol or a pattern like `_Symbol`, `_Integer`, etc.
/// Parse a `MaxIterations -> n` option argument into an iteration count.
/// Accepts a non-negative integer (clamped to >= 0) or `Infinity`, which maps
/// to the default safety cap. Returns `None` for any other shape.
/// `Dispatch[rules]` is a pre-compiled rule table; it applies exactly like
/// the plain `rules` it wraps.
/// `pattern /; cond -> rhs` as `pattern -> (rhs /; cond)`: the enumerators
/// of `ReplaceList` match the bare pattern, and `instantiate_replacement`
/// skips every match whose condition fails. A condition already on the
/// replacement joins it, pattern condition first.
fn move_pattern_condition(pattern: &Expr, replacement: &Expr) -> (Expr, Expr) {
  let Expr::FunctionCall { name, args } = pattern else {
    return (pattern.clone(), replacement.clone());
  };
  if name != "Condition" || args.len() != 2 {
    return (pattern.clone(), replacement.clone());
  }
  let (inner, cond) = (&args[0], &args[1]);
  let replacement = match replacement {
    Expr::FunctionCall { name, args }
      if name == "Condition" && args.len() == 2 =>
    {
      call(
        "Condition",
        vec![
          args[0].clone(),
          call("And", vec![cond.clone(), args[1].clone()]),
        ],
      )
    }
    _ => call("Condition", vec![replacement.clone(), cond.clone()]),
  };
  move_pattern_condition(inner, &replacement)
}

fn unwrap_dispatch(rules: &Expr) -> &Expr {
  match rules {
    Expr::FunctionCall { name, args }
      if name == "Dispatch" && args.len() == 1 =>
    {
      &args[0]
    }
    _ => rules,
  }
}

fn extract_max_iterations(opt: &Expr) -> Option<usize> {
  let (lhs, rhs) = match opt {
    Expr::Rule {
      pattern,
      replacement,
    } => (pattern.as_ref(), replacement.as_ref()),
    Expr::RuleDelayed {
      pattern,
      replacement,
    } => (pattern.as_ref(), replacement.as_ref()),
    Expr::FunctionCall { name, args }
      if (name == "Rule" || name == "RuleDelayed") && args.len() == 2 =>
    {
      (&args[0], &args[1])
    }
    _ => return None,
  };
  match lhs {
    Expr::Identifier(s) if s == "MaxIterations" => {}
    _ => return None,
  }
  match rhs {
    Expr::Integer(n) if *n >= 0 => Some(*n as usize),
    Expr::Constant(c) if c == "Infinity" => {
      Some(crate::evaluator::pattern_matching::REPLACE_REPEATED_DEFAULT_MAX)
    }
    Expr::Identifier(s) if s == "Infinity" => {
      Some(crate::evaluator::pattern_matching::REPLACE_REPEATED_DEFAULT_MAX)
    }
    _ => None,
  }
}

fn tag_matches_pattern(tag: &Expr, patt: &Expr) -> bool {
  if crate::evaluator::pattern_matching::contains_pattern(patt) {
    crate::evaluator::pattern_matching::match_pattern(tag, patt).is_some()
  } else {
    expr_to_string(tag) == expr_to_string(patt)
  }
}

fn enumerate_list_sequence_matches(
  expr_elems: &[Expr],
  pattern_elems: &[Expr],
) -> Option<Vec<Vec<(String, Expr)>>> {
  use crate::evaluator::pattern_matching::get_expr_head;
  // Parse each pattern slot into (name, min, max, head-constraint).
  // `max == None` means unbounded — consume as many as available.
  struct Slot<'a> {
    name: &'a str,
    min: usize,
    max: Option<usize>,
    head: Option<&'a str>,
    /// A structural element (`{x__}`, `f[y_]`, a literal) that takes
    /// exactly one element, matched with the general pattern matcher.
    single: Option<&'a Expr>,
  }
  // Map a blank_type (1=Blank, 2=BlankSequence, 3=BlankNullSequence) to
  // (min, max).
  let bounds = |blank_type: u8| -> Option<(usize, Option<usize>)> {
    match blank_type {
      1 => Some((1, Some(1))),
      2 => Some((1, None)),
      3 => Some((0, None)),
      _ => None,
    }
  };
  let mut slots: Vec<Slot> = Vec::with_capacity(pattern_elems.len());
  for p in pattern_elems {
    let slot: Slot = match p {
      Expr::Pattern {
        name,
        blank_type,
        head,
      } => {
        let (min, max) = bounds(*blank_type)?;
        Slot {
          name: name.as_str(),
          min,
          max,
          head: head.as_deref(),
          single: None,
        }
      }
      Expr::FunctionCall {
        name: fname,
        args: fargs,
      } if fname == "Pattern" && fargs.len() == 2 => {
        let name = if let Expr::Identifier(s) = &fargs[0] {
          s.as_str()
        } else {
          ""
        };
        let (blank_kind, head) = parse_blank_fc(&fargs[1])?;
        let (min, max) = bounds(blank_kind)?;
        Slot {
          name,
          min,
          max,
          head,
          single: None,
        }
      }
      _ => match parse_blank_fc(p) {
        Some((blank_kind, head)) => {
          let (min, max) = bounds(blank_kind)?;
          Slot {
            name: "",
            min,
            max,
            head,
            single: None,
          }
        }
        None if is_single_element_pattern(p) => Slot {
          name: "",
          min: 1,
          max: Some(1),
          head: None,
          single: Some(p),
        },
        None => return None,
      },
    };
    slots.push(slot);
  }

  // Brute-force enumeration: each slot takes between `min` and `max` elements.
  let n = expr_elems.len();
  let k = slots.len();
  if k == 0 {
    return if n == 0 {
      Some(vec![vec![]])
    } else {
      Some(vec![])
    };
  }
  let total_min: usize = slots.iter().map(|s| s.min).sum();
  if total_min > n {
    return Some(vec![]);
  }

  // Recurse over slot counts, respecting per-slot max bounds and head
  // constraints on the consumed elements.
  let mut results: Vec<Vec<(String, Expr)>> = Vec::new();
  let mut counts = vec![0usize; k];
  let mut single_bindings: Vec<Vec<(String, Expr)>> = vec![Vec::new(); k];
  #[allow(clippy::too_many_arguments)]
  fn recurse(
    idx: usize,
    pos: usize,
    counts: &mut Vec<usize>,
    single_bindings: &mut Vec<Vec<(String, Expr)>>,
    slots: &[Slot<'_>],
    expr_elems: &[Expr],
    results: &mut Vec<Vec<(String, Expr)>>,
  ) {
    let n = expr_elems.len();
    if idx == slots.len() {
      if pos != n {
        return;
      }
      // Build the binding set from the chosen counts. A name bound by
      // more than one slot must get the same value from each.
      let mut p = 0;
      let mut bindings: Vec<(String, Expr)> = Vec::new();
      for (i, slot) in slots.iter().enumerate() {
        let len = counts[i];
        let slice = &expr_elems[p..p + len];
        p += len;
        let new = if slot.single.is_some() {
          single_bindings[i].clone()
        } else if !slot.name.is_empty() {
          let value = if len == 1 {
            slice[0].clone()
          } else {
            unevaluated("Sequence", slice)
          };
          vec![(slot.name.to_string(), value)]
        } else {
          Vec::new()
        };
        if !crate::evaluator::pattern_matching::merge_bindings(
          &mut bindings,
          new,
        ) {
          return;
        }
      }
      results.push(bindings);
      return;
    }
    let slot = &slots[idx];
    // Remaining minimum required by later slots.
    let later_min: usize = slots[idx + 1..].iter().map(|s| s.min).sum();
    let avail = n - pos;
    let max_take = avail.saturating_sub(later_min);
    let upper = match slot.max {
      Some(m) => m.min(max_take),
      None => max_take,
    };
    for take in slot.min..=upper {
      // Verify the head constraint on every element this slot consumes.
      if let Some(h) = slot.head
        && !expr_elems[pos..pos + take]
          .iter()
          .all(|e| get_expr_head(e) == h)
      {
        continue;
      }
      if let Some(pattern) = slot.single {
        match crate::evaluator::pattern_matching::match_pattern(
          &expr_elems[pos],
          pattern,
        ) {
          Some(b) => single_bindings[idx] = b,
          None => continue,
        }
      }
      counts[idx] = take;
      recurse(
        idx + 1,
        pos + take,
        counts,
        single_bindings,
        slots,
        expr_elems,
        results,
      );
    }
    counts[idx] = 0;
  }
  recurse(
    0,
    0,
    &mut counts,
    &mut single_bindings,
    &slots,
    expr_elems,
    &mut results,
  );
  Some(results)
}

/// Whether a list-pattern element always matches exactly one element of
/// the list: a structural pattern such as `{x__}` or `f[y_, 1]`, or a
/// literal. Anything that can stand for a varying number of elements
/// (`Repeated`, `PatternSequence`, `Optional`, `Alternatives` of such
/// things, …) or that the enumerator would otherwise misread is excluded.
fn is_single_element_pattern(p: &Expr) -> bool {
  match p {
    Expr::List(_) => true,
    Expr::FunctionCall { name, .. } => !matches!(
      name.as_str(),
      "Pattern"
        | "Blank"
        | "BlankSequence"
        | "BlankNullSequence"
        | "Repeated"
        | "RepeatedNull"
        | "PatternSequence"
        | "OrderlessPatternSequence"
        | "Optional"
        | "Alternatives"
        | "Condition"
        | "PatternTest"
        | "Except"
        | "Longest"
        | "Shortest"
        | "HoldPattern"
        | "Verbatim"
        | "KeyValuePattern"
        | "Sequence"
    ),
    _ => !crate::evaluator::pattern_matching::contains_pattern(p),
  }
}

/// Parse a blank-like expression into (blank_type, head-constraint).
/// Returns `None` for anything that is not a Blank/BlankSequence/
/// BlankNullSequence (with an optional single head argument).
fn parse_blank_fc(expr: &Expr) -> Option<(u8, Option<&str>)> {
  match expr {
    Expr::Pattern {
      blank_type, head, ..
    } => Some((*blank_type, head.as_deref())),
    Expr::FunctionCall { name, args } => {
      let kind = match name.as_str() {
        "Blank" => 1u8,
        "BlankSequence" => 2,
        "BlankNullSequence" => 3,
        _ => return None,
      };
      let head = match args.first() {
        None => None,
        Some(Expr::Identifier(s)) => Some(s.as_str()),
        Some(_) => return None,
      };
      if args.len() > 1 {
        return None;
      }
      Some((kind, head))
    }
    _ => None,
  }
}

/// Format Information output for a built-in symbol.
fn format_builtin_information(
  sym: &str,
  info: Option<&crate::evaluator::BuiltinFunctionInfo>,
  builtin_attrs: Attributes,
  is_full: bool,
) -> Expr {
  // Collect user-set attributes (merged with built-in)
  let user_attrs = crate::FUNC_ATTRS.with(|m| m.borrow().get(sym).copied());
  let mut all_attrs = builtin_attrs;
  if let Some(ua) = user_attrs {
    all_attrs.add(ua.to_u32());
  }

  let description = info.map_or("", |i| i.description);

  // Build association fields as parallel lists: textual key -> value lines
  // (for the InputForm echo) and structured field entries (for the Grid SVG
  // card, which can render hyperlinks for fields with an associated URL).
  use crate::functions::information_render::InfoField;
  let mut fields: Vec<String> = Vec::new();
  let mut display_fields: Vec<InfoField> = Vec::new();
  fields.push(format!("Name -> {sym}"));
  display_fields.push(InfoField::text("Name", sym));
  if !description.is_empty() {
    fields.push(format!("Usage -> {description}"));
    display_fields.push(InfoField::text("Usage", description));
  }

  // Attributes are always shown — they affect evaluation semantics and are
  // cheap to display, so users shouldn't need `??sym` to see them.
  let attrs_repr = if all_attrs.is_empty() {
    "{}".to_string()
  } else {
    let vals = all_attrs.to_vec().join(", ");
    format!("{{{vals}}}")
  };
  fields.push(format!("Attributes -> {attrs_repr}"));
  display_fields.push(InfoField::text("Attributes", &attrs_repr));

  // Documentation URL — only when the symbol has a public docs page.
  // Display strips the `https://` prefix; the SVG card keeps the full URL
  // as the anchor target so the link remains clickable.
  if let Some(url) = crate::evaluator::get_doc_url(sym) {
    let display_url = url.trim_start_matches("https://").to_string();
    fields.push(format!("Documentation -> {display_url}"));
    display_fields.push(InfoField::link("Documentation", &display_url, url));
  }

  if is_full {
    // Full output: include all fields
    fields.push("ObjectType -> Symbol".to_string());
    display_fields.push(InfoField::text("ObjectType", "Symbol"));

    // Options
    let stored_opts =
      crate::FUNC_OPTIONS.with(|m| m.borrow().get(sym).cloned());
    if let Some(opts) = stored_opts
      && !opts.is_empty()
    {
      let opts_str = opts
        .iter()
        .map(expr_to_string)
        .collect::<Vec<_>>()
        .join(", ");
      fields.push(format!("Options -> {{{opts_str}}}"));
      display_fields
        .push(InfoField::text("Options", format!("{{{opts_str}}}")));
    } else {
      fields.push("Options -> {}".to_string());
      display_fields.push(InfoField::text("Options", "{}"));
    }

    fields.push(format!("FullName -> System`{sym}"));
    display_fields.push(InfoField::text("FullName", format!("System`{sym}")));
  }

  // Capture a graphical SVG card alongside the textual InputForm result.
  if let Some(svg) =
    crate::functions::information_render::render_information_card_svg(
      sym,
      &display_fields,
    )
  {
    crate::capture_graphics(&svg);
  }

  let _ = is_full; // is_full controls which fields appear above; the
  // wrapper is single-arg in wolframscript regardless.
  let result_str = format!("InformationData[<|{}|>]", fields.join(", "));
  information_record(result_str)
}

/// Look up `sym::usage` in the global MessageName DownValues, returning the
/// stored string body if any. Used by `Information[sym]` to populate the
/// Usage field.
fn lookup_usage_message(sym: &str) -> Option<String> {
  let func_defs = crate::FUNC_DEFS
    .with(|m| m.borrow().get("MessageName").cloned().unwrap_or_default());
  for rule in &func_defs {
    let (params, conds, _, _, _, body) = rule.parts();
    if params.len() != 2 {
      continue;
    }
    let mut slot0_match = false;
    let mut slot1_match = false;
    for c in conds {
      if let Some(Expr::Comparison {
        operands,
        operators,
      }) = c
        && operators.len() == 1
        && matches!(operators[0], ComparisonOp::SameQ)
        && operands.len() == 2
        && let Expr::Identifier(pname) = &operands[0]
      {
        if pname == &params[0]
          && matches!(&operands[1], Expr::Identifier(s) if s == sym)
        {
          slot0_match = true;
        } else if pname == &params[1]
          && matches!(&operands[1], Expr::String(s) if s == "usage")
        {
          slot1_match = true;
        }
      }
    }
    if slot0_match
      && slot1_match
      && let Expr::String(text) = body
    {
      return Some(text.clone());
    }
  }
  None
}

/// Format the stored UpValues for `sym` as the `Information`InformationValueForm`
/// wrapper Wolfram emits in `Information[sym]`. Returns `None` when no
/// UpValues are stored.
fn format_upvalues_field(sym: &str) -> Option<String> {
  let entries = crate::evaluator::definitions::up_values(sym);
  if entries.is_empty() {
    return None;
  }
  let rules: Vec<String> = entries
    .iter()
    .map(|rule| {
      format!(
        "{} :> {}",
        expr_to_string(&rule.lhs),
        expr_to_string(&rule.rhs)
      )
    })
    .collect();
  Some(format!(
    "Information`InformationValueForm[UpValues, {}, {{{}}}]",
    sym,
    rules.join(", ")
  ))
}

/// Format Information output for a user-defined symbol.
fn format_user_information(
  sym: &str,
  own_value: Option<crate::StoredValue>,
  user_attrs: Option<Attributes>,
  is_full: bool,
) -> Expr {
  // Build OwnValues field
  let own_str = if let Some(stored) = own_value {
    let val_str = match stored {
      crate::StoredValue::ExprVal(e) => expr_to_string(&e),
      crate::StoredValue::Raw(val) => val,
      crate::StoredValue::Association(items) => {
        let items_expr: Vec<(Expr, Expr)> = items
          .iter()
          .map(|(k, v)| {
            let key_expr = crate::syntax::string_to_expr(k)
              .unwrap_or(Expr::Identifier(k.clone()));
            (key_expr, v.clone())
          })
          .collect();
        expr_to_string(&Expr::Association(items_expr))
      }
    };
    format!(
      "Information`InformationValueForm[OwnValues, {sym}, {{{sym} -> {val_str}}}]"
    )
  } else {
    "None".to_string()
  };

  // Build DownValues field
  let rules = crate::evaluator::definitions::down_values(sym);
  let down_str = if rules.is_empty() {
    "None".to_string()
  } else {
    let rules: Vec<String> = rules
      .iter()
      .map(|rule| {
        format!(
          "{} :> {}",
          expr_to_string(&rule.lhs),
          expr_to_string(&rule.rhs)
        )
      })
      .collect();
    format!(
      "Information`InformationValueForm[DownValues, {}, {{{}}}]",
      crate::evaluator::contexts::display_name(sym),
      rules.join(", ")
    )
  };

  // Build Attributes field
  let attrs_str = if let Some(attrs) = user_attrs {
    if attrs.is_empty() {
      "{}".to_string()
    } else {
      let vals = attrs.to_vec().join(", ");
      format!("{{{vals}}}")
    }
  } else {
    "{}".to_string()
  };

  // Usage: prefer the user-installed `sym::usage` message, falling back
  // to the bare context-qualified name `Global` `sym` that wolframscript
  // shows when no usage has been set.
  let usage_str = match lookup_usage_message(sym) {
    Some(text) => text,
    None => {
      if sym.contains('`') {
        sym.to_string()
      } else {
        format!("Global`{sym}")
      }
    }
  };

  // UpValues from `g[…sym…] ^:= …` style assignments.
  let up_str = format_upvalues_field(sym).unwrap_or_else(|| "None".to_string());

  // Capture a graphical SVG card alongside the textual InputForm result.
  // The card surfaces only the fields that carry information (skipping
  // the long list of `None` placeholders that bloat the textual form).
  use crate::functions::information_render::InfoField;
  let mut display_fields: Vec<InfoField> = Vec::new();
  display_fields.push(InfoField::text("ObjectType", "Symbol"));
  display_fields.push(InfoField::text("Usage", &usage_str));
  if own_str != "None" {
    display_fields.push(InfoField::text("OwnValues", &own_str));
  }
  if up_str != "None" {
    display_fields.push(InfoField::text("UpValues", &up_str));
  }
  if down_str != "None" {
    display_fields.push(InfoField::text("DownValues", &down_str));
  }
  display_fields.push(InfoField::text("Attributes", &attrs_str));
  // `FullName` is the symbol's name in its own context, which is `Global``
  // only for a symbol that was read outside any package.
  let full_name = if sym.contains('`') {
    sym.to_string()
  } else {
    format!("Global`{sym}")
  };
  display_fields.push(InfoField::text("FullName", &full_name));
  if let Some(svg) =
    crate::functions::information_render::render_information_card_svg(
      sym,
      &display_fields,
    )
  {
    crate::capture_graphics(&svg);
  }

  if is_full {
    // Full output: all fields
    // Options
    let stored_opts =
      crate::FUNC_OPTIONS.with(|m| m.borrow().get(sym).cloned());
    let opts_str = if let Some(opts) = stored_opts
      && !opts.is_empty()
    {
      let s = opts
        .iter()
        .map(expr_to_string)
        .collect::<Vec<_>>()
        .join(", ");
      format!("{{{s}}}")
    } else {
      "None".to_string()
    };

    let result_str = format!(
      "InformationData[<|ObjectType -> Symbol, \
       Usage -> {usage_str}, \
       Documentation -> None, \
       OwnValues -> {own_str}, \
       UpValues -> {up_str}, \
       DownValues -> {down_str}, \
       SubValues -> None, \
       DefaultValues -> None, \
       NValues -> None, \
       FormatValues -> None, \
       Options -> {opts_str}, \
       Attributes -> {attrs_str}, \
       FullName -> {full_name}|>]"
    );
    information_record(result_str)
  } else {
    let result_str = format!(
      "InformationData[<|ObjectType -> Symbol, \
       Usage -> {usage_str}, \
       Documentation -> None, \
       OwnValues -> {own_str}, \
       UpValues -> {up_str}, \
       DownValues -> {down_str}, \
       SubValues -> None, \
       DefaultValues -> None, \
       NValues -> None, \
       FormatValues -> None, \
       Options -> None, \
       Attributes -> {attrs_str}, \
       FullName -> {full_name}|>]"
    );
    information_record(result_str)
  }
}

/// The `InformationData[…]` record as an expression rather than pre-rendered
/// text, so `Head` answers `InformationData` the way wolframscript does. The
/// record body stays raw — it holds usage text and URLs that are not
/// expressions — so the printed form is unchanged.
fn information_record(rendered: String) -> Expr {
  match rendered
    .strip_prefix("InformationData[")
    .and_then(|body| body.strip_suffix(']'))
  {
    Some(body) => call1("InformationData", Expr::Raw(body.to_string())),
    None => Expr::Raw(rendered),
  }
}

/// Return the built-in Default value for a symbol as an Expr, if one exists.
/// This is Default[f] — the position-independent default.
pub fn builtin_default_value(sym: &str) -> Option<Expr> {
  match sym {
    "Plus" => Some(Expr::Integer(0)),
    "Times" => Some(Expr::Integer(1)),
    _ => None,
  }
}

/// Return the built-in Default value for a symbol at a specific position.
/// This is Default[f, position] — position is 1-indexed.
pub fn builtin_default_value_at_position(
  sym: &str,
  position: usize,
) -> Option<Expr> {
  match (sym, position) {
    ("Plus", _) => Some(Expr::Integer(0)),
    ("Times", _) => Some(Expr::Integer(1)),
    ("Power", 2) => Some(Expr::Integer(1)),
    _ => None,
  }
}

/// The FrontEnd's script template for `Superscript`/`Subsuperscript`
/// (`name`) over the boxed parts: `TemplateBox[{x, "3"}, "Superscript",
/// SyntaxForm -> SuperscriptBox]`.
fn script_template(name: &str, parts: Vec<Expr>) -> Expr {
  call(
    "TemplateBox",
    vec![
      Expr::List(parts.into()),
      str_expr(name),
      crate::helpers::rule_expr(
        Expr::Identifier("SyntaxForm".to_string()),
        Expr::Identifier(format!("{name}Box")),
      ),
    ],
  )
}

/// The box of an operator token of a display wrapper: an operator the
/// FrontEnd recognizes is its bare text (`+`, `&&`), any other string a
/// quoted literal (`"foo"`), anything else its own boxes.
fn operator_form_token_box(
  op: &Expr,
  position: crate::syntax::OperatorPosition,
  boxes: &dyn Fn(&Expr) -> Expr,
) -> Expr {
  match op {
    Expr::String(s)
      if crate::syntax::box_operator_token(s, position).is_some() =>
    {
      str_expr(s)
    }
    other => boxes(other),
  }
}

/// The box of an operand of a display wrapper, bracketed when it is an
/// operator row binding no tighter than the wrapper's operator token
/// (`precedence`): `(a + b)*c`, `a b + c`, `f@(a!)`. A script, fraction or
/// root is a unit of its own and never bracketed.
fn operator_form_operand_box(
  operand: &Expr,
  precedence: f64,
  boxes: &dyn Fn(&Expr) -> Expr,
) -> Expr {
  let operand = canonical_operator_call(operand);
  let boxed = boxes(&operand);
  if boxed_operand_bracketed(&operand, &boxed, precedence) {
    paren_box(boxed)
  } else {
    boxed
  }
}

fn boxed_operand_bracketed(
  operand: &Expr,
  boxed: &Expr,
  precedence: f64,
) -> bool {
  matches!(boxed, Expr::FunctionCall { name, .. } if name == "RowBox")
    && crate::syntax::operator_display_precedence(operand)
      .is_some_and(|p| p <= precedence)
}

/// Whether the operand of a display wrapper is bracketed next to an operator
/// token of `precedence` (see `operator_form_operand_box`), for renderers
/// that lay the row out as text (TeX).
pub(crate) fn operator_form_operand_bracketed(
  operand: &Expr,
  precedence: f64,
) -> bool {
  let operand = canonical_operator_call(operand);
  boxed_operand_bracketed(&operand, &expr_to_box_form(&operand), precedence)
}

/// The row of an `Infix` layout, its operands and operator boxed by
/// `boxes` (StandardForm or TraditionalForm).
fn infix_row(
  layout: &crate::syntax::InfixLayout,
  boxes: &dyn Fn(&Expr) -> Expr,
) -> Expr {
  use crate::syntax::{InfixOperator, OperatorPosition};
  let (separator, precedence) = match &layout.operator {
    InfixOperator::Head(head) => (
      vec![
        str_expr(" "),
        str_expr("~"),
        str_expr(head),
        str_expr("~"),
        str_expr(" "),
      ],
      crate::syntax::INFIX_DEFAULT_PRECEDENCE as f64,
    ),
    InfixOperator::Given(op) => (
      vec![operator_form_token_box(op, OperatorPosition::Infix, boxes)],
      crate::syntax::box_operator_token_precedence(op, OperatorPosition::Infix),
    ),
  };
  let mut row = Vec::new();
  for (i, operand) in layout.operands.iter().enumerate() {
    if i > 0 {
      row.extend(separator.iter().cloned());
    }
    row.push(operator_form_operand_box(operand, precedence, boxes));
  }
  row_box(row)
}

/// The row of `Prefix[f[x]]` (`f@x`) or `Postfix[f[x]]` (`x//f`), or with an
/// operator in place of the head, `!x`, `x!`.
fn prefix_postfix_row(
  name: &str,
  args: &[Expr],
  boxes: &dyn Fn(&Expr) -> Expr,
) -> Expr {
  use crate::syntax::OperatorPosition;
  let Some((head, operand, op)) = crate::syntax::prefix_postfix_parts(args)
  else {
    unreachable!("guarded by the caller")
  };
  let position = if name == "Prefix" {
    OperatorPosition::Prefix
  } else {
    OperatorPosition::Postfix
  };
  let default_op = if name == "Prefix" { "@" } else { "//" };
  let token = op.cloned().unwrap_or_else(|| str_expr(default_op));
  let precedence =
    crate::syntax::box_operator_token_precedence(&token, position);
  let operand = operator_form_operand_box(operand, precedence, boxes);
  let token = operator_form_token_box(&token, position, boxes);
  match (position, op) {
    (OperatorPosition::Prefix, Some(_)) => row_box(vec![token, operand]),
    (OperatorPosition::Prefix, None) => {
      row_box(vec![str_expr(head), token, operand])
    }
    (_, Some(_)) => row_box(vec![operand, token]),
    (_, None) => row_box(vec![operand, token, str_expr(head)]),
  }
}

/// `InterpretationBox[boxes, expr, Editable -> False]`: boxes that read
/// back as `expr`.
fn interpretation_box_of(boxes: Expr, expr: &Expr) -> Expr {
  call(
    "InterpretationBox",
    vec![
      boxes,
      expr.clone(),
      crate::helpers::rule_expr(
        Expr::Identifier("Editable".to_string()),
        Expr::Identifier("False".to_string()),
      ),
    ],
  )
}

/// The most `RowBox`es nested one in another along any path of a box tree.
fn row_box_depth(boxes: &Expr) -> usize {
  /// A letter or number, styled or not.
  fn is_atom_box(b: &Expr) -> bool {
    match b {
      Expr::String(_) => true,
      Expr::FunctionCall { name, args } if name == "StyleBox" => {
        args.first().is_some_and(is_atom_box)
      }
      _ => false,
    }
  }
  match boxes {
    Expr::FunctionCall { name, args } => {
      let inner = args.iter().map(row_box_depth).max().unwrap_or(0);
      let row: &[Expr] = match args.as_slice() {
        [Expr::List(row)] if name == "RowBox" => row,
        _ => &[],
      };
      let is_sign =
        |b: &Expr| matches!(b, Expr::String(s) if s == "-" || s == "+");
      // A signed argument, `-x`, is as light as the argument; a sum of
      // anything but bare symbols and numbers counts as nested.
      if row.len() == 2 && is_sign(&row[0]) {
        return inner;
      }
      if row.len() > 2 && is_sign(&row[1]) && !row.iter().all(is_atom_box) {
        return (inner + 1).max(2);
      }
      inner + usize::from(name == "RowBox" || name == "FractionBox")
    }
    Expr::List(items) => items.iter().map(row_box_depth).max().unwrap_or(0),
    _ => 0,
  }
}

fn row_box(row: Vec<Expr>) -> Expr {
  call1("RowBox", Expr::List(row.into()))
}

/// The number an unevaluated `1/2` or `-1/2` stands for: as an exponent it
/// sets as a radical, like the evaluated one.
fn written_half(exp: &Expr) -> Option<Expr> {
  let half =
    |n: i128| call("Rational", vec![Expr::Integer(n), Expr::Integer(2)]);
  let Expr::FunctionCall { name, args } = &canonical_operator_call(exp) else {
    return None;
  };
  match (name.as_str(), args.as_slice()) {
    ("Power", [Expr::Integer(2), Expr::Integer(-1)]) => Some(half(1)),
    ("Times", [Expr::Integer(-1), factor])
      if written_half(factor).is_some() =>
    {
      Some(half(-1))
    }
    _ => None,
  }
}

/// An exponent that is a quotient is written inline in StandardForm, as
/// wolframscript does: `x^(3/2)` boxes as `SuperscriptBox["x",
/// RowBox[{"3", "/", "2"}]]` rather than a stacked `FractionBox`, and
/// `x^(-a/b)` keeps its sign before the inline quotient. A numerator that
/// is a sum, or a denominator that is a sum or a product, is parenthesized
/// so the flat quotient reads as the stacked one did.
fn inline_exponent_quotient(exp: Expr) -> Expr {
  /// Whether `operand` of an inline `/` needs parentheses: a sum always;
  /// a product only in the denominator, where `a/b c` would read as
  /// `(a/b) c`.
  fn needs_parens(operand: &Expr, denominator: bool) -> bool {
    let Expr::FunctionCall { name, args } = operand else {
      return false;
    };
    if name != "RowBox" {
      return false;
    }
    let Some(Expr::List(items)) = args.first() else {
      return false;
    };
    let token = |i: usize| match items.get(i) {
      Some(Expr::String(s)) => Some(s.as_str()),
      _ => None,
    };
    // Already bracketed (`(…)`) or a call (`f[…]`).
    if token(0) == Some("(") || token(1) == Some("[") {
      return false;
    }
    let has_token = |skip: usize, ops: &[&str]| {
      items
        .iter()
        .skip(skip)
        .any(|it| matches!(it, Expr::String(s) if ops.contains(&s.as_str())))
    };
    // A lone leading sign (`-a`) is not a sum, but it is a product
    // (`-1 a`) in the denominator.
    has_token(1, &["+", "-"]) || (denominator && has_token(0, &[" ", "*", "-"]))
  }
  match exp {
    Expr::FunctionCall { ref name, ref args }
      if name == "FractionBox" && args.len() == 2 =>
    {
      let num = if needs_parens(&args[0], false) {
        paren_box(args[0].clone())
      } else {
        args[0].clone()
      };
      let den = if needs_parens(&args[1], true) {
        paren_box(args[1].clone())
      } else {
        args[1].clone()
      };
      row_box(vec![num, str_expr("/"), den])
    }
    // `RowBox[{"-", FractionBox[a, b]}]` (the boxes of `-a/b`).
    Expr::FunctionCall { ref name, ref args } if name == "RowBox" => {
      match args.first() {
        Some(Expr::List(items))
          if items.len() == 2
            && matches!(&items[0], Expr::String(s) if s == "-")
            && matches!(&items[1], Expr::FunctionCall { name, .. }
              if name == "FractionBox") =>
        {
          row_box(vec![
            items[0].clone(),
            inline_exponent_quotient(items[1].clone()),
          ])
        }
        _ => exp,
      }
    }
    _ => exp,
  }
}

/// Wrap a box form in parentheses: RowBox[{"(", inner, ")"}].
fn paren_box(inner: Expr) -> Expr {
  let row = vec![str_expr("("), inner, str_expr(")")];
  row_box(row)
}

/// Box form for a `StringForm` argument. Like `expr_to_box_form`, except a
/// plain string substitutes as its raw text (`hello`) rather than the
/// quoted literal (`"hello"`) `expr_to_box_form` gives an ordinary
/// `Expr::String` expression (its ordinary box form: MakeBoxes quotes a
/// string literal) — Wolfram shows a `StringForm` string argument
/// unquoted. Recurses through `Style[…]` (keeping its directives, as
/// `expr_to_box_form` does) so `Style["hello", Red]` keeps both the
/// unquoting and the color.
fn string_form_arg_boxes(value: &Expr) -> Expr {
  match value {
    Expr::String(s) => Expr::String(s.clone()),
    Expr::FunctionCall { name, args }
      if name == "Style" && !args.is_empty() =>
    {
      let inner = string_form_arg_boxes(&args[0]);
      if args.len() > 1 {
        let mut items = vec![inner];
        items.extend(args[1..].iter().cloned());
        call("StyleBox", items)
      } else {
        inner
      }
    }
    other => expr_to_box_form(other),
  }
}

/// Box form of `StringForm["template", args…]`: a `RowBox` alternating the
/// template's literal text with each substituted argument's own box form
/// (so e.g. a `Style[a, Red]` argument keeps its `StyleBox`/color instead of
/// collapsing to plain text). `None` for anything else, including a
/// `StringForm` whose template isn't a literal string.
fn string_form_boxes(expr: &Expr) -> Option<Expr> {
  let Expr::FunctionCall { name, args } = expr else {
    return None;
  };
  if name != "StringForm" || args.is_empty() {
    return None;
  }
  let Expr::String(template) = &args[0] else {
    return None;
  };
  let values = &args[1..];
  // `format_string_form_with` already implements the `` `` ``/`` `n` ``
  // slot-parsing (including out-of-range warnings); reuse it to split the
  // template, but have its per-argument formatter emit a private-use-area
  // marker encoding the argument's index instead of rendered text, then
  // splice each argument's own box form in at its marker below. Two
  // markers in a row (an empty literal segment) are collapsed away by the
  // final filter.
  const MARK: char = '\u{E000}';
  let marked = crate::functions::string_ast::format_string_form_with(
    template,
    values,
    |v| {
      let idx = values.iter().position(|x| std::ptr::eq(x, v)).unwrap_or(0);
      format!("{MARK}{idx}{MARK}")
    },
  );
  let mut pieces: Vec<Expr> = Vec::new();
  for (i, segment) in marked.split(MARK).enumerate() {
    if i % 2 == 0 {
      if !segment.is_empty() {
        pieces.push(str_expr(segment));
      }
    } else if let Ok(idx) = segment.parse::<usize>()
      && let Some(value) = values.get(idx)
    {
      pieces.push(string_form_arg_boxes(value));
    }
  }
  Some(match pieces.len() {
    0 => Expr::String(String::new()),
    1 => pieces.into_iter().next().unwrap(),
    _ => row_box(pieces),
  })
}

/// Returns true if `expr` is an additive expression (Plus or BinaryOp::Plus/Minus)
/// that needs to be parenthesized when used as a sub-expression in a Power base
/// or Times factor (so the rendered output is unambiguous).
fn needs_paren_in_product(expr: &Expr) -> bool {
  match expr {
    // A held term draws as its content and is bracketed like it.
    Expr::FunctionCall { name, args }
      if matches!(name.as_str(), "HoldForm" | "HoldCompleteForm" | "Defer")
        && args.len() == 1 =>
    {
      needs_paren_in_product(&args[0])
    }
    Expr::FunctionCall { name, args } => {
      (matches!(name.as_str(), "Plus" | "Element" | "NotElement")
        && args.len() >= 2)
        // Negative term Times[-n, ...] renders with a leading minus sign
        // and also needs parens when used as a multiplicand/Power base.
        || (name == "Times"
          && args.len() >= 2
          && matches!(&args[0], Expr::Integer(n) if *n < 0))
    }
    Expr::BinaryOp { op, .. } => {
      matches!(op, BinaryOperator::Plus | BinaryOperator::Minus)
    }
    Expr::UnaryOp {
      op: UnaryOperator::Minus,
      ..
    } => true,
    _ => false,
  }
}

/// The canonical FullForm call of an operator node — `a - x y` (a
/// `BinaryOp`) is `Plus[a, Times[-1, x, y]]`, `-x` (a `UnaryOp`) is
/// `Times[-1, x]` — built by the shared [`decompose_expr`] decomposition.
/// Operator-node operands are converted too, and nested ones of a flat head
/// merge into it, so a `+`/`-` or `&&` chain becomes one call. Any other
/// expression is returned unchanged.
///
/// [`decompose_expr`]: crate::functions::expr_form::decompose_expr
pub(crate) fn canonical_operator_call(expr: &Expr) -> Expr {
  use crate::functions::expr_form::{ExprForm, decompose_expr};
  if !matches!(expr, Expr::BinaryOp { .. } | Expr::UnaryOp { .. }) {
    return expr.clone();
  }
  let ExprForm::Composite { head, children } = decompose_expr(expr) else {
    // A negated number literal, `-(2)`, is the number `-2`.
    if let Expr::UnaryOp { operand, .. } = expr {
      return crate::functions::expr_form::negated_term(operand);
    }
    return expr.clone();
  };
  // A unary minus merges into its product operand too: results built with
  // `neg1(product)` (Factor's `-((-1 + x) (1 + x))`, …) stand for the flat
  // evaluated `Times[-1, …]`. (A held, parenthesized `-(x y)` therefore
  // boxes as `-x y`; the parse tree no longer records the parentheses.)
  let flat = matches!(
    head.as_str(),
    "Plus" | "Times" | "And" | "Or" | "StringJoin" | "Alternatives"
  );
  let mut args = Vec::with_capacity(children.len());
  for child in children {
    if !matches!(child, Expr::BinaryOp { .. } | Expr::UnaryOp { .. }) {
      args.push(child);
      continue;
    }
    let converted = canonical_operator_call(&child);
    match &converted {
      Expr::FunctionCall { name, args: inner } if flat && *name == head => {
        args.extend(inner.iter().cloned());
      }
      _ => args.push(converted),
    }
  }
  Expr::FunctionCall {
    name: head,
    args: args.into(),
  }
}

/// `-x` for a real number literal `x` (Integer, BigInteger, Real or
/// Rational), `None` for anything else.
fn negate_real_number(e: &Expr) -> Option<Expr> {
  match e {
    Expr::Integer(n) => Some(match n.checked_neg() {
      Some(m) => Expr::Integer(m),
      None => Expr::BigInteger(-num_bigint::BigInt::from(*n)),
    }),
    Expr::Real(f) => Some(Expr::Real(-f)),
    Expr::BigInteger(n) => Some(Expr::BigInteger(-n.clone())),
    // An arbitrary-precision real keeps its precision: `-1.6`20` → `1.6`20`.
    Expr::BigFloat(digits, prec) => Some(Expr::BigFloat(
      match digits.strip_prefix('-') {
        Some(abs) => abs.to_string(),
        None => format!("-{digits}"),
      },
      *prec,
    )),
    Expr::FunctionCall { name, args }
      if name == "Rational" && args.len() == 2 =>
    {
      Some(Expr::FunctionCall {
        name: name.clone(),
        args: vec![negate_real_number(&args[0])?, args[1].clone()].into(),
      })
    }
    // A number already set as its display digits (`ToString` shows an
    // arbitrary-precision real as `-0.1455`, see `is_raw_number`).
    Expr::Raw(text) if is_raw_number(text) => {
      Some(Expr::Raw(match text.strip_prefix('-') {
        Some(abs) => abs.to_string(),
        None => format!("-{text}"),
      }))
    }
    _ => None,
  }
}

/// Whether raw display text is a plain decimal number such as `-0.1455`.
fn is_raw_number(text: &str) -> bool {
  let digits = text.strip_prefix('-').unwrap_or(text);
  digits.starts_with(|c: char| c.is_ascii_digit())
    && digits.chars().all(|c| c.is_ascii_digit() || c == '.')
}

/// The positive counterpart of a negative real number — `-2` → `2`,
/// `-2.5` → `2.5`, `-3/2` → `3/2` — or `None` for anything else.
fn positive_of_negative_number(e: &Expr) -> Option<Expr> {
  let negative = match e {
    Expr::Integer(n) => *n < 0,
    Expr::Real(f) => *f < 0.0,
    Expr::BigInteger(n) => n.sign() == Sign::Minus,
    Expr::BigFloat(digits, _) => digits.starts_with('-'),
    Expr::Raw(text) => text.starts_with('-') && is_raw_number(text),
    Expr::FunctionCall { name, args }
      if name == "Rational" && args.len() == 2 =>
    {
      positive_of_negative_number(&args[0]).is_some()
    }
    _ => false,
  };
  if negative {
    negate_real_number(e)
  } else {
    None
  }
}

/// The positive counterpart of an additive term that carries its sign in a
/// leading negative number — `-9`, `Times[-130, x^3]`, `Times[-1, x, y]` —
/// or `None` when the term is not negative. Both StandardForm and
/// TraditionalForm put such a sign on the `+`/`-` operator instead of on
/// the number, so `a + Times[-130, x^3]` is set as `a - 130 x³` and
/// `a + Times[-1, x, y]` as `a - x y`, never `a + -130 x³` or `a - 1 x y`.
fn negated_term(term: &Expr) -> Option<Expr> {
  // A complex number counts as negative when its real part is (or, for a
  // pure imaginary, its imaginary part): `a + (-2 + I) x` is set as
  // `a - (2 - I) x` and `a + Complex[0, -1] x` as `a - I x`.
  fn positive_coefficient(e: &Expr) -> Option<Expr> {
    if let Some(pos) = positive_of_negative_number(e) {
      return Some(pos);
    }
    // Woxi stores a complex number as its `re + im I` Plus/Times tree;
    // `complex_full_form_parts` is the shared recognizer for one.
    use crate::functions::expr_form::{ComplexParts, complex_full_form_parts};
    let negative = match complex_full_form_parts(e)? {
      ComplexParts::Exact { re, im } => {
        positive_of_negative_number(&re).is_some()
          || (matches!(re, Expr::Integer(0))
            && positive_of_negative_number(&im).is_some())
      }
      ComplexParts::Float { re, im } => re < 0.0 || (re == 0.0 && im < 0.0),
    };
    if !negative {
      return None;
    }
    crate::evaluator::evaluate_function_call_ast(
      "Times",
      &[Expr::Integer(-1), e.clone()],
    )
    .ok()
  }
  if let Some(pos) = positive_coefficient(term) {
    return Some(pos);
  }
  let mut factors = Vec::new();
  match term {
    // A held inner product stays one factor of the negated term: `a -
    // Times[2 Pi, x]/k` sets as `a - ((2 π) x)/k`.
    Expr::FunctionCall { name, args }
      if name == "Times" && args.iter().any(is_held_plain_product) =>
    {
      factors.extend(args.iter().cloned());
    }
    _ => tf_flatten_times(term, &mut factors),
  }
  if factors.len() < 2 {
    return None;
  }
  let pos_first = positive_coefficient(&factors[0])?;
  // A coefficient of 1 left behind is implicit: `Times[-1, x]` is `-x`.
  let rest = if matches!(pos_first, Expr::Integer(1)) {
    factors[1..].to_vec()
  } else {
    std::iter::once(pos_first)
      .chain(factors[1..].iter().cloned())
      .collect()
  };
  Some(match rest.len() {
    1 => rest.into_iter().next().unwrap(),
    _ => unevaluated("Times", &rest),
  })
}

/// Box of the operand a leading `-` applies to (`-x`, `-x^2`, the first
/// factor of `Times[-1, x, y]`): parenthesized when it is additive or
/// itself negative, so `Times[-1, -2, x]` reads `-(-2) x`.
fn box_signed_operand(expr: &Expr) -> Expr {
  let boxed = expr_to_box_form(expr);
  if needs_paren_in_product(expr)
    || positive_of_negative_number(&canonical_operator_call(expr)).is_some()
  {
    paren_box(boxed)
  } else {
    boxed
  }
}

/// Does this (canonical) Power base need parentheses? Sums, products and
/// negative numbers do: `(1+x)^2`, `(x y)^z`, `(-x)^y`, `(-2)^y`.
fn needs_paren_as_power_base(base: &Expr) -> bool {
  if let Expr::FunctionCall { name, args } = base
    && matches!(name.as_str(), "HoldForm" | "HoldCompleteForm" | "Defer")
    && args.len() == 1
  {
    return needs_paren_as_power_base(&args[0]);
  }
  needs_paren_in_product(base)
    || matches!(base, Expr::FunctionCall { name, args } if name == "Times" && args.len() >= 2)
    // A held product keeps its parsed operator form.
    || matches!(
      base,
      Expr::BinaryOp {
        op: BinaryOperator::Times | BinaryOperator::Divide,
        ..
      }
    )
    || matches!(base, Expr::Integer(n) if *n < 0)
    || matches!(base, Expr::Real(f) if *f < 0.0)
    || matches!(base, Expr::BigInteger(n) if n.sign() == Sign::Minus)
    // A held rational is a stacked fraction, bracketed like a quotient.
    || matches!(base, Expr::FunctionCall { name, args }
      if name == "Rational" && args.len() == 2)
}

/// Whether `expr` is a `Transpose` or `ConjugateTranspose` of one or two
/// arguments, which StandardForm sets through a superscript template.
fn is_postfix_marked_call(expr: &Expr) -> bool {
  matches!(expr, Expr::FunctionCall { name, args }
    if (1..=2).contains(&args.len())
      && matches!(name.as_str(), "Transpose" | "ConjugateTranspose"))
}

/// The box of the operand of a postfix superscript template (`mᵀ`, `m†`,
/// `z*`): bracketed unless it boxes as an atom, a square root or a call or
/// part (`f[a]ᵀ`, `a〚1〛ᵀ`, `{a, b}ᵀ`) — a sum, product, power, script or
/// another template is, `(a + b)ᵀ`, `(a²)ᵀ`, `(a₁)ᵀ`.
fn postfix_template_operand(operand: &Expr) -> Expr {
  let boxed = expr_to_box_form(&canonical_operator_call(operand));
  let bare = match &boxed {
    Expr::String(_) => true,
    Expr::FunctionCall { name, .. } if name == "SqrtBox" => true,
    Expr::FunctionCall { name, args } if name == "RowBox" => matches!(
      args.first(),
      Some(Expr::List(items))
        if matches!(items.get(1), Some(Expr::String(s)) if s == "[" || s == "\u{301A}")
          || matches!(items.first(), Some(Expr::String(s)) if s == "{")
    ),
    _ => false,
  };
  if bare { boxed } else { paren_box(boxed) }
}

/// `TemplateBox[{operand, …}, "Transpose", SyntaxForm -> SuperscriptBox]`:
/// the FrontEnd's postfix template for `Transpose`, `ConjugateTranspose`
/// (and, in TraditionalForm, `Conjugate`). A second argument (the
/// permutation) uses the `"Transpose2"` template.
pub(crate) fn postfix_template(name: &str, args: &[Expr]) -> Expr {
  let mut parts = vec![postfix_template_operand(&args[0])];
  parts.extend(args[1..].iter().map(expr_to_box_form));
  let tag = if args.len() == 2 {
    format!("{name}2")
  } else {
    name.to_string()
  };
  call(
    "TemplateBox",
    vec![
      Expr::List(parts.into()),
      str_expr(&tag),
      crate::helpers::rule_expr(
        Expr::Identifier("SyntaxForm".to_string()),
        Expr::Identifier("SuperscriptBox".to_string()),
      ),
    ],
  )
}

/// The infix symbol StandardForm sets between the arguments of a logical,
/// string or pattern operator head.
fn infix_operator_symbol(head: &str) -> Option<&'static str> {
  Some(match head {
    "And" => "&&",
    "Or" => "||",
    "StringJoin" => "<>",
    "Alternatives" => "|",
    "Dot" => ".",
    "Element" => "\u{2208}",
    "NotElement" => "\u{2209}",
    _ => return None,
  })
}

/// `Precedence` of the operator heads [`box_infix_operand`] has to compare.
fn box_operator_precedence(head: &str) -> Option<u16> {
  Some(match head {
    "Alternatives" => 160,
    "And" | "Or" => 215,
    "Not" => 230,
    "Element" | "NotElement" => 250,
    "Plus" => 310,
    "Times" => 400,
    "Dot" => 490,
    "StringJoin" => 600,
    _ => return None,
  })
}

/// The FrontEnd's template of a number domain, `TemplateBox[{}, "Reals"]`,
/// which is drawn as its double-struck letter ℝ.
fn number_domain_box(domain: &Expr) -> Option<Expr> {
  let Expr::Identifier(name) = domain else {
    return None;
  };
  crate::functions::graphics::number_domain_glyph(name)?;
  Some(call(
    "TemplateBox",
    vec![Expr::List(Vec::new().into()), str_expr(name)],
  ))
}

/// Box of an operand of the `parent` infix/prefix operator, parenthesized
/// when the operand is an operator expression binding no tighter than
/// `parent` — `(a || b) && c`, `!(a && b)` — but not `a && b` inside
/// `a && b | c`, nor the sum in `Not[x + y]` (`RowBox[{"!", RowBox[{x, "+",
/// y}]}]`).
fn box_infix_operand(operand: &Expr, parent: &str) -> Expr {
  let operand = canonical_operator_call(operand);
  // The domain of a membership is set as its letter: `x ∈ ℝ`.
  if matches!(parent, "Element" | "NotElement")
    && let Some(domain) = number_domain_box(&operand)
  {
    return domain;
  }
  let boxed = expr_to_box_form(&operand);
  let needs_paren = match (&operand, box_operator_precedence(parent)) {
    (Expr::FunctionCall { name, args }, Some(parent_prec))
      if args.len() >= 2 || name == "Not" =>
    {
      box_operator_precedence(name).is_some_and(|p| p <= parent_prec)
    }
    _ => false,
  };
  if needs_paren { paren_box(boxed) } else { boxed }
}

/// Box form of `expr`, parenthesized when the expression is additive so it
/// renders unambiguously as the base of a Power or a factor in a Times product.
/// Whether `expr` is a held product of plain factors — `Times[2, Pi]` kept
/// unevaluated inside another `Times`, as `HoldForm[Times[2 Pi, f, t]]`
/// builds it. Set as a factor of a product it is bracketed, `(2 π) f t`,
/// so the display reads back as the same tree, as Wolfram's does. A
/// negation (`Times[-1, x]`, the held `-x y`) or a quotient (`Times[a,
/// Power[b, -1]]`, a stacked fraction) sets unbracketed as it is.
fn is_held_plain_product(expr: &Expr) -> bool {
  // A held `2 Pi` written inside `Times[…]` is still an operator node.
  let canonical = canonical_operator_call(expr);
  let Expr::FunctionCall { name, args } = &canonical else {
    return false;
  };
  name == "Times"
    && args.len() >= 2
    && positive_of_negative_number(&args[0]).is_none()
    && !args.iter().any(|a| match a {
      Expr::FunctionCall { name, .. } if name == "Rational" => true,
      Expr::FunctionCall { name, args }
        if name == "Power" && args.len() == 2 =>
      {
        positive_of_negative_number(&args[1]).is_some()
      }
      _ => false,
    })
}

/// A factor of a product as it is set there: a sum, a negative term or a
/// held inner product (see [`is_held_plain_product`]) in parentheses.
fn box_product_factor(expr: &Expr) -> Expr {
  if is_held_plain_product(expr) {
    paren_box(expr_to_box_form(expr))
  } else {
    box_with_paren_if_needed(expr)
  }
}

fn box_with_paren_if_needed(expr: &Expr) -> Expr {
  let boxed = expr_to_box_form(expr);
  if needs_paren_in_product(expr) {
    paren_box(boxed)
  } else {
    boxed
  }
}

/// An argument of a graphics primitive or directive as its box holds it:
/// exact coordinates other than integers come with their machine values,
/// `NCache[{1/2, 1}, {0.5, 1}]`.
fn with_cached_numbers(arg: &Expr) -> Expr {
  fn approximate(e: &Expr, found: &mut bool) -> Expr {
    match e {
      Expr::List(items) => {
        Expr::List(items.iter().map(|i| approximate(i, found)).collect())
      }
      Expr::Integer(_) | Expr::BigInteger(_) | Expr::Real(_) => e.clone(),
      _ if crate::functions::predicate_ast::is_numeric_q(e)
        && !crate::syntax::contains_inexact(e) =>
      {
        match crate::functions::math_ast::try_eval_to_f64(e) {
          Some(v) => {
            *found = true;
            Expr::Real(v)
          }
          None => e.clone(),
        }
      }
      _ => e.clone(),
    }
  }
  let mut found = false;
  let approximation = approximate(arg, &mut found);
  if found {
    call("NCache", vec![arg.clone(), approximation])
  } else {
    arg.clone()
  }
}

/// Convert graphics primitives to their box equivalents, recursing into
/// Lists and inner Graphics/Graphics3D expressions. Leaves non-primitive
/// expressions (numbers, symbols, options, colors) untouched. Used only
/// when building a GraphicsBox/Graphics3DBox from a Graphics expression.
fn to_graphics_boxes(expr: &Expr) -> Expr {
  match expr {
    Expr::List(items) => {
      Expr::List(items.iter().map(to_graphics_boxes).collect())
    }
    Expr::FunctionCall { name, args } => {
      const PRIMITIVES: &[&str] = &[
        "Arrow",
        "Arrowheads",
        "BezierCurve",
        "Circle",
        "Cone",
        "Cuboid",
        "Cylinder",
        "Disk",
        "FilledCurve",
        "Line",
        "Parallelepiped",
        "Point",
        "Polygon",
        "Polyhedron",
        "Rectangle",
        "RegularPolygon",
        "Sphere",
        "Tetrahedron",
        "Text",
        "Tube",
      ];
      const DIRECTIVES: &[&str] = &[
        "CMYKColor",
        "Dashing",
        "GrayLevel",
        "Hue",
        "LABColor",
        "LCHColor",
        "LUVColor",
        "Opacity",
        "PointSize",
        "RGBColor",
        "Thickness",
        "XYZColor",
      ];
      if PRIMITIVES.contains(&name.as_str()) {
        return Expr::FunctionCall {
          name: format!("{name}Box"),
          args: args.iter().map(with_cached_numbers).collect(),
        };
      }
      if DIRECTIVES.contains(&name.as_str()) {
        return Expr::FunctionCall {
          name: name.clone(),
          args: args.iter().map(with_cached_numbers).collect(),
        };
      }
      Expr::FunctionCall {
        name: name.clone(),
        args: args.iter().map(to_graphics_boxes).collect(),
      }
    }
    _ => expr.clone(),
  }
}

/// Convert an expression to its FullForm box-tree representation.
/// Atoms become bare strings (negative integers `-n` become
/// `RowBox[{"-", n}]`); compound expressions render as
/// `RowBox[{"<Head>", "[", RowBox[{<arg1>, ",", <arg2>, …}], "]"}]`,
/// with operator BinaryOp/UnaryOp first rewritten to their canonical
/// FunctionCall head (Plus / Times / Power; Subtract → Plus[a, Times[-1,
/// b]]; Divide → Times[a, Power[b, -1]]; UnaryMinus → Times[-1, x]).
fn expr_to_full_box_form(expr: &Expr) -> Expr {
  // Atoms.
  match expr {
    Expr::Integer(n) => {
      if *n < 0 {
        let row = vec![
          str_expr("-"),
          // `unsigned_abs` avoids overflow when `n == i128::MIN`
          // (e.g. `-2^127`), where `-n` has no representable value.
          Expr::String(n.unsigned_abs().to_string()),
        ];
        return row_box(row);
      }
      return Expr::String(n.to_string());
    }
    Expr::BigInteger(n) => {
      let s = n.to_string();
      if let Some(rest) = s.strip_prefix('-') {
        let row = vec![str_expr("-"), str_expr(rest)];
        return row_box(row);
      }
      return Expr::String(s);
    }
    Expr::Real(f) => {
      let text = format!("{}`", crate::syntax::format_real(f.abs()));
      if *f < 0.0 {
        let row = vec![str_expr("-"), Expr::String(text)];
        return row_box(row);
      }
      return Expr::String(text);
    }
    Expr::BigFloat(digits, prec) => {
      let text = crate::syntax::format_bigfloat(digits, *prec);
      if let Some(without_minus) = text.strip_prefix('-') {
        let row = vec![str_expr("-"), str_expr(without_minus)];
        return row_box(row);
      }
      return Expr::String(text);
    }
    Expr::Identifier(s) | Expr::Constant(s) => {
      return Expr::String(s.clone());
    }
    Expr::String(s) => {
      // Strings render with explicit quotes inside FullForm.
      return Expr::String(format!("\"{s}\""));
    }
    _ => {}
  }
  // Reduce operator forms to canonical FunctionCall (head, args).
  let (head, args): (&str, Vec<Expr>) = match expr {
    Expr::FunctionCall { name, args } => (name.as_str(), args.to_vec()),
    Expr::BinaryOp {
      op: BinaryOperator::Plus,
      left,
      right,
    } => ("Plus", vec![*left.clone(), *right.clone()]),
    Expr::BinaryOp {
      op: BinaryOperator::Times,
      left,
      right,
    } => ("Times", vec![*left.clone(), *right.clone()]),
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      left,
      right,
    } => ("Power", vec![*left.clone(), *right.clone()]),
    Expr::BinaryOp {
      op: BinaryOperator::Divide,
      left,
      right,
    } => (
      "Times",
      vec![*left.clone(), pow(*right.clone(), Expr::Integer(-1))],
    ),
    Expr::BinaryOp {
      op: BinaryOperator::Minus,
      left,
      right,
    } => ("Plus", vec![*left.clone(), neg(*right.clone())]),
    Expr::UnaryOp {
      op: UnaryOperator::Minus,
      operand,
    } => ("Times", vec![Expr::Integer(-1), *operand.clone()]),
    _ => return Expr::String(expr_to_string(expr)),
  };
  let mut parts: Vec<Expr> = vec![str_expr(head), str_expr("[")];
  if args.len() == 1 {
    parts.push(expr_to_full_box_form(&args[0]));
  } else if args.len() >= 2 {
    let mut inner = Vec::with_capacity(args.len() * 2 - 1);
    for (i, arg) in args.iter().enumerate() {
      if i > 0 {
        inner.push(str_expr(","));
      }
      inner.push(expr_to_full_box_form(arg));
    }
    parts.push(row_box(inner));
  }
  parts.push(str_expr("]"));
  row_box(parts)
}

/// The user-defined `Format` rule that applies to `expr`, instantiated: the
/// first `Format[pat, form] := body` (or form-less `Format[pat] := body`)
/// under `expr`'s head whose pattern matches, with the bindings substituted
/// into `body` and the result evaluated. `None` when no rule matches.
///
/// `expr` itself is only matched, never evaluated — a format rule describes
/// how a held expression is displayed, so `HoldForm[Int[…]]` must reach its
/// `Format[Int[e_, x_], TraditionalForm]` rule without `Int` being called.
pub fn lookup_format_rule(
  expr: &Expr,
  target_form: Option<&str>,
) -> Option<Result<Expr, InterpreterError>> {
  let Expr::FunctionCall { name: head, .. } = expr else {
    return None;
  };
  let rules = crate::evaluator::assignment::FORMAT_VALUES
    .with(|m| m.borrow().get(head).cloned())?;
  // Two-phase lookup: when a target form is given, prefer rules tagged with
  // that form, then fall back to 1-arg rules (empty form name). Without a
  // target form, only consider 1-arg rules.
  let phases: Vec<&str> = match target_form {
    Some(t) => vec![t, ""],
    None => vec![""],
  };
  for phase in phases {
    for (rule_form, lhs, rhs, _) in &rules {
      if rule_form != phase {
        continue;
      }
      if let Some(bindings) =
        crate::evaluator::pattern_matching::match_pattern(expr, lhs)
      {
        let substituted = bindings.iter().fold(rhs.clone(), |acc, (k, v)| {
          crate::syntax::substitute_variable(&acc, k, v)
        });
        // `Format[pattern] := body /; test`
        if let Expr::FunctionCall { name, args } = &substituted
          && name == "Condition"
          && args.len() == 2
        {
          match crate::evaluator::evaluate_expr_to_expr(&args[1]) {
            Ok(Expr::Identifier(ref holds)) if holds == "True" => {
              return Some(crate::evaluator::evaluate_expr_to_expr(&args[0]));
            }
            Ok(_) => continue,
            Err(e) => return Some(Err(e)),
          }
        }
        return Some(crate::evaluator::evaluate_expr_to_expr(&substituted));
      }
    }
  }
  None
}

/// Whether any `Format` rule has been defined at all — a cheap gate for the
/// renderers, which otherwise walk every expression looking for one.
pub fn has_format_rules() -> bool {
  crate::evaluator::assignment::FORMAT_VALUES
    .with(|m| m.try_borrow().is_ok_and(|m| !m.is_empty()))
}

/// Convert an expression to its box form representation for TraditionalForm/StandardForm.
/// Walk `expr` bottom-up and apply any user-defined `Format[head[…]]`
/// rules so subexpressions surface in their formatted shape. Used by
/// `MakeBoxes[OutputForm[expr], …]` so the printed text matches what
/// the OutputForm renderer would show after Format substitution.
/// `expr` with each part shown in `target_form` by a user `Format[…]`
/// definition replaced by what that definition makes of it. Unlike
/// [`apply_format_recursively`], an expression is formatted before its
/// parts, as the FrontEnd does: a rule sees the parts as they are, and what
/// it makes of them is formatted in turn.
pub fn apply_format_top_down(expr: &Expr, target_form: &str) -> Expr {
  format_top_down(expr, target_form, 0)
}

fn format_top_down(expr: &Expr, target_form: &str, depth: usize) -> Expr {
  // A rule whose result keeps matching it (`Format[f[x_]] := f[x + 1]`)
  // would never finish.
  const MAX_DEPTH: usize = 256;
  if depth > MAX_DEPTH {
    return expr.clone();
  }
  if let Some(Ok(formatted)) = lookup_format_rule(expr, Some(target_form))
    && !crate::evaluator::pattern_matching::expr_equal(&formatted, expr)
  {
    return format_top_down(&formatted, target_form, depth + 1);
  }
  let part = |e: &Expr| format_top_down(e, target_form, depth + 1);
  match expr {
    Expr::FunctionCall { name, args } => Expr::FunctionCall {
      name: name.clone(),
      args: args.iter().map(part).collect(),
    },
    Expr::List(items) => Expr::List(items.iter().map(part).collect()),
    Expr::BinaryOp { op, left, right } => binop(*op, part(left), part(right)),
    Expr::UnaryOp { op, operand } => Expr::UnaryOp {
      op: *op,
      operand: Box::new(part(operand)),
    },
    Expr::CurriedCall { func, args } => Expr::CurriedCall {
      func: Box::new(part(func)),
      args: args.iter().map(part).collect(),
    },
    Expr::Rule {
      pattern,
      replacement,
    } => Expr::Rule {
      pattern: Box::new(part(pattern)),
      replacement: Box::new(part(replacement)),
    },
    Expr::RuleDelayed {
      pattern,
      replacement,
    } => Expr::RuleDelayed {
      pattern: Box::new(part(pattern)),
      replacement: Box::new(part(replacement)),
    },
    _ => expr.clone(),
  }
}

pub fn apply_format_recursively(expr: &Expr, target_form: &str) -> Expr {
  let recursed = match expr {
    Expr::FunctionCall { name, args } => Expr::FunctionCall {
      name: name.clone(),
      args: args
        .iter()
        .map(|a| apply_format_recursively(a, target_form))
        .collect(),
    },
    Expr::List(items) => Expr::List(
      items
        .iter()
        .map(|i| apply_format_recursively(i, target_form))
        .collect(),
    ),
    // A held expression keeps its infix operators as tree nodes; their
    // operands are subexpressions like any other (`HoldForm[a + Int[…]]`).
    Expr::BinaryOp { op, left, right } => binop(
      *op,
      apply_format_recursively(left, target_form),
      apply_format_recursively(right, target_form),
    ),
    Expr::UnaryOp { op, operand } => Expr::UnaryOp {
      op: *op,
      operand: Box::new(apply_format_recursively(operand, target_form)),
    },
    Expr::CurriedCall { func, args } => Expr::CurriedCall {
      func: Box::new(apply_format_recursively(func, target_form)),
      args: args
        .iter()
        .map(|a| apply_format_recursively(a, target_form))
        .collect(),
    },
    _ => expr.clone(),
  };
  if let Some(Ok(formatted)) = lookup_format_rule(&recursed, Some(target_form))
  {
    return formatted;
  }
  recursed
}

thread_local! {
  /// The `MakeBoxes` call `user_boxes` is evaluating.
  static ASKED_FOR_USER_BOXES: std::cell::RefCell<Option<[Expr; 2]>> =
    const { std::cell::RefCell::new(None) };
}

/// Whether `MakeBoxes[args…]` is the call `user_boxes` made, which wants no
/// built-in boxes.
fn was_asked_for_user_boxes(args: &[Expr]) -> bool {
  ASKED_FOR_USER_BOXES.with(|asked| {
    let mut asked = asked.borrow_mut();
    let is_asked = asked.as_ref().is_some_and(|asked| {
      args.len() == 2
        && asked
          .iter()
          .zip(args)
          .all(|(a, b)| crate::evaluator::pattern_matching::expr_equal(a, b))
    });
    if is_asked {
      *asked = None;
    }
    is_asked
  })
}

/// What a user's `Format[…]` definition makes of `expr` in `form`.
fn user_format(expr: &Expr, form: &str) -> Option<Expr> {
  use crate::evaluator::pattern_matching::expr_equal;
  let Expr::FunctionCall { name: head, .. } = expr else {
    return None;
  };
  if !crate::evaluator::assignment::FORMAT_VALUES
    .with(|m| m.borrow().contains_key(head))
  {
    return None;
  }
  let format_call = call("Format", vec![expr.clone(), id_expr(form)]);
  let formatted = crate::evaluator::evaluate_expr_to_expr(&format_call).ok()?;
  // Without a matching rule, `Format[expr, form]` or `expr` comes back.
  let unchanged = expr_equal(&formatted, expr)
    || matches!(&formatted, Expr::FunctionCall { name, args }
      if name == "Format"
        && matches!(args.len(), 1 | 2)
        && expr_equal(&args[0], expr));
  (!unchanged).then_some(formatted)
}

/// The boxes a user's `MakeBoxes[…]` definition gives for `expr`.
fn user_boxes(expr: &Expr, form: &str) -> Option<Expr> {
  if !crate::FUNC_DEFS.with(|m| m.borrow().contains_key("MakeBoxes")) {
    return None;
  }
  let args = [expr.clone(), id_expr(form)];
  let call = call("MakeBoxes", args.to_vec());
  let outer = ASKED_FOR_USER_BOXES.replace(Some(args));
  let boxes = crate::evaluator::evaluate_expr_to_expr(&call);
  let none_given = ASKED_FOR_USER_BOXES.replace(outer).is_none();
  boxes.ok().filter(|_| !none_given)
}

/// The StandardForm boxes of `expr`, with any user-defined `Format[…]` or
/// `MakeBoxes[…]` for it and its parts. `Format` takes precedence, as in
/// wolframscript.
pub fn expr_to_box_form(expr: &Expr) -> Expr {
  if let Some(formatted) = user_format(expr, "StandardForm") {
    return expr_to_box_form(&formatted);
  }
  user_boxes(expr, "StandardForm").unwrap_or_else(|| default_box_form(expr))
}

/// Box form of a `ScientificForm`/`EngineeringForm`/`NumberForm` call, matching
/// wolframscript's
/// `TagBox[InterpretationBox[StyleBox[<inner>, ShowStringCharacters -> False],
/// <value>, AutoDelete -> True], <Head>]`. Returns `None` for heads/arguments
/// these forms leave symbolic, so the caller renders the literal function call.
fn number_display_form_box(name: &str, args: &[Expr]) -> Option<Expr> {
  use crate::functions::string_ast;
  // Decompose a single numeric value into its (mantissa, exponent) parts for
  // the requested form. Shared by the scalar and list (threaded) paths.
  let parts_for = |val: &Expr| -> Option<(String, Option<i64>)> {
    Some(match name {
      "ScientificForm" | "EngineeringForm"
        if args.len() == 1 || args.len() == 2 =>
      {
        string_ast::exponent_form_parts(name, val, args.get(1))?
      }
      "NumberForm" if args.len() == 1 => string_ast::number_form_parts(val, 6)?,
      "NumberForm" if args.len() == 2 => match &args[1] {
        Expr::Integer(n) => string_ast::number_form_parts(val, *n as i64)?,
        Expr::List(spec) if spec.len() == 2 => match (&spec[0], &spec[1]) {
          (n, Expr::Integer(f)) => string_ast::number_form_fixed_parts(
            val,
            string_ast::number_form_digit_budget(n)?,
            *f as i64,
          )?,
          _ => return None,
        },
        _ => return None,
      },
      _ => return None,
    })
  };
  // The numbers are formatted by the usable part of a specification, which
  // stays as written in the tag.
  if name == "NumberForm"
    && let [value, _] = args
    && let Some(valid) = string_ast::with_valid_digit_spec(name, args)
  {
    let body = match value {
      Expr::String(_) => expr_to_box_form(value),
      _ => number_display_form_box(name, &valid)
        .or_else(|| symbolic_number_display_box(name, &valid))
        .map(strip_number_display_tag)?,
    };
    return Some(call(
      "TagBox",
      vec![body, number_display_tag(name, &args[1..])],
    ));
  }
  // These forms are Listable in wolframscript: a list argument is rendered as a
  // braced, comma-separated row of per-element display boxes, all wrapped in a
  // single `TagBox[..., Head]`.
  let first = args.first()?;
  // `PaddedForm[x, …]` of a number is its padded text, `"  3.50"`.
  if name == "PaddedForm"
    && matches!(first, Expr::Real(_) | Expr::Integer(_))
    && let Some(text) = string_ast::number_form_family_to_string(name, args)
    && !text.contains('\n')
    && !text.starts_with(name)
  {
    return Some(wrap_number_display_box(
      Expr::String(format!("\"{text}\"")),
      first,
      name,
      &args[1..],
    ));
  }
  if let Expr::List(items) = first {
    // Each element is set the way the form sets that number on its own,
    // display options (`ExponentFunction`, `NumberPadding`, …) included.
    let elem_box = |v: &Expr| -> Option<Expr> {
      if let Some((mantissa, exp)) = parts_for(v) {
        return Some(number_display_inner_box(
          scientific_value_box(&mantissa, exp),
          v,
        ));
      }
      let mut probe = vec![v.clone()];
      probe.extend(args[1..].iter().cloned());
      if let Some(boxed) = option_number_form_box(name, &probe) {
        return Some(strip_number_display_tag(boxed));
      }
      // An entry that is no plain number (a complex number, a symbol, a
      // sum, …) has its numbers set in the form, as on its own; a string
      // is shown as it is.
      if let Expr::String(_) = v
        && parts_for(&Expr::Real(1.5)).is_some()
      {
        return Some(expr_to_box_form(v));
      }
      symbolic_number_display_box(name, &probe).map(strip_number_display_tag)
    };
    let inner_boxes = number_display_list_boxes(items, &elem_box)?;
    return Some(wrap_list_number_display_box(inner_boxes, name, &args[1..]));
  }
  // An exact rational is left as it is by the number-display forms
  // (`NumberForm[14/3, {3, 2}]` shows `14/3`), so it typesets as the
  // fraction.
  if matches!(name, "NumberForm" | "ScientificForm" | "EngineeringForm")
    && args.len() <= 2
    && matches!(first, Expr::FunctionCall { name: n, args: r } if n == "Rational" && r.len() == 2)
  {
    // Its numerator and denominator are each set in the form:
    // `FractionBox[InterpretationBox[…"14"…], InterpretationBox[…"3"…]]`.
    let Expr::FunctionCall { args: nd, .. } = first else {
      unreachable!("matched as a Rational above")
    };
    let part = |v: &Expr| -> Option<Expr> {
      let (mantissa, exp) = parts_for(v)?;
      Some(number_display_inner_box(
        scientific_value_box(&mantissa, exp),
        v,
      ))
    };
    // A negative one keeps its sign outside the fraction.
    let (negative, numerator) = match &nd[0] {
      Expr::Integer(n) if *n < 0 => (true, Expr::Integer(-n)),
      other => (false, other.clone()),
    };
    if let (Some(n), Some(d)) = (part(&numerator), part(&nd[1])) {
      let fraction = call("FractionBox", vec![n, d]);
      let body = if negative {
        row_box(vec![str_expr("-"), fraction])
      } else {
        fraction
      };
      return Some(call(
        "TagBox",
        vec![body, number_display_tag(name, &args[1..])],
      ));
    }
    return Some(wrap_number_display_box(
      expr_to_box_form(first),
      first,
      name,
      &args[1..],
    ));
  }
  let Some((mantissa, exp)) = parts_for(first) else {
    return option_number_form_box(name, args);
  };
  Some(wrap_number_display_box(
    scientific_value_box(&mantissa, exp),
    first,
    name,
    &args[1..],
  ))
}

/// StandardForm boxes of a number-display form around an expression that is
/// no number itself: the expression boxed as usual, each number in it set in
/// the form — `NumberForm[x + 2.5, 3]` is
/// `TagBox[RowBox[{InterpretationBox[…"2.5"…], "+", "x"}], NumberForm[#1, 3] &]`.
/// `None` for a number, a nested number-display form, or an invalid spec.
fn symbolic_number_display_box(name: &str, args: &[Expr]) -> Option<Expr> {
  if !matches!(name, "NumberForm" | "ScientificForm" | "EngineeringForm")
    || args.is_empty()
    || args.len() > 2
    || is_number_expr(&args[0])
    || is_number_display_call(&args[0])
    || matches!(args[0], Expr::List(_) | Expr::String(_))
  {
    return None;
  }
  // The display box the form gives one number on its own.
  let number_box = |v: &Expr| -> Option<Expr> {
    let mut probe = vec![v.clone()];
    probe.extend(args[1..].iter().cloned());
    match &number_display_form_box(name, &probe)? {
      Expr::FunctionCall {
        name: tag,
        args: inner,
      } if tag == "TagBox" && !inner.is_empty() => Some(inner[0].clone()),
      other => Some(other.clone()),
    }
  };
  // The spec must format a number at all.
  number_box(&Expr::Real(1.5))?;
  fn mark(e: &Expr, number_box: &dyn Fn(&Expr) -> Option<Expr>) -> Expr {
    match e {
      Expr::Integer(_) | Expr::Real(_) => {
        number_box(e).map_or_else(|| e.clone(), |b| call1("RawBoxes", b))
      }
      Expr::FunctionCall { name, args }
        if name == "Rational" && args.len() == 2 =>
      {
        number_box(e).map_or_else(|| e.clone(), |b| call1("RawBoxes", b))
      }
      // The `-1` of `Times[-1, x]` is the minus sign of `-x`, not a
      // number shown in the form: `NumberForm[a - b, …]` with `b` a number
      // still reads `a - b`.
      Expr::FunctionCall { name, args }
        if name == "Times"
          && args.len() >= 2
          && matches!(args[0], Expr::Integer(-1)) =>
      {
        call(
          name,
          std::iter::once(Expr::Integer(-1))
            .chain(args[1..].iter().map(|a| mark(a, number_box)))
            .collect::<Vec<_>>(),
        )
      }
      // A negative number added in a sum is subtracted: `x - 2.5`, its
      // magnitude set in the form.
      Expr::FunctionCall { name, args } if name == "Plus" => call(
        name,
        args
          .iter()
          .enumerate()
          .map(|(i, a)| match a {
            Expr::Integer(n) if i > 0 && *n < 0 => {
              times_minus_one(mark(&Expr::Integer(-n), number_box))
            }
            Expr::Real(r) if i > 0 && *r < 0.0 => {
              times_minus_one(mark(&Expr::Real(-r), number_box))
            }
            // So is a term with a negative coefficient: `x - 2.5 y` (and
            // the imaginary part of `-0.1 - 1.41 I`) reads `- 2.5 y`, its
            // coefficient's magnitude set in the form.
            Expr::FunctionCall {
              name: t,
              args: factors,
            } if i > 0
              && t == "Times"
              && factors.len() >= 2
              && negated_number(&factors[0]).is_some() =>
            {
              let magnitude = negated_number(&factors[0]).unwrap();
              call(
                "Times",
                [Expr::Integer(-1), mark(&magnitude, number_box)]
                  .into_iter()
                  .chain(factors[1..].iter().map(|f| mark(f, number_box)))
                  .collect::<Vec<_>>(),
              )
            }
            _ => mark(a, number_box),
          })
          .collect::<Vec<_>>(),
      ),
      Expr::FunctionCall { name, args } => call(
        name,
        args.iter().map(|a| mark(a, number_box)).collect::<Vec<_>>(),
      ),
      Expr::List(items) => Expr::List(
        items
          .iter()
          .map(|a| mark(a, number_box))
          .collect::<Vec<_>>()
          .into(),
      ),
      other => other.clone(),
    }
  }
  fn times_minus_one(e: Expr) -> Expr {
    call("Times", vec![Expr::Integer(-1), e])
  }
  // The magnitude of a negative machine or integer coefficient other than
  // the `-1` that is only a minus sign.
  fn negated_number(e: &Expr) -> Option<Expr> {
    match e {
      Expr::Integer(n) if *n < -1 => Some(Expr::Integer(-n)),
      Expr::Real(r) if *r < 0.0 => Some(Expr::Real(-r)),
      _ => None,
    }
  }
  let mut canonical = canonical_operator_call(&args[0]);
  // A machine imaginary number shows its real part too:
  // `NumberForm[0.5 I, {4, 3}]` is `0.000 + 0.500 I`.
  if let Expr::FunctionCall {
    name,
    args: factors,
  } = &canonical
    && name == "Times"
    && let [Expr::Real(_), Expr::Identifier(unit)] = &factors[..]
    && unit == "I"
  {
    canonical = call("Plus", vec![Expr::Real(0.0), canonical.clone()]);
  }
  Some(call(
    "TagBox",
    vec![
      expr_to_box_form(&mark(&canonical, &number_box)),
      number_display_tag(name, &args[1..]),
    ],
  ))
}

/// The display boxes of a number-display form without the outer
/// `TagBox[…, head]`, so they can sit inside a larger row or grid.
fn strip_number_display_tag(boxed: Expr) -> Expr {
  match boxed {
    Expr::FunctionCall { ref name, ref args }
      if name == "TagBox" && !args.is_empty() =>
    {
      args[0].clone()
    }
    other => other,
  }
}

/// Per-element display boxes of a (possibly nested) list argument: a nested
/// list becomes its own braced, comma-separated row, so a matrix threads
/// through the number form like a flat list does.
fn number_display_list_boxes(
  items: &[Expr],
  elem_box: &dyn Fn(&Expr) -> Option<Expr>,
) -> Option<Vec<Expr>> {
  items
    .iter()
    .map(|v| {
      if let Expr::List(sub) = v {
        return Some(braced_row_box(number_display_list_boxes(sub, elem_box)?));
      }
      elem_box(v)
    })
    .collect()
}

/// `NumberForm[x, spec, opts…]` with display options (`NumberPadding`,
/// `DigitBlock`, `ExponentFunction`, …) for a numeric `x` (machine or
/// arbitrary-precision, as `N[1, 4]` gives): the option-aware
/// text rendering of `ToString` is boxed as a single string, so the number
/// typesets as its formatted digits instead of as a literal function call.
fn option_number_form_box(name: &str, args: &[Expr]) -> Option<Expr> {
  if name != "NumberForm"
    || args.len() < 3
    || !args[2..].iter().all(|a| {
      matches!(a, Expr::Rule { .. } | Expr::RuleDelayed { .. })
        || matches!(a, Expr::FunctionCall { name, .. } if name == "Rule" || name == "RuleDelayed")
    })
    || !matches!(args[0], Expr::Real(_) | Expr::Integer(_) | Expr::BigFloat(..))
  {
    return None;
  }
  let call_expr = call(name, args.to_vec());
  match crate::functions::string_ast::to_string_ast(&[call_expr]) {
    Ok(Expr::String(ref text)) if !text.starts_with("NumberForm") => {
      Some(wrap_number_display_box(
        Expr::String(format!("\"{text}\"")),
        &args[0],
        name,
        &args[1..],
      ))
    }
    _ => None,
  }
}

/// Inner box for a decomposed number-display form: the quoted string
/// `"\"mantissa\""` when there is no `× 10^e` factor, otherwise
/// `RowBox[{"\"mantissa\"", "×", SuperscriptBox["10", "\"exp\""]}]` — the
/// digits are strings, drawn without their quotes under the
/// `ShowStringCharacters -> False` the box is wrapped in.
fn scientific_value_box(mantissa: &str, exp: Option<i64>) -> Expr {
  let quoted = |s: &str| Expr::String(format!("\"{s}\""));
  match exp {
    None => quoted(mantissa),
    Some(e) => row_box(vec![
      quoted(mantissa),
      str_expr("\u{00d7}"),
      call(
        "SuperscriptBox",
        vec![str_expr("10"), quoted(&e.to_string())],
      ),
    ]),
  }
}

/// Per-value display box (no `TagBox` head wrapper):
/// `InterpretationBox[StyleBox[inner, ShowStringCharacters -> False], value,
/// AutoDelete -> True]` (`Editable -> False` for an integer value). The
/// interpretation/style layers are rendering pass-throughs for the SVG
/// layout engine; they preserve the link to the original numeric `value`.
fn number_display_inner_box(inner: Expr, value: &Expr) -> Expr {
  let rule = |k: &str, v: &str| rule_expr(id_expr(k), id_expr(v));
  let style = call(
    "StyleBox",
    vec![inner, rule("ShowStringCharacters", "False")],
  );
  let edit = if matches!(value, Expr::Integer(_) | Expr::BigInteger(_)) {
    rule("Editable", "False")
  } else {
    rule("AutoDelete", "True")
  };
  call("InterpretationBox", vec![style, value.clone(), edit])
}

/// The tag of a number-display form's `TagBox`: the bare head without
/// further arguments, else the function re-applying them,
/// `NumberForm[#1, {5, 3}] &`.
fn number_display_tag(head: &str, rest: &[Expr]) -> Expr {
  if rest.is_empty() {
    return id_expr(head);
  }
  let mut fargs = vec![Expr::Slot(1)];
  fargs.extend(rest.iter().cloned());
  Expr::Function {
    body: Box::new(call(head, fargs)),
  }
}

/// Wrap a scalar inner display box with wolframscript's
/// `TagBox[InterpretationBox[StyleBox[inner, ShowStringCharacters -> False],
/// value, AutoDelete -> True], tag]` (see `number_display_tag`), preserving
/// the form for `MakeBoxes`.
fn wrap_number_display_box(
  inner: Expr,
  value: &Expr,
  head: &str,
  rest: &[Expr],
) -> Expr {
  call(
    "TagBox",
    vec![
      number_display_inner_box(inner, value),
      number_display_tag(head, rest),
    ],
  )
}

/// Wrap the per-element display boxes of a list argument with wolframscript's
/// `TagBox[RowBox[{"{", RowBox[{elem, ",", elem, ...}], "}"}], tag]`.
fn wrap_list_number_display_box(
  elems: Vec<Expr>,
  head: &str,
  rest: &[Expr],
) -> Expr {
  call(
    "TagBox",
    vec![braced_row_box(elems), number_display_tag(head, rest)],
  )
}

/// `RowBox[{"{", RowBox[{e1, ",", e2, …}], "}"}]`.
fn braced_row_box(elems: Vec<Expr>) -> Expr {
  let mut row = Vec::with_capacity(elems.len().saturating_mul(2));
  for (i, elem) in elems.into_iter().enumerate() {
    if i > 0 {
      row.push(str_expr(","));
    }
    row.push(elem);
  }
  // A single element needs no row of its own.
  let inner = if row.len() == 1 {
    row.remove(0)
  } else {
    row_box(row)
  };
  row_box(vec![str_expr("{"), inner, str_expr("}")])
}

/// StandardForm boxes for a derivative — `f′[x]`, `f′′[x]`, `f⁽⁴⁾[x]`,
/// `f⁽¹’⁰⁾[x, y]` — or `None` when `expr` is not one, or its orders are not
/// literal counts (`Derivative[n][f]` has no prime marks to set).
///
/// A single-order derivative arrives flattened (`f''[x]` is held as
/// `Derivative[2, f, x]`); a multivariate one keeps the curried shape
/// `Derivative[1, 0][f][x, y]`.
fn derivative_boxes(expr: &Expr) -> Option<Expr> {
  let (orders, func, applied): (&[Expr], &Expr, &[Expr]) = match expr {
    Expr::FunctionCall { name, args }
      if name == "Derivative" && args.len() >= 2 =>
    {
      (&args[..1], &args[1], &args[2..])
    }
    Expr::CurriedCall { func, args } => match func.as_ref() {
      Expr::FunctionCall { name, args: orders } if name == "Derivative" => {
        if args.len() != 1 {
          return None;
        }
        (&orders[..], &args[0], &[])
      }
      // The same derivative applied to its arguments: the head is the
      // curried `Derivative[n₁, …][f]` above.
      Expr::CurriedCall {
        func: inner,
        args: fargs,
      } if fargs.len() == 1 => match inner.as_ref() {
        Expr::FunctionCall { name, args: orders } if name == "Derivative" => {
          (&orders[..], &fargs[0], &args[..])
        }
        _ => return None,
      },
      _ => return None,
    },
    _ => return None,
  };

  let counts: Option<Vec<i128>> = orders
    .iter()
    .map(|o| match o {
      Expr::Integer(n) if *n >= 0 => Some(*n),
      _ => None,
    })
    .collect();
  let counts = counts?;
  let script = if let [n @ 1..=3] = counts.as_slice() {
    Expr::String("\u{2032}".repeat(*n as usize))
  } else {
    let mut parts = vec![str_expr("(")];
    for (i, n) in counts.iter().enumerate() {
      if i > 0 {
        parts.push(str_expr(","));
      }
      parts.push(Expr::String(n.to_string()));
    }
    parts.push(str_expr(")"));
    row_box(parts)
  };
  let primed = call("SuperscriptBox", vec![expr_to_box_form(func), script]);
  if applied.is_empty() {
    return Some(primed);
  }
  let mut parts = vec![primed, str_expr("[")];
  if applied.len() == 1 {
    parts.push(expr_to_box_form(&applied[0]));
  } else {
    let mut inner = Vec::new();
    for (i, arg) in applied.iter().enumerate() {
      if i > 0 {
        inner.push(str_expr(","));
      }
      inner.push(expr_to_box_form(arg));
    }
    parts.push(row_box(inner));
  }
  parts.push(str_expr("]"));
  Some(row_box(parts))
}

/// The box a notebook shows for an exact `Root[f, k]` object: a light
/// rounded frame around its value to three significant digits followed by
/// an ellipsis (`-0.424…`, or `0.341… - 1.16… ⅈ` for a complex root),
/// interpreting as the `Root` itself. `None` for a `Root` that has no
/// numeric value.
fn root_approximation_box(name: &str, args: &[Expr]) -> Option<Expr> {
  if name != "Root"
    || !(args.len() == 2 || args.len() == 3)
    || !matches!(&args[0], Expr::Function { .. })
    || !matches!(&args[1], Expr::Integer(k) if *k >= 1)
  {
    return None;
  }
  let root = Expr::FunctionCall {
    name: name.to_string(),
    args: args.to_vec().into(),
  };
  // Typesetting shows the value; it must not repeat the messages the
  // evaluation of the `Root` already printed.
  let part = |f: &str| -> Option<f64> {
    let snapshot = crate::snapshot_warnings();
    crate::push_quiet();
    let value = crate::evaluator::evaluate_expr_to_expr(&call1(
      f,
      call1("N", root.clone()),
    ));
    crate::pop_quiet();
    crate::restore_warnings(snapshot);
    let value = value.ok()?;
    match value {
      Expr::Real(r) if r.is_finite() => Some(r),
      Expr::Integer(n) => Some(n as f64),
      _ => None,
    }
  };
  let (re, im) = (part("Re")?, part("Im")?);
  let approx = |x: f64| format!("{}\u{2026}", three_significant_digits(x));
  let text = if im == 0.0 {
    approx(re)
  } else {
    let imaginary = format!("{} \u{2148}", approx(im.abs()));
    match (re == 0.0, im < 0.0) {
      (true, true) => format!("-{imaginary}"),
      (true, false) => imaginary,
      (false, true) => format!("{} - {imaginary}", approx(re)),
      (false, false) => format!("{} + {imaginary}", approx(re)),
    }
  };
  Some(Expr::FunctionCall {
    name: "InterpretationBox".to_string(),
    args: vec![
      Expr::FunctionCall {
        name: "FrameBox".to_string(),
        args: vec![
          Expr::String(text),
          Expr::Rule {
            pattern: Box::new(Expr::Identifier("FrameStyle".to_string())),
            replacement: Box::new(call1("GrayLevel", Expr::Real(0.75))),
          },
          Expr::Rule {
            pattern: Box::new(Expr::Identifier("RoundingRadius".to_string())),
            replacement: Box::new(Expr::Integer(3)),
          },
        ]
        .into(),
      },
      root,
    ]
    .into(),
  })
}

/// `x` rounded to three significant digits, written with the trailing
/// zeros that keep that many (`-1.35`, `0.424`, `2.00`, `12.3`).
fn three_significant_digits(x: f64) -> String {
  if x == 0.0 {
    return "0.".to_string();
  }
  let magnitude = x.abs().log10().floor() as i32;
  let decimals = 2 - magnitude;
  if decimals > 0 {
    let s = format!("{:.*}", decimals as usize, x);
    // Rounding may carry into a new leading digit (`9.996` -> `10.00`).
    let rounded: f64 = s.parse().unwrap_or(x);
    if rounded.abs() >= 10f64.powi(magnitude + 1) && decimals > 1 {
      return format!("{:.*}", decimals as usize - 1, x);
    }
    s
  } else {
    let scale = 10f64.powi(-decimals);
    format!("{}.", (x / scale).round() * scale)
  }
}

/// The box of `Spacer[w]` (`TemplateBox[{w}, "Spacer1"]`) or of
/// `Spacer[{w, h}]` (`TemplateBox[{w, h}, "Spacer2"]`), the templates the
/// FrontEnd draws as blank room of that many printer's points. `None` for a
/// size that is not numeric.
fn spacer_template_box(args: &[Expr]) -> Option<Expr> {
  let is_size = |e: &Expr| {
    matches!(e, Expr::Integer(_) | Expr::Real(_) | Expr::BigInteger(_))
  };
  let (sizes, template) = match args {
    [Expr::List(wh)] if wh.len() == 2 && wh.iter().all(is_size) => {
      (wh.to_vec(), "Spacer2")
    }
    [w] if is_size(w) => (vec![w.clone()], "Spacer1"),
    _ => return None,
  };
  Some(call(
    "TemplateBox",
    vec![Expr::List(sizes.into()), str_expr(template)],
  ))
}

/// The `FrameBox` of `Framed[…]` around the boxes `body`, keeping the
/// `Framed` options and marking them to survive being read back in.
fn framed_box(body: Expr, options: &[Expr]) -> Expr {
  let mut items = vec![body];
  items.extend(options.iter().cloned());
  if !options.iter().any(is_strip_on_input_rule) {
    items.push(rule_expr(id_expr("StripOnInput"), bool_expr(false)));
  }
  call("FrameBox", items)
}

/// The `PaneBox` of `Pane[…]` around the boxes `body`: a positional size
/// (`Pane[x, w]`, `Pane[x, {w, h}]`) becomes its `ImageSize` option, ahead of
/// any other options, as `ToBoxes[Pane[x, {400, 275}]]` writes it
/// (`PaneBox["x", ImageSize -> {400, 275}]`).
fn pane_box(body: Expr, rest: &[Expr]) -> Expr {
  let mut items = vec![body];
  let options = match rest.first() {
    Some(size)
      if !matches!(size, Expr::Rule { .. } | Expr::RuleDelayed { .. }) =>
    {
      items.push(rule_expr(id_expr("ImageSize"), size.clone()));
      &rest[1..]
    }
    _ => rest,
  };
  items.extend(options.iter().cloned());
  call("PaneBox", items)
}

/// Whether `expr` is a call of a box head (`FractionBox[…]`, `RowBox[…]`).
fn is_box_call(expr: &Expr) -> bool {
  matches!(expr, Expr::FunctionCall { name, .. }
    if name.len() > 3 && name.ends_with("Box"))
}

/// Whether a box call occurs anywhere inside `expr`.
pub fn contains_box_call(expr: &Expr) -> bool {
  if is_box_call(expr) {
    return true;
  }
  match expr {
    Expr::FunctionCall { args, .. } => args.iter().any(contains_box_call),
    Expr::List(items) => items.iter().any(contains_box_call),
    Expr::BinaryOp { left, right, .. } => {
      contains_box_call(left) || contains_box_call(right)
    }
    Expr::UnaryOp { operand, .. } => contains_box_call(operand),
    Expr::Rule {
      pattern,
      replacement,
    }
    | Expr::RuleDelayed {
      pattern,
      replacement,
    } => contains_box_call(pattern) || contains_box_call(replacement),
    _ => false,
  }
}

/// The boxes `DisplayForm[expr]` displays: box calls inside `expr` are
/// shown as the boxes they are, everything around them is typeset as usual
/// — `DisplayForm[Row[{x^2, FractionBox["a", "b"]}]]` shows x² next to the
/// fraction a/b.
pub fn display_form_boxes(expr: &Expr) -> Expr {
  display_form_boxes_in(expr, false)
}

/// [`display_form_boxes`] typesetting the non-box parts in TraditionalForm
/// (`traditional`) or StandardForm.
pub fn display_form_boxes_in(expr: &Expr, traditional: bool) -> Expr {
  // A box's own arguments: strings and lists stay box structure, a nested
  // box keeps going, and an expression (`FractionBox[1, x^2 + m^2]`) is
  // typeset.
  fn box_arg(arg: &Expr, traditional: bool) -> Expr {
    match arg {
      Expr::String(_) => arg.clone(),
      Expr::List(items) => {
        Expr::List(items.iter().map(|a| box_arg(a, traditional)).collect())
      }
      // So does the association of a `TemplateBox`'s slots
      // (`TemplateBox[<|"color" -> RGBColor[…]|>, "RGBColorSwatchTemplate"]`).
      Expr::Rule { .. } | Expr::RuleDelayed { .. } | Expr::Association(_) => {
        arg.clone()
      }
      Expr::Identifier(_) if !is_box_call(arg) => arg.clone(),
      other => display_form_boxes_in(other, traditional),
    }
  }
  // `Text[x]` displays as `x` in plain text: a string inside it stays the
  // bare text it is, without quotes.
  if let Expr::FunctionCall { name, args } = expr
    && name == "Text"
    && args.len() == 1
  {
    return match &args[0] {
      Expr::String(_) => args[0].clone(),
      other => display_form_boxes_in(other, traditional),
    };
  }
  let typeset = |e: &Expr| {
    if traditional {
      tf(e)
    } else {
      expr_to_box_form(e)
    }
  };
  if let Expr::FunctionCall { name, args } = expr
    && is_box_call(expr)
  {
    // Only the first argument of a `StyleBox` is drawn: the others are its
    // directives (`StyleBox[b, RGBColor[1, 0, 0]]`), not content to typeset.
    let directives_from = if name == "StyleBox" { 1 } else { args.len() };
    return Expr::FunctionCall {
      name: name.clone(),
      args: args
        .iter()
        .enumerate()
        .map(|(i, a)| {
          if i >= directives_from {
            a.clone()
          } else {
            box_arg(a, traditional)
          }
        })
        .collect(),
    };
  }
  if !contains_box_call(expr) {
    return typeset(expr);
  }
  // Typeset the expression with each box call stood in for by a unique
  // placeholder symbol, then put the boxes back where their placeholders
  // landed.
  fn replace(expr: &Expr, boxes: &mut Vec<Expr>) -> Expr {
    if is_box_call(expr) {
      boxes.push(expr.clone());
      return Expr::Identifier(format!("WoxiDisplayFormBox{}", boxes.len()));
    }
    match expr {
      Expr::FunctionCall { name, args } => Expr::FunctionCall {
        name: name.clone(),
        args: args.iter().map(|a| replace(a, boxes)).collect(),
      },
      Expr::List(items) => {
        Expr::List(items.iter().map(|a| replace(a, boxes)).collect())
      }
      Expr::BinaryOp { op, left, right } => Expr::BinaryOp {
        op: *op,
        left: Box::new(replace(left, boxes)),
        right: Box::new(replace(right, boxes)),
      },
      Expr::UnaryOp { op, operand } => Expr::UnaryOp {
        op: *op,
        operand: Box::new(replace(operand, boxes)),
      },
      other => other.clone(),
    }
  }
  fn restore(expr: &Expr, boxes: &[Expr], traditional: bool) -> Expr {
    let placeholder = |s: &str| {
      s.strip_prefix("WoxiDisplayFormBox")
        .and_then(|n| n.parse::<usize>().ok())
        .and_then(|n| boxes.get(n.wrapping_sub(1)))
    };
    match expr {
      Expr::String(s) | Expr::Identifier(s) if placeholder(s).is_some() => {
        display_form_boxes_in(placeholder(s).unwrap(), traditional)
      }
      Expr::FunctionCall { name, args } => Expr::FunctionCall {
        name: name.clone(),
        args: args
          .iter()
          .map(|a| restore(a, boxes, traditional))
          .collect(),
      },
      Expr::List(items) => Expr::List(
        items
          .iter()
          .map(|a| restore(a, boxes, traditional))
          .collect(),
      ),
      other => other.clone(),
    }
  }
  let mut boxes = Vec::new();
  let replaced = replace(expr, &mut boxes);
  restore(&typeset(&replaced), &boxes, traditional)
}

/// The entity icon boxes of an `Entity["type", "name"]` whose display name
/// is known (see [`crate::functions::entity_ast::entity_label`]).
fn entity_icon_boxes(expr: &Expr) -> Option<Expr> {
  let (label, description) = crate::functions::entity_ast::entity_label(expr)?;
  let Expr::FunctionCall { args, .. } = expr else {
    return None;
  };
  let source = call(
    "RowBox",
    vec![Expr::List(
      vec![
        str_expr("Entity"),
        str_expr("["),
        call(
          "RowBox",
          vec![Expr::List(
            vec![
              expr_to_box_form(&args[0]),
              str_expr(","),
              expr_to_box_form(&args[1]),
            ]
            .into(),
          )],
        ),
        str_expr("]"),
      ]
      .into(),
    )],
  );
  // The input text is a string holding quotes of its own, which the box
  // string escapes.
  let input = crate::syntax::expr_to_source_form(expr)
    .replace('\\', "\\\\")
    .replace('"', "\\\"");
  Some(call(
    "TemplateBox",
    vec![
      Expr::List(
        vec![
          expr_to_box_form(&Expr::String(label)),
          source,
          Expr::String(format!("\"{input}\"")),
          expr_to_box_form(&Expr::String(description)),
        ]
        .into(),
      ),
      str_expr("Entity"),
    ],
  ))
}

/// The tagged `TooltipBox` that `Tooltip[content, label]` boxes as.
fn tooltip_box(content: Expr, label: &Expr) -> Expr {
  let tooltip = call("TooltipBox", vec![content, expr_to_box_form(label)]);
  let annotation = Expr::Function {
    body: Box::new(call(
      "Annotation",
      vec![
        Expr::Slot(1),
        label.clone(),
        Expr::String("Tooltip".to_string()),
      ],
    )),
  };
  call("TagBox", vec![tooltip, annotation])
}

/// The `ButtonBox` that `Button[label, action, opts…]` boxes as.
fn button_box(label: Expr, action: Option<&Expr>, opts: &[Expr]) -> Expr {
  let option_name = |o: &Expr| match o {
    Expr::Rule { pattern, .. } | Expr::RuleDelayed { pattern, .. } => {
      match pattern.as_ref() {
        Expr::Identifier(n) | Expr::String(n) => n.clone(),
        _ => String::new(),
      }
    }
    _ => String::new(),
  };
  // The action comes first, then the options as given, then the defaults of
  // those that are missing.
  let (action, evaluator) = match action {
    Some(action) => (action.clone(), None),
    None => (
      Expr::List(vec![].into()),
      Some(rule_expr(id_expr("Evaluator"), id_expr("None"))),
    ),
  };
  let mut options = vec![Expr::RuleDelayed {
    pattern: Box::new(id_expr("ButtonFunction")),
    replacement: Box::new(action),
  }];
  options.extend(evaluator);
  options.extend(opts.iter().cloned());
  for default in [
    rule_expr(id_expr("Appearance"), id_expr("Automatic")),
    rule_expr(id_expr("Evaluator"), id_expr("Automatic")),
    rule_expr(id_expr("Method"), str_expr("Preemptive")),
  ] {
    let key = option_name(&default);
    if !options.iter().any(|o| option_name(o) == key) {
      options.push(default);
    }
  }
  let mut box_args = vec![label];
  box_args.extend(options);
  call("ButtonBox", box_args)
}

/// The StandardForm boxes of `expr` itself without a user's definitions.
fn default_box_form(expr: &Expr) -> Expr {
  // A number format around a `Style` typesets as the style around the
  // formatted number (wolframscript's `StyleBox[InterpretationBox[…]]`).
  if let Some(styled) =
    crate::functions::graphics::hoist_style_out_of_number_form(expr)
  {
    return expr_to_box_form(&styled);
  }
  // MakeBoxes has HoldAllComplete, so a postfix `expr // f` arg is
  // delivered as `Expr::Postfix { expr, func }` rather than being
  // normalized to `FunctionCall { name: f, args: [expr] }`. The
  // form-specific branches below match on FunctionCall heads (e.g.
  // `FullForm[…]`), so unwrap any Postfix chain first so
  // `MakeBoxes[a-b // FullForm]` and `MakeBoxes[FullForm[a-b]]`
  // produce identical TagBox/StyleBox output.
  if let Expr::Postfix { expr: inner, func } = expr
    && let Expr::Identifier(fname) = func.as_ref()
  {
    let normalized = Expr::FunctionCall {
      name: fname.clone(),
      args: vec![(**inner).clone()].into(),
    };
    return expr_to_box_form(&normalized);
  }
  // Number-display forms (ScientificForm/EngineeringForm/NumberForm) render as
  // 2D `mantissa × 10^exp` (or plain) notation rather than as a literal
  // function call. This is what the Playground/Studio SVG output and
  // `MakeBoxes` both consume. Falls through to the generic rendering for
  // arguments these forms leave symbolic.
  if let Expr::FunctionCall { name, args } = expr
    && let Some(boxed) = number_display_form_box(name, args)
      .or_else(|| symbolic_number_display_box(name, args))
  {
    return boxed;
  }
  // `StringForm["template", args…]` substitutes its placeholders wherever
  // it is *typeset* (MakeBoxes / the Playground-Studio SVG output) — unlike
  // plain OutputForm (`expr_to_output_form_2d`), which prints the literal
  // `StringForm[…]` wrapper, since Wolfram only substitutes at ToString or
  // display time. A Demonstration's `MatrixForm[StringForm["(``×``)-(``×``)",
  // Style[a, Red], Style[d, Green], Style[b, Brown], Style[c, Orange]]]`
  // idiom (labeling a determinant formula) depends on this: without it, the
  // un-substituted call fell through to the generic `FunctionCall` renderer
  // below and every argument box (including the literal template string)
  // printed as its own separate token.
  if let Some(boxed) = string_form_boxes(expr) {
    return boxed;
  }
  // An entity whose display name is known typesets as the FrontEnd's entity
  // icon — `TemplateBox[{label, RowBox[…], input, description}, "Entity"]`
  // — which shows that name instead of the `Entity[…]` source.
  if let Some(boxed) = entity_icon_boxes(expr) {
    return boxed;
  }
  // `MatrixForm[data]` typesets `data` as a matrix only when `data` is
  // actually a list; on anything else (a scalar, a string, a `StringForm`
  // formula) Wolfram just displays `data` plainly, with no `MatrixForm[…]`
  // wrapper or brackets at all. Without this, a Demonstration's
  // `MatrixForm[StringForm["(``×``)-(``×``)", …]]` idiom (labeling a
  // determinant formula, not an actual matrix) printed the literal
  // `MatrixForm[ … ]` call around the substituted formula instead of just
  // the formula.
  if let Expr::FunctionCall { name, args } = expr
    && name == "MatrixForm"
    && args.len() == 1
    && !matches!(&args[0], Expr::List(_))
  {
    // A SparseArray typesets as the dense matrix it stands for.
    if let Some(dense) =
      crate::functions::list_helpers_ast::densify_sparse_array(&args[0])
    {
      return expr_to_box_form(&call1("MatrixForm", dense));
    }
    return expr_to_box_form(&args[0]);
  }
  // `MatrixForm[m]` of a matrix or vector typesets as the parenthesized
  // grid also where it sits inside a larger formula (`MatrixForm[m]/Sqrt[2]`
  // stacks the grid over `√2`), not as the literal `MatrixForm[…]` call.
  if let Expr::FunctionCall { name, args } = expr
    && name == "MatrixForm"
    && args.len() == 1
    && let Expr::List(items) = &args[0]
    && let Some(layout) = tf_matrixform_rows(items)
  {
    return matrixform_template_box(&layout, &expr_to_box_form);
  }
  if let Expr::FunctionCall { name, args } = expr
    && name == "TransformationFunction"
    && let Some(boxed) = transformation_function_boxes(args, expr_to_box_form)
  {
    return boxed;
  }
  // `f'[x]` is held as `Derivative[1][f][x]`, and no notebook shows that
  // head: the order sets as prime marks on the differentiated function.
  // Without this the whole call fell through to its plain text, so every
  // derivative of an undefined function read as `Derivative[1][f][x]`.
  if let Some(boxed) = derivative_boxes(expr) {
    return boxed;
  }
  // `Skeleton[k]`, the `<<k>>` standing for elided parts, sets `k` between
  // the \[LeftSkeleton] and \[RightSkeleton] characters.
  if let Expr::FunctionCall { name, args } = expr
    && name == "Skeleton"
    && args.len() == 1
  {
    return row_box(vec![
      str_expr("\u{F761}"),
      expr_to_box_form(&args[0]),
      str_expr("\u{F762}"),
    ]);
  }
  if let Expr::FunctionCall { name, args } = expr
    && let Some(boxed) = root_approximation_box(name, args)
  {
    return boxed;
  }
  // `RawBoxes[boxes]` is already typeset: wolframscript's
  // `ToBoxes[RawBoxes["("]]` is the bare `"("` box, so a Demonstration's
  // `Row[{RawBoxes["("], x, RawBoxes[")"]}]` shows plain parentheses.
  if let Expr::FunctionCall { name, args } = expr
    && name == "RawBoxes"
    && args.len() == 1
  {
    return args[0].clone();
  }
  // `DisplayForm[expr]` shows the boxes inside `expr` as the boxes they are
  // and is itself only a tag around them: wolframscript's
  // `ToBoxes[DisplayForm[FractionBox["a", "b"]]]` is
  // `TagBox[FractionBox["a", "b"], DisplayForm]`, so the fraction is still
  // drawn when a `Framed` or `Style` wraps it.
  if let Expr::FunctionCall { name, args } = expr
    && name == "DisplayForm"
    && args.len() == 1
  {
    return Expr::FunctionCall {
      name: "TagBox".to_string(),
      args: vec![
        display_form_boxes(&args[0]),
        Expr::Identifier("DisplayForm".to_string()),
      ]
      .into(),
    };
  }
  match expr {
    // wolframscript: positive integers render as a single String
    // (`"14"`); negative integers decompose into
    // `RowBox[{"-", "14"}]` (the sign is its own token).
    Expr::Integer(n) => {
      if *n < 0 {
        let row = vec![
          str_expr("-"),
          // `unsigned_abs` avoids overflow when `n == i128::MIN`
          // (e.g. `-2^127`), where `-n` has no representable value.
          Expr::String(n.unsigned_abs().to_string()),
        ];

        row_box(row)
      } else {
        Expr::String(n.to_string())
      }
    }
    Expr::BigInteger(n) => {
      if *n < 0i128.into() {
        let row = vec![str_expr("-"), Expr::String((-n.clone()).to_string())];
        row_box(row)
      } else {
        Expr::String(n.to_string())
      }
    }
    Expr::Real(f) => {
      // Machine-precision floats render with a backtick precision
      // marker in MakeBoxes output: plain magnitude gets a
      // trailing `` ` `` (e.g. `2.``), but scientific notation
      // places the `` ` `` between the mantissa and the `*^`
      // exponent (e.g. `3.4`*^10`, not `3.4*^10``). Negative
      // values decompose into `RowBox[{"-", "abs_text"}]`.
      let abs_text = crate::syntax::format_real(f.abs());
      let text = if let Some(idx) = abs_text.find("*^") {
        format!("{}`{}", &abs_text[..idx], &abs_text[idx..])
      } else {
        format!("{abs_text}`")
      };
      if *f < 0.0 {
        let row = vec![str_expr("-"), Expr::String(text)];
        row_box(row)
      } else {
        Expr::String(text)
      }
    }
    Expr::BigFloat(digits, prec) => {
      // Same sign-decomposition rule as Expr::Real for
      // precision-tagged big-float literals.
      let text = crate::syntax::format_bigfloat(digits, *prec);
      if let Some(without_minus) = text.strip_prefix('-') {
        let row = vec![str_expr("-"), str_expr(without_minus)];
        row_box(row)
      } else {
        Expr::String(text)
      }
    }
    // StandardForm writes the named constants as their glyphs
    // (`ToBoxes[Pi]` is `"\[Pi]"`), so a typeset `7 Pi/10` shows `π`.
    // `EulerGamma` and `GoldenRatio` keep their names in StandardForm.
    Expr::Identifier(s) | Expr::Constant(s)
      if matches!(s.as_str(), "Pi" | "E" | "I" | "Infinity" | "Degree") =>
    {
      Expr::String(tf_symbol(s))
    }
    Expr::Identifier(s) | Expr::Constant(s) => Expr::String(s.clone()),
    Expr::String(s) => Expr::String(format!("\"{s}\"")),
    // Part[expr, indices…] (Expr::Part / chained Part) →
    //   RowBox[{<head>, 〚, <i1>, ",", <i2>, …, 〛}]
    // wolframscript uses the Unicode double-bracket glyphs
    // (U+301A `〚` / U+301B `〛`).
    Expr::Part { expr, index } => {
      // Walk a chain of nested `Part`s so a[[1, 2, 3]] flattens
      // back into a single bracket pair. wolframscript wraps a
      // multi-index list in a nested `RowBox[{1, ",", 2, ",", 3}]`
      // and uses a single-token inside the outer RowBox when only
      // one index is present.
      let mut indices: Vec<&Expr> = vec![index.as_ref()];
      let mut head_expr: &Expr = expr.as_ref();
      while let Expr::Part {
        expr: inner,
        index: inner_idx,
      } = head_expr
      {
        indices.insert(0, inner_idx.as_ref());
        head_expr = inner.as_ref();
      }
      let inner_box = if indices.len() == 1 {
        expr_to_box_form(indices[0])
      } else {
        let mut inner_args: Vec<Expr> = Vec::with_capacity(indices.len() * 2);
        for (i, idx) in indices.iter().enumerate() {
          if i > 0 {
            inner_args.push(str_expr(","));
          }
          inner_args.push(expr_to_box_form(idx));
        }
        row_box(inner_args)
      };
      let row_args = vec![
        expr_to_box_form(head_expr),
        str_expr("\u{301A}"),
        inner_box,
        str_expr("\u{301B}"),
      ];
      row_box(row_args)
    }
    Expr::Slot(n) => Expr::String(if *n == 1 {
      "#".to_string()
    } else {
      format!("#{n}")
    }),
    Expr::SlotSequence(n) => Expr::String(if *n == 1 {
      "##".to_string()
    } else {
      format!("##{n}")
    }),
    // Operator nodes (`a - x y`, `-x`, `a/b`, `a && b`, …) — held input or
    // results built with the `plus2`/`times2`/`neg1` helpers — are boxed as
    // their canonical FullForm call, so they share the one implementation
    // of each head below: `a - x y` is `Plus[a, Times[-1, x, y]]` and boxes
    // exactly like the evaluated sum, and a `+`/`-` chain is one flat
    // RowBox rather than one RowBox per operator.
    Expr::UnaryOp { .. } | Expr::BinaryOp { .. } => {
      expr_to_box_form(&canonical_operator_call(expr))
    }
    // Comparison: a == b < c → RowBox[{box(a), " == ", box(b), " < ", box(c)}]
    Expr::Comparison {
      operands,
      operators,
    } => {
      let mut parts = Vec::new();
      parts.push(expr_to_box_form(&operands[0]));
      for (i, op) in operators.iter().enumerate() {
        let op_str = match op {
          ComparisonOp::Equal => "==",
          // StandardForm boxes carry the relation glyphs:
          // `ToBoxes[a >= b]` is `RowBox[{"a", "\[GreaterEqual]", "b"}]`.
          ComparisonOp::NotEqual => "\u{2260}",
          ComparisonOp::Less => "<",
          ComparisonOp::LessEqual => "\u{2264}",
          ComparisonOp::Greater => ">",
          ComparisonOp::GreaterEqual => "\u{2265}",
          ComparisonOp::SameQ => "===",
          ComparisonOp::UnsameQ => "=!=",
        };
        parts.push(str_expr(op_str));
        parts.push(expr_to_box_form(&operands[i + 1]));
      }
      row_box(parts)
    }
    // Rule: pattern -> replacement
    Expr::Rule {
      pattern,
      replacement,
    } => {
      let row = vec![
        expr_to_box_form(pattern),
        str_expr("\u{f522}"), // Mathematica's Rule arrow
        expr_to_box_form(replacement),
      ];
      row_box(row)
    }
    // RuleDelayed: pattern :> replacement
    Expr::RuleDelayed {
      pattern,
      replacement,
    } => {
      let row = vec![
        expr_to_box_form(pattern),
        str_expr("\u{f51f}"), // Mathematica's RuleDelayed arrow
        expr_to_box_form(replacement),
      ];
      row_box(row)
    }
    // Association: <|k1 -> v1, ...|>
    Expr::Association(items) => {
      let mut parts = Vec::new();
      parts.push(str_expr("<|"));
      for (i, (k, v)) in items.iter().enumerate() {
        if i > 0 {
          parts.push(str_expr(","));
        }
        let row = vec![
          expr_to_box_form(k),
          str_expr("\u{f522}"),
          expr_to_box_form(v),
        ];
        parts.push(row_box(row));
      }
      parts.push(str_expr("|>"));
      row_box(parts)
    }
    // CompoundExpr: e1; e2; e3
    Expr::CompoundExpr(exprs) => {
      let mut parts = Vec::new();
      for (i, e) in exprs.iter().enumerate() {
        if i > 0 {
          parts.push(str_expr(";"));
        }
        parts.push(expr_to_box_form(e));
      }
      row_box(parts)
    }
    Expr::FunctionCall { name, args } if name == "Plus" && args.len() >= 2 => {
      // Plus[a, b, c] → RowBox[{box(a), "+", box(b), "+", box(c)}]. A term
      // after the first that carries its sign in a leading negative number
      // (`Times[-1, x, y]`, `Times[-2, x]`, `Times[-3/2, x]`, `-2`) puts
      // the sign on the operator: `a - x y`, never `a + -x y` or
      // `a - 1 x y`.
      let mut parts = Vec::new();
      for (i, arg) in args.iter().enumerate() {
        let arg = canonical_operator_call(arg);
        if i > 0 {
          if let Some(pos) = negated_term(&arg) {
            parts.push(str_expr("-"));
            parts.push(box_with_paren_if_needed(&pos));
            continue;
          }
          parts.push(str_expr("+"));
        }
        parts.push(expr_to_box_form(&arg));
      }
      row_box(parts)
    }
    Expr::FunctionCall { name, args } if name == "Times" && args.len() >= 2 => {
      // Fraction form: Times[..., Power[den, -1]] → FractionBox. A negative
      // numerator keeps its sign outside the fraction: `-2 x/y` is
      // RowBox[{"-", FractionBox[RowBox[{2, " ", x}], y]}].
      // A positive rational coefficient of a product holding a sum is set
      // as a fraction in front of it: `(a + b)/2` is `1/2 (a + b)`,
      // `3 (a + b) c/4` is `3/4 (a + b) c`. A negative coefficient is set
      // the same way behind a minus: `-Sin[2 x]/4` is `-(1/4 Sin[2 x])`,
      // as it is as a term of a sum (`x/2 - 1/4 Sin[2 x]`). A symbolic
      // denominator (`(a + b)/(2 c)`) keeps the whole product over it.
      if let Expr::FunctionCall {
        name: coeff_head,
        args: coeff,
      } = &args[0]
        && coeff_head == "Rational"
        && let [Expr::Integer(p), Expr::Integer(q)] = coeff.as_slice()
        && *p != 0
        && *q > 1
      {
        let rest: Vec<Expr> =
          args[1..].iter().map(canonical_operator_call).collect();
        // The fraction goes in front once the product's boxes nest one
        // `RowBox` in another: `(a + b)/12`, `3 x y/4`, `Sqrt[a + b]/4`
        // stay over the denominator, `(a + b) c/4`, `f[a b]/4`,
        // `(a + b)^2/4` and `(a b + c)/4` do not.
        let rest_box = if rest.len() == 1 {
          expr_to_box_form(&rest[0])
        } else {
          expr_to_box_form(&unevaluated("Times", &rest))
        };
        let has_sum = row_box_depth(&rest_box) >= 2;
        let divides = rest.iter().any(|f| match f {
          Expr::FunctionCall { name, args }
            if name == "Power" && args.len() == 2 =>
          {
            match &args[1] {
              Expr::Integer(e) => *e < 0,
              Expr::Real(e) => *e < 0.0,
              Expr::FunctionCall { name: r, args: ra } if r == "Rational" => {
                matches!(ra.first(), Some(Expr::Integer(n)) if *n < 0)
              }
              // A symbolic negative exponent (`x^-n`) stays a superscript.
              _ => false,
            }
          }
          _ => false,
        });
        if has_sum && !divides {
          let fraction = call(
            "FractionBox",
            vec![str_expr(&p.abs().to_string()), str_expr(&q.to_string())],
          );
          // The factors follow it in one flat row, a minus sign stays with
          // the fraction: `-1/4 x` is `(-1/4) x`.
          let mut parts = vec![if *p < 0 {
            row_box(vec![str_expr("-"), fraction])
          } else {
            fraction
          }];
          for factor in &rest {
            parts.push(str_expr(" "));
            parts.push(box_with_paren_if_needed(factor));
          }
          return row_box(parts);
        }
      }
      // A quotient with a held inner product among its factors
      // (`Times[2 Pi, x]/k`) keeps that product as one bracketed factor of
      // its numerator, `((2 π) x)/k`: the factors are split at this level
      // only, where `extract_num_den` would flatten the inner product away.
      if args.iter().any(is_held_plain_product) {
        let mut numerators = Vec::new();
        let mut denominators = Vec::new();
        for arg in args {
          match &canonical_operator_call(arg) {
            Expr::FunctionCall { name, args: power }
              if name == "Power"
                && power.len() == 2
                && let Some(exp) = positive_of_negative_number(&power[1]) =>
            {
              denominators.push(if matches!(exp, Expr::Integer(1)) {
                power[0].clone()
              } else {
                unevaluated("Power", &[power[0].clone(), exp])
              });
            }
            _ => numerators.push(arg.clone()),
          }
        }
        if !denominators.is_empty() {
          let group = |mut parts: Vec<Expr>| match parts.len() {
            0 => Expr::Integer(1),
            1 => parts.pop().unwrap(),
            _ => unevaluated("Times", &parts),
          };
          return call(
            "FractionBox",
            vec![
              expr_to_box_form(&group(numerators)),
              expr_to_box_form(&group(denominators)),
            ],
          );
        }
      }
      // A power with a symbolic negative exponent stays a superscript in
      // the numerator — `E^-x x`, `2^-n c x^n`, `-n x^(-1 - n)` — only a
      // negative *number* as exponent goes under the fraction bar.
      let symbolic_reciprocal = |f: &Expr| match &canonical_operator_call(f) {
        Expr::FunctionCall { name, args: power }
          if name == "Power" && power.len() == 2 =>
        {
          positive_of_negative_number(&power[1]).is_none()
            && !matches!(
              crate::functions::polynomial_ast::together::extract_num_den(f).1,
              Expr::Integer(1)
            )
        }
        _ => false,
      };
      if args.iter().any(symbolic_reciprocal) {
        let rest: Vec<Expr> = args
          .iter()
          .filter(|f| !symbolic_reciprocal(f))
          .cloned()
          .collect();
        let (num, den) = match rest.len() {
          0 => (Expr::Integer(1), Expr::Integer(1)),
          1 => crate::functions::polynomial_ast::together::extract_num_den(
            &rest[0],
          ),
          _ => crate::functions::polynomial_ast::together::extract_num_den(
            &unevaluated("Times", &rest),
          ),
        };
        if !matches!(&den, Expr::Integer(1)) {
          // The kept powers stay where they stand among the factors; the
          // rest's numerator takes the place of its first factor. Splitting
          // the rest as a whole (not factor by factor) leaves no hidden
          // denominator (`Sqrt[3/(2 Pi)]`) in the numerator to split again.
          let num_factors: Vec<Expr> = match &num {
            Expr::Integer(1) => vec![],
            Expr::FunctionCall { name, args } if name == "Times" => {
              args.to_vec()
            }
            other => vec![other.clone()],
          };
          let mut num_factors = Some(num_factors);
          let mut numerators = Vec::new();
          for arg in args {
            if symbolic_reciprocal(arg) {
              numerators.push(arg.clone());
            } else if let Some(factors) = num_factors.take() {
              numerators.extend(factors);
            }
          }
          let numerator = if numerators.len() == 1 {
            numerators.pop().unwrap()
          } else {
            unevaluated("Times", &numerators)
          };
          if let Some(pos) = negated_term(&numerator) {
            let frac = call(
              "FractionBox",
              vec![expr_to_box_form(&pos), expr_to_box_form(&den)],
            );
            return row_box(vec![str_expr("-"), frac]);
          }
          return call(
            "FractionBox",
            vec![expr_to_box_form(&numerator), expr_to_box_form(&den)],
          );
        }
      }
      let (num, den) = if args.iter().any(symbolic_reciprocal) {
        (expr.clone(), Expr::Integer(1))
      } else {
        crate::functions::polynomial_ast::together::extract_num_den(expr)
      };
      if !matches!(&den, Expr::Integer(1)) {
        if let Some(pos) = negated_term(&num) {
          let frac = call(
            "FractionBox",
            vec![expr_to_box_form(&pos), expr_to_box_form(&den)],
          );
          return row_box(vec![str_expr("-"), frac]);
        }
        return call(
          "FractionBox",
          vec![expr_to_box_form(&num), expr_to_box_form(&den)],
        );
      }
      // Times[-1, f, g, …]: the minus sign attaches to the first factor —
      // `-x y` is RowBox[{RowBox[{"-", x}], " ", y}] — unless that factor
      // is a sum, in which case it negates the whole parenthesized product:
      // `-((1 + x) y)`.
      if matches!(&args[0], Expr::Integer(-1)) {
        let rest = &args[1..];
        if needs_paren_in_product(&canonical_operator_call(&rest[0])) {
          let product = if rest.len() == 1 {
            expr_to_box_form(&rest[0])
          } else {
            expr_to_box_form(&unevaluated("Times", rest))
          };
          return row_box(vec![str_expr("-"), paren_box(product)]);
        }
        let lead = row_box(vec![str_expr("-"), box_signed_operand(&rest[0])]);
        if rest.len() == 1 {
          return lead;
        }
        let mut parts = vec![lead];
        for arg in &rest[1..] {
          parts.push(str_expr(" "));
          parts.push(box_with_paren_if_needed(arg));
        }
        return row_box(parts);
      }
      // General Times: RowBox[{a, " ", b, " ", ...}]. A negative number
      // coefficient boxes as itself (`-2 x` → RowBox[{RowBox[{"-", "2"}],
      // " ", "x"}]). Additive sub-expressions (e.g. Plus[1, x]) are wrapped
      // in parens so that `2*(1+x)` renders as `2 (1+x)` rather than
      // `2 1+x`.
      let mut parts = Vec::new();
      for (i, arg) in args.iter().enumerate() {
        if i > 0 {
          parts.push(str_expr(" "));
        }
        parts.push(box_product_factor(arg));
      }
      row_box(parts)
    }
    Expr::FunctionCall { name, args } if name == "Power" && args.len() == 2 => {
      if let Some(half) = written_half(&args[1]) {
        return expr_to_box_form(&unevaluated(
          "Power",
          &[args[0].clone(), half],
        ));
      }
      if let Expr::FunctionCall { name: rn, args: ra } = &args[1]
        && rn == "Rational"
        && ra.len() == 2
      {
        // Power[base, 1/2] → SqrtBox[box(base)]
        if matches!(&ra[0], Expr::Integer(1))
          && matches!(&ra[1], Expr::Integer(2))
        {
          return call1("SqrtBox", expr_to_box_form(&args[0]));
        }
      }
      // A negative numeric exponent sets as a reciprocal:
      // x^-2 → FractionBox["1", SuperscriptBox[x, 2]], y^-1 →
      // FractionBox["1", y], x^(-1/2) → FractionBox["1", SqrtBox[x]].
      if let Some(pos_exp) = positive_of_negative_number(&args[1]) {
        let den = if matches!(pos_exp, Expr::Integer(1)) {
          expr_to_box_form(&args[0])
        } else {
          expr_to_box_form(&unevaluated("Power", &[args[0].clone(), pos_exp]))
        };
        return call("FractionBox", vec![str_expr("1"), den]);
      }
      // Power[Subscript[x, sub], exp] → SubsuperscriptBox[box(x), box(sub), box(exp)]
      if let Expr::FunctionCall { name: bn, args: ba } = &args[0]
        && bn == "Subscript"
        && ba.len() == 2
      {
        let script_box = vec![
          expr_to_box_form(&ba[0]),
          expr_to_box_form(&ba[1]),
          expr_to_box_form(&args[1]),
        ];
        return call("SubsuperscriptBox", script_box);
      }
      // General power: SuperscriptBox[box(base), box(exp)]
      // The base is parenthesized when it's additive, a product or a
      // negative number (e.g. (1+x)^2, (-x)^y, (-2)^y) so the result reads
      // unambiguously instead of 1+x² looking like 1 + x².
      // So is a base that sets with a superscript of its own (`(a^b)^c`,
      // `(f')^2`) or a postfix operator (`(a!)^2`).
      let base = canonical_operator_call(&args[0]);
      let boxed = expr_to_box_form(&base);
      let superscripted = matches!(&boxed, Expr::FunctionCall { name, .. }
        if name == "SuperscriptBox");
      let factorial = matches!(&base, Expr::FunctionCall { name, args }
        if (name == "Factorial" || name == "Factorial2") && args.len() == 1);
      // An infix operator expression (`a . b`, `a && b`) too.
      let infix = matches!(&base, Expr::FunctionCall { name, args }
        if args.len() >= 2 && infix_operator_symbol(name).is_some());
      let base_box = if needs_paren_as_power_base(&base)
        || is_postfix_marked_call(&base)
        || superscripted
        || factorial
        || infix
      {
        paren_box(boxed)
      } else {
        boxed
      };
      let script_box = vec![
        base_box,
        inline_exponent_quotient(expr_to_box_form(&args[1])),
      ];
      call("SuperscriptBox", script_box)
    }
    // The transpose and Hermitian adjoint are postfix marks in StandardForm:
    // `mᵀ` and `m†`, through the FrontEnd's superscript template
    // (`TemplateBox[{m}, "Transpose", SyntaxForm -> SuperscriptBox]`). A
    // `Conjugate` keeps its function form here; only TraditionalForm marks
    // it `z*`.
    Expr::FunctionCall { name, args } if is_postfix_marked_call(expr) => {
      postfix_template(name, args)
    }
    Expr::FunctionCall { name, args }
      if (name == "SuperStar" || name == "SuperDagger") && args.len() == 1 =>
    {
      let mark = if name == "SuperStar" { "*" } else { "\u{2020}" };
      call(
        "SuperscriptBox",
        vec![expr_to_box_form(&args[0]), str_expr(mark)],
      )
    }
    // `Infix[{a, b}, "+"]` is the row `a + b` and `Infix[f[a, b]]` the row
    // `a ~f~ b`, as an `InterpretationBox` that reads back as the wrapper,
    // like `Prefix` (`f@x`) and `Postfix` (`x//f`). An operand binding no
    // tighter than the operator is bracketed (see
    // `operator_form_row`). With a precedence or grouping the wrapper boxes
    // as a plain call.
    Expr::FunctionCall { name, args }
      if name == "Infix"
        && args.len() <= 2
        && let Some(layout) = crate::syntax::infix_layout(args) =>
    {
      interpretation_box_of(infix_row(&layout, &expr_to_box_form), expr)
    }
    Expr::FunctionCall { name, args }
      if (name == "Prefix" || name == "Postfix")
        && args.len() <= 2
        && crate::syntax::prefix_postfix_parts(args).is_some() =>
    {
      interpretation_box_of(
        prefix_postfix_row(name, args, &expr_to_box_form),
        expr,
      )
    }
    // `Row[{a, b, …}]` is the FrontEnd's row template, its parts boxed as
    // expressions (a string keeps its quotes):
    // `TemplateBox[{a, "\"(\"", b}, "RowDefault"]`.
    Expr::FunctionCall { name, args }
      if name == "Row"
        && args.len() == 1
        && matches!(&args[0], Expr::List(_)) =>
    {
      let Expr::List(items) = &args[0] else {
        unreachable!("guarded by the match arm")
      };
      call(
        "TemplateBox",
        vec![
          Expr::List(items.iter().map(expr_to_box_form).collect()),
          str_expr("RowDefault"),
        ],
      )
    }
    // `Grid[{{a, b}, …}]` is the FrontEnd's grid box, its items boxed as
    // expressions and tagged so it reads back as a `Grid`:
    // `TagBox[GridBox[{{a, b}, …}, AutoDelete -> False,
    // GridBoxItemSize -> {…}], "Grid"]`.
    Expr::FunctionCall { name, args }
      if name == "Grid"
        && args.len() == 1
        && matches!(&args[0], Expr::List(rows)
          if !rows.is_empty() && rows.iter().all(|r| matches!(r, Expr::List(_)))) =>
    {
      let Expr::List(rows) = &args[0] else {
        unreachable!("guarded by the match arm")
      };
      grid_tag_box(rows, expr_to_box_form)
    }
    // `Column[{a, b}, …]` is a one-column grid box tagged "Column".
    Expr::FunctionCall { name, args }
      if name == "Column" && column_tag_box(args).is_some() =>
    {
      column_tag_box(args).unwrap()
    }
    Expr::FunctionCall { name, args }
      if name == "Subscript" && args.len() == 2 =>
    {
      call(
        "SubscriptBox",
        vec![expr_to_box_form(&args[0]), expr_to_box_form(&args[1])],
      )
    }
    // `Superscript[x, n]` sets `n` as a raised script — through the
    // FrontEnd's script template, `TemplateBox[{x, n}, "Superscript",
    // SyntaxForm -> SuperscriptBox]`, which the renderers draw as a
    // `SuperscriptBox` (see `script_template_box`).
    Expr::FunctionCall { name, args }
      if name == "Superscript" && args.len() == 2 =>
    {
      script_template(name, args.iter().map(expr_to_box_form).collect())
    }
    // Factorials are written postfix: `Factorial[n]` → `RowBox[{"n", "!"}]`,
    // `Factorial2[n]` → `RowBox[{"n", "!!"}]`. An operand binding no
    // tighter than the factorial (a sum, product, power, nested factorial)
    // or a negative number is parenthesized: `(a+b)!`, `(-2)!`, `(5!)!`.
    Expr::FunctionCall { name, args }
      if (name == "Factorial" || name == "Factorial2") && args.len() == 1 =>
    {
      let bang = if name == "Factorial" { "!" } else { "!!" };
      let operand = canonical_operator_call(&args[0]);
      let boxed = expr_to_box_form(&operand);
      let needs_paren = needs_paren_as_power_base(&operand)
        || positive_of_negative_number(&operand).is_some()
        || matches!(&operand, Expr::FunctionCall { name: r, args: ra }
          if r == "Rational" && ra.len() == 2)
        || tf_prec(&operand) <= tf_prec(expr);
      let operand_box = if needs_paren { paren_box(boxed) } else { boxed };
      row_box(vec![operand_box, str_expr(bang)])
    }
    Expr::FunctionCall { name, args }
      if name == "Subsuperscript" && args.len() == 3 =>
    {
      script_template(name, args.iter().map(expr_to_box_form).collect())
    }
    // `Overscript[a, b]` / `Underscript[a, b]` place `b` as an annotation
    // above/below `a` — the box form is a direct `OverscriptBox`/
    // `UnderscriptBox`, matching how the FrontEnd stores an
    // `OverscriptBox["x", "_"]`/`UnderscriptBox` cell as `Overscript`/
    // `Underscript` once turned back into an expression (see
    // `notebook::box_source_to_expression`). `OverBar`/`UnderBar` are the
    // named-accent shorthands: `OverBar[x]` boxes exactly like
    // `Overscript[x, "_"]`.
    Expr::FunctionCall { name, args }
      if (name == "Overscript" || name == "Underscript") && args.len() == 2 =>
    {
      let box_name = if name == "Overscript" {
        "OverscriptBox"
      } else {
        "UnderscriptBox"
      };
      call(
        box_name,
        vec![expr_to_box_form(&args[0]), expr_to_box_form(&args[1])],
      )
    }
    // `Underoverscript[a, b, c]` stacks `b` under and `c` over `a`.
    Expr::FunctionCall { name, args }
      if name == "Underoverscript" && args.len() == 3 =>
    {
      call(
        "UnderoverscriptBox",
        args.iter().map(expr_to_box_form).collect(),
      )
    }
    Expr::FunctionCall { name, args }
      if (name == "OverBar" || name == "UnderBar") && args.len() == 1 =>
    {
      let box_name = if name == "OverBar" {
        "OverscriptBox"
      } else {
        "UnderscriptBox"
      };
      call(box_name, vec![expr_to_box_form(&args[0]), str_expr("_")])
    }
    expr if is_sqrt(expr).is_some() => {
      let sqrt_arg = is_sqrt(expr).unwrap();
      call1("SqrtBox", expr_to_box_form(sqrt_arg))
    }
    Expr::FunctionCall { name, args }
      if name == "Rational" && args.len() == 2 =>
    {
      // Rational[n, d] → FractionBox[n, d]; a negative one keeps its sign
      // outside the fraction: -3/2 → RowBox[{"-", FractionBox[3, 2]}].
      if let Some(pos) = positive_of_negative_number(expr) {
        return row_box(vec![str_expr("-"), expr_to_box_form(&pos)]);
      }
      call(
        "FractionBox",
        vec![expr_to_box_form(&args[0]), expr_to_box_form(&args[1])],
      )
    }
    // Logical / string / pattern infix operators: And[a, b, c] →
    // RowBox[{a, "&&", b, "&&", c}]. An operand binding no tighter than the
    // operator itself is parenthesized: `(a || b) && c`, `!(a && b)`.
    Expr::FunctionCall { name, args }
      if args.len() >= 2 && infix_operator_symbol(name).is_some() =>
    {
      let sep = infix_operator_symbol(name).unwrap();
      let mut parts = Vec::new();
      for (i, arg) in args.iter().enumerate() {
        if i > 0 {
          parts.push(str_expr(sep));
        }
        parts.push(box_infix_operand(arg, name));
      }
      row_box(parts)
    }
    Expr::FunctionCall { name, args } if name == "Not" && args.len() == 1 => {
      row_box(vec![str_expr("!"), box_infix_operand(&args[0], name)])
    }
    // An operator-only head sets its operands around its character, as its
    // printed form does: `Tilde[a, b]` → RowBox[{a, "∼", b}], an operand
    // binding no tighter in parentheses, `(a + b) ⊕ c`.
    Expr::FunctionCall { name, args }
      if args.len() >= 2 && crate::syntax::inert_infix_char(name).is_some() =>
    {
      let sep = crate::syntax::inert_infix_char(name).unwrap();
      let mut parts = Vec::new();
      for (i, arg) in args.iter().enumerate() {
        if i > 0 {
          parts.push(str_expr(sep));
        }
        let boxed = expr_to_box_form(arg);
        parts.push(
          if crate::syntax::inert_infix_operand_bracketed(
            name,
            arg,
            i,
            args.len(),
          ) {
            paren_box(boxed)
          } else {
            boxed
          },
        );
      }
      row_box(parts)
    }
    // List → RowBox[{"{", RowBox[{elem, ",", elem, ...}], "}"}]
    Expr::List(items) => {
      let mut parts = Vec::new();
      parts.push(str_expr("{"));
      if !items.is_empty() {
        if items.len() == 1 {
          parts.push(expr_to_box_form(&items[0]));
        } else {
          let mut inner = Vec::new();
          for (i, item) in items.iter().enumerate() {
            if i > 0 {
              inner.push(str_expr(","));
            }
            inner.push(expr_to_box_form(item));
          }
          parts.push(row_box(inner));
        }
      }
      parts.push(str_expr("}"));
      row_box(parts)
    }
    Expr::FunctionCall { name, args } if name == "Sqrt" && args.len() == 1 => {
      call("SqrtBox", vec![expr_to_box_form(&args[0])])
    }
    // NumberForm[Quantity[m, u], spec] → the quantity with its magnitude
    // formatted.
    Expr::FunctionCall { name, args }
      if let Some(q) = number_form_of_quantity(name, args) =>
    {
      expr_to_box_form(&q)
    }
    // Quantity[magnitude, unit] → RowBox[{box(magnitude), " ", unit-boxes}]
    Expr::FunctionCall { name, args }
      if name == "Quantity" && args.len() == 2 =>
    {
      let unit_boxes = unit_to_box_form(&args[1], &args[0]);
      let mut parts = vec![expr_to_box_form(&args[0]), str_expr(" ")];
      parts.push(unit_boxes);
      row_box(parts)
    }
    // FullForm[expr] inside MakeBoxes: TagBox[StyleBox[<full-form-boxes>,
    // ShowSpecialCharacters -> False, ShowStringCharacters -> True,
    // NumberMarks -> True], FullForm]. The inner content uses head[args]
    // notation (RowBox of "Head", "[", arguments separated by ",", "]")
    // even for built-in operators like Plus/Times/Power/Divide.
    Expr::FunctionCall { name, args }
      if name == "FullForm" && args.len() == 1 =>
    {
      let full_box = expr_to_full_box_form(&args[0]);
      let style = vec![
        full_box,
        rule_expr(id_expr("ShowSpecialCharacters"), bool_expr(false)),
        rule_expr(id_expr("ShowStringCharacters"), bool_expr(true)),
        rule_expr(id_expr("NumberMarks"), bool_expr(true)),
      ];
      call("TagBox", vec![call("StyleBox", style), id_expr("FullForm")])
    }
    Expr::FunctionCall { name, args }
      if name == "Spacer" && spacer_template_box(args).is_some() =>
    {
      spacer_template_box(args).expect("checked by the guard")
    }
    // Style[content, directives…] → StyleBox[content-box, directives…],
    // keeping the directives (a color, `Bold`, `FontColor -> …`, …) in the
    // box tree so `layout_box`'s `StyleBox` case can still apply them —
    // e.g. a Demonstration's `StringForm["(``×``)-(``×``)", Style[a, Red],
    // …]` (coloring each term to match its slider) previously lost every
    // color, since the directives were simply dropped here.
    Expr::FunctionCall { name, args }
      if name == "Style" && !args.is_empty() =>
    {
      let inner = expr_to_box_form(&args[0]);
      if args.len() > 1 {
        let mut items = vec![inner];
        items.extend(args[1..].iter().cloned());
        // The style survives being read back in, as wolframscript marks it:
        // `ToBoxes[Style[x, Red]]` is `StyleBox["x", RGBColor[1, 0, 0],
        // StripOnInput -> False]`.
        if !items[1..].iter().any(is_strip_on_input_rule) {
          items.push(rule_expr(id_expr("StripOnInput"), bool_expr(false)));
        }
        call("StyleBox", items)
      } else {
        inner
      }
    }
    // Framed[content, opts…] → FrameBox[content-box, opts…], as
    // wolframscript writes it: `ToBoxes[Framed[x, Background -> Yellow]]`
    // is `FrameBox["x", Background -> RGBColor[1, 1, 0], StripOnInput ->
    // False]`.
    Expr::FunctionCall { name, args }
      if name == "Framed" && !args.is_empty() =>
    {
      framed_box(expr_to_box_form(&args[0]), &args[1..])
    }
    // Pane[content, size, opts…] → PaneBox[content-box, ImageSize -> size,
    // opts…].
    Expr::FunctionCall { name, args } if name == "Pane" && !args.is_empty() => {
      pane_box(expr_to_box_form(&args[0]), &args[1..])
    }
    // `Tooltip[expr, label]` draws only `expr`; the label shows on hover.
    // As wolframscript writes it: `ToBoxes[Tooltip[x, y]]` is
    // `TagBox[TooltipBox["x", "y", TooltipStyle -> "TextStyling"],
    // Annotation[#1, y, "Tooltip"] & ]`.
    Expr::FunctionCall { name, args }
      if name == "Tooltip" && args.len() == 2 =>
    {
      tooltip_box(expr_to_box_form(&args[0]), &args[1])
    }
    // `Annotation[expr, data]` / `Annotation[expr, data, type]` draws only
    // `expr`, tagged with the annotation: `TagBox["x", Annotation[#1, data,
    // "Mouse"] & ]`.
    Expr::FunctionCall { name, args }
      if name == "Annotation" && (args.len() == 2 || args.len() == 3) =>
    {
      let mut annotation = vec![Expr::Slot(1)];
      annotation.extend(args[1..].iter().cloned());
      call(
        "TagBox",
        vec![
          expr_to_box_form(&args[0]),
          Expr::Function {
            body: Box::new(call("Annotation", annotation)),
          },
        ],
      )
    }
    // `Mouseover[expr, over]` shows `expr`, and `over` while the pointer is
    // over it: a `PaneSelectorBox` keyed by the front end's mouse-over state.
    // Its options come before the defaults, which are always written.
    Expr::FunctionCall { name, args }
      if name == "Mouseover"
        && args.len() >= 2
        && args[2..].iter().all(crate::syntax::is_rule_expr) =>
    {
      let mut parts = vec![
        Expr::List(
          vec![
            rule_expr(id_expr("False"), expr_to_box_form(&args[0])),
            rule_expr(id_expr("True"), expr_to_box_form(&args[1])),
          ]
          .into(),
        ),
        call(
          "Dynamic",
          vec![call("CurrentValue", vec![str_expr("MouseOver")])],
        ),
      ];
      parts.extend(args[2..].iter().cloned());
      parts.push(rule_expr(id_expr("ImageSize"), id_expr("Automatic")));
      parts.push(rule_expr(id_expr("FrameMargins"), Expr::Integer(0)));
      call("PaneSelectorBox", parts)
    }
    // `Button[label, action, opts…]` → `ButtonBox[label-box, opts…]`, the
    // action held in `ButtonFunction :> action`: `ToBoxes[Button[x, r = 1]]`
    // is `ButtonBox["x", ButtonFunction :> (r = 1), Appearance -> Automatic,
    // Evaluator -> Automatic, Method -> "Preemptive"]`.
    Expr::FunctionCall { name, args }
      if name == "Button"
        && !args.is_empty()
        && args.iter().skip(2).all(crate::syntax::is_rule_expr) =>
    {
      button_box(
        expr_to_box_form(&args[0]),
        args.get(1),
        args.as_slice().get(2..).unwrap_or(&[]),
      )
    }
    // `Invisible[expr]` keeps the room `expr` takes but draws nothing: its
    // box is the content's, with `ShowContents -> False`.
    Expr::FunctionCall { name, args }
      if name == "Invisible" && args.len() == 1 =>
    {
      call(
        "StyleBox",
        vec![
          expr_to_box_form(&args[0]),
          rule_expr(id_expr("ShowContents"), bool_expr(false)),
          rule_expr(id_expr("StripOnInput"), bool_expr(false)),
        ],
      )
    }
    // `Defer[expr]` leaves no trace in the boxes.
    Expr::FunctionCall { name, args } if name == "Defer" && args.len() == 1 => {
      expr_to_box_form(&args[0])
    }
    // `HoldForm[expr]` draws as its content but marks the box tree with a
    // `TagBox` naming it, as the TraditionalForm boxes do.
    Expr::FunctionCall { name, args }
      if matches!(name.as_str(), "HoldForm" | "HoldCompleteForm")
        && args.len() == 1 =>
    {
      call("TagBox", vec![expr_to_box_form(&args[0]), id_expr(name)])
    }
    // `PolynomialForm[p, opts]` sets `p` in standard order unless
    // `TraditionalOrder -> True` asks for the descending one, tagged with
    // the wrapper: `TagBox[…, PolynomialForm[#1, TraditionalOrder -> True] &]`.
    Expr::FunctionCall { name, args }
      if name == "PolynomialForm"
        && !args.is_empty()
        && args[1..].iter().all(|a| matches!(a, Expr::Rule { .. })) =>
    {
      let body = match polynomial_form_order(&args[1..]) {
        Some(true) => tf_descending_sum(&args[0]).map_or_else(
          || expr_to_box_form(&args[0]),
          |sum| expr_to_box_form(&sum),
        ),
        _ => expr_to_box_form(&args[0]),
      };
      call("TagBox", vec![body, polynomial_form_tag(&args[1..])])
    }
    // StandardForm[expr] / TraditionalForm[expr]:
    //   TagBox[FormBox[<inner-box>, <form>], <form>, Editable -> True]
    // The inner content uses [/] brackets in StandardForm and
    // (/) parentheses in TraditionalForm for function calls.
    // Arguments of `TraditionalForm` after the first are ignored.
    Expr::FunctionCall { name, args }
      if (name == "StandardForm" && args.len() == 1)
        || (name == "TraditionalForm" && !args.is_empty()) =>
    {
      // These boxes are what `ToBoxes`/`MakeBoxes` hand back, so they take
      // the box-text shapes wolframscript writes (`TemplateBox[…,
      // "RowDefault"]` for a `Row`), not those of Woxi's own renderers.
      let inner_box = if name == "TraditionalForm" {
        expr_to_box_form_traditional_text(&args[0])
      } else {
        expr_to_box_form(&args[0])
      };
      let tag = vec![
        call("FormBox", vec![inner_box, Expr::Identifier(name.clone())]),
        Expr::Identifier(name.clone()),
        rule_expr(id_expr("Editable"), bool_expr(true)),
      ];
      call("TagBox", tag)
    }
    // Format[expr] / Format[expr, form] → wolframscript boxes
    // these as
    //   TagBox[FormBox[<inner-box>, <form>], <tag>]
    // where <form> defaults to StandardForm and <tag> is the
    // bare symbol `Format` for the 1-arg form, or `#1 &` for the
    // 2-arg form. Only StandardForm and TraditionalForm route
    // through this branch; OutputForm/InputForm/FullForm in the
    // form-slot fall through to the surrounding handlers.
    Expr::FunctionCall { name, args }
      if name == "Format"
        && (args.len() == 1
          || (args.len() == 2
            && matches!(
              &args[1],
              Expr::Identifier(s)
                if s == "StandardForm" || s == "TraditionalForm"
            ))) =>
    {
      let form_name = if args.len() == 2 {
        if let Expr::Identifier(s) = &args[1] {
          s.clone()
        } else {
          "StandardForm".to_string()
        }
      } else {
        "StandardForm".to_string()
      };
      let inner_box = expr_to_box_form(&args[0]);
      let form_box =
        call("FormBox", vec![inner_box, Expr::Identifier(form_name)]);
      let tag = if args.len() == 1 {
        id_expr("Format")
      } else {
        // `#1 &` — an anonymous Function with body Slot(1).
        Expr::Function {
          body: Box::new(Expr::Slot(1)),
        }
      };
      call("TagBox", vec![form_box, tag])
    }
    // CForm/TeXForm/FortranForm: wolframscript wraps the
    // converted text in
    //   InterpretationBox["<text>", <Form>[<orig>],
    //     Editable -> True, AutoDelete -> True]
    // so the rendered string keeps a reference back to the
    // original expression. Match that shape.
    Expr::FunctionCall { name, args }
      if (name == "CForm" || name == "TeXForm" || name == "FortranForm")
        && args.len() == 1 =>
    {
      let text = match name.as_str() {
        "CForm" => crate::functions::string_ast::expr_to_c(&args[0]),
        "TeXForm" => crate::functions::string_ast::expr_to_tex(&args[0]),
        "FortranForm" => {
          crate::functions::string_ast::expr_to_fortran(&args[0])
        }
        _ => unreachable!(),
      };
      // wolframscript bakes one set of quotes into the String
      // content so the rendered text reads `"a-b"` (with quotes)
      // when Woxi's top-level output strips outer String quotes.
      let quoted_text = format!("\"{text}\"");
      let interpretation = vec![
        Expr::String(quoted_text),
        Expr::FunctionCall {
          name: name.clone(),
          args: vec![args[0].clone()].into(),
        },
        rule_expr(id_expr("Editable"), bool_expr(true)),
        rule_expr(id_expr("AutoDelete"), bool_expr(true)),
      ];
      call("InterpretationBox", interpretation)
    }
    // Color specs render via a TemplateBox swatch wrapper:
    //   RGBColor[r, g, b]      → TemplateBox[<|color -> RGBColor[…]|>, RGBColorSwatchTemplate]
    //   GrayLevel[g], Hue[…], CMYKColor[…], XYZColor[…] follow the same
    //   shape but with `<Name>ColorSwatchTemplate` when the head name does
    //   not already end in `Color`.
    Expr::FunctionCall { name, args }
      if matches!(
        name.as_str(),
        "RGBColor" | "Hue" | "GrayLevel" | "CMYKColor" | "XYZColor"
      ) && !args.is_empty() =>
    {
      let template = if name.ends_with("Color") {
        format!("{name}SwatchTemplate")
      } else {
        format!("{name}ColorSwatchTemplate")
      };
      let assoc = Expr::Association(vec![(str_expr("color"), expr.clone())]);
      call("TemplateBox", vec![assoc, Expr::String(template)])
    }
    // Graphics[...] / Graphics3D[...] get dedicated box wrappers matching
    // Wolfram: Head[ToBoxes[Graphics[...]]] → GraphicsBox. Handles both the
    // unevaluated FunctionCall and the evaluated Expr::Graphics variants.
    // Graphics primitives like Disk/Sphere get converted to box heads too.
    Expr::FunctionCall { name, args }
      if name == "Graphics" || name == "Graphics3D" =>
    {
      let box_head = if name == "Graphics" {
        "GraphicsBox"
      } else {
        "Graphics3DBox"
      };
      call(box_head, args.iter().map(to_graphics_boxes).collect())
    }
    // A rendered picture that remembers the call it was drawn from has
    // that call's boxes, so it typesets as the picture among other boxes
    // (`g^2` draws `g` with a raised 2).
    Expr::Graphics {
      structure: Some(structure),
      ..
    } if matches!(structure.as_ref(), Expr::FunctionCall { name, args }
      if (name == "Graphics" || name == "Graphics3D") && !args.is_empty()) =>
    {
      expr_to_box_form(structure)
    }
    Expr::Graphics { is_3d, .. } => {
      let box_head = if *is_3d {
        "Graphics3DBox"
      } else {
        "GraphicsBox"
      };
      call0(box_head)
    }
    // MakeBoxes[OutputForm[expr], _]: InterpretationBox[PaneBox[<2D
    // string with literal quotes>, BaselinePosition -> Baseline], <2D
    // text>, Editable -> False]. The 2D rendering uses the existing
    // `expr_to_output_form_2d` helper (spaces for `*`, ASCII fractions,
    // etc.) so e.g. `a + b * c // OutputForm // MakeBoxes` produces the
    // same string the test asserts.
    Expr::FunctionCall { name, args }
      if name == "OutputForm" && args.len() == 1 =>
    {
      // Apply any user-defined `Format[head[…]]` rules to the inner
      // expression bottom-up so e.g. `Format[F[x_]] := {...}` causes
      // `OutputForm[G[F[3.002]]]` to render as the formatted form
      // `G[{Formatted f, {3.002}, Standard}]`.
      let formatted_inner = apply_format_recursively(&args[0], "OutputForm");
      // OutputForm strips the precision-tag backtick from
      // precision-tagged BigFloats and trims the decimal
      // representation to its precision digits — e.g.
      // `OutputForm[3.142`3]` renders as `3.14`, not `3.142`3.`.
      // Walk the expression and rewrite BigFloat leaves to plain
      // Reals truncated to their stored precision before
      // rendering.
      let formatted_inner =
        trim_bigfloat_to_precision_for_output(&formatted_inner);
      // Replace held `Graphics[…]` / `Graphics3D[…]` FunctionCalls
      // with their `-Graphics-` / `-Graphics3D-` placeholder text
      // so wolframscript's text rendering of held graphics inside
      // OutputForm matches.
      let formatted_inner = replace_graphics_with_placeholder(&formatted_inner);
      let output_text = crate::syntax::expr_to_output_form_2d(&formatted_inner);
      // wolframscript's MakeBoxes[OutputForm[expr]] stores the
      // rendered text as a String whose content has literal `"`
      // characters at the start and end. When displayed in
      // script-mode (which strips outer String quotes) this
      // reproduces the visible `"a - b"` quoting.
      let quoted_text = format!("\"{output_text}\"");
      let pane = vec![
        Expr::String(quoted_text),
        rule_expr(id_expr("BaselinePosition"), id_expr("Baseline")),
      ];
      call(
        "InterpretationBox",
        vec![
          call("PaneBox", pane),
          // wolframscript's second arg is the wrapped OutputForm
          // expression itself, not the plain text. Graphics/
          // Graphics3D inside should print as their placeholder
          // (`-Graphics-` / `-Graphics3D-`); apply the same
          // substitution we used for the PaneBox text.
          call1("OutputForm", replace_graphics_with_placeholder(&args[0])),
          rule_expr(id_expr("Editable"), bool_expr(false)),
        ],
      )
    }
    // MakeBoxes[InputForm[expr], _]: wolframscript wraps the InputForm
    // string in `InterpretationBox[StyleBox[<input>, ShowStringCharacters
    // -> True, NumberMarks -> True], InputForm[<expr>], Editable -> True,
    // AutoDelete -> True]`. Mirroring that here lets `expr // InputForm //
    // MakeBoxes` round-trip rather than degenerating into the generic
    // `RowBox[{InputForm, [, …, ]}]` form.
    Expr::FunctionCall { name, args }
      if name == "InputForm" && args.len() == 1 =>
    {
      // Apply user-defined `Format[head[…], InputForm]` rules to the
      // inner expression bottom-up so the rendered text reflects the
      // formatted shape (e.g. `Format[F[x_, y_], InputForm] := {…}`
      // turns `InputForm[F[1., "l"]]` into `{"In", GG[…]}` text).
      let formatted_inner = apply_format_recursively(&args[0], "InputForm");
      let inner_str = expr_to_string(&formatted_inner);
      let style = vec![
        Expr::String(inner_str),
        rule_expr(id_expr("ShowStringCharacters"), bool_expr(true)),
        rule_expr(id_expr("NumberMarks"), bool_expr(true)),
      ];
      call(
        "InterpretationBox",
        vec![
          call("StyleBox", style),
          call1("InputForm", args[0].clone()),
          rule_expr(id_expr("Editable"), bool_expr(true)),
          rule_expr(id_expr("AutoDelete"), bool_expr(true)),
        ],
      )
    }
    // Hyperlink[uri] / Hyperlink[label, uri] →
    //   TemplateBox[{<box(label)>, "<uri>"}, "HyperlinkURL"]
    // matching wolframscript's MakeBoxes output. The SVG layout
    // recognizes the HyperlinkURL template and turns the label into a
    // clickable `<a href>` element; consumers that don't (e.g. plain
    // text rendering) fall back gracefully.
    Expr::FunctionCall { name, args }
      if name == "Hyperlink"
        && (args.len() == 1 || args.len() == 2)
        && matches!(
          if args.len() == 1 { &args[0] } else { &args[1] },
          Expr::String(_)
        ) =>
    {
      let (label, uri_str) = if args.len() == 1 {
        let s = match &args[0] {
          Expr::String(s) => s.clone(),
          _ => unreachable!(),
        };
        (Expr::String(s.clone()), s)
      } else {
        let s = match &args[1] {
          Expr::String(s) => s.clone(),
          _ => unreachable!(),
        };
        (args[0].clone(), s)
      };
      let template = vec![
        Expr::List(
          vec![expr_to_box_form(&label), Expr::String(uri_str)].into(),
        ),
        str_expr("HyperlinkURL"),
      ];
      call("TemplateBox", template)
    }
    Expr::FunctionCall { name, args }
      if args.len() == 2 && assignment_operator(name).is_some() =>
    {
      row_box(vec![
        expr_to_box_form(&args[0]),
        Expr::String(assignment_operator(name).unwrap().to_string()),
        expr_to_box_form(&args[1]),
      ])
    }
    // A bracketing head sets its arguments between its two delimiters:
    // `AngleBracket[x, y]` → RowBox[{"〈", RowBox[{x, ",", y}], "〉"}].
    Expr::FunctionCall { name, args }
      if !args.is_empty()
        && crate::syntax::bracket_display_glyphs(name).is_some() =>
    {
      let (open, close) = crate::syntax::bracket_display_glyphs(name).unwrap();
      let inner = if args.len() == 1 {
        expr_to_box_form(&args[0])
      } else {
        let mut inner = Vec::new();
        for (i, arg) in args.iter().enumerate() {
          if i > 0 {
            inner.push(str_expr(","));
          }
          inner.push(expr_to_box_form(arg));
        }
        row_box(inner)
      };
      row_box(vec![str_expr(open), inner, str_expr(close)])
    }
    // General function call f[x, y] → RowBox[{f, "[", RowBox[{x, ",", y}], "]"}]
    Expr::FunctionCall { name, args } => {
      let mut parts = Vec::new();
      parts.push(Expr::String(name.clone()));
      parts.push(str_expr("["));
      if !args.is_empty() {
        if args.len() == 1 {
          parts.push(expr_to_box_form(&args[0]));
        } else {
          let mut inner = Vec::new();
          for (i, arg) in args.iter().enumerate() {
            if i > 0 {
              inner.push(str_expr(","));
            }
            inner.push(expr_to_box_form(arg));
          }
          parts.push(row_box(inner));
        }
      }
      parts.push(str_expr("]"));
      row_box(parts)
    }
    // A call with a compound head, `f[a][b]`, boxes its head like any
    // other expression (bracketed when it is an operator expression,
    // `(a + b)[c]`), followed by the bracketed arguments.
    Expr::CurriedCall { func, args } => {
      let mut parts = vec![postfix_template_operand(func), str_expr("[")];
      match args.as_slice() {
        [] => {}
        [arg] => parts.push(expr_to_box_form(arg)),
        args => {
          let mut inner = Vec::new();
          for (i, arg) in args.iter().enumerate() {
            if i > 0 {
              inner.push(str_expr(","));
            }
            inner.push(expr_to_box_form(arg));
          }
          parts.push(row_box(inner));
        }
      }
      parts.push(str_expr("]"));
      row_box(parts)
    }
    // Default: use the string representation
    _ => box_as_output_string(expr),
  }
}

/// Trim every BigFloat leaf in `expr` to its stored precision so
/// the OutputForm rendering drops the trailing backtick precision
/// tag and reports only the significant digits. For example
/// `BigFloat("3.142", 3)` → `Real(3.14)`. Used by
/// `MakeBoxes[OutputForm[…]]` so wolframscript's
/// "OutputForm trims digits up to precision" behavior is honored.
/// Walk the expression replacing `Graphics[…]` and `Graphics3D[…]`
/// FunctionCalls with their `-Graphics-` / `-Graphics3D-` text
/// placeholder. wolframscript's `MakeBoxes[OutputForm[Graphics[…]]]`
/// renders the inner graphics as the placeholder string in both
/// the PaneBox text *and* the second InterpretationBox arg (since
/// Graphics-headed FunctionCalls print as the placeholder).
fn replace_graphics_with_placeholder(expr: &Expr) -> Expr {
  match expr {
    Expr::FunctionCall { name, args } if name == "Graphics" => {
      let _ = args;
      Expr::Raw("-Graphics-".to_string())
    }
    Expr::FunctionCall { name, args } if name == "Graphics3D" => {
      let _ = args;
      Expr::Raw("-Graphics3D-".to_string())
    }
    Expr::FunctionCall { name, args } => Expr::FunctionCall {
      name: name.clone(),
      args: args
        .iter()
        .map(replace_graphics_with_placeholder)
        .collect::<Vec<_>>()
        .into(),
    },
    Expr::List(items) => Expr::List(
      items
        .iter()
        .map(replace_graphics_with_placeholder)
        .collect::<Vec<_>>()
        .into(),
    ),
    other => other.clone(),
  }
}

fn trim_bigfloat_to_precision_for_output(expr: &Expr) -> Expr {
  match expr {
    Expr::BigFloat(digits, prec) => {
      // OutputForm shows exactly `prec` significant digits:
      // round when the stored digits exceed it, pad with
      // trailing zeros when they fall short. Examples:
      //   BigFloat("3.142", 3) → "3.14"     (round)
      //   BigFloat("3.14",  5) → "3.1400"   (pad)
      let prec_target = prec.round().max(1.0) as usize;
      let (sign, rest) = if let Some(r) = digits.strip_prefix('-') {
        ("-", r)
      } else {
        ("", digits.as_str())
      };
      // OutputForm uses `Raw` so the rendered text is the exact
      // padded/rounded decimal — bypasses `format_real`'s
      // default trimming.
      Expr::Raw(format!(
        "{sign}{}",
        crate::round_significant(rest, prec_target)
      ))
    }
    Expr::FunctionCall { name, args } => Expr::FunctionCall {
      name: name.clone(),
      args: args
        .iter()
        .map(trim_bigfloat_to_precision_for_output)
        .collect::<Vec<_>>()
        .into(),
    },
    Expr::List(items) => Expr::List(
      items
        .iter()
        .map(trim_bigfloat_to_precision_for_output)
        .collect::<Vec<_>>()
        .into(),
    ),
    other => other.clone(),
  }
}

// ── TraditionalForm typesetting helpers ───────────────────────────────
//
// These build the 2D box tree that the Playground/Studio SVG renderer
// consumes so held mathematical expressions display in conventional
// notation: `∑`/`∫`/`∏` operators with limits, invisible HoldForm, `π`/`∞`
// glyphs, `sin(x)` instead of `Sin[x]`, stacked fractions, radicals, and
// bracketed matrices. Only the *display* shape is produced here — no
// evaluation happens.

fn tf_string(s: &str) -> Expr {
  str_expr(s)
}

fn tf_row(items: Vec<Expr>) -> Expr {
  if items.len() == 1 {
    return items.into_iter().next().unwrap();
  }
  row_box(items)
}

/// A comma-separated sequence — call arguments, list elements, derivative
/// orders — boxed as one row of its own, the way WL nests it:
/// `g[x, y]` is `RowBox[{"g", "(", RowBox[{"x", ",", "y"}], ")"}]`, not a
/// single flat row. A lone item is its own box.
fn tf_comma_seq(items: impl IntoIterator<Item = Expr>) -> Option<Expr> {
  let mut parts: Vec<Expr> = Vec::new();
  for item in items {
    if !parts.is_empty() {
      parts.push(tf_string(","));
    }
    parts.push(item);
  }
  (!parts.is_empty()).then(|| tf_row(parts))
}

/// `open` + the comma-separated `items` + `close`, as one row.
fn tf_enclosed(
  open: &str,
  items: impl IntoIterator<Item = Expr>,
  close: &str,
) -> Expr {
  let mut parts = vec![tf_string(open)];
  parts.extend(tf_comma_seq(items));
  parts.push(tf_string(close));
  tf_row(parts)
}

fn tf_box(name: &str, args: Vec<Expr>) -> Expr {
  call(name, args)
}

/// `Piecewise[{{v1, c1}, …}, default]`: Wolfram's box — a `\[Piecewise]`
/// brace beside a left-aligned grid of value/condition rows, the default
/// (when given) in a last row conditioned on `True`.
fn tf_piecewise(args: &[Expr]) -> Expr {
  use crate::helpers::rule_expr;
  let sym = |s: &str| Expr::Identifier(s.to_string());
  let list = |v: Vec<Expr>| Expr::List(v.into());
  let Expr::List(cases) = &args[0] else {
    unreachable!("guarded by the match arm")
  };
  let mut rows: Vec<Expr> = cases
    .iter()
    .filter_map(|c| match c {
      Expr::List(vc) => Some(list(vec![tf(&vc[0]), tf(&vc[1])])),
      _ => None,
    })
    .collect();
  // A given default is a `True` row of its own — except an exact `0`
  // under two or more cases, which Wolfram leaves implicit (a single
  // case keeps its `0` row, and an inexact `0.` is always shown).
  let implicit_zero =
    rows.len() >= 2 && matches!(args.get(1), Some(Expr::Integer(0)));
  if let Some(default) = args.get(1).filter(|_| !implicit_zero) {
    rows.push(list(vec![
      tf(default),
      tf_box(
        "TagBox",
        vec![
          tf_string("True"),
          tf_string("PiecewiseDefault"),
          rule_expr(sym("AutoDelete"), sym("True")),
        ],
      ),
    ]));
  }
  let left = || rule_expr(sym("ColumnAlignments"), list(vec![sym("Left")]));
  let inner = tf_box(
    "GridBox",
    vec![
      list(rows),
      left(),
      rule_expr(sym("ColumnSpacings"), Expr::Real(1.2)),
      rule_expr(sym("ColumnWidths"), sym("Automatic")),
      rule_expr(
        sym("AllowedDimensions"),
        list(vec![Expr::Integer(2), sym("Automatic")]),
      ),
      rule_expr(sym("Selectable"), sym("True")),
      rule_expr(sym("Editable"), sym("True")),
    ],
  );
  let outer = tf_box(
    "GridBox",
    vec![
      list(vec![list(vec![tf_string("\u{F361}"), inner])]),
      left(),
      rule_expr(sym("ColumnSpacings"), Expr::Real(0.5)),
      rule_expr(sym("ColumnWidths"), sym("Automatic")),
    ],
  );
  tf_box(
    "TagBox",
    vec![
      outer,
      tf_string("Piecewise"),
      rule_expr(sym("SyntaxForm"), sym("Equal")),
      rule_expr(sym("SelectWithContents"), sym("True")),
      rule_expr(sym("StripWrapperBoxes"), sym("True")),
      rule_expr(sym("Selectable"), sym("False")),
      rule_expr(sym("Editable"), sym("False")),
      rule_expr(sym("DeleteWithContents"), sym("True")),
    ],
  )
}

/// Thin space used between implicitly-multiplied factors (`2 a`, `n x`).
/// The SVG text renderer draws a standalone U+2009 as a narrow gap.
fn tf_thin_space() -> Expr {
  // Box text spells the gap as a plain space, the way wolframscript writes
  // it; Woxi's own renderers draw a standalone U+2009 as the narrow gap.
  if TF_BOX_TEXT.get() {
    tf_string(" ")
  } else {
    str_expr("\u{2009}")
  }
}

fn tf_parens(inner: Expr) -> Expr {
  tf_row(vec![tf_string("("), inner, tf_string(")")])
}

/// The boxes of an item that is *displayed* rather than printed: a string
/// contributes its own text, without the quotes a literal would carry.
fn tf_display(expr: &Expr) -> Expr {
  match expr {
    Expr::String(_) if TF_QUOTED_DISPLAY.get() => tf(expr),
    Expr::String(s) => tf_string(s),
    other => tf(other),
  }
}

/// Map a symbol/constant name to its TraditionalForm glyph. Greek letters
/// entered as `\[Mu]` etc. already arrive as their Unicode character, so
/// only the named mathematical constants need translating here.
/// Symbols TraditionalForm writes as a glyph, paired with that glyph. The
/// first symbol listed for a glyph is the one it reads back as.
const TF_SYMBOL_GLYPHS: &[(&str, &str)] = &[
  ("Pi", "\u{03C0}"),       // π
  ("Infinity", "\u{221E}"), // ∞
  ("E", "\u{2147}"),        // ⅇ
  ("ExponentialE", "\u{2147}"),
  ("I", "\u{2148}"), // ⅈ
  ("ImaginaryI", "\u{2148}"),
  ("Degree", "\u{00B0}"),          // °
  ("EulerGamma", "\u{03B3}"),      // γ
  ("GoldenRatio", "\u{03D5}"),     // ϕ
  ("ComplexInfinity", "\u{221E}"), // ∞
];

/// The private-use characters wolframscript spells `ⅆ`/`ⅇ`/`ⅈ` with in box
/// text (`\[DifferentialD]`, `\[ExponentialE]`, `\[ImaginaryI]`), paired
/// with the Unicode letters Woxi's own renderers draw.
const TF_TEXT_GLYPHS: &[(&str, &str)] = &[
  ("\u{2146}", "\u{F74C}"), // ⅆ
  ("\u{2147}", "\u{F74D}"), // ⅇ
  ("\u{2148}", "\u{F74E}"), // ⅈ
];

/// Boxes made for Woxi's renderers with the letters of `TF_TEXT_GLYPHS`
/// spelled the way wolframscript does.
fn with_text_glyphs(boxes: &Expr) -> Expr {
  match boxes {
    Expr::String(s) => TF_TEXT_GLYPHS
      .iter()
      .find(|(glyph, _)| glyph == s)
      .map_or_else(|| boxes.clone(), |(_, text)| tf_string(text)),
    Expr::List(_) | Expr::FunctionCall { .. } => {
      crate::syntax::map_children(boxes, &with_text_glyphs)
    }
    _ => boxes.clone(),
  }
}

fn tf_symbol(name: &str) -> String {
  let glyph = tf_render_symbol(name);
  if TF_BOX_TEXT.get()
    && let Some((_, text)) = TF_TEXT_GLYPHS.iter().find(|(g, _)| *g == glyph)
  {
    return text.to_string();
  }
  glyph
}

fn tf_render_symbol(name: &str) -> String {
  TF_SYMBOL_GLYPHS
    .iter()
    .find(|(symbol, _)| *symbol == name)
    .map_or(name, |(_, glyph)| glyph)
    .to_string()
}

/// Well-known functions TraditionalForm writes under a (roman) display
/// name, paired with that name. The first function listed for a
/// name is the one it reads back as.
const TF_FUNCTION_NAMES: &[(&str, &str)] = &[
  ("Sin", "sin"),
  ("Cos", "cos"),
  ("Tan", "tan"),
  ("Cot", "cot"),
  ("Sec", "sec"),
  ("Csc", "csc"),
  ("Sinh", "sinh"),
  ("Cosh", "cosh"),
  ("Tanh", "tanh"),
  ("Coth", "coth"),
  ("Sech", "sech"),
  ("Csch", "csch"),
  ("Sinc", "sinc"),
  ("ArcSin", "arcsin"),
  ("ArcCos", "arccos"),
  ("ArcTan", "arctan"),
  ("Log", "log"),
  ("Log10", "log"),
  // A held `Exp[x]` is `exp(x)`; the evaluated `E^x` is a superscript.
  ("Exp", "exp"),
  ("Ln", "ln"),
  ("Max", "max"),
  ("Min", "min"),
  ("Sign", "sgn"),
  ("Mod", "mod"),
  ("Gcd", "gcd"),
  ("Lcm", "lcm"),
  ("Arg", "arg"),
  ("Erf", "erf"),
  ("Erfc", "erfc"),
  ("Haversine", "hav"),
  ("Gudermannian", "gd"),
  ("Residue", "res"),
  ("Gamma", "\u{0393}"),   // Γ
  ("Zeta", "\u{03B6}"),    // ζ
  ("PrimePi", "\u{03C0}"), // π
  // Integral functions and Airy functions keep their (mixed-case roman)
  // abbreviations: `CosIntegral[x]` is Ci(x), `AiryAi[x]` Ai(x).
  ("SinIntegral", "Si"),
  ("CosIntegral", "Ci"),
  ("SinhIntegral", "Shi"),
  ("CoshIntegral", "Chi"),
  ("ExpIntegralEi", "Ei"),
  ("LogIntegral", "li"),
  ("AiryAi", "Ai"),
  ("AiryBi", "Bi"),
];

/// Functions TraditionalForm writes under a name that does not read back
/// as the function: `FresnelS[x]` is S(x), but the text `S(x)` is the
/// symbol `S` applied to `x`, and the Greek letters of a FrontEnd template
/// (`TemplateBox[{x}, "HeavisideThetaSeq"]` shows as θ(x)) typed in a
/// notebook are a function `θ` of `t`, not a step.
const TF_WRITE_ONLY_FUNCTION_NAMES: &[(&str, &str)] = &[
  ("FresnelS", "S"),
  ("FresnelC", "C"),
  ("HeavisideTheta", "\u{03B8}"), // θ
  ("UnitStep", "\u{03B8}"),       // θ
  ("DiracDelta", "\u{03B4}"),     // δ
];

/// TraditionalForm display name for a well-known function (lowercase roman),
/// or `None` if the head should be shown verbatim.
pub(crate) fn tf_known_func(name: &str) -> Option<&'static str> {
  TF_FUNCTION_NAMES
    .iter()
    .chain(TF_WRITE_ONLY_FUNCTION_NAMES)
    .find(|(function, _)| *function == name)
    .map(|(_, display)| *display)
}

/// Whether TraditionalForm writes the call `expr` of a built-in function in
/// a notation of its own that sets on one line of text — rows and scripts,
/// as in pₙ for `Prime[n]`, ⌊x⌋ for `Floor[x]` and J₂(x) for
/// `BesselJ[2, x]` — rather than as its head applied to the arguments in
/// brackets (`Hue[n]`). An operator-only head (`RightArrow`) and a notation
/// that stacks its parts (`Binomial[n, k]`) are no such call.
pub(crate) fn tf_has_inline_notation(expr: &Expr) -> bool {
  fn sets_on_one_line(boxes: &Expr) -> bool {
    match boxes {
      Expr::String(_) => true,
      Expr::List(items) => items.iter().all(sets_on_one_line),
      Expr::FunctionCall { name, args } => {
        matches!(
          name.as_str(),
          "RowBox" | "SubscriptBox" | "SuperscriptBox" | "SubsuperscriptBox"
        ) && args.iter().all(sets_on_one_line)
          // The FrontEnd's postfix-mark templates (z*, mᵀ, m†).
          || name == "TemplateBox"
            && matches!(
              args.get(1),
              Some(Expr::String(t) | Expr::Identifier(t))
                if matches!(
                  t.as_str(),
                  "Conjugate" | "Transpose" | "ConjugateTranspose"
                )
            )
            && args.first().is_some_and(sets_on_one_line)
      }
      _ => false,
    }
  }
  let Expr::FunctionCall { name, args } = expr else {
    return false;
  };
  if args.is_empty()
    || !crate::evaluator::functions::is_builtin_symbol(name)
    || crate::syntax::inert_infix_char(name).is_some()
  {
    return false;
  }
  let boxes = tf(expr);
  !boxes_apply_head(&boxes, name) && sets_on_one_line(&boxes)
}

/// Whether the TraditionalForm boxes of a call of `name` write the head
/// itself applied to the arguments in brackets (`Re(z)`, `Hue[x]`).
fn boxes_apply_head(boxes: &Expr, name: &str) -> bool {
  matches!(boxes, Expr::FunctionCall { name: row, args: row_args }
  if row == "RowBox"
    && matches!(row_args.first(), Some(Expr::List(items))
      if matches!(
        (items.first(), items.get(1)),
        (Some(Expr::String(head)), Some(Expr::String(open)))
          if head == name && (open == "[" || open == "(")
      )))
}

/// Whether TraditionalForm writes the call `expr` as its head applied to
/// the arguments in round brackets, as for a numeric built-in without a
/// display name or notation of its own (`Re[z]` is Re(z)).
pub(crate) fn tf_applies_head_in_parens(expr: &Expr) -> bool {
  let Expr::FunctionCall { name, args } = expr else {
    return false;
  };
  if args.is_empty() {
    return false;
  }
  let boxes = tf(expr);
  boxes_apply_head(&boxes, name)
    && matches!(&boxes, Expr::FunctionCall { args: row_args, .. }
      if matches!(row_args.first(), Some(Expr::List(items))
        if matches!(items.get(1), Some(Expr::String(open)) if open == "(")))
}

/// Read TraditionalForm boxes back into the StandardForm boxes of the same
/// expression — what wolframscript does with a `FormBox[…, TraditionalForm]`
/// escape: a symbol applied in round brackets, `RowBox[{"f", "(", "t",
/// ")"}]`, is the call `f[t]`, a display name is its function (`sin(x)` is
/// `Sin[x]`) and a constant's glyph is the constant (`π` is `Pi`).
pub fn traditional_boxes_to_standard(boxes: &Expr) -> Expr {
  match boxes {
    Expr::String(s) => {
      let glyph = TF_TEXT_GLYPHS
        .iter()
        .find(|(_, text)| text == s)
        .map_or(s.as_str(), |(glyph, _)| glyph);
      match TF_SYMBOL_GLYPHS.iter().find(|(_, g)| *g == glyph) {
        Some((symbol, _)) => str_expr(symbol),
        None => boxes.clone(),
      }
    }
    Expr::List(items) => {
      Expr::List(items.iter().map(traditional_boxes_to_standard).collect())
    }
    // `TemplateBox[{m, n}, "Mod"]` reads as the row `m mod n` below.
    Expr::FunctionCall { name, args }
      if name == "TemplateBox"
        && matches!(args.get(1), Some(Expr::String(t)) if t == "Mod")
        && let Some(row) =
          crate::functions::graphics::script_template_box(boxes) =>
    {
      traditional_boxes_to_standard(&row)
    }
    Expr::FunctionCall { name, args } => {
      let args: Vec<Expr> =
        args.iter().map(traditional_boxes_to_standard).collect();
      if name == "RowBox"
        && let [Expr::List(items)] = &args[..]
        && let [
          Expr::String(head),
          Expr::String(open),
          arg,
          Expr::String(close),
        ] = &items[..]
        && open == "("
        && close == ")"
        && tf_is_symbol_token(head)
      {
        let head = TF_FUNCTION_NAMES
          .iter()
          .find(|(_, display)| display == head)
          .map_or(head.as_str(), |(function, _)| function);
        return row_box(vec![
          str_expr(head),
          tf_string("["),
          arg.clone(),
          tf_string("]"),
        ]);
      }
      // `tan⁻¹(x)` is the inverse function applied: `ArcTan[x]`.
      if name == "RowBox"
        && let [Expr::List(items)] = &args[..]
        && let [
          Expr::FunctionCall {
            name: script,
            args: script_args,
          },
          Expr::String(open),
          arg,
          Expr::String(close),
        ] = &items[..]
        && script == "SuperscriptBox"
        && open == "("
        && close == ")"
        && let [Expr::String(base), exponent] = &script_args[..]
        && matches!(exponent, Expr::FunctionCall { name: r, args: ra }
          if r == "RowBox" && matches!(&ra[..], [Expr::List(e)]
            if matches!(&e[..], [Expr::String(m), Expr::String(one)]
              if m == "-" && one == "1")))
        && matches!(
          base.as_str(),
          "sin"
            | "cos"
            | "tan"
            | "cot"
            | "sec"
            | "csc"
            | "sinh"
            | "cosh"
            | "tanh"
            | "coth"
            | "sech"
            | "csch"
        )
      {
        let mut chars = base.chars();
        let head = match chars.next() {
          Some(first) => {
            format!("Arc{}{}", first.to_ascii_uppercase(), chars.as_str())
          }
          None => String::new(),
        };
        return row_box(vec![
          str_expr(&head),
          tf_string("["),
          arg.clone(),
          tf_string("]"),
        ]);
      }
      // The infix `m mod n` is the call `Mod[m, n]`; parentheses around an
      // operand only grouped it.
      if name == "RowBox"
        && let [Expr::List(items)] = &args[..]
        && let [m, Expr::String(op), n] = &items[..]
        && op == "mod"
      {
        let ungroup = |e: &Expr| match e {
          Expr::FunctionCall { name, args } if name == "RowBox" => {
            match &args[..] {
              [Expr::List(inner)] => match &inner[..] {
                [Expr::String(open), body, Expr::String(close)]
                  if open == "(" && close == ")" =>
                {
                  body.clone()
                }
                _ => e.clone(),
              },
              _ => e.clone(),
            }
          }
          _ => e.clone(),
        };
        return row_box(vec![
          str_expr("Mod"),
          tf_string("["),
          row_box(vec![ungroup(m), tf_string(","), ungroup(n)]),
          tf_string("]"),
        ]);
      }
      // TraditionalForm writes an equation with a bare `=`, and reads that
      // token back as `==` (a `Set` would assign instead of typeset).
      if name == "RowBox"
        && let [Expr::List(items)] = &args[..]
      {
        let items: Vec<Expr> = items
          .iter()
          .map(|item| match item {
            Expr::String(s) if s == "=" => str_expr("=="),
            other => other.clone(),
          })
          .collect();
        return row_box(items);
      }
      call(name, args)
    }
    _ => boxes.clone(),
  }
}

/// `StripOnInput -> …`, as a rule node or a `Rule[…]` call.
fn is_strip_on_input_rule(e: &Expr) -> bool {
  match e {
    Expr::Rule { pattern, .. } => {
      matches!(pattern.as_ref(), Expr::Identifier(n) if n == "StripOnInput")
    }
    Expr::FunctionCall { name, args } if name == "Rule" && args.len() == 2 => {
      matches!(&args[0], Expr::Identifier(n) if n == "StripOnInput")
    }
    _ => false,
  }
}

/// A `StyleBox` marked `StripOnInput -> False` keeps its styling when read
/// as input — wolframscript reads it back as the `Style[…]` it was typeset
/// from — so rewrite it as the StandardForm boxes of that call, directives
/// and options written out as source. Other boxes are left as they are.
pub fn unstripped_style_boxes_to_standard(boxes: &Expr) -> Expr {
  let is_keep_option = |e: &Expr| {
    let (lhs, rhs) = match e {
      Expr::Rule {
        pattern,
        replacement,
      } => (pattern.as_ref(), replacement.as_ref()),
      Expr::FunctionCall { name, args }
        if name == "Rule" && args.len() == 2 =>
      {
        (&args[0], &args[1])
      }
      _ => return false,
    };
    matches!(lhs, Expr::Identifier(n) if n == "StripOnInput")
      && matches!(rhs, Expr::Identifier(v) if v == "False")
  };
  match boxes {
    Expr::List(items) => Expr::List(
      items
        .iter()
        .map(unstripped_style_boxes_to_standard)
        .collect(),
    ),
    Expr::FunctionCall { name, args } => {
      let args: Vec<Expr> = args
        .iter()
        .map(unstripped_style_boxes_to_standard)
        .collect();
      if name == "StyleBox"
        && args.len() >= 2
        && args.iter().any(is_keep_option)
      {
        let mut parts = vec![args[0].clone()];
        for directive in args[1..].iter().filter(|a| !is_keep_option(a)) {
          parts.push(tf_string(","));
          parts
            .push(Expr::String(crate::syntax::expr_to_input_form(directive)));
        }
        return row_box(vec![
          tf_string("Style"),
          tf_string("["),
          row_box(parts),
          tf_string("]"),
        ]);
      }
      call(name, args)
    }
    _ => boxes.clone(),
  }
}

/// Is this box token a symbol name (`f`, `ψ`, `` a`b ``, `$x`)?
fn tf_is_symbol_token(token: &str) -> bool {
  let mut chars = token.chars();
  chars.next().is_some_and(|c| c.is_alphabetic() || c == '$')
    && chars.all(|c| c.is_alphanumeric() || matches!(c, '$' | '`'))
}

/// TraditionalForm data for a special function that is written with its
/// order as a subscript and its remaining indices as a superscript:
/// `BesselJ[n, x]` → `Jₙ(x)`, `LegendreP[n, m, x]` → `Pₙᵐ(x)`,
/// `JacobiP[n, a, b, x]` → `Pₙ⁽ᵃ˒ᵇ⁾(x)`.
///
/// Returns the display letter, for the Hankel-style families whose
/// superscript is part of the name rather than an argument that fixed
/// superscript, and the number of trailing arguments that are the
/// function's variables (every earlier one is an index). `arity` is the
/// full argument count.
fn tf_indexed_special(
  name: &str,
  arity: usize,
) -> Option<(&'static str, Option<&'static str>, usize)> {
  // Two indices and two angles: SphericalHarmonicY[l, m, θ, ϕ] → Yₗᵐ(θ, ϕ).
  if name == "SphericalHarmonicY" && arity == 4 {
    return Some(("Y", None, 2));
  }
  let entry: (&'static str, Option<&'static str>, &[usize]) = match name {
    "BesselJ" => ("J", None, &[2]),
    "BesselY" => ("Y", None, &[2]),
    "BesselI" => ("I", None, &[2]),
    "BesselK" => ("K", None, &[2]),
    "HankelH1" => ("H", Some("(1)"), &[2]),
    "HankelH2" => ("H", Some("(2)"), &[2]),
    "SphericalBesselJ" => ("j", None, &[2]),
    "SphericalBesselY" => ("y", None, &[2]),
    "SphericalHankelH1" => ("h", Some("(1)"), &[2]),
    "SphericalHankelH2" => ("h", Some("(2)"), &[2]),
    "LegendreP" => ("P", None, &[2, 3]),
    "LegendreQ" => ("Q", None, &[2, 3]),
    "LaguerreL" => ("L", None, &[2, 3]),
    "HermiteH" => ("H", None, &[2]),
    "ChebyshevT" => ("T", None, &[2]),
    "ChebyshevU" => ("U", None, &[2]),
    "GegenbauerC" => ("C", None, &[3]),
    "ZernikeR" => ("R", None, &[3]),
    "JacobiP" => ("P", None, &[4]),
    // The polynomial generalizations of the number sequences below.
    "BernoulliB" | "BellB" => ("B", None, &[2]),
    "EulerE" => ("E", None, &[2]),
    "Fibonacci" => ("F", None, &[2]),
    "LucasL" => ("L", None, &[2]),
    _ => return None,
  };
  entry.2.contains(&arity).then_some((entry.0, entry.1, 1))
}

/// Build `letterₙ^sup(x)` for an indexed special function. All but the last
/// `n_vars` arguments are indices: the first becomes the subscript, any
/// further ones the superscript (parenthesized and comma-separated when
/// there is more than one, as in `Pₙ⁽ᵃ˒ᵇ⁾(x)`). Several variables are
/// listed comma-separated inside the parentheses, as in `Yₗᵐ(θ, ϕ)`.
fn tf_indexed_call(
  letter: &str,
  fixed_sup: Option<&str>,
  n_vars: usize,
  args: &[Expr],
) -> Expr {
  let (indices, vars) = args.split_at(args.len() - n_vars);
  let sup = match fixed_sup {
    Some(s) => Some(tf_string(s)),
    None => match &indices[1..] {
      [] => None,
      [single] => Some(tf(single)),
      many => Some(tf_enclosed("(", many.iter().map(tf), ")")),
    },
  };
  let head = match sup {
    Some(sup) => tf_box(
      "SubsuperscriptBox",
      vec![tf_string(letter), tf(&indices[0]), sup],
    ),
    None => tf_box("SubscriptBox", vec![tf_string(letter), tf(&indices[0])]),
  };
  let var = match vars {
    [single] => tf(single),
    many => tf_comma_seq(many.iter().map(tf)).unwrap(),
  };
  tf_row(vec![head, tf_string("("), var, tf_string(")")])
}

/// True for a trig/hyperbolic function whose power is written on the name
/// (`sin²(x)`) rather than around the whole call.
fn tf_is_trig(name: &str) -> bool {
  matches!(
    name,
    "Sin" | "Cos" | "Tan" | "Cot" | "Sec" | "Csc" | "Sinh" | "Cosh" | "Tanh"
  )
}

/// Whether a List is a matrix (a non-empty list whose every element is a
/// list of equal length ≥ 1).
/// `TransformationFunction[m]` typesets as its head applied to the
/// parenthesized augmented matrix `m`, with dividers setting off the last
/// row and column (the translation part) the way a notebook draws it.
/// `None` when the argument is no matrix.
fn transformation_function_boxes(
  args: &[Expr],
  cell: fn(&Expr) -> Expr,
) -> Option<Expr> {
  use crate::helpers::rule_expr;
  let sym = |s: &str| Expr::Identifier(s.to_string());
  let [Expr::List(rows)] = args else {
    return None;
  };
  if !tf_is_matrix(rows) {
    return None;
  }
  let grid_rows: Vec<Expr> = rows
    .iter()
    .map(|row| match row {
      Expr::List(cells) => {
        Expr::List(cells.iter().map(cell).collect::<Vec<_>>().into())
      }
      other => Expr::List(vec![cell(other)].into()),
    })
    .collect();
  let no_lines =
    || Expr::List(vec![Expr::List(vec![sym("False")].into())].into());
  let before_last =
    || Expr::List(vec![rule_expr(Expr::Integer(-2), sym("True"))].into());
  let dividers = Expr::List(
    vec![
      rule_expr(tf_string("Columns"), no_lines()),
      rule_expr(tf_string("ColumnsIndexed"), before_last()),
      rule_expr(tf_string("Rows"), no_lines()),
      rule_expr(tf_string("RowsIndexed"), before_last()),
    ]
    .into(),
  );
  let automatic =
    || Expr::List(vec![Expr::List(vec![sym("Automatic")].into())].into());
  let item_size = Expr::List(
    vec![
      rule_expr(tf_string("Columns"), automatic()),
      rule_expr(tf_string("Rows"), automatic()),
    ]
    .into(),
  );
  // The grid is tagged with the identity function, `#1 &`, as a notebook
  // writes it.
  let grid = tf_box(
    "TagBox",
    vec![
      tf_box(
        "GridBox",
        vec![
          Expr::List(grid_rows.into()),
          rule_expr(sym("AutoDelete"), sym("False")),
          rule_expr(sym("GridBoxDividers"), dividers),
          rule_expr(sym("GridBoxItemSize"), item_size),
        ],
      ),
      Expr::Function {
        body: Box::new(Expr::Slot(1)),
      },
    ],
  );
  Some(tf_row(vec![
    tf_string("TransformationFunction"),
    tf_string("["),
    tf_row(vec![tf_string("("), grid, tf_string(")")]),
    tf_string("]"),
  ]))
}

fn tf_is_matrix(items: &[Expr]) -> bool {
  if items.is_empty() {
    return false;
  }
  let mut cols = None;
  for it in items {
    match it {
      Expr::List(row) if !row.is_empty() => {
        if *cols.get_or_insert(row.len()) != row.len() {
          return false;
        }
      }
      _ => return false,
    }
  }
  true
}

/// True if `expr` is the literal integer 0 (used to strip the spurious
/// `0 -` the parser emits for a leading unary minus like `-x`).
fn tf_is_zero(expr: &Expr) -> bool {
  matches!(expr, Expr::Integer(0))
}

/// Collect the signed terms of an additive expression, flattening nested
/// Plus/Minus and unary minus and dropping literal `0` terms. Each entry is
/// `(is_negative, term)`.
fn tf_flatten_additive(expr: &Expr, neg: bool, out: &mut Vec<(bool, Expr)>) {
  match expr {
    Expr::BinaryOp {
      op: BinaryOperator::Plus,
      left,
      right,
    } => {
      tf_flatten_additive(left, neg, out);
      tf_flatten_additive(right, neg, out);
    }
    Expr::BinaryOp {
      op: BinaryOperator::Minus,
      left,
      right,
    } => {
      tf_flatten_additive(left, neg, out);
      tf_flatten_additive(right, !neg, out);
    }
    Expr::UnaryOp {
      op: UnaryOperator::Minus,
      operand,
    } => tf_flatten_additive(operand, !neg, out),
    Expr::FunctionCall { name, args } if name == "Plus" => {
      // A complex number inside a larger sum is one term, set in
      // parentheses (`x + (2 + 3 i)`), not two loose ones. Woxi keeps its
      // parts apart in the sum (`Plus[2, 3 I, x]`), so they are merged
      // first, as FullForm shows them (a held sum keeps what was written).
      let merged = if TF_HELD.get() {
        args.to_vec()
      } else {
        crate::functions::expr_form::merge_complex_terms(args)
      };
      let terms: &[Expr] = if merged.len() > 1 { &merged } else { args };
      for a in terms {
        if merged.len() > 1 && tf_is_complex_with_real_part(a) {
          out.push((neg, a.clone()));
        } else {
          tf_flatten_additive(a, neg, out);
        }
      }
    }
    _ if tf_is_zero(expr) => {}
    _ => out.push((neg, expr.clone())),
  }
}

/// Whether `expr` is a complex number with a nonzero real part, which Woxi
/// stores as its `re + im I` sum.
fn tf_is_complex_with_real_part(expr: &Expr) -> bool {
  use crate::functions::expr_form::{ComplexParts, complex_full_form_parts};
  match complex_full_form_parts(expr) {
    Some(ComplexParts::Exact { re, .. }) => !matches!(re, Expr::Integer(0)),
    Some(ComplexParts::Float { re, .. }) => re != 0.0,
    None => false,
  }
}

/// Flatten a multiplicative expression into its factors.
fn tf_flatten_times(expr: &Expr, out: &mut Vec<Expr>) {
  match expr {
    Expr::BinaryOp {
      op: BinaryOperator::Times,
      left,
      right,
    } => {
      tf_flatten_times(left, out);
      tf_flatten_times(right, out);
    }
    Expr::FunctionCall { name, args } if name == "Times" => {
      for a in args {
        tf_flatten_times(a, out);
      }
    }
    _ => out.push(expr.clone()),
  }
}

/// Does this term need parentheses when placed as a factor in a product or
/// as the base of a power?
fn tf_needs_paren_factor(expr: &Expr) -> bool {
  match expr {
    Expr::BinaryOp {
      op: BinaryOperator::Plus | BinaryOperator::Minus,
      ..
    } => true,
    Expr::UnaryOp {
      op: UnaryOperator::Minus,
      ..
    } => true,
    Expr::Comparison { .. } => true,
    // A held term draws as its content and is bracketed like it.
    Expr::FunctionCall { name, args }
      if matches!(name.as_str(), "HoldForm" | "HoldCompleteForm" | "Defer")
        && args.len() == 1 =>
    {
      tf_needs_paren_factor(&args[0])
    }
    Expr::FunctionCall { name, args } => {
      (name == "Plus" && args.len() >= 2)
        // `a ± b` binds looser than a product: `(a ± b) c`.
        || (matches!(name.as_str(), "PlusMinus" | "MinusPlus")
          && args.len() >= 2)
        || (name == "Times"
          && matches!(args.first(), Some(Expr::Integer(n)) if *n < 0))
    }
    _ => false,
  }
}

/// Is this a sum of terms (`a + b`, `a - b`)?
fn tf_is_additive(expr: &Expr) -> bool {
  matches!(
    expr,
    Expr::BinaryOp {
      op: BinaryOperator::Plus | BinaryOperator::Minus,
      ..
    }
  ) || matches!(expr, Expr::FunctionCall { name, args } if name == "Plus" && args.len() >= 2)
}

/// Is this a large operator — `Sum`, `Product` or `Integrate` — whose
/// operand runs on to the right of its `∑`/`∏`/`∫`? Anything set after it
/// (another factor, an exponent, an outer integral's `ⅆx`) would read as
/// part of that operand, so it is parenthesized there.
fn tf_is_big_operator(expr: &Expr) -> bool {
  matches!(expr, Expr::FunctionCall { name, args }
    if matches!(name.as_str(), "Sum" | "Product" | "Integrate") && args.len() >= 2)
}

fn tf_factor_boxed(expr: &Expr) -> Expr {
  let boxed = tf(expr);
  if tf_needs_paren_factor(expr) {
    tf_parens(boxed)
  } else {
    boxed
  }
}

/// TraditionalForm box of `base^exp`, with trig special-casing (`sin²(x)`)
/// and half-integer exponents rendered as radicals.
fn tf_power(base: &Expr, exp: &Expr) -> Expr {
  if let Some(half) = written_half(exp) {
    return tf_power(base, &half);
  }
  // sin[x]^2 → sin²(x), and so `sin^n(x)`, `log^2(x)`, `exp^n(x)` (a
  // held `Exp[x]^n`).
  if let Expr::FunctionCall { name, args } = base
    && (tf_is_trig(name) || matches!(name.as_str(), "Exp" | "Log"))
    && args.len() == 1
    && (matches!(exp, Expr::Integer(n) if *n > 0)
      || matches!(exp, Expr::Identifier(_)))
  {
    let disp = tf_known_func(name).unwrap_or(name.as_str());
    return tf_row(vec![
      tf_box("SuperscriptBox", vec![tf_string(disp), tf(exp)]),
      tf_string("("),
      tf(&args[0]),
      tf_string(")"),
    ]);
  }
  // x^(1/2) → √x. Only the exact half: a machine-real exponent such as
  // `x^0.5` stays a superscript, as Wolfram sets it.
  let is_half = matches!(exp, Expr::FunctionCall { name, args }
      if name == "Rational" && args.len() == 2
      && matches!(&args[0], Expr::Integer(1))
      && matches!(&args[1], Expr::Integer(2)));
  if is_half {
    return tf_box("SqrtBox", vec![tf(base)]);
  }
  // A negative exponent goes under a fraction bar: `x^-1` sets as `1/x` and
  // `Cos[x]^-3` as `1/cos³(x)`. This is the same reciprocal handling a
  // product already gets (see `tf_reciprocal_factor`), which `Times[a, b^-1]`
  // reaches through `tf_times` — a lone power has to do it here, otherwise
  // `1/x` (parsed as `Power[x, -1]`) would set as `x⁻¹`.
  if let Some(denominator) =
    tf_reciprocal_factor(&pow(base.clone(), exp.clone()))
  {
    return tf_box("FractionBox", vec![tf_string("1"), tf(&denominator)]);
  }
  // `Subscript[p, x]^0` stacks both scripts on the base (`pₓ⁰`) instead of
  // setting the exponent after the subscript.
  if let Expr::FunctionCall { name, args } = base
    && name == "Subscript"
    && args.len() >= 2
  {
    let sub = tf_comma_seq(args[1..].iter().map(tf)).unwrap();
    return tf_box(
      "SubsuperscriptBox",
      vec![tf(&args[0]), sub, tf_exponent(exp)],
    );
  }
  let base_box = if tf_script_needs_parens(base)
    || tf_needs_paren_factor(base)
    || matches!(base, Expr::FunctionCall { name, args } if name == "Exp" && args.len() == 1)
    || tf_is_big_operator(base)
  {
    tf_parens(tf(base))
  } else {
    tf(base)
  };
  tf_box("SuperscriptBox", vec![base_box, tf_exponent(exp)])
}

/// The box of an exponent. A quotient is written on one line there, `x^(a/b)`
/// as `xᵃᐟᵇ`, rather than as a fraction stacked in script size.
fn tf_exponent(exp: &Expr) -> Expr {
  let is_quotient = matches!(exp, Expr::FunctionCall { name, args }
      if name == "Rational" && args.len() == 2)
    || tf_is_product_node(exp);
  if !is_quotient {
    return tf(exp);
  }
  let mut product = TfProduct::default();
  product.collect(exp);
  if product.denominators.is_empty() {
    return tf(exp);
  }
  let group =
    |parts: Vec<Expr>| tf_group_item(parts).unwrap_or(Expr::Integer(1));
  let num = group(product.numerators);
  let den = group(product.denominators);
  let num_box = if tf_is_additive(&num) {
    tf_parens(tf(&num))
  } else {
    tf(&num)
  };
  let den_box = if tf_is_additive(&den) || tf_is_product_node(&den) {
    tf_parens(tf(&den))
  } else {
    tf(&den)
  };
  let mut items = Vec::new();
  if product.negative {
    items.push(tf_string("-"));
  }
  items.extend([num_box, tf_string("/"), den_box]);
  tf_row(items)
}

fn tf_fraction(num: &Expr, den: &Expr) -> Expr {
  tf_box("FractionBox", vec![tf(num), tf(den)])
}

/// TraditionalForm boxes for the derivative `Derivative[orders…][func]`.
///
/// `Derivative` is the head `f'` carries, and a front end never shows that
/// head: a single order sets as prime marks (`f′`, `f″`, `f‴`), a higher or
/// multivariate order as a parenthesized superscript (`f^(4)`, `f^(1,0)`).
/// `None` when `orders` are not all non-negative integers, in which case the
/// caller falls back to the generic `head(args)` rendering.
fn tf_derivative_boxes(orders: &[Expr], func: &Expr) -> Option<Expr> {
  if orders.is_empty() {
    return None;
  }
  // A symbolic order (`Derivative[n][f]`, the general Taylor term) is as
  // good as a number; only a negative number is no derivative to typeset.
  if orders.iter().any(|o| {
    matches!(o, Expr::Integer(n) if *n < 0)
      || matches!(o, Expr::Real(_) | Expr::String(_) | Expr::List(_))
  }) {
    return None;
  }
  // The differentiated function keeps the bracketing it would get as a
  // factor, so `Derivative[1][f + g]` sets as `(f + g)′`.
  let base = if tf_needs_paren_factor(func) {
    tf_parens(tf(func))
  } else {
    tf(func)
  };
  // The first and second derivatives are primed, `f′`, `f″`; any other
  // order is parenthesized, `f⁽³⁾`, `f⁽ⁿ⁾`, `f⁽¹˒⁰⁾`.
  let script = if let [Expr::Integer(n @ 1..=2)] = orders {
    tf_string(&"\u{2032}".repeat(*n as usize))
  } else {
    tf_enclosed("(", orders.iter().map(tf), ")")
  };
  Some(tf_box("SuperscriptBox", vec![base, script]))
}

/// The positive-power form of a factor that belongs under the fraction bar —
/// `b^-1` is `b`, `b^-2` is `b²`, and the `Rational[p, q]` coefficient an
/// evaluated quotient carries contributes `q`. `None` for every other factor,
/// which stays in the numerator.
fn tf_reciprocal_factor(expr: &Expr) -> Option<Expr> {
  let power = |base: &Expr, exp: &Expr| -> Option<Expr> {
    let negated = match exp {
      Expr::Integer(n) if *n < 0 => Expr::Integer(-n),
      Expr::Real(f) if *f < 0.0 => Expr::Real(-f),
      Expr::FunctionCall { name, args }
        if name == "Rational"
          && args.len() == 2
          && matches!(&args[0], Expr::Integer(p) if *p < 0) =>
      {
        let Expr::Integer(p) = &args[0] else {
          return None;
        };
        call("Rational", vec![Expr::Integer(-p), args[1].clone()])
      }
      _ => return None,
    };
    // `b^-1` is just `b` under the bar; anything else keeps its exponent.
    if matches!(negated, Expr::Integer(1)) {
      Some(base.clone())
    } else {
      Some(pow(base.clone(), negated))
    }
  };
  match expr {
    Expr::FunctionCall { name, args } if name == "Power" && args.len() == 2 => {
      power(&args[0], &args[1])
    }
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      left,
      right,
    } => power(left, right),
    _ => None,
  }
}

/// The factors of a product, sorted to either side of its fraction bar,
/// with the sign the product carries in front.
#[derive(Default)]
struct TfProduct {
  negative: bool,
  numerators: Vec<Expr>,
  denominators: Vec<Expr>,
}

/// Is `expr` a product (or quotient) node, rather than a single factor?
fn tf_is_product_node(expr: &Expr) -> bool {
  matches!(
    expr,
    Expr::BinaryOp {
      op: BinaryOperator::Times | BinaryOperator::Divide,
      ..
    }
  ) || matches!(expr, Expr::FunctionCall { name, args } if name == "Times" && args.len() >= 2)
}

/// A group of factors as one item: the item itself when there is just one,
/// a `Times` of them otherwise (which sets in parentheses next to another
/// factor).
fn tf_group_item(mut parts: Vec<Expr>) -> Option<Expr> {
  match parts.len() {
    0 => None,
    1 => parts.pop(),
    _ => Some(unevaluated("Times", &parts)),
  }
}

impl TfProduct {
  /// Collect the factors of the product `expr` at this level. A held
  /// `Times`/`Divide` chain is one level (`a b/c d` is `Times[a, b,
  /// Power[c, -1], d]`); a product sitting as one of its factors — the
  /// parenthesized `(a b/c) d`, or an explicit nested `Times[…]` — is a
  /// group of its own (see `push_factor`).
  fn collect(&mut self, expr: &Expr) {
    match expr {
      Expr::BinaryOp {
        op: BinaryOperator::Times,
        left,
        right,
      } => {
        self.collect_left(left);
        self.push_factor(right);
      }
      Expr::BinaryOp {
        op: BinaryOperator::Divide,
        left,
        right,
      } => {
        // `1/b` is read as `Power[b, -1]`: the `1` is no factor of its own,
        // so `(1/b) c` sets as `c/b`.
        if !matches!(left.as_ref(), Expr::Integer(1)) {
          self.collect_left(left);
        }
        self.denominators.push((**right).clone());
      }
      Expr::FunctionCall { name, args } if name == "Times" => {
        for a in args {
          self.push_factor(a);
        }
      }
      other => self.push_factor(other),
    }
  }

  /// The left operand of a held binary `*`: a further `*` continues the
  /// chain. A quotient there reads as the parenthesized group it is far
  /// more often written as — `(8 π G/c⁴) T` — than as the flat `a e/b c`;
  /// the held tree cannot tell the two apart.
  fn collect_left(&mut self, left: &Expr) {
    match left {
      Expr::BinaryOp {
        op: BinaryOperator::Times,
        ..
      } => self.collect(left),
      _ => self.push_factor(left),
    }
  }

  fn is_empty(&self) -> bool {
    !self.negative && self.numerators.is_empty() && self.denominators.is_empty()
  }

  fn push_factor(&mut self, f: &Expr) {
    let first = self.is_empty();
    match f {
      // The sign of the leading factor is the product's: `-(a/b) c` sets as
      // `-(a c)/b`, a held `-2 x` as `-2 x`.
      Expr::UnaryOp {
        op: UnaryOperator::Minus,
        operand,
      } if first => {
        self.negative = true;
        self.push_factor(operand);
      }
      Expr::Integer(n) if first && *n < 0 => {
        self.negative = true;
        if *n != -1 {
          self.numerators.push(Expr::Integer(-*n));
        }
      }
      // A `Rational[p, q]` coefficient splits across the bar: `p` above,
      // `q` below.
      Expr::FunctionCall { name, args }
        if name == "Rational" && args.len() == 2 =>
      {
        if let Expr::Integer(p) = &args[0]
          && *p < 0
          && first
        {
          self.negative = true;
          if *p != -1 {
            self.numerators.push(Expr::Integer(-*p));
          }
        } else if !matches!(&args[0], Expr::Integer(1)) {
          self.numerators.push(args[0].clone());
        }
        self.denominators.push(args[1].clone());
      }
      // A product inside the product: what it has under its bar joins this
      // product's denominator, and what is left above stays together as one
      // factor — `(a e/b) c` sets as `((a e) c)/b`, `(a/b)(c/d)` as
      // `(a c)/(b d)`. Its sign moves to the front when it leads.
      _ if tf_is_product_node(f) => {
        let mut group = TfProduct::default();
        group.collect(f);
        let num = tf_group_item(group.numerators);
        let num = if group.negative {
          if first {
            self.negative = !self.negative;
            num
          } else {
            Some(neg1(num.unwrap_or(Expr::Integer(1))))
          }
        } else {
          num
        };
        if let Some(num) = num {
          self.numerators.push(num);
        }
        if let Some(den) = tf_group_item(group.denominators) {
          self.denominators.push(den);
        }
      }
      _ => match tf_reciprocal_factor(f) {
        Some(den) => self.denominators.push(den),
        None => self.numerators.push(f.clone()),
      },
    }
  }
}

/// TraditionalForm box of a product. Reciprocal factors are gathered under
/// a fraction bar, so the evaluated `Times[a, Power[b, -1]]` sets as `a/b`
/// rather than `a b⁻¹`.
fn tf_times(expr: &Expr) -> Expr {
  // A rational coefficient is folded into one fraction with factors that
  // box lightly (see `row_box_depth`): `(n - 1)/3`, `log(x)/2` and `-u²/2`
  // stack over the bar. Factors with nested rows keep it as a fraction in
  // front: `1/4 x sin(2 x)` and `-1/2 log(2 - 2 u)`. Another divisor keeps
  // the whole product over the bar.
  if let Expr::FunctionCall { name, args } = expr
    && name == "Times"
    && args.len() >= 2
    && let Expr::FunctionCall {
      name: coeff_head,
      args: coeff,
    } = &args[0]
    && coeff_head == "Rational"
    && let [Expr::Integer(p), Expr::Integer(q)] = coeff.as_slice()
    && *p != 0
    && *q > 1
  {
    let rest = &args[1..];
    if rest.iter().all(|f| tf_reciprocal_factor(f).is_none()) {
      // (The same depth rule as in StandardForm.)
      let product = if let [only] = rest {
        tf(only)
      } else {
        tf_times(&unevaluated("Times", rest))
      };
      if row_box_depth(&product) >= 2 {
        let fraction = tf_box(
          "FractionBox",
          vec![tf_string(&p.abs().to_string()), tf_string(&q.to_string())],
        );
        let mut row = vec![
          if *p < 0 {
            tf_row(vec![tf_string("-"), fraction])
          } else {
            fraction
          },
          tf_thin_space(),
        ];
        // The factors stand in the same row as the fraction.
        match &product {
          _ if rest.len() == 1 => row.push(tf_factor_boxed(&rest[0])),
          Expr::FunctionCall { name, args: inner }
            if name == "RowBox"
              && let [Expr::List(items)] = inner.as_slice() =>
          {
            row.extend(items.iter().cloned());
          }
          other => row.push((*other).clone()),
        }
        return tf_row(row);
      }
    }
  }
  let mut product = TfProduct::default();
  product.collect(expr);
  let TfProduct {
    negative,
    mut numerators,
    mut denominators,
  } = product;
  // A literal `1` factor is no factor at all under a fraction bar: `a/b
  // 1/c` sets as `a/(b c)`. A held product without one keeps the `1` it
  // was written with, as StandardForm does: `HoldForm[1 f[n]]` sets as
  // `1 f(n)`.
  if !TF_HELD.get() || !denominators.is_empty() {
    numerators.retain(|f| !matches!(f, Expr::Integer(1)));
  }
  // A minus in front of a product led (in canonical order) by a sum
  // negates the whole parenthesized product, as in StandardForm:
  // `-(x - 4) (x - 1)^2` is set as `-((x - 4) (x - 1)²)`, since `-(x - 4)`
  // alone would read as the negated first factor.
  let negates_whole = negative
    && denominators.is_empty()
    && numerators.len() > 1
    && tf_is_additive(&numerators[0]);
  let lead = tf_order_factors_tracking(&mut numerators);
  tf_order_factors(&mut denominators);
  // The minus of a product is written on the factor that leads it in
  // canonical order. When the letter order moves that factor back, it
  // takes its minus along in parentheses: `-x f[1]` is `f(1) (-x)`.
  let minus_at =
    (negative && !negates_whole && denominators.is_empty() && lead > 0)
      .then_some(lead);
  let row_of = |parts: &[Expr], minus_at: Option<usize>| -> Expr {
    // A lone factor is set as it is: `a/(b c)` has `b c` under the bar.
    if let [only] = parts {
      return tf(only);
    }
    let mut items: Vec<Expr> = Vec::new();
    for (i, f) in parts.iter().enumerate() {
      if i > 0 {
        items.push(tf_thin_space());
      }
      // A large operator followed by another factor is parenthesized;
      // the last one runs on to the end of the product. A product among
      // other factors keeps its grouping: `a (b c)`.
      if minus_at == Some(i) {
        items
          .push(tf_parens(row_box(vec![tf_string("-"), tf_factor_boxed(f)])));
      } else if (i + 1 < parts.len() && tf_is_big_operator(f))
        || tf_is_product_node(f)
      {
        items.push(tf_parens(tf(f)));
      } else {
        items.push(tf_factor_boxed(f));
      }
    }
    tf_row(items)
  };
  let body = if denominators.is_empty() {
    if numerators.is_empty() {
      tf_string("1")
    } else {
      row_of(&numerators, minus_at)
    }
  } else {
    let num = if numerators.is_empty() {
      tf_string("1")
    } else {
      row_of(&numerators, minus_at)
    };
    tf_box("FractionBox", vec![num, row_of(&denominators, None)])
  };
  if !negative || minus_at.is_some() {
    return body;
  }
  if negates_whole {
    return tf_row(vec![tf_string("-"), tf_parens(body)]);
  }
  // The minus of a product of several factors goes on the first one:
  // `-2 x` is `RowBox[{RowBox[{"-", "2"}], " ", "x"}]`; a lone factor or a
  // fraction is negated as a whole.
  match body {
    Expr::FunctionCall { ref name, ref args }
      if name == "RowBox"
        && denominators.is_empty()
        && numerators.len() > 1 =>
    {
      match args.first() {
        Some(Expr::List(items)) if !items.is_empty() => {
          let mut items: Vec<Expr> = items.to_vec();
          items[0] = row_box(vec![tf_string("-"), items[0].clone()]);
          row_box(items)
        }
        _ => tf_row(vec![tf_string("-"), body.clone()]),
      }
    }
    _ => tf_row(vec![tf_string("-"), body]),
  }
}

/// Put the factors of a product into the order TraditionalForm sets them in.
/// Exact numeric factors lead, in their canonical order: `a Pi` is set as
/// `π a`, `a E Pi x Sqrt[3]` as `√3 ⅇ π a x`. The others go by the letters
/// their boxes show (see `tf_times_order`): `x Subscript[k, 1]` is set as
/// `k₁ x`, `Sin[x] Subscript[k, 2]` as `k₂ sin(x)`, `"m" f[1]` as `f(1) m`
/// and `"m" NumberForm[9., 2]` as `9. m`. A held product keeps the order it
/// was written in (apart from the numbers).
pub(crate) fn tf_order_factors(factors: &mut Vec<Expr>) {
  tf_order_factors_tracking(factors);
}

/// `tf_order_factors`, giving the place the factor that led the product
/// before the letter order (the one a lone minus sign is written on) ends
/// up at.
fn tf_order_factors_tracking(factors: &mut Vec<Expr>) -> usize {
  factors.sort_by_key(|f| !tf_is_numeric_constant(f));
  if TF_HELD.get() || factors.len() < 2 {
    return 0;
  }
  let boxes: Vec<Expr> = factors.iter().map(tf_factor_boxed).collect();
  let order = tf_times_order(&boxes);
  let lead = order.iter().position(|&i| i == 0).unwrap_or(0);
  let mut taken: Vec<Option<Expr>> =
    std::mem::take(factors).into_iter().map(Some).collect();
  *factors = order.into_iter().filter_map(|i| taken[i].take()).collect();
  lead
}

/// The TraditionalForm glyph of a relational operator: `a == b` is set as
/// `a = b`, `a <= b` as `a ≤ b`.
pub(crate) fn tf_comparison_op_glyph(op: ComparisonOp) -> &'static str {
  tf_comparison_glyph(op.head_name()).unwrap_or("=")
}

/// Is this factor an exact numeric constant TraditionalForm writes ahead of
/// the other factors of a product — a number, `I`, `E`, `Pi`, `Degree`, or a
/// power of one with a number exponent (`Sqrt[3]`, `Pi^2`)? The named
/// constants TraditionalForm tags instead (`GoldenRatio`, `EulerGamma`,
/// `Catalan`) keep their place.
fn tf_is_numeric_constant(factor: &Expr) -> bool {
  let is_number = |e: &Expr| {
    matches!(
      e,
      Expr::Integer(_)
        | Expr::BigInteger(_)
        | Expr::Real(_)
        | Expr::BigFloat(..)
    ) || matches!(e, Expr::FunctionCall { name, args }
        if (name == "Rational" || name == "Complex") && args.len() == 2)
  };
  match factor {
    Expr::Identifier(s) | Expr::Constant(s) => {
      matches!(s.as_str(), "Pi" | "E" | "I" | "Degree")
    }
    Expr::FunctionCall { name, args } if name == "Sqrt" && args.len() == 1 => {
      tf_is_numeric_constant(&args[0])
    }
    Expr::FunctionCall { name, args } if name == "Power" && args.len() == 2 => {
      tf_is_numeric_constant(&args[0]) && is_number(&args[1])
    }
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      left,
      right,
    } => tf_is_numeric_constant(left) && is_number(right),
    other => is_number(other),
  }
}

/// Box of an operand of an infix sum or relation. A `Piecewise`, whose
/// brace and case grid would otherwise run on into what follows, is
/// parenthesized there: `|x| = ({-x x < 0; x x ≥ 0)`.
fn tf_operand(expr: &Expr) -> Expr {
  if matches!(expr, Expr::FunctionCall { name, .. } if name == "Piecewise") {
    tf_parens(tf(expr))
  } else {
    tf(expr)
  }
}

/// TraditionalForm box of one term of a sum: a complex number with a real
/// part is parenthesized there (`x + (2 + 3 i)`, `x - (1 - i)`).
fn tf_sum_term(expr: &Expr) -> Expr {
  if tf_is_complex_with_real_part(expr) {
    tf_parens(tf(expr))
  } else {
    tf_operand(expr)
  }
}

/// TraditionalForm box of an additive expression.
fn tf_plus(expr: &Expr) -> Expr {
  let mut terms = Vec::new();
  tf_flatten_additive(expr, false, &mut terms);
  if terms.is_empty() {
    return tf_string("0");
  }
  // A held sum is set as written; a large one keeps its canonical order.
  let held = TF_HELD.get();
  let large = tf_sum_keeps_order(expr);
  // Wolfram's TraditionalForm starts from the order of its older
  // typesetting: by descending power, numbers last, a two-term sum not
  // leading with its negative term (a large sum keeps canonical order).
  if !large {
    tf_sort_by_degree(&mut terms);
  }
  // Each term as a sign and the box of its positive part — except the
  // first, which keeps its own box less its first "-".
  if held {
    let mut items: Vec<Expr> = Vec::new();
    for (i, (neg, term)) in terms.iter().enumerate() {
      if i == 0 {
        // The first term is set on its own: `-a`, `-2 x`.
        if *neg {
          items.push(tf_string("-"));
        }
        items.push(tf_sum_term(term));
        continue;
      }
      let (neg, term) = match negated_term(term) {
        Some(positive) => (!*neg, positive),
        None => (*neg, term.clone()),
      };
      items.push(tf_string(if neg { "-" } else { "+" }));
      items.push(tf_sum_term(&term));
    }
    return tf_row(items);
  }
  let signed: Vec<(bool, Expr)> = tf_order_sum_terms(&terms, large)
    .into_iter()
    .map(|(neg, boxed, _)| (neg, boxed))
    .collect();
  let mut items: Vec<Expr> = Vec::new();
  for (i, (neg, term)) in signed.into_iter().enumerate() {
    if i == 0 {
      items.push(if neg {
        // The leading minus wraps the term: `RowBox[{"-", RowBox[{t}]}]`.
        let term = match term {
          Expr::FunctionCall { ref name, .. } if name == "RowBox" => term,
          other => row_box(vec![other]),
        };
        row_box(vec![tf_string("-"), term])
      } else {
        term
      });
    } else {
      items.push(tf_string(if neg { "-" } else { "+" }));
      items.push(term);
    }
  }
  tf_row(items)
}

/// Whether `expr` is a product led by a negative rational coefficient,
/// `Times[Rational[-p, q], …]`.
fn tf_has_negative_rational_coefficient(expr: &Expr) -> bool {
  matches!(expr, Expr::FunctionCall { name, args }
    if name == "Times"
      && args.len() >= 2
      && matches!(&args[0], Expr::FunctionCall { name: r, args: ra }
        if r == "Rational"
          && matches!(ra.first(), Some(Expr::Integer(n)) if *n < 0)))
}

/// The terms of a sum (as `tf_flatten_additive` gives them, already in the
/// older by-degree order) in the order TraditionalForm sets them, each as
/// its sign, the box of its positive part (the first term keeps its own box
/// less its first "-") and the positive part itself. A `large` sum keeps
/// the order it has.
fn tf_order_sum_terms(
  terms: &[(bool, Expr)],
  large: bool,
) -> Vec<(bool, Expr, Expr)> {
  let mut signed: Vec<(bool, Expr, Expr)> = terms
    .iter()
    .enumerate()
    .map(|(i, (neg, term))| match negated_term(term) {
      // A later term led by a negative rational coefficient keeps that
      // coefficient apart where its positive part would fold it into one
      // fraction: `x/2 - 1/4 sin(2 x)`, yet `sin(2 x)/4` alone.
      Some(positive) if i > 0 && tf_has_negative_rational_coefficient(term) => {
        let boxed = tf_sum_term(term);
        let b = match &boxed {
          Expr::FunctionCall { name, args } if name == "RowBox" => {
            match args.first() {
              Some(Expr::List(items))
                if items.len() == 2
                  && matches!(&items[0], Expr::String(m) if m == "-") =>
              {
                items[1].clone()
              }
              _ => tf_sum_term(&positive),
            }
          }
          _ => tf_sum_term(&positive),
        };
        (!*neg, b, positive)
      }
      Some(positive) if i == 0 => {
        let mut b = tf_sum_term(term);
        if !tf_delete_first_minus(&mut b) {
          b = tf_sum_term(&positive);
        }
        (!*neg, b, positive)
      }
      Some(positive) => (!*neg, tf_sum_term(&positive), positive),
      None => (*neg, tf_sum_term(term), term.clone()),
    })
    .collect();
  if signed.len() > 1 && !large {
    // `TraditionalFormDump`ordplus`.
    let boxes: Vec<(bool, Expr)> =
      signed.iter().map(|(n, b, _)| (*n, b.clone())).collect();
    let order = tf_plus_order(&boxes);
    signed = order.into_iter().map(|i| signed[i].clone()).collect();
    // A two-term sum does not lead with its negative term (unless only
    // the positive one is imaginary): `x^2 - 1`, `cos(x) - x^4`.
    if let [(true, b2, _), (false, b3, _)] = signed.as_slice()
      && (!tf_free_of_imaginary(b2) || tf_free_of_imaginary(b3))
    {
      signed.swap(0, 1);
    }
  }
  signed
}

/// The terms of a sum in the order TraditionalForm sets them, each as
/// whether it is subtracted and its positive part: `ϕ + x Subscript[k, 1]`
/// gives `k₁ x` before `ϕ`, `x^2 - 1` gives `x^2` before `1`. Text
/// renderers of a graphic's labels set a sum in this same order.
pub(crate) fn tf_sum_terms_in_order(expr: &Expr) -> Vec<(bool, Expr)> {
  let mut terms = Vec::new();
  tf_flatten_additive(expr, false, &mut terms);
  let large = tf_sum_keeps_order(expr);
  if !large {
    tf_sort_by_degree(&mut terms);
  }
  tf_order_sum_terms(&terms, large)
    .into_iter()
    .map(|(neg, _, positive)| (neg, positive))
    .collect()
}

/// Whether a sum is set in the order it has: a held sum as written, a
/// large one in canonical order.
fn tf_sum_keeps_order(expr: &Expr) -> bool {
  TF_HELD.get()
    || matches!(
      crate::functions::predicate_ast::leaf_count_ast(std::slice::from_ref(expr)),
      Ok(Expr::Integer(n)) if n >= 795
    )
}

/// The older TraditionalForm order of a sum's terms: by descending power,
/// numbers last, a two-term sum not leading with its negative term. Terms
/// of the same power go by the canonical order of their boxes less any
/// numeric coefficient; see [`tf_sums_reciprocals`] for partial fractions.
/// The `TraditionalOrder` option of a `PolynomialForm`: `Some(true)` or
/// `Some(false)` when given as such, `None` for the default `Automatic`
/// (which follows the order of the form it is typeset in).
pub(crate) fn polynomial_form_order(opts: &[Expr]) -> Option<bool> {
  opts.iter().find_map(|opt| match opt {
    Expr::Rule {
      pattern,
      replacement,
    } if matches!(pattern.as_ref(), Expr::Identifier(n) if n == "TraditionalOrder") => {
      Some(match replacement.as_ref() {
        Expr::Identifier(v) if v == "True" => Some(true),
        Expr::Identifier(v) if v == "False" => Some(false),
        _ => None,
      })
    }
    _ => None,
  })?
}

/// The tag of the `TagBox` a `PolynomialForm` typesets to: the bare symbol
/// without options, else the function re-applying them,
/// `PolynomialForm[#1, TraditionalOrder -> False] &`.
pub(crate) fn polynomial_form_tag(opts: &[Expr]) -> Expr {
  if opts.is_empty() {
    return Expr::Identifier("PolynomialForm".to_string());
  }
  let mut fargs = vec![Expr::Slot(1)];
  fargs.extend(opts.iter().cloned());
  Expr::Function {
    body: Box::new(Expr::FunctionCall {
      name: "PolynomialForm".to_string(),
      args: fargs.into(),
    }),
  }
}

/// The terms of the sum `expr` in TraditionalForm's descending order, as a
/// held `Plus` call, or `None` if `expr` is no sum.
pub(crate) fn tf_descending_sum(expr: &Expr) -> Option<Expr> {
  let mut terms = Vec::new();
  tf_flatten_additive(expr, false, &mut terms);
  if terms.len() < 2 {
    return None;
  }
  tf_sort_by_degree(&mut terms);
  let args = terms
    .into_iter()
    .map(|(neg, t)| {
      if neg {
        Expr::FunctionCall {
          name: "Times".to_string(),
          args: vec![Expr::Integer(-1), t].into(),
        }
      } else {
        t
      }
    })
    .collect();
  Some(Expr::FunctionCall {
    name: "Plus".to_string(),
    args,
  })
}

fn tf_sort_by_degree(terms: &mut [(bool, Expr)]) {
  use crate::functions::list_helpers_ast::sorting::canonical_cmp;
  // In a sum of numeric constants alone (`4 + √3`, `8 π + 3 √3`) an
  // explicit number does not go last: every term ranks by its box, so
  // `4 + √3` keeps the number first, as Wolfram sets it.
  let all_constant = terms.iter().all(|(_, t)| tf_is_constant_term(t));
  let mut keyed: Vec<((bool, f64), Option<Expr>, (bool, Expr))> = terms
    .iter()
    .map(|(neg, t)| {
      let number = tf_is_number(t) && !all_constant;
      ((number, -tf_degree(t)), None, (*neg, t.clone()))
    })
    .collect();
  // The box of a term is only built for the terms that tie.
  for i in 0..keyed.len() {
    let tied = (0..keyed.len()).any(|j| {
      j != i
        && keyed[j].0.0 == keyed[i].0.0
        && keyed[j].0.1.total_cmp(&keyed[i].0.1).is_eq()
    });
    if tied && !keyed[i].0.0 {
      keyed[i].1 = Some(tf_numerals_as_numbers(&tf(
        &tf_without_numeric_coefficient(&keyed[i].2.1),
      )));
    }
  }
  let reciprocals = tf_sums_reciprocals(terms);
  keyed.sort_by(|(ka, ba, _), (kb, bb, _)| {
    ka.0
      .cmp(&kb.0)
      .then(ka.1.total_cmp(&kb.1))
      .then_with(|| match (ba, bb) {
        (Some(a), Some(b)) if !reciprocals => canonical_cmp(a, b),
        _ => std::cmp::Ordering::Equal,
      })
  });
  if reciprocals {
    for tied in keyed.chunk_by_mut(|(a, _, _), (b, _, _)| a == b) {
      if !tied[0].0.0 {
        tied.rotate_left(1);
      }
    }
  }
  for (slot, (_, _, term)) in terms.iter_mut().zip(keyed) {
    *slot = term;
  }
  let negative = |(neg, t): &(bool, Expr)| *neg != negated_term(t).is_some();
  if terms.len() == 2 && negative(&terms[0]) && !negative(&terms[1]) {
    terms.swap(0, 1);
  }
}

/// Whether the terms, numbers aside, are all negative powers in one and the
/// same variable (partial fractions). Of those with the same power Wolfram
/// sets the canonically first one last: `1/(x+2) + 1/(x+3) + 1/(x+1)`.
fn tf_sums_reciprocals(terms: &[(bool, Expr)]) -> bool {
  let mut variables = std::collections::HashSet::new();
  for (_, term) in terms.iter().filter(|(_, t)| !tf_is_number(t)) {
    if tf_degree(term) >= 0.0 {
      return false;
    }
    crate::functions::polynomial_ast::collect_variables(term, &mut variables);
  }
  variables.len() == 1
}

/// A box with each string of digits in it read as the integer it shows,
/// so terms that tie on their power go by the value of a numeral in them
/// rather than its text: `t₈ + t₅₇ + t₂₃₉`, not `t₂₃₉ + t₅₇ + t₈`.
fn tf_numerals_as_numbers(b: &Expr) -> Expr {
  match b {
    Expr::String(s)
      if !s.is_empty() && s.bytes().all(|c| c.is_ascii_digit()) =>
    {
      s.parse::<i128>().map_or_else(|_| b.clone(), Expr::Integer)
    }
    Expr::FunctionCall { name, args } => Expr::FunctionCall {
      name: name.clone(),
      args: args.iter().map(tf_numerals_as_numbers).collect(),
    },
    Expr::List(items) => {
      Expr::List(items.iter().map(tf_numerals_as_numbers).collect())
    }
    other => other.clone(),
  }
}

/// A term of a sum less its numeric factors: `3/(4 (x + 2))` gives
/// `1/(x + 2)`, `-2 x y` gives `x y`. A term with no other factor is kept.
fn tf_without_numeric_coefficient(term: &Expr) -> Expr {
  let mut factors = Vec::new();
  tf_flatten_times(term, &mut factors);
  let rest: Vec<Expr> =
    factors.into_iter().filter(|f| !tf_is_number(f)).collect();
  match rest.len() {
    0 => term.clone(),
    1 => rest.into_iter().next().unwrap(),
    _ => call("Times", rest),
  }
}

/// Whether a term of a sum (or a factor of one) is an explicit number
/// (`2`, `-1/3`, `2.5`). A numeric constant such as `π` or `√3` is not:
/// it ranks among the other terms of power 0 by its box, so
/// `8 π + 3 √3` leads with `π` (a plain string sorts before `SqrtBox`).
/// A complex-valued constant (`-i √3/2`) stays with the numbers, as the
/// later order sets imaginary terms apart on its own.
fn tf_is_number(t: &Expr) -> bool {
  use crate::functions::predicate_ast::{is_numeric_expr, is_numeric_q};
  is_numeric_expr(t) || (is_numeric_q(t) && tf_mentions_imaginary_unit(t))
}

/// Whether a term of a sum is built from numbers and the constants
/// TraditionalForm does not rank as variables (π, ⅇ, ⅈ, ℽ) by arithmetic
/// alone: `5`, `√3`, `2 π`, `3 ⅈ`.
pub(crate) fn tf_is_constant_term(t: &Expr) -> bool {
  match t {
    Expr::Integer(_)
    | Expr::BigInteger(_)
    | Expr::Real(_)
    | Expr::BigFloat(..) => true,
    Expr::Identifier(n) | Expr::Constant(n) => {
      matches!(n.as_str(), "Pi" | "E" | "I" | "EulerGamma")
    }
    Expr::FunctionCall { name, args } => {
      matches!(
        name.as_str(),
        "Times" | "Power" | "Plus" | "Rational" | "Complex" | "Sqrt"
      ) && args.iter().all(tf_is_constant_term)
    }
    Expr::BinaryOp { left, right, .. } => {
      tf_is_constant_term(left) && tf_is_constant_term(right)
    }
    Expr::UnaryOp { operand, .. } => tf_is_constant_term(operand),
    _ => false,
  }
}

/// Whether an expression has the imaginary unit `I` (or a `Complex`
/// number) anywhere in it.
fn tf_mentions_imaginary_unit(t: &Expr) -> bool {
  match t {
    Expr::Identifier(n) => n == "I",
    Expr::FunctionCall { name, args } => {
      name == "Complex" || args.iter().any(tf_mentions_imaginary_unit)
    }
    Expr::BinaryOp { left, right, .. } => {
      tf_mentions_imaginary_unit(left) || tf_mentions_imaginary_unit(right)
    }
    Expr::UnaryOp { operand, .. } => tf_mentions_imaginary_unit(operand),
    Expr::List(items) => items.iter().any(tf_mentions_imaginary_unit),
    _ => false,
  }
}

/// A term's power in its variables for the older TraditionalForm order:
/// exponents of symbols add up across a product (`x y` and `x^2` are 2,
/// `√x` is 1/2, `1/x` is -1), a sum has the power of its highest term;
/// numbers and other function calls count 0.
fn tf_degree(t: &Expr) -> f64 {
  match t {
    Expr::Identifier(_) => {
      if crate::functions::predicate_ast::is_numeric_q(t) {
        0.0
      } else {
        1.0
      }
    }
    Expr::FunctionCall { name, args } if name == "Times" => {
      args.iter().map(tf_degree).sum()
    }
    Expr::BinaryOp {
      op: BinaryOperator::Times,
      left,
      right,
    } => tf_degree(left) + tf_degree(right),
    Expr::BinaryOp {
      op: BinaryOperator::Divide,
      left,
      right,
    } => tf_degree(left) - tf_degree(right),
    Expr::UnaryOp { operand, .. } => tf_degree(operand),
    // A sum has the power of its highest term, so `1/(x + 2)` is -1.
    Expr::FunctionCall { name, args } if name == "Plus" => {
      args.iter().map(tf_degree).fold(0.0, f64::max)
    }
    Expr::BinaryOp {
      op: BinaryOperator::Plus | BinaryOperator::Minus,
      left,
      right,
    } => tf_degree(left).max(tf_degree(right)),
    Expr::FunctionCall { name, args } if name == "Sqrt" && args.len() == 1 => {
      0.5 * tf_degree(&args[0])
    }
    // A subscripted variable (`x_n`) is a variable like a bare symbol, so
    // its powers go in descending order: `x_n^2 + x_n`.
    Expr::FunctionCall { name, .. }
      if name == "Subscript"
        && !crate::functions::predicate_ast::is_numeric_q(t) =>
    {
      1.0
    }
    _ => match crate::functions::graphics::as_power(t) {
      Some((base, exp)) => {
        match crate::functions::math_ast::try_eval_to_f64(exp) {
          Some(k) => k * tf_degree(base),
          None => 0.0,
        }
      }
      None => 0.0,
    },
  }
}

/// Deletes the first `"-"` string in a box (depth first, left to right),
/// keeping the row it was in; whether there was one.
fn tf_delete_first_minus(b: &mut Expr) -> bool {
  match b {
    Expr::FunctionCall { args, .. } => {
      let mut v: Vec<Expr> = args.to_vec();
      for a in &mut v {
        if tf_delete_first_minus(a) {
          *args = v.into();
          return true;
        }
      }
      false
    }
    Expr::List(items) => {
      let mut v: Vec<Expr> = items.to_vec();
      if let Some(k) = v
        .iter()
        .position(|x| matches!(x, Expr::String(s) if s == "-"))
        && v[..k].iter().all(|x| !tf_contains_minus(x))
      {
        v.remove(k);
        *items = v.into();
        return true;
      }
      for a in &mut v {
        if tf_delete_first_minus(a) {
          *items = v.into();
          return true;
        }
      }
      false
    }
    _ => false,
  }
}

fn tf_contains_minus(b: &Expr) -> bool {
  let mut found = false;
  tf_visit_strings(b, &mut |s| found |= s == "-");
  found
}

/// Whether a box mentions no imaginary unit.
fn tf_free_of_imaginary(b: &Expr) -> bool {
  let mut free = true;
  tf_visit_strings(b, &mut |s| {
    // \[ImaginaryI], as box text or as Woxi's drawn glyph.
    if matches!(s, "\u{F74E}" | "\u{2148}" | "CTraditional") {
      free = false;
    }
  });
  free
}

/// Calls `f` on every string in a box tree.
fn tf_visit_strings(b: &Expr, f: &mut impl FnMut(&str)) {
  match b {
    Expr::String(s) => f(s),
    Expr::List(items) => items.iter().for_each(|i| tf_visit_strings(i, f)),
    Expr::FunctionCall { args, .. } => {
      args.iter().for_each(|i| tf_visit_strings(i, f));
    }
    _ => {}
  }
}

/// The function names TraditionalForm ranks after the variables of a term
/// or factor, in their fixed order.
const TF_RANKED: [&str; 56] = [
  "ln",
  "log",
  "sin",
  "cos",
  "tan",
  "cot",
  "csc",
  "sec",
  "sinh",
  "cosh",
  "tanh",
  "coth",
  "csch",
  "sech",
  "Gamma",
  "Gamma2",
  "Gamma3",
  "GammaRegularized",
  "GammaRegularized3",
  "PolyGamma",
  "PolyGamma2",
  "Beta",
  "Beta3",
  "BetaRegularized",
  "BetaRegularized4",
  "InverseGammaRegularized",
  "InverseGammaRegularized3",
  "InverseBetaRegularized",
  "InverseBetaRegularized4",
  "BesselJ",
  "BesselY",
  "BesselI",
  "BesselK",
  "HankelH1",
  "HankelH2",
  "BesselJZero",
  "BesselYZero",
  "EllipticF",
  "EllipticE",
  "EllipticE2",
  "EllipticPi",
  "EllipticPi3",
  "EllipticTheta",
  "AiryAi",
  "AiryAiPrime",
  "AiryBi",
  "AiryBiPrime",
  "KelvinBer",
  "KelvinBer2",
  "KelvinBei",
  "KelvinBei2",
  "KelvinKer",
  "KelvinKer2",
  "KelvinKei",
  "KelvinKei2",
  "CTraditional",
];

/// Whether a box string counts as a "variable" in TraditionalForm's term
/// and factor order: anything but numbers, signs, parentheses and the
/// constants π, ⅇ, ⅈ, ℽ.
fn tf_is_variable_text(s: &str) -> bool {
  // π, \[ExponentialE], \[ImaginaryI], \[DoubledGamma] (as box text or
  // as Woxi's drawn glyphs).
  !matches!(
    s,
    "\u{03C0}"
      | "\u{F74D}"
      | "\u{F74E}"
      | "\u{F74A}"
      | "\u{2147}"
      | "\u{2148}"
      | "\u{213D}"
  ) && (s.is_empty()
    || !s
      .chars()
      .all(|c| c.is_whitespace() || "0123456789.`*^-+/()".contains(c)))
}

/// How far a character code is shifted down for TraditionalForm's term and
/// factor order: Greek and some private-use letters sort as Latin ones.
fn tf_letter_offset(c: u32) -> u32 {
  let between = |lo: u32, hi: u32| (lo..=hi).contains(&c);
  let mut o = 0;
  if between(913, 937) || between(945, 969) {
    o += 848;
  }
  for (lo, hi, by) in [
    (63154, 63179, 63057),
    (63180, 63205, 63083),
    (63206, 63231, 63109),
    (63344, 63369, 63279),
    (63396, 63421, 63331),
    (63488, 63513, 63391),
    (63514, 63539, 63449),
  ] {
    if between(lo, hi) {
      o += by;
    }
  }
  o
}

/// The order Wolfram's TraditionalForm sets the factors of a product in, as
/// `TraditionalFormDump`ordtimes` does: each factor is keyed by the sorted
/// "variable" strings of its box (see `tf_is_variable_text`), Greek letters
/// shifted to Latin ones and the function names it knows (`sin`, `log`, …)
/// moved behind the others by their fixed rank. The keys are then put in
/// canonical order, which sets a shorter key first — a factor without any
/// variable (`f(1)`, a `NumberForm` of a number) leads, a one-letter factor
/// goes ahead of a sum or a function application — and factors with equal
/// keys keep their order.
fn tf_times_order(boxes: &[Expr]) -> Vec<usize> {
  use crate::functions::list_helpers_ast::sorting::canonical_cmp;
  let keys: Vec<Expr> = boxes
    .iter()
    .map(|b| {
      let mut names: Vec<Expr> = Vec::new();
      tf_visit_strings(b, &mut |s| {
        // A string factor is boxed as the quoted text `"m"`; it ranks by
        // the letters it shows.
        let s = tf_unquoted(s);
        if tf_is_variable_text(s) {
          names.push(Expr::String(s.to_string()));
        }
      });
      crate::functions::list_helpers_ast::stable_sort_by(
        &mut names,
        canonical_cmp,
      );
      names.dedup_by(|a, b| canonical_cmp(a, b) == std::cmp::Ordering::Equal);
      let mut key: Vec<(bool, Expr)> = names
        .into_iter()
        .map(|name| {
          let Expr::String(ref text) = name else {
            unreachable!()
          };
          let shifted: String = text
            .chars()
            .map(|c| {
              char::from_u32(c as u32 - tf_letter_offset(c as u32)).unwrap_or(c)
            })
            .collect();
          match TF_RANKED.iter().position(|r| *r == shifted) {
            Some(k) => (
              true,
              crate::helpers::call(
                "\u{23B5}",
                vec![Expr::Integer(k as i128 + 1)],
              ),
            ),
            None => (false, Expr::String(shifted)),
          }
        })
        .collect();
      // Known functions go after the variables.
      key.sort_by_key(|(ranked, _)| *ranked);
      Expr::List(key.into_iter().map(|(_, k)| k).collect())
    })
    .collect();
  let mut order: Vec<usize> = (0..boxes.len()).collect();
  crate::functions::list_helpers_ast::stable_sort_by(&mut order, |&i, &j| {
    canonical_cmp(&keys[i], &keys[j])
  });
  order
}

/// The order Wolfram's TraditionalForm sets the terms of a sum in — a
/// transcription of `TraditionalFormDump`ordplus`. Each term is keyed by
/// the sorted "variable" strings of its box (anything but numbers, signs,
/// parentheses and the constants π, ⅇ, ⅈ, ℽ), each paired with the
/// exponents it is raised to (as negated character codes, so a higher
/// power sorts first; no exponent at all sorts after any). Function names
/// it knows (`sin`, `cos`, `log`, …) rank by a fixed table after the
/// variables. The keys are then put in canonical order.
fn tf_plus_order(terms: &[(bool, Expr)]) -> Vec<usize> {
  use crate::functions::list_helpers_ast::sorting::canonical_cmp;
  let n = terms.len();
  if n == 2 {
    match (
      tf_free_of_imaginary(&terms[0].1),
      tf_free_of_imaginary(&terms[1].1),
    ) {
      (true, false) => return vec![0, 1],
      (false, true) => return vec![1, 0],
      _ => {}
    }
  }
  let is_variable = tf_is_variable_text;
  let offset = tf_letter_offset;
  let int_list =
    |v: Vec<i128>| Expr::List(v.into_iter().map(Expr::Integer).collect());
  let keys: Vec<Vec<Expr>> = terms
    .iter()
    .map(|(_, b)| {
      let mut names: Vec<String> = Vec::new();
      tf_visit_strings(b, &mut |s| {
        // A string subscript (`Subscript[S, "B"]`) is boxed as the quoted
        // text `"B"`; it ranks by the letters it shows.
        let s = tf_unquoted(s);
        if is_variable(s) {
          names.push(s.to_string());
        }
      });
      let mut names: Vec<Expr> = names.into_iter().map(Expr::String).collect();
      crate::functions::list_helpers_ast::stable_sort_by(
        &mut names,
        canonical_cmp,
      );
      names.dedup_by(|a, b| canonical_cmp(a, b) == std::cmp::Ordering::Equal);
      let mut pairs: Vec<(bool, Expr)> = names
        .iter()
        .map(|name| {
          let Expr::String(eb) = name else {
            unreachable!()
          };
          // The exponents `eb` carries anywhere in the term.
          let mut exps: Vec<Expr> = Vec::new();
          tf_superscripts_of(b, eb, &mut |e| {
            let text = tf_exponent_text(e);
            let codes: Vec<i128> =
              text.chars().take(10).map(|c| -(c as i128)).collect();
            let mut padded = vec![0; 10 - codes.len()];
            padded.extend(codes);
            exps.push(int_list(padded));
          });
          crate::functions::list_helpers_ast::stable_sort_by(
            &mut exps,
            canonical_cmp,
          );
          exps
            .dedup_by(|a, b| canonical_cmp(a, b) == std::cmp::Ordering::Equal);
          let exps = if exps.is_empty() {
            int_list(vec![-1; 10])
          } else {
            Expr::List(exps.into())
          };
          let shifted: String = eb
            .chars()
            .map(|c| char::from_u32(c as u32 - offset(c as u32)).unwrap_or(c))
            .collect();
          let (ranked, head) =
            match TF_RANKED.iter().position(|r| *r == shifted) {
              Some(k) => (
                true,
                crate::helpers::call(
                  "\u{23B5}",
                  vec![Expr::Integer(k as i128 + 1)],
                ),
              ),
              None => (false, Expr::String(shifted)),
            };
          (ranked, Expr::List(vec![head, exps].into()))
        })
        .collect();
      // Known functions go after the variables.
      pairs.sort_by_key(|(ranked, _)| *ranked);
      pairs.into_iter().map(|(_, p)| p).collect()
    })
    .collect();
  let width = keys.iter().map(Vec::len).max().unwrap_or(0);
  let pad = Expr::List(
    vec![Expr::String("\u{23B5}".into()), Expr::String(String::new())].into(),
  );
  let keys: Vec<Expr> = keys
    .into_iter()
    .map(|mut k| {
      k.resize(width, pad.clone());
      Expr::List(k.into())
    })
    .collect();
  let mut order: Vec<usize> = (0..n).collect();
  crate::functions::list_helpers_ast::stable_sort_by(&mut order, |&i, &j| {
    canonical_cmp(&keys[i], &keys[j])
  });
  order
}

/// A box string less the quotes a string atom is boxed with: `"B"` → `B`.
fn tf_unquoted(s: &str) -> &str {
  s.strip_prefix('"')
    .and_then(|t| t.strip_suffix('"'))
    .filter(|t| !t.is_empty())
    .unwrap_or(s)
}

/// Calls `f` on the exponent of every `SuperscriptBox[base, e, …]` in a box
/// whose base mentions `eb`: a bare `x^2` or a subscripted `x_n^2`, but not
/// a parenthesized `(x - 1)^3`, whose exponent is no power of `x` — so
/// Wolfram sets `-t^2/2 + (t - π)^3 + π^3` with `t^2` first.
fn tf_superscripts_of(b: &Expr, eb: &str, f: &mut impl FnMut(&Expr)) {
  match b {
    Expr::FunctionCall { name, args } => {
      if name == "SuperscriptBox" && args.len() >= 2 && {
        let (mut found, mut grouped) = (false, false);
        tf_visit_strings(&args[0], &mut |s| {
          found |= tf_unquoted(s) == eb;
          grouped |= s == "(";
        });
        found && !grouped
      } {
        f(&args[1]);
      }
      args.iter().for_each(|a| tf_superscripts_of(a, eb, f));
    }
    Expr::List(items) => {
      items.iter().for_each(|a| tf_superscripts_of(a, eb, f));
    }
    _ => {}
  }
}

/// The text Wolfram ranks an exponent box by: primes count as orders, a
/// parenthesized derivative order is its number, anything else is the
/// box's OutputForm.
fn tf_exponent_text(e: &Expr) -> String {
  match e {
    Expr::String(s) if s == "\u{2032}" => "1".to_string(),
    Expr::String(s) if s == "\u{2032}\u{2032}" => "2".to_string(),
    Expr::FunctionCall { name, args }
      if name == "TagBox"
        && args.len() == 2
        && matches!(&args[1], Expr::Identifier(t) if t == "Derivative") =>
    {
      match &args[0] {
        Expr::FunctionCall { args: inner, .. } => match inner.first() {
          Some(Expr::List(parts)) if parts.len() == 3 => {
            tf_exponent_text(&parts[1])
          }
          _ => crate::syntax::format_expr(e, crate::syntax::ExprForm::Output),
        },
        _ => crate::syntax::format_expr(e, crate::syntax::ExprForm::Output),
      }
    }
    Expr::String(s) => s.clone(),
    _ => crate::syntax::format_expr(e, crate::syntax::ExprForm::Output),
  }
}

/// Render the iterator body of Sum/Product with the given large operator.
fn tf_big_operator(glyph: &str, args: &[Expr]) -> Expr {
  // Build one Underoverscript operator per iterator spec.
  let mut ops: Vec<Expr> = Vec::new();
  for spec in &args[1..] {
    if let Expr::List(parts) = spec {
      match parts.as_slice() {
        [var, lo, hi] => {
          let under = tf_row(vec![tf(var), tf_string("="), tf(lo)]);
          ops.push(tf_box(
            "UnderoverscriptBox",
            vec![tf_string(glyph), under, tf(hi)],
          ));
        }
        [var, hi] => {
          ops.push(tf_box(
            "UnderoverscriptBox",
            vec![tf_string(glyph), tf(var), tf(hi)],
          ));
        }
        _ => ops.push(tf_string(glyph)),
      }
    } else {
      // A bare index or a condition on the indices (`∑ₙ`, `∑_{k₁+k₂=n}`)
      // goes under the operator.
      ops.push(tf_box("UnderscriptBox", vec![tf_string(glyph), tf(spec)]));
    }
  }
  if ops.is_empty() {
    ops.push(tf_string(glyph));
  }
  let mut items = ops;
  // Wolfram's boxes put nothing between the operator and its operand; the
  // space is only for Woxi's own drawing.
  if !TF_BOX_TEXT.get() {
    items.push(tf_thin_space());
  }
  // A sum of terms as the operand is parenthesized: `∑ (a + b)`.
  if tf_is_additive(&args[0]) {
    items.push(tf_parens(tf(&args[0])));
  } else {
    items.push(tf(&args[0]));
  }
  tf_row(items)
}

/// Render `Integrate[body, {x, a, b}, …]` with ∫ operators and ⅆx factors.
/// The differentials close the integrals from the inside out:
/// `Integrate[f, {x, …}, {y, …}]` is `∫∫ f ⅆy ⅆx`.
fn tf_integrate(args: &[Expr]) -> Expr {
  let mut ops: Vec<Expr> = Vec::new();
  let mut diffs: Vec<Vec<Expr>> = Vec::new();
  for spec in &args[1..] {
    match spec {
      // An integral over a region, `{x, y} ∈ Ω`, carries the region under
      // its sign and has no differentials.
      Expr::FunctionCall { name, args: region }
        if name == "Element" && region.len() == 2 =>
      {
        ops.push(tf_box(
          "UnderscriptBox",
          vec![tf_string("\u{222B}"), tf(spec)],
        ));
      }
      Expr::List(parts) if parts.len() == 3 => {
        ops.push(tf_box(
          "SubsuperscriptBox",
          vec![tf_string("\u{222B}"), tf(&parts[1]), tf(&parts[2])],
        ));
        diffs.push(vec![tf_string("\u{2146}"), tf(&parts[0])]);
      }
      Expr::List(parts) if parts.len() == 1 => {
        ops.push(tf_string("\u{222B}"));
        diffs.push(vec![tf_string("\u{2146}"), tf(&parts[0])]);
      }
      other => {
        ops.push(tf_string("\u{222B}"));
        diffs.push(vec![tf_string("\u{2146}"), tf(other)]);
      }
    }
  }
  if ops.is_empty() {
    return tf_generic_call("Integrate", args);
  }
  let mut items = ops;
  items.push(tf_thin_space());
  // A sum, or an inner large operator, is parenthesized so the `ⅆx`
  // closes this integral: `∫ (∫ f ⅆy) ⅆx`. Over a region there is no
  // `ⅆx` to close it, so only a sum is.
  let body_needs_paren = tf_is_additive(&args[0])
    || (!diffs.is_empty() && tf_is_big_operator(&args[0]));
  if body_needs_paren {
    items.push(tf_parens(tf(&args[0])));
  } else {
    items.push(tf(&args[0]));
  }
  // Woxi's own drawing sets the differentials apart (`ⅆz ⅆθ`); Wolfram's
  // boxes run them on.
  for (k, diff) in diffs.into_iter().rev().enumerate() {
    if k == 0 || !TF_BOX_TEXT.get() {
      items.push(tf_thin_space());
    }
    items.extend(diff);
  }
  tf_row(items)
}

/// Render `D[body, x]`, `D[body, {x, n}]`, `D[body, s1, s2, …]` as a
/// Leibniz-style derivative `∂ⁿ/(∂x^a ∂y^b) body`. `head` names the function
/// being typeset (for the fallback) and `glyph` is its differential sign:
/// `∂` for the partial derivative `D`, `ⅆ` for the total derivative `Dt`.
fn tf_derivative(head: &str, glyph: &str, args: &[Expr]) -> Expr {
  // Parse each spec into (var, order). The order may be symbolic — the
  // Rodrigues-formula spelling `Dt[f, {x, n}]` differentiates `n` times.
  let is_one = |e: &Expr| matches!(e, Expr::Integer(1));
  let mut specs: Vec<(Expr, Expr)> = Vec::new();
  for spec in &args[1..] {
    match spec {
      Expr::List(parts) if parts.len() == 2 => {
        specs.push((parts[0].clone(), parts[1].clone()));
      }
      other => specs.push((other.clone(), Expr::Integer(1))),
    }
  }
  if specs.is_empty() {
    return tf_generic_call(head, args);
  }
  // The numerator order is the sum of the individual orders, added
  // symbolically when any of them is not a literal integer.
  let total = if let Some(sum) = specs
    .iter()
    .map(|(_, n)| match n {
      Expr::Integer(i) => Some(*i),
      _ => None,
    })
    .sum::<Option<i128>>()
  {
    Expr::Integer(sum)
  } else {
    specs.iter().map(|(_, n)| n.clone()).reduce(plus2).unwrap()
  };
  let num = if is_one(&total) {
    tf_string(glyph)
  } else {
    tf_box("SuperscriptBox", vec![tf_string(glyph), tf(&total)])
  };
  // One `∂x` (or `∂x²`) per variable, the groups set apart by a thin
  // space (a literal U+2009 in the box text as well).
  let mut den_items: Vec<Expr> = Vec::new();
  for (var, order) in &specs {
    if !den_items.is_empty() {
      den_items.push(str_expr("\u{2009}"));
    }
    let var_box = if is_one(order) {
      tf(var)
    } else {
      tf_box("SuperscriptBox", vec![tf(var), tf(order)])
    };
    den_items.push(tf_row(vec![tf_string(glyph), var_box]));
  }
  let den = tf_row(den_items);
  let body = &args[0];
  let tall = tf_derivand_is_tall(body);
  // A product is bracketed, unless it sets as a fraction after an operator
  // form, whose bar already sets it apart.
  let bracket_product = tf_is_product_node(body)
    && !(tall && {
      let mut product = TfProduct::default();
      product.collect(body);
      !product.negative && !product.denominators.is_empty()
    });
  let body_box = if tf_needs_paren_factor(body)
    || bracket_product
    || tf_is_big_operator(body)
  {
    tf_parens(tf(body))
  } else {
    tf(body)
  };
  // The differentiated expression goes on top, `∂ψ(x, t)/∂t` — unless it
  // is itself set in two dimensions (a quotient, a large operator, `exp`),
  // which would be cramped up there: then the derivative is an operator in
  // front of it, `∂/∂x (1/x)`, tagged with the head it came from.
  if tall {
    let mut items = vec![tf_box("FractionBox", vec![num, den])];
    if !TF_BOX_TEXT.get() {
      items.push(tf_thin_space());
    }
    items.push(body_box);
    return tf_box("TagBox", vec![tf_row(items), id_expr(head)]);
  }
  let top = tf_row(vec![num, body_box]);
  let mut frac_args = vec![top, den];
  if TF_BOX_TEXT.get() {
    frac_args.push(rule_expr(id_expr("MultilineFunction"), id_expr("None")));
  }
  tf_box("FractionBox", frac_args)
}

/// Does `expr` typeset with a quotient or a large operator in it — the
/// derivands TraditionalForm writes after an operator-form `∂/∂x` rather
/// than over the bar? An exponent does not count: it is set inline.
fn tf_derivand_is_tall(expr: &Expr) -> bool {
  let negative_number = |e: &Expr| {
    matches!(e, Expr::Integer(n) if *n < 0)
      || matches!(e, Expr::Real(f) if *f < 0.0)
      || matches!(e, Expr::FunctionCall { name, args }
        if name == "Rational" && matches!(args.first(), Some(Expr::Integer(p)) if *p < 0))
      || matches!(
        e,
        Expr::UnaryOp {
          op: UnaryOperator::Minus,
          ..
        }
      )
  };
  match expr {
    Expr::BinaryOp {
      op: BinaryOperator::Divide,
      ..
    } => true,
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      left,
      right,
    } => negative_number(right) || tf_derivand_is_tall(left),
    Expr::FunctionCall { name, args } => match name.as_str() {
      "Rational" | "Sum" | "Product" | "Integrate" | "Exp" => true,
      "Power" if args.len() == 2 => {
        negative_number(&args[1]) || tf_derivand_is_tall(&args[0])
      }
      _ => args.iter().any(tf_derivand_is_tall),
    },
    Expr::BinaryOp { left, right, .. } => {
      tf_derivand_is_tall(left) || tf_derivand_is_tall(right)
    }
    Expr::UnaryOp { operand, .. } => tf_derivand_is_tall(operand),
    Expr::List(items) => items.iter().any(tf_derivand_is_tall),
    _ => false,
  }
}

/// `TraditionalForm` boxes of a number-display form (`NumberForm`, …) whose
/// first argument is a matrix: wolframscript's
/// `TagBox[RowBox[{"(", GridBox[cells], ")"}], head]`, each cell the display
/// box the form gives that entry on its own.
fn tf_number_display_matrix(name: &str, args: &[Expr]) -> Option<Expr> {
  let Some(Expr::List(rows)) = args.first() else {
    return None;
  };
  let cell_box = |value: &Expr| -> Option<Expr> {
    let mut cell_args = args.to_vec();
    cell_args[0] = value.clone();
    // A complex or symbolic entry has its numbers set in the form.
    let boxed = number_display_form_box(name, &cell_args)
      .or_else(|| symbolic_number_display_box(name, &cell_args))?;
    Some(strip_number_display_tag(boxed))
  };
  let grid_rows = rows
    .iter()
    .map(|row| match row {
      Expr::List(cells) => cells
        .iter()
        .map(cell_box)
        .collect::<Option<Vec<_>>>()
        .map(|c| Expr::List(c.into())),
      _ => None,
    })
    .collect::<Option<Vec<_>>>()?;
  Some(call(
    "TagBox",
    vec![
      tf_row(vec![
        tf_string("("),
        tf_box("GridBox", vec![Expr::List(grid_rows.into())]),
        tf_string(")"),
      ]),
      number_display_tag(name, &args[1..]),
    ],
  ))
}

/// Build a GridBox from a matrix (list of row-lists), boxing each cell.
fn tf_matrix_grid(rows: &[Expr]) -> Expr {
  let grid_rows: Vec<Expr> = rows
    .iter()
    .map(|row| {
      if let Expr::List(cells) = row {
        Expr::List(cells.iter().map(tf).collect::<Vec<_>>().into())
      } else {
        Expr::List(vec![tf(row)].into())
      }
    })
    .collect();
  tf_box("GridBox", vec![Expr::List(grid_rows.into())])
}

/// How `MatrixForm` lays out a list: the grid rows, and whether they are
/// the one-entry rows of a column (any list that is no matrix — a vector,
/// or a ragged list whose list entries keep their braces) rather than the
/// rows of a matrix.
struct MatrixFormLayout {
  rows: Vec<Expr>,
  column: bool,
}

/// The [`MatrixFormLayout`] of `items`: a matrix keeps its rows, any other
/// non-empty list becomes a column (one element per row). `None` for an
/// empty list, which has no grid layout.
fn tf_matrixform_rows(items: &[Expr]) -> Option<MatrixFormLayout> {
  if tf_is_matrix(items) {
    Some(MatrixFormLayout {
      rows: items.to_vec(),
      column: false,
    })
  } else if !items.is_empty() {
    Some(MatrixFormLayout {
      rows: items
        .iter()
        .map(|item| Expr::List(vec![item.clone()].into()))
        .collect(),
      column: true,
    })
  } else {
    None
  }
}

/// wolframscript's `MatrixForm` box template: the parenthesized grid with
/// its spacing options and word joiners inside the parentheses, tagged with
/// the function that reads it back. `cell_box` boxes each matrix entry.
fn matrixform_template_box(
  layout: &MatrixFormLayout,
  cell_box: &dyn Fn(&Expr) -> Expr,
) -> Expr {
  let grid = matrixform_grid_with(layout, true, cell_box);
  let joiner = tf_string("\u{2060}");
  let bracketed = tf_row(vec![
    tf_string("("),
    joiner.clone(),
    grid,
    joiner,
    tf_string(")"),
  ]);
  let e = id_expr("BoxForm`e$");
  tf_box(
    "TagBox",
    vec![
      bracketed,
      call("Function", vec![e.clone(), call1("MatrixForm", e)]),
    ],
  )
}

/// The `GridBox` of a `MatrixForm`. Unlike a plain matrix, a cell that is
/// itself a list is laid out as a nested parenthesized grid rather than
/// spelled with braces: the cells of a 3D array such as
/// `MatrixForm[{{{a, b}, {c, d}}}]` are column vectors `(a b)ᵀ (c d)ᵀ`.
fn tf_matrixform_grid(layout: &MatrixFormLayout) -> Expr {
  matrixform_grid_with(layout, false, &tf)
}

/// The spacing options wolframscript writes into a `MatrixForm` grid in
/// box text: a matrix's, or a column's (whose grid is then tagged
/// `Column`).
fn matrixform_grid_options(column: bool) -> Vec<Expr> {
  let options: &[(&str, Expr)] = if column {
    &[
      ("RowSpacings", Expr::Integer(1)),
      ("ColumnAlignments", id_expr("Center")),
      ("ColumnAlignments", id_expr("Left")),
    ]
  } else {
    &[
      ("RowSpacings", Expr::Integer(1)),
      ("ColumnSpacings", Expr::Integer(1)),
      ("RowAlignments", id_expr("Baseline")),
      ("ColumnAlignments", id_expr("Center")),
    ]
  };
  options
    .iter()
    .map(|(option, value)| rule_expr(id_expr(option), value.clone()))
    .collect()
}

/// [`tf_matrixform_grid`] with each non-list cell boxed by `cell_box`
/// (`tf` for TraditionalForm, `expr_to_box_form` for StandardForm).
/// `box_text` adds wolframscript's grid options and word joiners, the
/// nested grids included; a column's list entries keep their braces.
fn matrixform_grid_with(
  layout: &MatrixFormLayout,
  box_text: bool,
  cell_box: &dyn Fn(&Expr) -> Expr,
) -> Expr {
  let cell = |e: &Expr| match e {
    Expr::List(items) if !layout.column => match tf_matrixform_rows(items) {
      Some(inner) => {
        let joiner = tf_string("\u{2060}");
        let mut parts = vec![tf_string("(")];
        if box_text {
          parts.push(joiner.clone());
        }
        parts.push(matrixform_grid_with(&inner, box_text, cell_box));
        if box_text {
          parts.push(joiner);
        }
        parts.push(tf_string(")"));
        tf_row(parts)
      }
      None => cell_box(e),
    },
    _ => cell_box(e),
  };
  let grid_rows: Vec<Expr> = layout
    .rows
    .iter()
    .map(|row| {
      if let Expr::List(cells) = row {
        Expr::List(cells.iter().map(cell).collect::<Vec<_>>().into())
      } else {
        Expr::List(vec![cell(row)].into())
      }
    })
    .collect();
  let mut grid_args = vec![Expr::List(grid_rows.into())];
  if box_text {
    grid_args.extend(matrixform_grid_options(layout.column));
  }
  let grid = tf_box("GridBox", grid_args);
  if box_text && layout.column {
    tf_box("TagBox", vec![grid, id_expr("Column")])
  } else {
    grid
  }
}

/// Generic `head(arg, …)` rendering (unknown functions). The head is shown
/// verbatim — the constant glyph map (E→ⅇ, I→ⅈ, …) is deliberately *not*
/// applied here, so a symbol used as a function head (e.g. the field `E` in
/// `E[x, y, z]`) stays `E(x, y, z)` rather than becoming `ⅇ(x, y, z)`.
fn tf_generic_call(name: &str, args: &[Expr]) -> Expr {
  // A head that is a constant typesets as its glyph: `E[x]` is `ⅇ(x)`.
  let glyph = tf_symbol(name);
  if glyph != name {
    return tf_applied(tf_string(&glyph), args);
  }
  // A built-in function that is no mathematical function and has no
  // notation of its own keeps its StandardForm brackets — `Length[x]`,
  // `FractionalD[f(t), {t, 1/2}]` — so it does not read as a function
  // application `Length(x)`; a user's `f[x]` is the function value `f(x)`.
  if crate::evaluator::functions::is_builtin_symbol(name)
    && !crate::functions::predicate_ast::is_numeric_function(name)
  {
    let mut items = vec![tf_string(name), tf_string("[")];
    items.extend(tf_comma_seq(args.iter().map(tf)));
    items.push(tf_string("]"));
    return tf_row(items);
  }
  tf_applied(tf_string(name), args)
}

/// `head(arg, …)` for an already-boxed head.
fn tf_applied(head: Expr, args: &[Expr]) -> Expr {
  let mut items = vec![head, tf_string("(")];
  items.extend(tf_comma_seq(args.iter().map(tf)));
  items.push(tf_string(")"));
  tf_row(items)
}

/// Dispatch a function call to its TraditionalForm rendering.
/// The infix operator an assignment head is written with, `Set[a, b]` being
/// `a = b`: notebooks show a held assignment (`HoldForm[x = 1]`) as the
/// equation it reads as, not as a call.
fn assignment_operator(name: &str) -> Option<&'static str> {
  Some(match name {
    "Set" => "=",
    "SetDelayed" => ":=",
    "AddTo" => "+=",
    "SubtractFrom" => "-=",
    "TimesBy" => "*=",
    "DivideBy" => "/=",
    "UpSet" => "^=",
    "UpSetDelayed" => "^:=",
    _ => return None,
  })
}

/// Box for `PaddedForm[x, spec]` / `AccountingForm[x]` around a number: the
/// text `ToString` gives, with a trailing imaginary unit typeset as `i`.
fn padded_form_box(name: &str, args: &[Expr]) -> Option<Expr> {
  if args.is_empty() || matches!(args[0], Expr::List(_) | Expr::String(_)) {
    return None;
  }
  let text =
    crate::functions::string_ast::number_form_family_to_string(name, args)?;
  if text.contains('\n') || text.starts_with(name) {
    return None;
  }
  let text = text.trim_start().to_string();
  Some(match text.strip_suffix(" I") {
    Some(head) => {
      tf_row(vec![tf_string(&format!("{head} ")), tf(&id_expr("I"))])
    }
    None => tf_string(&text),
  })
}

fn tf_comparison_glyph(head: &str) -> Option<&'static str> {
  Some(match head {
    "Equal" => "=",
    "Unequal" => "\u{2260}",
    "Less" => "<",
    "LessEqual" => "\u{2264}",
    "Greater" => ">",
    "GreaterEqual" => "\u{2265}",
    "SameQ" => "\u{2261}",
    "UnsameQ" => "\u{2262}",
    _ => return None,
  })
}

/// `a ∧ b ∧ …`, `a ∨ b ∨ …` and `a ⊻ b ⊻ …`. Any operand that is itself a
/// different one of these is parenthesized, whichever binds tighter
/// (`(x ≤ -1 ∨ x ≥ 2) ∧ x ≥ -4`, `a < b ∨ (c < d ∧ e < f)`), as wolframscript
/// typesets them.
fn tf_logic(head: &str, operands: &[Expr]) -> Expr {
  let logic_head = |e: &Expr| -> Option<&'static str> {
    match e {
      Expr::BinaryOp {
        op: BinaryOperator::And,
        ..
      } => Some("And"),
      Expr::BinaryOp {
        op: BinaryOperator::Or,
        ..
      } => Some("Or"),
      Expr::FunctionCall { name, args } if args.len() > 1 => {
        ["And", "Or", "Xor"].into_iter().find(|h| h == name)
      }
      _ => None,
    }
  };
  let glyph = match head {
    "And" => "\u{2227}",
    "Or" => "\u{2228}",
    _ => "\u{22BB}",
  };
  let mut parts = Vec::new();
  for (i, operand) in operands.iter().enumerate() {
    if i > 0 {
      parts.push(tf_string(glyph));
    }
    parts.push(match logic_head(operand) {
      Some(inner) if inner != head => tf_parens(tf(operand)),
      _ => tf(operand),
    });
  }
  tf_row(parts)
}

/// The `Precedence` of the operator `expr` is written with, which decides
/// whether it needs parentheses as the operand of another operator. An atom
/// or a function application (`f(x)`) binds tightest of all.
fn tf_prec(expr: &Expr) -> f64 {
  let of = |head: &str| {
    crate::evaluator::dispatch::predicate_functions::precedence_value(&id_expr(
      head,
    ))
  };
  match expr {
    Expr::BinaryOp { op, left, .. } => match op {
      BinaryOperator::Plus | BinaryOperator::Minus if tf_is_zero(left) => {
        of("Times")
      }
      BinaryOperator::Plus | BinaryOperator::Minus => of("Plus"),
      BinaryOperator::Times | BinaryOperator::Divide => of("Times"),
      BinaryOperator::Power => of("Power"),
      BinaryOperator::And => of("And"),
      BinaryOperator::Or => of("Or"),
      BinaryOperator::StringJoin => of("StringJoin"),
      BinaryOperator::Alternatives => of("Alternatives"),
    },
    Expr::UnaryOp {
      op: UnaryOperator::Minus,
      ..
    } => of("Times"),
    Expr::UnaryOp {
      op: UnaryOperator::Not,
      ..
    } => of("Not"),
    Expr::Comparison { .. } => of("Equal"),
    Expr::Rule { .. } => of("Rule"),
    Expr::FunctionCall { name, args } if tf_infix_glyph(name).is_some() => {
      if args.len() >= 2 {
        of(name)
      } else {
        1000.0
      }
    }
    Expr::FunctionCall { name, args } => match name.as_str() {
      // `HoldForm` draws as its content, so it binds like its content:
      // `HoldForm[a b/c]^2` sets as `(a b/c)²`.
      "HoldForm" | "Defer" if args.len() == 1 => tf_prec(&args[0]),
      "Plus" if args.len() >= 2 => of("Plus"),
      "Times" if args.len() >= 2 => of("Times"),
      "Power" if args.len() == 2 => of("Power"),
      "Alternatives" if args.len() >= 2 => of("Alternatives"),
      "And" | "Or" | "Xor" | "Not" | "Equal" | "Unequal" | "Less"
      | "LessEqual" | "Greater" | "GreaterEqual" | "Inequality" | "ForAll"
      | "Exists" | "NotExists" | "Sum" | "Product" | "Integrate" | "Limit"
      | "Factorial" | "Factorial2" => of(name),
      _ => 1000.0,
    },
    _ => 1000.0,
  }
}

/// The glyph of an operator TraditionalForm writes infix between its
/// arguments, as wolframscript spells it in box text.
fn tf_infix_glyph(head: &str) -> Option<&'static str> {
  Some(match head {
    "Union" => "\u{22C3}",
    "Intersection" => "\u{22C2}",
    "Cross" => "\u{F4A0}",
    "Element" => "\u{2208}",
    "NotElement" => "\u{2209}",
    "ReverseElement" => "\u{220B}",
    "Subset" => "\u{2282}",
    "SubsetEqual" => "\u{2286}",
    "Superset" => "\u{2283}",
    "SupersetEqual" => "\u{2287}",
    "NotSubset" => "\u{2284}",
    "NotSuperset" => "\u{2285}",
    "NotSubsetEqual" => "\u{2288}",
    "NotSupersetEqual" => "\u{2289}",
    "Implies" => "\u{F523}",
    "Equivalent" => "\u{29E6}",
    "Conditioned" => "\u{F3D3}",
    "VerticalSeparator" => "\u{F432}",
    "Distributed" => "\u{F3D2}",
    "Dot" => ".",
    "PlusMinus" => "\u{00B1}",
    "MinusPlus" => "\u{2213}",
    "Congruent" => "\u{2261}",
    // Operators the grammar reads individually: `a · b`, `a ⊗ b`, …
    "CenterDot" => "\u{00B7}",
    "CircleTimes" => "\u{2297}",
    "CircleDot" => "\u{2299}",
    "CirclePlus" => "\u{2295}",
    "CircleMinus" => "\u{2296}",
    "Wedge" => "\u{22C0}",
    "Vee" => "\u{22C1}",
    "SmallCircle" => "\u{2218}",
    "Diamond" => "\u{22C4}",
    "Star" => "\u{22C6}",
    // An operator-only head (`RightArrow`, `Equilibrium`, `CupCap`, …) is
    // written with its own character: `a → b`.
    _ => return crate::syntax::inert_infix_char(head),
  })
}

/// Heads an operand may repeat without parentheses: `a ⋃ b ⋃ c`.
fn tf_infix_is_associative(head: &str) -> bool {
  matches!(
    head,
    "Union" | "Intersection" | "Dot" | "VerticalSeparator" | "Equivalent"
  )
}

/// `a ⊕ b ⊕ …` for an infix operator `head`. An operand that binds no
/// tighter than the operator is parenthesized — `(A ⋃ B) ⋂ C`,
/// `a ⇒ (b ⇒ c)` — except a repeat of an associative operator.
fn tf_infix(head: &str, args: &[Expr]) -> Expr {
  let glyph = match tf_infix_glyph(head).expect("an infix head") {
    // The n-ary `⋃`/`⋂` wolframscript spells the operators with draw as
    // large operators; between two operands they are the binary `∪`/`∩`.
    "\u{22C3}" if !TF_BOX_TEXT.get() => "\u{222A}",
    "\u{22C2}" if !TF_BOX_TEXT.get() => "\u{2229}",
    g => g,
  };
  let prec = tf_prec(&call(head, args.to_vec()));
  let mut parts = Vec::with_capacity(args.len() * 2);
  for (i, arg) in args.iter().enumerate() {
    if i > 0 {
      parts.push(tf_string(glyph));
    }
    let same_head =
      matches!(arg, Expr::FunctionCall { name, .. } if name == head);
    if i > 0
      && matches!(head, "Element" | "NotElement")
      && let Some(domain) = number_domain_box(arg)
    {
      parts.push(domain);
      continue;
    }
    let p = tf_prec(arg);
    let bracket =
      p < prec || (p == prec && !(same_head && tf_infix_is_associative(head)));
    parts.push(if bracket { tf_parens(tf(arg)) } else { tf(arg) });
  }
  tf_row(parts)
}

/// The base of a postfix superscript mark (`z*`, `Aᵀ`, `A†`): anything but
/// an atom or a function application is parenthesized, `(z w)*`, `(Aᵀ)ᵀ`.
fn tf_script_base(expr: &Expr) -> Expr {
  if tf_script_needs_parens(expr) {
    tf_parens(tf(expr))
  } else {
    tf(expr)
  }
}

/// Whether `expr` is bracketed as the base of a script: everything that is
/// neither an atom nor a function value, `(x y)²`, `(k!)⁴`, `(ⅆs)²`.
fn tf_script_needs_parens(expr: &Expr) -> bool {
  // `HoldForm` draws nothing, so what it holds decides.
  if let Expr::FunctionCall { name, args } = expr
    && matches!(name.as_str(), "HoldForm" | "HoldCompleteForm" | "Defer")
    && args.len() == 1
  {
    return tf_script_needs_parens(&args[0]);
  }
  let marked = matches!(expr, Expr::FunctionCall { name, args }
    if args.len() == 1 && matches!(name.as_str(),
      "Conjugate" | "Transpose" | "ConjugateTranspose" | "SuperStar"
        | "SuperDagger" | "Superscript" | "DifferentialD" | "Dt" | "Prime"));
  let negative_number = matches!(expr, Expr::Integer(n) if *n < 0)
    || matches!(expr, Expr::Real(f) if *f < 0.0)
    || matches!(expr, Expr::FunctionCall { name, .. } if name == "Rational");
  tf_prec(expr) < 1000.0 || marked || negative_number
}

/// `ForAll[x, cond, body]` / `Exists[…]`: the quantifier with its variable
/// (and condition) as a subscript, then the statement — parenthesized when
/// it binds looser than the quantifier, `∀ₓ (a ∧ b)`.
fn tf_quantifier(name: &str, args: &[Expr]) -> Expr {
  let glyph = match name {
    "ForAll" => "\u{2200}",
    "Exists" => "\u{2203}",
    _ => "\u{2204}",
  };
  let sub = match args {
    [var, cond, _] => tf_row(vec![tf(var), tf_string(","), tf(cond)]),
    _ => tf(&args[0]),
  };
  let body = args.last().expect("two or three arguments");
  let body_box = if tf_prec(body) < tf_prec(&call(name, args.to_vec())) {
    tf_parens(tf(body))
  } else {
    tf(body)
  };
  let mut items = vec![tf_box("SubscriptBox", vec![tf_string(glyph), sub])];
  // The front end sets the statement off from its quantifier; the box text
  // has no token for that gap.
  if !TF_BOX_TEXT.get() {
    items.push(tf_thin_space());
  }
  items.push(body_box);
  tf_row(items)
}

/// `ℒₜ[f(t)](s)` and its relatives: an integral transform is a script
/// operator applied in square brackets to the function, then to the new
/// variable. `inverse` adds the `-1` exponent of the inverse transform.
fn tf_integral_transform(letter: &str, inverse: bool, args: &[Expr]) -> Expr {
  let op = if inverse {
    tf_box(
      "SubsuperscriptBox",
      vec![
        tf_string(letter),
        tf(&args[1]),
        tf_row(vec![tf_string("-"), tf_string("1")]),
      ],
    )
  } else {
    tf_box("SubscriptBox", vec![tf_string(letter), tf(&args[1])])
  };
  tf_row(vec![
    tf_row(vec![op, tf_string("["), tf(&args[0]), tf_string("]")]),
    tf_parens(tf(&args[2])),
  ])
}

/// The terms of `SeriesData[x, x0, {c…}, nmin, nmax, den]` as the sum
/// `c₀ + c₁ (x - x0) + …` followed by its order term `O((x - x0)^(nmax/den))`.
/// The terms of a power series as they are written, the variable (`x - x0`)
/// they are powers of, and the exponent of its order term.
pub(crate) fn series_data_terms(
  args: &[Expr],
) -> Option<(Vec<Expr>, Expr, Expr)> {
  let [
    x,
    x0,
    Expr::List(coeffs),
    Expr::Integer(nmin),
    Expr::Integer(nmax),
    den,
  ] = args
  else {
    return None;
  };
  let Expr::Integer(den) = den else {
    return None;
  };
  if *den <= 0 {
    return None;
  }
  let at_infinity = matches!(x0, Expr::Identifier(s) if s == "Infinity");
  let base = if at_infinity || tf_is_zero(x0) {
    x.clone()
  } else {
    unevaluated("Plus", &[x.clone(), neg1(x0.clone())])
  };
  let exponent = |n: i128| -> Expr {
    let (n, d) = if at_infinity { (-n, *den) } else { (n, *den) };
    let (mut a, mut b) = (n.abs(), d);
    while b != 0 {
      (a, b) = (b, a % b);
    }
    let g = a.max(1);
    if d / g == 1 {
      Expr::Integer(n / g)
    } else {
      call("Rational", vec![Expr::Integer(n / g), Expr::Integer(d / g)])
    }
  };
  let power = |n: i128| -> Option<Expr> {
    match exponent(n) {
      Expr::Integer(0) => None,
      Expr::Integer(1) => Some(base.clone()),
      e => Some(unevaluated("Power", &[base.clone(), e])),
    }
  };
  let mut terms: Vec<Expr> = Vec::new();
  for (k, c) in coeffs.iter().enumerate() {
    if tf_is_zero(c) {
      continue;
    }
    let term = match (power(nmin + k as i128), c) {
      (None, c) => c.clone(),
      (Some(p), Expr::Integer(1)) => p,
      (Some(p), Expr::Integer(-1)) => neg1(p),
      (Some(p), c) => unevaluated("Times", &[c.clone(), p]),
    };
    terms.push(term);
  }
  let order = exponent(*nmax);
  Some((terms, base, order))
}

fn tf_series_data(args: &[Expr]) -> Option<Expr> {
  let (terms, base, order) = series_data_terms(args)?;
  let order = match order {
    Expr::Integer(0) => tf_string("1"),
    Expr::Integer(1) => tf(&base),
    e => tf(&unevaluated("Power", &[base, e])),
  };
  let order_term =
    tf_row(vec![tf_string("O"), tf_string("("), order, tf_string(")")]);
  if terms.is_empty() {
    return Some(order_term);
  }
  let mut items = if let [only] = &terms[..] {
    vec![tf(only)]
  } else {
    match tf_plus(&unevaluated("Plus", &terms)) {
      Expr::FunctionCall { ref name, ref args }
        if name == "RowBox" && matches!(&args[..], [Expr::List(_)]) =>
      {
        let Expr::List(items) = &args[0] else {
          unreachable!("guarded by the match arm")
        };
        items.to_vec()
      }
      other => vec![other],
    }
  };
  items.push(tf_string("+"));
  items.push(order_term);
  Some(tf_row(items))
}

/// The argument lists of an angular-momentum coupling symbol: three
/// `{j, m}` pairs (`ClebschGordan`, `ThreeJSymbol`; `len` 2) or two
/// `{j₁, j₂, j₃}` triples (`SixJSymbol`; `len` 3).
fn tf_angular_pairs(args: &[Expr], len: usize) -> Option<Vec<&[Expr]>> {
  let count = if len == 2 { 3 } else { 2 };
  if args.len() != count {
    return None;
  }
  args
    .iter()
    .map(|arg| match arg {
      Expr::List(items) if items.len() == len => Some(&items[..]),
      _ => None,
    })
    .collect()
}

fn tf_call(name: &str, args: &[Expr]) -> Expr {
  if let Some(boxed) = root_approximation_box(name, args) {
    return boxed;
  }
  // A number format around a `Style` or `Text` typesets as that wrapper
  // around the formatted number, keeping its color and weight.
  if let Some(hoisted) =
    crate::functions::graphics::hoist_style_out_of_number_form(
      &Expr::FunctionCall {
        name: name.to_string(),
        args: args.to_vec().into(),
      },
    )
  {
    return tf(&hoisted);
  }
  match name {
    // `RawBoxes[boxes]` is already typeset: its boxes are used as they are.
    // `DisplayForm[boxes]` shows its boxes typeset, just like `RawBoxes`:
    // `DisplayForm[RowBox[{"(", FractionBox["a", "2"], ")"}]]` is `(a/2)`.
    "RawBoxes" if args.len() == 1 => args[0].clone(),
    // A picture is set as itself (`GraphicsBox`), in every form: its
    // primitives are not typeset as math (`RGBColor[0, 2/3, 0]` is no
    // fraction).
    "Graphics" | "Graphics3D" => expr_to_box_form(&Expr::FunctionCall {
      name: name.to_string(),
      args: args.to_vec().into(),
    }),
    "DisplayForm" if args.len() == 1 => display_form_boxes_in(&args[0], true),
    "And" | "Or" | "Xor" if args.len() > 1 => tf_logic(name, args),
    // `a | b | c` keeps its infix bar (`P(X | A)` for a conditional
    // probability) instead of falling back to `Alternatives(a, b, c)`.
    "Alternatives" if args.len() > 1 => {
      let mut parts = Vec::new();
      for (i, a) in args.iter().enumerate() {
        if i > 0 {
          parts.push(tf_string("|"));
        }
        parts.push(tf_operand(a));
      }
      tf_row(parts)
    }
    // `Inequality[a, Less, b, LessEqual, c]` is the chain `a < b ≤ c`.
    "Inequality"
      if args.len() >= 5
        && args.len() % 2 == 1
        && args.iter().skip(1).step_by(2).all(
          |op| matches!(op, Expr::Identifier(o) if tf_comparison_glyph(o).is_some()),
        ) =>
    {
      let mut parts = vec![tf(&args[0])];
      for pair in args[1..].chunks(2) {
        if let Expr::Identifier(o) = &pair[0] {
          parts.push(tf_string(tf_comparison_glyph(o).unwrap()));
        }
        parts.push(tf(&pair[1]));
      }
      tf_row(parts)
    }
    _ if args.len() == 2 && assignment_operator(name).is_some() => {
      tf_row(vec![
        tf(&args[0]),
        tf_string(assignment_operator(name).unwrap()),
        tf(&args[1]),
      ])
    }
    // A quantity reads as its magnitude and abbreviated unit (`9. Å`), as
    // in `StandardForm`.
    "Quantity" if args.len() == 2 => {
      // The unit is text, not a symbol: quote its strings so a one-letter
      // unit (`m`) stays upright instead of becoming an italic variable.
      fn quote_strings(b: &Expr) -> Expr {
        match b {
          Expr::String(s) if !s.starts_with('"') => {
            Expr::String(format!("\"{s}\""))
          }
          Expr::List(items) => {
            Expr::List(items.iter().map(quote_strings).collect())
          }
          Expr::FunctionCall { name, args } => {
            call(name, args.iter().map(quote_strings).collect())
          }
          other => other.clone(),
        }
      }
      let mut parts = vec![tf(&args[0]), str_expr(" ")];
      parts.push(quote_strings(&unit_to_box_form(&args[1], &args[0])));
      row_box(parts)
    }
    // A number-display form around a quantity formats its magnitude and
    // keeps the unit: `NumberForm[Quantity[8.998, "Angstroms"], 3]` is `9. Å`.
    _ if let Some(q) = number_form_of_quantity(name, args) => tf(&q),
    // A number-display form around a matrix typesets like the matrix does
    // in `TraditionalForm` — a parenthesized grid — with each entry shown
    // as the form formats it (`TraditionalForm[NumberForm[m, {3, 2}]]`).
    "NumberForm" | "ScientificForm" | "EngineeringForm"
      if matches!(args.first(), Some(Expr::List(items)) if tf_is_matrix(items))
        && number_display_form_box(name, args).is_some() =>
    {
      tf_number_display_matrix(name, args)
        .or_else(|| number_display_form_box(name, args))
        .unwrap()
    }
    // Number-display forms typeset as the formatted number itself, not as a
    // `NumberForm(…)` call — `TraditionalForm[NumberForm[x, {4, 1}]]` is how a
    // Demonstration labels a readout.
    "NumberForm" | "ScientificForm" | "EngineeringForm" | "PaddedForm"
      if number_display_form_box(name, args).is_some() =>
    {
      number_display_form_box(name, args).unwrap()
    }
    // `PaddedForm`/`AccountingForm` typeset as their formatted number, like
    // the number-display forms above; a complex value keeps its imaginary
    // unit as the traditional `i` after the formatted parts.
    "PaddedForm" | "AccountingForm"
      if padded_form_box(name, args).is_some() =>
    {
      padded_form_box(name, args).unwrap()
    }
    // A number-display form whose digit specification is no digit count
    // (`PaddedForm[1, Text[3]]`, what mapping a styling function over
    // `PaddedForm[1, 3]` makes) cannot format its number, so it typesets
    // just the number.
    "NumberForm" | "ScientificForm" | "EngineeringForm" | "PaddedForm"
    | "AccountingForm"
      if args.len() >= 2
        && is_number_expr(&args[0])
        && !matches!(
          &args[1],
          Expr::Integer(_)
            | Expr::List(_)
            | Expr::Rule { .. }
            | Expr::RuleDelayed { .. }
        )
        && !matches!(&args[1], Expr::Identifier(s)
          if matches!(s.as_str(), "Infinity" | "Automatic")) =>
    {
      tf(&args[0])
    }
    // A number-display form around another one (`NumberForm[NumberForm[x, 3],
    // {3, 2}]`, what a helper `nf[n_] := NumberForm[n, {3, 2}]` makes of an
    // already formatted number) typesets as the text the formatter yields.
    "NumberForm" | "ScientificForm" | "EngineeringForm"
      if matches!(args.first(),
        Some(Expr::FunctionCall { name: n, .. })
          if matches!(n.as_str(), "NumberForm" | "ScientificForm"
            | "EngineeringForm" | "PaddedForm" | "AccountingForm"))
        && padded_form_box(name, args).is_some() =>
    {
      padded_form_box(name, args).unwrap()
    }
    // An exact rational is left as it is by the number-display forms
    // (`NumberForm[287/50, 3]` stays `287/50`), so it typesets as the fraction.
    "NumberForm" | "ScientificForm" | "EngineeringForm" | "PaddedForm"
    | "AccountingForm"
      if matches!(args.first(),
        Some(Expr::FunctionCall { name: n, .. }) if n == "Rational") =>
    {
      tf(&args[0])
    }
    // A number-display form around an expression that is no number itself
    // (`NumberForm[HoldForm[z == 3.25 x], {3, 1}]`) formats each
    // approximate number inside it and typesets the rest as usual; with no
    // such number it typesets just its content.
    "NumberForm" | "ScientificForm" | "EngineeringForm"
      if !args.is_empty()
        && !matches!(args[0], Expr::List(_))
        && !is_number_expr(&args[0])
        && !is_number_display_call(&args[0]) =>
    {
      let formatted = format_reals_with(&args[0], name, &args[1..]);
      call("TagBox", vec![tf(&formatted), number_display_tag(name, &args[1..])])
    }
    // `PolynomialForm[p, TraditionalOrder -> False]` sets the sums of `p`
    // in their standard, ascending order instead of the descending one
    // TraditionalForm uses; `True` and the default `Automatic` keep that
    // descending order. The boxes are tagged with the wrapper (see
    // `polynomial_form_tag`).
    "PolynomialForm"
      if !args.is_empty()
        && args[1..].iter().all(|a| matches!(a, Expr::Rule { .. })) =>
    {
      let inner = if polynomial_form_order(&args[1..]) == Some(false) {
        struct Reset(bool);
        impl Drop for Reset {
          fn drop(&mut self) {
            TF_HELD.set(self.0);
          }
        }
        let _reset = Reset(TF_HELD.replace(true));
        tf(&args[0])
      } else {
        tf(&args[0])
      };
      call("TagBox", vec![inner, polynomial_form_tag(&args[1..])])
    }
    // `HoldForm` leaves a mark on the box tree — a `TagBox` naming it — so
    // the boxes still say the expression was held; it draws as its content.
    "HoldForm" | "HoldCompleteForm" if args.len() == 1 => {
      struct Reset(bool);
      impl Drop for Reset {
        fn drop(&mut self) {
          TF_HELD.set(self.0);
        }
      }
      let inner = {
        let _reset = Reset(TF_HELD.replace(true));
        tf(&args[0])
      };
      call("TagBox", vec![inner, id_expr(name)])
    }
    // Wrappers that only hold or re-label their content: typeset what is
    // inside them.
    "HoldComplete" | "Defer" | "Identity"
    | "TraditionalForm" | "StandardForm" | "DisplayForm" | "OutputForm"
    | "Text"
      if args.len() == 1 =>
    {
      tf(&args[0])
    }
    // `Style` carries its directives into the box tree as a `StyleBox`,
    // with `StripOnInput -> False` so they survive being read back.
    // In box text the body is boxed as an expression, so a string keeps its
    // quotes and reads back as a string.
    "Style" | "StyleForm" if !args.is_empty() => {
      let boxed = || {
        if TF_BOX_TEXT.get() {
          tf(&args[0])
        } else {
          tf_display(&args[0])
        }
      };
      // A `TextAlignment` sets the lines a `"\n"` breaks a `Row` into.
      let alignment = args[1..].iter().rev().find_map(|o| match o {
        Expr::Rule {
          pattern,
          replacement,
        } if matches!(pattern.as_ref(), Expr::Identifier(k) if k == "TextAlignment") => {
          match replacement.as_ref() {
            Expr::Identifier(a) if matches!(a.as_str(), "Left" | "Right" | "Center") => {
              Some(a.clone())
            }
            _ => None,
          }
        }
        _ => None,
      });
      let body = match alignment {
        Some(a) => with_tf_text_alignment(a, boxed),
        None => boxed(),
      };
      let mut style_args = vec![body];
      style_args.extend(args[1..].iter().cloned());
      style_args.push(rule_expr(id_expr("StripOnInput"), bool_expr(false)));
      call("StyleBox", style_args)
    }
    // `Framed[expr, opts…]` boxes as a `FrameBox` that keeps its options
    // (`Background`, `FrameStyle`, …), as `ToBoxes` writes it.
    "Framed" if !args.is_empty() => {
      let body = if TF_BOX_TEXT.get() {
        tf(&args[0])
      } else {
        tf_display(&args[0])
      };
      framed_box(body, &args[1..])
    }
    // `Pane[expr, size, opts…]` boxes as a `PaneBox` sized by `ImageSize`.
    "Pane" if !args.is_empty() => {
      let body = if TF_BOX_TEXT.get() {
        tf(&args[0])
      } else {
        tf_display(&args[0])
      };
      pane_box(body, &args[1..])
    }
    // `Spacer[w]` / `Spacer[{w, h}]` box as the FrontEnd's blank templates.
    "Spacer" if spacer_template_box(args).is_some() => {
      spacer_template_box(args).expect("checked by the guard")
    }
    // `Invisible[expr]` keeps the room `expr` takes but draws nothing: its
    // box is the content's, with `ShowContents -> False`.
    "Invisible" if args.len() == 1 => {
      let body = if TF_BOX_TEXT.get() {
        tf(&args[0])
      } else {
        tf_display(&args[0])
      };
      call(
        "StyleBox",
        vec![
          body,
          rule_expr(id_expr("ShowContents"), bool_expr(false)),
          rule_expr(id_expr("StripOnInput"), bool_expr(false)),
        ],
      )
    }
    // In box *text* a `Row` is the FrontEnd's row template: `RowDefault` for
    // the plain form, and one of two separator variants — the plural one
    // carries a string separator twice, as the text it draws and as the
    // literal it was written as. Its parts are boxed as expressions, so a
    // string keeps its quotes and the text reads back as the same `Row`.
    "Row"
      if TF_BOX_TEXT.get()
        && (1..=2).contains(&args.len())
        && matches!(args[0], Expr::List(_)) =>
    {
      let Expr::List(items) = &args[0] else {
        unreachable!("guarded by the match arm")
      };
      let parts = items.iter().map(tf);
      let (template, elements): (&str, Vec<Expr>) = match args.get(1) {
        Some(sep @ Expr::String(text)) => (
          "RowWithSeparators",
          [tf_string(text), tf(sep)]
            .into_iter()
            .chain(parts)
            .collect(),
        ),
        Some(sep) => (
          "RowWithSeparator",
          std::iter::once(tf(sep)).chain(parts).collect(),
        ),
        None => ("RowDefault", parts.collect()),
      };
      call(
        "TemplateBox",
        vec![call("List", elements), str_expr(template)],
      )
    }
    // `Column[{a, b, …}]` stacks its items, each typeset on its own line
    // (a string item contributes its text), instead of printing the call.
    "Column"
      if !TF_BOX_TEXT.get() && matches!(args.first(), Some(Expr::List(_))) =>
    {
      let Some(Expr::List(items)) = args.first() else {
        unreachable!("guarded by the match arm")
      };
      let rows: Vec<Expr> = items
        .iter()
        .map(|item| Expr::List(vec![tf_display(item)].into()))
        .collect();
      // A column sets its items flush left unless its alignment
      // (`Column[{…}, Center]`, `Alignment -> Right`) says otherwise.
      use crate::functions::graphics::ColumnAlignment;
      let side = match crate::functions::graphics::column_alignment(args)
        .unwrap_or(ColumnAlignment::Left)
      {
        ColumnAlignment::Left => Some("Left"),
        ColumnAlignment::Right => Some("Right"),
        ColumnAlignment::Center => None,
      };
      let mut grid = vec![Expr::List(rows.into())];
      if let Some(side) = side {
        grid.push(Expr::Rule {
          pattern: Box::new(Expr::Identifier("ColumnAlignments".into())),
          replacement: Box::new(Expr::List(
            vec![Expr::Identifier(side.into())].into(),
          )),
        });
      }
      tf_box("GridBox", grid)
    }
    // In box text a `Grid` is the FrontEnd's tagged grid box, as in
    // StandardForm, its items boxed as expressions, so the text reads back
    // as the same `Grid` (and draws as a grid, not `Grid[(…)]`).
    "Grid"
      if TF_BOX_TEXT.get()
        && args.len() == 1
        && matches!(&args[0], Expr::List(rows)
          if !rows.is_empty() && rows.iter().all(|r| matches!(r, Expr::List(_)))) =>
    {
      let Expr::List(rows) = &args[0] else {
        unreachable!("guarded by the match arm")
      };
      grid_tag_box(rows, tf)
    }
    // `Grid[{{a, b}, {c, d}}]` lays its items out in rows and columns, each
    // typeset in place (a string item contributes its text), instead of
    // printing the call around a parenthesized matrix. Options after the
    // rows (`Grid[{…}, ItemSize -> {{8, 4}, Automatic}]`) style the grid
    // rather than being printed: `ItemSize` becomes the box's
    // `GridBoxItemSize`, which sets the columns' minimum widths.
    "Grid"
      if !TF_BOX_TEXT.get()
        && matches!(args.first(), Some(Expr::List(_)))
        && args[1..].iter().all(|o| {
          matches!(o, Expr::Rule { .. } | Expr::RuleDelayed { .. })
        }) =>
    {
      let Some(Expr::List(rows)) = args.first() else {
        unreachable!("guarded by the match arm")
      };
      let item_size = args[1..].iter().rev().find_map(|o| match o {
        Expr::Rule {
          pattern,
          replacement,
        }
        | Expr::RuleDelayed {
          pattern,
          replacement,
        } if matches!(pattern.as_ref(), Expr::Identifier(k) if k == "ItemSize") => {
          Some(replacement.as_ref())
        }
        _ => None,
      });
      let rows: Vec<Expr> = rows
        .iter()
        .map(|row| match row {
          Expr::List(cells) => {
            Expr::List(cells.iter().map(tf_display).collect())
          }
          other => Expr::List(vec![tf_display(other)].into()),
        })
        .collect();
      let mut grid = vec![Expr::List(rows.into())];
      if let Some(size) = item_size {
        // A single size applies to every column and row (`{{s}}` cycles
        // it); `{w, h}` gives the columns' and the rows' sizes, each a
        // list of successive sizes or one size for all.
        let all = |s: &Expr| match s {
          Expr::List(_) => s.clone(),
          other => {
            Expr::List(vec![Expr::List(vec![other.clone()].into())].into())
          }
        };
        let (cols, rows) = match size {
          Expr::List(dims) if dims.len() == 2 => (all(&dims[0]), all(&dims[1])),
          other => (all(other), all(other)),
        };
        let rule = |k: &str, v: Expr| Expr::Rule {
          pattern: Box::new(str_expr(k)),
          replacement: Box::new(v),
        };
        grid.push(Expr::Rule {
          pattern: Box::new(Expr::Identifier("GridBoxItemSize".into())),
          replacement: Box::new(Expr::List(
            vec![rule("Columns", cols), rule("Rows", rows)].into(),
          )),
        });
      }
      tf_box("GridBox", grid)
    }
    // `Infix`, `Prefix` and `Postfix` lay out as in StandardForm, their
    // parts in TraditionalForm boxes.
    "Infix"
      if args.len() <= 2
        && let Some(layout) = crate::syntax::infix_layout(args) =>
    {
      interpretation_box_of(infix_row(&layout, &tf), &call(name, args.to_vec()))
    }
    "Prefix" | "Postfix"
      if args.len() <= 2
        && crate::syntax::prefix_postfix_parts(args).is_some() =>
    {
      interpretation_box_of(
        prefix_postfix_row(name, args, &tf),
        &call(name, args.to_vec()),
      )
    }
    // `StringForm["template", args…]` typesets with its slots filled: the
    // template's literal runs and each argument's own boxes, set side by
    // side exactly like the `Row` of those parts (so a fraction argument
    // stacks and a `Style` argument keeps its color) rather than as the
    // unevaluated `StringForm[…]` call.
    "StringForm" if matches!(args.first(), Some(Expr::String(_))) => {
      let Some(Expr::String(template)) = args.first() else {
        unreachable!()
      };
      let parts =
        crate::functions::string_ast::string_form_parts(template, &args[1..]);
      tf_call("Row", &[Expr::List(parts.into())])
    }
    // `Row[{a, b, …}]` concatenates its parts; `Row[{…}, sep]` joins them
    // with the separator. A row *displays* its parts, so a string item
    // contributes its text — that is what makes
    // `Row[{Style["p", Italic], "(", x, ")"}]` read as `p(x)`.
    "Row" if !args.is_empty() => {
      let parts: Vec<Expr> = match &args[0] {
        Expr::List(items) => items.to_vec(),
        other => vec![other.clone()],
      };
      // A string item carrying `\n` breaks the row: what follows the
      // newline continues on the next line. Stack the lines as a one-column
      // grid of rows instead of laying the break out inline.
      if args.len() == 1
        && parts
          .iter()
          .any(|p| matches!(p, Expr::String(s) if s.starts_with('\n') || s.ends_with('\n')))
      {
        let mut lines: Vec<Vec<Expr>> = vec![Vec::new()];
        for p in &parts {
          match p {
            Expr::String(s) if s.starts_with('\n') || s.ends_with('\n') => {
              for (k, seg) in s.split('\n').enumerate() {
                if k > 0 {
                  lines.push(Vec::new());
                }
                if !seg.is_empty() {
                  lines
                    .last_mut()
                    .unwrap()
                    .push(tf_display(&str_expr(seg)));
                }
              }
            }
            other => lines.last_mut().unwrap().push(tf_display(other)),
          }
        }
        let rows: Vec<Expr> = lines
          .into_iter()
          .map(|line| {
            let cell = if line.is_empty() {
              tf_string(" ")
            } else {
              tf_row(line)
            };
            Expr::List(vec![cell].into())
          })
          .collect();
        // A `TextAlignment` around the row (`Text[Row[…]]` sets its lines
        // flush left, as a paragraph) aligns the lines in their block.
        let mut grid_args = vec![Expr::List(rows.into())];
        if let Some(side) = TF_TEXT_ALIGNMENT.with(|a| a.borrow().clone())
          && side != "Center"
        {
          grid_args.push(rule_expr(
            id_expr("ColumnAlignments"),
            Expr::List(vec![id_expr(&side)].into()),
          ));
        }
        return tf_box("GridBox", grid_args);
      }
      // A rule in separator position is an option, not a separator.
      let sep = args
        .get(1)
        .filter(|a| !crate::syntax::is_rule_expr(a))
        .map(tf_display);
      let mut items: Vec<Expr> = Vec::with_capacity(parts.len() * 2);
      for (i, p) in parts.iter().enumerate() {
        if i > 0
          && let Some(s) = &sep
        {
          items.push(s.clone());
        }
        items.push(tf_display(p));
      }
      tf_row(items)
    }
    // The binomial coefficient is its two arguments stacked in
    // parentheses: (n over k).
    "Binomial" if args.len() == 2 => tf_row(vec![
      tf_string("("),
      tf_box(
        "GridBox",
        vec![Expr::List(
          vec![
            Expr::List(vec![tf(&args[0])].into()),
            Expr::List(vec![tf(&args[1])].into()),
          ]
          .into(),
        )],
      ),
      tf_string(")"),
    ]),
    // The Stirling numbers are their letter (an upright `S` for the first
    // kind, a script `𝒮` for the second) with the first argument as a
    // subscript and the parenthesized second one as a superscript.
    "StirlingS1" | "StirlingS2" if args.len() == 2 => tf_box(
      "SubsuperscriptBox",
      vec![
        tf_string(if name == "StirlingS1" { "S" } else { "\u{F782}" }),
        tf(&args[0]),
        tf_row(vec![tf_string("("), tf(&args[1]), tf_string(")")]),
      ],
    ),
    // `InputForm[expr]` keeps its one-line input text inside traditional
    // typesetting (`1/2` stays linear), the boxes StandardForm gives it.
    "InputForm" if args.len() == 1 => {
      expr_to_box_form(&unevaluated(name, args))
    }
    // The Clebsch–Gordan coefficient is the bracket of the uncoupled and
    // the coupled state: `⟨j₁ j₂ m₁ m₂ | j₁ j₂ j m⟩`.
    "ClebschGordan" if tf_angular_pairs(args, 2).is_some() => {
      let p = tf_angular_pairs(args, 2).unwrap();
      let spaced = |items: [&Expr; 4]| {
        let mut row = Vec::with_capacity(7);
        for (i, item) in items.into_iter().enumerate() {
          if i > 0 {
            row.push(tf_string(" "));
          }
          row.push(tf(item));
        }
        tf_row(row)
      };
      tf_row(vec![
        tf_string("\u{2329}"),
        spaced([&p[0][0], &p[1][0], &p[0][1], &p[1][1]]),
        tf_string("\u{F432}"),
        spaced([&p[0][0], &p[1][0], &p[2][0], &p[2][1]]),
        tf_string("\u{232A}"),
      ])
    }
    // The Wigner 3-j symbol stacks its momenta over their projections in
    // parentheses, the 6-j symbol its two triples in braces.
    "ThreeJSymbol" if tf_angular_pairs(args, 2).is_some() => {
      let p = tf_angular_pairs(args, 2).unwrap();
      let row = |k: usize| -> Expr {
        Expr::List(p.iter().map(|pair| tf(&pair[k])).collect())
      };
      tf_row(vec![
        tf_string("("),
        tf_box("GridBox", vec![Expr::List(vec![row(0), row(1)].into())]),
        tf_string(")"),
      ])
    }
    "SixJSymbol" if tf_angular_pairs(args, 3).is_some() => {
      let p = tf_angular_pairs(args, 3).unwrap();
      let rows: Vec<Expr> = p
        .iter()
        .map(|triple| Expr::List(triple.iter().map(tf).collect()))
        .collect();
      tf_row(vec![
        tf_string("{"),
        tf_box("GridBox", vec![Expr::List(rows.into())]),
        tf_string("}"),
      ])
    }
    // Generalized hypergeometric functions: ₚFₙ(a₁, …; b₁, …; z), with a
    // tilde over the F for the regularized ones.
    "Hypergeometric0F1" | "Hypergeometric0F1Regularized" if args.len() == 2 => {
      tf_hypergeometric(name, &[], &args[..1], &args[1])
    }
    "Hypergeometric1F1" | "Hypergeometric1F1Regularized" if args.len() == 3 => {
      tf_hypergeometric(name, &args[..1], &args[1..2], &args[2])
    }
    "Hypergeometric2F1" | "Hypergeometric2F1Regularized" if args.len() == 4 => {
      tf_hypergeometric(name, &args[..2], &args[2..3], &args[3])
    }
    "HypergeometricPFQ" | "HypergeometricPFQRegularized"
      if args.len() == 3
        && matches!(&args[0], Expr::List(_))
        && matches!(&args[1], Expr::List(_)) =>
    {
      let (Expr::List(upper), Expr::List(lower)) = (&args[0], &args[1]) else {
        unreachable!("guarded by the match arm")
      };
      tf_hypergeometric(name, upper, lower, &args[2])
    }
    "Sqrt" if args.len() == 1 => tf_box("SqrtBox", vec![tf(&args[0])]),
    "Piecewise"
      if (1..=2).contains(&args.len())
        && matches!(&args[0], Expr::List(cases)
          if cases.iter().all(|c| matches!(c, Expr::List(vc) if vc.len() == 2))) =>
    {
      tf_piecewise(args)
    }
    "Power" if args.len() == 2 => tf_power(&args[0], &args[1]),
    // A negative rational sets its sign before the bar, `-5/2` as
    // `RowBox[{"-", FractionBox["5", "2"]}]`, as in StandardForm.
    "Rational" if args.len() == 2 => match &args[0] {
      Expr::Integer(p) if *p < 0 => tf_row(vec![
        tf_string("-"),
        tf_fraction(&Expr::Integer(-p), &args[1]),
      ]),
      Expr::BigInteger(p) if p.sign() == num_bigint::Sign::Minus => tf_row(vec![
        tf_string("-"),
        tf_fraction(&Expr::BigInteger(-p), &args[1]),
      ]),
      _ => tf_fraction(&args[0], &args[1]),
    },
    "Times" if args.len() >= 2 => tf_times(&unevaluated("Times", args)),
    "Plus" if args.len() >= 2 => tf_plus(&unevaluated("Plus", args)),
    "Divide" if args.len() == 2 => tf_fraction(&args[0], &args[1]),
    // `a ≈ b ≈ …` is written infix, like the comparison operators.
    "TildeTilde" if args.len() >= 2 => {
      let mut parts = Vec::with_capacity(args.len() * 2 - 1);
      for (i, arg) in args.iter().enumerate() {
        if i > 0 {
          parts.push(tf_string("\u{2248}"));
        }
        parts.push(tf(arg));
      }
      tf_row(parts)
    }
    "Sum" if args.len() >= 2 => tf_big_operator("\u{2211}", args), // ∑
    "Product" if args.len() >= 2 => tf_big_operator("\u{220F}", args), // ∏
    "Integrate" if args.len() >= 2 => tf_integrate(args),
    "D" if args.len() >= 2 => tf_derivative("D", "\u{2202}", args), // ∂
    "Dt" if args.len() >= 2 => tf_derivative("Dt", "\u{2146}", args), // ⅆ
    // The total differential `ⅆx`, the same way `DifferentialD` is drawn.
    "Dt" if args.len() == 1 => tf_row(vec![
      call("TagBox", vec![tf_string("\u{2146}"), id_expr("Dt")]),
      tf(&args[0]),
    ]),
    "Abs" if args.len() == 1 => {
      tf_row(vec![tf_string("|"), tf(&args[0]), tf_string("|")])
    }
    "BracketingBar" if args.len() == 1 => {
      tf_row(vec![tf_string("|"), tf(&args[0]), tf_string("|")])
    }
    "DoubleBracketingBar" if args.len() == 1 => tf_row(vec![
      tf_string("\u{2016}"),
      tf(&args[0]),
      tf_string("\u{2016}"),
    ]),
    "Det" if args.len() == 1 => {
      if let Expr::List(rows) = &args[0]
        && tf_is_matrix(rows)
      {
        tf_row(vec![tf_string("|"), tf_matrix_grid(rows), tf_string("|")])
      } else {
        // Any other determinant is set between the same bars: `|λ I - A|`.
        tf_row(vec![tf_string("|"), tf(&args[0]), tf_string("|")])
      }
    }
    // Floor and ceiling brackets: `⌊x⌋`, `⌈x⌉`.
    "Floor" if args.len() == 1 => {
      tf_row(vec![tf_string("\u{230A}"), tf(&args[0]), tf_string("\u{230B}")])
    }
    "Ceiling" if args.len() == 1 => {
      tf_row(vec![tf_string("\u{2308}"), tf(&args[0]), tf_string("\u{2309}")])
    }
    // `‖x‖`, and the p-norm `‖x‖ₚ`.
    "Norm" if (1..=2).contains(&args.len()) => {
      let bars = tf_row(vec![
        tf_string("\u{2016}"),
        tf(&args[0]),
        tf_string("\u{2016}"),
      ]);
      match args.get(1) {
        Some(p) => tf_box("SubscriptBox", vec![bars, tf(p)]),
        None => bars,
      }
    }
    // The conjugate, transpose and Hermitian adjoint are postfix marks,
    // `z*`, `Aᵀ`, `A†`, set through the FrontEnd's superscript template:
    // `TemplateBox[{z}, "Conjugate", SyntaxForm -> SuperscriptBox]`. A
    // transpose with a permutation uses the `"Transpose2"` template.
    "Conjugate" | "Transpose" | "ConjugateTranspose"
      if args.len() == 1 || (args.len() == 2 && name != "Conjugate") =>
    {
      let mut parts = vec![tf_script_base(&args[0])];
      parts.extend(args[1..].iter().map(tf));
      let tag = if args.len() == 2 {
        format!("{name}2")
      } else {
        name.to_string()
      };
      tf_box(
        "TemplateBox",
        vec![
          Expr::List(parts.into()),
          tf_string(&tag),
          crate::helpers::rule_expr(
            Expr::Identifier("SyntaxForm".to_string()),
            Expr::Identifier("SuperscriptBox".to_string()),
          ),
        ],
      )
    }
    _ if args.len() >= 2 && tf_infix_glyph(name).is_some() => {
      tf_infix(name, args)
    }
    // The prefix `±x` / `∓x` signs its operand like a unary minus, so a sum
    // operand is parenthesized: `±(a + b)`.
    "PlusMinus" | "MinusPlus" if args.len() == 1 => tf_row(vec![
      tf_string(tf_infix_glyph(name).unwrap_or_default()),
      tf_factor_boxed(&args[0]),
    ]),
    "ForAll" | "Exists" | "NotExists" if (2..=3).contains(&args.len()) => {
      tf_quantifier(name, args)
    }
    // `ⅆx`, the differential an integrand is written with.
    "DifferentialD" if args.len() == 1 => {
      tf_row(vec![tf_string("\u{2146}"), tf(&args[0])])
    }
    "Surd" if args.len() == 2 => {
      tf_box("RadicalBox", vec![tf(&args[0]), tf(&args[1])])
    }
    // The multinomial coefficient `(n; k₁, k₂, …)` with `n` the sum of the
    // `kᵢ`.
    "Multinomial" if !args.is_empty() => {
      let total = if args.len() == 1 {
        tf(&args[0])
      } else {
        tf_plus(&unevaluated("Plus", args))
      };
      let mut parts = vec![tf_row(vec![total, tf_string(";"), tf(&args[0])])];
      for a in &args[1..] {
        parts.push(tf_string(","));
        parts.push(tf(a));
      }
      tf_row(vec![tf_string("("), tf_row(parts), tf_string(")")])
    }
    "LaplaceTransform" if args.len() == 3 => {
      tf_integral_transform("\u{2112}", false, args)
    }
    "InverseLaplaceTransform" if args.len() == 3 => {
      tf_integral_transform("\u{2112}", true, args)
    }
    "FourierTransform" if args.len() == 3 => {
      tf_integral_transform("\u{2131}", false, args)
    }
    "InverseFourierTransform" if args.len() == 3 => {
      tf_integral_transform("\u{2131}", true, args)
    }
    // Special functions with a letter of their own: `K(m)`, `E(m)`, `ψ(z)`,
    // the polygamma `ψ⁽ⁿ⁾(z)` and the k-th prime `pₖ`.
    "EllipticK" | "EllipticE" if args.len() == 1 => {
      let letter = if name == "EllipticK" { "K" } else { "E" };
      tf_applied(tf_string(letter), args)
    }
    "PolyGamma" if args.len() == 1 => tf_applied(tf_string("\u{03C8}"), args),
    "PolyGamma" if args.len() == 2 => tf_applied(
      tf_box(
        "SuperscriptBox",
        vec![tf_string("\u{03C8}"), tf_parens(tf(&args[0]))],
      ),
      &args[1..],
    ),
    // The inverse trigonometric and hyperbolic functions are written as the
    // function to the power -1: `tan⁻¹(x)`, `sinh⁻¹(x)`.
    "ArcSin" | "ArcCos" | "ArcTan" | "ArcCot" | "ArcSec" | "ArcCsc"
    | "ArcSinh" | "ArcCosh" | "ArcTanh" | "ArcCoth" | "ArcSech" | "ArcCsch"
      if args.len() == 1 =>
    {
      let base = name.strip_prefix("Arc").unwrap_or(name).to_lowercase();
      tf_applied(
        tf_box(
          "SuperscriptBox",
          vec![
            tf_string(&base),
            tf_row(vec![tf_string("-"), tf_string("1")]),
          ],
        ),
        args,
      )
    }
    "Prime" if args.len() == 1 => {
      tf_box("SubscriptBox", vec![tf_string("p"), tf(&args[0])])
    }
    "SeriesData" if tf_series_data(args).is_some() => {
      tf_series_data(args).unwrap()
    }
    // In box text a matrix is wolframscript's MatrixForm template: the
    // bracketed grid with its spacing options, word joiners inside the
    // parentheses, tagged with the function that reads it back.
    "MatrixForm" if args.len() == 1 && TF_BOX_TEXT.get() => {
      let dense =
        crate::functions::list_helpers_ast::densify_sparse_array(&args[0]);
      if let Expr::List(items) = dense.as_ref().unwrap_or(&args[0])
        && let Some(layout) = tf_matrixform_rows(items)
      {
        matrixform_template_box(&layout, &tf)
      } else {
        tf(&args[0])
      }
    }
    "TransformationFunction"
      if transformation_function_boxes(args, tf).is_some() =>
    {
      transformation_function_boxes(args, tf).unwrap()
    }
    "MatrixForm" if args.len() == 1 => {
      let dense =
        crate::functions::list_helpers_ast::densify_sparse_array(&args[0]);
      if let Expr::List(items) = dense.as_ref().unwrap_or(&args[0])
        && let Some(layout) = tf_matrixform_rows(items)
      {
        tf_row(vec![
          tf_string("("),
          tf_matrixform_grid(&layout),
          tf_string(")"),
        ])
      } else {
        tf(&args[0])
      }
    }
    "TableForm" if args.len() == 1 => {
      let dense =
        crate::functions::list_helpers_ast::densify_sparse_array(&args[0]);
      if let Expr::List(rows) = dense.as_ref().unwrap_or(&args[0])
        && tf_is_matrix(rows)
      {
        tf_row(vec![tf_string("("), tf_matrix_grid(rows), tf_string(")")])
      } else {
        tf(&args[0])
      }
    }
    // Vector-calculus operators use ∇ notation with the coordinate list as
    // its subscript: Grad → ∇_{x,y} f, Div → ∇_{x,y}·f, Curl → ∇_{x,y}×f,
    // Laplacian → ∇²_{x,y} f.
    "Grad" | "Div" | "Curl" | "Laplacian"
      if args.len() == 2 && matches!(&args[1], Expr::List(_)) =>
    {
      let nabla = tf_string("\u{2207}");
      let vars = tf(&args[1]);
      let op = if name == "Laplacian" {
        tf_box("SubsuperscriptBox", vec![nabla, vars, tf_string("2")])
      } else {
        tf_box("SubscriptBox", vec![nabla, vars])
      };
      let body = tf_factor_boxed(&args[0]);
      match name {
        "Div" => tf_row(vec![op, tf_string("\u{22C5}"), body]),
        "Curl" => tf_row(vec![op, tf_string("\u{00D7}"), body]),
        _ => tf_row(vec![op, body]),
      }
    }
    // Limit[body, x -> x0] → lim_{x→x0} body
    "Limit" if args.len() >= 2 => {
      // A one-sided limit marks its point with the side it is approached
      // from: `x → 0⁺` from above, `x → 0⁻` from below.
      let side = args[2..].iter().find_map(|opt| {
        let (key, value, _) = crate::functions::expr_form::rule_parts(opt)?;
        if !matches!(key, Expr::Identifier(k) if k == "Direction") {
          return None;
        }
        match value {
          Expr::String(s) if s == "FromAbove" => Some("+"),
          Expr::String(s) if s == "FromBelow" => Some("-"),
          Expr::Integer(-1) => Some("+"),
          Expr::Integer(1) => Some("-"),
          Expr::UnaryOp {
            op: UnaryOperator::Minus,
            operand,
          } if matches!(operand.as_ref(), Expr::Integer(1)) => Some("+"),
          _ => None,
        }
      });
      let point = |p: &Expr| match side {
        Some(s) => tf_box("SuperscriptBox", vec![tf(p), tf_string(s)]),
        None => tf(p),
      };
      let sub = match &args[1] {
        Expr::Rule {
          pattern,
          replacement,
        } => {
          tf_row(vec![tf(pattern), tf_string("\u{2192}"), point(replacement)])
        }
        Expr::FunctionCall { name, args: ra }
          if name == "Rule" && ra.len() == 2 =>
        {
          tf_row(vec![tf(&ra[0]), tf_string("\u{2192}"), point(&ra[1])])
        }
        other => tf(other),
      };
      let op = tf_box("UnderscriptBox", vec![tf_string("lim"), sub]);
      let body_box = if tf_needs_paren_factor(&args[0]) {
        tf_parens(tf(&args[0]))
      } else {
        tf(&args[0])
      };
      tf_row(vec![op, tf_thin_space(), body_box])
    }
    // Factorials are written postfix: Factorial[n] → n!, Factorial2[n] → n!!.
    "Factorial" | "Factorial2" if args.len() == 1 => {
      let bang = if name == "Factorial" { "!" } else { "!!" };
      // Anything but an atom or a function value is bracketed: `(4 k)!`.
      let operand = if tf_prec(&args[0]) <= tf_prec(&call(name, args.to_vec()))
      {
        tf_parens(tf(&args[0]))
      } else {
        tf(&args[0])
      };
      tf_row(vec![operand, tf_string(bang)])
    }
    // Integer sequences are a letter indexed by the term: Cₙ, Fₙ, Lₙ, Hₙ,
    // Bₙ, Eₙ — and the partition counts p(n) and q(n).
    "CatalanNumber" | "Fibonacci" | "LucasL" | "HarmonicNumber"
    | "BernoulliB" | "EulerE" | "BellB"
      if args.len() == 1 =>
    {
      let letter = match name {
        "CatalanNumber" => "C",
        "Fibonacci" => "F",
        "LucasL" => "L",
        "HarmonicNumber" => "H",
        "BernoulliB" | "BellB" => "B",
        _ => "E",
      };
      tf_box("SubscriptBox", vec![tf_string(letter), tf(&args[0])])
    }
    "PartitionsP" | "PartitionsQ" if args.len() == 1 => {
      let letter = if name == "PartitionsP" { "p" } else { "q" };
      tf_applied(tf_string(letter), args)
    }
    // The subfactorial is a prefix bang: Subfactorial[n] → !n.
    "Subfactorial" if args.len() == 1 => {
      tf_row(vec![tf_string("!"), tf_factor_boxed(&args[0])])
    }
    // Indexed special functions: Jₙ(x), Pₙᵐ(x), hₙ⁽¹⁾(x), …
    _ if tf_indexed_special(name, args.len()).is_some() => {
      let (letter, fixed_sup, n_vars) =
        tf_indexed_special(name, args.len()).unwrap();
      tf_indexed_call(letter, fixed_sup, n_vars, args)
    }
    "Subscript" if args.len() >= 2 => {
      let sub = tf_comma_seq(args[1..].iter().map(tf)).unwrap();
      tf_box("SubscriptBox", vec![tf(&args[0]), sub])
    }
    "Superscript" if args.len() == 2 => {
      script_template(name, vec![tf(&args[0]), tf(&args[1])])
    }
    // `SuperStar[x]` / `SuperDagger[x]` set the mark as an exponent: `x*`, `x†`.
    "SuperStar" | "SuperDagger" if args.len() == 1 => {
      let mark = if name == "SuperStar" { "*" } else { "\u{2020}" };
      tf_box("SuperscriptBox", vec![tf(&args[0]), tf_string(mark)])
    }
    "Subsuperscript" if args.len() == 3 => {
      script_template(name, vec![tf(&args[0]), tf(&args[1]), tf(&args[2])])
    }
    // `Overscript[a, b]` / `Underscript[a, b]` and their `OverBar`/`UnderBar`
    // accent shorthands — same `…Box` mapping as the StandardForm converter
    // (`expr_to_box_form`), just recursing through `tf` for the pieces.
    "Overscript" | "Underscript" if args.len() == 2 => {
      let box_name = if name == "Overscript" {
        "OverscriptBox"
      } else {
        "UnderscriptBox"
      };
      tf_box(box_name, vec![tf(&args[0]), tf(&args[1])])
    }
    "Underoverscript" if args.len() == 3 => tf_box(
      "UnderoverscriptBox",
      vec![tf(&args[0]), tf(&args[1]), tf(&args[2])],
    ),
    "OverBar" | "UnderBar" if args.len() == 1 => {
      let box_name = if name == "OverBar" {
        "OverscriptBox"
      } else {
        "UnderscriptBox"
      };
      tf_box(box_name, vec![tf(&args[0]), tf_string("_")])
    }
    // `OverHat[x]`, `OverTilde[x]`, `OverDot[x]` and `OverVector[x]` are the
    // other accent shorthands: an `OverscriptBox` over the accent mark, with
    // the vector arrow as `\[RightVector]`.
    "OverHat" | "OverTilde" | "OverDot" | "OverVector" if args.len() == 1 => {
      let mark = match name {
        "OverHat" => "^",
        "OverTilde" => "~",
        "OverDot" => ".",
        _ => "\u{21C0}",
      };
      tf_box("OverscriptBox", vec![tf(&args[0]), tf_string(mark)])
    }
    // `Mod[m, n]` is the infix `m mod n`, with a sum, product or negative
    // operand in parentheses: `Mod[2 x, 7]` reads `(2 x) mod 7`. It boxes
    // as the FrontEnd's template, `TemplateBox[{m, n}, "Mod"]`, which the
    // renderers draw as that row (see `script_template_box`).
    "Mod" if args.len() == 2 => {
      let operand = |e: &Expr| {
        if tf_needs_paren_factor(e) || tf_is_product_node(e) {
          tf_parens(tf(e))
        } else {
          tf(e)
        }
      };
      tf_box(
        "TemplateBox",
        vec![
          Expr::List(vec![operand(&args[0]), operand(&args[1])].into()),
          tf_string("Mod"),
        ],
      )
    }
    // `AngleBracket[a, b]` is typeset as `〈a, b〉`.
    "AngleBracket" if !args.is_empty() => {
      tf_enclosed("\u{2329}", args.iter().map(tf), "\u{232A}")
    }
    // A single-order derivative arrives flattened: `f''[x]` is held as
    // `Derivative[2, f, x]`, so the order leads, the differentiated function
    // follows, and anything after that is what the derivative is applied to.
    // (The multivariate `Derivative[1, 0][f]` keeps its curried shape and is
    // handled in `tf`.)
    "Derivative" if args.len() >= 2 => {
      match tf_derivative_boxes(&args[..1], &args[1]) {
        None => tf_generic_call(name, args),
        Some(boxes) if args.len() == 2 => boxes,
        Some(boxes) => tf_applied(boxes, &args[2..]),
      }
    }
    _ => {
      if let Some(disp) = tf_known_func(name) {
        tf_applied(tf_string(disp), args)
      } else {
        tf_generic_call(name, args)
      }
    }
  }
}

/// `ₚFₙ(a₁, …, aₚ; b₁, …, bₙ; z)` for the hypergeometric function `name`
/// with upper parameters `upper` and lower parameters `lower`.
fn tf_hypergeometric(
  name: &str,
  upper: &[Expr],
  lower: &[Expr],
  z: &Expr,
) -> Expr {
  // `F̃` (with a combining tilde) keeps the subscript at the letter's foot.
  let letter = tf_string(if name.ends_with("Regularized") {
    "F\u{0303}"
  } else {
    "F"
  });
  let head = tf_row(vec![
    tf_box(
      "SubscriptBox",
      vec![tf_string(""), tf_string(&upper.len().to_string())],
    ),
    tf_box(
      "SubscriptBox",
      vec![letter, tf_string(&lower.len().to_string())],
    ),
  ]);
  let mut items: Vec<Expr> = Vec::new();
  for group in [upper, lower] {
    for (i, a) in group.iter().enumerate() {
      if i > 0 {
        items.push(tf_string(","));
      }
      items.push(tf(a));
    }
    items.push(tf_string(";"));
  }
  items.push(tf(z));
  tf_row(vec![head, tf_string("("), row_box(items), tf_string(")")])
}

/// Core TraditionalForm typesetter: expression → 2D box tree, with any
/// user-defined `Format[…]` or `MakeBoxes[…]` for it and its parts.
fn tf(expr: &Expr) -> Expr {
  if let Some(formatted) = user_format(expr, "TraditionalForm") {
    return tf(&formatted);
  }
  user_boxes(expr, "TraditionalForm").unwrap_or_else(|| default_tf(expr))
}

/// The TraditionalForm boxes of `expr` itself without a user's definitions.
fn default_tf(expr: &Expr) -> Expr {
  match expr {
    Expr::Identifier(s) | Expr::Constant(s) => tf_string(&tf_symbol(s)),
    // A string's box is its quoted source — that is what makes the box
    // tree read back as the string. It still *draws* without the quotes,
    // which the box renderers take care of; the places where a string
    // contributes bare display text (a `Row` item, a `Style` body) go
    // through `tf_display`.
    // In box text it is spelled with its escapes too (`"\"a\\n\""`).
    Expr::String(_) if TF_BOX_TEXT.get() => {
      tf_string(&crate::syntax::expr_to_input_form(expr))
    }
    Expr::String(s) => tf_string(&format!("\"{s}\"")),
    Expr::FunctionCall { name, args } => tf_call(name, args),
    // A computed head — `HoldForm[f][x]`, which is how a Demonstration
    // writes a function name it wants displayed but not applied. The head
    // typesets as itself and the arguments follow in round brackets, the
    // same shape an unknown named head gets.
    Expr::CurriedCall { func, args } => {
      // Inactive changes evaluation, while retaining the operator's notation.
      if let Expr::FunctionCall { name, args: head } = func.as_ref()
        && name == "Inactive"
        && head.len() == 1
        && let Expr::Identifier(operator) = &head[0]
      {
        return tf_call(operator, args);
      }

      // `Derivative[n₁, …, nₖ][f]` — a multivariate derivative keeps the
      // curried shape, and typesets as `f^(n₁,…,nₖ)` rather than exposing
      // the `Derivative` head.
      if let Expr::FunctionCall { name, args: orders } = func.as_ref()
        && name == "Derivative"
        && args.len() == 1
        && let Some(boxes) = tf_derivative_boxes(orders, &args[0])
      {
        return boxes;
      }
      tf_applied(tf(func), args)
    }
    Expr::List(items) => {
      if tf_is_matrix(items) {
        tf_row(vec![tf_string("("), tf_matrix_grid(items), tf_string(")")])
      } else {
        tf_enclosed("{", items.iter().map(tf), "}")
      }
    }
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      left,
      right,
    } => tf_power(left, right),
    Expr::BinaryOp {
      op: BinaryOperator::Times | BinaryOperator::Divide,
      ..
    } => tf_times(expr),
    Expr::BinaryOp {
      op: BinaryOperator::Minus,
      left,
      right,
    } if tf_is_zero(left) => {
      // Parser artifact: leading unary minus `-x` becomes `0 - x`.
      tf_row(vec![tf_string("-"), tf_factor_boxed(right)])
    }
    Expr::BinaryOp {
      op: BinaryOperator::Plus | BinaryOperator::Minus,
      ..
    } => tf_plus(expr),
    Expr::BinaryOp {
      op: op @ (BinaryOperator::And | BinaryOperator::Or),
      ..
    } => tf_logic(
      if matches!(op, BinaryOperator::And) {
        "And"
      } else {
        "Or"
      },
      &flatten_binop(expr, *op),
    ),
    Expr::UnaryOp {
      op: UnaryOperator::Minus,
      operand,
    } => tf_row(vec![tf_string("-"), tf_factor_boxed(operand)]),
    Expr::UnaryOp {
      op: UnaryOperator::Not,
      operand,
    } => {
      // An operand that binds looser than `¬` is parenthesized:
      // `¬(a ∨ b)`, `¬(a ⇒ b)`.
      let not_prec = tf_prec(expr);
      let body = if tf_prec(operand) < not_prec {
        tf_parens(tf(operand))
      } else {
        tf(operand)
      };
      tf_row(vec![tf_string("\u{00AC}"), body])
    }
    Expr::Comparison {
      operands,
      operators,
    } => {
      let mut parts = vec![tf_operand(&operands[0])];
      for (i, op) in operators.iter().enumerate() {
        parts.push(tf_string(tf_comparison_op_glyph(*op)));
        parts.push(tf_operand(&operands[i + 1]));
      }
      tf_row(parts)
    }
    Expr::Rule {
      pattern,
      replacement,
    } => tf_row(vec![tf(pattern), tf_string("\u{2192}"), tf(replacement)]),
    // `Function[x, body]` is written as the map `x ↦ body`, and
    // `Function[{x, y}, body]` as `{x, y} ↦ body`.
    Expr::NamedFunction {
      params,
      body,
      bracketed,
    } => {
      let params_box = match params.as_slice() {
        [single] if !bracketed => tf_string(&tf_symbol(single)),
        _ => {
          tf_enclosed("{", params.iter().map(|p| tf_string(&tf_symbol(p))), "}")
        }
      };
      tf_row(vec![params_box, tf_string("\u{F4A1}"), tf(body)])
    }
    // A replacement left unevaluated (its rules were no rules) has no
    // traditional notation: like any other built-in function without one it
    // keeps its name and brackets, `ReplaceAll[f(a), {g(x)}]`.
    Expr::ReplaceAll { expr: e, rules } => {
      tf_call("ReplaceAll", &[e.as_ref().clone(), rules.as_ref().clone()])
    }
    Expr::ReplaceRepeated { expr: e, rules } => tf_call(
      "ReplaceRepeated",
      &[e.as_ref().clone(), rules.as_ref().clone()],
    ),
    _ => expr_to_box_form(expr),
  }
}

/// The FrontEnd's grid box for the rows of a `Grid[{{a, b}, …}]` (every row
/// a list), each item boxed by `cell` and tagged so it reads back as a
/// `Grid`: `TagBox[GridBox[{{a, b}, …}, AutoDelete -> False,
/// GridBoxItemSize -> {…}], "Grid"]`. Shared by the StandardForm and the
/// TraditionalForm box text.
fn grid_tag_box(rows: &[Expr], cell: impl Fn(&Expr) -> Expr) -> Expr {
  let rows: Vec<Expr> = rows
    .iter()
    .map(|row| match row {
      Expr::List(cells) => Expr::List(cells.iter().map(&cell).collect()),
      other => Expr::List(vec![cell(other)].into()),
    })
    .collect();
  let rule = |k: Expr, v: Expr| Expr::Rule {
    pattern: Box::new(k),
    replacement: Box::new(v),
  };
  let automatic = || {
    Expr::List(
      vec![Expr::List(
        vec![Expr::Identifier("Automatic".into())].into(),
      )]
      .into(),
    )
  };
  call(
    "TagBox",
    vec![
      call(
        "GridBox",
        vec![
          Expr::List(rows.into()),
          rule(
            Expr::Identifier("AutoDelete".into()),
            Expr::Identifier("False".into()),
          ),
          rule(
            Expr::Identifier("GridBoxItemSize".into()),
            Expr::List(
              vec![
                rule(str_expr("Columns"), automatic()),
                rule(str_expr("Rows"), automatic()),
              ]
              .into(),
            ),
          ),
        ],
      ),
      str_expr("Grid"),
    ],
  )
}

/// The FrontEnd's box for `Column[{a, b, …}, alignment, spacing, opts]`: a
/// one-column grid box in the "Column" base style, tagged so it reads back
/// as a `Column`:
/// `TagBox[GridBox[{{a}, {b}, …}, GridBoxAlignment -> {"Columns" ->
/// {{Left}}}, DefaultBaseStyle -> "Column", GridBoxItemSize -> {…}],
/// "Column"]`. A spacing becomes the rows' `GridBoxSpacings` and an
/// `ItemStyle` the `GridBoxItemStyle`. `None` for arguments `Column` leaves
/// as they are (no list, an option it does not box).
fn column_tag_box(args: &[Expr]) -> Option<Expr> {
  let Some(Expr::List(items)) = args.first() else {
    return None;
  };
  let is_option =
    |e: &Expr| matches!(e, Expr::Rule { .. } | Expr::RuleDelayed { .. });
  let positional: Vec<&Expr> =
    args[1..].iter().take_while(|a| !is_option(a)).collect();
  let options = &args[1 + positional.len()..];
  if positional.len() > 2 || !options.iter().all(is_option) {
    return None;
  }
  let rule = |k: Expr, v: Expr| Expr::Rule {
    pattern: Box::new(k),
    replacement: Box::new(v),
  };
  // `{"Columns" -> {{v}}}`-style specs, the value repeated for every one.
  let cyclic = |v: Expr| Expr::List(vec![Expr::List(vec![v].into())].into());
  let mut alignment = positional
    .first()
    .map_or_else(|| Expr::Identifier("Left".into()), |a| (*a).clone());
  let mut spacing = positional.get(1).map(|s| (*s).clone());
  let mut item_style = None;
  for option in options {
    let (Expr::Rule {
      pattern,
      replacement,
    }
    | Expr::RuleDelayed {
      pattern,
      replacement,
    }) = option
    else {
      return None;
    };
    match pattern.as_ref() {
      Expr::Identifier(k) if k == "Alignment" => {
        alignment = replacement.as_ref().clone();
      }
      Expr::Identifier(k) if k == "Spacings" => {
        spacing = Some(replacement.as_ref().clone());
      }
      Expr::Identifier(k) if k == "ItemStyle" => {
        item_style = Some(replacement.as_ref().clone());
      }
      _ => return None,
    }
  }
  let rows: Vec<Expr> = items
    .iter()
    .map(|item| Expr::List(vec![expr_to_box_form(item)].into()))
    .collect();
  let mut grid_args = vec![
    Expr::List(rows.into()),
    rule(
      Expr::Identifier("GridBoxAlignment".into()),
      Expr::List(vec![rule(str_expr("Columns"), cyclic(alignment))].into()),
    ),
    rule(
      Expr::Identifier("DefaultBaseStyle".into()),
      str_expr("Column"),
    ),
    rule(
      Expr::Identifier("GridBoxItemSize".into()),
      Expr::List(
        vec![
          rule(
            str_expr("Columns"),
            cyclic(Expr::Identifier("Automatic".into())),
          ),
          rule(
            str_expr("Rows"),
            cyclic(Expr::Identifier("Automatic".into())),
          ),
        ]
        .into(),
      ),
    ),
  ];
  if let Some(style) = item_style {
    grid_args.push(rule(
      Expr::Identifier("GridBoxItemStyle".into()),
      Expr::List(
        vec![
          rule(str_expr("Columns"), cyclic(style.clone())),
          rule(str_expr("Rows"), cyclic(style)),
        ]
        .into(),
      ),
    ));
  }
  if let Some(spacing) = spacing {
    grid_args.push(rule(
      Expr::Identifier("GridBoxSpacings".into()),
      Expr::List(
        vec![
          rule(
            str_expr("Columns"),
            cyclic(Expr::Identifier("Automatic".into())),
          ),
          rule(str_expr("Rows"), cyclic(spacing)),
        ]
        .into(),
      ),
    ));
  }
  Some(call(
    "TagBox",
    vec![call("GridBox", grid_args), str_expr("Column")],
  ))
}

/// Convert an expression to its TraditionalForm box tree for typeset SVG
/// display (Playground / Studio) and for `MakeBoxes[…, TraditionalForm]`.
/// Produces conventional mathematical notation: `∑`/`∫`/`∏` operators with
/// limits, invisible HoldForm, `π`/`∞`/`ⅇ` glyphs, `sin(x)` for `Sin[x]`,
/// stacked fractions, radicals, and bracketed matrices. Unknown functions
/// render as `head(args)`.
pub fn expr_to_box_form_traditional(expr: &Expr) -> Expr {
  tf(expr)
}

/// Whether `expr` is a bare number (or a negated one), which the
/// number-display forms format directly.
fn is_number_expr(expr: &Expr) -> bool {
  match expr {
    Expr::Integer(_)
    | Expr::BigInteger(_)
    | Expr::Real(_)
    | Expr::BigFloat(_, _) => true,
    Expr::UnaryOp { operand, .. } => is_number_expr(operand),
    _ => false,
  }
}

/// Whether `expr` is already a number-display form, which formats its own
/// numbers (and so is left alone by an enclosing one).
fn is_number_display_call(expr: &Expr) -> bool {
  matches!(expr, Expr::FunctionCall { name, .. }
    if matches!(name.as_str(), "NumberForm" | "ScientificForm"
      | "EngineeringForm" | "PaddedForm" | "AccountingForm"))
}

/// `expr` with every approximate number in it wrapped in the number-display
/// form `head[x, spec…]`. A negative number keeps its sign outside the form
/// (`-NumberForm[3.3, …]`), so a product or sum still reads its sign the way
/// the bare number would.
fn format_reals_with(expr: &Expr, head: &str, spec: &[Expr]) -> Expr {
  let wrap = |x: Expr| {
    let mut args = vec![x];
    args.extend(spec.iter().cloned());
    call(head, args)
  };
  let rec = |e: &Expr| format_reals_with(e, head, spec);
  match expr {
    Expr::Real(v) if *v < 0.0 => {
      call("Times", vec![Expr::Integer(-1), wrap(Expr::Real(-*v))])
    }
    Expr::Real(_) | Expr::BigFloat(_, _) => wrap(expr.clone()),
    _ if is_number_display_call(expr) => expr.clone(),
    Expr::List(items) => Expr::List(items.iter().map(rec).collect()),
    Expr::FunctionCall { name, args } => Expr::FunctionCall {
      name: name.clone(),
      args: args.iter().map(rec).collect(),
    },
    Expr::BinaryOp { op, left, right } => Expr::BinaryOp {
      op: *op,
      left: Box::new(rec(left)),
      right: Box::new(rec(right)),
    },
    Expr::UnaryOp { op, operand } => Expr::UnaryOp {
      op: *op,
      operand: Box::new(rec(operand)),
    },
    Expr::Comparison {
      operands,
      operators,
    } => Expr::Comparison {
      operands: operands.iter().map(rec).collect(),
      operators: operators.clone(),
    },
    Expr::Rule {
      pattern,
      replacement,
    } => Expr::Rule {
      pattern: Box::new(rec(pattern)),
      replacement: Box::new(rec(replacement)),
    },
    Expr::RuleDelayed {
      pattern,
      replacement,
    } => Expr::RuleDelayed {
      pattern: Box::new(rec(pattern)),
      replacement: Box::new(rec(replacement)),
    },
    other => other.clone(),
  }
}

thread_local! {
  /// The `TextAlignment` (`Left`, `Right` or `Center`) of the `Style` whose
  /// content is being typeset, if any: the lines a `"\n"` breaks a `Row`
  /// into follow it.
  static TF_TEXT_ALIGNMENT: std::cell::RefCell<Option<String>> =
    const { std::cell::RefCell::new(None) };
}

/// Run `f` (which typesets some content) with the lines of its broken rows
/// aligned to `side` (see `TF_TEXT_ALIGNMENT`).
fn with_tf_text_alignment<T>(side: String, f: impl FnOnce() -> T) -> T {
  struct Reset(Option<String>);
  impl Drop for Reset {
    fn drop(&mut self) {
      let previous = self.0.take();
      TF_TEXT_ALIGNMENT.with(|a| *a.borrow_mut() = previous);
    }
  }
  let _reset = Reset(TF_TEXT_ALIGNMENT.with(|a| a.replace(Some(side))));
  f()
}

thread_local! {
  /// Set while typesetting the inside of a `HoldForm`, whose sums keep the
  /// order they were written in.
  static TF_HELD: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

thread_local! {
  /// Set while typesetting for box *text* (see
  /// `expr_to_box_form_traditional_text`) rather than for Woxi's own box
  /// renderers, which draw a `Row` as a flat row and have no row templates,
  /// and draw a string's box as its bare text.
  static TF_BOX_TEXT: std::cell::Cell<bool> =
    const { std::cell::Cell::new(false) };
}

thread_local! {
  /// Set while typesetting for an SVG renderer that sets single-letter
  /// symbols in italics: displayed strings (a `Row` item, a `Style` body)
  /// keep their quotes, so the renderer draws them as upright literal text
  /// rather than mistaking a one-letter string for a symbol.
  static TF_QUOTED_DISPLAY: std::cell::Cell<bool> =
    const { std::cell::Cell::new(false) };
}

/// Like `expr_to_box_form_traditional`, but every string keeps its quotes
/// (see `TF_QUOTED_DISPLAY`), for renderers that tell literal text from
/// symbols by them.
pub fn expr_to_box_form_traditional_quoted(expr: &Expr) -> Expr {
  struct Reset(bool);
  impl Drop for Reset {
    fn drop(&mut self) {
      TF_QUOTED_DISPLAY.set(self.0);
    }
  }
  let _reset = Reset(TF_QUOTED_DISPLAY.replace(true));
  tf(expr)
}

/// Like `expr_to_box_form_traditional`, but for boxes written out as text in
/// a `\!\(\*…\)` escape, which has to read back as the expression it was
/// built from: a `Row` becomes wolframscript's `TemplateBox[…, "RowDefault"]`
/// instead of a flat `RowBox`, and a styled string keeps its quotes.
pub fn expr_to_box_form_traditional_text(expr: &Expr) -> Expr {
  with_tf_box_text(|| tf(expr))
}

fn with_tf_box_text(make_boxes: impl FnOnce() -> Expr) -> Expr {
  struct Reset(bool);
  impl Drop for Reset {
    fn drop(&mut self) {
      TF_BOX_TEXT.set(self.0);
    }
  }
  let _reset = Reset(TF_BOX_TEXT.replace(true));
  make_boxes()
}

/// A number-display form (`NumberForm`, `ScientificForm`, …) wrapped around
/// a `Quantity` applies to the magnitude only: `NumberForm[Quantity[m, u], s]`
/// displays as `Quantity[NumberForm[m, s], u]`.
pub fn number_form_of_quantity(name: &str, args: &[Expr]) -> Option<Expr> {
  if !matches!(
    name,
    "NumberForm"
      | "ScientificForm"
      | "EngineeringForm"
      | "PaddedForm"
      | "AccountingForm"
  ) {
    return None;
  }
  let (first, rest) = args.split_first()?;
  let Expr::FunctionCall { name: q, args: qa } = first else {
    return None;
  };
  if q != "Quantity" || qa.len() != 2 {
    return None;
  }
  let mut form_args = vec![qa[0].clone()];
  form_args.extend(rest.iter().cloned());
  Some(call("Quantity", vec![call(name, form_args), qa[1].clone()]))
}

/// Convert a Quantity unit expression to box form with proper abbreviations.
/// Uses `unit_to_abbreviation` for known units and handles compound units
/// (division, multiplication, powers).
fn unit_to_box_form(unit: &Expr, magnitude: &Expr) -> Expr {
  use crate::functions::quantity_ast::unit_to_abbreviation;

  // Helper: abbreviate a single unit identifier
  fn abbrev(s: &str, mag: &Expr) -> Expr {
    let abbr = unit_to_abbreviation(s).unwrap_or(s);
    let abbr = crate::syntax::singularize_unit_if_one(mag, abbr);
    Expr::String(abbr)
  }

  // Handle Power in both BinaryOp and FunctionCall form
  if let Some((base, exp)) = crate::functions::graphics::as_power(unit) {
    let base_box = unit_to_box_form_inner(base);
    let exp_box = expr_to_box_form(exp);
    return call("SuperscriptBox", vec![base_box, exp_box]);
  }

  match unit {
    Expr::Identifier(s) | Expr::String(s) => abbrev(s, magnitude),
    Expr::BinaryOp {
      op: BinaryOperator::Divide,
      left,
      right,
    } => {
      let row = vec![
        unit_to_box_form_inner(left),
        str_expr("/"),
        unit_to_box_form_inner(right),
      ];
      row_box(row)
    }
    Expr::BinaryOp {
      op: BinaryOperator::Times,
      left,
      right,
    } => {
      let row = vec![
        unit_to_box_form_inner(left),
        str_expr("\u{22c5}"),
        unit_to_box_form_inner(right),
      ];
      row_box(row)
    }
    Expr::FunctionCall { name, args } if name == "Times" => {
      // Check for fraction form: Times[..., Power[den, -n]]
      let mut numer_parts: Vec<Expr> = Vec::new();
      let mut denom_parts: Vec<Expr> = Vec::new();
      for a in args {
        if let Some((base, neg_exp)) = crate::syntax::extract_neg_power_info(a)
        {
          let base_box = unit_to_box_form_inner(base);
          if neg_exp == -1 {
            denom_parts.push(base_box);
          } else {
            denom_parts.push(call(
              "SuperscriptBox",
              vec![base_box, Expr::String((-neg_exp).to_string())],
            ));
          }
        } else {
          numer_parts.push(unit_to_box_form_inner(a));
        }
      }
      if denom_parts.is_empty() {
        join_with_dot(numer_parts)
      } else {
        let numer = if numer_parts.is_empty() {
          str_expr("1")
        } else {
          join_with_dot(numer_parts)
        };
        let denom = join_with_dot(denom_parts);
        let row = vec![numer, str_expr("/"), denom];
        row_box(row)
      }
    }
    _ => expr_to_box_form(unit),
  }
}

/// Like `unit_to_box_form` but without singularization (for compound sub-units).
fn unit_to_box_form_inner(unit: &Expr) -> Expr {
  use crate::functions::quantity_ast::unit_to_abbreviation;

  if let Some((base, exp)) = crate::functions::graphics::as_power(unit) {
    let base_box = unit_to_box_form_inner(base);
    let exp_box = expr_to_box_form(exp);
    return call("SuperscriptBox", vec![base_box, exp_box]);
  }

  match unit {
    Expr::Identifier(s) | Expr::String(s) => {
      let abbr = unit_to_abbreviation(s).unwrap_or(s);
      str_expr(abbr)
    }
    Expr::BinaryOp {
      op: BinaryOperator::Divide,
      left,
      right,
    } => {
      let row = vec![
        unit_to_box_form_inner(left),
        str_expr("/"),
        unit_to_box_form_inner(right),
      ];
      row_box(row)
    }
    Expr::BinaryOp {
      op: BinaryOperator::Times,
      left,
      right,
    } => {
      let row = vec![
        unit_to_box_form_inner(left),
        str_expr("\u{22c5}"),
        unit_to_box_form_inner(right),
      ];
      row_box(row)
    }
    Expr::FunctionCall { name, args } if name == "Times" => {
      let mut numer_parts: Vec<Expr> = Vec::new();
      let mut denom_parts: Vec<Expr> = Vec::new();
      for a in args {
        if let Some((base, neg_exp)) = crate::syntax::extract_neg_power_info(a)
        {
          let base_box = unit_to_box_form_inner(base);
          if neg_exp == -1 {
            denom_parts.push(base_box);
          } else {
            denom_parts.push(call(
              "SuperscriptBox",
              vec![base_box, Expr::String((-neg_exp).to_string())],
            ));
          }
        } else {
          numer_parts.push(unit_to_box_form_inner(a));
        }
      }
      if denom_parts.is_empty() {
        join_with_dot(numer_parts)
      } else {
        let numer = if numer_parts.is_empty() {
          str_expr("1")
        } else {
          join_with_dot(numer_parts)
        };
        let denom = join_with_dot(denom_parts);
        let row = vec![numer, str_expr("/"), denom];
        row_box(row)
      }
    }
    _ => expr_to_box_form(unit),
  }
}

/// Join box expressions with middle-dot separator.
fn join_with_dot(parts: Vec<Expr>) -> Expr {
  if parts.len() == 1 {
    return parts.into_iter().next().unwrap();
  }
  let mut result = Vec::new();
  for (i, p) in parts.into_iter().enumerate() {
    if i > 0 {
      result.push(str_expr("\u{22c5}"));
    }
    result.push(p);
  }
  row_box(result)
}

/// Convert an expression to a string box (for expressions we don't have explicit box forms for)
fn box_as_output_string(expr: &Expr) -> Expr {
  let s = expr_to_output(expr);
  // If it's a simple identifier-like string, return as Identifier
  if s
    .chars()
    .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '$')
    && !s.is_empty()
  {
    Expr::Identifier(s)
  } else {
    Expr::String(s)
  }
}

/// A symbol, a pattern, or alternatives of those: what Activate and
/// Inactivate take to pick heads.
fn is_symbol_pattern(e: &Expr) -> bool {
  match e {
    Expr::Identifier(_) => true,
    Expr::FunctionCall { name, args } if name == "Alternatives" => {
      args.iter().all(is_symbol_pattern)
    }
    other => crate::evaluator::pattern_matching::contains_pattern(other),
  }
}

/// Recursively replace Inactive[f][args...] with f[args...] in an expression.
/// If `filter` is Some, only activate the specified functions.
fn activate_expr(expr: &Expr, filter: Option<&Expr>) -> Expr {
  match expr {
    // CurriedCall where func is Inactive[f] → f[args...]
    Expr::CurriedCall { func, args } => {
      if let Expr::FunctionCall {
        name,
        args: inactive_args,
      } = func.as_ref()
        && name == "Inactive"
        && inactive_args.len() == 1
        && let Expr::Identifier(func_name) = &inactive_args[0]
      {
        // Check filter
        let should_activate = match filter {
          Some(_) => inactivate_wants(filter, func_name),
          None => true,
        };
        if should_activate {
          // Activate: replace with f[args...], recursing into args
          let activated_args: Vec<Expr> =
            args.iter().map(|a| activate_expr(a, filter)).collect();
          return Expr::FunctionCall {
            name: func_name.clone(),
            args: activated_args.into(),
          };
        }
      }
      // Recurse into both func and args
      Expr::CurriedCall {
        func: Box::new(activate_expr(func, filter)),
        args: args.iter().map(|a| activate_expr(a, filter)).collect(),
      }
    }
    // Recurse into function call args
    Expr::FunctionCall { name, args } => Expr::FunctionCall {
      name: name.clone(),
      args: args.iter().map(|a| activate_expr(a, filter)).collect(),
    },
    // Recurse into lists
    Expr::List(items) => {
      Expr::List(items.iter().map(|a| activate_expr(a, filter)).collect())
    }
    // Recurse into binary ops
    Expr::BinaryOp { op, left, right } => binop(
      *op,
      activate_expr(left, filter),
      activate_expr(right, filter),
    ),
    // Recurse into unary ops
    Expr::UnaryOp { op, operand } => Expr::UnaryOp {
      op: *op,
      operand: Box::new(activate_expr(operand, filter)),
    },
    // Every other compound (`a == b`, rules, …): recurse into its parts.
    _ => crate::syntax::map_children(expr, &|c| activate_expr(c, filter)),
  }
}

/// Build `Inactive[head][args...]` (a CurriedCall whose func is
/// `Inactive[head]`), or the plain `head[args...]` when `head` is filtered
/// out. `wrap` decides whether this head should be inactivated.
fn make_inactive_head(head: &str, args: Vec<Expr>, wrap: bool) -> Expr {
  if wrap {
    Expr::CurriedCall {
      func: Box::new(call1("Inactive", id_expr(head))),
      args,
    }
  } else {
    call(head, args)
  }
}

/// Flatten an associative binary chain (Plus/Times/And/Or/...) of `op` rooted
/// at `expr` into its operand list, in left-to-right order.
fn flatten_binop(expr: &Expr, op: BinaryOperator) -> Vec<Expr> {
  if let Expr::BinaryOp { op: o, left, right } = expr
    && *o == op
  {
    let mut out = flatten_binop(left, op);
    out.extend(flatten_binop(right, op));
    out
  } else {
    vec![expr.clone()]
  }
}

/// Negate a Plus operand: numeric literals flip sign in place (`1` → `-1`),
/// everything else becomes `Times[-1, inactivate(e)]`.
fn negate_plus_term(e: &Expr, filter: Option<&Expr>) -> Expr {
  let wants_times = inactivate_wants(filter, "Times");
  match e {
    Expr::Integer(n) => Expr::Integer(-n),
    Expr::Real(r) => Expr::Real(-r),
    Expr::BigInteger(n) => Expr::BigInteger(-n.clone()),
    _ => make_inactive_head(
      "Times",
      vec![Expr::Integer(-1), inactivate_expr(e, filter)],
      wants_times,
    ),
  }
}

/// Flatten a mixed Plus/Minus chain into the list of (inactivated) Plus
/// operands, in left-to-right order. A `0` left operand of a subtraction
/// (Woxi's encoding of unary minus) contributes no term.
fn collect_plus_terms(expr: &Expr, out: &mut Vec<Expr>, filter: Option<&Expr>) {
  use BinaryOperator as B;
  match expr {
    Expr::BinaryOp {
      op: B::Plus,
      left,
      right,
    } => {
      collect_plus_terms(left, out, filter);
      collect_plus_terms(right, out, filter);
    }
    Expr::BinaryOp {
      op: B::Minus,
      left,
      right,
    } => {
      if !matches!(left.as_ref(), Expr::Integer(0)) {
        collect_plus_terms(left, out, filter);
      }
      out.push(negate_plus_term(right, filter));
    }
    _ => out.push(inactivate_expr(expr, filter)),
  }
}

/// Whether the head symbol `head` matches the `Inactivate` filter pattern.
/// Whether `head` matches the head pattern of Activate or Inactivate (any
/// head without one).
fn inactivate_wants(filter: Option<&Expr>, head: &str) -> bool {
  filter.is_none_or(|patt| {
    crate::functions::list_helpers_ast::matches_pattern_ast(
      &Expr::Identifier(head.to_string()),
      patt,
    )
  })
}

thread_local! {
  /// Whether `inactivate_expr` descends into compound heads (the `Heads`
  /// option of `Inactivate`).
  static INACTIVATE_HEADS: std::cell::Cell<bool> =
    const { std::cell::Cell::new(true) };
}

/// Recursively replace each head `H` in `expr` with `Inactive[H]`, the inverse
/// of `activate_expr`. Operators are mapped to their full-form heads (`+`→Plus,
/// `-a`→Times[-1,a], `a/b`→Times[a,Power[b,-1]], …). `List` is left structural.
/// When `filter` is Some, only the heads matching that pattern are
/// inactivated.
fn inactivate_expr(expr: &Expr, filter: Option<&Expr>) -> Expr {
  let wants = |head: &str| inactivate_wants(filter, head);
  let inact = |e: &Expr| inactivate_expr(e, filter);
  match expr {
    Expr::BinaryOp { op, left, right } => {
      use BinaryOperator as B;
      match op {
        B::Times | B::And | B::Or | B::StringJoin | B::Alternatives => {
          let head = match op {
            B::Times => "Times",
            B::And => "And",
            B::Or => "Or",
            B::StringJoin => "StringJoin",
            _ => "Alternatives",
          };
          let operands = flatten_binop(expr, *op).iter().map(&inact).collect();
          make_inactive_head(head, operands, wants(head))
        }
        // Plus/Minus form one flat Plus chain. Subtraction `a - b` becomes
        // `Plus[a, -b]`, negating numeric literals directly and wrapping
        // other terms as `Times[-1, b]`. A unary minus (`-b`, which Woxi
        // parses as `0 - b`) collapses to that single negated term.
        B::Plus | B::Minus => {
          let mut terms: Vec<Expr> = Vec::new();
          let unary =
            matches!(op, B::Minus) && matches!(left.as_ref(), Expr::Integer(0));
          collect_plus_terms(expr, &mut terms, filter);
          if unary && terms.len() == 1 {
            terms.into_iter().next().unwrap()
          } else {
            make_inactive_head("Plus", terms, wants("Plus"))
          }
        }
        // a / b  →  Times[a, Power[b, -1]]
        B::Divide => {
          let inv_b = make_inactive_head(
            "Power",
            vec![inact(right), Expr::Integer(-1)],
            wants("Power"),
          );
          // `1/b` is the power alone.
          if !wants("Times") && matches!(left.as_ref(), Expr::Integer(1)) {
            return inv_b;
          }
          make_inactive_head("Times", vec![inact(left), inv_b], wants("Times"))
        }
        B::Power => make_inactive_head(
          "Power",
          vec![inact(left), inact(right)],
          wants("Power"),
        ),
      }
    }
    Expr::UnaryOp { op, operand } => match op {
      // -a  →  Times[-1, a]
      UnaryOperator::Minus => make_inactive_head(
        "Times",
        vec![Expr::Integer(-1), inact(operand)],
        wants("Times"),
      ),
      UnaryOperator::Not => {
        make_inactive_head("Not", vec![inact(operand)], wants("Not"))
      }
    },
    // Single-operator comparison `a op b` → Inactive[<Head>][a, b].
    Expr::Comparison {
      operands,
      operators,
    } if operators.len() == 1 && operands.len() == 2 => {
      use ComparisonOp as C;
      let head = match operators[0] {
        C::Equal => "Equal",
        C::NotEqual => "Unequal",
        C::Less => "Less",
        C::LessEqual => "LessEqual",
        C::Greater => "Greater",
        C::GreaterEqual => "GreaterEqual",
        C::SameQ => "SameQ",
        C::UnsameQ => "UnsameQ",
      };
      make_inactive_head(
        head,
        operands.iter().map(&inact).collect(),
        wants(head),
      )
    }
    // List is structural: never inactivated, but recurse into elements.
    Expr::List(items) => Expr::List(items.iter().map(&inact).collect()),
    Expr::FunctionCall { name, args } => {
      make_inactive_head(name, args.iter().map(&inact).collect(), wants(name))
    }
    Expr::CurriedCall { func, args } => Expr::CurriedCall {
      func: Box::new(if INACTIVATE_HEADS.with(std::cell::Cell::get) {
        inact(func)
      } else {
        func.as_ref().clone()
      }),
      args: args.iter().map(&inact).collect(),
    },
    // Atoms (numbers, symbols, strings) are returned unchanged.
    _ => expr.clone(),
  }
}

// ─── RegionMember ────────────────────────────────────────────────────────

/// RegionMember[region, point] — test whether `point` lies in the (closed)
/// `region`. Handles Disk/Ball (solid) and Circle/Sphere (their boundary) and
/// Rectangle/Cuboid (axis-aligned boxes) with numeric coordinates; returns the
/// call unevaluated for other regions or non-numeric input.
fn compute_region_member(
  region: &Expr,
  point: &Expr,
) -> Result<Expr, InterpreterError> {
  let unevaluated =
    || Ok(call("RegionMember", vec![region.clone(), point.clone()]));
  let to_vec = |e: &Expr| -> Option<Vec<f64>> {
    if let Expr::List(items) = e {
      items
        .iter()
        .map(crate::functions::math_ast::try_eval_to_f64)
        .collect()
    } else {
      None
    }
  };
  let boolean = |b: bool| Ok(bool_expr(b));
  const EPS: f64 = 1e-10;

  let Some(pt) = to_vec(point) else {
    return unevaluated();
  };
  let Expr::FunctionCall { name, args } = region else {
    return unevaluated();
  };

  match name.as_str() {
    // BooleanRegion[f, {r1, r2, ...}] — apply the Boolean function f to the
    // membership of the point in each constituent region.
    "BooleanRegion" if args.len() == 2 => {
      let Expr::List(regions) = &args[1] else {
        return unevaluated();
      };
      let mut members = Vec::with_capacity(regions.len());
      for r in regions {
        let m = compute_region_member(strip_region_wrapper(r), point)?;
        if !matches!(&m, Expr::Identifier(b) if b == "True" || b == "False") {
          return unevaluated();
        }
        members.push(m);
      }
      crate::evaluator::evaluate_expr_to_expr(&Expr::CurriedCall {
        func: Box::new(args[0].clone()),
        args: members,
      })
    }
    // Point-in-stadium: distance from the point to the segment is at
    // most r (closed region). Numeric data only.
    "StadiumShape" if stadium_parts(args).is_some() => {
      let (p1, p2, r) = stadium_parts(args).unwrap();
      let num = crate::functions::math_ast::try_eval_to_f64;
      let pt = match point {
        Expr::List(items) if items.len() == 2 => items,
        _ => return unevaluated(),
      };
      let vals: Option<Vec<f64>> = p1
        .iter()
        .chain(p2.iter())
        .chain(pt.iter())
        .map(num)
        .collect();
      let (Some(v), Some(rv)) = (vals, num(&r)) else {
        return unevaluated();
      };
      let (ax, ay, bx, by, px, py) = (v[0], v[1], v[2], v[3], v[4], v[5]);
      let (dx, dy) = (bx - ax, by - ay);
      let len2 = dx * dx + dy * dy;
      let t = if len2 == 0.0 {
        0.0
      } else {
        (((px - ax) * dx + (py - ay) * dy) / len2).clamp(0.0, 1.0)
      };
      let (cx, cy) = (ax + t * dx, ay + t * dy);
      let d2 = (px - cx) * (px - cx) + (py - cy) * (py - cy);
      Ok(bool_expr(d2 <= rv * rv))
    }
    "Disk" | "Ball" | "Circle" | "Sphere" => {
      let default_dim = if name == "Ball" || name == "Sphere" {
        3
      } else {
        2
      };
      let center = match args.first() {
        None => vec![0.0; default_dim],
        Some(c) => match to_vec(c) {
          Some(v) => v,
          None => return unevaluated(),
        },
      };
      let radius = match args.get(1) {
        None => 1.0,
        Some(r) => match crate::functions::math_ast::try_eval_to_f64(r) {
          Some(v) => v,
          None => return unevaluated(),
        },
      };
      if pt.len() != center.len() {
        return unevaluated();
      }
      let dist2: f64 =
        pt.iter().zip(&center).map(|(a, b)| (a - b).powi(2)).sum();
      let r2 = radius * radius;
      let tol = EPS * r2.max(1.0);
      // Disk/Ball are solid (distance <= r); Circle/Sphere are the boundary.
      let inside = match name.as_str() {
        "Circle" | "Sphere" => (dist2 - r2).abs() <= tol,
        _ => dist2 <= r2 + tol,
      };
      boolean(inside)
    }
    "Annulus" | "RegularPolygon" | "DiskSegment" | "Parallelepiped"
      if pt.len() == 2 =>
    {
      match crate::functions::fem2d::ring_region_member(region, (pt[0], pt[1]))
      {
        Some(inside) => boolean(inside),
        None => unevaluated(),
      }
    }
    "Rectangle" | "Cuboid" => {
      // Defaults: Rectangle[] = {0,…}..{1,…}; Rectangle[c] = c..c+1.
      let (lo, hi) = match (args.first(), args.get(1)) {
        (None, _) => (vec![0.0; pt.len()], vec![1.0; pt.len()]),
        (Some(c1), None) => {
          let Some(c1) = to_vec(c1) else {
            return unevaluated();
          };
          let c2: Vec<f64> = c1.iter().map(|x| x + 1.0).collect();
          (c1, c2)
        }
        (Some(c1), Some(c2)) => {
          let (Some(c1), Some(c2)) = (to_vec(c1), to_vec(c2)) else {
            return unevaluated();
          };
          (c1, c2)
        }
      };
      if pt.len() != lo.len() || pt.len() != hi.len() {
        return unevaluated();
      }
      let inside =
        pt.iter().zip(lo.iter().zip(hi.iter())).all(|(p, (a, b))| {
          let (mn, mx) = if a <= b { (a, b) } else { (b, a) };
          *p >= mn - EPS && *p <= mx + EPS
        });
      boolean(inside)
    }
    // HalfSpace[n, c] / HalfSpace[n, p] — closed half-space n.x <= c.
    "HalfSpace" => {
      let Some((normal, bound)) = half_space_parts(args) else {
        return unevaluated();
      };
      if pt.len() != normal.len() {
        return unevaluated();
      }
      let n_f: Option<Vec<f64>> = normal
        .iter()
        .map(crate::functions::math_ast::try_eval_to_f64)
        .collect();
      let (Some(n_f), Some(c_f)) =
        (n_f, crate::functions::math_ast::try_eval_to_f64(&bound))
      else {
        return unevaluated();
      };
      let dot: f64 = n_f.iter().zip(&pt).map(|(a, b)| a * b).sum();
      let scale = n_f.iter().map(|x| x.abs()).fold(1.0f64, f64::max);
      boolean(dot <= c_f + EPS * scale.max(c_f.abs()))
    }
    // HalfPlane[{p1, p2}, w] / HalfPlane[p, v, w] — the closed set
    // p + a v + b w with b >= 0.
    "HalfPlane" => {
      let (base, v, w) = match args.as_slice() {
        [Expr::List(ps), w] if ps.len() == 2 => {
          let (Some(p1), Some(p2)) = (to_vec(&ps[0]), to_vec(&ps[1])) else {
            return unevaluated();
          };
          let v: Vec<f64> = p1.iter().zip(&p2).map(|(a, b)| b - a).collect();
          (p1, v, w)
        }
        [p, v, w] => {
          let (Some(p), Some(v)) = (to_vec(p), to_vec(v)) else {
            return unevaluated();
          };
          (p, v, w)
        }
        _ => return unevaluated(),
      };
      let Some(w) = to_vec(w) else {
        return unevaluated();
      };
      let n = pt.len();
      if base.len() != n || v.len() != n || w.len() != n {
        return unevaluated();
      }
      let d: Vec<f64> = pt.iter().zip(&base).map(|(a, b)| a - b).collect();
      let dot = |a: &[f64], b: &[f64]| -> f64 {
        a.iter().zip(b).map(|(x, y)| x * y).sum()
      };
      // Solve d ≈ a v + b w via the 2x2 normal equations.
      let (vv, vw, ww) = (dot(&v, &v), dot(&v, &w), dot(&w, &w));
      let (dv, dw) = (dot(&d, &v), dot(&d, &w));
      let det = vv * ww - vw * vw;
      if det.abs() <= EPS * (vv * ww).max(1.0) {
        return unevaluated();
      }
      let a = (dv * ww - dw * vw) / det;
      let b = (dw * vv - dv * vw) / det;
      let resid: f64 = (0..n)
        .map(|i| (d[i] - a * v[i] - b * w[i]).powi(2))
        .sum::<f64>()
        .sqrt();
      let scale = d.iter().map(|x| x.abs()).fold(1.0f64, f64::max);
      boolean(resid <= EPS * scale && b >= -EPS * scale)
    }
    // Triangle/Polygon: a closed 2D region. A point is a member when it is
    // inside or on the boundary.
    "Triangle" | "Polygon" if args.len() == 1 => {
      let Expr::List(vs) = &args[0] else {
        return unevaluated();
      };
      let (Some(verts), 2) = (polygon_verts_f64(vs), pt.len()) else {
        return unevaluated();
      };
      if verts.len() < 3 {
        return unevaluated();
      }
      boolean(point_in_polygon_2d(&verts, [pt[0], pt[1]], EPS))
    }
    _ => unevaluated(),
  }
}

/// A region shape supported by RegionDisjoint, reduced to floats.
enum DisjointShape {
  /// Disk/Ball (solid) or Circle/Sphere (shell).
  Round {
    center: Vec<f64>,
    r: f64,
    shell: bool,
  },
  /// Rectangle/Cuboid with lo ≤ hi per axis.
  AxisBox { lo: Vec<f64>, hi: Vec<f64> },
  /// Triangle/Polygon in the plane (solid).
  Poly { verts: Vec<[f64; 2]> },
  /// A single point.
  Dot { p: Vec<f64> },
}

impl DisjointShape {
  fn dim(&self) -> usize {
    match self {
      Self::Round { center, .. } => center.len(),
      Self::AxisBox { lo, .. } => lo.len(),
      Self::Poly { .. } => 2,
      Self::Dot { p } => p.len(),
    }
  }
}

/// Parse a region expression into a DisjointShape (floats), or None if the
/// region kind / argument shape is unsupported.
fn disjoint_shape(expr: &Expr) -> Option<DisjointShape> {
  let to_vec = |e: &Expr| -> Option<Vec<f64>> {
    if let Expr::List(items) = e {
      items
        .iter()
        .map(crate::functions::math_ast::try_eval_to_f64)
        .collect()
    } else {
      None
    }
  };
  let Expr::FunctionCall { name, args } = expr else {
    return None;
  };
  match name.as_str() {
    "Disk" | "Ball" | "Circle" | "Sphere" => {
      let default_dim = if name == "Ball" || name == "Sphere" {
        3
      } else {
        2
      };
      let center = match args.first() {
        None => vec![0.0; default_dim],
        Some(c) => to_vec(c)?,
      };
      // A radius list is an ellipse/ellipsoid — unsupported.
      let r = match args.get(1) {
        None => 1.0,
        Some(Expr::List(_)) => return None,
        Some(r) => crate::functions::math_ast::try_eval_to_f64(r)?,
      };
      if args.len() > 2 || r <= 0.0 {
        return None;
      }
      Some(DisjointShape::Round {
        center,
        r,
        shell: matches!(name.as_str(), "Circle" | "Sphere"),
      })
    }
    "Rectangle" | "Cuboid" => {
      let default_dim = if name == "Cuboid" { 3 } else { 2 };
      let (c1, c2) = match (args.first(), args.get(1)) {
        (None, _) => (vec![0.0; default_dim], vec![1.0; default_dim]),
        (Some(c1), None) => {
          let c1 = to_vec(c1)?;
          let c2: Vec<f64> = c1.iter().map(|x| x + 1.0).collect();
          (c1, c2)
        }
        (Some(c1), Some(c2)) => (to_vec(c1)?, to_vec(c2)?),
      };
      if args.len() > 2 || c1.len() != c2.len() || c1.is_empty() {
        return None;
      }
      let lo: Vec<f64> = c1.iter().zip(&c2).map(|(a, b)| a.min(*b)).collect();
      let hi: Vec<f64> = c1.iter().zip(&c2).map(|(a, b)| a.max(*b)).collect();
      Some(DisjointShape::AxisBox { lo, hi })
    }
    "Triangle" | "Polygon" => {
      let verts: Vec<[f64; 2]> = if name == "Triangle" && args.is_empty() {
        vec![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
      } else if args.len() == 1
        && let Expr::List(vs) = &args[0]
      {
        polygon_verts_f64(vs)?
      } else {
        return None;
      };
      if verts.len() < 3 {
        return None;
      }
      Some(DisjointShape::Poly { verts })
    }
    "Point" if args.len() == 1 => Some(DisjointShape::Dot {
      p: to_vec(&args[0])?,
    }),
    _ => None,
  }
}

/// Distance from point `p` to the closed segment `a`–`b` (2-D).
fn seg_point_dist(a: [f64; 2], b: [f64; 2], p: [f64; 2]) -> f64 {
  let (dx, dy) = (b[0] - a[0], b[1] - a[1]);
  let len2 = dx * dx + dy * dy;
  let t = if len2 == 0.0 {
    0.0
  } else {
    (((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / len2).clamp(0.0, 1.0)
  };
  let (cx, cy) = (a[0] + t * dx, a[1] + t * dy);
  ((p[0] - cx).powi(2) + (p[1] - cy).powi(2)).sqrt()
}

/// Minimum distance between the closed segments `p1`–`p2` and `q1`–`q2`
/// (0 when they cross or touch).
fn seg_seg_dist(p1: [f64; 2], p2: [f64; 2], q1: [f64; 2], q2: [f64; 2]) -> f64 {
  let cross = |o: [f64; 2], a: [f64; 2], b: [f64; 2]| {
    (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
  };
  let d1 = cross(p1, p2, q1);
  let d2 = cross(p1, p2, q2);
  let d3 = cross(q1, q2, p1);
  let d4 = cross(q1, q2, p2);
  if d1 * d2 < 0.0 && d3 * d4 < 0.0 {
    return 0.0; // proper crossing
  }
  seg_point_dist(p1, p2, q1)
    .min(seg_point_dist(p1, p2, q2))
    .min(seg_point_dist(q1, q2, p1))
    .min(seg_point_dist(q1, q2, p2))
}

/// Distance from point `p` to the SOLID polygon (0 when inside or on the
/// boundary).
fn poly_point_dist(verts: &[[f64; 2]], p: [f64; 2], eps: f64) -> f64 {
  if point_in_polygon_2d(verts, p, eps) {
    return 0.0;
  }
  let mut best = f64::INFINITY;
  for i in 0..verts.len() {
    let j = (i + 1) % verts.len();
    best = best.min(seg_point_dist(verts[i], verts[j], p));
  }
  best
}

/// Whether two solid polygons intersect (share any point, boundaries
/// included).
fn polys_intersect(a: &[[f64; 2]], b: &[[f64; 2]], eps: f64) -> bool {
  if a.iter().any(|v| point_in_polygon_2d(b, *v, eps))
    || b.iter().any(|v| point_in_polygon_2d(a, *v, eps))
  {
    return true;
  }
  for i in 0..a.len() {
    let i2 = (i + 1) % a.len();
    for j in 0..b.len() {
      let j2 = (j + 1) % b.len();
      if seg_seg_dist(a[i], a[i2], b[j], b[j2]) <= eps {
        return true;
      }
    }
  }
  false
}

/// Whether two supported shapes share at least one point (regions are
/// closed, so touching counts as intersecting). Shapes living in different
/// ambient dimensions never intersect (wolframscript-verified:
/// RegionDisjoint[Disk[], Ball[]] is True).
fn disjoint_shapes_intersect(a: &DisjointShape, b: &DisjointShape) -> bool {
  use DisjointShape::{AxisBox, Dot, Poly, Round};
  const EPS: f64 = 1e-9;
  if a.dim() != b.dim() {
    return false;
  }
  let dist = |p: &[f64], q: &[f64]| -> f64 {
    p.iter()
      .zip(q)
      .map(|(x, y)| (x - y) * (x - y))
      .sum::<f64>()
      .sqrt()
  };
  // Distance from a point to the closed box, and to its farthest point.
  let box_min_dist = |lo: &[f64], hi: &[f64], p: &[f64]| -> f64 {
    p.iter()
      .zip(lo.iter().zip(hi))
      .map(|(x, (l, h))| {
        let d = if x < l {
          l - x
        } else if x > h {
          x - h
        } else {
          0.0
        };
        d * d
      })
      .sum::<f64>()
      .sqrt()
  };
  let box_max_dist = |lo: &[f64], hi: &[f64], p: &[f64]| -> f64 {
    p.iter()
      .zip(lo.iter().zip(hi))
      .map(|(x, (l, h))| (x - l).abs().max((x - h).abs()).powi(2))
      .sum::<f64>()
      .sqrt()
  };
  match (a, b) {
    (Dot { p }, Dot { p: q }) => dist(p, q) <= EPS,
    (Dot { p }, Round { center, r, shell })
    | (Round { center, r, shell }, Dot { p }) => {
      let d = dist(p, center);
      if *shell {
        (d - r).abs() <= EPS
      } else {
        d <= r + EPS
      }
    }
    (Dot { p }, AxisBox { lo, hi }) | (AxisBox { lo, hi }, Dot { p }) => {
      box_min_dist(lo, hi, p) <= EPS
    }
    (Dot { p }, Poly { verts }) | (Poly { verts }, Dot { p }) => {
      point_in_polygon_2d(verts, [p[0], p[1]], EPS)
    }
    (
      Round {
        center: c1,
        r: r1,
        shell: s1,
      },
      Round {
        center: c2,
        r: r2,
        shell: s2,
      },
    ) => {
      let d = dist(c1, c2);
      match (s1, s2) {
        (false, false) => d <= r1 + r2 + EPS,
        (true, true) => (r1 - r2).abs() - EPS <= d && d <= r1 + r2 + EPS,
        // Shell of radius rs vs solid of radius rd: the nearest shell
        // point to the solid's center is at |d - rs|.
        (true, false) => (d - r1).abs() <= r2 + EPS,
        (false, true) => (d - r2).abs() <= r1 + EPS,
      }
    }
    (Round { center, r, shell }, AxisBox { lo, hi })
    | (AxisBox { lo, hi }, Round { center, r, shell }) => {
      let mind = box_min_dist(lo, hi, center);
      if *shell {
        mind <= r + EPS && *r <= box_max_dist(lo, hi, center) + EPS
      } else {
        mind <= r + EPS
      }
    }
    (Round { center, r, shell }, Poly { verts })
    | (Poly { verts }, Round { center, r, shell }) => {
      let c = [center[0], center[1]];
      let mind = poly_point_dist(verts, c, EPS);
      if *shell {
        let maxd = verts
          .iter()
          .map(|v| ((v[0] - c[0]).powi(2) + (v[1] - c[1]).powi(2)).sqrt())
          .fold(0.0f64, f64::max);
        mind <= r + EPS && *r <= maxd + EPS
      } else {
        mind <= r + EPS
      }
    }
    (AxisBox { lo: l1, hi: h1 }, AxisBox { lo: l2, hi: h2 }) => l1
      .iter()
      .zip(h1)
      .zip(l2.iter().zip(h2))
      .all(|((l1, h1), (l2, h2))| l1 <= &(h2 + EPS) && l2 <= &(h1 + EPS)),
    (AxisBox { lo, hi }, Poly { verts })
    | (Poly { verts }, AxisBox { lo, hi }) => {
      let corners = vec![
        [lo[0], lo[1]],
        [hi[0], lo[1]],
        [hi[0], hi[1]],
        [lo[0], hi[1]],
      ];
      polys_intersect(&corners, verts, EPS)
    }
    (Poly { verts: v1 }, Poly { verts: v2 }) => polys_intersect(v1, v2, EPS),
  }
}

/// Whether `e` is surely no region: a number, a string, an infinity, a
/// held expression or a call of an undefined function. (A symbol may stand
/// for one.)
fn surely_no_region(e: &Expr) -> bool {
  // (A list of numbers is a point, no region.)
  matches!(e, Expr::List(items) if !items.is_empty()
    && items.iter().all(crate::functions::predicate_ast::is_numeric_q))
    || matches!(e, Expr::Rule { .. } | Expr::RuleDelayed { .. })
    || matches!(e, Expr::FunctionCall { name, .. }
    if !crate::evaluator::functions::is_builtin_symbol(name))
    || matches!(
      e,
      Expr::Integer(_)
        | Expr::BigInteger(_)
        | Expr::Real(_)
        | Expr::BigFloat(_, _)
        | Expr::String(_)
        | Expr::Slot(_)
        | Expr::SlotSequence(_)
        | Expr::Association(_)
    )
    || matches!(e, Expr::Identifier(s)
    if matches!(s.as_str(), "Infinity" | "ComplexInfinity" | "Indeterminate"))
    || matches!(e, Expr::FunctionCall { name, .. }
      if matches!(name.as_str(), "Hold" | "HoldForm" | "HoldComplete"
        | "HoldCompleteForm" | "Rational" | "Complex" | "DirectedInfinity"))
}

/// RegionDisjoint[reg1, reg2, …] — True when the regions are pairwise
/// disjoint. Zero regions are vacuously disjoint; a single supported
/// region is too. Unsupported arguments leave the call unevaluated, and
/// one that is surely no region is reported.
fn compute_region_disjoint(args: &[Expr]) -> Expr {
  if let Some(bad) = args.iter().find(|a| surely_no_region(a)) {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      "RegionDisjoint::reg: ",
      bad,
      " is not a correctly specified region.",
    ));
    return unevaluated("RegionDisjoint", args);
  }
  let shapes: Option<Vec<DisjointShape>> = args
    .iter()
    .map(|a| disjoint_shape(strip_region_wrapper(a)))
    .collect();
  let Some(shapes) = shapes else {
    if args.is_empty() {
      return bool_expr(true);
    }
    return unevaluated("RegionDisjoint", args);
  };
  for i in 0..shapes.len() {
    for j in i + 1..shapes.len() {
      if disjoint_shapes_intersect(&shapes[i], &shapes[j]) {
        return bool_expr(false);
      }
    }
  }
  bool_expr(true)
}

/// Nearest point of a `Line[{v1, v2, …}]` (a segment or polyline) to `point`,
/// built symbolically so exact inputs give exact coordinates. Each segment's
/// clamped projection is a candidate; the closest by Euclidean distance wins.
/// Returns `None` if the vertices are not coordinate vectors of length `n`.
fn line_nearest_point(
  verts: &[Expr],
  point: &Expr,
  pt: &[Expr],
  n: usize,
) -> Result<Option<Expr>, InterpreterError> {
  if verts.len() < 2 {
    return Ok(None);
  }
  let mut vlists: Vec<Vec<Expr>> = Vec::with_capacity(verts.len());
  for v in verts {
    match v {
      Expr::List(c) if c.len() == n => vlists.push(c.iter().cloned().collect()),
      _ => return Ok(None),
    }
  }
  let eval = crate::evaluator::evaluate_expr_to_expr;
  let to_f64 = crate::functions::math_ast::try_eval_to_f64;
  let dist_to = |c: &Expr| -> Result<Option<f64>, InterpreterError> {
    Ok(to_f64(&eval(&call(
      "EuclideanDistance",
      vec![point.clone(), c.clone()],
    ))?))
  };

  let mut best: Option<(f64, Expr)> = None;
  for seg in vlists.windows(2) {
    let (a, b) = (&seg[0], &seg[1]);
    // t = dot(p − a, b − a) / dot(b − a, b − a), clamped to [0, 1].
    let num = plus(
      (0..n)
        .map(|i| {
          times2(
            minus2(pt[i].clone(), a[i].clone()),
            minus2(b[i].clone(), a[i].clone()),
          )
        })
        .collect(),
    );
    let den = plus(
      (0..n)
        .map(|i| {
          let d = minus2(b[i].clone(), a[i].clone());
          times2(d.clone(), d)
        })
        .collect(),
    );
    let den_val = to_f64(&eval(&den)?);
    let cand: Vec<Expr> = if den_val.is_none_or(|d| d.abs() < 1e-15) {
      a.clone() // degenerate (zero-length) segment
    } else {
      let t = div2(num, den);
      let t_val = to_f64(&eval(&t)?).unwrap_or(0.0);
      if t_val <= 0.0 {
        a.clone()
      } else if t_val >= 1.0 {
        b.clone()
      } else {
        (0..n)
          .map(|i| {
            plus2(
              a[i].clone(),
              times2(t.clone(), minus2(b[i].clone(), a[i].clone())),
            )
          })
          .collect()
      }
    };
    let cand_list = eval(&Expr::List(cand.into()))?;
    let d = dist_to(&cand_list)?.unwrap_or(f64::INFINITY);
    if best.as_ref().is_none_or(|(bd, _)| d < *bd) {
      best = Some((d, cand_list));
    }
  }
  Ok(best.map(|(_, c)| c))
}

/// Convert a list of vertex expressions into 2D floating-point coordinates.
/// Returns `None` unless every vertex is a length-2 numeric list.
fn polygon_verts_f64(vs: &[Expr]) -> Option<Vec<[f64; 2]>> {
  vs.iter()
    .map(|v| match v {
      Expr::List(c) if c.len() == 2 => {
        let x = crate::functions::math_ast::try_eval_to_f64(&c[0])?;
        let y = crate::functions::math_ast::try_eval_to_f64(&c[1])?;
        Some([x, y])
      }
      _ => None,
    })
    .collect()
}

/// Is `p` on the segment `a`–`b` (within `eps`)?
fn point_on_segment_2d(
  a: [f64; 2],
  b: [f64; 2],
  p: [f64; 2],
  eps: f64,
) -> bool {
  let cross = (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]);
  let scale = 1.0 + (b[0] - a[0]).abs() + (b[1] - a[1]).abs();
  if cross.abs() > eps * scale {
    return false;
  }
  p[0] >= a[0].min(b[0]) - eps
    && p[0] <= a[0].max(b[0]) + eps
    && p[1] >= a[1].min(b[1]) - eps
    && p[1] <= a[1].max(b[1]) + eps
}

/// Is `p` inside or on the boundary of the (closed) polygon `verts`? Uses an
/// exact on-boundary test plus an even–odd ray cast for the strict interior.
fn point_in_polygon_2d(verts: &[[f64; 2]], p: [f64; 2], eps: f64) -> bool {
  let n = verts.len();
  for i in 0..n {
    if point_on_segment_2d(verts[i], verts[(i + 1) % n], p, eps) {
      return true;
    }
  }
  let mut inside = false;
  let mut j = n - 1;
  for i in 0..n {
    let (xi, yi) = (verts[i][0], verts[i][1]);
    let (xj, yj) = (verts[j][0], verts[j][1]);
    if (yi > p[1]) != (yj > p[1]) {
      let x_int = xi + (p[1] - yi) / (yj - yi) * (xj - xi);
      if p[0] < x_int {
        inside = !inside;
      }
    }
    j = i;
  }
  inside
}

/// Machine-number coordinates of `point` when it is a list of numeric values.
fn real_coords(point: &Expr) -> Option<Vec<f64>> {
  let Expr::List(items) = point else {
    return None;
  };
  items
    .iter()
    .map(crate::functions::math_ast::try_eval_to_f64)
    .collect()
}

/// Numeric nearest point for an `ImplicitRegion` and an inexact point; exact
/// points are left to the symbolic paths (wolframscript answers those with
/// algebraic numbers we do not build).
fn implicit_nearest_for_point(region: &Expr, point: &Expr) -> Option<Vec<f64>> {
  if !expr_contains_real(point) {
    return None;
  }
  implicit_region_nearest_numeric(region, &real_coords(point)?)
}

/// Numeric nearest point of a point `q` to an `ImplicitRegion[pred, {vars}]`
/// whose predicate is a single `==`, `<=`/`<` or `>=`/`>` comparison, found by
/// projected descent on the boundary `lhs - rhs == 0` from several seeds.
/// For an inequality, a `q` already inside the region is its own nearest
/// point. `None` when the region is not of this form or nothing converges.
fn implicit_region_nearest_numeric(
  region: &Expr,
  q: &[f64],
) -> Option<Vec<f64>> {
  use crate::syntax::ComparisonOp as Op;
  let Expr::FunctionCall { name, args } = region else {
    return None;
  };
  if name != "ImplicitRegion" || args.len() != 2 {
    return None;
  }
  let Expr::List(vars) = &args[1] else {
    return None;
  };
  let n = vars.len();
  if n == 0 || n != q.len() {
    return None;
  }
  let var_names: Vec<String> = vars
    .iter()
    .map(|v| match v {
      Expr::Identifier(s) => Some(s.clone()),
      _ => None,
    })
    .collect::<Option<_>>()?;
  let (lhs, rhs, op) = match &args[0] {
    Expr::Comparison {
      operands,
      operators,
    } if operands.len() == 2 && operators.len() == 1 => {
      (operands[0].clone(), operands[1].clone(), operators[0])
    }
    Expr::FunctionCall { name, args } if args.len() == 2 => {
      let op = match name.as_str() {
        "Equal" => Op::Equal,
        "LessEqual" => Op::LessEqual,
        "Less" => Op::Less,
        "GreaterEqual" => Op::GreaterEqual,
        "Greater" => Op::Greater,
        _ => return None,
      };
      (args[0].clone(), args[1].clone(), op)
    }
    _ => return None,
  };
  // Orient so the region is `diff == 0` or `diff <= 0`.
  let diff = match op {
    Op::Equal | Op::LessEqual | Op::Less => call("Subtract", vec![lhs, rhs]),
    Op::GreaterEqual | Op::Greater => call("Subtract", vec![rhs, lhs]),
    _ => return None,
  };
  let is_eq = matches!(op, Op::Equal);

  let eval_at = |e: &Expr, p: &[f64]| -> Option<f64> {
    let vals: Vec<Expr> = p.iter().map(|v| Expr::Real(*v)).collect();
    let bindings: Vec<(&str, &Expr)> = var_names
      .iter()
      .map(String::as_str)
      .zip(vals.iter())
      .collect();
    let sub = crate::syntax::substitute_variables(e, &bindings);
    let v = crate::functions::math_ast::try_eval_to_f64(
      &crate::evaluator::evaluate_expr_to_expr(&sub).ok()?,
    )?;
    v.is_finite().then_some(v)
  };
  let partials: Vec<Expr> = vars
    .iter()
    .map(|v| {
      crate::evaluator::evaluate_expr_to_expr(&call(
        "D",
        vec![diff.clone(), v.clone()],
      ))
    })
    .collect::<Result<_, _>>()
    .ok()?;
  let f = |p: &[f64]| eval_at(&diff, p);
  let grad = |p: &[f64]| -> Option<Vec<f64>> {
    partials.iter().map(|d| eval_at(d, p)).collect()
  };
  let dist2 = |p: &[f64]| -> f64 {
    p.iter().zip(q).map(|(a, b)| (a - b) * (a - b)).sum()
  };
  // Newton steps onto `diff == 0`.
  let project = |p: &mut Vec<f64>| -> Option<()> {
    for _ in 0..30 {
      let v = f(p)?;
      let g = grad(p)?;
      let g2: f64 = g.iter().map(|x| x * x).sum();
      if g2 < 1e-24 {
        return None;
      }
      if v.abs() < 1e-14 {
        break;
      }
      for i in 0..n {
        p[i] -= v * g[i] / g2;
      }
    }
    (f(p)?.abs() < 1e-9).then_some(())
  };

  if !is_eq && f(q)? <= 0.0 {
    return Some(q.to_vec());
  }

  let mut seeds: Vec<Vec<f64>> = vec![q.to_vec()];
  for &r in &[0.5, 1.5, 4.0] {
    for k in 0..(2 * n) {
      let mut s = q.to_vec();
      s[k / 2] += if k % 2 == 0 { r } else { -r };
      seeds.push(s);
    }
    if n == 2 {
      for k in 0..8 {
        let a = std::f64::consts::PI * k as f64 / 4.0;
        seeds.push(vec![q[0] + r * a.cos(), q[1] + r * a.sin()]);
      }
    }
  }

  let mut best: Option<(f64, Vec<f64>)> = None;
  for mut p in seeds {
    if project(&mut p).is_none() {
      continue;
    }
    for _ in 0..500 {
      let Some(g) = grad(&p) else { break };
      let g2: f64 = g.iter().map(|x| x * x).sum();
      if g2 < 1e-24 {
        break;
      }
      let v: Vec<f64> = (0..n).map(|i| q[i] - p[i]).collect();
      let vn: f64 = v.iter().zip(&g).map(|(a, b)| a * b).sum::<f64>() / g2;
      let vt: Vec<f64> = (0..n).map(|i| v[i] - vn * g[i]).collect();
      if vt.iter().map(|x| x * x).sum::<f64>().sqrt() < 1e-13 {
        break;
      }
      let mut t = 1.0;
      let mut moved = false;
      while t > 1e-14 {
        let mut c: Vec<f64> = (0..n).map(|i| p[i] + t * vt[i]).collect();
        if project(&mut c).is_some() && dist2(&c) < dist2(&p) {
          p = c;
          moved = true;
          break;
        }
        t /= 2.0;
      }
      if !moved {
        break;
      }
    }
    // Polish with Newton on the KKT system `p - q + λ∇F = 0, F = 0`; the
    // descent above stalls near 1e-8 because distance is flat at the optimum.
    let residual = |u: &[f64]| -> Option<Vec<f64>> {
      let g = grad(&u[..n])?;
      let mut r: Vec<f64> = (0..n).map(|i| u[i] - q[i] + u[n] * g[i]).collect();
      r.push(f(&u[..n])?);
      Some(r)
    };
    if let Some(g) = grad(&p) {
      let g2: f64 = g.iter().map(|x| x * x).sum();
      let lam = (0..n).map(|i| (q[i] - p[i]) * g[i]).sum::<f64>() / g2;
      let mut u = p.clone();
      u.push(lam);
      for _ in 0..8 {
        let Some(r0) = residual(&u) else { break };
        let m = n + 1;
        let mut jac = vec![vec![0.0; m + 1]; m];
        let mut ok = true;
        for c in 0..m {
          let h = 1e-6 * (1.0 + u[c].abs());
          let (mut a, mut b) = (u.clone(), u.clone());
          a[c] += h;
          b[c] -= h;
          match (residual(&a), residual(&b)) {
            (Some(ra), Some(rb)) => {
              for row in 0..m {
                jac[row][c] = (ra[row] - rb[row]) / (2.0 * h);
              }
            }
            _ => ok = false,
          }
        }
        if !ok {
          break;
        }
        for row in 0..m {
          jac[row][m] = -r0[row];
        }
        // Gaussian elimination with partial pivoting.
        let mut singular = false;
        for col in 0..m {
          let piv = (col..m)
            .max_by(|&x, &y| jac[x][col].abs().total_cmp(&jac[y][col].abs()))
            .unwrap_or(col);
          if jac[piv][col].abs() < 1e-14 {
            singular = true;
            break;
          }
          jac.swap(col, piv);
          for row in 0..m {
            if row != col {
              let fct = jac[row][col] / jac[col][col];
              for k in col..=m {
                jac[row][k] -= fct * jac[col][k];
              }
            }
          }
        }
        if singular {
          break;
        }
        let step: Vec<f64> = (0..m).map(|i| jac[i][m] / jac[i][i]).collect();
        let cand: Vec<f64> = (0..m).map(|i| u[i] + step[i]).collect();
        if f(&cand[..n]).is_none_or(|v| v.abs() > 1e-9) {
          break;
        }
        u = cand;
        if step.iter().all(|x| x.abs() < 1e-15) {
          break;
        }
      }
      if dist2(&u[..n]) <= dist2(&p) + 1e-12 {
        p = u[..n].to_vec();
      }
    }
    let d = dist2(&p);
    if best.as_ref().is_none_or(|(bd, _)| d < *bd - 1e-12) {
      best = Some((d, p));
    }
  }
  best.map(|(_, p)| p)
}

/// RegionDistance[region, point] — the shortest distance from `point` to the
/// (closed) `region`, zero when inside a solid region. Handles Point, Disk/Ball
/// (solid), Circle/Sphere (boundary) and Rectangle/Cuboid (axis-aligned boxes)
/// by building a symbolic distance expression and evaluating it, so exact
/// inputs give exact results and machine numbers give machine results.
fn compute_region_distance(
  region: &Expr,
  point: &Expr,
) -> Result<Expr, InterpreterError> {
  let unevaluated =
    || Ok(call("RegionDistance", vec![region.clone(), point.clone()]));
  if !matches!(point, Expr::List(_)) {
    return unevaluated();
  }
  if let Some(nearest) = implicit_nearest_for_point(region, point) {
    let q = real_coords(point).unwrap_or_default();
    return Ok(Expr::Real(
      nearest
        .iter()
        .zip(q.iter())
        .map(|(a, b)| (a - b) * (a - b))
        .sum::<f64>()
        .sqrt(),
    ));
  }
  if let Some(nearest) = affine_flat_nearest(region, point) {
    return crate::evaluator::evaluate_expr_to_expr(&call(
      "EuclideanDistance",
      vec![point.clone(), nearest],
    ));
  }
  let Expr::FunctionCall { name, args } = region else {
    return unevaluated();
  };

  let euclid = |a: Expr, b: Expr| call("EuclideanDistance", vec![a, b]);
  let sub = |a: Expr, b: Expr| minus2(a, b);
  let zeros = |n: usize| Expr::List(vec![Expr::Integer(0); n].into());

  let expr = match name.as_str() {
    "Point" if args.len() == 1 => euclid(point.clone(), args[0].clone()),
    // HalfSpace — 0 inside, (n.x - c)/Norm[n] outside.
    "HalfSpace" => {
      let Some((normal, bound)) = half_space_parts(args) else {
        return unevaluated();
      };
      let Expr::List(pt) = point else {
        return unevaluated();
      };
      if pt.len() != normal.len() {
        return unevaluated();
      }
      let pt: Vec<Expr> = pt.iter().cloned().collect();
      let dot = half_space_dot(&normal, &pt)?;
      // Signed excess n.x - c decides the side.
      let excess =
        crate::evaluator::evaluate_expr_to_expr(&plus(vec![dot, neg(bound)]))?;
      let Some(excess_f) = crate::functions::math_ast::try_eval_to_f64(&excess)
      else {
        return unevaluated();
      };
      if excess_f <= 0.0 {
        return Ok(Expr::Integer(0));
      }
      let norm_sq: Vec<Expr> = normal
        .iter()
        .map(|a| pow(a.clone(), Expr::Integer(2)))
        .collect();
      let norm = call1("Sqrt", plus(norm_sq));
      return crate::evaluator::evaluate_expr_to_expr(&div2(excess, norm));
    }
    "Disk" | "Ball" => {
      let dim = if name == "Ball" { 3 } else { 2 };
      let center = args.first().cloned().unwrap_or_else(|| zeros(dim));
      let radius = args.get(1).cloned().unwrap_or(Expr::Integer(1));
      // Solid: Max[0, dist - r]. The zero's type controls the result type for
      // points inside the region (0 for exact input, 0. for machine input).
      let zero = if expr_contains_real(point) || expr_contains_real(region) {
        Expr::Real(0.0)
      } else {
        Expr::Integer(0)
      };
      call(
        "Max",
        vec![zero, sub(euclid(point.clone(), center), radius)],
      )
    }
    "Circle" | "Sphere" => {
      let dim = if name == "Sphere" { 3 } else { 2 };
      let center = args.first().cloned().unwrap_or_else(|| zeros(dim));
      let radius = args.get(1).cloned().unwrap_or(Expr::Integer(1));
      // Boundary: Abs[dist - r].
      call1("Abs", sub(euclid(point.clone(), center), radius))
    }
    "Rectangle" | "Cuboid" => {
      let Expr::List(pt) = point else {
        return unevaluated();
      };
      let n = pt.len();
      // Corners with the same defaults as RegionMember.
      let (c1, c2): (Vec<Expr>, Vec<Expr>) = match (args.first(), args.get(1)) {
        (None, _) => (vec![Expr::Integer(0); n], vec![Expr::Integer(1); n]),
        (Some(Expr::List(a)), None) => {
          let a: Vec<Expr> = a.iter().cloned().collect();
          let b = a
            .iter()
            .map(|x| plus(vec![x.clone(), Expr::Integer(1)]))
            .collect();
          (a, b)
        }
        (Some(Expr::List(a)), Some(Expr::List(b))) => {
          (a.iter().cloned().collect(), b.iter().cloned().collect())
        }
        _ => return unevaluated(),
      };
      if c1.len() != n || c2.len() != n {
        return unevaluated();
      }
      // Clamp each coordinate to [min(c1,c2), max(c1,c2)], then take the
      // distance to the clamped point.
      let clamped: Vec<Expr> = (0..n)
        .map(|i| {
          let lo = call("Min", vec![c1[i].clone(), c2[i].clone()]);
          let hi = call("Max", vec![c1[i].clone(), c2[i].clone()]);
          let inner = call("Min", vec![hi, pt[i].clone()]);
          call("Max", vec![lo, inner])
        })
        .collect();
      euclid(point.clone(), Expr::List(clamped.into()))
    }
    "Line" if args.len() == 1 => {
      let Expr::List(pt) = point else {
        return unevaluated();
      };
      let pt_vec: Vec<Expr> = pt.iter().cloned().collect();
      let Expr::List(verts) = &args[0] else {
        return unevaluated();
      };
      match line_nearest_point(verts, point, &pt_vec, pt_vec.len())? {
        Some(nearest) => euclid(point.clone(), nearest),
        None => return unevaluated(),
      }
    }
    "Triangle" | "Polygon" if args.len() == 1 => {
      let Expr::List(pt) = point else {
        return unevaluated();
      };
      let pt_vec: Vec<Expr> = pt.iter().cloned().collect();
      if pt_vec.len() != 2 {
        return unevaluated();
      }
      let Expr::List(vs) = &args[0] else {
        return unevaluated();
      };
      let Some(verts) = polygon_verts_f64(vs) else {
        return unevaluated();
      };
      if verts.len() < 3 {
        return unevaluated();
      }
      let pf = match (
        crate::functions::math_ast::try_eval_to_f64(&pt_vec[0]),
        crate::functions::math_ast::try_eval_to_f64(&pt_vec[1]),
      ) {
        (Some(x), Some(y)) => [x, y],
        _ => return unevaluated(),
      };
      // Inside the closed region → distance 0 (typed by input exactness).
      if point_in_polygon_2d(&verts, pf, 1e-10) {
        return Ok(
          if expr_contains_real(point) || expr_contains_real(region) {
            Expr::Real(0.0)
          } else {
            Expr::Integer(0)
          },
        );
      }
      let mut closed: Vec<Expr> = vs.iter().cloned().collect();
      closed.push(vs[0].clone());
      match line_nearest_point(&closed, point, &pt_vec, 2)? {
        Some(nearest) => euclid(point.clone(), nearest),
        None => return unevaluated(),
      }
    }
    _ => return unevaluated(),
  };

  crate::evaluator::evaluate_expr_to_expr(&expr)
}

/// RegionNearest[region, point] — the point of `region` closest to `point`.
/// For a solid Disk/Ball an interior point maps to itself; otherwise the point
/// is projected onto the boundary. Circle/Sphere always project; Rectangle/
/// Cuboid clamp each coordinate into the box. Built symbolically so exact
/// inputs give exact coordinates (e.g. {6/5, 8/5}).
fn compute_region_nearest(
  region: &Expr,
  point: &Expr,
) -> Result<Expr, InterpreterError> {
  let unevaluated =
    || Ok(call("RegionNearest", vec![region.clone(), point.clone()]));
  let Expr::List(pt) = point else {
    return unevaluated();
  };
  if let Some(nearest) = implicit_nearest_for_point(region, point) {
    return Ok(Expr::List(
      nearest
        .into_iter()
        .map(Expr::Real)
        .collect::<Vec<_>>()
        .into(),
    ));
  }
  if let Some(nearest) = affine_flat_nearest(region, point) {
    return Ok(nearest);
  }
  let pt: Vec<Expr> = pt.iter().cloned().collect();
  let n = pt.len();
  let Expr::FunctionCall { name, args } = region else {
    return unevaluated();
  };

  let eval = crate::evaluator::evaluate_expr_to_expr;
  let to_f64 = crate::functions::math_ast::try_eval_to_f64;

  match name.as_str() {
    // The nearest point of a single Point is the point itself.
    "Point" if args.len() == 1 => eval(&args[0]),
    "Disk" | "Ball" | "Circle" | "Sphere" => {
      let dim = if name == "Ball" || name == "Sphere" {
        3
      } else {
        2
      };
      let center: Vec<Expr> = match args.first() {
        None => vec![Expr::Integer(0); dim],
        Some(Expr::List(c)) => c.iter().cloned().collect(),
        Some(_) => return unevaluated(),
      };
      let radius = args.get(1).cloned().unwrap_or(Expr::Integer(1));
      if center.len() != n {
        return unevaluated();
      }
      let center_list = Expr::List(center.clone().into());
      let dist_sym =
        call("EuclideanDistance", vec![point.clone(), center_list]);
      let Some(dist) = to_f64(&eval(&dist_sym)?) else {
        return unevaluated();
      };
      let Some(r) = to_f64(&radius) else {
        return unevaluated();
      };
      // A point at the center has no unique projection onto the boundary.
      if dist <= 1e-12 {
        return unevaluated();
      }
      let solid = matches!(name.as_str(), "Disk" | "Ball");
      if solid && dist <= r + 1e-10 * r.max(1.0) {
        // Inside the solid region → the point itself.
        return eval(point);
      }
      // Project onto the boundary: center + r * (point - center) / dist.
      let proj: Vec<Expr> = (0..n)
        .map(|i| {
          let diff = minus2(pt[i].clone(), center[i].clone());
          let scaled = div2(times2(radius.clone(), diff), dist_sym.clone());
          plus2(center[i].clone(), scaled)
        })
        .collect();
      eval(&Expr::List(proj.into()))
    }
    "Rectangle" | "Cuboid" => {
      let (c1, c2): (Vec<Expr>, Vec<Expr>) = match (args.first(), args.get(1)) {
        (None, _) => (vec![Expr::Integer(0); n], vec![Expr::Integer(1); n]),
        (Some(Expr::List(a)), None) => {
          let a: Vec<Expr> = a.iter().cloned().collect();
          let b = a
            .iter()
            .map(|x| plus(vec![x.clone(), Expr::Integer(1)]))
            .collect();
          (a, b)
        }
        (Some(Expr::List(a)), Some(Expr::List(b))) => {
          (a.iter().cloned().collect(), b.iter().cloned().collect())
        }
        _ => return unevaluated(),
      };
      if c1.len() != n || c2.len() != n {
        return unevaluated();
      }
      let clamped: Vec<Expr> = (0..n)
        .map(|i| {
          let lo = call("Min", vec![c1[i].clone(), c2[i].clone()]);
          let hi = call("Max", vec![c1[i].clone(), c2[i].clone()]);
          let inner = call("Min", vec![hi, pt[i].clone()]);
          call("Max", vec![lo, inner])
        })
        .collect();
      eval(&Expr::List(clamped.into()))
    }
    "Line" if args.len() == 1 => {
      if let Expr::List(verts) = &args[0]
        && let Some(nearest) = line_nearest_point(verts, point, &pt, n)?
      {
        return Ok(nearest);
      }
      unevaluated()
    }
    // Triangle/Polygon: an interior point maps to itself; otherwise project
    // onto the closest edge of the closed boundary.
    "Triangle" | "Polygon" if args.len() == 1 && n == 2 => {
      let Expr::List(vs) = &args[0] else {
        return unevaluated();
      };
      let Some(verts) = polygon_verts_f64(vs) else {
        return unevaluated();
      };
      if verts.len() < 3 {
        return unevaluated();
      }
      let pf = match (
        crate::functions::math_ast::try_eval_to_f64(&pt[0]),
        crate::functions::math_ast::try_eval_to_f64(&pt[1]),
      ) {
        (Some(x), Some(y)) => [x, y],
        _ => return unevaluated(),
      };
      if point_in_polygon_2d(&verts, pf, 1e-10) {
        return eval(point);
      }
      // Closed boundary = vertices with the first vertex appended.
      let mut closed: Vec<Expr> = vs.iter().cloned().collect();
      closed.push(vs[0].clone());
      match line_nearest_point(&closed, point, &pt, n)? {
        Some(nearest) => Ok(nearest),
        None => unevaluated(),
      }
    }
    _ => unevaluated(),
  }
}

/// SignedRegionDistance[region, point] — like RegionDistance but negative inside
/// a solid region. For Point/Circle/Sphere (measure-zero) it equals the
/// (non-negative) RegionDistance; for Disk/Ball it is `dist - r`, and for
/// Rectangle/Cuboid it is the axis-aligned-box signed distance field.
fn compute_signed_region_distance(
  region: &Expr,
  point: &Expr,
) -> Result<Expr, InterpreterError> {
  let unevaluated = || {
    Ok(call(
      "SignedRegionDistance",
      vec![region.clone(), point.clone()],
    ))
  };
  let Expr::List(pt) = point else {
    return unevaluated();
  };
  let pt: Vec<Expr> = pt.iter().cloned().collect();
  let n = pt.len();
  let Expr::FunctionCall { name, args } = region else {
    return unevaluated();
  };

  let sub = |a: Expr, b: Expr| minus2(a, b);
  let euclid = |a: Expr, b: Expr| call("EuclideanDistance", vec![a, b]);
  let zeros = |k: usize| Expr::List(vec![Expr::Integer(0); k].into());

  let expr = match name.as_str() {
    // Measure-zero regions: signed distance equals the ordinary distance.
    "Point" if args.len() == 1 => euclid(point.clone(), args[0].clone()),
    "Circle" | "Sphere" => {
      let dim = if name == "Sphere" { 3 } else { 2 };
      let center = args.first().cloned().unwrap_or_else(|| zeros(dim));
      let radius = args.get(1).cloned().unwrap_or(Expr::Integer(1));
      call1("Abs", sub(euclid(point.clone(), center), radius))
    }
    // Solid balls: dist - r (negative inside).
    "Disk" | "Ball" => {
      let dim = if name == "Ball" { 3 } else { 2 };
      let center = args.first().cloned().unwrap_or_else(|| zeros(dim));
      let radius = args.get(1).cloned().unwrap_or(Expr::Integer(1));
      sub(euclid(point.clone(), center), radius)
    }
    // Axis-aligned box signed distance:
    //   d_i = max(lo_i - p_i, p_i - hi_i)
    //   sdf = Norm[Max[d_i, 0]] + Min[Max_i d_i, 0]
    "Rectangle" | "Cuboid" => {
      let (c1, c2): (Vec<Expr>, Vec<Expr>) = match (args.first(), args.get(1)) {
        (None, _) => (vec![Expr::Integer(0); n], vec![Expr::Integer(1); n]),
        (Some(Expr::List(a)), None) => {
          let a: Vec<Expr> = a.iter().cloned().collect();
          let b = a
            .iter()
            .map(|x| plus(vec![x.clone(), Expr::Integer(1)]))
            .collect();
          (a, b)
        }
        (Some(Expr::List(a)), Some(Expr::List(b))) => {
          (a.iter().cloned().collect(), b.iter().cloned().collect())
        }
        _ => return unevaluated(),
      };
      if c1.len() != n || c2.len() != n {
        return unevaluated();
      }
      let dx: Vec<Expr> = (0..n)
        .map(|i| {
          let lo = call("Min", vec![c1[i].clone(), c2[i].clone()]);
          let hi = call("Max", vec![c1[i].clone(), c2[i].clone()]);
          call("Max", vec![sub(lo, pt[i].clone()), sub(pt[i].clone(), hi)])
        })
        .collect();
      let clamped: Vec<Expr> = dx
        .iter()
        .map(|d| call("Max", vec![d.clone(), Expr::Integer(0)]))
        .collect();
      let outside = call1("Norm", Expr::List(clamped.into()));
      let inside = call("Min", vec![call("Max", dx), Expr::Integer(0)]);
      plus2(outside, inside)
    }
    // A Line is measure-zero: its signed distance is the ordinary distance.
    "Line" if args.len() == 1 => {
      let Expr::List(verts) = &args[0] else {
        return unevaluated();
      };
      match line_nearest_point(verts, point, &pt, n)? {
        Some(nearest) => euclid(point.clone(), nearest),
        None => return unevaluated(),
      }
    }
    // Solid 2D Triangle/Polygon: distance to the boundary, negated inside.
    "Triangle" | "Polygon" if args.len() == 1 && n == 2 => {
      let Expr::List(vs) = &args[0] else {
        return unevaluated();
      };
      let Some(verts_f) = polygon_verts_f64(vs) else {
        return unevaluated();
      };
      if verts_f.len() < 3 {
        return unevaluated();
      }
      let pf = match (
        crate::functions::math_ast::try_eval_to_f64(&pt[0]),
        crate::functions::math_ast::try_eval_to_f64(&pt[1]),
      ) {
        (Some(x), Some(y)) => [x, y],
        _ => return unevaluated(),
      };
      let mut closed: Vec<Expr> = vs.iter().cloned().collect();
      closed.push(vs[0].clone());
      let Some(nearest) = line_nearest_point(&closed, point, &pt, n)? else {
        return unevaluated();
      };
      let dist = euclid(point.clone(), nearest);
      if point_in_polygon_2d(&verts_f, pf, 1e-10) {
        times2(Expr::Integer(-1), dist)
      } else {
        dist
      }
    }
    _ => return unevaluated(),
  };

  crate::evaluator::evaluate_expr_to_expr(&expr)
}

// ─── FindShortestCurve / ShortestCurveDistance ─────────────────────────

/// Numeric coordinates of a point expression: a list whose components all
/// evaluate to machine floats (exact rationals and constants included).
fn shortest_curve_point(e: &Expr) -> Option<Vec<f64>> {
  if let Expr::List(items) = e {
    items
      .iter()
      .map(crate::functions::math_ast::try_eval_to_f64)
      .collect()
  } else {
    None
  }
}

/// Center and radius of a `Circle`/`Sphere`/`Disk`/`Ball` primitive with the
/// Wolfram Language defaults filled in (center at the origin, radius 1).
/// Fails for the ellipse forms (radius given as a list) and for the arc /
/// sector forms (a third argument), which are not handled by the geodesic
/// code below.
fn circle_center_radius(args: &[Expr], dim: usize) -> Option<(Expr, Expr)> {
  if args.len() > 2 {
    return None;
  }
  let center = match args.first() {
    None => Expr::List(vec![Expr::Integer(0); dim].into()),
    Some(c) => c.clone(),
  };
  let radius = match args.get(1) {
    None => Expr::Integer(1),
    Some(Expr::List(_)) => return None,
    Some(r) => r.clone(),
  };
  Some((center, radius))
}

/// Convex solid primitives where the shortest curve between two member
/// points is the straight segment. Sector/arc argument forms (which break
/// convexity) are excluded by the argument-count guards.
fn is_convex_region(name: &str, args: &[Expr]) -> bool {
  match name {
    "Disk" | "Ball" => {
      // Disk[c, {rx, ry}] (an ellipse) is still convex; Disk[c, r, {θ1, θ2}]
      // (a sector) is not always geodesically convex, so require ≤ 2 args.
      args.len() <= 2
    }
    "Rectangle" | "Cuboid" => args.len() <= 2,
    "Triangle" => args.len() == 1,
    _ => false,
  }
}

/// True when `point` provably belongs to `region` (numeric check via
/// RegionMember). `None` means the membership could not be decided (e.g.
/// symbolic coordinates).
fn region_member_check(region: &Expr, point: &Expr) -> Option<bool> {
  match compute_region_member(region, point) {
    Ok(Expr::Identifier(ref b)) if b == "True" => Some(true),
    Ok(Expr::Identifier(ref b)) if b == "False" => Some(false),
    _ => None,
  }
}

/// Locate `p` on the polyline `verts`: the segment index and parameter in
/// [0, 1] of the closest chain point, provided `p` actually lies on the
/// chain (within a small relative tolerance).
fn polyline_locate(verts: &[Vec<f64>], p: &[f64]) -> Option<(usize, f64)> {
  let dist = |a: &[f64], b: &[f64]| -> f64 {
    a.iter()
      .zip(b)
      .map(|(x, y)| (x - y) * (x - y))
      .sum::<f64>()
      .sqrt()
  };
  let mut best: Option<(usize, f64, f64)> = None;
  for i in 0..verts.len() - 1 {
    let a = &verts[i];
    let b = &verts[i + 1];
    let len2: f64 = a.iter().zip(b).map(|(x, y)| (y - x) * (y - x)).sum();
    let u = if len2 == 0.0 {
      0.0
    } else {
      let dot: f64 = p
        .iter()
        .zip(a.iter().zip(b))
        .map(|(pi, (ai, bi))| (pi - ai) * (bi - ai))
        .sum();
      (dot / len2).clamp(0.0, 1.0)
    };
    let proj: Vec<f64> =
      a.iter().zip(b).map(|(ai, bi)| ai + u * (bi - ai)).collect();
    let err = dist(p, &proj);
    if best.is_none_or(|(_, _, e)| err < e) {
      best = Some((i, u, err));
    }
  }
  let (i, u, err) = best?;
  let scale = p.iter().fold(1.0_f64, |m, x| m.max(x.abs()));
  (err <= 1e-8 * scale).then_some((i, u))
}

/// The shortest path along the polyline `verts` between two points lying on
/// it. Walks the chain between the two positions; for a closed chain (first
/// vertex equals last) both ways around are compared. Returns the path
/// vertices (starting at `s`, ending at `t`) and its length, or `None` when
/// either point is not on the polyline.
fn polyline_shortest_path(
  verts: &[Vec<f64>],
  s: &[f64],
  t: &[f64],
) -> Option<(Vec<Vec<f64>>, f64)> {
  let dim = verts.first()?.len();
  if verts.len() < 2
    || s.len() != dim
    || t.len() != dim
    || verts.iter().any(|v| v.len() != dim)
  {
    return None;
  }
  let dist = |a: &[f64], b: &[f64]| -> f64 {
    a.iter()
      .zip(b)
      .map(|(x, y)| (x - y) * (x - y))
      .sum::<f64>()
      .sqrt()
  };
  let (si, su) = polyline_locate(verts, s)?;
  let (ti, tu) = polyline_locate(verts, t)?;

  // Drop consecutive duplicates (a located endpoint often coincides with a
  // chain vertex) and measure the result.
  let finish = |raw: Vec<Vec<f64>>| -> (Vec<Vec<f64>>, f64) {
    let mut path: Vec<Vec<f64>> = Vec::with_capacity(raw.len());
    for p in raw {
      if path.last().is_none_or(|q| dist(q, &p) > 1e-12) {
        path.push(p);
      }
    }
    if path.len() == 1 {
      path.push(path[0].clone());
    }
    let len = path.windows(2).map(|w| dist(&w[0], &w[1])).sum();
    (path, len)
  };

  // Forward walk from the earlier chain position to the later one.
  let (from, to, reversed) = if (si, su) <= (ti, tu) {
    ((si, su, s), (ti, tu, t), false)
  } else {
    ((ti, tu, t), (si, su, s), true)
  };
  let mut raw = vec![from.2.to_vec()];
  for v in verts.iter().take(to.0 + 1).skip(from.0 + 1) {
    raw.push(v.clone());
  }
  raw.push(to.2.to_vec());
  let (mut path, mut len) = finish(raw);

  // A closed chain also offers the way around through the seam.
  if dist(&verts[0], verts.last().unwrap()) <= 1e-12 {
    let mut raw = vec![from.2.to_vec()];
    for v in verts.iter().take(from.0 + 1).rev() {
      raw.push(v.clone());
    }
    // verts[len-1] == verts[0] was just visited; continue before the seam.
    for v in verts.iter().take(verts.len() - 1).skip(to.0 + 1).rev() {
      raw.push(v.clone());
    }
    raw.push(to.2.to_vec());
    let (alt_path, alt_len) = finish(raw);
    if alt_len < len {
      path = alt_path;
      len = alt_len;
    }
  }

  if reversed {
    path.reverse();
  }
  Some((path, len))
}

/// A polyline path as a machine-precision Line[…] expression, matching the
/// mesh-based (numeric) results wolframscript produces for curve regions.
/// The two query points `s` and `t` are the path's first and last vertices;
/// wolframscript returns them verbatim (exactly as supplied), so they are
/// kept as their original expressions while the interior mesh vertices are
/// emitted at machine precision.
fn polyline_path_to_line(path: &[Vec<f64>], s: &Expr, t: &Expr) -> Expr {
  let last = path.len().saturating_sub(1);
  call1(
    "Line",
    Expr::List(
      path
        .iter()
        .enumerate()
        .map(|(i, p)| {
          if i == 0 {
            s.clone()
          } else if i == last {
            t.clone()
          } else {
            Expr::List(
              p.iter().map(|&x| Expr::Real(x)).collect::<Vec<_>>().into(),
            )
          }
        })
        .collect::<Vec<_>>()
        .into(),
    ),
  )
}

/// FindShortestCurve[reg, s, t] — the shortest curve (minimizing geodesic)
/// between two points s and t on the region reg. Handled analytically:
///   • Circle[c, r]  → the shorter arc, as Circle[c, r, {θ1, θ2}]
///   • convex solids (Disk, Ball, Rectangle, Cuboid, Triangle) → Line[{s, t}]
///   • Line[{p1, …, pn}] chains → the sub-path along the polyline, at machine
///     precision (wolframscript treats curve regions as meshes)
/// Anything else stays unevaluated.
fn compute_find_shortest_curve(
  region: &Expr,
  s: &Expr,
  t: &Expr,
) -> Result<Expr, InterpreterError> {
  let unevaluated = || {
    Ok(call(
      "FindShortestCurve",
      vec![region.clone(), s.clone(), t.clone()],
    ))
  };
  let Expr::FunctionCall { name, args } = region else {
    return unevaluated();
  };

  // Points of another dimension than the curve's.
  if name == "Circle"
    && let Some(bad) = [s, t]
      .into_iter()
      .find(|p| matches!(p, Expr::List(c) if c.len() != 2))
  {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      "FindShortestCurve::realnl: ",
      bad,
      " should be a real-valued point or list of points in dimension 2.",
    ));
    return unevaluated();
  }
  // From a point to itself there is only the point.
  if name == "Line"
    && matches!(s, Expr::List(_))
    && crate::evaluator::expr_equal(s, t)
  {
    return Ok(call("Point", vec![s.clone()]));
  }

  match name.as_str() {
    "Circle" => {
      let Some((center, radius)) = circle_center_radius(args, 2) else {
        return unevaluated();
      };
      // The arc endpoints must be concrete: the short way around depends on
      // the numeric angles.
      let (Some(cf), Some(rf), Some(sf), Some(tf)) = (
        shortest_curve_point(&center),
        crate::functions::math_ast::try_eval_to_f64(&radius),
        shortest_curve_point(s),
        shortest_curve_point(t),
      ) else {
        return unevaluated();
      };
      if cf.len() != 2 || sf.len() != 2 || tf.len() != 2 {
        return unevaluated();
      }
      // Both points must lie on the circle.
      for p in [&sf, &tf] {
        let d = ((p[0] - cf[0]).powi(2) + (p[1] - cf[1]).powi(2)).sqrt();
        if (d - rf).abs() > 1e-8 * rf.abs().max(1.0) {
          return unevaluated();
        }
      }
      // Exact angular position of a point: ArcTan[x - cx, y - cy].
      let (Expr::List(cc), Expr::List(sc), Expr::List(tc)) = (&center, s, t)
      else {
        return unevaluated();
      };
      let angle_of = |p: &crate::ExprList| -> Result<Expr, InterpreterError> {
        let comp = |i: usize| plus(vec![p[i].clone(), neg(cc[i].clone())]);
        evaluate_expr_to_expr(&call("ArcTan", vec![comp(0), comp(1)]))
      };
      let theta_s = angle_of(sc)?;
      let theta_t = angle_of(tc)?;
      let ns = (sf[1] - cf[1]).atan2(sf[0] - cf[0]);
      let nt = (tf[1] - cf[1]).atan2(tf[0] - cf[0]);
      let ((lo, nlo), (hi, nhi)) = if ns <= nt {
        ((theta_s, ns), (theta_t, nt))
      } else {
        ((theta_t, nt), (theta_s, ns))
      };
      // (Of two halves of the circle, the one that starts at the larger angle
      // unless that is negative.)
      let spec = if nhi - nlo < std::f64::consts::PI - 1e-12 {
        vec![lo, hi]
      } else {
        // The short way crosses the ±π branch cut of ArcTan: start at the
        // larger angle and end at the smaller one shifted by a full turn.
        let shifted = evaluate_expr_to_expr(&plus(vec![
          lo,
          times(vec![Expr::Integer(2), const_expr("Pi")]),
        ]))?;
        vec![hi, shifted]
      };
      Ok(call(
        "Circle",
        vec![center, radius, Expr::List(spec.into())],
      ))
    }
    _ if is_convex_region(name, args) => {
      // In a convex solid the geodesic is the straight segment. Both
      // endpoints must provably belong to the region.
      for p in [s, t] {
        if region_member_check(region, p) != Some(true) {
          return unevaluated();
        }
      }
      Ok(call1("Line", Expr::List(vec![s.clone(), t.clone()].into())))
    }
    "Line" if args.len() == 1 => {
      let Expr::List(pts) = &args[0] else {
        return unevaluated();
      };
      let Some(verts) = pts
        .iter()
        .map(shortest_curve_point)
        .collect::<Option<Vec<_>>>()
      else {
        return unevaluated();
      };
      let (Some(sf), Some(tf)) =
        (shortest_curve_point(s), shortest_curve_point(t))
      else {
        return unevaluated();
      };
      match polyline_shortest_path(&verts, &sf, &tf) {
        Some((path, _)) => Ok(polyline_path_to_line(&path, s, t)),
        None => unevaluated(),
      }
    }
    _ => unevaluated(),
  }
}

/// ShortestCurveDistance[reg, s, t] — the geodesic distance between two
/// points on reg, i.e. ArcLength[FindShortestCurve[reg, s, t]]:
///   • Circle/Sphere → r ArcCos[(s-c).(t-c)/r²] (kept symbolic when the
///     coordinates are, e.g. ShortestCurveDistance[Sphere[], {1,0,0},
///     {x,y,z}] gives ArcCos[x])
///   • convex solids → the Euclidean distance Sqrt[Σ (tᵢ-sᵢ)²]
///   • Line[…] chains → the machine-precision length along the polyline
fn compute_shortest_curve_distance(
  region: &Expr,
  s: &Expr,
  t: &Expr,
) -> Result<Expr, InterpreterError> {
  let unevaluated = || {
    Ok(call(
      "ShortestCurveDistance",
      vec![region.clone(), s.clone(), t.clone()],
    ))
  };
  let Expr::FunctionCall { name, args } = region else {
    return unevaluated();
  };

  let sub = |a: &Expr, b: &Expr| plus(vec![a.clone(), neg(b.clone())]);
  // A region without a place or size has no curves.
  let listed = |e: &Expr| matches!(e, Expr::List(_));
  let sized =
    |e: &Expr| crate::functions::math_ast::try_eval_to_f64(e).is_some();
  let stated = match name.as_str() {
    "Circle" | "Sphere" | "Disk" | "Ball" => {
      args.first().is_none_or(listed)
        && args.get(1).is_none_or(|r| match r {
          Expr::List(axes) => axes.iter().all(sized),
          r => name == "Disk" || sized(r),
        })
    }
    "Rectangle" | "Cuboid" | "Triangle" => args.iter().all(listed),
    _ => true,
  };
  if !stated {
    return unevaluated();
  }

  match name.as_str() {
    "Circle" | "Sphere" => {
      let dim = if name.as_str() == "Sphere" { 3 } else { 2 };
      let Some((center, radius)) = circle_center_radius(args, dim) else {
        return unevaluated();
      };
      let (Expr::List(cc), Expr::List(sc), Expr::List(tc)) = (&center, s, t)
      else {
        return unevaluated();
      };
      if sc.len() != cc.len() || tc.len() != cc.len() {
        return unevaluated();
      }
      // Concrete points must lie on the circle/sphere; symbolic coordinates
      // are taken at face value (the doc formula case).
      if let (Some(cf), Some(rf)) = (
        shortest_curve_point(&center),
        crate::functions::math_ast::try_eval_to_f64(&radius),
      ) {
        for p in [s, t] {
          if let Some(pf) = shortest_curve_point(p) {
            let d2: f64 =
              pf.iter().zip(&cf).map(|(a, b)| (a - b) * (a - b)).sum();
            if (d2.sqrt() - rf).abs() > 1e-8 * rf.abs().max(1.0) {
              return unevaluated();
            }
          }
        }
      }
      // r ArcCos[(s-c).(t-c)/r²] — the great-circle distance.
      let dot = plus(
        (0..cc.len())
          .map(|i| times(vec![sub(&sc[i], &cc[i]), sub(&tc[i], &cc[i])]))
          .collect(),
      );
      let unit_radius = matches!(radius, Expr::Integer(1));
      let inner = if unit_radius {
        dot
      } else {
        div2(dot, pow(radius.clone(), Expr::Integer(2)))
      };
      let arc = call1("ArcCos", inner);
      let expr = if unit_radius {
        arc
      } else {
        times(vec![radius, arc])
      };
      evaluate_expr_to_expr(&expr)
    }
    // (wolframscript measures straight through any sector.)
    _ if is_convex_region(name, args) || name == "Disk" && args.len() == 3 => {
      for p in [s, t] {
        // Reject only points that provably lie outside; symbolic points
        // fall through to the distance formula.
        if region_member_check(region, p) == Some(false) {
          return unevaluated();
        }
      }
      let (Expr::List(sc), Expr::List(tc)) = (s, t) else {
        return unevaluated();
      };
      if sc.len() != tc.len() {
        return unevaluated();
      }
      // Sqrt[Σ (tᵢ-sᵢ)²] — spelled out (rather than EuclideanDistance) so
      // symbolic coordinates give Sqrt[x² + (-1 + y)²] without Abs, as
      // wolframscript does for this function.
      let sum = plus(
        (0..sc.len())
          .map(|i| pow(sub(&tc[i], &sc[i]), Expr::Integer(2)))
          .collect(),
      );
      evaluate_expr_to_expr(&make_sqrt(sum))
    }
    "Line" if args.len() == 1 => {
      let Expr::List(pts) = &args[0] else {
        return unevaluated();
      };
      let Some(verts) = pts
        .iter()
        .map(shortest_curve_point)
        .collect::<Option<Vec<_>>>()
      else {
        return unevaluated();
      };
      let (Some(sf), Some(tf)) =
        (shortest_curve_point(s), shortest_curve_point(t))
      else {
        return unevaluated();
      };
      match polyline_shortest_path(&verts, &sf, &tf) {
        Some((_, len)) => Ok(Expr::Real(len)),
        None => unevaluated(),
      }
    }
    _ => unevaluated(),
  }
}

// ─── Area ──────────────────────────────────────────────────────────────

/// Compute the area of a geometric region.
/// `Region[reg, opts…]` is a display wrapper around a geometric region;
/// region functions operate on the wrapped region itself.
fn strip_region_wrapper(expr: &Expr) -> &Expr {
  if let Expr::FunctionCall { name, args } = expr
    && name == "Region"
    && !args.is_empty()
  {
    &args[0]
  } else {
    expr
  }
}

/// PolygonCoordinates[Polygon[pts]] / [Triangle[pts]] — the polygon vertices in
/// canonical (Sort) order. Only non-degenerate 2-D polygons are handled; the
/// call is left unevaluated for 3-D vertices, fewer than three points, or a
/// zero-area (collinear/duplicate) polygon, matching wolframscript.
fn polygon_coordinates(
  region: &Expr,
  orig: &[Expr],
) -> Result<Expr, InterpreterError> {
  let uneval = || Ok(unevaluated("PolygonCoordinates", orig));
  let pts = match region {
    Expr::FunctionCall { name, args }
      if (name == "Polygon" || name == "Triangle") && !args.is_empty() =>
    {
      match &args[0] {
        Expr::List(pts) => pts,
        _ => return uneval(),
      }
    }
    _ => return uneval(),
  };
  // Every vertex must be a 2-D point.
  if pts.len() < 3
    || !pts
      .iter()
      .all(|p| matches!(p, Expr::List(c) if c.len() == 2))
  {
    return uneval();
  }
  // Shoelace area: Sum_i (x_i*y_{i+1} - x_{i+1}*y_i). Build it symbolically so
  // the zero test is exact for integer/rational vertices.
  let coord = |p: &Expr, i: usize| -> Expr {
    if let Expr::List(c) = p {
      c[i].clone()
    } else {
      Expr::Integer(0)
    }
  };
  if let Some(crossings) = polygon_crossings(pts) {
    let mut all = pts.to_vec();
    all.extend(crossings);
    return crate::evaluator::evaluate_function_call_ast(
      "Union",
      &[Expr::List(all.into())],
    );
  }
  let mut terms = Vec::with_capacity(pts.len());
  for i in 0..pts.len() {
    let j = (i + 1) % pts.len();
    let cross = call(
      "Subtract",
      vec![
        times(vec![coord(&pts[i], 0), coord(&pts[j], 1)]),
        times(vec![coord(&pts[j], 0), coord(&pts[i], 1)]),
      ],
    );
    terms.push(cross);
  }
  let area2 = crate::evaluator::evaluate_expr_to_expr(&plus(terms))?;
  // A zero (twice-)area means the polygon is degenerate (collinear/duplicate).
  let degenerate = match &area2 {
    Expr::Integer(0) => true,
    Expr::Real(r) => r.abs() < 1e-12,
    _ => false,
  };
  if degenerate {
    return uneval();
  }
  // Canonical vertex order.
  crate::evaluator::evaluate_function_call_ast(
    "Sort",
    &[Expr::List(pts.clone())],
  )
}

/// The points in which edges of a polygon with rational vertices cross
/// inside of both edges. `None` if there are none.
fn polygon_crossings(points: &[Expr]) -> Option<Vec<Expr>> {
  use crate::functions::math_ast::expr_to_rational;
  let points = points
    .iter()
    .map(|p| match p {
      Expr::List(c) if c.iter().all(|x| expr_to_rational(x).is_some()) => {
        Some((c[0].clone(), c[1].clone()))
      }
      _ => None,
    })
    .collect::<Option<Vec<_>>>()?;
  let value = |e: Expr| evaluate_expr_to_expr(&e).ok();
  let difference = |a: &Expr, b: &Expr| value(minus2(a.clone(), b.clone()));
  let cross = |a: &(Expr, Expr), b: &(Expr, Expr)| {
    value(minus2(
      times2(a.0.clone(), b.1.clone()),
      times2(a.1.clone(), b.0.clone()),
    ))
  };
  let n = points.len();
  let mut found = Vec::new();
  for i in 0..n {
    for j in i + 2..n {
      let (a, c) = (&points[i], &points[j]);
      let (b, d) = (&points[i + 1], &points[(j + 1) % n]);
      let along = |from: &(Expr, Expr), to: &(Expr, Expr)| {
        Some((difference(&to.0, &from.0)?, difference(&to.1, &from.1)?))
      };
      let (u, v, w) = (along(a, b)?, along(c, d)?, along(a, c)?);
      let determinant = cross(&u, &v)?;
      if matches!(determinant, Expr::Integer(0)) {
        continue;
      }
      // Where on either edge the lines meet, from 0 to 1.
      let s = value(div2(cross(&w, &v)?, determinant.clone()))?;
      let t = value(div2(cross(&w, &u)?, determinant))?;
      let inside =
        |v: &Expr| expr_to_rational(v).is_some_and(|(p, q)| p > 0 && p < q);
      if inside(&s) && inside(&t) {
        let point = |start: &Expr, step: &Expr| {
          value(plus2(start.clone(), times2(s.clone(), step.clone())))
        };
        found.push(Expr::List(
          vec![point(&a.0, &u.0)?, point(&a.1, &u.1)?].into(),
        ));
      }
    }
  }
  (!found.is_empty()).then_some(found)
}

/// The measure of a region with machine numbers has machine numbers.
fn at_region_precision(measure: Expr, region: &Expr) -> Expr {
  let unevaluated = matches!(&measure, Expr::FunctionCall { name, .. }
    if matches!(name.as_str(), "Area" | "Volume" | "ArcLength" | "RegionMeasure"));
  if unevaluated
    || !crate::functions::math_ast::contains_inexact_real(region)
    || matches!(&measure, Expr::Integer(0) | Expr::Identifier(_))
  {
    return measure;
  }
  crate::evaluator::evaluate_expr_to_expr(&call1("N", measure.clone()))
    .unwrap_or(measure)
}

fn compute_region_measure(expr: &Expr) -> Result<Expr, InterpreterError> {
  // Ellipsoid[c, {r1, ..., rn}]:
  //   2D -> Pi * r1 * r2
  //   3D -> (4 Pi r1 r2 r3) / 3
  // Other shapes: not yet routed through RegionMeasure (Area/Volume
  // already cover Disk, Cuboid, Sphere, Cylinder, Cone elsewhere).
  if let Expr::FunctionCall { name, args } = expr
    && name == "Ellipsoid"
    && args.len() == 2
    && let (Expr::List(center), Expr::List(radii)) = (&args[0], &args[1])
    && center.len() == radii.len()
  {
    match radii.len() {
      2 => {
        let area =
          times(vec![const_expr("Pi"), radii[0].clone(), radii[1].clone()]);
        return crate::evaluator::evaluate_expr_to_expr(&area);
      }
      3 => {
        let product = times(vec![
          Expr::Integer(4),
          const_expr("Pi"),
          radii[0].clone(),
          radii[1].clone(),
          radii[2].clone(),
        ]);
        let volume = div2(product, Expr::Integer(3));
        return crate::evaluator::evaluate_expr_to_expr(&volume);
      }
      _ => {}
    }
  }

  // For the remaining primitives, RegionMeasure is the measure of the
  // region's *intrinsic* dimension, so it delegates to the matching helper:
  //   2D regions / surfaces → Area, 3D solids → Volume, curves → ArcLength.
  let unevaluated = || Ok(call1("RegionMeasure", expr.clone()));
  // A delegated helper may return its own unevaluated wrapper (Area[…],
  // Volume[…], ArcLength[…]) when it cannot handle the shape; in that case
  // present it back as an unevaluated RegionMeasure instead.
  let or_unevaluated = |result: Result<Expr, InterpreterError>| match &result {
    Ok(Expr::FunctionCall { name, .. })
      if matches!(name.as_str(), "Area" | "Volume" | "ArcLength") =>
    {
      unevaluated()
    }
    _ => result,
  };

  if let Expr::FunctionCall { name, args } = expr {
    match name.as_str() {
      "StadiumShape" if stadium_parts(args).is_some() => {
        let (p1, p2, r) = stadium_parts(args).unwrap();
        return stadium_area(&p1, &p2, &r, false);
      }
      // 2-dimensional regions: area.
      "Disk" | "Rectangle" | "Triangle" | "Polygon" | "Annulus" => {
        return or_unevaluated(compute_area(expr));
      }
      // Unbounded regions have infinite measure in their intrinsic dimension.
      "HalfPlane" | "InfinitePlane" | "HalfLine" | "InfiniteLine"
      | "HalfSpace" | "ConicHullRegion" => {
        return Ok(id_expr("Infinity"));
      }
      // Parallelogram[p, {v1, v2}] — the area spanned by v1 and v2 is
      // Sqrt[Det of the Gram matrix] = Sqrt[(v1.v1)(v2.v2) - (v1.v2)^2],
      // which reduces to |Det[{v1, v2}]| in the plane but also covers
      // parallelograms embedded in higher-dimensional space.
      // Parallelogram[] is the unit square {0,0} + {{0,1},{1,0}}.
      // A two-vector Parallelepiped is the same planar region; the
      // three-vector form falls through to the volume arm below.
      "Parallelogram" | "Parallelepiped"
        if parallelogram_parts(args).is_some() =>
      {
        let Some((_, v1, v2)) = parallelogram_parts(args) else {
          return unevaluated();
        };
        if v1.len() == 2 {
          return det_measure(
            vec![Expr::List(v1.into()), Expr::List(v2.into())],
            1,
          );
        }
        let dot = |a: &[Expr], b: &[Expr]| {
          call(
            "Dot",
            vec![Expr::List(a.to_vec().into()), Expr::List(b.to_vec().into())],
          )
        };
        let gram_det = call(
          "Subtract",
          vec![
            times(vec![dot(&v1, &v1), dot(&v2, &v2)]),
            pow(dot(&v1, &v2), Expr::Integer(2)),
          ],
        );
        let area = call1("Sqrt", gram_det);
        return crate::evaluator::evaluate_expr_to_expr(&area);
      }
      // Torus[{x,y,z}, {r1, r2}] is the surface with inner radius r1 and
      // outer radius r2: tube radius a = (r2-r1)/2 around a circle of
      // radius c = (r1+r2)/2, so the area is 4 Pi^2 a c = Pi^2 (r2^2 - r1^2).
      // FilledTorus is the enclosed solid: 2 Pi^2 a^2 c.
      "Torus" | "FilledTorus" => {
        let Some((_, r1, r2)) = torus_parts(args) else {
          return unevaluated();
        };
        let half = |e: Expr| div2(e, Expr::Integer(2));
        let tube = half(call("Subtract", vec![r2.clone(), r1.clone()]));
        let ring = half(plus(vec![r1, r2]));
        let pi_sq = pow(const_expr("Pi"), Expr::Integer(2));
        let measure = if name == "Torus" {
          times(vec![Expr::Integer(4), pi_sq, tube, ring])
        } else {
          let tube_sq = pow(tube, Expr::Integer(2));
          times(vec![Expr::Integer(2), pi_sq, tube_sq, ring])
        };
        return crate::evaluator::evaluate_expr_to_expr(&measure);
      }
      // A Sphere is a 2-dimensional surface embedded in 3-space, so its
      // measure is the surface area (Area already returns 4 Pi r^2).
      "Sphere" => {
        return or_unevaluated(compute_area(expr));
      }
      // 3-dimensional solids: volume.
      "Cuboid" | "Cylinder" | "Cone" | "Parallelepiped" | "Prism"
      | "Pyramid" => {
        return or_unevaluated(compute_volume(expr));
      }
      // Platonic-solid primitives are 3-D solids: volume.
      "Cube" | "Hexahedron" | "Octahedron" | "Dodecahedron" | "Icosahedron"
        if platonic_center_edge(args).is_some() =>
      {
        return or_unevaluated(compute_volume(expr));
      }
      // wolframscript's RegionMeasure for a SphericalShell is (quirkily)
      // NOT its volume but 4 Pi (r2^2 - r1^2) — replicated for
      // conformance.
      "SphericalShell" if spherical_shell_radii(args).is_some() => {
        let (r1, r2) = spherical_shell_radii(args).unwrap();
        return spherical_shell_measure(&r1, &r2, 2, 1);
      }
      // A CapsuleShape measures as its volume.
      "CapsuleShape" if capsule_height_sq_radius(args).is_some() => {
        return or_unevaluated(compute_volume(expr));
      }
      // wolframscript's RegionMeasure for any valid DiskSegment is
      // (quirkily) the constant 2 — its dimension, not its area.
      // Replicated for conformance.
      "DiskSegment"
        if disk_segment_parts(args).is_some_and(|(.., d)| d >= 0.0) =>
      {
        return Ok(Expr::Integer(2));
      }
      // A simplex's measure is in its intrinsic dimension: for n vertices in
      // (n-1)-space it is |Det[edges]| / (n-1)! (triangle area, tetrahedron
      // volume, ...).
      "Tetrahedron" | "Simplex" => {
        // The regular-tetrahedron primitive forms ([], [l], [center, l], …)
        // measure as their volume.
        if name == "Tetrahedron" && platonic_center_edge(args).is_some() {
          return or_unevaluated(compute_volume(expr));
        }
        // Simplex[n] is the standard n-simplex (origin plus the n unit
        // vectors); its intrinsic measure is 1/n!. The degenerate 0-simplex
        // (a point) is left unevaluated, matching wolframscript.
        if name == "Simplex"
          && args.len() == 1
          && let Expr::Integer(n) = &args[0]
          && *n >= 1
        {
          return crate::evaluator::evaluate_expr_to_expr(&div2(
            Expr::Integer(1),
            Expr::FunctionCall {
              name: "Factorial".to_string(),
              args: vec![args[0].clone()].into(),
            },
          ));
        }
        if args.len() == 1
          && let Expr::List(pts) = &args[0]
          && let Some(edges) = simplex_edges(pts)
        {
          return match factorial_small(pts.len() - 1) {
            Some(f) => det_measure(edges, f),
            None => unevaluated(),
          };
        }
        return unevaluated();
      }
      // 1-dimensional curves: arc length.
      "Circle" | "Line" => {
        return or_unevaluated(compute_arc_length(expr));
      }
      // Ball[c, r] is an n-ball whose dimension is the length of its center
      // vector (default {0, 0, 0}, radius 1). Its measure is the closed-form
      // n-ball volume  Pi^(n/2) r^n / Gamma[n/2 + 1].
      "Ball" => {
        let (n, radius) = match args.len() {
          0 => (3usize, Expr::Integer(1)),
          1 | 2 => {
            let Expr::List(center) = &args[0] else {
              return unevaluated();
            };
            if center.is_empty() {
              return unevaluated();
            }
            let radius = if args.len() == 2 {
              args[1].clone()
            } else {
              Expr::Integer(1)
            };
            (center.len(), radius)
          }
          _ => return unevaluated(),
        };
        let half_n = div2(Expr::Integer(n as i128), Expr::Integer(2));
        let pi_pow = pow(const_expr("Pi"), half_n.clone());
        let r_pow = pow(radius, Expr::Integer(n as i128));
        let gamma = call("Gamma", vec![plus(vec![half_n, Expr::Integer(1)])]);
        let measure = div2(times(vec![pi_pow, r_pow]), gamma);
        return crate::evaluator::evaluate_expr_to_expr(&measure);
      }
      // Point — 0-dimensional, so the measure is the counting measure:
      // a single point ({x, y, …}) has measure 1; a list of points
      // ({{…}, {…}, …}) has measure equal to the number of points.
      "Point" if args.len() == 1 => {
        if let Expr::List(items) = &args[0]
          && !items.is_empty()
        {
          let all_points = items.iter().all(|e| matches!(e, Expr::List(_)));
          if all_points {
            return Ok(Expr::Integer(items.len() as i128));
          }
          let any_points = items.iter().any(|e| matches!(e, Expr::List(_)));
          if !any_points {
            // A flat coordinate list is a single point.
            return Ok(Expr::Integer(1));
          }
        }
        return unevaluated();
      }
      _ => {}
    }
  }
  unevaluated()
}

/// Compute the intrinsic (manifold) dimension of a geometric region: the
/// number of independent directions you can move within it. This is distinct
/// from the embedding dimension — a Circle in the plane has dimension 1, a
/// Sphere in 3-space has dimension 2.
fn compute_region_dimension(expr: &Expr) -> Result<Expr, InterpreterError> {
  let unevaluated = || Ok(call1("RegionDimension", expr.clone()));
  // Length of a coordinate-list argument (a single point {x, y, …}).
  let coord_len = |e: &Expr| -> Option<usize> {
    match e {
      Expr::List(items) if !items.is_empty() => Some(items.len()),
      _ => None,
    }
  };
  if let Expr::FunctionCall { name, args } = expr {
    match name.as_str() {
      "StadiumShape" if stadium_parts(args).is_some() => {
        return Ok(Expr::Integer(2));
      }
      // Regions of fixed intrinsic dimension.
      "Disk" | "Rectangle" | "Triangle" | "Polygon" | "RegularPolygon"
      | "Annulus" | "Parallelogram" | "HalfPlane" | "InfinitePlane"
      | "Torus" => return Ok(Expr::Integer(2)),
      // DiskSegment needs a valid argument shape (DiskSegment[] stays
      // unevaluated in wolframscript).
      "DiskSegment" if disk_segment_parts(args).is_some() => {
        return Ok(Expr::Integer(2));
      }
      // A half-space has the dimension of its ambient space.
      "HalfSpace" if half_space_parts(args).is_some() => {
        let (normal, _) = half_space_parts(args).unwrap();
        return Ok(Expr::Integer(normal.len() as i128));
      }
      "Circle" | "Line" | "HalfLine" | "InfiniteLine" => {
        return Ok(Expr::Integer(1));
      }
      "Cylinder" | "Cone" | "Tetrahedron" | "FilledTorus" | "Cube"
      | "Hexahedron" | "Octahedron" | "Dodecahedron" | "Icosahedron"
      | "SphericalShell" | "CapsuleShape" | "Prism" | "Pyramid" => {
        return Ok(Expr::Integer(3));
      }
      "Point" => return Ok(Expr::Integer(0)),
      // Ball / Ellipsoid are solid: their dimension is the length of the
      // center vector (default unit ball / sphere lives in 3-space).
      "Ball" | "Ellipsoid" => {
        if args.is_empty() {
          return Ok(Expr::Integer(3));
        }
        if let Some(n) = coord_len(&args[0]) {
          return Ok(Expr::Integer(n as i128));
        }
        return unevaluated();
      }
      // Cuboid[p1, …] is a solid hyper-rectangle whose dimension is the
      // length of its defining corner (default {0,0,0} → 3).
      "Cuboid" => {
        if args.is_empty() {
          return Ok(Expr::Integer(3));
        }
        if let Some(n) = coord_len(&args[0]) {
          return Ok(Expr::Integer(n as i128));
        }
        return unevaluated();
      }
      // A Sphere is the (n-1)-dimensional surface of an n-ball, so its
      // dimension is (length of center) - 1; the default sphere is 3-D.
      "Sphere" => {
        if args.is_empty() {
          return Ok(Expr::Integer(2));
        }
        if let Some(n) = coord_len(&args[0])
          && n >= 1
        {
          return Ok(Expr::Integer(n as i128 - 1));
        }
        return unevaluated();
      }
      // Simplex[n] is an n-simplex; Simplex[{p0, …, pk}] is a k-simplex.
      "Simplex" if args.len() == 1 => match &args[0] {
        Expr::Integer(n) if *n >= 0 => return Ok(Expr::Integer(*n)),
        Expr::List(pts) if !pts.is_empty() => {
          return Ok(Expr::Integer(pts.len() as i128 - 1));
        }
        _ => return unevaluated(),
      },
      // Parallelepiped[p, {v1, …, vk}] is spanned by k vectors.
      "Parallelepiped" if args.len() == 2 => {
        if let Expr::List(vecs) = &args[1]
          && !vecs.is_empty()
        {
          return Ok(Expr::Integer(vecs.len() as i128));
        }
        return unevaluated();
      }
      _ => {}
    }
  }
  unevaluated()
}

/// RegionEmbeddingDimension[region] — the dimension of the ambient space the
/// region lives in, i.e. the number of coordinates. This equals the number of
/// `{min, max}` pairs in the region's bounding box.
fn compute_region_embedding_dimension(expr: &Expr) -> Expr {
  if let Expr::FunctionCall { name, args } = expr {
    match name.as_str() {
      // The standard n-simplex lives in n dimensions.
      "Simplex" if matches!(args.as_slice(), [Expr::Integer(n)] if *n >= 1) => {
        return args[0].clone();
      }
      "StadiumShape" if stadium_parts(args).is_some() => {
        return Expr::Integer(2);
      }
      "Torus" | "FilledTorus" => {
        if torus_parts(args).is_some() {
          return Expr::Integer(3);
        }
      }
      "Parallelogram" => {
        if let Some((p, _, _)) = parallelogram_parts(args) {
          return Expr::Integer(p.len() as i128);
        }
      }
      // HalfPlane[{p1, p2}, w] / HalfPlane[p, v, w] — ambient space of the
      // defining points. InfinitePlane[{p1, p2, p3}] / InfinitePlane[p,
      // {v1, v2}] likewise.
      "HalfPlane" | "InfinitePlane" => {
        let first_coord = match args.first() {
          Some(Expr::List(items)) if !items.is_empty() => {
            if let Expr::List(p) = &items[0] {
              // A list of defining points: use one point's length.
              Some(p.len())
            } else {
              // A single coordinate vector.
              Some(items.len())
            }
          }
          _ => None,
        };
        if let Some(n) = first_coord {
          return Expr::Integer(n as i128);
        }
      }
      _ => {}
    }
  }
  match compute_region_bounds(expr) {
    Expr::List(ref bounds) => Expr::Integer(bounds.len() as i128),
    _ => call1("RegionEmbeddingDimension", expr.clone()),
  }
}

/// The base point and direction vectors of an `InfiniteLine` or
/// `InfinitePlane`, in either its points form or its point-and-directions
/// form.
fn flat_region_parts(
  name: &str,
  args: &[Expr],
) -> Option<(Vec<Expr>, Vec<Vec<Expr>>)> {
  let as_vec = |e: &Expr| match e {
    Expr::List(c) if c.iter().all(|x| !matches!(x, Expr::List(_))) => {
      Some(c.to_vec())
    }
    _ => None,
  };
  let sub = |a: &[Expr], b: &[Expr]| -> Vec<Expr> {
    a.iter()
      .zip(b)
      .map(|(x, y)| eval_binop("Subtract", x.clone(), y.clone()))
      .collect()
  };
  let (point, dirs) = match (name, args) {
    ("InfiniteLine", [Expr::List(pts)]) if pts.len() == 2 => {
      let (p1, p2) = (as_vec(&pts[0])?, as_vec(&pts[1])?);
      let v = sub(&p2, &p1);
      (p1, vec![v])
    }
    ("InfiniteLine", [p, v]) => (as_vec(p)?, vec![as_vec(v)?]),
    ("InfinitePlane", [Expr::List(pts)]) if pts.len() == 3 => {
      let p1 = as_vec(&pts[0])?;
      let (p2, p3) = (as_vec(&pts[1])?, as_vec(&pts[2])?);
      let dirs = vec![sub(&p2, &p1), sub(&p3, &p1)];
      (p1, dirs)
    }
    ("InfinitePlane", [p, Expr::List(vs)]) if vs.len() == 2 => (
      as_vec(p)?,
      vs.iter().map(as_vec).collect::<Option<Vec<_>>>()?,
    ),
    _ => return None,
  };
  dirs
    .iter()
    .all(|v| v.len() == point.len())
    .then_some((point, dirs))
}

/// RegionBounds[region, type]: "Minimal" and "Sufficient" bounds are the
/// tight ones; "Finite" bounds of an infinite line are those of the two
/// points defining it.
fn compute_region_bounds_typed(region: &Expr, kind: &Expr) -> Option<Expr> {
  let Expr::String(kind) = kind else {
    return None;
  };
  match kind.as_str() {
    "Minimal" | "Sufficient" => Some(compute_region_bounds(region)),
    "Finite" => {
      if let Expr::FunctionCall { name, args } = region
        && name == "InfiniteLine"
        && let Some((p, dirs)) = flat_region_parts(name, args)
      {
        let q: Vec<Expr> = p
          .iter()
          .zip(&dirs[0])
          .map(|(a, b)| eval_binop("Plus", a.clone(), b.clone()))
          .collect();
        return points_bounds(&[Expr::List(p.into()), Expr::List(q.into())]);
      }
      // Bounds that are already finite.
      let b = compute_region_bounds(region);
      let s = crate::syntax::expr_to_string(&b);
      (!s.contains("Infinity") && !s.starts_with("RegionBounds[")).then_some(b)
    }
    _ => None,
  }
}

/// Claims the memory of a region's bounds when its dimension is given as a
/// number (`Simplex[n]`), so `Simplex[2^63]` fails with General::nomem.
fn claim_region_bounds(expr: &Expr) -> Result<(), InterpreterError> {
  if let Expr::FunctionCall { name, args } = expr
    && name == "Simplex"
    && let [Expr::Integer(n)] = args.as_slice()
    && *n >= 1
  {
    let n = usize::try_from(*n).unwrap_or(usize::MAX);
    crate::evaluator::reserve_nested_array(&[n, 2])?;
  }
  Ok(())
}

/// Compute the axis-aligned bounding box of a geometric region as a list of
/// `{min, max}` pairs, one per dimension.
fn compute_region_bounds(expr: &Expr) -> Expr {
  let unevaluated = || call1("RegionBounds", expr.clone());
  // HalfLine[{p1, p2}] — half-line from p1 toward p2. Each dimension's
  // bounds depend on the sign of (p2 - p1)[d]:
  //   positive  → [p1[d], Infinity]
  //   negative  → [-Infinity, p1[d]]
  //   zero      → [p1[d], p1[d]]
  if let Expr::FunctionCall { name, args } = expr
    && name == "HalfLine"
    && args.len() == 1
    && let Expr::List(points) = &args[0]
    && points.len() == 2
    && let (Expr::List(p1), Expr::List(p2)) = (&points[0], &points[1])
    && p1.len() == p2.len()
  {
    let inf = || id_expr("Infinity");
    let neg_inf = || neg1(id_expr("Infinity"));
    let mut bounds = Vec::with_capacity(p1.len());
    for (a, b) in p1.iter().zip(p2.iter()) {
      let diff = call("Subtract", vec![b.clone(), a.clone()]);
      let diff_eval = crate::evaluator::evaluate_expr_to_expr(&diff)
        .unwrap_or_else(|_| diff.clone());
      let sign = match &diff_eval {
        Expr::Integer(n) => Some(n.cmp(&0)),
        Expr::Real(f) if *f > 0.0 => Some(std::cmp::Ordering::Greater),
        Expr::Real(f) if *f < 0.0 => Some(std::cmp::Ordering::Less),
        Expr::Real(f) if *f == 0.0 => Some(std::cmp::Ordering::Equal),
        _ => None,
      };
      let pair = match sign {
        Some(std::cmp::Ordering::Greater) => {
          Expr::List(vec![a.clone(), inf()].into())
        }
        Some(std::cmp::Ordering::Less) => {
          Expr::List(vec![neg_inf(), a.clone()].into())
        }
        Some(std::cmp::Ordering::Equal) => {
          Expr::List(vec![a.clone(), a.clone()].into())
        }
        None => return unevaluated(),
      };
      bounds.push(pair);
    }
    return Expr::List(bounds.into());
  }
  if let Expr::FunctionCall { name, args } = expr {
    // Line/Triangle/Polygon/Tetrahedron[{p1, ..., pk}] and a set of points
    // Point[{p1, ..., pk}] — min/max over all vertices.
    if (matches!(
      name.as_str(),
      "Line" | "Triangle" | "Polygon" | "Tetrahedron"
    ) || (name == "Point"
      && matches!(&args.first(), Some(Expr::List(pts))
          if !pts.is_empty() && pts.iter().all(|p| matches!(p, Expr::List(_))))))
      && args.len() == 1
      && let Expr::List(points) = &args[0]
    {
      return points_bounds(points).unwrap_or_else(unevaluated);
    }
    // InfiniteLine[{p1, p2}] / InfiniteLine[p, v] / InfinitePlane[{p1, p2,
    // p3}] / InfinitePlane[p, {v1, v2}]: a coordinate along which some
    // direction moves is unbounded; the others are fixed at the point's.
    if let Some((point, dirs)) = flat_region_parts(name, args) {
      let mut bounds = Vec::with_capacity(point.len());
      for (d, c) in point.iter().enumerate() {
        let mut moves = false;
        for v in &dirs {
          match crate::functions::math_ast::try_eval_to_f64(&v[d]) {
            Some(x) if x != 0.0 => moves = true,
            Some(_) => {}
            None => return unevaluated(),
          }
        }
        bounds.push(if moves {
          Expr::List(
            vec![neg1(id_expr("Infinity")), id_expr("Infinity")].into(),
          )
        } else {
          Expr::List(vec![c.clone(), c.clone()].into())
        });
      }
      return Expr::List(bounds.into());
    }
    // Simplex[n]: the standard n-simplex spans [0, 1] in each of its n
    // coordinates. Simplex[{p0, …, pk}]: the box over its vertices.
    if name == "Simplex" && args.len() == 1 {
      if let Expr::Integer(n) = &args[0]
        && *n >= 1
      {
        let pair = Expr::List(vec![Expr::Integer(0), Expr::Integer(1)].into());
        return Expr::List(vec![pair; *n as usize].into());
      }
      if let Expr::List(points) = &args[0] {
        return points_bounds(points).unwrap_or_else(unevaluated);
      }
    }
    // Point[{x, y, ...}] — a degenerate box {{x, x}, {y, y}, ...}.
    if name == "Point"
      && args.len() == 1
      && let Expr::List(coords) = &args[0]
      && coords.iter().all(|c| !matches!(c, Expr::List(_)))
    {
      let bounds: Vec<Expr> = coords
        .iter()
        .map(|c| Expr::List(vec![c.clone(), c.clone()].into()))
        .collect();
      return Expr::List(bounds.into());
    }
    // Disk/Circle (2D) and Ball/Sphere (3D): center ± radius per dimension.
    // The radius may be a scalar or, for Disk, a {rx, ry} semi-axis list.
    if let Some(dim) = match name.as_str() {
      "Disk" | "Circle" => Some(2),
      "Ball" | "Sphere" => Some(3),
      _ => None,
    } {
      let center: Vec<Expr> = match args.first() {
        Some(Expr::List(c)) => c.to_vec(),
        None => vec![Expr::Integer(0); dim],
        _ => return unevaluated(),
      };
      if center.len() != dim {
        return unevaluated();
      }
      let radius_at = |d: usize| -> Expr {
        match args.get(1) {
          Some(Expr::List(rs)) if rs.len() == dim => rs[d].clone(),
          Some(r) if !matches!(r, Expr::List(_)) => r.clone(),
          _ => Expr::Integer(1),
        }
      };
      // Reject a malformed radius spec.
      if let Some(Expr::List(rs)) = args.get(1)
        && rs.len() != dim
      {
        return unevaluated();
      }
      let mut bounds = Vec::with_capacity(dim);
      for (d, c) in center.iter().enumerate() {
        let r = radius_at(d);
        let lo = eval_binop("Subtract", c.clone(), r.clone());
        let hi = eval_binop("Plus", c.clone(), r);
        bounds.push(Expr::List(vec![lo, hi].into()));
      }
      return Expr::List(bounds.into());
    }
    // Torus/FilledTorus — x and y span center ± outer radius r2, z spans
    // center ± tube radius (r2 - r1)/2.
    if matches!(name.as_str(), "Torus" | "FilledTorus")
      && let Some((center, r1, r2)) = torus_parts(args)
    {
      let tube = div2(call("Subtract", vec![r2.clone(), r1]), Expr::Integer(2));
      let extents = [r2.clone(), r2, tube];
      let bounds: Vec<Expr> = center
        .iter()
        .zip(extents.iter())
        .map(|(c, e)| {
          let lo = eval_binop("Subtract", c.clone(), e.clone());
          let hi = eval_binop("Plus", c.clone(), e.clone());
          Expr::List(vec![lo, hi].into())
        })
        .collect();
      return Expr::List(bounds.into());
    }
    // Parallelogram — min/max over the four corners p, p+v1, p+v2, p+v1+v2.
    if name == "Parallelogram"
      && let Some((p, v1, v2)) = parallelogram_parts(args)
    {
      let add = |a: &[Expr], b: &[Expr]| -> Vec<Expr> {
        a.iter()
          .zip(b.iter())
          .map(|(x, y)| eval_binop("Plus", x.clone(), y.clone()))
          .collect()
      };
      let corners: Vec<Expr> = vec![
        Expr::List(p.clone().into()),
        Expr::List(add(&p, &v1).into()),
        Expr::List(add(&p, &v2).into()),
        Expr::List(add(&add(&p, &v1), &v2).into()),
      ];
      return points_bounds(&corners).unwrap_or_else(unevaluated);
    }
    // Rectangle/Cuboid[c1, c2] — per-dimension sorted corners.
    if matches!(name.as_str(), "Rectangle" | "Cuboid") {
      let default_dim = if name == "Cuboid" { 3 } else { 2 };
      let c1: Vec<Expr> = match args.first() {
        Some(Expr::List(c)) => c.to_vec(),
        None => vec![Expr::Integer(0); default_dim],
        _ => return unevaluated(),
      };
      let c2: Vec<Expr> = match args.get(1) {
        Some(Expr::List(c)) => c.to_vec(),
        None => vec![Expr::Integer(1); c1.len()],
        _ => return unevaluated(),
      };
      if c1.len() != c2.len() {
        return unevaluated();
      }
      let bounds: Vec<Expr> = c1
        .into_iter()
        .zip(c2)
        .map(|(a, b)| {
          let lo = eval_binop("Min", a.clone(), b.clone());
          let hi = eval_binop("Max", a, b);
          Expr::List(vec![lo, hi].into())
        })
        .collect();
      return Expr::List(bounds.into());
    }
    // Cylinder/Cone[{{p1}, {p2}}, r] — the perpendicular extent of the base
    // disk in dimension d is r·Sqrt[1 - (axis_d/|axis|)^2]. A cylinder extends
    // that disk at both ends; a cone has the disk at p1 and a point apex p2.
    if matches!(name.as_str(), "Cylinder" | "Cone") {
      let (p1, p2): (Vec<Expr>, Vec<Expr>) = match args.first() {
        Some(Expr::List(pts)) if pts.len() == 2 => match (&pts[0], &pts[1]) {
          (Expr::List(a), Expr::List(b)) if a.len() == b.len() => {
            (a.to_vec(), b.to_vec())
          }
          _ => return unevaluated(),
        },
        None => (
          vec![Expr::Integer(0), Expr::Integer(0), Expr::Integer(-1)],
          vec![Expr::Integer(0), Expr::Integer(0), Expr::Integer(1)],
        ),
        _ => return unevaluated(),
      };
      let dim = p1.len();
      let r = args.get(1).cloned().unwrap_or(Expr::Integer(1));
      // axis = p2 - p1 and its squared length.
      let axis: Vec<Expr> = (0..dim)
        .map(|d| eval_binop("Subtract", p2[d].clone(), p1[d].clone()))
        .collect();
      let sq = |e: &Expr| pow(e.clone(), Expr::Integer(2));
      let sum = crate::evaluator::evaluate_expr_to_expr(&plus(
        axis.iter().map(sq).collect::<Vec<_>>(),
      ))
      .unwrap_or_else(|_| Expr::Integer(0));
      let mut bounds = Vec::with_capacity(dim);
      for d in 0..dim {
        // e_d = r · Sqrt[(|axis|^2 - axis_d^2) / |axis|^2].
        let frac = div2(
          eval_binop("Subtract", sum.clone(), sq(&axis[d])),
          sum.clone(),
        );
        let e = crate::evaluator::evaluate_expr_to_expr(&times2(
          r.clone(),
          call1("Sqrt", frac),
        ))
        .unwrap_or_else(|_| Expr::Integer(0));
        let (lo, hi) = if name == "Cylinder" {
          (
            eval_binop(
              "Subtract",
              eval_binop("Min", p1[d].clone(), p2[d].clone()),
              e.clone(),
            ),
            eval_binop(
              "Plus",
              eval_binop("Max", p1[d].clone(), p2[d].clone()),
              e,
            ),
          )
        } else {
          (
            eval_binop(
              "Min",
              eval_binop("Subtract", p1[d].clone(), e.clone()),
              p2[d].clone(),
            ),
            eval_binop(
              "Max",
              eval_binop("Plus", p1[d].clone(), e),
              p2[d].clone(),
            ),
          )
        };
        bounds.push(Expr::List(vec![lo, hi].into()));
      }
      return Expr::List(bounds.into());
    }
  }
  unevaluated()
}

/// Evaluate `head[a, b]` (e.g. Plus/Subtract/Min/Max), falling back to the
/// unevaluated call on error.
fn eval_binop(head: &str, a: Expr, b: Expr) -> Expr {
  let call2 = call(head, vec![a, b]);
  crate::evaluator::evaluate_expr_to_expr(&call2).unwrap_or(call2)
}

/// Axis-aligned bounding box over a list of coordinate vectors, as
/// `{{min, max}, ...}` per dimension. Returns None for malformed input.
fn points_bounds(points: &[Expr]) -> Option<Expr> {
  let Expr::List(first) = points.first()? else {
    return None;
  };
  let dim = first.len();
  let mut mins: Vec<Expr> = first.to_vec();
  let mut maxs: Vec<Expr> = first.to_vec();
  for p in points.iter().skip(1) {
    let Expr::List(coords) = p else {
      return None;
    };
    if coords.len() != dim {
      return None;
    }
    for (d, c) in coords.iter().enumerate() {
      let cmp_lt = call("Less", vec![c.clone(), mins[d].clone()]);
      if matches!(
        crate::evaluator::evaluate_expr_to_expr(&cmp_lt),
        Ok(Expr::Identifier(ref s)) if s == "True"
      ) {
        mins[d] = c.clone();
      }
      let cmp_gt = call("Greater", vec![c.clone(), maxs[d].clone()]);
      if matches!(
        crate::evaluator::evaluate_expr_to_expr(&cmp_gt),
        Ok(Expr::Identifier(ref s)) if s == "True"
      ) {
        maxs[d] = c.clone();
      }
    }
  }
  let bounds: Vec<Expr> = mins
    .into_iter()
    .zip(maxs)
    .map(|(lo, hi)| Expr::List(vec![lo, hi].into()))
    .collect();
  Some(Expr::List(bounds.into()))
}

/// Elementwise `v - base` as a coordinate-vector `List`.
fn coord_vec_sub(v: &[Expr], base: &[Expr]) -> Expr {
  Expr::List(
    v.iter()
      .zip(base.iter())
      .map(|(a, b)| plus(vec![a.clone(), neg(b.clone())]))
      .collect::<Vec<_>>()
      .into(),
  )
}

/// `Abs[Det[rows]] / divisor`, evaluated.
fn det_measure(
  rows: Vec<Expr>,
  divisor: i128,
) -> Result<Expr, InterpreterError> {
  let det = call1("Det", Expr::List(rows.into()));
  let abs = call1("Abs", det);
  let vol = if divisor == 1 {
    abs
  } else {
    div2(abs, Expr::Integer(divisor))
  };
  crate::evaluator::evaluate_expr_to_expr(&vol)
}

/// A 3-D integer coordinate point `{a, b, c}`.
fn pt3i(a: i128, b: i128, c: i128) -> Expr {
  Expr::List(vec![Expr::Integer(a), Expr::Integer(b), Expr::Integer(c)].into())
}

/// The three coordinates of a 3-D point, or None if `p` is not a length-3 list.
fn as_pt3(p: &Expr) -> Option<Vec<Expr>> {
  match p {
    Expr::List(c) if c.len() == 3 => Some(c.iter().cloned().collect()),
    _ => None,
  }
}

/// The vertex list for a Prism, applying the default triangular prism
/// Prism[] == Prism[{{0,0,0},{1,0,0},{0,1,0},{0,0,1},{1,0,1},{0,1,1}}].
/// Returns None for malformed arguments.
fn prism_pts(args: &[Expr]) -> Option<Vec<Expr>> {
  match args {
    [] => Some(vec![
      pt3i(0, 0, 0),
      pt3i(1, 0, 0),
      pt3i(0, 1, 0),
      pt3i(0, 0, 1),
      pt3i(1, 0, 1),
      pt3i(0, 1, 1),
    ]),
    [Expr::List(pts)] => Some(pts.iter().cloned().collect()),
    _ => None,
  }
}

/// The vertex list for a (square) Pyramid, applying the default
/// Pyramid[] == Pyramid[{{-1,-1,0},{1,-1,0},{1,1,0},{-1,1,0},{0,0,1}}].
/// Returns None for malformed arguments.
fn pyramid_pts(args: &[Expr]) -> Option<Vec<Expr>> {
  match args {
    [] => Some(vec![
      pt3i(-1, -1, 0),
      pt3i(1, -1, 0),
      pt3i(1, 1, 0),
      pt3i(-1, 1, 0),
      pt3i(0, 0, 1),
    ]),
    [Expr::List(pts)] => Some(pts.iter().cloned().collect()),
    _ => None,
  }
}

/// The triangles of the surface of `Prism[{p1, …, p6}]`: the caps (0,1,2) and
/// (3,4,5) and the sides (0,1,4,3), (1,2,5,4) and (2,0,3,5) in halves, all in
/// one sense.
const PRISM_SURFACE: [(usize, usize, usize); 8] = [
  (0, 2, 1),
  (3, 4, 5),
  (0, 1, 4),
  (0, 4, 3),
  (1, 2, 5),
  (1, 5, 4),
  (2, 0, 3),
  (2, 3, 5),
];

/// `Det[{a, b, c} - p]` for each triangle of the surface of a prism with the
/// first vertex `p`, six times the signed volume of a tetrahedron.
fn prism_tetrahedra(
  c: &[Vec<Expr>],
) -> Result<Vec<((usize, usize, usize), Expr)>, InterpreterError> {
  PRISM_SURFACE
    .iter()
    .filter(|(i, j, k)| ![i, j, k].contains(&&0))
    .map(|&(i, j, k)| {
      let rows = [i, j, k].map(|v| coord_vec_sub(&c[v], &c[0]));
      crate::evaluator::evaluate_expr_to_expr(&call1(
        "Det",
        Expr::List(rows.to_vec().into()),
      ))
      .map(|det| ((i, j, k), det))
    })
    .collect()
}

/// A list of numeric quantities.
fn is_numeric_point(p: &Expr) -> bool {
  matches!(p, Expr::List(items)
    if items.iter().all(crate::functions::predicate_ast::is_numeric_q))
}

/// Whether the caps of a prism are translates of each other.
fn is_translational_prism(c: &[Vec<Expr>]) -> bool {
  (1..3).all(|k| {
    (0..3).all(|d| {
      crate::evaluator::evaluate_expr_to_expr(&plus(vec![
        c[k][d].clone(),
        neg(c[0][d].clone()),
        neg(c[k + 3][d].clone()),
        c[3][d].clone(),
      ]))
      .is_ok_and(|e| matches!(e, Expr::Integer(0)))
    })
  })
}

/// The tetrahedra a prism that is no translate of its base is measured by.
const PRISM_TETRAHEDRA: [[usize; 4]; 3] =
  [[2, 1, 0, 5], [1, 0, 5, 4], [0, 5, 4, 3]];

/// The tetrahedra a hexahedron is measured by: four of its corners cut off
/// and the one that is left.
const HEXAHEDRON_TETRAHEDRA: [[usize; 4]; 5] = [
  [1, 0, 2, 5],
  [3, 0, 2, 7],
  [4, 0, 5, 7],
  [6, 2, 5, 7],
  [0, 2, 5, 7],
];

/// The volumes of the tetrahedra with these corners, added up.
fn volume_of_tetrahedra(
  c: &[Vec<Expr>],
  tetrahedra: &[[usize; 4]],
) -> Result<Expr, InterpreterError> {
  let volumes = tetrahedra
    .iter()
    .map(|&[p, i, j, k]| {
      let rows = [i, j, k].map(|v| coord_vec_sub(&c[v], &c[p]));
      call1("Abs", call1("Det", Expr::List(rows.to_vec().into())))
    })
    .collect();
  crate::evaluator::evaluate_expr_to_expr(&div2(
    plus(volumes),
    Expr::Integer(6),
  ))
}

/// Volume of a triangular Prism[{p1, …, p6}]: (1/2)|Det[p2-p1, p3-p1, p4-p1]|
/// when its caps are translates, otherwise that of the tetrahedra it is cut
/// into. Defined only for six 3-D points.
fn prism_volume(pts: &[Expr]) -> Option<Result<Expr, InterpreterError>> {
  if pts.len() != 6 {
    return None;
  }
  let c: Vec<Vec<Expr>> = pts.iter().map(as_pt3).collect::<Option<_>>()?;
  if !is_translational_prism(&c) && pts.iter().all(is_numeric_point) {
    return Some(volume_of_tetrahedra(&c, &PRISM_TETRAHEDRA));
  }
  let rows = vec![
    coord_vec_sub(&c[1], &c[0]),
    coord_vec_sub(&c[2], &c[0]),
    coord_vec_sub(&c[3], &c[0]),
  ];
  Some(det_measure(rows, 2))
}

/// Volume of a square Pyramid[{p1, p2, p3, p4, apex}] with a quadrilateral base
/// (p1..p4) and apex p5, via the fan triangulation of the base:
/// (1/6)|Det[p2-p1, p3-p1, apex-p1] + Det[p3-p1, p4-p1, apex-p1]|.
/// Defined only for five 3-D points (matching wolframscript, which leaves
/// other vertex counts unevaluated).
fn pyramid_volume(pts: &[Expr]) -> Option<Result<Expr, InterpreterError>> {
  if pts.len() != 5 {
    return None;
  }
  let c: Vec<Vec<Expr>> = pts.iter().map(as_pt3).collect::<Option<_>>()?;
  let apex = &c[4];
  let det_term = |i: usize, j: usize| {
    call1(
      "Det",
      Expr::List(
        vec![
          coord_vec_sub(&c[i], &c[0]),
          coord_vec_sub(&c[j], &c[0]),
          coord_vec_sub(apex, &c[0]),
        ]
        .into(),
      ),
    )
  };
  let sum = plus(vec![det_term(1, 2), det_term(2, 3)]);
  let abs = call1("Abs", sum);
  let vol = div2(abs, Expr::Integer(6));
  Some(crate::evaluator::evaluate_expr_to_expr(&vol))
}

/// Centroid of a translational triangular Prism[{p1, …, p6}] — the mean of the
/// six vertices (equivalently the midpoint of the two triangle centroids).
fn prism_centroid(pts: &[Expr]) -> Option<Result<Expr, InterpreterError>> {
  if pts.len() != 6 {
    return None;
  }
  let c: Vec<Vec<Expr>> = pts.iter().map(as_pt3).collect::<Option<_>>()?;
  if !is_translational_prism(&c) && pts.iter().all(is_numeric_point) {
    return Some(prism_tetrahedra(&c).and_then(|parts| {
      let weights = plus(parts.iter().map(|(_, det)| det.clone()).collect());
      let moments = parts
        .into_iter()
        .map(|((i, j, k), det)| {
          times2(
            det,
            plus([0, i, j, k].iter().map(|&v| pts[v].clone()).collect()),
          )
        })
        .collect();
      crate::evaluator::evaluate_expr_to_expr(&div2(
        plus(moments),
        times2(Expr::Integer(4), weights),
      ))
    }));
  }
  let mean = call1("Mean", Expr::List(pts.to_vec().into()));
  Some(crate::evaluator::evaluate_expr_to_expr(&mean))
}

/// Centroid of a square Pyramid[{p1, …, p4, apex}]: it sits one quarter of the
/// way from the (area) centroid of the quadrilateral base toward the apex,
/// i.e. (3 base_centroid + apex)/4. The base centroid is the area-weighted
/// average of the two fan triangles, with weights proportional to their signed
/// areas along the base normal (so it is exact for any planar quadrilateral,
/// convex or not).
fn pyramid_centroid(pts: &[Expr]) -> Option<Result<Expr, InterpreterError>> {
  if pts.len() != 5 {
    return None;
  }
  let c: Vec<Vec<Expr>> = pts.iter().map(as_pt3).collect::<Option<_>>()?;
  let cross = |a: Expr, b: Expr| call("Cross", vec![a, b]);
  let dot = |a: Expr, b: Expr| call("Dot", vec![a, b]);
  let edge = |i: usize| coord_vec_sub(&c[i], &c[0]);
  // Fixed (unnormalized) base normal; common factors cancel in the ratio.
  let normal = cross(edge(1), edge(2));
  // Fan the quadrilateral base (indices 0,1,2,3) from vertex 0.
  let tris = [(1usize, 2usize), (2usize, 3usize)];
  let mut num_terms: Vec<Expr> = Vec::new();
  let mut weight_terms: Vec<Expr> = Vec::new();
  for (i, j) in tris {
    let w = dot(cross(edge(i), edge(j)), normal.clone());
    let centroid = div2(
      plus(vec![
        Expr::List(c[0].clone().into()),
        Expr::List(c[i].clone().into()),
        Expr::List(c[j].clone().into()),
      ]),
      Expr::Integer(3),
    );
    num_terms.push(times(vec![w.clone(), centroid]));
    weight_terms.push(w);
  }
  let base_centroid = div2(plus(num_terms), plus(weight_terms));
  // (3 base_centroid + apex) / 4.
  let apex = Expr::List(c[4].clone().into());
  let centroid = div2(
    plus(vec![times(vec![Expr::Integer(3), base_centroid]), apex]),
    Expr::Integer(4),
  );
  Some(crate::evaluator::evaluate_expr_to_expr(&centroid))
}

/// Twice the area of the triangle (p_i, p_j, p_k) as the symbolic
/// Sqrt[minor12^2 + minor20^2 + minor01^2] (the norm of the edge cross
/// product), where c holds the vertex coordinate vectors.
fn triangle_double_area(c: &[Vec<Expr>], i: usize, j: usize, k: usize) -> Expr {
  let diff = |a: &Expr, b: &Expr| plus(vec![a.clone(), neg(b.clone())]);
  let u: Vec<Expr> = (0..3).map(|d| diff(&c[j][d], &c[i][d])).collect();
  let v: Vec<Expr> = (0..3).map(|d| diff(&c[k][d], &c[i][d])).collect();
  let minor = |a: usize, b: usize| {
    plus(vec![
      times(vec![u[a].clone(), v[b].clone()]),
      times(vec![Expr::Integer(-1), u[b].clone(), v[a].clone()]),
    ])
  };
  let sq = |e: Expr| pow(e, Expr::Integer(2));
  call1(
    "Sqrt",
    plus(vec![sq(minor(1, 2)), sq(minor(2, 0)), sq(minor(0, 1))]),
  )
}

/// Total surface area of a polyhedron whose faces are given as triangles into
/// the coordinate list `c`: Simplify[(Σ 2·area_face) / 2], so the radicals
/// combine over a common denominator like wolframscript's forms
/// (e.g. 16 + 6 Sqrt[2], 4 (1 + Sqrt[17])).
fn triangulated_surface_area(
  c: &[Vec<Expr>],
  triangles: &[(usize, usize, usize)],
) -> Result<Expr, InterpreterError> {
  let terms: Vec<Expr> = triangles
    .iter()
    .map(|&(i, j, k)| triangle_double_area(c, i, j, k))
    .collect();
  let half = div2(plus(terms), Expr::Integer(2));
  crate::evaluator::evaluate_expr_to_expr(&call1("Simplify", half))
}

/// SurfaceArea of a Prism[{p1, …, p6}] — two triangular caps plus three
/// rectangular sides, each triangulated. Defined only for six 3-D points.
fn prism_surface_area(pts: &[Expr]) -> Option<Result<Expr, InterpreterError>> {
  if pts.len() != 6 {
    return None;
  }
  let c: Vec<Vec<Expr>> = pts.iter().map(as_pt3).collect::<Option<_>>()?;
  // (The corners of a side must lie in a plane.)
  if pts.iter().all(is_numeric_point)
    && [(0, 1, 4, 3), (1, 2, 5, 4), (2, 0, 3, 5)]
      .iter()
      .any(|&(p, i, j, k)| {
        let rows = [i, j, k].map(|v| coord_vec_sub(&c[v], &c[p]));
        crate::evaluator::evaluate_expr_to_expr(&call1(
          "Det",
          Expr::List(rows.to_vec().into()),
        ))
        .ok()
        .and_then(|det| crate::functions::math_ast::try_eval_to_f64(&det))
        .is_some_and(|det| det.abs() > 1e-9)
      })
  {
    return None;
  }
  Some(triangulated_surface_area(&c, &PRISM_SURFACE))
}

/// SurfaceArea of a square Pyramid[{p1, …, p4, apex}] — the quadrilateral base
/// plus four side triangles. Defined only for five 3-D points.
fn pyramid_surface_area(
  pts: &[Expr],
) -> Option<Result<Expr, InterpreterError>> {
  if pts.len() != 5 {
    return None;
  }
  let c: Vec<Vec<Expr>> = pts.iter().map(as_pt3).collect::<Option<_>>()?;
  // Base (0,1,2,3) fanned, plus side faces (0,1,4), (1,2,4), (2,3,4), (3,0,4).
  let tris = [
    (0, 1, 2),
    (0, 2, 3),
    (0, 1, 4),
    (1, 2, 4),
    (2, 3, 4),
    (3, 0, 4),
  ];
  Some(triangulated_surface_area(&c, &tris))
}

/// If `pts` are `n` coordinate vectors each of length `n-1` (a full-dimensional
/// simplex in its own space), return the `n-1` edge vectors from the first
/// vertex; otherwise None.
fn simplex_edges(pts: &[Expr]) -> Option<Vec<Expr>> {
  let n = pts.len();
  if n < 2 {
    return None;
  }
  let coords: Vec<Vec<Expr>> = pts
    .iter()
    .map(|p| match p {
      Expr::List(c) if c.len() == n - 1 => {
        Some(c.iter().cloned().collect::<Vec<_>>())
      }
      _ => None,
    })
    .collect::<Option<_>>()?;
  Some(
    coords[1..]
      .iter()
      .map(|v| coord_vec_sub(v, &coords[0]))
      .collect(),
  )
}

/// `n!` as an `i128`; None from 34! on, which leaves its range.
fn factorial_small(n: usize) -> Option<i128> {
  (2..=n).try_fold(1i128, |r, i| r.checked_mul(i as i128))
}

/// Decompose Parallelogram arguments into (base point, v1, v2), applying the
/// default Parallelogram[] == Parallelogram[{0, 0}, {{0, 1}, {1, 0}}].
/// Returns None for malformed argument lists.
fn parallelogram_parts(
  args: &[Expr],
) -> Option<(Vec<Expr>, Vec<Expr>, Vec<Expr>)> {
  match args.len() {
    0 => Some((
      vec![Expr::Integer(0), Expr::Integer(0)],
      vec![Expr::Integer(0), Expr::Integer(1)],
      vec![Expr::Integer(1), Expr::Integer(0)],
    )),
    2 => {
      let Expr::List(p) = &args[0] else {
        return None;
      };
      let Expr::List(vecs) = &args[1] else {
        return None;
      };
      if vecs.len() != 2 {
        return None;
      }
      let (Expr::List(v1), Expr::List(v2)) = (&vecs[0], &vecs[1]) else {
        return None;
      };
      if v1.len() != p.len() || v2.len() != p.len() || p.is_empty() {
        return None;
      }
      Some((p.to_vec(), v1.to_vec(), v2.to_vec()))
    }
    _ => None,
  }
}

/// Decompose Torus/FilledTorus arguments into (center, r1, r2), applying the
/// defaults Torus[] == Torus[{0, 0, 0}, {1/2, 1}]. Returns None for
/// malformed argument lists.
fn torus_parts(args: &[Expr]) -> Option<(Vec<Expr>, Expr, Expr)> {
  let default_center = || vec![Expr::Integer(0); 3];
  let default_radii = || {
    (
      call("Rational", vec![Expr::Integer(1), Expr::Integer(2)]),
      Expr::Integer(1),
    )
  };
  match args.len() {
    0 => {
      let (r1, r2) = default_radii();
      Some((default_center(), r1, r2))
    }
    1 | 2 => {
      let Expr::List(center) = &args[0] else {
        return None;
      };
      if center.len() != 3 {
        return None;
      }
      let (r1, r2) = match args.get(1) {
        None => default_radii(),
        Some(Expr::List(radii)) if radii.len() == 2 => {
          (radii[0].clone(), radii[1].clone())
        }
        Some(_) => return None,
      };
      Some((center.to_vec(), r1, r2))
    }
    _ => None,
  }
}

/// RegionMoment[reg, {i1, …, in}] — the polynomial moment
/// Integrate[x1^i1 ⋯ xn^in, reg], exactly, for Disk/Ball (any center and
/// radius, both possibly symbolic), Rectangle/Cuboid (symbolic corners
/// allowed), and Triangle (default or explicit vertices).
fn compute_region_moment(
  region: &Expr,
  spec: &Expr,
) -> Result<Expr, InterpreterError> {
  let unevaluated =
    || Ok(call("RegionMoment", vec![region.clone(), spec.clone()]));
  let ev = |e: &Expr| crate::evaluator::evaluate_expr_to_expr(e);
  let int = |n: i128| Expr::Integer(n);
  let times = |fs: Vec<Expr>| {
    let fs: Vec<Expr> = fs
      .into_iter()
      .filter(|f| !matches!(f, Expr::Integer(1)))
      .collect();
    match fs.len() {
      0 => Expr::Integer(1),
      1 => fs.into_iter().next().unwrap(),
      _ => times(fs),
    }
  };
  let plus = |ts: Vec<Expr>| match ts.len() {
    0 => Expr::Integer(0),
    1 => ts.into_iter().next().unwrap(),
    _ => plus(ts),
  };
  let pow = |b: &Expr, e: i128| -> Expr {
    match e {
      0 => Expr::Integer(1),
      1 => b.clone(),
      _ => pow(b.clone(), Expr::Integer(e)),
    }
  };
  let ratio = |num: Expr, den: Expr| div2(num, den);
  let is_zero = |e: &Expr| matches!(e, Expr::Integer(0));

  // The supported region kinds with their embedding dimension.
  enum MomentShape {
    Round { center: Vec<Expr>, radius: Expr },
    AxisBox { lo: Vec<Expr>, hi: Vec<Expr> },
    Tri { v: Vec<[Expr; 2]> },
  }
  let Expr::FunctionCall { name, args } = region else {
    return unevaluated();
  };
  let coords = |e: &Expr| -> Option<Vec<Expr>> {
    match e {
      Expr::List(items) if !items.is_empty() => {
        Some(items.iter().cloned().collect())
      }
      _ => None,
    }
  };
  let shape = match name.as_str() {
    "Disk" | "Ball" => {
      let default_dim = if name == "Ball" { 3 } else { 2 };
      let center = match args.first() {
        None => vec![Expr::Integer(0); default_dim],
        Some(c) => match coords(c) {
          Some(c) => c,
          None => return unevaluated(),
        },
      };
      let radius = match args.get(1) {
        None => Expr::Integer(1),
        Some(Expr::List(_)) => return unevaluated(),
        Some(r) => r.clone(),
      };
      if args.len() > 2 {
        return unevaluated();
      }
      MomentShape::Round { center, radius }
    }
    "Rectangle" | "Cuboid" => {
      let default_dim = if name == "Cuboid" { 3 } else { 2 };
      let (lo, hi) = match (args.first(), args.get(1)) {
        (None, _) => (
          vec![Expr::Integer(0); default_dim],
          vec![Expr::Integer(1); default_dim],
        ),
        (Some(c1), None) => {
          let Some(lo) = coords(c1) else {
            return unevaluated();
          };
          let hi: Result<Vec<Expr>, InterpreterError> = lo
            .iter()
            .map(|x| ev(&plus(vec![x.clone(), Expr::Integer(1)])))
            .collect();
          (lo, hi?)
        }
        (Some(c1), Some(c2)) => match (coords(c1), coords(c2)) {
          (Some(lo), Some(hi)) if lo.len() == hi.len() => (lo, hi),
          _ => return unevaluated(),
        },
      };
      if args.len() > 2 {
        return unevaluated();
      }
      MomentShape::AxisBox { lo, hi }
    }
    "Triangle" => {
      let verts: Vec<[Expr; 2]> = if args.is_empty() {
        vec![
          [Expr::Integer(0), Expr::Integer(0)],
          [Expr::Integer(1), Expr::Integer(0)],
          [Expr::Integer(0), Expr::Integer(1)],
        ]
      } else if args.len() == 1
        && let Expr::List(pts) = &args[0]
        && pts.len() == 3
        && pts
          .iter()
          .all(|p| matches!(p, Expr::List(c) if c.len() == 2))
      {
        pts
          .iter()
          .map(|p| {
            let Expr::List(c) = p else { unreachable!() };
            [c[0].clone(), c[1].clone()]
          })
          .collect()
      } else {
        return unevaluated();
      };
      MomentShape::Tri { v: verts }
    }
    _ => return unevaluated(),
  };
  let dim = match &shape {
    MomentShape::Round { center, .. } => center.len(),
    MomentShape::AxisBox { lo, .. } => lo.len(),
    MomentShape::Tri { .. } => 2,
  };

  // The moment spec: a list of non-negative integers of length dim.
  let powers: Option<Vec<i128>> = match spec {
    Expr::List(items) if items.len() == dim => items
      .iter()
      .map(|e| match e {
        Expr::Integer(n) if *n >= 0 => Some(*n),
        _ => None,
      })
      .collect(),
    _ => None,
  };
  let Some(powers) = powers else {
    crate::emit_message(
      "RegionMoment::mexp: Invalid moment index specification at position 2 in 2. A list of non-negative integers matching the embedding dimension is expected.",
    );
    return unevaluated();
  };
  // Saturating: the sum of indices such as {2^126, 2^126} overflowed.
  if powers.iter().fold(0i128, |acc, &p| acc.saturating_add(p)) > 24 {
    return unevaluated();
  }

  match shape {
    // Π (hi^(p+1) - lo^(p+1))/(p+1), per axis.
    MomentShape::AxisBox { lo, hi } => {
      let factors: Vec<Expr> = powers
        .iter()
        .zip(lo.iter().zip(hi.iter()))
        .map(|(&p, (l, h))| {
          ratio(
            plus(vec![pow(h, p + 1), times(vec![int(-1), pow(l, p + 1)])]),
            int(p + 1),
          )
        })
        .collect();
      ev(&times(factors))
    }
    // Binomial expansion about the center; the centered unit-ball moment
    // with all-even exponents k is Π Gamma[(k_i+1)/2] / Gamma[Σ(k_i+1)/2
    // + 1], scaled by r^(Σk + n).
    MomentShape::Round { center, radius } => {
      let n = center.len();
      let mut terms: Vec<Expr> = Vec::new();
      let mut k = vec![0i128; n];
      'outer: loop {
        // Skip terms with an odd centered exponent (they integrate to 0)
        // and terms multiplied by a literal-zero center power.
        let all_even = k.iter().all(|ki| ki % 2 == 0);
        let zero_factor = k
          .iter()
          .zip(powers.iter().zip(center.iter()))
          .any(|(ki, (pi, ci))| ki < pi && is_zero(ci));
        if all_even && !zero_factor {
          let mut factors: Vec<Expr> = Vec::new();
          let mut gamma_num: Vec<Expr> = Vec::new();
          let mut half_sum_num: i128 = 0;
          fn binom_i128(n: i128, k: i128) -> i128 {
            let k = k.min(n - k);
            let mut acc: i128 = 1;
            for t in 0..k {
              acc = acc * (n - t) / (t + 1);
            }
            acc
          }
          for i in 0..n {
            let (pi, ki, ci) = (powers[i], k[i], &center[i]);
            let binom = binom_i128(pi, ki);
            if binom != 1 {
              factors.push(int(binom));
            }
            factors.push(pow(ci, pi - ki));
            gamma_num.push(call1("Gamma", ratio(int(ki + 1), int(2))));
            half_sum_num += ki + 1;
          }
          let k_sum: i128 = k.iter().sum();
          factors.push(pow(&radius, k_sum + n as i128));
          let gamma_den = call1(
            "Gamma",
            plus(vec![ratio(int(half_sum_num), int(2)), int(1)]),
          );
          factors.push(ratio(times(gamma_num), gamma_den));
          terms.push(times(factors));
        }
        // Odometer over 0..=powers.
        for i in 0..n {
          if k[i] < powers[i] {
            k[i] += 1;
            continue 'outer;
          }
          k[i] = 0;
        }
        break;
      }
      ev(&plus(terms))
    }
    // Affine map to the unit simplex: x = v0 + u d1 + v d2 with
    // Integrate[u^a v^b] = a! b!/(a + b + 2)!, times |det|.
    MomentShape::Tri { v } => {
      let (det, sum) = triangle_moment_parts(&v, powers[0], powers[1])?;
      let abs_det = ev(&call1("Abs", det))?;
      ev(&times(vec![abs_det, sum]))
    }
  }
}

/// The moment of the triangle (v0, v1, v2) split as (det, sum): the true
/// moment is Abs[det]·sum and the orientation-SIGNED moment (used for
/// polygon fan decomposition) is det·sum. Uses the affine map to the unit
/// simplex with Integrate[u^a v^b] = a! b!/(a + b + 2)! and exact
/// multinomial expansion.
fn triangle_moment_parts(
  v: &[[Expr; 2]],
  i_pow: i128,
  j_pow: i128,
) -> Result<(Expr, Expr), InterpreterError> {
  let ev = |e: &Expr| crate::evaluator::evaluate_expr_to_expr(e);
  let int = Expr::Integer;
  let times = |fs: Vec<Expr>| {
    let fs: Vec<Expr> = fs
      .into_iter()
      .filter(|f| !matches!(f, Expr::Integer(1)))
      .collect();
    match fs.len() {
      0 => Expr::Integer(1),
      1 => fs.into_iter().next().unwrap(),
      _ => times(fs),
    }
  };
  let plus = |ts: Vec<Expr>| match ts.len() {
    0 => Expr::Integer(0),
    1 => ts.into_iter().next().unwrap(),
    _ => plus(ts),
  };
  let pow = |b: &Expr, e: i128| -> Expr {
    match e {
      0 => Expr::Integer(1),
      1 => b.clone(),
      _ => pow(b.clone(), Expr::Integer(e)),
    }
  };
  let ratio = |num: Expr, den: Expr| div2(num, den);
  let is_zero = |e: &Expr| matches!(e, Expr::Integer(0));
  let sub = |a: &Expr, b: &Expr| -> Result<Expr, InterpreterError> {
    ev(&plus(vec![a.clone(), neg(b.clone())]))
  };
  let d1 = [sub(&v[1][0], &v[0][0])?, sub(&v[1][1], &v[0][1])?];
  let d2 = [sub(&v[2][0], &v[0][0])?, sub(&v[2][1], &v[0][1])?];
  let det = ev(&plus(vec![
    times(vec![d1[0].clone(), d2[1].clone()]),
    times(vec![int(-1), d1[1].clone(), d2[0].clone()]),
  ]))?;
  // Exact factorials (the callers keep i + j small).
  let factorials: Vec<num_bigint::BigInt> = {
    let top = (i_pow + j_pow + 2).max(0) as usize;
    let mut f = vec![num_bigint::BigInt::from(1); top + 1];
    for k in 1..=top {
      f[k] = &f[k - 1] * k;
    }
    f
  };
  let factorial = |m: i128| &factorials[m as usize];
  let multinom = |m: i128, a: i128, b: i128| -> num_bigint::BigInt {
    factorial(m) / (factorial(a) * factorial(b) * factorial(m - a - b))
  };
  let mut terms: Vec<Expr> = Vec::new();
  for k2 in 0..=i_pow {
    for k3 in 0..=(i_pow - k2) {
      let k1 = i_pow - k2 - k3;
      if k1 > 0 && is_zero(&v[0][0]) {
        continue;
      }
      for l2 in 0..=j_pow {
        for l3 in 0..=(j_pow - l2) {
          let l1 = j_pow - l2 - l3;
          if l1 > 0 && is_zero(&v[0][1]) {
            continue;
          }
          let a = k2 + l2;
          let b = k3 + l3;
          // multinom_i * multinom_j * a! b!/(a+b+2)! as one exact
          // rational.
          let num = multinom(i_pow, k2, k3)
            * multinom(j_pow, l2, l3)
            * factorial(a)
            * factorial(b);
          let den = factorial(a + b + 2);
          let g = crate::functions::math_ast::gcd_bigint(&num, den);
          let big = crate::functions::math_ast::bigint_to_expr;
          terms.push(times(vec![
            ratio(big(num / &g), big(den / &g)),
            pow(&v[0][0], k1),
            pow(&d1[0], k2),
            pow(&d2[0], k3),
            pow(&v[0][1], l1),
            pow(&d1[1], l2),
            pow(&d2[1], l3),
          ]));
        }
      }
    }
  }
  Ok((det, plus(terms)))
}

/// The exact raw moment of a simple polygon about the origin, via the
/// orientation-signed fan decomposition from the first vertex. Requires
/// numerically evaluable vertices (the overall orientation sign must be
/// decidable); returns None otherwise. Used by MomentOfInertia — NOT by
/// RegionMoment, where wolframscript returns machine-precision quadrature
/// values instead of exact ones.
fn polygon_raw_moment(
  verts: &[[Expr; 2]],
  i_pow: i128,
  j_pow: i128,
) -> Result<Option<Expr>, InterpreterError> {
  let ev = |e: &Expr| crate::evaluator::evaluate_expr_to_expr(e);
  let mut signed_terms: Vec<Expr> = Vec::new();
  let mut signed_area_2 = 0.0f64;
  for t in 1..verts.len() - 1 {
    let tri = [verts[0].clone(), verts[t].clone(), verts[t + 1].clone()];
    let (det, sum) = triangle_moment_parts(&tri, i_pow, j_pow)?;
    let Some(det_f) = crate::functions::math_ast::try_eval_to_f64(&det) else {
      return Ok(None);
    };
    signed_area_2 += det_f;
    signed_terms.push(times(vec![det, sum]));
  }
  if signed_area_2 == 0.0 {
    return Ok(None);
  }
  let mut factors: Vec<Expr> = Vec::new();
  if signed_area_2 < 0.0 {
    factors.push(Expr::Integer(-1));
  }
  factors.push(plus(signed_terms));
  Ok(Some(ev(&times(factors))?))
}

/// The embedding dimension of a region supported by MomentOfInertia, and
/// the same region translated by -pt (so moments about pt become raw
/// moments about the origin of the translated region).
fn moment_region_dim(region: &Expr) -> Option<usize> {
  let Expr::FunctionCall { name, args } = region else {
    return None;
  };
  match name.as_str() {
    "Disk" | "Rectangle" | "Triangle" => Some(2),
    "Polygon"
      if args.len() == 1
        && matches!(&args[0], Expr::List(pts) if pts.len() >= 3
          && pts.iter().all(
            |p| matches!(p, Expr::List(c) if c.len() == 2))) =>
    {
      Some(2)
    }
    "Ball" | "Cuboid" => Some(3),
    _ => None,
  }
  .map(|default| match name.as_str() {
    "Disk" | "Ball" => match args.first() {
      Some(Expr::List(c)) => c.len(),
      _ => default,
    },
    "Rectangle" | "Cuboid" => match args.first() {
      Some(Expr::List(c)) => c.len(),
      _ => default,
    },
    _ => default,
  })
}

fn translate_region(region: &Expr, pt: &[Expr]) -> Option<Expr> {
  let shift = |coord: &Expr, delta: &Expr| -> Option<Expr> {
    crate::evaluator::evaluate_expr_to_expr(&plus(vec![
      coord.clone(),
      neg(delta.clone()),
    ]))
    .ok()
  };
  let shift_point = |p: &[Expr]| -> Option<Expr> {
    let coords: Option<Vec<Expr>> =
      p.iter().zip(pt.iter()).map(|(c, d)| shift(c, d)).collect();
    Some(Expr::List(coords?.into()))
  };
  let Expr::FunctionCall { name, args } = region else {
    return None;
  };
  let n = pt.len();
  match name.as_str() {
    "Disk" | "Ball" => {
      let center = match args.first() {
        None => vec![Expr::Integer(0); n],
        Some(Expr::List(c)) if c.len() == n => c.iter().cloned().collect(),
        _ => return None,
      };
      let radius = match args.get(1) {
        None => Expr::Integer(1),
        Some(Expr::List(_)) => return None,
        Some(r) => r.clone(),
      };
      if args.len() > 2 {
        return None;
      }
      Some(Expr::FunctionCall {
        name: name.clone(),
        args: vec![shift_point(&center)?, radius].into(),
      })
    }
    "Rectangle" | "Cuboid" => {
      let (lo, hi): (Vec<Expr>, Vec<Expr>) = match (args.first(), args.get(1)) {
        (None, _) if args.is_empty() => {
          (vec![Expr::Integer(0); n], vec![Expr::Integer(1); n])
        }
        (Some(Expr::List(p)), None) if p.len() == n => {
          let lo: Vec<Expr> = p.iter().cloned().collect();
          let hi: Option<Vec<Expr>> = lo
            .iter()
            .map(|x| {
              crate::evaluator::evaluate_expr_to_expr(&plus(vec![
                x.clone(),
                Expr::Integer(1),
              ]))
              .ok()
            })
            .collect();
          (lo, hi?)
        }
        (Some(Expr::List(p1)), Some(Expr::List(p2)))
          if p1.len() == n && p2.len() == n =>
        {
          (p1.iter().cloned().collect(), p2.iter().cloned().collect())
        }
        _ => return None,
      };
      Some(Expr::FunctionCall {
        name: name.clone(),
        args: vec![shift_point(&lo)?, shift_point(&hi)?].into(),
      })
    }
    "Triangle" | "Polygon" => {
      let verts: Vec<Vec<Expr>> = if name == "Triangle" && args.is_empty() {
        vec![
          vec![Expr::Integer(0), Expr::Integer(0)],
          vec![Expr::Integer(1), Expr::Integer(0)],
          vec![Expr::Integer(0), Expr::Integer(1)],
        ]
      } else if args.len() == 1
        && let Expr::List(pts) = &args[0]
        && (if name == "Triangle" {
          pts.len() == 3
        } else {
          pts.len() >= 3
        })
        && pts
          .iter()
          .all(|p| matches!(p, Expr::List(c) if c.len() == n))
      {
        pts
          .iter()
          .map(|p| {
            let Expr::List(c) = p else { unreachable!() };
            c.iter().cloned().collect()
          })
          .collect()
      } else {
        return None;
      };
      let shifted: Option<Vec<Expr>> =
        verts.iter().map(|v| shift_point(v)).collect();
      Some(Expr::FunctionCall {
        name: name.clone(),
        args: vec![Expr::List(shifted?.into())].into(),
      })
    }
    _ => None,
  }
}

/// MomentOfInertia[reg] (about the centroid), MomentOfInertia[reg, pt],
/// and MomentOfInertia[reg, pt, v]: the inertia matrix
/// I_ab = Integrate[delta_ab |x - pt|^2 - (x - pt)_a (x - pt)_b, reg],
/// or the scalar v.I.v / v.v about the axis through pt in direction v.
fn compute_moment_of_inertia(
  region: &Expr,
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  let unevaluated = || Ok(unevaluated("MomentOfInertia", args));
  let Some(dim) = moment_region_dim(region) else {
    // A number, a list or a function of numbers is no region.
    let region_like = match region {
      Expr::FunctionCall { name, .. } => {
        crate::evaluator::is_known_wolfram_function(name)
          && !crate::evaluator::attributes::get_builtin_attributes(name)
            .contains(crate::evaluator::attributes::Attributes::NumericFunction)
      }
      Expr::Identifier(_) => true,
      _ => false,
    };
    if !region_like {
      crate::emit_message(&crate::syntax::format_message_with_expr(
        "MomentOfInertia::reg: ",
        region,
        " is not a correctly specified region.",
      ));
    }
    return unevaluated();
  };
  let vector = |e: &Expr| match e {
    Expr::List(p) if p.len() == dim => Some(p.to_vec()),
    _ => None,
  };
  if let Some(bad) = args[1..].iter().find(|v| vector(v).is_none()) {
    crate::emit_message(&crate::syntax::format_message_slots(
      &format!(
        "MomentOfInertia::realnl: {{}} should be a real-valued point or list \
         of points in dimension {dim}."
      ),
      &[bad],
    ));
    return unevaluated();
  }
  let pt: Vec<Expr> = if let Some(point) = args.get(1).and_then(vector) {
    point
  } else {
    match compute_region_centroid(region)? {
      Expr::List(ref c) if c.len() == dim => c.iter().cloned().collect(),
      _ => return unevaluated(),
    }
  };
  let Some(translated) = translate_region(region, &pt) else {
    return unevaluated();
  };
  // Raw moment of the translated region; None when it could not be
  // evaluated. Polygons use the exact signed fan decomposition (which
  // RegionMoment deliberately does NOT expose — wolframscript's
  // RegionMoment returns machine-precision quadrature values for
  // polygons, but its MomentOfInertia is exact).
  let polygon_verts: Option<Vec<[Expr; 2]>> = match &translated {
    Expr::FunctionCall { name, args }
      if name == "Polygon" && args.len() == 1 =>
    {
      match &args[0] {
        Expr::List(pts) => Some(
          pts
            .iter()
            .map(|p| {
              let Expr::List(c) = p else { unreachable!() };
              [c[0].clone(), c[1].clone()]
            })
            .collect(),
        ),
        _ => None,
      }
    }
    _ => None,
  };
  let raw = |spec: Vec<i128>| -> Result<Option<Expr>, InterpreterError> {
    if let Some(verts) = &polygon_verts {
      return polygon_raw_moment(verts, spec[0], spec[1]);
    }
    let spec_expr = Expr::List(
      spec
        .into_iter()
        .map(Expr::Integer)
        .collect::<Vec<_>>()
        .into(),
    );
    let m = compute_region_moment(&translated, &spec_expr)?;
    if matches!(&m, Expr::FunctionCall { name, .. } if name == "RegionMoment") {
      Ok(None)
    } else {
      Ok(Some(m))
    }
  };
  // Second moments per axis and product moments.
  let mut m2: Vec<Expr> = Vec::with_capacity(dim);
  for k in 0..dim {
    let mut spec = vec![0i128; dim];
    spec[k] = 2;
    match raw(spec)? {
      Some(m) => m2.push(m),
      None => return unevaluated(),
    }
  }
  let mut entries: Vec<Vec<Expr>> = vec![vec![Expr::Integer(0); dim]; dim];
  for a in 0..dim {
    for b in 0..dim {
      let entry = if a == b {
        let others: Vec<Expr> = (0..dim)
          .filter(|k| *k != a)
          .map(|k| m2[k].clone())
          .collect();
        plus(others)
      } else {
        let mut spec = vec![0i128; dim];
        spec[a] = 1;
        spec[b] = 1;
        match raw(spec)? {
          Some(m) => neg(m),
          None => return unevaluated(),
        }
      };
      entries[a][b] = crate::evaluator::evaluate_expr_to_expr(&entry)?;
    }
  }
  if args.len() < 3 {
    return Ok(Expr::List(
      entries
        .into_iter()
        .map(|row| Expr::List(row.into()))
        .collect::<Vec<_>>()
        .into(),
    ));
  }
  // Axis form: v.I.v / v.v.
  let Expr::List(v) = &args[2] else {
    return unevaluated();
  };
  if v.len() != dim {
    return unevaluated();
  }
  let mut num_terms: Vec<Expr> = Vec::new();
  for a in 0..dim {
    for b in 0..dim {
      num_terms.push(times(vec![
        v[a].clone(),
        v[b].clone(),
        entries[a][b].clone(),
      ]));
    }
  }
  let den_terms: Vec<Expr> =
    v.iter().map(|c| pow(c.clone(), Expr::Integer(2))).collect();
  crate::evaluator::evaluate_expr_to_expr(&div2(
    plus(num_terms),
    plus(den_terms),
  ))
}

/// Parses HalfSpace[n, c] / HalfSpace[n, p] into (normal, bound) with the
/// point form converted to the scalar bound c = n.p, so membership is
/// n.x <= c in both cases.
fn half_space_parts(args: &[Expr]) -> Option<(Vec<Expr>, Expr)> {
  match args {
    [Expr::List(n), second] if !n.is_empty() => {
      let normal: Vec<Expr> = n.iter().cloned().collect();
      let bound = match second {
        Expr::List(p) if p.len() == normal.len() => {
          half_space_dot(&normal, &p.iter().cloned().collect::<Vec<_>>())
            .ok()?
        }
        Expr::List(_) => return None,
        c => c.clone(),
      };
      Some((normal, bound))
    }
    _ => None,
  }
}

/// The exact dot product n.x of a half-space normal with a point.
fn half_space_dot(
  normal: &[Expr],
  point: &[Expr],
) -> Result<Expr, InterpreterError> {
  let terms: Vec<Expr> = normal
    .iter()
    .zip(point.iter())
    .map(|(a, b)| times(vec![a.clone(), b.clone()]))
    .collect();
  crate::evaluator::evaluate_expr_to_expr(&plus(terms))
}

/// Parses DiskSegment[{x, y}, r | {rx, ry}, {θ1, θ2}] into
/// (center, rx, ry, θ1, θ2, Δθ as f64). rx == ry for the circular case.
/// Angles must be concrete; None otherwise.
fn disk_segment_parts(
  args: &[Expr],
) -> Option<(Vec<Expr>, Expr, Expr, Expr, Expr, f64)> {
  match args {
    [Expr::List(c), r, Expr::List(th)] if c.len() == 2 && th.len() == 2 => {
      let (rx, ry) = match r {
        Expr::List(rr) if rr.len() == 2 => (rr[0].clone(), rr[1].clone()),
        Expr::List(_) => return None,
        _ => (r.clone(), r.clone()),
      };
      let t1 = crate::functions::math_ast::try_eval_to_f64(&th[0])?;
      let t2 = crate::functions::math_ast::try_eval_to_f64(&th[1])?;
      Some((
        c.iter().cloned().collect(),
        rx,
        ry,
        th[0].clone(),
        th[1].clone(),
        t2 - t1,
      ))
    }
    _ => None,
  }
}

/// The exact angular width θ2 - θ1 of a disk segment.
fn disk_segment_dtheta(
  th1: &Expr,
  th2: &Expr,
) -> Result<Expr, InterpreterError> {
  crate::evaluator::evaluate_expr_to_expr(&plus(vec![
    th2.clone(),
    neg(th1.clone()),
  ]))
}

/// Parses a normalized SphericalShell[{x, y, z}, {r1, r2}] into its radii
/// (sorted ascending when both are concrete, since wolframscript treats
/// the pair as unordered numerically).
fn spherical_shell_radii(args: &[Expr]) -> Option<(Expr, Expr)> {
  match args {
    [Expr::List(c), Expr::List(rr)] if c.len() == 3 && rr.len() == 2 => {
      let (r1, r2) = (rr[0].clone(), rr[1].clone());
      if let (Some(a), Some(b)) = (
        crate::functions::math_ast::expr_to_num(&r1),
        crate::functions::math_ast::expr_to_num(&r2),
      ) && a > b
      {
        return Some((r2, r1));
      }
      Some((r1, r2))
    }
    _ => None,
  }
}

/// Parses a normalized CapsuleShape[{p1, p2}, r] with 3-D endpoints into
/// (squared axis length, radius).
/// The two 2-D endpoints and the radius of StadiumShape[{{...},{...}}, r].
fn stadium_parts(args: &[Expr]) -> Option<(Vec<Expr>, Vec<Expr>, Expr)> {
  match args {
    [Expr::List(points), r] if points.len() == 2 => {
      let (Expr::List(p1), Expr::List(p2)) = (&points[0], &points[1]) else {
        return None;
      };
      if p1.len() != 2 || p2.len() != 2 {
        return None;
      }
      Some((p1.to_vec(), p2.to_vec(), r.clone()))
    }
    _ => None,
  }
}

/// Segment length Sqrt[(x1-x2)^2 + (y1-y2)^2] as an expression.
fn stadium_length(p1: &[Expr], p2: &[Expr]) -> Expr {
  let squares: Vec<Expr> = p1
    .iter()
    .zip(p2.iter())
    .map(|(a, b)| pow(plus(vec![a.clone(), neg(b.clone())]), Expr::Integer(2)))
    .collect();
  call1("Sqrt", plus(squares))
}

/// Stadium area 2 L r + Pi r^2. `hoist` factors the numeric content out
/// like wolframscript's Area (16 + 4 Pi shows as 4 (4 + Pi)); Area uses
/// it, RegionMeasure keeps the plain sum.
fn stadium_area(
  p1: &[Expr],
  p2: &[Expr],
  r: &Expr,
  hoist: bool,
) -> Result<Expr, InterpreterError> {
  let ev = crate::evaluator::evaluate_expr_to_expr;
  let length = stadium_length(p1, p2);
  let rect = ev(&times(vec![Expr::Integer(2), length, r.clone()]))?;
  let cap_coeff = ev(&pow(r.clone(), Expr::Integer(2)))?;
  // wolframscript factors out the whole Pi coefficient — but only when
  // it divides the rectangle term (16 + 4 Pi → 4 (4 + Pi); 6 + 9 Pi
  // stays as is).
  if hoist
    && let (Expr::Integer(a), Expr::Integer(b)) = (&rect, &cap_coeff)
    && *a > 0
    && *b > 1
    && *a % *b == 0
  {
    return Ok(times(vec![
      Expr::Integer(*b),
      plus(vec![Expr::Integer(*a / *b), const_expr("Pi")]),
    ]));
  }
  ev(&plus(vec![rect, times(vec![const_expr("Pi"), cap_coeff])]))
}

fn capsule_height_sq_radius(args: &[Expr]) -> Option<(Expr, Expr)> {
  match args {
    [Expr::List(points), r] if points.len() == 2 => {
      let (Expr::List(p1), Expr::List(p2)) = (&points[0], &points[1]) else {
        return None;
      };
      if p1.len() != 3 || p2.len() != 3 {
        return None;
      }
      let squares: Vec<Expr> = p1
        .iter()
        .zip(p2.iter())
        .map(|(a, b)| {
          pow(plus(vec![a.clone(), neg(b.clone())]), Expr::Integer(2))
        })
        .collect();
      Some((plus(squares), r.clone()))
    }
    _ => None,
  }
}

/// The volume of a SphericalShell with the given radii, in wolframscript's
/// displayed form (4*Pi*(-r1^p + r2^p))/den — p = 3, den = 3 for Volume;
/// the p = 2, den = 1 variant is wolframscript's (quirky) RegionMeasure.
fn spherical_shell_measure(
  r1: &Expr,
  r2: &Expr,
  p: i128,
  den: i128,
) -> Result<Expr, InterpreterError> {
  let pow = |b: &Expr, e: i128| pow(b.clone(), Expr::Integer(e));
  let diff = plus(vec![neg(pow(r1, p)), pow(r2, p)]);
  let product = times(vec![Expr::Integer(4), const_expr("Pi"), diff]);
  let measure = if den == 1 {
    product
  } else {
    div2(product, Expr::Integer(den))
  };
  crate::evaluator::evaluate_expr_to_expr(&measure)
}

/// The volume of a CapsuleShape: Pi r^2 h + (4 Pi r^3)/3.
fn capsule_volume(
  height_sq: &Expr,
  radius: &Expr,
) -> Result<Expr, InterpreterError> {
  let pow = |b: &Expr, e: i128| pow(b.clone(), Expr::Integer(e));
  let height = call1("Sqrt", height_sq.clone());
  let cylinder = times(vec![const_expr("Pi"), pow(radius, 2), height]);
  let sphere = div2(
    times(vec![Expr::Integer(4), const_expr("Pi"), pow(radius, 3)]),
    Expr::Integer(3),
  );
  crate::evaluator::evaluate_expr_to_expr(&plus(vec![cylinder, sphere]))
}

/// The (center, edge length) of a Platonic-solid primitive — a rotation
/// leaves its metrics unchanged. See `platonic_placement` for the forms.
fn platonic_center_edge(args: &[Expr]) -> Option<(Vec<Expr>, Expr)> {
  let placement =
    crate::functions::geometric_test_ast::platonic_placement(args)?;
  let center = placement.center.unwrap_or_else(|| {
    vec![Expr::Integer(0), Expr::Integer(0), Expr::Integer(0)]
  });
  Some((center, placement.edge))
}

/// A unit-edge Platonic metric (volume or surface area, given as WL source)
/// scaled by edge^power.
fn platonic_scaled_metric(
  unit_src: &str,
  edge: &Expr,
  power: i128,
) -> Result<Expr, InterpreterError> {
  let unit = crate::functions::string_ast::parse_program_to_expr(unit_src)?;
  let scaled = if matches!(edge, Expr::Integer(1)) {
    unit
  } else {
    times(vec![unit, pow(edge.clone(), Expr::Integer(power))])
  };
  crate::evaluator::evaluate_expr_to_expr(&scaled)
}

/// SurfaceArea[reg] — the total boundary area of a 3-D solid. Regions of
/// intrinsic dimension < 3 are Undefined (wolframscript-verified for
/// Sphere, Disk, Triangle, and 2-D Cuboid/Ball).
/// Whether the points of a `Tetrahedron`, `Prism` or `Pyramid` span no solid:
/// the call is then no region at all.
fn is_flat_solid(expr: &Expr) -> bool {
  let Expr::FunctionCall { name, args } = expr else {
    return false;
  };
  let [Expr::List(points)] = &args[..] else {
    return false;
  };
  let Some(p) = points
    .iter()
    .map(|p| match p {
      Expr::List(c) if c.len() == 3 => c
        .iter()
        .map(crate::functions::math_ast::try_eval_to_f64)
        .collect::<Option<Vec<f64>>>(),
      _ => None,
    })
    .collect::<Option<Vec<_>>>()
  else {
    return false;
  };
  let flat = |ends: [usize; 3]| {
    let [a, b, c] = ends.map(|i| [0, 1, 2].map(|axis| p[i][axis] - p[0][axis]));
    let volume = a[0] * (b[1] * c[2] - b[2] * c[1])
      - a[1] * (b[0] * c[2] - b[2] * c[0])
      + a[2] * (b[0] * c[1] - b[1] * c[0]);
    let size: f64 = [a, b, c]
      .iter()
      .map(|v| v.iter().map(|x| x * x).sum::<f64>().sqrt())
      .product();
    volume.abs() <= 1e-12 * size
  };
  match (name.as_str(), p.len()) {
    ("Tetrahedron", 4) | ("Prism", 6) => flat([1, 2, 3]),
    ("Pyramid", 5) => (1..5).any(|i| p[..i].contains(&p[i])),
    _ => false,
  }
}

fn compute_surface_area(expr: &Expr) -> Result<Expr, InterpreterError> {
  let unevaluated = || Ok(call1("SurfaceArea", expr.clone()));
  let undefined = || Ok(id_expr("Undefined"));
  if is_flat_solid(expr) {
    return unevaluated();
  }
  let Expr::FunctionCall { name, args } = expr else {
    return unevaluated();
  };
  match name.as_str() {
    "Cube" | "Hexahedron" | "Octahedron" | "Dodecahedron" | "Icosahedron"
    | "Tetrahedron" => {
      if let Some((_, edge)) = platonic_center_edge(args)
        && !crate::functions::predicate_ast::is_complex_number(&edge)
        && let Some(unit) =
          crate::functions::polyhedron_data::unit_surface_area_src(name)
      {
        return platonic_scaled_metric(unit, &edge, 2);
      }
      // Tetrahedron[{p1, p2, p3, p4}] — the sum of the four triangular
      // face areas, assembled as (Σ 2·area_i)/2 so the radicals combine
      // over the common denominator like wolframscript's
      // (5*Sqrt[2] + Sqrt[21] + Sqrt[41] + Sqrt[46])/2.
      if name == "Tetrahedron"
        && args.len() == 1
        && let Expr::List(pts) = &args[0]
        && pts.len() == 4
        && pts
          .iter()
          .all(|p| matches!(p, Expr::List(c) if c.len() == 3))
      {
        let faces = [[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]];
        // 2·area of a face = Sqrt[m1^2 + m2^2 + m3^2] (cross-product norm).
        let terms: Vec<Expr> = faces
          .iter()
          .map(|f| {
            let (Expr::List(p1), Expr::List(p2), Expr::List(p3)) =
              (&pts[f[0]], &pts[f[1]], &pts[f[2]])
            else {
              unreachable!("verified 3-coordinate lists above");
            };
            let diff =
              |a: &Expr, b: &Expr| plus(vec![a.clone(), neg(b.clone())]);
            let u: Vec<Expr> = (0..3).map(|d| diff(&p2[d], &p1[d])).collect();
            let v: Vec<Expr> = (0..3).map(|d| diff(&p3[d], &p1[d])).collect();
            let minor = |i: usize, j: usize| {
              plus(vec![
                times(vec![u[i].clone(), v[j].clone()]),
                times(vec![Expr::Integer(-1), u[j].clone(), v[i].clone()]),
              ])
            };
            let sq = |e: Expr| pow(e, Expr::Integer(2));
            call1(
              "Sqrt",
              plus(vec![sq(minor(1, 2)), sq(minor(2, 0)), sq(minor(0, 1))]),
            )
          })
          .collect();
        return crate::evaluator::evaluate_expr_to_expr(&div2(
          plus(terms),
          Expr::Integer(2),
        ));
      }
      unevaluated()
    }
    // Prism / Pyramid — sum of the triangulated face areas.
    "Prism" => {
      if let Some(pts) = prism_pts(args)
        && let Some(result) = prism_surface_area(&pts)
      {
        return result;
      }
      unevaluated()
    }
    "Pyramid" => {
      if let Some(pts) = pyramid_pts(args)
        && let Some(result) = pyramid_surface_area(&pts)
      {
        return result;
      }
      unevaluated()
    }
    // Ball[c, r] — 4 Pi r^2, defined only for the 3-D ball.
    "Ball" => {
      let (n, radius) = match args.as_slice() {
        [] => (3usize, Expr::Integer(1)),
        [Expr::List(center)] => (center.len(), Expr::Integer(1)),
        [Expr::List(center), r] => (center.len(), r.clone()),
        _ => return unevaluated(),
      };
      if n != 3 {
        return undefined();
      }
      crate::evaluator::evaluate_expr_to_expr(&times(vec![
        Expr::Integer(4),
        const_expr("Pi"),
        pow(radius, Expr::Integer(2)),
      ]))
    }
    // Cuboid — 2 (|d1 d2| + |d1 d3| + |d2 d3|); only the 3-D box has a
    // surface area.
    "Cuboid" => {
      let diffs: Vec<Expr> = match args.as_slice() {
        [] => vec![Expr::Integer(1); 3],
        [Expr::List(p)] => {
          if p.len() != 3 {
            return undefined();
          }
          vec![Expr::Integer(1); 3]
        }
        [Expr::List(p1), Expr::List(p2)] if p1.len() == p2.len() => {
          if p1.len() != 3 {
            return undefined();
          }
          p1.iter()
            .zip(p2.iter())
            .map(|(a, b)| plus(vec![b.clone(), neg(a.clone())]))
            .collect()
        }
        _ => return unevaluated(),
      };
      let pair = |i: usize, j: usize| {
        call("Abs", vec![times(vec![diffs[i].clone(), diffs[j].clone()])])
      };
      crate::evaluator::evaluate_expr_to_expr(&times(vec![
        Expr::Integer(2),
        plus(vec![pair(0, 1), pair(0, 2), pair(1, 2)]),
      ]))
    }
    // Cylinder — 2 Pi r (r + h); Cone — Pi r (r + Sqrt[r^2 + h^2]).
    "Cylinder" | "Cone" => {
      let Some((height_sq, radius)) = cylinder_height_sq_radius(args) else {
        return unevaluated();
      };
      let height = call1("Sqrt", height_sq.clone());
      if name == "Cylinder" {
        // The side and an end, with a common number taken out.
        let part =
          |factor: Expr| times(vec![const_expr("Pi"), radius.clone(), factor]);
        let half = crate::evaluator::evaluate_expr_to_expr(&plus2(
          part(height),
          part(radius.clone()),
        ))?;
        let half =
          crate::evaluator::evaluate_function_call_ast("FactorTerms", &[half])?;
        return crate::evaluator::evaluate_expr_to_expr(&times2(
          Expr::Integer(2),
          half,
        ));
      }
      let r_plus = if name == "Cylinder" {
        plus(vec![radius.clone(), height])
      } else {
        // slant height Sqrt[r^2 + h^2]
        plus(vec![
          radius.clone(),
          call1(
            "Sqrt",
            plus(vec![pow(radius.clone(), Expr::Integer(2)), height_sq]),
          ),
        ])
      };
      let mut factors = vec![];
      if name == "Cylinder" {
        factors.push(Expr::Integer(2));
      }
      factors.push(const_expr("Pi"));
      factors.push(radius);
      factors.push(r_plus);
      crate::evaluator::evaluate_expr_to_expr(&times(factors))
    }
    // SphericalShell — the boundary is BOTH spheres: 4 Pi (r1^2 + r2^2).
    // Only the numeric case: wolframscript hangs on symbolic radii.
    "SphericalShell" => {
      let Some((r1, r2)) = spherical_shell_radii(args) else {
        return unevaluated();
      };
      if crate::functions::math_ast::expr_to_num(&r1).is_none()
        || crate::functions::math_ast::expr_to_num(&r2).is_none()
      {
        return unevaluated();
      }
      let sq = |b: &Expr| pow(b.clone(), Expr::Integer(2));
      crate::evaluator::evaluate_expr_to_expr(&times(vec![
        Expr::Integer(4),
        const_expr("Pi"),
        plus(vec![sq(&r1), sq(&r2)]),
      ]))
    }
    // CapsuleShape — 2 Pi r h + 4 Pi r^2, numeric parameters only.
    "CapsuleShape" => {
      let Some((h_sq, r)) = capsule_height_sq_radius(args) else {
        return unevaluated();
      };
      if crate::functions::math_ast::try_eval_to_f64(&h_sq).is_none()
        || crate::functions::math_ast::try_eval_to_f64(&r).is_none()
      {
        return unevaluated();
      }
      let side = times(vec![
        Expr::Integer(2),
        const_expr("Pi"),
        r.clone(),
        call1("Sqrt", h_sq),
      ]);
      let caps = times(vec![
        Expr::Integer(4),
        const_expr("Pi"),
        pow(r, Expr::Integer(2)),
      ]);
      crate::evaluator::evaluate_expr_to_expr(&plus(vec![side, caps]))
    }
    // Regions of intrinsic dimension < 3 have no surface area.
    "Sphere" | "Disk" | "Rectangle" | "Triangle" | "Polygon"
    | "RegularPolygon" | "Circle" | "Line" | "Point" | "Annulus"
    | "Parallelogram" => undefined(),
    _ => unevaluated(),
  }
}

/// The squared axis length and radius of a Cylinder/Cone spec:
/// Head[] → endpoints {0,0,±1}, r = 1; Head[{p1, p2}] → r = 1;
/// Head[{p1, p2}, r].
fn cylinder_height_sq_radius(args: &[Expr]) -> Option<(Expr, Expr)> {
  let (p1, p2, radius): (Vec<Expr>, Vec<Expr>, Expr) = match args {
    [] => (
      vec![Expr::Integer(0), Expr::Integer(0), Expr::Integer(-1)],
      vec![Expr::Integer(0), Expr::Integer(0), Expr::Integer(1)],
      Expr::Integer(1),
    ),
    [Expr::List(points)] | [Expr::List(points), _] if points.len() == 2 => {
      let (Expr::List(p1), Expr::List(p2)) = (&points[0], &points[1]) else {
        return None;
      };
      if p1.len() != p2.len() || p1.is_empty() {
        return None;
      }
      let radius = if args.len() == 2 {
        args[1].clone()
      } else {
        Expr::Integer(1)
      };
      (
        p1.iter().cloned().collect(),
        p2.iter().cloned().collect(),
        radius,
      )
    }
    _ => return None,
  };
  let squares: Vec<Expr> = p1
    .iter()
    .zip(p2.iter())
    .map(|(a, b)| pow(plus(vec![a.clone(), neg(b.clone())]), Expr::Integer(2)))
    .collect();
  let sum_sq = if squares.len() == 1 {
    squares.into_iter().next().unwrap()
  } else {
    plus(squares)
  };
  Some((sum_sq, radius))
}

/// Whether a coordinate or a length of a region is a nonreal number.
fn holds_nonreal(e: &Expr) -> bool {
  match e {
    Expr::List(items) => items.iter().any(holds_nonreal),
    other => crate::functions::math_ast::try_extract_complex_f64(other)
      .is_some_and(|(_, im)| im != 0.0),
  }
}

fn compute_volume(expr: &Expr) -> Result<Expr, InterpreterError> {
  if let Expr::FunctionCall { args, .. } = expr
    && args.iter().any(holds_nonreal)
  {
    return Ok(call1("Volume", expr.clone()));
  }
  if is_flat_solid(expr) {
    return Ok(call1("Volume", expr.clone()));
  }
  // Cylinder[]/Cylinder[{p1, p2}]/Cylinder[{p1, p2}, r]:
  //   Volume = Pi * r^2 * Sqrt[Sum_i (p2_i - p1_i)^2].
  // Cone[]/Cone[{p1, p2}]/Cone[{p1, p2}, r]:
  //   Volume = (Pi * r^2 * Sqrt[Sum_i (p2_i - p1_i)^2]) / 3.
  // Default endpoints are {0, 0, -1} and {0, 0, 1}, default radius is 1.
  if let Expr::FunctionCall { name, args } = expr
    && matches!(name.as_str(), "Cylinder" | "Cone")
  {
    let (p1_vec, p2_vec, radius) = match args.len() {
      0 => (
        vec![Expr::Integer(0), Expr::Integer(0), Expr::Integer(-1)],
        vec![Expr::Integer(0), Expr::Integer(0), Expr::Integer(1)],
        Expr::Integer(1),
      ),
      1 | 2 => {
        let Expr::List(points) = &args[0] else {
          return Ok(call1("Volume", expr.clone()));
        };
        if points.len() != 2 {
          return Ok(call1("Volume", expr.clone()));
        }
        let (Expr::List(p1), Expr::List(p2)) = (&points[0], &points[1]) else {
          return Ok(call1("Volume", expr.clone()));
        };
        if p1.len() != p2.len() || p1.is_empty() {
          return Ok(call1("Volume", expr.clone()));
        }
        let radius = if args.len() == 2 {
          args[1].clone()
        } else {
          Expr::Integer(1)
        };
        (
          p1.iter().cloned().collect::<Vec<_>>(),
          p2.iter().cloned().collect::<Vec<_>>(),
          radius,
        )
      }
      _ => {
        return Ok(call1("Volume", expr.clone()));
      }
    };
    // Build Sum[(p1_i - p2_i)^2]
    let squares: Vec<Expr> = p1_vec
      .iter()
      .zip(p2_vec.iter())
      .map(|(a, b)| {
        pow(plus(vec![a.clone(), neg(b.clone())]), Expr::Integer(2))
      })
      .collect();
    let sum_sq = if squares.len() == 1 {
      squares.into_iter().next().unwrap()
    } else {
      plus(squares)
    };
    let length = call1("Sqrt", sum_sq);
    let r_squared = pow(radius, Expr::Integer(2));
    let mut volume = times(vec![const_expr("Pi"), r_squared, length]);
    if name == "Cone" {
      volume = div2(volume, Expr::Integer(3));
    }
    return crate::evaluator::evaluate_expr_to_expr(&volume);
  }

  // Cuboid[] / Cuboid[p] are unit hypercubes (Volume = 1 when 3D).
  // Cuboid[p1, p2] has Volume = Abs[(p2_1 - p1_1) * ... * (p2_n - p1_n)]
  // *only when n == 3*; for any other dimensionality Volume is Undefined
  // (use Area for 2D, RegionMeasure for the n-dim measure).
  if let Expr::FunctionCall { name, args } = expr
    && name == "Cuboid"
  {
    return match args.len() {
      0 => Ok(Expr::Integer(1)),
      1 => {
        // Cuboid[{x,y,z}] is a unit hypercube at that corner; Volume only
        // defined when the point is 3D.
        let Expr::List(p) = &args[0] else {
          return Ok(call1("Volume", expr.clone()));
        };
        if p.len() == 3 {
          Ok(Expr::Integer(1))
        } else {
          Ok(id_expr("Undefined"))
        }
      }
      2 => {
        let (Expr::List(p1), Expr::List(p2)) = (&args[0], &args[1]) else {
          return Ok(call1("Volume", expr.clone()));
        };
        if p1.len() != p2.len() || p1.is_empty() {
          return Ok(call1("Volume", expr.clone()));
        }
        if p1.len() != 3 {
          return Ok(id_expr("Undefined"));
        }
        box_measure(p1, p2)
      }
      _ => Ok(call1("Volume", expr.clone())),
    };
  }

  // Volume is the 3-dimensional measure, so it is only defined for solids of
  // intrinsic dimension 3. Lower-dimensional regions (and surfaces) return
  // Undefined; 3-D balls and ellipsoids get their closed-form volume.
  let undefined = || Ok(id_expr("Undefined"));
  if let Expr::FunctionCall { name, args } = expr {
    match name.as_str() {
      // Ball[c, r] — the solid n-ball. Volume is defined only in 3-D, where
      // it equals (4/3) Pi r^3; any other dimension is Undefined.
      "Ball" => {
        let (n, radius) = match args.len() {
          0 => (3usize, Expr::Integer(1)),
          1 | 2 => {
            let Expr::List(center) = &args[0] else {
              return Ok(call1("Volume", expr.clone()));
            };
            if center.is_empty() {
              return undefined();
            }
            let radius = if args.len() == 2 {
              args[1].clone()
            } else {
              Expr::Integer(1)
            };
            (center.len(), radius)
          }
          _ => {
            return Ok(call1("Volume", expr.clone()));
          }
        };
        if n != 3 {
          return undefined();
        }
        // (4 Pi r^3) / 3
        let vol = div2(
          times(vec![
            Expr::Integer(4),
            const_expr("Pi"),
            pow(radius, Expr::Integer(3)),
          ]),
          Expr::Integer(3),
        );
        return crate::evaluator::evaluate_expr_to_expr(&vol);
      }
      // Ellipsoid[c, {r1, r2, r3}] — solid ellipsoid, 3-D volume
      // (4/3) Pi r1 r2 r3. Any other dimension is Undefined.
      "Ellipsoid" if args.len() == 2 => {
        let (Expr::List(center), Expr::List(radii)) = (&args[0], &args[1])
        else {
          return Ok(call1("Volume", expr.clone()));
        };
        if center.len() != radii.len() || has_complex_radii(expr) {
          return Ok(call1("Volume", expr.clone()));
        }
        if radii.len() != 3 {
          return undefined();
        }
        let terms = vec![
          Expr::Integer(4),
          const_expr("Pi"),
          radii[0].clone(),
          radii[1].clone(),
          radii[2].clone(),
        ];
        let vol = div2(times(terms), Expr::Integer(3));
        return crate::evaluator::evaluate_expr_to_expr(&vol);
      }
      // A 3-D half-space has infinite volume; other dimensions have no
      // 3-volume.
      "HalfSpace" if half_space_parts(args).is_some() => {
        let (normal, _) = half_space_parts(args).unwrap();
        return Ok(Expr::Identifier(
          if normal.len() == 3 {
            "Infinity"
          } else {
            "Undefined"
          }
          .to_string(),
        ));
      }
      // SphericalShell[c, {r1, r2}] — (4 Pi (r2^3 - r1^3))/3.
      "SphericalShell" if spherical_shell_radii(args).is_some() => {
        let (r1, r2) = spherical_shell_radii(args).unwrap();
        return spherical_shell_measure(&r1, &r2, 3, 3);
      }
      // CapsuleShape[{p1, p2}, r] — Pi r^2 h + (4 Pi r^3)/3.
      "CapsuleShape" if capsule_height_sq_radius(args).is_some() => {
        let (h_sq, r) = capsule_height_sq_radius(args).unwrap();
        return capsule_volume(&h_sq, &r);
      }
      // Platonic-solid primitives: Volume = (unit-edge volume) * l^3.
      "Cube" | "Hexahedron" | "Octahedron" | "Dodecahedron" | "Icosahedron"
      | "Tetrahedron"
        if platonic_center_edge(args).is_some()
          && crate::functions::polyhedron_data::unit_volume_src(name)
            .is_some() =>
      {
        let (_, edge) = platonic_center_edge(args).unwrap();
        let unit =
          crate::functions::polyhedron_data::unit_volume_src(name).unwrap();
        return platonic_scaled_metric(unit, &edge, 3);
      }
      // Tetrahedron[{p1, p2, p3, p4}] / Simplex of 4 points in 3-space:
      //   Volume = |Det[{p2-p1, p3-p1, p4-p1}]| / 6.
      "Tetrahedron" | "Simplex" if args.len() == 1 => {
        // Simplex[n]: Volume (a 3-measure) is defined only for the 3-simplex,
        // where it is 1/3!; every other dimension is Undefined.
        if name == "Simplex"
          && let Expr::Integer(n) = &args[0]
          && *n >= 0
        {
          return if *n == 3 {
            Ok(crate::functions::math_ast::make_rational(1, 6))
          } else {
            Ok(id_expr("Undefined"))
          };
        }
        if let Expr::List(pts) = &args[0]
          && pts.len() == 4
          && let Some(edges) = simplex_edges(pts)
        {
          return det_measure(edges, 6);
        }
      }
      // Parallelepiped[p, {v1, v2, v3}] — Volume = |Det[{v1, v2, v3}]|.
      "Parallelepiped" if args.len() == 2 => {
        if let Expr::List(vs) = &args[1] {
          if vs.len() == 3
            && vs
              .iter()
              .all(|v| matches!(v, Expr::List(c) if c.len() == 3))
          {
            let rows = vs.iter().cloned().collect();
            return det_measure(rows, 1);
          }
          // A parallelepiped spanned by fewer than three vectors is not a
          // 3-D solid, so its 3-volume is Undefined.
          if vs.len() < 3 {
            return undefined();
          }
        }
      }
      "Hexahedron"
        if let [Expr::List(points)] = &args[..]
          && points.len() == 8
          && points.iter().all(is_numeric_point)
          // (Corners that coincide make it no hexahedron.)
          && (1..points.len()).all(|i| {
            !points[..i].iter().any(|p| {
              crate::evaluator::pattern_matching::expr_equal(p, &points[i])
            })
          })
          && let Some(c) =
            points.iter().map(as_pt3).collect::<Option<Vec<_>>>() =>
      {
        return volume_of_tetrahedra(&c, &HEXAHEDRON_TETRAHEDRA);
      }
      // Prism[{p1, …, p6}] — translational triangular prism.
      "Prism" => {
        if let Some(pts) = prism_pts(args)
          && let Some(result) = prism_volume(&pts)
        {
          return result;
        }
      }
      // Pyramid[{p1, …, p4, apex}] — square pyramid.
      "Pyramid" => {
        if let Some(pts) = pyramid_pts(args)
          && let Some(result) = pyramid_volume(&pts)
        {
          return result;
        }
      }
      // A Sphere is a 2-D surface and the following are regions of dimension
      // < 3, so their 3-volume is Undefined.
      "Sphere" | "Disk" | "Rectangle" | "Triangle" | "Polygon"
      | "RegularPolygon" | "Circle" | "Line" | "Point" => {
        return undefined();
      }
      _ => {}
    }
  }
  Ok(call1("Volume", expr.clone()))
}

/// Whether `region` is an ellipsoid with a radius that is no real number.
fn has_complex_radii(region: &Expr) -> bool {
  matches!(region, Expr::FunctionCall { name, args }
  if name == "Ellipsoid"
    && matches!(args.get(1), Some(Expr::List(radii))
      if radii.iter().any(|r| {
        crate::functions::predicate_ast::is_numeric_q(r)
          && crate::functions::math_ast::try_eval_to_f64(r).is_none()
      })))
}

/// Whether the three points, all numbers, lie on one line.
fn is_flat_triangle(points: &Expr) -> bool {
  let Expr::List(points) = points else {
    return false;
  };
  let coordinates: Option<Vec<Vec<f64>>> = points
    .iter()
    .map(|p| match p {
      Expr::List(c) => c
        .iter()
        .map(crate::functions::math_ast::try_eval_to_f64)
        .collect(),
      _ => None,
    })
    .collect();
  let Some([a, b, c]) = coordinates.as_deref() else {
    return false;
  };
  if a.len() < 2 || a.len() != b.len() || a.len() != c.len() {
    return false;
  }
  let side =
    |p: &[f64]| -> Vec<f64> { p.iter().zip(a).map(|(x, y)| x - y).collect() };
  let dot =
    |p: &[f64], q: &[f64]| -> f64 { p.iter().zip(q).map(|(x, y)| x * y).sum() };
  let (u, v) = (side(b), side(c));
  let (uu, vv, uv) = (dot(&u, &u), dot(&v, &v), dot(&u, &v));
  uu.mul_add(vv, -(uv * uv)) <= 1e-24 * (uu * vv).max(f64::MIN_POSITIVE)
}

/// Whether `expr` is a `Circle` or `Disk` around a point that is not one of
/// the plane.
fn is_misplaced_circle(expr: &Expr) -> bool {
  matches!(expr, Expr::FunctionCall { name, args }
    if matches!(name.as_str(), "Circle" | "Disk")
      && matches!(args.first(), Some(Expr::List(c)) if c.len() != 2))
}

fn compute_area(expr: &Expr) -> Result<Expr, InterpreterError> {
  if is_misplaced_circle(expr) {
    return Ok(call1("Area", expr.clone()));
  }
  let is_complex_point = |center: &Expr| {
    matches!(center, Expr::List(c)
      if c.iter().any(crate::functions::predicate_ast::is_complex_number))
  };
  if has_complex_radii(expr)
    || matches!(expr, Expr::FunctionCall { name, args }
      if name == "Ellipsoid" && args.first().is_some_and(is_complex_point))
  {
    return Ok(call1("Area", expr.clone()));
  }
  match expr {
    Expr::FunctionCall { name, args } => match name.as_str() {
      "Triangle" if matches!(&args[..], [points] if is_flat_triangle(points)) => {
        Ok(id_expr("Undefined"))
      }
      "StadiumShape" if stadium_parts(args).is_some() => {
        let (p1, p2, r) = stadium_parts(args).unwrap();
        stadium_area(&p1, &p2, &r, true)
      }
      // Disk[] = Pi, Disk[center, r] = Pi*r^2, Disk[center, {a, b}] = Pi*a*b
      "Disk" => {
        if args.is_empty() || (args.len() == 1) {
          // Unit disk
          Ok(const_expr("Pi"))
        } else if args.len() == 2 {
          match &args[1] {
            Expr::List(radii) if radii.len() == 2 => {
              // Elliptical disk: Pi * a * b
              let area = times(vec![
                const_expr("Pi"),
                radii[0].clone(),
                radii[1].clone(),
              ]);
              crate::evaluator::evaluate_expr_to_expr(&area)
            }
            r => {
              // Circular disk: Pi * r^2
              let area =
                times(vec![const_expr("Pi"), pow(r.clone(), Expr::Integer(2))]);
              crate::evaluator::evaluate_expr_to_expr(&area)
            }
          }
        } else {
          Ok(call1("Area", expr.clone()))
        }
      }
      // Annulus[] = region between radii 1/2 and 1; Annulus[c, {r1, r2}] is
      // the ring with inner radius r1 and outer radius r2, area
      // Pi*(r2^2 - r1^2). The sector form Annulus[c, {r1, r2}, {t1, t2}]
      // subtends angle (t2 - t1), so its area is (t2 - t1)/2 * (r2^2 - r1^2).
      "Annulus" => {
        let annulus_unevaluated = || Ok(call1("Area", expr.clone()));
        let (r1, r2, angles) = match args.len() {
          0 => (
            crate::functions::math_ast::make_rational(1, 2),
            Expr::Integer(1),
            None,
          ),
          2 | 3 => {
            let Expr::List(radii) = &args[1] else {
              return annulus_unevaluated();
            };
            if radii.len() != 2 {
              return annulus_unevaluated();
            }
            let angles = if args.len() == 3 {
              match &args[2] {
                Expr::List(a) if a.len() == 2 => {
                  Some((a[0].clone(), a[1].clone()))
                }
                _ => return annulus_unevaluated(),
              }
            } else {
              None
            };
            (radii[0].clone(), radii[1].clone(), angles)
          }
          _ => return annulus_unevaluated(),
        };
        let sq = |r: Expr| pow(r, Expr::Integer(2));
        let radial = call("Subtract", vec![sq(r2), sq(r1)]);
        // Angular factor: Pi for the full ring, (t2 - t1)/2 for a sector.
        let angular = match angles {
          None => const_expr("Pi"),
          Some((t1, t2)) => times(vec![
            crate::functions::math_ast::make_rational(1, 2),
            call("Subtract", vec![t2, t1]),
          ]),
        };
        let area = times(vec![angular, radial]);
        crate::evaluator::evaluate_expr_to_expr(&area)
      }
      // Ellipsoid[center, {a, b}] (2D) is a filled ellipse: Area = Pi*a*b.
      // Area is the 2-dimensional measure, so an Ellipsoid of any other
      // dimension (e.g. a 3D solid) has Undefined area, matching WL.
      "Ellipsoid"
        if args.len() == 2
          && matches!(&args[0], Expr::List(c) if c.len() == 2)
          && matches!(&args[1], Expr::List(r) if r.len() == 2) =>
      {
        let Expr::List(radii) = &args[1] else {
          unreachable!()
        };
        let area =
          times(vec![const_expr("Pi"), radii[0].clone(), radii[1].clone()]);
        crate::evaluator::evaluate_expr_to_expr(&area)
      }
      "Ellipsoid"
        if args.len() == 2
          && matches!((&args[0], &args[1]),
            (Expr::List(c), Expr::List(r)) if c.len() == r.len() && c.len() != 2) =>
      {
        Ok(id_expr("Undefined"))
      }
      // Rectangle[] = 1, Rectangle[{x1,y1}] = 1, Rectangle[{x1,y1}, {x2,y2}] = |x2-x1| * |y2-y1|
      "Rectangle" => {
        if args.is_empty() || args.len() == 1 {
          Ok(Expr::Integer(1))
        } else if args.len() == 2 {
          if let (Expr::List(p1), Expr::List(p2)) = (&args[0], &args[1])
            && p1.len() == 2
            && p2.len() == 2
          {
            return box_measure(p1, p2);
          }
          Ok(call1("Area", expr.clone()))
        } else {
          Ok(call1("Area", expr.clone()))
        }
      }
      // Triangle[{{x1,y1},{x2,y2},{x3,y3}}] = |det| / 2
      "Triangle" => {
        if args.len() == 1
          && let Expr::List(pts) = &args[0]
          && pts.len() == 3
          && let (Expr::List(p1), Expr::List(p2), Expr::List(p3)) =
            (&pts[0], &pts[1], &pts[2])
          && p1.len() == 2
          && p2.len() == 2
          && p3.len() == 2
        {
          // Area = |x1(y2-y3) + x2(y3-y1) + x3(y1-y2)| / 2
          let area_expr = times(vec![
            call("Rational", vec![Expr::Integer(1), Expr::Integer(2)]),
            call1(
              "Abs",
              plus(vec![
                times(vec![
                  p1[0].clone(),
                  plus(vec![p2[1].clone(), neg(p3[1].clone())]),
                ]),
                times(vec![
                  p2[0].clone(),
                  plus(vec![p3[1].clone(), neg(p1[1].clone())]),
                ]),
                times(vec![
                  p3[0].clone(),
                  plus(vec![p1[1].clone(), neg(p2[1].clone())]),
                ]),
              ]),
            ),
          ]);
          return crate::evaluator::evaluate_expr_to_expr(&area_expr);
        }
        // Triangle embedded in 3-space: half the norm of the cross product
        // of two edge vectors.
        if args.len() == 1
          && let Expr::List(pts) = &args[0]
          && pts.len() == 3
          && let (Expr::List(p1), Expr::List(p2), Expr::List(p3)) =
            (&pts[0], &pts[1], &pts[2])
          && p1.len() == 3
          && p2.len() == 3
          && p3.len() == 3
        {
          let diff = |a: &Expr, b: &Expr| plus(vec![a.clone(), neg(b.clone())]);
          let u: Vec<Expr> = (0..3).map(|d| diff(&p2[d], &p1[d])).collect();
          let v: Vec<Expr> = (0..3).map(|d| diff(&p3[d], &p1[d])).collect();
          let minor = |i: usize, j: usize| {
            plus(vec![
              times(vec![u[i].clone(), v[j].clone()]),
              times(vec![Expr::Integer(-1), u[j].clone(), v[i].clone()]),
            ])
          };
          let sq = |e: Expr| pow(e, Expr::Integer(2));
          // Sqrt[(m1^2 + m2^2 + m3^2)/4] — the 1/4 inside the radical
          // reproduces wolframscript's canonical forms (Sqrt[23/2],
          // 1/Sqrt[2], Sqrt[3]/2, …).
          let area_expr = call1(
            "Sqrt",
            times(vec![
              call("Rational", vec![Expr::Integer(1), Expr::Integer(4)]),
              plus(vec![sq(minor(1, 2)), sq(minor(2, 0)), sq(minor(0, 1))]),
            ]),
          );
          return crate::evaluator::evaluate_expr_to_expr(&area_expr);
        }
        Ok(call1("Area", expr.clone()))
      }
      // Polygon[path], Polygon[{path, …}] and Polygon[outer -> holes],
      // in the plane or on a plane in space: the paths add up and the
      // holes are cut out of them.
      "Polygon" => {
        if args.len() == 1
          && let Some((outer, holes)) = polygon_paths(&args[0])
        {
          let sum = |terms: Vec<Expr>| -> Result<Expr, InterpreterError> {
            crate::evaluator::evaluate_expr_to_expr(&plus(terms))
          };
          let filled =
            sum(outer.iter().map(|p| polygon_path_area_expr(p)).collect())?;
          // A path that degenerates to a segment or a point (or to several
          // of them) spans nothing: the region is below dimension 2, which
          // has no area at all rather than an area of zero.
          if matches!(&filled, Expr::Integer(0))
            || matches!(&filled, Expr::Real(v) if *v == 0.0)
          {
            return Ok(id_expr("Undefined"));
          }
          // Holes that degenerate the same way simply cut nothing out.
          let mut terms = vec![filled];
          for path in &holes {
            terms.push(neg(polygon_path_area_expr(path)));
          }
          // (Several paths over a common denominator.)
          let area = sum(terms)?;
          return if outer.len() > 1 {
            crate::evaluator::evaluate_function_call_ast("Together", &[area])
          } else {
            Ok(area)
          };
        }
        Ok(call1("Area", expr.clone()))
      }
      // A 2-D half-space has infinite area; other dimensions have no
      // 2-area.
      "HalfSpace" if half_space_parts(args).is_some() => {
        let (normal, _) = half_space_parts(args).unwrap();
        Ok(Expr::Identifier(
          if normal.len() == 2 {
            "Infinity"
          } else {
            "Undefined"
          }
          .to_string(),
        ))
      }
      // DiskSegment[{x, y}, r | {rx, ry}, {θ1, θ2}] — the circular
      // (elliptical) segment area rx ry (Δθ - Sin[Δθ])/2. wolframscript's
      // closed form uses two UnitSteps that BOTH fire at Δθ == 2 Pi
      // (giving 2 Pi rx ry) and clamp to Pi rx ry above — replicated.
      "DiskSegment" => {
        let Some((_, rx, ry, th1, th2, d)) = disk_segment_parts(args) else {
          return Ok(call1("Area", expr.clone()));
        };
        if d < 0.0 {
          return Ok(id_expr("Undefined"));
        }
        let factor = times(vec![rx, ry]);
        const TWO_PI: f64 = std::f64::consts::TAU;
        let area = if (d - TWO_PI).abs() < 1e-12 {
          times(vec![Expr::Integer(2), const_expr("Pi"), factor])
        } else if d > TWO_PI {
          times(vec![const_expr("Pi"), factor])
        } else {
          let dt = disk_segment_dtheta(&th1, &th2)?;
          // Together hoists the rational content of Δθ - Sin[Δθ] so the
          // display matches wolframscript ((-2 + Pi)/4, not
          // (-1 + Pi/2)/2).
          div2(
            times(vec![
              factor,
              call1("Together", plus(vec![dt.clone(), neg(call1("Sin", dt))])),
            ]),
            Expr::Integer(2),
          )
        };
        crate::evaluator::evaluate_expr_to_expr(&area)
      }
      // Circle has no area (it's 1D)
      "Circle" => Ok(id_expr("Undefined")),
      // A Tetrahedron is a 3-D solid, so its 2-area is Undefined.
      "Tetrahedron" => Ok(id_expr("Undefined")),
      // Prism and Pyramid are 3-D solids: their 2-area is Undefined.
      "Prism" | "Pyramid" => Ok(id_expr("Undefined")),
      // A Parallelogram is always a planar (2-D) region, so its Area equals
      // its RegionMeasure. Delegate to keep the two in sync. A two-vector
      // Parallelepiped is likewise planar; any other Parallelepiped is a
      // higher-dimensional solid with Undefined 2-area.
      "Parallelogram" => crate::evaluator::evaluate_expr_to_expr(&call1(
        "RegionMeasure",
        expr.clone(),
      )),
      "Parallelepiped" if parallelogram_parts(args).is_some() => {
        crate::evaluator::evaluate_expr_to_expr(&call1(
          "RegionMeasure",
          expr.clone(),
        ))
      }
      "Parallelepiped" => Ok(id_expr("Undefined")),
      // Simplex[{p0, p1, p2}] in the plane — the triangle area |Det[edges]|/2.
      // A higher-dimensional simplex has Undefined 2-area.
      "Simplex" if args.len() == 1 => {
        // Simplex[n]: Area (a 2-measure) is defined only for the 2-simplex,
        // where it is 1/2!; every other dimension is Undefined.
        if let Expr::Integer(n) = &args[0]
          && *n >= 0
        {
          return if *n == 2 {
            Ok(crate::functions::math_ast::make_rational(1, 2))
          } else {
            Ok(id_expr("Undefined"))
          };
        }
        if let Expr::List(pts) = &args[0]
          && pts.len() == 3
          && let Some(edges) = simplex_edges(pts)
        {
          det_measure(edges, 2)
        } else if matches!(&args[0], Expr::List(pts) if pts.len() != 3) {
          Ok(id_expr("Undefined"))
        } else {
          Ok(call1("Area", expr.clone()))
        }
      }
      // Sphere[] / Sphere[p] / Sphere[p, r] — 4 Pi r^2 surface area for
      // a 3-D sphere. p (a 3-element list) is discarded since the
      // surface area is translation-invariant.
      "Sphere" => {
        let radius = match args.len() {
          0 => Expr::Integer(1),
          1 => {
            if let Expr::List(p) = &args[0]
              && p.len() == 3
            {
              Expr::Integer(1)
            } else {
              return Ok(call1("Area", expr.clone()));
            }
          }
          2 => {
            if let Expr::List(p) = &args[0]
              && p.len() == 3
            {
              args[1].clone()
            } else {
              return Ok(call1("Area", expr.clone()));
            }
          }
          _ => {
            return Ok(call1("Area", expr.clone()));
          }
        };
        // Area = 4 * Pi * r^2
        let area = times(vec![
          Expr::Integer(4),
          const_expr("Pi"),
          pow(radius, Expr::Integer(2)),
        ]);
        crate::evaluator::evaluate_expr_to_expr(&area)
      }
      // RegularPolygon[n] / [r, n] / [{r, theta}, n] / [{x, y}, rspec, n]
      // Area = (n/2) * r^2 * Sin[2 Pi / n]. Rotation and center offsets
      // don't change the area, so they're discarded.
      "RegularPolygon" => {
        let (radius, n_expr) = match args.len() {
          1 => (Expr::Integer(1), args[0].clone()),
          2 => {
            // RegularPolygon[r, n] or RegularPolygon[{r, theta}, n]
            let r = match &args[0] {
              Expr::List(items) if items.len() == 2 => items[0].clone(),
              other => other.clone(),
            };
            (r, args[1].clone())
          }
          3 => {
            // RegularPolygon[{x, y}, rspec, n]; rspec is either a scalar
            // radius or a {radius, theta} list.
            let r = match &args[1] {
              Expr::List(items) if items.len() == 2 => items[0].clone(),
              other => other.clone(),
            };
            (r, args[2].clone())
          }
          _ => {
            return Ok(call1("Area", expr.clone()));
          }
        };
        // Fewer than three corners make no polygon.
        match &n_expr {
          Expr::Integer(1 | 2) => return Ok(id_expr("Undefined")),
          Expr::Integer(3..) => {}
          n if crate::functions::predicate_ast::is_numeric_q(n) => {
            return Ok(call1("Area", expr.clone()));
          }
          _ => {}
        }
        // area = n/2 * r^2 * Sin[2 Pi / n]
        let half_n = times(vec![
          call("Rational", vec![Expr::Integer(1), Expr::Integer(2)]),
          n_expr.clone(),
        ]);
        let r_squared = pow(radius, Expr::Integer(2));
        let two_pi_over_n = times(vec![
          Expr::Integer(2),
          const_expr("Pi"),
          pow(n_expr, Expr::Integer(-1)),
        ]);
        let sin_term = call1("Sin", two_pi_over_n);
        let area = times(vec![half_n, r_squared, sin_term]);
        crate::evaluator::evaluate_expr_to_expr(&area)
      }
      // `BooleanRegion[#1 && #2 &, {a, b}]` — the form `RegionIntersection`
      // leaves behind when it can't combine its operands concretely (e.g. a
      // `Cube`/`Cuboid` intersected with a plane `ImplicitRegion`, or a
      // `Ball` intersected with such a box-plane cross-section). Both shapes
      // come up computing a crystal plane's areal density: the plane cuts a
      // polygon out of the unit cell, and each atom's disk of influence
      // clips to that polygon.
      "BooleanRegion" if args.len() == 2 => {
        if let Some(area) = boolean_region_area(&args[0], &args[1]) {
          Ok(Expr::Real(area))
        } else {
          Ok(call1("Area", expr.clone()))
        }
      }
      _ => Ok(call1("Area", expr.clone())),
    },
    _ => Ok(call1("Area", expr.clone())),
  }
}

/// `Area` of a `BooleanRegion[combiner, {…}]` that is really an
/// intersection (`#1 && #2 && … &`): a box (`Cube`/`Cuboid`) crossed with a
/// plane, optionally also with a `Ball` — in any operand order. `None` for
/// any other shape or combiner, and — as in Wolfram, which leaves `Area`
/// unevaluated then — when the plane misses the box or the ball misses the
/// plane.
fn boolean_region_area(combiner: &Expr, operands: &Expr) -> Option<f64> {
  let Expr::List(ops) = operands else {
    return None;
  };
  if !is_and_combiner(combiner, ops.len()) {
    return None;
  }
  let boxes: Vec<[(f64, f64); 3]> =
    ops.iter().filter_map(try_box_bounds_3d).collect();
  let planes: Vec<([f64; 3], [f64; 3])> =
    ops.iter().filter_map(try_implicit_plane).collect();
  let balls: Vec<([f64; 3], f64)> =
    ops.iter().filter_map(try_ball_3d).collect();
  if boxes.len() != 1
    || planes.len() != 1
    || boxes.len() + planes.len() + balls.len() != ops.len()
  {
    return None;
  }
  let (normal, plane_point) = planes[0];
  let poly = crate::functions::plot3d::plane_polygon_in_box(
    normal,
    plane_point,
    boxes[0],
  )
  .filter(|p| p.len() >= 3)?;
  match balls.as_slice() {
    [] => Some(crate::functions::plot3d::polygon3d_area(&poly)),
    [(center, radius)] => {
      ball_plane_polygon_area(*center, *radius, normal, plane_point, &poly)
    }
    _ => None,
  }
}

/// Whether `combiner` is the `#1 && #2 && … && #n &` pure function a plain
/// `RegionIntersection` of `n` regions builds its `BooleanRegion` from.
fn is_and_combiner(combiner: &Expr, n: usize) -> bool {
  let Expr::Function { body } = combiner else {
    return false;
  };
  let terms: Vec<&Expr> = match body.as_ref() {
    Expr::FunctionCall { name, args } if name == "And" => args.iter().collect(),
    Expr::BinaryOp {
      op: crate::syntax::BinaryOperator::And,
      left,
      right,
    } => vec![left.as_ref(), right.as_ref()],
    _ => return false,
  };
  terms.len() == n
    && terms
      .iter()
      .enumerate()
      .all(|(i, t)| matches!(t, Expr::Slot(k) if *k == i + 1))
}

/// The center and radius of a 3-D `Ball`/`Sphere`, evaluated numerically.
fn try_ball_3d(expr: &Expr) -> Option<([f64; 3], f64)> {
  let Expr::FunctionCall { name, args } = expr else {
    return None;
  };
  if !matches!(name.as_str(), "Ball" | "Sphere") {
    return None;
  }
  let to_f64 = |e: &Expr| -> Option<f64> {
    crate::functions::math_ast::try_eval_to_f64(
      &crate::evaluator::evaluate_expr_to_expr(e).ok()?,
    )
  };
  let center = match args.first() {
    Some(Expr::List(c)) if c.len() == 3 => {
      [to_f64(&c[0])?, to_f64(&c[1])?, to_f64(&c[2])?]
    }
    None => [0.0, 0.0, 0.0],
    _ => return None,
  };
  let radius = match args.get(1) {
    Some(r) => to_f64(r)?,
    None => 1.0,
  };
  Some((center, radius))
}

/// The axis-aligned bounds of a 3-D `Cube[center, edge]` or
/// `Cuboid[min, max]`, evaluated numerically. `None` for any other shape,
/// a non-3-D one, or one whose extent isn't a plain number.
fn try_box_bounds_3d(expr: &Expr) -> Option<[(f64, f64); 3]> {
  let Expr::FunctionCall { name, args } = expr else {
    return None;
  };
  let to_f64 = |e: &Expr| -> Option<f64> {
    crate::functions::math_ast::try_eval_to_f64(
      &crate::evaluator::evaluate_expr_to_expr(e).ok()?,
    )
  };
  match name.as_str() {
    "Cube" => {
      let (center, edge) = platonic_center_edge(args)?;
      if center.len() != 3 {
        return None;
      }
      let c = [
        to_f64(&center[0])?,
        to_f64(&center[1])?,
        to_f64(&center[2])?,
      ];
      let half = to_f64(&edge)? / 2.0;
      Some(std::array::from_fn(|i| (c[i] - half, c[i] + half)))
    }
    "Cuboid" => {
      let p1: Vec<Expr> = match args.first() {
        Some(Expr::List(c)) if c.len() == 3 => c.to_vec(),
        None => vec![Expr::Integer(0); 3],
        _ => return None,
      };
      let p2: Vec<Expr> = match args.get(1) {
        Some(Expr::List(c)) if c.len() == 3 => c.to_vec(),
        None => vec![Expr::Integer(1); 3],
        _ => return None,
      };
      let a = [to_f64(&p1[0])?, to_f64(&p1[1])?, to_f64(&p1[2])?];
      let b = [to_f64(&p2[0])?, to_f64(&p2[1])?, to_f64(&p2[2])?];
      Some(std::array::from_fn(|i| (a[i].min(b[i]), a[i].max(b[i]))))
    }
    _ => None,
  }
}

/// A 3-D `ImplicitRegion[lhs == rhs, {x, y, z}]` that is affine in its
/// variables, as the plane's `(normal, point)`: `normal` from the
/// coefficients of `lhs - rhs` (found by evaluating it at the origin and at
/// each unit vector), `point` any solution of `normal . p = -c0`. Verified
/// affine by checking a fourth point the coefficients alone predict;
/// `None` for anything nonlinear, degenerate, or not a 3-variable equation.
fn try_implicit_plane(expr: &Expr) -> Option<([f64; 3], [f64; 3])> {
  let Expr::FunctionCall { name, args } = expr else {
    return None;
  };
  if name != "ImplicitRegion" || args.len() != 2 {
    return None;
  }
  let Expr::List(vars) = &args[1] else {
    return None;
  };
  if vars.len() != 3 {
    return None;
  }
  let var_names: Vec<String> = vars
    .iter()
    .map(|v| match v {
      Expr::Identifier(s) => Some(s.clone()),
      _ => None,
    })
    .collect::<Option<_>>()?;
  let (lhs, rhs) = match &args[0] {
    // `x + y == 1` parses as a comparison chain, not a plain `Equal[…]`
    // call — `ImplicitRegion` holds its predicate unevaluated, so it never
    // gets the chance to normalize into one.
    Expr::Comparison {
      operands,
      operators,
    } if operands.len() == 2
      && operators.as_slice() == [crate::syntax::ComparisonOp::Equal] =>
    {
      (operands[0].clone(), operands[1].clone())
    }
    Expr::FunctionCall { name, args } if name == "Equal" && args.len() == 2 => {
      (args[0].clone(), args[1].clone())
    }
    _ => return None,
  };
  let diff = call("Subtract", vec![lhs, rhs]);

  let eval_at = |vals: [f64; 3]| -> Option<f64> {
    let val_exprs: Vec<Expr> = vals.iter().map(|v| Expr::Real(*v)).collect();
    let bindings: Vec<(&str, &Expr)> = var_names
      .iter()
      .map(String::as_str)
      .zip(val_exprs.iter())
      .collect();
    let substituted = crate::syntax::substitute_variables(&diff, &bindings);
    crate::functions::math_ast::try_eval_to_f64(
      &crate::evaluator::evaluate_expr_to_expr(&substituted).ok()?,
    )
  };

  let c0 = eval_at([0.0, 0.0, 0.0])?;
  let normal = [
    eval_at([1.0, 0.0, 0.0])? - c0,
    eval_at([0.0, 1.0, 0.0])? - c0,
    eval_at([0.0, 0.0, 1.0])? - c0,
  ];
  if normal.iter().all(|c| c.abs() < 1e-12) {
    return None;
  }
  // Affine sanity check: a linear form at (1,1,1) equals the sum of its
  // three axis samples (minus the doubly-counted constant); anything
  // nonlinear will generally miss this.
  let predicted = c0 + normal[0] + normal[1] + normal[2];
  let actual = eval_at([1.0, 1.0, 1.0])?;
  if (actual - predicted).abs() > 1e-9 * (1.0 + predicted.abs()) {
    return None;
  }

  let point = if normal[0].abs() > 1e-9 {
    [-c0 / normal[0], 0.0, 0.0]
  } else if normal[1].abs() > 1e-9 {
    [0.0, -c0 / normal[1], 0.0]
  } else {
    [0.0, 0.0, -c0 / normal[2]]
  };
  Some((normal, point))
}

/// `Area` of a ball crossed with a box-plane cross-section `poly` (lying in
/// the plane `normal . (p - plane_point) = 0`): the sphere meets the plane
/// in a circle, which is then clipped to the polygon. `None` when the
/// sphere misses the plane entirely.
fn ball_plane_polygon_area(
  center: [f64; 3],
  radius: f64,
  normal: [f64; 3],
  plane_point: [f64; 3],
  poly: &[[f64; 3]],
) -> Option<f64> {
  // Project onto the plane's own 2-D basis (same construction
  // `plane_polygon_in_box` uses, so the polygon and the disk share axes).
  let unit_n = {
    let len =
      (normal[0] * normal[0] + normal[1] * normal[1] + normal[2] * normal[2])
        .sqrt();
    [normal[0] / len, normal[1] / len, normal[2] / len]
  };
  let dot = |p: [f64; 3], q: [f64; 3]| p[0] * q[0] + p[1] * q[1] + p[2] * q[2];
  let cross = |p: [f64; 3], q: [f64; 3]| {
    [
      p[1] * q[2] - p[2] * q[1],
      p[2] * q[0] - p[0] * q[2],
      p[0] * q[1] - p[1] * q[0],
    ]
  };
  let axis = if unit_n[0].abs() <= unit_n[1].abs()
    && unit_n[0].abs() <= unit_n[2].abs()
  {
    [1.0, 0.0, 0.0]
  } else if unit_n[1].abs() <= unit_n[2].abs() {
    [0.0, 1.0, 0.0]
  } else {
    [0.0, 0.0, 1.0]
  };
  let u_raw = cross(unit_n, axis);
  let u_len = dot(u_raw, u_raw).sqrt();
  let e1 = [u_raw[0] / u_len, u_raw[1] / u_len, u_raw[2] / u_len];
  let e2 = cross(unit_n, e1);

  // The sphere-plane cross-section: a circle centered at the projection of
  // the sphere's center onto the plane, or no intersection at all.
  let rel = [
    center[0] - plane_point[0],
    center[1] - plane_point[1],
    center[2] - plane_point[2],
  ];
  let dist = dot(rel, unit_n);
  if dist.abs() > radius {
    return None;
  }
  let circle_radius = (radius * radius - dist * dist).sqrt();
  let foot = [
    center[0] - dist * unit_n[0],
    center[1] - dist * unit_n[1],
    center[2] - dist * unit_n[2],
  ];
  let to_2d = |p: [f64; 3]| {
    let rel = [p[0] - foot[0], p[1] - foot[1], p[2] - foot[2]];
    [dot(rel, e1), dot(rel, e2)]
  };
  let poly_2d: Vec<[f64; 2]> = poly.iter().map(|&p| to_2d(p)).collect();
  Some(crate::functions::plot3d::disk_convex_polygon_area(
    [0.0, 0.0],
    circle_radius,
    &poly_2d,
  ))
}

/// A point given as a coordinate list of 2 or 3 scalars. A nested list is
/// not a point, which is what keeps a three-point path from being read as
/// a single 3-D point.
fn as_polygon_point(expr: &Expr) -> Option<&[Expr]> {
  match expr {
    Expr::List(coords)
      if (coords.len() == 2 || coords.len() == 3)
        && !coords.iter().any(|c| matches!(c, Expr::List(_))) =>
    {
      Some(coords)
    }
    _ => None,
  }
}

/// One closed path: a non-empty run of points, all of the same dimension.
/// Fewer than three of them span no area, which is a case of its own rather
/// than a parse failure — see `compute_area`.
fn as_polygon_path(expr: &Expr) -> Option<Vec<Expr>> {
  let Expr::List(items) = expr else {
    return None;
  };
  if items.is_empty() {
    return None;
  }
  let dims: Vec<usize> = items
    .iter()
    .map(|p| as_polygon_point(p).map(<[Expr]>::len))
    .collect::<Option<_>>()?;
  dims.iter().all(|d| *d == dims[0]).then(|| items.to_vec())
}

/// The paths of a `Polygon` argument: either a single path or a list of
/// them.
fn as_polygon_paths(expr: &Expr) -> Option<Vec<Vec<Expr>>> {
  if let Some(single) = as_polygon_path(expr) {
    return Some(vec![single]);
  }
  let Expr::List(items) = expr else {
    return None;
  };
  if items.is_empty() {
    return None;
  }
  items
    .iter()
    .map(as_polygon_path)
    .collect::<Option<Vec<_>>>()
}

/// Split a `Polygon` argument into its filled paths and its holes.
/// `Polygon[outer -> holes]` cuts the hole boundaries out of the face;
/// the holes may be written as one path or as a list of them.
#[allow(clippy::type_complexity)]
fn polygon_paths(arg: &Expr) -> Option<(Vec<Vec<Expr>>, Vec<Vec<Expr>>)> {
  if let Expr::Rule {
    pattern,
    replacement,
  } = arg
  {
    let outer = as_polygon_paths(pattern)?;
    let holes = as_polygon_paths(replacement)?;
    return Some((outer, holes));
  }
  Some((as_polygon_paths(arg)?, Vec::new()))
}

/// The unsigned area of one closed path: half the magnitude of the summed
/// cross products of consecutive vertices. In the plane that is the
/// Shoelace formula; in space it measures the planar face the path spans.
fn polygon_path_area_expr(path: &[Expr]) -> Expr {
  if path.len() < 3 {
    return Expr::Integer(0);
  }
  let half = call("Rational", vec![Expr::Integer(1), Expr::Integer(2)]);
  let coord = |p: &Expr, i: usize| -> Expr {
    match p {
      Expr::List(c) => c[i].clone(),
      _ => Expr::Integer(0),
    }
  };
  let dim = match &path[0] {
    Expr::List(c) => c.len(),
    _ => 2,
  };
  // The k-th component of the summed cross product, over the coordinate
  // pair (a, b): sum_i (p_i[a] p_{i+1}[b] - p_{i+1}[a] p_i[b]).
  let component = |a: usize, b: usize| -> Expr {
    let mut terms = Vec::new();
    for i in 0..path.len() {
      let j = (i + 1) % path.len();
      terms.push(times(vec![coord(&path[i], a), coord(&path[j], b)]));
      terms.push(times(vec![
        Expr::Integer(-1),
        coord(&path[j], a),
        coord(&path[i], b),
      ]));
    }
    plus(terms)
  };
  let magnitude = if dim == 2 {
    call1("Abs", component(0, 1))
  } else {
    let square = |e: Expr| pow(e, Expr::Integer(2));
    call1(
      "Sqrt",
      plus(vec![
        square(component(1, 2)),
        square(component(2, 0)),
        square(component(0, 1)),
      ]),
    )
  };
  times(vec![half, magnitude])
}

/// The `(outer, hole)` regions of `BooleanRegion[#1 && !#2 &, {outer, hole}]`
/// when the hole's bounding box lies inside the outer region's, so that the
/// difference removes exactly the hole's area.
fn boolean_difference_parts(args: &[Expr]) -> Option<(Expr, Expr)> {
  let [Expr::Function { body }, Expr::List(regions)] = args else {
    return None;
  };
  let expected = call("And", vec![Expr::Slot(1), call1("Not", Expr::Slot(2))]);
  if regions.len() != 2 || expr_to_string(body) != expr_to_string(&expected) {
    return None;
  }
  let bounds = |r: &Expr| -> Option<Vec<(f64, f64)>> {
    let b = crate::evaluator::evaluate_expr_to_expr(&call1(
      "RegionBounds",
      r.clone(),
    ))
    .ok()?;
    let Expr::List(dims) = &b else { return None };
    dims
      .iter()
      .map(|d| match d {
        Expr::List(lh) if lh.len() == 2 => Some((
          crate::functions::graphics::expr_to_f64(&lh[0])?,
          crate::functions::graphics::expr_to_f64(&lh[1])?,
        )),
        _ => None,
      })
      .collect()
  };
  let (outer, hole) = (bounds(&regions[0])?, bounds(&regions[1])?);
  let inside = outer.len() == hole.len()
    && outer
      .iter()
      .zip(hole.iter())
      .all(|(o, h)| h.0 >= o.0 - 1e-12 && h.1 <= o.1 + 1e-12);
  inside.then(|| (regions[0].clone(), regions[1].clone()))
}

/// Compute the centroid of a geometric region.
fn compute_region_centroid(expr: &Expr) -> Result<Expr, InterpreterError> {
  let unevaluated = || Ok(call1("RegionCentroid", expr.clone()));
  match expr {
    Expr::FunctionCall { name, args } => match name.as_str() {
      "StadiumShape" if stadium_parts(args).is_some() => {
        let (p1, p2, _) = stadium_parts(args).unwrap();
        let mid: Vec<Expr> = p1
          .iter()
          .zip(p2.iter())
          .map(|(a, b)| {
            div2(plus(vec![a.clone(), b.clone()]), Expr::Integer(2))
          })
          .collect();
        crate::evaluator::evaluate_expr_to_expr(&Expr::List(mid.into()))
      }
      // Point[{x, y, ...}] — centroid is the point itself; a set of
      // points Point[{p1, p2, ...}] has their mean.
      "Point" if args.len() == 1 => match &args[0] {
        Expr::List(pts)
          if !pts.is_empty()
            && pts.iter().all(|p| matches!(p, Expr::List(_))) =>
        {
          crate::evaluator::evaluate_expr_to_expr(&call1(
            "Mean",
            args[0].clone(),
          ))
        }
        Expr::List(_) => Ok(args[0].clone()),
        _ => unevaluated(),
      },
      // Disk[{x, y}, r] or Disk[] — centroid is the center
      "Disk" => {
        if args.is_empty() {
          // Unit disk centered at origin
          Ok(Expr::List(vec![Expr::Integer(0), Expr::Integer(0)].into()))
        } else {
          // Center is the first argument
          Ok(args[0].clone())
        }
      }
      // Ball[{x, y, z}, r] or Ball[] — centroid is the center; so is a
      // Sphere's (its surface is symmetric about the center).
      "Ball" | "Sphere" => {
        if args.is_empty() {
          Ok(Expr::List(
            vec![Expr::Integer(0), Expr::Integer(0), Expr::Integer(0)].into(),
          ))
        } else {
          Ok(args[0].clone())
        }
      }
      // Circle[{x, y}, r] — centroid is the center
      "Circle" => {
        if args.is_empty() {
          Ok(Expr::List(vec![Expr::Integer(0), Expr::Integer(0)].into()))
        } else {
          Ok(args[0].clone())
        }
      }
      // Annulus[{x, y}, {r1, r2}] — the full ring is symmetric about its
      // center; Annulus[] is centered at the origin. The sector form
      // (three arguments) is not centrally symmetric, so leave it alone.
      "Annulus" => match args.len() {
        0 => Ok(Expr::List(vec![Expr::Integer(0), Expr::Integer(0)].into())),
        2 if matches!(&args[0], Expr::List(c) if c.len() == 2) => {
          Ok(args[0].clone())
        }
        _ => unevaluated(),
      },
      // RegularPolygon[n] / [r, n] / [{r, θ}, n] / [{x, y}, rspec, n] — a
      // regular polygon is symmetric about its center, so that is its
      // centroid whatever the radius or rotation. Only a number that counts
      // no sides or is no length makes it no polygon.
      "RegularPolygon" => {
        let valid_n = |n: &Expr| match n {
          Expr::Integer(k) => *k >= 2,
          _ => crate::functions::math_ast::try_eval_to_f64(n).is_none(),
        };
        let valid_radius = |spec: &Expr| {
          let radius = match spec {
            Expr::List(polar) if polar.len() == 2 => &polar[0],
            _ => spec,
          };
          crate::functions::math_ast::try_eval_to_f64(radius)
            .is_none_or(|r| r > 0.0)
        };
        match args.len() {
          1 | 2
            if valid_n(&args[args.len() - 1])
              && (args.len() == 1 || valid_radius(&args[0])) =>
          {
            Ok(Expr::List(vec![Expr::Integer(0), Expr::Integer(0)].into()))
          }
          3 if valid_n(&args[2])
            && valid_radius(&args[1])
            && matches!(&args[0], Expr::List(c) if c.len() == 2) =>
          {
            Ok(args[0].clone())
          }
          _ => unevaluated(),
        }
      }
      // Ellipsoid[center, {r1, ...}] — centroid is the center (works for any
      // dimension since an ellipsoid is symmetric about its center).
      "Ellipsoid" if args.len() == 2 && matches!(&args[0], Expr::List(_)) => {
        Ok(args[0].clone())
      }
      // Rectangle[{x1, y1}, {x2, y2}] — centroid is midpoint
      // Cuboid — the centroid is the midpoint of its corners.
      "Cuboid" => {
        let half =
          || call("Rational", vec![Expr::Integer(1), Expr::Integer(2)]);
        let (lo, hi): (Vec<Expr>, Option<Vec<Expr>>) =
          match (args.first(), args.get(1)) {
            (None, _) => (vec![Expr::Integer(0); 3], None),
            (Some(Expr::List(p)), None) if !p.is_empty() => {
              (p.iter().cloned().collect(), None)
            }
            (Some(Expr::List(p1)), Some(Expr::List(p2)))
              if p1.len() == p2.len() && !p1.is_empty() =>
            {
              (
                p1.iter().cloned().collect(),
                Some(p2.iter().cloned().collect()),
              )
            }
            _ => return unevaluated(),
          };
        let coords: Vec<Expr> = match hi {
          // Cuboid[] / Cuboid[p]: unit cube, centroid p + 1/2 per axis.
          None => lo.iter().map(|l| plus(vec![l.clone(), half()])).collect(),
          Some(hi) => lo
            .iter()
            .zip(hi.iter())
            .map(|(l, h)| times(vec![half(), plus(vec![l.clone(), h.clone()])]))
            .collect(),
        };
        crate::evaluator::evaluate_expr_to_expr(&Expr::List(coords.into()))
      }
      "Rectangle" => {
        if args.is_empty() {
          // Rectangle[] = Rectangle[{0,0},{1,1}]
          Ok(Expr::List(
            vec![
              call("Rational", vec![Expr::Integer(1), Expr::Integer(2)]),
              call("Rational", vec![Expr::Integer(1), Expr::Integer(2)]),
            ]
            .into(),
          ))
        } else if args.len() == 1 {
          // Rectangle[{x1,y1}] = Rectangle[{x1,y1},{x1+1,y1+1}]
          if let Expr::List(p1) = &args[0]
            && p1.len() == 2
          {
            let cx = plus(vec![
              p1[0].clone(),
              call("Rational", vec![Expr::Integer(1), Expr::Integer(2)]),
            ]);
            let cy = plus(vec![
              p1[1].clone(),
              call("Rational", vec![Expr::Integer(1), Expr::Integer(2)]),
            ]);
            let result = Expr::List(vec![cx, cy].into());
            return crate::evaluator::evaluate_expr_to_expr(&result);
          }
          unevaluated()
        } else if args.len() == 2 {
          if let (Expr::List(p1), Expr::List(p2)) = (&args[0], &args[1])
            && p1.len() == 2
            && p2.len() == 2
          {
            let cx = times(vec![
              call("Rational", vec![Expr::Integer(1), Expr::Integer(2)]),
              plus(vec![p1[0].clone(), p2[0].clone()]),
            ]);
            let cy = times(vec![
              call("Rational", vec![Expr::Integer(1), Expr::Integer(2)]),
              plus(vec![p1[1].clone(), p2[1].clone()]),
            ]);
            let result = Expr::List(vec![cx, cy].into());
            return crate::evaluator::evaluate_expr_to_expr(&result);
          }
          unevaluated()
        } else {
          unevaluated()
        }
      }
      // Triangle[{{x1,y1},{x2,y2},{x3,y3}}] — centroid is average of vertices
      "Triangle" => {
        if args.len() == 1
          && let Expr::List(pts) = &args[0]
          && pts.len() == 3
        {
          return compute_triangle_centroid(pts);
        }
        unevaluated()
      }
      // Torus / FilledTorus — symmetric about the center.
      "Torus" | "FilledTorus" => {
        if let Some((center, _, _)) = torus_parts(args) {
          Ok(Expr::List(center.into()))
        } else {
          unevaluated()
        }
      }
      // Parallelogram[p, {v1, v2}] — centroid is p + (v1 + v2)/2.
      "Parallelogram" => {
        let Some((p, v1, v2)) = parallelogram_parts(args) else {
          return unevaluated();
        };
        let coords: Vec<Expr> = (0..p.len())
          .map(|d| {
            plus(vec![
              p[d].clone(),
              div2(plus(vec![v1[d].clone(), v2[d].clone()]), Expr::Integer(2)),
            ])
          })
          .collect();
        crate::evaluator::evaluate_expr_to_expr(&Expr::List(coords.into()))
      }
      // Parallelepiped[p, {v1, ..., vk}] — centroid is p + (v1 + ... + vk)/2.
      "Parallelepiped" if args.len() == 2 => {
        let (Expr::List(p), Expr::List(vecs)) = (&args[0], &args[1]) else {
          return unevaluated();
        };
        let dim = p.len();
        if dim == 0 || vecs.is_empty() {
          return unevaluated();
        }
        let mut cols: Vec<&[Expr]> = Vec::with_capacity(vecs.len());
        for v in vecs {
          let Expr::List(vc) = v else {
            return unevaluated();
          };
          if vc.len() != dim {
            return unevaluated();
          }
          cols.push(vc);
        }
        let coords: Vec<Expr> = (0..dim)
          .map(|d| {
            let sum: Vec<Expr> = cols.iter().map(|vc| vc[d].clone()).collect();
            plus(vec![p[d].clone(), div2(plus(sum), Expr::Integer(2))])
          })
          .collect();
        crate::evaluator::evaluate_expr_to_expr(&Expr::List(coords.into()))
      }
      // Platonic-solid primitives are centered at their center argument
      // (origin by default; a rotation spec keeps the origin).
      "Cube" | "Hexahedron" | "Octahedron" | "Dodecahedron" | "Icosahedron"
      | "Tetrahedron"
        if platonic_center_edge(args).is_some() =>
      {
        let (center, _) = platonic_center_edge(args).unwrap();
        crate::evaluator::evaluate_expr_to_expr(&Expr::List(center.into()))
      }
      // A SphericalShell is centered at its center argument.
      "SphericalShell" if spherical_shell_radii(args).is_some() => {
        crate::evaluator::evaluate_expr_to_expr(&args[0].clone())
      }
      // An unbounded half-space has no centroid: a list of Indeterminate.
      "HalfSpace" if half_space_parts(args).is_some() => {
        let (normal, _) = half_space_parts(args).unwrap();
        Ok(Expr::List(
          vec![id_expr("Indeterminate"); normal.len()].into(),
        ))
      }
      // DiskSegment — the segment centroid lies on the angular bisector
      // at distance 4 r Sin[Δθ/2]^3 / (3 (Δθ - Sin[Δθ])) from the center
      // (each axis scaled by its semiaxis for the elliptical case).
      "DiskSegment"
        if disk_segment_parts(args).is_some_and(|(.., d)| d > 1e-12) =>
      {
        let (c, rx, ry, th1, th2, _) = disk_segment_parts(args).unwrap();
        let dt = disk_segment_dtheta(&th1, &th2)?;
        let mid = div2(plus(vec![th1, th2]), Expr::Integer(2));
        let half_dt = div2(dt.clone(), Expr::Integer(2));
        // Unit-circle offset 4 Sin[Δθ/2]^3 / (3 (Δθ - Sin[Δθ])).
        let offset = div2(
          times(vec![
            Expr::Integer(4),
            pow(call1("Sin", half_dt), Expr::Integer(3)),
          ]),
          times(vec![
            Expr::Integer(3),
            plus(vec![dt.clone(), neg(call1("Sin", dt))]),
          ]),
        );
        let component = |center: &Expr, semi: &Expr, trig: &str| {
          plus(vec![
            center.clone(),
            times(vec![semi.clone(), offset.clone(), call1(trig, mid.clone())]),
          ])
        };
        crate::evaluator::evaluate_expr_to_expr(&Expr::List(
          vec![component(&c[0], &rx, "Cos"), component(&c[1], &ry, "Sin")]
            .into(),
        ))
      }
      // A CapsuleShape is centered at the midpoint of its axis.
      "CapsuleShape" if capsule_height_sq_radius(args).is_some() => {
        crate::evaluator::evaluate_expr_to_expr(&call1("Mean", args[0].clone()))
      }
      // Cylinder is centered at the midpoint of its axis; a Cone's centroid
      // lies one quarter of the way from the base p1 toward the apex p2,
      // i.e. (3 p1 + p2)/4. The default axis is {{0,0,-1},{0,0,1}}.
      "Cone" | "Cylinder" => {
        let (p1, p2) = match args.first() {
          Some(Expr::List(p)) if p.len() == 2 => (p[0].clone(), p[1].clone()),
          None => (pt3i(0, 0, -1), pt3i(0, 0, 1)),
          _ => return unevaluated(),
        };
        let centroid = if name == "Cylinder" {
          div2(plus(vec![p1, p2]), Expr::Integer(2))
        } else {
          div2(
            plus(vec![times(vec![Expr::Integer(3), p1]), p2]),
            Expr::Integer(4),
          )
        };
        crate::evaluator::evaluate_expr_to_expr(&centroid)
      }
      // Tetrahedron / Simplex — the centroid is the mean of the vertices.
      "Tetrahedron" | "Simplex" => {
        // Simplex[n]: the standard n-simplex has vertices {0, e1, …, en}, so
        // its centroid is the mean {1/(n+1), …, 1/(n+1)} (n coordinates).
        if name == "Simplex"
          && args.len() == 1
          && let Expr::Integer(n) = &args[0]
          && *n >= 1
        {
          crate::evaluator::reserve_nested_array(&[
            usize::try_from(*n).unwrap_or(usize::MAX)
          ])?;
          let coord = crate::functions::math_ast::make_rational(1, *n + 1);
          return Ok(Expr::List(vec![coord; *n as usize].into()));
        }
        if args.len() == 1
          && let Expr::List(pts) = &args[0]
          && pts.len() >= 2
          && pts.iter().all(|p| matches!(p, Expr::List(_)))
        {
          let mean = call1("Mean", args[0].clone());
          return crate::evaluator::evaluate_expr_to_expr(&mean);
        }
        unevaluated()
      }
      // Prism / Pyramid region primitives.
      "Prism" => {
        if let Some(pts) = prism_pts(args)
          && let Some(result) = prism_centroid(&pts)
        {
          return result;
        }
        unevaluated()
      }
      "Pyramid" => {
        if let Some(pts) = pyramid_pts(args)
          && let Some(result) = pyramid_centroid(&pts)
        {
          return result;
        }
        unevaluated()
      }
      // Polygon[{{x1,y1},{x2,y2},...}] — centroid via shoelace-derived formula
      "Polygon" => {
        if args.len() == 1
          && let Expr::List(pts) = &args[0]
          && pts.len() >= 3
        {
          return compute_polygon_centroid(pts);
        }
        unevaluated()
      }
      // Region difference `A && !B`, with B lying inside A: the centroid is
      // the area-weighted difference of the two centroids.
      "BooleanRegion" if boolean_difference_parts(args).is_some() => {
        let (outer, hole) = boolean_difference_parts(args).unwrap();
        let eval = crate::evaluator::evaluate_expr_to_expr;
        let area = |r: &Expr| eval(&call1("RegionMeasure", r.clone()));
        let centroid = |r: &Expr| eval(&call1("RegionCentroid", r.clone()));
        let (a1, a2) = (area(&outer)?, area(&hole)?);
        let (c1, c2) = (centroid(&outer)?, centroid(&hole)?);
        match (&c1, &c2) {
          (Expr::List(c1), Expr::List(c2)) if c1.len() == c2.len() => {
            let coords: Vec<Expr> = c1
              .iter()
              .zip(c2.iter())
              // Left as the quotient it is, the way wolframscript prints it:
              // `-1/32*Pi/(4 - Pi/16)`.
              .map(|(p, q)| {
                div2(
                  plus(vec![
                    times(vec![a1.clone(), p.clone()]),
                    times(vec![Expr::Integer(-1), a2.clone(), q.clone()]),
                  ]),
                  plus(vec![a1.clone(), neg(a2.clone())]),
                )
              })
              .collect();
            eval(&Expr::List(coords.into()))
          }
          _ => unevaluated(),
        }
      }
      // Line[{{x1,y1},{x2,y2},...}] — centroid is weighted average by segment length
      "Line" => {
        if args.len() == 1
          && let Expr::List(pts) = &args[0]
          && pts.len() >= 2
        {
          return compute_line_centroid(pts);
        }
        unevaluated()
      }
      _ => unevaluated(),
    },
    _ => unevaluated(),
  }
}

/// Compute centroid of a triangle: average of the 3 vertices.
fn compute_triangle_centroid(pts: &[Expr]) -> Result<Expr, InterpreterError> {
  // Get the dimension from the first point
  let coords: Vec<&crate::ExprList> = pts
    .iter()
    .filter_map(|p| {
      if let Expr::List(xy) = p {
        Some(xy)
      } else {
        None
      }
    })
    .collect();
  if coords.len() != 3 {
    return Ok(call(
      "RegionCentroid",
      vec![call1("Triangle", Expr::List(pts.to_vec().into()))],
    ));
  }
  let dim = coords[0].len();
  if !coords.iter().all(|c| c.len() == dim) {
    return Ok(call(
      "RegionCentroid",
      vec![call1("Triangle", Expr::List(pts.to_vec().into()))],
    ));
  }
  let mut result = Vec::new();
  for d in 0..dim {
    let avg = times(vec![
      call("Rational", vec![Expr::Integer(1), Expr::Integer(3)]),
      plus(vec![
        coords[0][d].clone(),
        coords[1][d].clone(),
        coords[2][d].clone(),
      ]),
    ]);
    result.push(avg);
  }
  crate::evaluator::evaluate_expr_to_expr(&Expr::List(result.into()))
}

/// Compute centroid of a polygon using the standard formula:
/// Cx = 1/(6A) * sum((xi + xi+1)(xi*yi+1 - xi+1*yi))
/// Cy = 1/(6A) * sum((yi + yi+1)(xi*yi+1 - xi+1*yi))
/// where A is the signed area from the shoelace formula.
fn compute_polygon_centroid(pts: &[Expr]) -> Result<Expr, InterpreterError> {
  let unevaluated = || {
    Ok(call(
      "RegionCentroid",
      vec![call1("Polygon", Expr::List(pts.to_vec().into()))],
    ))
  };

  let coords: Vec<(&Expr, &Expr)> = pts
    .iter()
    .filter_map(|p| {
      if let Expr::List(xy) = p
        && xy.len() == 2
      {
        return Some((&xy[0], &xy[1]));
      }
      None
    })
    .collect();

  if coords.len() != pts.len() {
    return unevaluated();
  }

  let n = coords.len();

  // Build signed area: 2A = sum(xi*yi+1 - xi+1*yi)
  let mut area_terms = Vec::new();
  let mut cx_terms = Vec::new();
  let mut cy_terms = Vec::new();

  for i in 0..n {
    let j = (i + 1) % n;
    // cross = xi*yj - xj*yi
    let cross = plus(vec![
      times(vec![coords[i].0.clone(), coords[j].1.clone()]),
      times(vec![
        Expr::Integer(-1),
        coords[j].0.clone(),
        coords[i].1.clone(),
      ]),
    ]);

    area_terms.push(cross.clone());

    // (xi + xj) * cross
    cx_terms.push(times(vec![
      plus(vec![coords[i].0.clone(), coords[j].0.clone()]),
      cross.clone(),
    ]));

    // (yi + yj) * cross
    cy_terms.push(times(vec![
      plus(vec![coords[i].1.clone(), coords[j].1.clone()]),
      cross,
    ]));
  }

  // signed_area_2 = sum of area_terms
  let signed_area_2 = plus(area_terms);

  // 1/(6A) = 1/(3 * signed_area_2)
  let inv_6a = pow(
    times(vec![Expr::Integer(3), signed_area_2]),
    Expr::Integer(-1),
  );

  let cx = times(vec![inv_6a.clone(), plus(cx_terms)]);
  let cy = times(vec![inv_6a, plus(cy_terms)]);

  crate::evaluator::evaluate_expr_to_expr(&Expr::List(vec![cx, cy].into()))
}

/// Compute centroid of a line (polyline): weighted average of segment midpoints.
fn compute_line_centroid(pts: &[Expr]) -> Result<Expr, InterpreterError> {
  let unevaluated = || {
    Ok(call(
      "RegionCentroid",
      vec![call1("Line", Expr::List(pts.to_vec().into()))],
    ))
  };

  // Extract coordinates
  let coords: Vec<&crate::ExprList> = pts
    .iter()
    .filter_map(|p| {
      if let Expr::List(xy) = p {
        Some(xy)
      } else {
        None
      }
    })
    .collect();

  if coords.len() != pts.len() || coords.is_empty() {
    return unevaluated();
  }

  let dim = coords[0].len();
  if !coords.iter().all(|c| c.len() == dim) {
    return unevaluated();
  }

  // For a 2-point line, centroid is simply the midpoint
  if coords.len() == 2 {
    let mut result = Vec::new();
    for d in 0..dim {
      result.push(times(vec![
        call("Rational", vec![Expr::Integer(1), Expr::Integer(2)]),
        plus(vec![coords[0][d].clone(), coords[1][d].clone()]),
      ]));
    }
    return crate::evaluator::evaluate_expr_to_expr(&Expr::List(result.into()));
  }

  // For multi-segment lines, weight midpoints by segment length
  // Build symbolic expressions for: sum(length_i * midpoint_i) / sum(length_i)
  let mut length_terms = Vec::new();
  let mut weighted_midpoints: Vec<Vec<Expr>> = vec![Vec::new(); dim];

  for i in 0..coords.len() - 1 {
    let j = i + 1;
    // length = Sqrt[sum of (xj_d - xi_d)^2]
    let mut sq_terms = Vec::new();
    for d in 0..dim {
      sq_terms.push(pow(
        plus(vec![coords[j][d].clone(), neg(coords[i][d].clone())]),
        Expr::Integer(2),
      ));
    }
    let seg_length = make_sqrt(plus(sq_terms));

    length_terms.push(seg_length.clone());

    for d in 0..dim {
      // midpoint_d * length
      let mid = times(vec![
        call("Rational", vec![Expr::Integer(1), Expr::Integer(2)]),
        plus(vec![coords[i][d].clone(), coords[j][d].clone()]),
        seg_length.clone(),
      ]);
      weighted_midpoints[d].push(mid);
    }
  }

  let total_length = plus(length_terms);

  let mut result = Vec::new();
  for d in 0..dim {
    result.push(times(vec![
      pow(total_length.clone(), Expr::Integer(-1)),
      plus(weighted_midpoints[d].clone()),
    ]));
  }

  crate::evaluator::evaluate_expr_to_expr(&Expr::List(result.into()))
}

// ─── FindSequenceFunction ──────────────────────────────────────────────

/// Find a formula for an integer sequence.
/// Tries: polynomial fit, exponential fit, factorial detection.
fn find_sequence_function(
  data_expr: &Expr,
  var_expr: &Expr,
) -> Result<Expr, InterpreterError> {
  let unevaluated_call = || {
    call(
      "FindSequenceFunction",
      vec![data_expr.clone(), var_expr.clone()],
    )
  };
  let items = match data_expr {
    Expr::List(items) if items.len() >= 2 => items,
    Expr::List(_) => return Ok(unevaluated_call()),
    other => {
      crate::emit_message(&crate::syntax::format_message_with_expr(
        "FindSequenceFunction::list: List expected at position 1 in ",
        &call(
          "FindSequenceFunction",
          vec![other.clone(), var_expr.clone()],
        ),
        ".",
      ));
      return Ok(unevaluated_call());
    }
  };

  // A value in place of the variable gives the term there.
  let var_name = match var_expr {
    Expr::Identifier(name) => name.clone(),
    value => {
      let var = "\u{f3a7}fsfterm";
      let formula = find_sequence_function(data_expr, &id_expr(var))?;
      if matches!(&formula, Expr::FunctionCall { name, .. }
        if name == "FindSequenceFunction")
      {
        return Ok(unevaluated_call());
      }
      return crate::evaluator::evaluate_expr_to_expr(
        &crate::syntax::substitute_variable(&formula, var, value),
      );
    }
  };
  let var = Expr::Identifier(var_name.clone());

  // Two terms, whatever they are, and three in arithmetic progression are
  // continued linearly, in the form `a1 + d (n - 1)`.
  let linear = |first: &Expr, step: Expr| {
    crate::evaluator::evaluate_expr_to_expr(&call(
      "Plus",
      vec![
        first.clone(),
        call(
          "Times",
          vec![step, call("Plus", vec![Expr::Integer(-1), var.clone()])],
        ),
      ],
    ))
  };
  if items.len() == 2 && !items.iter().any(|i| matches!(i, Expr::List(_))) {
    let step = call(
      "Plus",
      vec![
        items[1].clone(),
        call("Times", vec![Expr::Integer(-1), items[0].clone()]),
      ],
    );
    return linear(&items[0], step);
  }

  // Convert items to rational numbers (as i128 numerator/denominator pairs)
  let Some(vals) = items
    .iter()
    .map(expr_to_rational)
    .collect::<Option<Vec<(i128, i128)>>>()
  else {
    return Ok(unevaluated_call());
  };

  if vals.len() == 3 {
    let d = rat_sub(vals[1], vals[0]);
    if rat_sub(vals[2], vals[1]) == d {
      return linear(&items[0], rational_to_expr(d.0, d.1));
    }
  }

  // Try factorial: a(n) = n!
  if try_factorial(&vals) {
    return Ok(call1("Factorial", var));
  }

  // A geometric sequence continues as `a1 r^(n - 1)`; from four terms on,
  // a negative ratio's sign is split off as `(-1)^n`.
  if let Some(ratio) = try_exponential(&vals) {
    let n_minus_1 = call("Plus", vec![Expr::Integer(-1), var.clone()]);
    let term = if ratio.0 < 0 && vals.len() >= 4 {
      call(
        "Times",
        vec![
          Expr::Integer(-1),
          items[0].clone(),
          pow(Expr::Integer(-1), var),
          pow(rational_to_expr(-ratio.0, ratio.1), n_minus_1),
        ],
      )
    } else {
      call(
        "Times",
        vec![
          items[0].clone(),
          pow(rational_to_expr(ratio.0, ratio.1), n_minus_1),
        ],
      )
    };
    return crate::evaluator::evaluate_expr_to_expr(&term);
  }

  // Try polynomial via finite differences
  if let Some(expr) = try_polynomial(&vals, &var_name) {
    return sequence_polynomial_form(expr, &var_name);
  }

  // If nothing works, return unevaluated
  Ok(unevaluated_call())
}

/// A polynomial with fractions is written over their common denominator, in
/// factors for binomial coefficients and pentagonal numbers:
/// `(n (1 + n))/2` and `(n (-1 + 3 n))/2`, but `(n + 3 n^2)/2`.
fn sequence_polynomial_form(
  polynomial: Expr,
  var: &str,
) -> Result<Expr, InterpreterError> {
  let call1 = |head: &str, e: &Expr| {
    crate::evaluator::evaluate_function_call_ast(head, std::slice::from_ref(e))
  };
  let together = call1("Together", &polynomial)?;
  let denominator = call1("Denominator", &together)?;
  if matches!(denominator, Expr::Integer(1)) {
    return Ok(polynomial);
  }
  let numerator = call1("Numerator", &together)?;
  let coefficients = |e: &Expr| -> Result<Vec<Expr>, InterpreterError> {
    match &crate::evaluator::evaluate_function_call_ast(
      "CoefficientList",
      &[e.clone(), id_expr(var)],
    )? {
      Expr::List(c) => Ok(c.to_vec()),
      _ => Ok(Vec::new()),
    }
  };
  let whole = coefficients(&numerator)?;
  if !matches!(whole.last(), Some(Expr::Integer(1..))) {
    return Ok(together);
  }
  let factored = call1("Factor", &numerator)?;
  let mut roots = Vec::new();
  for factor in
    crate::functions::polynomial_ast::collect_multiplicative_factors(&factored)
  {
    if let [Expr::Integer(c), Expr::Integer(1)] = &coefficients(&factor)?[..] {
      roots.push(-c);
    } else {
      roots.clear();
      break;
    }
  }
  roots.sort_unstable();
  let falling = roots.len() + 1 == whole.len()
    && roots.windows(2).all(|pair| pair[1] == pair[0] + 1);
  let pentagonal = matches!(
    &whole[..],
    [Expr::Integer(0), Expr::Integer(-1), Expr::Integer(3)]
  );
  if falling || pentagonal {
    crate::evaluator::evaluate_expr_to_expr(&div2(factored, denominator))
  } else {
    Ok(together)
  }
}

/// Convert a rational (n, d) back to an Expr.
fn rational_to_expr(n: i128, d: i128) -> Expr {
  crate::functions::math_ast::make_rational(n, d)
}

/// Rational arithmetic helpers
fn rat_add(a: (i128, i128), b: (i128, i128)) -> (i128, i128) {
  rat_reduce(a.0 * b.1 + b.0 * a.1, a.1 * b.1)
}

fn rat_sub(a: (i128, i128), b: (i128, i128)) -> (i128, i128) {
  rat_reduce(a.0 * b.1 - b.0 * a.1, a.1 * b.1)
}

fn rat_mul(a: (i128, i128), b: (i128, i128)) -> (i128, i128) {
  rat_reduce(a.0 * b.0, a.1 * b.1)
}

fn rat_div(a: (i128, i128), b: (i128, i128)) -> Option<(i128, i128)> {
  if b.0 == 0 {
    return None;
  }
  Some(rat_reduce(a.0 * b.1, a.1 * b.0))
}

/// An exact rational over big integers, kept reduced with a positive
/// denominator. The geometry solvers below need it: the numerators and
/// denominators of a circumcenter grow fast enough that `i128` arithmetic
/// overflows (and panics) on inputs with large coordinates.
#[derive(Clone, PartialEq, Eq)]
struct BigRat {
  num: BigInt,
  den: BigInt,
}

impl BigRat {
  fn new(num: BigInt, den: BigInt) -> Self {
    use num_traits::Zero;
    if den.is_zero() {
      return Self {
        num: BigInt::zero(),
        den: BigInt::from(1),
      };
    }
    // Euclid's algorithm; num-integer is not a dependency.
    let mut a = if num < BigInt::zero() {
      -num.clone()
    } else {
      num.clone()
    };
    let mut b = if den < BigInt::zero() {
      -den.clone()
    } else {
      den.clone()
    };
    while !b.is_zero() {
      let r = &a % &b;
      a = b;
      b = r;
    }
    let g = if a.is_zero() { BigInt::from(1) } else { a };
    let sign = if den < BigInt::zero() { -1 } else { 1 };
    Self {
      num: num * sign / &g,
      den: den * sign / &g,
    }
  }

  fn zero() -> Self {
    Self {
      num: BigInt::from(0),
      den: BigInt::from(1),
    }
  }

  fn from_pair((n, d): (i128, i128)) -> Self {
    Self::new(BigInt::from(n), BigInt::from(d))
  }

  fn is_zero(&self) -> bool {
    use num_traits::Zero;
    self.num.is_zero()
  }

  fn add(&self, o: &Self) -> Self {
    Self::new(&self.num * &o.den + &o.num * &self.den, &self.den * &o.den)
  }

  fn sub(&self, o: &Self) -> Self {
    Self::new(&self.num * &o.den - &o.num * &self.den, &self.den * &o.den)
  }

  fn mul(&self, o: &Self) -> Self {
    Self::new(&self.num * &o.num, &self.den * &o.den)
  }

  fn div(&self, o: &Self) -> Option<Self> {
    if o.is_zero() {
      return None;
    }
    Some(Self::new(&self.num * &o.den, &self.den * &o.num))
  }

  /// The corresponding Woxi number: an integer when the denominator is 1,
  /// otherwise the reduced rational (built by evaluating `n/d`, which keeps
  /// big numerators and denominators exact).
  fn to_expr(&self) -> Result<Expr, InterpreterError> {
    let int = |v: &BigInt| match i128::try_from(v.clone()) {
      Ok(i) => Expr::Integer(i),
      Err(_) => Expr::BigInteger(v.clone()),
    };
    if self.den == BigInt::from(1) {
      return Ok(int(&self.num));
    }
    crate::evaluator::evaluate_expr_to_expr(&div(
      int(&self.num),
      int(&self.den),
    ))
  }
}

/// Gauss-Jordan solve of a small exact system. `None` when singular.
fn solve_bigrat_system(
  mut a: Vec<Vec<BigRat>>,
  b: &[BigRat],
) -> Option<Vec<BigRat>> {
  let n = a.len();
  for (i, row) in a.iter_mut().enumerate() {
    row.push(b[i].clone());
  }
  for col in 0..n {
    let pivot_row = (col..n).find(|&r| !a[r][col].is_zero())?;
    a.swap(col, pivot_row);
    let pivot = a[col][col].clone();
    for j in col..=n {
      a[col][j] = a[col][j].div(&pivot)?;
    }
    for r in 0..n {
      if r == col {
        continue;
      }
      let factor = a[r][col].clone();
      if factor.is_zero() {
        continue;
      }
      for j in col..=n {
        let term = factor.mul(&a[col][j]);
        a[r][j] = a[r][j].sub(&term);
      }
    }
  }
  Some((0..n).map(|i| a[i][n].clone()).collect())
}

/// Check if the sequence is n! (starting from n=1)
fn try_factorial(vals: &[(i128, i128)]) -> bool {
  let mut fact: i128 = 1;
  for (i, val) in vals.iter().enumerate() {
    fact *= (i + 1) as i128;
    if val.1 != 1 || val.0 != fact {
      return false;
    }
  }
  true
}

/// The common ratio of a geometric sequence (other than 1), if it is one.
fn try_exponential(vals: &[(i128, i128)]) -> Option<(i128, i128)> {
  if vals.len() < 2 {
    return None;
  }
  // Check constant ratio between consecutive terms
  let ratio = rat_div(vals[1], vals[0])?;
  // ratio must not be 1 (that would be constant, handled by polynomial)
  if ratio == (1, 1) {
    return None;
  }
  // Verify all consecutive ratios are the same
  for i in 2..vals.len() {
    let r = rat_div(vals[i], vals[i - 1])?;
    if r != ratio {
      return None;
    }
  }
  Some(ratio)
}

/// Try to fit a polynomial using finite differences method.
/// The sequence is assumed to be indexed starting at n=1.
fn try_polynomial(vals: &[(i128, i128)], var_name: &str) -> Option<Expr> {
  let n = vals.len();

  // Build the difference table
  // diffs[k] = k-th order forward differences at position 0
  let mut current: Vec<(i128, i128)> = vals.to_vec();
  let mut diffs: Vec<(i128, i128)> = vec![current[0]]; // 0th diff = first value

  for _order in 1..n {
    let mut next = Vec::with_capacity(current.len() - 1);
    for j in 0..current.len() - 1 {
      next.push(rat_sub(current[j + 1], current[j]));
    }
    diffs.push(next[0]);
    current = next;
    if current.is_empty() {
      break;
    }
  }

  // Find the degree: the last non-zero difference
  let mut degree = diffs.len() - 1;
  while degree > 0 && diffs[degree] == (0, 1) {
    degree -= 1;
  }
  // A polynomial is only believed when one more term confirms it: three
  // terms do not make a quadratic (`{1, 4, 9}`), nor four alternating ones
  // a cubic.
  if degree + 2 > n {
    return None;
  }

  // Verify: all differences of order > degree should be zero
  // (this is already guaranteed by the finite difference method for polynomial sequences)

  // Construct the Newton forward difference formula:
  // p(n) = sum_{k=0}^{degree} diffs[k] * C(n-1, k)
  // where C(n-1, k) = (n-1)(n-2)...(n-k) / k!
  // Note: our sequence is 1-indexed, so we use (n-1) in place of x in the formula

  // Build symbolic expression
  let var = id_expr(var_name);
  let mut terms: Vec<Expr> = Vec::new();

  for k in 0..=degree {
    if diffs[k] == (0, 1) {
      continue;
    }

    // Build C(n-1, k) = product_{j=0}^{k-1} (n - 1 - j) / k!
    if k == 0 {
      terms.push(rational_to_expr(diffs[k].0, diffs[k].1));
    } else {
      // Compute coefficient: diffs[k] / k!
      let factorial = factorial_small(k)?;
      let coeff = rat_div(diffs[k], (factorial, 1))?;

      // Build product (n-1)(n-2)...(n-k) as a polynomial
      // Expand symbolically: multiply (n - j) for j = 1..k
      // Start with [1] (constant polynomial), multiply by (n - j) each time
      // Polynomial coefficients: poly[i] = coefficient of n^i
      let mut poly: Vec<(i128, i128)> = vec![(1, 1)]; // start with 1
      for j in 1..=k {
        // Multiply poly by (n - j)
        let j_val = j as i128;
        let mut new_poly = vec![(0, 1); poly.len() + 1];
        for (i, &p) in poly.iter().enumerate() {
          // p * n term -> goes to i+1
          new_poly[i + 1] = rat_add(new_poly[i + 1], p);
          // p * (-j) term -> goes to i
          new_poly[i] = rat_sub(new_poly[i], rat_mul(p, (j_val, 1)));
        }
        poly = new_poly;
      }

      // Multiply polynomial coefficients by coeff
      for p in &mut poly {
        *p = rat_mul(*p, coeff);
      }

      // Add each term: poly[i] * n^i
      for (i, &c) in poly.iter().enumerate() {
        if c == (0, 1) {
          continue;
        }
        let c_expr = rational_to_expr(c.0, c.1);
        if i == 0 {
          terms.push(c_expr);
        } else {
          let n_power = if i == 1 {
            var.clone()
          } else {
            pow(var.clone(), Expr::Integer(i as i128))
          };
          if c == (1, 1) {
            terms.push(n_power);
          } else {
            terms.push(times(vec![c_expr, n_power]));
          }
        }
      }
    }
  }

  if terms.is_empty() {
    return Some(Expr::Integer(0));
  }

  // Combine terms with Plus, then simplify via evaluation
  let expr = if terms.len() == 1 {
    terms.into_iter().next().unwrap()
  } else {
    plus(terms)
  };

  // Evaluate to simplify
  let simplified = crate::evaluator::evaluate_expr_to_expr(&expr).ok()?;

  // Verify: check that the formula produces the correct values
  for (i, val) in vals.iter().enumerate() {
    let n_val = Expr::Integer((i + 1) as i128);
    let substituted =
      crate::syntax::substitute_variable(&simplified, var_name, &n_val);
    let result = crate::evaluator::evaluate_expr_to_expr(&substituted).ok()?;
    let result_rat = expr_to_rational(&result)?;
    if result_rat != *val {
      return None;
    }
  }

  Some(simplified)
}

/// Compute the arc length of a 1D curve.
/// ArcLength works for Circle and Line. Other regions return Undefined.
/// ArcLength[curve, {t, a, b}] — arc length of a curve parameterized by `t`.
///   • parametric: curve = {f1(t), …, fk(t)} → ∫ Sqrt[Σ fi'(t)²] dt
///   • scalar: curve = f(t) (the graph {t, f(t)}) → ∫ Sqrt[1 + f'(t)²] dt
/// over the range [a, b]. Returns the unevaluated arc-length integral if
/// Woxi's Integrate cannot close it.
fn compute_arc_length_curve(
  curve: &Expr,
  iter: &Expr,
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  let unevaluated = || Ok(unevaluated("ArcLength", args));
  // The iterator must be {t, a, b} with `t` a symbol.
  let Expr::List(spec) = iter else {
    return unevaluated();
  };
  if spec.len() != 3 || !matches!(&spec[0], Expr::Identifier(_)) {
    return unevaluated();
  }
  // The length does not depend on the direction: a range written backward is
  // the forward one, unless the integral stays.
  if let (Some(from), Some(to)) = (
    crate::functions::math_ast::try_eval_to_f64(&spec[1]),
    crate::functions::math_ast::try_eval_to_f64(&spec[2]),
  ) && from > to
  {
    let forward = Expr::List(
      vec![spec[0].clone(), spec[2].clone(), spec[1].clone()].into(),
    );
    let mut swapped = args.to_vec();
    swapped[1] = forward.clone();
    let length = compute_arc_length_curve(curve, &forward, &swapped)?;
    return Ok(match &length {
      Expr::FunctionCall { name, args: own }
        if name == "Integrate" && own.len() == 2 =>
      {
        times2(
          Expr::Integer(-1),
          call("Integrate", vec![own[0].clone(), iter.clone()]),
        )
      }
      _ => length,
    });
  }
  let t = &spec[0];
  // Evaluate each derivative to a concrete expression BEFORE squaring. Squaring
  // a still-unevaluated `D[…]` whose value is `-g(t)` mis-signs the result
  // (Power over a freshly-reduced Times[-1, …] base), whereas squaring the
  // already-evaluated derivative is correct.
  let deriv = |f: &Expr| -> Result<Expr, InterpreterError> {
    evaluate_expr_to_expr(&call("D", vec![f.clone(), t.clone()]))
  };
  let square = |e: Expr| pow(e, Expr::Integer(2));
  let chart = match args.get(2) {
    Some(Expr::String(c)) => c.as_str(),
    _ => "Cartesian",
  };
  let sum_of_squares = match curve {
    // Orthogonal coordinates: speed² = Σ hᵢ² qᵢ'², with the scale factors
    // h = {1, r} (polar), {1, r, 1} (cylindrical), {1, r, r Sin[θ]}
    // (spherical).
    Expr::List(comps) if !comps.is_empty() && chart != "Cartesian" => {
      let dims_ok = match chart {
        "Polar" => comps.len() == 2,
        _ => comps.len() == 3,
      };
      if !dims_ok {
        return unevaluated();
      }
      if crate::functions::linear_algebra_ast::is_outside_chart(chart, comps) {
        crate::emit_message(&crate::syntax::format_message_slots(
          "ArcLength::bdpt: Evaluation point {} is incompatible with the \
           coordinate assumptions of the specified coordinate chart.",
          &[curve],
        ));
        return unevaluated();
      }
      let r = comps[0].clone();
      let mut terms = Vec::with_capacity(comps.len());
      for (i, c) in comps.iter().enumerate() {
        let d2 = square(deriv(c)?);
        terms.push(match (chart, i) {
          (_, 0) | ("Cylindrical", 2) => d2,
          ("Spherical", 2) => times(vec![
            square(r.clone()),
            square(call1("Sin", comps[1].clone())),
            d2,
          ]),
          _ => times(vec![square(r.clone()), d2]),
        });
      }
      plus(terms)
    }
    Expr::List(comps) if !comps.is_empty() => {
      let mut terms = Vec::with_capacity(comps.len());
      for c in comps {
        terms.push(square(deriv(c)?));
      }
      plus(terms)
    }
    _ if chart != "Cartesian" => return unevaluated(),
    // Scalar function f(t): the graph {t, f(t)} has speed Sqrt[1 + f'(t)^2].
    scalar => plus(vec![Expr::Integer(1), square(deriv(scalar)?)]),
  };
  // Simplify the speed first: Woxi's Integrate does not apply the Pythagorean
  // identity on its own, so e.g. Sqrt[Cos[t]^2 + Sin[t]^2] must collapse to 1
  // before integration.
  // The parameter runs over the real interval [a, b].
  let range = Expr::Comparison {
    operands: vec![spec[1].clone(), t.clone(), spec[2].clone()],
    operators: vec![ComparisonOp::LessEqual, ComparisonOp::LessEqual],
  };
  // Inexact input (a machine-real bound or coefficient) asks for a numeric
  // answer: integrate the speed numerically between numeric bounds instead
  // of searching for a closed form first.
  let numeric_bounds = spec[1..]
    .iter()
    .all(|e| crate::functions::math_ast::try_eval_to_f64(e).is_some());
  if numeric_bounds
    && (crate::syntax::contains_inexact(curve)
      || crate::syntax::contains_inexact(iter))
  {
    let speed = evaluate_expr_to_expr(&make_sqrt(sum_of_squares.clone()))?;
    if let Ok(value) = crate::evaluator::evaluate_function_call_ast(
      "NIntegrate",
      &[speed, iter.clone()],
    ) && !matches!(&value, Expr::FunctionCall { name, .. } if name == "NIntegrate")
    {
      return Ok(value);
    }
  }
  let integrand = call("Simplify", vec![make_sqrt(sum_of_squares), range]);
  let integral = call("Integrate", vec![integrand, iter.clone()]);
  // Without a closed form, wolframscript answers with the arc-length
  // integral itself: `Integrate[Sqrt[1 + 9*t^4*Cos[t^3]^2], {t, 0, 1}]`.
  evaluate_expr_to_expr(&integral)
}

/// The measure of the region a map `{x1[t1, …, tk], …, xn[…]}` (n ≥ k)
/// parametrizes over the box of its iterators `{ti, ai, bi}`: the integral
/// of the volume element `Sqrt[Det[Transpose[J] . J]]` of its Jacobian J,
/// which is `Abs[Det[J]]` when n == k. The element is simplified under the
/// iterator ranges first, so that `Sqrt[Sin[v]^2]` on `0 <= v <= Pi` is
/// `Sin[v]`. Unevaluated when the integral has no closed form and its
/// bounds are not numeric.
fn compute_parametric_measure(
  head: &str,
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  let unevaluated = || Ok(unevaluated(head, args));
  let Expr::List(map) = &args[0] else {
    return unevaluated();
  };
  let iters = &args[1..];
  let mut params = Vec::with_capacity(iters.len());
  let mut ranges = Vec::with_capacity(iters.len());
  for iter in iters {
    let Expr::List(spec) = iter else {
      return unevaluated();
    };
    let [t @ Expr::Identifier(_), a, b] = spec.as_slice() else {
      return unevaluated();
    };
    params.push(t.clone());
    ranges.push(Expr::Comparison {
      operands: vec![a.clone(), t.clone(), b.clone()],
      operators: vec![ComparisonOp::LessEqual, ComparisonOp::LessEqual],
    });
  }
  if map.len() < params.len() {
    return unevaluated();
  }
  let jacobian = Expr::List(
    map
      .iter()
      .map(|component| {
        Ok(Expr::List(
          params
            .iter()
            .map(|t| {
              evaluate_expr_to_expr(&call(
                "D",
                vec![component.clone(), t.clone()],
              ))
            })
            .collect::<Result<Vec<_>, InterpreterError>>()?
            .into(),
        ))
      })
      .collect::<Result<Vec<_>, InterpreterError>>()?
      .into(),
  );
  let element = if map.len() == params.len() {
    call1(
      "Abs",
      evaluate_expr_to_expr(&call1("Simplify", call1("Det", jacobian)))?,
    )
  } else {
    let gram = call1(
      "Det",
      call("Dot", vec![call1("Transpose", jacobian.clone()), jacobian]),
    );
    let gram = evaluate_expr_to_expr(&call1("Simplify", gram))?;
    // A perfect square's root is the absolute value of its base.
    match &gram {
      Expr::BinaryOp {
        op: BinaryOperator::Power,
        left,
        right,
      } if matches!(right.as_ref(), Expr::Integer(2)) => {
        call1("Abs", left.as_ref().clone())
      }
      Expr::FunctionCall { name, args: parts }
        if name == "Power"
          && parts.len() == 2
          && matches!(&parts[1], Expr::Integer(2)) =>
      {
        call1("Abs", parts[0].clone())
      }
      _ => make_sqrt(gram),
    }
  };
  let element = evaluate_expr_to_expr(&call(
    "Simplify",
    vec![element, call("And", ranges)],
  ))?;
  let mut integral_args = vec![element];
  integral_args.extend(iters.iter().cloned());
  let result =
    evaluate_expr_to_expr(&call("Integrate", integral_args.clone()))?;
  if !matches!(&result, Expr::FunctionCall { name, .. } if name == "Integrate")
  {
    return Ok(result);
  }
  let numeric_bounds = iters.iter().all(|iter| {
    matches!(iter, Expr::List(spec) if spec[1..].iter().all(|e| crate::functions::math_ast::try_eval_to_f64(e).is_some()))
  });
  if numeric_bounds
    && let Ok(value) =
      crate::evaluator::evaluate_function_call_ast("NIntegrate", &integral_args)
    && !matches!(&value, Expr::FunctionCall { name, .. } if name == "NIntegrate")
  {
    return Ok(value);
  }
  unevaluated()
}

/// `QBinomial[n, k, q]` with a negative `n` and a positive `k`, for a number
/// `q`. (Not the product over `(1 - q^(n - i))/(1 - q^(i + 1))`: wolframscript
/// gives other numbers here.)
fn q_binomial_below_zero(
  args: &[Expr],
  n: i128,
  k: i128,
) -> Result<Expr, InterpreterError> {
  const LARGEST: i128 = 200;
  let q = &args[2];
  let given = || Ok(unevaluated("QBinomial", args));
  match q {
    Expr::Integer(0) => return Ok(Expr::Integer(1)),
    Expr::Integer(1) => {
      let value =
        crate::evaluator::evaluate_function_call_ast("Binomial", &args[..2])?;
      return crate::evaluator::evaluate_expr_to_expr(&call1("Abs", value));
    }
    Expr::Real(x) if *x == 1.0 => {
      let value = q_binomial_below_zero(
        &[args[0].clone(), args[1].clone(), Expr::Integer(1)],
        n,
        k,
      )?;
      return crate::evaluator::evaluate_expr_to_expr(&call1("N", value));
    }
    _ => {}
  }
  let is_number = crate::functions::math_ast::expr_to_rational(q).is_some()
    || matches!(q, Expr::Real(_))
    || matches!(
      crate::evaluator::evaluate_function_call_ast(
        "NumberQ",
        std::slice::from_ref(q),
      ),
      Ok(Expr::Identifier(ref t)) if t == "True"
    );
  if !is_number || n < -LARGEST || k > LARGEST {
    return given();
  }
  let from_one = |power: i128| {
    plus2(pow2(q.clone(), Expr::Integer(power)), Expr::Integer(-1))
  };
  let above = times((1..=k).map(|i| from_one(i - n - 1)).collect());
  let below = times(
    (1..=k)
      .map(from_one)
      .chain([pow2(q.clone(), Expr::Integer(k * (k - 1) / 2))])
      .collect(),
  );
  crate::evaluator::evaluate_expr_to_expr(&div2(
    pow2(above, Expr::Integer(k + 1)),
    below,
  ))
}

fn compute_arc_length(expr: &Expr) -> Result<Expr, InterpreterError> {
  let unevaluated = || Ok(call1("ArcLength", expr.clone()));
  if is_misplaced_circle(expr) {
    return unevaluated();
  }
  match expr {
    Expr::FunctionCall { name, args } => match name.as_str() {
      // Circle[{x, y}, r] -> 2*Pi*r, Circle[] -> 2*Pi
      "Circle" => {
        if args.is_empty() || args.len() == 1 {
          // Unit circle: 2*Pi
          let result = times(vec![Expr::Integer(2), const_expr("Pi")]);
          crate::evaluator::evaluate_expr_to_expr(&result)
        } else if args.len() == 2 {
          // Circle[center, r] -> 2*Pi*r
          let result =
            times(vec![Expr::Integer(2), const_expr("Pi"), args[1].clone()]);
          crate::evaluator::evaluate_expr_to_expr(&result)
        } else if args.len() == 3
          && !matches!(&args[1], Expr::List(_))
          && let Expr::List(spec) = &args[2]
          && spec.len() == 2
        {
          // Circle[center, r, {θ1, θ2}] (a circular arc) -> r*(θ2 - θ1)
          let result = times(vec![
            args[1].clone(),
            plus(vec![spec[1].clone(), neg(spec[0].clone())]),
          ]);
          crate::evaluator::evaluate_expr_to_expr(&result)
        } else {
          unevaluated()
        }
      }
      // A sphere is a curve in the plane only.
      "Sphere"
        if args.is_empty()
          || matches!(&args[0], Expr::List(center)
            if !center.is_empty()
              && !center.iter().any(|c| matches!(c, Expr::List(_))))
            && !matches!(args.get(1), Some(Expr::List(_)))
            && args.len() <= 2 =>
      {
        if matches!(args.first(), Some(Expr::List(center)) if center.len() == 2)
        {
          let radius = args.get(1).cloned().unwrap_or(Expr::Integer(1));
          return crate::evaluator::evaluate_expr_to_expr(&times(vec![
            Expr::Integer(2),
            const_expr("Pi"),
            radius,
          ]));
        }
        Ok(id_expr("Undefined"))
      }
      // An ellipsoid has one axis for each coordinate.
      "Ellipsoid"
        if let [Expr::List(center), Expr::List(axes)] = &args[..]
          && !axes.iter().any(|a| matches!(a, Expr::List(_)))
          && center.len() != axes.len() =>
      {
        unevaluated()
      }
      // Unbounded 1-D regions have infinite arc length.
      "HalfLine" | "InfiniteLine" if !args.is_empty() => {
        // (Both points, or the point and the direction, in one space.)
        let ends: &[Expr] = match &args[..] {
          [Expr::List(points)] => points,
          other => other,
        };
        let size = |e: &Expr| match e {
          Expr::List(v) => v.len(),
          _ => 0,
        };
        if ends.iter().any(|e| size(e) != size(&ends[0])) {
          return unevaluated();
        }
        Ok(id_expr("Infinity"))
      }
      // Line[{{x1,y1},{x2,y2},...}] -> sum of segment lengths
      "Line" => {
        if args.len() == 1
          && let Expr::List(pts) = &args[0]
          && pts.len() >= 2
        {
          // (All in one point, it is no curve.)
          if pts.iter().all(|p| {
            crate::functions::math_ast::try_eval_to_f64(p).is_none()
              && crate::evaluator::expr_equal(p, &pts[0])
          }) {
            return Ok(id_expr("Undefined"));
          }
          return compute_polyline_length(pts, "ArcLength");
        }
        unevaluated()
      }
      // Points of different spaces make no polygon.
      "Polygon"
        if let [Expr::List(points)] = &args[..]
          && points.iter().any(|p| {
            matches!((p, &points[0]), (Expr::List(p), Expr::List(q))
              if p.len() != q.len())
          }) =>
      {
        unevaluated()
      }
      // Other filled regions (Disk, Polygon, Triangle, Rectangle, Ball,
      // Ellipsoid) are not curves, so their arc length is Undefined.
      "Disk" | "Polygon" | "Triangle" | "Rectangle" | "Ball" | "Ellipsoid" => {
        Ok(id_expr("Undefined"))
      }
      // Simplex[n]: only the 1-simplex is a curve, with arc length 1; every
      // other standard simplex is a filled region, so its arc length is
      // Undefined.
      "Simplex"
        if args.len() == 1
          && matches!(&args[0], Expr::Integer(n) if *n >= 0) =>
      {
        let Expr::Integer(n) = &args[0] else {
          unreachable!()
        };
        if *n == 1 {
          Ok(Expr::Integer(1))
        } else {
          Ok(id_expr("Undefined"))
        }
      }
      _ => unevaluated(),
    },
    _ => unevaluated(),
  }
}

/// Compute the perimeter of a region.
fn compute_perimeter(expr: &Expr) -> Result<Expr, InterpreterError> {
  let unevaluated = || Ok(call1("Perimeter", expr.clone()));
  match expr {
    Expr::FunctionCall { name, args } => match name.as_str() {
      "Triangle" | "Polygon" if matches!(&args[..], [points] if is_flat_triangle(points)) => {
        Ok(id_expr("Undefined"))
      }
      // Stadium boundary: two straight sides plus the full circle,
      // 2 L + 2 Pi r.
      "StadiumShape" if stadium_parts(args).is_some() => {
        let (p1, p2, r) = stadium_parts(args).unwrap();
        let length = stadium_length(&p1, &p2);
        crate::evaluator::evaluate_expr_to_expr(&plus(vec![
          times(vec![Expr::Integer(2), length]),
          times(vec![Expr::Integer(2), const_expr("Pi"), r]),
        ]))
      }
      // DiskSegment — chord + arc: 2 r Sin[Δθ/2] + r Δθ.
      "DiskSegment" => {
        let Some((_, rx, ry, th1, th2, d)) = disk_segment_parts(args) else {
          return unevaluated();
        };
        // (The ends in either order.)
        let (th1, th2, d) = if d < 0.0 {
          (th2, th1, -d)
        } else {
          (th1, th2, d)
        };
        // Elliptical case (the radius argument is a list): the elliptic arc
        // and, as wolframscript has it, the distances of its ends from the
        // center in place of the chord.
        if matches!(&args[1], Expr::List(_)) {
          let squared = |e: Expr| pow2(e, Expr::Integer(2));
          let distance = |theta: &Expr| {
            call1(
              "Sqrt",
              plus2(
                squared(times2(rx.clone(), call1("Cos", theta.clone()))),
                squared(times2(ry.clone(), call1("Sin", theta.clone()))),
              ),
            )
          };
          let m =
            minus2(Expr::Integer(1), squared(div2(rx.clone(), ry.clone())));
          let arc_to =
            |theta: &Expr| call("EllipticE", vec![theta.clone(), m.clone()]);
          let arc = times2(ry.clone(), minus2(arc_to(&th2), arc_to(&th1)));
          return crate::evaluator::evaluate_expr_to_expr(&plus(vec![
            distance(&th1),
            distance(&th2),
            arc,
          ]));
        }
        let dt = disk_segment_dtheta(&th1, &th2)?;
        if d >= std::f64::consts::TAU {
          return crate::evaluator::evaluate_expr_to_expr(&times(vec![
            Expr::Integer(2),
            const_expr("Pi"),
            rx,
          ]));
        }
        let half_dt = div2(dt.clone(), Expr::Integer(2));
        let chord =
          times(vec![Expr::Integer(2), rx.clone(), call1("Sin", half_dt)]);
        let arc = times(vec![rx, dt]);
        crate::evaluator::evaluate_expr_to_expr(&plus(vec![chord, arc]))
      }
      // Disk[{x, y}, r] -> 2*Pi*r, Disk[] -> 2*Pi
      "Disk" => {
        if args.is_empty() || args.len() == 1 {
          let result = times(vec![Expr::Integer(2), const_expr("Pi")]);
          crate::evaluator::evaluate_expr_to_expr(&result)
        } else if args.len() == 2 {
          let result =
            times(vec![Expr::Integer(2), const_expr("Pi"), args[1].clone()]);
          crate::evaluator::evaluate_expr_to_expr(&result)
        } else {
          unevaluated()
        }
      }
      // Ellipsoid[center, {r1, r2}] (2D) is a filled ellipse; its perimeter is
      // the ellipse circumference 4*r2*EllipticE[1 - (r1/r2)^2], matching WL's
      // convention of using the second semi-axis as the reference. A circular
      // ellipse (r1 == r2) simplifies to 2*Pi*r since EllipticE[0] = Pi/2.
      "Ellipsoid"
        if args.len() == 2
          && matches!(&args[0], Expr::List(c) if c.len() == 2)
          && matches!(&args[1], Expr::List(r) if r.len() == 2) =>
      {
        let Expr::List(radii) = &args[1] else {
          unreachable!()
        };
        let (r1, r2) = (radii[0].clone(), radii[1].clone());
        // m = 1 - (r1/r2)^2
        let ratio_sq = pow(div2(r1, r2.clone()), Expr::Integer(2));
        let m = plus(vec![Expr::Integer(1), neg(ratio_sq)]);
        let perimeter =
          times(vec![Expr::Integer(4), r2, call1("EllipticE", m)]);
        crate::evaluator::evaluate_expr_to_expr(&perimeter)
      }
      // Circle is a 1D curve, not a 2D region – Perimeter is Undefined
      "Circle" => Ok(id_expr("Undefined")),
      // Rectangle[{x1,y1},{x2,y2}] -> 2*(|x2-x1| + |y2-y1|)
      "Rectangle" => {
        if args.is_empty() {
          // Rectangle[] = Rectangle[{0,0},{1,1}], perimeter = 4
          Ok(Expr::Integer(4))
        } else if args.len() == 1 {
          // Rectangle[{x1,y1}] = Rectangle[{x1,y1},{x1+1,y1+1}], perimeter = 4
          Ok(Expr::Integer(4))
        } else if args.len() == 2 {
          if let (Expr::List(p1), Expr::List(p2)) = (&args[0], &args[1])
            && p1.len() == 2
            && p2.len() == 2
          {
            let width =
              call1("Abs", plus(vec![p2[0].clone(), neg(p1[0].clone())]));
            let height =
              call1("Abs", plus(vec![p2[1].clone(), neg(p1[1].clone())]));
            let perimeter =
              times(vec![Expr::Integer(2), plus(vec![width, height])]);
            return crate::evaluator::evaluate_expr_to_expr(&perimeter);
          }
          unevaluated()
        } else {
          unevaluated()
        }
      }
      // Triangle[{{x1,y1},{x2,y2},{x3,y3}}] -> sum of side lengths
      "Triangle" => {
        if args.len() == 1
          && let Expr::List(pts) = &args[0]
          && pts.len() == 3
        {
          // Close the polygon: add first point at end
          let mut closed = pts.to_vec();
          closed.push(pts[0].clone());
          return compute_polyline_length(&closed, "Perimeter");
        }
        unevaluated()
      }
      // Polygon[{{x1,y1},...}] -> sum of side lengths (closed)
      "Polygon" => {
        if args.len() == 1
          && let Expr::List(pts) = &args[0]
          && pts.len() >= 3
        {
          let mut closed = pts.to_vec();
          closed.push(pts[0].clone());
          return compute_polyline_length(&closed, "Perimeter");
        }
        unevaluated()
      }
      // Line is a 1D curve, Perimeter is Undefined
      "Line" => Ok(id_expr("Undefined")),
      _ => unevaluated(),
    },
    _ => unevaluated(),
  }
}

/// Compute the total length of a polyline (list of points).
fn compute_polyline_length(
  pts: &[Expr],
  func_name: &str,
) -> Result<Expr, InterpreterError> {
  let coords: Vec<&crate::ExprList> = pts
    .iter()
    .filter_map(|p| {
      if let Expr::List(xy) = p {
        Some(xy)
      } else {
        None
      }
    })
    .collect();

  if coords.len() != pts.len() {
    return Ok(call(
      func_name,
      vec![call1("Line", Expr::List(pts.to_vec().into()))],
    ));
  }

  let dim = coords[0].len();
  if !coords.iter().all(|c| c.len() == dim) {
    return Ok(call(
      func_name,
      vec![call1("Line", Expr::List(pts.to_vec().into()))],
    ));
  }

  let mut segment_lengths = Vec::new();
  for i in 0..coords.len() - 1 {
    let j = i + 1;
    let mut sq_terms = Vec::new();
    for d in 0..dim {
      sq_terms.push(pow(
        plus(vec![coords[j][d].clone(), neg(coords[i][d].clone())]),
        Expr::Integer(2),
      ));
    }
    segment_lengths.push(make_sqrt(plus(sq_terms)));
  }

  if segment_lengths.len() == 1 {
    crate::evaluator::evaluate_expr_to_expr(&segment_lengths[0])
  } else {
    let total = plus(segment_lengths);
    crate::evaluator::evaluate_expr_to_expr(&total)
  }
}

/// Normalize a geometric region to its canonical form for comparison.
/// Returns None if the expression is not a recognized region.
fn normalize_region(expr: &Expr) -> Option<Expr> {
  match expr {
    Expr::FunctionCall { name, args } => match name.as_str() {
      // Point[coords] — already canonical
      "Point" if !args.is_empty() => Some(expr.clone()),

      // Disk[] → Disk[{0,0}, 1]; Disk[c] → Disk[c, 1]
      // Ball[c, r] in 2D → Disk[c, r]
      "Disk" | "Ball" => {
        let (center, radius) = match args.len() {
          0 => {
            let dim = if name == "Ball" { 3 } else { 2 };
            let center = Expr::List(vec![Expr::Integer(0); dim].into());
            (center, Expr::Integer(1))
          }
          1 => (args[0].clone(), Expr::Integer(1)),
          _ => (args[0].clone(), args[1].clone()),
        };
        // Determine dimensionality from center
        let dim = match &center {
          Expr::List(coords) => coords.len(),
          _ => {
            if name == "Ball" {
              3
            } else {
              2
            }
          }
        };
        let norm_name = if dim <= 2 { "Disk" } else { "Ball" };
        Some(call(norm_name, vec![center, radius]))
      }

      // Circle[] → Circle[{0,0}, 1]; Circle[c] → Circle[c, 1]
      // Sphere[c, r] in 2D → Circle[c, r]
      "Circle" | "Sphere" => {
        let (center, radius) = match args.len() {
          0 => {
            let dim = if name == "Sphere" { 3 } else { 2 };
            let center = Expr::List(vec![Expr::Integer(0); dim].into());
            (center, Expr::Integer(1))
          }
          1 => (args[0].clone(), Expr::Integer(1)),
          _ => (args[0].clone(), args[1].clone()),
        };
        let dim = match &center {
          Expr::List(coords) => coords.len(),
          _ => {
            if name == "Sphere" {
              3
            } else {
              2
            }
          }
        };
        let norm_name = if dim <= 2 { "Circle" } else { "Sphere" };
        Some(call(norm_name, vec![center, radius]))
      }

      // Rectangle[] → Polygon[{{0,0},{1,0},{1,1},{0,1}}]
      // Rectangle[{x1,y1},{x2,y2}] → Polygon with sorted vertices
      "Rectangle" => {
        let (p1, p2) = match args.len() {
          0 => (
            vec![Expr::Integer(0), Expr::Integer(0)],
            vec![Expr::Integer(1), Expr::Integer(1)],
          ),
          1 => {
            if let Expr::List(coords) = &args[0] {
              let p2: Vec<Expr> = coords
                .iter()
                .map(|c| plus(vec![c.clone(), Expr::Integer(1)]))
                .map(|e| {
                  crate::evaluator::evaluate_expr_to_expr(&e).unwrap_or(e)
                })
                .collect();
              (coords.to_vec(), p2)
            } else {
              return Some(expr.clone());
            }
          }
          _ => {
            if let (Expr::List(c1), Expr::List(c2)) = (&args[0], &args[1]) {
              (c1.to_vec(), c2.to_vec())
            } else {
              return Some(expr.clone());
            }
          }
        };
        if p1.len() == 2 && p2.len() == 2 {
          let vertices = vec![
            Expr::List(vec![p1[0].clone(), p1[1].clone()].into()),
            Expr::List(vec![p2[0].clone(), p1[1].clone()].into()),
            Expr::List(vec![p2[0].clone(), p2[1].clone()].into()),
            Expr::List(vec![p1[0].clone(), p2[1].clone()].into()),
          ];
          Some(normalize_polygon_vertices(vertices))
        } else {
          Some(expr.clone())
        }
      }

      // Triangle[] → Polygon[{{0,0},{1,0},{0,1}}] (sorted)
      // Triangle[{p1,p2,p3}] → Polygon with sorted vertices
      "Triangle" => {
        let vertices: Vec<Expr> = if args.is_empty() {
          vec![
            Expr::List(vec![Expr::Integer(0), Expr::Integer(0)].into()),
            Expr::List(vec![Expr::Integer(1), Expr::Integer(0)].into()),
            Expr::List(vec![Expr::Integer(0), Expr::Integer(1)].into()),
          ]
        } else if let Some(Expr::List(pts)) = args.first() {
          pts.to_vec()
        } else {
          return Some(expr.clone());
        };
        Some(normalize_polygon_vertices(vertices))
      }

      // Polygon[{v1, v2, ...}] → sorted canonical form
      "Polygon" => {
        if let Some(Expr::List(vertices)) = args.first() {
          Some(normalize_polygon_vertices(vertices.to_vec()))
        } else {
          Some(expr.clone())
        }
      }

      // Line[{p1, p2, ...}] — sort endpoints for 2-point lines
      "Line" => {
        if let Some(Expr::List(pts)) = args.first() {
          if pts.len() == 2 {
            let mut sorted = pts.clone();
            sorted.sort_by(|a, b| format!("{a:?}").cmp(&format!("{b:?}")));
            Some(call1("Line", Expr::List(sorted)))
          } else {
            Some(expr.clone())
          }
        } else {
          Some(expr.clone())
        }
      }

      // Interval[{a, b}] — already canonical
      "Interval" => Some(expr.clone()),

      _ => None,
    },
    _ => None,
  }
}

/// Normalize polygon vertices to a canonical sorted form for comparison.
/// We sort vertices lexicographically by their string representation to get
/// a rotation/order-independent comparison.
fn normalize_polygon_vertices(mut vertices: Vec<Expr>) -> Expr {
  vertices.sort_by(|a, b| format!("{a:?}").cmp(&format!("{b:?}")));
  call1("Polygon", Expr::List(vertices.into()))
}

/// Compute RegionEqual[r1, r2, ...].
fn compute_region_equal(args: &[Expr]) -> Expr {
  // RegionEqual[] and RegionEqual[r] → True
  if args.len() <= 1 {
    return bool_expr(true);
  }

  // Try to normalize all regions
  let normalized: Vec<Option<Expr>> =
    args.iter().map(normalize_region).collect();

  // If any region is not recognized, return unevaluated
  if normalized.iter().any(std::option::Option::is_none) {
    return unevaluated("RegionEqual", args);
  }

  let normalized: Vec<Expr> =
    normalized.into_iter().map(|n| n.unwrap()).collect();

  // Compare all pairs: all must be equal to the first
  let first = &normalized[0];
  let all_equal = normalized[1..]
    .iter()
    .all(|n| format!("{n:?}") == format!("{first:?}"));

  if all_equal {
    bool_expr(true)
  } else {
    bool_expr(false)
  }
}

/// Compute PlanarAngle[{p1, vertex, p2}] — the angle at vertex between rays to p1 and p2.
/// Uses ArcCos of the dot product divided by the product of magnitudes.
/// `PlanarAngle[{q1, p, q2}, kind]`: the `"Interior"` angle (in [0, Pi]),
/// its `"Exterior"` supplement, or the angle turned from `q1` to `q2`
/// `"Counterclockwise"` or `"Clockwise"` (in [0, 2 Pi)). `None` for another
/// kind, or when the sense of the turn cannot be decided.
fn planar_angle_of_kind(
  q1: &Expr,
  p: &Expr,
  q2: &Expr,
  kind: &str,
) -> Result<Option<Expr>, InterpreterError> {
  let ev = crate::evaluator::evaluate_expr_to_expr;
  let interior = compute_planar_angle(q1, p, q2)?;
  let pi = Expr::Constant("Pi".into());
  match kind {
    "Interior" => Ok(Some(interior)),
    "Exterior" => Ok(Some(ev(&plus(vec![pi, neg(interior)]))?)),
    // The full exterior angle is 2 Pi minus the interior one.
    "FullExterior" => Ok(Some(ev(&plus(vec![
      times(vec![Expr::Integer(2), pi]),
      neg(interior),
    ]))?)),
    "Counterclockwise" | "Clockwise" => {
      let v1 = ev(&plus(vec![q1.clone(), neg(p.clone())]))?;
      let v2 = ev(&plus(vec![q2.clone(), neg(p.clone())]))?;
      let (Expr::List(a), Expr::List(b)) = (&v1, &v2) else {
        return Ok(None);
      };
      let cross = ev(&plus(vec![
        times(vec![a[0].clone(), b[1].clone()]),
        neg(times(vec![a[1].clone(), b[0].clone()])),
      ]))?;
      let Some(cross) = crate::functions::math_ast::try_eval_to_f64(&cross)
      else {
        return Ok(None);
      };
      // The interior angle is the turn when it goes the asked way.
      let same_sense = if kind == "Counterclockwise" {
        cross >= 0.0
      } else {
        cross <= 0.0
      };
      if same_sense {
        Ok(Some(interior))
      } else {
        let two_pi = times(vec![Expr::Integer(2), pi]);
        Ok(Some(ev(&plus(vec![two_pi, neg(interior)]))?))
      }
    }
    _ => Ok(None),
  }
}

fn compute_planar_angle(
  p1: &Expr,
  vertex: &Expr,
  p2: &Expr,
) -> Result<Expr, InterpreterError> {
  // Build symbolic vectors v1 = p1 - vertex, v2 = p2 - vertex
  let v1 = plus(vec![p1.clone(), neg(vertex.clone())]);
  let v2 = plus(vec![p2.clone(), neg(vertex.clone())]);

  // Evaluate vectors
  let v1_eval = crate::evaluator::evaluate_expr_to_expr(&v1)?;
  let v2_eval = crate::evaluator::evaluate_expr_to_expr(&v2)?;

  // Extract components
  let (v1_comps, v2_comps) = match (&v1_eval, &v2_eval) {
    (Expr::List(a), Expr::List(b)) if a.len() == b.len() => (a, b),
    _ => {
      return Ok(call1(
        "PlanarAngle",
        Expr::List(vec![p1.clone(), vertex.clone(), p2.clone()].into()),
      ));
    }
  };

  // Check for zero vectors (degenerate case)
  let is_zero = |v: &[Expr]| {
    v.iter().all(|c| match c {
      Expr::Integer(0) => true,
      Expr::Real(f) => *f == 0.0,
      _ => false,
    })
  };
  if is_zero(v1_comps) || is_zero(v2_comps) {
    return Ok(id_expr("Indeterminate"));
  }

  // Build dot product: v1.v2
  let dot_terms: Vec<Expr> = v1_comps
    .iter()
    .zip(v2_comps.iter())
    .map(|(a, b)| times(vec![a.clone(), b.clone()]))
    .collect();
  let dot = plus(dot_terms);

  // Build magnitudes: |v1|, |v2|
  let mag1_terms: Vec<Expr> = v1_comps
    .iter()
    .map(|a| pow(a.clone(), Expr::Integer(2)))
    .collect();
  let mag1 = make_sqrt(plus(mag1_terms));

  let mag2_terms: Vec<Expr> = v2_comps
    .iter()
    .map(|a| pow(a.clone(), Expr::Integer(2)))
    .collect();
  let mag2 = make_sqrt(plus(mag2_terms));

  // ArcCos[dot / (mag1 * mag2)]
  let cos_angle =
    times(vec![dot, pow(times(vec![mag1, mag2]), Expr::Integer(-1))]);
  let angle = call1("ArcCos", cos_angle);

  crate::evaluator::evaluate_expr_to_expr(&angle)
}

/// Numerically evaluate an expression to f64 (via `N`), or `None` if it does
/// not reduce to a real number. Used only to decide convex vs. reflex turns.
fn polygon_numeric(e: &Expr) -> Option<f64> {
  let n = call1("N", e.clone());
  match crate::evaluator::evaluate_expr_to_expr(&n).ok()? {
    Expr::Real(f) => Some(f),
    Expr::Integer(i) => Some(i as f64),
    _ => None,
  }
}

/// Extract a 2-D point's coordinates as f64, or `None` if non-numeric.
fn polygon_point_2d(v: &Expr) -> Option<(f64, f64)> {
  match v {
    Expr::List(c) if c.len() == 2 => {
      Some((polygon_numeric(&c[0])?, polygon_numeric(&c[1])?))
    }
    _ => None,
  }
}

/// PolygonAngle[poly] / PolygonAngle[poly, vertex] — the interior angle(s) of
/// a polygon. Each angle is the (unsigned) angle between the two edges meeting
/// at a vertex; at a reflex (concave) vertex the interior angle is 2 Pi minus
/// that, detected from the polygon's orientation and the local turn direction.
fn compute_polygon_angle(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let unevaluated = || Ok(unevaluated("PolygonAngle", args));
  // Accept Polygon[pts] or Triangle[pts].
  let mut verts: Vec<Expr> = match &args[0] {
    Expr::FunctionCall { name, args: ra }
      if (name == "Polygon" || name == "Triangle") && ra.len() == 1 =>
    {
      match &ra[0] {
        Expr::List(v) if v.len() >= 3 => v.iter().cloned().collect(),
        _ => return unevaluated(),
      }
    }
    _ => return unevaluated(),
  };
  // A vertex that repeats its predecessor makes no edge.
  verts.dedup_by(|b, a| expr_to_string(a) == expr_to_string(b));
  while verts.len() > 1
    && expr_to_string(&verts[0]) == expr_to_string(&verts[verts.len() - 1])
  {
    verts.pop();
  }
  let n = verts.len();
  if n < 3 {
    return unevaluated();
  }

  // Polygon orientation via the shoelace sum (numeric when possible): the
  // sign tells which turn direction corresponds to a convex vertex.
  let orientation: Option<f64> = (|| {
    let mut sum = 0.0;
    for i in 0..n {
      let (x1, y1) = polygon_point_2d(&verts[i])?;
      let (x2, y2) = polygon_point_2d(&verts[(i + 1) % n])?;
      sum += x1 * y2 - x2 * y1;
    }
    Some(sum)
  })();
  // Vertices on one line have no inside, and a vertex has numbers for
  // coordinates.
  let nested = |v: &Expr| {
    matches!(v, Expr::List(coordinates)
      if coordinates.iter().any(|c| matches!(c, Expr::List(_))))
  };
  let flat = (|| {
    let (x0, y0) = polygon_point_2d(&verts[0])?;
    let (x1, y1) = polygon_point_2d(&verts[1])?;
    for vertex in &verts[2..] {
      let (x, y) = polygon_point_2d(vertex)?;
      if ((x1 - x0) * (y - y0) - (x - x0) * (y1 - y0)).abs() > 1e-14 {
        return Some(false);
      }
    }
    Some(true)
  })();
  if flat == Some(true) || verts.iter().any(nested) {
    return unevaluated();
  }

  let interior_angle = |i: usize| -> Result<Expr, InterpreterError> {
    let prev = &verts[(i + n - 1) % n];
    let cur = &verts[i];
    let next = &verts[(i + 1) % n];
    let base = compute_planar_angle(prev, cur, next)?;
    // Reflex correction only when every coordinate is numeric.
    if let (Some(orient), Some((px, py)), Some((cx, cy)), Some((nx, ny))) = (
      orientation,
      polygon_point_2d(prev),
      polygon_point_2d(cur),
      polygon_point_2d(next),
    ) {
      // Cross product of the incoming and outgoing edge vectors.
      let (e1x, e1y) = (cx - px, cy - py);
      let (e2x, e2y) = (nx - cx, ny - cy);
      let cross = e1x * e2y - e1y * e2x;
      // A turn opposite to the polygon's orientation is a reflex vertex.
      if cross * orient < 0.0 {
        let reflex = plus(vec![
          times(vec![Expr::Integer(2), const_expr("Pi")]),
          neg(base),
        ]);
        return crate::evaluator::evaluate_expr_to_expr(&reflex);
      }
    }
    Ok(base)
  };

  // Two-argument form: the angle at the requested vertex.
  if args.len() == 2 {
    let target = polygon_point_2d(&args[1]);
    for (i, v) in verts.iter().enumerate() {
      let same = match (polygon_point_2d(v), target) {
        (Some((vx, vy)), Some((tx, ty))) => {
          (vx - tx).abs() < 1e-12 && (vy - ty).abs() < 1e-12
        }
        _ => expr_to_string(v) == expr_to_string(&args[1]),
      };
      if same {
        return interior_angle(i);
      }
    }
    return unevaluated();
  }

  // One-argument form: angles at every vertex. wolframscript lists them
  // starting from the vertex with minimum x (ties broken by minimum y) and
  // then follows the polygon's cyclic order — its canonical ordering for the
  // list form. When the coordinates are not all numeric we cannot pick that
  // start, so we fall back to input order.
  let mut start = 0usize;
  let mut best: Option<(f64, f64)> = None;
  let mut all_numeric = true;
  for (i, v) in verts.iter().enumerate() {
    if let Some((x, y)) = polygon_point_2d(v) {
      if best.is_none_or(|(bx, by)| x < bx || (x == bx && y < by)) {
        best = Some((x, y));
        start = i;
      }
    } else {
      all_numeric = false;
      break;
    }
  }
  if !all_numeric {
    start = 0;
  }
  let mut angles = Vec::with_capacity(n);
  for j in 0..n {
    angles.push(interior_angle((start + j) % n)?);
  }
  Ok(Expr::List(angles.into()))
}

// ─── Insphere ──────────────────────────────────────────────────────────────

/// The point list a `CircumscribedBall` / `BoundingRegion` specification
/// denotes: a bare list of equal-length coordinate vectors, or one of the
/// vertex-based region primitives wolframscript accepts there (`Point`,
/// `Triangle`, `Polygon`, `Simplex`, `Tetrahedron` hold their vertices
/// directly; `Rectangle` and `Cuboid` contribute all of their corners).
/// `Ball` is not accepted by wolframscript; `Line` is accepted by
/// `BoundingRegion` but not by `CircumscribedBall`, hence `allow_line`.
/// Returns `None` for anything else.
fn region_point_list(expr: &Expr, allow_line: bool) -> Option<Vec<Vec<Expr>>> {
  // All 2^d corners spanned by the opposite corners `lo` and `hi`.
  fn box_corners(lo: &[Expr], hi: &[Expr]) -> Option<Vec<Vec<Expr>>> {
    let d = lo.len();
    if d == 0 || hi.len() != d {
      return None;
    }
    let mut corners = Vec::with_capacity(1usize << d);
    for mask in 0..(1usize << d) {
      corners.push(
        (0..d)
          .map(|j| {
            if mask & (1 << j) == 0 {
              lo[j].clone()
            } else {
              hi[j].clone()
            }
          })
          .collect(),
      );
    }
    Some(corners)
  }
  // Cuboid[lo] / Rectangle[lo] is the unit box with its low corner at `lo`.
  let shifted = |lo: &[Expr]| -> Option<Vec<Expr>> {
    lo.iter()
      .map(|c| {
        crate::evaluator::evaluate_expr_to_expr(&plus(vec![
          c.clone(),
          Expr::Integer(1),
        ]))
        .ok()
      })
      .collect()
  };
  let unit_box =
    |d: usize| -> Vec<Expr> { (0..d).map(|_| Expr::Integer(0)).collect() };

  match expr {
    Expr::List(points) if !points.is_empty() => {
      let mut coords = Vec::with_capacity(points.len());
      for p in points {
        let Expr::List(c) = p else {
          return None;
        };
        coords.push(c.to_vec());
      }
      let d = coords[0].len();
      if d == 0 || coords.iter().any(|c| c.len() != d) {
        return None;
      }
      Some(coords)
    }
    Expr::FunctionCall { name, args } => match (name.as_str(), args.len()) {
      // Vertex-list primitives.
      ("Point" | "Triangle" | "Polygon" | "Simplex" | "Tetrahedron", 1) => {
        region_point_list(&args[0], allow_line)
      }
      ("Line", 1) if allow_line => region_point_list(&args[0], allow_line),
      ("Triangle", 0) => region_point_list(
        &Expr::List(
          vec![
            Expr::List(vec![Expr::Integer(0), Expr::Integer(0)].into()),
            Expr::List(vec![Expr::Integer(1), Expr::Integer(0)].into()),
            Expr::List(vec![Expr::Integer(0), Expr::Integer(1)].into()),
          ]
          .into(),
        ),
        allow_line,
      ),
      // Boxes: the default forms are the unit square / unit cube.
      ("Rectangle", 0) => {
        let lo = unit_box(2);
        let hi = shifted(&lo)?;
        box_corners(&lo, &hi)
      }
      ("Cuboid", 0) => {
        let lo = unit_box(3);
        let hi = shifted(&lo)?;
        box_corners(&lo, &hi)
      }
      ("Rectangle" | "Cuboid", 1) => {
        let Expr::List(lo) = &args[0] else {
          return None;
        };
        let hi = shifted(lo)?;
        box_corners(lo, &hi)
      }
      ("Rectangle" | "Cuboid", 2) => {
        let (Expr::List(lo), Expr::List(hi)) = (&args[0], &args[1]) else {
          return None;
        };
        box_corners(lo, hi)
      }
      _ => None,
    },
    _ => None,
  }
}

/// Whether `expr` is one of the geometric-region constructors. Used to tell a
/// region whose bounding ball simply is not computed here from an argument that
/// is no region at all — wolframscript stays silent for the former and reports
/// an invalid specification for the latter.
pub(crate) fn is_region_head(expr: &Expr) -> bool {
  let Expr::FunctionCall { name, .. } = expr else {
    return false;
  };
  matches!(
    name.as_str(),
    "Point"
      | "Line"
      | "HalfLine"
      | "InfiniteLine"
      | "Polygon"
      | "Triangle"
      | "Simplex"
      | "Tetrahedron"
      | "Rectangle"
      | "Cuboid"
      | "Parallelogram"
      | "Parallelepiped"
      | "Prism"
      | "Pyramid"
      | "Hexahedron"
      | "Circle"
      | "Disk"
      | "DiskSegment"
      | "Annulus"
      | "Ball"
      | "Sphere"
      | "SphericalShell"
      | "Ellipsoid"
      | "Cylinder"
      | "Cone"
      | "CapsuleShape"
      | "StadiumShape"
      | "ConicHullRegion"
      | "HalfPlane"
      | "HalfSpace"
      | "Hyperplane"
      | "Polyhedron"
      | "Cube"
      | "Tetrahedron3D"
      | "Dodecahedron"
      | "Icosahedron"
      | "Octahedron"
      | "Region"
      | "ImplicitRegion"
      | "ParametricRegion"
      | "MeshRegion"
      | "BoundaryMeshRegion"
      | "RegionUnion"
      | "RegionIntersection"
      | "RegionDifference"
      | "RegionProduct"
      | "TransformedRegion"
  )
}

/// The circumball of the points `idx` in `pts`: the ball whose center lies in
/// their affine hull and whose boundary passes through all of them. With
/// v_i = q_i - q_0 the center is q_0 + sum_i lambda_i v_i, where lambda solves
/// `2 (v_i . v_j) lambda_j = v_i . v_i`. `None` when the points are affinely
/// dependent (a singular system).
fn affine_circumball(
  pts: &[Vec<f64>],
  idx: &[usize],
) -> Option<(Vec<f64>, f64)> {
  let q0 = &pts[idx[0]];
  let k = idx.len() - 1;
  if k == 0 {
    return Some((q0.clone(), 0.0));
  }
  let d = q0.len();
  let v: Vec<Vec<f64>> = idx[1..]
    .iter()
    .map(|&i| (0..d).map(|j| pts[i][j] - q0[j]).collect())
    .collect();
  let dot = |a: &[f64], b: &[f64]| -> f64 { (0..d).map(|j| a[j] * b[j]).sum() };
  let m: Vec<Vec<f64>> = (0..k)
    .map(|i| (0..k).map(|j| 2.0 * dot(&v[i], &v[j])).collect())
    .collect();
  let b: Vec<f64> = (0..k).map(|i| dot(&v[i], &v[i])).collect();
  let lambda = solve_float_system(m, b)?;
  let center: Vec<f64> = (0..d)
    .map(|j| q0[j] + (0..k).map(|i| lambda[i] * v[i][j]).sum::<f64>())
    .collect();
  let r2 = (0..d).map(|j| (center[j] - q0[j]).powi(2)).sum();
  Some((center, r2))
}

/// Squared distance between two points.
fn dist2(a: &[f64], b: &[f64]) -> f64 {
  a.iter().zip(b).map(|(x, y)| (x - y).powi(2)).sum()
}

/// The smallest ball enclosing the points `idx` (a set of at most d + 2
/// points), together with the sub-set carrying its boundary. Found by taking
/// the smallest circumball over all sub-sets that still contains every point
/// of `idx`.
fn small_set_ball(
  pts: &[Vec<f64>],
  idx: &[usize],
) -> Option<(Vec<f64>, f64, Vec<usize>)> {
  let mut best: Option<(Vec<f64>, f64, Vec<usize>)> = None;
  for mask in 1..(1usize << idx.len()) {
    let subset: Vec<usize> = (0..idx.len())
      .filter(|b| mask & (1 << b) != 0)
      .map(|b| idx[b])
      .collect();
    let Some((center, r2)) = affine_circumball(pts, &subset) else {
      continue;
    };
    let slack = r2 * 1e-9 + 1e-12;
    if idx.iter().any(|&i| dist2(&pts[i], &center) > r2 + slack) {
      continue;
    }
    if best.as_ref().is_none_or(|(_, br2, _)| r2 < *br2) {
      best = Some((center, r2, subset));
    }
  }
  best
}

/// The boundary support set of the smallest ball enclosing every point of
/// `pts`. Starting from a single point, the smallest ball of the current
/// support set is computed and the point furthest outside it is added; each
/// round strictly grows the radius, so the loop terminates. The combinatorial
/// search runs in machine arithmetic — the resulting ball is then rebuilt
/// exactly from the support set by the caller.
fn enclosing_ball_support(pts: &[Vec<f64>]) -> Option<Vec<usize>> {
  let n = pts.len();
  let mut support = vec![0usize];
  for _ in 0..(20 * n + 100) {
    let (center, r2, boundary) = small_set_ball(pts, &support)?;
    let mut worst = r2 * (1.0 + 1e-10) + 1e-13;
    let mut outside = None;
    for i in 0..n {
      if boundary.contains(&i) {
        continue;
      }
      let d2 = dist2(&pts[i], &center);
      if d2 > worst {
        worst = d2;
        outside = Some(i);
      }
    }
    match outside {
      None => return Some(boundary),
      Some(i) => {
        support = boundary;
        support.push(i);
      }
    }
  }
  None
}

/// The smallest ball enclosing `points`, as `(center, radius)`. The support set
/// is found in machine arithmetic and the center and radius are then recomputed
/// exactly whenever every coordinate is an integer or a rational, so exact
/// input gives an exact center and a (possibly radical) radius like
/// wolframscript. `None` for non-numeric coordinates.
fn minimal_enclosing_ball(points: &[Vec<Expr>]) -> Option<(Expr, Expr)> {
  let fpts: Vec<Vec<f64>> = points
    .iter()
    .map(|p| {
      p.iter()
        .map(crate::functions::math_ast::try_eval_to_f64)
        .collect::<Option<Vec<_>>>()
    })
    .collect::<Option<Vec<_>>>()?;
  let support = enclosing_ball_support(&fpts)?;
  let d = fpts[0].len();

  // Exact path: rational coordinates give a rational center and radius^2.
  let rpts: Option<Vec<Vec<(i128, i128)>>> = support
    .iter()
    .map(|&i| {
      points[i]
        .iter()
        .map(expr_to_rational)
        .collect::<Option<Vec<_>>>()
    })
    .collect();
  if let Some(rpts) = rpts {
    let rpts: Vec<Vec<BigRat>> = rpts
      .iter()
      .map(|pt| pt.iter().copied().map(BigRat::from_pair).collect())
      .collect();
    let two = BigRat::from_pair((2, 1));
    let q0 = &rpts[0];
    let k = rpts.len() - 1;
    let v: Vec<Vec<BigRat>> = rpts[1..]
      .iter()
      .map(|q| (0..d).map(|j| q[j].sub(&q0[j])).collect())
      .collect();
    let dot = |a: &[BigRat], b: &[BigRat]| {
      (0..d).fold(BigRat::zero(), |acc, j| acc.add(&a[j].mul(&b[j])))
    };
    let mut center = q0.clone();
    if k > 0 {
      let m: Vec<Vec<BigRat>> = (0..k)
        .map(|i| (0..k).map(|j| two.mul(&dot(&v[i], &v[j]))).collect())
        .collect();
      let b: Vec<BigRat> = (0..k).map(|i| dot(&v[i], &v[i])).collect();
      let lambda = solve_bigrat_system(m, &b)?;
      for j in 0..d {
        center[j] = (0..k)
          .fold(q0[j].clone(), |acc, i| acc.add(&lambda[i].mul(&v[i][j])));
      }
    }
    let mut r2 = BigRat::zero();
    for j in 0..d {
      let diff = center[j].sub(&q0[j]);
      r2 = r2.add(&diff.mul(&diff));
    }
    let center_expr = Expr::List(
      center
        .iter()
        .map(BigRat::to_expr)
        .collect::<Result<Vec<_>, _>>()
        .ok()?
        .into(),
    );
    let radius = crate::evaluator::evaluate_function_call_ast(
      "Sqrt",
      &[r2.to_expr().ok()?],
    )
    .ok()?;
    return Some((center_expr, radius));
  }

  // Machine path: rebuild from the support set in floating point.
  let (center, r2) = affine_circumball(&fpts, &support)?;
  Some((
    Expr::List(
      center
        .iter()
        .map(|&c| Expr::Real(c))
        .collect::<Vec<_>>()
        .into(),
    ),
    Expr::Real(r2.sqrt()),
  ))
}

/// CircumscribedBall[{p1, …}] — the ball of minimal radius enclosing the
/// points, returned as `Ball[center, radius]`. Point lists and the
/// vertex-based region primitives are accepted; anything else reports
/// `CircumscribedBall::spec`. Symbolic coordinates stay unevaluated without a
/// message, like wolframscript.
fn compute_circumscribed_ball(expr: &Expr) -> Result<Expr, InterpreterError> {
  let uneval = || Ok(call1("CircumscribedBall", expr.clone()));
  let Some(points) = region_point_list(expr, false) else {
    // A geometric region whose points are not enumerable here (a curved or
    // unbounded one) stays unevaluated silently, like wolframscript; anything
    // that is not a region at all is reported.
    if !is_region_head(expr) {
      crate::emit_message(&crate::syntax::format_message_with_expr(
        "CircumscribedBall::spec: ",
        expr,
        " is not a valid CircumscribedBall specification.",
      ));
    }
    return uneval();
  };
  match minimal_enclosing_ball(&points) {
    Some((center, radius)) => Ok(call("Ball", vec![center, radius])),
    None => uneval(),
  }
}

/// Circumsphere[{p0, …, pd}] — the unique sphere through `d + 1` points in
/// `d` dimensions, returned as `Sphere[center, radius]`. The circumcenter is
/// equidistant from every point, giving the linear system
/// `2 (pi - p0) . c = |pi|^2 - |p0|^2`. Exact rational inputs yield an exact
/// center and a (possibly radical) radius; otherwise a machine-float result.
/// Wrong point counts or degenerate (collinear/coplanar) inputs stay
/// unevaluated, matching wolframscript.
/// BoundingRegion[{pt, ...}] — the smallest axis-aligned box containing the
/// points. wolframscript returns Rectangle[{mins}, {maxs}] for 2D points and
/// Cuboid[{mins}, {maxs}] for 1D or >=3D points. The min/max are exact (Min/Max
/// preserve integers and rationals).
///
/// BoundingRegion[spec, type] additionally understands the named types
/// `"MinBall"` / `"MinDisk"` (the smallest enclosing ball, shared with
/// [`compute_circumscribed_ball`]), `"FastBall"` / `"FastDisk"` (the
/// circumball of the axis-aligned bounding box — what wolframscript's fast
/// methods return) and `"MinCuboid"` / `"MinRectangle"` (the box itself).
/// `"MinOrientedCuboid"` and `"MinOrientedRectangle"` are valid type names but
/// stay unevaluated; every other type reports `BoundingRegion::spec`.
/// Malformed input reports `BoundingRegion::regl`.
fn compute_bounding_region(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let uneval = || Ok(call("BoundingRegion", args.to_vec()));
  // wolframscript emits this when the argument is neither a region nor a
  // structurally-valid list of equal-length coordinate vectors. It is checked
  // before the type specification.
  let Some(coords) = region_point_list(&args[0], true) else {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      "BoundingRegion::regl: The argument ",
      &args[0],
      " should be a region or a list of points.",
    ));
    return uneval();
  };
  let d = coords[0].len();

  let spec = match args.get(1) {
    None => "Automatic",
    Some(Expr::String(s)) => s.as_str(),
    Some(_) => "",
  };
  let bad_spec = || {
    let shown = match &args[1] {
      Expr::String(s) => s.clone(),
      other => expr_to_string(other),
    };
    crate::emit_message(&format!(
      "BoundingRegion::spec: {shown} is not a valid type specification for bounding regions."
    ));
    uneval()
  };
  // The planar types are only defined for planar input.
  if matches!(spec, "MinDisk" | "FastDisk" | "MinRectangle") && d != 2 {
    return bad_spec();
  }
  match spec {
    "MinBall" | "MinDisk" => {
      let Some((center, radius)) = minimal_enclosing_ball(&coords) else {
        return uneval();
      };
      let head = if spec == "MinDisk" { "Disk" } else { "Ball" };
      return Ok(call(head, vec![center, radius]));
    }
    // Recognized but not implemented here; wolframscript 14 leaves
    // MinOrientedCuboid unevaluated as well.
    "MinOrientedCuboid" | "MinOrientedRectangle" => return uneval(),
    "Automatic" | "FastBall" | "FastDisk" | "MinCuboid" | "MinRectangle" => {}
    _ => return bad_spec(),
  }

  // Min/Max per coordinate; symbolic coordinates stay as Min[…]/Max[…],
  // matching wolframscript.
  let mut mins = Vec::with_capacity(d);
  let mut maxs = Vec::with_capacity(d);
  for j in 0..d {
    let col: Vec<Expr> = coords.iter().map(|c| c[j].clone()).collect();
    mins.push(crate::functions::math_ast::min_ast(&col)?);
    maxs.push(crate::functions::math_ast::max_ast(&col)?);
  }

  if matches!(spec, "FastBall" | "FastDisk") {
    // The circumball of the bounding box: centered on the box center with the
    // half-diagonal as its radius.
    let half = |a: &Expr, b: &Expr| -> Result<Expr, InterpreterError> {
      crate::evaluator::evaluate_expr_to_expr(&div(
        plus(vec![a.clone(), b.clone()]),
        Expr::Integer(2),
      ))
    };
    let mut center = Vec::with_capacity(d);
    let mut squares = Vec::with_capacity(d);
    for j in 0..d {
      center.push(half(&mins[j], &maxs[j])?);
      let extent = crate::evaluator::evaluate_expr_to_expr(&div(
        call("Subtract", vec![maxs[j].clone(), mins[j].clone()]),
        Expr::Integer(2),
      ))?;
      squares.push(pow(extent, Expr::Integer(2)));
    }
    let radius = crate::evaluator::evaluate_expr_to_expr(&call(
      "Sqrt",
      vec![plus(squares)],
    ))?;
    let head = if spec == "FastDisk" { "Disk" } else { "Ball" };
    return Ok(call(head, vec![Expr::List(center.into()), radius]));
  }

  // 2D points give a Rectangle; 1D and >=3D give a Cuboid. "MinCuboid" always
  // gives a Cuboid and "MinRectangle" always a Rectangle.
  let head = match spec {
    "MinCuboid" => "Cuboid",
    "MinRectangle" => "Rectangle",
    _ if d == 2 => "Rectangle",
    _ => "Cuboid",
  };
  Ok(call(
    head,
    vec![Expr::List(mins.into()), Expr::List(maxs.into())],
  ))
}

/// PerpendicularBisector[{p1, p2}] / PerpendicularBisector[Line[{p1, p2}]] —
/// the perpendicular bisector of the segment p1–p2, returned as
/// `InfiniteLine[midpoint, {dy, -dx}]` where `{dx, dy} = p2 - p1` and
/// `midpoint = (p1 + p2)/2`. Only 2-D points are handled (wolframscript leaves
/// higher-dimensional or malformed input unevaluated).
fn compute_perpendicular_bisector(
  expr: &Expr,
) -> Result<Expr, InterpreterError> {
  let uneval = || Ok(call1("PerpendicularBisector", expr.clone()));
  // Accept either a bare {p1, p2} list or a Line[{p1, p2}] wrapper.
  let pts = match expr {
    Expr::List(pts) => pts,
    Expr::FunctionCall { name, args } if name == "Line" && args.len() == 1 => {
      match &args[0] {
        Expr::List(pts) => pts,
        _ => return uneval(),
      }
    }
    _ => return uneval(),
  };
  if pts.len() != 2 {
    return uneval();
  }
  let mut coords: Vec<&crate::ExprList> = Vec::with_capacity(2);
  for pt in pts {
    let Expr::List(c) = pt else {
      return uneval();
    };
    if c.len() != 2 {
      return uneval();
    }
    coords.push(c);
  }
  let (p1, p2) = (coords[0], coords[1]);
  // (Nothing is halfway between a point and itself.)
  if (0..2).all(|i| crate::evaluator::expr_equal(&p1[i], &p2[i])) {
    return uneval();
  }

  let eval = |e: Expr| crate::evaluator::evaluate_expr_to_expr(&e);
  let sub = |a: &Expr, b: &Expr| call("Subtract", vec![a.clone(), b.clone()]);
  let midpoint_coord = |a: &Expr, b: &Expr| {
    div(plus(vec![a.clone(), b.clone()]), Expr::Integer(2))
  };

  // Midpoint = ((p1 + p2)/2).
  let mid = Expr::List(
    vec![
      eval(midpoint_coord(&p1[0], &p2[0]))?,
      eval(midpoint_coord(&p1[1], &p2[1]))?,
    ]
    .into(),
  );
  // Direction perpendicular to p2 - p1 = {dx, dy}: {dy, -dx}.
  let dir = Expr::List(
    vec![eval(sub(&p2[1], &p1[1]))?, eval(sub(&p1[0], &p2[0]))?].into(),
  );

  Ok(call("InfiniteLine", vec![mid, dir]))
}

/// AngleBisector[{q1, p, q2}] — the bisector of the interior angle at `p`
/// formed by the rays p→q1 and p→q2, returned as `InfiniteLine[p, dir]` where
/// `dir = Normalize[q1 - p] + Normalize[q2 - p]`. Only 2-D points are handled
/// (wolframscript leaves higher-dimensional or malformed input unevaluated).
fn compute_angle_bisector(
  expr: &Expr,
  exterior: bool,
) -> Result<Expr, InterpreterError> {
  let uneval = || Ok(call1("AngleBisector", expr.clone()));
  let Expr::List(pts) = expr else {
    return uneval();
  };
  if pts.len() != 3 {
    return uneval();
  }
  // Each of q1, p, q2 must be a 2-element coordinate list.
  let mut coords: Vec<&crate::ExprList> = Vec::with_capacity(3);
  for pt in pts {
    let Expr::List(c) = pt else {
      return uneval();
    };
    if c.len() != 2 {
      return uneval();
    }
    coords.push(c);
  }
  let (q1, p, q2) = (coords[0], coords[1], coords[2]);

  // Normalize[qi - p] for i in {1, 2}, as a 2-vector expression.
  let normalized_leg = |q: &crate::ExprList| -> Expr {
    let diff = Expr::List(
      vec![
        call("Subtract", vec![q[0].clone(), p[0].clone()]),
        call("Subtract", vec![q[1].clone(), p[1].clone()]),
      ]
      .into(),
    );
    call1("Normalize", diff)
  };

  // dir = Simplify[Normalize[q1 - p] + Normalize[q2 - p]]. Simplify reaches
  // wolframscript's canonical radical form (e.g. 1/Sqrt[2] + 1/Sqrt[2] ->
  // Sqrt[2]), which plain Plus evaluation leaves as 2/Sqrt[2].
  // The exterior bisector runs along Normalize[q2 - p] - Normalize[q1 - p].
  let sum = if exterior {
    plus(vec![
      normalized_leg(q2),
      times(vec![Expr::Integer(-1), normalized_leg(q1)]),
    ])
  } else {
    plus(vec![normalized_leg(q1), normalized_leg(q2)])
  };
  let mut dir =
    crate::evaluator::evaluate_expr_to_expr(&call1("Simplify", sum))?;
  // The bisector of a straight angle stands upright on it.
  if matches!(&dir, Expr::List(d)
    if d.iter().all(|c| matches!(c, Expr::Integer(0))))
  {
    dir = crate::evaluator::evaluate_expr_to_expr(&Expr::List(
      vec![
        minus2(q2[1].clone(), q1[1].clone()),
        minus2(q1[0].clone(), q2[0].clone()),
      ]
      .into(),
    ))?;
  }

  Ok(call("InfiniteLine", vec![Expr::List(p.clone()), dir]))
}

// ── CircularArcThrough ───────────────────────────────────────────────────

/// `f[args…]`, evaluated.
fn eval_call(name: &str, args: Vec<Expr>) -> Result<Expr, InterpreterError> {
  crate::evaluator::evaluate_expr_to_expr(&call(name, args))
}

/// Whether two expressions are the same number, decided by simplifying their
/// difference rather than by comparing how they are written — the radicals a
/// circumcenter picks up do not cancel on their own.
fn same_value(a: &Expr, b: &Expr) -> bool {
  let difference = call("Subtract", vec![a.clone(), b.clone()]);
  matches!(
    eval_call("Simplify", vec![difference]),
    Ok(Expr::Integer(0) | Expr::Real(0.0))
  )
}

/// `expr` in the form wolframscript writes it, radicals collected.
fn simplified(expr: Expr) -> Result<Expr, InterpreterError> {
  eval_call("Simplify", vec![expr])
}

/// The squared distance between two planar points, kept exact.
fn squared_distance(p: &[Expr], q: &[Expr]) -> Result<Expr, InterpreterError> {
  let term = |i: usize| {
    pow(
      call("Subtract", vec![p[i].clone(), q[i].clone()]),
      Expr::Integer(2),
    )
  };
  eval_call("Plus", vec![term(0), term(1)])
}

/// The center of the circle through three planar points, or `None` when they
/// are collinear and no circle passes through all of them.
fn circumcenter(
  a: &[Expr],
  b: &[Expr],
  c: &[Expr],
) -> Result<Option<Vec<Expr>>, InterpreterError> {
  // d = 2 (ax (by - cy) + bx (cy - ay) + cx (ay - by))
  let sub = |x: &Expr, y: &Expr| call("Subtract", vec![x.clone(), y.clone()]);
  let times = |x: Expr, y: Expr| times(vec![x, y]);
  let d = eval_call(
    "Times",
    vec![
      Expr::Integer(2),
      plus(vec![
        times(a[0].clone(), sub(&b[1], &c[1])),
        times(b[0].clone(), sub(&c[1], &a[1])),
        times(c[0].clone(), sub(&a[1], &b[1])),
      ]),
    ],
  )?;
  if same_value(&d, &Expr::Integer(0)) {
    return Ok(None);
  }
  let norm =
    |p: &[Expr]| squared_distance(p, &[Expr::Integer(0), Expr::Integer(0)]);
  let (na, nb, nc) = (norm(a)?, norm(b)?, norm(c)?);
  // The circumcenter coordinates are the usual determinant ratios.
  let coordinate = |i: usize| -> Result<Expr, InterpreterError> {
    let j = 1 - i;
    let sign = if i == 0 { 1 } else { -1 };
    let sum = plus(vec![
      times(na.clone(), sub(&b[j], &c[j])),
      times(nb.clone(), sub(&c[j], &a[j])),
      times(nc.clone(), sub(&a[j], &b[j])),
    ]);
    simplified(eval_call(
      "Divide",
      vec![times(Expr::Integer(sign), sum), d.clone()],
    )?)
  };
  Ok(Some(vec![coordinate(0)?, coordinate(1)?]))
}

/// `CircularArcThrough[{p1, …}]`, optionally with a center and a radius — the
/// arc of the circle through the points, written as a `Circle` running from
/// the smallest of their angles about the center to the largest.
fn compute_circular_arc_through(
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  let uneval = || Ok(unevaluated("CircularArcThrough", args));
  let indep = || {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      "CircularArcThrough::indep: CircularArcThrough does not exist for ",
      &args[0],
      ".",
    ));
    uneval()
  };
  let Expr::List(points) = &args[0] else {
    return uneval();
  };
  if points.is_empty() {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      "CircularArcThrough::spec: ",
      &args[0],
      " is not a valid CircularArcThrough specification.",
    ));
    return uneval();
  }
  // Only planar points, and at least two of them, describe an arc.
  let mut coords: Vec<Vec<Expr>> = Vec::with_capacity(points.len());
  for point in points {
    // Points that are not coordinate lists are left alone.
    let Expr::List(c) = point else {
      return uneval();
    };
    if c.is_empty() {
      return uneval();
    }
    if c.len() != 2 {
      return indep();
    }
    coords.push(c.iter().cloned().collect());
  }
  if coords.len() < 2 {
    return indep();
  }

  let center: Vec<Expr> = match args.get(1) {
    Some(Expr::List(c)) if c.len() == 2 => c.iter().cloned().collect(),
    // A center that is not a planar point — `Automatic`, say — is not one
    // wolframscript works out for itself.
    Some(_) => return uneval(),
    None => {
      if coords.len() == 2 {
        // Two points alone are the ends of a diameter.
        let midpoint = |i: usize| -> Result<Expr, InterpreterError> {
          eval_call(
            "Divide",
            vec![
              plus(vec![coords[0][i].clone(), coords[1][i].clone()]),
              Expr::Integer(2),
            ],
          )
        };
        vec![midpoint(0)?, midpoint(1)?]
      } else {
        match circumcenter(&coords[0], &coords[1], &coords[2])? {
          Some(c) => c,
          None => return indep(),
        }
      }
    }
  };

  // Every point has to sit on one circle about that center.
  let squared_radius = simplified(squared_distance(&coords[0], &center)?)?;
  for point in &coords[1..] {
    if !same_value(&squared_distance(point, &center)?, &squared_radius) {
      // A center the caller named simply does not fit; one worked out here
      // means the points are not concyclic.
      return if args.len() > 1 { uneval() } else { indep() };
    }
  }
  let radius = eval_call("Sqrt", vec![squared_radius])?;
  if let Some(given) = args.get(2)
    && !same_value(given, &radius)
  {
    return uneval();
  }

  // The arc spans the angles the points make about the center, taken over a
  // full turn so that the smallest and largest of them are its ends.
  let mut angles = Vec::with_capacity(coords.len());
  for point in &coords {
    let delta =
      |i: usize| call("Subtract", vec![point[i].clone(), center[i].clone()]);
    let turn = times(vec![Expr::Integer(2), id_expr("Pi")]);
    angles.push(eval_call(
      "Mod",
      vec![eval_call("ArcTan", vec![delta(0), delta(1)])?, turn],
    )?);
  }
  let span = Expr::List(
    vec![eval_call("Min", angles.clone())?, eval_call("Max", angles)?].into(),
  );
  Ok(call(
    "Circle",
    vec![Expr::List(center.into()), radius, span],
  ))
}

fn compute_circumsphere(expr: &Expr) -> Result<Expr, InterpreterError> {
  let uneval = || Ok(call1("Circumsphere", expr.clone()));
  if let Expr::FunctionCall { name, args } = expr {
    match (name.as_str(), args.as_slice()) {
      // Points in spaces of different dimensions.
      ("Triangle" | "Tetrahedron" | "Simplex", [Expr::List(points)])
        if points.windows(2).any(|pair| {
          matches!(pair, [Expr::List(p), Expr::List(q)] if p.len() != q.len())
        }) =>
      {
        crate::emit_message(&crate::syntax::format_message_with_expr(
          "Circumsphere::spec: ",
          expr,
          " is not a valid Circumsphere specification.",
        ));
        return uneval();
      }
      ("Point", _) => {
        crate::emit_message(&crate::syntax::format_message_with_expr(
          "Circumsphere::indep: Circumsphere does not exist for ",
          expr,
          ".",
        ));
        return uneval();
      }
      // A box: the sphere about its center through its corners.
      ("Cuboid" | "Rectangle", [Expr::List(low), rest @ ..])
        if match rest {
          [] => true,
          [Expr::List(high)] => high.len() == low.len(),
          _ => false,
        } =>
      {
        let low = Expr::List(low.clone());
        let high = match rest {
          [high] => high.clone(),
          _ => plus2(low.clone(), Expr::Integer(1)),
        };
        let half = crate::functions::math_ast::make_rational(1, 2);
        let center =
          evaluate_expr_to_expr(&times2(half, plus2(low, high.clone())))?;
        let radius = evaluate_expr_to_expr(&call1(
          "Sqrt",
          call1("Total", pow(minus2(high, center.clone()), Expr::Integer(2))),
        ))?;
        return Ok(call("Sphere", vec![center, radius]));
      }
      // The regular solids of edge length 1 about the origin.
      ("Tetrahedron" | "Cube" | "Octahedron", []) => {
        let squared = match name.as_str() {
          "Tetrahedron" => (3, 8),
          "Cube" => (3, 4),
          _ => (1, 2),
        };
        let radius = evaluate_expr_to_expr(&call1(
          "Sqrt",
          crate::functions::math_ast::make_rational(squared.0, squared.1),
        ))?;
        let origin = Expr::List(vec![Expr::Integer(0); 3].into());
        return Ok(call("Sphere", vec![origin, radius]));
      }
      // The simplex on a triangle's or tetrahedron's vertices.
      ("Triangle" | "Tetrahedron" | "Simplex", [points @ Expr::List(_)]) => {
        let sphere = compute_circumsphere(points)?;
        return if matches!(&sphere, Expr::FunctionCall { name, .. } if name == "Sphere")
        {
          Ok(sphere)
        } else {
          uneval()
        };
      }
      // A polygon whose vertices all lie on the circle through its first
      // three.
      ("Polygon", [Expr::List(points)]) if points.len() >= 3 => {
        let sphere =
          compute_circumsphere(&Expr::List(points[..3].to_vec().into()))?;
        let Expr::FunctionCall { name, args: parts } = &sphere else {
          return uneval();
        };
        if name != "Sphere" || parts.len() != 2 {
          return uneval();
        }
        for point in &points[3..] {
          let off = evaluate_expr_to_expr(&call1(
            "Simplify",
            call(
              "Subtract",
              vec![
                call1(
                  "Total",
                  pow(
                    call("Subtract", vec![point.clone(), parts[0].clone()]),
                    Expr::Integer(2),
                  ),
                ),
                pow(parts[1].clone(), Expr::Integer(2)),
              ],
            ),
          ))?;
          if !matches!(off, Expr::Integer(0)) {
            crate::emit_message(&crate::syntax::format_message_with_expr(
              "Circumsphere::indep: Circumsphere does not exist for ",
              expr,
              ".",
            ));
            return uneval();
          }
        }
        return Ok(sphere);
      }
      // A regular polygon's circle is its circumradius about its center.
      ("RegularPolygon", rest) => {
        let radius = |r: &Expr| match r {
          Expr::List(rt) if rt.len() == 2 => rt[0].clone(),
          other => other.clone(),
        };
        let origin =
          || Expr::List(vec![Expr::Integer(0), Expr::Integer(0)].into());
        let (center, r) = match rest {
          [_] => (origin(), Expr::Integer(1)),
          [r, _] => (origin(), radius(r)),
          [c, r, _] => (c.clone(), radius(r)),
          _ => return uneval(),
        };
        return Ok(call("Sphere", vec![center, r]));
      }
      _ => {}
    }
  }
  let Expr::List(points) = expr else {
    // An atom or a curved region specifies nothing to circumscribe.
    if !matches!(expr, Expr::FunctionCall { name, .. } if matches!(
      name.as_str(),
      "Triangle" | "Tetrahedron" | "Simplex" | "Polygon" | "Cuboid"
        | "Rectangle" | "RegularPolygon" | "Cube" | "Octahedron"
        | "Dodecahedron" | "Icosahedron" | "Polyhedron" | "Hexahedron"
        | "Prism" | "Pyramid" | "Parallelepiped" | "Parallelogram"
    )) {
      crate::emit_message(&crate::syntax::format_message_with_expr(
        "Circumsphere::spec: ",
        expr,
        " is not a valid Circumsphere specification.",
      ));
    }
    return uneval();
  };
  // Points that determine no single sphere through them all.
  let no_sphere = || {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      "Circumsphere::indep: Circumsphere does not exist for ",
      expr,
      ".",
    ));
    uneval()
  };
  // Every point must be a coordinate list of the same dimension d, and there
  // must be exactly d + 1 of them.
  let coords: Vec<&[Expr]> = points
    .iter()
    .filter_map(|p| match p {
      Expr::List(c) => Some(c.as_slice()),
      _ => None,
    })
    .collect();
  if coords.len() != points.len() {
    // A list of numbers is a single point.
    if !points.iter().any(|p| matches!(p, Expr::List(_))) {
      crate::emit_message(&crate::syntax::format_message_with_expr(
        "Circumsphere::spec: ",
        expr,
        " is not a valid Circumsphere specification.",
      ));
    }
    return uneval();
  }
  let n = coords.len();
  if n == 0 {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      "Circumsphere::spec: ",
      expr,
      " is not a valid Circumsphere specification.",
    ));
    return uneval();
  }
  let d = coords[0].len();
  if d == 0 || coords.iter().any(|c| c.len() != d) {
    return uneval();
  }
  if n != d + 1 {
    return no_sphere();
  }

  // Exact path when every coordinate is an integer or rational.
  let rpts: Option<Vec<Vec<(i128, i128)>>> = coords
    .iter()
    .map(|pt| pt.iter().map(expr_to_rational).collect::<Option<Vec<_>>>())
    .collect();
  if let Some(rpts) = rpts {
    let rpts: Vec<Vec<BigRat>> = rpts
      .iter()
      .map(|pt| pt.iter().copied().map(BigRat::from_pair).collect())
      .collect();
    let two = BigRat::from_pair((2, 1));
    let p0 = &rpts[0];
    let mut a: Vec<Vec<BigRat>> = Vec::with_capacity(d);
    let mut b: Vec<BigRat> = Vec::with_capacity(d);
    for pi in rpts.iter().skip(1) {
      let mut row = Vec::with_capacity(d);
      let mut rhs = BigRat::zero();
      for j in 0..d {
        row.push(two.mul(&pi[j].sub(&p0[j])));
        rhs = rhs.add(&pi[j].mul(&pi[j]).sub(&p0[j].mul(&p0[j])));
      }
      a.push(row);
      b.push(rhs);
    }
    let Some(center) = solve_bigrat_system(a, &b) else {
      return no_sphere();
    };
    // radius^2 = sum (center_j - p0_j)^2
    let mut r2 = BigRat::zero();
    for j in 0..d {
      let diff = center[j].sub(&p0[j]);
      r2 = r2.add(&diff.mul(&diff));
    }
    let center_expr = Expr::List(
      center
        .iter()
        .map(BigRat::to_expr)
        .collect::<Result<Vec<_>, _>>()?
        .into(),
    );
    let radius =
      crate::evaluator::evaluate_function_call_ast("Sqrt", &[r2.to_expr()?])?;
    return Ok(call("Sphere", vec![center_expr, radius]));
  }

  // Other exact numbers: the same equations solved exactly, the radius
  // measured to the last point.
  if coords.iter().copied().flatten().all(|c| {
    crate::functions::predicate_ast::is_numeric_q(c)
      && !crate::functions::math_ast::contains_inexact_real(c)
  }) {
    let squares = |p: &[Expr]| {
      plus(p.iter().map(|c| pow(c.clone(), Expr::Integer(2))).collect())
    };
    let difference = |a: &Expr, b: &Expr| plus(vec![a.clone(), neg(b.clone())]);
    let rows: Vec<Expr> = coords[1..]
      .iter()
      .map(|p| {
        Expr::List(
          p.iter()
            .zip(coords[0])
            .map(|(a, b)| times(vec![Expr::Integer(2), difference(a, b)]))
            .collect(),
        )
      })
      .collect();
    let right: Vec<Expr> = coords[1..]
      .iter()
      .map(|p| difference(&squares(p), &squares(coords[0])))
      .collect();
    let matrix = evaluate_expr_to_expr(&Expr::List(rows.into()))?;
    let determinant =
      evaluate_expr_to_expr(&call1("Simplify", call1("Det", matrix.clone())))?;
    if matches!(determinant, Expr::Integer(0)) {
      return no_sphere();
    }
    let center = evaluate_expr_to_expr(&call(
      "LinearSolve",
      vec![matrix, Expr::List(right.into())],
    ))?;
    if let Expr::List(ref c) = center
      && c.len() == d
    {
      let last = coords[n - 1];
      let radius = evaluate_expr_to_expr(&call1(
        "Sqrt",
        plus(
          last
            .iter()
            .zip(c.iter())
            .map(|(a, b)| pow(difference(a, b), Expr::Integer(2)))
            .collect(),
        ),
      ))?;
      return Ok(call("Sphere", vec![center.clone(), radius]));
    }
  }

  // Float path.
  let fpts: Option<Vec<Vec<f64>>> = coords
    .iter()
    .map(|pt| {
      pt.iter()
        .map(crate::functions::math_ast::try_eval_to_f64)
        .collect::<Option<Vec<_>>>()
    })
    .collect();
  let Some(fpts) = fpts else {
    return uneval();
  };
  let p0 = &fpts[0];
  let mut a = vec![vec![0.0f64; d]; d];
  let mut b = vec![0.0f64; d];
  for (i, pi) in fpts.iter().skip(1).enumerate() {
    for j in 0..d {
      a[i][j] = 2.0 * (pi[j] - p0[j]);
      b[i] += pi[j] * pi[j] - p0[j] * p0[j];
    }
  }
  let Some(center) = solve_float_system(a, b) else {
    return uneval();
  };
  let r2: f64 = (0..d).map(|j| (center[j] - p0[j]).powi(2)).sum();
  let center_expr = Expr::List(
    center
      .iter()
      .map(|&c| Expr::Real(c))
      .collect::<Vec<_>>()
      .into(),
  );
  Ok(call("Sphere", vec![center_expr, Expr::Real(r2.sqrt())]))
}

/// Gauss-Jordan solve for a small f64 system. None if singular.
fn solve_float_system(
  mut a: Vec<Vec<f64>>,
  mut b: Vec<f64>,
) -> Option<Vec<f64>> {
  let n = a.len();
  for (i, row) in a.iter_mut().enumerate() {
    row.push(b[i]);
  }
  for col in 0..n {
    let pivot_row = (col..n).max_by(|&r1, &r2| {
      a[r1][col].abs().partial_cmp(&a[r2][col].abs()).unwrap()
    })?;
    if a[pivot_row][col].abs() < 1e-12 {
      return None;
    }
    a.swap(col, pivot_row);
    let pivot = a[col][col];
    for j in col..=n {
      a[col][j] /= pivot;
    }
    for r in 0..n {
      if r == col {
        continue;
      }
      let factor = a[r][col];
      for j in col..=n {
        a[r][j] -= factor * a[col][j];
      }
    }
  }
  b = (0..n).map(|i| a[i][n]).collect();
  Some(b)
}

/// Compute the insphere (incircle) of a geometric region.
/// For a 2D Triangle: returns Sphere[{cx, cy}, r]
/// For a 3D Tetrahedron: returns Sphere[{cx, cy, cz}, r]
/// The center and half the side of the square `Rectangle[low, high]`.
fn square_center(args: &[Expr]) -> Option<(Expr, Expr)> {
  let origin = Expr::List(vec![Expr::Integer(0); 2].into());
  let low = args.first().unwrap_or(&origin);
  let high = match args.get(1) {
    Some(high) => high.clone(),
    None => plus2(low.clone(), Expr::Integer(1)),
  };
  let half = |e: Expr| {
    evaluate_expr_to_expr(&times2(
      crate::functions::math_ast::make_rational(1, 2),
      e,
    ))
    .ok()
  };
  let Expr::List(ref sides) = half(minus2(high.clone(), low.clone()))? else {
    return None;
  };
  let [side, other] = sides.as_slice() else {
    return None;
  };
  crate::evaluator::expr_equal(side, other)
    .then(|| Some((half(plus2(low.clone(), high))?, side.clone())))
    .flatten()
}

fn compute_insphere(expr: &Expr) -> Result<Expr, InterpreterError> {
  let invalid = || {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      "Insphere::spec: ",
      expr,
      " is not a valid Insphere specification.",
    ));
    Ok(call1("Insphere", expr.clone()))
  };
  match expr {
    // Raw point-list form: Insphere[{p1, …, p_{n+1}}] — the sphere inscribed
    // in the simplex spanned by the points. Handles a triangle (3 points in
    // 2D) and a tetrahedron (4 points in 3D), reusing the same exact helpers
    // as the Triangle[…] / Tetrahedron[…] wrapper forms.
    Expr::List(vertices) => {
      let pts: Vec<&[Expr]> = vertices
        .iter()
        .filter_map(|v| {
          if let Expr::List(coords) = v {
            Some(coords.as_slice())
          } else {
            None
          }
        })
        .collect();
      if pts.len() == vertices.len() {
        if pts.len() == 3 && pts.iter().all(|p| p.len() == 2) {
          return insphere_triangle_2d(pts[0], pts[1], pts[2]);
        }
        if pts.len() == 4 && pts.iter().all(|p| p.len() == 3) {
          return insphere_tetrahedron(pts[0], pts[1], pts[2], pts[3]);
        }
        // Points that span no simplex of their space.
        if pts.len() >= 2
          && pts[0].len() >= 2
          && pts.iter().all(|p| p.len() == pts[0].len())
        {
          crate::emit_message(&crate::syntax::format_message_with_expr(
            "Insphere::indep: Insphere does not exist for ",
            expr,
            ".",
          ));
          return Ok(call1("Insphere", expr.clone()));
        }
      }
      invalid()
    }
    Expr::FunctionCall { name, args } => match name.as_str() {
      // A three-vertex polygon is the triangle on its points.
      "Polygon"
        if args.len() == 1
          && matches!(&args[0], Expr::List(vertices) if vertices.len() == 3) =>
      {
        let inscribed = compute_insphere(&args[0])?;
        if matches!(&inscribed, Expr::FunctionCall { name, .. } if name == "Sphere")
        {
          Ok(inscribed)
        } else {
          Ok(call1("Insphere", expr.clone()))
        }
      }
      // A regular n-gon with circumradius r: the circle of radius r Cos[Pi/n]
      // about its center. wolframscript leaves the scalar-radius form with
      // an explicit center, RegularPolygon[c, r, n], without one.
      "RegularPolygon" => {
        let (center, radius, sides) = match args.as_slice() {
          [n] => (None, Expr::Integer(1), n),
          [Expr::List(rt), n] if rt.len() == 2 => (None, rt[0].clone(), n),
          [r, n] if !matches!(r, Expr::List(_)) => (None, r.clone(), n),
          [c @ Expr::List(_), Expr::List(rt), n] if rt.len() == 2 => {
            (Some(c.clone()), rt[0].clone(), n)
          }
          _ => (None, Expr::Integer(0), &Expr::Integer(0)),
        };
        if !matches!(sides, Expr::Integer(k) if *k >= 3) {
          crate::emit_message(&crate::syntax::format_message_with_expr(
            "Insphere::indep: Insphere does not exist for ",
            expr,
            ".",
          ));
          return Ok(call1("Insphere", expr.clone()));
        }
        let center = center.unwrap_or_else(|| {
          Expr::List(vec![Expr::Integer(0), Expr::Integer(0)].into())
        });
        let inradius = evaluate_expr_to_expr(&times(vec![
          radius,
          call1(
            "Cos",
            times(vec![
              const_expr("Pi"),
              pow(sides.clone(), Expr::Integer(-1)),
            ]),
          ),
        ]))?;
        Ok(call("Sphere", vec![center, inradius]))
      }
      "Triangle" if args.len() == 1 => {
        if let Expr::List(vertices) = &args[0]
          && vertices.len() == 3
        {
          // Extract 2D vertices
          let pts: Vec<&[Expr]> = vertices
            .iter()
            .filter_map(|v| {
              if let Expr::List(coords) = v {
                Some(coords.as_slice())
              } else {
                None
              }
            })
            .collect();
          if pts.len() == 3
            && pts[0].len() == 2
            && pts[1].len() == 2
            && pts[2].len() == 2
          {
            return insphere_triangle_2d(pts[0], pts[1], pts[2]);
          }
          if pts.len() != 3 || pts.iter().any(|p| p.len() != pts[0].len()) {
            return invalid();
          }
        } else if matches!(&args[0], Expr::List(_)) {
          return invalid();
        }
        Ok(call1("Insphere", expr.clone()))
      }
      "Tetrahedron" if args.len() == 1 => {
        if let Expr::List(vertices) = &args[0]
          && vertices.len() == 4
        {
          let pts: Vec<&[Expr]> = vertices
            .iter()
            .filter_map(|v| {
              if let Expr::List(coords) = v {
                Some(coords.as_slice())
              } else {
                None
              }
            })
            .collect();
          if pts.len() == 4 && pts.iter().all(|p| p.len() == 3) {
            return insphere_tetrahedron(pts[0], pts[1], pts[2], pts[3]);
          }
        }
        Ok(call1("Insphere", expr.clone()))
      }
      // Simplex[{p0, …, pk}] — the k-simplex spanned by its vertices. A 2-simplex
      // (3 points in 2D) is a triangle and a 3-simplex (4 points in 3D) is a
      // tetrahedron, so both reuse the same exact helpers as the corresponding
      // Triangle[…]/Tetrahedron[…] wrapper forms.
      "Simplex" if args.len() == 1 => {
        if let Expr::List(vertices) = &args[0] {
          let pts: Vec<&[Expr]> = vertices
            .iter()
            .filter_map(|v| {
              if let Expr::List(coords) = v {
                Some(coords.as_slice())
              } else {
                None
              }
            })
            .collect();
          if pts.len() == vertices.len() {
            if pts.len() == 3 && pts.iter().all(|p| p.len() == 2) {
              return insphere_triangle_2d(pts[0], pts[1], pts[2]);
            }
            if pts.len() == 4 && pts.iter().all(|p| p.len() == 3) {
              return insphere_tetrahedron(pts[0], pts[1], pts[2], pts[3]);
            }
          }
        }
        Ok(call1("Insphere", expr.clone()))
      }
      "Cube" if args.is_empty() => Ok(call(
        "Sphere",
        vec![
          Expr::List(vec![Expr::Integer(0); 3].into()),
          crate::functions::math_ast::make_rational(1, 2),
        ],
      )),
      // The box with equal sides.
      "Rectangle" if let Some((center, radius)) = square_center(args) => {
        Ok(call("Sphere", vec![center, radius]))
      }
      // Neither a region nor one that is well formed.
      _ if !crate::evaluator::functions::is_builtin_symbol(name)
        || (matches!(name.as_str(), "Disk" | "Ball")
          && !matches!(args.first(), None | Some(Expr::List(_)))) =>
      {
        invalid()
      }
      _ => {
        // Normalize no-arg primitives like Disk[] → Disk[{0,0}]
        let normalized = if args.is_empty()
          && (name == "Disk" || name == "Ball")
        {
          let center = match name.as_str() {
            "Disk" => {
              Expr::List(vec![Expr::Integer(0), Expr::Integer(0)].into())
            }
            "Ball" => Expr::List(
              vec![Expr::Integer(0), Expr::Integer(0), Expr::Integer(0)].into(),
            ),
            _ => unreachable!(),
          };
          Expr::FunctionCall {
            name: name.clone(),
            args: vec![center].into(),
          }
        } else {
          expr.clone()
        };
        crate::emit_message(&crate::syntax::format_message_with_expr(
          "Insphere::indep: Insphere does not exist for ",
          &normalized,
          ".",
        ));
        Ok(call1("Insphere", normalized))
      }
    },
    _ => invalid(),
  }
}

/// Helper: build a + b
fn insphere_plus(a: Expr, b: Expr) -> Expr {
  plus(vec![a, b])
}

/// Helper: build a * b
fn insphere_times(a: Expr, b: Expr) -> Expr {
  times(vec![a, b])
}

/// Helper: build a - b
fn insphere_minus(a: Expr, b: Expr) -> Expr {
  minus2(a, b)
}

/// Compute distance between two 2D points as symbolic expression
fn dist_2d(p1: &[Expr], p2: &[Expr]) -> Expr {
  let dx = insphere_minus(p2[0].clone(), p1[0].clone());
  let dy = insphere_minus(p2[1].clone(), p1[1].clone());
  make_sqrt(insphere_plus(
    pow(dx, Expr::Integer(2)),
    pow(dy, Expr::Integer(2)),
  ))
}

/// Compute incircle of a 2D triangle.
/// Vertices: A (p1), B (p2), C (p3)
/// Side a = |BC| (opposite A), b = |AC| (opposite B), c = |AB| (opposite C)
/// Center = (a*A + b*B + c*C) / (a + b + c)
/// Radius = Area / semiperimeter
fn insphere_triangle_2d(
  p1: &[Expr],
  p2: &[Expr],
  p3: &[Expr],
) -> Result<Expr, InterpreterError> {
  // Side lengths
  let a = dist_2d(p2, p3); // opposite vertex A (p1)
  let b = dist_2d(p1, p3); // opposite vertex B (p2)
  let c = dist_2d(p1, p2); // opposite vertex C (p3)

  // Perimeter
  let perimeter = plus(vec![a.clone(), b.clone(), c.clone()]);

  // Center coordinates: (a*x1 + b*x2 + c*x3) / (a+b+c)
  let cx_num = plus(vec![
    insphere_times(a.clone(), p1[0].clone()),
    insphere_times(b.clone(), p2[0].clone()),
    insphere_times(c.clone(), p3[0].clone()),
  ]);
  let cy_num = plus(vec![
    insphere_times(a, p1[1].clone()),
    insphere_times(b, p2[1].clone()),
    insphere_times(c, p3[1].clone()),
  ]);

  let cx = insphere_times(cx_num, pow(perimeter.clone(), Expr::Integer(-1)));
  let cy = insphere_times(cy_num, pow(perimeter.clone(), Expr::Integer(-1)));

  // Area via shoelace formula: |x1(y2-y3) + x2(y3-y1) + x3(y1-y2)| / 2
  let area_2 = call1(
    "Abs",
    plus(vec![
      insphere_times(
        p1[0].clone(),
        insphere_minus(p2[1].clone(), p3[1].clone()),
      ),
      insphere_times(
        p2[0].clone(),
        insphere_minus(p3[1].clone(), p1[1].clone()),
      ),
      insphere_times(
        p3[0].clone(),
        insphere_minus(p1[1].clone(), p2[1].clone()),
      ),
    ]),
  );

  // radius = area / semiperimeter = (area_2/2) / (perimeter/2) = area_2 / perimeter
  let radius = insphere_times(area_2, pow(perimeter, Expr::Integer(-1)));

  // Build Sphere[{cx, cy}, r]
  let center = Expr::List(vec![cx, cy].into());
  let sphere = call("Sphere", vec![center, radius]);

  crate::evaluator::evaluate_expr_to_expr(&sphere)
}

/// Compute |AB x AC| for a 3D triangle (= 2 * area).
/// We return twice the area to avoid fractions; the caller must account for this.
fn triangle_cross_mag_3d(p1: &[Expr], p2: &[Expr], p3: &[Expr]) -> Expr {
  let ab = [
    insphere_minus(p2[0].clone(), p1[0].clone()),
    insphere_minus(p2[1].clone(), p1[1].clone()),
    insphere_minus(p2[2].clone(), p1[2].clone()),
  ];
  let ac = [
    insphere_minus(p3[0].clone(), p1[0].clone()),
    insphere_minus(p3[1].clone(), p1[1].clone()),
    insphere_minus(p3[2].clone(), p1[2].clone()),
  ];

  let cx = insphere_minus(
    insphere_times(ab[1].clone(), ac[2].clone()),
    insphere_times(ab[2].clone(), ac[1].clone()),
  );
  let cy = insphere_minus(
    insphere_times(ab[2].clone(), ac[0].clone()),
    insphere_times(ab[0].clone(), ac[2].clone()),
  );
  let cz = insphere_minus(
    insphere_times(ab[0].clone(), ac[1].clone()),
    insphere_times(ab[1].clone(), ac[0].clone()),
  );

  make_sqrt(plus(vec![
    pow(cx, Expr::Integer(2)),
    pow(cy, Expr::Integer(2)),
    pow(cz, Expr::Integer(2)),
  ]))
}

/// Compute insphere of a tetrahedron.
/// Center = weighted average of vertices by opposite face areas
/// Radius = 3 * Volume / surface_area
fn insphere_tetrahedron(
  p1: &[Expr],
  p2: &[Expr],
  p3: &[Expr],
  p4: &[Expr],
) -> Result<Expr, InterpreterError> {
  // Face cross magnitudes (= 2 * face area) for each face opposite a vertex
  let cm1 = triangle_cross_mag_3d(p2, p3, p4); // opposite p1
  let cm2 = triangle_cross_mag_3d(p1, p3, p4); // opposite p2
  let cm3 = triangle_cross_mag_3d(p1, p2, p4); // opposite p3
  let cm4 = triangle_cross_mag_3d(p1, p2, p3); // opposite p4

  // total_cross = sum of cross mags = 2 * total_surface_area
  let total_cross =
    plus(vec![cm1.clone(), cm2.clone(), cm3.clone(), cm4.clone()]);

  // Center = (cm1*p1 + cm2*p2 + cm3*p3 + cm4*p4) / total_cross
  // (Same as using actual areas since the 2x factor cancels)
  let mut center_coords = Vec::new();
  for dim in 0..3 {
    let num = plus(vec![
      insphere_times(cm1.clone(), p1[dim].clone()),
      insphere_times(cm2.clone(), p2[dim].clone()),
      insphere_times(cm3.clone(), p3[dim].clone()),
      insphere_times(cm4.clone(), p4[dim].clone()),
    ]);
    center_coords.push(insphere_times(
      num,
      pow(total_cross.clone(), Expr::Integer(-1)),
    ));
  }

  // Volume = |det(AB, AC, AD)| / 6
  // Radius = 3V / S = 3 * (|det|/6) / (total_cross/2) = |det| / total_cross
  let ab = [
    insphere_minus(p2[0].clone(), p1[0].clone()),
    insphere_minus(p2[1].clone(), p1[1].clone()),
    insphere_minus(p2[2].clone(), p1[2].clone()),
  ];
  let ac = [
    insphere_minus(p3[0].clone(), p1[0].clone()),
    insphere_minus(p3[1].clone(), p1[1].clone()),
    insphere_minus(p3[2].clone(), p1[2].clone()),
  ];
  let ad = [
    insphere_minus(p4[0].clone(), p1[0].clone()),
    insphere_minus(p4[1].clone(), p1[1].clone()),
    insphere_minus(p4[2].clone(), p1[2].clone()),
  ];

  let cross_x = insphere_minus(
    insphere_times(ac[1].clone(), ad[2].clone()),
    insphere_times(ac[2].clone(), ad[1].clone()),
  );
  let cross_y = insphere_minus(
    insphere_times(ac[2].clone(), ad[0].clone()),
    insphere_times(ac[0].clone(), ad[2].clone()),
  );
  let cross_z = insphere_minus(
    insphere_times(ac[0].clone(), ad[1].clone()),
    insphere_times(ac[1].clone(), ad[0].clone()),
  );

  let det = plus(vec![
    insphere_times(ab[0].clone(), cross_x),
    insphere_times(ab[1].clone(), cross_y),
    insphere_times(ab[2].clone(), cross_z),
  ]);

  // radius = |det| / total_cross
  let radius =
    insphere_times(call1("Abs", det), pow(total_cross, Expr::Integer(-1)));

  let center = Expr::List(center_coords.into());
  let sphere = call("Sphere", vec![center, radius]);

  crate::evaluator::evaluate_expr_to_expr(&sphere)
}

/// Squared distance between two points of equal dimension, as a symbolic
/// Plus of squared coordinate differences.
fn dist2_nd(p1: &[Expr], p2: &[Expr]) -> Expr {
  let terms: Vec<Expr> = p1
    .iter()
    .zip(p2.iter())
    .map(|(c1, c2)| {
      pow(insphere_minus(c2.clone(), c1.clone()), Expr::Integer(2))
    })
    .collect();
  if terms.len() == 1 {
    terms.into_iter().next().unwrap()
  } else {
    plus(terms)
  }
}

/// TriangleConstruct[tri, construction] for the planar constructions
/// wolframscript names: `"Altitude"`, `"Median"`, `"AngleBisector"` and
/// `"PerpendicularBisector"` at a vertex (`{name, k}`, `{name, All}`; the
/// second vertex by default), and `"Circumcircle"`, `"Incircle"`,
/// `"NinePointCircle"` and `"EulerLine"`. `TriangleConstruct[tri]` is the
/// triangle itself; anything else stays unevaluated, as in wolframscript.
fn compute_triangle_construct(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let uneval = || Ok(unevaluated("TriangleConstruct", args));
  let vertices = match &args[0] {
    Expr::FunctionCall { name, args: targs }
      if name == "Triangle" && targs.len() == 1 =>
    {
      targs[0].clone()
    }
    v @ Expr::List(_) => v.clone(),
    _ => return uneval(),
  };
  let Expr::List(vs) = &vertices else {
    return uneval();
  };
  let pts: Vec<Expr> = vs.to_vec();
  if pts.len() != 3
    || pts
      .iter()
      .any(|p| !matches!(p, Expr::List(c) if c.len() == 2))
  {
    return uneval();
  }
  let Some(spec) = args.get(1) else {
    return crate::evaluator::evaluate_expr_to_expr(&call(
      "Triangle",
      vec![vertices],
    ));
  };
  let (name, which): (&str, Option<&Expr>) = match spec {
    Expr::String(n) => (n.as_str(), None),
    Expr::List(items) => match items.as_slice() {
      [Expr::String(n), k] => (n.as_str(), Some(k)),
      _ => return uneval(),
    },
    _ => return uneval(),
  };
  let ev = crate::evaluator::evaluate_expr_to_expr;
  let center = |kind: &str| -> Result<Expr, InterpreterError> {
    ev(&call(
      "TriangleCenter",
      vec![vertices.clone(), Expr::String(kind.into())],
    ))
  };
  let minus = |a: &Expr, b: &Expr| {
    call(
      "Plus",
      vec![a.clone(), call("Times", vec![Expr::Integer(-1), b.clone()])],
    )
  };
  let norm = |v: Expr| call("Norm", vec![v]);
  let half = |e: Expr| {
    call(
      "Times",
      vec![
        call("Rational", vec![Expr::Integer(1), Expr::Integer(2)]),
        e,
      ],
    )
  };
  // The construction at vertex k (0-based), the other two vertices being
  // the next and the previous one.
  let at_vertex = |k: usize| -> Result<Option<Expr>, InterpreterError> {
    let v = &pts[k];
    let next = &pts[(k + 1) % 3];
    let prev = &pts[(k + 2) % 3];
    Ok(Some(match name {
      // From the vertex to the foot of the perpendicular on the opposite
      // side.
      "Altitude" => {
        let side = minus(next, prev);
        let t = call(
          "Times",
          vec![
            call("Dot", vec![minus(v, prev), side.clone()]),
            call(
              "Power",
              vec![
                call("Dot", vec![side.clone(), side.clone()]),
                Expr::Integer(-1),
              ],
            ),
          ],
        );
        let foot =
          call("Plus", vec![prev.clone(), call("Times", vec![t, side])]);
        ev(&call(
          "Line",
          vec![Expr::List(vec![v.clone(), foot].into())],
        ))?
      }
      "Median" => {
        let mid = half(call("Plus", vec![prev.clone(), next.clone()]));
        ev(&call("Line", vec![Expr::List(vec![v.clone(), mid].into())]))?
      }
      // Along the sum of the unit vectors to the other two vertices.
      "AngleBisector" => {
        let unit = |w: &Expr| {
          let d = minus(w, v);
          call(
            "Times",
            vec![d.clone(), call("Power", vec![norm(d), Expr::Integer(-1)])],
          )
        };
        let direction = call("Plus", vec![unit(prev), unit(next)]);
        ev(&call("InfiniteLine", vec![v.clone(), direction]))?
      }
      // Of the opposite side: through its midpoint, perpendicular to it.
      "PerpendicularBisector" => {
        let mid = half(call("Plus", vec![prev.clone(), next.clone()]));
        let d = ev(&minus(next, prev))?;
        let Expr::List(dc) = &d else { return Ok(None) };
        let normal = Expr::List(
          vec![
            dc[1].clone(),
            call("Times", vec![Expr::Integer(-1), dc[0].clone()]),
          ]
          .into(),
        );
        ev(&call("InfiniteLine", vec![mid, normal]))?
      }
      _ => return Ok(None),
    }))
  };
  let radius_to = |c: &Expr| norm(minus(c, &pts[0]));
  match name {
    "Altitude" | "Median" | "AngleBisector" | "PerpendicularBisector" => {
      match which {
        None => Ok(at_vertex(1)?.unwrap()),
        Some(Expr::Identifier(a)) if a == "All" => {
          let mut all = Vec::with_capacity(3);
          for k in 0..3 {
            all.push(at_vertex(k)?.unwrap());
          }
          Ok(Expr::List(all.into()))
        }
        Some(Expr::Integer(k)) if (1..=3).contains(k) => {
          Ok(at_vertex(*k as usize - 1)?.unwrap())
        }
        _ => uneval(),
      }
    }
    _ if which.is_some() => uneval(),
    "Circumcircle" => {
      let c = center("Circumcenter")?;
      let r = radius_to(&c);
      ev(&call("Circle", vec![c, r]))
    }
    "NinePointCircle" => {
      let c = center("NinePointCenter")?;
      let r = half(radius_to(&center("Circumcenter")?));
      ev(&call("Circle", vec![c, r]))
    }
    // The inradius by Heron: Sqrt[(s - a) (s - b) (s - c)/s], brought
    // together as wolframscript writes it.
    "Incircle" => {
      let c = center("Incenter")?;
      let sides = [
        norm(minus(&pts[1], &pts[2])),
        norm(minus(&pts[2], &pts[0])),
        norm(minus(&pts[0], &pts[1])),
      ];
      let s = half(call("Plus", sides.to_vec()));
      let product = call(
        "Expand",
        vec![call(
          "Times",
          sides.iter().map(|side| minus(&s, side)).collect(),
        )],
      );
      let r = call(
        "Sqrt",
        vec![call(
          "Together",
          vec![call(
            "Times",
            vec![product, call("Power", vec![s, Expr::Integer(-1)])],
          )],
        )],
      );
      ev(&call("Circle", vec![c, r]))
    }
    "EulerLine" => {
      let line =
        Expr::List(vec![center("Centroid")?, center("Orthocenter")?].into());
      ev(&call("InfiniteLine", vec![line]))
    }
    _ => uneval(),
  }
}

/// TriangleCenter[tri] / TriangleCenter[tri, ctype] — a named center of a
/// triangle. The triangle can be Triangle[{p1, p2, p3}] or a bare vertex
/// list; ctype is one of "Centroid" (the default), "Circumcenter",
/// "Incenter", "NinePointCenter", "Orthocenter" or "SymmedianPoint".
///
/// Every supported center is the barycentric combination
/// (w1*p1 + w2*p2 + w3*p3) / (w1 + w2 + w3) whose weights are polynomial in
/// the squared side lengths (the incenter uses the side lengths themselves),
/// so exact input stays exact and the formulas work in any embedding
/// dimension.
fn compute_triangle_center(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let uneval = || Ok(unevaluated("TriangleCenter", args));
  let vertices = match &args[0] {
    Expr::FunctionCall { name, args: targs }
      if name == "Triangle" && targs.len() == 1 =>
    {
      &targs[0]
    }
    v @ Expr::List(_) => v,
    _ => return uneval(),
  };
  let Expr::List(vs) = vertices else {
    return uneval();
  };
  if vs.len() != 3 {
    return uneval();
  }
  let pts: Vec<&[Expr]> = vs
    .iter()
    .filter_map(|v| match v {
      Expr::List(c) => Some(c.as_slice()),
      _ => None,
    })
    .collect();
  if pts.len() != 3 {
    return uneval();
  }
  let d = pts[0].len();
  if d < 2 || pts.iter().any(|p| p.len() != d) {
    return uneval();
  }
  let ctype = match args.get(1) {
    None => "Centroid",
    Some(Expr::String(s)) => s.as_str(),
    Some(_) => return uneval(),
  };

  // Squared side lengths; side a is opposite vertex p1, etc.
  let a2 = dist2_nd(pts[1], pts[2]);
  let b2 = dist2_nd(pts[0], pts[2]);
  let c2 = dist2_nd(pts[0], pts[1]);

  let plus3 = |x: Expr, y: Expr, z: Expr| plus(vec![x, y, z]);
  // Law-of-cosines terms: b² + c² − a² = 2*b*c*Cos[A], and cyclic.
  let ca = plus3(b2.clone(), c2.clone(), neg(a2.clone()));
  let cb = plus3(c2.clone(), a2.clone(), neg(b2.clone()));
  let cc = plus3(a2.clone(), b2.clone(), neg(c2.clone()));

  let weights: [Expr; 3] = match ctype {
    // (p1 + p2 + p3) / 3
    "Centroid" => [Expr::Integer(1), Expr::Integer(1), Expr::Integer(1)],
    // a : b : c
    "Incenter" => [
      make_sqrt(a2.clone()),
      make_sqrt(b2.clone()),
      make_sqrt(c2.clone()),
    ],
    // a²(b² + c² − a²) : b²(c² + a² − b²) : c²(a² + b² − c²)
    "Circumcenter" => [
      insphere_times(a2.clone(), ca.clone()),
      insphere_times(b2.clone(), cb.clone()),
      insphere_times(c2.clone(), cc.clone()),
    ],
    // tan A : tan B : tan C, cleared of denominators
    "Orthocenter" => [
      insphere_times(cb.clone(), cc.clone()),
      insphere_times(ca.clone(), cc.clone()),
      insphere_times(ca.clone(), cb.clone()),
    ],
    // a²(b² + c²) − (b² − c²)², and cyclic
    "NinePointCenter" => [
      insphere_minus(
        insphere_times(a2.clone(), insphere_plus(b2.clone(), c2.clone())),
        pow(insphere_minus(b2.clone(), c2.clone()), Expr::Integer(2)),
      ),
      insphere_minus(
        insphere_times(b2.clone(), insphere_plus(c2.clone(), a2.clone())),
        pow(insphere_minus(c2.clone(), a2.clone()), Expr::Integer(2)),
      ),
      insphere_minus(
        insphere_times(c2.clone(), insphere_plus(a2.clone(), b2.clone())),
        pow(insphere_minus(a2.clone(), b2.clone()), Expr::Integer(2)),
      ),
    ],
    // a² : b² : c²
    "SymmedianPoint" => [a2.clone(), b2.clone(), c2.clone()],
    _ => return uneval(),
  };

  let total = plus3(weights[0].clone(), weights[1].clone(), weights[2].clone());
  let coords: Vec<Expr> = (0..d)
    .map(|j| {
      let num = plus3(
        insphere_times(weights[0].clone(), pts[0][j].clone()),
        insphere_times(weights[1].clone(), pts[1][j].clone()),
        insphere_times(weights[2].clone(), pts[2][j].clone()),
      );
      insphere_times(num, pow(total.clone(), Expr::Integer(-1)))
    })
    .collect();
  // With numbers for vertices wolframscript brings each coordinate
  // together: the incenter of {{0, 0}, {4, 0}, {1, 3}} has the abscissa
  // (4*(1 + Sqrt[10]))/(4 + 3*Sqrt[2] + Sqrt[10]).
  let numeric = pts
    .iter()
    .flat_map(|p| p.iter())
    .all(crate::functions::predicate_ast::is_numeric_q);
  let coords: Vec<Expr> = if numeric {
    coords
      .into_iter()
      .map(|c| call("Together", vec![c]))
      .collect()
  } else {
    coords
  };
  crate::evaluator::evaluate_expr_to_expr(&Expr::List(coords.into()))
}

/// RegionWithin[reg1, reg2] - True if reg2 is entirely within reg1
fn region_within(
  reg1: &Expr,
  reg2: &Expr,
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  use crate::evaluator::type_helpers::expr_to_number;

  let unevaluated = || Ok(unevaluated("RegionWithin", args));

  let true_expr = || Ok(bool_expr(true));
  let false_expr = || Ok(bool_expr(false));

  // Extract region info: (name, center_coords, radius_or_half_sizes)
  let parse_disk_ball = |r: &Expr| -> Option<(String, Vec<f64>, f64)> {
    if let Expr::FunctionCall { name, args: rargs } = r {
      match name.as_str() {
        "Disk" | "Ball" => {
          let (center, radius) = match rargs.len() {
            0 => {
              let dim = if name == "Disk" { 2 } else { 3 };
              (vec![0.0; dim], 1.0)
            }
            1 => {
              if let Expr::List(coords) = &rargs[0] {
                let c: Vec<f64> =
                  coords.iter().filter_map(expr_to_number).collect();
                if c.len() == coords.len() {
                  (c, 1.0)
                } else {
                  return None;
                }
              } else {
                return None;
              }
            }
            2 => {
              let c = if let Expr::List(coords) = &rargs[0] {
                let c: Vec<f64> =
                  coords.iter().filter_map(expr_to_number).collect();
                if c.len() == coords.len() {
                  c
                } else {
                  return None;
                }
              } else {
                return None;
              };
              let r = expr_to_number(&rargs[1])?;
              (c, r)
            }
            _ => return None,
          };
          Some((name.clone(), center, radius))
        }
        _ => None,
      }
    } else {
      None
    }
  };

  let parse_point = |r: &Expr| -> Option<Vec<f64>> {
    if let Expr::FunctionCall { name, args: rargs } = r
      && name == "Point"
      && rargs.len() == 1
      && let Expr::List(coords) = &rargs[0]
    {
      let c: Vec<f64> = coords.iter().filter_map(expr_to_number).collect();
      if c.len() == coords.len() {
        Some(c)
      } else {
        None
      }
    } else {
      None
    }
  };

  // Point within Disk/Ball
  if let Some(pt) = parse_point(reg2)
    && let Some((_, center, radius)) = parse_disk_ball(reg1)
    && pt.len() == center.len()
  {
    let dist_sq: f64 = pt
      .iter()
      .zip(center.iter())
      .map(|(a, b)| (a - b).powi(2))
      .sum();
    return if dist_sq <= radius * radius + 1e-10 {
      true_expr()
    } else {
      false_expr()
    };
  }

  // Disk/Ball within Disk/Ball
  if let (Some((_, c1, r1)), Some((_, c2, r2))) =
    (parse_disk_ball(reg1), parse_disk_ball(reg2))
    && c1.len() == c2.len()
  {
    let dist: f64 = c1
      .iter()
      .zip(c2.iter())
      .map(|(a, b)| (a - b).powi(2))
      .sum::<f64>()
      .sqrt();
    // reg2 is within reg1 if dist(centers) + r2 <= r1
    return if dist + r2 <= r1 + 1e-10 {
      true_expr()
    } else {
      false_expr()
    };
  }

  unevaluated()
}

/// Split a complex-shaped expression into its real and imaginary parts as
/// separate Expr values. Each Plus term either contains a single `I`
/// factor (imaginary contribution) or none (real contribution); both kinds
/// of contribution must themselves be real-valued (no `I` anywhere). When
/// any term doesn't fit, returns None and the caller leaves the input
/// unchanged. Used by `DirectedInfinity` to normalize symbolic directions
/// like `-1 + 2*Pi*I` into `(-1 + 2*Pi*I)/Sqrt[1 + 4*Pi^2]`.
pub fn split_real_imag_symbolic(expr: &Expr) -> Option<(Expr, Expr)> {
  fn pull_i_factor(e: &Expr) -> Option<Expr> {
    // If e contains `I` exactly once as a simple Times factor (or IS `I`),
    // return e/I (the real coefficient). Returns None otherwise.
    match e {
      Expr::Identifier(name) if name == "I" => Some(Expr::Integer(1)),
      Expr::FunctionCall { name, args } if name == "Times" => {
        let mut found = false;
        let mut rest: Vec<Expr> = Vec::new();
        for a in args {
          if matches!(a, Expr::Identifier(n) if n == "I") {
            if found {
              return None;
            }
            found = true;
          } else if expr_contains_imag(a) {
            return None;
          } else {
            rest.push(a.clone());
          }
        }
        if !found {
          return None;
        }
        Some(match rest.len() {
          0 => Expr::Integer(1),
          1 => rest.into_iter().next().unwrap(),
          _ => times(rest),
        })
      }
      Expr::BinaryOp {
        op: BinaryOperator::Times,
        left,
        right,
      } => {
        // Recurse with a flat list of factors.
        let mut factors: Vec<Expr> = Vec::new();
        flatten_times(left, &mut factors);
        flatten_times(right, &mut factors);
        let times_expr = times(factors);
        pull_i_factor(&times_expr)
      }
      Expr::UnaryOp {
        op: UnaryOperator::Minus,
        operand,
      } => pull_i_factor(operand).map(neg1),
      _ => None,
    }
  }
  fn flatten_times(e: &Expr, out: &mut Vec<Expr>) {
    match e {
      Expr::FunctionCall { name, args } if name == "Times" => {
        for a in args {
          flatten_times(a, out);
        }
      }
      Expr::BinaryOp {
        op: BinaryOperator::Times,
        left,
        right,
      } => {
        flatten_times(left, out);
        flatten_times(right, out);
      }
      _ => out.push(e.clone()),
    }
  }
  fn collect_plus(e: &Expr, out: &mut Vec<Expr>) {
    match e {
      Expr::FunctionCall { name, args } if name == "Plus" => {
        for a in args {
          collect_plus(a, out);
        }
      }
      Expr::BinaryOp {
        op: BinaryOperator::Plus,
        left,
        right,
      } => {
        collect_plus(left, out);
        collect_plus(right, out);
      }
      Expr::BinaryOp {
        op: BinaryOperator::Minus,
        left,
        right,
      } => {
        collect_plus(left, out);
        out.push(neg1((**right).clone()));
      }
      _ => out.push(e.clone()),
    }
  }
  let mut terms = Vec::new();
  collect_plus(expr, &mut terms);
  let mut re_terms: Vec<Expr> = Vec::new();
  let mut im_terms: Vec<Expr> = Vec::new();
  for t in terms {
    if let Some(r) = pull_i_factor(&t) {
      im_terms.push(r);
    } else {
      if expr_contains_imag(&t) {
        return None;
      }
      re_terms.push(t);
    }
  }
  fn build_plus(terms: Vec<Expr>) -> Expr {
    match terms.len() {
      0 => Expr::Integer(0),
      1 => terms.into_iter().next().unwrap(),
      _ => plus(terms),
    }
  }
  Some((build_plus(re_terms), build_plus(im_terms)))
}

/// `true` if `expr` contains the symbol `I` anywhere. Used as a guard in
/// [`split_real_imag_symbolic`] so a "real" term doesn't accidentally
/// hide an imaginary factor.
fn expr_contains_imag(expr: &Expr) -> bool {
  match expr {
    Expr::Identifier(name) if name == "I" => true,
    Expr::UnaryOp { operand, .. } => expr_contains_imag(operand),
    Expr::BinaryOp { left, right, .. } => {
      expr_contains_imag(left) || expr_contains_imag(right)
    }
    Expr::FunctionCall { args, .. } => args.iter().any(expr_contains_imag),
    Expr::List(items) => items.iter().any(expr_contains_imag),
    _ => false,
  }
}

/// The result of a `TimeConstrained` / `MemoryConstrained` call whose own
/// limit `fired` (or not) during the evaluation that gave `result`: the
/// limit's abort becomes `fallback` (evaluated) or `$Aborted`. A `CheckAbort`
/// that absorbed the abort (`PropagateAborts -> False`) lets the body finish
/// normally; any other abort, including one of an enclosing limit, unwinds.
fn constrained_result(
  result: Result<Expr, InterpreterError>,
  fired: bool,
  fallback: Option<&Expr>,
) -> Result<Expr, InterpreterError> {
  if !(fired && matches!(result, Err(InterpreterError::Abort))) {
    return result;
  }
  crate::evaluator::finish_limit_abort();
  match fallback {
    Some(f) => crate::evaluator::evaluate_expr_to_expr(f),
    None => Ok(id_expr("$Aborted")),
  }
}

/// `Infinity`, also written `DirectedInfinity[1]`.
fn is_positive_infinity(expr: &Expr) -> bool {
  match expr {
    Expr::Identifier(name) => name == "Infinity",
    Expr::FunctionCall { name, args } => {
      name == "DirectedInfinity"
        && args.len() == 1
        && matches!(args[0], Expr::Integer(1))
    }
    _ => false,
  }
}

/// `true` if `expr` contains a machine-precision Real anywhere in its
/// structure. Used by `DirectedInfinity` to distinguish exact closed-form
/// directions like `(1 + 2 I)/Sqrt[5]` from inexact ones like
/// `1. + 2. I` — only the latter should be normalized numerically.
use crate::functions::math_ast::expr_contains_real;

/// `RegionIntersection` / `RegionUnion` / `RegionDifference`. Regions that
/// obviously coincide, vanish, or are axis-aligned boxes are combined into a
/// concrete region; anything else becomes the `BooleanRegion` combination
/// Wolfram falls back to.
fn compute_region_set_op(
  name: &str,
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  let echo = || Ok(unevaluated(name, args));
  if args.is_empty() {
    crate::emit_message(&format!(
      "{name}::argm: {name} called with 0 arguments; 1 or more arguments are expected."
    ));
    return echo();
  }
  // Difference is strictly binary.
  if name == "RegionDifference" && args.len() != 2 {
    let n = args.len();
    let tag = if n == 1 { "argr" } else { "argrx" };
    let plural = if n == 1 { "argument" } else { "arguments" };
    crate::emit_message(&format!(
      "{name}::{tag}: {name} called with {n} {plural}; 2 arguments are expected."
    ));
    return echo();
  }
  // An operand that is neither a region nor a symbol is reported.
  // (Only atoms and held expressions are surely no region.)
  if let Some(bad) = args.iter().find(|a| surely_no_region(a)) {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      &format!("{name}::reg: "),
      bad,
      " is not a correctly specified region.",
    ));
    return echo();
  }
  // A symbol may stand for any region.
  if args.iter().any(|a| matches!(a, Expr::Identifier(_))) {
    return echo();
  }
  if args.len() == 1 {
    return Ok(args[0].clone());
  }

  let dimension = |r: &Expr| -> Option<i128> {
    let d = crate::evaluator::evaluate_expr_to_expr(&call1(
      "RegionEmbeddingDimension",
      r.clone(),
    ))
    .ok()?;
    match d {
      Expr::Integer(n) => Some(n),
      _ => None,
    }
  };
  let empty = |r: &Expr| -> Option<Expr> {
    dimension(r).map(|n| call1("EmptyRegion", Expr::Integer(n)))
  };
  let is_empty = |r: &Expr| matches!(r, Expr::FunctionCall { name, .. } if name == "EmptyRegion");
  let same = |a: &Expr, b: &Expr| expr_to_string(a) == expr_to_string(b);

  // Fold the operands pairwise, left to right.
  let mut acc = args[0].clone();
  for next in &args[1..] {
    acc = match name {
      "RegionUnion" if same(&acc, next) || is_empty(next) => acc,
      "RegionUnion" if is_empty(&acc) => next.clone(),
      "RegionIntersection" if same(&acc, next) => acc,
      "RegionIntersection" if is_empty(&acc) => acc,
      "RegionIntersection" if is_empty(next) => next.clone(),
      "RegionDifference" | "RegionSymmetricDifference" if same(&acc, next) => {
        match empty(&acc) {
          Some(e) => e,
          None => return echo(),
        }
      }
      // Planar mesh regions combine into a concrete mesh region.
      _ if let Some(region) =
        crate::functions::mesh_region::mesh_boolean(name, &acc, next) =>
      {
        region
      }
      "RegionIntersection" => match region_points_intersection(&acc, next)
        .or_else(|| region_box_intersection(&acc, next))
        .or_else(|| region_line_intersection(&acc, next))
        .or_else(|| region_flat_line_intersection(&acc, next))
        .or_else(|| region_infinite_lines_intersection(&acc, next))
        .or_else(|| region_polygon_intersection(&acc, next))
      {
        Some(region) => region,
        None => match boolean_region(name, &acc, next) {
          Some(r) => r,
          None => return echo(),
        },
      },
      _ => match boolean_region(name, &acc, next) {
        Some(r) => r,
        None => return echo(),
      },
    };
  }
  Ok(acc)
}

/// The common part of two intervals, or the points among those of a `Point`
/// that lie in the other region.
fn region_points_intersection(a: &Expr, b: &Expr) -> Option<Expr> {
  let head = |e: &Expr, h: &str| matches!(e, Expr::FunctionCall { name, .. } if name == h);
  let eval = |e: &Expr| crate::evaluator::evaluate_expr_to_expr(e).ok();
  if head(a, "Interval") && head(b, "Interval") {
    let common =
      eval(&call("IntervalIntersection", vec![a.clone(), b.clone()]))?;
    return match &common {
      Expr::FunctionCall { name, args } if name == "Interval" => {
        Some(if args.is_empty() {
          call1("EmptyRegion", Expr::Integer(1))
        } else {
          common.clone()
        })
      }
      _ => None,
    };
  }
  let (points, region) = if head(a, "Point") { (a, b) } else { (b, a) };
  let Expr::FunctionCall { name, args } = points else {
    return None;
  };
  let [Expr::List(coordinates)] = &args[..] else {
    return None;
  };
  if name != "Point" || coordinates.is_empty() {
    return None;
  }
  let several = coordinates.iter().all(|c| matches!(c, Expr::List(_)));
  let candidates: Vec<Expr> = if several {
    coordinates.to_vec()
  } else {
    vec![args[0].clone()]
  };
  let dimension = match &candidates[0] {
    Expr::List(c) => c.len() as i128,
    _ => return None,
  };
  let mut inside = Vec::new();
  for point in candidates {
    let member =
      eval(&call("RegionMember", vec![region.clone(), point.clone()]))?;
    match &member {
      Expr::Identifier(s) if s == "True" => inside.push(point),
      Expr::Identifier(s) if s == "False" => {}
      _ => return None,
    }
  }
  Some(match inside.len() {
    0 => call1("EmptyRegion", Expr::Integer(dimension)),
    1 => call1("Point", inside.remove(0)),
    _ => call1("Point", Expr::List(inside.into())),
  })
}

/// The `BooleanRegion[op, {…}]` form Wolfram leaves behind when a set
/// operation cannot be carried out concretely. An operand that is itself a
/// `BooleanRegion` is spliced in — its regions join the list and its
/// combiner the formula, renumbered — so nesting flattens the way Wolfram's
/// does: `RegionIntersection[Cube[], RegionIntersection[Ball[], p]]` is
/// `BooleanRegion[#1 && #2 && #3 &, {Cube[], Ball[], p}]`, and a union
/// inside an intersection keeps its parentheses, `(#1 || #2) && #3 &`.
fn boolean_region(name: &str, a: &Expr, b: &Expr) -> Option<Expr> {
  // An operand's formula over slots starting at `offset + 1`, and its
  // regions.
  let parts = |r: &Expr, offset: usize| -> (Expr, Vec<Expr>) {
    if let Expr::FunctionCall { name, args } = r
      && name == "BooleanRegion"
      && args.len() == 2
      && let Expr::Function { body } = &args[0]
      && let Expr::List(regions) = &args[1]
    {
      let slots: Vec<Expr> = (1..=regions.len())
        .map(|i| Expr::Slot(offset + i))
        .collect();
      return (
        crate::syntax::substitute_slots(body, &slots),
        regions.to_vec(),
      );
    }
    (Expr::Slot(offset + 1), vec![r.clone()])
  };
  let (fa, mut regions) = parts(a, 0);
  let (fb, regions_b) = parts(b, regions.len());
  regions.extend(regions_b);
  let formula = match name {
    "RegionUnion" => call("Or", vec![fa, fb]),
    "RegionIntersection" => call("And", vec![fa, fb]),
    "RegionDifference" => call("And", vec![fa, call1("Not", fb)]),
    "RegionSymmetricDifference" => call("Xor", vec![fa, fb]),
    _ => return None,
  };
  // And/Or are Flat, so evaluating the formula merges `(#1 && #2) && #3`.
  let formula = crate::evaluator::evaluate_expr_to_expr(&formula).ok()?;
  Some(call(
    "BooleanRegion",
    vec![
      Expr::Function {
        body: Box::new(formula),
      },
      Expr::List(regions.into()),
    ],
  ))
}

/// Intersect two axis-aligned boxes (`Rectangle`/`Cuboid`) or two `Point`s.
/// Returns `EmptyRegion` when they do not meet, and `None` for anything else.
/// Numeric 2D vertices of `Polygon[{{x, y}, …}]` and whether any coordinate
/// is a machine real, or `None` for anything else.
fn polygon_vertices(r: &Expr) -> Option<(Vec<(f64, f64)>, bool)> {
  let Expr::FunctionCall { name, args } = r else {
    return None;
  };
  if name != "Polygon" || args.len() != 1 {
    return None;
  }
  let Expr::List(points) = &args[0] else {
    return None;
  };
  let mut any_real = false;
  let mut out = Vec::with_capacity(points.len());
  for p in points {
    let Expr::List(xy) = p else { return None };
    if xy.len() != 2 {
      return None;
    }
    any_real |= xy.iter().any(|c| matches!(c, Expr::Real(_)));
    out.push((
      crate::functions::math_ast::try_eval_to_f64(&xy[0])?,
      crate::functions::math_ast::try_eval_to_f64(&xy[1])?,
    ));
  }
  (out.len() >= 3).then_some((out, any_real))
}

/// `RegionIntersection` of two machine-precision polygons when at least one
/// of them is convex: the other is clipped against it (Sutherland–Hodgman).
/// A result without area is `EmptyRegion[2]`.
fn region_polygon_intersection(a: &Expr, b: &Expr) -> Option<Expr> {
  let (pa, real_a) = polygon_vertices(a)?;
  let (pb, real_b) = polygon_vertices(b)?;
  // Exact coordinates stay symbolic.
  if !(real_a || real_b) {
    return None;
  }

  let signed_area = |p: &[(f64, f64)]| -> f64 {
    (0..p.len())
      .map(|i| {
        let (x0, y0) = p[i];
        let (x1, y1) = p[(i + 1) % p.len()];
        x0 * y1 - x1 * y0
      })
      .sum::<f64>()
      / 2.0
  };
  let is_convex = |p: &[(f64, f64)]| -> bool {
    let sign = signed_area(p).signum();
    (0..p.len()).all(|i| {
      let (x0, y0) = p[i];
      let (x1, y1) = p[(i + 1) % p.len()];
      let (x2, y2) = p[(i + 2) % p.len()];
      (x1 - x0) * (y2 - y1) * sign - (y1 - y0) * (x2 - x1) * sign >= -1e-12
    })
  };

  let (subject, clip) = if is_convex(&pb) {
    (pa, pb)
  } else if is_convex(&pa) {
    (pb, pa)
  } else {
    return None;
  };
  let orient = signed_area(&clip).signum();
  if orient == 0.0 {
    return None;
  }

  let mut poly = subject;
  for i in 0..clip.len() {
    if poly.is_empty() {
      break;
    }
    let (cx0, cy0) = clip[i];
    let (cx1, cy1) = clip[(i + 1) % clip.len()];
    // Positive when the point lies on the inner side of the clip edge.
    let side = |p: (f64, f64)| -> f64 {
      ((cx1 - cx0) * (p.1 - cy0) - (cy1 - cy0) * (p.0 - cx0)) * orient
    };
    let mut next = Vec::with_capacity(poly.len() + 1);
    for j in 0..poly.len() {
      let cur = poly[j];
      let prev = poly[(j + poly.len() - 1) % poly.len()];
      let (sc, sp) = (side(cur), side(prev));
      if (sc >= 0.0) != (sp >= 0.0) {
        let t = sp / (sp - sc);
        next
          .push((prev.0 + t * (cur.0 - prev.0), prev.1 + t * (cur.1 - prev.1)));
      }
      if sc >= 0.0 {
        next.push(cur);
      }
    }
    poly = next;
  }

  if poly.len() < 3 || signed_area(&poly).abs() < 1e-12 {
    return Some(call1("EmptyRegion", Expr::Integer(2)));
  }
  let points = poly
    .into_iter()
    .map(|(x, y)| Expr::List(vec![Expr::Real(x), Expr::Real(y)].into()))
    .collect::<Vec<_>>();
  Some(call1("Polygon", Expr::List(points.into())))
}

fn region_box_intersection(a: &Expr, b: &Expr) -> Option<Expr> {
  let corners = |r: &Expr| -> Option<(String, Vec<f64>, Vec<f64>)> {
    let Expr::FunctionCall { name, args } = r else {
      return None;
    };
    let numbers = |e: &Expr| -> Option<Vec<f64>> {
      let Expr::List(items) = e else { return None };
      items
        .iter()
        .map(crate::functions::math_ast::try_eval_to_f64)
        .collect()
    };
    match name.as_str() {
      "Point" if args.len() == 1 => {
        let p = numbers(&args[0])?;
        Some(("Point".to_string(), p.clone(), p))
      }
      "Rectangle" | "Cuboid" => {
        let lo = numbers(args.first()?)?;
        let hi = match args.get(1) {
          Some(h) => numbers(h)?,
          // A bare Rectangle[]/Cuboid[] is the unit box at the origin.
          None => lo.iter().map(|v| v + 1.0).collect(),
        };
        Some((name.clone(), lo, hi))
      }
      _ => None,
    }
  };

  let (head_a, lo_a, hi_a) = corners(a)?;
  let (head_b, lo_b, hi_b) = corners(b)?;
  if lo_a.len() != lo_b.len() {
    return None;
  }
  let dims = lo_a.len();
  let empty = call1("EmptyRegion", Expr::Integer(dims as i128));

  let lo: Vec<f64> = lo_a.iter().zip(&lo_b).map(|(x, y)| x.max(*y)).collect();
  let hi: Vec<f64> = hi_a.iter().zip(&hi_b).map(|(x, y)| x.min(*y)).collect();
  if lo.iter().zip(&hi).any(|(l, h)| l > h) {
    return Some(empty);
  }
  // Two points meet only where they coincide; a degenerate box overlap is not
  // a region Wolfram names, so leave those to BooleanRegion.
  if head_a == "Point" || head_b == "Point" {
    return Some(if lo.iter().zip(&hi).all(|(l, h)| l == h) {
      call1("Point", number_list(&lo, a))
    } else {
      empty
    });
  }
  if lo.iter().zip(&hi).any(|(l, h)| l == h) {
    return None;
  }
  Some(Expr::FunctionCall {
    name: head_a,
    args: vec![number_list(&lo, a), number_list(&hi, b)].into(),
  })
}

// ── RegionProduct ────────────────────────────────────────────────────────

/// The exact difference `a - b`, kept symbolic.
fn coord_sub(a: &Expr, b: &Expr) -> Expr {
  crate::evaluator::evaluate_expr_to_expr(&call(
    "Subtract",
    vec![a.clone(), b.clone()],
  ))
  .unwrap_or_else(|_| Expr::Integer(0))
}

/// The exact sum of a run of coordinates, kept symbolic.
fn coord_sum(terms: Vec<Expr>) -> Expr {
  crate::evaluator::evaluate_expr_to_expr(&plus(terms))
    .unwrap_or_else(|_| Expr::Integer(0))
}

/// Whether a coordinate is the exact zero every unused axis of a product
/// vector carries.
fn is_exact_zero(e: &Expr) -> bool {
  matches!(e, Expr::Integer(0))
}

/// The coordinates of a point expression.
fn point_coords(e: &Expr) -> Option<Vec<Expr>> {
  match e {
    Expr::List(items) => Some(items.iter().cloned().collect()),
    _ => None,
  }
}

/// A region as an origin and the edge vectors spanning it — the shape shared
/// by points, segments, axis-aligned boxes and parallelotopes. Regions with
/// no such description (disks, triangles, spheres) give `None`.
fn parallelotope_parts(reg: &Expr) -> Option<(Vec<Expr>, Vec<Vec<Expr>>)> {
  let Expr::FunctionCall { name, args } = reg else {
    return None;
  };
  // The unit box `Rectangle[]`/`Cuboid[]` writes only its lower corner, or
  // nothing at all for the two-dimensional one.
  let box_corners = |dim_default: usize| -> Option<(Vec<Expr>, Vec<Expr>)> {
    let lo = match args.first() {
      Some(p) => point_coords(p)?,
      None => vec![Expr::Integer(0); dim_default],
    };
    let hi = match args.get(1) {
      Some(p) => point_coords(p)?,
      None => lo
        .iter()
        .map(|c| coord_sum(vec![c.clone(), Expr::Integer(1)]))
        .collect(),
    };
    (lo.len() == hi.len()).then_some((lo, hi))
  };
  match name.as_str() {
    "Point" if args.len() == 1 => Some((point_coords(&args[0])?, Vec::new())),
    "Interval" if args.len() == 1 => {
      let ends = point_coords(&args[0])?;
      let [lo, hi] = ends.as_slice() else {
        return None;
      };
      Some((vec![lo.clone()], vec![vec![coord_sub(hi, lo)]]))
    }
    "Line" if args.len() == 1 => {
      let points = point_coords(&args[0])?;
      let [from, to] = points.as_slice() else {
        return None;
      };
      let (from, to) = (point_coords(from)?, point_coords(to)?);
      if from.len() != to.len() {
        return None;
      }
      let edge = to.iter().zip(&from).map(|(t, f)| coord_sub(t, f)).collect();
      Some((from, vec![edge]))
    }
    "Rectangle" | "Cuboid" => {
      let (lo, hi) = box_corners(if name == "Rectangle" { 2 } else { 3 })?;
      let dim = lo.len();
      let edges = (0..dim)
        .map(|axis| {
          (0..dim)
            .map(|i| {
              if i == axis {
                coord_sub(&hi[i], &lo[i])
              } else {
                Expr::Integer(0)
              }
            })
            .collect()
        })
        .collect();
      Some((lo, edges))
    }
    "Parallelogram" | "Parallelepiped" if args.len() == 2 => {
      let origin = point_coords(&args[0])?;
      let Expr::List(vectors) = &args[1] else {
        return None;
      };
      let vectors: Option<Vec<Vec<Expr>>> =
        vectors.iter().map(point_coords).collect();
      let vectors = vectors?;
      vectors
        .iter()
        .all(|v| v.len() == origin.len())
        .then_some((origin, vectors))
    }
    _ => None,
  }
}

/// The lower and upper end of a one-dimensional region, which is what a disk
/// or a triangle is swept along to make a cylinder or a prism.
fn segment_ends(reg: &Expr) -> Option<(Expr, Expr)> {
  let (origin, vectors) = parallelotope_parts(reg)?;
  let ([from], [edge]) = (origin.as_slice(), vectors.as_slice()) else {
    return None;
  };
  let [step] = edge.as_slice() else {
    return None;
  };
  Some((from.clone(), coord_sum(vec![from.clone(), step.clone()])))
}

/// The center and radius of a disk written with either of its two spellings.
fn disk_parts(reg: &Expr) -> Option<(Vec<Expr>, Expr)> {
  let Expr::FunctionCall { name, args } = reg else {
    return None;
  };
  if name != "Disk" {
    return None;
  }
  let center = match args.first() {
    Some(p) => point_coords(p)?,
    None => vec![Expr::Integer(0), Expr::Integer(0)],
  };
  if center.len() != 2 {
    return None;
  }
  let radius = args.get(1).cloned().unwrap_or(Expr::Integer(1));
  Some((center, radius))
}

/// The corners of a triangle, filling in the unit one written bare.
fn triangle_corners(reg: &Expr) -> Option<Vec<Vec<Expr>>> {
  let Expr::FunctionCall { name, args } = reg else {
    return None;
  };
  if name != "Triangle" {
    return None;
  }
  let corners = match args.first() {
    Some(p) => point_coords(p)?,
    None => {
      return Some(vec![
        vec![Expr::Integer(0), Expr::Integer(0)],
        vec![Expr::Integer(1), Expr::Integer(0)],
        vec![Expr::Integer(0), Expr::Integer(1)],
      ]);
    }
  };
  let corners: Option<Vec<Vec<Expr>>> =
    corners.iter().map(point_coords).collect();
  corners.filter(|c| c.len() == 3)
}

/// Coordinates of one space followed by coordinates of the next.
fn join_coords(a: &[Expr], b: &[Expr]) -> Expr {
  Expr::List(a.iter().chain(b).cloned().collect())
}

/// The region an origin and its edge vectors describe, named the way Wolfram
/// names it: a segment when at most one edge spans it, an axis-aligned box
/// when the edges run one per axis, and a parallelotope otherwise.
fn parallelotope_region(origin: &[Expr], vectors: &[Vec<Expr>]) -> Expr {
  let point = |coords: Vec<Expr>| Expr::List(coords.into());
  match vectors {
    [] => call1(
      "Line",
      Expr::List(vec![point(origin.to_vec()), point(origin.to_vec())].into()),
    ),
    [edge] => {
      let far = origin
        .iter()
        .zip(edge)
        .map(|(o, e)| coord_sum(vec![o.clone(), e.clone()]))
        .collect();
      call1(
        "Line",
        Expr::List(vec![point(origin.to_vec()), point(far)].into()),
      )
    }
    _ => {
      // One edge per axis, each running along that axis alone, is a box; its
      // corners are the ends of the edges, whichever way round they run.
      let dim = origin.len();
      let axis_of = |v: &Vec<Expr>| -> Option<usize> {
        let mut found = None;
        for (i, c) in v.iter().enumerate() {
          if !is_exact_zero(c) {
            if found.is_some() {
              return None;
            }
            found = Some(i);
          }
        }
        found
      };
      let axes: Option<Vec<usize>> = vectors.iter().map(axis_of).collect();
      let boxed = axes.filter(|axes| {
        axes.len() == dim && (0..dim).all(|a| axes.contains(&a))
      });
      if let Some(axes) = boxed {
        let mut lo = origin.to_vec();
        let mut hi = origin.to_vec();
        for (vector, axis) in vectors.iter().zip(axes) {
          let end = coord_sum(vec![origin[axis].clone(), vector[axis].clone()]);
          let backwards = matches!(
            crate::evaluator::evaluate_expr_to_expr(&call1("Negative", vector[axis].clone())),
            Ok(Expr::Identifier(ref s)) if s == "True"
          );
          if backwards {
            lo[axis] = end;
          } else {
            hi[axis] = end;
          }
        }
        let head = if dim == 2 { "Rectangle" } else { "Cuboid" };
        return call(head, vec![point(lo), point(hi)]);
      }
      call(
        "Parallelepiped",
        vec![
          point(origin.to_vec()),
          Expr::List(vectors.iter().cloned().map(point).collect()),
        ],
      )
    }
  }
}

/// The Cartesian product of two regions, when Wolfram names the result. The
/// coordinates of the first region come before those of the second.
fn region_product_pair(a: &Expr, b: &Expr) -> Option<Expr> {
  // A disk swept along a segment is a cylinder, a triangle swept along one a
  // prism — neither side of which is a parallelotope.
  for (disk, segment, disk_first) in [(a, b, true), (b, a, false)] {
    let (Some((center, radius)), Some((lo, hi))) =
      (disk_parts(disk), segment_ends(segment))
    else {
      continue;
    };
    let ends = |z: Expr| {
      if disk_first {
        join_coords(&center, &[z])
      } else {
        join_coords(&[z], &center)
      }
    };
    return Some(call(
      "Cylinder",
      vec![Expr::List(vec![ends(lo), ends(hi)].into()), radius],
    ));
  }
  for (triangle, segment, triangle_first) in [(a, b, true), (b, a, false)] {
    let (Some(corners), Some((lo, hi))) =
      (triangle_corners(triangle), segment_ends(segment))
    else {
      continue;
    };
    let face = |z: &Expr| -> Vec<Expr> {
      corners
        .iter()
        .map(|corner| {
          if triangle_first {
            join_coords(corner, std::slice::from_ref(z))
          } else {
            join_coords(std::slice::from_ref(z), corner)
          }
        })
        .collect()
    };
    return Some(call1(
      "Prism",
      Expr::List([face(&lo), face(&hi)].concat().into()),
    ));
  }
  let (origin_a, vectors_a) = parallelotope_parts(a)?;
  let (origin_b, vectors_b) = parallelotope_parts(b)?;
  let (dim_a, dim_b) = (origin_a.len(), origin_b.len());
  let zeros = |n: usize| vec![Expr::Integer(0); n];
  let vectors: Vec<Vec<Expr>> = vectors_a
    .iter()
    .map(|v| [v.clone(), zeros(dim_b)].concat())
    .chain(vectors_b.iter().map(|v| [zeros(dim_a), v.clone()].concat()))
    .collect();
  // A side that has collapsed to nothing — a `Line` whose ends coincide, say —
  // spans no region Wolfram names.
  if vectors.iter().any(|v| v.iter().all(is_exact_zero)) {
    return None;
  }
  Some(parallelotope_region(
    &[origin_a, origin_b].concat(),
    &vectors,
  ))
}

/// `RegionProduct[reg1, reg2, …]` — the Cartesian product of its arguments,
/// taken two at a time from the left. A product Wolfram does not name is left
/// standing over whatever has been combined so far.
fn compute_region_product(args: &[Expr]) -> Expr {
  if args.is_empty() {
    crate::emit_message(
      "RegionProduct::argm: RegionProduct called with 0 arguments; \
       1 or more arguments are expected.",
    );
    return unevaluated("RegionProduct", args);
  }
  for arg in args {
    let is_region =
      crate::evaluator::evaluate_expr_to_expr(&call1("RegionQ", arg.clone()));
    if !matches!(is_region, Ok(Expr::Identifier(ref s)) if s == "True") {
      crate::emit_message(&crate::syntax::format_message_with_expr(
        "RegionProduct::reg: ",
        arg,
        " is not a correctly specified region.",
      ));
      return unevaluated("RegionProduct", args);
    }
  }
  let mut product = args[0].clone();
  for (i, next) in args.iter().enumerate().skip(1) {
    if let Some(combined) = region_product_pair(&product, next) {
      product = combined;
    } else {
      let rest = [&[product], &args[i..]].concat();
      return unevaluated("RegionProduct", &rest);
    }
  }
  product
}

/// `RegionIntersection` of two `Line`s (2D or 3D polylines): the exact
/// points where their segments cross, as `Point[p]` / `Point[{p1, ...}]`, or
/// `EmptyRegion[n]` when they never meet. Collinear overlaps are not a point
/// set, so those (and anything symbolic) are left to `BooleanRegion`.
fn region_line_intersection(a: &Expr, b: &Expr) -> Option<Expr> {
  let polyline = |r: &Expr| -> Option<Vec<Vec<Expr>>> {
    let Expr::FunctionCall { name, args } = r else {
      return None;
    };
    if name != "Line" || args.len() != 1 {
      return None;
    }
    let Expr::List(pts) = &args[0] else {
      return None;
    };
    let pts: Option<Vec<Vec<Expr>>> = pts
      .iter()
      .map(|p| match p {
        Expr::List(c) if c.len() == 2 || c.len() == 3 => Some(c.to_vec()),
        _ => None,
      })
      .collect();
    let pts = pts?;
    let dims = pts.first()?.len();
    (pts.len() >= 2 && pts.iter().all(|p| p.len() == dims)).then_some(pts)
  };
  let pa = polyline(a)?;
  let pb = polyline(b)?;
  let dims = pa[0].len();
  if pb[0].len() != dims {
    return None;
  }

  let ev = |e: Expr| crate::evaluator::evaluate_expr_to_expr(&e).ok();
  let plus = |x: Expr, y: Expr| plus(vec![x, y]);
  let times = |x: Expr, y: Expr| times(vec![x, y]);
  let sub =
    |x: &Expr, y: &Expr| plus(x.clone(), times(Expr::Integer(-1), y.clone()));
  let sub_v = |u: &[Expr], v: &[Expr]| -> Vec<Expr> {
    u.iter().zip(v).map(|(x, y)| sub(x, y)).collect()
  };
  let dot = |u: &[Expr], v: &[Expr]| -> Expr {
    crate::helpers::plus(
      u.iter()
        .zip(v)
        .map(|(x, y)| times(x.clone(), y.clone()))
        .collect(),
    )
  };
  let cross = |u: &[Expr], v: &[Expr]| -> Vec<Expr> {
    let c = |i: usize, j: usize| {
      sub(
        &times(u[i].clone(), v[j].clone()),
        &times(u[j].clone(), v[i].clone()),
      )
    };
    vec![c(1, 2), c(2, 0), c(0, 1)]
  };
  let pad = |p: &[Expr]| -> Vec<Expr> {
    let mut v = p.to_vec();
    v.resize(3, Expr::Integer(0));
    v
  };
  let is_true = |e: Expr| -> Option<bool> {
    match ev(e)? {
      Expr::Identifier(ref s) if s == "True" => Some(true),
      Expr::Identifier(ref s) if s == "False" => Some(false),
      _ => None,
    }
  };
  let is_zero = |e: &Expr| -> Option<bool> {
    is_true(call("Equal", vec![e.clone(), Expr::Integer(0)]))
  };

  let mut points: Vec<Vec<Expr>> = Vec::new();
  for sa in pa.windows(2) {
    for sb in pb.windows(2) {
      let (p, q) = (pad(&sa[0]), pad(&sb[0]));
      let d = sub_v(&pad(&sa[1]), &p);
      let e = sub_v(&pad(&sb[1]), &q);
      let w = sub_v(&q, &p);
      let n = cross(&d, &e);
      let nn = ev(dot(&n, &n))?;
      if is_zero(&nn)? {
        // Parallel: disjoint is empty, collinear needs a segment overlap.
        let wd = cross(&w, &d);
        if is_zero(&ev(dot(&wd, &wd))?)? {
          return None;
        }
        continue;
      }
      // Skew lines never meet; coplanar ones meet at p + t d.
      if !is_zero(&ev(dot(&w, &n))?)? {
        continue;
      }
      let t = ev(times(
        dot(&cross(&w, &e), &n),
        pow(nn.clone(), Expr::Integer(-1)),
      ))?;
      let s = ev(times(dot(&cross(&w, &d), &n), pow(nn, Expr::Integer(-1))))?;
      let within = |x: &Expr| -> Option<bool> {
        Some(
          is_true(call("GreaterEqual", vec![x.clone(), Expr::Integer(0)]))?
            && is_true(call("LessEqual", vec![x.clone(), Expr::Integer(1)]))?,
        )
      };
      if !(within(&t)? && within(&s)?) {
        continue;
      }
      let pt: Option<Vec<Expr>> = (0..dims)
        .map(|i| ev(plus(p[i].clone(), times(t.clone(), d[i].clone()))))
        .collect();
      let pt = pt?;
      let key = expr_to_string(&Expr::List(pt.clone().into()));
      if !points
        .iter()
        .any(|q| expr_to_string(&Expr::List(q.clone().into())) == key)
      {
        points.push(pt);
      }
    }
  }
  if points.is_empty() {
    return Some(call1("EmptyRegion", Expr::Integer(dims as i128)));
  }
  // Wolfram lists the crossings in reverse canonical order, and as a
  // multi-point `Point[{p1, …}]` even when there is only one — except for a
  // single inexact crossing, which is a plain `Point[p]`.
  let inexact = points
    .iter()
    .flatten()
    .any(|c| matches!(c, Expr::Real(_) | Expr::BigFloat(..)));
  if inexact && points.len() == 1 {
    return Some(call1("Point", Expr::List(points.remove(0).into())));
  }
  let list = Expr::List(
    points
      .into_iter()
      .map(|p| Expr::List(p.into()))
      .collect::<Vec<_>>()
      .into(),
  );
  Some(call1("Point", ev(call1("Reverse", call1("Sort", list)))?))
}

/// Render coordinates back as integers when the source region used integers,
/// so `Rectangle[{0, 0}, {2, 2}]` does not come back with `0.` corners.
fn number_list(values: &[f64], source: &Expr) -> Expr {
  let exact = !expr_to_string(source).contains('.');
  Expr::List(
    values
      .iter()
      .map(|v| {
        if exact && v.fract() == 0.0 {
          Expr::Integer(*v as i128)
        } else {
          Expr::Real(*v)
        }
      })
      .collect(),
  )
}

/// One field of a symbol's `Information` record, as
/// `Information[sym, "Property"]` reports it.
fn information_property(sym: &str, property: &str) -> Expr {
  // A built-in's record is assembled from functions.csv rather than from
  // the user stores. (Its `Usage` is Woxi's own description; wolframscript
  // answers with the Wolfram Language's documentation text, which Woxi
  // does not ship.)
  if let Some(info) = crate::evaluator::get_builtin_function_info(sym) {
    return match property {
      "Usage" => str_expr(info.description),
      "Attributes" => Expr::List(
        get_builtin_attributes(sym)
          .to_vec()
          .into_iter()
          .map(id_expr)
          .collect(),
      ),
      "FullName" => Expr::String(format!("System`{sym}")),
      _ => call(
        "Missing",
        vec![str_expr("UnknownProperty"), str_expr(property)],
      ),
    };
  }
  let record = format_user_information(
    sym,
    crate::ENV.with(|e| e.borrow().get(sym).cloned()),
    crate::FUNC_ATTRS.with(|m| m.borrow().get(sym).copied()),
    true,
  );
  let rendered = expr_to_string(&record);
  let fields = rendered
    .trim_start_matches("InformationData[<|")
    .trim_end_matches("|>]");
  // The record is one flat `key -> value` list; split on the separators that
  // are not nested inside a value.
  let mut depth = 0i32;
  let mut entries: Vec<String> = Vec::new();
  let mut current = String::new();
  for c in fields.chars() {
    match c {
      // Only brackets nest: the `->` in every entry would otherwise read
      // as a closing angle.
      '[' | '{' => depth += 1,
      ']' | '}' => depth -= 1,
      ',' if depth == 0 => {
        entries.push(std::mem::take(&mut current));
        continue;
      }
      _ => {}
    }
    current.push(c);
  }
  entries.push(current);
  for entry in entries {
    if let Some((key, value)) = entry.split_once(" -> ")
      && key.trim() == property
    {
      let value = value.trim();
      // `Usage` and `FullName` are text; the rest are expressions.
      if property == "Usage" || property == "FullName" {
        return str_expr(value);
      }
      return crate::syntax::string_to_expr(value)
        .unwrap_or_else(|_| Expr::Raw(value.to_string()));
    }
  }
  call(
    "Missing",
    vec![str_expr("UnknownProperty"), str_expr(property)],
  )
}

/// An `InfiniteLine` or `InfinitePlane` as an affine flat: a base point and
/// its spanning direction vectors. Accepts both the through-points forms
/// (`InfiniteLine[{p, q}]`, `InfinitePlane[{p, q, r}]`) and the
/// point-plus-directions forms (`InfiniteLine[p, v]`, `InfinitePlane[p, {u, v}]`).
fn affine_flat(region: &Expr) -> Option<(Vec<Expr>, Vec<Vec<Expr>>)> {
  let Expr::FunctionCall { name, args } = region else {
    return None;
  };
  let k = match name.as_str() {
    "InfiniteLine" => 1,
    "InfinitePlane" => 2,
    _ => return None,
  };
  let vector = |e: &Expr| -> Option<Vec<Expr>> {
    match e {
      Expr::List(c)
        if !c.is_empty() && c.iter().all(|x| !matches!(x, Expr::List(_))) =>
      {
        Some(c.to_vec())
      }
      _ => None,
    }
  };
  let sub = |u: &[Expr], v: &[Expr]| -> Vec<Expr> {
    u.iter()
      .zip(v)
      .map(|(x, y)| minus2(x.clone(), y.clone()))
      .collect()
  };
  let (origin, dirs) = match args.as_ref() {
    [Expr::List(pts)] if pts.len() == k + 1 => {
      let pts: Vec<Vec<Expr>> =
        pts.iter().map(vector).collect::<Option<_>>()?;
      let dirs = pts[1..].iter().map(|p| sub(p, &pts[0])).collect();
      (pts[0].clone(), dirs)
    }
    [p, v] if k == 1 => (vector(p)?, vec![vector(v)?]),
    [p, Expr::List(vs)] if k == 2 && vs.len() == 2 => {
      (vector(p)?, vs.iter().map(vector).collect::<Option<_>>()?)
    }
    _ => return None,
  };
  let n = origin.len();
  (dirs.iter().all(|d| d.len() == n)).then_some((origin, dirs))
}

/// The orthogonal projection of `w` onto the span of `dirs` (one or two
/// linearly independent vectors), solved exactly from the Gram system so
/// exact input stays exact. `None` for degenerate (dependent) directions.
fn project_onto_span(dirs: &[Vec<Expr>], w: &[Expr]) -> Option<Vec<Expr>> {
  let ev = |e: Expr| crate::evaluator::evaluate_expr_to_expr(&e).ok();
  let dot = |u: &[Expr], v: &[Expr]| -> Expr {
    plus(
      u.iter()
        .zip(v)
        .map(|(x, y)| times2(x.clone(), y.clone()))
        .collect(),
    )
  };
  let is_zero = |e: &Expr| -> Option<bool> {
    match ev(call("Equal", vec![e.clone(), Expr::Integer(0)]))? {
      Expr::Identifier(ref s) if s == "True" => Some(true),
      Expr::Identifier(ref s) if s == "False" => Some(false),
      _ => None,
    }
  };
  let coefs: Vec<Expr> = match dirs {
    [d] => {
      let dd = ev(dot(d, d))?;
      if is_zero(&dd)? {
        return None;
      }
      vec![div2(dot(d, w), dd)]
    }
    [u, v] => {
      let (a, b, c) = (dot(u, u), dot(u, v), dot(v, v));
      let det = ev(minus2(
        times2(a.clone(), c.clone()),
        times2(b.clone(), b.clone()),
      ))?;
      if is_zero(&det)? {
        return None;
      }
      let (uw, vw) = (dot(u, w), dot(v, w));
      vec![
        div2(
          minus2(times2(c, uw.clone()), times2(b.clone(), vw.clone())),
          det.clone(),
        ),
        div2(minus2(times2(a, vw), times2(b, uw)), det),
      ]
    }
    _ => return None,
  };
  (0..w.len())
    .map(|i| {
      ev(plus(
        coefs
          .iter()
          .zip(dirs)
          .map(|(c, d)| times2(c.clone(), d[i].clone()))
          .collect(),
      ))
    })
    .collect()
}

/// `RegionNearest` for an `InfiniteLine` / `InfinitePlane`: the foot of the
/// perpendicular from `point` onto the flat.
fn affine_flat_nearest(region: &Expr, point: &Expr) -> Option<Expr> {
  let (origin, dirs) = affine_flat(region)?;
  let Expr::List(pt) = point else {
    return None;
  };
  if pt.len() != origin.len() {
    return None;
  }
  let w: Vec<Expr> = pt
    .iter()
    .zip(&origin)
    .map(|(p, o)| minus2(p.clone(), o.clone()))
    .collect();
  let proj = project_onto_span(&dirs, &w)?;
  let nearest: Vec<Expr> = origin
    .iter()
    .zip(proj)
    .map(|(o, p)| plus2(o.clone(), p))
    .collect();
  crate::evaluator::evaluate_expr_to_expr(&Expr::List(nearest.into())).ok()
}

/// `RegionIntersection` of two `InfiniteLine`s in any dimension: the
/// single crossing as `Point[p]`, or `EmptyRegion[n]` when the lines are
/// parallel or skew. Coincident lines (and anything symbolic) are left to
/// `BooleanRegion`.
fn region_infinite_lines_intersection(a: &Expr, b: &Expr) -> Option<Expr> {
  let line = |r: &Expr| -> Option<(Vec<Expr>, Vec<Expr>)> {
    match r {
      Expr::FunctionCall { name, .. } if name == "InfiniteLine" => {
        let (origin, mut dirs) = affine_flat(r)?;
        (dirs.len() == 1).then(|| (origin, dirs.remove(0)))
      }
      _ => None,
    }
  };
  let (p, d) = line(a)?;
  let (q, e) = line(b)?;
  let dims = p.len();
  if q.len() != dims {
    return None;
  }

  let ev = |e: Expr| crate::evaluator::evaluate_expr_to_expr(&e).ok();
  let dot = |u: &[Expr], v: &[Expr]| -> Option<Expr> {
    ev(plus(
      u.iter()
        .zip(v)
        .map(|(x, y)| times2(x.clone(), y.clone()))
        .collect(),
    ))
  };
  let is_true = |e: Expr| -> Option<bool> {
    match ev(e)? {
      Expr::Identifier(ref s) if s == "True" => Some(true),
      Expr::Identifier(ref s) if s == "False" => Some(false),
      _ => None,
    }
  };
  // `Chop` absorbs the rounding noise of inexact input.
  let is_zero =
    |e: Expr| is_true(call("Equal", vec![call1("Chop", e), Expr::Integer(0)]));

  let w: Vec<Expr> = q
    .iter()
    .zip(&p)
    .map(|(x, y)| minus2(x.clone(), y.clone()))
    .collect();
  let (dd, de, ee) = (dot(&d, &d)?, dot(&d, &e)?, dot(&e, &e)?);
  let (wd, we) = (dot(&w, &d)?, dot(&w, &e)?);
  // Normal equations of p + t d == q + s e:
  //   t (d.d) - s (d.e) == w.d,  t (d.e) - s (e.e) == w.e.
  let det = ev(minus2(
    times2(de.clone(), de.clone()),
    times2(dd.clone(), ee.clone()),
  ))?;
  if is_zero(det.clone())? {
    // Parallel: distinct lines never meet, coincident ones overlap.
    let wd2 = ev(minus2(
      times2(dd.clone(), dot(&w, &w)?),
      times2(wd.clone(), wd.clone()),
    ))?;
    if is_zero(wd2)? {
      return None;
    }
    return Some(call1("EmptyRegion", Expr::Integer(dims as i128)));
  }
  let t = ev(div2(minus2(times2(de, we), times2(ee.clone(), wd)), det))?;
  let pt: Vec<Expr> = p
    .iter()
    .zip(&d)
    .map(|(x, y)| ev(plus2(x.clone(), times2(t.clone(), y.clone()))))
    .collect::<Option<_>>()?;
  // Skew lines (3D and up): the closest point of one is off the other.
  let off: Vec<Expr> = pt
    .iter()
    .zip(&q)
    .map(|(x, y)| minus2(x.clone(), y.clone()))
    .collect();
  let off_e = dot(&off, &e)?;
  let residual = ev(minus2(
    times2(ee, dot(&off, &off)?),
    times2(off_e.clone(), off_e),
  ))?;
  if !is_zero(residual)? {
    return Some(call1("EmptyRegion", Expr::Integer(dims as i128)));
  }
  Some(call1("Point", Expr::List(pt.into())))
}

/// `RegionIntersection` of an `InfiniteLine` / `InfinitePlane` with a
/// `Line` (polyline): the points where its segments cross the flat, as a
/// multi-point `Point[{p1, …}]` (even for one inexact crossing) or an
/// `EmptyRegion`. `None` (left symbolic) when a segment lies inside the flat.
fn region_flat_line_intersection(a: &Expr, b: &Expr) -> Option<Expr> {
  let (flat, line) = if affine_flat(a).is_some() {
    (a, b)
  } else {
    (b, a)
  };
  let (origin, dirs) = affine_flat(flat)?;
  let Expr::FunctionCall { name, args } = line else {
    return None;
  };
  if name != "Line" || args.len() != 1 {
    return None;
  }
  let Expr::List(pts) = &args[0] else {
    return None;
  };
  let dims = origin.len();
  let pts: Vec<Vec<Expr>> = pts
    .iter()
    .map(|p| match p {
      Expr::List(c) if c.len() == dims => Some(c.to_vec()),
      _ => None,
    })
    .collect::<Option<_>>()?;
  if pts.len() < 2 {
    return None;
  }

  let ev = |e: Expr| crate::evaluator::evaluate_expr_to_expr(&e).ok();
  let sub = |u: &[Expr], v: &[Expr]| -> Vec<Expr> {
    u.iter()
      .zip(v)
      .map(|(x, y)| minus2(x.clone(), y.clone()))
      .collect()
  };
  let dot = |u: &[Expr], v: &[Expr]| -> Expr {
    plus(
      u.iter()
        .zip(v)
        .map(|(x, y)| times2(x.clone(), y.clone()))
        .collect(),
    )
  };
  let is_true = |e: Expr| -> Option<bool> {
    match ev(e)? {
      Expr::Identifier(ref s) if s == "True" => Some(true),
      Expr::Identifier(ref s) if s == "False" => Some(false),
      _ => None,
    }
  };
  // `Chop` absorbs the rounding noise of inexact input.
  let is_zero =
    |e: Expr| is_true(call("Equal", vec![call1("Chop", e), Expr::Integer(0)]));
  // The component of a vector orthogonal to the flat.
  let normal_part = |w: &[Expr]| -> Option<Vec<Expr>> {
    let proj = project_onto_span(&dirs, w)?;
    sub(w, &proj).into_iter().map(ev).collect()
  };

  let mut points: Vec<Vec<Expr>> = Vec::new();
  for seg in pts.windows(2) {
    let d = sub(&seg[1], &seg[0]);
    let r0 = normal_part(&sub(&seg[0], &origin))?;
    let rd = normal_part(&d)?;
    let rdrd = ev(dot(&rd, &rd))?;
    if is_zero(rdrd.clone())? {
      // Parallel: a segment inside the flat is a segment overlap.
      if is_zero(dot(&r0, &r0))? {
        return None;
      }
      continue;
    }
    // Solve r0 + t rd == 0 in the least-squares sense, then check it holds.
    let t = ev(div2(times2(Expr::Integer(-1), dot(&rd, &r0)), rdrd))?;
    let residual: Vec<Expr> = r0
      .iter()
      .zip(&rd)
      .map(|(x, y)| plus2(x.clone(), times2(t.clone(), y.clone())))
      .collect();
    if !is_zero(ev(dot(&residual, &residual))?)? {
      continue;
    }
    if !(is_true(call("GreaterEqual", vec![t.clone(), Expr::Integer(0)]))?
      && is_true(call("LessEqual", vec![t.clone(), Expr::Integer(1)]))?)
    {
      continue;
    }
    let pt: Vec<Expr> = (0..dims)
      .map(|i| ev(plus2(seg[0][i].clone(), times2(t.clone(), d[i].clone()))))
      .collect::<Option<_>>()?;
    let key = expr_to_string(&Expr::List(pt.clone().into()));
    if !points
      .iter()
      .any(|q| expr_to_string(&Expr::List(q.clone().into())) == key)
    {
      points.push(pt);
    }
  }
  if points.is_empty() {
    return Some(call1("EmptyRegion", Expr::Integer(dims as i128)));
  }
  let list = Expr::List(
    points
      .into_iter()
      .map(|p| Expr::List(p.into()))
      .collect::<Vec<_>>()
      .into(),
  );
  // The crossings come in the order of the line's segments.
  Some(call1("Point", list))
}

/// An infinite or indeterminate quantity, possibly with a numeric factor
/// (`-Infinity`).
fn infinite_value(e: &Expr) -> bool {
  match e {
    Expr::Identifier(v) => {
      matches!(v.as_str(), "ComplexInfinity" | "Indeterminate" | "Infinity")
    }
    Expr::FunctionCall { name, args } => match name.as_str() {
      "DirectedInfinity" => args.len() == 1,
      "Times" => {
        args.iter().any(infinite_value)
          && args.iter().all(|a| {
            infinite_value(a)
              || crate::functions::predicate_ast::is_numeric_q(a)
          })
      }
      _ => false,
    },
    Expr::BinaryOp {
      op: crate::syntax::BinaryOperator::Times,
      left,
      right,
    } => {
      (infinite_value(left) || infinite_value(right))
        && [left, right].iter().all(|a| {
          infinite_value(a) || crate::functions::predicate_ast::is_numeric_q(a)
        })
    }
    Expr::UnaryOp { operand, .. } => infinite_value(operand),
    _ => false,
  }
}

/// The measure of the box between two corners: `Abs` of the product of the
/// sides, an even number of negative first terms turned positive.
fn box_measure(p1: &[Expr], p2: &[Expr]) -> Result<Expr, InterpreterError> {
  let differences = p1
    .iter()
    .zip(p2)
    .map(|(a, b)| {
      crate::evaluator::evaluate_expr_to_expr(&plus(vec![
        b.clone(),
        neg(a.clone()),
      ]))
    })
    .collect::<Result<Vec<_>, _>>()?;
  let negative = |side: &Expr| {
    crate::functions::polynomial_ast::collect_additive_terms(side)
      .into_iter()
      .find(|t| !crate::functions::predicate_ast::is_numeric_q(t))
      .is_some_and(|t| {
        crate::functions::polynomial_ast::collect_multiplicative_factors(&t)
          .first()
          .and_then(crate::functions::math_ast::expr_to_rational)
          .is_some_and(|(n, _)| n < 0)
      })
  };
  let even = differences
    .iter()
    .filter(|d| negative(d))
    .count()
    .is_multiple_of(2);
  let sides = differences
    .into_iter()
    .map(|side| {
      if even && negative(&side) {
        crate::evaluator::evaluate_function_call_ast("Expand", &[neg(side)])
      } else {
        Ok(side)
      }
    })
    .collect::<Result<Vec<_>, _>>()?;
  let product = crate::evaluator::evaluate_expr_to_expr(&times(sides))?;
  crate::evaluator::evaluate_expr_to_expr(&call1("Abs", product))
}
