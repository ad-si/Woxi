use super::*;
use crate::functions::math_ast::bigfloat_fast::FastTranscendental;
use crate::functions::math_ast::{
  expr_to_rational, gcd_i128, make_rational, make_sqrt, rat_reduce,
};

/// Columnwise quartile-family statistic for a matrix argument.
///
/// `Quartiles`, `InterquartileRange`, `QuartileDeviation`, and
/// `QuartileSkewness` of a rectangular matrix (a list of equal-length lists)
/// are computed per column, matching wolframscript (e.g.
/// `InterquartileRange[{{1,10},{2,20},{3,30},{4,40}}]` → `{2, 20}`). Returns
/// `None` when the single argument is not such a matrix, leaving the
/// scalar/vector path to handle it.
/// True for an explicit numeric literal: integer, big integer, machine real, or
/// an exact `Rational[_, _]`. Symbolic constants (Pi, E, …) are not included.
fn is_numeric_literal(e: &Expr) -> bool {
  matches!(e, Expr::Integer(_) | Expr::Real(_) | Expr::BigInteger(_))
    || matches!(e, Expr::FunctionCall { name, .. } if name == "Rational")
}

/// True if `param` is a usable Quantile parameter specification: the 2 x 2
/// matrix `{{a, b}, {c, d}}` or a bare pair of "plot point" parameters.
fn is_quantile_param(param: &Expr) -> bool {
  let numeric =
    |e: &Expr| crate::functions::math_ast::try_eval_to_f64(e).is_some();
  match param {
    Expr::List(rows) if rows.len() == 2 => {
      if rows.iter().all(numeric) {
        return true;
      }
      rows.iter().all(
        |r| matches!(r, Expr::List(inner) if inner.len() == 2 && inner.iter().all(numeric)),
      )
    }
    _ => false,
  }
}

/// The three quartiles of `data` under the Quantile parameters `param`, or
/// `None` if any of them stays symbolic (a non-numeric column, say).
fn quartiles_with_params(
  data: &Expr,
  param: &Expr,
) -> Result<Option<Vec<Expr>>, InterpreterError> {
  let mut out = Vec::with_capacity(3);
  for (qn, qd) in [(1i128, 4i128), (1, 2), (3, 4)] {
    let call = call(
      "Quantile",
      vec![data.clone(), make_rational(qn, qd), param.clone()],
    );
    let v = crate::evaluator::evaluate_expr_to_expr(&call)?;
    if matches!(&v, Expr::FunctionCall { name, .. } if name == "Quantile") {
      return Ok(None);
    }
    out.push(v);
  }
  Ok(Some(out))
}

/// `Quartiles[data, param]` and friends: the parametric two-argument forms,
/// built on Quantile. `combine` turns the three quartiles into the result.
fn quartile_stat_with_params(
  name: &str,
  args: &[Expr],
  combine: impl Fn(&Expr, &Expr, &Expr) -> Expr,
) -> Option<Result<Expr, InterpreterError>> {
  let [data, param] = args else {
    return None;
  };
  // A symbol may still be data; other atoms are no array.
  if !matches!(data, Expr::List(_) | Expr::Identifier(_))
    && !matches!(data, Expr::FunctionCall { .. })
  {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      &format!("{name}::rectt: Rectangular array expected at position 1 in "),
      &unevaluated(name, args),
      ".",
    ));
    return Some(Ok(unevaluated(name, args)));
  }
  if !matches!(data, Expr::List(_)) {
    return Some(Ok(unevaluated(name, args)));
  }
  if !is_quantile_param(param) {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      &format!("{name}::parm: The Quantile parameters "),
      param,
      " should be given as a 2 x 2 matrix of real numbers {{a,b},{c,d}} or as a pair of real plot point parameters {a,b}.",
    ));
    return Some(Ok(unevaluated(name, args)));
  }
  // A matrix of data is handled column by column, like the one-argument form.
  if let Expr::List(items) = data
    && !items.is_empty()
    && items.iter().all(|i| matches!(i, Expr::List(_)))
  {
    return columnwise_quartile_stat(name, args);
  }
  match quartiles_with_params(data, param) {
    Err(e) => Some(Err(e)),
    Ok(None) => Some(Ok(unevaluated(name, args))),
    Ok(Some(q)) => {
      let combined = combine(&q[0], &q[1], &q[2]);
      Some(crate::evaluator::evaluate_expr_to_expr(&combined))
    }
  }
}

fn columnwise_quartile_stat(
  name: &str,
  args: &[Expr],
) -> Option<Result<Expr, InterpreterError>> {
  let (Expr::List(items), rest) = (&args[0], &args[1..]) else {
    return None;
  };
  if items.is_empty() || !items.iter().all(|i| matches!(i, Expr::List(_))) {
    return None;
  }
  let rows: Vec<&[Expr]> = items
    .iter()
    .filter_map(|i| match i {
      Expr::List(r) => Some(r.as_ref()),
      _ => None,
    })
    .collect();
  let ncols = rows[0].len();
  if ncols == 0 || !rows.iter().all(|r| r.len() == ncols) {
    return None;
  }
  let mut out = Vec::with_capacity(ncols);
  for c in 0..ncols {
    let col: Vec<Expr> = rows.iter().map(|r| r[c].clone()).collect();
    let mut call_args = vec![Expr::List(col.into())];
    call_args.extend(rest.iter().cloned());
    let call = call(name, call_args);
    match crate::evaluator::evaluate_expr_to_expr(&call) {
      // A still-symbolic result means a column wasn't numeric; leave the whole
      // call unevaluated rather than emitting a half-symbolic list.
      Ok(v) if matches!(&v, Expr::FunctionCall { name: n, .. } if n == name) => {
        return Some(Ok(unevaluated(name, args)));
      }
      Ok(v) => out.push(v),
      Err(e) => return Some(Err(e)),
    }
  }
  Some(Ok(Expr::List(out.into())))
}

/// Flatten `expr` into the coordinate points `CoordinateBounds`/
/// `CoordinateBoundingBox` measure. The argument need not be a flat list of
/// points — e.g. `Cases[…, Polygon[x_] :> x, Infinity]` produces a list of
/// polygons' vertex lists — so a "point" is taken to be the innermost list
/// level: any `List` none of whose elements is itself a `List`. Everything
/// above that level is recursed into regardless of depth.
fn flatten_coordinate_points(expr: &Expr, out: &mut Vec<Vec<Expr>>) {
  if let Expr::List(items) = expr {
    if !items.is_empty() && items.iter().all(|it| !matches!(it, Expr::List(_)))
    {
      out.push(items.to_vec());
    } else {
      for it in items {
        flatten_coordinate_points(it, out);
      }
    }
  }
}

/// The shape rules of the correlation-like distances: an argument deeper
/// than a vector is `::nv`, two vectors of different lengths `::bldim`.
/// The refused call, unevaluated, or `None`.
fn vector_distance_shape_check(name: &str, args: &[Expr]) -> Option<Expr> {
  if let Some(refused) = vector_argument_depth_check(name, args) {
    return Some(refused);
  }
  if let (Expr::List(u), Expr::List(v)) = (&args[0], &args[1])
    && !u.is_empty()
    && !v.is_empty()
    && u.len() != v.len()
  {
    return Some(crate::functions::math_ast::numerical::distance_bldim(
      name, args,
    ));
  }
  None
}

/// `::nv` for an argument of a distance or dissimilarity deeper than a
/// vector; the refused call, unevaluated, or `None`.
pub(crate) fn vector_argument_depth_check(
  name: &str,
  args: &[Expr],
) -> Option<Expr> {
  use crate::syntax::MessagePiece;
  {
    for (i, a) in args.iter().enumerate() {
      if let Expr::List(items) = a
        && items.iter().any(|x| matches!(x, Expr::List(_)))
      {
        crate::emit_message(&crate::syntax::format_message_pieces(&[
          MessagePiece::Text(format!("{name}::nv: The argument ")),
          MessagePiece::Expr(a),
          MessagePiece::Text(format!(" at position {} of ", i + 1)),
          MessagePiece::Expr(&unevaluated(name, args)),
          MessagePiece::Text(" should be a number or vector.".to_string()),
        ]));
        return Some(unevaluated(name, args));
      }
    }
  }
  None
}

/// The Bray-Curtis distance `num/den`, infinite when the total vanishes.
fn quotient_or_infinity(
  num: Expr,
  den: &Expr,
) -> Result<Expr, InterpreterError> {
  let den = evaluate_expr_to_expr(den)?;
  if matches!(den, Expr::Integer(0)) || matches!(den, Expr::Real(0.0)) {
    return Ok(id_expr("Infinity"));
  }
  evaluate_expr_to_expr(&div2(num, den))
}

/// Whether the `property` of `distribution` left of its support is a machine
/// number when one is given.
fn machine_outside_support(property: &str, distribution: &str) -> bool {
  match distribution {
    "BirnbaumSaundersDistribution"
    | "FrechetDistribution"
    | "LevyDistribution"
    | "LogLogisticDistribution"
    | "SinghMaddalaDistribution"
    | "ParetoDistribution"
    | "WeibullDistribution"
    | "CoxianDistribution" => property == "PDF",
    "BetaPrimeDistribution"
    | "FRatioDistribution"
    | "HotellingTSquareDistribution"
    | "InverseGaussianDistribution" => {
      matches!(property, "PDF" | "HazardFunction")
    }
    "HypoexponentialDistribution" => property != "HazardFunction",
    "ChiDistribution"
    | "DagumDistribution"
    | "ErlangDistribution"
    | "HalfNormalDistribution"
    | "InverseChiSquareDistribution"
    | "InverseGammaDistribution"
    | "LogGammaDistribution"
    | "NakagamiDistribution"
    | "NoncentralChiSquareDistribution"
    | "PowerDistribution"
    | "RiceDistribution"
    | "GammaDistribution"
    | "BetaDistribution"
    | "ChiSquareDistribution"
    | "UniformSumDistribution"
    | "BatesDistribution"
    | "LogNormalDistribution" => true,
    _ => false,
  }
}

/// The value of the survival function, 1, when `x` lies left of the support
/// of `distribution`.
fn left_of_support(
  distribution: &str,
  parameters: &[Expr],
  x: &Expr,
) -> Option<f64> {
  let value = crate::functions::math_ast::try_eval_to_f64;
  let parameters: Vec<f64> =
    parameters.iter().map(value).collect::<Option<_>>()?;
  // The parameter the support starts at (0 when there is none), and how
  // many there can be.
  let (start, counts) = match distribution {
    "LevyDistribution" => (Some(0), 2..=2),
    "LogGammaDistribution" => (Some(2), 3..=3),
    "ParetoDistribution" => (Some(0), 2..=2),
    "WeibullDistribution" | "FrechetDistribution" => (Some(2), 2..=3),
    "ChiDistribution"
    | "HalfNormalDistribution"
    | "InverseChiSquareDistribution"
    | "UniformSumDistribution"
    | "BatesDistribution"
    | "ChiSquareDistribution" => (None, 1..=1),
    "HypoexponentialDistribution" => (None, 1..=usize::MAX),
    "DagumDistribution" | "SinghMaddalaDistribution" => (None, 3..=3),
    _ => (None, 2..=2),
  };
  let valid = distribution == "LogNormalDistribution"
    || distribution == "LevyDistribution"
    || parameters
      .iter()
      .enumerate()
      .all(|(i, p)| *p > 0.0 || start == Some(i));
  let start = start
    .and_then(|i| parameters.get(i))
    .copied()
    .unwrap_or(0.0);
  (valid && counts.contains(&parameters.len()) && value(x)? < start)
    .then_some(1.0)
}

/// A `PDF`, `CDF`, `SurvivalFunction` or `HazardFunction` left of the support
/// of a distribution with machine numbers, where it is a machine number.
pub(crate) fn machine_zero(name: &str, args: &[Expr]) -> Option<Expr> {
  let [
    Expr::FunctionCall {
      name: distribution,
      args: parameters,
    },
    x,
  ] = args
  else {
    return None;
  };
  // (The rates of a hypoexponential distribution are in a list.)
  // (`UniformSumDistribution[n]` has become one over `{0, 1}`.)
  let unit = |p: &Expr| {
    matches!(p, Expr::List(range)
      if matches!(range[..], [Expr::Integer(0), Expr::Integer(1)]))
  };
  let parameters: Vec<Expr> = parameters
    .iter()
    .filter(|p| !(distribution == "UniformSumDistribution" && unit(p)))
    .flat_map(|p| match p {
      Expr::List(items) if distribution == "HypoexponentialDistribution" => {
        items.to_vec()
      }
      other => vec![other.clone()],
    })
    .collect();
  let all = || parameters.iter().chain([x]);
  if !machine_outside_support(name, distribution)
    || !all().any(|e| matches!(e, Expr::Real(_)))
    || !all().all(crate::functions::predicate_ast::is_numeric_q)
  {
    return None;
  }
  let beyond = left_of_support(distribution, &parameters, x)?;
  Some(
    if name == "SurvivalFunction" && distribution != "LogNormalDistribution" {
      Expr::Real(beyond)
    } else if matches!(
      distribution.as_str(),
      "UniformSumDistribution" | "BatesDistribution"
    ) && name != "CDF"
    {
      Expr::Integer(0)
    } else {
      Expr::Real(0.0)
    },
  )
}

pub fn dispatch_math_functions(
  name: &str,
  args: &[Expr],
) -> Option<Result<Expr, InterpreterError>> {
  // The hyperbolics, the inverse circular/hyperbolic family and
  // Gamma/LogGamma/Erf/Erfc have no arbitrary-precision path inside their own
  // `_ast` functions, so an arbitrary-precision argument would fall through
  // every case and come back unevaluated. Handled here, before dispatch,
  // because none of those functions' symbolic simplifications apply to a
  // plain number anyway.
  if let Some(result) =
    crate::functions::math_ast::bigfloat_unary_dispatch(name, args)
  {
    return Some(result);
  }
  // The same for an arbitrary-precision complex argument, which those
  // functions' own paths would evaluate at machine precision.
  if let [arg] = args
    && let Some(result) =
      crate::functions::math_ast::numerical::bigfloat_complex_function(
        name, arg,
      )
  {
    return Some(result);
  }
  if let Some(value) =
    crate::functions::math_ast::infinite_argument_value(name, args)
  {
    return Some(Ok(value));
  }
  if let Some(result) = parity_reflection(name, args) {
    return Some(result);
  }
  match name {
    // AST-native math functions
    "Plus" => {
      return Some(crate::functions::math_ast::plus_ast(args));
    }
    "Times" => {
      return Some(crate::functions::math_ast::times_ast(args));
    }
    "Minus" => {
      return Some(crate::functions::math_ast::minus_ast(args));
    }
    "Subtract" if args.len() == 2 => {
      return Some(crate::functions::math_ast::subtract_ast(args));
    }
    "Divide" if args.len() == 2 => {
      return Some(crate::functions::math_ast::divide_head_ast(args));
    }
    "Power" => {
      // power_ast handles every arity: Power[] = 1, Power[x] = x, and
      // Power[a, b, c, ...] folds right-associatively (a^(b^(c^...))).
      return Some(crate::functions::math_ast::power_ast(args));
    }
    "Entropy" => {
      return Some(crate::functions::math_ast::entropy_ast(args));
    }
    "Max" => {
      return Some(crate::functions::math_ast::max_ast(args));
    }
    "Min" => {
      return Some(crate::functions::math_ast::min_ast(args));
    }
    "RankedMax" | "RankedMin" if args.len() == 2 => {
      return Some(ranked_element(name, args));
    }
    // Without a point the function of a distribution from data is a pure
    // function.
    "PDF" | "CDF" | "SurvivalFunction" | "HazardFunction"
      if let [distribution] = args
        && matches!(distribution, Expr::FunctionCall { name, .. }
          if name == "DataDistribution") =>
    {
      let point = id_expr("\u{F817}$");
      let listable = id_expr("Listable");
      return Some(Ok(call(
        "Function",
        vec![
          Expr::List(vec![point.clone()].into()),
          call(name, vec![distribution.clone(), point]),
          if name == "HazardFunction" {
            listable
          } else {
            Expr::List(vec![listable].into())
          },
        ],
      )));
    }
    "PDF" | "CDF" | "SurvivalFunction" | "HazardFunction" | "InverseCDF"
    | "Quantile"
      if let [distribution, x] = args
        && let Some(value) = beyond_the_numbers(name, distribution, x) =>
    {
      return Some(Ok(value.unwrap_or_else(|| unevaluated(name, args))));
    }
    "PDF" | "CDF" | "SurvivalFunction" | "HazardFunction"
      if let [
        Expr::FunctionCall {
          name: distribution, ..
        },
        x,
      ] = args
        && distribution == "SuzukiDistribution"
        && crate::functions::math_ast::try_eval_to_f64(x).is_some_and(
          |x| x < 0.0 || x == 0.0 && matches!(name, "CDF" | "SurvivalFunction"),
        ) =>
    {
      return Some(Ok(Expr::Integer(i128::from(name == "SurvivalFunction"))));
    }
    "Quantile" | "Quartiles" | "InterquartileRange" | "QuartileDeviation"
    | "QuartileSkewness" | "MedianDeviation"
      if super::arg_count::get_arg_count_range(name)
        .is_some_and(|(min, max)| (min..=max).contains(&args.len()))
        && let Some(call) =
          crate::functions::math_ast::quantile_data_refusal(name, args) =>
    {
      return Some(Ok(call));
    }
    // A matrix without columns has none to describe.
    "Quantile" | "Quartiles" | "InterquartileRange" | "QuartileDeviation"
    | "MedianDeviation"
      if matches!(args.first(), Some(Expr::List(rows))
        if crate::functions::math_ast::holds_only_empty_rows(rows)) =>
    {
      return Some(Ok(unevaluated(name, args)));
    }
    "Quantile" if args.len() == 2 || args.len() == 3 => {
      return Some(crate::functions::math_ast::quantile_ast(args));
    }
    // The parametric forms Quartiles[data, param] & co. Unlike the
    // one-argument forms these take plain data only — wolframscript leaves
    // Quartiles[dist, param] unevaluated.
    "Quartiles" if args.len() == 2 => {
      return quartile_stat_with_params(name, args, |q1, q2, q3| {
        Expr::List(vec![q1.clone(), q2.clone(), q3.clone()].into())
      });
    }
    "InterquartileRange" if args.len() == 2 => {
      return quartile_stat_with_params(name, args, |q1, _q2, q3| {
        minus2(q3.clone(), q1.clone())
      });
    }
    "QuartileDeviation" if args.len() == 2 => {
      return quartile_stat_with_params(name, args, |q1, _q2, q3| {
        div2(minus2(q3.clone(), q1.clone()), Expr::Integer(2))
      });
    }
    // Bowley skewness: ((q3 - q2) - (q2 - q1)) / (q3 - q1).
    "QuartileSkewness" if args.len() == 2 => {
      return quartile_stat_with_params(name, args, |q1, q2, q3| {
        div2(
          minus2(
            minus2(q3.clone(), q2.clone()),
            minus2(q2.clone(), q1.clone()),
          ),
          minus2(q3.clone(), q1.clone()),
        )
      });
    }
    "Quartiles" if args.len() == 1 => {
      // Quartiles[dist] for a distribution head — produce
      // {Quantile[dist, 1/4], Quantile[dist, 1/2], Quantile[dist, 3/4]}.
      if let Expr::FunctionCall { .. } = &args[0] {
        let qs = [(1i128, 4i128), (1, 2), (3, 4)];
        let mut results = Vec::with_capacity(3);
        let mut all_ok = true;
        for (qn, qd) in qs {
          let q_expr = make_rational(qn, qd);
          let call = call("Quantile", vec![args[0].clone(), q_expr]);
          if let Ok(v) = crate::evaluator::evaluate_expr_to_expr(&call) {
            // Treat an unevaluated Quantile[...] result as failure so we
            // leave the whole call symbolic rather than emitting a
            // half-symbolic list.
            if matches!(&v, Expr::FunctionCall { name, .. } if name == "Quantile")
            {
              all_ok = false;
              break;
            }
            results.push(v);
          } else {
            all_ok = false;
            break;
          }
        }
        if all_ok && results.len() == 3 {
          return Some(Ok(Expr::List(results.into())));
        }
        return Some(Ok(unevaluated("Quartiles", args)));
      }
      // Quartiles uses Quantile with parameters {{1/2, 0}, {0, 1}}
      // Formula: pos = 1/2 + n*q, then linear interpolation
      // Matrix input: compute quartiles columnwise, i.e.
      // Map[Quartiles, Transpose[matrix]], matching wolframscript
      // (Quartiles[{{1,10},{2,20},{3,30},{4,40}}] →
      //  {{3/2, 5/2, 7/2}, {15, 25, 35}}).
      if let Some(r) = columnwise_quartile_stat("Quartiles", args) {
        return Some(r);
      }
      if let Expr::List(items) = &args[0] {
        if items.is_empty() {
          return Some(Ok(unevaluated("Quartiles", args)));
        }
        // Use the canonical interpolation, retaining rational, large-integer
        // and arbitrary-precision data rather than passing through f64.
        let probabilities = Expr::List(
          vec![
            make_rational(1, 4),
            make_rational(1, 2),
            make_rational(3, 4),
          ]
          .into(),
        );
        let parameters = Expr::List(
          vec![
            Expr::List(vec![make_rational(1, 2), Expr::Integer(0)].into()),
            Expr::List(vec![Expr::Integer(0), Expr::Integer(1)].into()),
          ]
          .into(),
        );
        return Some(crate::functions::math_ast::quantile_ast(&[
          args[0].clone(),
          probabilities,
          parameters,
        ]));
      }
    }
    "InterquartileRange" if args.len() == 1 => {
      // Distribution heads with a clean closed-form IQR. Without this
      // bypass the Q3 - Q1 path returns e.g.
      // Log[4]/λ - Log[4/3]/λ for ExponentialDistribution, because
      // Woxi doesn't fold Log[a] - Log[b] into Log[a/b] for symbolic
      // arguments.
      if let Expr::FunctionCall {
        name: dist_name,
        args: dargs,
      } = &args[0]
        && dist_name == "ExponentialDistribution"
        && dargs.len() == 1
      {
        let lambda = dargs[0].clone();
        // Only short-circuit when the rate is symbolic / exact; numeric
        // rates fall through to the Q3 - Q1 path which already returns
        // the right Real.
        if !matches!(&lambda, Expr::Real(_) | Expr::BigFloat(_, _)) {
          // Log[3]/λ
          let log3 = call1("Log", Expr::Integer(3));
          let iqr = div2(log3, lambda);
          return Some(crate::evaluator::evaluate_expr_to_expr(&iqr));
        }
      }
      // Matrix input: one interquartile range per column.
      if let Some(r) = columnwise_quartile_stat("InterquartileRange", args) {
        return Some(r);
      }
      // InterquartileRange = Q3 - Q1
      // Call the Quartiles logic by dispatching
      if let Some(Ok(Expr::List(ref qs))) =
        dispatch_math_functions("Quartiles", args)
        && qs.len() == 3
      {
        let diff = minus2(qs[2].clone(), qs[0].clone());
        return Some(crate::evaluator::evaluate_expr_to_expr(&diff));
      }
    }
    // QuartileDeviation = (Q3 - Q1) / 2, i.e. half the interquartile range.
    "QuartileDeviation" if args.len() == 1 => {
      if let Some(r) = columnwise_quartile_stat("QuartileDeviation", args) {
        return Some(r);
      }
      if let Some(Ok(Expr::List(ref qs))) =
        dispatch_math_functions("Quartiles", args)
        && qs.len() == 3
      {
        let half = |e: Expr| {
          crate::evaluator::evaluate_expr_to_expr(&e).and_then(|e| {
            crate::evaluator::evaluate_expr_to_expr(&div2(e, Expr::Integer(2)))
          })
        };
        return Some(half(qs[2].clone()).and_then(|upper| {
          let lower = half(neg(qs[0].clone()))?;
          crate::evaluator::evaluate_expr_to_expr(&plus2(upper, lower))
        }));
      }
    }
    // QuartileSkewness = (Q1 - 2 Q2 + Q3) / (Q3 - Q1), the Bowley skewness.
    // Reduces to Indeterminate (0/0) when all three quartiles coincide.
    "QuartileSkewness" if args.len() == 1 => {
      if let Some(r) = columnwise_quartile_stat("QuartileSkewness", args) {
        return Some(r);
      }
      if let Some(Ok(Expr::List(ref qs))) =
        dispatch_math_functions("Quartiles", args)
        && qs.len() == 3
      {
        // numerator = Q1 - 2*Q2 + Q3
        let numerator = plus2(
          minus2(qs[0].clone(), times2(Expr::Integer(2), qs[1].clone())),
          qs[2].clone(),
        );
        let denominator = minus2(qs[2].clone(), qs[0].clone());
        let skew = div2(numerator, denominator);
        return Some(crate::evaluator::evaluate_expr_to_expr(&skew));
      }
    }
    "Abs" if args.len() == 1 => {
      return Some(crate::functions::math_ast::abs_ast(args));
    }
    "RealAbs" if args.len() == 1 => {
      // RealAbs is same as Abs for real-valued arguments
      if matches!(&args[0], Expr::Identifier(i) if i == "Infinity")
        || crate::functions::math_ast::is_neg_infinity(&args[0])
      {
        return Some(Ok(Expr::Identifier("Infinity".to_string())));
      }
      match &args[0] {
        Expr::Real(f) => return Some(Ok(Expr::Real(f.abs()))),
        Expr::Integer(n) => return Some(Ok(Expr::Integer(n.abs()))),
        Expr::List(_) => {
          // Let Listable attribute handle threading
        }
        _ => {
          // Real-valued numeric x: |x| exactly. Negative values are negated
          // (RealAbs[Sqrt[2] - 3] -> 3 - Sqrt[2]); non-negative values are
          // returned unchanged. Floatifying here would lose exactness
          // (RealAbs[Pi] must stay Pi). Complex/symbolic x stays unevaluated.
          if let Some(v) = crate::functions::math_ast::try_eval_to_f64(&args[0])
          {
            if v < 0.0 {
              let neg = neg(args[0].clone());
              return Some(crate::evaluator::evaluate_expr_to_expr(&neg));
            }
            return Some(Ok(args[0].clone()));
          }
          // Real numbers come out of a product.
          if let Some((number, rest)) = real_factor(&args[0]) {
            return Some(crate::evaluator::evaluate_expr_to_expr(&times2(
              call1("RealAbs", number),
              call1("RealAbs", rest),
            )));
          }
          return Some(Ok(unevaluated("RealAbs", args)));
        }
      }
    }
    "RealSign" if args.len() == 1 => {
      match &args[0] {
        Expr::Real(f) => {
          return Some(Ok(Expr::Integer(if *f > 0.0 {
            1
          } else if *f < 0.0 {
            -1
          } else {
            0
          })));
        }
        Expr::Integer(n) => {
          return Some(Ok(Expr::Integer(if *n > 0 {
            1
          } else if *n < 0 {
            -1
          } else {
            0
          })));
        }
        Expr::FunctionCall {
          name: rname,
          args: rargs,
        } if rname == "Rational" && rargs.len() == 2 => {
          if let (Expr::Integer(n), Expr::Integer(d)) = (&rargs[0], &rargs[1]) {
            let sign = if (*n > 0 && *d > 0) || (*n < 0 && *d < 0) {
              1
            } else if *n == 0 {
              0
            } else {
              -1
            };
            return Some(Ok(Expr::Integer(sign)));
          }
        }
        Expr::List(_) => {
          // Let Listable attribute handle threading
        }
        _ => {
          // Real-valued numeric x (Pi, Sqrt[2] - 3, ±Infinity, …): decide the
          // sign by its numeric value. Complex or symbolic x stays
          // unevaluated.
          if let Some(v) =
            crate::functions::math_ast::try_eval_to_f64_with_infinity(&args[0])
          {
            return Some(Ok(Expr::Integer(if v > 0.0 {
              1
            } else if v < 0.0 {
              -1
            } else {
              0
            })));
          }
          if let Some((number, rest)) = real_factor(&args[0]) {
            return Some(crate::evaluator::evaluate_expr_to_expr(&times2(
              call1("RealSign", number),
              call1("RealSign", rest),
            )));
          }
          return Some(Ok(unevaluated("RealSign", args)));
        }
      }
    }
    "Sign" if args.len() == 1 => {
      return Some(crate::functions::math_ast::sign_ast(args));
    }
    "Sqrt" if args.len() == 1 => {
      return Some(crate::functions::math_ast::sqrt_ast(args));
    }
    "Surd" if args.len() == 2 => {
      return Some(crate::functions::math_ast::surd_ast(args));
    }
    "Floor" if args.len() == 1 || args.len() == 2 => {
      return Some(crate::functions::math_ast::floor_ast(args).inspect(|r| {
        report_undecided_rounding(name, args, r);
      }));
    }
    "Ceiling" if args.len() == 1 || args.len() == 2 => {
      return Some(crate::functions::math_ast::ceiling_ast(args).inspect(
        |r| {
          report_undecided_rounding(name, args, r);
        },
      ));
    }
    "Round" if args.len() == 1 || args.len() == 2 => {
      if let Some(r) = odd_function_rewrite(name, args) {
        return Some(r);
      }
      return Some(crate::functions::math_ast::round_ast(args).inspect(|r| {
        report_undecided_rounding(name, args, r);
      }));
    }
    "Mod" if args.len() == 2 => {
      // Mod over two compatible quantities returns a quantity in the divisor's
      // unit; otherwise fall through to the ordinary numeric Mod.
      if let Some(result) =
        crate::functions::quantity_ast::try_quantity_mod(&args[0], &args[1])
      {
        return Some(result);
      }
      return Some(crate::functions::math_ast::mod_ast(args));
    }
    "Mod" if args.len() == 3 => {
      return Some(crate::functions::math_ast::mod_ast(args));
    }
    "Quotient" if args.len() == 2 || args.len() == 3 => {
      return Some(crate::functions::math_ast::quotient_ast(args));
    }
    "QuotientRemainder" if args.len() == 2 => {
      // QuotientRemainder[n, 0] stays unevaluated (wolframscript), unlike the
      // 2-list {Quotient, Mod} we would otherwise assemble.
      // A numeric dividend also gets QuotientRemainder::divz.
      if crate::functions::math_ast::is_literal_zero(&args[1]) {
        let call = unevaluated("QuotientRemainder", args);
        if crate::functions::predicate_ast::is_numeric_q(&args[0]) {
          crate::emit_message(&crate::syntax::message_with_expr_2d(
            &format!(
              "QuotientRemainder::divz: The argument {} in ",
              crate::syntax::expr_to_string(&args[1])
            ),
            &call,
            " should be nonzero.",
          ));
        }
        return Some(Ok(call));
      }
      // Only numbers have a quotient and a remainder.
      if !args
        .iter()
        .all(crate::functions::predicate_ast::is_numeric_q)
      {
        return Some(Ok(unevaluated("QuotientRemainder", args)));
      }
      let q = match crate::functions::math_ast::quotient_ast(args) {
        Ok(v) => v,
        Err(e) => return Some(Err(e)),
      };
      let r = match crate::functions::math_ast::mod_ast(args) {
        Ok(v) => v,
        Err(e) => return Some(Err(e)),
      };
      return Some(Ok(Expr::List(vec![q, r].into())));
    }
    "GCD" => {
      return Some(crate::functions::math_ast::gcd_ast(args));
    }
    "ExtendedGCD" => {
      return Some(crate::functions::math_ast::extended_gcd_ast(args));
    }
    "LCM" => {
      return Some(crate::functions::math_ast::lcm_ast(args));
    }
    "Total" => {
      // A structured matrix (CauchyMatrix[…], BlockDiagonalMatrix[…], …) is
      // totaled over the matrix it represents, not over its stored payload.
      if let Some(first) = args.first()
        && let Some(dense) =
          crate::functions::linear_algebra_ast::structured_matrix_to_dense(
            first,
          )
      {
        let mut densified = args.to_vec();
        densified[0] = dense;
        return Some(crate::functions::math_ast::total_ast(&densified));
      }
      return Some(crate::functions::math_ast::total_ast(args));
    }
    "HammingWindow"
    | "HannWindow"
    | "BlackmanWindow"
    | "DirichletWindow"
    | "BartlettWindow"
    | "WelchWindow"
    | "CosineWindow"
    | "ConnesWindow"
    | "LanczosWindow"
    | "ExactBlackmanWindow"
      if args.len() == 1 =>
    {
      return Some(crate::functions::math_ast::window_function_ast(name, args));
    }
    // The parameterized forms evaluate through their closed form.
    "HannWindow" | "WelchWindow" | "CosineWindow" | "ConnesWindow"
      if args.len() == 2 =>
    {
      let numeric =
        |e: &Expr| crate::functions::math_ast::try_eval_to_f64(e).is_some();
      if numeric(&args[0])
        && numeric(&args[1])
        && let Some(pw) =
          crate::functions::window_expand::window_piecewise(name, args)
      {
        return Some(crate::evaluator::evaluate_expr_to_expr(&pw));
      }
      return Some(Ok(Expr::FunctionCall {
        name: name.to_string(),
        args: args.to_vec().into(),
      }));
    }
    "TukeyWindow" if args.len() == 1 || args.len() == 2 => {
      return Some(crate::functions::math_ast::tukey_window_ast(args));
    }
    "KaiserWindow" if args.len() == 1 || args.len() == 2 => {
      return Some(crate::functions::math_ast::kaiser_window_ast(args));
    }
    "BlackmanHarrisWindow"
    | "BlackmanNuttallWindow"
    | "NuttallWindow"
    | "FlatTopWindow"
    | "KaiserBesselWindow"
      if args.len() == 1 =>
    {
      return Some(crate::functions::math_ast::cosine_sum_window_ast(
        name, args,
      ));
    }
    "CauchyWindow" | "PoissonWindow" if args.len() == 1 || args.len() == 2 => {
      return Some(crate::functions::math_ast::parametric_window_ast(
        name, args,
      ));
    }
    "BartlettHannWindow" if args.len() == 1 => {
      return Some(crate::functions::math_ast::parametric_window_ast(
        name, args,
      ));
    }
    "ParzenWindow" if args.len() == 1 => {
      return Some(crate::functions::math_ast::parzen_window_ast(args));
    }
    "BohmanWindow" if args.len() == 1 => {
      return Some(crate::functions::math_ast::bohman_window_ast(args));
    }
    "GaussianWindow" if args.len() == 1 || args.len() == 2 => {
      return Some(crate::functions::math_ast::gaussian_window_ast(args));
    }
    "BandpassFilter" if args.len() >= 2 && args.len() <= 4 => {
      return Some(crate::functions::math_ast::bandpass_filter_ast(args));
    }
    "BandstopFilter" if args.len() >= 2 && args.len() <= 4 => {
      return Some(crate::functions::math_ast::bandstop_filter_ast(args));
    }
    "LowpassFilter" if args.len() >= 2 && args.len() <= 4 => {
      return Some(crate::functions::math_ast::lowpass_filter_ast(args));
    }
    "HighpassFilter" if args.len() >= 2 && args.len() <= 4 => {
      return Some(crate::functions::math_ast::highpass_filter_ast(args));
    }
    "Fourier" if args.len() == 1 || args.len() == 2 => {
      return Some(crate::functions::math_ast::fourier_ast(args));
    }
    "FourierDST" if args.len() == 1 || args.len() == 2 => {
      return Some(crate::functions::math_ast::fourier_dst_ast(args));
    }
    "FourierDCT" if args.len() == 1 || args.len() == 2 => {
      return Some(crate::functions::math_ast::fourier_dct_ast(args));
    }
    "DiscreteHilbertTransform" if args.len() == 1 => {
      return Some(crate::functions::math_ast::discrete_hilbert_transform_ast(
        args,
      ));
    }
    "InverseFourier" if args.len() == 1 || args.len() == 2 => {
      return Some(crate::functions::math_ast::inverse_fourier_ast(args));
    }
    "FourierSequenceTransform"
      if args.len() >= 3 && !matches!(args[2], Expr::Rule { .. }) =>
    {
      return Some(crate::functions::math_ast::fourier_sequence_transform_ast(
        args,
      ));
    }
    "ListFourierSequenceTransform" if (2..=4).contains(&args.len()) => {
      return Some(
        crate::functions::math_ast::list_fourier_sequence_transform_ast(args),
      );
    }
    "ListZTransform" if args.len() == 2 || args.len() == 3 => {
      return Some(crate::functions::math_ast::list_z_transform_ast(args));
    }
    "DiscreteHadamardTransform" if args.len() == 1 => {
      return Some(
        crate::functions::math_ast::discrete_hadamard_transform_ast(args),
      );
    }
    // MultinormalDistribution statistics: the mean vector, covariance
    // matrix, and per-component variances read straight off the
    // constructor arguments
    "Mean" | "Covariance" | "Variance"
      if args.len() == 1
        && matches!(&args[0], Expr::FunctionCall { name: dn, args: da }
          if dn == "MultinormalDistribution" && da.len() == 2) =>
    {
      if let Expr::FunctionCall { args: da, .. } = &args[0]
        && let (Expr::List(mu), Expr::List(rows)) = (&da[0], &da[1])
      {
        match name {
          _ if crate::functions::math_ast::distribution_parameters::reject_bad_distribution_params(&args[0]) =>
          {
            return Some(Ok(unevaluated(name, args)));
          }
          "Mean" => return Some(Ok(Expr::List(mu.clone()))),
          "Covariance" => return Some(Ok(da[1].clone())),
          _ => {
            let mut diag: Vec<Expr> = Vec::with_capacity(rows.len());
            for (i, row) in rows.iter().enumerate() {
              match row {
                Expr::List(cols) if cols.len() == rows.len() => {
                  diag.push(cols[i].clone());
                }
                _ => return None,
              }
            }
            return Some(Ok(Expr::List(diag.into())));
          }
        }
      }
      return None;
    }
    // Empirical DataDistribution statistics (exact)
    "Mean" | "Variance"
      if args.len() == 1
        && matches!(&args[0], Expr::FunctionCall { name: dn, args: da }
          if (dn == "RiceDistribution" && da.len() == 2)
            || (dn == "MaxwellDistribution" && da.len() == 1)
            || (dn == "MoyalDistribution" && da.len() <= 2)) =>
    {
      if let Expr::FunctionCall { args: da, .. } = &args[0] {
        // Returned directly: the variance prints use Raw assemblies
        // that re-evaluation would re-canonicalize
        let dist_name = match &args[0] {
          Expr::FunctionCall { name: dn, .. } => dn.as_str(),
          _ => "",
        };
        let result = match dist_name {
          "RiceDistribution" => {
            crate::functions::math_ast::rice_mean_variance(&da[0], &da[1])
          }
          "MaxwellDistribution" => {
            crate::functions::math_ast::maxwell_mean_variance(&da[0])
          }
          _ => crate::functions::math_ast::moyal_mean_variance(da),
        };
        match result {
          Ok((mean, var)) => {
            return Some(Ok(if name == "Mean" { mean } else { var }));
          }
          Err(e) => return Some(Err(e)),
        }
      }
    }
    "Mean" | "Variance" | "StandardDeviation"
      if args.len() == 1
        && matches!(&args[0], Expr::FunctionCall { name: dn, args: da }
          if dn == "DataDistribution" && da.len() == 4) =>
    {
      if let Expr::FunctionCall { args: da, .. } = &args[0] {
        if let Some(moments) =
          crate::functions::math_ast::kernel_mixture_mean_variance(da)
        {
          return Some(moments.and_then(|(mean, variance)| match name {
            "Mean" => Ok(mean),
            "Variance" => Ok(variance),
            _ => {
              crate::evaluator::evaluate_expr_to_expr(&call1("Sqrt", variance))
            }
          }));
        }
        let mean = crate::functions::math_ast::data_distribution_moment(da, 1);
        match (name, mean) {
          ("Mean", Some(m)) => return Some(Ok(m)),
          ("Variance" | "StandardDeviation", Some(m)) => {
            if let Some(m2) =
              crate::functions::math_ast::data_distribution_moment(da, 2)
            {
              // Var = E[x^2] - mean^2
              let m_2 = pow(m, Expr::Integer(2));
              let var = crate::evaluator::evaluate_expr_to_expr(&plus(vec![
                m2,
                neg(m_2),
              ]));
              if let Ok(v) = var {
                if name == "Variance" {
                  return Some(Ok(v));
                }
                // StandardDeviation = Sqrt[Variance]
                let sd =
                  crate::evaluator::evaluate_expr_to_expr(&call1("Sqrt", v));
                if let Ok(s) = sd {
                  return Some(Ok(s));
                }
              }
            }
          }
          _ => {}
        }
      }
      return None;
    }
    // ProductDistribution statistics: lists of the component values
    "Mean" | "Variance"
      if args.len() == 1
        && matches!(&args[0], Expr::FunctionCall { name: dn, args: da }
          if dn == "ProductDistribution" && !da.is_empty()) =>
    {
      if let Expr::FunctionCall { args: da, .. } = &args[0] {
        let mut out: Vec<Expr> = Vec::with_capacity(da.len());
        for d in da {
          let Expr::FunctionCall { name: cn, args: ca } = d else {
            return None;
          };
          let Ok((mean, var)) =
            crate::functions::math_ast::distribution_mean_variance(cn, ca)
          else {
            return None;
          };
          let component = if name == "Mean" { mean } else { var };
          match crate::evaluator::evaluate_expr_to_expr(&component) {
            Ok(v) => out.push(v),
            Err(_) => return None,
          }
        }
        return Some(Ok(Expr::List(out.into())));
      }
      return None;
    }
    "KernelMixtureDistribution" => {
      return Some(
        crate::functions::math_ast::kernel_mixture_distribution_ast(args),
      );
    }
    "EmpiricalDistribution" if args.len() == 1 => {
      return Some(crate::functions::math_ast::empirical_distribution_ast(
        args,
      ));
    }
    "HistogramDistribution" if args.len() == 1 || args.len() == 2 => {
      return Some(crate::functions::math_ast::histogram_distribution_ast(
        args,
      ));
    }
    "Mean" if args.len() == 1 => {
      return Some(crate::functions::math_ast::mean_ast(args));
    }
    "LocationTest" if !args.is_empty() => {
      return Some(crate::functions::math_ast::location_test_ast(args));
    }
    "DistributionFitTest" if !args.is_empty() => {
      return Some(crate::functions::math_ast::distribution_fit_test_ast(args));
    }
    "KolmogorovSmirnovTest"
    | "AndersonDarlingTest"
    | "CramerVonMisesTest"
    | "KuiperTest"
    | "WatsonUSquareTest"
      if !args.is_empty() =>
    {
      return Some(crate::functions::math_ast::named_fit_test_ast(name, args));
    }
    "HypothesisTesting`MeanTest" => {
      return Some(
        crate::functions::math_ast::hypothesis_testing_mean_test_ast(args),
      );
    }
    "HypothesisTesting`MeanCI" => {
      return Some(crate::functions::math_ast::hypothesis_testing_mean_ci_ast(
        args,
      ));
    }
    "HypothesisTesting`MeanDifferenceCI"
    | "HypothesisTesting`StudentTCI"
    | "HypothesisTesting`NormalCI"
    | "HypothesisTesting`ChiSquareCI"
    | "HypothesisTesting`FRatioCI"
    | "HypothesisTesting`VarianceCI"
    | "HypothesisTesting`VarianceRatioCI" => {
      return Some(crate::functions::math_ast::hypothesis_testing_ci_ast(
        name, args,
      ));
    }
    "HypothesisTesting`NormalPValue"
    | "HypothesisTesting`StudentTPValue"
    | "HypothesisTesting`ChiSquarePValue"
    | "HypothesisTesting`FRatioPValue" => {
      return Some(crate::functions::math_ast::hypothesis_testing_p_value_ast(
        name, args,
      ));
    }
    "HypothesisTesting`MeanDifferenceTest" => {
      return Some(
        crate::functions::math_ast::hypothesis_testing_mean_difference_test_ast(
          args,
        ),
      );
    }
    "PearsonChiSquareTest" if !args.is_empty() => {
      return Some(crate::functions::math_ast::pearson_chi_square_test_ast(
        args,
      ));
    }
    // A location in another geodetic datum than its own.
    "LatitudeLongitude" | "Longitude" | "Latitude" if args.len() == 2 => {
      let in_own_datum =
        || crate::evaluator::evaluate_function_call_ast(name, &args[..1]);
      return Some(match &args[1] {
        Expr::String(datum) if datum == "ITRF00" => in_own_datum(),
        Expr::String(datum) => {
          // (Without a location that is what is reported.)
          let result = in_own_datum();
          if !matches!(&result, Ok(Expr::FunctionCall { name: head, .. })
            if head == name)
          {
            crate::emit_message(&format!(
              "{name}::datum: No direct transformation between datums ITRF00 \
               and {datum} is available."
            ));
          }
          Ok(unevaluated(name, args))
        }
        datum => {
          crate::emit_message(&crate::syntax::format_message_with_expr(
            &format!("{name}::invdtm: Unknown geodetic datum "),
            datum,
            ". Use GeodesyData[\"Datum\"] for a list of available named \
             datums.",
          ));
          Ok(unevaluated(name, args))
        }
      });
    }
    "LatitudeLongitude" if args.len() == 1 => {
      return Some(crate::functions::math_ast::latitude_longitude_ast(args));
    }
    "Longitude" if args.len() == 1 => {
      return Some(crate::functions::math_ast::longitude_ast(args));
    }
    "Latitude" if args.len() == 1 => {
      return Some(crate::functions::math_ast::latitude_ast(args));
    }
    // Named sporadic groups are formal 0-argument heads that echo; the
    // Group* functions read their canonical data.
    "MathieuGroupM11" | "MathieuGroupM12" | "MathieuGroupM22"
    | "MathieuGroupM23" | "MathieuGroupM24"
      if args.is_empty() =>
    {
      return Some(Ok(call0(name)));
    }
    // A permutation group is given by its first argument alone.
    "GroupGenerators"
    | "GroupOrder"
    | "GroupElements"
    | "GroupOrbits"
    | "GroupElementQ"
    | "GroupCentralizer"
    | "GroupStabilizer"
    | "GroupSetwiseStabilizer"
    | "GroupElementPosition"
      if let Some(Expr::FunctionCall {
        name: head,
        args: parts,
      }) = args.first()
        && head == "PermutationGroup"
        && parts.len() > 1
        && matches!(&parts[0], Expr::List(_)) =>
    {
      let mut plain = args.to_vec();
      plain[0] = call1("PermutationGroup", parts[0].clone());
      return Some(
        crate::evaluator::evaluate_function_call_ast(name, &plain).map(
          |value| match &value {
            Expr::FunctionCall { name: head, .. } if head == name => {
              unevaluated(name, args)
            }
            _ => value,
          },
        ),
      );
    }
    "GroupGenerators" if args.len() == 1 => {
      return Some(crate::functions::math_ast::group_generators_ast(args));
    }
    "GroupOrder" if args.len() == 1 => {
      return Some(crate::functions::math_ast::group_order_ast(args));
    }
    "GroupElements" if args.len() == 1 || args.len() == 2 => {
      return Some(crate::functions::math_ast::group_elements_ast(args));
    }
    "GroupOrbits"
      if let [_, points, ..] = args
        && !matches!(points, Expr::List(_)) =>
    {
      crate::emit_message(&crate::syntax::format_message_slots(
        "GroupOrbits::galist: {} is not a valid list of expressions for \
         group action.",
        &[points],
      ));
      return Some(Ok(unevaluated(name, args)));
    }
    // GroupOrbits[group] — the orbits of the points 1 … n, where n is the
    // largest point moved by a generator (fixed points are orbits of their
    // own).
    "GroupOrbits" if args.len() == 1 => {
      let gens = match crate::evaluator::evaluate_function_call_ast(
        "GroupGenerators",
        args,
      ) {
        Ok(Expr::List(ref gens)) => gens.to_vec(),
        Ok(_) => return Some(Ok(unevaluated("GroupOrbits", args))),
        Err(e) => return Some(Err(e)),
      };
      let mut max = 0_i128;
      for g in &gens {
        match crate::evaluator::evaluate_function_call_ast(
          "PermutationMax",
          std::slice::from_ref(g),
        ) {
          Ok(Expr::Integer(m)) => max = max.max(m),
          Ok(_) => return Some(Ok(unevaluated("GroupOrbits", args))),
          Err(e) => return Some(Err(e)),
        }
      }
      if let Err(e) = crate::evaluator::reserve_nested_array(&[
        usize::try_from(max).unwrap_or(usize::MAX),
      ]) {
        return Some(Err(e));
      }
      let domain = Expr::List((1..=max).map(Expr::Integer).collect());
      // A group GroupOrbits[group, points] cannot evaluate (an invalid
      // generator) leaves the one-argument call as it was.
      return Some(
        crate::functions::math_ast::group_orbits_ast(&[
          args[0].clone(),
          domain,
        ])
        .map(|r| match &r {
          Expr::FunctionCall { name, .. } if name == "GroupOrbits" => {
            unevaluated("GroupOrbits", args)
          }
          _ => r,
        }),
      );
    }
    "GroupOrbits" if args.len() == 2 => {
      return Some(crate::functions::math_ast::group_orbits_ast(args));
    }
    "GroupElementQ" if args.len() == 2 => {
      return Some(crate::functions::math_ast::group_element_q_ast(args));
    }
    "GroupElementPosition" if args.len() == 2 => {
      return Some(crate::functions::math_ast::group_element_position_ast(
        args,
      ));
    }
    "GroupMultiplicationTable" if args.len() == 1 => {
      return Some(crate::functions::math_ast::group_multiplication_table_ast(
        args,
      ));
    }
    "GroupStabilizer" if args.len() == 2 => {
      return Some(crate::functions::math_ast::group_stabilizer_ast(args));
    }
    "CycleIndexPolynomial" if args.len() == 2 || args.len() == 3 => {
      return Some(crate::functions::math_ast::cycle_index_polynomial_ast(
        args,
      ));
    }
    "EffectiveInterest" if args.len() == 1 || args.len() == 2 => {
      return Some(crate::functions::math_ast::effective_interest_ast(args));
    }
    "SurvivalModelFit" if !args.is_empty() => {
      return Some(crate::functions::survival_ast::survival_model_fit_ast(
        args,
      ));
    }
    // Sparse data are the list they stand for.
    "Likelihood" | "LogLikelihood"
      if matches!(args, [_, Expr::FunctionCall { name, .. }]
        if name == "SparseArray") =>
    {
      let dense =
        crate::evaluator::evaluate_function_call_ast("Normal", &args[1..]);
      return Some(match dense {
        Ok(ref data @ Expr::List(_)) => {
          crate::evaluator::evaluate_function_call_ast(
            name,
            &[args[0].clone(), data.clone()],
          )
        }
        Ok(_) => Ok(unevaluated(name, args)),
        Err(e) => Err(e),
      });
    }
    "Likelihood" if args.len() == 2 => {
      return Some(crate::functions::math_ast::likelihood_ast(args));
    }
    "DiscreteAsymptotic" if args.len() >= 2 && args.len() <= 3 => {
      return Some(crate::functions::math_ast::discrete_asymptotic_ast(args));
    }
    "MomentEvaluate" if args.len() == 2 => {
      return Some(crate::functions::math_ast::moment_evaluate_ast(args));
    }
    "Moment" if args.len() == 2 => {
      return Some(crate::functions::math_ast::moment_ast(args));
    }
    "FactorialMoment" if args.len() == 2 => {
      return Some(crate::functions::math_ast::factorial_moment_ast(args));
    }
    "CharacteristicFunction" if args.len() == 2 => {
      return Some(crate::functions::math_ast::characteristic_function_ast(
        args,
      ));
    }
    "MomentGeneratingFunction" if args.len() == 2 => {
      return Some(crate::functions::math_ast::moment_generating_function_ast(
        args,
      ));
    }
    "FactorialMomentGeneratingFunction" if args.len() == 2 => {
      return Some(
        crate::functions::math_ast::factorial_moment_generating_function_ast(
          args,
        ),
      );
    }
    "CentralMomentGeneratingFunction" if args.len() == 2 => {
      return Some(
        crate::functions::math_ast::central_moment_generating_function_ast(
          args,
        ),
      );
    }
    "CumulantGeneratingFunction" if args.len() == 2 => {
      return Some(
        crate::functions::math_ast::cumulant_generating_function_ast(args),
      );
    }
    "Variance" if args.len() == 1 => {
      return Some(crate::functions::math_ast::variance_ast(args));
    }
    "StandardDeviation" if args.len() == 1 => {
      return Some(crate::functions::math_ast::standard_deviation_ast(args));
    }
    "Standardize" if !args.is_empty() && args.len() <= 3 => {
      return Some(standardize_ast(args));
    }
    "TrimmedMean" | "WinsorizedMean" | "TrimmedVariance"
    | "WinsorizedVariance"
      if (1..=2).contains(&args.len()) =>
    {
      use crate::functions::math_ast::Extremes;
      let extremes = if name.starts_with("Trimmed") {
        Extremes::Trim
      } else {
        Extremes::Winsorize
      };
      return Some(crate::functions::math_ast::trimmed_statistic_ast(
        name,
        args,
        extremes,
        name.ends_with("Variance"),
      ));
    }
    "MeanDeviation" if args.len() == 1 => {
      return Some(crate::functions::math_ast::mean_deviation_ast(args));
    }
    "MedianDeviation" if args.len() == 1 => {
      return Some(crate::functions::math_ast::median_deviation_ast(args));
    }
    "GeometricMean" if args.len() == 1 => {
      return Some(crate::functions::math_ast::geometric_mean_ast(args));
    }
    "HarmonicMean" if args.len() == 1 => {
      return Some(crate::functions::math_ast::harmonic_mean_ast(args));
    }
    "ContraharmonicMean" if args.len() == 1 || args.len() == 2 => {
      return Some(crate::functions::math_ast::contraharmonic_mean_ast(args));
    }
    "RootMeanSquare" if args.len() == 1 => {
      return Some(crate::functions::math_ast::root_mean_square_ast(args));
    }
    // Covariance[dist, i, j] / Correlation[dist, i, j]: the (i, j) entry
    // of the distribution's covariance / correlation matrix.
    "Covariance" | "Correlation"
      if args.len() == 3 && matches!(args[0], Expr::FunctionCall { .. }) =>
    {
      let (Some(i), Some(j)) = (expr_to_i128(&args[1]), expr_to_i128(&args[2]))
      else {
        return None;
      };
      let m =
        match crate::evaluator::evaluate_function_call_ast(name, &args[..1]) {
          Ok(m) => m,
          Err(e) => return Some(Err(e)),
        };
      if let Expr::List(rows) = &m
        && i >= 1
        && (i as usize) <= rows.len()
        && let Expr::List(row) = &rows[i as usize - 1]
        && j >= 1
        && (j as usize) <= row.len()
      {
        return Some(Ok(row[j as usize - 1].clone()));
      }
      return None;
    }
    "Covariance" if args.len() == 1 || args.len() == 2 => {
      return Some(crate::functions::math_ast::covariance_ast(args));
    }
    "CorrelationFunction"
    | "CovarianceFunction"
    | "AbsoluteCorrelationFunction"
    | "PartialCorrelationFunction"
      if let Some(result) =
        crate::functions::math_ast::lag_range_ast(name, args) =>
    {
      return Some(if matches!(result, Expr::List(_)) {
        evaluate_expr_to_expr(&result)
      } else {
        Ok(result)
      });
    }
    // CovarianceFunction[proc, h] of a weakly stationary process is its
    // covariance between times 0 and h.
    "CovarianceFunction"
      if args.len() == 2
        && matches!(&args[0], Expr::FunctionCall { name, .. }
          if matches!(name.as_str(), "ARMAProcess" | "ARProcess" | "MAProcess"))
        && matches!(&args[1], Expr::Integer(_)) =>
    {
      let result = crate::functions::math_ast::covariance_function_ast(&[
        args[0].clone(),
        Expr::Integer(0),
        args[1].clone(),
      ]);
      if !matches!(&result, Ok(Expr::FunctionCall { name, .. }) if name == "CovarianceFunction")
      {
        return Some(result);
      }
    }
    // At a symbolic lag, the closed form between times `h` and 0.
    "CovarianceFunction"
      if args.len() == 2
        && matches!(&args[0], Expr::FunctionCall { name, .. }
          if matches!(name.as_str(), "ARMAProcess" | "ARProcess" | "MAProcess"))
        && !crate::functions::predicate_ast::is_numeric_q(&args[1]) =>
    {
      let result = crate::functions::math_ast::covariance_function_ast(&[
        args[0].clone(),
        args[1].clone(),
        Expr::Integer(0),
      ]);
      if !matches!(&result, Ok(Expr::FunctionCall { name, .. }) if name == "CovarianceFunction")
      {
        return Some(result);
      }
    }
    "CovarianceFunction" if args.len() == 2 => {
      // Sample autocovariance of a numeric time series at an integer lag.
      if let Some(result) =
        crate::functions::math_ast::covariance_function_data(&args[0], &args[1])
      {
        return Some(result);
      }
    }
    "CovarianceFunction" if args.len() == 3 => {
      return Some(crate::functions::math_ast::covariance_function_ast(args));
    }
    // AbsoluteCorrelation[dist] = E[X Xᵀ] = Covariance[dist] + μ μᵀ, and
    // AbsoluteCorrelation[dist, i, j] is its (i, j) entry.
    "AbsoluteCorrelation"
      if (args.len() == 1 || args.len() == 3)
        && matches!(&args[0], Expr::FunctionCall { name, .. }
          if name.ends_with("Distribution")) =>
    {
      let eval = |e: Expr| evaluate_expr_to_expr(&e);
      let (cov, mean) = match (
        eval(call1("Covariance", args[0].clone())),
        eval(call1("Mean", args[0].clone())),
      ) {
        (Ok(c), Ok(m)) => (c, m),
        (Err(e), _) | (_, Err(e)) => return Some(Err(e)),
      };
      let (Expr::List(_), Expr::List(_)) = (&cov, &mean) else {
        return Some(Ok(unevaluated(name, args)));
      };
      let full = call(
        "Plus",
        vec![
          cov,
          call("Outer", vec![id_expr("Times"), mean.clone(), mean]),
        ],
      );
      let wanted = if args.len() == 3 {
        call("Part", vec![full, args[1].clone(), args[2].clone()])
      } else {
        full
      };
      return Some(eval(wanted));
    }
    "AbsoluteCorrelation" if args.len() == 1 || args.len() == 2 => {
      return Some(crate::functions::math_ast::absolute_correlation_ast(args));
    }
    "Correlation" if args.len() == 1 || args.len() == 2 => {
      return Some(crate::functions::math_ast::correlation_ast(args));
    }
    // SpearmanRho[m] / KendallTau[m]: the matrix of the coefficients
    // between every pair of columns of m.
    "SpearmanRho" | "KendallTau" if args.len() == 1 => {
      return Some(pairwise_column_statistic(name, &args[0]));
    }
    "SpearmanRho" if args.len() == 2 => {
      return Some(crate::functions::math_ast::spearman_rho_ast(args));
    }
    // Any arg count: wrong counts stay silently unevaluated (matching
    // wolframscript, which emits no message for e.g. three arguments).
    "HoeffdingD" => {
      return Some(crate::functions::math_ast::hoeffding_d_ast(args));
    }
    "GoodmanKruskalGamma" => {
      return Some(crate::functions::math_ast::goodman_kruskal_gamma_ast(args));
    }
    "BlomqvistBeta" => {
      return Some(crate::functions::math_ast::blomqvist_beta_ast(args));
    }
    "CentralFeature" => {
      return Some(crate::functions::math_ast::central_feature_ast(args));
    }
    "ErlangB" if args.len() == 2 => {
      return Some(crate::functions::math_ast::erlang_b_ast(args));
    }
    "ErlangC" if args.len() == 2 => {
      return Some(crate::functions::math_ast::erlang_c_ast(args));
    }
    "KendallTau" if args.len() == 2 => {
      return Some(crate::functions::math_ast::kendall_tau_ast(args));
    }
    "KendallTauTest" if args.len() >= 2 && args.len() <= 3 => {
      return Some(crate::functions::math_ast::kendall_tau_test_ast(args));
    }
    "CentralMoment" if args.len() == 2 => {
      return Some(crate::functions::math_ast::central_moment_ast(args));
    }
    "Cumulant" if args.len() == 2 => {
      return Some(crate::functions::math_ast::cumulant_ast(args));
    }
    "Kurtosis" if args.len() == 1 => {
      return Some(crate::functions::math_ast::kurtosis_ast(args));
    }
    "Skewness" if args.len() == 1 => {
      return Some(crate::functions::math_ast::skewness_ast(args));
    }
    "IntegerLength" if !args.is_empty() && args.len() <= 2 => {
      return Some(crate::functions::math_ast::integer_length_ast(args));
    }
    "IntegerReverse" if !args.is_empty() && args.len() <= 3 => {
      return Some(crate::functions::math_ast::integer_reverse_ast(args));
    }
    "Rescale" if !args.is_empty() && args.len() <= 3 => {
      return Some(crate::functions::math_ast::rescale_ast(args));
    }
    "Normalize" if args.len() == 1 || args.len() == 2 => {
      return Some(crate::functions::math_ast::normalize_ast(args));
    }
    "Norm" if args.len() == 1 || args.len() == 2 => {
      return Some(crate::functions::math_ast::norm_ast(args));
    }
    "EuclideanDistance" if args.len() == 2 => {
      return Some(crate::functions::math_ast::euclidean_distance_ast(args));
    }
    "WarpingDistance" if args.len() == 2 => {
      return Some(crate::functions::math_ast::warping_distance_ast(args));
    }
    "WarpingCorrespondence" if args.len() == 2 => {
      return Some(crate::functions::math_ast::warping_correspondence_ast(
        args,
      ));
    }
    "ManhattanDistance" if args.len() == 2 => {
      return Some(crate::functions::math_ast::manhattan_distance_ast(args));
    }
    "SquaredEuclideanDistance" if args.len() == 2 => {
      return Some(crate::functions::math_ast::squared_euclidean_distance_ast(
        args,
      ));
    }
    "Factorial" if args.len() == 1 => {
      return Some(crate::functions::math_ast::factorial_ast(args));
    }
    "Factorial2" if args.len() == 1 => {
      return Some(crate::functions::math_ast::factorial2_ast(args));
    }
    "Subfactorial" if args.len() == 1 => {
      return Some(crate::functions::math_ast::subfactorial_ast(args));
    }
    "FareySequence" if args.len() == 1 || args.len() == 2 => {
      return Some(crate::functions::math_ast::farey_sequence_ast(args));
    }
    "ZTest" if !args.is_empty() && args.len() <= 4 => {
      return Some(crate::functions::math_ast::ztest_ast(args));
    }
    "MannWhitneyTest" if !args.is_empty() => {
      return Some(crate::functions::mann_whitney_test::mann_whitney_test_ast(
        args,
      ));
    }
    "VarianceEquivalenceTest" if !args.is_empty() => {
      return Some(
        crate::functions::variance_equivalence_test::variance_equivalence_test_ast(
          args,
        ),
      );
    }
    "FisherRatioTest" if !args.is_empty() && args.len() <= 3 => {
      return Some(crate::functions::math_ast::fisher_ratio_test_ast(args));
    }
    "Fibonorial" if args.len() == 1 => {
      return Some(crate::functions::math_ast::fibonorial_ast(args));
    }
    "LogBarnesG" if args.len() == 1 => {
      return Some(crate::functions::math_ast::log_barnes_g_ast(args));
    }
    "MinkowskiQuestionMark" if args.len() == 1 => {
      return Some(crate::functions::math_ast::minkowski_question_mark_ast(
        args,
      ));
    }
    // DirichletCharacter threads over a list of arguments n.
    "DirichletCharacter"
      if args.len() == 3 && matches!(&args[2], Expr::List(_)) =>
    {
      let Expr::List(ns) = &args[2] else {
        return None;
      };
      let mut out = Vec::with_capacity(ns.len());
      for n in ns {
        match crate::evaluator::evaluate_function_call_ast(
          name,
          &[args[0].clone(), args[1].clone(), n.clone()],
        ) {
          Ok(v) => out.push(v),
          Err(e) => return Some(Err(e)),
        }
      }
      return Some(Ok(Expr::List(out.into())));
    }
    "DirichletCharacter" if args.len() == 3 => {
      return Some(crate::functions::dirichlet_ast::dirichlet_character_ast(
        args,
      ));
    }
    "DirichletL" if args.len() == 3 => {
      return Some(crate::functions::dirichlet_ast::dirichlet_l_ast(args));
    }
    "DirichletConvolve" if args.len() == 4 => {
      return Some(crate::functions::dirichlet_ast::dirichlet_convolve_ast(
        args,
      ));
    }
    "Pochhammer" if args.len() == 2 => {
      return Some(crate::functions::math_ast::pochhammer_ast(args));
    }
    "FactorialPower" if args.len() == 2 || args.len() == 3 => {
      return Some(crate::functions::math_ast::factorial_power_ast(args));
    }
    "Gamma" if args.len() == 1 || args.len() == 2 || args.len() == 3 => {
      return Some(crate::functions::math_ast::gamma_ast(args));
    }
    "BesselJ" if args.len() == 2 => {
      return Some(crate::functions::math_ast::bessel_j_ast(args));
    }
    // S and C' are odd in the last argument, C and S' even.
    "MathieuS" | "MathieuC" | "MathieuSPrime" | "MathieuCPrime"
      if args.len() == 3
        && let Some(positive) = match &args[2] {
          Expr::Real(x) if *x < 0.0 => Some(Expr::Real(-x)),
          sum @ Expr::FunctionCall {
            name: head,
            args: terms,
          } if head == "Plus"
            && terms.iter().all(|t| {
              crate::functions::math_ast::strip_negation(t).is_some()
            }) =>
          {
            crate::evaluator::evaluate_expr_to_expr(&crate::helpers::neg(
              sum.clone(),
            ))
            .ok()
          }
          other => crate::functions::math_ast::strip_negation(other),
        } =>
    {
      let value =
        unevaluated(name, &[args[0].clone(), args[1].clone(), positive]);
      let value = if matches!(name, "MathieuS" | "MathieuCPrime") {
        crate::helpers::neg(value)
      } else {
        value
      };
      return Some(crate::evaluator::evaluate_expr_to_expr(&value));
    }
    // An exact parameter q past the machine integers is not evaluated.
    "MathieuS" | "MathieuC" | "MathieuSPrime" | "MathieuCPrime"
      if args.len() == 3
        && (matches!(&args[1], Expr::Integer(q) if i64::try_from(*q).is_err())
          || matches!(&args[1], Expr::BigInteger(_))
          // The characteristic value and q set the ODE's step count.
          || args[..2].iter().any(|e| {
            crate::functions::math_ast::try_eval_to_f64(e)
              .is_some_and(|v| v.abs() > 1.0e12)
          })) =>
    {
      return Some(Ok(unevaluated(name, args)));
    }
    "MathieuS" if args.len() == 3 => {
      return Some(crate::functions::math_ast::mathieu_s_ast(args));
    }
    "MathieuSPrime" if args.len() == 3 => {
      return Some(crate::functions::math_ast::mathieu_s_prime_ast(args));
    }
    "MathieuCharacteristicA" if args.len() == 2 => {
      return Some(crate::functions::math_ast::mathieu_characteristic_a_ast(
        args,
      ));
    }
    "MathieuCharacteristicB"
      if matches!(args, [Expr::Integer(0), q]
        if crate::functions::predicate_ast::is_numeric_q(q)) =>
    {
      if matches!(args[1], Expr::Integer(0)) {
        return Some(Ok(Expr::Integer(0)));
      }
      crate::emit_message(
        "MathieuCharacteristicB::zord: There is no zero-order \
         MathieuCharacteristicB.",
      );
      return Some(Ok(unevaluated(name, args)));
    }
    "MathieuCharacteristicB" if args.len() == 2 => {
      return Some(crate::functions::math_ast::mathieu_characteristic_b_ast(
        args,
      ));
    }
    "MathieuCharacteristicExponent" if args.len() == 2 => {
      return Some(Ok(
        crate::functions::math_ast::mathieu_characteristic_exponent_ast(args),
      ));
    }
    "MathieuC" if args.len() == 3 => {
      return Some(crate::functions::math_ast::mathieu_c_ast(args));
    }
    "MathieuCPrime" if args.len() == 3 => {
      return Some(crate::functions::math_ast::mathieu_c_prime_ast(args));
    }
    "BesselY" if args.len() == 2 => {
      return Some(crate::functions::math_ast::bessel_y_ast(args));
    }
    "BesselJZero" if args.len() == 2 => {
      return Some(crate::functions::math_ast::bessel_j_zero_ast(args));
    }
    "BesselYZero" if args.len() == 2 => {
      return Some(crate::functions::math_ast::bessel_y_zero_ast(args));
    }
    "HankelH1" if args.len() == 2 => {
      return Some(crate::functions::math_ast::hankel_h1_ast(args));
    }
    "HankelH2" if args.len() == 2 => {
      return Some(crate::functions::math_ast::hankel_h2_ast(args));
    }
    "KelvinBer" if args.len() == 1 || args.len() == 2 => {
      return Some(crate::functions::math_ast::kelvin_ber_ast(args));
    }
    "KelvinBei" if args.len() == 1 || args.len() == 2 => {
      return Some(crate::functions::math_ast::kelvin_bei_ast(args));
    }
    "KelvinKer" if args.len() == 1 || args.len() == 2 => {
      return Some(crate::functions::math_ast::kelvin_ker_ast(args));
    }
    "KelvinKei" if args.len() == 1 || args.len() == 2 => {
      return Some(crate::functions::math_ast::kelvin_kei_ast(args));
    }
    "AiryAi" if args.len() == 1 => {
      return Some(crate::functions::math_ast::airy_ai_ast(args));
    }
    "AiryAiPrime" if args.len() == 1 => {
      return Some(crate::functions::math_ast::airy_ai_prime_ast(args));
    }
    "AiryBi" if args.len() == 1 => {
      return Some(crate::functions::math_ast::airy_bi_ast(args));
    }
    "ScorerHi" if args.len() == 1 => {
      return Some(crate::functions::math_ast::scorer_hi_ast(args));
    }
    "ScorerGi" if args.len() == 1 => {
      return Some(crate::functions::math_ast::scorer_gi_ast(args));
    }
    "AiryBiPrime" if args.len() == 1 => {
      return Some(crate::functions::math_ast::airy_bi_prime_ast(args));
    }
    "AiryAiZero" if args.len() == 1 => {
      return Some(crate::functions::math_ast::airy_ai_zero_ast(args));
    }
    "AiryBiZero" if args.len() == 1 => {
      return Some(crate::functions::math_ast::airy_bi_zero_ast(args));
    }
    "ZetaZero" if !args.is_empty() && args.len() <= 3 => {
      return Some(crate::functions::math_ast::zeta_zero_ast(args));
    }
    "Hypergeometric0F1" if args.len() == 2 => {
      return Some(crate::functions::math_ast::hypergeometric_0f1_ast(args));
    }
    "Hypergeometric1F1" if args.len() == 3 => {
      return Some(crate::functions::math_ast::hypergeometric1f1_ast(args));
    }
    "Hypergeometric2F1" if args.len() == 4 => {
      return Some(crate::functions::math_ast::hypergeometric2f1_ast(args));
    }
    "HypergeometricU" if args.len() == 3 => {
      return Some(crate::functions::math_ast::hypergeometric_u_ast(args));
    }
    "MittagLefflerE" if args.len() == 2 || args.len() == 3 => {
      return Some(crate::functions::math_ast::mittag_leffler_e_ast(args));
    }
    "NevilleThetaS" | "NevilleThetaC" | "NevilleThetaD" | "NevilleThetaN" => {
      return Some(crate::functions::math_ast::neville_theta_ast(name, args));
    }
    "EllipticK" if args.len() == 1 => {
      return Some(crate::functions::math_ast::elliptic_k_ast(args));
    }
    "EllipticExp" if args.len() == 2 => {
      return Some(crate::functions::math_ast::elliptic_exp_ast(args));
    }
    "EllipticE" if args.len() == 1 || args.len() == 2 => {
      return Some(crate::functions::math_ast::elliptic_e_ast(args));
    }
    "EllipticF" if args.len() == 2 => {
      return Some(crate::functions::math_ast::elliptic_f_ast(args));
    }
    "EllipticPi" if args.len() == 2 || args.len() == 3 => {
      return Some(crate::functions::math_ast::elliptic_pi_ast(args));
    }
    "JacobiZeta" if args.len() == 2 => {
      return Some(crate::functions::math_ast::jacobi_zeta_ast(args));
    }
    "JacobiEpsilon" if args.len() == 2 => {
      return Some(crate::functions::math_ast::jacobi_epsilon_ast(args));
    }
    "EllipticNomeQ" if args.len() == 1 => {
      return Some(crate::functions::math_ast::elliptic_nome_q_ast(args));
    }
    "InverseEllipticNomeQ" if args.len() == 1 => {
      return Some(crate::functions::math_ast::inverse_elliptic_nome_q_ast(
        args,
      ));
    }
    "CarlsonRC" if args.len() == 2 => {
      return Some(crate::functions::math_ast::carlson_rc_ast(args));
    }
    "CarlsonRF" if args.len() == 3 => {
      return Some(crate::functions::math_ast::carlson_rf_ast(args));
    }
    "CarlsonRD" if args.len() == 3 => {
      return Some(crate::functions::math_ast::carlson_rd_ast(args));
    }
    "CarlsonRJ" if args.len() == 4 => {
      return Some(crate::functions::math_ast::carlson_rj_ast(args));
    }
    "CarlsonRG" if args.len() == 3 => {
      return Some(crate::functions::math_ast::carlson_rg_ast(args));
    }
    "CarlsonRE" if args.len() == 2 => {
      return Some(crate::functions::math_ast::carlson_re_ast(args));
    }
    "CarlsonRK" if args.len() == 2 => {
      return Some(crate::functions::math_ast::carlson_rk_ast(args));
    }
    "DedekindEta" if args.len() == 1 => {
      return Some(crate::functions::math_ast::dedekind_eta_ast(args));
    }
    "ModularLambda" if args.len() == 1 => {
      return Some(crate::functions::math_ast::modular_lambda_ast(args));
    }
    "WeierstrassInvariants" if args.len() == 1 => {
      return Some(crate::functions::math_ast::weierstrass_invariants_ast(
        args,
      ));
    }
    "WeierstrassHalfPeriods" if args.len() == 1 => {
      return Some(crate::functions::math_ast::weierstrass_half_periods_ast(
        args,
      ));
    }
    "KleinInvariantJ" if args.len() == 1 => {
      return Some(crate::functions::math_ast::klein_invariant_j_ast(args));
    }
    "Zeta" if args.len() == 1 || args.len() == 2 => {
      return Some(crate::functions::math_ast::zeta_ast(args));
    }
    "HurwitzZeta" if args.len() == 2 => {
      return Some(crate::functions::math_ast::hurwitz_zeta_ast(args));
    }
    "DirichletEta" if args.len() == 1 => {
      return Some(crate::functions::math_ast::dirichlet_eta_ast(args));
    }
    "DirichletLambda" if args.len() == 1 => {
      return Some(crate::functions::math_ast::dirichlet_lambda_ast(args));
    }
    "DirichletBeta" if args.len() == 1 => {
      return Some(crate::functions::math_ast::dirichlet_beta_ast(args));
    }
    "RiemannSiegelZ" if args.len() == 1 => {
      return Some(crate::functions::math_ast::riemann_siegel_z_ast(args));
    }
    "RiemannSiegelTheta" if args.len() == 1 => {
      return Some(crate::functions::math_ast::riemann_siegel_theta_ast(args));
    }
    // A pattern is not rewritten to `PolyGamma[0, …]`.
    "PolyGamma"
      if args.len() == 1
        && crate::evaluator::pattern_matching::contains_pattern(&args[0]) =>
    {
      return Some(Ok(unevaluated(name, args)));
    }
    "PolyGamma" if args.len() == 1 || args.len() == 2 => {
      return Some(crate::functions::math_ast::polygamma_ast(args));
    }
    // LegendreP[n, m, a, z] and LegendreQ[n, m, a, z]: type 1 is the
    // default LegendreP[n, m, z]; the others are evaluated for inexact
    // arguments.
    "LegendreP" | "LaguerreL" | "HermiteH" | "ChebyshevT" | "ChebyshevU"
      if let Some(polynomial) =
        crate::functions::math_ast::inexact_degree(name, args) =>
    {
      return Some(Ok(polynomial));
    }
    // U_n(1) = 1 + n
    "ChebyshevU" if args.len() == 2 && matches!(args[1], Expr::Integer(1)) => {
      return Some(evaluate_expr_to_expr(&plus2(
        Expr::Integer(1),
        args[0].clone(),
      )));
    }
    "LegendreP" | "LegendreQ" if args.len() == 4 => {
      return Some(crate::functions::math_ast::legendre_typed_ast(name, args));
    }
    "LegendreP" if args.len() == 2 || args.len() == 3 => {
      return Some(crate::functions::math_ast::legendre_p_ast(args));
    }
    "JacobiP" if args.len() == 4 => {
      return Some(crate::functions::math_ast::jacobi_p_ast(args));
    }
    "SphericalHarmonicY" if args.len() == 4 => {
      return Some(crate::functions::math_ast::spherical_harmonic_y_ast(args));
    }
    "LegendreQ" if args.len() == 2 || args.len() == 3 => {
      return Some(crate::functions::math_ast::legendre_q_ast(args));
    }
    // Nielsen generalized polylogarithm PolyLog[n, p, z]: PolyLog[n, 1, z]
    // is PolyLog[n + 1, z] and PolyLog[0, p, z] is (-Log[1 - z])^p / p!.
    "PolyLog" if args.len() == 3 => {
      if matches!(&args[1], Expr::Integer(1)) {
        return Some(crate::evaluator::evaluate_expr_to_expr(&call(
          "PolyLog",
          vec![
            call("Plus", vec![args[0].clone(), Expr::Integer(1)]),
            args[2].clone(),
          ],
        )));
      }
      if let (Expr::Integer(n), Expr::Integer(0)) = (&args[0], &args[1]) {
        if *n >= 0 && matches!(&args[2], Expr::Integer(0)) {
          return Some(Ok(id_expr("Infinity")));
        }
        // (-Log[1 - z])^0 and its derivatives.
        if *n <= 0 && !matches!(&args[2], Expr::Integer(1)) {
          return Some(Ok(
            match (*n, crate::syntax::contains_inexact(&args[2])) {
              (0, true) => Expr::Real(1.0),
              (0, false) => Expr::Integer(1),
              (_, true) => Expr::Real(0.0),
              (_, false) => Expr::Integer(0),
            },
          ));
        }
      }
      if let (Expr::Integer(0), Expr::Integer(p)) = (&args[0], &args[1])
        && *p > 0
      {
        let log = call(
          "Log",
          vec![call(
            "Plus",
            vec![
              Expr::Integer(1),
              call("Times", vec![Expr::Integer(-1), args[2].clone()]),
            ],
          )],
        );
        return Some(crate::evaluator::evaluate_expr_to_expr(&call(
          "Times",
          vec![
            call("Power", vec![Expr::Integer(-1), Expr::Integer(*p)]),
            call("Power", vec![log, Expr::Integer(*p)]),
            call(
              "Power",
              vec![call1("Factorial", Expr::Integer(*p)), Expr::Integer(-1)],
            ),
          ],
        )));
      }
      if let Some(result) = nielsen_polylog_of_number(args) {
        return Some(result);
      }
      if let Some(result) = nielsen_polylog_closed_form(args) {
        return Some(result);
      }
      return Some(Ok(unevaluated("PolyLog", args)));
    }
    "PolyLog" if args.len() == 2 => {
      return Some(crate::functions::math_ast::polylog_ast(args));
    }
    "PolygonalNumber" if args.len() == 1 || args.len() == 2 => {
      return Some(crate::functions::math_ast::polygonal_number_ast(args));
    }
    "Hyperfactorial" if args.len() == 1 => {
      return Some(crate::functions::math_ast::hyperfactorial_ast(args));
    }
    "DeBruijnSequence" if args.len() == 2 => {
      return Some(crate::functions::math_ast::debruijn_sequence_ast(args));
    }
    "BellY" if args.len() == 3 => {
      return Some(crate::functions::math_ast::bell_y_ast(args));
    }
    "BellY" if args.len() == 1 => {
      return Some(crate::functions::math_ast::bell_y_matrix_ast(args));
    }
    "FiniteGroupCount" if args.len() == 1 => {
      return Some(crate::functions::math_ast::finite_group_count_ast(args));
    }
    "FiniteAbelianGroupCount" if args.len() == 1 => {
      return Some(crate::functions::math_ast::finite_abelian_group_count_ast(
        args,
      ));
    }
    "PerfectNumber" if args.len() == 1 => {
      return Some(crate::functions::math_ast::perfect_number_ast(args));
    }
    "RamanujanTau" if args.len() == 1 => {
      return Some(crate::functions::math_ast::ramanujan_tau_ast(args));
    }
    "RamanujanTauTheta" if args.len() == 1 => {
      return Some(crate::functions::math_ast::ramanujan_tau_theta_ast(args));
    }
    "RamanujanTauZ" if args.len() == 1 => {
      return Some(crate::functions::math_ast::ramanujan_tau_z_ast(args));
    }
    "RamanujanTauL" if args.len() == 1 => {
      return Some(crate::functions::math_ast::ramanujan_tau_l_ast(args));
    }
    "PowersRepresentations" if args.len() == 3 => {
      return Some(crate::functions::math_ast::powers_representations_ast(
        args,
      ));
    }
    "BarnesG" if args.len() == 1 => {
      return Some(crate::functions::math_ast::barnes_g_ast(args));
    }
    "LerchPhi" if args.len() >= 3 => {
      return Some(crate::functions::math_ast::lerch_phi_ast(args));
    }
    "HurwitzLerchPhi" if args.len() == 3 => {
      return Some(crate::functions::math_ast::hurwitz_lerch_phi_ast(args));
    }
    "ExpIntegralEi" if args.len() == 1 => {
      return Some(crate::functions::math_ast::exp_integral_ei_ast(args));
    }
    "ExpIntegralE" if args.len() == 2 => {
      return Some(crate::functions::math_ast::exp_integral_e_ast(args));
    }
    "CosIntegral" if args.len() == 1 => {
      return Some(crate::functions::math_ast::cos_integral_ast(args));
    }
    "SinIntegral" if args.len() == 1 => {
      return Some(crate::functions::math_ast::sin_integral_ast(args));
    }
    "FresnelS" if args.len() == 1 => {
      return Some(crate::functions::math_ast::fresnel_s_ast(args));
    }
    "FresnelC" if args.len() == 1 => {
      return Some(crate::functions::math_ast::fresnel_c_ast(args));
    }
    "FresnelF" | "FresnelG" if args.len() == 1 => {
      return Some(crate::functions::math_ast::fresnel_fg_ast(name, args));
    }
    "SinhIntegral" if args.len() == 1 => {
      return Some(crate::functions::math_ast::sinh_integral_ast(args));
    }
    "CoshIntegral" if args.len() == 1 => {
      return Some(crate::functions::math_ast::cosh_integral_ast(args));
    }
    "BetaRegularized" if args.len() == 3 => {
      return Some(crate::functions::math_ast::beta_regularized_ast(args));
    }
    // Generalized form BetaRegularized[z0, z1, a, b] =
    // BetaRegularized[z1, a, b] - BetaRegularized[z0, a, b]. wolframscript
    // evaluates it (exactly or numerically) when every argument is a number,
    // and otherwise keeps the 4-argument form symbolic.
    "BetaRegularized" if args.len() == 4 => {
      if args[2..].iter().any(|p| matches!(p, Expr::Integer(0))) {
        return Some(Ok(Expr::Integer(0)));
      }
      if args.iter().all(is_numeric_literal) {
        let f = |z: &Expr| {
          call(
            "BetaRegularized",
            vec![z.clone(), args[2].clone(), args[3].clone()],
          )
        };
        let diff = minus2(f(&args[1]), f(&args[0]));
        return Some(crate::evaluator::evaluate_expr_to_expr(&diff));
      }
      return Some(Ok(unevaluated("BetaRegularized", args)));
    }
    "MarcumQ" if args.len() == 3 || args.len() == 4 => {
      return Some(crate::functions::math_ast::marcum_q_ast(args));
    }
    "OwenT" if args.len() == 2 => {
      return Some(crate::functions::math_ast::owen_t_ast(args));
    }
    // 1/Gamma[a] vanishes at the poles of Gamma, and an empty range has no
    // mass.
    // The tail from the pole at 0 of a negative order is infinite.
    "GammaRegularized"
      if args.len() == 2
        && matches!(&args[1], Expr::Integer(0))
        && !matches!(&args[0], Expr::Integer(0))
        && crate::functions::math_ast::is_concrete_number(&args[0])
        && crate::functions::math_ast::try_eval_to_f64(&args[0])
          .is_some_and(|a| a < 0.0) =>
    {
      return Some(Ok(id_expr("ComplexInfinity")));
    }
    // All of a negative integer order lies at 0.
    "GammaRegularized"
      if args.len() == 3
        && matches!(&args[0], Expr::Integer(a) if *a < 0)
        && crate::functions::math_ast::try_eval_to_f64(&args[1])
          .is_some_and(|z| z == 0.0)
        && !crate::functions::math_ast::try_eval_to_f64(&args[2])
          .is_some_and(|z| z == 0.0) =>
    {
      return Some(Ok(
        if matches!(&args[2], Expr::Identifier(s) if s == "Infinity") {
          id_expr("ComplexInfinity")
        } else if args[1..].iter().any(crate::syntax::contains_inexact) {
          Expr::Real(1.0)
        } else {
          Expr::Integer(1)
        },
      ));
    }
    "GammaRegularized"
      if args.len() == 3
        && matches!(&args[1], Expr::Integer(0))
        && matches!(&args[2], Expr::Identifier(s) if s == "Infinity")
        && crate::functions::math_ast::is_concrete_number(&args[0])
        && crate::functions::math_ast::try_eval_to_f64(&args[0])
          .is_some_and(|a| a > 0.0) =>
    {
      return Some(Ok(Expr::Integer(1)));
    }
    "GammaRegularized"
      if (args.len() == 3 || args.len() == 2)
        && matches!(&args[0], Expr::Integer(a) if *a <= 0)
        || args.len() == 3
          && crate::evaluator::expr_equal(&args[1], &args[2]) =>
    {
      return Some(Ok(Expr::Integer(0)));
    }
    "GammaRegularized" if args.len() == 2 => {
      return Some(crate::functions::math_ast::gamma_regularized_ast(args));
    }
    "InverseGammaRegularized" if args.len() == 2 || args.len() == 3 => {
      return Some(crate::functions::math_ast::inverse_gamma_regularized_ast(
        args,
      ));
    }
    "InverseBetaRegularized" if args.len() == 3 || args.len() == 4 => {
      return Some(crate::functions::math_ast::inverse_beta_regularized_ast(
        args,
      ));
    }
    // Generalized form GammaRegularized[a, z0, z1] = GammaRegularized[a, z0] -
    // GammaRegularized[a, z1]. wolframscript keeps this symbolic except for the
    // elementary a == 1 case (GammaRegularized[1, z] = E^-z). Match that and
    // otherwise leave the 3-arg form unevaluated (rather than emitting ::argrx).
    "GammaRegularized" if args.len() == 3 => {
      // With an inexact (machine-real) argument, evaluate numerically as the
      // difference GammaRegularized[a, z0] - GammaRegularized[a, z1]; exact
      // arguments stay symbolic, matching wolframscript.
      if args.iter().any(|a| matches!(a, Expr::Real(_))) {
        // With all three values finite, take the difference from the tail
        // that keeps its accuracy: P(z1) - P(z0) below the bulk (so
        // GammaRegularized[a, 0, z] is the lower series itself, not
        // 1 - Q), Q(z0) - Q(z1) above it.
        let val = |e: &Expr| match e {
          Expr::Integer(n) => Some(*n as f64),
          Expr::Real(f) => Some(*f),
          _ => crate::functions::math_ast::try_eval_to_f64(e),
        };
        if let (Some(a), Some(z0), Some(z1)) =
          (val(&args[0]), val(&args[1]), val(&args[2]))
          && a > 0.0
          && z0 >= 0.0
          && z1 >= 0.0
          && z0.is_finite()
          && z1.is_finite()
        {
          use crate::functions::math_ast::gamma::gamma_regularized_pq;
          let (p0, q0) = gamma_regularized_pq(a, z0);
          let (p1, q1) = gamma_regularized_pq(a, z1);
          let lower = z0.max(z1) < a + 1.0;
          return Some(Ok(Expr::Real(if lower { p1 - p0 } else { q0 - q1 })));
        }
        // A symbolic argument keeps the 3-argument form, as in
        // wolframscript (GammaRegularized[1 + Floor[x], 0, 2.]); with
        // infinite limits the difference of the 2-argument forms is used.
        let is_infinite = |e: &Expr| {
          matches!(e, Expr::Identifier(s) if s == "Infinity")
            || crate::functions::math_ast::is_neg_infinity(e)
        };
        if args.iter().all(|e| val(e).is_some() || is_infinite(e)) {
          let g = |z: &Expr| {
            call("GammaRegularized", vec![args[0].clone(), z.clone()])
          };
          let diff = minus2(g(&args[1]), g(&args[2]));
          return Some(crate::evaluator::evaluate_expr_to_expr(&diff));
        }
        return Some(Ok(unevaluated("GammaRegularized", args)));
      }
      if matches!(&args[0], Expr::Integer(1)) {
        let exp_neg = |z: &Expr| pow(const_expr("E"), neg(z.clone()));
        let diff = minus2(exp_neg(&args[1]), exp_neg(&args[2]));
        return Some(crate::evaluator::evaluate_expr_to_expr(&diff));
      }
      return Some(Ok(unevaluated("GammaRegularized", args)));
    }
    "Hypergeometric1F1Regularized" if args.len() == 3 => {
      return Some(
        crate::functions::math_ast::hypergeometric_1f1_regularized_ast(args),
      );
    }
    "WhittakerM" if args.len() == 3 => {
      return Some(crate::functions::math_ast::whittaker_m_ast(args));
    }
    "WhittakerW" if args.len() == 3 => {
      return Some(crate::functions::math_ast::whittaker_w_ast(args));
    }
    "AppellF1" if args.len() == 6 => {
      return Some(crate::functions::math_ast::appell_f1_ast(args));
    }
    "AppellF2" if args.len() == 7 => {
      return Some(crate::functions::math_ast::appell_f2_ast(args));
    }
    "AppellF3" if args.len() == 7 => {
      return Some(crate::functions::math_ast::appell_f3_ast(args));
    }
    "AppellF4" if args.len() == 6 => {
      return Some(crate::functions::math_ast::appell_f4_ast(args));
    }
    "BesselI" if args.len() == 2 => {
      return Some(crate::functions::math_ast::bessel_i_ast(args));
    }
    "BesselK" if args.len() == 2 => {
      return Some(crate::functions::math_ast::bessel_k_ast(args));
    }
    // EllipticThetaPrime[a, q] — EllipticThetaPrime[a, 0, q].
    "EllipticThetaPrime" if args.len() == 2 => {
      return Some(
        match crate::functions::math_ast::elliptic_theta_prime_ast(&[
          args[0].clone(),
          Expr::Integer(0),
          args[1].clone(),
        ]) {
          Ok(Expr::FunctionCall { ref name, .. })
            if name == "EllipticThetaPrime" =>
          {
            Ok(unevaluated("EllipticThetaPrime", args))
          }
          other => other,
        },
      );
    }
    "EllipticThetaPrime" if args.len() == 3 => {
      return Some(crate::functions::math_ast::elliptic_theta_prime_ast(args));
    }
    // EllipticTheta[a, q] — the theta constant EllipticTheta[a, 0, q].
    "EllipticTheta" if args.len() == 2 => {
      return Some(
        match crate::functions::math_ast::elliptic_theta_ast(&[
          args[0].clone(),
          Expr::Integer(0),
          args[1].clone(),
        ]) {
          Ok(Expr::FunctionCall { ref name, .. })
            if name == "EllipticTheta" =>
          {
            Ok(unevaluated("EllipticTheta", args))
          }
          other => other,
        },
      );
    }
    "EllipticTheta" if args.len() == 3 => {
      return Some(crate::functions::math_ast::elliptic_theta_ast(args));
    }
    // The Weierstrass functions thread over a list of arguments, though
    // not over their invariants or half-periods.
    "WeierstrassP" | "WeierstrassPPrime" | "WeierstrassZeta"
    | "WeierstrassSigma"
      if args.len() == 2
        && matches!(args[0], Expr::List(_))
        && matches!(args[1], Expr::List(_)) =>
    {
      let Expr::List(items) = &args[0] else {
        unreachable!()
      };
      return Some(
        items
          .iter()
          .map(|item| {
            crate::evaluator::evaluate_function_call_ast(
              name,
              &[item.clone(), args[1].clone()],
            )
          })
          .collect::<Result<Vec<_>, _>>()
          .map(|items| Expr::List(items.into())),
      );
    }
    "WeierstrassP" if args.len() == 2 => {
      return Some(crate::functions::math_ast::weierstrass_p_ast(args));
    }
    "WeierstrassPPrime" if args.len() == 2 => {
      return Some(crate::functions::math_ast::weierstrass_p_prime_ast(args));
    }
    "WeierstrassZeta" | "WeierstrassSigma" if args.len() == 2 => {
      return Some(crate::functions::math_ast::weierstrass_zeta_sigma_ast(
        name, args,
      ));
    }
    "InverseWeierstrassP" if args.len() == 2 => {
      return Some(crate::functions::math_ast::inverse_weierstrass_p_ast(args));
    }
    "JacobiAmplitude" if args.len() == 2 => {
      return Some(crate::functions::math_ast::jacobi_amplitude_ast(args));
    }
    "JacobiDN" if args.len() == 2 => {
      return Some(crate::functions::math_ast::jacobi_dn_ast(args));
    }
    "JacobiSN" if args.len() == 2 => {
      return Some(crate::functions::math_ast::jacobi_sn_ast(args));
    }
    "JacobiCN" if args.len() == 2 => {
      return Some(crate::functions::math_ast::jacobi_cn_ast(args));
    }
    "InverseJacobiSN" if args.len() == 2 => {
      return Some(crate::functions::math_ast::inverse_jacobi_sn_ast(args));
    }
    "InverseJacobiCN" if args.len() == 2 => {
      return Some(crate::functions::math_ast::inverse_jacobi_cn_ast(args));
    }
    "InverseJacobiDN" if args.len() == 2 => {
      return Some(crate::functions::math_ast::inverse_jacobi_dn_ast(args));
    }
    "InverseJacobiCD" if args.len() == 2 => {
      return Some(crate::functions::math_ast::inverse_jacobi_cd_ast(args));
    }
    "InverseJacobiSC" if args.len() == 2 => {
      return Some(crate::functions::math_ast::inverse_jacobi_sc_ast(args));
    }
    "InverseJacobiCS" if args.len() == 2 => {
      return Some(crate::functions::math_ast::inverse_jacobi_cs_ast(args));
    }
    "InverseJacobiSD" if args.len() == 2 => {
      return Some(crate::functions::math_ast::inverse_jacobi_sd_ast(args));
    }
    "InverseJacobiDS" if args.len() == 2 => {
      return Some(crate::functions::math_ast::inverse_jacobi_ds_ast(args));
    }
    "InverseJacobiNS" if args.len() == 2 => {
      return Some(crate::functions::math_ast::inverse_jacobi_ns_ast(args));
    }
    "InverseJacobiNC" if args.len() == 2 => {
      return Some(crate::functions::math_ast::inverse_jacobi_nc_ast(args));
    }
    "InverseJacobiND" if args.len() == 2 => {
      return Some(crate::functions::math_ast::inverse_jacobi_nd_ast(args));
    }
    "InverseJacobiDC" if args.len() == 2 => {
      return Some(crate::functions::math_ast::inverse_jacobi_dc_ast(args));
    }
    "JacobiSC" if args.len() == 2 => {
      return Some(crate::functions::math_ast::jacobi_sc_ast(args));
    }
    "JacobiDC" if args.len() == 2 => {
      return Some(crate::functions::math_ast::jacobi_dc_ast(args));
    }
    "JacobiCD" if args.len() == 2 => {
      return Some(crate::functions::math_ast::jacobi_cd_ast(args));
    }
    "JacobiSD" if args.len() == 2 => {
      return Some(crate::functions::math_ast::jacobi_sd_ast(args));
    }
    "JacobiCS" if args.len() == 2 => {
      return Some(crate::functions::math_ast::jacobi_cs_ast(args));
    }
    "JacobiDS" if args.len() == 2 => {
      return Some(crate::functions::math_ast::jacobi_ds_ast(args));
    }
    "JacobiNS" if args.len() == 2 => {
      return Some(crate::functions::math_ast::jacobi_ns_ast(args));
    }
    "JacobiND" if args.len() == 2 => {
      return Some(crate::functions::math_ast::jacobi_nd_ast(args));
    }
    "JacobiNC" if args.len() == 2 => {
      return Some(crate::functions::math_ast::jacobi_nc_ast(args));
    }
    "ChebyshevT" if args.len() == 2 => {
      return Some(crate::functions::math_ast::chebyshev_t_ast(args));
    }
    "ChebyshevU" if args.len() == 2 => {
      return Some(crate::functions::math_ast::chebyshev_u_ast(args));
    }
    "GegenbauerC" if args.len() == 2 || args.len() == 3 => {
      return Some(crate::functions::math_ast::gegenbauer_c_ast(args));
    }
    "ZernikeR" if args.len() == 3 => {
      return Some(crate::functions::math_ast::zernike_r_ast(args));
    }
    "LaguerreL" if args.len() == 2 || args.len() == 3 => {
      return Some(crate::functions::math_ast::laguerre_l_ast(args));
    }
    "Beta" if args.len() == 2 || args.len() == 3 => {
      return Some(crate::functions::math_ast::beta_ast(args));
    }
    // Generalized incomplete Beta: Beta[z0, z1, a, b] = Beta[z1, a, b] -
    // Beta[z0, a, b], evaluated when all arguments are numbers (symbolic
    // otherwise), matching wolframscript.
    "Beta" if args.len() == 4 => {
      if crate::evaluator::expr_equal(&args[0], &args[1])
        && !crate::syntax::contains_inexact(&args[0])
      {
        return Some(Ok(Expr::Integer(0)));
      }
      if args.iter().all(is_numeric_literal) {
        let f = |z: &Expr| {
          call("Beta", vec![z.clone(), args[2].clone(), args[3].clone()])
        };
        let diff = minus2(f(&args[1]), f(&args[0]));
        return Some(crate::evaluator::evaluate_expr_to_expr(&diff));
      }
      return Some(Ok(unevaluated("Beta", args)));
    }
    "LogIntegral" if args.len() == 1 => {
      return Some(crate::functions::math_ast::log_integral_ast(args));
    }
    "RiemannR" if args.len() == 1 => {
      return Some(crate::functions::math_ast::riemann_r_ast(args));
    }
    // A list of points gives a list of values.
    // The parameters of each kind go in order.
    "HypergeometricPFQ"
      if let [Expr::List(upper), Expr::List(lower), z] = args
        && let cmp = crate::functions::list_helpers_ast::canonical_cmp
        && !(upper.is_sorted_by(|a, b| cmp(a, b).is_le())
          && lower.is_sorted_by(|a, b| cmp(a, b).is_le())) =>
    {
      let sorted = |items: &[Expr]| {
        let mut items = items.to_vec();
        items.sort_by(cmp);
        Expr::List(items.into())
      };
      return Some(crate::evaluator::evaluate_function_call_ast(
        name,
        &[sorted(upper), sorted(lower), z.clone()],
      ));
    }
    "HypergeometricPFQ" | "HypergeometricPFQRegularized"
      if args.len() == 3 && matches!(&args[2], Expr::List(_)) =>
    {
      let Expr::List(points) = &args[2] else {
        unreachable!()
      };
      return Some(
        points
          .iter()
          .map(|z| {
            crate::evaluator::evaluate_function_call_ast(
              name,
              &[args[0].clone(), args[1].clone(), z.clone()],
            )
          })
          .collect::<Result<Vec<_>, _>>()
          .map(|values| Expr::List(values.into())),
      );
    }
    "HypergeometricPFQ" if args.len() == 3 => {
      return Some(crate::functions::math_ast::hypergeometric_pfq_ast(args));
    }
    "MeijerG" if args.len() == 3 || args.len() == 4 => {
      return Some(crate::functions::math_ast::meijer_g_ast(args));
    }
    "HypergeometricPFQRegularized" if args.len() == 3 => {
      return Some(
        crate::functions::math_ast::hypergeometric_pfq_regularized_ast(args),
      );
    }
    "Hypergeometric2F1Regularized" if args.len() == 4 => {
      return Some(
        crate::functions::math_ast::hypergeometric_2f1_regularized_ast(args),
      );
    }
    "QPochhammer" if (1..=3).contains(&args.len()) => {
      return Some(crate::functions::math_ast::q_pochhammer_ast(args));
    }
    "CoulombF" => {
      return Some(crate::functions::math_ast::coulomb_f_ast(args));
    }
    "CoulombG" => {
      return Some(crate::functions::math_ast::coulomb_g_ast(args));
    }
    "CoulombH1" => {
      return Some(crate::functions::math_ast::coulomb_h1_ast(args));
    }
    "CoulombH2" => {
      return Some(crate::functions::math_ast::coulomb_h2_ast(args));
    }
    "SphericalBesselJ" if args.len() == 2 => {
      return Some(crate::functions::math_ast::spherical_bessel_j_ast(args));
    }
    "SphericalBesselY" if args.len() == 2 => {
      return Some(crate::functions::math_ast::spherical_bessel_y_ast(args));
    }
    "SphericalHankelH1" if args.len() == 2 => {
      return Some(crate::functions::math_ast::spherical_hankel_h1_ast(args));
    }
    "SphericalHankelH2" if args.len() == 2 => {
      return Some(crate::functions::math_ast::spherical_hankel_h2_ast(args));
    }
    "LogGamma" if args.len() == 1 => {
      return Some(crate::functions::math_ast::log_gamma_ast(args));
    }
    "HermiteH" if args.len() == 2 => {
      return Some(crate::functions::math_ast::hermite_h_ast(args));
    }
    "StruveH" if args.len() == 2 => {
      return Some(crate::functions::math_ast::struve_h_ast(args));
    }
    "AngerJ" if args.len() == 2 => {
      return Some(crate::functions::math_ast::anger_j_ast(args));
    }
    "WeberE" if args.len() == 2 => {
      return Some(crate::functions::math_ast::weber_e_ast(args));
    }
    "AngerJ" | "WeberE"
      if args.len() == 3
        && matches!(args[1], Expr::Integer(0) | Expr::Real(0.0)) =>
    {
      return Some(crate::evaluator::evaluate_function_call_ast(
        name,
        &[args[0].clone(), args[2].clone()],
      ));
    }
    "AngerJ" | "WeberE" if args.len() == 3 => {
      return Some(crate::functions::math_ast::associated_anger_weber_ast(
        name, args,
      ));
    }
    "WignerD" if args.len() == 2 || args.len() == 4 => {
      return Some(crate::functions::math_ast::wigner_d_ast(args));
    }
    "StruveL" if args.len() == 2 => {
      return Some(crate::functions::math_ast::struve_l_ast(args));
    }
    "Hypergeometric0F1Regularized" if args.len() == 2 => {
      return Some(
        crate::functions::math_ast::hypergeometric_0f1_regularized_ast(args),
      );
    }
    "N" if !args.is_empty() && args.len() <= 2 => {
      return Some(crate::functions::math_ast::n_ast(args));
    }
    "SetPrecision" if args.len() == 2 => {
      return Some(crate::functions::math_ast::set_precision_ast(args));
    }
    "SetAccuracy" if args.len() == 2 => {
      return Some(crate::functions::math_ast::set_accuracy_ast(args));
    }
    "RandomInteger" => {
      return Some(crate::functions::math_ast::random_integer_ast(args));
    }
    "RandomPrime" if !args.is_empty() && args.len() <= 2 => {
      return Some(crate::functions::math_ast::random_prime_ast(args));
    }
    "RandomReal" => {
      return Some(crate::functions::math_ast::random_real_ast(args));
    }
    "RandomComplex" => {
      return Some(crate::functions::math_ast::random_complex_ast(args));
    }
    // A count past the machine integers reaches the RandomReal that draws
    // the values, which refuses it; the call stays as it is.
    "RandomColor" | "RandomDate" | "RandomTime"
      if matches!(args.last(), Some(Expr::Integer(n)) if i64::try_from(*n).is_err())
        || matches!(args.last(), Some(Expr::BigInteger(_))) =>
    {
      let range = match name {
        "RandomColor" => {
          Some(Expr::List(vec![Expr::Integer(0), Expr::Integer(1)].into()))
        }
        "RandomTime" => Some(Expr::List(
          vec![Expr::Integer(0), Expr::Integer(86400)].into(),
        )),
        // This year, in absolute seconds.
        _ => crate::functions::datetime_ast::date_list_ast(&[])
          .ok()
          .and_then(|d| match &d {
            Expr::List(f) => f.first().and_then(expr_to_i128),
            _ => None,
          })
          .and_then(|year| {
            let start = |y: i128| {
              evaluate_expr_to_expr(&Expr::FunctionCall {
                name: "AbsoluteTime".into(),
                args: vec![Expr::List(vec![Expr::Integer(y)].into())].into(),
              })
              .ok()
            };
            Some(Expr::List(vec![start(year)?, start(year + 1)?].into()))
          }),
      };
      if let (Some(range), Some(count)) = (range, args.last()) {
        let random_real = Expr::FunctionCall {
          name: "RandomReal".into(),
          args: vec![range, count.clone()].into(),
        };
        crate::emit_message(&crate::syntax::format_message_pieces(&[
crate::syntax::MessagePiece::Text("RandomReal::array: The array dimensions ".to_string()),
crate::syntax::MessagePiece::Expr(count),
crate::syntax::MessagePiece::Text(" given in position 2 of ".to_string()),
crate::syntax::MessagePiece::Expr(&random_real),
crate::syntax::MessagePiece::Text(" should be a list of non-negative machine-sized integers giving the dimensions for the result.".to_string()),
]));
      }
      return Some(Ok(unevaluated(name, args)));
    }
    "RandomColor" if args.len() <= 2 => {
      return Some(crate::functions::math_ast::random_color_ast(args));
    }
    "RandomDate" if args.len() <= 1 => {
      return Some(crate::functions::math_ast::random_date_ast(args));
    }
    "RandomTime" if args.len() <= 2 => {
      return Some(crate::functions::math_ast::random_time_ast(args));
    }
    "Random" => {
      return Some(crate::functions::math_ast::random_ast(args));
    }
    "RandomChoice" if !args.is_empty() && args.len() <= 2 => {
      return Some(crate::functions::math_ast::random_choice_ast(args));
    }
    "RandomGraph" if !args.is_empty() => {
      return Some(crate::functions::math_ast::random_graph_ast(args));
    }
    "RandomSample" if !args.is_empty() && args.len() <= 2 => {
      return Some(crate::functions::math_ast::random_sample_ast(args));
    }
    "RandomPermutation" if !args.is_empty() && args.len() <= 2 => {
      return Some(crate::functions::math_ast::random_permutation_ast(args));
    }
    // WorkingPrecision -> MachinePrecision is the default precision.
    "RandomVariate"
      if (2..=3).contains(&args.len())
        && matches!(
          crate::functions::expr_form::rule_parts(&args[args.len() - 1]),
          Some((Expr::Identifier(n), Expr::Identifier(v), _))
            if n == "WorkingPrecision" && v == "MachinePrecision"
        ) =>
    {
      return Some(crate::evaluator::evaluate_function_call_ast(
        "RandomVariate",
        &args[..args.len() - 1],
      ));
    }
    // RandomVariate[dist, (n,) WorkingPrecision -> p]: inverse-transform
    // samples, the quantile of an exact random level evaluated to p digits.
    "RandomVariate"
      if (2..=3).contains(&args.len())
        && matches!(
          crate::functions::expr_form::rule_parts(&args[args.len() - 1]),
          Some((Expr::Identifier(n), Expr::Integer(_) | Expr::Real(_), _))
            if n == "WorkingPrecision"
        ) =>
    {
      return Some(random_variate_working_precision(args));
    }
    "RandomVariate" if !args.is_empty() && args.len() <= 2 => {
      return Some(crate::functions::math_ast::random_variate_ast(args));
    }
    "PDF" if !args.is_empty() && args.len() <= 2 => {
      return Some(crate::functions::math_ast::pdf_ast(args));
    }
    "CDF" if !args.is_empty() && args.len() <= 2 => {
      return Some(crate::functions::math_ast::cdf_ast(args));
    }
    "SurvivalFunction" if !args.is_empty() && args.len() <= 2 => {
      return Some(crate::functions::math_ast::survival_function_call(args));
    }
    "HazardFunction" | "InverseSurvivalFunction" | "InverseCDF"
      if args.len() == 1 =>
    {
      return Some(
        crate::functions::math_ast::distributions::distribution_operator_ast(
          name, &args[0],
        ),
      );
    }
    "HazardFunction" if args.len() == 2 => {
      return Some(crate::functions::math_ast::hazard_function_ast(args));
    }
    "LogLikelihood" if args.len() == 2 => {
      return Some(crate::functions::math_ast::log_likelihood_ast(args));
    }
    "TransformedDistribution" if args.len() == 2 => {
      return Some(crate::functions::math_ast::transformed_distribution_ast(
        args,
      ));
    }
    "CorrelationFunction" if args.len() == 2 => {
      return Some(crate::functions::math_ast::correlation_function_ast(args));
    }
    "PartialCorrelationFunction" if args.len() == 2 => {
      return Some(
        crate::functions::math_ast::partial_correlation_function_ast(args),
      );
    }
    // SliceDistribution[proc, t] materializes the process time-slice
    // distribution.
    "SliceDistribution" if args.len() == 2 => {
      if let Expr::FunctionCall {
        name: pname,
        args: dargs,
      } = &args[0]
        && let Some(slice) =
          crate::functions::math_ast::process_slice_distribution(
            pname, dargs, &args[1],
          )
      {
        return Some(crate::evaluator::evaluate_expr_to_expr(&slice));
      }
      return Some(Ok(unevaluated("SliceDistribution", args)));
    }
    "CorrelationFunction" if args.len() == 3 => {
      if let Some(result) = crate::functions::math_ast::process_correlation(
        &args[0], &args[1], &args[2],
      ) {
        return Some(crate::evaluator::evaluate_expr_to_expr(&result));
      }
      return Some(Ok(unevaluated("CorrelationFunction", args)));
    }
    "AbsoluteCorrelationFunction" if args.len() == 3 => {
      if let Some(result) =
        crate::functions::math_ast::process_absolute_correlation(
          &args[0], &args[1], &args[2],
        )
      {
        return Some(crate::evaluator::evaluate_expr_to_expr(&result));
      }
      return Some(Ok(unevaluated("AbsoluteCorrelationFunction", args)));
    }
    "AbsoluteCorrelationFunction" => {
      return Some(crate::functions::absolute_correlation_function_ast(args));
    }
    "BiweightMidvariance" => {
      return Some(crate::functions::math_ast::biweight_midvariance_ast(args));
    }
    // StieltjesGamma[0] is EulerGamma; positive integers and symbols stay
    // symbolic (N picks up the machine values via try_eval_to_f64); other
    // arguments emit StieltjesGamma::intnm like wolframscript
    "StieltjesGamma" if args.len() == 1 => {
      let unevaluated = unevaluated("StieltjesGamma", args);
      return Some(Ok(match &args[0] {
        Expr::Integer(0) => id_expr("EulerGamma"),
        Expr::Integer(n) if *n >= 1 => unevaluated,
        Expr::Identifier(n) if n != "I" => unevaluated,
        // A symbolic expression may still become an order.
        other if is_symbolic_compound(other) => unevaluated,
        other => {
          crate::emit_message(&crate::syntax::format_message_pieces(&[
crate::syntax::MessagePiece::Text("StieltjesGamma::intnm: Non-negative machine-sized integer expected at position 1 in StieltjesGamma[".to_string()),
crate::syntax::MessagePiece::Expr(other),
crate::syntax::MessagePiece::Text("].".to_string()),
]));
          unevaluated
        }
      }));
    }
    // Generalized StieltjesGamma[n, a]: only n = 0 has the closed form
    // -PolyGamma[0, a]; higher orders and symbolic n stay symbolic.
    "StieltjesGamma" if args.len() == 2 => {
      let unevaluated = unevaluated("StieltjesGamma", args);
      return Some(Ok(match &args[0] {
        Expr::Integer(0) => {
          // Expand distributes the minus sign so integer a matches
          // wolframscript (e.g. StieltjesGamma[0, 2] -> -1 + EulerGamma).
          let expr = call1(
            "Expand",
            times(vec![
              Expr::Integer(-1),
              call("PolyGamma", vec![Expr::Integer(0), args[1].clone()]),
            ]),
          );
          crate::evaluator::evaluate_expr_to_expr(&expr).unwrap_or(unevaluated)
        }
        Expr::Integer(n) if *n >= 1 => unevaluated,
        Expr::Identifier(n) if n != "I" => unevaluated,
        other if is_symbolic_compound(other) => unevaluated,
        _ => {
          crate::emit_message(&crate::syntax::format_message_pieces(&[
crate::syntax::MessagePiece::Text("StieltjesGamma::intnm: Non-negative machine-sized integer expected at position 1 in ".to_string()),
crate::syntax::MessagePiece::Expr(&unevaluated),
crate::syntax::MessagePiece::Text(".".to_string()),
]));
          unevaluated
        }
      }));
    }
    // InverseCDF[dist, q] coincides with Quantile[dist, q] for the
    // closed-form distributions (numeric q only)
    "InverseCDF" if args.len() == 2 => {
      // InverseCDF[dist, {p1, ...}] threads over the probability list (the
      // second argument is always a scalar probability).
      if matches!(&args[0], Expr::FunctionCall { .. })
        && let Expr::List(ps) = &args[1]
      {
        let results: Result<Vec<Expr>, _> = ps
          .iter()
          .map(|p| {
            dispatch_math_functions("InverseCDF", &[args[0].clone(), p.clone()])
              .unwrap_or_else(|| {
                Ok(call("InverseCDF", vec![args[0].clone(), p.clone()]))
              })
          })
          .collect();
        return Some(results.map(|v| Expr::List(v.into())));
      }
      if let Expr::FunctionCall {
        name: dist_name,
        args: dargs,
      } = &args[0]
        && let Some(result) =
          crate::functions::math_ast::quantile_distribution_closed_form(
            dist_name, dargs, &args[1],
          )
          .or_else(|| {
            crate::functions::math_ast::symbolic_quantiles::symbolic_quantile(
              dist_name, dargs, &args[1],
            )
          })
      {
        return Some(Ok(result));
      }
      if let Expr::FunctionCall { name, args: dargs } = &args[0]
        && name == "WakebyDistribution"
        && dargs.len() == 5
      {
        let result =
          crate::functions::math_ast::wakeby_quantile(dargs, &args[1]);
        return Some(result.map(|value| {
          if matches!(&value, Expr::FunctionCall { name, .. } if name == "Quantile")
          {
            unevaluated("InverseCDF", args)
          } else {
            value
          }
        }));
      }
      return Some(Ok(unevaluated("InverseCDF", args)));
    }
    "InverseSurvivalFunction" if args.len() == 2 => {
      if let Expr::FunctionCall {
        name: dist_name,
        args: dargs,
      } = &args[0]
        && let Some(result) =
          crate::functions::math_ast::inverse_survival_closed_form(
            dist_name, dargs, &args[1],
          )
      {
        return Some(Ok(result));
      }
      return Some(Ok(unevaluated("InverseSurvivalFunction", args)));
    }
    "Probability" | "Expectation" | "NProbability" | "NExpectation"
      if args.len() >= 2 =>
    {
      if let Some(held) =
        crate::functions::math_ast::probability_family_arguments(name, args)
      {
        return Some(Ok(held));
      }
      // Nothing is distributed as an invalid distribution.
      if let Expr::FunctionCall { name: h, args: d } = &args[1]
        && h == "Distributed"
        && d.len() == 2
        && crate::functions::math_ast::distribution_parameters::has_bad_parameters(&d[1])
      {
        return Some(Ok(unevaluated(name, args)));
      }
      // The options (`Assumptions -> …`, `Method -> …`) are currently
      // ignored: only the event and the distribution are passed on.
      let result = match name {
        "Probability" => {
          crate::functions::math_ast::probability_ast(&args[..2])
        }
        "Expectation" => {
          crate::functions::math_ast::expectation_ast(&args[..2])
        }
        "NProbability" => {
          crate::functions::math_ast::n_probability_ast(&args[..2])
        }
        _ => crate::functions::math_ast::n_expectation_ast(&args[..2]),
      };
      // Left unevaluated, the call keeps its options.
      return Some(result.map(|r| match &r {
        Expr::FunctionCall { name: h, .. } if h == name && args.len() > 2 => {
          unevaluated(name, args)
        }
        _ => r,
      }));
    }
    "SeedRandom" if args.len() <= 2 => {
      // `Method -> m` selects the generator, whose stream the seed picks.
      // Options may come as rules or lists of rules; any but `Method` is
      // unknown (`optx`).
      fn rules(e: &Expr, out: &mut Vec<Expr>) -> bool {
        match e {
          Expr::Rule { .. } | Expr::RuleDelayed { .. } => {
            out.push(e.clone());
            true
          }
          Expr::List(items) => items.iter().all(|i| rules(i, out)),
          _ => false,
        }
      }
      let mut options = Vec::new();
      let positional: &[Expr] = match args {
        [seed, rest @ ..]
          if !(matches!(seed, Expr::List(items) if !items.is_empty())
            || matches!(
              seed,
              Expr::Rule { .. } | Expr::RuleDelayed { .. }
            ))
            || !rules(seed, &mut Vec::new()) =>
        {
          if rest.iter().all(|r| rules(r, &mut options)) {
            std::slice::from_ref(seed)
          } else {
            return None;
          }
        }
        _ => {
          if args.iter().all(|r| rules(r, &mut options)) {
            &[]
          } else {
            return None;
          }
        }
      };
      if let [seed] = positional
        && args.len() > 1
        && !matches!(
          seed,
          Expr::Integer(_) | Expr::BigInteger(_) | Expr::String(_)
        )
      {
        return Some(Ok(crate::functions::math_ast::seed_random_invalid(args)));
      }
      let mut method = None;
      for option in &options {
        let (Expr::Rule {
          pattern,
          replacement,
        }
        | Expr::RuleDelayed {
          pattern,
          replacement,
        }) = option
        else {
          continue;
        };
        if matches!(pattern.as_ref(), Expr::Identifier(n) if n == "Method") {
          method = Some(replacement.as_ref());
        } else {
          crate::emit_message(&crate::syntax::format_message_pieces(&[
            crate::syntax::MessagePiece::Text(
              "SeedRandom::optx: Unknown option ".to_string(),
            ),
            crate::syntax::MessagePiece::Expr(pattern),
            crate::syntax::MessagePiece::Text(" in ".to_string()),
            crate::syntax::MessagePiece::Expr(&unevaluated("SeedRandom", args)),
            crate::syntax::MessagePiece::Text(".".to_string()),
          ]));
          return Some(Ok(unevaluated("SeedRandom", args)));
        }
      }
      // `SeedRandom[Method -> m]` reseeds from the time, like `SeedRandom[]`.
      let method = if positional.is_empty() { None } else { method };
      return Some(crate::functions::math_ast::seed_random_with_method(
        positional, method,
      ));
    }
    "Clip" if !args.is_empty() && args.len() <= 3 => {
      return Some(crate::functions::math_ast::clip_ast(args));
    }
    "Sin" if args.len() == 1 => {
      return Some(crate::functions::math_ast::sin_ast(args));
    }
    "Cos" if args.len() == 1 => {
      return Some(crate::functions::math_ast::cos_ast(args));
    }
    "Tan" if args.len() == 1 => {
      return Some(crate::functions::math_ast::tan_ast(args));
    }
    "Sec" if args.len() == 1 => {
      return Some(crate::functions::math_ast::sec_ast(args));
    }
    "Csc" if args.len() == 1 => {
      return Some(crate::functions::math_ast::csc_ast(args));
    }
    "Cot" if args.len() == 1 => {
      return Some(crate::functions::math_ast::cot_ast(args));
    }
    "SinDegrees" if args.len() == 1 => {
      return Some(crate::functions::math_ast::sin_degrees_ast(args));
    }
    "CosDegrees" if args.len() == 1 => {
      return Some(crate::functions::math_ast::cos_degrees_ast(args));
    }
    "TanDegrees" if args.len() == 1 => {
      return Some(crate::functions::math_ast::tan_degrees_ast(args));
    }
    "CotDegrees" if args.len() == 1 => {
      return Some(crate::functions::math_ast::cot_degrees_ast(args));
    }
    "SecDegrees" if args.len() == 1 => {
      return Some(crate::functions::math_ast::sec_degrees_ast(args));
    }
    "CscDegrees" if args.len() == 1 => {
      return Some(crate::functions::math_ast::csc_degrees_ast(args));
    }
    "ArcSinDegrees" if args.len() == 1 => {
      return Some(crate::functions::math_ast::arcsin_degrees_ast(args));
    }
    "ArcCosDegrees" if args.len() == 1 => {
      return Some(crate::functions::math_ast::arccos_degrees_ast(args));
    }
    "ArcTanDegrees" if args.len() == 1 => {
      return Some(crate::functions::math_ast::arctan_degrees_ast(args));
    }
    "ArcCotDegrees" if args.len() == 1 => {
      return Some(crate::functions::math_ast::arccot_degrees_ast(args));
    }
    "ArcSecDegrees" if args.len() == 1 => {
      return Some(crate::functions::math_ast::arcsec_degrees_ast(args));
    }
    "ArcCscDegrees" if args.len() == 1 => {
      return Some(crate::functions::math_ast::arccsc_degrees_ast(args));
    }
    "Sinc" if args.len() == 1 => {
      // Sinc is even: Sinc[-x] = Sinc[x]. Fold the negation before the Sin[x]/x
      // rewrite below (Sin[-x] = -Sin[x] would otherwise expand it incorrectly).
      if let Some(pos) =
        crate::functions::math_ast::strip_negation_to_upper_half(&args[0])
      {
        return Some(crate::evaluator::evaluate_function_call_ast(
          "Sinc",
          &[pos],
        ));
      }
      // Sinc[0] = 1. An inexact zero gives the machine real 1., not the exact
      // integer 1.
      match &args[0] {
        Expr::Integer(0) => return Some(Ok(Expr::Integer(1))),
        Expr::Real(f) if *f == 0.0 => {
          return Some(Ok(Expr::Real(1.0)));
        }
        Expr::Real(f) if f.is_finite() => {
          return Some(Ok(Expr::Real(
            crate::functions::math_ast::sinc_machine(*f),
          )));
        }
        _ => {}
      }
      // Limits at infinity: Sin is bounded while the denominator diverges, so
      // Sinc[±Infinity] = 0. An undirected ComplexInfinity is Indeterminate.
      match &args[0] {
        Expr::Identifier(s) if s == "Infinity" => {
          return Some(Ok(Expr::Integer(0)));
        }
        Expr::Identifier(s) if s == "ComplexInfinity" => {
          return Some(Ok(id_expr("Indeterminate")));
        }
        Expr::UnaryOp {
          op: UnaryOperator::Minus,
          operand,
        } if matches!(operand.as_ref(), Expr::Identifier(s) if s == "Infinity") =>
        {
          return Some(Ok(Expr::Integer(0)));
        }
        Expr::FunctionCall { name, args: dargs }
          if name == "DirectedInfinity" && dargs.len() == 1 =>
        {
          if matches!(&dargs[0], Expr::Integer(1 | -1)) {
            return Some(Ok(Expr::Integer(0)));
          }
        }
        _ => {}
      }
      // Expand to Sin[x]/x only when Sin[x] evaluated to a variable-free closed
      // form — a genuine value (number/radical) as for Sinc[Pi/2] or Sinc[2 Pi].
      // When Sin merely rewrites to another symbolic form (Sin[Pi + x] = -Sin[x],
      // still containing a Sin; Sin[3 Pi/8] = Cos[Pi/8], a cosine without a
      // radical form; or Sin[Pi/2 + x] = Cos[x], still containing the free
      // variable x), wolframscript keeps Sinc[x] symbolic, so leave it
      // unevaluated. `not_a_value` flags a residual Sin or Cos head or any
      // free symbol.
      fn not_a_value(e: &Expr) -> bool {
        match e {
          Expr::Identifier(_) => true,
          Expr::FunctionCall { name, args } => {
            name == "Sin" || name == "Cos" || args.iter().any(not_a_value)
          }
          Expr::BinaryOp { left, right, .. } => {
            not_a_value(left) || not_a_value(right)
          }
          Expr::UnaryOp { operand, .. } => not_a_value(operand),
          _ => false,
        }
      }
      let sin_result = crate::functions::math_ast::sin_ast(args);
      // A machine complex value is a value too (Sinc[1. + 2. I]); an exact
      // one stays Sinc[I], as in wolframscript.
      let inexact_complex = |v: &Expr| {
        crate::syntax::contains_inexact(&args[0])
          && crate::functions::math_ast::numeric_utils::try_extract_complex_f64(
            v,
          )
          .is_some()
      };
      match sin_result {
        Ok(ref sin_val) => {
          if !not_a_value(sin_val) || inexact_complex(sin_val) {
            let div_expr = div2(sin_val.clone(), args[0].clone());
            return Some(crate::evaluator::evaluate_expr_to_expr(&div_expr));
          }
        }
        Err(e) => return Some(Err(e)),
      }
    }
    "FinancialDerivative" => {
      if let Some(result) =
        crate::functions::financial_ast::financial_derivative_ast(args)
      {
        return Some(result);
      }
    }
    "Haversine" if args.len() == 1 => {
      // Haversine is even: Haversine[-x] = Haversine[x].
      if let Some(pos) = crate::functions::math_ast::strip_negation(&args[0]) {
        return Some(crate::evaluator::evaluate_function_call_ast(
          "Haversine",
          &[pos],
        ));
      }
      // For numeric args (containing a Real literal), compute Sin[x/2]^2 —
      // numerically more stable than (1 - Cos[x])/2 and produces the same
      // f64 value as wolframscript.
      use crate::syntax::contains_inexact as contains_real;
      if contains_real(&args[0]) {
        let half = div2(args[0].clone(), Expr::Integer(2));
        let sin_expr = call1("Sin", half);
        let expr = pow2(sin_expr, Expr::Integer(2));
        return Some(crate::evaluator::evaluate_expr_to_expr(&expr));
      }
      // Exact args: wolframscript rewrites Haversine[x] to (1 - Cos[x])/2
      // only for rational multiples of Pi whose Cos evaluates in closed form
      // (Pi/3 -> 1/4, Pi/6 -> (1 - Sqrt[3]/2)/2, but Haversine[Pi/8],
      // Haversine[I Pi/3] and Haversine[ArcCos[1/3]] stay unevaluated).
      let pi_ratio = crate::evaluator::evaluate_expr_to_expr(&div2(
        args[0].clone(),
        const_expr("Pi"),
      ));
      let is_pi_multiple = match &pi_ratio {
        Ok(Expr::Integer(_)) => true,
        Ok(Expr::FunctionCall { name, .. }) => name == "Rational",
        _ => false,
      };
      if is_pi_multiple {
        let cos_x = call1("Cos", args[0].clone());
        if let Ok(cos_val) = crate::evaluator::evaluate_expr_to_expr(&cos_x)
          && !crate::functions::math_ast::expr_contains_head(&cos_val, "Cos")
          && !crate::functions::math_ast::expr_contains_head(&cos_val, "Sin")
        {
          let half = div2(minus2(Expr::Integer(1), cos_val), Expr::Integer(2));
          return Some(crate::evaluator::evaluate_expr_to_expr(&half));
        }
      }
    }
    "InverseHaversine" if args.len() == 1 => {
      // Complex-numeric fast path: 2 * ArcSin[Sqrt[z]] computed with f64.
      // Only triggered when the argument contains a float component and has
      // a non-zero imaginary part; purely real or exact cases fall through
      // to the symbolic rewrite below.
      fn contains_float_expr(e: &Expr) -> bool {
        match e {
          Expr::Real(_) | Expr::BigFloat(_, _) => true,
          Expr::BinaryOp { left, right, .. } => {
            contains_float_expr(left) || contains_float_expr(right)
          }
          Expr::UnaryOp { operand, .. } => contains_float_expr(operand),
          Expr::FunctionCall { args, .. } => {
            args.iter().any(contains_float_expr)
          }
          _ => false,
        }
      }
      if contains_float_expr(&args[0])
        && let Some((a, b)) =
          crate::functions::math_ast::try_extract_complex_float(&args[0])
        && (b != 0.0 || a < 0.0)
      {
        // Compute 2·arcsin(sqrt(z)) via Hull–Fairgrieve–Tang decomposition at
        // ~130 bits of precision, then round to f64. Working in extended
        // precision produces a correctly-rounded result that matches
        // wolframscript bit-for-bit, avoiding the ULP drift that the pure-f64
        // path accumulates across hypot → sqrt → asin.
        use astro_float::{BigFloat, Consts, RoundingMode};
        let bits = 192usize;
        let rm = RoundingMode::ToEven;
        let mut cc = match crate::functions::math_ast::numerical::astro_consts()
        {
          Ok(c) => c,
          Err(e) => {
            return Some(Err(InterpreterError::EvaluationError(format!(
              "BigFloat init error: {e}"
            ))));
          }
        };
        let big = |v: f64| {
          crate::functions::math_ast::numerical::bigfloat_from_f64(v, bits)
        };
        let two = big(2.0);
        let one = big(1.0);
        // Complex sqrt of (a + b i): c = sqrt((|z|+a)/2), d = ±sqrt((|z|-a)/2).
        let a_bf = big(a);
        let b_bf = big(b);
        let r = a_bf
          .mul(&a_bf, bits, rm)
          .add(&b_bf.mul(&b_bf, bits, rm), bits, rm)
          .sqrt(bits, rm);
        let c_bf = r.add(&a_bf, bits, rm).div(&two, bits, rm).sqrt(bits, rm);
        let d_abs = r.sub(&a_bf, bits, rm).div(&two, bits, rm).sqrt(bits, rm);
        let d_bf = if b >= 0.0 { d_abs } else { d_abs.neg() };
        // α = (|w+1| + |w−1|)/2, β = (|w+1| − |w−1|)/2
        let cp1 = c_bf.add(&one, bits, rm);
        let cm1 = c_bf.sub(&one, bits, rm);
        let d_sq = d_bf.mul(&d_bf, bits, rm);
        let rp1 = cp1.mul(&cp1, bits, rm).add(&d_sq, bits, rm).sqrt(bits, rm);
        let rm1 = cm1.mul(&cm1, bits, rm).add(&d_sq, bits, rm).sqrt(bits, rm);
        let alpha = rp1.add(&rm1, bits, rm).div(&two, bits, rm);
        let beta = rp1.sub(&rm1, bits, rm).div(&two, bits, rm);
        // arcsin(β): β ∈ [-1, 1].
        let asin_re_bf = beta.asin(bits, rm, &mut cc);
        // log(α + sqrt(α² − 1))
        let alpha_sq_m1 = alpha.mul(&alpha, bits, rm).sub(&one, bits, rm);
        let log_arg = alpha.add(&alpha_sq_m1.sqrt(bits, rm), bits, rm);
        let asin_im_bf = log_arg.ln_fast(bits, rm, &mut cc);
        let asin_im_bf = if b >= 0.0 {
          asin_im_bf
        } else {
          asin_im_bf.neg()
        };
        fn bf_to_f64(bf: &BigFloat, rm: RoundingMode, cc: &mut Consts) -> f64 {
          match bf.format(astro_float::Radix::Dec, rm, cc) {
            Ok(s) => {
              // Format: "-.123e3" style — f64 parser accepts scientific notation
              // but astro-float uses a leading dot (".123e3"); normalize to "0.123e3".
              let s2 = if let Some(rest) = s.strip_prefix('.') {
                format!("0.{rest}")
              } else if let Some(rest) = s.strip_prefix("-.") {
                format!("-0.{rest}")
              } else {
                s
              };
              s2.parse::<f64>().unwrap_or(0.0)
            }
            Err(_) => 0.0,
          }
        }
        let two_re = bf_to_f64(&asin_re_bf.mul(&two, bits, rm), rm, &mut cc);
        let two_im = bf_to_f64(&asin_im_bf.mul(&two, bits, rm), rm, &mut cc);
        return Some(crate::evaluator::evaluate_function_call_ast(
          "Complex",
          &[Expr::Real(two_re), Expr::Real(two_im)],
        ));
      }
      // Symbolic / real path: 2 * ArcSin[Sqrt[x]]. wolframscript only rewrites
      // to this form when the result is a clean closed form (e.g.
      // InverseHaversine[1/2] -> Pi/2, [1] -> Pi); otherwise it keeps the
      // InverseHaversine wrapper. So apply the rewrite but, if the result still
      // contains an unevaluated ArcSin (the rewrite did not simplify), return
      // the symbolic InverseHaversine instead. Real (inexact) arguments always
      // numericize the ArcSin, so they are unaffected.
      let sqrt_expr = make_sqrt(args[0].clone());
      let asin_expr = call1("ArcSin", sqrt_expr);
      let expr = times2(Expr::Integer(2), asin_expr);
      let result = match crate::evaluator::evaluate_expr_to_expr(&expr) {
        Ok(r) => r,
        Err(e) => return Some(Err(e)),
      };
      fn contains_arcsin(e: &Expr) -> bool {
        match e {
          Expr::FunctionCall { name, args } => {
            name == "ArcSin" || args.iter().any(contains_arcsin)
          }
          Expr::BinaryOp { left, right, .. } => {
            contains_arcsin(left) || contains_arcsin(right)
          }
          Expr::UnaryOp { operand, .. } => contains_arcsin(operand),
          Expr::List(items) => items.iter().any(contains_arcsin),
          _ => false,
        }
      }
      let inexact = contains_float_expr(&args[0]);
      if contains_arcsin(&result)
        || crate::functions::expr_form::infinity_children(&args[0]).is_some()
        // An exact argument outside the range of `Haversine` stays.
        || (!inexact
          && crate::functions::math_ast::try_eval_to_f64(&args[0])
            .is_some_and(|x| !(0.0..=1.0).contains(&x)))
      {
        return Some(Ok(unevaluated("InverseHaversine", args)));
      }
      return Some(Ok(result));
    }
    "Exp" if args.len() == 1 => {
      return Some(crate::functions::math_ast::exp_ast(args));
    }
    "Erf" if args.len() == 1 || args.len() == 2 => {
      return Some(crate::functions::math_ast::erf_ast(args));
    }
    "Erfc" if args.len() == 1 => {
      return Some(crate::functions::math_ast::erfc_ast(args));
    }
    "Erfi" if args.len() == 1 => {
      return Some(crate::functions::math_ast::erfi_ast(args));
    }
    "DawsonF" if args.len() == 1 => {
      return Some(crate::functions::math_ast::dawson_f_ast(args));
    }
    // InverseErf[x0, s] solves s == Erf[x0, x]: InverseErf[s + Erf[x0]].
    "InverseErf" if args.len() == 2 => {
      if matches!(&args[0], Expr::Integer(0)) {
        return Some(crate::functions::math_ast::inverse_erf_ast(&args[1..]));
      }
      // InverseErf[a, Erf[a, z]] stays as it is: z is only one of its
      // values when z is complex, so WL does not simplify it.
      let inexact = args.iter().any(|a| matches!(a, Expr::Real(_)));
      let numeric = args
        .iter()
        .all(|a| crate::functions::math_ast::try_eval_to_f64(a).is_some());
      if inexact && numeric {
        return Some(
          crate::evaluator::evaluate_expr_to_expr(&call(
            "Plus",
            vec![args[1].clone(), call1("Erf", args[0].clone())],
          ))
          .and_then(|target| {
            crate::functions::math_ast::inverse_erf_ast(&[target])
          }),
        );
      }
      return Some(Ok(unevaluated("InverseErf", args)));
    }
    "InverseErf" if args.len() == 1 => {
      return Some(crate::functions::math_ast::inverse_erf_ast(args));
    }
    "InverseErfc" if args.len() == 1 => {
      return Some(crate::functions::math_ast::inverse_erfc_ast(args));
    }
    "Log" if !args.is_empty() && args.len() <= 2 => {
      return Some(crate::functions::math_ast::log_ast(args));
    }
    "Log10" if args.len() == 1 => {
      return Some(crate::functions::math_ast::log10_ast(args));
    }
    "Log2" if args.len() == 1 => {
      return Some(crate::functions::math_ast::log2_ast(args));
    }
    "RealExponent" if !args.is_empty() && args.len() <= 2 => {
      return Some(crate::functions::math_ast::real_exponent_ast(args));
    }
    "ArcSin" if args.len() == 1 => {
      return Some(crate::functions::math_ast::arcsin_ast(args));
    }
    "ArcCos" if args.len() == 1 => {
      return Some(crate::functions::math_ast::arccos_ast(args));
    }
    "ArcTan" if args.len() == 1 => {
      return Some(crate::functions::math_ast::arctan_ast(args));
    }
    "ArcTan" if args.len() == 2 => {
      return Some(crate::functions::math_ast::arctan2_ast(args));
    }
    "Sinh" if args.len() == 1 => {
      return Some(crate::functions::math_ast::sinh_ast(args));
    }
    "Cosh" if args.len() == 1 => {
      return Some(crate::functions::math_ast::cosh_ast(args));
    }
    "Tanh" if args.len() == 1 => {
      return Some(crate::functions::math_ast::tanh_ast(args));
    }
    "Coth" if args.len() == 1 => {
      return Some(crate::functions::math_ast::coth_ast(args));
    }
    "Sech" if args.len() == 1 => {
      return Some(crate::functions::math_ast::sech_ast(args));
    }
    "Csch" if args.len() == 1 => {
      return Some(crate::functions::math_ast::csch_ast(args));
    }
    "ArcSinh" if args.len() == 1 => {
      return Some(crate::functions::math_ast::arcsinh_ast(args));
    }
    "ArcCosh" if args.len() == 1 => {
      return Some(crate::functions::math_ast::arccosh_ast(args));
    }
    "ArcTanh" if args.len() == 1 => {
      return Some(crate::functions::math_ast::arctanh_ast(args));
    }
    "ArcCoth" if args.len() == 1 => {
      return Some(crate::functions::math_ast::arccoth_ast(args));
    }
    "ArcSech" if args.len() == 1 => {
      return Some(crate::functions::math_ast::arcsech_ast(args));
    }
    "ArcCot" if args.len() == 1 => {
      return Some(crate::functions::math_ast::arccot_ast(args));
    }
    "ArcCsc" if args.len() == 1 => {
      return Some(crate::functions::math_ast::arccsc_ast(args));
    }
    "ArcSec" if args.len() == 1 => {
      return Some(crate::functions::math_ast::arcsec_ast(args));
    }
    "ArcCsch" if args.len() == 1 => {
      return Some(crate::functions::math_ast::arccsch_ast(args));
    }
    "Gudermannian" if args.len() == 1 => {
      return Some(crate::functions::math_ast::gudermannian_ast(args));
    }
    "InverseGudermannian" if args.len() == 1 => {
      return Some(crate::functions::math_ast::inverse_gudermannian_ast(args));
    }
    "LogisticSigmoid" if args.len() == 1 => {
      return Some(crate::functions::math_ast::logistic_sigmoid_ast(args));
    }
    "LambertW" => {
      // LambertW is an alias for ProductLog — rewrite and evaluate
      return Some(crate::functions::math_ast::product_log_ast(args));
    }
    "ProductLog" if args.len() == 1 || args.len() == 2 => {
      return Some(crate::functions::math_ast::product_log_ast(args));
    }
    "Prime" if args.len() == 1 => {
      return Some(crate::functions::math_ast::prime_ast(args));
    }
    "Fibonacci" if args.len() == 1 || args.len() == 2 => {
      return Some(crate::functions::math_ast::fibonacci_ast(args));
    }
    "LinearRecurrence" if args.len() == 3 => {
      return Some(crate::functions::math_ast::linear_recurrence_ast(args));
    }
    "IntegerDigits" if !args.is_empty() && args.len() <= 3 => {
      return Some(crate::functions::math_ast::integer_digits_ast(args));
    }
    "NumberExpand" if !args.is_empty() && args.len() <= 3 => {
      return Some(crate::functions::math_ast::number_expand_ast(args));
    }
    "NumberDecompose" if args.len() == 2 => {
      return Some(crate::functions::math_ast::number_decompose_ast(args));
    }
    "NumberCompose" if args.len() == 2 => {
      return Some(crate::functions::math_ast::number_compose_ast(args));
    }
    "NumberDigit" if args.len() == 2 || args.len() == 3 => {
      return Some(crate::functions::math_ast::number_digit_ast(args));
    }
    "RealDigits" if !args.is_empty() && args.len() <= 4 => {
      return Some(crate::functions::math_ast::real_digits_ast(args));
    }
    "FromDigits" if !args.is_empty() && args.len() <= 2 => {
      return Some(crate::functions::math_ast::from_digits_ast(args));
    }
    "IntegerName" if args.len() == 1 || args.len() == 2 => {
      // Second argument (e.g., "Words") is the format hint; ignored for now.
      return Some(crate::functions::math_ast::integer_name_ast(args));
    }
    "RomanNumeral" if args.len() == 1 => {
      return Some(crate::functions::math_ast::roman_numeral_ast(args));
    }
    "FromRomanNumeral" if args.len() == 1 => {
      return Some(crate::functions::math_ast::from_roman_numeral_ast(args));
    }
    "FactorInteger" if args.len() == 1 || args.len() == 2 => {
      return Some(crate::functions::math_ast::factor_integer_ast(args));
    }
    // PrimeOmega / PrimeNu [n, GaussianIntegers -> True]: count the
    // Gaussian prime factors (with / without multiplicity), ignoring units.
    "PrimeOmega" | "PrimeNu"
      if args.len() == 2
        && let Expr::Rule {
          pattern,
          replacement,
        } = &args[1]
        && matches!(pattern.as_ref(), Expr::Identifier(n) if n == "GaussianIntegers")
        && let Expr::Identifier(flag) = replacement.as_ref()
        && (flag == "True" || flag == "False") =>
    {
      if matches!(&args[0], Expr::Integer(0) | Expr::Identifier(_))
        || !matches!(args[0], Expr::List(_))
          && !crate::functions::predicate_ast::is_numeric_q(&args[0])
      {
        return Some(Ok(unevaluated(name, args)));
      }
      if flag == "False" {
        return dispatch_math_functions(name, &args[..1]);
      }
      let factors = match crate::functions::math_ast::factor_integer_ast(args) {
        Ok(f) => f,
        Err(e) => return Some(Err(e)),
      };
      let Expr::List(pairs) = &factors else {
        return Some(Ok(unevaluated(name, args)));
      };
      let mut count: i128 = 0;
      for pair in pairs {
        let Expr::List(p) = pair else {
          return Some(Ok(unevaluated(name, args)));
        };
        let (Some(base), Some(Expr::Integer(e))) = (p.first(), p.get(1)) else {
          return Some(Ok(unevaluated(name, args)));
        };
        if matches!(expr_to_string(base).as_str(), "1" | "-1" | "I" | "-I") {
          continue;
        }
        count += if name == "PrimeOmega" { *e } else { 1 };
      }
      return Some(Ok(Expr::Integer(count)));
    }
    "PrimeOmega" if args.len() == 1 => {
      return Some(crate::functions::math_ast::prime_omega_ast(args));
    }
    "PrimeNu" if args.len() == 1 => {
      return Some(crate::functions::math_ast::prime_nu_ast(args));
    }
    "MantissaExponent" if args.len() == 1 || args.len() == 2 => {
      use crate::functions::math_ast::try_eval_to_f64;
      // Numerically evaluate base. If 2-arg form has a non-numeric base
      // (incl. symbolic constants like Pi/E), keep the call unevaluated.
      let base_num: f64 = if args.len() == 2 {
        match try_eval_to_f64(&args[1]) {
          Some(b) if b > 0.0 && b != 1.0 => b,
          _ => {
            return Some(Ok(unevaluated("MantissaExponent", args)));
          }
        }
      } else {
        10.0
      };
      // An arbitrary-precision number keeps its precision in the mantissa,
      // and may lie far outside the machine range: its exponent comes from
      // its decimal digits.
      if matches!(&args[0], Expr::BigFloat(..))
        && (args.len() == 1
          || !matches!(&args[1], Expr::Real(_) | Expr::BigFloat(..)))
        && let Some((m, k)) = crate::functions::math_ast::scaled_parts(&args[0])
        && m != 0.0
      {
        let log_b = (m.abs().log10() + k as f64) / base_num.log10();
        let e = log_b.floor() as i128 + 1;
        let base_expr = args.get(1).cloned().unwrap_or(Expr::Integer(10));
        let mantissa = crate::evaluator::evaluate_expr_to_expr(&times(vec![
          args[0].clone(),
          pow(base_expr, Expr::Integer(-e)),
        ]));
        return Some(
          mantissa.map(|m| Expr::List(vec![m, Expr::Integer(e)].into())),
        );
      }
      // Numerically evaluate the value to compute the exponent.
      let val_num: f64 = match try_eval_to_f64(&args[0]) {
        Some(v) => v,
        None => {
          return Some(Ok(unevaluated("MantissaExponent", args)));
        }
      };
      if val_num == 0.0 {
        return Some(Ok(Expr::List(
          vec![Expr::Integer(0), Expr::Integer(0)].into(),
        )));
      }
      // A value outside the machine range has no machine logarithm.
      if !val_num.is_finite() {
        return Some(Ok(unevaluated("MantissaExponent", args)));
      }
      let e = (val_num.abs().ln() / base_num.ln()).floor() as i128 + 1;
      // Whether the result should be a numeric Real or stay symbolic:
      // any inexact (Real/BigFloat) component forces a Real result.
      fn is_inexact(expr: &Expr) -> bool {
        match expr {
          Expr::Real(_) | Expr::BigFloat(_, _) => true,
          Expr::FunctionCall { args, .. } => args.iter().any(is_inexact),
          Expr::List(items) => items.iter().any(is_inexact),
          _ => false,
        }
      }
      if is_inexact(&args[0]) || (args.len() == 2 && is_inexact(&args[1])) {
        // Scale by the EXACT positive power base^|e| (dividing for e >= 0,
        // multiplying for e < 0) rather than always dividing by base^e: for
        // e < 0, base^e is an inexact fraction that introduces a spurious last
        // digit (e.g. MantissaExponent[0.0012] -> 0.12, not 0.11999...).
        let m = if e >= 0 {
          val_num / base_num.powi(e as i32)
        } else {
          val_num * base_num.powi(-e as i32)
        };
        return Some(Ok(Expr::List(
          vec![Expr::Real(m), Expr::Integer(e)].into(),
        )));
      }
      // Special-case integer base 10 with integer value: keep mantissa
      // exact as a rational (existing behavior).
      if (args.len() == 1 || matches!(&args[1], Expr::Integer(_)))
        && let Expr::Integer(n) = &args[0]
      {
        let base_int: i128 = if args.len() == 2 {
          if let Expr::Integer(b) = &args[1] {
            *b
          } else {
            10
          }
        } else {
          10
        };
        if base_int >= 2 {
          let denom = (base_int as f64).powi(e as i32) as i128;
          if denom > 0 {
            let mantissa = make_rational(*n, denom);
            return Some(Ok(Expr::List(
              vec![mantissa, Expr::Integer(e)].into(),
            )));
          }
        }
      }
      // Symbolic mantissa = value * base^(-e). Let Woxi simplify.
      let base_expr = if args.len() == 2 {
        args[1].clone()
      } else {
        Expr::Integer(10)
      };
      let mantissa =
        times(vec![args[0].clone(), pow(base_expr, Expr::Integer(-e))]);
      let mantissa_eval =
        crate::evaluator::evaluate_expr_to_expr(&mantissa).unwrap_or(mantissa);
      return Some(Ok(Expr::List(
        vec![mantissa_eval, Expr::Integer(e)].into(),
      )));
    }
    "IntegerPartitions" if !args.is_empty() && args.len() <= 4 => {
      return Some(crate::functions::math_ast::integer_partitions_ast(args));
    }
    "Divisors" if args.len() == 1 || args.len() == 2 => {
      return Some(crate::functions::math_ast::divisors_ast(args));
    }
    "DivisorSigma" if args.len() == 2 || args.len() == 3 => {
      return Some(crate::functions::math_ast::divisor_sigma_ast(args));
    }
    "MoebiusMu" if args.len() == 1 => {
      return Some(crate::functions::math_ast::moebius_mu_ast(args));
    }
    "MangoldtLambda" if args.len() == 1 => {
      // MangoldtLambda[n] = Log[p] if n = p^k for prime p, else 0
      if let Expr::Integer(n) = &args[0] {
        if *n <= 1 {
          return Some(Ok(Expr::Integer(0)));
        }
        let factors = crate::functions::math_ast::factor_integer_ast(args);
        if let Ok(Expr::List(ref pairs)) = factors {
          // Filter out {-1, 1} factor
          let real_factors: Vec<&Expr> = pairs
            .iter()
            .filter(|p| {
              if let Expr::List(pv) = p
                && let Expr::Integer(base) = &pv[0]
              {
                return *base != -1;
              }
              true
            })
            .collect();
          if real_factors.len() == 1 {
            // Only one prime factor -> n = p^k
            if let Expr::List(pv) = real_factors[0]
              && let Expr::Integer(p) = &pv[0]
            {
              return Some(Ok(call1("Log", Expr::Integer(*p))));
            }
          }
          return Some(Ok(Expr::Integer(0)));
        }
      }
    }
    "LiouvilleLambda" if args.len() == 1 => {
      // LiouvilleLambda is Listable: thread over a list of arguments.
      if let Expr::List(items) = &args[0] {
        let results: Result<Vec<Expr>, _> = items
          .iter()
          .map(|x| {
            dispatch_math_functions("LiouvilleLambda", std::slice::from_ref(x))
              .unwrap_or_else(|| Ok(call1("LiouvilleLambda", x.clone())))
          })
          .collect();
        return Some(results.map(|v| Expr::List(v.into())));
      }
      // A Gaussian integer: (-1)^(number of Gaussian prime factors, with
      // multiplicity).
      if let Some((re, im)) =
        crate::functions::math_ast::expr_to_gaussian_int(&args[0])
        && im != 0
      {
        return Some(Ok(
          match crate::functions::math_ast::gaussian_prime_factor_count((
            re, im,
          )) {
            Some(k) => Expr::Integer(if k % 2 == 0 { 1 } else { -1 }),
            None => call1("LiouvilleLambda", args[0].clone()),
          },
        ));
      }
      // LiouvilleLambda[n] = (-1)^Omega(n) where Omega counts prime factors with multiplicity
      if let Expr::Integer(n) = &args[0] {
        if *n == 0 {
          return Some(Ok(Expr::Integer(0)));
        }
        let omega = crate::functions::math_ast::prime_omega_ast(args);
        if let Ok(Expr::Integer(total)) = omega {
          return Some(Ok(Expr::Integer(if total % 2 == 0 { 1 } else { -1 })));
        }
      }
    }
    // LiouvilleLambda[n, GaussianIntegers -> True]: (-1)^k for the number k
    // of Gaussian prime factors of n counted with multiplicity (units
    // excluded).
    "LiouvilleLambda"
      if args.len() == 2
        && matches!(&args[1], Expr::Rule { pattern, replacement }
          if matches!(pattern.as_ref(), Expr::Identifier(o) if o == "GaussianIntegers")
            && matches!(replacement.as_ref(), Expr::Identifier(v) if v == "True" || v == "False")) =>
    {
      let gaussian = matches!(&args[1], Expr::Rule { replacement, .. }
        if matches!(replacement.as_ref(), Expr::Identifier(v) if v == "True"));
      if !gaussian {
        return Some(crate::evaluator::evaluate_function_call_ast(
          "LiouvilleLambda",
          &args[..1],
        ));
      }
      if matches!(&args[0], Expr::Integer(0)) {
        return Some(Ok(Expr::Integer(0)));
      }
      let factors = match crate::evaluator::evaluate_function_call_ast(
        "FactorInteger",
        args,
      ) {
        Ok(f) => f,
        Err(e) => return Some(Err(e)),
      };
      let Expr::List(pairs) = &factors else {
        return Some(Ok(unevaluated(name, args)));
      };
      let mut total: i128 = 0;
      for pair in pairs {
        let Expr::List(pe) = pair else {
          return Some(Ok(unevaluated(name, args)));
        };
        let (Some(factor), Some(Expr::Integer(k))) = (pe.first(), pe.get(1))
        else {
          return Some(Ok(unevaluated(name, args)));
        };
        let unit = crate::evaluator::evaluate_function_call_ast(
          "Abs",
          std::slice::from_ref(factor),
        );
        if !matches!(unit, Ok(Expr::Integer(1))) {
          total += k;
        }
      }
      return Some(Ok(Expr::Integer(if total % 2 == 0 { 1 } else { -1 })));
    }
    "EulerPhi" if args.len() == 1 => {
      return Some(crate::functions::math_ast::euler_phi_ast(args));
    }
    "CarmichaelLambda" if args.len() == 1 => {
      return Some(crate::functions::math_ast::carmichael_lambda_ast(args));
    }
    "JacobiSymbol" if args.len() == 2 => {
      return Some(crate::functions::math_ast::jacobi_symbol_ast(args));
    }
    // MultiplicativeOrder[k, n, {r1, ..., rs}] — generalized order: the
    // smallest m >= 1 for which k^m is congruent to one of the rᵢ modulo n.
    // Stays unevaluated when no power of k reaches any residue.
    "MultiplicativeOrder" if args.len() == 3 => {
      // A single residue stands for the list of it.
      let residues = match &args[2] {
        Expr::List(residues) => &residues[..],
        single => std::slice::from_ref(single),
      };
      if let (Expr::Integer(k), Expr::Integer(n)) = (&args[0], &args[1])
        && *n > 0
      {
        // Normalize the target residues into [0, n).
        let mut targets: Vec<i128> = Vec::with_capacity(residues.len());
        let mut ok = true;
        for r in residues {
          if let Expr::Integer(ri) = r {
            targets.push(((*ri % *n) + *n) % *n);
          } else {
            ok = false;
            break;
          }
        }
        if ok && !targets.is_empty() && gcd_i128(*k, *n) != 1 {
          return Some(Ok(unevaluated("MultiplicativeOrder", args)));
        }
        if ok && !targets.is_empty() {
          let k_mod = ((*k % *n) + *n) % *n;
          let mut power = k_mod;
          let mut seen: Vec<i128> = Vec::new();
          let mut m = 1i128;
          loop {
            if targets.contains(&power) {
              return Some(Ok(Expr::Integer(m)));
            }
            if seen.contains(&power) {
              // Cycled without reaching a residue: no solution.
              break;
            }
            seen.push(power);
            power = (power * k_mod) % *n;
            m += 1;
          }
          // Leave unevaluated when unsolvable.
          return Some(Ok(unevaluated("MultiplicativeOrder", args)));
        }
      }
    }
    "MultiplicativeOrder" if args.len() == 2 => {
      if let (Expr::Integer(a), Expr::Integer(n)) = (&args[0], &args[1])
        && *n > 0
      {
        // Modulo 1 every integer is congruent (the ring is trivial), so the
        // order is 1 for any a. wolframscript: MultiplicativeOrder[a, 1] = 1.
        if *n == 1 {
          return Some(Ok(Expr::Integer(1)));
        }
        let a_mod = ((*a % *n) + *n) % *n;
        if a_mod != 0 && gcd_i128(a_mod, *n) == 1 {
          let mut power = a_mod;
          for k in 1..=*n {
            if power == 1 {
              return Some(Ok(Expr::Integer(k)));
            }
            power = (power * a_mod) % *n;
          }
        }
      }
    }
    // PrimitiveRoot[n, k] — smallest primitive root modulo n that is >= k.
    // Uses the full list of primitive roots (PrimitiveRootList[n]); returns
    // unevaluated when no primitive root reaches k (matching wolframscript).
    "PrimitiveRoot" if args.len() == 2 => {
      if let (Some(n), Some(k)) = (
        expr_to_bigint_exact(&args[0]),
        expr_to_bigint_exact(&args[1]),
      ) && n > num_bigint::BigInt::from(1)
      {
        let start = k.max(num_bigint::BigInt::from(1));
        return Some(Ok(
          match primitive_root_data(&n)
            .and_then(|data| smallest_primitive_root(&n, &data, start))
          {
            Some(g) => crate::functions::math_ast::bigint_to_expr(g),
            // No primitive root, or none from k on.
            None => unevaluated("PrimitiveRoot", args),
          },
        ));
      }
    }
    // PrimitiveRoot[n] — smallest primitive root modulo n
    "PrimitiveRoot" if args.len() == 1 => {
      // A number that is no integer is no modulus either.
      // (A symbolic constant, as `Pi`, stays silently.)
      if matches!(&args[0], Expr::Real(_) | Expr::BigFloat(..))
        || matches!(&args[0], Expr::FunctionCall { name, .. }
          if name == "Rational" || name == "Complex")
        || crate::functions::predicate_ast::is_complex_number(&args[0])
      {
        crate::emit_message(&crate::syntax::format_message_with_expr(
          "PrimitiveRoot::intg: Integer greater than 1 expected at position 1 in ",
          &unevaluated("PrimitiveRoot", args),
          ".",
        ));
        return Some(Ok(unevaluated("PrimitiveRoot", args)));
      }
      if let Expr::Integer(n) = &args[0] {
        if *n <= 1 {
          crate::emit_message(&format!(
            "PrimitiveRoot::intg: Integer greater than 1 expected at position 1 in PrimitiveRoot[{n}]."
          ));
          return Some(Ok(unevaluated("PrimitiveRoot", args)));
        }
        let n = num_bigint::BigInt::from(*n);
        let one = num_bigint::BigInt::from(1);
        let two = num_bigint::BigInt::from(2);
        // For n = 2 p^k (p an odd prime), wolframscript derives the
        // primitive root from p^k rather than searching mod n directly: it
        // takes g = PrimitiveRoot[p^k] and, when g is even, uses g + p^k so
        // that the result is odd (primitive roots mod 2m must be odd).
        // e.g. PrimitiveRoot[10] = 7 (from 2 mod 5), not the smaller 3.
        let half = &n / &two;
        let root = if &half * &two == n && half > two && &half % &two == one {
          primitive_root_data(&half)
            .and_then(|data| smallest_primitive_root(&half, &data, two.clone()))
            .map(|g| {
              if &g % &two == num_bigint::BigInt::from(0) {
                g + &half
              } else {
                g
              }
            })
        } else {
          let start = if n == two { one.clone() } else { two.clone() };
          primitive_root_data(&n)
            .and_then(|data| smallest_primitive_root(&n, &data, start))
        };
        return Some(Ok(match root {
          Some(g) => crate::functions::math_ast::bigint_to_expr(g),
          // No primitive root exists (e.g., n=8, n=12).
          None => unevaluated("PrimitiveRoot", args),
        }));
      }
    }
    "CoprimeQ" => {
      return Some(crate::functions::math_ast::coprime_q_ast(args));
    }
    "Re" if args.len() == 1 => {
      return Some(crate::functions::math_ast::re_ast(args));
    }
    "Im" if args.len() == 1 => {
      return Some(crate::functions::math_ast::im_ast(args));
    }
    "ReIm" if args.len() == 1 => {
      let re = match crate::functions::math_ast::re_ast(args) {
        Ok(v) => v,
        Err(e) => return Some(Err(e)),
      };
      let im = match crate::functions::math_ast::im_ast(args) {
        Ok(v) => v,
        Err(e) => return Some(Err(e)),
      };
      return Some(Ok(Expr::List(vec![re, im].into())));
    }
    // AbsArg[z] is {Abs[z], Arg[z]}, each evaluated as a call so the
    // general rules (Indeterminate, infinities) apply to both.
    "AbsArg" if args.len() == 1 => {
      let part =
        |head: &str| crate::evaluator::evaluate_function_call_ast(head, args);
      return Some(
        part("Abs")
          .and_then(|abs| Ok(Expr::List(vec![abs, part("Arg")?].into()))),
      );
    }
    "Conjugate" if args.len() == 1 => {
      return Some(crate::functions::math_ast::conjugate_ast(args));
    }
    "Arg" if args.len() == 1 => {
      return Some(crate::functions::math_ast::arg_ast(args));
    }
    "Rationalize" if !args.is_empty() && args.len() <= 2 => {
      return Some(crate::functions::math_ast::rationalize_ast(args));
    }
    // NumeratorDenominator[e] = {Numerator[e], Denominator[e]}
    // NumeratorDenominator[e, Trig -> b] passes the option on to both.
    "NumeratorDenominator"
      if args.len() == 1
        || (args.len() == 2
          && matches!(&args[1], Expr::Rule { pattern, .. }
            if matches!(pattern.as_ref(), Expr::Identifier(n) if n == "Trig"))) =>
    {
      let num = crate::evaluator::evaluate_function_call_ast("Numerator", args);
      let den =
        crate::evaluator::evaluate_function_call_ast("Denominator", args);
      return match (num, den) {
        (Ok(n), Ok(d)) => Some(Ok(Expr::List(vec![n, d].into()))),
        (Err(e), _) | (_, Err(e)) => Some(Err(e)),
      };
    }
    // BitGet[n, k] — bit k of n, using two's complement for negative n
    "BitGet" if args.len() == 2 => {
      use num_traits::{One, Signed, Zero};
      let n: Option<BigInt> = match &args[0] {
        Expr::Integer(v) => Some(BigInt::from(*v)),
        Expr::BigInteger(v) => Some(v.clone()),
        _ => None,
      };
      let k: Option<u64> = match &args[1] {
        Expr::Integer(v) if *v >= 0 => Some(*v as u64),
        Expr::BigInteger(v) if !v.is_negative() => {
          use num_traits::ToPrimitive;
          v.to_u64()
        }
        _ => None,
      };
      if let (Some(n), Some(k)) = (n, k) {
        // Two's complement: bit k of negative n is the complement of
        // bit k of (-n - 1)
        let bit = if n.is_negative() {
          let m = -n - BigInt::one();
          i128::from((m >> k) & BigInt::one() != BigInt::one())
        } else {
          i128::from((n >> k) & BigInt::one() == BigInt::one())
        };
        let _ = BigInt::zero();
        return Some(Ok(Expr::Integer(bit)));
      }
      return Some(Ok(unevaluated("BitGet", args)));
    }
    "Numerator" if args.len() == 1 || args.len() == 2 => {
      return Some(crate::functions::math_ast::numerator_ast(args));
    }
    "Denominator" if args.len() == 1 || args.len() == 2 => {
      return Some(crate::functions::math_ast::denominator_ast(args));
    }
    "Binomial" if args.len() == 2 => {
      return Some(crate::functions::math_ast::binomial_ast(args));
    }
    "PascalBinomial" if args.len() == 2 => {
      return Some(crate::functions::math_ast::pascal_binomial_ast(args));
    }
    "CardinalBSplineBasis" if args.len() == 2 => {
      // CardinalBSplineBasis[d, x] is the centered cardinal B-spline of degree
      // d, supported on [-(d+1)/2, (d+1)/2]:
      //   (1/d!) * sum_{k=0}^{d+1} (-1)^k Binomial[d+1, k] (x + (d+1)/2 - k)_+^d
      // where (y)_+^d = y^d for y > 0 and 0 otherwise. Evaluates when d is a
      // non-negative integer and x is numeric; exact x gives an exact result.
      let unevaluated = || unevaluated("CardinalBSplineBasis", args);
      let d = match expr_to_i128(&args[0]) {
        Some(d) if d >= 0 => d,
        Some(_) => {
          // A negative (or otherwise invalid) integer: message + unevaluated.
          crate::emit_message(&crate::syntax::format_message_pieces(&[
crate::syntax::MessagePiece::Text("CardinalBSplineBasis::intnm: Non-negative machine-sized integer expected at position 1 in CardinalBSplineBasis[".to_string()),
crate::syntax::MessagePiece::Expr(&args[0]),
crate::syntax::MessagePiece::Text(", ".to_string()),
crate::syntax::MessagePiece::Expr(&args[1]),
crate::syntax::MessagePiece::Text("].".to_string()),
]));
          return Some(Ok(unevaluated()));
        }
        None => return Some(Ok(unevaluated())),
      };
      // Symbolic x stays unevaluated (wolframscript keeps the piecewise form).
      let Some(xf) = crate::functions::math_ast::try_eval_to_f64(&args[1])
      else {
        return Some(Ok(unevaluated()));
      };
      // Strictly outside the support [-(d+1)/2, (d+1)/2] the value is exactly
      // 0 (an Integer, even for a machine-real x): wolframscript returns 0, not
      // 0.. Inside — including the boundary — the alternating sum is evaluated,
      // which for a machine-real x yields a machine-real result (e.g. 0. at the
      // support edge).
      let half = (d + 1) as f64 / 2.0;
      if xf > half || xf < -half {
        return Some(Ok(Expr::Integer(0)));
      }
      let mut terms: Vec<Expr> = Vec::new();
      for k in 0..=(d + 1) {
        // y = x + (d + 1 - 2k)/2
        let num = d + 1 - 2 * k;
        let shift = if num % 2 == 0 {
          Expr::Integer(num / 2)
        } else {
          call("Rational", vec![Expr::Integer(num), Expr::Integer(2)])
        };
        let y = crate::functions::math_ast::plus_ast(&[args[1].clone(), shift])
          .ok()?;
        // Include the term only where the truncated power is nonzero (y > 0).
        // For d >= 1 the term at y == 0 is 0 anyway; for d == 0 it must be
        // excluded, so the strict `> 0` test is correct for every degree.
        match crate::functions::math_ast::try_eval_to_f64(&y) {
          Some(yf) if yf > 0.0 => {}
          _ => continue,
        }
        let coef = crate::functions::binomial_coeff(d + 1, k);
        let signed = if k % 2 == 0 { coef } else { -coef };
        let power = if d == 0 {
          Expr::Integer(1)
        } else {
          crate::functions::math_ast::power_ast(&[y, Expr::Integer(d)]).ok()?
        };
        terms.push(
          crate::functions::math_ast::times_ast(&[
            Expr::Integer(signed),
            power,
          ])
          .ok()?,
        );
      }
      let sum = if terms.is_empty() {
        // Within/at the support but every truncated power vanishes (the left
        // boundary y = -(d+1)/2): the value is 0, but a machine-real x must
        // yield 0. rather than an exact 0 (strictly-outside already returned an
        // exact 0 above). Matches wolframscript.
        if crate::functions::math_ast::contains_inexact_real(&args[1]) {
          Expr::Real(0.0)
        } else {
          Expr::Integer(0)
        }
      } else {
        crate::functions::math_ast::plus_ast(&terms).ok()?
      };
      // Divide by d! (1 for d = 0).
      let mut factorial = 1i128;
      for i in 2..=d {
        factorial *= i;
      }
      let result = crate::functions::math_ast::times_ast(&[
        sum,
        call("Rational", vec![Expr::Integer(1), Expr::Integer(factorial)]),
      ])
      .ok()?;
      return Some(crate::evaluator::evaluate_expr_to_expr(&result));
    }
    "BernsteinBasis" if args.len() == 3 => {
      // BernsteinBasis[d, n, x] is the piecewise Bernstein basis polynomial:
      //   Binomial[d, n] x^n (1-x)^(d-n)   for 0 <= x <= 1,
      //   0                                otherwise.
      // It evaluates when d, n are integers with 0 <= n <= d and x is numeric;
      // otherwise it stays unevaluated (the lone x-independent exception is
      // d == n == 0, which is 1 for any x).
      let unevaluated = || unevaluated("BernsteinBasis", args);
      let (Some(d), Some(n)) = (expr_to_i128(&args[0]), expr_to_i128(&args[1]))
      else {
        return Some(Ok(unevaluated()));
      };
      if d == 0 && n == 0 {
        return Some(Ok(Expr::Integer(1)));
      }
      let Some(xf) = crate::functions::math_ast::try_eval_to_f64(&args[2])
      else {
        return Some(Ok(unevaluated()));
      };
      // Out-of-range index keeps the expression unevaluated (with a message).
      if n < 0 {
        crate::emit_message(&crate::syntax::format_message_pieces(&[
crate::syntax::MessagePiece::Text("BernsteinBasis::intnm: Non-negative machine-sized integer expected at position 2 in BernsteinBasis[".to_string()),
crate::syntax::MessagePiece::Expr(&args[0]),
crate::syntax::MessagePiece::Text(", ".to_string()),
crate::syntax::MessagePiece::Expr(&args[1]),
crate::syntax::MessagePiece::Text(", ".to_string()),
crate::syntax::MessagePiece::Expr(&args[2]),
crate::syntax::MessagePiece::Text("].".to_string()),
]));
        return Some(Ok(unevaluated()));
      }
      if n > d {
        crate::emit_message(&format!(
          "BernsteinBasis::invidx2: Index {n} should be a machine-sized integer between 0 and {d}.",
        ));
        return Some(Ok(unevaluated()));
      }
      // Outside the unit interval the basis polynomial is exactly 0.
      if !(0.0..=1.0).contains(&xf) {
        return Some(Ok(Expr::Integer(0)));
      }
      // At the boundaries use exact 0/1 so the result is an exact integer
      // (wolframscript: BernsteinBasis[3, 0, 0.] is 1, not 1.).
      let x = if xf == 0.0 {
        Expr::Integer(0)
      } else if xf == 1.0 {
        Expr::Integer(1)
      } else {
        args[2].clone()
      };
      let coef = crate::functions::binomial_coeff(d, n);
      // A zero exponent yields 1 (the x^0 = 1 convention), avoiding a spurious
      // 0^0 = Indeterminate at the x = 0 / x = 1 boundaries.
      let xn = if n == 0 {
        Expr::Integer(1)
      } else {
        crate::functions::math_ast::power_ast(&[x.clone(), Expr::Integer(n)])
          .ok()?
      };
      let one_minus_x_dn = if d - n == 0 {
        Expr::Integer(1)
      } else {
        let one_minus_x = crate::functions::math_ast::plus_ast(&[
          Expr::Integer(1),
          crate::functions::math_ast::times_ast(&[
            Expr::Integer(-1),
            x.clone(),
          ])
          .ok()?,
        ])
        .ok()?;
        crate::functions::math_ast::power_ast(&[
          one_minus_x,
          Expr::Integer(d - n),
        ])
        .ok()?
      };
      let result = crate::functions::math_ast::times_ast(&[
        Expr::Integer(coef),
        xn,
        one_minus_x_dn,
      ])
      .ok()?;
      return Some(Ok(result));
    }
    "Multinomial" => {
      return Some(crate::functions::math_ast::multinomial_ast(args));
    }
    "PowerMod" if args.len() == 3 => {
      return Some(crate::functions::math_ast::power_mod_ast(args));
    }
    "MersennePrimeExponent" if args.len() == 1 => {
      return Some(crate::functions::math_ast::mersenne_prime_exponent_ast(
        args,
      ));
    }
    "MersennePrimeExponentQ" if args.len() == 1 => {
      return Some(crate::functions::math_ast::mersenne_prime_exponent_q_ast(
        args,
      ));
    }
    "PrimePi" if args.len() == 1 => {
      return Some(crate::functions::math_ast::prime_pi_ast(args));
    }
    "PartitionsP" if args.len() == 1 => {
      return Some(crate::functions::math_ast::partitions_p_ast(args));
    }
    "PartitionsQ" if args.len() == 1 => {
      return Some(crate::functions::math_ast::partitions_q_ast(args));
    }
    "ArithmeticGeometricMean" if args.len() == 2 => {
      return Some(crate::functions::math_ast::arithmetic_geometric_mean_ast(
        args,
      ));
    }
    "NextPrime" if args.len() == 1 || args.len() == 2 => {
      return Some(crate::functions::math_ast::next_prime_ast(args));
    }
    "ModularInverse" if args.len() == 2 => {
      return Some(crate::functions::math_ast::modular_inverse_ast(args));
    }
    "BitLength" if args.len() == 1 => {
      return Some(crate::functions::math_ast::bit_length_ast(args));
    }
    // No arg guard: BitAnd[]/BitOr[]/BitXor[] return their identity element
    // (-1, 0, 0), handled inside the functions.
    "BitAnd" => {
      return Some(crate::functions::math_ast::bit_and_ast(args));
    }
    "BitOr" => {
      return Some(crate::functions::math_ast::bit_or_ast(args));
    }
    "BitXor" => {
      return Some(crate::functions::math_ast::bit_xor_ast(args));
    }
    // BitNot is an involution: BitNot[BitNot[x]] is x.
    "BitNot"
      if args.len() == 1
        && let Expr::FunctionCall {
          name: inner,
          args: ia,
        } = &args[0]
        && inner == "BitNot"
        && ia.len() == 1 =>
    {
      return Some(Ok(ia[0].clone()));
    }
    "BitNot" if args.len() == 1 => {
      return Some(crate::functions::math_ast::bit_not_ast(args));
    }
    "BitShiftRight" if args.len() == 1 || args.len() == 2 => {
      return Some(crate::functions::math_ast::bit_shift_right_ast(args));
    }
    "BitShiftLeft" if args.len() == 1 || args.len() == 2 => {
      return Some(crate::functions::math_ast::bit_shift_left_ast(args));
    }
    "BitFlip" if args.len() == 2 => {
      return Some(crate::functions::math_ast::bit_flip_ast(args));
    }
    "BitSet" if args.len() == 2 => {
      return Some(crate::functions::math_ast::bit_set_ast(args));
    }
    "BitClear" if args.len() == 2 => {
      return Some(crate::functions::math_ast::bit_clear_ast(args));
    }
    "IntegerExponent" if !args.is_empty() && args.len() <= 2 => {
      return Some(crate::functions::math_ast::integer_exponent_ast(args));
    }
    "IntegerPart" if args.len() == 1 => {
      if let Some(r) = odd_function_rewrite(name, args) {
        return Some(r);
      }
      return Some(crate::functions::math_ast::integer_part_ast(args).inspect(
        |r| {
          report_undecided_rounding(name, args, r);
        },
      ));
    }
    "FractionalPart" if args.len() == 1 => {
      if let Some(r) = odd_function_rewrite(name, args) {
        return Some(r);
      }
      return Some(
        crate::functions::math_ast::fractional_part_ast(args).inspect(|r| {
          report_undecided_rounding(name, args, r);
        }),
      );
    }
    "MixedFractionParts" if args.len() == 1 => {
      return Some(crate::functions::math_ast::mixed_fraction_parts_ast(args));
    }
    "Chop" if !args.is_empty() && args.len() <= 2 => {
      return Some(crate::functions::math_ast::chop_ast(args));
    }
    // The form for other functions leaves the logarithms of numbers whole.
    "PowerExpand$Inner" => {
      return Some(crate::functions::math_ast::power_expand_inner_ast(args));
    }
    "PowerExpand" if args.len() == 1 || args.len() == 2 => {
      return Some(crate::functions::math_ast::power_expand_ast(args));
    }
    // Variables[expr, Modulus -> p]: the variables left once the
    // coefficients are reduced modulo p.
    "Variables"
      if args.len() == 2
        && matches!(&args[1], Expr::Rule { pattern, .. }
          if matches!(pattern.as_ref(), Expr::Identifier(n) if n == "Modulus")) =>
    {
      let Expr::Rule { replacement, .. } = &args[1] else {
        return None;
      };
      let reduced = match replacement.as_ref() {
        Expr::Integer(0) => args[0].clone(),
        Expr::Integer(p) if *p > 0 => {
          match crate::evaluator::evaluate_function_call_ast(
            "PolynomialMod",
            &[args[0].clone(), Expr::Integer(*p)],
          ) {
            Ok(r) => r,
            Err(e) => return Some(Err(e)),
          }
        }
        _ => return None,
      };
      return Some(crate::evaluator::evaluate_function_call_ast(
        "Variables",
        &[reduced],
      ));
    }
    "Variables" if args.len() == 1 => {
      return Some(crate::functions::math_ast::variables_ast(args));
    }
    "CubeRoot" if args.len() == 1 => {
      return Some(crate::functions::math_ast::cube_root_ast(args));
    }
    "Subdivide" if !args.is_empty() && args.len() <= 3 => {
      return Some(crate::functions::math_ast::subdivide_ast(args));
    }
    "FindDivisions" if args.len() == 2 || args.len() == 3 => {
      return Some(crate::functions::math_ast::find_divisions_ast(args));
    }
    "DigitCount" if !args.is_empty() && args.len() <= 4 => {
      return Some(crate::functions::math_ast::digit_count_ast(args));
    }
    "DigitSum" if !args.is_empty() && args.len() <= 3 => {
      return Some(crate::functions::math_ast::digit_sum_ast(args));
    }
    "ThueMorse" if args.len() == 1 => {
      return Some(crate::functions::math_ast::thue_morse_ast(args));
    }
    "RudinShapiro" if args.len() == 1 => {
      return Some(crate::functions::math_ast::rudin_shapiro_ast(args));
    }
    "ContinuedFraction" if !args.is_empty() && args.len() <= 2 => {
      return Some(crate::functions::math_ast::continued_fraction_ast(args));
    }
    "FromContinuedFraction" if args.len() == 1 => {
      return Some(crate::functions::math_ast::from_continued_fraction_ast(
        args,
      ));
    }
    "Convergents" if args.len() == 1 || args.len() == 2 => {
      return Some(crate::functions::math_ast::convergents_ast(args));
    }
    "LucasL" if args.len() == 1 || args.len() == 2 => {
      return Some(crate::functions::math_ast::lucas_l_ast(args));
    }
    "ChineseRemainder" if args.len() == 2 || args.len() == 3 => {
      return Some(crate::functions::math_ast::chinese_remainder_ast(args));
    }
    "DivisorSum" if args.len() == 2 || args.len() == 3 => {
      return Some(crate::functions::math_ast::divisor_sum_ast(args));
    }
    "BernoulliB" if args.len() == 1 || args.len() == 2 => {
      return Some(crate::functions::math_ast::bernoulli_b_ast(args));
    }
    "NorlundB" if args.len() == 2 || args.len() == 3 => {
      return Some(crate::functions::math_ast::norlund_b_ast(args));
    }
    "PrimeZetaP" if args.len() == 1 => {
      return Some(crate::functions::math_ast::prime_zeta_p_ast(args));
    }
    "EulerE" if args.len() == 1 || args.len() == 2 => {
      return Some(crate::functions::math_ast::euler_e_ast(args));
    }
    "BellB"
      if matches!(args, [_, Expr::Integer(1)])
        && !crate::syntax::contains_inexact(&args[0]) =>
    {
      return Some(crate::evaluator::evaluate_function_call_ast(
        name,
        &args[..1],
      ));
    }
    "BellB" if args.len() == 1 || args.len() == 2 => {
      return Some(crate::functions::math_ast::bell_b_ast(args));
    }
    "PauliMatrix" if args.len() == 1 => {
      return Some(crate::functions::math_ast::pauli_matrix_ast(args));
    }
    "ThreeJSymbol" if args.len() == 3 => {
      return Some(crate::functions::math_ast::three_j_symbol_ast(args));
    }
    "SixJSymbol" if args.len() == 2 => {
      return Some(crate::functions::math_ast::six_j_symbol_ast(args));
    }
    "ClebschGordan" if args.len() == 3 => {
      return Some(crate::functions::math_ast::clebsch_gordan_ast(args));
    }
    "CatalanNumber" if args.len() == 1 => {
      return Some(crate::functions::math_ast::catalan_number_ast(args));
    }
    "StirlingS1" if args.len() == 2 => {
      return Some(crate::functions::math_ast::stirling_s1_ast(args));
    }
    "StirlingS2" if args.len() == 2 => {
      return Some(crate::functions::math_ast::stirling_s2_ast(args));
    }
    "FrobeniusNumber" if args.len() == 1 => {
      return Some(crate::functions::math_ast::frobenius_number_ast(args));
    }
    "FrobeniusSolve" if (2..=3).contains(&args.len()) => {
      return Some(crate::functions::math_ast::frobenius_solve_ast(args));
    }
    "HarmonicNumber" if !args.is_empty() && args.len() <= 3 => {
      return Some(crate::functions::math_ast::harmonic_number_ast(args));
    }
    "AlternatingHarmonicNumber" if !args.is_empty() && args.len() <= 3 => {
      return Some(
        crate::functions::math_ast::alternating_harmonic_number_ast(args),
      );
    }
    "HyperHarmonicNumber" if (2..=4).contains(&args.len()) => {
      return Some(crate::functions::math_ast::hyper_harmonic_number_ast(args));
    }
    "MultipleHarmonicNumber" if (1..=3).contains(&args.len()) => {
      return Some(crate::functions::math_ast::multiple_harmonic_number_ast(
        args,
      ));
    }
    // CoefficientList[…, Modulus -> m]: those of the polynomial modulo m.
    "CoefficientList"
      if args.len() >= 3
        && let Some(m) = modulus_option(&args[args.len() - 1])
        && m > 0 =>
    {
      let call = call1("Expand", args[0].clone());
      let reduced = match crate::evaluator::evaluate_expr_to_expr(&call)
        .and_then(|p| {
          crate::evaluator::evaluate_function_call_ast(
            "PolynomialMod",
            &[p, Expr::Integer(m)],
          )
        }) {
        Ok(p) => p,
        Err(e) => return Some(Err(e)),
      };
      let mut rest = args[..args.len() - 1].to_vec();
      rest[0] = reduced;
      return Some(crate::evaluator::evaluate_function_call_ast(name, &rest));
    }
    // Coefficient[…, Modulus -> m]: the coefficients reduced modulo m.
    "Coefficient"
      if args.len() >= 3 && modulus_option(&args[args.len() - 1]).is_some() =>
    {
      let m = modulus_option(&args[args.len() - 1]).unwrap_or(1);
      let base = match crate::evaluator::evaluate_function_call_ast(
        name,
        &args[..args.len() - 1],
      ) {
        Ok(b) => b,
        Err(e) => return Some(Err(e)),
      };
      if matches!(&base, Expr::FunctionCall { name: h, .. } if h == name) {
        return Some(Ok(unevaluated(name, args)));
      }
      let reduced = crate::evaluator::evaluate_function_call_ast(
        "Map",
        &[
          Expr::Function {
            body: Box::new(Expr::FunctionCall {
              name: "PolynomialMod".to_string(),
              args: vec![Expr::Slot(1), Expr::Integer(m)].into(),
            }),
          },
          base,
          Expr::List(vec![Expr::Integer(-1)].into()),
        ],
      );
      return Some(reduced);
    }
    "CoefficientList" if args.len() == 2 || args.len() == 3 => {
      return Some(crate::functions::polynomial_ast::coefficient_list_ast(
        args,
      ));
    }
    "ExpToTrig" if args.len() == 1 => {
      return Some(exp_to_trig_ast(&args[0]));
    }
    "TrigToExp" if args.len() == 1 => {
      return Some(trig_to_exp_ast(&args[0]));
    }
    // (An empty list is a list of no options.)
    "TrigExpand" | "TrigReduce" if matches!(args, [_, Expr::List(options)] if options.is_empty()) =>
    {
      return Some(crate::evaluator::evaluate_function_call_ast(
        name,
        &args[..1],
      ));
    }
    // (Anything else but an option is passed over.)
    "TrigExpand"
      if args.len() == 2
        && !matches!(
          args[1],
          Expr::Rule { .. } | Expr::RuleDelayed { .. } | Expr::List(_)
        ) =>
    {
      return Some(crate::functions::math_ast::trig_expand_with_numbers(
        &args[..1],
      ));
    }
    "TrigExpand" if args.len() == 1 => {
      return Some(crate::functions::math_ast::trig_expand_with_numbers(args));
    }
    // ComplexExpand[expr, (vars,) TargetFunctions -> targets]
    "ComplexExpand"
      if (2..=3).contains(&args.len())
        && matches!(args.last(), Some(Expr::Rule { pattern, .. })
          if matches!(pattern.as_ref(), Expr::Identifier(o) if o == "TargetFunctions")) =>
    {
      let Some(Expr::Rule { replacement, .. }) = args.last() else {
        return None;
      };
      let targets: Vec<String> = match replacement.as_ref() {
        Expr::Identifier(t) => vec![t.clone()],
        Expr::List(items) => items
          .iter()
          .filter_map(|e| match e {
            Expr::Identifier(t) => Some(t.clone()),
            _ => None,
          })
          .collect(),
        _ => vec![],
      };
      let rest = &args[..args.len() - 1];
      let expanded = match crate::evaluator::evaluate_function_call_ast(
        "ComplexExpand",
        rest,
      ) {
        Ok(e) => e,
        Err(e) => return Some(Err(e)),
      };
      let rewritten = rewrite_to_targets(&expanded, &targets);
      return Some(crate::evaluator::evaluate_expr_to_expr(&rewritten));
    }
    "ComplexExpand" if args.len() == 1 => {
      return Some(Ok(complex_expand_ast(&args[0])));
    }
    "ComplexExpand" if args.len() == 2 => {
      // ComplexExpand[expr, vars]: treat each name in `vars` as complex,
      // substituting it with Re[v] + I*Im[v], then expand as usual.
      let vars: Vec<String> = match &args[1] {
        Expr::Identifier(name) => vec![name.clone()],
        Expr::List(items) => items
          .iter()
          .filter_map(|e| match e {
            Expr::Identifier(name) => Some(name.clone()),
            _ => None,
          })
          .collect(),
        _ => vec![],
      };
      let substituted = substitute_complex_vars(&args[0], &vars);
      let outer = COMPLEX_VARIABLES.with(|v| v.replace(vars));
      let expanded = complex_expand_with_expand(&substituted);
      COMPLEX_VARIABLES.with(|v| v.replace(outer));
      // (What was held inside is put in order.)
      if crate::functions::predicate_ast::is_numeric_q(&args[0]) {
        return Some(crate::evaluator::evaluate_expr_to_expr(&expanded));
      }
      return Some(Ok(expanded));
    }
    "TrigReduce" if args.len() == 1 => {
      return Some(crate::functions::math_ast::trig_reduce_ast(args));
    }
    // The wave functions thread over a list of points: SquareWave[{0.4,
    // 1.2}] and SquareWave[{min, max}, {0.4, 1.2}] are lists of values (a
    // first argument that is no {min, max} pair leaves the call alone).
    "SquareWave" | "TriangleWave" | "SawtoothWave"
      if (args.len() == 1
        || args.len() == 2
          && matches!(&args[0], Expr::List(range) if range.len() == 2))
        && matches!(args.last(), Some(Expr::List(_))) =>
    {
      let Some(Expr::List(points)) = args.last() else {
        return None;
      };
      let mut out = Vec::with_capacity(points.len());
      for point in points {
        let mut point_args = args.to_vec();
        *point_args.last_mut().unwrap() = point.clone();
        match crate::evaluator::evaluate_function_call_ast(name, &point_args) {
          Ok(v) => out.push(v),
          Err(e) => return Some(Err(e)),
        }
      }
      return Some(Ok(Expr::List(out.into())));
    }
    "SquareWave" if args.len() == 1 || args.len() == 2 => {
      return Some(crate::functions::math_ast::square_wave_ast(args));
    }
    "TriangleWave" if args.len() == 1 || args.len() == 2 => {
      return Some(crate::functions::math_ast::triangle_wave_ast(args));
    }
    "SawtoothWave" if args.len() == 1 || args.len() == 2 => {
      return Some(crate::functions::math_ast::sawtooth_wave_ast(args));
    }
    "ParabolicCylinderD" if args.len() == 2 => {
      return Some(crate::functions::math_ast::parabolic_cylinder_d_ast(args));
    }
    // No coordinates convert to none.
    "FromPolarCoordinates"
    | "ToPolarCoordinates"
    | "FromSphericalCoordinates"
    | "ToSphericalCoordinates"
      if args.len() == 1
        && matches!(&args[0], Expr::List(v) if v.is_empty()) =>
    {
      return Some(Ok(args[0].clone()));
    }
    // An array of points (`{{x1, y1}, {x2, y2}, …}`) is converted along its
    // last dimension: each point on its own.
    "FromPolarCoordinates"
    | "ToPolarCoordinates"
    | "FromSphericalCoordinates"
    | "ToSphericalCoordinates"
      if args.len() == 1
        && matches!(&args[0], Expr::List(items)
          if !items.is_empty()
            && items.iter().all(|p| matches!(p, Expr::List(_)))) =>
    {
      let Expr::List(points) = &args[0] else {
        unreachable!()
      };
      let mut converted = Vec::with_capacity(points.len());
      for point in points {
        match crate::evaluator::evaluate_function_call_ast(
          name,
          std::slice::from_ref(point),
        ) {
          Ok(c) => converted.push(c),
          Err(e) => return Some(Err(e)),
        }
      }
      return Some(Ok(Expr::List(converted.into())));
    }
    "FromPolarCoordinates" if args.len() == 1 => {
      // n-dim hyperspherical coordinates: input {r, t_1, ..., t_{n-1}}
      // gives n Cartesian components where
      //   x_k = r * Prod_{i<k} Sin[t_i] * Cos[t_k]   (k < n)
      //   x_n = r * Prod_{i<n} Sin[t_i]
      // The 2-D case reduces to {r*Cos[t], r*Sin[t]}.
      if let Expr::List(ref elems) = args[0]
        && elems.len() >= 2
      {
        let r = &elems[0];
        let thetas = &elems[1..];
        let n = thetas.len() + 1;
        let sin = |t: &Expr| -> Expr { call1("Sin", t.clone()) };
        let cos = |t: &Expr| -> Expr { call1("Cos", t.clone()) };
        let mut coords = Vec::with_capacity(n);
        for k in 0..n {
          // Build factors r * Sin[t_0] * ... * Sin[t_{k-1}] * (Cos[t_k] if k<n-1, else 1)
          let mut factors = vec![r.clone()];
          for t in thetas.iter().take(k) {
            factors.push(sin(t));
          }
          if k < n - 1 {
            factors.push(cos(&thetas[k]));
          }
          let product = if factors.len() == 1 {
            factors.into_iter().next().unwrap()
          } else {
            times(factors)
          };
          coords.push(product);
        }
        let result = Expr::List(coords.into());
        return Some(crate::evaluator::evaluate_expr_to_expr(&result));
      }
    }
    "ToPolarCoordinates" if args.len() == 1 => {
      if let Expr::List(ref elems) = args[0]
        && elems.len() >= 2
      {
        // 2-D: {Sqrt[x^2 + y^2], ArcTan[x, y]} (special case — full r,
        // 2-arg ArcTan).
        if elems.len() == 2 {
          let x = &elems[0];
          let y = &elems[1];
          let r = make_sqrt(plus2(
            pow2(x.clone(), Expr::Integer(2)),
            pow2(y.clone(), Expr::Integer(2)),
          ));
          let theta = call("ArcTan", vec![x.clone(), y.clone()]);
          let result = Expr::List(vec![r, theta].into());
          return Some(crate::evaluator::evaluate_expr_to_expr(&result));
        }
        // n-D (n ≥ 3): hyperspherical coordinates.
        //   r        = Sqrt[Σ_{i=1..n} x_i^2]
        //   θ_k      = ArcCos[x_k / Sqrt[Σ_{i=k..n} x_i^2]]   for k < n-1
        //   θ_{n-1}  = ArcTan[x_{n-1}, x_n]      (2-arg, ranges over (-π,π])
        let n = elems.len();
        // Helper: Sqrt[Σ_{i=start..n} x_i^2].
        let radical = |start: usize| -> Expr {
          let squares: Vec<Expr> = (start..n)
            .map(|i| pow2(elems[i].clone(), Expr::Integer(2)))
            .collect();
          let sum = if squares.len() == 1 {
            squares.into_iter().next().unwrap()
          } else {
            plus(squares)
          };
          call1("Sqrt", sum)
        };

        let r = radical(0);
        let mut result = Vec::with_capacity(n);
        result.push(r);
        for k in 0..(n - 2) {
          let denom = radical(k);
          let frac = div2(elems[k].clone(), denom);
          result.push(call1("ArcCos", frac));
        }
        // Final angle: 2-arg ArcTan with the last two coordinates.
        result.push(call(
          "ArcTan",
          vec![elems[n - 2].clone(), elems[n - 1].clone()],
        ));
        let list = Expr::List(result.into());
        return Some(crate::evaluator::evaluate_expr_to_expr(&list));
      }
    }
    "FromSphericalCoordinates" if args.len() == 1 => {
      if let Expr::List(ref elems) = args[0]
        && elems.len() == 3
      {
        let r = &elems[0];
        let theta = &elems[1];
        let phi = &elems[2];
        let x = times2(
          times2(r.clone(), call1("Sin", theta.clone())),
          call1("Cos", phi.clone()),
        );
        let y = times2(
          times2(r.clone(), call1("Sin", theta.clone())),
          call1("Sin", phi.clone()),
        );
        let z = times2(r.clone(), call1("Cos", theta.clone()));
        let result = Expr::List(vec![x, y, z].into());
        return Some(crate::evaluator::evaluate_expr_to_expr(&result));
      }
    }
    "ToSphericalCoordinates" if args.len() == 1 => {
      if let Expr::List(ref elems) = args[0]
        && elems.len() == 3
      {
        let x = &elems[0];
        let y = &elems[1];
        let z = &elems[2];
        let sum_sq = plus2(
          plus2(
            pow2(x.clone(), Expr::Integer(2)),
            pow2(y.clone(), Expr::Integer(2)),
          ),
          pow2(z.clone(), Expr::Integer(2)),
        );
        let r = make_sqrt(sum_sq);
        let xy_sq = plus2(
          pow2(x.clone(), Expr::Integer(2)),
          pow2(y.clone(), Expr::Integer(2)),
        );
        let theta = call("ArcTan", vec![z.clone(), make_sqrt(xy_sq)]);
        let phi_expr = call("ArcTan", vec![x.clone(), y.clone()]);
        let result = Expr::List(vec![r, theta, phi_expr].into());
        return Some(crate::evaluator::evaluate_expr_to_expr(&result));
      }
    }
    "ContinuedFractionK"
      if (args.len() == 2 || args.len() == 3)
        && let Some(message) = continued_fraction_iterator_message(args) =>
    {
      crate::emit_message(&message);
      return Some(Ok(unevaluated("ContinuedFractionK", args)));
    }
    "ContinuedFractionK" if args.len() == 2 => {
      // ContinuedFractionK[f, {i, imax}] (imin defaults to 1) or
      // ContinuedFractionK[f, {i, imin, imax}].
      if let Expr::List(ref spec) = args[1]
        && (spec.len() == 2 || spec.len() == 3)
        && let Expr::Identifier(var) = &spec[0]
      {
        let (imin_src, imax_src) = if spec.len() == 2 {
          (Expr::Integer(1), spec[1].clone())
        } else {
          (spec[1].clone(), spec[2].clone())
        };
        let imin_expr = crate::evaluator::evaluate_expr_to_expr(&imin_src)
          .unwrap_or_else(|_| imin_src.clone());
        let imax_expr = crate::evaluator::evaluate_expr_to_expr(&imax_src)
          .unwrap_or_else(|_| imax_src.clone());
        if matches!(&imax_expr, Expr::Identifier(s) if s == "Infinity")
          && let Some(value) = periodic_continued_fraction(
            &Expr::Integer(1),
            &args[0],
            &args[1],
            var,
          )
        {
          return Some(value.map(|v| {
            v.unwrap_or_else(|| unevaluated("ContinuedFractionK", args))
          }));
        }
        if let (Expr::Integer(imin), Expr::Integer(imax)) =
          (&imin_expr, &imax_expr)
        {
          let body = &args[0];
          let mut acc = Expr::Integer(0);
          for k in (*imin..=*imax).rev() {
            let fk = crate::syntax::replace_identifier_in_expr(
              body,
              var,
              &Expr::Integer(k),
            );
            let fk_eval =
              crate::evaluator::evaluate_expr_to_expr(&fk).unwrap_or(fk);
            let denom = plus2(fk_eval, acc);
            acc = div2(Expr::Integer(1), denom);
            acc = crate::evaluator::evaluate_expr_to_expr(&acc).unwrap_or(acc);
          }
          return Some(Ok(acc));
        }
      }
    }
    "ContinuedFractionK" if args.len() == 3 => {
      // ContinuedFractionK[f, g, {n, nmin, nmax}] =
      //   f1/(g1 + f2/(g2 + ... + fk/gk)), with fi, gi = f, g at n = i.
      // The iterator is either {n, nmax} (nmin defaults to 1) or
      // {n, nmin, nmax}, matching Table's iterator forms.
      if let Expr::List(ref spec) = args[2]
        && (spec.len() == 2 || spec.len() == 3)
        && let Expr::Identifier(var) = &spec[0]
      {
        let (nmin_src, nmax_src) = if spec.len() == 2 {
          (Expr::Integer(1), spec[1].clone())
        } else {
          (spec[1].clone(), spec[2].clone())
        };
        let nmin_expr = crate::evaluator::evaluate_expr_to_expr(&nmin_src)
          .unwrap_or_else(|_| nmin_src.clone());
        let nmax_expr = crate::evaluator::evaluate_expr_to_expr(&nmax_src)
          .unwrap_or_else(|_| nmax_src.clone());
        if matches!(&nmax_expr, Expr::Identifier(s) if s == "Infinity")
          && let Some(value) =
            periodic_continued_fraction(&args[0], &args[1], &args[2], var)
        {
          return Some(value.map(|v| {
            v.unwrap_or_else(|| unevaluated("ContinuedFractionK", args))
          }));
        }
        if let (Expr::Integer(nmin), Expr::Integer(nmax)) =
          (&nmin_expr, &nmax_expr)
        {
          let f = &args[0];
          let g = &args[1];
          let mut acc = Expr::Integer(0);
          for k in (*nmin..=*nmax).rev() {
            let fk = crate::syntax::replace_identifier_in_expr(
              f,
              var,
              &Expr::Integer(k),
            );
            let fk_eval =
              crate::evaluator::evaluate_expr_to_expr(&fk).unwrap_or(fk);
            let gk = crate::syntax::replace_identifier_in_expr(
              g,
              var,
              &Expr::Integer(k),
            );
            let gk_eval =
              crate::evaluator::evaluate_expr_to_expr(&gk).unwrap_or(gk);
            // acc = fk / (gk + acc)
            let denom = plus2(gk_eval, acc);
            acc = div2(fk_eval, denom);
            acc = crate::evaluator::evaluate_expr_to_expr(&acc).unwrap_or(acc);
          }
          return Some(Ok(acc));
        }
      }
    }
    // FindLinearRecurrence[list, d]: one of an order up to d.
    "FindLinearRecurrence" if let [Expr::List(elems), bound] = args => {
      let Expr::Integer(order @ 1..) = bound else {
        crate::emit_message(&crate::syntax::format_message_slots(
          "FindLinearRecurrence::intp: Positive integer expected at position \
           2 in {}.",
          &[&unevaluated(name, args)],
        ));
        return Some(Ok(unevaluated(name, args)));
      };
      let found = find_linear_recurrence_impl(elems);
      let fits = matches!(&found, Expr::List(kernel)
        if kernel.len() as i128 <= *order);
      return Some(Ok(if fits { found } else { unevaluated(name, args) }));
    }
    "FindLinearRecurrence" if args.len() == 1 => {
      if let Expr::List(ref elems) = args[0] {
        return Some(Ok(find_linear_recurrence_impl(elems)));
      }
    }
    "AASTriangle" if args.len() == 3 => {
      return Some(crate::functions::math_ast::aas_triangle_ast(args));
    }
    "ASATriangle" if args.len() == 3 => {
      return Some(crate::functions::math_ast::asa_triangle_ast(args));
    }
    "SASTriangle" if args.len() == 3 => {
      return Some(crate::functions::math_ast::sas_triangle_ast(args));
    }
    "SSSTriangle" if args.len() == 3 => {
      return Some(crate::functions::math_ast::sss_triangle_ast(args));
    }
    // ExponentialMovingAverage[list, alpha]
    "ExponentialMovingAverage" if args.len() == 2 => {
      if let Expr::List(ref elems) = args[0]
        && !elems.is_empty()
      {
        let alpha = &args[1];
        // (Written `-((-1 + a)*x)`, like wolframscript.)
        let alpha_minus_one = plus2(Expr::Integer(-1), alpha.clone());
        let alpha_minus_one =
          crate::evaluator::evaluate_expr_to_expr(&alpha_minus_one)
            .unwrap_or(alpha_minus_one);
        let mut ema = elems[0].clone();
        let mut result = vec![ema.clone()];
        for elem in &elems[1..] {
          // ema = alpha * x + (1 - alpha) * ema
          let new_ema = plus2(
            times2(alpha.clone(), elem.clone()),
            times(vec![Expr::Integer(-1), alpha_minus_one.clone(), ema]),
          );
          ema = crate::evaluator::evaluate_expr_to_expr(&new_ema)
            .unwrap_or(new_ema);
          result.push(ema.clone());
        }
        return Some(Ok(Expr::List(result.into())));
      }
    }
    // CircleThrough[{p1, ...}, q] — the circle centered at q through every
    // p_i, and CircleThrough[{p1, ...}, q, r] — the one that also has radius
    // r. An explicit Circle is returned only when the points really are
    // equidistant from q (at distance r); otherwise it stays unevaluated.
    "CircleThrough" if args.len() == 2 || args.len() == 3 => {
      if let Expr::List(pts) = &args[0]
        && !pts.is_empty()
        && let Expr::List(q) = &args[1]
        && q.len() == 2
      {
        let sq_dist = |p: &Expr| -> Option<Expr> {
          let Expr::List(c) = p else { return None };
          if c.len() != 2 {
            return None;
          }
          evaluate_expr_to_expr(&plus2(
            pow2(minus2(c[0].clone(), q[0].clone()), Expr::Integer(2)),
            pow2(minus2(c[1].clone(), q[1].clone()), Expr::Integer(2)),
          ))
          .ok()
        };
        let r2 = match args.get(2) {
          Some(r) => {
            evaluate_expr_to_expr(&pow2(r.clone(), Expr::Integer(2))).ok()
          }
          None => sq_dist(&pts[0]),
        };
        if let Some(r2) = r2 {
          let all_on_circle = pts.iter().all(|p| {
            sq_dist(p).is_some_and(|d2| {
              let diff = evaluate_expr_to_expr(&call(
                "Simplify",
                vec![minus2(d2, r2.clone())],
              ));
              matches!(diff, Ok(Expr::Integer(0)))
                || matches!(diff, Ok(Expr::Real(x)) if x == 0.0)
            })
          });
          if all_on_circle {
            let radius = match args.get(2) {
              Some(r) => r.clone(),
              None => evaluate_expr_to_expr(&make_sqrt(r2.clone()))
                .unwrap_or_else(|_| make_sqrt(r2.clone())),
            };
            return Some(Ok(call("Circle", vec![args[1].clone(), radius])));
          }
          // Around a center that is not known the points are on no circle.
          if args.len() == 2
            && !q.iter().all(crate::functions::predicate_ast::is_numeric_q)
          {
            return Some(Ok(call(
              "Circle",
              vec![args[1].clone(), Expr::Integer(0)],
            )));
          }
        }
      }
    }
    // CircleThrough[{p1, p2, p3}] — circumscribed circle through 3 points
    // Points come as a list of coordinate lists.
    "CircleThrough"
      if args.len() == 1
        && !matches!(&args[0], Expr::List(pts)
          if pts.iter().all(|p| matches!(p, Expr::List(_)))
            && !pts.is_empty()) =>
    {
      crate::emit_message(&crate::syntax::format_message_pieces(&[
        crate::syntax::MessagePiece::Text("CircleThrough::spec: ".to_string()),
        crate::syntax::MessagePiece::Expr(&args[0]),
        crate::syntax::MessagePiece::Text(
          " is not a valid CircleThrough specification.".to_string(),
        ),
      ]));
      return Some(Ok(unevaluated("CircleThrough", args)));
    }
    "CircleThrough"
      if args.len() == 1
        && matches!(&args[0], Expr::List(points)
        if (2..=3).contains(&points.len())
        && (1..points.len()).any(|k| {
          points[..k]
            .iter()
            .any(|p| crate::evaluator::expr_equal(p, &points[k]))
        })) =>
    {
      // A repeated point says nothing new.
      let Expr::List(points) = &args[0] else {
        unreachable!()
      };
      let mut distinct: Vec<Expr> = Vec::new();
      for p in points {
        if !distinct.iter().any(|d| crate::evaluator::expr_equal(d, p)) {
          distinct.push(p.clone());
        }
      }
      return Some(match distinct.as_slice() {
        [point @ Expr::List(_)] => {
          Ok(call("Circle", vec![point.clone(), Expr::Integer(0)]))
        }
        // The smallest circle through two points.
        [a @ Expr::List(_), b @ Expr::List(_)] => {
          Ok(crate::functions::primitive_rules::form(
            "Circle[(a$ + b$)/2, EuclideanDistance[a$, b$]/2]",
            &[("a$", a), ("b$", b)],
          ))
        }
        _ => crate::evaluator::evaluate_function_call_ast(
          "CircleThrough",
          &[Expr::List(distinct.into())],
        ),
      });
    }
    "CircleThrough" if args.len() == 1 => {
      if let Expr::List(ref pts) = args[0]
        && pts.len() == 3
      {
        // Extract coordinates
        let coords: Vec<(&Expr, &Expr)> = pts
          .iter()
          .filter_map(|p| {
            if let Expr::List(c) = p
              && c.len() == 2
            {
              return Some((&c[0], &c[1]));
            }
            None
          })
          .collect();
        if coords.len() == 3 {
          let (x1, y1) = coords[0];
          let (x2, y2) = coords[1];
          let (x3, y3) = coords[2];
          // Build the circumcenter formula as AST and evaluate
          // D = 2*(x1*(y2-y3) + x2*(y3-y1) + x3*(y1-y2))
          let d_expr = times2(
            Expr::Integer(2),
            plus2(
              plus2(
                times2(x1.clone(), minus2(y2.clone(), y3.clone())),
                times2(x2.clone(), minus2(y3.clone(), y1.clone())),
              ),
              times2(x3.clone(), minus2(y1.clone(), y2.clone())),
            ),
          );
          // sq(p) = x^2 + y^2
          let sq = |x: &Expr, y: &Expr| {
            plus2(
              pow2(x.clone(), Expr::Integer(2)),
              pow2(y.clone(), Expr::Integer(2)),
            )
          };
          // h_num = sq1*(y2-y3) + sq2*(y3-y1) + sq3*(y1-y2)
          let h_num = plus2(
            plus2(
              times2(sq(x1, y1), minus2(y2.clone(), y3.clone())),
              times2(sq(x2, y2), minus2(y3.clone(), y1.clone())),
            ),
            times2(sq(x3, y3), minus2(y1.clone(), y2.clone())),
          );
          // k_num = sq1*(x3-x2) + sq2*(x1-x3) + sq3*(x2-x1)
          let k_num = plus2(
            plus2(
              times2(sq(x1, y1), minus2(x3.clone(), x2.clone())),
              times2(sq(x2, y2), minus2(x1.clone(), x3.clone())),
            ),
            times2(sq(x3, y3), minus2(x2.clone(), x1.clone())),
          );
          let h = div2(h_num, d_expr.clone());
          let k = div2(k_num, d_expr);
          let h_eval = crate::evaluator::evaluate_expr_to_expr(&h).unwrap_or(h);
          let k_eval = crate::evaluator::evaluate_expr_to_expr(&k).unwrap_or(k);
          // r = sqrt((x1-h)^2 + (y1-k)^2)
          let r = make_sqrt(plus2(
            pow2(minus2(x1.clone(), h_eval.clone()), Expr::Integer(2)),
            pow2(minus2(y1.clone(), k_eval.clone()), Expr::Integer(2)),
          ));
          let r_eval = crate::evaluator::evaluate_expr_to_expr(&r).unwrap_or(r);
          return Some(Ok(call(
            "Circle",
            vec![Expr::List(vec![h_eval, k_eval].into()), r_eval],
          )));
        }
      }
      // More points lie on the circle through three of them, or on none.
      if let Expr::List(ref points) = args[0]
        && points.len() > 3
        && points.iter().all(|p| {
          matches!(p, Expr::List(c) if c.len() == 2
            && c.iter().all(crate::functions::predicate_ast::is_numeric_q))
        })
      {
        let mut distinct: Vec<Expr> = Vec::new();
        for p in points {
          if !distinct.iter().any(|d| crate::evaluator::expr_equal(d, p)) {
            distinct.push(p.clone());
          }
        }
        let circle = distinct.get(..3).and_then(|three| {
          crate::evaluator::evaluate_function_call_ast(
            "CircleThrough",
            &[Expr::List(three.to_vec().into())],
          )
          .ok()
        });
        if let Some(Expr::FunctionCall { name, args: found }) = &circle
          && name == "Circle"
        {
          let checked = crate::evaluator::evaluate_function_call_ast(
            "CircleThrough",
            &[Expr::List(distinct.clone().into()), found[0].clone()],
          );
          if let Ok(Expr::FunctionCall { name, .. }) = &checked
            && name == "Circle"
            && distinct.len() == points.len()
          {
            return Some(checked);
          }
        }
        crate::emit_message(&crate::syntax::format_message_slots(
          "CircleThrough::indep: CircleThrough does not exist for {}.",
          &[&args[0]],
        ));
      }
    }
    "CoordinateBounds" if args.len() == 1 || args.len() == 2 => {
      // CoordinateBounds[coords] returns {{xmin,xmax}, {ymin,ymax}, ...}
      // CoordinateBounds[coords, pad] also pads each dimension. `pad` may be:
      //   - a scalar (number) or Scaled[s] applied uniformly in all dims
      //   - {p1, p2, ...}  (one entry per dim; entries may be scalars,
      //     Scaled[s], or {pmin, pmax} pairs whose elements may be scaled)
      //   - {{p1min, p1max}, ...} pair-per-dim form
      //
      // `coords` itself may be an arbitrarily nested list of points — e.g. a
      // list of polygons' vertex lists, as `Cases[…, Polygon[x_] :> x, ∞]`
      // produces — not just a flat list of points. A "point" is the
      // innermost list level: one whose elements are themselves not lists.
      let mut flat_points: Vec<Vec<Expr>> = Vec::new();
      flatten_coordinate_points(&args[0], &mut flat_points);
      if matches!(&args[0], Expr::List(points) if points.is_empty()) {
        return Some(Ok(args[0].clone()));
      }
      if flat_points.windows(2).any(|p| p[0].len() != p[1].len()) {
        crate::emit_message(&crate::syntax::format_message_slots(
          "CoordinateBounds::bdcoord: The coordinates given at position {} in \
           1 are not a list of real-valued points in the same dimension.",
          &[&unevaluated("CoordinateBounds", args)],
        ));
        return Some(Ok(unevaluated("CoordinateBounds", args)));
      }
      if !flat_points.is_empty() {
        let dim = flat_points[0].len();
        let mut mins: Vec<Expr> = flat_points[0].clone();
        let mut maxs: Vec<Expr> = flat_points[0].clone();
        let unordered = |column: &[Expr]| {
          column.iter().any(|x| {
            crate::evaluator::has_free_symbols(x)
              || crate::functions::predicate_ast::is_complex_number(x)
          })
        };
        let ordered: Vec<bool> = (0..dim)
          .map(|d| {
            !unordered(
              &flat_points.iter().map(|p| p[d].clone()).collect::<Vec<_>>(),
            )
          })
          .collect();
        for coords in &flat_points[1..] {
          if coords.len() == dim {
            for d in (0..dim).filter(|&d| ordered[d]) {
              let less_than_min = evaluate_expr_to_expr(&call(
                "Less",
                vec![coords[d].clone(), mins[d].clone()],
              ));
              if let Ok(Expr::Identifier(ref s)) = less_than_min
                && s == "True"
              {
                mins[d] = coords[d].clone();
              }
              let greater_than_max = evaluate_expr_to_expr(&call(
                "Greater",
                vec![coords[d].clone(), maxs[d].clone()],
              ));
              if let Ok(Expr::Identifier(ref s)) = greater_than_max
                && s == "True"
              {
                maxs[d] = coords[d].clone();
              }
            }
          }
        }
        // What has no order stays inside `Min` and `Max`.
        let mut settled = Vec::new();
        for d in 0..dim {
          let column: Vec<Expr> =
            flat_points.iter().map(|p| p[d].clone()).collect();
          if unordered(&column) {
            // Numbers are compared first.
            let (real, other): (Vec<Expr>, Vec<Expr>) =
              column.into_iter().partition(|x| {
                crate::functions::math_ast::try_eval_to_f64(x).is_some()
              });
            for (bound, head) in [(&mut maxs, "Max"), (&mut mins, "Min")] {
              let mut parts = other.clone();
              if !real.is_empty()
                && let Ok(value) =
                  evaluate_expr_to_expr(&call(head, real.clone()))
              {
                parts.push(value);
              }
              let shown = crate::shown_message_count();
              if let Ok(value) = evaluate_expr_to_expr(&call(head, parts)) {
                bound[d] = value;
              }
              settled.push(crate::SettledMessages::since(
                shown,
                std::slice::from_ref(&bound[d]),
              ));
            }
          }
        }
        if args.len() == 1 {
          let bounds: Vec<Expr> = (0..dim)
            .map(|d| Expr::List(vec![mins[d].clone(), maxs[d].clone()].into()))
            .collect();
          return Some(Ok(Expr::List(bounds.into())));
        }

        // Resolve a single pad spec (scalar or Scaled[s]) given the range
        // width to use for the Scaled multiplier.
        fn resolve_pad(spec: &Expr, width: &Expr) -> Expr {
          if let Expr::FunctionCall { name, args } = spec
            && name == "Scaled"
            && args.len() == 1
          {
            return evaluate_expr_to_expr(&times(vec![
              args[0].clone(),
              width.clone(),
            ]))
            .unwrap_or_else(|_| times(vec![args[0].clone(), width.clone()]));
          }
          spec.clone()
        }

        // Per-dimension widths: maxs[d] - mins[d]
        let widths: Vec<Expr> = (0..dim)
          .map(|d| {
            evaluate_expr_to_expr(&minus2(maxs[d].clone(), mins[d].clone()))
              .unwrap_or_else(|_| Expr::Integer(0))
          })
          .collect();

        // Build per-dimension (pad_min, pad_max).
        let pad_pairs: Option<Vec<(Expr, Expr)>> = match &args[1] {
          Expr::List(items) if items.len() == dim => Some(
            items
              .iter()
              .enumerate()
              .map(|(d, item)| match item {
                Expr::List(pair) if pair.len() == 2 => (
                  resolve_pad(&pair[0], &widths[d]),
                  resolve_pad(&pair[1], &widths[d]),
                ),
                _ => {
                  let p = resolve_pad(item, &widths[d]);
                  (p.clone(), p)
                }
              })
              .collect(),
          ),
          // Scalar Scaled[s] or any non-list spec: apply uniformly per dim.
          spec => Some(
            (0..dim)
              .map(|d| {
                let p = resolve_pad(spec, &widths[d]);
                (p.clone(), p)
              })
              .collect(),
          ),
        };

        if let Some(pads) = pad_pairs {
          let bounds: Vec<Expr> = (0..dim)
            .map(|d| {
              let new_min = evaluate_expr_to_expr(&minus2(
                mins[d].clone(),
                pads[d].0.clone(),
              ))
              .unwrap_or_else(|_| mins[d].clone());
              let new_max = evaluate_expr_to_expr(&plus2(
                maxs[d].clone(),
                pads[d].1.clone(),
              ))
              .unwrap_or_else(|_| maxs[d].clone());
              Expr::List(vec![new_min, new_max].into())
            })
            .collect();
          return Some(Ok(Expr::List(bounds.into())));
        }
      }
    }
    "CoordinateBoundingBox" if args.len() == 1 || args.len() == 2 => {
      // CoordinateBoundingBox[pts, pad...] is the corner form of
      // CoordinateBounds: {{xmin, ymin, ...}, {xmax, ymax, ...}}, i.e.
      // Transpose[CoordinateBounds[...]]. Delegating reuses all of
      // CoordinateBounds' padding handling (scalar / per-dim / pair / Scaled).
      let mut points = Vec::new();
      flatten_coordinate_points(&args[0], &mut points);
      if points.windows(2).any(|p| p[0].len() != p[1].len()) {
        let shown = unevaluated("CoordinateBoundingBox", args);
        crate::emit_message(&crate::syntax::format_message_slots(
          "CoordinateBoundingBox::bdcoord: The coordinates given at position \
           {} in 1 are not a list of real-valued points in the same dimension.",
          &[&shown],
        ));
        return Some(Ok(shown));
      }
      let bounds =
        evaluate_expr_to_expr(&unevaluated("CoordinateBounds", args));
      if let Ok(Expr::List(per_dim)) = &bounds
        && !per_dim.is_empty()
        && per_dim
          .iter()
          .all(|d| matches!(d, Expr::List(p) if p.len() == 2))
      {
        let mins: Vec<Expr> = per_dim
          .iter()
          .map(|d| match d {
            Expr::List(p) => p[0].clone(),
            _ => unreachable!(),
          })
          .collect();
        let maxs: Vec<Expr> = per_dim
          .iter()
          .map(|d| match d {
            Expr::List(p) => p[1].clone(),
            _ => unreachable!(),
          })
          .collect();
        return Some(Ok(Expr::List(
          vec![Expr::List(mins.into()), Expr::List(maxs.into())].into(),
        )));
      }
      return Some(Ok(unevaluated("CoordinateBoundingBox", args)));
    }
    "ChessboardDistance" | "ChebyshevDistance" if args.len() == 2 => {
      let infinity = Expr::Identifier("Infinity".to_string());
      if let Some(result) =
        crate::functions::math_ast::numerical::norm_distance_fallback(
          name,
          args,
          Some(infinity),
          false,
        )
      {
        return Some(result);
      }
      // ChessboardDistance[{a1,...,an}, {b1,...,bn}] = Max[Abs[a1-b1], ..., Abs[an-bn]]
      if let (Expr::List(a), Expr::List(b)) = (&args[0], &args[1])
        && a.len() == b.len()
        && !a.is_empty()
      {
        let diffs: Vec<Expr> = a
          .iter()
          .zip(b.iter())
          .map(|(ai, bi)| {
            call1(
              "Abs",
              plus2(ai.clone(), times2(Expr::Integer(-1), bi.clone())),
            )
          })
          .collect();
        let max_expr = call("Max", diffs);
        return Some(evaluate_expr_to_expr(&max_expr));
      }
      // Scalar fallback: ChessboardDistance[a, b] = Abs[a - b]
      if !matches!(&args[0], Expr::List(_))
        && !matches!(&args[1], Expr::List(_))
      {
        let abs_expr = call1(
          "Abs",
          plus2(args[0].clone(), times2(Expr::Integer(-1), args[1].clone())),
        );
        return Some(evaluate_expr_to_expr(&abs_expr));
      }
    }
    "BrayCurtisDistance" if args.len() == 2 => {
      if let Some(refused) =
        crate::functions::math_ast::numerical::distance_shape_check(name, args)
      {
        return Some(Ok(refused));
      }
      if let (Expr::List(a), Expr::List(b)) = (&args[0], &args[1])
        && a.len() != b.len()
      {
        return Some(Ok(
          crate::functions::math_ast::numerical::distance_bldim(name, args),
        ));
      }
      // BrayCurtisDistance[u, v] = Total[Abs[u - v]] / Total[Abs[u + v]]
      // Scalar fallback: Abs[a - b] / Abs[a + b]
      if !matches!(&args[0], Expr::List(_))
        && !matches!(&args[1], Expr::List(_))
      {
        let num = call1(
          "Abs",
          plus2(args[0].clone(), times2(Expr::Integer(-1), args[1].clone())),
        );
        let den = call1("Abs", plus2(args[0].clone(), args[1].clone()));
        return Some(quotient_or_infinity(num, &den));
      }
      if let (Expr::List(a), Expr::List(b)) = (&args[0], &args[1])
        && a.len() == b.len()
        && !a.is_empty()
      {
        let mut num_terms = Vec::new();
        let mut den_terms = Vec::new();
        for (ai, bi) in a.iter().zip(b.iter()) {
          num_terms.push(call1(
            "Abs",
            plus2(ai.clone(), times2(Expr::Integer(-1), bi.clone())),
          ));
          den_terms.push(call1("Abs", plus2(ai.clone(), bi.clone())));
        }
        return Some(quotient_or_infinity(plus(num_terms), &plus(den_terms)));
      }
    }
    "CanberraDistance" if args.len() == 2 => {
      if let Some(refused) = vector_distance_shape_check(name, args) {
        return Some(Ok(refused));
      }
      // CanberraDistance[u, v] = Sum[Abs[ui - vi] / (Abs[ui] + Abs[vi])]
      // Scalar fallback: Abs[a - b] / (Abs[a] + Abs[b])
      if !matches!(&args[0], Expr::List(_))
        && !matches!(&args[1], Expr::List(_))
      {
        let num = call1(
          "Abs",
          plus2(args[0].clone(), times2(Expr::Integer(-1), args[1].clone())),
        );
        let den =
          plus2(call1("Abs", args[0].clone()), call1("Abs", args[1].clone()));
        let result = div2(num, den);
        return Some(evaluate_expr_to_expr(&result));
      }
      if let (Expr::List(a), Expr::List(b)) = (&args[0], &args[1])
        && a.len() == b.len()
        && !a.is_empty()
      {
        let mut terms = Vec::new();
        let zero = |e: &Expr| {
          matches!(e, Expr::Integer(0))
            || matches!(e, Expr::Real(f) if *f == 0.0)
        };
        for (ai, bi) in a.iter().zip(b.iter()) {
          // Two zeros are no distance apart.
          if zero(ai) && zero(bi) {
            terms.push(plus2(ai.clone(), bi.clone()));
            continue;
          }
          let num = call1(
            "Abs",
            plus2(ai.clone(), times2(Expr::Integer(-1), bi.clone())),
          );
          let den = plus2(call1("Abs", ai.clone()), call1("Abs", bi.clone()));
          terms.push(div2(num, den));
        }
        let sum = plus(terms);
        return Some(evaluate_expr_to_expr(&sum));
      }
    }
    "CosineDistance" if args.len() == 2 => {
      if let Some(refused) = vector_distance_shape_check(name, args) {
        return Some(Ok(refused));
      }
      // CosineDistance[u, v] = 1 - (u . Conjugate[v]) / (Norm[u] * Norm[v])
      // Scalar form: CosineDistance[x, y] = 1 - (x * Conjugate[y]) / (|x| * |y|).
      let is_scalar = |e: &Expr| !matches!(e, Expr::List(_));
      // The scalar form takes two numbers; anything symbolic stays
      // unevaluated (matching wolframscript).
      fn is_zero_scalar(e: &Expr) -> bool {
        matches!(e, Expr::Integer(0)) || matches!(e, Expr::Real(f) if *f == 0.0)
      }
      // (Both have to be numbers: `CosineDistance[1/2, x + y]` stays.)
      if is_scalar(&args[0])
        && is_scalar(&args[1])
        && crate::functions::predicate_ast::is_numeric_q(&args[0])
        && crate::functions::predicate_ast::is_numeric_q(&args[1])
      {
        if is_zero_scalar(&args[0]) || is_zero_scalar(&args[1]) {
          let any_real = matches!(&args[0], Expr::Real(_))
            || matches!(&args[1], Expr::Real(_));
          return Some(Ok(if any_real {
            Expr::Real(0.0)
          } else {
            Expr::Integer(0)
          }));
        }
        // Factor the division as (u / |u|) * (Conj(v) / |v|) so that common
        // integer factors cancel before they can accumulate in a single
        // numerator (matches wolframscript's canonical output).
        let abs_u = call1("Abs", args[0].clone());
        let abs_v = call1("Abs", args[1].clone());
        let conj_v = call1("Conjugate", args[1].clone());
        let u_over_abs_u = div2(args[0].clone(), abs_u);
        let conj_v_over_abs_v = div2(conj_v, abs_v);
        let ratio = times2(u_over_abs_u, conj_v_over_abs_v);
        let result = plus2(Expr::Integer(1), times2(Expr::Integer(-1), ratio));
        return Some(evaluate_expr_to_expr(&result));
      }
      if let (Expr::List(a), Expr::List(b)) = (&args[0], &args[1])
        && a.len() == b.len()
        && !a.is_empty()
      {
        // Special case: if either vector is all-zero, wolframscript returns
        // 0 (or 0. if any entry is Real), bypassing the 0/0 division.
        let is_zero_vec = |items: &[Expr]| -> bool {
          items.iter().all(|e| match e {
            Expr::Integer(0) => true,
            Expr::Real(f) => *f == 0.0,
            _ => false,
          })
        };
        if is_zero_vec(a) || is_zero_vec(b) {
          let any_real =
            a.iter().chain(b.iter()).any(|e| matches!(e, Expr::Real(_)));
          return Some(Ok(if any_real {
            Expr::Real(0.0)
          } else {
            Expr::Integer(0)
          }));
        }
        let conj_b = call1("Conjugate", args[1].clone());
        let dot = call("Dot", vec![args[0].clone(), conj_b]);
        let norm_a = call1("Norm", args[0].clone());
        let norm_b = call1("Norm", args[1].clone());
        let result = plus2(
          Expr::Integer(1),
          times2(Expr::Integer(-1), div2(dot, times2(norm_a, norm_b))),
        );
        return Some(evaluate_expr_to_expr(&result));
      }
    }
    "MaxFilter" if args.len() == 2 => {
      if let Some(out) = image_min_max_filter(&args[0], &args[1], false) {
        return Some(Ok(out));
      }
      // MaxFilter[list, r] is the windowed Max of the list, sharing the
      // sliding-window engine and range parsing with the other
      // neighborhood filters. The range rounds up, so 1.5 is a radius of 2.
      return Some(crate::functions::image_ast::aggregating_filter_public(
        args,
        "Max",
        "MaxFilter",
        crate::functions::image_ast::NeighborhoodRange::RoundedUp,
      ));
    }
    // The spread of each neighborhood.
    "RangeFilter"
      if args.len() == 2
        && matches!(&args[0], Expr::List(_) | Expr::Image { .. }) =>
    {
      let extreme = |filter: &str| evaluate_function_call_ast(filter, args);
      let (high, low) = match (extreme("MaxFilter"), extreme("MinFilter")) {
        (Ok(high), Ok(low)) => (high, low),
        (Err(e), _) | (_, Err(e)) => return Some(Err(e)),
      };
      if matches!(&high, Expr::FunctionCall { .. }) {
        return Some(Ok(unevaluated(name, args)));
      }
      return Some(if matches!(&high, Expr::Image { .. }) {
        evaluate_function_call_ast("ImageSubtract", &[high, low])
      } else {
        evaluate_expr_to_expr(&minus2(high, low))
      });
    }
    "MinFilter" if args.len() == 2 => {
      if let Some(out) = image_min_max_filter(&args[0], &args[1], true) {
        return Some(Ok(out));
      }
      // MinFilter[list, r] is the windowed Min of the list, sharing the
      // sliding-window engine and range parsing with the other
      // neighborhood filters. The range rounds up, so 1.5 is a radius of 2.
      return Some(crate::functions::image_ast::aggregating_filter_public(
        args,
        "Min",
        "MinFilter",
        crate::functions::image_ast::NeighborhoodRange::RoundedUp,
      ));
    }
    "Upsample" if (2..=4).contains(&args.len()) => {
      // Upsample[list, n] — insert n-1 zeros after each element;
      // Upsample[list, n, offset] — each element sits at position offset
      // (1..n) of its block of n; Upsample[list, n, offset, padding] fills
      // the rest with padding instead of 0.
      let padding = args.get(3).cloned().unwrap_or(Expr::Integer(0));
      if let Some(fill) = args.get(3)
        && matches!(&args[0], Expr::List(_))
        && !crate::functions::predicate_ast::is_numeric_q(fill)
      {
        crate::emit_message(&crate::syntax::format_message_slots(
          "Upsample::valarr: {} is not a machine-sized real number.",
          &[fill],
        ));
        return Some(Ok(unevaluated("Upsample", args)));
      }
      if let (Expr::List(elems), Some(n)) = (&args[0], expr_to_i128(&args[1])) {
        let offset = match args.get(2) {
          None => Some(1),
          Some(o) => expr_to_i128(o),
        };
        if let Some(offset) = offset
          && n > 0
          && (1..=n).contains(&offset)
        {
          let (n, offset) = (n as usize, offset as usize);
          let mut result = Vec::with_capacity(elems.len() * n);
          for elem in elems {
            for i in 1..=n {
              result.push(if i == offset {
                elem.clone()
              } else {
                padding.clone()
              });
            }
          }
          // One machine number makes all of them machine numbers.
          let result = Expr::List(result.into());
          if let Expr::List(items) = &result
            && items.iter().any(|e| matches!(e, Expr::Real(_)))
            && items
              .iter()
              .all(crate::functions::predicate_ast::is_numeric_q)
          {
            return Some(crate::evaluator::evaluate_function_call_ast(
              "N",
              std::slice::from_ref(&result),
            ));
          }
          return Some(Ok(result));
        }
      }
    }
    // EulerAngles[m] / EulerAngles[m, {a, b, c}]: angles {α, β, γ} with
    // m == EulerMatrix[{α, β, γ}, {a, b, c}] (default {3, 2, 3}).
    // RollPitchYawAngles[m, {a, b, c}] is that with the axes and the angles
    // in the opposite order (default {3, 2, 1}).
    "RollPitchYawAngles" if args.len() == 1 || args.len() == 2 => {
      let mut turned = args.to_vec();
      match turned.get_mut(1) {
        Some(Expr::List(axes)) => *axes = axes.iter().rev().cloned().collect(),
        Some(_) => return Some(Ok(unevaluated(name, args))),
        None => turned.push(Expr::List(
          vec![Expr::Integer(1), Expr::Integer(2), Expr::Integer(3)].into(),
        )),
      }
      if let Some(bad) = no_rotation_matrix(name, &args[0]) {
        crate::emit_message(&bad);
        return Some(Ok(unevaluated(name, args)));
      }
      return Some(
        crate::evaluator::evaluate_function_call_ast("EulerAngles", &turned)
          .map(|angles| match &angles {
            Expr::List(items) => {
              Expr::List(items.iter().rev().cloned().collect())
            }
            _ => unevaluated(name, args),
          }),
      );
    }
    "EulerAngles" if args.len() == 1 || args.len() == 2 => {
      let is_axes = |e: &Expr| {
        matches!(e, Expr::List(axes) if axes.len() == 3
          && axes.iter().all(|a| matches!(a, Expr::Integer(1..=3)))
          && !crate::evaluator::expr_equal(&axes[0], &axes[1])
          && !crate::evaluator::expr_equal(&axes[1], &axes[2]))
      };
      if let Some(bad) = no_rotation_matrix("EulerAngles", &args[0]) {
        crate::emit_message(&bad);
        return Some(Ok(unevaluated("EulerAngles", args)));
      }
      let numeric = matches!(&args[0], Expr::List(rows)
        if rows.iter().all(|r| matches!(r, Expr::List(cells)
          if cells.iter().all(crate::functions::predicate_ast::is_numeric_q))));
      if numeric
        && let Some(axes) = args.get(1)
        && !is_axes(axes)
      {
        crate::emit_message(&crate::syntax::format_message_slots(
          "EulerAngles::rind: The rotation axis indices {} should be one of \
           {1, 2, 1}, {1, 3, 1}, {2, 1, 2}, {2, 3, 2}, {3, 1, 3}, {3, 2, 3}, \
           {1, 2, 3}, {1, 3, 2}, {2, 1, 3}, {2, 3, 1}, {3, 1, 2} or \
           {3, 2, 1}.",
          &[axes],
        ));
        return Some(Ok(unevaluated("EulerAngles", args)));
      }
      let seq = match args.get(1) {
        None => [3usize, 2, 3],
        Some(Expr::List(axes)) if axes.len() == 3 => {
          let mut out = [0usize; 3];
          for (o, a) in out.iter_mut().zip(axes.iter()) {
            match a {
              Expr::Integer(k @ 1..=3) => *o = *k as usize,
              _ => return None,
            }
          }
          if out[0] == out[1] || out[1] == out[2] {
            return None;
          }
          out
        }
        _ => return None,
      };
      let Expr::List(rows) = &args[0] else {
        return None;
      };
      if rows.len() != 3 {
        return None;
      }
      let mut r = [[0f64; 3]; 3];
      for (i, row) in rows.iter().enumerate() {
        let Expr::List(cols) = row else { return None };
        if cols.len() != 3 {
          return None;
        }
        for (j, c) in cols.iter().enumerate() {
          r[i][j] = match c {
            Expr::Integer(v) => *v as f64,
            Expr::Real(v) => *v,
            other => match evaluate_expr_to_expr(&call1("N", other.clone())) {
              Ok(Expr::Real(v)) => v,
              Ok(Expr::Integer(v)) => v as f64,
              _ => return None,
            },
          };
        }
      }
      let exact = !crate::syntax::contains_inexact(&args[0]);
      let entry = |(sign, i, j): SignedEntry| {
        let cell = match &rows[i] {
          Expr::List(cells) => cells[j].clone(),
          other => other.clone(),
        };
        times2(Expr::Integer(if sign < 0.0 { -1 } else { 1 }), cell)
      };
      let angles: Result<Vec<Expr>, InterpreterError> =
        euler_angles_from_matrix(&r, seq)
          .into_iter()
          .map(|angle| {
            if exact {
              return evaluate_expr_to_expr(&match angle {
                EulerAngle::Zero => Expr::Integer(0),
                EulerAngle::ArcCos(c) => call1("ArcCos", entry(c)),
                EulerAngle::ArcSin(s) => call1("ArcSin", entry(s)),
                EulerAngle::ArcTan(y, x) => {
                  call("ArcTan", vec![entry(x), entry(y)])
                }
              });
            }
            // Values that vanish come back as an exact 0.
            let v = angle.value(&r);
            Ok(if v.abs() < 1e-14 {
              Expr::Integer(0)
            } else {
              Expr::Real(v)
            })
          })
          .collect();
      return Some(angles.map(|angles| Expr::List(angles.into())));
    }
    // KroneckerSymbol[a, n] — generalized Jacobi symbol
    "KroneckerSymbol" if args.len() == 2 => {
      if let (Some(a), Some(n)) =
        (expr_to_i128(&args[0]), expr_to_i128(&args[1]))
      {
        let result = crate::functions::kronecker_symbol(a, n);
        return Some(Ok(Expr::Integer(result)));
      }
    }
    // NormalizedSquaredEuclideanDistance[u, v]
    // = (1/2) Norm[cu - cv]^2 / (Norm[cu]^2 + Norm[cv]^2), with the centered
    // vectors cu = u - Mean[u] and cv = v - Mean[v]. Vanishing spreads (a
    // single entry, constant vectors, two numbers) give 0.
    "NormalizedSquaredEuclideanDistance" if args.len() == 2 => {
      let is_number = |e: &Expr| {
        matches!(
          evaluate_function_call_ast("NumberQ", std::slice::from_ref(e)),
          Ok(Expr::Identifier(ref t)) if t == "True"
        )
      };
      if is_number(&args[0]) && is_number(&args[1]) {
        return Some(Ok(Expr::Integer(0)));
      }
      if let Some(refused) = vector_distance_shape_check(name, args) {
        return Some(Ok(refused));
      }
      if let (Expr::List(u), Expr::List(v)) = (&args[0], &args[1]) {
        if u.len() != v.len() || u.is_empty() {
          return None;
        }
        let mean_u = call1("Mean", Expr::List(u.clone()));
        let mean_v = call1("Mean", Expr::List(v.clone()));
        let abs_sq = |e: Expr| pow(call1("Abs", e), Expr::Integer(2));
        let diff: Vec<Expr> = u
          .iter()
          .zip(v.iter())
          .map(|(ui, vi)| {
            abs_sq(plus(vec![
              ui.clone(),
              neg(mean_u.clone()),
              neg(vi.clone()),
              mean_v.clone(),
            ]))
          })
          .collect();
        let spread: Vec<Expr> = u
          .iter()
          .map(|ui| abs_sq(plus(vec![ui.clone(), neg(mean_u.clone())])))
          .chain(
            v.iter()
              .map(|vi| abs_sq(plus(vec![vi.clone(), neg(mean_v.clone())]))),
          )
          .collect();
        let denominator = match evaluate_expr_to_expr(&plus(spread)) {
          Ok(d) => d,
          Err(e) => return Some(Err(e)),
        };
        if matches!(denominator, Expr::Integer(0))
          || matches!(denominator, Expr::Real(f) if f == 0.0)
        {
          return Some(Ok(Expr::Integer(0)));
        }
        let result = times(vec![
          call("Rational", vec![Expr::Integer(1), Expr::Integer(2)]),
          plus(diff),
          pow(denominator, Expr::Integer(-1)),
        ]);
        return Some(evaluate_expr_to_expr(&result));
      }
    }
    // CorrelationDistance[u, v] — 1 - Correlation[u, v]
    "CorrelationDistance" if args.len() == 2 => {
      if let Some(refused) = vector_distance_shape_check(name, args) {
        return Some(Ok(refused));
      }
      match (&args[0], &args[1]) {
        // Two numbers are perfectly correlated.
        (a, b)
          if crate::functions::predicate_ast::is_numeric_q(a)
            && crate::functions::predicate_ast::is_numeric_q(b) =>
        {
          let inexact = crate::functions::math_ast::numeric_utils::contains_inexact_real(a)
            || crate::functions::math_ast::numeric_utils::contains_inexact_real(b);
          return Some(Ok(if inexact {
            Expr::Real(0.0)
          } else {
            Expr::Integer(0)
          }));
        }
        (Expr::List(u), Expr::List(v))
          if !u.is_empty() && u.len() == v.len() => {}
        _ => return Some(Ok(unevaluated("CorrelationDistance", args))),
      }
      // Build 1 - Correlation[u, v] and evaluate
      let corr_expr =
        call("Correlation", vec![args[0].clone(), args[1].clone()]);
      let result_expr = plus(vec![Expr::Integer(1), neg(corr_expr)]);
      return Some(evaluate_expr_to_expr(&result_expr));
    }
    // PowerModList[a, b, m] — modular power/root list
    // For integer b: returns {a^b mod m}
    // For Rational[1, k] b: finds all x in {0,...,m-1} such that x^k ≡ a (mod m)
    "PowerModList" if args.len() == 3 => {
      if let (Some(a), Some(m)) =
        (expr_to_i128(&args[0]), expr_to_i128(&args[2]))
      {
        if m <= 0 {
          return None;
        }
        // Check if exponent is a Rational 1/k (modular root)
        let root_exp = match &args[1] {
          Expr::FunctionCall { name, args: rargs }
            if name == "Rational"
              && rargs.len() == 2
              && matches!(&rargs[0], Expr::Integer(1))
              && matches!(&rargs[1], Expr::Integer(k) if *k > 0) =>
          {
            if let Expr::Integer(k) = &rargs[1] {
              Some(*k)
            } else {
              None
            }
          }
          _ => None,
        };
        if let Some(k) = root_exp {
          // Find all x where x^k ≡ a (mod m)
          let a_mod = ((a % m) + m) % m;
          let mut result = Vec::new();
          for x in 0..m {
            let mut power = 1i128;
            let mut base = x % m;
            let mut exp = k;
            while exp > 0 {
              if exp % 2 == 1 {
                power = (power * base) % m;
              }
              base = (base * base) % m;
              exp /= 2;
            }
            if power == a_mod {
              result.push(Expr::Integer(x));
            }
          }
          return Some(Ok(Expr::List(result.into())));
        } else if let Some(n) = expr_to_i128(&args[1]) {
          // Integer exponent: return {a^n mod m}
          if n < 0 {
            return None;
          }
          let mut power = 1i128;
          let mut base = ((a % m) + m) % m;
          let mut exp = n;
          while exp > 0 {
            if exp % 2 == 1 {
              power = (power * base) % m;
            }
            base = (base * base) % m;
            exp /= 2;
          }
          return Some(Ok(Expr::List(vec![Expr::Integer(power)].into())));
        }
      }
    }
    // ShearingMatrix[theta, v, n] — shearing transformation matrix
    // ShearingMatrix[theta, {v1,...}, {n1,...}] = I + Tan[theta] * outer(v, n)
    "ShearingMatrix" if args.len() == 3 => {
      if let (Expr::List(v), Expr::List(n_vec)) = (&args[1], &args[2]) {
        let dim = v.len();
        if dim == 0 || dim != n_vec.len() {
          return None;
        }
        // ShearingMatrix[theta, v, n] shears by `theta` along the component of
        // `v` lying in the hyperplane normal to `n`. With n_hat = n/|n| and
        // v_hat the unit vector of v projected into that hyperplane
        // (v_proj = v - (v.n_hat) n_hat), the matrix is
        //   I + Tan[theta] * (v_hat outer n_hat).
        let eval = |e: Expr| evaluate_expr_to_expr(&e).unwrap_or(e);

        // n.n and v.n (exact where possible).
        let nn = eval(plus(
          (0..dim)
            .map(|k| times(vec![n_vec[k].clone(), n_vec[k].clone()]))
            .collect(),
        ));
        let vn = eval(plus(
          (0..dim)
            .map(|k| times(vec![v[k].clone(), n_vec[k].clone()]))
            .collect(),
        ));
        // v_proj = v - (v.n / n.n) * n
        let coeff = eval(div(vn, nn.clone()));
        let v_proj: Vec<Expr> = (0..dim)
          .map(|i| {
            eval(call(
              "Subtract",
              vec![v[i].clone(), times(vec![coeff.clone(), n_vec[i].clone()])],
            ))
          })
          .collect();
        // |v_proj|^2 — a zero projection has no shear direction.
        let vpp = eval(plus(
          (0..dim)
            .map(|k| times(vec![v_proj[k].clone(), v_proj[k].clone()]))
            .collect(),
        ));
        let is_zero = matches!(&vpp, Expr::Integer(0))
          || matches!(&vpp, Expr::Real(r) if *r == 0.0);
        if is_zero {
          crate::emit_message(&crate::syntax::format_message_pieces(&[
            crate::syntax::MessagePiece::Text(
              "ShearingMatrix::proj: The projection of ".to_string(),
            ),
            crate::syntax::MessagePiece::Expr(&args[1]),
            crate::syntax::MessagePiece::Text(
              " onto the plane defined by ".to_string(),
            ),
            crate::syntax::MessagePiece::Expr(&args[2]),
            crate::syntax::MessagePiece::Text(
              " has zero magnitude.".to_string(),
            ),
          ]));
          return Some(Ok(unevaluated("ShearingMatrix", args)));
        }

        let tan = call1("Tan", args[0].clone());
        let sqrt_vpp = call1("Sqrt", vpp);
        let sqrt_nn = call1("Sqrt", nn);
        let mut rows = Vec::with_capacity(dim);
        for i in 0..dim {
          let mut row = Vec::with_capacity(dim);
          for j in 0..dim {
            let delta = Expr::Integer(i128::from(i == j));
            // Tan[theta] * v_proj[i]*n[j] / (Sqrt[vpp]*Sqrt[nn])
            let shear = times(vec![
              tan.clone(),
              v_proj[i].clone(),
              n_vec[j].clone(),
              pow(sqrt_vpp.clone(), Expr::Integer(-1)),
              pow(sqrt_nn.clone(), Expr::Integer(-1)),
            ]);
            // wolframscript reports each entry over a common denominator
            // (e.g. `(2 + Tan[t])/2` rather than `1 + Tan[t]/2`); Together
            // reproduces that form while leaving single-term entries intact.
            row.push(eval(call("Together", vec![plus(vec![delta, shear])])));
          }
          rows.push(Expr::List(row.into()));
        }
        return Some(Ok(Expr::List(rows.into())));
      }
    }
    // PrimitiveRootList[n] — list of primitive roots modulo n
    "PrimitiveRootList" if args.len() == 1 => {
      if let Some(n) = expr_to_bigint_exact(&args[0]) {
        if n <= num_bigint::BigInt::from(1) {
          return Some(Ok(Expr::List(vec![].into())));
        }
        let Some(data) = primitive_root_data(&n) else {
          return Some(Ok(Expr::List(vec![].into())));
        };
        use num_traits::ToPrimitive;
        let Some(n_u) = n.to_u64().filter(|m| i64::try_from(*m).is_ok()) else {
          crate::emit_message(&format!(
            "Range::range: Range specification in Range[{}] does not have \
             appropriate bounds.",
            n - 1
          ));
          return Some(Ok(unevaluated("PrimitiveRootList", args)));
        };
        // There are EulerPhi[EulerPhi[n]] roots, at most n of them.
        if let Err(e) = crate::evaluator::reserve_memory(
          n_u as u128 * std::mem::size_of::<Expr>() as u128 / 2,
        ) {
          return Some(Err(e));
        }
        let roots: Vec<Expr> = (1..n_u)
          .filter(|&g| {
            is_primitive_root_big(&num_bigint::BigInt::from(g), &n, &data)
          })
          .map(|g| Expr::Integer(g as i128))
          .collect();
        return Some(Ok(Expr::List(roots.into())));
      }
    }
    // DMSList[degrees] — convert decimal degrees to {d, m, s}.
    // DMSList[{d, m, s}] — re-normalize an unnormalized DMS triple.
    "DMSList" if args.len() == 1 => {
      // The argument is evaluated already; evaluating it again would repeat
      // its messages.
      let val = args[0].clone();
      // An angle Quantity or a DMS string stands for its decimal degrees.
      let degrees = match &val {
        Expr::String(s) => crate::functions::geo_math::dms_string_degrees(s),
        Expr::FunctionCall { name, args: q }
          if name == "Quantity"
            && q.len() == 2
            && matches!(&q[1], Expr::String(u) if u == "AngularDegrees") =>
        {
          Some(q[0].clone())
        }
        Expr::FunctionCall { name, args: q }
          if name == "Quantity"
            && q.len() == 2
            && matches!(&q[1], Expr::String(u) if u == "Radians") =>
        {
          evaluate_expr_to_expr(&times(vec![
            q[0].clone(),
            Expr::Integer(180),
            call("Power", vec![const_expr("Pi"), Expr::Integer(-1)]),
          ]))
          .ok()
        }
        _ => None,
      };
      if let Some(degrees) = degrees {
        return Some(evaluate_expr_to_expr(&call1("DMSList", degrees)));
      }
      // A machine number splits into whole degrees and minutes, the rest
      // going to the seconds, each part carrying the sign.
      if let Expr::Real(x) = &val {
        let (d, m, s) = dms_parts_f64(*x);
        return Some(Ok(Expr::List(
          vec![Expr::Integer(d), Expr::Integer(m), Expr::Real(s)].into(),
        )));
      }

      // List input: combine into decimal degrees first, then re-emit.
      if let Expr::List(items) = &val
        && items.len() == 3
      {
        // If any component is a Real, route through f64 — the result
        // carries the same float precision artifacts wolframscript shows
        // (e.g. `4.999999999997584` for `{11, -30, 5.}`).
        let any_real = items.iter().any(|e| matches!(e, Expr::Real(_)));
        if any_real {
          let d_num = crate::functions::math_ast::try_eval_to_f64(&items[0]);
          let m_num = crate::functions::math_ast::try_eval_to_f64(&items[1]);
          let s_num = crate::functions::math_ast::try_eval_to_f64(&items[2]);
          if let (Some(dv), Some(mv), Some(sv)) = (d_num, m_num, s_num) {
            let (d_i, m_i, s_real) =
              dms_parts_f64(dv + mv / 60.0 + sv / 3600.0);
            return Some(Ok(Expr::List(
              vec![Expr::Integer(d_i), Expr::Integer(m_i), Expr::Real(s_real)]
                .into(),
            )));
          }
        }
        // All-rational input: combine into a rational degree value and
        // fall through to the existing rational-path conversion below.
        let parts: Option<Vec<(i128, i128)>> =
          items.iter().map(expr_to_rational).collect();
        if let Some(p) = parts
          && p.len() == 3
        {
          // total = d + m/60 + s/3600 expressed as a single (num, den).
          // Multiply each by 3600 to share a denominator, then sum.
          let (dn, dd) = p[0];
          let (mn, md) = p[1];
          let (sn, sd) = p[2];
          // num/den = (dn * 3600 * md * sd + mn * 60 * dd * sd + sn * dd * md)
          //         / (dd * md * sd * 3600)
          let num: i128 = dn
            .checked_mul(3600)?
            .checked_mul(md)?
            .checked_mul(sd)?
            .checked_add(mn.checked_mul(60)?.checked_mul(dd)?.checked_mul(sd)?)?
            .checked_add(sn.checked_mul(dd)?.checked_mul(md)?)?;
          let den: i128 =
            dd.checked_mul(md)?.checked_mul(sd)?.checked_mul(3600)?;
          let (num, den) = rat_reduce(num, den);
          // Now emit via the same logic as the scalar-rational path below.
          let d = num / den;
          let remainder = num - d * den;
          let min_num = remainder * 60;
          let m = min_num / den;
          let min_rem = min_num - m * den;
          let sec_num = min_rem * 60;
          let s = sec_num / den;
          let sec_rem = sec_num - s * den;
          if sec_rem == 0 {
            return Some(Ok(Expr::List(
              vec![Expr::Integer(d), Expr::Integer(m), Expr::Integer(s)].into(),
            )));
          }
          let (sec_num, den) = rat_reduce(sec_num, den);
          return Some(Ok(Expr::List(
            vec![
              Expr::Integer(d),
              Expr::Integer(m),
              call(
                "Rational",
                vec![Expr::Integer(sec_num), Expr::Integer(den)],
              ),
            ]
            .into(),
          )));
        }
      }

      if let Some((num, den)) = expr_to_rational(&val) {
        let d = num / den;
        let remainder = num - d * den;
        let min_num = remainder * 60;
        let m = min_num / den;
        let min_rem = min_num - m * den;
        let sec_num = min_rem * 60;
        let s = sec_num / den;
        let sec_rem = sec_num - s * den;
        if sec_rem == 0 {
          return Some(Ok(Expr::List(
            vec![Expr::Integer(d), Expr::Integer(m), Expr::Integer(s)].into(),
          )));
        }
        let (sec_num, den) = rat_reduce(sec_num, den);
        return Some(Ok(Expr::List(
          vec![
            Expr::Integer(d),
            Expr::Integer(m),
            call("Rational", vec![Expr::Integer(sec_num), Expr::Integer(den)]),
          ]
          .into(),
        )));
      }
      // A positive exact real (`Pi`) splits exactly: whole degrees and
      // minutes, and the seconds left symbolic (`60*(-8 + 60*(-3 + Pi))`).
      // A negative one is the negated split of its magnitude.
      if crate::functions::predicate_ast::is_numeric_q(&val)
        && crate::functions::math_ast::try_eval_to_f64(&val)
          .is_some_and(|v| v < 0.0 && v.is_finite())
      {
        let split = evaluate_expr_to_expr(&call1(
          "DMSList",
          times(vec![Expr::Integer(-1), val.clone()]),
        ));
        return Some(split.and_then(|s| {
          match &s {
            Expr::List(items) => Ok(Expr::List(
              items
                .iter()
                .map(|i| {
                  evaluate_expr_to_expr(&times(vec![
                    Expr::Integer(-1),
                    i.clone(),
                  ]))
                })
                .collect::<Result<Vec<_>, _>>()?
                .into(),
            )),
            _ => Ok(s.clone()),
          }
        }));
      }
      if crate::functions::predicate_ast::is_numeric_q(&val)
        && crate::functions::math_ast::try_eval_to_f64(&val)
          .is_some_and(|v| v > 0.0 && v.is_finite())
      {
        let eval = |e: Expr| evaluate_expr_to_expr(&e);
        let split = (|| -> Result<Expr, InterpreterError> {
          let d = eval(call1("Floor", val.clone()))?;
          let minutes = eval(times(vec![
            Expr::Integer(60),
            plus(vec![val.clone(), times(vec![Expr::Integer(-1), d.clone()])]),
          ]))?;
          let m = eval(call1("Floor", minutes.clone()))?;
          let seconds = eval(times(vec![
            Expr::Integer(60),
            plus(vec![minutes, times(vec![Expr::Integer(-1), m.clone()])]),
          ]))?;
          Ok(Expr::List(vec![d, m, seconds].into()))
        })();
        return Some(split);
      }
      // Anything else is reported by its kind.
      use crate::syntax::MessagePiece;
      let kind = match &val {
        Expr::String(_) => {
          // (wolframscript first trips over its own accumulation of the
          // string's parts.)
          crate::emit_message(&crate::syntax::format_message_with_expr(
            "Accumulate::normal: Nonatomic expression expected at position 1 \
             in ",
            &call1("Accumulate", val.clone()),
            ".",
          ));
          Some(("str", "degree-minute-second string"))
        }
        Expr::List(_) => Some(("dms", "degree-minute-second list")),
        v if crate::functions::predicate_ast::is_numeric_q(v) => {
          let complex = crate::functions::math_ast::try_eval_to_f64(v)
            .is_none()
            && crate::functions::math_ast::try_extract_complex_float(v)
              .is_some_and(|(_, im)| im != 0.0);
          complex.then_some(("num", "numerical angle"))
        }
        _ => Some(("ang", "degree-minute-second angle")),
      };
      if let Some((tag, what)) = kind {
        crate::emit_message(&crate::syntax::format_message_pieces(&[
          MessagePiece::Text(format!("DMSList::{tag}: ")),
          MessagePiece::Expr(&val),
          MessagePiece::Text(format!(
            " cannot be interpreted as a {what} specification."
          )),
        ]));
      }
      return Some(Ok(unevaluated("DMSList", args)));
    }
    // AlternatingFactorial[n] = n! - (n-1)! + (n-2)! - ... + (-1)^n * 0!
    // Actually: af(0)=0, af(n) = n! - af(n-1) for n >= 1
    "AlternatingFactorial" if args.len() == 1 => {
      if let Some(n) = expr_to_i128(&args[0]) {
        if n < 0 {
          return None;
        }
        // The result has about n log2(n) bits.
        if n > 1_000_000
          && let Err(e) = crate::evaluator::reserve_memory(
            (n as u128).saturating_mul(128 - n.leading_zeros() as u128) / 8,
          )
        {
          return Some(Err(e));
        }
        // af(0) = 0, af(k) = k! - af(k-1), with a running factorial.
        let mut fact = BigInt::from(1u64);
        let mut af = BigInt::from(0u64);
        for k in 1..=n as u64 {
          fact *= BigInt::from(k);
          af = &fact - &af;
        }
        return Some(Ok(crate::functions::math_ast::bigint_to_expr(af)));
      }
    }
    // AlphabeticOrder[] and AlphabeticOrder[lang] are operator forms.
    "AlphabeticOrder" if args.len() <= 1 => {
      return Some(Ok(unevaluated("AlphabeticOrder", args)));
    }
    // AlphabeticOrder[s1, s2] — 1 if s1 < s2, -1 if s1 > s2, 0 if equal;
    // AlphabeticOrder[s1, s2, lang] uses the alphabet of `lang`.
    "AlphabeticOrder" if args.len() == 2 || args.len() == 3 => {
      if let (Expr::String(s1), Expr::String(s2)) = (&args[0], &args[1]) {
        // A language other than English orders letters by its alphabet
        // (Alphabet[lang]); a letter outside it sorts with its base letter,
        // the diacritic only breaking ties.
        let alphabet: Option<Vec<char>> = match args.get(2) {
          None => None,
          Some(Expr::String(lang)) if lang == "English" => None,
          Some(Expr::String(lang)) => {
            match crate::functions::string_ast::language_alphabet(lang) {
              Some(a) => Some(a),
              None => return Some(Ok(unevaluated("AlphabeticOrder", args))),
            }
          }
          Some(_) => return Some(Ok(unevaluated("AlphabeticOrder", args))),
        };
        let primary_key = |s: &str| -> Vec<(u8, u32)> {
          s.to_lowercase()
            .chars()
            .map(|c| {
              let Some(alphabet) = &alphabet else {
                return (1, c as u32);
              };
              let base = || {
                crate::functions::string_ast::strip_diacritics(&c.to_string())
                  .chars()
                  .next()
                  .unwrap_or(c)
              };
              match alphabet.iter().position(|&a| a == c) {
                Some(i) => (1, i as u32),
                None => match alphabet.iter().position(|&a| a == base()) {
                  Some(i) => (1, i as u32),
                  None => (0, c as u32),
                },
              }
            })
            .collect()
        };
        let ord = primary_key(s1)
          .cmp(&primary_key(s2))
          .then_with(|| s1.to_lowercase().cmp(&s2.to_lowercase()))
          // (A lowercase letter comes before its capital.)
          .then_with(|| s2.cmp(s1));
        let result = match ord {
          std::cmp::Ordering::Less => 1,
          std::cmp::Ordering::Greater => -1,
          std::cmp::Ordering::Equal => 0,
        };
        return Some(Ok(Expr::Integer(result)));
      }
    }
    // BinaryDistance[u, v] — 0 if u == v, 1 otherwise
    "BinaryDistance" if args.len() == 2 => {
      let s1 = expr_to_string(&args[0]);
      let s2 = expr_to_string(&args[1]);
      return Some(Ok(Expr::Integer(i128::from(s1 != s2))));
    }
    // SquaresR[k, n] — number of representations of n as sum of k squares
    "SquaresR" if args.len() == 2 => {
      if let (Some(k), Some(n)) =
        (expr_to_i128(&args[0]), expr_to_i128(&args[1]))
      {
        if k < 0 {
          crate::emit_message(&format!(
            "SquaresR::pint: The value {k} for argument 1 must be a \
             non-negative integer."
          ));
          return Some(Ok(unevaluated(name, args)));
        }
        // Past the machine integers wolframscript's own recursion breaks
        // down; the call stays as it is.
        if i64::try_from(k).is_err() || i64::try_from(n).is_err() {
          return Some(Ok(unevaluated(name, args)));
        }
        return Some(
          squares_r(k as u64, n)
            .map(crate::functions::math_ast::bigint_to_expr),
        );
      }
    }
    // A truth value has no sides.
    "AddSides" | "SubtractSides" | "MultiplySides" | "DivideSides"
      if matches!(args.first(), Some(Expr::Identifier(t))
        if t == "True" || t == "False") =>
    {
      return Some(Ok(args[0].clone()));
    }
    "ApplySides" if matches!(args, [_, Expr::Identifier(t)] if t == "True" || t == "False") =>
    {
      return Some(Ok(args[1].clone()));
    }
    "AddSides" | "SubtractSides" | "MultiplySides" | "DivideSides"
      if let [relation, second] = args
        && let Some(message) = sides_refused(name, relation, second) =>
    {
      crate::emit_message(&message);
      return Some(Ok(unevaluated(name, args)));
    }
    // AddSides[rel, expr] — add expr to both sides of a relation
    "AddSides" if args.len() == 2 => {
      if let Some(result) = pair_sides(&args[0], &args[1], SideOp::Add) {
        return Some(evaluate_expr_to_expr(&result));
      }
      if let Some(result) = apply_to_sides(&args[0], &args[1], "Plus") {
        return Some(evaluate_expr_to_expr(&result));
      }
    }
    // SubtractSides[rel] — subtract the right-hand side from both sides,
    // giving `lhs - rhs OP 0` (valid for any relation).
    "SubtractSides" if args.len() == 1 => {
      if let Expr::Comparison { operands, .. } = &args[0]
        && operands.len() == 2
      {
        let neg = neg(operands[1].clone());
        if let Some(result) = apply_to_sides(&args[0], &neg, "Plus") {
          return Some(evaluate_expr_to_expr(&result));
        }
      }
    }
    // DivideSides[rel(, expr)(, GenerateConditions -> mode)] — divide both
    // sides by expr (by default the right-hand side of rel); see
    // `divide_sides`.
    "DivideSides"
      if !args.is_empty()
        && args.len() <= 3
        && (args.len() == 2 && !matches!(args[1], Expr::Rule { .. })
          || args.len() == 1
          || matches!(args.last(), Some(Expr::Rule { pattern, .. })
            if matches!(pattern.as_ref(), Expr::Identifier(o) if o == "GenerateConditions"))) =>
    {
      let (positional, mode) = match args.last() {
        Some(Expr::Rule { replacement, .. }) if args.len() > 1 => {
          (&args[..args.len() - 1], replacement.as_ref().clone())
        }
        _ => (args, Expr::Identifier("All".to_string())),
      };
      if positional.len() == 2
        && let Some(result) =
          pair_sides(&positional[0], &positional[1], SideOp::Divide)
      {
        return Some(evaluate_expr_to_expr(&result));
      }
      let divisor = match positional {
        [rel] => match rel {
          Expr::Comparison { operands, .. } if operands.len() == 2 => {
            operands[1].clone()
          }
          _ => return Some(Ok(unevaluated(name, args))),
        },
        [_, d] => d.clone(),
        _ => return Some(Ok(unevaluated(name, args))),
      };
      return Some(
        divide_sides(&positional[0], &divisor, &mode)
          .map(|r| r.unwrap_or_else(|| unevaluated(name, args))),
      );
    }
    // SubtractSides[rel, expr] — subtract expr from both sides
    "SubtractSides" if args.len() == 2 => {
      if let Some(result) = pair_sides(&args[0], &args[1], SideOp::Subtract) {
        return Some(evaluate_expr_to_expr(&result));
      }
      let neg = neg(args[1].clone());
      if let Some(result) = apply_to_sides(&args[0], &neg, "Plus") {
        return Some(evaluate_expr_to_expr(&result));
      }
    }
    // MultiplySides / DivideSides [rel, expr, Assumptions -> cond]: the
    // assumptions decide the sign of expr, so an inequality is reversed for
    // a negative expr and an equation needs no `expr != 0` guard.
    "MultiplySides" | "DivideSides"
      if args.len() == 3
        && let Some((Expr::Identifier(o), assumptions, _)) =
          crate::functions::expr_form::rule_parts(&args[2])
        && o == "Assumptions" =>
    {
      let factor = &args[1];
      let holds = |op: ComparisonOp| {
        let test = Expr::Comparison {
          operands: vec![factor.clone(), Expr::Integer(0)],
          operators: vec![op],
        };
        matches!(
          evaluate_expr_to_expr(&call(
            "Refine",
            vec![test, assumptions.clone()]
          )),
          Ok(Expr::Identifier(ref t)) if t == "True"
        )
      };
      let negative = if holds(ComparisonOp::Greater) {
        false
      } else if holds(ComparisonOp::Less) {
        true
      } else {
        return Some(Ok(unevaluated(name, args)));
      };
      let multiplier = if name == "DivideSides" {
        pow(factor.clone(), Expr::Integer(-1))
      } else {
        factor.clone()
      };
      let scaled = apply_to_sides(&args[0], &multiplier, "Times")?;
      return Some(evaluate_expr_to_expr(&if negative {
        reverse_inequality(scaled)
      } else {
        scaled
      }));
    }
    // MultiplySides[rel, expr] — multiply both sides by expr
    "MultiplySides" if args.len() == 2 => {
      if let Some(result) = pair_sides(&args[0], &args[1], SideOp::Multiply) {
        return Some(evaluate_expr_to_expr(&result));
      }
      // Multiplying an equation by 0 collapses it; Wolfram errors, so keep it
      // unevaluated rather than emitting 0 == 0.
      if is_zero_literal(&args[1]) {
        return None;
      }
      if let Some(result) = apply_to_sides(&args[0], &args[1], "Times")
        && let Ok(scaled) =
          evaluate_expr_to_expr(&reverse_if_negative(result, &args[1]))
      {
        return Some(guard_equation_scale(&args[0], &args[1], scaled));
      }
    }
    // ApplySides[f, rel] — apply function f to both sides of a relation,
    // and to those of each relation in a logical combination of them.
    "ApplySides" if args.len() == 2 => {
      if let Some(result) = apply_sides(&args[0], &args[1]) {
        return Some(evaluate_expr_to_expr(&result));
      }
    }
    "DMSString" if args.len() == 1 || args.len() == 2 => {
      return Some(crate::functions::geo_math::dms_string_ast(args));
    }
    // FromDMS[{d, m, s}] — convert degrees/minutes/seconds to decimal degrees
    "FromDMS" if args.len() == 1 => {
      match &args[0] {
        // Only {d}, {d, m} or {d, m, s} of numeric quantities is read.
        Expr::List(parts)
          if parts.is_empty()
            || parts.len() > 3
            || !parts
              .iter()
              .all(crate::functions::predicate_ast::is_numeric_q) =>
        {
          crate::emit_message(&crate::syntax::format_message_with_expr(
            "FromDMS::dms: ",
            &args[0],
            " cannot be interpreted as a degree-minute-second list \
             specification.",
          ));
          return Some(Ok(unevaluated("FromDMS", args)));
        }
        Expr::List(parts) => {
          // {d}, {d, m}, or {d, m, s}
          let d = parts.first().cloned().unwrap_or(Expr::Integer(0));
          let m = parts.get(1).cloned().unwrap_or(Expr::Integer(0));
          let s = parts.get(2).cloned().unwrap_or(Expr::Integer(0));
          // result = d + m/60 + s/3600
          let factor = |d: i128| {
            call("Rational", vec![Expr::Integer(1), Expr::Integer(d)])
          };
          let scale = |e: Expr, d: i128| times(vec![e, factor(d)]);
          let result = plus(vec![d, scale(m, 60), scale(s, 3600)]);
          return Some(evaluate_expr_to_expr(&result));
        }
        // FromDMS[n] where n is just degrees, a numeric constant included.
        other if crate::functions::predicate_ast::is_numeric_q(other) => {
          return Some(Ok(args[0].clone()));
        }
        // `FromDMS["30°15'50\""]`, `FromDMS["30d15m50s"]`.
        Expr::String(s) => {
          if let Some(degrees) =
            crate::functions::geo_math::dms_string_degrees(s)
          {
            return Some(Ok(degrees));
          }
          crate::emit_message(&format!(
            "FromDMS::str: {s} cannot be interpreted as a degree-minute-second \
             string specification."
          ));
          return Some(Ok(unevaluated("FromDMS", args)));
        }
        // A pattern may still become an angle.
        other
          if crate::evaluator::pattern_matching::contains_pattern(other) => {}
        other => {
          crate::emit_message(&crate::syntax::format_message_with_expr(
            "FromDMS::ang: ",
            other,
            " cannot be interpreted as a degree-minute-second angle \
             specification.",
          ));
          return Some(Ok(unevaluated("FromDMS", args)));
        }
      }
    }
    "ArrayResample" if args.len() == 2 => {
      // ArrayResample[array, n] resamples *every* axis to n points, and
      // ArrayResample[array, {n1, n2, …}] gives each axis its own count.
      // A count that is not a positive integer names no array.
      let nodim = || {
        crate::emit_message(&crate::syntax::format_message_with_expr(
          "ArrayResample::nodim: Invalid dimension specification ",
          &args[1],
          ".",
        ));
        Some(Ok(unevaluated("ArrayResample", args)))
      };
      let positive = |e: &Expr| match e {
        Expr::Integer(n) if *n >= 1 => usize::try_from(*n).ok(),
        _ => None,
      };
      let Expr::List(_) = &args[0] else {
        return Some(Ok(unevaluated("ArrayResample", args)));
      };
      let rank = array_rank(&args[0]);
      let dims: Vec<usize> = match &args[1] {
        Expr::List(counts) => {
          let resolved: Option<Vec<usize>> =
            counts.iter().map(&positive).collect();
          match resolved {
            Some(dims) if dims.len() == rank => dims,
            Some(_) => return Some(Ok(unevaluated("ArrayResample", args))),
            None => return nodim(),
          }
        }
        other => match positive(other) {
          Some(n) => vec![n; rank],
          None => return nodim(),
        },
      };
      let mut lengths = Vec::with_capacity(rank);
      let mut level = &args[0];
      while let Expr::List(items) = level {
        lengths.push(items.len());
        let Some(first) = items.first() else { break };
        level = first;
      }
      if lengths.iter().chain(&dims).any(|&count| count < 2) {
        crate::emit_message(
          "ArrayResample::minpts: The \"Point\" scheme requires at least two \
           samples per dimension.",
        );
        return Some(Ok(unevaluated("ArrayResample", args)));
      }
      return Some(Ok(resample_array(&args[0], &dims)));
    }
    // PolynomialLCM[p1, p2, ...] — least common multiple of polynomials
    "PolynomialLCM" if args.len() >= 2 => {
      return Some(crate::functions::polynomial_ast::polynomial_lcm_ast(args));
    }
    // CoordinateBoundsArray[{{xmin,xmax},…}, spec, offsets] — grid of
    // coordinate tuples; spec is a step, per-dimension steps, or Into[n].
    "CoordinateBoundsArray" if !args.is_empty() && args.len() <= 4 => {
      return Some(crate::functions::math_ast::coordinate_bounds_array_ast(
        args,
      ));
    }
    // CoordinateBoundingBoxArray[{mins, maxs}, spec, offsets] — the same
    // grid written with the two corner points.
    "CoordinateBoundingBoxArray" if !args.is_empty() && args.len() <= 4 => {
      return Some(
        crate::functions::math_ast::coordinate_bounding_box_array_ast(args),
      );
    }
    // DiracComb[x…] — 0 when any argument is a definite non-integer (a
    // Rational, or a Real with a fractional part); everything else —
    // integers, integer-valued reals, symbols, even Pi — stays unevaluated,
    // exactly like wolframscript. A single list argument threads.
    "DiracComb" if !args.is_empty() => {
      fn definite_non_integer(e: &Expr) -> bool {
        match e {
          Expr::Real(v) => v.is_finite() && v.fract() != 0.0,
          Expr::FunctionCall { name, args }
            if name == "Rational" && args.len() == 2 =>
          {
            // Canonical rationals are already non-integer.
            true
          }
          Expr::UnaryOp {
            op: UnaryOperator::Minus,
            operand,
          } => definite_non_integer(operand),
          _ => false,
        }
      }
      if args.len() == 1
        && let Expr::List(items) = &args[0]
      {
        let threaded: Vec<Expr> = items
          .iter()
          .map(|item| {
            if definite_non_integer(item) {
              Expr::Integer(0)
            } else {
              call1("DiracComb", item.clone())
            }
          })
          .collect();
        return Some(Ok(Expr::List(threaded.into())));
      }
      if args.iter().any(definite_non_integer) {
        return Some(Ok(Expr::Integer(0)));
      }
      // The multivariate comb is the product of the univariate ones, once
      // a coordinate is a number (`DiracComb[x, y]` stays).
      if args.len() > 1
        && args
          .iter()
          .any(crate::functions::predicate_ast::is_numeric_q)
        && !args.iter().any(|a| {
          matches!(
            a,
            Expr::List(_) | Expr::Rule { .. } | Expr::RuleDelayed { .. }
          )
        })
      {
        return Some(crate::evaluator::evaluate_function_call_ast(
          "Times",
          &args
            .iter()
            .map(|a| call1("DiracComb", a.clone()))
            .collect::<Vec<_>>(),
        ));
      }
      // DiracComb is even in each argument: DiracComb[-x] is DiracComb[x].
      // (Machine reals are not rewritten; strip_negation skips them.)
      if args
        .iter()
        .any(|a| crate::functions::math_ast::strip_negation(a).is_some())
      {
        let positive: Vec<Expr> = args
          .iter()
          .map(|a| {
            crate::functions::math_ast::strip_negation(a)
              .unwrap_or_else(|| a.clone())
          })
          .collect();
        return Some(crate::evaluator::evaluate_function_call_ast(
          "DiracComb",
          &positive,
        ));
      }
      return Some(Ok(unevaluated("DiracComb", args)));
    }
    // ChampernowneNumber[] / ChampernowneNumber[b] — a numeric constant
    // that stays symbolic until numericized with N. Non-integer or < 2
    // numeric bases emit ::ibase; symbolic bases echo silently.
    "ChampernowneNumber" => {
      if args.len() <= 1
        && let Some(first) = args.first()
      {
        let valid = matches!(first, Expr::Integer(b) if *b >= 2);
        if !valid && crate::functions::predicate_ast::is_numeric_q(first) {
          crate::emit_message(&crate::syntax::format_message_with_expr(
            "ChampernowneNumber::ibase: Base ",
            first,
            " is not an integer greater than 1.",
          ));
        }
      }
      return Some(Ok(unevaluated("ChampernowneNumber", args)));
    }
    "CantorStaircase" if args.len() == 1 => {
      let value = cantor_staircase_ast(&args[0]);
      if crate::syntax::contains_inexact(&args[0]) {
        return Some(evaluate_expr_to_expr(&call1("N", value)));
      }
      return Some(Ok(value));
    }
    "Midpoint" if args.len() == 1 => {
      return Some(midpoint_ast(&args[0]));
    }
    "QFactorial" if args.len() == 2 => {
      return Some(qfactorial_ast(&args[0], &args[1]));
    }
    "QGamma" if args.len() == 2 => {
      return Some(qgamma_ast(&args[0], &args[1]));
    }
    _ => {}
  }
  None
}

/// The value `1` for a q-series (QGamma/QFactorial) that collapses to unity,
/// carried at the precision of `q`: an inexact (machine-real) `q` yields the
/// machine real `1.`, matching wolframscript's numeric contagion, whereas an
/// exact `q` (integer/rational/symbolic) yields the exact integer `1`.
fn q_one(q_expr: &Expr) -> Expr {
  if matches!(q_expr, Expr::Real(_)) {
    Expr::Real(1.0)
  } else {
    Expr::Integer(1)
  }
}

/// `QGamma[z, q]` (`factorial` false) or `QFactorial[z, q]` at `q = 0` or
/// `q = 1`, exact or machine. At 1 they are `Gamma[z]` and `z!`, exact even
/// for `q = 1.`; at 0 every factor is 1, so the value is 1 (`1.` with a
/// machine argument), but for the poles at the non-positive integers
/// (QGamma) or the negative ones (QFactorial). `None` for another `q`, or a
/// symbolic `z` at 0.
fn q_function_at_zero_or_one(
  z: &Expr,
  q: &Expr,
  factorial: bool,
) -> Option<Result<Expr, InterpreterError>> {
  let q_value = match q {
    Expr::Integer(v) => *v as f64,
    Expr::Real(v) => *v,
    _ => return None,
  };
  if q_value == 1.0 {
    let head = if factorial { "Factorial" } else { "Gamma" };
    return Some(crate::evaluator::evaluate_function_call_ast(
      head,
      std::slice::from_ref(z),
    ));
  }
  if q_value != 0.0 {
    return None;
  }
  let numeric = crate::functions::math_ast::try_eval_to_f64(z)
    .map(|v| (v, 0.0))
    .or_else(|| crate::functions::math_ast::try_extract_complex_f64(z));
  let (re, im) = numeric?;
  let pole = if factorial { -1.0 } else { 0.0 };
  if im == 0.0 && re.fract() == 0.0 && re <= pole {
    return Some(Ok(id_expr("ComplexInfinity")));
  }
  let inexact = matches!(q, Expr::Real(_))
    || crate::functions::math_ast::contains_inexact_real(z);
  Some(Ok(if inexact {
    Expr::Real(1.0)
  } else {
    Expr::Integer(1)
  }))
}

/// QGamma[z, q] — the q-gamma function. For a positive integer first argument
/// `n`, `QGamma[n, q] = QFactorial[n-1, q] = ∏_{i=1}^{n-1} [i]_q`. Non-positive
/// integers are poles (ComplexInfinity). With a numeric `q` the exact value is
/// returned; with a symbolic `q`, wolframscript only expands the product for
/// `n <= 3` (e.g. `QGamma[3, q]` → `1 + q`) and otherwise stays unevaluated.
/// Non-integer first arguments are left unevaluated.
fn qgamma_ast(z_expr: &Expr, q_expr: &Expr) -> Result<Expr, InterpreterError> {
  use crate::functions::math_ast::{expr_to_f64, expr_to_i128};

  let unevaluated = || Ok(call("QGamma", vec![z_expr.clone(), q_expr.clone()]));
  if let Some(value) = q_function_at_zero_or_one(z_expr, q_expr, false) {
    return value;
  }

  let Some(n) = expr_to_i128(z_expr) else {
    return match (expr_to_f64(z_expr), expr_to_f64(q_expr)) {
      (Some(z), Some(q))
        if q > 0.0
          && q != 1.0
          && z.fract() != 0.0
          && (crate::syntax::contains_inexact(z_expr)
            || crate::syntax::contains_inexact(q_expr)) =>
      {
        Ok(Expr::Real(qgamma_f64(z, q)))
      }
      _ => unevaluated(),
    };
  };
  if i64::try_from(n).is_err() {
    return unevaluated();
  }
  if n <= 0 {
    // Poles at the non-positive integers.
    return Ok(id_expr("ComplexInfinity"));
  }
  if n == 1 {
    // QGamma[1, q] = 1, but an inexact (machine-real) q yields an inexact 1.
    return Ok(q_one(q_expr));
  }

  // Numeric q: reuse the exact q-factorial of n-1.
  let q_is_numeric =
    expr_to_f64(q_expr).is_some() || expr_to_rational(q_expr).is_some();
  if q_is_numeric {
    return qfactorial_ast(&Expr::Integer(n - 1), q_expr);
  }

  // Symbolic q: match wolframscript, which only expands the product for n <= 3.
  if n > 3 {
    return unevaluated();
  }
  // Build ∏_{i=1}^{n-1} (1 + q + … + q^(i-1)) and evaluate it.
  let mut factors: Vec<Expr> = Vec::with_capacity((n - 1) as usize);
  for i in 1..n {
    let terms: Vec<Expr> = (0..i)
      .map(|j| match j {
        0 => Expr::Integer(1),
        1 => q_expr.clone(),
        _ => pow(q_expr.clone(), Expr::Integer(j)),
      })
      .collect();
    factors.push(plus(terms));
  }
  let product = times(factors);
  crate::evaluator::evaluate_expr_to_expr(&product)
}

/// `(1 - q)^(1 - z) (q; q)/(q^z; q)` for `0 < q < 1`, and from the value at
/// `1/q` beyond.
fn qgamma_f64(z: f64, q: f64) -> f64 {
  if q > 1.0 {
    return q.powf((z - 1.0) * (z - 2.0) / 2.0) * qgamma_f64(z, 1.0 / q);
  }
  let mut product = (1.0 - q).powf(1.0 - z);
  let (mut above, mut below) = (q, q.powf(z));
  while above.abs() > 1e-18 || below.abs() > 1e-18 {
    product *= (1.0 - above) / (1.0 - below);
    above *= q;
    below *= q;
  }
  product
}

/// Compute the Cantor staircase (devil's staircase) function.
/// For rational p/q in [0,1], computes the exact rational value.
/// Algorithm: Express x in base 3. If a digit 1 appears, replace it
/// and all subsequent digits with a single "1" in base 2.
/// Replace all 2s with 1s. Read the result in base 2.
fn cantor_staircase_ast(arg: &Expr) -> Expr {
  use crate::functions::math_ast::{expr_to_i128, try_eval_to_f64};

  // Handle exact integers
  if let Some(n) = expr_to_i128(arg) {
    if n <= 0 {
      return Expr::Integer(0);
    }
    return Expr::Integer(1);
  }

  // Handle rationals
  if let Some((num, den)) = expr_to_rational(arg) {
    if num <= 0 {
      return Expr::Integer(0);
    }
    if num >= den {
      return Expr::Integer(1);
    }
    // Compute cantor staircase for rational num/den in (0,1)
    return cantor_staircase_rational(num, den);
  }

  // Handle numeric values (Real)
  if let Some(x) = try_eval_to_f64(arg) {
    if x <= 0.0 {
      return Expr::Integer(0);
    }
    if x >= 1.0 {
      return Expr::Integer(1);
    }
    return Expr::Real(cantor_staircase_f64(x));
  }

  // Return unevaluated for symbolic arguments
  call1("CantorStaircase", arg.clone())
}

/// Compute cantor staircase for exact rational p/q where 0 < p/q < 1
fn cantor_staircase_rational(p: i128, q: i128) -> Expr {
  use std::collections::HashMap;

  // Use the ternary digit algorithm with cycle detection.
  // Generate ternary digits of p/q. For each digit:
  // - 0: binary digit 0
  // - 2: binary digit 1
  // - 1: output binary digit 1 and stop
  //
  // For repeating ternary expansions, we detect the cycle in remainders
  // and compute the repeating binary fraction as a geometric series.

  let mut result_num: i128 = 0;
  let mut result_den: i128 = 1;
  let mut current_p = p;
  let current_q = q;

  // Track remainders to detect cycles; map remainder -> (step_index, result_num, result_den)
  let mut seen: HashMap<i128, (usize, i128, i128)> = HashMap::new();

  for step in 0..256 {
    if let Some(&(cycle_start, cycle_num, cycle_den)) = seen.get(&current_p) {
      // We've entered a cycle. The repeating binary block is:
      // (result_num / result_den) - (cycle_num / cycle_den)
      // = (result_num * cycle_den - cycle_num * result_den) / (result_den * cycle_den)
      // This repeating block, as a geometric series with ratio 1/2^cycle_len:
      // total = prefix + repeating_block / (1 - 1/2^cycle_len)
      let cycle_len = step - cycle_start;
      // repeat block value = result_num/result_den - cycle_num/cycle_den
      let repeat_num = result_num * cycle_den - cycle_num * result_den;
      let repeat_den = result_den * cycle_den;
      // Total = prefix + block * pow2/(pow2-1)
      // = cycle_num/cycle_den + repeat_num/(repeat_den) * pow2/(pow2-1)
      let pow2 = 1i128 << cycle_len;
      let final_num =
        cycle_num * repeat_den * (pow2 - 1) + repeat_num * pow2 * cycle_den;
      let final_den = cycle_den * repeat_den * (pow2 - 1);
      return make_rational(final_num, final_den);
    }

    seen.insert(current_p, (step, result_num, result_den));

    // Multiply by 3 to get next ternary digit
    current_p *= 3;
    let digit = current_p / current_q;
    current_p %= current_q;

    result_den *= 2;

    match digit {
      0 => {
        result_num *= 2;
      }
      1 => {
        result_num = result_num * 2 + 1;
        return make_rational(result_num, result_den);
      }
      2 => {
        result_num = result_num * 2 + 1;
      }
      _ => {
        break;
      }
    }

    if current_p == 0 {
      return make_rational(result_num, result_den);
    }
  }

  // Fallback: use float
  Expr::Real(cantor_staircase_f64(p as f64 / q as f64))
}

/// Compute cantor staircase numerically for x in (0,1)
fn cantor_staircase_f64(x: f64) -> f64 {
  let mut result = 0.0;
  let mut power = 0.5;
  let mut current = x;

  for _ in 0..64 {
    current *= 3.0;
    if current >= 2.0 {
      result += power;
      current -= 2.0;
    } else if current >= 1.0 {
      result += power;
      return result;
    }
    power *= 0.5;
  }

  result
}

/// Midpoint[{p1, p2}] or Midpoint[Line[{p1, p2}]] - midpoint of two points
fn midpoint_ast(arg: &Expr) -> Result<Expr, InterpreterError> {
  // Extract the two points from {p1, p2} or Line[{p1, p2}]
  let points = match arg {
    Expr::List(items)
      if items.len() == 2
        && matches!(&items[0], Expr::List(_))
        && matches!(&items[1], Expr::List(_)) =>
    {
      items
    }
    Expr::FunctionCall { name, args } if name == "Line" && args.len() == 1 => {
      if let Expr::List(items) = &args[0] {
        if items.len() == 2 {
          items
        } else {
          return Ok(call1("Midpoint", arg.clone()));
        }
      } else {
        return Ok(call1("Midpoint", arg.clone()));
      }
    }
    _ => {
      return Ok(call1("Midpoint", arg.clone()));
    }
  };

  let p1 = &points[0];
  let p2 = &points[1];

  // (p1 + p2) / 2 - works for both scalar and vector points
  let sum = plus(vec![p1.clone(), p2.clone()]);
  let result = div2(sum, Expr::Integer(2));
  crate::evaluator::evaluate_expr_to_expr(&result)
}

/// QFactorial[n, q] - q-analog of the factorial
/// [n]_q! = [1]_q * [2]_q * ... * [n]_q where [k]_q = (1 - q^k) / (1 - q)
fn qfactorial_ast(
  n_expr: &Expr,
  q_expr: &Expr,
) -> Result<Expr, InterpreterError> {
  if let Some(value) = q_function_at_zero_or_one(n_expr, q_expr, true) {
    return value;
  }
  let n = match crate::functions::math_ast::expr_to_i128(n_expr) {
    Some(n) if n < 0 => return Ok(id_expr("ComplexInfinity")),
    // Past the machine integers it stays as it is.
    Some(n) if (0..=i64::MAX as i128).contains(&n) => n as usize,
    _ => {
      return Ok(call("QFactorial", vec![n_expr.clone(), q_expr.clone()]));
    }
  };

  if n == 0 || n == 1 {
    // [0]_q! = [1]_q! = 1, but an inexact (machine-real) q yields an inexact 1.
    return Ok(q_one(q_expr));
  }

  // When q is symbolic (not a numeric value), match wolframscript and keep
  // `QFactorial[n, q]` unevaluated rather than expanding to a rational
  // form. The rational form blows up combinatorially for Series and Plot.
  if crate::functions::math_ast::expr_to_f64(q_expr).is_none()
    && expr_to_rational(q_expr).is_none()
  {
    return Ok(call("QFactorial", vec![n_expr.clone(), q_expr.clone()]));
  }

  // n factors, the k-th of about k log2 |q| bits for an exact q.
  let q_bits = crate::functions::math_ast::expr_to_f64(q_expr)
    .map_or(1.0, |q| q.abs().log2().abs().max(1.0));
  crate::evaluator::reserve_memory(
    ((n as f64).powi(2) * q_bits / 16.0
      + (n as f64) * std::mem::size_of::<Expr>() as f64)
      .min(1e30) as u128,
  )?;

  // Compute product of [k]_q for k = 1 to n
  let mut factors = Vec::new();
  for k in 1..=n {
    // [k]_q = (1 - q^k) / (1 - q)
    let q_k = pow2(q_expr.clone(), Expr::Integer(k as i128));
    let numerator = minus2(Expr::Integer(1), q_k);
    let denominator = minus2(Expr::Integer(1), q_expr.clone());
    let factor = div2(numerator, denominator);
    factors.push(factor);
  }

  let product = times(factors);

  crate::evaluator::evaluate_expr_to_expr(&product)
}

/// Find minimum linear recurrence coefficients {c1, c2, ..., cd} such that
/// a[n] = c1*a[n-1] + c2*a[n-2] + ... + cd*a[n-d] for all valid n.
fn find_linear_recurrence_impl(seq: &[Expr]) -> Expr {
  // Convert sequence to rationals
  let mut rats: Vec<(i128, i128)> = Vec::new();
  for e in seq {
    let ev =
      crate::evaluator::evaluate_expr_to_expr(e).unwrap_or_else(|_| e.clone());
    match expr_to_rational(&ev) {
      Some(r) => rats.push(r),
      None => {
        return call1("FindLinearRecurrence", Expr::List(seq.to_vec().into()));
      }
    }
  }

  let n = rats.len();
  // Try recurrence orders from 1 up to n/2
  for d in 1..=n / 2 {
    // Check if recurrence of order d works for all positions d..n-1
    // Build system: for each i in d..n: a[i] = c1*a[i-1] + c2*a[i-2] + ... + cd*a[i-d]
    // We need at least d equations to solve for d unknowns.
    // One more term than unknowns has to confirm a recurrence of a higher
    // order.
    if n < 2 * d || (d > 1 && n == 2 * d) {
      continue;
    }

    // Solve the system using the first d equations, then verify the rest
    // Use Cramer's rule / Gaussian elimination with rationals
    let mut matrix: Vec<Vec<(i128, i128)>> = Vec::new();
    let mut rhs: Vec<(i128, i128)> = Vec::new();

    for i in d..(2 * d).min(n) {
      let mut row = Vec::new();
      for j in 1..=d {
        row.push(rats[i - j]);
      }
      matrix.push(row);
      rhs.push(rats[i]);
    }

    // Gaussian elimination
    if let Some(coeffs) = solve_rational_system(&mut matrix, &mut rhs) {
      // Verify against remaining elements
      let mut valid = true;
      for i in (2 * d).min(n)..n {
        let mut sum = (0i128, 1i128);
        for (j, c) in coeffs.iter().enumerate() {
          let term = rat_mul(*c, rats[i - 1 - j]);
          sum = rat_add(sum, term);
        }
        if sum != rats[i] {
          valid = false;
          break;
        }
      }
      if valid {
        let result: Vec<Expr> = coeffs
          .iter()
          .map(|&(num, den)| make_rational(num, den))
          .collect();
        return Expr::List(result.into());
      }
    }
  }

  // No recurrence found
  call1("FindLinearRecurrence", Expr::List(seq.to_vec().into()))
}

fn rat_add(a: (i128, i128), b: (i128, i128)) -> (i128, i128) {
  rat_reduce(a.0 * b.1 + b.0 * a.1, a.1 * b.1)
}

fn rat_mul(a: (i128, i128), b: (i128, i128)) -> (i128, i128) {
  rat_reduce(a.0 * b.0, a.1 * b.1)
}

fn rat_sub(a: (i128, i128), b: (i128, i128)) -> (i128, i128) {
  rat_reduce(a.0 * b.1 - b.0 * a.1, a.1 * b.1)
}

fn rat_div(a: (i128, i128), b: (i128, i128)) -> (i128, i128) {
  if b.0 < 0 {
    rat_mul(a, (-b.1, -b.0))
  } else {
    rat_mul(a, (b.1, b.0))
  }
}

fn solve_rational_system(
  matrix: &mut [Vec<(i128, i128)>],
  rhs: &mut [(i128, i128)],
) -> Option<Vec<(i128, i128)>> {
  let n = matrix.len();
  if n == 0 {
    return Some(vec![]);
  }

  // Forward elimination
  for col in 0..n {
    // Find pivot
    let pivot_row = (col..n).find(|&r| matrix[r][col].0 != 0)?;
    if pivot_row != col {
      matrix.swap(col, pivot_row);
      rhs.swap(col, pivot_row);
    }

    let pivot = matrix[col][col];
    for row in (col + 1)..n {
      if matrix[row][col].0 == 0 {
        continue;
      }
      let factor = rat_div(matrix[row][col], pivot);
      for c in col..n {
        let sub = rat_mul(factor, matrix[col][c]);
        matrix[row][c] = rat_sub(matrix[row][c], sub);
      }
      let sub = rat_mul(factor, rhs[col]);
      rhs[row] = rat_sub(rhs[row], sub);
    }
  }

  // Back substitution
  let mut solution = vec![(0i128, 1i128); n];
  for i in (0..n).rev() {
    let mut val = rhs[i];
    for j in (i + 1)..n {
      let sub = rat_mul(matrix[i][j], solution[j]);
      val = rat_sub(val, sub);
    }
    if matrix[i][i].0 == 0 {
      return None;
    }
    solution[i] = rat_div(val, matrix[i][i]);
  }

  Some(solution)
}

/// Substitute each variable named in `vars` with `Re[v] + I*Im[v]` so that
/// the subsequent ComplexExpand pass treats it as complex-valued.
/// True iff `expr` contains any identifier in `vars` anywhere.
fn contains_any_var(expr: &Expr, vars: &[String]) -> bool {
  match expr {
    Expr::Identifier(n) => vars.iter().any(|v| v == n),
    Expr::FunctionCall { args, .. } => {
      args.iter().any(|a| contains_any_var(a, vars))
    }
    Expr::BinaryOp { left, right, .. } => {
      contains_any_var(left, vars) || contains_any_var(right, vars)
    }
    Expr::UnaryOp { operand, .. } => contains_any_var(operand, vars),
    Expr::List(items) => items.iter().any(|a| contains_any_var(a, vars)),
    _ => false,
  }
}

fn substitute_complex_vars(expr: &Expr, vars: &[String]) -> Expr {
  match expr {
    Expr::Identifier(name) if vars.iter().any(|v| v == name) => plus2(
      call1("Re", Expr::Identifier(name.clone())),
      times2(id_expr("I"), call1("Im", Expr::Identifier(name.clone()))),
    ),
    // `Re[z]`, `Im[z]`, `Arg[z]` for a complex-vars `z` are
    // primitives Wolfram emits as-is. `Arg[anything-with-z]` is also
    // left alone — Wolfram has no closed-form expansion for `Arg`.
    // For non-bare `Re`/`Im` arguments (e.g. `Re[2 z]`, `Re[z^2]`)
    // fall through to the usual substitution so the linear /
    // polynomial form gets expanded.
    Expr::FunctionCall { name, args }
      if matches!(name.as_str(), "Re" | "Im")
        && args.len() == 1
        && matches!(&args[0], Expr::Identifier(n) if vars.iter().any(|v| v == n)) =>
    {
      expr.clone()
    }
    Expr::FunctionCall { name, args }
      if name == "Arg"
        && args.len() == 1
        && contains_any_var(&args[0], vars) =>
    {
      expr.clone()
    }
    Expr::FunctionCall { name, args } => Expr::FunctionCall {
      name: name.clone(),
      args: args
        .iter()
        .map(|a| substitute_complex_vars(a, vars))
        .collect(),
    },
    Expr::BinaryOp { op, left, right } => binop(
      *op,
      substitute_complex_vars(left, vars),
      substitute_complex_vars(right, vars),
    ),
    Expr::UnaryOp { op, operand } => Expr::UnaryOp {
      op: *op,
      operand: Box::new(substitute_complex_vars(operand, vars)),
    },
    Expr::List(items) => Expr::List(
      items
        .iter()
        .map(|a| substitute_complex_vars(a, vars))
        .collect(),
    ),
    _ => expr.clone(),
  }
}

thread_local! {
  /// The variables that the running `ComplexExpand[expr, vars]` takes to be
  /// complex.
  static COMPLEX_VARIABLES: std::cell::RefCell<Vec<String>> =
    const { std::cell::RefCell::new(Vec::new()) };
}

/// ComplexExpand[expr] — expand complex-valued functions assuming all
/// variables are real. E.g. Sin[x + I*y] → Sin[x]*Cosh[y] + I*Cos[x]*Sinh[y].
/// A number that no amount of digits gives (`Round[Sin[1, 2]]`) is reported
/// with `::meprec`.
fn report_undecided_rounding(name: &str, args: &[Expr], result: &Expr) {
  // (Only calls with a wrong number of arguments are such numbers.)
  fn miscounted(e: &Expr) -> bool {
    matches!(e, Expr::FunctionCall { name, args }
    if !crate::evaluator::dispatch::arg_count::takes_arg_count(
        name,
        args.len(),
      ))
      || crate::syntax::any_child(e, miscounted)
  }
  if !matches!(result, Expr::FunctionCall { name: head, .. } if head == name)
    || !miscounted(&args[0])
    || !args
      .iter()
      .all(crate::functions::predicate_ast::is_numeric_q)
  {
    return;
  }
  let shown = match args {
    [x, unit] => crate::quietly(|| {
      crate::evaluator::evaluate_expr_to_expr(&div2(x.clone(), unit.clone()))
    })
    .unwrap_or_else(|_| x.clone()),
    _ => args[0].clone(),
  };
  let head = if name == "FractionalPart" {
    "IntegerPart"
  } else {
    name
  };
  crate::emit_message(&crate::syntax::format_message_slots(
    &format!(
      "{head}::meprec: Internal precision limit $MaxExtraPrecision = 50. \
       reached while evaluating {{}}."
    ),
    &[&call1(head, shown)],
  ));
}

fn complex_expand_ast(expr: &Expr) -> Expr {
  // Re-evaluate so arithmetic left by the generic Plus/Times recursion folds
  // (e.g. the `-0` from Re[a + b I] = -Im[b] + Re[a] → -0 + a).
  let folded = ce_simplify(complex_expand_recursive(expr));
  // Distribute products and integer powers of sums, matching wolframscript:
  // ComplexExpand[(x+1)^2] = 1 + 2 x + x^2, and hence
  // ComplexExpand[Abs[x+1]^2] = 1 + 2 x + x^2 (via Abs[x+1] = Sqrt[(x+1)^2]).
  let expand = |e: &Expr| {
    crate::evaluator::evaluate_function_call_ast(
      "Expand",
      std::slice::from_ref(e),
    )
    .unwrap_or_else(|_| e.clone())
  };
  let expanded = expand(&folded);
  // The result reads `re + I*(im)`, the imaginary terms gathered under one
  // factor of I: ComplexExpand[(x + I)^3] is -3 x + x^3 + I (-1 + 3 x^2).
  if let Some((re, im)) = split_real_imag(&expanded)
    && !matches!(im, Expr::Integer(0))
    && !contains_explicit_i(&re)
    && !contains_explicit_i(&im)
  {
    let (re, im) = (expand(&re), expand(&im));
    let regrouped = plus2(re, times2(id_expr("I"), im));
    if let Ok(e) = crate::evaluator::evaluate_expr_to_expr(&regrouped) {
      return e;
    }
  }
  expanded
}

/// Like `complex_expand_ast` but additionally distributes products via
/// Expand, used by the 2-arg form `ComplexExpand[expr, vars]` so the
/// polynomial result is a single distributed Plus chain.
fn complex_expand_with_expand(expr: &Expr) -> Expr {
  let expanded = ce_simplify(complex_expand_recursive(expr));
  let distributed = crate::evaluator::evaluate_function_call_ast(
    "Expand",
    std::slice::from_ref(&expanded),
  )
  .unwrap_or(expanded);
  // Distribute Log over positive multipliers and `Sqrt`:
  //   Log[positive_real * X] → Log[positive_real] + Log[X]
  //   Log[Sqrt[Y]] → Log[Y]/2
  // Matches wolframscript's `ComplexExpand[Abs[positive_const * z], …]`
  // shape (`Log[2] + Log[Re[z]^2 + Im[z]^2]/2`).
  let log_split = expand_log_in_complex_expand(&distributed);
  // Group terms by I-factor: re-emit as `<real> + I*<imag>` so the
  // imaginary contributions appear under a single `I*(…)` umbrella,
  // matching wolframscript's `ComplexExpand[…, vars]` shape.
  group_imag_terms(&log_split)
}

/// True when `e` is the rational `1/2` in any of the shapes our parser
/// or evaluator produces (`Rational[1, 2]`, `Divide(1, 2)`, `Real(0.5)`).
fn is_one_half(e: &Expr) -> bool {
  match e {
    Expr::FunctionCall { name, args }
      if name == "Rational" && args.len() == 2 =>
    {
      matches!((&args[0], &args[1]), (Expr::Integer(1), Expr::Integer(2)))
    }
    Expr::BinaryOp {
      op: BinaryOperator::Divide,
      left,
      right,
    } => {
      matches!(
        (left.as_ref(), right.as_ref()),
        (Expr::Integer(1), Expr::Integer(2))
      )
    }
    Expr::Real(v) => (*v - 0.5).abs() < 1e-15,
    _ => false,
  }
}

/// Walks the expanded ComplexExpand result and applies two Log
/// rewrites Wolfram emits in this context:
///   Log[Times[positive_const, …]] → Log[positive_const] + Log[Times[…]]
///   Log[Sqrt[X]] → Log[X]/2
fn expand_log_in_complex_expand(expr: &Expr) -> Expr {
  match expr {
    Expr::FunctionCall { name, args } if name == "Log" && args.len() == 1 => {
      let inner = expand_log_in_complex_expand(&args[0]);
      // Log[Sqrt[X]] → Log[X] / 2 (also catches the canonical
      // `Power[X, Rational[1, 2]]` shape Wolfram emits internally).
      let sqrt_arg: Option<&Expr> = match &inner {
        Expr::FunctionCall {
          name: sn,
          args: sargs,
        } if sn == "Sqrt" && sargs.len() == 1 => Some(&sargs[0]),
        Expr::FunctionCall {
          name: pn,
          args: pargs,
        } if pn == "Power" && pargs.len() == 2 && is_one_half(&pargs[1]) => {
          Some(&pargs[0])
        }
        Expr::BinaryOp {
          op: BinaryOperator::Power,
          left,
          right,
        } if is_one_half(right) => Some(left.as_ref()),
        _ => None,
      };
      if let Some(x) = sqrt_arg {
        let log_x = call1("Log", x.clone());
        return ce_simplify(div2(log_x, Expr::Integer(2)));
      }
      // Log[Times[positive_const, …]] → Log[positive_const] + Log[Times[…]]
      if let Expr::FunctionCall {
        name: tn,
        args: tfactors,
      } = &inner
        && tn == "Times"
      {
        let mut pos_const_factors: Vec<Expr> = Vec::new();
        let mut other_factors: Vec<Expr> = Vec::new();
        for f in tfactors {
          let is_positive_const = match f {
            Expr::Integer(n) => *n > 0,
            Expr::Real(v) => *v > 0.0,
            Expr::FunctionCall { name: rn, args: ra }
              if rn == "Rational" && ra.len() == 2 =>
            {
              matches!(&ra[0], Expr::Integer(n) if *n > 0)
                && matches!(&ra[1], Expr::Integer(d) if *d > 0)
            }
            _ => false,
          };
          if is_positive_const {
            pos_const_factors.push(f.clone());
          } else {
            other_factors.push(f.clone());
          }
        }
        if !pos_const_factors.is_empty() && !other_factors.is_empty() {
          let pos_const = if pos_const_factors.len() == 1 {
            pos_const_factors.remove(0)
          } else {
            times(pos_const_factors)
          };
          let rest = if other_factors.len() == 1 {
            other_factors.remove(0)
          } else {
            times(other_factors)
          };
          let log_pos = call1("Log", pos_const);
          let log_rest = expand_log_in_complex_expand(&call1("Log", rest));
          return ce_simplify(plus2(log_pos, log_rest));
        }
      }
      call1("Log", inner)
    }
    Expr::FunctionCall { name, args } => Expr::FunctionCall {
      name: name.clone(),
      args: args.iter().map(expand_log_in_complex_expand).collect(),
    },
    Expr::BinaryOp { op, left, right } => binop(
      *op,
      expand_log_in_complex_expand(left),
      expand_log_in_complex_expand(right),
    ),
    Expr::UnaryOp { op, operand } => Expr::UnaryOp {
      op: *op,
      operand: Box::new(expand_log_in_complex_expand(operand)),
    },
    Expr::List(items) => {
      Expr::List(items.iter().map(expand_log_in_complex_expand).collect())
    }
    _ => expr.clone(),
  }
}

/// If `expr` is a Plus chain whose terms each have at most one explicit
/// `I` (or `Complex[0,k]`) factor, regroup as `real_sum + I*imag_sum`.
/// Terms without an `I` factor are taken as fully real; terms with one
/// have that factor stripped and the remainder added to the imag bucket.
fn group_imag_terms(expr: &Expr) -> Expr {
  let terms: Vec<Expr> = match expr {
    Expr::FunctionCall { name, args } if name == "Plus" => args.to_vec(),
    Expr::BinaryOp {
      op: BinaryOperator::Plus,
      left,
      right,
    } => vec![*left.clone(), *right.clone()],
    _ => return expr.clone(),
  };
  let mut real_parts: Vec<Expr> = Vec::new();
  let mut imag_parts: Vec<Expr> = Vec::new();
  let mut first_imag_pos: Option<usize> = None;
  for t in &terms {
    if !contains_explicit_i(t) {
      real_parts.push(t.clone());
      continue;
    }
    if let Some(stripped) = strip_one_i_factor(t) {
      if first_imag_pos.is_none() {
        first_imag_pos = Some(real_parts.len());
      }
      imag_parts.push(stripped);
    } else {
      // Term has multiple I factors (or I in a non-multiplicative
      // position); we can't safely group it. Bail.
      return expr.clone();
    }
  }
  let imag = match imag_parts.len() {
    0 => Expr::Integer(0),
    1 => imag_parts.remove(0),
    _ => crate::evaluator::evaluate_function_call_ast("Plus", &imag_parts)
      .unwrap_or(plus(imag_parts)),
  };
  if is_expr_zero(&imag) {
    return match real_parts.len() {
      0 => Expr::Integer(0),
      1 => real_parts.remove(0),
      _ => crate::evaluator::evaluate_function_call_ast("Plus", &real_parts)
        .unwrap_or(plus(real_parts)),
    };
  }
  let i_term = if matches!(imag, Expr::Integer(1)) {
    id_expr("I")
  } else {
    times(vec![id_expr("I"), imag])
  };
  if real_parts.is_empty() {
    return crate::evaluator::evaluate_expr_to_expr(&i_term).unwrap_or(i_term);
  }
  // Insert the `I*<imag>` umbrella at the position the first imag
  // term occupied in the original Plus, so the umbrella lands in the
  // same slot wolframscript prints. Skip the final evaluate pass so
  // the canonical Plus sort doesn't bury the umbrella back at the
  // start.
  let mut combined_args: Vec<Expr> = Vec::with_capacity(real_parts.len() + 1);
  let insert_at = first_imag_pos
    .unwrap_or(real_parts.len())
    .min(real_parts.len());
  combined_args.extend(real_parts.drain(..insert_at));
  combined_args.push(i_term);
  combined_args.extend(real_parts);
  if combined_args.len() == 1 {
    return combined_args.remove(0);
  }
  plus(combined_args)
}

fn is_expr_zero(e: &Expr) -> bool {
  matches!(e, Expr::Integer(0)) || matches!(e, Expr::Real(v) if *v == 0.0)
}

/// Strip a single multiplicative `I` factor (or fold a `Complex[0, k]`
/// into `k`) from a term, returning the remaining "real" coefficient.
/// Returns None when more than one `I` factor is present, or the `I`
/// is buried inside a head like `Sin[I*x]` where it can't be peeled
/// off as a top-level multiplier.
fn strip_one_i_factor(t: &Expr) -> Option<Expr> {
  fn collect_factors(e: &Expr) -> Vec<Expr> {
    match e {
      Expr::FunctionCall { name, args } if name == "Times" => {
        args.iter().flat_map(collect_factors).collect()
      }
      Expr::BinaryOp {
        op: BinaryOperator::Times,
        left,
        right,
      } => {
        let mut v = collect_factors(left);
        v.extend(collect_factors(right));
        v
      }
      Expr::UnaryOp {
        op: UnaryOperator::Minus,
        operand,
      } => {
        // `-X` is `(-1) * X` — push the sign into the factor list so
        // strip_one_i_factor can drop the I and keep the leading −1.
        let mut v = vec![Expr::Integer(-1)];
        v.extend(collect_factors(operand));
        v
      }
      _ => vec![e.clone()],
    }
  }
  let factors = collect_factors(t);
  let mut i_seen = false;
  let mut new_factors: Vec<Expr> = Vec::new();
  for f in factors {
    let is_i = matches!(&f, Expr::Identifier(s) if s == "I");
    let is_complex_imag = if let Expr::FunctionCall { name, args } = &f
      && name == "Complex"
      && args.len() == 2
      && is_expr_zero(&args[0])
      && !is_expr_zero(&args[1])
    {
      true
    } else {
      false
    };
    if is_i || is_complex_imag {
      if i_seen {
        return None;
      }
      i_seen = true;
      // Complex[0, k] contributes its imaginary scalar `k` to the rest.
      if is_complex_imag
        && let Expr::FunctionCall { args: cargs, .. } = &f
        && cargs.len() == 2
        && !matches!(&cargs[1], Expr::Integer(1))
      {
        new_factors.push(cargs[1].clone());
      }
    } else if contains_explicit_i(&f) {
      // Nested `I` inside a non-Times head means we can't cleanly peel
      // it off, e.g. `Sin[I*x]`.
      return None;
    } else {
      new_factors.push(f);
    }
  }
  if !i_seen {
    return None;
  }
  Some(match new_factors.len() {
    0 => Expr::Integer(1),
    1 => new_factors.remove(0),
    _ => crate::evaluator::evaluate_function_call_ast("Times", &new_factors)
      .unwrap_or(times(new_factors)),
  })
}

/// Recursively checks whether an expression contains an explicit `I` or
/// `Complex[0, k]` factor anywhere — used to decide whether
/// `group_imag_terms` should attempt a real/imag split on this term or
/// classify it as already fully real.
fn contains_explicit_i(e: &Expr) -> bool {
  match e {
    Expr::Identifier(s) => s == "I",
    Expr::FunctionCall { name, args }
      if name == "Complex" && args.len() == 2 =>
    {
      // Complex[a, 0] is real; Complex[a, b] with b≠0 carries an
      // imaginary component.
      !is_expr_zero(&args[1])
    }
    // Real-valued whatever their argument.
    Expr::FunctionCall { name, args }
      if args.len() == 1
        && matches!(name.as_str(), "Arg" | "Abs" | "Re" | "Im") =>
    {
      false
    }
    Expr::FunctionCall { args, .. } => args.iter().any(contains_explicit_i),
    Expr::BinaryOp { left, right, .. } => {
      contains_explicit_i(left) || contains_explicit_i(right)
    }
    Expr::UnaryOp { operand, .. } => contains_explicit_i(operand),
    Expr::List(items) => items.iter().any(contains_explicit_i),
    _ => false,
  }
}

fn ce_simplify(e: Expr) -> Expr {
  crate::evaluator::evaluate_expr_to_expr(&e)
    .unwrap_or_else(|_| crate::functions::simplify(e))
}

/// Split an expression into real and imaginary parts assuming all symbols are real.
/// Returns (real_part, imag_part) such that expr = real + I*imag.
fn split_real_imag(expr: &Expr) -> Option<(Expr, Expr)> {
  match expr {
    // a + I*b
    Expr::BinaryOp {
      op: BinaryOperator::Plus,
      left,
      right,
    } => {
      let (lr, li) = split_real_imag(left)?;
      let (rr, ri) = split_real_imag(right)?;
      Some((ce_simplify(plus2(lr, rr)), ce_simplify(plus2(li, ri))))
    }
    // a - b
    Expr::BinaryOp {
      op: BinaryOperator::Minus,
      left,
      right,
    } => {
      let (lr, li) = split_real_imag(left)?;
      let (rr, ri) = split_real_imag(right)?;
      Some((ce_simplify(minus2(lr, rr)), ce_simplify(minus2(li, ri))))
    }
    // c * expr — split each side and combine via complex multiplication.
    Expr::BinaryOp {
      op: BinaryOperator::Times,
      left,
      right,
    } => {
      let (lr, li) = split_real_imag(left)?;
      let (rr, ri) = split_real_imag(right)?;
      // (lr + li i) * (rr + ri i) = (lr*rr - li*ri) + (lr*ri + li*rr) i
      Some((
        ce_simplify(minus2(
          times2(lr.clone(), rr.clone()),
          times2(li.clone(), ri.clone()),
        )),
        ce_simplify(plus2(times2(lr, ri), times2(li, rr))),
      ))
    }
    // I itself
    Expr::Identifier(s) if s == "I" => {
      Some((Expr::Integer(0), Expr::Integer(1)))
    }
    // FunctionCall Times[...] — fold each arg as a complex split and combine.
    Expr::FunctionCall { name, args } if name == "Times" => {
      if args.is_empty() {
        return None;
      }
      let (mut acc_re, mut acc_im) = split_term_real_imag(&args[0]);
      for arg in &args[1..] {
        let (rr, ri) = split_term_real_imag(arg);
        // (acc_re + acc_im*I) * (rr + ri*I)
        let new_re = ce_simplify(minus2(
          times2(acc_re.clone(), rr.clone()),
          times2(acc_im.clone(), ri.clone()),
        ));
        let new_im =
          ce_simplify(plus2(times2(acc_re.clone(), ri), times2(acc_im, rr)));
        acc_re = new_re;
        acc_im = new_im;
      }
      Some((acc_re, acc_im))
    }
    // FunctionCall Plus[...] with I terms
    Expr::FunctionCall { name, args } if name == "Plus" => {
      let mut real_parts = Vec::new();
      let mut imag_parts = Vec::new();
      for arg in args {
        let (r, i) = split_term_real_imag(arg);
        real_parts.push(r);
        imag_parts.push(i);
      }
      let real = if real_parts.len() == 1 {
        real_parts.remove(0)
      } else {
        plus(real_parts)
      };
      let imag = if imag_parts.len() == 1 {
        imag_parts.remove(0)
      } else {
        plus(imag_parts)
      };
      Some((ce_simplify(real), ce_simplify(imag)))
    }
    // Power[base, n] where n is a non-negative integer and base splits
    // into a + b*I. Expand via the binomial theorem so the polynomial
    // case (a + b*I)^n contributes to both real and imag parts.
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      left,
      right,
    } => power_split_real_imag(left, right),
    Expr::FunctionCall { name, args } if name == "Power" && args.len() == 2 => {
      power_split_real_imag(&args[0], &args[1])
    }
    // Abs[v] is real-valued, but under ComplexExpand it rewrites to
    // Sqrt[Re[v]^2 + Im[v]^2] (e.g. Sqrt[x^2] for real x). Carry that form
    // so nested uses like Re[Abs[x]^2] reduce to x^2 rather than Abs[x]^2.
    Expr::FunctionCall { name, .. } if name == "Abs" => {
      Some((complex_expand_recursive(expr), Expr::Integer(0)))
    }
    // Re[v] / Im[v] / Arg[v]: treat as real.
    Expr::FunctionCall { name, .. }
      if matches!(name.as_str(), "Re" | "Im" | "Arg") =>
    {
      Some((expr.clone(), Expr::Integer(0)))
    }
    // -(a + b*I) = -a - b*I
    Expr::UnaryOp {
      op: UnaryOperator::Minus,
      operand,
    } => {
      let (r, i) = split_real_imag(operand)?;
      let neg = |e: Expr| ce_simplify(times2(Expr::Integer(-1), e));
      Some((neg(r), neg(i)))
    }
    // (a + b*I) / (c + d*I). For a real denominator this is just
    // (a/c) + (b/c)*I; a complex denominator uses (n * Conjugate[d])/|d|^2.
    Expr::BinaryOp {
      op: BinaryOperator::Divide,
      left,
      right,
    } => {
      let (nr, ni) = split_real_imag(left)?;
      let (dr, di) = split_real_imag(right)?;
      let div = |a: Expr, b: Expr| ce_simplify(div2(a, b));
      if is_expr_zero(&di) {
        Some((div(nr, dr.clone()), div(ni, dr)))
      } else {
        // denom = dr^2 + di^2; result = (n * conj(d)) / denom
        let sq = |e: Expr| pow2(e, Expr::Integer(2));
        let denom = ce_simplify(plus2(sq(dr.clone()), sq(di.clone())));
        let mul = |a: Expr, b: Expr| times2(a, b);
        // (nr + ni i)(dr - di i) = (nr*dr + ni*di) + (ni*dr - nr*di) i
        let re_num = ce_simplify(plus2(
          mul(nr.clone(), dr.clone()),
          mul(ni.clone(), di.clone()),
        ));
        let im_num = ce_simplify(minus2(mul(ni, dr), mul(nr, di)));
        Some((div(re_num, denom.clone()), div(im_num, denom)))
      }
    }
    // Sin/Cos/Sinh/Cosh of a real argument are real (every symbol is real
    // under ComplexExpand): `Im[Cos[x]]` is 0, `Re[Sin[2 x]]` is `Sin[2 x]`.
    // The quotient functions are excluded — they expand to rational forms
    // of these, see `reciprocal_trig_parts`.
    Expr::FunctionCall { name, args }
      if args.len() == 1
        && matches!(name.as_str(), "Sin" | "Cos" | "Sinh" | "Cosh") =>
    {
      let (re, im) = split_real_imag(&args[0])?;
      is_expr_zero(&im).then(|| (call1(name, re), Expr::Integer(0)))
    }
    // The logarithm of a non-negative real (`Log[x^2 + y^2]`, the modulus
    // term of ComplexExpand's own `Log` rule) is real.
    Expr::FunctionCall { name, args }
      if name == "Log"
        && args.len() == 1
        && is_manifestly_nonnegative(&args[0])
        && split_real_imag(&args[0])
          .is_some_and(|(_, im)| is_expr_zero(&im)) =>
    {
      Some((expr.clone(), Expr::Integer(0)))
    }
    // A Rational is a real-valued atom (e.g. the 3/2 in `(3*I)/2`).
    Expr::FunctionCall { name, .. } if name == "Rational" => {
      Some((expr.clone(), Expr::Integer(0)))
    }
    // A function the language does not define is real like every symbol
    // (`a[t]`, `Subscript[c, 1][t]`, even `f[x + I y]`), and so is its
    // derivative (`a'[t]`): wolframscript's ComplexExpand[Re[I a'[t]]] is 0.
    Expr::FunctionCall { name, .. }
      if !crate::evaluator::functions::is_builtin_symbol(name) =>
    {
      Some((expr.clone(), Expr::Integer(0)))
    }
    Expr::CurriedCall { func, .. }
      if is_undefined_function_or_derivative(func) =>
    {
      Some((expr.clone(), Expr::Integer(0)))
    }
    // `f'[x]` stored flat as `Derivative[1, f, x]`.
    Expr::FunctionCall { name, args }
      if name == "Derivative"
        && args.len() == 3
        && matches!(&args[0], Expr::Integer(_))
        && is_undefined_function_or_derivative(&args[1]) =>
    {
      Some((expr.clone(), Expr::Integer(0)))
    }
    // Numeric atoms and plain symbols: treat as real-valued.
    Expr::Integer(_)
    | Expr::Real(_)
    | Expr::BigInteger(_)
    | Expr::BigFloat(_, _)
    | Expr::Identifier(_)
    | Expr::Constant(_) => Some((expr.clone(), Expr::Integer(0))),
    // Any other expression that is numeric and evaluates to a finite real —
    // `ArcTan[2/3]`, `Log[3]`, `ArcSin[1/2]` — is its own real part. Without
    // this `E^(I ArcTan[2/3])` stayed unexpanded (and so did `Re` of it)
    // while `E^(I Sqrt[2])`, a `Power` handled above, expanded. A complex
    // numeric argument has no f64 here, so it still falls through.
    other if is_finite_real_value(other) => {
      Some((other.clone(), Expr::Integer(0)))
    }
    _ => None,
  }
}

/// The parts of a term or factor of a `Plus`/`Times`: split directly, or
/// after expanding it (`Csc[a + I b]` becomes a quotient of real and
/// imaginary parts), else kept as `Re[e]` and `Im[e]` — wolframscript's
/// `ComplexExpand[Re[x + Gamma[x]]]` is `x + Re[Gamma[x]]`.
fn split_term_real_imag(expr: &Expr) -> (Expr, Expr) {
  thread_local! {
    // An expansion's own terms are not expanded again: the rules are not a
    // fixpoint (`Log[x]` → `Log[x^2]/2 + I Arg[x]` → `Log[(x^2)^2]/4 …`).
    static EXPANDING: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
  }
  if let Some(parts) = split_real_imag(expr) {
    return parts;
  }
  if !EXPANDING.with(|e| e.replace(true)) {
    let expanded = complex_expand_recursive(expr);
    let parts =
      if crate::evaluator::pattern_matching::expr_equal(&expanded, expr) {
        None
      } else {
        split_real_imag(&expanded)
      };
    EXPANDING.with(|e| e.set(false));
    if let Some(parts) = parts {
      return parts;
    }
  }
  (call1("Re", expr.clone()), call1("Im", expr.clone()))
}

/// Whether a real-valued `e` is manifestly non-negative: a non-negative
/// number, an even power, or a sum or product of such.
fn is_manifestly_nonnegative(e: &Expr) -> bool {
  match e {
    Expr::Integer(n) => *n >= 0,
    Expr::Real(v) => *v >= 0.0,
    Expr::FunctionCall { name, args } if name == "Power" && args.len() == 2 => {
      matches!(&args[1], Expr::Integer(n) if n % 2 == 0)
    }
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      right,
      ..
    } => matches!(right.as_ref(), Expr::Integer(n) if n % 2 == 0),
    Expr::FunctionCall { name, args } if name == "Plus" || name == "Times" => {
      args.iter().all(is_manifestly_nonnegative)
    }
    _ => false,
  }
}

/// `f`, `Subscript[c, 1]` or `Derivative[n…][f]` for a function the
/// language does not define — the head of a real-valued application under
/// ComplexExpand.
fn is_undefined_function_or_derivative(head: &Expr) -> bool {
  match head {
    Expr::Identifier(name) => {
      !crate::evaluator::functions::is_builtin_symbol(name)
    }
    Expr::FunctionCall { name, .. } => {
      !crate::evaluator::functions::is_builtin_symbol(name)
        || name == "Subscript"
    }
    Expr::CurriedCall { func, args } => {
      matches!(func.as_ref(), Expr::FunctionCall { name, .. } if name == "Derivative")
        && matches!(args.as_slice(), [f] if is_undefined_function_or_derivative(f))
    }
    _ => false,
  }
}

/// True when `expr` is a number in the `NumericQ` sense whose value is a
/// finite real. Complex-valued expressions have no `f64` and give `false`.
fn is_finite_real_value(expr: &Expr) -> bool {
  crate::functions::predicate_ast::is_numeric_q(expr)
    && crate::functions::math_ast::try_eval_to_f64(expr)
      .is_some_and(f64::is_finite)
}

/// Decompose `base^exp` into real and imaginary parts when base = a + b*I and
/// exp is a non-negative integer. Returns None otherwise.
fn power_split_real_imag(base: &Expr, exp: &Expr) -> Option<(Expr, Expr)> {
  // First, if `base` is real and `exp` is real (split returns
  // imag-zero for both), the entire `base^exp` is real and we can
  // return it as-is. This catches `Power[real, -1]` (denominator
  // factors) so split_real_imag flows through Plus/Times rather than
  // bailing.
  if let Some((b_re, b_im)) = split_real_imag(base)
    && matches!(b_im, Expr::Integer(0))
    && let Some((_, e_im)) = split_real_imag(exp)
    && matches!(e_im, Expr::Integer(0))
  {
    // Use the rewritten real part of the base, not the original: under
    // ComplexExpand Abs[x] becomes Sqrt[x^2], so Re[Abs[x]^2] = x^2.
    return Some((pow(b_re, exp.clone()), Expr::Integer(0)));
  }
  // Positive real base with complex exponent:
  //   b^(a + I*c) = b^a · (Cos[c·Log[b]] + I·Sin[c·Log[b]]).
  // For E (Log[E] = 1) the inner argument collapses to c.
  if is_complex_expand_real_base(base)
    && let Some((re_e, im_e)) = split_real_imag(exp)
    && !is_expr_zero(&im_e)
  {
    let exp_a = pow2(base.clone(), re_e);
    let inner_arg = if matches!(base, Expr::Identifier(s) | Expr::Constant(s) if s == "E")
    {
      im_e.clone()
    } else {
      ce_simplify(times2(im_e, call1("Log", base.clone())))
    };
    let cos_part = call1("Cos", inner_arg.clone());
    let sin_part = call1("Sin", inner_arg);
    let real = ce_simplify(times2(exp_a.clone(), cos_part));
    let imag = ce_simplify(times2(exp_a, sin_part));
    return Some((real, imag));
  }
  // Exponent must be a non-negative integer literal.
  let n = match exp {
    Expr::Integer(n) if *n >= 0 => *n,
    _ => return None,
  };
  let (a, b) = split_real_imag(base)?;
  // Skip if imag part is exactly 0 — let normal recursion handle it.
  if matches!(b, Expr::Integer(0)) {
    return None;
  }
  let mut real_terms: Vec<Expr> = Vec::new();
  let mut imag_terms: Vec<Expr> = Vec::new();
  for k in 0..=n {
    let coef = crate::functions::binomial_coeff(n, k);
    // i^k cycles: 0→+real, 1→+imag, 2→-real, 3→-imag.
    let phase = k.rem_euclid(4);
    let sign: i128 = match phase {
      0 | 1 => 1,
      _ => -1,
    };
    let signed_coef = sign * coef;
    let term = make_term(signed_coef, &a, n - k, &b, k);
    if phase % 2 == 0 {
      real_terms.push(term);
    } else {
      imag_terms.push(term);
    }
  }
  Some((sum_terms(real_terms), sum_terms(imag_terms)))
}

fn make_term(coef: i128, a: &Expr, ai: i128, b: &Expr, bi: i128) -> Expr {
  let mut factors: Vec<Expr> = Vec::new();
  if coef != 1 {
    factors.push(Expr::Integer(coef));
  }
  if ai > 0 {
    if ai == 1 {
      factors.push(a.clone());
    } else {
      factors.push(pow2(a.clone(), Expr::Integer(ai)));
    }
  }
  if bi > 0 {
    if bi == 1 {
      factors.push(b.clone());
    } else {
      factors.push(pow2(b.clone(), Expr::Integer(bi)));
    }
  }
  if factors.is_empty() {
    return Expr::Integer(coef);
  }
  if factors.len() == 1 {
    return factors.into_iter().next().unwrap();
  }
  ce_simplify(times(factors))
}

fn sum_terms(terms: Vec<Expr>) -> Expr {
  if terms.is_empty() {
    return Expr::Integer(0);
  }
  if terms.len() == 1 {
    return terms.into_iter().next().unwrap();
  }
  ce_simplify(plus(terms))
}

/// Returns true when the base of a Power can be treated as a positive
/// real value for the purpose of complex-expansion (so
/// `base^(a + I*b) = base^a * (Cos[b*Log[base]] + I*Sin[b*Log[base]])`).
/// Recognizes E, positive integer literals, and positive Real literals.
fn is_complex_expand_real_base(base: &Expr) -> bool {
  match base {
    Expr::Identifier(s) | Expr::Constant(s) if s == "E" => true,
    Expr::Integer(n) if *n > 0 => true,
    Expr::Real(f) if *f > 0.0 => true,
    Expr::FunctionCall { name, args }
      if name == "Rational" && args.len() == 2 =>
    {
      matches!((&args[0], &args[1]), (Expr::Integer(n), Expr::Integer(d)) if *n > 0 && *d > 0)
    }
    _ => false,
  }
}

/// Closed-form expansions for `Abs[arg]` under `ComplexExpand`. Returns
/// `None` when the argument doesn't fit one of the recognized shapes so
/// the caller falls through to the split-real-imag path.
fn abs_complex_expand_rewrite(arg: &Expr) -> Option<Expr> {
  // Abs[a * b * …] → Abs[a] * Abs[b] * …
  let times_args: Option<Vec<Expr>> = match arg {
    Expr::FunctionCall { name, args } if name == "Times" => Some(args.to_vec()),
    Expr::BinaryOp {
      op: BinaryOperator::Times,
      left,
      right,
    } => Some(vec![*left.clone(), *right.clone()]),
    _ => None,
  };
  if let Some(factors) = times_args
    && factors.len() >= 2
  {
    // Wrap each factor in Abs *without* pre-expanding. The outer
    // `complex_expand_recursive` pass that produced this rewrite will
    // recurse into the resulting Abs[…] sub-calls, where this same
    // helper can apply the Power/Log closed forms to the un-expanded
    // factor (e.g. recognizing `Abs[Power[2, z]]` as `2^Re[z]`).
    let abs_factors: Vec<Expr> = factors
      .iter()
      .map(|f| complex_expand_recursive(&call1("Abs", f.clone())))
      .collect();
    return Some(times(abs_factors));
  }
  // Abs[Power[positive_real, c]] → Power[positive_real, Re[c]]
  let power_parts: Option<(Expr, Expr)> = match arg {
    Expr::FunctionCall { name, args } if name == "Power" && args.len() == 2 => {
      Some((args[0].clone(), args[1].clone()))
    }
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      left,
      right,
    } => Some((*left.clone(), *right.clone())),
    _ => None,
  };
  if let Some((base, exp)) = power_parts
    && is_complex_expand_real_base(&base)
  {
    let re_exp = call1("Re", exp);
    let re_exp = complex_expand_recursive(&re_exp);
    return Some(pow(base, re_exp));
  }
  // Abs[Log[w]] → Sqrt[Log[Abs[w]]^2 + Arg[w]^2]
  if let Expr::FunctionCall { name, args } = arg
    && name == "Log"
    && args.len() == 1
  {
    let w = &args[0];
    let abs_w = call1("Abs", w.clone());
    let log_abs_w = call1("Log", complex_expand_recursive(&abs_w));
    let arg_w = call1("Arg", w.clone());
    let arg_w = complex_expand_recursive(&arg_w);
    let log_sq = pow2(log_abs_w, Expr::Integer(2));
    let arg_sq = pow2(arg_w, Expr::Integer(2));
    return Some(call1("Sqrt", plus2(log_sq, arg_sq)));
  }
  None
}

/// Real and imaginary parts of the quotient trigonometric and hyperbolic
/// functions at `a + I b`, written over the shared denominator Wolfram's
/// ComplexExpand uses (`Tan[a + I b]` has `Cos[2a] + Cosh[2b]` under
/// `Sin[2a]` and `Sinh[2b]`). `None` for any other head.
fn reciprocal_trig_parts(
  name: &str,
  a: &Expr,
  b: &Expr,
) -> Option<(Expr, Expr)> {
  let two = |e: &Expr| times2(Expr::Integer(2), e.clone());
  let f = |h: &str, e: Expr| call1(h, e);
  let neg = |e: Expr| times2(Expr::Integer(-1), e);
  Some(match name {
    "Tan" | "Cot" | "Sec" | "Csc" => {
      // Circular functions: denominators in Cos[2a] and Cosh[2b].
      let (cos2a, cosh2b) = (f("Cos", two(a)), f("Cosh", two(b)));
      match name {
        "Tan" => {
          let den = plus2(cos2a, cosh2b);
          (
            div2(f("Sin", two(a)), den.clone()),
            div2(f("Sinh", two(b)), den),
          )
        }
        "Cot" => {
          let den = minus2(cos2a, cosh2b);
          (
            neg(div2(f("Sin", two(a)), den.clone())),
            div2(f("Sinh", two(b)), den),
          )
        }
        "Sec" => {
          let den = plus2(cos2a, cosh2b);
          (
            div2(
              two(&times2(f("Cos", a.clone()), f("Cosh", b.clone()))),
              den.clone(),
            ),
            div2(two(&times2(f("Sin", a.clone()), f("Sinh", b.clone()))), den),
          )
        }
        _ => {
          let den = minus2(cos2a, cosh2b);
          (
            div2(
              neg(two(&times2(f("Sin", a.clone()), f("Cosh", b.clone())))),
              den.clone(),
            ),
            div2(two(&times2(f("Cos", a.clone()), f("Sinh", b.clone()))), den),
          )
        }
      }
    }
    "Tanh" | "Coth" | "Sech" | "Csch" => {
      // Hyperbolic functions: denominators in Cos[2b] and Cosh[2a].
      let (cos2b, cosh2a) = (f("Cos", two(b)), f("Cosh", two(a)));
      match name {
        "Tanh" => {
          let den = plus2(cos2b, cosh2a);
          (
            div2(f("Sinh", two(a)), den.clone()),
            div2(f("Sin", two(b)), den),
          )
        }
        "Coth" => {
          let den = minus2(cos2b, cosh2a);
          (
            neg(div2(f("Sinh", two(a)), den.clone())),
            div2(f("Sin", two(b)), den),
          )
        }
        "Sech" => {
          let den = plus2(cos2b, cosh2a);
          (
            div2(
              two(&times2(f("Cosh", a.clone()), f("Cos", b.clone()))),
              den.clone(),
            ),
            div2(
              neg(two(&times2(f("Sinh", a.clone()), f("Sin", b.clone())))),
              den,
            ),
          )
        }
        _ => {
          let den = minus2(cos2b, cosh2a);
          (
            div2(
              neg(two(&times2(f("Sinh", a.clone()), f("Cos", b.clone())))),
              den.clone(),
            ),
            div2(two(&times2(f("Cosh", a.clone()), f("Sin", b.clone()))), den),
          )
        }
      }
    }
    _ => return None,
  })
}

/// `base^k` for a negative integer `k`, over the conjugate when `base` has
/// an imaginary part.
fn complex_reciprocal_power(base: &Expr, k: &Expr) -> Expr {
  let base = complex_expand_recursive(base);
  if let (Some((re, im)), Expr::Integer(k)) = (split_real_imag(&base), k)
    && !matches!(im, Expr::Integer(0))
  {
    let n = Expr::Integer(-*k);
    let conj = minus2(re.clone(), times2(id_expr("I"), im.clone()));
    let norm = plus2(pow2(re, Expr::Integer(2)), pow2(im, Expr::Integer(2)));
    return ce_simplify(div2(pow2(conj, n.clone()), pow2(norm, n)));
  }
  pow2(base, k.clone())
}

/// Rewrite a ComplexExpand result in terms of the requested target
/// functions: without Arg, Arg[w] becomes ArcTan[Re[w], Im[w]]; without
/// Abs, Sign[w] becomes w/Sqrt[Re[w]^2 + Im[w]^2]; and with Conjugate in
/// place of Re and Im, Re[z] → (z + Conjugate[z])/2 and
/// Im[z] → (z - Conjugate[z])/(2 I).
fn rewrite_to_targets(expr: &Expr, targets: &[String]) -> Expr {
  let has = |t: &str| targets.iter().any(|x| x == t);
  let recurse = |e: &Expr| rewrite_to_targets(e, targets);
  match expr {
    Expr::FunctionCall { name, args } if args.len() == 1 => {
      let arg = recurse(&args[0]);
      let parts = || split_real_imag(&complex_expand_recursive(&arg));
      match name.as_str() {
        "Arg" if !has("Arg") => {
          if let Some((re, im)) = parts() {
            return call("ArcTan", vec![re, im]);
          }
        }
        "Sign" if !has("Sign") && !has("Abs") => {
          if let Some((re, im)) = parts() {
            return times2(
              plus2(re.clone(), times2(id_expr("I"), im.clone())),
              pow2(
                plus2(pow2(re, Expr::Integer(2)), pow2(im, Expr::Integer(2))),
                call("Rational", vec![Expr::Integer(-1), Expr::Integer(2)]),
              ),
            );
          }
        }
        "Re" if has("Conjugate") && !has("Re") => {
          return times2(
            call("Rational", vec![Expr::Integer(1), Expr::Integer(2)]),
            plus2(arg.clone(), call1("Conjugate", arg)),
          );
        }
        "Im" if has("Conjugate") && !has("Im") => {
          return times(vec![
            call("Rational", vec![Expr::Integer(1), Expr::Integer(2)]),
            id_expr("I"),
            plus2(
              times2(Expr::Integer(-1), arg.clone()),
              call1("Conjugate", arg),
            ),
          ]);
        }
        _ => {}
      }
      call(name, vec![arg])
    }
    Expr::FunctionCall { name, args } => {
      call(name, args.iter().map(recurse).collect())
    }
    Expr::BinaryOp { op, left, right } => {
      binop(*op, recurse(left), recurse(right))
    }
    Expr::UnaryOp { op, operand } => Expr::UnaryOp {
      op: *op,
      operand: Box::new(recurse(operand)),
    },
    Expr::List(items) => Expr::List(items.iter().map(recurse).collect()),
    _ => expr.clone(),
  }
}

/// w^p for a non-integer rational p and a w with a nonzero imaginary part:
/// (re^2 + im^2)^(p/2) Cos[p Arg[w]] + I (re^2 + im^2)^(p/2) Sin[p Arg[w]].
/// True for an explicit negative Integer or Rational.
fn is_negative_exact_rational(e: &Expr) -> bool {
  match e {
    Expr::Integer(n) => *n < 0,
    Expr::BigInteger(n) => n.sign() == num_bigint::Sign::Minus,
    Expr::FunctionCall { name, args }
      if name == "Rational" && args.len() == 2 =>
    {
      matches!(&args[0], Expr::Integer(n) if *n < 0)
        || matches!(&args[0], Expr::BigInteger(n) if n.sign() == num_bigint::Sign::Minus)
    }
    _ => false,
  }
}

fn complex_fractional_power(base: &Expr, exp: &Expr) -> Option<Expr> {
  // (A symbolic exponent only goes with a real base.)
  let fractional = matches!(exp, Expr::FunctionCall { name, args }
    if name == "Rational" && args.len() == 2)
    || matches!(exp, Expr::Real(p) if p.fract() != 0.0);
  let symbolic = matches!(exp, Expr::Identifier(p) if p != "I");
  if !fractional
    && (!symbolic || crate::functions::predicate_ast::is_numeric_q(base))
  {
    return None;
  }
  let (re, im) = split_real_imag(base)?;
  if matches!(im, Expr::Integer(0))
    && !crate::functions::predicate_ast::is_numeric_q(base)
  {
    // `|w|` of a real `w` of unknown sign is `Sqrt[w^2]`; that of a square
    // or a positive sum of squares is itself.
    if as_even_sum(base) {
      return None;
    }
    let modulus = pow2(
      pow2(re, Expr::Integer(2)),
      div2(exp.clone(), Expr::Integer(2)),
    );
    let angle = times2(exp.clone(), call1("Arg", base.clone()));
    return Some(ce_simplify(plus2(
      times2(modulus.clone(), call1("Cos", angle.clone())),
      times2(id_expr("I"), times2(modulus, call1("Sin", angle))),
    )));
  }
  if symbolic {
    return None;
  }
  // A real base only expands when it is an explicit negative rational,
  // whose argument is Pi: ComplexExpand[(-1)^(1/3)] = 1/2 + I Sqrt[3]/2.
  if matches!(im, Expr::Integer(0)) && !is_negative_exact_rational(base) {
    return None;
  }
  let modulus = pow2(
    plus2(pow2(re, Expr::Integer(2)), pow2(im, Expr::Integer(2))),
    times2(
      exp.clone(),
      call("Rational", vec![Expr::Integer(1), Expr::Integer(2)]),
    ),
  );
  let angle = times2(exp.clone(), call1("Arg", base.clone()));
  Some(ce_simplify(plus2(
    times2(modulus.clone(), call1("Cos", angle.clone())),
    times2(id_expr("I"), times2(modulus, call1("Sin", angle))),
  )))
}

/// Whether a real `e` is a sum of even powers and nonnegative numbers.
fn as_even_sum(e: &Expr) -> bool {
  crate::functions::polynomial_ast::collect_additive_terms(e)
    .iter()
    .all(|term| {
      crate::functions::math_ast::try_eval_to_f64(term)
        .is_some_and(|v| v >= 0.0)
        || matches!(
          crate::functions::symbolic_sums::as_power(term),
          Some((_, Expr::Integer(k))) if k % 2 == 0
        )
    })
}

fn complex_expand_recursive(expr: &Expr) -> Expr {
  // The arguments of other functions stay as they are: `f[E^(I x)]`.
  if let Expr::FunctionCall { name, args } = expr
    && (!crate::evaluator::functions::is_builtin_symbol(name)
      || args.len() > 1
        && matches!(name.as_str(), "Re" | "Im" | "Abs" | "Arg" | "Conjugate"))
  {
    return expr.clone();
  }
  match expr {
    // The parts of a complex variable are the atoms of the expansion.
    Expr::FunctionCall { name, args }
      if matches!(name.as_str(), "Re" | "Im")
        && let [Expr::Identifier(variable)] = &args[..]
        && COMPLEX_VARIABLES
          .with(|vars| vars.borrow().iter().any(|v| v == variable)) =>
    {
      expr.clone()
    }
    Expr::FunctionCall { name, args } if args.len() == 1 => {
      let arg = &args[0];
      // ComplexExpand distributes Abs across multiplicative factors:
      //   Abs[a*b] = Abs[a] * Abs[b], Abs[Power[positive, c]] = Power[positive, Re[c]],
      //   Abs[Log[w]] = Sqrt[Log[Abs[w]]^2 + Arg[w]^2].
      // Apply these rewrites before falling back to the
      // split-real-imag path so symbolic factors that wouldn't split
      // (e.g. `Log[2*(Re[z] + I*Im[z])]`) still get an explicit
      // closed form.
      if name == "Abs"
        && let Some(rewritten) = abs_complex_expand_rewrite(arg)
      {
        return ce_simplify(rewritten);
      }
      // Try to split the argument into real + I*imag parts
      if let Some((re, im)) = split_real_imag(arg) {
        // The quotient functions expand even for a real argument, which is
        // the b = 0 case of the same formulas: ComplexExpand[Tan[x]] is
        // Sin[2*x]/(1 + Cos[2*x]) (wolframscript-verified).
        if let Some((real_part, imag_part)) =
          reciprocal_trig_parts(name, &re, &im)
        {
          return ce_simplify(plus2(
            real_part,
            times2(id_expr("I"), imag_part),
          ));
        }
        // Check if imaginary part is zero
        let im_is_zero = matches!(&im, Expr::Integer(0));
        if !im_is_zero {
          match name.as_str() {
            // Sin[a + I*b] = Sin[a]*Cosh[b] + I*Cos[a]*Sinh[b]
            "Sin" => {
              let sin_a = call1("Sin", re.clone());
              let cos_a = call1("Cos", re);
              let cosh_b = call1("Cosh", im.clone());
              let sinh_b = call1("Sinh", im);
              return ce_simplify(plus2(
                times2(sin_a, cosh_b),
                times2(id_expr("I"), times2(cos_a, sinh_b)),
              ));
            }
            // Cos[a + I*b] = Cos[a]*Cosh[b] - I*Sin[a]*Sinh[b]
            "Cos" => {
              let cos_a = call1("Cos", re.clone());
              let sin_a = call1("Sin", re);
              let cosh_b = call1("Cosh", im.clone());
              let sinh_b = call1("Sinh", im);
              return ce_simplify(minus2(
                times2(cos_a, cosh_b),
                times2(id_expr("I"), times2(sin_a, sinh_b)),
              ));
            }
            // Sinh[a + I*b] = Sinh[a]*Cos[b] + I*Cosh[a]*Sin[b]
            "Sinh" => {
              let sinh_a = call1("Sinh", re.clone());
              let cosh_a = call1("Cosh", re);
              let cos_b = call1("Cos", im.clone());
              let sin_b = call1("Sin", im);
              return ce_simplify(plus2(
                times2(sinh_a, cos_b),
                times2(id_expr("I"), times2(cosh_a, sin_b)),
              ));
            }
            // Cosh[a + I*b] = Cosh[a]*Cos[b] + I*Sinh[a]*Sin[b]
            "Cosh" => {
              let cosh_a = call1("Cosh", re.clone());
              let sinh_a = call1("Sinh", re);
              let cos_b = call1("Cos", im.clone());
              let sin_b = call1("Sin", im);
              return ce_simplify(plus2(
                times2(cosh_a, cos_b),
                times2(id_expr("I"), times2(sinh_a, sin_b)),
              ));
            }
            // Exp[a + I*b] = E^a*Cos[b] + I*E^a*Sin[b]
            "Exp" => {
              let exp_a = call1("Exp", re);
              let cos_b = call1("Cos", im.clone());
              let sin_b = call1("Sin", im);
              return ce_simplify(plus2(
                times2(exp_a.clone(), cos_b),
                times2(id_expr("I"), times2(exp_a, sin_b)),
              ));
            }
            // Abs[a + I*b] = Sqrt[a^2 + b^2]
            "Abs" => {
              return ce_simplify(call1(
                "Sqrt",
                plus2(pow2(re, Expr::Integer(2)), pow2(im, Expr::Integer(2))),
              ));
            }
            // The logarithmic inverse functions go through their Log form,
            // whose logarithms then split into Log|w| + I Arg[w].
            "ArcTan" | "ArcTanh" => {
              let logs = trig_to_exp_recursive(expr);
              if let Ok(logs) = crate::evaluator::evaluate_expr_to_expr(&logs) {
                return complex_expand_recursive(&logs);
              }
            }
            _ => {}
          }
        }
        // Re/Im/Conjugate hold whether or not the imaginary part is zero —
        // ComplexExpand assumes every symbol is real, so Re[a] = a, Im[a] = 0,
        // Conjugate[a] = a. (When im != 0 this gives Re[a+I b] = a, etc.)
        match name.as_str() {
          "Re" => return ce_simplify(re),
          "Im" => return ce_simplify(im),
          // Log[z] = Log[Re[z]^2 + Im[z]^2]/2 + I Arg[z]. Holds whether or not
          // the imaginary part is zero (e.g. Log[x] = I Arg[x] + Log[x^2]/2).
          "Log" => {
            let mag_sq =
              plus2(pow2(re, Expr::Integer(2)), pow2(im, Expr::Integer(2)));
            let log_term = div2(call1("Log", mag_sq), Expr::Integer(2));
            let arg_term = times2(id_expr("I"), call1("Arg", arg.clone()));
            return ce_simplify(plus2(log_term, arg_term));
          }
          // Real argument (im == 0): Abs[u] = Sqrt[u^2]. The im != 0 case is
          // handled in the block above. wolframscript treats every symbol as
          // real, so ComplexExpand[Abs[x]] = Sqrt[x^2] and hence
          // ComplexExpand[Abs[x]^2] = x^2, ComplexExpand[Abs[x]^3] =
          // (x^2)^(3/2).
          "Abs" => {
            return ce_simplify(call1(
              "Sqrt",
              plus2(pow2(re, Expr::Integer(2)), pow2(im, Expr::Integer(2))),
            ));
          }
          "Conjugate" => {
            return ce_simplify(minus2(re, times2(id_expr("I"), im)));
          }
          _ => {}
        }
      }

      // Re/Im/Conjugate of a function that only splits once expanded
      // (`Re[Cos[a + I b]]`): expand the argument first, then split it.
      if matches!(name.as_str(), "Re" | "Im" | "Conjugate") {
        let inner = complex_expand_recursive(arg);
        if let Some((re, im)) = split_real_imag(&inner) {
          return ce_simplify(match name.as_str() {
            "Re" => re,
            "Im" => im,
            _ => minus2(re, times2(id_expr("I"), im)),
          });
        }
      }

      // No complex expansion possible, recurse into children
      Expr::FunctionCall {
        name: name.clone(),
        args: args.iter().map(complex_expand_recursive).collect(),
      }
    }
    // A fractional power of a complex quantity in polar form:
    // w^p = |w|^p (Cos[p Arg[w]] + I Sin[p Arg[w]]).
    Expr::FunctionCall { name, args }
      if name == "Power"
        && args.len() == 2
        && let Some(polar) = complex_fractional_power(&args[0], &args[1]) =>
    {
      polar
    }
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      left,
      right,
    } if let Some(polar) = complex_fractional_power(left, right) => polar,
    // A negative integer power of a complex quantity is taken over the
    // conjugate: 1/(a + I b)^n = (a - I b)^n/(a^2 + b^2)^n.
    Expr::FunctionCall { name, args }
      if name == "Power"
        && args.len() == 2
        && matches!(&args[1], Expr::Integer(k) if *k < 0) =>
    {
      complex_reciprocal_power(&args[0], &args[1])
    }
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      left,
      right,
    } if matches!(right.as_ref(), Expr::Integer(k) if *k < 0) => {
      complex_reciprocal_power(left, right)
    }
    // Handle base^(a + I*b) for a positive real-valued base:
    //   base^(a + I*b) = base^a * (Cos[b*Log[base]] + I*Sin[b*Log[base]])
    // E (constant) and positive integers are treated as positive reals.
    // For E specifically, Log[E] = 1, so b*Log[E] simplifies to b.
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      left: base,
      right: exp,
    } if is_complex_expand_real_base(base) => {
      if let Some((re, im)) = split_real_imag(exp) {
        let im_is_zero = matches!(&im, Expr::Integer(0));
        if !im_is_zero {
          let exp_a = pow2(*base.clone(), re);
          // Inner Cos/Sin argument: b * Log[base]; collapse to b for E.
          let inner_arg = if matches!(base.as_ref(), Expr::Identifier(s) if s == "E")
            || matches!(base.as_ref(), Expr::Constant(s) if s == "E")
          {
            im.clone()
          } else {
            ce_simplify(times2(im.clone(), call1("Log", (**base).clone())))
          };
          let cos_b = call1("Cos", inner_arg.clone());
          let sin_b = call1("Sin", inner_arg);
          return ce_simplify(plus2(
            times2(exp_a.clone(), cos_b),
            times2(id_expr("I"), times2(exp_a, sin_b)),
          ));
        }
      }
      pow2(
        complex_expand_recursive(base),
        complex_expand_recursive(exp),
      )
    }
    // Recurse into binary ops
    Expr::BinaryOp { op, left, right } => binop(
      *op,
      complex_expand_recursive(left),
      complex_expand_recursive(right),
    ),
    Expr::UnaryOp { op, operand } => Expr::UnaryOp {
      op: *op,
      operand: Box::new(complex_expand_recursive(operand)),
    },
    Expr::FunctionCall { name, args } => Expr::FunctionCall {
      name: name.clone(),
      args: args.iter().map(complex_expand_recursive).collect(),
    },
    Expr::List(items) => {
      Expr::List(items.iter().map(complex_expand_recursive).collect())
    }
    _ => expr.clone(),
  }
}

/// ExpToTrig[expr] — replace Exp[z] with trig/hyperbolic forms.
/// Exp[I*x] → Cos[x] + I*Sin[x], Exp[x] → Cosh[x] + Sinh[x].
fn exp_to_trig_ast(expr: &Expr) -> Result<Expr, InterpreterError> {
  let transformed = exp_to_trig_recursive(expr);
  crate::evaluator::evaluate_expr_to_expr(&transformed)
}

fn exp_to_trig_recursive(expr: &Expr) -> Expr {
  match expr {
    // E^z where E is the constant
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      left,
      right,
    } if matches!(left.as_ref(), Expr::Constant(c) if c == "E")
      || matches!(left.as_ref(), Expr::Identifier(c) if c == "E") =>
    {
      let z = exp_to_trig_recursive(right);
      exp_to_trig_expand(&z)
    }
    Expr::FunctionCall { name, args }
      if name == "Power"
        && args.len() == 2
        && (matches!(&args[0], Expr::Constant(c) if c == "E")
          || matches!(&args[0], Expr::Identifier(c) if c == "E")) =>
    {
      let z = exp_to_trig_recursive(&args[1]);
      exp_to_trig_expand(&z)
    }
    // A product with an exponential factor: distribute the other factors
    // over the rewritten `Cos + I Sin` (or `Cosh + Sinh`) sum, so that
    // conjugate terms such as `a E^(I x) + a E^(-I x)` cancel to `2 a Cos[x]`
    // — unless one of them is a sum or a positive power of one, which
    // Wolfram leaves a factor: `(1 + y)^2 (Cos[x] + I Sin[x])`.
    Expr::FunctionCall { name, args }
      if name == "Times"
        && args.iter().any(is_exp_power)
        && !args.iter().any(is_polynomial_sum_factor) =>
    {
      let mut sum: Option<Vec<Expr>> = None;
      let mut others = Vec::with_capacity(args.len());
      for arg in args {
        if sum.is_none() && is_exp_power(arg) {
          let rewritten = exp_to_trig_recursive(arg);
          match &rewritten {
            Expr::FunctionCall { name, args } if name == "Plus" => {
              sum = Some(args.to_vec());
            }
            _ => others.push(rewritten),
          }
        } else {
          others.push(exp_to_trig_recursive(arg));
        }
      }
      match sum {
        Some(terms) => plus(
          terms
            .into_iter()
            .map(|term| {
              let mut factors = others.clone();
              factors.push(term);
              times(factors)
            })
            .collect(),
        ),
        None => times(others),
      }
    }
    // Recurse into function calls
    Expr::FunctionCall { name, args } => Expr::FunctionCall {
      name: name.clone(),
      args: args.iter().map(exp_to_trig_recursive).collect(),
    },
    // Recurse into binary ops
    Expr::BinaryOp { op, left, right } => binop(
      *op,
      exp_to_trig_recursive(left),
      exp_to_trig_recursive(right),
    ),
    // Recurse into unary ops
    Expr::UnaryOp { op, operand } => Expr::UnaryOp {
      op: *op,
      operand: Box::new(exp_to_trig_recursive(operand)),
    },
    // Recurse into lists
    Expr::List(items) => {
      Expr::List(items.iter().map(exp_to_trig_recursive).collect())
    }
    _ => expr.clone(),
  }
}

/// Whether `expr` is a sum or a positive integer power of one.
fn is_polynomial_sum_factor(expr: &Expr) -> bool {
  let is_sum = |e: &Expr| {
    matches!(e, Expr::FunctionCall { name, .. } if name == "Plus")
      || matches!(
        e,
        Expr::BinaryOp {
          op: BinaryOperator::Plus | BinaryOperator::Minus,
          ..
        }
      )
  };
  match expr {
    Expr::FunctionCall { name, args } if name == "Power" && args.len() == 2 => {
      is_sum(&args[0]) && matches!(args[1], Expr::Integer(k) if k > 0)
    }
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      left,
      right,
    } => is_sum(left) && matches!(right.as_ref(), Expr::Integer(k) if *k > 0),
    other => is_sum(other),
  }
}

/// Whether `expr` is a power of `E`, the form `ExpToTrig` rewrites.
fn is_exp_power(expr: &Expr) -> bool {
  let is_e =
    |b: &Expr| matches!(b, Expr::Constant(c) | Expr::Identifier(c) if c == "E");
  match expr {
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      left,
      ..
    } => is_e(left),
    Expr::FunctionCall { name, args } if name == "Power" && args.len() == 2 => {
      is_e(&args[0])
    }
    _ => false,
  }
}

/// Given exponent z, return Cos[x] + I*Sin[x] if z = I*x,
/// otherwise Cosh[z] + Sinh[z].
fn exp_to_trig_expand(z: &Expr) -> Expr {
  // Check if z = I*x (purely imaginary)
  if let Some(x) = extract_imaginary_part(z) {
    // Cos[x] + I*Sin[x]
    plus(vec![
      call1("Cos", x.clone()),
      times(vec![
        call("Complex", vec![Expr::Integer(0), Expr::Integer(1)]),
        call1("Sin", x.clone()),
      ]),
    ])
  } else {
    // Cosh[z] + Sinh[z]
    plus(vec![call1("Cosh", z.clone()), call1("Sinh", z.clone())])
  }
}

/// Check if an expression is the imaginary unit I
fn is_imaginary_unit(expr: &Expr) -> bool {
  matches!(expr, Expr::Identifier(s) if s == "I")
    || matches!(expr, Expr::Constant(s) if s == "I")
    || matches!(expr, Expr::FunctionCall { name, args }
      if name == "Complex" && args.len() == 2
      && matches!(&args[0], Expr::Integer(0))
      && matches!(&args[1], Expr::Integer(1)))
}

/// Extract x from I*x, Times[I, x], Times[n, I], etc.
/// Returns Some(x) if z is purely imaginary, None otherwise.
fn extract_imaginary_part(z: &Expr) -> Option<Expr> {
  match z {
    // z = I itself (Complex[0, 1])
    _ if is_imaginary_unit(z) => Some(Expr::Integer(1)),
    // z = Times[I, x] or Times[x, I] or Times[n, I, x]
    Expr::FunctionCall { name, args } if name == "Times" && args.len() >= 2 => {
      // Find the I factor
      let mut has_i = false;
      let mut other_factors = Vec::new();
      for arg in args {
        if !has_i && is_imaginary_unit(arg) {
          has_i = true;
        } else {
          other_factors.push(arg.clone());
        }
      }
      if has_i {
        if other_factors.len() == 1 {
          Some(other_factors.into_iter().next().unwrap())
        } else {
          Some(times(other_factors))
        }
      } else {
        None
      }
    }
    // z = BinaryOp Times with I
    Expr::BinaryOp {
      op: BinaryOperator::Times,
      left,
      right,
    } => {
      if is_imaginary_unit(left) {
        Some(*right.clone())
      } else if is_imaginary_unit(right) {
        Some(*left.clone())
      } else {
        None
      }
    }
    _ => None,
  }
}

fn trig_to_exp_ast(expr: &Expr) -> Result<Expr, InterpreterError> {
  if let Expr::List(items) = expr {
    return Ok(Expr::List(
      items
        .iter()
        .map(trig_to_exp_ast)
        .collect::<Result<Vec<_>, _>>()?
        .into(),
    ));
  }
  // Equations, inequalities, rules and logical combinations are
  // transformed side by side: `TrigToExp[Cos[x] == Sin[x]^2]`.
  match expr {
    Expr::Comparison {
      operands,
      operators,
    } => {
      let operands = operands
        .iter()
        .map(trig_to_exp_ast)
        .collect::<Result<Vec<_>, _>>()?;
      return crate::evaluator::evaluate_expr_to_expr(&Expr::Comparison {
        operands,
        operators: operators.clone(),
      });
    }
    Expr::Rule {
      pattern,
      replacement,
    } => {
      return Ok(Expr::Rule {
        pattern: Box::new(trig_to_exp_ast(pattern)?),
        replacement: Box::new(trig_to_exp_ast(replacement)?),
      });
    }
    Expr::FunctionCall { name, args }
      if matches!(
        name.as_str(),
        "Equal"
          | "Unequal"
          | "Less"
          | "LessEqual"
          | "Greater"
          | "GreaterEqual"
          | "Rule"
          | "And"
          | "Or"
          | "Not"
          | "Xor"
          | "Nand"
          | "Nor"
          | "Implies"
          | "Equivalent"
      ) =>
    {
      let args = args
        .iter()
        .map(trig_to_exp_ast)
        .collect::<Result<Vec<_>, _>>()?;
      return crate::evaluator::evaluate_function_call_ast(name, &args);
    }
    _ => {}
  }
  // Wolfram substitutes each function by its exponential form, a scaled
  // sum (`Cos[x]` is `(E^(-I*x) + E^(I*x))/2`), and expands the result
  // when that leaves it less than half again as large by LeafCount:
  // `Cos[x]^2` is `1/2 + 1/(4*E^((2*I)*x)) + E^((2*I)*x)/4`, while
  // `(1 + Cos[x])^2` stays `(1 + (E^(-I*x) + E^(I*x))/2)^2`.
  let raw = crate::evaluator::evaluate_expr_to_expr(
    &trig_to_exp_recursive_impl(expr, true),
  )?;
  let expanded = crate::evaluator::evaluate_function_call_ast(
    "Expand",
    std::slice::from_ref(&raw),
  )?;
  let leaf_count =
    |e: &Expr| match crate::functions::predicate_ast::leaf_count_ast(
      std::slice::from_ref(e),
    ) {
      Ok(Expr::Integer(n)) => n,
      _ => i128::MAX / 4,
    };
  if 2 * leaf_count(&expanded) < 3 * leaf_count(&raw) {
    Ok(expanded)
  } else {
    Ok(raw)
  }
}

fn trig_to_exp_recursive(expr: &Expr) -> Expr {
  trig_to_exp_recursive_impl(expr, false)
}

/// The phase `I` times `arg` of a circular function's exponentials, taken
/// term by term over a sum (`Cos[x + y]` has `E^(I*x + I*y)`, `Cos[2 (x +
/// y)]` has `E^((2*I)*(x + y))`), with its negation.
fn trig_to_exp_phase(arg: &Expr) -> (Expr, Expr) {
  let i = id_expr("I");
  let phase = match arg {
    Expr::FunctionCall { name, args } if name == "Plus" => plus(
      args
        .iter()
        .map(|t| times(vec![i.clone(), t.clone()]))
        .collect(),
    ),
    _ => times(vec![i, arg.clone()]),
  };
  let phase = crate::evaluator::evaluate_expr_to_expr(&phase).unwrap_or(phase);
  let negated = crate::evaluator::evaluate_expr_to_expr(&neg(phase.clone()))
    .unwrap_or_else(|_| neg(phase.clone()));
  (phase, negated)
}

/// `Sin`, `Cos`, `Sinh` or `Cosh` as Wolfram writes its exponential form,
/// a coefficient times a sum: `Cos[x]` is `(E^(-I*x) + E^(I*x))/2`,
/// `Sin[x]` is `I/2*(E^(-I*x) - E^(I*x))`.
fn trig_to_exp_scalar_and_sum(expr: &Expr) -> Option<(Expr, Expr)> {
  let Expr::FunctionCall { name, args } = expr else {
    return None;
  };
  if args.len() != 1
    || !matches!(name.as_str(), "Sin" | "Cos" | "Sinh" | "Cosh")
  {
    return None;
  }
  let half = call("Rational", vec![Expr::Integer(1), Expr::Integer(2)]);
  let e = const_expr("E");
  let arg = trig_to_exp_recursive_impl(&args[0], true);
  let (forward, backward) = if matches!(name.as_str(), "Sin" | "Cos") {
    let (phase, negated) = trig_to_exp_phase(&arg);
    (power(e.clone(), phase), power(e, negated))
  } else {
    let negated = crate::evaluator::evaluate_expr_to_expr(&neg(arg.clone()))
      .unwrap_or_else(|_| neg(arg.clone()));
    (power(e.clone(), arg), power(e, negated))
  };
  Some(match name.as_str() {
    "Cos" | "Cosh" => (half, plus(vec![backward, forward])),
    "Sin" => (
      times(vec![id_expr("I"), half]),
      plus(vec![backward, neg(forward)]),
    ),
    _ => (half, plus(vec![neg(backward), forward])),
  })
}

fn trig_to_exp_recursive_impl(expr: &Expr, grouped: bool) -> Expr {
  // The angle of a point: -I Log[(x + I y)/Sqrt[x^2 + y^2]].
  if let Expr::FunctionCall { name, args } = expr
    && name == "ArcTan"
    && let [x, y] = &args[..]
  {
    let x = trig_to_exp_recursive_impl(x, false);
    let y = trig_to_exp_recursive_impl(y, false);
    let two = || Expr::Integer(2);
    let point = plus2(x.clone(), times2(id_expr("I"), y.clone()));
    let length = call1("Sqrt", plus2(pow2(x, two()), pow2(y, two())));
    return times(vec![
      Expr::Integer(-1),
      id_expr("I"),
      call1("Log", div2(point, length)),
    ]);
  }
  if grouped
    && let Some((coefficient, unscaled)) = trig_to_exp_scalar_and_sum(expr)
  {
    return times(vec![coefficient, unscaled]);
  }
  let powered = match expr {
    Expr::FunctionCall { name, args } if name == "Power" && args.len() == 2 => {
      Some((&args[0], &args[1]))
    }
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      left,
      right,
    } => Some((left.as_ref(), right.as_ref())),
    _ => None,
  };
  if let Some((base, exponent)) = powered
    && matches!(exponent, Expr::Integer(n) if *n >= 2)
    && let Some((coefficient, unscaled)) = trig_to_exp_scalar_and_sum(base)
  {
    return times(vec![
      power(coefficient, exponent.clone()),
      power(unscaled, exponent.clone()),
    ]);
  }
  match expr {
    Expr::FunctionCall { name, args } if args.len() == 1 => {
      let arg = trig_to_exp_recursive_impl(&args[0], grouped);
      let i = id_expr("I");
      let e = const_expr("E");
      let half = call("Rational", vec![Expr::Integer(1), Expr::Integer(2)]);
      let circular_pair = || {
        let (phase, negated) = trig_to_exp_phase(&arg);
        (power(e.clone(), phase), power(e.clone(), negated))
      };
      match name.as_str() {
        // Cos[x] = E^(I*x)/2 + E^(-I*x)/2
        "Cos" => {
          let (e_ix, e_nix) = circular_pair();
          plus(vec![
            times(vec![half.clone(), e_ix]),
            times(vec![half, e_nix]),
          ])
        }
        // Sin[x] = -I*E^(I*x)/2 + I*E^(-I*x)/2
        "Sin" => {
          let (e_ix, e_nix) = circular_pair();
          plus(vec![
            times(vec![Expr::Integer(-1), i.clone(), half.clone(), e_ix]),
            times(vec![i, half, e_nix]),
          ])
        }
        // Cosh[x] = E^x/2 + E^(-x)/2
        "Cosh" => {
          let e_x = power(e.clone(), arg.clone());
          let e_nx = power(e.clone(), neg(arg));
          plus(vec![
            times(vec![half.clone(), e_x]),
            times(vec![half, e_nx]),
          ])
        }
        // Sinh[x] = E^x/2 - E^(-x)/2
        "Sinh" => {
          let e_x = power(e.clone(), arg.clone());
          let e_nx = power(e.clone(), neg(arg));
          plus(vec![
            times(vec![half.clone(), e_x]),
            times(vec![Expr::Integer(-1), half, e_nx]),
          ])
        }
        // Tan[x] = I*(E^(-I*x) - E^(I*x))/(E^(-I*x) + E^(I*x))
        // Mirror the Cot construction (E^(-I*x) term first) so the negated
        // term is the positive-exponent E^(I*x); this matches wolframscript's
        // form and avoids rendering E^(-I*x) as -(1/E^(I*x)).
        "Tan" => {
          let (e_ix, e_nix) = circular_pair();
          times(vec![
            i,
            plus(vec![e_nix.clone(), neg(e_ix.clone())]),
            power(plus(vec![e_nix, e_ix]), Expr::Integer(-1)),
          ])
        }
        // Sec[x] = 2/(E^(I*x) + E^(-I*x))
        "Sec" => {
          let (e_ix, e_nix) = circular_pair();
          times(vec![
            Expr::Integer(2),
            power(plus(vec![e_ix, e_nix]), Expr::Integer(-1)),
          ])
        }
        // Csc[x] = -2*I/(E^(-I*x) - E^(I*x))
        "Csc" => {
          let (e_ix, e_nix) = circular_pair();
          times(vec![
            Expr::Integer(-2),
            i,
            power(plus(vec![e_nix, neg(e_ix)]), Expr::Integer(-1)),
          ])
        }
        // Cot[x] = -I*(E^(-I*x) + E^(I*x))/(E^(-I*x) - E^(I*x))
        "Cot" => {
          let (e_ix, e_nix) = circular_pair();
          times(vec![
            Expr::Integer(-1),
            i,
            plus(vec![e_nix.clone(), e_ix.clone()]),
            power(plus(vec![e_nix, neg(e_ix)]), Expr::Integer(-1)),
          ])
        }
        // Sech[x] = 2/(E^x + E^(-x))
        "Sech" => {
          let e_x = power(e.clone(), arg.clone());
          let e_nx = power(e.clone(), neg(arg));
          times(vec![
            Expr::Integer(2),
            power(plus(vec![e_x, e_nx]), Expr::Integer(-1)),
          ])
        }
        // ArcTan[x] = I/2 Log[1 - I x] - I/2 Log[1 + I x]
        "ArcTan" => {
          let ix = times(vec![i.clone(), arg.clone()]);
          plus(vec![
            times(vec![
              i.clone(),
              half.clone(),
              log_of(plus(vec![Expr::Integer(1), neg(ix.clone())])),
            ]),
            times(vec![
              Expr::Integer(-1),
              i.clone(),
              half.clone(),
              log_of(plus(vec![Expr::Integer(1), ix])),
            ]),
          ])
        }
        // ArcCot[x] = I/2 Log[1 - I/x] - I/2 Log[1 + I/x]
        "ArcCot" => {
          let i_over_x =
            times(vec![i.clone(), power(arg.clone(), Expr::Integer(-1))]);
          plus(vec![
            times(vec![
              i.clone(),
              half.clone(),
              log_of(plus(vec![Expr::Integer(1), neg(i_over_x.clone())])),
            ]),
            times(vec![
              Expr::Integer(-1),
              i.clone(),
              half.clone(),
              log_of(plus(vec![Expr::Integer(1), i_over_x])),
            ]),
          ])
        }
        // ArcSec[x] = Pi/2 + I Log[Sqrt[1 - x^-2] + I/x]
        "ArcSec" => {
          let inner = plus(vec![
            sqrt_of(plus(vec![
              Expr::Integer(1),
              times(vec![
                Expr::Integer(-1),
                power(arg.clone(), Expr::Integer(-2)),
              ]),
            ])),
            times(vec![i.clone(), power(arg.clone(), Expr::Integer(-1))]),
          ]);
          plus(vec![
            times(vec![const_expr("Pi"), half.clone()]),
            times(vec![i.clone(), log_of(inner)]),
          ])
        }
        // ArcCsc[x] = -I Log[Sqrt[1 - x^-2] + I/x]
        "ArcCsc" => {
          let inner = plus(vec![
            sqrt_of(plus(vec![
              Expr::Integer(1),
              times(vec![
                Expr::Integer(-1),
                power(arg.clone(), Expr::Integer(-2)),
              ]),
            ])),
            times(vec![i.clone(), power(arg.clone(), Expr::Integer(-1))]),
          ]);
          times(vec![Expr::Integer(-1), i.clone(), log_of(inner)])
        }
        // ArcSinh[x] = Log[x + Sqrt[1 + x^2]]
        "ArcSinh" => log_of(plus(vec![
          arg.clone(),
          sqrt_of(plus(vec![
            Expr::Integer(1),
            power(arg.clone(), Expr::Integer(2)),
          ])),
        ])),
        // ArcCosh[x] = Log[x + Sqrt[-1 + x] Sqrt[1 + x]]
        "ArcCosh" => log_of(plus(vec![
          arg.clone(),
          times(vec![
            sqrt_of(plus(vec![Expr::Integer(-1), arg.clone()])),
            sqrt_of(plus(vec![Expr::Integer(1), arg.clone()])),
          ]),
        ])),
        // ArcTanh[x] = -1/2 Log[1 - x] + 1/2 Log[1 + x]
        "ArcTanh" => plus(vec![
          times(vec![
            Expr::Integer(-1),
            half.clone(),
            log_of(plus(vec![Expr::Integer(1), neg(arg.clone())])),
          ]),
          times(vec![
            half.clone(),
            log_of(plus(vec![Expr::Integer(1), arg.clone()])),
          ]),
        ]),
        // ArcCoth[x] = -1/2 Log[1 - x^-1] + 1/2 Log[1 + x^-1]
        "ArcCoth" => {
          let x_inv = power(arg.clone(), Expr::Integer(-1));
          plus(vec![
            times(vec![
              Expr::Integer(-1),
              half.clone(),
              log_of(plus(vec![Expr::Integer(1), neg(x_inv.clone())])),
            ]),
            times(vec![
              half.clone(),
              log_of(plus(vec![Expr::Integer(1), x_inv])),
            ]),
          ])
        }
        // Tanh[x] = E^x/(E^(-x) + E^x) - E^(-x)/(E^(-x) + E^x)
        "Tanh" => {
          let e_x = power(e.clone(), arg.clone());
          let e_nx = power(e.clone(), neg(arg));
          let denom =
            power(plus(vec![e_nx.clone(), e_x.clone()]), Expr::Integer(-1));
          plus(vec![
            times(vec![e_x, denom.clone()]),
            times(vec![Expr::Integer(-1), e_nx, denom]),
          ])
        }
        // ArcSin[x] = -I Log[I x + Sqrt[1 - x^2]]
        // ArcCos[x] = Pi/2 + I Log[I x + Sqrt[1 - x^2]]
        "ArcSin" | "ArcCos" => {
          let log = log_of(plus(vec![
            times(vec![i.clone(), arg.clone()]),
            sqrt_of(plus(vec![
              Expr::Integer(1),
              times(vec![
                Expr::Integer(-1),
                power(arg.clone(), Expr::Integer(2)),
              ]),
            ])),
          ]));
          if name == "ArcSin" {
            times(vec![Expr::Integer(-1), i, log])
          } else {
            plus(vec![
              times(vec![half, const_expr("Pi")]),
              times(vec![i, log]),
            ])
          }
        }
        // ArcCsch[x] = Log[Sqrt[1 + x^-2] + 1/x]
        "ArcCsch" => {
          let x_inv = power(arg.clone(), Expr::Integer(-1));
          log_of(plus(vec![
            sqrt_of(plus(vec![
              Expr::Integer(1),
              power(arg.clone(), Expr::Integer(-2)),
            ])),
            x_inv,
          ]))
        }
        // ArcSech[x] = Log[Sqrt[-1 + 1/x] Sqrt[1 + 1/x] + 1/x]
        "ArcSech" => {
          let x_inv = power(arg.clone(), Expr::Integer(-1));
          log_of(plus(vec![
            times(vec![
              sqrt_of(plus(vec![Expr::Integer(-1), x_inv.clone()])),
              sqrt_of(plus(vec![Expr::Integer(1), x_inv.clone()])),
            ]),
            x_inv,
          ]))
        }
        // Coth[x] = (E^(-x) + E^x)/(-E^(-x) + E^x)
        "Coth" => {
          let e_x = power(e.clone(), arg.clone());
          let e_nx = power(e.clone(), neg(arg));
          times(vec![
            plus(vec![e_nx.clone(), e_x.clone()]),
            power(plus(vec![neg(e_nx), e_x]), Expr::Integer(-1)),
          ])
        }
        // Csch[x] = 2/(E^x - E^(-x))
        "Csch" => {
          let e_x = power(e.clone(), arg.clone());
          let e_nx = power(e.clone(), neg(arg));
          times(vec![
            Expr::Integer(2),
            power(plus(vec![e_x, neg(e_nx)]), Expr::Integer(-1)),
          ])
        }
        // The inverse functions in degrees: ArcFDegrees[x] = 180/Pi ArcF[x].
        _ if name.starts_with("Arc") && name.ends_with("Degrees") => {
          let radians = name.trim_end_matches("Degrees");
          let expanded = trig_to_exp_recursive_impl(
            &call1(radians, args[0].clone()),
            grouped,
          );
          if matches!(&expanded, Expr::FunctionCall { name: n, .. } if n == radians)
          {
            call1(name, arg)
          } else {
            call1(
              "Expand",
              times(vec![
                Expr::Integer(180),
                power(const_expr("Pi"), Expr::Integer(-1)),
                expanded,
              ]),
            )
          }
        }
        // A numeric function exposes its argument (`Log[Cos[x]]` is
        // `Log[(E^(-I*x) + E^(I*x))/2]`); other heads remain opaque.
        _ if crate::functions::predicate_ast::is_numeric_function(name) => {
          call1(name, trig_to_exp_recursive_impl(&args[0], true))
        }
        _ => expr.clone(),
      }
    }
    // Arithmetic and numeric-function heads expose their operands; other
    // heads remain opaque.
    Expr::FunctionCall { name, args }
      if !matches!(name.as_str(), "Plus" | "Times" | "Power")
        && crate::functions::predicate_ast::is_numeric_function(name) =>
    {
      Expr::FunctionCall {
        name: name.clone(),
        args: args
          .iter()
          .map(|arg| trig_to_exp_recursive_impl(arg, true))
          .collect(),
      }
    }
    Expr::FunctionCall { name, args }
      if matches!(name.as_str(), "Plus" | "Times" | "Power") =>
    {
      Expr::FunctionCall {
        name: name.clone(),
        args: args
          .iter()
          .map(|arg| trig_to_exp_recursive_impl(arg, grouped))
          .collect(),
      }
    }
    Expr::BinaryOp { op, left, right } => binop(
      *op,
      trig_to_exp_recursive_impl(left, grouped),
      trig_to_exp_recursive_impl(right, grouped),
    ),
    Expr::UnaryOp { op, operand } => Expr::UnaryOp {
      op: *op,
      operand: Box::new(trig_to_exp_recursive_impl(operand, grouped)),
    },
    Expr::List(items) => Expr::List(
      items
        .iter()
        .map(|arg| trig_to_exp_recursive_impl(arg, grouped))
        .collect(),
    ),
    _ => expr.clone(),
  }
}

fn power(base: Expr, exp: Expr) -> Expr {
  pow(base, exp)
}

fn log_of(arg: Expr) -> Expr {
  call1("Log", arg)
}

fn sqrt_of(arg: Expr) -> Expr {
  power(
    arg,
    call("Rational", vec![Expr::Integer(1), Expr::Integer(2)]),
  )
}

/// Kronecker symbol — generalization of Jacobi symbol to all integers
/// Count representations of n as sum of k squares (brute force recursion)
/// r_k(n), the number of ways to write n as a sum of k squares of integers
/// (signs and order counted). The sums of two, four and eight squares
/// have divisor formulas; any other k raises the theta series
/// 1 + 2 Σ q^(j²) to the k-th power, truncated past q^n. wolframscript
/// counts the empty sum of no squares as 0 even for n = 0.
fn squares_r(k: u64, n: i128) -> Result<num_bigint::BigInt, InterpreterError> {
  use num_bigint::BigInt;
  if n < 0 || k == 0 {
    return Ok(BigInt::from(0));
  }
  if n == 0 {
    return Ok(BigInt::from(1));
  }
  // From the prime factorization; scan 1..=n only if that is unavailable.
  let divisors: Vec<i128> =
    crate::functions::math_ast::divisors_u128(n as u128).map_or_else(
      || (1..=n).filter(|d| n % d == 0).collect(),
      |divs| divs.into_iter().map(|d| d as i128).collect(),
    );
  match k {
    // 4 (d1(n) - d3(n)), with di the divisors ≡ i mod 4
    2 => {
      let s: i128 = divisors
        .into_iter()
        .map(|d| match d % 4 {
          1 => 1,
          3 => -1,
          _ => 0,
        })
        .sum();
      return Ok(BigInt::from(4 * s));
    }
    // 8 Σ d over the divisors not divisible by 4
    4 => {
      let s: BigInt = divisors
        .into_iter()
        .filter(|d| d % 4 != 0)
        .map(BigInt::from)
        .sum();
      return Ok(s * 8);
    }
    // 16 Σ (-1)^(n+d) d³
    8 => {
      let s: BigInt = divisors
        .into_iter()
        .map(|d| {
          let cube = BigInt::from(d).pow(3);
          if (n + d) % 2 == 0 { cube } else { -cube }
        })
        .sum();
      return Ok(s * 16);
    }
    _ => {}
  }
  let n = usize::try_from(n).unwrap_or(usize::MAX);
  crate::evaluator::reserve_memory(
    (n as u128 + 1) * 3 * std::mem::size_of::<BigInt>() as u128,
  )?;
  // Truncated product of two series in q, keeping the powers 0 … n.
  let multiply = |a: &[BigInt], b: &[BigInt]| -> Vec<BigInt> {
    let mut out = vec![BigInt::from(0); n + 1];
    for (i, x) in a.iter().enumerate().filter(|(_, x)| *x != &BigInt::from(0)) {
      for (j, y) in b.iter().enumerate().take(n + 1 - i) {
        out[i + j] += x * y;
      }
    }
    out
  };
  let mut theta = vec![BigInt::from(0); n + 1];
  theta[0] = BigInt::from(1);
  let mut j = 1usize;
  while j * j <= n {
    theta[j * j] = BigInt::from(2);
    j += 1;
  }
  // Binary powering: about log2(k) products of truncated series.
  let mut result = vec![BigInt::from(0); n + 1];
  result[0] = BigInt::from(1);
  let mut base = theta;
  let mut e = k;
  while e > 0 {
    crate::evaluator::check_limits()?;
    if e & 1 == 1 {
      result = multiply(&result, &base);
    }
    e >>= 1;
    if e > 0 {
      base = multiply(&base, &base);
    }
  }
  Ok(result.swap_remove(n))
}

/// Apply an operation to both sides of a comparison/equation.
/// e.g. apply_to_sides(x == 2, 3, "Plus") => x + 3 == 2 + 3
fn apply_to_sides(relation: &Expr, value: &Expr, op: &str) -> Option<Expr> {
  if let Expr::Comparison {
    operands,
    operators,
  } = relation
  {
    let new_operands: Vec<Expr> = operands
      .iter()
      .map(|operand| call(op, vec![operand.clone(), value.clone()]))
      .collect();
    Some(Expr::Comparison {
      operands: new_operands,
      operators: operators.clone(),
    })
  } else {
    None
  }
}

/// Swap the direction of every inequality operator of a relation.
fn reverse_inequality(relation: Expr) -> Expr {
  // wolframscript keeps the operators and swaps the sides:
  // `DivideSides[x > 1, -2]` is `-1/2 > -1/2 x`, not `-1/2 x < -1/2`. An
  // equation (no ordering operator) keeps its sides.
  match &relation {
    Expr::Comparison {
      operands,
      operators,
    } if operators.iter().any(|op| {
      matches!(
        op,
        ComparisonOp::Less
          | ComparisonOp::Greater
          | ComparisonOp::LessEqual
          | ComparisonOp::GreaterEqual
      )
    }) =>
    {
      Expr::Comparison {
        operands: operands.iter().rev().cloned().collect(),
        operators: operators.iter().rev().copied().collect(),
      }
    }
    _ => relation,
  }
}

/// Scaling both sides of an inequality by a negative number reverses it.
fn reverse_if_negative(scaled: Expr, factor: &Expr) -> Expr {
  match crate::functions::math_ast::try_eval_to_f64(factor) {
    Some(v) if v < 0.0 => reverse_inequality(scaled),
    _ => scaled,
  }
}

/// True when `e` is a literal zero (integer or real).
fn is_zero_literal(e: &Expr) -> bool {
  matches!(e, Expr::Integer(0)) || matches!(e, Expr::Real(f) if *f == 0.0)
}

/// True when `e` is a numeric literal that is provably non-zero (so dividing by
/// it needs no `!= 0` guard). Rationals are stored as Rational[p, q].
fn is_nonzero_number(e: &Expr) -> bool {
  match e {
    Expr::Integer(n) => *n != 0,
    Expr::Real(f) => *f != 0.0,
    Expr::FunctionCall { name, args }
      if name == "Rational" && args.len() == 2 =>
    {
      matches!(&args[0], Expr::Integer(p) if *p != 0)
    }
    _ => false,
  }
}

/// Wrap the result of multiplying/dividing both sides of an equation by a
/// scalar in a `c != 0` guard when the scalar may be zero, matching
/// wolframscript: MultiplySides[a == b, c] -> Piecewise[{{a c == b c, c != 0}},
/// a == b]. A provably non-zero numeric scalar needs no guard, and only
/// equations are guarded (inequalities need sign-dependent reasoning that is
/// left to the plain scaled result).
/// DivideSides[rel, d] with the GenerateConditions `mode`. A nonzero
/// number d needs no condition (an inequality is reversed for a negative
/// one). Otherwise, with s the relation divided by d:
/// * `All` (the default): Piecewise[{{s, d != 0}}, rel] for an equation,
///   Piecewise[{{s, d > 0}, {s with its sides swapped, d < 0}}, rel] for an
///   inequality;
/// * `True`: ConditionalExpression[s, d != 0] / ConditionalExpression[s, d > 0];
/// * `Automatic`: s for an equation, the conditional form for an inequality;
/// * `False`: s; `None`: unevaluated (`Ok(None)`).
fn divide_sides(
  relation: &Expr,
  divisor: &Expr,
  mode: &Expr,
) -> Result<Option<Expr>, InterpreterError> {
  let Expr::Comparison {
    operands,
    operators,
  } = relation
  else {
    return Ok(None);
  };
  if operands.len() != 2 || is_zero_literal(divisor) {
    return Ok(None);
  }
  let is_equation = operators.first() == Some(&ComparisonOp::Equal);
  let is_inequality = matches!(
    operators.first(),
    Some(
      ComparisonOp::Less
        | ComparisonOp::LessEqual
        | ComparisonOp::Greater
        | ComparisonOp::GreaterEqual
    )
  );
  if !is_equation && !is_inequality {
    return Ok(None);
  }
  let mode = match mode {
    Expr::Identifier(m)
      if matches!(m.as_str(), "All" | "True" | "Automatic" | "False") =>
    {
      m.as_str()
    }
    _ => return Ok(None),
  };
  let inv = pow(divisor.clone(), Expr::Integer(-1));
  let Some(scaled) = apply_to_sides(relation, &inv, "Times") else {
    return Ok(None);
  };
  if is_nonzero_number(divisor) {
    return evaluate_expr_to_expr(&reverse_if_negative(scaled, divisor))
      .map(Some);
  }
  let scaled = evaluate_expr_to_expr(&scaled)?;
  let condition = |op: ComparisonOp| Expr::Comparison {
    operands: vec![divisor.clone(), Expr::Integer(0)],
    operators: vec![op],
  };
  let main_condition = if is_equation {
    condition(ComparisonOp::NotEqual)
  } else {
    condition(ComparisonOp::Greater)
  };
  let conditional = || {
    call(
      "ConditionalExpression",
      vec![scaled.clone(), main_condition.clone()],
    )
  };
  let result = match (mode, is_equation) {
    ("False", _) | ("Automatic", true) => scaled.clone(),
    ("True", _) | ("Automatic", false) => conditional(),
    (_, true) => call(
      "Piecewise",
      vec![
        Expr::List(
          vec![Expr::List(vec![scaled.clone(), main_condition].into())].into(),
        ),
        relation.clone(),
      ],
    ),
    (_, false) => {
      let swapped = match &scaled {
        Expr::Comparison {
          operands,
          operators,
        } => Expr::Comparison {
          operands: operands.iter().rev().cloned().collect(),
          operators: operators.clone(),
        },
        other => other.clone(),
      };
      call(
        "Piecewise",
        vec![
          Expr::List(
            vec![
              Expr::List(vec![scaled.clone(), main_condition].into()),
              Expr::List(vec![swapped, condition(ComparisonOp::Less)].into()),
            ]
            .into(),
          ),
          relation.clone(),
        ],
      )
    }
  };
  evaluate_expr_to_expr(&result).map(Some)
}

fn guard_equation_scale(
  relation: &Expr,
  scalar: &Expr,
  scaled: Expr,
) -> Result<Expr, InterpreterError> {
  let is_equation = matches!(
    relation,
    Expr::Comparison { operands, operators }
      if operands.len() == 2
        && operators.first() == Some(&ComparisonOp::Equal)
  );
  if !is_equation || is_nonzero_number(scalar) {
    return Ok(scaled);
  }
  let cond = Expr::Comparison {
    operands: vec![scalar.clone(), Expr::Integer(0)],
    operators: vec![ComparisonOp::NotEqual],
  };
  let branch = Expr::List(vec![scaled, cond].into());
  let pw = call(
    "Piecewise",
    vec![Expr::List(vec![branch].into()), relation.clone()],
  );
  evaluate_expr_to_expr(&pw)
}

/// Per-operand combiner for the `*Sides` family.
#[derive(Clone, Copy)]
enum SideOp {
  Add,
  Subtract,
  Multiply,
  Divide,
}

/// Handle the case where the second argument of a `*Sides` function is itself
/// a two-sided equation `c == d`: the corresponding sides are combined, so
/// e.g. SubtractSides[a == b, c == d] -> a - c == b - d. For DivideSides the
/// result is guarded by `c != 0`, matching wolframscript. Returns None unless
/// both relations have exactly two operands and the second is an equation.
fn pair_sides(relation: &Expr, second: &Expr, op: SideOp) -> Option<Expr> {
  let (
    Expr::Comparison {
      operands,
      operators,
    },
    Expr::Comparison {
      operands: v_ops,
      operators: v_operators,
    },
  ) = (relation, second)
  else {
    return None;
  };
  if operands.len() != 2 || v_ops.len() != 2 {
    return None;
  }
  if v_operators.first() != Some(&ComparisonOp::Equal)
    || matches!(op, SideOp::Multiply)
      && operators.first() != Some(&ComparisonOp::Equal)
  {
    return pair_with_inequality(relation, second, op);
  }
  // Multiplying/dividing an inequality requires sign-dependent reasoning
  // (the direction can flip), which Wolfram expresses with a larger
  // Piecewise. Only handle the clean case where the first relation is an
  // equation; Add/Subtract preserve any relation's direction.
  if matches!(op, SideOp::Multiply | SideOp::Divide)
    && operators.first() != Some(&ComparisonOp::Equal)
  {
    return None;
  }

  let combine = |a: &Expr, b: &Expr| -> Expr {
    match op {
      SideOp::Add => plus(vec![a.clone(), b.clone()]),
      SideOp::Subtract => plus(vec![a.clone(), neg(b.clone())]),
      SideOp::Multiply => times(vec![a.clone(), b.clone()]),
      SideOp::Divide => {
        times(vec![a.clone(), pow(b.clone(), Expr::Integer(-1))])
      }
    }
  };

  let paired = Expr::Comparison {
    operands: vec![
      combine(&operands[0], &v_ops[0]),
      combine(&operands[1], &v_ops[1]),
    ],
    operators: operators.clone(),
  };

  match op {
    // Dividing by `c` is only reversible when c != 0, so guard it like
    // wolframscript: Piecewise[{{paired, c != 0}}, relation].
    SideOp::Divide => {
      let cond = Expr::Comparison {
        operands: vec![v_ops[0].clone(), Expr::Integer(0)],
        operators: vec![ComparisonOp::NotEqual],
      };
      let branch = Expr::List(vec![paired, cond].into());
      Some(call(
        "Piecewise",
        vec![Expr::List(vec![branch].into()), relation.clone()],
      ))
    }
    _ => Some(paired),
  }
}

/// The message for two relations whose sides cannot be combined, if any.
fn sides_refused(name: &str, relation: &Expr, second: &Expr) -> Option<String> {
  let (
    Expr::Comparison {
      operands,
      operators,
    },
    Expr::Comparison {
      operands: others,
      operators: other_operators,
    },
  ) = (relation, second)
  else {
    return None;
  };
  let ordered = |op: &ComparisonOp| {
    !matches!(op, ComparisonOp::Equal | ComparisonOp::NotEqual)
  };
  let verb = match name {
    "AddSides" => "added",
    "SubtractSides" => "subtracted",
    "MultiplySides" if operators.iter().chain(other_operators).all(ordered) => {
      return Some(
        "MultiplySides::ineq: Cannot multiply inequalities unless all terms \
         have equal nonzero signs."
          .to_string(),
      );
    }
    "DivideSides" if other_operators.iter().all(ordered) => {
      return Some(
        "DivideSides::ineq: Cannot divide by an inequality unless all terms \
         have equal nonzero signs."
          .to_string(),
      );
    }
    _ => return None,
  };
  if operands.len() != others.len() {
    return Some(crate::syntax::format_message_slots(
      &format!(
        "{name}::eqlen: Equations or inequalities {{}} and {{}} have \
         different lengths and cannot be {verb}."
      ),
      &[relation, second],
    ));
  }
  let unequal = |ops: &[ComparisonOp]| ops.contains(&ComparisonOp::NotEqual);
  (unequal(operators) && other_operators.iter().all(ordered)
    || unequal(other_operators) && operators.iter().all(ordered))
  .then(|| {
    "AddSides::iuneq: Cannot add sides of an inequation and an inequality."
      .to_string()
  })
}

/// Two relations of which one at least is an inequality, side by side.
/// `AddSides[c < d, a > b]` is `b + c < a + d`, and multiplying an equation
/// and an inequality depends on the sign of the equal sides.
fn pair_with_inequality(
  relation: &Expr,
  second: &Expr,
  op: SideOp,
) -> Option<Expr> {
  use ComparisonOp::{Equal, Greater, GreaterEqual, Less, LessEqual, NotEqual};
  let (
    Expr::Comparison {
      operands,
      operators,
    },
    Expr::Comparison {
      operands: others,
      operators: other_operators,
    },
  ) = (relation, second)
  else {
    return None;
  };
  let (&[first], &[other]) = (&operators[..], &other_operators[..]) else {
    return None;
  };
  let (left, right) = (operands[0].clone(), operands[1].clone());
  let (a, b) = (others[0].clone(), others[1].clone());
  let compare = |l: Expr, op: ComparisonOp, r: Expr| Expr::Comparison {
    operands: vec![l, r],
    operators: vec![op],
  };
  if matches!(op, SideOp::Multiply) {
    // The equal sides decide.
    let (c, d, a, b, order) = if first == Equal {
      (left, right, a, b, other)
    } else if other == Equal {
      (a, b, left, right, first)
    } else {
      return None;
    };
    if !matches!(order, Less | LessEqual | Greater | GreaterEqual) {
      return None;
    }
    let (ac, bd) = (times2(a, c.clone()), times2(b, d));
    let zero = Expr::Integer(0);
    let case = |value: Expr, sign: ComparisonOp| {
      Expr::List(vec![value, compare(c.clone(), sign, zero.clone())].into())
    };
    return Some(call(
      "Piecewise",
      vec![
        Expr::List(
          vec![
            case(compare(ac.clone(), order, bd.clone()), Greater),
            case(compare(bd.clone(), order, ac.clone()), Less),
          ]
          .into(),
        ),
        compare(ac, Equal, bd),
      ],
    ));
  }
  let direction = |op: ComparisonOp| match op {
    Less | LessEqual => Some(true),
    Greater | GreaterEqual => Some(false),
    _ => None,
  };
  let subtract = match op {
    SideOp::Add => false,
    SideOp::Subtract => true,
    _ => return None,
  };
  let combined = match (first, other) {
    (Equal, o) | (o, Equal) => o,
    (NotEqual, _) | (_, NotEqual) => return None,
    (LessEqual, Less) => Less,
    (GreaterEqual, Greater) => Greater,
    // A strict relation makes the result strict.
    (Less | LessEqual, Less | Greater) => Less,
    (Greater | GreaterEqual, Less | Greater) => Greater,
    (o, _) => o,
  };
  // The sides of the second relation change places when it runs the other
  // way.
  let swap = match (direction(first), direction(other)) {
    (Some(x), Some(y)) => (x != y) != subtract,
    (None, Some(_)) => subtract,
    _ => false,
  };
  let (a, b) = if swap { (b, a) } else { (a, b) };
  let signed = |e: Expr| if subtract { neg(e) } else { e };
  Some(compare(
    plus2(left, signed(a)),
    combined,
    plus2(right, signed(b)),
  ))
}

/// Apply a per-channel min (`use_min = true`) or max filter to an
/// Image using a (2r+1)×(2r+1) window clipped at image boundaries.
/// Returns None when `data` isn't an Image or `radius` isn't a
/// non-negative integer-like value.
fn image_min_max_filter(
  data: &Expr,
  radius: &Expr,
  use_min: bool,
) -> Option<Expr> {
  let Expr::Image {
    color_space: _,
    display_size: _,
    width,
    height,
    channels,
    data: pixels,
    image_type,
  } = data
  else {
    return None;
  };
  let r = match radius {
    Expr::Integer(n) if *n >= 0 => *n as usize,
    Expr::Real(f) if *f >= 0.0 => f.round() as usize,
    _ => return None,
  };
  let w = *width as usize;
  let h = *height as usize;
  let ch = *channels as usize;
  let mut new_data = vec![0.0_f64; pixels.len()];
  for c_idx in 0..ch {
    for y in 0..h {
      for x in 0..w {
        let y0 = y.saturating_sub(r);
        let y1 = (y + r).min(h - 1);
        let x0 = x.saturating_sub(r);
        let x1 = (x + r).min(w - 1);
        let mut best = pixels[(y0 * w + x0) * ch + c_idx];
        for yy in y0..=y1 {
          for xx in x0..=x1 {
            let v = pixels[(yy * w + xx) * ch + c_idx];
            if use_min {
              if v < best {
                best = v;
              }
            } else if v > best {
              best = v;
            }
          }
        }
        new_data[(y * w + x) * ch + c_idx] = best;
      }
    }
  }
  Some(Expr::Image {
    color_space: None,
    display_size: None,
    width: *width,
    height: *height,
    channels: *channels,
    data: std::sync::Arc::new(new_data),
    image_type: *image_type,
  })
}

/// Standardize[data] — subtract mean and divide by standard deviation
/// Standardize[data, f1, f2] — use f1 for location and f2 for scale
fn standardize_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let data = &args[0];
  let Expr::List(items) = data else {
    crate::emit_message(
      "Standardize::vectmat: The first argument is expected to be a vector or matrix.",
    );
    return Ok(unevaluated("Standardize", args));
  };

  let matrix_width = match items.first() {
    Some(Expr::List(row)) => Some(row.len()),
    _ => None,
  };
  let valid_shape = items.iter().all(|item| match (matrix_width, item) {
    (Some(width), Expr::List(row)) => {
      row.len() == width
        && row.iter().all(|entry| !matches!(entry, Expr::List(_)))
    }
    (None, Expr::List(_)) | (Some(_), _) => false,
    (None, _) => true,
  });
  if !valid_shape {
    crate::emit_message(
      "Standardize::vectmat: The first argument is expected to be a vector or matrix.",
    );
    return Ok(unevaluated("Standardize", args));
  }
  if args.len() == 1 && items.len() < 2 {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      "Standardize::shlen: The argument ",
      data,
      " should have at least two elements.",
    ));
    return Ok(unevaluated("Standardize", args));
  }
  if items.is_empty() || matrix_width == Some(0) {
    return Ok(data.clone());
  }

  let location_function = args
    .get(1)
    .cloned()
    .unwrap_or_else(|| Expr::Identifier("Mean".into()));
  let scale_function = args
    .get(2)
    .cloned()
    .unwrap_or_else(|| Expr::Identifier("StandardDeviation".into()));
  // A literal zero-valued pure function simplifies to a reciprocal pole
  // before the statistic is applied; data-dependent zero results are invalid.
  let constant_zero_scale = match &scale_function {
    Expr::Function { body } | Expr::NamedFunction { body, .. } => {
      is_expr_zero(&crate::functions::polynomial_ast::expand_and_combine(body))
    }
    _ => false,
  };
  let columns: Vec<Expr> = if let Some(width) = matrix_width {
    (0..width)
      .map(|column| {
        Expr::List(
          items
            .iter()
            .map(|row| {
              let Expr::List(entries) = row else {
                unreachable!()
              };
              entries[column].clone()
            })
            .collect(),
        )
      })
      .collect()
  } else {
    vec![data.clone()]
  };
  let mut locations = Vec::new();
  let mut scales = Vec::new();
  for column in &columns {
    locations.push(crate::functions::list_helpers_ast::apply_func_ast(
      &location_function,
      column,
    )?);
    scales.push(crate::functions::list_helpers_ast::apply_func_ast(
      &scale_function,
      column,
    )?);
  }
  let invalid_location =
    locations.iter().any(|value| matches!(value, Expr::List(_)));
  let invalid_scale = scales.iter().any(|value| {
    matches!(value, Expr::List(_))
      || (!constant_zero_scale && is_expr_zero(value))
  });
  if invalid_location || invalid_scale {
    let (kind, function, problem) = if invalid_location {
      ("loc", &location_function, "a list")
    } else {
      ("scl", &scale_function, "a list or zero")
    };
    let (tag_suffix, suffix) = if matrix_width.is_some() {
      ("2", " for one or more of the columns")
    } else {
      ("", "")
    };
    let function_kind = if invalid_location {
      "location"
    } else {
      "scale"
    };
    crate::emit_message(&crate::syntax::format_message_with_expr(
      &format!(
        "Standardize::{kind}{tag_suffix}: The {function_kind} function "
      ),
      function,
      &format!(" evaluated to {problem}{suffix}."),
    ));
    return Ok(unevaluated("Standardize", args));
  }
  let zero_scale = scales.iter().any(is_expr_zero);
  let (location, scale) = if matrix_width.is_some() {
    (Expr::List(locations.into()), Expr::List(scales.into()))
  } else {
    (locations.remove(0), scales.remove(0))
  };
  // A custom zero scale is evaluated as a reciprocal once, before threading
  // the product over the data, matching Power::infy and Infinity::indet.
  let reciprocal = if zero_scale {
    Some(crate::evaluator::evaluate_function_call_ast(
      "Power",
      &[scale.clone(), Expr::Integer(-1)],
    )?)
  } else {
    None
  };

  // Compute (x - location) / scale for each element
  // Use evaluate_function_call_ast to call Subtract and Divide
  let mut result = Vec::new();
  for item in items {
    let diff = crate::evaluator::evaluate_function_call_ast(
      "Subtract",
      &[item.clone(), location.clone()],
    )?;
    let standardized = if let Some(inverse) = &reciprocal {
      crate::evaluator::evaluate_function_call_ast(
        "Times",
        &[diff, inverse.clone()],
      )?
    } else {
      crate::evaluator::evaluate_function_call_ast(
        "Divide",
        &[diff, scale.clone()],
      )?
    };
    result.push(standardized);
  }
  Ok(Expr::List(result.into()))
}

/// The nesting depth of a rectangular array: 1 for a flat list, 2 for a
/// list of lists, and so on.
fn array_rank(expr: &Expr) -> usize {
  match expr {
    Expr::List(items) => 1 + items.first().map_or(0, array_rank),
    _ => 0,
  }
}

/// Resample `elems` to `n` points by linear interpolation between the
/// endpoints, keeping exact arithmetic. The elements may themselves be
/// lists: Plus and Times thread, so interpolating whole rows works.
fn resample_axis(elems: &[Expr], n: usize) -> Vec<Expr> {
  let m = elems.len();
  if n == 0 || m == 0 {
    return Vec::new();
  }
  if n == 1 || m == 1 {
    return vec![elems[0].clone(); n];
  }
  let mut result = Vec::with_capacity(n);
  for i in 0..n {
    // Output index i maps to input coordinate i (m-1) / (n-1).
    let numer = i as i128 * (m as i128 - 1);
    let denom = n as i128 - 1;
    let index = (numer / denom) as usize;
    let numer = numer % denom;
    if numer == 0 {
      result.push(elems[index].clone());
      continue;
    }
    let frac =
      call("Rational", vec![Expr::Integer(numer), Expr::Integer(denom)]);
    let diff = plus(vec![elems[index + 1].clone(), neg(elems[index].clone())]);
    let interp = plus(vec![elems[index].clone(), times(vec![frac, diff])]);
    result.push(evaluate_expr_to_expr(&interp).unwrap_or(interp));
  }
  result
}

/// Resample every axis of a nested array, outermost first.
fn resample_array(expr: &Expr, dims: &[usize]) -> Expr {
  let (Some(&count), Expr::List(elems)) = (dims.first(), expr) else {
    return expr.clone();
  };
  let outer = resample_axis(elems, count);
  Expr::List(
    outer
      .iter()
      .map(|child| resample_array(child, &dims[1..]))
      .collect::<Vec<_>>()
      .into(),
  )
}

/// Decimal degrees as whole degrees, whole minutes and the remaining
/// seconds, each carrying the sign of the angle.
fn dms_parts_f64(total_deg: f64) -> (i128, i128, f64) {
  let sign = if total_deg < 0.0 { -1.0 } else { 1.0 };
  let abs_deg = total_deg.abs();
  let d_part = abs_deg.trunc();
  let min_total = (abs_deg - d_part) * 60.0;
  let m_part = min_total.trunc();
  let s_part = (min_total - m_part) * 60.0;
  (
    (sign * d_part) as i128,
    (sign * m_part) as i128,
    sign * s_part,
  )
}

/// The modulus of a `Modulus -> m` option with a positive integer m.
fn modulus_option(opt: &Expr) -> Option<i128> {
  match opt {
    Expr::Rule {
      pattern,
      replacement,
    } if matches!(pattern.as_ref(), Expr::Identifier(n) if n == "Modulus") => {
      match replacement.as_ref() {
        Expr::Integer(m) if *m != 0 => m.checked_abs(),
        _ => None,
      }
    }
    _ => None,
  }
}

/// The entry `r[i][j]` of a matrix, with a sign.
type SignedEntry = (f64, usize, usize);

/// An angle read off from the entries of a rotation matrix.
#[derive(Clone, Copy)]
enum EulerAngle {
  Zero,
  ArcCos(SignedEntry),
  ArcSin(SignedEntry),
  /// The angle with this sine and cosine, up to a common factor.
  ArcTan(SignedEntry, SignedEntry),
}

impl EulerAngle {
  fn value(self, r: &[[f64; 3]; 3]) -> f64 {
    let entry = |(sign, i, j): SignedEntry| sign * r[i][j];
    match self {
      Self::Zero => 0.0,
      Self::ArcCos(c) => entry(c).clamp(-1.0, 1.0).acos(),
      Self::ArcSin(s) => entry(s).clamp(-1.0, 1.0).asin(),
      Self::ArcTan(y, x) => entry(y).atan2(entry(x)),
    }
  }
}

/// The message about a matrix of numbers that is no rotation matrix.
fn no_rotation_matrix(name: &str, matrix: &Expr) -> Option<String> {
  let Expr::List(rows) = matrix else {
    return None;
  };
  let mut cells: Vec<&Expr> = Vec::new();
  for row in rows {
    let Expr::List(items) = row else {
      return None;
    };
    cells.extend(items.iter());
  }
  let shaped = rows.len() == 3
    && rows
      .iter()
      .all(|r| matches!(r, Expr::List(items) if items.len() == 3));
  if shaped {
    let values: Vec<f64> = cells
      .iter()
      .map(|c| crate::functions::math_ast::try_eval_to_f64(c))
      .collect::<Option<_>>()?;
    let at = |i: usize, j: usize| values[3 * i + j];
    let orthogonal = (0..3).all(|i| {
      (0..3).all(|j| {
        let dot: f64 = (0..3).map(|k| at(i, k) * at(j, k)).sum();
        (dot - f64::from(u8::from(i == j))).abs() < 1e-12
      })
    });
    let determinant: f64 = (0..3)
      .map(|j| {
        let (k, l) = ((j + 1) % 3, (j + 2) % 3);
        at(0, j) * (at(1, k) * at(2, l) - at(1, l) * at(2, k))
      })
      .sum();
    if orthogonal && determinant > 0.0 {
      return None;
    }
  }
  Some(crate::syntax::format_message_slots(
    &format!("{name}::rotm: {{}} is not a 3 x 3 rotation matrix."),
    &[matrix],
  ))
}

/// Angles (α, β, γ) with R = R_a(α).R_b(β).R_c(γ) for the axis sequence
/// {a, b, c} (1-based), where R_k(θ) is the rotation by θ about axis k.
/// Proper sequences (a == c) give β in [0, π]; Tait–Bryan sequences give β
/// in [-π/2, π/2]. At a gimbal lock γ is taken as 0.
fn euler_angles_from_matrix(
  r: &[[f64; 3]; 3],
  seq: [usize; 3],
) -> [EulerAngle; 3] {
  use EulerAngle::{ArcCos, ArcSin, ArcTan, Zero};
  let (a, b, c) = (seq[0] - 1, seq[1] - 1, seq[2] - 1);
  // The index of the axis other than i and j, and the sign of e_i × e_j
  // relative to it.
  let other = |i: usize, j: usize| 3 - i - j;
  let cross_sign = |i: usize, j: usize| -> f64 {
    if (j + 3 - i) % 3 == 1 { 1.0 } else { -1.0 }
  };
  const EPS: f64 = 1e-10;
  if a == c {
    // d = e_b × e_a = sd e_w; e_a × d = sd (e_a × e_w) = sq e_b.
    let w = other(a, b);
    let sd = cross_sign(b, a);
    let sq = sd * cross_sign(a, w);
    let beta = ArcCos((1.0, a, a));
    if beta.value(r).sin().abs() < EPS {
      // R d = cos α d + sin α (e_a × d), negated when β = π.
      let flip = if r[a][a] < 0.0 { -1.0 } else { 1.0 };
      return [ArcTan((flip * sq * sd, b, w), (flip, w, w)), beta, Zero];
    }
    // R e_a has the components along d and e_a × d; row a is
    // R^T e_a = cos β e_a − sin β cos γ d + sin β sin γ (e_a × d).
    [
      ArcTan((sq, b, a), (sd, w, a)),
      beta,
      ArcTan((sq, a, b), (-sd, a, w)),
    ]
  } else {
    let s = cross_sign(b, c); // e_b × e_c = s e_a
    let beta = ArcSin((s, a, c));
    if beta.value(r).cos().abs() < EPS {
      return [ArcTan((s, c, b), (1.0, b, b)), beta, Zero];
    }
    [
      ArcTan((-s, b, c), (1.0, c, c)),
      beta,
      ArcTan((-s, a, b), (1.0, a, a)),
    ]
  }
}

/// `name[m]` for a matrix m: the matrix whose (i, j) entry is
/// `name[column i, column j]`. A SparseArray is expanded first; anything
/// that is not a rectangular matrix stays unevaluated.
fn pairwise_column_statistic(
  name: &str,
  m: &Expr,
) -> Result<Expr, InterpreterError> {
  let dense = if matches!(m, Expr::FunctionCall { name: h, .. } if h == "SparseArray")
  {
    crate::evaluator::evaluate_expr_to_expr(&call1("Normal", m.clone()))?
  } else {
    m.clone()
  };
  let uneval = || Ok(call1(name, m.clone()));
  let Expr::List(rows) = &dense else {
    if name == "SpearmanRho" && !matches!(m, Expr::Identifier(_)) {
      crate::emit_message(
        "SpearmanRho::rctneqln: The arguments to SpearmanRho are not a pair \
         of vectors or matrices of equal length.",
      );
    }
    return uneval();
  };
  // A vector goes with itself.
  if !rows.iter().any(|r| matches!(r, Expr::List(_))) {
    if rows.len() < 2
      || !rows
        .iter()
        .all(crate::functions::predicate_ast::is_numeric_q)
    {
      crate::emit_message(&format!(
        "{name}::rctneqln: The arguments to {name} are not a pair of vectors \
         or matrices of equal length."
      ));
      return uneval();
    }
    return crate::evaluator::evaluate_expr_to_expr(&call(
      name,
      vec![dense.clone(), dense],
    ));
  }
  let mut width = None;
  for row in rows {
    let Expr::List(r) = row else {
      return uneval();
    };
    if r.is_empty() || width.is_some_and(|w| w != r.len()) {
      // Rows without entries (`{{}}`) or of unequal lengths make no pairs.
      crate::emit_message(&format!(
        "{name}::rctneqln: The arguments to {name} are not a pair of vectors \
         or matrices of equal length."
      ));
      return uneval();
    }
    width = Some(r.len());
  }
  let Some(width) = width else {
    return uneval();
  };
  let columns: Vec<Expr> = (0..width)
    .map(|j| {
      Expr::List(
        rows
          .iter()
          .map(|row| match row {
            Expr::List(r) => r[j].clone(),
            _ => unreachable!(),
          })
          .collect(),
      )
    })
    .collect();
  let mut out = Vec::with_capacity(width);
  // The matrix is symmetric, and every column agrees with itself.
  for (i, ci) in columns.iter().enumerate() {
    let mut row: Vec<Expr> = Vec::with_capacity(width);
    for (j, cj) in columns.iter().enumerate() {
      if i == j && matches!(name, "SpearmanRho" | "KendallTau") {
        row.push(Expr::Integer(1));
        continue;
      }
      if let Some(Expr::List(above)) = out.get(j) {
        row.push(above[i].clone());
        continue;
      }
      row.push(crate::evaluator::evaluate_expr_to_expr(&call(
        name,
        vec![ci.clone(), cj.clone()],
      ))?);
    }
    out.push(Expr::List(row.into()));
  }
  Ok(Expr::List(out.into()))
}

/// RandomVariate[dist, WorkingPrecision -> p] and
/// RandomVariate[dist, n | {n1, …}, WorkingPrecision -> p]: each sample is
/// N[Quantile[dist, u], p] for a uniformly random exact level u with p + 10
/// digits. Distributions whose quantile does not evaluate to a number at
/// that precision stay unevaluated.
fn random_variate_working_precision(
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  let eval = |e: Expr| crate::evaluator::evaluate_expr_to_expr(&e);
  let Some((_, prec, _)) =
    crate::functions::expr_form::rule_parts(&args[args.len() - 1])
  else {
    return Ok(unevaluated("RandomVariate", args));
  };
  let digits = match prec {
    Expr::Integer(p) if *p >= 1 => *p,
    Expr::Real(p) if *p >= 1.0 => p.ceil() as i128,
    _ => return Ok(unevaluated("RandomVariate", args)),
  };
  let dims: Vec<i128> = match args.get(1) {
    Some(_) if args.len() == 2 => Vec::new(),
    Some(Expr::Integer(n)) if *n >= 0 => vec![*n],
    Some(Expr::List(ns)) => {
      let mut out = Vec::new();
      for n in ns {
        match n {
          Expr::Integer(k) if *k >= 0 => out.push(*k),
          _ => return Ok(unevaluated("RandomVariate", args)),
        }
      }
      out
    }
    _ => return Ok(unevaluated("RandomVariate", args)),
  };
  let total: i128 = dims.iter().product();
  // The level u is built from base-10^9 random digits (the range of a
  // single RandomInteger call stays within machine integers).
  let chunks = (digits + 10 + 8) / 9;
  let mut samples = Vec::with_capacity(total.max(1) as usize);
  for _ in 0..total.max(1) {
    let mut terms = Vec::with_capacity(chunks as usize);
    for k in 1..=chunks {
      let digit = eval(call1("RandomInteger", Expr::Integer(999_999_999)))?;
      terms.push(call(
        "Times",
        vec![
          digit,
          call(
            "Power",
            vec![Expr::Integer(1_000_000_000), Expr::Integer(-k)],
          ),
        ],
      ));
    }
    let u = eval(call("Plus", terms))?;
    let q = eval(call("Quantile", vec![args[0].clone(), u]))?;
    // Discrete distributions give exact integers whatever the precision.
    if matches!(q, Expr::Integer(_)) {
      samples.push(q);
      continue;
    }
    let x = eval(call("N", vec![q, prec.clone()]))?;
    if !matches!(x, Expr::Integer(_) | Expr::Real(_) | Expr::BigFloat(..)) {
      return Ok(unevaluated("RandomVariate", args));
    }
    samples.push(x);
  }
  if args.len() == 2 {
    return Ok(samples.pop().expect("one sample"));
  }
  let flat = Expr::List(samples.into());
  if dims.len() == 1 {
    return Ok(flat);
  }
  eval(call(
    "ArrayReshape",
    vec![
      flat,
      Expr::List(dims.into_iter().map(Expr::Integer).collect()),
    ],
  ))
}

/// `f[..., -x, ...]` → `±f[..., x, ...]` for the special functions that
/// are odd or even in one argument, as wolframscript rewrites them for a
/// negated symbolic argument and a negative exact number alike
/// (`JacobiDS[-3/2, m]` → `-JacobiDS[3/2, m]`, `CosDegrees[-1]` →
/// `CosDegrees[1]`). Inexact arguments keep their numeric paths. The
/// Kelvin functions of an integer order n reflect the order with sign
/// (-1)^n, and Ber/Bei and ParabolicCylinderD of an integer order n ≥ 0
/// reflect the argument with sign (-1)^n.
fn parity_reflection(
  name: &str,
  args: &[Expr],
) -> Option<Result<Expr, InterpreterError>> {
  let int_arg = |e: &Expr| match e {
    Expr::Integer(n) => Some(*n),
    _ => None,
  };
  // These go by the imaginary part of a complex number, not by the sign of
  // its leading term.
  if matches!(
    name,
    "FresnelC" | "FresnelS" | "SinIntegral" | "SinhIntegral" | "Sinc"
  ) && args.len() == 1
    && crate::functions::math_ast::numeric_utils::try_extract_complex_f64(
      &args[0],
    )
    .is_some_and(|(re, im)| re != 0.0 && im != 0.0)
  {
    return None;
  }
  let (idx, odd) = match (name, args.len()) {
    (
      "JacobiSN" | "JacobiSD" | "JacobiSC" | "JacobiNS" | "JacobiDS"
      | "JacobiCS" | "JacobiEpsilon" | "JacobiAmplitude" | "JacobiZeta"
      | "InverseJacobiSN" | "InverseJacobiSD" | "InverseJacobiSC"
      | "InverseJacobiNS" | "InverseJacobiDS" | "InverseJacobiCS",
      2,
    ) => (0, true),
    (
      "JacobiCN" | "JacobiDN" | "JacobiCD" | "JacobiDC" | "JacobiNC"
      | "JacobiND",
      2,
    ) => (0, false),
    (
      "SinDegrees" | "TanDegrees" | "CscDegrees" | "CotDegrees" | "DawsonF"
      | "FresnelC" | "FresnelS",
      1,
    ) => (0, true),
    ("CosDegrees" | "SecDegrees" | "KelvinBer" | "KelvinBei", 1) => (0, false),
    ("NevilleThetaS" | "EllipticF" | "EllipticE", 2) => (0, true),
    ("EllipticPi", 3) => (1, true),
    ("NevilleThetaC" | "NevilleThetaD" | "NevilleThetaN", 2) => (0, false),
    // Heads whose own code takes the sign out of `-x`: only a sum with a
    // leading negative term is reflected here.
    (
      "ArcSin" | "ArcTan" | "ArcCot" | "ArcCsc" | "ArcSinh" | "ArcTanh"
      | "ArcCoth" | "ArcCsch" | "Erf" | "Erfi" | "Gudermannian" | "SinIntegral"
      | "SinhIntegral" | "Round" | "IntegerPart" | "FractionalPart"
      | "ArcSinDegrees" | "ArcTanDegrees",
      1,
    ) if crate::functions::math_ast::negated_leading_negative_sum(&args[0])
      .is_some() =>
    {
      (0, true)
    }
    ("Sinc" | "Haversine", 1)
      if crate::functions::math_ast::negated_leading_negative_sum(&args[0])
        .is_some() =>
    {
      (0, false)
    }
    // H_n(-z) = (-1)^(n+1) H_n(z), and the same for L_n.
    ("StruveH" | "StruveL", 2) if int_arg(&args[0]).is_some() => {
      (1, int_arg(&args[0]).unwrap() % 2 == 0)
    }
    ("BesselJ" | "BesselI", 2)
      if int_arg(&args[0]).is_some()
        && crate::functions::math_ast::negated_leading_negative_sum(
          &args[1],
        )
        .is_some() =>
    {
      (1, int_arg(&args[0]).unwrap() % 2 != 0)
    }
    // (Not at 0, where only the negative orders are poles.)
    ("KelvinBer" | "KelvinBei" | "KelvinKer" | "KelvinKei", 2)
      if int_arg(&args[0]).is_some_and(|n| n < 0)
        && !matches!(&args[1], Expr::Integer(0)) =>
    {
      (0, int_arg(&args[0]).unwrap() % 2 != 0)
    }
    ("KelvinBer" | "KelvinBei" | "ParabolicCylinderD", 2)
      if int_arg(&args[0]).is_some_and(|n| n >= 0) =>
    {
      (1, int_arg(&args[0]).unwrap() % 2 != 0)
    }
    _ => return None,
  };
  let arg = &args[idx];
  // An inexact argument evaluates, unless another one is symbolic
  // (`JacobiSN[-0.1, m]` is `-JacobiSN[0.1, m]`).
  if crate::syntax::contains_inexact(arg)
    && args
      .iter()
      .all(crate::functions::predicate_ast::is_numeric_q)
  {
    return None;
  }
  let pos = match arg {
    Expr::Real(v) if *v < 0.0 => Expr::Real(-v),
    _ => crate::functions::math_ast::strip_negation(arg).or_else(|| {
      crate::functions::math_ast::negated_leading_negative_sum(arg)
    })?,
  };
  let mut new_args = args.to_vec();
  new_args[idx] = pos;
  let inner =
    match crate::evaluator::evaluate_function_call_ast(name, &new_args) {
      Ok(e) => e,
      Err(e) => return Some(Err(e)),
    };
  if !odd {
    return Some(Ok(inner));
  }
  Some(crate::evaluator::evaluate_function_call_ast(
    "Times",
    &[Expr::Integer(-1), inner],
  ))
}

/// The product of the real numbers among the factors of `e`, and the rest.
fn real_factor(e: &Expr) -> Option<(Expr, Expr)> {
  let (numbers, rest): (Vec<Expr>, Vec<Expr>) =
    crate::functions::polynomial_ast::collect_multiplicative_factors(e)
      .into_iter()
      .partition(|f| {
        crate::functions::math_ast::try_eval_to_f64(f).is_some_and(|v| v != 0.0)
      });
  (!numbers.is_empty() && !rest.is_empty())
    .then(|| (times(numbers), times(rest)))
}

/// `f[-x]` → `-f[x]` for the odd one-argument functions `Round`,
/// `IntegerPart` and `FractionalPart` on a symbolic negated argument (`-x`,
/// `-2 x`, `-x/3`). Number literals keep their direct numeric paths.
fn odd_function_rewrite(
  name: &str,
  args: &[Expr],
) -> Option<Result<Expr, InterpreterError>> {
  if args.len() != 1
    || matches!(
      &args[0],
      Expr::Integer(_)
        | Expr::BigInteger(_)
        | Expr::Real(_)
        | Expr::BigFloat(..)
    )
    || matches!(&args[0], Expr::FunctionCall { name: r, .. } if r == "Rational" || r == "Complex")
    || crate::functions::math_ast::try_eval_to_f64(&args[0]).is_some()
  {
    return None;
  }
  let pos = crate::functions::math_ast::strip_negation(&args[0])?;
  let inner = match crate::evaluator::evaluate_function_call_ast(name, &[pos]) {
    Ok(e) => e,
    Err(e) => return Some(Err(e)),
  };
  Some(crate::evaluator::evaluate_function_call_ast(
    "Times",
    &[Expr::Integer(-1), inner],
  ))
}

/// Closed forms of the Nielsen polylogarithm `PolyLog[n, p, z]` that WL
/// writes out: the value 0 at z = 0, `(-Log[1 - z])^p / Gamma[1 + p]` for
/// n = 0 and a symbolic p, ζ(p + 1) at z = 1 and, for a symbolic z, the
/// `PolyLog[k, 1 - z]` expansion for n = 1 and an integer p ≥ 2,
///   Zeta[p + 1] + (-1)^p Log[1 - z]^p Log[z] / p!
///     + Σ_{k=0}^{p-1} (-1)^(k+1) Log[1 - z]^k PolyLog[p + 1 - k, 1 - z] / k!,
/// and, for a negative integer n, `z D[PolyLog[n + 1, p, z], z]` expanded
/// (S_{n-1,p}(z) = z S'_{n,p}(z)). `None` for every other call.
/// `PolyLog[n, p, z]` of a number `z`. With `L = -Log[1 - z]` and
/// `w = z/(1 - z)`, the operator `z d/dz` takes `PolyLog[n, p, z]` to
/// `PolyLog[n - 1, p, z]`, `L` to `w` and `w` to `w + w^2`: for a negative `n`
/// that gives a polynomial in both from `L^p/p!`. For a positive one, the
/// coefficients of `z^k` in `L^p/p!` over `k^n` give a series.
fn nielsen_polylog_of_number(
  args: &[Expr],
) -> Option<Result<Expr, InterpreterError>> {
  use crate::functions::math_ast::{expr_to_rational, make_rational};
  let [Expr::Integer(n), Expr::Integer(p @ 1..), z] = args else {
    return None;
  };
  let p = usize::try_from(*p).ok().filter(|p| *p <= 20)?;
  if !crate::functions::predicate_ast::is_numeric_q(z)
    || matches!(z, Expr::Integer(0))
  {
    return None;
  }
  if *n > 0 {
    let Expr::Real(x) = z else { return None };
    if x.abs() > 0.95 || *n > 100 {
      return None;
    }
    // The coefficients of `L^j/j!` for each j up to p, by
    // `k c(j, k) = Sum[c(j - 1, i), {i, 0, k - 1}]`.
    let count = 1200usize;
    let mut row = vec![0.0f64; count + 1];
    row[0] = 1.0;
    for _ in 0..p {
      let mut sum = 0.0;
      let mut next = vec![0.0f64; count + 1];
      for k in 1..=count {
        sum += row[k - 1];
        next[k] = sum / k as f64;
      }
      row = next;
    }
    let mut value = 0.0;
    for k in (p..=count).rev() {
      value += row[k] * x.powi(k as i32) / (k as f64).powi(*n as i32);
    }
    return Some(Ok(Expr::Real(value)));
  }
  let steps = usize::try_from(-n).ok().filter(|m| (1..=12).contains(m))?;
  // The coefficients by the powers of `w` and `L`.
  let mut terms: std::collections::BTreeMap<(i128, i128), i128> =
    std::collections::BTreeMap::new();
  terms.insert((0, p as i128), 1);
  for _ in 0..steps {
    let mut next = std::collections::BTreeMap::new();
    let mut add = |key, c: i128| *next.entry(key).or_insert(0) += c;
    for ((i, j), c) in terms {
      if i > 0 {
        add((i, j), i * c);
        add((i + 1, j), i * c);
      }
      if j > 0 {
        add((i + 1, j - 1), j * c);
      }
    }
    terms = next;
  }
  let below: i128 = (1..=p as i128).product();
  let one_minus = plus(vec![
    Expr::Integer(1),
    times(vec![Expr::Integer(-1), z.clone()]),
  ]);
  let w = times(vec![z.clone(), pow(one_minus.clone(), Expr::Integer(-1))]);
  let l = times(vec![Expr::Integer(-1), call1("Log", one_minus)]);
  let power = |base: &Expr, e: i128| pow(base.clone(), Expr::Integer(e));
  let exact = expr_to_rational(z).is_some();
  // By the powers of L, whose coefficients are numbers.
  let mut by_log: std::collections::BTreeMap<i128, Vec<Expr>> =
    std::collections::BTreeMap::new();
  for ((i, j), c) in &terms {
    by_log
      .entry(*j)
      .or_default()
      .push(times(vec![make_rational(*c, below), power(&w, *i)]));
  }
  let eval = |e: &Expr| crate::evaluator::evaluate_expr_to_expr(e);
  let sum = by_log
    .into_iter()
    .map(|(j, coefficient)| {
      let coefficient = eval(&plus(coefficient))?;
      Ok(times(vec![coefficient, power(&l, j)]))
    })
    .collect::<Result<Vec<_>, InterpreterError>>();
  let _ = exact;
  Some(sum.and_then(|s| eval(&plus(s))))
}

fn nielsen_polylog_closed_form(
  args: &[Expr],
) -> Option<Result<Expr, InterpreterError>> {
  let eval = |e: Expr| crate::evaluator::evaluate_expr_to_expr(&e);
  let (n, p, z) = (&args[0], &args[1], &args[2]);
  if matches!(z, Expr::Integer(0)) {
    return Some(Ok(Expr::Integer(0)));
  }
  let one_minus_z = call(
    "Plus",
    vec![
      Expr::Integer(1),
      call("Times", vec![Expr::Integer(-1), z.clone()]),
    ],
  );
  let log = call1("Log", one_minus_z.clone());
  match (n, p) {
    (Expr::Integer(0), p)
      if !matches!(p, Expr::Integer(_))
        && !crate::functions::predicate_ast::is_numeric_q(p) =>
    {
      Some(eval(call(
        "Times",
        vec![
          call(
            "Power",
            vec![call("Times", vec![Expr::Integer(-1), log]), p.clone()],
          ),
          call(
            "Power",
            vec![
              call1("Gamma", call("Plus", vec![Expr::Integer(1), p.clone()])),
              Expr::Integer(-1),
            ],
          ),
        ],
      )))
    }
    // S_{1,p}(1) = ζ(p + 1).
    (Expr::Integer(1), Expr::Integer(p))
      if *p >= 2 && matches!(z, Expr::Integer(1)) =>
    {
      Some(eval(call1("Zeta", Expr::Integer(p + 1))))
    }
    (Expr::Integer(1), Expr::Integer(p))
      if *p >= 2
        && *p <= 64
        && !crate::functions::predicate_ast::is_numeric_q(z) =>
    {
      let p = *p;
      let sign = |k: i128| Expr::Integer(if k % 2 == 0 { 1 } else { -1 });
      let factorial = |k: i128| -> i128 { (1..=k).product() };
      let mut terms = vec![
        call1("Zeta", Expr::Integer(p + 1)),
        call(
          "Times",
          vec![
            sign(p),
            call(
              "Rational",
              vec![Expr::Integer(1), Expr::Integer(factorial(p))],
            ),
            call("Power", vec![log.clone(), Expr::Integer(p)]),
            call1("Log", z.clone()),
          ],
        ),
      ];
      for k in 0..p {
        terms.push(call(
          "Times",
          vec![
            sign(k + 1),
            call(
              "Rational",
              vec![Expr::Integer(1), Expr::Integer(factorial(k))],
            ),
            call("Power", vec![log.clone(), Expr::Integer(k)]),
            call(
              "PolyLog",
              vec![Expr::Integer(p + 1 - k), one_minus_z.clone()],
            ),
          ],
        ));
      }
      Some(eval(call("Plus", terms)))
    }
    (Expr::Integer(n), Expr::Integer(p)) if *n < 0 && *n >= -16 && *p >= 1 => {
      let var = match z {
        Expr::Identifier(_) => z.clone(),
        _ => return None,
      };
      let inner = match eval(call(
        "PolyLog",
        vec![Expr::Integer(n + 1), Expr::Integer(*p), var.clone()],
      )) {
        Ok(e) => e,
        Err(e) => return Some(Err(e)),
      };
      if matches!(&inner, Expr::FunctionCall { name, args } if name == "PolyLog" && args.len() == 3)
      {
        return None;
      }
      Some(eval(call1(
        "Expand",
        call("Times", vec![var.clone(), call("D", vec![inner, var])]),
      )))
    }
    _ => None,
  }
}

/// An Integer or BigInteger as a BigInt.
fn expr_to_bigint_exact(e: &Expr) -> Option<num_bigint::BigInt> {
  match e {
    Expr::Integer(n) => Some(num_bigint::BigInt::from(*n)),
    Expr::BigInteger(n) => Some(n.clone()),
    _ => None,
  }
}

/// EulerPhi[n] and its prime factors, when n has primitive roots (n is
/// 2, 4, p^k or 2 p^k for an odd prime p); None otherwise.
fn primitive_root_data(
  n: &num_bigint::BigInt,
) -> Option<(num_bigint::BigInt, Vec<num_bigint::BigInt>)> {
  use num_bigint::BigInt;
  let primes_of = |m: &BigInt| -> Option<Vec<(BigInt, u32)>> {
    let factors = crate::evaluator::evaluate_function_call_ast(
      "FactorInteger",
      &[crate::functions::math_ast::bigint_to_expr(m.clone())],
    )
    .ok()?;
    let Expr::List(ref pairs) = factors else {
      return None;
    };
    pairs
      .iter()
      .map(|pair| match pair {
        Expr::List(pe) if pe.len() == 2 => Some((
          expr_to_bigint_exact(&pe[0])?,
          u32::try_from(expr_to_bigint_exact(&pe[1])?).ok()?,
        )),
        _ => None,
      })
      .collect()
  };
  let factors = primes_of(n)?;
  let two = BigInt::from(2);
  let odd: Vec<&(BigInt, u32)> =
    factors.iter().filter(|(p, _)| *p != two).collect();
  let twos = factors.iter().find(|(p, _)| *p == two).map_or(0, |f| f.1);
  let cyclic = matches!((odd.len(), twos), (0, 1 | 2) | (1, 0 | 1));
  if !cyclic {
    return None;
  }
  let phi = factors.iter().fold(BigInt::from(1), |acc, (p, e)| {
    acc * num_traits::pow(p.clone(), (*e - 1) as usize) * (p - 1)
  });
  let qs = if phi == BigInt::from(1) {
    vec![]
  } else {
    primes_of(&phi)?.into_iter().map(|(q, _)| q).collect()
  };
  Some((phi, qs))
}

/// Whether g generates the units modulo n.
fn is_primitive_root_big(
  g: &num_bigint::BigInt,
  n: &num_bigint::BigInt,
  (phi, qs): &(num_bigint::BigInt, Vec<num_bigint::BigInt>),
) -> bool {
  use num_bigint::BigInt;
  let gcd = |mut a: BigInt, mut b: BigInt| {
    while b != BigInt::from(0) {
      let r = &a % &b;
      a = b;
      b = r;
    }
    a
  };
  let one = num_bigint::BigInt::from(1);
  gcd(g.clone(), n.clone()) == one
    && (g.modpow(phi, n) == &one % n)
    && qs.iter().all(|q| g.modpow(&(phi / q), n) != one)
}

/// The smallest primitive root modulo n from `start` on, below n.
fn smallest_primitive_root(
  n: &num_bigint::BigInt,
  data: &(num_bigint::BigInt, Vec<num_bigint::BigInt>),
  start: num_bigint::BigInt,
) -> Option<num_bigint::BigInt> {
  let mut g = start;
  while &g < n {
    if is_primitive_root_big(&g, n, data) {
      return Some(g);
    }
    g += 1;
  }
  None
}

/// A compound expression that is not numeric, such as `f[x]` or `x + 1`.
fn is_symbolic_compound(e: &Expr) -> bool {
  matches!(
    e,
    Expr::FunctionCall { .. } | Expr::BinaryOp { .. } | Expr::UnaryOp { .. }
  ) && !crate::functions::predicate_ast::is_numeric_q(e)
}

/// The parts of a logical combination (`a && b`, `Xor[a, b]`, …) that
/// ApplySides goes into, or `None` for anything else.
pub(crate) fn logical_parts(e: &Expr) -> Option<Vec<Expr>> {
  match e {
    Expr::BinaryOp {
      op: BinaryOperator::And | BinaryOperator::Or,
      left,
      right,
    } => Some(vec![left.as_ref().clone(), right.as_ref().clone()]),
    Expr::UnaryOp {
      op: UnaryOperator::Not,
      operand,
    } => Some(vec![operand.as_ref().clone()]),
    Expr::FunctionCall { name, args }
      if matches!(
        name.as_str(),
        "And"
          | "Or"
          | "Xor"
          | "Nand"
          | "Nor"
          | "Not"
          | "Implies"
          | "Equivalent"
      ) =>
    {
      Some(args.to_vec())
    }
    _ => None,
  }
}

/// The first part of a (possibly nested) logical combination of relations
/// that is no relation, or the whole expression when it is neither.
pub(crate) fn first_non_relation(e: &Expr) -> Option<Expr> {
  if apply_sides(&Expr::Identifier("f".to_string()), e).is_some() {
    return None;
  }
  match logical_parts(e) {
    Some(parts) => parts.iter().find_map(first_non_relation),
    None => Some(e.clone()),
  }
}

/// `f` applied to both sides of the relation `rel`, or of each relation of
/// a logical combination of them; `None` when `rel` is no such thing.
fn apply_sides(f: &Expr, rel: &Expr) -> Option<Expr> {
  let applied = |x: &Expr| match f {
    Expr::Identifier(h) => Expr::FunctionCall {
      name: h.clone(),
      args: vec![x.clone()].into(),
    },
    _ => Expr::CurriedCall {
      func: Box::new(f.clone()),
      args: vec![x.clone()],
    },
  };
  match rel {
    Expr::Comparison {
      operands,
      operators,
    } => Some(Expr::Comparison {
      operands: operands.iter().map(applied).collect(),
      operators: operators.clone(),
    }),
    Expr::FunctionCall { name, args }
      if matches!(
        name.as_str(),
        "Equal" | "Unequal" | "Less" | "LessEqual" | "Greater" | "GreaterEqual"
      ) =>
    {
      Some(Expr::FunctionCall {
        name: name.clone(),
        args: args.iter().map(applied).collect::<Vec<_>>().into(),
      })
    }
    _ => {
      let parts = logical_parts(rel)?;
      let mapped = parts
        .iter()
        .map(|p| apply_sides(f, p))
        .collect::<Option<Vec<_>>>()?;
      let head = match rel {
        Expr::BinaryOp {
          op: BinaryOperator::And,
          ..
        } => "And".to_string(),
        Expr::BinaryOp { .. } => "Or".to_string(),
        Expr::UnaryOp { .. } => "Not".to_string(),
        Expr::FunctionCall { name, .. } => name.clone(),
        _ => return None,
      };
      Some(Expr::FunctionCall {
        name: head,
        args: mapped.into(),
      })
    }
  }
}

/// `RankedMax[data, n]` and `RankedMin[data, n]`: the `n`-th largest or
/// smallest element, counted from the other end for a negative `n`. An
/// association ranks its values. What is no real number has no place among
/// the others, except that the extreme ranks are `Max` and `Min`.
fn ranked_element(name: &str, args: &[Expr]) -> Result<Expr, InterpreterError> {
  let stay = || Ok(unevaluated(name, args));
  let items: Vec<Expr> = match &args[0] {
    Expr::List(items) => items.to_vec(),
    Expr::Association(pairs) => pairs.iter().map(|(_, v)| v.clone()).collect(),
    _ => return stay(),
  };
  let Some(rank) = expr_to_i128(&args[1]) else {
    if crate::functions::predicate_ast::is_numeric_q(&args[1]) {
      crate::emit_message(&crate::syntax::format_message_slots(
        &format!(
          "{name}::intm: Machine-sized integer expected at position {{}} in 2."
        ),
        &[&unevaluated(name, args)],
      ));
    }
    return stay();
  };
  let count = items.len() as i128;
  if rank == 0 {
    crate::emit_message(&crate::syntax::format_message_slots(
      &format!(
        "{name}::intnz: Nonzero integer expected at position {{}} in 2."
      ),
      &[&unevaluated(name, args)],
    ));
    return stay();
  }
  if rank.abs() > count {
    crate::emit_message(&format!(
      "{name}::rank: The rank {rank} is not an integer between 1 and {count}."
    ));
    return stay();
  }
  // The position in ascending order.
  let from_low = (name == "RankedMin") == (rank > 0);
  let position = if from_low {
    rank.abs() - 1
  } else {
    count - rank.abs()
  };
  let mut values = Vec::with_capacity(items.len());
  for item in &items {
    match crate::functions::math_ast::try_eval_to_f64(item) {
      Some(v) => values.push((v, item)),
      None if position == 0 || position == count - 1 => {
        let head = if position == 0 { "Min" } else { "Max" };
        return crate::evaluator::evaluate_function_call_ast(
          head,
          &[Expr::List(items.clone().into())],
        );
      }
      None => return stay(),
    }
  }
  values.sort_by(|a, b| a.0.total_cmp(&b.0));
  Ok(values[position as usize].1.clone())
}

/// What is wrong with the iterator of a `ContinuedFractionK` call.
fn continued_fraction_iterator_message(args: &[Expr]) -> Option<String> {
  let position = args.len();
  let iterator = args.last()?;
  let itform = || {
    Some(crate::syntax::format_message_with_expr(
      "ContinuedFractionK::itform: Argument ",
      iterator,
      &format!(
        " at position {position} does not have the correct form for an \
         iterator."
      ),
    ))
  };
  match iterator {
    Expr::List(items) if items.len() == 2 || items.len() == 3 => matches!(
      &items[0],
      Expr::Integer(_)
        | Expr::BigInteger(_)
        | Expr::Real(_)
        | Expr::BigFloat(..)
        | Expr::String(_)
    )
    .then(|| {
      crate::syntax::format_message_with_expr(
        "ContinuedFractionK::itraw: Raw object ",
        &items[0],
        " cannot be used as an iterator.",
      )
    }),
    _ => itform(),
  }
}

/// A function of a distribution of numbers at an infinity or a string: the
/// cumulative ones come to 0 and 1 at the infinities; everything else stays
/// unevaluated (`Some(None)`). `None` for any other argument, and for the
/// distributions built from data or others, whose outcomes need not be
/// numbers.
fn beyond_the_numbers(
  name: &str,
  distribution: &Expr,
  x: &Expr,
) -> Option<Option<Expr>> {
  let Expr::FunctionCall { name: head, .. } = distribution else {
    return None;
  };
  if !head.ends_with("Distribution")
    || matches!(
      head.as_str(),
      "CategoricalDistribution"
        | "EmpiricalDistribution"
        | "DataDistribution"
        | "ProbabilityDistribution"
        | "TransformedDistribution"
        | "MixtureDistribution"
        | "ParameterMixtureDistribution"
        | "ProductDistribution"
        | "CopulaDistribution"
        | "MarginalDistribution"
        | "TruncatedDistribution"
        | "CensoredDistribution"
        | "OrderDistribution"
        | "SplicedDistribution"
        | "ReliabilityDistribution"
        | "FailureDistribution"
        | "StandbyDistribution"
    )
  {
    return None;
  }
  if let Expr::List(items) = x {
    if !items
      .iter()
      .any(|i| beyond_the_numbers(name, distribution, i).is_some())
    {
      return None;
    }
    let values = items
      .iter()
      .map(|i| call(name, vec![distribution.clone(), i.clone()]))
      .collect();
    return Some(evaluate_expr_to_expr(&Expr::List(values)).ok());
  }
  // No density off the real line; the other functions are not defined there
  // unless one formula covers the whole line.
  if crate::functions::predicate_ast::is_complex_number(x) {
    if name == "PDF" {
      return Some(Some(Expr::Integer(0)));
    }
    let covers_the_line =
      matches!(head.as_str(), "NormalDistribution" | "GumbelDistribution")
        && matches!(name, "CDF" | "SurvivalFunction");
    return (!covers_the_line).then_some(None);
  }
  let positive = matches!(x, Expr::Identifier(s) | Expr::Constant(s)
    if s == "Infinity");
  if !positive
    && !matches!(x, Expr::String(_))
    && !crate::functions::predicate_ast::is_directed_infinity(x)
  {
    return None;
  }
  let negative = crate::functions::is_neg_infinity(x);
  Some(match name {
    "CDF" | "SurvivalFunction" if positive || negative => {
      Some(Expr::Integer(i128::from(positive == (name == "CDF"))))
    }
    _ => None,
  })
}

/// The value `x = f/(g + x)` of the endless continued fraction
/// `f/(g + f/(g + …))`: `None` unless both are exact and free of the index,
/// `Some(None)` when it does not converge, which is reported.
fn periodic_continued_fraction(
  f: &Expr,
  g: &Expr,
  spec: &Expr,
  var: &str,
) -> Option<Result<Option<Expr>, InterpreterError>> {
  use crate::functions::calculus_ast::is_constant_wrt;
  use crate::functions::primitive_rules::form;
  if ![f, g]
    .into_iter()
    .all(|e| is_constant_wrt(e, var) && !crate::syntax::contains_inexact(e))
  {
    return None;
  }
  let value = |e: &Expr| crate::functions::math_ast::try_eval_to_f64(e);
  let numeric = |e: &Expr| crate::functions::predicate_ast::is_numeric_q(e);
  let parts = [("f$", f), ("g$", g)];
  if numeric(f) && numeric(g) {
    let (p, q) = (value(f)?, value(g)?);
    if q <= 0.0 || p.mul_add(4.0, q * q) < 0.0 {
      for _ in 0..3 {
        crate::emit_message(&crate::syntax::format_message_slots(
          "ContinuedFractionK::div: The continued fraction {} does not \
           converge.",
          &[&call(
            "ContinuedFractionK",
            vec![f.clone(), g.clone(), spec.clone()],
          )],
        ));
      }
      return Some(Ok(None));
    }
    // The golden ratio goes by its name.
    if p == 1.0 && q == 1.0 {
      return Some(Ok(Some(form("GoldenRatio - 1", &[]))));
    }
    return Some(Ok(Some(form(
      "Simplify[(Sqrt[g$^2 + 4 f$] - g$)/2]",
      &parts,
    ))));
  }
  Some(Ok(Some(form(
    "Simplify[2 f$/(g$ + Sqrt[Expand[g$^2 + 4 f$]])]",
    &parts,
  ))))
}
