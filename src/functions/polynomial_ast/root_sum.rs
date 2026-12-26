//! `RootSum[f, form]`: the sum of `form[r]` over the roots `r` of `f`.

use super::*;
use crate::evaluator::evaluate_expr_to_expr as eval;
use crate::evaluator::evaluate_function_call_ast as eval_call;
use crate::functions::calculus_ast::is_constant_wrt;

/// The root a summand is written in while it is worked on.
const ROOT: &str = "$RootSumRoot";

/// The offset that turns a rational summand into a derivative of resultants.
const OFFSET: &str = "$RootSumOffset";

fn root() -> Expr {
  id_expr(ROOT)
}

/// The body of a function of one argument, applied to the root. `None` for
/// anything else, functions of more arguments included.
fn applied(function: &Expr) -> Option<Expr> {
  if !matches!(
    function,
    Expr::Function { .. } | Expr::NamedFunction { .. } | Expr::Identifier(_)
  ) {
    return None;
  }
  eval(&Expr::CurriedCall {
    func: Box::new(function.clone()),
    args: vec![root()],
  })
  .ok()
}

/// A pure function of the root with the given body.
fn as_function(body: &Expr) -> Result<Expr, InterpreterError> {
  let body = eval(&crate::syntax::substitute_variable(
    body,
    ROOT,
    &Expr::Slot(1),
  ))?;
  Ok(Expr::Function {
    body: Box::new(body),
  })
}

/// Whether the root is an argument of something that is no mathematical
/// function: such a summand is left as it was entered.
fn has_unknown_function(e: &Expr) -> bool {
  if is_constant_wrt(e, ROOT) {
    return false;
  }
  if let Expr::FunctionCall { name, .. } = e
    && !crate::evaluator::attributes::get_builtin_attributes(name)
      .contains(crate::evaluator::attributes::Attributes::NumericFunction)
  {
    return true;
  }
  matches!(e, Expr::CurriedCall { .. })
    || crate::syntax::expr_children(e)
      .into_iter()
      .any(has_unknown_function)
}

/// Whether a function refers to a second argument.
fn has_further_slots(e: &Expr) -> bool {
  matches!(e, Expr::Slot(k) if *k > 1)
    || crate::syntax::expr_children(e)
      .into_iter()
      .any(has_further_slots)
}

fn is_true(e: &Expr) -> bool {
  matches!(e, Expr::Identifier(s) if s == "True")
}

fn is_polynomial_in_root(e: &Expr) -> Result<bool, InterpreterError> {
  Ok(is_true(&eval_call("PolynomialQ", &[e.clone(), root()])?))
}

/// The coefficients in ascending powers of the root.
fn coefficients(e: &Expr) -> Result<Vec<Expr>, InterpreterError> {
  Ok(match &eval_call("CoefficientList", &[e.clone(), root()])? {
    Expr::List(items) => items.to_vec(),
    _ => Vec::new(),
  })
}

/// A numerical sum over conjugate roots is real.
fn without_imaginary_noise(sum: Expr) -> Expr {
  match crate::functions::math_ast::try_extract_complex_float(&sum) {
    Some((re, im)) if im.abs() < 1e-10 * re.abs().max(1.0) => Expr::Real(re),
    _ => sum,
  }
}

/// `RootSum[f, form]` — see the module documentation. Symmetric functions of
/// the roots are computed from the coefficients, the roots of linear and
/// quadratic factors are written out, and everything else stays a `RootSum`
/// of a square-free polynomial.
pub fn root_sum_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let held = || Ok(unevaluated("RootSum", args));
  let [f, form] = args else {
    return held();
  };
  let refuse = |tag: &str, text: &str| {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      &format!("RootSum::{tag}: "),
      f,
      text,
    ));
    held()
  };
  if !matches!(f, Expr::Function { .. } | Expr::NamedFunction { .. }) {
    return refuse("upfn", " is not a univariate pure function.");
  }
  if has_further_slots(f) {
    return held();
  }
  let Some(polynomial) = applied(f) else {
    return held();
  };
  if !is_polynomial_in_root(&polynomial)? {
    return refuse("poly", " is not a polynomial.");
  }
  if matches!(form, Expr::Identifier(name) if name == "Identity") {
    return held();
  }
  let Some(summand) = applied(form) else {
    return held();
  };
  if let Expr::List(items) = &summand {
    let sums = items
      .iter()
      .map(|item| root_sum_ast(&[f.clone(), as_function(item)?]))
      .collect::<Result<Vec<_>, _>>()?;
    return Ok(Expr::List(sums.into()));
  }
  if has_unknown_function(&summand) {
    return held();
  }
  if matches!(polynomial, Expr::Integer(0)) {
    return held();
  }
  // Inexact numbers make the sum a numerical one.
  let inexact = crate::functions::math_ast::contains_inexact_real;
  if (inexact(&polynomial) || inexact(&summand))
    && coefficients(&polynomial)?
      .iter()
      .all(crate::functions::predicate_ast::is_numeric_q)
    && let Some(roots) =
      explicit_roots(&eval_call("N", std::slice::from_ref(&polynomial))?)?
  {
    return Ok(without_imaginary_noise(sum_over(&roots, &summand)?));
  }
  let factors = eval_call("FactorSquareFreeList", &[polynomial])?;
  let Expr::List(factors) = &factors else {
    return held();
  };
  let mut sums = Vec::new();
  for factor in factors {
    let Expr::List(pair) = factor else {
      return held();
    };
    if is_constant_wrt(&pair[0], ROOT) {
      continue;
    }
    let sum = sum_over_factor(&pair[0], &summand)?;
    sums.push(eval_call("Times", &[pair[1].clone(), sum])?);
  }
  eval_call("Plus", &sums)
}

fn sum_over(roots: &[Expr], summand: &Expr) -> Result<Expr, InterpreterError> {
  let terms = roots
    .iter()
    .map(|r| crate::syntax::substitute_variable(summand, ROOT, r))
    .collect();
  eval(&call("Plus", terms))
}

/// The sum of `summand` over the roots of a square-free factor.
fn sum_over_factor(
  factor: &Expr,
  summand: &Expr,
) -> Result<Expr, InterpreterError> {
  let coefficients = coefficients(factor)?;
  let degree = coefficients.len().saturating_sub(1);
  let explicit = if degree <= 2 {
    explicit_roots(factor)?
  } else {
    None
  };
  if let Some(roots) = explicit {
    return sum_over(&roots, summand);
  }

  // The summand term by term: the constants and logarithms on their own,
  // the others together.
  let mut known = Vec::new();
  let mut rest = Vec::new();
  for term in
    collect_additive_terms(&eval_call("Expand", &[summand.clone(), root()])?)
  {
    if is_constant_wrt(&term, ROOT) {
      known.push(eval_call("Times", &[Expr::Integer(degree as i128), term])?);
    } else if let Some(sum) = logarithm_sum(factor, &term)? {
      known.push(sum);
    } else {
      rest.push(term);
    }
  }
  if rest.is_empty() {
    return eval(&call("Plus", known));
  }
  // Without anything to split off, the summand keeps its form.
  let rest = if known.is_empty() {
    summand.clone()
  } else {
    eval(&call("Plus", rest))?
  };
  let sum = match rational_sum(factor, &coefficients, &rest)? {
    Some(sum) => sum,
    None => held_sum(factor, &rest)?,
  };
  known.push(sum);
  eval_call("Plus", &known)
}

/// The roots of a linear or quadratic factor in the order of `Root`.
fn explicit_roots(
  factor: &Expr,
) -> Result<Option<Vec<Expr>>, InterpreterError> {
  let solutions = eval_call(
    "Solve",
    &[
      call("Equal", vec![factor.clone(), Expr::Integer(0)]),
      root(),
    ],
  )?;
  let Expr::List(solutions) = &solutions else {
    return Ok(None);
  };
  Ok(
    solutions
      .iter()
      .map(|solution| match solution {
        Expr::List(rules) => match &rules[..] {
          [Expr::Rule { replacement, .. }] => Some((**replacement).clone()),
          _ => None,
        },
        _ => None,
      })
      .collect(),
  )
}

/// `Σ c Log[a r + b]` is `c Log[Π (a r + b)]`, for numbers `a` and `b`.
fn logarithm_sum(
  factor: &Expr,
  term: &Expr,
) -> Result<Option<Expr>, InterpreterError> {
  let mut constant = Vec::new();
  let mut argument = None;
  for part in collect_multiplicative_factors(term) {
    match &part {
      _ if is_constant_wrt(&part, ROOT) => constant.push(part),
      Expr::FunctionCall { name, args }
        if name == "Log" && args.len() == 1 && argument.is_none() =>
      {
        argument = Some(args[0].clone());
      }
      _ => return Ok(None),
    }
  }
  let Some(argument) = argument else {
    return Ok(None);
  };
  let numeric = |e: &Expr| {
    is_constant_wrt(e, ROOT)
      && crate::functions::math_ast::expr_to_rational(e).is_some()
  };
  if !is_polynomial_in_root(&argument)? {
    return Ok(None);
  }
  let linear = coefficients(&argument)?;
  let polynomial = coefficients(factor)?;
  if linear.len() != 2 || !linear.iter().chain(&polynomial).all(numeric) {
    return Ok(None);
  }
  // Π (a r + b) = Resultant[p, a t + b]/lead(p).
  let product = div2(
    eval_call("Resultant", &[factor.clone(), argument, root()])?,
    polynomial[polynomial.len() - 1].clone(),
  );
  constant.push(call1("Log", product));
  Ok(Some(eval(&call("Times", constant))?))
}

/// The sum of a rational function of the root. With `N/D` for the summand
/// and `R(e) = Resultant[p, D + e N]`, it is `R'(0)/R(0)`.
fn rational_sum(
  factor: &Expr,
  coefficients_of_factor: &[Expr],
  summand: &Expr,
) -> Result<Option<Expr>, InterpreterError> {
  if is_polynomial_in_root(summand)? {
    return power_sums(coefficients_of_factor, &coefficients(summand)?)
      .map(Some);
  }
  let together = eval_call("Together", std::slice::from_ref(summand))?;
  let numerator = eval_call("Numerator", std::slice::from_ref(&together))?;
  let denominator = eval_call("Denominator", &[together])?;
  if !is_polynomial_in_root(&numerator)?
    || !is_polynomial_in_root(&denominator)?
  {
    return Ok(None);
  }
  if let Some(sum) =
    residue_sum(factor, coefficients_of_factor, &numerator, &denominator)?
  {
    return Ok(Some(sum));
  }
  // The determinant of a large matrix of symbols is out of reach.
  let size = coefficients_of_factor.len() + coefficients(&denominator)?.len();
  let is_symbolic = !crate::functions::predicate_ast::is_numeric_q(
    &crate::syntax::substitute_variable(
      &div2(factor.clone(), denominator.clone()),
      ROOT,
      &id_expr("Pi"),
    ),
  );
  if size > 20 && is_symbolic {
    return Ok(None);
  }
  let shifted = eval_call(
    "Expand",
    &[plus2(denominator, times2(id_expr(OFFSET), numerator))],
  )?;
  let resultant = eval_call(
    "Expand",
    &[eval_call("Resultant", &[factor.clone(), shifted, root()])?],
  )?;
  let at_order = |k: i128| {
    eval_call(
      "Coefficient",
      &[resultant.clone(), id_expr(OFFSET), Expr::Integer(k)],
    )
  };
  let (value, slope) = (at_order(0)?, at_order(1)?);
  if expr_mentions_symbol(&value, "Resultant") {
    return Ok(None);
  }
  if matches!(value, Expr::Integer(0)) {
    return Ok(Some(id_expr("ComplexInfinity")));
  }
  quotient(&slope, &value).map(Some)
}

/// The residues of a rational function, which integration leaves behind:
/// `Σ n(r)/(p'(r) (a - r))` is `n(a)/p(a)` for an `n` of lower degree than
/// `p`, by Lagrange's interpolation formula.
fn residue_sum(
  factor: &Expr,
  coefficients_of_factor: &[Expr],
  numerator: &Expr,
  denominator: &Expr,
) -> Result<Option<Expr>, InterpreterError> {
  let lengths = (
    coefficients(numerator)?.len(),
    coefficients(denominator)?.len(),
    coefficients_of_factor.len(),
  );
  if lengths.0 >= lengths.2 || lengths.1 != lengths.2 {
    return Ok(None);
  }
  let slope = crate::functions::calculus_ast::differentiate_expr(factor, ROOT)?;
  let cofactor =
    eval_call("Cancel", &[eval(&div2(denominator.clone(), slope))?])?;
  if !is_polynomial_in_root(&cofactor)? {
    return Ok(None);
  }
  let linear = coefficients(&cofactor)?;
  let [constant, rate] = &linear[..] else {
    return Ok(None);
  };
  let point = eval(&div2(neg(constant.clone()), rate.clone()))?;
  let at = |e: &Expr| crate::syntax::substitute_variable(e, ROOT, &point);
  let together = eval_call(
    "Together",
    &[eval(&div2(
      neg(at(numerator)),
      times2(rate.clone(), at(factor)),
    ))?],
  )?;
  quotient(
    &eval_call("Numerator", std::slice::from_ref(&together))?,
    &eval_call("Denominator", &[together])?,
  )
  .map(Some)
}

/// `numerator/denominator` in lowest terms: the numerator without its
/// monomial content, the denominator in square-free factors.
fn quotient(
  numerator: &Expr,
  denominator: &Expr,
) -> Result<Expr, InterpreterError> {
  let reduced =
    eval_call("Cancel", &[div2(numerator.clone(), denominator.clone())])?;
  let numerator = eval_call("Numerator", std::slice::from_ref(&reduced))?;
  let denominator = eval_call("Denominator", &[reduced])?;
  let denominator = eval_call("FactorSquareFree", &[denominator])?;
  let (numerator, denominator) = without_sign(numerator, denominator);
  eval(&div2(without_content(&numerator)?, denominator))
}

/// A fraction with the sign of its denominator moved to the numerator.
fn without_sign(numerator: Expr, denominator: Expr) -> (Expr, Expr) {
  match crate::functions::math_ast::strip_negation(&denominator) {
    Some(positive) => (times2(Expr::Integer(-1), numerator), positive),
    None => (numerator, denominator),
  }
}

/// A sum with the numbers and variables common to its terms in front.
fn without_content(e: &Expr) -> Result<Expr, InterpreterError> {
  let expanded = eval_call("Expand", std::slice::from_ref(e))?;
  let terms = collect_additive_terms(&expanded)
    .iter()
    .map(eval)
    .collect::<Result<Vec<_>, _>>()?;
  if terms.len() < 2 {
    return Ok(expanded);
  }
  let content = eval_call("PolynomialGCD", &terms)?;
  if matches!(content, Expr::Integer(1)) {
    return Ok(expanded);
  }
  let rest = eval_call("Cancel", &[eval(&div2(expanded, content.clone()))?])?;
  let rest = eval_call("Expand", &[rest])?;
  eval_call("Times", &[content, rest])
}

/// `Σ_j c_j p_j` with the power sums `p_j` of the roots of a polynomial, by
/// Newton's identities.
fn power_sums(
  polynomial: &[Expr],
  summand: &[Expr],
) -> Result<Expr, InterpreterError> {
  let degree = polynomial.len() - 1;
  // e_j = (-1)^j a_{d-j}/a_d.
  let elementary = |j: usize| -> Expr {
    let sign = if j.is_multiple_of(2) { 1 } else { -1 };
    div2(
      times2(Expr::Integer(sign), polynomial[degree - j].clone()),
      polynomial[degree].clone(),
    )
  };
  let mut sums = vec![Expr::Integer(degree as i128)];
  for k in 1..summand.len() {
    let mut terms = Vec::new();
    for i in 1..=k.min(degree) {
      let sign = if i % 2 == 1 { 1 } else { -1 };
      let power = if i == k {
        Expr::Integer(k as i128)
      } else {
        sums[k - i].clone()
      };
      terms.push(times(vec![Expr::Integer(sign), elementary(i), power]));
    }
    sums.push(eval(&call("Plus", terms))?);
  }
  let total = eval(&call(
    "Plus",
    summand
      .iter()
      .zip(sums)
      .map(|(c, p)| times2(c.clone(), p))
      .collect(),
  ))?;
  let numeric = |e: &Expr| crate::functions::predicate_ast::is_numeric_q(e);
  if polynomial.iter().all(numeric) {
    return Ok(total);
  }
  let together = eval_call("Together", &[total])?;
  let numerator = eval_call("Numerator", std::slice::from_ref(&together))?;
  let denominator = eval_call("Denominator", &[together])?;
  quotient(&numerator, &denominator)
}

/// The sum that stays symbolic, with the constant factors in front.
fn held_sum(factor: &Expr, summand: &Expr) -> Result<Expr, InterpreterError> {
  let terms = collect_additive_terms(summand);
  let split: Vec<(Expr, Expr)> = terms
    .iter()
    .map(|term| {
      let (outer, inner): (Vec<Expr>, Vec<Expr>) =
        collect_multiplicative_factors(term)
          .into_iter()
          .partition(|part| is_constant_wrt(part, ROOT));
      Ok((eval(&call("Times", outer))?, eval(&call("Times", inner))?))
    })
    .collect::<Result<_, InterpreterError>>()?;
  let common = split[0].0.clone();
  let shared = split
    .iter()
    .all(|(outer, _)| crate::evaluator::expr_equal(outer, &common));
  let (outer, inner) = if shared && !matches!(common, Expr::Integer(1)) {
    let inner = split.into_iter().map(|(_, inner)| inner).collect();
    (common, eval(&call("Plus", inner))?)
  } else {
    (Expr::Integer(1), summand.clone())
  };
  // (The sum itself is final; evaluating it again would not end.)
  let held =
    unevaluated("RootSum", &[as_function(factor)?, as_function(&inner)?]);
  eval_call("Times", &[outer, held])
}

/// `D[RootSum[f, form], var]`: the summand differentiated, and the roots by
/// `r' = -p_x/p_r`.
pub(crate) fn root_sum_derivative(
  args: &[Expr],
  var: &str,
) -> Result<Option<Expr>, InterpreterError> {
  let [f, form] = args else {
    return Ok(None);
  };
  let (Some(polynomial), Some(summand)) = (applied(f), applied(form)) else {
    return Ok(None);
  };
  let derivative = |e: &Expr, x: &str| {
    crate::functions::calculus_ast::differentiate_expr(e, x)
  };
  let mut rate = derivative(&summand, var)?;
  if !is_constant_wrt(&polynomial, var) {
    let mut shift = derivative(&polynomial, var)?;
    let mut slope = derivative(&polynomial, ROOT)?;
    if coefficients(&slope)?.last().is_some_and(|lead| {
      crate::functions::math_ast::strip_negation(lead).is_some()
        || matches!(lead, Expr::Integer(n) if *n < 0)
    }) {
      slope = eval_call("Expand", &[neg(slope)])?;
    } else {
      shift = neg(shift);
    }
    let root_rate = div2(shift, slope);
    rate = plus2(rate, times2(derivative(&summand, ROOT)?, root_rate));
  }
  let rate = eval(&rate)?;
  eval_call("RootSum", &[f.clone(), as_function(&rate)?]).map(Some)
}

/// `Normal[RootSum[f, form]]`: the sum written out over the roots, as
/// `Solve` gives them.
pub(crate) fn root_sum_terms(
  args: &[Expr],
) -> Result<Option<Expr>, InterpreterError> {
  let [f, form] = args else {
    return Ok(None);
  };
  let (Some(polynomial), Some(summand)) = (applied(f), applied(form)) else {
    return Ok(None);
  };
  if has_unknown_function(&summand) || !is_polynomial_in_root(&polynomial)? {
    return Ok(None);
  }
  match explicit_roots(&polynomial)? {
    Some(roots) => sum_over(&roots, &summand).map(Some),
    None => root_sum_over_roots(args),
  }
}

/// The sum written out over the `Root` objects of its polynomial.
pub(crate) fn root_sum_over_roots(
  args: &[Expr],
) -> Result<Option<Expr>, InterpreterError> {
  let [f, form] = args else {
    return Ok(None);
  };
  let (Some(polynomial), Some(summand)) = (applied(f), applied(form)) else {
    return Ok(None);
  };
  if has_unknown_function(&summand) || !is_polynomial_in_root(&polynomial)? {
    return Ok(None);
  }
  let degree = coefficients(&polynomial)?.len().saturating_sub(1);
  let roots = (1..=degree)
    .map(|k| eval_call("Root", &[f.clone(), Expr::Integer(k as i128)]))
    .collect::<Result<Vec<_>, _>>()?;
  sum_over(&roots, &summand).map(Some)
}

/// Whether a `RootSum` is a number: nothing but the root is unknown.
pub(crate) fn is_numeric_root_sum(args: &[Expr]) -> bool {
  let [f, form] = args else {
    return false;
  };
  [f, form].into_iter().all(|function| {
    applied(function).is_some_and(|body| {
      crate::functions::predicate_ast::is_numeric_q(
        &crate::syntax::substitute_variable(&body, ROOT, &id_expr("Pi")),
      )
    })
  })
}
