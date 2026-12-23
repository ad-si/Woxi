//! Poles of an integrand whose place depends on a symbol.
//!
//! `Integrate[1/(x - s)^2, {x, 0, 1}]` is `F(1) - F(0)` only while `s` is
//! outside the range. Where the assumptions put a pole inside, the integral
//! diverges; where they leave it open, its place becomes a condition of the
//! result.

use std::cell::Cell;
use std::collections::BTreeSet;

use crate::functions::assumed_sign::{AssumedSigns, parameters};
use crate::functions::calculus_ast::{
  is_constant_wrt, is_infinity, is_negative_infinity, is_nonfinite_result,
};
use crate::functions::dsolve_tools::{
  ev, eval, is_zero, mentions_head, simplify,
};
use crate::functions::integrate_kernels::{conditional, linear, tidy};
use crate::functions::math_ast::{
  expr_to_rational, extract_base_exponent, make_rational, try_eval_to_f64,
};
use crate::functions::polynomial_ast::{
  collect_additive_terms, collect_multiplicative_factors,
};
use crate::helpers::*;
use crate::syntax::{ComparisonOp, Expr, expr_to_string, substitute_variable};

/// The options of `Integrate` that decide what a pole means.
#[derive(Clone, Copy, Default)]
pub struct PoleOptions {
  /// `GenerateConditions -> False`.
  pub unconditional: bool,
}

thread_local! {
  static OPTIONS: Cell<PoleOptions> = const {
    Cell::new(PoleOptions { unconditional: false })
  };
}

/// Runs `body` with the given options in force.
pub fn with_options<T>(options: PoleOptions, body: impl FnOnce() -> T) -> T {
  let previous = OPTIONS.with(|o| o.replace(options));
  let result = body();
  OPTIONS.with(|o| o.set(previous));
  result
}

pub fn options() -> PoleOptions {
  OPTIONS.with(Cell::get)
}

struct Pole {
  at: Expr,
}

/// Where a pole lies, by the assumptions.
enum Place {
  Inside,
  Outside,
  Open,
}

fn has_symbols(e: &Expr) -> bool {
  let mut names = BTreeSet::new();
  parameters(e, &mut names);
  !names.is_empty()
}

/// The poles of `f` at zeros of the linear factors of its denominator.
fn poles_of(f: &Expr, var: &str) -> Vec<Pole> {
  let denominator = ev(
    "Factor",
    vec![ev("Denominator", vec![ev("Together", vec![f.clone()])])],
  );
  let mut poles: Vec<Pole> = Vec::new();
  for factor in collect_multiplicative_factors(&denominator) {
    let (base, exponent) = extract_base_exponent(&factor);
    let Expr::Integer(order) = exponent else {
      continue;
    };
    // `1/Abs[x - s]` has one sign on both sides, like an even order.
    let (base, order) = match &base {
      Expr::FunctionCall { name, args } if name == "Abs" && args.len() == 1 => {
        (args[0].clone(), 2 * order)
      }
      _ => (base, order),
    };
    if order < 1 || is_constant_wrt(&base, var) {
      continue;
    }
    let Some((slope, offset)) = linear(&base, var) else {
      continue;
    };
    if is_zero(&slope) {
      continue;
    }
    let at = ev("Expand", vec![neg(div2(offset, slope))]);
    // A zero of the numerator may remove the pole (`Sin[x - s]/(x - s)`).
    let numerator = eval(&substitute_variable(
      &ev("Numerator", vec![ev("Together", vec![f.clone()])]),
      var,
      &at,
    ));
    if is_zero(&numerator) || is_nonfinite_result(&numerator) {
      continue;
    }
    poles.push(Pole { at });
  }
  poles
}

fn difference(a: &Expr, b: &Expr) -> Expr {
  ev("Expand", vec![minus2(a.clone(), b.clone())])
}

/// Where `p` lies relative to the real range from `lo` to `hi`.
fn place(p: &Expr, lo: &Expr, hi: &Expr, facts: &AssumedSigns) -> Place {
  let after = |a: &Expr, b: &Expr| -> Option<i8> {
    if is_negative_infinity(b) || is_infinity(a) {
      Some(1)
    } else if is_infinity(b) || is_negative_infinity(a) {
      Some(-1)
    } else {
      facts.sign(&difference(a, b))
    }
  };
  // (An infinite end says nothing of a pole that need not be real.)
  let real = {
    let mut names = BTreeSet::new();
    parameters(p, &mut names);
    names.iter().all(|n| facts.is_real_symbol(n))
      && !crate::functions::assumed_sign::mentions_imaginary_unit(p)
  };
  if crate::functions::assumed_sign::mentions_imaginary_unit(p) {
    return Place::Outside;
  }
  match (after(p, lo), after(hi, p)) {
    _ if !real => Place::Open,
    (Some(1), Some(1)) | (Some(-1), Some(-1)) => Place::Inside,
    (Some(a), Some(b)) if a * b == -1 => Place::Outside,
    (Some(-1), _) if after(hi, lo) == Some(1) => Place::Outside,
    (_, Some(-1)) if after(hi, lo) == Some(1) => Place::Outside,
    _ => Place::Open,
  }
}

fn comparison(l: Expr, op: ComparisonOp, r: Expr) -> Expr {
  Expr::Comparison {
    operands: vec![l, r],
    operators: vec![op],
  }
}

/// `p = (n q + r)/d` with integers `n`, `d > 0` and a number `r`.
fn scaled(p: &Expr) -> (i128, i128, Expr, Expr) {
  let (symbolic, numeric): (Vec<Expr>, Vec<Expr>) =
    collect_additive_terms(p).into_iter().partition(has_symbols);
  let mut q = eval(&plus(symbolic));
  let (mut n, mut d) = (1, 1);
  let factors = collect_multiplicative_factors(&q);
  let number = eval(&times(
    factors
      .iter()
      .filter(|f| !has_symbols(f))
      .cloned()
      .collect::<Vec<_>>(),
  ));
  if let Some((a, b)) = expr_to_rational(&number)
    && a != 0
  {
    (n, d) = (a, b);
    q = eval(&times(factors.into_iter().filter(has_symbols).collect()));
  }
  let r = eval(&times2(Expr::Integer(d), plus(numeric)));
  (n, d, q, r)
}

/// The condition that the pole `p` is off the range, as Wolfram writes it:
/// `Re[p] > hi || Re[p] < lo || NotElement[p, Reals]`.
fn off_range(
  p: &Expr,
  lo: &Expr,
  hi: &Expr,
  facts: &AssumedSigns,
) -> Option<Expr> {
  let (p, lo, hi) = if has_symbols(lo) || has_symbols(hi) {
    // Relative to the range.
    let t = ev(
      "Together",
      vec![div2(
        minus2(lo.clone(), p.clone()),
        minus2(lo.clone(), hi.clone()),
      )],
    );
    (t, Expr::Integer(0), Expr::Integer(1))
  } else if try_eval_to_f64(lo)
    .zip(try_eval_to_f64(hi))
    .is_some_and(|(a, b)| a > b)
  {
    (p.clone(), hi.clone(), lo.clone())
  } else {
    (p.clone(), lo.clone(), hi.clone())
  };
  let (n, d, q, r) = scaled(&p);
  let mut names = BTreeSet::new();
  parameters(&q, &mut names);
  let real = names.iter().all(|s| facts.is_real_symbol(s));
  // `p > end` (`above`) or `p < end` solved for `q`.
  let beyond = |end: &Expr, above: bool, strict: bool| {
    let mut bound =
      eval(&minus2(times2(Expr::Integer(d), end.clone()), r.clone()));
    let mut scale = n;
    if n < 0 {
      (scale, bound) = (-n, eval(&neg(bound)));
    }
    if is_zero(&bound) {
      scale = 1;
    }
    let part = if real {
      q.clone()
    } else {
      call1("Re", q.clone())
    };
    let part = if scale == 1 {
      part
    } else {
      times2(Expr::Integer(scale), part)
    };
    let op = match (above == (n > 0), strict) {
      (true, true) => ComparisonOp::Greater,
      (true, false) => ComparisonOp::GreaterEqual,
      (false, true) => ComparisonOp::Less,
      (false, false) => ComparisonOp::LessEqual,
    };
    (comparison(part, op, bound), above == (n > 0))
  };
  let or = |mut parts: Vec<(Expr, bool)>, rest: Option<Expr>| {
    parts.sort_by_key(|(_, greater)| !greater);
    let mut all: Vec<Expr> = parts.into_iter().map(|(c, _)| c).collect();
    all.extend(rest);
    if all.len() == 1 {
      all.remove(0)
    } else {
      call("Or", all)
    }
  };
  // A pole at `c/w` is off `[0, hi]` for `w` of the other sign than `c`, and
  // for a small one of the same sign.
  if !real
    && is_zero(&r)
    && is_zero(&lo)
    && let (w, Expr::Integer(-1)) = extract_base_exponent(&q)
    && !is_infinity(&hi)
  {
    let end = eval(&div2(make_rational(n, d), hi.clone()));
    let part = call1("Re", w.clone());
    let zero = Expr::Integer(0);
    let (from, to, op) = if n > 0 {
      (zero.clone(), end, ComparisonOp::Less)
    } else {
      (end, zero.clone(), ComparisonOp::Greater)
    };
    let less = id_expr("Less");
    let small = call(
      "Inequality",
      vec![from, less.clone(), part.clone(), less, to],
    );
    let other = comparison(part, op, zero);
    let not_real = call("NotElement", vec![w, id_expr("Reals")]);
    return Some(call(
      "Or",
      if n > 0 {
        vec![small, other, not_real]
      } else {
        vec![other, small, not_real]
      },
    ));
  }
  let known = |form: Expr| facts.sign(&eval(&form));
  match (is_negative_infinity(&lo), is_infinity(&hi)) {
    (true, true) => None,
    (below, above) if below || above => {
      let side = if above {
        beyond(&lo, false, false)
      } else {
        beyond(&hi, true, false)
      };
      if real {
        return Some(side.0);
      }
      let imaginary = comparison(
        call1("Im", q.clone()),
        ComparisonOp::NotEqual,
        Expr::Integer(0),
      );
      Some(call("Or", vec![imaginary, side.0]))
    }
    _ if real => {
      let mut sides = Vec::new();
      let past_lo = known(minus2(p.clone(), lo.clone())) == Some(1);
      let before_hi = known(minus2(hi.clone(), p.clone())) == Some(1);
      let both = !past_lo && !before_hi;
      if !before_hi {
        sides.push(beyond(&hi, true, !both));
      }
      if !past_lo {
        sides.push(beyond(&lo, false, !both));
      }
      Some(or(sides, None))
    }
    _ => Some(or(
      vec![beyond(&hi, true, true), beyond(&lo, false, true)],
      Some(call("NotElement", vec![q.clone(), id_expr("Reals")])),
    )),
  }
}

/// A definite integral, with what the poles that depend on a symbol mean for
/// it. `plain` is the integral without regard to them.
pub fn integral_past_poles(
  f: &Expr,
  var: &str,
  lo: &Expr,
  hi: &Expr,
  plain: impl FnOnce() -> Result<Expr, crate::InterpreterError>,
) -> Result<Option<Expr>, crate::InterpreterError> {
  let options = options();
  if ![f, lo, hi].into_iter().any(|e| {
    let mut names = BTreeSet::new();
    parameters(e, &mut names);
    names.remove(var);
    !names.is_empty()
  }) {
    return plain().map(Some);
  }
  let facts = AssumedSigns::active();
  let mut inside = Vec::new();
  let mut open = Vec::new();
  let poles: Vec<Pole> = crate::quietly(|| poles_of(f, var))
    .into_iter()
    .filter(|p| [&p.at, lo, hi].into_iter().any(has_symbols))
    .collect();
  for p in &poles {
    match place(&p.at, lo, hi, &facts) {
      Place::Inside => inside.push(p),
      Place::Open => open.push(p),
      Place::Outside => {}
    }
  }
  if poles.is_empty() {
    return plain().map(Some);
  }
  if !inside.is_empty() && !options.unconditional {
    crate::functions::integrate_singular::emit_idiv(f, lo, hi);
    return Ok(None);
  }
  let value = plain()?;
  if mentions_head(&value, "Integrate")
    || mentions_head(&value, "ConditionalExpression")
  {
    return Ok(Some(value));
  }
  let value =
    crate::quietly(|| in_short_form(&value, &facts, !inside.is_empty(), false));
  if options.unconditional {
    return Ok(Some(value));
  }
  // Poles at `s` and `-s` leave one condition on `s`.
  if let [p, q] = open.as_slice()
    && is_zero(&eval(&plus2(p.at.clone(), q.at.clone())))
    && let Some((a, b)) = numeric_range(lo, hi)
    && a <= 0.0
    && b >= 0.0
  {
    let reach = if -a > b { neg(lo.clone()) } else { hi.clone() };
    let (n, d, at, r) = scaled(&p.at);
    let at = if (n, d) == (-1, 1) && is_zero(&r) {
      at
    } else {
      p.at.clone()
    };
    return Ok(Some(conditional(
      value,
      off_range(&at, &eval(&neg(reach.clone())), &reach, &facts)
        .into_iter()
        .collect(),
    )));
  }
  let mut conditions: Vec<Expr> = Vec::new();
  for p in open {
    // A pole at a number between symbolic ends, or a logarithm between such
    // ends, needs conditions on its branch cut as well.
    if (has_symbols(lo) || has_symbols(hi))
      && (!has_symbols(&p.at) || mentions_head(&value, "Log"))
    {
      continue;
    }
    if let Some(c) =
      crate::quietly(|| off_range(&p.at, lo, hi, &facts)).map(|c| eval(&c))
      && !conditions
        .iter()
        .any(|o| expr_to_string(o) == expr_to_string(&c))
    {
      conditions.push(c);
    }
  }
  let value = crate::quietly(|| short_under(&value, &conditions, &facts));
  Ok(Some(conditional(value, conditions)))
}

fn numeric_range(lo: &Expr, hi: &Expr) -> Option<(f64, f64)> {
  try_eval_to_f64(lo).zip(try_eval_to_f64(hi))
}

/// `value` in the short form it has under each alternative of the
/// `conditions`, where that is one and the same.
fn short_under(
  value: &Expr,
  conditions: &[Expr],
  facts: &AssumedSigns,
) -> Expr {
  let [condition] = conditions else {
    return value.clone();
  };
  let alternatives = match condition {
    Expr::FunctionCall { name, args } if name == "Or" => args.to_vec(),
    single => vec![single.clone()],
  };
  let mut forms = alternatives.iter().map(|a| {
    let mut facts = facts.clone();
    // (Wolfram's form is the one off the ends of the range.)
    facts.assume(&match a {
      Expr::Comparison {
        operands,
        operators,
      } => Expr::Comparison {
        operands: operands.clone(),
        operators: operators
          .iter()
          .map(|o| match o {
            ComparisonOp::GreaterEqual => ComparisonOp::Greater,
            ComparisonOp::LessEqual => ComparisonOp::Less,
            other => *other,
          })
          .collect(),
      },
      other => other.clone(),
    });
    in_short_form(value, &facts, false, false)
  });
  let Some(first) = forms.next() else {
    return value.clone();
  };
  let text = expr_to_string(&first);
  if forms.all(|f| expr_to_string(&f) == text) {
    first
  } else {
    value.clone()
  }
}

/// `coefficient Log[argument]`, or a term without a single logarithm.
fn as_logarithm(term: &Expr) -> Option<(Expr, Expr)> {
  let mut argument = None;
  let mut rest = Vec::new();
  for factor in collect_multiplicative_factors(term) {
    match &factor {
      Expr::FunctionCall { name, args }
        if name == "Log" && args.len() == 1 && argument.is_none() =>
      {
        argument = Some(args[0].clone());
      }
      _ => rest.push(factor),
    }
  }
  Some((eval(&times(rest)), argument?))
}

fn leaf_count(e: &Expr) -> i128 {
  match ev("LeafCount", vec![e.clone()]) {
    Expr::Integer(k) => k,
    _ => i128::MAX,
  }
}

/// `value` with its logarithms brought to positive arguments and pairs of
/// them to one quotient, as far as the assumptions allow. An imaginary part
/// that stays is only written out for `branches`.
fn in_short_form(
  value: &Expr,
  facts: &AssumedSigns,
  branches: bool,
  any_coefficient: bool,
) -> Expr {
  if !mentions_head(value, "Log") {
    return tidy(value);
  }
  let expanded = ev("Expand", vec![value.clone()]);
  let mut logs: Vec<(Expr, Expr)> = Vec::new();
  let mut rest = Vec::new();
  let mut turns = Vec::new();
  for term in collect_additive_terms(&expanded) {
    let Some((c, u)) = as_logarithm(&term) else {
      rest.push(term);
      continue;
    };
    match facts.sign(&u) {
      Some(1) => logs.push((c, u)),
      Some(-1) => {
        turns.push(c.clone());
        logs.push((c, ev("Expand", vec![neg(u)])));
      }
      _ => return value.clone(),
    }
  }
  let turn = simplify(plus(turns));
  if !is_zero(&turn) {
    if !branches {
      return value.clone();
    }
    rest.push(times(vec![id_expr("I"), const_expr("Pi"), turn]));
  }
  let mut combined = Vec::new();
  while let Some((c, u)) = logs.pop() {
    let partner = logs
      .iter()
      .position(|(d, _)| is_zero(&simplify(plus2(c.clone(), d.clone()))));
    let Some(i) = partner.filter(|_| any_coefficient || !has_symbols(&c))
    else {
      combined.push(times2(c, call1("Log", u)));
      continue;
    };
    let (d, v) = logs.remove(i);
    // The one with a positive coefficient on top.
    let (c, over, under) = if expr_to_string(&c).starts_with('-') {
      (d, v, u)
    } else {
      (c, u, v)
    };
    let quotient = ev("Cancel", vec![div2(over, under)]);
    let apart = ev("Expand", vec![quotient.clone()]);
    let argument = if leaf_count(&apart) < leaf_count(&quotient) {
      apart
    } else {
      quotient
    };
    combined.push(times2(c, call1("Log", argument)));
  }
  rest.extend(combined);
  eval(&plus(rest))
}
