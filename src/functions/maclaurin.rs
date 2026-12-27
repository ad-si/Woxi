//! Expansions around 0 of special functions whose derivatives there cannot
//! be found by substitution: `SinIntegral'[x]` is `Sin[x]/x`, `CosIntegral`
//! starts with a logarithm, and `ProductLog` has no derivative rule at 0.
//!
//! `Series` and `Limit` replace a call whose argument vanishes at the point
//! by such an expansion, and go on with the polynomial.

use crate::functions::calculus_ast::is_constant_wrt;
use crate::functions::integrate_kernels::{evaluate, linear};
use crate::functions::math_ast::{make_rational, try_eval_to_f64};
use crate::functions::polynomial_ast::solve::substitute_expr;
use crate::helpers::*;
use crate::syntax::{Expr, expr_children, substitute_variable};

/// Terms kept for a limit: enough for a quotient by a small power.
const LIMIT_TERMS: i128 = 8;
/// Terms kept beyond the order of a series, for a quotient by a power.
const EXTRA_TERMS: i128 = 6;
/// The factorials in the coefficients stay within an `i128` up to here.
const MAX_TERMS: i128 = 26;

/// A call that is expanded in its last argument `t`.
#[derive(Clone)]
struct Special {
  call: Expr,
  name: String,
  /// The arguments before `t`.
  parameters: Vec<Expr>,
  argument: Expr,
}

fn factorial(k: i128) -> i128 {
  (1..=k).product()
}

fn int(n: i128) -> Expr {
  Expr::Integer(n)
}

fn digamma(n: i128) -> Expr {
  let harmonic = (1..n).map(|k| make_rational(1, k)).collect::<Vec<_>>();
  minus2(plus(harmonic), id_expr("EulerGamma"))
}

impl Special {
  fn new(e: &Expr) -> Option<Special> {
    let Expr::FunctionCall { name, args } = e else {
      return None;
    };
    let (argument, parameters) = args.split_last()?;
    let known = match (name.as_str(), parameters) {
      (
        "SinIntegral" | "SinhIntegral" | "CosIntegral" | "CoshIntegral"
        | "ExpIntegralEi" | "DawsonF" | "ProductLog" | "HarmonicNumber",
        [],
      ) => true,
      ("ExpIntegralE", [Expr::Integer(n)]) => (1..=12).contains(n),
      ("Gamma", [Expr::Integer(0)]) => true,
      ("StruveH" | "StruveL", [Expr::Integer(n)]) => (0..=12).contains(n),
      ("KelvinBer" | "KelvinBei", [Expr::Integer(0)]) => true,
      ("PolyLog", [_]) => true,
      _ => false,
    };
    known.then(|| Special {
      call: e.clone(),
      name: name.clone(),
      parameters: parameters.to_vec(),
      argument: argument.clone(),
    })
  }

  fn is_logarithmic(&self) -> bool {
    matches!(
      self.name.as_str(),
      "CosIntegral"
        | "CoshIntegral"
        | "ExpIntegralEi"
        | "ExpIntegralE"
        | "Gamma"
    )
  }

  /// The expansion up to `t^terms`, where `log` is the logarithm of `t`.
  fn expansion(&self, t: &Expr, log: &Expr, terms: i128) -> Expr {
    let power = |k: i128| pow2(t.clone(), int(k));
    let sum = |coefficient: &dyn Fn(i128) -> Option<Expr>| {
      (0..=terms)
        .filter_map(|k| Some(times2(coefficient(k)?, power(k))))
        .collect::<Vec<Expr>>()
    };
    // The sign of the even or odd terms of an alternating series.
    let alternating = |k: i128| if k / 2 % 2 == 0 { 1 } else { -1 };
    let start = || vec![id_expr("EulerGamma"), log.clone()];
    let all = match self.name.as_str() {
      "SinIntegral" | "SinhIntegral" => sum(&|k| {
        let sign = if self.name == "SinIntegral" {
          alternating(k)
        } else {
          1
        };
        (k % 2 == 1).then(|| make_rational(sign, k * factorial(k)))
      }),
      "CosIntegral" | "CoshIntegral" => {
        let mut all = start();
        all.extend(sum(&|k| {
          let sign = if self.name == "CosIntegral" {
            alternating(k)
          } else {
            1
          };
          (k > 0 && k % 2 == 0).then(|| make_rational(sign, k * factorial(k)))
        }));
        all
      }
      "ExpIntegralEi" => {
        let mut all = start();
        all.extend(sum(&|k| {
          (k > 0).then(|| make_rational(1, k * factorial(k)))
        }));
        all
      }
      "ExpIntegralE" | "Gamma" => {
        let n = match self.parameters[0] {
          Expr::Integer(n) if self.name == "ExpIntegralE" => n,
          _ => 1,
        };
        let sign = |k: i128| if k % 2 == 0 { 1 } else { -1 };
        let mut all = sum(&|k| {
          (k != n - 1)
            .then(|| make_rational(-sign(k), (k - n + 1) * factorial(k)))
        });
        all.push(times(vec![
          make_rational(sign(n - 1), factorial(n - 1)),
          power(n - 1),
          minus2(digamma(n), log.clone()),
        ]));
        all
      }
      // (-2)^j/(2 j + 1)!!
      "DawsonF" => sum(&|k| {
        let j = k / 2;
        (k % 2 == 1).then(|| {
          make_rational(
            (-2i128).pow(j as u32),
            (0..=j).map(|i| 2 * i + 1).product(),
          )
        })
      }),
      "ProductLog" => sum(&|k| {
        (k > 0).then(|| make_rational((-k).pow(k as u32 - 1), factorial(k)))
      }),
      "HarmonicNumber" => sum(&|k| {
        let derivative = call("PolyGamma", vec![int(k), int(1)]);
        (k > 0).then(|| div2(derivative, int(factorial(k))))
      }),
      "PolyLog" => sum(&|k| {
        let order = neg(self.parameters[0].clone());
        (k > 0).then(|| pow2(int(k), order))
      }),
      "KelvinBer" | "KelvinBei" => {
        let remainder = if self.name == "KelvinBer" { 0 } else { 2 };
        sum(&|k| {
          let half = factorial(k / 2);
          (k % 4 == remainder).then(|| {
            let sign = if k / 4 % 2 == 0 { 1 } else { -1 };
            make_rational(sign, 2i128.pow(k as u32) * half * half)
          })
        })
      }
      _ => {
        let n = match self.parameters[0] {
          Expr::Integer(n) => n,
          _ => 0,
        };
        let gamma = |j: i128| call1("Gamma", make_rational(2 * j + 3, 2));
        sum(&|k| {
          let twice = k - n - 1;
          (twice >= 0 && twice % 2 == 0).then(|| {
            let j = twice / 2;
            let sign = if self.name == "StruveH" && j % 2 == 1 {
              -1
            } else {
              1
            };
            div2(
              make_rational(sign, 2i128.pow(k as u32)),
              times2(gamma(j), gamma(j + n)),
            )
          })
        })
      }
    };
    plus(all)
  }
}

fn specials(e: &Expr, var: &str, out: &mut Vec<Special>) {
  if let Some(special) = Special::new(e)
    && !is_constant_wrt(&special.argument, var)
    && special.parameters.iter().all(|p| is_constant_wrt(p, var))
  {
    if !out.iter().any(|o| crate::evaluator::expr_equal(&o.call, e)) {
      out.push(special);
    }
    return;
  }
  for child in expr_children(e) {
    specials(child, var, out);
  }
}

fn logarithms(e: &Expr, out: &mut Vec<Expr>) {
  if let Expr::FunctionCall { name, args } = e
    && name == "Log"
    && args.len() == 1
    && !out.iter().any(|o| crate::evaluator::expr_equal(o, e))
  {
    out.push(e.clone());
  }
  for child in expr_children(e) {
    logarithms(child, out);
  }
}

fn vanishes(argument: &Expr, var: &str, point: &Expr) -> bool {
  matches!(
    evaluate(&substitute_variable(argument, var, point)),
    Expr::Integer(0)
  )
}

/// `f` with every special function whose argument vanishes at `point`
/// replaced by its expansion, to be used in `Series[f, {var, point, order}]`.
/// `None` when there is none.
pub(crate) fn expanded_for_series(
  f: &Expr,
  var: &str,
  point: &Expr,
  order: i128,
) -> Option<Expr> {
  let terms = order.checked_add(EXTRA_TERMS)?;
  if order < 0 || terms > MAX_TERMS {
    return None;
  }
  let mut found = Vec::new();
  specials(f, var, &mut found);
  // (`ExpIntegralEi` carries a branch term and has a rule in `Series`.)
  found
    .retain(|s| s.name != "ExpIntegralEi" && vanishes(&s.argument, var, point));
  if found.is_empty() {
    return None;
  }
  let mut result = f.clone();
  for special in &found {
    let log = call1("Log", special.argument.clone());
    let expansion = special.expansion(&special.argument, &log, terms);
    result = substitute_expr(&result, &special.call, &expansion);
  }
  Some(evaluate(&result))
}

/// `f` near `var = point` in terms of the distance `var > 0` from it, with
/// `side` 1 for the approach from above and -1 from below. Logarithms are
/// split so that they cancel: `Limit[Log[x] - CosIntegral[2 x], x -> 0]` is
/// `-EulerGamma - Log[2]`. `None` when there is nothing to replace or a
/// logarithm is not real on that side.
pub(crate) fn expanded_for_limit(
  f: &Expr,
  var: &str,
  point: &Expr,
  side: i128,
  two_sided: bool,
) -> Option<Expr> {
  let mut found = Vec::new();
  specials(f, var, &mut found);
  found.retain(|s| vanishes(&s.argument, var, point));
  let mut logs = Vec::new();
  logarithms(f, &mut logs);
  // `Log[c x]` is `Log[c] + Log[x]` for a positive `x`, whatever `c` is.
  let above = !two_sided && side == 1;
  if found.is_empty() {
    let near = |l: &Expr| {
      expr_children(l)
        .first()
        .is_some_and(|a| vanishes(a, var, point))
    };
    if !above || logs.iter().filter(|l| near(l)).count() < 2 {
      return None;
    }
    logs.retain(near);
  }
  let distance = id_expr(var);
  let moved = |e: &Expr| {
    let place = plus2(point.clone(), times2(int(side), distance.clone()));
    evaluate(&call1("Expand", substitute_variable(e, var, &place)))
  };
  // The slope of an argument that vanishes at the point.
  let slope = |argument: &Expr| {
    let (slope, offset) = linear(&moved(argument), var)?;
    matches!(offset, Expr::Integer(0)).then_some(slope)
  };
  // The sign of a rate, by the active assumptions if need be.
  let is_positive = |rate: &Expr| -> Option<bool> {
    if let Some(x) = try_eval_to_f64(rate) {
      return Some(x > 0.0);
    }
    match crate::functions::assumed_sign::AssumedSigns::active().sign(rate)? {
      1 => Some(true),
      -1 => Some(false),
      _ => None,
    }
  };
  let log_distance = || call1("Log", distance.clone());
  let mut replacements = Vec::new();
  for special in &found {
    let rate = slope(&special.argument)?;
    let mut log = log_distance();
    if special.is_logarithmic() {
      let known = is_positive(&rate);
      let positive = match known {
        Some(positive) => positive,
        None if above => true,
        None => return None,
      };
      // The principal value of `ExpIntegralEi` is real on both sides, a
      // logarithm next to it is not.
      let exponential = special.name == "ExpIntegralEi";
      if exponential && two_sided && !logs.is_empty()
        || !exponential && !positive
      {
        return None;
      }
      let size = if positive {
        rate.clone()
      } else {
        neg(rate.clone())
      };
      let constant = if exponential && known.is_none() {
        // The principal value for a rate of any sign.
        times2(
          make_rational(1, 2),
          minus2(
            call1("Log", size.clone()),
            call1("Log", pow2(size, int(-1))),
          ),
        )
      } else {
        call1("Log", size)
      };
      log = plus2(constant, log);
    }
    let t = times2(rate, distance.clone());
    replacements.push((
      special.call.clone(),
      special.expansion(&t, &log, LIMIT_TERMS),
    ));
  }
  if found.is_empty() || found.iter().any(Special::is_logarithmic) {
    for logarithm in &logs {
      let Expr::FunctionCall { args, .. } = logarithm else {
        continue;
      };
      if let Some(rate) = slope(&args[0]) {
        if !above && !is_positive(&rate)? {
          return None;
        }
        let split = plus2(call1("Log", rate), log_distance());
        replacements.push((logarithm.clone(), split));
      } else if found.is_empty() {
        return None;
      }
    }
  }
  // Placeholders keep the replacements out of each other's way.
  let placeholder = |i: usize| format!("Limit`part{i}");
  let mut result = f.clone();
  for (i, (from, _)) in replacements.iter().enumerate() {
    result = substitute_expr(&result, from, &id_expr(&placeholder(i)));
  }
  result = moved(&result);
  for (i, (_, to)) in replacements.iter().enumerate() {
    result = substitute_variable(&result, &placeholder(i), to);
  }
  Some(evaluate(&call1("Expand", result)))
}
