//! Definite integrals of waves: a rational function times sines and cosines
//! over the line or the half-line, by the residues in the upper half-plane,
//! and rational functions of `Cos[x]` and `Sin[x]` over a period.

use crate::functions::assumed_sign::{AssumedSigns, parameters};
use crate::functions::calculus_ast::{
  is_constant_wrt, is_infinity, is_negative_infinity,
};
use crate::functions::dsolve_tools::{
  coefficients, ev, eval, is_zero, mentions_head, simplify, together,
};
use crate::functions::integrate_kernels::conditional;
use crate::functions::math_ast::{make_rational, try_eval_to_f64};
use crate::functions::polynomial_ast::{
  collect_additive_terms, collect_multiplicative_factors, contains_var,
};
use crate::functions::symbolic_sums::{as_int, as_power, linear};
use crate::helpers::*;
use crate::syntax::{Expr, map_children, substitute_variable};

/// The highest degree of a denominator and the highest frequency handled.
const MAX_DEGREE: usize = 16;

fn int(n: i128) -> Expr {
  Expr::Integer(n)
}

fn imaginary_unit() -> Expr {
  id_expr("I")
}

fn has_parameters(e: &Expr) -> bool {
  let mut names = std::collections::BTreeSet::new();
  parameters(e, &mut names);
  !names.is_empty()
}

/// The value of the integral of `f` over `(lo, hi)`, `None` for one of
/// another kind.
pub(crate) fn wave_integral(
  f: &Expr,
  var: &str,
  lo: &Expr,
  hi: &Expr,
) -> Option<Expr> {
  if is_constant_wrt(f, var)
    || contains_var(lo, var)
    || contains_var(hi, var)
    || crate::syntax::contains_inexact(f)
    || crate::functions::integrate_poles::options().principal_value
  {
    return None;
  }
  crate::quietly(|| {
    if !["Sin", "Cos", "Sinc", "Tan"]
      .iter()
      .any(|h| mentions_head(f, h))
      && !crate::functions::assumed_sign::mentions_imaginary_unit(f)
    {
      return None;
    }
    let (constant, f) = without_constant(f, var);
    let value = if is_infinity(hi) {
      if is_negative_infinity(lo) {
        by_residues(&f, var, false)
      } else if is_zero(lo) {
        by_residues(&f, var, true)
      } else {
        None
      }
    } else {
      over_period(&f, var, lo, hi)
    }?;
    Some(scaled(&constant, value))
  })
}

/// `constant value`, the constant inside of a condition.
fn scaled(constant: &Expr, value: Expr) -> Expr {
  match value {
    Expr::FunctionCall { ref name, ref args }
      if name == "ConditionalExpression" && args.len() == 2 =>
    {
      call(
        "ConditionalExpression",
        vec![scaled(constant, args[0].clone()), args[1].clone()],
      )
    }
    _ => eval(&times2(constant.clone(), value)),
  }
}

/// The factors of `f` without `var`, and the others.
fn without_constant(f: &Expr, var: &str) -> (Expr, Expr) {
  let (constant, rest): (Vec<Expr>, Vec<Expr>) =
    collect_multiplicative_factors(f)
      .into_iter()
      .partition(|g| is_constant_wrt(g, var));
  (eval(&times(constant)), eval(&times(rest)))
}

/// `coefficient var^power` times `Cos` or `Sin` of `frequency var + phase`
/// (no wave for frequency 0). `imaginary` marks a factor `I`.
struct Wave {
  coefficient: Expr,
  power: usize,
  sine: bool,
  frequency: Expr,
  phase: Expr,
  imaginary: bool,
}

/// `Sinc[u]` as a quotient and `E^(I u)` by its cosine and sine.
fn by_sines(e: &Expr, var: &str) -> Expr {
  let e = &map_children(e, &|c| by_sines(c, var));
  if let Expr::FunctionCall { name, args } = e
    && name == "Sinc"
    && args.len() == 1
  {
    return div2(call1("Sin", args[0].clone()), args[0].clone());
  }
  if let Some((base, exponent)) = as_power(e)
    && matches!(&base, Expr::Constant(c) | Expr::Identifier(c) if c == "E")
    && contains_var(&exponent, var)
  {
    let angle = ev(
      "Expand",
      vec![times2(neg(imaginary_unit()), exponent.clone())],
    );
    if !crate::functions::assumed_sign::mentions_imaginary_unit(&angle)
      && linear(&angle, var).is_some()
    {
      return plus2(
        call1("Cos", angle.clone()),
        times2(imaginary_unit(), call1("Sin", angle)),
      );
    }
  }
  e.clone()
}

/// The terms of a product sum of powers and waves.
fn waves(e: &Expr, var: &str) -> Option<Vec<Wave>> {
  let reduced = ev("Expand", vec![ev("TrigReduce", vec![e.clone()])]);
  collect_additive_terms(&reduced)
    .iter()
    .map(|term| {
      let mut wave = Wave {
        coefficient: int(1),
        power: 0,
        sine: false,
        frequency: int(0),
        phase: int(0),
        imaginary: false,
      };
      let mut constants = Vec::new();
      let mut found = false;
      for factor in collect_multiplicative_factors(term) {
        match &factor {
          Expr::FunctionCall { name, args }
            if name == "Complex" && args.len() == 2 && is_zero(&args[0]) =>
          {
            wave.imaginary = true;
            constants.push(args[1].clone());
          }
          Expr::Identifier(i) | Expr::Constant(i) if i == "I" => {
            wave.imaginary = true;
          }
          g if is_constant_wrt(g, var) => {
            if crate::functions::assumed_sign::mentions_imaginary_unit(g) {
              return None;
            }
            constants.push(factor);
          }
          Expr::FunctionCall { name, args }
            if matches!(name.as_str(), "Sin" | "Cos")
              && args.len() == 1
              && !found =>
          {
            let (k, phase) = linear(&args[0], var)?;
            found = true;
            wave.sine = name == "Sin";
            wave.frequency = k;
            wave.phase = phase;
          }
          g => {
            wave.power += match as_power(g) {
              Some((base, n)) if is_var(&base, var) => {
                usize::try_from(as_int(&n)?).ok()?
              }
              _ if is_var(g, var) => 1,
              _ => return None,
            }
          }
        }
      }
      wave.coefficient = eval(&times(constants));
      Some(wave)
    })
    .collect()
}

fn is_var(e: &Expr, var: &str) -> bool {
  matches!(e, Expr::Identifier(v) if v == var)
}

/// A root `real + I imaginary` of a denominator, `imaginary >= 0`.
struct Pole {
  real: Expr,
  imaginary: Expr,
  order: usize,
}

/// The roots of `den` on and above the real axis.
fn poles(den: &Expr, var: &str, facts: &AssumedSigns) -> Option<Vec<Pole>> {
  let Expr::List(ref factors) = ev("FactorList", vec![den.clone()]) else {
    return None;
  };
  let mut out = Vec::new();
  for entry in factors {
    let Expr::List(pair) = entry else {
      return None;
    };
    let order = usize::try_from(as_int(&pair[1])?).ok()?;
    let c = coefficients(&pair[0], var)?;
    match c.as_slice() {
      [_] => {}
      [b, a] => out.push(Pole {
        real: simplify(neg(div2(b.clone(), a.clone()))),
        imaginary: int(0),
        order,
      }),
      [c, b, a] => {
        let minus_discriminant = simplify(minus2(
          times(vec![int(4), a.clone(), c.clone()]),
          pow2(b.clone(), int(2)),
        ));
        let twice = simplify(times2(int(2), a.clone()));
        let center = simplify(neg(div2(b.clone(), twice.clone())));
        match facts.sign(&minus_discriminant)? {
          1 => {
            let height = simplify(div2(
              positive_root(&minus_discriminant, facts),
              if facts.sign(a)? > 0 {
                twice
              } else {
                neg(twice)
              },
            ));
            out.push(Pole {
              real: center,
              imaginary: height,
              order,
            });
          }
          -1 => {
            let half = simplify(div2(
              positive_root(&eval(&neg(minus_discriminant)), facts),
              twice,
            ));
            for sign in [-1, 1] {
              out.push(Pole {
                real: simplify(plus2(
                  center.clone(),
                  times2(int(sign), half.clone()),
                )),
                imaginary: int(0),
                order,
              });
            }
          }
          _ => return None,
        }
      }
      _ => {
        if c.iter().any(has_parameters) {
          return None;
        }
        let equation = Expr::Comparison {
          operands: vec![pair[0].clone(), int(0)],
          operators: vec![crate::syntax::ComparisonOp::Equal],
        };
        let Expr::List(ref roots) =
          ev("SolveValues", vec![equation, id_expr(var)])
        else {
          return None;
        };
        if roots.len() != c.len() - 1 {
          return None;
        }
        for root in roots {
          if mentions_head(root, "Root") {
            return None;
          }
          let part = |head: &str| {
            simplify(call1("ComplexExpand", call1(head, root.clone())))
          };
          let imaginary = part("Im");
          let height = try_eval_to_f64(&imaginary)?;
          if height > -1e-12 {
            let real_root = height.abs() < 1e-12;
            out.push(Pole {
              real: part("Re"),
              imaginary: if real_root { int(0) } else { imaginary },
              order,
            });
          }
        }
      }
    }
  }
  Some(out)
}

/// The Taylor coefficients about `at` of a polynomial, `count` of them after
/// the first `skip`.
fn taylor(
  p: &Expr,
  var: &str,
  at: &Expr,
  skip: usize,
  count: usize,
) -> Vec<Expr> {
  let mut derivative = p.clone();
  let mut out = Vec::with_capacity(count);
  for n in 0..skip + count {
    if n >= skip {
      out.push(expanded(div2(
        substitute_variable(&derivative, var, at),
        call1("Factorial", int(n as i128)),
      )));
    }
    derivative = ev("D", vec![derivative, id_expr(var)]);
  }
  out
}

fn expanded(e: Expr) -> Expr {
  ev("Expand", vec![e])
}

fn cauchy(a: &[Expr], b: &[Expr], n: usize) -> Expr {
  plus(
    (0..=n)
      .map(|i| times2(a[i].clone(), b[n - i].clone()))
      .collect(),
  )
}

/// `∫ f` over the line, half of that for the half-line and an even `f`, as
/// the real part of `2 Pi I` times the residues of the sum of
/// `R[z] E^(I k z)`, a pole on the axis counting half.
fn by_residues(f: &Expr, var: &str, half: bool) -> Option<Expr> {
  let quotient = together(by_sines(f, var));
  let den = ev("Expand", vec![ev("Denominator", vec![quotient.clone()])]);
  let num = ev("Numerator", vec![quotient]);
  let degree = coefficients(&den, var)?.len() - 1;
  if degree == 0 || degree > MAX_DEGREE {
    return None;
  }
  if half {
    let mirror = |e: &Expr| substitute_variable(e, var, &neg(id_expr(var)));
    let odd_part = minus2(
      times2(mirror(&num), den.clone()),
      times2(num.clone(), mirror(&den)),
    );
    if !is_zero(&expanded(ev("TrigReduce", vec![eval(&odd_part)]))) {
      return None;
    }
  }
  let facts = AssumedSigns::active();
  let mut terms = waves(&num, var)?;
  if terms.iter().all(|w| is_zero(&w.frequency)) {
    return None;
  }
  let mut conditions = Vec::new();
  for w in &mut terms {
    if is_zero(&w.frequency) {
      if w.power + 2 > degree {
        return None;
      }
      continue;
    }
    if w.power + 1 > degree {
      return None;
    }
    match facts.sign(&w.frequency) {
      Some(1) => {}
      Some(-1) => {
        w.frequency = eval(&neg(w.frequency.clone()));
        w.phase = eval(&neg(w.phase.clone()));
        if w.sine {
          w.coefficient = eval(&neg(w.coefficient.clone()));
        }
      }
      None if !w.sine && is_zero(&w.phase) => {
        if !facts.is_real(&w.frequency) {
          let real =
            call("Element", vec![w.frequency.clone(), id_expr("Reals")]);
          if !conditions
            .iter()
            .any(|c| crate::evaluator::expr_equal(c, &real))
          {
            conditions.push(real);
          }
        }
        w.frequency = eval(&call1("Abs", w.frequency.clone()));
      }
      _ => return None,
    }
  }
  let poles = poles(&den, var, &facts)?;
  let mut parts = Vec::new();
  for imaginary in [false, true] {
    let terms: Vec<&Wave> =
      terms.iter().filter(|w| w.imaginary == imaginary).collect();
    if terms.is_empty() {
      continue;
    }
    let mut sum = Vec::new();
    for pole in &poles {
      sum.push(contribution(&terms, &den, var, pole)?);
    }
    let sum = plus(sum);
    parts.push(if imaginary {
      times2(imaginary_unit(), sum)
    } else {
      sum
    });
  }
  let scale = int(if half { 1 } else { 2 });
  let value = short_form(times2(scale, plus(parts)));
  Some(conditional(
    eval(&times2(const_expr("Pi"), value)),
    conditions,
  ))
}

/// `c (1 - E^(-2 k))` by the hyperbolic sine `2 c Sinh[k]/E^k`.
fn by_hyperbolic_sine(value: &Expr) -> Option<Expr> {
  let terms = collect_additive_terms(&expanded(value.clone()));
  let [constant, rest] = terms.as_slice() else {
    return None;
  };
  let factors = eval(&div2(rest.clone(), neg(constant.clone())));
  let (base, exponent) = as_power(&factors)?;
  if !matches!(&base, Expr::Constant(c) | Expr::Identifier(c) if c == "E") {
    return None;
  }
  let k = as_int(&exponent).filter(|n| *n < 0 && n % 2 == 0)? / -2;
  Some(eval(&times(vec![
    int(2),
    constant.clone(),
    call1("Sinh", int(k)),
    pow2(base, int(-k)),
  ])))
}

fn size(e: &Expr) -> i128 {
  match ev("LeafCount", vec![e.clone()]) {
    Expr::Integer(n) => n,
    _ => i128::MAX,
  }
}

/// A sum of waves of which the irrational coefficients are the same but for
/// rational numbers, those in front.
fn by_common_factor(value: &Expr) -> Option<Expr> {
  let is_wave = |e: &Expr| {
    matches!(e, Expr::FunctionCall { name, .. }
      if matches!(name.as_str(), "Cos" | "Sin"))
  };
  let split: Vec<(Expr, Expr)> =
    collect_additive_terms(&expanded(value.clone()))
      .iter()
      .map(|t| {
        let (waves, rest): (Vec<Expr>, Vec<Expr>) =
          collect_multiplicative_factors(t)
            .into_iter()
            .partition(is_wave);
        (eval(&times(rest)), eval(&times(waves)))
      })
      .collect();
  let common = &split.first().filter(|_| split.len() > 1)?.0;
  let mut terms = Vec::new();
  let mut numbers = Vec::new();
  for (coefficient, wave) in &split {
    let number = eval(&div2(coefficient.clone(), common.clone()));
    crate::functions::math_ast::expr_to_rational(&number)?;
    terms.push(times2(number.clone(), wave.clone()));
    numbers.push(number);
  }
  numbers
    .iter()
    .all(|n| as_int(n).is_some())
    .then(|| eval(&times2(common.clone(), plus(terms))))
}

/// The shortest of `value` simplified, without a common rational factor of
/// its terms and brought over one denominator.
fn short_form(value: Expr) -> Expr {
  if let Some(short) = by_hyperbolic_sine(&value) {
    return short;
  }
  if let Some(short) = by_common_factor(&value) {
    return short;
  }
  let simplified = simplify(value.clone());
  let content = ev("FactorTerms", vec![expanded(value.clone())]);
  let quotient = ev("Factor", vec![together(value)]);
  let whole = if size(&quotient) < size(&simplified) {
    quotient
  } else {
    simplified
  };
  if size(&content) + 1 < size(&whole) {
    content
  } else {
    whole
  }
}

/// The real part of `I` times the residue at `pole` (half of it on the
/// axis). `None` where the integrand has a pole on the axis.
fn contribution(
  terms: &[&Wave],
  den: &Expr,
  var: &str,
  pole: &Pole,
) -> Option<Expr> {
  let on_axis = is_zero(&pole.imaginary);
  // The parts of a pole with parameters stand as symbols for real numbers.
  let symbolic = has_parameters(&pole.real) || has_parameters(&pole.imaginary);
  let (u, v) = if symbolic {
    (id_expr("Integrate`u"), id_expr("Integrate`v"))
  } else {
    (pole.real.clone(), pole.imaginary.clone())
  };
  let at = if on_axis {
    u.clone()
  } else {
    eval(&plus2(u.clone(), times2(imaginary_unit(), v)))
  };
  let back = |e: Expr| {
    let e = substitute_variable(&e, "Integrate`u", &pole.real);
    eval(&substitute_variable(&e, "Integrate`v", &pole.imaginary))
  };
  let m = pole.order;
  let g = taylor(den, var, &at, m, m);
  // The coefficients of the reciprocal series.
  let mut h = vec![eval(&div2(int(1), g[0].clone()))];
  for n in 1..m {
    let rest = plus(
      (1..=n)
        .map(|i| times2(g[i].clone(), h[n - i].clone()))
        .collect(),
    );
    h.push(eval(&neg(times2(rest, h[0].clone()))));
  }
  let mut residue = Vec::new();
  // The real parts of the coefficients of `t^-m, …, t^-1`.
  let mut principal: Vec<Vec<Expr>> = vec![Vec::new(); m];
  for w in terms {
    let power = if w.power == 0 {
      int(1)
    } else {
      pow2(id_expr(var), int(w.power as i128))
    };
    let p =
      taylor(&eval(&times2(w.coefficient.clone(), power)), var, &at, 0, m);
    let rate = eval(&times2(imaginary_unit(), w.frequency.clone()));
    let e: Vec<Expr> = (0..m)
      .map(|n| {
        if n == 0 {
          int(1)
        } else {
          eval(&div2(
            pow2(rate.clone(), int(n as i128)),
            call1("Factorial", int(n as i128)),
          ))
        }
      })
      .collect();
    let a: Vec<Expr> = (0..m).map(|n| expanded(cauchy(&p, &e, n))).collect();
    let angle = eval(&plus2(
      times2(w.frequency.clone(), pole.real.clone()),
      w.phase.clone(),
    ));
    let (cosine, sine) = if is_zero(&w.frequency) {
      (int(1), int(0))
    } else {
      (
        eval(&call1("Cos", angle.clone())),
        eval(&call1("Sin", angle)),
      )
    };
    let decay = pow2(
      const_expr("E"),
      neg(times2(w.frequency.clone(), pole.imaginary.clone())),
    );
    for n in 0..m {
      let mut value = cauchy(&a, &h, n);
      if w.sine {
        value = times2(neg(imaginary_unit()), value);
      }
      let value = if symbolic {
        together(value)
      } else {
        simplify(value)
      };
      let (re, im) =
        if crate::functions::assumed_sign::mentions_imaginary_unit(&value) {
          let part = |head: &str| {
            back(ev("ComplexExpand", vec![call1(head, value.clone())]))
          };
          (part("Re"), part("Im"))
        } else {
          (back(value), int(0))
        };
      if on_axis {
        principal[n].push(minus2(
          times2(re.clone(), cosine.clone()),
          times2(im.clone(), sine.clone()),
        ));
      }
      if n + 1 == m {
        residue.push(times(vec![
          neg(plus2(times2(im, cosine.clone()), times2(re, sine.clone()))),
          decay.clone(),
        ]));
      }
    }
  }
  if principal
    .into_iter()
    .any(|p| !p.is_empty() && !is_zero(&simplify(plus(p))))
  {
    return None;
  }
  let sum = plus(residue);
  Some(if on_axis { div2(sum, int(2)) } else { sum })
}

/// A linear denominator `mean + cosine Cos[w x] + sine Sin[w x]`.
struct Circle {
  mean: Expr,
  cosine: Expr,
  sine: Expr,
  frequency: i128,
}

/// `e` as a mean value plus waves of a single integer frequency.
fn circle(e: &Expr, var: &str) -> Option<Circle> {
  let mut parts: [Vec<Expr>; 3] = [Vec::new(), Vec::new(), Vec::new()];
  let mut frequency = 0;
  for w in waves(e, var)? {
    if w.power > 0 || w.imaginary || !is_zero(&w.phase) {
      return None;
    }
    let k = as_int(&w.frequency)?;
    if k == 0 {
      parts[0].push(w.coefficient);
      continue;
    }
    if frequency != 0 && frequency != k.abs() {
      return None;
    }
    frequency = k.abs();
    if w.sine {
      parts[2].push(times2(int(k.signum()), w.coefficient));
    } else {
      parts[1].push(w.coefficient);
    }
  }
  let [mean, cosine, sine] = parts.map(|p| simplify(plus(p)));
  (frequency != 0).then_some(Circle {
    mean,
    cosine,
    sine,
    frequency,
  })
}

/// The part of the full period `(lo, hi)` is, where that is one of
/// `(0, Pi/2)`, `(0, Pi)` and any range of length `2 Pi`.
fn share_of_period(lo: &Expr, hi: &Expr) -> Option<i128> {
  let length = eval(&div2(minus2(hi.clone(), lo.clone()), const_expr("Pi")));
  match length {
    Expr::Integer(2) => Some(1),
    Expr::Integer(1) if is_zero(lo) => Some(2),
    _ if is_zero(lo)
      && crate::functions::math_ast::expr_to_rational(&length)
        == Some((1, 2)) =>
    {
      Some(4)
    }
    _ => None,
  }
}

/// `∫ f` of a rational function of waves over a period, or a half or a
/// quarter that is as good as the whole by symmetry.
fn over_period(f: &Expr, var: &str, lo: &Expr, hi: &Expr) -> Option<Expr> {
  let share = share_of_period(lo, hi)?;
  let pi = || const_expr("Pi");
  // Whether the integral over the part is as good as that over the period:
  // over a half of it for an even function or one of period `Pi`, over a
  // quarter for both.
  let symmetric = |sines: bool, even: bool| match share {
    1 => true,
    2 => !sines || even,
    _ => !sines && even,
  };
  let facts = AssumedSigns::active();
  // `a + b Cos` without zeros, turned positive.
  let positive = |c: &Circle| -> Option<(Expr, i128)> {
    let swing = simplify(plus2(
      pow2(c.cosine.clone(), int(2)),
      pow2(c.sine.clone(), int(2)),
    ));
    let sign = if is_zero(&c.sine) {
      let above = simplify(plus2(c.mean.clone(), c.cosine.clone()));
      let below = simplify(minus2(c.mean.clone(), c.cosine.clone()));
      let sign = facts.sign(&above)?;
      if sign == 0 || facts.sign(&below)? != sign {
        return None;
      }
      sign
    } else {
      let sign = facts.sign(&c.mean)?;
      if facts.sign(&simplify(minus2(
        pow2(c.mean.clone(), int(2)),
        swing.clone(),
      )))?
        != 1
      {
        return None;
      }
      sign
    };
    let square = minus2(pow2(c.mean.clone(), int(2)), swing);
    Some((positive_root(&square, &facts), i128::from(sign)))
  };
  if let Expr::FunctionCall { name, args } = f
    && name == "Log"
    && args.len() == 1
  {
    let c = circle(&args[0], var)?;
    if !symmetric(!is_zero(&c.sine), c.frequency % 2 == 0) {
      return None;
    }
    let touching = is_zero(&c.sine)
      && [&c.cosine, &neg(c.cosine.clone())]
        .iter()
        .any(|b| is_zero(&simplify(minus2(c.mean.clone(), (*b).clone()))));
    let root = if touching && facts.sign(&c.mean)? > 0 {
      int(0)
    } else {
      let (root, sign) = positive(&c)?;
      if sign < 0 {
        return None;
      }
      root
    };
    let mean = simplify(div2(plus2(c.mean, root), int(2)));
    let logarithm = match as_power(&mean) {
      Some((base, n)) if facts.sign(&base) == Some(1) => {
        times2(n, call1("Log", base))
      }
      _ => call1("Log", mean),
    };
    return Some(eval(&times(vec![make_rational(2, share), pi(), logarithm])));
  }
  let quotient = together(f.clone());
  let mut den = ev("Denominator", vec![quotient.clone()]);
  let mut num = ev("Numerator", vec![quotient]);
  if is_constant_wrt(&den, var) {
    return None;
  }
  let mut order = 1;
  let (constant, rest) =
    without_constant(&ev("Factor", vec![den.clone()]), var);
  if let Some((base, n)) = as_power(&rest) {
    order = usize::try_from(as_int(&n)?).ok()?;
    den = base;
    num = eval(&div2(num, constant));
  }
  if order > MAX_DEGREE {
    return None;
  }
  let mut c = circle(&den, var)?;
  let numerator = waves(&num, var)?;
  let sines = !is_zero(&c.sine) || numerator.iter().any(|w| w.sine);
  let even = c.frequency % 2 == 0
    && numerator
      .iter()
      .all(|w| as_int(&w.frequency).is_some_and(|k| k % 2 == 0));
  if !symmetric(sines, even) {
    return None;
  }
  let (root, sign) = positive(&c)?;
  if sign < 0 {
    c.mean = eval(&neg(c.mean));
    c.cosine = eval(&neg(c.cosine));
    if order % 2 == 1 {
      num = eval(&neg(num));
    }
  }
  let square = simplify(minus2(
    pow2(c.mean.clone(), int(2)),
    pow2(c.cosine.clone(), int(2)),
  ));
  // The mean values of `(a + b Cos)^-n`: `LegendreP[n - 1, a/s]/s^n`.
  let inverse = |n: usize| -> Expr {
    let s = "Integrate`s";
    let legendre = ev(
      "LegendreP",
      vec![int(n as i128 - 1), div2(c.mean.clone(), id_expr(s))],
    );
    let value = together(div2(legendre, pow2(id_expr(s), int(n as i128))));
    let part = |head: &str| {
      let part = ev(head, vec![value.clone()]);
      eval(&substitute_variable(&part, s, &root))
    };
    eval(&div2(simplify(part("Numerator")), part("Denominator")))
  };
  let mean = if is_constant_wrt(&num, var) {
    eval(&times2(num, inverse(order)))
  } else {
    if !is_zero(&c.sine) {
      return None;
    }
    // The numerator as a polynomial in `y = a + b Cos[w x]`.
    let y = "Integrate`y";
    let cosine = div2(minus2(id_expr(y), c.mean.clone()), c.cosine.clone());
    let mut polynomial = Vec::new();
    for w in waves(&num, var)? {
      if w.power > 0 || w.imaginary || !is_zero(&w.phase) {
        return None;
      }
      let k = as_int(&w.frequency)?.abs();
      if k > MAX_DEGREE as i128 {
        return None;
      }
      if w.sine || k % c.frequency != 0 {
        continue;
      }
      polynomial.push(times2(
        w.coefficient,
        ev("ChebyshevT", vec![int(k / c.frequency), cosine.clone()]),
      ));
    }
    let polynomial = expanded(plus(polynomial));
    let mut sum = Vec::new();
    for (q, a) in coefficients(&polynomial, y)?.into_iter().enumerate() {
      let by_square = simplify(div2(a.clone(), square.clone()));
      if q + 1 == order && size(&by_square) < size(&simplify(a.clone())) {
        sum.push(times2(by_square, root.clone()));
        continue;
      }
      let mean = if q < order {
        inverse(order - q)
      } else {
        // The even powers of the cosine have a mean value.
        let n = (q - order) as i128;
        plus(
          (0..=n / 2)
            .map(|i| {
              times(vec![
                call("Binomial", vec![int(n), int(2 * i)]),
                call("Binomial", vec![int(2 * i), int(i)]),
                if n == 2 * i {
                  int(1)
                } else {
                  pow2(c.mean.clone(), int(n - 2 * i))
                },
                if i == 0 {
                  int(1)
                } else {
                  pow2(div2(c.cosine.clone(), int(2)), int(2 * i))
                },
              ])
            })
            .collect(),
        )
      };
      sum.push(times2(a, mean));
    }
    plus(sum)
  };
  let mean = simplify(mean);
  let value = times2(make_rational(2, share), mean.clone());
  let value = if collect_additive_terms(&mean).len() == 2 {
    expanded(value)
  } else {
    value
  };
  Some(eval(&times2(pi(), value)))
}

/// The positive root of a positive `square`, whose factors that are squares
/// leave the root with their signs.
fn positive_root(square: &Expr, facts: &AssumedSigns) -> Expr {
  let whole = || -> Option<Expr> {
    let Expr::List(ref factors) = ev("FactorList", vec![square.clone()]) else {
      return None;
    };
    let mut parts = Vec::new();
    for entry in factors {
      let Expr::List(pair) = entry else {
        return None;
      };
      if is_constant_factor(&pair[0]) {
        let root = eval(&call1("Sqrt", pair[0].clone()));
        crate::functions::math_ast::expr_to_rational(&root)?;
        parts.push(root);
        continue;
      }
      let n = as_int(&pair[1]).filter(|n| n % 2 == 0)?;
      let sign = facts.sign(&pair[0]).filter(|s| *s != 0)?;
      parts.push(pow2(times2(int(sign.into()), pair[0].clone()), int(n / 2)));
    }
    Some(expanded(times(parts)))
  };
  whole()
    .unwrap_or_else(|| eval(&call1("Sqrt", simplify(expanded(square.clone())))))
}

fn is_constant_factor(e: &Expr) -> bool {
  crate::functions::math_ast::expr_to_rational(e).is_some()
}
