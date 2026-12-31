//! Fourier transform pairs by class of function, for the default parameters
//! `F[w] == 1/Sqrt[2 Pi] Integrate[f[t] E^(I w t), {t, -Infinity, Infinity}]`:
//!
//! - polynomials times exponentials on either half line, written with
//!   `HeavisideTheta`, `UnitStep`, `Sign`, `Abs`, `Sin`, `Cos` and `Exp`:
//!   rational functions of `w`, and `DiracDelta` for the parts that do not
//!   decay;
//! - polynomials times a Gaussian;
//! - rational functions, by their residues.

use crate::functions::dsolve_tools::{
  ev, eval, exponential, is_zero, together,
};
use crate::functions::math_ast::{make_rational, try_eval_to_f64};
use crate::helpers::*;
use crate::syntax::{Expr, expr_children, substitute_variable};

/// The transform of `f` in `t` at `w`; at a `w` written `-v` the result is
/// arranged as a function of `v`. `None` for a function of no known class.
pub(crate) fn fourier_pair(f: &Expr, t: &str, w: &Expr) -> Option<Expr> {
  let target = Target::new(w);
  hyperbolic_wave(f, t, &target)
    .or_else(|| exponential_pieces(f, t, &target))
    .or_else(|| gaussian(f, t, &target))
    .or_else(|| band_limited(f, t, &target))
    .or_else(|| rational_function(f, t, &target))
}

/// Transforms of single functions of `a$ t`, `w$` the point: the head, the
/// power, the function itself being even, and the form. (`a$` is symbolic or
/// positive.)
const WAVES: &[(&str, i128, bool, &str)] = &[
  ("Sech", 1, true, "Sqrt[Pi/2] Sech[Pi w$/(2 a$)]/a$"),
  ("Sech", 2, true, "Sqrt[Pi/2] w$ Csch[Pi w$/(2 a$)]/a$^2"),
  ("Tanh", 1, false, "I Sqrt[Pi/2] Csch[Pi w$/(2 a$)]/a$"),
  ("Csch", 1, false, "I Sqrt[Pi/2] Tanh[Pi w$/(2 a$)]/a$"),
  ("Coth", 1, false, "I Sqrt[Pi/2] Coth[Pi w$/(2 a$)]/a$"),
  ("Erf", 1, false, "I Sqrt[2/Pi]/(E^(w$^2/(4 a$^2)) w$)"),
];

/// The transform of `c f[a t]^n` for the functions in [`WAVES`], and of
/// `ArcTan`, `Log[Abs[t]]` and the cosine and the sine of `a t^2`.
fn hyperbolic_wave(f: &Expr, t: &str, target: &Target) -> Option<Expr> {
  wave_with_parity(f, t, target).map(|(value, _)| value)
}

/// [`hyperbolic_wave`] with whether the function is even.
fn wave_with_parity(
  f: &Expr,
  t: &str,
  target: &Target,
) -> Option<(Expr, bool)> {
  let (waves, mut constants): (Vec<Expr>, Vec<Expr>) =
    factors(f).into_iter().partition(|e| depends(e, t));
  let [wave] = waves.as_slice() else {
    return None;
  };
  let (base, exponent) =
    crate::functions::math_ast::extract_base_exponent(wave);
  let Expr::FunctionCall { name, args } = &base else {
    return None;
  };
  let ([argument], Expr::Integer(exponent)) = (args.as_slice(), &exponent)
  else {
    return None;
  };
  let point = target.point();
  let form = |template: &str, rate: &Expr| {
    crate::functions::primitive_rules::form(
      template,
      &[("a$", rate), ("w$", &point)],
    )
  };
  let one = int(1);
  let (value, even) = if name == "Log" {
    let magnitude = matches!(argument, Expr::FunctionCall { name, args }
      if name == "Abs"
        && matches!(args.as_slice(), [Expr::Identifier(v)] if v == t));
    if !magnitude || *exponent != 1 {
      return None;
    }
    let value = form(
      "-Sqrt[Pi/2]/Abs[w$] - EulerGamma Sqrt[2 Pi] DiracDelta[w$]",
      &one,
    );
    (value, true)
  } else {
    let line = coefficients(argument, t)?;
    match (name.as_str(), line.as_slice()) {
      ("Cos" | "Sin", [zero, middle, rate])
        if *exponent == 1
          && is_zero(zero)
          && is_zero(middle)
          && try_eval_to_f64(rate).is_some_and(|a| a > 0.0) =>
      {
        let value = form(
          if name == "Cos" {
            "(Cos[w$^2/(4 a$)] + Sin[w$^2/(4 a$)])/(2 Sqrt[a$])"
          } else {
            "(Cos[w$^2/(4 a$)] - Sin[w$^2/(4 a$)])/(2 Sqrt[a$])"
          },
          rate,
        );
        (value, true)
      }
      (_, [zero, rate]) if is_zero(zero) => {
        let numeric = try_eval_to_f64(rate);
        if numeric.is_some_and(|a| a <= 0.0) {
          return None;
        }
        if name == "ArcTan" && *exponent == 1 && numeric.is_some() {
          let value = form("I Sqrt[Pi/2]/(E^(Abs[w$]/a$) w$)", rate);
          (value, false)
        } else {
          let (_, _, even, template) = WAVES
            .iter()
            .find(|(head, power, ..)| head == name && power == exponent)?;
          (form(template, rate), *even)
        }
      }
      _ => return None,
    }
  };
  constants.push(value);
  Some((eval(&times(constants)), even))
}

/// The cosine transform of an even and the sine transform of an odd function
/// in [`WAVES`]: the Fourier transform, for the sine one without its `I`.
pub(crate) fn half_line_wave(
  f: &Expr,
  t: &str,
  w: &Expr,
  is_sin: bool,
) -> Option<Expr> {
  let (value, even) = wave_with_parity(f, t, &Target::new(w))?;
  if even == is_sin
    || crate::functions::dsolve_tools::mentions_head(&value, "DiracDelta")
  {
    return None;
  }
  Some(if is_sin {
    eval(&div2(value, const_expr("I")))
  } else {
    value
  })
}

/// `c Sin[a t]/t` and `c Sinc[a t]`, constant on `-a < w < a`, and the
/// triangle `UnitTriangle[t]`, whose transform is a squared `Sinc`.
fn band_limited(f: &Expr, t: &str, target: &Target) -> Option<Expr> {
  let mut constant = Vec::new();
  let mut wave = None;
  let mut over_t = false;
  for factor in factors(f) {
    if !depends(&factor, t) {
      constant.push(factor);
      continue;
    }
    if let Some((base, Expr::Integer(-1))) =
      crate::functions::symbolic_sums::as_power(&factor)
      && matches!(&base, Expr::Identifier(v) if v == t)
      && !over_t
    {
      over_t = true;
      continue;
    }
    match &factor {
      Expr::FunctionCall { name, args }
        if args.len() == 1 && wave.is_none() =>
      {
        wave = Some((name.clone(), args[0].clone()));
      }
      _ => return None,
    }
  }
  let (name, argument) = wave?;
  let rate = ev("Divide", vec![argument, crate::helpers::id_expr(t)]);
  if depends(&rate, t) {
    return None;
  }
  let w = target.variable.clone();
  let value = match (name.as_str(), over_t) {
    ("UnitTriangle", false) if matches!(rate, Expr::Integer(1)) => div2(
      power(call1("Sinc", div2(w, int(2))), 2),
      sqrt(times2(int(2), const_expr("Pi"))),
    ),
    ("Sin", true) | ("Sinc", false) => {
      if name == "Sinc" {
        constant.push(power(rate.clone(), -1));
      }
      times(vec![
        make_rational(1, 2),
        sqrt(div2(const_expr("Pi"), int(2))),
        plus2(
          call1("Sign", minus2(rate.clone(), w.clone())),
          call1("Sign", plus2(rate, w)),
        ),
      ])
    }
    _ => return None,
  };
  constant.push(value);
  Some(eval(&times(constant)))
}

/// `DiracDelta[a + w]`, for `w == -v` turned around to `DiracDelta[v - a]`.
pub(crate) fn delta_at(a: Expr, w: &Expr) -> Expr {
  let target = Target::new(w);
  let a = ev("Times", vec![int(target.sign), a]);
  let negative = |e: &Expr| {
    factors(e)
      .first()
      .and_then(try_eval_to_f64)
      .is_some_and(|c| c < 0.0)
  };
  // DiracDelta is even: nothing but minus signs turns around as well.
  let turn = if negative(&a) && negative(&target.variable) {
    -1
  } else {
    1
  };
  call1(
    "DiracDelta",
    plus2(times2(int(turn), target.variable), times2(int(turn), a)),
  )
}

/// The scale and the inner factor of the transform with the parameters
/// `{a, b}`: `scale F[factor w]`, `F` the one with the default parameters.
/// The inverse has `-a` and `-b`.
pub(crate) struct Convention {
  a: Expr,
  b: Expr,
}

impl Convention {
  pub(crate) fn new(a: &Expr, b: &Expr, inverse: bool) -> Self {
    let turned = |e: &Expr| if inverse { neg(e.clone()) } else { e.clone() };
    Self {
      a: eval(&turned(a)),
      b: eval(&turned(b)),
    }
  }

  pub(crate) fn is_default(&self) -> bool {
    is_zero(&self.a) && matches!(self.b, Expr::Integer(1 | -1))
  }

  pub(crate) fn point(&self, w: &Expr) -> Expr {
    ev("Times", vec![self.b.clone(), w.clone()])
  }

  /// The transform from the value of the default one.
  pub(crate) fn scaled(&self, value: Expr) -> Expr {
    if self.is_default() {
      return value;
    }
    if let Expr::FunctionCall { name, args } = &value
      && name == "Plus"
    {
      return eval(&plus(
        args.iter().map(|term| self.scaled(term.clone())).collect(),
      ));
    }
    if crate::functions::dsolve_tools::mentions_head(&value, "Sign") {
      // The two halves of the indicator function are kept apart.
      let expanded = ev("Expand", vec![value.clone()]);
      if matches!(&expanded, Expr::FunctionCall { name, .. } if name == "Plus")
      {
        return self.scaled(expanded);
      }
    }
    let width = sqrt(call1("Abs", self.b.clone()));
    if try_eval_to_f64(&self.a).is_some() {
      let normalization = pow2(
        times2(int(2), const_expr("Pi")),
        div2(self.a.clone(), int(2)),
      );
      return eval(&times(vec![value, normalization, width]));
    }
    // (2 Pi)^(a/2) takes up the powers of 2 and Pi of the value.
    let mut exponents = [self.a.clone(), self.a.clone()];
    let mut rest = vec![width];
    for factor in factors(&value) {
      let (base, exponent) =
        crate::functions::math_ast::extract_base_exponent(&factor);
      let slot = match &base {
        Expr::Integer(2) => 0,
        Expr::Constant(n) | Expr::Identifier(n) if n == "Pi" => 1,
        _ => {
          rest.push(factor);
          continue;
        }
      };
      exponents[slot] =
        plus2(exponents[slot].clone(), times2(int(2), exponent));
    }
    let [two, pi] = exponents;
    rest.push(sqrt(times2(pow2(int(2), two), pow2(const_expr("Pi"), pi))));
    eval(&times(rest))
  }
}

/// The point of the transform, `sign * variable`.
struct Target {
  sign: i128,
  variable: Expr,
}

impl Target {
  fn new(w: &Expr) -> Self {
    let negated = ev("Times", vec![Expr::Integer(-1), w.clone()]);
    if matches!(w, Expr::Identifier(_))
      || !matches!(negated, Expr::Identifier(_))
    {
      Self {
        sign: 1,
        variable: w.clone(),
      }
    } else {
      Self {
        sign: -1,
        variable: negated,
      }
    }
  }

  /// The point itself.
  fn point(&self) -> Expr {
    times2(Expr::Integer(self.sign), self.variable.clone())
  }
}

fn int(n: i128) -> Expr {
  Expr::Integer(n)
}

fn i_times(e: Expr) -> Expr {
  times2(const_expr("I"), e)
}

fn power(base: Expr, exponent: i128) -> Expr {
  pow2(base, int(exponent))
}

fn sqrt(e: Expr) -> Expr {
  call1("Sqrt", e)
}

fn depends(e: &Expr, t: &str) -> bool {
  matches!(e, Expr::Identifier(n) if n == t)
    || expr_children(e).into_iter().any(|c| depends(c, t))
}

/// The factors of an evaluated product.
fn factors(e: &Expr) -> Vec<Expr> {
  crate::functions::polynomial_ast::collect_multiplicative_factors(e)
}

/// The terms of an evaluated sum.
fn terms(e: &Expr) -> Vec<Expr> {
  crate::functions::polynomial_ast::collect_additive_terms(e)
}

/// The coefficients of a polynomial in `t`, constant term first.
fn coefficients(e: &Expr, t: &str) -> Option<Vec<Expr>> {
  if !matches!(
    ev("PolynomialQ", vec![e.clone(), id_expr(t)]),
    Expr::Identifier(ref q) if q == "True"
  ) {
    return None;
  }
  match ev("CoefficientList", vec![e.clone(), id_expr(t)]) {
    Expr::List(ref items) if items.iter().all(|c| !depends(c, t)) => {
      Some(items.to_vec())
    }
    _ => None,
  }
}

/// A Gaussian rational `(re + im I)/den`, `den > 0`, in lowest terms.
#[derive(Clone, Copy, PartialEq, Debug)]
struct Gauss {
  re: i128,
  im: i128,
  den: i128,
}

fn gcd(a: i128, b: i128) -> i128 {
  if b == 0 { a.abs() } else { gcd(b, a % b) }
}

impl Gauss {
  const ZERO: Self = Self {
    re: 0,
    im: 0,
    den: 1,
  };
  const ONE: Self = Self {
    re: 1,
    im: 0,
    den: 1,
  };
  const I: Self = Self {
    re: 0,
    im: 1,
    den: 1,
  };

  fn new(re: i128, im: i128, den: i128) -> Self {
    let g = gcd(gcd(re, im), den).max(1) * den.signum();
    Self {
      re: re / g,
      im: im / g,
      den: den / g,
    }
  }

  fn from_expr(e: &Expr) -> Option<Self> {
    let part = |head: &str| {
      crate::functions::math_ast::expr_to_rational(&ev(head, vec![e.clone()]))
    };
    let (a, b) = part("Re")?;
    let (c, d) = part("Im")?;
    Some(Self::new(
      a.checked_mul(d)?,
      c.checked_mul(b)?,
      b.checked_mul(d)?,
    ))
  }

  fn add(self, o: Self) -> Option<Self> {
    let cross = |a: i128, b: i128| {
      a.checked_mul(o.den)?.checked_add(b.checked_mul(self.den)?)
    };
    Some(Self::new(
      cross(self.re, o.re)?,
      cross(self.im, o.im)?,
      self.den.checked_mul(o.den)?,
    ))
  }

  fn mul(self, o: Self) -> Option<Self> {
    Some(Self::new(
      self
        .re
        .checked_mul(o.re)?
        .checked_sub(self.im.checked_mul(o.im)?)?,
      self
        .re
        .checked_mul(o.im)?
        .checked_add(self.im.checked_mul(o.re)?)?,
      self.den.checked_mul(o.den)?,
    ))
  }

  fn neg(self) -> Self {
    Self {
      re: -self.re,
      im: -self.im,
      den: self.den,
    }
  }

  fn inverse(self) -> Option<Self> {
    let norm = self
      .re
      .checked_mul(self.re)?
      .checked_add(self.im.checked_mul(self.im)?)?;
    (norm != 0).then_some(())?;
    Some(Self::new(
      self.re.checked_mul(self.den)?,
      self.im.checked_mul(self.den)?.checked_neg()?,
      norm,
    ))
  }

  fn powi(self, n: usize) -> Option<Self> {
    (0..n).try_fold(Self::ONE, |p, _| p.mul(self))
  }

  fn integer(n: i128) -> Self {
    Self::new(n, 0, 1)
  }

  fn factorial(n: usize) -> Option<Self> {
    (1..=n as i128).try_fold(Self::ONE, |p, k| p.mul(Self::integer(k)))
  }

  fn is_zero(self) -> bool {
    self.re == 0 && self.im == 0
  }

  fn expr(self) -> Expr {
    eval(&plus2(
      make_rational(self.re, self.den),
      i_times(make_rational(self.im, self.den)),
    ))
  }
}

/// A polynomial over the Gaussian rationals, constant term first.
type Poly = Vec<Gauss>;

fn poly_mul(a: &Poly, b: &Poly) -> Option<Poly> {
  let mut out = vec![Gauss::ZERO; a.len() + b.len() - 1];
  for (i, x) in a.iter().enumerate() {
    for (j, y) in b.iter().enumerate() {
      out[i + j] = out[i + j].add(x.mul(*y)?)?;
    }
  }
  Some(out)
}

fn poly_add(a: &Poly, b: &Poly) -> Option<Poly> {
  let mut out = vec![Gauss::ZERO; a.len().max(b.len())];
  for p in [a, b] {
    for (slot, c) in out.iter_mut().zip(p) {
      *slot = slot.add(*c)?;
    }
  }
  while out.last().is_some_and(|c| c.is_zero()) {
    out.pop();
  }
  Some(out)
}

fn poly_scale(a: &Poly, k: Gauss) -> Option<Poly> {
  a.iter().map(|c| c.mul(k)).collect()
}

/// `v - r`.
fn linear(r: Gauss) -> Poly {
  vec![r.neg(), Gauss::ONE]
}

/// `p / (v - r)` when `r` is a root.
fn divide_root(p: &Poly, r: Gauss) -> Option<Poly> {
  let mut quotient = vec![Gauss::ZERO; p.len().checked_sub(1)?];
  let mut carry = Gauss::ZERO;
  for k in (0..p.len()).rev() {
    let value = p[k].add(carry.mul(r)?)?;
    if k == 0 {
      return value.is_zero().then_some(quotient);
    }
    quotient[k - 1] = value;
    carry = value;
  }
  None
}

/// `k` and a polynomial with whole coefficients and no common factor, with
/// `p == k * primitive`; a positive leading coefficient where `p` is a
/// multiple of a real polynomial, or always when `monic` asks for it.
fn primitive(p: &Poly, monic: bool) -> Option<(Gauss, Poly)> {
  let lead = *p.last()?;
  let unit = poly_scale(p, lead.inverse()?)?;
  let real = unit.iter().all(|c| c.im == 0);
  let (mut k, mut q) = if real || monic {
    (lead, unit)
  } else {
    (Gauss::ONE, p.clone())
  };
  let mut den = 1i128;
  for c in &q {
    den = (den / gcd(den, c.den)).checked_mul(c.den)?;
  }
  q = poly_scale(&q, Gauss::integer(den))?;
  k = k.mul(Gauss::new(1, 0, den))?;
  let common = q.iter().fold(0, |g, c| gcd(gcd(g, c.re), c.im)).max(1);
  q = poly_scale(&q, Gauss::new(1, 0, common))?;
  k = k.mul(Gauss::integer(common))?;
  Some((k, q))
}

/// `p` at `v`, with the powers of `v` it has as a factor in front.
fn poly_expr(p: &Poly, v: &Expr) -> Expr {
  let lowest = p.iter().position(|c| !c.is_zero()).unwrap_or(0);
  let sum = eval(&plus(
    p[lowest..]
      .iter()
      .enumerate()
      .map(|(n, c)| times2(c.expr(), power(v.clone(), n as i128)))
      .collect(),
  ));
  times2(power(v.clone(), lowest as i128), sum)
}

/// `k/Sqrt[2 Pi]`.
fn over_sqrt_two_pi(k: Expr) -> Expr {
  eval(&div2(k, sqrt(times2(int(2), const_expr("Pi")))))
}

/// `c t^n E^(rate t)` on one half line.
struct Piece {
  coefficient: Expr,
  degree: usize,
  rate: Expr,
}

/// `f` as a sum of polynomials times exponentials; `None` if it is not.
fn split_pieces(f: &Expr, t: &str) -> Option<Vec<Piece>> {
  let expanded = ev("Expand", vec![ev("TrigToExp", vec![f.clone()])]);
  if is_zero(&expanded) {
    return Some(Vec::new());
  }
  let mut out: Vec<Piece> = Vec::new();
  for term in terms(&expanded) {
    let mut constants = Vec::new();
    let mut degree = 0usize;
    let mut exponent = int(0);
    for factor in factors(&term) {
      if !depends(&factor, t) {
        constants.push(factor);
        continue;
      }
      match crate::functions::math_ast::extract_base_exponent(&factor) {
        (Expr::Identifier(ref n), Expr::Integer(k)) if n == t && k > 0 => {
          degree += usize::try_from(k).ok()?;
        }
        (Expr::Constant(ref e) | Expr::Identifier(ref e), p) if e == "E" => {
          exponent = plus2(exponent, p);
        }
        _ => return None,
      }
    }
    let rates = coefficients(&eval(&exponent), t)?;
    if rates.len() > 2 {
      return None;
    }
    if let Some(constant) = rates.first() {
      constants.push(exponential(constant.clone()));
    }
    let coefficient = eval(&times(constants));
    let rate = rates.get(1).cloned().unwrap_or(int(0));
    match out.iter_mut().find(|p| {
      p.degree == degree && crate::evaluator::expr_equal(&p.rate, &rate)
    }) {
      Some(p) => {
        p.coefficient = ev("Plus", vec![p.coefficient.clone(), coefficient]);
      }
      None => out.push(Piece {
        coefficient,
        degree,
        rate,
      }),
    }
  }
  out.retain(|p| !is_zero(&p.coefficient));
  Some(out)
}

/// The points where the step functions in `f` switch, `None` when one is not
/// a linear function of `t`.
fn switching_points(e: &Expr, t: &str, out: &mut Vec<Expr>) -> Option<()> {
  if let Expr::FunctionCall { name, args } = e
    && matches!(
      name.as_str(),
      "HeavisideTheta" | "UnitStep" | "Sign" | "Abs" | "RealAbs"
    )
    && args.iter().any(|a| depends(a, t))
  {
    let [arg] = args.as_slice() else {
      return None;
    };
    let line = coefficients(arg, t)?;
    let [offset, slope] = line.as_slice() else {
      return None;
    };
    try_eval_to_f64(slope)?;
    let point = eval(&div2(neg(offset.clone()), slope.clone()));
    if !out.iter().any(|p| crate::evaluator::expr_equal(p, &point)) {
      out.push(point);
    }
    return Some(());
  }
  for child in expr_children(e) {
    switching_points(child, t, out)?;
  }
  Some(())
}

/// `f` where `t` has the sign `side`: the steps at 0 become constants.
fn on_side(e: &Expr, t: &str, side: f64) -> Expr {
  if let Expr::FunctionCall { name, args } = e
    && let [arg] = args.as_slice()
    && depends(arg, t)
    && let head @ ("HeavisideTheta" | "UnitStep" | "Sign" | "Abs" | "RealAbs") =
      name.as_str()
  {
    let slope = coefficients(arg, t)
      .and_then(|c| try_eval_to_f64(c.get(1)?))
      .unwrap_or(1.0);
    let up = slope * side > 0.0;
    return match head {
      "Sign" => int(if up { 1 } else { -1 }),
      "Abs" | "RealAbs" if up => arg.clone(),
      "Abs" | "RealAbs" => neg(arg.clone()),
      _ => int(i128::from(up)),
    };
  }
  crate::syntax::map_children(e, &|c| on_side(c, t, side))
}

/// Whether `E^(rate t)` decays (`Some(true)`), stays bounded (`Some(false)`)
/// or grows (`None`) towards the end of the given side. A symbolic rate is
/// taken to decay, as wolframscript does, and `I` times a symbol to be
/// imaginary.
fn decays(rate: &Expr, side: f64) -> Option<bool> {
  match try_eval_to_f64(&ev("Re", vec![rate.clone()])) {
    Some(re) if re * side < 0.0 => Some(true),
    Some(0.0) => Some(false),
    Some(_) => None,
    None => {
      let turned =
        ev("Expand", vec![times2(neg(const_expr("I")), rate.clone())]);
      Some(mentions_i(&turned))
    }
  }
}

fn mentions_i(e: &Expr) -> bool {
  matches!(e, Expr::Identifier(n) | Expr::Constant(n) if n == "I")
    || crate::functions::predicate_ast::is_complex_number(e)
    || expr_children(e).into_iter().any(mentions_i)
}

/// Whether nothing but `Sinh` and `Cosh` of symbols, with constants and
/// powers of `t`, is to be transformed: they grow on both sides.
fn only_grows(f: &Expr, t: &str) -> bool {
  factors(f).iter().any(|factor| {
    matches!(factor, Expr::FunctionCall { name, args }
      if matches!(name.as_str(), "Sinh" | "Cosh")
        && args.iter().any(|a| depends(a, t)))
  })
}

/// Polynomials times exponentials on the two half lines.
fn exponential_pieces(f: &Expr, t: &str, w: &Target) -> Option<Expr> {
  let mut points = Vec::new();
  switching_points(f, t, &mut points)?;
  // Without a step, no exponential decays on both sides; every one is a
  // DiracDelta, at a complex point if need be.
  let everywhere = points.is_empty();
  if everywhere && only_grows(f, t) {
    return None;
  }
  let shift = match points.as_slice() {
    [] => int(0),
    [p] => p.clone(),
    _ => return None,
  };
  if !is_zero(&shift) {
    // f(t + c) switches at 0, and transforms to E^(-I c w) F.
    let moved = eval(&substitute_variable(
      f,
      t,
      &plus2(id_expr(t), shift.clone()),
    ));
    let mut left = Vec::new();
    switching_points(&moved, t, &mut left)?;
    if !left.iter().all(is_zero) {
      return None;
    }
    return Some(eval(&times2(
      exponential(i_times(times2(shift, w.point()))),
      exponential_pieces(&moved, t, w)?,
    )));
  }
  let right = split_pieces(&eval(&on_side(f, t, 1.0)), t)?;
  let left = split_pieces(&eval(&on_side(f, t, -1.0)), t)?;
  // The parts that do not decay contribute a DiracDelta, half of it for
  // each side they are on.
  let mut deltas: Vec<Expr> = Vec::new();
  let mut poles: Vec<(Expr, usize, Expr)> = Vec::new();
  for (pieces, side) in [(&right, 1), (&left, -1)] {
    for piece in pieces {
      let steady = if everywhere {
        let growth = crate::functions::predicate_ast::is_numeric_q(&piece.rate)
          && try_eval_to_f64(&piece.rate).is_some_and(|r| r != 0.0);
        if growth {
          return None;
        }
        true
      } else {
        !decays(&piece.rate, side as f64)?
      };
      if steady {
        let n = piece.degree as i128;
        let frequency = ev(
          "Expand",
          vec![times2(const_expr("I"), neg(piece.rate.clone()))],
        );
        // w + frequency, turned around to start with the variable.
        let argument =
          plus2(w.variable.clone(), times2(int(w.sign), frequency));
        let delta = if n == 0 {
          call1("DiracDelta", argument)
        } else {
          Expr::CurriedCall {
            func: Box::new(Expr::CurriedCall {
              func: Box::new(call1("Derivative", int(n))),
              args: vec![id_expr("DiracDelta")],
            }),
            args: vec![argument],
          }
        };
        deltas.push(times(vec![
          piece.coefficient.clone(),
          sqrt(div2(const_expr("Pi"), int(2))),
          power(times2(int(-w.sign), const_expr("I")), n),
          delta,
        ]));
      }
      poles.push((
        times2(int(side), piece.coefficient.clone()),
        piece.degree,
        piece.rate.clone(),
      ));
    }
  }
  // Equal parts on both sides leave no pole.
  let mut merged: Vec<(Expr, usize, Expr)> = Vec::new();
  for (c, n, rate) in poles {
    match merged
      .iter_mut()
      .find(|(_, m, r)| *m == n && crate::evaluator::expr_equal(r, &rate))
    {
      Some(entry) => entry.0 = ev("Plus", vec![entry.0.clone(), c]),
      None => merged.push((eval(&c), n, rate)),
    }
  }
  merged.retain(|(c, ..)| !is_zero(c));
  let mut parts = deltas;
  // What keeps w away from 0 is kept apart from what decays.
  let (steady, decaying): (Vec<_>, Vec<_>) =
    merged.into_iter().partition(|(_, _, rate)| is_zero(rate));
  for group in [steady, decaying] {
    parts.extend(pole_sum(group, w)?);
  }
  Some(eval(&plus(parts)))
}

/// `Sum[c n!/(Sqrt[2 Pi] (-rate - I w)^(n + 1))]` as one fraction for every
/// common irrational factor of the coefficients.
fn pole_sum(
  mut poles: Vec<(Expr, usize, Expr)>,
  w: &Target,
) -> Option<Vec<Expr>> {
  let mut out = Vec::new();
  while !poles.is_empty() {
    let irrational = |c: &Expr| {
      eval(&times(
        factors(c)
          .into_iter()
          .filter(|f| Gauss::from_expr(f).is_none())
          .collect(),
      ))
    };
    let common = irrational(&poles[0].0);
    let (group, rest): (Vec<_>, Vec<_>) =
      poles.into_iter().partition(|(c, ..)| {
        crate::evaluator::expr_equal(&irrational(c), &common)
      });
    poles = rest;
    let exact: Option<Vec<(Gauss, usize, Gauss)>> = group
      .iter()
      .map(|(c, n, rate)| {
        let c = eval(&div2(c.clone(), common.clone()));
        Some((Gauss::from_expr(&c)?, *n, Gauss::from_expr(rate)?))
      })
      .collect();
    if let Some(exact) = exact {
      out.push(eval(&times2(common, exact_pole_sum(&exact, w)?)));
      continue;
    }
    for (c, n, rate) in group {
      // An imaginary rate `I k`, over `(k + w)^(n + 1)`.
      if Gauss::from_expr(&rate).is_none() && decays(&rate, 1.0) == Some(false)
      {
        let frequency =
          ev("Expand", vec![times2(neg(const_expr("I")), rate.clone())]);
        let order = n as i128 + 1;
        out.push(eval(&div2(
          times(vec![
            c,
            call1("Factorial", int(n as i128)),
            power(const_expr("I"), order),
          ]),
          times2(
            sqrt(times2(int(2), const_expr("Pi"))),
            power(plus2(frequency, w.point()), order),
          ),
        )));
        continue;
      }
      // The coefficient carries the sign of the side.
      let left = decays(&rate, 1.0).is_none()
        || matches!(factors(&rate).first(), Some(Expr::Identifier(_)));
      let (sign, base) = if left {
        (
          if n % 2 == 0 { -1 } else { 1 },
          plus2(rate.clone(), i_times(w.point())),
        )
      } else {
        (1, plus2(neg(rate.clone()), neg(i_times(w.point()))))
      };
      out.push(eval(&div2(
        times(vec![int(sign), c, call1("Factorial", int(n as i128))]),
        times2(
          sqrt(times2(int(2), const_expr("Pi"))),
          power(base, n as i128 + 1),
        ),
      )));
    }
  }
  Some(out)
}

/// The sum over exact poles: numerator without a common factor over the
/// denominator grouped by multiplicity.
fn exact_pole_sum(poles: &[(Gauss, usize, Gauss)], w: &Target) -> Option<Expr> {
  // c n!/(-rate - I w)^(n+1) == c I^(n+1) n!/(w - I rate)^(n+1), and
  // w - r == sign (v - sign r).
  let sign = Gauss::integer(w.sign);
  let mut roots: Vec<(Gauss, usize)> = Vec::new();
  for (_, n, rate) in poles {
    let root = Gauss::I.mul(*rate)?.mul(sign)?;
    match roots.iter_mut().find(|(r, _)| *r == root) {
      Some(entry) => entry.1 = entry.1.max(n + 1),
      None => roots.push((root, n + 1)),
    }
  }
  let mut numerator: Poly = Vec::new();
  for (c, n, rate) in poles {
    let root = Gauss::I.mul(*rate)?.mul(sign)?;
    let mut part = vec![
      c.mul(Gauss::I.powi(n + 1)?)?
        .mul(Gauss::factorial(*n)?)?
        .mul(sign.powi(n + 1)?)?,
    ];
    for (r, m) in &roots {
      for _ in 0..(if *r == root { m - (n + 1) } else { *m }) {
        part = poly_mul(&part, &linear(*r))?;
      }
    }
    numerator = poly_add(&numerator, &part)?;
  }
  if numerator.is_empty() {
    return Some(int(0));
  }
  for (r, m) in &mut roots {
    while *m > 0
      && let Some(quotient) = divide_root(&numerator, *r)
    {
      numerator = quotient;
      *m -= 1;
    }
  }
  let (mut constant, numerator) = primitive(&numerator, true)?;
  let mut denominator = Vec::new();
  let deepest = roots.iter().map(|(_, m)| *m).max().unwrap_or(0);
  for m in 1..=deepest {
    let mut group: Poly = vec![Gauss::ONE];
    for (r, _) in roots.iter().filter(|(_, k)| *k == m) {
      group = poly_mul(&group, &linear(*r))?;
    }
    if group.len() == 1 {
      continue;
    }
    let (k, group) = primitive(&group, true)?;
    constant = constant.mul(k.powi(m)?.inverse()?)?;
    let expanded = eval(&plus(
      group
        .iter()
        .enumerate()
        .map(|(n, c)| times2(c.expr(), power(w.variable.clone(), n as i128)))
        .collect(),
    ));
    denominator.push(power(expanded, -(m as i128)));
  }
  let mut product = vec![
    over_sqrt_two_pi(constant.expr()),
    poly_expr(&numerator, &w.variable),
  ];
  product.extend(denominator);
  Some(eval(&times(product)))
}

/// A polynomial times `E^(-a t^2)`.
fn gaussian(f: &Expr, t: &str, w: &Target) -> Option<Expr> {
  if let Some(moved) = moved_gaussian(f, t, w) {
    return Some(moved);
  }
  let mut a = None;
  let mut polynomial = Vec::new();
  for factor in factors(f) {
    match crate::functions::math_ast::extract_base_exponent(&factor) {
      (Expr::Constant(ref e) | Expr::Identifier(ref e), p)
        if e == "E" && depends(&p, t) && a.is_none() =>
      {
        let c = coefficients(&p, t)?;
        let [zero, one, two] = c.as_slice() else {
          return None;
        };
        if !is_zero(one) {
          return None;
        }
        polynomial.push(exponential(zero.clone()));
        a = Some(eval(&neg(two.clone())));
      }
      _ => polynomial.push(factor),
    }
  }
  let a = a?;
  if try_eval_to_f64(&a).is_some_and(|a| a <= 0.0) {
    return None;
  }
  let polynomial = coefficients(&eval(&times(polynomial)), t)?;
  // (-I d/dw)^n of the Gaussian: P -> -I (P' - w/(2 a) P), at w = s v.
  let v = &w.variable;
  let bell = times2(
    exponential(div2(neg(power(v.clone(), 2)), times2(int(4), a.clone()))),
    power(sqrt(times2(int(2), a.clone())), -1),
  );
  let step = eval(&div2(int(-w.sign), times2(int(2), a.clone())));
  let exact = Gauss::from_expr(&step).and_then(|step| {
    let given: Poly = polynomial
      .iter()
      .map(Gauss::from_expr)
      .collect::<Option<_>>()?;
    let mut derivative: Poly = vec![Gauss::ONE];
    let mut sum: Poly = Vec::new();
    for (n, c) in given.iter().enumerate() {
      if n > 0 {
        derivative = next_hermite(&derivative, step, w.sign)?;
      }
      sum = poly_add(&sum, &poly_scale(&derivative, *c)?)?;
    }
    primitive(&sum, false)
  });
  if let Some((k, p)) = exact {
    return Some(eval(&times(vec![k.expr(), poly_expr(&p, v), bell])));
  }
  // A symbolic width: the same recursion on expressions.
  let Expr::Identifier(name) = v else {
    return None;
  };
  let mut derivative = int(1);
  let mut sum = Vec::new();
  for (n, c) in polynomial.iter().enumerate() {
    if n > 0 {
      let slope = ev("D", vec![derivative.clone(), id_expr(name)]);
      derivative = ev(
        "Expand",
        vec![times(vec![
          int(-1),
          const_expr("I"),
          plus2(
            times2(int(w.sign), slope),
            times(vec![step.clone(), v.clone(), derivative]),
          ),
        ])],
      );
    }
    sum.push(times2(c.clone(), derivative.clone()));
  }
  let sum = ev("Factor", vec![plus(sum)]);
  Some(eval(&times2(sum, bell)))
}

/// The transform of a polynomial times `E^(-a t^2 + b t + c)`: that without
/// `b t` at `w - I b`.
fn moved_gaussian(f: &Expr, t: &str, w: &Target) -> Option<Expr> {
  let (bells, rest): (Vec<Expr>, Vec<Expr>) =
    factors(f).into_iter().partition(|factor| {
      let (base, exponent) =
        crate::functions::math_ast::extract_base_exponent(factor);
      matches!(&base, Expr::Constant(e) | Expr::Identifier(e) if e == "E")
        && depends(&exponent, t)
    });
  let [bell] = bells.as_slice() else {
    return None;
  };
  let (_, exponent) = crate::functions::math_ast::extract_base_exponent(bell);
  let line = coefficients(&exponent, t)?;
  let [zero, one, two] = line.as_slice() else {
    return None;
  };
  if is_zero(one) {
    return None;
  }
  let a = eval(&neg(two.clone()));
  if try_eval_to_f64(&a).is_some_and(|a| a <= 0.0) {
    return None;
  }
  let plain = rest.iter().all(|e| !depends(e, t));
  let point = w.point();
  let over_root = |exponent: Expr| {
    let mut parts = rest.clone();
    parts.push(exponential(exponent));
    parts.push(power(sqrt(times2(int(2), a.clone())), -1));
    Some(eval(&times(parts)))
  };
  let four_a = times2(int(4), a.clone());
  let square = |e: Expr| power(e, 2);
  // `E^(-a (t - c)^2)` is one at `c`.
  let offset = together(plus2(
    div2(square(one.clone()), four_a.clone()),
    zero.clone(),
  ));
  if plain && is_zero(&offset) {
    let center = ev("Divide", vec![one.clone(), times2(int(2), a.clone())]);
    return over_root(plus2(
      times(vec![const_expr("I"), center, point.clone()]),
      neg(div2(square(point), four_a)),
    ));
  }
  let numeric = crate::functions::predicate_ast::is_numeric_q(one);
  if plain && !numeric && !mentions_i(one) {
    return over_root(plus2(
      zero.clone(),
      div2(square(plus2(one.clone(), i_times(point))), four_a),
    ));
  }
  const POINT: &str = "Fourier$w";
  let mut centered = rest.clone();
  centered.push(exponential(plus2(
    zero.clone(),
    times2(two.clone(), power(id_expr(t), 2)),
  )));
  let value =
    gaussian(&eval(&times(centered)), t, &Target::new(&id_expr(POINT)))?;
  let moved = minus2(point, i_times(one.clone()));
  Some(eval(&substitute_variable(&value, POINT, &eval(&moved))))
}

/// `-I (s P' + step v P)`, with `d/dw == s d/dv` and `step == -s/(2 a)`.
fn next_hermite(p: &Poly, step: Gauss, sign: i128) -> Option<Poly> {
  let mut out = vec![Gauss::ZERO; p.len() + 1];
  for (n, c) in p.iter().enumerate() {
    if n > 0 {
      out[n - 1] = out[n - 1].add(c.mul(Gauss::integer(sign * n as i128))?)?;
    }
    out[n + 1] = out[n + 1].add(c.mul(step)?)?;
  }
  poly_scale(&poly_add(&out, &Vec::new())?, Gauss::I.neg())
}

/// A rational function of `t` with explicit poles, by its residues.
fn rational_function(f: &Expr, t: &str, w: &Target) -> Option<Expr> {
  let whole = together(f.clone());
  let numerator = ev("Numerator", vec![whole.clone()]);
  let denominator = ev("Denominator", vec![whole]);
  let upper = coefficients(&numerator, t)?;
  let lower = coefficients(&ev("Expand", vec![denominator.clone()]), t)?;
  if lower.len() < 2 {
    return None;
  }
  let var = id_expr(t);
  if upper.len() >= lower.len() {
    let split = |head: &str| {
      ev(
        head,
        vec![numerator.clone(), denominator.clone(), var.clone()],
      )
    };
    let quotient = split("PolynomialQuotient");
    let rest = eval(&div2(split("PolynomialRemainder"), denominator.clone()));
    let smooth = exponential_pieces(&quotient, t, w)?;
    let decaying = if is_zero(&rest) {
      int(0)
    } else {
      ev("FourierTransform", vec![rest, var, w.point()])
    };
    if crate::functions::dsolve_tools::mentions_head(
      &decaying,
      "FourierTransform",
    ) {
      return None;
    }
    return Some(eval(&plus2(smooth, decaying)));
  }
  let solutions = ev(
    "Solve",
    vec![call("Equal", vec![denominator, int(0)]), var.clone()],
  );
  let Expr::List(solutions) = &solutions else {
    return None;
  };
  let mut roots: Vec<(Expr, usize)> = Vec::new();
  for solution in solutions {
    let Expr::List(rules) = solution else {
      return None;
    };
    let [Expr::Rule { replacement, .. }] = rules.as_slice() else {
      return None;
    };
    match roots
      .iter_mut()
      .find(|(r, _)| crate::evaluator::expr_equal(r, replacement))
    {
      Some(entry) => entry.1 += 1,
      None => roots.push((replacement.as_ref().clone(), 1)),
    }
  }
  if roots.iter().map(|(_, m)| m).sum::<usize>() != lower.len() - 1 {
    return None;
  }
  let lead = lower.last()?;
  // For w > 0 the contour closes around the upper half plane, for w < 0
  // around the lower one, and a pole on the axis counts half to each.
  let mut above: Vec<(Expr, Expr)> = Vec::new();
  let mut below: Vec<(Expr, Expr)> = Vec::new();
  let mut parts = Vec::new();
  for (index, (root, multiplicity)) in roots.iter().enumerate() {
    let height = try_eval_to_f64(&ev("N", vec![call1("Im", root.clone())]))?;
    let mut regular = div2(numerator.clone(), lead.clone());
    for (other, (r, m)) in roots.iter().enumerate() {
      if other != index {
        regular = times2(
          regular,
          power(plus2(var.clone(), neg(r.clone())), -(*m as i128)),
        );
      }
    }
    // Residue of the regular part times E^(I w t)/(t - root)^m, without
    // the factor E^(I w root).
    let mut derivative = regular;
    let mut residue = Vec::new();
    for k in 0..*multiplicity {
      if k > 0 {
        derivative = ev("D", vec![derivative, var.clone()]);
      }
      let value =
        ev("Simplify", vec![substitute_variable(&derivative, t, root)]);
      let left = (multiplicity - 1 - k) as i128;
      residue.push(div2(
        times2(value, power(i_times(w.point()), left)),
        times2(
          call1("Factorial", int(k as i128)),
          call1("Factorial", int(left)),
        ),
      ));
    }
    let residue = ev("Expand", vec![plus(residue)]);
    let rate = ev("Times", vec![const_expr("I"), root.clone(), int(w.sign)]);
    if height == 0.0 {
      parts.push(times(vec![
        const_expr("I"),
        sqrt(div2(const_expr("Pi"), int(2))),
        int(w.sign),
        residue,
        exponential(times2(rate, w.variable.clone())),
        call1("Sign", w.variable.clone()),
      ]));
      continue;
    }
    let up = height > 0.0;
    let weighted = ev(
      "Expand",
      vec![times(vec![
        int(if up { 2 } else { -2 }),
        const_expr("I"),
        residue,
      ])],
    );
    if up == (w.sign > 0) {
      above.push((weighted, rate));
    } else {
      below.push((weighted, rate));
    }
  }
  parts.push(one_sided_sum(above, below, &w.variable));
  Some(eval(&plus(parts)))
}

/// `Sqrt[Pi/2]` times the sum of `p E^(rate v)` over `above` for `v > 0`
/// and over `below` for `v < 0`.
fn one_sided_sum(
  above: Vec<(Expr, Expr)>,
  below: Vec<(Expr, Expr)>,
  v: &Expr,
) -> Expr {
  let half = sqrt(div2(const_expr("Pi"), int(2)));
  let theta = |up: bool| {
    call1(
      "HeavisideTheta",
      if up { v.clone() } else { neg(v.clone()) },
    )
  };
  let grow = |rate: Expr| exponential(times2(rate, v.clone()));
  if let ([(p, rate)], [(q, other)]) = (above.as_slice(), below.as_slice()) {
    // Over a common exponential, with the common factor in front.
    let (Expr::Identifier(name), Some(content)) = (v, common_content(q, p, v))
    else {
      return eval(&times2(
        half,
        plus2(
          times(vec![p.clone(), grow(rate.clone()), theta(true)]),
          times(vec![q.clone(), grow(other.clone()), theta(false)]),
        ),
      ));
    };
    // With a positive leading coefficient, the sign in front.
    let share = |e: &Expr| -> Vec<Expr> {
      let e = ev(
        "Factor",
        vec![ev("Cancel", vec![div2(e.clone(), content.clone())])],
      );
      let negative = coefficients(&e, name)
        .and_then(|c| try_eval_to_f64(c.last()?))
        .is_some_and(|c| c < 0.0);
      if negative && depends(&e, name) {
        vec![int(-1), ev("Expand", vec![neg(e)])]
      } else {
        vec![e]
      }
    };
    let distance = ev("Subtract", vec![other.clone(), rate.clone()]);
    let side = |mut parts: Vec<Expr>, e: &Expr| {
      parts.extend(share(e));
      times(parts)
    };
    let inner = eval(&plus2(
      side(vec![grow(distance), theta(false)], q),
      side(vec![theta(true)], p),
    ));
    return eval(&times(vec![content, half, inner, grow(rate.clone())]));
  }
  let side = |pieces: Vec<(Expr, Expr)>, up: bool| {
    pieces
      .into_iter()
      .map(|(p, rate)| {
        times(vec![
          ev("Factor", vec![p]),
          half.clone(),
          grow(rate),
          theta(up),
        ])
      })
      .collect::<Vec<_>>()
  };
  let mut all = side(above, true);
  all.extend(side(below, false));
  eval(&plus(all))
}

/// The common factor of two polynomials in `v` with real or imaginary
/// coefficients: their greatest common divisor, times `I` for imaginary
/// ones, with the sign of the first.
fn common_content(q: &Expr, p: &Expr, v: &Expr) -> Option<Expr> {
  let Expr::Identifier(name) = v else {
    return None;
  };
  let read = |e: &Expr| -> Option<Poly> {
    coefficients(e, name)?
      .iter()
      .map(Gauss::from_expr)
      .collect()
  };
  let (first, second) = (read(q)?, read(p)?);
  let all = || first.iter().chain(&second);
  let unit = if all().all(|c| c.im == 0) {
    Gauss::ONE
  } else if all().all(|c| c.re == 0) {
    Gauss::I
  } else {
    return None;
  };
  let mut den = 1i128;
  for c in all() {
    den = (den / gcd(den, c.den)).checked_mul(c.den)?;
  }
  let whole = all().fold(0, |g, c| {
    gcd(g, gcd(c.re * (den / c.den), c.im * (den / c.den)))
  });
  let shared = all().count() > 0
    && first.first().is_some_and(|c| c.is_zero())
    && second.first().is_some_and(|c| c.is_zero());
  let lead = first.last()?;
  let constant_only = first.len() == 1 && second.len() == 1;
  let negative = (constant_only || shared) && (lead.re < 0 || lead.im < 0);
  let mut content = Gauss::new(whole, 0, den).mul(unit)?;
  if negative {
    content = content.neg();
  }
  let mut lowest = 0;
  if shared {
    let order = |p: &Poly| p.iter().position(|c| !c.is_zero()).unwrap_or(0);
    lowest = order(&first).min(order(&second)) as i128;
  }
  Some(times2(content.expr(), power(v.clone(), lowest)))
}
