//! Integrals of a Bessel function over a half line: Weber's integrals
//! `x^m BesselJ[n, a x]`, `x^m E^(-q x^2) BesselJ[n, a x]` and the Lipschitz
//! integrals `x^m E^(-p x) BesselJ[n, a x]`, with their counterparts for
//! `BesselY` and `BesselK`. The parameters may be symbolic; what the
//! assumptions leave open becomes a condition of the result.

use crate::functions::assumed_sign::parameters;
use crate::functions::calculus_ast::is_constant_wrt;
use crate::functions::integrate_kernels::{
  Conditions, Term, add, evaluate, is_zero, linear, multiply, negated, terms_of,
};
use crate::functions::math_ast::make_rational;
use crate::functions::polynomial_ast::collect_multiplicative_factors;
use crate::helpers::*;
use crate::syntax::Expr;

/// A Bessel function `head[order, slope x]` times a sum of terms.
struct BesselProduct {
  head: String,
  order: Expr,
  slope: Expr,
  terms: Vec<Term>,
}

/// What a formula gives for one term.
pub(crate) enum BesselIntegral {
  Value(Expr),
  Divergent,
}

use BesselIntegral::{Divergent, Value};

fn half(e: Expr) -> Expr {
  evaluate(&times2(make_rational(1, 2), e))
}

fn one() -> Expr {
  Expr::Integer(1)
}

fn gamma(e: Expr) -> Expr {
  call1("Gamma", evaluate(&call1("Expand", e)))
}

fn expand(e: &Expr) -> Expr {
  evaluate(&call1("Expand", e.clone()))
}

fn is_numeric(e: &Expr) -> bool {
  let mut names = std::collections::BTreeSet::new();
  parameters(e, &mut names);
  names.is_empty()
}

impl BesselProduct {
  fn of(f: &Expr, var: &str) -> Option<Self> {
    let mut bessel = None;
    let mut rest = Vec::new();
    for factor in collect_multiplicative_factors(f) {
      match &factor {
        Expr::FunctionCall { name, args }
          if matches!(name.as_str(), "BesselJ" | "BesselY" | "BesselK")
            && args.len() == 2
            && bessel.is_none() =>
        {
          bessel = Some((name.clone(), args[0].clone(), args[1].clone()));
        }
        _ => rest.push(factor),
      }
    }
    let (head, order, argument) = bessel?;
    let (slope, offset) = linear(&argument, var)?;
    if !is_constant_wrt(&order, var) || !is_zero(&offset) {
      return None;
    }
    let mut product = Self {
      head,
      order,
      slope,
      terms: terms_of(&evaluate(&times(rest)), var)?,
    };
    product.normalize();
    Some(product)
  }

  /// `BesselJ[-n, x] == (-1)^n BesselJ[n, x] == BesselJ[n, -x]` for an
  /// integer `n`.
  fn normalize(&mut self) {
    let Expr::Integer(n) = self.order else {
      return;
    };
    let mut flips = 0;
    if n < 0 {
      self.order = Expr::Integer(-n);
      flips += i32::from(self.head != "BesselK");
    }
    if self.head == "BesselJ"
      && Conditions::new().known_sign(&self.slope) == Some(-1)
    {
      self.slope = negated(&self.slope);
      flips += 1;
    }
    if flips == 1 && n % 2 != 0 {
      for t in &mut self.terms {
        t.coefficient = negated(&t.coefficient);
      }
    }
  }
}

/// The integral of `f` over `(0, Infinity)` when it is a Bessel function
/// times powers and exponentials.
pub(crate) fn bessel_over_half_line(
  f: &Expr,
  var: &str,
  conditions: &mut Conditions,
) -> Option<BesselIntegral> {
  let product = BesselProduct::of(f, var)?;
  // `BesselJ` and `BesselY` grow along every direction but the real one.
  if product.head == "BesselK" {
    conditions.require(&product.slope)?;
  } else if conditions.known_sign(&product.slope) != Some(1) {
    return None;
  }
  let mut values = Vec::with_capacity(product.terms.len());
  let alone = product.terms.len() == 1;
  for t in &product.terms {
    let value = match &t.rates[..] {
      [] => power_kernel(&product, &t.power, conditions)?,
      [((1, 1), rate)] if product.head == "BesselJ" => {
        lipschitz(&product, &t.power, &negated(rate), conditions)?
      }
      [((2, 1), rate)] if product.head == "BesselJ" => {
        weber(&product, &t.power, &negated(rate), conditions)?
      }
      _ => return None,
    };
    match value {
      Value(v) => values.push(times_coefficient(&t.coefficient, &v)),
      // The terms may diverge and yet cancel.
      Divergent => return alone.then_some(Divergent),
    }
  }
  Some(Value(evaluate(&plus(values))))
}

/// `c v`, multiplied out for a numeric value that is a sum.
fn times_coefficient(c: &Expr, v: &Expr) -> Expr {
  let product = multiply(c, v);
  if is_numeric(&product) {
    expand(&product)
  } else {
    product
  }
}

/// Requires all of `forms` to be positive; `Some(false)` when one is known
/// not to be.
fn converges(forms: &[Expr], conditions: &mut Conditions) -> bool {
  forms.iter().all(|f| conditions.require(f).is_some())
}

/// `x^m` times the function alone.
fn power_kernel(
  b: &BesselProduct,
  m: &Expr,
  conditions: &mut Conditions,
) -> Option<BesselIntegral> {
  let n = &b.order;
  let up = add(&add(m, n), &one());
  let down = add(&add(m, &negated(n)), &one());
  // `BesselJ` and `BesselY` decay like `1/Sqrt[x]`.
  let mut needed = vec![up.clone()];
  if b.head != "BesselJ" {
    needed.push(down.clone());
  }
  if b.head != "BesselK" {
    needed.push(add(&make_rational(1, 2), &negated(m)));
  }
  if !converges(&needed, conditions) {
    return Some(Divergent);
  }
  let scale = evaluate(&times2(
    pow2(Expr::Integer(2), m.clone()),
    pow2(b.slope.clone(), negated(&add(m, &one()))),
  ));
  let value = match b.head.as_str() {
    "BesselJ" => match m {
      // The quotient of the gamma functions is a product.
      Expr::Integer(m) if *m <= 0 => {
        let factors = (0..-m)
          .map(|j| add(&half(up.clone()), &Expr::Integer(j)))
          .collect::<Vec<_>>();
        let denominator = factors
          .iter()
          .fold(one(), |product, f| multiply(&product, f));
        div2(scale, denominator)
      }
      _ => div2(
        times2(scale, gamma(half(up))),
        gamma(half(add(&add(n, &negated(m)), &one()))),
      ),
    },
    "BesselK" => times(vec![
      make_rational(1, 2),
      scale,
      gamma(half(up)),
      gamma(half(down)),
    ]),
    // Reflected, the two gamma functions are `Pi/Cos[n Pi/2]`.
    _ if is_zero(m) => negated(&div2(
      call1("Tan", times2(const_expr("Pi"), half(n.clone()))),
      b.slope.clone(),
    )),
    _ => div2(
      times(vec![
        scale,
        gamma(half(up)),
        gamma(half(down)),
        call1("Sin", times2(const_expr("Pi"), half(add(m, &negated(n))))),
      ]),
      const_expr("Pi"),
    ),
  };
  Some(Value(evaluate(&value)))
}

/// `x^m E^(-p x) BesselJ[n, a x]` for an integer `m >= -1`.
fn lipschitz(
  b: &BesselProduct,
  m: &Expr,
  p: &Expr,
  conditions: &mut Conditions,
) -> Option<BesselIntegral> {
  let (n, a) = (&b.order, &b.slope);
  let Expr::Integer(m) = *m else {
    return None;
  };
  if !(-1..=20).contains(&m) {
    return None;
  }
  let mut probe = Conditions::new();
  if probe.require(p).is_none() {
    // Growing for a real rate, undecided on the boundary.
    return (probe.known_sign(p) == Some(-1)).then_some(Divergent);
  }
  conditions.require(p)?;
  if !converges(&[add(n, &Expr::Integer(m + 1))], conditions) {
    return Some(Divergent);
  }
  let square = expand(&plus2(
    pow2(a.clone(), Expr::Integer(2)),
    pow2(p.clone(), Expr::Integer(2)),
  ));
  let root = evaluate(&call1("Sqrt", square.clone()));
  let numeric = is_numeric(a) && is_numeric(p);
  let Expr::Integer(order) = *n else {
    // `a^n/((p + Sqrt[a^2 + p^2])^n Sqrt[a^2 + p^2])`
    let base = plus2(p.clone(), root.clone());
    let decay = if matches!(a, Expr::Integer(1)) {
      pow2(base, negated(n))
    } else {
      pow2(div2(a.clone(), base), n.clone())
    };
    return match m {
      0 => Some(Value(evaluate(&div2(decay, root)))),
      -1 => Some(Value(evaluate(&div2(decay, n.clone())))),
      _ => None,
    };
  };
  if !(0..=40).contains(&order) {
    return None;
  }
  let scale = pow2(a.clone(), Expr::Integer(order));
  if m == -1 {
    let value = div2(
      pow2(minus2(root, p.clone()), Expr::Integer(order)),
      times2(Expr::Integer(order), scale),
    );
    return Some(Value(if numeric {
      expand(&value)
    } else {
      evaluate(&value)
    }));
  }
  if order == 2 && m == 0 && !numeric {
    // As Wolfram groups it.
    let inner = plus2(
      pow2(a.clone(), Expr::Integer(2)),
      times(vec![
        Expr::Integer(2),
        p.clone(),
        minus2(p.clone(), root.clone()),
      ]),
    );
    return Some(Value(evaluate(&div2(inner, times2(scale, root)))));
  }
  // The integral is `(A + B S)/(a^n S^(2 m + 1))` with `S^2 = a^2 + p^2` and
  // polynomials `A`, `B`: at first `(S - p)^n` multiplied out, then minus
  // the derivative with respect to `p` for each power of `x`.
  let q = "$IntegrateBessel`p";
  let sum = plus2(
    pow2(a.clone(), Expr::Integer(2)),
    pow2(id_expr(q), Expr::Integer(2)),
  );
  let (mut even, mut odd) = (Vec::new(), Vec::new());
  for k in 0..=order {
    // Binomial[n, k] S^k (-p)^(n - k)
    let term = times(vec![
      call("Binomial", vec![Expr::Integer(order), Expr::Integer(k)]),
      pow2(sum.clone(), Expr::Integer(k / 2)),
      pow2(
        times2(Expr::Integer(-1), id_expr(q)),
        Expr::Integer(order - k),
      ),
    ]);
    if k % 2 == 0 {
      even.push(term);
    } else {
      odd.push(term);
    }
  }
  let (mut even, mut odd) = (expand(&plus(even)), expand(&plus(odd)));
  for j in 0..m {
    let step = |poly: &Expr, power: i128| {
      expand(&minus2(
        times(vec![Expr::Integer(power), id_expr(q), poly.clone()]),
        times2(call("D", vec![poly.clone(), id_expr(q)]), sum.clone()),
      ))
    };
    even = step(&even, 2 * j + 1);
    odd = step(&odd, 2 * j);
  }
  let at = |poly: &Expr| {
    let quotient =
      evaluate(&call1("Cancel", div2(poly.clone(), scale.clone())));
    evaluate(&crate::syntax::substitute_variable(&quotient, q, p))
  };
  let value = if is_zero(&odd) {
    let over = pow2(square, make_rational(2 * m + 1, 2));
    evaluate(&div2(at(&even), over))
  } else if numeric {
    expand(&plus2(
      div2(at(&even), pow2(root, Expr::Integer(2 * m + 1))),
      div2(at(&odd), pow2(square, Expr::Integer(m))),
    ))
  } else {
    let plain =
      |poly: &Expr| evaluate(&crate::syntax::substitute_variable(poly, q, p));
    evaluate(&div2(
      plus2(plain(&odd), div2(plain(&even), root)),
      times2(scale, pow2(square, Expr::Integer(m))),
    ))
  };
  Some(Value(value))
}

/// `x^m E^(-q x^2) BesselJ[n, a x]`.
fn weber(
  b: &BesselProduct,
  m: &Expr,
  q: &Expr,
  conditions: &mut Conditions,
) -> Option<BesselIntegral> {
  let (n, a) = (&b.order, &b.slope);
  conditions.require(q)?;
  let power = add(&add(m, n), &one());
  if !converges(std::slice::from_ref(&power), conditions) {
    return Some(Divergent);
  }
  // a^2/(4 q)
  let u = evaluate(&div2(
    pow2(a.clone(), Expr::Integer(2)),
    times2(Expr::Integer(4), q.clone()),
  ));
  let decay = |e: &Expr| pow2(const_expr("E"), negated(e));
  let next = add(n, &one());
  let value = if is_zero(&add(m, &negated(&next))) {
    // The confluent function is an exponential.
    div2(
      times2(pow2(a.clone(), n.clone()), decay(&u)),
      pow2(times2(Expr::Integer(2), q.clone()), next),
    )
  } else if is_zero(m) && matches!(n, Expr::Integer(1)) {
    div2(minus2(one(), decay(&u)), a.clone())
  } else if is_zero(m) {
    let v = half(u);
    div2(
      times(vec![
        call1("Sqrt", const_expr("Pi")),
        call("BesselI", vec![half(n.clone()), v.clone()]),
        decay(&v),
      ]),
      times2(Expr::Integer(2), call1("Sqrt", q.clone())),
    )
  } else {
    let first = half(power);
    div2(
      times(vec![
        pow2(a.clone(), n.clone()),
        gamma(first.clone()),
        call(
          "Hypergeometric1F1",
          vec![first.clone(), next.clone(), negated(&u)],
        ),
      ]),
      times(vec![
        pow2(Expr::Integer(2), next.clone()),
        pow2(q.clone(), first),
        gamma(next),
      ]),
    )
  };
  Some(Value(evaluate(&value)))
}
