//! Second-order linear equations that `DSolve` solves by Bessel, Airy,
//! parabolic cylinder, Legendre and Hermite functions.

use crate::functions::calculus_ast::{differentiate_expr, is_constant_wrt};
use crate::functions::dsolve_tools::*;
use crate::functions::math_ast::{make_rational, try_eval_to_f64};
use crate::functions::polynomial_ast::{
  collect_additive_terms, collect_multiplicative_factors,
};
use crate::helpers::*;
use crate::syntax::{BinaryOperator, Expr, expr_children, substitute_variable};

/// Two independent solutions of `y'' + p y' + q y == 0`.
pub fn second_order_basis(p: &Expr, q: &Expr, x: &str) -> Option<(Expr, Expr)> {
  let p = together(p.clone());
  let q = together(q.clone());
  if is_zero(&q) {
    return None;
  }
  let polynomial = |e: &Expr| coefficients(e, x);
  if is_zero(&p) {
    if let Some(c) = polynomial(&q) {
      match &c[..] {
        [c0, c1] => return Some(airy_basis(c0, c1, x)),
        [c0, c1, c2] => return Some(parabolic_cylinder_basis(c0, c1, c2, x)),
        _ => {}
      }
    }
  } else if let Some(basis) = polynomial_weight_basis(&p, &q, x) {
    return Some(basis);
  }
  bessel_basis(&p, &q, x)
}

/// `y'' == -(c0 + c1 x) y`
fn airy_basis(c0: &Expr, c1: &Expr, x: &str) -> (Expr, Expr) {
  let slope = eval(&neg(c1.clone()));
  let shift = eval(&neg(c0.clone()));
  let argument = if is_zero(&shift) {
    times2(pow2(slope, make_rational(1, 3)), id_expr(x))
  } else {
    div2(
      plus2(shift, times2(slope.clone(), id_expr(x))),
      pow2(slope, make_rational(2, 3)),
    )
  };
  let argument = eval(&argument);
  (
    eval(&call1("AiryAi", argument.clone())),
    eval(&call1("AiryBi", argument)),
  )
}

/// `y'' + (c0 + c1 x + c2 x^2) y == 0`. With `w = (-4 c2)^(1/4) (x + c1/(2
/// c2))` it is Weber's equation `y'' == (w^2/4 + a) y`.
fn parabolic_cylinder_basis(
  c0: &Expr,
  c1: &Expr,
  c2: &Expr,
  x: &str,
) -> (Expr, Expr) {
  let square = eval(&neg(c2.clone()));
  let scale = ev(
    "PowerExpand$Inner",
    vec![pow2(
      times2(Expr::Integer(4), square.clone()),
      make_rational(1, 4),
    )],
  );
  // A fourth root of a negative number, as `1 + I` where it is one.
  let scale = match try_eval_to_f64(&square) {
    Some(v) if v < 0.0 => {
      let size = ev(
        "Power",
        vec![times2(Expr::Integer(4), c2.clone()), make_rational(1, 4)],
      );
      let half = eval(&div2(size.clone(), call1("Sqrt", Expr::Integer(2))));
      if matches!(half, Expr::Integer(_)) {
        eval(&times2(
          half,
          plus2(Expr::Integer(1), Expr::Identifier("I".to_string())),
        ))
      } else {
        eval(&times2(size, pow2(neg1_int(), make_rational(1, 4))))
      }
    }
    _ => scale,
  };
  let center = eval(&div2(c1.clone(), times2(Expr::Integer(2), c2.clone())));
  let w = |scale: Expr| {
    let shifted = if is_zero(&center) {
      id_expr(x)
    } else {
      plus2(id_expr(x), center.clone())
    };
    eval(&times2(scale, shifted))
  };
  // a = (c1^2/(4 c2) - c0)/scale^2
  let a = simplify(div2(
    minus2(
      div2(
        pow2(c1.clone(), Expr::Integer(2)),
        times2(Expr::Integer(4), c2.clone()),
      ),
      c0.clone(),
    ),
    pow2(scale.clone(), Expr::Integer(2)),
  ));
  let order = |sign: i128| {
    together(plus2(
      make_rational(-1, 2),
      times2(Expr::Integer(sign), a.clone()),
    ))
  };
  let first = w(scale.clone());
  let turned = ev(
    "Expand",
    vec![times2(Expr::Identifier("I".to_string()), scale)],
  );
  // D_0 is elementary, and then so is the other solution.
  if is_zero(&order(-1)) {
    let gauss = exponential(eval(&div2(
      pow2(first.clone(), Expr::Integer(2)),
      Expr::Integer(-4),
    )));
    let erfi =
      call1("Erfi", eval(&div2(first, call1("Sqrt", Expr::Integer(2)))));
    return (
      eval(&gauss),
      eval(&times(vec![
        make_rational(1, 2),
        call1("Sqrt", const_expr("Pi")),
        gauss,
        erfi,
      ])),
    );
  }
  (
    eval(&call("ParabolicCylinderD", vec![order(-1), first])),
    eval(&call("ParabolicCylinderD", vec![order(1), w(turned)])),
  )
}

/// Legendre's equation `(1 - x^2) y'' - 2 x y' + n (n + 1) y == 0` and
/// Hermite's `y'' - 2 x y' + 2 n y == 0`.
fn polynomial_weight_basis(
  p: &Expr,
  q: &Expr,
  x: &str,
) -> Option<(Expr, Expr)> {
  let x_expr = id_expr(x);
  let square = pow2(x_expr.clone(), Expr::Integer(2));
  let weight = minus2(Expr::Integer(1), square.clone());
  let twice = times2(Expr::Integer(-2), x_expr.clone());
  if is_zero(&simplify(minus2(p.clone(), twice.clone())))
    && is_constant_wrt(q, x)
  {
    let n = eval(&div2(q.clone(), Expr::Integer(2)));
    // For even `n` both of these are the same polynomial.
    if matches!(n, Expr::Integer(k) if k >= 0 && k % 2 == 0) {
      let order = div2(minus2(Expr::Integer(1), n.clone()), Expr::Integer(2));
      return Some((
        ev("HermiteH", vec![n, x_expr.clone()]),
        eval(&times2(
          x_expr,
          call(
            "Hypergeometric1F1",
            vec![order, make_rational(3, 2), square],
          ),
        )),
      ));
    }
    return Some((
      ev("HermiteH", vec![n.clone(), x_expr]),
      ev(
        "Hypergeometric1F1",
        vec![
          eval(&div2(n, Expr::Integer(-2))),
          make_rational(1, 2),
          square,
        ],
      ),
    ));
  }
  if is_zero(&simplify(minus2(times2(p.clone(), weight.clone()), twice))) {
    let product = simplify(times2(q.clone(), weight));
    let n = degree_of(&product, x)?;
    return Some((
      ev("LegendreP", vec![n.clone(), x_expr.clone()]),
      ev("LegendreQ", vec![n, x_expr]),
    ));
  }
  None
}

/// `n` with `n (n + 1) == product`, where that is free of radicals.
fn degree_of(product: &Expr, x: &str) -> Option<Expr> {
  if !is_constant_wrt(product, x) {
    return None;
  }
  let root = square_root(&plus2(
    Expr::Integer(1),
    times2(Expr::Integer(4), product.clone()),
  ))?;
  Some(ev(
    "Expand",
    vec![div2(minus2(root, Expr::Integer(1)), Expr::Integer(2))],
  ))
}

/// The square root of a perfect square.
fn square_root(e: &Expr) -> Option<Expr> {
  let root = ev(
    "PowerExpand$Inner",
    vec![call1("Sqrt", ev("Factor", vec![e.clone()]))],
  );
  fn radical(e: &Expr) -> bool {
    match e {
      Expr::FunctionCall { name, args } if name == "Power" => {
        !matches!(args[1], Expr::Integer(_)) || radical(&args[0])
      }
      Expr::FunctionCall { name, .. } if name == "Sqrt" => true,
      Expr::BinaryOp {
        op: BinaryOperator::Power,
        left,
        right,
      } => !matches!(right.as_ref(), Expr::Integer(_)) || radical(left),
      Expr::Identifier(i) | Expr::Constant(i) if i == "I" => true,
      _ => expr_children(e).into_iter().any(radical),
    }
  }
  (!radical(&root) && !mentions_head(&root, "Complex")).then_some(root)
}

/// `x^2 y'' + a x y' + (b x^k + c) y == 0` has the solutions
/// `x^((1 - a)/2) Z_n(2 Sqrt[b]/k x^(k/2))` with Bessel functions `Z` of the
/// order `n = Sqrt[(1 - a)^2 - 4 c]/k`.
fn bessel_basis(p: &Expr, q: &Expr, x: &str) -> Option<(Expr, Expr)> {
  let x_expr = id_expr(x);
  let a = simplify(times2(x_expr.clone(), p.clone()));
  if !is_constant_wrt(&a, x) {
    return None;
  }
  let scaled = ev(
    "Expand",
    vec![together(times2(
      pow2(x_expr.clone(), Expr::Integer(2)),
      q.clone(),
    ))],
  );
  let (free, rest): (Vec<_>, Vec<_>) = collect_additive_terms(&scaled)
    .into_iter()
    .partition(|t| is_constant_wrt(t, x));
  let c = eval(&plus(free));
  let b_term = ev("Factor", vec![plus(rest)]);
  if is_zero(&b_term) {
    return None;
  }
  let k = simplify(div2(
    times2(x_expr.clone(), differentiate_expr(&b_term, x).ok()?),
    b_term.clone(),
  ));
  if !is_constant_wrt(&k, x) || try_eval_to_f64(&k).is_none_or(|v| v <= 0.0) {
    return None;
  }
  let b = simplify(div2(b_term, pow2(x_expr.clone(), k.clone())));
  if !is_constant_wrt(&b, x) {
    return None;
  }
  let one_minus_a = eval(&minus2(Expr::Integer(1), a.clone()));
  let square = plus2(
    pow2(one_minus_a.clone(), Expr::Integer(2)),
    times2(Expr::Integer(-4), c.clone()),
  );
  let order = eval(&div2(
    square_root(&square).unwrap_or_else(|| {
      ev("PowerExpand$Inner", vec![call1("Sqrt", simplify(square))])
    }),
    k.clone(),
  ));
  let prefactor =
    eval(&pow2(x_expr.clone(), div2(one_minus_a, Expr::Integer(2))));
  let negative = match try_eval_to_f64(&b) {
    Some(v) => v < 0.0,
    None => collect_multiplicative_factors(&b)
      .iter()
      .any(|f| try_eval_to_f64(f).is_some_and(|v| v < 0.0)),
  };
  let size = if negative { eval(&neg(b)) } else { b };
  let root = ev(
    "PowerExpand$Inner",
    vec![div2(
      times2(Expr::Integer(2), call1("Sqrt", size)),
      k.clone(),
    )],
  );
  let variable = eval(&pow2(x_expr.clone(), div2(k.clone(), Expr::Integer(2))));
  let mut z = eval(&times2(root.clone(), variable.clone()));
  if negative {
    z = eval(&times(vec![
      neg1_int(),
      Expr::Identifier("I".to_string()),
      z,
    ]));
  }
  let with_prefactor = |e: Expr| eval(&times2(prefactor.clone(), e));
  let is_two = matches!(k, Expr::Integer(2));
  if is_two
    && matches!(a, Expr::Integer(2))
    && !is_zero(&c)
    && !negative
    && let Some(n) = degree_of(&eval(&neg(c.clone())), x)
  {
    return Some((
      call("SphericalBesselJ", vec![n.clone(), z.clone()]),
      call("SphericalBesselY", vec![n, z]),
    ));
  }
  let half = make_rational(1, 2);
  if is_two && crate::evaluator::pattern_matching::expr_equal(&order, &half) {
    // Elementary: E^(-I z) and E^(I z) over a power of x.
    let power = eval(&times2(
      prefactor.clone(),
      pow2(x_expr, make_rational(-1, 2)),
    ));
    let i_z = eval(&times2(Expr::Identifier("I".to_string()), z));
    let second = times(vec![
      make_rational(-1, 2),
      Expr::Identifier("I".to_string()),
      pow2(root, neg1_int()),
      exponential(i_z.clone()),
      power.clone(),
    ]);
    return Some((eval(&times2(exponential(neg(i_z)), power)), eval(&second)));
  }
  // `y'' + b x^j y == 0`, normalized at the origin.
  if is_zero(&a)
    && is_zero(&c)
    && !negative
    && !matches!(order, Expr::Integer(_))
  {
    let scale = eval(&pow2(div2(root, Expr::Integer(2)), order.clone()));
    let solution = |sign: i128| {
      let n = eval(&times2(Expr::Integer(sign), order.clone()));
      with_prefactor(times(vec![
        scale.clone(),
        call("BesselJ", vec![n.clone(), z.clone()]),
        call1("Gamma", plus2(Expr::Integer(1), n)),
      ]))
    };
    return Some((solution(-1), solution(1)));
  }
  // J of an integer order has the parity of that order.
  let first = match &order {
    Expr::Integer(n) if negative => {
      let opposite = eval(&neg(z.clone()));
      times2(
        Expr::Integer(if n % 2 == 0 { 1 } else { -1 }),
        call("BesselJ", vec![order.clone(), opposite]),
      )
    }
    _ => call("BesselJ", vec![order.clone(), z.clone()]),
  };
  Some((
    with_prefactor(first),
    with_prefactor(call("BesselY", vec![order, z])),
  ))
}

/// The multiple of `regular` that satisfies the `conditions` `(order, point,
/// value)`, when the `other` solution is singular at their common point.
/// `None` if it is not singular, or if the conditions contradict that.
pub fn regular_solution(
  regular: &Expr,
  other: &Expr,
  conditions: &[(usize, Expr, Expr)],
  x: &str,
) -> Option<Expr> {
  let (_, point, _) = conditions.first()?;
  let finite = |e: &Expr| {
    !["DirectedInfinity"].iter().any(|h| mentions_head(e, h))
      && !["Infinity", "-Infinity", "ComplexInfinity", "Indeterminate"]
        .iter()
        .any(|s| crate::syntax::mentions_symbol(e, s))
  };
  let at = |e: &Expr, point: &Expr| {
    crate::quietly(|| eval(&substitute_variable(e, x, point)))
  };
  if finite(&at(other, point)) {
    return None;
  }
  let mut factor: Option<Expr> = None;
  for (order, point, value) in conditions {
    let mut derivative = regular.clone();
    for _ in 0..*order {
      derivative = eval(&differentiate_expr(&derivative, x).ok()?);
    }
    let scale = at(&derivative, point);
    if !finite(&scale) {
      return None;
    }
    if is_zero(&scale) {
      if !is_zero(&simplify(value.clone())) {
        return None;
      }
      continue;
    }
    let wanted = eval(&div2(value.clone(), scale));
    match &factor {
      Some(f) if !is_zero(&simplify(minus2(f.clone(), wanted.clone()))) => {
        return None;
      }
      Some(_) => {}
      None => factor = Some(wanted),
    }
  }
  Some(eval(&times2(
    factor.unwrap_or_else(|| constant(1)),
    regular.clone(),
  )))
}
