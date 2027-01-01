//! Linear differential equations with constant coefficients in `DSolve`,
//! solved exactly for any order: the homogeneous part from the roots of the
//! characteristic polynomial, the particular one for sums of polynomials
//! times exponentials, sines and cosines.

use crate::functions::calculus_ast::is_constant_wrt;
use crate::functions::dsolve_tools::*;
use crate::functions::math_ast::{expr_to_rational, try_eval_to_f64};
use crate::functions::polynomial_ast::{
  collect_additive_terms, collect_multiplicative_factors,
};
use crate::helpers::*;
use crate::syntax::{BinaryOperator, Expr, substitute_variable};

fn int(n: i128) -> Expr {
  Expr::Integer(n)
}

/// `c r^k`, a constant term without the power.
fn monomial(c: &Expr, r: &str, k: usize) -> Expr {
  if k == 0 {
    c.clone()
  } else {
    times2(c.clone(), pow(id_expr(r), int(k as i128)))
  }
}

/// A real function per constant, in the order the constants are numbered.
enum Mode {
  /// `x^power E^(rate x)`
  Real { rate: Expr, power: i128 },
  /// `x^power E^(rate x) Cos[frequency x]` or with `Sin`
  Wave {
    rate: Expr,
    frequency: Expr,
    power: i128,
    head: &'static str,
  },
}

/// The general solution of `Σ coefficients[k] y^(k) == forcing`.
pub fn general_solution(
  coefficients: &[Expr],
  forcing: &Expr,
  x: &str,
) -> Option<Expr> {
  if coefficients
    .iter()
    .any(crate::functions::math_ast::contains_inexact_real)
  {
    return None;
  }
  let coefficients: Vec<Expr> = coefficients.iter().map(eval).collect();
  let particular = particular_solution(&coefficients, forcing, x)?;
  let homogeneous = homogeneous_solution(&coefficients, x)?;
  Some(eval(&plus2(homogeneous, particular)))
}

fn homogeneous_solution(coefficients: &[Expr], x: &str) -> Option<Expr> {
  let order = coefficients.len() - 1;
  // y itself and its lowest derivatives missing: solved for the lowest one
  // present, then integrated.
  let missing = coefficients.iter().take_while(|c| is_zero(c)).count();
  let modes = modes(&coefficients[missing..])?;
  let mut terms = Vec::new();
  for (i, mode) in modes.iter().enumerate() {
    let mut term = mode.function(x);
    for _ in 0..missing {
      term = eval(&call("Integrate", vec![term, id_expr(x)]));
    }
    if missing > 0 {
      term = ev("Together", vec![term]);
    }
    terms.push(times2(term, constant(i as i128 + 1)));
  }
  for power in 0..missing {
    terms.push(times2(
      pow(id_expr(x), int(power as i128)),
      constant((order - missing + power + 1) as i128),
    ));
  }
  Some(plus(terms))
}

impl Mode {
  fn function(&self, x: &str) -> Expr {
    let (rate, power) = match self {
      Mode::Real { rate, power } | Mode::Wave { rate, power, .. } => {
        (rate, *power)
      }
    };
    let mut factors = vec![
      pow(id_expr(x), int(power)),
      exponential(times2(rate.clone(), id_expr(x))),
    ];
    if let Mode::Wave {
      frequency, head, ..
    } = self
    {
      factors.push(call1(head, times2(frequency.clone(), id_expr(x))));
    }
    eval(&times(factors))
  }
}

/// The roots of an irreducible polynomial of degree three or more with
/// symbolic `coefficients`, in the order in which the differential and the
/// recurrence equations number their constants. `None` for numbers and for
/// polynomials in a power of the variable of another form.
pub(crate) fn symbolic_roots(coefficients: &[Expr]) -> Option<Vec<Expr>> {
  let degree = coefficients.len() - 1;
  if degree < 3 || coefficients.iter().all(|c| try_eval_to_f64(c).is_some()) {
    return None;
  }
  let inner: Vec<usize> = (1..degree)
    .filter(|&k| !is_zero(&coefficients[k]))
    .collect();
  let order = degree as i128;
  if inner.is_empty() {
    // `r^n == c`: the turns by `2 Pi/n` of the real root, or of `(-1)^(1/n)`
    // times the root of `-c`.
    let c = eval(&neg(div2(
      coefficients[0].clone(),
      coefficients[degree].clone(),
    )));
    let negated = crate::functions::math_ast::strip_negation(&c);
    let ratio = crate::functions::math_ast::make_rational;
    let size = ev(
      "PowerExpand$Inner",
      vec![pow(negated.clone().unwrap_or(c), ratio(1, order))],
    );
    let start = match (&negated, order % 2) {
      (None, _) => 0,
      (Some(_), 1) => order,
      (Some(_), _) => 1,
    };
    return Some(
      (1..=order)
        .map(|j| {
          let turns = (start + 2 * j) % (2 * order);
          let (sign, turns) = if turns >= order {
            (-1, turns - order)
          } else {
            (1, turns)
          };
          eval(&times(vec![
            int(sign),
            pow(int(-1), ratio(turns, order)),
            size.clone(),
          ]))
        })
        .collect(),
    );
  }
  let sign =
    if crate::functions::math_ast::strip_negation(&coefficients[degree])
      .is_some()
    {
      -1
    } else {
      1
    };
  let polynomial = |r: Expr| {
    eval(&plus(
      coefficients
        .iter()
        .enumerate()
        .map(|(k, c)| {
          let c = ev("Expand", vec![times2(int(sign), c.clone())]);
          times2(c, pow(r.clone(), int(k as i128)))
        })
        .collect(),
    ))
  };
  if degree == 4 && inner == [2] {
    let r = "System`Private`r";
    let equation = call("Equal", vec![polynomial(id_expr(r)), int(0)]);
    let solved = ev("Solve", vec![equation, id_expr(r)]);
    let Expr::List(ref solutions) = solved else {
      return None;
    };
    let mut roots = Vec::new();
    for solution in solutions {
      let Expr::List(rules) = solution else {
        return None;
      };
      let [Expr::Rule { replacement, .. }] = &rules[..] else {
        return None;
      };
      roots.push((**replacement).clone());
    }
    let [a, b, c, d] = &roots[..] else {
      return None;
    };
    return Some([b, a, d, c].into_iter().cloned().collect());
  }
  if inner.iter().chain([&degree]).fold(0, |g, &k| {
    crate::functions::math_ast::gcd_i128(g, k as i128)
  }) != 1
  {
    return None;
  }
  let function = Expr::Function {
    body: Box::new(polynomial(Expr::Slot(1))),
  };
  Some(
    (1..=order)
      .map(|k| call("Root", vec![function.clone(), int(k)]))
      .collect(),
  )
}

/// The modes of a polynomial with a nonzero constant coefficient.
fn modes(coefficients: &[Expr]) -> Option<Vec<Mode>> {
  let degree = coefficients.len() - 1;
  if degree == 0 {
    return Some(Vec::new());
  }
  let lead = &coefficients[degree];
  let numeric = coefficients.iter().all(|c| expr_to_rational(c).is_some());
  let binomial = eval(&neg(div2(coefficients[0].clone(), lead.clone())));
  if (numeric
    || degree == 4
      && crate::functions::math_ast::strip_negation(&binomial).is_none())
    && degree >= 3
    && coefficients[1..degree].iter().all(is_zero)
  {
    return Some(binomial_modes(&binomial, degree as i128));
  }
  if !numeric
    && coefficients[1..degree].iter().all(is_zero)
    && let Some(roots) = symbolic_roots(coefficients)
  {
    return Some(
      roots
        .into_iter()
        .map(|rate| Mode::Real { rate, power: 0 })
        .collect(),
    );
  }
  let r = "System`Private`r";
  let polynomial = eval(&plus(
    coefficients
      .iter()
      .enumerate()
      .map(|(k, c)| monomial(c, r, k))
      .collect(),
  ));
  let mut real: Vec<(f64, Expr, i128)> = Vec::new();
  let mut waves: Vec<(f64, f64, Expr, Expr, i128, bool)> = Vec::new();
  let mut others: Vec<(Expr, i128)> = Vec::new();
  let factored = ev("Factor", vec![polynomial]);
  for factor in collect_multiplicative_factors(&factored) {
    if is_constant_wrt(&factor, r) {
      continue;
    }
    let (base, multiplicity) = match &factor {
      Expr::BinaryOp {
        op: BinaryOperator::Power,
        left,
        right,
      } => match right.as_ref() {
        Expr::Integer(m) => ((**left).clone(), *m),
        _ => return None,
      },
      _ => (factor.clone(), 1),
    };
    let c = self::coefficients(&base, r)?;
    if c.len() == 3
      && let (Some(p), Some(q)) = (
        expr_to_rational(&eval(&div2(c[1].clone(), c[2].clone()))),
        expr_to_rational(&eval(&div2(c[0].clone(), c[2].clone()))),
      )
    {
      let (p_value, q_value) =
        (p.0 as f64 / p.1 as f64, q.0 as f64 / q.1 as f64);
      let half = crate::functions::math_ast::make_rational(-p.0, 2 * p.1);
      let square = eval(&minus2(
        pow(half.clone(), int(2)),
        crate::functions::math_ast::make_rational(q.0, q.1),
      ));
      let size = try_eval_to_f64(&square)?;
      if size < 0.0 {
        waves.push((
          -p_value / 2.0,
          (-size).sqrt(),
          half,
          eval(&call1("Sqrt", neg(square))),
          multiplicity,
          crate::functions::ode_ast::damped_pair_swaps_constants(
            p_value, q_value,
          ),
        ));
        continue;
      }
    }
    if let Some(roots) = symbolic_roots(&c) {
      others.extend(roots.into_iter().map(|root| (root, multiplicity)));
      continue;
    }
    // Exact roots; those of higher degree stay `Root` objects.
    let solved =
      ev("Solve", vec![call("Equal", vec![base, int(0)]), id_expr(r)]);
    let Expr::List(solutions) = &solved else {
      return None;
    };
    for solution in solutions {
      let Expr::List(rules) = solution else {
        return None;
      };
      let [Expr::Rule { replacement, .. }] = rules.as_slice() else {
        return None;
      };
      match try_eval_to_f64(replacement) {
        Some(value) => {
          real.push((value, (**replacement).clone(), multiplicity));
        }
        None => others.push(((**replacement).clone(), multiplicity)),
      }
    }
  }
  if !others.is_empty() && numeric {
    // The roots of one irreducible factor stay in their order.
    let mut modes = Vec::new();
    real.sort_by(|a, b| a.0.total_cmp(&b.0));
    for (_, rate, multiplicity) in real {
      others.insert(0, (rate, multiplicity));
    }
    for (rate, multiplicity) in others {
      for power in 0..multiplicity {
        modes.push(Mode::Real {
          rate: rate.clone(),
          power,
        });
      }
    }
    return Some(modes);
  }
  let mut modes = Vec::new();
  waves.sort_by(|a, b| a.0.total_cmp(&b.0).then(b.1.total_cmp(&a.1)));
  for (value, _, rate, frequency, multiplicity, swapped) in waves {
    let heads = if value != 0.0 && swapped {
      ["Sin", "Cos"]
    } else {
      ["Cos", "Sin"]
    };
    for head in heads {
      for power in 0..multiplicity {
        modes.push(Mode::Wave {
          rate: rate.clone(),
          frequency: frequency.clone(),
          power,
          head,
        });
      }
    }
  }
  // The positive one of two opposite roots comes first.
  let opposite = matches!(real.as_slice(), [a, b]
    if degree == 2 && (a.0 + b.0).abs() < 1e-12);
  real.sort_by(|a, b| {
    if opposite {
      b.0.total_cmp(&a.0)
    } else {
      a.0.total_cmp(&b.0)
    }
  });
  for (rate, multiplicity) in
    real.into_iter().map(|(_, rate, m)| (rate, m)).chain(others)
  {
    for power in 0..multiplicity {
      modes.push(Mode::Real {
        rate: rate.clone(),
        power,
      });
    }
  }
  Some(modes)
}

/// The modes of `r^n == c`: the roots are gone through clockwise.
fn binomial_modes(c: &Expr, n: i128) -> Vec<Mode> {
  let positive = match try_eval_to_f64(c) {
    Some(value) => value > 0.0,
    None => crate::functions::math_ast::strip_negation(c).is_none(),
  };
  let size = ev(
    "PowerExpand$Inner",
    vec![pow(
      if positive { c.clone() } else { neg(c.clone()) },
      crate::functions::math_ast::make_rational(1, n),
    )],
  );
  // Angles in units of Pi/n.
  let start = match (positive, n % 2) {
    (true, _) if expr_to_rational(&size).is_some() => 0,
    (true, _) => -2,
    (false, 1) => n,
    (false, _) => -1,
  };
  let mut modes = Vec::new();
  for k in 0..n {
    let step = (start - 2 * k + n - 1).rem_euclid(2 * n) - (n - 1);
    let angle = times2(
      crate::functions::math_ast::make_rational(step.abs(), n),
      const_expr("Pi"),
    );
    let part = |head: &str| {
      let value = ev("FunctionExpand", vec![call1(head, angle.clone())]);
      ev("Expand", vec![times2(size.clone(), value)])
    };
    let rate = part("Cos");
    modes.push(if step == 0 || step == n {
      Mode::Real { rate, power: 0 }
    } else {
      Mode::Wave {
        rate,
        frequency: part("Sin"),
        power: 0,
        head: if step < 0 { "Cos" } else { "Sin" },
      }
    });
  }
  modes
}

// ---- the particular solution ---------------------------------------------

/// `polynomial E^(rate x)`, times `Cos` or `Sin` of `frequency x + phase`.
struct Forcing {
  polynomial: Expr,
  rate: Expr,
  wave: Option<(bool, Expr, Expr)>,
}

/// A solution of `Σ coefficients[k] y^(k) == forcing`.
pub fn particular_solution(
  coefficients: &[Expr],
  forcing: &Expr,
  x: &str,
) -> Option<Expr> {
  if is_zero(forcing) {
    return Some(int(0));
  }
  let expanded = ev("Expand", vec![forcing.clone()]);
  let mut groups: Vec<Forcing> = Vec::new();
  for term in collect_additive_terms(&expanded) {
    let part = Forcing::of(&term, x)?;
    let same = |a: &Expr, b: &Expr| crate::evaluator::expr_equal(a, b);
    let partner = groups.iter_mut().find(|g| {
      same(&g.rate, &part.rate)
        && match (&g.wave, &part.wave) {
          (None, None) => true,
          (Some(a), Some(b)) => {
            a.0 == b.0 && same(&a.1, &b.1) && same(&a.2, &b.2)
          }
          _ => false,
        }
    });
    match partner {
      Some(group) => {
        group.polynomial =
          eval(&plus2(group.polynomial.clone(), part.polynomial));
      }
      None => groups.push(part),
    }
  }
  let parts = groups
    .iter()
    .map(|g| g.response(coefficients, x))
    .collect::<Option<Vec<Expr>>>()?;
  Some(eval(&plus(parts)))
}

impl Forcing {
  fn of(term: &Expr, x: &str) -> Option<Self> {
    let mut polynomial = Vec::new();
    let mut rates = Vec::new();
    let mut wave = None;
    let linear = |e: &Expr| -> Option<(Expr, Expr)> {
      match coefficients(e, x)?.as_slice() {
        [b, a] => Some((a.clone(), b.clone())),
        _ => None,
      }
    };
    for factor in collect_multiplicative_factors(term) {
      if crate::functions::polynomial_ast::is_polynomial(&factor, x) {
        polynomial.push(factor);
        continue;
      }
      match &factor {
        Expr::BinaryOp {
          op: BinaryOperator::Power,
          left,
          right,
        } if is_constant_wrt(left, x) => {
          let (a, b) = linear(right)?;
          rates.push(
            if matches!(left.as_ref(), Expr::Constant(c) if c == "E") {
              a
            } else {
              times2(a, call1("Log", (**left).clone()))
            },
          );
          polynomial.push(pow((**left).clone(), b));
        }
        Expr::FunctionCall { name, args }
          if args.len() == 1
            && wave.is_none()
            && matches!(name.as_str(), "Sin" | "Cos") =>
        {
          let (a, b) = linear(&args[0])?;
          wave = Some((name == "Cos", a, b));
        }
        _ => return None,
      }
    }
    Some(Self {
      polynomial: eval(&times(polynomial)),
      rate: eval(&plus(rates)),
      wave,
    })
  }

  fn response(&self, coefficients: &[Expr], x: &str) -> Option<Expr> {
    let envelope = exponential(times2(self.rate.clone(), id_expr(x)));
    let Some((cosine, frequency, phase)) = &self.wave else {
      let z = amplitude(coefficients, &self.rate, &self.polynomial, x)?;
      return Some(eval(&times2(envelope, z)));
    };
    // Through E^(±I (ω x + φ)).
    let turn = times2(id_expr("I"), frequency.clone());
    let up = amplitude(
      coefficients,
      &eval(&plus2(self.rate.clone(), turn.clone())),
      &self.polynomial,
      x,
    )?;
    let down = amplitude(
      coefficients,
      &eval(&minus2(self.rate.clone(), turn)),
      &self.polynomial,
      x,
    )?;
    let even = simplify(div2(plus2(up.clone(), down.clone()), int(2)));
    let odd = simplify(times(vec![id_expr("I"), minus2(up, down), {
      crate::functions::math_ast::make_rational(1, 2)
    }]));
    let angle =
      eval(&plus2(times2(frequency.clone(), id_expr(x)), phase.clone()));
    let (sin, cos) = (call1("Sin", angle.clone()), call1("Cos", angle));
    let wave = if *cosine {
      plus2(times2(even, cos), times2(odd, sin))
    } else {
      minus2(times2(even, sin), times2(odd, cos))
    };
    Some(ev("Expand", vec![times2(envelope, wave)]))
  }
}

/// The polynomial `z` with `P(D) (E^(λ x) z) == E^(λ x) q`, that is
/// `P(D + λ) z == q`.
fn amplitude(
  coefficients: &[Expr],
  rate: &Expr,
  q: &Expr,
  x: &str,
) -> Option<Expr> {
  let symbol = "System`Private`r";
  let mut derivative = plus(
    coefficients
      .iter()
      .enumerate()
      .map(|(k, c)| monomial(c, symbol, k))
      .collect(),
  );
  // P^(j)(λ)/j!
  let mut shifted = Vec::new();
  let mut factorial = 1i128;
  for j in 0..coefficients.len() {
    if j > 0 {
      derivative = ev("D", vec![derivative, id_expr(symbol)]);
      factorial *= j as i128;
    }
    shifted.push(simplify(div2(
      substitute_variable(&derivative, symbol, rate),
      int(factorial),
    )));
  }
  let multiplicity = shifted.iter().position(|c| !is_zero(c))?;
  let lead = shifted[multiplicity].clone();
  let degree =
    self::coefficients(q, x).map_or(0, |c| c.len().saturating_sub(1));
  let mut w = eval(&div2(q.clone(), lead.clone()));
  let first = w.clone();
  for _ in 0..degree {
    let mut rest = Vec::new();
    let mut higher = w.clone();
    for c in &shifted[multiplicity + 1..] {
      higher = ev("D", vec![higher, id_expr(x)]);
      rest.push(times2(c.clone(), higher.clone()));
    }
    w = ev(
      "Expand",
      vec![minus2(first.clone(), div2(plus(rest), lead.clone()))],
    );
  }
  for _ in 0..multiplicity {
    w = ev("Integrate", vec![w, id_expr(x)]);
  }
  Some(w)
}
