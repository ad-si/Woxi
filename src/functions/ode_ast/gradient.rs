//! Reverse-mode differentiation of compiled `NDSolve` residuals.
//!
//! The Jacobian of a residual over many unknowns is needed at every step of
//! a Newton iteration. Differentiating the residual symbolically costs one
//! run of the evaluator per unknown up front and one evaluation per unknown
//! ever after; [`accumulate`] reads all of the partial derivatives off the
//! compiled expression in a single pass instead.

use super::*;

/// The derivative of a compiled one-argument function, where it is known.
fn derivative_of(f: fn(f64) -> f64) -> Option<fn(f64) -> f64> {
  let known: [(fn(f64) -> f64, fn(f64) -> f64); 5] = [
    (f64::exp, f64::exp),
    (f64::ln, |v| 1.0 / v),
    (f64::sqrt, |v| 0.5 / v.sqrt()),
    (f64::sin, f64::cos),
    (f64::cos, |v| -v.sin()),
  ];
  // The same standard function can have several addresses (it is inlined
  // into each codegen unit), so it is also recognized by its values.
  let same = |g: fn(f64) -> f64| {
    std::ptr::fn_addr_eq(f, g)
      || [0.7, 1.9].iter().all(|&v| f(v).to_bits() == g(v).to_bits())
  };
  known.into_iter().find(|(g, _)| same(*g)).map(|(_, d)| d)
}

/// Whether [`accumulate`] can differentiate `e`: plain arithmetic and
/// functions with a known derivative, with shared subexpressions hoisted at
/// most once, at the top.
pub(super) fn is_differentiable(e: &NExpr) -> bool {
  match e {
    NExpr::Let { table, body, .. } => {
      table.iter().all(is_arithmetic) && is_arithmetic(body)
    }
    _ => is_arithmetic(e),
  }
}

fn is_arithmetic(e: &NExpr) -> bool {
  match e {
    NExpr::Const(_) | NExpr::Var(_) => true,
    NExpr::Add(items) | NExpr::Mul(items) => items.iter().all(is_arithmetic),
    NExpr::Pow(a, b) => is_arithmetic(a) && is_arithmetic(b),
    NExpr::Neg(a) => is_arithmetic(a),
    NExpr::Fn1(f, a) => derivative_of(*f).is_some() && is_arithmetic(a),
    _ => false,
  }
}

/// The partial derivatives of `e` at `vars` in each of the variables. `e`
/// has to be [differentiable](is_differentiable).
pub(super) fn gradient(e: &NExpr, vars: &[f64]) -> Vec<f64> {
  let NExpr::Let { base, table, body } = e else {
    let mut grad = vec![0.0; vars.len()];
    accumulate(e, vars, 1.0, &mut grad);
    return grad;
  };
  // The shared values are further variables: their own adjoints are passed
  // on to what they were computed from, last one first.
  let mut local = vars[..(*base).min(vars.len())].to_vec();
  local.resize(*base, 0.0);
  for entry in table {
    let v = entry.eval(&local);
    local.push(v);
  }
  let mut grad = vec![0.0; local.len()];
  accumulate(body, &local, 1.0, &mut grad);
  for (k, entry) in table.iter().enumerate().rev() {
    let adjoint = grad[base + k];
    if adjoint != 0.0 {
      accumulate(entry, &local, adjoint, &mut grad);
    }
  }
  grad.truncate(*base);
  grad.resize(vars.len(), 0.0);
  grad
}

/// Add `adjoint` times the partial derivatives of `e` to `grad`.
fn accumulate(e: &NExpr, vars: &[f64], adjoint: f64, grad: &mut [f64]) {
  match e {
    NExpr::Var(i) => grad[*i] += adjoint,
    NExpr::Add(items) => {
      for item in items {
        accumulate(item, vars, adjoint, grad);
      }
    }
    NExpr::Mul(items) => {
      for (i, item) in items.iter().enumerate() {
        if matches!(item, NExpr::Const(_)) {
          continue;
        }
        let others: f64 = items
          .iter()
          .enumerate()
          .filter(|(j, _)| *j != i)
          .map(|(_, other)| other.eval(vars))
          .product();
        accumulate(item, vars, adjoint * others, grad);
      }
    }
    NExpr::Neg(a) => accumulate(a, vars, -adjoint, grad),
    NExpr::Pow(a, b) => {
      let (base, exp) = (a.eval(vars), b.eval(vars));
      if !matches!(**a, NExpr::Const(_)) && exp != 0.0 {
        let lowered = NExpr::Pow(
          Box::new(NExpr::Const(base)),
          Box::new(NExpr::Const(exp - 1.0)),
        )
        .eval(vars);
        accumulate(a, vars, adjoint * exp * lowered, grad);
      }
      if !matches!(**b, NExpr::Const(_)) {
        accumulate(b, vars, adjoint * base.ln() * base.powf(exp), grad);
      }
    }
    NExpr::Fn1(f, a) => {
      let slope = derivative_of(*f).map_or(f64::NAN, |d| d(a.eval(vars)));
      accumulate(a, vars, adjoint * slope, grad);
    }
    // A constant; the other nodes are not differentiable.
    _ => {}
  }
}

#[cfg(test)]
mod tests {
  use super::*;

  fn var(i: usize) -> NExpr {
    NExpr::Var(i)
  }

  #[test]
  fn gradient_matches_differences() {
    // 3 x y^2 + Exp[x y] - Sqrt[y] Sin[x] + 2^x + x^y + Log[y]/(1 + x)
    let product = || NExpr::Mul(vec![var(0), var(1)]);
    let build = || {
      NExpr::Add(vec![
        NExpr::Mul(vec![
          NExpr::Const(3.0),
          var(0),
          NExpr::Pow(Box::new(var(1)), Box::new(NExpr::Const(2.0))),
        ]),
        NExpr::Fn1(f64::exp, Box::new(product())),
        NExpr::Neg(Box::new(NExpr::Mul(vec![
          NExpr::Fn1(f64::sqrt, Box::new(var(1))),
          NExpr::Fn1(f64::sin, Box::new(var(0))),
        ]))),
        NExpr::Pow(Box::new(NExpr::Const(2.0)), Box::new(var(0))),
        NExpr::Pow(Box::new(var(0)), Box::new(var(1))),
        NExpr::Mul(vec![
          NExpr::Fn1(f64::ln, Box::new(var(1))),
          NExpr::Pow(
            Box::new(NExpr::Add(vec![NExpr::Const(1.0), var(0)])),
            Box::new(NExpr::Const(-1.0)),
          ),
        ]),
        NExpr::Fn1(f64::cos, Box::new(product())),
      ])
    };
    let shared = cse::share(build(), 3);
    assert!(matches!(shared, NExpr::Let { .. }));
    let at = [0.7, 1.3, 5.0];
    for e in [build(), shared] {
      assert!(is_differentiable(&e));
      let grad = gradient(&e, &at);
      assert_eq!(grad.len(), 3);
      for (j, g) in grad.iter().enumerate() {
        let (mut hi, mut lo) = (at, at);
        hi[j] += 1e-6;
        lo[j] -= 1e-6;
        let slope = (e.eval(&hi) - e.eval(&lo)) / 2e-6;
        assert!((g - slope).abs() < 1e-7, "d/dv{j}: {g} != {slope}");
      }
    }
  }

  #[test]
  fn a_function_without_a_known_derivative_is_refused() {
    let e = NExpr::Fn1(|v| v.floor(), Box::new(var(0)));
    assert!(!is_differentiable(&e));
  }
}
