//! FunctionRange[f, x, y] for a recognized family of real functions,
//! returning wolframscript's condition forms verbatim:
//! polynomials (linear -> True, quadratics -> vertex bound, pure even
//! powers -> y >= 0, odd -> True), Sin/Cos -> -1 <= y <= 1, Tan/Log ->
//! True, E^x -> y > 0, Sqrt/Abs -> y >= 0, Cosh -> 1 <= y,
//! Tanh -> -1 < y < 1, and 1/(1 + x^2) -> Inequality[0, Less, y,
//! LessEqual, 1].

use super::*;
use crate::functions::math_ast::rat_reduce;

pub fn function_range_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let unevaluated = |args: &[Expr]| unevaluated("FunctionRange", args);
  if args.len() != 3 {
    return Ok(unevaluated(args));
  }
  let x_var = match &args[1] {
    Expr::Identifier(v) => v.clone(),
    _ => return Ok(unevaluated(args)),
  };
  let y = match &args[2] {
    y @ Expr::Identifier(_) => y.clone(),
    _ => return Ok(unevaluated(args)),
  };
  let f = &args[0];

  let cmp =
    |operands: Vec<Expr>, operators: Vec<ComparisonOp>| Expr::Comparison {
      operands,
      operators,
    };
  let true_expr = || bool_expr(true);
  let y_ge =
    |v: Expr| cmp(vec![y.clone(), v], vec![ComparisonOp::GreaterEqual]);
  let y_le = |v: Expr| cmp(vec![y.clone(), v], vec![ComparisonOp::LessEqual]);

  let eval = |e: Expr| crate::evaluator::evaluate_expr_to_expr(&e);
  let half_pi = |sign: i128| {
    eval(div2(
      times2(Expr::Integer(sign), id_expr("Pi")),
      Expr::Integer(2),
    ))
  };
  // low < y <= high
  let half_open = |low: Expr, high: Expr| {
    call(
      "Inequality",
      vec![low, id_expr("Less"), y.clone(), id_expr("LessEqual"), high],
    )
  };

  // A constant is its only value.
  if !crate::functions::polynomial_ast::contains_var(f, &x_var)
    && !crate::functions::polynomial_ast::expr_mentions_symbol(
      f,
      &crate::syntax::expr_to_string(&y),
    )
  {
    return eval(if crate::functions::predicate_ast::is_numeric_q(f) {
      cmp(vec![y.clone(), f.clone()], vec![ComparisonOp::Equal])
    } else {
      cmp(
        vec![minus2(y.clone(), f.clone()), Expr::Integer(0)],
        vec![ComparisonOp::Equal],
      )
    });
  }

  // Unary special functions of the bare variable
  if let Expr::FunctionCall { name, args: fargs } = f
    && fargs.len() == 1
    && matches!(&fargs[0], Expr::Identifier(v) if *v == x_var)
  {
    return Ok(match name.as_str() {
      // -1 <= y <= 1
      "Sin" | "Cos" => cmp(
        vec![Expr::Integer(-1), y.clone(), Expr::Integer(1)],
        vec![ComparisonOp::LessEqual, ComparisonOp::LessEqual],
      ),
      "Tan" | "Cot" | "Log" | "Sinh" | "ArcSinh" | "ArcTanh" => true_expr(),
      // y <= -1 || y >= 1
      "Sec" | "Csc" => {
        call("Or", vec![y_le(Expr::Integer(-1)), y_ge(Expr::Integer(1))])
      }
      "Coth" | "Csch" | "Gamma" => {
        let gap = Expr::Integer(i128::from(name == "Coth"));
        call(
          "Or",
          vec![
            cmp(
              vec![y.clone(), eval(neg(gap.clone()))?],
              vec![ComparisonOp::Less],
            ),
            cmp(vec![y.clone(), gap], vec![ComparisonOp::Greater]),
          ],
        )
      }
      "Sech" => half_open(Expr::Integer(0), Expr::Integer(1)),
      "ArcTan" => cmp(
        vec![half_pi(-1)?, y.clone(), half_pi(1)?],
        vec![ComparisonOp::Less, ComparisonOp::Less],
      ),
      "ArcSin" => cmp(
        vec![half_pi(-1)?, y.clone(), half_pi(1)?],
        vec![ComparisonOp::LessEqual, ComparisonOp::LessEqual],
      ),
      "ArcCos" => cmp(
        vec![Expr::Integer(0), y.clone(), id_expr("Pi")],
        vec![ComparisonOp::LessEqual, ComparisonOp::LessEqual],
      ),
      "ArcCosh" => y_ge(Expr::Integer(0)),
      "ArcCot" => call(
        "Or",
        vec![
          cmp(
            vec![half_pi(-1)?, y.clone(), Expr::Integer(0)],
            vec![ComparisonOp::Less, ComparisonOp::Less],
          ),
          half_open(Expr::Integer(0), half_pi(1)?),
        ],
      ),
      "ArcSec" => call(
        "Or",
        vec![
          call(
            "Inequality",
            vec![
              Expr::Integer(0),
              id_expr("LessEqual"),
              y.clone(),
              id_expr("Less"),
              half_pi(1)?,
            ],
          ),
          half_open(half_pi(1)?, id_expr("Pi")),
        ],
      ),
      "Sign" => call(
        "Or",
        [-1, 0, 1]
          .into_iter()
          .map(|v| {
            cmp(vec![y.clone(), Expr::Integer(v)], vec![ComparisonOp::Equal])
          })
          .collect(),
      ),
      "Floor" | "Ceiling" | "Round" | "IntegerPart" => {
        call("Element", vec![y, id_expr("Integers")])
      }
      "Erf" => cmp(
        vec![Expr::Integer(-1), y.clone(), Expr::Integer(1)],
        vec![ComparisonOp::Less, ComparisonOp::Less],
      ),
      "LogisticSigmoid" => cmp(
        vec![Expr::Integer(0), y.clone(), Expr::Integer(1)],
        vec![ComparisonOp::Less, ComparisonOp::Less],
      ),
      "Sqrt" | "Abs" => y_ge(Expr::Integer(0)),
      "Exp" => cmp(
        vec![y.clone(), Expr::Integer(0)],
        vec![ComparisonOp::Greater],
      ),
      // 1 <= y (wolframscript puts the constant first here)
      "Cosh" => cmp(
        vec![Expr::Integer(1), y.clone()],
        vec![ComparisonOp::LessEqual],
      ),
      // -1 < y < 1
      "Tanh" => cmp(
        vec![Expr::Integer(-1), y.clone(), Expr::Integer(1)],
        vec![ComparisonOp::Less, ComparisonOp::Less],
      ),
      _ => unevaluated(args),
    });
  }

  // E^x (Power form)
  let is_x = |e: &Expr| matches!(e, Expr::Identifier(v) if *v == x_var);
  if let Some((base, exp)) = as_power(f) {
    if is_x(&exp)
      && crate::functions::math_ast::try_eval_to_f64(&base)
        .is_some_and(|b| b > 0.0 && b != 1.0)
    {
      return Ok(cmp(
        vec![y.clone(), Expr::Integer(0)],
        vec![ComparisonOp::Greater],
      ));
    }
    // x^-k misses 0, and the negative values for an even k.
    if is_x(&base)
      && let Expr::Integer(k @ ..=-1) = &exp
    {
      let against = |op| cmp(vec![y.clone(), Expr::Integer(0)], vec![op]);
      return Ok(if k % 2 == 0 {
        against(ComparisonOp::Greater)
      } else {
        call(
          "Or",
          vec![against(ComparisonOp::Less), against(ComparisonOp::Greater)],
        )
      });
    }
    // Sqrt[x] evaluates to Power[x, 1/2] before dispatch
    if is_x(&base)
      && matches!(&exp, Expr::FunctionCall { name, args: ra }
        if name == "Rational"
          && ra.len() == 2
          && matches!(&ra[0], Expr::Integer(1))
          && matches!(&ra[1], Expr::Integer(2)))
    {
      return Ok(y_ge(Expr::Integer(0)));
    }
    // 1/(1 + x^2): Inequality[0, Less, y, LessEqual, 1]
    if matches!(&exp, Expr::Integer(-1))
      && let Expr::FunctionCall { name, args: pargs } = &base
      && name == "Plus"
      && pargs.len() == 2
      && matches!(&pargs[0], Expr::Integer(1))
      && matches!(as_power(&pargs[1]), Some((b, Expr::Integer(2))) if is_x(&b))
    {
      return Ok(call(
        "Inequality",
        vec![
          Expr::Integer(0),
          id_expr("Less"),
          y.clone(),
          id_expr("LessEqual"),
          Expr::Integer(1),
        ],
      ));
    }
  }

  // Polynomials with rational coefficients
  let Some(coeffs) = poly_coeffs(f, &x_var) else {
    return Ok(unevaluated(args));
  };
  let degree = coeffs.len().saturating_sub(1);
  match degree {
    // Non-constant linear functions cover all reals
    1 => Ok(true_expr()),
    // Quadratic: bounded by the vertex value c - b^2/(4a)
    2 => {
      let (c, b, a) = (coeffs[0], coeffs[1], coeffs[2]);
      // v = c - b^2/(4a) computed exactly
      let num = c.0 * 4 * a.0 * b.1 * b.1 - b.0 * b.0 * c.1 * a.1;
      let den = c.1 * 4 * a.0 * b.1 * b.1;
      let v = rat_reduce(num, den);
      let v_expr = if v.1 == 1 {
        Expr::Integer(v.0)
      } else {
        call("Rational", vec![Expr::Integer(v.0), Expr::Integer(v.1)])
      };
      if a.0 > 0 {
        Ok(y_ge(v_expr))
      } else {
        Ok(y_le(v_expr))
      }
    }
    // Pure powers x^k: even k is bounded below by 0, odd covers the reals
    k if k >= 3
      && coeffs[..k].iter().all(|&(n, _)| n == 0)
      && coeffs[k] == (1, 1) =>
    {
      if k % 2 == 0 {
        Ok(y_ge(Expr::Integer(0)))
      } else {
        Ok(true_expr())
      }
    }
    // One of odd degree takes every value, and one of even degree those on
    // one side of its extreme value.
    k if k % 2 == 1 => Ok(true_expr()),
    k => {
      let least = coeffs[k].0 > 0;
      let constant =
        crate::functions::math_ast::make_rational(coeffs[0].0, coeffs[0].1);
      let extreme = crate::evaluator::evaluate_function_call_ast(
        if least { "MinValue" } else { "MaxValue" },
        &[minus2(f.clone(), constant.clone()), id_expr(&x_var)],
      )?;
      // (One fraction next to the constant term.)
      let eval = |e: Expr| crate::evaluator::evaluate_expr_to_expr(&e);
      let fraction = eval(call1("Together", call1("Expand", extreme)))?;
      let extreme = eval(plus2(
        constant,
        div2(
          call1("Expand", call1("Numerator", fraction.clone())),
          call1("Denominator", fraction),
        ),
      ))?;
      if crate::functions::math_ast::try_eval_to_f64(&extreme).is_none() {
        return Ok(unevaluated(args));
      }
      Ok(if least { y_ge(extreme) } else { y_le(extreme) })
    }
  }
}

fn as_power(expr: &Expr) -> Option<(Expr, Expr)> {
  match expr {
    Expr::FunctionCall { name, args } if name == "Power" && args.len() == 2 => {
      Some((args[0].clone(), args[1].clone()))
    }
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      left,
      right,
    } => Some(((**left).clone(), (**right).clone())),
    _ => None,
  }
}

/// Ascending rational coefficients of a polynomial in `var`; None for
/// non-polynomial input.
fn poly_coeffs(expr: &Expr, var: &str) -> Option<Vec<(i128, i128)>> {
  let coeff_list = crate::evaluator::evaluate_expr_to_expr(&call(
    "CoefficientList",
    vec![expr.clone(), id_expr(var)],
  ))
  .ok()?;
  let items = match &coeff_list {
    Expr::List(items) if items.len() >= 2 => items,
    _ => return None,
  };
  let mut out = Vec::with_capacity(items.len());
  for item in items {
    match item {
      Expr::Integer(n) => out.push((*n, 1)),
      Expr::FunctionCall { name, args }
        if name == "Rational" && args.len() == 2 =>
      {
        if let (Expr::Integer(n), Expr::Integer(d)) = (&args[0], &args[1]) {
          out.push((*n, *d));
        } else {
          return None;
        }
      }
      _ => return None,
    }
  }
  // Leading coefficient must be nonzero for the degree logic
  while out.len() > 1 && out.last() == Some(&(0, 1)) {
    out.pop();
  }
  Some(out)
}
