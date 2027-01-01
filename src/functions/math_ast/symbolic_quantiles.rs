//! Quantiles of continuous distributions at a symbolic probability.

use crate::functions::math_ast::try_eval_to_f64;
use crate::functions::primitive_rules::form;
use crate::syntax::Expr;

/// `Quantile[dist, q]` for a `q` that is no number: the inverse of the
/// distribution function between 0 and 1, with its ends as a `Piecewise`,
/// under the condition `0 <= q <= 1`.
pub fn symbolic_quantile(name: &str, dargs: &[Expr], q: &Expr) -> Option<Expr> {
  if matches!(q, Expr::List(_)) {
    return None;
  }
  if let Some(at) = try_eval_to_f64(q) {
    if at == 1.0
      && matches!(
        name,
        "MaxwellDistribution"
          | "HalfNormalDistribution"
          | "ExtremeValueDistribution"
          | "StudentTDistribution"
      )
    {
      return Some(crate::helpers::id_expr("Infinity"));
    }
    if at == 0.0 {
      match name {
        "HalfNormalDistribution" | "MaxwellDistribution" => {
          return Some(Expr::Integer(0));
        }
        "ExtremeValueDistribution" | "StudentTDistribution" => {
          return Some(crate::helpers::neg1(crate::helpers::id_expr(
            "Infinity",
          )));
        }
        _ => {}
      }
    }
    if name == "WeibullDistribution"
      && let [_, _, low] = dargs
    {
      return Some(if at <= 0.0 {
        low.clone()
      } else if at >= 1.0 {
        crate::helpers::id_expr("Infinity")
      } else {
        fill("c$ + b$ (-Log[1 - q$])^(1/a$)", dargs, q)
      });
    }
    // At a probability the parameters may still be symbolic.
    let symbolic = dargs.iter().any(|d| match d {
      Expr::List(items) => !items
        .iter()
        .all(crate::functions::predicate_ast::is_numeric_q),
      _ => !crate::functions::predicate_ast::is_numeric_q(d),
    }) || (name == "StudentTDistribution" && at == 0.5);
    return match name {
      _ if !(symbolic && at > 0.0 && at < 1.0) => None,
      "TriangularDistribution" => match dargs {
        [Expr::List(range), mode] if range.len() == 2 => Some(form(
          "Piecewise[{{a$ + Sqrt[q$] Sqrt[(b$ - a$) (c$ - a$)],
            q$ <= (c$ - a$)/(b$ - a$)}},
            b$ - Sqrt[1 - q$] Sqrt[(b$ - a$) (b$ - c$)]]",
          &[
            ("q$", q),
            ("a$", &range[0]),
            ("b$", &range[1]),
            ("c$", mode),
          ],
        )),
        _ => None,
      },
      "MaxwellDistribution" => Some(fill(
        "a$ Sqrt[2 InverseGammaRegularized[3/2, 1 - q$]]",
        dargs,
        q,
      )),
      "KumaraswamyDistribution" => {
        Some(fill("(1 - (1 - q$)^(1/b$))^(1/a$)", dargs, q))
      }
      "LevyDistribution" => {
        Some(fill("a$ + b$/(2 InverseErfc[q$]^2)", dargs, q))
      }
      "StudentTDistribution" if dargs.len() == 3 => Some(if at == 0.5 {
        dargs[0].clone()
      } else if at < 0.5 {
        fill(
          "a$ - b$ Sqrt[c$] Sqrt[-1 + 1/InverseBetaRegularized[2 q$, c$/2,
            1/2]]",
          dargs,
          q,
        )
      } else {
        fill(
          "a$ + b$ Sqrt[c$] Sqrt[-1 + 1/InverseBetaRegularized[2 (1 - q$),
            c$/2, 1/2]]",
          dargs,
          q,
        )
      }),
      "FRatioDistribution" => Some(fill(
        "(b$ (-1 + 1/InverseBetaRegularized[1, -q$, b$/2, a$/2]))/a$",
        dargs,
        q,
      )),
      "BetaDistribution" => {
        Some(fill("InverseBetaRegularized[q$, a$, b$]", dargs, q))
      }
      _ => None,
    };
  }
  let dargs: Vec<Expr> = match dargs {
    [Expr::List(range)] => range.to_vec(),
    _ => dargs.to_vec(),
  };
  // The value inside, at 0 and at 1.
  let (inside, lowest, highest) = match (name, dargs.len()) {
    ("NormalDistribution", 2) => {
      return Some(fill(
        "ConditionalExpression[a$ - Sqrt[2] b$ InverseErfc[2 q$],
          0 <= q$ <= 1]",
        &dargs,
        q,
      ));
    }
    ("FRatioDistribution", 2) => {
      return Some(fill(
        "ConditionalExpression[Piecewise[{
          {(b$ (-1 + 1/InverseBetaRegularized[1, -q$, b$/2, a$/2]))/a$,
            0 < q$ < 1},
          {0, q$ <= 0}}, Infinity], 0 <= q$ <= 1]",
        &dargs,
        q,
      ));
    }
    ("RayleighDistribution", 1) => {
      return Some(fill("a$ Sqrt[-Log[(1 - q$)^2]]", &dargs, q));
    }
    ("ExponentialDistribution", 1) => {
      return Some(fill(
        "ConditionalExpression[
          Piecewise[{{-(Log[1 - q$]/a$), q$ < 1}}, Infinity], 0 <= q$ <= 1]",
        &dargs,
        q,
      ));
    }
    ("ParetoDistribution", 2) => {
      return Some(fill(
        "ConditionalExpression[
          Piecewise[{{a$/(1 - q$)^(1/b$), q$ < 1}}, Infinity], 0 <= q$ <= 1]",
        &dargs,
        q,
      ));
    }
    ("LaplaceDistribution", 2) => {
      return Some(fill(
        "ConditionalExpression[
          Piecewise[{{a$ + b$ Log[2 q$], 0 < q$ <= 1/2},
            {a$ - b$ Log[2 (1 - q$)], 1/2 < q$ < 1},
            {-Infinity, q$ <= 0}}, Infinity], 0 <= q$ <= 1]",
        &dargs,
        q,
      ));
    }
    ("StudentTDistribution", 1) => {
      return Some(fill(
        "ConditionalExpression[Piecewise[{
          {-(Sqrt[a$] Sqrt[-1 + 1/InverseBetaRegularized[2 q$, a$/2, 1/2]]),
            0 < q$ < 1/2},
          {0, q$ == 1/2},
          {Sqrt[a$] Sqrt[-1 + 1/InverseBetaRegularized[2 (1 - q$), a$/2, 1/2]],
            1/2 < q$ < 1},
          {-Infinity, q$ <= 0}}, Infinity], 0 <= q$ <= 1]",
        &dargs,
        q,
      ));
    }
    ("BernoulliDistribution", 1) => {
      return Some(fill(
        "ConditionalExpression[Piecewise[{{1, q$ > 1 - a$}}, 0], 0 <= q$ <= 1]",
        &dargs,
        q,
      ));
    }
    ("ArcSinDistribution", 2) => {
      ("a$ + (b$ - a$) Sin[(Pi q$)/2]^2", "a$", "b$")
    }
    ("UniformDistribution", 2) if !matches!(dargs[0], Expr::List(_)) => {
      ("a$ (1 - q$) + b$ q$", "a$", "b$")
    }
    ("WeibullDistribution", 2) => ("b$ (-Log[1 - q$])^(1/a$)", "0", "Infinity"),
    ("WeibullDistribution", 3) => {
      ("c$ + b$ (-Log[1 - q$])^(1/a$)", "c$", "Infinity")
    }
    ("CauchyDistribution", 2) => {
      ("a$ + b$ Tan[Pi (-1/2 + q$)]", "-Infinity", "Infinity")
    }
    ("LogNormalDistribution", 2) => {
      ("E^(a$ - Sqrt[2] b$ InverseErfc[2 q$])", "0", "Infinity")
    }
    ("GammaDistribution", 2) => {
      ("b$ InverseGammaRegularized[a$, 0, q$]", "0", "Infinity")
    }
    ("ChiSquareDistribution", 1) => {
      ("2 InverseGammaRegularized[a$/2, 0, q$]", "0", "Infinity")
    }
    ("InverseGammaDistribution", 2) => {
      ("b$/InverseGammaRegularized[a$, q$]", "0", "Infinity")
    }
    ("NakagamiDistribution", 2) => (
      "Sqrt[b$ InverseGammaRegularized[a$, 0, q$]/a$]",
      "0",
      "Infinity",
    ),
    ("BetaDistribution", 2) => ("InverseBetaRegularized[q$, a$, b$]", "0", "1"),
    ("LogisticDistribution", 2) => {
      ("a$ - b$ Log[-1 + 1/q$]", "-Infinity", "Infinity")
    }
    ("GumbelDistribution", 2) => {
      ("a$ + b$ Log[-Log[1 - q$]]", "-Infinity", "Infinity")
    }
    ("ExtremeValueDistribution", 2) => {
      ("a$ - b$ Log[-Log[q$]]", "-Infinity", "Infinity")
    }
    ("MaxwellDistribution", 1) => (
      "Sqrt[2] a$ Sqrt[InverseGammaRegularized[3/2, 1 - q$]]",
      "0",
      "Infinity",
    ),
    ("HalfNormalDistribution", 1) => {
      ("Sqrt[Pi] InverseErf[q$]/a$", "0", "Infinity")
    }
    ("FrechetDistribution", 2) => ("b$/(-Log[q$])^(1/a$)", "0", "Infinity"),
    ("LogLogisticDistribution", 2) => {
      ("b$/((1 - q$)/q$)^(1/a$)", "0", "Infinity")
    }
    ("PowerDistribution", 2) => ("q$^(1/b$)/a$", "0", "1/a$"),
    ("KumaraswamyDistribution", 2) => {
      ("(1 - (1 - q$)^(1/b$))^(1/a$)", "0", "1")
    }
    ("LevyDistribution", 2) => {
      ("a$ + b$/(2 InverseErfc[q$]^2)", "a$", "Infinity")
    }
    ("GompertzMakehamDistribution", 2) => {
      ("Log[1 - Log[1 - q$]/b$]/a$", "0", "Infinity")
    }
    ("ParetoDistribution", 3) => {
      ("c$ + a$ (-1 + (1 - q$)^(-1/b$))", "c$", "Infinity")
    }
    ("SechDistribution", 2) => (
      "(a$ Pi - b$ Log[Cot[(Pi q$)/2]^2])/Pi",
      "-Infinity",
      "Infinity",
    ),
    _ => return None,
  };
  Some(fill(
    &format!(
      "ConditionalExpression[Piecewise[{{{{{inside}, 0 < q$ < 1}}, \
       {{{lowest}, q$ <= 0}}}}, {highest}], 0 <= q$ <= 1]"
    ),
    &dargs,
    q,
  ))
}

fn fill(template: &str, dargs: &[Expr], q: &Expr) -> Expr {
  let mut parts = vec![("q$", q)];
  parts.extend(["a$", "b$", "c$"].into_iter().zip(dargs));
  form(template, &parts)
}
