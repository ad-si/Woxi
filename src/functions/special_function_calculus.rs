//! Derivatives and antiderivatives of special functions, from tables of
//! formulas in their arguments `#1`, `#2`, ….

use crate::InterpreterError;
use crate::functions::calculus_ast::is_constant_wrt;
use crate::helpers::{div2, plus, times, times2};
use crate::syntax::Expr;

/// A function, its number of arguments, the argument it is differentiated
/// in, and that partial derivative.
const DERIVATIVES: &[(&str, usize, usize, &str)] = &[
  (
    "AngerJ",
    2,
    2,
    "AngerJ[-1 + #1, #2]/2 - AngerJ[1 + #1, #2]/2",
  ),
  (
    "AppellF1",
    6,
    5,
    "#1 #2 AppellF1[1 + #1, 1 + #2, #3, 1 + #4, #5, #6]/#4",
  ),
  (
    "AppellF1",
    6,
    6,
    "#1 #3 AppellF1[1 + #1, #2, 1 + #3, 1 + #4, #5, #6]/#4",
  ),
  (
    "BarnesG",
    1,
    1,
    "BarnesG[#1] (-#1 + (1 + Log[2 Pi])/2 + (-1 + #1) PolyGamma[0, #1])",
  ),
  ("BellB", 2, 2, "-BellB[#1, #2] + BellB[1 + #1, #2]/#2"),
  ("BernoulliB", 2, 2, "#1 BernoulliB[-1 + #1, #2]"),
  (
    "Beta",
    2,
    1,
    "Beta[#1, #2] (PolyGamma[0, #1] - PolyGamma[0, #1 + #2])",
  ),
  (
    "Beta",
    2,
    2,
    "Beta[#1, #2] (PolyGamma[0, #2] - PolyGamma[0, #1 + #2])",
  ),
  (
    "Binomial",
    2,
    1,
    "Binomial[#1, #2] (PolyGamma[0, 1 + #1] - PolyGamma[0, 1 + #1 - #2])",
  ),
  (
    "Binomial",
    2,
    2,
    "Binomial[#1, #2] (-PolyGamma[0, 1 + #2] + PolyGamma[0, 1 + #1 - #2])",
  ),
  (
    "CatalanNumber",
    1,
    1,
    "CatalanNumber[#1] (Log[4] + PolyGamma[0, 1/2 + #1] - \
     PolyGamma[0, 2 + #1])",
  ),
  ("ChebyshevT", 2, 2, "#1 ChebyshevU[-1 + #1, #2]"),
  (
    "ChebyshevU",
    2,
    2,
    "((-1 - #1) ChebyshevU[-1 + #1, #2] + #1 #2 ChebyshevU[#1, #2])/\
     (-1 + #2^2)",
  ),
  (
    "CoulombF",
    3,
    3,
    "(#2/(1 + #1) + (1 + #1)/#3) CoulombF[#1, #2, #3] - \
     Sqrt[1 + #1 - I #2] Sqrt[1 + #1 + I #2] CoulombF[1 + #1, #2, #3]/\
     (1 + #1)",
  ),
  ("DawsonF", 1, 1, "1 - 2 #1 DawsonF[#1]"),
  (
    "EllipticNomeQ",
    1,
    1,
    "-Pi^2 EllipticNomeQ[#1]/(4 (-1 + #1) #1 EllipticK[#1]^2)",
  ),
  ("EllipticTheta", 3, 2, "EllipticThetaPrime[#1, #2, #3]"),
  ("EulerE", 2, 2, "#1 EulerE[-1 + #1, #2]"),
  (
    "FactorialPower",
    2,
    1,
    "FactorialPower[#1, #2] (PolyGamma[0, 1 + #1] - \
     PolyGamma[0, 1 + #1 - #2])",
  ),
  (
    "FactorialPower",
    2,
    2,
    "FactorialPower[#1, #2] PolyGamma[0, 1 + #1 - #2]",
  ),
  (
    "Factorial2",
    1,
    1,
    "Factorial2[#1] (Log[2] + PolyGamma[0, 1 + #1/2] + \
     Pi Log[2/Pi] Sin[Pi #1]/2)/2",
  ),
  (
    "Fibonacci",
    1,
    1,
    "(GoldenRatio^(2 #1) Log[GoldenRatio] + \
     Cos[Pi #1] Log[GoldenRatio] + Pi Sin[Pi #1])/\
     (Sqrt[5] GoldenRatio^#1)",
  ),
  (
    "Fibonacci",
    2,
    2,
    "(2 #1 Fibonacci[-1 + #1, #2] + (-1 + #1) #2 Fibonacci[#1, #2])/\
     (4 + #2^2)",
  ),
  ("GegenbauerC", 2, 2, "2 ChebyshevU[-1 + #1, #2]"),
  ("GegenbauerC", 3, 3, "2 #2 GegenbauerC[-1 + #1, 1 + #2, #3]"),
  ("HarmonicNumber", 1, 1, "Pi^2/6 - HarmonicNumber[#1, 2]"),
  (
    "HarmonicNumber",
    2,
    1,
    "#2 (-HarmonicNumber[#1, 1 + #2] + Zeta[1 + #2])",
  ),
  ("HermiteH", 2, 2, "2 #1 HermiteH[-1 + #1, #2]"),
  ("HurwitzZeta", 2, 2, "-#1 HurwitzZeta[1 + #1, #2]"),
  (
    "Hypergeometric0F1",
    2,
    2,
    "Hypergeometric0F1[1 + #1, #2]/#1",
  ),
  (
    "Hypergeometric1F1Regularized",
    3,
    3,
    "#1 Hypergeometric1F1Regularized[1 + #1, 1 + #2, #3]",
  ),
  (
    "Hypergeometric2F1Regularized",
    4,
    4,
    "#1 #2 Hypergeometric2F1Regularized[1 + #1, 1 + #2, 1 + #3, #4]",
  ),
  (
    "HypergeometricPFQ",
    3,
    3,
    "Times @@ #1/Times @@ #2 HypergeometricPFQ[1 + #1, 1 + #2, #3]",
  ),
  (
    "HypergeometricPFQRegularized",
    3,
    3,
    "Times @@ #1 HypergeometricPFQRegularized[1 + #1, 1 + #2, #3]",
  ),
  (
    "HypergeometricU",
    3,
    3,
    "-#1 HypergeometricU[1 + #1, 1 + #2, #3]",
  ),
  (
    "Hyperfactorial",
    1,
    1,
    "Hyperfactorial[#1] (#1 + (1 - Log[2 Pi])/2 + LogGamma[1 + #1])",
  ),
  (
    "InverseBetaRegularized",
    3,
    1,
    "Beta[#2, #3] (1 - InverseBetaRegularized[#1, #2, #3])^(1 - #3) \
     InverseBetaRegularized[#1, #2, #3]^(1 - #2)",
  ),
  (
    "InverseEllipticNomeQ",
    1,
    1,
    "4 EllipticK[InverseEllipticNomeQ[#1]]^2 \
     (1 - InverseEllipticNomeQ[#1]) InverseEllipticNomeQ[#1]/(Pi^2 #1)",
  ),
  (
    "InverseGammaRegularized",
    2,
    2,
    "-E^InverseGammaRegularized[#1, #2] Gamma[#1] \
     InverseGammaRegularized[#1, #2]^(1 - #1)",
  ),
  ("InverseHaversine", 1, 1, "1/Sqrt[(1 - #1) #1]"),
  (
    "JacobiP",
    4,
    4,
    "(1 + #1 + #2 + #3) JacobiP[-1 + #1, 1 + #2, 1 + #3, #4]/2",
  ),
  (
    "JacobiZeta",
    2,
    1,
    "-EllipticE[#2]/(EllipticK[#2] Sqrt[1 - #2 Sin[#1]^2]) + \
     Sqrt[1 - #2 Sin[#1]^2]",
  ),
  (
    "KelvinBei",
    2,
    2,
    "(-KelvinBei[-1 + #1, #2] + KelvinBei[1 + #1, #2] + \
     KelvinBer[-1 + #1, #2] - KelvinBer[1 + #1, #2])/(2 Sqrt[2])",
  ),
  (
    "KelvinBer",
    2,
    2,
    "(-KelvinBei[-1 + #1, #2] + KelvinBei[1 + #1, #2] - \
     KelvinBer[-1 + #1, #2] + KelvinBer[1 + #1, #2])/(2 Sqrt[2])",
  ),
  (
    "KelvinKei",
    2,
    2,
    "(-KelvinKei[-1 + #1, #2] + KelvinKei[1 + #1, #2] + \
     KelvinKer[-1 + #1, #2] - KelvinKer[1 + #1, #2])/(2 Sqrt[2])",
  ),
  (
    "KelvinKer",
    2,
    2,
    "(-KelvinKei[-1 + #1, #2] + KelvinKei[1 + #1, #2] - \
     KelvinKer[-1 + #1, #2] + KelvinKer[1 + #1, #2])/(2 Sqrt[2])",
  ),
  (
    "KleinInvariantJ",
    1,
    1,
    "-16 I/27 EllipticK[ModularLambda[#1]]^2 (-2 + ModularLambda[#1]) \
     (1 + ModularLambda[#1]) (-1 + 2 ModularLambda[#1]) \
     (1 + (-1 + ModularLambda[#1]) ModularLambda[#1])^2/\
     (Pi (-1 + ModularLambda[#1])^2 ModularLambda[#1]^2)",
  ),
  ("LaguerreL", 2, 2, "-LaguerreL[-1 + #1, 1, #2]"),
  ("LaguerreL", 3, 3, "-LaguerreL[-1 + #1, 1 + #2, #3]"),
  (
    "LegendreP",
    2,
    2,
    "((-1 - #1) #2 LegendreP[#1, #2] + (1 + #1) LegendreP[1 + #1, #2])/\
     (-1 + #2^2)",
  ),
  (
    "LegendreP",
    3,
    3,
    "((-1 - #1) #3 LegendreP[#1, #2, #3] + \
     (1 + #1 - #2) LegendreP[1 + #1, #2, #3])/(-1 + #3^2)",
  ),
  (
    "LegendreQ",
    2,
    2,
    "((-1 - #1) #2 LegendreQ[#1, #2] + (1 + #1) LegendreQ[1 + #1, #2])/\
     (-1 + #2^2)",
  ),
  (
    "LegendreQ",
    3,
    3,
    "((-1 - #1) #3 LegendreQ[#1, #2, #3] + \
     (1 + #1 - #2) LegendreQ[1 + #1, #2, #3])/(-1 + #3^2)",
  ),
  (
    "LerchPhi",
    3,
    1,
    "(LerchPhi[#1, -1 + #2, #3] - #3 LerchPhi[#1, #2, #3])/#1",
  ),
  ("LerchPhi", 3, 3, "-#2 LerchPhi[#1, 1 + #2, #3]"),
  (
    "LogBarnesG",
    1,
    1,
    "-#1 + (1 + Log[2 Pi])/2 + (-1 + #1) PolyGamma[0, #1]",
  ),
  (
    "LogisticSigmoid",
    1,
    1,
    "(1 - LogisticSigmoid[#1]) LogisticSigmoid[#1]",
  ),
  (
    "LucasL",
    1,
    1,
    "GoldenRatio^#1 Log[GoldenRatio] - \
     Cos[Pi #1] Log[GoldenRatio]/GoldenRatio^#1 - \
     Pi Sin[Pi #1]/GoldenRatio^#1",
  ),
  (
    "LucasL",
    2,
    2,
    "#1 (2 LucasL[-1 + #1, #2] + #2 LucasL[#1, #2])/(4 + #2^2)",
  ),
  (
    "MarcumQ",
    3,
    2,
    "#2 (-MarcumQ[#1, #2, #3] + MarcumQ[1 + #1, #2, #3])",
  ),
  (
    "MarcumQ",
    3,
    3,
    "-2^(1 - #1) E^((-#2^2 - #3^2)/2) #3 (#3^2)^(-1 + #1) \
     Hypergeometric0F1Regularized[#1, #2^2 #3^2/4]",
  ),
  ("MittagLefflerE", 2, 2, "MittagLefflerE[#1, #1, #2]/#1"),
  (
    "MittagLefflerE",
    3,
    3,
    "MittagLefflerE[#1, -1 + #1 + #2, #3]/#1 - \
     (-1 + #2) MittagLefflerE[#1, #1 + #2, #3]/#1",
  ),
  (
    "ModularLambda",
    1,
    1,
    "4 I EllipticK[ModularLambda[#1]]^2 (1 - ModularLambda[#1]) \
     ModularLambda[#1]/Pi",
  ),
  (
    "OwenT",
    2,
    1,
    "-Erf[#2 #1/Sqrt[2]]/(2 E^(#1^2/2) Sqrt[2 Pi])",
  ),
  ("OwenT", 2, 2, "1/(2 (1 + #2^2) E^((1 + #2^2) #1^2/2) Pi)"),
  (
    "Pochhammer",
    2,
    1,
    "Pochhammer[#1, #2] (-PolyGamma[0, #1] + PolyGamma[0, #1 + #2])",
  ),
  (
    "Pochhammer",
    2,
    2,
    "Pochhammer[#1, #2] PolyGamma[0, #1 + #2]",
  ),
  (
    "ProductLog",
    1,
    1,
    "ProductLog[#1]/(#1 (1 + ProductLog[#1]))",
  ),
  (
    "ProductLog",
    2,
    2,
    "ProductLog[#1, #2]/(#2 (1 + ProductLog[#1, #2]))",
  ),
  (
    "QPochhammer",
    2,
    1,
    "-QPochhammer[#1, #2] (Log[1 - #2] + \
     QPolyGamma[0, Log[#1]/Log[#2], #2])/(#1 Log[#2])",
  ),
  (
    "RiemannSiegelTheta",
    1,
    1,
    "-Log[Pi]/2 + (PolyGamma[0, 1/4 - I/2 #1] + \
     PolyGamma[0, 1/4 + I/2 #1])/4",
  ),
  ("ScorerGi", 1, 1, "ScorerGiPrime[#1]"),
  ("ScorerGiPrime", 1, 1, "-1/Pi + #1 ScorerGi[#1]"),
  ("ScorerHi", 1, 1, "ScorerHiPrime[#1]"),
  ("ScorerHiPrime", 1, 1, "1/Pi + #1 ScorerHi[#1]"),
  (
    "SphericalHarmonicY",
    4,
    3,
    "#2 Cot[#3] SphericalHarmonicY[#1, #2, #3, #4] + \
     Sqrt[Gamma[1 + #1 - #2]] Sqrt[Gamma[2 + #1 + #2]] \
     SphericalHarmonicY[#1, 1 + #2, #3, #4]/\
     (E^(I #4) Sqrt[Gamma[#1 - #2]] Sqrt[Gamma[1 + #1 + #2]])",
  ),
  (
    "SphericalHarmonicY",
    4,
    4,
    "I #2 SphericalHarmonicY[#1, #2, #3, #4]",
  ),
  (
    "StruveH",
    2,
    2,
    "(#2^#1/(2^#1 Sqrt[Pi] Gamma[3/2 + #1]) + StruveH[-1 + #1, #2] - \
     StruveH[1 + #1, #2])/2",
  ),
  (
    "StruveL",
    2,
    2,
    "(#2^#1/(2^#1 Sqrt[Pi] Gamma[3/2 + #1]) + StruveL[-1 + #1, #2] + \
     StruveL[1 + #1, #2])/2",
  ),
  (
    "WeberE",
    2,
    2,
    "WeberE[-1 + #1, #2]/2 - WeberE[1 + #1, #2]/2",
  ),
  (
    "WhittakerM",
    3,
    3,
    "(1/2 - #1/#3) WhittakerM[#1, #2, #3] + \
     (1/2 + #1 + #2) WhittakerM[1 + #1, #2, #3]/#3",
  ),
  (
    "WhittakerW",
    3,
    3,
    "(1/2 - #1/#3) WhittakerW[#1, #2, #3] - WhittakerW[1 + #1, #2, #3]/#3",
  ),
  (
    "ZernikeR",
    3,
    3,
    "((-#2 - (2 + #1) #3^2) ZernikeR[#1, #2, #3] + \
     (2 + #2 + #1) #3 ZernikeR[1 + #1, 1 + #2, #3])/(#3 (-1 + #3^2))",
  ),
  ("Zeta", 2, 2, "-#1 Zeta[1 + #1, #2]"),
];

/// A function, its number of arguments, and its antiderivative in the last
/// one.
const PRIMITIVES: &[(&str, usize, &str)] = &[
  ("BernoulliB", 2, "BernoulliB[1 + #1, #2]/(1 + #1)"),
  (
    "ChebyshevT",
    2,
    "(-ChebyshevT[-1 + #1, #2]/(-1 + #1) + ChebyshevT[1 + #1, #2]/(1 + #1))/2",
  ),
  ("ChebyshevU", 2, "ChebyshevT[1 + #1, #2]/(1 + #1)"),
  ("EulerE", 2, "EulerE[1 + #1, #2]/(1 + #1)"),
  (
    "GegenbauerC",
    3,
    "GegenbauerC[1 + #1, -1 + #2, #3]/(2 (-1 + #2))",
  ),
  ("HarmonicNumber", 1, "EulerGamma #1 + LogGamma[1 + #1]"),
  ("HermiteH", 2, "HermiteH[1 + #1, #2]/(2 (1 + #1))"),
  (
    "Hypergeometric0F1",
    2,
    "(-1 + #1) Hypergeometric0F1[-1 + #1, #2]",
  ),
  (
    "HypergeometricU",
    3,
    "-HypergeometricU[-1 + #1, -1 + #2, #3]/(-1 + #1)",
  ),
  (
    "JacobiP",
    4,
    "2 JacobiP[1 + #1, -1 + #2, -1 + #3, #4]/(#1 + #2 + #3)",
  ),
  ("LaguerreL", 2, "LaguerreL[#1, #2] - LaguerreL[1 + #1, #2]"),
  ("LaguerreL", 3, "-LaguerreL[1 + #1, -1 + #2, #3]"),
  (
    "LegendreP",
    2,
    "(-LegendreP[-1 + #1, #2] + LegendreP[1 + #1, #2])/(1 + 2 #1)",
  ),
  (
    "ProductLog",
    1,
    "#1 (-1 + 1/ProductLog[#1] + ProductLog[#1])",
  ),
];

/// The formula with the arguments in place of its slots.
fn instance(formula: &str, args: &[Expr]) -> Result<Expr, InterpreterError> {
  let parsed = crate::syntax::string_to_expr(formula)?;
  crate::evaluator::evaluate_expr_to_expr(&crate::syntax::substitute_slots(
    &parsed, args,
  ))
}

/// The derivative of `name[args]` in `var` by the chain rule, where all the
/// partial derivatives that it takes are known.
pub(crate) fn derivative(
  name: &str,
  args: &[Expr],
  var: &str,
  differentiate: impl Fn(&Expr) -> Result<Expr, InterpreterError>,
) -> Option<Result<Expr, InterpreterError>> {
  let mut partials = Vec::new();
  for (i, arg) in args.iter().enumerate() {
    if is_constant_wrt(arg, var) {
      continue;
    }
    let (.., formula) = DERIVATIVES.iter().find(|(f, arity, at, _)| {
      *f == name && *arity == args.len() && *at == i + 1
    })?;
    partials.push((arg, *formula));
  }
  if partials.is_empty() {
    return None;
  }
  let of = |(arg, formula): (&Expr, &str)| {
    let partial = instance(formula, args)?;
    Ok(match differentiate(arg)? {
      Expr::Integer(1) => partial,
      inner => times2(inner, partial),
    })
  };
  Some(
    partials
      .into_iter()
      .map(of)
      .collect::<Result<Vec<_>, _>>()
      .and_then(|terms| {
        crate::evaluator::evaluate_expr_to_expr(&match terms.len() {
          1 => terms[0].clone(),
          _ => plus(terms),
        })
      }),
  )
}

/// The antiderivative of `c f[…, a + b var]` for a function of the table.
pub(crate) fn primitive(e: &Expr, var: &str) -> Option<Expr> {
  let (constant, rest): (Vec<Expr>, Vec<Expr>) =
    crate::functions::polynomial_ast::collect_multiplicative_factors(e)
      .into_iter()
      .partition(|f| is_constant_wrt(f, var));
  let [Expr::FunctionCall { name, args }] = &rest[..] else {
    return None;
  };
  let (last, parameters) = args.split_last()?;
  let (.., formula) = PRIMITIVES
    .iter()
    .find(|(f, arity, _)| *f == name.as_str() && *arity == args.len())?;
  if !parameters.iter().all(|p| is_constant_wrt(p, var)) {
    return None;
  }
  let (slope, _) = crate::functions::integrate_kernels::linear(last, var)?;
  let value = instance(formula, args).ok()?;
  if crate::functions::calculus_ast::is_nonfinite_result(&value) {
    return None;
  }
  // (`LaguerreL[0, x]` is a constant.)
  let terms: Vec<Expr> =
    crate::functions::polynomial_ast::collect_additive_terms(&value)
      .into_iter()
      .filter(|t| !is_constant_wrt(t, var))
      .collect();
  let mut factors = constant;
  factors.push(div2(plus(terms), slope));
  crate::evaluator::evaluate_expr_to_expr(&times(factors)).ok()
}
