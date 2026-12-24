//! The conditions under which the parameters of a distribution are valid,
//! as `DistributionParameterAssumptions` states them.

use super::*;
use crate::syntax::expr_to_string;

/// What a distribution requires of one of its scalar parameters.
#[derive(Clone, Copy)]
enum Domain {
  /// Any real number.
  Real,
  /// `p > 0`
  Positive,
  /// `p >= 0`
  NonNegative,
  /// An integer `p > 0`.
  PositiveInteger,
  /// An integer `p >= 0`.
  NonNegativeInteger,
  /// `0 <= p <= 1`
  Probability,
  /// `0 < p <= 1`
  PositiveProbability,
  /// `0 < p < 1`
  OpenUnit,
  /// `-1 < p < 1`
  Correlation,
}

fn zero() -> Expr {
  Expr::Integer(0)
}

fn one() -> Expr {
  Expr::Integer(1)
}

fn compare(a: &Expr, op: ComparisonOp, b: &Expr) -> Expr {
  Expr::Comparison {
    operands: vec![a.clone(), b.clone()],
    operators: vec![op],
  }
}

fn between(
  low: Expr,
  op1: ComparisonOp,
  p: &Expr,
  op2: ComparisonOp,
  high: Expr,
) -> Expr {
  Expr::Comparison {
    operands: vec![low, p.clone(), high],
    operators: vec![op1, op2],
  }
}

/// `(a | b | …) ∈ domain`, or `a ∈ domain` for a single parameter.
fn element(params: &[Expr], domain: &str) -> Expr {
  let subject = match params {
    [single] => single.clone(),
    _ => call("Alternatives", params.to_vec()),
  };
  call("Element", vec![subject, id_expr(domain)])
}

impl Domain {
  /// The conditions stating that `p` lies in the domain.
  fn conditions(self, p: &Expr) -> Vec<Expr> {
    use ComparisonOp::{Greater, GreaterEqual, Less, LessEqual};
    let integer = || element(std::slice::from_ref(p), "Integers");
    match self {
      Domain::Real => vec![element(std::slice::from_ref(p), "Reals")],
      Domain::Positive => vec![compare(p, Greater, &zero())],
      Domain::NonNegative => vec![compare(p, GreaterEqual, &zero())],
      Domain::PositiveInteger => {
        vec![integer(), compare(p, Greater, &zero())]
      }
      Domain::NonNegativeInteger => {
        vec![integer(), compare(p, GreaterEqual, &zero())]
      }
      Domain::Probability => {
        vec![between(zero(), LessEqual, p, LessEqual, one())]
      }
      Domain::PositiveProbability => {
        vec![between(zero(), Less, p, LessEqual, one())]
      }
      Domain::OpenUnit => vec![between(zero(), Less, p, Less, one())],
      Domain::Correlation => {
        vec![between(Expr::Integer(-1), Less, p, Less, one())]
      }
    }
  }
}

/// The domains of the parameters of the distributions whose parameters are
/// scalars restricted independently of each other.
fn scalar_domains(name: &str, arity: usize) -> Option<&'static [Domain]> {
  use Domain::{
    Correlation, NonNegative, NonNegativeInteger, OpenUnit, Positive,
    PositiveInteger, PositiveProbability, Probability, Real,
  };
  Some(match (name, arity) {
    (
      "CauchyDistribution"
      | "ExtremeValueDistribution"
      | "GumbelDistribution"
      | "LandauDistribution"
      | "LaplaceDistribution"
      | "LevyDistribution"
      | "LogisticDistribution"
      | "LogNormalDistribution"
      | "MoyalDistribution"
      | "NormalDistribution"
      | "SechDistribution"
      | "SuzukiDistribution"
      | "WignerSemicircleDistribution",
      2,
    ) => &[Real, Positive],
    (
      "BetaDistribution"
      | "BetaPrimeDistribution"
      | "BirnbaumSaundersDistribution"
      | "FisherZDistribution"
      | "FRatioDistribution"
      | "FrechetDistribution"
      | "GammaDistribution"
      | "GompertzMakehamDistribution"
      | "InverseChiSquareDistribution"
      | "InverseGammaDistribution"
      | "InverseGaussianDistribution"
      | "KDistribution"
      | "KumaraswamyDistribution"
      | "LogLogisticDistribution"
      | "NakagamiDistribution"
      | "ParetoDistribution"
      | "PowerDistribution"
      | "SkellamDistribution"
      | "WaringYuleDistribution"
      | "WeibullDistribution"
      | "HotellingTSquareDistribution",
      2,
    ) => &[Positive, Positive],
    (
      "BetaPrimeDistribution"
      | "DagumDistribution"
      | "SinghMaddalaDistribution",
      3,
    ) => &[Positive, Positive, Positive],
    ("BetaPrimeDistribution", 4) => &[Positive, Positive, Positive, Positive],
    (
      "ChiDistribution"
      | "ChiSquareDistribution"
      | "ExponentialDistribution"
      | "HalfNormalDistribution"
      | "InverseChiSquareDistribution"
      | "LindleyDistribution"
      | "MaxwellDistribution"
      | "PoissonDistribution"
      | "RayleighDistribution"
      | "StudentTDistribution"
      | "WaringYuleDistribution"
      | "WignerSemicircleDistribution"
      | "ZipfDistribution",
      1,
    ) => &[Positive],
    ("BernoulliDistribution", 1) => &[Probability],
    ("GeometricDistribution", 1) => &[PositiveProbability],
    ("LogSeriesDistribution", 1) => &[OpenUnit],
    ("BatesDistribution" | "UniformSumDistribution", 1) => &[PositiveInteger],
    ("TukeyLambdaDistribution", 1) => &[Real],
    ("TukeyLambdaDistribution", 3) => &[Real, Real, Positive],
    ("BinomialDistribution", 2) => &[NonNegativeInteger, Probability],
    ("NegativeBinomialDistribution", 2) => &[Positive, PositiveProbability],
    ("PascalDistribution", 2) => &[PositiveInteger, PositiveProbability],
    ("PolyaAeppliDistribution", 2) => &[Positive, OpenUnit],
    ("ZipfDistribution", 2) => &[PositiveInteger, Positive],
    ("BorelTannerDistribution", 2) => &[OpenUnit, PositiveInteger],
    ("BetaBinomialDistribution" | "BetaNegativeBinomialDistribution", 3) => {
      &[Positive, Positive, PositiveInteger]
    }
    ("BeckmannDistribution", 4) => &[Real, Real, Positive, Positive],
    ("BeckmannDistribution", 5) => {
      &[Real, Real, Positive, Positive, Correlation]
    }
    ("BinormalDistribution", 1) => &[Correlation],
    ("BeniniDistribution", 3) => &[NonNegative, NonNegative, Positive],
    ("BenktanderWeibullDistribution", 2) => &[Positive, PositiveProbability],
    ("ErlangDistribution", 2) => &[PositiveInteger, Positive],
    ("ExpGammaDistribution" | "LogGammaDistribution", 3) => {
      &[Positive, Positive, Real]
    }
    ("ExponentialPowerDistribution", 3) => &[Positive, Real, Positive],
    (
      "FrechetDistribution" | "ParetoDistribution" | "WeibullDistribution",
      3,
    ) => &[Positive, Positive, Real],
    (
      "GammaDistribution" | "InverseGammaDistribution" | "ParetoDistribution",
      4,
    ) => &[Positive, Positive, Positive, Real],
    ("GompertzMakehamDistribution", 4) => {
      &[Positive, Positive, NonNegative, NonNegative]
    }
    ("HoytDistribution", 2) => &[PositiveProbability, Positive],
    ("InverseGaussianDistribution", 3) => &[Positive, Positive, Real],
    ("MaxStableDistribution" | "MinStableDistribution", 3) => {
      &[Real, Positive, Real]
    }
    ("NoncentralBetaDistribution" | "NoncentralFRatioDistribution", 3) => {
      &[Positive, Positive, NonNegative]
    }
    ("NoncentralFRatioDistribution", 4) => {
      &[Positive, Positive, NonNegative, NonNegative]
    }
    ("NoncentralChiSquareDistribution", 2) => &[Positive, NonNegative],
    ("NoncentralStudentTDistribution", 2) => &[Positive, Real],
    ("PoissonConsulDistribution", 2) => &[Positive, OpenUnit],
    ("RiceDistribution", 2) => &[NonNegative, Positive],
    ("RiceDistribution", 3) => &[Positive, NonNegative, Positive],
    ("SkewNormalDistribution", 3) => &[Real, Positive, Real],
    ("StudentTDistribution", 3) => &[Real, Positive, Positive],
    ("VonMisesDistribution", 2) => &[Real, NonNegative],
    ("WakebyDistribution", 5) => &[Positive, Real, Positive, Real, Real],
    _ => return None,
  })
}

/// The elements of a non-empty list parameter.
fn list_items(e: &Expr) -> Option<&[Expr]> {
  match e {
    Expr::List(items) if !items.is_empty() => Some(items),
    _ => None,
  }
}

/// The bounds of an interval parameter `{min, max}`.
fn interval(e: &Expr) -> Option<(&Expr, &Expr)> {
  match e {
    Expr::List(items) if items.len() == 2 => Some((&items[0], &items[1])),
    _ => None,
  }
}

/// `(min | max) ∈ domain` followed by their order.
fn interval_conditions(
  bounds: &Expr,
  domain: &str,
  op: ComparisonOp,
) -> Option<Vec<Expr>> {
  let (min, max) = interval(bounds)?;
  Some(vec![
    element(&[min.clone(), max.clone()], domain),
    compare(min, op, max),
  ])
}

/// The conditions of a parameter that is an interval, or a list with one
/// interval per dimension.
fn box_conditions(
  bounds: &Expr,
  domain: &str,
  op: ComparisonOp,
) -> Option<Vec<Expr>> {
  let items = list_items(bounds)?;
  if !items.iter().all(|i| matches!(i, Expr::List(_))) {
    return interval_conditions(bounds, domain, op);
  }
  let mut out = Vec::new();
  for item in items {
    out.extend(interval_conditions(item, domain, op)?);
  }
  Some(out)
}

/// `p > 0` (or another domain) for each element of a list parameter.
fn each(params: &[Expr], domain: Domain) -> Vec<Expr> {
  params.iter().flat_map(|p| domain.conditions(p)).collect()
}

/// `Σ` is a real symmetric positive definite matrix: by Sylvester's
/// criterion, its leading principal minors are positive.
fn covariance_conditions(sigma: &Expr) -> Option<Vec<Expr>> {
  let rows = list_items(sigma)?;
  let n = rows.len();
  let rows: Vec<&[Expr]> = rows
    .iter()
    .map(|r| list_items(r).filter(|r| r.len() == n))
    .collect::<Option<_>>()?;
  let mut out = Vec::new();
  let mut entries: Vec<Expr> = Vec::new();
  for entry in (0..n).flat_map(|i| &rows[i][i..]) {
    let text = expr_to_string(entry);
    if !entries.iter().any(|e| expr_to_string(e) == text) {
      entries.push(entry.clone());
    }
  }
  out.push(element(&entries, "Reals"));
  for i in 0..n {
    for j in i + 1..n {
      out.push(compare(&rows[i][j], ComparisonOp::Equal, &rows[j][i]));
    }
  }
  for k in 1..=n {
    let minor = Expr::List(
      rows[..k]
        .iter()
        .map(|r| Expr::List(r[..k].to_vec().into()))
        .collect(),
    );
    out.push(compare(
      &call1("Det", minor),
      ComparisonOp::Greater,
      &zero(),
    ));
  }
  Some(out)
}

/// The conditions of the distributions with list parameters or with
/// parameters that restrict each other.
fn structured_conditions(name: &str, args: &[Expr]) -> Option<Vec<Expr>> {
  use ComparisonOp::{Equal, Greater, GreaterEqual, Less, LessEqual};
  let mut out = Vec::new();
  match (name, args) {
    ("ArcSinDistribution", [bounds]) => {
      out.extend(interval_conditions(bounds, "Reals", Less)?);
    }
    ("UniformDistribution", [bounds]) => {
      out.extend(box_conditions(bounds, "Reals", Less)?);
    }
    ("DiscreteUniformDistribution", [bounds]) => {
      out.extend(box_conditions(bounds, "Integers", LessEqual)?);
    }
    ("BatesDistribution" | "UniformSumDistribution", [n, bounds]) => {
      out.extend(Domain::PositiveInteger.conditions(n));
      out.extend(interval_conditions(bounds, "Reals", Less)?);
    }
    ("TriangularDistribution", [bounds]) => {
      out.extend(interval_conditions(bounds, "Reals", Less)?);
    }
    (
      "TriangularDistribution" | "PERTDistribution",
      [bounds, mode, rest @ ..],
    ) if rest.is_empty() || (name == "PERTDistribution" && rest.len() == 1) => {
      let (min, max) = interval(bounds)?;
      out.push(element(&[min.clone(), max.clone()], "Reals"));
      out.push(between(min.clone(), Less, mode, Less, max.clone()));
      out.extend(each(rest, Domain::Positive));
    }
    ("BenfordDistribution", [base]) => {
      out.push(element(std::slice::from_ref(base), "Integers"));
      out.push(compare(base, GreaterEqual, &Expr::Integer(2)));
    }
    ("BenktanderGibratDistribution", [a, b]) => {
      out.extend(each(args, Domain::Positive));
      out.push(compare(
        &call("Times", vec![Expr::Integer(2), b.clone()]),
        LessEqual,
        &call(
          "Times",
          vec![a.clone(), call("Plus", vec![one(), a.clone()])],
        ),
      ));
    }
    ("BinormalDistribution", [first, rest @ ..]) if rest.len() <= 2 => {
      let rho = rest.last()?;
      let sigmas = if rest.len() == 2 {
        let (m1, m2) = interval(first)?;
        out.push(element(&[m1.clone(), m2.clone()], "Reals"));
        &rest[0]
      } else {
        first
      };
      interval(sigmas)?;
      out.extend(each(list_items(sigmas)?, Domain::Positive));
      out.extend(Domain::Correlation.conditions(rho));
    }
    ("DavisDistribution", [b, n, mu]) => {
      out.extend(Domain::Positive.conditions(b));
      out.push(compare(n, Greater, &one()));
      out.extend(Domain::Real.conditions(mu));
    }
    ("DirichletDistribution", [alphas]) => {
      out.extend(each(list_items(alphas)?, Domain::Positive));
    }
    (
      "HypergeometricDistribution"
      | "FisherHypergeometricDistribution"
      | "WalleniusHypergeometricDistribution",
      [n, succ, tot, odds @ ..],
    ) if odds.len() == usize::from(name != "HypergeometricDistribution") => {
      out.push(element(&[n.clone(), succ.clone(), tot.clone()], "Integers"));
      out.push(between(zero(), Less, n, LessEqual, tot.clone()));
      out.push(between(zero(), LessEqual, succ, LessEqual, tot.clone()));
      out.extend(each(odds, Domain::Positive));
    }
    ("HyperbolicDistribution", [params @ .., alpha, beta, delta, mu])
      if params.len() <= 1 =>
    {
      out.extend(each(params, Domain::Real));
      out.push(element(std::slice::from_ref(beta), "Reals"));
      out.push(compare(&call1("Abs", beta.clone()), Less, alpha));
      out.extend(Domain::Positive.conditions(delta));
      out.extend(Domain::Real.conditions(mu));
    }
    ("VarianceGammaDistribution", [lambda, alpha, beta, mu]) => {
      out.extend(Domain::Positive.conditions(lambda));
      out.extend(Domain::Positive.conditions(alpha));
      out.push(element(std::slice::from_ref(beta), "Reals"));
      out.push(compare(&call1("Abs", beta.clone()), Less, alpha));
      out.extend(Domain::Real.conditions(mu));
    }
    (
      "JohnsonDistribution",
      [Expr::String(family), gamma, delta, mu, sigma],
    ) if matches!(family.as_str(), "SB" | "SL" | "SN" | "SU") => {
      out.extend(Domain::Real.conditions(gamma));
      out.extend(Domain::Positive.conditions(delta));
      out.extend(Domain::Real.conditions(mu));
      out.extend(Domain::Positive.conditions(sigma));
    }
    ("MultinomialDistribution", [n, probs]) => {
      let probs = list_items(probs)?;
      out.extend(Domain::NonNegativeInteger.conditions(n));
      out.extend(each(probs, Domain::NonNegative));
      out.push(compare(&call("Plus", probs.to_vec()), Equal, &one()));
    }
    ("NegativeMultinomialDistribution", [n, probs]) => {
      let probs = list_items(probs)?;
      out.extend(Domain::Positive.conditions(n));
      out.extend(each(probs, Domain::NonNegative));
      out.push(compare(&call("Plus", probs.to_vec()), Less, &one()));
    }
    ("MultivariateHypergeometricDistribution", [n, counts]) => {
      let counts = list_items(counts)?;
      out.extend(Domain::PositiveInteger.conditions(n));
      out.push(element(counts, "Integers"));
      out.extend(each(counts, Domain::NonNegative));
      out.push(compare(&call("Plus", counts.to_vec()), GreaterEqual, n));
    }
    ("MultivariatePoissonDistribution", [mu0, mus]) => {
      out.extend(Domain::Positive.conditions(mu0));
      out.extend(each(list_items(mus)?, Domain::Positive));
    }
    ("MultinormalDistribution", [sigma]) => {
      out.extend(covariance_conditions(sigma)?);
    }
    ("MultinormalDistribution", [mu, sigma]) => {
      let mu = list_items(mu)?;
      if list_items(sigma)?.len() != mu.len() {
        return None;
      }
      out.push(element(mu, "Reals"));
      out.extend(covariance_conditions(sigma)?);
    }
    ("MultivariateTDistribution", [sigma, nu]) => {
      out.extend(covariance_conditions(sigma)?);
      out.extend(Domain::Positive.conditions(nu));
    }
    ("MultivariateTDistribution", [mu, sigma, nu]) => {
      let mu = list_items(mu)?;
      if list_items(sigma)?.len() != mu.len() {
        return None;
      }
      out.push(element(mu, "Reals"));
      out.extend(covariance_conditions(sigma)?);
      out.extend(Domain::Positive.conditions(nu));
    }
    ("StableDistribution", [kind, alpha, beta, mu, sigma]) => {
      out.push(call(
        "Or",
        vec![compare(kind, Equal, &zero()), compare(kind, Equal, &one())],
      ));
      out.push(between(zero(), Less, alpha, LessEqual, Expr::Integer(2)));
      out.push(between(
        Expr::Integer(-1),
        LessEqual,
        beta,
        LessEqual,
        one(),
      ));
      out.extend(Domain::Real.conditions(mu));
      out.extend(Domain::Positive.conditions(sigma));
    }
    ("TsallisQGaussianDistribution", [mu, beta, q]) => {
      out.extend(Domain::Real.conditions(mu));
      out.extend(Domain::Positive.conditions(beta));
      out.push(compare(q, Less, &Expr::Integer(3)));
    }
    _ => return None,
  }
  Some(out)
}

/// The conditions `DistributionParameterAssumptions[name[args…]]` joins,
/// parameter by parameter. `None` for a distribution, or a form of one,
/// whose conditions are not known.
pub(crate) fn distribution_parameter_conditions(
  name: &str,
  args: &[Expr],
) -> Option<Vec<Expr>> {
  // `TukeyLambdaDistribution[{λ1, λ2}, μ, {σ1, σ2}]` has a pair of shapes and
  // a pair of scales, each restricted like the single one.
  if name == "TukeyLambdaDistribution"
    && let [Expr::List(shapes), mu, Expr::List(scales)] = args
    && shapes.len() == 2
    && scales.len() == 2
  {
    let mut out = vec![element(shapes, "Reals")];
    out.extend(Domain::Real.conditions(mu));
    out.extend(each(scales, Domain::Positive));
    return Some(out);
  }
  if let Some(domains) = scalar_domains(name, args.len())
    && !args.iter().any(|a| matches!(a, Expr::List(_)))
  {
    return Some(
      domains
        .iter()
        .zip(args)
        .flat_map(|(domain, p)| domain.conditions(p))
        .collect(),
    );
  }
  structured_conditions(name, args)
}
