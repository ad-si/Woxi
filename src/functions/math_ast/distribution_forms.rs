//! Closed forms of properties of distributions, written as templates.
//!
//! The parameters stand as `par1$`, `par2$`, … in the order in which they are
//! written, bounds in a list counting separately; the point is `var$`.

use crate::functions::primitive_rules::form;
use crate::syntax::Expr;

struct Forms {
  name: &'static str,
  /// The type of a `JohnsonDistribution`, empty for any other.
  kind: &'static str,
  parameters: usize,
  skewness: Option<&'static str>,
  kurtosis: Option<&'static str>,
  second_moment: Option<&'static str>,
  third_moment: Option<&'static str>,
  fourth_moment: Option<&'static str>,
  hazard: Option<&'static str>,
}

pub(crate) enum Property<'a> {
  Skewness,
  Kurtosis,
  SecondCentralMoment,
  ThirdCentralMoment,
  FourthCentralMoment,
  Hazard(&'a Expr),
}

const FORMS: &[Forms] = &[
  Forms {
    name: "DagumDistribution",
    kind: "",
    parameters: 3,
    skewness: None,
    kurtosis: None,
    second_moment: None,
    third_moment: None,
    fourth_moment: None,
    hazard: Some(
      "Piecewise[{{(par2$*par1$)/((-1 + (1 + (par3$/var$)^par2$)^par1$)*var$*(1 + (var$/par3$)^par2$)), var$ > 0}}, 0]",
    ),
  },
  Forms {
    name: "SinghMaddalaDistribution",
    kind: "",
    parameters: 3,
    skewness: None,
    kurtosis: None,
    second_moment: None,
    third_moment: None,
    fourth_moment: None,
    hazard: Some(
      "Piecewise[{{(par2$*par1$*(var$/par3$)^(-1 + par2$))/(par3$*(1 + (var$/par3$)^par2$)), var$ > 0}}, 0]",
    ),
  },
  Forms {
    name: "GompertzMakehamDistribution",
    kind: "",
    parameters: 4,
    skewness: None,
    kurtosis: None,
    second_moment: None,
    third_moment: None,
    fourth_moment: None,
    hazard: Some(
      "Piecewise[{{E^(par1$*var$)*par2$*par1$ + par2$*par1$*par3$ + 2*par4$*par2$*par1$^2*var$, var$ >= 0}}, 0]",
    ),
  },
  Forms {
    name: "ExtremeValueDistribution",
    kind: "",
    parameters: 2,
    skewness: Some("(12*Sqrt[6]*Zeta[3])/Pi^3"),
    kurtosis: Some("27/5"),
    second_moment: Some("(par2$^2*Pi^2)/6"),
    third_moment: Some("-(par2$^3*PolyGamma[2, 1])"),
    fourth_moment: Some("(3*par2$^4*Pi^4)/20"),
    hazard: Some(
      "E^((par1$ - var$)/par2$)/(par2$*(-1 + E^E^((par1$ - var$)/par2$)))",
    ),
  },
  Forms {
    name: "GumbelDistribution",
    kind: "",
    parameters: 2,
    skewness: Some("(-12*Sqrt[6]*Zeta[3])/Pi^3"),
    kurtosis: Some("27/5"),
    second_moment: Some("(par2$^2*Pi^2)/6"),
    third_moment: Some("par2$^3*PolyGamma[2, 1]"),
    fourth_moment: Some("(3*par2$^4*Pi^4)/20"),
    hazard: None,
  },
  Forms {
    name: "StudentTDistribution",
    kind: "",
    parameters: 1,
    skewness: Some("Piecewise[{{0, par1$ > 3}}, Indeterminate]"),
    kurtosis: Some(
      "Piecewise[{{3 + 6/(-4 + par1$), par1$ > 4}}, Indeterminate]",
    ),
    second_moment: Some(
      "Piecewise[{{par1$/(2*(-1 + par1$/2)), 2 < par1$}}, Indeterminate]",
    ),
    third_moment: Some("Piecewise[{{0, 3 < par1$}}, Indeterminate]"),
    fourth_moment: Some(
      "Piecewise[{{(3*par1$^2)/(4*(-2 + par1$/2)*(-1 + par1$/2)), 4 < par1$}}, Indeterminate]",
    ),
    hazard: Some(
      "Piecewise[{{(2*(par1$/(par1$ + var$^2))^((1 + par1$)/2))/(Sqrt[par1$]*Beta[par1$/2, 1/2]*BetaRegularized[par1$/(par1$ + var$^2), par1$/2, 1/2]), var$ >= 0}}, (2*(par1$/(par1$ + var$^2))^((1 + par1$)/2))/(Sqrt[par1$]*Beta[par1$/2, 1/2]*(1 + BetaRegularized[var$^2/(par1$ + var$^2), 1/2, par1$/2]))]",
    ),
  },
  Forms {
    name: "StudentTDistribution",
    kind: "",
    parameters: 3,
    skewness: Some("Piecewise[{{0, par3$ > 3}}, Indeterminate]"),
    kurtosis: Some(
      "Piecewise[{{(3*(-2 + par3$))/(-4 + par3$), par3$ > 4}}, Indeterminate]",
    ),
    second_moment: Some(
      "Piecewise[{{(par3$*par2$^2)/(2*(-1 + par3$/2)), 2 < par3$}}, Indeterminate]",
    ),
    third_moment: Some("Piecewise[{{0, 3 < par3$}}, Indeterminate]"),
    fourth_moment: Some(
      "Piecewise[{{(3*par3$^2*par2$^4)/(4*(-2 + par3$/2)*(-1 + par3$/2)), 4 < par3$}}, Indeterminate]",
    ),
    hazard: Some(
      "Piecewise[{{(2*(par3$/(par3$ + (-par1$ + var$)^2/par2$^2))^((1 + par3$)/2))/(Sqrt[par3$]*par2$*Beta[par3$/2, 1/2]*BetaRegularized[(par3$*par2$^2)/(par3$*par2$^2 + (par1$ - var$)^2), par3$/2, 1/2]), par1$ - var$ <= 0}}, (2*(par3$/(par3$ + (-par1$ + var$)^2/par2$^2))^((1 + par3$)/2))/(Sqrt[par3$]*par2$*Beta[par3$/2, 1/2]*(1 + BetaRegularized[(par1$ - var$)^2/(par3$*par2$^2 + (par1$ - var$)^2), 1/2, par3$/2]))]",
    ),
  },
  Forms {
    name: "UniformDistribution",
    kind: "",
    parameters: 2,
    skewness: None,
    kurtosis: None,
    second_moment: None,
    third_moment: None,
    fourth_moment: None,
    hazard: Some(
      "Piecewise[{{(par2$ - var$)^(-1), Inequality[par1$, LessEqual, var$, Less, par2$]}, {Infinity, var$ == par2$}}, 0]",
    ),
  },
  Forms {
    name: "BeniniDistribution",
    kind: "",
    parameters: 3,
    skewness: Some(
      "(-2*par3$*(-6*par2$*E^((-3 + par1$)^2/(4*par2$))*Erfc[(-3 + par1$)/(2*Sqrt[par2$])] + 12*par2$*E^((-2 + par1$)^2/(4*par2$))*Erfc[(-2 + par1$)/(2*Sqrt[par2$])] - 6*par2$*E^((-1 + par1$)^2/(4*par2$))*Erfc[(-1 + par1$)/(2*Sqrt[par2$])] + 6*Sqrt[par2$]*E^((-2 + par1$)^2/(4*par2$) + (-1 + par1$)^2/(4*par2$))*Sqrt[Pi]*Erfc[(-2 + par1$)/(2*Sqrt[par2$])]*Erfc[(-1 + par1$)/(2*Sqrt[par2$])] - 6*Sqrt[par2$]*E^((-1 + par1$)^2/(2*par2$))*Sqrt[Pi]*Erfc[(-1 + par1$)/(2*Sqrt[par2$])]^2 - E^((3*(-1 + par1$)^2)/(4*par2$))*Pi*Erfc[(-1 + par1$)/(2*Sqrt[par2$])]^3))/(Sqrt[par2$]*Pi^(1/4)*(4*Sqrt[par2$]*E^((-2 + par1$)^2/(4*par2$))*Erfc[(-2 + par1$)/(2*Sqrt[par2$])] - 4*Sqrt[par2$]*E^((-1 + par1$)^2/(4*par2$))*Erfc[(-1 + par1$)/(2*Sqrt[par2$])] - E^((-1 + par1$)^2/(2*par2$))*Sqrt[Pi]*Erfc[(-1 + par1$)/(2*Sqrt[par2$])]^2)*Sqrt[(par3$^2*(4*Sqrt[par2$]*E^((-2 + par1$)^2/(4*par2$))*Erfc[(-2 + par1$)/(2*Sqrt[par2$])] - 4*Sqrt[par2$]*E^((-1 + par1$)^2/(4*par2$))*Erfc[(-1 + par1$)/(2*Sqrt[par2$])] - E^((-1 + par1$)^2/(2*par2$))*Sqrt[Pi]*Erfc[(-1 + par1$)/(2*Sqrt[par2$])]^2))/par2$])",
    ),
    kurtosis: Some(
      "(32*par2$^(3/2)*E^((-4 + par1$)^2/(4*par2$))*Erfc[(-4 + par1$)/(2*Sqrt[par2$])] + (24*Sqrt[par2$]*E^((4 + par1$^2)/(4*par2$))*Erfc[(-2 + par1$)/(2*Sqrt[par2$])]*(2*Sqrt[par2$]*E^(par1$/(2*par2$)) + E^((1 + par1$^2)/(4*par2$))*Sqrt[Pi]*Erfc[(-1 + par1$)/(2*Sqrt[par2$])])^2 - 48*par2$*E^(9/(4*par2$))*Erfc[(-3 + par1$)/(2*Sqrt[par2$])]*(2*Sqrt[par2$]*E^((par1$*(2 + par1$))/(4*par2$)) + E^((1 + 2*par1$^2)/(4*par2$))*Sqrt[Pi]*Erfc[(-1 + par1$)/(2*Sqrt[par2$])]) - Erfc[(-1 + par1$)/(2*Sqrt[par2$])]*(32*par2$^(3/2)*E^((1 + par1$*(6 + par1$))/(4*par2$)) + 3*E^((1 + par1$^2)/(2*par2$))*Sqrt[Pi]*Erfc[(-1 + par1$)/(2*Sqrt[par2$])]*(4*Sqrt[par2$]*E^(par1$/(2*par2$)) + E^((1 + par1$^2)/(4*par2$))*Sqrt[Pi]*Erfc[(-1 + par1$)/(2*Sqrt[par2$])])^2))/E^((2*par1$)/par2$))/(Sqrt[Pi]*(-4*Sqrt[par2$]*E^((-2 + par1$)^2/(4*par2$))*Erfc[(-2 + par1$)/(2*Sqrt[par2$])] + E^((-1 + par1$)^2/(4*par2$))*Erfc[(-1 + par1$)/(2*Sqrt[par2$])]*(4*Sqrt[par2$] + E^((-1 + par1$)^2/(4*par2$))*Sqrt[Pi]*Erfc[(-1 + par1$)/(2*Sqrt[par2$])]))^2)",
    ),
    second_moment: Some(
      "-1/4*(par3$^2*(4*Sqrt[par2$]*E^((-1 + par1$)^2/(4*par2$))*Sqrt[Pi]*Erfc[(-1 + par1$)/(2*Sqrt[par2$])] + E^((-1 + par1$)^2/(2*par2$))*Pi*Erfc[(-1 + par1$)/(2*Sqrt[par2$])]^2 - 8*Sqrt[par2$]*HermiteH[-1, (-2 + par1$)/(2*Sqrt[par2$])]))/par2$",
    ),
    third_moment: Some(
      "(par3$^3*(6*par2$*E^((-1 + par1$)^2/(4*par2$))*Sqrt[Pi]*Erfc[(-1 + par1$)/(2*Sqrt[par2$])] + 6*Sqrt[par2$]*E^((-1 + par1$)^2/(2*par2$))*Pi*Erfc[(-1 + par1$)/(2*Sqrt[par2$])]^2 + E^((3*(-1 + par1$)^2)/(4*par2$))*Pi^(3/2)*Erfc[(-1 + par1$)/(2*Sqrt[par2$])]^3 + 12*par2$*HermiteH[-1, (-3 + par1$)/(2*Sqrt[par2$])] - 24*par2$*HermiteH[-1, (-2 + par1$)/(2*Sqrt[par2$])] - 12*Sqrt[par2$]*E^((-1 + par1$)^2/(4*par2$))*Sqrt[Pi]*Erfc[(-1 + par1$)/(2*Sqrt[par2$])]*HermiteH[-1, (-2 + par1$)/(2*Sqrt[par2$])]))/(4*par2$^(3/2))",
    ),
    fourth_moment: Some(
      "-1/16*(par3$^4*(32*par2$^(3/2)*E^((-1 + par1$)^2/(4*par2$))*Sqrt[Pi]*Erfc[(-1 + par1$)/(2*Sqrt[par2$])] + 48*par2$*E^((-1 + par1$)^2/(2*par2$))*Pi*Erfc[(-1 + par1$)/(2*Sqrt[par2$])]^2 + 24*Sqrt[par2$]*E^((3*(-1 + par1$)^2)/(4*par2$))*Pi^(3/2)*Erfc[(-1 + par1$)/(2*Sqrt[par2$])]^3 + 3*E^((-1 + par1$)^2/par2$)*Pi^2*Erfc[(-1 + par1$)/(2*Sqrt[par2$])]^4 - 64*par2$^(3/2)*HermiteH[-1, (-4 + par1$)/(2*Sqrt[par2$])] + 192*par2$^(3/2)*HermiteH[-1, (-3 + par1$)/(2*Sqrt[par2$])] + 96*par2$*E^((-1 + par1$)^2/(4*par2$))*Sqrt[Pi]*Erfc[(-1 + par1$)/(2*Sqrt[par2$])]*HermiteH[-1, (-3 + par1$)/(2*Sqrt[par2$])] - 192*par2$^(3/2)*HermiteH[-1, (-2 + par1$)/(2*Sqrt[par2$])] - 192*par2$*E^((-1 + par1$)^2/(4*par2$))*Sqrt[Pi]*Erfc[(-1 + par1$)/(2*Sqrt[par2$])]*HermiteH[-1, (-2 + par1$)/(2*Sqrt[par2$])] - 48*Sqrt[par2$]*E^((-1 + par1$)^2/(2*par2$))*Pi*Erfc[(-1 + par1$)/(2*Sqrt[par2$])]^2*HermiteH[-1, (-2 + par1$)/(2*Sqrt[par2$])]))/par2$^2",
    ),
    hazard: Some(
      "Piecewise[{{(par1$ + 2*par2$*Log[var$/par3$])/var$, var$ >= par3$}}, 0]",
    ),
  },
  Forms {
    name: "GammaDistribution",
    kind: "",
    parameters: 2,
    skewness: None,
    kurtosis: None,
    second_moment: Some("par1$*par2$^2"),
    third_moment: Some("2*par1$*par2$^3"),
    fourth_moment: Some("3*par1$*(2 + par1$)*par2$^4"),
    hazard: Some(
      "Piecewise[{{(var$/par2$)^(-1 + par1$)/(par2$*E^(var$/par2$)*Gamma[par1$, var$/par2$]), var$ > 0}}, 0]",
    ),
  },
  Forms {
    name: "WeibullDistribution",
    kind: "",
    parameters: 2,
    skewness: Some(
      "(2*Gamma[1 + par1$^(-1)]^3 - 3*Gamma[1 + par1$^(-1)]*Gamma[1 + 2/par1$] + Gamma[1 + 3/par1$])/(-Gamma[1 + par1$^(-1)]^2 + Gamma[1 + 2/par1$])^(3/2)",
    ),
    kurtosis: Some(
      "(-3*Gamma[1 + par1$^(-1)]^4 + 6*Gamma[1 + par1$^(-1)]^2*Gamma[1 + 2/par1$] - 4*Gamma[1 + par1$^(-1)]*Gamma[1 + 3/par1$] + Gamma[1 + 4/par1$])/(-Gamma[1 + par1$^(-1)]^2 + Gamma[1 + 2/par1$])^2",
    ),
    second_moment: None,
    third_moment: None,
    fourth_moment: None,
    hazard: None,
  },
  Forms {
    name: "BetaDistribution",
    kind: "",
    parameters: 2,
    skewness: Some(
      "(2*(-par1$ + par2$)*Sqrt[1 + par1$ + par2$])/(Sqrt[par1$]*Sqrt[par2$]*(2 + par1$ + par2$))",
    ),
    kurtosis: Some(
      "(3*(1 + par1$ + par2$)*(par1$*par2$*(-6 + par1$ + par2$) + 2*(par1$ + par2$)^2))/(par1$*par2$*(2 + par1$ + par2$)*(3 + par1$ + par2$))",
    ),
    second_moment: Some(
      "(par1$*par2$)/((par1$ + par2$)^2*(1 + par1$ + par2$))",
    ),
    third_moment: Some(
      "(-2*par1$*(par1$*par2$ - par2$^2))/((par1$ + par2$)^3*(1 + par1$ + par2$)*(2 + par1$ + par2$))",
    ),
    fourth_moment: Some(
      "(3*par1$*(2*par1$^2*par2$ - 2*par1$*par2$^2 + par1$^2*par2$^2 + 2*par2$^3 + par1$*par2$^3))/((par1$ + par2$)^4*(1 + par1$ + par2$)*(2 + par1$ + par2$)*(3 + par1$ + par2$))",
    ),
    hazard: Some(
      "Piecewise[{{((1 - var$)^(-1 + par2$)*var$^(-1 + par1$))/Beta[var$, 1, par1$, par2$], 0 < var$ < 1}}, 0]",
    ),
  },
  Forms {
    name: "LogNormalDistribution",
    kind: "",
    parameters: 2,
    skewness: Some("Sqrt[-1 + E^par2$^2]*(2 + E^par2$^2)"),
    kurtosis: Some("-3 + 3*E^(2*par2$^2) + 2*E^(3*par2$^2) + E^(4*par2$^2)"),
    second_moment: Some("-E^(2*par1$ + par2$^2) + E^(2*par1$ + 2*par2$^2)"),
    third_moment: Some(
      "2*E^(3*par1$ + (3*par2$^2)/2) - 3*E^(3*par1$ + (5*par2$^2)/2) + E^(3*par1$ + (9*par2$^2)/2)",
    ),
    fourth_moment: Some(
      "-3*E^(4*par1$ + 2*par2$^2) + 6*E^(4*par1$ + 3*par2$^2) - 4*E^(4*par1$ + 5*par2$^2) + E^(4*par1$ + 8*par2$^2)",
    ),
    hazard: Some(
      "Piecewise[{{Sqrt[2/Pi]/(E^((par1$ - Log[var$])^2/(2*par2$^2))*par2$*var$*Erfc[-((par1$ - Log[var$])/(Sqrt[2]*par2$))]), var$ > 0}}, 0]",
    ),
  },
  Forms {
    name: "LaplaceDistribution",
    kind: "",
    parameters: 2,
    skewness: None,
    kurtosis: None,
    second_moment: None,
    third_moment: None,
    fourth_moment: None,
    hazard: Some(
      "Piecewise[{{par2$^(-1), var$ >= par1$}}, 1/((-1 + 2*E^((par1$ - var$)/par2$))*par2$)]",
    ),
  },
  Forms {
    name: "ChiSquareDistribution",
    kind: "",
    parameters: 1,
    skewness: Some("2*Sqrt[2]*Sqrt[par1$^(-1)]"),
    kurtosis: Some("3 + 12/par1$"),
    second_moment: Some("2*par1$"),
    third_moment: Some("8*par1$"),
    fourth_moment: Some("12*(4*par1$ + par1$^2)"),
    hazard: Some(
      "Piecewise[{{var$^(-1 + par1$/2)/(2^(par1$/2)*E^(var$/2)*Gamma[par1$/2, var$/2]), var$ > 0}}, 0]",
    ),
  },
  Forms {
    name: "ChiDistribution",
    kind: "",
    parameters: 1,
    skewness: Some(
      "(Sqrt[2]*Gamma[(1 + par1$)/2]*(Gamma[par1$/2]^2 - 2*par1$*Gamma[par1$/2]^2 + 4*Gamma[(1 + par1$)/2]^2))/(par1$*Gamma[par1$/2]^2 - 2*Gamma[(1 + par1$)/2]^2)^(3/2)",
    ),
    kurtosis: Some(
      "(par1$*(2 + par1$)*Gamma[par1$/2]^4 + 4*(-2 + par1$)*Gamma[par1$/2]^2*Gamma[(1 + par1$)/2]^2 - 12*Gamma[(1 + par1$)/2]^4)/(par1$*Gamma[par1$/2]^2 - 2*Gamma[(1 + par1$)/2]^2)^2",
    ),
    second_moment: Some(
      "(par1$*Gamma[par1$/2]^2 - 2*Gamma[(1 + par1$)/2]^2)/Gamma[par1$/2]^2",
    ),
    third_moment: Some(
      "-((Sqrt[2]*Gamma[(1 + par1$)/2]*(-Gamma[par1$/2]^2 + 2*par1$*Gamma[par1$/2]^2 - 4*Gamma[(1 + par1$)/2]^2))/Gamma[par1$/2]^3)",
    ),
    fourth_moment: Some(
      "(2*par1$*Gamma[par1$/2]^4 + par1$^2*Gamma[par1$/2]^4 - 8*Gamma[par1$/2]^2*Gamma[(1 + par1$)/2]^2 + 4*par1$*Gamma[par1$/2]^2*Gamma[(1 + par1$)/2]^2 - 12*Gamma[(1 + par1$)/2]^4)/Gamma[par1$/2]^4",
    ),
    hazard: Some(
      "Piecewise[{{(2^(1 - par1$/2)*var$^(-1 + par1$))/(E^(var$^2/2)*Gamma[par1$/2, var$^2/2]), var$ > 0}}, 0]",
    ),
  },
  Forms {
    name: "ParetoDistribution",
    kind: "",
    parameters: 2,
    skewness: Some(
      "Piecewise[{{(2*Sqrt[(-2 + par2$)/par2$]*(1 + par2$))/(-3 + par2$), par2$ > 3}}, Indeterminate]",
    ),
    kurtosis: Some(
      "Piecewise[{{(3*(-2 + par2$)*(2 + par2$ + 3*par2$^2))/((-4 + par2$)*(-3 + par2$)*par2$), par2$ > 4}}, Indeterminate]",
    ),
    second_moment: Some(
      "Piecewise[{{(par2$*par1$^2)/((1 - par2$)^2*(-2 + par2$)), 2 < par2$}}, Indeterminate]",
    ),
    third_moment: Some(
      "Piecewise[{{(-2*par2$*(1 + par2$)*par1$^3)/((1 - par2$)^3*(-3 + par2$)*(-2 + par2$)), 3 < par2$}}, Indeterminate]",
    ),
    fourth_moment: Some(
      "Piecewise[{{(3*par2$*(2 + par2$ + 3*par2$^2)*par1$^4)/((1 - par2$)^4*(-4 + par2$)*(-3 + par2$)*(-2 + par2$)), 4 < par2$}}, Indeterminate]",
    ),
    hazard: None,
  },
  Forms {
    name: "RayleighDistribution",
    kind: "",
    parameters: 1,
    skewness: Some("((-3 + Pi)*Sqrt[Pi/2])/(2 - Pi/2)^(3/2)"),
    kurtosis: Some("(32 - 3*Pi^2)/(4 - Pi)^2"),
    second_moment: Some("2*par1$^2 - (Pi*par1$^2)/2"),
    third_moment: Some(
      "3*Sqrt[Pi/2]*par1$^3 + (Pi^(3/2)*par1$^3)/Sqrt[2] - 3*Sqrt[2*Pi]*par1$^3",
    ),
    fourth_moment: Some("8*par1$^4 - (3*Pi^2*par1$^4)/4"),
    hazard: None,
  },
  Forms {
    name: "MaxwellDistribution",
    kind: "",
    parameters: 1,
    skewness: Some("(2*Sqrt[2]*(16 - 5*Pi))/(-8 + 3*Pi)^(3/2)"),
    kurtosis: Some("(-192 + Pi*(16 + 15*Pi))/(8 - 3*Pi)^2"),
    second_moment: None,
    third_moment: None,
    fourth_moment: None,
    hazard: Some(
      "Piecewise[{{(2*var$^2)/(par1$^2*(2*var$ + E^(var$^2/(2*par1$^2))*Sqrt[2*Pi]*par1$*Erfc[var$/(Sqrt[2]*par1$)])), var$ > 0}}, 0]",
    ),
  },
  Forms {
    name: "HalfNormalDistribution",
    kind: "",
    parameters: 1,
    skewness: Some("(Sqrt[2]*(4 - Pi))/(-2 + Pi)^(3/2)"),
    kurtosis: Some("(-12 - 4*Pi + 3*Pi^2)/(-2 + Pi)^2"),
    second_moment: Some("(-1 + Pi/2)/par1$^2"),
    third_moment: Some("(2 - Pi/2)/par1$^3"),
    fourth_moment: Some("(-3 - Pi + (3*Pi^2)/4)/par1$^4"),
    hazard: Some(
      "Piecewise[{{(2*par1$)/(E^((par1$^2*var$^2)/Pi)*Pi*Erfc[(par1$*var$)/Sqrt[Pi]]), var$ > 0}}, 0]",
    ),
  },
  Forms {
    name: "InverseGammaDistribution",
    kind: "",
    parameters: 2,
    skewness: Some(
      "Piecewise[{{(4*Sqrt[-2 + par1$])/(-3 + par1$), par1$ > 3}}, Indeterminate]",
    ),
    kurtosis: Some(
      "Piecewise[{{(3*(-2 + par1$)*(5 + par1$))/(12 - 7*par1$ + par1$^2), par1$ > 4}}, Indeterminate]",
    ),
    second_moment: Some(
      "Piecewise[{{((-1 + (1 - par1$)/(2 - par1$))*par2$^2)/(1 - par1$)^2, 2 < par1$}}, Indeterminate]",
    ),
    third_moment: Some(
      "Piecewise[{{((-2 + (3*(1 - par1$))/(2 - par1$) - (1 - par1$)^2/((2 - par1$)*(3 - par1$)))*par2$^3)/(1 - par1$)^3, 3 < par1$}}, Indeterminate]",
    ),
    fourth_moment: Some(
      "Piecewise[{{((-3 + (6*(1 - par1$))/(2 - par1$) - (4*(1 - par1$)^2)/((2 - par1$)*(3 - par1$)) + (1 - par1$)^3/((2 - par1$)*(3 - par1$)*(4 - par1$)))*par2$^4)/(1 - par1$)^4, 4 < par1$}}, Indeterminate]",
    ),
    hazard: Some(
      "Piecewise[{{(par2$/var$)^par1$/(E^(par2$/var$)*var$*Gamma[par1$, 0, par2$/var$]), var$ > 0}}, 0]",
    ),
  },
  Forms {
    name: "InverseGaussianDistribution",
    kind: "",
    parameters: 2,
    skewness: Some("3*Sqrt[par1$/par2$]"),
    kurtosis: Some("3 + (15*par1$)/par2$"),
    second_moment: Some("par1$^3/par2$"),
    third_moment: Some("(3*par1$^5)/par2$^2"),
    fourth_moment: Some("(3*par1$^6)/par2$^2 + (15*par1$^7)/par2$^3"),
    hazard: Some(
      "Piecewise[{{0, var$ <= 0}}, Sqrt[par2$/var$^3]/(E^((par2$*(-par1$ + var$)^2)/(2*par1$^2*var$))*Sqrt[2*Pi]*(Erfc[(Sqrt[par2$/var$]*(-par1$ + var$))/(Sqrt[2]*par1$)]/2 - (E^((2*par2$)/par1$)*Erfc[(Sqrt[par2$/var$]*(par1$ + var$))/(Sqrt[2]*par1$)])/2))]",
    ),
  },
  Forms {
    name: "PoissonDistribution",
    kind: "",
    parameters: 1,
    skewness: None,
    kurtosis: None,
    second_moment: None,
    third_moment: None,
    fourth_moment: None,
    hazard: Some(
      "Piecewise[{{par1$^var$/(E^par1$*var$!*GammaRegularized[var$, 0, par1$]), var$ > 0}, {E^(-par1$), var$ == 0}}, 0]",
    ),
  },
  Forms {
    name: "BinomialDistribution",
    kind: "",
    parameters: 2,
    skewness: None,
    kurtosis: None,
    second_moment: Some(
      "-((1 - par1$)*par1$*par2$^2) + par1$^2*par2$^2 + par1$*par2$*(1 - 2*par1$*par2$)",
    ),
    third_moment: Some(
      "(1 - par1$)*(2 - par1$)*par1$*par2$^3 - par1$^3*par2$^3 - (1 - par1$)*par1$*par2$^2*(3 - 3*par1$*par2$) + par1$*par2$*(1 - 3*par1$*par2$ + 3*par1$^2*par2$^2)",
    ),
    fourth_moment: Some(
      "-((1 - par1$)*(2 - par1$)*(3 - par1$)*par1$*par2$^4) + par1$^4*par2$^4 + (1 - par1$)*(2 - par1$)*par1$*par2$^3*(6 - 4*par1$*par2$) - (1 - par1$)*par1$*par2$^2*(7 - 12*par1$*par2$ + 6*par1$^2*par2$^2) + par1$*par2$*(1 - 4*par1$*par2$ + 6*par1$^2*par2$^2 - 4*par1$^3*par2$^3)",
    ),
    hazard: Some(
      "Piecewise[{{(1 - par2$)^par1$, var$ == 0}, {((1 - par2$)^(par1$ - var$)*par2$^var$)/(var$*Beta[par2$, var$, 1 + par1$ - var$]), Inequality[0, Less, var$, LessEqual, par1$]}}, 0]",
    ),
  },
  Forms {
    name: "GeometricDistribution",
    kind: "",
    parameters: 1,
    skewness: None,
    kurtosis: None,
    second_moment: Some(
      "((1 - par1$^(-1))^2 + ((4 + par1$^(-2) - 4/par1$)*(1 - par1$) + (-3 - 2/par1$^2 + 6/par1$)*(1 - par1$)^2 + (1 + par1$^(-2) - 2/par1$)*(1 - par1$)^3)/par1$^3)*par1$",
    ),
    third_moment: Some(
      "((1 - par1$^(-1))^3 + ((8 - par1$^(-3) + 6/par1$^2 - 12/par1$)*(1 - par1$) + (-5 + 3/par1$^3 - 15/par1$^2 + 21/par1$)*(1 - par1$)^2 + (4 - 3/par1$^3 + 12/par1$^2 - 12/par1$)*(1 - par1$)^3 + (-1 + par1$^(-3) - 3/par1$^2 + 3/par1$)*(1 - par1$)^4)/par1$^4)*par1$",
    ),
    fourth_moment: Some(
      "((1 - par1$^(-1))^4 + ((16 + par1$^(-4) - 8/par1$^3 + 24/par1$^2 - 32/par1$)*(1 - par1$) + (1 - 4/par1$^4 + 28/par1$^3 - 66/par1$^2 + 52/par1$)*(1 - par1$)^2 + (11 + 6/par1$^4 - 36/par1$^3 + 66/par1$^2 - 36/par1$)*(1 - par1$)^3 + (-5 - 4/par1$^4 + 20/par1$^3 - 30/par1$^2 + 20/par1$)*(1 - par1$)^4 + (1 + par1$^(-4) - 4/par1$^3 + 6/par1$^2 - 4/par1$)*(1 - par1$)^5)/par1$^5)*par1$",
    ),
    hazard: None,
  },
  Forms {
    name: "NegativeBinomialDistribution",
    kind: "",
    parameters: 2,
    skewness: None,
    kurtosis: None,
    second_moment: Some(
      "(2*par1$*(1 - par2$)^2)/par2$^2 + ((-1 + par1$)*par1$*(1 - par2$)^2)/par2$^2 - (par1$^2*(1 - par2$)^2)/par2$^2 + (par1$*(1 - par2$))/par2$",
    ),
    third_moment: Some(
      "(6*par1$*(1 - par2$)^3)/par2$^3 + (6*(-1 + par1$)*par1$*(1 - par2$)^3)/par2$^3 + ((-2 + par1$)*(-1 + par1$)*par1$*(1 - par2$)^3)/par2$^3 + (2*par1$^3*(1 - par2$)^3)/par2$^3 + (6*par1$*(1 - par2$)^2)/par2$^2 + (3*(-1 + par1$)*par1$*(1 - par2$)^2)/par2$^2 + (par1$*(1 - par2$))/par2$ - (3*par1$*((2*par1$*(1 - par2$)^2)/par2$^2 + ((-1 + par1$)*par1$*(1 - par2$)^2)/par2$^2 + (par1$*(1 - par2$))/par2$)*(1 - par2$))/par2$",
    ),
    fourth_moment: Some(
      "(24*par1$*(1 - par2$)^4)/par2$^4 + (36*(-1 + par1$)*par1$*(1 - par2$)^4)/par2$^4 + (12*(-2 + par1$)*(-1 + par1$)*par1$*(1 - par2$)^4)/par2$^4 + ((-3 + par1$)*(-2 + par1$)*(-1 + par1$)*par1$*(1 - par2$)^4)/par2$^4 - (3*par1$^4*(1 - par2$)^4)/par2$^4 + (36*par1$*(1 - par2$)^3)/par2$^3 + (36*(-1 + par1$)*par1$*(1 - par2$)^3)/par2$^3 + (6*(-2 + par1$)*(-1 + par1$)*par1$*(1 - par2$)^3)/par2$^3 + (14*par1$*(1 - par2$)^2)/par2$^2 + (7*(-1 + par1$)*par1$*(1 - par2$)^2)/par2$^2 + (6*par1$^2*((2*par1$*(1 - par2$)^2)/par2$^2 + ((-1 + par1$)*par1$*(1 - par2$)^2)/par2$^2 + (par1$*(1 - par2$))/par2$)*(1 - par2$)^2)/par2$^2 + (par1$*(1 - par2$))/par2$ - (4*par1$*((6*par1$*(1 - par2$)^3)/par2$^3 + (6*(-1 + par1$)*par1$*(1 - par2$)^3)/par2$^3 + ((-2 + par1$)*(-1 + par1$)*par1$*(1 - par2$)^3)/par2$^3 + (6*par1$*(1 - par2$)^2)/par2$^2 + (3*(-1 + par1$)*par1$*(1 - par2$)^2)/par2$^2 + (par1$*(1 - par2$))/par2$)*(1 - par2$))/par2$",
    ),
    hazard: Some(
      "Piecewise[{{par2$^par1$, var$ == 0}, {((1 - par2$)^var$*par2$^par1$*Binomial[-1 + par1$ + var$, -1 + par1$])/BetaRegularized[par2$, 1, par1$, var$], var$ > 0}}, 0]",
    ),
  },
  Forms {
    name: "BernoulliDistribution",
    kind: "",
    parameters: 1,
    skewness: Some("(1 - 2*par1$)/Sqrt[(1 - par1$)*par1$]"),
    kurtosis: Some("3 + (1 - 6*(1 - par1$)*par1$)/((1 - par1$)*par1$)"),
    second_moment: Some("(1 - par1$)*par1$"),
    third_moment: Some("(1 - par1$)*par1$*((1 - par1$)^2 - par1$^2)"),
    fourth_moment: Some("(1 - par1$)*par1$*((1 - par1$)^3 + par1$^3)"),
    hazard: Some("Piecewise[{{1 - par1$, var$ == 0}, {1, var$ == 1}}, 0]"),
  },
  Forms {
    name: "DiscreteUniformDistribution",
    kind: "",
    parameters: 2,
    skewness: Some("0"),
    kurtosis: Some("(3*(3 - 4/(-1 + (1 - par1$ + par2$)^2)))/5"),
    second_moment: Some("((-par1$ + par2$)*(2 - par1$ + par2$))/12"),
    third_moment: Some("0"),
    fourth_moment: Some(
      "((-par1$ + par2$)*(2 - par1$ + par2$)*(-7 + 3*(1 - par1$ + par2$)^2))/240",
    ),
    hazard: Some(
      "Piecewise[{{(1 + par2$ - var$)^(-1), par1$ <= var$ <= par2$}}, 0]",
    ),
  },
  Forms {
    name: "FRatioDistribution",
    kind: "",
    parameters: 2,
    skewness: Some(
      "Piecewise[{{(2*Sqrt[2]*Sqrt[-4 + par2$]*(-2 + par2$ + 2*par1$))/((-6 + par2$)*Sqrt[par1$]*Sqrt[-2 + par2$ + par1$]), par2$ > 6}}, Indeterminate]",
    ),
    kurtosis: Some(
      "Piecewise[{{3 + (12*((-4 + par2$)*(-2 + par2$)^2 + (-22 + 5*par2$)*par1$*(-2 + par2$ + par1$)))/((-8 + par2$)*(-6 + par2$)*par1$*(-2 + par2$ + par1$)), par2$ > 8}}, Indeterminate]",
    ),
    second_moment: Some(
      "Piecewise[{{(2*par2$^2*(-2 + par2$ + par1$))/((2 - par2$)^2*(-4 + par2$)*par1$), 4 < par2$}}, Indeterminate]",
    ),
    third_moment: Some(
      "Piecewise[{{(-8*par2$^3*(4 - 4*par2$ + par2$^2 - 6*par1$ + 3*par2$*par1$ + 2*par1$^2))/((2 - par2$)^3*(-6 + par2$)*(-4 + par2$)*par1$^2), 6 < par2$}}, Indeterminate]",
    ),
    fourth_moment: Some(
      "Piecewise[{{(12*par2$^4*(-32 + 48*par2$ - 24*par2$^2 + 4*par2$^3 + 56*par1$ - 52*par2$*par1$ + 10*par2$^2*par1$ + par2$^3*par1$ - 40*par1$^2 + 16*par2$*par1$^2 + 2*par2$^2*par1$^2 + 10*par1$^3 + par2$*par1$^3))/((2 - par2$)^4*(-8 + par2$)*(-6 + par2$)*(-4 + par2$)*par1$^3), 8 < par2$}}, Indeterminate]",
    ),
    hazard: Some(
      "Piecewise[{{0, var$ <= 0}}, (par2$^(par2$/2)*par1$^(par1$/2)*var$^(-1 + par1$/2)*(par2$ + par1$*var$)^((-par2$ - par1$)/2))/(Beta[par1$/2, par2$/2]*BetaRegularized[par2$/(par2$ + par1$*var$), par2$/2, par1$/2])]",
    ),
  },
  Forms {
    name: "CauchyDistribution",
    kind: "",
    parameters: 2,
    skewness: None,
    kurtosis: None,
    second_moment: None,
    third_moment: None,
    fourth_moment: None,
    hazard: Some(
      "2/((par2$ + (-par1$ + var$)^2/par2$)*(Pi - 2*ArcTan[(-par1$ + var$)/par2$]))",
    ),
  },
  Forms {
    name: "TriangularDistribution",
    kind: "",
    parameters: 3,
    skewness: Some(
      "(Sqrt[2]*(2*par1$^3 - 3*par1$^2*par2$ - 3*par1$*par2$^2 + 2*par2$^3 - 3*par1$^2*par3$ + 12*par1$*par2$*par3$ - 3*par2$^2*par3$ - 3*par1$*par3$^2 - 3*par2$*par3$^2 + 2*par3$^3))/(5*(par1$^2 - par1$*par2$ + par2$^2 - par1$*par3$ - par2$*par3$ + par3$^2)^(3/2))",
    ),
    kurtosis: Some("12/5"),
    second_moment: Some(
      "((-par1$ - par2$ + 2*par3$)^2/9 + ((2*par1$ - par2$ - par3$)^2*((2*par1$ - par2$ - par3$)^2/9 - (-par1$ - par2$ + 2*par3$)^2/9))/(9*(-par1$ + par2$)*(-par1$ + par3$)) + ((-par1$ + 2*par2$ - par3$)^2*((-par1$ + 2*par2$ - par3$)^2/9 - (-par1$ - par2$ + 2*par3$)^2/9))/(9*(-par1$ + par2$)*(par2$ - par3$)))/6",
    ),
    third_moment: Some(
      "((-par1$ - par2$ + 2*par3$)^3/27 + ((2*par1$ - par2$ - par3$)^2*((2*par1$ - par2$ - par3$)^3/27 - (-par1$ - par2$ + 2*par3$)^3/27))/(9*(-par1$ + par2$)*(-par1$ + par3$)) + ((-par1$ + 2*par2$ - par3$)^2*((-par1$ + 2*par2$ - par3$)^3/27 - (-par1$ - par2$ + 2*par3$)^3/27))/(9*(-par1$ + par2$)*(par2$ - par3$)))/10",
    ),
    fourth_moment: Some(
      "((-par1$ - par2$ + 2*par3$)^4/81 + ((2*par1$ - par2$ - par3$)^2*((2*par1$ - par2$ - par3$)^4/81 - (-par1$ - par2$ + 2*par3$)^4/81))/(9*(-par1$ + par2$)*(-par1$ + par3$)) + ((-par1$ + 2*par2$ - par3$)^2*((-par1$ + 2*par2$ - par3$)^4/81 - (-par1$ - par2$ + 2*par3$)^4/81))/(9*(-par1$ + par2$)*(par2$ - par3$)))/15",
    ),
    hazard: Some(
      "Piecewise[{{(2*(-par1$ + var$))/((-par1$ + par2$)*(-par1$ + par3$) - (-par1$ + var$)^2), par1$ <= var$ <= par3$}, {2/(par2$ - var$), par3$ < var$ < par2$}}, 0]",
    ),
  },
  Forms {
    name: "TsallisQGaussianDistribution",
    kind: "",
    parameters: 3,
    skewness: Some("Piecewise[{{0, par3$ < 3/2}}, Indeterminate]"),
    kurtosis: Some(
      "Piecewise[{{(15 - 9*par3$)/(7 - 5*par3$), par3$ < 7/5}}, Indeterminate]",
    ),
    second_moment: None,
    third_moment: None,
    fourth_moment: None,
    hazard: None,
  },
  Forms {
    name: "JohnsonDistribution",
    kind: "SN",
    parameters: 4,
    skewness: Some("0"),
    kurtosis: Some("3"),
    second_moment: Some("par4$^2/par2$^2"),
    third_moment: Some("0"),
    fourth_moment: Some("(3*par4$^4)/par2$^4"),
    hazard: Some(
      "Piecewise[{{0, Erfc[(par1$ + (par2$*(-par3$ + var$))/par4$)/Sqrt[2]] == 0}}, (par2$*Sqrt[2/Pi])/(E^((par1$ + (par2$*(-par3$ + var$))/par4$)^2/2)*par4$*Erfc[(par1$ + (par2$*(-par3$ + var$))/par4$)/Sqrt[2]])]",
    ),
  },
  Forms {
    name: "JohnsonDistribution",
    kind: "SU",
    parameters: 4,
    skewness: Some(
      "(E^(1/(2*par2$^2))*Sqrt[-1 + E^par2$^(-2)]*(3*E^((2*par1$)/par2$) - 3*E^((4*par1$)/par2$) + E^par2$^(-2)*(2 + E^par2$^(-2)) - E^((1 + 6*par2$*par1$)/par2$^2)*(2 + E^par2$^(-2))))/(E^par2$^(-2) + 2*E^((2*par1$)/par2$) + E^((1 + 4*par2$*par1$)/par2$^2))^(3/2)",
    ),
    kurtosis: Some(
      "(4*E^((2 + 2*par2$*par1$)/par2$^2)*(2 + E^par2$^(-2)) + 4*E^((2 + 6*par2$*par1$)/par2$^2)*(2 + E^par2$^(-2)) + 6*E^((4*par1$)/par2$)*(1 + 2*E^par2$^(-2)) + E^(2/par2$^2)*(-3 + E^(2/par2$^2)*(3 + E^par2$^(-2)*(2 + E^par2$^(-2)))) + E^((2 + 8*par2$*par1$)/par2$^2)*(-3 + E^(2/par2$^2)*(3 + E^par2$^(-2)*(2 + E^par2$^(-2)))))/(E^par2$^(-2) + 2*E^((2*par1$)/par2$) + E^((1 + 4*par2$*par1$)/par2$^2))^2",
    ),
    second_moment: Some(
      "par3$^2 + (-E^(-1/2*(-1 - 2*par2$*par1$)/par2$^2) + E^((1 - 2*par2$*par1$)/(2*par2$^2)))*par3$*par4$ + ((-2 + E^(-((-2 - 2*par2$*par1$)/par2$^2)) + E^((2 - 2*par2$*par1$)/par2$^2))*par4$^2)/4 + (-par3$ - ((-E^(-1/2*(-1 - 2*par2$*par1$)/par2$^2) + E^((1 - 2*par2$*par1$)/(2*par2$^2)))*par4$)/2)^2 + 2*(-par3$ - ((-E^(-1/2*(-1 - 2*par2$*par1$)/par2$^2) + E^((1 - 2*par2$*par1$)/(2*par2$^2)))*par4$)/2)*(par3$ + ((-E^(-1/2*(-1 - 2*par2$*par1$)/par2$^2) + E^((1 - 2*par2$*par1$)/(2*par2$^2)))*par4$)/2)",
    ),
    third_moment: Some(
      "par3$^3 + (3*(-E^(-1/2*(-1 - 2*par2$*par1$)/par2$^2) + E^((1 - 2*par2$*par1$)/(2*par2$^2)))*par3$^2*par4$)/2 + (3*(-2 + E^(-((-2 - 2*par2$*par1$)/par2$^2)) + E^((2 - 2*par2$*par1$)/par2$^2))*par3$*par4$^2)/4 + ((-E^((-3*(-3 - 2*par2$*par1$))/(2*par2$^2)) + 3/E^((-1 - 2*par2$*par1$)/(2*par2$^2)) - 3*E^((1 - 2*par2$*par1$)/(2*par2$^2)) + E^((3*(3 - 2*par2$*par1$))/(2*par2$^2)))*par4$^3)/8 + (-par3$ - ((-E^(-1/2*(-1 - 2*par2$*par1$)/par2$^2) + E^((1 - 2*par2$*par1$)/(2*par2$^2)))*par4$)/2)^3 + 3*(-par3$ - ((-E^(-1/2*(-1 - 2*par2$*par1$)/par2$^2) + E^((1 - 2*par2$*par1$)/(2*par2$^2)))*par4$)/2)^2*(par3$ + ((-E^(-1/2*(-1 - 2*par2$*par1$)/par2$^2) + E^((1 - 2*par2$*par1$)/(2*par2$^2)))*par4$)/2) + 3*(-par3$ - ((-E^(-1/2*(-1 - 2*par2$*par1$)/par2$^2) + E^((1 - 2*par2$*par1$)/(2*par2$^2)))*par4$)/2)*(par3$^2 + (-E^(-1/2*(-1 - 2*par2$*par1$)/par2$^2) + E^((1 - 2*par2$*par1$)/(2*par2$^2)))*par3$*par4$ + ((-2 + E^(-((-2 - 2*par2$*par1$)/par2$^2)) + E^((2 - 2*par2$*par1$)/par2$^2))*par4$^2)/4)",
    ),
    fourth_moment: None,
    hazard: Some(
      "Piecewise[{{0, Erfc[(par1$ + par2$*ArcSinh[(-par3$ + var$)/par4$])/Sqrt[2]] == 0}}, (par2$*Sqrt[2/Pi])/(E^((par1$ + par2$*ArcSinh[(-par3$ + var$)/par4$])^2/2)*Sqrt[par4$^2 + (-par3$ + var$)^2]*Erfc[(par1$ + par2$*ArcSinh[(-par3$ + var$)/par4$])/Sqrt[2]])]",
    ),
  },
  Forms {
    name: "NakagamiDistribution",
    kind: "",
    parameters: 2,
    skewness: Some(
      "(Pochhammer[par1$, 1/2]*(1/2 - 2*(par1$ - Pochhammer[par1$, 1/2]^2)))/(par1$ - Pochhammer[par1$, 1/2]^2)^(3/2)",
    ),
    kurtosis: Some(
      "-3 + (par1$*(1 + 4*par1$) - 2*(1 + 2*par1$)*Pochhammer[par1$, 1/2]^2)/(par1$ - Pochhammer[par1$, 1/2]^2)^2",
    ),
    second_moment: Some(
      "(par2$*(-2*Pochhammer[par1$, 1/2]^2 + par1$*(1 + Pochhammer[par1$, 1/2]^2/par1$)))/par1$",
    ),
    third_moment: Some(
      "(par2$^(3/2)*(-3*par1$*Pochhammer[par1$, 1/2]*(1 + Pochhammer[par1$, 1/2]^2/(3*par1$)) + (1 - (3*Pochhammer[par1$, 1/2]^2)/(-1/2 - par1$))*Pochhammer[par1$, 3/2]))/par1$^(3/2)",
    ),
    fourth_moment: Some(
      "(par2$^2*(par1$*(1 + par1$)*(1 - (6*Pochhammer[par1$, 1/2]^2)/(-1 - par1$) - Pochhammer[par1$, 1/2]^4/((-1 - par1$)*par1$)) - 4*Pochhammer[par1$, 1/2]*(1 - Pochhammer[par1$, 1/2]^2/(-1/2 - par1$))*Pochhammer[par1$, 3/2]))/par1$^2",
    ),
    hazard: Some(
      "Piecewise[{{(2*((par1$*var$^2)/par2$)^par1$)/(E^((par1$*var$^2)/par2$)*var$*Gamma[par1$, (par1$*var$^2)/par2$]), var$ > 0}}, 0]",
    ),
  },
  Forms {
    name: "ErlangDistribution",
    kind: "",
    parameters: 2,
    skewness: Some("2/Sqrt[par1$]"),
    kurtosis: Some("3 + 6/par1$"),
    second_moment: Some("par1$/par2$^2"),
    third_moment: Some("(2*par1$)/par2$^3"),
    fourth_moment: Some("(3*par1$*(2 + par1$))/par2$^4"),
    hazard: Some(
      "Piecewise[{{(par2$^par1$*var$^(-1 + par1$))/(E^(par2$*var$)*Gamma[par1$, par2$*var$]), var$ > 0}}, 0]",
    ),
  },
  Forms {
    name: "ArcSinDistribution",
    kind: "",
    parameters: 2,
    skewness: Some("0"),
    kurtosis: Some("3/2"),
    second_moment: Some("(-par1$ + par2$)^2/8"),
    third_moment: Some("0"),
    fourth_moment: Some("(3*(-par1$ + par2$)^4)/128"),
    hazard: Some(
      "Piecewise[{{1/(2*Sqrt[(par2$ - var$)*(-par1$ + var$)]*ArcCos[Sqrt[(-par1$ + var$)/(-par1$ + par2$)]]), par1$ < var$ < par2$}}, 0]",
    ),
  },
  Forms {
    name: "PascalDistribution",
    kind: "",
    parameters: 2,
    skewness: None,
    kurtosis: None,
    second_moment: Some(
      "(-1 + par1$)*par1$*(1 + (1 - par2$)/par2$)^2 + par1$*(1 + (2*(1 - par2$)^2)/par2$^2 + (3*(1 - par2$))/par2$) + par1$^2/par2$^2 - (2*par1$^2*(1 + (1 - par2$)/par2$))/par2$",
    ),
    third_moment: Some(
      "(-2 + par1$)*(-1 + par1$)*par1$*(1 + (1 - par2$)/par2$)^3 + 3*(-1 + par1$)*par1$*(1 + (1 - par2$)/par2$)*(1 + (2*(1 - par2$)^2)/par2$^2 + (3*(1 - par2$))/par2$) + par1$*(1 + (6*(1 - par2$)^3)/par2$^3 + (12*(1 - par2$)^2)/par2$^2 + (7*(1 - par2$))/par2$) - par1$^3/par2$^3 + (3*par1$^3*(1 + (1 - par2$)/par2$))/par2$^2 - (3*par1$*((-1 + par1$)*par1$*(1 + (1 - par2$)/par2$)^2 + par1$*(1 + (2*(1 - par2$)^2)/par2$^2 + (3*(1 - par2$))/par2$)))/par2$",
    ),
    fourth_moment: Some(
      "(-3 + par1$)*(-2 + par1$)*(-1 + par1$)*par1$*(1 + (1 - par2$)/par2$)^4 + 6*(-2 + par1$)*(-1 + par1$)*par1$*(1 + (1 - par2$)/par2$)^2*(1 + (2*(1 - par2$)^2)/par2$^2 + (3*(1 - par2$))/par2$) + 3*(-1 + par1$)*par1$*(1 + (2*(1 - par2$)^2)/par2$^2 + (3*(1 - par2$))/par2$)^2 + 4*(-1 + par1$)*par1$*(1 + (1 - par2$)/par2$)*(1 + (6*(1 - par2$)^3)/par2$^3 + (12*(1 - par2$)^2)/par2$^2 + (7*(1 - par2$))/par2$) + par1$*(1 + (24*(1 - par2$)^4)/par2$^4 + (60*(1 - par2$)^3)/par2$^3 + (50*(1 - par2$)^2)/par2$^2 + (15*(1 - par2$))/par2$) + par1$^4/par2$^4 - (4*par1$^4*(1 + (1 - par2$)/par2$))/par2$^3 + (6*par1$^2*((-1 + par1$)*par1$*(1 + (1 - par2$)/par2$)^2 + par1$*(1 + (2*(1 - par2$)^2)/par2$^2 + (3*(1 - par2$))/par2$)))/par2$^2 - (4*par1$*((-2 + par1$)*(-1 + par1$)*par1$*(1 + (1 - par2$)/par2$)^3 + 3*(-1 + par1$)*par1$*(1 + (1 - par2$)/par2$)*(1 + (2*(1 - par2$)^2)/par2$^2 + (3*(1 - par2$))/par2$) + par1$*(1 + (6*(1 - par2$)^3)/par2$^3 + (12*(1 - par2$)^2)/par2$^2 + (7*(1 - par2$))/par2$)))/par2$",
    ),
    hazard: Some(
      "Piecewise[{{par2$^par1$, var$ == par1$}, {((1 - par2$)^(-par1$ + var$)*par2$^par1$*Binomial[-1 + var$, -1 + par1$])/BetaRegularized[par2$, 1, par1$, -par1$ + var$], var$ > par1$}}, 0]",
    ),
  },
  Forms {
    name: "LogSeriesDistribution",
    kind: "",
    parameters: 1,
    skewness: Some(
      "-((2*par1$^2 + 3*par1$*Log[1 - par1$] + (1 + par1$)*Log[1 - par1$]^2)/((par1$ + Log[1 - par1$])*Sqrt[-(par1$*(par1$ + Log[1 - par1$]))]))",
    ),
    kurtosis: Some(
      "-(((1 + 4*par1$ + par1$^2 + (3*par1$^3)/Log[1 - par1$]^3 + (6*par1$^2)/Log[1 - par1$]^2 + (4*par1$*(1 + par1$))/Log[1 - par1$])*Log[1 - par1$])/(par1$*(1 + par1$/Log[1 - par1$])^2))",
    ),
    second_moment: Some(
      "-(par1$^2/((1 - par1$)^2*Log[1 - par1$]^2)) + (-(par1$/(1 - par1$)) - par1$^2/(1 - par1$)^2)/Log[1 - par1$]",
    ),
    third_moment: Some(
      "(-2*par1$^3)/((1 - par1$)^3*Log[1 - par1$]^3) + (3*par1$*(-(par1$/(1 - par1$)) - par1$^2/(1 - par1$)^2))/((1 - par1$)*Log[1 - par1$]^2) + (-(par1$/(1 - par1$)) - (3*par1$^2)/(1 - par1$)^2 - (2*par1$^3)/(1 - par1$)^3)/Log[1 - par1$]",
    ),
    fourth_moment: Some(
      "(-3*par1$^4)/((1 - par1$)^4*Log[1 - par1$]^4) + (6*par1$^2*(-(par1$/(1 - par1$)) - par1$^2/(1 - par1$)^2))/((1 - par1$)^2*Log[1 - par1$]^3) + (4*par1$*(-(par1$/(1 - par1$)) - (3*par1$^2)/(1 - par1$)^2 - (2*par1$^3)/(1 - par1$)^3))/((1 - par1$)*Log[1 - par1$]^2) + (-(par1$/(1 - par1$)) - (7*par1$^2)/(1 - par1$)^2 - (12*par1$^3)/(1 - par1$)^3 - (6*par1$^4)/(1 - par1$)^4)/Log[1 - par1$]",
    ),
    hazard: Some(
      "Piecewise[{{par1$^var$/(var$*Beta[par1$, var$, 0]), var$ >= 1}}, 0]",
    ),
  },
  Forms {
    name: "SechDistribution",
    kind: "",
    parameters: 2,
    skewness: None,
    kurtosis: None,
    second_moment: None,
    third_moment: None,
    fourth_moment: None,
    hazard: Some(
      "(Pi*Sech[(Pi*(-par1$ + var$))/(2*par2$)])/(4*par2$*ArcTan[E^((Pi*(par1$ - var$))/(2*par2$))])",
    ),
  },
  Forms {
    name: "MoyalDistribution",
    kind: "",
    parameters: 2,
    skewness: Some("(28*Sqrt[2]*Zeta[3])/Pi^3"),
    kurtosis: Some("7"),
    second_moment: Some("(Pi^2*par2$^2)/2"),
    third_moment: Some("-(par2$^3*PolyGamma[2, 1/2])"),
    fourth_moment: Some("(7*Pi^4*par2$^4)/4"),
    hazard: Some(
      "E^(-1/2*1/E^((-par1$ + var$)/par2$) - (-par1$ + var$)/(2*par2$))/(Sqrt[2*Pi]*par2$*Erf[1/(Sqrt[2]*E^((-par1$ + var$)/(2*par2$)))])",
    ),
  },
  Forms {
    name: "KumaraswamyDistribution",
    kind: "",
    parameters: 2,
    skewness: Some(
      "(2*par2$^3*Beta[par2$, 1 + par1$^(-1)]^3 - 3*par2$^2*Beta[par2$, 1 + par1$^(-1)]*Beta[par2$, 1 + 2/par1$] + par2$*Beta[par2$, 1 + 3/par1$])/(-(par2$^2*Beta[par2$, 1 + par1$^(-1)]^2) + par2$*Beta[par2$, 1 + 2/par1$])^(3/2)",
    ),
    kurtosis: Some(
      "(-3*par2$^4*Beta[par2$, 1 + par1$^(-1)]^4 + 6*par2$^3*Beta[par2$, 1 + par1$^(-1)]^2*Beta[par2$, 1 + 2/par1$] - 4*par2$^2*Beta[par2$, 1 + par1$^(-1)]*Beta[par2$, 1 + 3/par1$] + par2$*Beta[par2$, 1 + 4/par1$])/(-(par2$^2*Beta[par2$, 1 + par1$^(-1)]^2) + par2$*Beta[par2$, 1 + 2/par1$])^2",
    ),
    second_moment: Some(
      "-(par2$^2*Beta[par2$, 1 + par1$^(-1)]^2) + par2$*Beta[par2$, 1 + 2/par1$]",
    ),
    third_moment: Some(
      "2*par2$^3*Beta[par2$, 1 + par1$^(-1)]^3 - 3*par2$^2*Beta[par2$, 1 + par1$^(-1)]*Beta[par2$, 1 + 2/par1$] + par2$*Beta[par2$, 1 + 3/par1$]",
    ),
    fourth_moment: Some(
      "-3*par2$^4*Beta[par2$, 1 + par1$^(-1)]^4 + 6*par2$^3*Beta[par2$, 1 + par1$^(-1)]^2*Beta[par2$, 1 + 2/par1$] - 4*par2$^2*Beta[par2$, 1 + par1$^(-1)]*Beta[par2$, 1 + 3/par1$] + par2$*Beta[par2$, 1 + 4/par1$]",
    ),
    hazard: Some(
      "Piecewise[{{(par1$*par2$*var$^(-1 + par1$))/(1 - var$^par1$), 0 < var$ < 1}}, 0]",
    ),
  },
  Forms {
    name: "FrechetDistribution",
    kind: "",
    parameters: 2,
    skewness: Some(
      "Piecewise[{{(Gamma[1 - 3/par1$] - 3*Gamma[1 - 2/par1$]*Gamma[1 - par1$^(-1)] + 2*Gamma[1 - par1$^(-1)]^3)/(Gamma[1 - 2/par1$] - Gamma[1 - par1$^(-1)]^2)^(3/2), par1$ > 3}}, Infinity]",
    ),
    kurtosis: Some(
      "Piecewise[{{-3 + (Gamma[1 - 4/par1$] + 3*Gamma[1 - 2/par1$]^2 - 4*Gamma[1 - 3/par1$]*Gamma[1 - par1$^(-1)])/(Gamma[1 - 2/par1$] - Gamma[1 - par1$^(-1)]^2)^2, par1$ > 4}}, Infinity]",
    ),
    second_moment: Some(
      "Piecewise[{{par2$^2*Gamma[1 - 2/par1$] - par2$^2*Gamma[1 - par1$^(-1)]^2, par1$ > 2}}, Infinity]",
    ),
    third_moment: Some(
      "Piecewise[{{par2$^3*Gamma[1 - 3/par1$] - 3*par2$^3*Gamma[1 - 2/par1$]*Gamma[1 - par1$^(-1)] + 2*par2$^3*Gamma[1 - par1$^(-1)]^3, par1$ > 3}}, Indeterminate]",
    ),
    fourth_moment: Some(
      "Piecewise[{{par2$^4*Gamma[1 - 4/par1$] - 4*par2$^4*Gamma[1 - 3/par1$]*Gamma[1 - par1$^(-1)] + 6*par2$^4*Gamma[1 - 2/par1$]*Gamma[1 - par1$^(-1)]^2 - 3*par2$^4*Gamma[1 - par1$^(-1)]^4, par1$ > 4}}, Infinity]",
    ),
    hazard: Some(
      "Piecewise[{{(par1$*(var$/par2$)^(-1 - par1$))/(par2$*(-1 + E^(var$/par2$)^(-par1$))), var$ > 0}}, 0]",
    ),
  },
  Forms {
    name: "LogLogisticDistribution",
    kind: "",
    parameters: 2,
    skewness: Some(
      "Piecewise[{{(2*Pi^2*Csc[Pi/par1$]^3 - 6*par1$*Pi*Csc[Pi/par1$]*Csc[(2*Pi)/par1$] + 3*par1$^2*Csc[(3*Pi)/par1$])/(Sqrt[Pi]*(-(Pi*Csc[Pi/par1$]^2) + 2*par1$*Csc[(2*Pi)/par1$])^(3/2)), par1$ > 3}}, Indeterminate]",
    ),
    kurtosis: Some(
      "Piecewise[{{(-3*Pi*Csc[Pi/par1$]*(Pi^2*Csc[Pi/par1$]^3 - 4*par1$*Pi*Csc[Pi/par1$]*Csc[(2*Pi)/par1$] + 4*par1$^2*Csc[(3*Pi)/par1$]) + 4*par1$^3*Csc[(4*Pi)/par1$])/(Pi*(Pi*Csc[Pi/par1$]^2 - 2*par1$*Csc[(2*Pi)/par1$])^2), par1$ > 4}}, Indeterminate]",
    ),
    second_moment: Some(
      "Piecewise[{{-((Pi^2*par2$^2*Csc[Pi/par1$]^2)/par1$^2) + par2$^2/Sinc[(2*Pi)/par1$], par1$ > 2}}, Indeterminate]",
    ),
    third_moment: Some(
      "Piecewise[{{(2*Pi^3*par2$^3*Csc[Pi/par1$]^3)/par1$^3 - (3*Pi*par2$^3*Csc[Pi/par1$])/(par1$*Sinc[(2*Pi)/par1$]) + par2$^3/Sinc[(3*Pi)/par1$], par1$ > 3}}, Indeterminate]",
    ),
    fourth_moment: Some(
      "Piecewise[{{(-3*Pi^4*par2$^4*Csc[Pi/par1$]^4)/par1$^4 + (6*Pi^2*par2$^4*Csc[Pi/par1$]^2)/(par1$^2*Sinc[(2*Pi)/par1$]) - (4*Pi*par2$^4*Csc[Pi/par1$])/(par1$*Sinc[(3*Pi)/par1$]) + par2$^4/Sinc[(4*Pi)/par1$], par1$ > 4}}, Indeterminate]",
    ),
    hazard: Some(
      "Piecewise[{{par1$/(var$*(1 + (var$/par2$)^(-par1$))), var$ > 0}}, 0]",
    ),
  },
  Forms {
    name: "GompertzMakehamDistribution",
    kind: "",
    parameters: 2,
    skewness: Some(
      "(-3*Sqrt[6]*E^par2$*(4*E^(2*par2$)*ExpIntegralEi[-par2$]^3 + 12*E^par2$*par2$*ExpIntegralEi[-par2$]*HypergeometricPFQ[{1, 1, 1}, {2, 2, 2}, -par2$] - 12*par2$*HypergeometricPFQ[{1, 1, 1, 1}, {2, 2, 2, 2}, -par2$] + (EulerGamma + Log[par2$])*(2*EulerGamma^2 + Pi^2 + 2*Log[par2$]*(2*EulerGamma + Log[par2$])) - E^par2$*ExpIntegralEi[-par2$]*(6*EulerGamma^2 + Pi^2 + 6*Log[par2$]*(2*EulerGamma + Log[par2$])) + 4*Zeta[3]))/(par1$^3*((E^par2$*(6*EulerGamma^2 + Pi^2 - 6*E^par2$*ExpIntegralEi[-par2$]^2 - 12*par2$*HypergeometricPFQ[{1, 1, 1}, {2, 2, 2}, -par2$] + 6*Log[par2$]*(2*EulerGamma + Log[par2$])))/par1$^2)^(3/2))",
    ),
    kurtosis: None,
    second_moment: None,
    third_moment: None,
    fourth_moment: None,
    hazard: None,
  },
  Forms {
    name: "BatesDistribution",
    kind: "",
    parameters: 1,
    skewness: Some("0"),
    kurtosis: Some("(3*(-2 + 5*par1$))/(5*par1$)"),
    second_moment: Some("1/(12*par1$)"),
    third_moment: Some("0"),
    fourth_moment: Some("(-2 + 5*par1$)/(240*par1$^3)"),
    hazard: None,
  },
  Forms {
    name: "SkewNormalDistribution",
    kind: "",
    parameters: 3,
    skewness: Some("(Sqrt[2]*par3$^3*(4 - Pi))/(par3$^2*(-2 + Pi) + Pi)^(3/2)"),
    kurtosis: Some("3 + (8*par3$^4*(-3 + Pi))/(par3$^2*(-2 + Pi) + Pi)^2"),
    second_moment: Some(
      "((-2*par3$^2 + Pi + par3$^2*Pi)*par2$^2)/((1 + par3$^2)*Pi)",
    ),
    third_moment: Some(
      "-((Sqrt[2]*(-4*par3$^3 + par3$^3*Pi)*par2$^3)/((1 + par3$^2)^(3/2)*Pi^(3/2)))",
    ),
    fourth_moment: Some(
      "((-12*par3$^4 - 12*par3$^2*Pi - 4*par3$^4*Pi + 3*Pi^2 + 6*par3$^2*Pi^2 + 3*par3$^4*Pi^2)*par2$^4)/((1 + par3$^2)^2*Pi^2)",
    ),
    hazard: Some(
      "(Sqrt[2/Pi]*Erfc[-((par3$*(-par1$ + var$))/(Sqrt[2]*par2$))])/(E^((-par1$ + var$)^2/(2*par2$^2))*(par2$*Erfc[(-par1$ + var$)/(Sqrt[2]*par2$)] + 4*par2$*OwenT[(-par1$ + var$)/par2$, par3$]))",
    ),
  },
  Forms {
    name: "BetaPrimeDistribution",
    kind: "",
    parameters: 2,
    skewness: Some(
      "Piecewise[{{(2*(-1 + 2*par1$ + par2$))/((-3 + par2$)*Sqrt[(par1$*(-1 + par1$ + par2$))/(-2 + par2$)]), par2$ > 3}}, Indeterminate]",
    ),
    kurtosis: Some(
      "Piecewise[{{(3*(-2 + par2$)*(2*(-1 + par2$)^2 + par1$^2*(5 + par2$) + par1$*(-1 + par2$)*(5 + par2$)))/(par1$*(-4 + par2$)*(-3 + par2$)*(-1 + par1$ + par2$)), par2$ > 4}}, Indeterminate]",
    ),
    second_moment: Some(
      "Piecewise[{{-(par1$^2/(-1 + par2$)^2) + (par1$*(1 + par1$))/((-2 + par2$)*(-1 + par2$)), par2$ > 2}}, Infinity]",
    ),
    third_moment: Some(
      "Piecewise[{{(2*par1$^3)/(-1 + par2$)^3 - (3*par1$^2*(1 + par1$))/((-2 + par2$)*(-1 + par2$)^2) + (par1$*(1 + par1$)*(2 + par1$))/((-3 + par2$)*(-2 + par2$)*(-1 + par2$)), par2$ > 3}}, Infinity]",
    ),
    fourth_moment: Some(
      "Piecewise[{{(-3*par1$^4)/(-1 + par2$)^4 + (6*par1$^3*(1 + par1$))/((-2 + par2$)*(-1 + par2$)^3) - (4*par1$^2*(1 + par1$)*(2 + par1$))/((-3 + par2$)*(-2 + par2$)*(-1 + par2$)^2) + (par1$*(1 + par1$)*(2 + par1$)*(3 + par1$))/((-4 + par2$)*(-3 + par2$)*(-2 + par2$)*(-1 + par2$)), par2$ > 4}}, Infinity]",
    ),
    hazard: Some(
      "Piecewise[{{0, var$ <= 0}}, (var$^(-1 + par1$)*(1 + var$)^(-par1$ - par2$))/(Beta[par1$, par2$]*BetaRegularized[(1 + var$)^(-1), par2$, par1$])]",
    ),
  },
  Forms {
    name: "PowerDistribution",
    kind: "",
    parameters: 2,
    skewness: Some("(-2*(-1 + par2$)*Sqrt[(2 + par2$)/par2$])/(3 + par2$)"),
    kurtosis: Some(
      "(3*(4 + 5*par2$^2 + 3*par2$^3))/(par2$*(3 + par2$)*(4 + par2$))",
    ),
    second_moment: Some(
      "-(Hypergeometric2F1[1, 3 + par2$, 1 + par2$, 1 + par2$^(-1)]/(par2$*(1 + par2$)^2*par1$^2))",
    ),
    third_moment: Some(
      "-(Hypergeometric2F1[1, 4 + par2$, 1 + par2$, 1 + par2$^(-1)]/(par2$*(1 + par2$)^3*par1$^3))",
    ),
    fourth_moment: Some(
      "-(Hypergeometric2F1[1, 5 + par2$, 1 + par2$, 1 + par2$^(-1)]/(par2$*(1 + par2$)^4*par1$^4))",
    ),
    hazard: Some(
      "Piecewise[{{(par2$*par1$^par2$*var$^(-1 + par2$))/(1 - (par1$*var$)^par2$), Inequality[0, Less, var$, LessEqual, par1$^(-1)]}}, 0]",
    ),
  },
  Forms {
    name: "WignerSemicircleDistribution",
    kind: "",
    parameters: 1,
    skewness: Some("0"),
    kurtosis: Some("2"),
    second_moment: Some("par1$^2/4"),
    third_moment: Some("0"),
    fourth_moment: Some("par1$^4/8"),
    hazard: Some(
      "Piecewise[{{(4*Sqrt[1 - var$^2/par1$^2])/(Pi*par1$ - 2*var$*Sqrt[1 - var$^2/par1$^2] - 2*par1$*ArcSin[var$/par1$]), -par1$ < var$ < par1$}}, 0]",
    ),
  },
  Forms {
    name: "HypergeometricDistribution",
    kind: "",
    parameters: 3,
    skewness: Some(
      "(Sqrt[-1 + par3$]*(-2*par2$ + par3$)*(par3$ - 2*par1$))/((-2 + par3$)*Sqrt[par2$*(-par2$ + par3$)*(par3$ - par1$)*par1$])",
    ),
    kurtosis: Some(
      "((-1 + par3$)*par3$^2*(par3$*(1 + par3$) - 6*(par3$ - par1$)*par1$ + (3*par2$*(-par2$ + par3$)*(par3$^2*(-2 + par1$) + 6*(par3$ - par1$)*par1$ - par3$*par1$^2))/par3$^2))/(par2$*(-3 + par3$)*(-2 + par3$)*(-par2$ + par3$)*(par3$ - par1$)*par1$)",
    ),
    second_moment: None,
    third_moment: None,
    fourth_moment: None,
    hazard: None,
  },
  Forms {
    name: "SkellamDistribution",
    kind: "",
    parameters: 2,
    skewness: None,
    kurtosis: None,
    second_moment: None,
    third_moment: None,
    fourth_moment: None,
    hazard: Some(
      "((par1$/par2$)^(var$/2)*E^(-par1$ - par2$)*BesselI[var$, 2*Sqrt[par1$*par2$]])/MarcumQ[1 - Floor[var$], Sqrt[2]*Sqrt[par1$], Sqrt[2]*Sqrt[par2$]]",
    ),
  },
  Forms {
    name: "LevyDistribution",
    kind: "",
    parameters: 2,
    skewness: Some("Indeterminate"),
    kurtosis: Some("Indeterminate"),
    second_moment: Some("Infinity"),
    third_moment: Some("Indeterminate"),
    fourth_moment: Some("Infinity"),
    hazard: Some(
      "Piecewise[{{(par2$/(-par1$ + var$))^(3/2)/(E^(par2$/(2*(-par1$ + var$)))*Sqrt[2*Pi]*par2$*Erf[Sqrt[par2$/(-par1$ + var$)]/Sqrt[2]]), -par1$ + var$ > 0}}, 0]",
    ),
  },
];

/// The name of a distribution, the type of a `JohnsonDistribution` and its
/// parameters, the ones in lists on their own.
fn parameters(dist: &Expr) -> Option<(&str, &str, Vec<Expr>)> {
  let Expr::FunctionCall { name, args } = dist else {
    return None;
  };
  let mut kind = "";
  let mut slots: Vec<Expr> = Vec::new();
  for arg in args {
    match arg {
      Expr::String(s) => kind = s.as_str(),
      Expr::List(items) => slots.extend(items.iter().cloned()),
      other => slots.push(other.clone()),
    }
  }
  // The peak of a triangle is in the middle by default.
  if name == "TriangularDistribution"
    && let [low, high] = &slots[..]
  {
    let peak = form("(a$ + b$)/2", &[("a$", low), ("b$", high)]);
    slots.push(peak);
  }
  // Defaults that are filled in don't count.
  match (name.as_str(), &slots[..]) {
    ("MarchenkoPasturDistribution", [_, Expr::Integer(1)])
    | ("UniformSumDistribution", [_, Expr::Integer(0), Expr::Integer(1)]) => {
      slots.truncate(1);
    }
    // The stable distribution with index 1 and no skewness has the
    // location and scale of a Cauchy distribution.
    (
      "StableDistribution",
      [Expr::Integer(1), Expr::Integer(1), Expr::Integer(0), _, _],
    ) => slots = slots.split_off(3),
    _ => {}
  }
  Some((name, kind, slots))
}

/// `template` with the parameters `slots` and the point.
fn filled(template: &str, slots: &[Expr], point: Option<&Expr>) -> Expr {
  let names: Vec<String> =
    (1..=slots.len()).map(|i| format!("par{i}$")).collect();
  let mut parts: Vec<(&str, &Expr)> =
    names.iter().map(String::as_str).zip(slots).collect();
  if let Some(x) = point {
    parts.push(("var$", x));
  }
  form(template, &parts)
}

/// The closed form of a property of `dist`, when the table has one.
pub(crate) fn closed_form(dist: &Expr, property: &Property) -> Option<Expr> {
  let (name, kind, slots) = parameters(dist)?;
  let forms = FORMS.iter().find(|f| {
    f.name == name && f.kind == kind && f.parameters == slots.len()
  })?;
  let template = match property {
    Property::Skewness => forms.skewness,
    Property::Kurtosis => forms.kurtosis,
    Property::SecondCentralMoment => forms.second_moment,
    Property::ThirdCentralMoment => forms.third_moment,
    Property::FourthCentralMoment => forms.fourth_moment,
    Property::Hazard(_) => forms.hazard,
  }?;
  let point = match property {
    Property::Hazard(x) => Some(*x),
    _ => None,
  };
  Some(filled(template, &slots, point))
}

/// The value of `property[dist, …]` from the table of generating functions,
/// quantiles and moments.
pub(crate) fn tabulated(property: &str, args: &[Expr]) -> Option<Expr> {
  use super::distribution_functions::FUNCTIONS;
  // (The inverse of a continuous distribution is its quantile.)
  let property = if property == "InverseCDF" {
    "Quantile"
  } else {
    property
  };
  let (dist, rest) = args.split_first()?;
  let Expr::FunctionCall {
    name: head,
    args: written,
  } = dist
  else {
    return None;
  };
  let number = |e: &Expr| crate::functions::predicate_ast::is_numeric_q(e);
  use crate::helpers::{plus, plus2, pow2, times2};
  // The cumulants of a sum of exponential variables add up.
  if head == "HypoexponentialDistribution"
    && let [Expr::List(rates)] = &written[..]
    && rates.len() != 2
    && !rates.is_empty()
    && rest.is_empty()
    && matches!(property, "Skewness" | "Kurtosis")
  {
    let sum = |factor: i128, k: i128| {
      let term = |r: &Expr| {
        times2(Expr::Integer(factor), pow2(r.clone(), Expr::Integer(-k)))
      };
      plus(rates.iter().map(term).collect())
    };
    let whole = |n: i128| Expr::Integer(n);
    let value = if property == "Skewness" {
      let power = crate::functions::math_ast::make_rational(-3, 2);
      times2(sum(2, 3), pow2(sum(1, 2), power))
    } else {
      plus2(whole(3), times2(sum(6, 4), pow2(sum(1, 2), whole(-2))))
    };
    return crate::evaluator::evaluate_expr_to_expr(&value).ok();
  }
  if head == "TriangularDistribution" {
    // The default peak has forms of its own, and at a number the pieces
    // depend on the bounds alone.
    if written.len() == 1
      && matches!(
        property,
        "MomentGeneratingFunction" | "CharacteristicFunction"
      )
      || property != "InterquartileRange" && rest.first().is_some_and(number)
    {
      return None;
    }
  }
  // Nothing survives a complex number.
  if matches!(property, "SurvivalFunction" | "HazardFunction")
    && rest.first().is_some_and(|x| {
      number(x) && crate::functions::math_ast::try_eval_to_f64(x).is_none()
    })
  {
    return None;
  }
  if !FUNCTIONS
    .iter()
    .any(|row| row.0 == head && row.3.starts_with(property))
  {
    return None;
  }
  let is_quantile = matches!(property, "Quantile" | "InverseSurvivalFunction");
  let (key, point) = match (property, rest) {
    ("CentralMoment", [Expr::Integer(order)]) => {
      (format!("CentralMoment{order}"), None)
    }
    ("InterquartileRange" | "Median" | "Skewness" | "Kurtosis", []) => {
      (property.to_string(), None)
    }
    (_, [Expr::List(points)]) if is_quantile => {
      let values: Option<Vec<Expr>> = points
        .iter()
        .map(|p| tabulated(property, &[dist.clone(), p.clone()]))
        .collect();
      return Some(Expr::List(values?.into()));
    }
    (
      "MomentGeneratingFunction"
      | "CharacteristicFunction"
      | "Quantile"
      | "InverseSurvivalFunction"
      | "HazardFunction"
      | "SurvivalFunction",
      [x],
    ) if !matches!(x, Expr::List(_) | Expr::String(_)) => {
      (property.to_string(), Some(x))
    }
    _ => return None,
  };
  if is_quantile
    && let Some(q) = point.and_then(crate::functions::math_ast::try_eval_to_f64)
    && !(0.0..=1.0).contains(&q)
  {
    return None;
  }
  let (name, kind, slots) = parameters(dist)?;
  let row = FUNCTIONS.iter().find(|(n, k, count, p, _)| {
    *n == name && *k == kind && *count == slots.len() && *p == key
  })?;
  // (Parameters that coincide can take a denominator to zero.)
  let value = crate::quietly(|| filled(row.4, &slots, point));
  let mentions = |s: &str| crate::syntax::expr_to_string(&value).contains(s);
  if row.4 != "Indeterminate"
    && (mentions("Indeterminate") && !row.4.contains("Indeterminate")
      || mentions("ComplexInfinity"))
  {
    return None;
  }
  Some(value)
}
