use super::*;
use std::collections::HashSet;
use std::sync::LazyLock;

// Wolfram attributes
#[derive(Clone, Copy, Default)]
pub struct Attributes(u32); // bitmask
#[allow(non_upper_case_globals)]
impl Attributes {
  pub const None: u32 = 0;

  pub const Constant: u32 = 1 << 0;
  pub const Flat: u32 = 1 << 1;
  pub const HoldAll: u32 = 1 << 2;
  pub const HoldAllComplete: u32 = 1 << 3;
  pub const HoldFirst: u32 = 1 << 4;
  pub const HoldRest: u32 = 1 << 5;
  pub const Listable: u32 = 1 << 6;
  pub const Locked: u32 = 1 << 7;
  pub const NHoldAll: u32 = 1 << 8;
  pub const NHoldFirst: u32 = 1 << 9;
  pub const NHoldRest: u32 = 1 << 10;
  pub const NonThreadable: u32 = 1 << 11;
  pub const NumericFunction: u32 = 1 << 12;
  pub const OneIdentity: u32 = 1 << 13;
  pub const Orderless: u32 = 1 << 14;
  pub const Protected: u32 = 1 << 15;
  pub const ReadProtected: u32 = 1 << 16;
  pub const SequenceHold: u32 = 1 << 17;
  pub const Stub: u32 = 1 << 18;
  pub const Temporary: u32 = 1 << 19;

  const Masks: [&'static str; 20] = [
    "Constant",
    "Flat",
    "HoldAll",
    "HoldAllComplete",
    "HoldFirst",
    "HoldRest",
    "Listable",
    "Locked",
    "NHoldAll",
    "NHoldFirst",
    "NHoldRest",
    "NonThreadable",
    "NumericFunction",
    "OneIdentity",
    "Orderless",
    "Protected",
    "ReadProtected",
    "SequenceHold",
    "Stub",
    "Temporary",
  ];

  pub fn mask(name: &str) -> u32 {
    match Self::Masks.binary_search(&name) {
      Ok(index) => 1 << index,
      Err(_) => Self::None,
    }
  }
  pub fn masks(names: &Vec<String>) -> u32 {
    let mut mask = 0u32;
    for val in names {
      mask |= Self::mask(val.as_str());
    }
    mask
  }
  pub fn new(bits: u32) -> Self {
    Self(bits)
  }
  pub fn to_u32(&self) -> u32 {
    self.0
  }
  pub fn is_empty(&self) -> bool {
    self.0 == 0
  }
  pub fn contains(&self, mask: u32) -> bool {
    (self.0 & mask) != 0
  }
  pub fn add(&mut self, mask: u32) {
    self.0 |= mask;
  }
  pub fn remove(&mut self, mask: u32) {
    self.0 &= !mask;
  }
  pub fn to_vec(&self) -> Vec<&'static str> {
    let mut list: Vec<&'static str> = vec![];
    for i in 0..Self::Masks.len() {
      if self.contains(1 << i) {
        list.push(Self::Masks[i]);
      }
    }
    list
  }
}

/// `System`` symbols that Wolfram deliberately leaves *unprotected*, so that
/// user code can attach its own definitions to them (`CircleTimes[x_, y_] := …`)
/// or, for the `SystemModel*` family, because they live in a paclet context
/// that is not loaded by default. Verified against wolframscript by comparing
/// `Attributes[…]` for every name in `functions.csv`.
///
/// `get_builtin_attributes` consults this list before defaulting a known
/// built-in to `Protected`.
const UNPROTECTED_BUILTINS: &[&str] = &[
  "$Context",
  "$ContextPath",
  "$DefaultFont",
  "$Display",
  "$DisplayFunction",
  "$Echo",
  "$Epilog",
  "$IgnoreEOF",
  "$Interrupted",
  "$Line",
  "$MaxPrecision",
  "$MinPrecision",
  "$Messages",
  "$Output",
  "$Path",
  "$Post",
  "$Pre",
  "$PrePrint",
  "$RecursionLimit",
  "$Urgent",
  "AllowVersionUpdate",
  "AngleBracket",
  "Application",
  "Assert",
  "AutoCopy",
  "Backslash",
  "Because",
  "BirnbaumSaundersDistribution",
  "Bra",
  "BraKet",
  "BracketingBar",
  "CachePersistence",
  "CalibratedSystemModel",
  "Cap",
  "CapitalDifferentialD",
  "CenterDot",
  "CircleDot",
  "CircleMinus",
  "CirclePlus",
  "CircleTimes",
  "ClearCookies",
  "CloudBase",
  "CloudObjectNameFormat",
  "CloudObjectURLType",
  "Colon",
  "Congruent",
  "ConnectSystemModelComponents",
  "ConnectSystemModelController",
  "CookieFunction",
  "Coproduct",
  "CovarianceEstimatorFunction",
  "CreateDataSystemModel",
  "CreateSystemModel",
  "Cup",
  "CupCap",
  "DataStructure",
  "Del",
  "DeliveryFunction",
  "Derivative",
  "Diamond",
  "DifferentialD",
  "DispersionEstimatorFunction",
  "DotEqual",
  "DoubleBracketingBar",
  "DoubleDownArrow",
  "DoubleLeftArrow",
  "DoubleLeftRightArrow",
  "DoubleLeftTee",
  "DoubleLongLeftArrow",
  "DoubleLongLeftRightArrow",
  "DoubleLongRightArrow",
  "DoubleRightArrow",
  "DoubleRightTee",
  "DoubleUpArrow",
  "DoubleUpDownArrow",
  "DoubleVerticalBar",
  "DownArrow",
  "DownArrowBar",
  "DownArrowUpArrow",
  "DownLeftRightVector",
  "DownLeftTeeVector",
  "DownLeftVector",
  "DownLeftVectorBar",
  "DownRightTeeVector",
  "DownRightVector",
  "DownRightVectorBar",
  "DownTee",
  "DownTeeArrow",
  "EndOfBuffer",
  "EpilogFunction",
  "EqualTilde",
  "Equilibrium",
  "EvaluationPrivileges",
  "ExcludedContexts",
  "ExponentialFamily",
  "ExponentialPowerDistribution",
  "FindCookies",
  "FindLibrary",
  "FindSystemModelEquilibrium",
  "FinishDynamic",
  "ForceVersionInstall",
  "GeneratedDocumentBinding",
  "GeneratedQuantityMagnitudes",
  "GeneratorDescription",
  "GeneratorHistoryLength",
  "GeneratorOutputType",
  "GreaterEqualLess",
  "GreaterFullEqual",
  "GreaterGreater",
  "GreaterLess",
  "GreaterSlantEqual",
  "GreaterTilde",
  "HalfNormalDistribution",
  "HumpDownHump",
  "HumpEqual",
  "IPAddress",
  "IconRules",
  "IncludeDefinitions",
  "IncludeGeneratorTasks",
  "IncludeQuantities",
  "IncludedContexts",
  "Install",
  "KeepExistingVersion",
  "Ket",
  "LeftArrow",
  "LeftArrowBar",
  "LeftArrowRightArrow",
  "LeftDownTeeVector",
  "LeftDownVector",
  "LeftDownVectorBar",
  "LeftRightArrow",
  "LeftRightVector",
  "LeftTee",
  "LeftTeeArrow",
  "LeftTeeVector",
  "LeftTriangle",
  "LeftTriangleBar",
  "LeftTriangleEqual",
  "LeftUpDownVector",
  "LeftUpTeeVector",
  "LeftUpVector",
  "LeftUpVectorBar",
  "LeftVector",
  "LeftVectorBar",
  "LessEqualGreater",
  "LessFullEqual",
  "LessGreater",
  "LessLess",
  "LessSlantEqual",
  "LessTilde",
  "LinearOffsetFunction",
  "LinkFunction",
  "LinkPatterns",
  "LongLeftArrow",
  "LongLeftRightArrow",
  "LongRightArrow",
  "LowerLeftArrow",
  "LowerRightArrow",
  "MakeBoxes",
  "MakeExpression",
  "MinusPlus",
  "Multicolumn",
  "MusicTempo",
  "NCache",
  "NestedGreaterGreater",
  "NestedLessLess",
  "NondimensionalizationTransform",
  "NotCongruent",
  "NotCupCap",
  "NotDoubleVerticalBar",
  "NotEqualTilde",
  "NotGreater",
  "NotGreaterEqual",
  "NotGreaterFullEqual",
  "NotGreaterGreater",
  "NotGreaterLess",
  "NotGreaterSlantEqual",
  "NotGreaterTilde",
  "NotHumpDownHump",
  "NotHumpEqual",
  "NotLeftTriangle",
  "NotLeftTriangleBar",
  "NotLeftTriangleEqual",
  "NotLess",
  "NotLessEqual",
  "NotLessFullEqual",
  "NotLessGreater",
  "NotLessLess",
  "NotLessSlantEqual",
  "NotLessTilde",
  "NotNestedGreaterGreater",
  "NotNestedLessLess",
  "NotPrecedes",
  "NotPrecedesEqual",
  "NotPrecedesSlantEqual",
  "NotPrecedesTilde",
  "NotReverseElement",
  "NotRightTriangle",
  "NotRightTriangleBar",
  "NotRightTriangleEqual",
  "NotSquareSubset",
  "NotSquareSubsetEqual",
  "NotSquareSuperset",
  "NotSquareSupersetEqual",
  "NotSubset",
  "NotSubsetEqual",
  "NotSucceeds",
  "NotSucceedsEqual",
  "NotSucceedsSlantEqual",
  "NotSucceedsTilde",
  "NotSuperset",
  "NotSupersetEqual",
  "NotTilde",
  "NotTildeEqual",
  "NotTildeFullEqual",
  "NotTildeTilde",
  "NotVerticalBar",
  "NotificationFunction",
  "OverBar",
  "OverDot",
  "OverHat",
  "OverTilde",
  "OverVector",
  "Overscript",
  "PacletSite",
  "Permissions",
  "PlusMinus",
  "Precedes",
  "PrecedesEqual",
  "PrecedesSlantEqual",
  "PrecedesTilde",
  "ProcessDirectory",
  "ProcessEnvironment",
  "Proportion",
  "Proportional",
  "RemoteInputFiles",
  "RemoteProviderSettings",
  "RestartInterval",
  "ReverseElement",
  "ReverseEquilibrium",
  "ReverseUpEquilibrium",
  "RightArrow",
  "RightArrowBar",
  "RightArrowLeftArrow",
  "RightDownTeeVector",
  "RightDownVector",
  "RightDownVectorBar",
  "RightTee",
  "RightTeeArrow",
  "RightTeeVector",
  "RightTriangle",
  "RightTriangleBar",
  "RightTriangleEqual",
  "RightUpDownVector",
  "RightUpTeeVector",
  "RightUpVector",
  "RightUpVectorBar",
  "RightVector",
  "RightVectorBar",
  "ScheduledTask",
  "SechDistribution",
  "SetCookies",
  "SetSystemModel",
  "SharingList",
  "ShortDownArrow",
  "ShortLeftArrow",
  "ShortRightArrow",
  "ShortUpArrow",
  "Skeleton",
  "SkewNormalDistribution",
  "SmallCircle",
  "SourceLink",
  "Square",
  "SquareIntersection",
  "SquareSubset",
  "SquareSubsetEqual",
  "SquareSuperset",
  "SquareSupersetEqual",
  "SquareUnion",
  "Star",
  "StringSkeleton",
  "SubMinus",
  "SubPlus",
  "SubStar",
  "Subscript",
  "Subset",
  "SubsetEqual",
  "Subsuperscript",
  "Succeeds",
  "SucceedsEqual",
  "SucceedsSlantEqual",
  "SucceedsTilde",
  "SuchThat",
  "SuperDagger",
  "SuperMinus",
  "SuperPlus",
  "SuperStar",
  "Superscript",
  "Superset",
  "SupersetEqual",
  "SystemModel",
  "SystemModelCalibrate",
  "SystemModelExamples",
  "SystemModelLinearize",
  "SystemModelMeasurements",
  "SystemModelParametricSimulate",
  "SystemModelPlot",
  "SystemModelReliability",
  "SystemModelSimulate",
  "SystemModelSimulateSensitivity",
  "SystemModelSimulationData",
  "SystemModelSurrogate",
  "SystemModelSurrogateTrain",
  "SystemModelUncertaintyPlot",
  "SystemModeler",
  "SystemModels",
  "Therefore",
  "Tilde",
  "TildeEqual",
  "TildeFullEqual",
  "TildeTilde",
  "URLResponseTime",
  "UnderBar",
  "Underoverscript",
  "Underscript",
  "Uninstall",
  "UnionPlus",
  "UpArrow",
  "UpArrowBar",
  "UpArrowDownArrow",
  "UpDownArrow",
  "UpEquilibrium",
  "UpTee",
  "UpTeeArrow",
  "UpdatePacletSites",
  "UpperLeftArrow",
  "UpperRightArrow",
  "VarianceEstimatorFunction",
  "Vee",
  "VerticalBar",
  "VerticalSeparator",
  "VerticalTilde",
  "VonMisesDistribution",
  "Wedge",
  "MarchenkoPasturDistribution",
  "WignerSemicircleDistribution",
];

static UNPROTECTED_BUILTINS_HASH: LazyLock<HashSet<&'static str>> =
  LazyLock::new(|| UNPROTECTED_BUILTINS.iter().copied().collect());

/// True if Wolfram leaves `name` unprotected even though it is a built-in.
fn is_unprotected_builtin(name: &str) -> bool {
  UNPROTECTED_BUILTINS_HASH.contains(&name)
}

/// Returns the built-in attributes for a given symbol name.
/// Attributes are returned in alphabetical order, matching wolframscript output.
pub fn get_builtin_attributes(name: &str) -> Attributes {
  // The table is fixed, and asked for on every call that is evaluated, so
  // each name's answer is computed once.
  thread_local! {
    static CACHE: std::cell::RefCell<rustc_hash::FxHashMap<String, Attributes>> =
      std::cell::RefCell::new(rustc_hash::FxHashMap::default());
  }
  if let Some(hit) = CACHE.with(|c| c.borrow().get(name).copied()) {
    return hit;
  }
  let attrs = compute_builtin_attributes(name);
  CACHE.with(|c| c.borrow_mut().insert(name.to_string(), attrs));
  attrs
}

/// The attributes wolframscript gives every `System`` symbol, read from
/// `builtin_attributes.txt`: those of a fresh kernel, and for a symbol that
/// is only an autoload stub there (`{Protected, ReadProtected}`) also the
/// evaluation attributes its loaded definition brings, which already apply
/// to its first call (`NumberExpand` threads, `Plot` holds).
static WOLFRAM_ATTRIBUTES: LazyLock<rustc_hash::FxHashMap<&'static str, u32>> =
  LazyLock::new(|| {
    let parse = |attrs: &str| {
      attrs
        .split_whitespace()
        .fold(0, |m, a| m | Attributes::mask(a))
    };
    let stub = Attributes::Protected | Attributes::ReadProtected;
    include_str!("builtin_attributes.txt")
      .lines()
      .filter(|l| !l.starts_with('#'))
      .filter_map(|l| {
        let mut columns = l.split('\t');
        let name = columns.next()?;
        let fresh = parse(columns.next()?);
        let loaded = columns.next().map_or(fresh, parse);
        let mask = if fresh == stub {
          fresh | (loaded & (WOLFRAM_EVALUATION_ATTRIBUTES | N_HOLD_ATTRIBUTES))
        } else {
          fresh
        };
        Some((name, mask))
      })
      .collect()
  });

/// Whether wolframscript marks the built-in `name` Listable (once its
/// definition is loaded); `None` for a symbol it does not know.
pub fn wolfram_marks_listable(name: &str) -> Option<bool> {
  WOLFRAM_ATTRIBUTES
    .get(name)
    .map(|&mask| mask & Attributes::Listable != 0)
}

/// The evaluation attributes taken from wolframscript when Woxi's table
/// lacks them: threading, numeric and algebraic properties. (Holding is
/// not: Woxi's implementations are written against their own holds.)
const WOLFRAM_EVALUATION_ATTRIBUTES: u32 = Attributes::Listable
  | Attributes::NumericFunction
  | Attributes::Flat
  | Attributes::OneIdentity
  | Attributes::Orderless;

const N_HOLD_ATTRIBUTES: u32 =
  Attributes::NHoldAll | Attributes::NHoldFirst | Attributes::NHoldRest;

/// The attributes that only describe a symbol (and steer `Definition` and
/// assignments), as opposed to those that drive how its arguments are
/// evaluated, by the evaluator or by `N`.
const INFORMATIONAL_ATTRIBUTES: u32 = Attributes::Protected
  | Attributes::ReadProtected
  | Attributes::Locked
  | Attributes::Constant
  | Attributes::NonThreadable
  | Attributes::Stub
  | Attributes::Temporary;

/// A built-in's attributes: the informational ones as wolframscript gives
/// them in a fresh kernel, and the evaluation ones (holding, threading,
/// flattening, sorting, `NumericFunction`, `NHold*`) from Woxi's own
/// table, which its evaluator is written against.
fn compute_builtin_attributes(name: &str) -> Attributes {
  let legacy = legacy_builtin_attributes(name).to_u32();
  if crate::evaluator::is_builtin_symbol(name)
    && let Some(&mask) = WOLFRAM_ATTRIBUTES.get(name)
  {
    let mut evaluation = (legacy & !INFORMATIONAL_ATTRIBUTES)
      | (mask & WOLFRAM_EVALUATION_ATTRIBUTES);
    if legacy & N_HOLD_ATTRIBUTES == 0 {
      evaluation |= mask & N_HOLD_ATTRIBUTES;
    }
    return Attributes::new(evaluation | (mask & INFORMATIONAL_ATTRIBUTES));
  }
  Attributes::new(legacy)
}

fn legacy_builtin_attributes(name: &str) -> Attributes {
  use Attributes as A;
  let mask = match name {
    // Arithmetic operators
    "Plus" | "Times" =>
      A::Flat |
      A::Listable |
      A::NumericFunction |
      A::OneIdentity |
      A::Orderless |
      A::Protected
    ,
    "GCD" | "LCM" => {
      A::Flat | A::Listable | A::OneIdentity | A::Orderless | A::Protected
    }
    // Listable built-ins whose attributes follow wolframscript (checked
    // against Attributes[…] there).
    "Factor" | "Together" | "Apart" | "Cancel" | "Coefficient" | "IntervalMemberQ" | "ExpToTrig" | "TrigToExp" | "StringReverse" | "PossibleZeroQ" | "QuotientRemainder" | "ExtendedGCD" | "CreateDirectory" | "BooleanConvert" | "PolynomialGCD" | "TrigFactor" | "RealExponent" | "RootApproximant" | "IrreduciblePolynomialQ" | "MantissaExponent" | "BooleanMinimize" | "PolynomialLCM" | "NumeratorDenominator" | "UnitDimensions" | "EulerE" | "AlgebraicNumberNorm" | "AlgebraicNumberTrace" | "Decompose" | "FromRomanNumeral" | "RootOfUnityQ" | "AlgebraicIntegerQ" | "AudioChannels" | "NumberFieldSignature" | "AlgebraicUnitQ" | "NumberFieldDiscriminant" | "AudioType" | "AlgebraicNumberDenominator" | "QuadraticIrrationalQ" | "EdgeWeightedGraphQ" | "VertexWeightedGraphQ" => A::Listable | A::Protected,
    "RiemannR" | "KelvinKei" | "KelvinKer" | "RiemannSiegelZ" | "RiemannSiegelTheta" | "HankelH1" | "HankelH2" | "PrimeZetaP" | "DirichletEta" | "RamanujanTauL" | "NevilleThetaS" | "RamanujanTauZ" | "NevilleThetaC" | "NevilleThetaD" | "NevilleThetaN" | "PolygonalNumber" | "LogBarnesG" | "RamanujanTauTheta" | "ErlangC" | "FresnelF" | "FresnelG" | "ErlangB" | "OwenT" | "ScorerHi" | "ScorerGi" | "AlternatingFactorial" | "DirichletBeta" | "DirichletLambda" | "MarcumQ" | "CoulombF" | "CoulombG" | "CoulombH1" | "CoulombH2" => A::Listable | A::NumericFunction | A::Protected | A::ReadProtected,
    "Subtract" | "Divide" | "Minus" | "SphericalHarmonicY" | "Hypergeometric2F1Regularized" | "QPochhammer" | "Ramp" | "HurwitzLerchPhi" | "QBinomial" | "QGamma" | "HammingWindow" | "HannWindow" | "KaiserWindow" | "BlackmanWindow" | "DirichletWindow" | "BlackmanHarrisWindow" | "CosineWindow" | "TukeyWindow" | "BartlettWindow" | "BlackmanNuttallWindow" | "GaussianWindow" | "CauchyWindow" | "ConnesWindow" | "PoissonWindow" | "WelchWindow" | "NuttallWindow" | "BartlettHannWindow" | "ParzenWindow" | "BohmanWindow" | "ExactBlackmanWindow" | "FlatTopWindow" | "KaiserBesselWindow" | "LanczosWindow" | "AiryAiPrime" | "AiryBiPrime" | "CarlsonRE" => A::Listable | A::NumericFunction | A::Protected,
    "DiracDelta" | "HeavisideTheta" => A::Listable | A::Orderless | A::Protected,
    // Threading without NumericFunction; the bitwise combinators are also
    // Flat, OneIdentity and Orderless (from builtin_attributes.txt).
    "BitLength" | "BitAnd" | "BitOr" | "BitXor" | "BitNot" | "BitShiftRight"
    | "BitShiftLeft" | "ReIm" => A::Listable | A::Protected,
    "DirectedInfinity" | "NorlundB" | "Fibonorial" => A::Listable | A::Protected | A::ReadProtected,
    "EllipticThetaPrime" | "MathieuCharacteristicA" | "MathieuC" | "MathieuS" | "MathieuCharacteristicB" | "MathieuCPrime" | "MathieuSPrime" => A::Listable | A::NHoldFirst | A::NumericFunction | A::Protected,
    "MessageList" => A::Listable | A::NHoldFirst | A::Protected,
    "Composition" => A::Flat | A::OneIdentity | A::Protected,
    "Power" => A::Listable | A::NumericFunction | A::OneIdentity | A::Protected,
    "Max" | "Min" =>
      A::Flat |
      A::NumericFunction |
      A::OneIdentity |
      A::Orderless |
      A::Protected
    ,

    // Trigonometric and math functions (Listable + NumericFunction + Protected)
    "Sin"
    | "Cos"
    | "Tan"
    | "Cot"
    | "Sec"
    | "Csc"
    | "Sinh"
    | "Cosh"
    | "Tanh"
    | "Coth"
    | "Sech"
    | "Csch"
    | "ArcSinh"
    | "ArcCosh"
    | "ArcTanh"
    | "ArcCoth"
    | "ArcSech"
    | "ArcCsch"
    | "Log" | "Log10" | "Log2"
    | "Sqrt"
    | "Abs"
    | "Sign"
    | "Floor"
    | "Ceiling"
    | "Round"
    | "IntegerPart"
    | "FractionalPart"
    | "Gamma"
    | "LogGamma"
    | "Pochhammer"
    | "Factorial"
    | "Factorial2"
    | "Subfactorial"
    | "QFactorial"
    | "Erf"
    | "Erfc"
    | "Erfi"
    | "DawsonF"
    | "InverseErf" | "InverseErfc" // Listable delayed
    | "Beta"
    | "Zeta"
    | "HurwitzZeta"
    | "PolyGamma"
    | "Hypergeometric0F1"
    | "Hypergeometric0F1Regularized"
    | "Hypergeometric1F1"
    | "Hypergeometric2F1"
    | "HypergeometricU"
    | "WhittakerM"
    | "WhittakerW"
    | "BesselJ"
    | "BesselY"
    | "BesselI"
    | "BesselK"
    | "EllipticK"
    | "EllipticE"
    | "EllipticF"
    | "LegendreP"
    | "LegendreQ"
    | "PolyLog"
    | "LerchPhi"
    | "ExpIntegralEi"
    | "ExpIntegralE"
    | "ChebyshevT"
    | "ChebyshevU"
    | "GegenbauerC"
    | "LaguerreL"
    | "LogIntegral"
    | "HermiteH"
    | "Conjugate"
    | "Re"
    | "Im"
    | "Arg"
    | "Gudermannian"
    | "InverseGudermannian"
    | "Sinc"
    | "Haversine"
    | "InverseHaversine"
    | "FresnelC"
    | "FresnelS"
    | "ProductLog"
    | "DigitCount"
    | "BetaRegularized"
    | "InverseBetaRegularized"
    | "GammaRegularized"
    | "InverseGammaRegularized"
    | "Hypergeometric1F1Regularized"
    | "Mod" | "Quotient" | "Binomial" | "PascalBinomial"
    | "JacobiP" | "JacobiZeta"
    | "CarlsonRC" | "CarlsonRD" | "CarlsonRF" | "CarlsonRG" | "CarlsonRJ"
    | "EllipticPi"
    | "FactorialPower"
    | "LogisticSigmoid"
    | "RealSign"
    | "RealAbs" => {
      A::Listable | A::NumericFunction | A::Protected
    }

    // NumericFunction + Protected
    "Clip" => A::NumericFunction | A::Protected,

    // NumericFunction + Protected + ReadProtected
    "SinDegrees" | "CosDegrees" | "TanDegrees"
    | "SecDegrees" | "CscDegrees" | "CotDegrees"
    | "ArcSinDegrees" | "ArcCosDegrees" | "ArcTanDegrees"
    | "ArcCotDegrees" | "ArcSecDegrees" | "ArcCscDegrees"
    | "WeierstrassP" | "InverseWeierstrassP" | "WeierstrassPPrime"
    | "Rescale" => {
      A::NumericFunction | A::Protected | A::ReadProtected
    }

    // Listable + Orderless + Protected
    "CoprimeQ" => A::Listable | A::Orderless | A::Protected,

    // Listable + Protected + ReadProtected
    "Divisible"
    | "ThueMorse"
    | "RamanujanTau"
    | "NextPrime" // not Listable in wolframscript.
    // The rest of these have Listable delayed till first use in wolframscript.
    | "FiniteAbelianGroupCount" | "FiniteGroupCount"
    | "KroneckerSymbol"
    | "SquaresR"
    | "PrimePowerQ"
    | "MangoldtLambda"
    | "IntegerReverse"
    | "DigitSum"
    | "RudinShapiro" => A::Listable | A::Protected | A::ReadProtected,

    // Listable + NumericFunction + Protected + ReadProtected
    "Exp"
    | "AiryAi" | "AiryBi"
    | "BesselJZero" | "BesselYZero"
    | "ArcSin" | "ArcCos" | "ArcTan"
    | "ArcCot" | "ArcSec" | "ArcCsc"
    | "JacobiAmplitude" | "JacobiEpsilon"
    | "JacobiDN" | "JacobiSN" | "JacobiCN"
    | "JacobiSC" | "JacobiDC" | "JacobiCD"
    | "JacobiSD" | "JacobiCS" | "JacobiDS"
    | "JacobiNS" | "JacobiND" | "JacobiNC"
    | "InverseJacobiCN" | "InverseJacobiSN" | "InverseJacobiDN"
    | "InverseJacobiCD" | "InverseJacobiSC" | "InverseJacobiCS"
    | "InverseJacobiSD" | "InverseJacobiDS" | "InverseJacobiNS"
    | "InverseJacobiNC" | "InverseJacobiND" | "InverseJacobiDC"
    | "StruveH" | "StruveL"
    | "ParabolicCylinderD"
    | "AngerJ" | "WeberE"
    | "SphericalBesselJ" | "SphericalBesselY"
    | "SphericalHankelH1" | "SphericalHankelH2"
    | "SinIntegral" | "CosIntegral"
    | "SinhIntegral" | "CoshIntegral"
    | "HarmonicNumber" | "HyperHarmonicNumber" | "AlternatingHarmonicNumber"
    | "KelvinBei" | "KelvinBer" | "ModularLambda"
    | "KleinInvariantJ" | "MittagLefflerE"
    | "Fibonacci" | "LucasL" | "Hyperfactorial" | "BarnesG"
    | "EllipticNomeQ" | "InverseEllipticNomeQ" | "DedekindEta"
    | "Surd" | "CubeRoot"
    | "CatalanNumber" | "ZernikeR" => {
      A::Listable | A::NumericFunction | A::Protected | A::ReadProtected
    }
    "ArithmeticGeometricMean" =>
      A::Listable |
      A::NumericFunction |
      A::Orderless |
      A::Protected |
      A::ReadProtected
    ,
    "Multinomial" => {
      A::Listable | A::NumericFunction | A::Orderless | A::Protected
    }

    // Listable + Protected
    "Range" | "IntegerDigits" | "RealDigits"
    | "IntegerString"
    | "StringLength" | "Characters" | "ToUpperCase" | "ToLowerCase"
    | "Boole" | "Positive" | "Negative" | "NonPositive" | "NonNegative"
    | "EvenQ" | "OddQ" | "PrimeQ"
    | "Cyclotomic" | "PartitionsP" | "PartitionsQ"
    | "StirlingS1" | "StirlingS2" | "MixedFractionParts"
    | "AbsArg" | "Divisors" | "PrimitiveRoot"
    | "Numerator" | "Denominator" | "MoebiusMu"
    | "CompositeQ" | "RomanNumeral" | "FactorInteger"
    | "Resultant" | "Unitize" | "FactorSquareFree"
    | "PrimePi" | "BitGet" | "BitSet" | "BitClear" | "PowerMod"
    | "JacobiSymbol" | "IntegerExponent" | "CarmichaelLambda"
    | "IntegerLength" | "ContinuedFraction" | "MinimalPolynomial"
    | "Discriminant" | "BernoulliB" | "Prime" | "EulerPhi"
    | "ToExpression" | "Exponent" => A::Listable | A::Protected,

    // HoldAllComplete + Protected
    "HoldComplete" | "HoldCompleteForm" | "Unevaluated" | "Association"
    | "PreemptProtect" => A::HoldAllComplete | A::Protected,

    // HoldAllComplete + Protected + ReadProtected
    "InterpretationBox" | "ParametricFunction" => {
      A::HoldAllComplete | A::Protected | A::ReadProtected
    }

    // HoldAll + Protected
    "Hold" | "HoldForm" | "HoldPattern" | "Table" | "Do" | "While" | "For"
    | "AbortProtect"
    | "Module" | "DynamicModule" | "Block" | "With"
    | "Trace" | "TraceScan" | "TracePrint"
    | "Defer" | "Compile" | "CompiledFunction" | "Which"
    | "Clear" | "ClearAll" | "Condition" | "Off" | "On"
    | "TimeConstrained" | "MemoryConstrained" | "TagUnset" | "NProduct"
    | "Monitor" | "WhenEvent"
    | "Definition" | "FullDefinition" | "Quiet"
    | "OwnValues" | "DownValues" | "SubValues" | "UpValues"
    | "Protect" | "Unprotect"
    | "$Aborted" | "$Failed"
    | "NIntegrate"
    | "DefaultValues" | "FormatValues" | "NValues" | "Messages"
    // Function is HoldAll + Protected
    | "Function"
    // FindRoot holds its iterator `{var, x0}` so the variable name doesn't
    // get substituted by an OwnValue before the iteration starts.
    | "FindRoot"
    // The FindMinimum family holds its arguments too; they are evaluated
    // on entry, and an unevaluated call shows them as written.
    | "FindMinimum" | "FindMaximum" | "FindMinValue" | "FindMaxValue"
    | "FindArgMin" | "FindArgMax"
    // MaxMemoryUsed[expr] measures the evaluation of its held argument.
    | "MaxMemoryUsed"
    // Play samples its held expression over the held range.
    | "Play"
    // ImplicitRegion checks its count before it evaluates its arguments.
    | "ImplicitRegion"
    // Lookup reads its subject, then its key, and evaluates a default only
    // when a key is missing.
    | "Lookup" => A::HoldAll | A::Protected,

    // HoldAllComplete
    // Assert is the odd one out: wolframscript reports HoldAllComplete and
    // no Protected at all.
    "Assert"
    // MakeBoxes: HoldAllComplete only (matches wolframscript)
    | "MakeBoxes" => A::HoldAllComplete,

    // Manipulate: Protected + ReadProtected (matches wolframscript).
    // Wolfram does NOT expose HoldAll on Manipulate even though it
    // holds its body and variable specs in practice — the hold
    // behavior is implemented by the kernel internally (and in Woxi
    // by the explicit name-match in core_eval.rs), not via the
    // attribute. Adding HoldAll here would diverge from `Attributes[
    // Manipulate]` in wolframscript without changing semantics.
    // Animate likewise (it evaluates to a Manipulate).
    "Manipulate" | "Animate" | "Convert`TeX`ExpressionToTeX" => {
      A::Protected | A::ReadProtected
    }
    // Control: Protected (matches wolframscript). Like Manipulate it holds
    // its argument via the explicit name-match in core_eval.rs rather than a
    // HoldAll attribute.
    "Control" => A::Protected,
    // GeometricScene: Protected + ReadProtected (matches wolframscript). Like
    // Manipulate it holds its arguments via the explicit name-match in
    // core_eval.rs rather than a HoldAll attribute.
    "GeometricScene" => A::Protected | A::ReadProtected,
    "ChartElementData" => A::Protected | A::ReadProtected,
    "LeviCivitaTensor" => A::Protected | A::ReadProtected,
    // The moment functions and their formal-symbol evaluator.
    "Moment" | "CentralMoment" | "Cumulant" | "FactorialMoment"
    | "MomentEvaluate" => A::Protected | A::ReadProtected,
    // Parallel* combinators: Protected + ReadProtected. This matches a COLD
    // wolframscript kernel — these functions autoload lazily, so a fresh query
    // returns the {Protected, ReadProtected} stub. Once the Parallel subsystem
    // initializes (e.g. after any ParallelDo runs) wolframscript swaps in the
    // real {HoldAll, Protected} definition. There is no single stable reference;
    // do not "fix" this to {HoldAll, Protected} (it has been flip-flopped
    // twice). Like Manipulate, they hold their body via the explicit name-match
    // in core_eval.rs rather than a HoldAll attribute.
    "ParallelDo"
    | "ParallelTable" | "ParallelSum" | "ParallelProduct"
    | "ParallelMap" | "ParallelArray" | "ParallelCombine"
    | "ParallelSelect" | "ParallelCases"
    | "ParallelSubmit" => A::Protected | A::ReadProtected,

    // The function plots hold their bodies and iterators (checked against
    // wolframscript). Most are also held by name in `core_eval.rs`; the
    // attribute keeps the ones Woxi does not draw yet from evaluating their
    // body with the plot variables free.
    "Plot" | "AbsArgPlot" | "BodePlot"
    | "ComplexContourPlot" | "ComplexPlot" | "ComplexPlot3D"
    | "ComplexRegionPlot" | "ComplexStreamPlot" | "ComplexVectorPlot"
    | "ContourPlot" | "ContourPlot3D" | "DensityPlot" | "DensityPlot3D"
    | "DiscretePlot" | "DiscretePlot3D" | "LineIntegralConvolutionPlot"
    | "ListVectorDisplacementPlot" | "ListVectorDisplacementPlot3D"
    | "LogLinearPlot" | "LogLogPlot" | "LogPlot" | "NicholsPlot"
    | "NumberLinePlot" | "NyquistPlot" | "ParametricPlot"
    | "ParametricPlot3D" | "PolarPlot" | "ReImPlot" | "RegionPlot"
    | "RegionPlot3D" | "RevolutionPlot3D" | "RootLocusPlot"
    | "SingularValuePlot" | "SliceContourPlot3D" | "SliceDensityPlot3D"
    | "SliceVectorPlot3D" | "SphericalPlot3D" | "StreamDensityPlot"
    | "StreamPlot" | "StreamPlot3D" | "VectorDensityPlot"
    | "VectorDisplacementPlot" | "VectorDisplacementPlot3D" | "VectorPlot"
    | "VectorPlot3D" => A::HoldAll | A::Protected | A::ReadProtected,

    // HoldAll + Locked + Protected
    "Remove" => A::HoldAll | A::Locked | A::Protected,

    // The legacy package's samplers hold the field they sample (and are
    // not Protected).
    "VectorFieldPlots`VectorFieldPlot" | "VectorFieldPlots`PolyaFieldPlot" => {
      A::HoldFirst
    }

    // HoldFirst + Protected + ReadProtected
    "MessageName" | "Increment" | "Decrement" | "PreIncrement"
    | "PreDecrement" | "Unset"
    // Dynamic holds its displayed expression (Attributes[Dynamic] =
    // {HoldFirst, Protected, ReadProtected}). Without this, `Dynamic[
    // data[[i, j]]]` collapses to the cell's value and loses the reference
    // an interactive control (e.g. a Checkbox) needs to write back to.
    | "Dynamic"
    // Once looks at its persistence location before evaluating.
    | "Once"
    | "Enclose" => A::HoldFirst | A::Protected | A::ReadProtected,

    // HoldFirst + Protected
    "Message" | "AddTo" | "SubtractFrom" | "TimesBy" | "DivideBy"
    | "ClearAttributes" | "AssociateTo" | "KeyDropFrom" | "Inactivate"
    | "AppendTo" | "PrependTo"
    // Refresh has HoldFirst in wolframscript, but this breaks tests so fix later.
    // | "Refresh"
    // `Context` reports the context a *symbol* belongs to, so it must not
    // look at the symbol's value: `x = 1; Context[x]` is `Global``.
    | "Context"
    // `BlockRandom` only holds the body it localizes
    // the generator state around; its trailing options (`RandomSeeding -> …`)
    // are evaluated like any other option list.
    | "BlockRandom"
    | "Catch" | "Pattern" | "SetAttributes"
    | "ApplyTo" | "KnownUnitQ" | "Stack" => A::HoldFirst | A::Protected,

    "Set" | "UpSet"
    | "RepeatedTiming" => A::HoldFirst | A::Protected | A::SequenceHold,

    "SetDelayed" | "TagSetDelayed" | "UpSetDelayed"
    | "AbsoluteTiming" | "Timing" 
    | "TagSet" => A::HoldAll | A::Protected | A::SequenceHold,

    // HoldRest + Protected
    "If" | "PatternTest" | "Save"
    // Switch evaluates its first argument and then
    // each pattern in turn; First and Last hold their default so it is only
    // evaluated when there is no element to return.
    | "Switch" | "First" | "Last"
    | "FirstPosition" | "SelectFirst" | "FirstCase"
    | "Assuming" => A::HoldRest | A::Protected,

    // `Button[label, action]` holds its action: the action is what happens
    // when the button is pressed, so merely building or displaying the
    // button must not run it.
    "Button" => A::HoldRest | A::Protected | A::ReadProtected,
    "Rule" => A::Protected | A::SequenceHold,
    "RuleDelayed" => A::HoldRest | A::Protected | A::SequenceHold,

    // And / Or: Flat + HoldAll + OneIdentity + Protected
    "And" | "Or" => A::Flat | A::HoldAll | A::OneIdentity | A::Protected,
    "Xor" => A::Flat | A::OneIdentity | A::Orderless | A::Protected,
    "Equivalent" | "Majority" | "Xnor" => A::Orderless | A::Protected,
    "UnitStep" => {
      A::Listable | A::NumericFunction | A::Orderless | A::Protected
    }
    // Nand / Nor short-circuit like And / Or, so they hold their arguments.
    "Nand" | "Nor" => A::HoldAll | A::Protected,

    // Flat + OneIdentity + Protected
    "Dot" | "NonCommutativeMultiply" => {
      A::Flat | A::OneIdentity | A::Protected
    }

    // Constants
    "Pi" | "E" | "Degree" => {
      A::Constant | A::Protected | A::ReadProtected
    }
    "EulerGamma" | "GoldenRatio" | "Catalan" | "MachinePrecision"
    | "Khinchin" | "Glaisher" | "GoldenAngle" => {
      A::Constant | A::Protected
    }
    "ChampernowneNumber" => {
      A::Constant | A::Listable | A::NHoldFirst | A::NumericFunction | A::Protected | A::ReadProtected
    }

    "I" => A::Locked | A::Protected | A::ReadProtected,

    "EllipticExp"
    | "EllipticLog"
    | "Infinity"
    | "InputString"
    | "InverseSeries"
    | "PlotRange"
    | "MatrixForm"
    | "Show"
    | "ListPlot3D"
    // The list plots and charts are ReadProtected, like the function plots.
    | "ListPlot"
    | "ListLinePlot"
    | "ListLogPlot"
    | "ListContourPlot"
    | "ListDensityPlot"
    | "BarChart"
    | "Histogram"
    | "PieChart"
    | "Input"
    | "SeriesData"
    | "RunThrough"
    | "AbsolutePointSize"
    | "Entity"
    | "SquareWave"
    | "TriangleWave"
    | "SawtoothWave"
    | "GeneratingFunction"
    | "ExponentialGeneratingFunction"
    | "ScalingTransform"
    | "ReflectionTransform"
    | "ShearingTransform"
    | "AffineTransform"
    | "NetGraph"
    | "FunctionInterpolation"
    | "CMYKColor" => {
      A::Protected | A::ReadProtected
    }

    // NHoldRest
    "Subscript" => A::NHoldRest,
    // N leaves the point indices of the primitives integers
    // (`Normal[N[PolyhedronData["Cube", "Faces"]]]`).
    "GraphicsComplex" => A::NHoldRest | A::Protected,
    "Superscript" => A::NHoldRest | A::ReadProtected,
    "EngineeringForm" | "NumberForm" | "AccountingForm" | "PercentForm" => {
      A::NHoldRest | A::Protected
    }

    // Listable + NHoldAll + Protected
    "DivisorSigma" => A::Listable | A::NHoldAll | A::Protected,

    // NHoldAll + Protected
    "SlotSequence" => A::NHoldAll | A::Protected,

    // NHoldAll + Protected + ReadProtected
    "DifferenceRoot" => A::NHoldAll | A::Protected | A::ReadProtected,

    // Listable + NHoldFirst + NumericFunction + Protected
    "EllipticTheta" => A::Listable | A::NHoldFirst | A::NumericFunction | A::Protected,

    // Listable + NHoldFirst + NumericFunction + Protected + ReadProtected
    "ZetaZero" | "AiryAiZero" | "AiryBiZero" => {
      A::Listable
        | A::NHoldFirst
        | A::NumericFunction
        | A::Protected
        | A::ReadProtected
    }

    // Listable + NHoldFirst + Protected
    "In" | "Out" => A::Listable | A::NHoldFirst | A::Protected,

    // Listable + NHoldAll + Protected + ReadProtected
    "DirichletL" => A::Listable | A::NHoldFirst | A::Protected | A::ReadProtected,

    // Listable + NHoldFirst + Protected + ReadProtected
    "BellB" | "StieltjesGamma" => {
      A::Listable | A::NHoldFirst | A::Protected | A::ReadProtected
    }

    // Locked + Protected (matches wolframscript: these symbols cannot be
    // unprotected).
    "List" | "Symbol"
    | "True" | "False"
    | "$System" | "$Version" | "$VersionNumber"
    | "Locked" => A::Locked | A::Protected,

    // HoldAll + Protected + ReadProtected
    // Sum and Product hold their body and iterator so the iteration
    // variable is not substituted by an OwnValue before the sum starts.
    "Sum" | "Product"
    | "Piecewise" | "ValueQ"
    // ControlActive evaluates only the form it shows.
    | "ControlActive"
    // ForAll and Exists evaluate their bodies with the variables blocked.
    | "ForAll" | "Exists"
    | "ContinuedFractionK" | "GraphPropertyDistribution"
    // Plot3D and Confirm* don't have HoldAll in wolframscript
    | "Plot3D"
    | "Confirm" | "ConfirmBy" | "ConfirmMatch" | "ConfirmAssert"
    | "ConfirmQuiet"
    | "CompoundExpression" => A::HoldAll | A::Protected | A::ReadProtected,

    // HoldAll + Listable + Protected
    "Attributes" => A::HoldAll | A::Listable | A::Protected,

    // Flat + OneIdentity + Protected
    "Join" | "StringJoin" | "StringExpression" => A::Flat | A::OneIdentity | A::Protected,
    "Union" | "Intersection" => {
      A::Flat | A::OneIdentity | A::Protected | A::ReadProtected
    }
    "Part" => A::NHoldRest | A::Protected | A::ReadProtected,
    "Slot" => A::NHoldAll | A::Protected,

    // Protected + ReadProtected
    "D" | "Limit" | "Mean" | "Median" | "Variance" | "Missing" => {
      A::Protected | A::ReadProtected
    }

    // NonThreadable + Protected
    "MatrixPower" | "MatrixExp" | "MatrixFunction" => {
      A::NonThreadable | A::Protected
    }

    // NHoldAll + Protected + ReadProtected
    // `C` is the default generated-parameter symbol of DSolve, RSolve,
    // Reduce, Solve, … (`C[1]`, `C[2]`, …), so it is a protected built-in
    // even though it is a bare single letter.
    // `Root[f, k, 0]`: N evaluates the root itself, never its index.
    "C" | "InverseFunction" | "Root" => {
      A::NHoldAll | A::Protected | A::ReadProtected
    }
    // `Derivative[n][f][x]`: N and SetPrecision never touch the order `n`
    // (`SetPrecision[x'[t] == 1, 8]` keeps `Derivative[1]`, so NDSolve still
    // sees a differential equation). Like `CircleTimes`, it stays
    // unprotected so user code can define derivatives.
    "Derivative" => A::NHoldAll,
    "PrintTemporary" => A::Protected | A::ReadProtected,

    // Protected + ReadProtected (additional)
    "Sound"
    | "Padding"
    | "Cells"
    | "PointLegend"
    | "Cuboid"
    | "Raster"
    | "InterpolatingFunction"
    | "BezierFunction"
    | "BSplineFunction"
    | "WignerD" | "PfaffianDet"
    | "Information"
    | "Reals"
    | "Thick"
    | "Thin"
    | "Dashed"
    | "Dotted"
    | "DotDashed"
    | "Integrate" => {
      A::Protected | A::ReadProtected
    }

    // Any other known built-in defaults to Protected, matching Wolfram, which
    // protects every `System`` symbol except those in `UNPROTECTED_BUILTINS`.
    // Unknown symbols have no attributes.
    // A standard package's symbol is protected only when the package
    // protects it: Combinatorica does, PolyhedronOperations,
    // ComputationalGeometry and GraphUtilities do not (a Demonstration that
    // saved its own definition of `PolyhedronOperations\`Stellate` loads).
    _ if name.contains('`') => {
      if name.starts_with("Combinatorica`")
        && crate::evaluator::is_builtin_symbol(name)
      {
        A::Protected
      } else {
        A::None
      }
    }
    _ => {
      if crate::evaluator::is_builtin_symbol(name)
        && !is_unprotected_builtin(name)
      {
        A::Protected
      } else {
        A::None
      }
    }
  };
  Attributes::new(mask)
}

/// Extract a symbol name from `Expr::Identifier(name)` or
/// `Expr::Constant(name)` (constants like Pi/E are parsed as `Expr::Constant`
/// so handlers that take "any symbol" must accept both).
fn symbol_name(e: &Expr) -> Option<String> {
  match e {
    Expr::Identifier(n) | Expr::Constant(n) => Some(n.clone()),
    _ => None,
  }
}

/// The symbols `Protect`/`Unprotect` address. Besides a symbol they take a
/// string naming one — or a name pattern such as `"System`Cell*"`, matched
/// the way `Names` matches it — and a list of any of those.
fn protect_targets(args: &[Expr]) -> Vec<String> {
  let mut names = Vec::new();
  for arg in args {
    match arg {
      Expr::String(pattern) => {
        names.extend(crate::evaluator::contexts::names_matching(pattern));
      }
      Expr::List(items) => names.extend(protect_targets(items)),
      other => names.extend(symbol_name(other)),
    }
  }
  names
}

/// Whether the attributes of `name` are locked, by the system or the user.
fn has_locked_attributes(name: &str) -> bool {
  get_builtin_attributes(name).contains(Attributes::Locked)
    || crate::func_attrs_contains(name, Attributes::Locked)
}

/// The symbols of `names` whose attributes can be changed; a message names
/// each of the others.
fn with_unlocked_attributes(names: Vec<String>) -> Vec<String> {
  names
    .into_iter()
    .filter(|name| {
      let locked = has_locked_attributes(name);
      if locked {
        crate::emit_message(&format!(
          "Attributes::locked: Symbol {name} is locked."
        ));
      }
      !locked
    })
    .collect()
}

pub fn dispatch_attributes(
  name: &str,
  args: &[Expr],
) -> Option<Result<Expr, InterpreterError>> {
  match name {
    "SetAttributes" if args.len() == 2 => {
      // An attribute is a symbol, or a list of them.
      if !matches!(&args[1], Expr::Identifier(_) | Expr::List(_)) {
        crate::emit_message(&crate::syntax::format_message_with_expr(
          "SetAttributes::sym: Argument ",
          &args[1],
          " at position 2 is expected to be a symbol.",
        ));
        return Some(Ok(crate::helpers::unevaluated("SetAttributes", args)));
      }
      let func_names: Vec<String> = match &args[0] {
        Expr::List(items) => items.iter().filter_map(symbol_name).collect(),
        _ => symbol_name(&args[0]).map_or_default(|n| vec![n]),
      };
      let Some(attr) = get_attributes(&args[1]) else {
        return Some(Ok(null_expr()));
      };

      if !func_names.is_empty() {
        let func_names = with_unlocked_attributes(func_names);
        crate::FUNC_ATTRS.with(|m| {
          let mut attrs = m.borrow_mut();
          for func_name in &func_names {
            let mask = attr;
            attrs
              .entry(func_name.clone())
              .and_modify(|a| (*a).add(mask))
              .or_insert(Attributes::new(mask));
          }
        });
        // Re-adding a builtin attribute via SetAttributes prunes it from
        // the removed-tracking, so `Attributes[sym]` once again reports it.
        crate::FUNC_ATTRS_REMOVED.with(|m| {
          let mut removed = m.borrow_mut();
          let mask = attr;
          for func_name in &func_names {
            removed.entry(func_name.clone()).and_modify(|a| {
              (*a).remove(mask);
            });
          }
        });
        return Some(Ok(null_expr()));
      }
    }
    "ClearAttributes" if args.len() == 2 => {
      // Every attribute named must be a symbol.
      let bad_attribute = match &args[1] {
        Expr::List(items) => {
          items.iter().find(|i| !matches!(i, Expr::Identifier(_)))
        }
        Expr::Identifier(_) => None,
        other => Some(other),
      };
      if let Some(bad) = bad_attribute {
        crate::emit_message(&crate::syntax::format_message_with_expr(
          "ClearAttributes::sym: Argument ",
          bad,
          " at position 2 is expected to be a symbol.",
        ));
        return Some(Ok(crate::helpers::unevaluated("ClearAttributes", args)));
      }
      let func_names: Vec<String> = match &args[0] {
        Expr::List(items) => items.iter().filter_map(symbol_name).collect(),
        _ => symbol_name(&args[0]).map_or_default(|n| vec![n]),
      };
      let to_remove: Vec<String> = match &args[1] {
        Expr::Identifier(a) => vec![a.clone()],
        Expr::List(items) => items
          .iter()
          .filter_map(|item| {
            if let Expr::Identifier(a) = item {
              Some(a.clone())
            } else {
              None
            }
          })
          .collect(),
        _ => vec![],
      };
      if !func_names.is_empty() {
        let func_names = with_unlocked_attributes(func_names);
        crate::FUNC_ATTRS.with(|m| {
          let mut attrs = m.borrow_mut();
          let mask = Attributes::masks(&to_remove);
          for func_name in &func_names {
            attrs.entry(func_name.clone()).and_modify(|a| {
              (*a).remove(mask);
            });
          }
        });
        // Remove from builtin attributes via the removed-tracking, mirroring
        // how Unprotect handles the Protected attribute.
        crate::FUNC_ATTRS_REMOVED.with(|m| {
          let mut removed = m.borrow_mut();
          let mask = Attributes::masks(&to_remove);
          for func_name in &func_names {
            let builtin = get_builtin_attributes(func_name);
            let mask = mask & builtin.to_u32(); // ignore attributes not on builtin.
            if mask != 0 {
              removed
                .entry(func_name.clone())
                .and_modify(|a| (*a).add(mask))
                .or_insert(Attributes::new(mask));
            }
          }
        });
        return Some(Ok(null_expr()));
      }
    }
    "Protect" => {
      let mut protected_syms = Vec::new();
      for sym in protect_targets(args) {
        let sym = &sym;
        if has_locked_attributes(sym) {
          crate::emit_message(&format!(
            "Protect::locked: Symbol {sym} is locked."
          ));
          continue;
        }
        if crate::evaluator::pattern_matching::is_symbol_protected(sym) {
          continue;
        }
        // If Protected is a builtin attribute that was previously removed,
        // restore it by pruning FUNC_ATTRS_REMOVED. Otherwise add as a
        // user-set attribute.
        let builtin = get_builtin_attributes(sym);
        let was_builtin = builtin.contains(Attributes::Protected);
        if was_builtin {
          crate::FUNC_ATTRS_REMOVED.with(|m| {
            let mut removed = m.borrow_mut();
            removed.entry(sym.clone()).and_modify(|a| {
              (*a).remove(Attributes::Protected);
            });
          });
        } else {
          crate::FUNC_ATTRS.with(|m| {
            let mut attrs = m.borrow_mut();
            let mask = Attributes::Protected;
            attrs
              .entry(sym.clone())
              .and_modify(|a| (*a).add(mask))
              .or_insert(Attributes::new(mask));
          });
        }
        protected_syms.push(Expr::String(sym.clone()));
      }
      return Some(Ok(Expr::List(protected_syms.into())));
    }
    "Unprotect" => {
      let mut unprotected_syms = Vec::new();
      for sym in protect_targets(args) {
        let sym = &sym;
        if has_locked_attributes(sym) {
          crate::emit_message(&format!(
            "Protect::locked: Symbol {sym} is locked."
          ));
          continue;
        }
        // A symbol counts as Protected if either its builtin default
        // attributes or its user-stored attributes contain "Protected".
        let was_user_protected = crate::FUNC_ATTRS.with(|m| {
          let mut attrs = m.borrow_mut();
          if let Some(entry) = attrs.get_mut(sym) {
            let before = entry.to_u32();
            let after = before & !Attributes::Protected;
            if before == after {
              false
            } else {
              attrs.insert(sym.clone(), Attributes::new(after));
              true
            }
          } else {
            false
          }
        });
        let builtin = get_builtin_attributes(sym);
        let was_builtin_protected = builtin.contains(Attributes::Protected);
        if was_builtin_protected {
          crate::FUNC_ATTRS_REMOVED.with(|m| {
            let mut removed = m.borrow_mut();
            let mask = Attributes::Protected;
            removed
              .entry(sym.clone())
              .and_modify(|a| (*a).add(mask))
              .or_insert(Attributes::new(mask));
          });
        }
        if was_user_protected || was_builtin_protected {
          unprotected_syms.push(Expr::String(sym.clone()));
        }
      }
      return Some(Ok(Expr::List(unprotected_syms.into())));
    }
    "Clear" => {
      for arg in args {
        match arg {
          Expr::Identifier(sym) | Expr::Constant(sym) => {
            // A Protected symbol keeps its definitions; wolframscript
            // reports `Clear::wrsym` and moves on to the next argument.
            if crate::evaluator::pattern_matching::is_symbol_protected(sym) {
              crate::emit_message(&format!(
                "Clear::wrsym: Symbol {sym} is Protected."
              ));
              continue;
            }
            ENV.with(|e| e.borrow_mut().remove(sym));
            crate::FUNC_DEFS.with(|m| m.borrow_mut().remove(sym));
            crate::MEMO_VALUES.with(|m| m.borrow_mut().remove(sym));
          }
          Expr::String(pattern) => {
            for sym in matching_user_symbols(pattern) {
              ENV.with(|e| e.borrow_mut().remove(&sym));
              crate::FUNC_DEFS.with(|m| m.borrow_mut().remove(&sym));
              crate::MEMO_VALUES.with(|m| m.borrow_mut().remove(&sym));
            }
          }
          _ => {}
        }
      }
      return Some(Ok(null_expr()));
    }
    "ClearAll" => {
      // `ClearAll` is `Block`'s localization without the putting-back: take
      // every value the symbol has — own, down, sub, up, n, format, options,
      // messages, attributes — and drop the snapshot on the floor.
      let clear_one = |sym: &str| {
        drop(crate::evaluator::symbol_values::take_symbol_values(sym));
      };
      for arg in args {
        match arg {
          Expr::Identifier(sym) | Expr::Constant(sym) => {
            // Same Protected guard as `Clear`, with the `ClearAll` tag.
            if crate::evaluator::pattern_matching::is_symbol_protected(sym) {
              crate::emit_message(&format!(
                "ClearAll::wrsym: Symbol {sym} is Protected."
              ));
              continue;
            }
            clear_one(sym);
          }
          Expr::String(pattern) => {
            for sym in matching_user_symbols(pattern) {
              clear_one(&sym);
            }
          }
          _ => {}
        }
      }
      return Some(Ok(null_expr()));
    }
    _ => {}
  }
  None
}

/// Resolve a Wolfram-style symbol pattern (e.g. `"Global`*"`, `"x*"`,
/// `"Global`x"`) to the matching user-defined symbols tracked by Woxi.
/// Woxi stores user symbols without a context prefix, so `Global`x` and
/// `x` refer to the same symbol here.
fn matching_user_symbols(pattern: &str) -> Vec<String> {
  let simple_pattern = pattern.strip_prefix("Global`").unwrap_or(pattern);
  // Pre-compute the user-defined symbol list once so we don't borrow
  // ENV/FUNC_DEFS while they are being mutated by the caller.
  let names = crate::get_defined_names();
  if !simple_pattern.contains('*') && !simple_pattern.contains('@') {
    return if names.iter().any(|n| n == simple_pattern) {
      vec![simple_pattern.to_string()]
    } else {
      Vec::new()
    };
  }
  let regex_pattern = format!(
    "^{}$",
    simple_pattern
      .replace('.', "\\.")
      .replace('*', ".*")
      .replace('@', "[a-z]+")
  );
  match regex::Regex::new(&regex_pattern) {
    Ok(re) => names.into_iter().filter(|n| re.is_match(n)).collect(),
    Err(_) => Vec::new(),
  }
}

#[cfg(test)]
mod unprotected_builtins_tests {
  use super::*;

  /// `is_unprotected_builtin` binary-searches, so an out-of-order entry would
  /// silently stop matching.
  #[test]
  fn the_list_is_free_of_duplicates() {
    assert!(
      UNPROTECTED_BUILTINS.len() == UNPROTECTED_BUILTINS_HASH.len(),
      "UNPROTECTED_BUILTINS must be duplicate-free"
    );
    assert!(
      UNPROTECTED_BUILTINS
        .iter()
        .all(|n| is_unprotected_builtin(n))
    );
  }
}
