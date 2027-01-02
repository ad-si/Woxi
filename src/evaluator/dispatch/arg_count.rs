#[allow(unused_imports)]
use super::*;

/// Whether `count` arguments are more than the function `name` takes.
pub fn too_many_arguments(name: &str, count: usize) -> bool {
  get_arg_count_range(name).is_some_and(|(_, most)| count > most)
}

/// Returns the valid argument count range (min, max) for a known built-in function.
/// Returns None if the function is not in the table.
/// A max of usize::MAX indicates the function is variadic (no upper limit).
///
/// Memoized per name: the table below is a match over ~1800 strings, which
/// the compiler turns into a chain of comparisons, and every built-in call
/// consults it (a quarter of the time of a listable function threaded
/// element by element over a large array).
pub fn get_arg_count_range(name: &str) -> Option<(usize, usize)> {
  thread_local! {
    static CACHE: std::cell::RefCell<
      rustc_hash::FxHashMap<String, Option<(usize, usize)>>,
    > = std::cell::RefCell::new(rustc_hash::FxHashMap::default());
  }
  if let Some(hit) = CACHE.with(|c| c.borrow().get(name).copied()) {
    return hit;
  }
  let range = arg_count_range_table(name);
  CACHE.with(|c| {
    let mut c = c.borrow_mut();
    // Generated names (Module locals called as functions) must not grow
    // the cache without bound.
    if c.len() > 100_000 {
      c.clear();
    }
    c.insert(name.to_string(), range);
  });
  range
}

/// The parameters of a distribution written with its defaults left out:
/// location 0 and scale 1 for a lone shape, the unit interval for a range.
/// (Those with a built-in default of their own fill it in themselves.)
pub fn distribution_defaults(name: &str, args: &[Expr]) -> Option<Vec<Expr>> {
  let unit = || Expr::List(vec![Expr::Integer(0), Expr::Integer(1)].into());
  match (name, args) {
    ("TsallisQGaussianDistribution" | "SkewNormalDistribution", [shape])
      if !is_option_arg(shape) =>
    {
      Some(vec![Expr::Integer(0), Expr::Integer(1), shape.clone()])
    }
    ("TriangularDistribution", []) => Some(vec![unit()]),
    // (A count that is none is left as it is.)
    ("UniformSumDistribution", [n])
      if matches!(n, Expr::Integer(1..))
        || !crate::functions::predicate_ast::is_numeric_q(n) =>
    {
      Some(vec![n.clone(), unit()])
    }
    // A dimension stands for the unit cube.
    ("UniformDistribution", [Expr::Integer(n)]) if (1..=1000).contains(n) => {
      Some(vec![Expr::List(vec![unit(); *n as usize].into())])
    }
    _ => None,
  }
}

/// The default parameters of a wavelet family, as wolframscript fills
/// them in (`BattleLemarieWavelet[]` is `BattleLemarieWavelet[3, 10]`);
/// a wavelet takes exactly that many.
pub fn wavelet_defaults(name: &str) -> Option<Vec<Expr>> {
  let int = |n: i128| Expr::Integer(n);
  Some(match name {
    "HaarWavelet" | "MorletWavelet" => vec![],
    "CoifletWavelet" | "DaubechiesWavelet" | "DGaussianWavelet" => vec![int(2)],
    "SymletWavelet" | "PaulWavelet" => vec![int(4)],
    "MexicanHatWavelet" => vec![int(1)],
    "GaborWavelet" => vec![int(6)],
    "ShannonWavelet" => vec![int(10)],
    "BattleLemarieWavelet" | "MeyerWavelet" => vec![int(3), int(10)],
    "BiorthogonalSplineWavelet" | "ReverseBiorthogonalSplineWavelet" => {
      vec![int(4), int(2)]
    }
    "CDFWavelet" => vec![Expr::String("9/7".to_string())],
    _ => return None,
  })
}

fn arg_count_range_table(name: &str) -> Option<(usize, usize)> {
  if let Some(defaults) = wavelet_defaults(name) {
    return Some((defaults.len(), defaults.len()));
  }
  match name {
    "Abs" => Some((1, 1)),
    "AbortProtect" => Some((1, 1)),
    "FindEdgeCover" | "FindVertexCover" => Some((1, 1)),
    "SunPosition" => Some((0, 3)),
    "DelaunayMesh" => Some((1, 1)),
    "TimeConstrained" => Some((2, 3)),
    "MemoryConstrained" => Some((2, 3)),
    "PreemptProtect" => Some((1, 1)),
    "AbsArg" => Some((1, 1)),
    "Accumulate" => Some((1, 1)),
    "Accuracy" => Some((1, 1)),
    "Activate" => Some((1, 2)),
    "AddSides" => Some((2, 2)),
    "Adjugate" => Some((1, 2)),
    "AffineTransform" => Some((1, 1)),
    "AiryAi" => Some((1, 1)),
    "AiryAiPrime" => Some((1, 1)),
    "AiryBi" => Some((1, 1)),
    "ScorerGi" => Some((1, 1)),
    "ScorerHi" => Some((1, 1)),
    "AiryBiPrime" => Some((1, 1)),
    "AllMatch" => Some((1, 3)),
    "AllSameBy" => Some((1, 2)),
    "AllTrue" => Some((1, 3)),
    "AlphabeticOrder" => Some((0, 3)),
    "AlphabeticSort" => Some((1, 2)),
    "AlternatingFactorial" => Some((1, 1)),
    "And" => Some((0, usize::MAX)),
    "AngerJ" => Some((2, 3)),
    "AngleBisector" => Some((1, 2)),
    "AngularGauge" => Some((1, 2)),
    "AntihermitianMatrixQ" => Some((1, 1)),
    "AntisymmetricMatrixQ" => Some((1, 1)),
    "AnyMatch" => Some((1, 3)),
    "AnyTrue" => Some((1, 3)),
    "Apart" => Some((1, 2)),
    "ApartSquareFree" => Some((1, 2)),
    // 1-arg forms are the unapplied operator form, e.g. Append[x][list].
    "Append" => Some((1, 2)),
    "AppellF1" => Some((6, 6)),
    "AppellF2" => Some((7, 7)),
    "AppellF3" => Some((7, 7)),
    "AppellF4" => Some((6, 6)),
    "Apply" => Some((1, 3)),
    "ApplySides" => Some((2, 2)),
    "ArcCos" => Some((1, 1)),
    "ArcCosDegrees" => Some((1, 1)),
    "ArcCosh" => Some((1, 1)),
    "ArcCot" => Some((1, 1)),
    "ArcCotDegrees" => Some((1, 1)),
    "ArcCoth" => Some((1, 1)),
    "ArcCsc" => Some((1, 1)),
    "ArcCscDegrees" => Some((1, 1)),
    "ArcCsch" => Some((1, 1)),
    "ArcLength" => Some((1, 3)),
    "ArcSec" => Some((1, 1)),
    "ArcSecDegrees" => Some((1, 1)),
    "ArcSech" => Some((1, 1)),
    "ArcSin" => Some((1, 1)),
    "ArcSinDegrees" => Some((1, 1)),
    "ArcSinDistribution" => Some((0, 1)),
    "ArcSinh" => Some((1, 1)),
    "ArcTan" => Some((1, 2)),
    "ArcTanDegrees" => Some((1, 1)),
    "ArcTanh" => Some((1, 1)),
    "Area" => Some((1, 4)),
    "Arg" => Some((1, 1)),
    // f, vars[, dom][, opts] — wolframscript accepts between 2 and 4 args.
    "ArgMax" => Some((2, 4)),
    "ArgMin" => Some((2, 4)),
    "ArithmeticGeometricMean" => Some((2, 2)),
    "Around" => Some((1, usize::MAX)),
    "Array" => Some((2, 4)),
    "ArrayComponents" => Some((1, 3)),
    "ArrayDepth" => Some((1, 1)),
    "ArrayFlatten" => Some((1, 2)),
    "ArrayPad" => Some((2, 3)),
    "ArrayQ" => Some((1, 3)),
    "SparseArrayQ" => Some((1, 1)),
    "ArrayReshape" => Some((2, 3)),
    "ArrayRules" => Some((1, 2)),
    "AssociationMap" => Some((1, 2)),
    "AssociationQ" => Some((1, 1)),
    "AssociationThread" => Some((1, 2)),
    "Assuming" => Some((2, 2)),
    "AsymptoticEqual" => Some((3, 4)),
    "AsymptoticEquivalent" => Some((3, 4)),
    "AsymptoticGreater" => Some((3, 4)),
    "AsymptoticGreaterEqual" => Some((3, 4)),
    "AsymptoticIntegrate" => Some((3, 3)),
    "AsymptoticLess" => Some((3, 4)),
    "AsymptoticLessEqual" => Some((3, 4)),
    "AtomQ" => Some((1, 1)),
    "Attributes" => Some((1, 1)),
    "BandpassFilter" => Some((2, 4)),
    "BandstopFilter" => Some((2, 4)),
    "BellB" => Some((1, 2)),
    "BellY" => Some((1, 3)),
    "BernoulliB" => Some((1, 2)),
    "BernoulliDistribution" => Some((1, 1)),
    "BesselI" => Some((2, 2)),
    "BesselJ" => Some((2, 2)),
    "MathieuS" => Some((3, 3)),
    "MathieuSPrime" => Some((3, 3)),
    "MathieuC" => Some((3, 3)),
    "MathieuCPrime" => Some((3, 3)),
    "BesselJZero" => Some((2, 3)),
    "BesselK" => Some((2, 2)),
    "BesselY" => Some((2, 2)),
    "Beta" => Some((2, 4)),
    "BetaRegularized" => Some((3, 4)),
    "BetaDistribution" => Some((2, 2)),
    "KumaraswamyDistribution" => Some((2, 2)),
    "PowerDistribution" => Some((2, 2)),
    "PERTDistribution" => Some((2, 3)),
    "Between" => Some((1, 2)),
    "Binarize" => Some((1, 2)),
    "BinaryDistance" => Some((2, 2)),
    "BinCounts" => Some((1, usize::MAX)),
    "BinLists" => Some((1, usize::MAX)),
    "BernsteinBasis" => Some((3, 3)),
    "CardinalBSplineBasis" => Some((2, 2)),
    "Binomial" => Some((2, 2)),
    "PascalBinomial" => Some((2, 2)),
    "BitLength" => Some((1, 1)),
    "InverseSeries" => Some((1, 2)),
    "DensityPlot3D" => Some((2, 4)),
    "BitNot" => Some((1, 1)),
    "BitShiftLeft" => Some((1, 2)),
    "BitShiftRight" => Some((1, 2)),
    "BlockMap" => Some((3, 4)),
    "Blur" => Some((1, 2)),
    "Boole" => Some((1, 1)),
    "BondQ" => Some((2, 2)),
    "BooleanCountingFunction" => Some((2, 3)),
    "BooleanMinimize" => Some((1, 3)),
    "BooleanQ" => Some((1, 1)),
    "BooleanMinterms" => Some((1, 3)),
    // BooleanTable checks its own count: the 1-argument form is valid even
    // though wolframscript's message names 2 as the minimum.
    "BooleanTable" => None,
    "BooleanVariables" => Some((1, 1)),
    "UnateQ" => Some((1, 2)),
    "BooleanMaxterms" => Some((1, 3)),
    "Conjunction" => Some((2, 2)),
    "Disjunction" => Some((2, 2)),
    "BoxMatrix" => Some((1, 2)),
    "BrayCurtisDistance" => Some((2, 2)),
    "ByteArray" => Some((1, 1)),
    "ByteArrayToString" => Some((1, 2)),
    "ByteCount" => Some((1, 1)),
    "CanberraDistance" => Some((2, 2)),
    "Cancel" => Some((1, 1)),
    "CantorStaircase" => Some((1, 1)),
    "Capitalize" => Some((1, 2)),
    "Cases" => Some((1, 4)),
    "CatalanNumber" => Some((1, 1)),
    "Catenate" => Some((1, 1)),
    "CDF" => Some((1, 2)),
    "Ceiling" => Some((1, 2)),
    "CellularAutomaton" => Some((1, 4)),
    "SelectedNotebook" => Some((0, 0)),
    "SessionTime" => Some((0, 0)),
    "Share" => Some((0, 1)),
    "RepeatedTiming" => Some((1, 2)),
    "CenterArray" => Some((1, 4)),
    "WienerProcess" => Some((0, 2)),
    "Alphabet" => Some((0, 2)),
    "CentralMoment" => Some((1, 2)),
    "CharacteristicFunction" => Some((2, 2)),
    "MomentGeneratingFunction" => Some((2, 2)),
    "FactorialMomentGeneratingFunction" => Some((2, 2)),
    "CentralMomentGeneratingFunction" => Some((2, 2)),
    "CumulantGeneratingFunction" => Some((2, 2)),
    "CharacterCounts" => Some((1, 2)),
    "CharacterNormalize" => Some((2, 2)),
    "CharacteristicPolynomial" => Some((2, 2)),
    "CharacterRange" => Some((2, 2)),
    "Characters" => Some((1, 1)),
    "ChebyshevT" => Some((2, 2)),
    "ChebyshevU" => Some((2, 2)),
    "ChessboardDistance" => Some((2, 2)),
    "ChiDistribution" => Some((1, 1)),
    "ChineseRemainder" => Some((2, 3)),
    "ChiSquareDistribution" => Some((1, 1)),
    "Chop" => Some((1, 2)),
    "CircleThrough" => Some((1, 3)),
    "CircumscribedBall" => Some((1, 1)),
    "ClearAttributes" => Some((2, 2)),
    "Clip" => Some((1, 3)),
    "Close" => Some((1, 1)),
    "Coefficient" => Some((2, 3)),
    "CoefficientList" => Some((2, 3)),
    "CoefficientRules" => Some((1, 3)),
    "CoefficientArrays" => Some((1, 2)),
    "CollinearPoints" => Some((1, 1)),
    "ConvexPolygonQ" => Some((1, 1)),
    "ClusteringComponents" => Some((1, 3)),
    "FindClusters" => Some((1, 2)),
    "ColorCombine" => Some((1, 2)),
    "DistanceTransform" => Some((1, 2)),
    "FillingTransform" => Some((1, 2)),
    "ColorConvert" => Some((2, 2)),
    "ColorData" => Some((0, 2)),
    "CarmichaelLambda" => Some((1, 1)),
    "ColorNegate" => Some((1, 1)),
    "ColorQ" => Some((1, 1)),
    "Commonest" => Some((1, 2)),
    "Complex" => Some((2, 2)),
    "ComplexExpand" => Some((1, 2)),
    "ComplexListPlot" => Some((1, 1)),
    "ComplexArrayPlot" => Some((1, 1)),
    "ComplexContourPlot" => Some((2, 2)),
    "ComplexPlot" => Some((2, 2)),
    "ComplexRegionPlot" => Some((2, 2)),
    "ComposeList" => Some((2, 2)),
    "CompositeQ" => Some((1, 1)),
    "Composition" => Some((0, usize::MAX)),
    "Compress" => Some((1, 1)),
    "Conjugate" => Some((1, 1)),
    "Exception" => Some((0, 2)),
    "ExceptionQ" => Some((1, 2)),
    "ExceptionTypeRegisteredQ" => Some((1, 2)),
    "ExceptionTypes" => Some((0, 1)),
    "EventSeriesLookup" => Some((2, 4)),
    "EventSeriesQ" => Some((1, 1)),
    "ConjugateTranspose" => Some((1, 2)),
    "ConnectedMoleculeComponents" => Some((1, 1)),
    "ConnectedMoleculeQ" => Some((1, 1)),
    "ConstantImage" => Some((1, 3)),
    "ContainsAll" => Some((1, 2)),
    "ContainsAny" => Some((1, 2)),
    "ContainsExactly" => Some((1, 2)),
    "ContainsNone" => Some((1, 2)),
    "ContainsOnly" => Some((1, 2)),
    "Context" => Some((0, 1)),
    "ContinuedFraction" => Some((1, 2)),
    "ContinuedFractionK" => Some((2, 3)),
    "Convergents" => Some((1, 2)),
    "Convolve" => Some((4, usize::MAX)),
    "CoordinateBounds" => Some((1, 2)),
    "CoordinateBoundingBox" => Some((1, 2)),
    "CoordinateTransform" => Some((2, 2)),
    "CoordinateBoundsArray" => Some((1, 4)),
    "CoordinateBoundingBoxArray" => Some((1, 4)),
    "Coordinates" => Some((0, 1)),
    "CoordinatesFromCartesian" => Some((1, 2)),
    "CoordinatesToCartesian" => Some((1, 2)),
    "CoprimeQ" => Some((0, usize::MAX)),
    "Correlation" => Some((1, 3)),
    "AbsoluteCorrelation" => Some((1, 3)),
    "CorrelationDistance" => Some((2, 2)),
    "Cos" => Some((1, 1)),
    "CosDegrees" => Some((1, 1)),
    "Cosh" => Some((1, 1)),
    "CosineDistance" => Some((2, 2)),
    "CosIntegral" => Some((1, 1)),
    "CoshIntegral" => Some((1, 1)),
    "Cot" => Some((1, 1)),
    "CotDegrees" => Some((1, 1)),
    "Coth" => Some((1, 1)),
    "Count" => Some((1, 3)),
    "CountDistinct" => Some((1, 2)),
    "CountDistinctBy" => Some((1, 2)),
    "Counts" => Some((1, 2)),
    "CountsBy" => Some((1, 2)),
    "Covariance" => Some((1, 3)),
    "EmpiricalDistribution" => Some((1, 1)),
    "ProductDistribution" => Some((1, usize::MAX)),
    "CovarianceFunction" => Some((2, 3)),
    "Cross" => Some((1, usize::MAX)),
    "CrossMatrix" => Some((1, 2)),
    "CrossProduct" => Some((2, 2)),
    "Csc" => Some((1, 1)),
    "CscDegrees" => Some((1, 1)),
    "Csch" => Some((1, 1)),
    "CubeRoot" => Some((1, 1)),
    "Cumulant" => Some((1, 2)),
    "Curl" => Some((2, 3)),
    "CycleIndexPolynomial" => Some((2, 3)),
    "Cyclotomic" => Some((2, 2)),
    "D" => Some((1, usize::MAX)),
    "DateObjectQ" => Some((1, 1)),
    "DatePlus" => Some((1, 2)),
    "MidDate" => Some((1, 3)),
    "TimeObject" => Some((0, usize::MAX)),
    "DateOverlapsQ" => Some((2, 2)),
    "DateWithinQ" => Some((2, 2)),
    "DayCount" => Some((2, 3)),
    // DayName[] is the current day; anything past the date is an option.
    "DayName" => Some((0, usize::MAX)),
    "EdgeRules" => Some((1, 1)),
    "DayPlus" => Some((2, 3)),
    "DayRange" => Some((2, 3)),
    "Decapitalize" => Some((1, 1)),
    "DeBruijnSequence" => Some((2, 2)),
    "DedekindEta" => Some((1, 1)),
    "ModularLambda" => Some((1, 1)),
    "KleinInvariantJ" => Some((1, 1)),
    "WeierstrassInvariants" => Some((1, 1)),
    "WeierstrassHalfPeriods" => Some((1, 1)),
    "DiracComb" => Some((1, usize::MAX)),
    // Window functions without a parameter take exactly one argument.
    "HammingWindow"
    | "BlackmanWindow"
    | "DirichletWindow"
    | "BartlettWindow"
    | "LanczosWindow"
    | "ExactBlackmanWindow"
    | "ParzenWindow"
    | "BlackmanHarrisWindow"
    | "BlackmanNuttallWindow"
    | "NuttallWindow"
    | "FlatTopWindow"
    | "KaiserBesselWindow"
    | "BartlettHannWindow" => Some((1, 1)),
    "CauchyWindow" | "PoissonWindow" | "KaiserWindow" => Some((1, 2)),
    // Parameterized windows.
    "HannWindow" | "WelchWindow" | "CosineWindow" | "ConnesWindow" => {
      Some((1, 2))
    }
    "Default" => Some((1, 3)),
    "Definition" => Some((1, usize::MAX)),
    "Delete" => Some((1, 2)),
    "DeleteAdjacentDuplicates" => Some((1, 2)),
    "DeleteCases" => Some((1, 4)),
    "DeleteElements" => Some((2, 2)),
    "DeleteObject" => Some((1, 1)),
    "DeleteStopwords" => Some((1, 1)),
    "UniqueElements" => Some((1, 2)),
    // 1-arg form is the operator form Discard[crit][data].
    "Discard" => Some((1, 3)),
    "DeleteDuplicatesBy" => Some((1, 2)),
    "Denominator" => Some((1, 1)),
    "Depth" => Some((1, 1)),
    "Derivative" => Some((1, usize::MAX)),
    "DesignMatrix" => Some((3, 3)),
    "Det" => Some((1, 1)),
    "Permanent" => Some((1, 1)),
    "PfaffianDet" => Some((1, 1)),
    "Diagonal" => Some((1, 2)),
    "DiagonalizableMatrixQ" => Some((1, 1)),
    "DiagonalMatrix" => Some((1, 4)),
    "DiceDissimilarity" => Some((2, 2)),
    "DiagonalMatrixQ" => Some((1, 2)),
    "DiamondMatrix" => Some((1, 2)),
    "DictionaryLookup" => Some((0, 2)),
    "DictionaryWordQ" => Some((1, 1)),
    "Differences" => Some((1, 3)),
    "DigitCount" => Some((1, 4)),
    "DigitQ" => Some((1, 1)),
    "DigitSum" => Some((1, 3)),
    "ThueMorse" => Some((1, 1)),
    "RudinShapiro" => Some((1, 1)),
    "Dimensions" => Some((1, 2)),
    "DirichletEta" => Some((1, 1)),
    "DirichletLambda" => Some((1, 1)),
    "DirichletBeta" => Some((1, 1)),
    "RiemannSiegelZ" => Some((1, 1)),
    "RiemannSiegelTheta" => Some((1, 1)),
    "DirectedInfinity" => Some((0, 1)),
    "DirectoryName" => Some((1, 2)),
    "NotebookDirectory" => Some((0, 1)),
    "ParentDirectory" => Some((0, 2)),
    "DiscreteAsymptotic" => Some((2, 2)),
    "DiscreteHilbertTransform" => Some((1, 1)),
    "DiscretePlot" => Some((2, 2)),
    "DiscreteIndicator" => Some((3, 3)),
    "DiscreteUniformDistribution" => Some((1, 1)),
    "Discriminant" => Some((2, 2)),
    "DisjointQ" => Some((2, 2)),
    "DiskMatrix" => Some((1, 2)),
    "Distribute" => Some((1, 5)),
    "DistributionParameterQ" => Some((1, 1)),
    "Div" => Some((2, 3)),
    "Divide" => Some((2, 2)),
    "DivideSides" => Some((1, 2)),
    "Divisible" => Some((2, usize::MAX)),
    "Divisors" => Some((1, 1)),
    "DivisorSigma" => Some((2, 2)),
    "DivisorSum" => Some((2, 3)),
    "DMSList" => Some((1, 1)),
    "Do" => Some((1, usize::MAX)),
    // wolframscript reports (1, 4): valid forms are
    //   DominantColors[img], DominantColors[img, n],
    //   DominantColors[img, n, prop], DominantColors[img, n, prop, distFn].
    // Image validation is handled inside dominant_colors_ast so the
    // imginv warning fires (instead of argt) when arg count is OK but
    // the first arg is non-image.
    "DominantColors" => Some((1, 4)),
    "ArrayDot" => Some((3, 3)),
    "DotProduct" => Some((2, 3)),
    "Downsample" => Some((2, 3)),
    "DSolveValue" => Some((3, usize::MAX)),
    // Dt[f], Dt[f, x], Dt[f, {x, n}] and the multiple total derivative
    // Dt[f, x1, x2, …] — any number of differentiation specs is allowed.
    "Dt" => Some((1, usize::MAX)),
    "Echo" => Some((1, 3)),
    // Options (Method, "StraightEdges") ride beyond the three positional arguments.
    "EdgeDetect" => Some((1, 3)),
    "DamerauLevenshteinDistance" => Some((2, 2)),
    "EditDistance" => Some((2, 2)),
    "Eigensystem" => Some((1, 2)),
    "Eigenvalues" => Some((1, 2)),
    "Eigenvectors" => Some((1, 2)),
    "Element" => Some((2, 2)),
    "Eliminate" => Some((2, 2)),
    "EllipticE" => Some((1, 2)),
    "EllipticExp" => Some((2, 2)),
    "EllipticF" => Some((2, 2)),
    "EllipticK" => Some((1, 1)),
    "EllipticNomeQ" => Some((1, 1)),
    "InverseEllipticNomeQ" => Some((1, 1)),
    "CarlsonRC" => Some((2, 2)),
    "CarlsonRF" => Some((3, 3)),
    "CarlsonRD" => Some((3, 3)),
    "CarlsonRJ" => Some((4, 4)),
    "CarlsonRG" => Some((3, 3)),
    "CarlsonRE" => Some((2, 2)),
    "CarlsonRK" => Some((2, 2)),
    "EllipticPi" => Some((2, 3)),
    "EllipticTheta" => Some((2, 3)),
    "EllipticThetaPrime" => Some((2, 3)),
    "EqualTo" => Some((1, 1)),
    "Equivalent" => Some((0, usize::MAX)),
    "DawsonF" => Some((1, 1)),
    "Erf" => Some((1, 2)),
    "Erfc" => Some((1, 1)),
    "ErlangB" => Some((2, 2)),
    "ErlangC" => Some((2, 2)),
    "FromJulianDate" => Some((1, 2)),
    "Erfi" => Some((1, 1)),
    "InverseErf" => Some((1, 2)),
    "InverseGammaRegularized" => Some((2, 3)),
    "InverseBetaRegularized" => Some((3, 4)),
    "InverseErfc" => Some((1, 1)),
    "EuclideanDistance" => Some((2, 2)),
    "DistanceMatrix" => Some((1, 2)),
    "EulerAngles" | "RollPitchYawAngles" => Some((1, 2)),
    "EulerE" => Some((1, 2)),
    "EulerMatrix" => Some((1, 2)),
    "RollPitchYawMatrix" => Some((1, 2)),
    "EulerPhi" => Some((1, 1)),
    "Evaluate" => Some((0, usize::MAX)),
    "EvenQ" => Some((1, 1)),
    "ExactNumberQ" => Some((1, 1)),
    "Exp" => Some((1, 1)),
    "Expand" => Some((1, 2)),
    "ExpandAll" => Some((1, 2)),
    "ExpandDenominator" => Some((1, 2)),
    "ExpandFileName" => Some((1, 1)),
    "ExpIntegralE" => Some((2, 2)),
    "ExpIntegralEi" => Some((1, 1)),
    "Exponent" => Some((2, 3)),
    "ExponentialDistribution" => Some((1, 1)),
    "ExponentialMovingAverage" => Some((2, 2)),
    "Export" => Some((2, usize::MAX)),
    "ExpToTrig" => Some((1, 1)),
    "Extract" => Some((1, 3)),
    "ExtremeValueDistribution" => Some((0, 2)),
    "Factor" => Some((1, 1)),
    "Factorial" => Some((1, 1)),
    "FactorialPower" => Some((2, 3)),
    "FactorInteger" => Some((1, 2)),
    "FactorList" => Some((1, 1)),
    "FactorSquareFree" => Some((1, 1)),
    "FactorSquareFreeList" => Some((1, 1)),
    "FactorTerms" => Some((1, 2)),
    "FactorTermsList" => Some((1, 2)),
    "Fibonacci" => Some((1, 2)),
    "FileNameDepth" => Some((1, 1)),
    "FileNameDrop" => Some((1, 2)),
    "FileNames" => Some((0, 3)),
    "FileNameSplit" => Some((1, 1)),
    "FileSize" => Some((1, 1)),
    "FileNameTake" => Some((1, 2)),
    "FilterRules" => Some((2, 2)),
    "Find" => Some((2, 2)),
    "FindArgMax" => Some((2, usize::MAX)),
    "FindArgMin" => Some((2, usize::MAX)),
    "FindCycle" => Some((1, 3)),
    "FindPeaks" => Some((1, 4)),
    "FindPath" => Some((3, 5)),
    "FiniteAbelianGroupCount" => Some((1, 1)),
    "ExpressionGraph" => Some((1, 3)),
    "FiniteGroupCount" => Some((1, 1)),
    "FindFit" => Some((4, 5)),
    "CirculantGraph" => Some((2, 2)),
    "DeBruijnGraph" => Some((2, 3)),
    "CompleteKaryTree" => Some((1, 2)),
    "GridGraph" => Some((1, 1)),
    "HararyGraph" => Some((2, 2)),
    "KaryTree" => Some((1, 2)),
    "KnightTourGraph" => Some((2, 2)),
    "PetersenGraph" => Some((0, 2)),
    "TuranGraph" => Some((2, 2)),
    "FindInstance" => Some((2, 4)),
    "FindIntegerNullVector" => Some((1, 2)),
    "FindLinearRecurrence" => Some((1, 2)),
    "FindMaximum" => Some((2, usize::MAX)),
    "FindMaxValue" => Some((2, usize::MAX)),
    "FindMinimum" => Some((2, usize::MAX)),
    "FindMinValue" => Some((2, usize::MAX)),
    "FindPermutation" => Some((1, 2)),
    "FindRoot" => Some((2, usize::MAX)),
    "First" => Some((1, 2)),
    "FirstCase" => Some((1, 4)),
    // FirstPosition[pattern] is the operator form.
    "FirstPosition" => Some((1, 4)),
    "Fit" => Some((1, 4)),
    "FixedPoint" => Some((2, usize::MAX)),
    "FixedPointList" => Some((2, usize::MAX)),
    "Flatten" => Some((1, 3)),
    "FlattenAt" => Some((1, 2)),
    "Floor" => Some((1, 2)),
    "Fold" => Some((1, 3)),
    "FoldList" => Some((1, 3)),
    "FoldPair" => Some((2, 4)),
    "FoldPairList" => Some((2, 4)),
    "FoldWhile" => Some((2, 6)),
    "SequenceFold" => Some((3, 4)),
    "SequenceFoldList" => Some((3, 4)),
    "FoldWhileList" => Some((2, 6)),
    "For" => Some((3, 4)),
    "AudioAmplify" => Some((2, 2)),
    "AudioTrim" => Some((1, 2)),
    "AudioPitchShift" => Some((2, 2)),
    "AudioMeasurements" => Some((2, 3)),
    "AudioLocalMeasurements" => Some((2, 3)),
    "AudioIntervals" => Some((1, 3)),
    "Spectrogram" => Some((1, 5)),
    "Cepstrogram" => Some((1, 5)),
    "Periodogram" => Some((1, 5)),
    "WienerFilter" => Some((2, 3)),
    "TotalVariationFilter" => Some((1, 2)),
    "Fourier" => Some((1, 2)),
    "FourierDCT" => Some((1, 2)),
    "FourierDCTMatrix" | "FourierDSTMatrix" => Some((1, 2)),
    "FourierDST" => Some((1, 2)),
    "FourierMatrix" => Some((1, 1)),
    "FractionalPart" => Some((1, 1)),
    "FrechetDistribution" => Some((2, 3)),
    "FreeQ" => Some((1, 3)),
    "FresnelC" => Some((1, 1)),
    "FresnelS" => Some((1, 1)),
    "FresnelF" => Some((1, 1)),
    "FresnelG" => Some((1, 1)),
    "FrobeniusNumber" => Some((1, 1)),
    "FrobeniusSolve" => Some((2, 3)),
    "EchoFunction" => Some((0, 2)),
    "GraphPlot" => Some((1, 1)),
    "FromCharacterCode" => Some((1, 2)),
    "FromCoefficientRules" => Some((2, 2)),
    "FromDigits" => Some((1, 2)),
    "DMSString" => Some((1, 2)),
    "FromDMS" => Some((1, 1)),
    "FromPolarCoordinates" => Some((1, 1)),
    "FromSphericalCoordinates" => Some((1, 1)),
    "FullDefinition" => Some((1, usize::MAX)),
    "FullSimplify" => Some((1, 2)),
    // Function[body], Function[params, body], Function[params, body, attrs]
    "Function" => Some((1, 3)),
    "GroebnerBasis" => Some((1, usize::MAX)),
    "ApplyTo" => Some((2, 2)),
    "DiscretizeGraphics" => Some((1, 2)),
    "Resolve" => Some((1, 3)),
    "TrigFactor" => Some((1, 1)),
    "Subresultants" => Some((3, 3)),
    "SubresultantPolynomials" => Some((3, 3)),
    "SubresultantPolynomialRemainders" => Some((3, 3)),
    "CountRoots" => Some((2, 2)),
    "FunctionExpand" => Some((1, 2)),
    "FunctionDomain" => Some((2, 3)),
    "Gamma" => Some((1, 3)),
    "GraphDistance" => Some((2, 3)),
    "GraphDistanceMatrix" => Some((1, 2)),
    "GammaDistribution" => Some((2, 4)),
    "GammaRegularized" => Some((2, 3)),
    "Gather" => Some((1, 2)),
    "GatherBy" => Some((1, 2)),
    "GegenbauerC" => Some((2, 3)),
    "ZernikeR" => Some((3, 3)),
    "GeometricDistribution" => Some((1, 1)),
    "GeometricMean" => Some((1, 1)),
    "GeometricScene" => Some((2, 3)),
    // `Get[file, opts…]` takes options (`Path -> {…}`) after the file.
    "Get" => Some((1, usize::MAX)),
    "Needs" => Some((1, 2)),
    "GompertzMakehamDistribution" => Some((2, 4)),
    "Grad" => Some((2, 3)),
    // A comparison of 0 or 1 element is vacuously True (Greater[] = Greater[5]
    // = True), so accept any argument count like Equal/Unequal.
    "Greater" => Some((0, usize::MAX)),
    "GreaterEqual" => Some((0, usize::MAX)),
    "GreaterEqualThan" => Some((1, 1)),
    "GreaterThan" => Some((1, 1)),
    "GroupBy" => Some((1, 3)),
    "GroupElements" => Some((1, 2)),
    "GroupElementQ" => Some((2, 2)),
    "GroupElementPosition" => Some((2, 2)),
    "GroupMultiplicationTable" => Some((1, 1)),
    "GroupGenerators" => Some((1, 1)),
    "GroupOrder" => Some((1, 1)),
    "MathieuGroupM11" | "MathieuGroupM12" | "MathieuGroupM22"
    | "MathieuGroupM23" | "MathieuGroupM24" => Some((0, 0)),
    "Gudermannian" => Some((1, 1)),
    "HadamardMatrix" => Some((1, 1)),
    "HalfNormalDistribution" => Some((1, 1)),
    "HarmonicMean" => Some((1, 1)),
    "ContraharmonicMean" => Some((1, 2)),
    "HarmonicNumber" => Some((1, 3)),
    "AlternatingHarmonicNumber" => Some((1, 3)),
    "HyperHarmonicNumber" => Some((2, 4)),
    "MultipleHarmonicNumber" => Some((1, 3)),
    "Hash" => Some((1, 3)),
    "Haversine" => Some((1, 1)),
    "Head" => Some((1, 2)),
    "HeavisideLambda" => Some((1, usize::MAX)),
    "HeavisidePi" => Some((1, usize::MAX)),
    "HankelH1" => Some((2, 2)),
    "HankelH2" => Some((2, 2)),
    "HermiteH" => Some((2, 2)),
    "HermitianMatrixQ" => Some((1, 1)),
    "HighpassFilter" => Some((2, 4)),
    "HorizontalGauge" => Some((1, 2)),
    "VerticalGauge" => Some((1, 2)),
    "ThermometerGauge" => Some((1, 2)),
    "HilbertMatrix" => Some((1, 1)),
    "HistogramDistribution" => Some((1, 2)),
    "HistogramList" => Some((1, 3)),
    // `HypothesisTesting`MeanTest` / `…`MeanDifferenceTest` deliberately have
    // no arity entry: the legacy package reports every wrong call — including
    // the empty one — as `::badargs` rather than `::argm`, so the functions
    // check their own arguments.
    "Hyperfactorial" => Some((1, 1)),
    "BinormalDistribution" => Some((1, 3)),
    "HypergeometricDistribution" => Some((3, 3)),
    "HypergeometricPFQ" => Some((3, 3)),
    "Hypergeometric1F1Regularized" => Some((3, 3)),
    "Hypergeometric1F1" => Some((3, 3)),
    "Hypergeometric2F1" | "Hypergeometric2F1Regularized" => Some((4, 4)),
    "Goto" => Some((1, 1)),
    "MaxMemoryUsed" => Some((0, 1)),
    "MemoryInUse" => Some((0, 1)),
    "MemoryAvailable" => Some((0, 0)),
    "EchoLabel" => Some((0, 1)),
    "FileType" => Some((1, 1)),
    "EvaluationNotebook" => Some((0, 0)),
    "Begin" => Some((1, 1)),
    "BeginPackage" => Some((1, usize::MAX)),
    "End" | "EndPackage" => Some((0, 0)),
    "AppendTo" | "PrependTo" => Some((2, 2)),
    "Hypergeometric0F1" | "Hypergeometric0F1Regularized" => Some((2, 2)),
    "Log2" | "Log10" | "ArrayMesh" => Some((1, 1)),
    "HypergeometricPFQRegularized" => Some((3, 3)),
    "HypergeometricU" => Some((3, 3)),
    "MittagLefflerE" => Some((2, 3)),
    "WhittakerM" => Some((3, 3)),
    "WhittakerW" => Some((3, 3)),
    "Identity" => Some((1, 1)),
    "CompanionMatrix" => Some((1, 3)),
    "IdentityMatrix" => Some((1, 2)),
    "PermutationMatrix" => Some((1, 2)),
    "VandermondeMatrix" => Some((1, 2)),
    "If" => Some((2, 4)),
    "Im" => Some((1, 1)),
    "ImageAdjust" => Some((1, 4)),
    "ImageAssemble" => Some((1, 2)),
    "ImageChannels" => Some((1, 1)),
    "ImageCollage" => Some((1, 3)),
    "ImageColorSpace" => Some((1, 1)),
    "ImageCompose" => Some((2, 5)),
    "ImageData" => Some((1, 2)),
    "Image3DSlices" => Some((1, 3)),
    "ImageDimensions" => Some((1, 1)),
    "PixelValuePositions" => Some((2, 3)),
    "ImageAspectRatio" => Some((1, 1)),
    "ImageQ" => Some((1, 1)),
    "ImageReflect" => Some((1, 2)),
    // wolframscript: ImageResize[img, dims, opts...]. Image-arg check
    // fires before arg-count, so widen the range here and let the
    // ast handler emit imginv when applicable.
    // wolframscript: ImageRotate[img], ImageRotate[img, angle, opts...].
    // Image-arg check fires before arg-count, so widen here.
    "ImageRotate" => Some((1, usize::MAX)),
    "ImageValue" => Some((2, 3)),
    "ImageValuePositions" => Some((2, 3)),
    "MorphologicalBinarize" => Some((1, 2)),
    "MorphologicalComponents" => Some((1, 2)),
    "WatershedComponents" => Some((1, 2)),
    "MorphologicalPerimeter" => Some((1, 2)),
    "RegionQ" => Some((1, 1)),
    "MeshRegionQ" => Some((1, 1)),
    "BoundaryMeshRegionQ" => Some((1, 1)),
    "DeleteSmallComponents" => Some((1, 2)),
    "ImagePartition" => Some((2, 3)),
    "ImageTake" => Some((2, 4)),
    "ImageType" => Some((1, 1)),
    "Implies" => Some((2, 2)),
    "Indexed" => Some((2, 2)),
    "Import" => Some((1, usize::MAX)),
    // Beyond the format come options, which the handler checks itself.
    "InexactNumberQ" => Some((1, 1)),
    "Information" => Some((1, 2)),
    "Inner" => Some((3, 5)),
    "Insert" => Some((2, 3)),
    "Insphere" => Some((1, 1)),
    "IntegerDigits" => Some((1, 3)),
    "IntegerExponent" => Some((1, 2)),
    "IntegerLength" => Some((1, 2)),
    "IntegerName" => Some((1, 2)),
    "IntegerPart" => Some((1, 1)),
    "IntegerPartitions" => Some((1, 4)),
    "IntegerQ" => Some((1, 1)),
    "IntegerReverse" => Some((1, 3)),
    "IntegerString" => Some((1, 3)),
    "InterpolatingPolynomial" => Some((2, 2)),
    "InterquartileRange" => Some((1, 2)),
    "QuartileDeviation" => Some((1, 2)),
    "QuartileSkewness" => Some((1, 2)),
    "KendallTauTest" => Some((2, 3)),
    "IntersectingQ" => Some((2, 2)),
    "Inverse" => Some((1, 1)),
    "InverseChiSquareDistribution" => Some((1, 2)),
    "InverseFourier" => Some((1, 2)),
    "InverseGammaDistribution" => Some((2, 4)),
    "InverseGaussianDistribution" => Some((2, 3)),
    "InverseGudermannian" => Some((1, 1)),
    "InverseHaversine" => Some((1, 1)),
    "InverseJacobiCD" => Some((2, 2)),
    "InverseJacobiCN" => Some((2, 2)),
    "InverseJacobiCS" => Some((2, 2)),
    "InverseJacobiDC" => Some((2, 2)),
    "InverseJacobiDN" => Some((2, 2)),
    "InverseJacobiDS" => Some((2, 2)),
    "InverseJacobiNC" => Some((2, 2)),
    "InverseJacobiND" => Some((2, 2)),
    "InverseJacobiNS" => Some((2, 2)),
    "InverseJacobiSC" => Some((2, 2)),
    "InverseJacobiSD" => Some((2, 2)),
    "InverseJacobiSN" => Some((2, 2)),
    "InversePermutation" => Some((1, 1)),
    "InverseWeierstrassP" => Some((2, 2)),
    "IrreduciblePolynomialQ" => Some((1, 1)),
    "PrimitivePolynomialQ" => Some((2, 2)),
    "JacobiAmplitude" => Some((2, 2)),
    "JacobiCD" => Some((2, 2)),
    "JacobiCN" => Some((2, 2)),
    "JacobiCS" => Some((2, 2)),
    "JacobiDC" => Some((2, 2)),
    "JacobiDN" => Some((2, 2)),
    "JacobiDS" => Some((2, 2)),
    "JacobiNC" => Some((2, 2)),
    "JacobiND" => Some((2, 2)),
    "JacobiNS" => Some((2, 2)),
    "JaccardDissimilarity" => Some((2, 2)),
    "JacobiP" => Some((4, 4)),
    "JacobiSC" => Some((2, 2)),
    "JacobiSD" => Some((2, 2)),
    "JacobiSN" => Some((2, 2)),
    "JacobiSymbol" => Some((2, 2)),
    "JacobiZeta" => Some((2, 2)),
    "JacobiEpsilon" => Some((2, 2)),
    "JoinAcross" => Some((3, 4)),
    "Key" => Some((1, 1)),
    "KeyDrop" => Some((1, 2)),
    "KeyDropFrom" => Some((2, 2)),
    "KeyExistsQ" => Some((1, 2)),
    "KelvinBei" => Some((1, 2)),
    "KelvinBer" => Some((1, 2)),
    "KelvinKei" => Some((1, 2)),
    "KelvinKer" => Some((1, 2)),
    "KeyMap" => Some((1, 2)),
    "KeyMemberQ" | "KeyFreeQ" => Some((1, 2)),
    "Keys" => Some((1, 2)),
    "KeySelect" => Some((1, 2)),
    "KeySort" => Some((1, 2)),
    "KeySortBy" => Some((1, 2)),
    "KeyTake" => Some((1, 2)),
    "KeyUnion" => Some((1, 2)),
    "KeyIntersection" => Some((1, 1)),
    "KeyComplement" => Some((1, 1)),
    "KeyValueMap" => Some((1, 2)),
    "KroneckerProduct" => Some((2, usize::MAX)),
    "KCoreComponents" => Some((2, 3)),
    "KroneckerSymbol" => Some((2, 2)),
    "Kurtosis" => Some((1, 1)),
    "LaguerreL" => Some((2, 3)),
    "LaplaceDistribution" => Some((0, 2)),
    "LambertW" => Some((1, 2)),
    "Laplacian" => Some((2, 3)),
    "Last" => Some((1, 2)),
    "Latitude" => Some((0, 2)),
    "LatitudeLongitude" => Some((0, 2)),
    "LatticeReduce" => Some((1, 1)),
    "LeafCount" => Some((1, 1)),
    "LeapYearQ" => Some((1, 1)),
    "LeastSquares" => Some((2, 2)),
    "LegendreP" => Some((2, 4)),
    "LegendreQ" => Some((2, 4)),
    "Length" => Some((1, 1)),
    "LengthWhile" => Some((2, 2)),
    "HurwitzLerchPhi" => Some((3, 3)),
    "LerchPhi" => Some((3, 3)),
    // A comparison of 0 or 1 element is vacuously True (Less[] = Less[5] =
    // True), so accept any argument count like Equal/Unequal.
    "Less" => Some((0, usize::MAX)),
    "LessEqual" => Some((0, usize::MAX)),
    "LessEqualThan" => Some((1, 1)),
    "LessThan" => Some((1, 1)),
    "LetterCounts" => Some((1, 3)),
    "LetterNumber" => Some((1, 2)),
    "LetterQ" => Some((1, 1)),
    "Level" => Some((2, 3)),
    "LeviCivitaTensor" => Some((1, 2)),
    "HodgeDual" => Some((1, 3)),
    "SymmetrizedArrayRules" => Some((1, 2)),
    "Likelihood" => Some((2, 2)),
    "LinearModelFit" => Some((1, 3)),
    "LinearProgramming" => Some((3, 5)),
    "DualLinearProgramming" => Some((3, 5)),
    "DaubechiesWavelet" => Some((1, 1)),
    // Valid without arguments, so wolframscript's `f[]` names no count.
    "ChampernowneNumber" => Some((0, 1)),
    "Overflow" | "Underflow" => Some((0, 0)),
    "FormulaLookup" => Some((1, 2)),
    "LinearOptimization" => Some((2, 4)),
    "KnapsackSolve" => Some((2, 2)),
    "UnitSimplify" => Some((1, 2)),
    "LinearRecurrence" => Some((3, 3)),
    "LinearSolve" => Some((1, 2)),
    "ListDeconvolve" => Some((2, usize::MAX)),
    "ListFourierSequenceTransform" => Some((2, 3)),
    "ListQ" => Some((1, 1)),
    "ListZTransform" => Some((2, 3)),
    // Function plots: exactly their iterators (or a `vars ∈ region`
    // pair, see `is_region_plot_form`), then options.
    "VectorPlot" => Some((3, 3)),
    "StreamPlot" => Some((3, 3)),
    "VectorDensityPlot" => Some((3, 3)),
    "StreamDensityPlot" => Some((3, 3)),
    "Interpolation" => Some((1, 2)),
    "ListInterpolation" => Some((1, 2)),
    "SliceContourPlot3D" => Some((2, 5)),
    "SliceDensityPlot3D" => Some((2, 5)),
    "VectorPlot3D" => Some((4, 4)),
    "StreamPlot3D" => Some((4, 4)),
    "RegionPlot3D" => Some((4, 4)),
    "RegionPlot" => Some((3, 3)),
    "Plot3D" => Some((3, 3)),
    "ContourPlot" => Some((3, 3)),
    "DensityPlot" => Some((3, 3)),
    "ContourPlot3D" => Some((4, 4)),
    "SphericalPlot3D" => Some((3, 3)),
    "ComplexPlot3D" => Some((2, 2)),
    "LineIntegralConvolutionPlot" => Some((3, 3)),
    "StackedListPlot" => Some((1, 1)),
    "TernaryListPlot" => Some((1, 1)),
    "DistributionFitTest" => Some((1, 3)),
    "Log" => Some((1, 2)),
    "LogGamma" => Some((1, 1)),
    "LogicalExpand" => Some((1, 1)),
    "LogIntegral" => Some((1, 1)),
    "LogisticSigmoid" => Some((1, 1)),
    "LogLinearPlot" => Some((2, 2)),
    "LogLogPlot" => Some((2, 2)),
    "LogLogisticDistribution" => Some((2, 2)),
    "LogNormalDistribution" => Some((2, 2)),
    "LogSeriesDistribution" => Some((1, 1)),
    "LogPlot" => Some((2, 2)),
    "LongestCommonSequence" => Some((2, 2)),
    "LongestCommonSequencePositions" => Some((2, 2)),
    "LongestCommonSubsequence" => Some((2, 2)),
    "LongestCommonSubsequencePositions" => Some((2, 2)),
    "Longitude" => Some((0, 2)),
    "Lookup" => Some((1, 4)),
    "LowerCaseQ" => Some((1, 1)),
    "PrintableASCIIQ" => Some((1, 1)),
    "LowerTriangularize" => Some((1, 2)),
    "LyapunovSolve" => Some((2, 3)),
    "DiscreteLyapunovSolve" => Some((2, 3)),
    "LowerTriangularMatrixQ" => Some((1, 2)),
    "LowpassFilter" => Some((2, 4)),
    "LucasL" => Some((1, 2)),
    "LUDecomposition" => Some((1, 1)),
    "MachineNumberQ" => Some((1, 1)),
    "MangoldtLambda" => Some((1, 1)),
    "ManhattanDistance" => Some((2, 2)),
    "MantissaExponent" => Some((1, 2)),
    "Majority" => Some((0, usize::MAX)),
    "Map" => Some((1, 3)),
    "MapAll" => Some((2, 2)),
    "MapApply" => Some((1, 2)),
    "MapAt" => Some((2, 3)),
    "MapIndexed" => Some((1, 3)),
    "MapThread" => Some((1, 3)),
    "MatchingDissimilarity" => Some((2, 2)),
    "MatchQ" => Some((1, 2)),
    "MatrixPower" => Some((2, 3)),
    "MatrixExp" => Some((1, 2)),
    "MatrixFunction" => Some((2, 2)),
    "MatrixLog" => Some((1, 1)),
    "MatrixQ" => Some((1, 2)),
    "MatrixRank" => Some((1, 1)),
    "Max" => Some((0, usize::MAX)),
    "MaxFilter" => Some((2, 2)),
    "LaplacianFilter" => Some((2, 2)),
    "MedianFilter" => Some((2, 2)),
    "MeanFilter" => Some((2, 2)),
    "StandardDeviationFilter" => Some((2, 2)),
    "MaximalBy" => Some((1, 4)),
    "MaxValue" => Some((2, 4)),
    "Maximize" => Some((2, 4)),
    "Mean" => Some((1, 1)),
    "MeanAround" => Some((1, 1)),
    "MeanDeviation" => Some((1, 1)),
    "Median" => Some((1, 1)),
    "MellinTransform" => Some((3, usize::MAX)),
    "InverseMellinTransform" => Some((3, usize::MAX)),
    "InverseFourierSinTransform" => Some((3, usize::MAX)),
    "InverseFourierCosTransform" => Some((3, usize::MAX)),
    "MedianDeviation" => Some((1, 1)),
    "MeijerG" => Some((3, 4)),
    // The 3rd argument is a levelspec; a trailing `Heads -> True|False`
    // option may follow it.
    "MemberQ" => Some((1, 3)),
    "MersennePrimeExponent" => Some((1, 1)),
    "MersennePrimeExponentQ" => Some((1, 1)),
    // 1-arg form is the operator form Merge[f][assocs].
    "Merge" => Some((1, 2)),
    "Min" => Some((0, usize::MAX)),
    "MinFilter" => Some((2, 2)),
    "MinimalBy" => Some((1, 4)),
    "MinValue" => Some((2, 4)),
    "Minimize" => Some((2, 4)),
    "MinMax" => Some((1, 2)),
    "Minors" => Some((1, 3)),
    "Minus" => Some((1, 1)),
    "MissingQ" => Some((1, 1)),
    "FailureQ" => Some((1, 1)),
    "AlgebraicIntegerQ" => Some((1, 1)),
    "AlgebraicUnitQ" => Some((1, 1)),
    "AlgebraicNumberNorm" => Some((1, 1)),
    "AlgebraicNumberTrace" => Some((1, 1)),
    "AlgebraicNumberDenominator" => Some((1, 1)),
    "MixedFractionParts" => Some((1, 1)),
    "Mod" => Some((2, 3)),
    "ModularInverse" => Some((2, 2)),
    "MoebiusMu" => Some((1, 1)),
    "FactorialMoment" => Some((1, 2)),
    "Moment" => Some((1, 2)),
    "MonomialList" => Some((1, 3)),
    "Most" => Some((1, 1)),
    "DirichletDistribution" => Some((1, 1)),
    "MovingMap" => Some((3, 4)),
    "MovingMedian" => Some((2, 2)),
    "MultinomialDistribution" => Some((2, 2)),
    "NegativeMultinomialDistribution" => Some((2, 2)),
    "MultiplicativeOrder" => Some((2, 3)),
    "MultiplySides" => Some((2, 2)),
    "MultivariatePoissonDistribution" => Some((2, 2)),
    "MultivariateTDistribution" => Some((2, 3)),
    "MultivariateHypergeometricDistribution" => Some((2, 2)),
    "N" => Some((1, 2)),
    "NameQ" => Some((1, 1)),
    "Names" => Some((0, 1)),
    "Nand" => Some((0, usize::MAX)),
    // Both accept trailing option rules (`Method -> …`, `MaxSteps -> …`).
    "NDSolve" => Some((3, usize::MAX)),
    "NDSolveValue" => Some((3, usize::MAX)),
    "ParametricNDSolve" => Some((4, usize::MAX)),
    "ParametricNDSolveValue" => Some((4, usize::MAX)),
    "Negative" => Some((1, 1)),
    "IndefiniteMatrixQ" => Some((1, 1)),
    "NegativeBinomialDistribution" => Some((2, 2)),
    "NegativeDefiniteMatrixQ" => Some((1, 1)),
    "NegativeSemidefiniteMatrixQ" => Some((1, 1)),
    // 2-arg form is the operator form Nest[f, n][x].
    "Nest" => Some((2, 3)),
    "NestList" => Some((2, 3)),
    "NextPrime" => Some((1, 2)),
    "NIntegrate" => Some((2, usize::MAX)),
    // NMinimize/NMaximize take trailing option rules (`Method -> …`,
    // `MaxIterations -> …`, `StepMonitor :> …`) after their two positional
    // arguments.
    "NoneTrue" => Some((1, 3)),
    "NonNegative" => Some((1, 1)),
    "NonPositive" => Some((1, 1)),
    "Nor" => Some((0, usize::MAX)),
    "NorlundB" => Some((2, 3)),
    "Norm" => Some((1, 2)),
    "Normalize" => Some((1, 2)),
    "NormalizedSquaredEuclideanDistance" => Some((2, 2)),
    "NormalMatrixQ" => Some((1, 1)),
    "Not" => Some((1, 1)),
    "NotElement" => Some((2, 2)),
    "NullSpace" => Some((1, 1)),
    "NumberQ" => Some((1, 1)),
    "Numerator" => Some((1, 1)),
    "NumeratorDenominator" => Some((1, 1)),
    "NumericalSort" => Some((1, 1)),
    "NumericArray" => Some((1, 3)),
    "NumericQ" => Some((1, 1)),
    "O" => Some((1, 2)),
    "OddQ" => Some((1, 1)),
    "OpenAppend" => Some((0, 1)),
    "OpenRead" => Some((1, 1)),
    "OpenWrite" => Some((0, 2)),
    "BinaryWrite" => Some((2, 3)),
    "BinaryRead" => Some((1, 2)),
    "BinaryReadList" => Some((1, 3)),
    "Operate" => Some((2, 3)),
    "Comap" => Some((1, 3)),
    "ComapApply" => Some((1, 2)),
    "ArrayReduce" => Some((3, 3)),
    "FindRepeat" => Some((1, 2)),
    "FindTransientRepeat" => Some((2, 2)),
    "OperatorApplied" => Some((1, 2)),
    "CurryApplied" => Some((1, 2)),
    "ReverseApplied" => Some((1, 2)),
    "OptionQ" => Some((1, 1)),
    "Options" => Some((1, 2)),
    "SetOptions" => Some((1, usize::MAX)),
    "PlanarGraph" => Some((1, 2)),
    "OptionValue" => Some((1, 4)),
    "Or" => Some((0, usize::MAX)),
    "Order" => Some((2, 2)),
    "NumericalOrder" => Some((2, 2)),
    "OrderedQ" => Some((1, 2)),
    "Ordering" => Some((1, 3)),
    "OrderingBy" => Some((1, 4)),
    // Outer[f] is f[]; Outer[f, list] maps f over the list.
    "Outer" => Some((1, usize::MAX)),
    "PadLeft" => Some((1, 4)),
    "PadRight" => Some((1, 4)),
    "ParallelCases" => Some((1, usize::MAX)),
    "ParallelSelect" => Some((1, 3)),
    "PalindromeQ" => Some((1, 1)),
    "ParabolicCylinderD" => Some((2, 2)),
    "ParametricPlot" => Some((2, 3)),
    "ParametricPlot3D" => Some((2, 3)),
    "RevolutionPlot3D" => Some((2, 3)),
    "Factorial2" => Some((1, 1)),
    "StirlingS1" | "StirlingS2" => Some((2, 2)),
    "Darker" | "Lighter" => Some((1, 2)),
    "CirclePoints" => Some((1, 3)),
    "OrderDistribution" => Some((2, 2)),
    "MessageName" => Some((2, 3)),
    "DiscretePlot3D" => Some((3, 3)),
    "ParetoDistribution" => Some((2, 4)),
    "Part" => Some((1, usize::MAX)),
    "Partition" => Some((2, 6)),
    "PartitionsP" => Some((1, 1)),
    "PartitionsQ" => Some((1, 1)),
    "PauliMatrix" => Some((1, 1)),
    "ThreeJSymbol" => Some((3, 3)),
    "SixJSymbol" => Some((2, 2)),
    "ClebschGordan" => Some((3, 3)),
    "PDF" => Some((1, 2)),
    "PeakDetect" => Some((1, 4)),
    "PearsonChiSquareTest" => Some((1, 3)),
    "Perimeter" => Some((1, 4)),
    "PermutationCyclesQ" => Some((1, 1)),
    "PermutationLength" => Some((1, 1)),
    "PermutationListQ" => Some((1, 1)),
    "PermutationMax" => Some((1, 1)),
    "PermutationMin" => Some((1, 1)),
    "PermutationOrder" => Some((1, 1)),
    "PermutationPower" => Some((2, 2)),
    "Permutations" => Some((1, 2)),
    "PermutationSupport" => Some((1, 1)),
    "Combinatorica`UnrankPermutation" => Some((2, 2)),
    "Combinatorica`Cofactor" => Some((2, 2)),
    "Combinatorica`Partitions" => Some((1, 1)),
    "Combinatorica`Permutations" => Some((1, 1)),
    "Combinatorica`Derangements" => Some((1, 1)),
    "Combinatorica`NextPermutation" => Some((1, 1)),
    "Combinatorica`StableMarriage" => Some((2, 2)),
    "Combinatorica`SymmetricGroup" => Some((1, 1)),
    "Combinatorica`AlternatingGroup" => Some((1, 1)),
    "Combinatorica`CyclicGroup" => Some((1, 1)),
    "Combinatorica`DihedralGroup" => Some((1, 1)),
    "RamanujanTau" => Some((1, 1)),
    "RamanujanTauTheta" => Some((1, 1)),
    "RamanujanTauZ" => Some((1, 1)),
    "RamanujanTauL" => Some((1, 1)),
    "PowersRepresentations" => Some((3, 3)),
    "BarnesG" => Some((1, 1)),
    "Piecewise" => Some((1, 2)),
    "PlanarAngle" => Some((1, 2)),
    "PolygonCoordinates" => Some((1, 1)),
    "Plot" => Some((2, 2)),
    "Pochhammer" => Some((2, 2)),
    // Unrestricted, like the other graphics primitive heads (`Line`,
    // `Polygon`, `Arrow`, …) that also carry no entry here: a Demonstrations
    // idiom applies a control-variable head directly to a point list plus a
    // trailing option, e.g. `renderMode[pts, VertexNormals -> Automatic]`
    // where `renderMode` may be bound to `Point`. Graphics/Graphics3D parsing
    // already reads only the first argument and ignores the rest, so `Point`
    // must accept them the same way instead of raising a spurious argx
    // message and staying unevaluated.
    "PoissonDistribution" => Some((1, 1)),
    "PoissonProcess" => Some((1, 1)),
    "PolarPlot" => Some((2, 2)),
    "PolyGamma" => Some((1, 2)),
    "PolyLog" => Some((2, 3)),
    "PolynomialMod" => Some((2, 2)),
    "PolygonalNumber" => Some((1, 2)),
    "PolynomialQ" => Some((1, 2)),
    "RationalExpressionQ" => Some((2, 2)),
    "PolynomialQuotient" => Some((3, 3)),
    "PolynomialQuotientRemainder" => Some((3, 3)),
    "PolynomialRemainder" => Some((3, 3)),
    "Position" => Some((1, 4)),
    "PositionIndex" => Some((1, 1)),
    "PositionLargest" => Some((1, 3)),
    "PositionSmallest" => Some((1, 3)),
    "Positive" => Some((1, 1)),
    "PositiveDefiniteMatrixQ" => Some((1, 1)),
    "PositiveSemidefiniteMatrixQ" => Some((1, 1)),
    "Power" => Some((0, usize::MAX)),
    "PowerExpand" => Some((1, 2)),
    "PowerMod" => Some((3, 3)),
    "PowerModList" => Some((3, 3)),
    "PowerRange" => Some((1, 3)),
    "Precision" => Some((1, 1)),
    "Prepend" => Some((1, 2)),
    "Prime" => Some((1, 1)),
    "PrimePi" => Some((1, 1)),
    "PrimeQ" => Some((1, 1)),
    "RootOfUnityQ" => Some((1, 1)),
    "PrimeZetaP" => Some((1, 1)),
    "PrimitiveRoot" => Some((1, 2)),
    "PrimitiveRootList" => Some((1, 1)),
    "PrincipalComponents" => Some((1, 1)),
    "ProductLog" => Some((1, 2)),
    "PseudoInverse" => Some((1, 1)),
    "QBinomial" => Some((3, 3)),
    "QFactorial" => Some((2, 2)),
    "QGamma" => Some((2, 2)),
    "QPochhammer" => Some((1, 3)),
    "QRDecomposition" => Some((1, 2)),
    "SchurDecomposition" => Some((1, 1)),
    "HessenbergDecomposition" => Some((1, 1)),
    "QuadraticIrrationalQ" => Some((1, 1)),
    // Options (TargetStructure) ride beyond the matrix argument.
    "SingularValueDecomposition" => Some((1, 2)),
    "JordanDecomposition" => Some((1, 1)),
    "JordanReduce" => Some((1, 1)),
    "SingularValueList" => Some((1, 2)),
    "Quantile" => Some((2, 3)),
    "Quantity" => Some((1, 2)),
    "QuantityMagnitude" => Some((1, 2)),
    "QuantityUnit" => Some((1, 1)),
    "Quartiles" => Some((1, 2)),
    "PercentForm" => Some((1, 2)),
    "Quiet" => Some((1, 3)),
    "Quotient" => Some((2, 3)),
    "QuotientRemainder" => Some((2, 2)),
    "Ramp" => Some((1, 1)),
    "RandomChoice" => Some((1, 2)),
    "RandomColor" => Some((0, 2)),
    "RandomDate" => Some((0, 2)),
    "Total" => Some((1, 2)),
    "RandomImage" => Some((0, 3)),
    "RandomPermutation" => Some((1, 2)),
    "RandomSample" => Some((1, 2)),
    "RandomTime" => Some((0, 2)),
    "RandomVariate" => Some((1, 2)),
    "Range" => Some((1, 3)),
    "RankedMax" => Some((2, 2)),
    "RankedMin" => Some((2, 2)),
    "Rational" => Some((2, 2)),
    "Rationalize" => Some((1, 2)),
    "Ratios" => Some((1, 3)),
    "RayleighDistribution" => Some((1, 1)),
    "Re" => Some((1, 1)),
    "Read" => Some((1, 2)),
    "ReadLine" => Some((1, 1)),
    "ReadList" => Some((1, 3)),
    // One or two positional arguments plus any number of option rules;
    // `ReadString` itself reports `ReadString::argt` for a third positional.
    "ReadString" => Some((1, usize::MAX)),
    "RealAbs" => Some((1, 1)),
    "RealDigits" => Some((1, 4)),
    "RealExponent" => Some((1, 2)),
    "RealSign" => Some((1, 1)),
    "RealValuedNumberQ" => Some((1, 1)),
    "RealValuedNumericQ" => Some((1, 1)),
    "NearestTo" => Some((1, 2)),
    "Reap" => Some((1, 3)),
    "RecurrenceTable" => Some((3, usize::MAX)),
    // `Reduce[expr]` eliminates every variable of the statement.
    "Refine" => Some((1, 2)),
    "ReflectionMatrix" => Some((1, 1)),
    "RegionBounds" => Some((1, 2)),
    "RegionCentroid" => Some((1, 1)),
    "RegionBoundary" => Some((1, 1)),
    "RegionDimension" => Some((1, 1)),
    "RegionEmbeddingDimension" => Some((1, 1)),
    "RegionMember" => Some((1, 2)),
    "RegionDistance" => Some((1, 2)),
    "RegionNearest" => Some((1, 2)),
    "SignedRegionDistance" => Some((1, 2)),
    "FindShortestCurve" => Some((3, 3)),
    "ShortestCurveDistance" => Some((3, 3)),
    "RegionWithin" => Some((2, 2)),
    "ReIm" => Some((1, 1)),
    "RelationGraph" => Some((2, 3)),
    "ReleaseHold" => Some((1, 1)),
    "Release" => Some((1, 1)),
    "RemoveDiacritics" => Some((1, 1)),
    "RenameDirectory" => Some((2, 2)),
    "TimeZoneConvert" => Some((1, 2)),
    "Transliterate" => Some((1, 2)),
    // 1-arg form is the unapplied operator form Replace[rules][expr].
    "Replace" => Some((1, 4)),
    "ReplaceList" => Some((1, 3)),
    // 1-arg forms are the unapplied operator form, e.g. ReplaceAll[rules][expr].
    "ReplaceAll" => Some((1, 2)),
    // 2-arg form is the operator form ReplaceAt[rules, pos][expr].
    "ReplaceAt" => Some((2, 3)),
    "ReplacePart" => Some((1, 4)),
    "CloudExport" => Some((2, 3)),
    "Return" => Some((0, 2)),
    "ReplaceRepeated" => Some((1, 2)),
    "Rescale" => Some((1, 3)),
    "Rest" => Some((1, 1)),
    "Resultant" => Some((3, 3)),
    "Reverse" => Some((1, 2)),
    "ReverseGraph" => Some((1, 1)),
    "DirectedGraph" => Some((1, usize::MAX)),
    "UndirectedGraph" => Some((1, usize::MAX)),
    "FindHamiltonianPath" => Some((1, 3)),
    "ReverseSort" => Some((1, 2)),
    "ReverseSortBy" => Some((1, 3)),
    "RiemannR" => Some((1, 1)),
    "Riffle" => Some((2, 3)),
    "RightComposition" => Some((0, usize::MAX)),
    "RomanNumeral" => Some((1, 1)),
    "FromRomanNumeral" => Some((1, 1)),
    "Root" => Some((1, 3)),
    "RootReduce" => Some((1, 1)),
    "NumberFieldSignature" => Some((1, 3)),
    "RootMeanSquare" => Some((1, 1)),
    "Roots" => Some((2, 2)),
    "RogersTanimotoDissimilarity" => Some((2, 2)),
    "RussellRaoDissimilarity" => Some((2, 2)),
    "RotateLeft" => Some((1, 2)),
    "RotateRight" => Some((1, 2)),
    "RotationMatrix" => Some((1, 2)),
    "RotationTransform" => Some((1, 3)),
    "Round" => Some((1, 2)),
    "RowReduce" => Some((1, 1)),
    "Rule" => Some((2, 2)),
    "RulePlot" => Some((1, usize::MAX)),
    "Run" => Some((1, 1)),
    "RunProcess" => Some((1, usize::MAX)),
    "Save" => Some((2, 2)),
    "DumpSave" => Some((1, 3)),
    "SawtoothWave" => Some((1, 2)),
    "ScalarTripleProduct" => Some((3, 3)),
    "ScalingMatrix" => Some((1, 2)),
    "ScalingTransform" => Some((1, 3)),
    "ReflectionTransform" => Some((1, 2)),
    "ShearingTransform" => Some((3, 4)),
    "Scan" => Some((1, 3)),
    "Sec" => Some((1, 1)),
    "SecDegrees" => Some((1, 1)),
    "Sech" => Some((1, 1)),
    "SeedRandom" => Some((0, 1)),
    "Select" => Some((1, 3)),
    "SelectFirst" => Some((1, 3)),
    "SequenceAlignment" => Some((2, 2)),
    "SequenceCases" => Some((2, 3)),
    "SequencePosition" => Some((2, 3)),
    "SequenceReplace" => Some((1, 3)),
    "SequenceSplit" => Some((2, 3)),
    "SubsetReplace" => Some((1, 3)),
    "Series" => Some((2, usize::MAX)),
    "SeriesCoefficient" => Some((2, usize::MAX)),
    "Set" => Some((2, 2)),
    "SetAttributes" => Some((2, 2)),
    "SetCoordinates" => Some((0, 1)),
    "SetDirectory" => Some((0, 1)),
    "SetPrecision" => Some((2, 2)),
    "SetAccuracy" => Some((2, 2)),
    "SetStreamPosition" => Some((2, 2)),
    "Sharpen" => Some((1, 2)),
    "ShearingMatrix" => Some((3, 3)),
    "Sign" => Some((1, 1)),
    "Simplify" => Some((1, 2)),
    "Sin" => Some((1, 1)),
    "SinDegrees" => Some((1, 1)),
    "Sinc" => Some((1, 1)),
    "Sinh" => Some((1, 1)),
    "SinIntegral" => Some((1, 1)),
    "SinhIntegral" => Some((1, 1)),
    "Skewness" => Some((1, 1)),
    // 1-arg Solve[eqns] auto-detects the variables.
    "SolveAlways" => Some((2, 2)),
    "SokalSneathDissimilarity" => Some((2, 2)),
    "SocketConnect" => Some((1, 2)),
    "SocketListener" => Some((1, 1)),
    "SocketReadMessage" => Some((1, usize::MAX)),
    "SocketReadyQ" => Some((1, 2)),
    "Sockets" => Some((0, 2)),
    "SocketWaitAll" => Some((1, 2)),
    "SocketWaitNext" => Some((1, 2)),
    "Sort" => Some((1, 2)),
    "SortBy" => Some((1, 3)),
    "SparseArray" => Some((1, 4)),
    "LexicographicSort" => Some((1, 2)),
    "Sow" => Some((1, 2)),
    "SphericalBesselJ" => Some((2, 2)),
    "SphericalBesselY" => Some((2, 2)),
    "SphericalHankelH1" => Some((2, 2)),
    "SphericalHankelH2" => Some((2, 2)),
    "SphericalHarmonicY" => Some((4, 4)),
    "Splice" => Some((1, 2)),
    "Split" => Some((1, 2)),
    "SplitBy" => Some((1, 2)),
    "Sqrt" => Some((1, 1)),
    "SquaredEuclideanDistance" => Some((2, 2)),
    "SquareMatrixQ" => Some((1, 1)),
    "PerfectNumberQ" => Some((1, 1)),
    "SquaresR" => Some((2, 2)),
    "SquareWave" => Some((1, 2)),
    "StandardDeviation" => Some((1, 1)),
    "Standardize" => Some((1, 3)),
    "StreamPosition" => Some((1, 1)),
    "Streams" => Some((0, 1)),
    // (1, …): the one-argument operator form, e.g. StringContainsQ["G"],
    // represents an operator applied later (matches StringFreeQ below).
    "StringContainsQ" => Some((1, 2)),
    "StringDrop" => Some((2, 2)),
    "StringEndsQ" => Some((1, 2)),
    "StringExtract" => Some((2, usize::MAX)),
    "StringFreeQ" => Some((1, 2)),
    "StringInsert" => Some((3, 3)),
    "StringLength" => Some((1, 1)),
    "StringMatchQ" => Some((1, 2)),
    "StringPadLeft" => Some((1, 3)),
    "StringPadRight" => Some((1, 3)),
    "StringPart" => Some((2, 2)),
    "StringPartition" => Some((2, 3)),
    "StringQ" => Some((1, 1)),
    "StringRepeat" => Some((2, 3)),
    "StringReplace" => Some((1, 3)),
    "StringReplacePart" => Some((2, 3)),
    "StringReplaceList" => Some((2, 3)),
    "StringReverse" => Some((1, 1)),
    "StringRiffle" => Some((1, usize::MAX)),
    "StringRotateLeft" => Some((1, 2)),
    "StringRotateRight" => Some((1, 2)),
    "StringTake" => Some((2, 2)),
    "StringTakeDrop" => Some((2, 2)),
    "StringToByteArray" => Some((1, 2)),
    "StringToStream" => Some((1, 1)),
    "StringTrim" => Some((1, 2)),
    "StruveH" => Some((2, 2)),
    "StruveL" => Some((2, 2)),
    "StudentTDistribution" => Some((1, 3)),
    "Subdivide" => Some((1, 3)),
    "FindDivisions" => Some((2, 3)),
    "Subfactorial" => Some((1, 1)),
    "FareySequence" => Some((1, 2)),
    "NumberDigit" => Some((2, 3)),
    "NumberExpand" => Some((1, 3)),
    "NumberDecompose" => Some((2, 2)),
    "NumberCompose" => Some((2, 2)),
    "Fibonorial" => Some((1, 1)),
    "LogBarnesG" => Some((1, 1)),
    "DirichletCharacter" => Some((3, 3)),
    "DirichletConvolve" => Some((4, 4)),
    "MinkowskiQuestionMark" => Some((1, 1)),
    "DirichletL" => Some((3, 3)),
    "UniformSumDistribution" => Some((1, 2)),
    "BetaBinomialDistribution" => Some((3, 3)),
    "BetaNegativeBinomialDistribution" => Some((3, 3)),
    "ExpGammaDistribution" => Some((3, 3)),
    "LogGammaDistribution" => Some((3, 3)),
    "BetaPrimeDistribution" => Some((2, 4)),
    "JulianDate" => Some((0, 2)),
    "NoncentralChiSquareDistribution" => Some((2, 2)),
    "NoncentralStudentTDistribution" => Some((2, 2)),
    "MarcumQ" => Some((3, 4)),
    "OwenT" => Some((2, 2)),
    "ExponentialPowerDistribution" => Some((3, 3)),
    "CommonestFilter" => Some((2, 2)),
    "TransitiveClosureGraph" => Some((1, 1)),
    "BipartiteGraphQ" => Some((1, 1)),
    "GlobalClusteringCoefficient" => Some((1, 2)),
    "MeanDegreeConnectivity" => Some((1, 2)),
    "GraphAssortativity" => Some((1, 2)),
    "GraphDensity" => Some((1, 1)),
    "MeanClusteringCoefficient" => Some((1, 1)),
    "MeanGraphDistance" => Some((1, 1)),
    "CompleteGraphQ" => Some((1, 2)),
    "AdjacencyList" => Some((1, 3)),
    "EdgeIndex" => Some((2, 2)),
    "IncidenceList" => Some((2, 3)),
    "EmptyGraphQ" => Some((1, 1)),
    "HamiltonianGraphQ" => Some((1, 1)),
    "HermiteDecomposition" => Some((1, 1)),
    "LoopFreeGraphQ" => Some((1, 1)),
    "PathGraphQ" => Some((1, 1)),
    "PlanarGraphQ" => Some((1, 1)),
    "SimpleGraphQ" => Some((1, 1)),
    "SimplePolygonQ" => Some((1, 1)),
    "FindClique" => Some((1, 3)),
    "FindIndependentEdgeSet" => Some((1, 1)),
    "FindIndependentVertexSet" => Some((1, 3)),
    "VertexInComponent" => Some((2, 3)),
    "VertexOutComponent" => Some((2, 3)),
    "FindMinimumCostFlow" => Some((2, 5)),
    // The graph functions, as wolframscript counts their arguments.
    "AcyclicGraphQ" => Some((1, 1)),
    "AdjacencyMatrix" => Some((1, 1)),
    "BetweennessCentrality" => Some((1, 1)),
    "ChromaticPolynomial" => Some((1, 2)),
    "ClosenessCentrality" => Some((1, 1)),
    "ConnectedComponents" => Some((1, 2)),
    "ConnectedGraphComponents" => Some((1, 2)),
    "ConnectedGraphQ" => Some((1, 1)),
    "DegreeCentrality" => Some((1, 2)),
    "DirectedGraphQ" => Some((1, 1)),
    "EdgeAdd" => Some((2, usize::MAX)),
    "EccentricityCentrality" => Some((1, 1)),
    "EdgeBetweennessCentrality" => Some((1, 1)),
    "EdgeContract" => Some((2, 2)),
    "EdgeCount" => Some((1, 2)),
    "EdgeDelete" => Some((2, usize::MAX)),
    "EdgeList" => Some((1, 2)),
    "EdgeQ" => Some((2, 2)),
    "EdgeTags" => Some((1, 2)),
    "EigenvectorCentrality" => Some((1, 2)),
    "EulerianGraphQ" => Some((1, 1)),
    "FindMaximumFlow" => Some((3, 4)),
    "FindSpanningTree" => Some((1, 1)),
    "GraphComplement" => Some((1, 1)),
    "GraphDisjointUnion" => Some((1, usize::MAX)),
    "GraphEmbedding" => Some((1, 3)),
    "GraphPower" => Some((1, 2)),
    "GraphReciprocity" => Some((1, 1)),
    "IncidenceMatrix" => Some((1, 1)),
    "IndexGraph" => Some((1, 2)),
    "KatzCentrality" => Some((2, 3)),
    "KirchhoffMatrix" => Some((1, 1)),
    "LocalClusteringCoefficient" => Some((1, 3)),
    "GraphHub" => Some((1, 2)),
    "MixedGraphQ" => Some((1, 1)),
    "MultigraphQ" => Some((1, 1)),
    "PageRankCentrality" => Some((1, 3)),
    "TopologicalSort" => Some((1, 1)),
    "TreeGraphQ" => Some((1, 1)),
    "TuttePolynomial" => Some((1, 2)),
    "UndirectedGraphQ" => Some((1, 1)),
    "VertexAdd" => Some((2, usize::MAX)),
    "VertexContract" => Some((2, 2)),
    "VertexCount" => Some((1, 2)),
    "VertexDegree" => Some((1, 2)),
    "VertexDelete" => Some((2, usize::MAX)),
    "VertexIndex" => Some((2, 2)),
    "VertexList" => Some((1, 2)),
    "VertexReplace" => Some((2, usize::MAX)),
    "WeaklyConnectedComponents" => Some((1, 2)),
    "WeaklyConnectedGraphQ" => Some((1, 1)),
    "WeightedAdjacencyMatrix" => Some((1, 2)),
    "WeightedGraphQ" => Some((1, 1)),
    "NearestNeighborGraph" => Some((1, 3)),
    "NeighborhoodGraph" => Some((2, 3)),
    "ZTest" => Some((1, 4)),
    "RiceDistribution" => Some((2, 3)),
    "FisherRatioTest" => Some((1, 3)),
    "TriangularDistribution" => Some((0, 2)),
    "JohnsonDistribution" => Some((3, 5)),
    "MaxwellDistribution" => Some((1, 1)),
    "BirnbaumSaundersDistribution" => Some((2, 2)),
    "LevyDistribution" => Some((2, 2)),
    "LindleyDistribution" => Some((1, 1)),
    "MarchenkoPasturDistribution" => Some((1, 2)),
    "WignerSemicircleDistribution" => Some((1, 2)),
    "SechDistribution" => Some((0, 2)),
    "MoyalDistribution" => Some((0, 2)),
    "NakagamiDistribution" => Some((2, 2)),
    "BorelTannerDistribution" => Some((2, 2)),
    "PoissonConsulDistribution" => Some((2, 2)),
    "SuzukiDistribution" => Some((2, 2)),
    "MeixnerDistribution" => Some((4, 4)),
    "BenktanderGibratDistribution" => Some((2, 2)),
    "GumbelDistribution" => Some((0, 2)),
    "SkewNormalDistribution" => Some((3, 3)),
    "ZipfDistribution" => Some((1, 2)),
    "BenfordDistribution" => Some((1, 1)),
    "BenktanderWeibullDistribution" => Some((2, 2)),
    "SinghMaddalaDistribution" => Some((3, 3)),
    "WaringYuleDistribution" => Some((1, 2)),
    "Subsequences" => Some((1, 3)),
    "SubsetMap" => Some((2, 3)),
    "SubsetQ" => Some((2, 2)),
    "Subsets" => Some((1, 3)),
    "Subtract" => Some((2, 2)),
    "SubtractSides" => Some((1, 2)),
    "Surd" => Some((2, 2)),
    "Symbol" => Some((1, 1)),
    "SymbolName" => Some((1, 1)),
    "SymmetricMatrixQ" => Some((1, 1)),
    "SymmetricPolynomial" => Some((2, 2)),
    "SymmetricReduction" => Some((2, 3)),
    "PowerSymmetricPolynomial" => Some((1, 2)),
    "Symmetrize" => Some((1, 2)),
    // `Table[expr]`/`Do[expr]` — a body with no iterator — is accepted:
    // wolframscript reports "1 or more arguments are expected".
    "Table" => Some((1, usize::MAX)),
    // Take[expr] / Drop[expr] take and drop nothing: they return expr.
    "Take" => Some((1, usize::MAX)),
    "TakeDrop" => Some((2, 2)),
    "TakeLargest" => Some((1, 3)),
    "TakeLargestBy" => Some((2, 4)),
    "TakeSmallest" => Some((1, 3)),
    "TakeSmallestBy" => Some((2, 4)),
    "TakeWhile" => Some((2, 2)),
    "Tally" => Some((1, 2)),
    "Tan" => Some((1, 1)),
    "TanDegrees" => Some((1, 1)),
    "Tanh" => Some((1, 1)),
    "SatisfiabilityCount" => Some((1, 2)),
    "SatisfiableQ" => Some((1, 2)),
    "TautologyQ" => Some((1, 2)),
    "FileTemplate" => Some((1, 2)),
    "XMLTemplate" => Some((1, 2)),
    "TensorProduct" => Some((1, usize::MAX)),
    "TensorContract" => Some((2, 2)),
    "TensorRank" => Some((1, 1)),
    "Convert`TeX`ExpressionToTeX" => Some((1, 1)),
    "TextCases" => Some((2, 3)),
    "TextSentences" => Some((1, 2)),
    "TextWords" => Some((1, 2)),
    "Thread" => Some((1, 3)),
    "Through" => Some((1, 2)),
    "ToBoxes" => Some((1, 2)),
    "ToCharacterCode" => Some((1, 2)),
    "SavitzkyGolayMatrix" => Some((2, 3)),
    "ToExpression" => Some((1, 3)),
    // `CodeParse[src, opts…]` — the source, then any number of options.
    "CodeParser`CodeTokenize"
    | "CodeParser`CodeConcreteParse"
    | "CodeParser`CodeParse" => Some((1, usize::MAX)),
    "MakeExpression" => Some((1, 2)),
    "ToFileName" => Some((1, 2)),
    "Together" => Some((1, 1)),
    "ToLowerCase" => Some((1, 1)),
    "ToPolarCoordinates" => Some((1, 1)),
    "ToRadicals" => Some((1, 1)),
    "ToRules" => Some((1, 1)),
    "ToSphericalCoordinates" => Some((1, 1)),
    "ToString" => Some((1, 2)),
    "ToUpperCase" => Some((1, 1)),
    "Tr" => Some((1, 3)),
    "TransformationMatrix" => Some((1, 1)),
    "TranslationTransform" => Some((1, 1)),
    "Transpose" => Some((1, 2)),
    "TensorTranspose" => Some((1, 2)),
    "Triangle" => Some((0, 1)),
    "TriangleCenter" => Some((1, 2)),
    "TriangleConstruct" => Some((1, 2)),
    "TriangleMeasurement" => Some((1, 2)),
    "TriangleWave" => Some((1, 2)),
    "TrigReduce" => Some((1, 1)),
    "TrigToExp" => Some((1, 1)),
    "TrimmedMean" => Some((1, 2)),
    "TrimmedVariance" => Some((1, 2)),
    "TrueQ" => Some((1, 1)),
    "Tuples" => Some((1, 2)),
    "TuringMachine" => Some((1, 3)),
    "Uncompress" => Some((1, 2)),
    "Unequal" => Some((0, usize::MAX)),
    "UnequalTo" => Some((1, 1)),
    "UniformDistribution" => Some((1, 1)),
    "Unique" => Some((0, 2)),
    "UnitaryMatrixQ" => Some((1, 1)),
    "UnitBox" => Some((1, usize::MAX)),
    "Unitize" => Some((1, 2)),
    "UnitStep" => Some((1, usize::MAX)),
    "UnitTriangle" => Some((1, usize::MAX)),
    "UnitVector" => Some((1, 2)),
    "UpperCaseQ" => Some((1, 1)),
    "UpperTriangularize" => Some((1, 2)),
    "UpperTriangularMatrixQ" => Some((1, 2)),
    "Upsample" => Some((2, 4)),
    "UpValues" | "DownValues" | "OwnValues" | "SubValues" | "NValues"
    | "DefaultValues" | "FormatValues" | "Messages" => Some((1, 1)),
    "URLParse" => Some((1, 2)),
    "ValueQ" => Some((1, 1)),
    "Values" => Some((1, 2)),
    "Variables" => Some((1, 1)),
    "Variance" => Some((1, 1)),
    "VectorAngle" => Some((2, 2)),
    "VertexQ" => Some((2, 2)),
    "DihedralAngle" => Some((2, 2)),
    "Volume" => Some((1, 5)),
    "VectorGreater" => Some((1, 2)),
    "VectorGreaterEqual" => Some((1, 2)),
    "VectorLess" => Some((1, 2)),
    "VectorLessEqual" => Some((1, 2)),
    "VectorQ" => Some((1, 2)),
    "VertexEccentricity" => Some((2, 2)),
    "VertexInDegree" => Some((1, 2)),
    "VertexOutDegree" => Some((1, 2)),
    "WeberE" => Some((2, 3)),
    "WeibullDistribution" => Some((2, 3)),
    "WarpingCorrespondence" => Some((2, 3)),
    "WeierstrassP" => Some((2, 2)),
    "WeierstrassPPrime" => Some((2, 2)),
    // Which accepts any even count (Which[] -> Null); an odd count is reported
    // by which_ast itself with the Which::argct/argctu messages, so it is not
    // registered here.
    "While" | "Until" => Some((1, 2)),
    "WignerD" => Some((2, 4)),
    "WinsorizedMean" => Some((1, 2)),
    "WinsorizedVariance" => Some((1, 2)),
    // With[spec, …, body] takes any number of local variable specifications,
    // each scoped inside the ones before it.
    "With" => Some((2, usize::MAX)),
    "WordCount" => Some((1, 1)),
    "TagSet" | "TagSetDelayed" => Some((2, usize::MAX)),
    "Break" | "Continue" => Some((0, 2)),
    "Switch" => Some((1, usize::MAX)),
    "WhiteNoiseProcess" => Some((0, 1)),
    "ClockGauge" => Some((1, 2)),
    "CommunityGraphPlot" => Some((1, 2)),
    "SelectionMove" => Some((3, 4)),
    "MusicPlot" => Some((1, 1)),
    "WebAudioSearch" => Some((1, 3)),
    "FindGraphIsomorphism" => Some((2, 3)),
    "PolynomialReduce" => Some((2, usize::MAX)),
    "FilePrint" => Some((1, 2)),
    "GeoNearest" => Some((2, 3)),
    "NotebookGet" => Some((0, 1)),
    "NotebookClose" => Some((0, 1)),
    "StableDistribution" => Some((1, 5)),
    "PossibleZeroQ" => Some((1, 1)),
    "ToColor" => Some((2, 2)),
    "MeshRegion" => Some((1, 2)),
    "WeightedData" => Some((1, 2)),
    "TimeRemaining" => Some((0, 0)),
    "ArrayPlot" => Some((0, 1)),
    "FullMoon" | "NewMoon" => Some((0, 1)),
    "DirectoryQ" => Some((1, 1)),
    "Play" => Some((2, 2)),
    "FindFile" => Some((1, 2)),
    "TorusGraph" => Some((1, 1)),
    "AddTo" | "SubtractFrom" | "TimesBy" | "DivideBy" | "AssociateTo" => {
      Some((2, 2))
    }
    "Increment" | "Decrement" | "PreIncrement" | "PreDecrement" => Some((1, 1)),
    "Unset" => Some((1, 1)),
    "RunThrough" => Some((2, 2)),
    "WordCounts" => Some((1, 2)),
    "WordFrequency" => Some((2, 3)),
    "Write" => Some((2, usize::MAX)),
    "WriteString" => Some((2, usize::MAX)),
    "WriteLine" => Some((2, 2)),
    "YuleDissimilarity" => Some((2, 2)),
    "Zeta" => Some((1, 2)),
    "HurwitzZeta" => Some((2, 2)),
    "AnglePath" => Some((1, 3)),
    "Block" => Some((2, 2)),
    "KnownUnitQ" => Some((1, 2)),
    "ListLinePlot3D" => Some((1, 1)),
    "ListPlot3D" => Some((1, 1)),
    "ListPointPlot3D" => Some((1, 1)),
    "ListSurfacePlot3D" => Some((1, 1)),
    "ListStreamPlot" => Some((1, 1)),
    "ListVectorPlot" => Some((1, 1)),
    "KochCurve" => Some((1, 2)),
    "Random" => Some((0, 3)),
    "RandomInteger" => Some((0, 2)),
    "RandomReal" => Some((0, 2)),
    "TagUnset" => Some((2, 2)),
    "UnitConvert" => Some((1, 2)),
    // Argument counts taken from wolframscript's own messages (`f[]`),
    // confirmed one below and one above the range.
    "ARIMAProcess" => Some((1, 6)),
    "ARMAProcess" => Some((1, 5)),
    "ARProcess" => Some((1, 4)),
    "AbsArgPlot" => Some((2, 2)),
    "AbsoluteCorrelationFunction" => Some((2, 3)),
    "AbsoluteFileName" => Some((1, 1)),
    "AbsoluteTiming" => Some((1, 1)),
    "AdjacencyGraph" => Some((1, 2)),
    "AiryAiZero" => Some((1, 2)),
    "AiryBiZero" => Some((1, 2)),
    "AlgebraicNumber" => Some((2, 2)),
    "ToNumberField" => Some((1, 4)),
    "AlphaChannel" => Some((1, 1)),
    "AndersonDarlingTest" => Some((1, 3)),
    "AngleVector" => Some((1, 2)),
    "AnnotationDelete" => Some((1, 2)),
    "AnnotationKeys" => Some((1, 1)),
    "AnnotationValue" => Some((2, 2)),
    "ArcCurvature" => Some((2, 3)),
    "ArrayFilter" => Some((3, 3)),
    "ArrayResample" => Some((2, 4)),
    "Asymptotic" => Some((2, 2)),
    "AsymptoticSolve" => Some((3, 4)),
    "AtomCount" => Some((1, 2)),
    "AtomList" => Some((1, 3)),
    "AudioChannels" => Some((1, 1)),
    "AudioData" => Some((1, 2)),
    "AudioJoin" => Some((1, usize::MAX)),
    "AudioLength" => Some((1, 1)),
    "AudioNormalize" => Some((1, 2)),
    "AudioPad" => Some((2, 3)),
    "AudioPlot" => Some((1, 1)),
    "AudioQ" => Some((1, 1)),
    "AudioReverse" => Some((1, 1)),
    "AudioSampleRate" => Some((1, 1)),
    "AudioType" => Some((1, 1)),
    "AugmentedSymmetricPolynomial" => Some((1, 2)),
    "BSplineBasis" => Some((2, 3)),
    "BSplineFunction" => Some((1, 2)),
    "BarChart" => Some((1, 1)),
    "BarabasiAlbertGraphDistribution" => Some((2, 2)),
    "BaseDecode" => Some((1, 2)),
    "BaseEncode" => Some((1, 2)),
    "BatesDistribution" => Some((1, 2)),
    "BeckmannDistribution" => Some((4, 5)),
    "BeniniDistribution" => Some((3, 3)),
    "BernoulliGraphDistribution" => Some((2, 2)),
    "BernoulliProcess" => Some((1, 1)),
    "BesselYZero" => Some((2, 3)),
    "BezierFunction" => Some((1, 2)),
    "BinaryDeserialize" => Some((1, 2)),
    "BinaryImageQ" => Some((1, 1)),
    "BinarySerialize" => Some((1, 1)),
    "BinomialDistribution" => Some((2, 2)),
    "BinomialProcess" => Some((1, 1)),
    "BiweightMidvariance" => Some((1, 2)),
    "Blend" => Some((1, 3)),
    "BlockDiagonalMatrix" => Some((1, 2)),
    "BlomqvistBeta" => Some((1, 3)),
    "BodePlot" => Some((1, 2)),
    "BohmanWindow" => Some((1, 1)),
    "BondCount" => Some((1, 2)),
    "BondList" => Some((1, 3)),
    "BooleanConvert" => Some((1, 3)),
    "BooleanFunction" => Some((1, 4)),
    "BooleanRegion" => Some((2, usize::MAX)),
    "BoxWhiskerChart" => Some((1, 2)),
    "BubbleChart" => Some((1, 1)),
    "BubbleHistogram" => Some((1, 3)),
    "ButterflyGraph" => Some((1, 2)),
    "ButterworthFilterModel" => Some((1, 2)),
    "CalendarConvert" => Some((1, 2)),
    "CandlestickChart" => Some((1, 1)),
    "CanonicalGraph" => Some((1, 1)),
    "CanonicalName" => Some((1, 1)),
    "CaputoD" => Some((2, 2)),
    "Cashflow" => Some((1, 2)),
    "Catch" => Some((1, 3)),
    "CategoricalDistribution" => Some((1, 2)),
    "CauchyMatrix" => Some((1, 2)),
    "CayleyGraph" => Some((1, 1)),
    "CensoredDistribution" => Some((2, usize::MAX)),
    "CenteredInterval" => Some((1, 2)),
    "CharacterName" => Some((1, 2)),
    "Check" => Some((2, usize::MAX)),
    "CheckAbort" => Some((2, 2)),
    "CholeskyDecomposition" => Some((1, 1)),
    "CircularArcThrough" => Some((1, 3)),
    "Circumsphere" => Some((1, 1)),
    "ConvexHullMesh" => Some((1, 1)),
    "Format" => Some((1, 3)),
    "RandomComplex" => Some((0, 2)),
    "TracePrint" => Some((1, 2)),
    "TraceScan" => Some((2, 4)),
    "UnixTime" => Some((0, 1)),
    "ClassifierMeasurements" => Some((2, 3)),
    "Classify" => Some((1, 3)),
    "Closing" => Some((2, 2)),
    "Collect" => Some((2, 4)),
    "ColorBalance" => Some((1, 2)),
    "ColorReplace" => Some((2, 3)),
    "Colorize" => Some((1, 1)),
    "Compile" => Some((2, 3)),
    "CompiledFunction" => Some((8, 8)),
    "CompleteGraph" => Some((1, 1)),
    "ComponentMeasurements" => Some((2, 4)),
    "ComposeSeries" => Some((1, usize::MAX)),
    "CompoundPoissonDistribution" => Some((2, 2)),
    "CompressedData" => Some((1, 2)),
    "Condition" => Some((1, usize::MAX)),
    "ConditionalExpression" => Some((2, 3)),
    "Conditioned" => Some((2, usize::MAX)),
    "Confirm" => Some((1, 3)),
    "ConfirmAssert" => Some((1, 3)),
    "ConfirmBy" => Some((2, 4)),
    "ConfirmMatch" => Some((2, 4)),
    "ConfirmQuiet" => Some((1, 4)),
    "ConnectedMeshComponents" => Some((1, 1)),
    "ConstantArray" => Some((2, 3)),
    "Construct" => Some((1, usize::MAX)),
    "ContinuousWaveletData" => Some((1, 2)),
    "ContinuousWaveletTransform" => Some((1, 3)),
    "ControllabilityMatrix" => Some((1, 1)),
    "CorrelationFunction" => Some((2, 3)),
    "CoulombF" => Some((3, 3)),
    "CoulombG" => Some((3, 3)),
    "CoulombH1" | "CoulombH2" => Some((3, 3)),
    "CoxianDistribution" => Some((2, 2)),
    "CramerVonMisesTest" => Some((1, 3)),
    "CrossingDetect" => Some((1, 2)),
    "Curry" => Some((1, 2)),
    "CycleGraph" => Some((1, 1)),
    "Cycles" => Some((1, 1)),
    "CylindricalDecomposition" => Some((1, 3)),
    "DSolve" => Some((1, usize::MAX)),
    "DagumDistribution" => Some((3, 3)),
    "Dataset" => Some((1, 3)),
    "DateBounds" => Some((1, 2)),
    "DateDifference" => Some((1, 3)),
    "DateList" => Some((0, 1)),
    "DateInterval" => Some((1, 6)),
    "DateListLogPlot" => Some((1, 2)),
    "DateListPlot" => Some((1, 2)),
    "DateRange" => Some((2, 4)),
    "DateValue" => Some((1, 3)),
    "DavisDistribution" => Some((3, 3)),
    "DayMatchQ" => Some((1, 2)),
    "DayRound" => Some((1, 3)),
    "Decompose" => Some((1, 2)),
    "DegreeGraphDistribution" => Some((1, 2)),
    "DeleteDuplicates" => Some((1, 3)),
    "DeleteMissing" => Some((1, 3)),
    "Dendrogram" => Some((1, 2)),
    "DensityHistogram" => Some((1, 3)),
    "DifferenceDelta" => Some((1, usize::MAX)),
    "DifferenceQuotient" => Some((1, usize::MAX)),
    "DifferenceRoot" => Some((1, 1)),
    "Dilation" => Some((2, 2)),
    "DiscreteConvolve" => Some((4, usize::MAX)),
    "DiscreteHadamardTransform" => Some((1, 1)),
    "DiscreteLimit" => Some((2, 2)),
    "DiscreteMarkovProcess" => Some((1, 2)),
    "DiscreteRatio" => Some((1, usize::MAX)),
    "DiscreteShift" => Some((1, usize::MAX)),
    "DiscreteWaveletData" => Some((1, 4)),
    "DiscreteWaveletPacketTransform" => Some((1, 3)),
    "DiscreteWaveletTransform" => Some((1, 3)),
    "DiscretizeRegion" => Some((1, 2)),
    "Dispatch" => Some((1, 2)),
    "Distributed" => Some((2, usize::MAX)),
    "DistributionChart" => Some((1, 2)),
    "DistributionParameterAssumptions" => Some((1, 1)),
    "Drop" => Some((1, usize::MAX)),
    "DuplicateFreeQ" => Some((1, 3)),
    "Duration" => Some((1, 2)),
    "DynamicModule" => Some((2, 2)),
    "EdgeTaggedGraph" => Some((1, 2)),
    "EdgeTaggedGraphQ" => Some((1, 1)),
    "EdgeWeightedGraphQ" => Some((1, 1)),
    "EllipticLog" => Some((2, 2)),
    "EmptyRegion" => Some((1, 1)),
    "Enclose" => Some((1, 3)),
    "EntityClassList" => Some((1, 1)),
    "EntityList" => Some((1, 2)),
    "EntityProperties" => Some((1, 1)),
    "Entropy" => Some((1, 2)),
    "Environment" => Some((1, 1)),
    "ErlangDistribution" => Some((2, 2)),
    "Erosion" => Some((2, 2)),
    "EstimatedDistribution" => Some((2, 3)),
    "EventSeries" => Some((1, 3)),
    "EventSeriesAccumulate" => Some((1, 1)),
    "Exists" => Some((2, 3)),
    "Expectation" => Some((2, usize::MAX)),
    "ExponentialGeneratingFunction" => Some((3, usize::MAX)),
    "ExportString" => Some((2, 2)),
    "ExpressionTree" => Some((1, 2)),
    "FRatioDistribution" => Some((2, 2)),
    "FailureDistribution" => Some((2, 2)),
    "FileBaseName" => Some((1, 1)),
    "FileNameJoin" => Some((1, usize::MAX)),
    "FilledPolarCurve" => Some((2, 2)),
    "FindCurvePath" => Some((1, 1)),
    "FindDistributionParameters" => Some((2, 3)),
    "FindEulerianCycle" => Some((1, 2)),
    "FindGeometricTransform" => Some((1, 2)),
    "FindGraphCommunities" => Some((1, 1)),
    "FindHamiltonianCycle" => Some((1, 2)),
    "RadialityCentrality" => Some((1, 2)),
    "FindPostmanTour" => Some((1, 2)),
    "FindSequenceFunction" => Some((1, usize::MAX)),
    "FindShortestPath" => Some((1, 3)),
    "FindThreshold" => Some((1, 1)),
    "FirstPassageTimeDistribution" => Some((2, 2)),
    "FisherZDistribution" => Some((2, 2)),
    "ForAll" => Some((2, 3)),
    "FourierCoefficient" => Some((3, usize::MAX)),
    "FourierCosCoefficient" => Some((3, usize::MAX)),
    "FourierCosSeries" => Some((3, usize::MAX)),
    "FourierCosTransform" => Some((3, usize::MAX)),
    "FourierSequenceTransform" => Some((3, usize::MAX)),
    "FourierSeries" => Some((3, usize::MAX)),
    "FourierSinCoefficient" => Some((3, usize::MAX)),
    "FourierSinSeries" => Some((3, usize::MAX)),
    "FourierSinTransform" => Some((3, usize::MAX)),
    "FourierTransform" => Some((3, usize::MAX)),
    "FourierTrigSeries" => Some((3, usize::MAX)),
    "FrenetSerretSystem" => Some((2, 3)),
    "FrobeniusReduce" => Some((1, 1)),
    "FileDate" => Some((1, 2)),
    "FromAbsoluteTime" => Some((1, 1)),
    "FromDateString" => Some((1, 2)),
    "FromUnixTime" => Some((1, 1)),
    "FunctionContinuous" => Some((2, 3)),
    "FunctionInterpolation" => Some((2, usize::MAX)),
    "FunctionRange" => Some((3, 4)),
    "GaborFilter" => Some((3, 4)),
    "GaborMatrix" => Some((2, 3)),
    "GaussianFilter" => Some((2, 3)),
    "GaussianMatrix" => Some((1, 2)),
    "GaussianWindow" => Some((1, 2)),
    "GeneralizedLinearModelFit" => Some((1, 3)),
    "GeneratingFunction" => Some((3, usize::MAX)),
    "GeoAntipode" => Some((1, 1)),
    "GeoBounds" => Some((1, 2)),
    "GeoDestination" => Some((2, 2)),
    "GeoDirection" => Some((2, 2)),
    "GeoDistance" => Some((1, 2)),
    "GeoGridPosition" => Some((2, 3)),
    "GeoHistogram" => Some((1, 3)),
    "GeoLength" => Some((1, 1)),
    "GeoPosition" => Some((1, 2)),
    "GeoRegionValuePlot" => Some((1, 1)),
    "GeometricMeanFilter" => Some((2, 2)),
    "HarmonicMeanFilter" | "RangeFilter" => Some((2, 2)),
    "GoodmanKruskalGamma" => Some((1, 3)),
    "GradientFilter" => Some((1, 2)),
    "GraphCenter" => Some((1, 1)),
    "GraphDiameter" => Some((1, 1)),
    "GraphPeriphery" => Some((1, 1)),
    "GraphPropertyDistribution" => Some((2, 2)),
    "GraphQ" => Some((1, 1)),
    "GraphRadius" => Some((1, 1)),
    "GroupOrbits" => Some((1, 3)),
    "GroupStabilizer" => Some((2, 3)),
    "Groupings" => Some((2, 3)),
    "HammingDistance" => Some((2, 2)),
    "HankelMatrix" => Some((1, 3)),
    "HazardFunction" => Some((1, 2)),
    "HighlightImage" => Some((2, 3)),
    "HilbertCurve" => Some((1, 2)),
    "Histogram" => Some((1, 3)),
    "HistogramTransform" => Some((1, 3)),
    "HoeffdingD" => Some((1, 3)),
    "HoldPattern" => Some((1, 1)),
    "HornerForm" => Some((1, 3)),
    "HotellingTSquareDistribution" => Some((2, 2)),
    "HoytDistribution" => Some((2, 2)),
    "HyperbolicDistribution" => Some((4, 5)),
    "HypercubeGraph" => Some((1, 1)),
    "HyperexponentialDistribution" => Some((2, 2)),
    "HypoexponentialDistribution" => Some((1, 1)),
    "Image" => Some((1, 2)),
    "ImageAdd" => Some((1, usize::MAX)),
    "ImageApply" => Some((2, 2)),
    "ImageConvolve" => Some((2, 2)),
    "ImageCorrelate" => Some((2, 3)),
    "ImageCrop" => Some((1, 3)),
    "ImageDifference" => Some((2, 2)),
    "ImageFilter" => Some((3, 3)),
    "ImageForwardTransformation" => Some((2, 3)),
    "ImageHistogram" => Some((1, 3)),
    "ImageLevels" => Some((1, 3)),
    "ImageLines" => Some((1, 3)),
    "ImageMeasurements" => Some((2, 3)),
    "ImageMultiply" => Some((1, usize::MAX)),
    "ImagePad" => Some((2, 3)),
    "ImageEffect" => Some((2, 2)),
    "ImagePeriodogram" => Some((1, 5)),
    "ImagePerspectiveTransformation" => Some((2, 3)),
    "ImageResize" => Some((2, 2)),
    "ImageSubtract" => Some((1, usize::MAX)),
    "ImageTransformation" => Some((2, 3)),
    "ImageTrim" => Some((2, 3)),
    "ImplicitRegion" => Some((2, 2)),
    "ImportString" => Some((1, 2)),
    "Inactivate" => Some((1, 2)),
    "IncidenceGraph" => Some((1, usize::MAX)),
    "Inpaint" => Some((2, 2)),
    "Integrate" => Some((2, usize::MAX)),
    "InverseCDF" => Some((1, 2)),
    "InverseContinuousWaveletTransform" => Some((1, 3)),
    "InverseFourierTransform" => Some((3, usize::MAX)),
    "InverseFunction" => Some((1, 3)),
    "InverseLaplaceTransform" => Some((3, usize::MAX)),
    "InverseSurvivalFunction" => Some((1, 2)),
    "InverseWaveletTransform" => Some((1, 3)),
    "InverseZTransform" => Some((3, usize::MAX)),
    "JuliaSetPlot" => Some((1, 2)),
    "KDistribution" => Some((2, 2)),
    "KendallTau" => Some((1, 3)),
    "KernelMixtureDistribution" => Some((1, 3)),
    "KirchhoffGraph" => Some((1, 2)),
    "KolmogorovSmirnovTest" => Some((1, 3)),
    "KuiperTest" => Some((1, 3)),
    "Label" => Some((1, 1)),
    "LaplaceTransform" => Some((3, usize::MAX)),
    "LexicographicOrder" => Some((1, 3)),
    "LiftingWaveletTransform" => Some((1, 3)),
    "Limit" => Some((2, 3)),
    "LineGraph" => Some((1, usize::MAX)),
    "LinearFractionalTransform" => Some((1, 1)),
    "LiouvilleLambda" => Some((1, 2)),
    "ListContourPlot" => Some((1, 1)),
    "ListContourPlot3D" => Some((1, 1)),
    // (The object itself holds more: `TemporalData[TimeSeries, …]`.)
    "TemporalData" => Some((1, usize::MAX)),
    "MessageList" => Some((0, 1)),
    "Cells" => Some((0, 1)),
    "MoleculeValue" => Some((1, usize::MAX)),
    "FileExistsQ" => Some((1, 1)),
    "Date" => Some((0, 1)),
    "ListConvolve" => Some((2, 7)),
    "ListCorrelate" => Some((2, 7)),
    "ListDensityPlot" => Some((1, 1)),
    "ListFitPlot" => Some((1, 1)),
    "ListLinePlot" => Some((1, 1)),
    "ListLogLinearPlot" => Some((1, 1)),
    "ListLogLogPlot" => Some((1, 1)),
    "ListLogPlot" => Some((1, 1)),
    "ListPlay" => Some((1, 1)),
    "ListPlot" => Some((1, 1)),
    "ListPolarPlot" => Some((1, 1)),
    "ListStepPlot" => Some((1, 2)),
    "LocationTest" => Some((1, 3)),
    "LogLikelihood" => Some((2, 2)),
    "LogitModelFit" => Some((1, 3)),
    "LongestOrderedSequence" => Some((1, 2)),
    "LowerTriangularMatrix" => Some((1, 1)),
    "MAProcess" => Some((1, 4)),
    "MakeBoxes" => Some((1, 2)),
    "MannWhitneyTest" => Some((1, 3)),
    "MathieuCharacteristicA" => Some((2, 3)),
    "MathieuCharacteristicB" => Some((2, 3)),
    "MathieuCharacteristicExponent" => Some((2, 3)),
    "Matrices" => Some((1, 3)),
    "MatrixMinimalPolynomial" => Some((1, 2)),
    "MaxDate" => Some((1, 2)),
    "MaxDetect" => Some((1, 2)),
    "MaxLimit" => Some((2, 3)),
    "MaxStableDistribution" => Some((2, 3)),
    "MeanNeighborDegree" => Some((1, 2)),
    "MeshCells" => Some((1, 2)),
    "MeshCoordinates" => Some((1, 1)),
    "MeshPrimitives" => Some((1, 2)),
    "Midpoint" => Some((1, 2)),
    "MinDate" => Some((1, 2)),
    "MinDetect" => Some((1, 2)),
    "MinLimit" => Some((2, 3)),
    "MinStableDistribution" => Some((2, 3)),
    "MinimalPolynomial" => Some((1, 3)),
    "MixedRadixQuantity" => Some((2, 2)),
    "MixtureDistribution" => Some((2, usize::MAX)),
    "Molecule" => Some((1, 2)),
    "MoleculePlot" => Some((1, 2)),
    "MomentEvaluate" => Some((2, 3)),
    "MomentOfInertia" => Some((1, 3)),
    "MorphologicalEulerNumber" => Some((1, 2)),
    "MorphologicalGraph" => Some((1, 1)),
    "MovingAverage" => Some((2, 2)),
    "MultinormalDistribution" => Some((2, 2)),
    "NArgMax" => Some((2, 3)),
    "NArgMin" => Some((2, 3)),
    "NDEigensystem" => Some((4, 7)),
    "NDEigenvalues" => Some((4, 7)),
    "NExpectation" => Some((2, usize::MAX)),
    "NMaxValue" => Some((2, 3)),
    "NMaximize" => Some((2, 3)),
    "NMinValue" => Some((2, 3)),
    "NMinimize" => Some((2, 3)),
    "NProbability" => Some((2, usize::MAX)),
    "NProduct" => Some((2, usize::MAX)),
    "NRoots" => Some((2, 3)),
    "NSolve" => Some((1, 5)),
    "NSolveValues" => Some((1, 5)),
    "NSum" => Some((2, usize::MAX)),
    "Nearest" => Some((1, 3)),
    "NeedlemanWunschSimilarity" => Some((2, 2)),
    "NestWhile" => Some((3, 6)),
    "NestWhileList" => Some((3, 6)),
    "NetGraph" => Some((1, 2)),
    "NevilleThetaC" => Some((2, 2)),
    "NevilleThetaD" => Some((2, 2)),
    "NevilleThetaN" => Some((2, 2)),
    "NevilleThetaS" => Some((2, 2)),
    "NextDate" => Some((1, 2)),
    "NicholsPlot" => Some((1, 2)),
    "NoncentralBetaDistribution" => Some((3, 3)),
    "NoncentralFRatioDistribution" => Some((3, 4)),
    "NonlinearModelFit" => Some((4, 4)),
    "Normal" => Some((1, 3)),
    "NumberFieldClassNumber" => Some((1, 1)),
    "NumberFieldDiscriminant" => Some((1, 3)),
    "NumberFieldFundamentalUnits" => Some((1, 3)),
    "NyquistPlot" => Some((1, 2)),
    "PeriodicTablePlot" => Some((0, 1)),
    "ObservabilityMatrix" => Some((1, 1)),
    "Opening" => Some((2, 2)),
    "OrthogonalMatrixQ" => Some((1, 1)),
    "Orthogonalize" => Some((1, 3)),
    "OutputResponse" => Some((2, 3)),
    "PadeApproximant" => Some((2, 2)),
    "PairedBarChart" => Some((1, 2)),
    "PairedHistogram" => Some((1, 4)),
    "PairedSmoothHistogram" => Some((2, 4)),
    "ParameterMixtureDistribution" => Some((2, 2)),
    "ParametricFunction" => Some((7, 7)),
    "ParametricRegion" => Some((2, 2)),
    "PartialCorrelationFunction" => Some((2, 2)),
    "PascalDistribution" => Some((2, 2)),
    "PathGraph" => Some((1, 2)),
    "PeanoCurve" => Some((1, 1)),
    "PearsonDistribution" => Some((5, 6)),
    "PerfectNumber" => Some((1, 2)),
    "PeriodogramArray" => Some((1, 5)),
    "PermutationCycles" => Some((1, 2)),
    "PermutationList" => Some((1, 2)),
    "PermutationReplace" => Some((2, 2)),
    "Permute" => Some((2, 2)),
    "PerpendicularBisector" => Some((1, 1)),
    "Pick" => Some((2, 3)),
    "PieChart" => Some((1, 1)),
    "PiecewiseExpand" => Some((1, 3)),
    "PixelValue" => Some((2, 3)),
    "PlotGrid" => Some((1, 2)),
    "PlotRange" => Some((1, 1)),
    "PolarCurve" => Some((2, 2)),
    "PolyaAeppliDistribution" => Some((2, 2)),
    "PolygonAngle" => Some((1, 3)),
    "PolynomialExtendedGCD" => Some((2, 3)),
    "PolynomialGCD" => Some((1, usize::MAX)),
    "PolynomialLCM" => Some((1, usize::MAX)),
    "PreviousDate" => Some((1, 2)),
    "PriceGraphDistribution" => Some((3, 3)),
    "PrimeNu" => Some((1, 2)),
    "PrimeOmega" => Some((1, 2)),
    "PrimePowerQ" => Some((1, 2)),
    "Probability" => Some((2, usize::MAX)),
    "ProbabilityDistribution" => Some((2, usize::MAX)),
    "ProbabilityPlot" => Some((1, 2)),
    "ProbabilityScalePlot" => Some((1, 2)),
    "ProbitModelFit" => Some((1, 3)),
    "Product" => Some((2, usize::MAX)),
    "PropertyList" => Some((1, 1)),
    "PropertyValue" => Some((2, 2)),
    "Pruning" => Some((1, 3)),
    "QuantilePlot" => Some((1, 2)),
    "QuantityDistribution" => Some((2, 2)),
    "QuantityQ" => Some((1, 2)),
    "RSolve" => Some((3, usize::MAX)),
    "RSolveValue" => Some((3, usize::MAX)),
    "RandomGraph" => Some((1, 2)),
    "ColorSeparate" => Some((1, 2)),
    "RandomPoint" => Some((1, 3)),
    "RandomPrime" => Some((1, 2)),
    "Rasterize" => Some((1, 2)),
    "RawArray" => Some((2, 2)),
    "ReImPlot" => Some((2, 2)),
    "RectangleChart" | "RectangleChart3D" | "BarChart3D" | "PieChart3D"
    | "SectorChart3D" | "BubbleChart3D" => Some((1, 1)),
    "RecurrenceFilter" => Some((2, 3)),
    "Reduce" => Some((1, 4)),
    "Refresh" => Some((1, 2)),
    "Region" => Some((1, 1)),
    "RegionConvert" => Some((2, 2)),
    "RegionDifference" => Some((2, 2)),
    "RegionMeasure" => Some((1, 4)),
    "RegionMoment" => Some((2, 2)),
    "RegularlySampledQ" => Some((1, 1)),
    "ReliabilityDistribution" => Some((2, 2)),
    "ReliefImage" => Some((1, 1)),
    "ReliefPlot" => Some((1, 1)),
    "RemoveAlphaChannel" => Some((1, 2)),
    "RescalingTransform" => Some((1, 2)),
    "Residue" => Some((2, usize::MAX)),
    "RootApproximant" => Some((1, 3)),
    "RootLocusPlot" => Some((2, 2)),
    "RootSum" => Some((2, 2)),
    "RootTree" => Some((1, 2)),
    "RuleDelayed" => Some((2, 2)),
    "SARIMAProcess" => Some((1, 7)),
    "SARMAProcess" => Some((1, 6)),
    "SampledSoundFunction" => Some((3, 3)),
    "SampledSoundList" => Some((2, 2)),
    "SatisfiabilityInstances" => Some((1, 3)),
    "SectorChart" => Some((1, 1)),
    "SequenceCount" => Some((2, 2)),
    "SeriesData" => Some((3, 6)),
    "SetAlphaChannel" => Some((1, 2)),
    "SetProperty" => Some((2, 2)),
    "ShiftRegisterSequence" => Some((1, 3)),
    "ShortTimeFourier" => Some((1, 5)),
    "Show" => Some((1, usize::MAX)),
    "SierpinskiCurve" => Some((1, 1)),
    "Signature" => Some((1, 2)),
    "SimpleGraph" => Some((1, usize::MAX)),
    "SkellamDistribution" => Some((2, 2)),
    "Skip" => Some((1, 3)),
    "SliceDistribution" => Some((2, usize::MAX)),
    "SmithWatermanSimilarity" => Some((2, 2)),
    "SmoothDensityHistogram" => Some((1, 3)),
    "SmoothHistogram" => Some((1, 3)),
    "SmoothHistogram3D" => Some((1, 3)),
    "SubsetPosition" => Some((1, 3)),
    "Optional" => Some((1, 2)),
    "SmoothKernelDistribution" => Some((1, 3)),
    "Snippet" => Some((1, 2)),
    "SolidAngle" => Some((1, 2)),
    "Solve" => Some((1, 4)),
    "SolveValues" => Some((1, 4)),
    "SpatialGraphDistribution" => Some((2, 3)),
    "SpearmanRho" => Some((1, 3)),
    "SquareFreeQ" => Some((1, 3)),
    "StackedDateListPlot" => Some((1, 2)),
    "StandbyDistribution" => Some((2, 3)),
    "StarGraph" => Some((1, 1)),
    "StationaryDistribution" => Some((1, usize::MAX)),
    "StationaryWaveletPacketTransform" => Some((1, 3)),
    "StationaryWaveletTransform" => Some((1, 3)),
    "StieltjesGamma" => Some((1, 2)),
    "StringCases" => Some((1, 3)),
    "StringCount" => Some((2, 3)),
    "StringDelete" => Some((1, 2)),
    "StringPosition" => Some((1, 3)),
    "StringSplit" => Some((1, 3)),
    "StringStartsQ" => Some((1, 2)),
    "Subgraph" => Some((2, usize::MAX)),
    "SubstitutionSystem" => Some((1, 3)),
    "Sum" => Some((2, usize::MAX)),
    "SumConvergence" => Some((2, usize::MAX)),
    "SurvivalFunction" => Some((1, 2)),
    "SymmetrizedArray" => Some((1, 3)),
    "SyntaxInformation" => Some((1, 1)),
    "SyntaxQ" => Some((1, 2)),
    "Tabular" => Some((1, 2)),
    "TakeList" => Some((1, usize::MAX)),
    "TensorDimensions" => Some((1, 1)),
    "TensorSymmetry" => Some((1, 2)),
    "TextRecognize" => Some((1, 3)),
    "TextString" => Some((1, 1)),
    "Thinning" => Some((1, 3)),
    "Threshold" => Some((1, 2)),
    "Thumbnail" => Some((1, 2)),
    "TimeSeries" => Some((1, 3)),
    "TimeSeriesInsert" => Some((2, 2)),
    "TimeSeriesMap" => Some((2, 2)),
    "TimeSeriesResample" => Some((1, 2)),
    "TimeSeriesRescale" => Some((2, 2)),
    "TimeSeriesShift" => Some((2, 2)),
    "TimeSeriesThread" => Some((2, 2)),
    "TimeSeriesWindow" => Some((2, 3)),
    "TimelinePlot" => Some((1, 1)),
    "Timing" => Some((1, 1)),
    "ToContinuousTimeModel" => Some((1, 2)),
    "ToDiscreteTimeModel" => Some((2, 3)),
    "ToTabular" => Some((1, 3)),
    "ToeplitzMatrix" => Some((1, 3)),
    "TransferFunctionPoles" => Some((1, 2)),
    "TransferFunctionZeros" => Some((1, 2)),
    "TransformedDistribution" => Some((2, 2)),
    "TransformedField" => Some((3, 3)),
    "TransformedRegion" => Some((2, 2)),
    "TransitiveReductionGraph" => Some((1, usize::MAX)),
    "Tree" => Some((1, 2)),
    "TreeCases" => Some((1, 4)),
    "TreeChildren" => Some((1, 1)),
    "TreeCount" => Some((1, 3)),
    "TreeData" => Some((1, 1)),
    "TreeDelete" => Some((1, 2)),
    "TreeDepth" => Some((1, 2)),
    "TreeExpression" => Some((1, 2)),
    "TreeExtract" => Some((1, 3)),
    "TreeFold" => Some((1, 3)),
    "TreeGraph" => Some((1, 2)),
    "TreeInsert" => Some((2, 3)),
    "TreeLeafCount" => Some((1, 1)),
    "TreeLeafQ" => Some((1, 1)),
    "TreeLeaves" => Some((1, 1)),
    "TreeLevel" => Some((1, 2)),
    "TreeMap" => Some((1, 3)),
    "TreePosition" => Some((1, 4)),
    "TreeQ" => Some((1, 1)),
    "TreeReplacePart" => Some((1, 2)),
    "TreeRules" => Some((1, 1)),
    "TreeScan" => Some((1, 3)),
    "TreeSelect" => Some((1, 4)),
    "TreeSize" => Some((1, 1)),
    "TriangulateMesh" => Some((1, 1)),
    "TrigExpand" => Some((1, 2)),
    "TruncatedDistribution" => Some((2, usize::MAX)),
    "TsallisQGaussianDistribution" => Some((3, 3)),
    "TukeyWindow" => Some((1, 2)),
    "UniformGraphDistribution" => Some((2, 2)),
    "UnitDimensions" => Some((1, 1)),
    "UpSet" => Some((1, usize::MAX)),
    "UpSetDelayed" => Some((1, usize::MAX)),
    "UpTo" => Some((1, 1)),
    "UpperTriangularMatrix" => Some((1, 1)),
    "VarianceEquivalenceTest" => Some((1, 2)),
    "VarianceGammaDistribution" => Some((4, 4)),
    "Vectors" => Some((1, 2)),
    "Verbatim" => Some((1, 1)),
    "VertexComponent" => Some((2, 3)),
    "VertexWeightedGraphQ" => Some((1, 1)),
    "VonMisesDistribution" => Some((2, 2)),
    "VoronoiMesh" => Some((1, 2)),
    "WakebyDistribution" => Some((5, 5)),
    "WarpingDistance" => Some((2, 3)),
    "WatsonUSquareTest" => Some((1, 3)),
    "WattsStrogatzGraphDistribution" => Some((2, 3)),
    "WaveletBestBasis" => Some((1, 2)),
    "WaveletFilterCoefficients" => Some((1, 2)),
    "WaveletImagePlot" => Some((1, 3)),
    "WaveletListPlot" => Some((1, 3)),
    "WaveletMapIndexed" => Some((2, 3)),
    "WaveletMatrixPlot" => Some((1, 3)),
    "WaveletPhi" => Some((1, 3)),
    "WaveletPsi" => Some((1, 3)),
    "WaveletScalogram" => Some((1, 3)),
    "WaveletThreshold" => Some((1, 3)),
    "WeierstrassSigma" => Some((2, 2)),
    "WeierstrassZeta" => Some((2, 2)),
    "WeightedAdjacencyGraph" => Some((1, 3)),
    "WheelGraph" => Some((1, 1)),
    "Wronskian" => Some((2, usize::MAX)),
    "ZTransform" => Some((3, usize::MAX)),
    "ZetaZero" => Some((1, 2)),
    // Checked except without arguments (see ZERO_ARGS_UNCHECKED).
    "AASTriangle" => Some((3, 3)),
    "ASATriangle" => Some((3, 3)),
    "BitClear" => Some((2, 2)),
    "BitFlip" => Some((2, 2)),
    "BitGet" => Some((2, 2)),
    "BitSet" => Some((2, 2)),
    "CForm" => Some((1, 1)),
    "CoplanarPoints" => Some((1, 2)),
    "DateSelect" => Some((1, 3)),
    "DrazinInverse" => Some((1, 1)),
    "EffectiveInterest" => Some((1, 2)),
    "ExpandNumerator" => Some((1, 2)),
    "ExtendedGCD" => Some((1, usize::MAX)),
    "FinancialDerivative" => Some((3, 4)),
    "FortranForm" => Some((1, 1)),
    "FromContinuedFraction" => Some((1, 1)),
    "FromLetterNumber" => Some((1, 2)),
    "GeometricTest" => Some((2, usize::MAX)),
    "HalfLine" => Some((1, 2)),
    "InsertLinebreaks" => Some((1, 2)),
    "NCache" => Some((2, 2)),
    "Once" => Some((1, 2)),
    "ParallelDo" => Some((1, usize::MAX)),
    "PatternTest" => Some((2, 2)),
    "PermutationGroup" => Some((1, 1)),
    "Precedence" => Some((1, 1)),
    "Projection" => Some((2, 3)),
    "Query" => Some((1, 16)),
    "RankDecomposition" => Some((1, 1)),
    "RegularExpression" => Some((1, 1)),
    "SASTriangle" => Some((3, 3)),
    "TemplateApply" => Some((1, 2)),
    "TensorExpand" => Some((1, 1)),
    "TimeValue" => Some((2, 3)),
    "URLBuild" => Some((1, 2)),
    _ => None,
  }
}

/// Checks if the argument count is valid for a known built-in function.
/// If invalid, emits the appropriate Wolfram-style error message and returns
/// the unevaluated expression. If valid or unknown, returns None.
/// System symbols whose `Options` are non-empty (generated from
/// wolframscript with
/// `Select[Names["System`*"], Options[Symbol[#]] =!= {} &]`).
static FUNCTIONS_WITH_OPTIONS: std::sync::LazyLock<
  std::collections::HashSet<&'static str>,
> = std::sync::LazyLock::new(|| {
  include_str!("functions_with_options.txt")
    .lines()
    .map(str::trim)
    .filter(|l| !l.is_empty())
    .collect()
});

/// Functions without options that still read a surplus argument as a
/// malformed option (`nonopt`), as wolframscript does.
const NONOPT_WITHOUT_OPTIONS: &[&str] = &[
  "FindClique",
  "MovingMap",
  "SmoothHistogram3D",
  "SubsetPosition",
  "UnixTime",
  "Alphabet",
  "ConnectedComponents",
  "GlobalClusteringCoefficient",
  "LocalClusteringCoefficient",
  "WeaklyConnectedComponents",
  "PossibleZeroQ",
  "BarabasiAlbertGraphDistribution",
  "BetweennessCentrality",
  "ClosenessCentrality",
  "RadialityCentrality",
  "ColorReplace",
  "EccentricityCentrality",
  "EdgeBetweennessCentrality",
  "EntityProperties",
  "ExportString",
  "HistogramTransform",
  "ImagePad",
  "ImportString",
  "ListConvolve",
  "ListCorrelate",
  "MeshCells",
  "MeshPrimitives",
  "TopologicalSort",
  "WattsStrogatzGraphDistribution",
];

/// Functions whose call without arguments is not checked: wolframscript
/// answers `f[]` without a message (an unevaluated call, a default, a list
/// of what is known), yet names a count for any other wrong one
/// (`AASTriangle[1, 2]` is `argrx`, `DaubechiesWavelet[]` is
/// `DaubechiesWavelet[2]`).
const ZERO_ARGS_UNCHECKED: &[&str] = &[
  "AASTriangle",
  "ASATriangle",
  "AngularGauge",
  "BitClear",
  "BitFlip",
  "BitGet",
  "BitSet",
  "CForm",
  "ConstantImage",
  "CoplanarPoints",
  "Cross",
  "DateSelect",
  "DaubechiesWavelet",
  "Denominator",
  "Derivative",
  "DirichletConvolve",
  "DrazinInverse",
  "EffectiveInterest",
  "ExpandNumerator",
  "ExtendedGCD",
  "FinancialDerivative",
  "FormulaLookup",
  "FortranForm",
  "FromContinuedFraction",
  "FromLetterNumber",
  "GeometricScene",
  "GeometricTest",
  "HalfLine",
  "HorizontalGauge",
  "InsertLinebreaks",
  "NCache",
  "Numerator",
  "NumeratorDenominator",
  "Once",
  "ParallelArray",
  "ParallelDo",
  "PatternTest",
  "PermutationGroup",
  "Precedence",
  "Projection",
  "Query",
  "RankDecomposition",
  "RegularExpression",
  "RulePlot",
  "SASTriangle",
  "TemplateApply",
  "TensorExpand",
  "TensorProduct",
  "TextCases",
  "ThermometerGauge",
  "TimeValue",
  "Transliterate",
  "URLBuild",
  "UniformDistribution",
  "URLParse",
  "UnitStep",
  "UpValues",
  "VerticalGauge",
];

/// Whether trailing rules of a call to `name` are read as options.
fn reads_options(name: &str) -> bool {
  FUNCTIONS_WITH_OPTIONS.contains(name)
    || NONOPT_WITHOUT_OPTIONS.contains(&name)
}

/// Functions that take options yet answer a surplus argument with their
/// argument-count message (`argt`, `argx`, …) rather than `nonopt`
/// (found by calling every option-taking function in the table above with
/// one argument too many in wolframscript).
const COUNT_BEFORE_OPTIONS: &[&str] = &[
  "EdgeContract",
  "MeanGraphDistance",
  "TransitiveClosureGraph",
  "GraphPower",
  "VertexContract",
  "ReverseGraph",
  "Cells",
  "DelaunayMesh",
  "SunPosition",
  "NotebookClose",
  "PlanarGraph",
  "NotebookGet",
  "ArrayPlot",
  "AdjacencyGraph",
  "RegionBounds",
  "TorusGraph",
  "ArcLength",
  "Area",
  "ArrayMesh",
  "BodePlot",
  "CanonicalGraph",
  "ComplexExpand",
  "Dataset",
  "DayMatchQ",
  "DayRange",
  "DiscretizeRegion",
  "DiskMatrix",
  "EdgeTaggedGraph",
  "Eliminate",
  "ExpandAll",
  "ExpandDenominator",
  "ExpandNumerator",
  "ExportString",
  "FindDivisions",
  "FindShortestCurve",
  "FormulaLookup",
  "GraphComplement",
  "GroebnerBasis",
  "ImportString",
  "KirchhoffGraph",
  "KochCurve",
  "LeapYearQ",
  "MomentOfInertia",
  "NDEigensystem",
  "NDEigenvalues",
  "NearestTo",
  "NetGraph",
  "NicholsPlot",
  "NyquistPlot",
  "PercentForm",
  "Perimeter",
  "PrimeNu",
  "PrimeOmega",
  "ReadLine",
  "RegionCentroid",
  "RegionDifference",
  "RegionDimension",
  "RegionDistance",
  "RegionMeasure",
  "RegionMoment",
  "RegionWithin",
  "Replace",
  "RootLocusPlot",
  "ShiftRegisterSequence",
  "ShortestCurveDistance",
  "Snippet",
  "SolveAlways",
  "TextString",
  "ToContinuousTimeModel",
  "ToDiscreteTimeModel",
  "TransformedRegion",
  "TriangulateMesh",
  "Volume",
  "WaveletBestBasis",
  "WaveletImagePlot",
  "WaveletListPlot",
  "WaveletMatrixPlot",
  "WaveletScalogram",
  "WeightedAdjacencyGraph",
];

/// Plots of functions over iterators, which take exactly their iterators
/// (the counts in the table above) or a `vars ∈ region` pair.
const FUNCTION_PLOTS: &[&str] = &[
  "Plot",
  "LogPlot",
  "LogLinearPlot",
  "LogLogPlot",
  "PolarPlot",
  "ParametricPlot",
  "ParametricPlot3D",
  "RevolutionPlot3D",
  "DiscretePlot3D",
  "ComplexPlot",
  "DiscretePlot",
  "VectorPlot",
  "StreamPlot",
  "VectorDensityPlot",
  "StreamDensityPlot",
  "VectorPlot3D",
  "StreamPlot3D",
  "RegionPlot3D",
  "RegionPlot",
  "Plot3D",
  "ContourPlot",
  "DensityPlot",
  "ContourPlot3D",
  "SphericalPlot3D",
  "ComplexPlot3D",
  "LineIntegralConvolutionPlot",
];

/// Data plots that, like the function plots, take no bare rule as an
/// argument: `SmoothHistogram[x -> 1]` is called with no arguments.
const RULES_ARE_OPTIONS: &[&str] = &[
  "GeoHistogram",
  "GeoRegionValuePlot",
  "HistogramList",
  "JuliaSetPlot",
  "ProbabilityPlot",
  "ProbabilityScalePlot",
  "QuantilePlot",
  "ReliefPlot",
  "SmoothHistogram",
];

/// Whether the built-in `name` takes options at all.
pub fn takes_options(name: &str) -> bool {
  FUNCTIONS_WITH_OPTIONS.contains(name)
}

/// Whether `e` can be an option argument: a rule, or a list of them (`{}`
/// among them, as `MatchQ[{}, OptionsPattern[]]` is True).
pub fn is_option_arg(e: &Expr) -> bool {
  match e {
    Expr::Rule { .. } | Expr::RuleDelayed { .. } => true,
    Expr::List(items) => items.iter().all(is_option_arg),
    _ => false,
  }
}

/// Functions whose valid argument counts are not one range: a region's
/// measure takes the region alone, or a parametrization and its iterators.
pub fn takes_arg_count(name: &str, count: usize) -> bool {
  if let Some(counts) = discrete_arg_counts(name) {
    return counts.contains(&count);
  }
  if ZERO_OR_TWO_PARAMETERS.contains(&name) {
    return matches!(count, 0 | 2);
  }
  get_arg_count_range(name)
    .is_none_or(|(min, max)| (min..=max).contains(&count))
}

fn discrete_arg_counts(name: &str) -> Option<&'static [usize]> {
  match name {
    "Area" => Some(&[1, 3, 4]),
    "EdgeConnectivity" | "VertexConnectivity" | "FindHamiltonianPath" => {
      Some(&[1, 3])
    }
    "Volume" => Some(&[1, 4, 5]),
    "BellY" | "TukeyLambdaDistribution" => Some(&[1, 3]),
    "JohnsonDistribution" => Some(&[3, 5]),
    // (Its form without arguments has been filled in by now.)
    "TriangularDistribution" => Some(&[1, 2]),
    "InverseGammaDistribution" | "GompertzMakehamDistribution" => Some(&[2, 4]),
    _ => None,
  }
}

/// Transforms that map over a list first argument before checking their
/// argument count.
const KIND_BEFORE_COUNT: &[&str] = &[
  "ConvexHullMesh",
  "DelaunayMesh",
  "GeoRegionValuePlot",
  "GraphPlot",
  "RankDecomposition",
];

const MAP_FIRST_LIST_BEFORE_COUNT: &[&str] = &[
  "PolynomialMod",
  "ExponentialGeneratingFunction",
  "FourierTransform",
  "GeneratingFunction",
  "InverseZTransform",
  "ZTransform",
];

/// Functions whose wrong count is an `argb` quoting the whole call.
const QUANTILE_FAMILY: &[&str] = &[
  "InterquartileRange",
  "Quantile",
  "QuartileDeviation",
  "QuartileSkewness",
  "Quartiles",
];

/// Distributions given by both of their two parameters or by none.
const ZERO_OR_TWO_PARAMETERS: &[&str] = &[
  "CauchyDistribution",
  "ExtremeValueDistribution",
  "GumbelDistribution",
  "LaplaceDistribution",
  "LogisticDistribution",
  "MoyalDistribution",
  "NormalDistribution",
  "SechDistribution",
];

/// Functions that report one argument with the plain tag, in the plural
/// (`ShearingTransform[x]` is called with "1 arguments").
const PLURAL_ONE: &[&str] =
  &["NDEigensystem", "NDEigenvalues", "ShearingTransform"];

/// Functions whose wrong count is always `argrx`, in the plural
/// (`NotElement[1]` is called with "1 arguments").
const ARGRX_ALWAYS: &[&str] = &[
  "WienerProcess",
  "AlgebraicNumber",
  "DifferenceRoot",
  "Element",
  "MixedRadixQuantity",
  "NotElement",
  "PowerModList",
  "PrimitivePolynomialQ",
  "RootSum",
  "WriteLine",
];

/// Functions wolframscript leaves unevaluated without a message when the
/// argument count is wrong (`HalfLine[1, 2, 3]`, `BitGet[x]`).
/// The argument counts a function takes when they are no range.
fn allowed_arg_counts(name: &str) -> Option<&'static [usize]> {
  match name {
    "SurfaceArea" => Some(&[1, 4, 5]),
    "Perimeter" => Some(&[1, 3, 4]),
    "ArcLength" => Some(&[1, 2, 3]),
    _ => None,
  }
}

const SILENT_ARG_COUNT: &[&str] = &[
  "AASTriangle",
  "SocketWaitAll",
  "SocketReadyQ",
  "NeighborhoodGraph",
  "Convergents",
  "SocketListener",
  "SocketConnect",
  "Triangle",
  "MathieuGroupM11",
  "MathieuGroupM12",
  "MathieuGroupM22",
  "MathieuGroupM23",
  "MathieuGroupM24",
  "ASATriangle",
  "BitClear",
  "BitFlip",
  "BitGet",
  "BitSet",
  "CForm",
  "DrazinInverse",
  "EffectiveInterest",
  "ExtendedGCD",
  "FortranForm",
  "FromContinuedFraction",
  "FromLetterNumber",
  "GeometricTest",
  "HalfLine",
  "InsertLinebreaks",
  "JoinAcross",
  "NCache",
  "Once",
  "ParallelDo",
  "PatternTest",
  "PermutationGroup",
  "Precedence",
  "Projection",
  "RegularExpression",
  "SASTriangle",
  "TemplateApply",
  "TensorExpand",
  "TimeValue",
  "URLBuild",
];

pub fn check_arg_count(
  name: &str,
  args: &[Expr],
) -> Option<Result<Expr, InterpreterError>> {
  if args.is_empty() && ZERO_ARGS_UNCHECKED.contains(&name) {
    return None;
  }
  // The standard form of a location-scale distribution names only its shape
  // (`ExponentialPowerDistribution[k]` is `ExponentialPowerDistribution[k,
  // 0, 1]`).
  if args.len() == 1 && name == "ExponentialPowerDistribution" {
    return None;
  }
  // Woxi's own `Compile` result (`CompiledFunction[specs, body]`, plus a
  // trailing `Listable` flag) and a dump restored from a notebook (which
  // embeds the uncompiled `Function[…]`) are compiled functions, not
  // malformed calls, so evaluating one again must stay silent.
  if name == "CompiledFunction" && is_compiled_function_value(args) {
    return None;
  }
  // `DSolve[eqns]` reads its unknowns from the equations, yet two
  // arguments are one too few for the `DSolve[eqns, u, x]` form.
  if name == "DSolve" && matches!(args.len(), 0 | 2) {
    crate::emit_message(&format!(
      "DSolve::argm: DSolve called with {} arguments; 3 or more arguments are expected.",
      args.len()
    ));
    return Some(Ok(unevaluated(name, args)));
  }
  // A few functions take only some counts within their range.
  // (Trailing options are not counted.)
  let positional =
    args.len() - args.iter().rev().take_while(|a| is_option_arg(a)).count();
  if let Some(counts) = allowed_arg_counts(name)
    && !counts.contains(&positional)
  {
    let n = args.len();
    let listed: Vec<String> = counts
      .iter()
      .map(std::string::ToString::to_string)
      .collect();
    let (init, last) = listed.split_at(listed.len() - 1);
    crate::emit_message(&format!(
      "{name}::argt: {name} called with {n} argument{}; {} or {} arguments \
       are expected.",
      if n == 1 { "" } else { "s" },
      init.join(", "),
      last[0],
    ));
    return Some(Ok(unevaluated(name, args)));
  }
  // ReadString counts its positionals itself (options may follow them),
  // and without any it names the same 1 or 2 arguments.
  if name == "ReadString" && args.is_empty() {
    crate::emit_message(
      "ReadString::argt: ReadString called with 0 arguments; 1 or 2 arguments are expected.",
    );
    return Some(Ok(unevaluated(name, args)));
  }
  // DateValue reads its date before counting.
  if name == "DateValue"
    && args.len() > 3
    && crate::functions::datetime_ast::resolve_date_to_list(&args[0]).is_none()
  {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      "DateValue::arg: Argument ",
      &args[0],
      " cannot be interpreted as a date or time input",
    ));
    return Some(Ok(unevaluated(name, args)));
  }
  // SignedRegionDistance, RegionConvert, RegionCentroid and
  // PolygonCoordinates look at their region before counting.
  if (matches!(name, "SignedRegionDistance" | "RegionConvert")
    && args.len() > 2
    || matches!(name, "RegionCentroid" | "PolygonCoordinates")
      && args.len() > 1)
    && let Some(region) =
      crate::evaluator::dispatch::evaluate_functions::non_region_argument(
        name,
        &args[..1],
      )
  {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      &format!("{name}::reg: "),
      region,
      " is not a correctly specified region.",
    ));
    return Some(Ok(unevaluated(name, args)));
  }
  // A few functions check the kind of their first argument before
  // counting their arguments.
  if KIND_BEFORE_COUNT.contains(&name)
    && let Some(result) = check_argument_kind(name, args)
  {
    return Some(result);
  }
  // A few transforms map over a list of expressions before counting their
  // arguments, so each element is reported (FourierTransform first reports
  // the whole call too).
  if MAP_FIRST_LIST_BEFORE_COUNT.contains(&name)
    && let Some(Expr::List(items)) = args.first()
    && let Some((min, max)) = get_arg_count_range(name)
    && (args.len() < min || args.len() > max)
    && (args.len() > 1 || matches!(name, "FourierTransform" | "PolynomialMod"))
  {
    if name == "FourierTransform" {
      check_arg_count_with_message(name, args);
    }
    let mapped: Result<Vec<Expr>, InterpreterError> = items
      .iter()
      .map(|item| {
        let mut call_args = args.to_vec();
        call_args[0] = item.clone();
        crate::evaluator::evaluate_function_call_ast(name, &call_args)
      })
      .collect();
    return Some(mapped.map(|v| Expr::List(v.into())));
  }
  // LinearRecurrence checks its arrays before its count.
  if name == "LinearRecurrence"
    && (args.len() >= 2
      || matches!(args, [kernel] if !matches!(kernel, Expr::List(_))))
    && args.len() != 3
    && let Some(message) =
      crate::functions::math_ast::linear_recurrence_shape_message(args)
  {
    crate::emit_message(&message);
    return Some(Ok(unevaluated(name, args)));
  }
  // JoinAcross waits silently with two arguments only.
  if SILENT_ARG_COUNT.contains(&name)
    && !(name == "JoinAcross" && args.len() != 2)
  {
    crate::push_quiet();
    let result = check_arg_count_with_message(name, args);
    crate::pop_quiet();
    return result;
  }
  check_arg_count_with_message(name, args)
}

pub(crate) fn check_arg_count_with_message(
  name: &str,
  args: &[Expr],
) -> Option<Result<Expr, InterpreterError>> {
  // GeometricBrownianMotionProcess takes its three parameters or none.
  if name == "GeometricBrownianMotionProcess" {
    let n = args.len();
    if n == 0 || n == 3 {
      return None;
    }
    let (tag, word) = if n == 1 {
      ("argr", "argument")
    } else {
      ("argrx", "arguments")
    };
    crate::emit_message(&format!(
      "{name}::{tag}: {name} called with {n} {word}; 3 arguments are expected."
    ));
    return Some(Ok(unevaluated(name, args)));
  }
  // Location-scale distributions take both parameters or neither (the
  // standard form); any other count is held against the two.
  if ZERO_OR_TWO_PARAMETERS.contains(&name) {
    let n = args.len();
    if n == 0 || n == 2 {
      return None;
    }
    let (tag, word) = if n == 1 {
      ("argr", "argument")
    } else {
      ("argrx", "arguments")
    };
    crate::emit_message(&format!(
      "{name}::{tag}: {name} called with {n} {word}; 2 arguments are expected."
    ));
    return Some(Ok(unevaluated(name, args)));
  }
  // FindHamiltonianPath names its forms only for two arguments: none is
  // `argb` and a fourth a malformed option.
  if let Some(counts) = discrete_arg_counts(name)
    .filter(|_| name != "FindHamiltonianPath" || args.len() == 2)
  {
    // Trailing options (`AccuracyGoal -> 8`, …) are not arguments; an
    // empty list is (`BellY[0, 0, {}]`).
    let n = args.len()
      - args[1.min(args.len())..]
        .iter()
        .rev()
        .take_while(|a| {
          is_option_arg(a) && !matches!(a, Expr::List(l) if l.is_empty())
        })
        .count();
    if counts.contains(&n) {
      return None;
    }
    // The connectivities name their forms only when called with nothing:
    // other counts go on to the graph and vertex checks
    // (`EdgeConnectivity[g, {1}]` is `inv`, `EdgeConnectivity[a, b, c, d]`
    // stays silently).
    if matches!(name, "EdgeConnectivity" | "VertexConnectivity") && n != 0 {
      return None;
    }
    let (last, rest) = counts.split_last()?;
    let rest: Vec<String> = rest.iter().map(usize::to_string).collect();
    let arg_word = if n == 1 { "argument" } else { "arguments" };
    // (Called with one argument, the tag is argtu.)
    let tag = if n == 1 { "argtu" } else { "argt" };
    crate::emit_message(&format!(
      "{name}::{tag}: {name} called with {n} {arg_word}; {} or {last} arguments are expected.",
      rest.join(", ")
    ));
    return Some(Ok(unevaluated(name, args)));
  }
  let (min, max) = get_arg_count_range(name)?;
  // A function plot takes no rule as an argument: all its trailing rules
  // are options, and `f, vars ∈ region` stands for the iterators.
  // (A lone rule is an option too: `Plot[x -> 1]` has no arguments.)
  if FUNCTION_PLOTS.contains(&name) {
    let n =
      args.len() - args.iter().rev().take_while(|a| is_option_arg(a)).count();
    let region_form = n == 2
      && matches!(&args[1], Expr::FunctionCall { name, .. } if name == "Element");
    if n == min || region_form {
      return None;
    }
  }
  // A function that takes options counts only the arguments before its
  // trailing options, as wolframscript does: `Fit[data, f, x,
  // WorkingPrecision -> 20]` has three arguments.
  let n = if reads_options(name) && FUNCTION_PLOTS.contains(&name) {
    args.len() - args.iter().rev().take_while(|a| is_option_arg(a)).count()
  } else if RULES_ARE_OPTIONS.contains(&name) {
    // Only a bare rule: a list of rules is data (`GeoRegionValuePlot[{e ->
    // 10}]`), as is `{}`.
    args.len()
      - args
        .iter()
        .rev()
        .take_while(|a| {
          matches!(a, Expr::Rule { .. } | Expr::RuleDelayed { .. })
        })
        .count()
  } else if reads_options(name) {
    let trailing = args.iter().rev().take_while(|a| is_option_arg(a)).count();
    // A rule may also be a positional argument (`ReplaceAll`-style or a
    // data rule), so only discount options beyond what the minimum needs.
    args.len() - trailing.min(args.len().saturating_sub(min))
  } else {
    args.len()
  };

  // A rule past the last argument the function takes is an option; one for
  // something other than a symbol or a string is malformed, and reported
  // as such (by a function that evaluates its arguments).
  if max != usize::MAX
    && args.len() > max
    && reads_options(name)
    && let Some(bad_rule) = args[max..]
      .iter()
      .flat_map(|a| match a {
        Expr::List(rules) if rules.iter().all(crate::syntax::is_rule_expr) => {
          rules.to_vec()
        }
        _ => vec![a.clone()],
      })
      .find(|a| {
        matches!(a, Expr::Rule { pattern, .. } | Expr::RuleDelayed { pattern, .. }
          if !matches!(pattern.as_ref(), Expr::Identifier(_) | Expr::String(_)))
      })
    && !crate::evaluator::attributes::get_builtin_attributes(name)
      .contains(crate::evaluator::attributes::Attributes::HoldAll)
  {
    use crate::syntax::MessagePiece;
    crate::emit_message(&crate::syntax::format_message_pieces(&[
      MessagePiece::Text(format!("{name}::optrs: Option specification ")),
      MessagePiece::Expr(&bad_rule),
      MessagePiece::Text(" in ".to_string()),
      MessagePiece::Expr(&unevaluated(name, args)),
      MessagePiece::Text(" is not a rule for a symbol or string.".to_string()),
    ]));
    return Some(Ok(unevaluated(name, args)));
  }
  // Replace counts up to four arguments, yet reads its fourth as a
  // malformed option: `Replace[a, b, c, d]` is Replace::nonopt, a fifth
  // argument Replace::argb.
  let max = if name == "Replace" && n == max && !is_option_arg(&args[n - 1]) {
    max - 1
  } else {
    if n >= min && (max == usize::MAX || n <= max) {
      return None; // arg count is valid
    }
    // The forms these evaluate to, looked at again.
    if name == "MultinormalDistribution"
      && matches!(args, [covariance]
        if crate::functions::linear_algebra_ast::expr_to_matrix(covariance)
          .is_some())
    {
      return None;
    }
    if name == "BezierFunction" && n == 7 || name == "BSplineFunction" && n == 9
    {
      return None;
    }
    max
  };

  // ReplacePart's operator form takes one argument, yet the message counts
  // from two.
  let (min, max) = match name {
    "ReplacePart" => (2, max),
    "Lookup" => (2, max),
    "MapThread" => (2, max),
    "KeyMemberQ" | "KeyFreeQ" => (2, max),
    // MapAt[f, pos] is the operator form; the message counts three.
    "MapAt" => (3, 3),
    // DirectedGraph takes any number of arguments, yet names two.
    "DirectedGraph" => (1, 2),
    // Set[] names the one-argument form too.
    "Set" if n == 0 => (1, usize::MAX),
    // StableDistribution names only its five-parameter form.
    "StableDistribution" => (5, 5),
    "ReplaceRepeated" => (2, 2),
    // CellularAutomaton names its three-argument form.
    "CellularAutomaton" => (1, 3),
    // TemporalData names its one- and two-argument forms.
    "TemporalData" => (1, 2),
    "MoleculeValue" => (2, 3),
    // ArcSinDistribution names only its one-argument form.
    "ArcSinDistribution" => (1, 1),
    // GatherBy names only its two-argument form.
    "GatherBy" => (2, 2),
    // ParallelCases hands any other count to Cases.
    "ParallelCases" => (2, 3),
    // MeshRegion names its two-argument form when given none.
    "MeshRegion" if n == 0 => (2, 2),
    // These name an open-ended count when given too few.
    "ListPlay" if n < 1 => (1, usize::MAX),
    "SolveAlways" if n < 2 => (2, usize::MAX),
    _ => (min, max),
  };

  // Too many arguments to a function that takes options: wolframscript
  // reads the surplus as a malformed option and names the last argument
  // that is not one — `Total[{1}, 1, 2]` is `Total::nonopt`, not
  // `Total::argt`. A few functions check their count first instead, and
  // `InputForm` and `FullForm` say nothing.
  if matches!(name, "InputForm" | "FullForm") && n > max {
    return Some(Ok(unevaluated(name, args)));
  }
  if n > max
    && reads_options(name)
    && name != "PrimePowerQ"
    && (!COUNT_BEFORE_OPTIONS.contains(&name) || (name == "Replace" && n == 4))
    && let Some(culprit) = args.iter().rev().find(|a| !is_option_arg(a))
  {
    use crate::syntax::MessagePiece;
    // The date plots name only themselves, not the whole call.
    let held = if matches!(name, "DateListPlot" | "DateListLogPlot") {
      Expr::Identifier(name.to_string())
    } else {
      unevaluated(name, args)
    };
    // The matrix functions report a non-square matrix first.
    if matches!(name, "FrobeniusReduce" | "MatrixMinimalPolynomial")
      && !matches!(&args[0], Expr::List(rows) if !rows.is_empty()
        && rows.iter().all(|r| matches!(r, Expr::List(c) if c.len() == rows.len())))
    {
      crate::emit_message(&crate::syntax::format_message_pieces(&[
        MessagePiece::Text(format!("{name}::matsq: Argument ")),
        MessagePiece::Expr(&args[0]),
        MessagePiece::Text(
          " at position 1 is not a nonempty square matrix.".to_string(),
        ),
      ]));
    }
    // Cancel goes to the terms and the bases before it looks at options.
    if name == "Cancel" {
      let with = |e: Expr| {
        let mut inner = args.to_vec();
        inner[0] = e;
        call(name, inner)
      };
      if let Some((base, exponent)) =
        crate::functions::symbolic_sums::as_power(&args[0])
        && !crate::functions::predicate_ast::is_numeric_q(&args[0])
      {
        return Some(crate::evaluator::evaluate_expr_to_expr(&call(
          "Power",
          vec![with(base), exponent],
        )));
      }
      let terms =
        crate::functions::polynomial_ast::collect_additive_terms(&args[0]);
      if terms.len() > 1 {
        return Some(crate::evaluator::evaluate_expr_to_expr(&call(
          "Plus",
          terms.into_iter().map(with).collect(),
        )));
      }
    }
    let threaded = call_on_first_side(name, args);
    crate::emit_message(&crate::syntax::format_message_pieces(&[
      MessagePiece::Text(format!(
        "{name}::nonopt: Options expected (instead of "
      )),
      MessagePiece::Expr(culprit),
      MessagePiece::Text(format!(") beyond position {max} in ")),
      // (A tree would show as its drawing.)
      if name == "Tree" {
        let shown: Vec<String> =
          args.iter().map(crate::syntax::expr_to_output).collect();
        MessagePiece::Text(format!("Tree[{}]", shown.join(", ")))
      } else {
        MessagePiece::Expr(threaded.as_ref().unwrap_or(&held))
      },
      MessagePiece::Text(
        ". An option must be a rule or a list of rules.".to_string(),
      ),
    ]));
    // Roots goes on without what it has complained about.
    if name == "Roots" {
      return Some(crate::evaluator::evaluate_function_call_ast(
        name,
        &args[..max],
      ));
    }
    return Some(Ok(unevaluated(name, args)));
  }

  // A few functions answer any wrong count with the short `argct` form,
  // under their own name or `General`.
  let argct_tag = match name {
    "CharacterRange" => Some("General"),
    "Streams" => Some("Streams"),
    "ComplexExpand" => Some("ComplexExpand"),
    "PercentForm" if n > 0 => Some("PercentForm"),
    _ => None,
  };
  if let Some(tag) = argct_tag {
    crate::emit_message(&format!(
      "{tag}::argct: {name} called with {n} arguments."
    ));
    return Some(Ok(unevaluated(name, args)));
  }

  // Format the error message following Wolfram Language conventions:
  // - argx: exactly 1 argument expected
  // - argr: exactly N (>1) arguments expected, but called with 1 argument
  // - argrx: exactly N (>1) arguments expected, called with any other count
  // - argt: min or max arguments expected (max - min == 1)
  // - argb: between min and max arguments are expected (max - min > 1)
  let arg_word = if n == 1 { "argument" } else { "arguments" };

  // `DirectedInfinity[]` is ComplexInfinity, but the message names only
  // the one-argument form.
  let (min, max) = if name == "DirectedInfinity" {
    (1, 1)
  } else if name == "PercentForm" {
    // With nothing to format, only the lower bound is named.
    (1, usize::MAX)
  } else if name == "Extract" && n == 0 {
    // The operator form `Extract[pos]` goes unnamed.
    (2, 3)
  } else if name == "Eliminate" && n < min {
    // Too few arguments name only the lower bound.
    (min, usize::MAX)
  } else if name == "WienerProcess" {
    // Too many arguments name only the upper bound.
    (max, max)
  } else {
    (min, max)
  };
  // The quantile family quotes the whole call in `argb`, whatever the
  // range and count: `Quartiles[] called with 0 arguments; between 1 and
  // 2 arguments are expected.`
  if QUANTILE_FAMILY.contains(&name) {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      &format!("{name}::argb: "),
      &unevaluated(name, args),
      &format!(
        " called with {n} arguments; between {min} and {max} arguments \
         are expected."
      ),
    ));
    return Some(Ok(unevaluated(name, args)));
  }
  // KroneckerSymbol hands its count to JacobiSymbol.
  let called = name;
  let name = if name == "KroneckerSymbol" {
    "JacobiSymbol"
  } else {
    name
  };
  let msg = if name == "Gamma" {
    // Gamma names only its complete and generalized forms, not Gamma[a, z].
    format!(
      "Gamma::argt: Gamma called with {n} {arg_word}; 1 or 3 arguments are expected."
    )
  } else if min == max && ARGRX_ALWAYS.contains(&name) {
    // A few functions always name the count `argrx`, in the plural.
    format!(
      "{name}::argrx: {name} called with {n} arguments; {min} arguments are expected."
    )
  } else if min == max {
    if min == 1 {
      // DeleteStopwords hands its count to an internal function.
      let shown = if name == "DeleteStopwords" {
        "TextProcessing`TextModificationDump`DeleteStopWords"
      } else {
        name
      };
      format!(
        "{shown}::argx: {shown} called with {n} {arg_word}; 1 argument is expected."
      )
    } else {
      // wolframscript uses the `argr` tag when called with exactly one
      // argument, and `argrx` for any other (0, 2, 3, ...) count.
      let tag = if n == 1 { "argr" } else { "argrx" };
      format!(
        "{name}::{tag}: {name} called with {n} {arg_word}; {min} arguments are expected."
      )
    }
  } else if max == usize::MAX {
    // Variadic with minimum — shouldn't normally reach here since we only
    // check when n < min (max is unlimited)
    // wolframscript uses the `argmu` tag when called with one argument.
    // FunctionInterpolation names one argument in the plural, `argm`.
    let (tag, arg_word) = if name == "FunctionInterpolation" {
      ("argm", "arguments")
    } else if n == 1 {
      ("argmu", arg_word)
    } else {
      ("argm", arg_word)
    };
    format!(
      "{name}::{tag}: {name} called with {n} {arg_word}; {min} or more arguments are expected."
    )
  } else if max - min == 1 && !matches!(name, "GeoNearest" | "ParallelCases") {
    // wolframscript uses the *u tag variants when called with one argument
    // (ShearingTransform keeps argt, in the plural).
    let (tag, arg_word) = if PLURAL_ONE.contains(&name) {
      ("argt", "arguments")
    } else if n == 1 {
      ("argtu", arg_word)
    } else {
      ("argt", arg_word)
    };
    // The rational-part expanders report under General.
    let symbol = if matches!(
      name,
      "ExpandNumerator" | "ExpandDenominator" | "InverseSeries" | "ExpandAll"
    ) {
      "General"
    } else {
      name
    };
    // ToFileName names the whole call, laid out with the text.
    if name == "ToFileName" {
      crate::syntax::format_message_with_expr(
        &format!("{symbol}::{tag}: "),
        &unevaluated(name, args),
        &format!(
          " called with {n} {arg_word}; {min} or {max} arguments are expected."
        ),
      )
    } else {
      format!(
        "{symbol}::{tag}: {name} called with {n} {arg_word}; {min} or {max} arguments are expected."
      )
    }
  } else {
    let (tag, arg_word) = if PLURAL_ONE.contains(&name) {
      ("argb", "arguments")
    } else if n == 1 {
      ("argbu", arg_word)
    } else {
      ("argb", arg_word)
    };
    format!(
      "{name}::{tag}: {name} called with {n} {arg_word}; between {min} and {max} arguments are expected."
    )
  };

  crate::emit_message(&msg);
  // Probability and the expectations find no random variables in too few
  // arguments.
  if matches!(name, "Probability" | "Expectation" | "NExpectation")
    && args.len() < 2
  {
    crate::emit_message(&format!("{name}::input: Invalid input."));
  }

  // GraphEmbedding, ParallelCases and NetGraph fail outright.
  if matches!(
    name,
    "GraphEmbedding" | "ParallelCases" | "NetGraph" | "StringToStream"
  ) {
    return Some(Ok(Expr::Identifier("$Failed".to_string())));
  }
  Some(Ok(unevaluated(called, args)))
}

/// How a builtin rejects an integer argument outside the machine integers
/// (|n| ≥ 2^63) at one argument position. Each one is the message
/// wolframscript gives for such an argument, which it leaves unevaluated.
#[derive(Clone, Copy)]
enum MachineIntMessage {
  /// `::intnm` — non-negative machine-sized integer expected.
  NonNegative,
  /// `::intpm` — positive machine-sized integer expected.
  Positive,
  /// `::intm` — machine-sized integer expected.
  Machine,
  /// `::ilsm` — list of machine-sized integers expected.
  MachineList,
  /// `::dims` — a positive machine integer or a pair of them.
  Dims,
  /// `::arg1` — not a positive machine integer.
  Arg1,
  /// `::length` — should be a positive integer.
  Length,
  /// `ArrayPad::mlens`.
  PadAmount,
  /// `ArrayReshape::ilsmn`, which names the value as the "position".
  ReshapeDims,
  /// `PerfectNumber::largp`.
  TooLarge,
  /// `Groupings::ilst`.
  GroupingsSpec,
  /// `CenterArray::adimsp`.
  ArrayDimension,
  /// `Downsample::factor`, naming the array's depth.
  DownsampleFactor,
  /// `RandomChoice::array` — result dimensions.
  ResultDims,
  /// `RandomPermutation::grp`.
  Group,
  /// `Root::rnum`.
  RootNumber,
}

/// The argument position (1-based) a builtin checks for a machine integer,
/// with the message for one past that range; positions are matched only
/// for the listed argument count (`None`: any count).
fn machine_int_position(
  name: &str,
  argc: usize,
) -> Option<(usize, MachineIntMessage)> {
  use MachineIntMessage::{
    Arg1, ArrayDimension, Dims, DownsampleFactor, Group, GroupingsSpec, Length,
    Machine, MachineList, NonNegative, PadAmount, Positive, ReshapeDims,
    ResultDims, RootNumber, TooLarge,
  };
  let (pos, message) = match (name, argc) {
    ("BernoulliB" | "EulerE" | "Cyclotomic" | "CardinalBSplineBasis", _) => {
      (1, NonNegative)
    }
    ("ArrayFlatten", 2) | ("IntegerString", 3) => {
      (if argc == 3 { 3 } else { 2 }, NonNegative)
    }
    ("DeBruijnSequence", 2) => (2, Positive),
    ("HankelMatrix", 1) => (1, Positive),
    ("DiagonalMatrix" | "BitShiftLeft" | "BitShiftRight", 2) => (2, Machine),
    ("PadLeft" | "PadRight", 2..=4) => (2, MachineList),
    ("HilbertMatrix", 1) | ("IdentityMatrix", 1 | 2) => (1, Dims),
    ("FourierDCTMatrix" | "FourierDSTMatrix", 1 | 2) => (1, Arg1),
    ("HighpassFilter" | "LowpassFilter", 3) => (3, Length),
    ("ArrayPad", 2 | 3) => (2, PadAmount),
    ("ArrayReshape", 2 | 3) => (2, ReshapeDims),
    ("PerfectNumber", 1) => (1, TooLarge),
    ("Groupings", 2) => (1, GroupingsSpec),
    ("CenterArray", 1 | 2) => (argc, ArrayDimension),
    ("Downsample" | "Upsample", 2 | 3) => (2, DownsampleFactor),
    ("StringPadLeft" | "StringPadRight", 2 | 3) => (2, NonNegative),
    ("NumberExpand", 3) => (3, Positive),
    ("ToeplitzMatrix", 1) | ("UnitVector", 2) => (1, Positive),
    ("RandomChoice", 2) => (2, ResultDims),
    ("RandomPermutation", 1 | 2) => (1, Group),
    ("Root", 2) => (2, RootNumber),
    ("CenterArray", 3) => (2, ArrayDimension),
    ("DiagonalMatrix", 3) => (3, Dims),
    ("RealDigits", 3 | 4) => (3, NonNegative),
    ("StringPartition", 2 | 3) => (2, Positive),
    ("StirlingS1" | "StirlingS2", 2) => (1, NonNegative),
    _ => return None,
  };
  Some((pos, message))
}

/// Reject an integer argument past the machine integers where the builtin
/// needs a machine integer (a size, a count, an index): emit its message
/// and leave the call unevaluated. Unchecked, such a value reached the
/// implementation as a truncated or wrapped-around `usize`/`i64`.
/// List functions whose subject is an atom (a number, string or symbol,
/// and Rational/Complex too, which are atoms despite their storage) report
/// `::normal` (`::npart` for Partition) and stay unevaluated instead of
/// operating on the atom's internal parts.
pub fn check_atomic_subject(
  name: &str,
  args: &[Expr],
) -> Option<Result<Expr, InterpreterError>> {
  let pos = match (name, args.len()) {
    ("Select", 2 | 3) | ("Append" | "Prepend", 2) | ("Split", 1 | 2) => 1,
    ("CountDistinct", 1 | 2) | ("CountDistinctBy", 2) => 1,
    ("SelectFirst", 2 | 3) => 1,
    ("NumericalSort", 1) => 1,
    ("Fold" | "FoldList", 2) => 2,
    ("Fold" | "FoldList", 3) => 3,
    ("Partition", 2..=6) => 1,
    // An up-value needs a nonatomic left side whatever the count.
    ("UpSet" | "UpSetDelayed", 1 | 3..) => 1,
    _ => return None,
  };
  let subject = &args[pos - 1];
  // The infinities are `DirectedInfinity` calls (see
  // `dispatch_list_operations`).
  if crate::functions::expr_form::infinity_children(subject).is_some() {
    return None;
  }
  // An image is an atom too (Partition reports it as unpartitionable).
  let image = matches!(subject, Expr::Image { .. }) && name != "Partition";
  if !image
    && !crate::functions::list_helpers_ast::sorting::is_atomic_arg(subject)
  {
    return None;
  }
  let call = Expr::FunctionCall {
    name: name.to_string(),
    args: args.to_vec().into(),
  };
  let message = if name == "Partition" {
    crate::syntax::format_message_with_expr(
      "Partition::npart: The expression ",
      subject,
      " cannot be partitioned.",
    )
  } else {
    crate::syntax::format_message_with_expr(
      &format!(
        "{name}::normal: Nonatomic expression expected at position {pos} in "
      ),
      &call,
      ".",
    )
  };
  crate::emit_message(&message);
  Some(Ok(call))
}

thread_local! {
  static IN_CALL_FORM_SUBJECT: std::cell::Cell<bool> =
    const { std::cell::Cell::new(false) };
}

/// The list functions work on the arguments of any compound expression, not
/// only a list: `Split[f[1, 1, 2]]` is `f[f[1, 1], f[2]]`. A subject stored
/// as an operator node (`2^x`, `Sqrt[2]`, `-x`) is first written as the call
/// it stands for, and the result, rebuilt with the subject's head, is
/// evaluated again — `RotateLeft[Sqrt[2]]` is `Power[1/2, 2]`, which is
/// `1/4`, and `Split[1 + Sqrt[2]]` is `Plus[Plus[1], Plus[Sqrt[2]]]`.
pub fn list_function_on_call_form(
  name: &str,
  args: &[Expr],
) -> Option<Result<Expr, InterpreterError>> {
  if IN_CALL_FORM_SUBJECT.with(std::cell::Cell::get) {
    return None;
  }
  let subject = args.first()?;
  // A compound head (`s[a][3, 1, 2]`) has no symbol to stand for it, so
  // every structural list function works on its parts under a placeholder
  // head that is put back after.
  if let Expr::CurriedCall { func, .. } = subject
    && matches!(
      name,
      "Split"
        | "SplitBy"
        | "RotateLeft"
        | "RotateRight"
        | "Ordering"
        | "Sort"
        | "SortBy"
        | "Select"
        | "Discard"
        | "Reverse"
        | "TakeWhile"
        | "DeleteDuplicates"
        | "CountDistinct"
        | "CountDistinctBy"
        | "Append"
        | "Prepend"
        | "Insert"
        | "Delete"
        | "ReplacePart"
        | "Take"
        | "Drop"
        | "Flatten"
        | "Partition"
        | "Join"
        | "Union"
        | "Intersection"
        | "Complement"
        | "PadLeft"
        | "PadRight"
        | "Accumulate"
        | "Differences"
    )
  {
    return Some(list_function_under_compound_head(name, args, func));
  }
  if !matches!(
    name,
    "Split"
      | "SplitBy"
      | "RotateLeft"
      | "RotateRight"
      | "Ordering"
      | "Sort"
      | "SortBy"
      | "Select"
      | "Discard"
      | "Reverse"
      | "TakeWhile"
      | "DeleteDuplicates"
      | "CountDistinct"
      | "CountDistinctBy"
  ) {
    return None;
  }
  if matches!(subject, Expr::List(_) | Expr::Association(_))
    || crate::functions::list_helpers_ast::sorting::is_atomic_arg(subject)
  {
    return None;
  }
  let mut call_args = args.to_vec();
  if !matches!(subject, Expr::FunctionCall { .. }) {
    let children = crate::functions::list_helpers_ast::expr_children(subject)?;
    call_args[0] = Expr::FunctionCall {
      name: crate::evaluator::pattern_matching::get_expr_head(subject),
      args: children.into(),
    };
  }
  IN_CALL_FORM_SUBJECT.with(|c| c.set(true));
  let result = crate::evaluator::evaluate_function_call_ast(name, &call_args);
  IN_CALL_FORM_SUBJECT.with(|c| c.set(false));
  // Ordering gives positions; the others rebuild the subject's head.
  // A result with the function's own head is the call returned
  // unevaluated — unless the subject has that head too
  // (`Reverse[Reverse[1]]` is `Reverse[1]`).
  let subject_has_own_head =
    matches!(&call_args[0], Expr::FunctionCall { name: n, .. } if n == name);
  Some(match result {
    Ok(r)
      if matches!(&r, Expr::FunctionCall { name: n, .. } if n == name)
        && (!subject_has_own_head
          || crate::evaluator::pattern_matching::expr_equal(
            &r,
            &unevaluated(name, &call_args),
          )) =>
    {
      Ok(unevaluated(name, args))
    }
    // A subject that came back as it was is evaluated already (evaluating
    // it again would repeat its messages).
    Ok(r) if crate::evaluator::pattern_matching::expr_equal(&r, subject) => {
      Ok(r)
    }
    // These evaluate the expression they rebuild themselves.
    Ok(r)
      if matches!(name, "RotateLeft" | "RotateRight" | "DeleteDuplicates") =>
    {
      Ok(r)
    }
    Ok(r) => crate::evaluator::evaluate_expr_to_expr(&r),
    Err(e) => Err(e),
  })
}

thread_local! {
  /// The compound head whose parts a list function runs on under the
  /// placeholder symbol, for messages to name it.
  static COMPOUND_HEAD: std::cell::RefCell<Option<Expr>> =
    const { std::cell::RefCell::new(None) };
}

const PLACEHOLDER: &str = "Woxi`Private`$CompoundHead";

/// `expr` with every placeholder call given its compound head back, when a
/// list function is running on one and `expr` holds such a call.
pub fn restore_compound_head(expr: &Expr) -> Option<Expr> {
  COMPOUND_HEAD.with(|h| {
    let head = h.borrow();
    let head = head.as_ref()?;
    let restored = restore_placeholder(expr, head);
    (!crate::evaluator::pattern_matching::expr_equal(&restored, expr))
      .then_some(restored)
  })
}

fn restore_placeholder(e: &Expr, head: &Expr) -> Expr {
  match e {
    Expr::FunctionCall { name, args } if name == PLACEHOLDER => {
      Expr::CurriedCall {
        func: Box::new(head.clone()),
        args: args.iter().map(|a| restore_placeholder(a, head)).collect(),
      }
    }
    Expr::FunctionCall { name, args } => Expr::FunctionCall {
      name: name.clone(),
      args: args.iter().map(|a| restore_placeholder(a, head)).collect(),
    },
    Expr::List(items) => {
      Expr::List(items.iter().map(|a| restore_placeholder(a, head)).collect())
    }
    other => other.clone(),
  }
}

/// [`list_function_on_call_form`] for a subject with a compound head
/// (`f[a][x, y, …]`): the call runs on the parts under an inert placeholder
/// symbol, and every call of that placeholder in the result gets the real
/// head back (`Split[s[a][1, 1, 2]]` is `s[a][s[a][1, 1], s[a][2]]`). Every
/// argument with the same head is rewritten, so `Join` joins them.
fn list_function_under_compound_head(
  name: &str,
  args: &[Expr],
  head: &Expr,
) -> Result<Expr, InterpreterError> {
  fn restore(e: &Expr, head: &Expr) -> Expr {
    match e {
      Expr::FunctionCall { name, args } if name == PLACEHOLDER => {
        Expr::CurriedCall {
          func: Box::new(head.clone()),
          args: args.iter().map(|a| restore(a, head)).collect(),
        }
      }
      Expr::FunctionCall { name, args } => Expr::FunctionCall {
        name: name.clone(),
        args: args.iter().map(|a| restore(a, head)).collect(),
      },
      Expr::List(items) => {
        Expr::List(items.iter().map(|a| restore(a, head)).collect())
      }
      other => other.clone(),
    }
  }
  let call_args: Vec<Expr> = args
    .iter()
    .map(|a| match a {
      Expr::CurriedCall { func, args: parts }
        if crate::evaluator::pattern_matching::expr_equal(func, head) =>
      {
        Expr::FunctionCall {
          name: PLACEHOLDER.to_string(),
          args: parts.clone().into(),
        }
      }
      other => other.clone(),
    })
    .collect();
  IN_CALL_FORM_SUBJECT.with(|c| c.set(true));
  let outer = COMPOUND_HEAD.with(|h| h.replace(Some(head.clone())));
  let result = crate::evaluator::evaluate_function_call_ast(name, &call_args);
  COMPOUND_HEAD.with(|h| *h.borrow_mut() = outer);
  IN_CALL_FORM_SUBJECT.with(|c| c.set(false));
  match result {
    Ok(r) if matches!(&r, Expr::FunctionCall { name: n, .. } if n == name) => {
      Ok(unevaluated(name, args))
    }
    Ok(r) => crate::evaluator::evaluate_expr_to_expr(&restore(&r, head)),
    Err(e) => Err(e),
  }
}

/// The definition queries (`DownValues`, `UpValues`, …) of something that
/// is neither a symbol nor a symbol's name report `::sym` and stay
/// unevaluated; without an argument they give `{}`.
pub fn check_symbol_argument(
  name: &str,
  args: &[Expr],
) -> Option<Result<Expr, InterpreterError>> {
  if !matches!(
    name,
    "DownValues"
      | "UpValues"
      | "OwnValues"
      | "SubValues"
      | "NValues"
      | "DefaultValues"
      | "FormatValues"
      | "Messages"
  ) {
    return None;
  }
  // With nothing to query there are no definitions: `DownValues[]` is `{}`.
  if args.is_empty() {
    return Some(Ok(Expr::List(vec![].into())));
  }
  // (A string is a symbol's name only when it is spelled like one.)
  // And only once such a symbol exists.
  let symbol_name = |s: &str| {
    (crate::evaluator::functions::is_builtin_symbol(s)
      || crate::evaluator::contexts::global_symbol_in_use(s))
      && s.chars().next().is_some_and(|c| !c.is_ascii_digit())
      && s
        .chars()
        .all(|c| c.is_alphanumeric() || c == '$' || c == '`')
  };
  if matches!(&args[0], Expr::Identifier(_) | Expr::Constant(_))
    || matches!(&args[0], Expr::String(s) if symbol_name(s))
  {
    return None;
  }
  crate::emit_message(&crate::syntax::format_message_with_expr(
    &format!("{name}::sym: Argument "),
    &args[0],
    " at position 1 is expected to be a symbol or the name of an existing \
     symbol.",
  ));
  Some(Ok(Expr::FunctionCall {
    name: name.to_string(),
    args: args.to_vec().into(),
  }))
}

pub fn check_machine_int_args(
  name: &str,
  args: &[Expr],
) -> Option<Result<Expr, InterpreterError>> {
  // A Stirling number waits for its second argument before it judges the
  // first.
  if matches!(name, "StirlingS1" | "StirlingS2")
    && let [_, k] = args
    && !matches!(k, Expr::Integer(_) | Expr::BigInteger(_) | Expr::Real(_))
  {
    return None;
  }
  use MachineIntMessage::{
    Arg1, ArrayDimension, Dims, DownsampleFactor, Group, GroupingsSpec, Length,
    Machine, MachineList, NonNegative, PadAmount, Positive, ReshapeDims,
    ResultDims, RootNumber, TooLarge,
  };
  let (pos, message) = machine_int_position(name, args.len())?;
  // DiagonalMatrix first insists on a vector diagonal.
  if name == "DiagonalMatrix"
    && !matches!(args.first(), Some(Expr::List(items))
      if !items.is_empty() && !items.iter().any(|e| matches!(e, Expr::List(_))))
  {
    return None;
  }
  let arg = args.get(pos - 1)?;
  let non_machine = match arg {
    Expr::Integer(n) => i64::try_from(*n).is_err(),
    Expr::BigInteger(_) => true,
    _ => false,
  };
  // IntegerString's length must be a non-negative integer, not a Real or a
  // symbol (a list of lengths is threaded over).
  let negative_length = name == "IntegerString"
    && !matches!(arg, Expr::List(_))
    && !matches!(arg, Expr::Integer(n) if *n >= 0);
  // A matrix size is a positive integer or a pair of them: 0, -1, 2.5,
  // {} and {2, 0} are all refused.
  // A symbolic size (`n`, `f[x]`, `{a, 2}`) may still become one: no
  // message.
  let positive = |e: &Expr| matches!(e, Expr::Integer(n) if *n >= 1);
  let numeric = crate::functions::predicate_ast::is_numeric_q;
  let bad_size = matches!(name, "HilbertMatrix" | "IdentityMatrix")
    && match arg {
      Expr::List(items) if items.len() == 2 => {
        !items.iter().all(positive) && items.iter().all(numeric)
      }
      Expr::List(_) => true,
      e => !positive(e) && numeric(e),
    };
  // A matrix order or a vector length counts from 1.
  let below_one = matches!(name, "ToeplitzMatrix" | "UnitVector")
    && matches!(arg, Expr::Integer(n) if *n < 1)
    || matches!(name, "ToeplitzMatrix" | "HankelMatrix")
      && !positive(arg)
      && numeric(arg);
  // A transform matrix size is a positive integer, never a symbol.
  let not_positive = matches!(name, "FourierDCTMatrix" | "FourierDSTMatrix")
    && !matches!(arg, Expr::Integer(n) if *n >= 1);
  if !non_machine
    && !negative_length
    && !bad_size
    && !below_one
    && !not_positive
  {
    return None;
  }
  // The call and the value are laid out two-dimensionally (a Real like
  // 1.5*^300 prints as 1.5 10^300); stand-ins mark them in the text.
  const CALL: &str = "\u{1}call\u{1}";
  const VALUE: &str = "\u{1}value\u{1}";
  let call = || CALL;
  let value = VALUE;
  let text = match message {
    NonNegative => format!(
      "{name}::intnm: Non-negative machine-sized integer expected at \
       position {pos} in {}.",
      call()
    ),
    Positive => format!(
      "{name}::intpm: Positive machine-sized integer expected at position \
       {pos} in {}.",
      call()
    ),
    Machine => format!(
      "{name}::intm: Machine-sized integer expected at position {pos} in {}.",
      call()
    ),
    MachineList => format!(
      "{name}::ilsm: List of machine-sized integers expected at position \
       {pos} in {}.",
      call()
    ),
    Dims => format!(
      "{name}::dims: Dimension specification {value} should be a positive \
       machine integer or a pair of positive machine integers."
    ),
    Arg1 => format!("{name}::arg1: {value} is not a positive machine integer."),
    Length => format!("{name}::length: {value} should be a positive integer."),
    PadAmount => format!(
      "{name}::mlens: Padding amount {value} should be an integer, a pair \
       of integers or a list of pairs of integers."
    ),
    ReshapeDims => format!(
      "{name}::ilsmn: Single or list of non-negative machine-sized integers \
       expected at position {value} of {}.",
      call()
    ),
    TooLarge => format!(
      "{name}::largp: Argument {value} in {} is too large for this \
       implementation.",
      call()
    ),
    GroupingsSpec => format!(
      "{name}::ilst: Argument 1 of {} is expected to be a non-negative \
       integer, a list or a list of lists.",
      call()
    ),
    ArrayDimension => format!(
      "{name}::adimsp: The specified array dimension {value} should be a \
       positive machine integer, Inherited or a list of such elements."
    ),
    ResultDims => format!(
      "{name}::array: The array dimensions {value} given in position {pos} \
       of {} should be a list of non-negative machine-sized integers giving \
       the dimensions for the result.",
      call()
    ),
    Group => format!("{name}::grp: {value} is not a valid group."),
    RootNumber => format!("{name}::rnum: {value} is not a valid root number."),
    DownsampleFactor => {
      let depth =
        match crate::functions::list_helpers_ast::array_depth_ast(&args[0]) {
          Ok(Expr::Integer(d)) => d,
          _ => 0,
        };
      format!(
        "{name}::factor: {value} is not a positive machine integer or a \
         vector of such numbers of length {depth}."
      )
    }
  };
  let call_expr = unevaluated(name, args);
  let mut pieces = Vec::new();
  let mut rest = text.as_str();
  while let Some(at) = rest.find('\u{1}') {
    let (before, marked) = rest.split_at(at);
    pieces.push(crate::syntax::MessagePiece::Text(before.to_string()));
    let (expr, len) = if marked.starts_with(CALL) {
      (&call_expr, CALL.len())
    } else {
      (arg, VALUE.len())
    };
    pieces.push(crate::syntax::MessagePiece::Expr(expr));
    rest = &marked[len..];
  }
  pieces.push(crate::syntax::MessagePiece::Text(rest.to_string()));
  crate::emit_message(&crate::syntax::format_message_pieces(&pieces));
  Some(Ok(call_expr))
}

/// A builtin whose exact value at an integer past the machine integers
/// wolframscript leaves alone (`Gamma[10^30]`, `HermiteH[10^30, 2]`): the
/// call stays unevaluated, with no message, rather than starting a
/// computation that cannot finish. `positive_only`: a huge negative
/// integer still evaluates (`CatalanNumber[-10^30]` is 0).
pub fn stays_unevaluated_past_machine_ints(name: &str, args: &[Expr]) -> bool {
  let (pos, positive_only) = match (name, args.len()) {
    (
      "Gamma"
      | "LogGamma"
      | "Hyperfactorial"
      | "BarnesG"
      | "LogBarnesG"
      | "AlternatingHarmonicNumber"
      | "PrimitiveRoot",
      1,
    ) => (0, false),
    ("CatalanNumber", 1) => (0, true),
    (
      "HermiteH" | "ChebyshevT" | "ChebyshevU" | "LegendreP" | "LegendreQ",
      2,
    ) => (0, false),
    _ => return false,
  };
  match &args[pos] {
    Expr::Integer(n) => {
      i64::try_from(*n).is_err() && !(positive_only && *n < 0)
    }
    Expr::BigInteger(n) => {
      !(positive_only && n.sign() == num_bigint::Sign::Minus)
    }
    _ => false,
  }
}

/// Functions whose subject argument must be of one kind, and the message
/// each gives for any other (wolframscript-verified, symbols included:
/// `TakeLargest[x, 2]` is ::invrp).
pub fn check_argument_kind(
  name: &str,
  args: &[Expr],
) -> Option<Result<Expr, InterpreterError>> {
  use crate::syntax::MessagePiece;
  let is_string = |e: &Expr| matches!(e, Expr::String(_));
  let is_list = |e: &Expr| matches!(e, Expr::List(_));
  let strings =
    |e: &Expr| matches!(e, Expr::List(l) if l.iter().all(is_string));
  let real_number = |e: &Expr| {
    matches!(
      e,
      Expr::Integer(_)
        | Expr::BigInteger(_)
        | Expr::Real(_)
        | Expr::BigFloat(..)
    ) || matches!(e, Expr::FunctionCall { name, .. } if name == "Rational")
  };
  let is_relation = |e: &Expr| {
    matches!(e, Expr::Comparison { .. })
      || matches!(e, Expr::FunctionCall { name, .. } if matches!(
        name.as_str(),
        "Equal" | "Unequal" | "Less" | "LessEqual" | "Greater"
          | "GreaterEqual" | "Inequality"
      ))
  };
  let call = || unevaluated(name, args);
  if name == "PrimePowerQ" && args.len() == 3 {
    crate::emit_message(
      "PrimePowerQ::argt: PrimePowerQ called with 3 arguments; 1 or 2 \
       arguments are expected.",
    );
    return Some(Ok(call()));
  }
  // The offending argument, if any.
  let bad: Option<Expr> = match name {
    "PrimeNu" | "PrimeOmega" | "LiouvilleLambda" | "PrimePowerQ"
      if args.len() == 2 =>
    {
      (!is_option_arg(&args[1]) && !is_list(&args[1])).then(|| args[1].clone())
    }
    "FindRepeat" | "FindTransientRepeat" if !args.is_empty() => {
      let a = &args[0];
      let ok = is_list(a) || is_string(a) || matches!(a, Expr::Association(_));
      let positive = |e: &Expr| matches!(e, Expr::Integer(n) if *n > 0);
      let count_ok = |e: &&Expr| match e {
        Expr::List(counts) => counts.iter().all(positive),
        count => positive(count),
      };
      if ok && name == "FindRepeat" {
        args.get(1).filter(|e| !count_ok(e) && !is_option_arg(e)).cloned()
      } else {
        (!ok).then(|| a.clone())
      }
    }
    "AlgebraicNumber" if args.len() == 2 => {
      (!is_list(&args[1])).then(|| args[1].clone())
    }
    // An atom is none of these.
    "ListFourierSequenceTransform" | "MeshCells" | "MeshCoordinates"
      if !args.is_empty() =>
    {
      let a = &args[0];
      let may_be = matches!(a, Expr::Identifier(_))
        && name != "ListFourierSequenceTransform";
      (crate::functions::list_helpers_ast::sorting::is_atomic_arg(a)
        && !may_be
        && !matches!(a, Expr::Image { .. } | Expr::FunctionCall { .. }))
      .then(|| a.clone())
    }
    "RemoveAlphaChannel" if args.len() == 1 => {
      let a = &args[0];
      (matches!(a, Expr::Identifier(_))
        || is_list(a)
        || is_string(a)
        || real_number(a))
      .then(|| a.clone())
    }
    "AngularGauge" | "HorizontalGauge" | "ThermometerGauge"
    | "VerticalGauge"
      if args.len() == 2
        || args.len() > 2
          && args[2..].iter().all(is_option_arg) =>
    {
      let a = &args[1];
      (matches!(a, Expr::Identifier(s) if s != "Automatic")
        || real_number(a)
        || matches!(a, Expr::List(items) if items.len() != 2
          && !items.iter().all(is_option_arg)))
      .then(|| a.clone())
    }
    // The neighbor count is a number, or a pair with a radius.
    "NearestNeighborGraph"
      if args.len() == 2 && is_list(&args[0]) && {
        let a = &args[1];
        is_string(a)
          || matches!(a, Expr::Real(_))
          || matches!(a, Expr::Identifier(s)
            if !matches!(s.as_str(), "All" | "Automatic" | "Infinity" | "None"))
      } =>
    {
      Some(args[1].clone())
    }
    // The domain, unless it is an option.
    "FindInstance" if args.len() >= 3 => {
      let a = &args[2];
      let domain = matches!(a, Expr::Identifier(s) if matches!(
        s.as_str(),
        "Complexes" | "Reals" | "Algebraics" | "Rationals" | "Integers"
          | "Primes" | "Booleans" | "Automatic"
      ) || (s.starts_with("Positive")
        || s.starts_with("Negative")
        || s.starts_with("Non"))
        && super::polynomial_functions::solve_domain_name(s));
      // (An integer is the number of instances.)
      let count = |e: &Expr| matches!(e, Expr::Integer(n) if *n > 0);
      if domain {
        args.get(3).filter(|n| !count(n)).cloned()
      } else {
        (!count(a) && !is_option_arg(a)).then(|| a.clone())
      }
    }
    "DSolveValue" if args.len() == 3 => {
      let a = &args[2];
      let number = |e: &Expr| {
        is_string(e) || crate::functions::predicate_ast::is_numeric_q(e)
      };
      (number(a)
        || matches!(a, Expr::List(l) if l.iter().any(number)
          && (l.len() == 2
            || !matches!(l.first(), Some(Expr::Identifier(_))))))
        .then(|| a.clone())
    }
    "SubsetCases" | "SubsetPosition" | "SubsetCount" | "SubsetReplace"
      if args.len() >= 2 && !is_list(&args[0]) =>
    {
      (!is_list(&args[0])).then(|| args[0].clone())
    }
    // `TakeLargestBy[f, n]` is the operator form, not a subject.
    "TakeLargest" | "TakeSmallest" if args.len() >= 2 => {
      let a = &args[0];
      let ok = is_list(a) || matches!(a, Expr::Association(_));
      (!ok).then(|| a.clone())
    }
    "TakeLargestBy" | "TakeSmallestBy" if args.len() >= 3 => {
      let a = &args[0];
      let ok = is_list(a) || matches!(a, Expr::Association(_));
      (!ok).then(|| a.clone())
    }
    "IntegerName" if !args.is_empty() => {
      fn nested_numbers(e: &Expr, number: &dyn Fn(&Expr) -> bool) -> bool {
        match e {
          Expr::List(l) => l.iter().all(|i| nested_numbers(i, number)),
          _ => number(e),
        }
      }
      let a = &args[0];
      let ok = nested_numbers(a, &|e| {
        real_number(e)
          || crate::functions::predicate_ast::is_numeric_q(e)
            && crate::functions::math_ast::try_eval_to_f64(e).is_some()
      });
      (!ok).then(|| a.clone())
    }
    "RemoveDiacritics" | "WordFrequency" if !args.is_empty() => {
      let a = &args[0];
      (!(is_string(a) || strings(a))).then(|| a.clone())
    }
    "AlphabeticSort" if !args.is_empty() => {
      (!strings(&args[0])).then(|| args[0].clone())
    }
    "DictionaryWordQ" if !args.is_empty() => {
      (!is_string(&args[0])).then(|| args[0].clone())
    }
    "Transliterate" if args.len() == 2 => match &args[0] {
      Expr::String(_) => None,
      Expr::List(items) => items.iter().find(|e| !is_string(e)).cloned(),
      other => Some(other.clone()),
    },
    // An equation, an inequality, or a list of them (each checked).
    "AddSides" | "SubtractSides" | "MultiplySides" | "DivideSides"
    | "ApplySides"
      if args.len() == 2
        || args.len() == 1 && matches!(name, "SubtractSides" | "DivideSides")
        || args.len() == 3 && name != "ApplySides" && is_option_arg(&args[2]) =>
    {
      let pos = if name == "ApplySides" { 2 } else { 1 };
      let a = &args[pos - 1];
      // (A truth value stays what it is.)
      if matches!(a, Expr::Identifier(t) if t == "True" || t == "False")
      {
        return None;
      }

      match a {
        Expr::List(items) => items.iter().find(|e| !is_relation(e)).cloned(),
        e if is_relation(e) => None,
        // ApplySides goes into a logical combination of relations and
        // names its first part that is none.
        e if name == "ApplySides" => {
          crate::evaluator::dispatch::math_functions::first_non_relation(e)
        }
        e => Some(e.clone()),
      }
    }
    // An atom is no distribution.
    "RandomVariate" if !args.is_empty() => {
      let a = &args[0];
      let atom = matches!(
        a,
        Expr::Identifier(_)
          | Expr::Constant(_)
          | Expr::String(_)
          | Expr::Integer(_)
          | Expr::BigInteger(_)
          | Expr::Real(_)
          | Expr::BigFloat(..)
      );
      // A list is no distribution either, and any other expression is
      // one only when its head names one (`RandomVariate[f[x]]`,
      // `RandomVariate[-x]`: `::udist`).
      let distribution = matches!(a, Expr::FunctionCall { name, .. }
        if name.ends_with("Distribution"));
      (atom || !distribution).then(|| a.clone())
    }
    // Data is a list or an association (a lone rule is an option).
    "Histogram3D" if !args.is_empty() => {
      let a = &args[0];
      (!matches!(
        a,
        Expr::List(_)
          | Expr::Association(_)
          | Expr::Rule { .. }
          | Expr::RuleDelayed { .. }
      ))
      .then(|| a.clone())
    }
    // A list must hold real numbers only, in a vector or a matrix.
    "TrimmedMean" | "WinsorizedMean" | "TrimmedVariance"
    | "WinsorizedVariance"
      if !args.is_empty() =>
    {
      // (The rows have one length.)
      let ragged = matches!(&args[0], Expr::List(rows)
        if rows.iter().any(|r| matches!(r, Expr::List(_)))
          && rows.windows(2).any(|w| match (&w[0], &w[1]) {
            (Expr::List(a), Expr::List(b)) => a.len() != b.len(),
            _ => true,
          }));

      fn real_array(e: &Expr) -> bool {
        match e {
          Expr::List(items) => items.iter().all(real_array),
          other => crate::functions::math_ast::try_eval_to_f64(other).is_some(),
        }
      }
      let a = &args[0];
      (ragged
        || name.ends_with("Mean")
          && matches!(a, Expr::List(_))
          && !real_array(a))
      .then(|| a.clone())
    }
    // A location is a position, a list of them, an entity or another Geo
    // object.
    // (For LatitudeLongitude a list mixing positions and coordinates is
    // none; the others look each element of it up.)
    "Latitude" | "Longitude" | "LatitudeLongitude" if args.len() == 1 => {
      let a = &args[0];
      let mut shown = a;
      let location = match a {
        Expr::List(items) => {
          // Coordinates are numbers.
          let unlike_coordinates = |items: &[Expr]| {
            items.iter().any(|e| {
              matches!(e, Expr::Identifier(_) | Expr::String(_))
                && !crate::functions::predicate_ast::is_numeric_q(e)
            })
          };
          if name != "LatitudeLongitude" {
            let none = items.len() > 1 && unlike_coordinates(items);
            if none {
              shown = &items[0];
            }
            !none
              && !matches!(&items[..], [e]
                if crate::functions::predicate_ast::is_numeric_q(e))
          } else if items.iter().all(is_list) {
            !items.iter().any(
              |e| matches!(e, Expr::List(pair) if unlike_coordinates(pair)),
            )
          } else {
            !items.iter().any(is_list) && !unlike_coordinates(items)
          }
        }
        Expr::FunctionCall { name, .. } => {
          name.starts_with("Geo") || name.starts_with("Entity")
        }
        _ => false,
      };
      (!location).then(|| shown.clone())
    }
    // Dates come as a list or in a temporal data structure (MidDate
    // reports a fraction outside [0, 1] first).
    "DateBounds" | "MidDate"
      if !args.is_empty()
        && (name != "MidDate"
          || args.get(2).is_none_or(|x| {
            crate::functions::math_ast::try_eval_to_f64(x)
              .is_some_and(|v| (0.0..=1.0).contains(&v))
          })) =>
    {
      let a = &args[0];
      let dated = match a {
        Expr::List(_) | Expr::Association(_) => true,
        Expr::FunctionCall { name, .. } => matches!(
          name.as_str(),
          "TimeSeries"
            | "DateObject"
            | "TemporalData"
            | "EventSeries"
            | "DateInterval"
            | "Dataset"
            | "Tabular"
        ),
        _ => false,
      };
      (!dated).then(|| a.clone())
    }
    "NumberFieldFundamentalUnits" | "NumberFieldRegulator"
      if args.len() == 1 =>
    {
      let a = &args[0];
      ((!crate::functions::predicate_ast::is_numeric_q(a)
        || matches!(a, Expr::Constant(c) | Expr::Identifier(c)
          if matches!(c.as_str(), "Pi" | "E" | "EulerGamma" | "Catalan")))
        && !matches!(a, Expr::FunctionCall { name, .. }
          if matches!(name.as_str(), "AlgebraicNumber" | "Root")))
      .then(|| a.clone())
    }
    // Boxes are made in a form of $BoxForms.
    "ToBoxes" if args.len() == 2 => {
      let a = &args[1];
      (!matches!(a, Expr::Identifier(f)
        if f == "StandardForm" || f == "TraditionalForm"))
      .then(|| a.clone())
    }
    // The center is read before the radius.
    "CenteredInterval" if args.len() == 2 => args
      .iter()
      .find(|a| {
        !crate::functions::predicate_ast::is_numeric_q(a)
          && !matches!(a, Expr::List(_))
      })
      .cloned(),
    "ToContinuousTimeModel" | "ToDiscreteTimeModel" if !args.is_empty() => {
      let a = &args[0];
      (!matches!(a, Expr::FunctionCall { name, .. } if matches!(
        name.as_str(),
        "TransferFunctionModel"
          | "StateSpaceModel"
          | "AffineStateSpaceModel"
          | "NonlinearStateSpaceModel"
      )))
      .then(|| a.clone())
    }
    // A count, a list of dimensions or a color directive pattern.
    "RandomColor" if !args.is_empty() => {
      let a = &args[0];
      let count = |e: &Expr| matches!(e, Expr::Integer(n) if *n >= 1);
      let valid = match a {
        Expr::List(items) => items.iter().all(count),
        Expr::FunctionCall { .. } => true,
        e => count(e),
      };
      (!valid).then(|| a.clone())
    }
    "ShortTimeFourier" if !args.is_empty() => {
      let a = &args[0];
      let real_vector = matches!(a, Expr::List(items)
      if items.iter().all(|e| {
        !matches!(e, Expr::List(_))
          && crate::functions::math_ast::try_eval_to_f64(e).is_some()
      }));
      let sound = matches!(a, Expr::FunctionCall { name, .. }
        if name == "Audio" || name == "Sound");
      (!real_vector && !sound).then(|| a.clone())
    }
    "TreeFold" if args.len() >= 2 => {
      let a = &args[1];
      (!matches!(a, Expr::FunctionCall { name, .. } if name == "Tree"))
        .then(|| a.clone())
    }
    "MatrixMinimalPolynomial" if !args.is_empty() => {
      let a = &args[0];
      let square = matches!(a, Expr::List(rows) if !rows.is_empty()
        && rows.iter().all(|r| matches!(r, Expr::List(c) if c.len() == rows.len())));
      (!square).then(|| a.clone())
    }
    // A file is named by a string or a File object.
    "FileDate" | "FileByteCount" | "FileType" | "FilePrint" | "FileFormat"
      if !args.is_empty() =>
    {
      let a = &args[0];
      (!matches!(a, Expr::String(_))
        && !matches!(a, Expr::FunctionCall { name, .. }
          if name == "File" || (name == "URL" && args.len() == 1)))
      .then(|| a.clone())
    }
    "CrossingDetect" if !args.is_empty() => {
      let a = &args[0];
      (!matches!(a, Expr::Image { .. })
        && (!matches!(a, Expr::List(_))
          || !crate::functions::image_ast::is_numeric_array(a)))
      .then(|| a.clone())
    }
    // A dimension is a count, and a domain one of the number domains.
    "Vectors" if !args.is_empty() => {
      if matches!(&args[0], Expr::Real(_) | Expr::BigFloat(..))
        || matches!(&args[0], Expr::FunctionCall { name, .. } if name == "Rational")
      {
        return {
          crate::emit_message(&crate::syntax::format_message_with_expr(
            "Vectors::nodim: Invalid dimension specification ",
            &args[0],
            ".",
          ));
          Some(Ok(call()))
        };
      }
      match args.get(1) {
        Some(Expr::Identifier(d))
          if !matches!(
            d.as_str(),
            "Reals"
              | "Complexes"
              | "Integers"
              | "Rationals"
              | "Algebraics"
              | "Primes"
              | "Booleans"
              | "PositiveReals"
              | "NonNegativeReals"
              | "NegativeReals"
              | "NonPositiveReals"
              | "PositiveIntegers"
              | "NonNegativeIntegers"
              | "NegativeIntegers"
              | "NonPositiveIntegers"
              | "PositiveRationals"
              | "NonNegativeRationals"
              | "NegativeRationals"
              | "NonPositiveRationals"
          ) =>
        {
          return {
            crate::emit_message(&crate::syntax::format_message_with_expr(
              "Vectors::nodom: Invalid domain specification ",
              &args[1],
              ".",
            ));
            Some(Ok(call()))
          };
        }
        _ => None,
      }
    }
    // The angle variable of a polar curve is no number.
    "PolarCurve"
      if args.len() == 2
        && crate::functions::predicate_ast::is_numeric_q(&args[1]) =>
    {
      return {
        crate::functions::calculus_ast::emit_invalid_variable(name, &args[1]);
        Some(Ok(call()))
      };
    }
    // Counts are taken of the elements of a list or an association.
    "Counts"
      if !args.is_empty()
        && !matches!(&args[0], Expr::List(_) | Expr::Association(_)) =>
    {
      return {
        crate::emit_message(&crate::syntax::format_message_with_expr(
          "Counts::invrp: The argument ",
          &args[0],
          " is not a valid Association or a list.",
        ));
        Some(Ok(call()))
      };
    }
    "Counts" if args.len() == 2 && !is_list(&args[1]) => {
      return {
        crate::emit_message(&crate::syntax::format_message_with_expr(
          "Counts::invl: The argument ",
          &args[1],
          " is not a list.",
        ));
        Some(Ok(call()))
      };
    }
    // A string or a number is no region to look for zeros in (checked
    // before the model).
    "TransferFunctionZeros" | "TransferFunctionPoles"
      if args.len() == 2
        && (matches!(&args[1], Expr::String(_))
          || crate::functions::predicate_ast::is_numeric_q(&args[1])) =>
    {
      return {
        crate::emit_message(&crate::syntax::format_message_with_expr(
          &format!("{name}::invreg: "),
          &args[1],
          " is not a valid region.",
        ));
        Some(Ok(call()))
      };
    }
    // Zeros belong to a transfer-function model.
    "TransferFunctionZeros" | "TransferFunctionPoles"
      if args.len() == 1
        && !matches!(&args[0], Expr::FunctionCall { name, .. }
          if name == "TransferFunctionModel") =>
    {
      return {
        crate::emit_message(&crate::syntax::format_message_with_expr(
          &format!("{name}::invtf: "),
          &args[0],
          " is not a valid TransferFunctionModel object.",
        ));
        Some(Ok(call()))
      };
    }
    // A symbol, a number or a graph locates nothing on the Earth.
    "GeoDirection" | "GeoDestination" | "GeoDistance"
      if !args.is_empty()
        && (matches!(
          &args[0],
          Expr::Identifier(_) | Expr::Integer(_) | Expr::Real(_)
        ) || matches!(&args[0], Expr::FunctionCall { name, .. } if name == "Graph")) =>
    {
      return {
        crate::emit_message(&crate::syntax::format_message_with_expr(
          &format!("{name}::invloc: "),
          &args[0],
          " is not a valid location specification.",
        ));
        Some(Ok(call()))
      };
    }
    // Properties are set on objects, not on symbols or numbers.
    "SetProperty"
      if !args.is_empty()
        && (matches!(&args[0], Expr::Identifier(_))
          || crate::functions::predicate_ast::is_numeric_q(&args[0])) =>
    {
      return {
        crate::emit_message(&crate::syntax::format_message_with_expr(
          "SetProperty::pvobj: ",
          &args[0],
          " is not an object with properties.",
        ));
        Some(Ok(call()))
      };
    }
    // A number or a call of another head is no graph (checked before the
    // options).
    "GraphPlot"
      if !args.is_empty()
        && (crate::functions::predicate_ast::is_numeric_q(&args[0])
          || matches!(&args[0], Expr::FunctionCall { name, .. }
            if !name.contains('`') && !matches!(
              name.as_str(),
              "Graph" | "Rule" | "TwoWayRule" | "DirectedEdge"
                | "UndirectedEdge" | "SparseArray" | "Annotation"
                | "Property"
            ))) =>
    {
      return {
        crate::emit_message(&crate::syntax::format_message_with_expr(
          "GraphPlot::graph: A graph object is expected at position 1 in ",
          &call(),
          ".",
        ));
        Some(Ok(call()))
      };
    }
    // The right-hand side of a Frobenius equation is an integer.
    "FrobeniusSolve"
      if args.len() >= 2
        && !matches!(&args[1], Expr::Integer(_) | Expr::BigInteger(_)) =>
    {
      return {
        crate::emit_message(&crate::syntax::format_message_with_expr(
          "FrobeniusSolve::brhs: The second argument ",
          &args[1],
          " of FrobeniusSolve should be an integer.",
        ));
        Some(Ok(call()))
      };
    }
    // The coefficients of a Frobenius equation are positive integers.
    "FrobeniusSolve"
      if args.len() >= 2
        && !matches!(&args[0], Expr::List(items) if !items.is_empty()
          && items.iter().all(|c| matches!(c, Expr::Integer(n) if *n > 0)
            || matches!(c, Expr::BigInteger(n) if n.sign() == num_bigint::Sign::Plus))) =>
    {
      return {
        crate::emit_message(&crate::syntax::format_message_with_expr(
          "FrobeniusSolve::coef: The first argument ",
          &args[0],
          " of FrobeniusSolve should be a nonempty list of positive integers.",
        ));
        Some(Ok(call()))
      };
    }
    // Kernel mixtures are estimated from data in a list.
    "KernelMixtureDistribution" if !args.is_empty() && !is_list(&args[0]) => {
      return {
        crate::emit_message(&crate::syntax::format_message_with_expr(
          "KernelMixtureDistribution::invldgd: The input data ",
          &unevaluated(name, &args[..1]),
          " should be a vector, a matrix or a valid TemporalData object.",
        ));
        Some(Ok(call()))
      };
    }
    // A choice is made among the elements of a list.
    "RandomChoice"
      if !args.is_empty()
        && (crate::functions::predicate_ast::is_numeric_q(&args[0])
          || matches!(&args[0], Expr::Identifier(_))
          // (A span names its integers.)
          || matches!(&args[0], Expr::FunctionCall { name, .. } if name != "Span")) =>
    {
      return {
        crate::emit_message(&crate::syntax::format_message_with_expr(
          "RandomChoice::lrwl: The items for choice ",
          &args[0],
          " should be a nonempty list or a rule weights -> choices.",
        ));
        Some(Ok(call()))
      };
    }
    // Categorical probabilities are an array of weights.
    "CategoricalDistribution"
      if args.len() == 2
        && is_list(&args[0])
        && (crate::functions::predicate_ast::is_numeric_q(&args[1])
          || matches!(&args[1], Expr::Identifier(_) | Expr::String(_))) =>
    {
      return {
        crate::emit_message(
          "CategoricalDistribution::mlwrgcatweight: Invalid probability \
           specification. Probabilities should be an array of non-negative \
           numeric values.",
        );
        Some(Ok(call()))
      };
    }
    // A call that builds no region is named; a symbol may stand for one.
    "TransformedRegion"
      if args.len() == 2
        && matches!(&args[0], Expr::FunctionCall { name, .. }
          if !matches!(name.as_str(), "FullRegion" | "EmptyRegion" | "Entity"))
        && !crate::evaluator::dispatch::complex_and_special::is_region_head(
          &args[0],
        ) =>
    {
      return {
        crate::emit_message(&crate::syntax::format_message_with_expr(
          "TransformedRegion::reg: ",
          &args[0],
          " is not a correctly specified region.",
        ));
        Some(Ok(call()))
      };
    }
    // The vertices (and a second set of them) come in lists.
    "RelationGraph"
      if args.len() >= 2
        && let Some(pos) = args[1..]
          .iter()
          .take_while(|a| !matches!(a, Expr::Rule { .. } | Expr::RuleDelayed { .. }))
          .position(|a| !is_list(a)) =>
    {
      return {
        crate::emit_message(&crate::syntax::format_message_with_expr(
          &format!("RelationGraph::list: List expected at position {} in ", pos + 2),
          &call(),
          ".",
        ));
        Some(Ok(call()))
      };
    }
    // A dataset is a list, an association or rules.
    "GeoRegionValuePlot"
      if !args.is_empty()
        && matches!(&args[0], Expr::FunctionCall { .. })
        && !crate::functions::list_helpers_ast::sorting::is_atomic_arg(&args[0]) =>
    {
      return {
        crate::emit_message(&crate::syntax::format_message_with_expr(
          "GeoRegionValuePlot::ldata: ",
          &args[0],
          " is not a valid dataset or list of datasets.",
        ));
        Some(Ok(call()))
      };
    }
    // The samples are two or more lists of at least two values each.
    "VarianceEquivalenceTest"
      if !args.is_empty()
        && !matches!(&args[0], Expr::List(samples) if samples.len() >= 2
          && samples.iter().all(|s| matches!(s, Expr::List(v) if v.len() >= 2))) =>
    {
      return {
        crate::emit_message(&crate::syntax::format_message_with_expr(
          "VarianceEquivalenceTest::vctnlnk: The argument ",
          &args[0],
          " at position 1 should be a list containing two or more vectors \
           of real numbers with length no less than 2.",
        ));
        Some(Ok(call()))
      };
    }
    // Numbers and patterns are no shapes to transform into each other.
    "FindGeometricTransform"
      if args.len() >= 2
        && args[..2].iter().any(|a| {
          crate::functions::predicate_ast::is_numeric_q(a)
            || matches!(
              a,
              Expr::Pattern { .. } | Expr::String(_) | Expr::Identifier(_)
            )
        }) =>
    {
      return {
        crate::emit_message(&crate::syntax::format_message_pieces(&[
          MessagePiece::Text("FindGeometricTransform::input: ".to_string()),
          MessagePiece::Expr(&args[0]),
          MessagePiece::Text(" and ".to_string()),
          MessagePiece::Expr(&args[1]),
          MessagePiece::Text(
            " should be images, polygons, lines, points, BSplineCurves, \
             BezierCurves or commensurate point sets of at least dimension 2."
              .to_string(),
          ),
        ]));
        Some(Ok(call()))
      };
    }
    // A granularity is a known unit name.
    "TimeObject"
      if args.len() >= 2
        && (matches!(&args[1], Expr::Identifier(n) if n != "Automatic")
          || matches!(&args[1], Expr::Real(_))
          || matches!(&args[1], Expr::String(s) if !matches!(
            s.as_str(),
            "Hour" | "Minute" | "Second" | "Instant"
          ))) =>
    {
      return {
        crate::emit_message(&crate::syntax::format_message_with_expr(
          "TimeObject::notgran: ",
          &args[1],
          " is not a valid time object granularity specification.",
        ));
        Some(Ok(call()))
      };
    }
    // A nonempty rectangular matrix is decomposed (checked before the
    // argument count).
    "RankDecomposition"
      if !args.is_empty()
        && !matches!(&args[0], Expr::List(rows) if !rows.is_empty()
          && rows.iter().all(|r| matches!(r, Expr::List(c)
            if !c.is_empty() && c.len() == match &rows[0] {
              Expr::List(c0) => c0.len(),
              _ => 0,
            }))) =>
    {
      return {
        crate::emit_message(&crate::syntax::format_message_pieces(&[
          MessagePiece::Text("RankDecomposition::matrix: Argument ".to_string()),
          MessagePiece::Expr(&args[0]),
          MessagePiece::Text(
            " at position 1 is not a nonempty rectangular matrix.".to_string(),
          ),
        ]));
        Some(Ok(call()))
      };
    }
    // The neighbor count is no call of another head.
    "NearestNeighborGraph"
      if args.len() >= 2
        && is_list(&args[0])
        && matches!(&args[1], Expr::FunctionCall { .. })
        && !crate::functions::list_helpers_ast::sorting::is_atomic_arg(&args[1]) =>
    {
      return {
        crate::emit_message(&crate::syntax::format_message_pieces(&[
          MessagePiece::Text("NearestNeighborGraph::inv: The argument ".to_string()),
          MessagePiece::Expr(&args[1]),
          MessagePiece::Text(" in ".to_string()),
          MessagePiece::Expr(&call()),
          MessagePiece::Text(" is not a valid specification.".to_string()),
        ]));
        Some(Ok(call()))
      };
    }
    // The points come in a list.
    "NearestNeighborGraph"
      if !args.is_empty()
        && matches!(&args[0], Expr::FunctionCall { .. })
        && !crate::functions::list_helpers_ast::sorting::is_atomic_arg(&args[0]) =>
    {
      return {
        crate::emit_message(&crate::syntax::format_message_with_expr(
          "NearestNeighborGraph::list: List expected at position 1 in ",
          &call(),
          ".",
        ));
        Some(Ok(call()))
      };
    }
    // Only a name, a rule between names or a list of them names a
    // coordinate transformation.
    "CoordinateTransformData"
      if !args.is_empty()
        && !matches!(
          &args[0],
          Expr::String(_)
            | Expr::Rule { .. }
            | Expr::RuleDelayed { .. }
            | Expr::List(_)
        )
        && !matches!(&args[0], Expr::FunctionCall { name, .. }
          if name == "Entity" || name == "EntityClass") =>
    {
      return {
        crate::emit_message(&crate::syntax::format_message_with_expr(
          "CoordinateTransformData::notent: ",
          &args[0],
          " is not a known entity, class or tag for CoordinateTransformData. \
           Use CoordinateTransformData[] for a list of entities.",
        ));
        Some(Ok(call()))
      };
    }
    // Samples come in a list.
    "ListPlay" if !args.is_empty() && !is_list(&args[0]) => {
      return {
        crate::emit_message(
          "ListPlay::lsamps: The first argument to ListPlay must be a list \
           of samples or a list of lists of samples.",
        );
        Some(Ok(call()))
      };
    }
    // Ragged data is neither a vector nor a matrix.
    "HistogramList"
      if !args.is_empty()
        && matches!(&args[0], Expr::List(rows)
          if rows.iter().any(|r| matches!(r, Expr::List(_)))
            && !rows.iter().all(|r| matches!((r, &rows[0]),
              (Expr::List(a), Expr::List(b)) if a.len() == b.len()))) =>
    {
      return {
        crate::emit_message(
          "HistogramList::vectmat: The first argument is expected to be a \
           vector or matrix.",
        );
        Some(Ok(call()))
      };
    }
    // A categorical domain is a list of its categories.
    "CategoricalDistribution" if args.len() == 1 && !is_list(&args[0]) => {
      return {
        crate::emit_message(&crate::syntax::format_message_with_expr(
          "CategoricalDistribution::mlwrgdomain: Invalid domain definition ",
          &args[0],
          ". Domain for a categorical variable should be a list of elements. \
           Domain for a categorical  vector should be a list of lists of \
           elements.",
        ));
        Some(Ok(call()))
      };
    }
    // The dimensions of a centered array are positive integers.
    "CenterArray"
      if (1..=3).contains(&args.len())
        && let dims = &args[usize::from(args.len() > 1)]
        && !matches!(dims, Expr::Integer(n) if *n > 0)
        && !is_list(dims)
        && !matches!(dims, Expr::Identifier(s) if s == "Inherited") =>
    {
      return {
        crate::emit_message(&crate::syntax::format_message_with_expr(
          "CenterArray::adimsp: The specified array dimension ",
          dims,
          " should be a positive machine integer, Inherited or a list of such \
           elements.",
        ));
        Some(Ok(call()))
      };
    }
    // Line breaks go into strings.
    "InsertLinebreaks"
      if !args.is_empty() && !is_string(&args[0]) && !strings(&args[0]) =>
    {
      return {
        crate::emit_message(&crate::syntax::format_message_with_expr(
          "InsertLinebreaks::strse: A string or list of strings is expected \
           at position 1 in ",
          &call(),
          ".",
        ));
        Some(Ok(call()))
      };
    }
    // A formula is looked up by its name.
    "FormulaLookup" if !args.is_empty() && !is_string(&args[0]) => {
      return {
        crate::emit_message(&crate::syntax::format_message_with_expr(
          "FormulaLookup::notent: ",
          &args[0],
          " is not a known entity, class or tag for FormulaLookup. Use \
           FormulaLookup[] for a list of entities.",
        ));
        Some(Ok(call()))
      };
    }
    // Clustering needs data in a list, whatever else is given.
    "ClusteringComponents" if !args.is_empty() && !is_list(&args[0]) => {
      return {
        crate::emit_message(
          "ClusteringComponents::nosup: This type of data is not supported.",
        );
        Some(Ok(call()))
      };
    }
    // A permutation list is a list of integers.
    "PermutationList" if !args.is_empty() => {
      if matches!(&args[0], Expr::List(items)
        if items.iter().all(|e| matches!(e, Expr::Integer(_))))
        || matches!(&args[0], Expr::FunctionCall { name, .. } if name == "Cycles")
      {
        None
      } else {
        return {
          crate::emit_message(&crate::syntax::format_message_with_expr(
            "PermutationList::perm: ",
            &args[0],
            " is not a valid permutation.",
          ));
          Some(Ok(call()))
        };
      }
    }
    "AudioPitchShift" if args.len() == 2 => {
      if matches!(&args[0], Expr::FunctionCall { name, .. } if name == "Audio")
      {
        None
      } else {
        return {
          crate::emit_message(&crate::syntax::format_message_with_expr(
            "AudioPitchShift::audio: Expecting an audio object instead of ",
            &args[0],
            ".",
          ));
          Some(Ok(call()))
        };
      }
    }
    "SequenceCount" if args.len() == 2 && !is_list(&args[0]) => {
      return {
        crate::emit_message(&crate::syntax::format_message_with_expr(
          "SequenceCount::list: List expected at position 1 in ",
          &call(),
          ".",
        ));
        Some(Ok(call()))
      };
    }
    // With a level, the subject must be a tree.
    "TreeDepth"
      if args.len() == 2
        && !matches!(&args[0], Expr::FunctionCall { name, .. } if name == "Tree") =>
    {
      return {
        crate::emit_message(&crate::syntax::format_message_with_expr(
          "TreeDepth::tree: Tree expected at position 1 in ",
          &call(),
          ".",
        ));
        Some(Ok(call()))
      };
    }
    // Positions are an index, a list of them, a span or All.
    "SubsetMap"
      if args.len() == 3
        && !matches!(&args[2], Expr::List(_))
        && !matches!(&args[2], Expr::Identifier(s) if s == "All")
        && !matches!(&args[2], Expr::FunctionCall { name, .. } if name == "Span")
        || args.len() == 3
          && matches!(&args[2], Expr::List(_))
          && matches!(&args[1], Expr::Integer(_) | Expr::FunctionCall { .. })
          && !matches!(&args[1], Expr::FunctionCall { name, .. }
            if name != "Span")
        || args.len() == 3
          && matches!(&args[1], Expr::List(_))
          && matches!(&args[2], Expr::List(positions) if positions.iter().any(
            |p| !matches!(p, Expr::Integer(_))
              && !matches!((p, &args[1]), (Expr::List(place), Expr::List(items))
                if place.iter().enumerate().all(|(level, i)| match i {
                  Expr::Integer(i) if level == 0 => {
                    i.unsigned_abs() <= items.len() as u128
                  }
                  Expr::Real(_) => false,
                  _ => true,
                }))
              && !matches!(p, Expr::Identifier(s) if s == "All")
              && !matches!(p, Expr::FunctionCall { name, .. }
                if name == "Span" || name == "Key"),
          )) =>
    {
      return {
        crate::emit_message(&crate::syntax::format_message_pieces(&[
          MessagePiece::Text("SubsetMap::psl1: Position specification ".into()),
          MessagePiece::Expr(&args[2]),
          MessagePiece::Text(" in ".into()),
          MessagePiece::Expr(&call()),
          MessagePiece::Text(" is not applicable.".into()),
        ]));
        Some(Ok(call()))
      };
    }
    // A matrix, or a matrix and a vector.
    "AffineTransform"
      if args.len() == 1
        && !matches!(&args[0], Expr::List(items)
          if matches!(items.first(), Some(Expr::List(_)))) =>
    {
      return {
        crate::emit_message(&crate::syntax::format_message_with_expr(
          "AffineTransform::inpf: ",
          &args[0],
          " is not a matrix or a list containing a matrix and a vector.",
        ));
        Some(Ok(call()))
      };
    }
    // With a matrix, the second argument is a count.
    "Adjugate"
      if args.len() == 2
        && is_list(&args[0])
        && !matches!(&args[1], Expr::Integer(n) if *n >= 0 && i64::try_from(*n).is_ok()) =>
    {
      return {
        crate::emit_message(&crate::syntax::format_message_with_expr(
          "Adjugate::intnm: Non-negative machine-sized integer expected at \
           position 2 in ",
          &call(),
          ".",
        ));
        Some(Ok(call()))
      };
    }
    // The initial condition (checked first) is a nonempty array or a
    // string; a rule is a number, a list {n, k, size} or a list of rules.
    // Without an initial condition nothing is checked.
    // (An empty initial condition is reported after the rule.)
    "SubstitutionSystem" if args.len() >= 2 => {
      let initd = || {
        crate::emit_message(&crate::syntax::format_message_with_expr(
          "SubstitutionSystem::initd: The initial condition specification ",
          &args[1],
          " should be a nonempty array whose elements are non-negative \
           integers.",
        ));
        Some(Ok(call()))
      };
      if !matches!(&args[1], Expr::String(_) | Expr::List(_)) {
        return initd();
      }
      let a = &args[0];
      let valid = match a {
        Expr::Integer(n) => *n >= 0,
        Expr::List(items) => {
          items
            .iter()
            .all(|r| matches!(r, Expr::Rule { .. } | Expr::RuleDelayed { .. }))
            || (items.len() == 3 && matches!(items[0], Expr::Integer(_)))
        }
        _ => false,
      };
      if valid && matches!(&args[1], Expr::List(items) if items.is_empty()) {
        return initd();
      }
      (!valid).then(|| a.clone())
    }
    // The level is a non-negative machine integer.
    "AnyMatch" | "AllMatch" | "NoneMatch" if args.len() == 3 => {
      let a = &args[2];
      (!matches!(a, Expr::Integer(n) if *n >= 0 && i64::try_from(*n).is_ok()))
        .then(|| a.clone())
    }
    // The number of points is a non-negative real.
    "CirclePoints" if !args.is_empty() => {
      let a = &args[args.len() - 1];
      let nonneg = matches!(
        crate::evaluator::evaluate_function_call_ast("NonNegative", std::slice::from_ref(a)),
        Ok(Expr::Identifier(ref t)) if t == "True"
      );
      (crate::functions::predicate_ast::is_numeric_q(a) && !nonneg)
        .then(|| a.clone())
    }
    "CoordinateTransform" if args.len() == 2 => {
      let a = &args[1];
      (crate::functions::list_helpers_ast::sorting::is_atomic_arg(a)
        || matches!(a, Expr::Identifier(_)))
      .then(|| a.clone())
    }
    // A group is a natural number (a symmetric group), a group object or
    // a list of generators.
    "RandomPermutation" if !args.is_empty() => {
      let a = &args[0];
      let valid = matches!(a, Expr::Integer(n) if *n >= 0)
        || matches!(a, Expr::BigInteger(_) | Expr::List(_))
        || matches!(a, Expr::FunctionCall { name, .. } if name.contains("Group"));
      (!valid).then(|| a.clone())
    }
    // An alphabet is named by a string or an entity.
    "Alphabet" if args.len() == 1 || args.len() == 2 => {
      let a = &args[0];
      (!is_string(a)
        && !matches!(a, Expr::FunctionCall { name, .. } if name == "Entity"))
      .then(|| a.clone())
    }
    "WienerFilter" if args.len() == 3 => {
      let a = &args[2];
      let valid = matches!(a, Expr::Identifier(s) if s == "Automatic")
        || (real_number(a)
          && matches!(
            crate::evaluator::evaluate_function_call_ast("NonNegative", std::slice::from_ref(a)),
            Ok(Expr::Identifier(ref t)) if t == "True"
          ));
      (!valid).then(|| a.clone())
    }
    "AudioMeasurements" if !args.is_empty() => {
      let audio = |e: &Expr| {
        matches!(e, Expr::FunctionCall { name, .. }
          if matches!(name.as_str(), "Audio" | "Sound" | "SampledSoundList"
            | "SampledSoundFunction"))
      };
      let a = &args[0];
      (!audio(a)
        && !matches!(a, Expr::List(items)
        if !items.is_empty() && items.iter().all(audio)))
      .then(|| a.clone())
    }
    // A data type is a string (a rule is an option), checked before the
    // data: an array, a resource string or a sound.
    "Audio" if !args.is_empty() => {
      let bad_type = args.get(1).filter(|a| {
        !is_string(a)
          && !matches!(a, Expr::Rule { pattern, .. } | Expr::RuleDelayed { pattern, .. }
            if matches!(pattern.as_ref(), Expr::Identifier(_) | Expr::String(_)))
      });
      let a = &args[0];
      let bad_data = matches!(a, Expr::Identifier(_))
        || matches!(a, Expr::FunctionCall { name, .. }
          if !matches!(name.as_str(), "Audio" | "Sound" | "Video" | "VideoStream"
            | "SampledSoundList" | "SampledSoundFunction" | "File" | "URL"
            | "SparseArray" | "NumericArray" | "ByteArray"));
      bad_type.or(bad_data.then_some(a)).cloned()
    }
    // (GroupElements with a list of indices does not look.)
    "GroupOrbits" | "GroupElements" | "CayleyGraph"
      if !args.is_empty() && (name == "GroupOrbits" || args.len() == 1) =>
    {
      let a = &args[0];
      (!matches!(a, Expr::FunctionCall { name, .. } if name.contains("Group")))
        .then(|| a.clone())
    }
    "RootApproximant" if !args.is_empty() => {
      let a = &args[0];
      (!crate::functions::predicate_ast::is_numeric_q(a)
        && !matches!(a, Expr::List(_)))
      .then(|| a.clone())
    }
    // Anything RegionQ does not take is no region here, a list of points
    // included.
    "RegionNearest" if !args.is_empty() => {
      let a = &args[0];
      (!matches!(
        crate::evaluator::evaluate_function_call_ast("RegionQ", std::slice::from_ref(a)),
        Ok(Expr::Identifier(ref t)) if t == "True"
      ))
      .then(|| a.clone())
    }
    "ConvexHullMesh" | "DelaunayMesh" if !args.is_empty() => {
      let a = &args[0];
      (!matches!(a, Expr::List(items) if !items.is_empty() && items.iter().all(is_list)))
        .then(|| a.clone())
    }
    "FourierMatrix" if args.len() == 1 => {
      let a = &args[0];
      (!matches!(a, Expr::Integer(n) if *n > 0)).then(|| a.clone())
    }
    "PowerModList" if args.len() == 3 => {
      let a = &args[0];
      (!matches!(a, Expr::Integer(_) | Expr::BigInteger(_))).then(|| a.clone())
    }
    // An absolute time is a real number of seconds.
    "FromAbsoluteTime" if args.len() == 1 => {
      let a = &args[0];
      (!real_number(a)
        && (!crate::functions::predicate_ast::is_numeric_q(a)
          || crate::functions::math_ast::try_eval_to_f64(a).is_none()))
      .then(|| a.clone())
    }
    "FunctionDomain" if args.len() == 3 => {
      let a = &args[2];
      (!matches!(a, Expr::Identifier(s) if s == "Reals" || s == "Complexes"))
        .then(|| a.clone())
    }
    "Spectrogram" if !args.is_empty() => {
      let a = &args[0];
      (!matches!(a, Expr::List(_))
        && !matches!(a, Expr::FunctionCall { name, .. }
          if matches!(name.as_str(), "Audio" | "Sound" | "SampledSoundList"
            | "SparseArray" | "TimeSeries")))
      .then(|| a.clone())
    }
    "DeleteSmallComponents" if !args.is_empty() => {
      let a = &args[0];
      (!matches!(a, Expr::List(_) | Expr::Image { .. })
        && !matches!(a, Expr::FunctionCall { name, .. }
          if matches!(name.as_str(), "Image" | "Image3D" | "SparseArray")))
      .then(|| a.clone())
    }
    // Rectangular data or rules all of one rank.
    "SymmetrizedArray" if !args.is_empty() => {
      let a = &args[0];
      let ragged = matches!(a, Expr::List(items)
        if items.iter().any(is_list)
          && !items.iter().all(|i| matches!((i, &items[0]),
            (Expr::List(x), Expr::List(y)) if x.len() == y.len())));
      ragged.then(|| a.clone())
    }
    // A radius is a real number or a nonempty list of them, alone or first
    // in {r, sigma}.
    "GaussianMatrix" if !args.is_empty() => {
      let real = |e: &Expr| {
        crate::functions::predicate_ast::is_numeric_q(e)
          && crate::functions::math_ast::try_eval_to_f64(e).is_some()
      };
      let radius = |e: &Expr| {
        real(e)
          || matches!(e, Expr::List(items)
            if !items.is_empty() && items.iter().all(real))
      };
      match &args[0] {
        Expr::List(items) if items.is_empty() => None,
        // One radius for each of up to three dimensions.
        Expr::List(items) if items.len() > 3 && items.iter().all(real) => {
          return {
            crate::emit_message(&crate::syntax::format_message_with_expr(
              "GaussianMatrix::arg1: The first argument ",
              &args[0],
              " should be a single non-complex radius, or a list of one to \
               three items.",
            ));
            Some(Ok(call()))
          };
        }
        Expr::List(items) if items.iter().all(real) => None,
        Expr::List(items) => (!radius(&items[0])).then(|| items[0].clone()),
        a => (!real(a)).then(|| a.clone()),
      }
    }
    // A number is no data set.
    "QuartileDeviation" if !args.is_empty() => {
      let a = &args[0];
      (!matches!(a, Expr::List(_))
        && crate::functions::predicate_ast::is_numeric_q(a))
      .then(|| a.clone())
    }
    // Mesh coordinates are a nonempty list of real points of one dimension.
    "MeshRegion" | "BoundaryMeshRegion" if args.len() >= 2 => {
      let real = |e: &Expr| {
        crate::functions::predicate_ast::is_numeric_q(e)
          && crate::functions::math_ast::try_eval_to_f64(e).is_some()
      };
      let ok = match &args[0] {
        Expr::List(points) if !points.is_empty() => match &points[0] {
          Expr::List(first) => points.iter().all(|p| {
            matches!(p, Expr::List(c) if c.len() == first.len() && c.iter().all(real))
          }),
          _ => points.iter().all(real),
        },
        _ => false,
      };
      (!ok).then(|| args[0].clone())
    }
    "GroupGenerators" | "GroupOrder" if args.len() == 1 => {
      (!matches!(&args[0], Expr::FunctionCall { name, .. }
        if name.contains("Group")))
      .then(|| args[0].clone())
    }
    "MoleculePlot3D" | "MoleculePlot" if !args.is_empty() => {
      (!matches!(&args[0], Expr::String(_) | Expr::List(_))
        && !matches!(&args[0], Expr::FunctionCall { name, .. }
          if name == "Molecule"))
      .then(|| args[0].clone())
    }
    "DateSelect" if args.len() >= 2 => (!matches!(&args[0], Expr::List(_))
      && !matches!(&args[0], Expr::FunctionCall { name, .. }
          if matches!(name.as_str(), "DateInterval" | "TimeSeries"
            | "EventSeries" | "TemporalData")))
    .then(|| args[0].clone()),
    // A number or string is no matrix (a symbol may still become one).
    "SingularValueList" if !args.is_empty() => matches!(
      &args[0],
      Expr::Integer(_) | Expr::Real(_) | Expr::BigInteger(_) | Expr::String(_)
    )
    .then(|| args[0].clone()),
    "FindLinearRecurrence" if !args.is_empty() => {
      (!matches!(&args[0], Expr::List(items) if !items.is_empty()))
        .then(|| args[0].clone())
    }
    // A padding is an integer, a pair of them or a list of pairs.
    // (What is no array to pad is reported before the amount.)
    "ArrayPad"
      if args.len() >= 2
        && (matches!(&args[0], Expr::List(_))
          || crate::functions::list_helpers_ast::is_sparse_array_object(
            &args[0],
          )) =>
    {
      let int = |e: &Expr| matches!(e, Expr::Integer(_));
      let pair = |e: &Expr| {
        matches!(e, Expr::List(p)
          if (1..=2).contains(&p.len()) && p.iter().all(int))
      };
      let ok = match &args[1] {
        Expr::Integer(_) => true,
        Expr::List(items) => items.iter().all(int) || items.iter().all(pair),
        _ => false,
      };
      (!ok).then(|| args[1].clone())
    }
    "SetAlphaChannel" if !args.is_empty() => {
      let ok = matches!(&args[0], Expr::Image { .. } | Expr::Graphics { .. })
        || matches!(&args[0], Expr::FunctionCall { name, .. }
          if matches!(name.as_str(), "Image" | "Image3D" | "Graphics"
            | "Graphics3D" | "Video" | "RGBColor" | "GrayLevel" | "Hue"
            | "CMYKColor" | "XYZColor" | "LABColor" | "LCHColor"
            | "LUVColor"));
      (!ok).then(|| args[0].clone())
    }
    // (A call of an undefined function draws nothing either.)
    "DiscretizeGraphics" if !args.is_empty() => (matches!(
      &args[0],
      Expr::Identifier(_)
        | Expr::Integer(_)
        | Expr::Real(_)
        | Expr::String(_)
        | Expr::Rule { .. }
        | Expr::RuleDelayed { .. }
    ) || matches!(&args[0], Expr::FunctionCall { name, .. }
        if !crate::evaluator::functions::is_builtin_symbol(name)))
    .then(|| args[0].clone()),
    "RandomDate" if args.len() == 1 => {
      let a = &args[0];
      (matches!(a, Expr::String(_))
        || matches!(a, Expr::Identifier(n)
        if !matches!(n.as_str(), "Today" | "Now" | "Yesterday" | "Tomorrow"))
        || matches!(a, Expr::FunctionCall { name, .. }
          if !matches!(name.as_str(), "DateObject" | "DateInterval"
            | "Quantity" | "Interval")))
      .then(|| a.clone())
    }
    "SyntaxQ" if !args.is_empty() => {
      (!matches!(&args[0], Expr::String(_))).then(|| args[0].clone())
    }
    // Music objects are the `Music…` heads (MusicNote, MusicScore, …).
    "MusicPlot" if !args.is_empty() => {
      (!matches!(&args[0], Expr::FunctionCall { name, .. }
        if name.starts_with("Music") || name == "Sound"))
      .then(|| args[0].clone())
    }
    // A symbol may still be a positive integer.
    "WheelGraph" if args.len() == 1 => {
      (!matches!(&args[0], Expr::Integer(n) if *n > 0)
        && !matches!(&args[0], Expr::Identifier(_)))
      .then(|| args[0].clone())
    }
    "ComposeSeries" if args.len() >= 2 => {
      args
        .iter()
        .find(|a| {
          !matches!(a, Expr::FunctionCall { name, .. }
            if name == "SeriesData")
        })
        .cloned()
    }
    // ScalingTransform[s, v, p] scales by s along the vector v.
    "ScalingTransform" if args.len() == 3 => {
      (!matches!(&args[1], Expr::List(_))).then(|| args[1].clone())
    }
    "Tr" if args.len() == 3 => {
      (!matches!(&args[2], Expr::Integer(n) if *n >= 0)
        && !matches!(&args[2], Expr::Identifier(s) if s == "Infinity"))
      .then(|| args[2].clone())
    }
    // Atoms, symbols and calls are neither a vector nor a matrix.
    "MovingAverage" if !args.is_empty() => {
      (!matches!(&args[0], Expr::List(_))
        && !matches!(&args[0], Expr::FunctionCall { name, .. }
          if matches!(name.as_str(), "SparseArray" | "TimeSeries"
            | "TemporalData" | "QuantityArray" | "EventSeries"
            | "StructuredArray")))
      .then(|| args[0].clone())
    }
    // A filter is specified by its order (a number) or a list; a string or
    // a symbol is neither.
    "ButterworthFilterModel" if !args.is_empty() => {
      let spec = &args[0];
      let positive = |e: &Expr| {
        crate::functions::math_ast::try_eval_to_f64(e).is_some_and(|v| v > 0.0)
      };
      // A cutoff may be symbolic, but no string or negative number.
      let cutoff = |e: &Expr| {
        !is_string(e)
          && crate::functions::math_ast::try_eval_to_f64(e)
            .is_none_or(|v| v > 0.0)
      };
      let valid = match spec {
        Expr::List(parts) => match parts.as_slice() {
          [order, frequency] => positive(order) && cutoff(frequency),
          [Expr::String(kind), order, frequency, ..] => {
            matches!(
              kind.as_str(),
              "Lowpass" | "Highpass" | "Bandpass" | "Bandstop"
            ) && (positive(order) || is_list(order))
              && cutoff(frequency)
          }
          _ => false,
        },
        order => positive(order),
      };
      (!valid).then(|| spec.clone())
    }
    "StreamPosition" if args.len() == 1 => {
      (!matches!(&args[0], Expr::String(_))
        && !matches!(&args[0], Expr::FunctionCall { name, .. }
          if matches!(name.as_str(), "InputStream" | "OutputStream" | "SocketObject")))
      .then(|| args[0].clone())
    }
    // A graph distribution or a vertex and edge count.
    "RandomGraph" if !args.is_empty() => {
      (!matches!(&args[0], Expr::List(_) | Expr::FunctionCall { .. })
        || crate::functions::predicate_ast::is_atomic_number(&args[0]))
      .then(|| args[0].clone())
    }
    "BitLength" if args.len() == 1 => {
      matches!(&args[0], Expr::Real(_) | Expr::BigFloat(..))
        .then(|| args[0].clone())
    }
    // An association is no array; other atoms are not rectangular.
    "MedianDeviation" if args.len() == 1 => {
      (matches!(&args[0], Expr::Association(_))
        || matches!(
          &args[0],
          Expr::Integer(_)
            | Expr::BigInteger(_)
            | Expr::Real(_)
            | Expr::BigFloat(..)
            | Expr::String(_)
        ))
      .then(|| args[0].clone())
    }
    // A lone non-list cannot pair with anything.
    "KendallTau" if args.len() == 1 => {
      (!matches!(&args[0], Expr::List(_))).then(|| args[0].clone())
    }
    "TriangulateMesh" if !args.is_empty() => matches!(
      &args[0],
      Expr::Integer(_)
        | Expr::BigInteger(_)
        | Expr::Real(_)
        | Expr::BigFloat(..)
        | Expr::String(_)
        | Expr::List(_)
    )
    .then(|| args[0].clone()),
    // Inactivate[expr, patt] inactivates the heads patt matches: a symbol
    // or a pattern for one.
    "Inactivate" if args.len() == 2 => {
      let ok = match &args[1] {
        Expr::Identifier(_) | Expr::Constant(_) | Expr::Pattern { .. } => true,
        // An option (`Heads -> True`).
        Expr::Rule { .. } | Expr::RuleDelayed { .. } => true,
        Expr::FunctionCall { name, args }
          if name == "Alternatives"
            && args.iter().any(|a| {
              matches!(
                a,
                Expr::Integer(_) | Expr::Real(_) | Expr::String(_)
              )
            }) =>
        {
          false
        }
        Expr::FunctionCall { name, .. } => matches!(
          name.as_str(),
          "Alternatives"
            | "Except"
            | "Pattern"
            | "Blank"
            | "BlankSequence"
            | "BlankNullSequence"
            | "PatternTest"
            | "Condition"
            | "HoldPattern"
            | "Verbatim"
            | "Optional"
            | "Repeated"
            | "RepeatedNull"
        ),
        _ => false,
      };
      (!ok).then(|| args[1].clone())
    }
    "CoordinateBounds" | "CoordinateBoundingBox" if !args.is_empty() => {
      let a = &args[0];
      (!matches!(a, Expr::List(_))
        && !matches!(a, Expr::FunctionCall { name, .. }
          if matches!(name.as_str(), "SparseArray" | "StructuredArray"
            | "SymmetrizedArray" | "QuantityArray" | "NumericArray")))
      .then(|| a.clone())
    }
    // A sequence is a list or a pattern for one.
    "SequencePosition"
      if args.len() >= 2 && matches!(&args[0], Expr::List(_)) =>
    {
      let p = &args[1];
      (matches!(p, Expr::Identifier(_) | Expr::String(_)
        | Expr::Integer(_) | Expr::Real(_))
        || matches!(p, Expr::FunctionCall { name, .. }
          if !matches!(name.as_str(), "Alternatives" | "Pattern" | "Blank"
            | "BlankSequence" | "BlankNullSequence" | "PatternTest"
            | "Condition" | "Except" | "Repeated" | "RepeatedNull"
            | "Optional" | "HoldPattern" | "Verbatim" | "OrderlessPatternSequence"
            | "PatternSequence" | "Longest" | "Shortest")))
      .then(|| p.clone())
    }
    "DiskMatrix" if args.len() == 2 => {
      let d = &args[1];
      let positive = |e: &Expr| matches!(e, Expr::Integer(n) if *n > 0);
      (!positive(d)
        && !matches!(d, Expr::List(items) if !items.is_empty() && items.iter().all(positive)))
      .then(|| d.clone())
    }
    "BiweightMidvariance" if !args.is_empty() => {
      let a = &args[0];
      let real = |e: &Expr| {
        crate::functions::predicate_ast::is_numeric_q(e)
          && crate::functions::math_ast::try_eval_to_f64(e).is_some()
      };
      // The tuning parameter is checked first: a positive number.
      if let Some(c) = args.get(1)
        && !(real(c)
          && crate::functions::math_ast::try_eval_to_f64(c)
            .is_some_and(|v| v > 0.0))
      {
        return {
          crate::emit_message(&crate::syntax::format_message_pieces(&[
            MessagePiece::Text(
              "BiweightMidvariance::posprm: Parameter ".to_string(),
            ),
            MessagePiece::Expr(c),
            MessagePiece::Text(" at position 2 in ".to_string()),
            MessagePiece::Expr(&call()),
            MessagePiece::Text(" is expected to be positive.".to_string()),
          ]));
          Some(Ok(call()))
        };
      }
      let vector = |e: &Expr| matches!(e, Expr::List(items) if !items.is_empty() && items.iter().all(real));
      (!vector(a)
        && !matches!(a, Expr::List(rows) if !rows.is_empty() && rows.iter().all(vector)))
      .then(|| a.clone())
    }
    "Periodogram" if !args.is_empty() => {
      let a = &args[0];
      (!matches!(a, Expr::List(_))
        && !matches!(a, Expr::FunctionCall { name, .. }
          if matches!(name.as_str(), "SampledSoundList" | "Audio" | "Sound"
            | "SparseArray" | "TimeSeries" | "TemporalData" | "NumericArray")))
      .then(|| a.clone())
    }
    "RandomSample" if !args.is_empty() => {
      let a = &args[0];
      (matches!(a, Expr::Identifier(_))
        || matches!(a, Expr::FunctionCall { name, .. }
          if !matches!(name.as_str(), "SparseArray" | "Association"
            | "Dataset" | "Tabular" | "NumericArray" | "ByteArray"
            | "Entity" | "EntityClass")))
      .then(|| a.clone())
    }
    // A symbol may stand for a matrix, but not True or False.
    "Permanent" if args.len() == 1 => {
      let a = &args[0];
      (matches!(a, Expr::Identifier(b) if b == "True" || b == "False")
        || matches!(a, Expr::String(_)))
      .then(|| a.clone())
    }
    "VectorGreater" | "VectorGreaterEqual" | "VectorLess"
    | "VectorLessEqual"
      if args.len() == 1 =>
    {
      let a = &args[0];
      // A call may stand for a vector; an atom or a rule may not. (A list
      // of one item has nothing to compare it with.)
      (!matches!(
        a,
        Expr::List(_) | Expr::Identifier(_) | Expr::FunctionCall { .. }
      ) || matches!(a, Expr::List(items) if items.len() == 1)
        || crate::functions::predicate_ast::is_numeric_q(a))
      .then(|| a.clone())
    }
    // A number or a string is no region.
    "RegionMember" if args.len() == 2 => {
      let a = &args[0];
      (is_string(a) || crate::functions::predicate_ast::is_numeric_q(a))
        .then(|| a.clone())
    }
    "RotationMatrix" if args.len() == 2 => {
      let axis = &args[1];
      let plane = matches!(axis, Expr::List(p)
        if p.len() == 2 && p.iter().any(is_list));
      (!plane && matches!(axis, Expr::List(v) if v.len() != 3))
        .then(|| axis.clone())
    }
    "SubsetCount" if args.len() == 3 => {
      let option = matches!(
        &args[2],
        Expr::Rule { .. } | Expr::RuleDelayed { .. } | Expr::List(_)
      );
      (!option).then(|| args[2].clone())
    }
    // The orientation comes first, then the data: an atom is no dataset.
    "Dendrogram" if !args.is_empty() => {
      let orientation = args.get(1).filter(|o| {
        !matches!(o, Expr::Identifier(s)
          if matches!(s.as_str(), "Top" | "Bottom" | "Left" | "Right"))
          && !is_option_arg(o)
      });
      orientation.cloned().or_else(|| {
        (crate::functions::list_helpers_ast::sorting::is_atomic_arg(&args[0])
          || matches!(&args[0], Expr::List(items) if items.len() < 2))
        .then(|| args[0].clone())
      })
    }
    "Inpaint" if args.len() == 2 => {
      let a = &args[0];
      (!matches!(a, Expr::List(_))
        && !matches!(a, Expr::FunctionCall { name, .. }
          if matches!(name.as_str(), "Image" | "Image3D" | "Video")))
      .then(|| a.clone())
    }
    // The day type comes first, then the dates: a symbol or a call other
    // than a date object is none.
    "DayRange" if args.len() >= 2 => {
      let day_type = args.get(2).filter(|t| {
        matches!(t, Expr::Identifier(s) if !matches!(s.as_str(),
          "All" | "Monday" | "Tuesday" | "Wednesday" | "Thursday" | "Friday"
          | "Saturday" | "Sunday"))
      });
      day_type.cloned().or_else(|| {
        args[..2]
          .iter()
          .find(|d| {
            matches!(d, Expr::Identifier(_))
              || matches!(d, Expr::FunctionCall { name, .. }
                if name != "DateObject")
          })
          .cloned()
      })
    }
    "Default" if !args.is_empty() => {
      let a = &args[0];
      (!matches!(a, Expr::Identifier(_) | Expr::String(_))).then(|| a.clone())
    }
    "Nearest" if !args.is_empty() => {
      let a = &args[0];
      (matches!(a, Expr::Identifier(_) | Expr::String(_))
        || crate::functions::predicate_ast::is_numeric_q(a)
        || matches!(a, Expr::FunctionCall { name, .. }
          if !matches!(name.as_str(), "SparseArray" | "NumericArray"
            | "Association" | "Rule" | "RuleDelayed" | "Image" | "Graph"
            | "Dataset" | "Tabular" | "GeoPosition" | "NearestFunction")))
      .then(|| a.clone())
    }
    "FromCoefficientRules" if args.len() == 2 => {
      let a = &args[0];
      let rule =
        |e: &Expr| matches!(e, Expr::Rule { .. } | Expr::RuleDelayed { .. });
      (!rule(a) && !matches!(a, Expr::List(items) if items.iter().all(rule)))
        .then(|| a.clone())
    }
    // Without a list of functions, the data are {design matrix, response}.
    "Fit" if args.len() < 3 => {
      let a = &args[0];
      (!matches!(a, Expr::List(items) if items.len() == 2
        && matches!(&items[0], Expr::List(_)) && matches!(&items[1], Expr::List(_))))
      .then(|| a.clone())
    }
    "AdjacencyGraph"
      if args
        .iter()
        .filter(|a| !matches!(a, Expr::Rule { .. } | Expr::RuleDelayed { .. }))
        .count()
        == 2 =>
    {
      let m = &args[1];
      (!matches!(m, Expr::List(_))
        && !matches!(m, Expr::FunctionCall { name, .. } if name == "SparseArray"))
      .then(|| m.clone())
    }
    "AudioAmplify" if !args.is_empty() => {
      let a = &args[0];
      (!matches!(a, Expr::FunctionCall { name, .. }
        if matches!(name.as_str(), "Audio" | "Sound" | "SampledSoundList"
          | "SampledSoundFunction")))
      .then(|| a.clone())
    }
    // A location (a position, an entity or a list of them) or a date, then
    // a date.
    "Sunrise" | "Sunset" | "SunPosition" | "MoonPosition"
      if !args.is_empty() && args.len() <= 2 =>
    {
      let numeric = |e: &Expr| {
        crate::functions::predicate_ast::is_numeric_q(e)
          && crate::functions::math_ast::try_eval_to_f64(e).is_some()
      };
      let point = |e: &Expr| matches!(e, Expr::List(c) if c.len() == 2 && c.iter().all(numeric));
      let date_call = |e: &Expr| {
        matches!(e, Expr::FunctionCall { name, .. }
          if name == "DateObject" || name == "TimeObject")
      };
      let place = |e: &Expr| {
        point(e)
          || matches!(e, Expr::FunctionCall { name, .. }
            if name.starts_with("Geo") || name == "Entity"
              || name == "Interpretation" || name == "Dated")
      };
      let a = &args[0];
      let location = place(a)
        || date_call(a)
        || matches!(a, Expr::List(items)
          if !items.is_empty() && items.iter().all(|i| place(i) || date_call(i)));
      if location {
        args.get(1).filter(|d| {
          !date_call(d)
            && !matches!(d, Expr::List(c)
              if !c.is_empty() && c.len() <= 6 && c.iter().all(numeric))
            && !matches!(d, Expr::Identifier(i)
              if matches!(i.as_str(), "Now" | "Today" | "Tomorrow" | "Yesterday"))
            && !matches!(d, Expr::Rule { .. } | Expr::RuleDelayed { .. })
            && !matches!(d, Expr::FunctionCall { name, .. }
              if name == "DateInterval" || name == "Dated")
        })
        .cloned()
      } else {
        Some(a.clone())
      }
    }
    // A series specification is {x, x0, n} or a rule; the function is a
    // variable.
    "AsymptoticSolve" if args.len() == 3 => {
      let spec = &args[2];
      let valid_spec = matches!(spec, Expr::List(items) if items.len() == 3)
        || matches!(spec, Expr::Rule { .. });
      if valid_spec {
        let y = &args[1];
        (crate::functions::predicate_ast::is_numeric_q(y)
          || matches!(y, Expr::String(_)))
        .then(|| y.clone())
      } else {
        Some(spec.clone())
      }
    }
    "RegionBounds" if args.len() == 2 => {
      let b = &args[1];
      (!matches!(b, Expr::String(s)
        if matches!(s.as_str(), "Minimal" | "Sufficient" | "Finite")))
      .then(|| b.clone())
    }
    "WordCount" if args.len() == 1 => {
      let a = &args[0];
      (!is_string(a) && !strings(a)).then(|| a.clone())
    }
    "CoplanarPoints" if !args.is_empty() => {
      let a = &args[0];
      (!is_list(a)).then(|| a.clone())
    }
    // An entity type is named by a string.
    "EntityClassList" if args.len() == 1 => {
      let a = &args[0];
      (!is_string(a)
        && !matches!(a, Expr::FunctionCall { name, .. }
          if matches!(name.as_str(), "EntityClass" | "Entity" | "EntityType")))
      .then(|| a.clone())
    }
    // The second argument of Refresh is None or an option.
    "Refresh" if args.len() == 2 => {
      let a = &args[1];
      (!matches!(a, Expr::Identifier(s) if s == "None")
        && !matches!(a, Expr::Rule { .. } | Expr::RuleDelayed { .. })
        && !matches!(a, Expr::List(items)
          if items.iter().all(|r| matches!(r, Expr::Rule { .. } | Expr::RuleDelayed { .. }))))
      .then(|| a.clone())
    }
    // A matrix is a rectangular list of lists (an empty or non-square one
    // is reported as no square matrix later).
    "LDLDecomposition" if !args.is_empty() => {
      let a = &args[0];
      let rectangular = matches!(a, Expr::List(rows) if !rows.is_empty()
        && rows.iter().all(|r| matches!((r, &rows[0]),
          (Expr::List(c), Expr::List(first)) if c.len() == first.len()
            && !c.iter().any(|e| matches!(e, Expr::List(_))))));
      (!rectangular
        && !matches!(a, Expr::FunctionCall { name, .. }
          if name == "SparseArray" || name == "StructuredArray"))
      .then(|| a.clone())
    }
    // Data are pairs: a flat list, rows of another width, or an atom are no
    // dataset.
    "DensityHistogram" if !args.is_empty() => {
      let a = &args[0];
      let valid = match a {
        Expr::List(rows) => {
          // Rows of numbers all of one width other than 2 are no pairs.
          let widths: Option<Vec<usize>> = rows
            .iter()
            .map(|r| match r {
              Expr::List(c) if !c.iter().any(is_list) => Some(c.len()),
              _ => None,
            })
            .collect();
          rows.iter().any(is_list)
            && !matches!(widths, Some(w)
              if w.iter().all(|&n| n == w[0]) && w[0] != 2)
        }
        // Data objects hold pairs; another call holds no data.
        Expr::FunctionCall { name, .. } => matches!(
          name.as_str(),
          "WeightedData"
            | "EventData"
            | "TimeSeries"
            | "TemporalData"
            | "SparseArray"
            | "QuantityArray"
        ),
        _ => false,
      };
      (!valid).then(|| a.clone())
    }
    // Wavelet data are a rectangular array of any depth, an image or a
    // sound.
    // (A malformed refinement, the third argument, is reported first.)
    "DiscreteWaveletTransform"
      if !args.is_empty()
        && args.get(2).is_none_or(|r| {
          matches!(r, Expr::Identifier(s) if s == "Automatic" || s == "Full")
            || matches!(r, Expr::Integer(n) if *n > 0)
            || matches!(r, Expr::Rule { .. } | Expr::RuleDelayed { .. })
        }) =>
    {
      fn rectangular(e: &Expr) -> bool {
        match e {
          Expr::List(items) => {
            if items.iter().all(|i| !matches!(i, Expr::List(_))) {
              return true;
            }
            let Some(Expr::List(first)) = items.first() else {
              return false;
            };
            items.iter().all(|i| {
              matches!(i, Expr::List(c) if c.len() == first.len())
                && rectangular(i)
            })
          }
          _ => true,
        }
      }
      let a = &args[0];
      let valid = match a {
        Expr::List(items) => !items.is_empty() && rectangular(a),
        Expr::Image { .. } => true,
        Expr::FunctionCall { name, .. } => matches!(
          name.as_str(),
          "Image"
            | "Image3D"
            | "Audio"
            | "Sound"
            | "SampledSoundList"
            | "SparseArray"
        ),
        _ => false,
      };
      (!valid).then(|| a.clone())
    }
    // A date string, or a list of them.
    "FromDateString" if !args.is_empty() => match &args[0] {
      Expr::String(_) => None,
      Expr::List(items) => items.iter().find(|i| !is_string(i)).cloned(),
      other => Some(other.clone()),
    },
    "HistogramDistribution" if !args.is_empty() => (!matches!(
      &args[0],
      Expr::List(_)
    ) && !matches!(&args[0], Expr::FunctionCall { name, .. }
      if matches!(name.as_str(), "TemporalData" | "TimeSeries" | "EventSeries")))
    .then(|| args[0].clone()),
    // An exact real number: `Pi`, `Sqrt[2]` and approximate numbers are
    // refused.
    "LiouvilleLambda" if args.len() == 1 => {
      let a = &args[0];
      (crate::functions::predicate_ast::is_numeric_q(a)
        && !matches!(a, Expr::Integer(_) | Expr::BigInteger(_))
        && !matches!(a, Expr::FunctionCall { name, .. }
          if name == "Rational" || name == "Complex")
        && crate::functions::math_ast::try_eval_to_f64(a).is_some())
      .then(|| a.clone())
    }
    "AudioJoin" if !args.is_empty() => {
      let audio =
        |e: &Expr| crate::functions::audio_ast::data::parse_audio(e).is_some();
      let ok = audio(&args[0])
        || matches!(&args[0], Expr::List(items) if !items.is_empty()
          && items.iter().all(|i| audio(i)
            || matches!(i, Expr::List(p) if p.len() == 2 && audio(&p[0]))));
      (!ok).then(|| args[0].clone())
    }
    // Options are rules.
    "SetSystemOptions" => args
      .iter()
      .find(|a| {
        !matches!(a, Expr::Rule { .. } | Expr::RuleDelayed { .. })
          && !matches!(a, Expr::List(items) if items.iter().all(|i|
            matches!(i, Expr::Rule { .. } | Expr::RuleDelayed { .. })))
      })
      .cloned(),
    "Cyclotomic" if args.len() == 2 => {
      (crate::functions::predicate_ast::is_numeric_q(&args[0])
        && !matches!(&args[0], Expr::Integer(_) | Expr::BigInteger(_)))
      .then(|| args[0].clone())
    }
    "GridGraph" if !args.is_empty() => {
      (!is_list(&args[0])).then(|| args[0].clone())
    }
    "PropertyList" if args.len() == 1 => matches!(
      &args[0],
      Expr::Identifier(_)
        | Expr::Integer(_)
        | Expr::BigInteger(_)
        | Expr::Real(_)
        | Expr::BigFloat(..)
    )
    .then(|| args[0].clone()),
    "TakeList" if !args.is_empty() => (!matches!(
      &args[0],
      Expr::List(_) | Expr::FunctionCall { .. } | Expr::Association(_)
    ))
    .then(|| args[0].clone()),
    "HypercubeGraph" if !args.is_empty() => {
      matches!(&args[0], Expr::List(_) | Expr::Real(_) | Expr::String(_))
        .then(|| args[0].clone())
    }
    "GaborFilter" if !args.is_empty() => matches!(
      &args[0],
      Expr::Identifier(_) | Expr::Integer(_) | Expr::Real(_) | Expr::String(_)
    )
    .then(|| args[0].clone()),
    // An alphabet is named by a string.
    "AlphabeticOrder" if args.len() == 1 => {
      (!matches!(&args[0], Expr::String(_) | Expr::List(_)))
        .then(|| args[0].clone())
    }
    // The two words compared are strings (or Null, which equals itself).
    "AlphabeticOrder"
      if args.len() >= 2
        && !args[..2]
          .iter()
          .all(|a| matches!(a, Expr::Identifier(s) if s == "Null"))
        && let Some(word) =
          args[..2].iter().find(|a| !matches!(a, Expr::String(_))) =>
    {
      return {
        crate::emit_message(&crate::syntax::format_message_with_expr(
          "AlphabeticOrder::nstr: The argument ",
          word,
          " is not a string.",
        ));
        Some(Ok(call()))
      };
    }
    "AlphabeticOrder" if args.len() == 3 => {
      (!matches!(&args[2], Expr::String(_) | Expr::List(_)))
        .then(|| args[2].clone())
    }
    // The kind is 1, 2, 3 or 4: any other number is reported.
    "EllipticTheta" | "EllipticThetaPrime"
      if args.len() >= 2
        && crate::functions::predicate_ast::is_numeric_q(&args[0])
        && !matches!(&args[0], Expr::Integer(n) if (1..=4).contains(n)) =>
    {
      Some(args[0].clone())
    }
    "RandomTime" if !args.is_empty() => {
      matches!(&args[0], Expr::Identifier(_) | Expr::Real(_) | Expr::String(_))
        .then(|| args[0].clone())
    }
    // A time zone is a number.
    "Date" if args.len() == 1 => {
      (!crate::functions::predicate_ast::is_numeric_q(&args[0]))
        .then(|| args[0].clone())
    }
    "PolynomialExtendedGCD" if args.len() == 2 => {
      crate::functions::polynomial_ast::common_variable(&args[0], &args[1])
        .is_none()
        .then(|| args[0].clone())
    }
    // Data is a list (or an association, a sparse array, a dataset).
    "DistanceMatrix" if !args.is_empty() => match &args[0] {
      Expr::Identifier(_) => Some(args[0].clone()),
      Expr::FunctionCall { name, .. }
        if !matches!(
          name.as_str(),
          "SparseArray" | "Dataset" | "Tabular" | "QuantityArray"
        ) =>
      {
        Some(args[0].clone())
      }
      _ => None,
    },
    // The condition is a Boolean combination of relations.
    // (A number among the variables is reported first; patterns leave the
    // call alone.)
    "ImplicitRegion"
      if args.len() == 2
        && !crate::evaluator::pattern_matching::contains_pattern(&args[1]) =>
    {
      let number_var = match &args[1] {
        Expr::List(vs) => vs.iter().find(|v| {
          matches!(
            v,
            Expr::Integer(_)
              | Expr::BigInteger(_)
              | Expr::Real(_)
              | Expr::BigFloat(..)
              | Expr::String(_)
          )
        }),
        _ => None,
      };
      number_var.cloned().or_else(|| {
        (!super::polynomial_functions::is_valid_constraint(&args[0]))
          .then(|| args[0].clone())
      })
    }
    // A string (or a list of them) is turned into bytes.
    "StringToByteArray" if !args.is_empty() => {
      (!matches!(&args[0], Expr::String(_) | Expr::List(_)))
        .then(|| args[0].clone())
    }
    // Vectors, matrices and tensors are lists.
    "Orthogonalize" if !args.is_empty() => (!is_list(&args[0])
      && !matches!(&args[0], Expr::FunctionCall { name, .. } if name == "SparseArray"))
    .then(|| args[0].clone()),
    "AudioIntervals" | "AudioLocalMeasurements" if !args.is_empty() => {
      crate::functions::audio_ast::data::parse_audio(&args[0])
        .is_none()
        .then(|| args[0].clone())
    }
    // An arity is a count or a list of counts.
    // An arity is a count or a list of positions.
    "Curry" if args.len() == 2 => (!matches!(&args[1], Expr::Integer(_))
      && !crate::functions::calculus_ast::is_infinity(&args[1])
      && !matches!(&args[1], Expr::List(items)
        if items.iter().all(|i| matches!(i, Expr::Integer(n) if *n > 0))))
    .then(|| args[1].clone()),
    // A root number is a single count.
    "Root"
      if args.len() == 2
        && !matches!(&args[1], Expr::Integer(_) | Expr::BigInteger(_)) =>
    {
      Some(args[1].clone())
    }
    // The filter is a pair of coefficient vectors or a transfer function.
    "RecurrenceFilter" if !args.is_empty() => (!is_list(&args[0])
      && !matches!(&args[0], Expr::FunctionCall { name, .. } if name == "TransferFunctionModel"))
    .then(|| args[0].clone()),
    // A number or a sparse array is no mesh region.
    "MeshPrimitives" if !args.is_empty() => (real_number(&args[0])
      || is_string(&args[0])
      || matches!(&args[0], Expr::FunctionCall { name, .. } if name == "SparseArray"))
    .then(|| args[0].clone()),
    // A number or a vector is no square matrix.
    "LyapunovSolve" if !args.is_empty() => (real_number(&args[0])
      || is_string(&args[0])
      || matches!(&args[0], Expr::List(items)
        if !items.iter().any(|row| matches!(row, Expr::List(_)))))
    .then(|| args[0].clone()),
    "CircularArcThrough" if args.len() == 1 => {
      let points = |e: &Expr| {
        matches!(e, Expr::List(items) if !items.is_empty()
          && items.iter().all(is_list))
      };
      (!points(&args[0])).then(|| args[0].clone())
    }
    "TreeExpression" if args.len() == 1 => (!matches!(
      &args[0],
      Expr::FunctionCall { name, .. } if name == "Tree"
    ))
    .then(|| args[0].clone()),
    "FindThreshold" if args.len() == 1 => (matches!(
      &args[0],
      Expr::Identifier(_) | Expr::Constant(_)
    ) || real_number(&args[0])
      || is_string(&args[0])
      || matches!(&args[0], Expr::List(items) if items.is_empty()))
    .then(|| args[0].clone()),
    "EmpiricalDistribution" | "SmoothKernelDistribution"
      if !args.is_empty() =>
    {
      let data = match &args[0] {
        Expr::List(items) => {
          name == "EmpiricalDistribution" || !items.is_empty()
        }
        // (Weighted data, time series and the like.)
        Expr::FunctionCall { name: head, .. }
          if name == "EmpiricalDistribution" =>
        {
          matches!(
            head.as_str(),
            "WeightedData"
              | "EventData"
              | "TemporalData"
              | "TimeSeries"
              | "EventSeries"
              | "SparseArray"
              | "StructuredArray"
              | "SymmetrizedArray"
              | "QuantityArray"
              | "NumericArray"
              | "ByteArray"
              | "Dataset"
              | "Tabular"
          )
        }
        Expr::FunctionCall { name, .. } => {
          crate::evaluator::functions::is_builtin_symbol(name)
        }
        Expr::Association(_) => name != "EmpiricalDistribution",
        Expr::Rule { .. } => true,
        _ => false,
      };
      (!data).then(|| args[0].clone())
    }
    "DiscretizeRegion" | "BoundaryDiscretizeRegion" if !args.is_empty() => {
      crate::evaluator::dispatch::evaluate_functions::non_region_argument(
        "Area",
        &args[..1],
      )
      .cloned()
    }
    // The bounds come as a list of two.
    "TriangularDistribution" if !args.is_empty() => {
      (!matches!(&args[0], Expr::List(items) if items.len() == 2))
        .then(|| args[0].clone())
    }
    // A string is no count.
    // A range is a positive integer or a pair of them; a symbol range is
    // only refused when a count follows.
    "RandomPrime" if !args.is_empty() => (is_string(&args[0])
      || matches!(&args[0], Expr::FunctionCall { .. })
      || (args.len() == 2 && matches!(&args[0], Expr::Identifier(_))))
    .then(|| args[0].clone()),
    // Truth values are no Boolean variables.
    "TautologyQ" | "SatisfiableQ" if args.len() == 2 => {
      let vars: Vec<&Expr> = match &args[1] {
        Expr::List(items) => items.iter().collect(),
        v => vec![v],
      };
      vars
        .into_iter()
        .find(|v| {
          matches!(v, Expr::Identifier(s) if s == "True" || s == "False")
        })
        .cloned()
    }
    // A timing spec is a positive number or Automatic.
    "RepeatedTiming" if args.len() == 2 => {
      let a = &args[1];
      let valid = matches!(a, Expr::Identifier(s) if s == "Automatic")
        || (real_number(a)
          && crate::functions::math_ast::try_eval_to_f64(a)
            .is_some_and(|v| v > 0.0));
      (!valid).then(|| a.clone())
    }
    // The root index of Surd is an integer; a symbol may become one.
    "Surd" if args.len() == 2 => {
      let a = &args[1];
      (crate::functions::predicate_ast::is_numeric_q(a)
        && !matches!(a, Expr::Integer(_) | Expr::BigInteger(_)))
      .then(|| a.clone())
    }
    // A symbol, number or string is no list of colors; a string reads as
    // `$Failed`.
    "Blend" if args.len() == 1 => match &args[0] {
      Expr::String(_) => Some(Expr::Identifier("$Failed".to_string())),
      a @ (Expr::Identifier(_)
      | Expr::Constant(_)
      | Expr::Integer(_)
      | Expr::BigInteger(_)
      | Expr::Real(_)
      | Expr::BigFloat(..)) => Some(a.clone()),
      _ => None,
    },
    // A symbol that is no number is no Unix time.
    "FromUnixTime" if args.len() == 1 => {
      let a = &args[0];
      (matches!(a, Expr::Identifier(_) | Expr::Constant(_))
        && !crate::functions::predicate_ast::is_numeric_q(a))
      .then(|| a.clone())
    }
    // A single argument is a matrix, or no vector of fewer than five.
    "HoeffdingD" if args.len() == 1 => {
      let a = &args[0];
      let short = match a {
        Expr::List(items) => {
          items.len() < 5 && !items.iter().any(|i| matches!(i, Expr::List(_)))
        }
        _ => true,
      };
      short.then(|| a.clone())
    }
    // The variable, alone or first in `{x, a, b}`, is a symbol; a constant
    // has no roots in anything.
    "CountRoots"
      if args.len() == 2
        && !crate::functions::predicate_ast::is_numeric_q(&args[0]) =>
    {
      let var = match &args[1] {
        Expr::List(items) if !items.is_empty() => &items[0],
        v => v,
      };
      (!matches!(var, Expr::Identifier(_))).then(|| var.clone())
    }
    // Numbers and strings are no variables.
    "FilledPolarCurve" if args.len() == 2 => {
      let var = match &args[1] {
        Expr::List(items) if !items.is_empty() => &items[0],
        v => v,
      };
      (matches!(var, Expr::String(_))
        || crate::functions::predicate_ast::is_numeric_q(var))
      .then(|| var.clone())
    }
    // The coefficients come as a list of rules.
    "DiscreteWaveletData" if args.len() >= 2 => {
      (!is_list(&args[0])).then(|| args[0].clone())
    }
    // Without a list to rescale, the range is a list of two bounds.
    "Rescale" if args.len() == 3 => {
      (!matches!(&args[0], Expr::List(_))
        && !matches!(&args[0], Expr::FunctionCall { name, .. } if name == "SparseArray")
        && !is_list(&args[1]))
      .then(|| args[1].clone())
    }
    _ => return None,
  };
  let bad = bad?;
  let held = call();
  let first_only = unevaluated(name, &args[..args.len().min(1)]);
  // PrimePowerQ names only itself.
  let surplus_call = if name == "PrimePowerQ" {
    Expr::Identifier(name.to_string())
  } else {
    unevaluated(name, args)
  };
  let message: Vec<MessagePiece> = match name {
    "PrimeNu" | "PrimeOmega" | "LiouvilleLambda" | "PrimePowerQ"
      if args.len() == 2 =>
    {
      let position = if name == "PrimePowerQ" { 1 } else { 2 };
      vec![
        MessagePiece::Text(format!(
          "{name}::nonopt: Options expected (instead of "
        )),
        MessagePiece::Expr(&bad),
        MessagePiece::Text(format!(") beyond position {position} in ")),
        MessagePiece::Expr(&surplus_call),
        MessagePiece::Text(
          ". An option must be a rule or a list of rules.".to_string(),
        ),
      ]
    }
    "FindRepeat"
      if args
        .get(1)
        .is_some_and(|count| crate::evaluator::expr_equal(count, &bad)) =>
    {
      vec![
        MessagePiece::Text(
          "FindRepeat::arg2: The second argument ".to_string(),
        ),
        MessagePiece::Expr(&bad),
        MessagePiece::Text(
          " to FindRepeat is expected to be a positive integer or a list of \
           positive integers."
            .to_string(),
        ),
      ]
    }
    "AlgebraicNumber" => vec![
      MessagePiece::Text("AlgebraicNumber::cfls: ".to_string()),
      MessagePiece::Expr(&bad),
      MessagePiece::Text(" is not a list of rational numbers.".to_string()),
    ],
    "ListFourierSequenceTransform" => vec![
      MessagePiece::Text(
        "ListFourierSequenceTransform::arg1: Expected a numeric array instead \
         of "
          .to_string(),
      ),
      MessagePiece::Expr(&bad),
      MessagePiece::Text(".".to_string()),
    ],
    "MeshCells" | "MeshCoordinates" => vec![
      MessagePiece::Text(format!(
        "{name}::meshreg: Valid MeshRegion or BoundaryMeshRegion object \
         expected at position 1 of "
      )),
      MessagePiece::Expr(&held),
      MessagePiece::Text(".".to_string()),
    ],
    "RemoveAlphaChannel" => vec![
      MessagePiece::Text(
        "RemoveAlphaChannel::imginv: Expecting an image, a video, graphics or \
         a color directive instead of "
          .to_string(),
      ),
      MessagePiece::Expr(&bad),
      MessagePiece::Text(".".to_string()),
    ],
    "NearestNeighborGraph" => vec![
      MessagePiece::Text(
        "NearestNeighborGraph::inv: The argument ".to_string(),
      ),
      MessagePiece::Expr(&bad),
      MessagePiece::Text(" in ".to_string()),
      MessagePiece::Expr(&held),
      MessagePiece::Text(" is not a valid specification.".to_string()),
    ],
    "FindInstance" if matches!(args.get(3), Some(n) if crate::evaluator::expr_equal(n, &bad)) =>
    {
      vec![MessagePiece::Text(
        "FindInstance::intpm: Positive machine-sized integer expected at \
         position 4 in FindInstance."
          .to_string(),
      )]
    }
    "FindInstance" => vec![
      MessagePiece::Text("FindInstance::bddom: Value ".to_string()),
      MessagePiece::Expr(&bad),
      MessagePiece::Text(
        " of the domain argument should be Complexes, Reals, Algebraics, \
         Rationals, Integers, Primes, Booleans or Automatic."
          .to_string(),
      ),
    ],
    "DSolveValue" => vec![MessagePiece::Text(
      "DSolveValue::dsvar: The variable specification is not valid."
        .to_string(),
    )],
    "FindRepeat" | "FindTransientRepeat" => vec![
      MessagePiece::Text(format!("{name}::arg1: The first argument ")),
      MessagePiece::Expr(&bad),
      MessagePiece::Text(format!(
        " to {name} is expected to be a list, an association or a string."
      )),
    ],
    "SubsetCases" | "SubsetPosition" | "SubsetCount" | "SubsetReplace"
      if !is_list(&args[0]) =>
    {
      vec![
        MessagePiece::Text(format!(
          "{name}::list: List expected at position 1 in "
        )),
        MessagePiece::Expr(&held),
        MessagePiece::Text(".".to_string()),
      ]
    }
    "TakeLargest" | "TakeSmallest" | "TakeLargestBy" | "TakeSmallestBy" => {
      vec![
        MessagePiece::Text(format!("{name}::invrp: The argument ")),
        MessagePiece::Expr(&bad),
        MessagePiece::Text(
          " is not a valid Association or a list.".to_string(),
        ),
      ]
    }
    "IntegerName" => vec![
      MessagePiece::Text(
        "IntegerName::int: Integer expected at position 1 in ".to_string(),
      ),
      MessagePiece::Expr(&held),
      MessagePiece::Text(".".to_string()),
    ],
    "RemoveDiacritics" => vec![MessagePiece::Text(
      "RemoveDiacritics::arg1: String or list of strings expected in \
       position 1."
        .to_string(),
    )],
    "WordFrequency" => vec![MessagePiece::Text(
      "WordFrequency::arg1: The first argument is expected to be a string \
       or list of strings."
        .to_string(),
    )],
    "AlphabeticSort" => vec![MessagePiece::Text(
      "AlphabeticSort::arg1: The first argument is expected to be a list of \
       strings."
        .to_string(),
    )],
    "DictionaryWordQ" => vec![
      MessagePiece::Text("DictionaryWordQ::sstr: Argument ".to_string()),
      MessagePiece::Expr(&bad),
      MessagePiece::Text(" is not a string.".to_string()),
    ],
    "Transliterate" => vec![
      MessagePiece::Text("Transliterate::nas: The argument ".to_string()),
      MessagePiece::Expr(&bad),
      MessagePiece::Text(" is not a string.".to_string()),
    ],
    "ToBoxes" => vec![
      MessagePiece::Text("ToBoxes::boxfmt: ".to_string()),
      MessagePiece::Expr(&bad),
      MessagePiece::Text(" in ".to_string()),
      MessagePiece::Expr(&held),
      MessagePiece::Text(
        " is not a box formatting type. A box formatting type is any member \
         of $BoxForms."
          .to_string(),
      ),
    ],
    "CenteredInterval" => {
      let (tag, part) =
        if crate::evaluator::pattern_matching::expr_equal(&bad, &args[0]) {
          ("cen", "center")
        } else {
          ("rad", "radius")
        };
      vec![
        MessagePiece::Text(format!("CenteredInterval::{tag}: ")),
        MessagePiece::Expr(&bad),
        MessagePiece::Text(format!(
          " is not a valid specification of interval {part}."
        )),
      ]
    }
    "ToContinuousTimeModel" | "ToDiscreteTimeModel" => vec![
      MessagePiece::Text(format!(
        "{name}::{}: ",
        if name == "ToDiscreteTimeModel" {
          "invsys4"
        } else {
          "invsys"
        }
      )),
      MessagePiece::Expr(&bad),
      MessagePiece::Text(
        " is not a valid TransferFunctionModel, StateSpaceModel, \
         AffineStateSpaceModel or NonlinearStateSpaceModel."
          .to_string(),
      ),
    ],
    "RandomColor" => vec![
      MessagePiece::Text("RandomColor::bdmdl: ".to_string()),
      MessagePiece::Expr(&bad),
      MessagePiece::Text(
        " is not a valid model specification. Models can be specified \
         through color directive patterns."
          .to_string(),
      ),
    ],
    "ShortTimeFourier" => vec![
      MessagePiece::Text("ShortTimeFourier::data: ".to_string()),
      MessagePiece::Expr(&bad),
      MessagePiece::Text(" is not a real-valued vector.".to_string()),
    ],
    "TreeFold" => vec![
      MessagePiece::Text(
        "TreeFold::tree: Tree expected at position 2 in ".to_string(),
      ),
      MessagePiece::Expr(&held),
      MessagePiece::Text(".".to_string()),
    ],
    "MatrixMinimalPolynomial" => vec![
      MessagePiece::Text(
        "MatrixMinimalPolynomial::matsq: Argument ".to_string(),
      ),
      MessagePiece::Expr(&bad),
      MessagePiece::Text(
        " at position 1 is not a nonempty square matrix.".to_string(),
      ),
    ],
    "FileFormat" => vec![
      MessagePiece::Text("FileFormat::chtype: ".to_string()),
      MessagePiece::Expr(&bad),
      MessagePiece::Text(
        " is not a valid file or URL specification.".to_string(),
      ),
    ],
    "FileDate" | "FileByteCount" | "FileType" | "FilePrint" => vec![
      MessagePiece::Text(format!("{name}::badfile: The specified argument, ")),
      MessagePiece::Expr(&bad),
      MessagePiece::Text(
        ", should be a valid string or File object.".to_string(),
      ),
    ],
    "CrossingDetect" => vec![
      MessagePiece::Text(
        "CrossingDetect::arg1: The specified argument ".to_string(),
      ),
      MessagePiece::Expr(&bad),
      MessagePiece::Text(
        " should be either an image or an array of rank 1, 2 or 3 with \
         machine-sized numbers."
          .to_string(),
      ),
    ],
    "SubstitutionSystem" => vec![
      MessagePiece::Text(
        "SubstitutionSystem::rlsa: The rule specification ".to_string(),
      ),
      MessagePiece::Expr(&bad),
      MessagePiece::Text(
        " should be a rule number; a list {rule number, colors, size}; a \
         list {rule number, colors, {size1, ..., sized}} specifying the size \
         in each dimension; or an explicit rule list specifying the \
         replacement for each color."
          .to_string(),
      ),
    ],
    "Histogram3D" => vec![
      MessagePiece::Text("Histogram3D::ldata: ".to_string()),
      MessagePiece::Expr(&bad),
      MessagePiece::Text(
        " is not a valid dataset or list of datasets.".to_string(),
      ),
    ],
    "TrimmedMean" | "WinsorizedMean" | "TrimmedVariance"
    | "WinsorizedVariance" => vec![
      MessagePiece::Text(format!("{name}::arg1: The first argument ")),
      MessagePiece::Expr(&bad),
      MessagePiece::Text(
        " is expected to be a real numeric vector or matrix.".to_string(),
      ),
    ],
    "Latitude" | "Longitude" | "LatitudeLongitude" => vec![
      MessagePiece::Text(format!("{name}::invloc: ")),
      MessagePiece::Expr(&bad),
      MessagePiece::Text(" is not a valid location specification.".to_string()),
    ],
    "DateBounds" | "MidDate" => vec![
      MessagePiece::Text(format!("{name}::arg: Argument ")),
      MessagePiece::Expr(&bad),
      MessagePiece::Text(
        " is not a list of date specifications or a recognized data \
         structure with dates."
          .to_string(),
      ),
    ],
    "NumberFieldFundamentalUnits" | "NumberFieldRegulator" => vec![
      MessagePiece::Text(format!("{name}::nalg: ")),
      MessagePiece::Expr(&bad),
      MessagePiece::Text(" is not an explicit algebraic number.".to_string()),
    ],
    "AnyMatch" | "AllMatch" | "NoneMatch" => vec![
      MessagePiece::Text(format!(
        "{name}::intnm: Non-negative machine-sized integer expected at \
         position 3 in "
      )),
      MessagePiece::Expr(&held),
      MessagePiece::Text(".".to_string()),
    ],
    "RandomVariate"
      if matches!(
        bad,
        Expr::FunctionCall { .. }
          | Expr::BinaryOp { .. }
          | Expr::UnaryOp { .. }
          | Expr::Comparison { .. }
          | Expr::Pattern { .. }
          | Expr::Rule { .. }
          | Expr::RuleDelayed { .. }
          | Expr::Association(_)
      ) =>
    {
      vec![
        MessagePiece::Text(
          "RandomVariate::udist: The specification ".to_string(),
        ),
        MessagePiece::Expr(&bad),
        MessagePiece::Text(
          " is not a random distribution recognized by the system.".to_string(),
        ),
      ]
    }
    "RandomVariate" => vec![
      MessagePiece::Text(
        "RandomVariate::unsdst: The first argument ".to_string(),
      ),
      MessagePiece::Expr(&bad),
      MessagePiece::Text(" is not a valid distribution.".to_string()),
    ],
    "CirclePoints" => vec![
      MessagePiece::Text("CirclePoints::noneg: Argument ".to_string()),
      MessagePiece::Expr(&bad),
      MessagePiece::Text(" should be a real non-negative number.".to_string()),
    ],
    "CoordinateTransform" => vec![
      MessagePiece::Text(
        "CoordinateTransform::rectt: Rectangular array expected at position \
         2 in "
          .to_string(),
      ),
      MessagePiece::Expr(&held),
      MessagePiece::Text(".".to_string()),
    ],
    "RandomPermutation" => vec![
      MessagePiece::Text("RandomPermutation::grp: ".to_string()),
      MessagePiece::Expr(&bad),
      MessagePiece::Text(" is not a valid group.".to_string()),
    ],
    "Alphabet" => vec![
      MessagePiece::Text("Alphabet::noalpha: The alphabet ".to_string()),
      MessagePiece::Expr(&bad),
      MessagePiece::Text(" is not known or not available.".to_string()),
    ],
    "WienerFilter" => vec![
      MessagePiece::Text(
        "WienerFilter::nsinv: Expecting a non-negative real number or \
         Automatic instead of "
          .to_string(),
      ),
      MessagePiece::Expr(&bad),
      MessagePiece::Text(".".to_string()),
    ],
    "AudioMeasurements" => vec![
      MessagePiece::Text(
        "AudioMeasurements::audiol: Expecting an Audio object or a list of \
         Audio objects instead of "
          .to_string(),
      ),
      MessagePiece::Expr(&bad),
      MessagePiece::Text(".".to_string()),
    ],
    "Audio"
      if crate::evaluator::pattern_matching::expr_equal(&bad, &args[0])
        && !args.get(1).is_some_and(|t| {
          crate::evaluator::pattern_matching::expr_equal(&bad, t)
        }) =>
    {
      vec![
        MessagePiece::Text(
          "Audio::audioin: The specified argument ".to_string(),
        ),
        MessagePiece::Expr(&bad),
        MessagePiece::Text(
          " should be an array of rank 1 or 2 with machine-sized numbers; a \
         string representing a local or remote audio resource; or a Sound, \
         Audio, Video or VideoStream object."
            .to_string(),
        ),
      ]
    }
    "Audio" => vec![
      MessagePiece::Text(
        "Audio::audiodtype: The specified data type ".to_string(),
      ),
      MessagePiece::Expr(&bad),
      MessagePiece::Text(
        " should be \"SignedInteger8\", \"SignedInteger16\", \
         \"SignedInteger32\", \"Real32\" or \"Real64\"."
          .to_string(),
      ),
    ],
    "GroupOrbits" | "GroupElements" | "CayleyGraph" => vec![
      MessagePiece::Text(format!("{name}::grp: ")),
      MessagePiece::Expr(&bad),
      MessagePiece::Text(" is not a valid group.".to_string()),
    ],
    "RootApproximant" => vec![
      MessagePiece::Text(
        "RootApproximant::blnotn: The value of the argument ".to_string(),
      ),
      MessagePiece::Expr(&bad),
      MessagePiece::Text(" in position 1 is not a number.".to_string()),
    ],
    "RegionNearest" => vec![
      MessagePiece::Text(
        "RegionNearest::regp: A correctly specified region expected at \
         position 1 of "
          .to_string(),
      ),
      MessagePiece::Expr(&held),
      MessagePiece::Text(".".to_string()),
    ],
    "RegionMember" => vec![
      MessagePiece::Text("RegionMember::reg: ".to_string()),
      MessagePiece::Expr(&bad),
      MessagePiece::Text(" is not a correctly specified region.".to_string()),
    ],
    "RotationMatrix" => vec![
      MessagePiece::Text("RotationMatrix::v3d: ".to_string()),
      MessagePiece::Expr(&bad),
      MessagePiece::Text(" is not a vector of length 3.".to_string()),
    ],
    "SubsetCount" | "AngularGauge" | "HorizontalGauge" | "ThermometerGauge"
    | "VerticalGauge" => vec![
      MessagePiece::Text(format!(
        "{name}::nonopt: Options expected (instead of "
      )),
      MessagePiece::Expr(&bad),
      MessagePiece::Text(") beyond position 2 in ".to_string()),
      MessagePiece::Expr(&held),
      MessagePiece::Text(
        ". An option must be a rule or a list of rules.".to_string(),
      ),
    ],
    "ConvexHullMesh" | "DelaunayMesh" => vec![
      MessagePiece::Text(format!("{name}::pts: ")),
      MessagePiece::Expr(&bad),
      MessagePiece::Text(" should be a nonempty list of points.".to_string()),
    ],
    "FourierMatrix" => vec![
      MessagePiece::Text("FourierMatrix::arg1: ".to_string()),
      MessagePiece::Expr(&bad),
      MessagePiece::Text(" is not a positive machine integer.".to_string()),
    ],
    "PowerModList" => vec![
      MessagePiece::Text("PowerModList::arg1: The first argument ".to_string()),
      MessagePiece::Expr(&bad),
      MessagePiece::Text(" of PowerModList is not an integer.".to_string()),
    ],
    "FromAbsoluteTime" => vec![
      MessagePiece::Text("FromAbsoluteTime::arg: Argument ".to_string()),
      MessagePiece::Expr(&bad),
      MessagePiece::Text(
        " cannot be interpreted as an absolute time input.".to_string(),
      ),
    ],
    "FunctionDomain" => vec![
      MessagePiece::Text(
        "FunctionDomain::bdom: Domain specification ".to_string(),
      ),
      MessagePiece::Expr(&bad),
      MessagePiece::Text(" should be Reals or Complexes.".to_string()),
    ],
    "Spectrogram" => vec![
      MessagePiece::Text("Spectrogram::data: ".to_string()),
      MessagePiece::Expr(&bad),
      MessagePiece::Text(" is not a real-valued vector.".to_string()),
    ],
    "DeleteSmallComponents" => vec![
      MessagePiece::Text(
        "DeleteSmallComponents::arg1: Expecting an image or a label matrix \
         instead of "
          .to_string(),
      ),
      MessagePiece::Expr(&bad),
      MessagePiece::Text(".".to_string()),
    ],
    "SymmetrizedArray" => vec![
      MessagePiece::Text(
        "SymmetrizedArray::rect: Rectangular array or list of rules of \
         homogeneous rank expected instead of "
          .to_string(),
      ),
      MessagePiece::Expr(&bad),
      MessagePiece::Text(".".to_string()),
    ],
    "GaussianMatrix" => vec![
      MessagePiece::Text(
        "GaussianMatrix::bdrad: The radius specification ".to_string(),
      ),
      MessagePiece::Expr(&bad),
      MessagePiece::Text(
        " must be a non-complex number or a nonempty list of non-complex \
         numbers."
          .to_string(),
      ),
    ],
    "QuartileDeviation" => vec![
      MessagePiece::Text(
        "QuartileDeviation::rectt: Rectangular array expected at position 1 \
         in "
          .to_string(),
      ),
      MessagePiece::Expr(&held),
      MessagePiece::Text(".".to_string()),
    ],
    "MeshRegion" | "BoundaryMeshRegion" => vec![
      MessagePiece::Text(format!(
        "{name}::bdcoord: The coordinates given at position 1 in "
      )),
      MessagePiece::Expr(&held),
      MessagePiece::Text(
        " are not a list of real-valued points in the same dimension."
          .to_string(),
      ),
    ],
    "GroupGenerators" | "GroupOrder" => vec![
      MessagePiece::Text(format!("{name}::grp: ")),
      MessagePiece::Expr(&bad),
      MessagePiece::Text(" is not a valid group.".to_string()),
    ],
    "MoleculePlot3D" | "MoleculePlot" => vec![
      MessagePiece::Text(format!("{name}::mol: Argument ")),
      MessagePiece::Expr(&bad),
      MessagePiece::Text(" is not a valid molecule.".to_string()),
    ],
    "DateSelect" => vec![
      MessagePiece::Text("DateSelect::ndate: ".to_string()),
      MessagePiece::Expr(&bad),
      MessagePiece::Text(
        " is not a list of recognized date specifications or a date \
         interval."
          .to_string(),
      ),
    ],
    "SingularValueList" => vec![
      MessagePiece::Text("SingularValueList::matrix: Argument ".to_string()),
      MessagePiece::Expr(&bad),
      MessagePiece::Text(
        " at position 1 is not a nonempty rectangular matrix.".to_string(),
      ),
    ],
    "FindLinearRecurrence" => vec![
      MessagePiece::Text("FindLinearRecurrence::vector: Argument ".to_string()),
      MessagePiece::Expr(&bad),
      MessagePiece::Text(
        " at position 1 is not a nonempty vector.".to_string(),
      ),
    ],
    "ArrayPad" => vec![
      MessagePiece::Text("ArrayPad::mlens: Padding amount ".to_string()),
      MessagePiece::Expr(&bad),
      MessagePiece::Text(
        " should be an integer, a pair of integers or a list of pairs of \
         integers."
          .to_string(),
      ),
    ],
    "SetAlphaChannel" => vec![
      MessagePiece::Text(
        "SetAlphaChannel::imginv: Expecting an image, a video, graphics or \
         a color directive instead of "
          .to_string(),
      ),
      MessagePiece::Expr(&bad),
      MessagePiece::Text(".".to_string()),
    ],
    "DiscretizeGraphics" => vec![
      MessagePiece::Text("DiscretizeGraphics::invsys1: ".to_string()),
      MessagePiece::Expr(&bad),
      MessagePiece::Text(" is not a valid graphic.".to_string()),
    ],
    "RandomDate" => vec![
      MessagePiece::Text("RandomDate::unifr: First argument ".to_string()),
      MessagePiece::Expr(&bad),
      MessagePiece::Text(
        " is not a valid specification of a time interval.".to_string(),
      ),
    ],
    "SyntaxQ" => vec![
      MessagePiece::Text(
        "SyntaxQ::string: String expected at position 1 in ".to_string(),
      ),
      MessagePiece::Expr(&held),
      MessagePiece::Text(".".to_string()),
    ],
    "MusicPlot" => vec![
      MessagePiece::Text(
        "MusicPlot::music: Expecting a valid music object instead of "
          .to_string(),
      ),
      MessagePiece::Expr(&bad),
      MessagePiece::Text(".".to_string()),
    ],
    "StreamPosition" => vec![
      MessagePiece::Text("StreamPosition::stream: ".to_string()),
      MessagePiece::Expr(&bad),
      MessagePiece::Text(
        " is not a string, SocketObject, InputStream[ ] or OutputStream[ ]."
          .to_string(),
      ),
    ],
    "RandomGraph" => vec![
      MessagePiece::Text(
        "RandomGraph::dist: A graph distribution is expected at position 1 \
         in "
          .to_string(),
      ),
      MessagePiece::Expr(&held),
      MessagePiece::Text(".".to_string()),
    ],
    "BitLength" => vec![
      MessagePiece::Text(
        "BitLength::int: Integer expected at position 1 in ".to_string(),
      ),
      MessagePiece::Expr(&held),
      MessagePiece::Text(".".to_string()),
    ],
    "MedianDeviation" if matches!(bad, Expr::Association(_)) => vec![
      MessagePiece::Text("MedianDeviation::vecmat1: Argument ".to_string()),
      MessagePiece::Expr(&bad),
      MessagePiece::Text(
        " is neither a nonempty vector nor a nonempty matrix.".to_string(),
      ),
    ],
    "MedianDeviation" => vec![
      MessagePiece::Text(
        "MedianDeviation::rectt: Rectangular array expected at position 1 \
         in "
          .to_string(),
      ),
      MessagePiece::Expr(&held),
      MessagePiece::Text(".".to_string()),
    ],
    "MovingAverage" => vec![
      MessagePiece::Text("MovingAverage::vecmat: Argument ".to_string()),
      MessagePiece::Expr(&bad),
      MessagePiece::Text(
        " at position 1 is neither a nonempty vector nor a nonempty matrix."
          .to_string(),
      ),
    ],
    "ButterworthFilterModel" => vec![
      MessagePiece::Text("ButterworthFilterModel::spec: ".to_string()),
      MessagePiece::Expr(&bad),
      MessagePiece::Text(" is not a valid filter specification.".to_string()),
    ],
    "KendallTau" => vec![MessagePiece::Text(
      "KendallTau::rctneqln: The arguments to KendallTau are not a pair of \
       vectors or matrices of equal length."
        .to_string(),
    )],
    "TriangulateMesh" => vec![
      MessagePiece::Text("TriangulateMesh::reg: ".to_string()),
      MessagePiece::Expr(&held),
      MessagePiece::Text(" is not a correctly specified region.".to_string()),
    ],
    "Inactivate" => vec![
      MessagePiece::Text(
        "Inactivate::sympatt: Symbol or symbol pattern expected at position \
         2 in "
          .to_string(),
      ),
      MessagePiece::Expr(&held),
      MessagePiece::Text(".".to_string()),
    ],
    "WheelGraph" => vec![
      MessagePiece::Text(
        "WheelGraph::intpm: Positive machine-sized integer expected at \
         position 1 in "
          .to_string(),
      ),
      MessagePiece::Expr(&held),
      MessagePiece::Text(".".to_string()),
    ],
    "ComposeSeries" => vec![
      MessagePiece::Text("SeriesData::csa: Argument ".to_string()),
      MessagePiece::Expr(&bad),
      MessagePiece::Text(" in ".to_string()),
      MessagePiece::Expr(&held),
      MessagePiece::Text(" is not a power series.".to_string()),
    ],
    "ScalingTransform" => vec![
      MessagePiece::Text("ScalingTransform::inpv: ".to_string()),
      MessagePiece::Expr(&bad),
      MessagePiece::Text(" is not a vector.".to_string()),
    ],
    "Tr" => vec![
      MessagePiece::Text(
        "Tr::innf: Non-negative integer or Infinity expected at position 3 \
         in "
          .to_string(),
      ),
      MessagePiece::Expr(&held),
      MessagePiece::Text(".".to_string()),
    ],
    "CoordinateBounds" | "CoordinateBoundingBox" => vec![
      MessagePiece::Text(format!(
        "{name}::listrp: List, SparseArray object or structured array \
         expected at position 1 in "
      )),
      MessagePiece::Expr(&held),
      MessagePiece::Text(".".to_string()),
    ],
    "SequencePosition" => vec![
      MessagePiece::Text(
        "SequencePosition::lstpat: List or pattern matching a list expected \
         at position 2 in "
          .to_string(),
      ),
      MessagePiece::Expr(&held),
      MessagePiece::Text(".".to_string()),
    ],
    "DiskMatrix" => vec![
      MessagePiece::Text(
        "DiskMatrix::ilsmp: Single or list of positive machine-sized \
         integers expected at position 2 of "
          .to_string(),
      ),
      MessagePiece::Expr(&bad),
      MessagePiece::Text(".".to_string()),
    ],
    "BiweightMidvariance" => vec![
      MessagePiece::Text(
        "BiweightMidvariance::arg1: The first argument ".to_string(),
      ),
      MessagePiece::Expr(&bad),
      MessagePiece::Text(
        " is expected to be a real numeric vector or matrix.".to_string(),
      ),
    ],
    "Periodogram" => vec![
      MessagePiece::Text(
        "Periodogram::data: Expecting a SampledSoundList, a numeric vector or \
         a numeric matrix instead of "
          .to_string(),
      ),
      MessagePiece::Expr(&bad),
      MessagePiece::Text(".".to_string()),
    ],
    "RandomSample" => vec![
      MessagePiece::Text(
        "RandomSample::lrwl: The set of items to sample from, ".to_string(),
      ),
      MessagePiece::Expr(&bad),
      MessagePiece::Text(
        ", should be a nonempty list or a rule weights -> choices.".to_string(),
      ),
    ],
    "Permanent" => vec![
      MessagePiece::Text("Permanent::matsq: Argument ".to_string()),
      MessagePiece::Expr(&bad),
      MessagePiece::Text(
        " at position 1 is not a nonempty square matrix.".to_string(),
      ),
    ],
    "VectorGreater" | "VectorGreaterEqual" | "VectorLess"
    | "VectorLessEqual"
      if matches!(&bad, Expr::List(_)) =>
    {
      vec![
        MessagePiece::Text(format!("{name}::vcomp: The comparison in ")),
        MessagePiece::Expr(&held),
        MessagePiece::Text(
          " only has 1 items to compare. At least 2 are required.".to_string(),
        ),
      ]
    }
    "Dendrogram"
      if args.len() >= 2
        && crate::evaluator::pattern_matching::expr_equal(&bad, &args[1]) =>
    {
      vec![
        MessagePiece::Text(
          "Dendrogram::clusorient: The second argument ".to_string(),
        ),
        MessagePiece::Expr(&bad),
        MessagePiece::Text(
          " must be one of Top, Bottom, Left, or Right.".to_string(),
        ),
      ]
    }
    "Dendrogram" => vec![MessagePiece::Text(
      "Dendrogram::smldat: The dataset should contain at least two examples."
        .to_string(),
    )],
    "Inpaint" => vec![
      MessagePiece::Text(
        "Inpaint::imginv: Expecting an image instead of ".to_string(),
      ),
      MessagePiece::Expr(&bad),
      MessagePiece::Text(".".to_string()),
    ],
    "DayRange"
      if args.len() == 3
        && crate::evaluator::pattern_matching::expr_equal(&bad, &args[2]) =>
    {
      vec![
        MessagePiece::Text(
          "DayRange::dtype: Unrecognized day type specification ".to_string(),
        ),
        MessagePiece::Expr(&bad),
        MessagePiece::Text(".".to_string()),
      ]
    }
    "DayRange" => vec![
      MessagePiece::Text("DayRange::date: Expression ".to_string()),
      MessagePiece::Expr(&bad),
      MessagePiece::Text(
        " cannot be interpreted as a date specification.".to_string(),
      ),
    ],
    "VectorGreater" | "VectorGreaterEqual" | "VectorLess"
    | "VectorLessEqual" => vec![
      MessagePiece::Text(format!(
        "{name}::list: List expected at position 1 in "
      )),
      MessagePiece::Expr(&held),
      MessagePiece::Text(".".to_string()),
    ],
    "Default" => vec![
      MessagePiece::Text("Default::fnsym: The first argument in ".to_string()),
      MessagePiece::Expr(&held),
      MessagePiece::Text(
        " is not a symbol or a string naming a symbol.".to_string(),
      ),
    ],
    "Nearest" => vec![
      MessagePiece::Text("Nearest::near1: ".to_string()),
      MessagePiece::Expr(&bad),
      MessagePiece::Text(
        " is neither a list of real points nor a valid list of rules."
          .to_string(),
      ),
    ],
    "FromCoefficientRules" => vec![
      MessagePiece::Text(
        "FromCoefficientRules::cstruct: The coefficient list ".to_string(),
      ),
      MessagePiece::Expr(&bad),
      MessagePiece::Text(" does not have the correct structure.".to_string()),
    ],
    "Fit" => vec![MessagePiece::Text(
      "Fit::dmrv: If the number of argument to Fit is fewer than 3, the first \
       argument should be a list {designMatrix, response}."
        .to_string(),
    )],
    "AdjacencyGraph" => vec![
      MessagePiece::Text("AdjacencyGraph::matsq: Argument ".to_string()),
      MessagePiece::Expr(&bad),
      MessagePiece::Text(
        " at position 2 is not a nonempty square matrix.".to_string(),
      ),
    ],
    "AudioAmplify" => vec![
      MessagePiece::Text(
        "AudioAmplify::audio: Expecting an audio object instead of "
          .to_string(),
      ),
      MessagePiece::Expr(&bad),
      MessagePiece::Text(".".to_string()),
    ],
    "Sunrise" | "Sunset" | "SunPosition" | "MoonPosition"
      if crate::evaluator::pattern_matching::expr_equal(&bad, &args[0]) =>
    {
      vec![
        MessagePiece::Text(format!("{name}::locdate: ")),
        MessagePiece::Expr(&bad),
        MessagePiece::Text(
          " is not a valid location or date specification.".to_string(),
        ),
      ]
    }
    "Sunrise" | "Sunset" | "SunPosition" | "MoonPosition" => vec![
      MessagePiece::Text(format!("{name}::dtspec: ")),
      MessagePiece::Expr(&bad),
      MessagePiece::Text(" is not a valid date specification.".to_string()),
    ],
    "AsymptoticSolve"
      if crate::evaluator::pattern_matching::expr_equal(&bad, &args[2]) =>
    {
      vec![MessagePiece::Text(
        "AsymptoticSolve::arg3: The third argument to AsymptoticSolve \
         should be a list of three elements or a rule."
          .to_string(),
      )]
    }
    "AsymptoticSolve" => vec![
      MessagePiece::Text("AsymptoticSolve::ivar: ".to_string()),
      MessagePiece::Expr(&bad),
      MessagePiece::Text(" is not a valid variable.".to_string()),
    ],
    "RegionBounds" => vec![
      MessagePiece::Text("RegionBounds::btp: The second argument ".to_string()),
      MessagePiece::Expr(&bad),
      MessagePiece::Text(
        " of RegionBounds should be \"Minimal\", \"Sufficient\" or \
         \"Finite\"."
          .to_string(),
      ),
    ],
    "WordCount" => vec![MessagePiece::Text(
      "WordCount::arg1: String or list of strings expected in position 1."
        .to_string(),
    )],
    "CoplanarPoints" => vec![
      MessagePiece::Text("CoplanarPoints::pts: ".to_string()),
      MessagePiece::Expr(&bad),
      MessagePiece::Text(" should be a nonempty list of points.".to_string()),
    ],
    "EntityClassList" => vec![
      MessagePiece::Text("EntityClassList::noent: ".to_string()),
      MessagePiece::Expr(&bad),
      MessagePiece::Text(" is not an entity type.".to_string()),
    ],
    "Refresh" => vec![
      MessagePiece::Text(
        "Refresh::arg: The value of the second argument ".to_string(),
      ),
      MessagePiece::Expr(&bad),
      MessagePiece::Text(" is not None.".to_string()),
    ],
    "LDLDecomposition" => vec![
      MessagePiece::Text("LDLDecomposition::matrix: Argument ".to_string()),
      MessagePiece::Expr(&bad),
      MessagePiece::Text(
        " at position 1 is not a nonempty rectangular matrix.".to_string(),
      ),
    ],
    "DensityHistogram" => vec![
      MessagePiece::Text("DensityHistogram::ldata: ".to_string()),
      MessagePiece::Expr(&bad),
      MessagePiece::Text(
        " is not a valid dataset or list of datasets.".to_string(),
      ),
    ],
    "DiscreteWaveletTransform" => vec![
      MessagePiece::Text(
        "DiscreteWaveletTransform::wlist: Argument ".to_string(),
      ),
      MessagePiece::Expr(&bad),
      MessagePiece::Text(
        " should be one of rectangular array of any depth, image, sound \
         or sampled sound list."
          .to_string(),
      ),
    ],
    "FromDateString" => vec![
      MessagePiece::Text("FromDateString::sdate: Argument ".to_string()),
      MessagePiece::Expr(&bad),
      MessagePiece::Text(
        " is not a recognized date string specification.".to_string(),
      ),
    ],
    "TakeList" => vec![
      MessagePiece::Text(format!(
        "{name}::normal: Nonatomic expression expected at position 1 in "
      )),
      MessagePiece::Expr(&held),
      MessagePiece::Text(".".to_string()),
    ],
    // (The data is shown alone in the call.)
    "HistogramDistribution" => vec![
      MessagePiece::Text(
        "HistogramDistribution::invldd: The input data ".to_string(),
      ),
      MessagePiece::Expr(&first_only),
      MessagePiece::Text(
        " should be a vector or a matrix of real numbers or a valid \
         TemporalData object."
          .to_string(),
      ),
    ],
    "LiouvilleLambda" => vec![
      MessagePiece::Text("LiouvilleLambda::exact: Argument ".to_string()),
      MessagePiece::Expr(&bad),
      MessagePiece::Text(" in ".to_string()),
      MessagePiece::Expr(&held),
      MessagePiece::Text(" is not an exact number.".to_string()),
    ],
    "AudioJoin" => vec![MessagePiece::Text(
      "AudioJoin::audiolistpos: An audio object or a vector of {audio, \
       offset} is expected at position 1."
        .to_string(),
    )],
    "SetSystemOptions" => vec![
      MessagePiece::Text("SetSystemOptions::rep: ".to_string()),
      MessagePiece::Expr(&bad),
      MessagePiece::Text(" is not a valid replacement rule.".to_string()),
    ],
    "Cyclotomic" | "HypercubeGraph" => vec![
      MessagePiece::Text(format!(
        "{name}::intnm: Non-negative machine-sized integer expected at \
         position 1 in "
      )),
      MessagePiece::Expr(&held),
      MessagePiece::Text(".".to_string()),
    ],
    "GridGraph" => vec![
      MessagePiece::Text("GridGraph::lpn: ".to_string()),
      MessagePiece::Expr(&held),
      MessagePiece::Text(
        " is not a list of numbers or pairs of numbers.".to_string(),
      ),
    ],
    "PropertyList" => vec![
      MessagePiece::Text("PropertyList::pvobj: ".to_string()),
      MessagePiece::Expr(&bad),
      MessagePiece::Text(" is not an object with properties.".to_string()),
    ],
    "GaborFilter" => vec![
      MessagePiece::Text("GaborFilter::arg1: The first argument ".to_string()),
      MessagePiece::Expr(&bad),
      MessagePiece::Text(
        " should be a rectangular array, image or video.".to_string(),
      ),
    ],
    "AlphabeticOrder" => vec![
      MessagePiece::Text("AlphabeticOrder::nalph: The alphabet ".to_string()),
      MessagePiece::Expr(&bad),
      MessagePiece::Text(" is not known or not available.".to_string()),
    ],
    "EllipticTheta" | "EllipticThetaPrime" => vec![
      MessagePiece::Text(format!("{name}::etype: The first argument ")),
      MessagePiece::Expr(&bad),
      MessagePiece::Text(" is expected to be 1, 2, 3 or 4.".to_string()),
    ],
    "RandomTime" => vec![
      MessagePiece::Text("RandomTime::unifr: First argument ".to_string()),
      MessagePiece::Expr(&bad),
      MessagePiece::Text(
        " is not a valid specification of a time interval.".to_string(),
      ),
    ],
    "Date" => vec![
      MessagePiece::Text(
        "Date::numberm: Machine-sized number expected at position 1 in "
          .to_string(),
      ),
      MessagePiece::Expr(&held),
      MessagePiece::Text(".".to_string()),
    ],
    "PolynomialExtendedGCD" => vec![
      MessagePiece::Text("PolynomialExtendedGCD::nuniv: ".to_string()),
      MessagePiece::Expr(&args[0]),
      MessagePiece::Text(" and ".to_string()),
      MessagePiece::Expr(&args[1]),
      MessagePiece::Text(
        " are not univariate polynomials in the same variable.".to_string(),
      ),
    ],
    "DistanceMatrix" if matches!(&bad, Expr::Identifier(_)) => {
      vec![MessagePiece::Text(
        "DistanceMatrix::mlmpty: The dataset should contain at least one \
         informative example (non-missing) for training."
          .to_string(),
      )]
    }
    "DistanceMatrix" => vec![MessagePiece::Text(
      "DistanceMatrix::mlbddata: The data is not formatted correctly."
        .to_string(),
    )],
    "ImplicitRegion"
      if !crate::evaluator::pattern_matching::expr_equal(&bad, &args[0]) =>
    {
      vec![
        MessagePiece::Text("ImplicitRegion::ivar: ".to_string()),
        MessagePiece::Expr(&bad),
        MessagePiece::Text(" is not a valid variable.".to_string()),
      ]
    }
    "ImplicitRegion" => vec![
      MessagePiece::Text("ImplicitRegion::bcond: ".to_string()),
      MessagePiece::Expr(&bad),
      MessagePiece::Text(
        " should be a Boolean combination of equations, inequalities and \
         Element statements."
          .to_string(),
      ),
    ],
    "StringToByteArray" => vec![
      MessagePiece::Text(
        "StringToByteArray::string: String expected at position 1 in "
          .to_string(),
      ),
      MessagePiece::Expr(&held),
      MessagePiece::Text(".".to_string()),
    ],
    "Orthogonalize" => vec![
      MessagePiece::Text(
        "Orthogonalize::ornt: The first argument ".to_string(),
      ),
      MessagePiece::Expr(&bad),
      MessagePiece::Text(
        " is incorrect. It should be a vector, matrix or tensor.".to_string(),
      ),
    ],
    "AudioIntervals" | "AudioLocalMeasurements" => vec![
      MessagePiece::Text(format!(
        "{name}::audio: Expecting an audio object instead of "
      )),
      MessagePiece::Expr(&bad),
      MessagePiece::Text(".".to_string()),
    ],
    "Curry" => vec![
      MessagePiece::Text(
        "Curry::cst: Invalid Curry arity structure ".to_string(),
      ),
      MessagePiece::Expr(&bad),
      MessagePiece::Text(".".to_string()),
    ],
    "Root" => vec![
      MessagePiece::Text("Root::rnum: ".to_string()),
      MessagePiece::Expr(&bad),
      MessagePiece::Text(" is not a valid root number.".to_string()),
    ],
    "RecurrenceFilter" => vec![
      MessagePiece::Text(
        "RecurrenceFilter::coeff: Expecting a pair of nonempty vectors with \
         the first element of the first vector being nonzero or a discrete \
         TransferFunctionModel object instead of "
          .to_string(),
      ),
      MessagePiece::Expr(&bad),
      MessagePiece::Text(".".to_string()),
    ],
    "MeshPrimitives" => vec![
      MessagePiece::Text(
        "MeshPrimitives::meshreg: Valid MeshRegion or BoundaryMeshRegion \
         object expected at position 1 of "
          .to_string(),
      ),
      MessagePiece::Expr(&held),
      MessagePiece::Text(".".to_string()),
    ],
    "CircularArcThrough" => vec![
      MessagePiece::Text("CircularArcThrough::spec: ".to_string()),
      MessagePiece::Expr(&bad),
      MessagePiece::Text(
        " is not a valid CircularArcThrough specification.".to_string(),
      ),
    ],
    "TreeExpression" => vec![
      MessagePiece::Text(
        "TreeExpression::tree: Tree expected at position 1 in ".to_string(),
      ),
      MessagePiece::Expr(&held),
      MessagePiece::Text(".".to_string()),
    ],
    "FindThreshold" => vec![
      MessagePiece::Text(
        "FindThreshold::arg1: The specified argument ".to_string(),
      ),
      MessagePiece::Expr(&bad),
      MessagePiece::Text(
        " should be either an image or an array of machine-sized numbers."
          .to_string(),
      ),
    ],
    "EmpiricalDistribution" => vec![
      MessagePiece::Text(
        "EmpiricalDistribution::invldgd: The input data ".to_string(),
      ),
      MessagePiece::Expr(&held),
      MessagePiece::Text(
        " should be a vector, a matrix or a valid TemporalData object."
          .to_string(),
      ),
    ],
    "SmoothKernelDistribution" => vec![
      MessagePiece::Text(
        "SmoothKernelDistribution::invldd: The input data \
         SmoothKernelDistribution["
          .to_string(),
      ),
      MessagePiece::Expr(&bad),
      MessagePiece::Text(
        "] should be a vector or a matrix of real numbers or a valid \
         TemporalData object."
          .to_string(),
      ),
    ],
    "DiscretizeRegion" | "BoundaryDiscretizeRegion" => vec![
      MessagePiece::Text(format!(
        "{name}::regp: A correctly specified region expected at position 1 \
         of "
      )),
      MessagePiece::Expr(&held),
      MessagePiece::Text(".".to_string()),
    ],
    "LyapunovSolve" => vec![
      MessagePiece::Text("LyapunovSolve::matsq: Argument ".to_string()),
      MessagePiece::Expr(&bad),
      MessagePiece::Text(
        " at position 1 is not a nonempty square matrix.".to_string(),
      ),
    ],
    "TriangularDistribution" => vec![
      MessagePiece::Text(
        "TriangularDistribution::arg1: The first argument ".to_string(),
      ),
      MessagePiece::Expr(&bad),
      MessagePiece::Text(" is expected to be a list of length 2.".to_string()),
    ],
    "RandomPrime" if matches!(&bad, Expr::FunctionCall { .. }) => vec![
      MessagePiece::Text("RandomPrime::prmrng: First argument ".to_string()),
      MessagePiece::Expr(&bad),
      MessagePiece::Text(
        " is not a positive integer or a list of two positive integers."
          .to_string(),
      ),
    ],
    "RandomPrime" => vec![
      MessagePiece::Text("RandomPrime::intp: ".to_string()),
      MessagePiece::Expr(&bad),
      MessagePiece::Text(" is not a positive integer.".to_string()),
    ],
    "TautologyQ" | "SatisfiableQ" => vec![
      MessagePiece::Text(format!("{name}::bvar: ")),
      MessagePiece::Expr(&bad),
      MessagePiece::Text(" is not a valid Boolean variable.".to_string()),
    ],
    "RepeatedTiming" => vec![
      MessagePiece::Text(
        "RepeatedTiming::tspec: The second argument ".to_string(),
      ),
      MessagePiece::Expr(&bad),
      MessagePiece::Text(
        " should be a positive number or Automatic.".to_string(),
      ),
    ],
    "Surd" => vec![
      MessagePiece::Text(
        "Surd::int: Integer expected at position 2 in ".to_string(),
      ),
      MessagePiece::Expr(&held),
      MessagePiece::Text(".".to_string()),
    ],
    "Blend" => vec![
      MessagePiece::Text("Blend::arg: ".to_string()),
      MessagePiece::Expr(&bad),
      MessagePiece::Text(
        " is not a valid list of colors or images, or pairs of a real number \
         and a color or an image."
          .to_string(),
      ),
    ],
    "FromUnixTime" => vec![
      MessagePiece::Text("FromUnixTime::arg: Argument ".to_string()),
      MessagePiece::Expr(&bad),
      MessagePiece::Text(
        " cannot be interpreted as a Unix time input.".to_string(),
      ),
    ],
    "HoeffdingD" => vec![
      MessagePiece::Text("HoeffdingD::dtlnth: The argument ".to_string()),
      MessagePiece::Expr(&bad),
      MessagePiece::Text(
        " at position 1 is expected to have length greater than 5.".to_string(),
      ),
    ],
    "CountRoots" => vec![
      MessagePiece::Text("CountRoots::nuniv: ".to_string()),
      MessagePiece::Expr(&args[0]),
      MessagePiece::Text(" is not a univariate function of ".to_string()),
      MessagePiece::Expr(&bad),
      MessagePiece::Text(".".to_string()),
    ],
    "FilledPolarCurve" => vec![
      MessagePiece::Text("FilledPolarCurve::ivar: ".to_string()),
      MessagePiece::Expr(&bad),
      MessagePiece::Text(" is not a valid variable.".to_string()),
    ],
    "DiscreteWaveletData" => vec![
      MessagePiece::Text(
        "DiscreteWaveletData::wrule: The first argument ".to_string(),
      ),
      MessagePiece::Expr(&bad),
      MessagePiece::Text(
        " should be a list of rules of the form {wind->coef...}, where wind \
         is the wavelet index specification and coef is a rectangular array \
         of any depth, image, sound or sampled sound list."
          .to_string(),
      ),
    ],
    "Rescale" => vec![
      MessagePiece::Text("Rescale::rtwo: The argument ".to_string()),
      MessagePiece::Expr(&bad),
      MessagePiece::Text(
        " at position 2 is expected to be a list of a lower bound and an \
         upper bound."
          .to_string(),
      ),
    ],
    _ => vec![
      MessagePiece::Text(format!("{name}::eqin: ")),
      MessagePiece::Expr(&bad),
      MessagePiece::Text(
        " should be an equation or an inequality.".to_string(),
      ),
    ],
  };
  crate::emit_message(&crate::syntax::format_message_pieces(&message));
  Some(Ok(held))
}

/// Whether `CompiledFunction[args…]` is a compiled function Woxi can call:
/// its own two-part `[specs, body]` form (optionally flagged `Listable`) or
/// a serialized dump that carries the uncompiled `Function[…]`.
fn is_compiled_function_value(args: &[Expr]) -> bool {
  crate::evaluator::function_application::is_own_compiled_function_form(args)
    || args.iter().any(|a| {
      matches!(a, Expr::FunctionCall { name, .. } if name == "Function")
        || matches!(a, Expr::NamedFunction { .. } | Expr::Function { .. })
    })
}

/// The algebraic functions work on the sides of equations and the parts of
/// logical combinations: what they report names the call on the first one.
pub(crate) fn call_on_first_side(name: &str, args: &[Expr]) -> Option<Expr> {
  if !matches!(
    name,
    "Factor"
      | "FactorTerms"
      | "FactorSquareFree"
      | "Together"
      | "Cancel"
      | "Apart"
  ) {
    return None;
  }
  fn first_side(e: &Expr) -> Option<&Expr> {
    let side = match e {
      Expr::Comparison { operands, .. } => operands.first()?,
      Expr::BinaryOp {
        op: BinaryOperator::And | BinaryOperator::Or,
        left,
        ..
      } => left,
      Expr::UnaryOp {
        op: UnaryOperator::Not,
        operand,
      } => operand,
      Expr::FunctionCall { name, args }
        if matches!(name.as_str(), "And" | "Or" | "Not") =>
      {
        args.first()?
      }
      _ => return None,
    };
    Some(first_side(side).unwrap_or(side))
  }
  let side = first_side(args.first()?)?.clone();
  let mut own = vec![side];
  own.extend_from_slice(&args[1..]);
  Some(unevaluated(name, &own))
}
