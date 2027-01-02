//! The parameter constraints of the parametric distributions.
//!
//! One table gives, for every distribution and argument pattern, the
//! conditions its parameters must satisfy in the order wolframscript checks
//! them. It is the single source for the messages of a distribution with an
//! invalid parameter (`NormalDistribution::posprm`), for
//! `DistributionParameterQ` and for `DistributionParameterAssumptions`.

use crate::InterpreterError;
use crate::functions::math_ast::{try_eval_to_f64, try_extract_complex_float};
use crate::functions::predicate_ast::is_numeric_q;
use crate::helpers::{call, id_expr, unevaluated};
use crate::syntax::{Expr, MessagePiece};

/// A condition on the parameters of a distribution; the numbers are the
/// 0-based slots of the row's argument pattern.
enum Condition {
  Real(usize),
  Int(usize),
  PosInt(usize),
  NonNegInt(usize),
  Pos(usize),
  NonNeg(usize),
  /// `0 <= p <= 1`
  Prob(usize),
  /// `0 < p <= 1`
  PosProb(usize),
  /// `0 < p < 1`
  OpenProb(usize),
  /// `0 <= p < 1`
  SubProb(usize),
  /// `-1 < r < 1`
  Corr(usize),
  /// The slot's relation to an expression in the slot letters.
  Rel(usize, &'static str, &'static str),
  /// A condition reported for the distribution as a whole.
  Cond(&'static str),
  /// Lists of positive numbers, of non-negative numbers with sum 1, of
  /// non-negative numbers with a sum below 1 and of non-negative integers.
  VPos(usize),
  VProb(usize),
  VSub(usize),
  VInt(usize),
  /// Pairs of positive and of real numbers.
  Pos2(usize),
  Real2(usize),
  /// The first slot counts draws from the population listed in the second.
  Drawn(usize, usize),
  /// A symmetric positive definite matrix.
  PosDef(usize),
}
use Condition::{
  Cond, Corr, Drawn, Int, NonNeg, NonNegInt, OpenProb, Pos, Pos2, PosDef,
  PosInt, PosProb, Prob, Real, Real2, Rel, SubProb, VInt, VPos, VProb, VSub,
};

/// Distribution names without their `Distribution` suffix, the argument
/// pattern and the conditions.
type Row = (&'static [&'static str], &'static str, &'static [Condition]);

const TABLE: &[Row] = &[
  (
    &[
      "Normal",
      "Uniform",
      "Cauchy",
      "Laplace",
      "Triangular",
      "Gumbel",
      "Logistic",
      "ExtremeValue",
      "ArcSin",
      "Sech",
      "Moyal",
      "Landau",
    ],
    "",
    &[],
  ),
  (
    &[
      "Exponential",
      "Poisson",
      "StudentT",
      "ChiSquare",
      "Rayleigh",
      "Zipf",
      "HalfNormal",
      "Chi",
      "InverseChiSquare",
      "ExponentialPower",
      "Maxwell",
      "WignerSemicircle",
      "Lindley",
      "WaringYule",
      "MarchenkoPastur",
    ],
    "a",
    &[Pos(0)],
  ),
  (
    &[
      "Bates",
      "UniformSum",
      "GaussianUnitaryMatrix",
      "GaussianOrthogonalMatrix",
    ],
    "a",
    &[PosInt(0)],
  ),
  (&["Hypoexponential", "Dirichlet"], "v", &[VPos(0)]),
  (&["SkewNormal", "TukeyLambda"], "a", &[Real(0)]),
  (&["Bernoulli"], "a", &[Prob(0)]),
  (&["Geometric"], "a", &[PosProb(0)]),
  (&["Stable"], "a", &[Pos(0), Rel(0, "<=", "2")]),
  (&["LogSeries"], "a", &[Pos(0), Rel(0, "<", "1")]),
  (&["TsallisQGaussian"], "a", &[Rel(0, "<", "3")]),
  (&["Benford"], "a", &[Int(0), Cond("a >= 2")]),
  (
    &[
      "Gamma",
      "Beta",
      "Pareto",
      "Weibull",
      "FRatio",
      "InverseGamma",
      "InverseChiSquare",
      "Frechet",
      "InverseGaussian",
      "GompertzMakeham",
      "BetaPrime",
      "Power",
      "Nakagami",
      "Kumaraswamy",
      "LogLogistic",
      "BirnbaumSaunders",
      "K",
      "Skellam",
      "WaringYule",
      "MarchenkoPastur",
      "FisherZ",
    ],
    "a, b",
    &[Pos(0), Pos(1)],
  ),
  (
    &[
      "Normal",
      "LogNormal",
      "Cauchy",
      "Laplace",
      "Gumbel",
      "Logistic",
      "ExtremeValue",
      "MinStable",
      "MaxStable",
      "WignerSemicircle",
      "Levy",
      "Sech",
      "Suzuki",
      "Moyal",
      "Landau",
    ],
    "a, b",
    &[Real(0), Pos(1)],
  ),
  (
    &["GaussianUnitaryMatrix", "GaussianOrthogonalMatrix"],
    "a, b",
    &[Pos(0), PosInt(1)],
  ),
  (&["Binomial"], "a, b", &[NonNegInt(0), Prob(1)]),
  (&["Multinomial"], "a, v", &[PosInt(0), VProb(1)]),
  (&["NegativeBinomial"], "a, b", &[NonNeg(0), PosProb(1)]),
  (&["NoncentralStudentT"], "a, b", &[Pos(0), Real(1)]),
  (&["Erlang"], "a, b", &[PosInt(0), Pos(1)]),
  (&["Zipf"], "a, b", &[Pos(1), PosInt(0)]),
  (
    &["Stable"],
    "a, b",
    &[
      Pos(0),
      Rel(0, "<=", "2"),
      Rel(1, ">=", "-1"),
      Rel(1, "<=", "1"),
    ],
  ),
  (&["MultivariatePoisson"], "a, v", &[Pos(0), VPos(1)]),
  (
    &["MultivariateHypergeometric"],
    "a, v",
    &[PosInt(0), VInt(1), Drawn(0, 1)],
  ),
  (&["Rice"], "a, b", &[NonNeg(0), Pos(1)]),
  (&["Pascal"], "a, b", &[PosInt(0), PosProb(1)]),
  (&["NoncentralChiSquare"], "a, b", &[Pos(0), NonNeg(1)]),
  (&["NegativeMultinomial"], "a, v", &[Pos(0), VSub(1)]),
  (&["PolyaAeppli"], "a, b", &[Pos(0), OpenProb(1)]),
  (
    &["HotellingTSquare"],
    "a, b",
    &[Pos(0), Pos(1), Rel(1, ">", "-1 + a")],
  ),
  (&["VonMises"], "a, b", &[Real(0), NonNeg(1)]),
  (&["Hoyt"], "a, b", &[PosProb(0), Pos(1)]),
  (&["PoissonConsul"], "a, b", &[Pos(0), SubProb(1)]),
  (
    &["BorelTanner"],
    "a, b",
    &[Pos(0), Rel(0, "<", "1"), PosInt(1)],
  ),
  (
    &["BenktanderWeibull"],
    "a, b",
    &[Pos(0), Pos(1), Rel(1, "<=", "1")],
  ),
  (
    &["BenktanderGibrat"],
    "a, b",
    &[Pos(0), Pos(1), Rel(1, "<=", "(a*(1 + a))/2")],
  ),
  (
    &["Triangular", "ArcSin"],
    "{a, b}",
    &[Real(0), Real(1), Rel(1, ">", "a")],
  ),
  (
    &["Uniform"],
    "{a, b}",
    &[Real(0), Real(1), Rel(0, "<", "b")],
  ),
  (
    &["DiscreteUniform"],
    "{a, b}",
    &[Int(0), Int(1), Rel(1, ">=", "a")],
  ),
  (
    &[
      "Pareto",
      "Weibull",
      "Frechet",
      "InverseGaussian",
      "ExpGamma",
    ],
    "a, b, c",
    &[Pos(0), Pos(1), Real(2)],
  ),
  (
    &[
      "Dagum",
      "BetaPrime",
      "SinghMaddala",
      "NoncentralBeta",
      "BetaNegativeBinomial",
    ],
    "a, b, c",
    &[Pos(0), Pos(1), Pos(2)],
  ),
  (
    &["SkewNormal", "MinStable", "MaxStable"],
    "a, b, c",
    &[Real(0), Pos(1), Real(2)],
  ),
  (
    &["NoncentralFRatio", "LogGamma"],
    "a, b, c",
    &[Pos(0), Pos(1), NonNeg(2)],
  ),
  (&["StudentT"], "a, b, c", &[Real(0), Pos(1), Pos(2)]),
  (
    &["Hypergeometric"],
    "a, b, c",
    &[
      NonNegInt(0),
      NonNegInt(1),
      PosInt(2),
      Rel(2, ">=", "a"),
      Rel(2, ">=", "b"),
    ],
  ),
  (
    &["Stable"],
    "a, b, c",
    &[
      Pos(0),
      Rel(0, "<=", "2"),
      Rel(1, ">=", "-1"),
      Rel(1, "<=", "1"),
      Real(2),
    ],
  ),
  (&["Rice"], "a, b, c", &[Pos(0), NonNeg(1), Pos(2)]),
  (
    &["BetaBinomial"],
    "a, b, c",
    &[NonNegInt(2), Pos(0), Pos(1)],
  ),
  (&["ExponentialPower"], "a, b, c", &[Pos(0), Real(1), Pos(2)]),
  (&["TukeyLambda"], "a, b, c", &[Real(0), Real(1), Pos(2)]),
  (
    &["Benini"],
    "a, b, c",
    &[NonNeg(0), NonNeg(1), Pos(2), Rel(0, ">", "-b")],
  ),
  (
    &["TsallisQGaussian"],
    "a, b, c",
    &[Real(0), Pos(1), Rel(2, "<", "3")],
  ),
  (
    &["Davis"],
    "a, b, c",
    &[Pos(0), NonNeg(2), Rel(1, ">", "1")],
  ),
  (
    &["Bates", "UniformSum"],
    "a, {b, c}",
    &[PosInt(0), Real(1), Real(2), Rel(1, "<", "c")],
  ),
  (
    &["Triangular"],
    "{a, b}, c",
    &[
      Real(0),
      Real(1),
      Rel(1, ">=", "c"),
      Rel(0, "<=", "c"),
      Rel(1, ">", "a"),
    ],
  ),
  (
    &["PERT"],
    "{a, b}, c",
    &[
      Real(2),
      Rel(1, ">", "c"),
      Rel(0, "<", "c"),
      Rel(1, ">", "a"),
    ],
  ),
  (
    &["Gamma", "Pareto", "InverseGamma"],
    "a, b, c, d",
    &[Pos(0), Pos(1), Pos(2), Real(3)],
  ),
  (
    &["GompertzMakeham", "NoncentralFRatio"],
    "a, b, c, d",
    &[Pos(0), Pos(1), NonNeg(2), NonNeg(3)],
  ),
  (
    &["Beckmann"],
    "a, b, c, d",
    &[Real(0), Real(1), Pos(2), Pos(3)],
  ),
  (
    &["Stable"],
    "a, b, c, d",
    &[
      Pos(0),
      Rel(0, "<=", "2"),
      Rel(1, ">=", "-1"),
      Rel(1, "<=", "1"),
      Real(2),
      Pos(3),
    ],
  ),
  (
    &["Hyperbolic"],
    "a, b, c, d",
    &[Pos(0), Real(1), Cond("-a < b < a"), Pos(2), Real(3)],
  ),
  (
    &["BetaPrime"],
    "a, b, c, d",
    &[Pos(0), Pos(1), Pos(2), Pos(3)],
  ),
  (
    &["VarianceGamma"],
    "a, b, c, d",
    &[Pos(0), Pos(1), Real(2), Cond("-b < c < b"), Real(3)],
  ),
  (
    &["Meixner"],
    "a, b, c, d",
    &[Pos(0), Pos(3), Real(1), Cond("-Pi < b < Pi"), Real(2)],
  ),
  (
    &["PERT"],
    "{a, b}, c, d",
    &[
      Real(2),
      Real(3),
      Rel(1, ">", "c"),
      Rel(0, "<", "c"),
      Rel(1, ">", "a"),
      NonNeg(3),
    ],
  ),
  (
    &["Beckmann"],
    "a, b, c, d, e",
    &[Real(0), Real(1), Pos(2), Pos(3), Corr(4)],
  ),
  (
    &["Hyperbolic"],
    "a, b, c, d, e",
    &[
      Real(0),
      Pos(1),
      Real(2),
      Cond("-b < c < b"),
      Pos(3),
      Real(4),
    ],
  ),
  (
    &["Wakeby"],
    "a, b, c, d, e",
    &[Pos(0), Pos(1), Pos(2), Pos(3), Real(4)],
  ),
  (
    &["Johnson"],
    "t, a, b, c, d",
    &[Real(1), Pos(2), Real(3), Pos(4)],
  ),
  (
    &["Stable"],
    "t, a, b, c, d",
    &[
      Pos(1),
      Rel(1, "<=", "2"),
      Rel(2, ">=", "-1"),
      Rel(2, "<=", "1"),
      Real(3),
      Pos(4),
    ],
  ),
  (&["Multinormal"], "u, m", &[PosDef(1)]),
  (&["Binormal"], "a", &[Corr(0)]),
  (&["Binormal"], "v, a", &[Pos2(0), Corr(1)]),
  (&["Binormal"], "u, v, a", &[Real2(0), Pos2(1), Corr(2)]),
];

/// The parameters of a distribution matched against its row.
struct Parameters {
  conditions: &'static [Condition],
  /// The slot letters with their values and positions (`2`, `{1, 2}`).
  slots: Vec<(&'static str, Expr, String)>,
}

enum Lookup {
  /// The table says nothing about this distribution.
  Unknown,
  /// A distribution of the table with arguments of no known pattern.
  Mismatch,
  Found(Parameters),
}

fn lookup(name: &str, args: &[Expr]) -> Lookup {
  let Some(short) = name.strip_suffix("Distribution") else {
    return Lookup::Unknown;
  };
  let mut known = false;
  for (names, pattern, conditions) in TABLE {
    if !names.contains(&short) {
      continue;
    }
    known = true;
    if let Some(slots) = match_pattern(pattern, args) {
      return Lookup::Found(Parameters { conditions, slots });
    }
  }
  if known {
    Lookup::Mismatch
  } else {
    Lookup::Unknown
  }
}

fn match_pattern(
  pattern: &'static str,
  args: &[Expr],
) -> Option<Vec<(&'static str, Expr, String)>> {
  let mut slots = Vec::new();
  let mut rest = pattern;
  let mut position = 0;
  while !rest.is_empty() {
    position += 1;
    let arg = args.get(position - 1)?;
    if let Some(inner) = rest.strip_prefix('{') {
      let end = inner.find('}')?;
      let letters: Vec<&'static str> = inner[..end].split(", ").collect();
      let Expr::List(items) = arg else {
        return None;
      };
      // A box `{{a, b}, {c, d}}` has no slots of its own.
      if items.len() != letters.len()
        || items.iter().any(|i| matches!(i, Expr::List(_)))
      {
        return None;
      }
      for (k, (letter, item)) in letters.into_iter().zip(items).enumerate() {
        slots.push((
          letter,
          item.clone(),
          format!("{{{position}, {}}}", k + 1),
        ));
      }
      rest = &inner[end + 1..];
    } else {
      let end = rest.find(", ").unwrap_or(rest.len());
      slots.push((&rest[..end], arg.clone(), position.to_string()));
      rest = &rest[end..];
    }
    rest = rest.strip_prefix(", ").unwrap_or(rest);
  }
  (position == args.len()).then_some(slots)
}

/// What is known about a parameter: a symbolic one satisfies every
/// condition, a number has a value, and anything else (a complex number, an
/// infinity, a list) satisfies none.
enum Known {
  Symbolic,
  Number(f64),
  Other,
}

fn known(e: &Expr) -> Known {
  if matches!(e, Expr::List(_))
    || crate::functions::math_ast::infinity_direction(e).is_some()
  {
    return Known::Other;
  }
  if !is_numeric_q(e) {
    return Known::Symbolic;
  }
  match (try_eval_to_f64(e), try_extract_complex_float(e)) {
    (Some(v), _) => Known::Number(v),
    (None, Some((_, im))) if im != 0.0 => Known::Other,
    _ => Known::Symbolic,
  }
}

impl Parameters {
  /// The slot letters of `text` replaced by the parameters, evaluated.
  fn expression(&self, text: &str) -> Option<Expr> {
    let e = crate::syntax::string_to_expr(text).ok()?;
    let bindings: Vec<(&str, &Expr)> =
      self.slots.iter().map(|(l, v, _)| (*l, v)).collect();
    let e = crate::syntax::substitute_variables(&e, &bindings);
    crate::evaluator::evaluate_expr_to_expr(&e).ok()
  }

  /// The first violated condition: the slot at fault (none for the
  /// distribution as a whole), the message tag and the requirement.
  fn violation(&self) -> Option<(Option<usize>, &'static str, String)> {
    for condition in self.conditions {
      let number =
        |i: usize, ok: &dyn Fn(f64) -> bool| match known(&self.slots[i].1) {
          Known::Symbolic => true,
          Known::Number(v) => ok(v),
          Known::Other => false,
        };
      let integer = |i: usize, ok: &dyn Fn(f64) -> bool| {
        let value = &self.slots[i].1;
        matches!(known(value), Known::Symbolic)
          || (matches!(value, Expr::Integer(_) | Expr::BigInteger(_))
            && number(i, ok))
      };
      let items = |i: usize,
                   ok: &dyn Fn(&Expr, f64) -> bool,
                   sum: &dyn Fn(f64) -> bool| {
        let Expr::List(items) = &self.slots[i].1 else {
          return false;
        };
        let mut total = Some(0.0);
        !items.is_empty()
          && items.iter().all(|e| match known(e) {
            Known::Symbolic => {
              total = None;
              true
            }
            Known::Number(v) => {
              total = total.map(|t| t + v);
              ok(e, v)
            }
            Known::Other => false,
          })
          && total.is_none_or(sum)
      };
      let pair = |i: usize| !matches!(&self.slots[i].1, Expr::List(items) if items.len() != 2);
      let any = |_: f64| true;
      let (slot, tag, holds, requirement) = match condition {
        Real(i) => (*i, "realprm", number(*i, &any), "real"),
        Int(i) => (*i, "intprm", integer(*i, &any), "an integer"),
        PosInt(i) => (
          *i,
          "pintprm",
          integer(*i, &|v| v > 0.0),
          "a positive integer",
        ),
        NonNegInt(i) => (
          *i,
          "nnintprm",
          integer(*i, &|v| v >= 0.0),
          "a non-negative integer",
        ),
        Pos(i) => (*i, "posprm", number(*i, &|v| v > 0.0), "positive"),
        NonNeg(i) => (*i, "nnegprm", number(*i, &|v| v >= 0.0), "non-negative"),
        Prob(i) => (
          *i,
          "probprm",
          number(*i, &|v| (0.0..=1.0).contains(&v)),
          "between 0 and 1 inclusive",
        ),
        PosProb(i) => (
          *i,
          "pprobprm",
          number(*i, &|v| v > 0.0 && v <= 1.0),
          "positive and less than or equal to 1",
        ),
        OpenProb(i) => (
          *i,
          "sprobprm",
          number(*i, &|v| v > 0.0 && v < 1.0),
          "positive and less than 1",
        ),
        SubProb(i) => (
          *i,
          "nuprobprm",
          number(*i, &|v| (0.0..1.0).contains(&v)),
          "non-negative and less than 1",
        ),
        Corr(i) => (
          *i,
          "corprm",
          number(*i, &|v| v > -1.0 && v < 1.0),
          "greater than -1 and less than 1",
        ),
        VPos(i) => (
          *i,
          "vrpos",
          items(*i, &|_, v| v > 0.0, &any),
          "a list of positive numbers",
        ),
        VProb(i) => (
          *i,
          "vprobprm",
          items(*i, &|_, v| (0.0..=1.0).contains(&v), &|t| {
            (t - 1.0).abs() < 1e-9
          }),
          "a list of non-negative numbers summing to 1",
        ),
        VSub(i) => (
          *i,
          "vssprobprm",
          items(*i, &|_, v| v >= 0.0, &|t| t < 1.0),
          "a list of non-negative numbers summing to less than 1",
        ),
        VInt(i) => (
          *i,
          "vnnintprm",
          items(
            *i,
            &|e, v| {
              v >= 0.0 && matches!(e, Expr::Integer(_) | Expr::BigInteger(_))
            },
            &any,
          ),
          "a list of non-negative integers",
        ),
        Pos2(i) => (
          *i,
          "vrposln",
          pair(*i) && items(*i, &|_, v| v > 0.0, &any),
          "a length 2 list of positive numbers",
        ),
        Real2(i) => (
          *i,
          "vrlnprm",
          pair(*i) && items(*i, &|_, _| true, &any),
          "a length 2 list of real numbers",
        ),
        Rel(i, op, bound) => {
          let Some(bound) = self.expression(bound) else {
            continue;
          };
          // (A symbol is neither less nor greater than itself.)
          let same = matches!(*op, "<" | ">")
            && matches!(known(&bound), Known::Symbolic)
            && crate::evaluator::expr_equal(&self.slots[*i].1, &bound);
          let (Known::Number(v), Known::Number(b)) = (if same {
            (Known::Number(0.0), Known::Number(0.0))
          } else {
            (known(&self.slots[*i].1), known(&bound))
          }) else {
            continue;
          };
          let (tag, holds, words) = match *op {
            "<" => ("lss", v < b, "less than"),
            "<=" => ("lsseq", v <= b, "less than or equal to"),
            ">" => ("grt", v > b, "greater than"),
            _ => ("grteq", v >= b, "greater than or equal to"),
          };
          if holds {
            continue;
          }
          let bound = crate::syntax::expr_to_output(&bound);
          return Some((Some(*i), tag, format!("{words} {bound}")));
        }
        PosDef(i) => (
          *i,
          "posdefprm",
          !self.not_positive_definite(*i),
          "a symmetric positive definite matrix",
        ),
        Drawn(count, population) => {
          let total = match &self.slots[*population].1 {
            Expr::List(items) => items
              .iter()
              .map(try_eval_to_f64)
              .try_fold(0.0, |t, v| Some(t + v?)),
            _ => None,
          };
          if let (Some(total), Some(count)) =
            (total, try_eval_to_f64(&self.slots[*count].1))
            && total < count
          {
            return Some((None, "bprm", String::new()));
          }
          continue;
        }
        Cond(text) => {
          let holds = self.expression(text);
          if matches!(&holds, Some(Expr::Identifier(b)) if b == "False") {
            return Some((None, "bprm", String::new()));
          }
          continue;
        }
      };
      if !holds {
        return Some((Some(slot), tag, requirement.to_string()));
      }
    }
    None
  }

  /// Whether the matrix in slot `i` is numeric and not symmetric positive
  /// definite (a ragged one included).
  fn not_positive_definite(&self, i: usize) -> bool {
    let matrix = &self.slots[i].1;
    let numeric = matches!(matrix, Expr::List(rows)
      if rows.iter().all(|r| matches!(r, Expr::List(row)
        if row.iter().all(is_numeric_q))));
    let ragged = matches!(matrix, Expr::List(rows)
      if rows.iter().any(|r| matches!(r, Expr::List(row)
        if row.len() != rows.len())));
    let lopsided = || {
      matches!(
        crate::evaluator::evaluate_function_call_ast(
          "SymmetricMatrixQ",
          std::slice::from_ref(matrix),
        ),
        Ok(Expr::Identifier(ref s)) if s == "False"
      )
    };
    numeric
      && (ragged
        || lopsided()
        || matches!(
          crate::evaluator::evaluate_function_call_ast(
            "PositiveDefiniteMatrixQ",
            std::slice::from_ref(matrix),
          ),
          Ok(Expr::Identifier(ref b)) if b == "False"
        ))
  }

  fn assumptions(&self) -> Result<Expr, InterpreterError> {
    let zero = || Expr::Integer(0);
    let one = || Expr::Integer(1);
    let element =
      |e: Expr, domain: &str| vec![call("Element", vec![e, id_expr(domain)])];
    let mut all = Vec::new();
    for condition in self.conditions {
      let value = |i: &usize| self.slots[*i].1.clone();
      let items = |i: &usize| match &self.slots[*i].1 {
        Expr::List(items) => items.to_vec(),
        other => vec![other.clone()],
      };
      let each = |i: &usize, head: &str| -> Vec<Expr> {
        items(i)
          .into_iter()
          .map(|e| call(head, vec![e, zero()]))
          .collect()
      };
      let sum = |i: &usize| call("Plus", items(i));
      let alternatives = |i: &usize| call("Alternatives", items(i));
      all.extend(match condition {
        Real(i) => element(value(i), "Reals"),
        Int(i) => element(value(i), "Integers"),
        PosInt(i) => {
          let mut both = element(value(i), "Integers");
          both.push(call("Greater", vec![value(i), zero()]));
          both
        }
        NonNegInt(i) => {
          let mut both = element(value(i), "Integers");
          both.push(call("GreaterEqual", vec![value(i), zero()]));
          both
        }
        Pos(i) => vec![call("Greater", vec![value(i), zero()])],
        NonNeg(i) => vec![call("GreaterEqual", vec![value(i), zero()])],
        Prob(i) => vec![call("LessEqual", vec![zero(), value(i), one()])],
        OpenProb(i) => vec![call("Less", vec![zero(), value(i), one()])],
        PosProb(i) | SubProb(i) => {
          let (low, high) = match condition {
            PosProb(_) => ("Less", "LessEqual"),
            _ => ("LessEqual", "Less"),
          };
          vec![call(
            "Inequality",
            vec![zero(), id_expr(low), value(i), id_expr(high), one()],
          )]
        }
        Corr(i) => {
          vec![call("Less", vec![Expr::Integer(-1), value(i), one()])]
        }
        Rel(i, op, bound) => {
          let head = match *op {
            "<" => "Less",
            "<=" => "LessEqual",
            ">" => "Greater",
            _ => "GreaterEqual",
          };
          self
            .expression(bound)
            .map(|bound| call(head, vec![value(i), bound]))
            .into_iter()
            .collect()
        }
        Cond(text) => self.expression(text).into_iter().collect(),
        VPos(i) | Pos2(i) => each(i, "Greater"),
        VProb(i) => {
          let mut parts = each(i, "GreaterEqual");
          parts.push(call("Equal", vec![sum(i), one()]));
          parts
        }
        VSub(i) => {
          let mut parts = each(i, "GreaterEqual");
          parts.push(call("Less", vec![sum(i), one()]));
          parts
        }
        VInt(i) => {
          let mut parts = element(alternatives(i), "Integers");
          parts.extend(each(i, "GreaterEqual"));
          parts
        }
        Drawn(count, population) => {
          vec![call("GreaterEqual", vec![sum(population), value(count)])]
        }
        // No condition on the entries is spelled out; a numeric matrix
        // that is not positive definite makes the assumptions `False`.
        PosDef(i) if self.not_positive_definite(*i) => {
          vec![id_expr("False")]
        }
        PosDef(_) => vec![],
        Real2(i) => element(alternatives(i), "Reals"),
      });
    }
    crate::evaluator::evaluate_expr_to_expr(&call("And", all))
  }
}

/// Whether `dist` cannot be the lifetime of a component, under the message of
/// `StandbyDistribution`.
fn rejects_as_lifetime(dist: &Expr) -> bool {
  let negative = match dist {
    Expr::FunctionCall { name, args } if is_distribution_name(name) => {
      if crate::functions::math_ast::is_discrete_distribution(dist) {
        None
      } else {
        let start = match (name.as_str(), &args[..]) {
          ("CauchyDistribution", _) => {
            Some(crate::helpers::neg(id_expr("Infinity")))
          }
          ("UniformDistribution", [Expr::List(range)]) => {
            range.first().cloned()
          }
          _ => super::exact_expectation::continuous_support(name, args)
            .map(|(start, _)| start),
        };
        let Some(start) =
          start.and_then(|s| crate::evaluator::evaluate_expr_to_expr(&s).ok())
        else {
          return false;
        };
        if crate::functions::calculus_ast::is_negative_infinity(&start)
          || try_eval_to_f64(&start).is_some_and(|s| s < 0.0)
        {
          Some(start)
        } else {
          return false;
        }
      }
    }
    _ => None,
  };
  crate::emit_message(&match &negative {
    Some(start) => crate::syntax::format_message_slots(
      "StandbyDistribution::negdom: The lower domain boundary {} of {} is \
       negative.",
      &[start, dist],
    ),
    None => crate::syntax::format_message_with_expr(
      "StandbyDistribution::noncont: ",
      dist,
      " is not a continuous univariate lifetime distribution.",
    ),
  });
  true
}

/// Report the first parameter of `dist` that is out of range, the way
/// wolframscript does. Returns `true` when there is one, in which case the
/// call that would have used the distribution stays unevaluated. A mixture
/// is checked by its components.
pub(crate) fn reject_bad_distribution_params(dist: &Expr) -> bool {
  let Expr::FunctionCall { name, args } = dist else {
    return false;
  };
  // (The distribution itself has reported a wrong number of parameters.)
  if name.ends_with("Distribution")
    && !crate::evaluator::dispatch::arg_count::takes_arg_count(name, args.len())
  {
    return true;
  }
  // The distributions that others are made of.
  let parts: &[Expr] = match (name.as_str(), args.as_slice()) {
    ("CompoundPoissonDistribution", [_, jumps]) => std::slice::from_ref(jumps),
    ("ProductDistribution", factors) => factors,
    ("CensoredDistribution", [_, inner]) => std::slice::from_ref(inner),
    _ => &[],
  };
  if parts.iter().any(reject_bad_distribution_params) {
    return true;
  }
  // A uniform distribution on a list that is neither a range nor a box.
  if is_uniform_on_other_list(name, args) {
    return true;
  }
  if name == "TruncatedDistribution"
    && let [_, inner] = args.as_slice()
    && reject_bad_distribution_params(inner)
  {
    crate::emit_message(&crate::syntax::format_message_slots(
      "TruncatedDistribution::invarg1: The first argument of {} is expected \
       to be a valid truncation specification for the distribution {}.",
      &[dist, inner],
    ));
    return true;
  }
  // Bounds in the wrong order.
  if let ("TruncatedDistribution" | "CensoredDistribution", [bounds, inner]) =
    (name.as_str(), args.as_slice())
    && let Expr::List(ends) = bounds
    && let [a, b] = &ends[..]
    && let (Some(a), Some(b)) = (try_eval_to_f64(a), try_eval_to_f64(b))
    && (a > b || a == b && name == "TruncatedDistribution")
  {
    let kind = if name == "TruncatedDistribution" {
      "truncation"
    } else {
      "censoring"
    };
    crate::emit_message(&crate::syntax::format_message_slots(
      &format!(
        "{name}::invarg1: The first argument of {{}} is expected to be a \
         valid {kind} specification for the distribution {{}}."
      ),
      &[dist, inner],
    ));
    return true;
  }
  if name == "TriangularDistribution"
    && let [ends @ Expr::List(bounds), mode @ Expr::List(_)] = args.as_slice()
    && let [_, high] = &bounds[..]
    && !matches!(ends, Expr::List(b) if b.iter().any(|e| matches!(e, Expr::List(_))))
  {
    // (The distribution has reported it, and its property does so again.)
    let _unsettled = crate::UnsettledMessages::new();
    crate::emit_message(&crate::syntax::format_message_slots(
      "TriangularDistribution::arg2: The second argument {} is expected to \
       be a number or symbol.",
      &[mode],
    ));
    crate::emit_message(
      &crate::syntax::format_message_slots(
        "TriangularDistribution::grteq: Parameter {} at position {1, 2} in {} \
       is expected to be greater than or equal to {}."
          .replace("{1, 2}", "\u{1}")
          .as_str(),
        &[high, dist, mode],
      )
      .replace('\u{1}', "{1, 2}"),
    );
    return true;
  }
  if name == "MultinormalDistribution"
    && let [means, _] = args.as_slice()
    && match means {
      Expr::List(m) => m.iter().any(|e| matches!(e, Expr::List(_))),
      other => crate::functions::predicate_ast::is_numeric_q(other),
    }
  {
    crate::emit_message(&crate::syntax::format_message_slots(
      "MultinormalDistribution::vrprm: The value {} at position 1 in {} is \
       expected to be a list of real numbers.",
      &[means, dist],
    ));
    return true;
  }
  if name == "MultinormalDistribution"
    && let [means @ Expr::List(m), covariance @ Expr::List(rows)] =
      args.as_slice()
    && m.len() != rows.len()
    && rows
      .iter()
      .all(|r| matches!(r, Expr::List(r) if r.len() == rows.len()))
  {
    crate::emit_message(&crate::syntax::format_message_slots(
      "MultinormalDistribution::eqln: The values {} and {} at positions 1 and \
       2 in {} are expected to have the same length.",
      &[means, covariance, dist],
    ));
    return true;
  }
  use crate::functions::math_ast::has_nonreal_numeric_value as nonreal;
  if name == "MultinormalDistribution"
    && let [means @ Expr::List(m), _] = args.as_slice()
    && m.iter().any(nonreal)
  {
    crate::emit_message(&crate::syntax::format_message_slots(
      "MultinormalDistribution::vrprm: The value {} at position 1 in {} is \
       expected to be a list of real numbers.",
      &[means, dist],
    ));
    return true;
  }
  // One bound that is a list of its own is no range.
  if matches!(
    name.as_str(),
    "UniformDistribution" | "DiscreteUniformDistribution"
  ) && let [Expr::List(bounds)] = args.as_slice()
    && let [low, high] = &bounds[..]
    && matches!(low, Expr::List(_)) != matches!(high, Expr::List(_))
  {
    return true;
  }
  // The parametrization is the first or the second one.
  if name == "StableDistribution"
    && let [kind, _, _, _, _] = args.as_slice()
    && !matches!(try_eval_to_f64(kind), Some(k) if k == 0.0 || k == 1.0)
  {
    return true;
  }
  if name == "StandbyDistribution"
    && let [first, Expr::List(spares)] = args.as_slice()
    && std::iter::once(first)
      .chain(spares)
      .any(rejects_as_lifetime)
  {
    return true;
  }
  // A covariance that is no matrix.
  if name == "MultinormalDistribution"
    && let [Expr::List(_), covariance] = args.as_slice()
    && (matches!(covariance, Expr::Identifier(_))
      || matches!(covariance, Expr::List(rows)
      if rows.iter().any(|r| match r {
        Expr::List(row) => row.iter().any(nonreal),
        _ => true,
      })))
  {
    crate::emit_message(&crate::syntax::format_message_slots(
      "MultinormalDistribution::posdefprm: The value {} at position 2 in {} \
       is expected to be a symmetric positive definite matrix.",
      &[covariance, dist],
    ));
    return true;
  }
  if name == "MixtureDistribution" {
    return matches!(args.as_slice(), [_, Expr::List(components)]
      if components.iter().any(reject_bad_distribution_params));
  }
  let Lookup::Found(parameters) = lookup(name, args) else {
    return false;
  };
  let Some((slot, tag, requirement)) = parameters.violation() else {
    return false;
  };
  // (Nothing is said about the count of this one.)
  if name == "UniformSumDistribution" && slot == Some(0) {
    return true;
  }
  // (Nor about a pair of numbers that is none.)
  if matches!(tag, "vrlnprm" | "vrposln")
    && !matches!(slot.and_then(|i| args.get(i)), Some(Expr::List(pair))
      if pair.len() == 2)
  {
    return true;
  }
  let text = |s: String| MessagePiece::Text(s);
  let Some(slot) = slot else {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      &format!("{name}::{tag}: The parameters of distribution "),
      dist,
      " are not valid. Use DistributionParameterAssumptions to obtain the \
       parameter assumptions.",
    ));
    return true;
  };
  let (_, value, position) = &parameters.slots[slot];
  // The list-valued parameters are called values.
  let word = if tag.starts_with('v') || tag == "posdefprm" {
    "The value"
  } else {
    "Parameter"
  };
  crate::emit_message(&crate::syntax::format_message_pieces(&[
    text(format!("{name}::{tag}: {word} ")),
    MessagePiece::Expr(value),
    text(format!(" at position {position} in ")),
    MessagePiece::Expr(dist),
    text(format!(" is expected to be {requirement}.")),
  ]));
  true
}

/// Whether a parameter of `dist` is out of range, without reporting it.
pub(crate) fn has_bad_parameters(dist: &Expr) -> bool {
  let Expr::FunctionCall { name, args } = dist else {
    return false;
  };
  matches!(lookup(name, args), Lookup::Found(p) if p.violation().is_some())
}

/// The 1-based argument positions a distribution requires to be strictly
/// positive.
pub(crate) fn positive_param_positions(
  name: &str,
  args: &[Expr],
) -> Vec<usize> {
  let Lookup::Found(parameters) = lookup(name, args) else {
    return Vec::new();
  };
  parameters
    .conditions
    .iter()
    .filter_map(|c| match c {
      Pos(i) => parameters.slots[*i].2.parse().ok(),
      _ => None,
    })
    .collect()
}

/// `DistributionParameterQ[dist]`; `None` for no distribution.
pub(crate) fn distribution_parameter_q(dist: &Expr) -> Option<bool> {
  let Expr::FunctionCall { name, args } = dist else {
    return None;
  };
  // (A wrong number of arguments has been reported.)
  if !is_distribution_name(name)
    || crate::evaluator::dispatch::arg_count::get_arg_count_range(name)
      .is_some_and(|(least, most)| !(least..=most).contains(&args.len()))
  {
    return None;
  }
  if is_uniform_on_other_list(name, args) {
    return None;
  }
  if reject_bad_distribution_params(dist) {
    return Some(false);
  }
  (!matches!(lookup(name, args), Lookup::Mismatch) || is_box(args))
    .then_some(true)
}

/// `UniformDistribution[{4}]`: neither a range nor a box.
fn is_uniform_on_other_list(name: &str, args: &[Expr]) -> bool {
  name == "UniformDistribution"
    && matches!(args, [Expr::List(bounds)] if bounds.len() != 2)
    && !is_box(args)
}

/// The arguments of a uniform distribution on a box or a dimension count.
fn is_box(args: &[Expr]) -> bool {
  matches!(args, [Expr::Integer(n)] if *n > 0)
    || matches!(args, [Expr::List(sides)]
      if sides.iter().all(|s| matches!(s, Expr::List(_))))
}

/// `DistributionParameterAssumptions[dist]`: the conditions on the
/// parameters under which `dist` is a valid distribution.
pub(crate) fn distribution_parameter_assumptions(
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  if let [Expr::FunctionCall { name, args: params }] = args
    && let Lookup::Found(parameters) = lookup(name, params)
    // Which parametrization a stable distribution has must be known.
    && !(name == "StableDistribution"
      && params.len() == 5
      && !matches!(&params[0], Expr::Integer(0 | 1)))
  {
    return parameters.assumptions();
  }
  Ok(unevaluated("DistributionParameterAssumptions", args))
}

/// Whether `name` is the head of a distribution.
pub(crate) fn is_distribution_name(name: &str) -> bool {
  name.ends_with("Distribution")
    && crate::evaluator::functions::is_builtin_symbol(name)
}
