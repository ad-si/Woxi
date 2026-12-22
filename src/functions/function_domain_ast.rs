//! `FunctionDomain[f, x]`: where a function has a real (or finite complex)
//! value.
//!
//! Every function in `f` states where it is defined (`Log[u]` for `u > 0`,
//! `Tan[u]` off its poles). Conditions on the variable alone are brought into
//! intervals by `Reduce`; the ones with parameters or several variables stay
//! as they are.

use super::*;
use crate::evaluator::evaluate_expr_to_expr as evaluate;
use crate::functions::math_ast::try_eval_to_f64;
use crate::functions::predicate_ast::is_numeric_q;

/// Why a domain has no conditions to list.
enum NoConditions {
  /// The function has no real value anywhere.
  Nowhere,
  /// A function of unknown domain.
  Unknown,
}

struct Collector {
  vars: Vec<String>,
  complex: bool,
  /// `Element`-like statements: poles of periodic and factorial functions.
  poles: Vec<Expr>,
  /// Comparisons between functions of the variables.
  comparisons: Vec<Expr>,
}

fn compare(lhs: Expr, op: ComparisonOp, rhs: i128) -> Expr {
  Expr::Comparison {
    operands: vec![lhs, Expr::Integer(rhs)],
    operators: vec![op],
  }
}

fn integers() -> Expr {
  id_expr("Integers")
}

fn add_distinct(list: &mut Vec<Expr>, e: Expr) {
  if !list.iter().any(|o| crate::evaluator::expr_equal(o, &e)) {
    list.push(e);
  }
}

impl Collector {
  fn constant(&self, e: &Expr) -> bool {
    !self
      .vars
      .iter()
      .any(|v| crate::functions::polynomial_ast::expr_contains_identifier(e, v))
  }

  fn require(&mut self, u: &Expr, op: ComparisonOp, bound: i128) {
    add_distinct(&mut self.comparisons, compare(u.clone(), op, bound));
  }

  /// `u/Pi`, or `1/2 + u/Pi` when `shifted`, is no integer.
  fn off_lattice(&mut self, u: &Expr, shifted: bool) {
    let over_pi = div2(u.clone(), id_expr("Pi"));
    let position = if shifted {
      plus2(
        call("Rational", vec![Expr::Integer(1), Expr::Integer(2)]),
        over_pi,
      )
    } else {
      over_pi
    };
    let position = evaluate(&position).unwrap_or(position);
    add_distinct(
      &mut self.poles,
      call("NotElement", vec![position, integers()]),
    );
  }

  /// Not a pole of the gamma function: `u >= first` or `u` no integer.
  fn off_nonpositive_integers(&mut self, u: &Expr, first: i128) {
    let from = if self.complex {
      call1("Re", u.clone())
    } else {
      u.clone()
    };
    let positive = if first == 0 {
      compare(from, ComparisonOp::Greater, 0)
    } else {
      compare(from, ComparisonOp::GreaterEqual, first)
    };
    let positive = if self.complex || self.vars.len() > 1 {
      positive
    } else {
      self.reduced(&positive).unwrap_or(positive)
    };
    add_distinct(
      &mut self.poles,
      call(
        "Or",
        vec![positive, call("NotElement", vec![u.clone(), integers()])],
      ),
    );
  }

  /// `condition` in terms of the one variable.
  fn reduced(&self, condition: &Expr) -> Option<Expr> {
    crate::push_quiet();
    let reduced = evaluate(&call(
      "Reduce",
      vec![
        condition.clone(),
        id_expr(self.vars.first()?),
        id_expr("Reals"),
      ],
    ));
    crate::pop_quiet();
    reduced.ok().filter(
      |r| !matches!(r, Expr::FunctionCall { name, .. } if name == "Reduce"),
    )
  }

  fn power(
    &mut self,
    base: &Expr,
    exponent: &Expr,
  ) -> Result<(), NoConditions> {
    self.visit(base)?;
    self.visit(exponent)?;
    if self.constant(base) && self.constant(exponent) {
      return Ok(());
    }
    let value = try_eval_to_f64(exponent);
    if let (true, Some(value)) = (self.constant(exponent), value) {
      let whole = matches!(exponent, Expr::Integer(_));
      if whole && value > 0.0 {
        return Ok(());
      }
      if value < 0.0 && (whole || self.complex) {
        return self.nonzero(base);
      }
      if !self.complex {
        self.require(
          base,
          if value < 0.0 {
            ComparisonOp::Greater
          } else {
            ComparisonOp::GreaterEqual
          },
          0,
        );
      }
      return Ok(());
    }
    if self.complex {
      return if self.constant(base) && is_numeric_q(base) {
        Ok(())
      } else {
        Err(NoConditions::Unknown)
      };
    }
    if self.constant(base) && is_numeric_q(base) {
      match try_eval_to_f64(base) {
        Some(b) if b > 0.0 => {}
        Some(b) if b < 0.0 => {
          let whole = call("Element", vec![exponent.clone(), integers()]);
          add_distinct(&mut self.poles, whole);
        }
        _ => return Err(NoConditions::Unknown),
      }
      return Ok(());
    }
    let whole = || call("Element", vec![exponent.clone(), integers()]);
    let base_is = |op| compare(base.clone(), op, 0);
    let one_variable = self.vars.len() == 1
      && [base, exponent].iter().all(|e| {
        let mut symbols = Vec::new();
        crate::functions::polynomial_ast::constraint_variables(e, &mut symbols);
        symbols.iter().all(|s| *s == self.vars[0])
      });
    let condition = if one_variable {
      let Expr::Identifier(x) = exponent else {
        return Err(NoConditions::Unknown);
      };
      let x = id_expr(x);
      // A negative base has real powers with whole exponents only; zero has
      // positive ones.
      let positive = call(
        "Or",
        vec![
          base_is(ComparisonOp::Greater),
          call(
            "And",
            vec![
              base_is(ComparisonOp::GreaterEqual),
              compare(x.clone(), ComparisonOp::Greater, 0),
            ],
          ),
        ],
      );
      let at_integers = evaluate(&call(
        "Reduce",
        vec![base_is(ComparisonOp::Less), x, integers()],
      ))
      .map_err(|_| NoConditions::Unknown)?;
      let positive = self.reduced(&positive).ok_or(NoConditions::Unknown)?;
      match &at_integers {
        Expr::Identifier(f) if f == "False" => positive,
        _ => call("Or", vec![at_integers, positive]),
      }
    } else {
      call(
        "Or",
        vec![
          call("And", vec![whole(), base_is(ComparisonOp::NotEqual)]),
          call(
            "And",
            vec![
              whole(),
              compare(exponent.clone(), ComparisonOp::GreaterEqual, 1),
            ],
          ),
          call(
            "And",
            vec![
              base_is(ComparisonOp::GreaterEqual),
              compare(exponent.clone(), ComparisonOp::Greater, 0),
            ],
          ),
          base_is(ComparisonOp::Greater),
        ],
      )
    };
    add_distinct(&mut self.poles, condition);
    Ok(())
  }

  /// `e` is a denominator.
  fn nonzero(&mut self, e: &Expr) -> Result<(), NoConditions> {
    let factors: Vec<Expr> =
      crate::functions::polynomial_ast::collect_multiplicative_factors(e)
        .into_iter()
        .filter(|f| !self.constant(f))
        .collect();
    for factor in factors {
      match &factor {
        Expr::FunctionCall { name, args }
          if args.len() == 1 && (name == "Sin" || name == "Cos") =>
        {
          self.off_lattice(&args[0], name == "Cos");
        }
        // The cosecant's zeros don't exist, the tangent's are the sine's.
        Expr::FunctionCall { name, args }
          if args.len() == 1 && (name == "Tan" || name == "Cot") =>
        {
          self.off_lattice(&args[0], name == "Cot");
        }
        // The gamma function has no zeros, the exponential neither.
        Expr::FunctionCall { name, .. } if name == "Gamma" => {}
        _ => self.require(&factor, ComparisonOp::NotEqual, 0),
      }
    }
    Ok(())
  }

  fn visit(&mut self, e: &Expr) -> Result<(), NoConditions> {
    use ComparisonOp as Op;
    // `f'[x]` and `x == 1` are no functions of `x` with a known domain.
    if matches!(e, Expr::Comparison { .. } | Expr::CurriedCall { .. }) {
      return Err(NoConditions::Unknown);
    }
    if self.constant(e) {
      if self.complex {
        return Ok(());
      }
      let unreal = matches!(e, Expr::Identifier(s) if s == "Infinity" || s == "ComplexInfinity" || s == "Indeterminate" || s == "I")
        || (is_numeric_q(e) && try_eval_to_f64(e).is_none());
      return if unreal {
        Err(NoConditions::Nowhere)
      } else {
        Ok(())
      };
    }
    match e {
      Expr::Identifier(_) => return Ok(()),
      Expr::UnaryOp {
        op: UnaryOperator::Minus,
        operand,
      } => return self.visit(operand),
      Expr::BinaryOp { op, left, right } => match op {
        BinaryOperator::Plus
        | BinaryOperator::Minus
        | BinaryOperator::Times => {
          self.visit(left)?;
          return self.visit(right);
        }
        BinaryOperator::Divide => {
          self.visit(left)?;
          self.visit(right)?;
          return self.nonzero(right);
        }
        BinaryOperator::Power => return self.power(left, right),
        _ => return Err(NoConditions::Unknown),
      },
      _ => {}
    }
    if let Some(radicand) = crate::functions::math_ast::is_sqrt(e) {
      self.visit(radicand)?;
      if !self.complex {
        self.require(radicand, Op::GreaterEqual, 0);
      }
      return Ok(());
    }
    let Expr::FunctionCall { name, args } = e else {
      return Err(NoConditions::Unknown);
    };
    match (name.as_str(), args.as_slice()) {
      ("Plus" | "Times", _) => {
        return args.iter().try_for_each(|a| self.visit(a));
      }
      ("Power", [base, exponent]) => return self.power(base, exponent),
      ("Piecewise", [Expr::List(pieces), rest @ ..]) if !self.complex => {
        return self.piecewise(pieces, rest.first());
      }
      // The argument of a circular function that is real on the line.
      _ => {}
    }
    for a in args {
      self.visit(a)?;
    }
    let last = args.last().ok_or(NoConditions::Unknown)?;
    let small_integer =
      |e: &Expr, from: i128| matches!(e, Expr::Integer(n) if *n >= from);
    match (name.as_str(), args.len()) {
      // Real on the whole line and entire, or without isolated poles.
      (
        "Abs" | "Re" | "Im" | "Arg" | "Conjugate" | "Sign" | "Sin" | "Cos"
        | "Sinh" | "Cosh" | "Sinc" | "Erf" | "Erfc" | "Erfi" | "AiryAi"
        | "AiryBi" | "AiryAiPrime" | "AiryBiPrime" | "SinIntegral"
        | "SinhIntegral" | "FresnelS" | "FresnelC" | "DawsonF" | "Haversine"
        | "Exp" | "Floor" | "Ceiling" | "Round" | "IntegerPart"
        | "FractionalPart" | "UnitStep" | "UnitBox" | "UnitTriangle"
        | "RealAbs" | "RealSign",
        1,
      ) => {}
      ("Max" | "Min" | "UnitStep", _) => {}
      ("Mod" | "Floor" | "Ceiling" | "Round" | "Quotient", 2) => {}
      ("CubeRoot" | "Gudermannian", 1) if !self.complex => {}
      ("Surd", 2) if !self.complex => match last {
        Expr::Integer(n) if n % 2 == 0 => {
          self.require(&args[0], Op::GreaterEqual, 0);
        }
        Expr::Integer(_) => {}
        _ => return Err(NoConditions::Unknown),
      },
      ("Tan" | "Sec", 1) => self.off_lattice(last, true),
      ("Cot" | "Csc", 1) => self.off_lattice(last, false),
      ("Tanh" | "Sech" | "Coth" | "Csch", 1) => {
        let shifted = name == "Tanh" || name == "Sech";
        if self.complex {
          let turned = evaluate(&times(vec![
            Expr::Integer(-1),
            id_expr("I"),
            last.clone(),
          ]))
          .map_err(|_| NoConditions::Unknown)?;
          self.off_lattice(&turned, shifted);
        } else if !shifted {
          self.require(last, Op::NotEqual, 0);
        }
      }
      ("Log", 1) => {
        let op = if self.complex {
          Op::NotEqual
        } else {
          Op::Greater
        };
        self.require(last, op, 0);
      }
      ("ArcSinh" | "ArcTan" | "ArcCot", 1) if !self.complex => {}
      ("ArcSin" | "ArcCos" | "ArcCosh" | "ArcSinh", 1) if self.complex => {}
      ("ArcSec" | "ArcCsc", 1) if self.complex => {
        self.require(last, Op::NotEqual, 0);
      }
      ("ArcTanh" | "ArcCoth", 1) if self.complex => {
        let product = times2(
          plus2(Expr::Integer(-1), last.clone()),
          plus2(Expr::Integer(1), last.clone()),
        );
        let product = evaluate(&product).unwrap_or(product);
        self.require(&product, Op::NotEqual, 0);
      }
      ("ArcTan" | "ArcCot", 1) => {
        let product = times2(
          plus2(neg(id_expr("I")), last.clone()),
          plus2(id_expr("I"), last.clone()),
        );
        let product = evaluate(&product).unwrap_or(product);
        self.require(&product, Op::NotEqual, 0);
      }
      ("ArcSin" | "ArcCos", 1) => self.comparisons.push(Expr::Comparison {
        operands: vec![Expr::Integer(-1), last.clone(), Expr::Integer(1)],
        operators: vec![Op::LessEqual, Op::LessEqual],
      }),
      ("ArcTanh" | "InverseErf", 1) if !self.complex => {
        self.comparisons.push(Expr::Comparison {
          operands: vec![Expr::Integer(-1), last.clone(), Expr::Integer(1)],
          operators: vec![Op::Less, Op::Less],
        });
      }
      ("ArcCosh", 1) => self.require(last, Op::GreaterEqual, 1),
      ("ArcSec" | "ArcCsc", 1) => self.outside_unit(last, Op::GreaterEqual),
      ("ArcCoth", 1) => self.outside_unit(last, Op::Greater),
      ("ArcSech", 1) if !self.complex => {
        self.require(last, Op::Greater, 0);
        self.require(last, Op::LessEqual, 1);
      }
      ("ArcCsch", 1) if !self.complex => self.require(last, Op::NotEqual, 0),
      ("InverseHaversine", 1) if !self.complex => {
        self.require(last, Op::GreaterEqual, 0);
        self.require(last, Op::LessEqual, 1);
      }
      ("Gamma" | "PolyGamma", 1) => {
        self.off_nonpositive_integers(last, i128::from(name == "PolyGamma"));
      }
      ("PolyGamma", 2) if small_integer(&args[0], 0) => {
        let digamma = matches!(&args[0], Expr::Integer(0));
        self.off_nonpositive_integers(last, i128::from(digamma));
      }
      ("Factorial" | "HarmonicNumber", 1) => {
        let from = if self.complex {
          call1("Re", last.clone())
        } else {
          last.clone()
        };
        add_distinct(
          &mut self.poles,
          call(
            "Or",
            vec![
              compare(from, Op::GreaterEqual, 0),
              call("NotElement", vec![last.clone(), integers()]),
            ],
          ),
        );
      }
      ("LogGamma" | "CosIntegral" | "CoshIntegral", 1) if !self.complex => {
        self.require(last, Op::Greater, 0);
      }
      ("ExpIntegralEi", 1) => self.require(last, Op::NotEqual, 0),
      ("LogIntegral", 1) if !self.complex => {
        self.require(last, Op::GreaterEqual, 0);
        self.require(last, Op::NotEqual, 1);
      }
      ("Zeta", 1) if self.complex => {
        let shifted = plus2(Expr::Integer(-1), last.clone());
        let shifted = evaluate(&shifted).unwrap_or(shifted);
        self.require(&shifted, Op::NotEqual, 0);
      }
      ("Zeta", 1) => self.require(last, Op::NotEqual, 1),
      ("EllipticK", 1) if !self.complex => self.require(last, Op::Less, 1),
      ("EllipticE", 1) if !self.complex => {
        self.require(last, Op::LessEqual, 1);
      }
      ("PolyLog", 2) if !self.complex && small_integer(&args[0], 2) => {
        self.require(last, Op::LessEqual, 1);
      }
      ("ProductLog", 1) if !self.complex => {
        self.comparisons.push(Expr::Comparison {
          operands: vec![
            last.clone(),
            neg(pow(id_expr("E"), Expr::Integer(-1))),
          ],
          operators: vec![Op::GreaterEqual],
        });
      }
      ("BesselJ" | "BesselI", 2) if small_integer(&args[0], 0) => {}
      ("BesselY" | "BesselK", 2)
        if !self.complex && small_integer(&args[0], 0) =>
      {
        self.require(last, Op::Greater, 0);
      }
      (
        "LegendreP" | "ChebyshevT" | "ChebyshevU" | "HermiteH" | "LaguerreL"
        | "Binomial",
        2,
      ) if small_integer(&args[0], 0)
        || (name == "Binomial" && small_integer(last, 0)) => {}
      _ => return Err(NoConditions::Unknown),
    }
    Ok(())
  }

  /// `u <= -1 || u >= 1`, or without the ends.
  fn outside_unit(&mut self, u: &Expr, op: ComparisonOp) {
    let below = if op == ComparisonOp::Greater {
      ComparisonOp::Less
    } else {
      ComparisonOp::LessEqual
    };
    add_distinct(
      &mut self.comparisons,
      call(
        "Or",
        vec![compare(u.clone(), below, -1), compare(u.clone(), op, 1)],
      ),
    );
  }

  /// Each piece is defined where its condition and its own domain hold.
  fn piecewise(
    &mut self,
    pieces: &[Expr],
    default: Option<&Expr>,
  ) -> Result<(), NoConditions> {
    let mut earlier: Vec<Expr> = Vec::new();
    let mut branches = Vec::new();
    let default = Expr::List(
      vec![
        default.cloned().unwrap_or(Expr::Integer(0)),
        bool_expr(true),
      ]
      .into(),
    );
    for piece in pieces.iter().chain(std::iter::once(&default)) {
      let Expr::List(pair) = piece else {
        return Err(NoConditions::Unknown);
      };
      let [value, condition] = pair.as_slice() else {
        return Err(NoConditions::Unknown);
      };
      let mut inner = Collector {
        vars: self.vars.clone(),
        complex: self.complex,
        poles: Vec::new(),
        comparisons: Vec::new(),
      };
      inner.visit(value)?;
      if !inner.poles.is_empty() {
        return Err(NoConditions::Unknown);
      }
      let mut parts: Vec<Expr> =
        earlier.iter().map(|c| call1("Not", c.clone())).collect();
      parts.push(condition.clone());
      parts.extend(inner.comparisons);
      branches.push(call("And", parts));
      earlier.push(condition.clone());
    }
    add_distinct(&mut self.comparisons, call("Or", branches));
    Ok(())
  }
}

/// `FunctionDomain[f, x]`, `FunctionDomain[f, {x, …}]` and either with
/// `Reals` or `Complexes`.
pub fn function_domain_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let stays = || Ok(unevaluated("FunctionDomain", args));
  let f = &args[0];
  let specs: Vec<Expr> = match &args[1] {
    Expr::List(vars) => vars.to_vec(),
    var => vec![var.clone()],
  };
  // `x[1]` is a variable like any other.
  let mut f = f.clone();
  let mut vars = Vec::new();
  let mut indexed = Vec::new();
  for (i, spec) in specs.iter().enumerate() {
    match spec {
      Expr::Identifier(name) => vars.push(name.clone()),
      Expr::FunctionCall { name, .. }
        if !crate::evaluator::functions::is_builtin_symbol(name) =>
      {
        let stand_in = format!("System`Private`v{i}");
        f = crate::functions::polynomial_ast::solve::substitute_expr(
          &f,
          spec,
          &id_expr(&stand_in),
        );
        indexed.push((stand_in.clone(), spec.clone()));
        vars.push(stand_in);
      }
      _ => {
        crate::emit_message(&crate::syntax::format_message_with_expr(
          "FunctionDomain::isvar: ",
          spec,
          " is not a valid scalar variable.",
        ));
        return stays();
      }
    }
  }
  let complex =
    matches!(args.get(2), Some(Expr::Identifier(d)) if d == "Complexes");
  let mut collector = Collector {
    vars,
    complex,
    poles: Vec::new(),
    comparisons: Vec::new(),
  };
  // A list of functions is defined where all of them are.
  let functions: Vec<Expr> = match &f {
    Expr::List(items) => items.to_vec(),
    single => vec![single.clone()],
  };
  for function in &functions {
    match collector.visit(function) {
      Ok(()) => {}
      Err(NoConditions::Nowhere) => return Ok(bool_expr(false)),
      Err(NoConditions::Unknown) => {
        crate::emit_message(
          "FunctionDomain::nmet: Unable to find the domain with the available methods.",
        );
        return stays();
      }
    }
  }
  let mut result = combined(&collector)?;
  for (stand_in, spec) in &indexed {
    result = crate::syntax::substitute_variable(&result, stand_in, spec);
  }
  Ok(result)
}

/// The conjunction of the collected conditions.
fn combined(collector: &Collector) -> Result<Expr, InterpreterError> {
  let mut parts = collector.poles.clone();
  crate::functions::list_helpers_ast::stable_sort_by(&mut parts, |a, b| {
    crate::functions::list_helpers_ast::sorting::canonical_cmp(a, b)
  });
  if collector.complex {
    parts.extend(collector.comparisons.iter().cloned());
    return conjunction(parts);
  }
  if collector.vars.len() == 1
    && let Some(result) = in_alternatives(collector, &parts)
  {
    return Ok(result);
  }
  // Conditions on each variable alone are reduced together.
  let mut alone: Vec<(String, Vec<Expr>)> = Vec::new();
  let mut mixed: Vec<Expr> = Vec::new();
  for condition in &collector.comparisons {
    let mut symbols = Vec::new();
    crate::functions::polynomial_ast::constraint_variables(
      condition,
      &mut symbols,
    );
    match symbols.as_slice() {
      [only] if collector.vars.contains(only) => {
        match alone.iter_mut().find(|(v, _)| v == only) {
          Some((_, list)) => list.push(condition.clone()),
          None => alone.push((only.clone(), vec![condition.clone()])),
        }
      }
      _ => mixed.push(condition.clone()),
    }
  }
  let single = collector.vars.len() == 1;
  for var in &collector.vars {
    let Some((_, conditions)) = alone.iter().find(|(v, _)| v == var) else {
      continue;
    };
    // Among several variables a lone `x != 0` keeps that form.
    if !single
      && conditions.iter().all(|c| {
        matches!(c, Expr::Comparison { operators, .. }
          if matches!(operators[..], [ComparisonOp::NotEqual]))
      })
    {
      parts.extend(conditions.iter().cloned());
      continue;
    }
    let statement = if conditions.len() == 1 {
      conditions[0].clone()
    } else {
      call("And", conditions.clone())
    };
    let one = Collector {
      vars: vec![var.clone()],
      complex: false,
      poles: Vec::new(),
      comparisons: Vec::new(),
    };
    match one.reduced(&statement) {
      Some(Expr::Identifier(ref t)) if t == "True" => {}
      Some(reduced) => parts.push(reduced),
      None => parts.extend(conditions.iter().cloned()),
    }
  }
  // Exclusions come after the bounds.
  let is_exclusion = |c: &Expr| {
    matches!(c, Expr::Comparison { operators, .. }
      if matches!(operators[..], [ComparisonOp::NotEqual]))
  };
  mixed.sort_by_key(is_exclusion);
  for condition in &mixed {
    // A positive product has no factor that is zero.
    if let Expr::Comparison {
      operands,
      operators,
    } = condition
      && matches!(operators[..], [ComparisonOp::Greater])
      && matches!(operands[1], Expr::Integer(0))
    {
      let factors =
        crate::functions::polynomial_ast::collect_multiplicative_factors(
          &operands[0],
        );
      if factors.len() > 1
        && factors.iter().all(|f| matches!(f, Expr::Identifier(_)))
      {
        for factor in factors {
          add_distinct(&mut parts, compare(factor, ComparisonOp::NotEqual, 0));
        }
      }
    }
    parts.push(match condition {
      Expr::Comparison {
        operands,
        operators,
      } if operands.len() == 2 => {
        let difference =
          evaluate(&minus2(operands[0].clone(), operands[1].clone()))?;
        normalized(&difference, operators[0])?
      }
      // `-1 <= p <= 1`: a constant term of `p` moves into the bounds.
      Expr::Comparison {
        operands,
        operators,
      } if operands.len() == 3 => {
        let terms = crate::functions::polynomial_ast::collect_additive_terms(
          &operands[1],
        );
        let (constant, rest): (Vec<Expr>, Vec<Expr>) =
          terms.into_iter().partition(is_numeric_q);
        let constant = plus(constant);
        let mut bounds = [
          evaluate(&minus2(operands[0].clone(), constant.clone()))?,
          evaluate(&minus2(operands[2].clone(), constant))?,
        ];
        let mut middle = evaluate(&plus(rest))?;
        if crate::syntax::expr_to_string(&middle).starts_with('-') {
          middle = evaluate(&neg(middle))?;
          let [low, high] = bounds;
          bounds = [evaluate(&neg(high))?, evaluate(&neg(low))?];
        }
        let relation = id_expr(if operators[0] == ComparisonOp::Less {
          "Less"
        } else {
          "LessEqual"
        });
        let [low, high] = bounds;
        call(
          "Inequality",
          vec![low, relation.clone(), middle, relation, high],
        )
      }
      other => other.clone(),
    });
  }
  conjunction(parts)
}

/// The domain as alternatives when poles are only excluded on a part of the
/// line: `Gamma[x]/x` is defined for `x > 0` and for `x` that is neither an
/// integer nor zero. `None` when no such pole is there or some condition
/// has a parameter.
fn in_alternatives(collector: &Collector, poles: &[Expr]) -> Option<Expr> {
  let is_or =
    |e: &Expr| matches!(e, Expr::FunctionCall { name, .. } if name == "Or");
  if !poles.iter().any(is_or)
    || (poles.len() == 1 && collector.comparisons.is_empty())
  {
    return None;
  }
  let is_statement = |e: &Expr| {
    matches!(e, Expr::FunctionCall { name, args }
      if name == "NotElement" && args.len() == 2)
  };
  let var = &collector.vars[0];
  // Each alternative: excluded lattices and comparisons.
  let mut alternatives: Vec<(Vec<Expr>, Vec<Expr>)> =
    vec![(Vec::new(), collector.comparisons.clone())];
  for pole in poles {
    let choices = match pole {
      Expr::FunctionCall { name, args } if name == "Or" => args.to_vec(),
      other => vec![other.clone()],
    };
    let mut next = Vec::new();
    for (lattices, comparisons) in &alternatives {
      for choice in &choices {
        let mut lattices = lattices.clone();
        let mut comparisons = comparisons.clone();
        if is_statement(choice) {
          add_distinct(&mut lattices, without_whole_part(choice, var));
        } else if matches!(choice, Expr::Comparison { .. }) {
          comparisons.push(choice.clone());
        } else {
          return None;
        }
        next.push((lattices, comparisons));
      }
    }
    alternatives = next;
  }
  let mut reduced: Vec<(Vec<Expr>, Expr)> = Vec::new();
  for (lattices, comparisons) in alternatives {
    let range = match comparisons.len() {
      0 => bool_expr(true),
      1 => collector.reduced(&comparisons[0])?,
      _ => collector.reduced(&call("And", comparisons))?,
    };
    if !matches!(&range, Expr::Identifier(f) if f == "False") {
      reduced.push((lattices, range));
    }
  }
  let same = crate::evaluator::expr_equal;
  let is_true = |e: &Expr| matches!(e, Expr::Identifier(t) if t == "True");
  // An alternative that another one covers adds nothing.
  let covers = |a: &(Vec<Expr>, Expr), b: &(Vec<Expr>, Expr)| {
    a.0.iter().all(|l| b.0.iter().any(|m| same(l, m)))
      && (is_true(&a.1) || same(&a.1, &b.1))
  };
  let kept: Vec<Expr> = (0..reduced.len())
    .filter(|&i| {
      !(0..reduced.len()).any(|j| {
        i != j
          && covers(&reduced[j], &reduced[i])
          && (j < i || !covers(&reduced[i], &reduced[j]))
      })
    })
    .map(|i| {
      let (lattices, range) = &reduced[i];
      let mut parts = lattices.clone();
      crate::functions::list_helpers_ast::stable_sort_by(&mut parts, |a, b| {
        crate::functions::list_helpers_ast::sorting::canonical_cmp(a, b)
      });
      if !is_true(range) || parts.is_empty() {
        parts.push(range.clone());
      }
      conjunction(parts)
    })
    .collect::<Result<_, _>>()
    .ok()?;
  match kept.len() {
    0 => Some(bool_expr(false)),
    1 => kept.into_iter().next(),
    _ => evaluate(&call("Or", kept)).ok(),
  }
}

/// `1 - x` is an integer exactly when `x` is.
fn without_whole_part(statement: &Expr, var: &str) -> Expr {
  let Expr::FunctionCall { args, .. } = statement else {
    return statement.clone();
  };
  let x = id_expr(var);
  for shifted in [
    minus2(args[0].clone(), x.clone()),
    plus2(args[0].clone(), x.clone()),
  ] {
    if matches!(evaluate(&shifted), Ok(Expr::Integer(_))) {
      return call("NotElement", vec![x, integers()]);
    }
  }
  statement.clone()
}

fn conjunction(mut parts: Vec<Expr>) -> Result<Expr, InterpreterError> {
  match parts.len() {
    0 => Ok(bool_expr(true)),
    1 => Ok(parts.remove(0)),
    _ => evaluate(&call("And", parts)),
  }
}

/// `p op 0`, with a constant term moved to the right and the sign chosen so
/// that the remaining sum leads positively: `1 - x^2 - y^2 >= 0` is
/// `x^2 + y^2 <= 1`.
fn normalized(p: &Expr, op: ComparisonOp) -> Result<Expr, InterpreterError> {
  let terms = crate::functions::polynomial_ast::collect_additive_terms(p);
  let (constant, rest): (Vec<Expr>, Vec<Expr>) =
    terms.into_iter().partition(is_numeric_q);
  if rest.is_empty()
    || (op != ComparisonOp::NotEqual && constant.is_empty())
    || (op == ComparisonOp::NotEqual && !constant.is_empty())
  {
    return Ok(compare(p.clone(), op, 0));
  }
  let mut lhs = evaluate(&plus(rest))?;
  let mut rhs = evaluate(&neg(plus(constant)))?;
  let mut op = op;
  if crate::syntax::expr_to_string(&lhs).starts_with('-') {
    lhs = evaluate(&neg(lhs))?;
    rhs = evaluate(&neg(rhs))?;
    op = match op {
      ComparisonOp::GreaterEqual => ComparisonOp::LessEqual,
      ComparisonOp::Greater => ComparisonOp::Less,
      ComparisonOp::LessEqual => ComparisonOp::GreaterEqual,
      ComparisonOp::Less => ComparisonOp::Greater,
      other => other,
    };
  }
  Ok(Expr::Comparison {
    operands: vec![lhs, rhs],
    operators: vec![op],
  })
}
