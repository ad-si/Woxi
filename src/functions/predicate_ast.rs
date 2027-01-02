//! AST-native predicate functions.
//!
//! These functions work directly with `Expr` AST nodes.

use super::*;
use crate::evaluator::Attributes;
use crate::functions::math_ast::rat_reduce;

/// NumberQ[expr] - Tests if the expression is a number
pub fn number_q_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 1 {
    return Err(InterpreterError::EvaluationError(
      "NumberQ expects exactly 1 argument".into(),
    ));
  }
  let is_number = is_numeric_expr(&args[0]);
  Ok(bool_expr(is_number))
}

/// Check if an expression is a numeric quantity (Integer, Real, Rational, Complex)
pub fn is_numeric_expr(expr: &Expr) -> bool {
  match expr {
    Expr::Integer(_)
    | Expr::BigInteger(_)
    | Expr::Real(_)
    | Expr::BigFloat(_, _) => true,
    // Rational[n, d]
    Expr::FunctionCall { name, args }
      if name == "Rational" && args.len() == 2 =>
    {
      is_numeric_expr(&args[0]) && is_numeric_expr(&args[1])
    }
    // Complex[re, im]
    Expr::FunctionCall { name, args }
      if name == "Complex" && args.len() == 2 =>
    {
      is_numeric_expr(&args[0]) && is_numeric_expr(&args[1])
    }
    // I alone
    Expr::Identifier(name) if name == "I" => true,
    // n * I or I * n
    Expr::BinaryOp {
      op: BinaryOperator::Times,
      left,
      right,
    } => {
      let has_i = matches!(left.as_ref(), Expr::Identifier(n) if n == "I")
        || matches!(right.as_ref(), Expr::Identifier(n) if n == "I");
      if has_i {
        let other = if matches!(left.as_ref(), Expr::Identifier(n) if n == "I")
        {
          right
        } else {
          left
        };
        is_numeric_expr(other)
      } else {
        is_numeric_expr(left) && is_numeric_expr(right)
      }
    }
    // a + b*I or a - b*I
    Expr::BinaryOp {
      op: BinaryOperator::Plus | BinaryOperator::Minus,
      left,
      right,
    } => is_numeric_expr(left) && is_numeric_expr(right),
    // Times[...] or Plus[...] with all numeric parts
    Expr::FunctionCall { name, args }
      if (name == "Times" || name == "Plus") && !args.is_empty() =>
    {
      args.iter().all(is_numeric_expr)
    }
    // Unary minus
    Expr::UnaryOp {
      op: UnaryOperator::Minus,
      operand,
    } => is_numeric_expr(operand),
    // a / b where both are numeric
    Expr::BinaryOp {
      op: BinaryOperator::Divide,
      left,
      right,
    } => is_numeric_expr(left) && is_numeric_expr(right),
    _ => false,
  }
}

/// RealValuedNumberQ[expr] - Tests if the expression is a real-valued number
/// Returns True for Integer, BigInteger, Rational, Real, BigFloat
/// Returns False for Complex, symbolic expressions, etc.
pub fn real_valued_number_q_ast(
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  if args.len() != 1 {
    return Err(InterpreterError::EvaluationError(
      "RealValuedNumberQ expects exactly 1 argument".into(),
    ));
  }
  let is_real = match &args[0] {
    Expr::Integer(_)
    | Expr::BigInteger(_)
    | Expr::Real(_)
    | Expr::BigFloat(_, _) => true,
    Expr::FunctionCall { name, args }
      if name == "Rational" && args.len() == 2 =>
    {
      true
    }
    Expr::FunctionCall { name, args }
      if (name == "Underflow" || name == "Overflow") && args.is_empty() =>
    {
      true
    }
    _ => false,
  };
  Ok(bool_expr(is_real))
}

/// RealValuedNumericQ[expr] - True if `expr` is a numeric quantity whose value
/// is a real number. Unlike RealValuedNumberQ (which requires an explicit real
/// number literal), this accepts any numeric expression — constants, exact
/// irrationals, and numeric functions — provided its value is real:
/// `RealValuedNumericQ[Pi]`, `RealValuedNumericQ[Sqrt[2]]`,
/// `RealValuedNumericQ[Sin[1]]` are all True, while `I`, complex numbers,
/// `Sqrt[-1]`, symbols, and strings are False.
pub fn real_valued_numeric_q_ast(
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  if args.len() != 1 {
    return Err(InterpreterError::EvaluationError(
      "RealValuedNumericQ expects exactly 1 argument".into(),
    ));
  }
  // Must be numeric to begin with.
  if !is_numeric_q(&args[0]) {
    return Ok(bool_expr(false));
  }
  // Numerically evaluate and check the result is a real-number atom (not a
  // complex value, which carries the head Complex or stays as `I`).
  let n_call = call1("N", args[0].clone());
  let evaluated = crate::evaluator::evaluate_expr_to_expr(&n_call)?;
  let is_real = matches!(
    evaluated,
    Expr::Integer(_)
      | Expr::BigInteger(_)
      | Expr::Real(_)
      | Expr::BigFloat(_, _)
  ) || matches!(
    &evaluated,
    Expr::FunctionCall { name, args }
      if name == "Rational" && args.len() == 2
  );
  Ok(bool_expr(is_real))
}

/// IntegerQ[expr] - Tests if the expression is an integer (not a real like 3.0)
pub fn integer_q_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 1 {
    return Err(InterpreterError::EvaluationError(
      "IntegerQ expects exactly 1 argument".into(),
    ));
  }
  // Both Expr::Integer and Expr::BigInteger are integers
  let is_integer = matches!(&args[0], Expr::Integer(_) | Expr::BigInteger(_));
  Ok(bool_expr(is_integer))
}

/// An exact element of a real quadratic field: `a + b*sqrt(d)` with `a`, `b`
/// rational and `d` a square-free integer > 1 (so a non-zero `b` means the
/// value is a quadratic irrational). A pure rational has `b == 0`.
#[derive(Clone, Copy)]
struct QuadNum {
  a: (i128, i128), // rational part (num, den), den > 0
  b: (i128, i128), // sqrt coefficient (num, den), den > 0
  d: i128,         // square-free radicand > 1 (only meaningful when b != 0)
}

fn qi_reduce(n: i128, d: i128) -> (i128, i128) {
  if d == 0 {
    return (n, 0);
  }
  rat_reduce(n, d)
}

fn qi_add(x: (i128, i128), y: (i128, i128)) -> (i128, i128) {
  qi_reduce(x.0 * y.1 + y.0 * x.1, x.1 * y.1)
}

fn qi_mul(x: (i128, i128), y: (i128, i128)) -> (i128, i128) {
  qi_reduce(x.0 * y.0, x.1 * y.1)
}

impl QuadNum {
  fn rational(n: i128, den: i128) -> Self {
    Self {
      a: qi_reduce(n, den),
      b: (0, 1),
      d: 1,
    }
  }
  fn is_rational(&self) -> bool {
    self.b.0 == 0
  }
  /// Add two quadratic numbers, requiring a common field (or one rational).
  fn add(self, o: Self) -> Option<Self> {
    if self.is_rational() {
      return Some(Self {
        a: qi_add(self.a, o.a),
        b: o.b,
        d: o.d,
      });
    }
    if o.is_rational() {
      return Some(Self {
        a: qi_add(self.a, o.a),
        b: self.b,
        d: self.d,
      });
    }
    if self.d != o.d {
      return None; // different quadratic fields
    }
    Some(Self {
      a: qi_add(self.a, o.a),
      b: qi_add(self.b, o.b),
      d: self.d,
    })
  }
  fn neg(self) -> Self {
    Self {
      a: (-self.a.0, self.a.1),
      b: (-self.b.0, self.b.1),
      d: self.d,
    }
  }
  /// Multiply: (a1 + b1√d)(a2 + b2√d) = (a1a2 + b1b2 d) + (a1b2 + a2b1)√d.
  fn mul(self, o: Self) -> Option<Self> {
    if self.is_rational() {
      return Some(Self {
        a: qi_mul(self.a, o.a),
        b: qi_mul(self.a, o.b),
        d: o.d,
      });
    }
    if o.is_rational() {
      return Some(Self {
        a: qi_mul(self.a, o.a),
        b: qi_mul(self.b, o.a),
        d: self.d,
      });
    }
    if self.d != o.d {
      return None;
    }
    let cross = qi_add(qi_mul(self.a, o.b), qi_mul(self.b, o.a));
    let rat = qi_add(
      qi_mul(self.a, o.a),
      qi_mul(qi_mul(self.b, o.b), (self.d, 1)),
    );
    Some(Self {
      a: rat,
      b: cross,
      d: self.d,
    })
  }
  /// Inverse: 1/(a + b√d) = (a - b√d) / (a² - b² d).
  fn inv(self) -> Option<Self> {
    let denom = qi_add(
      qi_mul(self.a, self.a),
      (
        -qi_mul(qi_mul(self.b, self.b), (self.d, 1)).0,
        qi_mul(qi_mul(self.b, self.b), (self.d, 1)).1,
      ),
    );
    if denom.0 == 0 {
      return None;
    }
    Some(Self {
      a: qi_mul(self.a, (denom.1, denom.0)),
      b: qi_mul((-self.b.0, self.b.1), (denom.1, denom.0)),
      d: self.d,
    })
  }
}

/// Extract `k` and square-free `m` from `n = k^2 * m` for a positive integer.
fn qi_square_free(n: i128) -> (i128, i128) {
  crate::functions::math_ast::numeric_utils::extract_square_factor_i128(n)
}

/// Check if an expression is Rational[-1, 2].
fn is_neg_half(expr: &Expr) -> bool {
  matches!(
    expr,
    Expr::FunctionCall { name, args }
      if name == "Rational"
        && args.len() == 2
        && matches!(&args[0], Expr::Integer(-1))
        && matches!(&args[1], Expr::Integer(2))
  )
}

/// `Sqrt[r]` for an exact rational radicand `r`, as a quadratic number.
fn sqrt_of_rational(rad: &Expr) -> Option<QuadNum> {
  let (p, q) = match rad {
    Expr::Integer(n) => (*n, 1),
    Expr::FunctionCall { name, args }
      if name == "Rational" && args.len() == 2 =>
    {
      match (&args[0], &args[1]) {
        (Expr::Integer(p), Expr::Integer(q)) => (*p, *q),
        _ => return None,
      }
    }
    _ => return None,
  };
  if p <= 0 || q <= 0 {
    return None; // not a positive real radicand
  }
  // sqrt(p/q) = sqrt(p*q)/q.
  let (k, m) = qi_square_free(p * q);
  if m == 1 {
    Some(QuadNum::rational(k, q))
  } else {
    Some(QuadNum {
      a: (0, 1),
      b: qi_reduce(k, q),
      d: m,
    })
  }
}

/// Try to interpret an exact expression as an element of a single real
/// quadratic field. Returns `None` for anything outside (machine reals,
/// symbols, non-real radicals, higher-degree algebraics, …).
fn as_quad_num(expr: &Expr) -> Option<QuadNum> {
  // Sqrt[r] (matches both the Power[r, 1/2] and Sqrt[r] representations).
  if let Some(rad) = crate::functions::is_sqrt(expr) {
    return sqrt_of_rational(rad);
  }
  match expr {
    Expr::Integer(n) => Some(QuadNum::rational(*n, 1)),
    Expr::FunctionCall { name, args }
      if name == "Rational" && args.len() == 2 =>
    {
      if let (Expr::Integer(p), Expr::Integer(q)) = (&args[0], &args[1]) {
        Some(QuadNum::rational(*p, *q))
      } else {
        None
      }
    }
    // 1/Sqrt[r], represented as Power[r, Rational[-1, 2]].
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      left,
      right,
    } if is_neg_half(right) => sqrt_of_rational(left)?.inv(),
    Expr::FunctionCall { name, args }
      if name == "Power" && args.len() == 2 && is_neg_half(&args[1]) =>
    {
      sqrt_of_rational(&args[0])?.inv()
    }
    Expr::Constant(c) | Expr::Identifier(c) if c == "GoldenRatio" => {
      // (1 + Sqrt[5]) / 2.
      Some(QuadNum {
        a: (1, 2),
        b: (1, 2),
        d: 5,
      })
    }
    Expr::BinaryOp { op, left, right } => {
      let l = as_quad_num(left)?;
      let r = as_quad_num(right)?;
      match op {
        BinaryOperator::Plus => l.add(r),
        BinaryOperator::Times => l.mul(r),
        BinaryOperator::Divide => l.mul(r.inv()?),
        _ => None,
      }
    }
    Expr::UnaryOp {
      op: UnaryOperator::Minus,
      operand,
    } => Some(as_quad_num(operand)?.neg()),
    Expr::FunctionCall { name, args } if name == "Plus" && !args.is_empty() => {
      let mut acc = as_quad_num(&args[0])?;
      for a in &args[1..] {
        acc = acc.add(as_quad_num(a)?)?;
      }
      Some(acc)
    }
    Expr::FunctionCall { name, args }
      if name == "Times" && !args.is_empty() =>
    {
      let mut acc = as_quad_num(&args[0])?;
      for a in &args[1..] {
        acc = acc.mul(as_quad_num(a)?)?;
      }
      Some(acc)
    }
    _ => None,
  }
}

/// QuadraticIrrationalQ[x] - True if x is a real quadratic irrational.
pub fn quadratic_irrational_q_ast(
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  if args.len() != 1 {
    return Err(InterpreterError::EvaluationError(
      "QuadraticIrrationalQ expects exactly 1 argument".into(),
    ));
  }
  let is_qi = match as_quad_num(&args[0]) {
    Some(q) => !q.is_rational() && q.d > 1,
    None => false,
  };
  Ok(bool_expr(is_qi))
}

/// EvenQ[n] - Tests if a number is even
pub fn even_q_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 1 {
    return Err(InterpreterError::EvaluationError(
      "EvenQ expects exactly 1 argument".into(),
    ));
  }
  // EvenQ applies only to actual integers. A machine Real (even a
  // whole-valued one like 2.0) is not an integer, so wolframscript returns
  // False, e.g. EvenQ[2.0] = False.
  let is_even = match &args[0] {
    Expr::Integer(n) => n % 2 == 0,
    Expr::BigInteger(n) => {
      use num_traits::Zero;
      (n % BigInt::from(2)).is_zero()
    }
    _ => return Ok(bool_expr(false)),
  };
  Ok(bool_expr(is_even))
}

/// OddQ[n] - Tests if a number is odd
pub fn odd_q_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 1 {
    return Err(InterpreterError::EvaluationError(
      "OddQ expects exactly 1 argument".into(),
    ));
  }
  // OddQ applies only to actual integers; a machine Real (e.g. 3.0) is not
  // an integer, so wolframscript returns False.
  let is_odd = match &args[0] {
    Expr::Integer(n) => n % 2 != 0,
    Expr::BigInteger(n) => {
      use num_traits::Zero;
      !(n % BigInt::from(2)).is_zero()
    }
    _ => return Ok(bool_expr(false)),
  };
  Ok(bool_expr(is_odd))
}

/// ListQ[expr] - Tests if the expression is a list
pub fn list_q_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 1 {
    return Err(InterpreterError::EvaluationError(
      "ListQ expects exactly 1 argument".into(),
    ));
  }
  let is_list = matches!(&args[0], Expr::List(_));
  Ok(bool_expr(is_list))
}

/// StringQ[expr] - Tests if the expression is a string
pub fn string_q_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 1 {
    return Err(InterpreterError::EvaluationError(
      "StringQ expects exactly 1 argument".into(),
    ));
  }
  let is_string = matches!(&args[0], Expr::String(_));
  Ok(bool_expr(is_string))
}

/// AtomQ[expr] - Tests if the expression is atomic (not compound)
/// The compound-headed objects wolframscript treats as atoms: the packed
/// array types, a `Tree` and the `BooleanFunction["BDD" -> …]` object. They
/// report `AtomQ -> True`, count as a single leaf and are not traversed
/// into by FreeQ, Position or Level.
pub fn is_atomic_object(expr: &Expr) -> bool {
  matches!(expr, Expr::FunctionCall { name, .. }
    if name == "ByteArray"
      || name == "SparseArray")
    // (Without a type it holds no valid data.)
    || matches!(expr, Expr::FunctionCall { name, args }
      if name == "NumericArray" && args.len() == 2
        && matches!(&args[1], Expr::String(t)
          if crate::evaluator::dispatch::evaluation_control::NUMERIC_ARRAY_TYPES
            .contains(&t.as_str())))
    || crate::functions::linear_algebra_ast::is_structured_matrix(expr)
    || is_fully_atomic_object(expr)
}

/// Objects that are atoms through and through, despite their compound head:
/// a `Tree`, a `Graph[vertices, edges, …]` object and a (well-formed)
/// `MeshRegion`/`BoundaryMeshRegion`. `Length`
/// is 0, `Depth` 1, `Dimensions` `{}`, `Map`/`Apply` leave them unchanged and
/// `Part` cannot reach inside.
pub fn is_fully_atomic_object(expr: &Expr) -> bool {
  match expr {
    Expr::Image { .. } => true,
    Expr::FunctionCall { name, args } if name == "Image3D" => {
      matches!(args.first(), Some(Expr::List(_)))
    }
    Expr::FunctionCall { name, args } if name == "Tree" => is_tree_object(args),
    Expr::FunctionCall { name, args } if name == "Graph" => {
      args.len() >= 2
        && matches!(args[0], Expr::List(_))
        && matches!(args[1], Expr::List(_))
    }
    Expr::FunctionCall { name, args }
      if name == "MeshRegion" || name == "BoundaryMeshRegion" =>
    {
      args.len() >= 2 && matches!(args[0], Expr::List(_))
    }
    Expr::FunctionCall { name, .. } if name == "BooleanFunction" => {
      crate::functions::boolean_ast::bdd_from_object(expr).is_some()
    }
    _ => false,
  }
}

/// Whether `Tree[args]` is a well-formed tree object: `Tree[data, children]`
/// with a list of children or `None`, optionally followed by options, or
/// `Tree[{…}]`. Anything else (`Tree[x, 1, 2]`) is an ordinary expression
/// whose parts `Position`, `Part` and `Map` reach, as in wolframscript.
fn is_tree_object(args: &[Expr]) -> bool {
  let is_option = |e: &Expr| match e {
    Expr::Rule { pattern, .. } | Expr::RuleDelayed { pattern, .. } => {
      matches!(pattern.as_ref(), Expr::Identifier(_))
    }
    _ => false,
  };
  match args {
    [Expr::List(_)] => true,
    [_, children, options @ ..] => {
      (matches!(children, Expr::List(_))
        || matches!(children, Expr::Identifier(s) if s == "None"))
        && options.iter().all(is_option)
    }
    _ => false,
  }
}

/// A Dataset is an atom for traversal (`AtomQ`, `LeafCount`, `Level`, `Depth`)
/// while `Length` and `Dimensions` still describe the data it wraps. Unlike the
/// packed arrays it is NOT opaque to `FreeQ`, which finds what the data holds.
pub fn is_atomic_traversal_object(expr: &Expr) -> bool {
  is_atomic_object(expr) || crate::functions::dataset_ast::is_dataset(expr)
}

pub fn atom_q_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 1 {
    return Err(InterpreterError::EvaluationError(
      "AtomQ expects exactly 1 argument".into(),
    ));
  }
  // Infinity, -Infinity and ComplexInfinity are DirectedInfinity[…] objects,
  // not atoms, even though Infinity/ComplexInfinity are stored as symbols.
  if is_directed_infinity(&args[0]) {
    return Ok(bool_expr(false));
  }
  let is_atom = if is_complex_number(&args[0]) {
    true
  } else {
    match &args[0] {
      Expr::Integer(_)
      | Expr::BigInteger(_)
      | Expr::Real(_)
      | Expr::String(_)
      | Expr::Identifier(_)
      | Expr::Constant(_) => true,
      // Associations are atoms for AtomQ, even though Length, Depth,
      // LeafCount and FreeQ still see their values.
      Expr::Association(_) => true,
      // Rational[n, d] and Complex[re, im] are atoms in Mathematica; the packed
      // array objects (ByteArray, NumericArray, SparseArray) are atoms too.
      Expr::FunctionCall { name, .. }
        if name == "Rational" || name == "Complex" =>
      {
        true
      }
      other if is_atomic_traversal_object(other) => true,
      _ => false,
    }
  };
  Ok(bool_expr(is_atom))
}

/// NumericQ[expr] - Tests if the expression is numeric (evaluates to a number)
pub fn numeric_q_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 1 {
    return Err(InterpreterError::EvaluationError(
      "NumericQ expects exactly 1 argument".into(),
    ));
  }
  Ok(bool_expr(is_numeric_q(&args[0])))
}

/// Check if an expression is numeric (can be numerically evaluated)
pub fn is_numeric_q(expr: &Expr) -> bool {
  match expr {
    Expr::Integer(_)
    | Expr::BigInteger(_)
    | Expr::Real(_)
    | Expr::BigFloat(_, _) => true,
    Expr::Constant(_) => true,
    Expr::Identifier(name) => {
      // I and named mathematical constants are numeric
      // Infinity is NOT numeric in Wolfram Language
      // (NumericQ[Infinity] returns False)
      // Arithmetic leaves a mathematical constant as either `Constant("Pi")`
      // or `Identifier("Pi")` depending on which side of a product it
      // started on, so both spellings must answer the same way here.
      // Infinity is NOT numeric in Wolfram Language.
      if matches!(
        name.as_str(),
        "I"
          | "Pi"
          | "E"
          | "Degree"
          | "GoldenRatio"
          | "GoldenAngle"
          | "EulerGamma"
          | "Catalan"
          | "Khinchin"
          | "Glaisher"
          // `MachinePrecision` carries a number too (about 15.95): a
          // distribution written by hand tests its precision argument with
          // `?Positive`, which needs it to read as numeric.
          | "MachinePrecision"
      ) {
        return true;
      }
      // Check for user-defined NumericQ downvalue (e.g., NumericQ[a] = True)
      // FUNC_DEFS stores (params, conditions, defaults, heads, body)
      crate::FUNC_DEFS.with(|m| {
        let defs = m.borrow();
        if let Some(overloads) = defs.get("NumericQ") {
          for rule in overloads {
            let (params, conditions, _, _, _, body) = rule.parts();
            if params.len() == 1 {
              // Try to match this symbol against the DownValue conditions
              if let Some(Some(cond)) = conditions.first()
                && let Expr::Comparison {
                  operands,
                  operators,
                } = cond
                && operators.len() == 1
                && operators[0] == ComparisonOp::SameQ
                && operands.len() == 2
                && let Expr::Identifier(cond_val) = &operands[1]
                && cond_val == name
              {
                let body_str = expr_to_string(body);
                return body_str == "True";
              }
            }
          }
        }
        false
      })
    }
    // `Root[poly &, k]` is an exact algebraic number, so it is numeric even
    // though its first argument — a pure function — is not.
    Expr::FunctionCall { name, args, .. }
      if name == "Root" && (args.len() == 2 || args.len() == 3) =>
    {
      crate::functions::math_ast::numerical::root_n_eval(&args[0], &args[1])
        .is_some()
    }
    Expr::FunctionCall { name, args, .. } if name == "RootSum" => {
      crate::functions::polynomial_ast::is_numeric_root_sum(args)
    }
    Expr::FunctionCall { name, args, .. } => {
      // A built-in numeric function also takes a list of numbers as a
      // parameter (the invariants of `WeierstrassP[u, {g2, g3}]`); a
      // user's function does not, and arithmetic threads over its lists:
      // `{1, 2} + {1, 2, 3}` is no number.
      let builtin = !matches!(name.as_str(), "Plus" | "Times" | "Power")
        && crate::evaluator::get_builtin_attributes(name)
          .contains(Attributes::NumericFunction)
        && !crate::func_attrs_removed_contains(
          name,
          Attributes::NumericFunction,
        );
      let numeric_arg = |a: &Expr| {
        is_numeric_q(a)
          || (builtin
            && matches!(a, Expr::List(items)
              if !items.is_empty() && items.iter().all(is_numeric_q)))
      };
      (is_numeric_function(name)
        || matches!((name.as_str(), &args[..]), ("StieltjesGamma", [_])))
        && args.iter().all(numeric_arg)
    }
    Expr::BinaryOp { left, right, .. } => {
      is_numeric_q(left) && is_numeric_q(right)
    }
    Expr::UnaryOp { operand, .. } => is_numeric_q(operand),
    _ => false,
  }
}

/// Whether `name` carries the `NumericFunction` attribute — built in (and
/// not cleared) or set by the user.
pub(crate) fn is_numeric_function(name: &str) -> bool {
  name == "Rational"
    || crate::func_attrs_contains(name, Attributes::NumericFunction)
    || (crate::evaluator::get_builtin_attributes(name)
      .contains(Attributes::NumericFunction)
      && !crate::func_attrs_removed_contains(name, Attributes::NumericFunction))
}

/// Numerically evaluate a NumericQ expression (e.g. Sin[11]) and apply
/// `cmp` to the resulting f64. Returns None when the expression isn't
/// purely real-numeric (e.g. it has free user symbols, or evaluates to
/// a complex / non-finite value).
fn sign_via_numeric(expr: &Expr, cmp: impl Fn(f64) -> bool) -> Option<bool> {
  // Only fire when NumericQ would succeed — that's how Wolfram decides
  // it can numerically evaluate. Avoids forcing Negative[a] to True or
  // anything weird for unevaluated user symbols.
  if !is_numeric_q(expr) {
    return None;
  }
  // An arbitrary-precision number outside the machine range keeps its sign
  // in its digits even where the f64 overflows or underflows.
  if let Expr::BigFloat(digits, _) = expr {
    let negative = digits.starts_with('-');
    let mantissa = digits.split(['e', 'E', '*']).next().unwrap_or("");
    let zero = !mantissa.chars().any(|c| c.is_ascii_digit() && c != '0');
    let sign = if zero {
      0.0
    } else if negative {
      -1.0
    } else {
      1.0
    };
    return Some(cmp(sign));
  }
  match super::math_ast::numeric_real_sign(expr)? {
    super::math_ast::NumericSign::Known(s) => Some(cmp(f64::from(s))),
    super::math_ast::NumericSign::Undecidable => None,
  }
}

/// Detect a non-real complex value: Complex[_, b] with non-zero b, or its
/// expanded forms `b*I`, `a + b*I`, etc.
fn has_nonzero_imag_part(expr: &Expr) -> bool {
  use super::math_ast::{try_extract_complex_exact, try_extract_complex_float};
  if let Some((_, (im_n, _))) = try_extract_complex_exact(expr)
    && im_n != 0
  {
    return true;
  }
  if super::math_ast::try_extract_complex_exact_beyond_i128(expr).is_some() {
    return true;
  }
  if let Some((_, im)) = try_extract_complex_float(expr)
    && im != 0.0
    && expr_has_real_or_i(expr)
  {
    return true;
  }
  // A value that shows no `I`: `ArcSin[2]`, `(-1)^(1/3)`.
  !expr_has_real_or_i(expr) && super::math_ast::has_nonreal_numeric_value(expr)
}

/// True if `expr` contains a Real/BigFloat or the literal symbol `I` (so
/// the float-extraction result is meaningful and not just a coerced symbolic
/// constant like Pi).
fn expr_has_real_or_i(expr: &Expr) -> bool {
  match expr {
    Expr::Real(_) | Expr::BigFloat(_, _) => true,
    Expr::Identifier(s) if s == "I" => true,
    Expr::FunctionCall { args, .. } | Expr::List(args) => {
      args.iter().any(expr_has_real_or_i)
    }
    Expr::BinaryOp { left, right, .. } => {
      expr_has_real_or_i(left) || expr_has_real_or_i(right)
    }
    Expr::UnaryOp { operand, .. } => expr_has_real_or_i(operand),
    _ => false,
  }
}

/// Check if an expression is known to be strictly positive.
fn is_known_positive(expr: &Expr) -> Option<bool> {
  match expr {
    Expr::Integer(n) => Some(*n > 0),
    Expr::BigInteger(n) => Some(*n > BigInt::from(0)),
    Expr::Real(f) => Some(*f > 0.0),
    // Rational[n, d]: positive when n and d have the same sign
    Expr::FunctionCall { name, args }
      if name == "Rational"
        && args.len() == 2
        && matches!(
          (&args[0], &args[1]),
          (Expr::Integer(_), Expr::Integer(_))
        ) =>
    {
      if let (Expr::Integer(n), Expr::Integer(d)) = (&args[0], &args[1]) {
        Some((*n > 0 && *d > 0) || (*n < 0 && *d < 0))
      } else {
        None
      }
    }
    Expr::Constant(c) => match c.as_str() {
      "Pi" | "E" | "Degree" => Some(true),
      _ => None,
    },
    Expr::Identifier(name) => match name.as_str() {
      "Infinity" => Some(true),
      _ => None,
    },
    Expr::UnaryOp {
      op: UnaryOperator::Minus,
      operand,
    } => is_known_positive(operand).map(|p| !p),
    // Times[-1, x] is negative of x (e.g. -Pi parses as Times[-1, Pi])
    Expr::FunctionCall { name, args }
      if name == "Times"
        && args.len() == 2
        && matches!(args[0], Expr::Integer(-1)) =>
    {
      is_known_positive(&args[1]).map(|p| !p)
    }
    Expr::BinaryOp {
      op: BinaryOperator::Times,
      left,
      right,
    } if matches!(left.as_ref(), Expr::Integer(-1)) => {
      is_known_positive(right).map(|p| !p)
    }
    // Log[c] is positive iff c > 1 (for real positive c).
    Expr::FunctionCall { name, args } if name == "Log" && args.len() == 1 => {
      match &args[0] {
        Expr::Integer(n) => Some(*n > 1),
        Expr::Real(f) => Some(*f > 1.0),
        Expr::Constant(c) if c == "E" || c == "Pi" => Some(true),
        _ => None,
      }
    }
    // Sqrt[c] is positive when c is positive.
    Expr::FunctionCall { name, args } if name == "Sqrt" && args.len() == 1 => {
      is_known_positive(&args[0])
    }
    _ => None,
  }
}

/// Check if an expression is known to be strictly negative.
fn is_known_negative(expr: &Expr) -> Option<bool> {
  match expr {
    Expr::Integer(n) => Some(*n < 0),
    Expr::BigInteger(n) => Some(*n < BigInt::from(0)),
    Expr::Real(f) => Some(*f < 0.0),
    // Rational[n, d]: negative when n and d have opposite signs
    Expr::FunctionCall { name, args }
      if name == "Rational"
        && args.len() == 2
        && matches!(
          (&args[0], &args[1]),
          (Expr::Integer(_), Expr::Integer(_))
        ) =>
    {
      if let (Expr::Integer(n), Expr::Integer(d)) = (&args[0], &args[1]) {
        Some((*n > 0 && *d < 0) || (*n < 0 && *d > 0))
      } else {
        None
      }
    }
    Expr::Constant(_) => Some(false), // Pi, E, Degree are all positive
    Expr::Identifier(name) => match name.as_str() {
      "Infinity" => Some(false),
      _ => None,
    },
    Expr::UnaryOp {
      op: UnaryOperator::Minus,
      operand,
    } => is_known_positive(operand),
    // Times[-1, x] is negative of x (e.g. -Pi parses as Times[-1, Pi])
    Expr::FunctionCall { name, args }
      if name == "Times"
        && args.len() == 2
        && matches!(args[0], Expr::Integer(-1)) =>
    {
      is_known_positive(&args[1])
    }
    Expr::BinaryOp {
      op: BinaryOperator::Times,
      left,
      right,
    } if matches!(left.as_ref(), Expr::Integer(-1)) => is_known_positive(right),
    _ => None,
  }
}

/// Sign predicate on a single-segment `Interval[{a, b}]`. Returns `Some` with
/// the result (a Boolean, or the unevaluated call when the interval straddles
/// zero and the sign is indeterminate), or `None` when `expr` is not such an
/// interval. `name` selects Positive / Negative / NonNegative / NonPositive.
fn interval_sign(expr: &Expr, name: &str) -> Option<Expr> {
  // What is no interval has no sign: only `NonNegative` is then true.
  let valid = |piece: &Expr| {
    matches!(piece, Expr::List(ends) if ends.len() == 2
    && ends.iter().all(|e| {
      super::math_ast::try_eval_to_f64_with_infinity(e).is_some()
    }))
  };
  if let Expr::FunctionCall { name: head, args } = expr
    && head == "Interval"
    && !args.is_empty()
    && !args.iter().all(valid)
  {
    return Some(bool_expr(name == "NonNegative"));
  }
  // Every one of the pieces has to answer alike; nothing is in none.
  if let Expr::FunctionCall { name: head, args } = expr
    && head == "Interval"
    && args.len() != 1
  {
    if args.is_empty() {
      return Some(bool_expr(false));
    }
    let answers = args
      .iter()
      .map(|piece| interval_sign(&call1("Interval", piece.clone()), name))
      .collect::<Option<Vec<_>>>()?;
    let first = &answers[0];
    let alike = matches!(first, Expr::Identifier(_))
      && answers
        .iter()
        .all(|a| crate::evaluator::expr_equal(a, first));
    return Some(if alike {
      first.clone()
    } else {
      call1(name, expr.clone())
    });
  }
  let (a, b) = match expr {
    Expr::FunctionCall {
      name: head,
      args: iargs,
    } if head == "Interval" && iargs.len() == 1 => match &iargs[0] {
      Expr::List(seg) if seg.len() == 2 => {
        let end = |e: &Expr| match e {
          Expr::Identifier(s) if s == "Infinity" => Some(f64::INFINITY),
          other if is_negative_infinity(other) => Some(f64::NEG_INFINITY),
          other => super::math_ast::try_eval_to_f64(other),
        };
        (end(&seg[0])?, end(&seg[1])?)
      }
      _ => return None,
    },
    _ => return None,
  };
  // Strict straddle: the sign cannot be determined.
  if a < 0.0 && b > 0.0 {
    return Some(call1(name, expr.clone()));
  }
  let val = match name {
    "Positive" => a > 0.0,
    "Negative" => b < 0.0,
    "NonNegative" => a >= 0.0,
    "NonPositive" => b <= 0.0,
    _ => return None,
  };
  Some(bool_expr(val))
}

/// True if `expr` is provably non-negative because it is a bare `Abs[z]` or a
/// product of strictly-positive reals with (at least one) `Abs[z]` factor.
/// wolframscript decides NonNegative[Abs[x]] = True and Negative[Abs[x]] =
/// False (also for 2 Abs[x]), but does NOT extend this to compound forms like
/// Abs[x]^2, -Abs[x], or Abs[x] + Abs[y], so those stay unevaluated.
fn is_nonnegative_abs_form(expr: &Expr) -> bool {
  fn is_bare_abs(e: &Expr) -> bool {
    matches!(e, Expr::FunctionCall { name, args }
      if name == "Abs" && args.len() == 1)
  }
  if is_bare_abs(expr) {
    return true;
  }
  let factors: Vec<&Expr> = match expr {
    Expr::FunctionCall { name, args } if name == "Times" => {
      args.iter().collect()
    }
    Expr::BinaryOp {
      op: BinaryOperator::Times,
      left,
      right,
    } => vec![left.as_ref(), right.as_ref()],
    _ => return false,
  };
  let mut has_abs = false;
  for f in factors {
    if is_bare_abs(f) {
      has_abs = true;
    } else if !crate::functions::math_ast::is_strictly_positive_real(f) {
      return false;
    }
  }
  has_abs
}

/// The undecided sign test `name[product]`: the numbers of a product leave
/// nothing but their sign, so `Positive[-3 x]` is `Positive[-x]`.
fn sign_test_of_symbols(name: &str, product: &Expr) -> Expr {
  let (numbers, symbols): (Vec<Expr>, Vec<Expr>) =
    super::polynomial_ast::collect_multiplicative_factors(product)
      .into_iter()
      .partition(is_numeric_q);
  let kept = || call1(name, product.clone());
  if numbers.is_empty() || symbols.is_empty() {
    return kept();
  }
  let value = numbers
    .iter()
    .map(super::math_ast::try_eval_to_f64)
    .try_fold(1.0, |product, factor| Some(product * factor?));
  let mut rest = match value {
    Some(v) if v > 0.0 => vec![],
    Some(v) if v < 0.0 => vec![Expr::Integer(-1)],
    _ => return kept(),
  };
  rest.extend(symbols);
  crate::evaluator::evaluate_expr_to_expr(&times(rest))
    .map_or_else(|_| kept(), |e| call1(name, e))
}

/// Positive[x] - Tests if x is a positive number
pub fn positive_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 1 {
    return Err(InterpreterError::EvaluationError(
      "Positive expects exactly 1 argument".into(),
    ));
  }
  if let Some(r) = interval_sign(&args[0], "Positive") {
    return Ok(r);
  }
  // Positive on a non-real complex value is False.
  if has_nonzero_imag_part(&args[0]) {
    return Ok(bool_expr(false));
  }
  if let Some(val) = is_known_positive(&args[0]) {
    return Ok(bool_expr(val));
  }
  // NumericQ inputs (e.g. Sin[11]) get evaluated to a real f64 to decide.
  if let Some(b) = sign_via_numeric(&args[0], |f| f > 0.0) {
    return Ok(bool_expr(b));
  }
  Ok(sign_test_of_symbols("Positive", &args[0]))
}

/// Negative[x] - Tests if x is a negative number
pub fn negative_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 1 {
    return Err(InterpreterError::EvaluationError(
      "Negative expects exactly 1 argument".into(),
    ));
  }
  if let Some(r) = interval_sign(&args[0], "Negative") {
    return Ok(r);
  }
  // Negative on a non-real complex value is False.
  if has_nonzero_imag_part(&args[0]) {
    return Ok(bool_expr(false));
  }
  // Abs[z] (and a positive multiple) is non-negative, so it is never negative.
  if is_nonnegative_abs_form(&args[0]) {
    return Ok(bool_expr(false));
  }
  if let Some(val) = is_known_negative(&args[0]) {
    return Ok(bool_expr(val));
  }
  if let Some(b) = sign_via_numeric(&args[0], |f| f < 0.0) {
    return Ok(bool_expr(b));
  }
  Ok(sign_test_of_symbols("Negative", &args[0]))
}

/// NonPositive[x] - Tests if x is <= 0
pub fn non_positive_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 1 {
    return Err(InterpreterError::EvaluationError(
      "NonPositive expects exactly 1 argument".into(),
    ));
  }
  if let Some(r) = interval_sign(&args[0], "NonPositive") {
    return Ok(r);
  }
  // A non-real complex value is not NonPositive.
  if has_nonzero_imag_part(&args[0]) {
    return Ok(bool_expr(false));
  }
  // NonPositive: x <= 0, i.e. negative or zero
  if is_zero(&args[0]) {
    return Ok(bool_expr(true));
  }
  if let Some(val) = is_known_negative(&args[0]) {
    return Ok(bool_expr(val));
  }
  // Real-valued numeric expressions (Pi - 3, Sqrt[2] - 2, …) are decided
  // by their numeric value, matching Positive/Negative.
  if let Some(b) = sign_via_numeric(&args[0], |f| f <= 0.0) {
    return Ok(bool_expr(b));
  }
  Ok(sign_test_of_symbols("NonPositive", &args[0]))
}

/// NonNegative[x] - Tests if x is >= 0
pub fn non_negative_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 1 {
    return Err(InterpreterError::EvaluationError(
      "NonNegative expects exactly 1 argument".into(),
    ));
  }
  if let Some(r) = interval_sign(&args[0], "NonNegative") {
    return Ok(r);
  }
  // A non-real complex value is not NonNegative.
  if has_nonzero_imag_part(&args[0]) {
    return Ok(bool_expr(false));
  }
  // NonNegative: x >= 0, i.e. positive or zero
  if is_zero(&args[0]) {
    return Ok(bool_expr(true));
  }
  // Abs[z] (and a positive multiple) is always >= 0.
  if is_nonnegative_abs_form(&args[0]) {
    return Ok(bool_expr(true));
  }
  if let Some(val) = is_known_positive(&args[0]) {
    return Ok(bool_expr(val));
  }
  // Real-valued numeric expressions (Pi - 3, Sqrt[2] - 2, …) are decided
  // by their numeric value, matching Positive/Negative.
  if let Some(b) = sign_via_numeric(&args[0], |f| f >= 0.0) {
    return Ok(bool_expr(b));
  }
  Ok(sign_test_of_symbols("NonNegative", &args[0]))
}

fn is_zero(expr: &Expr) -> bool {
  matches!(expr, Expr::Integer(0)) || matches!(expr, Expr::Real(f) if *f == 0.0)
}

/// PrimeQ[n] - Tests if n is a prime number
/// True if the Gaussian integer `re + im*I` is a Gaussian prime. A real
/// associate `p` is prime iff `|p|` is a rational prime with `|p| % 4 == 3`;
/// otherwise (both parts nonzero) the norm `re^2 + im^2` must be a rational
/// prime.
fn is_gaussian_prime(re: i128, im: i128) -> bool {
  let is_p =
    |n: i128| crate::functions::math_ast::is_prime_bigint(&BigInt::from(n));
  if re == 0 && im == 0 {
    false
  } else if re == 0 || im == 0 {
    let p = if re == 0 { im.abs() } else { re.abs() };
    is_p(p) && p % 4 == 3
  } else {
    is_p(re * re + im * im)
  }
}

pub fn prime_q_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.is_empty() || args.len() > 2 {
    return Err(InterpreterError::EvaluationError(
      "PrimeQ expects 1 or 2 arguments".into(),
    ));
  }

  // Optional `GaussianIntegers -> True` second argument selects the Gaussian
  // primality test for real integers. (Genuinely complex arguments always use
  // the Gaussian test, regardless of this option.) The rule may be a
  // `Rule[...]` FunctionCall or a `BinaryOp` with the Rule operator.
  let gaussian_opt = args.len() == 2 && {
    let rule_parts: Option<(&Expr, &Expr)> = match &args[1] {
      Expr::FunctionCall { name, args: ra }
        if name == "Rule" && ra.len() == 2 =>
      {
        Some((&ra[0], &ra[1]))
      }
      Expr::Rule {
        pattern,
        replacement,
      } => Some((pattern.as_ref(), replacement.as_ref())),
      _ => None,
    };
    matches!(rule_parts, Some((lhs, rhs))
      if matches!(lhs, Expr::Identifier(s) if s == "GaussianIntegers")
        && matches!(rhs, Expr::Identifier(s) if s == "True"))
  };

  // A genuinely complex argument is prime iff it is a Gaussian prime; a
  // non-integer complex value is never prime.
  if let Some(((rn, rd), (in_, id))) =
    crate::functions::math_ast::try_extract_complex_exact(&args[0])
    && in_ != 0
  {
    if rd == 1 && id == 1 {
      return Ok(bool_expr(is_gaussian_prime(rn, in_)));
    }
    return Ok(bool_expr(false));
  }

  // Real integer with `GaussianIntegers -> True`: test Gaussian primality of
  // the real associate.
  if gaussian_opt {
    match &args[0] {
      Expr::Integer(n) => return Ok(bool_expr(is_gaussian_prime(*n, 0))),
      Expr::BigInteger(n) => {
        use num_traits::Signed;
        let abs_n = n.abs();
        let is_three_mod_four = (&abs_n % 4u8) == BigInt::from(3);
        return Ok(bool_expr(
          is_three_mod_four
            && crate::functions::math_ast::is_prime_bigint(&abs_n),
        ));
      }
      _ => {}
    }
  }

  if let Expr::BigInteger(n) = &args[0] {
    use num_traits::Signed;
    let abs_n = if n.is_negative() {
      -n.clone()
    } else {
      n.clone()
    };
    return Ok(bool_expr(crate::functions::math_ast::is_prime_bigint(
      &abs_n,
    )));
  }
  // Only exact integers can be prime: wolframscript returns False for any
  // Real argument, even integer-valued ones (PrimeQ[2.0] -> False).
  let n = match &args[0] {
    Expr::Integer(n) => n.abs(),
    _ => return Ok(bool_expr(false)),
  };

  let is_prime = crate::functions::math_ast::is_prime_i128(n);
  Ok(bool_expr(is_prime))
}

/// CompositeQ[n] - Tests whether n is a composite number.
///
/// wolframscript's convention: a prime (real or Gaussian) is never composite;
/// a value that is not an explicit `NumberQ` (symbols, `Pi`, `Sqrt[2]`) is
/// never composite. Among the remaining numbers:
///   - exact real integers are composite iff `Abs[n] > 1` (so 0 and ±1 are not);
///   - exact Gaussian integers are composite iff their norm > 1 (so ±I are not);
///   - every other explicit number — inexact reals/complex, non-integer
///     rationals — is composite (e.g. `CompositeQ[6.5]`, `CompositeQ[1/2]`,
///     and even `CompositeQ[1.0]` are all True).
pub fn composite_q_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.is_empty() || args.len() > 2 {
    return Err(InterpreterError::EvaluationError(
      "CompositeQ expects 1 or 2 arguments".into(),
    ));
  }
  // CompositeQ[n, GaussianIntegers -> g]: the option selects the primality
  // test, exactly as in PrimeQ.
  if args.len() == 2
    && !matches!(
      crate::functions::expr_form::rule_parts(&args[1]),
      Some((Expr::Identifier(n), _, _)) if n == "GaussianIntegers"
    )
  {
    return Ok(unevaluated("CompositeQ", args));
  }

  // Primes (including Gaussian primes) are never composite.
  if matches!(&prime_q_ast(args)?, Expr::Identifier(s) if s == "True") {
    return Ok(bool_expr(false));
  }
  // Only explicit numbers can be composite.
  if !matches!(&number_q_ast(&args[..1])?, Expr::Identifier(s) if s == "True") {
    return Ok(bool_expr(false));
  }
  // Exact real integers: composite iff |n| > 1 (excludes 0 and ±1).
  match &args[0] {
    Expr::Integer(n) => return Ok(bool_expr(n.abs() > 1)),
    Expr::BigInteger(n) => {
      use num_traits::Signed;
      return Ok(bool_expr(n.abs() > BigInt::from(1)));
    }
    _ => {}
  }
  // Exact Gaussian integers: composite iff the norm exceeds 1 (excludes ±I).
  if let Some(((rn, rd), (in_, id))) =
    crate::functions::math_ast::try_extract_complex_exact(&args[0])
    && rd == 1
    && id == 1
    && in_ != 0
  {
    let norm = rn
      .saturating_mul(rn)
      .saturating_add(in_.saturating_mul(in_));
    return Ok(bool_expr(norm > 1));
  }
  // Any other explicit number (inexact real/complex, non-integer rational).
  Ok(bool_expr(true))
}

/// PrimePowerQ[n] - Tests if n is a power of a prime
pub fn prime_power_q_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 1 {
    return Err(InterpreterError::EvaluationError(
      "PrimePowerQ expects exactly 1 argument".into(),
    ));
  }
  let n = match &args[0] {
    Expr::Integer(n) => n.unsigned_abs(),
    Expr::BigInteger(n) => {
      use num_traits::Signed;
      let abs_n = n.abs();
      // Check if it's a prime power via factorization
      // For BigInteger, convert to u128 if possible
      if let Ok(v) = abs_n.clone().try_into() {
        v
      } else {
        // Too large to trial-divide: n is a prime power iff some exact
        // k-th root of it is prime.
        let bits = abs_n.bits() as u32;
        for k in 1..=bits {
          let r = abs_n.nth_root(k);
          if r.pow(k) == abs_n
            && crate::functions::math_ast::is_prime_bigint(&r)
          {
            return Ok(bool_expr(true));
          }
        }
        return Ok(bool_expr(false));
      }
    }
    // A machine number is not an exact number.
    other
      if crate::syntax::contains_inexact(other)
        && matches!(
          crate::evaluator::evaluate_function_call_ast("NumberQ", args),
          Ok(Expr::Identifier(ref t)) if t == "True"
        ) =>
    {
      crate::emit_message(&crate::syntax::format_message_with_expr(
        "PrimePowerQ::exact: Argument ",
        other,
        " in PrimePowerQ is not an exact number.",
      ));
      return Ok(unevaluated("PrimePowerQ", args));
    }
    // The reciprocal of a prime power is one as well.
    Expr::FunctionCall { name, args: parts }
      if name == "Rational"
        && matches!(parts.first(), Some(Expr::Integer(1 | -1))) =>
    {
      return prime_power_q_ast(&parts[1..]);
    }
    // A Gaussian integer is tested over the Gaussian integers.
    other if is_complex_number(other) => {
      let gaussian = matches!(
        (
          crate::evaluator::evaluate_function_call_ast("Re", args),
          crate::evaluator::evaluate_function_call_ast("Im", args),
        ),
        (
          Ok(Expr::Integer(_) | Expr::BigInteger(_)),
          Ok(Expr::Integer(_) | Expr::BigInteger(_))
        )
      );
      if !gaussian {
        return Ok(bool_expr(false));
      }
      return crate::evaluator::evaluate_function_call_ast(
        "PrimePowerQ",
        &[
          other.clone(),
          Expr::Rule {
            pattern: Box::new(Expr::Identifier("GaussianIntegers".into())),
            replacement: Box::new(Expr::Identifier("True".into())),
          },
        ],
      );
    }
    _ => return Ok(bool_expr(false)),
  };
  if n <= 1 {
    return Ok(bool_expr(false));
  }
  // Find a prime factor and check if n is a power of it
  let mut p: u128 = 0;
  let mut m = n;
  if m % 2 == 0 {
    p = 2;
    while m % 2 == 0 {
      m /= 2;
    }
  } else {
    let mut i: u128 = 3;
    while i * i <= m {
      if m % i == 0 {
        p = i;
        while m % i == 0 {
          m /= i;
        }
        break;
      }
      i += 2;
    }
    if p == 0 {
      // n itself is prime (no factor found)
      return Ok(bool_expr(true));
    }
  }
  // n is a prime power iff m == 1 after dividing out the single prime factor
  Ok(bool_expr(m == 1 && p > 0))
}

/// AssociationQ[expr] - Tests if the expression is an association
pub fn association_q_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 1 {
    return Err(InterpreterError::EvaluationError(
      "AssociationQ expects exactly 1 argument".into(),
    ));
  }
  let is_assoc = matches!(&args[0], Expr::Association(_));
  Ok(bool_expr(is_assoc))
}

/// MemberQ[list, elem] - Tests if elem is a member of list
/// `args` with a rendered graphic in first position replaced by the symbolic
/// expression it was built from, which is what `MemberQ` and `FreeQ` search
/// (as `Cases`, `Count` and `Position` do).
fn with_graphic_form(args: &[Expr]) -> Option<Vec<Expr>> {
  if !matches!(args.first(), Some(Expr::Graphics { .. })) {
    return None;
  }
  let form =
    crate::evaluator::part_extraction::graphics_symbolic_form(&args[0])?;
  let mut out = args.to_vec();
  out[0] = form;
  Some(out)
}

pub fn member_q_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if let Some(args) = with_graphic_form(args) {
    return member_q_ast(&args);
  }
  // A trailing `Heads -> True|False` option may follow the levelspec. The
  // arity check upstream allows for it, so a call that has no option is one
  // argument over the limit and is reported here instead.
  let all_args = args;
  let (args, heads) = split_heads_option(args);
  if args.len() < 2 || args.len() > 3 {
    crate::emit_message(&format!(
      "MemberQ::argb: MemberQ called with {} arguments; between 1 and 3 \
       arguments are expected.",
      all_args.len()
    ));
    return Ok(unevaluated("MemberQ", all_args));
  }

  let pattern = &args[1];

  // Parse optional level spec (3rd argument)
  let level_spec = if args.len() == 3 {
    parse_level_spec(&args[2])
  } else {
    (1, 1) // default: level {1}
  };

  fn search_at_levels(
    expr: &Expr,
    pattern: &Expr,
    level_spec: (i64, i64),
    current_level: i64,
    heads: bool,
  ) -> bool {
    // A rendered graphic nested in the expression is searched through the
    // symbolic `Graphics[…]` it was built from.
    if let Expr::Graphics { .. } = expr
      && let Some(symbolic) =
        crate::evaluator::part_extraction::graphics_symbolic_form(expr)
    {
      return search_at_levels(
        &symbolic,
        pattern,
        level_spec,
        current_level,
        heads,
      );
    }
    if current_level >= level_spec.0
      && current_level <= level_spec.1
      && crate::functions::list_helpers_ast::matches_pattern_ast(expr, pattern)
    {
      return true;
    }
    // Rational and Complex are atoms: do not descend into their parts.
    let is_atom_number = matches!(expr, Expr::FunctionCall { name, .. } if name == "Rational")
      || is_complex_number(expr);
    if current_level < level_spec.1 && !is_atom_number {
      // Under `Heads -> True` an expression's head is one of its parts, and
      // sits a level below the expression itself — `f` in `{f[a]}` is at
      // position `{1, 0}`, so at level 2.
      if heads
        && let Some(head) = head_part(expr)
        && search_at_levels(
          &head,
          pattern,
          level_spec,
          current_level + 1,
          heads,
        )
      {
        return true;
      }
      match expr {
        Expr::List(items) => {
          for item in items {
            if search_at_levels(
              item,
              pattern,
              level_spec,
              current_level + 1,
              heads,
            ) {
              return true;
            }
          }
        }
        Expr::Association(pairs) => {
          for (_, v) in pairs {
            if search_at_levels(
              v,
              pattern,
              level_spec,
              current_level + 1,
              heads,
            ) {
              return true;
            }
          }
        }
        Expr::FunctionCall { args: fn_args, .. } => {
          for arg in fn_args {
            if search_at_levels(
              arg,
              pattern,
              level_spec,
              current_level + 1,
              heads,
            ) {
              return true;
            }
          }
        }
        _ => {}
      }
    }
    false
  }

  Ok(bool_expr(search_at_levels(
    &args[0], pattern, level_spec, 0, heads,
  )))
}

/// Split a trailing `Heads -> True|False` option off an argument list,
/// reporting whether heads are to be searched. Absent the option they are
/// not — `MemberQ`'s default is `Heads -> False`.
fn split_heads_option(args: &[Expr]) -> (&[Expr], bool) {
  if let Some(Expr::Rule {
    pattern,
    replacement,
  }) = args.last()
    && matches!(&**pattern, Expr::Identifier(n) if n == "Heads")
  {
    let on = matches!(&**replacement, Expr::Identifier(v) if v == "True");
    return (&args[..args.len() - 1], on);
  }
  (args, false)
}

/// The head of an expression, as the expression it is — what `Heads -> True`
/// adds to the parts being searched. `None` for an atom, which has no head to
/// search into.
fn head_part(expr: &Expr) -> Option<Expr> {
  match expr {
    Expr::FunctionCall { name, .. } => Some(Expr::Identifier(name.clone())),
    Expr::List(_) => Some(id_expr("List")),
    Expr::Association(_) => Some(id_expr("Association")),
    _ => None,
  }
}

/// Parse a level spec like {2}, {1, 3}, Infinity, or a plain integer.
fn parse_level_spec(spec: &Expr) -> (i64, i64) {
  use num_traits::ToPrimitive;
  match spec {
    Expr::Integer(n) => (1, n.to_i64().unwrap_or(1)),
    Expr::Identifier(s) if s == "Infinity" => (1, i64::MAX),
    Expr::List(items) if items.len() == 1 => {
      if let Expr::Integer(n) = &items[0] {
        let lvl = n.to_i64().unwrap_or(1);
        (lvl, lvl)
      } else {
        (1, 1)
      }
    }
    Expr::List(items) if items.len() == 2 => {
      let lo = if let Expr::Integer(n) = &items[0] {
        n.to_i64().unwrap_or(1)
      } else {
        1
      };
      let hi = if let Expr::Integer(n) = &items[1] {
        n.to_i64().unwrap_or(1)
      } else if let Expr::Identifier(s) = &items[1] {
        if s == "Infinity" { i64::MAX } else { 1 }
      } else {
        1
      };
      (lo, hi)
    }
    _ => (1, 1),
  }
}

/// FreeQ[expr, form] - Tests if expr is free of form
pub fn free_q_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if let Some(args) = with_graphic_form(args) {
    return free_q_ast(&args);
  }
  // FreeQ[…, Heads -> False] does not look at the heads.
  if let Some((Expr::Identifier(option), heads, _)) = args
    .last()
    .and_then(crate::functions::expr_form::rule_parts)
    && option == "Heads"
    && args.len() >= 3
  {
    let levels = if args.len() > 3 {
      args[2].clone()
    } else {
      Expr::List(vec![Expr::Integer(0), id_expr("Infinity")].into())
    };
    let parts = crate::evaluator::evaluate_function_call_ast(
      "Level",
      &[
        args[0].clone(),
        levels,
        crate::helpers::rule_expr(id_expr("Heads"), heads.clone()),
      ],
    )?;
    let Expr::List(parts) = &parts else {
      return Ok(unevaluated("FreeQ", args));
    };
    return Ok(bool_expr(!parts.iter().any(|p| {
      crate::functions::list_helpers_ast::matches_pattern_ast(p, &args[1])
    })));
  }
  // FreeQ[expr, form, levelspec]: True when no part of expr at the
  // given levels matches form. Invalid specs emit ::level.
  if args.len() == 3 {
    let is_level_int = |e: &Expr| {
      matches!(e, Expr::Integer(_))
        || matches!(e, Expr::Identifier(s) | Expr::Constant(s) if s == "Infinity")
        || matches!(e, Expr::FunctionCall { name, args }
          if name == "DirectedInfinity" && args.len() == 1)
    };
    let spec_ok = match &args[2] {
      e if is_level_int(e) => true,
      Expr::List(parts) => match parts.as_slice() {
        [n] => matches!(n, Expr::Integer(_)),
        [m, n] => is_level_int(m) && is_level_int(n),
        _ => false,
      },
      _ => false,
    };
    if !spec_ok {
      crate::emit_message(&crate::syntax::format_message_with_expr(
        "FreeQ::level: Level specification ",
        &args[2],
        " is not of the form n, {n} or {m, n}.",
      ));
      return Ok(unevaluated("FreeQ", args));
    }
    let parts = crate::functions::list_helpers_ast::level_unified_ast(&[
      args[0].clone(),
      args[2].clone(),
    ])?;
    if let Expr::List(ref parts) = parts {
      let any = parts.iter().any(|p| {
        crate::functions::list_helpers_ast::matches_pattern_ast(p, &args[1])
      });
      return Ok(bool_expr(!any));
    }
    return Ok(unevaluated("FreeQ", args));
  }
  if args.len() != 2 {
    return Err(InterpreterError::EvaluationError(
      "FreeQ expects exactly 2 arguments".into(),
    ));
  }

  let form = match &args[1] {
    Expr::FunctionCall { name, args }
      if name == "HoldPattern" && args.len() == 1 =>
    {
      &args[0]
    }
    form => form,
  };
  let form_str = expr_to_string(form);

  // A packed array object or a tree is an atom: nothing inside it counts as
  // a part, so only the object itself can match.
  if is_atomic_object(&args[0]) {
    let matches_whole =
      crate::functions::list_helpers_ast::matches_pattern_ast(&args[0], form);
    return Ok(bool_expr(!matches_whole));
  }

  // A symbol is searched for by name in a single pass, without rendering
  // or cloning the subexpressions it is compared against.
  // (`I` is a number here: the `I` inside `1 + 2 I` is no part of it.)
  if let Expr::Identifier(name) = form
    && name != "I"
  {
    return Ok(bool_expr(!mentions_any_symbol(&args[0], &[name.as_str()])));
  }

  use crate::functions::calculus_ast::expr_str_eq;

  /// Check if `needles` args are a subset of `haystack` args (for Flat+Orderless ops)
  fn is_args_subset(haystack: &[Expr], needles: &[Expr]) -> bool {
    let mut used = vec![false; haystack.len()];
    'outer: for needle in needles {
      for (i, h) in haystack.iter().enumerate() {
        if !used[i] && expr_str_eq(h, needle) {
          used[i] = true;
          continue 'outer;
        }
      }
      return false;
    }
    true
  }

  fn is_form_symbol(form: &Expr, name: &str) -> bool {
    matches!(form, Expr::Identifier(s) if s == name)
  }

  fn is_number_factor(e: &Expr) -> bool {
    matches!(
      e,
      Expr::Integer(_)
        | Expr::BigInteger(_)
        | Expr::Real(_)
        | Expr::BigFloat(..)
    ) || matches!(e, Expr::FunctionCall { name, .. } if name == "Rational")
  }

  fn is_atom(e: &Expr) -> bool {
    matches!(
      e,
      Expr::Identifier(_)
        | Expr::Constant(_)
        | Expr::Integer(_)
        | Expr::BigInteger(_)
        | Expr::Real(_)
        | Expr::BigFloat(..)
        | Expr::String(_)
    )
  }

  /// Whether `expr` is the literal `form`. Rendering every subexpression
  /// to text made FreeQ quadratic in the size of the expression; an atom
  /// can only equal an atom, so only like with like is rendered, and an
  /// identical structure is accepted without rendering at all.
  fn literal_form_matches(expr: &Expr, form: &Expr, form_str: &str) -> bool {
    if is_atom(form) != is_atom(expr) {
      return false;
    }
    if let (Expr::Identifier(a), Expr::Identifier(b)) = (expr, form) {
      return a == b;
    }
    crate::evaluator::pattern_matching::expr_equal(expr, form)
      || expr_to_string(expr) == form_str
        && crate::syntax::same_imaginary_units(expr, form)
  }

  fn contains_form(
    expr: &Expr,
    form: &Expr,
    form_str: &str,
    use_pattern: bool,
  ) -> bool {
    // A held operator form (`a - b`, `-x`) is searched as the call its
    // FullForm shows (`Plus[a, Times[-1, b]]`), so its parts are found.
    let canonical;
    let expr = if matches!(expr, Expr::BinaryOp { .. } | Expr::UnaryOp { .. }) {
      canonical =
        crate::evaluator::dispatch::complex_and_special::canonical_operator_call(
          expr,
        );
      &canonical
    } else if let Expr::Graphics { .. } = expr
      && let Some(symbolic) =
        crate::evaluator::part_extraction::graphics_symbolic_form(expr)
    {
      // A rendered graphic nested in the expression is searched through
      // the symbolic `Graphics[…]` it was built from.
      canonical = symbolic;
      &canonical
    } else {
      expr
    };
    // Check pattern match or exact string match
    if use_pattern {
      if crate::functions::list_helpers_ast::matches_pattern_ast(expr, form) {
        return true;
      }
    } else if literal_form_matches(expr, form, form_str) {
      return true;
    }
    // Rational and Complex are atoms: their internal parts (numerator/
    // denominator, real/imaginary) are not free-standing subexpressions, so
    // FreeQ does not descend into them. Only the head symbol can still match
    // (Head[1/2] = Rational, Head[a + b I] = Complex).
    let atom_head = if matches!(expr, Expr::FunctionCall { name, .. } if name == "Rational")
    {
      Some("Rational")
    } else if is_complex_number(expr) {
      Some("Complex")
    } else {
      None
    };
    if let Some(h) = atom_head {
      if is_form_symbol(form, h) {
        return true;
      }
      if use_pattern {
        let head_expr = id_expr(h);
        if crate::functions::list_helpers_ast::matches_pattern_ast(
          &head_expr, form,
        ) {
          return true;
        }
      }
      return false;
    }
    match expr {
      Expr::List(items) => {
        // Check if form matches the head "List"
        if is_form_symbol(form, "List") {
          return true;
        }
        // When using pattern matching, also check if the head identifier
        // itself matches the pattern (e.g. _Symbol matches "List" since
        // Head[List] is Symbol).
        if use_pattern {
          let head_expr = id_expr("List");
          if crate::functions::list_helpers_ast::matches_pattern_ast(
            &head_expr, form,
          ) {
            return true;
          }
        }
        items
          .iter()
          .any(|e| contains_form(e, form, form_str, use_pattern))
      }
      Expr::FunctionCall {
        name,
        args: fn_args,
        ..
      } => {
        // Check if form is a symbol matching this function's head
        if is_form_symbol(form, name) {
          return true;
        }
        // When using pattern matching, also check if the head identifier
        // itself matches the pattern.
        if use_pattern {
          let head_expr = Expr::Identifier(name.clone());
          if crate::functions::list_helpers_ast::matches_pattern_ast(
            &head_expr, form,
          ) {
            return true;
          }
        }
        // For Flat+Orderless functions (Plus, Times), check if form's args
        // are a subset of this function's args
        if !use_pattern
          && let Expr::FunctionCall {
            name: form_name,
            args: form_args,
            ..
          } = form
          && name == form_name
          && !form_args.is_empty()
          && form_args.len() < fn_args.len()
          && (name == "Plus" || name == "Times")
          && is_args_subset(fn_args, form_args)
        {
          return true;
        }
        // The unit of `2 I x` belongs to the number `2 I`.
        let merged = name == "Times"
          && is_form_symbol(form, "I")
          && fn_args.iter().any(is_number_factor);
        fn_args
          .iter()
          .filter(|e| !(merged && is_form_symbol(e, "I")))
          .any(|e| contains_form(e, form, form_str, use_pattern))
      }
      // `Defer[Int][u, x]`: the head `Defer[Int]` is a subexpression too,
      // so `FreeQ[…, Defer[Int]]` and `FreeQ[…, Int]` both find it.
      Expr::CurriedCall {
        func,
        args: call_args,
      } => {
        contains_form(func, form, form_str, use_pattern)
          || call_args
            .iter()
            .any(|e| contains_form(e, form, form_str, use_pattern))
      }
      Expr::BinaryOp {
        op, left, right, ..
      } => {
        // Check if operator's head matches the form symbol
        if let Expr::Identifier(s) = form {
          let matches = match op {
            BinaryOperator::Plus => s == "Plus",
            BinaryOperator::Minus => s == "Plus",
            BinaryOperator::Times => s == "Times",
            BinaryOperator::Power => s == "Power",
            BinaryOperator::Divide => s == "Times",
            _ => false,
          };
          if matches {
            return true;
          }
        }
        contains_form(left, form, form_str, use_pattern)
          || contains_form(right, form, form_str, use_pattern)
      }
      Expr::UnaryOp { operand, .. } => {
        contains_form(operand, form, form_str, use_pattern)
      }
      // Everything else — rules, comparisons, associations, patterns, pure
      // functions — through the canonical decomposition, so `FreeQ` sees the
      // parts its FullForm shows. Without this a rule read out of
      // `DownValues` looks free of everything written inside it, which is how
      // a package inspects its own rule base.
      other => match crate::functions::expr_form::decompose_expr(other) {
        crate::functions::expr_form::ExprForm::Composite { head, children } => {
          if is_form_symbol(form, &head) {
            return true;
          }
          if use_pattern {
            let head_expr = Expr::Identifier(head);
            if crate::functions::list_helpers_ast::matches_pattern_ast(
              &head_expr, form,
            ) {
              return true;
            }
          }
          children
            .iter()
            .any(|e| contains_form(e, form, form_str, use_pattern))
        }
        crate::functions::expr_form::ExprForm::Atom(_) => false,
      },
    }
  }

  // Detect if the form is or contains a pattern (Blank, Pattern, etc.)
  let contains_pattern = crate::evaluator::pattern_matching::contains_pattern;
  let use_pattern = contains_pattern(form);

  Ok(bool_expr(!contains_form(
    &args[0],
    form,
    &form_str,
    use_pattern,
  )))
}

/// Whether any of the symbols `names` occurs in `expr` — the parts `FreeQ`
/// searches (heads included, a rendered graphic through the symbolic form it
/// was built from, `Rational`/`Complex` numbers only by their heads), so
/// `!mentions_any_symbol(e, &[s])` is `FreeQ[e, s]`. One walk answers for
/// all the names at once.
pub(crate) fn mentions_any_symbol(expr: &Expr, names: &[&str]) -> bool {
  let named = |s: &str| names.contains(&s);
  // A packed array object or a tree is an atom, and never a symbol.
  if is_atomic_object(expr) {
    return false;
  }
  match expr {
    Expr::Identifier(s) | Expr::Constant(s) => return named(s),
    Expr::Integer(_)
    | Expr::BigInteger(_)
    | Expr::Real(_)
    | Expr::BigFloat(..)
    | Expr::String(_) => return false,
    Expr::BinaryOp { .. } | Expr::UnaryOp { .. } => {
      // A held operator form is searched as the call its FullForm shows.
      let call =
        crate::evaluator::dispatch::complex_and_special::canonical_operator_call(
          expr,
        );
      return match &call {
        Expr::BinaryOp {
          op, left, right, ..
        } => {
          let head = match op {
            BinaryOperator::Plus | BinaryOperator::Minus => Some("Plus"),
            BinaryOperator::Times | BinaryOperator::Divide => Some("Times"),
            BinaryOperator::Power => Some("Power"),
            _ => None,
          };
          head.is_some_and(named)
            || mentions_any_symbol(left, names)
            || mentions_any_symbol(right, names)
        }
        Expr::UnaryOp { operand, .. } => mentions_any_symbol(operand, names),
        call => mentions_any_symbol(call, names),
      };
    }
    Expr::Graphics { .. } => {
      if let Some(symbolic) =
        crate::evaluator::part_extraction::graphics_symbolic_form(expr)
      {
        return mentions_any_symbol(&symbolic, names);
      }
    }
    _ => {}
  }
  // Rational and Complex are atoms: only their heads are found.
  if matches!(expr, Expr::FunctionCall { name, .. } if name == "Rational") {
    return named("Rational");
  }
  if is_complex_number(expr) {
    return named("Complex");
  }
  match expr {
    Expr::List(items) => {
      named("List") || items.iter().any(|e| mentions_any_symbol(e, names))
    }
    Expr::FunctionCall { name, args } => {
      named(name) || args.iter().any(|e| mentions_any_symbol(e, names))
    }
    Expr::CurriedCall { func, args } => {
      mentions_any_symbol(func, names)
        || args.iter().any(|e| mentions_any_symbol(e, names))
    }
    // Everything else through the canonical decomposition FullForm shows.
    other => match crate::functions::expr_form::decompose_expr(other) {
      crate::functions::expr_form::ExprForm::Composite { head, children } => {
        named(&head) || children.iter().any(|e| mentions_any_symbol(e, names))
      }
      crate::functions::expr_form::ExprForm::Atom(_) => false,
    },
  }
}

/// SquareFreeQ[n] - Tests if an integer has no repeated prime factors
/// True when `n` has no repeated prime factor. Zero is not square-free.
fn is_squarefree_i128(n: i128) -> bool {
  if n == 0 {
    return false;
  }
  let mut num = n.unsigned_abs();
  let mut count = 0;
  while num.is_multiple_of(2) {
    count += 1;
    num /= 2;
    if count > 1 {
      return false;
    }
  }
  let mut i: u128 = 3;
  while i * i <= num {
    count = 0;
    while num.is_multiple_of(i) {
      count += 1;
      num /= i;
      if count > 1 {
        return false;
      }
    }
    i += 2;
  }
  true
}

/// SquareFreeQ for a univariate polynomial. In characteristic 0 a polynomial
/// `p` is square-free exactly when `gcd(p, p')` is a constant (degree 0). Only
/// polynomials in a single symbol are handled; `None` is returned for anything
/// else (multivariate polynomials, rational or transcendental expressions),
/// leaving the caller to return the call unevaluated.
fn poly_square_free_q(expr: &Expr) -> Option<bool> {
  use crate::evaluator::evaluate_expr_to_expr;
  let is_true = |e: &Expr| matches!(e, Expr::Identifier(s) if s == "True");
  let call =
    |name: &str, args: Vec<Expr>| evaluate_expr_to_expr(&call(name, args)).ok();

  // Restrict to a single symbol variable; multivariate PolynomialGCD is not
  // reliable enough to build the square-free test on.
  let vars_expr = call("Variables", vec![expr.clone()])?;
  let Expr::List(vars) = &vars_expr else {
    return None;
  };
  if vars.len() != 1 || !matches!(vars[0], Expr::Identifier(_)) {
    return None;
  }
  let var = vars[0].clone();

  // Must actually be a polynomial in that variable (excludes e.g. x + 1/x).
  if !is_true(&call("PolynomialQ", vec![expr.clone(), var.clone()])?) {
    return None;
  }

  let deriv = call("D", vec![expr.clone(), var.clone()])?;
  let gcd = call("PolynomialGCD", vec![expr.clone(), deriv])?;
  // Square-free iff the gcd carries no power of the variable.
  Some(is_true(&call("FreeQ", vec![gcd, var])?))
}

/// SquareFreeQ of a polynomial in several variables: true when the GCD of
/// the polynomial and all its partial derivatives involves none of them.
fn multivariate_square_free_q(
  p: &Expr,
) -> Result<Option<bool>, InterpreterError> {
  use crate::evaluator::evaluate_function_call_ast as ev;
  let vars_expr = ev("Variables", std::slice::from_ref(p))?;
  let Expr::List(vars) = &vars_expr else {
    return Ok(None);
  };
  if vars.len() < 2 {
    return Ok(None);
  }
  let poly = ev("PolynomialQ", &[p.clone(), Expr::List(vars.clone())])?;
  if !matches!(&poly, Expr::Identifier(t) if t == "True") {
    return Ok(None);
  }
  let mut gcd_args = vec![p.clone()];
  for v in vars {
    gcd_args.push(ev("D", &[p.clone(), v.clone()])?);
  }
  let g = ev("PolynomialGCD", &gcd_args)?;
  if matches!(&g, Expr::FunctionCall { name, .. } if name == "PolynomialGCD") {
    return Ok(None);
  }
  let any_var = crate::helpers::call("Alternatives", vars.to_vec());
  let free = ev("FreeQ", &[g, any_var])?;
  Ok(Some(matches!(&free, Expr::Identifier(t) if t == "True")))
}

/// Whether a factor of a term of `e` is a negative power of something that
/// is no number.
fn has_symbolic_denominator(e: &Expr) -> bool {
  use crate::functions::polynomial_ast::{
    collect_additive_terms, collect_multiplicative_factors,
  };
  collect_additive_terms(e).iter().any(|term| {
    collect_multiplicative_factors(term).iter().any(|factor| {
      crate::functions::symbolic_sums::as_power(factor).is_some_and(
        |(base, exponent)| {
          matches!(exponent, Expr::Integer(n) if n < 0) && !is_numeric_q(&base)
        },
      )
    })
  })
}

pub fn square_free_q_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 1 {
    return Err(InterpreterError::EvaluationError(
      "SquareFreeQ expects exactly 1 argument".into(),
    ));
  }
  match &args[0] {
    Expr::Integer(n) => Ok(bool_expr(is_squarefree_i128(*n))),
    // A rational p/q is square-free when both p and q are square-free
    // (wolframscript: SquareFreeQ[3/2] -> True, SquareFreeQ[12/5] -> False).
    Expr::FunctionCall { name, args: rargs }
      if name == "Rational" && rargs.len() == 2 =>
    {
      if let (Expr::Integer(p), Expr::Integer(q)) = (&rargs[0], &rargs[1]) {
        Ok(bool_expr(is_squarefree_i128(*p) && is_squarefree_i128(*q)))
      } else {
        Ok(unevaluated("SquareFreeQ", args))
      }
    }
    // A complex number that is no Gaussian integer is not either.
    e if is_complex_number(e)
      && !matches!(
        crate::functions::math_ast::try_extract_complex_exact(e),
        Some(((_, 1), (_, 1)))
      ) =>
    {
      Ok(bool_expr(false))
    }
    // An explicit real number is never square-free (SquareFreeQ[5.0] -> False).
    Expr::Real(_) => Ok(bool_expr(false)),
    // A string is an atom with no square factor, like a symbol.
    Expr::String(_) => Ok(bool_expr(true)),
    // What has a variable in a denominator is no polynomial.
    e if has_symbolic_denominator(e) => Ok(bool_expr(false)),
    Expr::BigInteger(n) => {
      use num_traits::Zero;
      let mut num = if n < &BigInt::from(0) {
        -n.clone()
      } else {
        n.clone()
      };
      if num.is_zero() {
        return Ok(bool_expr(false));
      }
      let two = BigInt::from(2);
      let mut count = 0;
      while &num % &two == BigInt::from(0) {
        count += 1;
        num /= &two;
        if count > 1 {
          return Ok(bool_expr(false));
        }
      }
      let mut i = BigInt::from(3);
      while &i * &i <= num {
        count = 0;
        while &num % &i == BigInt::from(0) {
          count += 1;
          num /= &i;
          if count > 1 {
            return Ok(bool_expr(false));
          }
        }
        i += 2;
      }
      Ok(bool_expr(true))
    }
    // Univariate polynomials: square-free via gcd(p, p'). A multivariate
    // polynomial is square free when it has no common factor with all its
    // partial derivatives.
    other => {
      if let Some((re, im)) =
        crate::functions::math_ast::expr_to_gaussian_int(other)
        && im != 0
      {
        return Ok(
          crate::functions::math_ast::gaussian_square_free((re, im))
            .map_or_else(|| unevaluated("SquareFreeQ", args), bool_expr),
        );
      }
      // Powers of a variable: a fractional one leaves no polynomial, and a
      // symbolic or irrational one counts as a variable of its own.
      fn powers(e: &Expr, out: &mut Vec<(Expr, Expr)>) {
        match crate::functions::symbolic_sums::as_power(e) {
          Some((base, exponent)) if !matches!(exponent, Expr::Integer(_)) => {
            if matches!(base, Expr::Identifier(_)) && !is_numeric_q(&base) {
              out.push((e.clone(), exponent));
            }
          }
          _ => {
            if matches!(
              crate::evaluator::pattern_matching::get_expr_head(e).as_str(),
              "Plus" | "Times" | "Power"
            ) {
              for child in crate::syntax::expr_children(e) {
                powers(child, out);
              }
            }
          }
        }
      }
      let mut found = Vec::new();
      powers(other, &mut found);
      if found
        .iter()
        .any(|(_, x)| crate::functions::math_ast::expr_to_rational(x).is_some())
      {
        return Ok(bool_expr(false));
      }
      let mut plain = other.clone();
      for (i, (power, _)) in found.iter().enumerate() {
        plain = crate::functions::polynomial_ast::substitute_expr(
          &plain,
          power,
          &Expr::Identifier(format!("Woxi$power{i}")),
        );
      }
      let other = &plain;
      match poly_square_free_q(other) {
        Some(b) => Ok(bool_expr(b)),
        None => Ok(
          multivariate_square_free_q(other)?
            .map_or_else(|| unevaluated("SquareFreeQ", args), bool_expr),
        ),
      }
    }
  }
}

/// PalindromeQ[expr] - Tests if expr is a palindrome
/// Works with strings, lists, and integers
pub fn palindrome_q_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 1 {
    return Err(InterpreterError::EvaluationError(
      "PalindromeQ expects exactly 1 argument".into(),
    ));
  }
  match &args[0] {
    Expr::String(s) => {
      let is_palindrome = s.chars().eq(s.chars().rev());
      Ok(bool_expr(is_palindrome))
    }
    Expr::List(items) => {
      let is_palindrome = items
        .iter()
        .zip(items.iter().rev())
        .all(|(a, b)| expr_to_string(a) == expr_to_string(b));
      Ok(bool_expr(is_palindrome))
    }
    Expr::Integer(n) => {
      let s = n.to_string();
      let is_palindrome = s.chars().eq(s.chars().rev());
      Ok(bool_expr(is_palindrome))
    }
    Expr::BigInteger(n) => {
      let s = n.to_string();
      let is_palindrome = s.chars().eq(s.chars().rev());
      Ok(bool_expr(is_palindrome))
    }
    _ => Ok(unevaluated("PalindromeQ", args)),
  }
}

/// `Divisible[a, 0]`: wolframscript's `divz` message, and the call stays
/// unevaluated.
fn divisible_by_zero(a: &Expr, b: &Expr) -> Expr {
  let call = unevaluated("Divisible", &[a.clone(), b.clone()]);
  crate::emit_message(&crate::syntax::format_message_pieces(&[
    crate::syntax::MessagePiece::Text(
      "Divisible::divz: The argument ".to_string(),
    ),
    crate::syntax::MessagePiece::Expr(b),
    crate::syntax::MessagePiece::Text(" in ".to_string()),
    crate::syntax::MessagePiece::Expr(&call),
    crate::syntax::MessagePiece::Text(" should be nonzero.".to_string()),
  ]));
  call
}

/// Divisibility test for exact complex (Gaussian rational) arguments.
/// Returns None when an argument is not an exact complex number.
fn gaussian_divisible(
  a: &Expr,
  b: &Expr,
) -> Option<Result<Expr, InterpreterError>> {
  use super::math_ast::try_extract_complex_exact;
  use num_traits::Zero;

  let ((arn, ard), (ain, aid)) = try_extract_complex_exact(a)?;
  let ((brn, brd), (bin, bid)) = try_extract_complex_exact(b)?;
  let big = |n: i128| BigInt::from(n);
  // Bring each number to the form (p1 + p2*I)/den over a common denominator.
  let scale = |rn: i128, rd: i128, in_: i128, id: i128| {
    let den = big(rd) * big(id);
    let p1 = big(rn) * (&den / big(rd));
    let p2 = big(in_) * (&den / big(id));
    (p1, p2, den)
  };
  let (p1, p2, da) = scale(arn, ard, ain, aid);
  let (q1, q2, db) = scale(brn, brd, bin, bid);
  let norm = &q1 * &q1 + &q2 * &q2;
  if norm.is_zero() {
    return Some(Ok(divisible_by_zero(a, b)));
  }
  // a/b = (p * conj(q) * db) / (da * |q|^2)
  let re = (&p1 * &q1 + &p2 * &q2) * &db;
  let im = (&p2 * &q1 - &p1 * &q2) * &db;
  let denom = &da * &norm;
  Some(Ok(bool_expr(
    (&re % &denom).is_zero() && (&im % &denom).is_zero(),
  )))
}

/// Divisible[n, m] - Tests if n is divisible by m
/// Returns unevaluated if arguments are not exact numbers (non-integer Reals)
pub fn divisible_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  use num_traits::Zero;

  if args.len() != 2 {
    return Err(InterpreterError::EvaluationError(
      "Divisible expects exactly 2 arguments".into(),
    ));
  }

  let unevaluated = || unevaluated("Divisible", args);

  // Extract an exact rational (numerator, denominator) from an argument.
  // Returns Ok(Some(...)) for an exact number, Ok(None) for a symbolic value
  // (stay unevaluated, no message), or Err-signaled `::exact` for a Real.
  enum Exact {
    Rational(BigInt, BigInt),
    Inexact,
    Symbolic,
  }
  let classify = |e: &Expr| -> Exact {
    match e {
      Expr::Integer(n) => Exact::Rational(BigInt::from(*n), BigInt::from(1)),
      Expr::BigInteger(n) => Exact::Rational(n.clone(), BigInt::from(1)),
      Expr::FunctionCall { name, args: ra }
        if name == "Rational" && ra.len() == 2 =>
      {
        match (&ra[0], &ra[1]) {
          (Expr::Integer(p), Expr::Integer(q)) => {
            Exact::Rational(BigInt::from(*p), BigInt::from(*q))
          }
          _ => Exact::Symbolic,
        }
      }
      // Reals (even integer-valued like 12.) are not exact numbers.
      Expr::Real(_) | Expr::BigFloat(_, _) => Exact::Inexact,
      _ => Exact::Symbolic,
    }
  };

  let exact_message = |e: &Expr| {
    crate::emit_message(&crate::syntax::format_message_pieces(&[
      crate::syntax::MessagePiece::Text(
        "Divisible::exact: Argument ".to_string(),
      ),
      crate::syntax::MessagePiece::Expr(e),
      crate::syntax::MessagePiece::Text(" in ".to_string()),
      crate::syntax::MessagePiece::Expr(&unevaluated()),
      crate::syntax::MessagePiece::Text(" is not an exact number.".to_string()),
    ]));
  };

  // Gaussian rationals: Divisible[a, b] is True iff a/b is a Gaussian integer.
  if (is_complex_number(&args[0]) || is_complex_number(&args[1]))
    && let Some(r) = gaussian_divisible(&args[0], &args[1])
  {
    return r;
  }

  // Exact numeric quantities beyond the rationals (2 Pi, Sqrt[6]): a is
  // divisible by b when a/b is an integer. A quotient that does not reduce
  // to a rational is decided only when its value is not near an integer.
  let symbolic = |e: &Expr| matches!(classify(e), Exact::Symbolic);
  if (symbolic(&args[0]) || symbolic(&args[1]))
    && args.iter().all(|a| {
      is_numeric_q(a) && !crate::functions::math_ast::contains_float(a)
    })
  {
    let quotient =
      crate::evaluator::evaluate_expr_to_expr(&Expr::FunctionCall {
        name: "Times".to_string(),
        args: vec![
          args[0].clone(),
          Expr::FunctionCall {
            name: "Power".to_string(),
            args: vec![args[1].clone(), Expr::Integer(-1)].into(),
          },
        ]
        .into(),
      })?;
    return Ok(match classify(&quotient) {
      Exact::Rational(n, d) => bool_expr((n % d).is_zero()),
      _ => match crate::functions::math_ast::try_eval_to_f64(&quotient) {
        Some(q) if (q - q.round()).abs() > 1e-8 => bool_expr(false),
        Some(_) => unevaluated(),
        None => match crate::evaluator::evaluate_function_call_ast(
          "N",
          std::slice::from_ref(&quotient),
        )
        .ok()
        .as_ref()
        .and_then(crate::functions::math_ast::try_extract_complex_float)
        {
          Some((re, im))
            if (re - re.round()).abs() > 1e-8
              || (im - im.round()).abs() > 1e-8 =>
          {
            bool_expr(false)
          }
          _ => unevaluated(),
        },
      },
    });
  }

  // wolframscript reports the FIRST non-exact argument.
  let (na, da) = match classify(&args[0]) {
    Exact::Rational(n, d) => (n, d),
    Exact::Inexact => {
      exact_message(&args[0]);
      return Ok(unevaluated());
    }
    Exact::Symbolic => return Ok(unevaluated()),
  };
  let (nb, db) = match classify(&args[1]) {
    Exact::Rational(n, d) => (n, d),
    Exact::Inexact => {
      exact_message(&args[1]);
      return Ok(unevaluated());
    }
    Exact::Symbolic => return Ok(unevaluated()),
  };

  if nb.is_zero() {
    return Ok(divisible_by_zero(&args[0], &args[1]));
  }

  // Divisible[a, b] is True iff a/b is an integer. With a = na/da and
  // b = nb/db, a/b = (na*db)/(da*nb); it is an integer iff (da*nb) divides
  // (na*db).
  let numer = na * &db;
  let denom = da * &nb;
  Ok(bool_expr((numer % denom).is_zero()))
}

/// Check if an expression represents a complex number (has nonzero imaginary part).
/// In Wolfram Language, I, 3*I, 2+3*I, Complex[a,b] are all Complex atoms.
/// Symbolic combinations like `Pi*I` or `a*I` stay as Times (not Complex).
pub fn is_complex_number(expr: &Expr) -> bool {
  // I itself is Complex[0, 1]
  if let Expr::Identifier(name) = expr {
    return name == "I";
  }
  // A complex number is a small arithmetic tree of numbers and I; anything
  // else (a list, a call, a deep or wide tree) is ruled out without the
  // full-expression scans below, which made `MapAt` over a large matrix
  // quadratic.
  fn shaped_like_number(e: &Expr, depth: u8) -> bool {
    if depth > 4 {
      return false;
    }
    match e {
      Expr::Integer(_)
      | Expr::BigInteger(_)
      | Expr::Real(_)
      | Expr::BigFloat(..)
      | Expr::Identifier(_)
      | Expr::Constant(_) => true,
      Expr::FunctionCall { name, args } => {
        matches!(
          name.as_str(),
          "Complex" | "Plus" | "Times" | "Power" | "Rational" | "Sqrt"
        ) && args.len() <= 3
          && args.iter().all(|a| shaped_like_number(a, depth + 1))
      }
      Expr::BinaryOp { left, right, .. } => {
        shaped_like_number(left, depth + 1)
          && shaped_like_number(right, depth + 1)
      }
      Expr::UnaryOp { operand, .. } => shaped_like_number(operand, depth + 1),
      _ => false,
    }
  }
  if !shaped_like_number(expr, 0) {
    return false;
  }
  // A real rational has no imaginary part to look for; the extraction below
  // would reduce it again, which is slow for huge numerators.
  if super::math_ast::is_exact_rational(expr) {
    return false;
  }
  // Check exact complex extraction (integer/rational components)
  if let Some((_, (im_num, _))) =
    super::math_ast::try_extract_complex_exact(expr)
    && im_num != 0
  {
    return true;
  }
  if super::math_ast::try_extract_complex_exact_beyond_i128(expr).is_some() {
    return true;
  }
  // Float complex extraction: only treat as Complex when the expression
  // actually contains a Real / BigFloat literal — symbolic constants like
  // Pi or E should keep Times[Pi, I] as a Times expression, not coerce to
  // a float complex.
  // A machine imaginary part that is zero still makes a complex number
  // when the `I` is written out: `1. + 0.*I` is Complex[1., 0.].
  fn mentions_i(e: &Expr) -> bool {
    matches!(e, Expr::Identifier(n) if n == "I")
      || crate::syntax::expr_children(e).into_iter().any(mentions_i)
  }
  if contains_real_literal(expr)
    && let Some((_, im)) = super::math_ast::try_extract_complex_float(expr)
    && (im != 0.0 || mentions_i(expr))
  {
    return true;
  }
  false
}

/// Whether `expr` is a directed-infinity object: `Infinity`, `-Infinity`
/// (stored as `Times[-1, Infinity]`), `ComplexInfinity`, or an explicit
/// `DirectedInfinity[…]`. In Wolfram all of these have Head `DirectedInfinity`.
pub fn is_directed_infinity(expr: &Expr) -> bool {
  let is_inf_sym = |e: &Expr| {
    matches!(e, Expr::Identifier(s) | Expr::Constant(s)
      if s == "Infinity" || s == "ComplexInfinity")
  };
  match expr {
    _ if is_inf_sym(expr) => true,
    Expr::FunctionCall { name, .. } if name == "DirectedInfinity" => true,
    // -Infinity = Times[-1, Infinity] (FunctionCall or BinaryOp form).
    Expr::FunctionCall { name, args } if name == "Times" => {
      args.iter().any(is_inf_sym)
    }
    Expr::BinaryOp {
      op: BinaryOperator::Times,
      left,
      right,
    } => is_inf_sym(left) || is_inf_sym(right),
    Expr::UnaryOp {
      op: UnaryOperator::Minus,
      operand,
    } => is_inf_sym(operand),
    _ => false,
  }
}

/// Rational and Complex numbers are atomic (AtomQ → True): their internal
/// numerator/denominator (a `Rational[n, d]` call) and real/imaginary
/// structure (a Plus-Times tree) must not be traversed by structural
/// operations like Map, Apply, Scan, Level, Cases, or Position.
pub fn is_atomic_number(expr: &Expr) -> bool {
  // Only an integer numerator and denominator make the `Rational` atom; an
  // unevaluated `Rational[a, b c]` is an ordinary call whose parts rules
  // still reach.
  matches!(expr, Expr::FunctionCall { name, args } if name == "Rational"
    && args.len() == 2
    && args
      .iter()
      .all(|a| matches!(a, Expr::Integer(_) | Expr::BigInteger(_))))
    || is_complex_number(expr)
}

/// Check whether the expression contains any actual Real/BigFloat node.
pub fn contains_real_literal(expr: &Expr) -> bool {
  crate::functions::math_ast::numeric_utils::contains_inexact_real(expr)
}

/// Head[expr] - Returns the head of an expression
/// Head of an opaque rendered object (`Image`, or `Graphics`/`Graphics3D`
/// and heads like `GeoGraphics` that override it). `None` for any other
/// expression. Shared by `Head` and typed blanks such as `_Graphics`, so the
/// two can never disagree.
pub fn rendered_object_head(expr: &Expr) -> Option<&str> {
  match expr {
    Expr::Image { .. } => Some("Image"),
    Expr::Graphics { is_3d, head, .. } => Some(match head {
      Some(h) => h.as_str(),
      None if *is_3d => "Graphics3D",
      None => "Graphics",
    }),
    _ => None,
  }
}

pub fn head_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 1 {
    return Err(InterpreterError::EvaluationError(
      "Head expects exactly 1 argument".into(),
    ));
  }
  // Head consumes the wrapper: `Head[Unevaluated[1 + 2]]` is `Plus`, like
  // Length. Rubi's `FixRhsIntRule` decides whether a rule's right-hand side is
  // already an `Int[…]` this way, so without the strip every rule gets wrapped
  // in a spurious `Simp[…]`.
  let args =
    std::slice::from_ref(crate::evaluator::strip_unevaluated_ref(&args[0]));
  // Check for complex number patterns before the general match
  if is_complex_number(&args[0]) {
    return Ok(id_expr("Complex"));
  }
  // Infinity, -Infinity and ComplexInfinity are DirectedInfinity[…] objects,
  // not symbols/products, so their Head is DirectedInfinity.
  if is_directed_infinity(&args[0]) {
    return Ok(id_expr("DirectedInfinity"));
  }
  let head = match &args[0] {
    Expr::Integer(_) | Expr::BigInteger(_) => "Integer",
    Expr::Real(_) | Expr::BigFloat(_, _) => "Real",
    Expr::String(_) => "String",
    Expr::Identifier(_) => "Symbol",
    Expr::List(_) => "List",
    Expr::Association(_) => "Association",
    // `y_ : 2` is the shorthand for Optional[y_, 2] (Blank / Pattern /
    // PatternTest already report their own heads further down).
    Expr::PatternOptional { .. } => "Optional",
    // `Nearest[data, opts…]` stands for a NearestFunction.
    Expr::FunctionCall {
      name,
      args: call_args,
    } if name == "Nearest"
      && crate::evaluator::function_application::is_nearest_function_head(
        call_args,
      ) =>
    {
      "NearestFunction"
    }
    // A number applied like a head (`10[2, 5]`) is stored as a call named
    // after the number; its head is that number, not a symbol.
    Expr::FunctionCall { name, .. } => {
      if let Ok(n) = name.parse::<num_bigint::BigInt>() {
        return Ok(crate::functions::math_ast::numeric_utils::bigint_to_expr(
          n,
        ));
      }
      if let Ok(r) = name.parse::<f64>()
        && name.contains('.')
      {
        return Ok(Expr::Real(r));
      }
      return Ok(Expr::Identifier(name.clone()));
    }
    // f[a][b] — the head is the inner call expression itself, not a symbol.
    Expr::CurriedCall { func, .. } => {
      return Ok((**func).clone());
    }
    Expr::Rule { .. } => "Rule",
    Expr::RuleDelayed { .. } => "RuleDelayed",
    Expr::BinaryOp { op, left, .. } => {
      match op {
        BinaryOperator::Plus => "Plus",
        BinaryOperator::Minus => "Plus", // Minus is represented as Plus internally
        BinaryOperator::Times => "Times",
        // In Wolfram, a/b is Times[a, Power[b, -1]], but 1/b is Power[b, -1]
        BinaryOperator::Divide => {
          if matches!(left.as_ref(), Expr::Integer(1)) {
            "Power"
          } else {
            "Times"
          }
        }
        BinaryOperator::Power => "Power",
        BinaryOperator::And => "And",
        BinaryOperator::Or => "Or",
        BinaryOperator::StringJoin => "StringJoin",
        BinaryOperator::Alternatives => "Alternatives",
      }
    }
    Expr::UnaryOp { op, .. } => match op {
      UnaryOperator::Minus => "Times",
      UnaryOperator::Not => "Not",
    },
    Expr::Comparison { operators, .. } => {
      // A uniform chain (all operators the same) has head equal to that operator.
      // A mixed chain has head "Inequality". A single-op comparison also uses
      // the operator name directly.
      let first = operators.first().copied();
      let all_same = operators.iter().all(|op| Some(*op) == first);
      if all_same {
        match first {
          Some(ComparisonOp::Equal) => "Equal",
          Some(ComparisonOp::NotEqual) => "Unequal",
          Some(ComparisonOp::Less) => "Less",
          Some(ComparisonOp::LessEqual) => "LessEqual",
          Some(ComparisonOp::Greater) => "Greater",
          Some(ComparisonOp::GreaterEqual) => "GreaterEqual",
          Some(ComparisonOp::SameQ) => "SameQ",
          Some(ComparisonOp::UnsameQ) => "UnsameQ",
          None => "Equal",
        }
      } else {
        "Inequality"
      }
    }
    Expr::Map { .. } => "Map",
    Expr::Apply { .. } => "Apply",
    Expr::Part { .. } => "Part",
    Expr::Function { .. } | Expr::NamedFunction { .. } => "Function",
    Expr::Pattern {
      name, blank_type, ..
    } if name.is_empty() => match blank_type {
      2 => "BlankSequence",
      3 => "BlankNullSequence",
      _ => "Blank",
    },
    Expr::Pattern { .. } => "Pattern",
    Expr::PatternTest { .. } => "PatternTest",
    Expr::Image { .. } | Expr::Graphics { .. } => {
      rendered_object_head(&args[0]).unwrap_or("Symbol")
    }
    Expr::Slot(_) => "Slot",
    _ => "Symbol",
  };
  Ok(id_expr(head))
}

/// Length[expr] - Returns the number of elements at the top level of an expression
pub fn length_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 1 {
    return Err(InterpreterError::EvaluationError(
      "Length expects exactly 1 argument".into(),
    ));
  }
  // Unevaluated[expr] is consumed by Length: count elements of expr directly.
  let stripped = crate::evaluator::strip_unevaluated_ref(&args[0]);
  // A Tree and a BooleanFunction["BDD" -> …] object are atoms: they have no
  // parts to count.
  if is_fully_atomic_object(stripped)
    || crate::functions::boolean_ast::bdd_from_object(stripped).is_some()
  {
    return Ok(Expr::Integer(0));
  }
  // A rendered graphic (`Graphics3D[…]`, a plot's `Graphics[…]`) counts the
  // parts of the symbolic expression it was built from, the same structure
  // `Part`/`First`/`Last` already reach into — so `Length[gr]` matches
  // `Length` of the `Graphics3D[primitives, opts…]` it displays as.
  if let Expr::Graphics { .. } = &stripped {
    return match crate::evaluator::part_extraction::graphics_symbolic_form(
      stripped,
    ) {
      Some(symbolic) => length_ast(std::slice::from_ref(&symbolic)),
      None => Ok(Expr::Integer(0)),
    };
  }
  // A QuantityArray counts the elements of the array it stands for.
  if let Some((dims, _, _)) =
    crate::functions::quantity_ast::quantity_array_parts(stripped)
  {
    return Ok(Expr::Integer(dims[0] as i128));
  }
  // SparseArray[Automatic, dims, default, rules]: Length is its first
  // dimension, like a dense array (not the count of canonical-form parts).
  if let Expr::FunctionCall { name, args: sa } = &stripped
    && name == "SparseArray"
    && sa.len() == 4
    && let Expr::List(dims) = &sa[1]
    && let Some(Expr::Integer(d)) = dims.first()
  {
    return Ok(Expr::Integer(*d));
  }
  if let Some(children) =
    crate::functions::expr_form::infinity_children(stripped)
  {
    return Ok(Expr::Integer(children.len() as i128));
  }
  // Rational[n, d] and Complex[re, im] are atoms: Length is 0 however the
  // number is spelled (`2 + 3 I` as well as `Complex[2, 3]`).
  if is_complex_number(stripped) {
    return Ok(Expr::Integer(0));
  }
  let len = match &stripped {
    Expr::List(items) => items.len() as i128,
    Expr::Association(items) => items.len() as i128,
    Expr::FunctionCall { name, .. } if name == "Rational" => 0,
    Expr::FunctionCall { name, args }
      if name == "NumericArray"
        && args.len() == 1
        && matches!(args[0], Expr::List(_)) =>
    {
      1
    }
    // ByteArray["base64"] — length is number of bytes
    Expr::FunctionCall { name, args }
      if name == "ByteArray" && args.len() == 1 =>
    {
      if let Expr::String(b64) = &args[0] {
        use base64::Engine;
        let engine = base64::engine::general_purpose::STANDARD;
        if let Ok(decoded) = engine.decode(b64) {
          decoded.len() as i128
        } else {
          1
        }
      } else if let Expr::List(items) = &args[0]
        && items.iter().all(|e| matches!(e, Expr::Integer(0..=255)))
      {
        items.len() as i128
      } else {
        1
      }
    }
    Expr::FunctionCall { args, .. } => args.len() as i128,
    Expr::BinaryOp { .. } | Expr::UnaryOp { .. } => {
      if let Some((_head, ha_args)) =
        crate::functions::list_helpers_ast::expr_to_head_args(stripped)
      {
        ha_args.len() as i128
      } else {
        0
      }
    }
    Expr::Comparison {
      operands,
      operators,
    } => {
      // A mixed chain like `a < b <= c` is Inequality[a, Less, b, LessEqual, c]
      // (length 5); a uniform chain is Op[a, b, c] (length 3).
      let (_, args) =
        crate::syntax::comparison_head_and_args(operands, operators);
      args.len() as i128
    }
    // Everything else counts its FullForm parts, as the canonical
    // decomposition spells them: `x_` is Pattern[x, Blank[]] (2), `_Integer`
    // is Blank[Integer] (1), `a :> b` is RuleDelayed[a, b] (2). Genuine
    // atoms — Integer, Real, String, Identifier, … — come back as Atom and
    // have length 0.
    _ => match crate::functions::expr_form::decompose_expr(stripped) {
      crate::functions::expr_form::ExprForm::Composite { children, .. } => {
        children.len() as i128
      }
      crate::functions::expr_form::ExprForm::Atom(_) => 0,
    },
  };
  Ok(Expr::Integer(len))
}

/// Depth[expr] - Returns the depth of an expression
pub fn depth_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.is_empty() || args.len() > 2 {
    return Err(InterpreterError::EvaluationError(
      "Depth expects 1 or 2 arguments".into(),
    ));
  }
  // Depth[expr, Heads -> True] also counts the depth of compound heads.
  let heads = match args.get(1) {
    None => false,
    Some(Expr::List(options)) if options.is_empty() => false,
    Some(opt) => match crate::functions::expr_form::rule_parts(opt) {
      Some((Expr::Identifier(lhs), rhs, _)) if lhs == "Heads" => match rhs {
        Expr::Identifier(s) if s == "True" => true,
        Expr::Identifier(s) if s == "False" => false,
        _ => return Ok(unevaluated("Depth", args)),
      },
      _ => return Ok(unevaluated("Depth", args)),
    },
  };

  fn calc_depth(expr: &Expr, heads: bool) -> i128 {
    let calc_depth = |e: &Expr| calc_depth(e, heads);
    // Rational and Complex numbers are atoms with depth 1.
    if is_complex_number(expr)
      || matches!(expr, Expr::FunctionCall { name, .. } if name == "Rational")
    {
      return 1;
    }
    // A Tree or a Dataset is an atom through and through: Depth is 1, not the
    // depth of the structure it stores.
    if is_fully_atomic_object(expr)
      || crate::functions::dataset_ast::is_dataset(expr)
    {
      return 1;
    }
    // A rendered graphic descends into the symbolic expression it displays
    // as, matching `Part`'s reach into `Graphics3D[primitives, opts…]`.
    if let Expr::Graphics { .. } = expr {
      return match crate::evaluator::part_extraction::graphics_symbolic_form(
        expr,
      ) {
        Some(symbolic) => calc_depth(&symbolic),
        None => 1,
      };
    }
    // A SparseArray is an atom, but wolframscript reports its Depth as that of
    // the dense array it represents: 1 + rank (e.g. 2 for a vector, 3 for a
    // matrix). Do not descend into its stored {Automatic, dims, default, data}.
    if let Expr::FunctionCall { name, args: sa } = expr
      && name == "SparseArray"
      && sa.len() == 4
      && let Expr::List(dims) = &sa[1]
    {
      return 1 + dims.len() as i128;
    }
    // The structured matrices likewise.
    if let Some(dense) =
      crate::functions::linear_algebra_ast::structured_matrix_to_dense(expr)
    {
      return calc_depth(&dense);
    }
    // An expression with no parts is still one level deeper than an atom:
    // Depth[f[]] is 2, not 1, so the empty maximum is the depth of an atom.
    const NO_PARTS: i128 = 1;
    match expr {
      Expr::List(items) => {
        1 + items.iter().map(calc_depth).max().unwrap_or(NO_PARTS)
      }
      // A name such as "f[a]" stands for a compound head.
      Expr::FunctionCall { name, args } if heads && name.contains('[') => {
        let head_depth = crate::syntax::string_to_expr(name)
          .map_or(NO_PARTS, |h| calc_depth(&h));
        1 + args
          .iter()
          .map(calc_depth)
          .max()
          .unwrap_or(NO_PARTS)
          .max(head_depth)
      }
      Expr::FunctionCall { args, .. } => {
        1 + args.iter().map(calc_depth).max().unwrap_or(NO_PARTS)
      }
      // Depth counts positive-index parts only; the head (part 0) is
      // ignored, so only the arguments contribute.
      Expr::CurriedCall { func, args } => {
        let head_depth = if heads { calc_depth(func) } else { NO_PARTS };
        1 + args
          .iter()
          .map(calc_depth)
          .max()
          .unwrap_or(NO_PARTS)
          .max(head_depth)
      }
      Expr::Association(items) => {
        1 + items
          .iter()
          .flat_map(|(k, v)| [calc_depth(k), calc_depth(v)])
          .max()
          .unwrap_or(NO_PARTS)
      }
      // Operator and special forms (Power/Sqrt `x^2`, Comparison `a == b`,
      // Rule `a -> b`, Not `!a`, Slot `#`, DirectedInfinity, …) are decomposed
      // to their canonical FullForm so Depth descends into them and matches
      // Level and wolframscript. Plain atoms decompose to `Atom` → depth 1.
      _ => {
        use crate::functions::expr_form::{ExprForm, decompose_expr};
        match decompose_expr(expr) {
          ExprForm::Atom(_) => 1,
          ExprForm::Composite { children, .. } => {
            1 + children.iter().map(calc_depth).max().unwrap_or(0)
          }
        }
      }
    }
  }

  Ok(Expr::Integer(calc_depth(&args[0], heads)))
}

/// LeafCount[expr] - counts the number of atoms in the expression tree (including heads)
pub fn leaf_count_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  // LeafCount[expr, Heads -> False] leaves out the heads.
  let heads = match args {
    [_] => true,
    [_, opt] => match crate::functions::expr_form::rule_parts(opt) {
      Some((Expr::Identifier(n), Expr::Identifier(v), _))
        if n == "Heads" && (v == "True" || v == "False") =>
      {
        v == "True"
      }
      _ => return Ok(crate::helpers::unevaluated("LeafCount", args)),
    },
    _ => {
      return Err(InterpreterError::EvaluationError(
        "LeafCount expects 1 argument and an optional Heads option".into(),
      ));
    }
  };
  fn count_leaves(expr: &Expr, heads: bool) -> i128 {
    // (A `ByteArray` of something else than bytes is an ordinary call.)
    if let Expr::FunctionCall { name, args } = expr
      && name == "ByteArray"
      && !matches!(args.first(), Some(Expr::List(_) | Expr::String(_)))
    {
      return heads as i128
        + args.iter().map(|a| count_leaves(a, heads)).sum::<i128>();
    }
    // A packed array object, a tree or a dataset is a single leaf.
    if is_atomic_traversal_object(expr) {
      return 1;
    }
    // A complex number is the atom-like `Complex[re, im]`, its parts being
    // integers, reals or `Rational[n, d]`.
    let complex_leaves = |e: &Expr| {
      let part = |(n, d): (i128, i128)| {
        if n % d == 0 { 1 } else { 2 + heads as i128 }
      };
      let parts = match crate::functions::math_ast::try_extract_complex_exact(e)
      {
        Some((re, im)) => part(re) + part(im),
        None => 2,
      };
      parts + heads as i128
    };
    if is_complex_number(expr) {
      return complex_leaves(expr);
    }
    // A product has one numeric factor: `I x/2` is `Times[Complex[0, 1/2], x]`.
    if let Expr::FunctionCall { name, args } = expr
      && name == "Times"
      && args.iter().any(is_complex_number)
    {
      let (numbers, rest): (Vec<&Expr>, Vec<&Expr>) =
        args.iter().partition(|a| {
          is_complex_number(a)
            || matches!(a, Expr::Integer(_))
            || matches!(a, Expr::FunctionCall { name, .. } if name == "Rational")
        });
      if numbers.len() > 1 {
        let product = crate::functions::math_ast::times_ast(
          &numbers.into_iter().cloned().collect::<Vec<_>>(),
        );
        if let Ok(product) = product {
          if rest.is_empty() {
            return complex_leaves(&product);
          }
          return heads as i128
            + complex_leaves(&product)
            + rest.iter().map(|e| count_leaves(e, heads)).sum::<i128>();
        }
      }
    }
    // A rendered graphic counts the leaves of the symbolic expression it
    // displays as, matching `Part`'s reach into `Graphics3D[primitives,
    // opts…]`.
    if let Expr::Graphics { .. } = expr {
      return match crate::evaluator::part_extraction::graphics_symbolic_form(
        expr,
      ) {
        Some(symbolic) => count_leaves(&symbolic, heads),
        None => 1,
      };
    }
    match expr {
      // CurriedCall f[a,b][x,y]: head expression contributes its own leaves; no extra 1
      Expr::CurriedCall { func, args } => {
        let head = if heads { count_leaves(func, heads) } else { 0 };
        head + args.iter().map(|a| count_leaves(a, heads)).sum::<i128>()
      }
      // Association: 1 for the head plus the values' leaves — the keys and
      // the Rule wrappers are not parts of an association.
      Expr::Association(items) => {
        heads as i128
          + items
            .iter()
            .map(|(_, v)| match v {
              // A delayed entry stores the whole `k :> v` as its value.
              Expr::RuleDelayed { replacement, .. } => {
                count_leaves(replacement, heads)
              }
              _ => count_leaves(v, heads),
            })
            .sum::<i128>()
      }
      // Everything else counts its canonical FullForm tree: `a - b` is
      // Plus[a, Times[-1, b]], `a == b` is Equal[a, b], `x_` is
      // Pattern[x, Blank[]] — one leaf for the head plus the parts' leaves.
      _ => {
        use crate::functions::expr_form::{ExprForm, decompose_expr};
        match decompose_expr(expr) {
          ExprForm::Atom(_) => 1,
          ExprForm::Composite { children, .. } => {
            heads as i128
              + children
                .iter()
                .map(|c| count_leaves(c, heads))
                .sum::<i128>()
          }
        }
      }
    }
  }

  Ok(Expr::Integer(count_leaves(&args[0], heads)))
}

/// ByteCount[expr] - gives the number of bytes used internally to store expr
pub fn byte_count_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 1 {
    return Err(InterpreterError::EvaluationError(
      "ByteCount expects exactly 1 argument".into(),
    ));
  }

  fn count_bytes(expr: &Expr) -> i128 {
    match expr {
      // Atoms with data
      Expr::Integer(_) => 16, // machine integer: 16 bytes (Wolfram's representation)
      Expr::BigInteger(n) => {
        let (_, bytes) = n.to_bytes_le();
        16 + bytes.len() as i128
      }
      Expr::Real(_) => 16, // machine real: 16 bytes (Wolfram's representation)
      Expr::BigFloat(s, _) => 16 + s.len() as i128,
      // Strings: 32-byte header + 8 bytes per 8 characters of content
      Expr::String(s) => 32 + ((s.len() / 8) * 8) as i128,
      // Infinity is DirectedInfinity[1].
      Expr::Identifier(s) if s == "Infinity" => 64,
      // Symbols and constants are shared, so 0 bytes
      Expr::Identifier(_) => 0,
      Expr::Constant(_) => 0,
      // Slots
      Expr::Slot(_) | Expr::SlotSequence(_) => 8,
      // Compound expressions: 40-byte base + 8 bytes per slot + recursive sizes
      Expr::List(items) => {
        40 + 8 * items.len() as i128
          + items.iter().map(count_bytes).sum::<i128>()
      }
      Expr::FunctionCall { name, args } => {
        // Rational and Complex are packed types with fixed 56-byte size
        if name == "Rational" || name == "Complex" {
          return 56;
        }
        40 + 8 * args.len() as i128 + args.iter().map(count_bytes).sum::<i128>()
      }
      Expr::BinaryOp { left, right, .. } => {
        16 + count_bytes(left) + count_bytes(right)
      }
      Expr::UnaryOp { operand, .. } => 8 + count_bytes(operand),
      Expr::Comparison { operands, .. } => {
        8 * operands.len() as i128
          + operands.iter().map(count_bytes).sum::<i128>()
      }
      Expr::CompoundExpr(items) => {
        8 * items.len() as i128 + items.iter().map(count_bytes).sum::<i128>()
      }
      Expr::Association(items) => items
        .iter()
        .map(|(k, v)| 16 + count_bytes(k) + count_bytes(v))
        .sum::<i128>(),
      Expr::Rule {
        pattern,
        replacement,
      }
      | Expr::RuleDelayed {
        pattern,
        replacement,
      } => 16 + count_bytes(pattern) + count_bytes(replacement),
      Expr::ReplaceAll { expr, rules }
      | Expr::ReplaceRepeated { expr, rules } => {
        16 + count_bytes(expr) + count_bytes(rules)
      }
      Expr::Map { func, list }
      | Expr::Apply { func, list }
      | Expr::MapApply { func, list } => {
        16 + count_bytes(func) + count_bytes(list)
      }
      _ => 8, // fallback for other node types
    }
  }

  Ok(Expr::Integer(count_bytes(&args[0])))
}

/// Helper to format a real number
/// Helper to convert Expr to its FullForm string representation
pub fn expr_to_full_form(expr: &Expr) -> String {
  crate::functions::expr_form::full_form_text(expr)
}

/// FullForm[expr] - Returns a symbolic FullForm wrapper (like wolframscript).
/// The display layer (expr_to_output) renders the inner expr in FullForm notation.
pub fn full_form_ast(arg: &Expr) -> Result<Expr, InterpreterError> {
  Ok(call1("FullForm", arg.clone()))
}

/// Construct[f, a, b, c, ...] - Creates function call f[a, b, c, ...]
/// In Wolfram, Construct[f, a, b, c] returns f[a, b, c] (all args together)
/// To get curried calls like f[a][b][c], use Fold[Construct, f, {a, b, c}]
pub fn construct_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.is_empty() {
    return Err(InterpreterError::EvaluationError(
      "Construct expects at least 1 argument".into(),
    ));
  }

  // Get the head (function name)
  let head = &args[0];
  let func_args = &args[1..];

  // Construct[f, a, b, c] => f[a, b, c]; any other head h gives h[a, b, c].
  Ok(match head {
    Expr::Identifier(name) => Expr::FunctionCall {
      name: name.clone(),
      args: func_args.to_vec().into(),
    },
    _ => Expr::CurriedCall {
      func: Box::new(head.clone()),
      args: func_args.to_vec(),
    },
  })
}

/// LeapYearQ[year] or LeapYearQ[{year}] or LeapYearQ[DateObject[...]] - Tests if a year is a leap year
pub fn leap_year_q_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  // A bare symbol or arbitrary function call cannot be interpreted as a date;
  // Wolfram emits LeapYearQ::date and leaves the call unevaluated.
  // Neither is a fraction a date, but it is only no leap year.
  if matches!(&args[0], Expr::FunctionCall { name, .. } if name == "Rational") {
    return Ok(bool_expr(false));
  }
  if let Some(unevaluated) =
    crate::functions::datetime_ast::date_spec_error("LeapYearQ", args, args)
  {
    return Ok(unevaluated);
  }
  let extract_year = |e: &Expr| -> Option<i128> {
    match e {
      Expr::Integer(n) => Some(*n),
      Expr::BigInteger(n) => {
        use num_traits::ToPrimitive;
        n.to_i128()
      }
      _ => None,
    }
  };
  let year = match &args[0] {
    // Bare integers are not accepted by Wolfram's LeapYearQ
    Expr::Integer(_) | Expr::BigInteger(_) => {
      return Ok(bool_expr(false));
    }
    // Accept list format: LeapYearQ[{year}] or LeapYearQ[{year, month, day}]
    Expr::List(items) if !items.is_empty() => {
      // Months and days beyond their range reach into other years.
      let normalized = (items.len() > 1)
        .then(|| {
          crate::quietly(|| {
            crate::evaluator::evaluate_function_call_ast("DateList", args)
          })
          .ok()
        })
        .flatten();
      let year = match &normalized {
        Some(Expr::List(parts)) => parts.first().and_then(extract_year),
        _ => None,
      };
      if let Some(y) = year.or_else(|| extract_year(&items[0])) {
        y
      } else {
        crate::emit_message(&crate::syntax::format_message_with_expr(
          "LeapYearQ::date: Expression ",
          &args[0],
          " cannot be interpreted as a date specification.",
        ));
        return Ok(unevaluated("LeapYearQ", args));
      }
    }
    // Accept DateObject: LeapYearQ[DateObject[{year, ...}]]
    Expr::FunctionCall { name, args: dargs }
      if name == "DateObject" && !dargs.is_empty() =>
    {
      match &dargs[0] {
        Expr::List(items) if !items.is_empty() => match extract_year(&items[0])
        {
          Some(y) => y,
          None => return Ok(bool_expr(false)),
        },
        _ => return Ok(bool_expr(false)),
      }
    }
    // Accept string date specs: "2024" (year only) or ISO "2024-03-01".
    // Wolfram parses the string as a date and tests its year, so take the
    // leading run of digits as the year.
    Expr::String(s) => {
      let digits: String =
        s.trim().chars().take_while(char::is_ascii_digit).collect();
      match digits.parse::<i128>() {
        Ok(y) if !digits.is_empty() => y,
        // Any other string is read as a date ("March 2024"); one that is
        // no date at all reports LeapYearQ::date.
        _ => match crate::functions::datetime_ast::parse_date_string(s)
          .map(|(y, _, _)| Expr::List(vec![Expr::Integer(y as i128)].into()))
          .ok_or(())
        {
          Ok(Expr::List(ref parts)) if !parts.is_empty() => {
            match extract_year(&parts[0]) {
              Some(y) => y,
              None => return Ok(bool_expr(false)),
            }
          }
          _ => {
            crate::emit_message(&format!(
              "LeapYearQ::date: Expression {s} cannot be interpreted as a \
               date specification."
            ));
            return Ok(Expr::FunctionCall {
              name: "LeapYearQ".to_string(),
              args: args.to_vec().into(),
            });
          }
        },
      }
    }
    // Other forms return False
    _ => {
      return Ok(bool_expr(false));
    }
  };
  let is_leap = (year % 4 == 0 && year % 100 != 0) || year % 400 == 0;
  Ok(bool_expr(is_leap))
}

/// MatchQ[expr, pattern] - Tests if an expression matches a pattern
pub fn match_q_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 2 {
    return Err(InterpreterError::EvaluationError(
      "MatchQ expects exactly 2 arguments".into(),
    ));
  }
  // `MatchQ[Unevaluated[e], pat]` tests the expression as written; the
  // wrapper itself is not part of it.
  let subject = match &args[0] {
    Expr::FunctionCall { name, args: inner }
      if name == "Unevaluated" && inner.len() == 1 =>
    {
      &inner[0]
    }
    other => other,
  };
  // Use the bindings-tracking matcher so that repeated pattern variables
  // like {a_, b_, a_} correctly require both `a_` positions to bind to
  // the same value.
  let matches =
    crate::evaluator::pattern_matching::match_pattern(subject, &args[1])
      .is_some();
  Ok(bool_expr(matches))
}

/// SubsetQ[list1, list2] - Tests if list2 is a subset of list1
/// The display name of an expression's head, for ::heads messages.
fn head_name(e: &Expr) -> String {
  crate::evaluator::evaluate_function_call_ast("Head", std::slice::from_ref(e))
    .map_or_else(
      |_| "Symbol".to_string(),
      |h| crate::syntax::format_expr(&h, crate::syntax::ExprForm::Output),
    )
}

/// Element slices for the two subjects of SubsetQ/DisjointQ/
/// IntersectingQ. Differing heads emit `<F>::heads: Heads <H1> and
/// <H2> at positions 1 and 2 are expected to be the same.` and return
/// the unevaluated call; matching nonatomic heads (List or any common
/// head) yield their elements.
#[allow(clippy::type_complexity)]
/// Set-style predicates (SubsetQ, DisjointQ, IntersectingQ) compare the VALUES
/// of an association as a set, so convert an association argument to its list
/// of values and leave anything else untouched.
fn assoc_to_value_list(e: &Expr) -> Expr {
  match e {
    Expr::Association(pairs) => {
      Expr::List(pairs.iter().map(|(_, v)| v.clone()).collect())
    }
    other => other.clone(),
  }
}

fn same_head_elements<'a>(
  fname: &str,
  args: &'a [Expr],
) -> Result<Option<(&'a [Expr], &'a [Expr])>, Expr> {
  let elements = |e: &'a Expr| -> Option<(&'a str, &'a [Expr])> {
    match e {
      Expr::List(items) => Some(("List", items.as_slice())),
      Expr::FunctionCall { name, args } => {
        Some((name.as_str(), args.as_slice()))
      }
      _ => None,
    }
  };
  match (elements(&args[0]), elements(&args[1])) {
    (Some((h1, a)), Some((h2, b))) if h1 == h2 => Ok(Some((a, b))),
    _ => {
      let h1 = head_name(&args[0]);
      let h2 = head_name(&args[1]);
      if h1 != h2 {
        crate::emit_message(&format!(
          "{fname}::heads: Heads {h1} and {h2} at positions 1 and 2 are expected to be the same."
        ));
        // An atom other than a symbol is no set at all.
        if let Some(atom) = args.iter().find(|a| {
          !matches!(a, Expr::Identifier(_))
            && crate::functions::list_helpers_ast::sorting::is_atomic_arg(a)
        }) {
          crate::emit_message(&crate::syntax::format_message_with_expr(
            &format!("{fname}::lsa: List or association expected instead of "),
            atom,
            ".",
          ));
        }
        return Err(unevaluated(fname, args));
      }
      Ok(None)
    }
  }
}

pub fn subset_q_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 2 && args.len() != 3 {
    return Err(InterpreterError::EvaluationError(
      "SubsetQ expects 2 or 3 arguments".into(),
    ));
  }
  // Optional `SameTest -> f` (or `{SameTest -> f}`) as the third argument.
  let same_test: Option<&Expr> = if args.len() == 3 {
    match extract_same_test(&args[2]) {
      Some(f) => Some(f),
      None => {
        return Ok(unevaluated("SubsetQ", args));
      }
    }
  } else {
    None
  };
  // On associations, SubsetQ compares the VALUES as sets, and either argument
  // may be a list or an association (`SubsetQ[<|a->1,b->2|>, <|a->1|>]` is True).
  // Convert associations to their value lists so the shared logic applies.
  let pair_args =
    [assoc_to_value_list(&args[0]), assoc_to_value_list(&args[1])];
  let (superset, subset) = match same_head_elements("SubsetQ", &pair_args) {
    Ok(Some(pair)) => pair,
    Ok(None) => {
      return Ok(unevaluated("SubsetQ", args));
    }
    Err(_) => {
      return Ok(unevaluated("SubsetQ", args));
    }
  };
  if let Some(test) = same_test {
    // Every subset element y must be equivalent to some superset element x,
    // i.e. test[x, y] evaluates to True.
    for y in subset {
      let found = superset.iter().any(|x| {
        matches!(
          crate::functions::list_helpers_ast::apply_func_to_two_args(test, x, y),
          Ok(Expr::Identifier(ref s)) if s == "True"
        )
      });
      if !found {
        return Ok(bool_expr(false));
      }
    }
    return Ok(bool_expr(true));
  }
  // Default: structural membership.
  let superset_strs: Vec<String> =
    superset.iter().map(expr_to_string).collect();
  for elem in subset {
    let s = expr_to_string(elem);
    if !superset_strs.contains(&s) {
      return Ok(bool_expr(false));
    }
  }
  Ok(bool_expr(true))
}

/// Extract the function `f` from a `SameTest -> f` rule, or from a singleton
/// list `{SameTest -> f}`. Returns None for anything else.
fn extract_same_test(opt: &Expr) -> Option<&Expr> {
  let rule = match opt {
    Expr::List(items) if items.len() == 1 => &items[0],
    other => other,
  };
  match rule {
    Expr::Rule {
      pattern,
      replacement,
    } if matches!(pattern.as_ref(), Expr::Identifier(n) if n == "SameTest") => {
      Some(replacement)
    }
    _ => None,
  }
}

/// DisjointQ[a, b] - True if the subjects share no common elements.
pub fn disjoint_q_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  intersecting_or_disjoint(args, "DisjointQ", false)
}

/// IntersectingQ[a, b] - True if the subjects share a common element.
pub fn intersecting_q_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  intersecting_or_disjoint(args, "IntersectingQ", true)
}

fn intersecting_or_disjoint(
  args: &[Expr],
  fname: &str,
  want_common: bool,
) -> Result<Expr, InterpreterError> {
  if args.len() != 2 && args.len() != 3 {
    return Err(InterpreterError::EvaluationError(format!(
      "{fname} expects 2 or 3 arguments"
    )));
  }
  // Optional `SameTest -> f` (or `{SameTest -> f}`) as the third argument.
  let same_test: Option<&Expr> = if args.len() == 3 {
    match extract_same_test(&args[2]) {
      Some(f) => Some(f),
      None => {
        return Ok(unevaluated(fname, args));
      }
    }
  } else {
    None
  };
  // Associations are compared by their VALUES as sets (like SubsetQ), and
  // either argument may be a list or an association.
  // Against anything else an association keeps its head, for the `heads`
  // message.
  let collection = |e: &Expr| matches!(e, Expr::List(_) | Expr::Association(_));
  let pair_args = if collection(&args[0]) && collection(&args[1]) {
    [assoc_to_value_list(&args[0]), assoc_to_value_list(&args[1])]
  } else {
    [args[0].clone(), args[1].clone()]
  };
  let (a, b) = match same_head_elements(fname, &pair_args) {
    Ok(Some(pair)) => pair,
    Ok(None) => {
      return Ok(unevaluated(fname, args));
    }
    Err(_) => {
      return Ok(unevaluated(fname, args));
    }
  };
  let has_common = if let Some(test) = same_test {
    // A common element exists iff some pair satisfies test[x, y] (x from the
    // first subject, y from the second).
    a.iter().any(|x| {
      b.iter().any(|y| {
        matches!(
          crate::functions::list_helpers_ast::apply_func_to_two_args(test, x, y),
          Ok(Expr::Identifier(ref s)) if s == "True"
        )
      })
    })
  } else {
    let a_strs: Vec<String> = a.iter().map(expr_to_string).collect();
    b.iter().any(|e| a_strs.contains(&expr_to_string(e)))
  };
  Ok(bool_expr(has_common == want_common))
}

/// DuplicateFreeQ[list] - True if `list` has no duplicated elements (default
/// test is SameQ). DuplicateFreeQ[list, test] treats two elements as duplicates
/// when `test[x, y]` gives True, following DeleteDuplicates order (the retained
/// element is the first argument). Works on any non-atomic expression, not only
/// Lists; atoms leave the call unevaluated after emitting the `normal` message.
pub fn duplicate_free_q_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  // A third argument is accepted and ignored.
  if args.len() == 3 {
    return duplicate_free_q_ast(&args[..2]);
  }
  if args.is_empty() || args.len() > 3 {
    return Ok(unevaluated("DuplicateFreeQ", args));
  }
  // The subject must be a non-atomic expression (List or any head[...]).
  let values: Vec<Expr>;
  let elements: &[Expr] = match &args[0] {
    Expr::List(items) => items,
    Expr::FunctionCall { args: inner, .. } => inner,
    // An association stands for its values.
    Expr::Association(pairs) => {
      values = pairs.iter().map(|(_, v)| v.clone()).collect();
      &values
    }
    _ => {
      crate::emit_message(&crate::syntax::format_message_with_expr(
        "DuplicateFreeQ::normal: Nonatomic expression expected at position 1 in ",
        &unevaluated("DuplicateFreeQ", args),
        ".",
      ));
      return Ok(unevaluated("DuplicateFreeQ", args));
    }
  };

  if args.len() == 2 {
    // Custom test: an element is a duplicate when `test[kept, elem]` is True
    // for some earlier retained element.
    let test = &args[1];
    let mut kept: Vec<&Expr> = Vec::new();
    for elem in elements {
      let is_dup = kept.iter().any(|x| {
        matches!(
          crate::functions::list_helpers_ast::apply_func_to_two_args(test, x, elem),
          Ok(Expr::Identifier(ref s)) if s == "True"
        )
      });
      if is_dup {
        return Ok(bool_expr(false));
      }
      kept.push(elem);
    }
    return Ok(bool_expr(true));
  }

  // Default: structural (SameQ) equality, compared via canonical rendering.
  let mut seen: std::collections::HashSet<String> =
    std::collections::HashSet::new();
  for elem in elements {
    if !seen.insert(expr_to_string(elem)) {
      return Ok(bool_expr(false));
    }
  }
  Ok(bool_expr(true))
}

/// PossibleZeroQ[expr] - Tests if expr is possibly zero
/// Uses symbolic simplification and numeric evaluation to determine
/// whether an expression could be zero.
pub fn possible_zero_q_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 1 {
    return Ok(unevaluated("PossibleZeroQ", args));
  }
  let expr = &args[0];

  // 1. Structural zero check
  if is_structural_zero(expr) {
    return Ok(bool_expr(true));
  }

  // 2. Non-numeric atoms that can never be zero
  match expr {
    Expr::String(_) => return Ok(bool_expr(false)),
    Expr::Identifier(name) => match name.as_str() {
      "True" | "False" | "Infinity" | "ComplexInfinity" | "Indeterminate" => {
        return Ok(bool_expr(false));
      }
      _ => {}
    },
    _ => {}
  }

  // 3. Known nonzero constants
  if let Expr::Constant(c) = expr {
    match c.as_str() {
      "Pi" | "E" | "Degree" | "EulerGamma" | "Catalan" | "GoldenRatio"
      | "Glaisher" | "Khinchin" => {
        return Ok(bool_expr(false));
      }
      _ => {}
    }
  }

  // 4. Known positive/negative numbers are not zero
  if let Some(true) = is_known_positive(expr) {
    return Ok(bool_expr(false));
  }
  if let Some(true) = is_known_negative(expr) {
    return Ok(bool_expr(false));
  }

  // 5. Evaluate at complex sample points for the free symbols, at growing
  //    precision (see `zero_test` for how Wolfram's rules are matched).
  if let Some(zero) =
    crate::functions::math_ast::zero_test::numeric_zero_test(expr)
  {
    return Ok(bool_expr(zero));
  }

  // 6. Simplify the expression and check
  let simplified = crate::functions::polynomial_ast::simplify_expr(expr);
  if is_structural_zero(&simplified) {
    return Ok(bool_expr(true));
  }

  // 7. Try numeric evaluation on the simplified expression
  if let Some(val) = crate::functions::math_ast::try_eval_to_f64(&simplified) {
    return Ok(bool_expr(val.abs() < 1e-10));
  }

  // 8. Try numeric evaluation on the original expression
  if let Some(val) = crate::functions::math_ast::try_eval_to_f64(expr) {
    return Ok(bool_expr(val.abs() < 1e-10));
  }

  // 9. For complex-valued expressions, evaluate via N[] and check magnitude.
  let n_call = call1("N", expr.clone());
  if let Ok(num) = crate::evaluator::evaluate_expr_to_expr(&n_call)
    && let Some((re, im)) =
      crate::functions::math_ast::try_extract_complex_float(&num)
    && (re.abs() + im.abs()) < 1e-10
  {
    return Ok(bool_expr(true));
  }

  // 10. For expressions we can't evaluate numerically, return False
  // (matches Wolfram behavior for symbolic unknowns like x)
  Ok(bool_expr(false))
}

/// Check if an expression is structurally zero (literal 0, 0.0, 0/1, Complex[0,0], etc.)
fn is_structural_zero(expr: &Expr) -> bool {
  match expr {
    Expr::Integer(0) => true,
    Expr::Real(f) => *f == 0.0,
    Expr::BigInteger(n) => {
      use num_traits::Zero;
      n.is_zero()
    }
    Expr::BigFloat(digits, _) => {
      crate::functions::math_ast::numeric_utils::bigfloat_digits_are_zero(
        digits,
      )
    }
    Expr::FunctionCall { name, args }
      if name == "Rational" && args.len() == 2 =>
    {
      is_structural_zero(&args[0])
    }
    Expr::FunctionCall { name, args }
      if name == "Complex" && args.len() == 2 =>
    {
      is_structural_zero(&args[0]) && is_structural_zero(&args[1])
    }
    _ => false,
  }
}

/// MandelbrotSetIterationCount[c] — the number of iterates z_k of
/// z -> z^2 + c (from z_0 = 0) with |z_k| <= 2, capped at MaxIterations
/// (default 1000, also settable as a positional second argument). A point
/// already outside radius 2 after one step gives 0; orbits that never
/// leave give the cap itself, except points inside the exactly-decided
/// main cardioid or period-2 bulb, which report cap + 1. Lists thread when
/// every leaf is numeric; unknown options emit ::optx.
pub fn mandelbrot_set_iteration_count_ast(
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  use crate::functions::list_helpers_ast::expr_to_complex_parts;

  let unevaluated = || Ok(unevaluated("MandelbrotSetIterationCount", args));
  if args.is_empty() {
    return unevaluated();
  }
  let call_str = || {
    format!(
      "MandelbrotSetIterationCount[{}]",
      args
        .iter()
        .map(expr_to_output)
        .collect::<Vec<_>>()
        .join(", ")
    )
  };

  let mut max_iter: usize = 1000;
  let mut rest_start = 1;
  if args.len() >= 2 {
    match &args[1] {
      Expr::Integer(n) => {
        max_iter = (*n).max(0) as usize;
        rest_start = 2;
      }
      Expr::Real(_) | Expr::BigInteger(_) | Expr::BigFloat(..) => {
        rest_start = 2;
      }
      _ => {}
    }
  }
  for (i, arg) in args.iter().enumerate().skip(rest_start) {
    let (lhs, rhs) = match arg {
      Expr::Rule {
        pattern,
        replacement,
      }
      | Expr::RuleDelayed {
        pattern,
        replacement,
      } => (pattern.as_ref(), replacement.as_ref()),
      Expr::FunctionCall { name, args: rargs }
        if (name == "Rule" || name == "RuleDelayed") && rargs.len() == 2 =>
      {
        (&rargs[0], &rargs[1])
      }
      other => {
        crate::emit_message(&crate::syntax::format_message_with_expr(
          "MandelbrotSetIterationCount::nonopt: Options expected (instead of ",
          other,
          &format!(
            ") beyond position {} in {}. An option must be a rule or a list of rules.",
            i + 1,
            call_str()
          ),
        ));
        return unevaluated();
      }
    };
    match lhs {
      Expr::Identifier(s) if s == "MaxIterations" => {
        if let Expr::Integer(n) = rhs {
          max_iter = (*n).max(0) as usize;
        }
      }
      Expr::Identifier(s) if s == "WorkingPrecision" => {}
      _ => {
        crate::emit_message(&crate::syntax::format_message_with_expr(
          "MandelbrotSetIterationCount::optx: Unknown option ",
          arg,
          &format!(" in {}.", call_str()),
        ));
        return unevaluated();
      }
    }
  }

  fn count(x: f64, y: f64, max_iter: usize) -> i128 {
    let xq = x - 0.25;
    let q = xq * xq + y * y;
    if q * (q + xq) <= 0.25 * y * y || (x + 1.0) * (x + 1.0) + y * y <= 0.0625 {
      return max_iter as i128 + 1; // exactly inside: never escapes
    }
    let (mut zx, mut zy) = (0.0_f64, 0.0_f64);
    for k in 1..=max_iter {
      let nx = zx * zx - zy * zy + x;
      let ny = 2.0 * zx * zy + y;
      zx = nx;
      zy = ny;
      if zx * zx + zy * zy > 4.0 {
        return k as i128 - 1;
      }
    }
    max_iter as i128
  }

  fn all_leaves_numeric(e: &Expr) -> bool {
    match e {
      Expr::List(items) => items.iter().all(all_leaves_numeric),
      _ => expr_to_complex_parts(e)
        .is_some_and(|(x, y)| x.is_finite() && y.is_finite()),
    }
  }
  if !all_leaves_numeric(&args[0]) {
    return unevaluated();
  }
  fn thread(e: &Expr, max_iter: usize) -> Expr {
    if let Expr::List(items) = e {
      Expr::List(
        items
          .iter()
          .map(|it| thread(it, max_iter))
          .collect::<Vec<_>>()
          .into(),
      )
    } else {
      let (x, y) = expr_to_complex_parts(e).unwrap();
      Expr::Integer(count(x, y, max_iter))
    }
  }
  Ok(thread(&args[0], max_iter))
}

/// MandelbrotSetMemberQ[c] — True when the complex number c is in the
/// Mandelbrot set, False otherwise. Points inside the main cardioid or the
/// period-2 bulb are decided exactly; everything else iterates z -> z^2 + c
/// (escape radius 2) up to MaxIterations (default 1000, also settable as a
/// positional second argument), returning True with a ::maxiter warning when
/// the orbit has not escaped by then. Lists thread elementwise, but only when
/// every leaf is numeric — otherwise the whole call stays unevaluated, like
/// wolframscript.
pub fn mandelbrot_set_member_q_ast(
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  use crate::functions::list_helpers_ast::expr_to_complex_parts;

  let unevaluated = || Ok(unevaluated("MandelbrotSetMemberQ", args));
  // wolframscript leaves the zero-argument form unevaluated without a message.
  if args.is_empty() {
    return unevaluated();
  }

  let call_str = || {
    format!(
      "MandelbrotSetMemberQ[{}]",
      args
        .iter()
        .map(expr_to_output)
        .collect::<Vec<_>>()
        .join(", ")
    )
  };

  // Lists of points and of iteration counts go together.
  if let [Expr::List(points), Expr::List(counts)] = args
    && points.len() == counts.len()
    && !counts.iter().any(crate::syntax::is_rule_expr)
  {
    // (Nothing is said about reaching the given number of iterations.)
    return crate::with_messages_dropped(
      &["MandelbrotSetMemberQ::maxiter"],
      || {
        points
          .iter()
          .zip(counts)
          .map(|(point, count)| {
            mandelbrot_set_member_q_ast(&[point.clone(), count.clone()])
          })
          .collect::<Result<Vec<_>, _>>()
      },
    )
    .map(|all| Expr::List(all.into()));
  }

  let mut max_iter: usize = 1000;
  let mut rest_start = 1;
  // Undocumented positional form MandelbrotSetMemberQ[c, n]. A non-integer
  // number in this slot is consumed but ignored (wolframscript computes with
  // the default in that case).
  if args.len() >= 2 {
    match &args[1] {
      Expr::Integer(n) => {
        max_iter = (*n).max(0) as usize;
        rest_start = 2;
      }
      Expr::Real(_) | Expr::BigInteger(_) | Expr::BigFloat(..) => {
        rest_start = 2;
      }
      Expr::List(items) if !items.iter().all(crate::syntax::is_rule_expr) => {
        rest_start = 2;
      }
      _ => {}
    }
  }

  // Trailing arguments must be option rules (or lists of rules).
  let nonopt = |offender: &Expr, position: usize| {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      "MandelbrotSetMemberQ::nonopt: Options expected (instead of ",
      offender,
      &format!(
        ") beyond position {} in {}. An option must be a rule or a list of rules.",
        position,
        call_str()
      ),
    ));
  };
  let mut opts: Vec<&Expr> = Vec::new();
  for (i, arg) in args.iter().enumerate().skip(rest_start) {
    match arg {
      Expr::List(items) => opts.extend(items.iter()),
      _ => opts.push(arg),
    }
    if !matches!(
      arg,
      Expr::Rule { .. }
        | Expr::RuleDelayed { .. }
        | Expr::List(_)
        | Expr::FunctionCall { .. }
    ) {
      // (Of several ones the last is named.)
      let last = args[i..].iter().rfind(|a| !crate::syntax::is_rule_expr(a));
      nonopt(last.unwrap_or(arg), rest_start + 1);
      return unevaluated();
    }
  }
  for opt in opts {
    let (lhs, rhs) = match opt {
      Expr::Rule {
        pattern,
        replacement,
      }
      | Expr::RuleDelayed {
        pattern,
        replacement,
      } => (pattern.as_ref(), replacement.as_ref()),
      Expr::FunctionCall { name, args: rargs }
        if (name == "Rule" || name == "RuleDelayed") && rargs.len() == 2 =>
      {
        (&rargs[0], &rargs[1])
      }
      _ => {
        nonopt(opt, rest_start + 1);
        return unevaluated();
      }
    };
    match lhs {
      Expr::Identifier(s) if s == "MaxIterations" => match rhs {
        Expr::Integer(n) => max_iter = (*n).max(0) as usize,
        Expr::Constant(c) if c == "Infinity" => max_iter = 10_000_000,
        Expr::Identifier(s) if s == "Infinity" => max_iter = 10_000_000,
        _ => {}
      },
      Expr::Identifier(s) if s == "WorkingPrecision" => {}
      _ => {
        crate::emit_message(&crate::syntax::format_message_with_expr(
          "MandelbrotSetMemberQ::optx: Unknown option ",
          opt,
          &format!(" in {}.", call_str()),
        ));
        return unevaluated();
      }
    }
  }

  // (member, hit MaxIterations without escaping)
  fn member(x: f64, y: f64, max_iter: usize) -> (bool, bool) {
    let xq = x - 0.25;
    let q = xq * xq + y * y;
    if q * (q + xq) <= 0.25 * y * y {
      return (true, false); // main cardioid, boundary inclusive
    }
    if (x + 1.0) * (x + 1.0) + y * y <= 0.0625 {
      return (true, false); // period-2 bulb, boundary inclusive
    }
    let (mut zx, mut zy) = (0.0_f64, 0.0_f64);
    for _ in 0..max_iter {
      let nx = zx * zx - zy * zy + x;
      let ny = 2.0 * zx * zy + y;
      zx = nx;
      zy = ny;
      if zx * zx + zy * zy > 4.0 {
        return (false, false);
      }
    }
    (true, true)
  }

  // The whole call stays unevaluated unless every leaf is a finite number.
  fn all_leaves_numeric(e: &Expr) -> bool {
    match e {
      Expr::List(items) => items.iter().all(all_leaves_numeric),
      _ => expr_to_complex_parts(e)
        .is_some_and(|(x, y)| x.is_finite() && y.is_finite()),
    }
  }
  if !all_leaves_numeric(&args[0]) {
    return unevaluated();
  }

  fn thread(e: &Expr, max_iter: usize, msg_count: &mut u32) -> Expr {
    if let Expr::List(items) = e {
      Expr::List(
        items
          .iter()
          .map(|it| thread(it, max_iter, msg_count))
          .collect::<Vec<_>>()
          .into(),
      )
    } else {
      let (x, y) = expr_to_complex_parts(e).unwrap();
      let (is_member, hit_max) = member(x, y, max_iter);
      if hit_max {
        *msg_count += 1;
        if *msg_count <= 3 {
          crate::emit_message(
            "MandelbrotSetMemberQ::maxiter: Maximum number of iterations reached. Point may not actually be in the Mandelbrot set, but just extremely close.",
          );
          if *msg_count == 3 {
            crate::emit_message(
              "General::stop: Further output of MandelbrotSetMemberQ::maxiter will be suppressed during this calculation.",
            );
          }
        }
      }
      bool_expr(is_member)
    }
  }
  let mut msg_count = 0u32;
  Ok(thread(&args[0], max_iter, &mut msg_count))
}

/// OptionQ[expr] - Tests if expr is a Rule or RuleDelayed or a list thereof
pub fn option_q_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 1 {
    return Err(InterpreterError::EvaluationError(
      "OptionQ expects exactly 1 argument".into(),
    ));
  }
  fn is_option(expr: &Expr) -> bool {
    match expr {
      // An option is named by a symbol or a string.
      Expr::Rule { pattern, .. } | Expr::RuleDelayed { pattern, .. } => {
        matches!(
          pattern.as_ref(),
          Expr::Identifier(_) | Expr::Constant(_) | Expr::String(_)
        )
      }
      Expr::List(items) => items.iter().all(is_option),
      _ => false,
    }
  }
  Ok(bool_expr(is_option(&args[0])))
}
