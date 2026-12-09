//! Numeric recognition of zero, behind `PossibleZeroQ`.
//!
//! The expression is evaluated at complex sample points for its free
//! symbols, at growing precision. Wolfram treats it the same way:
//!
//! - Only the analytic elementary functions (`Plus`, `Times`, `Power`,
//!   `Exp`, `Log`, the trigonometric and hyperbolic functions, their
//!   inverses and `Sinc`) are evaluated. Any other subexpression with free
//!   symbols (`f[x]`, `Gamma[x]`, `Abs[x]`, `Conjugate[x]`) is an
//!   independent variable, so `Gamma[x + 1] - x Gamma[x]` is not zero.
//!   One without free symbols (`Gamma[1/3]`) is a number from `N`.
//! - The points are complex and spread over all four quadrants and several
//!   magnitudes, so identities that hold on part of the plane only
//!   (`Sqrt[x^2] == x`, `Log[2^x] == x Log[2]`) are rejected.
//! - Exact input is decided exactly: a value that settles as the precision
//!   doubles is nonzero, however small (`10^-300`); one that keeps
//!   shrinking with the precision is zero.
//! - Input with approximate numbers (`0.1`, `1.5``30`) is zero when its
//!   value is no larger than what perturbing those numbers in their last
//!   bits changes it by.

use std::collections::HashMap;

use astro_float::{BigFloat, Consts, RoundingMode};

use super::complex_bigfloat::Cbf;
use crate::syntax::{BinaryOperator, Expr, UnaryOperator, expr_to_string};

const RM: RoundingMode = RoundingMode::ToEven;

/// The precisions (bits) an exact expression is evaluated at.
const EXACT_LEVELS: [usize; 5] = [128, 256, 512, 1024, 2048];
/// Relative agreement (bits) of two levels that makes a value settled.
const SETTLED_BITS: i32 = 16;
/// The precision approximate input is evaluated at.
const APPROX_BITS: usize = 256;
/// How many times the perturbation's effect a value may be and still be 0.
const APPROX_SLACK: f64 = 256.0;
/// Digits an opaque numeric subexpression is evaluated to with `N`.
const OPAQUE_DIGITS: i128 = 50;
/// Sample points an expression with free symbols must vanish at.
const POINTS_NEEDED: usize = 6;
/// Sample points tried before giving up (some may hit a singularity).
const POINTS_TRIED: usize = 9;

#[derive(Clone, Copy)]
enum Elem {
  Exp,
  Log,
  Sin,
  Cos,
  Tan,
  Cot,
  Sec,
  Csc,
  Sinh,
  Cosh,
  Tanh,
  Coth,
  Sech,
  Csch,
  ArcSin,
  ArcCos,
  ArcTan,
  ArcCot,
  ArcSec,
  ArcCsc,
  ArcSinh,
  ArcCosh,
  ArcTanh,
  ArcCoth,
  ArcSech,
  ArcCsch,
  Sinc,
}

fn elem_of(name: &str) -> Option<Elem> {
  Some(match name {
    "Exp" => Elem::Exp,
    "Log" => Elem::Log,
    "Sin" => Elem::Sin,
    "Cos" => Elem::Cos,
    "Tan" => Elem::Tan,
    "Cot" => Elem::Cot,
    "Sec" => Elem::Sec,
    "Csc" => Elem::Csc,
    "Sinh" => Elem::Sinh,
    "Cosh" => Elem::Cosh,
    "Tanh" => Elem::Tanh,
    "Coth" => Elem::Coth,
    "Sech" => Elem::Sech,
    "Csch" => Elem::Csch,
    "ArcSin" => Elem::ArcSin,
    "ArcCos" => Elem::ArcCos,
    "ArcTan" => Elem::ArcTan,
    "ArcCot" => Elem::ArcCot,
    "ArcSec" => Elem::ArcSec,
    "ArcCsc" => Elem::ArcCsc,
    "ArcSinh" => Elem::ArcSinh,
    "ArcCosh" => Elem::ArcCosh,
    "ArcTanh" => Elem::ArcTanh,
    "ArcCoth" => Elem::ArcCoth,
    "ArcSech" => Elem::ArcSech,
    "ArcCsch" => Elem::ArcCsch,
    "Sinc" => Elem::Sinc,
    _ => return None,
  })
}

/// An approximate input number: its value and how many of its leading bits
/// are significant, with the direction it is perturbed in.
struct Approx {
  value: Cbf,
  bits: usize,
  sign: bool,
}

enum Node {
  /// An exact real number (integer, rational, `Pi`, `E`, ...), converted
  /// at each precision.
  Exact(Expr),
  Approx(Approx),
  Complex(Box<Node>, Box<Node>),
  Var(usize),
  Plus(Vec<Node>),
  Times(Vec<Node>),
  PowInt(Box<Node>, i64),
  Pow(Box<Node>, Box<Node>),
  Fn(Elem, Box<Node>),
}

/// Why an expression cannot be tested: it holds something that is not a
/// number at any point (`Infinity`, `Indeterminate`, a list, a string).
struct Unsupported;

#[derive(Default)]
struct Compiler {
  vars: HashMap<String, usize>,
  has_approx: bool,
  next_sign: bool,
}

/// Exact constants `expr_to_bigfloat` evaluates to any precision.
fn is_exact_constant(name: &str) -> bool {
  matches!(name, "Pi" | "-Pi" | "E" | "Degree" | "GoldenRatio")
}

fn has_free_symbol(e: &Expr) -> bool {
  match e {
    Expr::Identifier(name) => {
      !crate::evaluator::functions::is_builtin_symbol(name)
    }
    _ => crate::syntax::expr_children(e)
      .into_iter()
      .any(has_free_symbol),
  }
}

impl Compiler {
  fn var(&mut self, key: String) -> Node {
    let next = self.vars.len();
    Node::Var(*self.vars.entry(key).or_insert(next))
  }

  fn approx(&mut self, value: Cbf, bits: usize) -> Node {
    self.has_approx = true;
    self.next_sign = !self.next_sign;
    Node::Approx(Approx {
      value,
      bits,
      sign: self.next_sign,
    })
  }

  /// An approximate real from a machine or arbitrary-precision number.
  fn approx_real(&mut self, e: &Expr) -> Result<Node, Unsupported> {
    let bits = match e {
      Expr::Real(f) if f.is_finite() => 53,
      Expr::BigFloat(_, prec) if prec.is_finite() => {
        ((prec * std::f64::consts::LOG2_10) as usize).max(8)
      }
      _ => return Err(Unsupported),
    };
    let value = super::with_thread_consts(|cc| {
      crate::functions::math_ast::expr_to_bigfloat(e, APPROX_BITS, RM, cc).ok()
    })
    .ok_or(Unsupported)?;
    Ok(self.approx(Cbf::real(value, APPROX_BITS), bits))
  }

  fn compile_all(&mut self, args: &[Expr]) -> Result<Vec<Node>, Unsupported> {
    args.iter().map(|a| self.compile(a)).collect()
  }

  fn compile(&mut self, e: &Expr) -> Result<Node, Unsupported> {
    match e {
      Expr::Integer(_) | Expr::BigInteger(_) => Ok(Node::Exact(e.clone())),
      Expr::Real(_) | Expr::BigFloat(..) => self.approx_real(e),
      Expr::Constant(name) if is_exact_constant(name) => {
        Ok(Node::Exact(e.clone()))
      }
      Expr::Identifier(name) => match name.as_str() {
        n if is_exact_constant(n) => Ok(Node::Exact(e.clone())),
        "I" => Ok(Node::Complex(
          Box::new(Node::Exact(Expr::Integer(0))),
          Box::new(Node::Exact(Expr::Integer(1))),
        )),
        n if crate::evaluator::functions::is_builtin_symbol(n) => {
          self.opaque(e)
        }
        n => Ok(self.var(n.to_string())),
      },
      Expr::Constant(_) => self.opaque(e),
      Expr::UnaryOp {
        op: UnaryOperator::Minus,
        operand,
      } => Ok(Node::Times(vec![
        Node::Exact(Expr::Integer(-1)),
        self.compile(operand)?,
      ])),
      Expr::BinaryOp { op, left, right } => {
        let (l, r) = (self.compile(left)?, self.compile(right)?);
        match op {
          BinaryOperator::Plus => Ok(Node::Plus(vec![l, r])),
          BinaryOperator::Minus => Ok(Node::Plus(vec![
            l,
            Node::Times(vec![Node::Exact(Expr::Integer(-1)), r]),
          ])),
          BinaryOperator::Times => Ok(Node::Times(vec![l, r])),
          BinaryOperator::Divide => {
            Ok(Node::Times(vec![l, Node::PowInt(Box::new(r), -1)]))
          }
          BinaryOperator::Power => Ok(self.power(left, l, right, r)),
          _ => Err(Unsupported),
        }
      }
      Expr::FunctionCall { name, args } => self.compile_call(e, name, args),
      _ => Err(Unsupported),
    }
  }

  fn power(&mut self, base: &Expr, b: Node, exp: &Expr, x: Node) -> Node {
    if let Expr::Integer(n) = exp
      && let Ok(n) = i64::try_from(*n)
    {
      return Node::PowInt(Box::new(b), n);
    }
    if matches!(base, Expr::Constant(c) | Expr::Identifier(c) if c == "E") {
      return Node::Fn(Elem::Exp, Box::new(x));
    }
    Node::Pow(Box::new(b), Box::new(x))
  }

  fn compile_call(
    &mut self,
    e: &Expr,
    name: &str,
    args: &[Expr],
  ) -> Result<Node, Unsupported> {
    match (name, args) {
      ("Rational", [Expr::Integer(_) | Expr::BigInteger(_), _]) => {
        Ok(Node::Exact(e.clone()))
      }
      ("Complex", [re, im]) => Ok(Node::Complex(
        Box::new(self.compile(re)?),
        Box::new(self.compile(im)?),
      )),
      ("Plus", _) => Ok(Node::Plus(self.compile_all(args)?)),
      ("Times", _) => Ok(Node::Times(self.compile_all(args)?)),
      ("Power", [base, exp]) => {
        let (b, x) = (self.compile(base)?, self.compile(exp)?);
        Ok(self.power(base, b, exp, x))
      }
      ("Sqrt", [z]) => Ok(Node::Pow(
        Box::new(self.compile(z)?),
        Box::new(Node::Exact(crate::functions::math_ast::make_rational(1, 2))),
      )),
      ("Log", [b, z]) => Ok(Node::Times(vec![
        Node::Fn(Elem::Log, Box::new(self.compile(z)?)),
        Node::PowInt(
          Box::new(Node::Fn(Elem::Log, Box::new(self.compile(b)?))),
          -1,
        ),
      ])),
      ("DirectedInfinity" | "Indeterminate" | "Overflow" | "Underflow", _) => {
        Err(Unsupported)
      }
      (_, [z]) if elem_of(name).is_some() => {
        let f = elem_of(name).ok_or(Unsupported)?;
        Ok(Node::Fn(f, Box::new(self.compile(z)?)))
      }
      // Wolfram identifies `z!` with `Gamma[1 + z]` (but relates neither
      // to `Gamma[z]`), so both name the same variable.
      ("Factorial", [z]) if has_free_symbol(z) => {
        let shifted = crate::evaluator::evaluate_function_call_ast(
          "Plus",
          &[Expr::Integer(1), z.clone()],
        )
        .map_err(|_| Unsupported)?;
        self.opaque(&Expr::FunctionCall {
          name: "Gamma".to_string(),
          args: vec![shifted].into(),
        })
      }
      _ => self.opaque(e),
    }
  }

  /// A subexpression outside the elementary functions: a number from `N`
  /// when it has no free symbols, otherwise an independent variable.
  fn opaque(&mut self, e: &Expr) -> Result<Node, Unsupported> {
    if matches!(e, Expr::String(_) | Expr::List(_)) {
      return Err(Unsupported);
    }
    if !has_free_symbol(e) {
      let n = crate::evaluator::evaluate_function_call_ast(
        "N",
        &[e.clone(), Expr::Integer(OPAQUE_DIGITS)],
      );
      if let Ok(n) = n {
        match &n {
          Expr::Real(_) | Expr::BigFloat(..) => return self.approx_real(&n),
          Expr::FunctionCall { name, args }
            if name == "Complex" && args.len() == 2 =>
          {
            let re = self.approx_real(&args[0])?;
            let im = self.approx_real(&args[1])?;
            return Ok(Node::Complex(Box::new(re), Box::new(im)));
          }
          Expr::Identifier(s)
            if matches!(
              s.as_str(),
              "Infinity" | "ComplexInfinity" | "Indeterminate"
            ) =>
          {
            return Err(Unsupported);
          }
          Expr::FunctionCall { name, .. } if name == "DirectedInfinity" => {
            return Err(Unsupported);
          }
          _ => {}
        }
      }
    }
    Ok(self.var(expr_to_string(e)))
  }
}

struct Eval<'a> {
  w: usize,
  vals: &'a [Cbf],
  perturb: bool,
  cc: &'a mut Consts,
}

impl Eval<'_> {
  fn eval(&mut self, n: &Node) -> Option<Cbf> {
    let w = self.w;
    let v = match n {
      Node::Exact(e) => Cbf::real(
        crate::functions::math_ast::expr_to_bigfloat(e, w, RM, self.cc).ok()?,
        w,
      ),
      Node::Approx(a) => {
        if self.perturb {
          let eps = BigFloat::from_f64(2f64.powi(1 - a.bits as i32), w);
          let one = BigFloat::from_word(1, w);
          let f = if a.sign {
            one.add(&eps, w, RM)
          } else {
            one.sub(&eps, w, RM)
          };
          a.value.mul(&Cbf::real(f, w), w)
        } else {
          a.value.clone()
        }
      }
      Node::Complex(re, im) => {
        let (re, im) = (self.eval(re)?, self.eval(im)?);
        Cbf::new(re.re, im.re)
      }
      Node::Var(i) => self.vals[*i].clone(),
      Node::Plus(terms) => {
        let mut acc = Cbf::from_f64((0.0, 0.0), w);
        for t in terms {
          acc = acc.add(&self.eval(t)?, w);
        }
        acc
      }
      Node::Times(factors) => {
        let mut acc = Cbf::from_f64((1.0, 0.0), w);
        for f in factors {
          acc = acc.mul(&self.eval(f)?, w);
        }
        acc
      }
      Node::PowInt(b, k) => self.eval(b)?.powi(*k, w),
      Node::Pow(b, x) => {
        let (b, x) = (self.eval(b)?, self.eval(x)?);
        b.pow(&x, w, self.cc)
      }
      Node::Fn(f, z) => {
        let z = self.eval(z)?;
        self.apply(*f, &z)
      }
    };
    v.is_finite().then_some(v)
  }

  fn apply(&mut self, f: Elem, z: &Cbf) -> Cbf {
    let (w, cc) = (self.w, &mut *self.cc);
    let one = Cbf::from_f64((1.0, 0.0), w);
    let inv = |c: Cbf| one.div(&c, w);
    let recip = || one.div(z, w);
    match f {
      Elem::Exp => z.exp(w, cc),
      Elem::Log => z.ln(w, cc),
      Elem::Sin => z.sin(w, cc),
      Elem::Cos => z.cos(w, cc),
      Elem::Tan => z.sin(w, cc).div(&z.cos(w, cc), w),
      Elem::Cot => z.cos(w, cc).div(&z.sin(w, cc), w),
      Elem::Sec => inv(z.cos(w, cc)),
      Elem::Csc => inv(z.sin(w, cc)),
      Elem::Sinh => z.sinh(w, cc),
      Elem::Cosh => z.cosh(w, cc),
      Elem::Tanh => z.sinh(w, cc).div(&z.cosh(w, cc), w),
      Elem::Coth => z.cosh(w, cc).div(&z.sinh(w, cc), w),
      Elem::Sech => inv(z.cosh(w, cc)),
      Elem::Csch => inv(z.sinh(w, cc)),
      Elem::ArcSin => z.asin(w, cc),
      Elem::ArcCos => z.acos(w, cc),
      Elem::ArcTan => z.atan(w, cc),
      Elem::ArcCot => recip().atan(w, cc),
      Elem::ArcSec => recip().acos(w, cc),
      Elem::ArcCsc => recip().asin(w, cc),
      Elem::ArcSinh => z.asinh(w, cc),
      Elem::ArcCosh => z.acosh(w, cc),
      Elem::ArcTanh => z.atanh(w, cc),
      Elem::ArcCoth => recip().atanh(w, cc),
      Elem::ArcSech => recip().acosh(w, cc),
      Elem::ArcCsch => recip().asinh(w, cc),
      Elem::Sinc => {
        if z.is_zero() {
          one
        } else {
          z.sin(w, cc).div(z, w)
        }
      }
    }
  }
}

/// Sample points as `(modulus, angle)` for the first variable; `None` for
/// the angle marks a real point (positive for even variables, negative for
/// odd ones, flipped at every second real point). The first ones, which an
/// expression must vanish at, cover:
/// - complex points in all four quadrants (`ArcTan[x] + ArcTan[1/x]`),
/// - a real point beyond 1 and a negative one, on the branch cuts that
///   `Log[(1 + x)/(1 - x)]` and `Sqrt[x^2]` cross,
/// - a point far off the real axis (`Log[2^x] == x Log[2]` holds while
///   `|Im[x Log[2]]| < Pi`).
const POINTS: [(f64, Option<f64>); POINTS_TRIED] = [
  (0.9, Some(1.2)),
  (2.3, None),
  (2.3, Some(3.6)),
  (1.6, None),
  (9.3, Some(2.1)),
  (4.4, Some(5.6)),
  (1.4, Some(0.3)),
  (3.1, None),
  (6.2, Some(4.4)),
];

/// The value of variable `k` at sample point `t`. Each further variable is
/// turned by an angle that changes from point to point, so the arguments of
/// different variables are unrelated (`Log[x y] == Log[x] + Log[y]` holds
/// only while they sum to at most `Pi`).
fn sample_value(k: usize, t: usize) -> (f64, f64) {
  let (modulus, angle) = POINTS[t];
  let r = modulus * (1.0 + 0.13 * k as f64);
  if let Some(angle) = angle {
    let angle = angle + k as f64 * (1.9 + 0.7 * t as f64);
    (r * angle.cos(), r * angle.sin())
  } else {
    let reals_before = POINTS[..t].iter().filter(|p| p.1.is_none()).count();
    if (k + reals_before).is_multiple_of(2) {
      (r, 0.0)
    } else {
      (-r, 0.0)
    }
  }
}

/// `a <= b * factor`.
fn at_most(a: &BigFloat, b: &BigFloat, factor: f64, w: usize) -> bool {
  *a <= b.mul(&BigFloat::from_f64(factor, w), w, RM)
}

/// Whether the expression vanishes at one sample point: `None` when it is
/// undefined there.
fn zero_at(
  tree: &Node,
  vals: &dyn Fn(usize) -> Vec<Cbf>,
  has_approx: bool,
  cc: &mut Consts,
) -> Option<bool> {
  let eval = |w: usize, perturb: bool, cc: &mut Consts| {
    let vals = vals(w);
    Eval {
      w,
      vals: &vals,
      perturb,
      cc,
    }
    .eval(tree)
  };
  if has_approx {
    let w = APPROX_BITS;
    let v = eval(w, false, cc)?;
    let finer = eval(2 * w, false, cc)?;
    let perturbed = eval(w, true, cc)?;
    if finer.is_zero() {
      return Some(true);
    }
    let w2 = 2 * w;
    let noise = v.sub(&finer, w2).magnitude();
    let delta = v.sub(&perturbed, w2).magnitude();
    let bound = noise.add(&delta, w2, RM);
    return Some(at_most(&finer.magnitude(), &bound, APPROX_SLACK, w2));
  }
  let mut prev: Option<Cbf> = None;
  for &w in &EXACT_LEVELS {
    let v = eval(w, false, cc)?;
    if let Some(p) = &prev
      && !p.is_zero()
      && !v.is_zero()
    {
      let diff = p.sub(&v, w).magnitude();
      let settled = 2f64.powi(-SETTLED_BITS);
      if at_most(&diff, &v.magnitude(), settled, w) {
        return Some(false);
      }
    }
    prev = Some(v);
  }
  Some(true)
}

/// Whether `expr` is zero by numeric testing; `None` when it holds
/// something that is never a number or is undefined at every sample point.
pub(crate) fn numeric_zero_test(expr: &Expr) -> Option<bool> {
  let mut compiler = Compiler::default();
  let tree = compiler.compile(expr).ok()?;
  let nvars = compiler.vars.len();
  let has_approx = compiler.has_approx;
  let needed = if nvars == 0 { 1 } else { POINTS_NEEDED };
  super::with_thread_consts(|cc| {
    let mut vanished = 0;
    for t in 0..POINTS_TRIED {
      let vals = |w: usize| {
        (0..nvars)
          .map(|k| Cbf::from_f64(sample_value(k, t), w))
          .collect::<Vec<_>>()
      };
      match zero_at(&tree, &vals, has_approx, cc) {
        Some(false) => return Some(false),
        Some(true) => {
          vanished += 1;
          if vanished >= needed {
            return Some(true);
          }
        }
        None if nvars == 0 => return None,
        None => {}
      }
    }
    None
  })
}
