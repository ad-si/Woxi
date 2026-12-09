//! Stationary linear PDE systems on planar regions by the finite element
//! method: `NDSolve[{eqns, conds…}, {u, v, …}, Element[{x, y}, region]]`.
//!
//! Each equation is read as a linear second-order operator on the unknowns,
//!
//! `Σ_j (a_xx ∂xx u_j + a_xy ∂xy u_j + a_yy ∂yy u_j + b_x ∂x u_j + b_y ∂y
//! u_j + c u_j) == f`,
//!
//! with coefficients that may vary over the region (an `Inactive[Div]` /
//! `Inactive[Grad]` operator is activated first). Equation `i` is tested
//! with the shape functions of unknown `i`: Lagrange elements of the
//! unknown's `"InterpolationOrder"` (2 by default, 1 on request — the
//! Taylor–Hood pair `{u -> 2, v -> 2, p -> 1}` of a Stokes flow), on a
//! triangle mesh of the region. Second derivatives are integrated by parts,
//! so a boundary without a `DirichletCondition` gets the zero natural flux
//! of the finite element method. A term `κ NeumannValue[g, pred]` of an
//! equation `op == κ NeumannValue[g, pred]` is a load `∮ κ g φ` on the
//! boundary edges where `pred` holds — the flux `n·(c ∇u) = g` of the
//! operator written as `∇·(-c ∇u) + …`, so `-Laplacian[u] ==
//! NeumannValue[g]` has `∂u/∂n = g` and `Laplacian[u] == NeumannValue[g]`
//! has `∂u/∂n = -g` — and a `g` linear in the unknowns (a Robin condition)
//! couples them on that boundary. A `DirichletCondition[u == g, pred]`
//! replaces the equation rows of the boundary nodes where `pred` holds (a
//! later condition for the same unknown wins at a node both reach).
//!
//! The nodes are numbered by reverse Cuthill–McKee, so the assembled matrix
//! is banded, and the system is solved by banded LU with partial pivoting
//! (the zero pressure block of a saddle-point problem needs the pivoting).
//! Each unknown is returned as a piecewise-linear `InterpolatingFunction` on
//! the mesh (a quadratic unknown on the mesh split at its edge midpoints).

use super::pde_mol::Band;
use super::*;
use crate::functions::fem2d::{self, TriMesh};
use std::collections::HashMap;

type P = (f64, f64);

/// A coefficient over the region.
enum Coef {
  Const(f64),
  Var(NExpr),
}

impl Coef {
  fn at(&self, p: P) -> f64 {
    match self {
      Coef::Const(v) => *v,
      Coef::Var(e) => e.eval(&[p.0, p.1]),
    }
  }

  fn is_zero(&self) -> bool {
    matches!(self, Coef::Const(v) if *v == 0.0)
  }
}

/// The coupling of one equation to one unknown, in the weak form
/// `∫ -(k ∇u)·∇φ + (β·∇u) φ + c u φ` (`k` the symmetric matrix of the
/// second-order coefficients, the mixed one halved).
struct Block {
  kxx: Coef,
  kxy: Coef,
  kyy: Coef,
  bx: Coef,
  by: Coef,
  c: Coef,
}

impl Block {
  fn is_zero(&self) -> bool {
    [&self.kxx, &self.kxy, &self.kyy, &self.bx, &self.by, &self.c]
      .iter()
      .all(|c| c.is_zero())
  }
}

/// A boundary load `∮ (load + Σ_j robin_j u_j) φ` of an equation, on the
/// boundary edges where `pred` holds.
struct Neumann {
  load: Coef,
  robin: Vec<Coef>,
  pred: Pred,
}

/// One equation: its blocks coupling it to each unknown, its source term
/// and its `NeumannValue` loads.
struct Operator {
  blocks: Vec<Block>,
  source: Coef,
  neumann: Vec<Neumann>,
}

/// Where a `DirichletCondition` or a `NeumannValue` holds on the boundary.
enum Pred {
  Const(bool),
  /// `g == 0`, with a tolerance on the distance to the curve `g == 0`.
  Zero(NExpr),
  /// `g op 0` for an inequality.
  Sign(NExpr, ComparisonOp),
  And(Vec<Pred>),
  Or(Vec<Pred>),
  Not(Box<Pred>),
}

impl Pred {
  /// Whether the predicate holds at `p`, points within `tol` of a curve
  /// `g == 0` counting as on it.
  fn holds(&self, p: P, tol: f64) -> bool {
    // The distance to the curve, from the value and the gradient.
    let distance = |g: &NExpr| {
      let v = g.eval(&[p.0, p.1]);
      let d = tol * 1e-3;
      let gx = (g.eval(&[p.0 + d, p.1]) - g.eval(&[p.0 - d, p.1])) / (2.0 * d);
      let gy = (g.eval(&[p.0, p.1 + d]) - g.eval(&[p.0, p.1 - d])) / (2.0 * d);
      let norm = gx.hypot(gy);
      if norm > 0.0 {
        v / norm
      } else {
        v * f64::INFINITY
      }
    };
    match self {
      Pred::Const(b) => *b,
      Pred::Zero(g) => {
        let v = g.eval(&[p.0, p.1]);
        v == 0.0 || distance(g).abs() <= tol
      }
      Pred::Sign(g, op) => {
        let s = distance(g);
        match op {
          ComparisonOp::Less => s < 0.0,
          ComparisonOp::Greater => s > 0.0,
          ComparisonOp::LessEqual => s <= tol,
          ComparisonOp::GreaterEqual => s >= -tol,
          ComparisonOp::NotEqual => s.abs() > tol,
          _ => false,
        }
      }
      Pred::And(ps) => ps.iter().all(|q| q.holds(p, tol)),
      Pred::Or(ps) => ps.iter().any(|q| q.holds(p, tol)),
      Pred::Not(q) => !q.holds(p, tol),
    }
  }
}

fn fcall(name: &str, args: Vec<Expr>) -> Expr {
  Expr::FunctionCall {
    name: name.to_string(),
    args: args.into(),
  }
}

fn ident(name: &str) -> Expr {
  Expr::Identifier(name.into())
}

fn ev(e: &Expr) -> Result<Expr, InterpreterError> {
  crate::evaluator::evaluate_expr_to_expr(e)
}

/// A coefficient compiled over `{x, y}`, or `None` if it is not numeric.
fn coef(e: &Expr, x: &str, y: &str) -> Option<Coef> {
  if let Some(v) = try_eval_to_f64(e) {
    return v.is_finite().then_some(Coef::Const(v));
  }
  compile_numeric(e, &[x.to_string(), y.to_string()]).map(Coef::Var)
}

/// `g` compiled over `{x, y}` after evaluating `lhs - rhs`.
fn difference(
  lhs: &Expr,
  rhs: &Expr,
  x: &str,
  y: &str,
) -> Result<Option<NExpr>, InterpreterError> {
  let g = ev(&fcall(
    "Plus",
    vec![
      lhs.clone(),
      fcall("Times", vec![Expr::Integer(-1), rhs.clone()]),
    ],
  ))?;
  Ok(compile_numeric(&g, &[x.to_string(), y.to_string()]))
}

fn read_pred(
  e: &Expr,
  x: &str,
  y: &str,
) -> Result<Option<Pred>, InterpreterError> {
  use crate::syntax::{BinaryOperator, UnaryOperator};
  let all = |items: &[Expr]| -> Result<Option<Vec<Pred>>, InterpreterError> {
    let mut out = Vec::new();
    for i in items {
      match read_pred(i, x, y)? {
        Some(p) => out.push(p),
        None => return Ok(None),
      }
    }
    Ok(Some(out))
  };
  Ok(match e {
    Expr::Identifier(t) if t == "True" => Some(Pred::Const(true)),
    Expr::Identifier(f) if f == "False" => Some(Pred::Const(false)),
    Expr::Comparison {
      operands,
      operators,
    } if operands.len() == operators.len() + 1 => {
      let mut parts = Vec::new();
      for (k, op) in operators.iter().enumerate() {
        let Some(g) = difference(&operands[k], &operands[k + 1], x, y)? else {
          return Ok(None);
        };
        parts.push(match op {
          ComparisonOp::Equal => Pred::Zero(g),
          ComparisonOp::Less
          | ComparisonOp::LessEqual
          | ComparisonOp::Greater
          | ComparisonOp::GreaterEqual
          | ComparisonOp::NotEqual => Pred::Sign(g, *op),
          _ => return Ok(None),
        });
      }
      Some(if parts.len() == 1 {
        parts.pop().unwrap()
      } else {
        Pred::And(parts)
      })
    }
    Expr::FunctionCall { name, args } if name == "And" => {
      all(args)?.map(Pred::And)
    }
    Expr::FunctionCall { name, args } if name == "Or" => {
      all(args)?.map(Pred::Or)
    }
    Expr::FunctionCall { name, args } if name == "Not" && args.len() == 1 => {
      read_pred(&args[0], x, y)?.map(|p| Pred::Not(Box::new(p)))
    }
    Expr::BinaryOp {
      op: BinaryOperator::And,
      left,
      right,
    } => all(&[(**left).clone(), (**right).clone()])?.map(Pred::And),
    Expr::BinaryOp {
      op: BinaryOperator::Or,
      left,
      right,
    } => all(&[(**left).clone(), (**right).clone()])?.map(Pred::Or),
    Expr::UnaryOp {
      op: UnaryOperator::Not,
      operand,
    } => read_pred(operand, x, y)?.map(|p| Pred::Not(Box::new(p))),
    _ => None,
  })
}

/// The placeholder standing for `Derivative[a, b][u_j][x, y]`.
fn placeholder(j: usize, a: usize, b: usize) -> String {
  format!("NDSolve$FE{j}d{a}{b}")
}

/// The derivative orders `(a, b)` with `a + b <= 2`.
const ORDERS: [(usize, usize); 6] =
  [(0, 0), (1, 0), (0, 1), (2, 0), (1, 1), (0, 2)];

/// `expr` with every `u_j[x, y]` and derivative of order at most 2 replaced
/// by its placeholder; `None` when an unknown appears in any other way.
fn with_placeholders(
  expr: &Expr,
  names: &[String],
  x: &str,
  y: &str,
) -> Option<Expr> {
  for (j, name) in names.iter().enumerate() {
    if let Some((a, b, xa, ya)) = match_pde_term(expr, name) {
      let at_xy = matches!(&xa, Expr::Identifier(n) if n == x)
        && matches!(&ya, Expr::Identifier(n) if n == y);
      if !at_xy || a + b > 2 {
        return None;
      }
      return Some(ident(&placeholder(j, a, b)));
    }
  }
  match expr {
    Expr::Identifier(n) if names.contains(n) => return None,
    Expr::FunctionCall { name, .. } if names.contains(name) => return None,
    _ => {}
  }
  let ok = std::cell::Cell::new(true);
  let out = map_children(expr, &|c: &Expr| {
    with_placeholders(c, names, x, y).unwrap_or_else(|| {
      ok.set(false);
      c.clone()
    })
  });
  ok.get().then_some(out)
}

/// The placeholder standing for the `k`-th `NeumannValue` of an equation.
fn neumann_placeholder(k: usize) -> String {
  format!("NDSolve$FEnv{k}")
}

/// `expr` with every `NeumannValue[g, pred]` replaced by its placeholder,
/// collecting `(g, pred)`.
fn extract_neumann(expr: &Expr, found: &mut Vec<(Expr, Expr)>) -> Expr {
  if let Expr::FunctionCall { name, args } = expr
    && name == "NeumannValue"
    && args.len() == 2
  {
    found.push((args[0].clone(), args[1].clone()));
    return ident(&neumann_placeholder(found.len() - 1));
  }
  let cell = std::cell::RefCell::new(std::mem::take(found));
  let out =
    map_children(expr, &|c: &Expr| extract_neumann(c, &mut cell.borrow_mut()));
  *found = cell.into_inner();
  out
}

/// The boundary load `κ g` of a `κ NeumannValue[g, pred]` term, with `g`
/// linear in the unknowns (not in their derivatives).
fn read_neumann(
  kappa: &Expr,
  g: &Expr,
  pred: &Expr,
  names: &[String],
  x: &str,
  y: &str,
) -> Result<Option<Neumann>, InterpreterError> {
  let Some(pred) = read_pred(pred, x, y)? else {
    return Ok(None);
  };
  let Some(replaced) = with_placeholders(g, names, x, y) else {
    return Ok(None);
  };
  let value = ev(&fcall("Times", vec![kappa.clone(), replaced]))?;
  let mut rest = value.clone();
  let mut robin = Vec::new();
  for j in 0..names.len() {
    let p = placeholder(j, 0, 0);
    let r = ev(&fcall("D", vec![value.clone(), ident(&p)]))?;
    rest = ev(&fcall(
      "Plus",
      vec![
        rest,
        fcall("Times", vec![Expr::Integer(-1), r.clone(), ident(&p)]),
      ],
    ))?;
    let Some(r) = coef(&r, x, y) else {
      return Ok(None);
    };
    robin.push(r);
  }
  let rest = ev(&fcall("Expand", vec![rest]))?;
  let Some(load) = coef(&rest, x, y) else {
    return Ok(None);
  };
  Ok(Some(Neumann { load, robin, pred }))
}

/// The blocks coupling one equation to each unknown, its source term and
/// its `NeumannValue` loads.
fn read_equation(
  eq: &Expr,
  names: &[String],
  x: &str,
  y: &str,
) -> Result<Option<Operator>, InterpreterError> {
  let Some((lhs, rhs)) = as_equal_pair(eq) else {
    return Ok(None);
  };
  let residual = ev(&fcall(
    "Plus",
    vec![
      lhs.clone(),
      fcall("Times", vec![Expr::Integer(-1), rhs.clone()]),
    ],
  ))?;
  let mut neumann_terms = Vec::new();
  let residual = extract_neumann(&residual, &mut neumann_terms);
  let Some(replaced) = with_placeholders(&residual, names, x, y) else {
    return Ok(None);
  };
  let all_placeholders: Vec<String> = (0..names.len())
    .flat_map(|j| ORDERS.iter().map(move |&(a, b)| placeholder(j, a, b)))
    .collect();
  let free = |e: &Expr| {
    all_placeholders
      .iter()
      .all(|p| crate::functions::calculus_ast::is_constant_wrt(e, p))
  };
  let mut linear_part = Vec::new();
  let mut coefficients: HashMap<String, Expr> = HashMap::new();
  for p in &all_placeholders {
    if crate::functions::calculus_ast::is_constant_wrt(&replaced, p) {
      continue;
    }
    let k = ev(&fcall("D", vec![replaced.clone(), ident(p)]))?;
    if !free(&k) {
      return Ok(None);
    }
    linear_part.push(fcall("Times", vec![k.clone(), ident(p)]));
    coefficients.insert(p.clone(), k);
  }
  let rest = ev(&fcall(
    "Expand",
    vec![fcall(
      "Plus",
      vec![
        replaced.clone(),
        fcall("Times", vec![Expr::Integer(-1), fcall("Plus", linear_part)]),
      ],
    )],
  ))?;
  if !free(&rest) {
    return Ok(None);
  }
  // `residual == 0` with `residual = op + rest0 + Σ κ_k nv_k`: the
  // equation `op == -rest0 - Σ κ_k nv_k` loads the boundary by `-κ_k g_k`.
  let mut rest = rest;
  let mut neumann = Vec::new();
  for (k, (g, pred)) in neumann_terms.iter().enumerate() {
    let q = neumann_placeholder(k);
    let kappa = ev(&fcall("D", vec![rest.clone(), ident(&q)]))?;
    if !free(&kappa)
      || (0..neumann_terms.len()).any(|m| {
        !crate::functions::calculus_ast::is_constant_wrt(
          &kappa,
          &neumann_placeholder(m),
        )
      })
    {
      return Ok(None);
    }
    rest = ev(&fcall(
      "Expand",
      vec![fcall(
        "Plus",
        vec![
          rest,
          fcall("Times", vec![Expr::Integer(-1), kappa.clone(), ident(&q)]),
        ],
      )],
    ))?;
    let minus_kappa = ev(&fcall("Times", vec![Expr::Integer(-1), kappa]))?;
    match read_neumann(&minus_kappa, g, pred, names, x, y)? {
      Some(nv) => neumann.push(nv),
      None => return Ok(None),
    }
  }
  let source = ev(&fcall("Times", vec![Expr::Integer(-1), rest]))?;
  let Some(source) = coef(&source, x, y) else {
    return Ok(None);
  };
  let zero = Expr::Integer(0);
  let mut blocks = Vec::new();
  for j in 0..names.len() {
    let get = |a: usize, b: usize| {
      coefficients
        .get(&placeholder(j, a, b))
        .cloned()
        .unwrap_or_else(|| zero.clone())
    };
    let (axx, axy, ayy) = (get(2, 0), get(1, 1), get(0, 2));
    let d = |e: &Expr, v: &str| ev(&fcall("D", vec![e.clone(), ident(v)]));
    let half = Expr::Real(0.5);
    // a u_xx = ∂x(a u_x) - (∂x a) u_x, and the mixed term split evenly
    // between its two orders of differentiation.
    let bx = ev(&fcall(
      "Plus",
      vec![
        get(1, 0),
        fcall("Times", vec![Expr::Integer(-1), d(&axx, x)?]),
        fcall("Times", vec![Expr::Real(-0.5), d(&axy, y)?]),
      ],
    ))?;
    let by = ev(&fcall(
      "Plus",
      vec![
        get(0, 1),
        fcall("Times", vec![Expr::Integer(-1), d(&ayy, y)?]),
        fcall("Times", vec![Expr::Real(-0.5), d(&axy, x)?]),
      ],
    ))?;
    let parts = [
      axx,
      ev(&fcall("Times", vec![half, axy]))?,
      ayy,
      bx,
      by,
      get(0, 0),
    ];
    let compiled: Option<Vec<Coef>> =
      parts.iter().map(|e| coef(e, x, y)).collect();
    let Some(mut c) = compiled else {
      return Ok(None);
    };
    let c0 = c.pop().unwrap();
    let by = c.pop().unwrap();
    let bx = c.pop().unwrap();
    let kyy = c.pop().unwrap();
    let kxy = c.pop().unwrap();
    let kxx = c.pop().unwrap();
    blocks.push(Block {
      kxx,
      kxy,
      kyy,
      bx,
      by,
      c: c0,
    });
  }
  Ok(Some(Operator {
    blocks,
    source,
    neumann,
  }))
}

/// A Dirichlet condition: the unknown, its value and where it holds.
struct Dirichlet {
  j: usize,
  value: Coef,
  pred: Pred,
}

/// The conditions of a `DirichletCondition[u == g | {u == g, …}, pred]`.
fn read_dirichlet(
  cond: &Expr,
  names: &[String],
  x: &str,
  y: &str,
  out: &mut Vec<Dirichlet>,
) -> Result<bool, InterpreterError> {
  let Expr::FunctionCall { args, .. } = cond else {
    return Ok(false);
  };
  if args.len() != 2 {
    return Ok(false);
  }
  let equations: Vec<Expr> = match &args[0] {
    Expr::List(items) => items.to_vec(),
    single => vec![single.clone()],
  };
  for eq in &equations {
    let Some((lhs, rhs)) = as_equal_pair(eq) else {
      return Ok(false);
    };
    let unknown = |e: &Expr| {
      names.iter().position(|n| {
        matches!(e, Expr::FunctionCall { name, args }
          if name == n
            && matches!(args.as_slice(),
              [Expr::Identifier(a), Expr::Identifier(b)] if a == x && b == y))
      })
    };
    let (j, value) = match (unknown(lhs), unknown(rhs)) {
      (Some(j), None) => (j, rhs),
      (None, Some(j)) => (j, lhs),
      _ => return Ok(false),
    };
    if expr_references_any(value, names) {
      return Ok(false);
    }
    let (Some(value), Some(pred)) =
      (coef(value, x, y), read_pred(&args[1], x, y)?)
    else {
      return Ok(false);
    };
    out.push(Dirichlet { j, value, pred });
  }
  Ok(true)
}

/// Options read from `Method -> {"FiniteElement", …}`.
struct FemOptions {
  /// `"InterpolationOrder"`: one order for all unknowns, or by name.
  order_all: Option<usize>,
  orders: HashMap<String, usize>,
  /// The mesh edge length a `"MaxCellMeasure"` asks for.
  h: Option<f64>,
}

fn read_options(opts: &[Expr]) -> FemOptions {
  let mut out = FemOptions {
    order_all: None,
    orders: HashMap::new(),
    h: None,
  };
  fn key(e: &Expr) -> Option<&str> {
    match e {
      Expr::String(s) | Expr::Identifier(s) => Some(s.as_str()),
      _ => None,
    }
  }
  fn order(e: &Expr) -> Option<usize> {
    match e {
      Expr::Integer(k) if *k >= 1 => Some((*k as usize).min(2)),
      _ => None,
    }
  }
  fn walk(e: &Expr, out: &mut FemOptions) {
    match e {
      Expr::Rule {
        pattern,
        replacement,
      }
      | Expr::RuleDelayed {
        pattern,
        replacement,
      } => match key(pattern) {
        Some("InterpolationOrder") => match replacement.as_ref() {
          Expr::List(items) => {
            for item in items {
              if let Expr::Rule {
                pattern,
                replacement,
              } = item
                && let (Some(name), Some(k)) = (
                  match pattern.as_ref() {
                    Expr::Identifier(n) => Some(n.clone()),
                    Expr::FunctionCall { name, .. } => Some(name.clone()),
                    _ => None,
                  },
                  order(replacement),
                )
              {
                out.orders.insert(name, k);
              }
            }
          }
          other => out.order_all = order(other),
        },
        Some("MaxCellMeasure") => {
          out.h = fem2d::edge_length_for_max_cell_measure(replacement);
        }
        _ => walk(replacement, out),
      },
      Expr::List(items) => items.iter().for_each(|i| walk(i, out)),
      _ => {}
    }
  }
  for o in opts {
    walk(o, &mut out);
  }
  out
}

/// Three-point Gauss quadrature on `[0, 1]`: the points and weights.
const EDGE_QUADRATURE: [(f64, f64); 3] = [
  (0.112_701_665_379_258_3, 5.0 / 18.0),
  (0.5, 8.0 / 18.0),
  (0.887_298_334_620_741_7, 5.0 / 18.0),
];

/// The six-point quadrature of degree 4 on a triangle: barycentric
/// coordinates and weights (summing to 1).
const QUADRATURE: [([f64; 3], f64); 6] = {
  const A1: f64 = 0.445948490915965;
  const B1: f64 = 0.108103018168070;
  const W1: f64 = 0.223381589678011;
  const A2: f64 = 0.091576213509771;
  const B2: f64 = 0.816847572980459;
  const W2: f64 = 0.109951743655322;
  [
    ([A1, A1, B1], W1),
    ([A1, B1, A1], W1),
    ([B1, A1, A1], W1),
    ([A2, A2, B2], W2),
    ([A2, B2, A2], W2),
    ([B2, A2, A2], W2),
  ]
};

/// The shape functions of a triangle of the given order at barycentric
/// point `l`, with their gradients (`grad_l` the gradients of the
/// barycentric coordinates): vertices first, then the midpoints of edges
/// 01, 12 and 20.
fn shape(order: usize, l: [f64; 3], grad_l: &[P; 3]) -> Vec<(f64, P)> {
  let scale = |g: P, s: f64| (g.0 * s, g.1 * s);
  let add = |a: P, b: P| (a.0 + b.0, a.1 + b.1);
  if order == 1 {
    return (0..3).map(|k| (l[k], grad_l[k])).collect();
  }
  let mut out: Vec<(f64, P)> = (0..3)
    .map(|k| {
      (
        l[k] * (2.0 * l[k] - 1.0),
        scale(grad_l[k], 4.0 * l[k] - 1.0),
      )
    })
    .collect();
  for (a, b) in [(0, 1), (1, 2), (2, 0)] {
    out.push((
      4.0 * l[a] * l[b],
      scale(add(scale(grad_l[a], l[b]), scale(grad_l[b], l[a])), 4.0),
    ));
  }
  out
}

/// Reverse Cuthill–McKee order of the graph `adjacency`, started from a
/// pseudo-peripheral node of each component.
fn rcm(adjacency: &[Vec<usize>]) -> Vec<usize> {
  let n = adjacency.len();
  let mut visited = vec![false; n];
  let mut order = Vec::with_capacity(n);
  let bfs_last = |start: usize| {
    let mut seen = vec![false; n];
    let mut queue = std::collections::VecDeque::from([start]);
    seen[start] = true;
    let mut last = start;
    while let Some(v) = queue.pop_front() {
      last = v;
      for &w in &adjacency[v] {
        if !seen[w] {
          seen[w] = true;
          queue.push_back(w);
        }
      }
    }
    last
  };
  for seed in 0..n {
    if visited[seed] {
      continue;
    }
    let start = bfs_last(bfs_last(seed));
    let mut queue = std::collections::VecDeque::from([start]);
    visited[start] = true;
    while let Some(v) = queue.pop_front() {
      order.push(v);
      let mut next: Vec<usize> = adjacency[v]
        .iter()
        .copied()
        .filter(|&w| !visited[w])
        .collect();
      next.sort_by_key(|&w| adjacency[w].len());
      for w in next {
        visited[w] = true;
        queue.push_back(w);
      }
    }
  }
  order.reverse();
  order
}

/// `NDSolve[eqns, unknowns, Element[{x, y}, region], opts…]` for a
/// stationary linear system: the solution rules, or `None` when the problem
/// is not of that form.
pub(super) fn ndsolve_fem_stationary(
  args: &[Expr],
  opts: &[Expr],
) -> Result<Option<Expr>, InterpreterError> {
  let Expr::FunctionCall { name, args: dom } = &args[2] else {
    return Ok(None);
  };
  if name != "Element" || dom.len() != 2 {
    return Ok(None);
  }
  let (x, y) = match &dom[0] {
    Expr::List(v) => match v.as_slice() {
      [Expr::Identifier(x), Expr::Identifier(y)] if x != y => {
        (x.clone(), y.clone())
      }
      _ => return Ok(None),
    },
    _ => return Ok(None),
  };
  let region = &dom[1];
  // The unknowns, bare (`u`) or applied (`u[x, y]`).
  let unknown_items: Vec<Expr> = match &args[1] {
    Expr::List(items) => items.to_vec(),
    single => vec![single.clone()],
  };
  let mut names = Vec::new();
  let mut applied = Vec::new();
  for u in &unknown_items {
    match u {
      Expr::Identifier(n) => {
        names.push(n.clone());
        applied.push(false);
      }
      Expr::FunctionCall { name, args: ua }
        if matches!(ua.as_slice(),
          [Expr::Identifier(a), Expr::Identifier(b)] if *a == x && *b == y) =>
      {
        names.push(name.clone());
        applied.push(true);
      }
      _ => return Ok(None),
    }
  }
  if names.is_empty() {
    return Ok(None);
  }
  // The field equations and the Dirichlet conditions.
  let mut items = Vec::new();
  flatten_eq_list(&args[0], &mut items);
  let mut equations = Vec::new();
  let mut dirichlet = Vec::new();
  for item in &items {
    match item {
      Expr::FunctionCall { name, .. } if name == "DirichletCondition" => {
        if !read_dirichlet(item, &names, &x, &y, &mut dirichlet)? {
          return Ok(None);
        }
      }
      _ => {
        let active = ev(&fcall("Activate", vec![item.clone()]))?;
        let mut parts = Vec::new();
        flatten_eq_list(&active, &mut parts);
        equations.extend(parts);
      }
    }
  }
  if equations.len() != names.len() {
    return Ok(None);
  }
  let mut operators = Vec::new();
  for eq in &equations {
    match read_equation(eq, &names, &x, &y)? {
      Some(op) => operators.push(op),
      None => return Ok(None),
    }
  }
  let options = read_options(opts);
  let orders: Vec<usize> = names
    .iter()
    .map(|n| {
      options
        .orders
        .get(n)
        .copied()
        .or(options.order_all)
        .unwrap_or(2)
    })
    .collect();
  let Some(mesh) = fem2d::pde_mesh(region, options.h) else {
    return Ok(None);
  };
  let Some(values) = solve(&mesh, &operators, &dirichlet, &orders) else {
    return Ok(None);
  };
  let rules: Vec<Expr> = names
    .iter()
    .enumerate()
    .map(|(j, n)| {
      let f = interpolant(&mesh, orders[j], &values[j]);
      if applied[j] {
        Expr::Rule {
          pattern: Box::new(fcall(n, vec![ident(&x), ident(&y)])),
          replacement: Box::new(Expr::CurriedCall {
            func: Box::new(f),
            args: vec![ident(&x), ident(&y)],
          }),
        }
      } else {
        Expr::Rule {
          pattern: Box::new(ident(n)),
          replacement: Box::new(f),
        }
      }
    })
    .collect();
  let mut result = Expr::List(vec![Expr::List(rules.into())].into());
  crate::evaluator::share_large_lists(&mut result, 0);
  Ok(Some(result))
}

/// The triangles of a mesh, each listed counter-clockwise.
fn counter_clockwise(mesh: &TriMesh) -> Vec<[usize; 3]> {
  mesh
    .triangles
    .iter()
    .map(|&[a, b, c]| {
      let (pa, pb, pc) = (mesh.nodes[a], mesh.nodes[b], mesh.nodes[c]);
      let twice = (pb.0 - pa.0) * (pc.1 - pa.1) - (pc.0 - pa.0) * (pb.1 - pa.1);
      if twice < 0.0 { [a, c, b] } else { [a, b, c] }
    })
    .collect()
}

/// The edges of a mesh: for each triangle the indices of its edges 01, 12
/// and 20, the edge endpoints, and how many triangles share each edge.
struct Edges {
  of_triangle: Vec<[usize; 3]>,
  ends: Vec<(usize, usize)>,
  count: Vec<usize>,
}

fn edges(triangles: &[[usize; 3]]) -> Edges {
  let mut index: HashMap<(usize, usize), usize> = HashMap::new();
  let mut ends = Vec::new();
  let mut count = Vec::new();
  let of_triangle = triangles
    .iter()
    .map(|t| {
      [(0, 1), (1, 2), (2, 0)].map(|(a, b)| {
        let key = (t[a].min(t[b]), t[a].max(t[b]));
        let e = *index.entry(key).or_insert_with(|| {
          ends.push(key);
          count.push(0);
          ends.len() - 1
        });
        count[e] += 1;
        e
      })
    })
    .collect();
  Edges {
    of_triangle,
    ends,
    count,
  }
}

/// Assemble and solve the discrete system: the nodal values of each
/// unknown (vertices, then edge midpoints for a quadratic one).
fn solve(
  mesh: &TriMesh,
  operators: &[Operator],
  dirichlet: &[Dirichlet],
  orders: &[usize],
) -> Option<Vec<Vec<f64>>> {
  let nv = mesh.nodes.len();
  let triangles = counter_clockwise(mesh);
  let edges = edges(&triangles);
  let ne = edges.ends.len();
  // All nodes: vertices, then edge midpoints.
  let mut points: Vec<P> = mesh.nodes.clone();
  points.extend(edges.ends.iter().map(|&(a, b)| {
    let (pa, pb) = (mesh.nodes[a], mesh.nodes[b]);
    (f64::midpoint(pa.0, pb.0), f64::midpoint(pa.1, pb.1))
  }));
  let quadratic = orders.contains(&2);
  let local = |t: usize| -> [usize; 6] {
    let [a, b, c] = triangles[t];
    let [e0, e1, e2] = edges.of_triangle[t];
    [a, b, c, nv + e0, nv + e1, nv + e2]
  };
  let node_count = if quadratic { nv + ne } else { nv };
  let per_triangle = if quadratic { 6 } else { 3 };
  // Number the nodes for a narrow band.
  let mut adjacency: Vec<Vec<usize>> = vec![Vec::new(); node_count];
  for t in 0..triangles.len() {
    let l = local(t);
    for &a in &l[..per_triangle] {
      for &b in &l[..per_triangle] {
        if a != b {
          adjacency[a].push(b);
        }
      }
    }
  }
  for list in &mut adjacency {
    list.sort_unstable();
    list.dedup();
  }
  let order = rcm(&adjacency);
  let m = orders.len();
  let mut dof: Vec<Vec<usize>> = vec![vec![usize::MAX; node_count]; m];
  let mut n = 0;
  for &node in &order {
    for j in 0..m {
      if node < nv || orders[j] == 2 {
        dof[j][node] = n;
        n += 1;
      }
    }
  }
  // The band: the widest spread of the unknowns one triangle couples.
  let mut bw = 0;
  for t in 0..triangles.len() {
    let l = local(t);
    let (mut lo, mut hi) = (usize::MAX, 0);
    for j in 0..m {
      for &node in &l[..if orders[j] == 2 { 6 } else { 3 }] {
        lo = lo.min(dof[j][node]);
        hi = hi.max(dof[j][node]);
      }
    }
    bw = bw.max(hi - lo);
  }
  // Too large a band to factor in reasonable memory.
  if n.saturating_mul(3 * bw + 1) > 60_000_000 {
    return None;
  }
  // The boundary nodes: the vertices and midpoints of the edges on the
  // boundary.
  let mut boundary: Vec<usize> = Vec::new();
  let mut edge_length = 0.0;
  let mut boundary_edges = 0usize;
  for (e, &(a, b)) in edges.ends.iter().enumerate() {
    if edges.count[e] == 1 {
      boundary.extend([a, b, nv + e]);
      let (pa, pb) = (mesh.nodes[a], mesh.nodes[b]);
      edge_length += (pa.0 - pb.0).hypot(pa.1 - pb.1);
      boundary_edges += 1;
    }
  }
  boundary.sort_unstable();
  boundary.dedup();
  let tol = 0.1 * edge_length / boundary_edges.max(1) as f64;
  let mut band = Band::new(n, bw, bw);
  let mut rhs = vec![0.0; n];
  for t in 0..triangles.len() {
    let l = local(t);
    let [a, b, c] = triangles[t];
    let (p0, p1, p2) = (mesh.nodes[a], mesh.nodes[b], mesh.nodes[c]);
    let twice = (p1.0 - p0.0) * (p2.1 - p0.1) - (p2.0 - p0.0) * (p1.1 - p0.1);
    if twice <= 0.0 {
      continue;
    }
    let area = twice / 2.0;
    let grad_l: [P; 3] = [
      ((p1.1 - p2.1) / twice, (p2.0 - p1.0) / twice),
      ((p2.1 - p0.1) / twice, (p0.0 - p2.0) / twice),
      ((p0.1 - p1.1) / twice, (p1.0 - p0.0) / twice),
    ];
    for (bary, w) in QUADRATURE {
      let p = (
        bary[0] * p0.0 + bary[1] * p1.0 + bary[2] * p2.0,
        bary[0] * p0.1 + bary[1] * p1.1 + bary[2] * p2.1,
      );
      let weight = w * area;
      let shapes: Vec<Vec<(f64, P)>> =
        orders.iter().map(|&o| shape(o, bary, &grad_l)).collect();
      for (i, op) in operators.iter().enumerate() {
        let (blocks, test) = (&op.blocks, &shapes[i]);
        let f = op.source.at(p);
        if f != 0.0 {
          for (k, (phi, _)) in test.iter().enumerate() {
            rhs[dof[i][l[k]]] += weight * f * phi;
          }
        }
        for (j, block) in blocks.iter().enumerate() {
          if block.is_zero() {
            continue;
          }
          let (kxx, kxy, kyy) =
            (block.kxx.at(p), block.kxy.at(p), block.kyy.at(p));
          let (bx, by, c) = (block.bx.at(p), block.by.at(p), block.c.at(p));
          for (k, (phi, gk)) in test.iter().enumerate() {
            let row = dof[i][l[k]];
            for (lt, (psi, gl)) in shapes[j].iter().enumerate() {
              let v = -(kxx * gl.0 * gk.0
                + kyy * gl.1 * gk.1
                + kxy * (gl.1 * gk.0 + gl.0 * gk.1))
                + (bx * gl.0 + by * gl.1) * phi
                + c * psi * phi;
              if v != 0.0 {
                band.add(row, dof[j][l[lt]], weight * v);
              }
            }
          }
        }
      }
    }
    // The `NeumannValue` loads on the triangle's boundary edges, by
    // three-point Gauss quadrature along the edge.
    for (side, (s0, s1)) in [(0, 1), (1, 2), (2, 0)].into_iter().enumerate() {
      if edges.count[edges.of_triangle[t][side]] != 1 {
        continue;
      }
      let (pa, pb) = ([p0, p1, p2][s0], [p0, p1, p2][s1]);
      let length = (pb.0 - pa.0).hypot(pb.1 - pa.1);
      let middle = (f64::midpoint(pa.0, pb.0), f64::midpoint(pa.1, pb.1));
      for (i, op) in operators.iter().enumerate() {
        for nv in &op.neumann {
          if !nv.pred.holds(middle, tol) {
            continue;
          }
          for (s, w) in EDGE_QUADRATURE {
            let mut bary = [0.0; 3];
            bary[s0] = 1.0 - s;
            bary[s1] = s;
            let p = (pa.0 + s * (pb.0 - pa.0), pa.1 + s * (pb.1 - pa.1));
            let weight = w * length;
            let test = shape(orders[i], bary, &grad_l);
            let load = nv.load.at(p);
            for (k, (phi, _)) in test.iter().enumerate() {
              let row = dof[i][l[k]];
              if load != 0.0 {
                rhs[row] += weight * load * phi;
              }
              for (j, r) in nv.robin.iter().enumerate() {
                let r = r.at(p);
                if r == 0.0 {
                  continue;
                }
                let trial = shape(orders[j], bary, &grad_l);
                for (lt, (psi, _)) in trial.iter().enumerate() {
                  band.add(row, dof[j][l[lt]], -weight * r * psi * phi);
                }
              }
            }
          }
        }
      }
    }
  }
  // Later conditions win at a node several of them reach.
  let mut fixed: HashMap<usize, f64> = HashMap::new();
  for cond in dirichlet {
    for &node in &boundary {
      if node >= node_count || dof[cond.j][node] == usize::MAX {
        continue;
      }
      let p = points[node];
      if cond.pred.holds(p, tol) {
        fixed.insert(dof[cond.j][node], cond.value.at(p));
      }
    }
  }
  for (&row, &value) in &fixed {
    band.clear_row(row);
    band.add(row, row, 1.0);
    rhs[row] = value;
  }
  if !band.factor() {
    return None;
  }
  band.solve(&mut rhs);
  if rhs.iter().any(|v| !v.is_finite()) {
    return None;
  }
  Some(
    (0..m)
      .map(|j| {
        let count = if orders[j] == 2 { nv + ne } else { nv };
        (0..count).map(|node| rhs[dof[j][node]]).collect()
      })
      .collect(),
  )
}

/// The interpolant of an unknown's nodal values: linear on the mesh's
/// triangles, or quadratic with the edge midpoints as further nodes.
fn interpolant(mesh: &TriMesh, order: usize, values: &[f64]) -> Expr {
  if order == 1 {
    return fem2d::interpolating_function(mesh, values);
  }
  let nv = mesh.nodes.len();
  // The same triangles, so the same edge numbering, as the solver's.
  let triangles = counter_clockwise(mesh);
  let edges = edges(&triangles);
  let mut nodes = mesh.nodes.clone();
  nodes.extend(edges.ends.iter().map(|&(a, b)| {
    let (pa, pb) = (mesh.nodes[a], mesh.nodes[b]);
    (f64::midpoint(pa.0, pb.0), f64::midpoint(pa.1, pb.1))
  }));
  let cells: Vec<Vec<usize>> = triangles
    .iter()
    .zip(&edges.of_triangle)
    .map(|(t, e)| {
      let mut cell = t.to_vec();
      cell.extend(e.iter().map(|e| nv + e));
      cell
    })
    .collect();
  fem2d::mesh_interpolating_function(&nodes, &cells, values)
}
