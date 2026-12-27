//! `KnapsackSolve` and `FindVertexCover`: exact searches over small sets.

use crate::InterpreterError;
use crate::functions::math_ast::try_eval_to_f64;
use crate::helpers::*;
use crate::syntax::{Expr, format_message_with_expr};

/// One kind of item: what it yields, what it costs, how many there are.
struct Item {
  payoff: f64,
  cost: f64,
  limit: f64,
}

/// The most steps of the search, which then settles for the best so far.
const MAX_STEPS: usize = 2_000_000;
/// Relative slack for sums of machine numbers.
const SLACK: f64 = 1e-12;

enum BadItem {
  Structure,
  Number,
  Count,
}

fn item(e: &Expr) -> Result<Item, BadItem> {
  let number = |e: &Expr| match e {
    Expr::List(_) => Err(BadItem::Number),
    _ => try_eval_to_f64(e)
      .filter(|v| *v >= 0.0)
      .ok_or(BadItem::Number),
  };
  match e {
    Expr::List(parts) => match parts.as_slice() {
      [payoff, cost] => Ok(Item {
        payoff: number(payoff)?,
        cost: number(cost)?,
        limit: f64::INFINITY,
      }),
      [payoff, cost, count] => Ok(Item {
        payoff: number(payoff)?,
        cost: number(cost)?,
        limit: match count {
          Expr::Integer(n) if *n >= 0 => *n as f64,
          Expr::Identifier(s) if s == "Infinity" => f64::INFINITY,
          _ => return Err(BadItem::Count),
        },
      }),
      _ => Err(BadItem::Structure),
    },
    // A number is the cost of an item that counts once.
    _ => Ok(Item {
      payoff: 1.0,
      cost: try_eval_to_f64(e)
        .filter(|v| *v >= 0.0)
        .ok_or(BadItem::Structure)?,
      limit: f64::INFINITY,
    }),
  }
}

/// How many of each item to take. Branch and bound with the items by
/// falling payoff per cost, the cheaper first among equals.
fn best_counts(items: &[Item], capacity: f64) -> Vec<f64> {
  let ratio = |i: &Item| {
    if i.cost == 0.0 {
      f64::INFINITY
    } else {
      i.payoff / i.cost
    }
  };
  let mut order: Vec<usize> = (0..items.len())
    .filter(|&i| items[i].payoff > 0.0)
    .collect();
  order.sort_by(|&i, &j| {
    ratio(&items[j])
      .total_cmp(&ratio(&items[i]))
      .then(items[i].cost.total_cmp(&items[j].cost))
  });
  struct Search<'a> {
    items: &'a [Item],
    order: &'a [usize],
    counts: Vec<f64>,
    best: Vec<f64>,
    best_payoff: f64,
    steps: usize,
  }
  impl Search<'_> {
    fn descend(&mut self, depth: usize, room: f64, payoff: f64) {
      self.steps += 1;
      if payoff > self.best_payoff * (1.0 + SLACK) {
        self.best_payoff = payoff;
        self.best.clone_from(&self.counts);
      }
      let Some(&i) = self.order.get(depth) else {
        return;
      };
      let Item {
        payoff: gain,
        cost,
        limit,
      } = self.items[i];
      if self.steps > MAX_STEPS
        || cost > 0.0
          && payoff + room * gain / cost <= self.best_payoff * (1.0 + SLACK)
      {
        return;
      }
      let most = if cost == 0.0 {
        limit
      } else {
        limit.min((room / cost * (1.0 + SLACK)).floor())
      };
      if most == f64::INFINITY {
        self.counts[i] = most;
        self.best_payoff = f64::INFINITY;
        self.best.clone_from(&self.counts);
        return;
      }
      let mut count = most;
      while count >= 0.0 {
        self.counts[i] = count;
        self.descend(
          depth + 1,
          (room - count * cost).max(0.0),
          payoff + count * gain,
        );
        count -= 1.0;
        // Fewer of the denser item can only pay off if the rest is filled.
        if self.steps > MAX_STEPS {
          break;
        }
      }
      self.counts[i] = 0.0;
    }
  }
  let mut search = Search {
    items,
    order: &order,
    counts: vec![0.0; items.len()],
    best: vec![0.0; items.len()],
    best_payoff: 0.0,
    steps: 0,
  };
  search.descend(0, capacity, 0.0);
  search.best
}

/// `KnapsackSolve[{item1, …}, capacity]`: the numbers of the items with the
/// greatest total payoff.
pub fn knapsack_solve_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let held = || Ok(unevaluated("KnapsackSolve", args));
  let [collection, capacity] = args else {
    return held();
  };
  let say = |text: &str| crate::emit_message(&format!("KnapsackSolve::{text}"));
  let specs: Vec<&Expr> = match collection {
    Expr::List(items) => items
      .iter()
      .map(|i| match i {
        Expr::Rule { replacement, .. } => replacement.as_ref(),
        other => other,
      })
      .collect(),
    Expr::Association(pairs) => pairs.iter().map(|(_, v)| v).collect(),
    _ => {
      say(
        "invsttr: Each collection of payoff, cost and maximum count is expected to be given as a numeric quantity, a quantity, a list, a list of rules, an association or a quantity array.",
      );
      return held();
    }
  };
  let mut items = Vec::with_capacity(specs.len());
  for spec in specs {
    match item(spec) {
      Ok(i) => items.push(i),
      Err(bad) => {
        say(match bad {
          BadItem::Structure => {
            "invsttr: Each collection of payoff, cost and maximum count is expected to be given as a numeric quantity, a quantity, a list, a list of rules, an association or a quantity array."
          }
          BadItem::Number => {
            "invpoct: All payoffs and costs are expected to be non-negative real numbers or quantities of magnitude a non-negative real number."
          }
          BadItem::Count => {
            "invmcnt: Each maximum count specification is expected to be a dimensionless non-negative integer or Infinity."
          }
        });
        return held();
      }
    }
  }
  let limit = match capacity {
    Expr::List(single) if single.len() == 1 => &single[0],
    other => other,
  };
  let Some(room) = try_eval_to_f64(limit) else {
    crate::emit_message(&format_message_with_expr(
      "KnapsackSolve::invcons: Argument ",
      capacity,
      " at position 2 must be a numeric quantity, a quantity, a list, a list of rules, an association or a quantity array.",
    ));
    return held();
  };
  if room < 0.0 {
    crate::emit_message(&format_message_with_expr(
      "KnapsackSolve::invtcst: The maximum total cost ",
      capacity,
      " in the second argument is expected to be a non-negative real number or a quantity of magnitude a non-negative real number.",
    ));
    return held();
  }
  let mut counts = best_counts(&items, room).into_iter().map(|n| {
    if n.is_finite() {
      Expr::Integer(n as i128)
    } else {
      id_expr("Infinity")
    }
  });
  let mut next = || counts.next().unwrap_or(Expr::Integer(0));
  Ok(match collection {
    Expr::Association(pairs) => Expr::Association(
      pairs.iter().map(|(k, _)| (k.clone(), next())).collect(),
    ),
    Expr::List(entries) => Expr::List(
      entries
        .iter()
        .map(|e| match e {
          Expr::Rule { pattern, .. } => Expr::Rule {
            pattern: pattern.clone(),
            replacement: Box::new(next()),
          },
          _ => next(),
        })
        .collect::<Vec<_>>()
        .into(),
    ),
    _ => unreachable!("other collections are rejected above"),
  })
}

/// The size of the largest independent set within `allowed`.
fn independent(allowed: u64, neighbors: &[u64]) -> u32 {
  if allowed == 0 {
    return 0;
  }
  // The vertex of the highest degree splits best; without edges all count.
  let mut pick = None;
  let mut rest = allowed;
  while rest != 0 {
    let v = rest.trailing_zeros() as usize;
    rest &= rest - 1;
    let degree = (neighbors[v] & allowed).count_ones();
    if degree <= 1 {
      return 1 + independent(allowed & !(1 << v) & !neighbors[v], neighbors);
    }
    if pick.is_none_or(|(_, d)| degree > d) {
      pick = Some((v, degree));
    }
  }
  let Some((v, _)) = pick else {
    return 0;
  };
  let without = allowed & !(1 << v);
  independent(without, neighbors)
    .max(1 + independent(without & !neighbors[v], neighbors))
}

/// The vertices of `component` as two sides without edges inside, if there
/// are such.
fn is_bipartite(component: u64, neighbors: &[u64]) -> bool {
  let mut sides = [component.isolate_lowest_one(), 0];
  let mut frontier = sides[0];
  let mut side = 0;
  while frontier != 0 {
    let mut reached = 0;
    let mut rest = frontier;
    while rest != 0 {
      reached |= neighbors[rest.trailing_zeros() as usize];
      rest &= rest - 1;
    }
    if reached & sides[side] != 0 {
      return false;
    }
    side = 1 - side;
    frontier = reached & !sides[side];
    sides[side] |= reached;
  }
  true
}

/// `FindVertexCover[g]`: a smallest set of vertices that meets every edge.
/// Within a bipartite component of more than one edge it leaves out the
/// first independent set, elsewhere it is the first cover.
pub fn find_vertex_cover_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let held = || Ok(unevaluated("FindVertexCover", args));
  let graph = match &args[0] {
    Expr::List(_) => {
      crate::evaluator::evaluate_expr_to_expr(&call1("Graph", args[0].clone()))?
    }
    other => other.clone(),
  };
  let parts = match &graph {
    Expr::FunctionCall { name, args } if name == "Graph" => match &args[..] {
      [Expr::List(v), Expr::List(e), ..] => Some((v.clone(), e.clone())),
      _ => None,
    },
    _ => None,
  };
  let Some((vertices, edges)) = parts else {
    crate::emit_message(&format!(
      "FindVertexCover::graph: A graph object is expected at position 1 in {}.",
      crate::syntax::expr_to_output(&unevaluated("FindVertexCover", args))
    ));
    return held();
  };
  let n = vertices.len();
  if n > 64 {
    return held();
  }
  let index: std::collections::HashMap<String, usize> = vertices
    .iter()
    .enumerate()
    .map(|(i, v)| (crate::syntax::expr_to_string(v), i))
    .collect();
  let mut neighbors = vec![0u64; n];
  let mut loops = 0u64;
  for edge in &edges {
    let Expr::FunctionCall { name, args: ends } = edge else {
      return held();
    };
    if !matches!(name.as_str(), "DirectedEdge" | "UndirectedEdge")
      || ends.len() < 2
    {
      return held();
    }
    let at = |e: &Expr| index.get(&crate::syntax::expr_to_string(e)).copied();
    let (Some(u), Some(v)) = (at(&ends[0]), at(&ends[1])) else {
      return held();
    };
    if u == v {
      loops |= 1 << u;
    } else {
      neighbors[u] |= 1 << v;
      neighbors[v] |= 1 << u;
    }
  }
  let mut cover = loops;
  let mut open = (0..n).fold(0u64, |m, v| m | 1 << v) & !loops;
  while open != 0 {
    // The component of the first open vertex.
    let mut component = open.isolate_lowest_one();
    loop {
      let grown = (0..n)
        .filter(|v| component >> v & 1 == 1)
        .fold(component, |m, v| m | neighbors[v] & open);
      if grown == component {
        break;
      }
      component = grown;
    }
    open &= !component;
    let leaves_first =
      component.count_ones() > 2 && is_bipartite(component, &neighbors);
    let mut allowed = component;
    let mut size = independent(allowed, &neighbors);
    for v in (0..n).filter(|v| component >> v & 1 == 1) {
      if allowed >> v & 1 == 0 {
        cover |= 1 << v;
        continue;
      }
      let kept = allowed & !(1 << v) & !neighbors[v];
      let dropped = allowed & !(1 << v);
      let keep = if leaves_first {
        1 + independent(kept, &neighbors) == size
      } else {
        independent(dropped, &neighbors) < size
      };
      if keep {
        allowed = kept;
        size -= 1;
      } else {
        cover |= 1 << v;
        allowed = dropped;
      }
    }
  }
  Ok(Expr::List(
    vertices
      .iter()
      .enumerate()
      .filter(|(i, _)| cover >> i & 1 == 1)
      .map(|(_, v)| v.clone())
      .collect::<Vec<_>>()
      .into(),
  ))
}
