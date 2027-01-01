//! Distances along the edges of a graph, and what is defined by them:
//! eccentricities, centers, centralities and spanning trees.

use super::graph::{bare_vertex, edge_endpoints, graph_parts};
use super::*;
use crate::syntax::MessagePiece;
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap, VecDeque};

/// The weights a graph of `count` edges gives them in its options: `None`
/// when it has no weights. Weights given as rules instead of one for each
/// edge make it a weighted graph with the weights 1, as in wolframscript.
pub(crate) fn edge_weights(
  options: &[Expr],
  count: usize,
) -> Option<Vec<Expr>> {
  let weights = options.iter().find_map(|o| match o {
    Expr::Rule {
      pattern,
      replacement,
    } if matches!(pattern.as_ref(), Expr::Identifier(s) if s == "EdgeWeight") => {
      Some(replacement.as_ref())
    }
    _ => None,
  })?;
  let Expr::List(weights) = weights else {
    return None;
  };
  if weights.iter().any(|w| matches!(w, Expr::Rule { .. })) {
    return Some(vec![Expr::Integer(1); count]);
  }
  (weights.len() == count).then(|| weights.to_vec())
}

struct Edge {
  from: usize,
  to: usize,
  directed: bool,
  length: f64,
  /// Its place in the edge list of the graph.
  position: usize,
}

struct LengthGraph {
  vertices: Vec<Expr>,
  options: Vec<Expr>,
  index: HashMap<String, usize>,
  edges: Vec<Edge>,
  /// For every vertex the vertices that an edge leads to and its length.
  next: Vec<Vec<(usize, f64)>>,
  /// Whether the graph has edge weights. Its distances are machine numbers
  /// then.
  weighted: bool,
}

impl LengthGraph {
  /// `None` when `graph` is no graph or has weights that are no numbers.
  /// `weights` replaces those of the graph.
  fn new(graph: &Expr, weights: Option<Vec<Expr>>) -> Option<Self> {
    let (vertices, listed, options) = graph_parts(graph)?;
    let index: HashMap<String, usize> = vertices
      .iter()
      .enumerate()
      .map(|(i, v)| (expr_to_string(bare_vertex(v)), i))
      .collect();
    let weights = weights.or_else(|| edge_weights(&options, listed.len()));
    let lengths = match &weights {
      Some(weights) => weights
        .iter()
        .map(|w| try_eval_to_f64(w).filter(|w| w.is_finite()))
        .collect::<Option<Vec<f64>>>()?,
      None => vec![1.0; listed.len()],
    };
    let mut edges = Vec::with_capacity(listed.len());
    let mut next = vec![Vec::new(); vertices.len()];
    for (position, (edge, length)) in listed.iter().zip(lengths).enumerate() {
      let Some((a, b, directed)) = edge_endpoints(edge) else {
        continue;
      };
      let place = |v| index.get(&expr_to_string(bare_vertex(v))).copied();
      let (Some(from), Some(to)) = (place(&a), place(&b)) else {
        continue;
      };
      next[from].push((to, length));
      if !directed {
        next[to].push((from, length));
      }
      edges.push(Edge {
        from,
        to,
        directed,
        length,
        position,
      });
    }
    Some(Self {
      vertices,
      options,
      index,
      edges,
      next,
      weighted: weights.is_some(),
    })
  }

  fn vertex(&self, v: &Expr) -> Option<usize> {
    self.index.get(&expr_to_string(bare_vertex(v))).copied()
  }

  /// The distances from `start` to every vertex, infinite to those that
  /// cannot be reached. `None` when a cycle of negative length makes them
  /// meaningless.
  fn distances_from(&self, start: usize) -> Option<Vec<f64>> {
    let mut distance = vec![f64::INFINITY; self.vertices.len()];
    distance[start] = 0.0;
    if !self.weighted {
      let mut queue = VecDeque::from([start]);
      while let Some(u) = queue.pop_front() {
        for &(v, _) in &self.next[u] {
          if distance[v].is_infinite() {
            distance[v] = distance[u] + 1.0;
            queue.push_back(v);
          }
        }
      }
    } else if self.edges.iter().all(|e| e.length >= 0.0) {
      // Lengths are never negative, so their bits are in their order.
      let mut queue = BinaryHeap::from([(Reverse(0u64), start)]);
      while let Some((Reverse(bits), u)) = queue.pop() {
        if f64::from_bits(bits) > distance[u] {
          continue;
        }
        for &(v, length) in &self.next[u] {
          let through = distance[u] + length;
          if through < distance[v] {
            distance[v] = through;
            queue.push((Reverse(through.to_bits()), v));
          }
        }
      }
    } else {
      let mut rounds = 0;
      let mut changed = true;
      while changed {
        if rounds > self.vertices.len() {
          return None;
        }
        rounds += 1;
        changed = false;
        for u in 0..self.vertices.len() {
          for &(v, length) in &self.next[u] {
            if distance[u] + length < distance[v] {
              distance[v] = distance[u] + length;
              changed = true;
            }
          }
        }
      }
    }
    Some(distance)
  }

  fn distances(&self) -> Option<Vec<Vec<f64>>> {
    let mut distances = (0..self.vertices.len())
      .map(|s| self.distances_from(s))
      .collect::<Option<Vec<_>>>()?;
    // The same lengths summed from the other end may round differently.
    if self.edges.iter().all(|e| !e.directed) {
      for i in 0..distances.len() {
        let (above, below) = distances.split_at_mut(i);
        for (j, row) in above.iter().enumerate() {
          below[0][j] = row[i];
        }
      }
    }
    Some(distances)
  }

  fn shown(&self, distance: f64) -> Expr {
    if distance.is_infinite() {
      id_expr("Infinity")
    } else if self.weighted {
      Expr::Real(distance)
    } else {
      Expr::Integer(distance as i128)
    }
  }
}

fn report_invalid_vertex(name: &str, args: &[Expr], vertex: &Expr) {
  crate::emit_message(&crate::syntax::format_message_pieces(&[
    MessagePiece::Text(format!("{name}::inv: The argument ")),
    MessagePiece::Expr(vertex),
    MessagePiece::Text(" in ".to_string()),
    MessagePiece::Expr(&crate::functions::graph::call_as_given(name, args)),
    MessagePiece::Text(" is not a valid vertex.".to_string()),
  ]));
}

fn list(items: impl Iterator<Item = Expr>) -> Expr {
  Expr::List(items.collect())
}

/// The functions of a graph that follow from the distances in it. `None`
/// leaves the call unevaluated.
pub(crate) fn graph_distance_function(
  name: &str,
  args: &[Expr],
) -> Option<Expr> {
  // `Method` and `WorkingPrecision` do not change the result, and as in
  // wolframscript the weights are always those of the graph.
  let options = args
    .iter()
    .rev()
    .take_while(|a| {
      matches!(a, Expr::Rule { pattern, .. }
        if matches!(pattern.as_ref(), Expr::Identifier(o)
          if matches!(o.as_str(), "Method" | "WorkingPrecision")
            || o == "EdgeWeight" && name != "GraphDistance"))
    })
    .count();
  let args = &args[..args.len() - options];
  let mut graph = LengthGraph::new(args.first()?, None)?;
  let n = graph.vertices.len();
  match (name, &args[1..]) {
    // The length of the shortest path to one vertex or to all.
    ("GraphDistance", [from, to @ ..]) if to.len() < 2 => {
      let missing = args[1..].iter().find(|v| graph.vertex(v).is_none());
      if let Some(v) = missing {
        report_invalid_vertex(name, args, v);
        return None;
      }
      let start = graph.vertex(from)?;
      let distances = graph.distances_from(start)?;
      let shown = |t: usize| {
        if t == start {
          Expr::Integer(0)
        } else {
          graph.shown(distances[t])
        }
      };
      Some(match to.first() {
        Some(to) => shown(graph.vertex(to)?),
        None => list((0..n).map(shown)),
      })
    }
    ("GraphDistanceMatrix", limit) if n > 0 && limit.len() < 2 => {
      // Distances above the limit are not computed but infinite.
      let limit = match limit.first() {
        Some(d) if !crate::functions::calculus_ast::is_infinity(d) => {
          try_eval_to_f64(d)?.max(0.0)
        }
        _ => f64::INFINITY,
      };
      let row = |d: Vec<f64>| {
        list(
          d.into_iter()
            .map(|d| graph.shown(if d > limit { f64::INFINITY } else { d })),
        )
      };
      Some(list(graph.distances()?.into_iter().map(row)))
    }
    ("VertexEccentricity", [v]) => {
      let Some(v) = graph.vertex(v) else {
        report_invalid_vertex(name, args, v);
        return None;
      };
      let distances = graph.distances_from(v)?;
      Some(graph.shown(eccentricity(&distances, !graph.weighted)))
    }
    (
      "GraphDiameter" | "GraphRadius" | "GraphCenter" | "GraphPeriphery",
      [],
    ) => {
      let distances = graph.distances()?;
      // Without weights these are defined for graphs only in which every
      // vertex can be reached from every other one.
      let connected = distances.iter().flatten().all(|d| d.is_finite());
      let defined = graph.weighted || connected;
      let eccentricities: Vec<f64> =
        distances.iter().map(|d| eccentricity(d, false)).collect();
      let outermost = matches!(name, "GraphDiameter" | "GraphPeriphery");
      let extreme = eccentricities
        .iter()
        .copied()
        .reduce(if outermost { f64::max } else { f64::min })
        .unwrap_or(0.0);
      Some(match name {
        _ if !defined && matches!(name, "GraphCenter" | "GraphPeriphery") => {
          list(std::iter::empty())
        }
        "GraphCenter" | "GraphPeriphery" => list(
          graph
            .vertices
            .iter()
            .zip(&eccentricities)
            .filter(|(_, e)| {
              // Sums of the same lengths in another order.
              **e == extreme || (**e - extreme).abs() < 1e-14 * extreme.abs()
            })
            .map(|(v, _)| v.clone()),
        ),
        _ if !defined => id_expr("Infinity"),
        _ => graph.shown(extreme),
      })
    }
    ("EccentricityCentrality", []) => {
      Some(list(graph.distances()?.iter().map(|d| {
        let e = eccentricity(d, true);
        Expr::Real(if e == 0.0 { 0.0 } else { 1.0 / e })
      })))
    }
    // The reciprocal of the mean distance to the vertices within reach.
    ("ClosenessCentrality", []) => Some(list(
      graph.distances()?.iter().enumerate().map(|(v, distances)| {
        let reached = others(v, distances);
        let total: f64 = reached.iter().sum();
        Expr::Real(if total == 0.0 {
          0.0
        } else {
          reached.len() as f64 / total
        })
      }),
    )),
    // The mean of `diameter + 1 - distance` over the vertices within reach,
    // relative to the diameter.
    ("RadialityCentrality", []) => {
      let distances = graph.distances()?;
      let diameter = distances
        .iter()
        .flatten()
        .copied()
        .filter(|d| d.is_finite())
        .fold(0.0, f64::max);
      Some(list(distances.iter().enumerate().map(|(v, distances)| {
        let sum: f64 = others(v, distances)
          .iter()
          .map(|d| diameter + 1.0 - d)
          .sum();
        Expr::Real(if diameter == 0.0 {
          0.0
        } else {
          sum / ((n as f64 - 1.0) * diameter)
        })
      })))
    }
    // `GraphLinkEfficiency` is one less the mean number of edges between two
    // vertices relative to the number of all edges.
    ("MeanGraphDistance" | "GraphLinkEfficiency", []) if n > 1 => {
      let efficiency = name == "GraphLinkEfficiency";
      if efficiency {
        graph.weighted = false;
      }
      let total: f64 = graph.distances()?.iter().flatten().sum();
      let pairs = (n * (n - 1)) as f64;
      Some(if total.is_infinite() {
        let sign = if efficiency { -1 } else { 1 };
        call("DirectedInfinity", vec![Expr::Integer(sign)])
      } else if efficiency {
        let most = pairs as i128 * graph.edges.len() as i128;
        make_rational(most - total as i128, most)
      } else if graph.weighted {
        Expr::Real(total * (1.0 / pairs))
      } else {
        make_rational(total as i128, pairs as i128)
      })
    }
    _ => None,
  }
}

/// The greatest distance, or the greatest to a vertex within reach.
fn eccentricity(distances: &[f64], within_reach: bool) -> f64 {
  distances
    .iter()
    .copied()
    .filter(|d| !within_reach || d.is_finite())
    .fold(f64::NEG_INFINITY, f64::max)
}

/// The distances to the other vertices within reach of `v`.
fn others(v: usize, distances: &[f64]) -> Vec<f64> {
  distances
    .iter()
    .enumerate()
    .filter(|(u, d)| *u != v && d.is_finite())
    .map(|(_, d)| *d)
    .collect()
}

/// `FindSpanningTree[g]`, `FindSpanningTree[{g, v}]` with the options
/// `EdgeWeight`, `Method` and those of a graph: a spanning tree of least
/// weight for every connected component, or for that of `v`.
pub(crate) fn find_spanning_tree(
  args: &[Expr],
) -> Result<Option<Expr>, InterpreterError> {
  let name = "FindSpanningTree";
  let Some((subject, given)) = args.split_first() else {
    return Ok(None);
  };
  let (graph, root) = match subject {
    Expr::List(parts) => match parts.as_slice() {
      [graph @ Expr::FunctionCall { name, .. }, root] if name == "Graph" => {
        (graph, Some(root))
      }
      _ => return Ok(None),
    },
    graph => (graph, None),
  };
  let Some((_, listed, _)) = graph_parts(graph) else {
    return Ok(None);
  };
  let mut weights = None;
  let mut styles = Vec::new();
  for option in given {
    let Expr::Rule {
      pattern,
      replacement,
    } = option
    else {
      return Ok(None);
    };
    match (pattern.as_ref(), replacement.as_ref()) {
      (Expr::Identifier(o), Expr::Identifier(v))
        if matches!(o.as_str(), "EdgeWeight" | "Method")
          && v == "Automatic" => {}
      (Expr::Identifier(o), Expr::String(v))
        if o == "Method" && matches!(v.as_str(), "Kruskal" | "Prim") => {}
      (Expr::Identifier(o), _) if o == "Method" => {
        crate::emit_message(&crate::syntax::format_message_pieces(&[
          MessagePiece::Text(format!("{name}::moptx: Method option ")),
          MessagePiece::Expr(option),
          MessagePiece::Text(" in ".to_string()),
          MessagePiece::Expr(&unevaluated(name, args)),
          MessagePiece::Text(" is not one of {}.".to_string()),
        ]));
        return Ok(None);
      }
      (Expr::Identifier(o), _) if o == "EdgeWeight" => {
        weights = edge_weights(std::slice::from_ref(option), listed.len());
        if weights.is_none() {
          return Ok(None);
        }
      }
      _ => styles.push(option.clone()),
    }
  }
  let Some(graph) = LengthGraph::new(graph, weights) else {
    return Ok(None);
  };
  let start = root.and_then(|v| graph.vertex(v));
  if let (Some(v), None) = (root, start) {
    report_invalid_vertex(name, args, v);
    return Ok(None);
  }
  let root = start;
  let directed = graph.edges.iter().any(|e| e.directed);
  if directed && graph.edges.iter().any(|e| !e.directed) {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      &format!("{name}::ngen: The generalized "),
      &unevaluated(name, args),
      " is not implemented.",
    ));
    return Ok(None);
  }

  // The edges in the order of their vertices, for a choice among edges of
  // the same length that does not depend on how the graph was written.
  let mut edges: Vec<&Edge> =
    graph.edges.iter().filter(|e| e.from != e.to).collect();
  edges.sort_by_key(|e| ends(e));
  let mut reached = vec![root.is_none(); graph.vertices.len()];
  if let Some(root) = root {
    let links = links(&graph, &edges);
    for (v, _) in breadth_first(&links, &[root]) {
      reached[v] = true;
    }
    edges.retain(|e| reached[e.from]);
  }
  let mut tree = if !graph.weighted {
    // Any spanning tree: the edges that reach a vertex first.
    let links = links(&graph, &edges);
    let starts = match root {
      Some(root) => vec![root],
      None => sources(&links),
    };
    breadth_first(&links, &starts)
      .into_iter()
      .filter_map(|(_, edge)| edge)
      .collect()
  } else if directed {
    least_branching(&edges, graph.vertices.len(), root)
  } else {
    least_forest(&edges, graph.vertices.len())
  };
  tree.sort_unstable();

  let kept: Vec<usize> =
    (0..graph.vertices.len()).filter(|v| reached[*v]).collect();
  let vertices = list(kept.iter().map(|v| graph.vertices[*v].clone()));
  let chosen = list(tree.iter().map(|e| {
    let (a, b) = ends(edges[*e]);
    let head = if directed {
      "DirectedEdge"
    } else {
      "UndirectedEdge"
    };
    call(
      head,
      [a, b]
        .map(|v| bare_vertex(&graph.vertices[v]).clone())
        .to_vec(),
    )
  }));
  let mut parts = vec![vertices, chosen];
  for option in &graph.options {
    let Expr::Rule {
      pattern,
      replacement,
    } = option
    else {
      parts.push(option.clone());
      continue;
    };
    let places: Option<Vec<usize>> = match pattern.as_ref() {
      Expr::Identifier(o) if o == "EdgeWeight" => {
        Some(tree.iter().map(|e| edges[*e].position).collect())
      }
      Expr::Identifier(o)
        if matches!(o.as_str(), "VertexWeight" | "VertexCoordinates") =>
      {
        Some(kept.clone())
      }
      _ => None,
    };
    let value = match (places, replacement.as_ref()) {
      (Some(places), Expr::List(values))
        if !values.iter().any(|v| matches!(v, Expr::Rule { .. })) =>
      {
        list(places.iter().filter_map(|p| values.get(*p).cloned()))
      }
      _ => replacement.as_ref().clone(),
    };
    parts.push(Expr::Rule {
      pattern: pattern.clone(),
      replacement: Box::new(value),
    });
  }
  parts.extend(styles);
  crate::evaluator::evaluate_expr_to_expr(&call("Graph", parts)).map(Some)
}

/// The vertices of an edge, those of an undirected one in their order.
fn ends(edge: &Edge) -> (usize, usize) {
  if edge.directed || edge.from < edge.to {
    (edge.from, edge.to)
  } else {
    (edge.to, edge.from)
  }
}

/// For every vertex the vertices that an edge leads to, in their order, and
/// the edge.
fn links(graph: &LengthGraph, edges: &[&Edge]) -> Vec<Vec<(usize, usize)>> {
  let mut links = vec![Vec::new(); graph.vertices.len()];
  for (i, e) in edges.iter().enumerate() {
    links[e.from].push((e.to, i));
    if !e.directed {
      links[e.to].push((e.from, i));
    }
  }
  for l in &mut links {
    l.sort_unstable();
  }
  links
}

/// The vertices within reach of `starts`, each with the edge that reached
/// it. A start that was reached from an earlier one is passed over.
fn breadth_first(
  links: &[Vec<(usize, usize)>],
  starts: &[usize],
) -> Vec<(usize, Option<usize>)> {
  let mut seen = vec![false; links.len()];
  let mut found = Vec::new();
  for &start in starts {
    if seen[start] {
      continue;
    }
    seen[start] = true;
    let mut queue = VecDeque::from([start]);
    found.push((start, None));
    while let Some(u) = queue.pop_front() {
      for &(v, edge) in &links[u] {
        if !seen[v] {
          seen[v] = true;
          found.push((v, Some(edge)));
          queue.push_back(v);
        }
      }
    }
  }
  found
}

/// The vertices in an order in which each one that others can be reached
/// from comes before those, so that a search from them in turn starts as
/// few trees as possible.
fn sources(links: &[Vec<(usize, usize)>]) -> Vec<usize> {
  let mut seen = vec![false; links.len()];
  let mut finished = Vec::with_capacity(links.len());
  for start in 0..links.len() {
    if seen[start] {
      continue;
    }
    seen[start] = true;
    let mut path = vec![(start, 0)];
    while let Some((u, at)) = path.last_mut() {
      let u = *u;
      if let Some(&(v, _)) = links[u].get(*at) {
        *at += 1;
        if !seen[v] {
          seen[v] = true;
          path.push((v, 0));
        }
      } else {
        finished.push(u);
        path.pop();
      }
    }
  }
  finished.reverse();
  finished
}

/// Kruskal's algorithm.
fn least_forest(edges: &[&Edge], count: usize) -> Vec<usize> {
  let mut order: Vec<usize> = (0..edges.len()).collect();
  order.sort_by(|a, b| edges[*a].length.total_cmp(&edges[*b].length));
  let mut parts = petgraph::unionfind::UnionFind::new(count);
  order.retain(|e| parts.union(edges[*e].from, edges[*e].to));
  order
}

/// The directed trees of least total length that together reach every
/// vertex: as few as possible, or the one from `root`.
fn least_branching(
  edges: &[&Edge],
  count: usize,
  root: Option<usize>,
) -> Vec<usize> {
  // Edges from outside the graph, dearer than all others, to where a tree
  // starts.
  let outside = count;
  let mut arcs: Vec<Arc> = match root {
    Some(root) => vec![root],
    None => (0..count).collect(),
  }
  .into_iter()
  .map(|to| Arc {
    from: outside,
    to,
    cost: (1.0, 0.0),
    edge: None,
  })
  .collect();
  arcs.extend(edges.iter().enumerate().map(|(i, e)| Arc {
    from: e.from,
    to: e.to,
    cost: (0.0, e.length),
    edge: Some(i),
  }));
  least_arborescence(&arcs, count + 1, outside)
    .into_iter()
    .filter_map(|a| arcs[a].edge)
    .collect()
}

struct Arc {
  from: usize,
  to: usize,
  /// The number of trees it starts, then its length.
  cost: (f64, f64),
  edge: Option<usize>,
}

/// The algorithm of Chu, Liu and Edmonds: the cheapest arcs that reach every
/// vertex within reach of `root` from there.
fn least_arborescence(arcs: &[Arc], count: usize, root: usize) -> Vec<usize> {
  let mut into: Vec<Option<usize>> = vec![None; count];
  for (i, arc) in arcs.iter().enumerate() {
    if arc.to != root
      && arc.from != arc.to
      && into[arc.to].is_none_or(|b| arc.cost <= arcs[b].cost)
    {
      into[arc.to] = Some(i);
    }
  }
  // The cycles among the cheapest arcs, each numbered as one vertex.
  const NONE: usize = usize::MAX;
  let mut merged = vec![NONE; count];
  let mut visited = vec![NONE; count];
  let mut cyclic = vec![false; count];
  let mut groups = 0;
  for start in 0..count {
    let mut v = start;
    while visited[v] == NONE {
      visited[v] = start;
      match into[v] {
        Some(arc) => v = arcs[arc].from,
        None => break,
      }
    }
    if visited[v] == start && into[v].is_some() && merged[v] == NONE {
      let mut u = v;
      while merged[u] == NONE {
        merged[u] = groups;
        cyclic[u] = true;
        u = arcs[into[u].expect("on a cycle")].from;
      }
      groups += 1;
    }
  }
  if groups == 0 {
    return into.into_iter().flatten().collect();
  }
  for m in merged.iter_mut().filter(|m| **m == NONE) {
    *m = groups;
    groups += 1;
  }
  // An arc into a cycle replaces the one of the cycle there.
  let outer: Vec<Arc> = arcs
    .iter()
    .enumerate()
    .filter(|(_, a)| merged[a.from] != merged[a.to])
    .map(|(i, a)| {
      let saved = match into[a.to] {
        Some(b) if cyclic[a.to] => arcs[b].cost,
        _ => (0.0, 0.0),
      };
      Arc {
        from: merged[a.from],
        to: merged[a.to],
        cost: (a.cost.0 - saved.0, a.cost.1 - saved.1),
        edge: Some(i),
      }
    })
    .collect();
  let mut chosen: Vec<Option<usize>> = (0..count)
    .map(|v| if cyclic[v] { into[v] } else { None })
    .collect();
  for arc in least_arborescence(&outer, groups, merged[root]) {
    let arc = outer[arc].edge.expect("arcs stand for arcs");
    chosen[arcs[arc].to] = Some(arc);
  }
  chosen.into_iter().flatten().collect()
}
