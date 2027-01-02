use super::*;
use crate::functions::graphics::{
  Color, expr_to_point, graphics_ast, parse_color, splice_option_lists,
};
use petgraph::graph::{DiGraph, NodeIndex, UnGraph};
use petgraph::visit::EdgeRef;
use std::collections::HashMap;
use std::f64::consts::PI;

/// Build a petgraph DiGraph from Wolfram Graph arguments (vertices list, edges list).
///
/// Returns the graph and a map from vertex string keys to NodeIndex.
/// Undirected edges are marked via the `directed` flag on EdgeData.
pub(crate) fn build_digraph(
  vertices: &[Expr],
  raw_edges: &[Expr],
) -> (DiGraph<usize, bool>, HashMap<String, NodeIndex>) {
  let mut graph = DiGraph::new();
  let mut index_map: HashMap<String, NodeIndex> = HashMap::new();

  for (i, v) in vertices.iter().enumerate() {
    let (inner, _) = unwrap_vertex_style(v);
    let key = expr_to_string(inner);
    let idx = graph.add_node(i);
    index_map.insert(key, idx);
  }

  for e in raw_edges {
    let (edge_expr, _label, _color) = unwrap_edge_wrappers(e);
    match edge_expr {
      Expr::FunctionCall {
        name: ename,
        args: eargs,
      } if matches!(eargs.len(), 2 | 3) => {
        let directed = ename == "DirectedEdge";
        let src_key = expr_to_string(unwrap_vertex_style(&eargs[0]).0);
        let dst_key = expr_to_string(unwrap_vertex_style(&eargs[1]).0);
        if let (Some(&si), Some(&di)) =
          (index_map.get(&src_key), index_map.get(&dst_key))
        {
          graph.add_edge(si, di, directed);
        }
      }
      Expr::Rule {
        pattern,
        replacement,
      } => {
        let src_key = expr_to_string(unwrap_vertex_style(pattern).0);
        let dst_key = expr_to_string(unwrap_vertex_style(replacement).0);
        if let (Some(&si), Some(&di)) =
          (index_map.get(&src_key), index_map.get(&dst_key))
        {
          graph.add_edge(si, di, true); // Rules are directed
        }
      }
      _ => {}
    }
  }

  (graph, index_map)
}

/// Build a petgraph UnGraph (undirected) from Wolfram Graph arguments.
/// All edges (both DirectedEdge and UndirectedEdge) are treated as undirected.
/// Edge weight is () (unit).
pub(crate) fn build_ungraph(
  vertices: &[Expr],
  edges: &[Expr],
) -> (UnGraph<usize, ()>, HashMap<String, NodeIndex>) {
  let mut graph = UnGraph::new_undirected();
  let mut index_map: HashMap<String, NodeIndex> = HashMap::new();

  for (i, v) in vertices.iter().enumerate() {
    let (inner, _) = unwrap_vertex_style(v);
    let key = expr_to_string(inner);
    let idx = graph.add_node(i);
    index_map.insert(key, idx);
  }

  for edge in edges {
    let (edge_expr, _, _) = unwrap_edge_wrappers(edge);
    if let Expr::FunctionCall { args: eargs, .. } = edge_expr
      && matches!(eargs.len(), 2 | 3)
    {
      let from_str = expr_to_string(unwrap_vertex_style(&eargs[0]).0);
      let to_str = expr_to_string(unwrap_vertex_style(&eargs[1]).0);
      if let (Some(&fi), Some(&ti)) =
        (index_map.get(&from_str), index_map.get(&to_str))
      {
        graph.add_edge(fi, ti, ());
      }
    }
  }

  (graph, index_map)
}

/// Data associated with each edge in the rendering petgraph.
#[derive(Clone, Debug)]
struct RenderEdgeData {
  directed: bool,
  label: Option<String>,
  /// Where along the edge the label sits, from
  /// `Labeled[edge, Placed[label, pos]]`; centered on the middle otherwise.
  label_at: EdgeLabelPlace,
  /// Every directive of the edge's `Style[…]` wrappers.
  directives: Vec<Expr>,
}

/// Build a petgraph DiGraph for rendering (preserves edge labels and direction info).
/// Key a vertex is looked up by when drawing: its output form, plus the
/// pictures it holds so vertices that are different graphics stay distinct.
fn vertex_key(vertex: &Expr) -> String {
  expr_to_output(vertex) + &crate::syntax::graphics_identity_suffix(vertex)
}

fn build_render_graph(
  vertices: &[Expr],
  raw_edges: &[Expr],
) -> (DiGraph<usize, RenderEdgeData>, HashMap<String, NodeIndex>) {
  let mut graph = DiGraph::new();
  let mut index_map: HashMap<String, NodeIndex> = HashMap::new();

  for (i, v) in vertices.iter().enumerate() {
    let (inner, _) = unwrap_vertex_style(v);
    let key = vertex_key(inner);
    let idx = graph.add_node(i);
    index_map.insert(key, idx);
  }

  for e in raw_edges {
    let (edge_expr, label, _) = unwrap_edge_wrappers(e);
    if let Expr::FunctionCall {
      name: ename,
      args: eargs,
    } = edge_expr
      && matches!(eargs.len(), 2 | 3)
    {
      let directed = ename == "DirectedEdge";
      let src_key = vertex_key(unwrap_vertex_style(&eargs[0]).0);
      let dst_key = vertex_key(unwrap_vertex_style(&eargs[1]).0);
      if let (Some(&si), Some(&di)) =
        (index_map.get(&src_key), index_map.get(&dst_key))
      {
        graph.add_edge(
          si,
          di,
          RenderEdgeData {
            directed,
            label: label.clone(),
            label_at: edge_label_place_of(e),
            directives: style_directives(e),
          },
        );
      }
    }
  }

  (graph, index_map)
}

/// Mathematica's internal `Graph[…]` representation — the form a graph
/// restores to from `Uncompress[Compress[graph]]`, as opposed to the public
/// `Graph[verts, {UndirectedEdge[…] | DirectedEdge[…], …}, opts]` a user
/// types — stores its edges as `{directedPairs, undirectedPairs}`, each
/// side either a list of 1-based index pairs into `verts`, a `SparseArray`
/// adjacency matrix (the form a `NetworkGraphics` box caches, e.g. when a
/// Demonstration pastes `GraphData[…]`'s output literally instead of
/// calling it live), or `Null` when that side is empty. `raw_edges` is
/// `args[1]`'s items; `None` when they don't match either shape (an
/// ordinary edge-object list already parses fine as-is).
pub(crate) fn normalize_internal_edge_list(
  vertices: &[Expr],
  raw_edges: &[Expr],
) -> Option<Vec<Expr>> {
  let [directed_part, undirected_part] = raw_edges else {
    return None;
  };
  let mut edges = Vec::new();
  push_internal_index_edges(directed_part, vertices, true, &mut edges)?;
  push_internal_index_edges(undirected_part, vertices, false, &mut edges)?;
  if edges.is_empty() { None } else { Some(edges) }
}

/// One side of the internal edge encoding `normalize_internal_edge_list`
/// reads: `Null` (no edges of this kind), a list of 1-based `{i, j}` index
/// pairs into `vertices`, or a `SparseArray` adjacency matrix — appended to
/// `out` as `DirectedEdge`/`UndirectedEdge` objects. `None` if `part` is
/// none of those — the caller then knows this isn't the internal encoding
/// at all.
fn push_internal_index_edges(
  part: &Expr,
  vertices: &[Expr],
  directed: bool,
  out: &mut Vec<Expr>,
) -> Option<()> {
  match part {
    Expr::Identifier(s) if s == "Null" => Some(()),
    Expr::List(pairs) => {
      for pair in pairs {
        let Expr::List(ij) = pair else {
          return None;
        };
        let [Expr::Integer(i), Expr::Integer(j)] = ij.as_slice() else {
          return None;
        };
        let (i, j) = (*i as usize, *j as usize);
        if i == 0 || j == 0 || i > vertices.len() || j > vertices.len() {
          return None;
        }
        push_index_edge(vertices, i, j, directed, out);
      }
      Some(())
    }
    Expr::FunctionCall { name, args } if name == "SparseArray" => {
      let pairs = decode_sparse_adjacency_pairs(args, vertices.len())?;
      if directed {
        for (i, j) in pairs {
          push_index_edge(vertices, i, j, true, out);
        }
      } else {
        // The matrix is symmetric for an undirected side, so each edge
        // shows up twice (once from each endpoint's row) — keep only the
        // upper triangle to avoid emitting it twice.
        let mut seen = std::collections::HashSet::new();
        for (i, j) in pairs {
          if i == j {
            continue;
          }
          let key = (i.min(j), i.max(j));
          if seen.insert(key) {
            push_index_edge(vertices, key.0, key.1, false, out);
          }
        }
      }
      Some(())
    }
    _ => None,
  }
}

fn edge_head(directed: bool) -> &'static str {
  if directed {
    "DirectedEdge"
  } else {
    "UndirectedEdge"
  }
}

fn push_index_edge(
  vertices: &[Expr],
  i: usize,
  j: usize,
  directed: bool,
  out: &mut Vec<Expr>,
) {
  out.push(call(
    edge_head(directed),
    vec![vertices[i - 1].clone(), vertices[j - 1].clone()],
  ));
}

/// Decodes a `SparseArray`'s internal compressed-row form — as cached in a
/// `NetworkGraphics` box for a graph's adjacency matrix — into 1-based
/// `(row, column)` index pairs, one per stored (nonzero) entry. The literal
/// looks like `SparseArray[Automatic, {n, n}, background, {1, {rowPointers,
/// columnIndices}, values}]`, where `rowPointers` has `n + 1` entries (row
/// `i`'s stored entries are `columnIndices[rowPointers[i] .. rowPointers[i
/// + 1]]`, 0-based) and each `columnIndices` entry is a singleton `{j}`.
/// The actual stored values don't matter for an adjacency matrix (every
/// stored entry just marks an edge), so `values` is ignored. `None` if
/// `args` doesn't match that shape.
fn decode_sparse_adjacency_pairs(
  args: &[Expr],
  n: usize,
) -> Option<Vec<(usize, usize)>> {
  let [_pattern, _dims, _background, data] = args else {
    return None;
  };
  let Expr::List(data) = data else {
    return None;
  };
  let [_version, row_col, ..] = data.as_slice() else {
    return None;
  };
  let Expr::List(row_col) = row_col else {
    return None;
  };
  let [Expr::List(row_ptr), Expr::List(col_idx)] = row_col.as_slice() else {
    return None;
  };
  let row_ptr: Vec<usize> = row_ptr
    .iter()
    .map(|e| match e {
      Expr::Integer(i) if *i >= 0 => Some(*i as usize),
      _ => None,
    })
    .collect::<Option<_>>()?;
  if row_ptr.len() != n + 1 {
    return None;
  }
  let mut pairs = Vec::new();
  for i in 0..n {
    let (start, end) = (row_ptr[i], row_ptr[i + 1]);
    if start > end || end > col_idx.len() {
      return None;
    }
    for entry in &col_idx[start..end] {
      let Expr::List(one) = entry else {
        return None;
      };
      let [Expr::Integer(j)] = one.as_slice() else {
        return None;
      };
      let j = *j;
      if j <= 0 || j as usize > n {
        return None;
      }
      pairs.push((i + 1, j as usize));
    }
  }
  Some(pairs)
}

/// Splits a `GraphUnion`/`GraphIntersection`/`GraphDisjointUnion`-style
/// argument list into its leading `Graph[vertices, edges, …]` operands and
/// the trailing option rules that configure the *result* (e.g. `GraphLayout
/// -> "CircularEmbedding"`), matching wolframscript's `f[g1, g2, …, opts]`
/// shape. `None` if fewer than `min` leading arguments are graphs.
pub(crate) fn split_graph_operands(
  args: &[Expr],
  min: usize,
) -> Option<(&[Expr], &[Expr])> {
  let split = args
    .iter()
    .position(|a| {
      !matches!(a, Expr::FunctionCall { name: gn, args: ga }
        if gn == "Graph" && ga.len() >= 2
          && matches!(&ga[0], Expr::List(_))
          && matches!(&ga[1], Expr::List(_)))
    })
    .unwrap_or(args.len());
  if split < min {
    None
  } else {
    Some((&args[..split], &args[split..]))
  }
}

/// How far apart, in edge lengths, the control points of neighboring curves
/// joining the same two vertices sit in a `GraphPlot`: two edges bow out
/// into a lens 0.18 edge lengths wide.
const MULTIEDGE_SPREAD: f64 = 0.36;

/// The farthest a control point of such a bundle gets from the straight
/// edge, in edge lengths.
const MULTIEDGE_MAX_BOW: f64 = 0.6;

/// The symbolic picture a plain `GraphPlot[…]` evaluates to in Wolfram:
/// `Graphics[GraphicsComplex[coords, {edges, vertices}], {FormatType ->
/// TraditionalForm, FrameTicks -> None}]`, with the edges as one indexed
/// `Arrow` (repeated ones each as a curved `Arrow[BezierCurve[…]]`) and every
/// vertex as an indexed `Disk`. Demonstrations take it
/// apart (`GraphPlot[g][[1, 1]]` for the vertex positions), so the shape
/// matters, not just the picture. `None` when an edge names an unknown
/// vertex or the coordinates do not cover every vertex.
pub fn legacy_graph_plot(
  vertices: &[Expr],
  edges: &[Expr],
  coords: &[(f64, f64)],
  directed: bool,
) -> Option<Expr> {
  if coords.len() != vertices.len() || vertices.is_empty() {
    return None;
  }
  let index_of = |v: &Expr| {
    let key = crate::syntax::expr_to_string(v);
    vertices
      .iter()
      .position(|u| crate::syntax::expr_to_string(u) == key)
  };
  let mut pairs: Vec<(usize, usize)> = Vec::with_capacity(edges.len());
  for e in edges {
    let (a, b, _) = edge_endpoints(e)?;
    let (i, j) = (index_of(&a)? + 1, index_of(&b)? + 1);
    pairs.push(if directed {
      (i, j)
    } else {
      (i.min(j), i.max(j))
    });
  }
  if !directed {
    pairs.sort_unstable();
  }
  // Edges joining the same two vertices (either way round) are drawn as
  // curves bowed apart by their place in the bundle, each its own `Arrow`.
  let mut bundles: std::collections::HashMap<(usize, usize), usize> =
    std::collections::HashMap::new();
  for &(i, j) in pairs.iter().filter(|(i, j)| i != j) {
    *bundles.entry((i.min(j), i.max(j))).or_default() += 1;
  }
  let mut drawn: std::collections::HashMap<(usize, usize), usize> =
    std::collections::HashMap::new();
  let mut curves: Vec<Expr> = Vec::new();
  pairs.retain(|&(i, j)| {
    let key = (i.min(j), i.max(j));
    let total = bundles.get(&key).copied().unwrap_or(1);
    if total < 2 {
      return true;
    }
    let place = drawn.entry(key).or_default();
    let offset = *place as f64 - (total as f64 - 1.0) / 2.0;
    *place += 1;
    // The middle edge of an odd bundle runs straight.
    if offset == 0.0 {
      return true;
    }
    // The control points sit `MULTIEDGE_SPREAD` edge lengths apart, closer
    // in a large bundle so that its outermost curves stay near the edge.
    let outer = (total as f64 - 1.0) / 2.0;
    let bow = offset * MULTIEDGE_SPREAD.min(MULTIEDGE_MAX_BOW / outer);
    let ((x1, y1), (x2, y2)) = (coords[key.0 - 1], coords[key.1 - 1]);
    let control = Expr::List(
      vec![
        Expr::Real(f64::midpoint(x1, x2) - (y2 - y1) * bow),
        Expr::Real(f64::midpoint(y1, y2) + (x2 - x1) * bow),
      ]
      .into(),
    );
    curves.push(crate::helpers::call1(
      "BezierCurve",
      Expr::List(
        vec![Expr::Integer(i as i128), control, Expr::Integer(j as i128)]
          .into(),
      ),
    ));
    false
  });
  // The marker radius scales with the drawing: 71/6280 of its larger
  // extent (Wolfram's value for a two-vertex path of length 2 is 71/3140).
  let extent = |f: fn(&(f64, f64)) -> f64| {
    let (lo, hi) = coords
      .iter()
      .map(f)
      .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), v| {
        (lo.min(v), hi.max(v))
      });
    hi - lo
  };
  let size = extent(|p| p.0).max(extent(|p| p.1));
  let radius = Expr::Real(if size > 0.0 {
    wl_vertex_radius(size)
  } else {
    71.0 / 3140.0
  });
  let pair = |&(i, j): &(usize, usize)| {
    Expr::List(vec![Expr::Integer(i as i128), Expr::Integer(j as i128)].into())
  };
  let edge_style = crate::helpers::call(
    "Directive",
    vec![
      crate::helpers::call1("Opacity", Expr::Real(0.7)),
      crate::helpers::call(
        "Hue",
        vec![Expr::Real(0.6), Expr::Real(0.7), Expr::Real(0.7)],
      ),
      crate::helpers::call1("CapForm", Expr::String("Round".to_string())),
    ],
  );
  let arrow =
    |spec: Expr| crate::helpers::call("Arrow", vec![spec, radius.clone()]);
  let curved_arrows: Vec<Expr> = curves.into_iter().map(arrow).collect();
  let edge_group = if directed {
    let spec = match pairs.as_slice() {
      [single] => Some(pair(single)),
      [] if !curved_arrows.is_empty() => None,
      _ => Some(Expr::List(pairs.iter().map(pair).collect())),
    };
    let mut group = vec![
      crate::helpers::call1(
        "Arrowheads",
        Expr::Identifier("Medium".to_string()),
      ),
      edge_style,
    ];
    group.extend(spec.map(arrow));
    group.extend(curved_arrows);
    group
  } else {
    let mut arrows = Vec::with_capacity(curved_arrows.len() + 1);
    if !pairs.is_empty() || curved_arrows.is_empty() {
      arrows.push(arrow(Expr::List(pairs.iter().map(pair).collect())));
    }
    arrows.extend(curved_arrows);
    vec![
      edge_style,
      crate::helpers::call1("Arrowheads", Expr::Real(0.0)),
      Expr::List(arrows.into()),
    ]
  };
  let mut vertex_group = vec![crate::helpers::call(
    "Directive",
    vec![
      crate::helpers::call(
        "Hue",
        vec![Expr::Real(0.6), Expr::Real(0.5), Expr::Real(1.0)],
      ),
      crate::helpers::call1(
        "EdgeForm",
        crate::helpers::call(
          "Directive",
          vec![
            crate::helpers::call1("GrayLevel", Expr::Integer(0)),
            crate::helpers::call1("Opacity", Expr::Real(0.7)),
          ],
        ),
      ),
    ],
  )];
  vertex_group.extend((1..=vertices.len()).map(|i| {
    crate::helpers::call("Disk", vec![Expr::Integer(i as i128), radius.clone()])
  }));
  let points: Vec<Expr> = coords
    .iter()
    .map(|&(x, y)| Expr::List(vec![Expr::Real(x), Expr::Real(y)].into()))
    .collect();
  let complex = crate::helpers::call(
    "GraphicsComplex",
    vec![
      Expr::List(points.into()),
      Expr::List(
        vec![
          Expr::List(edge_group.into()),
          Expr::List(vertex_group.into()),
        ]
        .into(),
      ),
    ],
  );
  let rule = |k: &str, v: Expr| Expr::Rule {
    pattern: Box::new(Expr::Identifier(k.to_string())),
    replacement: Box::new(v),
  };
  Some(crate::helpers::call(
    "Graphics",
    vec![
      complex,
      Expr::List(
        vec![
          rule(
            "FormatType",
            Expr::Identifier("TraditionalForm".to_string()),
          ),
          rule("FrameTicks", Expr::Identifier("None".to_string())),
        ]
        .into(),
      ),
    ],
  ))
}

/// A vertex label of the pre-version-6 graph drawings (`GraphPlot` with
/// `VertexLabeling -> True`, `GraphUtilities\`ExpressionTreePlot`):
/// `Text[Framed[label, {Background -> …, FrameStyle -> …, FrameMargins ->
/// Automatic}], at]`, `at` being a point or a `GraphicsComplex` index.
pub fn framed_vertex_label(label: Expr, at: Expr) -> Expr {
  use crate::helpers::{call, rule_expr};
  let rgb = |r: f64, g: f64, b: f64| {
    let c = |v: f64| {
      if v == 0.0 || v == 1.0 {
        Expr::Integer(v as i128)
      } else {
        Expr::Real(v)
      }
    };
    call("RGBColor", vec![c(r), c(g), c(b)])
  };
  call(
    "Text",
    vec![
      call(
        "Framed",
        vec![
          label,
          Expr::List(
            vec![
              rule_expr(id_expr("Background"), rgb(1.0, 1.0, 0.8)),
              rule_expr(id_expr("FrameStyle"), rgb(0.94, 0.85, 0.36)),
              rule_expr(id_expr("FrameMargins"), id_expr("Automatic")),
            ]
            .into(),
          ),
        ],
      ),
      at,
    ],
  )
}

/// The picture of Wolfram's pre-version-6 `GraphPlot`, which it still
/// draws when the `Method` list carries one of that implementation's
/// suboptions (`MaxIterations`, `"Rotation"`): `Graphics[Annotation[
/// GraphicsComplex[coords, {{RGBColor[0.5, 0, 0], Line[edges]}, vertices},
/// {}], VertexCoordinateRules -> coords], opts]`, with the coordinates
/// shifted to start at 0 and the edges in their given order. Vertices are
/// `Tooltip[Point[i], v]`, or framed labels under `VertexLabeling -> True`.
/// Demonstrations read the layout back from the annotation
/// (`VertexCoordinateRules /. g[[1, 2]]`).
pub fn pre_v6_graph_plot(
  vertices: &[Expr],
  edges: &[Expr],
  coords: &[(f64, f64)],
  vertex_labeling: bool,
  opts: Vec<Expr>,
) -> Option<Expr> {
  use crate::helpers::{call, call1, rule_expr};
  if coords.len() != vertices.len() || vertices.is_empty() {
    return None;
  }
  let index_of = |v: &Expr| {
    vertices
      .iter()
      .position(|u| crate::evaluator::pattern_matching::expr_equal(u, v))
  };
  let mut lines = Vec::with_capacity(edges.len());
  for e in edges {
    let (a, b, _) = edge_endpoints(e)?;
    let (i, j) = (index_of(&a)? + 1, index_of(&b)? + 1);
    lines.push(Expr::List(
      vec![Expr::Integer(i as i128), Expr::Integer(j as i128)].into(),
    ));
  }
  let (min_x, min_y) = coords
    .iter()
    .fold((f64::INFINITY, f64::INFINITY), |(mx, my), &(x, y)| {
      (mx.min(x), my.min(y))
    });
  let points = Expr::List(
    coords
      .iter()
      .map(|&(x, y)| {
        Expr::List(vec![Expr::Real(x - min_x), Expr::Real(y - min_y)].into())
      })
      .collect(),
  );
  let rgb = |r: f64, g: f64, b: f64| {
    let c = |v: f64| {
      if v == 0.0 || v == 1.0 {
        Expr::Integer(v as i128)
      } else {
        Expr::Real(v)
      }
    };
    call("RGBColor", vec![c(r), c(g), c(b)])
  };
  let vertex_group: Vec<Expr> = if vertex_labeling {
    vertices
      .iter()
      .enumerate()
      .map(|(i, v)| {
        framed_vertex_label(v.clone(), Expr::Integer(i as i128 + 1))
      })
      .collect()
  } else {
    std::iter::once(rgb(0.0, 0.0, 0.7))
      .chain(vertices.iter().enumerate().map(|(i, v)| {
        call(
          "Tooltip",
          vec![call1("Point", Expr::Integer(i as i128 + 1)), v.clone()],
        )
      }))
      .collect()
  };
  let complex = call(
    "GraphicsComplex",
    vec![
      points.clone(),
      Expr::List(
        vec![
          Expr::List(
            vec![
              // Unlike the vertex colors, Wolfram writes this one in reals.
              call(
                "RGBColor",
                vec![Expr::Real(0.5), Expr::Real(0.0), Expr::Real(0.0)],
              ),
              call1("Line", Expr::List(lines.into())),
            ]
            .into(),
          ),
          Expr::List(vertex_group.into()),
        ]
        .into(),
      ),
      Expr::List(vec![].into()),
    ],
  );
  let mut args = vec![call(
    "Annotation",
    vec![complex, rule_expr(id_expr("VertexCoordinateRules"), points)],
  )];
  args.extend(opts);
  Some(call("Graphics", args))
}

/// Render a Graph[{vertices}, {edges}, options...] expression to SVG
/// via the Graphics pipeline, using petgraph as the underlying data structure.
pub fn graph_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  graph_render(args, None, false)
}

/// `GraphPlot`'s rendered picture of a Graph: drawn as [`graph_ast`] draws
/// it, but in Wolfram's plot units — a computed layout has edges 1 long on
/// average and starts at the origin — so graphics `Show`n with it, and the
/// rendering functions it calls, share its coordinates.
pub fn graph_plot_render(args: &[Expr]) -> Result<Expr, InterpreterError> {
  graph_render(args, None, true)
}

/// `GraphPlot`'s symbolic picture of a Graph (see [`legacy_graph_plot`]),
/// laid out exactly as [`graph_ast`] would draw it.
pub fn graph_plot_ast(
  args: &[Expr],
  directed: bool,
) -> Result<Expr, InterpreterError> {
  graph_render(args, Some(directed), true)
}

/// `legacy_plot` asks for `GraphPlot`'s GraphicsComplex form (with the
/// edge directedness it should show) instead of the rendered graph.
/// `plot_units` puts a computed layout in `GraphPlot`'s units (see
/// [`graph_plot_render`]).
fn graph_render(
  args: &[Expr],
  legacy_plot: Option<bool>,
  plot_units: bool,
) -> Result<Expr, InterpreterError> {
  // A `Graph` restored via `Uncompress[Compress[…]]` packs every option
  // into one trailing list argument (`Graph[verts, edges, {opt1, opt2,
  // …}]`) instead of the public constructor's variadic trailing rules
  // (`Graph[verts, edges, opt1, opt2, …]`) — split it back out first so
  // the options loop below (which walks `args[2..]` as one rule per
  // argument) sees them.
  let args = &splice_option_lists(args)[..];
  if args.len() < 2 {
    return Ok(unevaluated("Graph", args));
  }

  let vertices = match &args[0] {
    Expr::List(v) => v.clone(),
    _ => {
      return Ok(unevaluated("Graph", args));
    }
  };

  let raw_edges = match &args[1] {
    Expr::List(e) => e.clone(),
    _ => {
      return Ok(unevaluated("Graph", args));
    }
  };
  // A `Graph` restored via `Uncompress[Compress[…]]` keeps Mathematica's
  // internal edge encoding rather than the public `UndirectedEdge`/
  // `DirectedEdge` list — normalize it to the latter before anything below
  // (which only ever looks for edge objects) sees it.
  let raw_edges: crate::ExprList =
    normalize_internal_edge_list(&vertices, &raw_edges)
      .map(Into::into)
      .unwrap_or(raw_edges);

  let n = vertices.len();
  if n == 0 {
    return Ok(unevaluated("Graph", args));
  }

  // Parse options from remaining args. A named `GraphStyle` contributes
  // base settings ahead of them, so options given directly override it.
  let theme = args[2..].iter().find_map(|o| {
    match crate::evaluator::dispatch::list_operations::as_rule(o) {
      Some((Expr::Identifier(n), Expr::String(s))) if n == "GraphStyle" => {
        GraphTheme::named(s)
      }
      _ => None,
    }
  });
  let themed_options: Vec<Expr>;
  let options: &[Expr] = match &theme {
    Some(theme) => {
      themed_options = theme
        .base_options()
        .into_iter()
        .chain(args[2..].iter().cloned())
        .collect();
      &themed_options
    }
    None => &args[2..],
  };
  // A theme's vertex markers keep one size in printer's points, however
  // the layout is scaled; an explicit `VertexSize` sizes them as usual.
  let mut vertex_points = theme.as_ref().and_then(|t| t.vertex_points);
  let mut vertex_style: Option<Vec<Expr>> = None;
  let mut edge_style: Option<Color> = None;
  // The rest of a plain `EdgeStyle` (`Dashed`, `Thick`, …), for every edge.
  let mut edge_style_directives: Vec<Expr> = Vec::new();
  // Per-part overrides from the rule form of the style options
  // (`VertexStyle -> {v -> Red, …}`, `EdgeStyle -> {u <-> v -> Red, …}`).
  // They are applied by wrapping the affected vertex/edge in `Style[…]`
  // below, which is the same path a hand-written `Style[v, Red]` takes.
  let mut vertex_style_rules: Vec<(Expr, Expr)> = Vec::new();
  let mut edge_style_rules: Vec<(Expr, Expr)> = Vec::new();
  // `EdgeShapeFunction -> …`: the shape every edge is drawn with, plus
  // the per-edge overrides of the rule-list form.
  let mut edge_shape: Option<EdgeShape> = None;
  let mut edge_shape_rules: Vec<(Expr, EdgeShape)> = Vec::new();
  // `GraphPlot`'s legacy `EdgeRenderingFunction` names an edge as the
  // plain list `{u, v}` rather than as an edge object.
  let mut edge_arg_as_list = false;
  // `EdgeLabels -> {edge -> label, …}`; `GraphPlot`'s legacy
  // `EdgeRenderingFunction` receives the label as its third argument.
  let mut edge_labels: Vec<(Expr, Expr)> = Vec::new();
  let mut edge_weights: Option<Vec<Expr>> = None;
  let mut edge_labels_from_weights = false;
  // `VertexLabelStyle -> style`: the directives every vertex label is
  // drawn with. Given twice, the first setting wins, as for any option.
  let mut vertex_label_style: Option<Vec<Expr>> = None;
  // `EdgeLabelStyle -> style` / `{edge -> style, …}`: the directives
  // of every edge label, and of the labels of individual edges.
  let mut edge_label_style: Option<LabelStyles> = None;
  let mut vertex_labels = false;
  // `VertexLabels -> {v -> label, …}` names the label of individual
  // vertices; a bare spec (`"Name"`, `Placed[…]`) applies to all of them.
  let mut vertex_label_rules: Vec<(Expr, Expr)> = Vec::new();
  let mut vertex_label_default: Option<Expr> = None;
  let name_label_spec = str_expr("Name");
  // `EdgeLabeling -> False` (GraphPlot's legacy switch) hides the labels.
  let mut edge_labeling = true;
  let mut vertex_shape: Option<String> = None;
  let mut vertex_shape_name_rules: Vec<(Expr, String)> = Vec::new();
  // `VertexShapeFunction -> f` with a function draws each vertex as
  // `f[{x, y}, name, {w, h}]`; the vertex label (if any) is still added.
  let mut vertex_shape_func: Option<Expr> = None;
  // `VertexShape -> {v -> graphic, …}` (plus an optional bare default
  // applying to every vertex the list doesn't name) replaces a vertex's
  // default disk marker with an arbitrary picture — e.g. a Demonstration
  // that nests one small `Graph[…]` inside each node of a larger one.
  let mut vertex_shape_default: Option<Expr> = None;
  let mut vertex_shape_rules: Vec<(Expr, Expr)> = Vec::new();
  // `VertexRenderingFunction -> f` hands the drawing of each vertex to
  // `f`, applied as `f[{x, y}, name]`.
  let mut vertex_render: Option<VertexRender> = None;
  let mut vertex_size_default: Option<VertexSize> = None;
  let mut vertex_size_rules: Vec<(Expr, VertexSize)> = Vec::new();
  let mut plot_label: Option<Expr> = None;
  // `GraphLayout -> …`: which embedding to compute (see [`LayoutChoice`]).
  let mut layout_choice = LayoutChoice::default();
  // `VertexCoordinates -> {{x, y}, …}`, one pair per vertex in order,
  // fixes the layout outright instead of computing one.
  let mut explicit_coordinates: Option<Vec<(f64, f64)>> = None;
  // `VertexCoordinates -> {v -> {x, y}, …}`: the position of each vertex
  // the rules name. Vertices they leave out keep the computed layout's
  // position, as in `GraphEmbedding`.
  let mut coordinate_rules: Option<Vec<Option<(f64, f64)>>> = None;
  // `PlotRange -> {{x0, x1}, {y0, y1}}`: the window of the coordinate
  // plane to show: in the caller's `VertexCoordinates` units, or for a
  // computed layout in Wolfram's embedding units (edges 1 long on average,
  // the lowest coordinates at 0).
  let mut explicit_range: Option<((f64, f64), (f64, f64))> = None;
  let mut draw_directed = true;
  let mut image_size: Option<Expr> = None;
  let mut image_padding: Option<Expr> = None;
  // `AspectRatio -> r` sets the picture's height-to-width ratio, as it does
  // for `Graphics`; left out, the drawing's own extent decides.
  let mut aspect_ratio: Option<Expr> = None;
  let mut background: Option<Expr> = None;
  // `BaseStyle -> spec` is the style every label of the picture starts
  // from, as it is for `Graphics`.
  let mut base_style: Option<Expr> = None;
  // `Prolog` / `Epilog`: graphics drawn under / over the graph, written in
  // the caller's own coordinates (the ones `VertexCoordinates` uses).
  let mut prolog: Option<Expr> = None;
  let mut epilog: Option<Expr> = None;
  // `MultiedgeStyle -> d` spreads the edges joining the same two vertices
  // apart by `d` times their length (`None` draws them on top of each
  // other); `Automatic` keeps a small default spread.
  let mut multiedge_spread: Option<f64> = None;
  // `SelfLoopStyle -> None` (`GraphPlot`'s legacy option) leaves every
  // self-loop out of the drawing.
  let mut draw_self_loops = true;
  // `GraphHighlight -> {part, …}`: the vertices and edges drawn in the
  // highlight look that `GraphHighlightStyle -> style` names.
  let mut graph_highlight: Vec<Expr> = Vec::new();
  let mut graph_highlight_style: Option<Expr> = None;

  for opt in options {
    // A rule restored via `Uncompress` reconstructs as a plain
    // `Rule[pattern, replacement]` `FunctionCall`, not the dedicated
    // `Expr::Rule` the parser produces for literal `->` syntax — matched
    // uniformly by the shared `as_rule`.
    if let Some((pattern, replacement)) =
      crate::evaluator::dispatch::list_operations::as_rule(opt)
      && let Expr::Identifier(oname) = pattern
    {
      match oname.as_str() {
        "VertexStyle" => {
          let (rules, directives) = split_style_rules(replacement);
          vertex_style_rules.extend(rules);
          if !directives.is_empty() {
            vertex_style = Some(directives);
          }
        }
        "EdgeStyle" => {
          let (rules, directives) = split_style_rules(replacement);
          edge_style_rules.extend(rules);
          if !directives.is_empty() {
            edge_style = directives.iter().find_map(parse_color);
            edge_style_directives = directives
              .into_iter()
              .filter(|d| parse_color(d).is_none())
              .collect();
          }
        }
        "EdgeWeight" => {
          if let Expr::List(items) = replacement {
            edge_weights = Some(items.to_vec());
          }
        }
        // `EdgeLabels -> "EdgeWeight"` labels every edge with its weight.
        "EdgeLabels" if matches!(replacement, Expr::String(s) if s == "EdgeWeight") =>
        {
          edge_labels_from_weights = true;
        }
        "EdgeLabels" => {
          if let Expr::List(items) = replacement {
            for item in items {
              if let Some((e, l)) =
                crate::evaluator::dispatch::list_operations::as_rule(item)
              {
                edge_labels.push((e.clone(), l.clone()));
              }
            }
          }
        }
        "VertexLabels" => {
          let specs: &[Expr] = match replacement {
            Expr::List(items) => items,
            other => std::slice::from_ref(other),
          };
          for spec in specs {
            if matches!(spec, Expr::Identifier(s) if s == "All") {
              vertex_labels = true;
              continue;
            }
            match crate::evaluator::dispatch::list_operations::as_rule(spec) {
              Some((target, label)) => {
                vertex_label_rules.push((target.clone(), label.clone()));
              }
              None => vertex_label_default = Some(spec.clone()),
            }
          }
        }
        "VertexLabelStyle" if vertex_label_style.is_none() => {
          vertex_label_style = Some(rule_directives(replacement));
        }
        "EdgeLabelStyle" if edge_label_style.is_none() => {
          let (rules, directives) = split_style_rules(replacement);
          edge_label_style = Some(LabelStyles {
            all: directives.iter().flat_map(rule_directives).collect(),
            rules: rules
              .into_iter()
              .map(|(edge, style)| (edge, rule_directives(&style)))
              .collect(),
          });
        }
        // `VertexLabeling -> True/False`: `GraphPlot`'s own legacy option
        // (predating `Graph`'s `VertexLabels -> "Name"`) for turning each
        // vertex's name into a label next to it.
        // `VertexLabeling -> Tooltip` shows each name only on hovering
        // its vertex, as `VertexLabels -> Placed["Name", Tooltip]` does.
        "VertexLabeling" => match replacement {
          Expr::Identifier(s) if s == "Tooltip" => {
            vertex_labels = false;
            vertex_label_default.get_or_insert_with(|| {
              call("Placed", vec![str_expr("Name"), id_expr("Tooltip")])
            });
          }
          other => {
            vertex_labels = matches!(other, Expr::Identifier(s) if s == "True");
          }
        },
        "EdgeLabeling" => {
          edge_labeling =
            !matches!(replacement, Expr::Identifier(s) if s == "False");
        }
        // A shape name, a function, or `{v -> name, …}` per vertex.
        "VertexShapeFunction" => match replacement {
          Expr::String(s) => vertex_shape = Some(s.clone()),
          Expr::Identifier(s) if s == "None" || s == "Automatic" => {}
          Expr::List(_) => {
            let (rules, defaults) = split_style_rules(replacement);
            for (v, s) in rules {
              if let Expr::String(s) = &s {
                vertex_shape_name_rules.push((v, s.clone()));
              }
            }
            if let Some(Expr::String(s)) = defaults.first() {
              vertex_shape = Some(s.clone());
            }
          }
          other => vertex_shape_func = Some(other.clone()),
        },
        "VertexShape" => {
          let (rules, directives) = split_style_rules(replacement);
          vertex_shape_rules = rules;
          vertex_shape_default = directives.into_iter().next();
        }
        "VertexRenderingFunction" => {
          // `Automatic` keeps the default vertex drawing.
          vertex_render = match replacement {
            Expr::Identifier(s) if s == "Automatic" => None,
            Expr::Identifier(s) if s == "None" => Some(VertexRender::Hidden),
            other => Some(VertexRender::Func(other.clone())),
          };
        }
        // `VertexSize -> s` (every vertex), `{v -> s, …}` (per vertex, with
        // an optional bare default in the list).
        "VertexSize" => {
          vertex_points = None;
          let (rules, defaults) = split_style_rules(replacement);
          // A whole `{"Scaled", s}` is one size, not a list of defaults.
          if let Some(d) = parse_vertex_size(replacement)
            .or_else(|| defaults.first().and_then(parse_vertex_size))
          {
            vertex_size_default = Some(d);
          }
          vertex_size_rules.extend(
            rules
              .into_iter()
              .filter_map(|(v, s)| parse_vertex_size(&s).map(|s| (v, s))),
          );
        }
        "PlotLabel" => {
          // Ignore PlotLabel -> None / PlotLabel -> Null so that defaults
          // don't accidentally render an empty label.
          let is_none = matches!(
            replacement,
            Expr::Identifier(s) if s == "None" || s == "Null"
          );
          if !is_none {
            plot_label = Some(replacement.clone());
          }
        }
        // `GraphLayout -> "LayeredDigraphEmbedding"` (optionally with an
        // `"Orientation"` sub-option) stacks the vertices in layers by
        // distance from a root instead of spreading them on a circle.
        // This is the embedding `LayeredGraphPlot` / `TreePlot` ask for.
        "GraphLayout" => {
          layout_choice = LayoutChoice::from_option(replacement);
        }
        "VertexCoordinates" => {
          if let Expr::List(items) = replacement {
            let (rules, rest) = split_style_rules(replacement);
            if !rules.is_empty() && rest.is_empty() {
              coordinate_rules = Some(vertex_rule_points(&vertices, &rules));
            } else {
              let pts: Option<Vec<(f64, f64)>> =
                items.iter().map(expr_to_point).collect();
              if let Some(pts) = pts
                && pts.len() == n
              {
                explicit_coordinates = Some(pts);
              }
            }
          }
        }
        // `GraphPlot`'s legacy spelling: `{vertex -> {x, y}, …}`, in any
        // order. It only applies when every vertex is placed.
        "VertexCoordinateRules" => {
          let (rules, _) = split_style_rules(replacement);
          let pts: Option<Vec<(f64, f64)>> =
            vertex_rule_points(&vertices, &rules).into_iter().collect();
          if pts.is_some() {
            explicit_coordinates = pts;
          }
        }
        // `EdgeShapeFunction -> f` hands the drawing of each edge to `f`,
        // which is applied as `f[{pt, …}, edge]` and returns the graphics
        // to use in place of the default line or arrow. `EdgeRenderingFunction`
        // is `GraphPlot`'s older name for the same option (predating `Graph`),
        // kept alive by Demonstrations authored before `Graph` existed.
        "EdgeShapeFunction" | "EdgeRenderingFunction" => {
          let (shape, rules) = parse_edge_shape(replacement);
          if let Some(shape) = shape {
            edge_shape = Some(shape);
          }
          edge_shape_rules.extend(rules);
          edge_arg_as_list = oname == "EdgeRenderingFunction";
        }
        // `DirectedEdges -> False` says how the edges are *drawn*: as
        // plain lines rather than arrows. The underlying edges keep their
        // direction, which is what the layering reads.
        "DirectedEdges" => {
          if matches!(replacement, Expr::Identifier(s) if s == "False") {
            draw_directed = false;
          }
        }
        "ImageSize" => {
          image_size = Some(replacement.clone());
        }
        // `ImagePadding -> p` is the blank margin around the drawing, as
        // for any graphic.
        "ImagePadding" => {
          image_padding = Some(replacement.clone());
        }
        // Like any option, the first setting given wins.
        "AspectRatio" if aspect_ratio.is_none() => {
          aspect_ratio = Some(replacement.clone());
        }
        // `Background -> color` fills the panel behind the drawing, as it
        // does for `Graphics`.
        "Background" => {
          background = Some(replacement.clone());
        }
        "BaseStyle" if base_style.is_none() => {
          base_style = Some(replacement.clone());
        }
        "Prolog" => prolog = Some(replacement.clone()),
        "Epilog" => epilog = Some(replacement.clone()),
        "GraphHighlight" => {
          graph_highlight = match replacement {
            Expr::List(items) => items.to_vec(),
            Expr::Identifier(s) if s == "None" => Vec::new(),
            other => vec![other.clone()],
          };
        }
        "GraphHighlightStyle" => {
          graph_highlight_style = Some(replacement.clone());
        }
        "SelfLoopStyle" => {
          draw_self_loops =
            !matches!(replacement, Expr::Identifier(s) if s == "None");
        }
        "MultiedgeStyle" => {
          multiedge_spread = match replacement {
            // `False` is `GraphPlot`'s older spelling of `None`.
            Expr::Identifier(s) if s == "None" || s == "False" => Some(0.0),
            other => crate::functions::graphics::expr_to_f64(other)
              .filter(|d| d.is_finite() && *d >= 0.0),
          };
        }
        // A single number `r` is the window `{{-r, r}, {-r, r}}`.
        "PlotRange"
          if let Some(r) =
            crate::functions::graphics::expr_to_f64(replacement)
            && r > 0.0 =>
        {
          explicit_range = Some(((-r, r), (-r, r)));
        }
        "PlotRange" => {
          if let Expr::List(axes) = replacement
            && let [xs, ys] = &axes[..]
            && let (Some(x), Some(y)) = (expr_to_point(xs), expr_to_point(ys))
            && x.1 > x.0
            && y.1 > y.0
          {
            explicit_range = Some((x, y));
          }
        }
        _ => {}
      }
    }
  }

  if edge_labels_from_weights && let Some(weights) = &edge_weights {
    for (edge, weight) in raw_edges.iter().zip(weights) {
      edge_labels.push((unwrap_edge_wrappers(edge).0.clone(), weight.clone()));
    }
  }

  if !graph_highlight.is_empty() {
    apply_graph_highlight(
      &vertices,
      &raw_edges,
      &graph_highlight,
      graph_highlight_style.as_ref(),
      &mut vertex_style_rules,
      &mut edge_style_rules,
      &mut vertex_shape_name_rules,
    );
  }

  // Fold the rule form of VertexStyle / EdgeStyle into `Style[…]`
  // wrappers so the renderer only ever has to look at one place for a
  // per-part style. A rule wins over a wrapper already on the part.
  let vertices: Vec<Expr> = if vertex_style_rules.is_empty() {
    vertices.to_vec()
  } else {
    vertices
      .iter()
      .map(|v| apply_style_rule(v, &vertex_style_rules, vertex_matches_rule))
      .collect()
  };
  let raw_edges: Vec<Expr> = if edge_style_rules.is_empty() {
    raw_edges.to_vec()
  } else {
    raw_edges
      .iter()
      .map(|e| apply_style_rule(e, &edge_style_rules, same_edge))
      .collect()
  };

  // Build petgraph for rendering
  let (graph, index_map) = build_render_graph(&vertices, &raw_edges);

  // Compute vertex positions. A layered embedding was asked for by name;
  // otherwise, for a single weakly-connected component we keep the simple
  // circular embedding, and for multi-component graphs each component is
  // laid out independently (force-directed when large enough) and the
  // components are packed into a grid so clusters are visible.
  let mut shown_range: Option<Expr> = None;
  // Factor that maps the caller's own coordinate units onto the internal
  // diameter-2 scale (1 when the layout is ours to choose).
  let mut coord_scale = 1.0_f64;
  // Center of the caller's coordinates, mapped to the origin.
  let mut coord_center = (0.0_f64, 0.0_f64);
  if explicit_coordinates.is_none()
    && let Some(points) = coordinate_rules
    && points.iter().any(Option::is_some)
  {
    explicit_coordinates = if points.iter().all(Option::is_some) {
      points.into_iter().collect()
    } else {
      layout_choice.plain_lines = !draw_directed || legacy_plot == Some(false);
      let computed = layout_choice.positions(&graph, &index_map);
      Some(
        points
          .into_iter()
          .zip(computed)
          .map(|(given, auto)| given.unwrap_or(auto))
          .collect(),
      )
    };
  }
  let layout_is_computed = explicit_coordinates.is_none();
  let positions: Vec<(f64, f64)> = if let Some(pts) = explicit_coordinates {
    if let Some(((x0, x1), (y0, y1))) = explicit_range {
      // Keep the caller's window: map it onto the same diameter-2 scale
      // the heuristics expect, so points keep their place within it.
      let scale = 2.0 / (x1 - x0).max(y1 - y0);
      coord_scale = scale;
      let (cx, cy) = (f64::midpoint(x0, x1), f64::midpoint(y0, y1));
      coord_center = (cx, cy);
      // The picture is drawn in the caller's units (see the end).
      let pair =
        |a: f64, b: f64| Expr::List(vec![Expr::Real(a), Expr::Real(b)].into());
      shown_range = Some(rule_expr(
        id_expr("PlotRange"),
        Expr::List(vec![pair(x0, x1), pair(y0, y1)].into()),
      ));
      pts
        .into_iter()
        .map(|(x, y)| ((x - cx) * scale, (y - cy) * scale))
        .collect()
    } else {
      let (pts, scale, center) = normalize_explicit_positions(pts);
      coord_scale = scale;
      coord_center = center;
      pts
    }
  } else {
    // `GraphPlot` drawing undirected lines (a rule list's plot) lays out
    // the undirected graph.
    layout_choice.plain_lines = !draw_directed || legacy_plot == Some(false);
    let pts = layout_choice.positions(&graph, &index_map);
    // `GraphPlot` reports its layout with edges 1 long on average, moved
    // to the origin; the drawing keeps the internal scale and maps back.
    // The components of a disconnected graph are packed in plot units
    // already, below and right of the origin: Wolfram reports them there.
    // So is a radial drawing, which has its own scale (see
    // [`unit_rms_edge`]).
    // An explicit `PlotRange` over a computed layout is a window onto
    // Wolfram's embedding, which uses those same units: the drawing is
    // handed back in them so the window shows the part of the graph it
    // names.
    let embedding_units = plot_units || explicit_range.is_some();
    if embedding_units && layout_choice.is_in_plot_units(&graph) {
      coord_scale = 1.0;
      coord_center = (0.0, 0.0);
    } else if embedding_units {
      let lengths: Vec<f64> = graph
        .edge_references()
        .map(|e| {
          let (p, q) = (pts[e.source().index()], pts[e.target().index()]);
          ((p.0 - q.0).powi(2) + (p.1 - q.1).powi(2)).sqrt()
        })
        .filter(|d| *d > 1e-12)
        .collect();
      if !lengths.is_empty() {
        let mean = lengths.iter().sum::<f64>() / lengths.len() as f64;
        let low = |f: fn(&(f64, f64)) -> f64| {
          pts.iter().map(f).fold(f64::INFINITY, f64::min)
        };
        coord_scale = mean;
        coord_center = (-low(|p| p.0) / mean, -low(|p| p.1) / mean);
      }
    }
    if let Some(((x0, x1), (y0, y1))) = explicit_range {
      let pair =
        |a: f64, b: f64| Expr::List(vec![Expr::Real(a), Expr::Real(b)].into());
      shown_range = Some(rule_expr(
        id_expr("PlotRange"),
        Expr::List(vec![pair(x0, x1), pair(y0, y1)].into()),
      ));
    }
    pts
  };
  // `AspectRatio -> r` over a computed layout reshapes the layout itself:
  // the embedding is stretched to the asked height-to-width ratio and the
  // picture then keeps its natural proportions, so the vertex markers stay
  // round (stretching the finished picture instead smeared them into
  // ellipses). The picture's window is then cut to the same ratio around
  // the layout (see the end), which also gives a layout with no width or
  // no height — a single chain — its room.
  let layout_aspect = aspect_ratio
    .as_ref()
    .filter(|_| layout_is_computed)
    .and_then(crate::functions::math_ast::try_eval_to_f64)
    .filter(|ratio| *ratio > 0.0);
  let positions = match layout_aspect {
    Some(ratio) => stretch_layout_to_aspect_ratio(positions, ratio),
    None => positions,
  };
  // The caller's units of an internal point, and the transform taking
  // graphics drawn in the caller's units onto the internal scale.
  let to_caller = |(x, y): (f64, f64)| {
    (
      snap_coord(x / coord_scale + coord_center.0),
      snap_coord(y / coord_scale + coord_center.1),
    )
  };
  let transformed = coord_scale != 1.0 || coord_center != (0.0, 0.0);
  let pair =
    |a: f64, b: f64| Expr::List(vec![Expr::Real(a), Expr::Real(b)].into());
  let to_internal =
    |layer: Expr| to_internal_units(layer, coord_scale, coord_center);
  if let Some(directed) = legacy_plot {
    // The picture keeps the caller's own `VertexCoordinates` units.
    let coords: Vec<(f64, f64)> =
      positions.iter().map(|&p| to_caller(p)).collect();
    if let Some(plot) =
      legacy_graph_plot(&vertices, &raw_edges, &coords, directed)
    {
      return Ok(plot);
    }
  }

  // Vertex radii. Wolfram's automatic size depends only on the larger
  // extent of the layout (in the caller's units); `VertexSize` sizes are
  // fractions of the smallest distance between two vertices or, for
  // `{"Scaled", s}`, of that larger extent.
  let min_dist = positions
    .iter()
    .enumerate()
    .flat_map(|(i, &(x1, y1))| {
      positions[i + 1..]
        .iter()
        .map(move |&(x2, y2)| ((x2 - x1).powi(2) + (y2 - y1).powi(2)).sqrt())
    })
    .filter(|d| *d > 1e-12)
    .fold(f64::INFINITY, f64::min);
  let layout_extent = layout_max_extent(&positions);
  // The mean length of the edges between distinct vertices, which bounds
  // the size of a self-loop.
  let mean_edge_length = {
    let lengths: Vec<f64> = graph
      .edge_references()
      .filter(|e| e.source() != e.target())
      .map(|e| {
        let (p, q) =
          (positions[e.source().index()], positions[e.target().index()]);
        (p.0 - q.0).hypot(p.1 - q.1)
      })
      .filter(|d| *d > 1e-12)
      .collect();
    (!lengths.is_empty())
      .then(|| lengths.iter().sum::<f64>() / lengths.len() as f64)
  };
  let layout_center = {
    let (sx, sy) = positions
      .iter()
      .fold((0.0, 0.0), |(a, b), &(x, y)| (a + x, b + y));
    let k = positions.len().max(1) as f64;
    (sx / k, sy / k)
  };
  let auto_radius = if layout_extent > 0.0 {
    wl_vertex_radius(layout_extent / coord_scale) * coord_scale
  } else {
    wl_vertex_radius(1.0)
  };
  let size_radius = |size: &VertexSize| -> f64 {
    let reference = |frac: f64| {
      if min_dist.is_finite() {
        frac * min_dist / 2.0
      } else {
        auto_radius
      }
    };
    match *size {
      VertexSize::Relative(s) => reference(s),
      VertexSize::Scaled(s) if layout_extent > 0.0 => s * layout_extent / 2.0,
      VertexSize::Scaled(_) => auto_radius,
    }
  };
  let vertex_radius = vertex_size_default
    .as_ref()
    .map_or(auto_radius, size_radius);
  let explicit_vertex_size =
    vertex_size_default.is_some() || !vertex_size_rules.is_empty();
  let vertex_radii: Vec<f64> = vertices
    .iter()
    .map(|v| {
      vertex_size_rules
        .iter()
        .find(|(target, _)| vertex_matches_rule(v, target))
        .map_or(vertex_radius, |(_, s)| size_radius(s))
    })
    .collect();

  // Build Graphics primitives
  let mut primitives: Vec<Expr> = Vec::new();

  // --- Draw edges ---
  // Wolfram's edge style: `Directive[Opacity[0.7], Hue[0.6, 0.7, 0.7],
  // CapForm["Round"]]`, with an `EdgeStyle` color replacing the hue.
  let default_edge_color = Color::new(0.21, 0.406, 0.7);
  let default_applied_edge_color =
    *edge_style.as_ref().unwrap_or(&default_edge_color);
  // A directed edge's head is `Arrowheads[Medium]`, a fixed 12 points,
  // in a small graph. A graph of more than 20 vertices, or one whose
  // vertices are small against its width, gets a head 2.5 vertex radii
  // long instead (measured from wolframscript's `Show[graph]`).
  let width = {
    let (lo, hi) = positions
      .iter()
      .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), &(x, _)| {
        (lo.min(x), hi.max(x))
      });
    hi - lo
  };
  let relative_head = 2.5 * vertex_radius / width;
  primitives.push(call1(
    "Arrowheads",
    if width > 0.0
      && relative_head.is_finite()
      && (vertices.len() > 20 || relative_head < 0.0225)
    {
      Expr::Real(relative_head)
    } else {
      Expr::Identifier("Medium".into())
    },
  ));
  primitives.push(call1("Opacity", Expr::Real(0.7)));
  primitives.push(default_applied_edge_color.to_expr());
  primitives.push(call1("CapForm", str_expr("Round")));
  primitives.extend(edge_style_directives.iter().cloned());

  // Group parallel (including antiparallel) non-loop edges by unordered
  // vertex pair so that multi-edges can be rendered as separate curves
  // instead of overlapping on the same straight line. The position of an
  // edge within its group determines its perpendicular offset.
  let mut parallel_groups: std::collections::HashMap<
    (usize, usize),
    Vec<petgraph::graph::EdgeIndex>,
  > = std::collections::HashMap::new();
  for edge_ref in graph.edge_references() {
    let si = edge_ref.source().index();
    let di = edge_ref.target().index();
    if si == di {
      continue;
    }
    let key = (si.min(di), si.max(di));
    parallel_groups.entry(key).or_default().push(edge_ref.id());
  }

  // How many edges joining a pair of vertices already took a label, so
  // the next parallel edge takes the next `{u -> v, label}` given for it.
  let mut edge_label_uses: std::collections::HashMap<String, usize> =
    std::collections::HashMap::new();
  // The points the self-loops are drawn along, so a window cut around
  // the layout (for an `AspectRatio`) keeps them in view.
  let mut self_loop_pts: Vec<(f64, f64)> = Vec::new();
  for edge_ref in graph.edge_references() {
    let si = edge_ref.source().index();
    let di = edge_ref.target().index();
    if si == di && !draw_self_loops {
      continue;
    }
    let edge_data = edge_ref.weight();
    let (x1, y1) = positions[si];
    let (x2, y2) = positions[di];

    // Restore the default edge color so a previous styled edge does not
    // bleed into this one; the edge's own style (if any) scopes the
    // primitives drawn for it below.
    let edge_start = primitives.len();
    primitives.push(default_applied_edge_color.to_expr());

    // `DirectedEdges -> False` draws every edge as a plain line, however
    // the edge was given.
    let edge_data = &RenderEdgeData {
      directed: edge_data.directed && draw_directed,
      ..edge_data.clone()
    };

    // The path the edge is drawn along, from one vertex boundary to the
    // other. A shape function is handed exactly these points.
    let shape_pts: Vec<(f64, f64)>;
    // The points the default rendering uses. They differ from `shape_pts`
    // only for the undirected straight edge, which has always been drawn
    // from center to center.
    let default_pts: Vec<(f64, f64)>;
    // The control point of an edge drawn as a curve, which its label
    // follows.
    let mut curve_ctrl: Option<(f64, f64)> = None;
    // The far point of a self-loop and the unit vector pointing away from
    // the vertex there, where the loop's label goes.
    let mut loop_apex: Option<((f64, f64), (f64, f64))> = None;

    if si == di {
      // Self-loop: a circular arc that starts and ends exactly on the
      // vertex boundary, pointing away from the middle of the drawing (up
      // for a vertex at the middle). Wolfram's loops are a sizeable
      // fraction of a small drawing, whatever the size of the vertex
      // marker, but stay a fraction of an edge in a large one.
      let reference = mean_edge_length.map_or(layout_extent, |edge| {
        layout_extent.min(SELF_LOOP_EDGE_RATIO / 0.1 * edge)
      });
      let loop_r = (reference * 0.1).max(vertex_radius * 1.4);
      let (mx, my) = layout_center;
      let away = if ((x1 - mx).powi(2) + (y1 - my).powi(2)).sqrt() > 1e-9 {
        (y1 - my).atan2(x1 - mx)
      } else {
        PI / 2.0
      };
      // Built pointing up (+y) around the origin, then turned to `away`.
      let (sin, cos) = (away - PI / 2.0).sin_cos();
      let place = |(lx, ly): (f64, f64)| {
        (x1 + lx * cos - ly * sin, y1 + lx * sin + ly * cos)
      };
      let gap_half = 0.45_f64;
      let start_angle = -PI / 2.0 + gap_half;
      let end_angle = -PI / 2.0 - gap_half + 2.0 * PI;
      let cy = vertex_radius - loop_r * start_angle.sin();

      // The arc's ends are pulled onto the vertex circle, along the
      // direction from the vertex center.
      let attach = |angle: f64| -> (f64, f64) {
        let (lx, ly) = (loop_r * angle.cos(), cy + loop_r * angle.sin());
        let d = (lx * lx + ly * ly).sqrt();
        if d > 0.0 {
          (lx / d * vertex_radius, ly / d * vertex_radius)
        } else {
          (lx, ly)
        }
      };

      let segments = 24;
      let mut pts = Vec::with_capacity(segments + 1);
      for k in 0..=segments {
        let t = k as f64 / segments as f64;
        let angle = start_angle + t * (end_angle - start_angle);
        if k == 0 || k == segments {
          pts.push(place(attach(angle)));
        } else {
          pts.push(place((loop_r * angle.cos(), cy + loop_r * angle.sin())));
        }
      }
      loop_apex = Some((place((0.0, cy + loop_r)), (away.cos(), away.sin())));
      self_loop_pts.extend_from_slice(&pts);
      shape_pts = pts.clone();
      default_pts = pts;
    } else {
      // Determine this edge's position within its parallel group.
      // A group of size 1 → straight edge (current behavior).
      // A group of size ≥ 2 → quadratic Bézier curve with a
      // perpendicular offset that is unique to this edge's position.
      let key = (si.min(di), si.max(di));
      let group = &parallel_groups[&key];
      let k_in_group = group
        .iter()
        .position(|&id| id == edge_ref.id())
        .unwrap_or(0);
      let total = group.len();

      // Canonical perpendicular direction, computed from the low→high
      // ordering so that antiparallel edges pick the *same* perpendicular
      // axis and therefore curve on opposite physical sides automatically
      // when rendered with the actual source→target direction.
      let (lo, hi) = key;
      let (lx, ly) = positions[lo];
      let (hx, hy) = positions[hi];
      let cdx = hx - lx;
      let cdy = hy - ly;
      let clen = (cdx * cdx + cdy * cdy).sqrt().max(1e-9);
      let (perp_x, perp_y) = {
        let (px, py) = (-cdy / clen, cdx / clen);
        // `GraphLayout -> "LinearEmbedding"` always bulges upward — the
        // point of the layout is that every edge arcs to the same side of
        // the line the vertices sit on, regardless of which way each edge
        // happens to be listed — so the two perpendiculars are canonicalized
        // to the one with the non-negative y-component here.
        if layout_choice.linear && py < 0.0 {
          (-px, -py)
        } else {
          (px, py)
        }
      };

      // Offset index centered around 0. With total=2 we get [-0.5, +0.5];
      // with total=3 we get [-1, 0, +1]; etc.
      let offset_idx = k_in_group as f64 - (total as f64 - 1.0) / 2.0;
      // Parallel edges fan out by a fraction of their length: under
      // `MultiedgeStyle -> d` each curve bulges out by about `d` times the
      // length from its neighbor, so the control points sit `2 d` apart.
      // Without an explicit spread, a large bundle of parallel edges (a
      // multigraph from an integer adjacency matrix) is squeezed so its
      // outermost curves stay within a lens around the straight edge
      // instead of fanning out without bound.
      let spacing = multiedge_spread.map_or_else(
        || {
          let max_outer = clen * 0.3;
          let outer = (total as f64 - 1.0) / 2.0;
          (clen * 0.15).min(max_outer / outer.max(1.0))
        },
        |d| 2.0 * d * clen,
      );
      // A `LinearEmbedding` edge always arcs, with a height proportional to
      // how far apart its endpoints are (so a long-range pairing nests
      // visibly outside the shorter arcs it encloses) rather than the small
      // fixed spacing used to separate ordinary parallel edges.
      let offset_mag = if layout_choice.linear {
        clen / 2.0
      } else {
        offset_idx * spacing
      };

      if !layout_choice.linear && (total == 1 || offset_mag.abs() < 1e-9) {
        // Straight edge — unchanged behavior.
        let dx = x2 - x1;
        let dy = y2 - y1;
        let len = (dx * dx + dy * dy).sqrt().max(1e-9);
        let ux = dx / len;
        let uy = dy / len;
        // Edges stop at the vertex boundaries, as Wolfram's
        // `Arrow[{p, q}, r]` (with zero-size heads when undirected) does.
        let (r1, r2) = (
          vertex_radii[graph[edge_ref.source()]],
          vertex_radii[graph[edge_ref.target()]],
        );
        let sx = x1 + ux * r1;
        let sy = y1 + uy * r1;
        let ex = x2 - ux * r2;
        let ey = y2 - uy * r2;
        shape_pts = vec![(sx, sy), (ex, ey)];
        default_pts = shape_pts.clone();
      } else {
        // Curved edge: quadratic Bézier through a perpendicular-offset
        // control point. The same perp axis is used regardless of which
        // direction the edge travels, so a pair (a→b, b→a) with indices
        // 0 and 1 in the group get offsets -0.5 and +0.5 respectively
        // and render as two clearly distinct curves on opposite sides.
        let ctrl_x = f64::midpoint(x1, x2) + perp_x * offset_mag;
        let ctrl_y = f64::midpoint(y1, y2) + perp_y * offset_mag;
        curve_ctrl = Some((ctrl_x, ctrl_y));

        // Shorten each endpoint toward the control point by vertex_radius
        // so the curve starts/ends on the vertex boundary with its tangent
        // pointing into the curve.
        let shorten = |vx: f64, vy: f64| -> (f64, f64) {
          let dx = ctrl_x - vx;
          let dy = ctrl_y - vy;
          let d = (dx * dx + dy * dy).sqrt().max(1e-9);
          (vx + dx / d * vertex_radius, vy + dy / d * vertex_radius)
        };
        let (sx, sy) = shorten(x1, y1);
        let (ex, ey) = shorten(x2, y2);

        let segments = 18;
        let mut pts = Vec::with_capacity(segments + 1);
        for k in 0..=segments {
          let t = k as f64 / segments as f64;
          let omt = 1.0 - t;
          let bx = omt * omt * sx + 2.0 * omt * t * ctrl_x + t * t * ex;
          let by = omt * omt * sy + 2.0 * omt * t * ctrl_y + t * t * ey;
          pts.push((bx, by));
        }
        shape_pts = pts.clone();
        default_pts = pts;
      }
    }

    // Hand the path over to the shape function this edge was given, and
    // fall back to the plain line/arrow when it has none.
    let shape = if edge_shape.is_some() || !edge_shape_rules.is_empty() {
      let named = |idx: petgraph::graph::NodeIndex| {
        unwrap_vertex_style(&vertices[graph[idx]]).0.clone()
      };
      let edge_expr = call(
        edge_head(edge_ref.weight().directed),
        vec![named(edge_ref.source()), named(edge_ref.target())],
      );
      let legacy_edge = |e: &Expr| match e {
        Expr::FunctionCall { args, .. } if edge_arg_as_list => {
          Expr::List(args.clone())
        }
        other => other.clone(),
      };
      let label_of = |e: &Expr| {
        edge_labels
          .iter()
          .find(|(target, _)| same_edge(e, target))
          .map(|(_, label)| label.clone())
      };
      let matched = edge_shape_rules
        .iter()
        .find(|(target, _)| same_edge(&edge_expr, target))
        .map(|(_, shape)| shape);
      matched
        .or(edge_shape.as_ref())
        .map(|shape| (shape.clone(), legacy_edge(&edge_expr)))
        .map(|(shape, legacy)| {
          let label = if edge_arg_as_list {
            label_of(&edge_expr)
          } else {
            None
          };
          (shape, legacy, label)
        })
    } else {
      None
    };

    // `GraphPlot`'s legacy `EdgeRenderingFunction` is handed the edge's
    // label as its third argument and draws it itself (or not at all), so
    // the default label at the middle of the edge is left out.
    let label_drawn_by_shape = edge_arg_as_list && shape.is_some();
    match shape {
      Some((EdgeShape::Hidden, ..)) => {}
      Some((EdgeShape::Named(name, settings), ..)) => match name.as_str() {
        "Line" | "UndirectedLine" => {
          primitives.push(line_or_arrow(false, &shape_pts));
        }
        // A plain arrow with a head 4 % of the plot wide.
        "Arrow" | "DirectedLine" => {
          primitives.push(Expr::List(
            vec![
              call1(
                "Arrowheads",
                Expr::List(
                  vec![Expr::List(
                    vec![Expr::Real(0.04), Expr::Integer(1)].into(),
                  )]
                  .into(),
                ),
              ),
              line_or_arrow(true, &shape_pts),
            ]
            .into(),
          ));
        }
        "FilledArrow" | "UnfilledArrow" | "ShortFilledArrow"
        | "ShortUnfilledArrow" => {
          primitives.push(Expr::List(
            vec![named_arrowheads(&name), line_or_arrow(true, &shape_pts)]
              .into(),
          ));
        }
        // A quadratic Bézier bowing out to the left of the edge's
        // direction, its control point `Curvature/2` edge lengths off the
        // straight line (Curvature 0.3 unless given). Wolfram draws it
        // without a head even on a directed edge.
        "CurvedArc" if shape_pts.len() >= 2 => {
          let curvature = settings
            .iter()
            .find_map(|s| match s {
              Expr::Rule {
                pattern,
                replacement,
              } if matches!(pattern.as_ref(), Expr::String(n) if n == "Curvature") => {
                crate::functions::math_ast::try_eval_to_f64(replacement)
              }
              _ => None,
            })
            .unwrap_or(0.3);
          let k = curvature / 2.0;
          let ctrl_of = |a: (f64, f64), b: (f64, f64)| {
            let (dx, dy) = (b.0 - a.0, b.1 - a.1);
            (
              f64::midpoint(a.0, b.0) - dy * k,
              f64::midpoint(a.1, b.1) + dx * k,
            )
          };
          // The curve leaves each vertex toward its control point, so it
          // starts and ends on the vertex's boundary.
          let ctrl = ctrl_of((x1, y1), (x2, y2));
          let toward = |v: (f64, f64), r: f64| {
            let (tx, ty) = (ctrl.0 - v.0, ctrl.1 - v.1);
            let d = (tx * tx + ty * ty).sqrt().max(1e-12);
            (v.0 + tx / d * r, v.1 + ty / d * r)
          };
          let (r1, r2) = (
            vertex_radii[graph[edge_ref.source()]],
            vertex_radii[graph[edge_ref.target()]],
          );
          let (sa, sb) = (toward((x1, y1), r1), toward((x2, y2), r2));
          primitives.push(call1(
            "BezierCurve",
            points_expr(&[sa, ctrl_of(sa, sb), sb]),
          ));
        }
        _ => primitives.push(line_or_arrow(edge_data.directed, &default_pts)),
      },
      Some((EdgeShape::Func(f), edge_expr, label)) => {
        // The function sees the layout in the caller's own units.
        let caller_pts: Vec<(f64, f64)> =
          shape_pts.iter().map(|&p| to_caller(p)).collect();
        let pts_expr = points_expr(&caller_pts);
        let mut call_args = vec![pts_expr, edge_expr];
        call_args.extend(label);
        match crate::functions::list_helpers_ast::apply_func_to_n_args(
          &f, &call_args,
        ) {
          // The result is wrapped in a list so that any directives it
          // sets stay scoped to this edge.
          Ok(drawn) => {
            primitives.push(Expr::List(vec![to_internal(drawn)].into()));
          }
          Err(_) => {
            primitives.push(line_or_arrow(edge_data.directed, &default_pts));
          }
        }
      }
      // An undirected `"LinearEmbedding"` arc is the `BezierCurve` Wolfram
      // draws, whose control point (twice as high as the arc itself)
      // counts toward the picture's extent.
      None => match (curve_ctrl, default_pts.first(), default_pts.last()) {
        (Some(ctrl), Some(&from), Some(&to))
          if layout_choice.linear && !edge_data.directed =>
        {
          primitives.push(call1("BezierCurve", points_expr(&[from, ctrl, to])));
        }
        _ => {
          primitives.push(line_or_arrow(edge_data.directed, &default_pts));
        }
      },
    }

    // `EdgeLabels -> {edge -> label, …}` (and GraphPlot's `{edge, label}`
    // pairs) set the label at the middle of the edge, unless the edge
    // already carries a `Labeled[…]` one.
    let named = |idx: petgraph::graph::NodeIndex| {
      unwrap_vertex_style(&vertices[graph[idx]]).0.clone()
    };
    let edge_expr = call(
      edge_head(edge_ref.weight().directed),
      vec![named(edge_ref.source()), named(edge_ref.target())],
    );
    let label_directives: &[Expr] = edge_label_style
      .as_ref()
      .map_or(&[], |styles| styles.for_edge(&edge_expr));
    if edge_data.label.is_none()
      && !edge_labels.is_empty()
      && !label_drawn_by_shape
    {
      let labels: Vec<&Expr> = edge_labels
        .iter()
        .filter(|(target, _)| same_edge(&edge_expr, target))
        .map(|(_, label)| label)
        .collect();
      // Edges joining the same vertices take their labels in turn.
      let uses = edge_label_uses
        .entry(crate::syntax::expr_to_string(&edge_expr))
        .or_insert(0);
      let label = labels.get((*uses).min(labels.len().saturating_sub(1)));
      *uses += 1;
      if let Some(label) = label
        && edge_labeling
        && let Some(((ax, ay), (ux, uy))) = loop_apex
      {
        // A self-loop carries its label just beyond its far point.
        let (label, _) = placed_edge_label(label);
        let styled =
          styled_label(label.clone(), base_style.is_some(), label_directives);
        let point = call(
          "Offset",
          vec![
            Expr::List(vec![Expr::Real(2.0 * ux), Expr::Real(2.0 * uy)].into()),
            Expr::List(vec![Expr::Real(ax), Expr::Real(ay)].into()),
          ],
        );
        primitives.push(label_text(styled, point, Some((-ux, -uy))));
      } else if let Some(label) = label
        && edge_labeling
      {
        let (label, place) = placed_edge_label(label);
        let t = place.t;
        let styled =
          styled_label(label.clone(), base_style.is_some(), label_directives);
        // A curved edge carries its label on the curve.
        let (cx, cy) =
          curve_ctrl.unwrap_or((f64::midpoint(x1, x2), f64::midpoint(y1, y2)));
        let omt = 1.0 - t;
        let point = place.text_point(
          omt * omt * x1 + 2.0 * omt * t * cx + t * t * x2,
          omt * omt * y1 + 2.0 * omt * t * cy + t * t * y2,
        );
        primitives.push(label_text(styled, point, place.text_offset()));
      }
    }

    // Edge label
    if let Some(lbl) = &edge_data.label {
      let place = edge_data.label_at;
      let styled = styled_label(
        Expr::String(lbl.clone()),
        base_style.is_some(),
        label_directives,
      );
      if si == di {
        let my = y1 + vertex_radius * 2.0 + vertex_radius * 1.8 * 1.5;
        let point = Expr::List(vec![Expr::Real(x1), Expr::Real(my)].into());
        primitives.push(label_text(styled, point, None));
      } else {
        let t = place.t;
        let point = place.text_point(x1 + t * (x2 - x1), y1 + t * (y2 - y1));
        primitives.push(label_text(styled, point, place.text_offset()));
      }
    }
    if !edge_data.directives.is_empty() {
      let mut scoped: Vec<Expr> = edge_data.directives.clone();
      scoped.extend(primitives.drain(edge_start + 1..));
      primitives.push(Expr::List(scoped.into()));
    }
  }

  // --- Draw vertices ---
  let (v_fill, v_edge_form) = parse_vertex_style(vertex_style.as_ref());

  // The vertices are drawn opaque, over the translucent edges.
  primitives.push(call1("Opacity", Expr::Real(1.0)));
  if let Some(ef) = &v_edge_form {
    primitives.push(ef.clone());
  } else {
    // Wolfram's `EdgeForm[Directive[GrayLevel[0], Opacity[0.7]]]`.
    primitives.push(call1(
      "EdgeForm",
      Expr::List(
        vec![
          call1("GrayLevel", Expr::Integer(0)),
          call1("Opacity", Expr::Real(0.7)),
        ]
        .into(),
      ),
    ));
  }

  // Wolfram's `Hue[0.6, 0.5, 1]`.
  let default_fill = Color::new(0.5, 0.7, 1.0);

  // `VertexRenderingFunction` draws in the caller's units: the coordinates
  // `VertexCoordinates` gave, or, for a computed layout, Wolfram's own
  // embedding scale where edges are about 1 long. Without this a
  // `Disk[#, 1/5]` covers a fifth of the whole internal diameter-2 drawing
  // and the vertices of a large graph melt into one blob.
  // `GraphPlot`'s plot units already are that scale (see `plot_units`).
  let (render_scale, render_center) = if layout_is_computed && !plot_units {
    let lengths: Vec<f64> = graph
      .edge_references()
      .map(|e| {
        let (p, q) =
          (positions[e.source().index()], positions[e.target().index()]);
        ((p.0 - q.0).powi(2) + (p.1 - q.1).powi(2)).sqrt()
      })
      .filter(|d| *d > 1e-12)
      .collect();
    let mean = if lengths.is_empty() {
      1.0
    } else {
      lengths.iter().sum::<f64>() / lengths.len() as f64
    };
    (mean, (0.0, 0.0))
  } else {
    (coord_scale, coord_center)
  };

  // The widest vertex label, in points, for the room it needs beside the
  // window of a layout stretched to an `AspectRatio`.
  let mut widest_label = 0.0_f64;
  for node_idx in graph.node_indices() {
    let i = node_idx.index();
    let (x, y) = positions[i];

    // `VertexRenderingFunction` replaces the shape and the fill color:
    // whatever it returns is the whole marker. A label asked for with
    // `VertexLabeling -> True` (or `VertexLabels`) is still set beside it,
    // also when `VertexRenderingFunction -> None` leaves the marker out.
    let mut rendered_marker = false;
    match &vertex_render {
      Some(VertexRender::Hidden) => {}
      Some(VertexRender::Func(f)) => {
        let point = Expr::List(
          vec![
            Expr::Real(x / render_scale + render_center.0),
            Expr::Real(y / render_scale + render_center.1),
          ]
          .into(),
        );
        let name = unwrap_vertex_style(&vertices[i]).0.clone();
        if let Ok(drawn) =
          crate::functions::list_helpers_ast::apply_func_to_two_args(
            f, &point, &name,
          )
        {
          // Wrapped in a list so any directives it sets stay scoped to
          // this vertex, and mapped from the caller's units onto the
          // internal scale the graph is drawn in.
          let drawn = Expr::List(vec![drawn].into());
          primitives.push(to_internal_units(
            drawn,
            render_scale,
            render_center,
          ));
          rendered_marker = true;
        }
      }
      None => {}
    }
    // How far from its center the vertex's drawing reaches, which is where
    // its label goes.
    let mut radius = vertex_radii[i];
    let marker_hidden = matches!(vertex_render, Some(VertexRender::Hidden));
    if !rendered_marker && !marker_hidden {
      // `VertexShapeFunction -> f` hands the drawing of the vertex to `f`.
      if let Some(f) = &vertex_shape_func {
        let (cx, cy) = to_caller((x, y));
        let point = pair(cx, cy);
        let name = unwrap_vertex_style(&vertices[i]).0.clone();
        let diameter = vertex_radius * 2.0 / coord_scale;
        let size = pair(diameter, diameter);
        if let Ok(drawn) =
          crate::functions::list_helpers_ast::apply_func_to_n_args(
            f,
            &[point, name, size],
          )
        {
          primitives.push(Expr::List(vec![to_internal(drawn)].into()));
          if vertex_labels {
            push_vertex_label(
              &mut primitives,
              &vertices[i],
              x,
              y,
              vertex_radius,
              base_style.is_some(),
              vertex_label_style.as_deref().unwrap_or_default(),
            );
          }
          continue;
        }
      }

      // `VertexShape` replaces the default disk with a rendered picture
      // (typically a nested `Graph[…]`) inset at the vertex's position.
      let shape = vertex_shape_rules
        .iter()
        .find(|(target, _)| vertex_matches_rule(&vertices[i], target))
        .map(|(_, s)| s.clone())
        .or_else(|| vertex_shape_default.clone());
      if let Some(shape) = shape
        && let Some((inset, half_size)) = vertex_shape_inset(
          &shape,
          x,
          y,
          vertex_radii[i],
          explicit_vertex_size,
        )
      {
        radius = half_size;
        // A sized picture takes up its vertex's whole square in the drawing,
        // however much of that square the picture itself leaves blank.
        if explicit_vertex_size {
          let r = vertex_radii[i];
          primitives.push(Expr::List(
            vec![
              call1("Opacity", Expr::Integer(0)),
              call1("EdgeForm", id_expr("None")),
              call(
                "Rectangle",
                vec![
                  Expr::List(vec![Expr::Real(x - r), Expr::Real(y - r)].into()),
                  Expr::List(vec![Expr::Real(x + r), Expr::Real(y + r)].into()),
                ],
              ),
            ]
            .into(),
          ));
        }
        // The picture stands in for the marker only: the vertex keeps its
        // label.
        primitives.push(inset);
      } else {
        // Emit this vertex's fill color: per-vertex Style[] override wins over
        // the VertexStyle option, which itself wins over the Wolfram default.
        let fill_for_v: &Color = v_fill.as_ref().unwrap_or(&default_fill);
        let vertex_start = primitives.len();
        primitives.push(fill_for_v.to_expr());
        // The vertex's own `Style[…]` directives apply to its marker only.
        let own_style = style_directives(&vertices[i]);
        if !own_style.is_empty() {
          primitives.extend(own_style.iter().cloned());
        }

        let shape_name = vertex_shape_name_rules
          .iter()
          .find(|(target, _)| vertex_matches_rule(&vertices[i], target))
          .map(|(_, s)| s.as_str())
          .or(vertex_shape.as_deref());
        primitives.push(match vertex_points {
          Some(half) => fixed_vertex_primitive(shape_name, x, y, half),
          None => vertex_shape_primitive(shape_name, x, y, vertex_radii[i]),
        });
        if !own_style.is_empty() {
          let scoped: Vec<Expr> = primitives.drain(vertex_start..).collect();
          primitives.push(Expr::List(scoped.into()));
        }
      }
    }

    let label_spec = vertex_label_rules
      .iter()
      .find(|(target, _)| vertex_matches_rule(&vertices[i], target))
      .map(|(_, l)| l)
      .or(vertex_label_default.as_ref())
      .or(if vertex_labels {
        Some(&name_label_spec)
      } else {
        None
      });
    if let Some((label, placement)) = label_spec.and_then(|spec| {
      resolve_vertex_label(spec, unwrap_vertex_style(&vertices[i]).0)
    }) {
      // `Placed[label, Tooltip]` draws no label: hovering the vertex's
      // marker (the primitive just drawn) shows it instead.
      if placement == "Tooltip" {
        if !marker_hidden && let Some(marker) = primitives.pop() {
          primitives.push(call("Tooltip", vec![marker, label]));
        }
        continue;
      }
      // The label keeps the vertex name as an expression (rather than
      // pre-stringifying it) so a structured name like `Subscript[x, 1]`
      // still typesets instead of showing its literal head name.
      let label_directives = vertex_label_style.as_deref().unwrap_or_default();
      let styled = styled_label(label, base_style.is_some(), label_directives);
      widest_label =
        widest_label.max(crate::functions::plot_padding::text_width(
          &crate::functions::graphics::graphics_text_content(&styled),
          label_font_size(label_directives),
        ));
      // On an explicit `"CircularEmbedding"` an automatically placed label
      // sits outside the circle, in line with its vertex's spoke.
      let spoke = (x - layout_center.0, y - layout_center.1);
      let spoke_len = (spoke.0 * spoke.0 + spoke.1 * spoke.1).sqrt();
      if placement == "Automatic"
        && (layout_choice.circular
          || matches!(layout_choice.named, Some(NamedLayout::Star { .. })))
        && spoke_len > 1e-12
      {
        let u = (spoke.0 / spoke_len, spoke.1 / spoke_len);
        let pair = |a: f64, b: f64| {
          Expr::List(vec![Expr::Real(a), Expr::Real(b)].into())
        };
        let point = call(
          "Offset",
          vec![
            pair(2.0 * u.0, 2.0 * u.1),
            pair(x + radius * u.0, y + radius * u.1),
          ],
        );
        primitives.push(label_text(styled, point, Some((-u.0, -u.1))));
      } else {
        primitives.push(vertex_label_text(styled, &placement, x, y, radius));
      }
    }
  }

  // The graph is drawn on the internal scale and handed back in the
  // caller's coordinates, which Prolog / Epilog (and any graphics `Show`n
  // with it) are given in. `Scale` moves text without resizing its glyphs.
  let mut primitives = if transformed {
    vec![call(
      "Translate",
      vec![
        call(
          "Scale",
          vec![
            Expr::List(primitives.into()),
            pair(1.0 / coord_scale, 1.0 / coord_scale),
            pair(0.0, 0.0),
          ],
        ),
        pair(coord_center.0, coord_center.1),
      ],
    )]
  } else {
    primitives
  };
  if let Some(p) = prolog {
    primitives.insert(0, p);
  }
  if let Some(e) = epilog {
    primitives.push(e);
  }
  let content = Expr::List(primitives.into());
  // The caller's `ImageSize` — `LayeredGraphPlot[…, ImageSize -> {200, 50}]`
  // asks for a wide, short strip and has to get one.
  let mut graphics_args = vec![content];
  // Left unsized, the picture takes the automatic size of any graphic:
  // 360 points wide, or less when that would make a tall, narrow drawing
  // (a single chain of a layered plot) run past the height limit.
  if let Some(size) = image_size {
    graphics_args.push(rule_expr(id_expr("ImageSize"), size));
  }
  // The title is the picture's own `PlotLabel`, set above the plot area in
  // the default label style, as `GraphPlot` returns it.
  if let Some(label) = plot_label {
    graphics_args.push(rule_expr(id_expr("PlotLabel"), label));
  }
  if let Some(bg) = background {
    graphics_args.push(rule_expr(id_expr("Background"), bg));
  }
  if let Some(style) = base_style {
    graphics_args.push(rule_expr(id_expr("BaseStyle"), style));
  }
  // The window around a layout stretched to an `AspectRatio`: as many
  // units tall per unit of width as the picture is, so nothing in it is
  // distorted.
  let mut layout_window = false;
  let shown_range = shown_range.or_else(|| {
    // Vertices a `VertexRenderingFunction` draws (framed labels, insets)
    // have a size only known in points, so the window is left automatic:
    // the picture then keeps its `AspectRatio` and pads the image for
    // whatever sticks out past the layout instead of cutting it off.
    if matches!(vertex_render, Some(VertexRender::Func(_))) {
      return None;
    }
    let ratio = layout_aspect?;
    let corners: Vec<(f64, f64)> = positions
      .iter()
      .chain(&self_loop_pts)
      .map(|&p| to_caller(p))
      .collect();
    let span = |f: fn(&(f64, f64)) -> f64| {
      corners
        .iter()
        .map(f)
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), v| {
          (lo.min(v), hi.max(v))
        })
    };
    let ((x0, x1), (y0, y1)) = (span(|p| p.0), span(|p| p.1));
    let width = (x1 - x0).max((y1 - y0) / ratio);
    if !(width.is_finite() && width > 1e-9) {
      return None;
    }
    // Room for the vertex markers and arrowheads on the outline.
    let half_width = width / 2.0
      + LAYOUT_WINDOW_MARGIN * width
      + 2.0 * vertex_radius / coord_scale;
    let (cx, cy) = (f64::midpoint(x0, x1), f64::midpoint(y0, y1));
    layout_window = true;
    Some(rule_expr(
      id_expr("PlotRange"),
      Expr::List(
        vec![
          pair(cx - half_width, cx + half_width),
          pair(cy - half_width * ratio, cy + half_width * ratio),
        ]
        .into(),
      ),
    ))
  });
  // That window is exact, so the vertex labels — set up and to the right
  // of their markers at a fixed size — get their room as padding there.
  if let Some(padding) = image_padding {
    graphics_args.push(rule_expr(id_expr("ImagePadding"), padding));
  } else if layout_window && widest_label > 0.0 {
    let side = Expr::Real(widest_label + LABEL_PADDING_PT);
    let line = Expr::Real(10.0 + LABEL_PADDING_PT);
    graphics_args.push(rule_expr(
      id_expr("ImagePadding"),
      Expr::List(
        vec![
          Expr::List(vec![Expr::Real(LABEL_PADDING_PT), side].into()),
          Expr::List(vec![Expr::Real(LABEL_PADDING_PT), line].into()),
        ]
        .into(),
      ),
    ));
  }
  // Markers of a fixed size in points (a `GraphStyle`'s) reach that far
  // past the outermost vertices whatever the plot range, so they get their
  // room as padding.
  else if let Some(half) = vertex_points {
    graphics_args.push(rule_expr(
      id_expr("ImagePadding"),
      Expr::Real(half + LABEL_PADDING_PT / 2.0),
    ));
  }
  if let Some(range) = shown_range {
    graphics_args.push(range);
  }
  if let Some(ratio) = aspect_ratio {
    graphics_args.push(rule_expr(id_expr("AspectRatio"), ratio));
  }
  graphics_ast(&graphics_args)
}

/// The blank margin around a layout stretched to an `AspectRatio`, as a
/// fraction of the layout's width.
const LAYOUT_WINDOW_MARGIN: f64 = 0.04;

/// The gap, in points, between a vertex label and the picture's edge.
const LABEL_PADDING_PT: f64 = 6.0;

/// Stretch a layout about its center so its bounding box is `ratio` times
/// as tall as it is wide, keeping its larger extent. A layout without
/// width or height is returned unchanged.
fn stretch_layout_to_aspect_ratio(
  positions: Vec<(f64, f64)>,
  ratio: f64,
) -> Vec<(f64, f64)> {
  let bounds = |f: fn(&(f64, f64)) -> f64| {
    positions
      .iter()
      .map(f)
      .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), v| {
        (lo.min(v), hi.max(v))
      })
  };
  let (x0, x1) = bounds(|p| p.0);
  let (y0, y1) = bounds(|p| p.1);
  let (w, h) = (x1 - x0, y1 - y0);
  if !(w > 1e-9 && h > 1e-9) {
    return positions;
  }
  // Shrink one direction rather than grow the other, so the layout keeps
  // the extent the vertex sizes are derived from.
  let (sx, sy) = if h / w > ratio {
    (1.0, ratio * w / h)
  } else {
    (h / (ratio * w), 1.0)
  };
  let (cx, cy) = (f64::midpoint(x0, x1), f64::midpoint(y0, y1));
  positions
    .into_iter()
    .map(|(x, y)| (cx + (x - cx) * sx, cy + (y - cy) * sy))
    .collect()
}

/// A `VertexSize` setting.
#[derive(Clone, Copy, Debug)]
enum VertexSize {
  /// Diameter as a fraction of the smallest distance between two vertices
  /// (a number, or one of `Tiny`/`Small`/`Medium`/`Large`).
  Relative(f64),
  /// `{"Scaled", s}`: diameter as a fraction of the layout's larger extent.
  Scaled(f64),
}

fn parse_vertex_size(spec: &Expr) -> Option<VertexSize> {
  match spec {
    Expr::Identifier(s) => match s.as_str() {
      "Tiny" => Some(VertexSize::Relative(0.05)),
      "Small" => Some(VertexSize::Relative(0.1)),
      "Medium" => Some(VertexSize::Relative(0.2)),
      "Large" => Some(VertexSize::Relative(0.4)),
      _ => None,
    },
    Expr::List(items) => match items.as_slice() {
      [Expr::String(s), v] if s == "Scaled" => {
        crate::functions::graphics::expr_to_f64(v).map(VertexSize::Scaled)
      }
      _ => None,
    },
    other => crate::functions::graphics::expr_to_f64(other)
      .filter(|v| *v >= 0.0)
      .map(VertexSize::Relative),
  }
}

/// The larger of a layout's horizontal and vertical extent.
fn layout_max_extent(positions: &[(f64, f64)]) -> f64 {
  let span = |f: fn(&(f64, f64)) -> f64| {
    let (lo, hi) = positions
      .iter()
      .map(f)
      .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), v| {
        (lo.min(v), hi.max(v))
      });
    if hi >= lo { hi - lo } else { 0.0 }
  };
  span(|p| p.0).max(span(|p| p.1))
}

/// The radius Wolfram gives a graph's vertices by default, for a layout
/// whose larger extent is `extent` (in the graph's own coordinates). It
/// grows linearly up to an extent of 1 and then ever more slowly, toward
/// 0.15. Above 1 the curve is interpolated (in `extent / radius` against
/// `log extent`) between values read off Wolfram (`Disk` radii of
/// `Show[graph]`), so it is exact at those points.
pub(crate) fn wl_vertex_radius(extent: f64) -> f64 {
  /// `(extent, radius)` as Wolfram draws them.
  const TABLE: [(f64, f64); 29] = [
    (1.0, 0.01273),
    (1.01, 0.01403806934058463),
    (1.05, 0.014406779661016944),
    (1.1, 0.014864864864864852),
    (1.2, 0.015771812080536907),
    (1.3, 0.016666666666666663),
    (1.5, 0.01842105263157895),
    (1.7, 0.02012987012987011),
    (2.0, 0.02261146496815286),
    (2.5, 0.026543209876543197),
    (3.0, 0.030239520958083826),
    (4.0, 0.03700564971751412),
    (5.0, 0.043048128342245986),
    (6.0, 0.04847715736040609),
    (8.0, 0.05783410138248847),
    (10.0, 0.06561181434599156),
    (12.0, 0.07217898832684824),
    (15.0, 0.08031358885017421),
    (20.0, 0.09065281899109792),
    (30.0, 0.10423340961098398),
    (40.0, 0.11275605214152701),
    (60.0, 0.1228629579375848),
    (80.0, 0.12865528281750266),
    (100.0, 0.1324098504837291),
    (150.0, 0.13778252901649357),
    (200.0, 0.14064108563406644),
    (400.0, 0.14516557892192408),
    (1000.0, 0.1480270296932031),
    (10000.0, 0.14980027362513357),
  ];
  if extent <= 1.0 {
    return 0.01273 * extent.max(0.0);
  }
  for pair in TABLE.windows(2) {
    let ((e0, r0), (e1, r1)) = (pair[0], pair[1]);
    if extent <= e1 {
      let t = (extent / e0).ln() / (e1 / e0).ln();
      let q = (e0 / r0) + t * ((e1 / r1) - (e0 / r0));
      return extent / q;
    }
  }
  0.15_f64.min(extent / (extent / 0.15 + 88.9))
}

/// Where the roots of a layered embedding sit; the layers grow away from
/// that edge. This is the second argument of `LayeredGraphPlot[g, pos]`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum LayerDirection {
  Top,
  Bottom,
  Left,
  Right,
}

/// The value of sub-option `key` in a `GraphLayout` spec given as a list
/// (`{"LayeredDigraphEmbedding", key -> value, …}`).
fn layout_suboption<'a>(value: &'a Expr, key: &str) -> Option<&'a Expr> {
  match value {
    Expr::List(items) => items.iter().skip(1).find_map(|o| match o {
      Expr::Rule {
        pattern,
        replacement,
      }
      | Expr::RuleDelayed {
        pattern,
        replacement,
      } if matches!(pattern.as_ref(), Expr::String(s) if s == key) => {
        Some(replacement.as_ref())
      }
      _ => None,
    }),
    _ => None,
  }
}

/// How far from the roots each layer of a layered or radial drawing lies:
/// `offsets[d]` for depth `d = 0..=layers`. A `LayerSizeFunction -> f`
/// makes layer `k` (the step from depth `k - 1` to depth `k`) `f[k]`
/// deep; without one, or where `f[k]` is not a non-negative number,
/// every layer is one unit deep.
fn layer_offsets(layer_size: Option<&Expr>, layers: usize) -> Vec<f64> {
  let mut offsets = Vec::with_capacity(layers + 1);
  let mut depth = 0.0;
  offsets.push(depth);
  for k in 1..=layers {
    let size = layer_size
      .and_then(|f| {
        crate::evaluator::apply_function_to_arg(f, &Expr::Integer(k as i128))
          .ok()
      })
      .and_then(|v| crate::functions::math_ast::try_eval_to_f64(&v))
      .filter(|s| s.is_finite() && *s >= 0.0)
      .unwrap_or(1.0);
    depth += size;
    offsets.push(depth);
  }
  offsets
}

/// Read a `GraphLayout` option value, returning the layer direction when
/// it names a layered embedding. Both the bare string form
/// (`"LayeredDigraphEmbedding"`) and the sub-option form
/// (`{"LayeredEmbedding", "Orientation" -> Left}`) are accepted; without an
/// orientation the roots go on top, as they do in Wolfram. A
/// `"RootVertex" -> v` sub-option is returned alongside.
fn parse_layered_layout(
  value: &Expr,
) -> Option<(LayerDirection, Option<Expr>)> {
  let named = |s: &str| s.starts_with("Layered");
  match value {
    Expr::String(s) if named(s) => Some((LayerDirection::Top, None)),
    Expr::List(items) => {
      let is_layered = items
        .iter()
        .any(|e| matches!(e, Expr::String(s) if named(s)));
      if !is_layered {
        return None;
      }
      let dir = items.iter().find_map(|e| match e {
        Expr::Rule {
          pattern,
          replacement,
        } if matches!(pattern.as_ref(), Expr::String(s) if s == "Orientation") => {
          layer_direction(replacement)
        }
        _ => None,
      });
      let root = items.iter().find_map(|e| match e {
        Expr::Rule {
          pattern,
          replacement,
        } if matches!(pattern.as_ref(), Expr::String(s) if s == "RootVertex") => {
          Some((**replacement).clone())
        }
        _ => None,
      });
      Some((dir.unwrap_or(LayerDirection::Top), root))
    }
    _ => None,
  }
}

/// A list of `{x, y}` pairs, as the graphics primitives and the shape
/// functions take them.
fn points_expr(pts: &[(f64, f64)]) -> Expr {
  Expr::List(
    pts
      .iter()
      .map(|&(x, y)| Expr::List(vec![Expr::Real(x), Expr::Real(y)].into()))
      .collect::<Vec<_>>()
      .into(),
  )
}

/// `Arrow[pts]` or `Line[pts]` — how an edge is drawn when no shape
/// function takes over.
fn line_or_arrow(directed: bool, pts: &[(f64, f64)]) -> Expr {
  call1(if directed { "Arrow" } else { "Line" }, points_expr(pts))
}

/// The `Arrowheads[{{0.04, 1, {Graphics[FilledCurve[…]], rpos}}}]` Wolfram
/// sets for the named arrow edge shapes (`"FilledArrow"`,
/// `"UnfilledArrow"`, `"ShortFilledArrow"`, `"ShortUnfilledArrow"`): the
/// head outline, tip at the origin, and where along it the shaft stops.
/// Coordinates read off wolframscript's own head graphics.
fn named_arrowheads(name: &str) -> Expr {
  let (pts, stop): (&[(f64, f64)], f64) = match name {
    "UnfilledArrow" => (
      &[
        (-0.9696460829962081, -0.3030048596799224),
        (-1.0, -0.2058621479276388),
        (-0.34122077195125033, 0.0),
        (-1.0, 0.2058621479276388),
        (-0.9696460829962081, 0.3030048596799233),
        (0.0, 0.0),
      ],
      0.34122077195125033,
    ),
    "ShortFilledArrow" => (
      &[
        (-0.6666528591843921, -1.0 / 3.0),
        (-0.533327810340424, 0.0),
        (-0.6666528591843921, 1.0 / 3.0),
        (0.0, 0.0),
      ],
      0.533327810340424,
    ),
    "ShortUnfilledArrow" => (
      &[
        (-0.6196492749623843, -0.30983120782659546),
        (-2.0 / 3.0, -0.21579642441803149),
        (-0.23506067713979562, 0.0),
        (-2.0 / 3.0, 0.21579642441803237),
        (-0.6196492749623843, 0.3098312078265959),
        (0.0, 0.0),
      ],
      0.23506067713979562,
    ),
    // "FilledArrow"
    _ => (
      &[
        (-1.0, -0.31249915682968066),
        (-0.8749949409780775, 0.0),
        (-1.0, 0.3124991568296789),
        (0.0, 0.0),
      ],
      0.8749949409780782,
    ),
  };
  let int = |n: i128| Expr::Integer(n);
  let seg = |n: i128| Expr::List(vec![int(0), int(n), int(0)].into());
  let segments: Vec<Expr> = std::iter::once(seg(2))
    .chain((2..pts.len()).map(|_| seg(1)))
    .collect();
  let curve = call(
    "FilledCurve",
    vec![
      Expr::List(vec![Expr::List(segments.into())].into()),
      Expr::List(vec![points_expr(pts)].into()),
    ],
  );
  let head = Expr::List(
    vec![
      Expr::Real(0.04),
      int(1),
      Expr::List(
        vec![
          call1("Graphics", Expr::List(vec![curve].into())),
          Expr::Real(stop),
        ]
        .into(),
      ),
    ]
    .into(),
  );
  call1("Arrowheads", Expr::List(vec![head].into()))
}

/// Whether a layout option value asks for the vertices to sit on one
/// circle. The value is either the name on its own or the name at the
/// head of a list that carries sub-options.
fn layout_is_circular(value: &Expr) -> bool {
  match value {
    Expr::String(s) => s == "CircularEmbedding",
    Expr::List(items) => items.iter().any(layout_is_circular),
    _ => false,
  }
}

/// `GraphLayout -> "PlanarEmbedding"` (see [`layout_is_circular`] for the
/// accepted shapes).
fn layout_is_planar(value: &Expr) -> bool {
  match value {
    Expr::String(s) => s == "PlanarEmbedding",
    Expr::List(items) => items.iter().any(layout_is_planar),
    _ => false,
  }
}

/// The vertex-index pairs of a render graph's edges.
fn render_graph_pairs(
  graph: &DiGraph<usize, RenderEdgeData>,
) -> Vec<(usize, usize)> {
  graph
    .edge_indices()
    .filter_map(|e| graph.edge_endpoints(e))
    .map(|(a, b)| (a.index(), b.index()))
    .collect()
}

/// `GraphLayout -> "LinearEmbedding"` (see [`layout_is_circular`] for the
/// accepted shapes).
fn layout_is_linear(value: &Expr) -> bool {
  match value {
    Expr::String(s) => s == "LinearEmbedding",
    Expr::List(items) => items.iter().any(layout_is_linear),
    _ => false,
  }
}

/// How an edge is drawn, as `EdgeShapeFunction -> …` asks for it.
#[derive(Clone, Debug)]
enum EdgeShape {
  /// `EdgeShapeFunction -> None` — the edge is not drawn at all.
  Hidden,
  /// A named shape such as `"Line"` or `"Arrow"`, with the sub-options
  /// given after the name (`{"CurvedArc", "Curvature" -> 2}`).
  Named(String, Vec<Expr>),
  /// A function applied as `f[{pt, …}, edge]` whose result is used as
  /// the graphics for that edge.
  Func(Expr),
}

/// A vertex or edge label in the graph's label size (10 points). Under a
/// `BaseStyle` the label is left bare, so it takes its size from that
/// style: the picture's own base size is 10 points as well, which
/// `Larger`, `FontSize -> n`, … then change.
fn label_style(label: Expr, base_styled: bool) -> Expr {
  if base_styled {
    label
  } else {
    call("Style", vec![label, Expr::Integer(10)])
  }
}

/// The directives of `EdgeLabelStyle`: those of every edge label, and
/// those of the labels of the edges the rules name.
#[derive(Clone, Debug, Default)]
struct LabelStyles {
  all: Vec<Expr>,
  rules: Vec<(Expr, Vec<Expr>)>,
}

impl LabelStyles {
  /// The directives the label of `edge` is drawn with: an edge a rule
  /// names takes that rule's style, any other edge the general one.
  fn for_edge(&self, edge: &Expr) -> &[Expr] {
    self
      .rules
      .iter()
      .find(|(target, _)| same_edge(edge, target))
      .map_or(&self.all, |(_, style)| style)
  }
}

/// A vertex or edge label in the graph's label style (see
/// [`label_style`]), with the directives of a `VertexLabelStyle` /
/// `EdgeLabelStyle` laid over it, so a color or size there wins.
fn styled_label(label: Expr, base_styled: bool, directives: &[Expr]) -> Expr {
  if directives.is_empty() {
    return label_style(label, base_styled);
  }
  let mut args = vec![label];
  if !base_styled {
    args.push(Expr::Integer(10));
  }
  args.extend(directives.iter().cloned());
  call("Style", args)
}

/// The font size, in points, a label drawn with `directives` (see
/// [`styled_label`]) takes: the last size they give, or the label
/// default of 10 points.
fn label_font_size(directives: &[Expr]) -> f64 {
  directives
    .iter()
    .rev()
    .find_map(|d| match d {
      Expr::Integer(n) => Some(*n as f64),
      Expr::Real(r) => Some(*r),
      _ => match crate::evaluator::dispatch::list_operations::as_rule(d) {
        Some((Expr::Identifier(name), value)) if name == "FontSize" => {
          crate::functions::math_ast::try_eval_to_f64(value)
        }
        _ => None,
      },
    })
    .unwrap_or(10.0)
}

/// Append the name label drawn above a vertex.
fn push_vertex_label(
  primitives: &mut Vec<Expr>,
  vertex: &Expr,
  x: f64,
  y: f64,
  vertex_radius: f64,
  base_styled: bool,
  directives: &[Expr],
) {
  // Strip any Style wrapper so the label shows the underlying vertex
  // name (e.g. `3`, not `Style[3, Red]`), keeping the name itself as an
  // expression (rather than pre-stringifying it) so a structured name
  // like `Subscript[x, 1]` still typesets instead of showing its
  // literal head name.
  let label_expr = unwrap_vertex_style(vertex).0;
  let styled = styled_label(label_expr.clone(), base_styled, directives);
  primitives.push(vertex_label_text(styled, "Automatic", x, y, vertex_radius));
}

/// Every directive carried by the `Style[part, directives…]` wrappers
/// around a vertex or edge (outermost last, so it wins).
fn style_directives(mut expr: &Expr) -> Vec<Expr> {
  let mut layers: Vec<&[Expr]> = Vec::new();
  loop {
    match expr {
      Expr::FunctionCall { name, args }
        if name == "Style" && args.len() >= 2 =>
      {
        layers.push(&args[1..]);
        expr = &args[0];
      }
      Expr::FunctionCall { name, args }
        if (name == "Labeled" || name == "Tooltip") && !args.is_empty() =>
      {
        expr = &args[0];
      }
      _ => break,
    }
  }
  layers.into_iter().rev().flatten().cloned().collect()
}

/// A label drawn in opaque black, whatever the surrounding directives
/// are: `{GrayLevel[0], Opacity[1], Text[label, point, offset]}`.
fn label_text(label: Expr, point: Expr, offset: Option<(f64, f64)>) -> Expr {
  let mut text_args = vec![label, point];
  if let Some((ox, oy)) = offset {
    text_args.push(Expr::List(vec![Expr::Real(ox), Expr::Real(oy)].into()));
  }
  Expr::List(
    vec![
      call1("GrayLevel", Expr::Integer(0)),
      call1("Opacity", Expr::Real(1.0)),
      call("Text", text_args),
    ]
    .into(),
  )
}

/// A vertex label placed the way Wolfram places it: 2 printer points off
/// the vertex boundary on the named side — or, by default (`Automatic`),
/// off its upper-right corner, the label's lower-left corner there.
fn vertex_label_text(
  label: Expr,
  placement: &str,
  x: f64,
  y: f64,
  r: f64,
) -> Expr {
  let ((sx, sy), (px, py), offset) = match placement {
    "Center" => ((0.0, 0.0), (x, y), (0.0, 0.0)),
    "Above" | "Top" => ((0.0, 2.0), (x, y + r), (0.0, -1.0)),
    "Below" | "Bottom" => ((0.0, -2.0), (x, y - r), (0.0, 1.0)),
    "Before" | "Left" => ((-2.0, 0.0), (x - r, y), (1.0, 0.0)),
    "After" | "Right" => ((2.0, 0.0), (x + r, y), (-1.0, 0.0)),
    _ => ((2.0, 2.0), (x + r, y + r), (-1.0, -1.0)),
  };
  let pair =
    |a: f64, b: f64| Expr::List(vec![Expr::Real(a), Expr::Real(b)].into());
  let point = if (sx, sy) == (0.0, 0.0) {
    pair(px, py)
  } else {
    call("Offset", vec![pair(sx, sy), pair(px, py)])
  };
  label_text(label, point, Some(offset))
}

/// A named `GraphStyle`: the base settings it gives `Graph`'s vertex and
/// edge options (as option rules), plus a vertex size in printer's points,
/// which no option can express.
struct GraphTheme {
  options: Vec<(&'static str, Expr)>,
  vertex_points: Option<f64>,
}

impl GraphTheme {
  fn named(name: &str) -> Option<Self> {
    let rgb = |r: f64, g: f64, b: f64| {
      call(
        "RGBColor",
        vec![Expr::Real(r), Expr::Real(g), Expr::Real(b)],
      )
    };
    match name {
      // Gold rounded squares of a fixed size, with the vertex name in
      // their middle, joined by opaque slate-blue edges.
      "SmallNetwork" => {
        let gold = rgb(0.902, 0.741, 0.271);
        Some(GraphTheme {
          options: vec![
            ("VertexShapeFunction", str_expr("RoundedSquare")),
            (
              "VertexStyle",
              call("Directive", vec![gold, call1("EdgeForm", id_expr("None"))]),
            ),
            (
              "VertexLabels",
              call("Placed", vec![str_expr("Name"), id_expr("Center")]),
            ),
            (
              "EdgeStyle",
              call(
                "Directive",
                vec![
                  rgb(0.349, 0.439, 0.702),
                  call1("Opacity", Expr::Integer(1)),
                  call1("AbsoluteThickness", Expr::Real(1.6)),
                ],
              ),
            ),
          ],
          vertex_points: Some(11.0),
        })
      }
      _ => None,
    }
  }

  fn base_options(&self) -> Vec<Expr> {
    self
      .options
      .iter()
      .map(|(name, value)| rule_expr(id_expr(name), value.clone()))
      .collect()
  }
}

/// A vertex marker `half` printer's points from its center to each side,
/// whatever the scale of the layout: the named shape's square, its corners
/// rounded for the `"Rounded…"` shapes.
fn fixed_vertex_primitive(
  name: Option<&str>,
  x: f64,
  y: f64,
  half: f64,
) -> Expr {
  let pair =
    |a: f64, b: f64| Expr::List(vec![Expr::Real(a), Expr::Real(b)].into());
  let corner =
    |dx: f64, dy: f64| call("Offset", vec![pair(dx, dy), pair(x, y)]);
  match name {
    Some("RoundedSquare" | "RoundedRectangle" | "Square" | "Rectangle") => {
      let mut args = vec![corner(-half, -half), corner(half, half)];
      if name.is_some_and(|n| n.starts_with("Rounded")) {
        args.push(rule_expr(
          id_expr("RoundingRadius"),
          call1("Offset", Expr::Real(half * 0.4)),
        ));
      }
      call("Rectangle", args)
    }
    _ => call("Disk", vec![pair(x, y), call1("Offset", Expr::Real(half))]),
  }
}

/// A vertex drawn as one of `VertexShapeFunction`'s named shapes, of
/// radius `r` (the radius of the default disk). The proportions are
/// Wolfram's.
fn vertex_shape_primitive(name: Option<&str>, x: f64, y: f64, r: f64) -> Expr {
  let pt =
    |px: f64, py: f64| Expr::List(vec![Expr::Real(px), Expr::Real(py)].into());
  // A closed polygon through points given relative to the center, in
  // units of `r`.
  let polygon = |pts: &[(f64, f64)]| {
    call1(
      "Polygon",
      Expr::List(
        pts
          .iter()
          .map(|&(px, py)| pt(x + px * r, y + py * r))
          .collect(),
      ),
    )
  };
  match name {
    Some("Square") => {
      let h = r * 15.0 / 17.0;
      call("Rectangle", vec![pt(x - h, y - h), pt(x + h, y + h)])
    }
    Some("RoundedSquare") => {
      let h = r * 15.0 / 17.0;
      call(
        "Rectangle",
        vec![
          pt(x - h, y - h),
          pt(x + h, y + h),
          rule_expr(id_expr("RoundingRadius"), Expr::Real(h * 0.4)),
        ],
      )
    }
    Some("Diamond") => {
      let d = 19.0 / 17.0;
      polygon(&[(0.0, -d), (d, 0.0), (0.0, d), (-d, 0.0)])
    }
    // A diamond whose sides curve in: its tips as far out as the
    // diamond's, the midpoints of its sides pulled toward the center.
    Some("ConcaveDiamond") => {
      let d = 1.2;
      let m = 0.3;
      polygon(&[
        (0.0, -d),
        (m, -m),
        (d, 0.0),
        (m, m),
        (0.0, d),
        (-m, m),
        (-d, 0.0),
        (-m, -m),
      ])
    }
    Some("Star") => polygon(&[
      (0.0, 1.17647),
      (-0.29085, 0.29670),
      (-1.17647, 0.27772),
      (-0.47059, -0.28498),
      (-0.72710, -1.17647),
      (0.0, -0.64447),
      (0.72710, -1.17647),
      (0.47059, -0.28498),
      (1.17647, 0.27772),
      (0.29085, 0.29670),
    ]),
    Some("Triangle") => polygon(&[
      (0.0, 1.12291),
      (-19.0 / 17.0, -0.81292),
      (19.0 / 17.0, -0.81292),
    ]),
    Some("Hexagon") => polygon(&[
      (19.0 / 17.0, 0.0),
      (0.55882, 0.96791),
      (-0.55882, 0.96791),
      (-19.0 / 17.0, 0.0),
      (-0.55882, -0.96791),
      (0.55882, -0.96791),
    ]),
    Some("Capsule") => {
      let (hw, hh) = (r * 1.4, r * 0.7);
      call(
        "Rectangle",
        vec![
          pt(x - hw, y - hh),
          pt(x + hw, y + hh),
          rule_expr(id_expr("RoundingRadius"), Expr::Real(hh)),
        ],
      )
    }
    Some("FiveDown") => call1(
      "Polygon",
      Expr::List(
        regular_polygon_points(x, y, r * 1.1, 5, PI)
          .into_iter()
          .map(|(px, py)| pt(px, py))
          .collect(),
      ),
    ),
    Some("ConcaveHexagon") => {
      let pts: Vec<(f64, f64)> = (0..6)
        .map(|k| {
          let ang = std::f64::consts::FRAC_PI_2 + f64::from(k) * PI / 3.0;
          let rr = if k % 2 == 0 { 1.2 } else { 0.72 };
          (rr * ang.cos(), rr * ang.sin())
        })
        .collect();
      polygon(&pts)
    }
    Some("Parallelogram") => {
      polygon(&[(-0.5, 0.8), (1.5, 0.8), (0.5, -0.8), (-1.5, -0.8)])
    }
    Some("RoundedUpTrapezoid") => {
      polygon(&[(-0.66, 0.8), (0.66, 0.8), (1.1, -0.8), (-1.1, -0.8)])
    }
    // `"Circle"` and anything unrecognized: the default disk.
    _ => call("Disk", vec![pt(x, y), Expr::Real(r)]),
  }
}

/// How a vertex is drawn, as `VertexRenderingFunction -> …` asks for it.
#[derive(Clone, Debug)]
enum VertexRender {
  /// `VertexRenderingFunction -> None` — the vertex is not drawn.
  Hidden,
  /// A function applied as `f[{x, y}, name]` whose result is used as the
  /// graphics for that vertex.
  Func(Expr),
}

/// Read an `EdgeShapeFunction -> …` value into the shape used for every
/// edge plus the per-edge overrides of the rule-list form
/// `{DirectedEdge[u, v] -> f, …}`.
fn parse_edge_shape(
  value: &Expr,
) -> (Option<EdgeShape>, Vec<(Expr, EdgeShape)>) {
  if let Expr::List(items) = value
    && !items.is_empty()
    && items.iter().all(|item| {
      matches!(item, Expr::Rule { pattern, .. }
        if edge_endpoints(pattern).is_some())
    })
  {
    let rules = items
      .iter()
      .filter_map(|item| match item {
        Expr::Rule {
          pattern,
          replacement,
        } => Some(((**pattern).clone(), edge_shape_value(replacement))),
        _ => None,
      })
      .collect();
    return (None, rules);
  }
  (Some(edge_shape_value(value)), Vec::new())
}

/// A single `EdgeShapeFunction` value: `None`, a shape name (optionally
/// heading a list of sub-options), or a function.
fn edge_shape_value(value: &Expr) -> EdgeShape {
  match value {
    Expr::Identifier(s) if s == "None" => EdgeShape::Hidden,
    Expr::String(s) => EdgeShape::Named(s.clone(), Vec::new()),
    // `{{"CurvedArc", "Curvature" -> 2}}`: the one setting every edge
    // shares.
    Expr::List(items)
      if items.len() == 1
        && matches!(&items[0], Expr::List(inner)
          if matches!(inner.first(), Some(Expr::String(_)))) =>
    {
      edge_shape_value(&items[0])
    }
    // `{"CurvedArc", "Curvature" -> 2}` — the name plus its settings.
    Expr::List(items) => match items.first() {
      Some(Expr::String(s)) => EdgeShape::Named(s.clone(), items[1..].to_vec()),
      _ => EdgeShape::Func(value.clone()),
    },
    other => EdgeShape::Func(other.clone()),
  }
}

impl LayerDirection {
  /// The Wolfram symbol this direction is written as.
  pub(crate) fn symbol(self) -> &'static str {
    match self {
      Self::Top => "Top",
      Self::Bottom => "Bottom",
      Self::Left => "Left",
      Self::Right => "Right",
    }
  }
}

/// The symbol naming an edge of the plot, as `LayeredGraphPlot`'s second
/// argument gives it.
pub(crate) fn layer_direction(expr: &Expr) -> Option<LayerDirection> {
  match expr {
    Expr::Identifier(s) => match s.as_str() {
      "Top" => Some(LayerDirection::Top),
      "Bottom" => Some(LayerDirection::Bottom),
      "Left" => Some(LayerDirection::Left),
      "Right" => Some(LayerDirection::Right),
      _ => None,
    },
    _ => None,
  }
}

/// Map `(along, depth)` coordinates — `along` across a layer, `depth`
/// growing away from the roots — onto the plane for a layer direction.
///
/// `Left` and `Right` turn the `Top` drawing a quarter turn: roots on the
/// left (turned counterclockwise) put the first vertex of a layer at the
/// bottom, roots on the right (turned clockwise) put it at the top.
pub(crate) fn orient_layers(
  along: f64,
  depth: f64,
  dir: LayerDirection,
) -> (f64, f64) {
  let (x, y) = match dir {
    LayerDirection::Top => (along, -depth),
    LayerDirection::Bottom => (along, depth),
    LayerDirection::Left => (depth, along),
    LayerDirection::Right => (-depth, -along),
  };
  (snap_coord(x), snap_coord(y))
}

/// The children of every vertex when the graph, read without edge
/// directions, is a tree hanging from `root`: `None` when it is not a
/// tree (a cycle, several components, multi-edges).
fn tree_children(
  graph: &DiGraph<usize, RenderEdgeData>,
  root: usize,
) -> Option<Vec<Vec<usize>>> {
  let n = graph.node_count();
  let edges = edge_order_adjacency(graph)
    .iter()
    .map(Vec::len)
    .sum::<usize>()
    / 2;
  if edges + 1 != n {
    return None;
  }
  spanning_tree_children(graph, root)
}

/// The children of every vertex in the breadth-first spanning tree of the
/// graph, read without edge directions, from `root`: each vertex hangs
/// from the first neighbor (in edge order) of the layer above that reaches
/// it. `None` when some vertex cannot be reached from `root`.
fn spanning_tree_children(
  graph: &DiGraph<usize, RenderEdgeData>,
  root: usize,
) -> Option<Vec<Vec<usize>>> {
  let n = graph.node_count();
  let adj = edge_order_adjacency(graph);
  let mut children = vec![Vec::new(); n];
  let mut seen = vec![false; n];
  seen[root] = true;
  let mut queue = std::collections::VecDeque::from([root]);
  let mut reached = 1;
  while let Some(v) = queue.pop_front() {
    for &w in &adj[v] {
      if !seen[w] {
        seen[w] = true;
        reached += 1;
        children[v].push(w);
        queue.push_back(w);
      }
    }
  }
  (reached == n).then_some(children)
}

/// Moves vertices of a longest-path layering (`layer`, every edge of
/// `forward` pointing to a later layer) to shorten the edges, as the
/// layering of Wolfram's layered drawings does: a vertex with at least as
/// many edges (counting repeated ones) to its successors as from its
/// predecessors slides down until it sits right above its nearest
/// successor, and one with more from its predecessors slides up right
/// below the lowest of them. A chain from a source thus hangs right above
/// where it joins the rest, instead of starting on the top layer with a
/// long edge down. Every move shortens the edges in total or (a tie) goes
/// down, so the passes end; the layers are then renumbered from 0.
fn shorten_layered_edges(
  graph: &DiGraph<usize, RenderEdgeData>,
  forward: &[Vec<usize>],
  layer: &mut [usize],
) {
  let n = layer.len();
  let mut out: Vec<Vec<(usize, usize)>> = vec![Vec::new(); n];
  let mut inc: Vec<Vec<(usize, usize)>> = vec![Vec::new(); n];
  for e in graph.edge_references() {
    let (s, d) = (e.source().index(), e.target().index());
    if s == d || !forward[s].contains(&d) {
      continue;
    }
    match out[s].iter_mut().find(|(w, _)| *w == d) {
      Some((_, count)) => *count += 1,
      None => out[s].push((d, 1)),
    }
    match inc[d].iter_mut().find(|(u, _)| *u == s) {
      Some((_, count)) => *count += 1,
      None => inc[d].push((s, 1)),
    }
  }
  let weight =
    |edges: &[(usize, usize)]| -> usize { edges.iter().map(|&(_, c)| c).sum() };
  let mut changed = true;
  while changed {
    changed = false;
    for v in 0..n {
      let (w_out, w_in) = (weight(&out[v]), weight(&inc[v]));
      if w_out >= w_in
        && let Some(nearest) = out[v].iter().map(|&(w, _)| layer[w]).min()
        && nearest > layer[v] + 1
      {
        layer[v] = nearest - 1;
        changed = true;
      } else if w_in > w_out
        && let Some(lowest) = inc[v].iter().map(|&(u, _)| layer[u]).max()
        && lowest + 1 < layer[v]
      {
        layer[v] = lowest + 1;
        changed = true;
      }
    }
  }
  if let Some(&top) = layer.iter().min() {
    for l in layer.iter_mut() {
      *l -= top;
    }
  }
}

/// A tidy drawing of a rooted tree (in the spirit of Reingold and
/// Tilford): subtrees are placed side by side as close as their outlines
/// allow — one unit apart on every level — and a parent sits midway
/// between its first and last child. Returns `(along, depth)` per vertex.
pub(crate) fn tidy_tree(
  children: &[Vec<usize>],
  root: usize,
) -> Vec<(f64, f64)> {
  /// A laid-out subtree: its vertices' offsets from the subtree root and
  /// the leftmost and rightmost offset on each level below it.
  struct Shape {
    nodes: Vec<(usize, f64, usize)>,
    contour: Vec<(f64, f64)>,
  }
  fn layout(v: usize, depth: usize, children: &[Vec<usize>]) -> Shape {
    let mut placed: Vec<(Shape, f64)> = Vec::new();
    let mut right: Vec<f64> = Vec::new();
    for &c in &children[v] {
      let shape = layout(c, depth + 1, children);
      let offset = if placed.is_empty() {
        0.0
      } else {
        shape
          .contour
          .iter()
          .zip(&right)
          .map(|(&(l, _), &r)| r - l + 1.0)
          .fold(f64::NEG_INFINITY, f64::max)
      };
      for (d, &(_, r)) in shape.contour.iter().enumerate() {
        if d < right.len() {
          right[d] = right[d].max(r + offset);
        } else {
          right.push(r + offset);
        }
      }
      placed.push((shape, offset));
    }
    let mid = match (placed.first(), placed.last()) {
      (Some((_, a)), Some((_, b))) => f64::midpoint(*a, *b),
      _ => 0.0,
    };
    let mut nodes = vec![(v, 0.0, depth)];
    let mut contour: Vec<(f64, f64)> = vec![(0.0, 0.0)];
    for (shape, offset) in placed {
      let shift = offset - mid;
      for (d, &(l, r)) in shape.contour.iter().enumerate() {
        if d + 1 < contour.len() {
          let e = &mut contour[d + 1];
          e.0 = e.0.min(l + shift);
          e.1 = e.1.max(r + shift);
        } else {
          contour.push((l + shift, r + shift));
        }
      }
      nodes.extend(shape.nodes.into_iter().map(|(u, x, d)| (u, x + shift, d)));
    }
    Shape { nodes, contour }
  }
  let mut pts = vec![(0.0, 0.0); children.len()];
  for (u, x, d) in layout(root, 0, children).nodes {
    pts[u] = (x, d as f64);
  }
  pts
}

/// Positions for vertices kept in this order, at least one unit apart,
/// as close as possible (least squares) to the `wanted` positions: runs
/// of vertices that would crowd each other are spread evenly about the
/// mean of where they want to be (pool-adjacent-violators on
/// `wanted[i] - i`).
fn spread_in_order(wanted: &[f64]) -> Vec<f64> {
  // Blocks of (sum of shifted targets, count).
  let mut blocks: Vec<(f64, usize)> = Vec::with_capacity(wanted.len());
  for (i, &w) in wanted.iter().enumerate() {
    blocks.push((w - i as f64, 1));
    while blocks.len() > 1 {
      let (s2, c2) = blocks[blocks.len() - 1];
      let (s1, c1) = blocks[blocks.len() - 2];
      if s1 / c1 as f64 > s2 / c2 as f64 {
        blocks.pop();
        let top = blocks.len() - 1;
        blocks[top] = (s1 + s2, c1 + c2);
      } else {
        break;
      }
    }
  }
  let mut out = Vec::with_capacity(wanted.len());
  for (sum, count) in blocks {
    let level = sum / count as f64;
    for _ in 0..count {
      out.push(level + out.len() as f64);
    }
  }
  out
}

/// Layered ("hierarchical") vertex positions.
///
/// A tree (edge directions aside) is drawn tidily from its root — the
/// given one, else the one vertex nothing points at, else the center —
/// see [`tidy_tree`]; so is the breadth-first spanning tree of any graph
/// whose plain-line drawing names its root (a `TreePlot`). Any other graph
/// gets a layered-digraph drawing:
/// every vertex one layer below the longest chain of edges leading to it
/// (breadth-first from `root` when one is given), vertices ordered within
/// a layer by the mean position of their neighbors to keep crossings
/// down, and placed at least one unit apart near the median of their
/// neighbors, so the drawing comes out balanced. With `close_up`, as in
/// Wolfram's named layered embeddings, the layers of a wide drawing close
/// up so it is at most 1/φ times as tall as it is wide; the automatic
/// layout of a directed acyclic graph keeps its layers one unit apart.
fn layered_layout(
  graph: &DiGraph<usize, RenderEdgeData>,
  dir: LayerDirection,
  root: Option<usize>,
  scale_tree: bool,
  close_up: bool,
  layer_size: Option<&Expr>,
  plain_lines: bool,
) -> Vec<(f64, f64)> {
  let n = graph.node_count();
  if n == 0 {
    return vec![];
  }

  // Disconnected pieces are layered one by one, each from its own
  // sources, and the drawings are packed into a near-square block.
  let components = weakly_connected_components(graph);
  if components.len() > 1 {
    let mut pts = vec![(0.0, 0.0); n];
    for comp in &components {
      let sub = component_subgraph(graph, comp);
      let sub_root = root.and_then(|r| comp.iter().position(|&v| v == r));
      let sub_pts = layered_layout(
        &sub,
        dir,
        sub_root,
        scale_tree,
        close_up,
        layer_size,
        plain_lines,
      );
      for (&v, p) in comp.iter().zip(sub_pts) {
        pts[v] = p;
      }
    }
    return pack_square_components(&components, pts);
  }

  let mut successors: Vec<Vec<usize>> = vec![Vec::new(); n];
  let mut in_degree: Vec<usize> = vec![0; n];
  for edge in graph.edge_references() {
    let (s, d) = (edge.source().index(), edge.target().index());
    if s == d {
      continue;
    }
    successors[s].push(d);
    in_degree[d] += 1;
    if root.is_some() {
      successors[d].push(s);
    }
  }
  for succ in &mut successors {
    succ.sort_unstable();
    succ.dedup();
  }

  let sources: Vec<usize> = (0..n).filter(|&v| in_degree[v] == 0).collect();
  let tree_root = root.unwrap_or_else(|| match sources.as_slice() {
    [only] => *only,
    _ => graph_center(graph),
  });
  // A directed tree with several sources (`{a -> c, b -> c}`) drawn with
  // arrows does not hang from any one of them: its edges point down
  // through the layers, so it is layered by them like any other digraph.
  let several_directed_sources = root.is_none()
    && !plain_lines
    && sources.len() > 1
    && graph.edge_references().all(|e| e.weight().directed);
  // `TreePlot` from a root draws a graph that is not a tree by the
  // breadth-first spanning tree from that root: the tree edges hang
  // tidily, the others are drawn across between the vertices they join.
  let children = if several_directed_sources {
    None
  } else if root.is_some() && plain_lines {
    spanning_tree_children(graph, tree_root)
  } else {
    tree_children(graph, tree_root)
  };
  if let Some(children) = children {
    let tidy = tidy_tree(&children, tree_root);
    let deepest = tidy.iter().map(|p| p.1 as usize).max().unwrap_or(0);
    let offsets = layer_offsets(layer_size, deepest);
    let pts = tidy
      .into_iter()
      .map(|(along, depth)| orient_layers(along, offsets[depth as usize], dir))
      .collect();
    return if scale_tree {
      unit_mean_edge(pts, graph)
    } else {
      // The deepest layer at 0, the vertices across a layer centered on
      // the root.
      let vertical =
        matches!(dir, LayerDirection::Top | LayerDirection::Bottom);
      let low = pts
        .iter()
        .map(|p: &(f64, f64)| if vertical { p.1 } else { p.0 })
        .fold(f64::INFINITY, f64::min);
      pts
        .into_iter()
        .map(|(x, y)| {
          if vertical {
            (x, snap_coord(y - low))
          } else {
            (snap_coord(x - low), y)
          }
        })
        .collect()
    };
  }

  // An edge that comes with its reverse (`u -> v` and `v -> u`) sets no
  // direction for the layers to follow; left as two edges, the pair is a
  // cycle, and the depth-first walk below would string a graph made of
  // such pairs out in one long column. The pair is read as one edge from
  // the vertex listed first to the one listed later, so a symmetric
  // digraph layers from its first vertex down.
  let mut sources = sources;
  if root.is_none() {
    let mutual: Vec<Vec<usize>> = (0..n)
      .map(|v| {
        successors[v]
          .iter()
          .copied()
          .filter(|&w| w < v && successors[w].binary_search(&v).is_ok())
          .collect()
      })
      .collect();
    if mutual.iter().any(|m| !m.is_empty()) {
      for (v, back) in mutual.iter().enumerate() {
        successors[v].retain(|w| !back.contains(w));
      }
      let mut has_pred = vec![false; n];
      for succ in &successors {
        for &w in succ {
          has_pred[w] = true;
        }
      }
      sources = (0..n).filter(|&v| !has_pred[v]).collect();
    }
  }

  // Layers: breadth-first from an explicit root; otherwise the longest
  // chain of edges from a source (edges closing a cycle are ignored).
  let mut layer: Vec<usize> = vec![usize::MAX; n];
  if let Some(r) = root {
    layer[r] = 0;
    let mut queue = std::collections::VecDeque::from([r]);
    while let Some(v) = queue.pop_front() {
      for &w in &successors[v] {
        if layer[w] == usize::MAX {
          layer[w] = layer[v] + 1;
          queue.push_back(w);
        }
      }
    }
  } else {
    // Depth-first topological order, dropping back edges.
    let mut state = vec![0u8; n];
    let mut topo: Vec<usize> = Vec::with_capacity(n);
    let mut forward: Vec<Vec<usize>> = vec![Vec::new(); n];
    fn dfs(
      v: usize,
      succ: &[Vec<usize>],
      state: &mut [u8],
      topo: &mut Vec<usize>,
      forward: &mut [Vec<usize>],
    ) {
      state[v] = 1;
      for &w in &succ[v] {
        if state[w] == 1 {
          continue;
        }
        forward[v].push(w);
        if state[w] == 0 {
          dfs(w, succ, state, topo, forward);
        }
      }
      state[v] = 2;
      topo.push(v);
    }
    let starts = sources.iter().copied().chain(0..n).collect::<Vec<_>>();
    for v in starts {
      if state[v] == 0 {
        dfs(v, &successors, &mut state, &mut topo, &mut forward);
      }
    }
    topo.reverse();
    for &v in &topo {
      if layer[v] == usize::MAX {
        layer[v] = 0;
      }
      for &w in &forward[v] {
        if layer[w] == usize::MAX || layer[w] < layer[v] + 1 {
          layer[w] = layer[v] + 1;
        }
      }
    }
    shorten_layered_edges(graph, &forward, &mut layer);
  }
  for l in &mut layer {
    if *l == usize::MAX {
      *l = 0;
    }
  }

  // Long edges pass through one dummy vertex per layer they cross, so the
  // ordering sees them.
  let layers = layer.iter().max().map_or(1, |m| m + 1);
  let mut rank: Vec<usize> = layer.clone();
  let mut links: Vec<(usize, usize)> = Vec::new();
  // An edge and its reverse (or a repeated edge) run through the layers
  // together: one chain of dummy vertices serves them all, so the pair
  // does not take up twice the room in the layers it crosses.
  let mut seen_pairs: std::collections::HashSet<(usize, usize)> =
    std::collections::HashSet::new();
  for edge in graph.edge_references() {
    let (mut s, mut d) = (edge.source().index(), edge.target().index());
    if s == d || !seen_pairs.insert((s.min(d), s.max(d))) {
      continue;
    }
    if rank[s] > rank[d] {
      std::mem::swap(&mut s, &mut d);
    }
    let mut prev = s;
    for l in rank[s] + 1..rank[d] {
      let dummy = rank.len();
      rank.push(l);
      links.push((prev, dummy));
      prev = dummy;
    }
    if rank[prev] != rank[d] {
      links.push((prev, d));
    }
  }
  let total = rank.len();
  let mut rows: Vec<Vec<usize>> = vec![Vec::new(); layers];
  for v in 0..total {
    rows[rank[v]].push(v);
  }
  let mut up: Vec<Vec<usize>> = vec![Vec::new(); total];
  let mut down: Vec<Vec<usize>> = vec![Vec::new(); total];
  for &(a, b) in &links {
    down[a].push(b);
    up[b].push(a);
  }
  let mut slot = vec![0.0_f64; total];
  let renumber = |rows: &[Vec<usize>], slot: &mut [f64]| {
    for row in rows {
      for (k, &v) in row.iter().enumerate() {
        slot[v] = k as f64;
      }
    }
  };
  renumber(&rows, &mut slot);
  for sweep in 0..8 {
    let downward = sweep % 2 == 0;
    let range: Vec<usize> = if downward {
      (1..layers).collect()
    } else {
      (0..layers.saturating_sub(1)).rev().collect()
    };
    for l in range {
      let neighbors = if downward { &up } else { &down };
      let bary = |v: usize| {
        let ns = &neighbors[v];
        if ns.is_empty() {
          slot[v]
        } else {
          ns.iter().map(|&u| slot[u]).sum::<f64>() / ns.len() as f64
        }
      };
      let mut keyed: Vec<(f64, f64, usize)> =
        rows[l].iter().map(|&v| (bary(v), slot[v], v)).collect();
      keyed.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.total_cmp(&b.1)));
      rows[l] = keyed.into_iter().map(|(_, _, v)| v).collect();
      for (k, &v) in rows[l].iter().enumerate() {
        slot[v] = k as f64;
      }
    }
  }

  // Across a layer the vertices keep their order, one unit apart at
  // least. Sweeps down and up the layers pull every vertex toward the
  // median of its neighbors in the layer just swept (the middle of an
  // even number of them), and the vertices of a layer that want to be
  // closer than one unit spread out evenly around where they want to be
  // (see [`spread_in_order`]), so a diamond or a Hasse diagram comes out
  // balanced rather than packed from the left. The positions then snap
  // to the unit grid of the widest layer, halves rounding to the right:
  // a vertex under an even number of parents sits under the right one of
  // their middle two, as in Wolfram's drawings.
  let median = |mut xs: Vec<f64>| -> Option<f64> {
    if xs.is_empty() {
      return None;
    }
    xs.sort_by(f64::total_cmp);
    let m = xs.len() / 2;
    Some(if xs.len() % 2 == 1 {
      xs[m]
    } else {
      f64::midpoint(xs[m - 1], xs[m])
    })
  };
  const PLACEMENT_ROUNDS: usize = 4;
  let place = |l: usize, neighbors: &[Vec<usize>], slot: &mut [f64]| {
    let wanted: Vec<f64> = rows[l]
      .iter()
      .map(|&v| {
        median(neighbors[v].iter().map(|&u| slot[u]).collect())
          .unwrap_or(slot[v])
      })
      .collect();
    for (&v, x) in rows[l].iter().zip(spread_in_order(&wanted)) {
      slot[v] = x;
    }
  };
  for round in 0..=PLACEMENT_ROUNDS {
    for l in 1..layers {
      place(l, &up, &mut slot);
    }
    if round == PLACEMENT_ROUNDS {
      break;
    }
    for l in (0..layers.saturating_sub(1)).rev() {
      place(l, &down, &mut slot);
    }
  }
  let widest = (0..layers).max_by_key(|&l| rows[l].len()).unwrap_or(0);
  let origin = rows[widest].first().map_or(0.0, |&v| slot[v]);
  for x in &mut slot {
    *x = (*x - origin + 1e-6).round();
  }
  let width = (0..total)
    .map(|v| slot[v])
    .fold(f64::NEG_INFINITY, f64::max)
    - (0..total).map(|v| slot[v]).fold(f64::INFINITY, f64::min);
  let offsets = layer_offsets(layer_size, layers - 1);
  let depth_span = offsets[layers - 1].max(0.0);
  let step = if close_up && width > 0.0 && depth_span > 0.0 {
    (INV_GOLDEN * width / depth_span).min(1.0)
  } else {
    1.0
  };
  shift_to_origin(
    (0..n)
      .map(|v| orient_layers(slot[v], offsets[layer[v]] * step, dir))
      .collect(),
  )
}

/// The embedding a `GraphLayout` value asks for.
#[derive(Clone, Debug, Default)]
#[allow(clippy::struct_excessive_bools)]
struct LayoutChoice {
  /// The edges are drawn as plain lines (`DirectedEdges -> False`, or a
  /// `TreePlot`), so a layered tree may hang from any vertex rather than
  /// read its layers off the edge directions.
  plain_lines: bool,
  /// A layered embedding (`"LayeredEmbedding"`, `"LayeredDigraphEmbedding"`,
  /// …), stacking the vertices in layers from a root.
  layered: Option<LayerDirection>,
  /// `"RootVertex" -> v` in a layered spec: the vertex the layering grows
  /// from, instead of every vertex nothing points at.
  layered_root: Option<Expr>,
  /// `"LayerSizeFunction" -> f` in a layered spec: layer `k` is `f[k]`
  /// deep instead of one unit (see [`layer_offsets`]).
  layer_size: Option<Expr>,
  /// The layered spec is `"LayeredDigraphEmbedding"`, which keeps one unit
  /// between neighbors even in a tree (`"LayeredEmbedding"` scales a
  /// tree to unit mean edge length).
  layered_digraph: bool,
  /// `"CircularEmbedding"`: every vertex on one circle, also for graphs
  /// that fall apart into several components.
  circular: bool,
  /// `"LinearEmbedding"`: every vertex on one line, the edges arcs above it.
  linear: bool,
  /// `"PlanarEmbedding"`: a planar graph drawn without crossings.
  planar: bool,
  /// The other named embeddings (`"StarEmbedding"`, `"GridEmbedding"`, …).
  named: Option<NamedLayout>,
  /// `"PackingLayout" -> method`: how the drawings of the components of a
  /// disconnected graph are arranged next to each other.
  packing: Option<PackingMethod>,
}

impl LayoutChoice {
  fn from_option(value: &Expr) -> Self {
    // `{"Dimension" -> 2, "VertexLayout" -> layout}` (what `Graph` makes of
    // a re-graphed graph's layout) is that layout.
    let vertex_layout = match value {
      Expr::List(items) => items.iter().find_map(|i| match i {
        Expr::Rule {
          pattern,
          replacement,
        } if matches!(pattern.as_ref(), Expr::String(s) if s == "VertexLayout") => {
          Some(replacement.as_ref())
        }
        _ => None,
      }),
      _ => None,
    };
    let packing = packing_suboption(value);
    let value = vertex_layout.unwrap_or(value);
    let (layered, layered_root) = match parse_layered_layout(value) {
      Some((dir, root)) => (Some(dir), root),
      None => (None, None),
    };
    let names = |e: &Expr, want: &str| match e {
      Expr::String(s) => s == want,
      Expr::List(items) => {
        matches!(items.first(), Some(Expr::String(s)) if s == want)
      }
      _ => false,
    };
    Self {
      plain_lines: false,
      // `"LayeredDigraphDrawing"` is `GraphPlot`'s older name for it.
      layered_digraph: names(value, "LayeredDigraphEmbedding")
        || names(value, "LayeredDigraphDrawing"),
      circular: layered.is_none() && layout_is_circular(value),
      linear: layered.is_none() && layout_is_linear(value),
      planar: layered.is_none() && layout_is_planar(value),
      named: parse_named_layout(value),
      layered,
      layered_root,
      layer_size: layout_suboption(value, "LayerSizeFunction").cloned(),
      packing,
    }
  }

  /// The vertex positions of this embedding (the automatic layout when
  /// none was named or the named one does not apply).
  /// Whether `positions` come in `GraphPlot`'s units as they are: a radial
  /// drawing, or the components of `graph` embedded one by one and packed
  /// (see [`layout_by_component`]).
  fn is_in_plot_units(&self, graph: &DiGraph<usize, RenderEdgeData>) -> bool {
    // A layered digraph drawing keeps its unit grid: neighbors in a layer
    // one unit apart, so a vertex shape of radius 0.3 fits between them.
    if self.layered.is_some() && self.layered_digraph {
      return true;
    }
    if self.layered.is_some() || self.circular {
      return false;
    }
    match self.named {
      Some(NamedLayout::Radial { .. }) => true,
      Some(NamedLayout::Spring) => weakly_connected_components(graph).len() > 1,
      _ => false,
    }
  }

  fn positions(
    &self,
    graph: &DiGraph<usize, RenderEdgeData>,
    index_map: &HashMap<String, NodeIndex>,
  ) -> Vec<(f64, f64)> {
    let n = graph.node_count();
    if let Some(method) = self.packing
      && !self.circular
      && let components = weakly_connected_components(graph)
      && components.len() > 1
    {
      let inner = Self {
        packing: None,
        ..self.clone()
      };
      return packed_component_layout(
        graph,
        index_map,
        &components,
        method,
        |sub, map| inner.positions(sub, map),
      );
    }
    if let Some(dir) = self.layered {
      let root = self
        .layered_root
        .as_ref()
        .and_then(|r| index_map.get(&vertex_key(r)))
        .map(|idx| idx.index());
      return layered_layout(
        graph,
        dir,
        root,
        !self.layered_digraph,
        true,
        self.layer_size.as_ref(),
        self.plain_lines,
      );
    }
    // `GraphPlot` of a rule list builds an *undirected* graph, so no other
    // layout may read the rules' direction: an acyclic rule list is spring
    // embedded rather than layered like a digraph, and circular orders are
    // those of the undirected graph.
    let undirected;
    let graph = if self.plain_lines {
      undirected = undirected_render_graph(graph);
      &undirected
    } else {
      graph
    };
    if self.circular {
      let optimal = !matches!(
        self.named,
        Some(NamedLayout::Circular {
          optimal_order: false
        })
      );
      let order = if optimal {
        circular_vertex_order(graph)
      } else {
        (0..n).collect()
      };
      return circular_layout_in_order(&order);
    }
    if let Some(layout) = &self.named
      && let Some(pts) = named_layout_positions(layout, graph, index_map)
    {
      return pts;
    }
    if self.linear && n > 1 {
      return linear_layout(n);
    }
    if self.planar {
      return planar_layout(n, &render_graph_pairs(graph))
        .map(normalize_explicit_positions)
        .map_or_else(
          || compute_layout(graph, self.plain_lines),
          |(pts, _, _)| pts,
        );
    }
    compute_layout(graph, self.plain_lines)
  }
}

/// A copy of the rendering graph with every edge marked undirected.
fn undirected_render_graph(
  graph: &DiGraph<usize, RenderEdgeData>,
) -> DiGraph<usize, RenderEdgeData> {
  graph.map(
    |_, &node| node,
    |_, edge| RenderEdgeData {
      directed: false,
      ..edge.clone()
    },
  )
}

/// `GraphEmbedding[Graph[vertices, edges, opts…]]` for a graph without
/// explicit `VertexCoordinates`: the positions its `GraphLayout` (or the
/// automatic layout) gives the vertices — the same ones the graph is drawn
/// with. `None` when the arguments are not a graph.
pub(crate) fn computed_graph_embedding(
  args: &[Expr],
) -> Option<Vec<(f64, f64)>> {
  let args = &splice_option_lists(args)[..];
  let (Expr::List(vertices), Expr::List(raw_edges)) =
    (args.first()?, args.get(1)?)
  else {
    return None;
  };
  let raw_edges: Vec<Expr> = normalize_internal_edge_list(vertices, raw_edges)
    .unwrap_or_else(|| raw_edges.to_vec());
  let mut choice = LayoutChoice::default();
  for opt in &args[2..] {
    if let Some((Expr::Identifier(name), value)) =
      crate::evaluator::dispatch::list_operations::as_rule(opt)
      && name == "GraphLayout"
    {
      choice = LayoutChoice::from_option(value);
    }
  }
  let (graph, index_map) = build_render_graph(vertices, &raw_edges);
  Some(choice.positions(&graph, &index_map))
}

/// Compute vertex positions for the rendered graph.
///
/// Single-component graphs get the existing circular embedding so the
/// output stays stable for the small graphs used in unit tests. Graphs
/// with multiple weakly-connected components are laid out component by
/// component (force-directed once a component is big enough) and the
/// components are packed into a grid, which makes clusters visible — e.g.
/// `Graph[Table[i -> Mod[i^2, 74], {i, 100}]]` renders as 8 clusters.
/// The most vertices a (non-path) tree may have for the automatic layout
/// to draw it as a layered tree; larger trees get a spring-electrical
/// embedding. Wolfram draws a 16-vertex tree layered and a 65-vertex one
/// with springs; the exact cutoff in between is not documented.
const MAX_TIDY_TREE_VERTICES: usize = 32;

/// The most vertices a directed acyclic graph may have for the automatic
/// layout to put it in layers; larger ones get a spring-electrical
/// embedding. Wolfram's front end layers such graphs of 34 and 42 vertices
/// and spring embeds ones of 51 and 140; the exact cutoff in between is not
/// documented.
const MAX_LAYERED_DAG_VERTICES: usize = 50;

/// Whether two edges of `graph` join the same pair of distinct vertices
/// (in either direction).
fn has_parallel_edges(graph: &DiGraph<usize, RenderEdgeData>) -> bool {
  let mut pairs = std::collections::HashSet::new();
  graph.edge_references().any(|e| {
    let (s, d) = (e.source().index(), e.target().index());
    s != d && !pairs.insert((s.min(d), s.max(d)))
  })
}

/// A copy of `graph` that keeps only the first edge joining each pair of
/// vertices (in either direction), the vertices unchanged.
fn without_parallel_edges(
  graph: &DiGraph<usize, RenderEdgeData>,
) -> DiGraph<usize, RenderEdgeData> {
  let mut pairs = std::collections::HashSet::new();
  graph.filter_map(
    |_, &node| Some(node),
    |idx, edge| {
      let (s, d) = graph.edge_endpoints(idx)?;
      let (s, d) = (s.index(), d.index());
      pairs.insert((s.min(d), s.max(d))).then(|| edge.clone())
    },
  )
}

/// Whether every pair of distinct vertices of `graph` is adjacent and at
/// least one pair is joined by several edges (antiparallel or repeated).
fn is_complete_multigraph(graph: &DiGraph<usize, RenderEdgeData>) -> bool {
  let n = graph.node_count();
  let mut pairs = std::collections::HashSet::new();
  let mut repeated = false;
  for e in graph.edge_references() {
    let (s, d) = (e.source().index(), e.target().index());
    if s != d && !pairs.insert((s.min(d), s.max(d))) {
      repeated = true;
    }
  }
  repeated && n >= 3 && pairs.len() == n * (n - 1) / 2
}

/// Automatic layout of `graph`. `plain_lines` says the edges are drawn
/// without arrows (`GraphPlot` of a rule list): the plot then ignores edge
/// directions, so a directed acyclic graph is not put in layers but
/// embedded like an undirected one (a grid of rules `i -> j` comes out as a
/// grid).
fn compute_layout(
  graph: &DiGraph<usize, RenderEdgeData>,
  plain_lines: bool,
) -> Vec<(f64, f64)> {
  let n = graph.node_count();
  if n == 0 {
    return vec![];
  }
  if n == 1 {
    return vec![(0.0, 0.0)];
  }
  if n == 2 {
    // Wolfram puts the first of two vertices on the right.
    return vec![(1.0, 0.0), (0.0, 0.0)];
  }

  let components = weakly_connected_components(graph);

  if components.len() <= 1 {
    // A tree is drawn as one, as Wolfram's automatic layout does: tidily
    // from its root (the one vertex nothing points at, else its center).
    let (root, rooted) = {
      let mut indeg = vec![0usize; n];
      for e in graph.edge_references() {
        if e.weight().directed {
          indeg[e.target().index()] += 1;
        }
      }
      let sources: Vec<usize> = (0..n).filter(|&v| indeg[v] == 0).collect();
      let directed = graph.edge_references().all(|e| e.weight().directed);
      match sources.as_slice() {
        [only] if directed => (*only, true),
        _ => (graph_center(graph), false),
      }
    };
    // Repeated edges (the same step listed once per walk that takes it)
    // do not change the shape: a chain of such bundles is still laid out
    // as a path.
    if tree_children(graph, root).is_none() && has_parallel_edges(graph) {
      let simple = without_parallel_edges(graph);
      if let Some(children) = tree_children(&simple, root) {
        let branching_root = rooted && children[root].len() > 1;
        if !branching_root && let Some(pts) = path_positions(&simple) {
          return from_source(pts, rooted.then_some(root));
        }
      }
    }
    if let Some(children) = tree_children(graph, root) {
      // A path lies along a horizontal line, from the end that comes
      // first among the vertices — unless its edges all lead away from a
      // vertex in its middle: that one is a root with two branches, drawn
      // above them like any other tree.
      let branching_root = rooted && children[root].len() > 1;
      if !branching_root && let Some(pts) = path_positions(graph) {
        return from_source(pts, rooted.then_some(root));
      }
      // A large tree would crowd its deepest layers into a sliver, so
      // Wolfram spreads it out with a spring-electrical embedding instead
      // (its branches then fan out radially from the center).
      if n > MAX_TIDY_TREE_VERTICES {
        // Its edges keep about unit length, so the vertex disks (sized
        // by the drawing's extent) shrink as the tree grows.
        let comp: Vec<usize> = (0..n).collect();
        return unit_mean_edge(force_layout_component(graph, &comp), graph);
      }
      let pts = tidy_tree(&children, root)
        .into_iter()
        .map(|(along, depth)| orient_layers(along, depth, LayerDirection::Top))
        .collect();
      return unit_mean_edge(pts, graph);
    }
    // A graph whose vertices are all adjacent to each other and joined
    // by more than one edge per pair (a complete digraph with both
    // directions listed, say) comes out as a regular polygon, as in
    // Wolfram.
    if is_complete_multigraph(graph) {
      return circular_layout_in_order(&circular_vertex_order(graph));
    }
    // A directed acyclic graph (a Hasse diagram, say) is drawn in layers,
    // every vertex below the longest chain of edges leading to it, as
    // Wolfram's automatic layout does. A small one with a single
    // undirected cycle is layered only when it hangs from one source, like
    // a rooted tree; with several sources (a directed square) it keeps the
    // circle.
    let small_single_cycle = n <= 8 && graph.edge_count() <= n;
    if !plain_lines
      && n <= MAX_LAYERED_DAG_VERTICES
      && (rooted || !small_single_cycle)
      && graph.edge_references().all(|e| e.weight().directed)
      && !petgraph::algo::is_cyclic_directed(graph)
    {
      return layered_layout(
        graph,
        LayerDirection::Top,
        None,
        false,
        false,
        None,
        false,
      );
    }
    // Small paths and single cycles retain their circular arrangement;
    // additional cycles need a spring embedding even with few vertices.
    if !small_single_cycle {
      let comp: Vec<usize> = (0..n).collect();
      return layout_component(graph, &comp);
    }
    return circular_layout_in_order(&circular_vertex_order(graph));
  }

  // Lay out each component independently.
  let mut component_positions: Vec<Vec<(f64, f64)>> =
    Vec::with_capacity(components.len());
  for comp in &components {
    component_positions.push(layout_component(graph, comp));
  }

  pack_components(&components, &component_positions, n)
}

/// `GraphLayout -> "CircularEmbedding"`: the vertices of `order` (indices)
/// counterclockwise on the unit circle, the first at `90° + 360°/n` —
/// where Wolfram starts.
fn circular_layout_in_order(order: &[usize]) -> Vec<(f64, f64)> {
  let n = order.len();
  let mut pts = vec![(0.0, 0.0); n];
  if n <= 1 {
    return pts;
  }
  for (k, &v) in order.iter().enumerate() {
    let angle = PI / 2.0 + (k as f64 + 1.0) * 2.0 * PI / (n as f64);
    pts[v] = (snap_coord(angle.cos()), snap_coord(angle.sin()));
  }
  pts
}

/// The undirected neighbors of every vertex, in the order the edges are
/// listed (self-loops left out).
fn edge_order_adjacency(
  graph: &DiGraph<usize, RenderEdgeData>,
) -> Vec<Vec<usize>> {
  let mut adj = vec![Vec::new(); graph.node_count()];
  for e in graph.edge_references() {
    let (s, d) = (e.source().index(), e.target().index());
    if s != d {
      adj[s].push(d);
      adj[d].push(s);
    }
  }
  adj
}

/// The order `"CircularEmbedding"` puts the vertices in around the
/// circle (its default `"OptimalOrder" -> True`): a depth-first walk from
/// the first vertex of each component that tries the latest-listed
/// neighbor first, following directed edges only forwards. In a
/// component that is a tree whose walk ends in exactly two dead ends, the
/// walk's first run (the root down to the first dead end) is turned
/// round, so the tree is laid out end to end. Directed cycles with one
/// chord use the same reversal when their walk has two dead ends. Decoded from
/// wolframscript's embeddings of random small graphs: this reproduces
/// every tree, about half the other undirected graphs and three quarters
/// of the directed ones.
fn circular_vertex_order(graph: &DiGraph<usize, RenderEdgeData>) -> Vec<usize> {
  let n = graph.node_count();
  let all_directed = graph.edge_references().all(|e| e.weight().directed);
  let strongly_connected = if all_directed {
    petgraph::algo::kosaraju_scc(graph)
      .into_iter()
      .filter(|c| c.len() > 1)
      .map(|c| {
        c.into_iter()
          .map(petgraph::prelude::NodeIndex::index)
          .collect::<Vec<_>>()
      })
      .collect::<Vec<_>>()
  } else {
    Vec::new()
  };
  let mut succ: Vec<Vec<usize>> = vec![Vec::new(); n];
  let mut undirected_edges = vec![0usize; n];
  let mut any_directed = false;
  for e in graph.edge_references() {
    let (s, d) = (e.source().index(), e.target().index());
    if s == d {
      continue;
    }
    succ[s].push(d);
    if e.weight().directed {
      any_directed = true;
    } else {
      succ[d].push(s);
    }
    undirected_edges[s] += 1;
  }
  for list in &mut succ {
    list.sort_unstable_by(|a, b| b.cmp(a));
    list.dedup();
  }
  let undirected = edge_order_adjacency(graph);
  let mut seen = vec![false; n];
  let mut parent = vec![usize::MAX; n];
  let mut order = Vec::with_capacity(n);
  fn visit(
    v: usize,
    succ: &[Vec<usize>],
    seen: &mut [bool],
    parent: &mut [usize],
    out: &mut Vec<usize>,
  ) {
    seen[v] = true;
    out.push(v);
    for &w in &succ[v] {
      if !seen[w] {
        parent[w] = v;
        visit(w, succ, seen, parent, out);
      }
    }
  }
  for root in 0..n {
    if seen[root] {
      continue;
    }
    let start = order.len();
    visit(root, &succ, &mut seen, &mut parent, &mut order);
    if any_directed && !all_directed {
      continue;
    }
    let comp = &mut order[start..];
    let directed_cycle_with_chord = if all_directed {
      let mut indegree = vec![0usize; n];
      for &v in comp.iter() {
        for &w in &succ[v] {
          indegree[w] += 1;
        }
      }
      let branches: Vec<_> = comp
        .iter()
        .copied()
        .filter(|&v| succ[v].len() == 2)
        .collect();
      let joins: Vec<_> =
        comp.iter().copied().filter(|&v| indegree[v] == 2).collect();
      branches.len() == 1
        && joins.len() == 1
        && succ[branches[0]].contains(&joins[0])
        && comp.iter().all(|&v| {
          (1..=2).contains(&succ[v].len()) && (1..=2).contains(&indegree[v])
        })
    } else {
      false
    };
    // A tree: one edge fewer than vertices.
    let edges: usize = comp.iter().map(|&v| undirected_edges[v]).sum();
    if (all_directed
      && (!directed_cycle_with_chord
        || !strongly_connected.iter().any(|scc| {
          scc.len() == comp.len() && comp.iter().all(|v| scc.contains(v))
        })))
      || (!all_directed && edges + 1 != comp.len())
    {
      continue;
    }
    let has_child: std::collections::HashSet<usize> =
      comp[1..].iter().map(|&v| parent[v]).collect();
    let dead_ends = comp[1..].iter().filter(|v| !has_child.contains(v)).count();
    let run = 1 + comp.windows(2).take_while(|w| parent[w[1]] == w[0]).count();
    if dead_ends == 2 && run < comp.len() {
      comp[..run].reverse();
    }
  }
  // A graph whose edges, read without direction, form one simple cycle
  // (`a -> x, b -> y, a -> y, b -> x`) is drawn as that cycle: the
  // directed search above can visit it out of turn (from several roots),
  // which would put non-adjacent vertices next to each other on the
  // circle and cross the edges.
  walk_undirected_cycle(&undirected, &mut order);
  order
}

/// Reorder `comp` (the vertices of a graph, starting at a root) into a walk
/// around its cycle when its edges, ignoring direction, form exactly one
/// simple cycle and `comp` does not already follow it. The walk leaves the
/// root toward the neighbor `comp` visited first.
fn walk_undirected_cycle(adj: &[Vec<usize>], comp: &mut [usize]) {
  let m = comp.len();
  if m < 4 {
    return;
  }
  let members: std::collections::HashSet<usize> =
    comp.iter().copied().collect();
  if comp.iter().any(|&v| {
    adj[v].len() != 2
      || adj[v][0] == adj[v][1]
      || adj[v].iter().any(|w| !members.contains(w))
  }) {
    return;
  }
  let follows = comp.windows(2).all(|w| adj[w[0]].contains(&w[1]))
    && adj[comp[m - 1]].contains(&comp[0]);
  if follows {
    return;
  }
  let root = comp[0];
  let rank = |v: usize| comp.iter().position(|&c| c == v).unwrap_or(m);
  let first = if rank(adj[root][0]) <= rank(adj[root][1]) {
    adj[root][0]
  } else {
    adj[root][1]
  };
  let mut walk = Vec::with_capacity(m);
  walk.push(root);
  let (mut prev, mut cur) = (root, first);
  while cur != root && walk.len() < m {
    walk.push(cur);
    let next = if adj[cur][0] == prev {
      adj[cur][1]
    } else {
      adj[cur][0]
    };
    prev = cur;
    cur = next;
  }
  if walk.len() == m && cur == root {
    comp.copy_from_slice(&walk);
  }
}

/// `1/φ`, the golden ratio's reciprocal: Wolfram's height-to-width ratio
/// for layered and multipartite drawings.
const INV_GOLDEN: f64 = 0.618_033_988_749_894_9;

/// The named embeddings besides the circular, linear, planar and layered
/// ones.
#[derive(Clone, Debug)]
enum NamedLayout {
  /// `"CircularEmbedding"` and its `"OptimalOrder"` setting.
  Circular {
    optimal_order: bool,
  },
  /// `"StarEmbedding"`, optionally with `"Center" -> v`.
  Star {
    center: Option<Expr>,
  },
  /// `"GridEmbedding"`, optionally with `"Dimension" -> {rows, columns}`.
  Grid {
    dimension: Option<(usize, usize)>,
  },
  BipartiteEmbedding,
  /// `{"MultipartiteLayout", "VertexPartition" -> {n1, n2, …}}`.
  Multipartite {
    partition: Vec<usize>,
  },
  SpiralEmbedding,
  /// `"RadialEmbedding"`, optionally with `"RootVertex" -> v`.
  Radial {
    root: Option<Expr>,
    /// `"LayerSizeFunction" -> f`: the ring of depth `k` lies `f[k]`
    /// beyond the ring before it (see [`layer_offsets`]).
    layer_size: Option<Expr>,
  },
  /// `"SpringElectricalEmbedding"` / `"SpringEmbedding"`.
  Spring,
}

/// Read a `GraphLayout` value — a name, or a list of a name and its
/// sub-options — into one of the [`NamedLayout`]s.
fn parse_named_layout(value: &Expr) -> Option<NamedLayout> {
  let (name, subopts): (&str, &[Expr]) = match value {
    Expr::String(s) => (s.as_str(), &[]),
    Expr::List(items) => match items.first() {
      Some(Expr::String(s)) => (s.as_str(), &items[1..]),
      _ => return None,
    },
    _ => return None,
  };
  let sub = |key: &str| {
    subopts.iter().find_map(|o| {
      crate::evaluator::dispatch::list_operations::as_rule(o).and_then(
        |(k, v)| matches!(k, Expr::String(s) if s == key).then_some(v),
      )
    })
  };
  let count = |e: &Expr| match e {
    Expr::Integer(i) if *i > 0 => Some(*i as usize),
    _ => None,
  };
  Some(match name {
    "CircularEmbedding" => NamedLayout::Circular {
      optimal_order: !matches!(sub("OptimalOrder"), Some(Expr::Identifier(s)) if s == "False"),
    },
    "StarEmbedding" => NamedLayout::Star {
      center: sub("Center").cloned(),
    },
    "GridEmbedding" => NamedLayout::Grid {
      dimension: match sub("Dimension") {
        Some(Expr::List(d)) if d.len() == 2 => count(&d[0]).zip(count(&d[1])),
        _ => None,
      },
    },
    "BipartiteEmbedding" => NamedLayout::BipartiteEmbedding,
    "MultipartiteLayout" | "MultipartiteEmbedding" => {
      NamedLayout::Multipartite {
        partition: match sub("VertexPartition") {
          Some(Expr::List(parts)) => parts.iter().filter_map(count).collect(),
          _ => Vec::new(),
        },
      }
    }
    "SpiralEmbedding" => NamedLayout::SpiralEmbedding,
    // `"RadialDrawing"` is `GraphPlot`'s older name for the same method.
    "RadialEmbedding" | "RadialDrawing" => NamedLayout::Radial {
      root: sub("RootVertex").cloned(),
      layer_size: sub("LayerSizeFunction").cloned(),
    },
    "SpringElectricalEmbedding" | "SpringEmbedding" => NamedLayout::Spring,
    _ => return None,
  })
}

/// Wolfram's placement of the parts of a multipartite layout: part `i` on
/// the vertical line `x = i`, its members evenly spaced and centered, with
/// the column height `0.05 (k - 1) + (parts - 1)/φ` for the largest
/// part's `k` members. Each part is a list of vertex indices.
fn multipartite_positions(parts: &[Vec<usize>], n: usize) -> Vec<(f64, f64)> {
  let mut pts = vec![(0.0, 0.0); n];
  let k = parts.iter().map(Vec::len).max().unwrap_or(1);
  let height =
    0.05 * (k as f64 - 1.0) + INV_GOLDEN * (parts.len() as f64 - 1.0).max(1.0);
  let step = if k > 1 {
    height / (k as f64 - 1.0)
  } else {
    height
  };
  for (i, part) in parts.iter().enumerate() {
    let span = part.len() as f64 - 1.0;
    for (j, &v) in part.iter().enumerate() {
      pts[v] = (i as f64, (j as f64 - span / 2.0) * step);
    }
  }
  pts
}

/// Positions for a [`NamedLayout`]; `None` when it does not apply (the
/// caller then falls back to the automatic layout).
fn named_layout_positions(
  layout: &NamedLayout,
  graph: &DiGraph<usize, RenderEdgeData>,
  index_map: &HashMap<String, NodeIndex>,
) -> Option<Vec<(f64, f64)>> {
  let n = graph.node_count();
  if n == 0 {
    return None;
  }
  let lookup = |v: &Expr| index_map.get(&vertex_key(v)).map(|i| i.index());
  match layout {
    NamedLayout::Circular { .. } => None,
    NamedLayout::Star { center } => {
      let c = center.as_ref().and_then(lookup).unwrap_or(0);
      let leaves: Vec<usize> = (0..n).filter(|&v| v != c).collect();
      let l = leaves.len();
      let mut pts = vec![(0.0, 0.0); n];
      for (j, &v) in leaves.iter().enumerate() {
        let angle = if l <= 2 {
          j as f64 * PI
        } else {
          PI / 2.0 + 2.0 * PI * (j as f64 + 2.0) / l as f64
        };
        pts[v] = (snap_coord(angle.cos()), snap_coord(angle.sin()));
      }
      Some(pts)
    }
    NamedLayout::Grid { dimension } => {
      let rows = dimension.map_or_else(
        || ((n as f64).sqrt().floor() as usize).max(1),
        |(r, _)| r,
      );
      let mut components = weakly_connected_components(graph);
      let mut pts = vec![(0.0, 0.0); n];
      for comp in &mut components {
        comp.sort_unstable();
        for (k, &v) in comp.iter().enumerate() {
          pts[v] = ((k / rows + 1) as f64, (k % rows + 1) as f64);
        }
      }
      Some(pack_grid_components(&components, pts))
    }
    NamedLayout::Multipartite { partition }
      if partition.iter().sum::<usize>() == n =>
    {
      let mut parts = Vec::new();
      let mut next = 0;
      for &size in partition {
        parts.push((next..next + size).collect::<Vec<_>>());
        next += size;
      }
      Some(multipartite_positions(&parts, n))
    }
    NamedLayout::Multipartite { .. } => None,
    NamedLayout::BipartiteEmbedding => {
      // Two-color each component breadth-first from its first vertex.
      let adj = edge_order_adjacency(graph);
      let mut color: Vec<Option<usize>> = vec![None; n];
      for root in 0..n {
        if color[root].is_some() {
          continue;
        }
        color[root] = Some(0);
        let mut queue = std::collections::VecDeque::from([root]);
        while let Some(v) = queue.pop_front() {
          let c = color[v].unwrap_or(0);
          for &w in &adj[v] {
            match color[w] {
              None => {
                color[w] = Some(1 - c);
                queue.push_back(w);
              }
              Some(cw) if cw == c => return None,
              Some(_) => {}
            }
          }
        }
      }
      let parts: Vec<Vec<usize>> = (0..2)
        .map(|c| (0..n).filter(|&v| color[v] == Some(c)).collect())
        .collect();
      let mut pts = multipartite_positions(&parts, n);
      // The two columns stand as far apart as the taller one is high.
      let k = parts.iter().map(Vec::len).max().unwrap_or(1) as f64;
      let step = (0.05 * (k - 1.0) + INV_GOLDEN) / (k - 1.0).max(1.0);
      for p in &mut pts {
        p.0 *= k * step;
      }
      Some(pts)
    }
    NamedLayout::SpiralEmbedding => {
      // Points evenly spread along a spiral from pole to pole of a
      // sphere, seen from the side (the generalized spiral of Rakhmanov,
      // Saff and Zhou), in vertex order.
      if n < 2 {
        return None;
      }
      let radius = 0.42 * (n as f64).sqrt();
      let mut theta = 0.0_f64;
      Some(shift_to_origin(
        (0..n)
          .map(|k| {
            let z = -1.0 + 2.0 * k as f64 / (n as f64 - 1.0);
            let s = (1.0 - z * z).max(0.0).sqrt();
            let t = if k == 0 || k == n - 1 {
              0.0
            } else {
              theta += 3.6 / (n as f64).sqrt() / s;
              theta
            };
            (radius * s * t.sin(), radius * z)
          })
          .collect(),
      ))
    }
    NamedLayout::Radial { root, layer_size } => {
      let root = root.as_ref().and_then(lookup);
      let radial = |part: &DiGraph<usize, RenderEdgeData>,
                    root: Option<usize>| {
        radial_layout(
          part,
          root.unwrap_or_else(|| graph_center(part)),
          layer_size.as_ref(),
        )
      };
      let components = weakly_connected_components(graph);
      if components.len() > 1 {
        return Some(layout_by_component(graph, &components, |part, comp| {
          embedded_path_positions(part).unwrap_or_else(|| {
            radial(part, root.and_then(|r| comp.iter().position(|&v| v == r)))
          })
        }));
      }
      // A single edge lies flat, like the one of a disconnected graph.
      if root.is_none()
        && n == 2
        && let Some(pts) = embedded_path_positions(graph)
      {
        return Some(pts);
      }
      Some(radial(graph, root))
    }
    NamedLayout::Spring => {
      let components = weakly_connected_components(graph);
      if components.len() > 1 {
        return Some(layout_by_component(graph, &components, |part, _| {
          reversed_path_positions(part).unwrap_or_else(|| {
            let all: Vec<usize> = (0..part.node_count()).collect();
            unit_mean_edge(force_layout_component(part, &all), part)
          })
        }));
      }
      let comp: Vec<usize> = (0..n).collect();
      Some(force_layout_component(graph, &comp))
    }
  }
}

/// The part of `graph` spanned by the vertices `comp`, renumbered by their
/// position in `comp`.
fn component_subgraph(
  graph: &DiGraph<usize, RenderEdgeData>,
  comp: &[usize],
) -> DiGraph<usize, RenderEdgeData> {
  let mut local = vec![usize::MAX; graph.node_count()];
  let mut sub: DiGraph<usize, RenderEdgeData> = DiGraph::new();
  for (k, &v) in comp.iter().enumerate() {
    local[v] = k;
    sub.add_node(k);
  }
  for edge in graph.edge_references() {
    let (s, d) = (local[edge.source().index()], local[edge.target().index()]);
    if s != usize::MAX && d != usize::MAX {
      sub.add_edge(NodeIndex::new(s), NodeIndex::new(d), edge.weight().clone());
    }
  }
  sub
}

/// A disconnected graph drawn piece by piece: `layout` embeds each of the
/// `components` on its own (it gets the component as a graph and the
/// vertices it is made of), and the drawings are packed side by side,
/// left-aligned in columns that make the block closest to a square.
fn layout_by_component(
  graph: &DiGraph<usize, RenderEdgeData>,
  components: &[Vec<usize>],
  layout: impl Fn(&DiGraph<usize, RenderEdgeData>, &[usize]) -> Vec<(f64, f64)>,
) -> Vec<(f64, f64)> {
  let mut pts = vec![(0.0, 0.0); graph.node_count()];
  for comp in components {
    let part = component_subgraph(graph, comp);
    for (&v, p) in comp.iter().zip(layout(&part, comp)) {
      pts[v] = p;
    }
  }
  pack_component_columns(components, pts, true, false)
}

/// A path that is one of the components of a spring embedding (see
/// [`path_positions`]), drawn from the right: the end that comes first
/// among the vertices last. (Wolfram's spring solvers bend such a path
/// slightly and start it at either end.)
fn reversed_path_positions(
  graph: &DiGraph<usize, RenderEdgeData>,
) -> Option<Vec<(f64, f64)>> {
  let pts = path_positions(graph)?;
  let last = pts.len() as f64 - 1.0;
  Some(pts.into_iter().map(|(x, y)| (last - x, y)).collect())
}

/// A path as a radial embedding draws it (see [`path_positions`]): from
/// the end that comes first among the vertices, except that a single edge
/// runs from the right, its first vertex at 1.
fn embedded_path_positions(
  graph: &DiGraph<usize, RenderEdgeData>,
) -> Option<Vec<(f64, f64)>> {
  let pts = path_positions(graph)?;
  if pts.len() != 2 {
    return Some(pts);
  }
  Some(pts.into_iter().map(|(x, y)| (1.0 - x, y)).collect())
}

/// A path graph laid along a horizontal line with unit steps, from the
/// end that comes first among the vertices; `None` for any other graph.
fn path_positions(
  graph: &DiGraph<usize, RenderEdgeData>,
) -> Option<Vec<(f64, f64)>> {
  let adj = edge_order_adjacency(graph);
  let n = adj.len();
  if n < 2 || adj.iter().any(|a| a.len() > 2) {
    return None;
  }
  let start = (0..n).find(|&v| adj[v].len() <= 1)?;
  let path = tree_children(graph, start)?;
  let mut pts = vec![(0.0, 0.0); n];
  let (mut v, mut k) = (start, 0.0);
  loop {
    pts[v] = (k, 0.0);
    match path[v].first() {
      Some(&next) => {
        v = next;
        k += 1.0;
      }
      None => break,
    }
  }
  Some(pts)
}

/// A path of [`path_positions`] turned so that it runs from `source`, the
/// one vertex its directed edges leave from, when that is one of its ends.
fn from_source(pts: Vec<(f64, f64)>, source: Option<usize>) -> Vec<(f64, f64)> {
  let last = pts.len() as f64 - 1.0;
  match source {
    Some(s) if pts.get(s).is_some_and(|p| p.0 == last) && last > 0.0 => {
      pts.into_iter().map(|(x, y)| (last - x, y)).collect()
    }
    _ => pts,
  }
}

/// The vertex of smallest eccentricity (the first such), treating every
/// edge as undirected.
fn graph_center(graph: &DiGraph<usize, RenderEdgeData>) -> usize {
  let adj = edge_order_adjacency(graph);
  let n = adj.len();
  let eccentricity = |s: usize| {
    let mut dist = vec![usize::MAX; n];
    dist[s] = 0;
    let mut queue = std::collections::VecDeque::from([s]);
    let mut far = 0;
    while let Some(v) = queue.pop_front() {
      far = far.max(dist[v]);
      for &w in &adj[v] {
        if dist[w] == usize::MAX {
          dist[w] = dist[v] + 1;
          queue.push_back(w);
        }
      }
    }
    far
  };
  (0..n).min_by_key(|&v| eccentricity(v)).unwrap_or(0)
}

/// `"RadialEmbedding"`: the breadth-first tree from `root` drawn on
/// concentric circles, depth `d` on the circle of radius `d`; every leaf
/// gets an equal share of the full turn (counterclockwise, the first leaf
/// just past the top) and every inner vertex sits at the middle of the
/// share of its leaves. A `LayerSizeFunction` spaces the circles unevenly
/// (see [`layer_offsets`]). Scaled so the mean edge length is 1.
fn radial_layout(
  graph: &DiGraph<usize, RenderEdgeData>,
  root: usize,
  layer_size: Option<&Expr>,
) -> Vec<(f64, f64)> {
  let adj = edge_order_adjacency(graph);
  let n = adj.len();
  let mut depth = vec![usize::MAX; n];
  let mut children: Vec<Vec<usize>> = vec![Vec::new(); n];
  depth[root] = 0;
  let mut queue = std::collections::VecDeque::from([root]);
  while let Some(v) = queue.pop_front() {
    for &w in &adj[v] {
      if depth[w] == usize::MAX {
        depth[w] = depth[v] + 1;
        children[v].push(w);
        queue.push_back(w);
      }
    }
  }
  // Leaves in depth-first order, so a subtree's leaves are contiguous.
  let mut leaf_range = vec![(0usize, 0usize); n];
  let mut leaves = 0usize;
  fn walk(
    v: usize,
    children: &[Vec<usize>],
    leaves: &mut usize,
    range: &mut [(usize, usize)],
  ) {
    let start = *leaves;
    if children[v].is_empty() {
      *leaves += 1;
    }
    for &c in &children[v] {
      walk(c, children, leaves, range);
    }
    range[v] = (start, *leaves);
  }
  walk(root, &children, &mut leaves, &mut leaf_range);
  let total = leaves.max(1) as f64;
  let deepest = depth
    .iter()
    .filter(|&&d| d != usize::MAX)
    .max()
    .copied()
    .unwrap_or(0);
  let offsets = layer_offsets(layer_size, deepest);
  let mut pts = vec![(0.0, 0.0); n];
  for v in 0..n {
    if depth[v] == usize::MAX || v == root {
      continue;
    }
    let (a, b) = leaf_range[v];
    let mid = (a + b) as f64 / 2.0;
    let angle = PI / 2.0 + 2.0 * PI * mid / total;
    let r = offsets[depth[v]];
    pts[v] = (r * angle.cos(), r * angle.sin());
  }
  unit_rms_edge(pts, graph)
}

/// `pts` scaled so the root mean square of the graph's edge lengths is 1 —
/// the scale of Wolfram's radial drawings, whose edges between two rings
/// (and across a cycle) are not all of one length — and moved to the origin
/// (see [`shift_to_origin`]).
fn unit_rms_edge(
  mut pts: Vec<(f64, f64)>,
  graph: &DiGraph<usize, RenderEdgeData>,
) -> Vec<(f64, f64)> {
  let squares: Vec<f64> = graph
    .edge_references()
    .map(|e| {
      let (p, q) = (pts[e.source().index()], pts[e.target().index()]);
      (p.0 - q.0).powi(2) + (p.1 - q.1).powi(2)
    })
    .filter(|d| *d > 0.0)
    .collect();
  if !squares.is_empty() {
    let rms = (squares.iter().sum::<f64>() / squares.len() as f64).sqrt();
    for p in &mut pts {
      *p = (p.0 / rms, p.1 / rms);
    }
  }
  shift_to_origin(pts)
}

/// `pts` moved so the lowest coordinate on each axis is 0, as Wolfram
/// places its tree, layered, radial and spiral drawings.
fn shift_to_origin(pts: Vec<(f64, f64)>) -> Vec<(f64, f64)> {
  let x0 = pts.iter().map(|p| p.0).fold(f64::INFINITY, f64::min);
  let y0 = pts.iter().map(|p| p.1).fold(f64::INFINITY, f64::min);
  if !x0.is_finite() || !y0.is_finite() {
    return pts;
  }
  pts
    .into_iter()
    .map(|(x, y)| (snap_coord(x - x0), snap_coord(y - y0)))
    .collect()
}

/// `pts` scaled so the graph's edges are 1 long on average — the scale of
/// Wolfram's tree and radial drawings — and moved to the origin (see
/// [`shift_to_origin`]).
fn unit_mean_edge(
  mut pts: Vec<(f64, f64)>,
  graph: &DiGraph<usize, RenderEdgeData>,
) -> Vec<(f64, f64)> {
  let lengths: Vec<f64> = graph
    .edge_references()
    .map(|e| {
      let (p, q) = (pts[e.source().index()], pts[e.target().index()]);
      ((p.0 - q.0).powi(2) + (p.1 - q.1).powi(2)).sqrt()
    })
    .filter(|d| *d > 0.0)
    .collect();
  if !lengths.is_empty() {
    let mean = lengths.iter().sum::<f64>() / lengths.len() as f64;
    for p in &mut pts {
      *p = (p.0 / mean, p.1 / mean);
    }
  }
  shift_to_origin(pts)
}

/// `GraphLayout -> "LinearEmbedding"`: vertices evenly spaced on a line,
/// spanning the same `[-1, 1]` extent `circular_layout` uses so the two
/// layouts scale consistently against `vertex_radius`.
fn linear_layout(n: usize) -> Vec<(f64, f64)> {
  if n <= 1 {
    return vec![(0.0, 0.0); n];
  }
  (0..n)
    .map(|k| (-1.0 + 2.0 * k as f64 / (n - 1) as f64, 0.0))
    .collect()
}

/// `layer`, drawn in the caller's units, mapped onto the internal drawing
/// scale: internal = (caller - `center`) * `scale`.
///
/// The map is spelled with `Translate` and `Scale` rather than a
/// `GeometricTransformation` matrix: those move a `Text` without resizing
/// its glyphs, so a label drawn by a `VertexRenderingFunction` keeps its
/// font size however large or small the layout is.
fn to_internal_units(layer: Expr, scale: f64, center: (f64, f64)) -> Expr {
  if scale == 1.0 && center == (0.0, 0.0) {
    return layer;
  }
  let row =
    |a: f64, b: f64| Expr::List(vec![Expr::Real(a), Expr::Real(b)].into());
  call(
    "Scale",
    vec![
      call("Translate", vec![layer, row(-center.0, -center.1)]),
      row(scale, scale),
      row(0.0, 0.0),
    ],
  )
}

/// Rescale explicit `VertexCoordinates` — which can be given in any unit
/// (a Demonstration's sequence positions commonly run `1..118`, say) — to
/// the same rough diameter-2 extent the auto layouts already produce, so
/// the vertex-size and plot-range heuristics tuned for that scale still
/// give a sensibly-proportioned picture.
fn normalize_explicit_positions(
  pts: Vec<(f64, f64)>,
) -> (Vec<(f64, f64)>, f64, (f64, f64)) {
  let (mut x_min, mut x_max, mut y_min, mut y_max) = (
    f64::INFINITY,
    f64::NEG_INFINITY,
    f64::INFINITY,
    f64::NEG_INFINITY,
  );
  for &(x, y) in &pts {
    x_min = x_min.min(x);
    x_max = x_max.max(x);
    y_min = y_min.min(y);
    y_max = y_max.max(y);
  }
  let extent = (x_max - x_min).max(y_max - y_min);
  if !extent.is_finite() || extent <= 0.0 {
    return (pts, 1.0, (0.0, 0.0));
  }
  let scale = 2.0 / extent;
  let cx = f64::midpoint(x_min, x_max);
  let cy = f64::midpoint(y_min, y_max);
  let scaled = pts
    .into_iter()
    .map(|(x, y)| ((x - cx) * scale, (y - cy) * scale))
    .collect();
  (scaled, scale, (cx, cy))
}

/// Weakly connected components of `graph` (directed edges treated as
/// undirected). Components are returned sorted by size in descending order
/// so the largest cluster ends up in a predictable slot of the grid.
fn weakly_connected_components(
  graph: &DiGraph<usize, RenderEdgeData>,
) -> Vec<Vec<usize>> {
  let n = graph.node_count();
  let mut parent: Vec<usize> = (0..n).collect();

  fn find(parent: &mut [usize], mut x: usize) -> usize {
    while parent[x] != x {
      parent[x] = parent[parent[x]];
      x = parent[x];
    }
    x
  }

  for edge in graph.edge_references() {
    let a = find(&mut parent, edge.source().index());
    let b = find(&mut parent, edge.target().index());
    if a != b {
      parent[a] = b;
    }
  }

  let mut comps: HashMap<usize, Vec<usize>> = HashMap::new();
  for i in 0..n {
    let root = find(&mut parent, i);
    comps.entry(root).or_default().push(i);
  }

  let mut result: Vec<Vec<usize>> = comps.into_values().collect();
  // Sort deterministically: largest first, ties broken by first node index.
  result.sort_by(|a, b| b.len().cmp(&a.len()).then_with(|| a[0].cmp(&b[0])));
  result
}

/// Pack grid components without rescaling their unit lattice. Wolfram pads
/// each component by one eighth of the mean sum of its coordinate spans,
/// then stacks the padded rectangles in columns. Spare column height is
/// distributed after each rectangle, keeping the first rectangle at the top.
fn pack_grid_components(
  components: &[Vec<usize>],
  pts: Vec<(f64, f64)>,
) -> Vec<(f64, f64)> {
  pack_component_columns(components, pts, false, false)
}

/// Pack separately laid-out components (of a layered drawing, say) the
/// way [`pack_grid_components`] does, but with the columns as tall as
/// makes the whole block closest to a square, and each component
/// centered across its column.
fn pack_square_components(
  components: &[Vec<usize>],
  pts: Vec<(f64, f64)>,
) -> Vec<(f64, f64)> {
  pack_component_columns(components, pts, true, true)
}

/// Fill columns of height `column_height` first-fit with rectangles of
/// the given heights: the indices in each column and the height used.
fn fill_columns(
  heights: &[f64],
  column_height: f64,
) -> (Vec<Vec<usize>>, Vec<f64>) {
  let mut columns: Vec<Vec<usize>> = Vec::new();
  let mut used: Vec<f64> = Vec::new();
  for (i, &height) in heights.iter().enumerate() {
    if let Some(col) =
      used.iter().position(|h| h + height <= column_height + 1e-9)
    {
      columns[col].push(i);
      used[col] += height;
    } else {
      columns.push(vec![i]);
      used.push(height);
    }
  }
  (columns, used)
}

/// Stack the components' padded bounding boxes in columns. `square` picks
/// the column height that makes the block closest to a square (otherwise
/// the tallest component sets it); `centered` centers each component
/// across its column (otherwise they are left-aligned).
fn pack_component_columns(
  components: &[Vec<usize>],
  mut pts: Vec<(f64, f64)>,
  square: bool,
  centered: bool,
) -> Vec<(f64, f64)> {
  if components.len() <= 1 {
    return pts;
  }
  let bounds: Vec<_> = components
    .iter()
    .map(|comp| {
      comp.iter().fold(
        (
          f64::INFINITY,
          f64::NEG_INFINITY,
          f64::INFINITY,
          f64::NEG_INFINITY,
        ),
        |(xmin, xmax, ymin, ymax), &v| {
          let (x, y) = pts[v];
          (xmin.min(x), xmax.max(x), ymin.min(y), ymax.max(y))
        },
      )
    })
    .collect();
  let padding = bounds
    .iter()
    .map(|&(x0, x1, y0, y1)| x1 - x0 + y1 - y0)
    .sum::<f64>()
    / (8.0 * components.len() as f64)
    + 1e-5;
  let heights: Vec<_> =
    bounds.iter().map(|b| b.3 - b.2 + 2.0 * padding).collect();
  let widths: Vec<_> =
    bounds.iter().map(|b| b.1 - b.0 + 2.0 * padding).collect();
  let tallest = heights.iter().copied().fold(0.0_f64, f64::max);
  let column_height = if square {
    // Try every column height a run of components could fill and keep
    // the one whose block needs the smallest enclosing square.
    let mut best = (f64::INFINITY, tallest);
    let mut run = 0.0;
    for &h in &heights {
      run += h;
      if run + 1e-9 < tallest {
        continue;
      }
      let (columns, used) = fill_columns(&heights, run);
      let width: f64 = columns
        .iter()
        .map(|col| col.iter().map(|&i| widths[i]).fold(0.0_f64, f64::max))
        .sum();
      let height = used.iter().copied().fold(0.0_f64, f64::max);
      let side = width.max(height);
      if side < best.0 - 1e-9 {
        best = (side, height);
      }
    }
    best.1
  } else {
    tallest
  };
  let (columns, used) = fill_columns(&heights, column_height);
  let mut x = 0.0;
  for (col, &height) in columns.iter().zip(&used) {
    let slack = (column_height - height) / col.len() as f64;
    let width = col.iter().map(|&i| widths[i]).fold(0.0_f64, f64::max);
    let mut y = 0.0;
    for &i in col {
      let (xmin, _, _, ymax) = bounds[i];
      let inset = if centered {
        (width - widths[i]) / 2.0
      } else {
        0.0
      };
      for &v in &components[i] {
        pts[v] = (
          x + inset + padding + pts[v].0 - xmin,
          -y - padding + pts[v].1 - ymax,
        );
      }
      y += heights[i] + slack;
    }
    x += width;
  }
  pts
}

/// The `"PackingLayout"` methods that arrange the components of a
/// disconnected graph.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PackingMethod {
  /// `"ClosestPacking"`: each component as close as possible to the ones
  /// already placed, growing from the upper left.
  Closest,
  /// `"ClosestPackingCenter"`: like `Closest`, growing around the center.
  ClosestCenter,
  /// `"Layered"`: rows of components, filled from the top left.
  Layered,
  /// `"LayeredLeft"`: columns of components, filled from the left.
  LayeredLeft,
  /// `"LayeredTop"`: rows of components, each row centered under the top.
  LayeredTop,
  /// `"NestedGrid"`: the components in the cells of a square grid.
  NestedGrid,
}

/// The `"PackingLayout" -> method` sub-option of a `GraphLayout` value
/// (`{"PackingLayout" -> "Layered"}`, `{"SpringEmbedding", "PackingLayout"
/// -> …}` or `{"VertexLayout" -> …, "PackingLayout" -> …}`). The method
/// may itself be given with sub-options (`{"Layered", …}`).
fn packing_suboption(value: &Expr) -> Option<PackingMethod> {
  let Expr::List(items) = value else {
    return None;
  };
  let method = items.iter().find_map(|o| {
    crate::evaluator::dispatch::list_operations::as_rule(o).and_then(
      |(k, v)| {
        matches!(k, Expr::String(s) if s == "PackingLayout").then_some(v)
      },
    )
  })?;
  let name = match method {
    Expr::String(s) => s.as_str(),
    Expr::List(m) => match m.first() {
      Some(Expr::String(s)) => s.as_str(),
      _ => return None,
    },
    _ => return None,
  };
  Some(match name {
    "ClosestPacking" => PackingMethod::Closest,
    "ClosestPackingCenter" => PackingMethod::ClosestCenter,
    "Layered" => PackingMethod::Layered,
    "LayeredLeft" => PackingMethod::LayeredLeft,
    "LayeredTop" => PackingMethod::LayeredTop,
    "NestedGrid" => PackingMethod::NestedGrid,
    _ => return None,
  })
}

/// A disconnected graph drawn with a `"PackingLayout"`: `layout` embeds
/// each of the `components` on its own (it gets the component as a graph
/// with its own vertex index map), every drawing is scaled to edges one
/// unit long on average, and the drawings are arranged by `method`, the
/// components with the most vertices first.
fn packed_component_layout(
  graph: &DiGraph<usize, RenderEdgeData>,
  index_map: &HashMap<String, NodeIndex>,
  components: &[Vec<usize>],
  method: PackingMethod,
  layout: impl Fn(
    &DiGraph<usize, RenderEdgeData>,
    &HashMap<String, NodeIndex>,
  ) -> Vec<(f64, f64)>,
) -> Vec<(f64, f64)> {
  let mut pts = vec![(0.0, 0.0); graph.node_count()];
  for comp in components {
    let part = component_subgraph(graph, comp);
    let local: HashMap<usize, usize> =
      comp.iter().enumerate().map(|(k, &v)| (v, k)).collect();
    let part_map: HashMap<String, NodeIndex> = index_map
      .iter()
      .filter_map(|(key, idx)| {
        local
          .get(&idx.index())
          .map(|&k| (key.clone(), NodeIndex::new(k)))
      })
      .collect();
    let drawn = unit_mean_edge(layout(&part, &part_map), &part);
    for (&v, p) in comp.iter().zip(drawn) {
      pts[v] = p;
    }
  }
  let mut order: Vec<&Vec<usize>> = components.iter().collect();
  order.sort_by_key(|comp| std::cmp::Reverse(comp.len()));
  let sorted: Vec<Vec<usize>> = order.into_iter().cloned().collect();
  pack_components_by(&sorted, pts, method)
}

/// Arrange the drawings of `components` (their vertices at `pts`) by
/// `method`, each inside its bounding box with a margin around it, the
/// boxes touching but never overlapping. The first component's box has
/// its upper left corner at the origin (its center, for
/// `"ClosestPackingCenter"`).
fn pack_components_by(
  components: &[Vec<usize>],
  mut pts: Vec<(f64, f64)>,
  method: PackingMethod,
) -> Vec<(f64, f64)> {
  let k = components.len();
  let bounds: Vec<(f64, f64, f64, f64)> = components
    .iter()
    .map(|comp| {
      comp.iter().fold(
        (
          f64::INFINITY,
          f64::NEG_INFINITY,
          f64::INFINITY,
          f64::NEG_INFINITY,
        ),
        |(xmin, xmax, ymin, ymax), &v| {
          let (x, y) = pts[v];
          (xmin.min(x), xmax.max(x), ymin.min(y), ymax.max(y))
        },
      )
    })
    .collect();
  // Half an edge at least between neighbors, more between big drawings.
  let padding = (bounds
    .iter()
    .map(|&(x0, x1, y0, y1)| x1 - x0 + y1 - y0)
    .sum::<f64>()
    / (8.0 * k as f64))
    .max(0.5);
  let sizes: Vec<(f64, f64)> = bounds
    .iter()
    .map(|&(x0, x1, y0, y1)| (x1 - x0 + 2.0 * padding, y1 - y0 + 2.0 * padding))
    .collect();
  // Upper left corner of each box, `y` growing downward.
  let corners = match method {
    PackingMethod::Layered => pack_rows(&sizes, false),
    PackingMethod::LayeredTop => pack_rows(&sizes, true),
    // Columns are rows with the axes swapped.
    PackingMethod::LayeredLeft => {
      let swapped: Vec<(f64, f64)> =
        sizes.iter().map(|&(w, h)| (h, w)).collect();
      pack_rows(&swapped, false)
        .into_iter()
        .map(|(x, y)| (y, x))
        .collect()
    }
    PackingMethod::NestedGrid => pack_grid(&sizes),
    PackingMethod::Closest | PackingMethod::ClosestCenter => {
      pack_closest(&sizes, method == PackingMethod::ClosestCenter)
    }
  };
  for (i, comp) in components.iter().enumerate() {
    let (xmin, _, _, ymax) = bounds[i];
    let (cx, cy) = corners[i];
    for &v in comp {
      pts[v] = (
        cx + padding + pts[v].0 - xmin,
        -cy - padding + pts[v].1 - ymax,
      );
    }
  }
  pts
}

/// Boxes of `sizes` in rows, left to right and rows top to bottom, with
/// the row width that makes the block closest to a square. Each row is
/// aligned on the left, or `centered` on the block's middle; the boxes of
/// a row hang from its top.
fn pack_rows(sizes: &[(f64, f64)], centered: bool) -> Vec<(f64, f64)> {
  let fill = |limit: f64| {
    let mut rows: Vec<Vec<usize>> = Vec::new();
    let mut row_width = 0.0;
    for (i, &(w, _)) in sizes.iter().enumerate() {
      match rows.last_mut() {
        Some(row) if row_width + w <= limit + 1e-9 => {
          row.push(i);
          row_width += w;
        }
        _ => {
          rows.push(vec![i]);
          row_width = w;
        }
      }
    }
    rows
  };
  let extent = |rows: &[Vec<usize>]| {
    let width = rows
      .iter()
      .map(|r| r.iter().map(|&i| sizes[i].0).sum::<f64>())
      .fold(0.0_f64, f64::max);
    let height: f64 = rows
      .iter()
      .map(|r| r.iter().map(|&i| sizes[i].1).fold(0.0_f64, f64::max))
      .sum();
    (width, height)
  };
  let widest = sizes.iter().map(|s| s.0).fold(0.0_f64, f64::max);
  let mut best = (f64::INFINITY, widest);
  let mut run = 0.0;
  for &(w, _) in sizes {
    run += w;
    if run + 1e-9 < widest {
      continue;
    }
    let (width, height) = extent(&fill(run));
    if width.max(height) < best.0 - 1e-9 {
      best = (width.max(height), run);
    }
  }
  let rows = fill(best.1);
  let (block_width, _) = extent(&rows);
  let mut corners = vec![(0.0, 0.0); sizes.len()];
  let mut y = 0.0;
  for row in &rows {
    let row_width: f64 = row.iter().map(|&i| sizes[i].0).sum();
    let mut x = if centered {
      (block_width - row_width) / 2.0
    } else {
      0.0
    };
    for &i in row {
      corners[i] = (x, y);
      x += sizes[i].0;
    }
    y += row.iter().map(|&i| sizes[i].1).fold(0.0_f64, f64::max);
  }
  corners
}

/// Boxes of `sizes` in the cells of a grid of `⌈√k⌉` columns, filled row
/// by row; a column is as wide as its widest box, a row as tall as its
/// tallest, and each box is centered in its cell.
fn pack_grid(sizes: &[(f64, f64)]) -> Vec<(f64, f64)> {
  let k = sizes.len();
  let cols = ((k as f64).sqrt().ceil() as usize).max(1);
  let rows = k.div_ceil(cols);
  let mut col_width = vec![0.0_f64; cols];
  let mut row_height = vec![0.0_f64; rows];
  for (i, &(w, h)) in sizes.iter().enumerate() {
    col_width[i % cols] = col_width[i % cols].max(w);
    row_height[i / cols] = row_height[i / cols].max(h);
  }
  let starts = |lengths: &[f64]| {
    lengths
      .iter()
      .scan(0.0, |acc, &l| {
        let start = *acc;
        *acc += l;
        Some(start)
      })
      .collect::<Vec<f64>>()
  };
  let (xs, ys) = (starts(&col_width), starts(&row_height));
  sizes
    .iter()
    .enumerate()
    .map(|(i, &(w, h))| {
      let (c, r) = (i % cols, i / cols);
      (
        xs[c] + (col_width[c] - w) / 2.0,
        ys[r] + (row_height[r] - h) / 2.0,
      )
    })
    .collect()
}

/// The most components the closest packings place one by one against
/// every box placed before; more fall back to rows (see [`pack_rows`]).
const MAX_CLOSEST_PACKED_COMPONENTS: usize = 80;

/// Boxes of `sizes` placed one after another, each touching an earlier
/// one along a side (flush with one of its corners) without overlapping
/// any. Packed from the upper left (`centered` false), a box goes where
/// the block stays closest to a square, the highest and then leftmost
/// such spot winning; packed around the `centered` first box, it goes
/// where the block reaches least far from the center, the spot nearest
/// to the center winning.
fn pack_closest(sizes: &[(f64, f64)], centered: bool) -> Vec<(f64, f64)> {
  if sizes.len() > MAX_CLOSEST_PACKED_COMPONENTS {
    return pack_rows(sizes, centered);
  }
  const EPS: f64 = 1e-9;
  let mut placed: Vec<(f64, f64, f64, f64)> = Vec::with_capacity(sizes.len());
  let mut corners = Vec::with_capacity(sizes.len());
  for &(w, h) in sizes {
    let Some(&(x0, y0, x1, y1)) = placed.first() else {
      let corner = if centered {
        (-w / 2.0, -h / 2.0)
      } else {
        (0.0, 0.0)
      };
      placed.push((corner.0, corner.1, corner.0 + w, corner.1 + h));
      corners.push(corner);
      continue;
    };
    let mut block = (x0, y0, x1, y1);
    for b in &placed[1..] {
      block = (
        block.0.min(b.0),
        block.1.min(b.1),
        block.2.max(b.2),
        block.3.max(b.3),
      );
    }
    let mut best: Option<((f64, f64, f64), (f64, f64))> = None;
    for b in &placed {
      let candidates = [
        (b.2, b.1),
        (b.2, b.3 - h),
        (b.0 - w, b.1),
        (b.0 - w, b.3 - h),
        (b.0, b.3),
        (b.2 - w, b.3),
        (b.0, b.1 - h),
        (b.2 - w, b.1 - h),
      ];
      for (x, y) in candidates {
        if !centered && (x < -EPS || y < -EPS) {
          continue;
        }
        let overlaps = placed.iter().any(|o| {
          x < o.2 - EPS
            && x + w > o.0 + EPS
            && y < o.3 - EPS
            && y + h > o.1 + EPS
        });
        if overlaps {
          continue;
        }
        let grown = (
          block.0.min(x),
          block.1.min(y),
          block.2.max(x + w),
          block.3.max(y + h),
        );
        let score = if centered {
          let reach = [grown.0, grown.1, grown.2, grown.3]
            .iter()
            .map(|c| c.abs())
            .fold(0.0_f64, f64::max);
          let (mx, my) = (x + w / 2.0, y + h / 2.0);
          (reach, mx.hypot(my), 0.0)
        } else {
          ((grown.2 - grown.0).max(grown.3 - grown.1), y, x)
        };
        let better = match &best {
          None => true,
          Some((s, _)) => {
            score.0 < s.0 - EPS
              || ((score.0 - s.0).abs() <= EPS
                && (score.1 < s.1 - EPS
                  || ((score.1 - s.1).abs() <= EPS && score.2 < s.2 - EPS)))
          }
        };
        if better {
          best = Some((score, (x, y)));
        }
      }
    }
    // Some side of the block is always free, so a spot is always found.
    let (x, y) = best.map_or((block.2, block.1), |(_, c)| c);
    placed.push((x, y, x + w, y + h));
    corners.push((x, y));
  }
  corners
}

/// Lay out a single component in a local [-1, 1]^2 coordinate system.
/// Small components with at most one cycle use a circular layout; others use
/// a Fruchterman-Reingold force-directed layout with deterministic
/// initialization so the output is reproducible.
fn layout_component(
  graph: &DiGraph<usize, RenderEdgeData>,
  comp: &[usize],
) -> Vec<(f64, f64)> {
  let m = comp.len();
  if m == 0 {
    return vec![];
  }
  if m == 1 {
    return vec![(0.0, 0.0)];
  }
  let on_circle = |k: usize| {
    let angle = PI / 2.0 + (k as f64) * 2.0 * PI / (m as f64);
    (angle.cos(), angle.sin())
  };
  if m == 2 {
    return (0..m).map(on_circle).collect();
  }
  // A small single cycle comes out as a regular polygon, its vertices in
  // the order the cycle visits them. Any other small component (a tree,
  // say) gets a spring embedding, as in Wolfram: placing it on a circle
  // would cross its edges.
  if m <= 8
    && let Some(order) = single_cycle_order(graph, comp)
  {
    let mut pos = vec![(0.0, 0.0); m];
    for (k, local) in order.into_iter().enumerate() {
      pos[local] = on_circle(k);
    }
    return pos;
  }
  force_layout_component(graph, comp)
}

/// When the component `comp` is a single cycle (every vertex joined to
/// exactly two others, ignoring self-loops), the local indices of its
/// vertices in the order the cycle visits them, starting at `comp[0]` and
/// heading to the neighbor that comes first in `comp`.
fn single_cycle_order(
  graph: &DiGraph<usize, RenderEdgeData>,
  comp: &[usize],
) -> Option<Vec<usize>> {
  let m = comp.len();
  let local: HashMap<usize, usize> =
    comp.iter().enumerate().map(|(i, &v)| (v, i)).collect();
  let mut neighbors: Vec<Vec<usize>> = vec![Vec::new(); m];
  for e in graph.edge_references() {
    if let (Some(&a), Some(&b)) = (
      local.get(&e.source().index()),
      local.get(&e.target().index()),
    ) && a != b
    {
      neighbors[a].push(b);
      neighbors[b].push(a);
    }
  }
  for list in &mut neighbors {
    list.sort_unstable();
    list.dedup();
    if list.len() != 2 {
      return None;
    }
  }
  let mut order = vec![0];
  let (mut prev, mut cur) = (0, neighbors[0][0]);
  while cur != 0 {
    order.push(cur);
    let next = if neighbors[cur][0] == prev {
      neighbors[cur][1]
    } else {
      neighbors[cur][0]
    };
    (prev, cur) = (cur, next);
    if order.len() > m {
      return None;
    }
  }
  (order.len() == m).then_some(order)
}

/// A Fruchterman-Reingold force-directed layout of one component, scaled
/// to fit [-1, 1]^2. Two deterministic starts compete by their final
/// spring energy, avoiding crossed local minima without randomizing output.
fn force_layout_component(
  graph: &DiGraph<usize, RenderEdgeData>,
  comp: &[usize],
) -> Vec<(f64, f64)> {
  let m = comp.len();
  if m <= 1 {
    return vec![(0.0, 0.0); m];
  }

  // Map global node index → local index within this component.
  let idx_in_comp: HashMap<usize, usize> = comp
    .iter()
    .enumerate()
    .map(|(i, &node)| (node, i))
    .collect();

  // Undirected adjacency list for the component.
  let mut adj: Vec<Vec<usize>> = vec![Vec::new(); m];
  for edge in graph.edge_references() {
    let si = edge.source().index();
    let di = edge.target().index();
    if let (Some(&a), Some(&b)) = (idx_in_comp.get(&si), idx_in_comp.get(&di))
      && a != b
    {
      adj[a].push(b);
      adj[b].push(a);
    }
  }

  let mut pos = if m >= MULTILEVEL_MIN_VERTICES {
    multilevel_spring_layout(&adj)
  } else {
    two_start_spring_layout(&adj)
  };

  // Turn the layout so its long axis runs horizontally, the way Wolfram's
  // spring embeddings come out.
  let (mx, my) = pos
    .iter()
    .fold((0.0, 0.0), |(a, b), &(x, y)| (a + x, b + y));
  let (mx, my) = (mx / m as f64, my / m as f64);
  let (mut cxx, mut cyy, mut cxy) = (0.0_f64, 0.0_f64, 0.0_f64);
  for &(x, y) in &pos {
    cxx += (x - mx) * (x - mx);
    cyy += (y - my) * (y - my);
    cxy += (x - mx) * (y - my);
  }
  let theta = 0.5 * (2.0 * cxy).atan2(cxx - cyy);
  let (sin, cos) = (-theta).sin_cos();
  for p in &mut pos {
    let (x, y) = (p.0 - mx, p.1 - my);
    *p = (x * cos - y * sin, x * sin + y * cos);
  }

  // Center on the origin and scale the layout to fit [-1, 1]^2 so the
  // spread is kept as it is instead of being squashed against the border.
  let (mut min_x, mut max_x, mut min_y, mut max_y) =
    (f64::MAX, f64::MIN, f64::MAX, f64::MIN);
  for &(x, y) in &pos {
    min_x = min_x.min(x);
    max_x = max_x.max(x);
    min_y = min_y.min(y);
    max_y = max_y.max(y);
  }
  let (cx, cy) = (f64::midpoint(min_x, max_x), f64::midpoint(min_y, max_y));
  let half = ((max_x - min_x).max(max_y - min_y) / 2.0).max(1e-9);
  for p in &mut pos {
    *p = ((p.0 - cx) / half, (p.1 - cy) / half);
  }

  pos
}

/// The single-level spring layout of a small component (given as an
/// undirected adjacency list): two deterministic starts, a sunflower spiral
/// and a DFS circle, compete by their final spring energy.
fn two_start_spring_layout(adj: &[Vec<usize>]) -> Vec<(f64, f64)> {
  let m = adj.len();
  // Deterministic initial placement on a sunflower spiral.
  let golden_angle = PI * (3.0 - (5.0_f64).sqrt());
  let sunflower: Vec<(f64, f64)> = (0..m)
    .map(|i| {
      let r = ((i as f64) + 0.5).sqrt() / (m as f64).sqrt();
      let angle = (i as f64) * golden_angle;
      (r * angle.cos(), r * angle.sin())
    })
    .collect();

  // A DFS circle supplies a different basin of attraction, especially
  // for graphs made of several paths between the same vertices.
  let mut seen = vec![false; m];
  let mut stack = vec![0];
  let mut circular = vec![(0.0, 0.0); m];
  let mut next = 0;
  while let Some(v) = stack.pop() {
    if seen[v] {
      continue;
    }
    seen[v] = true;
    let angle = PI / 2.0 + next as f64 * 2.0 * PI / m as f64;
    circular[v] = (angle.cos(), angle.sin());
    next += 1;
    let mut neighbors = adj[v].clone();
    neighbors.sort_unstable();
    stack.extend(neighbors);
  }

  // Fruchterman-Reingold on the unit square [-1, 1]^2.
  let w = 2.0_f64;
  let h = 2.0_f64;
  let area = w * h;
  let k = (area / (m as f64)).sqrt();
  let iterations = 120;
  let mut best_energy = f64::INFINITY;
  let mut best_positions = Vec::new();
  for mut pos in [sunflower, circular] {
    let temp = w * 0.1;
    let cool = (0.01_f64 / temp).powf(1.0 / iterations as f64);

    spring_iterations(&mut pos, adj, k, temp, cool, iterations);

    // Potential whose gradient gives the forces above. Compare before
    // normalization so an expanded, tangled drawing cannot win by scale.
    let mut energy = 0.0;
    for i in 0..m {
      for j in i + 1..m {
        let distance =
          (pos[i].0 - pos[j].0).hypot(pos[i].1 - pos[j].1).max(1e-4);
        energy -= k * k * distance.ln();
      }
      for &j in &adj[i] {
        if i < j {
          let distance = (pos[i].0 - pos[j].0).hypot(pos[i].1 - pos[j].1);
          energy += distance.powi(3) / (3.0 * k);
        }
      }
    }
    if energy < best_energy {
      best_energy = energy;
      best_positions = pos;
    }
  }
  best_positions
}

/// Fruchterman-Reingold iterations on `pos` with natural edge length `k`:
/// every pair repels, every edge attracts, and each step is clamped by a
/// temperature that starts at `temp` and shrinks by `cool` per iteration.
fn spring_iterations(
  pos: &mut [(f64, f64)],
  adj: &[Vec<usize>],
  k: f64,
  mut temp: f64,
  cool: f64,
  iterations: usize,
) {
  let m = pos.len();
  for _ in 0..iterations {
    let mut disp: Vec<(f64, f64)> = vec![(0.0, 0.0); m];

    // Repulsive force between every pair.
    for i in 0..m {
      for j in (i + 1)..m {
        let dx = pos[i].0 - pos[j].0;
        let dy = pos[i].1 - pos[j].1;
        let d2 = dx * dx + dy * dy;
        let d = d2.sqrt().max(1e-4);
        let force = (k * k) / d;
        let fx = dx / d * force;
        let fy = dy / d * force;
        disp[i].0 += fx;
        disp[i].1 += fy;
        disp[j].0 -= fx;
        disp[j].1 -= fy;
      }
    }

    // Attractive force along edges (each undirected edge is listed twice
    // in `adj`, so we guard on i < j to count it once).
    for i in 0..m {
      for &j in &adj[i] {
        if i >= j {
          continue;
        }
        let dx = pos[i].0 - pos[j].0;
        let dy = pos[i].1 - pos[j].1;
        let d = (dx * dx + dy * dy).sqrt().max(1e-4);
        let force = (d * d) / k;
        let fx = dx / d * force;
        let fy = dy / d * force;
        disp[i].0 -= fx;
        disp[i].1 -= fy;
        disp[j].0 += fx;
        disp[j].1 += fy;
      }
    }

    // Apply displacement, clamped by the current temperature, and keep
    // everything inside [-w/2, w/2] × [-h/2, h/2].
    for i in 0..m {
      let dlen = (disp[i].0 * disp[i].0 + disp[i].1 * disp[i].1)
        .sqrt()
        .max(1e-9);
      let step = dlen.min(temp);
      pos[i].0 += disp[i].0 / dlen * step;
      pos[i].1 += disp[i].1 / dlen * step;
    }

    temp *= cool;
  }
}

/// Components at least this large are laid out by multilevel refinement:
/// a single-level spring layout started from a fixed guess cannot untangle
/// hundreds of vertices, which come out folded over themselves.
const MULTILEVEL_MIN_VERTICES: usize = 64;

/// The coarsest graph of the multilevel hierarchy has at most this many
/// vertices; it is small enough for the two-start layout to settle.
const MULTILEVEL_COARSEST_VERTICES: usize = 24;

/// One coarsening step: a maximal matching that visits vertices by
/// increasing degree and pairs each with its unmatched neighbor of least
/// degree. Returns the coarse adjacency and each vertex's coarse parent, or
/// `None` when the matching shrinks the graph by less than a fifth (a star,
/// say), where further levels would not pay off.
fn coarsen_graph(adj: &[Vec<usize>]) -> Option<(Vec<Vec<usize>>, Vec<usize>)> {
  let n = adj.len();
  let mut order: Vec<usize> = (0..n).collect();
  order.sort_by_key(|&v| (adj[v].len(), v));
  let mut parent = vec![usize::MAX; n];
  let mut count = 0;
  for &v in &order {
    if parent[v] != usize::MAX {
      continue;
    }
    parent[v] = count;
    if let Some(&u) = adj[v]
      .iter()
      .filter(|&&u| u != v && parent[u] == usize::MAX)
      .min_by_key(|&&u| (adj[u].len(), u))
    {
      parent[u] = count;
    }
    count += 1;
  }
  if count * 5 > n * 4 {
    return None;
  }
  let mut coarse: Vec<Vec<usize>> = vec![Vec::new(); count];
  for (v, neighbors) in adj.iter().enumerate() {
    for &u in neighbors {
      if parent[v] != parent[u] {
        coarse[parent[v]].push(parent[u]);
      }
    }
  }
  for list in &mut coarse {
    list.sort_unstable();
    list.dedup();
  }
  Some((coarse, parent))
}

/// A multilevel spring layout (in the manner of Walshaw's and Hu's
/// multilevel force-directed placement, which Wolfram's
/// `"SpringElectricalEmbedding"` also uses): repeatedly coarsen the graph by
/// matchings, lay out the coarsest graph, then at each finer level start
/// every vertex next to its coarse parent and refine with spring iterations.
/// The global shape is fixed while the graph is small, so large meshes and
/// chains come out unfolded.
fn multilevel_spring_layout(adj: &[Vec<usize>]) -> Vec<(f64, f64)> {
  let mut levels = vec![adj.to_vec()];
  let mut parents = Vec::new();
  while levels.last().map_or(0, Vec::len) > MULTILEVEL_COARSEST_VERTICES {
    let Some((coarse, parent)) = coarsen_graph(levels.last().unwrap()) else {
      break;
    };
    levels.push(coarse);
    parents.push(parent);
  }
  let mut pos = two_start_spring_layout(levels.last().unwrap());
  let golden_angle = PI * (3.0 - (5.0_f64).sqrt());
  let iterations = 80;
  for (fine, parent) in levels.iter().rev().skip(1).zip(parents.iter().rev()) {
    let n = fine.len();
    // The layout keeps an extent of about 2 at every level, so the natural
    // edge length shrinks with the vertex count.
    let k = (4.0 / n as f64).sqrt();
    // Matched siblings share a parent; fan them out on a small circle so
    // they never coincide.
    pos = (0..n)
      .map(|v| {
        let (x, y) = pos[parent[v]];
        let angle = v as f64 * golden_angle;
        (x + 0.1 * k * angle.cos(), y + 0.1 * k * angle.sin())
      })
      .collect();
    let temp = 1.5 * k;
    let cool = (0.01_f64 / 1.5).powf(1.0 / iterations as f64);
    spring_iterations(&mut pos, fine, k, temp, cool, iterations);
  }
  pos
}

/// Pack per-component layouts into a global [-1, 1]^2 grid. Cells in the
/// grid are weighted roughly by sqrt(component_size) so a 34-node cluster
/// visually dominates a 2-node cluster, but tiny components still get a
/// visible amount of space.
fn pack_components(
  components: &[Vec<usize>],
  component_positions: &[Vec<(f64, f64)>],
  n: usize,
) -> Vec<(f64, f64)> {
  let mut result = vec![(0.0, 0.0); n];
  let k = components.len();
  if k == 0 {
    return result;
  }

  // Arrange cells in a near-square grid. For k = 8 this gives cols = 3.
  let cols = (k as f64).sqrt().ceil() as usize;
  let rows = k.div_ceil(cols);

  let cell_w = 2.0 / cols as f64;
  let cell_h = 2.0 / rows as f64;

  for (ci, (comp, ps)) in components
    .iter()
    .zip(component_positions.iter())
    .enumerate()
  {
    let row = ci / cols;
    let col = ci % cols;

    // Center of this cell in global coords, shifting rows so the grid is
    // centered around (0, 0) and rows go top→bottom (matches usual reading
    // order once the y-axis is interpreted as math-up).
    let cell_cx = -1.0 + (col as f64 + 0.5) * cell_w;
    let cell_cy = 1.0 - (row as f64 + 0.5) * cell_h;

    // Bounding box of this component's local layout.
    let (mut min_x, mut max_x) = (f64::INFINITY, f64::NEG_INFINITY);
    let (mut min_y, mut max_y) = (f64::INFINITY, f64::NEG_INFINITY);
    for &(x, y) in ps {
      if x < min_x {
        min_x = x;
      }
      if x > max_x {
        max_x = x;
      }
      if y < min_y {
        min_y = y;
      }
      if y > max_y {
        max_y = y;
      }
    }
    let local_cx = f64::midpoint(min_x, max_x);
    let local_cy = f64::midpoint(min_y, max_y);
    let local_w = (max_x - min_x).max(1e-6);
    let local_h = (max_y - min_y).max(1e-6);

    // Fit the component into ~70% of its cell (leaves a visible gutter
    // between clusters), then scale by sqrt(size)/sqrt(max_size) so
    // larger clusters look larger while tiny ones still get a minimum
    // size so single-node components don't shrink to nothing.
    let max_size = components.iter().map(std::vec::Vec::len).max().unwrap_or(1);
    let size_scale =
      ((comp.len() as f64).sqrt() / (max_size as f64).sqrt()).max(0.35);
    let fit_scale = (cell_w * 0.7 / local_w).min(cell_h * 0.7 / local_h);
    let scale = fit_scale * size_scale;

    for (i, &node_idx) in comp.iter().enumerate() {
      let (px, py) = ps[i];
      result[node_idx] = (
        cell_cx + (px - local_cx) * scale,
        cell_cy + (py - local_cy) * scale,
      );
    }
  }

  result
}

pub(crate) fn snap_coord(v: f64) -> f64 {
  for &target in &[0.0, 0.5, -0.5, 1.0, -1.0] {
    if (v - target).abs() < 1e-14 {
      return target;
    }
  }
  v
}

/// The largest radius of a self-loop drawn in a graph, as a fraction of
/// the mean length of the graph's other edges. Wolfram's loops in a large
/// graph are that small (a 100-vertex forest's loops are about a sixth of
/// an edge across their radius).
const SELF_LOOP_EDGE_RATIO: f64 = 0.18;

/// Where an edge label sits: the fraction `t` along the edge and, for a
/// `Placed[label, t]` or `Placed[label, {t, {ax, ay}}]` label, the point of
/// the label (in label-scaled coordinates, `{0.5, 0}` by default: its
/// bottom center) that Wolfram puts 2 printer points above that spot.
/// Unplaced labels and the named positions `"Start"`, `"Middle"` and
/// `"End"` are centered on the edge.
#[derive(Clone, Copy, Debug, PartialEq)]
struct EdgeLabelPlace {
  t: f64,
  anchor: Option<(f64, f64)>,
}

impl EdgeLabelPlace {
  const MIDDLE: EdgeLabelPlace = EdgeLabelPlace {
    t: 0.5,
    anchor: None,
  };

  fn from_position(position: Option<&Expr>) -> EdgeLabelPlace {
    use crate::functions::math_ast::try_eval_to_f64;
    let centered = |t: f64| EdgeLabelPlace { t, anchor: None };
    let anchored = |t: f64, anchor: (f64, f64)| EdgeLabelPlace {
      t,
      anchor: Some(anchor),
    };
    match position {
      None => Self::MIDDLE,
      Some(Expr::String(s)) => match s.as_str() {
        "Start" => centered(0.0),
        "End" => centered(1.0),
        _ => Self::MIDDLE,
      },
      Some(Expr::List(items)) if items.len() == 2 => {
        let anchor = match &items[1] {
          Expr::List(a) if a.len() == 2 => {
            try_eval_to_f64(&a[0]).zip(try_eval_to_f64(&a[1]))
          }
          _ => None,
        };
        match (try_eval_to_f64(&items[0]), anchor) {
          (Some(t), Some(anchor)) => anchored(t, anchor),
          _ => Self::MIDDLE,
        }
      }
      Some(other) => match try_eval_to_f64(other) {
        Some(t) => anchored(t, (0.5, 0.0)),
        None => Self::MIDDLE,
      },
    }
  }

  /// The label's `Text` position for the spot `(x, y)` on the edge.
  fn text_point(&self, x: f64, y: f64) -> Expr {
    let pair =
      |a: f64, b: f64| Expr::List(vec![Expr::Real(a), Expr::Real(b)].into());
    match self.anchor {
      Some(_) => call("Offset", vec![pair(0.0, 2.0), pair(x, y)]),
      None => pair(x, y),
    }
  }

  /// The label's `Text` offset: the anchor in `Text`'s `-1 … 1` scale.
  fn text_offset(&self) -> Option<(f64, f64)> {
    self.anchor.map(|(ax, ay)| (2.0 * ax - 1.0, 2.0 * ay - 1.0))
  }
}

/// An edge label with any `Placed[label, pos]` wrapper looked through,
/// and where it sits.
fn placed_edge_label(label: &Expr) -> (&Expr, EdgeLabelPlace) {
  match label {
    Expr::FunctionCall { name, args }
      if name == "Placed" && !args.is_empty() =>
    {
      (&args[0], EdgeLabelPlace::from_position(args.get(1)))
    }
    other => (other, EdgeLabelPlace::MIDDLE),
  }
}

/// The text of an edge label: strings as they are, `Placed[label, pos]`
/// looked through, anything else in its formatted output form (so
/// `NumberForm[x, 3]` shows as the rounded number).
fn edge_label_text(label: &Expr) -> String {
  let (label, _) = placed_edge_label(label);
  match label {
    Expr::String(s) => s.clone(),
    other => {
      let shown = crate::evaluator::evaluate_expr_to_expr(
        &crate::helpers::call1("ToString", other.clone()),
      );
      match &shown {
        Ok(Expr::String(s)) => s.clone(),
        _ => expr_to_output(other),
      }
    }
  }
}

/// Where the label of a `Labeled[edge, label]` edge sits.
fn edge_label_place_of(mut e: &Expr) -> EdgeLabelPlace {
  while let Expr::FunctionCall { name, args } = e {
    match name.as_str() {
      "Labeled" if args.len() == 2 => return placed_edge_label(&args[1]).1,
      "Style" if args.len() >= 2 => e = &args[0],
      _ => break,
    }
  }
  EdgeLabelPlace::MIDDLE
}

/// Peel off `Labeled[..., label]` and `Style[..., directives...]` wrappers,
/// in any nesting order, returning the innermost expression along with the
/// first label and first color directive encountered.
pub(crate) fn unwrap_edge_wrappers(
  mut expr: &Expr,
) -> (&Expr, Option<String>, Option<Color>) {
  let mut label: Option<String> = None;
  let mut color: Option<Color> = None;
  loop {
    match expr {
      Expr::FunctionCall { name, args }
        if name == "Labeled" && args.len() == 2 =>
      {
        if label.is_none() {
          label = Some(edge_label_text(&args[1]));
        }
        expr = &args[0];
      }
      Expr::FunctionCall { name, args }
        if name == "Style" && args.len() >= 2 =>
      {
        if color.is_none() {
          color = args[1..].iter().find_map(parse_color);
        }
        expr = &args[0];
      }
      _ => break,
    }
  }
  (expr, label, color)
}

/// Peel off `Style[..., directives...]` and `Tooltip[..., tip]` wrappers from a vertex, returning
/// the innermost expression along with the first color directive.
pub(crate) fn unwrap_vertex_style(mut expr: &Expr) -> (&Expr, Option<Color>) {
  let mut color: Option<Color> = None;
  while let Expr::FunctionCall { name, args } = expr {
    if name == "Style" && args.len() >= 2 {
      if color.is_none() {
        color = args[1..].iter().find_map(parse_color);
      }
      expr = &args[0];
    } else if name == "Tooltip" && args.len() == 2 {
      // `Tooltip[v, tip]` only adds a hover hint; the vertex is `v`.
      expr = &args[0];
    } else {
      break;
    }
  }
  (expr, color)
}

/// The vertex an entry of a graph's vertex list names, with the
/// `Style[v, …]`, `Tooltip[v, tip]` and `Labeled[v, label]` annotations
/// around it peeled off.
pub(crate) fn bare_vertex(mut expr: &Expr) -> &Expr {
  while let Expr::FunctionCall { name, args } = expr {
    match name.as_str() {
      "Style" if !args.is_empty() => expr = &args[0],
      "Tooltip" | "Labeled" if args.len() == 2 => expr = &args[0],
      _ => break,
    }
  }
  expr
}

/// Render a `VertexShape -> …` value — typically a nested `Graph[…]` or a
/// `Graphics[…]` expression — to an `Inset[…]` primitive centered at the
/// vertex's layout position. Evaluating it first (rather than nesting the
/// raw expression inside `Inset` and letting the Graphics renderer resolve
/// it later) is what lets a *held* value survive here: `VertexShape` is
/// commonly restored from a stored `Uncompress[…]` blob, whose nested
/// `Graph[…]` calls are themselves unevaluated ASTs. `None` when the value
/// doesn't evaluate to a picture, so the caller falls back to the default
/// disk marker. Also returns the half side of the picture's square.
fn vertex_shape_inset(
  shape: &Expr,
  x: f64,
  y: f64,
  radius: f64,
  explicit_size: bool,
) -> Option<(Expr, f64)> {
  let evaluated = crate::evaluator::evaluate_expr_to_expr(shape).ok()?;
  // `Graph[…]`/`Graphics[…]` stay symbolic under ordinary evaluation (the
  // same way a bare `Graph[…]` typed at top level does) — rendering them
  // to a picture is a separate, explicit step, normally taken only for
  // the outermost displayed expression. A shape nested inside another
  // graph's `VertexShape` needs that same step taken here.
  let rendered = match &evaluated {
    Expr::Graphics { .. } => evaluated,
    // A raster `Image` is inset as is: `Inset` fits it into the vertex's
    // square keeping its aspect ratio.
    Expr::Image { .. } => evaluated,
    Expr::FunctionCall { name, args } if name == "Graph" && args.len() >= 2 => {
      graph_ast(args).ok()?
    }
    Expr::FunctionCall { name, args } if name == "Graphics" => {
      graphics_ast(args).ok()?
    }
    _ => return None,
  };
  if !matches!(rendered, Expr::Graphics { .. } | Expr::Image { .. }) {
    return None;
  }
  let evaluated = rendered;
  // Large enough that a nested picture's own detail (an RNA arc diagram's
  // nested arcs, say) stays legible, without one vertex's icon swallowing
  // its neighbors in the outer layout.
  //
  // A `VertexSize` setting is the size of the picture itself: it fills the
  // square the vertex's marker would have been inscribed in.
  let size = if explicit_size {
    radius * 2.0
  } else {
    radius * 12.0
  };
  let inset = call(
    "Inset",
    vec![
      evaluated,
      Expr::List(vec![Expr::Real(x), Expr::Real(y)].into()),
      id_expr("Center"),
      Expr::List(vec![Expr::Real(size), Expr::Real(size)].into()),
    ],
  );
  Some((inset, size / 2.0))
}

// ---------------------------------------------------------------------------
// FindCycle
// ---------------------------------------------------------------------------

/// A directed arc derived from an input edge. `edge_id` is shared between the
/// two arcs that come from a single undirected edge so a cycle can never reuse
/// the same undirected edge twice. `directed` records whether the originating
/// edge was directed (controls the head used when rendering the result).
#[derive(Clone)]
struct Arc {
  dst: usize,
  edge_id: usize,
  directed: bool,
}

/// Extract the innermost edge expression, peeling Labeled/Style wrappers.
fn fc_unwrap_edge(e: &Expr) -> &Expr {
  unwrap_edge_wrappers(e).0
}

/// Extract an edge's endpoints and directedness from an edge expression
/// (`u <-> v`, `u -> v`, `UndirectedEdge[u, v]`, `DirectedEdge[u, v]`, possibly
/// wrapped in `Labeled`). Returns `(u, v, directed)`.
pub fn edge_endpoints(e: &Expr) -> Option<(Expr, Expr, bool)> {
  match fc_unwrap_edge(e) {
    Expr::FunctionCall { name, args }
      if args.len() == 2
        || args.len() == 3
          && matches!(name.as_str(), "DirectedEdge" | "UndirectedEdge") =>
    {
      let directed = name != "UndirectedEdge" && name != "TwoWayRule";
      Some((args[0].clone(), args[1].clone(), directed))
    }
    Expr::Rule {
      pattern,
      replacement,
    } => Some((pattern.as_ref().clone(), replacement.as_ref().clone(), true)),
    _ => None,
  }
}

/// The vertex `TreePlot` hangs a drawing from when none is named and no
/// single source vertex is there to be the root (a graph with several
/// sources such as a recombining lattice, a cyclic or an undirected one):
/// the graph center, with every edge taken as undirected — the vertex of
/// smallest eccentricity, then of smallest total distance to the others,
/// the last such vertex on a tie. `None` when the graph has a unique source
/// (that vertex is the root) or its edges cannot be read.
pub(crate) fn tree_plot_center_root(graph: &Expr) -> Option<Expr> {
  if unique_source_vertex(graph).is_some() {
    return None;
  }
  let (listed, edges) = match graph {
    Expr::List(edges) => (None, edges),
    Expr::FunctionCall { name, args } if name == "Graph" => {
      match (args.first(), args.get(1)) {
        (Some(Expr::List(vs)), Some(Expr::List(es))) => (Some(vs), es),
        (Some(Expr::List(es)), _) => (None, es),
        _ => return None,
      }
    }
    _ => return None,
  };
  let mut vertices: Vec<Expr> = Vec::new();
  let mut index: HashMap<String, usize> = HashMap::new();
  let mut add = |v: &Expr, vertices: &mut Vec<Expr>| -> usize {
    *index.entry(vertex_key(v)).or_insert_with(|| {
      vertices.push(v.clone());
      vertices.len() - 1
    })
  };
  if let Some(vs) = listed {
    for v in vs {
      add(v, &mut vertices);
    }
  }
  let mut pairs: Vec<(usize, usize)> = Vec::new();
  for e in edges {
    let (u, v, _) = edge_endpoints(e)?;
    let (a, b) = (add(&u, &mut vertices), add(&v, &mut vertices));
    pairs.push((a, b));
  }
  let n = vertices.len();
  if n == 0 {
    return None;
  }
  let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
  for &(a, b) in &pairs {
    if a != b {
      adj[a].push(b);
      adj[b].push(a);
    }
  }
  // (eccentricity, total distance) of a vertex; vertices another
  // component holds are left out of both.
  let spread = |s: usize| {
    let mut dist = vec![usize::MAX; n];
    dist[s] = 0;
    let mut queue = std::collections::VecDeque::from([s]);
    let (mut far, mut total) = (0, 0);
    while let Some(v) = queue.pop_front() {
      far = far.max(dist[v]);
      total += dist[v];
      for &w in &adj[v] {
        if dist[w] == usize::MAX {
          dist[w] = dist[v] + 1;
          queue.push_back(w);
        }
      }
    }
    (far, total)
  };
  // Of several equally central vertices the later one wins (`max_by_key`
  // keeps the last maximum).
  let center = (0..n).max_by_key(|&v| {
    let (far, total) = spread(v);
    std::cmp::Reverse((far, total))
  })?;
  Some(vertices.swap_remove(center))
}

/// The one vertex that directed edges leave but none enter, in an edge
/// list or a `Graph[vertices, edges, …]`; `None` when there is no such
/// vertex or several, or an edge is undirected.
pub(crate) fn unique_source_vertex(graph: &Expr) -> Option<Expr> {
  let edges = match graph {
    Expr::List(edges) => edges,
    Expr::FunctionCall { name, args } if name == "Graph" => match args.get(1) {
      Some(Expr::List(edges)) => edges,
      _ => match args.first() {
        Some(Expr::List(edges)) => edges,
        _ => return None,
      },
    },
    _ => return None,
  };
  let mut tails: Vec<(String, Expr)> = Vec::new();
  let mut heads: std::collections::HashSet<String> =
    std::collections::HashSet::new();
  for e in edges {
    let (u, v, directed) = edge_endpoints(e)?;
    if !directed {
      return None;
    }
    tails.push((vertex_key(&u), u));
    heads.insert(vertex_key(&v));
  }
  let mut sources: Vec<(String, Expr)> = tails
    .into_iter()
    .filter(|(k, _)| !heads.contains(k))
    .collect();
  sources.dedup_by(|a, b| a.0 == b.0);
  let all_same = sources.iter().all(|(k, _)| *k == sources[0].0);
  (!sources.is_empty() && all_same).then(|| sources.swap_remove(0).1)
}

/// EdgeBetweennessCentrality: for each edge, the number of shortest paths (over
/// all ordered vertex pairs) that traverse it, computed by Brandes' algorithm
/// accumulating dependency onto edges. `edge_pairs` are the (i, j) endpoint
/// indices of each edge in list order; the returned values follow that order.
pub fn edge_betweenness_centrality(
  n: usize,
  edge_pairs: &[(usize, usize, bool)],
) -> Vec<f64> {
  betweenness(n, edge_pairs).1
}

/// Brandes' betweenness over the edges `(i, j, directed)`: for every vertex
/// and every edge, the number of shortest paths between other vertex pairs
/// through it (a directed edge is followed from `i` to `j` only). The
/// vertex values of a graph without directed edges count each path from
/// both ends, so they are halved.
pub fn betweenness(
  n: usize,
  edge_pairs: &[(usize, usize, bool)],
) -> (Vec<f64>, Vec<f64>) {
  use std::collections::{HashMap, VecDeque};
  let m = edge_pairs.len();
  let mut adj: Vec<Vec<usize>> = vec![vec![]; n];
  // Parallel edges share the paths between their ends evenly.
  let mut edge_idx: HashMap<(usize, usize), Vec<usize>> = HashMap::new();
  for (k, &(i, j, directed)) in edge_pairs.iter().enumerate() {
    adj[i].push(j);
    edge_idx.entry((i, j)).or_default().push(k);
    if !directed && i != j {
      adj[j].push(i);
      edge_idx.entry((j, i)).or_default().push(k);
    }
  }
  let mut vb = vec![0.0_f64; n];
  let mut eb = vec![0.0_f64; m];
  for s in 0..n {
    let mut dist = vec![-1i64; n];
    let mut sigma = vec![0.0_f64; n];
    let mut pred: Vec<Vec<usize>> = vec![vec![]; n];
    let mut stack = Vec::new();
    let mut queue = VecDeque::new();
    dist[s] = 0;
    sigma[s] = 1.0;
    queue.push_back(s);
    while let Some(v) = queue.pop_front() {
      stack.push(v);
      for &w in &adj[v] {
        if dist[w] < 0 {
          dist[w] = dist[v] + 1;
          queue.push_back(w);
        }
        if dist[w] == dist[v] + 1 {
          sigma[w] += sigma[v];
          pred[w].push(v);
        }
      }
    }
    let mut delta = vec![0.0_f64; n];
    while let Some(w) = stack.pop() {
      for &v in &pred[w] {
        let c = (sigma[v] / sigma[w]) * (1.0 + delta[w]);
        if let Some(parallel) = edge_idx.get(&(v, w)) {
          for &k in parallel {
            eb[k] += c / parallel.len() as f64;
          }
        }
        delta[v] += c;
      }
      if w != s {
        vb[w] += delta[w];
      }
    }
  }
  if !edge_pairs.iter().any(|&(_, _, directed)| directed) {
    for b in &mut vb {
      *b /= 2.0;
    }
  }
  (vb, eb)
}

/// Solve the dense linear system `m x = b` by Gaussian elimination with partial
/// pivoting. Returns `None` if the system is singular.
fn solve_linear_f64(mut m: Vec<Vec<f64>>, mut b: Vec<f64>) -> Option<Vec<f64>> {
  let n = m.len();
  for col in 0..n {
    let mut piv = col;
    for r in (col + 1)..n {
      if m[r][col].abs() > m[piv][col].abs() {
        piv = r;
      }
    }
    if m[piv][col].abs() < 1e-15 {
      return None;
    }
    m.swap(col, piv);
    b.swap(col, piv);
    let d = m[col][col];
    for r in (col + 1)..n {
      let f = m[r][col] / d;
      for c in col..n {
        m[r][c] -= f * m[col][c];
      }
      b[r] -= f * b[col];
    }
  }
  let mut x = vec![0.0_f64; n];
  for i in (0..n).rev() {
    let mut s = b[i];
    for c in (i + 1)..n {
      s -= m[i][c] * x[c];
    }
    x[i] = s / m[i][i];
  }
  Some(x)
}

/// PageRankCentrality: solves (I - alpha P^T) p = (1 - alpha)/n * 1, where
/// P = D^(-1) A is the row-stochastic transition matrix (a zero-out-degree
/// vertex teleports uniformly). The result sums to 1.
pub fn pagerank_centrality(adj: &[Vec<f64>], alpha: f64) -> Option<Vec<f64>> {
  let n = adj.len();
  if n == 0 {
    return Some(vec![]);
  }
  let outdeg: Vec<f64> =
    adj.iter().map(|row| row.iter().sum::<f64>()).collect();
  let mut sys = vec![vec![0.0_f64; n]; n];
  for i in 0..n {
    for j in 0..n {
      let pij = if outdeg[i] > 0.0 {
        adj[i][j] / outdeg[i]
      } else {
        1.0 / n as f64
      };
      // (I - alpha P^T)[j][i] = delta_ij - alpha * P[i][j]
      sys[j][i] = (if i == j { 1.0 } else { 0.0 }) - alpha * pij;
    }
  }
  let b = vec![(1.0 - alpha) / n as f64; n];
  solve_linear_f64(sys, b)
}

/// KatzCentrality: solves (I - alpha A) x = beta for x, the Katz centrality
/// vector x_i = alpha Σ_j A_ij x_j + beta_i. `beta` is the per-vertex bias
/// vector (a scalar beta is expanded to `{beta, …}` by the caller). Uses
/// Gaussian elimination with partial pivoting; returns `None` if the system is
/// singular or `beta` has the wrong length.
pub fn katz_centrality(
  adj: &[Vec<f64>],
  alpha: f64,
  beta: &[f64],
) -> Option<Vec<f64>> {
  let n = adj.len();
  if n == 0 {
    return Some(vec![]);
  }
  if beta.len() != n {
    return None;
  }
  // Augmented matrix M = I - alpha A and right-hand side b = beta.
  let mut m = vec![vec![0.0_f64; n]; n];
  for (i, row) in m.iter_mut().enumerate() {
    for (j, mij) in row.iter_mut().enumerate() {
      *mij = (if i == j { 1.0 } else { 0.0 }) - alpha * adj[i][j];
    }
  }
  let mut b = beta.to_vec();
  for col in 0..n {
    let mut piv = col;
    for r in (col + 1)..n {
      if m[r][col].abs() > m[piv][col].abs() {
        piv = r;
      }
    }
    if m[piv][col].abs() < 1e-15 {
      return None; // singular
    }
    m.swap(col, piv);
    b.swap(col, piv);
    let d = m[col][col];
    for r in (col + 1)..n {
      let f = m[r][col] / d;
      for c in col..n {
        m[r][c] -= f * m[col][c];
      }
      b[r] -= f * b[col];
    }
  }
  let mut x = vec![0.0_f64; n];
  for i in (0..n).rev() {
    let mut s = b[i];
    for c in (i + 1)..n {
      s -= m[i][c] * x[c];
    }
    x[i] = s / m[i][i];
  }
  Some(x)
}

/// Perron eigenvalue and (sum-1 normalized, non-negative) eigenvector of an
/// irreducible non-negative matrix, via the same shifted power iteration used
/// by `eigenvector_centrality`. Used for the strongly-connected components of
/// a directed graph.
pub fn perron_eigenpair(m: &[Vec<f64>]) -> (f64, Vec<f64>) {
  let n = m.len();
  if n == 0 {
    return (0.0, vec![]);
  }
  if n == 1 {
    return (m[0][0], vec![1.0]);
  }
  let maxrow = m
    .iter()
    .map(|row| row.iter().sum::<f64>())
    .fold(0.0_f64, f64::max);
  let c = maxrow + 1.0;
  let mut v = vec![1.0 / n as f64; n];
  for _ in 0..100_000 {
    let mut w = vec![0.0_f64; n];
    for (i, wi) in w.iter_mut().enumerate() {
      let mut s = c * v[i];
      for (j, vj) in v.iter().enumerate() {
        s += m[i][j] * vj;
      }
      *wi = s;
    }
    let norm = w.iter().map(|x| x * x).sum::<f64>().sqrt();
    if norm == 0.0 {
      break;
    }
    for x in &mut w {
      *x /= norm;
    }
    let diff: f64 = v.iter().zip(&w).map(|(a, b)| (a - b).abs()).sum();
    v = w;
    if diff < 1e-14 {
      break;
    }
  }
  // Rayleigh quotient with the unit-norm Perron vector gives M's eigenvalue.
  let mut mv = vec![0.0_f64; n];
  for (i, mvi) in mv.iter_mut().enumerate() {
    for (j, vj) in v.iter().enumerate() {
      *mvi += m[i][j] * vj;
    }
  }
  let lambda: f64 = (0..n).map(|i| v[i] * mv[i]).sum();
  if v.iter().sum::<f64>() < 0.0 {
    for x in &mut v {
      *x = -*x;
    }
  }
  let sum: f64 = v.iter().sum();
  if sum != 0.0 {
    for x in &mut v {
      *x /= sum;
    }
  }
  (lambda, v)
}

/// EigenvectorCentrality: the principal (Perron) eigenvector of the adjacency
/// matrix, made non-negative and normalized so the entries sum to 1. The power
/// iteration uses a spectral shift `A + c I` (c > max degree) so that the
/// dominant eigenvalue is unique even for bipartite graphs (whose adjacency
/// spectrum is symmetric about 0 and would otherwise make plain power iteration
/// oscillate).
pub fn eigenvector_centrality(adj: &[Vec<f64>]) -> Vec<f64> {
  let n = adj.len();
  if n == 0 {
    return vec![];
  }
  if n == 1 {
    return vec![1.0];
  }
  let maxdeg = adj
    .iter()
    .map(|row| row.iter().sum::<f64>())
    .fold(0.0_f64, f64::max);
  let c = maxdeg + 1.0;
  let mut v = vec![1.0 / n as f64; n];
  for _ in 0..100_000 {
    let mut w = vec![0.0_f64; n];
    for (i, wi) in w.iter_mut().enumerate() {
      let mut s = c * v[i];
      for (j, vj) in v.iter().enumerate() {
        s += adj[i][j] * vj;
      }
      *wi = s;
    }
    let norm = w.iter().map(|x| x * x).sum::<f64>().sqrt();
    if norm == 0.0 {
      break;
    }
    for x in &mut w {
      *x /= norm;
    }
    let diff: f64 = v.iter().zip(&w).map(|(a, b)| (a - b).abs()).sum();
    v = w;
    if diff < 1e-14 {
      break;
    }
  }
  // Perron eigenvector is single-signed; orient it non-negative.
  if v.iter().sum::<f64>() < 0.0 {
    for x in &mut v {
      *x = -*x;
    }
  }
  let sum: f64 = v.iter().sum();
  if sum != 0.0 {
    for x in &mut v {
      *x /= sum;
    }
  }
  v
}

/// GraphReciprocity: the fraction of directed edges that are reciprocated (have
/// a reverse edge); self-loops count as reciprocated. An undirected graph with
/// at least one edge has reciprocity 1. Returns `None` (leave unevaluated) for
/// an edgeless graph, a mixed directed/undirected graph, or a multigraph, all
/// of which wolframscript declines to evaluate.
pub fn graph_reciprocity(edges: &[Expr]) -> Option<Expr> {
  use std::collections::HashSet;
  let parsed: Vec<(Expr, Expr, bool)> =
    edges.iter().filter_map(edge_endpoints).collect();
  if parsed.is_empty() || parsed.len() != edges.len() {
    return None; // no edges, or an unparseable edge
  }
  let has_directed = parsed.iter().any(|(_, _, d)| *d);
  let has_undirected = parsed.iter().any(|(_, _, d)| !*d);
  if has_directed && has_undirected {
    return None; // mixed graph
  }
  let key = |u: &Expr, v: &Expr, directed: bool| -> (String, String) {
    let (ku, kv) = (expr_to_string(u), expr_to_string(v));
    if directed || ku <= kv {
      (ku, kv)
    } else {
      (kv, ku)
    }
  };
  let keys: Vec<(String, String)> =
    parsed.iter().map(|(u, v, d)| key(u, v, *d)).collect();
  if keys.iter().collect::<HashSet<_>>().len() != keys.len() {
    return None; // multigraph
  }
  if has_undirected {
    return Some(Expr::Integer(1));
  }
  let dir_set: HashSet<(String, String)> = keys.iter().cloned().collect();
  let reciprocated = parsed
    .iter()
    .filter(|(u, v, _)| {
      let (ku, kv) = (expr_to_string(u), expr_to_string(v));
      ku == kv || dir_set.contains(&(kv, ku))
    })
    .count();
  Some(crate::functions::math_ast::make_rational(
    reciprocated as i128,
    parsed.len() as i128,
  ))
}

/// Build the disjoint union of several graphs: every vertex is relabeled to a
/// consecutive integer 1..N (the first graph keeps 1..n1, the next is shifted by
/// n1, and so on), and the edges are relabeled to match while preserving their
/// direction. `graphs` is a slice of (vertices, edges) pairs.
pub fn graph_disjoint_union(graphs: &[(&[Expr], &[Expr])]) -> Expr {
  use std::collections::HashMap;
  let mut new_vertices: Vec<Expr> = Vec::new();
  let mut new_edges: Vec<Expr> = Vec::new();
  let mut offset = 0usize;
  for (verts, edges) in graphs {
    let mut label: HashMap<String, i128> = HashMap::new();
    for (j, v) in verts.iter().enumerate() {
      let new_id = (offset + j + 1) as i128;
      label.insert(expr_to_string(v), new_id);
      new_vertices.push(Expr::Integer(new_id));
    }
    for e in *edges {
      match edge_endpoints(e) {
        Some((u, v, directed)) => {
          match (
            label.get(&expr_to_string(&u)),
            label.get(&expr_to_string(&v)),
          ) {
            (Some(&nu), Some(&nv)) => {
              // Undirected endpoints are stored canonically as (min, max).
              let (a, b) = if !directed && nu > nv {
                (nv, nu)
              } else {
                (nu, nv)
              };
              new_edges.push(call(
                edge_head(directed),
                vec![Expr::Integer(a), Expr::Integer(b)],
              ));
            }
            _ => new_edges.push(e.clone()),
          }
        }
        None => new_edges.push(e.clone()),
      }
    }
    offset += verts.len();
  }
  call(
    "Graph",
    vec![
      Expr::List(new_vertices.into()),
      Expr::List(new_edges.into()),
    ],
  )
}

/// Merge the given vertices of a graph into the first one (`to_contract[0]`),
/// redirecting edges to that survivor and dropping the resulting self-loops and
/// duplicate edges, then re-canonicalizing the edge order (smaller endpoint
/// first, then the larger) the way wolframscript does. Edge direction is
/// preserved. `gargs` are the arguments of the `Graph[vertices, edges, opts...]`
/// expression. Returns the new graph, or `None` if any listed vertex is absent
/// (callers then leave the graph unchanged).
pub fn contract_vertices_in_graph(
  gargs: &[Expr],
  to_contract: &[Expr],
) -> Option<Expr> {
  use crate::evaluator::pattern_matching::expr_equal;
  if gargs.len() < 2 {
    return None;
  }
  let (Expr::List(vertices), Expr::List(edges)) = (&gargs[0], &gargs[1]) else {
    return None;
  };
  let valid = !to_contract.is_empty()
    && to_contract
      .iter()
      .all(|d| vertices.iter().any(|v| expr_equal(v, d)));
  if !valid {
    return None;
  }
  let survivor = to_contract[0].clone();
  let remap = |v: &Expr| -> Expr {
    if to_contract.iter().any(|d| expr_equal(v, d)) {
      survivor.clone()
    } else {
      v.clone()
    }
  };
  let is_directed =
    |head: &str| head != "UndirectedEdge" && head != "TwoWayRule";
  // Edge head + endpoints (Labeled-aware).
  fn edge_parts(e: &Expr) -> Option<(String, Expr, Expr)> {
    let inner = match e {
      Expr::FunctionCall { name, args }
        if name == "Labeled" && args.len() == 2 =>
      {
        &args[0]
      }
      _ => e,
    };
    match inner {
      Expr::FunctionCall { name, args } if matches!(args.len(), 2 | 3) => {
        Some((name.clone(), args[0].clone(), args[1].clone()))
      }
      Expr::Rule {
        pattern,
        replacement,
      } => Some((
        "Rule".to_string(),
        pattern.as_ref().clone(),
        replacement.as_ref().clone(),
      )),
      _ => None,
    }
  }

  // The contracted vertex goes where the first of the set was.
  let mut new_vertices: Vec<Expr> = Vec::new();
  for v in vertices {
    let v = remap(v);
    if !new_vertices.iter().any(|w| expr_equal(w, &v)) {
      new_vertices.push(v);
    }
  }
  let position = |v: &Expr| new_vertices.iter().position(|w| expr_equal(w, v));

  let mut new_edges: Vec<Expr> = Vec::new();
  for e in edges {
    let Some((head, a, b)) = edge_parts(e) else {
      new_edges.push(e.clone());
      continue;
    };
    let directed = is_directed(&head);
    // Undirected endpoints are stored canonically as (min, max).
    let (na, nb) = {
      let (ra, rb) = (remap(&a), remap(&b));
      if !directed && position(&ra) > position(&rb) {
        (rb, ra)
      } else {
        (ra, rb)
      }
    };
    if expr_equal(&na, &nb) {
      continue; // self-loop
    }
    let dup = new_edges.iter().any(|ex| match edge_parts(ex) {
      Some((eh, ea, eb)) if is_directed(&eh) == directed => {
        if directed {
          expr_equal(&ea, &na) && expr_equal(&eb, &nb)
        } else {
          (expr_equal(&ea, &na) && expr_equal(&eb, &nb))
            || (expr_equal(&ea, &nb) && expr_equal(&eb, &na))
        }
      }
      _ => false,
    });
    if dup {
      continue;
    }
    new_edges.push(match e {
      Expr::Rule { .. } => rule_expr(na, nb),
      _ => call(head.as_str(), vec![na, nb]),
    });
  }
  // Re-canonicalize the edge order by endpoints.
  crate::functions::list_helpers_ast::stable_sort_by(
    &mut new_edges,
    |e1, e2| match (edge_parts(e1), edge_parts(e2)) {
      (Some((_, a1, b1)), Some((_, a2, b2))) => position(&a1)
        .cmp(&position(&a2))
        .then_with(|| position(&b1).cmp(&position(&b2))),
      _ => std::cmp::Ordering::Equal,
    },
  );
  let mut result_args = vec![
    Expr::List(new_vertices.into()),
    Expr::List(new_edges.into()),
  ];
  result_args.extend(gargs[2..].iter().cloned());
  Some(call("Graph", result_args))
}

/// Parse the FindCycle input (first argument) into a vertex list (in first-
/// appearance order, matching VertexList) and the raw edge expressions.
/// Accepts either `Graph[{verts}, {edges}]` or a bare list of edges/rules.
pub(crate) fn fc_parse_input(arg: &Expr) -> Option<(Vec<Expr>, Vec<Expr>)> {
  let raw_edges: Vec<Expr> = match arg {
    Expr::FunctionCall { name, args } if name == "Graph" && args.len() >= 2 => {
      match (&args[0], &args[1]) {
        (Expr::List(_v), Expr::List(e)) => e.iter().cloned().collect(),
        _ => return None,
      }
    }
    Expr::List(edges) => edges.iter().cloned().collect(),
    _ => return None,
  };

  // If the input was a Graph with an explicit vertex list, honor that order.
  if let Expr::FunctionCall { name, args } = arg
    && name == "Graph"
    && args.len() >= 2
    && let Expr::List(v) = &args[0]
  {
    let verts: Vec<Expr> = v.iter().cloned().collect();
    if !verts.is_empty() {
      return Some((verts, raw_edges));
    }
  }

  // Otherwise derive the vertex list from edge endpoints, in first-appearance
  // order (this matches wolframscript's VertexList of an edge list).
  let mut seen: Vec<String> = Vec::new();
  let mut verts: Vec<Expr> = Vec::new();
  let push = |v: &Expr, seen: &mut Vec<String>, verts: &mut Vec<Expr>| {
    let key = expr_to_string(v);
    if !seen.contains(&key) {
      seen.push(key);
      verts.push(v.clone());
    }
  };
  for e in &raw_edges {
    let inner = fc_unwrap_edge(e);
    match inner {
      Expr::FunctionCall { args: eargs, .. }
        if matches!(eargs.len(), 2 | 3) =>
      {
        push(&eargs[0], &mut seen, &mut verts);
        push(&eargs[1], &mut seen, &mut verts);
      }
      Expr::Rule {
        pattern,
        replacement,
      } => {
        push(pattern, &mut seen, &mut verts);
        push(replacement, &mut seen, &mut verts);
      }
      _ => {}
    }
  }
  Some((verts, raw_edges))
}

/// Parse the (optional) kspec second argument into an inclusive length range.
/// Returns (kmin, kmax). `Infinity` (the default) maps to usize::MAX.
pub(crate) fn fc_parse_kspec(arg: Option<&Expr>) -> Option<(usize, usize)> {
  match arg {
    None => Some((1, usize::MAX)),
    Some(Expr::Identifier(s)) if s == "Infinity" => Some((1, usize::MAX)),
    Some(Expr::Integer(k)) if *k >= 1 => Some((1, *k as usize)),
    Some(Expr::List(items)) => match items.len() {
      1 => match &items[0] {
        Expr::Integer(k) if *k >= 1 => Some((*k as usize, *k as usize)),
        _ => None,
      },
      2 => {
        let lo = match &items[0] {
          Expr::Integer(k) if *k >= 1 => *k as usize,
          _ => return None,
        };
        let hi = match &items[1] {
          Expr::Integer(k) if *k >= 1 => *k as usize,
          Expr::Identifier(s) if s == "Infinity" => usize::MAX,
          _ => return None,
        };
        Some((lo, hi))
      }
      _ => None,
    },
    _ => None,
  }
}

/// Parse the (optional) count third argument: number of cycles to return.
/// `All` maps to usize::MAX, default (None) is 1.
pub(crate) fn fc_parse_count(arg: Option<&Expr>) -> Option<usize> {
  match arg {
    None => Some(1),
    Some(Expr::Identifier(s)) if s == "All" || s == "Infinity" => {
      Some(usize::MAX)
    }
    Some(Expr::Integer(n)) if *n >= 0 => Some(*n as usize),
    _ => None,
  }
}

/// Core FindCycle implementation. Returns a list of cycles, each cycle being a
/// list of edge expressions (DirectedEdge / UndirectedEdge).
pub fn find_cycle_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let unevaluated = || Ok(unevaluated("FindCycle", args));

  if args.is_empty() || args.len() > 3 {
    return unevaluated();
  }

  let Some((vertices, raw_edges)) = fc_parse_input(&args[0]) else {
    return unevaluated();
  };
  // Nothing is shorter than one step.
  if let Some(k) = args.get(1)
    && crate::functions::math_ast::try_eval_to_f64(k)
      .is_some_and(|k| k < 1.0 || k.fract() != 0.0)
  {
    return Ok(Expr::List(vec![].into()));
  }
  let Some((kmin, kmax)) = fc_parse_kspec(args.get(1)) else {
    return unevaluated();
  };
  let Some(max_count) = fc_parse_count(args.get(2)) else {
    return unevaluated();
  };

  let n = vertices.len();
  if n == 0 || max_count == 0 {
    return Ok(Expr::List(vec![].into()));
  }

  // Map vertex key -> rank (index in vertex list).
  let mut rank: HashMap<String, usize> = HashMap::new();
  for (i, v) in vertices.iter().enumerate() {
    rank.entry(expr_to_string(v)).or_insert(i);
  }

  // Build the arc adjacency list. Each input edge gets a unique edge_id; an
  // undirected edge contributes two arcs that share that id.
  let mut adj: Vec<Vec<Arc>> = vec![Vec::new(); n];
  let mut next_edge_id = 0usize;
  for e in &raw_edges {
    let inner = fc_unwrap_edge(e);
    let (src, dst, directed) = match inner {
      Expr::FunctionCall { name, args: eargs }
        if matches!(eargs.len(), 2 | 3) =>
      {
        let d = name != "UndirectedEdge" && name != "TwoWayRule";
        (&eargs[0], &eargs[1], d)
      }
      Expr::Rule {
        pattern,
        replacement,
      } => (pattern.as_ref(), replacement.as_ref(), true),
      _ => continue,
    };
    let (Some(&si), Some(&di)) = (
      rank.get(&expr_to_string(src)),
      rank.get(&expr_to_string(dst)),
    ) else {
      continue;
    };
    let id = next_edge_id;
    next_edge_id += 1;
    adj[si].push(Arc {
      dst: di,
      edge_id: id,
      directed,
    });
    if !directed {
      adj[di].push(Arc {
        dst: si,
        edge_id: id,
        directed,
      });
    }
  }

  // Render an edge (src, dst, directed) as the appropriate Expr.
  let render_edge = |s: usize, d: usize, directed: bool| -> Expr {
    call(
      edge_head(directed),
      vec![vertices[s].clone(), vertices[d].clone()],
    )
  };

  // Collect cycles in DFS discovery order. Each cycle is rooted at its minimum
  // rank vertex (the DFS root), and only explores vertices of rank >= root so
  // each undirected/directed simple cycle is enumerated exactly once.
  // Each entry carries (root_rank, edges).
  let mut cycles: Vec<(usize, Vec<Expr>)> = Vec::new();
  // path of (src_vertex, arc) describing edges taken so far.
  let mut path_edges: Vec<(usize, Arc)> = Vec::new();
  let mut on_path = vec![false; n];
  let mut used_edge: HashMap<usize, bool> = HashMap::new();
  // Sorted edge-id sets of undirected cycles already emitted, used to avoid
  // reporting the same undirected cycle in its reverse orientation.
  let mut seen_undirected: std::collections::HashSet<Vec<usize>> =
    std::collections::HashSet::new();

  // We stop early once we have collected enough cycles. For the default count
  // (1) and small/medium counts this avoids enumerating the whole graph; for
  // All (usize::MAX) we enumerate everything.
  for root in 0..n {
    if cycles.len() >= max_count {
      break;
    }
    // Explicit recursion via a helper closure is awkward in Rust, so use an
    // iterative-style recursive fn defined locally.
    #[allow(clippy::too_many_arguments)]
    fn dfs(
      cur: usize,
      root: usize,
      adj: &[Vec<Arc>],
      on_path: &mut [bool],
      path_edges: &mut Vec<(usize, Arc)>,
      used_edge: &mut HashMap<usize, bool>,
      kmin: usize,
      kmax: usize,
      cycles: &mut Vec<(usize, Vec<Expr>)>,
      seen_undirected: &mut std::collections::HashSet<Vec<usize>>,
      max_count: usize,
      render_edge: &dyn Fn(usize, usize, bool) -> Expr,
    ) {
      if cycles.len() >= max_count {
        return;
      }
      for arc in &adj[cur] {
        if cycles.len() >= max_count {
          return;
        }
        if arc.dst < root {
          continue; // keep root as the minimum-rank vertex of the cycle
        }
        if *used_edge.get(&arc.edge_id).unwrap_or(&false) {
          continue; // don't reuse the same input edge
        }
        if arc.dst == root {
          // Completed a cycle back to the root. A length-1 cycle is a
          // self-loop, which FindCycle does not report.
          let len = path_edges.len() + 1;
          if len >= 2 && len >= kmin && len <= kmax {
            // If every edge of the cycle is undirected, the reverse traversal
            // describes the same cycle. Deduplicate by the (sorted) set of
            // originating edge ids so each undirected cycle is reported once,
            // keeping the orientation that DFS discovers first.
            let all_undirected =
              !arc.directed && path_edges.iter().all(|(_, a)| !a.directed);
            let keep = if all_undirected {
              let mut ids: Vec<usize> =
                path_edges.iter().map(|(_, a)| a.edge_id).collect();
              ids.push(arc.edge_id);
              ids.sort_unstable();
              seen_undirected.insert(ids)
            } else {
              true
            };
            if keep {
              let mut cyc: Vec<Expr> = path_edges
                .iter()
                .map(|(s, a)| render_edge(*s, a.dst, a.directed))
                .collect();
              cyc.push(render_edge(cur, arc.dst, arc.directed));
              cycles.push((root, cyc));
              if cycles.len() >= max_count {
                return;
              }
            }
          }
          continue;
        }
        if on_path[arc.dst] {
          continue; // simple cycle: no repeated intermediate vertex
        }
        if path_edges.len() + 1 >= kmax {
          continue; // can't extend further and still close within kmax
        }
        on_path[arc.dst] = true;
        used_edge.insert(arc.edge_id, true);
        path_edges.push((cur, arc.clone()));
        dfs(
          arc.dst,
          root,
          adj,
          on_path,
          path_edges,
          used_edge,
          kmin,
          kmax,
          cycles,
          seen_undirected,
          max_count,
          render_edge,
        );
        path_edges.pop();
        used_edge.insert(arc.edge_id, false);
        on_path[arc.dst] = false;
      }
    }

    on_path[root] = true;
    dfs(
      root,
      root,
      &adj,
      &mut on_path,
      &mut path_edges,
      &mut used_edge,
      kmin,
      kmax,
      &mut cycles,
      &mut seen_undirected,
      max_count,
      &render_edge,
    );
    on_path[root] = false;
  }

  // Selection happens in DFS-discovery order (already truncated to max_count by
  // the search). wolframscript then orders the returned cycles by length
  // ascending, breaking ties by descending root rank and, finally, by reverse
  // discovery order. Reversing the vector first and using a stable sort yields
  // that reverse-discovery tiebreak for cycles that are otherwise equal.
  cycles.reverse();
  cycles.sort_by(|a, b| a.1.len().cmp(&b.1.len()).then_with(|| b.0.cmp(&a.0)));

  Ok(Expr::List(
    cycles
      .into_iter()
      .map(|(_, c)| Expr::List(c.into()))
      .collect(),
  ))
}

/// FindHamiltonianCycle[g] returns a length-1 list holding one Hamiltonian
/// cycle (a cycle visiting every vertex exactly once and returning to the
/// start), or {} when the graph has none.
///
/// wolframscript's single-cycle result is reproducible as a lexicographic
/// greedy depth-first search: start at the first vertex and, at each step,
/// extend to the lowest-ranked reachable unvisited vertex, backtracking on
/// dead ends, until all vertices are visited and an edge closes back to the
/// start. Edges are reported in traversal order.
///
/// The multi-cycle forms (FindHamiltonianCycle[g, k] / [g, All]) enumerate
/// cycles in an order that does not match this greedy search, so they are left
/// unevaluated.
/// FindHamiltonianPath[g] / FindHamiltonianPath[g, s, t] — one path visiting
/// every vertex once, as a vertex list, or `{}` when there is none. The search
/// is a greedy depth-first one that tries the lowest-numbered neighbor first,
/// starting from each vertex in vertex-list order.
pub fn find_hamiltonian_path_ast(
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  let unevaluated = || Ok(unevaluated("FindHamiltonianPath", args));
  if args.len() != 1 && args.len() != 3 {
    return unevaluated();
  }
  let Some((vertices, raw_edges)) = fc_parse_input(&args[0]) else {
    return unevaluated();
  };
  let n = vertices.len();
  let empty = Expr::List(vec![].into());
  if n == 0 {
    return Ok(empty);
  }

  let mut rank: HashMap<String, usize> = HashMap::new();
  for (i, v) in vertices.iter().enumerate() {
    rank.entry(expr_to_string(v)).or_insert(i);
  }

  // Adjacency by destination rank; an undirected edge goes both ways.
  let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
  for e in &raw_edges {
    let inner = fc_unwrap_edge(e);
    let (src, dst, directed) = match inner {
      Expr::FunctionCall { name, args: eargs }
        if matches!(eargs.len(), 2 | 3) =>
      {
        let d = name != "UndirectedEdge" && name != "TwoWayRule";
        (&eargs[0], &eargs[1], d)
      }
      Expr::Rule {
        pattern,
        replacement,
      } => (pattern.as_ref(), replacement.as_ref(), true),
      _ => continue,
    };
    let (Some(&si), Some(&di)) = (
      rank.get(&expr_to_string(src)),
      rank.get(&expr_to_string(dst)),
    ) else {
      continue;
    };
    if si == di {
      continue; // a self-loop never helps a Hamiltonian path
    }
    adj[si].push(di);
    if !directed {
      adj[di].push(si);
    }
  }
  for a in &mut adj {
    a.sort_unstable();
    a.dedup();
  }

  // Optional endpoints.
  let endpoint = |e: &Expr| rank.get(&expr_to_string(e)).copied();
  let (start_only, target) = if args.len() == 3 {
    match (endpoint(&args[1]), endpoint(&args[2])) {
      (Some(s), Some(t)) => (Some(s), Some(t)),
      _ => return Ok(empty),
    }
  } else {
    (None, None)
  };

  fn dfs(
    cur: usize,
    depth: usize,
    n: usize,
    target: Option<usize>,
    adj: &[Vec<usize>],
    visited: &mut [bool],
    path: &mut Vec<usize>,
  ) -> bool {
    if depth == n {
      return target.is_none_or(|t| t == cur);
    }
    for &dst in &adj[cur] {
      if visited[dst] {
        continue;
      }
      visited[dst] = true;
      path.push(dst);
      if dfs(dst, depth + 1, n, target, adj, visited, path) {
        return true;
      }
      path.pop();
      visited[dst] = false;
    }
    false
  }

  let starts: Vec<usize> = match start_only {
    Some(s) => vec![s],
    None => (0..n).collect(),
  };
  for start in starts {
    let mut visited = vec![false; n];
    let mut path = vec![start];
    visited[start] = true;
    if dfs(start, 1, n, target, &adj, &mut visited, &mut path) {
      return Ok(Expr::List(
        path.into_iter().map(|i| vertices[i].clone()).collect(),
      ));
    }
  }
  Ok(empty)
}

/// UndirectedGraph[g] — the same graph with every edge undirected, duplicates
/// dropped (`{1 -> 2, 2 -> 1}` becomes one edge). An already undirected graph
/// comes back unchanged. Otherwise the edges are listed the way Wolfram's
/// adjacency-matrix construction leaves them: vertex by vertex (in
/// `VertexList` order), first the later vertices with an edge *into* it,
/// then those it has an edge *to* (a self-loop among them), each ascending.
pub fn undirected_graph_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let unevaluated = || unevaluated("UndirectedGraph", args);
  let not_a_graph = || {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      "UndirectedGraph::graph: A graph object is expected at position 1 in ",
      &unevaluated(),
      ".",
    ));
    Ok(unevaluated())
  };
  if args.is_empty() {
    return Ok(unevaluated());
  }
  let Some((vertices, raw_edges)) = fc_parse_input(&args[0]) else {
    return not_a_graph();
  };
  let extra: Vec<Expr> = match &args[0] {
    Expr::FunctionCall { name, args: gargs }
      if name == "Graph" && gargs.len() > 2 =>
    {
      gargs[2..].to_vec()
    }
    _ => Vec::new(),
  };

  let key = |e: &Expr| expr_to_string(e);
  let index: HashMap<String, usize> = vertices
    .iter()
    .enumerate()
    .map(|(i, v)| (key(v), i))
    .collect();

  let mut arcs: Vec<(usize, usize)> = Vec::new();
  let mut any_directed = false;
  for e in &raw_edges {
    let inner = fc_unwrap_edge(e);
    let (a, b, directed) = match inner {
      Expr::FunctionCall { name, args: eargs }
        if matches!(eargs.len(), 2 | 3) =>
      {
        (&eargs[0], &eargs[1], name != "UndirectedEdge")
      }
      Expr::Rule {
        pattern,
        replacement,
      } => (pattern.as_ref(), replacement.as_ref(), true),
      _ => return not_a_graph(),
    };
    let (Some(&ia), Some(&ib)) = (index.get(&key(a)), index.get(&key(b)))
    else {
      return not_a_graph();
    };
    any_directed |= directed;
    arcs.push((ia, ib));
    if !directed {
      arcs.push((ib, ia));
    }
  }
  let out: Vec<Expr> = if any_directed {
    let n = vertices.len();
    let mut ins = vec![Vec::new(); n];
    let mut outs = vec![Vec::new(); n];
    for &(a, b) in &arcs {
      if b > a {
        outs[a].push(b);
      } else if a > b {
        ins[b].push(a);
      } else {
        outs[a].push(a);
      }
    }
    let mut out = Vec::new();
    for v in 0..n {
      ins[v].sort_unstable();
      outs[v].sort_unstable();
      let mut done: Vec<usize> = Vec::new();
      for &w in ins[v].iter().chain(outs[v].iter()) {
        if !done.contains(&w) {
          done.push(w);
          out.push(call(
            "UndirectedEdge",
            vec![vertices[v].clone(), vertices[w].clone()],
          ));
        }
      }
    }
    out
  } else {
    raw_edges
      .iter()
      .map(|e| fc_unwrap_edge(e).clone())
      .collect()
  };

  let mut graph_args =
    vec![Expr::List(vertices.into()), Expr::List(out.into())];
  graph_args.extend(extra);
  Ok(call("Graph", graph_args))
}

/// Refine a vertex coloring: each vertex's new color is the rank of
/// (old color, sorted colors of its out-neighbors, sorted colors of its
/// in-neighbors) among all vertices, until the partition stops splitting.
fn refine_colors(colors: &mut [usize], out: &[Vec<usize>], inn: &[Vec<usize>]) {
  loop {
    let keys: Vec<(usize, Vec<usize>, Vec<usize>)> = (0..colors.len())
      .map(|v| {
        let mut o: Vec<usize> = out[v].iter().map(|&w| colors[w]).collect();
        let mut i: Vec<usize> = inn[v].iter().map(|&w| colors[w]).collect();
        o.sort_unstable();
        i.sort_unstable();
        (colors[v], o, i)
      })
      .collect();
    let mut distinct: Vec<&(usize, Vec<usize>, Vec<usize>)> =
      keys.iter().collect();
    distinct.sort();
    distinct.dedup();
    let new: Vec<usize> = keys
      .iter()
      .map(|k| distinct.binary_search(&k).unwrap_or(0))
      .collect();
    let before = colors
      .iter()
      .collect::<std::collections::BTreeSet<_>>()
      .len();
    colors.copy_from_slice(&new);
    if distinct.len() == before {
      return;
    }
  }
}

/// CanonicalGraph[g] — g relabeled 1, 2, …, n so that isomorphic graphs
/// come out identical. Vertices are ordered by their refined degree
/// coloring (lower degree first; for a directed graph a sink before a
/// source), and the ties left over are settled by an individualize-and-
/// refine search for the lexicographically smallest edge list.
pub fn canonical_graph_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let unevaluated = || unevaluated("CanonicalGraph", args);
  if args.len() != 1 {
    return Ok(unevaluated());
  }
  let Some((vertices, raw_edges)) = fc_parse_input(&args[0]) else {
    return Ok(unevaluated());
  };
  let n = vertices.len();
  let key = |e: &Expr| expr_to_string(e);
  let index: HashMap<String, usize> = vertices
    .iter()
    .enumerate()
    .map(|(i, v)| (key(v), i))
    .collect();
  let mut edges: Vec<(usize, usize)> = Vec::new();
  let mut directed = None;
  for e in &raw_edges {
    let (a, b, d) = match fc_unwrap_edge(e) {
      Expr::FunctionCall { name, args: ea } if matches!(ea.len(), 2 | 3) => {
        (&ea[0], &ea[1], name == "DirectedEdge")
      }
      Expr::Rule {
        pattern,
        replacement,
      } => (pattern.as_ref(), replacement.as_ref(), true),
      _ => return Ok(unevaluated()),
    };
    if *directed.get_or_insert(d) != d {
      return Ok(unevaluated());
    }
    let (Some(&ia), Some(&ib)) = (index.get(&key(a)), index.get(&key(b)))
    else {
      return Ok(unevaluated());
    };
    edges.push((ia, ib));
  }
  let directed = directed.unwrap_or(false);
  let mut out = vec![Vec::new(); n];
  let mut inn = vec![Vec::new(); n];
  for &(a, b) in &edges {
    out[a].push(b);
    inn[b].push(a);
    if !directed {
      out[b].push(a);
      inn[a].push(b);
    }
  }
  // Initial color: degree, and for a directed graph out-degree next.
  let mut colors: Vec<usize> = {
    let keys: Vec<(usize, usize)> = (0..n)
      .map(|v| {
        if directed {
          (out[v].len() + inn[v].len(), out[v].len())
        } else {
          (out[v].len(), 0)
        }
      })
      .collect();
    let mut distinct = keys.clone();
    distinct.sort_unstable();
    distinct.dedup();
    keys
      .iter()
      .map(|k| distinct.binary_search(k).unwrap_or(0))
      .collect()
  };
  refine_colors(&mut colors, &out, &inn);

  let relabeled = |labels: &[usize]| -> Vec<(usize, usize)> {
    let mut es: Vec<(usize, usize)> = edges
      .iter()
      .map(|&(a, b)| {
        let (la, lb) = (labels[a], labels[b]);
        if directed || la <= lb {
          (la, lb)
        } else {
          (lb, la)
        }
      })
      .collect();
    es.sort_unstable();
    es
  };
  // Depth-first individualization: split the first cell of more than one
  // vertex on each of its members in turn, keeping the smallest edge list.
  //
  // Two leaves with the same edge list differ by an automorphism of the
  // graph. A member of a cell that such an automorphism (one that leaves
  // the vertices individualized so far in place) maps an already tried
  // member onto heads a subtree with the very same leaves, so it is
  // skipped. Without this a graph with many interchangeable vertices (the
  // leaves of a star) has more leaves than can be visited.
  struct Search<'a> {
    out: &'a [Vec<usize>],
    inn: &'a [Vec<usize>],
    relabeled: &'a dyn Fn(&[usize]) -> Vec<(usize, usize)>,
    best: Option<(Vec<(usize, usize)>, Vec<usize>)>,
    automorphisms: Vec<Vec<usize>>,
    path: Vec<usize>,
    budget: usize,
  }
  impl Search<'_> {
    /// Whether a known automorphism fixing the current path maps one of
    /// `tried` onto `v`.
    fn equivalent_to_tried(&self, v: usize, tried: &[usize]) -> bool {
      if tried.is_empty() || self.automorphisms.is_empty() {
        return false;
      }
      let n = self.out.len();
      let mut parent: Vec<usize> = (0..n).collect();
      fn find(parent: &mut [usize], mut x: usize) -> usize {
        while parent[x] != x {
          parent[x] = parent[parent[x]];
          x = parent[x];
        }
        x
      }
      for g in &self.automorphisms {
        if self.path.iter().any(|&p| g[p] != p) {
          continue;
        }
        for (x, &y) in g.iter().enumerate() {
          let (rx, ry) = (find(&mut parent, x), find(&mut parent, y));
          parent[rx] = ry;
        }
      }
      let root = find(&mut parent, v);
      tried.iter().any(|&u| find(&mut parent, u) == root)
    }

    fn run(&mut self, colors: Vec<usize>) {
      if self.budget == 0 {
        return;
      }
      self.budget -= 1;
      let n = colors.len();
      let mut counts = vec![0usize; n];
      for &c in &colors {
        counts[c] += 1;
      }
      let Some(cell) = (0..n).find(|&c| counts[c] > 1) else {
        let candidate = (self.relabeled)(&colors);
        match &self.best {
          Some((b, labels)) if candidate == *b => {
            // The vertex carrying each label here is the image of the
            // vertex carrying it in the best labeling.
            let mut at_label = vec![0usize; n];
            for (v, &l) in colors.iter().enumerate() {
              at_label[l] = v;
            }
            self
              .automorphisms
              .push(labels.iter().map(|&l| at_label[l]).collect());
          }
          Some((b, _)) if candidate > *b => {}
          _ => self.best = Some((candidate, colors)),
        }
        return;
      };
      let mut tried: Vec<usize> = Vec::new();
      for v in (0..n).filter(|&v| colors[v] == cell) {
        if self.equivalent_to_tried(v, &tried) {
          continue;
        }
        tried.push(v);
        // `v` takes the cell's first label; the rest of the cell shifts up.
        let mut split: Vec<usize> = colors
          .iter()
          .enumerate()
          .map(|(w, &c)| {
            if c > cell || (c == cell && w != v) {
              2 * c + 1
            } else {
              2 * c
            }
          })
          .collect();
        let mut distinct = split.clone();
        distinct.sort_unstable();
        distinct.dedup();
        for c in &mut split {
          *c = distinct.binary_search(c).unwrap_or(0);
        }
        refine_colors(&mut split, self.out, self.inn);
        self.path.push(v);
        self.run(split);
        self.path.pop();
        if self.budget == 0 {
          return;
        }
      }
    }
  }
  let mut search = Search {
    out: &out,
    inn: &inn,
    relabeled: &relabeled,
    best: None,
    automorphisms: Vec::new(),
    path: Vec::new(),
    budget: 20_000,
  };
  search.run(colors);
  let best = search.best;
  let Some((edge_list, _)) = best else {
    return Ok(unevaluated());
  };
  let head = if directed {
    "DirectedEdge"
  } else {
    "UndirectedEdge"
  };
  let label = |i: usize| Expr::Integer(i as i128 + 1);
  let edge_exprs: Vec<Expr> = edge_list
    .iter()
    .map(|&(a, b)| call(head, vec![label(a), label(b)]))
    .collect();
  crate::evaluator::evaluate_function_call_ast(
    "Graph",
    &[
      Expr::List((0..n).map(label).collect::<Vec<_>>().into()),
      Expr::List(edge_exprs.into()),
    ],
  )
}

/// SimpleGraph[g] / SimpleGraph[{edges}] — the graph without self-loops
/// and with every multiple edge kept once (directed edges in opposite
/// directions are distinct), keeping the vertices and options.
pub fn simple_graph_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let unevaluated = || unevaluated("SimpleGraph", args);
  if args.len() != 1 {
    return Ok(unevaluated());
  }
  let Some((vertices, raw_edges)) = fc_parse_input(&args[0]) else {
    return Ok(unevaluated());
  };
  let extra: Vec<Expr> = match &args[0] {
    Expr::FunctionCall { name, args: gargs }
      if name == "Graph" && gargs.len() > 2 =>
    {
      gargs[2..].to_vec()
    }
    _ => Vec::new(),
  };
  let key = |e: &Expr| expr_to_string(e);
  let mut seen: Vec<(String, String, bool)> = Vec::new();
  let mut out: Vec<Expr> = Vec::new();
  for e in &raw_edges {
    let inner = fc_unwrap_edge(e);
    let (a, b, directed) = match inner {
      Expr::FunctionCall { name, args: eargs }
        if matches!(eargs.len(), 2 | 3) =>
      {
        (&eargs[0], &eargs[1], name == "DirectedEdge")
      }
      Expr::Rule {
        pattern,
        replacement,
      } => (pattern.as_ref(), replacement.as_ref(), true),
      _ => return Ok(unevaluated()),
    };
    let (ka, kb) = (key(a), key(b));
    if ka == kb {
      continue;
    }
    let id = if directed || ka < kb {
      (ka, kb, directed)
    } else {
      (kb, ka, directed)
    };
    if seen.contains(&id) {
      continue;
    }
    seen.push(id);
    out.push(inner.clone());
  }
  let mut graph_args =
    vec![Expr::List(vertices.into()), Expr::List(out.into())];
  graph_args.extend(extra);
  crate::evaluator::evaluate_function_call_ast("Graph", &graph_args)
}

pub fn find_hamiltonian_cycle_ast(
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  let unevaluated = || Ok(unevaluated("FindHamiltonianCycle", args));

  // FindHamiltonianCycle[g, k] finds up to k cycles, `All` every one.
  let limit = match args {
    [_] => 1,
    [_, Expr::Integer(k)] if *k >= 1 => {
      usize::try_from(*k).unwrap_or(usize::MAX)
    }
    [_, Expr::Identifier(all)] if all == "All" => usize::MAX,
    [_, Expr::Identifier(inf)] if inf == "Infinity" => usize::MAX,
    [_, other] => {
      crate::emit_message(&crate::syntax::format_message_pieces(&[
        crate::syntax::MessagePiece::Text(
          "FindHamiltonianCycle::inv: The argument ".to_string(),
        ),
        crate::syntax::MessagePiece::Expr(other),
        crate::syntax::MessagePiece::Text(" in ".to_string()),
        crate::syntax::MessagePiece::Expr(&call(
          "FindHamiltonianCycle",
          args.to_vec(),
        )),
        crate::syntax::MessagePiece::Text(
          " is not a valid parameter.".to_string(),
        ),
      ]));
      return unevaluated();
    }
    _ => return unevaluated(),
  };

  let Some((vertices, raw_edges)) = fc_parse_input(&args[0]) else {
    return unevaluated();
  };

  let n = vertices.len();
  let empty = Expr::List(vec![].into());
  if n == 0 {
    return Ok(empty);
  }

  // Map vertex key -> rank (index in vertex list).
  let mut rank: HashMap<String, usize> = HashMap::new();
  for (i, v) in vertices.iter().enumerate() {
    rank.entry(expr_to_string(v)).or_insert(i);
  }

  // Adjacency of (destination rank, directed?). Undirected edges contribute
  // both orientations; a directed edge only its own direction.
  let mut adj: Vec<Vec<(usize, bool)>> = vec![Vec::new(); n];
  for e in &raw_edges {
    let inner = fc_unwrap_edge(e);
    let (src, dst, directed) = match inner {
      Expr::FunctionCall { name, args: eargs }
        if matches!(eargs.len(), 2 | 3) =>
      {
        let d = name != "UndirectedEdge" && name != "TwoWayRule";
        (&eargs[0], &eargs[1], d)
      }
      Expr::Rule {
        pattern,
        replacement,
      } => (pattern.as_ref(), replacement.as_ref(), true),
      _ => continue,
    };
    let (Some(&si), Some(&di)) = (
      rank.get(&expr_to_string(src)),
      rank.get(&expr_to_string(dst)),
    ) else {
      continue;
    };
    if si == di {
      continue; // self-loops never participate in a Hamiltonian cycle
    }
    adj[si].push((di, directed));
    if !directed {
      adj[di].push((si, directed));
    }
  }
  // Sort each adjacency list by destination rank so the DFS always tries the
  // lowest-numbered neighbor first (lexicographic greedy choice).
  for a in &mut adj {
    a.sort_by_key(|x| x.0);
  }

  // A single vertex is a cycle without edges, and one undirected edge is
  // not walked back and forth.
  if n == 1 {
    return Ok(Expr::List(vec![empty].into()));
  }
  if n == 2 && raw_edges.len() == 1 {
    return Ok(empty);
  }

  // Greedy DFS from vertex 0 recording the traversal edges.
  let mut visited = vec![false; n];
  let mut path: Vec<(usize, usize, bool)> = Vec::new(); // (from, to, directed)
  visited[0] = true;

  // For all-undirected graphs, branches that provably cannot be completed are
  // cut before descending (see `hamiltonian_cycle_completable`). Pruning only
  // removes failing subtrees, so the first cycle found is unchanged.
  let neighbors: Option<Vec<Vec<usize>>> =
    if adj.iter().all(|a| a.iter().all(|&(_, d)| !d)) {
      Some(
        adj
          .iter()
          .map(|a| {
            let mut v: Vec<usize> = a.iter().map(|&(d, _)| d).collect();
            v.dedup();
            v
          })
          .collect(),
      )
    } else {
      None
    };

  /// Whether the unvisited vertices can still be threaded into a Hamiltonian
  /// cycle that goes on from `cur` and closes at vertex 0: every unvisited
  /// vertex needs two usable neighbors, and the unvisited vertices must be
  /// connected to each other, to `cur` and to vertex 0.
  fn hamiltonian_cycle_completable(
    cur: usize,
    nb: &[Vec<usize>],
    visited: &[bool],
  ) -> bool {
    let mut remaining = 0usize;
    for (v, ns) in nb.iter().enumerate() {
      if visited[v] {
        continue;
      }
      remaining += 1;
      let usable = ns.iter().filter(|&&u| !visited[u] || u == cur || u == 0);
      if usable.take(2).count() < 2 {
        return false;
      }
    }
    if remaining == 0 {
      return true;
    }
    let mut seen = vec![false; nb.len()];
    let mut stack = vec![cur];
    seen[cur] = true;
    let mut reached = 0usize;
    let mut closes = false;
    while let Some(v) = stack.pop() {
      for &u in &nb[v] {
        if u == 0 && v != cur {
          closes = true;
        }
        if !visited[u] && !seen[u] {
          seen[u] = true;
          reached += 1;
          stack.push(u);
        }
      }
    }
    reached == remaining && closes
  }

  /// Collects Hamiltonian cycles in lexicographic DFS order until `limit`
  /// are found; returns true once it is reached. In an undirected graph a
  /// cycle and its reversal are one cycle: only the orientation whose second
  /// vertex ranks below its last is kept (the one the DFS meets first).
  #[allow(clippy::too_many_arguments)]
  fn dfs(
    cur: usize,
    depth: usize,
    n: usize,
    adj: &[Vec<(usize, bool)>],
    neighbors: Option<&[Vec<usize>]>,
    visited: &mut [bool],
    path: &mut Vec<(usize, usize, bool)>,
    found: &mut Vec<Vec<(usize, usize, bool)>>,
    limit: usize,
  ) -> bool {
    if depth == n {
      // All vertices visited; look for an edge closing back to the start.
      if let Some(&(_, directed)) = adj[cur].iter().find(|&&(dst, _)| dst == 0)
        && (neighbors.is_none() || n < 3 || path[0].1 < cur)
      {
        let mut cycle = path.clone();
        cycle.push((cur, 0, directed));
        found.push(cycle);
      }
      return found.len() >= limit;
    }
    for &(dst, directed) in &adj[cur] {
      if visited[dst] {
        continue;
      }
      visited[dst] = true;
      if neighbors
        .is_none_or(|nb| hamiltonian_cycle_completable(dst, nb, visited))
      {
        path.push((cur, dst, directed));
        if dfs(
          dst,
          depth + 1,
          n,
          adj,
          neighbors,
          visited,
          path,
          found,
          limit,
        ) {
          return true;
        }
        path.pop();
      }
      visited[dst] = false;
    }
    false
  }

  let mut found = Vec::new();
  dfs(
    0,
    1,
    n,
    &adj,
    neighbors.as_deref(),
    &mut visited,
    &mut path,
    &mut found,
    limit,
  );

  let cycles: Vec<Expr> = found
    .iter()
    .map(|cycle| {
      Expr::List(
        cycle
          .iter()
          .map(|&(s, d, directed)| {
            call(
              edge_head(directed),
              vec![vertices[s].clone(), vertices[d].clone()],
            )
          })
          .collect::<Vec<_>>()
          .into(),
      )
    })
    .collect();
  Ok(Expr::List(cycles.into()))
}

/// Hierholzer's algorithm from vertex 0. `adj[v]` lists `(neighbor, edge id)`
/// pairs (already sorted highest-neighbor-first); each edge id is consumed
/// once. Returns the closed Euler tour as a vertex sequence if one exists that
/// uses all `num_edges` edges and returns to the start, else None.
fn hierholzer_euler_tour(
  n: usize,
  adj: &[Vec<(usize, usize)>],
  num_edges: usize,
) -> Option<Vec<usize>> {
  let mut used = vec![false; num_edges];
  let mut next_idx = vec![0usize; n];
  let mut stack: Vec<usize> = vec![0];
  let mut circuit: Vec<usize> = Vec::new();
  while let Some(&v) = stack.last() {
    let mut advanced = false;
    while next_idx[v] < adj[v].len() {
      let (u, id) = adj[v][next_idx[v]];
      next_idx[v] += 1;
      if !used[id] {
        used[id] = true;
        stack.push(u);
        advanced = true;
        break;
      }
    }
    if !advanced {
      circuit.push(stack.pop().unwrap());
    }
  }
  if circuit.len() != num_edges + 1 || circuit.first() != circuit.last() {
    return None;
  }
  circuit.reverse();
  Some(circuit)
}

/// Visit the Eulerian circuits (vertex sequences starting and ending at
/// vertex 0) of the graph given by `adj` by depth-first backtracking that
/// tries the neighbors in `adj` order. `visit` returns `false` to stop.
fn for_each_euler_circuit(
  adj: &[Vec<(usize, usize)>],
  num_edges: usize,
  visit: &mut dyn FnMut(&[usize]) -> bool,
) {
  fn go(
    v: usize,
    adj: &[Vec<(usize, usize)>],
    num_edges: usize,
    used: &mut [bool],
    path: &mut Vec<usize>,
    visit: &mut dyn FnMut(&[usize]) -> bool,
  ) -> bool {
    if path.len() == num_edges + 1 {
      return v != path[0] || visit(path);
    }
    for &(u, id) in &adj[v] {
      if used[id] {
        continue;
      }
      used[id] = true;
      path.push(u);
      let go_on = go(u, adj, num_edges, used, path, visit);
      path.pop();
      used[id] = false;
      if !go_on {
        return false;
      }
    }
    true
  }
  let mut used = vec![false; num_edges];
  let mut path = vec![0];
  go(0, adj, num_edges, &mut used, &mut path, visit);
}

/// FindEulerianCycle[g] returns a length-1 list holding one Eulerian cycle
/// (a closed walk using every edge exactly once) as a list of edges, or `{}`
/// when the graph has no Eulerian cycle. The traversal is Hierholzer's
/// algorithm starting at the first vertex and always taking the
/// highest-ranked available neighbor (the lowest-ranked one along directed
/// edges), which reproduces wolframscript's chosen cycle.
/// FindEulerianCycle[g, k] (or `All`) returns up to `k` distinct Eulerian
/// cycles that start with the same edge, found by backtracking.
pub fn find_eulerian_cycle_ast(
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  let unevaluated = || Ok(unevaluated("FindEulerianCycle", args));
  let limit = match args.len() {
    1 => 1,
    2 => match &args[1] {
      Expr::Integer(k) if *k >= 1 => *k as usize,
      Expr::Identifier(s) if s == "All" || s == "Infinity" => usize::MAX,
      _ => return unevaluated(),
    },
    _ => return unevaluated(),
  };
  let Some((vertices, raw_edges)) = fc_parse_input(&args[0]) else {
    return unevaluated();
  };
  let n = vertices.len();
  let empty = Expr::List(vec![].into());
  if n == 0 {
    return Ok(empty);
  }
  // Without edges the cycle that uses them all is the empty one.
  if raw_edges.is_empty() {
    return Ok(Expr::List(vec![empty].into()));
  }

  let mut rank: HashMap<String, usize> = HashMap::new();
  for (i, v) in vertices.iter().enumerate() {
    rank.entry(expr_to_string(v)).or_insert(i);
  }

  // Edge list as (src rank, dst rank, directed). Adjacency stores
  // (neighbor rank, edge id) so each edge is consumed exactly once.
  let mut edges: Vec<(usize, usize, bool)> = Vec::new();
  let mut adj: Vec<Vec<(usize, usize)>> = vec![Vec::new(); n];
  for e in &raw_edges {
    let inner = fc_unwrap_edge(e);
    let (src, dst, directed) = match inner {
      Expr::FunctionCall { name, args: eargs }
        if matches!(eargs.len(), 2 | 3) =>
      {
        let d = name != "UndirectedEdge" && name != "TwoWayRule";
        (&eargs[0], &eargs[1], d)
      }
      Expr::Rule {
        pattern,
        replacement,
      } => (pattern.as_ref(), replacement.as_ref(), true),
      _ => continue,
    };
    let (Some(&si), Some(&di)) = (
      rank.get(&expr_to_string(src)),
      rank.get(&expr_to_string(dst)),
    ) else {
      return unevaluated();
    };
    let id = edges.len();
    edges.push((si, di, directed));
    adj[si].push((di, id));
    if !directed {
      adj[di].push((si, id));
    }
  }
  let num_edges = edges.len();
  if num_edges == 0 {
    return Ok(empty);
  }
  // Highest-ranked neighbor first (wolframscript's tie-break).
  // A single cycle of directed edges takes the lowest-ranked one first.
  let ascending = limit == 1 && edges.iter().any(|edge| edge.2);
  for a in &mut adj {
    if ascending {
      a.sort_by_key(|x| x.0);
    } else {
      a.sort_by_key(|x| std::cmp::Reverse(x.0));
    }
  }

  if limit == 0 {
    return Ok(empty);
  }
  let Some(circuit) = hierholzer_euler_tour(n, &adj, num_edges) else {
    return Ok(empty);
  };

  let edge_kind = edge_head(edges.iter().any(|e| e.2));
  let to_cycle = |circuit: &[usize]| -> Expr {
    Expr::List(
      circuit
        .windows(2)
        .map(|w| {
          call(
            edge_kind,
            vec![vertices[w[0]].clone(), vertices[w[1]].clone()],
          )
        })
        .collect::<Vec<_>>()
        .into(),
    )
  };
  let mut cycles = Vec::new();
  if limit == 1 {
    cycles.push(to_cycle(&circuit));
  } else {
    // Every cycle passes the first edge at the first vertex, where it is
    // started (and an undirected one is followed in one direction only).
    if let Some(&start) = adj[0].last() {
      adj[0].push(start);
      adj[0].rotate_right(1);
    }
    // Parallel edges give circuits that differ only in edge ids, which
    // print identically; keep each distinct cycle once.
    let mut seen: std::collections::HashSet<String> =
      cycles.iter().map(expr_to_string).collect();
    let start = adj[0].first().map(|edge| edge.0);
    for_each_euler_circuit(&adj, num_edges, &mut |c| {
      if c.get(1).copied() != start {
        return false;
      }
      let cycle = to_cycle(c);
      if seen.insert(expr_to_string(&cycle)) {
        cycles.push(cycle);
      }
      cycles.len() < limit
    });
  }
  Ok(Expr::List(cycles.into()))
}

/// FindPostmanTour[g] returns a length-1 list holding a shortest closed walk
/// that traverses every edge at least once (the Chinese-postman route). For an
/// Eulerian graph this is the Eulerian cycle; otherwise a minimum-weight
/// pairing of the odd-degree vertices is duplicated to make the graph
/// Eulerian, then Hierholzer's algorithm (highest-ranked neighbor first, from
/// vertex 0) traces the tour — matching wolframscript on the reproducible
/// forms. Only undirected graphs are handled.
pub fn find_postman_tour_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let unevaluated = || Ok(unevaluated("FindPostmanTour", args));
  if args.len() != 1 {
    return unevaluated();
  }
  let Some((vertices, raw_edges)) = fc_parse_input(&args[0]) else {
    return unevaluated();
  };
  let n = vertices.len();
  let empty = Expr::List(vec![].into());
  if n == 0 {
    return Ok(empty);
  }

  let mut rank: HashMap<String, usize> = HashMap::new();
  for (i, v) in vertices.iter().enumerate() {
    rank.entry(expr_to_string(v)).or_insert(i);
  }

  // No tour takes every arc of a digraph that is not strongly connected;
  // one with as many arcs in as out everywhere has an Eulerian cycle.
  if let Some((n, arcs)) = directed_arcs(&args[0]) {
    let reaches_all = |forward: bool| {
      let mut seen = vec![false; n];
      seen[0] = true;
      let mut stack = vec![0];
      while let Some(v) = stack.pop() {
        for &(a, b) in &arcs {
          let (from, to) = if forward { (a, b) } else { (b, a) };
          if from == v && !std::mem::replace(&mut seen[to], true) {
            stack.push(to);
          }
        }
      }
      seen.into_iter().all(|s| s)
    };
    if !reaches_all(true) || !reaches_all(false) {
      return Ok(empty);
    }
    let cycle = find_eulerian_cycle_ast(args)?;
    return match &cycle {
      Expr::List(tours) if !tours.is_empty() => Ok(cycle),
      _ => unevaluated(),
    };
  }

  // Undirected edges only; a directed edge defers to the symbolic form.
  let mut edges: Vec<(usize, usize)> = Vec::new();
  for e in &raw_edges {
    let inner = fc_unwrap_edge(e);
    let (src, dst) = match inner {
      Expr::FunctionCall { name, args: eargs }
        if matches!(eargs.len(), 2 | 3) =>
      {
        if name != "UndirectedEdge" && name != "TwoWayRule" {
          return unevaluated();
        }
        (&eargs[0], &eargs[1])
      }
      _ => return unevaluated(),
    };
    match (
      rank.get(&expr_to_string(src)),
      rank.get(&expr_to_string(dst)),
    ) {
      (Some(&s), Some(&d)) => edges.push((s, d)),
      _ => return unevaluated(),
    }
  }
  if edges.is_empty() {
    return Ok(empty);
  }

  // Degrees (self-loops add 2, so never change parity) and simple adjacency.
  let mut degree = vec![0usize; n];
  let mut simple_adj: Vec<Vec<usize>> = vec![Vec::new(); n];
  for &(a, b) in &edges {
    degree[a] += 1;
    degree[b] += 1;
    if a != b {
      if !simple_adj[a].contains(&b) {
        simple_adj[a].push(b);
      }
      if !simple_adj[b].contains(&a) {
        simple_adj[b].push(a);
      }
    }
  }
  let odd: Vec<usize> = (0..n).filter(|&v| degree[v] % 2 == 1).collect();

  // Start from the original edge multiset; odd-vertex pairing adds duplicates.
  let mut aug_edges = edges.clone();

  if !odd.is_empty() {
    // BFS shortest paths (with predecessors) from each odd vertex.
    let bfs = |src: usize| -> (Vec<i64>, Vec<isize>) {
      let mut dist = vec![-1i64; n];
      let mut pred = vec![-1isize; n];
      let mut queue = std::collections::VecDeque::new();
      dist[src] = 0;
      queue.push_back(src);
      while let Some(u) = queue.pop_front() {
        for &w in &simple_adj[u] {
          if dist[w] < 0 {
            dist[w] = dist[u] + 1;
            pred[w] = u as isize;
            queue.push_back(w);
          }
        }
      }
      (dist, pred)
    };
    let mut dist_from: HashMap<usize, (Vec<i64>, Vec<isize>)> = HashMap::new();
    for &o in &odd {
      dist_from.insert(o, bfs(o));
    }
    // Odd vertices come in even count (handshaking); a disconnected pair is
    // unreachable, so no postman tour exists.
    // Minimum-weight perfect matching by depth-first enumeration; the first
    // matching achieving the minimum total distance wins (lexicographically
    // smallest, matching wolframscript's choice).
    fn match_odd(
      remaining: &[usize],
      dist_from: &HashMap<usize, (Vec<i64>, Vec<isize>)>,
      cur: i64,
      pairs: &mut Vec<(usize, usize)>,
      best: &mut Option<(i64, Vec<(usize, usize)>)>,
    ) {
      if remaining.is_empty() {
        if best.as_ref().is_none_or(|(w, _)| cur < *w) {
          *best = Some((cur, pairs.clone()));
        }
        return;
      }
      let a = remaining[0];
      for j in 1..remaining.len() {
        let b = remaining[j];
        let d = dist_from[&a].0[b];
        if d < 0 {
          continue; // unreachable
        }
        if let Some((w, _)) = best.as_ref()
          && cur + d >= *w
        {
          continue; // cannot beat the current best
        }
        let rest: Vec<usize> =
          remaining[1..].iter().copied().filter(|&x| x != b).collect();
        pairs.push((a, b));
        match_odd(&rest, dist_from, cur + d, pairs, best);
        pairs.pop();
      }
    }
    let mut best: Option<(i64, Vec<(usize, usize)>)> = None;
    match_odd(&odd, &dist_from, 0, &mut Vec::new(), &mut best);
    let Some((_, pairs)) = best else {
      return Ok(empty);
    };
    // Duplicate each matched pair's shortest path.
    for (a, b) in pairs {
      let (_, pred) = &dist_from[&a];
      let mut cur = b as isize;
      while cur != a as isize && pred[cur as usize] >= 0 {
        let p = pred[cur as usize];
        aug_edges.push((p as usize, cur as usize));
        cur = p;
      }
    }
  }

  // Build adjacency over the augmented multiset and trace the tour.
  let num_edges = aug_edges.len();
  let mut adj: Vec<Vec<(usize, usize)>> = vec![Vec::new(); n];
  for (id, &(a, b)) in aug_edges.iter().enumerate() {
    adj[a].push((b, id));
    adj[b].push((a, id));
  }
  for a in &mut adj {
    a.sort_by_key(|x| std::cmp::Reverse(x.0));
  }
  let Some(circuit) = hierholzer_euler_tour(n, &adj, num_edges) else {
    return Ok(empty);
  };
  let tour: Vec<Expr> = circuit
    .windows(2)
    .map(|w| {
      call(
        "UndirectedEdge",
        vec![vertices[w[0]].clone(), vertices[w[1]].clone()],
      )
    })
    .collect();
  Ok(Expr::List(vec![Expr::List(tour.into())].into()))
}

/// GraphHub[g] and GraphHub[g, "In" | "Out"]: the vertices (in VertexList
/// order) with the most distinct neighbors. Self-loops and repeated edges
/// do not count; in a directed graph the default counts in-neighbors plus
/// out-neighbors.
pub fn graph_hub_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let call_expr = unevaluated("GraphHub", args);
  let unevaluated = || Ok(unevaluated("GraphHub", args));
  let mode = match args.get(1) {
    None => "All",
    Some(Expr::String(s)) if s == "In" || s == "Out" => s.as_str(),
    Some(other) => {
      crate::emit_message(&crate::syntax::format_message_pieces(&[
        crate::syntax::MessagePiece::Text(
          "GraphHub::inv: The argument ".to_string(),
        ),
        crate::syntax::MessagePiece::Expr(other),
        crate::syntax::MessagePiece::Text(" in ".to_string()),
        crate::syntax::MessagePiece::Expr(&call_expr),
        crate::syntax::MessagePiece::Text(
          " is not a valid parameter.".to_string(),
        ),
      ]));
      return unevaluated();
    }
  };
  // A symbol waits silently for a graph.
  if matches!(&args[0], Expr::Identifier(_)) {
    return unevaluated();
  }
  let graph_given = matches!(&args[0], Expr::FunctionCall { name, .. } if name == "Graph")
    || matches!(&args[0], Expr::List(_));
  let Some((vertices, raw_edges)) =
    fc_parse_input(&args[0]).filter(|_| graph_given)
  else {
    crate::emit_message(&crate::syntax::format_message_pieces(&[
      crate::syntax::MessagePiece::Text(
        "GraphHub::graph: A graph object is expected at position 1 in "
          .to_string(),
      ),
      crate::syntax::MessagePiece::Expr(&call_expr),
      crate::syntax::MessagePiece::Text(".".to_string()),
    ]));
    return unevaluated();
  };
  let mut rank: HashMap<String, usize> = HashMap::new();
  for (i, v) in vertices.iter().enumerate() {
    rank.entry(expr_to_string(v)).or_insert(i);
  }
  let n = vertices.len();
  let mut out_nb: Vec<std::collections::BTreeSet<usize>> =
    vec![std::collections::BTreeSet::new(); n];
  let mut in_nb: Vec<std::collections::BTreeSet<usize>> =
    vec![std::collections::BTreeSet::new(); n];
  let mut any_directed = false;
  for e in &raw_edges {
    let Some((u, v, directed)) = edge_endpoints(e) else {
      return unevaluated();
    };
    let (Some(&ui), Some(&vi)) =
      (rank.get(&expr_to_string(&u)), rank.get(&expr_to_string(&v)))
    else {
      return unevaluated();
    };
    if ui == vi {
      continue;
    }
    any_directed |= directed;
    out_nb[ui].insert(vi);
    in_nb[vi].insert(ui);
    if !directed {
      out_nb[vi].insert(ui);
      in_nb[ui].insert(vi);
    }
  }
  let score: Vec<usize> = (0..n)
    .map(|i| match mode {
      "In" => in_nb[i].len(),
      "Out" => out_nb[i].len(),
      _ if any_directed => in_nb[i].len() + out_nb[i].len(),
      _ => out_nb[i].len(),
    })
    .collect();
  let best = score.iter().copied().max().unwrap_or(0);
  Ok(Expr::List(
    vertices
      .iter()
      .zip(&score)
      .filter(|(_, s)| **s == best)
      .map(|(v, _)| v.clone())
      .collect::<Vec<_>>()
      .into(),
  ))
}

/// MeanNeighborDegree[g] gives, for each vertex (in VertexList order), the mean
/// degree of its neighbors (0 for an isolated vertex). Degrees are total
/// degrees, treating every edge as an undirected connection.
pub fn mean_neighbor_degree_ast(
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  let unevaluated = || Ok(unevaluated("MeanNeighborDegree", args));
  // Only the plain single-argument form is handled (not "In"/"Out").
  if args.len() != 1 {
    return unevaluated();
  }
  let Some((vertices, raw_edges)) = fc_parse_input(&args[0]) else {
    return unevaluated();
  };
  let n = vertices.len();
  if n == 0 {
    return Ok(Expr::List(vec![].into()));
  }
  let mut rank: HashMap<String, usize> = HashMap::new();
  for (i, v) in vertices.iter().enumerate() {
    rank.entry(expr_to_string(v)).or_insert(i);
  }
  let mut neighbors: Vec<Vec<usize>> = vec![Vec::new(); n];
  for e in &raw_edges {
    let inner = fc_unwrap_edge(e);
    let (src, dst) = match inner {
      Expr::FunctionCall { args: ea, .. } if matches!(ea.len(), 2 | 3) => {
        (&ea[0], &ea[1])
      }
      Expr::Rule {
        pattern,
        replacement,
      } => (pattern.as_ref(), replacement.as_ref()),
      _ => continue,
    };
    let (Some(&si), Some(&di)) = (
      rank.get(&expr_to_string(src)),
      rank.get(&expr_to_string(dst)),
    ) else {
      return unevaluated();
    };
    neighbors[si].push(di);
    neighbors[di].push(si);
  }
  let deg: Vec<usize> = neighbors.iter().map(std::vec::Vec::len).collect();
  let mut out = Vec::with_capacity(n);
  for nb in &neighbors {
    if nb.is_empty() {
      out.push(Expr::Integer(0));
      continue;
    }
    let sum: i128 = nb.iter().map(|&u| deg[u] as i128).sum();
    let cnt = nb.len() as i128;
    out.push(crate::evaluator::evaluate_expr_to_expr(&div2(
      Expr::Integer(sum),
      Expr::Integer(cnt),
    ))?);
  }
  Ok(Expr::List(out.into()))
}

/// The directives one part's style rule (`edge -> style`) gives it:
/// `Directive[d1, d2]` and a list `{d1, d2}` both stand for their
/// members, however deeply they nest.
fn rule_directives(style: &Expr) -> Vec<Expr> {
  match style {
    Expr::FunctionCall { name, args } if name == "Directive" => {
      args.iter().flat_map(rule_directives).collect()
    }
    Expr::List(items) => items.iter().flat_map(rule_directives).collect(),
    _ => vec![style.clone()],
  }
}

/// Split a `VertexStyle` / `EdgeStyle` value into its per-part rules and
/// the directives that apply to every part.
///
/// Wolfram accepts a bare directive (`VertexStyle -> Red`), a list of
/// per-part rules (`VertexStyle -> {1 -> Red, 2 -> Blue}`), and a mix of
/// the two (`VertexStyle -> {Red, 1 -> Blue}`, where the plain directive
/// is the default and the rules override it for the parts they name).
/// The point each vertex is given by `{vertex -> {x, y}, …}` rules (in any
/// order), or `None` for a vertex the rules leave out.
fn vertex_rule_points(
  vertices: &[Expr],
  rules: &[(Expr, Expr)],
) -> Vec<Option<(f64, f64)>> {
  vertices
    .iter()
    .map(|v| {
      let key = vertex_key(unwrap_vertex_style(v).0);
      rules
        .iter()
        .find(|(k, _)| vertex_key(k) == key)
        .and_then(|(_, pt)| expr_to_point(pt))
    })
    .collect()
}

fn split_style_rules(expr: &Expr) -> (Vec<(Expr, Expr)>, Vec<Expr>) {
  let items: Vec<Expr> = match expr {
    Expr::List(items) => items.to_vec(),
    other => vec![other.clone()],
  };
  let mut rules = Vec::new();
  let mut directives = Vec::new();
  for item in items {
    // A rule restored via `Uncompress` reconstructs as a plain
    // `Rule[pattern, replacement]` `FunctionCall`, not the dedicated
    // `Expr::Rule` the parser produces for literal `->` syntax — matched
    // uniformly by the shared `as_rule`.
    match crate::evaluator::dispatch::list_operations::as_rule(&item) {
      Some((pattern, replacement)) => {
        rules.push((pattern.clone(), replacement.clone()));
      }
      None => directives.extend(rule_directives(&item)),
    }
  }
  (rules, directives)
}

/// What a `VertexLabels` spec shows for `vertex` and where it goes
/// (off the upper-right corner unless `Placed[label, pos]` says otherwise). `"Name"` and
/// `Automatic` stand for the vertex itself; `None` shows nothing.
fn resolve_vertex_label(spec: &Expr, vertex: &Expr) -> Option<(Expr, String)> {
  let (inner, placement) = match spec {
    Expr::FunctionCall { name, args }
      if name == "Placed" && !args.is_empty() =>
    {
      let placement = match args.get(1) {
        Some(Expr::Identifier(p)) => p.clone(),
        _ => "Automatic".to_string(),
      };
      (&args[0], placement)
    }
    other => (other, "Automatic".to_string()),
  };
  match inner {
    Expr::Identifier(s) if s == "None" => None,
    Expr::Identifier(s) if s == "Automatic" => {
      Some((vertex.clone(), placement))
    }
    Expr::String(s) if s == "Name" => Some((vertex.clone(), placement)),
    other => Some((other.clone(), placement)),
  }
}

/// Whether a vertex expression is the one a `VertexStyle` rule names,
/// literally or as a pattern. Any `Style[…]` wrapper already on the vertex is looked through.
fn vertex_matches_rule(vertex: &Expr, target: &Expr) -> bool {
  let (vertex, target) =
    (unwrap_vertex_style(vertex).0, unwrap_vertex_style(target).0);
  expr_to_string(vertex) == expr_to_string(target)
    // The rule may also name its vertices by a pattern (`{"C", _}`).
    || (crate::evaluator::pattern_matching::contains_pattern(target)
      && crate::evaluator::pattern_matching::match_pattern(vertex, target)
        .is_some())
}

/// Wrap `part` in `Style[part, directives…]` when one of the `rules`
/// names it. The first matching rule wins, as in Wolfram.
fn apply_style_rule(
  part: &Expr,
  rules: &[(Expr, Expr)],
  matches: fn(&Expr, &Expr) -> bool,
) -> Expr {
  let Some((_, style)) = rules.iter().find(|(target, _)| matches(part, target))
  else {
    return part.clone();
  };
  let mut args = vec![part.clone()];
  args.extend(rule_directives(style));
  call("Style", args)
}

fn parse_vertex_style(
  directives: Option<&Vec<Expr>>,
) -> (Option<Color>, Option<Expr>) {
  let Some(dirs) = directives else {
    return (None, None);
  };

  let mut fill_color: Option<Color> = None;
  let mut edge_form: Option<Expr> = None;

  for d in dirs {
    if let Some(c) = parse_color(d) {
      fill_color = Some(c);
    } else if let Expr::FunctionCall { name, .. } = d
      && name == "EdgeForm"
    {
      edge_form = Some(d.clone());
    }
  }

  (fill_color, edge_form)
}

/// FindShortestPath[graph, src, dst] — shortest weighted path from `src` to
/// `dst` as a list of vertices (empty list if unreachable). A trailing
/// `Method -> …` option is accepted and ignored (the result is method-
/// independent). Edge weights come from the graph's `EdgeWeight` option
/// (default 1 per edge); undirected edges are traversable both ways.
/// FindFundamentalCycles[g] — fundamental cycles with respect to a BFS
/// spanning forest, matching wolframscript: one cycle per non-tree edge,
/// cycles listed in reverse EdgeList order of their non-tree edge; each
/// cycle walks from the closing edge's second endpoint up to the LCA,
/// back down to the first endpoint, and closes with the non-tree edge in
/// its input orientation. Directed graphs emit `ngen`, non-graphs `graph`,
/// and non-option extra arguments `nonopt` — all like wolframscript.
pub fn find_fundamental_cycles_ast(
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  let unevaluated = || Ok(unevaluated("FindFundamentalCycles", args));
  let call_display = || {
    expr_to_string(&crate::helpers::unevaluated("FindFundamentalCycles", args))
  };

  if args.is_empty() {
    crate::emit_message(
      "FindFundamentalCycles::argx: FindFundamentalCycles called with 0 arguments; 1 argument is expected.",
    );
    return unevaluated();
  }

  // Arguments beyond the graph must be options; they are ignored.
  for extra in &args[1..] {
    let is_opt = matches!(
      extra,
      Expr::Rule { .. } | Expr::RuleDelayed { .. } | Expr::List(_)
    );
    if !is_opt {
      crate::emit_message(&crate::syntax::format_message_with_expr(
        "FindFundamentalCycles::nonopt: Options expected (instead of ",
        extra,
        &format!(
          ") beyond position 1 in {}. An option must be a rule or a list of rules.",
          call_display()
        ),
      ));
      return unevaluated();
    }
  }

  let graph_expected = || {
    crate::emit_message(&format!(
      "FindFundamentalCycles::graph: A graph object is expected at position 1 in {}.",
      call_display()
    ));
  };

  let Some((vertices, raw_edges)) = fc_parse_input(&args[0]) else {
    graph_expected();
    return unevaluated();
  };

  let n = vertices.len();
  let mut rank: HashMap<String, usize> = HashMap::new();
  for (i, v) in vertices.iter().enumerate() {
    rank.entry(expr_to_string(v)).or_insert(i);
  }

  // Edge instances in input order, keeping the input orientation.
  let mut edges: Vec<(usize, usize)> = Vec::new();
  for e in &raw_edges {
    let inner = fc_unwrap_edge(e);
    let (src, dst, directed) = match inner {
      Expr::FunctionCall { name, args: eargs }
        if matches!(eargs.len(), 2 | 3) =>
      {
        let d = name != "UndirectedEdge" && name != "TwoWayRule";
        (&eargs[0], &eargs[1], d)
      }
      Expr::Rule {
        pattern,
        replacement,
      } => (pattern.as_ref(), replacement.as_ref(), true),
      _ => {
        graph_expected();
        return unevaluated();
      }
    };
    if directed {
      crate::emit_message(&format!(
        "FindFundamentalCycles::ngen: The generalized {} is not implemented.",
        call_display()
      ));
      return unevaluated();
    }
    if let (Some(&si), Some(&di)) = (
      rank.get(&expr_to_string(src)),
      rank.get(&expr_to_string(dst)),
    ) {
      edges.push((si, di));
    } else {
      graph_expected();
      return unevaluated();
    }
  }

  // BFS spanning forest: roots in vertex order, neighbors in edge input
  // order.
  let mut adj: Vec<Vec<(usize, usize)>> = vec![Vec::new(); n];
  for (idx, &(u, v)) in edges.iter().enumerate() {
    adj[u].push((v, idx));
    if u != v {
      adj[v].push((u, idx));
    }
  }
  let mut parent: Vec<Option<usize>> = vec![None; n];
  let mut visited = vec![false; n];
  let mut tree_edge = vec![false; edges.len()];
  for root in 0..n {
    if visited[root] {
      continue;
    }
    visited[root] = true;
    let mut queue = std::collections::VecDeque::from([root]);
    while let Some(u) = queue.pop_front() {
      for &(v, idx) in &adj[u] {
        if !visited[v] {
          visited[v] = true;
          parent[v] = Some(u);
          tree_edge[idx] = true;
          queue.push_back(v);
        }
      }
    }
  }

  let render_edge = |s: usize, d: usize| -> Expr {
    call(
      "UndirectedEdge",
      vec![vertices[s].clone(), vertices[d].clone()],
    )
  };
  let chain_to_root = |mut x: usize| -> Vec<usize> {
    let mut c = vec![x];
    while let Some(p) = parent[x] {
      c.push(p);
      x = p;
    }
    c
  };

  let mut cycles: Vec<Expr> = Vec::new();
  for idx in (0..edges.len()).rev() {
    if tree_edge[idx] {
      continue;
    }
    let (u, v) = edges[idx];
    let mut cycle: Vec<Expr> = Vec::new();
    if u != v {
      let cu = chain_to_root(u);
      let cv = chain_to_root(v);
      // Strip the common tail (below the LCA both chains coincide).
      let mut lu = cu.len();
      let mut lv = cv.len();
      while lu > 1 && lv > 1 && cu[lu - 2] == cv[lv - 2] {
        lu -= 1;
        lv -= 1;
      }
      // cu[lu - 1] == cv[lv - 1] is the LCA.
      for i in 0..lv - 1 {
        cycle.push(render_edge(cv[i], cv[i + 1]));
      }
      for i in (0..lu - 1).rev() {
        cycle.push(render_edge(cu[i + 1], cu[i]));
      }
    }
    cycle.push(render_edge(u, v));
    cycles.push(Expr::List(cycle.into()));
  }

  Ok(Expr::List(cycles.into()))
}

/// `FindPath[g, s, t]`, `FindPath[g, s, t, kspec]`, `FindPath[g, s, t,
/// kspec, n]`: up to `n` (default 1, or `All`) simple paths from `s` to `t`
/// whose edge count fits `kspec` (`Infinity`, at most `k`, `{k}` exactly, or
/// `{kmin, kmax}`). Like wolframscript, the paths are the first ones a
/// depth-first search meets, trying neighbors in vertex order, and are
/// returned shortest first, equal lengths in descending lexicographic
/// order. A path needs at least one edge, so `FindPath[g, v, v]` is `{}`.
pub fn find_path_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let inert = || Ok(unevaluated("FindPath", args));
  if !(3..=5).contains(&args.len()) {
    return inert();
  }
  let gargs = match &args[0] {
    Expr::FunctionCall { name, args } if name == "Graph" => args,
    Expr::Identifier(_) => return inert(),
    _ => {
      crate::emit_message(&crate::syntax::format_message_slots(
        "FindPath::graph: A graph object is expected at position 1 in {}.",
        &[&unevaluated("FindPath", args)],
      ));
      return inert();
    }
  };
  let Some(Expr::List(vertices)) = gargs.first() else {
    return inert();
  };
  let Some((n, pairs)) = parse_graph_pairs(&args[0]) else {
    return inert();
  };
  let position = |v: &Expr| {
    let key = expr_to_string(v);
    vertices.iter().position(|u| expr_to_string(u) == key)
  };
  let (Some(source), Some(target)) = (position(&args[1]), position(&args[2]))
  else {
    let bad = if position(&args[1]).is_none() {
      &args[1]
    } else {
      &args[2]
    };
    crate::emit_message(&crate::syntax::format_message_pieces(&[
      crate::syntax::MessagePiece::Text(
        "FindPath::inv: The argument ".to_string(),
      ),
      crate::syntax::MessagePiece::Expr(bad),
      crate::syntax::MessagePiece::Text(" in ".to_string()),
      crate::syntax::MessagePiece::Expr(&unevaluated("FindPath", args)),
      crate::syntax::MessagePiece::Text(" is not a valid vertex.".to_string()),
    ]));
    return inert();
  };
  let as_count = |e: &Expr| match e {
    Expr::Integer(k) if *k >= 0 => Some(*k as usize),
    Expr::Identifier(s) if s == "Infinity" => Some(usize::MAX),
    _ => None,
  };
  let (k_min, k_max) = match args.get(3) {
    None => (1, usize::MAX),
    Some(Expr::List(spec)) => match spec.as_slice() {
      [k] => match as_count(k) {
        Some(k) => (k, k),
        None => return inert(),
      },
      [lo, hi] => match (as_count(lo), as_count(hi)) {
        (Some(lo), Some(hi)) => (lo, hi),
        _ => return inert(),
      },
      _ => return inert(),
    },
    Some(k) => match as_count(k) {
      Some(k) => (1, k),
      None => return inert(),
    },
  };
  let limit = match args.get(4) {
    None => 1,
    Some(Expr::Identifier(s)) if s == "All" => usize::MAX,
    Some(e) => match as_count(e) {
      Some(m) => m,
      None => return inert(),
    },
  };

  let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
  for &(a, b, directed) in &pairs {
    adj[a].push(b);
    if !directed {
      adj[b].push(a);
    }
  }
  for list in &mut adj {
    list.sort_unstable();
    list.dedup();
  }

  // Depth-first over simple paths, collecting them in discovery order
  let mut found: Vec<Vec<usize>> = Vec::new();
  if source != target && limit > 0 {
    let mut path = vec![source];
    let mut on_path = vec![false; n];
    on_path[source] = true;
    let mut cursor = vec![0usize];
    while let Some(&u) = path.last() {
      let i = *cursor.last().unwrap();
      let edges_so_far = path.len() - 1;
      if i >= adj[u].len() || edges_so_far >= k_max {
        on_path[u] = false;
        path.pop();
        cursor.pop();
        continue;
      }
      *cursor.last_mut().unwrap() += 1;
      let w = adj[u][i];
      if on_path[w] {
        continue;
      }
      if w == target {
        if edges_so_far + 1 >= k_min {
          let mut p = path.clone();
          p.push(w);
          found.push(p);
          if found.len() >= limit {
            break;
          }
        }
        continue;
      }
      path.push(w);
      on_path[w] = true;
      cursor.push(0);
    }
  }
  found.sort_by(|a, b| a.len().cmp(&b.len()).then_with(|| b.cmp(a)));
  Ok(Expr::List(
    found
      .into_iter()
      .map(|p| Expr::List(p.into_iter().map(|v| vertices[v].clone()).collect()))
      .collect(),
  ))
}

pub fn find_shortest_path_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let inert = || Ok(unevaluated("FindShortestPath", args));
  if args.len() < 3 {
    return inert();
  }

  // Locate the edge list and the EdgeWeight option inside the Graph.
  let graph_args = match &args[0] {
    Expr::FunctionCall { name, args } if name == "Graph" => args.as_slice(),
    _ => return inert(),
  };
  let is_edge = |e: &Expr| {
    let (inner, _, _) = unwrap_edge_wrappers(e);
    matches!(inner, Expr::FunctionCall { name, args }
      if (name == "DirectedEdge" || name == "UndirectedEdge")
        && matches!(args.len(), 2 | 3))
      || matches!(e, Expr::Rule { .. })
  };
  let edges: &[Expr] = match graph_args.iter().find_map(|a| match a {
    Expr::List(items) if !items.is_empty() && items.iter().all(is_edge) => {
      Some(items.as_slice())
    }
    _ => None,
  }) {
    Some(e) => e,
    None => return inert(),
  };
  let weights: Vec<f64> = graph_args
    .iter()
    .find_map(|a| match a {
      Expr::Rule { pattern, replacement }
        if matches!(pattern.as_ref(), Expr::Identifier(s) if s == "EdgeWeight") =>
      {
        if let Expr::List(ws) = replacement.as_ref() {
          Some(
            ws.iter()
              .map(|w| {
                crate::functions::math_ast::try_eval_to_f64(w).unwrap_or(1.0)
              })
              .collect::<Vec<_>>(),
          )
        } else {
          None
        }
      }
      _ => None,
    })
    .unwrap_or_default();

  // Build the adjacency list keyed by the vertex string form, remembering the
  // original vertex Expr for each key so the output preserves it.
  let mut adj: HashMap<String, Vec<(String, f64)>> = HashMap::new();
  let mut vexpr: HashMap<String, Expr> = HashMap::new();
  for (i, e) in edges.iter().enumerate() {
    let (inner, _, _) = unwrap_edge_wrappers(e);
    let (s, d, directed) = match inner {
      Expr::FunctionCall { name, args } if matches!(args.len(), 2 | 3) => {
        (args[0].clone(), args[1].clone(), name == "DirectedEdge")
      }
      _ => match e {
        Expr::Rule {
          pattern,
          replacement,
        } => ((**pattern).clone(), (**replacement).clone(), true),
        _ => continue,
      },
    };
    let w = weights.get(i).copied().unwrap_or(1.0);
    let sk = expr_to_string(&s);
    let dk = expr_to_string(&d);
    vexpr.entry(sk.clone()).or_insert_with(|| s.clone());
    vexpr.entry(dk.clone()).or_insert_with(|| d.clone());
    adj.entry(sk.clone()).or_default().push((dk.clone(), w));
    if !directed {
      adj.entry(dk).or_default().push((sk, w));
    }
  }

  let start = expr_to_string(&args[1]);
  let goal = expr_to_string(&args[2]);
  // (A vertex without edges is in the list of vertices alone.)
  let listed = |key: &str| {
    matches!(graph_args.first(), Some(Expr::List(vertices))
      if vertices.iter().any(|v| expr_to_string(v) == key))
  };
  for (key, vertex) in [(&start, &args[1]), (&goal, &args[2])] {
    if !vexpr.contains_key(key)
      && !listed(key)
      && !matches!(vertex, Expr::List(_))
    {
      crate::emit_message(&crate::syntax::format_message_slots(
        "FindShortestPath::inv: The argument {} in {} is not a valid vertex.",
        &[vertex, &unevaluated("FindShortestPath", args)],
      ));
      return inert();
    }
  }
  if !vexpr.contains_key(&start) || !vexpr.contains_key(&goal) {
    return Ok(Expr::List(vec![].into()));
  }

  // Dijkstra (binary min-heap, non-negative costs) returning the shortest
  // distance from `src` to every reachable node over the given adjacency.
  use std::collections::BinaryHeap;
  let dijkstra = |adj: &HashMap<String, Vec<(String, f64)>>,
                  src: &str|
   -> HashMap<String, f64> {
    let mut dist: HashMap<String, f64> = HashMap::new();
    let mut heap: BinaryHeap<(
      std::cmp::Reverse<ordered_f64::OrderedF64>,
      String,
    )> = BinaryHeap::new();
    dist.insert(src.to_string(), 0.0);
    heap.push((
      std::cmp::Reverse(ordered_f64::OrderedF64(0.0)),
      src.to_string(),
    ));
    while let Some((std::cmp::Reverse(ordered_f64::OrderedF64(d)), u)) =
      heap.pop()
    {
      if d > *dist.get(&u).unwrap_or(&f64::INFINITY) {
        continue;
      }
      if let Some(neighbors) = adj.get(&u) {
        for (v, w) in neighbors {
          let nd = d + w;
          if nd < *dist.get(v).unwrap_or(&f64::INFINITY) {
            dist.insert(v.clone(), nd);
            heap.push((
              std::cmp::Reverse(ordered_f64::OrderedF64(nd)),
              v.clone(),
            ));
          }
        }
      }
    }
    dist
  };

  // Reverse adjacency so the distance *to* the goal can be computed; for
  // undirected edges (added both ways above) this equals the forward graph.
  let mut radj: HashMap<String, Vec<(String, f64)>> = HashMap::new();
  for (u, neighbors) in &adj {
    for (v, w) in neighbors {
      radj.entry(v.clone()).or_default().push((u.clone(), *w));
    }
  }
  let dist_to_goal = dijkstra(&radj, &goal);
  if !dist_to_goal.contains_key(&start) {
    return Ok(Expr::List(vec![].into()));
  }

  // Canonical vertex order for tie-breaking: numeric when both keys are
  // numbers (so 2 < 10), otherwise lexicographic on the string form. This
  // reproduces wolframscript, which returns the lexicographically smallest
  // shortest path (the one favoring lower-numbered vertices).
  let vcmp = |a: &str, b: &str| -> std::cmp::Ordering {
    match (a.parse::<i128>(), b.parse::<i128>()) {
      (Ok(x), Ok(y)) => x.cmp(&y),
      _ => match (a.parse::<f64>(), b.parse::<f64>()) {
        (Ok(x), Ok(y)) => {
          x.partial_cmp(&y).unwrap_or(std::cmp::Ordering::Equal)
        }
        _ => a.cmp(b),
      },
    }
  };

  // Greedily walk from start to goal: at each node step to the smallest
  // neighbor that keeps us on a shortest path (w + dist_to_goal[v] equals
  // the node's own distance to the goal).
  let eps = 1e-9;
  let mut path_keys = vec![start.clone()];
  let mut cur = start.clone();
  while cur != goal {
    let dg_cur = match dist_to_goal.get(&cur) {
      Some(d) => *d,
      None => return Ok(Expr::List(vec![].into())),
    };
    let mut best: Option<&String> = None;
    if let Some(neighbors) = adj.get(&cur) {
      for (v, w) in neighbors {
        if let Some(&dgv) = dist_to_goal.get(v)
          && (w + dgv - dg_cur).abs() < eps
        {
          best = match best {
            Some(b) if vcmp(b, v) != std::cmp::Ordering::Greater => Some(b),
            _ => Some(v),
          };
        }
      }
    }
    match best {
      Some(v) => {
        let v = v.clone();
        path_keys.push(v.clone());
        cur = v;
      }
      None => return Ok(Expr::List(vec![].into())),
    }
    // Safety against zero-weight cycles: a simple path can't exceed |V|.
    if path_keys.len() > vexpr.len() {
      return Ok(Expr::List(vec![].into()));
    }
  }
  let path: Vec<Expr> = path_keys.iter().map(|k| vexpr[k].clone()).collect();
  Ok(Expr::List(path.into()))
}

/// Total-order wrapper for f64 Dijkstra costs (all non-negative, finite).
mod ordered_f64 {
  #[derive(PartialEq)]
  pub(super) struct OrderedF64(pub f64);
  impl Eq for OrderedF64 {}
  impl PartialOrd for OrderedF64 {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
      Some(self.cmp(other))
    }
  }
  impl Ord for OrderedF64 {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
      self
        .0
        .partial_cmp(&other.0)
        .unwrap_or(std::cmp::Ordering::Equal)
    }
  }
}

/// TransitiveClosureGraph[g] - graph with an edge from u to v whenever
/// v is reachable from u in g (no self-loops, matching wolframscript;
/// undirected graphs connect every pair inside a component). Edge
/// lists are accepted by wrapping them in Graph first.
pub fn transitive_closure_graph_ast(
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  let unevaluated = |args: &[Expr]| unevaluated("TransitiveClosureGraph", args);
  if args.len() != 1 {
    return Ok(unevaluated(args));
  }
  // Accept raw edge lists like wolframscript does
  let graph = match &args[0] {
    Expr::List(_) => crate::evaluator::evaluate_expr_to_expr(&call(
      "Graph",
      vec![args[0].clone()],
    ))?,
    other => other.clone(),
  };
  let (vertices, edges) = match &graph {
    Expr::FunctionCall { name, args: gargs }
      if name == "Graph" && gargs.len() >= 2 =>
    {
      match (&gargs[0], &gargs[1]) {
        (Expr::List(v), Expr::List(e)) => (v.clone(), e.clone()),
        _ => return Ok(unevaluated(args)),
      }
    }
    _ => return Ok(unevaluated(args)),
  };

  let key = |e: &Expr| expr_to_string(e);
  let index: std::collections::HashMap<String, usize> = vertices
    .iter()
    .enumerate()
    .map(|(i, v)| (key(v), i))
    .collect();
  let n = vertices.len();
  let mut adjacency = vec![vec![false; n]; n];
  let mut any_directed = false;
  for edge in &edges {
    if let Expr::FunctionCall { name, args: eargs } = edge
      && matches!(eargs.len(), 2 | 3)
      && let (Some(&u), Some(&v)) =
        (index.get(&key(&eargs[0])), index.get(&key(&eargs[1])))
    {
      match name.as_str() {
        "DirectedEdge" => {
          any_directed = true;
          adjacency[u][v] = true;
        }
        "UndirectedEdge" => {
          adjacency[u][v] = true;
          adjacency[v][u] = true;
        }
        _ => return Ok(unevaluated(args)),
      }
    } else {
      return Ok(unevaluated(args));
    }
  }

  // Floyd-Warshall reachability
  let mut reach = adjacency;
  for k in 0..n {
    for i in 0..n {
      if reach[i][k] {
        for j in 0..n {
          if reach[k][j] {
            reach[i][j] = true;
          }
        }
      }
    }
  }

  let edge_head = edge_head(any_directed);
  let mut closure_edges: Vec<Expr> = Vec::new();
  for i in 0..n {
    let j_start = if any_directed { 0 } else { i + 1 };
    for j in j_start..n {
      if i != j && reach[i][j] {
        closure_edges.push(call(
          edge_head,
          vec![vertices[i].clone(), vertices[j].clone()],
        ));
      }
    }
  }
  Ok(call(
    "Graph",
    vec![Expr::List(vertices), Expr::List(closure_edges.into())],
  ))
}

/// TransitiveReductionGraph[graph | edgeList] → the minimal graph with the
/// same reachability relation. For a directed acyclic graph this reduction is
/// unique and is a subgraph: edge (u, v) is kept iff there is no longer path
/// from u to v. Graphs containing a directed cycle (including any undirected
/// edge) are left unevaluated, since Wolfram's reduction there relies on an
/// internal strongly-connected-component convention. Self-loops carry no
/// reachability information beyond the trivial path and are dropped. The
/// input graph's options (VertexLabels, ImageSize, ...) are kept, and any
/// trailing options are merged in as `Graph[g, opts]` would.
pub fn transitive_reduction_graph_ast(
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  let unevaluated =
    |args: &[Expr]| unevaluated("TransitiveReductionGraph", args);
  if args.is_empty()
    || !args[1..]
      .iter()
      .all(|a| matches!(a, Expr::Rule { .. } | Expr::RuleDelayed { .. }))
  {
    return Ok(unevaluated(args));
  }
  // Accept raw edge lists like wolframscript does.
  let graph = match &args[0] {
    Expr::List(_) => crate::evaluator::evaluate_expr_to_expr(&call(
      "Graph",
      vec![args[0].clone()],
    ))?,
    other => other.clone(),
  };
  let (vertices, edges, graph_options) = match &graph {
    Expr::FunctionCall { name, args: gargs }
      if name == "Graph" && gargs.len() >= 2 =>
    {
      match (&gargs[0], &gargs[1]) {
        (Expr::List(v), Expr::List(e)) => {
          (v.clone(), e.clone(), gargs[2..].to_vec())
        }
        _ => return Ok(unevaluated(args)),
      }
    }
    _ => return Ok(unevaluated(args)),
  };

  let key = |e: &Expr| expr_to_string(e);
  let index: std::collections::HashMap<String, usize> = vertices
    .iter()
    .enumerate()
    .map(|(i, v)| (key(v), i))
    .collect();
  let n = vertices.len();
  let mut adjacency = vec![vec![false; n]; n];
  for edge in &edges {
    if let Expr::FunctionCall { name, args: eargs } = edge
      && matches!(eargs.len(), 2 | 3)
      && let (Some(&u), Some(&v)) =
        (index.get(&key(&eargs[0])), index.get(&key(&eargs[1])))
    {
      match name.as_str() {
        // An undirected edge behaves like a 2-cycle, which triggers the
        // strongly-connected fallback below.
        // A self-loop only restates the trivial path from a vertex to
        // itself, so the reduction drops it.
        "DirectedEdge" | "UndirectedEdge" if u == v => {}
        "DirectedEdge" => adjacency[u][v] = true,
        "UndirectedEdge" => {
          adjacency[u][v] = true;
          adjacency[v][u] = true;
        }
        _ => return Ok(unevaluated(args)),
      }
    } else {
      return Ok(unevaluated(args));
    }
  }

  // Floyd-Warshall reachability over paths of length >= 1.
  let mut reach = adjacency.clone();
  for k in 0..n {
    for i in 0..n {
      if reach[i][k] {
        for j in 0..n {
          if reach[k][j] {
            reach[i][j] = true;
          }
        }
      }
    }
  }

  // Any vertex that can reach itself lies on a cycle → not a DAG.
  if (0..n).any(|i| reach[i][i]) {
    return Ok(unevaluated(args));
  }

  // Keep a direct edge (i, j) only when no intermediate vertex w provides an
  // alternative path i → w → j (safe for a DAG: such a w cannot use edge
  // (i, j) without creating a cycle).
  let mut reduced_edges: Vec<Expr> = Vec::new();
  for i in 0..n {
    for j in 0..n {
      if !adjacency[i][j] {
        continue;
      }
      let redundant =
        (0..n).any(|w| w != i && w != j && reach[i][w] && reach[w][j]);
      if !redundant {
        reduced_edges.push(call(
          "DirectedEdge",
          vec![vertices[i].clone(), vertices[j].clone()],
        ));
      }
    }
  }

  let mut graph_args =
    vec![Expr::List(vertices), Expr::List(reduced_edges.into())];
  graph_args.extend(graph_options);
  let reduced = call("Graph", graph_args);
  if args.len() == 1 {
    return Ok(reduced);
  }
  let mut merged = vec![reduced];
  merged.extend(args[1..].iter().cloned());
  crate::evaluator::evaluate_expr_to_expr(&call("Graph", merged))
}

/// ReverseGraph[g] - the graph with every directed edge reversed (undirected
/// edges are unchanged). The vertex list is kept as is; the edges come out
/// stably sorted by (source position, target position) in the vertex list —
/// the readout order wolframscript produces from its reversed adjacency
/// structure.
pub fn reverse_graph_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let unevaluated = || unevaluated("ReverseGraph", args);
  let not_a_graph = || {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      "ReverseGraph::graph: A graph object is expected at position 1 in ",
      &unevaluated(),
      ".",
    ));
    Ok(unevaluated())
  };
  if args.is_empty() || args.len() > 2 {
    return Ok(unevaluated());
  }
  let (vertices, edges, extra) = match &args[0] {
    Expr::FunctionCall { name, args: gargs }
      if name == "Graph" && gargs.len() >= 2 =>
    {
      match (&gargs[0], &gargs[1]) {
        (Expr::List(v), Expr::List(e)) => {
          (v.clone(), e.clone(), gargs[2..].to_vec())
        }
        _ => return not_a_graph(),
      }
    }
    _ => return not_a_graph(),
  };

  let key = |e: &Expr| expr_to_string(e);
  let index: std::collections::HashMap<String, usize> = vertices
    .iter()
    .enumerate()
    .map(|(i, v)| (key(v), i))
    .collect();

  // Reverse directed edges in place, then stable-sort everything by the
  // vertex-list positions of the (new) endpoints.
  let mut reversed: Vec<(usize, usize, Expr)> = Vec::with_capacity(edges.len());
  for edge in &edges {
    // `a -> b` edges may still be raw Rule nodes in the explicit
    // Graph[vertices, edges] form.
    let (head, from, to, tag) = match edge {
      Expr::FunctionCall { name, args: eargs }
        if matches!(eargs.len(), 2 | 3) =>
      {
        (name.as_str(), &eargs[0], &eargs[1], eargs.get(2))
      }
      Expr::Rule {
        pattern,
        replacement,
      } => ("Rule", pattern.as_ref(), replacement.as_ref(), None),
      _ => return not_a_graph(),
    };
    let flipped = match head {
      "DirectedEdge" | "Rule" => call(
        "DirectedEdge",
        [to, from]
          .into_iter()
          .chain(tag)
          .cloned()
          .collect::<Vec<_>>(),
      ),
      "UndirectedEdge" => edge.clone(),
      _ => return not_a_graph(),
    };
    let (src, dst) = match &flipped {
      Expr::FunctionCall { args: fargs, .. } => (&fargs[0], &fargs[1]),
      _ => unreachable!(),
    };
    match (index.get(&key(src)), index.get(&key(dst))) {
      (Some(&s), Some(&d)) => reversed.push((s, d, flipped)),
      _ => return not_a_graph(),
    }
  }
  reversed.sort_by_key(|(s, d, _)| (*s, *d));

  let mut new_args = vec![
    Expr::List(vertices),
    Expr::List(reversed.into_iter().map(|(_, _, e)| e).collect()),
  ];
  new_args.extend(extra);
  Ok(call("Graph", new_args))
}

/// DirectedGraph[g] - the directed version of `g`. Each undirected edge
/// becomes a pair of opposite directed edges (a self-loop stays a single
/// directed loop); already-directed edges are kept as-is. Edges are ordered by
/// the vertex-list positions of their endpoints, matching wolframscript. The
/// two-argument conversion forms ("Acyclic", "Random", …) are not handled.
pub fn directed_graph_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let unevaluated = || unevaluated("DirectedGraph", args);
  let not_a_graph = || {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      "DirectedGraph::graph: A graph object is expected at position 1 in ",
      &unevaluated(),
      ".",
    ));
    Ok(unevaluated())
  };
  if args.len() != 1 {
    return Ok(unevaluated());
  }
  let (vertices, edges, extra) = match &args[0] {
    Expr::FunctionCall { name, args: gargs }
      if name == "Graph" && gargs.len() >= 2 =>
    {
      match (&gargs[0], &gargs[1]) {
        (Expr::List(v), Expr::List(e)) => {
          (v.clone(), e.clone(), gargs[2..].to_vec())
        }
        _ => return not_a_graph(),
      }
    }
    _ => return not_a_graph(),
  };

  let key = |e: &Expr| expr_to_string(e);
  let index: std::collections::HashMap<String, usize> = vertices
    .iter()
    .enumerate()
    .map(|(i, v)| (key(v), i))
    .collect();

  // Emit directed edges, then stable-sort by the vertex-list positions of the
  // endpoints (matching ReverseGraph's ordering convention).
  let mut out: Vec<(usize, usize, Expr)> = Vec::with_capacity(edges.len() * 2);
  for edge in &edges {
    let (head, a, b, tag) = match edge {
      Expr::FunctionCall { name, args: eargs }
        if matches!(eargs.len(), 2 | 3) =>
      {
        (name.as_str(), &eargs[0], &eargs[1], eargs.get(2))
      }
      Expr::Rule {
        pattern,
        replacement,
      } => ("Rule", pattern.as_ref(), replacement.as_ref(), None),
      _ => return not_a_graph(),
    };
    // The directed orientations contributed by this edge: directed edges keep
    // their single orientation; an undirected edge yields both directions,
    // except a self-loop which stays a single directed loop.
    let orientations: Vec<(&Expr, &Expr)> = match head {
      "DirectedEdge" | "Rule" => vec![(a, b)],
      "UndirectedEdge" if key(a) == key(b) => vec![(a, b)],
      "UndirectedEdge" => vec![(a, b), (b, a)],
      _ => return not_a_graph(),
    };
    for (from, to) in orientations {
      match (index.get(&key(from)), index.get(&key(to))) {
        (Some(&s), Some(&d)) => {
          out.push((
            s,
            d,
            call(
              "DirectedEdge",
              [from, to]
                .into_iter()
                .chain(tag)
                .cloned()
                .collect::<Vec<_>>(),
            ),
          ));
        }
        _ => return not_a_graph(),
      }
    }
  }
  out.sort_by_key(|(s, d, _)| (*s, *d));

  let mut new_args = vec![
    Expr::List(vertices),
    Expr::List(out.into_iter().map(|(_, _, e)| e).collect()),
  ];
  new_args.extend(extra);
  Ok(call("Graph", new_args))
}

/// FindIndependentVertexSet[g] - one maximum independent vertex set,
/// wrapped in a list. Among all maximum sets wolframscript returns the
/// lexicographically first by vertex-list position (so Graph[{2 <-> 1}]
/// gives {{2}}); directed edges count via the underlying undirected
/// graph. Graphs beyond 64 vertices stay unevaluated.
pub fn find_independent_vertex_set_ast(
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  let unevaluated =
    |args: &[Expr]| unevaluated("FindIndependentVertexSet", args);
  if !(1..=3).contains(&args.len()) {
    return Ok(unevaluated(args));
  }
  let graph = match &args[0] {
    Expr::List(_) => crate::evaluator::evaluate_expr_to_expr(&call(
      "Graph",
      vec![args[0].clone()],
    ))?,
    other => other.clone(),
  };
  let (vertices, edges) = match &graph {
    Expr::FunctionCall { name, args: gargs }
      if name == "Graph" && gargs.len() >= 2 =>
    {
      match (&gargs[0], &gargs[1]) {
        (Expr::List(v), Expr::List(e)) => (v.clone(), e.clone()),
        _ => return Ok(unevaluated(args)),
      }
    }
    _ => return Ok(unevaluated(args)),
  };
  let n = vertices.len();
  if n == 0 || n > 64 {
    return Ok(unevaluated(args));
  }
  let key = |e: &Expr| expr_to_string(e);
  let index: std::collections::HashMap<String, usize> = vertices
    .iter()
    .enumerate()
    .map(|(i, v)| (key(v), i))
    .collect();
  // Neighbor bitmasks over the underlying undirected graph
  let mut nbr = vec![0u64; n];
  for edge in &edges {
    if let Expr::FunctionCall { name, args: eargs } = edge
      && (name == "DirectedEdge" || name == "UndirectedEdge")
      && matches!(eargs.len(), 2 | 3)
      && let (Some(&u), Some(&v)) =
        (index.get(&key(&eargs[0])), index.get(&key(&eargs[1])))
    {
      if u != v {
        nbr[u] |= 1 << v;
        nbr[v] |= 1 << u;
      }
    } else {
      return Ok(unevaluated(args));
    }
  }

  // Maximum-independent-set size on the allowed vertex mask
  fn mis(allowed: u64, nbr: &[u64]) -> u32 {
    if allowed == 0 {
      return 0;
    }
    let v = allowed.trailing_zeros() as usize;
    let without = mis(allowed & !(1u64 << v), nbr);
    let with = 1 + mis(allowed & !(1u64 << v) & !nbr[v], nbr);
    with.max(without)
  }

  let full = if n == 64 { u64::MAX } else { (1u64 << n) - 1 };
  if args.len() > 1 {
    return Ok(
      maximal_independent_sets(&vertices, &nbr, &args[1..])
        .unwrap_or_else(|| unevaluated(args)),
    );
  }
  let target = mis(full, &nbr);
  // Greedy lexicographic selection: take vertex i whenever doing so
  // still extends to a maximum independent set
  let mut chosen: Vec<Expr> = Vec::new();
  let mut taken = 0u32;
  let mut allowed = full;
  for i in 0..n {
    let bit = 1u64 << i;
    if allowed & bit == 0 {
      continue;
    }
    let rest = allowed & !bit & !nbr[i];
    if taken + 1 + mis(rest & !((bit << 1).wrapping_sub(1)), &nbr) == target {
      chosen.push(vertices[i].clone());
      taken += 1;
      allowed = rest;
    }
  }
  Ok(Expr::List(vec![Expr::List(chosen.into())].into()))
}

/// AcyclicGraphQ[g] - whether g has no cycle. Undirected edges can be
/// walked either way (so two parallel undirected edges or a self-loop
/// already form a cycle), directed edges only forward. The undirected
/// edges must form a forest; contracting each of its trees to one vertex,
/// the directed edges must then form a DAG on the contracted vertices.
pub fn acyclic_graph_q(graph: &Expr) -> bool {
  let (vertices, edges) = match graph {
    Expr::FunctionCall { name, args } if name == "Graph" && args.len() >= 2 => {
      match (&args[0], &args[1]) {
        (Expr::List(v), Expr::List(e)) => (v, e),
        _ => return false,
      }
    }
    _ => return false,
  };
  let mut index: HashMap<String, usize> = HashMap::new();
  for v in vertices {
    let len = index.len();
    index.entry(expr_to_string(v)).or_insert(len);
  }
  let mut ends: Vec<(usize, usize, bool)> = Vec::with_capacity(edges.len());
  for e in edges {
    let Some((u, v, directed)) = edge_endpoints(e) else {
      return false;
    };
    let mut id = |x: &Expr| {
      let len = index.len();
      *index.entry(expr_to_string(x)).or_insert(len)
    };
    let (u, v) = (id(&u), id(&v));
    // A self-loop is no cycle: `AcyclicGraphQ[Graph[{1 -> 1}]]` is True.
    if u != v {
      ends.push((u, v, directed));
    }
  }
  let n = index.len();

  // Union-find over the undirected edges
  let mut root: Vec<usize> = (0..n).collect();
  fn find(root: &mut [usize], mut x: usize) -> usize {
    while root[x] != x {
      root[x] = root[root[x]];
      x = root[x];
    }
    x
  }
  for &(u, v, directed) in &ends {
    if !directed {
      let (a, b) = (find(&mut root, u), find(&mut root, v));
      if a == b {
        return false;
      }
      root[a] = b;
    }
  }

  // Kahn's algorithm over the contracted directed edges
  let mut out: Vec<Vec<usize>> = vec![Vec::new(); n];
  let mut indegree = vec![0usize; n];
  for &(u, v, directed) in &ends {
    if directed {
      let (a, b) = (find(&mut root, u), find(&mut root, v));
      if a == b {
        return false;
      }
      out[a].push(b);
      indegree[b] += 1;
    }
  }
  let mut stack: Vec<usize> = (0..n)
    .filter(|&i| root[i] == i && indegree[i] == 0)
    .collect();
  let classes = (0..n).filter(|&i| root[i] == i).count();
  let mut seen = 0;
  while let Some(a) = stack.pop() {
    seen += 1;
    for &b in &out[a] {
      indegree[b] -= 1;
      if indegree[b] == 0 {
        stack.push(b);
      }
    }
  }
  seen == classes
}

/// FindIndependentEdgeSet[g] - a maximum independent edge set (maximum
/// matching) of g. Directed edges count via the underlying undirected
/// graph; a self-loop counts only at a vertex without other edges. The matching
/// starts greedily from the edge list and is then enlarged along
/// augmenting paths (Edmonds' blossom algorithm), so it is maximum for
/// any graph, bipartite or not. The chosen edges keep their original
/// head and orientation and are listed in edge-list order.
pub fn find_independent_edge_set_ast(
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  let unevaluated = |args: &[Expr]| unevaluated("FindIndependentEdgeSet", args);
  if args.len() != 1 {
    return Ok(unevaluated(args));
  }
  let graph = match &args[0] {
    Expr::List(_) => crate::evaluator::evaluate_expr_to_expr(&call(
      "Graph",
      vec![args[0].clone()],
    ))?,
    other => other.clone(),
  };
  let (vertices, edges) = match &graph {
    Expr::FunctionCall { name, args: gargs }
      if name == "Graph" && gargs.len() >= 2 =>
    {
      match (&gargs[0], &gargs[1]) {
        (Expr::List(v), Expr::List(e)) => (v.clone(), e.clone()),
        _ => return Ok(unevaluated(args)),
      }
    }
    _ => return Ok(unevaluated(args)),
  };
  let n = vertices.len();
  let index: HashMap<String, usize> = vertices
    .iter()
    .enumerate()
    .map(|(i, v)| (expr_to_string(v), i))
    .collect();
  // (u, v, position in the edge list) of every non-loop edge
  let mut pairs: Vec<(usize, usize, usize)> = Vec::new();
  for (k, edge) in edges.iter().enumerate() {
    match edge {
      Expr::FunctionCall { name, args: eargs }
        if (name == "DirectedEdge" || name == "UndirectedEdge")
          && eargs.len() >= 2 =>
      {
        match (
          index.get(&expr_to_string(&eargs[0])),
          index.get(&expr_to_string(&eargs[1])),
        ) {
          (Some(&u), Some(&v)) => {
            if u != v {
              pairs.push((u, v, k));
            }
          }
          _ => return Ok(unevaluated(args)),
        }
      }
      _ => return Ok(unevaluated(args)),
    }
  }

  let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
  for &(u, v, _) in &pairs {
    adj[u].push(v);
    adj[v].push(u);
  }
  let mut mate: Vec<Option<usize>> = vec![None; n];
  for &(u, v, _) in &pairs {
    if mate[u].is_none() && mate[v].is_none() {
      mate[u] = Some(v);
      mate[v] = Some(u);
    }
  }
  for root in 0..n {
    if mate[root].is_none() {
      augment_from(root, &adj, &mut mate);
    }
  }

  // Report each matched pair by its first edge in the edge list
  let mut used = vec![false; n];
  let mut chosen: Vec<Expr> = Vec::new();
  for &(u, v, k) in &pairs {
    if mate[u] == Some(v) && !used[u] && !used[v] {
      used[u] = true;
      used[v] = true;
      // An undirected edge names its ends in the order of the vertex list.
      chosen.push(match &edges[k] {
        Expr::FunctionCall { name, args }
          if name == "UndirectedEdge" && u > v =>
        {
          let mut ends = args.to_vec();
          ends.swap(0, 1);
          call(name, ends)
        }
        edge => edge.clone(),
      });
    }
  }
  // A loop counts where a vertex has no other edge, the last one first.
  for (v, neighbors) in adj.iter().enumerate().rev() {
    if neighbors.is_empty()
      && let Some(edge) = edges.iter().find(|edge| {
        matches!(edge, Expr::FunctionCall { args, .. }
          if index.get(&expr_to_string(&args[0])) == Some(&v))
      })
    {
      chosen.push(edge.clone());
    }
  }
  Ok(Expr::List(chosen.into()))
}

/// Search for an augmenting path from the free vertex `root` with
/// Edmonds' blossom algorithm and flip it into `mate` if one exists.
fn augment_from(
  root: usize,
  adj: &[Vec<usize>],
  mate: &mut [Option<usize>],
) -> bool {
  let n = adj.len();
  let mut parent: Vec<Option<usize>> = vec![None; n];
  let mut base: Vec<usize> = (0..n).collect();
  let mut in_tree = vec![false; n];
  let mut queue = std::collections::VecDeque::new();
  in_tree[root] = true;
  queue.push_back(root);

  // Lowest common ancestor of a and b in the alternating forest (by base)
  fn lca(
    mut a: usize,
    mut b: usize,
    base: &[usize],
    mate: &[Option<usize>],
    parent: &[Option<usize>],
  ) -> usize {
    let mut seen = vec![false; base.len()];
    loop {
      a = base[a];
      seen[a] = true;
      match mate[a] {
        Some(m) => match parent[m] {
          Some(p) => a = p,
          None => break,
        },
        None => break,
      }
    }
    loop {
      b = base[b];
      if seen[b] {
        return b;
      }
      b = parent[mate[b].expect("matched")].expect("in tree");
    }
  }

  // Mark the blossom vertices on the path from v up to base b
  fn mark_path(
    mut v: usize,
    b: usize,
    mut child: usize,
    base: &[usize],
    mate: &[Option<usize>],
    parent: &mut [Option<usize>],
    in_blossom: &mut [bool],
  ) {
    while base[v] != b {
      let m = mate[v].expect("matched");
      in_blossom[base[v]] = true;
      in_blossom[base[m]] = true;
      parent[v] = Some(child);
      child = m;
      v = parent[m].expect("in tree");
    }
  }

  while let Some(v) = queue.pop_front() {
    for &to in &adj[v] {
      if base[v] == base[to] || mate[v] == Some(to) {
        continue;
      }
      if to == root || mate[to].is_some_and(|m| parent[m].is_some()) {
        // Odd cycle: contract the blossom
        let cur = lca(v, to, &base, mate, &parent);
        let mut in_blossom = vec![false; n];
        mark_path(v, cur, to, &base, mate, &mut parent, &mut in_blossom);
        mark_path(to, cur, v, &base, mate, &mut parent, &mut in_blossom);
        for i in 0..n {
          if in_blossom[base[i]] {
            base[i] = cur;
            if !in_tree[i] {
              in_tree[i] = true;
              queue.push_back(i);
            }
          }
        }
      } else if parent[to].is_none() {
        parent[to] = Some(v);
        match mate[to] {
          None => {
            // Augmenting path found: flip it back to the root
            let mut u = Some(to);
            while let Some(x) = u {
              let pv = parent[x].expect("in tree");
              let next = mate[pv];
              mate[x] = Some(pv);
              mate[pv] = Some(x);
              u = next;
            }
            return true;
          }
          Some(m) => {
            in_tree[m] = true;
            queue.push_back(m);
          }
        }
      }
    }
  }
  false
}

/// `FindIndependentVertexSet[g, spec, n]`: the first `n` (default 1, or
/// All) maximal independent sets, in the lexicographic order of their
/// vertex positions, whose size `spec` allows (`Infinity`, at most `k`,
/// exactly `{k}`, or `{kmin, kmax}`); listed largest first, and within a
/// size in reverse lexicographic order, as wolframscript lists them.
fn maximal_independent_sets(
  vertices: &[Expr],
  nbr: &[u64],
  rest: &[Expr],
) -> Option<Expr> {
  let n = vertices.len();
  let (lo, hi) = match &rest[0] {
    Expr::Identifier(s) if s == "Infinity" => (0, usize::MAX),
    Expr::Integer(k) if *k >= 0 => (0, *k as usize),
    Expr::List(b) => match b.as_slice() {
      [Expr::Integer(k)] if *k >= 0 => (*k as usize, *k as usize),
      [Expr::Integer(a), Expr::Integer(b)] if *a >= 0 && *b >= *a => {
        (*a as usize, *b as usize)
      }
      _ => return None,
    },
    _ => return None,
  };
  let limit = match rest.get(1) {
    None => 1,
    Some(Expr::Identifier(s)) if s == "All" => usize::MAX,
    Some(Expr::Integer(k)) if *k >= 0 => *k as usize,
    Some(_) => return None,
  };
  if rest.len() > 2 {
    return None;
  }
  // Include-first depth-first search lists the sets lexicographically
  // (no maximal set is a prefix of another).
  fn search(
    i: usize,
    n: usize,
    chosen: &mut Vec<usize>,
    mask: u64,
    nbr: &[u64],
    out: &mut Vec<Vec<usize>>,
    bounds: (usize, usize, usize),
  ) {
    if out.len() >= bounds.2 || chosen.len() > bounds.1 {
      return;
    }
    if i == n {
      let maximal = (0..n).all(|v| mask & (1 << v) != 0 || nbr[v] & mask != 0);
      if maximal && chosen.len() >= bounds.0 {
        out.push(chosen.clone());
      }
      return;
    }
    if nbr[i] & mask == 0 {
      chosen.push(i);
      search(i + 1, n, chosen, mask | (1 << i), nbr, out, bounds);
      chosen.pop();
    }
    search(i + 1, n, chosen, mask, nbr, out, bounds);
  }
  let mut sets = Vec::new();
  search(0, n, &mut Vec::new(), 0, nbr, &mut sets, (lo, hi, limit));
  sets.sort_by(|a, b| b.len().cmp(&a.len()).then_with(|| b.cmp(a)));
  Some(Expr::List(
    sets
      .into_iter()
      .map(|s| Expr::List(s.into_iter().map(|i| vertices[i].clone()).collect()))
      .collect(),
  ))
}

/// VertexComponent[g, v] / VertexComponent[g, {v1, ...}] - vertices
/// from which the given vertices can be reached (the connected
/// component for undirected graphs), in BFS order seed-first with
/// in-neighbors visited in vertex-list order; multiple seeds expand
/// sequentially with shared visited state. Unknown vertices emit
/// VertexComponent::inv.
pub fn vertex_component_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let unevaluated = |args: &[Expr]| unevaluated("VertexComponent", args);
  if args.len() != 2 {
    return Ok(unevaluated(args));
  }
  let graph = match &args[0] {
    Expr::List(_) => crate::evaluator::evaluate_expr_to_expr(&call(
      "Graph",
      vec![args[0].clone()],
    ))?,
    other => other.clone(),
  };
  let (vertices, edges) = match &graph {
    Expr::FunctionCall { name, args: gargs }
      if name == "Graph" && gargs.len() >= 2 =>
    {
      match (&gargs[0], &gargs[1]) {
        (Expr::List(v), Expr::List(e)) => (v.clone(), e.clone()),
        _ => return Ok(unevaluated(args)),
      }
    }
    _ => return Ok(unevaluated(args)),
  };
  let key = |e: &Expr| expr_to_string(e);
  let index: std::collections::HashMap<String, usize> = vertices
    .iter()
    .enumerate()
    .map(|(i, v)| (key(v), i))
    .collect();
  let n = vertices.len();
  // In-neighbor lists (undirected edges count both ways)
  let mut in_nbrs: Vec<Vec<usize>> = vec![Vec::new(); n];
  for edge in &edges {
    if let Expr::FunctionCall { name, args: eargs } = edge
      && (name == "DirectedEdge" || name == "UndirectedEdge")
      && matches!(eargs.len(), 2 | 3)
      && let (Some(&u), Some(&v)) =
        (index.get(&key(&eargs[0])), index.get(&key(&eargs[1])))
    {
      in_nbrs[v].push(u);
      if name == "UndirectedEdge" {
        in_nbrs[u].push(v);
      }
    } else {
      return Ok(unevaluated(args));
    }
  }
  // Visit in-neighbors in vertex-list order
  for list in &mut in_nbrs {
    list.sort_unstable();
    list.dedup();
  }

  // A list that is itself a vertex of the graph is a single seed.
  let seeds: Vec<&Expr> = match &args[1] {
    Expr::List(items) if !index.contains_key(&key(&args[1])) => {
      items.iter().collect()
    }
    single => vec![single],
  };
  let mut seed_indices = Vec::with_capacity(seeds.len());
  for seed in &seeds {
    if let Some(&i) = index.get(&key(seed)) {
      seed_indices.push(i);
    } else {
      crate::emit_message(&crate::syntax::format_message_with_expr(
        &format!("VertexComponent::inv: The argument {} in ", key(seed)),
        &call("VertexComponent", vec![graph.clone(), args[1].clone()]),
        " is not a valid vertex.",
      ));
      return Ok(unevaluated(&[graph, args[1].clone()]));
    }
  }

  let mut visited = vec![false; n];
  let mut order: Vec<usize> = Vec::new();
  for &start in &seed_indices {
    if visited[start] {
      continue;
    }
    visited[start] = true;
    let mut queue = std::collections::VecDeque::from([start]);
    while let Some(v) = queue.pop_front() {
      order.push(v);
      for &u in &in_nbrs[v] {
        if !visited[u] {
          visited[u] = true;
          queue.push_back(u);
        }
      }
    }
  }
  Ok(Expr::List(
    order.into_iter().map(|i| vertices[i].clone()).collect(),
  ))
}

/// Shared engine for VertexInComponent / VertexOutComponent.
/// `out == true` follows directed edges forwards (vertices reachable *from*
/// the seeds); `out == false` follows them backwards (vertices that can
/// *reach* the seeds). Undirected edges are bidirectional either way. An
/// optional integer third argument bounds the path length. Vertices come out
/// in seed-first BFS order with neighbors visited in vertex-list order.
pub fn vertex_reach_component_ast(
  name: &str,
  args: &[Expr],
  out: bool,
) -> Result<Expr, InterpreterError> {
  let unevaluated = || unevaluated(name, args);
  if args.len() < 2 || args.len() > 3 {
    return Ok(unevaluated());
  }
  // Path-length bound `k`, or the exact length `{k}`.
  let (max_depth, exact): (usize, bool) = match args.get(2) {
    None => (usize::MAX, false),
    Some(Expr::Integer(k)) if *k >= 0 => (*k as usize, false),
    Some(e) if crate::functions::calculus_ast::is_infinity(e) => {
      (usize::MAX, false)
    }
    Some(Expr::List(items)) if matches!(&items[..], [Expr::Integer(k)] if *k >= 0) => {
      match &items[0] {
        Expr::Integer(k) => (*k as usize, true),
        _ => unreachable!(),
      }
    }
    Some(rule) if crate::syntax::is_rule_expr(rule) => {
      return Ok(unevaluated());
    }
    Some(bad) => {
      crate::emit_message(&crate::syntax::format_message_slots(
        &format!(
          "{name}::inv: The argument {{}} in {{}} is not a valid parameter."
        ),
        &[bad, &unevaluated()],
      ));
      return Ok(unevaluated());
    }
  };

  let graph = match &args[0] {
    Expr::List(_) => crate::evaluator::evaluate_expr_to_expr(&call(
      "Graph",
      vec![args[0].clone()],
    ))?,
    other => other.clone(),
  };
  let (vertices, edges) = match &graph {
    Expr::FunctionCall {
      name: g,
      args: gargs,
    } if g == "Graph" && gargs.len() >= 2 => match (&gargs[0], &gargs[1]) {
      (Expr::List(v), Expr::List(e)) => (v.clone(), e.clone()),
      _ => return Ok(unevaluated()),
    },
    _ => return Ok(unevaluated()),
  };

  let key = |e: &Expr| expr_to_string(e);
  let index: std::collections::HashMap<String, usize> = vertices
    .iter()
    .enumerate()
    .map(|(i, v)| (key(v), i))
    .collect();
  let n = vertices.len();
  let mut nbrs: Vec<Vec<usize>> = vec![Vec::new(); n];
  for edge in &edges {
    if let Expr::FunctionCall {
      name: en,
      args: eargs,
    } = edge
      && (en == "DirectedEdge" || en == "UndirectedEdge")
      && matches!(eargs.len(), 2 | 3)
      && let (Some(&u), Some(&v)) =
        (index.get(&key(&eargs[0])), index.get(&key(&eargs[1])))
    {
      // Forward search follows u -> v; backward search follows v -> u.
      let (from, to) = if out { (u, v) } else { (v, u) };
      nbrs[from].push(to);
      if en == "UndirectedEdge" {
        nbrs[to].push(from);
      }
    } else {
      return Ok(unevaluated());
    }
  }
  for list in &mut nbrs {
    list.sort_unstable();
    list.dedup();
  }

  // A list that is itself a vertex of the graph is a single seed.
  let seeds: Vec<&Expr> = match &args[1] {
    Expr::List(items) if !index.contains_key(&key(&args[1])) => {
      items.iter().collect()
    }
    single => vec![single],
  };
  let mut seed_indices = Vec::with_capacity(seeds.len());
  for seed in &seeds {
    if let Some(&i) = index.get(&key(seed)) {
      seed_indices.push(i);
    } else {
      crate::emit_message(&crate::syntax::format_message_with_expr(
        &format!("{}::inv: The argument {} in ", name, key(seed)),
        &call(name, vec![graph.clone(), args[1].clone()]),
        " is not a valid vertex.",
      ));
      return Ok(unevaluated());
    }
  }

  let mut visited = vec![false; n];
  let mut order: Vec<usize> = Vec::new();
  // The vertices at the exact distance from one of the seeds.
  let mut reached = vec![!exact; n];
  if exact {
    for &start in &seed_indices {
      let mut seen = vec![false; n];
      seen[start] = true;
      let mut layer = vec![start];
      for _ in 0..max_depth.min(n) {
        let mut next = Vec::new();
        for &v in &layer {
          for &u in &nbrs[v] {
            if !seen[u] {
              seen[u] = true;
              next.push(u);
            }
          }
        }
        layer = next;
      }
      for v in layer {
        reached[v] = true;
      }
    }
  }
  for &start in &seed_indices {
    if visited[start] {
      continue;
    }
    visited[start] = true;
    let mut queue = std::collections::VecDeque::from([(start, 0usize)]);
    while let Some((v, depth)) = queue.pop_front() {
      order.push(v);
      if depth < max_depth {
        for &u in &nbrs[v] {
          if !visited[u] {
            visited[u] = true;
            queue.push_back((u, depth + 1));
          }
        }
      }
    }
  }
  Ok(Expr::List(
    order
      .into_iter()
      .filter(|&i| reached[i])
      .map(|i| vertices[i].clone())
      .collect(),
  ))
}

/// WeightedAdjacencyGraph[wmat] / WeightedAdjacencyGraph[{v...}, wmat]
/// - graph from a weight matrix, with Infinity marking absent edges
///   (zero is a real weight). Symmetric matrices give undirected graphs
///   (upper triangle incl. self-loops, row-major); anything else gives
///   directed edges in row-major order. Weights land in the Graph's
///   EdgeWeight option.
pub fn weighted_adjacency_graph_ast(
  full_args: &[Expr],
) -> Result<Expr, InterpreterError> {
  let unevaluated = |args: &[Expr]| unevaluated("WeightedAdjacencyGraph", args);
  // Trailing `option -> value` rules are carried over to the `Graph`.
  let is_option =
    |e: &Expr| matches!(e, Expr::Rule { .. } | Expr::RuleDelayed { .. });
  let n_data = full_args.iter().take_while(|a| !is_option(a)).count();
  let (args, options) = full_args.split_at(n_data);
  if !options.iter().all(is_option) {
    return Ok(unevaluated(full_args));
  }
  let graph = weighted_adjacency_graph_core(args, unevaluated);
  match &graph {
    Expr::FunctionCall { name, args } if name == "Graph" => {
      let mut graph_args = args.clone();
      graph_args.extend(options.iter().cloned());
      Ok(Expr::FunctionCall {
        name: name.clone(),
        args: graph_args,
      })
    }
    _ => Ok(unevaluated(full_args)),
  }
}

fn weighted_adjacency_graph_core(
  args: &[Expr],
  unevaluated: impl Fn(&[Expr]) -> Expr,
) -> Expr {
  let is_matrix = |e: &Expr| {
    matches!(e, Expr::List(rows)
      if !rows.is_empty() && rows.iter().all(|r| matches!(r, Expr::List(_))))
  };
  let matsq = |position: usize| {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      "WeightedAdjacencyGraph::matsq: Argument ",
      &args[position - 1],
      &format!(" at position {position} is not a nonempty square matrix."),
    ));
    unevaluated(args)
  };
  let (vertices, matrix) = match args {
    [Expr::List(m)]
      if m.is_empty()
        || !m.iter().all(
          |r| matches!(r, Expr::List(cells) if cells.len() == m.len()),
        ) =>
    {
      return matsq(1);
    }
    [Expr::List(m)] => (None, m),
    [Expr::List(v), Expr::List(m)] => (Some(v.clone()), m),
    // A matrix followed by anything else is not this function's form.
    [m, w]
      if is_matrix(m) && crate::functions::predicate_ast::is_numeric_q(w) =>
    {
      return matsq(2);
    }
    [m, _] if is_matrix(m) => return unevaluated(args),
    [_, m] if !matches!(m, Expr::List(_)) => return matsq(2),
    [_, _] => {
      // The vertex list is checked by a call that also names the default
      // weight of a missing edge, then by the call as given.
      let mut with_default = args.to_vec();
      with_default.push(Expr::Identifier("Infinity".to_string()));
      for call in [unevaluated(&with_default), unevaluated(args)] {
        crate::emit_message(&crate::syntax::format_message_with_expr(
          "WeightedAdjacencyGraph::list: List expected at position 1 in ",
          &call,
          ".",
        ));
      }
      return unevaluated(args);
    }
    [_] => return matsq(1),
    _ => return unevaluated(args),
  };
  let n = matrix.len();
  let rows: Option<Vec<&[Expr]>> = matrix
    .iter()
    .map(|row| match row {
      Expr::List(cells) if cells.len() == n => Some(cells.as_slice()),
      _ => None,
    })
    .collect();
  let Some(rows) = rows else {
    return unevaluated(args);
  };
  let vertices: Vec<Expr> = match vertices {
    Some(v) if v.len() == n => v.to_vec(),
    Some(_) => return unevaluated(args),
    None => (1..=n as i128).map(Expr::Integer).collect(),
  };
  let is_edge = |e: &Expr| !matches!(e, Expr::Identifier(s) if s == "Infinity");
  let key = |e: &Expr| expr_to_string(e);
  let symmetric =
    (0..n).all(|i| (0..n).all(|j| key(&rows[i][j]) == key(&rows[j][i])));

  let mut edges: Vec<Expr> = Vec::new();
  let mut weights: Vec<Expr> = Vec::new();
  for i in 0..n {
    let j_start = if symmetric { i } else { 0 };
    for j in j_start..n {
      // A finite diagonal entry is a self-loop, directed or not.
      if is_edge(&rows[i][j]) {
        edges.push(call(
          edge_head(!symmetric),
          vec![vertices[i].clone(), vertices[j].clone()],
        ));
        weights.push(rows[i][j].clone());
      }
    }
  }
  call(
    "Graph",
    vec![
      Expr::List(vertices.into()),
      Expr::List(edges.into()),
      rule_expr(id_expr("EdgeWeight"), Expr::List(weights.into())),
    ],
  )
}

/// AdjacencyGraph[matrix, opts...] / AdjacencyGraph[vertices, matrix, opts...]
/// — graph from an adjacency matrix, where a positive integer entry `k`
/// gives `k` parallel edges. Symmetric matrices give undirected
/// edges (upper triangle, row-major); anything else gives directed edges in
/// row-major order. Trailing `option -> value` rules are carried over to
/// the resulting `Graph`.
pub fn adjacency_graph_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let unevaluated = |args: &[Expr]| unevaluated("AdjacencyGraph", args);
  let is_option =
    |e: &Expr| matches!(e, Expr::Rule { .. } | Expr::RuleDelayed { .. });
  let n_data = args.iter().take_while(|a| !is_option(a)).count();
  let (data, options) = args.split_at(n_data);
  if !options.iter().all(is_option) {
    return Ok(unevaluated(args));
  }
  let (vertices, matrix) = match data {
    [Expr::List(m)] => (None, m.clone()),
    [Expr::List(v), Expr::List(m)] => (Some(v.clone()), m.clone()),
    [Expr::Identifier(a), Expr::List(m)] if a == "Automatic" => {
      (None, m.clone())
    }
    [sparse] | [_, sparse]
      if crate::functions::list_helpers_ast::is_sparse_array_object(sparse) =>
    {
      let dense = crate::evaluator::evaluate_function_call_ast(
        "Normal",
        std::slice::from_ref(sparse),
      )?;
      if !matches!(dense, Expr::List(_)) {
        return Ok(unevaluated(args));
      }
      let mut again = args.to_vec();
      again[n_data - 1] = dense;
      return adjacency_graph_ast(&again);
    }
    // (A single symbol is reported like any other matrix that is none.)
    [_] => {
      let mut shown = vec![id_expr("Automatic")];
      shown.extend_from_slice(args);
      return Ok(invalid_adjacency_matrix(&shown));
    }
    _ => return Ok(unevaluated(args)),
  };
  let directed = options.iter().any(|o| {
    matches!(o, Expr::Rule { pattern, replacement }
      if matches!(pattern.as_ref(), Expr::Identifier(n) if n == "DirectedEdges")
        && matches!(replacement.as_ref(), Expr::Identifier(v) if v == "True"))
  });
  let Some(graph) =
    adjacency_matrix_to_graph(vertices.as_deref(), &matrix, directed)
  else {
    // The vertices left to the function are shown as `Automatic`.
    let mut shown = args.to_vec();
    if n_data == 1 {
      shown.insert(0, id_expr("Automatic"));
    }
    return Ok(invalid_adjacency_matrix(&shown));
  };
  if options.is_empty() {
    return Ok(graph);
  }
  let Expr::FunctionCall {
    name,
    args: graph_args,
  } = &graph
  else {
    return Ok(unevaluated(args));
  };
  let mut graph_args = graph_args.clone();
  graph_args.extend(options.iter().cloned());
  Ok(Expr::FunctionCall {
    name: name.clone(),
    args: graph_args,
  })
}

/// The unevaluated `AdjacencyGraph[vertices, matrix, …]` with the message
/// about its matrix: not square, of another size than the vertices, or with
/// entries that count no edges.
fn invalid_adjacency_matrix(args: &[Expr]) -> Expr {
  let call = unevaluated("AdjacencyGraph", args);
  let matrix = &args[1];
  let square = matches!(matrix, Expr::List(rows)
  if !rows.is_empty() && rows.iter().all(|r| {
    matches!(r, Expr::List(cells) if cells.len() == rows.len())
  }));
  let message = match (&args[0], matrix) {
    _ if !square => crate::syntax::format_message_slots(
      "AdjacencyGraph::matsq: Argument {} at position 2 is not a nonempty \
       square matrix.",
      &[matrix],
    ),
    (vertices @ Expr::List(v), Expr::List(rows)) if v.len() != rows.len() => {
      crate::syntax::format_message_slots(
        "AdjacencyGraph::ndims: The arguments {} and {} have incorrect \
         dimensions.",
        &[vertices, matrix],
      )
    }
    _ => crate::syntax::format_message_slots(
      "AdjacencyGraph::inv: The argument {} in {} is not a valid adjacency \
       matrix.",
      &[matrix, &call],
    ),
  };
  crate::emit_message(&message);
  call
}

/// Shared conversion from a square adjacency matrix (list of rows) into a
/// `Graph[{vertices}, {edges}]` expression. Returns `None` when `matrix`
/// isn't a square list of lists, or `vertices` (when given) doesn't match
/// its dimension, or an entry is no count of edges. `directed` asks for
/// directed edges even when the matrix is symmetric. Used by `AdjacencyGraph` and by `GraphPlot[m]`, which
/// accepts a bare adjacency matrix directly.
pub fn adjacency_matrix_to_graph(
  vertices: Option<&[Expr]>,
  matrix: &[Expr],
  directed: bool,
) -> Option<Expr> {
  let n = matrix.len();
  let rows: Option<Vec<&[Expr]>> = matrix
    .iter()
    .map(|row| match row {
      Expr::List(cells) if cells.len() == n => Some(cells.as_slice()),
      _ => None,
    })
    .collect();
  let rows = rows?;
  let verts: Vec<Expr> = match vertices {
    Some(v) if v.len() == n => v.to_vec(),
    Some(_) => return None,
    None => (1..=n as i128).map(Expr::Integer).collect(),
  };
  // Every entry counts the parallel edges between its two vertices.
  let count = |e: &Expr| {
    let value = crate::functions::math_ast::try_eval_to_f64(e)?;
    (value >= 0.0 && value.fract() == 0.0 && value <= u32::MAX.into())
      .then_some(value as usize)
  };
  let counts = rows
    .iter()
    .map(|row| row.iter().map(count).collect::<Option<Vec<usize>>>())
    .collect::<Option<Vec<_>>>()?;
  let symmetric =
    !directed && (0..n).all(|i| (0..n).all(|j| counts[i][j] == counts[j][i]));

  let mut edges: Vec<Expr> = Vec::new();
  for i in 0..n {
    let j_start = if symmetric { i } else { 0 };
    for j in j_start..n {
      if counts[i][j] > 0 {
        let edge = call(
          edge_head(!symmetric),
          vec![verts[i].clone(), verts[j].clone()],
        );
        edges.extend(std::iter::repeat_n(edge, counts[i][j]));
      }
    }
  }
  Some(call(
    "Graph",
    vec![Expr::List(verts.into()), Expr::List(edges.into())],
  ))
}

/// FindMinimumCostFlow[cmat, s, t] - minimum total cost of a maximum
/// flow from s to t where each nonzero cost-matrix entry is an arc of
/// capacity one (wolframscript's default). No path at all stays
/// unevaluated, matching wolframscript.
pub fn find_minimum_cost_flow_ast(
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  let unevaluated = |args: &[Expr]| unevaluated("FindMinimumCostFlow", args);
  if args.len() != 3 {
    return Ok(unevaluated(args));
  }
  // A plain directed graph (no EdgeCapacity/EdgeCost/weights) is the
  // cost matrix with a unit-cost arc per edge: parallel edges merge and
  // self-loops are ignored, as documented. The source and target are
  // vertices, mapped to their vertex-list positions.
  if let Expr::FunctionCall { name, args: gargs } = &args[0]
    && name == "Graph"
  {
    let (Some(Expr::List(vertices)), Some(Expr::List(edges))) =
      (gargs.first(), gargs.get(1))
    else {
      return Ok(unevaluated(args));
    };
    if gargs.len() != 2 || vertices.is_empty() {
      return Ok(unevaluated(args));
    }
    let keys: Vec<String> = vertices.iter().map(expr_to_string).collect();
    let pos = |e: &Expr| {
      let k = expr_to_string(e);
      keys.iter().position(|x| *x == k)
    };
    let n = vertices.len();
    let mut matrix = vec![vec![Expr::Integer(0); n]; n];
    for edge in edges {
      match edge {
        Expr::FunctionCall { name, args: ea }
          if name == "DirectedEdge" && matches!(ea.len(), 2 | 3) =>
        {
          let (Some(a), Some(b)) = (pos(&ea[0]), pos(&ea[1])) else {
            return Ok(unevaluated(args));
          };
          matrix[a][b] = Expr::Integer(1);
        }
        _ => return Ok(unevaluated(args)),
      }
    }
    let (Some(src), Some(dst)) = (pos(&args[1]), pos(&args[2])) else {
      return Ok(unevaluated(args));
    };
    let result = find_minimum_cost_flow_ast(&[
      Expr::List(
        matrix
          .into_iter()
          .map(|r| Expr::List(r.into()))
          .collect::<Vec<_>>()
          .into(),
      ),
      Expr::Integer(src as i128 + 1),
      Expr::Integer(dst as i128 + 1),
    ])?;
    return Ok(match result {
      Expr::FunctionCall { ref name, .. } if name == "FindMinimumCostFlow" => {
        unevaluated(args)
      }
      other => other,
    });
  }
  let matrix = match &args[0] {
    Expr::List(rows) if !rows.is_empty() => rows,
    _ => return Ok(unevaluated(args)),
  };
  // Nothing has to flow from a vertex to itself.
  if let (Expr::Integer(s), Expr::Integer(t)) = (&args[1], &args[2])
    && s == t
    && (1..=matrix.len() as i128).contains(s)
  {
    return Ok(Expr::Integer(0));
  }
  let n = matrix.len();
  let mut all_integer = true;
  let mut cost = vec![vec![0.0f64; n]; n];
  let mut int_cost = vec![vec![0i128; n]; n];
  for (i, row) in matrix.iter().enumerate() {
    let Expr::List(cells) = row else {
      return Ok(unevaluated(args));
    };
    if cells.len() != n {
      return Ok(unevaluated(args));
    }
    for (j, cell) in cells.iter().enumerate() {
      match cell {
        Expr::Integer(v) => {
          cost[i][j] = *v as f64;
          int_cost[i][j] = *v;
        }
        _ => match crate::functions::try_eval_to_f64(cell) {
          Some(v) => {
            cost[i][j] = v;
            all_integer = false;
          }
          None => return Ok(unevaluated(args)),
        },
      }
    }
  }
  let (s, t) = match (&args[1], &args[2]) {
    (Expr::Integer(a), Expr::Integer(b))
      if *a >= 1 && *a as usize <= n && *b >= 1 && *b as usize <= n =>
    {
      ((*a - 1) as usize, (*b - 1) as usize)
    }
    _ => return Ok(unevaluated(args)),
  };

  // Residual network: arcs with capacity 1 and cost c, reverse arcs
  // with capacity 0 and cost -c
  struct Arc {
    to: usize,
    cap: i32,
    cost: f64,
    rev: usize,
  }
  let mut adj: Vec<Vec<Arc>> = (0..n).map(|_| Vec::new()).collect();
  for i in 0..n {
    for j in 0..n {
      if i != j && cost[i][j] != 0.0 {
        let fwd_rev = adj[j].len();
        let bwd_rev = adj[i].len();
        adj[i].push(Arc {
          to: j,
          cap: 1,
          cost: cost[i][j],
          rev: fwd_rev,
        });
        adj[j].push(Arc {
          to: i,
          cap: 0,
          cost: -cost[i][j],
          rev: bwd_rev,
        });
      }
    }
  }

  // Successive shortest augmenting paths (Bellman-Ford handles the
  // negative residual costs)
  let mut total_int = 0i128;
  let mut augmented_any = false;
  loop {
    let mut dist = vec![f64::INFINITY; n];
    let mut prev: Vec<Option<(usize, usize)>> = vec![None; n];
    dist[s] = 0.0;
    for _ in 0..n {
      let mut changed = false;
      for u in 0..n {
        if dist[u].is_infinite() {
          continue;
        }
        for (k, arc) in adj[u].iter().enumerate() {
          if arc.cap > 0 && dist[u] + arc.cost < dist[arc.to] - 1e-12 {
            dist[arc.to] = dist[u] + arc.cost;
            prev[arc.to] = Some((u, k));
            changed = true;
          }
        }
      }
      if !changed {
        break;
      }
    }
    if dist[t].is_infinite() {
      break;
    }
    augmented_any = true;
    // Augment one unit along the path
    let mut v = t;
    while v != s {
      let (u, k) = prev[v].expect("path edge");
      let arc_rev = adj[u][k].rev;
      adj[u][k].cap -= 1;
      adj[v][arc_rev].cap += 1;
      // Sum the integer costs of forward arcs (reverse arcs subtract)
      if all_integer {
        if int_cost[u][v] != 0 {
          total_int += int_cost[u][v];
        } else {
          total_int -= int_cost[v][u];
        }
      }
      v = u;
    }
  }
  // A sink the source cannot reach carries no flow, at cost 0; a matrix
  // without any arc is no network at all.
  if !augmented_any {
    let any_arc = cost.iter().flatten().any(|c| *c != 0.0);
    return Ok(if any_arc {
      Expr::Integer(0)
    } else {
      unevaluated(args)
    });
  }
  if all_integer {
    Ok(Expr::Integer(total_int))
  } else {
    // Recompute the real total from saturated forward arcs
    let mut total = 0.0;
    for (u, arcs) in adj.iter().enumerate() {
      for arc in arcs {
        if cost[u][arc.to] != 0.0 && arc.cap == 0 && u != arc.to {
          // forward arc fully used
          total += cost[u][arc.to];
        }
      }
    }
    Ok(Expr::Real(total))
  }
}

/// NearestNeighborGraph[points] / NearestNeighborGraph[points, k] -
/// undirected graph joining every point to its k nearest other points
/// (all equidistant ties included, so {0,1,2,3} links 1 to both
/// neighbors). Vertices keep input order; edges normalize to
/// vertex-order pairs and sort lexicographically. Non-lists emit
/// NearestNeighborGraph::list.
pub fn nearest_neighbor_graph_ast(
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  let unevaluated = |args: &[Expr]| unevaluated("NearestNeighborGraph", args);
  if args.is_empty() || args.len() > 2 {
    return Ok(unevaluated(args));
  }
  // Repeated points are one vertex.
  let deduped: Vec<Expr>;
  let points = match &args[0] {
    Expr::List(items) if !items.is_empty() => {
      let mut seen = std::collections::HashSet::new();
      deduped = items
        .iter()
        .filter(|p| seen.insert(crate::syntax::expr_to_string(p)))
        .cloned()
        .collect();
      &deduped
    }
    _ => {
      crate::emit_message(&crate::syntax::format_message_with_expr(
        "NearestNeighborGraph::list: List expected at position 1 in ",
        &unevaluated(args),
        ".",
      ));
      return Ok(unevaluated(args));
    }
  };
  // `{k, r}`: at most the `k` nearest ones, no farther away than `r`.
  let (count, radius) = match args.get(1) {
    Some(Expr::List(spec)) if spec.len() == 2 => {
      match crate::functions::try_eval_to_f64(&spec[1]) {
        Some(r) if r >= 0.0 => (Some(&spec[0]), r),
        _ => (args.get(1), f64::INFINITY),
      }
    }
    other => (other, f64::INFINITY),
  };
  let bounded = radius.is_finite();
  let within = |squared: f64| squared.sqrt() <= radius * (1.0 + 1e-12);
  let k = match count {
    None => 1usize,
    Some(Expr::Identifier(all)) if all == "All" && bounded => points.len(),
    // wolframscript asks its NearestFunction for k + 1 points (each point
    // finds itself first), which must be a machine integer.
    Some(Expr::Integer(k)) if *k >= 1 && i64::try_from(*k + 1).is_err() => {
      crate::emit_message(&format!(
        "NearestFunction::near3: {} is neither a non-negative integer nor a \
         list of the form {{n, r}} with n a positive integer and r a \
         non-negative search radius.",
        *k + 1
      ));
      return Ok(unevaluated(args));
    }
    Some(Expr::Integer(k)) if *k >= 1 => *k as usize,
    Some(bad)
      if !bounded
        && (matches!(bad, Expr::Rule { .. })
          || matches!(bad, Expr::Identifier(s) if s != "All")) =>
    {
      return Ok(unevaluated(args));
    }
    Some(Expr::Integer(_)) if bounded => return Ok(unevaluated(args)),
    Some(_) => {
      crate::emit_message(&crate::syntax::format_message_slots(
        "NearestNeighborGraph::inv: The argument {} in {} is not a valid \
         specification.",
        &[&args[1], &unevaluated(args)],
      ));
      return Ok(unevaluated(args));
    }
  };

  // Coordinates: scalars or equal-length numeric vectors; exact i128
  // when everything is an integer (ties matter), f64 otherwise
  let coords_of = |p: &Expr| -> Vec<Expr> {
    match p {
      Expr::List(cs) => cs.to_vec(),
      other => vec![other.clone()],
    }
  };
  let n = points.len();
  let mut coords: Vec<Vec<Expr>> = Vec::with_capacity(n);
  for p in points {
    let cs = coords_of(p);
    if !coords.is_empty() && cs.len() != coords[0].len() {
      return Ok(unevaluated(args));
    }
    coords.push(cs);
  }
  let all_integer = coords
    .iter()
    .all(|cs| cs.iter().all(|c| matches!(c, Expr::Integer(_))));

  // Squared distances, exact when possible (scaled by 2^20 for floats
  // only for ordering, never printed)
  let dist2 = |a: &[Expr], b: &[Expr]| -> Option<f64> {
    let mut acc = 0.0;
    for (x, y) in a.iter().zip(b) {
      let xv = crate::functions::try_eval_to_f64(x)?;
      let yv = crate::functions::try_eval_to_f64(y)?;
      acc += (xv - yv) * (xv - yv);
    }
    Some(acc)
  };
  // Exact squared distances: coordinates as far apart as 10^20 square past
  // the i128 range.
  let dist2_int = |a: &[Expr], b: &[Expr]| -> num_bigint::BigInt {
    a.iter()
      .zip(b)
      .map(|(x, y)| match (x, y) {
        (Expr::Integer(p), Expr::Integer(q)) => {
          let d = num_bigint::BigInt::from(*p) - *q;
          &d * &d
        }
        _ => unreachable!(),
      })
      .sum()
  };

  let mut pair_set: std::collections::BTreeSet<(usize, usize)> =
    std::collections::BTreeSet::new();
  for i in 0..n {
    // distances to all other points
    if all_integer {
      let mut ds: Vec<(num_bigint::BigInt, usize)> = (0..n)
        .filter(|&j| j != i)
        .map(|j| (dist2_int(&coords[i], &coords[j]), j))
        .collect();
      ds.sort_unstable();
      if ds.is_empty() {
        continue;
      }
      let cutoff = ds[(k - 1).min(ds.len() - 1)].0.clone();
      for (d, j) in &ds {
        if *d <= cutoff
          && within(num_traits::ToPrimitive::to_f64(d).unwrap_or(f64::MAX))
        {
          pair_set.insert((i.min(*j), i.max(*j)));
        }
      }
    } else {
      let mut ds: Vec<(f64, usize)> = Vec::new();
      for j in 0..n {
        if j == i {
          continue;
        }
        match dist2(&coords[i], &coords[j]) {
          Some(d) => ds.push((d, j)),
          None => return Ok(unevaluated(args)),
        }
      }
      ds.sort_by(|a, b| a.partial_cmp(b).unwrap());
      if ds.is_empty() {
        continue;
      }
      let cutoff = ds[(k - 1).min(ds.len() - 1)].0;
      for &(d, j) in &ds {
        if d <= cutoff && within(d) {
          pair_set.insert((i.min(j), i.max(j)));
        }
      }
    }
  }
  let edges: Vec<Expr> = pair_set
    .into_iter()
    .map(|(a, b)| {
      call("UndirectedEdge", vec![points[a].clone(), points[b].clone()])
    })
    .collect();
  Ok(call(
    "Graph",
    vec![Expr::List(points.clone().into()), Expr::List(edges.into())],
  ))
}

// ---------------------------------------------------------------------------
// EdgeConnectivity / VertexConnectivity via unit-capacity max-flow
// (Edmonds-Karp). Matches wolframscript:
// - EdgeConnectivity[g]: min over t of maxflow(v0, t); single-vertex
//   graphs stay unevaluated (wolframscript artifact)
// - VertexConnectivity[g]: n-1 for complete graphs, else min vertex cut
//   over non-adjacent pairs (vertex-splitting reduction)
// - 3-arg s-t forms; s == t returns VertexDegree[g, s] (edge) or
//   EdgeCount[g] (vertex), adjacent s, t give vertex connectivity 0 —
//   all replicating wolframscript's observed behavior
// - invalid vertices emit `inv` messages naming the argument position

fn bfs_max_flow(cap: &mut [Vec<i64>], s: usize, t: usize) -> i64 {
  let n = cap.len();
  let mut flow = 0;
  loop {
    let mut parent = vec![usize::MAX; n];
    parent[s] = s;
    let mut queue = std::collections::VecDeque::new();
    queue.push_back(s);
    while let Some(u) = queue.pop_front() {
      if u == t {
        break;
      }
      for v in 0..n {
        if parent[v] == usize::MAX && cap[u][v] > 0 {
          parent[v] = u;
          queue.push_back(v);
        }
      }
    }
    if parent[t] == usize::MAX {
      return flow;
    }
    let mut bottleneck = i64::MAX;
    let mut v = t;
    while v != s {
      let u = parent[v];
      bottleneck = bottleneck.min(cap[u][v]);
      v = u;
    }
    let mut v = t;
    while v != s {
      let u = parent[v];
      cap[u][v] -= bottleneck;
      cap[v][u] += bottleneck;
      v = u;
    }
    flow += bottleneck;
  }
}

/// Max number of edge-disjoint paths between s and t (unit edge capacities).
fn edge_maxflow(n: usize, pairs: &[(usize, usize)], s: usize, t: usize) -> i64 {
  let mut cap = vec![vec![0i64; n]; n];
  for &(a, b) in pairs {
    if a != b {
      cap[a][b] += 1;
      cap[b][a] += 1;
    }
  }
  bfs_max_flow(&mut cap, s, t)
}

/// Max number of internally vertex-disjoint paths between non-adjacent
/// s and t (vertex-splitting: v_in = v, v_out = v + n, unit vertex caps).
fn vertex_maxflow(
  n: usize,
  pairs: &[(usize, usize)],
  s: usize,
  t: usize,
) -> i64 {
  let inf = (n as i64 + 1) * 2;
  let mut cap = vec![vec![0i64; 2 * n]; 2 * n];
  for v in 0..n {
    cap[v][v + n] = if v == s || v == t { inf } else { 1 };
  }
  for &(a, b) in pairs {
    if a != b {
      cap[a + n][b] = inf;
      cap[b + n][a] = inf;
    }
  }
  bfs_max_flow(&mut cap, s + n, t)
}

/// Directed variant of `vertex_maxflow`: `arcs` are one-way, so arc a -> b only
/// links the out-side of a to the in-side of b.
fn directed_vertex_maxflow(
  n: usize,
  arcs: &[(usize, usize)],
  s: usize,
  t: usize,
) -> i64 {
  let inf = (n as i64 + 1) * 2;
  let mut cap = vec![vec![0i64; 2 * n]; 2 * n];
  for v in 0..n {
    cap[v][v + n] = if v == s || v == t { inf } else { 1 };
  }
  for &(a, b) in arcs {
    if a != b {
      cap[a + n][b] = inf;
    }
  }
  bfs_max_flow(&mut cap, s + n, t)
}

pub fn connectivity_ast(
  name: &str,
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  let unevaluated = || unevaluated(name, args);
  // Extract Graph[vertex list, undirected edge list]
  let (vertices, edge_exprs) = match &args[0] {
    Expr::FunctionCall {
      name: gname,
      args: gargs,
    } if gname == "Graph" && gargs.len() >= 2 => match (&gargs[0], &gargs[1]) {
      (Expr::List(v), Expr::List(e)) => (v, e),
      _ => return Ok(unevaluated()),
    },
    _ => return Ok(unevaluated()),
  };
  let vkeys: Vec<String> = vertices.iter().map(expr_to_string).collect();
  let n = vkeys.len();
  let mut pairs: Vec<(usize, usize)> = Vec::with_capacity(edge_exprs.len());
  // Directed arcs: a directed edge a -> b is one arc; an undirected edge is
  // two. Only used when the graph actually contains a directed edge.
  let mut arcs: Vec<(usize, usize)> = Vec::new();
  let mut directed = false;
  for e in edge_exprs {
    match e {
      Expr::FunctionCall {
        name: ename,
        args: eargs,
      } if (ename == "UndirectedEdge" || ename == "DirectedEdge")
        && matches!(eargs.len(), 2 | 3) =>
      {
        let a = vkeys.iter().position(|k| *k == expr_to_string(&eargs[0]));
        let b = vkeys.iter().position(|k| *k == expr_to_string(&eargs[1]));
        match (a, b) {
          (Some(a), Some(b)) => {
            pairs.push((a, b));
            if ename == "DirectedEdge" {
              directed = true;
              arcs.push((a, b));
            } else {
              arcs.push((a, b));
              arcs.push((b, a));
            }
          }
          _ => return Ok(unevaluated()),
        }
      }
      _ => return Ok(unevaluated()),
    }
  }

  // Directed graphs: EdgeConnectivity[g] is the smallest s-t edge cut, and
  // VertexConnectivity[g] the smallest s-t vertex cut, over all ordered pairs
  // (0 when the graph is not strongly connected). Other forms stay unevaluated.
  if directed {
    if name == "EdgeConnectivity" && args.len() == 1 {
      if n <= 1 {
        return Ok(unevaluated());
      }
      let mut min_flow = i64::MAX;
      for s in 0..n {
        for t in 0..n {
          if s != t {
            let mut cap = vec![vec![0i64; n]; n];
            for &(a, b) in &arcs {
              if a != b {
                cap[a][b] += 1;
              }
            }
            min_flow = min_flow.min(bfs_max_flow(&mut cap, s, t));
          }
        }
      }
      return Ok(Expr::Integer(min_flow as i128));
    }
    if name == "VertexConnectivity" && args.len() == 1 {
      if n <= 1 {
        return Ok(Expr::Integer(0));
      }
      let is_arc =
        |s: usize, t: usize| arcs.iter().any(|&(a, b)| a == s && b == t);
      let mut best: Option<i64> = None;
      for s in 0..n {
        for t in 0..n {
          if s != t && !is_arc(s, t) {
            let f = directed_vertex_maxflow(n, &arcs, s, t);
            best = Some(best.map_or(f, |b| b.min(f)));
            if f == 0 {
              return Ok(Expr::Integer(0));
            }
          }
        }
      }
      // Every ordered pair is adjacent: complete digraph, connectivity n - 1.
      return Ok(Expr::Integer(best.unwrap_or(n as i64 - 1) as i128));
    }
    return Ok(unevaluated());
  }

  let adjacent = |s: usize, t: usize| {
    pairs
      .iter()
      .any(|&(a, b)| (a == s && b == t) || (a == t && b == s))
  };

  if args.len() == 3 {
    let find = |e: &Expr| vkeys.iter().position(|k| *k == expr_to_string(e));
    let inv = |pos: usize| {
      crate::emit_message(&crate::syntax::format_message_with_expr(
        &format!("{name}::inv: The argument {pos} in "),
        &unevaluated(),
        " is not a valid vertex.",
      ));
    };
    let Some(s) = find(&args[1]) else {
      inv(2);
      return Ok(unevaluated());
    };
    let Some(t) = find(&args[2]) else {
      inv(3);
      return Ok(unevaluated());
    };
    if s == t {
      // wolframscript artifacts: degree of s (edge), edge count (vertex)
      return Ok(Expr::Integer(if name == "EdgeConnectivity" {
        pairs.iter().filter(|&&(a, b)| a == s || b == s).count() as i128
      } else {
        pairs.len() as i128
      }));
    }
    let result = if name == "EdgeConnectivity" {
      edge_maxflow(n, &pairs, s, t)
    } else if adjacent(s, t) {
      0
    } else {
      vertex_maxflow(n, &pairs, s, t)
    };
    return Ok(Expr::Integer(result as i128));
  }

  // Single-argument forms
  if name == "EdgeConnectivity" {
    if n <= 1 {
      return Ok(unevaluated());
    }
    let min_flow = (1..n)
      .map(|t| edge_maxflow(n, &pairs, 0, t))
      .min()
      .unwrap_or(0);
    return Ok(Expr::Integer(min_flow as i128));
  }
  // VertexConnectivity
  if n <= 1 {
    return Ok(Expr::Integer(0));
  }
  let mut best: Option<i64> = None;
  for s in 0..n {
    for t in (s + 1)..n {
      if !adjacent(s, t) {
        let f = vertex_maxflow(n, &pairs, s, t);
        best = Some(best.map_or(f, |b| b.min(f)));
        if f == 0 {
          return Ok(Expr::Integer(0));
        }
      }
    }
  }
  // All pairs adjacent: complete graph, connectivity n - 1
  Ok(Expr::Integer(best.unwrap_or(n as i64 - 1) as i128))
}

// ---------------------------------------------------------------------------
// KCoreComponents[g, k] — connected components of the k-core (the maximal
// subgraph in which every vertex has degree >= k), each as a vertex list.
// Matches wolframscript:
// - components are discovered in reverse VertexList order, members listed
//   in VertexList order, then stable-sorted by size descending
// - third argument must be "In" or "Out" (degree direction; identical to
//   the plain form on undirected graphs), anything else emits ::inv
// - non-integer k emits ::int; non-graph first arguments stay unevaluated
// Note: wolframscript's k <= 0 multi-component ordering is an internal
// artifact that is not replicated; k <= 0 performs no pruning here.

pub fn k_core_components_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let unevaluated = || unevaluated("KCoreComponents", args);
  let call_str = || {
    crate::syntax::format_expr(&unevaluated(), crate::syntax::ExprForm::Output)
  };
  let vertices = match &args[0] {
    Expr::FunctionCall {
      name: gname,
      args: gargs,
    } if gname == "Graph" && gargs.len() >= 2 => match (&gargs[0], &gargs[1]) {
      (Expr::List(v), Expr::List(_)) => v,
      _ => return Ok(unevaluated()),
    },
    _ => return Ok(unevaluated()),
  };
  let k = if let Expr::Integer(k) = &args[1] {
    *k
  } else {
    crate::emit_message(&format!(
      "KCoreComponents::int: Integer expected at position 2 in {}.",
      call_str()
    ));
    return Ok(unevaluated());
  };
  if args.len() == 3 {
    let valid = matches!(&args[2], Expr::String(s) if s == "In" || s == "Out");
    if !valid {
      crate::emit_message(&crate::syntax::format_message_with_expr(
        "KCoreComponents::inv: The argument ",
        &args[2],
        &format!(" in {} is not a valid parameter.", call_str()),
      ));
      return Ok(unevaluated());
    }
  }

  let vkeys: Vec<String> = vertices.iter().map(expr_to_string).collect();
  let n = vkeys.len();
  let Some((_, pairs)) = parse_graph_pairs(&args[0]) else {
    return Ok(unevaluated());
  };
  // Underlying simple graph: dedup edges, drop self-loops. The degree that
  // counts is the one in it, or the number of arcs in or out.
  let mut adj: Vec<std::collections::BTreeSet<usize>> =
    vec![std::collections::BTreeSet::default(); n];
  let mut counted = adj.clone();
  let direction = args.get(2).map(expr_to_string);
  for (a, b, directed) in pairs {
    if a == b {
      continue;
    }
    adj[a].insert(b);
    adj[b].insert(a);
    if !directed || direction.as_deref() != Some("\"In\"") {
      counted[a].insert(b);
    }
    if !directed || direction.as_deref() != Some("\"Out\"") {
      counted[b].insert(a);
    }
  }

  // Prune to the k-core: repeatedly remove vertices with degree < k
  let mut alive = vec![true; n];
  if k > 0 {
    loop {
      let mut changed = false;
      for v in 0..n {
        if alive[v]
          && (counted[v].iter().filter(|&&u| alive[u]).count() as i128) < k
        {
          alive[v] = false;
          changed = true;
        }
      }
      if !changed {
        break;
      }
    }
  }

  // Connected components; members listed in VertexList order
  let mut seen = vec![false; n];
  let mut components: Vec<Vec<usize>> = Vec::new();
  for start in 0..n {
    if !alive[start] || seen[start] {
      continue;
    }
    let mut members = Vec::new();
    let mut queue = std::collections::VecDeque::new();
    seen[start] = true;
    queue.push_back(start);
    while let Some(u) = queue.pop_front() {
      members.push(u);
      for &v in &adj[u] {
        if alive[v] && !seen[v] {
          seen[v] = true;
          queue.push_back(v);
        }
      }
    }
    members.sort_unstable();
    components.push(members);
  }
  // wolframscript order: size descending, ties broken by the position of
  // the first member in the vertex list, descending
  components
    .sort_by_key(|c| (std::cmp::Reverse(c.len()), std::cmp::Reverse(c[0])));

  Ok(Expr::List(
    components
      .into_iter()
      .map(|c| Expr::List(c.into_iter().map(|i| vertices[i].clone()).collect()))
      .collect::<Vec<_>>()
      .into(),
  ))
}

// ---------------------------------------------------------------------------
// FindClique[g], FindClique[g, spec], FindClique[g, spec, count] — maximal
// cliques (cliques not contained in any larger clique), matching
// wolframscript's conventions (decoded by probing):
// - spec: n (size <= n), {n} (exactly n), {min, max}, Infinity; sizes are
//   filtered AFTER maximality is determined in the whole graph
// - count 1 (default): the largest qualifying clique, ties broken by
//   ascending lexicographic vertex order
// - count k >= 2: the first k maximal cliques in ascending lexicographic
//   enumeration order, then sorted by size descending / lex descending
// - count All: all qualifying cliques, size descending / lex descending
// - isolated vertices are maximal 1-cliques; invalid specs emit ::inv

fn bron_kerbosch(
  adj: &[Vec<bool>],
  r: &mut Vec<usize>,
  p: &mut Vec<usize>,
  x: &mut Vec<usize>,
  out: &mut Vec<Vec<usize>>,
) {
  if p.is_empty() && x.is_empty() {
    out.push(r.clone());
    return;
  }
  // Pivot: vertex in P ∪ X with most neighbors in P
  let pivot = p
    .iter()
    .chain(x.iter())
    .copied()
    .max_by_key(|&u| p.iter().filter(|&&v| adj[u][v]).count());
  let candidates: Vec<usize> = match pivot {
    Some(u) => p.iter().copied().filter(|&v| !adj[u][v]).collect(),
    None => p.clone(),
  };
  for v in candidates {
    r.push(v);
    let mut new_p: Vec<usize> =
      p.iter().copied().filter(|&w| adj[v][w]).collect();
    let mut new_x: Vec<usize> =
      x.iter().copied().filter(|&w| adj[v][w]).collect();
    bron_kerbosch(adj, r, &mut new_p, &mut new_x, out);
    r.pop();
    p.retain(|&w| w != v);
    x.push(v);
  }
}

pub fn find_clique_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let unevaluated = || unevaluated("FindClique", args);
  // In a digraph, arcs both ways make two vertices adjacent.
  if let Some((_, arcs)) = args.first().and_then(directed_arcs)
    && let Some((vertices, _, _)) = graph_parts(&args[0])
  {
    let mutual: Vec<Expr> = arcs
      .iter()
      .filter(|&&(a, b)| a < b && arcs.contains(&(b, a)))
      .map(|&(a, b)| {
        call(
          "UndirectedEdge",
          vec![vertices[a].clone(), vertices[b].clone()],
        )
      })
      .collect();
    let mut undirected = args.to_vec();
    undirected[0] = call(
      "Graph",
      vec![Expr::List(vertices.into()), Expr::List(mutual.into())],
    );
    let result = find_clique_ast(&undirected)?;
    return Ok(match result {
      Expr::List(_) => result,
      _ => unevaluated(),
    });
  }
  let call_str = || {
    crate::syntax::format_expr(&unevaluated(), crate::syntax::ExprForm::Output)
  };
  let inv = |arg: &Expr| {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      "FindClique::inv: The argument ",
      arg,
      &format!(" in {} is not a valid parameter.", call_str()),
    ));
  };
  let (vertices, edge_exprs) = match &args[0] {
    Expr::FunctionCall {
      name: gname,
      args: gargs,
    } if gname == "Graph" && gargs.len() >= 2 => match (&gargs[0], &gargs[1]) {
      (Expr::List(v), Expr::List(e)) => (v, e),
      _ => return Ok(unevaluated()),
    },
    _ => return Ok(unevaluated()),
  };

  // Size specification
  let is_infinity = |e: &Expr| {
    matches!(e, Expr::Identifier(s) if s == "Infinity")
      || matches!(e, Expr::FunctionCall { name, .. } if name == "DirectedInfinity")
  };
  let (min_size, max_size): (usize, usize) = if args.len() >= 2 {
    match &args[1] {
      Expr::Integer(n) if *n >= 1 => (1, *n as usize),
      e if is_infinity(e) => (1, usize::MAX),
      Expr::List(items) if items.len() == 1 => match &items[0] {
        Expr::Integer(n) if *n >= 1 => (*n as usize, *n as usize),
        _ => {
          inv(&args[1]);
          return Ok(unevaluated());
        }
      },
      Expr::List(items) if items.len() == 2 => match (&items[0], &items[1]) {
        (Expr::Integer(lo), Expr::Integer(hi)) if *lo >= 1 && *hi >= *lo => {
          (*lo as usize, *hi as usize)
        }
        (Expr::Integer(lo), e) if *lo >= 1 && is_infinity(e) => {
          (*lo as usize, usize::MAX)
        }
        _ => {
          inv(&args[1]);
          return Ok(unevaluated());
        }
      },
      other => {
        inv(other);
        return Ok(unevaluated());
      }
    }
  } else {
    (1, usize::MAX)
  };

  // Count specification
  enum Count {
    One,
    K(usize),
    All,
  }
  let count = if args.len() == 3 {
    match &args[2] {
      Expr::Integer(1) => Count::One,
      Expr::Integer(k) if *k >= 2 => Count::K(*k as usize),
      Expr::Identifier(s) if s == "All" => Count::All,
      e if is_infinity(e) => Count::All,
      other => {
        inv(other);
        return Ok(unevaluated());
      }
    }
  } else {
    Count::One
  };

  let n = vertices.len();
  let mut adj = vec![vec![false; n]; n];
  for e in edge_exprs {
    if let Expr::FunctionCall {
      name: ename,
      args: eargs,
    } = e
      && ename == "UndirectedEdge"
      && matches!(eargs.len(), 2 | 3)
    {
      let vkey = |x: &Expr| {
        vertices
          .iter()
          .position(|v| expr_to_string(v) == expr_to_string(x))
      };
      match (vkey(&eargs[0]), vkey(&eargs[1])) {
        (Some(a), Some(b)) if a != b => {
          adj[a][b] = true;
          adj[b][a] = true;
        }
        (Some(_), Some(_)) => {}
        _ => return Ok(unevaluated()),
      }
    } else {
      return Ok(unevaluated());
    }
  }

  // All maximal cliques (members sorted ascending), then filter by size
  let mut cliques: Vec<Vec<usize>> = Vec::new();
  let mut p: Vec<usize> = (0..n).collect();
  bron_kerbosch(&adj, &mut Vec::new(), &mut p, &mut Vec::new(), &mut cliques);
  for c in &mut cliques {
    c.sort_unstable();
  }
  let mut qualifying: Vec<Vec<usize>> = cliques
    .into_iter()
    .filter(|c| c.len() >= min_size && c.len() <= max_size)
    .collect();
  // Ascending lexicographic enumeration order
  qualifying.sort();

  let selected: Vec<Vec<usize>> = match count {
    Count::One => {
      let best_len = qualifying.iter().map(std::vec::Vec::len).max();
      match best_len {
        Some(l) => {
          vec![
            qualifying
              .iter()
              .find(|c| c.len() == l)
              .cloned()
              .unwrap_or_default(),
          ]
        }
        None => Vec::new(),
      }
    }
    Count::K(k) => {
      let mut taken: Vec<Vec<usize>> = qualifying.into_iter().take(k).collect();
      taken.sort_by(|a, b| b.len().cmp(&a.len()).then_with(|| b.cmp(a)));
      taken
    }
    Count::All => {
      qualifying.sort_by(|a, b| b.len().cmp(&a.len()).then_with(|| b.cmp(a)));
      qualifying
    }
  };

  Ok(Expr::List(
    selected
      .into_iter()
      .map(|c| {
        Expr::List(
          c.into_iter()
            .map(|i| vertices[i].clone())
            .collect::<Vec<_>>()
            .into(),
        )
      })
      .collect::<Vec<_>>()
      .into(),
  ))
}

// ---------------------------------------------------------------------------
// HighlightGraph
// ---------------------------------------------------------------------------

/// Flatten a `HighlightGraph` highlight specification into `(part, style)`
/// pairs. A specification is any of
///
/// - a single vertex or edge,
/// - a list of specifications (nested arbitrarily deep),
/// - `Style[spec, directives…]`, which overrides the inherited style,
/// - a `Graph[…]`, standing for all of its vertices and edges.
///
/// `style` is the style in force for that part: the innermost `Style`
/// wrapper seen on the way down, or `inherited` when there was none.
fn collect_highlight_items(
  spec: &Expr,
  inherited: &Expr,
  out: &mut Vec<(Expr, Expr)>,
) {
  match spec {
    Expr::List(items) => {
      for item in items {
        collect_highlight_items(item, inherited, out);
      }
    }
    Expr::FunctionCall { name, args } if name == "Style" && args.len() >= 2 => {
      let style = if args.len() == 2 {
        args[1].clone()
      } else {
        call("Directive", args[1..].to_vec())
      };
      collect_highlight_items(&args[0], &style, out);
    }
    // A subgraph highlights every one of its vertices and edges.
    Expr::FunctionCall { name, args } if name == "Graph" && args.len() >= 2 => {
      for part in [&args[0], &args[1]] {
        if let Expr::List(items) = part {
          for item in items {
            out.push((item.clone(), inherited.clone()));
          }
        }
      }
    }
    other => out.push((other.clone(), inherited.clone())),
  }
}

/// Wolfram's highlight look for a vertex and for an edge: dark red
/// (`Hue[1, 1, 0.7]`), opaque, and with `GraphHighlightStyle -> "Thick"`
/// thick edges and outlines around a light red vertex.
fn highlight_looks(thick: bool) -> (Expr, Expr) {
  let dark_red = || {
    call(
      "Hue",
      vec![Expr::Integer(1), Expr::Integer(1), Expr::Real(0.7)],
    )
  };
  let opaque = || call1("Opacity", Expr::Integer(1));
  let large = || call1("Thickness", id_expr("Large"));
  if thick {
    (
      call(
        "Directive",
        vec![
          call(
            "RGBColor",
            vec![Expr::Real(0.85), Expr::Real(0.5), Expr::Real(0.5)],
          ),
          call1(
            "EdgeForm",
            Expr::List(vec![large(), dark_red(), opaque()].into()),
          ),
        ],
      ),
      call("Directive", vec![large(), dark_red(), opaque()]),
    )
  } else {
    (
      call(
        "Directive",
        vec![
          dark_red(),
          call1("EdgeForm", Expr::List(vec![dark_red(), opaque()].into())),
        ],
      ),
      call("Directive", vec![dark_red(), opaque()]),
    )
  }
}

/// The named settings of `GraphHighlightStyle`, as
/// `GraphElementData["GraphHighlightStyle"]` lists them.
const GRAPH_HIGHLIGHT_STYLES: [&str; 9] = [
  "Dashed",
  "Dotted",
  "Thick",
  "VertexConcaveDiamond",
  "VertexDiamond",
  "VertexTriangle",
  "DehighlightFade",
  "DehighlightGray",
  "DehighlightHide",
];

/// GraphElementData["GraphHighlightStyle"] — the settings
/// `GraphHighlightStyle` accepts: `Automatic` followed by the named
/// styles. Other element kinds stay unevaluated.
pub fn graph_element_data_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  match args {
    [Expr::String(kind)] if kind == "GraphHighlightStyle" => Ok(Expr::List(
      std::iter::once(id_expr("Automatic"))
        .chain(GRAPH_HIGHLIGHT_STYLES.iter().map(|s| str_expr(s)))
        .collect(),
    )),
    _ => Ok(unevaluated("GraphElementData", args)),
  }
}

/// Turn a `Graph`'s `GraphHighlight -> {part, …}` into per-part style
/// (and, for the `"Vertex…"` styles, shape) rules, in the look that
/// `GraphHighlightStyle -> style` names. The rules go after any the
/// graph already has, so an explicit per-part style (such as the ones
/// `HighlightGraph` writes) still wins. The `"Dehighlight…"` styles
/// also restyle every part that is *not* highlighted: faded, gray, or
/// hidden.
fn apply_graph_highlight(
  vertices: &[Expr],
  edges: &[Expr],
  highlight: &[Expr],
  style: Option<&Expr>,
  vertex_rules: &mut Vec<(Expr, Expr)>,
  edge_rules: &mut Vec<(Expr, Expr)>,
  shape_rules: &mut Vec<(Expr, String)>,
) {
  let name = match style {
    Some(Expr::String(s)) => s.as_str(),
    _ => "",
  };
  let (vertex_look, mut edge_look) = highlight_looks(name == "Thick");
  match name {
    "Dashed" => {
      edge_look = call("Directive", vec![edge_look, id_expr("Dashed")]);
    }
    "Dotted" => {
      edge_look = call("Directive", vec![edge_look, id_expr("Dotted")]);
    }
    _ => {}
  }
  let shape = match name {
    "VertexConcaveDiamond" => Some("ConcaveDiamond"),
    "VertexDiamond" => Some("Diamond"),
    "VertexTriangle" => Some("Triangle"),
    _ => None,
  };
  let dehighlight = match name {
    "DehighlightFade" => Some(call1("Opacity", Expr::Real(0.2))),
    "DehighlightGray" => Some(call1("GrayLevel", Expr::Real(0.8))),
    "DehighlightHide" => Some(call1("Opacity", Expr::Integer(0))),
    _ => None,
  };

  let plain = |e: &Expr| unwrap_edge_wrappers(e).0.clone();
  let is_highlighted_vertex =
    |v: &Expr| highlight.iter().any(|h| vertex_matches_rule(v, h));
  let is_highlighted_edge =
    |e: &Expr| highlight.iter().any(|h| same_edge(&plain(e), h));
  for v in vertices {
    let v = unwrap_vertex_style(v).0.clone();
    if is_highlighted_vertex(&v) {
      vertex_rules.push((v.clone(), vertex_look.clone()));
      if let Some(shape) = shape {
        shape_rules.push((v, shape.to_string()));
      }
    } else if let Some(look) = &dehighlight {
      vertex_rules.push((v, look.clone()));
    }
  }
  for e in edges {
    let e = plain(e);
    if is_highlighted_edge(&e) {
      edge_rules.push((e, edge_look.clone()));
    } else if let Some(look) = &dehighlight {
      edge_rules.push((e, look.clone()));
    }
  }
}

/// HighlightGraph[g, spec, opts…] — `g` with the vertices and edges named
/// by `spec` drawn in the highlight style (red by default; `Style[part,
/// directives…]` inside `spec` picks a different one per part).
///
/// The highlight is expressed as `VertexStyle` / `EdgeStyle` rules on the
/// returned graph, so `VertexList`, `EdgeList` and friends still see the
/// plain parts and a highlight can be layered on top of styles the graph
/// already carries. Parts that are not in `g` are ignored, as in
/// wolframscript. Trailing options (`ImageSize`, …) are appended to the
/// graph's own options and so win over them. `GraphHighlightStyle ->
/// "Thick"` selects Wolfram's thick look (see [`highlight_looks`]).
pub fn highlight_graph_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let unevaluated = || unevaluated("HighlightGraph", args);
  if args.len() < 2 {
    return Ok(unevaluated());
  }
  let Some((vertices, edges, options)) = graph_parts(&args[0]) else {
    return Ok(unevaluated());
  };

  // `None` marks a part highlighted in the `GraphHighlightStyle` look
  // rather than in a `Style[part, …]` of its own.
  let default_style = id_expr("None");
  let mut items: Vec<(Expr, Expr)> = Vec::new();
  collect_highlight_items(&args[1], &default_style, &mut items);
  let thick = args[2..].iter().any(|o| {
    crate::evaluator::dispatch::list_operations::as_rule(o).is_some_and(
      |(k, v)| {
        matches!(k, Expr::Identifier(n) if n == "GraphHighlightStyle")
          && matches!(v, Expr::String(s) if s == "Thick")
      },
    )
  });
  let (vertex_look, edge_look) = highlight_looks(thick);

  // Sort each highlighted part into a VertexStyle or an EdgeStyle rule.
  // A part that names neither a vertex nor an edge of `g` is dropped.
  let mut vertex_rules: Vec<Expr> = Vec::new();
  let mut edge_rules: Vec<Expr> = Vec::new();
  // The parts themselves, with their `Style` wrappers dropped — what
  // `AnnotationValue[g, GraphHighlight]` reads back.
  let mut highlighted: Vec<Expr> = Vec::new();
  for (part, style) in items {
    let own =
      (!matches!(&style, Expr::Identifier(s) if s == "None")).then_some(style);
    if vertices.iter().any(|v| vertex_matches_rule(v, &part)) {
      highlighted.push(part.clone());
      let look = own.unwrap_or_else(|| vertex_look.clone());
      vertex_rules.push(rule_expr(part, look));
    } else if edges.iter().any(|e| same_edge(e, &part)) {
      highlighted.push(part.clone());
      let look = own.unwrap_or_else(|| edge_look.clone());
      edge_rules.push(rule_expr(part, look));
    }
  }

  // Merge with any style the graph already carries: existing values come
  // first so the highlight rules override them for the parts they name.
  let mut merged: Vec<Expr> = Vec::new();
  for (name, rules) in
    [("VertexStyle", vertex_rules), ("EdgeStyle", edge_rules)]
  {
    if rules.is_empty() {
      continue;
    }
    let mut value: Vec<Expr> = match graph_option(&options, name) {
      Some(Expr::List(ref existing)) => existing.to_vec(),
      Some(existing) => vec![existing],
      None => Vec::new(),
    };
    value.extend(rules);
    merged.push(rule_expr(id_expr(name), Expr::List(value.into())));
  }
  merged.push(rule_expr(
    id_expr("GraphHighlight"),
    Expr::List(highlighted.into()),
  ));

  let merged_names: Vec<&str> = merged
    .iter()
    .filter_map(|o| match o {
      Expr::Rule { pattern, .. } => match pattern.as_ref() {
        Expr::Identifier(s) => Some(s.as_str()),
        _ => None,
      },
      _ => None,
    })
    .collect();

  let mut graph_args =
    vec![Expr::List(vertices.into()), Expr::List(edges.into())];
  graph_args.extend(
    options
      .iter()
      .filter(|o| match o {
        Expr::Rule { pattern, .. } => match pattern.as_ref() {
          Expr::Identifier(s) => !merged_names.contains(&s.as_str()),
          _ => true,
        },
        _ => true,
      })
      .cloned(),
  );
  graph_args.extend(merged);
  graph_args.extend(args[2..].iter().cloned());

  Ok(call("Graph", graph_args))
}

// ---------------------------------------------------------------------------
// Subgraph[g, vertices] — the induced subgraph. The vertex list keeps the
// given order (unknown vertices are ignored); edges are sorted by the
// (max, min) positions of their endpoints in the given list, with the
// earlier-position endpoint first — matching wolframscript for generator
// graphs (CycleGraph, PetersenGraph, ...). Note: wolframscript's edge
// display order for explicitly-constructed graphs is an igraph artifact
// that is not replicated. Subgraph[g, vertices, opts] passes the trailing
// Graph options on to the resulting graph.
pub fn subgraph_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let unevaluated = || unevaluated("Subgraph", args);
  // Subgraph[{e1, e2, …}, vs]: the edge list (rules or edges) stands for
  // the graph it builds.
  if let Expr::List(items) = &args[0]
    && !items.is_empty()
    && items.iter().all(|e| {
      matches!(e, Expr::Rule { .. })
        || matches!(e, Expr::FunctionCall { name, args }
          if (name == "DirectedEdge" || name == "UndirectedEdge")
            && matches!(args.len(), 2 | 3))
    })
  {
    let g = crate::evaluator::evaluate_expr_to_expr(&call1(
      "Graph",
      args[0].clone(),
    ))?;
    if matches!(&g, Expr::FunctionCall { name, .. } if name == "Graph") {
      let mut new_args = vec![g];
      new_args.extend(args[1..].iter().cloned());
      return subgraph_ast(&new_args);
    }
    return Ok(unevaluated());
  }
  let (vertices, edge_exprs) = match &args[0] {
    Expr::FunctionCall {
      name: gname,
      args: gargs,
    } if gname == "Graph" && gargs.len() >= 2 => match (&gargs[0], &gargs[1]) {
      (Expr::List(v), Expr::List(e)) => (v, e),
      _ => return Ok(unevaluated()),
    },
    _ => return Ok(unevaluated()),
  };
  // The vertex spec: a list, or a single vertex
  let requested: Vec<Expr> = match &args[1] {
    Expr::List(items) => items.iter().cloned().collect(),
    single => vec![single.clone()],
  };
  // Keep only vertices of g, in the requested order, deduplicated
  let mut sub_vertices: Vec<Expr> = Vec::new();
  let mut sub_keys: Vec<String> = Vec::new();
  for r in requested {
    let key = expr_to_string(&r);
    if vertices.iter().any(|v| expr_to_string(v) == key)
      && !sub_keys.contains(&key)
    {
      sub_keys.push(key);
      sub_vertices.push(r);
    }
  }
  let pos_of = |e: &Expr| sub_keys.iter().position(|k| *k == expr_to_string(e));
  let mut edges: Vec<((usize, usize), Expr)> = Vec::new();
  let mut has_directed = false;
  for e in edge_exprs {
    if let Expr::FunctionCall {
      name: ename,
      args: eargs,
    } = e
      && ename == "UndirectedEdge"
      && matches!(eargs.len(), 2 | 3)
      && let (Some(pa), Some(pb)) = (pos_of(&eargs[0]), pos_of(&eargs[1]))
    {
      let (first, second) = if pa <= pb {
        (eargs[0].clone(), eargs[1].clone())
      } else {
        (eargs[1].clone(), eargs[0].clone())
      };
      edges.push((
        (pa.max(pb), pa.min(pb)),
        call(
          "UndirectedEdge",
          [first, second]
            .into_iter()
            .chain(eargs.get(2).cloned())
            .collect::<Vec<_>>(),
        ),
      ));
    } else if let Expr::FunctionCall {
      name: ename,
      args: eargs,
    } = e
      && ename == "DirectedEdge"
      && matches!(eargs.len(), 2 | 3)
      && pos_of(&eargs[0]).is_some()
      && pos_of(&eargs[1]).is_some()
    {
      // A directed edge keeps its orientation, and a graph with directed
      // edges keeps g's edge order.
      has_directed = true;
      edges.push(((0, 0), e.clone()));
    }
  }
  if !has_directed {
    edges.sort_by_key(|(k, _)| *k);
  }
  let mut graph_args = vec![
    Expr::List(sub_vertices.into()),
    Expr::List(edges.into_iter().map(|(_, e)| e).collect::<Vec<_>>().into()),
  ];
  graph_args.extend(args[2..].iter().cloned());
  // (The options of the whole graph hold for its parts.)
  if let Expr::FunctionCall { args: own, .. } = &args[0]
    && args.len() == 2
  {
    graph_args.extend(own.iter().skip(2).cloned());
  }
  Ok(call("Graph", graph_args))
}

/// KirchhoffGraph[m] / KirchhoffGraph[vertices, m] — build the graph whose
/// Kirchhoff (Laplacian) matrix is m. Off-diagonal entries must be
/// non-positive integers; -k means k parallel edges (the diagonal is not
/// validated, matching wolframscript). A symmetric matrix gives undirected
/// edges from the upper triangle; a non-symmetric one gives directed edges
/// row by row. Trailing arguments (Graph options) pass through.
pub fn kirchhoff_graph_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let unevaluated = || unevaluated("KirchhoffGraph", args);
  if args.is_empty() {
    return Ok(unevaluated());
  }
  // A matrix that is no list is reported before the vertices.
  let is_matrix = |e: &Expr| {
    matches!(e, Expr::List(rows)
      if !rows.is_empty() && rows.iter().all(|r| matches!(r, Expr::List(_))))
  };
  if let [_, m, ..] = args
    && !is_matrix(m)
    && !matches!(m, Expr::Rule { .. } | Expr::RuleDelayed { .. })
  {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      "KirchhoffGraph::matsq: Argument ",
      m,
      " at position 2 is not a nonempty square matrix.",
    ));
    return Ok(unevaluated());
  }
  // Vertices that are no list: wolframscript deduplicates them first and
  // then rejects them.
  if let [v, m @ Expr::List(_), ..] = args
    && !matches!(v, Expr::List(_))
  {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      "DeleteDuplicates::normal: Nonatomic expression expected at position 1 in ",
      &call1("DeleteDuplicates", v.clone()),
      ".",
    ));
    let mut deduplicated = args.to_vec();
    deduplicated[0] = call1("DeleteDuplicates", v.clone());
    crate::emit_message(&crate::syntax::format_message_pieces(&[
      crate::syntax::MessagePiece::Text(
        "KirchhoffGraph::inv: The argument ".to_string(),
      ),
      crate::syntax::MessagePiece::Expr(m),
      crate::syntax::MessagePiece::Text(" in ".to_string()),
      crate::syntax::MessagePiece::Expr(&crate::helpers::unevaluated(
        "KirchhoffGraph",
        &deduplicated,
      )),
      crate::syntax::MessagePiece::Text(
        " is not a valid Kirchhoff matrix.".to_string(),
      ),
    ]));
    crate::emit_message(&crate::syntax::format_message_with_expr(
      "KirchhoffGraph::list: List expected at position 1 in ",
      &unevaluated(),
      ".",
    ));
    return Ok(unevaluated());
  }
  // Optional leading vertex-name list, then the matrix, then options.
  let (names, matrix_expr, matrix_pos, extra) = match args {
    [Expr::List(v), m @ Expr::List(rows), rest @ ..]
      if v.iter().all(|e| !matches!(e, Expr::List(_)))
        && rows.iter().all(|r| matches!(r, Expr::List(_))) =>
    {
      (Some(v), m, 2, rest)
    }
    [m, rest @ ..] => (None, m, 1, rest),
    _ => return Ok(unevaluated()),
  };

  let not_square = || {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      "KirchhoffGraph::matsq: Argument ",
      matrix_expr,
      &format!(" at position {matrix_pos} is not a nonempty square matrix."),
    ));
    Ok(unevaluated())
  };
  let invalid = || {
    crate::emit_message(&crate::syntax::format_message_pieces(&[
      crate::syntax::MessagePiece::Text(
        "KirchhoffGraph::inv: The argument ".to_string(),
      ),
      crate::syntax::MessagePiece::Expr(matrix_expr),
      crate::syntax::MessagePiece::Text(" in ".to_string()),
      crate::syntax::MessagePiece::Expr(&unevaluated()),
      crate::syntax::MessagePiece::Text(
        " is not a valid Kirchhoff matrix.".to_string(),
      ),
    ]));
    Ok(unevaluated())
  };
  let Expr::List(rows) = matrix_expr else {
    return not_square();
  };
  let n = rows.len();
  let mut matrix: Vec<Vec<i64>> = Vec::with_capacity(n);
  for row in rows {
    let Expr::List(cells) = row else {
      return not_square();
    };
    if cells.len() != n {
      return not_square();
    }
    let mut out = Vec::with_capacity(n);
    for cell in cells {
      match cell {
        Expr::Integer(v) => match i64::try_from(*v) {
          Ok(v) => out.push(v),
          Err(_) => return invalid(),
        },
        _ => return invalid(),
      }
    }
    matrix.push(out);
  }
  if n == 0 {
    return not_square();
  }
  for (i, row) in matrix.iter().enumerate() {
    for (j, &v) in row.iter().enumerate() {
      if i != j && v > 0 {
        return invalid();
      }
    }
  }

  let vertices: Vec<Expr> = match names {
    Some(v) => {
      if v.len() != n {
        return Ok(unevaluated());
      }
      v.to_vec()
    }
    None => (1..=n as i128).map(Expr::Integer).collect(),
  };
  let symmetric = (0..n).all(|i| (0..n).all(|j| matrix[i][j] == matrix[j][i]));
  let mut edges: Vec<Expr> = Vec::new();
  for i in 0..n {
    for j in 0..n {
      if i == j || matrix[i][j] >= 0 || (symmetric && j < i) {
        continue;
      }
      let head = edge_head(!symmetric);
      for _ in 0..(-matrix[i][j]) {
        edges.push(call(head, vec![vertices[i].clone(), vertices[j].clone()]));
      }
    }
  }
  let mut graph_args =
    vec![Expr::List(vertices.into()), Expr::List(edges.into())];
  graph_args.extend(extra.iter().cloned());
  Ok(call("Graph", graph_args))
}

/// IncidenceGraph[m] / IncidenceGraph[vertices, m] — build the graph whose
/// vertex-by-edge incidence matrix is m. Recognized column patterns are the
/// ones IncidenceMatrix itself produces: two 1s → undirected edge, a -1/+1
/// pair → directed edge, a single 2 → undirected self-loop, a single -2 →
/// directed self-loop. wolframscript emits directed edges first (in column
/// order, -2 loops in place), then undirected non-loop edges, then the
/// undirected self-loops.
pub fn incidence_graph_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let unevaluated = || unevaluated("IncidenceGraph", args);
  let (names, matrix_expr, matrix_pos) = match args {
    [m] => (None, m, 1),
    [Expr::List(v), m] => (Some(v), m, 2),
    _ => return Ok(unevaluated()),
  };

  // The matrix must be a nonempty rectangular list of integer lists.
  let not_a_matrix = || {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      "IncidenceGraph::matrix: Argument ",
      matrix_expr,
      &format!(
        " at position {matrix_pos} is not a nonempty rectangular matrix."
      ),
    ));
    Ok(unevaluated())
  };
  let invalid = || {
    crate::emit_message(&crate::syntax::format_message_pieces(&[
      crate::syntax::MessagePiece::Text(
        "IncidenceGraph::inv: The argument ".to_string(),
      ),
      crate::syntax::MessagePiece::Expr(matrix_expr),
      crate::syntax::MessagePiece::Text(" in ".to_string()),
      crate::syntax::MessagePiece::Expr(&unevaluated()),
      crate::syntax::MessagePiece::Text(
        " is not a valid incidence matrix.".to_string(),
      ),
    ]));
    Ok(unevaluated())
  };
  let Expr::List(rows) = matrix_expr else {
    return not_a_matrix();
  };
  let mut matrix: Vec<Vec<&Expr>> = Vec::with_capacity(rows.len());
  for row in rows {
    match row {
      Expr::List(cells) if !cells.is_empty() => {
        matrix.push(cells.iter().collect());
      }
      _ => return not_a_matrix(),
    }
  }
  if matrix.is_empty() || matrix.iter().any(|r| r.len() != matrix[0].len()) {
    return not_a_matrix();
  }
  let n = matrix.len();
  let n_cols = matrix[0].len();
  let int_matrix: Option<Vec<Vec<i64>>> = matrix
    .iter()
    .map(|r| {
      r.iter()
        .map(|c| match c {
          Expr::Integer(v) => i64::try_from(*v).ok(),
          _ => None,
        })
        .collect()
    })
    .collect();
  let Some(int_matrix) = int_matrix else {
    return invalid();
  };

  // A row-name list of the wrong length stays silently unevaluated.
  let vertices: Vec<Expr> = match names {
    Some(v) => {
      if v.len() != n {
        return Ok(unevaluated());
      }
      v.to_vec()
    }
    None => (1..=n as i128).map(Expr::Integer).collect(),
  };

  let edge = |head: &str, i: usize, j: usize| {
    call(head, vec![vertices[i].clone(), vertices[j].clone()])
  };
  let mut directed: Vec<Expr> = Vec::new();
  let mut undirected: Vec<Expr> = Vec::new();
  let mut loops: Vec<Expr> = Vec::new();
  for c in 0..n_cols {
    let nonzero: Vec<(usize, i64)> = (0..n)
      .filter(|&r| int_matrix[r][c] != 0)
      .map(|r| (r, int_matrix[r][c]))
      .collect();
    match nonzero.as_slice() {
      [(i, 1), (j, 1)] => undirected.push(edge("UndirectedEdge", *i, *j)),
      [(i, -1), (j, 1)] => directed.push(edge("DirectedEdge", *i, *j)),
      [(i, 1), (j, -1)] => directed.push(edge("DirectedEdge", *j, *i)),
      [(i, 2)] => loops.push(edge("UndirectedEdge", *i, *i)),
      [(i, -2)] => directed.push(edge("DirectedEdge", *i, *i)),
      _ => return invalid(),
    }
  }
  let mut edges = directed;
  edges.append(&mut undirected);
  edges.append(&mut loops);
  Ok(call(
    "Graph",
    vec![Expr::List(vertices.into()), Expr::List(edges.into())],
  ))
}

// LineGraph[g] — the line graph: one vertex per edge of g (numbered by
// EdgeList position), with two vertices adjacent when the underlying
// edges share an endpoint. Edges are listed in ascending canonical order,
// matching wolframscript for generator graphs (the reversed display
// orientation wolframscript uses for explicitly-constructed graphs is an
// igraph artifact that is not replicated).
pub fn line_graph_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let unevaluated = || unevaluated("LineGraph", args);
  let edge_exprs = match &args[0] {
    Expr::FunctionCall {
      name: gname,
      args: gargs,
    } if gname == "Graph" && gargs.len() >= 2 => match &gargs[1] {
      Expr::List(e) => e,
      _ => return Ok(unevaluated()),
    },
    _ => return Ok(unevaluated()),
  };
  // The arcs of a digraph follow one another where one ends in the start of
  // the next.
  if let Some((_, pairs)) = parse_graph_pairs(&args[0])
    && !pairs.is_empty()
    && pairs.iter().all(|&(_, _, directed)| directed)
  {
    let number = |i: usize| Expr::Integer(i as i128 + 1);
    let mut edges = Vec::new();
    for (i, first) in pairs.iter().enumerate() {
      for (j, second) in pairs.iter().enumerate() {
        if i != j && first.1 == second.0 {
          edges.push(call("DirectedEdge", vec![number(i), number(j)]));
        }
      }
    }
    let vertices: Vec<Expr> = (0..pairs.len()).map(number).collect();
    return Ok(call(
      "Graph",
      vec![Expr::List(vertices.into()), Expr::List(edges.into())],
    ));
  }
  let mut endpoints: Vec<(String, String)> = Vec::new();
  for e in edge_exprs {
    if let Expr::FunctionCall {
      name: ename,
      args: eargs,
    } = e
      && ename == "UndirectedEdge"
      && matches!(eargs.len(), 2 | 3)
    {
      endpoints.push((expr_to_string(&eargs[0]), expr_to_string(&eargs[1])));
    } else {
      return Ok(unevaluated());
    }
  }
  let m = endpoints.len();
  let vertices: Vec<Expr> = (1..=m).map(|i| Expr::Integer(i as i128)).collect();
  let mut edges: Vec<Expr> = Vec::new();
  for i in 0..m {
    for j in (i + 1)..m {
      let (a1, b1) = &endpoints[i];
      let (a2, b2) = &endpoints[j];
      if a1 == a2 || a1 == b2 || b1 == a2 || b1 == b2 {
        edges.push(call(
          "UndirectedEdge",
          vec![
            Expr::Integer((i + 1) as i128),
            Expr::Integer((j + 1) as i128),
          ],
        ));
      }
    }
  }
  Ok(call(
    "Graph",
    vec![Expr::List(vertices.into()), Expr::List(edges.into())],
  ))
}

// ---------------------------------------------------------------------------
// NeighborhoodGraph[g, v], NeighborhoodGraph[g, {v1, ...}, r] — the induced
// subgraph on the vertices within distance r (default 1) of the centers.
// Matches wolframscript's generator-graph conventions:
// - single center: center first, remaining vertices in vertex-list order;
//   multiple centers: the centers (given order), then each center's
//   BFS layers in vertex-list order, deduplicated
// - edges: each center's incident edges first (center endpoint first,
//   other endpoints ascending), then the remaining edges in canonical
//   ascending order
// - unknown centers are ignored; radius 0 keeps only the centers
// wolframscript's edge order when the neighborhood covers the whole graph
// (and for explicitly-constructed graphs) is an igraph traversal artifact
// that is not replicated.
pub fn neighborhood_graph_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let unevaluated = || unevaluated("NeighborhoodGraph", args);
  let (vertices, edge_exprs) = match &args[0] {
    Expr::FunctionCall {
      name: gname,
      args: gargs,
    } if gname == "Graph" && gargs.len() >= 2 => match (&gargs[0], &gargs[1]) {
      (Expr::List(v), Expr::List(e)) => (v, e),
      _ => return Ok(unevaluated()),
    },
    _ => return Ok(unevaluated()),
  };
  let radius: i128 = if args.len() == 3 {
    match &args[2] {
      Expr::Integer(r) if *r >= 0 => *r,
      _ => return Ok(unevaluated()),
    }
  } else {
    1
  };
  let vkeys: Vec<String> = vertices.iter().map(expr_to_string).collect();
  let n = vkeys.len();
  let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
  // (tail, head, directed); a directed edge joins neighbors either way.
  let mut links: Vec<(usize, usize, bool)> = Vec::new();
  for e in edge_exprs {
    let Some((u, v, directed)) = edge_endpoints(e) else {
      return Ok(unevaluated());
    };
    let a = vkeys.iter().position(|k| *k == expr_to_string(&u));
    let b = vkeys.iter().position(|k| *k == expr_to_string(&v));
    match (a, b) {
      (Some(a), Some(b)) if a != b => {
        adj[a].push(b);
        adj[b].push(a);
        links.push((a, b, directed));
      }
      (Some(_), Some(_)) => {}
      _ => return Ok(unevaluated()),
    }
  }
  for nb in &mut adj {
    nb.sort_unstable();
    nb.dedup();
  }
  // Centers: a list or a single vertex; unknown centers are ignored
  let requested: Vec<Expr> = match &args[1] {
    Expr::List(items) => items.iter().cloned().collect(),
    single => vec![single.clone()],
  };
  let mut centers: Vec<usize> = Vec::new();
  for r in &requested {
    let key = expr_to_string(r);
    if let Some(i) = vkeys.iter().position(|k| *k == key)
      && !centers.contains(&i)
    {
      centers.push(i);
    }
  }
  // BFS from each center, building the kept vertex order: centers first,
  // then per-center layers in ascending vertex order
  let mut order: Vec<usize> = centers.clone();
  let mut kept = vec![false; n];
  for &c in &centers {
    kept[c] = true;
  }
  for &c in &centers {
    let mut frontier = vec![c];
    for _ in 0..radius {
      let mut next = Vec::new();
      for &u in &frontier {
        for &w in &adj[u] {
          if !kept[w] {
            kept[w] = true;
            next.push(w);
          }
        }
      }
      next.sort_unstable();
      order.extend(&next);
      frontier = next;
    }
  }
  // Single center: remaining vertices in vertex-list order
  if centers.len() == 1 {
    let mut rest: Vec<usize> = order[1..].to_vec();
    rest.sort_unstable();
    order.truncate(1);
    order.extend(rest);
  }

  // Edges: per-center incident edges first (by the other end), then the
  // rest sorted. An undirected edge is written from the center (or its
  // lower end); a directed one keeps its direction.
  let mut emitted: std::collections::BTreeSet<(usize, usize, bool)> =
    std::collections::BTreeSet::new();
  let mut edges: Vec<Expr> = Vec::new();
  let mut emit = |a: usize, b: usize, directed: bool, edges: &mut Vec<Expr>| {
    let key = if directed {
      (a, b, true)
    } else {
      (a.min(b), a.max(b), false)
    };
    if emitted.insert(key) {
      let head = if directed {
        "DirectedEdge"
      } else {
        "UndirectedEdge"
      };
      edges.push(call(head, vec![vertices[a].clone(), vertices[b].clone()]));
    }
  };
  // In a graph with directed edges, wolframscript goes through the kept
  // vertices in the graph's own order instead of the centers.
  let directed_graph = links.iter().any(|&(_, _, directed)| directed);
  let walk: Vec<usize> = if directed_graph {
    (0..n).filter(|&v| kept[v]).collect()
  } else {
    centers.clone()
  };
  for &c in &walk {
    let mut incident: Vec<(usize, usize, usize, bool)> = links
      .iter()
      .filter_map(|&(a, b, directed)| {
        let other = if a == c {
          b
        } else if b == c {
          a
        } else {
          return None;
        };
        if !kept[other] {
          return None;
        }
        Some(if directed {
          (other, a, b, true)
        } else {
          (other, c, other, false)
        })
      })
      .collect();
    incident.sort_by_key(|&(other, ..)| other);
    for (_, a, b, directed) in incident {
      emit(a, b, directed, &mut edges);
    }
  }
  let mut rest: Vec<(usize, usize, usize, usize, bool)> = links
    .iter()
    .filter(|&&(a, b, _)| kept[a] && kept[b])
    .map(|&(a, b, directed)| {
      let (lo, hi) = (a.min(b), a.max(b));
      if directed {
        (lo, hi, a, b, true)
      } else {
        (lo, hi, lo, hi, false)
      }
    })
    .collect();
  rest.sort_unstable();
  for (_, _, a, b, directed) in rest {
    emit(a, b, directed, &mut edges);
  }

  Ok(call(
    "Graph",
    vec![
      Expr::List(
        order
          .into_iter()
          .map(|i| vertices[i].clone())
          .collect::<Vec<_>>()
          .into(),
      ),
      Expr::List(edges.into()),
    ],
  ))
}

// ---------------------------------------------------------------------------
// Boolean graph predicates: HamiltonianGraphQ, BipartiteGraphQ,
// CompleteGraphQ, LoopFreeGraphQ, PathGraphQ, EmptyGraphQ, SimpleGraphQ.
// All return False for non-graph arguments (matching wolframscript).
// Note: wolframscript's LoopFreeGraphQ[CycleGraph[1]] is True even though
// the displayed edge list contains the self-loop 1<->1 (a provenance quirk
// of its internal representation); Woxi's literal graph gives False there.

/// Parse a Graph expression into (vertex count, edge index pairs including
/// duplicates and self-loops). Returns None for non-graphs.
pub(crate) fn parse_graph_pairs(
  expr: &Expr,
) -> Option<(usize, Vec<(usize, usize, bool)>)> {
  let (vertices, edge_exprs) = match expr {
    Expr::FunctionCall {
      name: gname,
      args: gargs,
    } if gname == "Graph" && gargs.len() >= 2 => match (&gargs[0], &gargs[1]) {
      (Expr::List(v), Expr::List(e)) => (v, e),
      _ => return None,
    },
    _ => return None,
  };
  let vkeys: Vec<String> = vertices.iter().map(expr_to_string).collect();
  let mut pairs = Vec::with_capacity(edge_exprs.len());
  for e in edge_exprs {
    // (`Graph[{}, {, }]` has no edges.)
    if vertices.is_empty() && matches!(e, Expr::Identifier(n) if n == "Null") {
      continue;
    }
    // Directed and undirected edges both count; the flag records which, so
    // `1 -> 2` and `2 -> 1` are two edges while `1 <-> 2` and `2 <-> 1` are one.
    if let Expr::FunctionCall {
      name: ename,
      args: eargs,
    } = fc_unwrap_edge(e)
      && (ename == "UndirectedEdge" || ename == "DirectedEdge")
      && matches!(eargs.len(), 2 | 3)
    {
      let a = vkeys.iter().position(|k| *k == expr_to_string(&eargs[0]))?;
      let b = vkeys.iter().position(|k| *k == expr_to_string(&eargs[1]))?;
      pairs.push((a, b, ename == "DirectedEdge"));
    } else {
      return None;
    }
  }
  Some((vkeys.len(), pairs))
}

/// Like [`parse_graph_pairs`] but only for graphs whose every edge is
/// undirected. The metrics that have a separate directed definition rely on
/// this rejecting a digraph so they can route to it.
fn parse_undirected_graph_pairs(
  expr: &Expr,
) -> Option<(usize, Vec<(usize, usize, bool)>)> {
  let (n, pairs) = parse_graph_pairs(expr)?;
  pairs.iter().all(|&(_, _, d)| !d).then_some((n, pairs))
}

pub fn graph_predicate_ast(
  name: &str,
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  let Some((n, pairs)) = parse_graph_pairs(&args[0]) else {
    return Ok(bool_expr(false));
  };
  let has_loop = pairs.iter().any(|&(a, b, _)| a == b);
  let all_directed = !pairs.is_empty() && pairs.iter().all(|&(_, _, d)| d);
  // Multi-edge detection keeps the direction: a directed edge is identified by
  // its ordered endpoints, an undirected one by the unordered pair.
  let mut edge_keys: Vec<(usize, usize, bool)> = pairs
    .iter()
    .filter(|&&(a, b, _)| a != b)
    .map(|&(a, b, d)| {
      if d {
        (a, b, d)
      } else {
        (a.min(b), a.max(b), d)
      }
    })
    .collect();
  edge_keys.sort_unstable();
  let multi = {
    let mut s = edge_keys.clone();
    s.dedup();
    s.len() != edge_keys.len()
  };
  // The underlying simple undirected graph, for the connectivity-flavored
  // predicates.
  let mut simple_pairs: Vec<(usize, usize)> = pairs
    .iter()
    .filter(|&&(a, b, _)| a != b)
    .map(|&(a, b, _)| (a.min(b), a.max(b)))
    .collect();
  simple_pairs.sort_unstable();
  simple_pairs.dedup();
  edge_keys.dedup();
  let adj = |s: &[(usize, usize)]| {
    let mut a: Vec<Vec<usize>> = vec![Vec::new(); n];
    for &(x, y) in s {
      a[x].push(y);
      a[y].push(x);
    }
    a
  };

  let result = match name {
    "EmptyGraphQ" => pairs.is_empty(),
    "LoopFreeGraphQ" => !has_loop,
    "SimpleGraphQ" => !has_loop && !multi,
    "CompleteGraphQ" => {
      // Every pair adjacent exactly once, no loops (wolframscript:
      // a doubled-edge K2 is not complete). A directed graph needs both
      // arcs of every pair.
      if all_directed {
        !has_loop && !multi && edge_keys.len() == n * n.saturating_sub(1)
      } else {
        !has_loop && !multi && simple_pairs.len() == n * n.saturating_sub(1) / 2
      }
    }
    "PathGraphQ" => {
      // A simple connected graph with all degrees <= 2 — wolframscript
      // counts cycles as path graphs. The null graph is not a path.
      if n == 0 || has_loop || multi {
        false
      } else if n == 1 {
        pairs.is_empty()
      } else if all_directed {
        // A directed path (or directed cycle): every vertex has at most one
        // arc in and one out, and the underlying graph is connected.
        let mut indeg = vec![0usize; n];
        let mut outdeg = vec![0usize; n];
        for &(a, b, _) in &edge_keys {
          outdeg[a] += 1;
          indeg[b] += 1;
        }
        (0..n).all(|v| indeg[v] <= 1 && outdeg[v] <= 1)
          && connected_from(&adj(&simple_pairs), 0) == n
      } else {
        let a = adj(&simple_pairs);
        (0..n).all(|v| a[v].len() <= 2) && connected_from(&a, 0) == n
      }
    }
    "BipartiteGraphQ" => {
      // 2-colorable (loops make it odd-cyclic)
      if has_loop {
        false
      } else {
        let a = adj(&simple_pairs);
        let mut color = vec![-1i8; n];
        let mut ok = true;
        'outer: for start in 0..n {
          if color[start] != -1 {
            continue;
          }
          color[start] = 0;
          let mut queue = std::collections::VecDeque::from([start]);
          while let Some(u) = queue.pop_front() {
            for &w in &a[u] {
              if color[w] == -1 {
                color[w] = 1 - color[u];
                queue.push_back(w);
              } else if color[w] == color[u] {
                ok = false;
                break 'outer;
              }
            }
          }
        }
        ok
      }
    }
    "HamiltonianGraphQ" => {
      // wolframscript: K1 (even with a self-loop) and the doubled-edge
      // 2-cycle count as Hamiltonian; the null graph does not
      if n == 0 {
        false
      } else if n == 1 {
        true
      } else if n == 2 {
        // Needs two parallel edges to form the 2-cycle
        pairs.iter().filter(|&&(a, b, _)| a != b).count() >= 2
      } else {
        let a = adj(&simple_pairs);
        if a.iter().any(|nb| nb.len() < 2) || connected_from(&a, 0) != n {
          false
        } else {
          let mut visited = vec![false; n];
          visited[0] = true;
          hamiltonian_dfs(&a, 0, 1, &mut visited)
        }
      }
    }
    _ => false,
  };
  let _ = args;
  Ok(bool_expr(result))
}

/// Number of vertices reachable from `start`.
fn connected_from(adj: &[Vec<usize>], start: usize) -> usize {
  let n = adj.len();
  let mut seen = vec![false; n];
  seen[start] = true;
  let mut queue = std::collections::VecDeque::from([start]);
  let mut count = 1;
  while let Some(u) = queue.pop_front() {
    for &w in &adj[u] {
      if !seen[w] {
        seen[w] = true;
        count += 1;
        queue.push_back(w);
      }
    }
  }
  count
}

fn hamiltonian_dfs(
  adj: &[Vec<usize>],
  current: usize,
  depth: usize,
  visited: &mut [bool],
) -> bool {
  let n = adj.len();
  if depth == n {
    return adj[current].contains(&0);
  }
  for &w in &adj[current] {
    if !visited[w] {
      visited[w] = true;
      if hamiltonian_dfs(adj, w, depth + 1, visited) {
        return true;
      }
      visited[w] = false;
    }
  }
  false
}

// ---------------------------------------------------------------------------
// PlanarGraphQ — planarity testing via the Demoucron-Malgrange-Pertuiset
// (DMP) face-embedding algorithm, run per biconnected component.
// Self-loops, parallel edges, bridges, and components with < 5 vertices
// never affect planarity.

/// Biconnected components (as edge lists) of a simple graph.
fn biconnected_components(
  n: usize,
  adj: &[Vec<usize>],
) -> Vec<Vec<(usize, usize)>> {
  let mut comps = Vec::new();
  let mut disc = vec![0usize; n];
  let mut low = vec![0usize; n];
  let mut timer = 1usize;
  let mut edge_stack: Vec<(usize, usize)> = Vec::new();
  for start in 0..n {
    if disc[start] != 0 {
      continue;
    }
    let mut stack: Vec<(usize, usize, usize)> = vec![(start, usize::MAX, 0)];
    disc[start] = timer;
    low[start] = timer;
    timer += 1;
    while let Some(&mut (u, parent, ref mut i)) = stack.last_mut() {
      if *i < adj[u].len() {
        let w = adj[u][*i];
        *i += 1;
        if disc[w] == 0 {
          edge_stack.push((u, w));
          disc[w] = timer;
          low[w] = timer;
          timer += 1;
          stack.push((w, u, 0));
        } else if w != parent && disc[w] < disc[u] {
          edge_stack.push((u, w));
          low[u] = low[u].min(disc[w]);
        }
      } else {
        stack.pop();
        if let Some(&mut (p, _, _)) = stack.last_mut() {
          low[p] = low[p].min(low[u]);
          if low[u] >= disc[p] {
            let mut comp = Vec::new();
            while let Some(&(a, b)) = edge_stack.last() {
              comp.push((a, b));
              edge_stack.pop();
              if a == p && b == u {
                break;
              }
            }
            if !comp.is_empty() {
              comps.push(comp);
            }
          }
        }
      }
    }
  }
  comps
}

/// DMP planarity test for one biconnected component given as an edge list.
fn dmp_planar(edges: &[(usize, usize)]) -> bool {
  let mut verts: Vec<usize> = edges.iter().flat_map(|&(a, b)| [a, b]).collect();
  verts.sort_unstable();
  verts.dedup();
  let k = verts.len();
  // Fewer than 5 vertices, or too few edges to contain K5/K3,3
  if k < 5 || edges.len() < 9 {
    return true;
  }
  dmp_faces(edges).is_some()
}

/// The faces of a planar embedding of the biconnected simple graph with
/// `edges`, each as its cycle of vertices, found by the
/// Demoucron-Malgrange-Pertuiset algorithm; `None` when the graph is not
/// planar. A graph without a cycle has no faces.
fn dmp_faces(edges: &[(usize, usize)]) -> Option<Vec<Vec<usize>>> {
  let mut verts: Vec<usize> = edges.iter().flat_map(|&(a, b)| [a, b]).collect();
  verts.sort_unstable();
  verts.dedup();
  let k = verts.len();
  if k >= 3 && edges.len() > 3 * k - 6 {
    return None;
  }
  let index = |v: usize| verts.binary_search(&v).unwrap();
  let es: Vec<(usize, usize)> =
    edges.iter().map(|&(a, b)| (index(a), index(b))).collect();
  let mut adj: Vec<Vec<usize>> = vec![Vec::new(); k];
  for &(a, b) in &es {
    adj[a].push(b);
    adj[b].push(a);
  }

  // Initial cycle via an iterative DFS back edge
  let mut parent = vec![usize::MAX; k];
  let mut state = vec![0u8; k];
  let mut dfs_stack = vec![(0usize, 0usize)];
  state[0] = 1;
  let mut back_edge: Option<(usize, usize)> = None;
  while let Some(&mut (u, ref mut i)) = dfs_stack.last_mut() {
    if *i < adj[u].len() {
      let w = adj[u][*i];
      *i += 1;
      if state[w] == 0 {
        state[w] = 1;
        parent[w] = u;
        dfs_stack.push((w, 0));
      } else if state[w] == 1 && w != parent[u] {
        back_edge = Some((u, w));
        break;
      }
    } else {
      state[u] = 2;
      dfs_stack.pop();
    }
  }
  let Some((mut cu, cw)) = back_edge else {
    return Some(Vec::new());
  };
  let mut cycle = vec![cu];
  while cu != cw {
    cu = parent[cu];
    cycle.push(cu);
  }

  let mut in_h = vec![false; k];
  let mut h_edges: std::collections::BTreeSet<(usize, usize)> =
    std::collections::BTreeSet::default();
  for &v in &cycle {
    in_h[v] = true;
  }
  let clen = cycle.len();
  for i in 0..clen {
    let (a, b) = (cycle[i], cycle[(i + 1) % clen]);
    h_edges.insert((a.min(b), a.max(b)));
  }
  // The initial cycle bounds two faces
  let mut faces: Vec<Vec<usize>> = vec![cycle.clone(), cycle];

  while h_edges.len() < es.len() {
    // Fragments relative to H: chords between H-vertices, and connected
    // components of G - V(H) together with their attachment edges.
    // Each fragment carries one embeddable path between two attachments.
    let mut fragments: Vec<(Vec<usize>, Vec<usize>)> = Vec::new();
    for &(a, b) in &es {
      if in_h[a] && in_h[b] && !h_edges.contains(&(a.min(b), a.max(b))) {
        fragments.push((vec![a.min(b), a.max(b)], vec![a, b]));
      }
    }
    let mut comp_id = vec![usize::MAX; k];
    let mut n_comps = 0usize;
    for v in 0..k {
      if in_h[v] || comp_id[v] != usize::MAX {
        continue;
      }
      comp_id[v] = n_comps;
      let mut queue = std::collections::VecDeque::from([v]);
      while let Some(u) = queue.pop_front() {
        for &w in &adj[u] {
          if !in_h[w] && comp_id[w] == usize::MAX {
            comp_id[w] = n_comps;
            queue.push_back(w);
          }
        }
      }
      n_comps += 1;
    }
    for c in 0..n_comps {
      let members: Vec<usize> = (0..k).filter(|&v| comp_id[v] == c).collect();
      let mut attachments: Vec<usize> = members
        .iter()
        .flat_map(|&u| adj[u].iter().copied().filter(|&w| in_h[w]))
        .collect();
      attachments.sort_unstable();
      attachments.dedup();
      // In a biconnected graph every fragment has >= 2 attachments.
      let a0 = attachments[0];
      let a1 = attachments[1];
      // BFS through the component from a neighbor of a0 to a neighbor of a1
      let mut prev = vec![usize::MAX; k];
      let mut queue = std::collections::VecDeque::new();
      for &u in &members {
        if adj[u].contains(&a0) {
          prev[u] = a0;
          queue.push_back(u);
        }
      }
      let mut endpoint = usize::MAX;
      while let Some(u) = queue.pop_front() {
        if adj[u].contains(&a1) {
          endpoint = u;
          break;
        }
        for &w in &adj[u] {
          if !in_h[w] && comp_id[w] == c && prev[w] == usize::MAX {
            prev[w] = u;
            queue.push_back(w);
          }
        }
      }
      if endpoint == usize::MAX {
        // a0's and a1's component neighborhoods did not connect — should
        // not happen inside one component, but bail out conservatively
        return None;
      }
      let mut path = vec![a1];
      let mut cur = endpoint;
      while cur != a0 {
        path.push(cur);
        cur = prev[cur];
      }
      path.push(a0);
      fragments.push((attachments, path));
    }

    // Admissible faces per fragment; embed the most constrained fragment
    let mut best: Option<(usize, usize, usize)> = None; // (count, frag, face)
    for (fi, (attachments, _)) in fragments.iter().enumerate() {
      let mut count = 0usize;
      let mut first_face = usize::MAX;
      for (fj, f) in faces.iter().enumerate() {
        if attachments.iter().all(|a| f.contains(a)) {
          count += 1;
          if first_face == usize::MAX {
            first_face = fj;
          }
        }
      }
      if count == 0 {
        return None;
      }
      if best.is_none_or(|(c, _, _)| count < c) {
        best = Some((count, fi, first_face));
      }
    }
    let Some((_, fi, face_idx)) = best else {
      break;
    };
    let path = fragments[fi].1.clone();

    // Add the path to H
    for w in path.windows(2) {
      h_edges.insert((w[0].min(w[1]), w[0].max(w[1])));
    }
    for &v in &path {
      in_h[v] = true;
    }
    // Split the face along the path
    let face = faces.swap_remove(face_idx);
    let pa = path[0];
    let pb = *path.last().unwrap();
    let ia = face.iter().position(|&v| v == pa).unwrap();
    let ib = face.iter().position(|&v| v == pb).unwrap();
    let len = face.len();
    let interior: Vec<usize> = path[1..path.len() - 1].to_vec();
    // Arc from pa forward to pb, plus the path interior walking back
    let mut f1 = Vec::new();
    let mut t = ia;
    loop {
      f1.push(face[t]);
      if t == ib {
        break;
      }
      t = (t + 1) % len;
    }
    f1.extend(interior.iter().rev().copied());
    // Arc from pb forward to pa, plus the path interior walking forward
    let mut f2 = Vec::new();
    let mut t = ib;
    loop {
      f2.push(face[t]);
      if t == ia {
        break;
      }
      t = (t + 1) % len;
    }
    f2.extend(interior.iter().copied());
    faces.push(f1);
    faces.push(f2);
  }
  Some(
    faces
      .into_iter()
      .map(|f| f.into_iter().map(|v| verts[v]).collect())
      .collect(),
  )
}

/// Vertex positions for `GraphLayout -> "PlanarEmbedding"`: a straight-line
/// drawing of the planar graph on vertices `0..n` with `edges` in which no
/// two edges cross. The largest face of a planar embedding becomes the
/// outer face, its vertices on a regular polygon, and every other vertex
/// sits at the barycenter of its neighbors (Tutte's embedding). An extra
/// point inside every other face, joined to the face's corners, keeps
/// graphs that are only biconnected (rather than 3-connected) from folding
/// onto themselves; those points are not part of the result. `None` for a
/// graph that is not planar, not biconnected, or too small to need it.
pub fn planar_layout(
  n: usize,
  edges: &[(usize, usize)],
) -> Option<Vec<(f64, f64)>> {
  let mut simple: Vec<(usize, usize)> = edges
    .iter()
    .filter(|&&(a, b)| a != b)
    .map(|&(a, b)| (a.min(b), a.max(b)))
    .collect();
  simple.sort_unstable();
  simple.dedup();
  if n < 3 || simple.is_empty() {
    return None;
  }
  let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
  for &(a, b) in &simple {
    adj[a].push(b);
    adj[b].push(a);
  }
  // One biconnected component spanning every vertex
  if adj.iter().any(Vec::is_empty) || biconnected_components(n, &adj).len() != 1
  {
    return None;
  }
  let faces = dmp_faces(&simple)?;
  let outer = faces.iter().max_by_key(|f| f.len())?.clone();

  // Fixed outer polygon, starting at the top and going counterclockwise
  let mut pos = vec![(0.0_f64, 0.0_f64); n];
  let mut fixed = vec![false; n];
  let m = outer.len();
  for (i, &v) in outer.iter().enumerate() {
    let angle = std::f64::consts::FRAC_PI_2
      + 2.0 * std::f64::consts::PI * i as f64 / m as f64;
    pos[v] = (angle.cos(), angle.sin());
    fixed[v] = true;
  }

  // Neighbors in the drawing graph: the edges plus one center point per
  // inner face (indices n, n + 1, …) joined to that face's corners
  let mut nbrs = adj.clone();
  let mut skipped_outer = false;
  for face in &faces {
    if !skipped_outer && face == &outer {
      skipped_outer = true;
      continue;
    }
    if face.len() <= 3 {
      continue;
    }
    let center = nbrs.len();
    nbrs.push(face.clone());
    for &v in face {
      nbrs[v].push(center);
    }
  }
  let total = nbrs.len();
  pos.resize(total, (0.0, 0.0));
  fixed.resize(total, false);

  // Solve the barycentric system for the free points:
  // deg(v) p_v - sum of free neighbors p_u = sum of fixed neighbors p_u
  let free: Vec<usize> = (0..total).filter(|&v| !fixed[v]).collect();
  if !free.is_empty() {
    let mut index = vec![usize::MAX; total];
    for (i, &v) in free.iter().enumerate() {
      index[v] = i;
    }
    let k = free.len();
    let mut a = vec![vec![0.0_f64; k]; k];
    let mut bx = vec![0.0_f64; k];
    let mut by = vec![0.0_f64; k];
    for (i, &v) in free.iter().enumerate() {
      a[i][i] = nbrs[v].len() as f64;
      for &u in &nbrs[v] {
        if fixed[u] {
          bx[i] += pos[u].0;
          by[i] += pos[u].1;
        } else {
          a[i][index[u]] -= 1.0;
        }
      }
    }
    // Gaussian elimination with partial pivoting (the matrix is a
    // nonsingular weighted Laplacian block)
    for col in 0..k {
      let pivot = (col..k)
        .max_by(|&r1, &r2| a[r1][col].abs().total_cmp(&a[r2][col].abs()))?;
      if a[pivot][col].abs() < 1e-12 {
        return None;
      }
      a.swap(col, pivot);
      bx.swap(col, pivot);
      by.swap(col, pivot);
      for row in col + 1..k {
        let factor = a[row][col] / a[col][col];
        if factor == 0.0 {
          continue;
        }
        for c in col..k {
          a[row][c] -= factor * a[col][c];
        }
        bx[row] -= factor * bx[col];
        by[row] -= factor * by[col];
      }
    }
    for row in (0..k).rev() {
      let (mut sx, mut sy) = (bx[row], by[row]);
      for c in row + 1..k {
        sx -= a[row][c] * bx[c];
        sy -= a[row][c] * by[c];
      }
      bx[row] = sx / a[row][row];
      by[row] = sy / a[row][row];
    }
    for (i, &v) in free.iter().enumerate() {
      pos[v] = (bx[i], by[i]);
    }
  }
  pos.truncate(n);
  Some(pos)
}

/// `GraphEmbedding[g]` for a graph laid out with `GraphLayout ->
/// "PlanarEmbedding"`, or `GraphEmbedding[g, "PlanarEmbedding"]`: the
/// [`planar_layout`] coordinates, in vertex order. `None` when neither asks
/// for it or the graph cannot be drawn that way.
pub fn planar_graph_embedding(args: &[Expr]) -> Option<Expr> {
  let Expr::FunctionCall { name, args: gargs } = args.first()? else {
    return None;
  };
  if name != "Graph" {
    return None;
  }
  let asked = match args.get(1) {
    Some(method) => layout_is_planar(method),
    None => gargs.iter().skip(2).any(|opt| {
      crate::evaluator::dispatch::list_operations::as_rule(opt).is_some_and(
        |(p, v)| {
          matches!(p, Expr::Identifier(n) if n == "GraphLayout")
            && layout_is_planar(v)
        },
      )
    }),
  };
  if !asked {
    return None;
  }
  let (n, pairs) = parse_graph_pairs(&args[0])?;
  let pairs: Vec<(usize, usize)> =
    pairs.into_iter().map(|(a, b, _)| (a, b)).collect();
  let pts = planar_layout(n, &pairs)?;
  Some(Expr::List(
    pts
      .into_iter()
      .map(|(x, y)| {
        Expr::List(
          vec![Expr::Real(snap_coord(x)), Expr::Real(snap_coord(y))].into(),
        )
      })
      .collect(),
  ))
}

/// PlanarGraphQ[g]
pub fn planar_graph_q_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let Some((n, pairs)) = parse_graph_pairs(&args[0]) else {
    return Ok(bool_expr(false));
  };
  // Reduce to the underlying simple graph
  let mut simple: Vec<(usize, usize)> = pairs
    .iter()
    .filter(|&&(a, b, _)| a != b)
    .map(|&(a, b, _)| (a.min(b), a.max(b)))
    .collect();
  simple.sort_unstable();
  simple.dedup();
  let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
  for &(a, b) in &simple {
    adj[a].push(b);
    adj[b].push(a);
  }
  let planar = biconnected_components(n, &adj)
    .iter()
    .all(|comp| dmp_planar(comp));
  Ok(bool_expr(planar))
}

// ---------------------------------------------------------------------------
// Graph metrics: GlobalClusteringCoefficient, MeanClusteringCoefficient,
// GraphDensity, MeanGraphDistance. All exact rationals (or Infinity for
// the mean distance of a disconnected graph); non-graphs and graphs with
// fewer than two vertices (where the formulas degenerate) stay unevaluated.

fn make_rational(num: i128, den: i128) -> Expr {
  call("Rational", vec![Expr::Integer(num), Expr::Integer(den)])
}

/// GraphDensity for a graph containing directed edges: the fraction of the
/// n(n-1) possible ordered vertex pairs that are edges (distinct edges, no
/// self-loops). Returns `None` unless every edge is directed and the graph has
/// at least two vertices.
fn directed_graph_density(expr: &Expr) -> Option<Expr> {
  let (n, arcs) = directed_arcs(expr)?;
  if n <= 1 {
    return None;
  }
  let possible = (n as i128) * (n as i128 - 1);
  crate::evaluator::evaluate_expr_to_expr(&make_rational(
    arcs.len() as i128,
    possible,
  ))
  .ok()
}

/// The vertex count of a graph whose every edge is directed and its arcs as
/// sorted, distinct index pairs without self-loops. `None` for other graphs
/// and for one without edges.
fn directed_arcs(
  expr: &Expr,
) -> Option<(usize, std::collections::BTreeSet<(usize, usize)>)> {
  let (n, pairs) = parse_graph_pairs(expr)?;
  if pairs.is_empty() || !pairs.iter().all(|&(_, _, directed)| directed) {
    return None;
  }
  let arcs = pairs.iter().filter(|p| p.0 != p.1).map(|p| (p.0, p.1));
  Some((n, arcs.collect()))
}

/// The digraph on the vertices of `graph` with the given arcs.
fn digraph_on(
  graph: &Expr,
  arcs: impl IntoIterator<Item = (usize, usize)>,
) -> Option<Expr> {
  let (vertices, _, _) = graph_parts(graph)?;
  let edges: Vec<Expr> = arcs
    .into_iter()
    .map(|(a, b)| {
      call(
        "DirectedEdge",
        vec![vertices[a].clone(), vertices[b].clone()],
      )
    })
    .collect();
  Some(call(
    "Graph",
    vec![Expr::List(vertices.into()), Expr::List(edges.into())],
  ))
}

/// GraphComplement of a digraph: the arcs it lacks, each direction on its
/// own.
pub fn directed_graph_complement(graph: &Expr) -> Option<Expr> {
  let (n, arcs) = directed_arcs(graph)?;
  let missing = (0..n)
    .flat_map(|a| (0..n).map(move |b| (a, b)))
    .filter(|arc| arc.0 != arc.1 && !arcs.contains(arc));
  digraph_on(graph, missing)
}

/// GraphPower of a digraph: an arc to every other vertex that at most `k`
/// arcs lead to.
pub fn directed_graph_power(graph: &Expr, k: i128) -> Option<Expr> {
  let (n, arcs) = directed_arcs(graph)?;
  let mut successors = vec![Vec::new(); n];
  for &(a, b) in &arcs {
    successors[a].push(b);
  }
  let mut power = std::collections::BTreeSet::new();
  for start in 0..n {
    let mut seen = vec![false; n];
    seen[start] = true;
    let mut layer = vec![start];
    let mut steps = 0;
    while !layer.is_empty() && steps < k {
      steps += 1;
      let mut next = Vec::new();
      for &v in &layer {
        for &w in &successors[v] {
          if !std::mem::replace(&mut seen[w], true) {
            power.insert((start, w));
            next.push(w);
          }
        }
      }
      layer = next;
    }
  }
  digraph_on(graph, power)
}

/// An edge as the graph set operations compare it: its two directions
/// differ, and so do a directed and an undirected edge, while the ends of an
/// undirected one have no order.
pub fn edge_identity(edge: &Expr) -> Option<(bool, String, String)> {
  let Expr::FunctionCall { name, args } = edge else {
    return None;
  };
  let [a, b] = &args[..] else {
    return None;
  };
  let (a, b) = (expr_to_string(a), expr_to_string(b));
  Some(if name == "DirectedEdge" {
    (true, a, b)
  } else if a <= b {
    (false, a, b)
  } else {
    (false, b, a)
  })
}

/// The graph set operations list the edges in canonical order as soon as
/// one of them is directed.
pub fn order_mixed_edges(edges: &mut [Expr]) {
  let directed = |e: &Expr| matches!(e, Expr::FunctionCall { name, .. } if name == "DirectedEdge");
  if edges.iter().any(directed) {
    crate::functions::list_helpers_ast::stable_sort_by(
      edges,
      crate::functions::list_helpers_ast::canonical_cmp,
    );
  }
}

/// GlobalClusteringCoefficient for a graph containing directed edges: the
/// directed transitivity trace(A^3) / sum_{i != k} (A^2)[i][k] -- the fraction
/// of directed length-2 paths i->j->k (distinct endpoints) that are closed by
/// an edge k->i. Directed edges point one way; undirected edges both ways.
/// Returns `None` for anything that is not such a graph.
fn directed_global_clustering(expr: &Expr) -> Option<Expr> {
  let (vertices, edge_exprs) = match expr {
    Expr::FunctionCall { name, args } if name == "Graph" && args.len() >= 2 => {
      match (&args[0], &args[1]) {
        (Expr::List(v), Expr::List(e)) => (v, e),
        _ => return None,
      }
    }
    _ => return None,
  };
  let n = vertices.len();
  if n == 0 {
    return None;
  }
  let index: std::collections::HashMap<String, usize> = vertices
    .iter()
    .enumerate()
    .map(|(i, v)| (expr_to_string(v), i))
    .collect();
  // Simple 0/1 directed adjacency, self-loops excluded.
  let mut a = vec![vec![0i128; n]; n];
  for e in edge_exprs {
    let Expr::FunctionCall { name, args } = e else {
      return None;
    };
    if args.len() != 2 {
      return None;
    }
    let (Some(&u), Some(&v)) = (
      index.get(&expr_to_string(&args[0])),
      index.get(&expr_to_string(&args[1])),
    ) else {
      return None;
    };
    match name.as_str() {
      "DirectedEdge" => {
        if u != v {
          a[u][v] = 1;
        }
      }
      "UndirectedEdge" => {
        if u != v {
          a[u][v] = 1;
          a[v][u] = 1;
        }
      }
      _ => return None,
    }
  }
  let matmul = |x: &[Vec<i128>], y: &[Vec<i128>]| -> Vec<Vec<i128>> {
    let mut r = vec![vec![0i128; n]; n];
    for i in 0..n {
      for k in 0..n {
        if x[i][k] != 0 {
          for j in 0..n {
            r[i][j] += x[i][k] * y[k][j];
          }
        }
      }
    }
    r
  };
  let a2 = matmul(&a, &a);
  let a3 = matmul(&a2, &a);
  let num: i128 = (0..n).map(|i| a3[i][i]).sum();
  let den: i128 = (0..n)
    .flat_map(|i| (0..n).map(move |k| (i, k)))
    .filter(|(i, k)| i != k)
    .map(|(i, k)| a2[i][k])
    .sum();
  if den == 0 {
    return Some(Expr::Integer(0));
  }
  Some(
    crate::evaluator::evaluate_expr_to_expr(&make_rational(num, den))
      .unwrap_or(Expr::Integer(0)),
  )
}

/// Directed local clustering coefficient per vertex, as (closed, total) pairs.
/// For vertex v, `total` counts the in->v->out paths (i, k) with distinct
/// endpoints i != k and `closed` those additionally closed by an arc k -> i (a
/// directed 3-cycle). Undirected edges count both ways. Returns `None` unless
/// the graph contains a directed edge.
pub fn directed_local_clustering(expr: &Expr) -> Option<Vec<(i128, i128)>> {
  let (vertices, edge_exprs) = match expr {
    Expr::FunctionCall { name, args } if name == "Graph" && args.len() >= 2 => {
      match (&args[0], &args[1]) {
        (Expr::List(v), Expr::List(e)) => (v, e),
        _ => return None,
      }
    }
    _ => return None,
  };
  let n = vertices.len();
  let index: std::collections::HashMap<String, usize> = vertices
    .iter()
    .enumerate()
    .map(|(i, v)| (expr_to_string(v), i))
    .collect();
  let mut in_nbrs: Vec<std::collections::HashSet<usize>> =
    vec![std::collections::HashSet::new(); n];
  let mut out_nbrs: Vec<std::collections::HashSet<usize>> =
    vec![std::collections::HashSet::new(); n];
  let mut arcs: std::collections::HashSet<(usize, usize)> =
    std::collections::HashSet::new();
  let mut directed = false;
  for e in edge_exprs {
    let Expr::FunctionCall { name, args } = e else {
      return None;
    };
    if args.len() != 2 {
      return None;
    }
    let (Some(a), Some(b)) = (
      index.get(&expr_to_string(&args[0])).copied(),
      index.get(&expr_to_string(&args[1])).copied(),
    ) else {
      return None;
    };
    let dirs: &[(usize, usize)] = match name.as_str() {
      "DirectedEdge" => {
        directed = true;
        &[(a, b)]
      }
      "UndirectedEdge" => &[(a, b), (b, a)],
      _ => return None,
    };
    for &(x, y) in dirs {
      if x != y {
        out_nbrs[x].insert(y);
        in_nbrs[y].insert(x);
        arcs.insert((x, y));
      }
    }
  }
  if !directed {
    return None;
  }
  Some(
    (0..n)
      .map(|v| {
        let mut total = 0i128;
        let mut closed = 0i128;
        for &i in &in_nbrs[v] {
          for &k in &out_nbrs[v] {
            if i != k {
              total += 1;
              if arcs.contains(&(k, i)) {
                closed += 1;
              }
            }
          }
        }
        (closed, total)
      })
      .collect(),
  )
}

/// MeanDegreeConnectivity for a graph containing directed edges: for each
/// degree k = 0, 1, 2, ..., the mean over vertices of (total, in+out) degree k
/// of the average degree of their neighbors. Every edge contributes one to
/// each endpoint's degree and makes the endpoints neighbors (in or out alike).
/// Returns `None` for anything that is not such a graph.
fn directed_mean_degree_connectivity(expr: &Expr) -> Option<Expr> {
  let (vertices, edge_exprs) = match expr {
    Expr::FunctionCall { name, args } if name == "Graph" && args.len() >= 2 => {
      match (&args[0], &args[1]) {
        (Expr::List(v), Expr::List(e)) => (v, e),
        _ => return None,
      }
    }
    _ => return None,
  };
  let n = vertices.len();
  if n == 0 {
    return None;
  }
  let index: std::collections::HashMap<String, usize> = vertices
    .iter()
    .enumerate()
    .map(|(i, v)| (expr_to_string(v), i))
    .collect();
  let mut deg = vec![0i128; n];
  let mut nbr_of: Vec<Vec<usize>> = vec![Vec::new(); n];
  for e in edge_exprs {
    let Expr::FunctionCall { name, args } = e else {
      return None;
    };
    if (name != "DirectedEdge" && name != "UndirectedEdge") || args.len() != 2 {
      return None;
    }
    let (Some(a), Some(b)) = (
      index.get(&expr_to_string(&args[0])).copied(),
      index.get(&expr_to_string(&args[1])).copied(),
    ) else {
      return None;
    };
    deg[a] += 1;
    deg[b] += 1;
    nbr_of[a].push(b);
    nbr_of[b].push(a);
  }
  let maxdeg = deg.iter().copied().max().unwrap_or(0);
  // Sum of neighbor degrees for each vertex.
  let s: Vec<i128> = (0..n)
    .map(|v| nbr_of[v].iter().map(|&u| deg[u]).sum())
    .collect();
  let mut result = Vec::with_capacity((maxdeg + 1) as usize);
  for k in 0..=maxdeg {
    let verts: Vec<usize> = (0..n).filter(|&v| deg[v] == k).collect();
    if k == 0 || verts.is_empty() {
      result.push(Expr::Integer(0));
    } else {
      let sum_s: i128 = verts.iter().map(|&v| s[v]).sum();
      let count = verts.len() as i128;
      result.push(
        crate::evaluator::evaluate_expr_to_expr(&make_rational(
          sum_s,
          k * count,
        ))
        .unwrap_or(Expr::Integer(0)),
      );
    }
  }
  Some(Expr::List(result.into()))
}

pub fn graph_metric_ast(
  name: &str,
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  let unevaluated = || unevaluated(name, args);
  let Some((n, pairs)) = parse_undirected_graph_pairs(&args[0]) else {
    // Only undirected graphs take the shared path; the metrics with a
    // directed definition handle a digraph themselves.
    if name == "GraphDensity"
      && let Some(result) = directed_graph_density(&args[0])
    {
      return Ok(result);
    }
    if name == "GlobalClusteringCoefficient"
      && let Some(result) = directed_global_clustering(&args[0])
    {
      return Ok(result);
    }
    if name == "MeanDegreeConnectivity"
      && let Some(result) = directed_mean_degree_connectivity(&args[0])
    {
      return Ok(result);
    }
    if name == "MeanClusteringCoefficient"
      && let Some(local) = directed_local_clustering(&args[0])
      && !local.is_empty()
    {
      // Mean of the per-vertex directed local clustering coefficients.
      let terms: Vec<Expr> = local
        .iter()
        .map(|&(c, t)| {
          if t == 0 {
            Expr::Integer(0)
          } else {
            make_rational(c, t)
          }
        })
        .collect();
      let sum = plus(terms);
      let mean = div(sum, Expr::Integer(local.len() as i128));
      return Ok(
        crate::evaluator::evaluate_expr_to_expr(&mean)
          .unwrap_or_else(|_| unevaluated()),
      );
    }
    return Ok(unevaluated());
  };
  // Underlying simple graph
  let mut simple: Vec<(usize, usize)> = pairs
    .iter()
    .filter(|&&(a, b, _)| a != b)
    .map(|&(a, b, _)| (a.min(b), a.max(b)))
    .collect();
  simple.sort_unstable();
  simple.dedup();
  let m = simple.len() as i128;
  let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
  for &(a, b) in &simple {
    adj[a].push(b);
    adj[b].push(a);
  }
  let is_adjacent =
    |a: usize, b: usize| simple.binary_search(&(a.min(b), a.max(b))).is_ok();

  let evaluated = |e: Expr| crate::evaluator::evaluate_expr_to_expr(&e);
  match name {
    "GraphDensity" => {
      if n <= 1 {
        return Ok(unevaluated());
      }
      evaluated(make_rational(2 * m, (n as i128) * (n as i128 - 1)))
    }
    "GlobalClusteringCoefficient" => {
      let triples: i128 = adj
        .iter()
        .map(|nb| {
          let d = nb.len() as i128;
          d * (d - 1) / 2
        })
        .sum();
      if triples == 0 {
        return Ok(Expr::Integer(0));
      }
      let mut triangles: i128 = 0;
      for &(a, b) in &simple {
        for &c in &adj[a] {
          if c > b && is_adjacent(b, c) {
            triangles += 1;
          }
        }
      }
      evaluated(make_rational(3 * triangles, triples))
    }
    "MeanClusteringCoefficient" => {
      if n == 0 {
        return Ok(unevaluated());
      }
      // Sum of local coefficients as one rational: each vertex
      // contributes links_v / C(deg_v, 2) (0 when deg_v < 2)
      let mut num: i128 = 0;
      let mut den: i128 = 1;
      for v in 0..n {
        let d = adj[v].len() as i128;
        if d < 2 {
          continue;
        }
        let mut links: i128 = 0;
        for i in 0..adj[v].len() {
          for j in (i + 1)..adj[v].len() {
            if is_adjacent(adj[v][i], adj[v][j]) {
              links += 1;
            }
          }
        }
        let vden = d * (d - 1) / 2;
        num = num * vden + links * den;
        den *= vden;
      }
      evaluated(times(vec![
        make_rational(num, den),
        make_rational(1, n as i128),
      ]))
    }
    "MeanDegreeConnectivity" => {
      if n == 0 {
        return Ok(unevaluated());
      }
      // Degree of every vertex in the underlying simple graph.
      let deg: Vec<i128> = adj.iter().map(|nb| nb.len() as i128).collect();
      let max_deg = deg.iter().copied().max().unwrap_or(0);
      // Result is indexed by degree k = 0..maxDeg; entry k is the mean degree
      // of the neighbors of all degree-k vertices: the sum of neighbor
      // degrees over those vertices divided by the sum of their degrees
      // (0 when there are no degree-k vertices).
      let mut result = Vec::with_capacity((max_deg + 1) as usize);
      for k in 0..=max_deg {
        let mut num: i128 = 0;
        let mut den: i128 = 0;
        for v in 0..n {
          if deg[v] == k {
            den += deg[v];
            for &w in &adj[v] {
              num += deg[w];
            }
          }
        }
        if den == 0 {
          result.push(Expr::Integer(0));
        } else {
          result.push(evaluated(make_rational(num, den))?);
        }
      }
      Ok(Expr::List(result.into()))
    }
    _ => Ok(unevaluated()),
  }
}

// ---------------------------------------------------------------------------
// Graph accessors: AdjacencyList, IncidenceList, EdgeIndex. Undirected
// graphs; invalid vertices/edges emit ::inv, non-graphs stay unevaluated.

thread_local! {
  /// The arguments of a call whose list of edges has been made a graph.
  static GRAPH_AS_GIVEN: std::cell::RefCell<Option<Vec<Expr>>> =
    const { std::cell::RefCell::new(None) };
}

/// Evaluate `f` for a call whose arguments were given as `args`: its
/// messages show those.
pub fn with_graph_as_given<T>(args: &[Expr], f: impl FnOnce() -> T) -> T {
  let before = GRAPH_AS_GIVEN.with(|g| g.replace(Some(args.to_vec())));
  let result = f();
  GRAPH_AS_GIVEN.with(|g| *g.borrow_mut() = before);
  result
}

/// The call `name[args]` as it was given, for messages about it.
pub fn call_as_given(name: &str, args: &[Expr]) -> Expr {
  GRAPH_AS_GIVEN.with(|g| {
    let given = g.borrow();
    match given.as_deref() {
      Some(given)
        if given.len() == args.len()
          && given[1..]
            .iter()
            .zip(&args[1..])
            .all(|(a, b)| crate::evaluator::expr_equal(a, b)) =>
      {
        unevaluated(name, given)
      }
      _ => unevaluated(name, args),
    }
  })
}

pub fn graph_accessor_ast(
  name: &str,
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  let unevaluated = || unevaluated(name, args);
  let (vertices, edge_exprs) = match &args[0] {
    Expr::FunctionCall {
      name: gname,
      args: gargs,
    } if gname == "Graph" && gargs.len() >= 2 => match (&gargs[0], &gargs[1]) {
      (Expr::List(v), Expr::List(e)) => (v, e),
      _ => return Ok(unevaluated()),
    },
    _ => return Ok(unevaluated()),
  };
  let vkeys: Vec<String> = vertices.iter().map(expr_to_string).collect();
  let n = vkeys.len();
  // Directed edges count for adjacency/incidence in either direction
  // (AdjacencyList[{1 -> 3, 2 -> 1, …}, 1] is {3, 2, …}); `directed`
  // remembers the orientation for EdgeIndex.
  let mut pairs: Vec<(usize, usize)> = Vec::with_capacity(edge_exprs.len());
  let mut directed: Vec<bool> = Vec::with_capacity(edge_exprs.len());
  for e in edge_exprs {
    if let Expr::FunctionCall {
      name: ename,
      args: eargs,
    } = e
      && (ename == "UndirectedEdge" || ename == "DirectedEdge")
      && matches!(eargs.len(), 2 | 3)
    {
      let a = vkeys.iter().position(|k| *k == expr_to_string(&eargs[0]));
      let b = vkeys.iter().position(|k| *k == expr_to_string(&eargs[1]));
      match (a, b) {
        (Some(a), Some(b)) => {
          pairs.push((a, b));
          directed.push(ename == "DirectedEdge");
        }
        _ => return Ok(unevaluated()),
      }
    } else {
      return Ok(unevaluated());
    }
  }
  let inv = |what: &str, arg: &Expr| {
    crate::emit_message(&crate::syntax::format_message_pieces(&[
      crate::syntax::MessagePiece::Text(format!("{name}::inv: The argument ")),
      crate::syntax::MessagePiece::Expr(arg),
      crate::syntax::MessagePiece::Text(" in ".to_string()),
      crate::syntax::MessagePiece::Expr(&call_as_given(name, args)),
      crate::syntax::MessagePiece::Text(format!(" is not a valid {what}.")),
    ]));
  };
  // Neighbors of one vertex, in vertex-list order, deduplicated
  let neighbors = |v: usize| -> Vec<usize> {
    let mut out: Vec<usize> = pairs
      .iter()
      .filter_map(|&(a, b)| {
        if a == v {
          Some(b)
        } else if b == v {
          Some(a)
        } else {
          None
        }
      })
      .collect();
    out.sort_unstable();
    out.dedup();
    out
  };

  match (name, args.len()) {
    ("AdjacencyList", 1) => Ok(Expr::List(
      (0..n)
        .map(|v| {
          Expr::List(
            neighbors(v)
              .into_iter()
              .map(|w| vertices[w].clone())
              .collect::<Vec<_>>()
              .into(),
          )
        })
        .collect::<Vec<_>>()
        .into(),
    )),
    ("AdjacencyList", 2) => {
      let key = expr_to_string(&args[1]);
      let Some(v) = vkeys.iter().position(|k| *k == key) else {
        inv("vertex", &args[1]);
        return Ok(unevaluated());
      };
      Ok(Expr::List(
        neighbors(v)
          .into_iter()
          .map(|w| vertices[w].clone())
          .collect::<Vec<_>>()
          .into(),
      ))
    }
    ("IncidenceList", 2) => {
      let key = expr_to_string(&args[1]);
      let Some(v) = vkeys.iter().position(|k| *k == key) else {
        inv("vertex", &args[1]);
        return Ok(unevaluated());
      };
      Ok(Expr::List(
        pairs
          .iter()
          .zip(edge_exprs.iter())
          .filter(|((a, b), _)| *a == v || *b == v)
          .map(|(_, e)| e.clone())
          .collect::<Vec<_>>()
          .into(),
      ))
    }
    ("EdgeIndex", 2) => {
      // The edge may be given as UndirectedEdge or TwoWayRule, in
      // either endpoint order
      // either endpoint order; a DirectedEdge or Rule only matches a
      // directed edge of the same orientation
      let endpoints = match &args[1] {
        Expr::FunctionCall {
          name: ename,
          args: eargs,
        } if (ename == "UndirectedEdge"
          || ename == "TwoWayRule"
          || ename == "DirectedEdge")
          && matches!(eargs.len(), 2 | 3) =>
        {
          Some((
            expr_to_string(&eargs[0]),
            expr_to_string(&eargs[1]),
            ename == "DirectedEdge",
          ))
        }
        Expr::Rule {
          pattern,
          replacement,
        } => Some((expr_to_string(pattern), expr_to_string(replacement), true)),
        _ => None,
      };
      let found = endpoints.as_ref().and_then(|(x, y, want_directed)| {
        let xi = vkeys.iter().position(|k| k == x)?;
        let yi = vkeys.iter().position(|k| k == y)?;
        pairs.iter().zip(directed.iter()).position(|(&(a, b), &d)| {
          d == *want_directed
            && ((a == xi && b == yi) || (!d && a == yi && b == xi))
        })
      });
      if let Some(i) = found {
        Ok(Expr::Integer((i + 1) as i128))
      } else {
        inv("edge", &args[1]);
        Ok(unevaluated())
      }
    }
    _ => Ok(unevaluated()),
  }
}

/// GraphAssortativity of a digraph: the correlation between the out-degrees
/// of the tail and the head over all arcs.
fn directed_assortativity(
  graph: &Expr,
) -> Option<Result<Expr, InterpreterError>> {
  let (n, arcs) = directed_arcs(graph)?;
  let mut degree = vec![0i128; n];
  for &(a, _) in &arcs {
    degree[a] += 1;
  }
  let m = arcs.len() as i128;
  let sum = |f: &dyn Fn(i128, i128) -> i128| -> i128 {
    arcs.iter().map(|&(a, b)| f(degree[a], degree[b])).sum()
  };
  let (sx, sy) = (sum(&|x, _| x), sum(&|_, y| y));
  let covariance = m * sum(&|x, y| x * y) - sx * sy;
  let variances =
    (m * sum(&|x, _| x * x) - sx * sx) * (m * sum(&|_, y| y * y) - sy * sy);
  if variances == 0 {
    return Some(Ok(Expr::Integer(0)));
  }
  Some(crate::evaluator::evaluate_expr_to_expr(&div(
    Expr::Integer(covariance),
    call("Sqrt", vec![Expr::Integer(variances)]),
  )))
}

/// GraphAssortativity[g] — Newman's degree assortativity coefficient as an
/// exact rational: the Pearson correlation of the endpoint degrees over
/// all edges (both orientations). Regular and edgeless graphs give 0;
/// non-graphs stay unevaluated.
pub fn graph_assortativity_ast(
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  let unevaluated = || unevaluated("GraphAssortativity", args);
  let Some((n, pairs)) = parse_undirected_graph_pairs(&args[0]) else {
    return directed_assortativity(&args[0])
      .unwrap_or_else(|| Ok(unevaluated()));
  };
  let mut simple: Vec<(usize, usize)> = pairs
    .iter()
    .filter(|&&(a, b, _)| a != b)
    .map(|&(a, b, _)| (a.min(b), a.max(b)))
    .collect();
  simple.sort_unstable();
  simple.dedup();
  if simple.is_empty() {
    return Ok(Expr::Integer(0));
  }
  let mut deg = vec![0i128; n];
  for &(a, b) in &simple {
    deg[a] += 1;
    deg[b] += 1;
  }
  // Sums over both edge orientations
  let m2 = 2 * simple.len() as i128;
  let mut s_x: i128 = 0;
  let mut s_xx: i128 = 0;
  let mut s_xy: i128 = 0;
  for &(a, b) in &simple {
    let (da, db) = (deg[a], deg[b]);
    s_x += da + db;
    s_xx += da * da + db * db;
    s_xy += 2 * da * db;
  }
  let num = m2 * s_xy - s_x * s_x;
  let den = m2 * s_xx - s_x * s_x;
  if den == 0 {
    return Ok(Expr::Integer(0));
  }
  crate::evaluator::evaluate_expr_to_expr(&make_rational(num, den))
}

// ── Graph annotations ────────────────────────────────────────────────────

/// The parts of a `Graph[vertices, edges, opts…]` object.
pub(super) fn graph_parts(
  expr: &Expr,
) -> Option<(Vec<Expr>, Vec<Expr>, Vec<Expr>)> {
  let Expr::FunctionCall { name, args } = expr else {
    return None;
  };
  if name != "Graph" || args.len() < 2 {
    return None;
  }
  let (Expr::List(vertices), Expr::List(edges)) = (&args[0], &args[1]) else {
    return None;
  };
  // The options may be stored as one list (`Graph[v, e, {opts…}]`, the
  // form the named graph constructors build) or one rule per argument.
  Some((
    vertices.iter().cloned().collect(),
    edges.iter().cloned().collect(),
    splice_option_lists(args).into_iter().skip(2).collect(),
  ))
}

/// The `Graphics3D` picture of a `Graph3D[…]`: one line per edge and one
/// sphere per vertex, at the graph's `VertexCoordinates` or, without them,
/// at a spring embedding in space. Accepts `Graph3D[graph, opts…]`,
/// `Graph3D[vertices, edges, opts…]` and `Graph3D[edges, opts…]`.
///
/// `VertexSize`, `VertexStyle` and `EdgeStyle` are read as `Graph` reads
/// them (a setting for every part, per-part rules, or both); edges joining
/// the same two vertices are drawn side by side. Every option that is not
/// a graph option is handed on to the `Graphics3D`. `None` when the
/// argument is not a graph or its coordinates are not points in space.
pub(crate) fn graph3d_to_graphics3d(expr: &Expr) -> Option<Expr> {
  let Expr::FunctionCall { name, args } = expr else {
    return None;
  };
  if name != "Graph3D" {
    return None;
  }
  let (inner, outer_options): (Expr, Vec<Expr>) = match args.first()? {
    Expr::FunctionCall { name, .. } if name == "Graph" => {
      (args[0].clone(), args[1..].to_vec())
    }
    // `Graph3D[vertices, edges, opts…]` or `Graph3D[edges, opts…]`: `Graph`
    // tells the two apart, works out the vertex list and takes in options
    // given as one list.
    Expr::List(_) => (
      crate::evaluator::evaluate_expr_to_expr(&call("Graph", args.to_vec()))
        .ok()?,
      Vec::new(),
    ),
    _ => return None,
  };
  let (vertices, edges, mut options) = graph_parts(&inner)?;
  options.extend(outer_options);
  // A later setting of an option (one given to `Graph3D` itself) wins over
  // the one the wrapped graph carries.
  let option = |name: &str| {
    options.iter().rev().find_map(|o| {
      match crate::evaluator::dispatch::list_operations::as_rule(o) {
        Some((Expr::Identifier(n), value)) if n == name => Some(value.clone()),
        _ => None,
      }
    })
  };

  let index: std::collections::HashMap<String, usize> = vertices
    .iter()
    .enumerate()
    .rev()
    .map(|(i, v)| (expr_to_string(v), i))
    .collect();
  let pairs: Vec<(usize, usize)> = edges
    .iter()
    .filter_map(|e| {
      let (u, v, _) = edge_endpoints(e)?;
      Some((
        *index.get(&expr_to_string(&u))?,
        *index.get(&expr_to_string(&v))?,
      ))
    })
    .collect();

  let coordinates = option("VertexCoordinates");
  let points: Vec<[f64; 3]> = match &coordinates {
    Some(Expr::List(coords)) => {
      let points: Vec<[f64; 3]> = coords
        .iter()
        .map(|c| match c {
          Expr::List(xyz) if xyz.len() == 3 => Some([
            crate::functions::math_ast::try_eval_to_f64(&xyz[0])?,
            crate::functions::math_ast::try_eval_to_f64(&xyz[1])?,
            crate::functions::math_ast::try_eval_to_f64(&xyz[2])?,
          ]),
          _ => None,
        })
        .collect::<Option<_>>()?;
      if points.len() != vertices.len() {
        return None;
      }
      points
    }
    Some(Expr::Identifier(s)) if s == "Automatic" => {
      spring_points_3d(vertices.len(), &pairs)
    }
    Some(_) => return None,
    None => spring_points_3d(vertices.len(), &pairs),
  };
  if points.is_empty() {
    return None;
  }

  let distance = |p: &[f64; 3], q: &[f64; 3]| {
    (0..3).map(|d| (p[d] - q[d]).powi(2)).sum::<f64>().sqrt()
  };
  let extent = (0..3)
    .map(|d| {
      let lo = points.iter().map(|p| p[d]).fold(f64::INFINITY, f64::min);
      let hi = points
        .iter()
        .map(|p| p[d])
        .fold(f64::NEG_INFINITY, f64::max);
      hi - lo
    })
    .fold(0.0_f64, f64::max);
  let extent = if extent > 0.0 { extent } else { 1.0 };
  let min_dist = points
    .iter()
    .enumerate()
    .flat_map(|(i, p)| points[i + 1..].iter().map(move |q| (p, q)))
    .map(|(p, q)| distance(p, q))
    .filter(|d| *d > 1e-12)
    .fold(f64::INFINITY, f64::min);
  let auto_radius = 0.03 * extent / 2.0;
  // As for a flat `Graph`: a number is a fraction of the smallest distance
  // between two vertices, `{"Scaled", s}` one of the larger extent.
  let size_radius = |size: VertexSize| match size {
    VertexSize::Relative(s) if min_dist.is_finite() => s * min_dist / 2.0,
    VertexSize::Relative(_) => auto_radius,
    VertexSize::Scaled(s) => s * extent / 2.0,
  };
  let (size_rules, size_defaults) =
    option("VertexSize").map_or_default(|s| split_style_rules(&s));
  // A whole `{"Scaled", s}` is one size, not a list of defaults.
  let default_radius = option("VertexSize")
    .and_then(|s| parse_vertex_size(&s))
    .or_else(|| size_defaults.first().and_then(parse_vertex_size))
    .map_or(auto_radius, size_radius);
  let (style_rules, style_defaults) =
    option("VertexStyle").map_or_default(|s| split_style_rules(&s));
  let default_vertex_style = if style_defaults.is_empty() {
    vec![call(
      "RGBColor",
      vec![Expr::Real(0.37), Expr::Real(0.51), Expr::Real(0.71)],
    )]
  } else {
    style_defaults
  };

  let radii: Vec<f64> = vertices
    .iter()
    .map(|v| {
      size_rules
        .iter()
        .find(|(target, _)| vertex_matches_rule(v, target))
        .and_then(|(_, s)| parse_vertex_size(s))
        .map_or(default_radius, size_radius)
    })
    .collect();

  let point = |p: &[f64; 3]| {
    Expr::List(
      vec![Expr::Real(p[0]), Expr::Real(p[1]), Expr::Real(p[2])].into(),
    )
  };

  // Edges between the same two vertices are spread over parallel lines,
  // a tenth of the edge's length apart.
  let mut multiplicity: std::collections::HashMap<(usize, usize), usize> =
    std::collections::HashMap::new();
  for &(i, j) in &pairs {
    *multiplicity.entry((i.min(j), i.max(j))).or_default() += 1;
  }
  let mut drawn: std::collections::HashMap<(usize, usize), usize> =
    std::collections::HashMap::new();
  let lines: Vec<Expr> = pairs
    .iter()
    .filter(|(i, j)| i != j)
    .map(|&(i, j)| {
      let key = (i.min(j), i.max(j));
      let count = multiplicity[&key];
      let nth = drawn.entry(key).or_default();
      let slot = *nth as f64 - (count as f64 - 1.0) / 2.0;
      *nth += 1;
      let (p, q) = (points[key.0], points[key.1]);
      let dir = [q[0] - p[0], q[1] - p[1], q[2] - p[2]];
      let length = distance(&p, &q);
      // The part of an edge inside a vertex's sphere is hidden by it, so
      // the line runs from surface to surface.
      let (p, q) = if length > radii[key.0] + radii[key.1] {
        let along = |r: f64| [0, 1, 2].map(|d| dir[d] / length * r);
        let (a, b) = (along(radii[key.0]), along(radii[key.1]));
        (
          [p[0] + a[0], p[1] + a[1], p[2] + a[2]],
          [q[0] - b[0], q[1] - b[1], q[2] - b[2]],
        )
      } else {
        (p, q)
      };
      // A direction across the edge: the edge crossed with the axis it is
      // least aligned with.
      let axis = (0..3)
        .min_by(|&a, &b| dir[a].abs().total_cmp(&dir[b].abs()))
        .unwrap_or(0);
      let mut unit = [0.0; 3];
      unit[axis] = 1.0;
      let across = [
        dir[1] * unit[2] - dir[2] * unit[1],
        dir[2] * unit[0] - dir[0] * unit[2],
        dir[0] * unit[1] - dir[1] * unit[0],
      ];
      let norm = distance(&across, &[0.0; 3]).max(1e-12);
      let shift = slot * 0.1 * length / norm;
      let moved = |r: [f64; 3]| {
        [
          r[0] + across[0] * shift,
          r[1] + across[1] * shift,
          r[2] + across[2] * shift,
        ]
      };
      call(
        "Line",
        vec![Expr::List(vec![point(&moved(p)), point(&moved(q))].into())],
      )
    })
    .collect();
  let (_, edge_defaults) =
    option("EdgeStyle").map_or_default(|s| split_style_rules(&s));
  let mut edge_group = if edge_defaults.is_empty() {
    vec![call("GrayLevel", vec![Expr::Real(0.6)])]
  } else {
    edge_defaults
  };
  edge_group.extend(lines);

  let spheres: Vec<Expr> = vertices
    .iter()
    .zip(points.iter().zip(&radii))
    .map(|(v, (p, &radius))| {
      let mut group = style_rules
        .iter()
        .find(|(target, _)| vertex_matches_rule(v, target))
        .map_or_else(
          || default_vertex_style.clone(),
          |(_, s)| rule_directives(s),
        );
      group.push(call("Sphere", vec![point(p), Expr::Real(radius)]));
      Expr::List(group.into())
    })
    .collect();

  let mut graphics_args = vec![Expr::List(
    vec![Expr::List(edge_group.into()), Expr::List(spheres.into())].into(),
  )];
  // Whatever is not a graph option belongs to the picture; the last
  // setting of each wins, so it goes first.
  let mut seen: Vec<String> = Vec::new();
  for o in options.iter().rev() {
    let Some((Expr::Identifier(n), _)) =
      crate::evaluator::dispatch::list_operations::as_rule(o)
    else {
      continue;
    };
    let graph_option = ["Vertex", "Edge", "Graph", "Multiedge", "Directed"]
      .iter()
      .any(|prefix| n.starts_with(prefix));
    if !graph_option && !seen.contains(n) {
      seen.push(n.clone());
      graphics_args.push(o.clone());
    }
  }
  // The front end draws a graph without a bounding box.
  if !seen.iter().any(|n| n == "Boxed") {
    graphics_args.push(Expr::Rule {
      pattern: Box::new(Expr::Identifier("Boxed".into())),
      replacement: Box::new(Expr::Identifier("False".into())),
    });
  }
  // … and under white light, so a vertex shows the color it was given.
  if !seen.iter().any(|n| n == "Lighting") {
    graphics_args.push(Expr::Rule {
      pattern: Box::new(Expr::Identifier("Lighting".into())),
      replacement: Box::new(Expr::String("Neutral".into())),
    });
  }
  Some(call("Graphics3D", graphics_args))
}

/// A spring embedding of a graph in space, one point per vertex.
fn spring_points_3d(n: usize, edges: &[(usize, usize)]) -> Vec<[f64; 3]> {
  force_layout_nd(n, edges, 3)
    .into_iter()
    .map(|p| [p[0], p[1], p[2]])
    .collect()
}

/// The rendered picture of a `Graph3D[…]` (see [`graph3d_to_graphics3d`]),
/// or `None` when it is not a graph that can be drawn.
pub(crate) fn graph3d_render(expr: &Expr) -> Option<Expr> {
  let picture = graph3d_to_graphics3d(expr)?;
  let Expr::FunctionCall { name, args } = &picture else {
    return None;
  };
  if name != "Graphics3D" {
    return None;
  }
  crate::functions::plot3d::graphics3d_ast(args)
    .ok()
    .filter(|g| matches!(g, Expr::Graphics { .. }))
}

/// The value a graph option carries, if the graph sets it.
fn graph_option(options: &[Expr], name: &str) -> Option<Expr> {
  options.iter().find_map(|o| match o {
    Expr::Rule {
      pattern,
      replacement,
    } if matches!(pattern.as_ref(), Expr::Identifier(s) if s == name) => {
      Some((**replacement).clone())
    }
    _ => None,
  })
}

/// Whether two edge expressions join the same pair, ignoring how they are
/// written (an undirected edge matches either way round).
fn same_edge(a: &Expr, b: &Expr) -> bool {
  let Some((a1, a2, a_directed)) = edge_endpoints(a) else {
    return false;
  };
  let Some((b1, b2, b_directed)) = edge_endpoints(b) else {
    return false;
  };
  // A `Style[v, …]` endpoint (as written in a `GraphPlot` edge list) names
  // the vertex `v`, which is how the drawn edge refers to it.
  let [a1, a2, b1, b2] = [&a1, &a2, &b1, &b2].map(|v| unwrap_vertex_style(v).0);
  (same_vertex(a1, b1) && same_vertex(a2, b2))
    || (!a_directed
      && !b_directed
      && same_vertex(a1, b2)
      && same_vertex(a2, b1))
}

/// Whether two vertex names are the same vertex: equal as printed (a
/// symbol `x` names the same vertex as the string "x"), decided without
/// printing when both are atoms of one kind, as most vertex names are.
fn same_vertex(x: &Expr, y: &Expr) -> bool {
  match (x, y) {
    (Expr::Integer(a), Expr::Integer(b)) => a == b,
    (Expr::String(a), Expr::String(b))
    | (Expr::Identifier(a), Expr::Identifier(b)) => a == b,
    _ if crate::evaluator::pattern_matching::expr_equal(x, y) => true,
    // Two lists or calls (a permutation, `{1, 2}`) that differ
    // structurally differ as printed too, unless one is a string or holds
    // a raw operator node.
    (
      Expr::List(_) | Expr::FunctionCall { .. },
      Expr::List(_) | Expr::FunctionCall { .. },
    ) if !has_raw_or_string(x) && !has_raw_or_string(y) => false,
    _ => expr_to_string(x) == expr_to_string(y),
  }
}

fn has_raw_or_string(e: &Expr) -> bool {
  match e {
    Expr::String(_) | Expr::BinaryOp { .. } | Expr::UnaryOp { .. } => true,
    Expr::List(items) => items.iter().any(has_raw_or_string),
    Expr::FunctionCall { args, .. } => args.iter().any(has_raw_or_string),
    Expr::Integer(_) | Expr::Real(_) | Expr::Identifier(_) => false,
    _ => true,
  }
}

/// `VertexReplace[graph, rules]` — rename vertices, in the vertex list and in
/// every edge. Renaming onto a vertex that is already there merges the two.
pub fn vertex_replace_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let original = || unevaluated("VertexReplace", args);
  if args.len() != 2 {
    return Ok(original());
  }
  let Some((vertices, edges, options)) = graph_parts(&args[0]) else {
    return Ok(original());
  };
  let rules: Vec<(Expr, Expr)> = match &args[1] {
    Expr::Rule {
      pattern,
      replacement,
    } => vec![((**pattern).clone(), (**replacement).clone())],
    Expr::List(items) => {
      let mut out = Vec::with_capacity(items.len());
      for item in items {
        let Expr::Rule {
          pattern,
          replacement,
        } = item
        else {
          return Ok(original());
        };
        out.push(((**pattern).clone(), (**replacement).clone()));
      }
      out
    }
    _ => return Ok(original()),
  };
  let rename = |v: &Expr| -> Expr {
    let key = expr_to_string(v);
    rules
      .iter()
      .find(|(from, _)| expr_to_string(from) == key)
      .map_or_else(|| v.clone(), |(_, to)| to.clone())
  };
  let mut new_vertices: Vec<Expr> = Vec::with_capacity(vertices.len());
  for v in &vertices {
    let renamed = rename(v);
    let key = expr_to_string(&renamed);
    if !new_vertices
      .iter()
      .any(|existing| expr_to_string(existing) == key)
    {
      new_vertices.push(renamed);
    }
  }
  let new_edges: Vec<Expr> = edges
    .iter()
    .map(|edge| match edge {
      Expr::FunctionCall { name, args } => {
        call(name.as_str(), args.iter().map(rename).collect())
      }
      other => other.clone(),
    })
    .collect();
  let mut graph_args = vec![
    Expr::List(new_vertices.into()),
    Expr::List(new_edges.into()),
  ];
  graph_args.extend(options);
  Ok(call("Graph", graph_args))
}

/// `EdgeWeightedGraphQ` / `VertexWeightedGraphQ` — whether the graph carries
/// that kind of weight.
pub fn weighted_kind_q_ast(
  name: &str,
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  let option = if name == "EdgeWeightedGraphQ" {
    "EdgeWeight"
  } else {
    "VertexWeight"
  };
  let weighted = graph_parts(&args[0])
    .and_then(|(_, _, options)| graph_option(&options, option))
    .is_some_and(
      |value| !matches!(&value, Expr::Identifier(s) if s == "Automatic"),
    );
  Ok(bool_expr(weighted))
}

/// Annotation names in Wolfram's own symbol order, which puts `VertexLabels`
/// before `VertexLabelStyle` where a byte-wise sort would not.
fn sort_property_names(names: &mut [String]) {
  names.sort_by(|a, b| {
    crate::functions::list_helpers_ast::sorting::wolfram_string_order(a, b)
      .cmp(&0)
      .reverse()
  });
}

/// The annotations every vertex offers, in the order wolframscript lists them
/// for a graph that carries none of its own.
const BASE_VERTEX_PROPERTIES: [&str; 5] = [
  "VertexCoordinates",
  "VertexShapeFunction",
  "VertexShape",
  "VertexSize",
  "VertexStyle",
];

/// The annotations every edge offers.
const BASE_EDGE_PROPERTIES: [&str; 2] = ["EdgeShapeFunction", "EdgeStyle"];

/// Which part of a graph an annotation describes.
#[derive(Clone, Copy, PartialEq)]
enum Scope {
  Vertex,
  Edge,
}

impl Scope {
  /// The annotations every item of this kind offers.
  fn base_properties(self) -> &'static [&'static str] {
    match self {
      Self::Vertex => &BASE_VERTEX_PROPERTIES,
      Self::Edge => &BASE_EDGE_PROPERTIES,
    }
  }

  /// The prefix the names of this kind's annotations start with.
  fn prefix(self) -> &'static str {
    match self {
      Self::Vertex => "Vertex",
      Self::Edge => "Edge",
    }
  }
}

/// The part of the graph a property name describes. `Graph…` options and
/// anything else describe the graph as a whole.
fn property_scope(property: &str) -> Option<Scope> {
  if property.starts_with("Vertex") {
    Some(Scope::Vertex)
  } else if property.starts_with("Edge") {
    Some(Scope::Edge)
  } else {
    None
  }
}

/// The value an annotation the graph does not set reads back as.
fn annotation_default(property: &str) -> Expr {
  match property {
    "GraphHighlight" => Expr::List(vec![].into()),
    "VertexLabels" | "EdgeLabels" => id_expr("None"),
    _ => id_expr("Automatic"),
  }
}

/// The value an item loses when its annotation is deleted: a weight falls back
/// to 1, everything else to the annotation's own default.
fn annotation_item_default(property: &str) -> Expr {
  match property {
    "EdgeWeight" | "VertexWeight" => Expr::Integer(1),
    other => annotation_default(other),
  }
}

/// Whether a graph option value spells out one entry per item (`{5, 7}`)
/// rather than naming the items it applies to (`{1 -> "a"}`).
fn is_positional_value(value: &Expr) -> bool {
  matches!(value, Expr::List(items)
    if !items.is_empty()
      && !items.iter().any(|i| matches!(i, Expr::Rule { .. })))
}

/// The rules an option value carries, i.e. the items it names explicitly.
fn value_rules(value: &Expr) -> Vec<(&Expr, &Expr)> {
  let Expr::List(items) = value else {
    return Vec::new();
  };
  items
    .iter()
    .filter_map(|i| match i {
      Expr::Rule {
        pattern,
        replacement,
      } => Some((pattern.as_ref(), replacement.as_ref())),
      _ => None,
    })
    .collect()
}

/// The value an option value holds for every item it does not name, i.e. the
/// lone non-rule element of a `{value, item -> value, …}` list, or the whole
/// value when it is not a list at all.
fn value_fallback(value: &Expr) -> Option<Expr> {
  match value {
    Expr::List(items) => {
      let mut plain = items.iter().filter(|i| !matches!(i, Expr::Rule { .. }));
      let first = plain.next()?;
      plain.next().is_none().then(|| first.clone())
    }
    other => Some(other.clone()),
  }
}

/// Whether `item` is the vertex or edge the rule on the left names.
fn names_item(lhs: &Expr, item: &Expr, scope: Scope) -> bool {
  match scope {
    Scope::Vertex => expr_to_string(lhs) == expr_to_string(item),
    Scope::Edge => same_edge(lhs, item),
  }
}

/// Where `item` sits in the graph, and which kind of item it is. An expression
/// that is neither a vertex nor an edge of the graph has no place.
fn item_position(
  vertices: &[Expr],
  edges: &[Expr],
  item: &Expr,
) -> Option<(Scope, usize)> {
  if let Some(i) = vertices
    .iter()
    .position(|v| expr_to_string(v) == expr_to_string(item))
  {
    return Some((Scope::Vertex, i));
  }
  edges
    .iter()
    .position(|e| same_edge(e, item))
    .map(|i| (Scope::Edge, i))
}

/// The value one vertex or edge carries for an annotation. An item the graph
/// does not hold, or an annotation that does not describe items of its kind,
/// has none; one the graph simply leaves unset falls back to the annotation's
/// default, as long as every item offers that annotation at all.
fn item_annotation_value(
  graph: &Expr,
  vertices: &[Expr],
  edges: &[Expr],
  options: &[Expr],
  item: &Expr,
  property: &str,
) -> Option<Expr> {
  let (scope, index) = item_position(vertices, edges, item)?;
  if property_scope(property) != Some(scope) {
    return None;
  }
  if let Some(value) = graph_option(options, property) {
    // An item the option names explicitly takes the value it is given.
    if let Some((_, v)) = value_rules(&value)
      .into_iter()
      .find(|(lhs, _)| names_item(lhs, item, scope))
    {
      return Some(v.clone());
    }
    if is_positional_value(&value) {
      if let Expr::List(items) = &value {
        return items.get(index).cloned();
      }
    } else if let Some(fallback) = value_fallback(&value) {
      return Some(fallback);
    }
  }
  if !scope.base_properties().contains(&property) {
    return None;
  }
  // Every vertex has coordinates, whether or not the graph spells them out.
  if property == "VertexCoordinates" {
    let embedding = crate::evaluator::evaluate_expr_to_expr(&call(
      "GraphEmbedding",
      vec![graph.clone()],
    ))
    .ok()?;
    if let Expr::List(points) = &embedding {
      return points.get(index).cloned();
    }
    return None;
  }
  Some(annotation_default(property))
}

/// The items an item specification names, or `None` when it names a single
/// vertex or edge. A list is only a specification when every entry is an item
/// of the graph, since a vertex may itself be a list.
fn item_spec_list(
  vertices: &[Expr],
  edges: &[Expr],
  spec: &Expr,
) -> Option<Vec<Expr>> {
  let Expr::List(items) = spec else {
    return None;
  };
  if item_position(vertices, edges, spec).is_some() {
    return None;
  }
  items
    .iter()
    .all(|i| item_position(vertices, edges, i).is_some())
    .then(|| items.iter().cloned().collect())
}

/// The value of a graph-level or item-level annotation. `item` is a vertex, an
/// edge or a list of them; without one the whole option value is returned.
fn annotation_value(
  graph: &Expr,
  item: Option<&Expr>,
  property: &str,
) -> Option<Expr> {
  let (vertices, edges, options) = graph_parts(graph)?;
  let Some(item) = item else {
    // Every annotation a graph offers reads back, set or not.
    return graph_option(&options, property)
      .or_else(|| annotation_default(property).into());
  };
  if let Some(items) = item_spec_list(&vertices, &edges, item) {
    return items
      .iter()
      .map(|i| {
        item_annotation_value(graph, &vertices, &edges, &options, i, property)
      })
      .collect::<Option<Vec<_>>>()
      .map(|values| Expr::List(values.into()));
  }
  item_annotation_value(graph, &vertices, &edges, &options, item, property)
}

/// `AnnotationValue` / `PropertyValue` over a graph and, optionally, one of
/// its vertices or edges. A property the graph does not carry gives `$Failed`.
pub fn graph_annotation_ast(
  name: &str,
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  let original = || unevaluated(name, args);
  if args.len() != 2 {
    return Ok(original());
  }
  let Expr::Identifier(property) = &args[1] else {
    return Ok(original());
  };
  let (graph, item) = match &args[0] {
    Expr::List(parts) if parts.len() == 2 => (&parts[0], Some(&parts[1])),
    other => (other, None),
  };
  if graph_parts(graph).is_none() {
    if name == "PropertyValue"
      && let Some(item) = item
      && let Some(value) = crate::functions::mesh_region::mesh_property_value(
        graph, item, property,
      )
    {
      return Ok(value);
    }
    if name == "PropertyValue"
      && !matches!(graph, Expr::List(_))
      && !crate::functions::mesh_region::is_mesh_region(graph)
    {
      crate::emit_message(&crate::syntax::format_message_with_expr(
        "PropertyValue::pvobj: ",
        graph,
        " is not an object with properties.",
      ));
    }
    return Ok(original());
  }
  Ok(annotation_value(graph, item, property).unwrap_or_else(fail_expr))
}

/// The annotations one vertex or edge offers: the ones every item of its kind
/// has, plus the ones the graph sets for it. A graph that carries nothing of
/// that kind keeps wolframscript's own order; any other lists them
/// alphabetically.
fn item_annotation_keys(
  vertices: &[Expr],
  edges: &[Expr],
  options: &[Expr],
  item: &Expr,
) -> Option<Expr> {
  let (scope, _) = item_position(vertices, edges, item)?;
  let mut names: Vec<String> = scope
    .base_properties()
    .iter()
    .map(std::string::ToString::to_string)
    .collect();
  // An annotation the graph sets for this item joins the list; one it sets for
  // other items only, or one that describes the graph as a whole, does not.
  // A graph that carries an annotation about any of its items lists the keys
  // alphabetically; one that only carries whole-graph options does not.
  let mut sorted = false;
  for option in options {
    let Expr::Rule { pattern, .. } = option else {
      continue;
    };
    let Expr::Identifier(property) = pattern.as_ref() else {
      continue;
    };
    if property_scope(property).is_some() {
      sorted = true;
    }
    if !property.starts_with(scope.prefix()) || names.contains(property) {
      continue;
    }
    let value = graph_option(options, property)?;
    let names_this_item = value_rules(&value)
      .into_iter()
      .any(|(lhs, _)| names_item(lhs, item, scope))
      || is_positional_value(&value)
      || value_fallback(&value).is_some();
    if names_this_item {
      names.push(property.clone());
    }
  }
  if sorted {
    sort_property_names(&mut names);
  }
  Some(Expr::List(
    names.into_iter().map(Expr::Identifier).collect(),
  ))
}

/// `AnnotationKeys[graph]` — the annotations the graph offers;
/// `AnnotationKeys[{graph, item}]` — the ones one vertex or edge offers.
pub fn graph_annotation_keys_ast(
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  let original = || unevaluated("AnnotationKeys", args);
  if args.len() != 1 {
    return Ok(original());
  }
  let (graph, item) = match &args[0] {
    Expr::List(parts)
      if parts.len() == 2 && graph_parts(&parts[0]).is_some() =>
    {
      (&parts[0], Some(&parts[1]))
    }
    other => (other, None),
  };
  let Some((vertices, edges, options)) = graph_parts(graph) else {
    // Of a list `{obj, item}` the object is the one reported.
    let object = match &args[0] {
      Expr::List(parts) if !parts.is_empty() => &parts[0],
      other => other,
    };
    crate::emit_message(&crate::syntax::format_message_with_expr(
      "AnnotationKeys::pvobj: ",
      object,
      " is not an object with annotations.",
    ));
    return Ok(original());
  };
  let Some(item) = item else {
    return graph_property_list_ast(std::slice::from_ref(graph));
  };
  if let Some(items) = item_spec_list(&vertices, &edges, item) {
    let keys: Option<Vec<Expr>> = items
      .iter()
      .map(|i| item_annotation_keys(&vertices, &edges, &options, i))
      .collect();
    return Ok(match keys {
      Some(keys) => Expr::List(keys.into()),
      None => original(),
    });
  }
  Ok(
    item_annotation_keys(&vertices, &edges, &options, item)
      .unwrap_or_else(original),
  )
}

/// The option value with everything `item` contributes taken out, or `None`
/// when nothing is left of it. An option that names its items drops the entry;
/// one that spells out a value per item resets that slot to the default; one
/// value shared by every item grows an entry that opts this item out.
fn annotation_without_item(
  value: &Expr,
  property: &str,
  item: &Expr,
  scope: Scope,
  index: usize,
) -> Option<Expr> {
  if is_positional_value(value) {
    let Expr::List(items) = value else {
      return Some(value.clone());
    };
    let mut items: Vec<Expr> = items.iter().cloned().collect();
    if let Some(slot) = items.get_mut(index) {
      *slot = annotation_item_default(property);
    }
    return Some(Expr::List(items.into()));
  }
  let Expr::List(items) = value else {
    // One value shared by every item: keep it, but opt this item out of it.
    return Some(Expr::List(
      vec![
        value.clone(),
        rule_expr(item.clone(), annotation_item_default(property)),
      ]
      .into(),
    ));
  };
  let kept: Vec<Expr> = items
    .iter()
    .filter(|i| {
      !matches!(i, Expr::Rule { pattern, .. }
        if names_item(pattern.as_ref(), item, scope))
    })
    .cloned()
    .collect();
  (!kept.is_empty()).then(|| Expr::List(kept.into()))
}

/// `AnnotationDelete[graph]` / `AnnotationDelete[{graph, item}]`, either for
/// every annotation or for the named ones only.
pub fn graph_annotation_delete_ast(
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  let original = || unevaluated("AnnotationDelete", args);
  if args.is_empty() || args.len() > 2 {
    return Ok(original());
  }
  let (graph, item) = match &args[0] {
    Expr::List(parts)
      if parts.len() == 2 && graph_parts(&parts[0]).is_some() =>
    {
      (&parts[0], Some(&parts[1]))
    }
    other => (other, None),
  };
  let Some((vertices, edges, options)) = graph_parts(graph) else {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      "AnnotationDelete::pvobj: ",
      &args[0],
      " is not an object with annotations.",
    ));
    return Ok(original());
  };
  // Without a key every annotation goes; with one only the named keys do.
  let wanted: Option<Vec<String>> = match args.get(1) {
    None => None,
    Some(Expr::Identifier(key)) => Some(vec![key.clone()]),
    Some(Expr::List(keys)) => {
      let mut out = Vec::with_capacity(keys.len());
      for key in keys {
        let Expr::Identifier(key) = key else {
          return Ok(original());
        };
        out.push(key.clone());
      }
      Some(out)
    }
    Some(_) => return Ok(original()),
  };
  let doomed = |property: &String| {
    wanted.as_ref().is_none_or(|keys| keys.contains(property))
  };
  let position = item.and_then(|i| item_position(&vertices, &edges, i));
  if item.is_some() && position.is_none() {
    return Ok(original());
  }
  let mut kept: Vec<Expr> = Vec::with_capacity(options.len());
  for option in &options {
    let Expr::Rule {
      pattern,
      replacement,
    } = option
    else {
      kept.push(option.clone());
      continue;
    };
    let Expr::Identifier(property) = pattern.as_ref() else {
      kept.push(option.clone());
      continue;
    };
    if !doomed(property) {
      kept.push(option.clone());
      continue;
    }
    let Some((item, (scope, index))) = item.zip(position) else {
      continue;
    };
    // Only an annotation of the item's own kind has anything to lose.
    if property_scope(property) != Some(scope) {
      kept.push(option.clone());
      continue;
    }
    if let Some(value) =
      annotation_without_item(replacement, property, item, scope, index)
    {
      kept.push(Expr::Rule {
        pattern: pattern.clone(),
        replacement: Box::new(value),
      });
    }
  }
  let mut graph_args =
    vec![Expr::List(vertices.into()), Expr::List(edges.into())];
  graph_args.extend(kept);
  Ok(call("Graph", graph_args))
}

/// `SetProperty[{graph, item}, property -> value]` — the graph with that
/// annotation set for the given vertex or edge.
pub fn graph_set_property_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let original = || unevaluated("SetProperty", args);
  if args.len() != 2 {
    return Ok(original());
  }
  // A list of rules sets each property in turn.
  if let Expr::List(rules) = &args[1]
    && !rules.is_empty()
    && rules.iter().all(|r| matches!(r, Expr::Rule { .. }))
  {
    // `{graph, item}` keeps naming the same item for every rule.
    let item = match &args[0] {
      Expr::List(parts) if parts.len() == 2 => Some(parts[1].clone()),
      _ => None,
    };
    let mut current = args[0].clone();
    for rule in rules {
      let target = match (&item, &current) {
        (Some(item), Expr::FunctionCall { name, .. }) if name == "Graph" => {
          Expr::List(vec![current.clone(), item.clone()].into())
        }
        _ => current.clone(),
      };
      current = graph_set_property_ast(&[target, rule.clone()])?;
      if matches!(&current, Expr::FunctionCall { name, .. } if name == "SetProperty")
      {
        return Ok(original());
      }
    }
    return Ok(current);
  }
  let Expr::Rule {
    pattern,
    replacement,
  } = &args[1]
  else {
    return Ok(original());
  };
  let Expr::Identifier(property) = pattern.as_ref() else {
    return Ok(original());
  };
  let (graph, item) = match &args[0] {
    Expr::List(parts) if parts.len() == 2 => (&parts[0], Some(&parts[1])),
    other => (other, None),
  };
  let Some((vertices, edges, options)) = graph_parts(graph) else {
    if let Some(item) = item
      && let Some(region) = crate::functions::mesh_region::mesh_set_property(
        graph,
        item,
        property,
        replacement,
      )
    {
      return Ok(region);
    }
    return Ok(original());
  };
  let is_vertex = property.starts_with("Vertex");
  let slots = if is_vertex { &vertices } else { &edges };
  // The slot `item` names, if any (`None` from the outer `Option` when the
  // graph has no such vertex or edge).
  let index = match item {
    Some(item) if is_vertex => Some(
      vertices
        .iter()
        .position(|v| expr_to_string(bare_vertex(v)) == expr_to_string(item)),
    ),
    Some(item) => Some(edges.iter().position(|e| same_edge(e, item))),
    None => None,
  };
  if matches!(index, Some(None)) {
    return Ok(original());
  }
  let index = index.flatten();
  let existing = graph_option(&options, property);
  let value = if is_positional_graph_property(property) {
    // Data such as weights is one value per vertex or edge, in order: every
    // slot keeps whatever it had; the named one takes the new value.
    let mut values: Vec<Expr> = (0..slots.len())
      .map(|i| match &existing {
        Some(Expr::List(items)) => items
          .get(i)
          .cloned()
          .unwrap_or_else(|| id_expr("Automatic")),
        _ => id_expr("Automatic"),
      })
      .collect();
    if let Some(i) = index {
      values[i] = (**replacement).clone();
    } else if let Expr::List(items) = replacement.as_ref()
      && items.len() == slots.len()
    {
      values = items.iter().cloned().collect();
    } else {
      values = vec![(**replacement).clone(); slots.len()];
    }
    Expr::List(values.into())
  } else if let Some(i) = index {
    // A style-like annotation names its part, `part -> value`: a list of
    // them is how a value is given to only some parts (a plain list is one
    // value, a list of directives, for every part).
    let key = |slot: &Expr| {
      if is_vertex {
        bare_vertex(slot).clone()
      } else {
        unwrap_edge_wrappers(slot).0.clone()
      }
    };
    let names = |rule: &Expr, i: usize| match rule {
      Expr::Rule { pattern, .. } | Expr::RuleDelayed { pattern, .. } => {
        if is_vertex {
          expr_to_string(pattern) == expr_to_string(&key(&slots[i]))
        } else {
          same_edge(pattern, &slots[i])
        }
      }
      _ => false,
    };
    let is_rule =
      |r: &Expr| matches!(r, Expr::Rule { .. } | Expr::RuleDelayed { .. });
    let mut rules: Vec<Expr> = match &existing {
      None => Vec::new(),
      Some(Expr::Identifier(s)) if s == "Automatic" => Vec::new(),
      // Part rules, possibly after the bare value the other parts keep.
      Some(Expr::List(items))
        if items.iter().all(is_rule)
          || (items.len() >= 2 && items[1..].iter().all(is_rule)) =>
      {
        items.to_vec()
      }
      // One value for every part: it stays, bare, for the other parts —
      // `{RGBColor[0, 0, 1], 2 -> RGBColor[1, 0, 0]}`.
      Some(value) => vec![value.clone()],
    };
    let new_rule = rule_expr(key(&slots[i]), (**replacement).clone());
    match rules.iter().position(|r| names(r, i)) {
      Some(at) => rules[at] = new_rule,
      None => rules.push(new_rule),
    }
    Expr::List(rules.into())
  } else {
    (**replacement).clone()
  };
  let mut new_options: Vec<Expr> = options
    .iter()
    .filter(|o| {
      !matches!(o, Expr::Rule { pattern, .. }
        if matches!(pattern.as_ref(), Expr::Identifier(s) if s == property))
    })
    .cloned()
    .collect();
  new_options.push(rule_expr(Expr::Identifier(property.clone()), value));
  let mut graph_args =
    vec![Expr::List(vertices.into()), Expr::List(edges.into())];
  graph_args.extend(new_options);
  Ok(call("Graph", graph_args))
}

/// Whether a graph property holds data with one value per vertex or edge,
/// in order (`EdgeWeight -> {5, 7}`), rather than a style-like annotation.
fn is_positional_graph_property(property: &str) -> bool {
  matches!(
    property,
    "EdgeWeight"
      | "VertexWeight"
      | "EdgeCapacity"
      | "VertexCapacity"
      | "EdgeCost"
      | "VertexCoordinates"
  )
}

/// The form a graph with options is written in (InputForm, FullForm), as
/// wolframscript stores it: `Graph[vertices, edges, {opts}]` with the
/// options in one list, alphabetical, a single per-element value listed.
/// None for anything else (no options, or already in that form).
pub fn graph_display_form(expr: &Expr) -> Option<Expr> {
  let Expr::FunctionCall { name, args } = expr else {
    return None;
  };
  if name != "Graph"
    || args.len() < 3
    || !matches!(&args[0], Expr::List(_))
    || !matches!(&args[1], Expr::List(_))
    || !args[2..]
      .iter()
      .all(|a| matches!(a, Expr::Rule { .. } | Expr::RuleDelayed { .. }))
  {
    return None;
  }
  // Only a graph of edge objects (a Combinatorica graph, printed under the
  // same name, lists its edges as index pairs).
  let Expr::List(edges) = &args[1] else {
    return None;
  };
  if !edges.iter().all(|e| {
    matches!(e, Expr::FunctionCall { name, .. }
      if matches!(name.as_str(), "UndirectedEdge" | "DirectedEdge"))
  }) {
    return None;
  }
  let options = graph_options_ast(std::slice::from_ref(expr)).ok()?;
  matches!(options, Expr::List(_))
    .then(|| call("Graph", vec![args[0].clone(), args[1].clone(), options]))
}

/// `Options[graph]` / `Options[graph, name]` — the annotations the graph
/// carries, named in alphabetical order however the graph was written.
pub fn graph_options_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let original = || unevaluated("Options", args);
  let Some((_, _, mut options)) = graph_parts(&args[0]) else {
    return Ok(original());
  };
  let name_of = |o: &Expr| match o {
    Expr::Rule { pattern, .. } => match pattern.as_ref() {
      Expr::Identifier(s) => s.clone(),
      other => expr_to_string(other),
    },
    other => expr_to_string(other),
  };
  options.sort_by(|a, b| {
    crate::functions::list_helpers_ast::sorting::wolfram_string_order(
      &name_of(a),
      &name_of(b),
    )
    .cmp(&0)
    .reverse()
  });
  // A per-vertex or per-edge annotation given one value for all of them is
  // stored as a one-element list of it.
  for opt in &mut options {
    if let Expr::Rule {
      pattern,
      replacement,
    } = opt
      && matches!(pattern.as_ref(), Expr::Identifier(n) if matches!(n.as_str(),
        "VertexLabels" | "VertexSize" | "VertexStyle" | "VertexShape"
          | "VertexShapeFunction" | "VertexLabelStyle" | "EdgeStyle"
          | "EdgeLabels" | "EdgeLabelStyle" | "EdgeShapeFunction"
          | "GraphHighlightStyle"))
      && !matches!(replacement.as_ref(), Expr::List(_))
    {
      **replacement = Expr::List(vec![replacement.as_ref().clone()].into());
    }
  }
  if args.len() == 1 {
    return Ok(Expr::List(options.into()));
  }
  let wanted: Vec<String> = match &args[1] {
    Expr::Identifier(s) => vec![s.clone()],
    Expr::List(items) => {
      let mut out = Vec::with_capacity(items.len());
      for item in items {
        let Expr::Identifier(s) = item else {
          return Ok(original());
        };
        out.push(s.clone());
      }
      out
    }
    _ => return Ok(original()),
  };
  Ok(Expr::List(
    options
      .into_iter()
      .filter(|o| {
        matches!(o, Expr::Rule { pattern, .. }
          if matches!(pattern.as_ref(), Expr::Identifier(s)
            if wanted.contains(s)))
      })
      .collect(),
  ))
}

/// `EdgeTags[graph]` — the tag each edge carries, or `{}` when none do.
pub fn edge_tags_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let original = || unevaluated("EdgeTags", args);
  if args.len() != 1 {
    return Ok(original());
  }
  let Some((_, edges, _)) = graph_parts(&args[0]) else {
    return Ok(original());
  };
  let tags: Vec<Expr> = edges
    .iter()
    .filter_map(|edge| match edge {
      Expr::FunctionCall { name, args }
        if matches!(name.as_str(), "UndirectedEdge" | "DirectedEdge")
          && args.len() == 3 =>
      {
        Some(args[2].clone())
      }
      _ => None,
    })
    .collect();
  Ok(Expr::List(tags.into()))
}

/// The annotations every graph offers, in the order wolframscript lists them
/// for a graph that carries none of its own.
const BASE_GRAPH_PROPERTIES: [&str; 11] = [
  "GraphHighlight",
  "GraphHighlightStyle",
  "GraphLayout",
  "GraphStyle",
  "EdgeShapeFunction",
  "EdgeStyle",
  "VertexCoordinates",
  "VertexShapeFunction",
  "VertexShape",
  "VertexSize",
  "VertexStyle",
];

/// The annotations a graph only offers once it carries them. Every other
/// option — `VertexLabels`, `EdgeCapacity`, `ImageSize` and the rest — leaves
/// the whole-graph key list as it was.
const EXTRA_GRAPH_PROPERTIES: [&str; 2] = ["EdgeWeight", "VertexWeight"];

/// `PropertyList[graph]` — the annotations the graph offers. A graph that
/// carries a weight lists the whole set alphabetically; any other keeps
/// wolframscript's own order.
pub fn graph_property_list_ast(
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  let original = || unevaluated("PropertyList", args);
  if args.len() != 1 {
    return Ok(original());
  }
  let Some((_, _, options)) = graph_parts(&args[0]) else {
    return Ok(original());
  };
  let mut extra: Vec<String> = options
    .iter()
    .filter_map(|o| match o {
      Expr::Rule { pattern, .. } => match pattern.as_ref() {
        Expr::Identifier(s) if EXTRA_GRAPH_PROPERTIES.contains(&s.as_str()) => {
          Some(s.clone())
        }
        _ => None,
      },
      _ => None,
    })
    .collect();
  if extra.is_empty() {
    return Ok(Expr::List(
      BASE_GRAPH_PROPERTIES.iter().map(|p| id_expr(p)).collect(),
    ));
  }
  let mut names: Vec<String> = BASE_GRAPH_PROPERTIES
    .iter()
    .map(std::string::ToString::to_string)
    .collect();
  names.append(&mut extra);
  sort_property_names(&mut names);
  names.dedup();
  Ok(Expr::List(
    names.into_iter().map(Expr::Identifier).collect(),
  ))
}

/// `EdgeTaggedGraph[edges]` — a graph whose edges all carry a tag. An edge
/// written without one is tagged by how many copies of it have come before.
pub fn edge_tagged_graph_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let original = || unevaluated("EdgeTaggedGraph", args);
  if args.is_empty() {
    return Ok(original());
  }
  let (edges, options): (Vec<Expr>, Vec<Expr>) = match &args[0] {
    Expr::List(items) => (
      items.iter().cloned().collect(),
      args.iter().skip(1).cloned().collect(),
    ),
    _ => return Ok(original()),
  };
  let mut tagged: Vec<Expr> = Vec::with_capacity(edges.len());
  let mut seen: Vec<(String, usize)> = Vec::new();
  let mut vertices: Vec<Expr> = Vec::new();
  for edge in &edges {
    // An edge already written with a tag carries three arguments, which the
    // endpoint reader does not take.
    let plain = match edge {
      Expr::FunctionCall { name, args } if args.len() == 3 => {
        call(name.as_str(), vec![args[0].clone(), args[1].clone()])
      }
      other => other.clone(),
    };
    let Some((a, b, directed)) = edge_endpoints(&plain) else {
      return Ok(original());
    };
    for v in [&a, &b] {
      let key = expr_to_string(v);
      if !vertices
        .iter()
        .any(|existing| expr_to_string(existing) == key)
      {
        vertices.push((*v).clone());
      }
    }
    let head = edge_head(directed);
    // An edge already written with a tag keeps it.
    let existing_tag = match edge {
      Expr::FunctionCall { args, .. } if args.len() == 3 => {
        Some(args[2].clone())
      }
      _ => None,
    };
    let tag = existing_tag.unwrap_or_else(|| {
      let key = format!("{head}:{a:?}:{b:?}");
      let count = if let Some((_, n)) = seen.iter_mut().find(|(k, _)| *k == key)
      {
        *n += 1;
        *n
      } else {
        seen.push((key, 1));
        1
      };
      Expr::Integer(count as i128)
    });
    tagged.push(call(head, vec![a, b, tag]));
  }
  let mut graph_args =
    vec![Expr::List(vertices.into()), Expr::List(tagged.into())];
  graph_args.extend(options);
  Ok(call("Graph", graph_args))
}

/// `EdgeTaggedGraphQ[graph]` — whether every edge carries a tag.
pub fn edge_tagged_graph_q_ast(
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  let tagged = graph_parts(&args[0]).is_some_and(|(_, edges, _)| {
    !edges.is_empty()
      && edges.iter().all(|e| {
        matches!(e, Expr::FunctionCall { name, args }
          if matches!(name.as_str(), "UndirectedEdge" | "DirectedEdge")
            && args.len() == 3)
      })
  });
  Ok(bool_expr(tagged))
}

/// Corners of a regular `n`-gon of circumradius `r` centered at `(x, y)`,
/// with the first corner at angle `PI/2 + rotation` (pointing up).
fn regular_polygon_points(
  x: f64,
  y: f64,
  r: f64,
  n: u32,
  rotation: f64,
) -> Vec<(f64, f64)> {
  (0..n)
    .map(|k| {
      let ang = std::f64::consts::FRAC_PI_2
        + rotation
        + f64::from(k) * std::f64::consts::TAU / f64::from(n);
      (x + r * ang.cos(), y + r * ang.sin())
    })
    .collect()
}

/// Decodes a Graph6 document (one graph per line, optional `>>graph6<<`
/// header) into `(vertex count, edges)` per graph. Edges are 1-based and
/// listed column by column, as in the format's upper-triangle bit vector.
pub fn decode_graph6(text: &str) -> Option<Vec<(usize, Vec<(usize, usize)>)>> {
  let mut graphs = Vec::new();
  for line in text.lines() {
    let line = line.trim();
    if line.is_empty() {
      continue;
    }
    let line = line.strip_prefix(">>graph6<<").unwrap_or(line);
    let bytes = line.as_bytes();
    if bytes.iter().any(|b| !(63..=126).contains(b)) {
      return None;
    }
    let (n, rest) = if bytes.first() == Some(&126) {
      if bytes.len() < 4 {
        return None;
      }
      let n = bytes[1..4]
        .iter()
        .fold(0usize, |acc, b| (acc << 6) | (*b - 63) as usize);
      (n, &bytes[4..])
    } else {
      ((*bytes.first()? - 63) as usize, &bytes[1..])
    };
    let bit_count = n * n.saturating_sub(1) / 2;
    if rest.len() * 6 < bit_count {
      return None;
    }
    let mut edges = Vec::new();
    let mut k = 0;
    for j in 1..n {
      for i in 0..j {
        if (rest[k / 6] - 63) >> (5 - k % 6) & 1 == 1 {
          edges.push((i + 1, j + 1));
        }
        k += 1;
      }
    }
    graphs.push((n, edges));
  }
  Some(graphs)
}

/// Fruchterman-Reingold layout of `n` vertices in `dim` dimensions, with a
/// deterministic start so repeated runs give the same picture. Coordinates
/// are centered and scaled to fit the cube [-1, 1]^dim.
fn force_layout_nd(
  n: usize,
  edges: &[(usize, usize)],
  dim: usize,
) -> Vec<Vec<f64>> {
  if n == 0 {
    return vec![];
  }
  if n == 1 {
    return vec![vec![0.0; dim]];
  }
  // Spread the start over a sphere/circle with the golden-angle spiral.
  let golden_angle = PI * (3.0 - 5.0_f64.sqrt());
  let mut pos: Vec<Vec<f64>> = (0..n)
    .map(|i| {
      let t = (i as f64 + 0.5) / n as f64;
      let angle = i as f64 * golden_angle;
      if dim == 2 {
        let r = t.sqrt();
        vec![r * angle.cos(), r * angle.sin()]
      } else {
        let z = 1.0 - 2.0 * t;
        let r = (1.0 - z * z).sqrt();
        vec![r * angle.cos(), r * angle.sin(), z]
      }
    })
    .collect();

  let k = (2.0_f64.powi(dim as i32) / n as f64).powf(1.0 / dim as f64);
  let iterations = 150;
  let mut temp = 0.2;
  let cool = (0.005_f64 / temp).powf(1.0 / iterations as f64);
  for _ in 0..iterations {
    let mut disp = vec![vec![0.0; dim]; n];
    for i in 0..n {
      for j in (i + 1)..n {
        let delta: Vec<f64> = (0..dim).map(|c| pos[i][c] - pos[j][c]).collect();
        let d = delta.iter().map(|x| x * x).sum::<f64>().sqrt().max(1e-4);
        let force = k * k / d;
        for c in 0..dim {
          disp[i][c] += delta[c] / d * force;
          disp[j][c] -= delta[c] / d * force;
        }
      }
    }
    for &(a, b) in edges {
      if a == b {
        continue;
      }
      let delta: Vec<f64> = (0..dim).map(|c| pos[a][c] - pos[b][c]).collect();
      let d = delta.iter().map(|x| x * x).sum::<f64>().sqrt().max(1e-4);
      let force = d * d / k;
      for c in 0..dim {
        disp[a][c] -= delta[c] / d * force;
        disp[b][c] += delta[c] / d * force;
      }
    }
    for i in 0..n {
      let len = disp[i].iter().map(|x| x * x).sum::<f64>().sqrt().max(1e-9);
      let step = len.min(temp);
      for c in 0..dim {
        pos[i][c] += disp[i][c] / len * step;
      }
    }
    temp *= cool;
  }

  // Center and scale into [-1, 1]^dim.
  for c in 0..dim {
    let mean = pos.iter().map(|p| p[c]).sum::<f64>() / n as f64;
    for p in &mut pos {
      p[c] -= mean;
    }
  }
  let extent = pos
    .iter()
    .flat_map(|p| p.iter())
    .fold(0.0_f64, |m, x| m.max(x.abs()))
    .max(1e-9);
  for p in &mut pos {
    for x in p.iter_mut() {
      *x /= extent;
    }
  }
  pos
}

/// Vertex coordinates (in `VertexList` order) of the graph given as a list
/// of edges or a `Graph`, laid out in `dim` dimensions. This is what
/// `GraphUtilities\`GraphCoordinates[3D]` and `GraphPlot3D` draw from.
pub(crate) fn graph_coordinates(
  graph_input: &Expr,
  dim: usize,
) -> Result<Option<GraphCoordinates>, InterpreterError> {
  // A square matrix (`{{0, 1}, {1, 0}}`) is the graph's adjacency matrix,
  // which `GraphPlot3D` takes directly, as `GraphPlot` does.
  let matrix_graph = match graph_input {
    Expr::List(rows)
      if !rows.is_empty()
        && rows.iter().all(|r| matches!(r, Expr::List(_))) =>
    {
      adjacency_matrix_to_graph(None, rows, false)
    }
    _ => None,
  };
  let from_matrix = matrix_graph.is_some();
  let graph = crate::evaluator::evaluate_expr_to_expr(&call1(
    "Graph",
    matrix_graph.unwrap_or_else(|| graph_input.clone()),
  ))?;
  let Expr::FunctionCall { name, args } = &graph else {
    return Ok(None);
  };
  let (Some(Expr::List(vertices)), Some(Expr::List(raw_edges)), "Graph") =
    (args.first(), args.get(1), name.as_str())
  else {
    return Ok(None);
  };
  let (digraph, _) = build_digraph(vertices, raw_edges);
  let edges: Vec<(usize, usize)> = digraph
    .edge_references()
    .map(|e| (e.source().index(), e.target().index()))
    .collect();
  // A rule `a -> b` of an edge list is an undirected edge to the plot,
  // though `Graph` reads it as a `DirectedEdge`; so is an entry of an
  // adjacency matrix, symmetric or not (`DirectedEdges -> True` makes
  // either directed).
  let rule_list = matches!(graph_input, Expr::List(items)
    if items.iter().any(|e| matches!(e, Expr::Rule { .. })));
  let directed = !rule_list
    && !from_matrix
    && raw_edges.iter().any(
      |e| matches!(e, Expr::FunctionCall { name, .. } if name == "DirectedEdge"),
    );
  let mut coords = force_layout_nd(vertices.len(), &edges, dim);
  if dim == 3 {
    align_principal_axes(&mut coords);
  }
  scale_to_unit_edge_length(&mut coords, &edges);
  Ok(Some(GraphCoordinates {
    vertices: vertices.to_vec(),
    edges,
    coords,
    directed,
  }))
}

/// A graph laid out by [`graph_coordinates`].
pub(crate) struct GraphCoordinates {
  /// The vertices, in `VertexList` order.
  vertices: Vec<Expr>,
  /// Each edge as a pair of indices into `vertices`.
  edges: Vec<(usize, usize)>,
  /// The position of each vertex.
  coords: Vec<Vec<f64>>,
  /// Whether the edges are `DirectedEdge`s (from a directed `Graph` or a
  /// nonsymmetric adjacency matrix), not undirected.
  directed: bool,
}

/// Turns a centered 3D layout so its widest spread lies along x, the next
/// along y and the least along z (its principal axes). The spring
/// embedding's own orientation is arbitrary; this way a long graph such as
/// a path stretches across the picture from the default `ViewPoint`, as
/// Wolfram draws it, instead of possibly standing upright. Each axis points
/// the way the first vertex that is off it lies on its negative side, and
/// the turn is a rotation (no mirroring).
fn align_principal_axes(coords: &mut [Vec<f64>]) {
  if coords.len() < 2 || coords.iter().any(|p| p.len() != 3) {
    return;
  }
  let mut cov = [[0.0_f64; 3]; 3];
  for p in coords.iter() {
    for i in 0..3 {
      for j in 0..3 {
        cov[i][j] += p[i] * p[j];
      }
    }
  }
  let (values, vectors) = symmetric_eigen3(cov);
  let mut order = [0usize, 1, 2];
  order.sort_by(|&a, &b| values[b].total_cmp(&values[a]));
  let mut axes: Vec<[f64; 3]> = order
    .iter()
    .map(|&k| [vectors[0][k], vectors[1][k], vectors[2][k]])
    .collect();
  let dot = |a: &[f64; 3], b: &[f64]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  for axis in axes.iter_mut().take(2) {
    if let Some(p) = coords.iter().find(|p| dot(axis, p).abs() > 1e-9)
      && dot(axis, p) > 0.0
    {
      *axis = axis.map(|x| -x);
    }
  }
  // The third axis completes a right-handed frame.
  let (a, b) = (axes[0], axes[1]);
  axes[2] = [
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0],
  ];
  for p in coords.iter_mut() {
    let q = [dot(&axes[0], p), dot(&axes[1], p), dot(&axes[2], p)];
    p.copy_from_slice(&q);
  }
}

/// Eigenvalues and eigenvectors (the columns of the matrix) of a symmetric
/// 3×3 matrix, by cyclic Jacobi rotations.
fn symmetric_eigen3(mut a: [[f64; 3]; 3]) -> ([f64; 3], [[f64; 3]; 3]) {
  let mut v = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
  for _ in 0..50 {
    let off = a[0][1].abs() + a[0][2].abs() + a[1][2].abs();
    if off < 1e-15 {
      break;
    }
    for (p, q) in [(0, 1), (0, 2), (1, 2)] {
      if a[p][q].abs() < 1e-300 {
        continue;
      }
      let theta = (a[q][q] - a[p][p]) / (2.0 * a[p][q]);
      let t = theta.signum() / (theta.abs() + (theta * theta + 1.0).sqrt());
      let t = if theta == 0.0 { 1.0 } else { t };
      let c = 1.0 / (t * t + 1.0).sqrt();
      let s = t * c;
      for k in 0..3 {
        let (akp, akq) = (a[k][p], a[k][q]);
        a[k][p] = c * akp - s * akq;
        a[k][q] = s * akp + c * akq;
      }
      for k in 0..3 {
        let (apk, aqk) = (a[p][k], a[q][k]);
        a[p][k] = c * apk - s * aqk;
        a[q][k] = s * apk + c * aqk;
      }
      for row in &mut v {
        let (vp, vq) = (row[p], row[q]);
        row[p] = c * vp - s * vq;
        row[q] = s * vp + c * vq;
      }
    }
  }
  ([a[0][0], a[1][1], a[2][2]], v)
}

/// Scales a layout about the origin so its edges are 1 long on average,
/// the scale of Wolfram's spring embeddings (a `GraphPlot` of a 30-cycle
/// has unit edges). Primitives of a fixed size drawn at the vertices — a
/// legacy `VertexRenderingFunction -> (Sphere[#1, 0.1] &)` — then keep the
/// proportions they have in Wolfram's picture however many vertices the
/// graph has, instead of swelling into one blob as the layout is squeezed
/// into a unit box. A graph without (non-loop) edges is left as it is.
fn scale_to_unit_edge_length(
  coords: &mut [Vec<f64>],
  edges: &[(usize, usize)],
) {
  let lengths: Vec<f64> = edges
    .iter()
    .filter(|(a, b)| a != b)
    .map(|&(a, b)| {
      coords[a]
        .iter()
        .zip(&coords[b])
        .map(|(p, q)| (p - q) * (p - q))
        .sum::<f64>()
        .sqrt()
    })
    .collect();
  if lengths.is_empty() {
    return;
  }
  let mean = lengths.iter().sum::<f64>() / lengths.len() as f64;
  if !mean.is_finite() || mean <= 1e-12 {
    return;
  }
  for x in coords.iter_mut().flat_map(|p| p.iter_mut()) {
    *x /= mean;
  }
}

/// Options of `GraphPlot3D` that steer the graph drawing rather than the
/// `Graphics3D` it produces.
const GRAPH_PLOT_ONLY_OPTIONS: &[&str] = &[
  "DirectedEdges",
  "EdgeLabeling",
  "EdgeRenderingFunction",
  "EdgeShapeFunction",
  "Method",
  "MultiedgeStyle",
  "PackingMethod",
  "PlotStyle",
  "SelfLoopStyle",
  "VertexCoordinateRules",
  "VertexLabeling",
  "VertexLabels",
  "VertexRenderingFunction",
  "VertexShapeFunction",
];

/// `GraphPlot[{{u -> v, label}, …}]` (and the other graph plots) give each
/// edge as a pair of the edge and its label. Splits such a list into the
/// plain edge list and the `edge -> label` rules, in the order given; `None`
/// when the input is not such a list.
pub(crate) fn split_labeled_edges(input: &Expr) -> Option<(Expr, Vec<Expr>)> {
  let Expr::List(items) = input else {
    return None;
  };
  let pairs: Vec<(&Expr, &Expr)> = items
    .iter()
    .map(|it| match it {
      Expr::List(p) if p.len() == 2 && edge_endpoints(&p[0]).is_some() => {
        Some((&p[0], &p[1]))
      }
      _ => None,
    })
    .collect::<Option<_>>()?;
  if pairs.is_empty() {
    return None;
  }
  let edges = pairs.iter().map(|(e, _)| (*e).clone()).collect();
  let labels = pairs
    .iter()
    .map(|(e, l)| Expr::Rule {
      pattern: Box::new((*e).clone()),
      replacement: Box::new((*l).clone()),
    })
    .collect();
  Some((Expr::List(edges), labels))
}

/// `GraphPlot3D[edges]`: the graph drawn the way wolframscript draws it, a
/// `GraphicsComplex` over the vertex positions holding one tube per edge
/// (`Arrow[Tube[{{i, j}, …}], r]`, the vertex pairs sorted) and a sphere
/// per vertex, both of radius `r` = 1/40 of the mean edge length.
///
/// `edge_labels` are the `edge -> label` rules of a `{{u -> v, label}, …}`
/// input (see [`split_labeled_edges`]): each label is written at the middle
/// of its edge, or handed to a legacy `EdgeRenderingFunction` as its third
/// argument, which then draws it itself (as in `GraphPlot`).
pub(crate) fn graph_plot3d_ast(
  graph_input: &Expr,
  options: &[Expr],
  edge_labels: &[Expr],
) -> Result<Option<Expr>, InterpreterError> {
  let Some(GraphCoordinates {
    vertices,
    edges,
    coords,
    directed,
  }) = graph_coordinates(graph_input, 3)?
  else {
    return Ok(None);
  };
  let option = |name: &str| {
    options.iter().rev().find_map(|o| match o {
      Expr::Rule {
        pattern,
        replacement,
      }
      | Expr::RuleDelayed {
        pattern,
        replacement,
      } if matches!(pattern.as_ref(), Expr::Identifier(n) if n == name) => {
        Some(replacement.as_ref().clone())
      }
      _ => None,
    })
  };
  // `VertexLabeling -> True` (or the modern `VertexLabels -> Automatic`
  // or `"Name"`) puts each vertex's name next to it.
  let labeling = matches!(
    option("VertexLabeling"),
    Some(Expr::Identifier(ref s)) if s == "True"
  ) || matches!(
    option("VertexLabels"),
    Some(Expr::Identifier(ref s)) if s == "Automatic"
  ) || matches!(option("VertexLabels"), Some(Expr::String(ref s)) if s == "Name");
  // The modern `VertexShapeFunction -> f` draws vertex `v` at `p` as
  // `f[p, v, {d, d, d}]`, `d` the default sphere's diameter, and
  // `EdgeShapeFunction -> f` the edge from `u` to `v` as
  // `f[{pu, pv}, u -> v]` (`DirectedEdge` or `UndirectedEdge`); `None`
  // leaves them out. The legacy rendering functions take precedence.
  let shape_function = |name: &str| match option(name) {
    Some(Expr::Identifier(ref s)) if s == "None" => Some(None),
    Some(Expr::Identifier(ref s)) if s == "Automatic" => None,
    // A named shape (`"Sphere"`, `"Tube"`) keeps the default drawing.
    Some(Expr::String(_) | Expr::List(_)) | None => None,
    Some(f) => Some(Some(f)),
  };
  let vertex_shape = shape_function("VertexShapeFunction");
  let edge_shape = shape_function("EdgeShapeFunction");
  // `VertexRenderingFunction -> None` leaves the spheres out, a function
  // `f` draws vertex `v` at `p` as `f[p, v]`, and `Automatic` keeps the
  // default sphere.
  let vertex_render = match option("VertexRenderingFunction") {
    Some(Expr::Identifier(ref s)) if s == "None" => Some(VertexRender::Hidden),
    Some(Expr::Identifier(ref s)) if s == "Automatic" => None,
    Some(f) => Some(VertexRender::Func(f)),
    None => None,
  };
  // `EdgeRenderingFunction -> f` (the legacy edge option) draws the edge
  // from `u` to `v` as `f[{pu, pv}, {u, v}]` in place of its tube, and
  // `None` leaves the edges out; `Automatic` keeps the tubes.
  let edge_render = match option("EdgeRenderingFunction") {
    Some(Expr::Identifier(ref s)) if s == "None" => Some(EdgeShape::Hidden),
    Some(Expr::Identifier(ref s)) if s == "Automatic" => None,
    Some(f) => Some(EdgeShape::Func(f)),
    None => match &edge_shape {
      Some(None) => Some(EdgeShape::Hidden),
      _ => None,
    },
  };
  let point =
    |i: usize| Expr::List(coords[i].iter().map(|&x| Expr::Real(x)).collect());
  let mut pairs: Vec<(usize, usize)> = edges
    .iter()
    .filter(|(a, b)| a != b)
    .map(|&(a, b)| (a.min(b), a.max(b)))
    .collect();
  pairs.sort_unstable();
  pairs.dedup();
  // The direction each drawn edge was first given in, which a rendering
  // function sees through the order of its points and vertex names.
  let oriented = |&(a, b): &(usize, usize)| {
    edges
      .iter()
      .copied()
      .find(|&e| e == (a, b) || e == (b, a))
      .unwrap_or((a, b))
  };
  // The label of the drawn edge joining `a` and `b`: the first one given
  // for an edge between them, in either direction.
  let vertex_index = |v: &Expr| {
    vertices
      .iter()
      .position(|w| crate::evaluator::pattern_matching::expr_equal(w, v))
  };
  let label_of = |&(a, b): &(usize, usize)| {
    edge_labels.iter().find_map(|rule| match rule {
      Expr::Rule {
        pattern,
        replacement,
      } => {
        let (u, v, _) = edge_endpoints(pattern)?;
        let (u, v) = (vertex_index(&u)?, vertex_index(&v)?);
        ((u, v) == (a, b) || (u, v) == (b, a))
          .then(|| replacement.as_ref().clone())
      }
      _ => None,
    })
  };
  let mean_length = if pairs.is_empty() {
    1.0
  } else {
    pairs
      .iter()
      .map(|&(a, b)| {
        coords[a]
          .iter()
          .zip(&coords[b])
          .map(|(p, q)| (p - q) * (p - q))
          .sum::<f64>()
          .sqrt()
      })
      .sum::<f64>()
      / pairs.len() as f64
  };
  let radius = Expr::Real(mean_length / 40.0);
  let int = |i: usize| Expr::Integer(i as i128 + 1);
  let tube = call(
    "Tube",
    vec![Expr::List(
      pairs
        .iter()
        .map(|&(a, b)| Expr::List(vec![int(a), int(b)].into()))
        .collect(),
    )],
  );
  let hue = |s: f64, b: f64| {
    call1(
      "Directive",
      call("Hue", vec![Expr::Real(0.6), Expr::Real(s), Expr::Real(b)]),
    )
  };
  let option = |key: &str| {
    options.iter().rev().find_map(|o| match o {
      Expr::Rule {
        pattern,
        replacement,
      }
      | Expr::RuleDelayed {
        pattern,
        replacement,
      } if matches!(pattern.as_ref(), Expr::Identifier(n) if n == key) => {
        Some(replacement.as_ref().clone())
      }
      _ => None,
    })
  };
  let not_automatic =
    |e: &Expr| !matches!(e, Expr::Identifier(s) if s == "Automatic");
  // `EdgeStyle -> s`, else `PlotStyle -> s`, restyles the edge tubes.
  let edge_directive = option("EdgeStyle")
    .filter(not_automatic)
    .or_else(|| option("PlotStyle").filter(not_automatic))
    .map_or_else(|| hue(0.2, 0.8), |s| call1("Directive", s));
  let edge_group = match (&edge_render, &edge_shape) {
    // `EdgeShapeFunction -> f` sees the edge itself: a `DirectedEdge` the
    // way it was given, an `UndirectedEdge` (which a rule `a -> b` of an
    // edge list becomes) in vertex order, as `GraphPlot` passes it.
    (None, Some(Some(f))) => {
      let directed = directed
        || matches!(
          option("DirectedEdges"),
          Some(Expr::Identifier(ref s)) if s == "True"
        );
      let head = if directed {
        "DirectedEdge"
      } else {
        "UndirectedEdge"
      };
      let mut group = vec![edge_directive];
      group.extend(pairs.iter().map(|pair| {
        let (a, b) = if directed { oriented(pair) } else { *pair };
        call(
          "Apply",
          vec![
            f.clone(),
            Expr::List(
              vec![
                Expr::List(vec![point(a), point(b)].into()),
                call(head, vec![vertices[a].clone(), vertices[b].clone()]),
              ]
              .into(),
            ),
          ],
        )
      }));
      Some(Expr::List(group.into()))
    }
    (None, _) => Some(Expr::List(
      vec![
        edge_directive,
        call1("Arrowheads", Expr::Real(0.0)),
        Expr::List(vec![call("Arrow", vec![tube, radius.clone()])].into()),
      ]
      .into(),
    )),
    (Some(EdgeShape::Func(f)), _) => {
      let mut group = vec![edge_directive];
      group.extend(pairs.iter().map(|pair| {
        let (a, b) = oriented(pair);
        let mut fargs = vec![
          Expr::List(vec![point(a), point(b)].into()),
          Expr::List(vec![vertices[a].clone(), vertices[b].clone()].into()),
        ];
        fargs.extend(label_of(pair));
        call("Apply", vec![f.clone(), Expr::List(fargs.into())])
      }));
      Some(Expr::List(group.into()))
    }
    (Some(_), _) => None,
  };
  let mut vertex_group = vec![call(
    "Directive",
    vec![call(
      "Hue",
      vec![Expr::Real(0.6), Expr::Real(0.6), Expr::Integer(1)],
    )],
  )];
  match &vertex_render {
    None => match &vertex_shape {
      Some(None) => vertex_group.clear(),
      Some(Some(f)) => {
        let diameter = Expr::Real(mean_length / 20.0);
        let size = Expr::List(vec![diameter; 3].into());
        vertex_group.extend((0..coords.len()).map(|i| {
          call(
            "Apply",
            vec![
              f.clone(),
              Expr::List(
                vec![point(i), vertices[i].clone(), size.clone()].into(),
              ),
            ],
          )
        }));
      }
      None => vertex_group.extend(
        (0..coords.len()).map(|i| call("Sphere", vec![int(i), radius.clone()])),
      ),
    },
    Some(VertexRender::Hidden) => vertex_group.clear(),
    Some(VertexRender::Func(f)) => {
      vertex_group.extend((0..coords.len()).map(|i| {
        Expr::FunctionCall {
          name: "Apply".into(),
          args: vec![
            f.clone(),
            Expr::List(vec![point(i), vertices[i].clone()].into()),
          ]
          .into(),
        }
      }));
    }
  }
  // A legacy `EdgeRenderingFunction` is handed the label and draws it
  // itself; otherwise the label goes at the middle of its edge.
  let edge_label_group: Vec<Expr> =
    if matches!(edge_render, Some(EdgeShape::Func(_) | EdgeShape::Hidden)) {
      Vec::new()
    } else {
      pairs
        .iter()
        .filter_map(|pair| {
          let label = label_of(pair)?;
          let (a, b) = *pair;
          let middle = Expr::List(
            coords[a]
              .iter()
              .zip(&coords[b])
              .map(|(p, q)| Expr::Real(f64::midpoint(*p, *q)))
              .collect(),
          );
          Some(call(
            "Text",
            vec![call("Style", vec![label, Expr::Integer(10)]), middle],
          ))
        })
        .collect()
    };
  let mut groups: Vec<Expr> = edge_group.into_iter().collect();
  if !vertex_group.is_empty() {
    groups.push(Expr::List(vertex_group.into()));
  }
  if !edge_label_group.is_empty() {
    let mut group = vec![call1("GrayLevel", Expr::Integer(0))];
    group.extend(edge_label_group);
    groups.push(Expr::List(group.into()));
  }
  if labeling {
    let mut label_group = vec![call1("GrayLevel", Expr::Integer(0))];
    label_group.extend((0..coords.len()).map(|i| {
      call(
        "Text",
        vec![
          call("Style", vec![vertices[i].clone(), Expr::Integer(10)]),
          int(i),
          Expr::List(vec![Expr::Integer(-1), Expr::Integer(-1)].into()),
        ],
      )
    }));
    groups.push(Expr::List(label_group.into()));
  }
  let complex = call(
    "GraphicsComplex",
    vec![
      Expr::List((0..coords.len()).map(point).collect()),
      Expr::List(groups.into()),
    ],
  );
  // The graph-drawing options shape the picture above; the rest are
  // `Graphics3D` options, which wolframscript hands over sorted by name and
  // completed by its own defaults: no bounding box, a shrink-wrapped box
  // style, traditional formatting and a gray directional-plus-point
  // lighting.
  let rule = |name: &str, value: Expr| Expr::Rule {
    pattern: Box::new(Expr::Identifier(name.into())),
    replacement: Box::new(value),
  };
  let mut picture_options: Vec<(String, Expr)> = Vec::new();
  for o in options {
    let (Expr::Rule {
      pattern,
      replacement,
    }
    | Expr::RuleDelayed {
      pattern,
      replacement,
    }) = o
    else {
      continue;
    };
    let Expr::Identifier(n) = pattern.as_ref() else {
      continue;
    };
    if GRAPH_PLOT_ONLY_OPTIONS.contains(&n.as_str()) {
      continue;
    }
    picture_options.retain(|(m, _)| m != n);
    picture_options.push((n.clone(), replacement.as_ref().clone()));
  }
  // `PlotStyle` and `BaseStyle` merge with the box style into one
  // canonically sorted `BaseStyle` list.
  let as_items = |e: &Expr| match e {
    Expr::List(items) => items.to_vec(),
    other => vec![other.clone()],
  };
  let mut styles: Vec<Expr> = Vec::new();
  if let Some(plot_style) = option("PlotStyle") {
    styles.extend(as_items(&plot_style));
  }
  if let Some(pos) = picture_options.iter().position(|(n, _)| n == "BaseStyle")
  {
    styles.extend(as_items(&picture_options.remove(pos).1));
  }
  styles.push(
    crate::syntax::string_to_expr(
      "Graphics3DBoxOptions -> {Method -> {\"ShrinkWrap\" -> True}}",
    )
    .expect("valid input"),
  );
  let styles = crate::evaluator::evaluate_expr_to_expr(&call(
    "Union",
    vec![Expr::List(styles.into())],
  ))?;
  picture_options.push(("BaseStyle".to_string(), styles));
  let gray = |level: f64| call1("GrayLevel", Expr::Real(level));
  let image_scaled = |p: [i128; 3]| {
    call1(
      "ImageScaled",
      Expr::List(p.iter().map(|&x| Expr::Integer(x)).collect()),
    )
  };
  let defaults = [
    ("Boxed", Expr::Identifier("False".into())),
    ("FormatType", Expr::Identifier("TraditionalForm".into())),
    (
      "Lighting",
      Expr::List(
        vec![
          Expr::List(
            vec![str_expr("Directional"), gray(0.7), image_scaled([1, 1, 0])]
              .into(),
          ),
          Expr::List(
            vec![
              str_expr("Point"),
              gray(0.9),
              image_scaled([0, 0, 0]),
              Expr::List(
                vec![Expr::Integer(0), Expr::Integer(0), Expr::Real(0.07)]
                  .into(),
              ),
            ]
            .into(),
          ),
        ]
        .into(),
      ),
    ),
  ];
  for (name, value) in defaults {
    if !picture_options.iter().any(|(n, _)| n == name) {
      picture_options.push((name.to_string(), value));
    }
  }
  crate::functions::list_helpers_ast::sort_by_tolerant(
    &mut picture_options,
    |(a, _), (b, _)| {
      let ord = crate::functions::list_helpers_ast::compare_exprs(
        &Expr::Identifier(a.clone()),
        &Expr::Identifier(b.clone()),
      );
      0.cmp(&ord)
    },
  );
  // The options follow the primitives one by one, as in Wolfram's result.
  let args: Vec<Expr> = std::iter::once(complex)
    .chain(picture_options.into_iter().map(|(n, v)| rule(&n, v)))
    .collect();
  Ok(Some(crate::evaluator::evaluate_expr_to_expr(&call(
    "Graphics3D",
    args,
  ))?))
}
