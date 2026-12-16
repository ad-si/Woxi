use super::*;
use crate::functions::expr_form::{ExprForm, decompose_expr};
use crate::functions::graphics::graphics_ast;
use std::collections::HashMap;

/// A node in the expression tree
struct TreeNode {
  label: String,
  children: Vec<Self>,
}

/// Recursively build a tree from an expression, respecting an optional depth limit.
fn build_tree(
  expr: &Expr,
  max_depth: Option<usize>,
  current_depth: usize,
) -> TreeNode {
  // If we've reached the max depth, show the expression as a leaf
  if let Some(max) = max_depth
    && current_depth >= max
  {
    return TreeNode {
      label: expr_to_string(expr),
      children: vec![],
    };
  }

  match decompose_expr(expr) {
    ExprForm::Atom(label) => TreeNode {
      label,
      children: vec![],
    },
    ExprForm::Composite { head, children } => TreeNode {
      label: head,
      children: children
        .iter()
        .map(|c| build_tree(c, max_depth, current_depth + 1))
        .collect(),
    },
  }
}

/// Positioned node after layout
struct LayoutNode {
  x: f64,
  y: f64,
  label: String,
  children_indices: Vec<usize>,
}

/// Maximum full box width across all nodes in the tree
fn max_node_box_width(
  node: &TreeNode,
  char_width: f64,
  box_padding: f64,
) -> f64 {
  let self_width = node.label.len() as f64 * char_width + 2.0 * box_padding;
  let child_max = node
    .children
    .iter()
    .map(|c| max_node_box_width(c, char_width, box_padding))
    .fold(0.0_f64, f64::max);
  self_width.max(child_max)
}

/// Lay the tree out in layers one unit apart, the way Wolfram's
/// `TreeForm` does: each subtree is packed as far left as its contour
/// allows — every node at least `sep` right of the nodes already placed
/// on its layer — and a parent sits midway between its first and last
/// child. A shallow sibling thus stays next to its neighbor instead of
/// waiting for the leaves of a deeper subtree.
/// Returns the nodes in pre-order, the root first.
fn layout_tree(root: &TreeNode, sep: f64) -> Vec<LayoutNode> {
  let mut placed = place_subtree(root, sep).nodes;
  for (depth, node) in &mut placed {
    node.y = -(*depth as f64);
  }
  placed.into_iter().map(|(_, node)| node).collect()
}

/// A laid-out subtree, its root at `x = 0`: its nodes in pre-order with
/// their depth below the subtree root, and the leftmost and rightmost `x`
/// on each of its layers.
struct PlacedSubtree {
  nodes: Vec<(usize, LayoutNode)>,
  left: Vec<f64>,
  right: Vec<f64>,
}

fn place_subtree(node: &TreeNode, sep: f64) -> PlacedSubtree {
  let mut nodes = vec![(
    0,
    LayoutNode {
      x: 0.0,
      y: 0.0,
      label: node.label.clone(),
      children_indices: vec![],
    },
  )];
  let mut left: Vec<f64> = Vec::new();
  let mut right: Vec<f64> = Vec::new();
  let mut child_xs: Vec<f64> = Vec::new();
  for child in &node.children {
    let sub = place_subtree(child, sep);
    // The leftmost shift keeping every layer `sep` clear of the
    // siblings already placed.
    let shift = if child_xs.is_empty() {
      0.0
    } else {
      right
        .iter()
        .zip(&sub.left)
        .map(|(r, l)| r + sep - l)
        .fold(f64::NEG_INFINITY, f64::max)
    };
    let offset = nodes.len();
    nodes[0].1.children_indices.push(offset);
    child_xs.push(shift);
    for (depth, mut n) in sub.nodes {
      n.x += shift;
      for c in &mut n.children_indices {
        *c += offset;
      }
      nodes.push((depth + 1, n));
    }
    for (k, (l, r)) in sub.left.iter().zip(&sub.right).enumerate() {
      if k < left.len() {
        left[k] = left[k].min(l + shift);
        right[k] = right[k].max(r + shift);
      } else {
        left.push(l + shift);
        right.push(r + shift);
      }
    }
  }
  // Center the parent over its first and last child, at `x = 0`.
  let center = match (child_xs.first(), child_xs.last()) {
    (Some(first), Some(last)) => f64::midpoint(*first, *last),
    _ => 0.0,
  };
  for (_, n) in nodes.iter_mut().skip(1) {
    n.x -= center;
  }
  left
    .iter_mut()
    .chain(right.iter_mut())
    .for_each(|x| *x -= center);
  left.insert(0, 0.0);
  right.insert(0, 0.0);
  PlacedSubtree { nodes, left, right }
}

/// Implementation of TreeForm[expr] and TreeForm[expr, maxDepth].
/// Generates a tree diagram rendered as Graphics primitives.
pub fn tree_form_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.is_empty() {
    return Ok(call0("TreeForm"));
  }

  let expr = &args[0];

  // Parse optional max depth
  let max_depth = if args.len() >= 2 {
    match &args[1] {
      Expr::Integer(n) if *n > 0 => Some(*n as usize),
      _ => None,
    }
  } else {
    None
  };

  // Build the tree from the expression
  let tree = build_tree(expr, max_depth, 0);

  // Box sizing constants (in coordinate units)
  let box_half_height = 0.18;
  let char_width = 0.09; // approximate width per character
  let box_padding = 0.08; // horizontal padding around text

  let box_half_width = |label: &str| -> f64 {
    let text_width = label.len() as f64 * char_width;
    text_width / 2.0 + box_padding
  };

  // Compute adaptive leaf spacing: ensure no box overlap at any depth level
  let max_bw = max_node_box_width(&tree, char_width, box_padding);
  let leaf_step = (max_bw + 0.1).max(1.0);

  // If it's just a single atom (no children), still show it as a node
  let layout = layout_tree(&tree, leaf_step);

  if layout.is_empty() {
    return Ok(unevaluated("TreeForm", args));
  }

  // Compute coordinate-space bounding box (including box extents)
  let coord_x_min = layout
    .iter()
    .map(|n| n.x - box_half_width(&n.label))
    .fold(f64::INFINITY, f64::min);
  let coord_x_max = layout
    .iter()
    .map(|n| n.x + box_half_width(&n.label))
    .fold(f64::NEG_INFINITY, f64::max);
  let coord_w = (coord_x_max - coord_x_min).max(0.01);

  // graphics_ast adds 4% padding on each side, so effective range is ~1.08x
  let padded_w = coord_w * 1.08;

  // Compute the font-size that fits within the smallest box at a given image width.
  // For monospace text: char_pixel_width ≈ 0.6 * font_size
  // For a label of length L in a box of coordinate width (L*cw + 2*bp):
  //   text_px = L * 0.6 * fs
  //   box_px  = (L*cw + 2*bp) * pixels_per_unit
  //   Need: text_px <= box_px
  //   => fs <= (cw + 2*bp/L) * ppu / 0.6
  // The worst case is the longest label (largest L), approaching fs <= cw * ppu / 0.6.
  let char_px_ratio = 0.6_f64;
  let max_label_len = layout
    .iter()
    .map(|n| n.label.len())
    .max()
    .unwrap_or(1)
    .max(1) as f64;
  let effective_cw = char_width + 2.0 * box_padding / max_label_len;

  // Determine image width so text at font-size 10-14 fits in boxes
  let base_width = 360.0_f64;
  let ppu_at_base = base_width / padded_w;
  let max_fs_at_base = effective_cw * ppu_at_base / char_px_ratio;

  let min_fs = 10.0_f64;
  let max_fs = 14.0_f64;

  let (image_width, font_size) = if max_fs_at_base >= max_fs {
    // At 360px, font-size 14 fits comfortably
    (360_i64, max_fs)
  } else if max_fs_at_base >= min_fs {
    // At 360px, use the largest font-size that fits
    (360, max_fs_at_base)
  } else {
    // Need wider image; scale up so font-size reaches min_fs
    let scale = min_fs / max_fs_at_base;
    let needed_w = (base_width * scale).ceil() as i64;
    let clamped_w = needed_w.min(800);
    let actual_fs = max_fs_at_base * (clamped_w as f64 / base_width);
    (clamped_w, actual_fs.min(max_fs))
  };

  // A user-supplied `ImageSize` (number or `{w, h}`) overrides the computed
  // width. Wolfram scales the whole tree picture to it, labels included, so
  // they keep fitting their boxes (a `GraphicsRow` cell squeezes a tree this
  // way).
  let user_image_size = args[1..].iter().find_map(|a| match a {
    Expr::Rule {
      pattern,
      replacement,
    } if matches!(pattern.as_ref(), Expr::Identifier(s) if s == "ImageSize") => {
      match replacement.as_ref() {
        e @ (Expr::Integer(_) | Expr::Real(_)) => Some(e.clone()),
        Expr::List(items)
          if items.len() == 2
            && items
              .iter()
              .all(|i| matches!(i, Expr::Integer(_) | Expr::Real(_))) =>
        {
          Some(Expr::List(items.clone()))
        }
        _ => None,
      }
    }
    _ => None,
  });
  let font_size_expr = match &user_image_size {
    None => Expr::Integer((font_size.round() as i128).max(8)),
    Some(size) => {
      let num = |e: &Expr| match e {
        Expr::Integer(n) => *n as f64,
        Expr::Real(f) => *f,
        _ => image_width as f64,
      };
      let coord_y_min = layout
        .iter()
        .map(|n| n.y - box_half_height)
        .fold(f64::INFINITY, f64::min);
      let coord_y_max = layout
        .iter()
        .map(|n| n.y + box_half_height)
        .fold(f64::NEG_INFINITY, f64::max);
      // The picture's height at its own width, from the data's proportions.
      let natural_h =
        image_width as f64 * (coord_y_max - coord_y_min).max(0.01) / coord_w;
      let scale = match size {
        Expr::List(wh) => {
          (num(&wh[0]) / image_width as f64).min(num(&wh[1]) / natural_h)
        }
        w => num(w) / image_width as f64,
      };
      let scaled = (font_size.round().max(8.0) * scale * 10.0).round() / 10.0;
      if scaled.fract() == 0.0 {
        Expr::Integer(scaled as i128)
      } else {
        Expr::Real(scaled)
      }
    }
  };

  // `VertexLabeling -> False` displays each vertex as a plain point instead
  // of a labeled box; any other setting (including the default) keeps the
  // labeled-box rendering.
  let vertex_labeling = args[1..]
    .iter()
    .find_map(|a| match a {
      Expr::Rule {
        pattern,
        replacement,
      } if matches!(pattern.as_ref(), Expr::Identifier(s) if s == "VertexLabeling") =>
      {
        match replacement.as_ref() {
          Expr::Identifier(s) if s == "False" => Some(false),
          Expr::Identifier(s) if s == "True" => Some(true),
          _ => None,
        }
      }
      _ => None,
    })
    .unwrap_or(true);

  // Generate Graphics primitives: Lines for edges, then boxes and text
  let mut primitives: Vec<Expr> = Vec::new();

  // Draw edges first (so they appear behind boxes and text), in
  // Wolfram's grayish brown `RGBColor[0.55, 0.45, 0.45]`.
  primitives.push(call(
    "RGBColor",
    vec![Expr::Real(0.55), Expr::Real(0.45), Expr::Real(0.45)],
  ));

  for node in &layout {
    for &child_idx in &node.children_indices {
      let child = &layout[child_idx];
      let line = vec![Expr::List(
        vec![
          Expr::List(vec![Expr::Real(node.x), Expr::Real(node.y)].into()),
          Expr::List(vec![Expr::Real(child.x), Expr::Real(child.y)].into()),
        ]
        .into(),
      )];
      primitives.push(call("Line", line));
    }
  }

  // `VertexRenderingFunction -> f` draws each vertex as `f[{x, y}, label]`
  // in place of the labeled box (`None` and `Automatic` keep the default).
  let vertex_fn = args[1..].iter().find_map(|a| match a {
    Expr::Rule {
      pattern,
      replacement,
    }
    | Expr::RuleDelayed {
      pattern,
      replacement,
    } if matches!(pattern.as_ref(), Expr::Identifier(s) if s == "VertexRenderingFunction") => {
      match replacement.as_ref() {
        Expr::Identifier(s) if s == "None" || s == "Automatic" => None,
        f => Some(f.clone()),
      }
    }
    _ => None,
  });

  if let Some(f) = vertex_fn {
    // The function's primitives start from black, like Wolfram's.
    primitives.push(call(
      "RGBColor",
      vec![Expr::Integer(0), Expr::Integer(0), Expr::Integer(0)],
    ));
    for node in &layout {
      let xy = Expr::List(vec![Expr::Real(node.x), Expr::Real(node.y)].into());
      primitives.push(crate::evaluator::evaluate_expr_to_expr(
        &Expr::CurriedCall {
          func: Box::new(f.clone()),
          args: vec![xy, Expr::String(node.label.clone())],
        },
      )?);
    }
  } else if vertex_labeling {
    // First pass: rectangular boxes for every node (drawn on top of edges)
    for node in &layout {
      let hw = box_half_width(&node.label);
      let hh = box_half_height;

      // Every node: a light yellow box with a gray outline.
      primitives
        .push(call("EdgeForm", vec![call1("GrayLevel", Expr::Real(0.5))]));
      primitives.push(call(
        "RGBColor",
        vec![Expr::Real(1.0), Expr::Real(1.0), Expr::Real(0.871)],
      ));

      primitives.push(call(
        "Rectangle",
        vec![
          Expr::List(
            vec![Expr::Real(node.x - hw), Expr::Real(node.y - hh)].into(),
          ),
          Expr::List(
            vec![Expr::Real(node.x + hw), Expr::Real(node.y + hh)].into(),
          ),
        ],
      ));
    }

    // Second pass: text labels for all nodes (on top of boxes)
    primitives.push(call0("EdgeForm"));

    // Black text in every box.
    primitives.push(call(
      "RGBColor",
      vec![Expr::Real(0.0), Expr::Real(0.0), Expr::Real(0.0)],
    ));
    for node in &layout {
      let style = call(
        "Style",
        vec![Expr::String(node.label.clone()), font_size_expr.clone()],
      );
      let xy = Expr::List(vec![Expr::Real(node.x), Expr::Real(node.y)].into());
      primitives.push(call("Text", vec![style, xy]));
    }
  } else {
    // VertexLabeling -> False: display each vertex as a plain black point
    // instead of a labeled box.
    let dot_radius = box_half_height * 0.35;
    primitives.push(call0("EdgeForm"));
    primitives.push(call(
      "RGBColor",
      vec![Expr::Real(0.0), Expr::Real(0.0), Expr::Real(0.0)],
    ));
    for node in &layout {
      primitives.push(call(
        "Disk",
        vec![
          Expr::List(vec![Expr::Real(node.x), Expr::Real(node.y)].into()),
          Expr::Real(dot_radius),
        ],
      ));
    }
  }

  // Build Graphics[{primitives...}, ImageSize -> width]
  let content = Expr::List(primitives.into());
  let image_size =
    user_image_size.unwrap_or(Expr::Integer(image_width as i128));
  let image_size_opt = rule_expr(id_expr("ImageSize"), image_size);

  graphics_ast(&[content, image_size_opt])
}

/// Implementation of TreeGraph[{edges...}, opts...].
/// Takes a list of DirectedEdge/UndirectedEdge and renders as a tree diagram.
pub fn tree_graph_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.is_empty() {
    return Ok(call0("TreeGraph"));
  }

  // Extract edges list — could be first arg directly or from Graph[vertices, edges]
  let edges = match &args[0] {
    Expr::List(items) => items.clone(),
    _ => {
      return Ok(unevaluated("TreeGraph", args));
    }
  };

  // Check for VertexLabels -> "Name" option
  let vertex_labels = args.iter().any(|a| {
    matches!(a, Expr::Rule { pattern, replacement }
      if matches!(pattern.as_ref(), Expr::Identifier(s) if s == "VertexLabels")
      && matches!(replacement.as_ref(), Expr::String(s) if s == "Name"))
  });

  // Parse edges into (src, dst) pairs
  let mut edge_pairs: Vec<(Expr, Expr)> = Vec::new();
  for e in &edges {
    match e {
      Expr::FunctionCall { name, args: eargs }
        if (name == "DirectedEdge" || name == "UndirectedEdge")
          && eargs.len() == 2 =>
      {
        edge_pairs.push((eargs[0].clone(), eargs[1].clone()));
      }
      Expr::Rule {
        pattern,
        replacement,
      } => {
        edge_pairs.push((*pattern.clone(), *replacement.clone()));
      }
      _ => {}
    }
  }

  if edge_pairs.is_empty() {
    return Ok(unevaluated("TreeGraph", args));
  }

  // Build adjacency: find root (node that appears as src but never as dst)
  let mut all_vertices: Vec<Expr> = Vec::new();
  let mut children_map: HashMap<String, Vec<String>> = HashMap::new();
  let mut vertex_labels_map: HashMap<String, String> = HashMap::new();
  let mut has_parent: Vec<String> = Vec::new();

  for (src, dst) in &edge_pairs {
    let src_key = expr_to_output(src);
    let dst_key = expr_to_output(dst);

    if !all_vertices.iter().any(|v| expr_to_output(v) == src_key) {
      all_vertices.push(src.clone());
    }
    if !all_vertices.iter().any(|v| expr_to_output(v) == dst_key) {
      all_vertices.push(dst.clone());
    }

    children_map
      .entry(src_key.clone())
      .or_default()
      .push(dst_key.clone());
    has_parent.push(dst_key.clone());

    if vertex_labels {
      vertex_labels_map.insert(src_key.clone(), src_key.clone());
      vertex_labels_map.insert(dst_key.clone(), dst_key.clone());
    }
  }

  // Find root: vertex that has no parent
  let root_key = all_vertices
    .iter()
    .map(expr_to_output)
    .find(|k| !has_parent.contains(k))
    .unwrap_or_else(|| expr_to_output(&all_vertices[0]));

  // Build tree recursively from adjacency
  fn build_graph_tree(
    key: &str,
    children_map: &HashMap<String, Vec<String>>,
  ) -> TreeNode {
    let children = children_map.get(key).cloned().unwrap_or_default();
    TreeNode {
      label: key.to_string(),
      children: children
        .iter()
        .map(|c| build_graph_tree(c, children_map))
        .collect(),
    }
  }

  let tree = build_graph_tree(&root_key, &children_map);

  // Reuse the same layout and rendering logic as tree_form_ast
  tree_to_graphics(&tree)
}

/// One vertex of an expression tree as `ExpressionTreePlot` numbers them:
/// depth-first, the root being vertex 1.
struct EtpVertex {
  /// What the vertex shows: the head of a subexpression, or
  /// `HoldForm[leaf]` for an atom (or a subexpression cut off at the level
  /// limit).
  label: Expr,
  depth: usize,
  children: Vec<usize>,
  /// Horizontal slot before the orientation is applied.
  x: f64,
}

fn etp_build(
  expr: &Expr,
  depth: usize,
  max_depth: Option<usize>,
  out: &mut Vec<EtpVertex>,
  next_leaf: &mut f64,
) -> usize {
  let idx = out.len();
  let leaf = |out: &mut Vec<EtpVertex>, next_leaf: &mut f64| {
    out.push(EtpVertex {
      label: call1("HoldForm", expr.clone()),
      depth,
      children: vec![],
      x: *next_leaf,
    });
    *next_leaf += 1.0;
    idx
  };
  if max_depth.is_some_and(|m| depth >= m) {
    return leaf(out, next_leaf);
  }
  match decompose_expr(expr) {
    ExprForm::Composite { head, children } if !children.is_empty() => {
      out.push(EtpVertex {
        label: id_expr(&head),
        depth,
        children: vec![],
        x: 0.0,
      });
      let kids: Vec<usize> = children
        .iter()
        .map(|c| etp_build(c, depth + 1, max_depth, out, next_leaf))
        .collect();
      out[idx].x = f64::midpoint(out[kids[0]].x, out[kids[kids.len() - 1]].x);
      out[idx].children = kids;
      idx
    }
    // A head with no arguments (`f[]`) or an atom ends the branch.
    _ => leaf(out, next_leaf),
  }
}

/// Options of `ExpressionTreePlot` that steer the tree drawing itself
/// rather than the resulting `Graphics`.
const ETP_OWN_OPTIONS: &[&str] = &[
  "DirectedEdges",
  "EdgeLabeling",
  "EdgeRenderingFunction",
  "LayerSizeFunction",
  "Method",
  "MultiedgeStyle",
  "PackingMethod",
  "PlotStyle",
  "SelfLoopStyle",
  "VertexCoordinateRules",
  "VertexLabeling",
  "VertexRenderingFunction",
];

/// `GraphUtilities\`ExpressionTreePlot[e]`, `[e, pos]` and `[e, pos, lev]`:
/// the tree of `e` (heads at the inner vertices, the atoms held at the
/// leaves) laid out in layers from the root at side `pos` (`Top` by
/// default), down to level `lev`.
///
/// Like the package's other plots it is a `GraphicsComplex` of the vertex
/// coordinates holding one `Line` of the edges as index pairs and the
/// vertices — `Text[Framed[Style[label], …], i]` under the default
/// `VertexLabeling -> True`, `Tooltip[Point[i], label]` otherwise.
/// `VertexRenderingFunction -> f` draws vertex `i` at `p` as
/// `f[p, label, i]` and `EdgeRenderingFunction -> g` the edge from `i` to
/// `j` as `g[{pi, pj}, {labeli, labelj}, None, {i, j}]`, with explicit
/// coordinates. Graphics options are passed on to the `Graphics`.
pub fn expression_tree_plot_ast(
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  let args = &crate::functions::graphics::splice_option_lists(args)[..];
  let is_option =
    |a: &Expr| matches!(a, Expr::Rule { .. } | Expr::RuleDelayed { .. });
  let positional: Vec<&Expr> =
    args[1..].iter().filter(|a| !is_option(a)).collect();
  let options: Vec<(String, Expr)> = args[1..]
    .iter()
    .filter_map(|a| match a {
      Expr::Rule {
        pattern,
        replacement,
      }
      | Expr::RuleDelayed {
        pattern,
        replacement,
      } => match pattern.as_ref() {
        Expr::Identifier(n) | Expr::String(n) => {
          Some((n.clone(), replacement.as_ref().clone()))
        }
        _ => None,
      },
      _ => None,
    })
    .collect();
  // The first setting of an option wins.
  let option = |key: &str| {
    options
      .iter()
      .find(|(k, _)| k == key)
      .map(|(_, v)| v.clone())
  };
  let side = match positional.first() {
    Some(Expr::Identifier(s))
      if matches!(s.as_str(), "Top" | "Bottom" | "Left" | "Right") =>
    {
      s.as_str()
    }
    _ => "Top",
  };
  let max_depth = match positional.get(1) {
    Some(Expr::Integer(n)) if *n >= 0 => Some(*n as usize),
    _ => None,
  };

  let mut vertices = Vec::new();
  etp_build(&args[0], 0, max_depth, &mut vertices, &mut 0.0);
  let max_depth_seen = vertices.iter().map(|v| v.depth).max().unwrap_or(0);
  let max_x = vertices.iter().map(|v| v.x).fold(0.0, f64::max);
  // Layer `d` lies at distance `d` from the root's side; the coordinates
  // start at 0 like those of the package's other plots.
  let coord = |v: &EtpVertex| {
    let layer = v.depth as f64;
    let deepest = max_depth_seen as f64;
    match side {
      "Bottom" => (v.x, layer),
      "Left" => (layer, max_x - v.x),
      "Right" => (deepest - layer, max_x - v.x),
      _ => (v.x, deepest - layer),
    }
  };
  let num = |f: f64| Expr::Real(f);
  let point = |v: &EtpVertex| {
    let (x, y) = coord(v);
    Expr::List(vec![num(x), num(y)].into())
  };
  let index = |i: usize| Expr::Integer(i as i128 + 1);
  let edges: Vec<(usize, usize)> = vertices
    .iter()
    .enumerate()
    .flat_map(|(i, v)| v.children.iter().map(move |&c| (i, c)))
    .collect();

  let is_function = |f: &Option<Expr>| {
    f.as_ref().is_some_and(
      |f| !matches!(f, Expr::Identifier(s) if s == "None" || s == "Automatic"),
    )
  };
  let vertex_fn = option("VertexRenderingFunction");
  let edge_fn = option("EdgeRenderingFunction");
  let labeling = !matches!(
    option("VertexLabeling"),
    Some(Expr::Identifier(ref s)) if s == "False" || s == "None"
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
  let edge_color = || call("RGBColor", vec![num(0.5), num(0.0), num(0.0)]);

  let content = if is_function(&vertex_fn) || is_function(&edge_fn) {
    let eval = crate::evaluator::evaluate_expr_to_expr;
    let mut edge_prims = vec![edge_color()];
    for &(i, j) in &edges {
      let ends =
        Expr::List(vec![point(&vertices[i]), point(&vertices[j])].into());
      edge_prims.push(match &edge_fn {
        Some(f) if is_function(&edge_fn) => eval(&Expr::CurriedCall {
          func: Box::new(f.clone()),
          args: vec![
            ends,
            Expr::List(
              vec![vertices[i].label.clone(), vertices[j].label.clone()].into(),
            ),
            id_expr("None"),
            Expr::List(vec![index(i), index(j)].into()),
          ],
        })?,
        _ => call1("Line", ends),
      });
    }
    let mut vertex_prims = Vec::new();
    for (i, v) in vertices.iter().enumerate() {
      vertex_prims.push(match &vertex_fn {
        Some(f) if is_function(&vertex_fn) => eval(&Expr::CurriedCall {
          func: Box::new(f.clone()),
          args: vec![point(v), v.label.clone(), index(i)],
        })?,
        _ if labeling => crate::functions::graph::framed_vertex_label(
          call1("Style", v.label.clone()),
          point(v),
        ),
        _ => call1("Point", point(v)),
      });
    }
    Expr::List(
      vec![
        Expr::List(edge_prims.into()),
        Expr::List(vertex_prims.into()),
      ]
      .into(),
    )
  } else {
    let lines: Vec<Expr> = edges
      .iter()
      .map(|&(i, j)| Expr::List(vec![index(i), index(j)].into()))
      .collect();
    let vertex_group: Vec<Expr> = if labeling {
      vertices
        .iter()
        .enumerate()
        .map(|(i, v)| {
          crate::functions::graph::framed_vertex_label(
            call1("Style", v.label.clone()),
            index(i),
          )
        })
        .collect()
    } else {
      std::iter::once(rgb(0.0, 0.0, 0.7))
        .chain(vertices.iter().enumerate().map(|(i, v)| {
          call("Tooltip", vec![call1("Point", index(i)), v.label.clone()])
        }))
        .collect()
    };
    let mut groups = Vec::new();
    if !lines.is_empty() {
      groups.push(Expr::List(
        vec![edge_color(), call1("Line", Expr::List(lines.into()))].into(),
      ));
    }
    groups.push(Expr::List(vertex_group.into()));
    call(
      "GraphicsComplex",
      vec![
        Expr::List(vertices.iter().map(point).collect()),
        Expr::List(groups.into()),
      ],
    )
  };

  let mut graphics_args = vec![content];
  let mut seen: Vec<&str> = Vec::new();
  for (k, v) in &options {
    if ETP_OWN_OPTIONS.contains(&k.as_str()) || seen.contains(&k.as_str()) {
      continue;
    }
    seen.push(k);
    graphics_args.push(rule_expr(id_expr(k), v.clone()));
  }
  for (k, v) in [
    ("AspectRatio", id_expr("Automatic")),
    ("PlotRange", id_expr("All")),
    ("PlotRangePadding", call1("Scaled", num(0.1))),
  ] {
    if !seen.contains(&k) {
      graphics_args.push(rule_expr(id_expr(k), v));
    }
  }
  Ok(call("Graphics", graphics_args))
}

/// Shared rendering logic: take a TreeNode and produce Graphics SVG
fn tree_to_graphics(tree: &TreeNode) -> Result<Expr, InterpreterError> {
  let box_half_height = 0.18;
  let char_width = 0.09;
  let box_padding = 0.08;

  let box_half_width = |label: &str| -> f64 {
    let text_width = label.len() as f64 * char_width;
    text_width / 2.0 + box_padding
  };

  let max_bw = max_node_box_width(tree, char_width, box_padding);
  let leaf_step = (max_bw + 0.1).max(1.0);

  let layout = layout_tree(tree, leaf_step);

  if layout.is_empty() {
    return Ok(call0("TreeGraph"));
  }

  let coord_x_min = layout
    .iter()
    .map(|n| n.x - box_half_width(&n.label))
    .fold(f64::INFINITY, f64::min);
  let coord_x_max = layout
    .iter()
    .map(|n| n.x + box_half_width(&n.label))
    .fold(f64::NEG_INFINITY, f64::max);
  let coord_w = (coord_x_max - coord_x_min).max(0.01);

  let padded_w = coord_w * 1.08;

  let char_px_ratio = 0.6_f64;
  let max_label_len = layout
    .iter()
    .map(|n| n.label.len())
    .max()
    .unwrap_or(1)
    .max(1) as f64;
  let effective_cw = char_width + 2.0 * box_padding / max_label_len;

  let base_width = 360.0_f64;
  let ppu_at_base = base_width / padded_w;
  let max_fs_at_base = effective_cw * ppu_at_base / char_px_ratio;

  let min_fs = 10.0_f64;
  let max_fs = 14.0_f64;

  let (image_width, font_size) = if max_fs_at_base >= max_fs {
    (360_i64, max_fs)
  } else if max_fs_at_base >= min_fs {
    (360, max_fs_at_base)
  } else {
    let scale = min_fs / max_fs_at_base;
    let needed_w = (base_width * scale).ceil() as i64;
    let clamped_w = needed_w.min(800);
    let actual_fs = max_fs_at_base * (clamped_w as f64 / base_width);
    (clamped_w, actual_fs.min(max_fs))
  };

  let font_size_int = (font_size.round() as i128).max(8);

  let mut primitives: Vec<Expr> = Vec::new();

  // Edge color: gray
  primitives.push(call(
    "RGBColor",
    vec![Expr::Real(0.6), Expr::Real(0.6), Expr::Real(0.6)],
  ));

  for node in &layout {
    for &child_idx in &node.children_indices {
      let child = &layout[child_idx];
      let line = vec![Expr::List(
        vec![
          Expr::List(vec![Expr::Real(node.x), Expr::Real(node.y)].into()),
          Expr::List(vec![Expr::Real(child.x), Expr::Real(child.y)].into()),
        ]
        .into(),
      )];
      primitives.push(call("Line", line));
    }
  }

  // Boxes for nodes
  for node in &layout {
    let is_leaf = node.children_indices.is_empty();
    let hw = box_half_width(&node.label);
    let hh = box_half_height;

    if is_leaf {
      primitives.push(call(
        "EdgeForm",
        vec![call(
          "RGBColor",
          vec![Expr::Real(0.0), Expr::Real(0.0), Expr::Real(0.0)],
        )],
      ));
      primitives.push(call(
        "RGBColor",
        vec![Expr::Real(1.0), Expr::Real(1.0), Expr::Real(1.0)],
      ));
    } else {
      primitives.push(call(
        "EdgeForm",
        vec![call(
          "RGBColor",
          vec![Expr::Real(0.84), Expr::Real(0.48), Expr::Real(0.0)],
        )],
      ));
      primitives.push(call(
        "RGBColor",
        vec![Expr::Real(1.0), Expr::Real(0.95), Expr::Real(0.85)],
      ));
    }

    primitives.push(call(
      "Rectangle",
      vec![
        Expr::List(
          vec![Expr::Real(node.x - hw), Expr::Real(node.y - hh)].into(),
        ),
        Expr::List(
          vec![Expr::Real(node.x + hw), Expr::Real(node.y + hh)].into(),
        ),
      ],
    ));
  }

  // Text labels
  primitives.push(call0("EdgeForm"));

  for node in &layout {
    let is_leaf = node.children_indices.is_empty();
    if is_leaf {
      primitives.push(call(
        "RGBColor",
        vec![Expr::Real(0.0), Expr::Real(0.0), Expr::Real(0.0)],
      ));
    } else {
      primitives.push(call(
        "RGBColor",
        vec![Expr::Real(0.84), Expr::Real(0.48), Expr::Real(0.0)],
      ));
    }
    let style = call(
      "Style",
      vec![
        Expr::String(node.label.clone()),
        Expr::Integer(font_size_int),
      ],
    );
    let xy = Expr::List(vec![Expr::Real(node.x), Expr::Real(node.y)].into());
    primitives.push(call("Text", vec![style, xy]));
  }

  let content = Expr::List(primitives.into());
  let image_size_opt =
    rule_expr(id_expr("ImageSize"), Expr::Integer(image_width as i128));

  graphics_ast(&[content, image_size_opt])
}

/// `Tree[data, children, opts…]` drawn the way Wolfram draws a tree
/// object: every node a box holding its data (rounded for inner nodes,
/// square for leaves) in Wolfram's tree green, the edges in the same
/// green, laid out as a tidy tree from the root at the top — or at the
/// side `TreeLayout -> Left | Right | Bottom` names. `None` when the
/// expression is not a well-formed tree.
pub fn tree_object_ast(args: &[Expr]) -> Option<Expr> {
  use crate::functions::graph::{LayerDirection, orient_layers, tidy_tree};
  // Flatten into data and child-index lists.
  fn collect(
    data: &Expr,
    kids: &Expr,
    labels: &mut Vec<Expr>,
    children: &mut Vec<Vec<usize>>,
  ) -> Option<usize> {
    let idx = labels.len();
    labels.push(data.clone());
    children.push(Vec::new());
    match kids {
      Expr::Identifier(s) if s == "None" => {}
      Expr::List(items) => {
        for item in items {
          let child = match item {
            Expr::FunctionCall { name, args }
              if name == "Tree" && args.len() >= 2 =>
            {
              collect(&args[0], &args[1], labels, children)?
            }
            leaf => collect(leaf, &id_expr("None"), labels, children)?,
          };
          children[idx].push(child);
        }
      }
      _ => return None,
    }
    Some(idx)
  }
  let mut labels = Vec::new();
  let mut children = Vec::new();
  collect(&args[0], &args[1], &mut labels, &mut children)?;

  let dir = args[2..]
    .iter()
    .find_map(|o| {
      crate::evaluator::dispatch::list_operations::as_rule(o).and_then(
        |(k, v)| {
          if !matches!(k, Expr::Identifier(n) if n == "TreeLayout") {
            return None;
          }
          let v = match v {
            Expr::List(items) => items.first()?,
            other => other,
          };
          crate::functions::graph::layer_direction(v)
        },
      )
    })
    .unwrap_or(LayerDirection::Top);

  /// Levels sit a little further apart than neighboring leaves.
  const LEVEL_STEP: f64 = 1.2;
  let pts: Vec<(f64, f64)> = tidy_tree(&children, 0)
    .into_iter()
    .map(|(along, depth)| {
      // Hung from the left, the expression's first argument stays on top.
      let along = if matches!(dir, LayerDirection::Left) {
        -along
      } else {
        along
      };
      orient_layers(along, depth * LEVEL_STEP, dir)
    })
    .collect();

  let green = || {
    call(
      "RGBColor",
      vec![
        Expr::Real(0.32312),
        Expr::Real(0.696411),
        Expr::Real(0.574097),
      ],
    )
  };
  let pair =
    |x: f64, y: f64| Expr::List(vec![Expr::Real(x), Expr::Real(y)].into());
  let mut prims: Vec<Expr> = vec![
    call1("Opacity", Expr::Real(0.7)),
    green(),
    call1("CapForm", Expr::String("Round".to_string())),
  ];
  for (v, kids) in children.iter().enumerate() {
    for &c in kids {
      let (a, b) = (pts[v], pts[c]);
      prims.push(call1(
        "Line",
        Expr::List(vec![pair(a.0, a.1), pair(b.0, b.1)].into()),
      ));
    }
  }
  prims.push(call1("Opacity", Expr::Integer(1)));
  prims.push(call1("EdgeForm", green()));
  // Box extents in layout units: wide enough for the label's characters.
  let half_height = 0.06;
  for (v, label) in labels.iter().enumerate() {
    let text = match label {
      Expr::String(s) => s.clone(),
      other => expr_to_string(other),
    };
    let half_width = 0.035 * text.chars().count() as f64 + 0.035;
    let (x, y) = pts[v];
    prims.push(call(
      "RGBColor",
      vec![
        Expr::Real(0.940308),
        Expr::Real(0.986938),
        Expr::Real(0.97168),
      ],
    ));
    let mut rect = vec![
      pair(x - half_width, y - half_height),
      pair(x + half_width, y + half_height),
    ];
    if !children[v].is_empty() {
      rect.push(rule_expr(
        id_expr("RoundingRadius"),
        Expr::Real(half_height),
      ));
    }
    prims.push(call("Rectangle", rect));
    prims.push(Expr::List(
      vec![
        call1("GrayLevel", Expr::Integer(0)),
        call(
          "Text",
          vec![
            call("Style", vec![Expr::String(text), Expr::Integer(9)]),
            pair(x, y),
          ],
        ),
      ]
      .into(),
    ));
  }
  graphics_ast(&[
    Expr::List(prims.into()),
    rule_expr(id_expr("ImageSize"), Expr::Integer(360)),
  ])
  .ok()
}
