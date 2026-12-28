use super::*;

mod edge_label_placement {
  use super::*;

  /// The `(x, y)` of the SVG text element drawing `label`.
  fn label_xy(svg: &str, label: &str) -> (f64, f64) {
    let at = svg.find(&format!(">{label}<")).expect(label);
    let start = svg[..at].rfind("<text").unwrap();
    let tag = &svg[start..at];
    let attr = |name: &str| -> f64 {
      let i = tag.find(&format!(" {name}=\"")).unwrap() + name.len() + 3;
      tag[i..i + tag[i..].find('"').unwrap()].parse().unwrap()
    };
    (attr("x"), attr("y"))
  }

  fn graph_svg(label: &str) -> String {
    interpret(&format!(
      "ExportString[Graph[{{1 -> 2}}, VertexCoordinates -> {{{{0, 0}}, {{2, \
       0}}}}, EdgeLabels -> {{DirectedEdge[1, 2] -> {label}}}], \"SVG\"]"
    ))
    .unwrap()
  }

  #[test]
  fn placed_at_a_fraction_sits_above_the_edge() {
    // Wolfram sets `Placed[label, t]` with its bottom center 2 points above
    // the edge; an unplaced label is centered on the edge.
    clear_state();
    let (cx, cy) = label_xy(&graph_svg("\"lbl\""), "lbl");
    let (px, py) = label_xy(&graph_svg("Placed[\"lbl\", 0.5]"), "lbl");
    assert!((cx - px).abs() < 0.01, "{cx} vs {px}");
    assert!(cy - py > 5.0, "centered at {cy}, placed at {py}");
    // `Placed[label, {t, {ax, ay}}]` puts the given label point there:
    // `{0.5, 1}` hangs the label from 2 points above the edge, its middle
    // below it.
    let (_, hy) =
      label_xy(&graph_svg("Placed[\"lbl\", {0.5, {0.5, 1}}]"), "lbl");
    assert!(hy - cy > 2.0, "centered at {cy}, hanging at {hy}");
    // The named positions are centered on the edge.
    let (ex, ey) = label_xy(&graph_svg("Placed[\"lbl\", \"End\"]"), "lbl");
    assert!(ex > px && (ey - cy).abs() < 0.01, "{ex}, {ey}");
  }

  #[test]
  fn labeled_edge_placed_at_a_fraction_sits_above_the_edge() {
    clear_state();
    let svg = |label: &str| {
      interpret(&format!(
        "ExportString[Graph[{{Labeled[1 -> 2, {label}]}}, VertexCoordinates \
         -> {{{{0, 0}}, {{2, 0}}}}], \"SVG\"]"
      ))
      .unwrap()
    };
    let (_, cy) = label_xy(&svg("\"lbl\""), "lbl");
    let (_, py) = label_xy(&svg("Placed[\"lbl\", 0.3]"), "lbl");
    assert!(cy - py > 5.0, "centered at {cy}, placed at {py}");
  }
}

mod connected_components {
  use super::*;

  #[test]
  fn empty_edge_list_is_the_empty_graph() {
    assert_eq!(
    interpret(
      "{Graph[{}], EdgeList[Graph[{}]], VertexList[Graph[{}]], \
        EdgeList[TransitiveClosureGraph[Graph[{}]]], ConnectedComponents[Graph[{}]]}"
    )
    .unwrap(),
    "{Graph[<0>, <0>], {}, {}, {}, {}}"
  );
  }

  #[test]
  fn undirected_two_components() {
    let result =
      interpret("ConnectedComponents[Graph[{1  2, 2  3, 4  5}]]").unwrap();
    assert_eq!(result, "{{1, 2, 3}, {4, 5}}");
  }

  #[test]
  fn undirected_single_component() {
    let result =
      interpret("ConnectedComponents[Graph[{a  b, c  d, b  c}]]").unwrap();
    assert_eq!(result, "{{a, b, c, d}}");
  }

  #[test]
  fn directed_no_cycles() {
    // Each vertex is its own SCC when there are no cycles
    let result =
      interpret("ConnectedComponents[Graph[{1 -> 2, 2 -> 3, 4 -> 5}]]")
        .unwrap();
    // Should have 5 singleton components
    assert!(result.contains("{1}"));
    assert!(result.contains("{2}"));
    assert!(result.contains("{3}"));
    assert!(result.contains("{4}"));
    assert!(result.contains("{5}"));
  }

  #[test]
  fn directed_cycle() {
    let result =
      interpret("ConnectedComponents[Graph[{1 -> 2, 2 -> 3, 3 -> 1}]]")
        .unwrap();
    // All three vertices form one SCC
    assert!(
      result.contains('1') && result.contains('2') && result.contains('3')
    );
    // Should be a single component
    assert_eq!(result.matches('{').count(), 2); // outer { + one inner {
  }

  #[test]
  fn directed_mixed() {
    let result = interpret(
      "ConnectedComponents[Graph[{1 -> 2, 2 -> 1, 3 -> 4, 4 -> 3, 1 -> 3}]]",
    )
    .unwrap();
    // {1,2} and {3,4} are separate SCCs (1->3 doesn't create a cycle between them)
    assert!(result.contains('1') && result.contains('2'));
    assert!(result.contains('3') && result.contains('4'));
  }

  #[test]
  fn complete_graph() {
    let result = interpret("ConnectedComponents[CompleteGraph[4]]").unwrap();
    assert_eq!(result, "{{1, 2, 3, 4}}");
  }

  #[test]
  fn unevaluated_non_graph() {
    assert_eq!(
      interpret("ConnectedComponents[foo]").unwrap(),
      "ConnectedComponents[foo]"
    );
  }

  // wolframscript lists strongly connected components in reverse topological
  // order (a sink component first), not sorted by size.
  #[test]
  fn scc_reverse_topological_order() {
    assert_eq!(
      interpret("ConnectedComponents[Graph[{1 -> 2, 2 -> 3}]]").unwrap(),
      "{{3}, {2}, {1}}"
    );
    assert_eq!(
      interpret("ConnectedComponents[Graph[{1 -> 2, 3 -> 4}]]").unwrap(),
      "{{2}, {1}, {4}, {3}}"
    );
    assert_eq!(
      interpret("ConnectedComponents[Graph[{1 -> 2, 3 -> 2, 4 -> 5}]]")
        .unwrap(),
      "{{2}, {1}, {3}, {5}, {4}}"
    );
    // A cyclic component keeps its natural vertex order and comes before the
    // upstream singleton.
    assert_eq!(
      interpret("ConnectedComponents[Graph[{1 -> 2, 2 -> 3, 3 -> 4, 4 -> 2}]]")
        .unwrap(),
      "{{2, 3, 4}, {1}}"
    );
  }

  // Rule-form edges (a -> b) are directed even when the Graph is given with an
  // explicit vertex list; the SCC of a 2-cycle must still be detected.
  #[test]
  fn explicit_vertices_rule_edges_are_directed() {
    assert_eq!(
      interpret("ConnectedComponents[Graph[{1, 2, 3}, {1 -> 2, 2 -> 1}]]")
        .unwrap(),
      "{{1, 2}, {3}}"
    );
    assert_eq!(
      interpret("ConnectedComponents[Graph[{1, 2, 3}, {1 -> 2}]]").unwrap(),
      "{{2}, {1}, {3}}"
    );
  }
}

mod connected_graph_q {
  use super::*;

  // A directed path is not strongly connected.
  #[test]
  fn directed_path_not_connected() {
    assert_eq!(
      interpret("ConnectedGraphQ[Graph[{1 -> 2, 2 -> 3}]]").unwrap(),
      "False"
    );
  }

  // A directed cycle is strongly connected.
  #[test]
  fn directed_cycle_connected() {
    assert_eq!(
      interpret("ConnectedGraphQ[Graph[{1 -> 2, 2 -> 3, 3 -> 1}]]").unwrap(),
      "True"
    );
  }

  #[test]
  fn directed_bidirectional_connected() {
    assert_eq!(
      interpret("ConnectedGraphQ[Graph[{1 -> 2, 2 -> 1}]]").unwrap(),
      "True"
    );
  }

  #[test]
  fn undirected_path_connected() {
    assert_eq!(
      interpret("ConnectedGraphQ[Graph[{1 <-> 2, 2 <-> 3}]]").unwrap(),
      "True"
    );
  }

  // Two disconnected undirected components.
  #[test]
  fn undirected_two_components_not_connected() {
    assert_eq!(
      interpret("ConnectedGraphQ[Graph[{1 <-> 2, 2 <-> 3, 4 <-> 5}]]").unwrap(),
      "False"
    );
  }

  // An isolated vertex makes the graph disconnected.
  #[test]
  fn isolated_vertex_not_connected() {
    assert_eq!(
      interpret("ConnectedGraphQ[Graph[{1, 2, 3}, {UndirectedEdge[1, 2]}]]")
        .unwrap(),
      "False"
    );
  }

  #[test]
  fn complete_graph_connected() {
    assert_eq!(
      interpret("ConnectedGraphQ[CompleteGraph[4]]").unwrap(),
      "True"
    );
  }

  #[test]
  fn single_vertex_connected() {
    assert_eq!(
      interpret("ConnectedGraphQ[Graph[{1}, {}]]").unwrap(),
      "True"
    );
  }

  #[test]
  fn empty_graph_connected() {
    assert_eq!(interpret("ConnectedGraphQ[Graph[{}, {}]]").unwrap(), "True");
  }

  // Non-graph arguments yield False (not unevaluated).
  #[test]
  fn non_graph_is_false() {
    assert_eq!(interpret("ConnectedGraphQ[5]").unwrap(), "False");
    assert_eq!(interpret(r#"ConnectedGraphQ["hello"]"#).unwrap(), "False");
  }
}

// WeaklyConnectedGraphQ ignores edge direction: True iff the underlying
// undirected graph is connected.
mod weakly_connected_graph_q {
  use super::*;

  // A directed path is weakly connected (undirected version is a path).
  #[test]
  fn directed_path_weakly_connected() {
    assert_eq!(
      interpret("WeaklyConnectedGraphQ[Graph[{1 -> 2, 2 -> 3}]]").unwrap(),
      "True"
    );
  }

  // Two separate directed edges are not weakly connected.
  #[test]
  fn two_components_not_weakly_connected() {
    assert_eq!(
      interpret("WeaklyConnectedGraphQ[Graph[{1 -> 2, 3 -> 4}]]").unwrap(),
      "False"
    );
    assert_eq!(
      interpret("WeaklyConnectedGraphQ[Graph[{1 -> 2, 2 -> 3, 4 -> 5}]]")
        .unwrap(),
      "False"
    );
  }

  #[test]
  fn directed_bidirectional_weakly_connected() {
    assert_eq!(
      interpret("WeaklyConnectedGraphQ[Graph[{1 -> 2, 2 -> 1}]]").unwrap(),
      "True"
    );
  }

  #[test]
  fn undirected_and_complete_weakly_connected() {
    assert_eq!(
      interpret("WeaklyConnectedGraphQ[Graph[{1 <-> 2, 2 <-> 3}]]").unwrap(),
      "True"
    );
    assert_eq!(
      interpret("WeaklyConnectedGraphQ[CompleteGraph[3]]").unwrap(),
      "True"
    );
  }

  #[test]
  fn non_graph_is_false() {
    assert_eq!(interpret("WeaklyConnectedGraphQ[5]").unwrap(), "False");
  }
}

mod complete_graph {
  use super::*;

  #[test]
  fn vertices() {
    assert_eq!(
      interpret("VertexList[CompleteGraph[4]]").unwrap(),
      "{1, 2, 3, 4}"
    );
  }

  #[test]
  fn edge_count_3() {
    assert_eq!(
      interpret("Length[EdgeList[CompleteGraph[3]]]").unwrap(),
      "3"
    );
  }

  #[test]
  fn edge_count_4() {
    assert_eq!(
      interpret("Length[EdgeList[CompleteGraph[4]]]").unwrap(),
      "6"
    );
  }

  #[test]
  fn adjacency_matrix() {
    assert_eq!(
      interpret("Normal[AdjacencyMatrix[CompleteGraph[3]]]").unwrap(),
      "{{0, 1, 1}, {1, 0, 1}, {1, 1, 0}}"
    );
  }

  // CompleteGraph[{n1, ..., nk}] is the complete k-partite graph: edges only
  // between vertices in different groups.
  #[test]
  fn multipartite_bipartite() {
    assert_eq!(
      interpret("EdgeList[CompleteGraph[{2, 3}]]").unwrap(),
      "{1 \u{f3d4} 3, 1 \u{f3d4} 4, 1 \u{f3d4} 5, 2 \u{f3d4} 3, 2 \u{f3d4} 4, 2 \u{f3d4} 5}"
    );
    assert_eq!(
      interpret("VertexCount[CompleteGraph[{2, 3}]]").unwrap(),
      "5"
    );
    // K_{2,3} is bipartite by construction.
    assert_eq!(
      interpret("BipartiteGraphQ[CompleteGraph[{2, 3}]]").unwrap(),
      "True"
    );
  }

  #[test]
  fn multipartite_three_parts() {
    assert_eq!(
      interpret("EdgeList[CompleteGraph[{2, 2, 1}]]").unwrap(),
      "{1 \u{f3d4} 3, 1 \u{f3d4} 4, 1 \u{f3d4} 5, 2 \u{f3d4} 3, 2 \u{f3d4} 4, \
       2 \u{f3d4} 5, 3 \u{f3d4} 5, 4 \u{f3d4} 5}"
    );
  }

  // A single-element list {n} is the ordinary complete graph K_n.
  #[test]
  fn single_part_is_complete_graph() {
    assert_eq!(
      interpret("EdgeList[CompleteGraph[{3}]]").unwrap(),
      "{1 \u{f3d4} 2, 1 \u{f3d4} 3, 2 \u{f3d4} 3}"
    );
    assert_eq!(interpret("EdgeList[CompleteGraph[{1}]]").unwrap(), "{}");
  }

  #[test]
  fn with_vertex_size_option() {
    // CompleteGraph now accepts trailing Rule options.
    assert_eq!(
      interpret("Head[CompleteGraph[4, VertexSize -> Small]]").unwrap(),
      "Graph"
    );
    assert_eq!(
      interpret("Length[VertexList[CompleteGraph[4, VertexSize -> Small]]]")
        .unwrap(),
      "4"
    );
    assert_eq!(
      interpret("Length[EdgeList[CompleteGraph[4, VertexSize -> Small]]]")
        .unwrap(),
      "6"
    );
  }

  #[test]
  fn cycle_graph_with_options() {
    assert_eq!(
      interpret("Head[CycleGraph[5, VertexSize -> {1 -> Medium}]]").unwrap(),
      "Graph"
    );
    assert_eq!(
      interpret("Length[EdgeList[CycleGraph[5, VertexSize -> {1 -> Medium}]]]")
        .unwrap(),
      "5"
    );
  }
}

mod adjacency_matrix {
  use super::*;

  #[test]
  fn directed_cycle() {
    assert_eq!(
      interpret("Normal[AdjacencyMatrix[Graph[{1 -> 2, 2 -> 3, 3 -> 1}]]]")
        .unwrap(),
      "{{0, 1, 0}, {0, 0, 1}, {1, 0, 0}}"
    );
  }

  #[test]
  fn directed_chain() {
    assert_eq!(
      interpret("Normal[AdjacencyMatrix[Graph[{a -> b, b -> c}]]]").unwrap(),
      "{{0, 1, 0}, {0, 0, 1}, {0, 0, 0}}"
    );
  }

  #[test]
  fn single_edge() {
    assert_eq!(
      interpret("Normal[AdjacencyMatrix[Graph[{1 -> 2}]]]").unwrap(),
      "{{0, 1}, {0, 0}}"
    );
  }

  #[test]
  fn self_loop() {
    assert_eq!(
      interpret("Normal[AdjacencyMatrix[Graph[{1 -> 1, 1 -> 2}]]]").unwrap(),
      "{{1, 1}, {0, 0}}"
    );
  }

  /// Parallel edges are counted, as `WeightedAdjacencyMatrix` does with
  /// unit weights.
  #[test]
  fn parallel_edges_are_counted() {
    assert_eq!(
      interpret("Normal[AdjacencyMatrix[Graph[{1 -> 2, 1 -> 2, 2 -> 3}]]]")
        .unwrap(),
      "{{0, 2, 0}, {0, 0, 1}, {0, 0, 0}}"
    );
    assert_eq!(
      interpret("Normal[AdjacencyMatrix[Graph[{1 <-> 2, 1 <-> 2}]]]").unwrap(),
      "{{0, 2}, {2, 0}}"
    );
  }

  /// `GraphUtilities\`AdjacencyMatrix` takes a rule list whose items may
  /// carry an edge label (`{u -> v, label}`), its vertices in the order
  /// they first appear.
  #[test]
  fn graph_utilities_labeled_edge_list() {
    assert_eq!(
      interpret(
        "Quiet[Get[\"GraphUtilities`\"]]; \
         Normal[GraphUtilities`AdjacencyMatrix[{{3 -> 1, \"a\"}, {1 -> 2, \"b\"}, \
           {2 -> 3, \"c\"}, {3 -> 2, \"d\"}}]]"
      )
      .unwrap(),
      "{{0, 1, 1}, {0, 0, 1}, {1, 0, 0}}"
    );
  }

  /// While `GraphUtilities\`` is loaded, the bare `AdjacencyMatrix` (as a
  /// Demonstration's saved code spells it) is the package's and reads a
  /// labeled rule list too.
  #[test]
  fn graph_utilities_bare_name_reads_labeled_edge_list() {
    assert_eq!(
      interpret(
        "Quiet[Get[\"GraphUtilities`\"]]; \
         Normal /@ {AdjacencyMatrix[{{1 -> 2, 1}, {2 -> 1, 2}}], \
          AdjacencyMatrix[Graph[{1 -> 2}]]}"
      )
      .unwrap(),
      "{{{0, 1}, {1, 0}}, {{0, 1}, {0, 0}}}"
    );
  }
}

mod incidence_matrix {
  use super::*;

  /// Combinatorica's `IncidenceMatrix` is the (0, 1) vertex-by-edge matrix:
  /// a directed edge marks only the vertex it leaves.
  #[test]
  fn combinatorica_directed_and_undirected() {
    assert_eq!(
      interpret(
        "Quiet[Get[\"Combinatorica`\"]]; \
         {IncidenceMatrix[FromOrderedPairs[{{3, 1}, {1, 2}, {2, 2}}]], \
          Combinatorica`IncidenceMatrix[FromUnorderedPairs[{{3, 1}, {1, 2}}]]}"
      )
      .unwrap(),
      "{{{0, 1, 0}, {0, 0, 1}, {1, 0, 0}}, {{1, 1}, {0, 1}, {1, 0}}}"
    );
  }

  #[test]
  fn undirected_complete() {
    // Rows = vertices, columns = edges; both endpoints get +1.
    assert_eq!(
      interpret("Normal[IncidenceMatrix[CompleteGraph[3]]]").unwrap(),
      "{{1, 1, 0}, {1, 0, 1}, {0, 1, 1}}"
    );
  }

  #[test]
  fn undirected_path() {
    assert_eq!(
      interpret("Normal[IncidenceMatrix[PathGraph[{1, 2, 3, 4}]]]").unwrap(),
      "{{1, 0, 0}, {1, 1, 0}, {0, 1, 1}, {0, 0, 1}}"
    );
  }

  #[test]
  fn directed_cycle() {
    // Directed edge: source -1, target +1.
    assert_eq!(
      interpret(
        "Normal[IncidenceMatrix[Graph[{1, 2, 3}, {1 -> 2, 2 -> 3, 3 -> 1}]]]"
      )
      .unwrap(),
      "{{-1, 0, 1}, {1, -1, 0}, {0, 1, -1}}"
    );
  }

  #[test]
  fn single_directed_edge() {
    assert_eq!(
      interpret("Normal[IncidenceMatrix[Graph[{1, 2, 3}, {1 -> 2}]]]").unwrap(),
      "{{-1}, {1}, {0}}"
    );
  }

  #[test]
  fn directed_self_loop() {
    // A directed self-loop yields -2 (Wolfram convention).
    assert_eq!(
      interpret("Normal[IncidenceMatrix[Graph[{1, 2}, {1 -> 1, 1 -> 2}]]]")
        .unwrap(),
      "{{-2, -1}, {0, 1}}"
    );
  }

  #[test]
  fn undirected_self_loop() {
    // An undirected self-loop yields 2.
    assert_eq!(
      interpret("Normal[IncidenceMatrix[Graph[{1, 2}, {1 <-> 1, 1 <-> 2}]]]")
        .unwrap(),
      "{{2, 1}, {0, 1}}"
    );
  }
}

mod kirchhoff_matrix {
  use super::*;

  #[test]
  fn complete_graph() {
    // L = D - A; the complete graph K_n has diagonal n-1 and -1 off-diagonal.
    assert_eq!(
      interpret("Normal[KirchhoffMatrix[CompleteGraph[3]]]").unwrap(),
      "{{2, -1, -1}, {-1, 2, -1}, {-1, -1, 2}}"
    );
    assert_eq!(
      interpret("Normal[KirchhoffMatrix[CompleteGraph[4]]]").unwrap(),
      "{{3, -1, -1, -1}, {-1, 3, -1, -1}, \
       {-1, -1, 3, -1}, {-1, -1, -1, 3}}"
    );
  }

  #[test]
  fn undirected_path() {
    assert_eq!(
      interpret(
        "Normal[KirchhoffMatrix[Graph[{1, 2, 3, 4}, {1 <-> 2, 2 <-> 3, 3 <-> 4}]]]"
      )
      .unwrap(),
      "{{1, -1, 0, 0}, {-1, 2, -1, 0}, {0, -1, 2, -1}, {0, 0, -1, 1}}"
    );
  }

  #[test]
  fn directed_chain() {
    // Directed edges count toward both the source's out-degree and the
    // target's in-degree on the diagonal, with -A on the off-diagonal.
    assert_eq!(
      interpret("Normal[KirchhoffMatrix[Graph[{1, 2, 3}, {1 -> 2, 2 -> 3}]]]")
        .unwrap(),
      "{{1, -1, 0}, {0, 2, -1}, {0, 0, 1}}"
    );
  }

  #[test]
  fn isolated_vertices() {
    assert_eq!(
      interpret("Normal[KirchhoffMatrix[Graph[{1, 2, 3, 4}, {1 <-> 2}]]]")
        .unwrap(),
      "{{1, -1, 0, 0}, {-1, 1, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}}"
    );
  }

  #[test]
  fn directed_self_loop_ignored() {
    // Self-loops contribute nothing to the Kirchhoff matrix.
    assert_eq!(
      interpret("Normal[KirchhoffMatrix[Graph[{1, 2}, {1 -> 1, 1 -> 2}]]]")
        .unwrap(),
      "{{1, -1}, {0, 1}}"
    );
  }

  #[test]
  fn undirected_self_loop_ignored() {
    assert_eq!(
      interpret("Normal[KirchhoffMatrix[Graph[{1, 2}, {1 <-> 1, 1 <-> 2}]]]")
        .unwrap(),
      "{{1, -1}, {-1, 1}}"
    );
  }

  #[test]
  fn parallel_edges_collapsed() {
    // Parallel edges collapse to a simple graph for the Kirchhoff matrix.
    assert_eq!(
      interpret(
        "Normal[KirchhoffMatrix[Graph[{1, 2, 3}, {1 <-> 2, 1 <-> 2, 2 <-> 3}]]]"
      )
      .unwrap(),
      "{{1, -1, 0}, {-1, 2, -1}, {0, -1, 1}}"
    );
  }

  #[test]
  fn non_graph_stays_symbolic() {
    assert_eq!(
      interpret("KirchhoffMatrix[5]").unwrap(),
      "KirchhoffMatrix[5]"
    );
  }
}

mod adjacency_graph_from_matrix {
  use super::*;

  /// An integer entry `k` greater than one gives `k` parallel edges, so
  /// the matrix describes a multigraph.
  #[test]
  fn integer_entries_give_parallel_edges() {
    assert_eq!(
      interpret("EdgeList[AdjacencyGraph[{{0, 2, 1}, {2, 0, 0}, {1, 0, 0}}]]")
        .unwrap(),
      "{1  2, 1  2, 1  3}"
    );
    assert_eq!(
      interpret("EdgeCount[AdjacencyGraph[{{0, 3}, {0, 0}}]]").unwrap(),
      "3"
    );
  }

  #[test]
  fn undirected_symmetric() {
    assert_eq!(
      interpret("EdgeList[AdjacencyGraph[{{0, 1, 1}, {1, 0, 0}, {1, 0, 0}}]]")
        .unwrap(),
      "{1  2, 1  3}"
    );
    assert_eq!(
      interpret(
        "VertexList[AdjacencyGraph[{{0, 1, 1}, {1, 0, 0}, {1, 0, 0}}]]"
      )
      .unwrap(),
      "{1, 2, 3}"
    );
  }

  #[test]
  fn accepts_trailing_options() {
    assert_eq!(
      interpret(
        "EdgeList[AdjacencyGraph[{{0, 1, 1}, {1, 0, 0}, {1, 0, 0}}, VertexSize -> Tiny, ImageSize -> 200]]"
      )
      .unwrap(),
      "{1 \u{f3d4} 2, 1 \u{f3d4} 3}"
    );
    assert_eq!(
      interpret(
        "VertexList[AdjacencyGraph[{a, b}, {{0, 1}, {1, 0}}, VertexStyle -> Black]]"
      )
      .unwrap(),
      "{a, b}"
    );
    assert_eq!(
      interpret(
        "GraphQ[SetProperty[{AdjacencyGraph[{{0, 1}, {1, 0}}, VertexStyle -> Black], 2}, VertexStyle -> Yellow]]"
      )
      .unwrap(),
      "True"
    );
  }

  #[test]
  fn graph_inside_column_and_row_is_drawn() {
    for layout in ["Column", "Row"] {
      let svg = interpret(&format!(
        "ExportString[{layout}[{{Graph[{{1, 2}}, {{1 <-> 2}}], Graph[{{1, 2}}, {{1 <-> 2}}]}}], \"SVG\"]"
      ))
      .unwrap();
      assert!(svg.starts_with("<svg"), "{layout}: {svg}");
      assert!(!svg.contains("<text"), "{layout} printed a Graph as text");
    }
  }

  #[test]
  fn directed_asymmetric() {
    assert_eq!(
      interpret("EdgeList[AdjacencyGraph[{{0, 1, 0}, {0, 0, 1}, {1, 0, 0}}]]")
        .unwrap(),
      "{1  2, 2  3, 3  1}"
    );
    assert_eq!(
      interpret(
        "VertexList[AdjacencyGraph[{{0, 1, 0}, {0, 0, 1}, {1, 0, 0}}]]"
      )
      .unwrap(),
      "{1, 2, 3}"
    );
  }

  #[test]
  fn with_named_vertices() {
    let result = interpret(
      "EdgeList[AdjacencyGraph[{\"a\", \"b\", \"c\"}, {{0, 1, 0}, {1, 0, 1}, {0, 1, 0}}]]",
    )
    .unwrap();
    assert!(result.contains("a  b"));
    assert!(result.contains("b  c"));
  }
}

/// Regression: `GraphPlot[{{u -> v, label}, …}]` labels each edge. With
/// three or more such pairs the list used to stay an unevaluated `Graph[…]`
/// (it was only mistaken for an adjacency matrix when square), and
/// `EdgeRenderingFunction` never received the label as its third argument.
mod graph_plot_labeled_edges {
  use super::*;

  #[test]
  fn renders_graphics() {
    assert_eq!(
      interpret("Head[GraphPlot[{{1 -> 2, a}, {2 -> 3, b}, {3 -> 4, c}}]]")
        .unwrap(),
      "Graphics"
    );
  }

  #[test]
  fn edge_rendering_function_receives_label() {
    let svg = interpret(
      "ExportString[GraphPlot[{{1 -> 2, 0}, {2 -> 3, 1/2}, {3 -> 4, 1}}, \
       EdgeRenderingFunction -> ({Hue[#3], Line[#1]} &)], \"SVG\"]",
    )
    .unwrap();
    assert!(svg.contains("rgb(255,0,0)"));
    assert!(svg.contains("rgb(0,255,255)"));
  }

  /// The legacy `EdgeRenderingFunction` draws the label itself (it gets it
  /// as `#3`), so the default label at the middle of the edge is left out.
  #[test]
  fn edge_rendering_function_replaces_default_label() {
    assert_eq!(
      interpret(
        "Cases[GraphPlot[{{1 -> 2, \"x\"}, {2 -> 3, \"y\"}, {3 -> 1, \"z\"}}, \
         EdgeRenderingFunction -> ({Line[#1]} &)], _Text, Infinity]"
      )
      .unwrap(),
      "{}"
    );
    assert_eq!(
      interpret(
        "Cases[GraphPlot[{{1 -> 2, \"x\"}, {2 -> 3, \"y\"}, {3 -> 1, \"z\"}}, \
         EdgeRenderingFunction -> ({Line[#1], Text[#3, Mean[#1]]} &)], \
         Text[s_, _] :> s, Infinity]"
      )
      .unwrap(),
      "{x, y, z}"
    );
  }

  /// An edge written from a styled vertex (`Style[a -> 0, …] -> b`) still
  /// gets its `{edge, label}` label: the drawn edge names the vertex
  /// without its `Style` wrapper.
  #[test]
  fn styled_endpoint_keeps_its_edge_label() {
    assert_eq!(
      interpret(
        "Cases[GraphPlot[{{Style[a -> 0, \"TraditionalForm\"] -> b, \"x\"}, \
         {c -> b, \"y\"}}, DirectedEdges -> True, VertexLabeling -> True], \
         Text[Style[s_String, ___], ___] :> s, Infinity]"
      )
      .unwrap(),
      "{x, y}"
    );
  }

  /// Regression: two edges joining the same vertices both showed the
  /// first edge's label, stacked at the middle of the straight line
  /// between the vertices instead of on their curves.
  #[test]
  fn parallel_edges_take_their_own_labels() {
    assert_eq!(
      interpret(
        "Cases[GraphPlot[{{a -> b, \"x\"}, {a -> b, \"y\"}, {c -> b, \"z\"}}, \
         DirectedEdges -> True, VertexLabeling -> True], \
         Text[Style[s_String, ___], ___] :> s, Infinity]"
      )
      .unwrap(),
      "{x, y, z}"
    );
  }

  /// The label distance between two parallel edges, for a given
  /// `MultiedgeStyle` setting.
  fn parallel_label_gap(style: &str) -> f64 {
    interpret(&format!(
      "g = GraphPlot[{{{{a -> b, \"x\"}}, {{a -> b, \"y\"}}}}, \
       MultiedgeStyle -> {style}]; \
       labels = Cases[g, Text[Style[_String, ___], p_, ___] :> p, Infinity]; \
       disks = Cases[g, Disk[p_, ___] :> p, Infinity]; \
       ToString[N[EuclideanDistance @@ labels / EuclideanDistance @@ disks]]"
    ))
    .unwrap()
    .parse()
    .unwrap()
  }

  /// `MultiedgeStyle -> d` spreads parallel edges apart by `d` times their
  /// length; `None` draws them on top of each other.
  #[test]
  fn multiedge_style_sets_the_spread() {
    let none = parallel_label_gap("None");
    let small = parallel_label_gap("0.1");
    let large = parallel_label_gap("0.3");
    assert!(none.abs() < 1e-9, "None: {none}");
    assert!((small - 0.1).abs() < 0.02, "0.1: {small}");
    assert!((large - 0.3).abs() < 0.05, "0.3: {large}");
  }

  /// The number of edge curves drawn for a graph with two self-loops and
  /// two ordinary edges, under a `SelfLoopStyle` setting.
  fn drawn_edges(self_loop_style: &str) -> String {
    interpret(&format!(
      "Length[Cases[GraphPlot[{{a -> a, a -> b, b -> b, b -> c}}, \
       VertexLabeling -> True{self_loop_style}], \
       _Line | _BezierCurve | _Arrow, Infinity]]"
    ))
    .unwrap()
  }

  /// Regression: `SelfLoopStyle -> None` was ignored, so every self-loop
  /// was still drawn as a circle next to its vertex.
  #[test]
  fn self_loop_style_none_hides_self_loops() {
    assert_eq!(drawn_edges(""), "4");
    assert_eq!(drawn_edges(", SelfLoopStyle -> Automatic"), "4");
    assert_eq!(drawn_edges(", SelfLoopStyle -> None"), "2");
  }
}

/// Regression: the automatic layout drew every tree in layers, so a large
/// tree (`GraphPlot` of a permutation tree, say) became a band of
/// overlapping disks. Like Wolfram, a small tree stays layered while a
/// large one gets a spring-electrical embedding with unit-length edges.
mod large_tree_layout {
  use super::*;

  #[test]
  fn small_tree_keeps_its_layers() {
    assert_eq!(
      interpret(
        "gp = GraphPlot[Table[Floor[i/2] -> i, {i, 2, 15}]]; \
         Length[Union[Round[gp[[1, 1, All, 2]], 0.001]]]"
      )
      .unwrap(),
      "4"
    );
  }

  #[test]
  fn large_tree_is_spread_by_springs() {
    assert_eq!(
      interpret(
        "edges = Table[Floor[i/2] -> i, {i, 2, 63}]; \
         pts = GraphPlot[edges][[1, 1]]; \
         {Length[Union[Round[pts[[All, 2]], 0.001]]] > 6, \
          Round[Mean[EuclideanDistance[pts[[#1]], pts[[#2]]] & @@@ \
            (List @@@ edges)], 0.001]}"
      )
      .unwrap(),
      "{True, 1.}"
    );
  }

  #[test]
  fn graph_uses_the_same_layout() {
    assert_eq!(
      interpret(
        "edges = Table[Floor[i/2] -> i, {i, 2, 63}]; \
         GraphEmbedding[Graph[edges]] == GraphPlot[edges][[1, 1]]"
      )
      .unwrap(),
      "True"
    );
  }
}

/// A plain `GraphPlot` is Wolfram's symbolic `Graphics[GraphicsComplex[
/// coords, {edges, vertices}], …]`: Demonstrations read the vertex
/// positions as `GraphPlot[g][[1, 1]]`. It used to be a flat primitive list.
mod graph_plot_graphics_complex {
  use super::*;

  #[test]
  fn undirected_edges_are_one_sorted_indexed_arrow() {
    assert_eq!(
      interpret(
        "gp = GraphPlot[{1 -> 2, 2 -> 3, 3 -> 1, 3 -> 4}]; \
         {Head[gp[[1]]], Length[gp[[1, 1]]], gp[[1, 2, 1, 2]], \
         gp[[1, 2, 1, 3, 1, 1]], Head /@ Rest[gp[[1, 2, 2]]], gp[[2]]}"
      )
      .unwrap(),
      "{GraphicsComplex, 4, Arrowheads[0.], {{1, 2}, {1, 3}, {2, 3}, {3, 4}}, \
       {Disk, Disk, Disk, Disk}, {FormatType -> TraditionalForm, \
       FrameTicks -> None}}"
    );
  }

  #[test]
  fn explicit_coordinates_keep_the_callers_units() {
    assert_eq!(
      interpret(
        "GraphPlot[{1 -> 2, 2 -> 3}, \
         VertexCoordinates -> {{0, 0}, {4, 0}, {4, 3}}][[1, 1]]"
      )
      .unwrap(),
      "{{0., 0.}, {4., 0.}, {4., 3.}}"
    );
  }

  #[test]
  fn directed_edges_get_medium_arrowheads() {
    assert_eq!(
      interpret(
        "gp = GraphPlot[{1 -> 2}, DirectedEdges -> True]; \
         {gp[[1, 2, 1, 1]], gp[[1, 2, 1, 3, 1]]}"
      )
      .unwrap(),
      "{Arrowheads[Medium], {1, 2}}"
    );
    assert_eq!(
      interpret("GraphPlot[Graph[{1 -> 2, 2 -> 3}]][[1, 2, 1, 3, 1]]").unwrap(),
      "{{1, 2}, {2, 3}}"
    );
  }

  /// `GraphPlot` builds an undirected graph out of a rule list, so an
  /// acyclic rule list is laid out like its undirected edges (spring
  /// embedded) instead of being layered like a digraph.
  #[test]
  fn acyclic_rule_list_is_laid_out_undirected() {
    assert_eq!(
      interpret(
        "r = Flatten[Table[{If[j < 5, {i, j} -> {i, j + 1}, Nothing], \
         If[i < 3, {i, j} -> {i + 1, j}, Nothing]}, {i, 3}, {j, 5}]]; \
         {GraphPlot[r][[1, 1]] === GraphPlot[UndirectedEdge @@@ r][[1, 1]], \
         ExportString[GraphPlot[r, VertexRenderingFunction -> ({} &)], \"SVG\"] === \
         ExportString[GraphPlot[UndirectedEdge @@@ r, \
         VertexRenderingFunction -> ({} &)], \"SVG\"]}"
      )
      .unwrap(),
      "{True, True}"
    );
  }
}

/// `GraphPlot` reports a computed layout in its own units — edges 1 long on
/// average, starting at the origin — to its rendering functions and to the
/// graphics `Show`n with it. A Demonstration centers a caption in a cycle
/// this way; the drawing used to stay on the internal [-1, 1] scale, so the
/// caption landed far outside the cycle.
mod graph_plot_units {
  use super::*;

  const CYCLE: &str = "Table[i -> Mod[i, 12] + 1, {i, 12}]";

  #[test]
  fn rendering_functions_see_unit_edges_from_the_origin() {
    assert_eq!(
      interpret(&format!(
        "pts = Cases[GraphPlot[{CYCLE}, \
         VertexRenderingFunction -> (Point[#] &)], Point[p_] :> p, \
         Infinity]; {{Length[pts], Min /@ Transpose[pts], \
         Round[Mean[Norm /@ (pts - RotateLeft[pts])], 1/100]}}"
      ))
      .unwrap(),
      "{12, {0., 0.}, 1}"
    );
    // An edge function gets its endpoints (cut back to the vertex
    // markers) in the same units.
    assert_eq!(
      interpret(&format!(
        "segs = Cases[GraphPlot[{CYCLE}, \
         EdgeRenderingFunction -> (Line[#1] &)], Line[p_] :> p, Infinity]; \
         {{Length[segs], Round[10 Mean[Norm[Subtract @@ #] & /@ segs]]}}"
      ))
      .unwrap(),
      "{12, 9}"
    );
  }

  #[test]
  fn shown_graphics_share_the_coordinates() {
    // Twelve unit edges make a ring of radius 1 / (2 Sin[Pi/12]) ≈ 1.93
    // that starts at the origin, so its middle is near {1.9, 1.9}: a red
    // disk placed there by hand lands inside the ring of vertices.
    let svg = interpret(&format!(
      "ExportString[Show[GraphPlot[{CYCLE}, \
       VertexRenderingFunction -> (Point[#] &)], \
       Graphics[{{Red, Disk[{{1.9, 1.9}}, 0.2]}}]], \"SVG\"]"
    ))
    .unwrap();
    let attr = |tag: &str, name: &str| -> f64 {
      let start = tag.find(&format!(" {name}=\"")).unwrap() + name.len() + 3;
      tag[start..].split('"').next().unwrap().parse().unwrap()
    };
    let root = &svg[..svg.find('>').unwrap()];
    let (w, h) = (attr(root, "width"), attr(root, "height"));
    let red = svg
      .split('<')
      .find(|t| t.starts_with("ellipse") && t.contains("rgb(255,0,0)"))
      .unwrap_or_else(|| panic!("no red disk: {svg}"));
    let (cx, cy) = (attr(red, "cx"), attr(red, "cy"));
    let ring: Vec<(f64, f64)> = svg
      .split('<')
      .filter(|t| t.starts_with("circle"))
      .map(|t| (attr(t, "cx"), attr(t, "cy")))
      .collect();
    assert_eq!(ring.len(), 12, "SVG: {svg}");
    let mean = |f: fn(&(f64, f64)) -> f64| {
      ring.iter().map(f).sum::<f64>() / ring.len() as f64
    };
    assert!(
      (cx - mean(|p| p.0)).abs() < 0.05 * w
        && (cy - mean(|p| p.1)).abs() < 0.05 * h,
      "disk at ({cx}, {cy}) is not in the ring's middle: {svg}"
    );
  }
}

/// A `Method` list with a suboption of the pre-version-6 GraphPlot
/// (`MaxIterations`, `"Rotation"`) draws with that implementation, which
/// annotates the picture with its layout (Demonstration
/// GraphEmbeddingTrajectories reads `VertexCoordinateRules /. g[[1, 2]]`).
mod graph_plot_pre_v6_method {
  use super::*;

  #[test]
  fn annotation_carries_the_layout() {
    assert_eq!(
      interpret(
        "g = GraphPlot[{1 -> 2, 2 -> 3, 3 -> 1, 3 -> 4}, Method -> \
         {\"SpringElectricalEmbedding\", \"Rotation\" -> False, \
         MaxIterations -> 3}, ImageSize -> {250, 250}, AspectRatio -> 1]; \
         c = VertexCoordinateRules /. g[[1, 2]]; \
         {Head[g[[1]]], Head[g[[1, 1]]], Dimensions[c], Min /@ Transpose[c], \
         c === g[[1, 1, 1]], g[[1, 1, 2, 1]], g[[1, 1, 2, 2]], g[[1, 1, 3]], \
         Rest[List @@ g]}"
      )
      .unwrap(),
      "{Annotation, GraphicsComplex, {4, 2}, {0., 0.}, True, \
       {RGBColor[0.5, 0., 0.], Line[{{1, 2}, {2, 3}, {3, 1}, {3, 4}}]}, \
       {RGBColor[0, 0, 0.7], Tooltip[Point[1], 1], Tooltip[Point[2], 2], \
       Tooltip[Point[3], 3], Tooltip[Point[4], 4]}, {}, \
       {FrameTicks -> None, PlotRange -> All, PlotRangePadding -> Scaled[0.1], \
       AspectRatio -> 1, ImageSize -> {250, 250}}}"
    );
  }

  #[test]
  fn vertex_labeling_frames_the_names() {
    assert_eq!(
      interpret(
        "GraphPlot[{a -> b}, VertexLabeling -> True, \
         Method -> {\"SpringEmbedding\", \"Rotation\" -> False}][[1, 1, 2, 2]]"
      )
      .unwrap(),
      "{Text[Framed[a, {Background -> RGBColor[1, 1, 0.8], \
       FrameStyle -> RGBColor[0.94, 0.85, 0.36], FrameMargins -> Automatic}], 1], \
       Text[Framed[b, {Background -> RGBColor[1, 1, 0.8], \
       FrameStyle -> RGBColor[0.94, 0.85, 0.36], FrameMargins -> Automatic}], 2]}"
    );
  }
}

/// Regression: `GraphPlot[m]` takes a bare adjacency matrix directly
/// (documented for GraphPlot, unlike plain `Graph[m]` which needs
/// `AdjacencyGraph[m]`). It used to stay unevaluated because the matrix
/// was forwarded straight to `Graph[m]`, which only understands an edge
/// list or an already-split `{vertices}, {edges}` pair.
mod graph_plot_from_matrix {
  use super::*;

  #[test]
  fn renders_graphics() {
    assert_eq!(
      interpret("Head[GraphPlot[{{0, 1, 1}, {1, 0, 0}, {1, 0, 0}}]]").unwrap(),
      "Graphics"
    );
  }

  #[test]
  fn undirected_symmetric_vertex_and_edge_count() {
    let svg = interpret(
      "ExportString[GraphPlot[{{0, 1, 1}, {1, 0, 0}, {1, 0, 0}}], \"SVG\"]",
    )
    .unwrap();
    assert_eq!(svg.matches("<ellipse").count(), 3, "SVG: {svg}");
    assert_eq!(svg.matches("<polyline").count(), 2, "SVG: {svg}");
  }

  #[test]
  fn directed_asymmetric_vertex_and_edge_count() {
    let svg = interpret(
      "ExportString[GraphPlot[{{0, 1, 0}, {0, 0, 1}, {1, 0, 0}}], \"SVG\"]",
    )
    .unwrap();
    assert_eq!(svg.matches("<ellipse").count(), 3, "SVG: {svg}");
    assert_eq!(svg.matches("<polyline").count(), 3, "SVG: {svg}");
  }

  /// GraphPlot's own options (e.g. SelfLoopStyle, VertexLabeling,
  /// DirectedEdges) still apply when the argument is a matrix rather than
  /// an edge list.
  #[test]
  fn accepts_graphplot_options() {
    assert_eq!(
      interpret(
        "Head[GraphPlot[{{0, 1, 0}, {1, 0, 1}, {0, 1, 0}}, SelfLoopStyle -> True, VertexLabeling -> True, DirectedEdges -> True]]"
      )
      .unwrap(),
      "Graphics"
    );
  }

  /// A positive integer entry `k` of the matrix joins its two vertices by
  /// `k` parallel edges, which `MultiedgeStyle` fans out.
  #[test]
  fn integer_entries_draw_parallel_edges() {
    for (matrix, edges) in [
      ("{{0, 3, 0}, {0, 0, 1}, {0, 0, 0}}", 4),
      ("{{0, 2, 1}, {2, 0, 0}, {1, 0, 0}}", 3),
    ] {
      let svg = interpret(&format!(
        "ExportString[GraphPlot[{matrix}, MultiedgeStyle -> All, \
         VertexLabeling -> True], \"SVG\"]"
      ))
      .unwrap();
      assert_eq!(svg.matches("<polyline").count(), edges, "{matrix}: {svg}");
    }
  }

  /// A large bundle of parallel edges stays close to the straight edge
  /// instead of fanning out far beyond the vertices.
  #[test]
  fn many_parallel_edges_stay_within_the_plot() {
    let svg = interpret(
      "ExportString[GraphPlot[{{0, 40}, {0, 0}}, MultiedgeStyle -> All], \
       \"SVG\"]",
    )
    .unwrap();
    assert_eq!(svg.matches("<polyline").count(), 40, "{svg}");
    let tag = &svg[..svg.find('>').unwrap()];
    assert!(tag.contains("width=\"360"), "{tag}");
    // The two vertices sit side by side, so the drawing stays wide and
    // flat rather than growing tall around a fan of huge arcs.
    let height: f64 = tag
      .split("height=\"")
      .nth(1)
      .and_then(|h| h.split('"').next())
      .and_then(|h| h.parse().ok())
      .unwrap();
    assert!(height < 200.0, "{tag}");
  }

  /// AdjacencyGraph itself must keep working after the shared matrix
  /// conversion was factored out for reuse by GraphPlot.
  #[test]
  fn adjacency_graph_still_works() {
    assert_eq!(
      interpret("EdgeList[AdjacencyGraph[{{0, 1, 0}, {0, 0, 1}, {1, 0, 0}}]]")
        .unwrap(),
      "{1  2, 2  3, 3  1}"
    );
  }
}

mod path_graph {
  use super::*;

  #[test]
  fn basic() {
    assert_eq!(
      interpret("VertexList[PathGraph[{1, 2, 3, 4}]]").unwrap(),
      "{1, 2, 3, 4}"
    );
    assert_eq!(
      interpret("EdgeList[PathGraph[{1, 2, 3, 4}]]").unwrap(),
      "{1  2, 2  3, 3  4}"
    );
  }

  #[test]
  fn with_symbols() {
    assert_eq!(
      interpret("VertexList[PathGraph[{a, b, c}]]").unwrap(),
      "{a, b, c}"
    );
    assert_eq!(
      interpret("EdgeList[PathGraph[{a, b, c}]]").unwrap(),
      "{a  b, b  c}"
    );
  }
}

mod vertex_count {
  use super::*;

  #[test]
  fn complete_graph() {
    assert_eq!(interpret("VertexCount[CompleteGraph[5]]").unwrap(), "5");
  }

  #[test]
  fn path_graph() {
    assert_eq!(interpret("VertexCount[PathGraph[{1, 2, 3}]]").unwrap(), "3");
  }

  // VertexCount[graph, patt] counts the vertices matching the pattern.
  #[test]
  fn pattern_form() {
    assert_eq!(interpret("VertexCount[CompleteGraph[5], _]").unwrap(), "5");
    assert_eq!(
      interpret("VertexCount[CompleteGraph[5], _?EvenQ]").unwrap(),
      "2"
    );
  }
}

// VertexList[graph, patt] / EdgeList[graph, patt] keep the matching elements.
mod vertex_edge_list_pattern {
  use super::*;

  #[test]
  fn vertex_list_pattern() {
    assert_eq!(
      interpret("VertexList[CompleteGraph[5], _?OddQ]").unwrap(),
      "{1, 3, 5}"
    );
    // An integer is a literal-value pattern, not a count.
    assert_eq!(
      interpret("VertexList[Graph[{1 -> 2, 2 -> 3, 1 <-> 3}], 2]").unwrap(),
      "{2}"
    );
  }

  #[test]
  fn edge_list_pattern() {
    let g = "Graph[{1 -> 2, 2 -> 3, 1 <-> 3}]";
    assert_eq!(
      interpret(&format!("Length[EdgeList[{g}, _DirectedEdge]]")).unwrap(),
      "2"
    );
    assert_eq!(
      interpret(&format!("Length[EdgeList[{g}, _UndirectedEdge]]")).unwrap(),
      "1"
    );
  }
}

mod edge_count {
  use super::*;

  #[test]
  fn complete_graph() {
    assert_eq!(interpret("EdgeCount[CompleteGraph[5]]").unwrap(), "10");
  }

  #[test]
  fn path_graph() {
    assert_eq!(
      interpret("EdgeCount[PathGraph[{1, 2, 3, 4}]]").unwrap(),
      "3"
    );
  }

  // EdgeCount[graph, patt] counts the edges matching the pattern. A blank
  // matches every edge; a bare head (UndirectedEdge) matches none.
  #[test]
  fn pattern_blank_and_bare_head() {
    assert_eq!(interpret("EdgeCount[CompleteGraph[5], _]").unwrap(), "10");
    assert_eq!(
      interpret("EdgeCount[CompleteGraph[5], UndirectedEdge]").unwrap(),
      "0"
    );
    assert_eq!(
      interpret("EdgeCount[CompleteGraph[5], _UndirectedEdge]").unwrap(),
      "10"
    );
  }

  // A mixed graph distinguishes directed and undirected edges by pattern.
  #[test]
  fn pattern_mixed_graph() {
    let g = "Graph[{1 -> 2, 2 -> 3, 1 <-> 3}]";
    assert_eq!(interpret(&format!("EdgeCount[{g}, _]")).unwrap(), "3");
    assert_eq!(
      interpret(&format!("EdgeCount[{g}, _DirectedEdge]")).unwrap(),
      "2"
    );
    assert_eq!(
      interpret(&format!("EdgeCount[{g}, _UndirectedEdge]")).unwrap(),
      "1"
    );
  }
}

mod vertex_degree {
  use super::*;

  #[test]
  fn all_degrees() {
    assert_eq!(
      interpret("VertexDegree[CompleteGraph[4]]").unwrap(),
      "{3, 3, 3, 3}"
    );
  }

  #[test]
  fn single_vertex() {
    assert_eq!(interpret("VertexDegree[CompleteGraph[5], 1]").unwrap(), "4");
  }

  #[test]
  fn path_graph_degrees() {
    assert_eq!(
      interpret("VertexDegree[PathGraph[{1, 2, 3, 4}]]").unwrap(),
      "{1, 2, 2, 1}"
    );
  }
}

mod graph_embedding {
  use super::*;

  /// A long mesh strip must come out unfolded: the single-level spring
  /// layout folded a 4 x 60 grid over itself (39 edge crossings) until
  /// large components were refined level by level from a coarsened graph.
  #[test]
  fn long_grid_strip_has_no_edge_crossings() {
    assert_eq!(
      interpret(
        "g = Graph[Flatten[Table[{If[j < 60, {i, j} <-> {i, j + 1}, Nothing], \
         If[i < 4, {i, j} <-> {i + 1, j}, Nothing]}, {i, 4}, {j, 60}]]]; \
         c = AssociationThread[VertexList[g], GraphEmbedding[g]]; \
         segs = {c[#[[1]]], c[#[[2]]]} & /@ EdgeList[g]; \
         o[a_, b_, p_] := Sign[(b - a)[[1]] (p - a)[[2]] - (b - a)[[2]] (p - a)[[1]]]; \
         x[{p1_, p2_}, {q1_, q2_}] := \
           o[p1, p2, q1] o[p1, p2, q2] < 0 && o[q1, q2, p1] o[q1, q2, p2] < 0; \
         Count[Subsets[segs, {2}], s_ /; x @@ s]"
      )
      .unwrap(),
      "0"
    );
  }

  /// The strip is stretched out: its corners lie about as far apart as the
  /// strip is long (in mean edge lengths), where the folded layout brought
  /// them within half of that.
  #[test]
  fn long_grid_strip_is_stretched_out() {
    assert_eq!(
      interpret(
        "g = Graph[Flatten[Table[{If[j < 80, {i, j} <-> {i, j + 1}, Nothing], \
         If[i < 3, {i, j} <-> {i + 1, j}, Nothing]}, {i, 3}, {j, 80}]]]; \
         c = AssociationThread[VertexList[g], GraphEmbedding[g]]; \
         d = EuclideanDistance[c[#[[1]]], c[#[[2]]]] & /@ EdgeList[g]; \
         EuclideanDistance[c[{1, 1}], c[{3, 80}]] / (Sqrt[79^2 + 2^2] Mean[d]) > 0.9"
      )
      .unwrap(),
      "True"
    );
  }

  #[test]
  fn complete_graph_3() {
    assert_eq!(
      interpret("GraphEmbedding[CompleteGraph[3]]").unwrap(),
      "{{-0.8660254037844388, -0.5}, {0.8660254037844384, -0.5}, {0., 1.}}"
    );
  }

  #[test]
  fn complete_graph_4() {
    assert_eq!(
      // A triangle around its center (`"StarEmbedding"`).
      interpret("GraphEmbedding[CompleteGraph[4]]").unwrap(),
      "{{0., 0.}, {0.8660254037844384, -0.5}, {0., 1.}, {-0.8660254037844392, -0.5}}"
    );
  }

  #[test]
  fn directed_graph() {
    assert_eq!(
      interpret("GraphEmbedding[Graph[{1 -> 2, 2 -> 3, 3 -> 1}]]").unwrap(),
      "{{-0.8660254037844388, -0.5}, {0.8660254037844384, -0.5}, {0., 1.}}"
    );
  }

  /// Directed edges whose undirected shape is one 4-cycle are laid out
  /// around the circle in cycle order, so no two edges cross: every edge
  /// joins neighbors on the circle (a side of the square, length √2).
  #[test]
  fn directed_square_follows_its_cycle() {
    assert_eq!(
      interpret(
        "g = Graph[{a -> x, b -> y, a -> y, b -> x}]; \
         pos = AssociationThread[VertexList[g], GraphEmbedding[g]]; \
         Union[Round[EuclideanDistance[pos[#[[1]]], pos[#[[2]]]]^2, 10.^-6] & \
           /@ EdgeList[g]]"
      )
      .unwrap(),
      "{2.}"
    );
  }

  #[test]
  fn single_edge() {
    assert_eq!(
      interpret("GraphEmbedding[Graph[{1 -> 2}]]").unwrap(),
      "{{1., 0.}, {0., 0.}}"
    );
  }

  #[test]
  fn path_graph() {
    assert_eq!(
      // A path lies on a line.
      interpret("GraphEmbedding[PathGraph[{1, 2, 3, 4}]]").unwrap(),
      "{{0., 0.}, {1., 0.}, {2., 0.}, {3., 0.}}"
    );
  }

  #[test]
  fn non_graph_unevaluated() {
    assert_eq!(
      interpret("GraphEmbedding[42]").unwrap(),
      "GraphEmbedding[42]"
    );
  }

  #[test]
  fn with_method_argument() {
    // The method replaces the graph's own layout: "CircularEmbedding"
    // orders the triangle 1, 3, 2 round the circle, as wolframscript does.
    assert_eq!(
      interpret("GraphEmbedding[CompleteGraph[3], \"CircularEmbedding\"]")
        .unwrap(),
      "{{-0.8660254037844388, -0.5}, {0., 1.}, {0.8660254037844384, -0.5}}"
    );
  }

  #[test]
  fn length_matches_vertex_count() {
    assert_eq!(
      interpret("Length[GraphEmbedding[CompleteGraph[5]]]").unwrap(),
      "5"
    );
  }

  #[test]
  fn each_coordinate_is_pair() {
    assert_eq!(
      interpret("Length[GraphEmbedding[CompleteGraph[3]][[1]]]").unwrap(),
      "2"
    );
  }
}

mod net_graph {
  use super::*;

  #[test]
  fn unevaluated() {
    assert_eq!(
      interpret("NetGraph[{1, 2}, {1 -> 2}]").unwrap(),
      "NetGraph[{1, 2}, {1 -> 2}]"
    );
  }

  #[test]
  fn head() {
    assert_eq!(
      interpret("Head[NetGraph[{1, 2}, {1 -> 2}]]").unwrap(),
      "NetGraph"
    );
  }

  #[test]
  fn attributes() {
    assert_eq!(
      interpret("Attributes[NetGraph]").unwrap(),
      "{Protected, ReadProtected}"
    );
  }
}

mod find_maximum_flow {
  use super::*;

  #[test]
  fn simple_two_paths() {
    assert_eq!(
      interpret("FindMaximumFlow[Graph[{1 -> 2, 2 -> 3, 1 -> 3}], 1, 3]")
        .unwrap(),
      "2"
    );
  }

  #[test]
  fn linear_graph() {
    assert_eq!(
      interpret("FindMaximumFlow[Graph[{1 -> 2, 2 -> 3}], 1, 3]").unwrap(),
      "1"
    );
  }

  #[test]
  fn symbolic_vertices() {
    assert_eq!(
      interpret("FindMaximumFlow[Graph[{a -> b, b -> c, a -> c}], a, c]")
        .unwrap(),
      "2"
    );
  }

  #[test]
  fn no_path() {
    assert_eq!(
      interpret("FindMaximumFlow[Graph[{1 -> 2, 3 -> 4}], 1, 4]").unwrap(),
      "0"
    );
  }

  #[test]
  fn bottleneck() {
    // 1->2, 1->3, 2->4, 3->4: two paths, each capacity 1, max flow = 2
    assert_eq!(
      interpret(
        "FindMaximumFlow[Graph[{1 -> 2, 1 -> 3, 2 -> 4, 3 -> 4}], 1, 4]"
      )
      .unwrap(),
      "2"
    );
  }
}

mod voronoi_mesh {
  use super::*;

  #[test]
  fn region_bounds_clip_the_cells() {
    assert_eq!(
      interpret(
        "MeshPrimitives[VoronoiMesh[{{0., 0}, {1, 0}, {0, 1}}, \
         {{-1, 2}, {-1, 2}}], 2]"
      )
      .unwrap(),
      "{Polygon[{{0.5, -1.}, {0.5, 0.5}, {-1., 0.5}, {-1., -1.}}], \
       Polygon[{{2., -1.}, {2., 2.}, {0.5, 0.5}, {0.5, -1.}}], \
       Polygon[{{-1., 0.5}, {0.5, 0.5}, {2., 2.}, {-1., 2.}}]}"
    );
  }

  #[test]
  fn malformed_region_bounds_stay_unevaluated() {
    assert_eq!(
      interpret("VoronoiMesh[{{0, 0}, {1, 0}, {0, 1}}, x]").unwrap(),
      "VoronoiMesh[{{0, 0}, {1, 0}, {0, 1}}, x]"
    );
  }

  #[test]
  fn unevaluated_non_list() {
    assert_eq!(interpret("VoronoiMesh[x]").unwrap(), "VoronoiMesh[x]");
  }

  #[test]
  fn head() {
    assert_eq!(interpret("Head[VoronoiMesh]").unwrap(), "Symbol");
  }

  #[test]
  fn single_point_returns_empty_region() {
    assert_eq!(
      interpret("VoronoiMesh[{{0, 0}}]").unwrap(),
      "EmptyRegion[2]"
    );
  }

  #[test]
  fn zero_points_returns_unevaluated() {
    assert_eq!(interpret("VoronoiMesh[{}]").unwrap(), "VoronoiMesh[{}]");
  }

  #[test]
  fn two_points_produces_mesh_region() {
    let result = interpret("VoronoiMesh[{{0, 0}, {1, 0}}]").unwrap();
    assert_eq!(result, "-Graphics-", "Got: {result}");
  }

  #[test]
  fn three_points_produces_mesh_region() {
    let result = interpret("VoronoiMesh[{{0, 0}, {1, 0}, {0, 1}}]").unwrap();
    assert_eq!(result, "-Graphics-", "Got: {result}");
  }

  #[test]
  fn five_points_produces_mesh_region() {
    let result =
      interpret("VoronoiMesh[{{0, 0}, {1, 0}, {0, 1}, {1, 1}, {0.5, 0.5}}]")
        .unwrap();
    assert_eq!(result, "-Graphics-", "Got: {result}");
  }

  #[test]
  fn collinear_points_produces_mesh_region() {
    let result = interpret("VoronoiMesh[{{0, 0}, {1, 0}, {2, 0}}]").unwrap();
    assert_eq!(result, "-Graphics-", "Got: {result}");
  }

  #[test]
  fn result_is_mesh_region() {
    assert_eq!(
      interpret("Head[VoronoiMesh[{{0, 0}, {1, 0}, {0, 1}}]]").unwrap(),
      "MeshRegion"
    );
  }

  #[test]
  fn non_numeric_returns_empty_region() {
    assert_eq!(
      interpret("VoronoiMesh[{{a, b}, {c, d}}]").unwrap(),
      "EmptyRegion[2]"
    );
  }

  #[test]
  fn svg_export() {
    let result = interpret(
      "ExportString[VoronoiMesh[{{0, 0}, {1, 0}, {0, 1}, {1, 1}, {0.5, 0.5}}], \"SVG\"]"
    ).unwrap();
    assert!(result.contains("<svg"));
    assert!(result.contains("<polygon"));
  }

  #[test]
  fn symmetric_square() {
    // 4 corners of unit square should produce 4 cells in a MeshRegion
    let result =
      interpret("VoronoiMesh[{{0, 0}, {1, 0}, {0, 1}, {1, 1}}]").unwrap();
    assert_eq!(result, "-Graphics-", "Got: {result}");
  }

  #[test]
  fn show_overlay_with_points() {
    // Show[VoronoiMesh[pts], Graphics[{Point[pts]}]] should render both
    let result = interpret(
      "ExportString[Show[VoronoiMesh[{{0,0},{1,0},{0,1},{1,1}}], Graphics[{Point[{{0,0},{1,0},{0,1},{1,1}}]}]], \"SVG\"]"
    ).unwrap();
    assert!(
      result.contains("<polygon"),
      "Should contain Voronoi polygons"
    );
    assert!(result.contains("<circle"), "Should contain overlay points");
  }
}

mod show_graph {
  use super::*;

  #[test]
  fn show_graph_is_graphics() {
    assert_eq!(
      interpret("Head[Show[Graph[{1 -> 2, 2 -> 3}]]]").unwrap(),
      "Graphics"
    );
    assert_eq!(
      interpret(
        "Head[Show[{PolyhedronData[\"Cube\", \"Skeleton\"], {}}, ImageSize -> {450, 450}]]"
      )
      .unwrap(),
      "Graphics"
    );
  }

  #[test]
  fn show_graph_keeps_graph_and_overlay() {
    let result = interpret(
      "ExportString[Show[Graph[{1 -> 2, 2 -> 3}], Graphics[{Blue, Point[{{3, 3}}]}]], \"SVG\"]",
    )
    .unwrap();
    assert!(result.contains("<ellipse"), "graph vertices missing");
    assert!(result.contains("<circle"), "overlay point missing");
  }
}

mod expression_graph {
  use super::*;

  #[test]
  fn single_atom() {
    assert_eq!(interpret("VertexList[ExpressionGraph[x]]").unwrap(), "{1}");
    assert_eq!(interpret("EdgeList[ExpressionGraph[x]]").unwrap(), "{}");
  }

  #[test]
  fn simple_function() {
    assert_eq!(
      interpret("EdgeList[ExpressionGraph[f[x, y]]]").unwrap(),
      "{1  2, 1  3}"
    );
  }

  #[test]
  fn nested_function() {
    assert_eq!(
      interpret("EdgeList[ExpressionGraph[f[x, g[y, z]]]]").unwrap(),
      "{1  2, 1  3, 3  4, 3  5}"
    );
  }

  #[test]
  fn plus_times() {
    assert_eq!(
      interpret("VertexList[ExpressionGraph[a + b*c]]").unwrap(),
      "{1, 2, 3, 4, 5}"
    );
    assert_eq!(
      interpret("EdgeList[ExpressionGraph[a + b*c]]").unwrap(),
      "{1  2, 1  3, 3  4, 3  5}"
    );
  }

  #[test]
  fn list_expression() {
    assert_eq!(
      interpret("EdgeList[ExpressionGraph[{a, b, c}]]").unwrap(),
      "{1  2, 1  3, 1  4}"
    );
  }

  #[test]
  fn vertex_count() {
    assert_eq!(
      interpret("VertexCount[ExpressionGraph[a + b^2 + c^3 + d]]").unwrap(),
      "9"
    );
  }
}

mod graph_rendering {
  use super::*;

  #[test]
  fn undirected_graph_renders() {
    // Graph summarizes as `<vertex_count>, <edge_count>`.
    assert_eq!(
      interpret("Graph[{1  2, 2  3, 3  1}]").unwrap(),
      "Graph[<3>, <3>]"
    );
  }

  #[test]
  fn directed_graph_renders() {
    assert_eq!(
      interpret("Graph[{1  2, 2  3, 3  1}]").unwrap(),
      "Graph[<3>, <3>]"
    );
  }

  #[test]
  fn graph_rule_edges_with_explicit_vertices_render() {
    let result =
      interpret("ExportString[Graph[{1, 2, 3}, {1 -> 2, 2 -> 3}], \"SVG\"]")
        .unwrap();
    assert!(result.contains("<svg"));
    assert_eq!(
      interpret("EdgeList[Graph[{a, b}, {a -> b}]] === {DirectedEdge[a, b]}")
        .unwrap(),
      "True"
    );
  }

  #[test]
  fn graph_tooltip_vertices_match_plain_edge_endpoints() {
    assert_eq!(
      interpret(
        "Length[EdgeList[Graph[{Tooltip[1, \"a\"], Tooltip[2, \"b\"]}, {1 -> 2}]]]"
      )
      .unwrap(),
      "1"
    );
    let result = interpret(
      "ExportString[Graph[{Tooltip[1, \"a\"], Tooltip[2, \"b\"]}, {1 -> 2}, VertexCoordinates -> {{0, 0}, {1, 1}}], \"SVG\"]",
    )
    .unwrap();
    assert!(
      result.contains("<line")
        || result.contains("<path")
        || result.contains("<polyline")
    );
  }

  #[test]
  fn graph_with_vertex_style() {
    let result = interpret(
      "ExportString[Graph[{1  2, 2  3, 3  1}, VertexStyle -> Orange], \"SVG\"]"
    ).unwrap();
    assert!(result.contains("rgb(255,128,0)"));
  }

  #[test]
  fn graph_with_edge_style() {
    let result = interpret(
      "ExportString[Graph[{1  2, 2  3}, EdgeStyle -> Red], \"SVG\"]",
    )
    .unwrap();
    assert!(result.contains("rgb(255,0,0)"));
  }

  #[test]
  fn graph_with_vertex_labels() {
    let result = interpret(
      "ExportString[Graph[{1  2, 2  3}, VertexLabels -> \"Name\"], \"SVG\"]",
    )
    .unwrap();
    assert!(result.contains(">1</text>"));
    assert!(result.contains(">2</text>"));
    assert!(result.contains(">3</text>"));
  }

  #[test]
  fn graph_with_labeled_edge() {
    let result = interpret(
      "ExportString[Graph[{1  2, Labeled[2  3, \"hello\"]}], \"SVG\"]",
    )
    .unwrap();
    assert!(result.contains(">hello</text>"));
  }

  #[test]
  fn graph_labeled_edge_label_is_black() {
    // Regression: edge labels previously inherited the edge's gray stroke
    // color instead of being rendered in black.
    let result = interpret(
      "ExportString[Graph[{1 <-> 2, 2 <-> 3, Labeled[3 <-> 1, \"hello\"]}, VertexLabels -> \"Name\"], \"SVG\"]"
    ).unwrap();
    let hello_tag = result
      .lines()
      .find(|l| l.contains(">hello</text>"))
      .expect("edge label should be rendered");
    assert!(
      hello_tag.contains("fill=\"rgb(0,0,0)\""),
      "edge label should be black, got: {hello_tag}"
    );
  }

  #[test]
  fn graph_with_diamond_shape() {
    let result = interpret(
      "ExportString[Graph[{1  2}, VertexShapeFunction -> \"Diamond\"], \"SVG\"]"
    ).unwrap();
    // Diamond is rendered as polygon with 4 points
    assert!(result.contains("<polygon"));
  }

  #[test]
  fn graph_with_directive_vertex_style() {
    let result = interpret(
      "ExportString[Graph[{1  2}, VertexStyle -> Directive[Orange, EdgeForm[Orange]]], \"SVG\"]"
    ).unwrap();
    assert!(result.contains("rgb(255,128,0)"));
  }

  #[test]
  fn graph_internal_edge_encoding_undirected_side() {
    // A `Graph` restored via `Uncompress[Compress[…]]` (a Demonstration
    // embedding a pre-built graph) encodes its edges as
    // `{directedPairs, undirectedPairs}` — 1-based index pairs into the
    // vertex list, `Null` for whichever side is empty — rather than the
    // public `UndirectedEdge`/`DirectedEdge` list a typed `Graph[…]` call
    // uses. This must normalize to real edges instead of rendering three
    // disconnected vertices.
    let result = interpret(
      "ExportString[Graph[{1, 2, 3}, {Null, {{1, 2}, {2, 3}}}], \"SVG\"]",
    )
    .unwrap();
    assert_eq!(result.matches("<ellipse").count(), 3);
    assert_eq!(result.matches("<polyline").count(), 2);
    // Undirected: no arrowhead polygons.
    assert_eq!(result.matches("<polygon").count(), 0);
  }

  #[test]
  fn graph_internal_edge_encoding_directed_side() {
    let result = interpret(
      "ExportString[Graph[{1, 2, 3}, {{{1, 2}, {2, 3}}, Null}], \"SVG\"]",
    )
    .unwrap();
    assert_eq!(result.matches("<ellipse").count(), 3);
    // Directed: one arrowhead polygon per edge.
    assert_eq!(result.matches("<polygon").count(), 2);
  }

  // `EdgeList` (and other functions that inspect a Graph's raw arguments
  // directly, rather than going through `graph_ast`'s rendering path) must
  // normalize the internal index-pair encoding too — not just Graph[…]'s
  // own SVG export. Before this, `EdgeList` on such a Graph returned the
  // `{directedPairs, undirectedPairs}` literal itself instead of edges.
  #[test]
  fn edge_list_normalizes_internal_index_pair_encoding() {
    assert_eq!(
      interpret("EdgeList[Graph[{1, 2, 3}, {Null, {{1, 2}, {2, 3}}}]]")
        .unwrap(),
      "{1 \u{f3d4} 2, 2 \u{f3d4} 3}"
    );
  }

  // A `NetworkGraphics` box (cached, e.g., when a Demonstration pastes
  // `GraphData[…]`'s output literally instead of calling it live) stores a
  // graph's edges as a `SparseArray` adjacency matrix in compressed-row
  // form, not as an index-pair list or a plain edge list. `EdgeList` must
  // decode that shape too, deduplicating the symmetric undirected matrix
  // to one edge per pair.
  #[test]
  fn edge_list_normalizes_sparse_array_adjacency_undirected() {
    // Vertices 1-4 with a triangle on {1, 2, 3} and 4 left isolated:
    // row 1 -> cols {2, 3}, row 2 -> cols {1, 3}, row 3 -> cols {1, 2},
    // row 4 -> none.
    let result = interpret(
      "EdgeList[Graph[{1, 2, 3, 4}, {Null, \
       SparseArray[Automatic, {4, 4}, 0, \
       {1, {{0, 2, 4, 6, 6}, {{2}, {3}, {1}, {3}, {1}, {2}}}, Pattern}]}]]",
    )
    .unwrap();
    assert_eq!(result, "{1 \u{f3d4} 2, 1 \u{f3d4} 3, 2 \u{f3d4} 3}");
  }

  #[test]
  fn edge_list_normalizes_sparse_array_adjacency_directed() {
    // A directed path 1 -> 2 -> 3: row 1 -> col {2}, row 2 -> col {3},
    // row 3 -> none.
    let result = interpret(
      "EdgeList[Graph[{1, 2, 3}, \
       {SparseArray[Automatic, {3, 3}, 0, \
       {1, {{0, 1, 2, 2}, {{2}, {3}}}, Pattern}], Null}]]",
    )
    .unwrap();
    assert_eq!(result, "{1 \u{f3d5} 2, 2 \u{f3d5} 3}");
  }

  // Reconstructing a plain Graph from such a cached literal's `EdgeList`
  // (as a Demonstration's Manipulate body does — `Graph[EdgeList[g], …]` —
  // to re-style it before display) must produce a graph the rest of the
  // graph functions treat normally, not one still carrying the internal
  // encoding.
  #[test]
  fn rebuilt_graph_from_sparse_array_edge_list_is_a_normal_graph() {
    let result = interpret(
      "g = Graph[{1, 2, 3, 4}, {Null, \
       SparseArray[Automatic, {4, 4}, 0, \
       {1, {{0, 2, 4, 6, 6}, {{2}, {3}, {1}, {3}, {1}, {2}}}, Pattern}]}]; \
       EdgeCount[Graph[EdgeList[g]]]",
    )
    .unwrap();
    assert_eq!(result, "3");
  }

  #[test]
  fn graph_vertex_coordinates_normalizes_arbitrary_scale() {
    // `VertexCoordinates` restored from a Demonstration's stored data can
    // use any unit (sequence positions 1..118, say) — it must be rescaled
    // to the layout heuristics' usual ~2-unit-wide extent rather than
    // shrinking every vertex to an invisible dot at that scale.
    let result = interpret(
      "ExportString[Graph[{1, 2, 3}, {1 <-> 2, 2 <-> 3}, VertexCoordinates -> {{0, 0}, {50, 0}, {100, 0}}], \"SVG\"]"
    ).unwrap();
    let cx_values: Vec<f64> = result
      .split("cx=\"")
      .skip(1)
      .filter_map(|s| s.split('"').next())
      .filter_map(|s| s.parse().ok())
      .collect();
    assert_eq!(cx_values.len(), 3);
    let spread = cx_values.iter().copied().fold(f64::MIN, f64::max)
      - cx_values.iter().copied().fold(f64::MAX, f64::min);
    assert!(
      spread > 100.0,
      "expected vertices spread across the canvas, got cx values: {cx_values:?}"
    );
  }

  /// The `(x, y)` pairs of the first `<path d="M… Q… …">` in an SVG: its
  /// start, control and end points.
  fn first_quadratic_path(svg: &str) -> Vec<(f64, f64)> {
    svg
      .split("<path d=\"")
      .nth(1)
      .and_then(|s| s.split('"').next())
      .expect("a curved edge should render as a path")
      .split(|c: char| c == 'M' || c == 'Q' || c.is_whitespace())
      .filter(|pair| !pair.is_empty())
      .map(|pair| {
        let (x, y) = pair.split_once(',').expect("an x,y pair");
        (x.parse().unwrap(), y.parse().unwrap())
      })
      .collect()
  }

  #[test]
  fn graph_linear_embedding_draws_arcs_not_straight_lines() {
    // `GraphLayout -> "LinearEmbedding"` places vertices on a line and
    // draws every edge as an arc above it (Mathematica's standard way to
    // lay out, e.g., an RNA sequence's base-pairing graph) rather than a
    // straight chord.
    let result = interpret(
      "ExportString[Graph[{1, 2}, {1 <-> 2}, GraphLayout -> \"LinearEmbedding\"], \"SVG\"]"
    ).unwrap();
    let pts = first_quadratic_path(&result);
    assert_eq!(pts.len(), 3, "expected a quadratic curve: {result}");
    // The control point lies above the line through the endpoints (SVG's
    // y axis points down).
    assert!(pts[1].1 < pts[0].1 && pts[1].1 < pts[2].1, "{pts:?}");
  }

  #[test]
  fn graph_linear_embedding_arc_height_is_a_quarter_of_its_span() {
    // The arc's control point sits half the endpoints' distance above the
    // line, so the arc itself peaks at a quarter of it — and the picture
    // leaves room for the control point, making it half as tall as wide.
    let result = interpret(
      "ExportString[Graph[Range[5], {1 <-> 5, 2 <-> 3}, \
       GraphLayout -> \"LinearEmbedding\"], \"SVG\"]",
    )
    .unwrap();
    let cx: Vec<f64> = result
      .split("cx=\"")
      .skip(1)
      .filter_map(|s| s.split('"').next()?.parse().ok())
      .collect();
    let cy: f64 = result
      .split("cy=\"")
      .nth(1)
      .and_then(|s| s.split('"').next()?.parse().ok())
      .unwrap();
    let span = cx[4] - cx[0];
    let pts = first_quadratic_path(&result);
    let rise = cy - pts[1].1;
    assert!(
      (rise - span / 2.0).abs() < 0.02 * span,
      "control point {rise} above the line, vertices {span} apart"
    );
  }

  #[test]
  fn graph_edge_style_rule_with_directive_list() {
    // `EdgeStyle -> {edge -> {d1, d2}}` styles that edge with every
    // directive of the list, as `edge -> Directive[d1, d2]` does.
    for style in [
      "{GrayLevel[1/2], Thick}",
      "Directive[GrayLevel[1/2], Thick]",
    ] {
      let result = interpret(&format!(
        "ExportString[Graph[{{1, 2, 3}}, {{1 <-> 2, 2 <-> 3, 3 <-> 1}}, \
         EdgeStyle -> {{(1 <-> 2) -> {style}}}], \"SVG\"]"
      ))
      .unwrap();
      assert_eq!(
        result
          .matches("stroke=\"rgb(128,128,128)\" stroke-width=\"2.00\"")
          .count(),
        1,
        "{style}: {result}"
      );
    }
  }

  #[test]
  fn graph_default_style_nested_directive_lists() {
    // A list of directives nested in the list a style option takes applies
    // its members to every edge (or vertex), like a flat list or a
    // `Directive` does.
    for style in [
      "{{Red, Thickness[0.01]}}",
      "{{Red}, {Thickness[0.01]}}",
      "{Directive[{Red, Thickness[0.01]}]}",
    ] {
      let result = interpret(&format!(
        "ExportString[Graph[{{1, 2, 3}}, {{1 <-> 2, 2 <-> 3}}, \
         EdgeStyle -> {style}], \"SVG\"]"
      ))
      .unwrap();
      assert_eq!(
        result
          .matches("stroke=\"rgb(255,0,0)\" stroke-width=\"3.59\"")
          .count(),
        2,
        "{style}: {result}"
      );
    }
    let result = interpret(
      "ExportString[Graph[{1, 2, 3}, {1 <-> 2, 2 <-> 3}, \
       VertexStyle -> {{Green}}], \"SVG\"]",
    )
    .unwrap();
    assert_eq!(
      result.matches("fill=\"rgb(0,255,0)\"").count(),
      3,
      "{result}"
    );
  }

  #[test]
  fn graph_directed_tree_with_two_branches_puts_root_on_top() {
    // Two edges leading away from one vertex make a tree with that vertex
    // as its root, drawn above its two children — not a horizontal path.
    let centers = |code: &str| -> Vec<(f64, f64)> {
      let svg = interpret(code).unwrap();
      let attr = |name: &str| -> Vec<f64> {
        svg
          .split(&format!(" {name}=\""))
          .skip(1)
          .filter_map(|s| s.split('"').next()?.parse().ok())
          .collect()
      };
      attr("cx").into_iter().zip(attr("cy")).collect()
    };
    let tree = centers("ExportString[Graph[{x -> y, x -> z}], \"SVG\"]");
    assert_eq!(tree.len(), 3);
    let (root, left, right) = (tree[0], tree[1], tree[2]);
    assert!(root.1 < left.1, "root above its children: {tree:?}");
    assert!((left.1 - right.1).abs() < 0.01, "{tree:?}");
    assert!(left.0 < root.0 && root.0 < right.0, "{tree:?}");
    // A chain of edges is still a horizontal path.
    let chain = centers("ExportString[Graph[{x -> y, y -> z}], \"SVG\"]");
    assert!((chain[0].1 - chain[2].1).abs() < 0.01, "{chain:?}");
  }

  #[test]
  fn graph_vertex_shape_is_sized_by_vertex_size() {
    // `VertexSize -> s` is the size of a `VertexShape` picture: `s` times
    // the smallest distance between two vertices, whether given bare or
    // as a one-element list.
    for size in ["0.5", "{0.5}"] {
      let result = interpret(&format!(
        "ExportString[Graph[{{x -> y, x -> z}}, \
         VertexShape -> Graphics[{{Red, Disk[]}}], VertexSize -> {size}], \
         \"SVG\"]"
      ))
      .unwrap();
      let disks: Vec<(f64, f64)> = result
        .split("<ellipse cx=\"")
        .skip(1)
        .map(|s| {
          let num = |key: &str| -> f64 {
            s.split(key)
              .nth(1)
              .and_then(|t| t.split('"').next()?.parse().ok())
              .unwrap()
          };
          (s.split('"').next().unwrap().parse().unwrap(), num("rx=\""))
        })
        .collect();
      assert_eq!(disks.len(), 3, "{result}");
      let spacing = disks[2].0 - disks[1].0;
      for (_, rx) in &disks {
        assert!(
          (2.0 * rx - 0.5 * spacing).abs() < 0.01 * spacing,
          "{size}: diameter {} for vertices {spacing} apart",
          2.0 * rx
        );
      }
    }
  }

  #[test]
  fn graph_linear_embedding_dense_vertices_do_not_overlap() {
    // A dense `LinearEmbedding` (many vertices sharing a line, as an RNA
    // sequence's positions do) must not let the vertex radius exceed half
    // the spacing between neighbors — otherwise adjacent dots coalesce
    // into a solid bar instead of staying individually visible.
    let result = interpret(
      "ExportString[Graph[Range[20], Table[i <-> (i + 1), {i, 19}], GraphLayout -> \"LinearEmbedding\"], \"SVG\"]"
    ).unwrap();
    let cx_values: Vec<f64> = result
      .split("cx=\"")
      .skip(1)
      .filter_map(|s| s.split('"').next())
      .filter_map(|s| s.parse().ok())
      .collect();
    assert_eq!(cx_values.len(), 20);
    let rx: f64 = result
      .split("rx=\"")
      .nth(1)
      .and_then(|s| s.split('"').next())
      .unwrap()
      .parse()
      .unwrap();
    let mut sorted = cx_values.clone();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let min_gap = sorted
      .windows(2)
      .map(|w| w[1] - w[0])
      .fold(f64::INFINITY, f64::min);
    assert!(
      rx * 2.0 < min_gap,
      "vertices should not overlap: rx={rx}, min_gap={min_gap}"
    );
  }

  #[test]
  fn graph_vertex_shape_insets_nested_graph() {
    // `VertexShape -> {v -> graphic, …}` replaces a vertex's default disk
    // with a rendered picture — e.g. a Demonstration nesting one small
    // `Graph[…]` inside each node of a larger one.
    let result = interpret(
      "ExportString[Graph[{1, 2}, {1 <-> 2}, VertexShape -> {1 -> Graph[{10, 20}, {10 <-> 20}]}], \"SVG\"]"
    ).unwrap();
    // Vertex 1 draws the nested graph's own two vertices instead of a
    // single default disk; vertex 2 keeps its default disk.
    assert_eq!(
      result.matches("<ellipse").count(),
      3,
      "expected vertex 1's nested graph (2 vertices) plus vertex 2's default disk: {result}"
    );
  }

  #[test]
  fn graph_vertex_shape_insets_image() {
    // A raster `Image` as a vertex's `VertexShape` is drawn in place of the
    // default disk; vertices without a shape keep their disk.
    let result = interpret(
      "ExportString[Graph[{1 -> 2, 2 -> 3}, VertexShape -> {1 -> Image[{{0, 1}, {1, 0}}], 3 -> Image[{{1, 0, 1}}]}], \"SVG\"]"
    ).unwrap();
    assert_eq!(
      result.matches("<image").count(),
      2,
      "expected one picture each for vertices 1 and 3: {result}"
    );
    assert_eq!(
      result.matches("<ellipse").count(),
      1,
      "expected only vertex 2's default disk: {result}"
    );
  }

  #[test]
  fn graph_vertex_shape_keeps_vertex_labels() {
    // A picture replaces only the vertex's marker: its label is still set
    // next to it.
    for shape in ["Image[{{0, 1}, {1, 0}}]", "Graphics[Disk[]]"] {
      let result = interpret(&format!(
        "ExportString[Graph[{{\"a\" -> \"b\"}}, VertexShape -> {shape}, \
         VertexLabels -> \"Name\"], \"SVG\"]"
      ))
      .unwrap();
      assert!(
        result.contains(">a</text>") && result.contains(">b</text>"),
        "expected both vertex labels with VertexShape -> {shape}: {result}"
      );
    }
  }

  #[test]
  fn graph_with_per_vertex_style_color() {
    // Style[3, Red] inside the vertex list should color that vertex red
    // without losing the edges that reference `3`.
    let result = interpret(
      "ExportString[Graph[{1, 2, Style[3, Red]}, {1 <-> 2, 2 <-> 3, 3 <-> 1}], \"SVG\"]"
    ).unwrap();
    assert!(result.contains("fill=\"rgb(255,0,0)\""));
    // All three edges must still be drawn.
    assert_eq!(result.matches("<polyline").count(), 3);
  }

  #[test]
  fn graph_with_per_edge_style_color() {
    // Style[3 <-> 1, Green] should color that single edge green.
    let result = interpret(
      "ExportString[Graph[{1, 2, 3}, {1 <-> 2, 2 <-> 3, Style[3 <-> 1, Green]}], \"SVG\"]"
    ).unwrap();
    assert!(result.contains("stroke=\"rgb(0,255,0)\""));
    // All three edges must still be drawn.
    assert_eq!(result.matches("<polyline").count(), 3);
  }

  #[test]
  fn graph_with_mixed_style_wrappers() {
    // Combined per-vertex and per-edge Style wrappers should coexist.
    let result = interpret(
      "ExportString[Graph[{1, 2, Style[3, Red]}, {1 <-> 2, 2 <-> 3, Style[3 <-> 1, Green]}], \"SVG\"]"
    ).unwrap();
    assert!(result.contains("fill=\"rgb(255,0,0)\""));
    assert!(result.contains("stroke=\"rgb(0,255,0)\""));
    assert_eq!(result.matches("<polyline").count(), 3);
  }

  #[test]
  fn graph_with_styled_vertex_and_label() {
    // Label of a styled vertex should strip the Style wrapper.
    let result = interpret(
      "ExportString[Graph[{1, 2, Style[3, Red]}, {1 <-> 2, 2 <-> 3, 3 <-> 1}, VertexLabels -> \"Name\"], \"SVG\"]"
    ).unwrap();
    assert!(result.contains(">3</text>"));
    assert!(!result.contains("Style"));
  }

  #[test]
  fn complete_graph_renders() {
    assert_eq!(interpret("CompleteGraph[4]").unwrap(), "Graph[<4>, <6>]");
  }

  #[test]
  fn star_graph_renders() {
    assert_eq!(interpret("StarGraph[5]").unwrap(), "Graph[<5>, <4>]");
  }

  #[test]
  fn grid_graph_vertex_count() {
    assert_eq!(
      interpret("VertexCount[GridGraph[{10, 10}]]").unwrap(),
      "100"
    );
    assert_eq!(interpret("VertexCount[GridGraph[{2, 3}]]").unwrap(), "6");
    assert_eq!(interpret("VertexCount[GridGraph[{3, 2}]]").unwrap(), "6");
    assert_eq!(interpret("VertexCount[GridGraph[{1, 1}]]").unwrap(), "1");
  }

  #[test]
  fn grid_graph_edge_count() {
    // {m, n}: horizontal edges = (m-1)*n, vertical edges = m*(n-1)
    assert_eq!(interpret("EdgeCount[GridGraph[{2, 3}]]").unwrap(), "7");
    assert_eq!(interpret("EdgeCount[GridGraph[{3, 2}]]").unwrap(), "7");
    assert_eq!(interpret("EdgeCount[GridGraph[{10, 10}]]").unwrap(), "180");
    assert_eq!(interpret("EdgeCount[GridGraph[{1, 1}]]").unwrap(), "0");
  }

  #[test]
  fn grid_graph_edge_list_2x3() {
    // GridGraph[{m, n}]: m columns, n rows, row-major numbering.
    // For each v: if not in last column emit v—(v+1); if not in last row emit v—(v+m).
    assert_eq!(
      interpret("EdgeList[GridGraph[{2, 3}]]").unwrap(),
      format!(
        "{{1 {ue} 2, 1 {ue} 3, 2 {ue} 4, 3 {ue} 4, 3 {ue} 5, 4 {ue} 6, 5 {ue} 6}}",
        ue = "\u{f3d4}"
      )
    );
  }

  #[test]
  fn grid_graph_edge_list_3x2() {
    assert_eq!(
      interpret("EdgeList[GridGraph[{3, 2}]]").unwrap(),
      format!(
        "{{1 {ue} 2, 1 {ue} 4, 2 {ue} 3, 2 {ue} 5, 3 {ue} 6, 4 {ue} 5, 5 {ue} 6}}",
        ue = "\u{f3d4}"
      )
    );
  }

  #[test]
  fn grid_graph_renders() {
    assert_eq!(interpret("GridGraph[{3, 3}]").unwrap(), "Graph[<9>, <12>]");
  }

  // TorusGraph[{n1, …, nk}] is the Cartesian product of cycles: ∏ ni vertices,
  // each of degree 2k, so k·(∏ ni) edges.
  #[test]
  fn torus_graph_counts() {
    assert_eq!(interpret("VertexCount[TorusGraph[{3, 3}]]").unwrap(), "9");
    assert_eq!(interpret("EdgeCount[TorusGraph[{3, 3}]]").unwrap(), "18");
    assert_eq!(
      interpret("VertexCount[TorusGraph[{2, 2, 2}]]").unwrap(),
      "8"
    );
    assert_eq!(interpret("EdgeCount[TorusGraph[{2, 2, 2}]]").unwrap(), "24");
    // Every vertex of a k-torus has degree 2k.
    assert_eq!(
      interpret("Union[VertexDegree[TorusGraph[{3, 3}]]]").unwrap(),
      "{4}"
    );
  }

  // Each vertex emits a forward edge per dimension, in vertex-then-dimension
  // order (the first dimension is outermost).
  #[test]
  fn torus_graph_edge_list_2x3() {
    assert_eq!(
      interpret("EdgeList[TorusGraph[{2, 3}]]").unwrap(),
      format!(
        "{{1 {ue} 4, 1 {ue} 2, 2 {ue} 5, 2 {ue} 3, 3 {ue} 6, 3 {ue} 1, \
          4 {ue} 1, 4 {ue} 5, 5 {ue} 2, 5 {ue} 6, 6 {ue} 3, 6 {ue} 4}}",
        ue = "\u{f3d4}"
      )
    );
  }

  // A one-dimensional torus is just a cycle.
  #[test]
  fn torus_graph_one_dimensional_is_cycle() {
    assert_eq!(
      interpret("EdgeList[TorusGraph[{4}]]").unwrap(),
      format!(
        "{{1 {ue} 2, 2 {ue} 3, 3 {ue} 4, 4 {ue} 1}}",
        ue = "\u{f3d4}"
      )
    );
  }

  #[test]
  fn graph_export_string_svg() {
    let result =
      interpret("ExportString[Graph[{1  2, 2  3, 3  1}], \"SVG\"]").unwrap();
    assert!(result.starts_with("<svg"));
    assert!(result.contains("</svg>"));
  }

  #[test]
  fn directed_graph_has_arrows() {
    let result =
      interpret("ExportString[Graph[{1  2, 2  3}], \"SVG\"]").unwrap();
    // Arrows produce polygon arrowheads
    assert!(result.contains("<polygon"));
  }

  #[test]
  fn graph_with_vertex_size_medium() {
    // Should render without error with Medium vertex size
    assert_eq!(
      interpret("Graph[{1  2}, VertexSize -> Medium]").unwrap(),
      "Graph[<2>, <1>]"
    );
  }

  /// Regression: vertex radii for named sizes must increase monotonically,
  /// and the spread between Tiny and Large must be visibly large (roughly
  /// matches wolframscript's ratios for a 3-vertex circular graph).
  #[test]
  fn graph_vertex_size_named_sizes_have_wide_spread() {
    let extract_radius = |code: &str| -> f64 {
      let svg = interpret(code).unwrap();
      let marker = "rx=\"";
      let start = svg.find(marker).expect("no rx attribute") + marker.len();
      let end = svg[start..].find('"').unwrap() + start;
      svg[start..end].parse::<f64>().unwrap()
    };
    let tiny = extract_radius(
      "ExportString[Graph[{1 <-> 2, 2 <-> 3, 3 <-> 1}, VertexSize -> Tiny], \"SVG\"]",
    );
    let small = extract_radius(
      "ExportString[Graph[{1 <-> 2, 2 <-> 3, 3 <-> 1}, VertexSize -> Small], \"SVG\"]",
    );
    let medium = extract_radius(
      "ExportString[Graph[{1 <-> 2, 2 <-> 3, 3 <-> 1}, VertexSize -> Medium], \"SVG\"]",
    );
    let large = extract_radius(
      "ExportString[Graph[{1 <-> 2, 2 <-> 3, 3 <-> 1}, VertexSize -> Large], \"SVG\"]",
    );
    assert!(
      tiny < small,
      "Tiny ({tiny}) should be smaller than Small ({small})"
    );
    assert!(
      small < medium,
      "Small ({small}) should be smaller than Medium ({medium})"
    );
    assert!(
      medium < large,
      "Medium ({medium}) should be smaller than Large ({large})"
    );
    // Large should be noticeably bigger than Tiny (>4x) so Table[... {Tiny,
    // Small, Medium, Large}] produces visibly different graphs.
    assert!(
      large / tiny > 4.0,
      "Large/Tiny ratio should exceed 4 (got {:.2})",
      large / tiny
    );
  }

  /// Regression: PlotLabel option on a Graph must render the title as
  /// SVG <text>. Previously the option was silently ignored.
  #[test]
  fn graph_plot_label_string() {
    let svg = interpret(
      "ExportString[Graph[{1 <-> 2, 2 <-> 3, 3 <-> 1}, PlotLabel -> \"My Triangle\"], \"SVG\"]"
    )
    .unwrap();
    assert!(svg.contains(">My Triangle</text>"), "SVG: {svg}");
  }

  /// PlotLabel accepts an Identifier (e.g. `PlotLabel -> Tiny` where the
  /// label is a symbolic name, as used in Table[Graph[..., PlotLabel -> s],
  /// {s, {Tiny, Small, Medium, Large}}]).
  #[test]
  fn graph_plot_label_identifier() {
    let svg = interpret(
      "ExportString[Graph[{1 <-> 2, 2 <-> 3, 3 <-> 1}, PlotLabel -> Tiny], \"SVG\"]"
    )
    .unwrap();
    assert!(svg.contains(">Tiny</text>"), "SVG: {svg}");
  }

  /// Style directives inside PlotLabel (color, font size, Bold, Italic)
  /// must flow through to the rendered <text> element, overriding defaults.
  #[test]
  fn graph_plot_label_styled() {
    let svg = interpret(
      "ExportString[Graph[{1 <-> 2}, PlotLabel -> Style[\"Red Title\", Red, 20, Italic]], \"SVG\"]"
    )
    .unwrap();
    assert!(svg.contains(">Red Title<"), "SVG: {svg}");
    assert!(
      svg.contains("fill=\"rgb(255,0,0)\""),
      "expected red fill; SVG: {svg}"
    );
    assert!(
      svg.contains("font-size=\"20\""),
      "expected font-size 20; SVG: {svg}"
    );
    assert!(
      svg.contains("font-style=\"italic\""),
      "expected italic; SVG: {svg}"
    );
  }

  /// `GraphPlot`'s `PlotLabel` is the picture's own plot label, set above
  /// the plot area in the default gray label style, like any `Graphics`.
  #[test]
  fn graph_plot_label_is_a_graphics_plot_label() {
    let graph_plot = interpret(
      "ExportString[GraphPlot[{1 -> 2, 2 -> 3}, PlotLabel -> \"title\"], \"SVG\"]",
    )
    .unwrap();
    let graphics = interpret(
      "ExportString[Graphics[Circle[], PlotLabel -> \"title\"], \"SVG\"]",
    )
    .unwrap();
    let label = |svg: &str| {
      let end = svg.find(">title</text>").expect("label drawn");
      let start = svg[..end].rfind("<text").unwrap();
      svg[start..end]
        .split(' ')
        .filter(|a| !a.starts_with("x="))
        .collect::<Vec<_>>()
        .join(" ")
    };
    assert_eq!(label(&graph_plot), label(&graphics));
  }

  /// PlotLabel -> None must suppress the label entirely (no <text> added
  /// beyond whatever other options may add).
  #[test]
  fn graph_plot_label_none_renders_no_label() {
    let svg = interpret(
      "ExportString[Graph[{1 <-> 2, 2 <-> 3, 3 <-> 1}, PlotLabel -> None], \"SVG\"]"
    )
    .unwrap();
    assert!(
      !svg.contains("<text"),
      "SVG should have no <text> element: {svg}"
    );
  }

  /// Regression: a `PlotLabel` carrying structure (`Subscript[…]`) must
  /// still typeset once wrapped in the default bold `Style[…]` — the label
  /// was previously flattened to its OutputForm text (`"Subscript[I, 4]"`)
  /// before being re-wrapped, so it rendered as that literal string instead
  /// of `I₄`. Found via the "Dihedral Group of the Square" Wolfram
  /// Demonstration, whose `polygon` helper labels each vertex diagram with
  /// `Subscript[Style["I", Italic], 4]`-shaped titles.
  #[test]
  fn graph_plot_label_subscript_typesets() {
    let svg = interpret(
      "ExportString[Graph[{1 <-> 2}, PlotLabel -> Subscript[Style[\"I\", Italic], 4]], \"SVG\"]"
    )
    .unwrap();
    assert!(
      svg.contains(
        "<tspan font-style=\"italic\">I</tspan><tspan baseline-shift=\"sub\""
      ),
      "SVG: {svg}"
    );
    assert!(
      !svg.contains("Subscript["),
      "label should not leak its literal head name: {svg}"
    );
  }

  /// Regression: `GraphPlot`'s legacy `VertexLabeling -> True` option
  /// (distinct from `Graph`'s `VertexLabels -> "Name"`) was silently
  /// ignored, so no vertex labels were drawn at all.
  #[test]
  fn graph_plot_vertex_labeling_true_shows_names() {
    let svg = interpret(
      "ExportString[GraphPlot[{1 -> 2}, VertexLabeling -> True], \"SVG\"]",
    )
    .unwrap();
    assert!(svg.contains(">1<"), "SVG: {svg}");
    assert!(svg.contains(">2<"), "SVG: {svg}");
  }

  /// `VertexLabeling -> False` (the default) must keep drawing no labels.
  #[test]
  fn graph_plot_vertex_labeling_false_shows_no_names() {
    let svg = interpret(
      "ExportString[GraphPlot[{1 -> 2}, VertexLabeling -> False], \"SVG\"]",
    )
    .unwrap();
    assert!(!svg.contains("<text"), "SVG should have no <text>: {svg}");
  }

  /// A structured vertex name (`Subscript[x, 1]`) shown via
  /// `VertexLabeling -> True` must typeset the same way a `PlotLabel` does,
  /// rather than printing the vertex's literal head name.
  #[test]
  fn graph_plot_vertex_labeling_typesets_subscript_names() {
    let svg = interpret(
      "ExportString[GraphPlot[{Subscript[x, 1] -> Subscript[x, 2]}, VertexLabeling -> True], \"SVG\"]"
    )
    .unwrap();
    // A graphic's labels are `TraditionalForm`: the letter is italic.
    assert!(svg.contains(">x</tspan>\u{2081}<"), "SVG: {svg}");
    assert!(svg.contains(">x</tspan>\u{2082}<"), "SVG: {svg}");
    assert!(
      !svg.contains("Subscript["),
      "vertex label should not leak its literal head name: {svg}"
    );
  }

  #[test]
  fn graph_preserves_vertex_list() {
    assert_eq!(
      interpret("VertexList[Graph[{1  2, 2  3}]]").unwrap(),
      "{1, 2, 3}"
    );
  }

  #[test]
  fn graph_preserves_edge_list() {
    assert_eq!(
      interpret("EdgeList[Graph[{1  2, 2  3}]]").unwrap(),
      "{1  2, 2  3}"
    );
  }

  #[test]
  fn graph_with_named_vertex_shapes() {
    for shape in [
      "Triangle",
      "Star",
      "FiveDown",
      "ConcaveHexagon",
      "Parallelogram",
      "RoundedUpTrapezoid",
    ] {
      let result = interpret(&format!(
        "ExportString[Graph[{{1 <-> 2}}, VertexShapeFunction -> \"{shape}\"], \"SVG\"]"
      ))
      .unwrap();
      assert!(result.contains("<polygon"), "{shape}: {result}");
      assert!(!result.contains("<ellipse"), "{shape}: {result}");
    }
  }

  /// `Labeled`, `Style` and `Tooltip` around an edge only annotate it: the
  /// list still makes a graph, whichever way the edge itself is written.
  #[test]
  fn graph_from_annotated_edges() {
    for edge in ["1 -> 2", "1 <-> 2", "1 \\[UndirectedEdge] 2"] {
      for wrapped in [
        format!("Tooltip[{edge}, \"tip\"]"),
        format!("Style[{edge}, Red]"),
        format!("Labeled[{edge}, \"x\"]"),
        format!("Tooltip[Style[{edge}, Red], \"tip\"]"),
      ] {
        assert_eq!(
          interpret(&format!(
            "g = Graph[{{{wrapped}, 2 -> 3}}]; \
             {{VertexList[g], EdgeCount[g], EdgeQ[g, First[EdgeList[g]]], \
             EdgeList[g] === EdgeList[Graph[{{{edge}, 2 -> 3}}]], \
             VertexDegree[g], ConnectedGraphQ[UndirectedGraph[g]]}}"
          ))
          .unwrap(),
          "{{1, 2, 3}, 2, True, True, {1, 2, 1}, True}",
          "{wrapped}"
        );
      }
    }
  }

  #[test]
  fn graph_queries_see_through_annotations() {
    assert_eq!(
      interpret(
        "g = Graph[{Tooltip[1, \"a\"], 2, Style[3, Red]}, \
         {Tooltip[1 -> 2, \"q\"], Labeled[2 -> 3, \"z\"]}]; \
         {EdgeList[g], Normal[AdjacencyMatrix[g]], VertexInDegree[g], \
         EdgeQ[g, DirectedEdge[1, 2]], VertexQ[g, 1], GraphDistance[g, 1, 3]}"
      )
      .unwrap(),
      interpret(
        "g = Graph[{1, 2, 3}, {1 -> 2, 2 -> 3}]; \
         {EdgeList[g], Normal[AdjacencyMatrix[g]], VertexInDegree[g], \
         EdgeQ[g, DirectedEdge[1, 2]], VertexQ[g, 1], GraphDistance[g, 1, 3]}"
      )
      .unwrap()
    );
  }

  /// The tip of a `Tooltip[edge, tip]` marks the drawn edge for hovering,
  /// and an `EdgeStyle` rule still finds the edge inside the wrapper.
  #[test]
  fn graph_edge_tooltip_is_drawn_on_the_edge() {
    let svg = interpret(
      "ExportString[Graph[{Tooltip[1 <-> 2, \"tip\"], 2 <-> 3}, \
       EdgeStyle -> {1 <-> 2 -> Red}], \"SVG\"]",
    )
    .unwrap();
    // "tip" in hexadecimal.
    let (_, group) = svg.split_once("id=\"woxi-tip-746970\"").unwrap();
    let (group, rest) = group.split_once("</g>").unwrap();
    assert!(group.contains("rgb(255,0,0)"), "{group}");
    assert_eq!(group.matches("<polyline").count(), 1, "{group}");
    assert!(!rest.contains("woxi-tip-"), "{rest}");
    assert!(!svg.contains(">tip<"), "{svg}");
  }

  /// The outline of the only polygon drawn for a single vertex.
  fn vertex_outline(shape: &str) -> Vec<(f64, f64)> {
    let svg = interpret(&format!(
      "ExportString[Graph[{{1}}, {{}}, \
       VertexShapeFunction -> \"{shape}\"], \"SVG\"]"
    ))
    .unwrap();
    let (_, points) = svg
      .split_once("<polygon points=\"")
      .unwrap_or_else(|| panic!("{shape}: {svg}"));
    points
      .split_once('"')
      .unwrap()
      .0
      .split_whitespace()
      .map(|p| {
        let (x, y) = p.split_once(',').unwrap();
        (x.parse().unwrap(), y.parse().unwrap())
      })
      .collect()
  }

  /// Every concave shape has as many tips as its name says, drawn in by
  /// smooth curves in between.
  #[test]
  fn graph_concave_vertex_shapes() {
    for (shape, tips) in [
      ("ConcaveTriangle", 3),
      ("ConcaveDiamond", 4),
      ("ConcaveSquare", 4),
      ("ConcavePentagon", 5),
      ("ConcaveHexagon", 6),
    ] {
      let outline = vertex_outline(shape);
      let n = outline.len() as f64;
      let (cx, cy) = outline
        .iter()
        .fold((0.0, 0.0), |(a, b), p| (a + p.0 / n, b + p.1 / n));
      let radii: Vec<f64> =
        outline.iter().map(|p| (p.0 - cx).hypot(p.1 - cy)).collect();
      let max = radii.iter().copied().fold(0.0, f64::max);
      let min = radii.iter().copied().fold(f64::INFINITY, f64::min);
      let middle = f64::midpoint(min, max);
      let outward = (0..radii.len())
        .filter(|&i| {
          radii[i] <= middle && radii[(i + 1) % radii.len()] > middle
        })
        .count();
      assert_eq!(outward, tips, "{shape}: {radii:?}");
      assert!(min < 0.75 * max, "{shape}: {min} {max}");
    }
  }

  #[test]
  fn graph_polygonal_and_rounded_vertex_shapes() {
    for (shape, corners) in [
      ("Triangle", 3),
      ("Diamond", 4),
      ("Parallelogram", 4),
      ("UpTrapezoid", 4),
      ("DownTrapezoid", 4),
      ("Pentagon", 5),
      ("FiveDown", 5),
      ("Hexagon", 6),
    ] {
      let plain = vertex_outline(shape);
      let rounded = vertex_outline(&format!("Rounded{shape}"));
      assert_eq!(plain.len(), corners, "{shape}");
      assert!(rounded.len() > 2 * corners, "Rounded{shape}: {rounded:?}");
    }
    assert_eq!(vertex_outline("Octagon").len(), 8);
  }

  #[test]
  fn graph_with_capsule_vertex_shape() {
    let result = interpret(
      "ExportString[Graph[{1 <-> 2}, VertexShapeFunction -> \"Capsule\"], \"SVG\"]",
    )
    .unwrap();
    assert!(result.contains("rx="), "{result}");
    assert!(!result.contains("<ellipse"), "{result}");
  }

  #[test]
  fn graph_with_square_shape() {
    let result = interpret(
      "ExportString[Graph[{1  2}, VertexShapeFunction -> \"Square\"], \"SVG\"]"
    ).unwrap();
    assert!(result.starts_with("<svg"));
  }

  /// `GraphStyle -> "SmallNetwork"` draws every vertex as a gold rounded
  /// square of one size in points with its name in the middle, joined by
  /// opaque slate-blue edges.
  #[test]
  fn graph_style_small_network() {
    let svg_of = |size: &str| {
      interpret(&format!(
        "ExportString[Graph[{{1 <-> 3, 2 <-> 3, 3 <-> 4}}, \
         GraphStyle -> \"SmallNetwork\", ImageSize -> {size}], \"SVG\"]"
      ))
      .unwrap()
    };
    for size in ["200", "{500, 400}"] {
      let svg = svg_of(size);
      let boxes: Vec<&str> = svg
        .split("<rect ")
        .skip(1)
        .filter(|t| t.contains("fill=\"rgb(230,189,69)\""))
        .collect();
      assert_eq!(boxes.len(), 4, "{svg}");
      for b in &boxes {
        assert!(
          b.contains(r#"width="22.00" height="22.00""#)
            && b.contains(r#"rx="4.40""#),
          "{b}"
        );
      }
      // The names are centered on their vertices.
      for name in ["1", "2", "3", "4"] {
        assert!(svg.contains(&format!(">{name}</text>")), "{svg}");
      }
      assert!(svg.contains("stroke=\"rgb(89,112,179)\""), "{svg}");
      assert!(!svg.contains("opacity=\"0.7\""), "{svg}");
    }
  }

  /// Options given directly override a `GraphStyle`'s base settings.
  #[test]
  fn graph_style_yields_to_explicit_options() {
    let svg = interpret(
      "ExportString[Graph[{1 <-> 2}, GraphStyle -> \"SmallNetwork\", \
       VertexStyle -> Red, VertexLabels -> None, EdgeStyle -> Green], \"SVG\"]",
    )
    .unwrap();
    assert!(svg.contains("fill=\"rgb(255,0,0)\""), "{svg}");
    assert!(!svg.contains("fill=\"rgb(230,189,69)\""), "{svg}");
    assert!(!svg.contains(">1</text>"), "{svg}");
    assert!(svg.contains("stroke=\"rgb(0,255,0)\""), "{svg}");
  }

  #[test]
  fn directed_self_loop() {
    let result = interpret(
      "ExportString[Graph[{1, 2, 3}, {1  2, 2  3, 2  2}], \"SVG\"]",
    )
    .unwrap();
    assert!(result.starts_with("<svg"));
    // Self-loop produces an arrowhead polygon
    assert!(result.contains("<polygon"));
  }

  #[test]
  fn undirected_self_loop() {
    let result =
      interpret("ExportString[Graph[{1, 2}, {1  2, 1  1}], \"SVG\"]")
        .unwrap();
    assert!(result.starts_with("<svg"));
    // Should have 2 polylines: one regular edge + one self-loop
    assert_eq!(result.matches("<polyline").count(), 2);
  }
}

mod group_orbits {
  use super::*;

  #[test]
  fn unevaluated() {
    assert_eq!(interpret("GroupOrbits[x, y]").unwrap(), "GroupOrbits[x, y]");
  }

  #[test]
  fn head() {
    assert_eq!(interpret("Head[GroupOrbits]").unwrap(), "Symbol");
  }
}

mod two_way_rule {
  use super::*;

  #[test]
  fn operator_parses_as_two_way_rule() {
    // Matches Wolfram: a <-> b has Head TwoWayRule (not UndirectedEdge).
    assert_eq!(interpret("FullForm[a <-> b]").unwrap(), "FullForm[a <-> b]");
    assert_eq!(interpret("Head[a <-> b]").unwrap(), "TwoWayRule");
  }

  #[test]
  fn roundtrip_display() {
    assert_eq!(interpret("a <-> b").unwrap(), "a <-> b");
    assert_eq!(interpret("TwoWayRule[a, b]").unwrap(), "a <-> b");
  }

  #[test]
  fn precedence_tighter_than_rule() {
    // `<->` binds tighter than `->`: a <-> b -> c == Rule[TwoWayRule[a, b], c]
    assert_eq!(
      interpret("FullForm[a <-> b -> c]").unwrap(),
      "FullForm[a <-> b -> c]"
    );
  }

  #[test]
  fn precedence_looser_than_arithmetic() {
    // `<->` binds looser than `+`: a + b <-> c + d == TwoWayRule[a+b, c+d]
    assert_eq!(
      interpret("FullForm[a + b <-> c + d]").unwrap(),
      "FullForm[a + b <-> c + d]"
    );
  }

  #[test]
  fn inside_list() {
    // List elements containing `<->` must not be mis-parsed as ReplacementRule.
    assert_eq!(
      interpret("{a <-> b, c <-> d}").unwrap(),
      "{a <-> b, c <-> d}"
    );
  }

  #[test]
  fn inside_function_args() {
    assert_eq!(interpret("f[a <-> b]").unwrap(), "f[a <-> b]");
    // Mixed with a real rule argument — both should parse distinctly.
    assert_eq!(
      interpret("f[a <-> b, x -> y]").unwrap(),
      "f[a <-> b, x -> y]"
    );
  }

  #[test]
  fn graph_accepts_two_way_rule_edges() {
    // Graph[] should treat TwoWayRule edges as undirected edges.
    assert_eq!(
      interpret("VertexCount[Graph[{1 <-> 2, 2 <-> 3, 3 <-> 1}]]").unwrap(),
      "3"
    );
    assert_eq!(
      interpret("EdgeCount[Graph[{1 <-> 2, 2 <-> 3, 3 <-> 1}]]").unwrap(),
      "3"
    );
  }

  #[test]
  fn graph_two_way_rule_connected_components() {
    assert_eq!(
      interpret("ConnectedComponents[Graph[{1 <-> 2, 2 <-> 3, 4 <-> 5}]]")
        .unwrap(),
      "{{1, 2, 3}, {4, 5}}"
    );
  }

  #[test]
  fn graph_two_way_rule_with_self_loop() {
    // Regression for the user's `Graph[{"A" <-> "B", "B" <-> "B"}]` example
    // — parser must accept self-loops with `<->` without failing.
    assert_eq!(
      interpret("VertexCount[Graph[{\"A\" <-> \"B\", \"B\" <-> \"B\"}]]")
        .unwrap(),
      "2"
    );
  }

  #[test]
  fn graph_mixed_directed_and_two_way_rule() {
    // Regression: mixing `->` (Rule → DirectedEdge) with `<->` in the
    // same edge list must work. Wolfram accepts this.
    assert_eq!(
      interpret("VertexList[Graph[{a -> b, b -> a, b <-> b}]]").unwrap(),
      "{a, b}"
    );
    assert_eq!(
      interpret("VertexCount[Graph[{a -> b, b -> a, b <-> b}]]").unwrap(),
      "2"
    );
    assert_eq!(
      interpret("EdgeCount[Graph[{a -> b, b -> a, b <-> b}]]").unwrap(),
      "3"
    );
    assert_eq!(
      interpret("EdgeList[Graph[{a -> b, b -> a, b <-> b}]]").unwrap(),
      "{a  b, b  a, b  b}"
    );
  }

  #[test]
  fn graph_mixed_rule_and_undirected_edge() {
    // Same mixed case but with an explicit UndirectedEdge[..] alongside a Rule.
    assert_eq!(
      interpret("EdgeList[Graph[{1 -> 2, 2  3}]]").unwrap(),
      "{1  2, 2  3}"
    );
  }

  #[test]
  fn antiparallel_edges_render_as_distinct_curves() {
    // Regression: Graph[{a -> b, b -> a}] must render two visually
    // distinct arrow curves, not two arrows overlapping on a single
    // straight line between the vertices.
    let result =
      interpret("ExportString[Graph[{a -> b, b -> a}], \"SVG\"]").unwrap();
    // Two polylines for the two edges…
    assert_eq!(result.matches("<polyline").count(), 2);
    // …and two arrowhead polygons (one per directed edge).
    assert_eq!(result.matches("<polygon").count(), 2);
    // The two polylines must not be identical (that was the bug —
    // both edges were drawn as the same horizontal segment).
    let polylines: Vec<&str> = result
      .match_indices("<polyline")
      .map(|(i, _)| {
        let end = result[i..].find("/>").unwrap_or(0) + i;
        &result[i..end]
      })
      .collect();
    assert_ne!(polylines[0], polylines[1]);
  }

  #[test]
  fn mixed_antiparallel_plus_self_loop_renders_three_edges() {
    // The original report: Graph[{a -> b, b -> a, b <-> b}] must have
    // two separate edges between a and b (curved) plus a self-loop on b.
    // Expect 3 polylines total (2 curves + 1 loop) and 2 arrowheads
    // (one per directed antiparallel edge; the self-loop is undirected).
    let result =
      interpret("ExportString[Graph[{a -> b, b -> a, b <-> b}], \"SVG\"]")
        .unwrap();
    assert_eq!(result.matches("<polyline").count(), 3);
    assert_eq!(result.matches("<polygon").count(), 2);
  }

  #[test]
  fn labeled_two_way_rule_edge() {
    // Labeled wrapper around `<->` should still be recognized as an edge.
    assert_eq!(
      interpret("EdgeCount[Graph[{Labeled[a <-> b, \"e1\"]}]]").unwrap(),
      "1"
    );
  }

  #[test]
  fn many_vertex_graph_heads_are_two_and_a_half_vertex_radii() {
    // A graph of more than 20 vertices draws every arrowhead the same
    // size, 2.5 vertex radii long (`Arrowheads[2.5 r / width]`), as
    // wolframscript does — not `Arrowheads[Medium]`, which would swallow
    // the short edges of a dense cluster.
    assert_eq!(
      interpret(
        "g=Normal[Show[Graph[Table[i->Mod[i^2,74],{i,100}]]]]; \
         h=First[Cases[g,Arrowheads[a_]:>a,Infinity]]; \
         r=First[Cases[g,Disk[p_,a_]:>a,Infinity]]; \
         c=Cases[g,Disk[p_,a_]:>p,Infinity]; \
         Round[h (Max[c[[All,1]]]-Min[c[[All,1]]])/r,0.001]"
      )
      .unwrap(),
      "2.5"
    );
    let svg = interpret(
      "ExportString[Graph[Table[i -> Mod[i^2, 74], {i, 100}]], \"SVG\"]",
    )
    .unwrap();
    let parse = |s: &str| -> Vec<(f64, f64)> {
      s.split_whitespace()
        .filter_map(|tok| {
          let (a, b) = tok.split_once(',')?;
          Some((a.parse().ok()?, b.parse().ok()?))
        })
        .collect()
    };
    let heads: Vec<f64> = svg
      .split("<polygon points=\"")
      .skip(1)
      .map(|rest| parse(&rest[..rest.find('"').unwrap()]))
      .filter(|pg| pg.len() > 3)
      .map(|pg| {
        let (tip, a, b) = (pg[0], pg[1], pg[pg.len() - 1]);
        let mid = (f64::midpoint(a.0, b.0), f64::midpoint(a.1, b.1));
        ((tip.0 - mid.0).powi(2) + (tip.1 - mid.1).powi(2)).sqrt()
      })
      .collect();
    assert!(heads.len() >= 90, "one head per edge: {}", heads.len());
    let first = heads[0];
    assert!(
      heads.iter().all(|h| (h - first).abs() < 0.05),
      "every head is the same size: {heads:?}"
    );
    let rx: f64 = {
      let at = svg.find("<ellipse").unwrap();
      let rest = &svg[at..];
      let r = &rest[rest.find("rx=\"").unwrap() + 4..];
      r[..r.find('"').unwrap()].parse().unwrap()
    };
    assert!(
      // Fractional heads reference the full image width; vertex radii
      // follow the padded coordinate window, so their screen-space ratio
      // also depends on padding and the packed layout's aspect.
      first > 2.4 * rx && first < 3.2 * rx,
      "the head is about 2.5 vertex radii: {first} vs radius {rx}"
    );
  }

  #[test]
  fn multi_component_graph_renders_separated_clusters() {
    // Regression: Graph[Table[i -> Mod[i^2, 74], {i, 100}]] has 8
    // weakly-connected components (sizes 34, 32, 12, 10, 5, 5, 2, 1).
    // A plain circular layout would place all 101 vertices on a single
    // circle and hide the cluster structure, so we lay out each
    // component separately and pack them into a grid. Verify that the
    // SVG contains all 101 vertices and that their centers are not all
    // on a common circle (which would indicate the old circular layout
    // is still being used for multi-component graphs).
    let svg = interpret(
      "ExportString[Graph[Table[i -> Mod[i^2, 74], {i, 100}]], \"SVG\"]",
    )
    .unwrap();
    assert!(svg.starts_with("<svg"));

    // Collect vertex centers from the rendered <ellipse cx="..." cy="..." ...> tags.
    let centers: Vec<(f64, f64)> = svg
      .match_indices("<ellipse")
      .filter_map(|(i, _)| {
        let rest = &svg[i..];
        let cx_idx = rest.find("cx=\"")? + 4;
        let cx_end = rest[cx_idx..].find('"')? + cx_idx;
        let cy_idx = rest.find("cy=\"")? + 4;
        let cy_end = rest[cy_idx..].find('"')? + cy_idx;
        let cx: f64 = rest[cx_idx..cx_end].parse().ok()?;
        let cy: f64 = rest[cy_idx..cy_end].parse().ok()?;
        Some((cx, cy))
      })
      .collect();
    assert_eq!(
      centers.len(),
      101,
      "expected 101 rendered vertices, got {}",
      centers.len()
    );

    // If every vertex were on a common circle its distance to the bbox
    // centroid would be nearly constant. Check that the stddev of those
    // distances is substantially larger than 5% of the mean — i.e. the
    // layout is clearly not a single circle.
    let cx0: f64 =
      centers.iter().map(|p| p.0).sum::<f64>() / centers.len() as f64;
    let cy0: f64 =
      centers.iter().map(|p| p.1).sum::<f64>() / centers.len() as f64;
    let dists: Vec<f64> = centers
      .iter()
      .map(|&(x, y)| ((x - cx0).powi(2) + (y - cy0).powi(2)).sqrt())
      .collect();
    let mean = dists.iter().sum::<f64>() / dists.len() as f64;
    let var = dists.iter().map(|d| (d - mean).powi(2)).sum::<f64>()
      / dists.len() as f64;
    let stddev = var.sqrt();
    assert!(
      stddev / mean > 0.15,
      "vertices look like a single circle (stddev/mean = {:.3})",
      stddev / mean
    );
  }
}

mod random_graph {
  use super::*;

  #[test]
  fn correct_vertex_count() {
    assert_eq!(
      interpret("Length[VertexList[RandomGraph[{5, 6}]]]").unwrap(),
      "5"
    );
  }

  #[test]
  fn correct_edge_count() {
    assert_eq!(
      interpret("Length[EdgeList[RandomGraph[{5, 6}]]]").unwrap(),
      "6"
    );
  }

  #[test]
  fn head_is_graph() {
    assert_eq!(interpret("Head[RandomGraph[{5, 6}]]").unwrap(), "Graph");
  }

  #[test]
  fn edges_are_unique() {
    assert_eq!(
      interpret("Length[DeleteDuplicates[EdgeList[RandomGraph[{8, 12}]]]]")
        .unwrap(),
      "12"
    );
  }

  #[test]
  fn complete_graph_when_m_equals_max() {
    // K_4 has 6 edges; RandomGraph[{4, 6}] should yield exactly that set.
    assert_eq!(
      interpret("Length[EdgeList[RandomGraph[{4, 6}]]]").unwrap(),
      "6"
    );
  }

  #[test]
  fn too_many_edges_returns_unevaluated() {
    // K_4 has 6 edges, asking for 100 is impossible.
    assert_eq!(
      interpret("RandomGraph[{4, 100}]").unwrap(),
      "RandomGraph[{4, 100}]"
    );
  }

  #[test]
  fn k_variant_returns_list() {
    assert_eq!(interpret("Length[RandomGraph[{5, 4}, 3]]").unwrap(), "3");
    assert_eq!(
      interpret("Head /@ RandomGraph[{5, 4}, 3]").unwrap(),
      "{Graph, Graph, Graph}"
    );
  }

  #[test]
  fn with_options() {
    // Audit case: trailing Rule options pass through as Graph options.
    assert_eq!(
      interpret(
        "Head[RandomGraph[{10, 20}, VertexLabels -> Placed[Automatic, Center], \
         VertexSize -> 0.75]]"
      )
      .unwrap(),
      "Graph"
    );
    assert_eq!(
      interpret(
        "Length[VertexList[RandomGraph[{10, 20}, \
         VertexLabels -> Placed[Automatic, Center], VertexSize -> 0.75]]]"
      )
      .unwrap(),
      "10"
    );
    assert_eq!(
      interpret(
        "Length[EdgeList[RandomGraph[{10, 20}, \
         VertexLabels -> Placed[Automatic, Center], VertexSize -> 0.75]]]"
      )
      .unwrap(),
      "20"
    );
  }

  #[test]
  fn bernoulli_graph_distribution_returns_graph() {
    // RandomGraph[BernoulliGraphDistribution[n, p]] is an Erdős–Rényi
    // G(n, p) sample: each of the n·(n−1)/2 possible edges is included
    // independently with probability p. The result is a `Graph` with
    // exactly n vertices.
    assert_eq!(
      interpret("Head[RandomGraph[BernoulliGraphDistribution[6, 0.4]]]")
        .unwrap(),
      "Graph"
    );
    assert_eq!(
      interpret(
        "Length[VertexList[RandomGraph[BernoulliGraphDistribution[6, 0.4]]]]"
      )
      .unwrap(),
      "6"
    );
  }

  #[test]
  fn bernoulli_graph_distribution_edge_count_in_range() {
    // p=1 forces all edges; p=0 forbids them.
    assert_eq!(
      interpret(
        "Length[EdgeList[RandomGraph[BernoulliGraphDistribution[5, 1]]]]"
      )
      .unwrap(),
      "10"
    );
    assert_eq!(
      interpret(
        "Length[EdgeList[RandomGraph[BernoulliGraphDistribution[5, 0]]]]"
      )
      .unwrap(),
      "0"
    );
  }

  #[test]
  fn uniform_graph_distribution_has_exact_edge_count() {
    assert_eq!(
      interpret(
        "g = RandomGraph[UniformGraphDistribution[7, 9]]; \
         {VertexCount[g], EdgeCount[g], SimpleGraphQ[g]}"
      )
      .unwrap(),
      "{7, 9, True}"
    );
  }

  #[test]
  fn barabasi_albert_grows_from_complete_seed() {
    // Seed K_{k+1}, then k edges per further vertex: k(k+1)/2 + (n-k-1)k.
    assert_eq!(
      interpret(
        "Table[g = RandomGraph[BarabasiAlbertGraphDistribution[20, k]]; \
         {EdgeCount[g], SimpleGraphQ[g], ConnectedGraphQ[g]}, {k, 3}]"
      )
      .unwrap(),
      "{{19, True, True}, {37, True, True}, {54, True, True}}"
    );
  }

  #[test]
  fn watts_strogatz_without_rewiring_is_circulant() {
    assert_eq!(
      interpret(
        "List @@@ EdgeList[RandomGraph[WattsStrogatzGraphDistribution[6, 0]]]"
      )
      .unwrap(),
      "{{1, 2}, {2, 3}, {3, 4}, {4, 5}, {5, 6}, {6, 1}, \
       {1, 3}, {2, 4}, {3, 5}, {4, 6}, {5, 1}, {6, 2}}"
    );
    assert_eq!(
      interpret(
        "g = RandomGraph[WattsStrogatzGraphDistribution[10, 0.5, 3]]; \
         {EdgeCount[g], SimpleGraphQ[g]}"
      )
      .unwrap(),
      "{30, True}"
    );
  }

  #[test]
  fn graph_distribution_with_count_and_options() {
    assert_eq!(
      interpret(
        "gs = RandomGraph[BarabasiAlbertGraphDistribution[8, 2], 3, \
         GraphLayout -> \"CircularEmbedding\"]; {Length[gs], Union[Head /@ gs]}"
      )
      .unwrap(),
      "{3, {Graph}}"
    );
  }
}

mod graph_q {
  use super::*;

  #[test]
  fn true_for_edge_list_graph() {
    assert_eq!(interpret("GraphQ[Graph[{1->2, 2->3}]]").unwrap(), "True");
  }

  #[test]
  fn true_for_complete_graph() {
    assert_eq!(interpret("GraphQ[CompleteGraph[4]]").unwrap(), "True");
  }

  #[test]
  fn true_for_path_graph() {
    assert_eq!(interpret("GraphQ[PathGraph[{1, 2, 3}]]").unwrap(), "True");
  }

  #[test]
  fn true_for_vertices_and_rule_edges() {
    assert_eq!(
      interpret("GraphQ[Graph[{1, 2, 3}, {1 -> 2}]]").unwrap(),
      "True"
    );
  }

  #[test]
  fn true_for_empty_edge_list() {
    assert_eq!(interpret("GraphQ[Graph[{1, 2}, {}]]").unwrap(), "True");
  }

  #[test]
  fn false_for_number() {
    assert_eq!(interpret("GraphQ[5]").unwrap(), "False");
  }

  #[test]
  fn false_for_string() {
    assert_eq!(interpret(r#"GraphQ["abc"]"#).unwrap(), "False");
  }

  #[test]
  fn false_for_bare_edge_list() {
    assert_eq!(interpret("GraphQ[{1 -> 2}]").unwrap(), "False");
  }

  #[test]
  fn false_for_invalid_edge() {
    assert_eq!(
      interpret(r#"GraphQ[Graph[{1, 2, 3}, {1 -> 2, "x"}]]"#).unwrap(),
      "False"
    );
  }

  #[test]
  fn false_for_non_edge_in_edge_list() {
    assert_eq!(
      interpret("GraphQ[Graph[{1, 2, 3}, {1, 2}]]").unwrap(),
      "False"
    );
  }
}

mod cases {
  use super::super::case_helpers::assert_case;

  #[test]
  fn directed_edge() {
    assert_case(r#"DirectedEdge[x, y, z]"#, "x \u{F3D5} y \u{F3D5} z");
  }
  #[test]
  fn expr() {
    assert_case(r#"DirectedEdge[x, y, z]; a \[DirectedEdge] b"#, r#"a  b"#);
  }
  #[test]
  fn undirected_edge() {
    assert_case(r#"UndirectedEdge[x, y, z]"#, "x \u{F3D4} y \u{F3D4} z");
  }
  #[test]
  fn less() {
    assert_case(r#"UndirectedEdge[x, y, z]; a <-> b"#, r#"a <-> b"#);
  }
}

mod vertex_in_degree {
  use super::*;

  #[test]
  fn directed_edge_list() {
    assert_eq!(
      interpret("VertexInDegree[{1 -> 2, 2 -> 3, 3 -> 1, 1 -> 3}]").unwrap(),
      "{1, 1, 2}"
    );
  }

  #[test]
  fn vertex_order_follows_first_appearance() {
    assert_eq!(
      interpret("VertexInDegree[{3 -> 2, 1 -> 3, 2 -> 1}]").unwrap(),
      "{1, 1, 1}"
    );
  }

  #[test]
  fn graph_with_explicit_vertices() {
    assert_eq!(
      interpret(
        "VertexInDegree[Graph[{a, b, c, d}, \
         {a -> b, b -> c, c -> a, a -> c, d -> a}]]"
      )
      .unwrap(),
      "{2, 1, 2, 0}"
    );
  }

  #[test]
  fn directed_self_loop_counts_once() {
    assert_eq!(
      interpret("VertexInDegree[{1 -> 1, 1 -> 2, 2 -> 1}]").unwrap(),
      "{2, 1}"
    );
  }

  #[test]
  fn pure_undirected_counts_both_endpoints() {
    assert_eq!(
      interpret("VertexInDegree[{1 <-> 2, 2 <-> 3, 3 <-> 1}]").unwrap(),
      "{2, 2, 2}"
    );
  }

  #[test]
  fn undirected_self_loop_counts_twice() {
    assert_eq!(
      interpret("VertexInDegree[{1 <-> 1, 1 <-> 2}]").unwrap(),
      "{3, 1}"
    );
  }

  #[test]
  fn mixed_graph_ignores_undirected_edges() {
    // A graph with any directed edge is a mixed graph: undirected edges
    // contribute nothing to in-degree.
    assert_eq!(
      interpret("VertexInDegree[{1 -> 2, 2 <-> 3, 3 -> 1}]").unwrap(),
      "{1, 1, 0}"
    );
    assert_eq!(
      interpret("VertexInDegree[{1 <-> 2, 2 <-> 3, 3 <-> 1, 1 -> 2}]").unwrap(),
      "{0, 1, 0}"
    );
  }

  #[test]
  fn directed_and_undirected_edge_heads() {
    assert_eq!(
      interpret(
        "VertexInDegree[{DirectedEdge[a, b], \
         UndirectedEdge[b, c], DirectedEdge[c, a]}]"
      )
      .unwrap(),
      "{1, 1, 0}"
    );
  }

  #[test]
  fn single_vertex_query() {
    assert_eq!(
      interpret("VertexInDegree[{1 -> 2, 2 -> 3, 3 -> 1, 1 -> 3}, 1]").unwrap(),
      "1"
    );
    assert_eq!(
      interpret(
        "VertexInDegree[Graph[{a, b, c}, {a -> b, b -> c, c -> a, a -> c}], c]"
      )
      .unwrap(),
      "2"
    );
  }

  #[test]
  fn no_edges() {
    assert_eq!(
      interpret("VertexInDegree[Graph[{1, 2, 3}, {}]]").unwrap(),
      "{0, 0, 0}"
    );
  }

  #[test]
  fn unknown_vertex_stays_unevaluated() {
    assert_eq!(
      interpret("VertexInDegree[{1 -> 2, 2 -> 3}, 5]").unwrap(),
      "VertexInDegree[{1 -> 2, 2 -> 3}, 5]"
    );
  }
}

mod vertex_out_degree {
  use super::*;

  #[test]
  fn directed_edge_list() {
    assert_eq!(
      interpret("VertexOutDegree[{1 -> 2, 2 -> 3, 3 -> 1, 1 -> 3}]").unwrap(),
      "{2, 1, 1}"
    );
  }

  #[test]
  fn graph_with_explicit_vertices() {
    assert_eq!(
      interpret("VertexOutDegree[Graph[{1, 2, 3}, {1 -> 2, 2 -> 3}]]").unwrap(),
      "{1, 1, 0}"
    );
  }

  #[test]
  fn directed_self_loop_counts_once() {
    assert_eq!(
      interpret("VertexOutDegree[{1 -> 1, 1 -> 2, 2 -> 1}]").unwrap(),
      "{2, 1}"
    );
  }

  #[test]
  fn pure_undirected_counts_both_endpoints() {
    assert_eq!(
      interpret("VertexOutDegree[{1 <-> 2, 2 <-> 3, 3 <-> 1}]").unwrap(),
      "{2, 2, 2}"
    );
  }

  #[test]
  fn undirected_self_loop_counts_twice() {
    assert_eq!(
      interpret("VertexOutDegree[{1 <-> 1, 1 <-> 2}]").unwrap(),
      "{3, 1}"
    );
  }

  #[test]
  fn mixed_graph_ignores_undirected_edges() {
    assert_eq!(
      interpret("VertexOutDegree[{1 -> 2, 2 <-> 3, 3 -> 1}]").unwrap(),
      "{1, 0, 1}"
    );
  }

  #[test]
  fn single_vertex_query() {
    assert_eq!(
      interpret("VertexOutDegree[{1 -> 2, 2 -> 3, 3 -> 1, 1 -> 3}, 1]")
        .unwrap(),
      "2"
    );
  }

  #[test]
  fn unknown_vertex_stays_unevaluated() {
    assert_eq!(
      interpret("VertexOutDegree[{1 -> 2, 2 -> 3}, 5]").unwrap(),
      "VertexOutDegree[{1 -> 2, 2 -> 3}, 5]"
    );
  }
}

mod weighted_adjacency_matrix {
  use super::*;

  #[test]
  fn directed_with_weights() {
    assert_eq!(
      // Normal[...] collapses wolframscript's SparseArray to the dense matrix
      // Woxi already returns, keeping the conformance comparison meaningful.
      interpret(
        "Normal[WeightedAdjacencyMatrix[\
         Graph[{1, 2, 3}, {1 -> 2, 2 -> 3}, EdgeWeight -> {5, 10}]]]"
      )
      .unwrap(),
      "{{0, 5, 0}, {0, 0, 10}, {0, 0, 0}}"
    );
  }

  #[test]
  fn undirected_with_weights() {
    assert_eq!(
      interpret(
        "Normal[WeightedAdjacencyMatrix[\
         Graph[{1, 2, 3}, {1 <-> 2, 2 <-> 3, 1 <-> 3}, \
         EdgeWeight -> {5, 10, 2}]]]"
      )
      .unwrap(),
      "{{0, 5, 2}, {5, 0, 10}, {2, 10, 0}}"
    );
  }

  #[test]
  fn implicit_vertices() {
    assert_eq!(
      interpret(
        "Normal[WeightedAdjacencyMatrix[\
         Graph[{1 <-> 2, 2 <-> 3}, EdgeWeight -> {5, 10}]]]"
      )
      .unwrap(),
      "{{0, 5, 0}, {5, 0, 10}, {0, 10, 0}}"
    );
  }

  #[test]
  fn default_weight_is_one() {
    assert_eq!(
      interpret("Normal[WeightedAdjacencyMatrix[Graph[{1 -> 2, 2 -> 3}]]]")
        .unwrap(),
      "{{0, 1, 0}, {0, 0, 1}, {0, 0, 0}}"
    );
  }

  #[test]
  fn directed_self_loop() {
    assert_eq!(
      interpret(
        "Normal[WeightedAdjacencyMatrix[\
         Graph[{1, 2}, {1 -> 1, 1 -> 2}, EdgeWeight -> {7, 3}]]]"
      )
      .unwrap(),
      "{{7, 3}, {0, 0}}"
    );
  }

  #[test]
  fn undirected_self_loop_counts_once() {
    assert_eq!(
      interpret(
        "Normal[WeightedAdjacencyMatrix[\
         Graph[{1, 2}, {1 <-> 1, 1 <-> 2}, EdgeWeight -> {7, 3}]]]"
      )
      .unwrap(),
      "{{7, 3}, {3, 0}}"
    );
  }

  #[test]
  fn parallel_edges_sum_weights() {
    assert_eq!(
      interpret(
        "Normal[WeightedAdjacencyMatrix[\
         Graph[{1, 2, 3}, {1 -> 2, 1 -> 2, 2 -> 3}, \
         EdgeWeight -> {5, 4, 10}]]]"
      )
      .unwrap(),
      "{{0, 9, 0}, {0, 0, 10}, {0, 0, 0}}"
    );
  }

  #[test]
  fn symbolic_weight() {
    assert_eq!(
      interpret(
        "Normal[WeightedAdjacencyMatrix[\
         Graph[{1, 2}, {1 <-> 2}, EdgeWeight -> {x}]]]"
      )
      .unwrap(),
      "{{0, x}, {x, 0}}"
    );
  }

  #[test]
  fn real_weight() {
    assert_eq!(
      interpret(
        "Normal[WeightedAdjacencyMatrix[\
         Graph[{1, 2}, {1 <-> 2}, EdgeWeight -> {2.5}]]]"
      )
      .unwrap(),
      "{{0, 2.5}, {2.5, 0}}"
    );
  }
}

mod find_shortest_path {
  use super::*;

  #[test]
  fn weighted_directed_dijkstra() {
    // Shortest weighted path a -> e in the RosettaCode Dijkstra example.
    assert_eq!(
      interpret(
        "FindShortestPath[Graph[{\"a\" \\[DirectedEdge] \"b\", \
         \"a\" \\[DirectedEdge] \"c\", \"b\" \\[DirectedEdge] \"c\", \
         \"b\" \\[DirectedEdge] \"d\", \"c\" \\[DirectedEdge] \"d\", \
         \"d\" \\[DirectedEdge] \"e\", \"a\" \\[DirectedEdge] \"f\", \
         \"c\" \\[DirectedEdge] \"f\", \"e\" \\[DirectedEdge] \"f\"}, \
         EdgeWeight -> {7, 9, 10, 15, 11, 6, 14, 2, 9}], \"a\", \"e\"]"
      )
      .unwrap(),
      "{a, c, d, e}"
    );
  }

  #[test]
  fn unreachable_returns_empty() {
    assert_eq!(
      interpret(
        "FindShortestPath[Graph[{\"a\" \\[DirectedEdge] \"b\"}], \"b\", \"a\"]"
      )
      .unwrap(),
      "{}"
    );
  }

  #[test]
  fn ties_favor_lower_numbered_vertices() {
    // Two equal-length paths exist around the cycle; wolframscript returns
    // the lexicographically smallest one (favoring lower vertices).
    assert_eq!(
      interpret("FindShortestPath[CycleGraph[6], 1, 4]").unwrap(),
      "{1, 2, 3, 4}"
    );
    assert_eq!(
      interpret("FindShortestPath[CycleGraph[8], 1, 5]").unwrap(),
      "{1, 2, 3, 4, 5}"
    );
    // From 2 the smallest neighbor is 1, so the path wraps the low side.
    assert_eq!(
      interpret("FindShortestPath[CycleGraph[6], 2, 5]").unwrap(),
      "{2, 1, 6, 5}"
    );
    // Grid graph: the lexicographically smallest geodesic from corner 1.
    assert_eq!(
      interpret("FindShortestPath[GridGraph[{3, 3}], 1, 9]").unwrap(),
      "{1, 2, 3, 6, 9}"
    );
  }

  #[test]
  fn weight_beats_vertex_order() {
    // The cheaper two-hop route wins even though the direct edge has a
    // lower-numbered next vertex.
    assert_eq!(
      interpret(
        "FindShortestPath[Graph[{1 -> 2, 2 -> 3, 1 -> 3}, \
         EdgeWeight -> {1, 1, 5}], 1, 3]"
      )
      .unwrap(),
      "{1, 2, 3}"
    );
  }
}

mod transitive_closure_graph {
  use super::*;

  #[test]
  fn directed_closures() {
    assert_eq!(
      interpret("TransitiveClosureGraph[Graph[{1 -> 2, 2 -> 3}]]").unwrap(),
      "Graph[<3>, <3>]"
    );
    assert_eq!(
      interpret("EdgeList[TransitiveClosureGraph[Graph[{1 -> 2, 2 -> 3}]]]")
        .unwrap(),
      "{1 \u{f3d5} 2, 1 \u{f3d5} 3, 2 \u{f3d5} 3}"
    );
    // A cycle closes into the complete digraph without self-loops
    assert_eq!(
      interpret(
        "EdgeList[TransitiveClosureGraph[Graph[{1 -> 2, 2 -> 3, 3 -> 1}]]]"
      )
      .unwrap(),
      "{1 \u{f3d5} 2, 1 \u{f3d5} 3, 2 \u{f3d5} 1, 2 \u{f3d5} 3, 3 \u{f3d5} 1, 3 \u{f3d5} 2}"
    );
    // Components stay separate; diamond DAG closes with the long edge
    assert_eq!(
      interpret("EdgeList[TransitiveClosureGraph[Graph[{1 -> 2, 3 -> 4}]]]")
        .unwrap(),
      "{1 \u{f3d5} 2, 3 \u{f3d5} 4}"
    );
    assert_eq!(
      interpret("EdgeList[TransitiveClosureGraph[Graph[{a -> b, b -> c}]]]")
        .unwrap(),
      "{a \u{f3d5} b, a \u{f3d5} c, b \u{f3d5} c}"
    );
  }

  #[test]
  fn undirected_closures_connect_components() {
    assert_eq!(
      interpret("EdgeList[TransitiveClosureGraph[Graph[{1 <-> 2, 2 <-> 3}]]]")
        .unwrap(),
      "{1 \u{f3d4} 2, 1 \u{f3d4} 3, 2 \u{f3d4} 3}"
    );
  }

  #[test]
  fn edge_lists_and_invalid_input() {
    // Raw edge lists wrap into a Graph first
    assert_eq!(
      interpret("TransitiveClosureGraph[{1 -> 2}]").unwrap(),
      "Graph[<2>, <1>]"
    );
    assert_eq!(
      interpret("TransitiveClosureGraph[x]").unwrap(),
      "TransitiveClosureGraph[x]"
    );
  }
}

mod transitive_reduction_graph {
  use super::*;

  #[test]
  fn directed_acyclic_reductions() {
    // The redundant long edge 1->3 is dropped (reachable via 1->2->3).
    assert_eq!(
      interpret(
        "EdgeList[TransitiveReductionGraph[Graph[{1 -> 2, 2 -> 3, 1 -> 3}]]]"
      )
      .unwrap(),
      "{1 \u{f3d5} 2, 2 \u{f3d5} 3}"
    );
    // A longer chain drops both shortcut edges 1->3 and 1->4.
    assert_eq!(
      interpret(
        "EdgeList[TransitiveReductionGraph[Graph[{1 -> 2, 2 -> 3, 3 -> 4, 1 -> 4, 1 -> 3}]]]"
      )
      .unwrap(),
      "{1 \u{f3d5} 2, 2 \u{f3d5} 3, 3 \u{f3d5} 4}"
    );
    // Symbolic vertices behave identically.
    assert_eq!(
      interpret(
        "EdgeList[TransitiveReductionGraph[Graph[{a -> b, b -> c, a -> c}]]]"
      )
      .unwrap(),
      "{a \u{f3d5} b, b \u{f3d5} c}"
    );
  }

  #[test]
  fn output_is_sorted_by_vertex_order() {
    // Edges given out of order still come back sorted by (source, target).
    assert_eq!(
      interpret(
        "EdgeList[TransitiveReductionGraph[Graph[{1 -> 3, 2 -> 3, 1 -> 2}]]]"
      )
      .unwrap(),
      "{1 \u{f3d5} 2, 2 \u{f3d5} 3}"
    );
  }

  #[test]
  fn disconnected_components() {
    assert_eq!(
      interpret(
        "EdgeList[TransitiveReductionGraph[Graph[{1 -> 2, 3 -> 4, 3 -> 5, 4 -> 5}]]]"
      )
      .unwrap(),
      "{1 \u{f3d5} 2, 3 \u{f3d5} 4, 4 \u{f3d5} 5}"
    );
  }

  #[test]
  fn graph_form_and_raw_edge_lists() {
    assert_eq!(
      interpret("TransitiveReductionGraph[Graph[{1 -> 2, 2 -> 3, 1 -> 3}]]")
        .unwrap(),
      "Graph[<3>, <2>]"
    );
    // Raw edge lists wrap into a Graph first, like TransitiveClosureGraph.
    assert_eq!(
      interpret("TransitiveReductionGraph[{1 -> 2, 2 -> 3, 1 -> 3}]").unwrap(),
      "Graph[<3>, <2>]"
    );
  }

  #[test]
  fn invalid_input_unevaluated() {
    assert_eq!(
      interpret("TransitiveReductionGraph[x]").unwrap(),
      "TransitiveReductionGraph[x]"
    );
  }

  #[test]
  fn drops_self_loops() {
    // A reflexive order relation (e.g. SubsetQ over all pairs) reduces to
    // its Hasse diagram.
    assert_eq!(
      interpret(
        "EdgeList[TransitiveReductionGraph[Graph[{1 -> 1, 1 -> 2, 2 -> 2, \
         2 -> 3, 1 -> 3, 3 -> 3}]]]"
      )
      .unwrap(),
      "{1 \u{f3d5} 2, 2 \u{f3d5} 3}"
    );
  }

  #[test]
  fn keeps_graph_options() {
    assert_eq!(
      interpret(
        "Options[TransitiveReductionGraph[Graph[{1 -> 2, 2 -> 3, 1 -> 3}, \
         VertexLabels -> {1 -> \"a\"}]], VertexLabels]"
      )
      .unwrap(),
      "{VertexLabels -> {1 -> a}}"
    );
  }

  #[test]
  fn merges_trailing_options() {
    assert_eq!(
      interpret(
        "g = TransitiveReductionGraph[Graph[{1 -> 2, 2 -> 3, 1 -> 3}], \
         PlotLabel -> \"x\"]; {EdgeList[g], Options[g, PlotLabel]}"
      )
      .unwrap(),
      "{{1 \u{f3d5} 2, 2 \u{f3d5} 3}, {PlotLabel -> x}}"
    );
  }

  #[test]
  fn non_option_second_argument_unevaluated() {
    assert_eq!(
      interpret("TransitiveReductionGraph[Graph[{1 -> 2}], x]").unwrap(),
      "TransitiveReductionGraph[Graph[<2>, <1>], x]"
    );
  }
}

mod find_independent_vertex_set {
  use super::*;

  #[test]
  fn maximum_sets() {
    assert_eq!(
      interpret(
        "FindIndependentVertexSet[Graph[{1 <-> 2, 2 <-> 3, 3 <-> 4, 4 <-> 1}]]"
      )
      .unwrap(),
      "{{1, 3}}"
    );
    assert_eq!(
      interpret("FindIndependentVertexSet[Graph[{1 <-> 2, 1 <-> 3, 1 <-> 4}]]")
        .unwrap(),
      "{{2, 3, 4}}"
    );
    assert_eq!(
      interpret(
        "FindIndependentVertexSet[Graph[{1 <-> 2, 2 <-> 3, 3 <-> 4, 4 <-> 5}]]"
      )
      .unwrap(),
      "{{1, 3, 5}}"
    );
    assert_eq!(
      interpret(
        "FindIndependentVertexSet[Graph[{1 <-> 2, 1 <-> 3, 2 <-> 3, 4 <-> 5}]]"
      )
      .unwrap(),
      "{{1, 4}}"
    );
    assert_eq!(
      interpret("FindIndependentVertexSet[Graph[{a <-> b, b <-> c}]]").unwrap(),
      "{{a, c}}"
    );
  }

  #[test]
  fn tie_break_uses_vertex_list_order() {
    // Vertex 2 appears first in the vertex list, so it wins the tie
    assert_eq!(
      interpret("FindIndependentVertexSet[Graph[{2 <-> 1}]]").unwrap(),
      "{{2}}"
    );
    assert_eq!(
      interpret(
        "FindIndependentVertexSet[Graph[{5 <-> 3, 3 <-> 1, 1 <-> 4, 4 <-> 2}]]"
      )
      .unwrap(),
      "{{5, 1, 2}}"
    );
  }

  #[test]
  fn directed_and_invalid_input() {
    // Directed graphs use the underlying undirected graph
    assert_eq!(
      interpret("FindIndependentVertexSet[Graph[{1 -> 2, 2 -> 3}]]").unwrap(),
      "{{1, 3}}"
    );
    assert_eq!(
      interpret("FindIndependentVertexSet[x]").unwrap(),
      "FindIndependentVertexSet[x]"
    );
  }
}

mod vertex_component {
  use super::*;

  #[test]
  fn undirected_components() {
    assert_eq!(
      interpret("VertexComponent[Graph[{1 <-> 2, 2 <-> 3, 4 <-> 5}], 1]")
        .unwrap(),
      "{1, 2, 3}"
    );
    assert_eq!(
      interpret("VertexComponent[Graph[{1 <-> 2, 2 <-> 3, 4 <-> 5}], {4}]")
        .unwrap(),
      "{4, 5}"
    );
    // BFS order from the seed, not vertex-list order
    assert_eq!(
      interpret("VertexComponent[Graph[{5 <-> 3, 3 <-> 1, 8 <-> 9}], 1]")
        .unwrap(),
      "{1, 3, 5}"
    );
    assert_eq!(
      interpret(
        "VertexComponent[Graph[{9 <-> 7, 7 <-> 5, 5 <-> 3, 2 <-> 4}], 5]"
      )
      .unwrap(),
      "{5, 7, 3, 9}"
    );
    assert_eq!(
      interpret("VertexComponent[Graph[{a <-> b, c <-> d}], b]").unwrap(),
      "{b, a}"
    );
  }

  #[test]
  fn list_valued_vertex_is_a_single_seed() {
    // A list that is itself a vertex is one seed, not a set of seeds
    assert_eq!(
      interpret(
        "VertexComponent[Graph[{{1, 1} <-> {2, 3}, {2, 3} <-> {4, 4}, {7, 7} <-> {8, 8}}], {2, 3}]"
      )
      .unwrap(),
      "{{2, 3}, {1, 1}, {4, 4}}"
    );
    assert_eq!(
      interpret(
        "VertexInComponent[Graph[{{1, 1} -> {2, 3}, {2, 3} -> {4, 4}}], {4, 4}]"
      )
      .unwrap(),
      "{{4, 4}, {2, 3}, {1, 1}}"
    );
    assert_eq!(
      interpret(
        "VertexOutComponent[Graph[{{1, 1} -> {2, 3}, {2, 3} -> {4, 4}}], {1, 1}]"
      )
      .unwrap(),
      "{{1, 1}, {2, 3}, {4, 4}}"
    );
  }

  #[test]
  fn directed_in_components() {
    // Directed graphs return the vertices that can REACH the seed
    assert_eq!(
      interpret("VertexComponent[Graph[{1 -> 2, 3 -> 2}], 1]").unwrap(),
      "{1}"
    );
    assert_eq!(
      interpret("VertexComponent[Graph[{1 -> 2, 3 -> 2}], 2]").unwrap(),
      "{2, 1, 3}"
    );
    assert_eq!(
      interpret("VertexComponent[Graph[{1 -> 2, 2 -> 1, 2 -> 3}], 1]").unwrap(),
      "{1, 2}"
    );
    assert_eq!(
      interpret("VertexComponent[Graph[{1 -> 2, 2 -> 3, 4 -> 3, 5 -> 4}], 3]")
        .unwrap(),
      "{3, 2, 4, 1, 5}"
    );
  }

  #[test]
  fn multiple_seeds_and_invalid_vertices() {
    // Seeds expand sequentially with shared visited state
    assert_eq!(
      interpret("VertexComponent[Graph[{1 <-> 2, 2 <-> 3, 4 <-> 5}], {1, 4}]")
        .unwrap(),
      "{1, 2, 3, 4, 5}"
    );
    assert_eq!(
      interpret("VertexComponent[Graph[{1 -> 2}], {2, 1}]").unwrap(),
      "{2, 1}"
    );
    // Unknown vertex emits VertexComponent::inv and stays unevaluated
    assert_eq!(
      interpret("VertexComponent[Graph[{1 <-> 2}], 7]").unwrap(),
      "VertexComponent[Graph[<2>, <1>], 7]"
    );
  }
}

mod vertex_in_out_component {
  use super::*;

  #[test]
  fn out_component_follows_directed_edges() {
    // Only vertices reachable from the seed along directed edges.
    assert_eq!(
      interpret(
        "VertexOutComponent[Graph[{1 -> 2, 2 -> 3, 3 -> 4, 4 -> 2}], 2]"
      )
      .unwrap(),
      "{2, 3, 4}"
    );
    // Length-bounded: at most one step out.
    assert_eq!(
      interpret(
        "VertexOutComponent[Graph[{1 -> 2, 2 -> 3, 3 -> 4, 4 -> 2}], 2, 1]"
      )
      .unwrap(),
      "{2, 3}"
    );
    // A plain directed chain: out-component of the middle is downstream only.
    assert_eq!(
      interpret("VertexOutComponent[Graph[{1 -> 2, 2 -> 3, 3 -> 4}], 3]")
        .unwrap(),
      "{3, 4}"
    );
    assert_eq!(
      interpret("VertexOutComponent[Graph[{a -> b, b -> c}], a]").unwrap(),
      "{a, b, c}"
    );
  }

  #[test]
  fn in_component_follows_edges_backwards() {
    assert_eq!(
      interpret(
        "VertexInComponent[Graph[{1 -> 2, 2 -> 3, 3 -> 4, 4 -> 2}], 3]"
      )
      .unwrap(),
      "{3, 2, 1, 4}"
    );
    assert_eq!(
      interpret(
        "VertexInComponent[Graph[{1 -> 2, 2 -> 3, 3 -> 4, 4 -> 2}], 3, 1]"
      )
      .unwrap(),
      "{3, 2}"
    );
    // Multiple seeds expand sequentially with shared visited state.
    assert_eq!(
      interpret(
        "VertexInComponent[Graph[{1 -> 2, 2 -> 3, 3 -> 4, 4 -> 2}], {1, 4}]"
      )
      .unwrap(),
      "{1, 4, 3, 2}"
    );
  }

  #[test]
  fn undirected_edges_are_bidirectional() {
    assert_eq!(
      interpret("VertexOutComponent[Graph[{1 <-> 2, 2 <-> 3, 4 <-> 5}], 1]")
        .unwrap(),
      "{1, 2, 3}"
    );
    assert_eq!(
      interpret("VertexInComponent[Graph[{1 <-> 2, 2 <-> 3, 4 <-> 5}], 1]")
        .unwrap(),
      "{1, 2, 3}"
    );
  }
}

mod weighted_adjacency_graph {
  use super::*;

  #[test]
  fn trailing_options_are_kept() {
    assert_eq!(
      interpret("g = WeightedAdjacencyGraph[{{Infinity, 1}, {2, Infinity}}, VertexLabels -> \"Name\", EdgeLabels -> \"EdgeWeight\"]; {Options[g, VertexLabels], Options[g, EdgeLabels], PropertyValue[g, EdgeWeight]}").unwrap(),
      "{{VertexLabels -> {Name}}, {EdgeLabels -> {EdgeWeight}}, {1, 2}}"
    );
    assert_eq!(
      interpret("EdgeList[WeightedAdjacencyGraph[{a, b}, {{Infinity, 1}, {2, Infinity}}, VertexLabels -> \"Name\"]]").unwrap(),
      "{a \u{f3d5} b, b \u{f3d5} a}"
    );
  }

  #[test]
  fn symmetric_matrices_give_undirected_graphs() {
    assert_eq!(
      interpret("WeightedAdjacencyGraph[{{Infinity, 2, Infinity}, {2, Infinity, 5}, {Infinity, 5, Infinity}}]").unwrap(),
      "Graph[<3>, <2>]"
    );
    assert_eq!(
      interpret("EdgeList[WeightedAdjacencyGraph[{{Infinity, 2, Infinity}, {2, Infinity, 5}, {Infinity, 5, Infinity}}]]").unwrap(),
      "{1 \u{f3d4} 2, 2 \u{f3d4} 3}"
    );
    // Custom vertex names
    assert_eq!(
      interpret("VertexList[WeightedAdjacencyGraph[{a, b, c}, {{Infinity, 2, Infinity}, {2, Infinity, 5}, {Infinity, 5, Infinity}}]]").unwrap(),
      "{a, b, c}"
    );
    // Diagonal entries are self-loops; zero is a real weight, only
    // Infinity marks absence
    assert_eq!(
      interpret("EdgeList[WeightedAdjacencyGraph[{{1, 2}, {2, Infinity}}]]")
        .unwrap(),
      "{1 \u{f3d4} 1, 1 \u{f3d4} 2}"
    );
  }

  #[test]
  fn asymmetric_matrices_give_directed_graphs() {
    assert_eq!(
      interpret(
        "EdgeList[WeightedAdjacencyGraph[{{Infinity, 2}, {3, Infinity}}]]"
      )
      .unwrap(),
      "{1 \u{f3d5} 2, 2 \u{f3d5} 1}"
    );
    // Finite diagonal entries of a directed matrix are self-loops too,
    // in row-major order with the other edges
    assert_eq!(
      interpret(
        "g = WeightedAdjacencyGraph[{{0, 1, Infinity}, {Infinity, Infinity, 3}, {2, Infinity, 0}}]; {EdgeList[g], PropertyValue[g, EdgeWeight]}"
      )
      .unwrap(),
      "{{1 \u{f3d5} 1, 1 \u{f3d5} 2, 2 \u{f3d5} 3, 3 \u{f3d5} 1, 3 \u{f3d5} 3}, {0, 1, 3, 2, 0}}"
    );
  }

  #[test]
  fn weights_survive_round_trips() {
    assert_eq!(
      interpret("Normal[WeightedAdjacencyMatrix[WeightedAdjacencyGraph[{{Infinity, 2, Infinity}, {2, Infinity, 5}, {Infinity, 5, Infinity}}]]]").unwrap(),
      "{{0, 2, 0}, {2, 0, 5}, {0, 5, 0}}"
    );
  }

  #[test]
  fn invalid_input() {
    assert_eq!(
      interpret("WeightedAdjacencyGraph[x]").unwrap(),
      "WeightedAdjacencyGraph[x]"
    );
  }
}

mod graph_distance_weighted {
  use super::*;

  #[test]
  fn uses_edge_weights_and_returns_reals() {
    // Regression: EdgeWeight was ignored (returned hop count 2)
    assert_eq!(
      interpret("GraphDistance[WeightedAdjacencyGraph[{{Infinity, 2, Infinity}, {2, Infinity, 5}, {Infinity, 5, Infinity}}], 1, 3]").unwrap(),
      "7."
    );
    assert_eq!(
      interpret("GraphDistance[WeightedAdjacencyGraph[{{Infinity, 2}, {3, Infinity}}], 2, 1]").unwrap(),
      "3."
    );
    // Dijkstra takes the cheap two-hop path over the expensive direct
    // edge
    assert_eq!(
      interpret("GraphDistance[WeightedAdjacencyGraph[{{Infinity, 1, 10}, {1, Infinity, 1}, {10, 1, Infinity}}], 1, 3]").unwrap(),
      "2."
    );
    // Unreachable stays Infinity; unweighted graphs keep integer hops
    assert_eq!(
      interpret("GraphDistance[WeightedAdjacencyGraph[{{Infinity, 2}, {Infinity, Infinity}}], 2, 1]").unwrap(),
      "Infinity"
    );
    assert_eq!(
      interpret("GraphDistance[Graph[{1 <-> 2, 2 <-> 3}], 1, 3]").unwrap(),
      "2"
    );
  }
}

mod find_minimum_cost_flow {
  use super::*;

  #[test]
  fn unit_capacity_min_cost_max_flow() {
    // Flow 2: the direct edge (4) plus the two-hop path (2 + 1)
    assert_eq!(
      interpret("FindMinimumCostFlow[{{0, 2, 4}, {0, 0, 1}, {0, 0, 0}}, 1, 3]")
        .unwrap(),
      "7"
    );
    assert_eq!(
      interpret("FindMinimumCostFlow[{{0, 1}, {0, 0}}, 1, 2]").unwrap(),
      "1"
    );
    assert_eq!(
      interpret("FindMinimumCostFlow[{{0, 5, 2, 0}, {0, 0, 0, 3}, {0, 0, 0, 4}, {0, 0, 0, 0}}, 1, 4]").unwrap(),
      "14"
    );
    assert_eq!(
      interpret("FindMinimumCostFlow[{{0, 1, 1, 0}, {0, 0, 0, 1}, {0, 0, 0, 1}, {0, 0, 0, 0}}, 1, 4]").unwrap(),
      "4"
    );
    // Reverse-direction entries are separate arcs
    assert_eq!(
      interpret("FindMinimumCostFlow[{{0, 3}, {2, 0}}, 1, 2]").unwrap(),
      "3"
    );
    // Residual rerouting: diamond with a cross edge
    assert_eq!(
      interpret("FindMinimumCostFlow[{{0, 1, 2, 0}, {0, 0, 1, 2}, {0, 0, 0, 1}, {0, 0, 0, 0}}, 1, 4]").unwrap(),
      "6"
    );
    assert_eq!(
      interpret("FindMinimumCostFlow[{{0, 9, 1, 0, 0}, {0, 0, 0, 1, 0}, {0, 0, 0, 9, 1}, {0, 0, 0, 0, 1}, {0, 0, 0, 0, 0}}, 1, 5]").unwrap(),
      "13"
    );
  }

  #[test]
  fn real_costs_give_reals() {
    assert_eq!(
      interpret(
        "FindMinimumCostFlow[{{0, 1.5, 0}, {0, 0, 2.5}, {0, 0, 0}}, 1, 3]"
      )
      .unwrap(),
      "4."
    );
  }

  #[test]
  fn no_flow_stays_unevaluated() {
    assert_eq!(
      interpret("FindMinimumCostFlow[{{0, 0}, {0, 0}}, 1, 2]").unwrap(),
      "FindMinimumCostFlow[{{0, 0}, {0, 0}}, 1, 2]"
    );
    assert_eq!(
      interpret("FindMinimumCostFlow[x, 1, 2]").unwrap(),
      "FindMinimumCostFlow[x, 1, 2]"
    );
  }
}

mod nearest_neighbor_graph {
  use super::*;

  #[test]
  fn nearest_neighbor_edges() {
    assert_eq!(
      interpret("NearestNeighborGraph[{{0, 0}, {1, 0}, {5, 5}, {6, 5}}]")
        .unwrap(),
      "Graph[<4>, <2>]"
    );
    assert_eq!(
      interpret(
        "EdgeList[NearestNeighborGraph[{{0, 0}, {1, 0}, {5, 5}, {6, 5}}]]"
      )
      .unwrap(),
      "{{0, 0} \u{f3d4} {1, 0}, {5, 5} \u{f3d4} {6, 5}}"
    );
    // Mutual nearest neighbors collapse into single undirected edges
    assert_eq!(
      interpret("EdgeList[NearestNeighborGraph[{1, 2, 4, 8}]]").unwrap(),
      "{1 \u{f3d4} 2, 2 \u{f3d4} 4, 4 \u{f3d4} 8}"
    );
    // Vertices keep input order even when scrambled
    assert_eq!(
      interpret("EdgeList[NearestNeighborGraph[{10, 3, 7}]]").unwrap(),
      "{10 \u{f3d4} 7, 3 \u{f3d4} 7}"
    );
    assert_eq!(
      interpret("VertexList[NearestNeighborGraph[{1, 2, 4, 8}]]").unwrap(),
      "{1, 2, 4, 8}"
    );
  }

  #[test]
  fn ties_include_all_equidistant_points() {
    assert_eq!(
      interpret("EdgeList[NearestNeighborGraph[{0, 1, 2, 3}]]").unwrap(),
      "{0 \u{f3d4} 1, 1 \u{f3d4} 2, 2 \u{f3d4} 3}"
    );
    assert_eq!(
      interpret("EdgeList[NearestNeighborGraph[{0, 2, 4}]]").unwrap(),
      "{0 \u{f3d4} 2, 2 \u{f3d4} 4}"
    );
  }

  #[test]
  fn k_nearest_and_real_coordinates() {
    assert_eq!(
      interpret("EdgeList[NearestNeighborGraph[{1, 2, 4, 8}, 2]]").unwrap(),
      "{1 \u{f3d4} 2, 1 \u{f3d4} 4, 2 \u{f3d4} 4, 2 \u{f3d4} 8, 4 \u{f3d4} 8}"
    );
    assert_eq!(
      interpret(
        "EdgeList[NearestNeighborGraph[{{0, 0}, {2, 0}, {4, 1}, {1, 3}}, 2]]"
      )
      .unwrap(),
      "{{0, 0} \u{f3d4} {2, 0}, {0, 0} \u{f3d4} {1, 3}, {2, 0} \u{f3d4} {4, 1}, {2, 0} \u{f3d4} {1, 3}, {4, 1} \u{f3d4} {1, 3}}"
    );
    assert_eq!(
      interpret(
        "EdgeList[NearestNeighborGraph[{{0., 0.}, {1.5, 0.}, {1.5, 1.}}]]"
      )
      .unwrap(),
      "{{0., 0.} \u{f3d4} {1.5, 0.}, {1.5, 0.} \u{f3d4} {1.5, 1.}}"
    );
  }

  #[test]
  fn invalid_input() {
    // NearestNeighborGraph::list message
    assert_eq!(
      interpret("NearestNeighborGraph[x]").unwrap(),
      "NearestNeighborGraph[x]"
    );
  }
}

mod harary_graph {
  use super::*;

  #[test]
  fn displays_as_graph_summary() {
    assert_eq!(interpret("HararyGraph[2, 8]").unwrap(), "Graph[<8>, <8>]");
    assert_eq!(interpret("HararyGraph[4, 9]").unwrap(), "Graph[<9>, <18>]");
  }

  #[test]
  fn even_k_is_circulant() {
    // H_{2,n} is the cycle; H_{2r,n} connects each vertex to its r
    // nearest neighbors on each side
    assert_eq!(
      interpret("EdgeList[HararyGraph[2, 8]]").unwrap(),
      "{1 \u{f3d4} 2, 1 \u{f3d4} 8, 2 \u{f3d4} 3, 3 \u{f3d4} 4, 4 \u{f3d4} 5, 5 \u{f3d4} 6, 6 \u{f3d4} 7, 7 \u{f3d4} 8}"
    );
    assert_eq!(interpret("EdgeCount[HararyGraph[4, 8]]").unwrap(), "16");
  }

  #[test]
  fn odd_k_even_n_adds_diameters() {
    // H_{3,8}: cycle plus the four diameters
    assert_eq!(
      interpret("EdgeList[HararyGraph[3, 8]]").unwrap(),
      "{1 \u{f3d4} 2, 1 \u{f3d4} 5, 1 \u{f3d4} 8, 2 \u{f3d4} 3, 2 \u{f3d4} 6, 3 \u{f3d4} 4, 3 \u{f3d4} 7, 4 \u{f3d4} 5, 4 \u{f3d4} 8, 5 \u{f3d4} 6, 6 \u{f3d4} 7, 7 \u{f3d4} 8}"
    );
  }

  #[test]
  fn odd_k_odd_n_adds_half_diagonals() {
    // H_{3,7}: cycle, the (1, 1+(n-1)/2) edge, and (i, i+(n+1)/2)
    assert_eq!(
      interpret("EdgeList[HararyGraph[3, 7]]").unwrap(),
      "{1 \u{f3d4} 2, 1 \u{f3d4} 4, 1 \u{f3d4} 5, 1 \u{f3d4} 7, 2 \u{f3d4} 3, 2 \u{f3d4} 6, 3 \u{f3d4} 4, 3 \u{f3d4} 7, 4 \u{f3d4} 5, 5 \u{f3d4} 6, 6 \u{f3d4} 7}"
    );
  }

  #[test]
  fn k_equals_n_minus_one_is_complete() {
    assert_eq!(interpret("EdgeCount[HararyGraph[7, 8]]").unwrap(), "28");
    assert_eq!(
      interpret("EdgeList[HararyGraph[2, 3]]").unwrap(),
      "{1 \u{f3d4} 2, 1 \u{f3d4} 3, 2 \u{f3d4} 3}"
    );
  }

  #[test]
  fn edge_count_is_ceil_kn_over_2() {
    assert_eq!(interpret("EdgeCount[HararyGraph[3, 11]]").unwrap(), "17");
    assert_eq!(interpret("VertexCount[HararyGraph[4, 9]]").unwrap(), "9");
    assert_eq!(
      interpret("VertexList[HararyGraph[3, 11]]").unwrap(),
      "{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11}"
    );
  }

  #[test]
  fn options_are_accepted_and_ignored() {
    assert_eq!(
      interpret("HararyGraph[3, 7, PlotLabel -> x]").unwrap(),
      "Graph[<7>, <11>]"
    );
  }

  #[test]
  fn k_must_be_at_least_two() {
    assert_eq!(interpret("HararyGraph[1, 5]").unwrap(), "HararyGraph[1, 5]");
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains(
        "HararyGraph::intg: Integer greater than 1 expected at position 1 in HararyGraph[1, 5]."
      )),
      "expected intg message, got {msgs:?}"
    );
  }

  #[test]
  fn n_must_exceed_k() {
    assert_eq!(interpret("HararyGraph[8, 8]").unwrap(), "HararyGraph[8, 8]");
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains(
        "HararyGraph::intg: Integer greater than 8 expected at position 2 in HararyGraph[8, 8]."
      )),
      "expected intg message, got {msgs:?}"
    );
  }

  #[test]
  fn non_positive_and_real_arguments_warn_intpm() {
    assert_eq!(interpret("HararyGraph[0, 5]").unwrap(), "HararyGraph[0, 5]");
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains(
        "HararyGraph::intpm: Positive machine-sized integer expected at position 1 in HararyGraph[0, 5]."
      )),
      "expected intpm message, got {msgs:?}"
    );
    assert_eq!(
      interpret("HararyGraph[3, 7.5]").unwrap(),
      "HararyGraph[3, 7.5]"
    );
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains(
        "HararyGraph::intpm: Positive machine-sized integer expected at position 2 in HararyGraph[3, 7.5]."
      )),
      "expected intpm message, got {msgs:?}"
    );
  }

  #[test]
  fn symbolic_arguments_stay_unevaluated_silently() {
    assert_eq!(interpret("HararyGraph[2, n]").unwrap(), "HararyGraph[2, n]");
    let msgs = woxi::get_captured_messages_raw();
    assert!(msgs.is_empty(), "expected no messages, got {msgs:?}");
  }

  #[test]
  fn non_option_extra_argument_warns_nonopt() {
    assert_eq!(
      interpret("HararyGraph[3, 7, 1]").unwrap(),
      "HararyGraph[3, 7, 1]"
    );
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains(
        "HararyGraph::nonopt: Options expected (instead of 1) beyond position 2 in HararyGraph[3, 7, 1]."
      )),
      "expected nonopt message, got {msgs:?}"
    );
  }
}

mod connectivity {
  use super::*;

  #[test]
  fn edge_connectivity_basic() {
    assert_eq!(
      interpret("EdgeConnectivity[CompleteGraph[5]]").unwrap(),
      "4"
    );
    assert_eq!(interpret("EdgeConnectivity[CycleGraph[6]]").unwrap(), "2");
    assert_eq!(interpret("EdgeConnectivity[StarGraph[6]]").unwrap(), "1");
    assert_eq!(
      interpret("EdgeConnectivity[PathGraph[Range[5]]]").unwrap(),
      "1"
    );
    assert_eq!(
      interpret("EdgeConnectivity[PetersenGraph[5, 2]]").unwrap(),
      "3"
    );
  }

  // Directed edge connectivity is the smallest s-t edge cut over all ordered
  // vertex pairs (0 when the graph is not strongly connected).
  #[test]
  fn edge_connectivity_directed() {
    assert_eq!(
      interpret("EdgeConnectivity[Graph[{1 -> 2, 2 -> 3, 3 -> 1}]]").unwrap(),
      "1"
    );
    // The complete digraph on three vertices has two arc-disjoint s-t paths.
    assert_eq!(
      interpret(
        "EdgeConnectivity[Graph[{1 -> 2, 2 -> 1, 1 -> 3, 2 -> 3, 3 -> 1, \
         3 -> 2}]]"
      )
      .unwrap(),
      "2"
    );
    // A directed path is not strongly connected.
    assert_eq!(
      interpret("EdgeConnectivity[Graph[{1 -> 2, 2 -> 3, 3 -> 4}]]").unwrap(),
      "0"
    );
  }

  #[test]
  fn vertex_connectivity_basic() {
    assert_eq!(
      interpret("VertexConnectivity[CompleteGraph[5]]").unwrap(),
      "4"
    );
    assert_eq!(interpret("VertexConnectivity[CycleGraph[6]]").unwrap(), "2");
    assert_eq!(interpret("VertexConnectivity[StarGraph[6]]").unwrap(), "1");
    assert_eq!(
      interpret("VertexConnectivity[PetersenGraph[5, 2]]").unwrap(),
      "3"
    );
    assert_eq!(
      interpret("VertexConnectivity[GridGraph[{3, 3}]]").unwrap(),
      "2"
    );
  }

  // Directed vertex connectivity is the smallest s-t vertex cut over ordered
  // non-adjacent pairs (n-1 for the complete digraph, 0 when not strongly
  // connected).
  #[test]
  fn vertex_connectivity_directed() {
    assert_eq!(
      interpret("VertexConnectivity[Graph[{1 -> 2, 2 -> 3, 3 -> 1}]]").unwrap(),
      "1"
    );
    assert_eq!(
      interpret(
        "VertexConnectivity[Graph[{1 -> 2, 2 -> 1, 1 -> 3, 2 -> 3, 3 -> 1, \
         3 -> 2}]]"
      )
      .unwrap(),
      "2"
    );
    // A directed path is not strongly connected.
    assert_eq!(
      interpret("VertexConnectivity[Graph[{1 -> 2, 2 -> 3, 3 -> 4}]]").unwrap(),
      "0"
    );
    // Vertex 2 is a cut vertex of this strongly connected digraph.
    assert_eq!(
      interpret("VertexConnectivity[Graph[{1 -> 2, 2 -> 1, 2 -> 3, 3 -> 2}]]")
        .unwrap(),
      "1"
    );
  }

  #[test]
  fn harary_graphs_are_exactly_k_connected() {
    // H_{k,n} is the minimal k-connected graph — cross-validates both
    // HararyGraph and the connectivity algorithms
    assert_eq!(
      interpret(
        "Table[{VertexConnectivity[HararyGraph[k, 9]], EdgeConnectivity[HararyGraph[k, 9]]}, {k, 2, 8}]"
      )
      .unwrap(),
      "{{2, 2}, {3, 3}, {4, 4}, {5, 5}, {6, 6}, {7, 7}, {8, 8}}"
    );
  }

  #[test]
  fn disconnected_graphs_have_zero_connectivity() {
    assert_eq!(
      interpret(
        "g = Graph[{1, 2, 3, 4}, {1 <-> 2, 3 <-> 4}]; {EdgeConnectivity[g], VertexConnectivity[g]}"
      )
      .unwrap(),
      "{0, 0}"
    );
    assert_eq!(
      interpret("VertexConnectivity[Graph[{1, 2, 3}, {}]]").unwrap(),
      "0"
    );
  }

  #[test]
  fn s_t_connectivity() {
    assert_eq!(
      interpret(
        "g = Graph[{1, 2, 3, 4, 5, 6}, {1 <-> 2, 2 <-> 3, 3 <-> 4, 1 <-> 5, 5 <-> 6, 6 <-> 4, 2 <-> 5, 3 <-> 6}]; {EdgeConnectivity[g, 2, 6], VertexConnectivity[g, 2, 6]}"
      )
      .unwrap(),
      "{2, 2}"
    );
    // Non-adjacent pair on a cycle
    assert_eq!(
      interpret("VertexConnectivity[CycleGraph[5], 1, 3]").unwrap(),
      "2"
    );
  }

  #[test]
  fn adjacent_vertices_have_vertex_connectivity_zero() {
    // wolframscript convention: no vertex cut separates adjacent vertices
    assert_eq!(
      interpret("VertexConnectivity[CycleGraph[5], 1, 2]").unwrap(),
      "0"
    );
    assert_eq!(
      interpret("VertexConnectivity[CompleteGraph[5], 1, 2]").unwrap(),
      "0"
    );
  }

  #[test]
  fn same_vertex_artifacts() {
    // wolframscript: s == t gives the degree (edge) or edge count (vertex)
    assert_eq!(
      interpret("EdgeConnectivity[StarGraph[6], 1, 1]").unwrap(),
      "5"
    );
    assert_eq!(
      interpret("EdgeConnectivity[StarGraph[6], 3, 3]").unwrap(),
      "1"
    );
    assert_eq!(
      interpret("VertexConnectivity[CompleteGraph[5], 1, 1]").unwrap(),
      "10"
    );
    assert_eq!(
      interpret("VertexConnectivity[CycleGraph[5], 1, 1]").unwrap(),
      "5"
    );
  }

  #[test]
  fn single_vertex_graph() {
    // wolframscript: EdgeConnectivity stays unevaluated, VertexConnectivity
    // gives 0
    assert_eq!(
      interpret("EdgeConnectivity[Graph[{1}, {}]]").unwrap(),
      "EdgeConnectivity[Graph[<1>, <0>]]"
    );
    assert_eq!(
      interpret("VertexConnectivity[Graph[{1}, {}]]").unwrap(),
      "0"
    );
  }

  #[test]
  fn invalid_vertex_emits_inv_message() {
    assert_eq!(
      interpret("EdgeConnectivity[CycleGraph[5], 1, 7]").unwrap(),
      "EdgeConnectivity[Graph[<5>, <5>], 1, 7]"
    );
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains(
        "EdgeConnectivity::inv: The argument 3 in EdgeConnectivity[Graph[<5>, <5>], 1, 7] is not a valid vertex."
      )),
      "expected inv message, got {msgs:?}"
    );
    assert_eq!(
      interpret("VertexConnectivity[CycleGraph[5], 9, 2]").unwrap(),
      "VertexConnectivity[Graph[<5>, <5>], 9, 2]"
    );
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains(
        "VertexConnectivity::inv: The argument 2 in VertexConnectivity[Graph[<5>, <5>], 9, 2] is not a valid vertex."
      )),
      "expected inv message, got {msgs:?}"
    );
  }

  #[test]
  fn non_graph_argument_stays_unevaluated() {
    assert_eq!(
      interpret("EdgeConnectivity[x]").unwrap(),
      "EdgeConnectivity[x]"
    );
    let msgs = woxi::get_captured_messages_raw();
    assert!(msgs.is_empty(), "expected no messages, got {msgs:?}");
  }
}

mod k_core_components {
  use super::*;

  #[test]
  fn finds_k_core_components() {
    // Two 3-cores joined by a path through vertex 5
    assert_eq!(
      interpret(
        "g = Graph[{1, 2, 3, 4, 5, 6, 7, 8, 9}, {1 <-> 2, 1 <-> 3, 1 <-> 4, 2 <-> 3, 2 <-> 4, 3 <-> 4, 4 <-> 5, 5 <-> 6, 6 <-> 7, 6 <-> 8, 6 <-> 9, 7 <-> 8, 7 <-> 9, 8 <-> 9}]; KCoreComponents[g, 3]"
      )
      .unwrap(),
      "{{6, 7, 8, 9}, {1, 2, 3, 4}}"
    );
    assert_eq!(
      interpret("KCoreComponents[CycleGraph[5], 2]").unwrap(),
      "{{1, 2, 3, 4, 5}}"
    );
    assert_eq!(
      interpret("KCoreComponents[PetersenGraph[5, 2], 3]").unwrap(),
      "{{1, 2, 3, 4, 5, 6, 7, 8, 9, 10}}"
    );
  }

  #[test]
  fn component_ordering() {
    // Size descending, ties broken by descending position of the first
    // member in the vertex list
    assert_eq!(
      interpret(
        "g = Graph[{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11}, {1 <-> 2, 1 <-> 3, 2 <-> 3, 4 <-> 5, 4 <-> 6, 4 <-> 7, 5 <-> 6, 5 <-> 7, 6 <-> 7, 9 <-> 10, 9 <-> 11, 10 <-> 11}]; KCoreComponents[g, 2]"
      )
      .unwrap(),
      "{{4, 5, 6, 7}, {9, 10, 11}, {1, 2, 3}}"
    );
    assert_eq!(
      interpret(
        "g = Graph[{1, 2, 3, 10}, {1 <-> 10, 2 <-> 3}]; KCoreComponents[g, 1]"
      )
      .unwrap(),
      "{{2, 3}, {1, 10}}"
    );
    // Members appear in VertexList order, not sorted by value
    assert_eq!(
      interpret(
        "g = Graph[{5, 4, 3, 2, 1}, {5 <-> 4, 2 <-> 1}]; KCoreComponents[g, 1]"
      )
      .unwrap(),
      "{{2, 1}, {5, 4}}"
    );
  }

  #[test]
  fn k_larger_than_max_degree_gives_empty() {
    assert_eq!(
      interpret("KCoreComponents[CycleGraph[5], 7]").unwrap(),
      "{}"
    );
  }

  #[test]
  fn degree_one_core_keeps_leaves() {
    assert_eq!(
      interpret("KCoreComponents[StarGraph[6], 1]").unwrap(),
      "{{1, 2, 3, 4, 5, 6}}"
    );
    assert_eq!(
      interpret("KCoreComponents[CompleteGraph[6], 5]").unwrap(),
      "{{1, 2, 3, 4, 5, 6}}"
    );
    assert_eq!(
      interpret("KCoreComponents[WheelGraph[7], 3]").unwrap(),
      "{{1, 2, 3, 4, 5, 6, 7}}"
    );
  }

  #[test]
  fn in_out_parameter_accepted() {
    assert_eq!(
      interpret("KCoreComponents[CycleGraph[5], 2, \"In\"]").unwrap(),
      "{{1, 2, 3, 4, 5}}"
    );
    assert_eq!(
      interpret("KCoreComponents[CycleGraph[5], 2, \"Out\"]").unwrap(),
      "{{1, 2, 3, 4, 5}}"
    );
  }

  #[test]
  fn invalid_parameter_emits_inv() {
    assert_eq!(
      interpret("KCoreComponents[CycleGraph[5], 2, \"Bogus\"]").unwrap(),
      "KCoreComponents[Graph[<5>, <5>], 2, Bogus]"
    );
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains(
        "KCoreComponents::inv: The argument Bogus in KCoreComponents[Graph[<5>, <5>], 2, Bogus] is not a valid parameter."
      )),
      "expected inv message, got {msgs:?}"
    );
  }

  #[test]
  fn non_integer_k_emits_int() {
    assert_eq!(
      interpret("KCoreComponents[CycleGraph[5], 1.5]").unwrap(),
      "KCoreComponents[Graph[<5>, <5>], 1.5]"
    );
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains(
        "KCoreComponents::int: Integer expected at position 2 in KCoreComponents[Graph[<5>, <5>], 1.5]."
      )),
      "expected int message, got {msgs:?}"
    );
  }

  #[test]
  fn wrong_arg_count_emits_argtu() {
    assert_eq!(
      interpret("KCoreComponents[CycleGraph[5]]").unwrap(),
      "KCoreComponents[Graph[<5>, <5>]]"
    );
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains(
        "KCoreComponents::argtu: KCoreComponents called with 1 argument; 2 or 3 arguments are expected."
      )),
      "expected argtu message, got {msgs:?}"
    );
  }

  #[test]
  fn non_graph_stays_unevaluated() {
    assert_eq!(
      interpret("KCoreComponents[x, 2]").unwrap(),
      "KCoreComponents[x, 2]"
    );
    let msgs = woxi::get_captured_messages_raw();
    assert!(msgs.is_empty(), "expected no messages, got {msgs:?}");
  }
}

mod find_clique {
  use super::*;

  #[test]
  fn finds_largest_clique() {
    assert_eq!(
      interpret("FindClique[CompleteGraph[4]]").unwrap(),
      "{{1, 2, 3, 4}}"
    );
    assert_eq!(
      interpret(
        "g = Graph[{1, 2, 3, 4, 5}, {1 <-> 2, 1 <-> 3, 2 <-> 3, 3 <-> 4, 4 <-> 5}]; FindClique[g]"
      )
      .unwrap(),
      "{{1, 2, 3}}"
    );
    assert_eq!(interpret("FindClique[CycleGraph[6]]").unwrap(), "{{1, 2}}");
  }

  #[test]
  fn largest_means_largest_not_first() {
    // The lexicographically first maximal clique {1, 2} is smaller than
    // the triangle — the triangle must win
    assert_eq!(
      interpret(
        "g4 = Graph[{1, 2, 3, 4, 5}, {1 <-> 2, 3 <-> 4, 3 <-> 5, 4 <-> 5}]; FindClique[g4]"
      )
      .unwrap(),
      "{{3, 4, 5}}"
    );
    // Ties go to the ascending-lexicographic first
    assert_eq!(
      interpret(
        "g2 = Graph[{1, 2, 3, 4, 5, 6}, {1 <-> 2, 1 <-> 3, 2 <-> 3, 4 <-> 5, 4 <-> 6, 5 <-> 6}]; FindClique[g2]"
      )
      .unwrap(),
      "{{1, 2, 3}}"
    );
  }

  #[test]
  fn only_maximal_cliques_count() {
    // Every edge of a triangle is inside the triangle, so no maximal
    // clique has size <= 2
    assert_eq!(
      interpret(
        "g2 = Graph[{1, 2, 3, 4, 5, 6}, {1 <-> 2, 1 <-> 3, 2 <-> 3, 4 <-> 5, 4 <-> 6, 5 <-> 6}]; FindClique[g2, 2, All]"
      )
      .unwrap(),
      "{}"
    );
  }

  #[test]
  fn all_results_sorted_size_then_reverse_lex() {
    assert_eq!(
      interpret("FindClique[CycleGraph[6], 2, All]").unwrap(),
      "{{5, 6}, {4, 5}, {3, 4}, {2, 3}, {1, 6}, {1, 2}}"
    );
    assert_eq!(
      interpret(
        "g3 = Graph[{1, 2, 3, 4, 5, 6, 7}, {1 <-> 2, 2 <-> 3, 3 <-> 1, 3 <-> 4, 4 <-> 5, 5 <-> 6, 6 <-> 4, 6 <-> 7}]; FindClique[g3, 3, All]"
      )
      .unwrap(),
      "{{4, 5, 6}, {1, 2, 3}, {6, 7}, {3, 4}}"
    );
  }

  #[test]
  fn count_takes_ascending_enumeration_prefix() {
    // count k >= 2: first k maximal cliques in ascending order, then
    // sorted by size descending / lex descending
    assert_eq!(
      interpret(
        "g3 = Graph[{1, 2, 3, 4, 5, 6, 7}, {1 <-> 2, 2 <-> 3, 3 <-> 1, 3 <-> 4, 4 <-> 5, 5 <-> 6, 6 <-> 4, 6 <-> 7}]; FindClique[g3, 3, 2]"
      )
      .unwrap(),
      "{{1, 2, 3}, {3, 4}}"
    );
    assert_eq!(
      interpret(
        "g3 = Graph[{1, 2, 3, 4, 5, 6, 7}, {1 <-> 2, 2 <-> 3, 3 <-> 1, 3 <-> 4, 4 <-> 5, 5 <-> 6, 6 <-> 4, 6 <-> 7}]; FindClique[g3, 3, 3]"
      )
      .unwrap(),
      "{{4, 5, 6}, {1, 2, 3}, {3, 4}}"
    );
  }

  #[test]
  fn size_specifications() {
    assert_eq!(
      interpret(
        "g = Graph[{1, 2, 3, 4, 5}, {1 <-> 2, 1 <-> 3, 2 <-> 3, 3 <-> 4, 4 <-> 5}]; {FindClique[g, 2], FindClique[g, {2}], FindClique[g, {1, 2}]}"
      )
      .unwrap(),
      "{{{3, 4}}, {{3, 4}}, {{3, 4}}}"
    );
    assert_eq!(
      interpret("FindClique[CompleteGraph[5], {3}, All]").unwrap(),
      "{}"
    );
    assert_eq!(
      interpret("FindClique[CycleGraph[5], Infinity, All]").unwrap(),
      "{{4, 5}, {3, 4}, {2, 3}, {1, 5}, {1, 2}}"
    );
  }

  #[test]
  fn isolated_vertices_are_one_cliques() {
    assert_eq!(interpret("FindClique[Graph[{1, 2}, {}]]").unwrap(), "{{1}}");
    assert_eq!(interpret("FindClique[Graph[{}, {}]]").unwrap(), "{}");
  }

  #[test]
  fn invalid_spec_emits_inv() {
    assert_eq!(
      interpret("FindClique[CycleGraph[5], 0]").unwrap(),
      "FindClique[Graph[<5>, <5>], 0]"
    );
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains(
        "FindClique::inv: The argument 0 in FindClique[Graph[<5>, <5>], 0] is not a valid parameter."
      )),
      "expected inv message, got {msgs:?}"
    );
    assert_eq!(
      interpret("FindClique[CycleGraph[5], {1, 2, 3}]").unwrap(),
      "FindClique[Graph[<5>, <5>], {1, 2, 3}]"
    );
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains(
        "FindClique::inv: The argument {1, 2, 3} in FindClique[Graph[<5>, <5>], {1, 2, 3}] is not a valid parameter."
      )),
      "expected inv message, got {msgs:?}"
    );
  }

  #[test]
  fn non_graph_stays_unevaluated() {
    assert_eq!(interpret("FindClique[x]").unwrap(), "FindClique[x]");
    let msgs = woxi::get_captured_messages_raw();
    assert!(msgs.is_empty(), "expected no messages, got {msgs:?}");
  }
}

mod petersen_graph_labeling {
  use super::*;

  #[test]
  fn matches_wolfram_vertex_convention() {
    // Regression: wolframscript labels the k-jump ring 1..n and the plain
    // cycle n+1..2n (Woxi previously had them swapped), with edges sorted
    assert_eq!(
      interpret("EdgeList[PetersenGraph[5, 2]]").unwrap(),
      "{1 \u{f3d4} 3, 1 \u{f3d4} 4, 1 \u{f3d4} 6, 2 \u{f3d4} 4, 2 \u{f3d4} 5, 2 \u{f3d4} 7, 3 \u{f3d4} 5, 3 \u{f3d4} 8, 4 \u{f3d4} 9, 5 \u{f3d4} 10, 6 \u{f3d4} 7, 6 \u{f3d4} 10, 7 \u{f3d4} 8, 8 \u{f3d4} 9, 9 \u{f3d4} 10}"
    );
    assert_eq!(
      interpret("FindClique[PetersenGraph[5, 2]]").unwrap(),
      "{{1, 3}}"
    );
  }
}

mod subgraph {
  use super::*;

  #[test]
  fn induced_subgraph() {
    assert_eq!(
      interpret(
        "g = Graph[{1, 2, 3, 4, 5}, {1 <-> 2, 1 <-> 3, 2 <-> 3, 3 <-> 4, 4 <-> 5}]; EdgeList[Subgraph[g, {1, 2, 3}]]"
      )
      .unwrap(),
      "{1 \u{f3d4} 2, 1 \u{f3d4} 3, 2 \u{f3d4} 3}"
    );
    assert_eq!(
      interpret("EdgeList[Subgraph[CompleteGraph[5], {2, 3, 5}]]").unwrap(),
      "{2 \u{f3d4} 3, 2 \u{f3d4} 5, 3 \u{f3d4} 5}"
    );
    assert_eq!(
      interpret("EdgeList[Subgraph[PetersenGraph[5, 2], {1, 3, 5, 6}]]")
        .unwrap(),
      "{1 \u{f3d4} 3, 3 \u{f3d4} 5, 1 \u{f3d4} 6}"
    );
  }

  #[test]
  fn keeps_given_vertex_order() {
    assert_eq!(
      interpret(
        "g = CycleGraph[6]; {VertexList[Subgraph[g, {5, 2, 1}]], EdgeList[Subgraph[g, {5, 2, 1}]]}"
      )
      .unwrap(),
      "{{5, 2, 1}, {2 \u{f3d4} 1}}"
    );
    assert_eq!(
      interpret("EdgeList[Subgraph[CycleGraph[6], {4, 3, 2}]]").unwrap(),
      "{4 \u{f3d4} 3, 3 \u{f3d4} 2}"
    );
  }

  #[test]
  fn unknown_vertices_ignored() {
    assert_eq!(
      interpret("Subgraph[CycleGraph[5], {1, 9}]").unwrap(),
      "Graph[<1>, <0>]"
    );
    assert_eq!(
      interpret("Subgraph[CycleGraph[5], {}]").unwrap(),
      "Graph[<0>, <0>]"
    );
  }

  #[test]
  fn single_vertex_spec_and_non_graph() {
    assert_eq!(
      interpret("Subgraph[CycleGraph[5], 3]").unwrap(),
      "Graph[<1>, <0>]"
    );
    assert_eq!(interpret("Subgraph[x, {1}]").unwrap(), "Subgraph[x, {1}]");
  }
}

mod highlight_graph {
  use super::*;

  const G: &str = "Graph[{1 <-> 2, 2 <-> 3, 3 <-> 1}]";

  #[test]
  fn returns_a_graph_with_the_same_parts() {
    // Highlighting styles the picture; it must not change the graph.
    assert_eq!(
      interpret(&format!("HighlightGraph[{G}, {{1}}]")).unwrap(),
      "Graph[<3>, <3>]"
    );
    assert_eq!(
      interpret(&format!("VertexList[HighlightGraph[{G}, {{1, 2}}]]")).unwrap(),
      "{1, 2, 3}"
    );
    assert_eq!(
      interpret(&format!(
        "ToString[EdgeList[HighlightGraph[{G}, {{1 <-> 2}}]], InputForm]"
      ))
      .unwrap(),
      "{UndirectedEdge[1, 2], UndirectedEdge[2, 3], UndirectedEdge[3, 1]}"
    );
  }

  // The highlighted parts are recorded on the graph, so they can be read
  // back with AnnotationValue — with their Style wrappers dropped.
  #[test]
  fn records_the_highlighted_parts_as_an_annotation() {
    assert_eq!(
      interpret(&format!(
        "AnnotationValue[HighlightGraph[{G}, {{2}}], GraphHighlight]"
      ))
      .unwrap(),
      "{2}"
    );
    assert_eq!(
      interpret(&format!(
        "AnnotationValue[HighlightGraph[{G}, \
         {{Style[1, Green], Style[3, Blue]}}], GraphHighlight]"
      ))
      .unwrap(),
      "{1, 3}"
    );
    // A part that is not in the graph is not highlighted, so not recorded.
    assert_eq!(
      interpret(&format!(
        "AnnotationValue[HighlightGraph[{G}, {{9}}], GraphHighlight]"
      ))
      .unwrap(),
      "{}"
    );
    // An edge counts too.
    assert_eq!(
      interpret(&format!(
        "Length[AnnotationValue[HighlightGraph[{G}, 1 <-> 2], GraphHighlight]]"
      ))
      .unwrap(),
      "1"
    );
  }

  #[test]
  fn highlights_vertices_in_red_by_default() {
    let svg = interpret(&format!(
      "ExportString[HighlightGraph[{G}, {{1}}], \"SVG\"]"
    ))
    .unwrap();
    assert_eq!(svg.matches("fill=\"rgb(179,0,0)\"").count(), 1);
    // The other two vertices keep the default blue.
    assert_eq!(svg.matches("fill=\"rgb(128,179,255)\"").count(), 2);
  }

  #[test]
  fn highlights_edges_in_red_by_default() {
    let svg = interpret(&format!(
      "ExportString[HighlightGraph[{G}, {{1 <-> 2}}], \"SVG\"]"
    ))
    .unwrap();
    assert_eq!(svg.matches("stroke=\"rgb(179,0,0)\"").count(), 1);
    assert_eq!(svg.matches("stroke=\"rgb(54,104,179)\"").count(), 2);
  }

  #[test]
  fn a_bare_part_needs_no_list() {
    let svg =
      interpret(&format!("ExportString[HighlightGraph[{G}, 2], \"SVG\"]"))
        .unwrap();
    assert_eq!(svg.matches("fill=\"rgb(179,0,0)\"").count(), 1);
  }

  #[test]
  fn style_wrapper_picks_the_highlight_color() {
    let svg = interpret(&format!(
      "ExportString[HighlightGraph[{G}, {{Style[1, Green], Style[2, Blue]}}], \
       \"SVG\"]"
    ))
    .unwrap();
    assert!(svg.contains("fill=\"rgb(0,255,0)\""));
    assert!(svg.contains("fill=\"rgb(0,0,255)\""));
  }

  #[test]
  fn a_color_function_may_supply_the_style() {
    // The idiom used by Wolfram demonstrations: one Style per vertex, its
    // color read out of a named gradient.
    let svg = interpret(
      "g = Graph[{1 <-> 2, 2 <-> 3}]; \
       ExportString[HighlightGraph[g, \
       Table[Style[VertexList[g][[i]], ColorData[\"DarkRainbow\"][i/3]], \
       {i, VertexCount[g]}]], \"SVG\"]",
    )
    .unwrap();
    // Every vertex gets its own color, so the default blue is gone.
    assert!(!svg.contains("fill=\"rgb(128,179,255)\""));
  }

  #[test]
  fn a_subgraph_highlights_all_of_its_parts() {
    let svg = interpret(&format!(
      "ExportString[HighlightGraph[{G}, Subgraph[{G}, {{1, 2}}]], \"SVG\"]"
    ))
    .unwrap();
    // Vertices 1 and 2 plus the edge between them (the vertices are
    // outlined in the highlight color too).
    assert_eq!(svg.matches("fill=\"rgb(179,0,0)\"").count(), 2);
    assert_eq!(svg.matches("stroke=\"rgb(179,0,0)\"").count(), 3);
  }

  #[test]
  fn parts_not_in_the_graph_are_ignored() {
    let svg = interpret(&format!(
      "ExportString[HighlightGraph[{G}, {{99, 1}}], \"SVG\"]"
    ))
    .unwrap();
    assert_eq!(svg.matches("fill=\"rgb(179,0,0)\"").count(), 1);
  }

  #[test]
  fn trailing_options_reach_the_graph() {
    let svg = interpret(&format!(
      "ExportString[HighlightGraph[{G}, {{1}}, VertexLabels -> \"Name\"], \
       \"SVG\"]"
    ))
    .unwrap();
    assert!(svg.contains(">1</text>"));
  }

  #[test]
  fn the_highlight_wins_over_the_graphs_own_style() {
    let svg = interpret(
      "ExportString[HighlightGraph[Graph[{1 <-> 2, 2 <-> 3}, \
       VertexStyle -> Orange], {2}], \"SVG\"]",
    )
    .unwrap();
    assert_eq!(svg.matches("fill=\"rgb(179,0,0)\"").count(), 1);
    // The un-highlighted vertices keep the graph's own orange.
    assert_eq!(svg.matches("fill=\"rgb(255,128,0)\"").count(), 2);
  }

  #[test]
  fn non_graph_first_argument_stays_unevaluated() {
    assert_eq!(
      interpret("HighlightGraph[x, {1}]").unwrap(),
      "HighlightGraph[x, {1}]"
    );
  }
}

mod graph_style_rules {
  use super::*;

  #[test]
  fn vertex_style_accepts_per_vertex_rules() {
    let svg = interpret(
      "ExportString[Graph[{1 <-> 2, 2 <-> 3}, \
       VertexStyle -> {1 -> Red, 3 -> Green}], \"SVG\"]",
    )
    .unwrap();
    assert!(svg.contains("fill=\"rgb(255,0,0)\""));
    assert!(svg.contains("fill=\"rgb(0,255,0)\""));
    // Vertex 2 is not named by a rule and keeps the default blue.
    assert_eq!(svg.matches("fill=\"rgb(128,179,255)\"").count(), 1);
  }

  #[test]
  fn vertex_style_rules_override_a_default_directive() {
    let svg = interpret(
      "ExportString[Graph[{1 <-> 2, 2 <-> 3}, \
       VertexStyle -> {Yellow, 1 -> Red}], \"SVG\"]",
    )
    .unwrap();
    assert_eq!(svg.matches("fill=\"rgb(255,0,0)\"").count(), 1);
    assert_eq!(svg.matches("fill=\"rgb(255,255,0)\"").count(), 2);
  }

  #[test]
  fn edge_style_accepts_per_edge_rules() {
    let svg = interpret(
      "ExportString[Graph[{1 <-> 2, 2 <-> 3}, \
       EdgeStyle -> {1 <-> 2 -> Red}], \"SVG\"]",
    )
    .unwrap();
    assert_eq!(svg.matches("stroke=\"rgb(255,0,0)\"").count(), 1);
    assert_eq!(svg.matches("stroke=\"rgb(54,104,179)\"").count(), 1);
  }

  #[test]
  fn an_undirected_style_rule_matches_either_orientation() {
    let svg = interpret(
      "ExportString[Graph[{1 <-> 2, 2 <-> 3}, \
       EdgeStyle -> {2 <-> 1 -> Red}], \"SVG\"]",
    )
    .unwrap();
    assert_eq!(svg.matches("stroke=\"rgb(255,0,0)\"").count(), 1);
  }

  #[test]
  fn a_plain_directive_still_styles_every_part() {
    let svg = interpret(
      "ExportString[Graph[{1 <-> 2, 2 <-> 3}, VertexStyle -> Green], \"SVG\"]",
    )
    .unwrap();
    assert_eq!(svg.matches("fill=\"rgb(0,255,0)\"").count(), 3);
  }
}

mod line_graph {
  use super::*;

  #[test]
  fn line_graph_of_generators() {
    // Vertices index the edges in EdgeList order
    assert_eq!(
      interpret(
        "{VertexList[LineGraph[CycleGraph[4]]], EdgeList[LineGraph[CycleGraph[4]]]}"
      )
      .unwrap(),
      "{{1, 2, 3, 4}, {1 \u{f3d4} 2, 1 \u{f3d4} 3, 2 \u{f3d4} 4, 3 \u{f3d4} 4}}"
    );
    assert_eq!(
      interpret("EdgeList[LineGraph[CycleGraph[5]]]").unwrap(),
      "{1 \u{f3d4} 2, 1 \u{f3d4} 3, 2 \u{f3d4} 5, 3 \u{f3d4} 4, 4 \u{f3d4} 5}"
    );
    // The line graph of a star is a complete graph
    assert_eq!(
      interpret("EdgeList[LineGraph[StarGraph[5]]]").unwrap(),
      "{1 \u{f3d4} 2, 1 \u{f3d4} 3, 1 \u{f3d4} 4, 2 \u{f3d4} 3, 2 \u{f3d4} 4, 3 \u{f3d4} 4}"
    );
  }

  #[test]
  fn line_graph_of_complete_graph() {
    assert_eq!(
      interpret("LineGraph[CompleteGraph[4]]").unwrap(),
      "Graph[<6>, <12>]"
    );
  }

  #[test]
  fn edgeless_and_non_graph() {
    assert_eq!(
      interpret("LineGraph[Graph[{1, 2}, {}]]").unwrap(),
      "Graph[<0>, <0>]"
    );
    assert_eq!(interpret("LineGraph[x]").unwrap(), "LineGraph[x]");
  }
}

mod cycle_graph_edge_order {
  use super::*;

  #[test]
  fn edges_are_sorted() {
    // Regression: the wrap-around edge previously appeared last as n <-> 1
    assert_eq!(
      interpret("EdgeList[CycleGraph[4]]").unwrap(),
      "{1 \u{f3d4} 2, 1 \u{f3d4} 4, 2 \u{f3d4} 3, 3 \u{f3d4} 4}"
    );
    assert_eq!(
      interpret("EdgeList[CycleGraph[6]]").unwrap(),
      "{1 \u{f3d4} 2, 1 \u{f3d4} 6, 2 \u{f3d4} 3, 3 \u{f3d4} 4, 4 \u{f3d4} 5, 5 \u{f3d4} 6}"
    );
  }

  #[test]
  fn degenerate_cycles_are_literal() {
    // wolframscript: CycleGraph[1] has a self-loop, CycleGraph[2] a
    // doubled edge
    assert_eq!(
      interpret("EdgeList[CycleGraph[1]]").unwrap(),
      "{1 \u{f3d4} 1}"
    );
    assert_eq!(
      interpret("EdgeList[CycleGraph[2]]").unwrap(),
      "{1 \u{f3d4} 2, 1 \u{f3d4} 2}"
    );
  }
}

mod neighborhood_graph {
  use super::*;

  #[test]
  fn center_and_neighbors() {
    assert_eq!(
      interpret(
        "{VertexList[NeighborhoodGraph[CycleGraph[6], 1]], EdgeList[NeighborhoodGraph[CycleGraph[6], 1]]}"
      )
      .unwrap(),
      "{{1, 2, 6}, {1 \u{f3d4} 2, 1 \u{f3d4} 6}}"
    );
    assert_eq!(
      interpret(
        "{VertexList[NeighborhoodGraph[PetersenGraph[5, 2], 1]], EdgeList[NeighborhoodGraph[PetersenGraph[5, 2], 1]]}"
      )
      .unwrap(),
      "{{1, 3, 4, 6}, {1 \u{f3d4} 3, 1 \u{f3d4} 4, 1 \u{f3d4} 6}}"
    );
  }

  #[test]
  fn center_incident_edges_come_first() {
    // Center 3 of K4: incident edges first with the center endpoint
    // first, then the remaining edges in canonical order
    assert_eq!(
      interpret("EdgeList[NeighborhoodGraph[CompleteGraph[4], 3]]").unwrap(),
      "{3 \u{f3d4} 1, 3 \u{f3d4} 2, 3 \u{f3d4} 4, 1 \u{f3d4} 2, 1 \u{f3d4} 4, 2 \u{f3d4} 4}"
    );
    assert_eq!(
      interpret("EdgeList[NeighborhoodGraph[WheelGraph[6], 1]]").unwrap(),
      "{1 \u{f3d4} 2, 1 \u{f3d4} 3, 1 \u{f3d4} 4, 1 \u{f3d4} 5, 1 \u{f3d4} 6, 2 \u{f3d4} 3, 2 \u{f3d4} 6, 3 \u{f3d4} 4, 4 \u{f3d4} 5, 5 \u{f3d4} 6}"
    );
  }

  #[test]
  fn multiple_centers() {
    assert_eq!(
      interpret(
        "g = CycleGraph[8]; {VertexList[NeighborhoodGraph[g, {1, 4}]], EdgeList[NeighborhoodGraph[g, {1, 4}]]}"
      )
      .unwrap(),
      "{{1, 4, 2, 8, 3, 5}, {1 \u{f3d4} 2, 1 \u{f3d4} 8, 4 \u{f3d4} 3, 4 \u{f3d4} 5, 2 \u{f3d4} 3}}"
    );
  }

  #[test]
  fn radius_parameter() {
    assert_eq!(
      interpret(
        "{VertexList[NeighborhoodGraph[CycleGraph[8], 1, 2]], EdgeList[NeighborhoodGraph[CycleGraph[8], 1, 2]]}"
      )
      .unwrap(),
      "{{1, 2, 3, 7, 8}, {1 \u{f3d4} 2, 1 \u{f3d4} 8, 2 \u{f3d4} 3, 7 \u{f3d4} 8}}"
    );
    // Radius 0 keeps only the center
    assert_eq!(
      interpret("VertexList[NeighborhoodGraph[CycleGraph[5], 2, 0]]").unwrap(),
      "{2}"
    );
  }

  #[test]
  fn unknown_center_and_non_graph() {
    assert_eq!(
      interpret("NeighborhoodGraph[CycleGraph[5], 9]").unwrap(),
      "Graph[<0>, <0>]"
    );
    assert_eq!(
      interpret("NeighborhoodGraph[x, 1]").unwrap(),
      "NeighborhoodGraph[x, 1]"
    );
  }
}

mod graph_predicates {
  use super::*;

  #[test]
  fn hamiltonian_graph_q() {
    assert_eq!(
      interpret("HamiltonianGraphQ[CycleGraph[5]]").unwrap(),
      "True"
    );
    assert_eq!(
      interpret("HamiltonianGraphQ[CompleteGraph[4]]").unwrap(),
      "True"
    );
    assert_eq!(
      interpret("HamiltonianGraphQ[PathGraph[Range[4]]]").unwrap(),
      "False"
    );
    // The Petersen graph is famously non-Hamiltonian
    assert_eq!(
      interpret("HamiltonianGraphQ[PetersenGraph[5, 2]]").unwrap(),
      "False"
    );
    assert_eq!(
      interpret("HamiltonianGraphQ[StarGraph[4]]").unwrap(),
      "False"
    );
    assert_eq!(
      interpret("HamiltonianGraphQ[WheelGraph[7]]").unwrap(),
      "True"
    );
    assert_eq!(
      interpret("HamiltonianGraphQ[GridGraph[{3, 3}]]").unwrap(),
      "False"
    );
  }

  #[test]
  fn hamiltonian_degenerate_cases() {
    // wolframscript: K1 and the doubled-edge 2-cycle are Hamiltonian,
    // the null graph and a simple K2 are not
    assert_eq!(
      interpret("HamiltonianGraphQ[Graph[{1}, {}]]").unwrap(),
      "True"
    );
    assert_eq!(
      interpret("HamiltonianGraphQ[CycleGraph[1]]").unwrap(),
      "True"
    );
    assert_eq!(
      interpret("HamiltonianGraphQ[CycleGraph[2]]").unwrap(),
      "True"
    );
    assert_eq!(
      interpret("HamiltonianGraphQ[Graph[{}, {}]]").unwrap(),
      "False"
    );
    assert_eq!(
      interpret("HamiltonianGraphQ[Graph[{1, 2}, {1 <-> 2}]]").unwrap(),
      "False"
    );
    assert_eq!(interpret("HamiltonianGraphQ[x]").unwrap(), "False");
  }

  #[test]
  fn find_hamiltonian_cycle() {
    // The single-argument form returns a length-1 list holding one Hamiltonian
    // cycle, chosen by a lexicographic greedy DFS from the first vertex.
    // wolframscript: FindHamiltonianCycle[CompleteGraph[4]]
    //   -> {{1 <-> 2, 2 <-> 3, 3 <-> 4, 4 <-> 1}}
    assert_eq!(
      interpret("FindHamiltonianCycle[CompleteGraph[4]]").unwrap(),
      "{{1 \u{f3d4} 2, 2 \u{f3d4} 3, 3 \u{f3d4} 4, 4 \u{f3d4} 1}}"
    );
    assert_eq!(
      interpret("FindHamiltonianCycle[CycleGraph[5]]").unwrap(),
      "{{1 \u{f3d4} 2, 2 \u{f3d4} 3, 3 \u{f3d4} 4, 4 \u{f3d4} 5, 5 \u{f3d4} 1}}"
    );
    assert_eq!(
      interpret("FindHamiltonianCycle[WheelGraph[5]]").unwrap(),
      "{{1 \u{f3d4} 2, 2 \u{f3d4} 3, 3 \u{f3d4} 4, 4 \u{f3d4} 5, 5 \u{f3d4} 1}}"
    );
    // Edges are reported in traversal order (note the 6 <-> 5, 5 <-> 3 chain).
    assert_eq!(
      interpret("FindHamiltonianCycle[GridGraph[{2, 3}]]").unwrap(),
      "{{1 \u{f3d4} 2, 2 \u{f3d4} 4, 4 \u{f3d4} 6, 6 \u{f3d4} 5, \
       5 \u{f3d4} 3, 3 \u{f3d4} 1}}"
    );
  }

  #[test]
  fn find_hamiltonian_cycle_count() {
    // FindHamiltonianCycle[g, k | All]: up to k distinct cycles, an
    // undirected cycle and its reversal counted once. wolframscript lists
    // them in another order (see conformance_gaps.md), so compare sets.
    assert_eq!(
      interpret("FindHamiltonianCycle[CompleteGraph[4], 1]").unwrap(),
      "{{1 \u{f3d4} 2, 2 \u{f3d4} 3, 3 \u{f3d4} 4, 4 \u{f3d4} 1}}"
    );
    assert_eq!(
      interpret(
        "Sort[FindHamiltonianCycle[Graph[{1 <-> 2, 2 <-> 3, 3 <-> 4, 4 <-> 1, 1 <-> 3, 2 <-> 4}], All]]"
      )
      .unwrap(),
      "{{1 \u{f3d4} 2, 2 \u{f3d4} 3, 3 \u{f3d4} 4, 4 \u{f3d4} 1}, \
       {1 \u{f3d4} 2, 2 \u{f3d4} 4, 4 \u{f3d4} 3, 3 \u{f3d4} 1}, \
       {1 \u{f3d4} 3, 3 \u{f3d4} 2, 2 \u{f3d4} 4, 4 \u{f3d4} 1}}"
    );
    assert_eq!(
      interpret(
        "Length /@ {FindHamiltonianCycle[CompleteGraph[5], All], \
         FindHamiltonianCycle[CompleteGraph[6], All], \
         FindHamiltonianCycle[CompleteGraph[6], 7], \
         FindHamiltonianCycle[GridGraph[{4, 4}], Infinity], \
         FindHamiltonianCycle[PathGraph[{1, 2, 3}], All]}"
      )
      .unwrap(),
      "{12, 60, 7, 6, 0}"
    );
    // Directed cycles are distinct in each direction.
    assert_eq!(
      interpret(
        "FindHamiltonianCycle[Graph[{1 -> 2, 2 -> 3, 3 -> 1, 1 -> 3, 3 -> 2, 2 -> 1}], All]"
      )
      .unwrap(),
      "{{1 \u{f3d5} 2, 2 \u{f3d5} 3, 3 \u{f3d5} 1}, \
       {1 \u{f3d5} 3, 3 \u{f3d5} 2, 2 \u{f3d5} 1}}"
    );
    assert_eq!(
      interpret("FindHamiltonianCycle[CompleteGraph[4], 0]").unwrap(),
      "FindHamiltonianCycle[Graph[<4>, <6>], 0]"
    );
  }

  #[test]
  fn find_hamiltonian_cycle_large_polyhedra() {
    // Dead-end branches are pruned, so graphs with dozens of vertices finish
    // quickly. Every result must visit each vertex exactly once.
    for name in [
      "TruncatedIcosahedron",
      "SnubDodecahedron",
      "GreatRhombicosidodecahedron",
    ] {
      assert_eq!(
        interpret(&format!(
          "Needs[\"GraphUtilities`\"]; \
           With[{{e = PolyhedronData[\"{name}\", \"EdgeIndices\"]}}, \
           With[{{c = First[GraphUtilities`HamiltonianCycles[Rule @@@ e]]}}, \
           {{Sort[c] === Range[Max[e]], \
           And @@ (MemberQ[e, {{#1, #2}} | {{#2, #1}}] & @@@ \
             Partition[Append[c, First[c]], 2, 1])}}]]"
        ))
        .unwrap(),
        "{True, True}"
      );
    }
  }

  #[test]
  fn find_hamiltonian_cycle_none() {
    // A path graph has no Hamiltonian cycle: wolframscript returns {}.
    assert_eq!(
      interpret("FindHamiltonianCycle[Graph[{1 <-> 2, 2 <-> 3}]]").unwrap(),
      "{}"
    );
    assert_eq!(
      interpret("FindHamiltonianCycle[PathGraph[Range[4]]]").unwrap(),
      "{}"
    );
    assert_eq!(
      interpret("FindHamiltonianCycle[PetersenGraph[5, 2]]").unwrap(),
      "{}"
    );
  }

  #[test]
  fn find_hamiltonian_cycle_directed() {
    // A directed cycle reports DirectedEdge (\u{f3d5}) edges.
    assert_eq!(
      interpret("FindHamiltonianCycle[Graph[{1 -> 2, 2 -> 3, 3 -> 1}]]")
        .unwrap(),
      "{{1 \u{f3d5} 2, 2 \u{f3d5} 3, 3 \u{f3d5} 1}}"
    );
  }

  // FindEulerianCycle: Hierholzer from the first vertex, taking the
  // highest-ranked available neighbor (reproduces wolframscript's cycle).
  #[test]
  fn find_eulerian_cycle() {
    assert_eq!(
      interpret("FindEulerianCycle[CycleGraph[4]]").unwrap(),
      "{{1 \u{f3d4} 4, 4 \u{f3d4} 3, 3 \u{f3d4} 2, 2 \u{f3d4} 1}}"
    );
    assert_eq!(
      interpret("FindEulerianCycle[CompleteGraph[3]]").unwrap(),
      "{{1 \u{f3d4} 3, 3 \u{f3d4} 2, 2 \u{f3d4} 1}}"
    );
    // Every vertex of K5 has even degree, so it is Eulerian; the walk revisits
    // vertices and is spliced by Hierholzer's algorithm.
    assert_eq!(
      interpret("FindEulerianCycle[CompleteGraph[5]]").unwrap(),
      "{{1 \u{f3d4} 5, 5 \u{f3d4} 4, 4 \u{f3d4} 3, 3 \u{f3d4} 5, \
       5 \u{f3d4} 2, 2 \u{f3d4} 4, 4 \u{f3d4} 1, 1 \u{f3d4} 3, \
       3 \u{f3d4} 2, 2 \u{f3d4} 1}}"
    );
    // Two triangles sharing a vertex: the walk stitches the two loops.
    assert_eq!(
      interpret(
        "FindEulerianCycle[Graph[{1 <-> 2, 2 <-> 3, 1 <-> 3, \
         1 <-> 4, 4 <-> 5, 1 <-> 5}]]"
      )
      .unwrap(),
      "{{1 \u{f3d4} 5, 5 \u{f3d4} 4, 4 \u{f3d4} 1, 1 \u{f3d4} 3, \
       3 \u{f3d4} 2, 2 \u{f3d4} 1}}"
    );
  }

  // FindEulerianCycle[g, k | All]: up to k distinct cycles from the first
  // vertex, starting with the single-cycle result.
  #[test]
  fn find_eulerian_cycle_multiple() {
    // A doubled star: every ordering of the three leaves is a cycle.
    let star = "Graph[{1 -> 2, 2 -> 1, 1 -> 3, 3 -> 1, 1 -> 4, 4 -> 1}]";
    assert_eq!(
      interpret(&format!("Length[FindEulerianCycle[{star}, All]]")).unwrap(),
      "6"
    );
    assert_eq!(
      interpret(&format!("Length[FindEulerianCycle[{star}, 4]]")).unwrap(),
      "4"
    );
    assert_eq!(
      interpret(&format!(
        "First[FindEulerianCycle[{star}, 3]] === \
         First[FindEulerianCycle[{star}]]"
      ))
      .unwrap(),
      "True"
    );
    assert_eq!(
      interpret(&format!("Length[Union[FindEulerianCycle[{star}, All]]]"))
        .unwrap(),
      "6"
    );
    // A triangle has two cycles from vertex 1 (one per direction), so a
    // larger k returns just those two.
    assert_eq!(
      interpret("FindEulerianCycle[CompleteGraph[3], 5]").unwrap(),
      "{{1 \u{f3d4} 3, 3 \u{f3d4} 2, 2 \u{f3d4} 1}, \
       {1 \u{f3d4} 2, 2 \u{f3d4} 3, 3 \u{f3d4} 1}}"
    );
    // A doubled path has a single cycle.
    assert_eq!(
      interpret(
        "FindEulerianCycle[Graph[{1 -> 2, 2 -> 1, 2 -> 3, 3 -> 2}], 3]"
      )
      .unwrap(),
      "{{1 \u{f3d5} 2, 2 \u{f3d5} 3, 3 \u{f3d5} 2, 2 \u{f3d5} 1}}"
    );
    assert_eq!(
      interpret("FindEulerianCycle[PathGraph[{1, 2, 3}], 2]").unwrap(),
      "{}"
    );
    assert_eq!(
      interpret("Head[FindEulerianCycle[CycleGraph[4], 0]]").unwrap(),
      "FindEulerianCycle"
    );
  }

  #[test]
  fn find_eulerian_cycle_none() {
    // Odd-degree endpoints → no Eulerian cycle.
    assert_eq!(
      interpret("FindEulerianCycle[PathGraph[{1, 2, 3}]]").unwrap(),
      "{}"
    );
    assert_eq!(
      interpret("FindEulerianCycle[Graph[{1 <-> 2, 2 <-> 3}]]").unwrap(),
      "{}"
    );
  }

  // FindPostmanTour: an Eulerian graph's tour is exactly its Eulerian cycle.
  #[test]
  fn find_postman_tour_eulerian() {
    assert_eq!(
      interpret("FindPostmanTour[CycleGraph[4]]").unwrap(),
      "{{1 \u{f3d4} 4, 4 \u{f3d4} 3, 3 \u{f3d4} 2, 2 \u{f3d4} 1}}"
    );
    assert_eq!(
      interpret("FindPostmanTour[CompleteGraph[5]]").unwrap(),
      "{{1 \u{f3d4} 5, 5 \u{f3d4} 4, 4 \u{f3d4} 3, 3 \u{f3d4} 5, \
       5 \u{f3d4} 2, 2 \u{f3d4} 4, 4 \u{f3d4} 1, 1 \u{f3d4} 3, \
       3 \u{f3d4} 2, 2 \u{f3d4} 1}}"
    );
  }

  // A non-Eulerian graph duplicates a minimum-weight pairing of the
  // odd-degree vertices, then traces the tour over the augmented multigraph.
  #[test]
  fn find_postman_tour_non_eulerian() {
    // Two odd endpoints: the whole path is retraced.
    assert_eq!(
      interpret("FindPostmanTour[PathGraph[{1, 2, 3}]]").unwrap(),
      "{{1 \u{f3d4} 2, 2 \u{f3d4} 3, 3 \u{f3d4} 2, 2 \u{f3d4} 1}}"
    );
    // Four odd vertices in K4: the pairing {1,2},{3,4} duplicates edges 1-2
    // and 3-4.
    assert_eq!(
      interpret("FindPostmanTour[CompleteGraph[4]]").unwrap(),
      "{{1 \u{f3d4} 4, 4 \u{f3d4} 3, 3 \u{f3d4} 4, 4 \u{f3d4} 2, \
       2 \u{f3d4} 3, 3 \u{f3d4} 1, 1 \u{f3d4} 2, 2 \u{f3d4} 1}}"
    );
    assert_eq!(
      interpret("FindPostmanTour[GridGraph[{2, 2}]]").unwrap(),
      "{{1 \u{f3d4} 3, 3 \u{f3d4} 4, 4 \u{f3d4} 2, 2 \u{f3d4} 1}}"
    );
  }

  #[test]
  fn bipartite_graph_q() {
    assert_eq!(interpret("BipartiteGraphQ[CycleGraph[4]]").unwrap(), "True");
    assert_eq!(
      interpret("BipartiteGraphQ[CycleGraph[5]]").unwrap(),
      "False"
    );
    assert_eq!(interpret("BipartiteGraphQ[StarGraph[5]]").unwrap(), "True");
    assert_eq!(
      interpret("BipartiteGraphQ[PetersenGraph[5, 2]]").unwrap(),
      "False"
    );
    assert_eq!(
      interpret("BipartiteGraphQ[GridGraph[{3, 3}]]").unwrap(),
      "True"
    );
    assert_eq!(interpret("BipartiteGraphQ[Graph[{}, {}]]").unwrap(), "True");
    assert_eq!(interpret("BipartiteGraphQ[x]").unwrap(), "False");
  }

  #[test]
  fn complete_graph_q() {
    assert_eq!(
      interpret("CompleteGraphQ[CompleteGraph[4]]").unwrap(),
      "True"
    );
    // K3 is a triangle
    assert_eq!(interpret("CompleteGraphQ[CycleGraph[3]]").unwrap(), "True");
    assert_eq!(interpret("CompleteGraphQ[CycleGraph[4]]").unwrap(), "False");
    assert_eq!(interpret("CompleteGraphQ[Graph[{1}, {}]]").unwrap(), "True");
    assert_eq!(interpret("CompleteGraphQ[Graph[{}, {}]]").unwrap(), "True");
    // A doubled edge disqualifies completeness
    assert_eq!(
      interpret("CompleteGraphQ[Graph[{1, 2}, {1 <-> 2, 1 <-> 2}]]").unwrap(),
      "False"
    );
    assert_eq!(interpret("CompleteGraphQ[x]").unwrap(), "False");
  }

  #[test]
  fn loop_free_and_simple_q() {
    assert_eq!(interpret("LoopFreeGraphQ[CycleGraph[5]]").unwrap(), "True");
    assert_eq!(
      interpret("LoopFreeGraphQ[Graph[{1, 2}, {1 <-> 1, 1 <-> 2}]]").unwrap(),
      "False"
    );
    // Multi-edges are loop-free but not simple
    assert_eq!(interpret("LoopFreeGraphQ[CycleGraph[2]]").unwrap(), "True");
    assert_eq!(interpret("SimpleGraphQ[CycleGraph[2]]").unwrap(), "False");
    assert_eq!(interpret("SimpleGraphQ[CycleGraph[1]]").unwrap(), "False");
    assert_eq!(interpret("SimpleGraphQ[CycleGraph[5]]").unwrap(), "True");
    assert_eq!(
      interpret("SimpleGraphQ[Graph[{1, 2}, {1 <-> 2, 1 <-> 2}]]").unwrap(),
      "False"
    );
    assert_eq!(interpret("LoopFreeGraphQ[x]").unwrap(), "False");
    assert_eq!(interpret("SimpleGraphQ[x]").unwrap(), "False");
  }

  #[test]
  fn path_graph_q() {
    assert_eq!(
      interpret("PathGraphQ[PathGraph[Range[4]]]").unwrap(),
      "True"
    );
    // wolframscript counts cycles as path graphs (all degrees <= 2)
    assert_eq!(interpret("PathGraphQ[CycleGraph[4]]").unwrap(), "True");
    assert_eq!(interpret("PathGraphQ[Graph[{1}, {}]]").unwrap(), "True");
    assert_eq!(
      interpret("PathGraphQ[Graph[{1, 2, 3}, {1 <-> 2}]]").unwrap(),
      "False"
    );
    assert_eq!(interpret("PathGraphQ[StarGraph[4]]").unwrap(), "False");
    assert_eq!(interpret("PathGraphQ[Graph[{}, {}]]").unwrap(), "False");
    // Multi-edges disqualify
    assert_eq!(interpret("PathGraphQ[CycleGraph[2]]").unwrap(), "False");
    assert_eq!(
      interpret("PathGraphQ[Graph[{3, 1, 2}, {3 <-> 1, 1 <-> 2}]]").unwrap(),
      "True"
    );
    assert_eq!(interpret("PathGraphQ[x]").unwrap(), "False");
  }

  #[test]
  fn empty_graph_q() {
    assert_eq!(interpret("EmptyGraphQ[Graph[{1, 2}, {}]]").unwrap(), "True");
    assert_eq!(interpret("EmptyGraphQ[Graph[{}, {}]]").unwrap(), "True");
    assert_eq!(interpret("EmptyGraphQ[CycleGraph[3]]").unwrap(), "False");
    assert_eq!(interpret("EmptyGraphQ[x]").unwrap(), "False");
  }

  #[test]
  fn mixed_graph_q() {
    // Both a directed and an undirected edge → mixed.
    assert_eq!(
      interpret("MixedGraphQ[Graph[{1 -> 2, 2 <-> 3}]]").unwrap(),
      "True"
    );
    // All-directed or all-undirected graphs are not mixed.
    assert_eq!(
      interpret("MixedGraphQ[Graph[{1 -> 2, 2 -> 3}]]").unwrap(),
      "False"
    );
    assert_eq!(interpret("MixedGraphQ[CycleGraph[4]]").unwrap(), "False");
    assert_eq!(interpret("MixedGraphQ[x]").unwrap(), "False");
  }

  #[test]
  fn multigraph_q() {
    // Parallel directed edges.
    assert_eq!(
      interpret("MultigraphQ[Graph[{1 -> 2, 1 -> 2}]]").unwrap(),
      "True"
    );
    // Parallel undirected edges (CycleGraph[2] is a doubled edge).
    assert_eq!(
      interpret("MultigraphQ[Graph[{1, 2}, {1 <-> 2, 1 <-> 2}]]").unwrap(),
      "True"
    );
    assert_eq!(interpret("MultigraphQ[CycleGraph[2]]").unwrap(), "True");
    // Repeated self-loops count as parallel edges.
    assert_eq!(
      interpret("MultigraphQ[Graph[{1 -> 1, 1 -> 1}]]").unwrap(),
      "True"
    );
    // A single self-loop is not a multigraph.
    assert_eq!(interpret("MultigraphQ[Graph[{1 -> 1}]]").unwrap(), "False");
    // Opposite directed edges are distinct, not parallel.
    assert_eq!(
      interpret("MultigraphQ[Graph[{1 -> 2, 2 -> 1}]]").unwrap(),
      "False"
    );
    assert_eq!(interpret("MultigraphQ[CycleGraph[5]]").unwrap(), "False");
    assert_eq!(interpret("MultigraphQ[x]").unwrap(), "False");
  }

  #[test]
  fn weighted_graph_q() {
    // Explicit edge weights make a graph weighted.
    assert_eq!(
      interpret(
        "WeightedGraphQ[Graph[{1 -> 2, 2 -> 3}, EdgeWeight -> {5, 3}]]"
      )
      .unwrap(),
      "True"
    );
    // Vertex weights count too.
    assert_eq!(
      interpret("WeightedGraphQ[Graph[{1 -> 2}, VertexWeight -> {3, 4}]]")
        .unwrap(),
      "True"
    );
    // WeightedAdjacencyGraph carries weights.
    assert_eq!(
      interpret("WeightedGraphQ[WeightedAdjacencyGraph[{{0, 2}, {2, 0}}]]")
        .unwrap(),
      "True"
    );
    // No weights, or EdgeWeight -> Automatic, is unweighted.
    assert_eq!(
      interpret("WeightedGraphQ[Graph[{1 -> 2}]]").unwrap(),
      "False"
    );
    assert_eq!(
      interpret("WeightedGraphQ[Graph[{1 -> 2}, EdgeWeight -> Automatic]]")
        .unwrap(),
      "False"
    );
    assert_eq!(interpret("WeightedGraphQ[CycleGraph[4]]").unwrap(), "False");
    assert_eq!(interpret("WeightedGraphQ[x]").unwrap(), "False");
  }
}

mod planar_graph_q {
  use super::*;

  #[test]
  fn classic_planar_and_nonplanar() {
    assert_eq!(interpret("PlanarGraphQ[CompleteGraph[4]]").unwrap(), "True");
    assert_eq!(
      interpret("PlanarGraphQ[CompleteGraph[5]]").unwrap(),
      "False"
    );
    assert_eq!(
      interpret("PlanarGraphQ[CompleteGraph[6]]").unwrap(),
      "False"
    );
    // K3,3
    assert_eq!(
      interpret(
        "PlanarGraphQ[Graph[{1, 2, 3, 4, 5, 6}, {1 <-> 4, 1 <-> 5, 1 <-> 6, 2 <-> 4, 2 <-> 5, 2 <-> 6, 3 <-> 4, 3 <-> 5, 3 <-> 6}]]"
      )
      .unwrap(),
      "False"
    );
    assert_eq!(
      interpret("PlanarGraphQ[PetersenGraph[5, 2]]").unwrap(),
      "False"
    );
    assert_eq!(
      interpret("PlanarGraphQ[GridGraph[{4, 4}]]").unwrap(),
      "True"
    );
    assert_eq!(interpret("PlanarGraphQ[WheelGraph[8]]").unwrap(), "True");
  }

  #[test]
  fn boundary_cases() {
    // K5 minus one edge is planar
    assert_eq!(
      interpret(
        "PlanarGraphQ[Graph[Range[5], {1 <-> 2, 1 <-> 3, 1 <-> 4, 1 <-> 5, 2 <-> 3, 2 <-> 4, 2 <-> 5, 3 <-> 4, 3 <-> 5}]]"
      )
      .unwrap(),
      "True"
    );
    // The cube graph is planar; adding a crossing chord breaks it
    assert_eq!(
      interpret(
        "PlanarGraphQ[Graph[Range[8], {1 <-> 2, 2 <-> 3, 3 <-> 4, 4 <-> 1, 5 <-> 6, 6 <-> 7, 7 <-> 8, 8 <-> 5, 1 <-> 5, 2 <-> 6, 3 <-> 7, 4 <-> 8}]]"
      )
      .unwrap(),
      "True"
    );
    assert_eq!(
      interpret(
        "PlanarGraphQ[Graph[Range[8], {1 <-> 2, 2 <-> 3, 3 <-> 4, 4 <-> 1, 5 <-> 6, 6 <-> 7, 7 <-> 8, 8 <-> 5, 1 <-> 5, 2 <-> 6, 3 <-> 7, 4 <-> 8, 1 <-> 7}]]"
      )
      .unwrap(),
      "False"
    );
    // Harary graphs: H(4, n) is planar for some n, not others
    assert_eq!(
      interpret("PlanarGraphQ[HararyGraph[4, 7]]").unwrap(),
      "False"
    );
    assert_eq!(
      interpret("PlanarGraphQ[HararyGraph[4, 8]]").unwrap(),
      "True"
    );
    assert_eq!(
      interpret("PlanarGraphQ[HararyGraph[2, 9]]").unwrap(),
      "True"
    );
  }

  #[test]
  fn decomposition_handles_components() {
    // A disconnected graph containing K3,3 plus a path
    assert_eq!(
      interpret(
        "PlanarGraphQ[Graph[Range[9], {1 <-> 4, 1 <-> 5, 1 <-> 6, 2 <-> 4, 2 <-> 5, 2 <-> 6, 3 <-> 4, 3 <-> 5, 3 <-> 6, 7 <-> 8, 8 <-> 9}]]"
      )
      .unwrap(),
      "False"
    );
    assert_eq!(
      interpret("PlanarGraphQ[Graph[{1, 2, 3, 4}, {1 <-> 2, 3 <-> 4}]]")
        .unwrap(),
      "True"
    );
  }

  #[test]
  fn degenerate_graphs_are_planar() {
    assert_eq!(interpret("PlanarGraphQ[Graph[{}, {}]]").unwrap(), "True");
    assert_eq!(interpret("PlanarGraphQ[Graph[{1}, {}]]").unwrap(), "True");
    // Self-loops and doubled edges never affect planarity
    assert_eq!(interpret("PlanarGraphQ[CycleGraph[1]]").unwrap(), "True");
    assert_eq!(interpret("PlanarGraphQ[CycleGraph[2]]").unwrap(), "True");
    assert_eq!(interpret("PlanarGraphQ[x]").unwrap(), "False");
  }
}

mod find_path {
  use super::*;

  #[test]
  fn first_path_of_a_depth_first_search() {
    clear_state();
    // Not the shortest: the first path found trying neighbors in order
    assert_eq!(
      interpret(
        "{FindPath[GridGraph[{3, 3}], 1, 9], FindPath[CompleteGraph[4], 1, 4]}"
      )
      .unwrap(),
      "{{{1, 2, 3, 6, 5, 4, 7, 8, 9}}, {{1, 2, 3, 4}}}"
    );
    assert_eq!(
      interpret(
        "{FindPath[Graph[{1 -> 2, 2 -> 3, 3 -> 1}], 3, 2], FindPath[CycleGraph[4], 1, 1], FindPath[Graph[{1, 2, 3}, {1 <-> 2}], 1, 3]}"
      )
      .unwrap(),
      "{{{3, 1, 2}}, {}, {}}"
    );
  }

  #[test]
  fn all_paths_shortest_first_then_descending() {
    clear_state();
    assert_eq!(
      interpret("FindPath[CompleteGraph[4], 1, 4, Infinity, All]").unwrap(),
      "{{1, 4}, {1, 3, 4}, {1, 2, 4}, {1, 3, 2, 4}, {1, 2, 3, 4}}"
    );
    assert_eq!(
      interpret("FindPath[GridGraph[{3, 3}], 1, 9, {4}, All]").unwrap(),
      "{{1, 4, 7, 8, 9}, {1, 4, 5, 8, 9}, {1, 4, 5, 6, 9}, {1, 2, 5, 8, 9}, {1, 2, 5, 6, 9}, {1, 2, 3, 6, 9}}"
    );
  }

  #[test]
  fn a_limited_count_keeps_the_first_found() {
    clear_state();
    assert_eq!(
      interpret("{FindPath[GridGraph[{3, 3}], 1, 9, 6, 3], FindPath[GridGraph[{3, 3}], 1, 9, {6}, 2]}")
        .unwrap(),
      "{{{1, 2, 3, 6, 9}, {1, 2, 5, 4, 7, 8, 9}, {1, 2, 3, 6, 5, 8, 9}}, {{1, 2, 5, 4, 7, 8, 9}, {1, 2, 3, 6, 5, 8, 9}}}"
    );
  }

  #[test]
  fn unknown_vertex() {
    clear_state();
    let result =
      woxi::interpret_with_stdout("FindPath[CycleGraph[3], 1, z]").unwrap();
    assert_eq!(result.result, "FindPath[Graph[<3>, <3>], 1, z]");
    assert_eq!(
      result.warnings,
      vec![
        "FindPath::inv: The argument z in FindPath[Graph[<3>, <3>], 1, z] is not a valid vertex."
      ]
    );
  }
}

mod graph_embedding_vertex_coordinates {
  use super::*;

  // Explicit coordinates are the embedding, exactly as given
  // (BishopEdgeColoring selects edges by coordinate differences)
  #[test]
  fn given_coordinates_come_back_unchanged() {
    clear_state();
    assert_eq!(
      interpret(
        "{GraphEmbedding[Graph[{1, 2, 3}, {1 <-> 2}, VertexCoordinates -> {{0, 0}, {1, 2}, {3, 1}}]], \
         GraphEmbedding[Graph[{1, 2, 3}, {1 <-> 2}, VertexCoordinates -> {2 -> {5, 5}, 1 -> {0, 1}, 3 -> {1, 1}}]], \
         GraphEmbedding[Graph[{a, b}, {a <-> b}, VertexCoordinates -> {{0.5, 1}, {2, 3/2}}]]}"
      )
      .unwrap(),
      "{{{0, 0}, {1, 2}, {3, 1}}, {{0, 1}, {5, 5}, {1, 1}}, {{0.5, 1}, {2, 3/2}}}"
    );
    assert_eq!(
      interpret(
        "Length[GraphEmbedding[Graph[{1, 2, 3}, {1 <-> 2}, VertexCoordinates -> {2 -> {5, 5}}]]]"
      )
      .unwrap(),
      "3"
    );
  }
}

mod graph_from_integer_pairs {
  use super::*;

  // HatMonotileCoronas builds its adjacency graph from `Subsets` pairs
  #[test]
  fn pairs_of_positive_integers_are_undirected_edges() {
    clear_state();
    assert_eq!(
      interpret(
        "g = Graph[{{1, 2}, {1, 3}, {2, 4}}]; {VertexList[g], EdgeList[g], Normal[GraphDistanceMatrix[g]][[1]]}"
      )
      .unwrap(),
      "{{1, 2, 3, 4}, {1 \u{f3d4} 2, 1 \u{f3d4} 3, 2 \u{f3d4} 4}, {0, 1, 1, 2}}"
    );
    assert_eq!(
      interpret(
        r#"EdgeList /@ {Graph[{1, 2, 3}, {{1, 2}, {2, 3}}], Graph[{{1, 2}, {2, 3}}, VertexLabels -> "Name"], Graph[{{1, 1}}]}"#
      )
      .unwrap(),
      "{{1 \u{f3d4} 2, 2 \u{f3d4} 3}, {1 \u{f3d4} 2, 2 \u{f3d4} 3}, {1 \u{f3d4} 1}}"
    );
  }

  #[test]
  fn other_pairs_are_not_edges() {
    clear_state();
    // Symbols, zero, negatives or a mix with rules make no graph, and a
    // vertex list of pairs stays a list of vertices
    assert_eq!(
      interpret(
        "{EdgeList[Graph[{{a, b}}]], EdgeList[Graph[{{0, 1}}]], EdgeList[Graph[{{1, 2}, 2 -> 3}]], VertexList[Graph[{{1, 2}, {3, 4}}, {}]]}"
      )
      .unwrap(),
      "{EdgeList[Graph[{{a, b}}]], EdgeList[Graph[{{0, 1}}]], EdgeList[Graph[{{1, 2}, 2 -> 3}]], {{1, 2}, {3, 4}}}"
    );
  }
}

mod graph_of_a_graph {
  use super::*;

  #[test]
  fn options_merge_into_the_existing_graph() {
    clear_state();
    assert_eq!(
      interpret(
        r#"g = CycleGraph[4]; h = Graph[g, VertexLabels -> "Name"]; {Head[h], VertexCount[h], EdgeCount[h], Options[h, VertexLabels], h === g}"#
      )
      .unwrap(),
      "{Graph, 4, 4, {VertexLabels -> {Name}}, False}"
    );
    // A repeated option replaces the old value; others are kept
    assert_eq!(
      interpret(
        r#"Options[Graph[Graph[{1 <-> 2}, VertexLabels -> "Name", EdgeStyle -> Red], VertexLabels -> None]]"#
      )
      .unwrap(),
      "{EdgeStyle -> {RGBColor[1, 0, 0]}, GraphLayout -> {Dimension -> 2}, VertexLabels -> {None}}"
    );
    assert_eq!(
      interpret("g = CycleGraph[4]; Graph[g] === g").unwrap(),
      "True"
    );
  }

  // A graph re-made with options records its layout's dimension (with the
  // old layout as "VertexLayout"); DirectedGraph does too, UndirectedGraph
  // and SimpleGraph do not. One value for every vertex is a one-element
  // list.
  #[test]
  fn regraphed_layout_and_listed_values() {
    clear_state();
    assert_eq!(
      interpret(
        "{Options[Graph[Graph[{1 <-> 2}, GraphLayout -> \"SpringEmbedding\"], ImageSize -> 100]], Options[Graph[Graph[{1 -> 2}], ImageSize -> 100]], Options[UndirectedGraph[Graph[{1 -> 2}], VertexSize -> 2]], Options[DirectedGraph[Graph[{1 <-> 2}], VertexSize -> 2]], Options[SimpleGraph[Graph[{1 -> 2}], VertexSize -> 2]], Options[Graph[{1 <-> 2}, VertexStyle -> Red, VertexLabels -> {1 -> \"a\"}]]}"
      )
      .unwrap(),
      "{{GraphLayout -> {Dimension -> 2, VertexLayout -> SpringEmbedding}, ImageSize -> 100}, {GraphLayout -> {Dimension -> 2}, ImageSize -> 100}, {VertexSize -> {2}}, {GraphLayout -> {Dimension -> 2}, VertexSize -> {2}}, {VertexSize -> {2}}, {VertexLabels -> {1 -> a}, VertexStyle -> {RGBColor[1, 0, 0]}}}"
    );
  }
}

mod planar_embedding_layout {
  use super::*;

  // Counts the pairs of edges (without a shared vertex) that properly cross
  // in `GraphEmbedding[g]`, plus whether all points are distinct.
  const CROSSINGS: &str = r#"
    cross[{p1_, p2_}, {q1_, q2_}] := Module[{d = Function[{a, b, c},
        (b[[1]] - a[[1]]) (c[[2]] - a[[2]]) - (b[[2]] - a[[2]]) (c[[1]] - a[[1]])]},
      If[Length[Intersection[{p1, p2}, {q1, q2}]] > 0, False,
        d[p1, p2, q1] d[p1, p2, q2] < -1*^-12 && d[q1, q2, p1] d[q1, q2, p2] < -1*^-12]];
    check[g_] := Module[{c = GraphEmbedding[g], vl = VertexList[g], es},
      es = (c[[Position[vl, #][[1, 1]]]] & /@ {#[[1]], #[[2]]}) & /@ EdgeList[g];
      {Count[Subsets[es, {2}], s_ /; cross @@ s],
       Length[DeleteDuplicates[c]] == Length[c]}];
    planar[g_] := Graph[g, GraphLayout -> "PlanarEmbedding"];
  "#;

  #[test]
  fn polyhedral_and_biconnected_graphs_draw_without_crossings() {
    // A polyhedral graph from the SchlegelDiagrams Demonstration, then
    // graphs that are 3-connected and ones that are only biconnected
    clear_state();
    assert_eq!(
      interpret(&format!(
        r#"{CROSSINGS} check[planar[#]] & /@ {{ImportString["Fxo[g", "Graph6"],
          GraphData["CubicalGraph"], GraphData["OctahedralGraph"], CycleGraph[6],
          GridGraph[{{3, 4}}], CompleteGraph[4], WheelGraph[7]}}"#
      ))
      .unwrap(),
      "{{0, True}, {0, True}, {0, True}, {0, True}, {0, True}, {0, True}, {0, True}}"
    );
  }

  #[test]
  fn method_argument_and_coordinates() {
    clear_state();
    assert_eq!(
      interpret(&format!(
        r#"{CROSSINGS} {{check[GraphData["CubicalGraph"]][[1]] >= 0,
          Length[GraphEmbedding[CycleGraph[5], "PlanarEmbedding"]],
          Max[Abs[Flatten[GraphEmbedding[planar[WheelGraph[6]]]]]] <= 1}}"#
      ))
      .unwrap(),
      "{True, 5, True}"
    );
  }
}

mod graph_metrics {
  use super::*;

  #[test]
  fn global_clustering_coefficient() {
    // Triangle with a pendant: 3 triangles-counted / 5 connected triples
    assert_eq!(
      interpret(
        "GlobalClusteringCoefficient[Graph[{1, 2, 3, 4}, {1 <-> 2, 1 <-> 3, 2 <-> 3, 3 <-> 4}]]"
      )
      .unwrap(),
      "3/5"
    );
    assert_eq!(
      interpret("GlobalClusteringCoefficient[CompleteGraph[5]]").unwrap(),
      "1"
    );
    // Triangle-free graphs give 0
    assert_eq!(
      interpret("GlobalClusteringCoefficient[CycleGraph[5]]").unwrap(),
      "0"
    );
    assert_eq!(
      interpret("GlobalClusteringCoefficient[PetersenGraph[5, 2]]").unwrap(),
      "0"
    );
    assert_eq!(
      interpret("GlobalClusteringCoefficient[WheelGraph[6]]").unwrap(),
      "3/5"
    );
    // No connected triples at all also gives 0
    assert_eq!(
      interpret("GlobalClusteringCoefficient[Graph[{1}, {}]]").unwrap(),
      "0"
    );
  }

  // Directed graphs use the directed transitivity trace(A^3) / sum A^2: a
  // length-2 path i->j->k is closed by an edge k->i (a directed 3-cycle).
  #[test]
  fn global_clustering_coefficient_directed() {
    // Every triple of a directed 3-cycle is closed.
    assert_eq!(
      interpret("GlobalClusteringCoefficient[Graph[{1 -> 2, 2 -> 3, 3 -> 1}]]")
        .unwrap(),
      "1"
    );
    // A transitive triangle has no directed 3-cycle.
    assert_eq!(
      interpret("GlobalClusteringCoefficient[Graph[{1 -> 2, 1 -> 3, 2 -> 3}]]")
        .unwrap(),
      "0"
    );
    // A directed path has no closed triple.
    assert_eq!(
      interpret("GlobalClusteringCoefficient[Graph[{1 -> 2, 2 -> 3, 3 -> 4}]]")
        .unwrap(),
      "0"
    );
    // A mutual pair has no length-2 path with distinct endpoints.
    assert_eq!(
      interpret("GlobalClusteringCoefficient[Graph[{1 -> 2, 2 -> 1}]]")
        .unwrap(),
      "0"
    );
  }

  // MeanDegreeConnectivity[g] gives, for each degree k = 0, 1, 2, ..., the mean
  // average neighbor degree over vertices of degree k.
  #[test]
  fn mean_degree_connectivity_undirected() {
    // Star: leaves (degree 1) see the degree-3 center; the center sees leaves.
    assert_eq!(
      interpret("MeanDegreeConnectivity[StarGraph[4]]").unwrap(),
      "{0, 3, 0, 1}"
    );
    assert_eq!(
      interpret("MeanDegreeConnectivity[PathGraph[{1, 2, 3, 4}]]").unwrap(),
      "{0, 2, 3/2}"
    );
  }

  // Directed graphs use total (in+out) degree; every edge makes its endpoints
  // neighbors regardless of direction.
  #[test]
  fn mean_degree_connectivity_directed() {
    assert_eq!(
      interpret("MeanDegreeConnectivity[Graph[{1 -> 2, 2 -> 3, 3 -> 1}]]")
        .unwrap(),
      "{0, 0, 2}"
    );
    assert_eq!(
      interpret("MeanDegreeConnectivity[Graph[{1 -> 2, 2 -> 3, 3 -> 4}]]")
        .unwrap(),
      "{0, 2, 3/2}"
    );
    assert_eq!(
      interpret(
        "MeanDegreeConnectivity[Graph[{1 -> 2, 2 -> 3, 3 -> 1, 1 -> 3}]]"
      )
      .unwrap(),
      "{0, 0, 3, 8/3}"
    );
    // The complete digraph on three vertices: every vertex has degree 4.
    assert_eq!(
      interpret(
        "MeanDegreeConnectivity[Graph[{1 -> 2, 2 -> 1, 1 -> 3, 2 -> 3, \
         3 -> 1, 3 -> 2}]]"
      )
      .unwrap(),
      "{0, 0, 0, 0, 4}"
    );
  }

  #[test]
  fn mean_clustering_coefficient() {
    // (1 + 1 + 1/3 + 0)/4
    assert_eq!(
      interpret(
        "MeanClusteringCoefficient[Graph[{1, 2, 3, 4}, {1 <-> 2, 1 <-> 3, 2 <-> 3, 3 <-> 4}]]"
      )
      .unwrap(),
      "7/12"
    );
    assert_eq!(
      interpret("MeanClusteringCoefficient[CompleteGraph[5]]").unwrap(),
      "1"
    );
    assert_eq!(
      interpret("MeanClusteringCoefficient[WheelGraph[6]]").unwrap(),
      "23/36"
    );
    assert_eq!(
      interpret("MeanClusteringCoefficient[Graph[{1}, {}]]").unwrap(),
      "0"
    );
  }

  // Directed clustering: a length-2 path in -> v -> out is closed by a back
  // arc out -> in (a directed 3-cycle through v).
  #[test]
  fn clustering_coefficients_directed() {
    // Every vertex of a directed 3-cycle has local clustering 1.
    assert_eq!(
      interpret("LocalClusteringCoefficient[Graph[{1 -> 2, 2 -> 3, 3 -> 1}]]")
        .unwrap(),
      "{1, 1, 1}"
    );
    // A transitive triangle has no directed 3-cycle.
    assert_eq!(
      interpret("LocalClusteringCoefficient[Graph[{1 -> 2, 1 -> 3, 2 -> 3}]]")
        .unwrap(),
      "{0, 0, 0}"
    );
    // Mixed local values.
    assert_eq!(
      interpret(
        "LocalClusteringCoefficient[Graph[{1 -> 2, 2 -> 3, 3 -> 1, 1 -> 4, \
         4 -> 2}]]"
      )
      .unwrap(),
      "{1/2, 1/2, 1, 0}"
    );
    // MeanClusteringCoefficient is the mean of the local coefficients.
    assert_eq!(
      interpret(
        "MeanClusteringCoefficient[Graph[{1 -> 2, 2 -> 3, 3 -> 1, 1 -> 4, \
         4 -> 2}]]"
      )
      .unwrap(),
      "1/2"
    );
    assert_eq!(
      interpret("MeanClusteringCoefficient[Graph[{1 -> 2, 2 -> 3, 3 -> 4}]]")
        .unwrap(),
      "0"
    );
  }

  #[test]
  fn graph_density() {
    assert_eq!(
      interpret(
        "GraphDensity[Graph[{1, 2, 3, 4}, {1 <-> 2, 1 <-> 3, 2 <-> 3, 3 <-> 4}]]"
      )
      .unwrap(),
      "2/3"
    );
    assert_eq!(interpret("GraphDensity[CompleteGraph[5]]").unwrap(), "1");
    assert_eq!(interpret("GraphDensity[CycleGraph[5]]").unwrap(), "1/2");
    assert_eq!(interpret("GraphDensity[StarGraph[7]]").unwrap(), "2/7");
    assert_eq!(interpret("GraphDensity[Graph[{1, 2}, {}]]").unwrap(), "0");
    // Doubled edges count once
    assert_eq!(interpret("GraphDensity[CycleGraph[2]]").unwrap(), "1");
    // The single-vertex formula degenerates: stays unevaluated
    assert_eq!(
      interpret("GraphDensity[Graph[{1}, {}]]").unwrap(),
      "GraphDensity[Graph[<1>, <0>]]"
    );
    assert_eq!(interpret("GraphDensity[x]").unwrap(), "GraphDensity[x]");
  }

  // Directed graphs use n(n-1) possible ordered edges (self-loops excluded).
  #[test]
  fn graph_density_directed() {
    assert_eq!(
      interpret("GraphDensity[Graph[{1 -> 2, 2 -> 3, 3 -> 4}]]").unwrap(),
      "1/4"
    );
    // The complete digraph on three vertices has density 1.
    assert_eq!(
      interpret(
        "GraphDensity[Graph[{1 -> 2, 2 -> 1, 1 -> 3, 2 -> 3, 3 -> 1, 3 -> 2}]]"
      )
      .unwrap(),
      "1"
    );
    // A directed cycle.
    assert_eq!(
      interpret("GraphDensity[Graph[{1 -> 2, 2 -> 3, 3 -> 4, 4 -> 1}]]")
        .unwrap(),
      "1/3"
    );
    // Self-loops do not count.
    assert_eq!(
      interpret("GraphDensity[Graph[{1 -> 1, 1 -> 2}]]").unwrap(),
      "1/2"
    );
  }

  #[test]
  fn mean_graph_distance() {
    assert_eq!(
      interpret(
        "MeanGraphDistance[Graph[{1, 2, 3, 4}, {1 <-> 2, 1 <-> 3, 2 <-> 3, 3 <-> 4}]]"
      )
      .unwrap(),
      "4/3"
    );
    assert_eq!(
      interpret("MeanGraphDistance[CompleteGraph[5]]").unwrap(),
      "1"
    );
    assert_eq!(
      interpret("MeanGraphDistance[CycleGraph[5]]").unwrap(),
      "3/2"
    );
    assert_eq!(
      interpret("MeanGraphDistance[PetersenGraph[5, 2]]").unwrap(),
      "5/3"
    );
    assert_eq!(
      interpret("MeanGraphDistance[GridGraph[{3, 3}]]").unwrap(),
      "2"
    );
    assert_eq!(
      interpret("MeanGraphDistance[PathGraph[Range[6]]]").unwrap(),
      "7/3"
    );
    // Disconnected graphs give Infinity
    assert_eq!(
      interpret("MeanGraphDistance[Graph[{1, 2, 3, 4}, {1 <-> 2, 3 <-> 4}]]")
        .unwrap(),
      "Infinity"
    );
    assert_eq!(
      interpret("MeanGraphDistance[Graph[{1}, {}]]").unwrap(),
      "MeanGraphDistance[Graph[<1>, <0>]]"
    );
  }

  // Directed graphs use directed distances over ordered pairs; a non-strongly
  // connected digraph has some unreachable pair and gives Infinity.
  #[test]
  fn mean_graph_distance_directed() {
    assert_eq!(
      interpret("MeanGraphDistance[Graph[{1 -> 2, 2 -> 3, 3 -> 1}]]").unwrap(),
      "3/2"
    );
    assert_eq!(
      interpret("MeanGraphDistance[Graph[{1 -> 2, 2 -> 3, 3 -> 4, 4 -> 1}]]")
        .unwrap(),
      "2"
    );
    assert_eq!(
      interpret("MeanGraphDistance[Graph[{1 -> 2, 2 -> 1, 2 -> 3, 3 -> 2}]]")
        .unwrap(),
      "4/3"
    );
    // A directed path is not strongly connected.
    assert_eq!(
      interpret("MeanGraphDistance[Graph[{1 -> 2, 2 -> 3, 3 -> 4}]]").unwrap(),
      "Infinity"
    );
  }

  // MeanNeighborDegree[g] gives, per vertex, the mean degree of its neighbors.
  #[test]
  fn mean_neighbor_degree() {
    // Every C5 vertex has two degree-2 neighbors.
    assert_eq!(
      interpret("MeanNeighborDegree[CycleGraph[5]]").unwrap(),
      "{2, 2, 2, 2, 2}"
    );
    // Star: the center sees degree-1 leaves; each leaf sees the degree-3 center.
    assert_eq!(
      interpret("MeanNeighborDegree[StarGraph[4]]").unwrap(),
      "{1, 3, 3, 3}"
    );
    assert_eq!(
      interpret("MeanNeighborDegree[PathGraph[{1, 2, 3, 4}]]").unwrap(),
      "{2, 3/2, 3/2, 2}"
    );
    // Triangle with a pendant vertex.
    assert_eq!(
      interpret(
        "MeanNeighborDegree[Graph[{1 <-> 2, 2 <-> 3, 1 <-> 3, 3 <-> 4}]]"
      )
      .unwrap(),
      "{5/2, 5/2, 5/3, 3}"
    );
    // An isolated vertex has mean neighbor degree 0.
    assert_eq!(
      interpret("MeanNeighborDegree[Graph[{1, 2, 3}, {1 <-> 2}]]").unwrap(),
      "{1, 1, 0}"
    );
  }
}

mod graph_accessors {
  use super::*;

  #[test]
  fn adjacency_list() {
    assert_eq!(
      interpret(
        "g = Graph[{1, 2, 3, 4}, {1 <-> 2, 1 <-> 3, 2 <-> 3, 3 <-> 4}]; AdjacencyList[g, 3]"
      )
      .unwrap(),
      "{1, 2, 4}"
    );
    // One-argument form: all neighbor lists
    assert_eq!(
      interpret(
        "g = Graph[{1, 2, 3, 4}, {1 <-> 2, 1 <-> 3, 2 <-> 3, 3 <-> 4}]; AdjacencyList[g]"
      )
      .unwrap(),
      "{{2, 3}, {1, 3}, {1, 2, 4}, {3}}"
    );
    // Neighbors follow the vertex-list order, not value order
    assert_eq!(
      interpret("AdjacencyList[Graph[{3, 1, 2}, {3 <-> 1, 1 <-> 2}], 1]")
        .unwrap(),
      "{3, 2}"
    );
    assert_eq!(
      interpret("AdjacencyList[PetersenGraph[5, 2], 1]").unwrap(),
      "{3, 4, 6}"
    );
    assert_eq!(
      interpret("AdjacencyList[StarGraph[5], 1]").unwrap(),
      "{2, 3, 4, 5}"
    );
  }

  #[test]
  fn incidence_list() {
    // Incident edges in EdgeList order with stored orientation
    assert_eq!(
      interpret(
        "g = Graph[{1, 2, 3, 4}, {1 <-> 2, 1 <-> 3, 2 <-> 3, 3 <-> 4}]; IncidenceList[g, 3]"
      )
      .unwrap(),
      "{1 \u{f3d4} 3, 2 \u{f3d4} 3, 3 \u{f3d4} 4}"
    );
    assert_eq!(
      interpret("IncidenceList[CycleGraph[5], 1]").unwrap(),
      "{1 \u{f3d4} 2, 1 \u{f3d4} 5}"
    );
  }

  #[test]
  fn edge_index() {
    // TwoWayRule and UndirectedEdge specs, either endpoint order
    assert_eq!(
      interpret(
        "g = Graph[{1, 2, 3, 4}, {1 <-> 2, 1 <-> 3, 2 <-> 3, 3 <-> 4}]; {EdgeIndex[g, 2 <-> 3], EdgeIndex[g, 3 <-> 2]}"
      )
      .unwrap(),
      "{3, 3}"
    );
    assert_eq!(
      interpret("EdgeIndex[CycleGraph[5], UndirectedEdge[1, 2]]").unwrap(),
      "1"
    );
    assert_eq!(interpret("EdgeIndex[CycleGraph[5], 1 <-> 5]").unwrap(), "2");
  }

  #[test]
  fn invalid_arguments() {
    assert_eq!(
      interpret("AdjacencyList[CycleGraph[5], 9]").unwrap(),
      "AdjacencyList[Graph[<5>, <5>], 9]"
    );
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains(
        "AdjacencyList::inv: The argument 9 in AdjacencyList[Graph[<5>, <5>], 9] is not a valid vertex."
      )),
      "expected inv message, got {msgs:?}"
    );
    assert_eq!(
      interpret("EdgeIndex[CycleGraph[5], 1 <-> 3]").unwrap(),
      "EdgeIndex[Graph[<5>, <5>], 1 <-> 3]"
    );
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains(
        "EdgeIndex::inv: The argument 1 <-> 3 in EdgeIndex[Graph[<5>, <5>], 1 <-> 3] is not a valid edge."
      )),
      "expected inv message, got {msgs:?}"
    );
    // Non-graphs stay silently unevaluated
    assert_eq!(
      interpret("AdjacencyList[x, 1]").unwrap(),
      "AdjacencyList[x, 1]"
    );
    let msgs = woxi::get_captured_messages_raw();
    assert!(msgs.is_empty(), "expected no messages, got {msgs:?}");
  }
}

mod graph_assortativity {
  use super::*;

  #[test]
  fn newman_coefficient_exact() {
    // Triangle with a pendant, computed by hand: -5/7
    assert_eq!(
      interpret(
        "GraphAssortativity[Graph[{1, 2, 3, 4}, {1 <-> 2, 1 <-> 3, 2 <-> 3, 3 <-> 4}]]"
      )
      .unwrap(),
      "-5/7"
    );
    // Stars are maximally disassortative
    assert_eq!(interpret("GraphAssortativity[StarGraph[5]]").unwrap(), "-1");
    assert_eq!(interpret("GraphAssortativity[StarGraph[7]]").unwrap(), "-1");
    assert_eq!(
      interpret("GraphAssortativity[GridGraph[{2, 3}]]").unwrap(),
      "-1/6"
    );
    assert_eq!(
      interpret("GraphAssortativity[GridGraph[{3, 3}]]").unwrap(),
      "-1/17"
    );
    assert_eq!(
      interpret("GraphAssortativity[PathGraph[Range[5]]]").unwrap(),
      "-1/3"
    );
    assert_eq!(
      interpret("GraphAssortativity[WheelGraph[6]]").unwrap(),
      "-1/3"
    );
  }

  #[test]
  fn regular_graphs_give_zero() {
    assert_eq!(interpret("GraphAssortativity[CycleGraph[5]]").unwrap(), "0");
    assert_eq!(
      interpret("GraphAssortativity[PetersenGraph[5, 2]]").unwrap(),
      "0"
    );
    assert_eq!(
      interpret("GraphAssortativity[Graph[{1, 2}, {1 <-> 2}]]").unwrap(),
      "0"
    );
    assert_eq!(
      interpret("GraphAssortativity[HararyGraph[3, 8]]").unwrap(),
      "0"
    );
    // Edgeless graphs too
    assert_eq!(
      interpret("GraphAssortativity[Graph[{1}, {}]]").unwrap(),
      "0"
    );
  }

  #[test]
  fn non_graph_stays_unevaluated() {
    assert_eq!(
      interpret("GraphAssortativity[x]").unwrap(),
      "GraphAssortativity[x]"
    );
  }
}

mod vertex_contract {
  use super::*;

  // VertexContract merges the listed vertices into the first one, redirecting
  // edges and dropping the resulting self-loops and duplicate edges.
  #[test]
  fn complete_graph_pair() {
    assert_eq!(
      interpret("VertexList[VertexContract[CompleteGraph[4], {1, 2}]]")
        .unwrap(),
      "{1, 3, 4}"
    );
    assert_eq!(
      interpret(
        "EdgeList[VertexContract[CompleteGraph[4], {1, 2}]] === \
         {UndirectedEdge[1, 3], UndirectedEdge[1, 4], UndirectedEdge[3, 4]}"
      )
      .unwrap(),
      "True"
    );
    assert_eq!(
      interpret("VertexCount[VertexContract[CompleteGraph[4], {1, 2}]]")
        .unwrap(),
      "3"
    );
  }

  // The survivor is the first vertex of the list (here 2); the rest are merged.
  #[test]
  fn merges_multiple_into_first() {
    assert_eq!(
      interpret("VertexList[VertexContract[CompleteGraph[5], {2, 3, 4}]]")
        .unwrap(),
      "{1, 2, 5}"
    );
    assert_eq!(
      interpret(
        "EdgeList[VertexContract[CompleteGraph[5], {2, 3, 4}]] === \
         {UndirectedEdge[1, 2], UndirectedEdge[1, 5], UndirectedEdge[2, 5]}"
      )
      .unwrap(),
      "True"
    );
  }

  // The contracted edges are re-canonicalized: 1-3 sorts before 1-5 even though
  // CycleGraph lists the 1-5 wrap-around edge before the 2-3 edge.
  #[test]
  fn re_sorts_edges() {
    assert_eq!(
      interpret(
        "EdgeList[VertexContract[CycleGraph[5], {1, 2}]] === \
         {UndirectedEdge[1, 3], UndirectedEdge[1, 5], \
          UndirectedEdge[3, 4], UndirectedEdge[4, 5]}"
      )
      .unwrap(),
      "True"
    );
  }

  // Directed edges keep their direction; only exact-duplicate arcs and
  // self-loops are removed.
  #[test]
  fn directed_preserves_direction() {
    assert_eq!(
      interpret(
        "EdgeList[VertexContract[Graph[{1 -> 2, 2 -> 3, 3 -> 1}], {1, 2}]] \
         === {DirectedEdge[1, 3], DirectedEdge[3, 1]}"
      )
      .unwrap(),
      "True"
    );
  }

  // Contracting all vertices yields a single isolated vertex.
  #[test]
  fn contract_all() {
    assert_eq!(
      interpret("VertexCount[VertexContract[CompleteGraph[4], {1, 2, 3, 4}]]")
        .unwrap(),
      "1"
    );
    assert_eq!(
      interpret("EdgeCount[VertexContract[CompleteGraph[4], {1, 2, 3, 4}]]")
        .unwrap(),
      "0"
    );
  }

  // A vertex not present leaves the graph unchanged; a non-graph stays symbolic.
  #[test]
  fn invalid_and_non_graph() {
    assert_eq!(
      interpret("EdgeCount[VertexContract[CompleteGraph[4], {1, 9}]]").unwrap(),
      "6"
    );
    assert_eq!(
      interpret("VertexContract[x, {1, 2}]").unwrap(),
      "VertexContract[x, {1, 2}]"
    );
  }
}

mod edge_contract {
  use super::*;

  // EdgeContract[g, u <-> v] contracts an existing edge, equivalent to
  // VertexContract[g, {u, v}] with the first endpoint as survivor.
  #[test]
  fn undirected_edge() {
    assert_eq!(
      interpret("VertexList[EdgeContract[CompleteGraph[4], 1 <-> 2]]").unwrap(),
      "{1, 3, 4}"
    );
    assert_eq!(
      interpret(
        "EdgeList[EdgeContract[CompleteGraph[4], 1 <-> 2]] === \
         {UndirectedEdge[1, 3], UndirectedEdge[1, 4], UndirectedEdge[3, 4]}"
      )
      .unwrap(),
      "True"
    );
  }

  // The first endpoint survives; here the 3 merges into 2.
  #[test]
  fn survivor_is_first_endpoint() {
    assert_eq!(
      interpret("VertexList[EdgeContract[CycleGraph[5], 2 <-> 3]]").unwrap(),
      "{1, 2, 4, 5}"
    );
    assert_eq!(
      interpret(
        "EdgeList[EdgeContract[CycleGraph[5], 2 <-> 3]] === \
         {UndirectedEdge[1, 2], UndirectedEdge[1, 5], \
          UndirectedEdge[2, 4], UndirectedEdge[4, 5]}"
      )
      .unwrap(),
      "True"
    );
  }

  // An explicit UndirectedEdge head is accepted just like the <-> form.
  #[test]
  fn explicit_undirected_edge_head() {
    assert_eq!(
      interpret(
        "EdgeList[EdgeContract[CompleteGraph[4], UndirectedEdge[1, 2]]] === \
         {UndirectedEdge[1, 3], UndirectedEdge[1, 4], UndirectedEdge[3, 4]}"
      )
      .unwrap(),
      "True"
    );
  }

  // Directed edges keep their direction.
  #[test]
  fn directed_edge() {
    assert_eq!(
      interpret(
        "EdgeList[EdgeContract[Graph[{1 -> 2, 2 -> 3, 3 -> 1}], 1 -> 2]] === \
         {DirectedEdge[1, 3], DirectedEdge[3, 1]}"
      )
      .unwrap(),
      "True"
    );
  }

  // Contracting a non-existent edge leaves the graph unchanged.
  #[test]
  fn non_existent_edge_unchanged() {
    assert_eq!(
      interpret("EdgeCount[EdgeContract[PathGraph[{1, 2, 3, 4}], 1 <-> 4]]")
        .unwrap(),
      "3"
    );
    assert_eq!(
      interpret("EdgeCount[EdgeContract[CompleteGraph[4], 5 <-> 6]]").unwrap(),
      "6"
    );
  }

  #[test]
  fn non_graph_stays_unevaluated() {
    assert_eq!(
      interpret("EdgeContract[x, 1 <-> 2]").unwrap(),
      "EdgeContract[x, 1 <-> 2]"
    );
  }
}

mod isomorphic_graph_q {
  use super::*;

  // IsomorphicGraphQ is True exactly when a structure-preserving vertex
  // bijection exists, regardless of vertex labels.
  #[test]
  fn isomorphic_true() {
    assert_eq!(
      interpret("IsomorphicGraphQ[CycleGraph[4], CycleGraph[4]]").unwrap(),
      "True"
    );
    // A triangle is a triangle whether built as K3 or C3.
    assert_eq!(
      interpret("IsomorphicGraphQ[CompleteGraph[3], CycleGraph[3]]").unwrap(),
      "True"
    );
    // Different vertex labels, same structure.
    assert_eq!(
      interpret("IsomorphicGraphQ[PathGraph[{1, 2, 3}], PathGraph[{4, 5, 6}]]")
        .unwrap(),
      "True"
    );
  }

  #[test]
  fn non_isomorphic_false() {
    // Same vertex/edge counts but different structure.
    assert_eq!(
      interpret("IsomorphicGraphQ[CycleGraph[4], PathGraph[{1, 2, 3, 4}]]")
        .unwrap(),
      "False"
    );
    assert_eq!(
      interpret("IsomorphicGraphQ[CompleteGraph[4], CycleGraph[4]]").unwrap(),
      "False"
    );
    // Different vertex counts.
    assert_eq!(
      interpret("IsomorphicGraphQ[CycleGraph[3], CycleGraph[4]]").unwrap(),
      "False"
    );
  }

  // Directedness is respected.
  #[test]
  fn directed_graphs() {
    assert_eq!(
      interpret(
        "IsomorphicGraphQ[Graph[{1 -> 2, 2 -> 3}], Graph[{4 -> 5, 5 -> 6}]]"
      )
      .unwrap(),
      "True"
    );
    assert_eq!(
      interpret(
        "IsomorphicGraphQ[Graph[{1 -> 2, 2 -> 3}], Graph[{1 -> 2, 3 -> 2}]]"
      )
      .unwrap(),
      "False"
    );
  }

  // A non-graph argument makes the predicate False (not unevaluated).
  #[test]
  fn non_graph_is_false() {
    assert_eq!(
      interpret("IsomorphicGraphQ[x, CycleGraph[3]]").unwrap(),
      "False"
    );
    assert_eq!(interpret("IsomorphicGraphQ[x, y]").unwrap(), "False");
  }
}

mod graph_disjoint_union {
  use super::*;

  // GraphDisjointUnion relabels all vertices to consecutive integers 1..N, the
  // second graph shifted past the first, with edges relabeled to match.
  #[test]
  fn two_graphs() {
    assert_eq!(
      interpret(
        "VertexList[GraphDisjointUnion[CycleGraph[3], PathGraph[{1, 2}]]]"
      )
      .unwrap(),
      "{1, 2, 3, 4, 5}"
    );
    assert_eq!(
      interpret(
        "EdgeList[GraphDisjointUnion[CycleGraph[3], PathGraph[{1, 2}]]] === \
         {UndirectedEdge[1, 2], UndirectedEdge[1, 3], \
          UndirectedEdge[2, 3], UndirectedEdge[4, 5]}"
      )
      .unwrap(),
      "True"
    );
  }

  // Relabeling is positional, independent of the original vertex names.
  #[test]
  fn relabels_positionally() {
    assert_eq!(
      interpret(
        "EdgeList[GraphDisjointUnion[PathGraph[{5, 6, 7}], PathGraph[{8, 9}]]] \
         === {UndirectedEdge[1, 2], UndirectedEdge[2, 3], UndirectedEdge[4, 5]}"
      )
      .unwrap(),
      "True"
    );
  }

  // More than two graphs accumulate offsets.
  #[test]
  fn three_graphs() {
    assert_eq!(
      interpret(
        "VertexList[GraphDisjointUnion[CycleGraph[3], CycleGraph[3], \
          PathGraph[{1, 2}]]]"
      )
      .unwrap(),
      "{1, 2, 3, 4, 5, 6, 7, 8}"
    );
    assert_eq!(
      interpret("EdgeCount[GraphDisjointUnion[CycleGraph[3], CycleGraph[3]]]")
        .unwrap(),
      "6"
    );
    assert_eq!(
      interpret(
        "VertexCount[GraphDisjointUnion[CycleGraph[3], CycleGraph[3]]]"
      )
      .unwrap(),
      "6"
    );
  }

  // Directed edges keep their direction after relabeling.
  #[test]
  fn directed_graphs() {
    assert_eq!(
      interpret(
        "EdgeList[GraphDisjointUnion[Graph[{1 -> 2, 2 -> 3}], Graph[{1 -> 2}]]] \
         === {DirectedEdge[1, 2], DirectedEdge[2, 3], DirectedEdge[4, 5]}"
      )
      .unwrap(),
      "True"
    );
  }

  // A single graph is relabeled to 1..n; a non-graph argument stays symbolic.
  #[test]
  fn single_and_non_graph() {
    assert_eq!(
      interpret("VertexCount[GraphDisjointUnion[CycleGraph[3]]]").unwrap(),
      "3"
    );
    assert_eq!(
      interpret("GraphDisjointUnion[x, CycleGraph[3]] // Head").unwrap(),
      "GraphDisjointUnion"
    );
  }

  // A trailing option configures the result's rendering and must not be
  // mistaken for a missing graph operand, nor lost from the output.
  #[test]
  fn trailing_layout_option_is_kept_and_does_not_block_evaluation() {
    assert_eq!(
      interpret(
        "VertexCount[GraphDisjointUnion[CycleGraph[3], PathGraph[{1, 2}], \
         GraphLayout -> \"CircularEmbedding\"]]"
      )
      .unwrap(),
      "5"
    );
    assert_eq!(
      interpret(
        "GraphDisjointUnion[CycleGraph[3], GraphLayout -> \"CircularEmbedding\"] \
         // Head"
      )
      .unwrap(),
      "Graph"
    );
  }
}

mod graph_reciprocity {
  use super::*;

  // GraphReciprocity is the fraction of directed edges that are reciprocated
  // (the reverse edge is also present); self-loops count as reciprocated.
  #[test]
  fn directed_fractions() {
    assert_eq!(
      interpret("GraphReciprocity[Graph[{1 -> 2, 2 -> 1}]]").unwrap(),
      "1"
    );
    assert_eq!(
      interpret("GraphReciprocity[Graph[{1 -> 2, 2 -> 3, 3 -> 1}]]").unwrap(),
      "0"
    );
    assert_eq!(
      interpret("GraphReciprocity[Graph[{1 -> 2, 2 -> 1, 2 -> 3}]]").unwrap(),
      "2/3"
    );
    assert_eq!(
      interpret("GraphReciprocity[Graph[{1 -> 2, 2 -> 1, 3 -> 4, 4 -> 5}]]")
        .unwrap(),
      "1/2"
    );
  }

  // A self-loop is reciprocated with itself.
  #[test]
  fn self_loop_reciprocated() {
    assert_eq!(
      interpret("GraphReciprocity[Graph[{1 -> 1, 1 -> 2, 2 -> 1}]]").unwrap(),
      "1"
    );
  }

  // An undirected graph with at least one edge has reciprocity 1.
  #[test]
  fn undirected_is_one() {
    assert_eq!(interpret("GraphReciprocity[CycleGraph[4]]").unwrap(), "1");
    assert_eq!(
      interpret("GraphReciprocity[PathGraph[{1, 2, 3}]]").unwrap(),
      "1"
    );
  }

  // Edgeless, mixed, and non-graph inputs stay unevaluated (no result value).
  #[test]
  fn unsupported_stays_unevaluated() {
    assert_eq!(
      interpret("Head[GraphReciprocity[Graph[{1, 2, 3}, {}]]]").unwrap(),
      "GraphReciprocity"
    );
    assert_eq!(
      interpret("Head[GraphReciprocity[Graph[{1 <-> 2, 2 -> 3}]]]").unwrap(),
      "GraphReciprocity"
    );
    assert_eq!(
      interpret("GraphReciprocity[x]").unwrap(),
      "GraphReciprocity[x]"
    );
  }
}

mod eigenvector_centrality {
  use super::*;

  // EigenvectorCentrality is the principal eigenvector of the adjacency matrix,
  // normalized so the entries sum to 1.
  #[test]
  fn regular_graphs_uniform() {
    // A regular graph has a uniform principal eigenvector.
    assert_eq!(
      interpret("Round[EigenvectorCentrality[CycleGraph[4]], 10^-6]").unwrap(),
      "{1/4, 1/4, 1/4, 1/4}"
    );
    assert_eq!(
      interpret("Round[EigenvectorCentrality[CompleteGraph[4]], 10^-6]")
        .unwrap(),
      "{1/4, 1/4, 1/4, 1/4}"
    );
  }

  // Path: eigenvector proportional to {1, Sqrt[2], 1}, normalized to sum 1.
  #[test]
  fn path_graph() {
    assert_eq!(
      interpret("Round[EigenvectorCentrality[PathGraph[{1, 2, 3}]], 10^-6]")
        .unwrap(),
      "{292893/1000000, 207107/500000, 292893/1000000}"
    );
  }

  // Star: the center is the most central vertex.
  #[test]
  fn star_graph() {
    assert_eq!(
      interpret("Round[EigenvectorCentrality[StarGraph[4]], 10^-6]").unwrap(),
      "{14641/40000, 8453/40000, 8453/40000, 8453/40000}"
    );
  }

  // The centralities always sum to 1.
  #[test]
  fn sums_to_one() {
    assert_eq!(
      interpret(
        "Round[Total[EigenvectorCentrality[PathGraph[{1, 2, 3, 4, 5}]]], 10^-6]"
      )
      .unwrap(),
      "1"
    );
  }

  // Directed graphs use the in-adjacency and are supported only on the
  // dominant strongly-connected component; everything else (and all of an
  // acyclic graph) is zero.
  #[test]
  fn directed_supported_on_dominant_scc() {
    // An acyclic directed graph has no cyclic component.
    assert_eq!(
      interpret("EigenvectorCentrality[Graph[{1 -> 2, 2 -> 3, 3 -> 4}]]")
        .unwrap(),
      "{0., 0., 0., 0.}"
    );
    // The 2-cycle {1,2} is the dominant SCC; the downstream sink 3 is zero.
    assert_eq!(
      interpret("EigenvectorCentrality[Graph[{1 -> 2, 2 -> 1, 2 -> 3}]]")
        .unwrap(),
      "{0.5, 0.5, 0.}"
    );
    // Here the upstream source 1 is outside the SCC {2,3} and is zero.
    assert_eq!(
      interpret("EigenvectorCentrality[Graph[{1 -> 2, 2 -> 3, 3 -> 2}]]")
        .unwrap(),
      "{0., 0.5, 0.5}"
    );
  }

  #[test]
  fn directed_strongly_connected() {
    // A directed cycle is uniform.
    assert_eq!(
      interpret(
        "Round[EigenvectorCentrality[Graph[{1 -> 2, 2 -> 3, 3 -> 1}]], 10^-6]"
      )
      .unwrap(),
      "{333333/1000000, 333333/1000000, 333333/1000000}"
    );
    // An asymmetric strongly-connected digraph: the vertex most pointed to is
    // most central (in-adjacency).
    assert_eq!(
      interpret(
        "Round[EigenvectorCentrality[Graph[{1 -> 2, 2 -> 3, 3 -> 1, 1 -> 3}]], \
         10^-6]"
      )
      .unwrap(),
      "{162359/500000, 122561/500000, 5377/12500}"
    );
  }
}

mod katz_centrality {
  use super::*;

  // KatzCentrality[g, alpha] solves (I - alpha A) x = 1 (beta defaults to 1).
  // For a d-regular graph every entry is 1/(1 - alpha d).
  #[test]
  fn regular_graphs() {
    // CycleGraph[4] and CompleteGraph[3] are both 2-regular: 1/(1-0.2) = 1.25.
    assert_eq!(
      interpret("Round[KatzCentrality[CycleGraph[4], 0.1], 10^-6]").unwrap(),
      "{5/4, 5/4, 5/4, 5/4}"
    );
    assert_eq!(
      interpret("Round[KatzCentrality[CompleteGraph[3], 0.1], 10^-6]").unwrap(),
      "{5/4, 5/4, 5/4}"
    );
    // Exact rational alpha gives the same machine-real result.
    assert_eq!(
      interpret("Round[KatzCentrality[CycleGraph[4], 1/10], 10^-6]").unwrap(),
      "{5/4, 5/4, 5/4, 5/4}"
    );
  }

  #[test]
  fn path_and_star() {
    assert_eq!(
      interpret("Round[KatzCentrality[PathGraph[{1, 2, 3}], 0.1], 10^-6]")
        .unwrap(),
      "{1122449/1000000, 122449/100000, 1122449/1000000}"
    );
    // The star center is more central than the leaves.
    assert_eq!(
      interpret("Round[KatzCentrality[StarGraph[4], 0.1], 10^-6]").unwrap(),
      "{670103/500000, 1134021/1000000, 1134021/1000000, 1134021/1000000}"
    );
  }

  // The optional third argument scales the whole result by beta.
  #[test]
  fn beta_scales_result() {
    assert_eq!(
      interpret("Round[KatzCentrality[CycleGraph[4], 0.1, 0.5], 10^-6]")
        .unwrap(),
      "{5/8, 5/8, 5/8, 5/8}"
    );
  }

  // A length-n third argument is a per-vertex bias vector: it solves
  // (I - alpha A^T) x = beta rather than scaling a constant.
  #[test]
  fn beta_vector_is_per_vertex_bias() {
    assert_eq!(
      interpret(
        "Round[KatzCentrality[PathGraph[{1, 2, 3}], 0.5, {1, 2, 3}], 10^-6]"
      )
      .unwrap(),
      "{5, 8, 7}"
    );
    assert_eq!(
      interpret("Round[KatzCentrality[CycleGraph[3], 0.1, {1, 2, 3}], 10^-6]")
        .unwrap(),
      "{1590909/1000000, 5/2, 3409091/1000000}"
    );
  }

  // Katz gains centrality from in-neighbors, so directed edges matter: on a
  // directed path each vertex accumulates alpha^k from k steps upstream.
  #[test]
  fn directed_uses_in_edges() {
    assert_eq!(
      interpret(
        "Round[KatzCentrality[Graph[{1 -> 2, 2 -> 3, 3 -> 4}], 0.1], 10^-6]"
      )
      .unwrap(),
      "{1, 11/10, 111/100, 1111/1000}"
    );
    // A shared target gains from both its in-neighbors.
    assert_eq!(
      interpret(
        "Round[KatzCentrality[Graph[{1 -> 3, 2 -> 3, 3 -> 4}], 0.2], 10^-6]"
      )
      .unwrap(),
      "{1, 7/5, 1, 32/25}"
    );
  }
}

mod pagerank_centrality {
  use super::*;

  // PageRankCentrality solves (I - alpha P^T) p = (1-alpha)/n 1 with
  // P = D^-1 A; the result sums to 1. Regular graphs are uniform.
  #[test]
  fn regular_graphs_uniform() {
    assert_eq!(
      interpret("Round[PageRankCentrality[CycleGraph[4], 0.85], 10^-6]")
        .unwrap(),
      "{1/4, 1/4, 1/4, 1/4}"
    );
    // 1/3 is not exactly representable, so it rounds to 333333/1000000.
    assert_eq!(
      interpret("Round[PageRankCentrality[CompleteGraph[3], 0.85], 10^-6]")
        .unwrap(),
      "{333333/1000000, 333333/1000000, 333333/1000000}"
    );
  }

  #[test]
  fn path_and_star() {
    assert_eq!(
      interpret("Round[PageRankCentrality[PathGraph[{1, 2, 3}], 0.85], 10^-6]")
        .unwrap(),
      "{256757/1000000, 243243/500000, 256757/1000000}"
    );
    // The star center is the most central vertex.
    assert_eq!(
      interpret("Round[PageRankCentrality[StarGraph[4], 0.85], 10^-6]")
        .unwrap(),
      "{47973/100000, 173423/1000000, 173423/1000000, 173423/1000000}"
    );
  }

  // The damping factor defaults to 0.85.
  #[test]
  fn default_damping() {
    let with_default =
      interpret("Round[PageRankCentrality[PathGraph[{1, 2, 3}]], 10^-6]")
        .unwrap();
    let explicit =
      interpret("Round[PageRankCentrality[PathGraph[{1, 2, 3}], 0.85], 10^-6]")
        .unwrap();
    assert_eq!(with_default, explicit);
  }

  // The centralities always sum to 1.
  #[test]
  fn sums_to_one() {
    assert_eq!(
      interpret("Round[Total[PageRankCentrality[StarGraph[5], 0.85]], 10^-6]")
        .unwrap(),
      "1"
    );
  }

  // Directed edges let rank flow one way: on a directed path the sink
  // accumulates the most rank (the sink is a dangling node that teleports).
  #[test]
  fn directed_chain_flows_downstream() {
    assert_eq!(
      interpret(
        "Round[PageRankCentrality[Graph[{1 -> 2, 2 -> 3, 3 -> 4}]], 10^-6]"
      )
      .unwrap(),
      "{29039/250000, 26861/125000, 298811/1000000, 74029/200000}"
    );
    // A strongly connected directed cycle is uniform.
    assert_eq!(
      interpret(
        "Round[PageRankCentrality[Graph[{1 -> 2, 2 -> 3, 3 -> 1}]], 10^-6]"
      )
      .unwrap(),
      "{333333/1000000, 333333/1000000, 333333/1000000}"
    );
  }
}

mod edge_betweenness_centrality {
  use super::*;

  // EdgeBetweennessCentrality gives, for each edge (in EdgeList order), the
  // number of shortest paths over all vertex pairs that traverse it.
  #[test]
  fn path_graph() {
    assert_eq!(
      interpret("EdgeBetweennessCentrality[PathGraph[{1, 2, 3}]]").unwrap(),
      "{4., 4.}"
    );
    // The middle edge of a longer path carries more paths.
    assert_eq!(
      interpret("EdgeBetweennessCentrality[PathGraph[{1, 2, 3, 4}]]").unwrap(),
      "{6., 8., 6.}"
    );
  }

  #[test]
  fn symmetric_graphs() {
    assert_eq!(
      interpret("EdgeBetweennessCentrality[CycleGraph[4]]").unwrap(),
      "{4., 4., 4., 4.}"
    );
    assert_eq!(
      interpret("EdgeBetweennessCentrality[CycleGraph[5]]").unwrap(),
      "{6., 6., 6., 6., 6.}"
    );
    assert_eq!(
      interpret("EdgeBetweennessCentrality[CompleteGraph[3]]").unwrap(),
      "{2., 2., 2.}"
    );
  }

  #[test]
  fn star_graph() {
    assert_eq!(
      interpret("EdgeBetweennessCentrality[StarGraph[4]]").unwrap(),
      "{6., 6., 6.}"
    );
  }

  // A graph with multiple shortest paths splits the credit by path count.
  #[test]
  fn multiple_shortest_paths() {
    assert_eq!(
      interpret(
        "EdgeBetweennessCentrality[Graph[{1 <-> 2, 2 <-> 3, 3 <-> 4, 4 <-> 1, 1 <-> 3}]]"
      )
      .unwrap(),
      "{3., 3., 3., 3., 2.}"
    );
  }
}

mod radiality_centrality {
  use super::*;

  // radiality(v) = (sum over reachable w of (D + 1 - d(v, w))) / ((n-1) * D),
  // D = graph diameter. Rounded to sidestep machine-float noise.
  #[test]
  fn path_and_star() {
    // Center of a 3-path is maximally radial.
    assert_eq!(
      interpret("Round[RadialityCentrality[PathGraph[{1, 2, 3}]], 10^-6]")
        .unwrap(),
      "{3/4, 1, 3/4}"
    );
    // Star center is maximally radial; leaves share a lower value.
    assert_eq!(
      interpret("Round[RadialityCentrality[StarGraph[4]], 10^-6]").unwrap(),
      "{1, 666667/1000000, 666667/1000000, 666667/1000000}"
    );
  }

  // Directed distances: on a directed path the sink has radiality 0 and the
  // source is most radial (D is the largest finite directed distance).
  #[test]
  fn directed_chain() {
    assert_eq!(
      interpret(
        "Round[RadialityCentrality[Graph[{1 -> 2, 2 -> 3, 3 -> 4}]], 10^-6]"
      )
      .unwrap(),
      "{666667/1000000, 138889/250000, 333333/1000000, 0}"
    );
  }

  #[test]
  fn regular_graph_uniform() {
    // Every vertex of a cycle has the same radiality.
    assert_eq!(
      interpret("Round[RadialityCentrality[CycleGraph[4]], 10^-6]").unwrap(),
      "{833333/1000000, 833333/1000000, 833333/1000000, 833333/1000000}"
    );
    // A complete graph gives radiality 1 at every vertex.
    assert_eq!(
      interpret("RadialityCentrality[CompleteGraph[3]]").unwrap(),
      "{1., 1., 1.}"
    );
  }

  #[test]
  fn longer_path() {
    assert_eq!(
      interpret("Round[RadialityCentrality[PathGraph[{1, 2, 3, 4}]], 10^-6]")
        .unwrap(),
      "{666667/1000000, 888889/1000000, 888889/1000000, 666667/1000000}"
    );
  }

  #[test]
  fn disconnected_and_edgeless() {
    // Diameter is the largest within-component distance.
    assert_eq!(
      interpret("RadialityCentrality[Graph[{1 <-> 2, 3 <-> 4}]]").unwrap(),
      "{0.3333333333333333, 0.3333333333333333, 0.3333333333333333, \
       0.3333333333333333}"
    );
    // With no edges the diameter is zero and every radiality is zero.
    assert_eq!(
      interpret("RadialityCentrality[Graph[{1, 2, 3}, {}]]").unwrap(),
      "{0., 0., 0.}"
    );
  }
}

mod vertex_q_tests {
  use woxi::interpret;

  #[test]
  fn vertex_membership() {
    assert_eq!(
      interpret("VertexQ[Graph[{1 -> 2, 2 -> 3}], 2]").unwrap(),
      "True"
    );
    assert_eq!(
      interpret("VertexQ[Graph[{1 -> 2, 2 -> 3}], 5]").unwrap(),
      "False"
    );
    assert_eq!(
      interpret(r#"VertexQ[Graph[{"a" -> "b"}], "a"]"#).unwrap(),
      "True"
    );
    assert_eq!(
      interpret(r#"VertexQ[Graph[{1 -> 2}], "a"]"#).unwrap(),
      "False"
    );
  }

  // A non-graph first argument gives False without any message.
  #[test]
  fn non_graph_is_false() {
    assert_eq!(interpret("VertexQ[{1, 2}, 1]").unwrap(), "False");
  }
}

mod reverse_graph_tests {
  use woxi::interpret;

  // Directed edges flip; the edge list comes out stably sorted by the
  // vertex-list positions of the new endpoints (wolframscript's readout
  // order from the reversed adjacency structure).
  #[test]
  fn reverses_directed_edges() {
    assert_eq!(
      interpret("EdgeList[ReverseGraph[Graph[{1 -> 2, 2 -> 3, 1 -> 3}]]]")
        .unwrap(),
      "{2 \u{f3d5} 1, 3 \u{f3d5} 1, 3 \u{f3d5} 2}"
    );
    assert_eq!(
      interpret("EdgeList[ReverseGraph[Graph[{3 -> 1, 2 -> 1, 1 -> 2}]]]")
        .unwrap(),
      "{1 \u{f3d5} 3, 1 \u{f3d5} 2, 2 \u{f3d5} 1}"
    );
    assert_eq!(
      interpret("EdgeList[ReverseGraph[Graph[{1 -> 3, 1 -> 2}]]]").unwrap(),
      "{3 \u{f3d5} 1, 2 \u{f3d5} 1}"
    );
    assert_eq!(
      interpret(r#"EdgeList[ReverseGraph[Graph[{"b" -> "a", "a" -> "c"}]]]"#)
        .unwrap(),
      "{a \u{f3d5} b, c \u{f3d5} a}"
    );
    // Self-loops stay in place.
    assert_eq!(
      interpret("EdgeList[ReverseGraph[Graph[{2 -> 2, 1 -> 2}]]]").unwrap(),
      "{2 \u{f3d5} 2, 2 \u{f3d5} 1}"
    );
  }

  // The vertex list (and its order) is preserved, including isolated
  // vertices from the explicit Graph[vertices, edges] form.
  #[test]
  fn preserves_vertex_order() {
    assert_eq!(
      interpret("VertexList[ReverseGraph[Graph[{1 -> 2, 2 -> 3, 1 -> 3}]]]")
        .unwrap(),
      "{1, 2, 3}"
    );
    assert_eq!(
      interpret(
        "EdgeList[ReverseGraph[Graph[{4, 3, 2, 1}, {1 -> 2, 3 -> 2}]]]"
      )
      .unwrap(),
      "{2 \u{f3d5} 3, 2 \u{f3d5} 1}"
    );
    assert_eq!(
      interpret(
        "VertexList[ReverseGraph[Graph[{4, 3, 2, 1}, {1 -> 2, 3 -> 2}]]]"
      )
      .unwrap(),
      "{4, 3, 2, 1}"
    );
    assert_eq!(
      interpret(r#"VertexList[ReverseGraph[Graph[{"x", "y"}, {"x" -> "y"}]]]"#)
        .unwrap(),
      "{x, y}"
    );
  }

  #[test]
  fn undirected_edges_unchanged() {
    assert_eq!(
      interpret(
        "EdgeList[ReverseGraph[Graph[{UndirectedEdge[2, 3], UndirectedEdge[1, 2]}]]]"
      )
      .unwrap(),
      "{2 \u{f3d4} 3, 1 \u{f3d4} 2}"
    );
    assert_eq!(
      interpret(
        "EdgeList[ReverseGraph[Graph[{UndirectedEdge[1, 2], 2 -> 3}]]]"
      )
      .unwrap(),
      "{1 \u{f3d4} 2, 3 \u{f3d5} 2}"
    );
    assert_eq!(
      interpret(
        "EdgeList[ReverseGraph[Graph[{UndirectedEdge[3, 1], 2 -> 1}]]]"
      )
      .unwrap(),
      "{3 \u{f3d4} 1, 1 \u{f3d5} 2}"
    );
    assert_eq!(
      interpret(
        "EdgeList[ReverseGraph[Graph[{3 -> 2, UndirectedEdge[1, 2], 2 -> 1}]]]"
      )
      .unwrap(),
      "{2 \u{f3d5} 3, 1 \u{f3d4} 2, 1 \u{f3d5} 2}"
    );
    assert_eq!(
      interpret("EdgeList[ReverseGraph[Graph[{}, {}]]]").unwrap(),
      "{}"
    );
  }

  // A non-graph argument echoes with the ::graph message.
  #[test]
  fn non_graph_stays_unevaluated() {
    assert_eq!(
      interpret("ReverseGraph[{1, 2}]").unwrap(),
      "ReverseGraph[{1, 2}]"
    );
  }
}

// DirectedGraph[g] converts g to a directed graph: each undirected edge becomes
// a pair of opposite directed edges (a self-loop stays a single directed loop),
// while already-directed edges are kept as-is. Edges come out sorted by the
// vertex-list positions of their endpoints. Verified against wolframscript;
// the `/. DirectedEdge -> List` rewrite renders the arrow edges as plain lists.
mod directed_graph_tests {
  use woxi::interpret;

  #[test]
  fn undirected_edges_become_both_orientations() {
    assert_eq!(
      interpret(
        "EdgeList[DirectedGraph[PathGraph[{1, 2, 3}]]] /. DirectedEdge -> List"
      )
      .unwrap(),
      "{{1, 2}, {2, 1}, {2, 3}, {3, 2}}"
    );
    assert_eq!(
      interpret(
        "EdgeList[DirectedGraph[CycleGraph[4]]] /. DirectedEdge -> List"
      )
      .unwrap(),
      "{{1, 2}, {1, 4}, {2, 1}, {2, 3}, {3, 2}, {3, 4}, {4, 1}, {4, 3}}"
    );
  }

  #[test]
  fn directed_edges_kept_and_mixed() {
    // Already-directed edges are kept single.
    assert_eq!(
      interpret(
        "EdgeList[DirectedGraph[Graph[{1 -> 2, 2 -> 3}]]] /. DirectedEdge -> List"
      )
      .unwrap(),
      "{{1, 2}, {2, 3}}"
    );
    // An undirected edge doubles; a directed edge stays single.
    assert_eq!(
      interpret(
        "EdgeList[DirectedGraph[Graph[{1 <-> 2, 2 -> 3}]]] /. DirectedEdge -> List"
      )
      .unwrap(),
      "{{1, 2}, {2, 1}, {2, 3}}"
    );
  }

  #[test]
  fn self_loop_stays_single() {
    assert_eq!(
      interpret(
        "EdgeList[DirectedGraph[Graph[{1 <-> 1, 1 <-> 2}]]] /. DirectedEdge -> List"
      )
      .unwrap(),
      "{{1, 1}, {1, 2}, {2, 1}}"
    );
  }

  #[test]
  fn result_is_directed_and_preserves_vertices() {
    assert_eq!(
      interpret("DirectedGraphQ[DirectedGraph[CycleGraph[3]]]").unwrap(),
      "True"
    );
    assert_eq!(
      interpret("VertexList[DirectedGraph[PathGraph[{1, 2, 3}]]]").unwrap(),
      "{1, 2, 3}"
    );
  }

  #[test]
  fn non_graph_stays_unevaluated() {
    assert_eq!(interpret("DirectedGraph[5]").unwrap(), "DirectedGraph[5]");
  }
}

mod incidence_graph_tests {
  use woxi::interpret;

  #[test]
  fn undirected_from_ones() {
    assert_eq!(
      interpret("EdgeList[IncidenceGraph[{{1, 1, 0}, {1, 0, 1}, {0, 1, 1}}]]")
        .unwrap(),
      "{1 \u{f3d4} 2, 1 \u{f3d4} 3, 2 \u{f3d4} 3}"
    );
    // Non-loop edges keep their column order (no sorting).
    assert_eq!(
      interpret("EdgeList[IncidenceGraph[{{0, 1}, {1, 1}, {1, 0}}]]").unwrap(),
      "{2 \u{f3d4} 3, 1 \u{f3d4} 2}"
    );
  }

  // A -1/+1 column is a directed edge from the -1 row to the +1 row;
  // zero rows are isolated vertices.
  #[test]
  fn directed_from_signed_pairs() {
    assert_eq!(
      interpret("EdgeList[IncidenceGraph[{{-1, 1}, {1, -1}, {0, 0}}]]")
        .unwrap(),
      "{1 \u{f3d5} 2, 2 \u{f3d5} 1}"
    );
    assert_eq!(
      interpret("VertexList[IncidenceGraph[{{-1, 1}, {1, -1}, {0, 0}}]]")
        .unwrap(),
      "{1, 2, 3}"
    );
    // In mixed graphs the directed edges come first.
    assert_eq!(
      interpret("Head /@ EdgeList[IncidenceGraph[{{1, -1}, {1, 1}}]]").unwrap(),
      "{DirectedEdge, UndirectedEdge}"
    );
  }

  // A single 2 is an undirected self-loop, emitted after the other edges;
  // a single -2 is a directed self-loop (kept with the directed group).
  #[test]
  fn self_loops() {
    assert_eq!(
      interpret("EdgeList[IncidenceGraph[{{2, 1}, {0, 1}}]]").unwrap(),
      "{1 \u{f3d4} 2, 1 \u{f3d4} 1}"
    );
    assert_eq!(
      interpret("EdgeList[IncidenceGraph[{{2, 1, 0}, {0, 1, 2}}]]").unwrap(),
      "{1 \u{f3d4} 2, 1 \u{f3d4} 1, 2 \u{f3d4} 2}"
    );
    assert_eq!(
      interpret("Head /@ EdgeList[IncidenceGraph[{{-1, 2}, {1, 0}}]]").unwrap(),
      "{DirectedEdge, UndirectedEdge}"
    );
    assert_eq!(
      interpret("Head /@ EdgeList[IncidenceGraph[{{-2, 0}, {0, -2}}]]")
        .unwrap(),
      "{DirectedEdge, DirectedEdge}"
    );
  }

  #[test]
  fn named_vertices() {
    assert_eq!(
      interpret(
        r#"VertexList[IncidenceGraph[{"a", "b", "c"}, {{1, 1, 0}, {1, 0, 1}, {0, 1, 1}}]]"#
      )
      .unwrap(),
      "{a, b, c}"
    );
    assert_eq!(
      interpret(
        r#"EdgeList[IncidenceGraph[{"a", "b", "c"}, {{1, 1, 0}, {1, 0, 1}, {0, 1, 1}}]]"#
      )
      .unwrap(),
      "{a \u{f3d4} b, a \u{f3d4} c, b \u{f3d4} c}"
    );
    // A name list whose length doesn't match the rows stays silently
    // unevaluated.
    assert_eq!(
      interpret(r#"IncidenceGraph[{"a", "b"}, {{1, 1}, {1, 0}, {0, 1}}]"#)
        .unwrap(),
      "IncidenceGraph[{a, b}, {{1, 1}, {1, 0}, {0, 1}}]"
    );
  }

  #[test]
  fn round_trips_with_incidence_matrix() {
    assert_eq!(
      interpret(
        "Normal[IncidenceMatrix[IncidenceGraph[{{1, 1, 0}, {1, 0, 1}, {0, 1, 1}}]]]"
      )
      .unwrap(),
      "{{1, 1, 0}, {1, 0, 1}, {0, 1, 1}}"
    );
  }

  // Invalid columns (bad entries, zero columns, three 1s) give ::inv;
  // non-matrices give ::matrix — both leave the call unevaluated.
  #[test]
  fn invalid_inputs() {
    assert_eq!(
      interpret("IncidenceGraph[{{1, 2}, {3, 4}}]").unwrap(),
      "IncidenceGraph[{{1, 2}, {3, 4}}]"
    );
    assert_eq!(
      interpret("IncidenceGraph[{{1}, {1}, {1}}]").unwrap(),
      "IncidenceGraph[{{1}, {1}, {1}}]"
    );
    assert_eq!(
      interpret("IncidenceGraph[{{1, 0}, {1, 0}}]").unwrap(),
      "IncidenceGraph[{{1, 0}, {1, 0}}]"
    );
    assert_eq!(
      interpret("IncidenceGraph[{{0.5, 1}, {1, 1}}]").unwrap(),
      "IncidenceGraph[{{0.5, 1}, {1, 1}}]"
    );
    assert_eq!(
      interpret(r#"IncidenceGraph["foo"]"#).unwrap(),
      "IncidenceGraph[foo]"
    );
  }
}

mod edge_rules_tests {
  use woxi::interpret;

  #[test]
  fn edges_as_rules() {
    assert_eq!(
      interpret("EdgeRules[Graph[{1 -> 2, 2 -> 3, UndirectedEdge[3, 4]}]]")
        .unwrap(),
      "{1 -> 2, 2 -> 3, 3 -> 4}"
    );
    // Undirected edges become rules too.
    assert_eq!(
      interpret(r#"EdgeRules[Graph[{"x" <-> "y"}]]"#).unwrap(),
      "{x -> y}"
    );
    assert_eq!(interpret("EdgeRules[Graph[{1, 2}, {}]]").unwrap(), "{}");
  }

  #[test]
  fn non_graph_emits_message() {
    assert_eq!(interpret("EdgeRules[{1, 2}]").unwrap(), "EdgeRules[{1, 2}]");
  }
}

mod kirchhoff_graph_tests {
  use woxi::interpret;

  // A symmetric Laplacian gives undirected edges from the upper triangle.
  #[test]
  fn symmetric_matrices() {
    assert_eq!(
      interpret(
        "EdgeList[KirchhoffGraph[{{2, -1, -1}, {-1, 1, 0}, {-1, 0, 1}}]]"
      )
      .unwrap(),
      "{1 \u{f3d4} 2, 1 \u{f3d4} 3}"
    );
    assert_eq!(
      interpret(
        "EdgeList[KirchhoffGraph[{{3, -1, -1, -1}, {-1, 1, 0, 0}, {-1, 0, 1, 0}, {-1, 0, 0, 1}}]]"
      )
      .unwrap(),
      "{1 \u{f3d4} 2, 1 \u{f3d4} 3, 1 \u{f3d4} 4}"
    );
    // -k means k parallel edges; the diagonal is not validated.
    assert_eq!(
      interpret("EdgeList[KirchhoffGraph[{{2, -2}, {-2, 2}}]]").unwrap(),
      "{1 \u{f3d4} 2, 1 \u{f3d4} 2}"
    );
    assert_eq!(
      interpret("EdgeList[KirchhoffGraph[{{1, -1}, {-1, 2}}]]").unwrap(),
      "{1 \u{f3d4} 2}"
    );
    assert_eq!(
      interpret("VertexList[KirchhoffGraph[{{0, 0}, {0, 0}}]]").unwrap(),
      "{1, 2}"
    );
  }

  // Non-symmetric matrices give directed edges, read row by row.
  #[test]
  fn directed_matrices() {
    assert_eq!(
      interpret(
        "EdgeList[KirchhoffGraph[{{1, -1, 0}, {0, 1, -1}, {-1, 0, 1}}]]"
      )
      .unwrap(),
      "{1 \u{f3d5} 2, 2 \u{f3d5} 3, 3 \u{f3d5} 1}"
    );
    assert_eq!(
      interpret("EdgeList[KirchhoffGraph[{{1, 0}, {-1, 1}}]]").unwrap(),
      "{2 \u{f3d5} 1}"
    );
  }

  #[test]
  fn named_vertices_and_options() {
    assert_eq!(
      interpret(
        r#"VertexList[KirchhoffGraph[{"a", "b"}, {{1, -1}, {-1, 1}}]]"#
      )
      .unwrap(),
      "{a, b}"
    );
    // Trailing Graph options pass through.
    assert_eq!(
      interpret(
        r#"EdgeList[KirchhoffGraph[{{1, -1}, {-1, 1}}, VertexLabels -> "Name"]]"#
      )
      .unwrap(),
      "{1 \u{f3d4} 2}"
    );
  }

  #[test]
  fn round_trips_with_kirchhoff_matrix() {
    assert_eq!(
      interpret(
        "Normal[KirchhoffMatrix[KirchhoffGraph[{{2, -1, -1}, {-1, 1, 0}, {-1, 0, 1}}]]]"
      )
      .unwrap(),
      "{{2, -1, -1}, {-1, 1, 0}, {-1, 0, 1}}"
    );
  }

  // Positive off-diagonal or real entries emit ::inv; non-square input
  // emits ::matsq — both echo the call.
  #[test]
  fn invalid_inputs() {
    assert_eq!(
      interpret("KirchhoffGraph[{{1, 1}, {-1, 1}}]").unwrap(),
      "KirchhoffGraph[{{1, 1}, {-1, 1}}]"
    );
    assert_eq!(
      interpret("KirchhoffGraph[{{1.5, -1.5}, {-1.5, 1.5}}]").unwrap(),
      "KirchhoffGraph[{{1.5, -1.5}, {-1.5, 1.5}}]"
    );
    assert_eq!(
      interpret("KirchhoffGraph[{{1, -1}, {-1, 1}, {0, 0}}]").unwrap(),
      "KirchhoffGraph[{{1, -1}, {-1, 1}, {0, 0}}]"
    );
    assert_eq!(
      interpret(r#"KirchhoffGraph["foo"]"#).unwrap(),
      "KirchhoffGraph[foo]"
    );
  }
}

mod find_fundamental_cycles_tests {
  use woxi::interpret;

  // One cycle per non-tree edge of the BFS spanning forest, in reverse
  // EdgeList order, closed by the non-tree edge in input orientation.
  // All values verified against wolframscript.
  #[test]
  fn fundamental_cycles() {
    assert_eq!(
      interpret("FindFundamentalCycles[Graph[{1 <-> 2, 2 <-> 3, 3 <-> 1}]]")
        .unwrap(),
      "{{3  1, 1  2, 2  3}}"
    );
    assert_eq!(
      interpret("FindFundamentalCycles[CompleteGraph[4]]").unwrap(),
      "{{4  1, 1  3, 3  4}, {4  1, 1  2, 2  4}, {3  1, 1  2, 2  3}}"
    );
    assert_eq!(
      interpret("FindFundamentalCycles[CycleGraph[5]]").unwrap(),
      "{{4  5, 5  1, 1  2, 2  3, 3  4}}"
    );
    // Non-root LCA.
    assert_eq!(
      interpret(
        "FindFundamentalCycles[Graph[{1 <-> 2, 2 <-> 3, 2 <-> 4, 3 <-> 4}]]"
      )
      .unwrap(),
      "{{4  2, 2  3, 3  4}}"
    );
    // Vertex order comes from first appearance, not sorting.
    assert_eq!(
      interpret("FindFundamentalCycles[Graph[{2 <-> 1, 1 <-> 3, 3 <-> 2}]]")
        .unwrap(),
      "{{3  2, 2  1, 1  3}}"
    );
    // Disconnected: global reverse edge order across components.
    assert_eq!(
      interpret(
        "FindFundamentalCycles[Graph[{1 <-> 2, 2 <-> 3, 3 <-> 1, 4 <-> 5, 5 <-> 6, 6 <-> 4}]]"
      )
      .unwrap(),
      "{{6  4, 4  5, 5  6}, {3  1, 1  2, 2  3}}"
    );
    // Bare edge lists, multi-edges, and self-loops.
    assert_eq!(
      interpret("FindFundamentalCycles[{1 <-> 2, 2 <-> 3, 3 <-> 1}]").unwrap(),
      "{{3  1, 1  2, 2  3}}"
    );
    assert_eq!(
      interpret("FindFundamentalCycles[Graph[{1 <-> 2, 1 <-> 2}]]").unwrap(),
      "{{2  1, 1  2}}"
    );
    assert_eq!(
      interpret("FindFundamentalCycles[Graph[{1 <-> 2, 1 <-> 1}]]").unwrap(),
      "{{1  1}}"
    );
    // Acyclic graphs give an empty list; options are accepted.
    assert_eq!(
      interpret("FindFundamentalCycles[Graph[{1 <-> 2, 2 <-> 3}]]").unwrap(),
      "{}"
    );
    assert_eq!(
      interpret(
        "FindFundamentalCycles[CycleGraph[3], VertexLabels -> \"Name\"]"
      )
      .unwrap(),
      "{{3  1, 1  2, 2  3}}"
    );
  }

  // Directed graphs emit `ngen`, non-graphs `graph`, non-option extras
  // `nonopt`, and zero arguments `argx` — all unevaluated.
  #[test]
  fn message_cases() {
    let r = woxi::interpret_with_stdout(
      "FindFundamentalCycles[Graph[{1 -> 2, 2 -> 3, 3 -> 1}]]",
    )
    .unwrap();
    assert_eq!(r.result, "FindFundamentalCycles[Graph[<3>, <3>]]");
    assert!(r.warnings.iter().any(|w| w.contains(
      "FindFundamentalCycles::ngen: The generalized FindFundamentalCycles[Graph[<3>, <3>]] is not implemented."
    )));

    let r = woxi::interpret_with_stdout("FindFundamentalCycles[5]").unwrap();
    assert_eq!(r.result, "FindFundamentalCycles[5]");
    assert!(r.warnings.iter().any(|w| w.contains(
      "FindFundamentalCycles::graph: A graph object is expected at position 1 in FindFundamentalCycles[5]."
    )));

    let r =
      woxi::interpret_with_stdout("FindFundamentalCycles[CycleGraph[3], 1]")
        .unwrap();
    assert_eq!(r.result, "FindFundamentalCycles[Graph[<3>, <3>], 1]");
    assert!(r.warnings.iter().any(|w| w.contains(
      "FindFundamentalCycles::nonopt: Options expected (instead of 1) beyond position 1 in FindFundamentalCycles[Graph[<3>, <3>], 1]. An option must be a rule or a list of rules."
    )));

    let r = woxi::interpret_with_stdout("FindFundamentalCycles[]").unwrap();
    assert_eq!(r.result, "FindFundamentalCycles[]");
    assert!(r.warnings.iter().any(|w| w.contains(
      "FindFundamentalCycles::argx: FindFundamentalCycles called with 0 arguments; 1 argument is expected."
    )));
  }
}

// GraphLinkEfficiency = 1 - MeanGraphDistance/EdgeCount (decoded from
// wolframscript's exact rationals). All outputs verified against
// wolframscript.
mod graph_link_efficiency {
  use super::*;

  #[test]
  fn connected_graphs() {
    assert_eq!(
      interpret("GraphLinkEfficiency[CycleGraph[3]]").unwrap(),
      "2/3"
    );
    assert_eq!(
      interpret("GraphLinkEfficiency[CycleGraph[5]]").unwrap(),
      "7/10"
    );
    assert_eq!(
      interpret("GraphLinkEfficiency[CompleteGraph[4]]").unwrap(),
      "5/6"
    );
    assert_eq!(
      interpret("GraphLinkEfficiency[PathGraph[Range[4]]]").unwrap(),
      "4/9"
    );
    assert_eq!(
      interpret("GraphLinkEfficiency[StarGraph[4]]").unwrap(),
      "1/2"
    );
  }

  #[test]
  fn disconnected_and_invalid() {
    // An infinite mean distance makes the efficiency -Infinity — also
    // for directed graphs that are not strongly connected.
    assert_eq!(
      interpret("GraphLinkEfficiency[Graph[{1 <-> 2, 3 <-> 4}]]").unwrap(),
      "-Infinity"
    );
    assert_eq!(
      interpret("GraphLinkEfficiency[Graph[{1 -> 2, 2 -> 3}]]").unwrap(),
      "-Infinity"
    );
    assert_eq!(
      interpret("GraphLinkEfficiency[x]").unwrap(),
      "GraphLinkEfficiency[x]"
    );
  }
}

mod directed_predicates_undirected_graph_and_hamiltonian_path {
  use super::*;

  // The graph predicates read directed edges too; a directed edge and its
  // reverse are two different edges, so neither makes the graph a multigraph.
  #[test]
  fn simple_graph_q_reads_directed_edges() {
    assert_eq!(
      interpret("SimpleGraphQ[Graph[{1 -> 2, 2 -> 3}]]").unwrap(),
      "True"
    );
    assert_eq!(
      interpret("SimpleGraphQ[Graph[{1 -> 2, 2 -> 1}]]").unwrap(),
      "True"
    );
    assert_eq!(
      interpret("SimpleGraphQ[Graph[{1 -> 2, 1 -> 2}]]").unwrap(),
      "False"
    );
    assert_eq!(interpret("SimpleGraphQ[Graph[{1 -> 1}]]").unwrap(), "False");
    // A mixed graph: the undirected edge and the arc are different edges.
    assert_eq!(
      interpret("SimpleGraphQ[Graph[{1 <-> 2, 1 -> 2}]]").unwrap(),
      "True"
    );
  }

  #[test]
  fn loop_free_and_planar_read_directed_edges() {
    assert_eq!(
      interpret("LoopFreeGraphQ[Graph[{1 -> 2}]]").unwrap(),
      "True"
    );
    assert_eq!(interpret("PlanarGraphQ[Graph[{1 -> 2}]]").unwrap(), "True");
  }

  // A digraph is a path when every vertex has at most one arc in and one out;
  // a directed cycle counts, as it does in the undirected case.
  #[test]
  fn path_graph_q_on_a_digraph() {
    assert_eq!(
      interpret("PathGraphQ[Graph[{1 -> 2, 2 -> 3}]]").unwrap(),
      "True"
    );
    assert_eq!(
      interpret("PathGraphQ[Graph[{2 -> 1, 2 -> 3}]]").unwrap(),
      "False"
    );
    assert_eq!(
      interpret("PathGraphQ[Graph[{1 -> 2, 2 -> 3, 3 -> 1}]]").unwrap(),
      "True"
    );
  }

  // A complete digraph needs both arcs of every pair.
  #[test]
  fn complete_graph_q_on_a_digraph() {
    assert_eq!(
      interpret("CompleteGraphQ[Graph[{1 -> 2, 2 -> 1}]]").unwrap(),
      "True"
    );
    assert_eq!(
      interpret("CompleteGraphQ[Graph[{1 -> 2}]]").unwrap(),
      "False"
    );
  }

  // UndirectedGraph lists the edges vertex by vertex, in-edges from later
  // vertices before out-edges; an undirected graph comes back as it was.
  #[test]
  fn undirected_graph_edge_order() {
    assert_eq!(
      interpret(
        "ToString[InputForm[{EdgeList[UndirectedGraph[Graph[{3 <-> 1, 2 <-> 1, 1 <-> 2}]]], \
          EdgeList[UndirectedGraph[Graph[{3 -> 1, 2 -> 1, 1 -> 1, 1 -> 2}]]], \
          EdgeList[UndirectedGraph[Graph[{3 -> 1, 2 <-> 1, 1 -> 3}]]], \
          EdgeList[UndirectedGraph[Graph[{c -> a, b -> a, a -> d}]]], \
          EdgeList[UndirectedGraph[Graph[{3 -> 1, 2 -> 1, 1 -> 3, 3 -> 2}]]]}]]"
      )
      .unwrap(),
      "{{UndirectedEdge[3, 1], UndirectedEdge[2, 1], UndirectedEdge[1, 2]}, \
       {UndirectedEdge[3, 1], UndirectedEdge[1, 2], UndirectedEdge[1, 1]}, \
       {UndirectedEdge[3, 1], UndirectedEdge[1, 2]}, \
       {UndirectedEdge[c, a], UndirectedEdge[a, b], UndirectedEdge[a, d]}, \
       {UndirectedEdge[3, 1], UndirectedEdge[3, 2], UndirectedEdge[1, 2]}}"
    );
    assert_eq!(
      interpret(
        "ToString[InputForm[EdgeList[UndirectedGraph[Graph[Range[6], {1 -> 6, 4 -> 1, \
           2 -> 1, 1 -> 3, 5 -> 2, 2 -> 4}]]]]]"
      )
      .unwrap(),
      "{UndirectedEdge[1, 2], UndirectedEdge[1, 4], UndirectedEdge[1, 3], \
       UndirectedEdge[1, 6], UndirectedEdge[2, 5], UndirectedEdge[2, 4]}"
    );
  }

  // UndirectedGraph drops the directions and the duplicates they leave.
  #[test]
  fn undirected_graph() {
    assert_eq!(
      interpret(
        "ToString[InputForm[EdgeList[UndirectedGraph[Graph[{1 -> 2, 2 -> 1}]]]]]"
      )
      .unwrap(),
      "{UndirectedEdge[1, 2]}"
    );
    assert_eq!(
      interpret(
        "ToString[InputForm[EdgeList[UndirectedGraph[Graph[{1 -> 2, 2 -> 3}]]]]]"
      )
      .unwrap(),
      "{UndirectedEdge[1, 2], UndirectedEdge[2, 3]}"
    );
    assert_eq!(
      interpret("VertexList[UndirectedGraph[Graph[{1 -> 2}]]]").unwrap(),
      "{1, 2}"
    );
    assert_eq!(
      interpret("UndirectedGraphQ[UndirectedGraph[Graph[{1 -> 2}]]]").unwrap(),
      "True"
    );
  }

  // FindHamiltonianPath reports the vertices of one path, or {} when the
  // graph has none.
  #[test]
  fn find_hamiltonian_path() {
    assert_eq!(
      interpret("FindHamiltonianPath[CycleGraph[4]]").unwrap(),
      "{1, 2, 3, 4}"
    );
    assert_eq!(
      interpret("FindHamiltonianPath[PathGraph[{1, 2, 3}]]").unwrap(),
      "{1, 2, 3}"
    );
    assert_eq!(
      interpret("FindHamiltonianPath[CompleteGraph[4]]").unwrap(),
      "{1, 2, 3, 4}"
    );
    assert_eq!(
      interpret("FindHamiltonianPath[Graph[{1 <-> 2, 3 <-> 4}]]").unwrap(),
      "{}"
    );
    // Directed edges are followed in their own direction only.
    assert_eq!(
      interpret("FindHamiltonianPath[Graph[{1 -> 2, 2 -> 3}]]").unwrap(),
      "{1, 2, 3}"
    );
  }

  #[test]
  fn find_hamiltonian_path_between_two_vertices() {
    assert_eq!(
      interpret("FindHamiltonianPath[Graph[{1 <-> 2, 2 <-> 3}], 1, 3]")
        .unwrap(),
      "{1, 2, 3}"
    );
    assert_eq!(
      interpret("FindHamiltonianPath[Graph[{1 <-> 2, 2 <-> 3}], 3, 1]")
        .unwrap(),
      "{3, 2, 1}"
    );
    // No Hamiltonian path starts at the middle vertex.
    assert_eq!(
      interpret("FindHamiltonianPath[Graph[{1 <-> 2, 2 <-> 3}], 2, 3]")
        .unwrap(),
      "{}"
    );
  }
}

/// The annotations a `Graph[vertices, edges, opts…]` carries: reading them
/// back, setting them, and the predicates over them.
mod graph_annotations {
  use super::*;

  #[test]
  fn vertices_can_be_renamed() {
    clear_state();
    for (code, expected) in [
      (
        "ToString[VertexList[VertexReplace[Graph[{1 <-> 2}], 1 -> 5]], InputForm]",
        "{5, 2}",
      ),
      (
        "ToString[EdgeList[VertexReplace[Graph[{1 <-> 2}], 1 -> 5]], InputForm]",
        "{UndirectedEdge[5, 2]}",
      ),
      (
        "ToString[VertexList[VertexReplace[Graph[{1 <-> 2, 2 <-> 3}], \
         {1 -> a, 3 -> c}]], InputForm]",
        "{a, 2, c}",
      ),
      (
        "ToString[EdgeList[VertexReplace[Graph[{1 -> 2}], 2 -> y]], InputForm]",
        "{DirectedEdge[1, y]}",
      ),
      // Renaming onto a vertex that is already there merges the two.
      (
        "ToString[VertexList[VertexReplace[Graph[{1 <-> 2, 2 <-> 3}], \
         {1 -> 3}]], InputForm]",
        "{3, 2}",
      ),
    ] {
      assert_eq!(
        interpret(&code.replace("         ", "")).unwrap(),
        expected,
        "{code}"
      );
    }
  }

  #[test]
  fn the_weight_predicates_see_what_the_graph_carries() {
    clear_state();
    for (code, expected) in [
      (
        "EdgeWeightedGraphQ[Graph[{1 <-> 2}, EdgeWeight -> {5}]]",
        "True",
      ),
      ("EdgeWeightedGraphQ[Graph[{1 <-> 2}]]", "False"),
      (
        "VertexWeightedGraphQ[Graph[{1 <-> 2}, VertexWeight -> {1, 2}]]",
        "True",
      ),
      (
        "VertexWeightedGraphQ[Graph[{1 <-> 2}, EdgeWeight -> {5}]]",
        "False",
      ),
    ] {
      assert_eq!(interpret(code).unwrap(), expected, "{code}");
    }
  }

  #[test]
  fn annotations_are_read_by_graph_or_by_item() {
    clear_state();
    const G: &str = "Graph[{1 <-> 2, 2 <-> 3}, EdgeWeight -> {5, 7}]";
    for (code, expected) in [
      (
        format!("ToString[Options[{G}], InputForm]"),
        "{EdgeWeight -> {5, 7}}",
      ),
      (
        format!("ToString[Options[{G}, EdgeWeight], InputForm]"),
        "{EdgeWeight -> {5, 7}}",
      ),
      (
        "ToString[Options[Graph[{1 <-> 2}]], InputForm]".to_string(),
        "{}",
      ),
      (
        format!("ToString[AnnotationValue[{G}, EdgeWeight], InputForm]"),
        "{5, 7}",
      ),
      // An item names one of the values.
      (
        format!("AnnotationValue[{{{G}, 2 <-> 3}}, EdgeWeight]"),
        "7",
      ),
      (format!("PropertyValue[{{{G}, 2 <-> 3}}, EdgeWeight]"), "7"),
      (format!("PropertyValue[{{{G}, 1 <-> 2}}, EdgeWeight]"), "5"),
      (
        "PropertyValue[{Graph[{1 <-> 2}, VertexWeight -> {3, 4}], 1}, \
         VertexWeight]"
          .to_string(),
        "3",
      ),
      // A property the graph does not carry, or an item it does not hold.
      (
        format!("AnnotationValue[{{{G}, 1}}, VertexWeight]"),
        "$Failed",
      ),
      (
        format!("PropertyValue[{{{G}, 5 <-> 6}}, EdgeWeight]"),
        "$Failed",
      ),
    ] {
      assert_eq!(
        interpret(&code.replace("         ", "")).unwrap(),
        expected,
        "{code}"
      );
    }
  }

  #[test]
  fn set_property_accepts_a_list_of_rules() {
    clear_state();
    assert_eq!(
      interpret(
        "g = SetProperty[Graph[{1 <-> 2, 2 <-> 3}], \
         {VertexLabels -> \"Name\", EdgeStyle -> Red}]; \
         {GraphQ[g], Length[EdgeList[g]], Sort[Keys[Options[g]]]}"
          .replace("         ", "")
          .as_str()
      )
      .unwrap(),
      "{True, 2, {EdgeStyle, VertexLabels}}"
    );
    assert_eq!(
      interpret("Head[GraphPlot[SetProperty[HararyGraph[3, 9], {VertexLabels -> \"Name\"}]]]")
        .unwrap(),
      "Graphics"
    );
  }

  #[test]
  fn a_property_can_be_set_on_an_edge() {
    clear_state();
    assert_eq!(
      interpret(
        "EdgeWeightedGraphQ[SetProperty[{Graph[{1 <-> 2}], 1 <-> 2}, \
         EdgeWeight -> 7]]"
          .replace("         ", "")
          .as_str()
      )
      .unwrap(),
      "True"
    );
    assert_eq!(
      interpret(
        "ToString[Options[SetProperty[{Graph[{1 <-> 2}], 1 <-> 2}, \
         EdgeWeight -> 7]], InputForm]"
          .replace("         ", "")
          .as_str()
      )
      .unwrap(),
      "{EdgeWeight -> {7}}"
    );
    assert_eq!(
      interpret(
        "ToString[EdgeList[SetProperty[{Graph[{1 <-> 2}], 1 <-> 2}, \
         EdgeWeight -> 7]], InputForm]"
          .replace("         ", "")
          .as_str()
      )
      .unwrap(),
      "{UndirectedEdge[1, 2]}"
    );
  }

  #[test]
  fn a_style_set_on_one_vertex_keeps_the_others_style() {
    clear_state();
    // A style for one vertex is a `vertex -> style` rule, and the value
    // the graph gave every vertex stays, bare, for the others.
    assert_eq!(
      interpret(
        "ToString[Options[SetProperty[{Graph[{1, 2, 3}, {1 -> 2, 2 -> 3}, \
         VertexStyle -> Blue, VertexSize -> {\"Scaled\", 0.01}], 2}, \
         {VertexStyle -> Red, VertexSize -> {\"Scaled\", 0.04}}]], InputForm]"
          .replace("         ", "")
          .as_str()
      )
      .unwrap(),
      "{VertexSize -> {{\"Scaled\", 0.01}, 2 -> {\"Scaled\", 0.04}}, \
       VertexStyle -> {RGBColor[0, 0, 1], 2 -> RGBColor[1, 0, 0]}}"
    );
    // Setting the vertex again replaces its rule.
    assert_eq!(
      interpret("g = SetProperty[{Graph[{1, 2, 3}, {1 -> 2, 2 -> 3}, VertexStyle -> Blue], 2}, VertexStyle -> Red]; ToString[Options[SetProperty[{g, 2}, VertexStyle -> Green]], InputForm]").unwrap(),
      "{VertexStyle -> {RGBColor[0, 0, 1], 2 -> RGBColor[0, 1, 0]}}"
    );
    // Every rule of a list names the same vertex.
    assert_eq!(
      interpret(
        "ToString[Options[SetProperty[{Graph[{1 -> 2, 2 -> 3}], 3}, \
         {VertexStyle -> Red, VertexShapeFunction -> \"Star\"}]], InputForm]"
          .replace("         ", "")
          .as_str()
      )
      .unwrap(),
      "{VertexShapeFunction -> {3 -> \"Star\"}, VertexStyle -> {3 -> RGBColor[1, 0, 0]}}"
    );
    // Setting it again replaces that vertex's rule.
    assert_eq!(
      interpret(
        "ToString[Options[SetProperty[{SetProperty[{Graph[{1 -> 2}], 1}, \
         VertexStyle -> Red], 1}, VertexStyle -> Green]], InputForm]"
          .replace("         ", "")
          .as_str()
      )
      .unwrap(),
      "{VertexStyle -> {1 -> RGBColor[0, 1, 0]}}"
    );
  }

  #[test]
  fn a_style_set_on_one_vertex_is_drawn_on_that_vertex_only() {
    clear_state();
    let svg = interpret(
      "ExportString[SetProperty[{Graph[{1, 2, 3}, {1 -> 2, 2 -> 3}, \
       VertexStyle -> Blue], 2}, VertexStyle -> Red], \"SVG\"]"
        .replace("       ", "")
        .as_str(),
    )
    .unwrap();
    assert_eq!(svg.matches("fill=\"rgb(255,0,0)\"").count(), 1, "{svg}");
    assert_eq!(svg.matches("fill=\"rgb(0,0,255)\"").count(), 2, "{svg}");
  }

  #[test]
  fn annotated_vertices_are_the_vertices_they_wrap() {
    clear_state();
    // `Tooltip`, `Labeled` and `Style` only annotate a vertex.
    assert_eq!(
      interpret(
        "ToString[VertexList[Graph[{Tooltip[1, \"a\"], Labeled[2, \"b\"], \
         Style[3, Red]}, {1 -> 2, 2 -> 3}]], InputForm]"
          .replace("         ", "")
          .as_str()
      )
      .unwrap(),
      "{1, 2, 3}"
    );
    assert_eq!(
      interpret(
        "MemberQ[VertexList[Graph[Tooltip[#, #] & /@ {1, 2}, {1 -> 2}]], 1]"
      )
      .unwrap(),
      "True"
    );
    // A property set on such a vertex finds it.
    assert_eq!(
      interpret(
        "ToString[Options[SetProperty[{Graph[Tooltip[#, #] & /@ {1, 2}, \
         {1 -> 2}], 2}, VertexStyle -> Red]], InputForm]"
          .replace("         ", "")
          .as_str()
      )
      .unwrap(),
      "{VertexStyle -> {2 -> RGBColor[1, 0, 0]}}"
    );
  }

  #[test]
  fn absolute_vertex_coordinates_are_the_graph_layout() {
    clear_state();
    assert_eq!(
      interpret(
        "AbsoluteOptions[Graph[{1 -> 2, 2 -> 3}, \
         VertexCoordinates -> {{0, 0}, {1, 0}, {1, 1}}], VertexCoordinates]"
          .replace("         ", "")
          .as_str()
      )
      .unwrap(),
      "{VertexCoordinates -> {{0, 0}, {1, 0}, {1, 1}}}"
    );
    assert_eq!(
      interpret(
        "g = Graph[{1 -> 2, 2 -> 3, 3 -> 1}]; \
         (VertexCoordinates /. AbsoluteOptions[g, VertexCoordinates]) \
         === GraphEmbedding[g]"
          .replace("         ", "")
          .as_str()
      )
      .unwrap(),
      "True"
    );
  }

  #[test]
  fn the_property_list_grows_with_what_the_graph_carries() {
    clear_state();
    assert_eq!(
      interpret("ToString[PropertyList[Graph[{1 <-> 2}]], InputForm]").unwrap(),
      "{GraphHighlight, GraphHighlightStyle, GraphLayout, GraphStyle, \
       EdgeShapeFunction, EdgeStyle, VertexCoordinates, VertexShapeFunction, \
       VertexShape, VertexSize, VertexStyle}"
        .replace("       ", "")
    );
    // A graph carrying one of its own lists the whole set alphabetically.
    assert_eq!(
      interpret(
        "ToString[PropertyList[Graph[{1 <-> 2}, EdgeWeight -> {5}]], InputForm]"
      )
      .unwrap(),
      "{EdgeShapeFunction, EdgeStyle, EdgeWeight, GraphHighlight, \
       GraphHighlightStyle, GraphLayout, GraphStyle, VertexCoordinates, \
       VertexShape, VertexShapeFunction, VertexSize, VertexStyle}"
        .replace("       ", "")
    );
  }

  /// The graph the annotation tests below read from: two of its three
  /// vertices are labeled, one vertex is styled and one of its two edges is.
  const ANNOTATED: &str = "Graph[{1 -> 2, 2 -> 3}, \
     VertexLabels -> {1 -> \"a\", 2 -> \"b\"}, \
     EdgeStyle -> {DirectedEdge[1, 2] -> Red}, VertexStyle -> {1 -> Blue}]";

  /// The same graph with a single label, so that every annotation it carries
  /// names exactly one item.
  const LABELED: &str = "Graph[{1 -> 2, 2 -> 3}, \
     VertexLabels -> {1 -> \"a\"}, \
     EdgeStyle -> {DirectedEdge[1, 2] -> Red}]";

  #[test]
  fn an_item_annotation_reads_back_as_its_bare_value() {
    clear_state();
    for (code, expected) in [
      // The item named by a rule takes the value the rule gives it, not the
      // rule itself.
      (
        format!("AnnotationValue[{{{ANNOTATED}, 1}}, VertexLabels]"),
        "\"a\"",
      ),
      (
        format!("AnnotationValue[{{{ANNOTATED}, 2}}, VertexLabels]"),
        "\"b\"",
      ),
      (
        format!("AnnotationValue[{{{ANNOTATED}, 1}}, VertexStyle]"),
        "RGBColor[0, 0, 1]",
      ),
      (
        format!(
          "AnnotationValue[{{{ANNOTATED}, DirectedEdge[1, 2]}}, EdgeStyle]"
        ),
        "RGBColor[1, 0, 0]",
      ),
      // A list of items reads a value for each of them.
      (
        format!("AnnotationValue[{{{ANNOTATED}, {{1, 2}}}}, VertexLabels]"),
        "{\"a\", \"b\"}",
      ),
      // An annotation every item of that kind offers falls back to its own
      // default; one only some items carry has nothing to fall back on.
      (
        format!("AnnotationValue[{{{ANNOTATED}, 3}}, VertexStyle]"),
        "Automatic",
      ),
      (
        format!(
          "AnnotationValue[{{{ANNOTATED}, DirectedEdge[2, 3]}}, EdgeStyle]"
        ),
        "Automatic",
      ),
      (
        format!("AnnotationValue[{{{ANNOTATED}, 3}}, VertexLabels]"),
        "$Failed",
      ),
      (
        format!(
          "AnnotationValue[{{{ANNOTATED}, DirectedEdge[2, 3]}}, EdgeLabels]"
        ),
        "$Failed",
      ),
      // An annotation of the wrong kind, or an item the graph does not hold.
      (
        format!("AnnotationValue[{{{ANNOTATED}, 1}}, EdgeStyle]"),
        "$Failed",
      ),
      (
        format!("AnnotationValue[{{{ANNOTATED}, 99}}, VertexStyle]"),
        "$Failed",
      ),
      // Whole-graph reads give the option's default when it is unset.
      (
        format!("AnnotationValue[{ANNOTATED}, GraphLayout]"),
        "Automatic",
      ),
      (
        format!("AnnotationValue[{ANNOTATED}, VertexWeight]"),
        "Automatic",
      ),
      (format!("AnnotationValue[{ANNOTATED}, EdgeLabels]"), "None"),
      (
        format!("AnnotationValue[{ANNOTATED}, GraphHighlight]"),
        "{}",
      ),
    ] {
      let code = format!("ToString[{code}, InputForm]");
      assert_eq!(interpret(&code).unwrap(), expected, "{code}");
    }
  }

  #[test]
  fn annotation_keys_list_what_the_graph_or_one_item_offers() {
    clear_state();
    const BASE_VERTEX: &str = "{VertexCoordinates, VertexShapeFunction, \
       VertexShape, VertexSize, VertexStyle}";
    const SORTED_VERTEX: &str = "{VertexCoordinates, VertexShape, \
       VertexShapeFunction, VertexSize, VertexStyle}";
    for (code, expected) in [
      // A whole-graph read lists the same annotations PropertyList does.
      (
        format!("AnnotationKeys[{ANNOTATED}]"),
        "{GraphHighlight, GraphHighlightStyle, GraphLayout, GraphStyle, \
         EdgeShapeFunction, EdgeStyle, VertexCoordinates, \
         VertexShapeFunction, VertexShape, VertexSize, VertexStyle}"
          .to_string(),
      ),
      // An annotation the graph sets for an item joins that item's list.
      (
        format!("AnnotationKeys[{{{ANNOTATED}, 1}}]"),
        "{VertexCoordinates, VertexLabels, VertexShape, VertexShapeFunction, \
         VertexSize, VertexStyle}"
          .to_string(),
      ),
      // One it sets for other items only does not.
      (
        format!("AnnotationKeys[{{{ANNOTATED}, 3}}]"),
        SORTED_VERTEX.to_string(),
      ),
      (
        format!("AnnotationKeys[{{{ANNOTATED}, DirectedEdge[1, 2]}}]"),
        "{EdgeShapeFunction, EdgeStyle}".to_string(),
      ),
      // A graph that carries nothing about its items keeps wolframscript's
      // own order; one that carries anything lists them alphabetically.
      (
        "AnnotationKeys[{Graph[{1 -> 2, 2 -> 3}], 1}]".to_string(),
        BASE_VERTEX.to_string(),
      ),
      (
        "AnnotationKeys[{Graph[{1 -> 2, 2 -> 3}, EdgeWeight -> {5, 7}], 1}]"
          .to_string(),
        SORTED_VERTEX.to_string(),
      ),
      (
        "AnnotationKeys[{Graph[{1 -> 2, 2 -> 3}], DirectedEdge[1, 2]}]"
          .to_string(),
        "{EdgeShapeFunction, EdgeStyle}".to_string(),
      ),
      // A list of items gives a list of key lists.
      (
        "AnnotationKeys[{Graph[{1 -> 2, 2 -> 3}], {1, 2}}]".to_string(),
        format!("{{{BASE_VERTEX}, {BASE_VERTEX}}}").replace("       ", ""),
      ),
      // Only a weight extends the whole-graph list — a label does not.
      (
        "AnnotationKeys[Graph[{1 -> 2}, VertexLabels -> {1 -> \"a\"}]]"
          .to_string(),
        "{GraphHighlight, GraphHighlightStyle, GraphLayout, GraphStyle, \
         EdgeShapeFunction, EdgeStyle, VertexCoordinates, \
         VertexShapeFunction, VertexShape, VertexSize, VertexStyle}"
          .to_string(),
      ),
    ] {
      let code = format!("ToString[{code}, InputForm]");
      assert_eq!(
        interpret(&code).unwrap(),
        expected.replace("         ", "").replace("       ", ""),
        "{code}"
      );
    }
  }

  #[test]
  fn annotation_delete_drops_a_whole_key_or_one_items_share_of_it() {
    clear_state();
    for (code, expected) in [
      // Without a key every annotation goes.
      (format!("Options[AnnotationDelete[{LABELED}]]"), "{}"),
      // With one only that key does; the rest keep their values.
      (
        format!("Options[AnnotationDelete[{LABELED}, VertexLabels]]"),
        "{EdgeStyle -> {DirectedEdge[1, 2] -> RGBColor[1, 0, 0]}}",
      ),
      (
        format!(
          "Options[AnnotationDelete[{LABELED}, {{VertexLabels, EdgeStyle}}]]"
        ),
        "{}",
      ),
      // A key the graph does not carry leaves it alone.
      (
        "Options[AnnotationDelete[Graph[{1 -> 2}], VertexStyle]]".to_string(),
        "{}",
      ),
      // Naming an item takes only that item's share, and drops the key once
      // nothing is left of it.
      (
        format!("Options[AnnotationDelete[{{{ANNOTATED}, 1}}, VertexLabels]]"),
        "{EdgeStyle -> {DirectedEdge[1, 2] -> RGBColor[1, 0, 0]}, \
         VertexLabels -> {2 -> \"b\"}, VertexStyle -> {1 -> RGBColor[0, 0, 1]}}",
      ),
      (
        format!("Options[AnnotationDelete[{{{ANNOTATED}, 1}}]]"),
        "{EdgeStyle -> {DirectedEdge[1, 2] -> RGBColor[1, 0, 0]}, \
         VertexLabels -> {2 -> \"b\"}}",
      ),
      (
        format!(
          "Options[AnnotationDelete[{{{LABELED}, DirectedEdge[1, 2]}}, \
           EdgeStyle]]"
        ),
        "{VertexLabels -> {1 -> \"a\"}}",
      ),
      // An annotation that spells out a value per item resets that item's
      // slot to the default weight rather than losing the key.
      (
        "Options[AnnotationDelete[{Graph[{1 <-> 2, 2 <-> 3}, \
         EdgeWeight -> {5, 7}], 1 <-> 2}, EdgeWeight]]"
          .to_string(),
        "{EdgeWeight -> {1, 7}}",
      ),
      // The graph itself is untouched.
      (
        format!("VertexList[AnnotationDelete[{ANNOTATED}]]"),
        "{1, 2, 3}",
      ),
      (format!("Head[AnnotationDelete[{ANNOTATED}]]"), "Graph"),
    ] {
      let code =
        format!("ToString[{}, InputForm]", code.replace("           ", ""));
      assert_eq!(
        interpret(&code).unwrap(),
        expected.replace("         ", ""),
        "{code}"
      );
    }
  }

  #[test]
  fn graph_options_are_named_in_alphabetical_order() {
    clear_state();
    assert_eq!(
      interpret(&format!("ToString[Options[{LABELED}], InputForm]")).unwrap(),
      "{EdgeStyle -> {DirectedEdge[1, 2] -> RGBColor[1, 0, 0]}, \
       VertexLabels -> {1 -> \"a\"}}"
        .replace("       ", "")
    );
  }

  #[test]
  fn every_edge_of_a_tagged_graph_carries_a_tag() {
    clear_state();
    assert_eq!(
      interpret(
        "ToString[EdgeList[EdgeTaggedGraph[{1 <-> 2, 2 <-> 3}]], InputForm]"
      )
      .unwrap(),
      "{UndirectedEdge[1, 2, 1], UndirectedEdge[2, 3, 1]}"
    );
    // An edge written with a tag keeps it.
    assert_eq!(
      interpret(
        "ToString[EdgeTags[EdgeTaggedGraph[{UndirectedEdge[1, 2, \"a\"], \
         2 <-> 3}]], InputForm]"
          .replace("         ", "")
          .as_str()
      )
      .unwrap(),
      "{\"a\", 1}"
    );
    assert_eq!(
      interpret("ToString[EdgeTags[Graph[{1 <-> 2}]], InputForm]").unwrap(),
      "{}"
    );
    assert_eq!(
      interpret("EdgeTaggedGraphQ[EdgeTaggedGraph[{1 <-> 2}]]").unwrap(),
      "True"
    );
    assert_eq!(
      interpret("EdgeTaggedGraphQ[Graph[{1 <-> 2}]]").unwrap(),
      "False"
    );
    assert_eq!(
      interpret(
        "ToString[VertexList[EdgeTaggedGraph[{1 <-> 2, 2 <-> 3}]], \
       InputForm]"
          .replace("       ", "")
          .as_str()
      )
      .unwrap(),
      "{1, 2, 3}"
    );
  }
}

// Wolfram's own documentation states that every graph query/analysis
// function below accepts either a `Graph[...]` object or a bare list of
// edges for its first argument ("g can be a graph or a list of edges").
// Woxi already normalized `Graph[{a -> b, ...}]` (a single-argument Graph
// constructor) into the canonical `Graph[vertices, edges]` form; these
// functions just weren't reusing that normalization when the `Graph[...]`
// wrapper was missing entirely, so a bare edge list fell through to
// "unevaluated" instead.
mod bare_edge_list_argument {
  use super::*;

  #[test]
  fn vertex_and_edge_list_accept_bare_edges() {
    assert_eq!(
      interpret("VertexList[{1 -> 2, 2 -> 3, 3 -> 1}]").unwrap(),
      "{1, 2, 3}"
    );
    assert_eq!(
      interpret("VertexCount[{1 -> 2, 2 -> 3, 3 -> 1}]").unwrap(),
      "3"
    );
    assert_eq!(
      interpret("EdgeCount[{1 -> 2, 2 -> 3, 3 -> 1}]").unwrap(),
      "3"
    );
  }

  #[test]
  fn centrality_measures_accept_bare_edges() {
    // Matches the Graph[...]-wrapped result exactly (this is a shorthand
    // for the same graph, not a different computation).
    let wrapped =
      interpret("ClosenessCentrality[Graph[{1 -> 2, 2 -> 3, 3 -> 1}]]")
        .unwrap();
    let bare =
      interpret("ClosenessCentrality[{1 -> 2, 2 -> 3, 3 -> 1}]").unwrap();
    assert_eq!(bare, wrapped);
    assert_eq!(
      interpret("Round[ClosenessCentrality[{1 -> 2, 2 -> 3, 3 -> 1}], 10^-6]")
        .unwrap(),
      "{666667/1000000, 666667/1000000, 666667/1000000}"
    );

    assert_eq!(
      interpret("Round[PageRankCentrality[{1 -> 2, 2 -> 3, 3 -> 1}], 10^-6]")
        .unwrap(),
      "{333333/1000000, 333333/1000000, 333333/1000000}"
    );
    assert_eq!(
      interpret("DegreeCentrality[{1 -> 2, 2 -> 3, 3 -> 1}]").unwrap(),
      "{2, 2, 2}"
    );
  }

  #[test]
  fn undirected_bare_edges_also_normalize() {
    assert_eq!(
      interpret("VertexList[{1 <-> 2, 2 <-> 3}]").unwrap(),
      "{1, 2, 3}"
    );
  }

  #[test]
  fn non_edge_bare_list_still_falls_through_unevaluated() {
    // {1, 2, 3} isn't a list of edges, so it must not be silently coerced
    // into a graph on 3 vertices with no edges.
    assert_eq!(
      interpret("VertexCount[{1, 2, 3}]").unwrap(),
      "VertexCount[{1, 2, 3}]"
    );
  }
}

mod topological_sort {
  use super::*;

  #[test]
  fn linear_chain() {
    let result =
      interpret("TopologicalSort[Graph[{1 -> 2, 2 -> 3, 3 -> 4}]]").unwrap();
    assert_eq!(result, "{1, 2, 3, 4}");
  }

  #[test]
  fn diamond_shape() {
    // Every directed edge u -> v must have u appear before v.
    let result =
      interpret("TopologicalSort[Graph[{1 -> 2, 1 -> 3, 2 -> 4, 3 -> 4}]]")
        .unwrap();
    assert_eq!(result, "{1, 3, 2, 4}");
  }

  #[test]
  fn independent_chains_in_depth_first_order() {
    let result = interpret("TopologicalSort[Graph[{1 -> 2, 3 -> 4}]]").unwrap();
    assert_eq!(result, "{3, 4, 1, 2}");
  }

  #[test]
  fn sole_successor_follows_directly() {
    // A vertex whose only successor has no other predecessor is directly
    // followed by it, as in every order wolframscript gives.
    let result = interpret(
      "TopologicalSort[Graph[{a, b, c, x, y, z}, \
       {a -> x, b -> y, c -> z, x -> b, y -> c}]]",
    )
    .unwrap();
    assert_eq!(result, "{a, x, b, y, c, z}");
    let result = interpret(
      "Partition[TopologicalSort[Graph[{n1, n2, n3, v1, v2, v3}, \
       {n1 -> v1, n2 -> v2, n3 -> v3, v1 -> n3, v2 -> n3}]], 2]",
    )
    .unwrap();
    assert_eq!(result, "{{n2, v2}, {n1, v1}, {n3, v3}}");
  }

  #[test]
  fn isolated_vertex_included() {
    let result =
      interpret("TopologicalSort[Graph[{1, 2, 3}, {1 -> 3}]]").unwrap();
    assert_eq!(result, "{2, 1, 3}");
  }

  #[test]
  fn cyclic_graph_stays_unevaluated() {
    // A cycle has no topological order, matching WL's failure behavior.
    let result =
      interpret("TopologicalSort[Graph[{1 -> 2, 2 -> 3, 3 -> 1}]]").unwrap();
    assert_eq!(result, "TopologicalSort[Graph[<3>, <3>]]");
  }

  #[test]
  fn self_loop_stays_unevaluated() {
    let result = interpret("TopologicalSort[Graph[{1 -> 1, 1 -> 2}]]").unwrap();
    assert!(result.starts_with("TopologicalSort["));
  }

  #[test]
  fn accepts_bare_edge_list() {
    assert_eq!(
      interpret("TopologicalSort[{1 -> 2, 2 -> 3}]").unwrap(),
      "{1, 2, 3}"
    );
  }

  #[test]
  fn undirected_graph_stays_unevaluated() {
    // TopologicalSort is only defined for a DAG; an undirected edge can't
    // be oriented, so it must not be silently dropped and treated as no
    // constraint at all.
    let result =
      interpret("TopologicalSort[Graph[{1 <-> 2, 2 <-> 3}]]").unwrap();
    assert!(result.starts_with("TopologicalSort["));
  }

  #[test]
  fn mixed_directed_and_undirected_stays_unevaluated() {
    let result =
      interpret("TopologicalSort[Graph[{1 -> 2, 2 <-> 3}]]").unwrap();
    assert!(result.starts_with("TopologicalSort["));
  }
}

// GraphData backs itself with a self-contained slice of the Wolfram
// Knowledgebase graph atlas (see src/functions/graph_data.rs) rather than the
// full ~12500-entry enumeration. Everything it does carry uses Wolfram's own
// names, vertex labeling and edge order, so the two agree entry for entry.
mod graph_data {
  use super::*;

  // The icosahedron and dodecahedron skeletons, in the Knowledgebase's
  // vertex labeling (Demonstration GolayCode builds a code from the
  // icosahedral adjacency matrix).
  #[test]
  fn platonic_skeletons() {
    assert_eq!(
      interpret(
        "{Normal[GraphData[\"IcosahedralGraph\", \"AdjacencyMatrix\"]][[{1, 12}]], \
          VertexDegree[GraphData[\"DodecahedralGraph\"]] // Union, \
          EdgeCount /@ {GraphData[\"IcosahedralGraph\"], GraphData[\"DodecahedralGraph\"]}, \
          GraphData[\"IcosahedralGraph\", \"Name\"]}"
      )
      .unwrap(),
      "{{{0, 0, 1, 0, 1, 1, 0, 0, 1, 1, 0, 0}, {0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 0}}, \
       {3}, {30, 30}, icosahedral graph}"
    );
  }

  #[test]
  fn no_args_lists_known_names() {
    assert_eq!(
      interpret("MemberQ[GraphData[], \"PetersenGraph\"]").unwrap(),
      "True"
    );
    // Woxi used to invent `"CompleteGraphK4"`, `"CycleGraphC6"` and friends
    // for the parametrized families. Wolfram has no such names — they are
    // spelled `{"Complete", 4}` and `{"Cycle", 6}` — so listing them made
    // `MemberQ[GraphData[], …]` answer True where wolframscript answers
    // False.
    assert_eq!(
      interpret("MemberQ[GraphData[], \"CompleteGraphK4\"]").unwrap(),
      "False"
    );
    assert_eq!(
      interpret("MemberQ[GraphData[], \"CycleGraphC6\"]").unwrap(),
      "False"
    );
    assert_eq!(
      interpret("MemberQ[GraphData[], \"UtilityGraph\"]").unwrap(),
      "True"
    );
  }

  #[test]
  fn no_args_has_no_duplicate_names() {
    assert_eq!(
      interpret("Length[GraphData[]] == Length[Union[GraphData[]]]").unwrap(),
      "True"
    );
  }

  #[test]
  fn named_graph_returns_graph_object() {
    assert_eq!(
      interpret("Head[GraphData[\"PetersenGraph\"]]").unwrap(),
      "Graph"
    );
    assert_eq!(
      interpret("Head[GraphData[{\"Complete\", 5}]]").unwrap(),
      "Graph"
    );
  }

  #[test]
  fn vertex_and_edge_count_properties() {
    assert_eq!(
      interpret("GraphData[\"PetersenGraph\", \"VertexCount\"]").unwrap(),
      "10"
    );
    assert_eq!(
      interpret("GraphData[\"PetersenGraph\", \"EdgeCount\"]").unwrap(),
      "15"
    );
    assert_eq!(
      interpret("GraphData[{\"Complete\", 4}, \"VertexCount\"]").unwrap(),
      "4"
    );
    assert_eq!(
      interpret("GraphData[{\"Complete\", 4}, \"EdgeCount\"]").unwrap(),
      "6"
    );
    assert_eq!(
      interpret("GraphData[{\"Cycle\", 6}, \"VertexCount\"]").unwrap(),
      "6"
    );
    assert_eq!(
      interpret("GraphData[{\"Cycle\", 6}, \"EdgeCount\"]").unwrap(),
      "6"
    );
  }

  #[test]
  fn edge_count_matches_vertex_count_and_edge_rules_for_every_graph() {
    // Every carried graph's VertexCount/EdgeCount/EdgeRules stay consistent
    // with the underlying Graph[...] object.
    let result = interpret(
      "AllTrue[GraphData[], (GraphData[#, \"EdgeCount\"] == \
       Length[GraphData[#, \"EdgeRules\"]] && \
       VertexCount[GraphData[#]] == GraphData[#, \"VertexCount\"] && \
       EdgeCount[GraphData[#]] == GraphData[#, \"EdgeCount\"]) &]",
    )
    .unwrap();
    assert_eq!(result, "True");
  }

  // Vertex labeling follows Wolfram's, so the edge rules match rule for
  // rule — including the ones that are *not* the obvious labeling: the
  // Petersen graph's outer cycle is not 1-2-3-4-5, a star's hub is its
  // *last* vertex, and a cycle's wrap-around edge sorts second.
  #[test]
  fn edge_rules_follow_wolframs_vertex_labeling() {
    assert_eq!(
      interpret("GraphData[{\"Complete\", 4}, \"EdgeRules\"]").unwrap(),
      "{1 -> 2, 1 -> 3, 1 -> 4, 2 -> 3, 2 -> 4, 3 -> 4}"
    );
    assert_eq!(
      interpret("GraphData[{\"Cycle\", 6}, \"EdgeRules\"]").unwrap(),
      "{1 -> 2, 1 -> 6, 2 -> 3, 3 -> 4, 4 -> 5, 5 -> 6}"
    );
    assert_eq!(
      interpret("GraphData[{\"Star\", 5}, \"EdgeRules\"]").unwrap(),
      "{1 -> 5, 2 -> 5, 3 -> 5, 4 -> 5}"
    );
    assert_eq!(
      interpret("GraphData[{\"Wheel\", 5}, \"EdgeRules\"]").unwrap(),
      "{1 -> 2, 1 -> 4, 1 -> 5, 2 -> 3, 2 -> 5, 3 -> 4, 3 -> 5, 4 -> 5}"
    );
    assert_eq!(
      interpret("GraphData[{\"CompleteBipartite\", {2, 4}}, \"EdgeRules\"]")
        .unwrap(),
      "{1 -> 3, 1 -> 4, 1 -> 5, 1 -> 6, 2 -> 3, 2 -> 4, 2 -> 5, 2 -> 6}"
    );
    assert_eq!(
      interpret("GraphData[\"PetersenGraph\", \"EdgeRules\"]").unwrap(),
      "{1 -> 3, 1 -> 4, 1 -> 6, 2 -> 4, 2 -> 5, 2 -> 7, 3 -> 5, 3 -> 8, \
       4 -> 9, 5 -> 10, 6 -> 7, 6 -> 10, 7 -> 8, 8 -> 9, 9 -> 10}"
    );
  }

  // A named entity that *is* a family member is the very same graph, so the
  // two spellings can never drift apart.
  #[test]
  fn named_aliases_agree_with_their_parametrized_spelling() {
    assert_eq!(
      interpret(
        "GraphData[\"TetrahedralGraph\", \"EdgeRules\"] == \
         GraphData[{\"Complete\", 4}, \"EdgeRules\"]"
      )
      .unwrap(),
      "True"
    );
    assert_eq!(
      interpret(
        "GraphData[\"UtilityGraph\", \"EdgeRules\"] == \
         GraphData[{\"CompleteBipartite\", {3, 3}}, \"EdgeRules\"]"
      )
      .unwrap(),
      "True"
    );
    assert_eq!(
      interpret("GraphData[\"SquareGraph\", \"EdgeRules\"]").unwrap(),
      "{1 -> 2, 1 -> 4, 2 -> 3, 3 -> 4}"
    );
  }

  // "Name" is the human-readable description (with Wolfram's U+2010 hyphen
  // in the size prefix), "StandardName" the canonical entity — which for a
  // spec Wolfram has no name for is the spec itself.
  #[test]
  fn name_and_standard_name() {
    assert_eq!(
      interpret("GraphData[\"PetersenGraph\", \"Name\"]").unwrap(),
      "Petersen graph"
    );
    assert_eq!(
      interpret("GraphData[{\"Complete\", 4}, \"StandardName\"]").unwrap(),
      "TetrahedralGraph"
    );
    assert_eq!(
      interpret(
        "ToString[GraphData[{\"Cycle\", 6}, \"StandardName\"], InputForm]"
      )
      .unwrap(),
      "{\"Cycle\", 6}"
    );
    assert_eq!(
      interpret("GraphData[{\"Cycle\", 6}, \"Name\"]").unwrap(),
      "6\u{2010}cycle graph"
    );
    // Wolfram collapses a spec onto its canonical spelling before naming it:
    // K(1,3) is the claw graph, which is the 4-star.
    assert_eq!(
      interpret("GraphData[{\"CompleteBipartite\", {1, 3}}, \"StandardName\"]")
        .unwrap(),
      "ClawGraph"
    );
    assert_eq!(
      interpret("GraphData[{\"Wheel\", 4}, \"StandardName\"]").unwrap(),
      "TetrahedralGraph"
    );
  }

  // wolframscript emits `GraphData::notent` and leaves the call unevaluated
  // rather than answering `Missing["NotAvailable"]`.
  #[test]
  fn unknown_name_stays_unevaluated() {
    assert_eq!(
      interpret("GraphData[\"NotARealGraphName\"]").unwrap(),
      "GraphData[NotARealGraphName]"
    );
    assert_eq!(
      interpret("GraphData[\"NotARealGraphName\", \"VertexCount\"]").unwrap(),
      "GraphData[NotARealGraphName, VertexCount]"
    );
    assert_eq!(
      interpret("GraphData[\"CompleteGraphK4\", \"VertexCount\"]").unwrap(),
      "GraphData[CompleteGraphK4, VertexCount]"
    );
    // The message names an unknown spec list in OutputForm.
    clear_state();
    interpret("GraphData[{\"Foo\", 2}, \"Name\"]").unwrap();
    assert_eq!(
      woxi::get_captured_warnings(),
      vec![
        "GraphData::notent: {Foo, 2} is not a known entity, class or tag for \
         GraphData. Use GraphData[] for a list of entities."
      ]
    );
  }

  // Likewise `GraphData::notprop` for an unknown property — and a bare
  // symbol is *not* a shorthand for the string, it is simply not a property.
  #[test]
  fn unknown_property_stays_unevaluated() {
    assert_eq!(
      interpret("GraphData[\"PetersenGraph\", \"NotAProperty\"]").unwrap(),
      "GraphData[PetersenGraph, NotAProperty]"
    );
    assert_eq!(
      interpret("Head[GraphData[\"PetersenGraph\", Image]]").unwrap(),
      "GraphData"
    );
  }

  #[test]
  fn properties_lists_the_answerable_properties() {
    assert_eq!(
      interpret("MemberQ[GraphData[\"Properties\"], \"EdgeCount\"]").unwrap(),
      "True"
    );
  }

  #[test]
  fn select_by_edge_count_matches_direct_filtering() {
    // Mirrors the `Select[GraphData[], Inequality[4, LessEqual, ..., Less,
    // 20] &]` pattern used to pick small graphs for a substitution system.
    let result = interpret(
      "Length[Select[GraphData[], \
       4 <= GraphData[#, \"EdgeCount\"] < 20 &]] > 0",
    )
    .unwrap();
    assert_eq!(result, "True");
  }

  // Möbius ladders, prisms and antiprisms are built from their
  // definitions; the edge list matches wolframscript's labeling.
  #[test]
  fn ladder_prism_and_antiprism_families() {
    assert_eq!(
      interpret("GraphData[{\"MoebiusLadder\", 4}, \"EdgeRules\"]").unwrap(),
      "{1 -> 2, 1 -> 5, 1 -> 8, 2 -> 3, 2 -> 6, 3 -> 4, 3 -> 7, 4 -> 5, \
       4 -> 8, 5 -> 6, 6 -> 7, 7 -> 8}"
    );
    assert_eq!(
      interpret("GraphData[{\"MoebiusLadder\", 4}, \"StandardName\"]").unwrap(),
      "WagnerGraph"
    );
    assert_eq!(
      interpret("GraphData[{\"Prism\", 4}, \"StandardName\"]").unwrap(),
      "CubicalGraph"
    );
    assert_eq!(
      interpret(
        "{GraphData[{\"Prism\", 5}, \"EdgeCount\"], \
         GraphData[{\"Antiprism\", 5}, \"EdgeCount\"]}"
      )
      .unwrap(),
      "{15, 20}"
    );
  }

  // Polyhedral graphs are the skeletons of PolyhedronData's solids.
  #[test]
  fn polyhedral_skeleton_graphs() {
    assert_eq!(
      interpret(
        "{GraphData[\"SmallTriakisOctahedralGraph\", \"VertexCount\"], \
         GraphData[\"SmallTriakisOctahedralGraph\", \"EdgeCount\"], \
         GraphData[\"SmallTriakisOctahedralGraph\", \"Name\"]}"
      )
      .unwrap(),
      "{14, 36, small triakis octahedral graph}"
    );
    assert_eq!(
      interpret("MemberQ[GraphData[\"Polyhedral\"], \"CuboctahedralGraph\"]")
        .unwrap(),
      "True"
    );
    assert_eq!(
      interpret("GraphData[\"CuboctahedralGraph\", \"Degrees\"]").unwrap(),
      "{4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4}"
    );
  }

  #[test]
  fn structural_classes_are_tested_per_graph() {
    assert_eq!(
      interpret(
        "{MemberQ[GraphData[\"Bipartite\"], \"CubicalGraph\"], \
         MemberQ[GraphData[\"Bipartite\"], \"PetersenGraph\"], \
         GraphData[\"PetersenGraph\", \"Planar\"]}"
      )
      .unwrap(),
      "{True, False, False}"
    );
  }

  // The Knowledgebase embeddings, exact as wolframscript 15 stores them.
  #[test]
  fn barbell_family_with_its_embedding() {
    assert_eq!(
      interpret("GraphData[{\"Barbell\", 4}, \"EdgeIndices\"]").unwrap(),
      "{{1, 2}, {1, 3}, {1, 4}, {2, 3}, {2, 4}, {3, 4}, {4, 8}, {5, 6}, \
       {5, 7}, {5, 8}, {6, 7}, {6, 8}, {7, 8}}"
    );
    assert_eq!(
      interpret("GraphData[{\"Barbell\", 4}, \"VertexCoordinates\"]").unwrap(),
      "{{-3/2, 1}, {-5/2, 0}, {-3/2, -1}, {-1/2, 0}, {3/2, -1}, {5/2, 0}, \
       {3/2, 1}, {1/2, 0}}"
    );
    // Every member from 4 on: two n-cliques plus one bridge of unit
    // length. The 3-barbell is numbered differently (its bridge is 1-6).
    assert_eq!(
      interpret(
        "Table[With[{c = GraphData[{\"Barbell\", n}, \"VertexCoordinates\"]}, \
         {GraphData[{\"Barbell\", n}, \"EdgeCount\"] == n (n - 1) + 1, \
          Round[EuclideanDistance[c[[n]], c[[2 n]]], 0.01]}], {n, 3, 6}]"
      )
      .unwrap(),
      "{{True, 2.65}, {True, 1.}, {True, 1.}, {True, 1.}}"
    );
    assert_eq!(
      interpret("GraphData[{\"Barbell\", 5}, \"Name\"]").unwrap(),
      "5\u{2010}barbell graph"
    );
  }

  #[test]
  fn circulant_family_with_its_embedding() {
    assert_eq!(
      interpret("GraphData[{\"Circulant\", {7, {1, 2}}}, \"EdgeIndices\"]")
        .unwrap(),
      "{{1, 2}, {1, 3}, {1, 6}, {1, 7}, {2, 3}, {2, 4}, {2, 7}, {3, 4}, \
       {3, 5}, {4, 5}, {4, 6}, {5, 6}, {5, 7}, {6, 7}}"
    );
    assert_eq!(
      interpret(
        "GraphData[{\"Circulant\", {8, {1, 2, 4}}}, \"VertexCoordinates\"]"
      )
      .unwrap(),
      "{{1, 0}, {1/Sqrt[2], 1/Sqrt[2]}, {0, 1}, {-(1/Sqrt[2]), 1/Sqrt[2]}, \
       {-1, 0}, {-(1/Sqrt[2]), -(1/Sqrt[2])}, {0, -1}, \
       {1/Sqrt[2], -(1/Sqrt[2])}}"
    );
    assert_eq!(
      interpret("VertexDegree[GraphData[{\"Circulant\", {9, {1, 2}}}]]")
        .unwrap(),
      "{4, 4, 4, 4, 4, 4, 4, 4, 4}"
    );
    // Jump 1 alone is the cycle.
    assert_eq!(
      interpret(
        "ToString[GraphData[{\"Circulant\", {6, {1}}}, \"StandardName\"], \
         InputForm]"
      )
      .unwrap(),
      "{\"Cycle\", 6}"
    );
  }

  #[test]
  fn complete_and_bipartite_embeddings() {
    assert_eq!(
      interpret("GraphData[{\"Complete\", 5}, \"VertexCoordinates\"]").unwrap(),
      "{{Sqrt[5/8 - Sqrt[5]/8], (-1 - Sqrt[5])/4}, \
       {Sqrt[5/8 + Sqrt[5]/8], (-1 + Sqrt[5])/4}, {0, 1}, \
       {-1/2*Sqrt[(5 + Sqrt[5])/2], (-1 + Sqrt[5])/4}, \
       {-Sqrt[5/8 - Sqrt[5]/8], (-1 - Sqrt[5])/4}}"
    );
    assert_eq!(
      interpret(
        "GraphData[{\"CompleteBipartite\", {2, 4}}, \"VertexCoordinates\"]"
      )
      .unwrap(),
      "{{0, -1/2}, {0, 1/2}, {1, -3/2}, {1, -1/2}, {1, 1/2}, {1, 3/2}}"
    );
    assert_eq!(
      interpret(
        "GraphData[{\"CompleteBipartite\", {3, 4}}, \"VertexCoordinates\"]"
      )
      .unwrap(),
      "{{1., -1.}, {1., 0.}, {1., 1.}, {2., -1.5}, {2., -0.5}, {2., 0.5}, \
       {2., 1.5}}"
    );
  }

  #[test]
  fn tabulated_and_named_graphs_with_embeddings() {
    assert_eq!(
      interpret(
        "{GraphData[\"BislitCube\", \"EdgeCount\"], \
          GraphData[\"BislitCube\", \"VertexCoordinates\"][[3]], \
          GraphData[\"BislitCube\", \"Planar\"]}"
      )
      .unwrap(),
      "{14, {-1/2, 3/2}, True}"
    );
    assert_eq!(
      interpret(
        "{GraphData[{\"Configuration\", {{9, 3}, 1}}, \"EdgeCount\"], \
          VertexDegree[GraphData[{\"Configuration\", {{9, 3}, 1}}]], \
          GraphData[{\"Configuration\", {{9, 3}, 1}}, \"VertexCoordinates\"][[4]]}"
      )
      .unwrap(),
      "{18, {3, 3, 5, 3, 4, 5, 4, 4, 5}, {1, 0}}"
    );
  }

  // Heptahedral graphs (the polyhedral graphs on 7 vertices) keep the
  // Knowledgebase's vertex numbering, so per-pair quantities such as the
  // effective resistance (read off the Laplacian's pseudoinverse) come out
  // exactly as wolframscript's.
  #[test]
  fn heptahedral_graphs() {
    assert_eq!(
      interpret(
        "{GraphData[{\"Heptahedral\", 6}, \"Name\"], \
          GraphData[{\"Heptahedral\", 6}, \"EdgeCount\"], \
          VertexDegree[GraphData[{\"Heptahedral\", 6}]], \
          GraphData[{\"Heptahedral\", 26}, \"Name\"], \
          GraphData[{\"Heptahedral\", 26}, \"EdgeList\"], \
          GraphData[{\"Heptahedral\", 26}, \"StandardName\"]}"
      )
      .unwrap(),
      "{heptahedral graph 6, 14, {3, 3, 3, 4, 4, 5, 6}, \
       heptahedral graph 26, {1 \u{f3d4} 3, 1 \u{f3d4} 5, 1 \u{f3d4} 6, \
       1 \u{f3d4} 7, 2 \u{f3d4} 4, 2 \u{f3d4} 5, 2 \u{f3d4} 6, \
       2 \u{f3d4} 7, 3 \u{f3d4} 5, 3 \u{f3d4} 7, 4 \u{f3d4} 6, \
       4 \u{f3d4} 7, 5 \u{f3d4} 7}, {Heptahedral, 26}}"
    );
    assert_eq!(
      interpret(
        "Table[With[{m = Normal[GraphData[{\"Heptahedral\", k}, \
           \"AdjacencyMatrix\"]]}, \
           With[{p = PseudoInverse[DiagonalMatrix[Total[m]] - m]}, \
             {p[[1, 1]] + p[[2, 2]] - 2 p[[1, 2]], \
              p[[6, 6]] + p[[7, 7]] - 2 p[[6, 7]]}]], {k, {6, 26}}]"
      )
      .unwrap(),
      "{{133/187, 27/85}, {335/608, 11/19}}"
    );
  }

  // The embedding travels with the graph, so a vertex's coordinates can be
  // read back with PropertyValue (as Demonstrations that place Locators on
  // a named graph's vertices do).
  #[test]
  fn graph_carries_its_embedding() {
    assert_eq!(
      interpret(
        "g = GraphData[{\"Barbell\", 4}]; \
         {PropertyValue[{g, 6}, VertexCoordinates], \
          (Chop /@ PropertyValue[{g, #}, VertexCoordinates]) & /@ \
            VertexList[g] // Length}"
      )
      .unwrap(),
      "{{5/2, 0}, 8}"
    );
  }

  // The family rules give the stored points in the same exact form.
  #[test]
  fn family_embeddings_are_exact() {
    assert_eq!(
      interpret("GraphData[{\"Barbell\", 7}, \"VertexCoordinates\"][[;; 3]]")
        .unwrap(),
      "{{-3/2 + Sin[(3*Pi)/14], Cos[(3*Pi)/14]}, \
       {-3/2 - Sin[Pi/14], Cos[Pi/14]}, {-3/2 - Cos[Pi/7], Sin[Pi/7]}}"
    );
    assert_eq!(
      interpret("GraphData[{\"Complete\", 8}, \"VertexCoordinates\"]").unwrap(),
      "{{Sin[Pi/8], -Cos[Pi/8]}, {Cos[Pi/8], -Sin[Pi/8]}, \
       {Cos[Pi/8], Sin[Pi/8]}, {Sin[Pi/8], Cos[Pi/8]}, \
       {-Sin[Pi/8], Cos[Pi/8]}, {-Cos[Pi/8], Sin[Pi/8]}, \
       {-Cos[Pi/8], -Sin[Pi/8]}, {-Sin[Pi/8], -Cos[Pi/8]}}"
    );
    assert_eq!(
      interpret(
        "GraphData[{\"CompleteBipartite\", {3, 5}}, \"VertexCoordinates\"]"
      )
      .unwrap(),
      "{{1, -1}, {1, 0}, {1, 1}, {2, -2}, {2, -1}, {2, 0}, {2, 1}, {2, 2}}"
    );
  }

  // The 3-barbell is numbered apart from the rest of the family, and there
  // is no 2-barbell.
  #[test]
  fn three_barbell_numbering() {
    assert_eq!(
      interpret("GraphData[{\"Barbell\", 3}, \"EdgeIndices\"]").unwrap(),
      "{{1, 3}, {1, 5}, {1, 6}, {2, 4}, {2, 6}, {3, 5}, {4, 6}}"
    );
    assert_eq!(
      interpret("GraphData[{\"Barbell\", 3}, \"Name\"]").unwrap(),
      "3\u{2010}barbell graph"
    );
    assert_eq!(
      interpret("GraphData[{\"Barbell\", 2}, \"EdgeCount\"]").unwrap(),
      "GraphData[{Barbell, 2}, EdgeCount]"
    );
  }

  // The automorphism group's order, counted from the edges for every
  // entity Woxi knows (named, parametrized and tabulated alike).
  #[test]
  fn automorphism_count() {
    assert_eq!(
      interpret(
        "GraphData[#, \"AutomorphismCount\"] & /@ {\"PetersenGraph\", \
         \"CubicalGraph\", \"DodecahedralGraph\", \"IcosahedralGraph\", \
         \"UtilityGraph\", \"SingletonGraph\"}"
      )
      .unwrap(),
      "{120, 48, 120, 120, 72, 1}"
    );
    assert_eq!(
      interpret(
        "GraphData[#, \"AutomorphismCount\"] & /@ {{\"Complete\", 6}, \
         {\"Cycle\", 7}, {\"Path\", 5}, {\"Star\", 5}, {\"Wheel\", 6}, \
         {\"CompleteBipartite\", {2, 3}}, {\"CompleteBipartite\", {3, 3}}, \
         {\"Prism\", 5}, {\"Barbell\", 3}, {\"Barbell\", 4}, \
         {\"Circulant\", {8, {1, 2, 4}}}, {\"Heptahedral\", 6}}"
      )
      .unwrap(),
      "{720, 14, 2, 24, 10, 12, 72, 20, 8, 72, 16, 2}"
    );
  }

  // Counting walks a stabilizer chain instead of listing the group, so a
  // group of hundreds of millions of elements is answered at once.
  #[test]
  fn automorphism_count_large_group() {
    assert_eq!(
      interpret("GraphData[{\"Complete\", 13}, \"AutomorphismCount\"]")
        .unwrap(),
      "6227020800"
    );
    assert_eq!(
      interpret("GraphData[{\"Complete\", 13}, \"AutomorphismCount\"] == 13!")
        .unwrap(),
      "True"
    );
  }

  // The drawing of the graph with every vertex tagged by its index.
  #[test]
  fn labeled_image() {
    assert_eq!(
      interpret("Head[GraphData[\"CubicalGraph\", \"LabeledImage\"]]").unwrap(),
      "Image"
    );
    // The labels are painted in: more of the picture is dark than without.
    assert_eq!(
      interpret(
        "dark[p_] := 1 - ImageMeasurements[ColorConvert[Rasterize[\
           GraphData[{\"Cycle\", 5}, p]], \"Grayscale\"], \"Mean\"]; \
         dark[\"LabeledImage\"] > dark[\"Image\"]"
      )
      .unwrap(),
      "True"
    );
  }
}

mod graph_utilities_package {
  use super::*;

  #[test]
  fn hamiltonian_cycles_of_rule_list_visit_every_vertex_once() {
    assert_eq!(
      interpret(
        "Needs[\"GraphUtilities`\"]; c = First[GraphUtilities`HamiltonianCycles[{1 -> 2, 2 -> 3, 3 -> 4, 4 -> 1, 1 -> 3}]]; \
         {Sort[c], Length[c]}"
      )
      .unwrap(),
      "{{1, 2, 3, 4}, 4}"
    );
  }

  // The package's search: depth first from the first vertex, each vertex
  // trying its in-neighbors (ascending) and then its out-neighbors (in the
  // order the rules give them); a symmetric graph as stored. Every cycle is
  // found once per orientation.
  #[test]
  fn hamiltonian_cycles_follow_the_package_search_order() {
    clear_state();
    interpret("Needs[\"GraphUtilities`\"]").unwrap();
    assert_eq!(
      interpret(
        "r = {1 -> 2, 2 -> 3, 3 -> 4, 4 -> 1, 1 -> 3, 2 -> 4}; \
         {HamiltonianCycles[r], HamiltonianCycles[r, 2], HamiltonianCycles[r, All]}"
      )
      .unwrap(),
      "{{{1, 4, 2, 3}}, {{1, 4, 2, 3}, {1, 4, 3, 2}}, {{1, 4, 2, 3}, {1, 4, 3, 2}, \
       {1, 2, 3, 4}, {1, 2, 4, 3}, {1, 3, 2, 4}, {1, 3, 4, 2}}}"
    );
    assert_eq!(
      interpret(
        "{HamiltonianCycles[{3 -> 1, 1 -> 2, 2 -> 3, 3 -> 4, 4 -> 1}, All], \
          HamiltonianCycles[{a -> b, b -> c, c -> a, c -> d, d -> a}, All], \
          HamiltonianCycles[{1 -> 2, 2 -> 3}], \
          HamiltonianCycles[{{0, 1, 1}, {1, 0, 1}, {1, 1, 0}}, All], \
          HamiltonianCycles[CycleGraph[5], All], \
          HamiltonianCycles[Graph[{1 -> 2, 2 -> 3, 3 -> 1, 1 -> 4, 4 -> 2}], All]}"
      )
      .unwrap(),
      "{{{3, 2, 1, 4}, {3, 4, 1, 2}}, {{a, d, c, b}, {a, b, c, d}}, {}, \
       {{1, 2, 3}, {1, 3, 2}}, {{1, 2, 3, 4, 5}, {1, 5, 4, 3, 2}}, \
       {{1, 3, 2, 4}, {1, 4, 2, 3}}}"
    );
    // The search starts at the first vertex of the rules (2) and takes the
    // out-neighbors in rule order (2 -> 1 comes before any other).
    assert_eq!(
      interpret(
        "HamiltonianCycles[{2 -> 1, 3 -> 2, 1 -> 3, 1 -> 5, 4 -> 1, 5 -> 4, \
           5 -> 2, 3 -> 4}, All]"
      )
      .unwrap(),
      "{{2, 3, 1, 4, 5}, {2, 3, 4, 5, 1}, {2, 3, 4, 1, 5}, {2, 5, 1, 4, 3}, \
       {2, 5, 4, 3, 1}, {2, 5, 4, 1, 3}, {2, 1, 3, 4, 5}, {2, 1, 5, 4, 3}}"
    );
  }

  // The cycle is the first in search order even where that order runs into
  // long dead ends; the search prunes them (each remaining vertex needs two
  // open neighbors and the rest must be biconnected) without reordering.
  #[test]
  fn hamiltonian_cycles_of_large_polyhedra_match_the_package() {
    clear_state();
    interpret("Needs[\"GraphUtilities`\"]").unwrap();
    assert_eq!(
      interpret(
        "Take[First[HamiltonianCycles[Rule @@@ \
           PolyhedronData[\"SnubDodecahedron\", \"EdgeIndices\"]]], 20]"
      )
      .unwrap(),
      "{1, 5, 3, 9, 17, 25, 19, 35, 33, 32, 26, 2, 6, 4, 10, 18, 56, 60, 23, 21}"
    );
    assert_eq!(
      interpret(
        "Take[First[HamiltonianCycles[Rule @@@ \
           PolyhedronData[\"GreatRhombicosidodecahedron\", \"EdgeIndices\"]]], {21, 30}]"
      )
      .unwrap(),
      "{77, 95, 109, 101, 105, 107, 103, 111, 97, 79}"
    );
  }

  #[test]
  fn hamiltonian_cycles_of_polyhedron_skeleton() {
    assert_eq!(
      interpret(
        "Needs[\"GraphUtilities`\"]; Sort[First[GraphUtilities`HamiltonianCycles[Rule @@@ PolyhedronData[\"Cube\", \"EdgeIndices\"]]]]"
      )
      .unwrap(),
      "{1, 2, 3, 4, 5, 6, 7, 8}"
    );
  }

  #[test]
  fn polyhedron_data_class_lists_members_and_names() {
    assert_eq!(
      interpret("PolyhedronData[\"Platonic\"]").unwrap(),
      "{Tetrahedron, Cube, Octahedron, Dodecahedron, Icosahedron}"
    );
    assert_eq!(
      interpret("PolyhedronData[\"PlatonicDual\"]").unwrap(),
      "{Cube, Dodecahedron, Icosahedron, Octahedron, Tetrahedron}"
    );
    assert_eq!(
      interpret("PolyhedronData[\"GreatRhombicosidodecahedron\", \"Name\"]")
        .unwrap(),
      "great rhombicosidodecahedron"
    );
  }

  // Woxi evaluates the package's VertexList and ClosenessCentrality however
  // the `Needs` came. wolframscript only does when the `Needs` is in the same
  // input: loaded by an earlier one, the two (and every other package
  // function shadowing a System symbol) stay unevaluated with `::shdw` (see
  // conformance_gaps.md).
  #[test]
  fn vertex_list_of_rule_list() {
    interpret("Needs[\"GraphUtilities`\"]").unwrap();
    assert_eq!(
      interpret("GraphUtilities`VertexList[{a -> b, b -> c, c -> a}]").unwrap(),
      "{a, b, c}"
    );
  }

  /// The package is not autoloaded: before `Needs`, a qualified call stays
  /// unevaluated and the plot has no options.
  #[test]
  fn functions_stay_unevaluated_until_loaded() {
    clear_state();
    assert_eq!(
      interpret(
        "{GraphUtilities`VertexList[{a -> b}], \
         GraphUtilities`WeakComponents[{1 -> 2}], \
         Head[GraphUtilities`ExpressionTreePlot[f[a]]], \
         Options[GraphUtilities`ExpressionTreePlot]}"
      )
      .unwrap(),
      "{GraphUtilities`VertexList[{a -> b}], \
       GraphUtilities`WeakComponents[{1 -> 2}], \
       GraphUtilities`ExpressionTreePlot, {}}"
    );
  }

  /// The package's functions also take `GraphPlot`'s labeled edges
  /// `{u -> v, label}`; the labels are not vertices.
  #[test]
  fn vertex_list_of_labeled_rule_list() {
    assert_eq!(
      interpret(
        "Needs[\"GraphUtilities`\"]; GraphUtilities`VertexList[{{a -> b, \"x\"}, {b -> c, \"y\"}, c -> d}]"
      )
      .unwrap(),
      "{a, b, c, d}"
    );
  }

  /// `CommunityStructurePartition` / `CommunityStructureAssignment` are the
  /// communities of maximal modularity (`FindGraphCommunities`), the latter
  /// as each vertex's community number in `VertexList` order.
  #[test]
  fn community_structure_of_two_triangles() {
    let g = "{{a -> b, 1}, {b -> c, 1}, {c -> a, 1}, {d -> e, 2}, \
             {e -> f, 2}, {f -> d, 2}, {c -> d, 3}}";
    assert_eq!(
      interpret(&format!("Needs[\"GraphUtilities`\"]; GraphUtilities`CommunityStructurePartition[{g}]"))
        .unwrap(),
      "{{a, b, c}, {d, e, f}}"
    );
    assert_eq!(
      interpret(&format!("Needs[\"GraphUtilities`\"]; GraphUtilities`CommunityStructureAssignment[{g}]"))
        .unwrap(),
      "{1, 1, 1, 2, 2, 2}"
    );
    assert_eq!(
      interpret(
        "Needs[\"GraphUtilities`\"]; GraphUtilities`CommunityStructureAssignment[{f -> e, e -> d, d -> f, \
         d -> c, c -> b, b -> a, a -> c}]"
      )
      .unwrap(),
      "{1, 1, 1, 2, 2, 2}"
    );
  }

  #[test]
  fn page_ranks_are_vertex_rules_summing_to_one() {
    assert_eq!(
      interpret(
        "Needs[\"GraphUtilities`\"]; Round[Last /@ GraphUtilities`PageRanks[{1 -> 2, 2 -> 3, 3 -> 1}], 10^-6]"
      )
      .unwrap(),
      "{333333/1000000, 333333/1000000, 333333/1000000}"
    );
    assert_eq!(
      interpret(
        "Needs[\"GraphUtilities`\"]; First /@ GraphUtilities`PageRanks[{1 -> 2, 2 -> 3, 3 -> 1, 1 -> 3}]"
      )
      .unwrap(),
      "{1, 2, 3}"
    );
  }

  #[test]
  fn graph_utilities_graph_path() {
    assert_eq!(
      interpret(
        "Needs[\"GraphUtilities`\"]; GraphUtilities`GraphPath[{a -> b, b -> c, c -> d, a -> d, d -> a}, a, c]"
      )
      .unwrap(),
      "{a, b, c}"
    );
    assert_eq!(
      interpret(
        "Needs[\"GraphUtilities`\"]; GraphUtilities`GraphPath[{1 -> 2, 2 -> 3, 3 -> 4, 1 -> 4}, 1, 4]"
      )
      .unwrap(),
      "{1, 4}"
    );
  }

  // The package's closeness is the reciprocal of the distance sum, not the
  // built-in's (n - 1)/Σd, and 0. for a vertex that cannot reach the rest.
  #[test]
  fn closeness_centrality_is_reciprocal_distance_sum() {
    interpret("Needs[\"GraphUtilities`\"]").unwrap();
    assert_eq!(
      interpret(
        "GraphUtilities`ClosenessCentrality[{1 -> 2, 2 -> 3, 3 -> 4, 4 -> 1, 1 -> 3}]"
      )
      .unwrap(),
      "{0.25, 0.16666666666666666, 0.16666666666666666, 0.2}"
    );
    assert_eq!(
      interpret("GraphUtilities`ClosenessCentrality[{1 -> 2, 2 -> 3}]")
        .unwrap(),
      "{0.3333333333333333, 0., 0.}"
    );
  }

  #[test]
  fn expression_tree_plot_line_has_one_segment_per_edge() {
    assert_eq!(
      interpret(
        "Needs[\"GraphUtilities`\"]; Length[First[First[Cases[GraphUtilities`ExpressionTreePlot[f[a, g[b, c]]], _Line, Infinity]]]]"
      )
      .unwrap(),
      "4"
    );
  }

  // The plot is a GraphicsComplex: one Line of the edges as index pairs
  // (vertices numbered depth-first from the root) and a framed label per
  // vertex — the head of an inner vertex, the held atom at a leaf.
  #[test]
  fn expression_tree_plot_labels_vertices_by_index() {
    let etp =
      "GraphUtilities`ExpressionTreePlot[Or[\"x\", And[\"y\", Not[\"z\"]]]]";
    interpret("Needs[\"GraphUtilities`\"]").unwrap();
    assert_eq!(
      interpret(&format!(
        "Cases[{etp}, Text[Framed[Style[HoldForm[a_], ___], ___], i_] :> i -> a, Infinity]"
      ))
      .unwrap(),
      "{2 -> x, 4 -> y, 6 -> z}"
    );
    assert_eq!(
      interpret(&format!(
        "Cases[{etp}, Text[Framed[Style[a_?AtomQ, ___], ___], i_] :> i -> a, Infinity]"
      ))
      .unwrap(),
      "{1 -> Or, 3 -> And, 5 -> Not}"
    );
    assert_eq!(
      interpret(&format!("Cases[{etp}, Line[e_] :> e, Infinity]")).unwrap(),
      "{{{1, 2}, {1, 3}, {3, 4}, {3, 5}, {5, 6}}}"
    );
    assert_eq!(
      interpret(&format!("Head[First[{etp}]]")).unwrap(),
      "GraphicsComplex"
    );
  }

  // Without labels each vertex is a point carrying its label as a tooltip.
  #[test]
  fn expression_tree_plot_without_labels_draws_points() {
    assert_eq!(
      interpret(
        "Needs[\"GraphUtilities`\"]; Cases[GraphUtilities`ExpressionTreePlot[f[a, b], VertexLabeling -> None], \
         Tooltip[Point[i_], l_] :> {i, l}, Infinity]"
      )
      .unwrap(),
      "{{1, f}, {2, HoldForm[a]}, {3, HoldForm[b]}}"
    );
  }

  // `VertexRenderingFunction` gets a vertex's position, label and index;
  // `EdgeRenderingFunction` an edge's end points, end labels, (no) label and
  // end indices. Graphics options reach the Graphics, the plot's own ones
  // do not.
  #[test]
  fn expression_tree_plot_rendering_functions_and_options() {
    let g = "GraphUtilities`ExpressionTreePlot[f[a, b], \
      VertexRenderingFunction -> (vf[##] &), \
      EdgeRenderingFunction -> (ef[##] &), ImageSize -> 100, \
      PlotLabel -> \"t\"]";
    interpret("Needs[\"GraphUtilities`\"]").unwrap();
    assert_eq!(
      interpret(&format!("Cases[{g}, _vf, Infinity]")).unwrap(),
      "{vf[{0.5, 1.}, f, 1], vf[{0., 0.}, HoldForm[a], 2], \
       vf[{1., 0.}, HoldForm[b], 3]}"
    );
    assert_eq!(
      interpret(&format!("Cases[{g}, _ef, Infinity]")).unwrap(),
      "{ef[{{0.5, 1.}, {0., 0.}}, {f, HoldForm[a]}, None, {1, 2}], \
       ef[{{0.5, 1.}, {1., 0.}}, {f, HoldForm[b]}, None, {1, 3}]}"
    );
    assert_eq!(
      interpret(&format!(
        "{{ImageSize, PlotLabel, VertexLabeling}} /. Options[{g}]"
      ))
      .unwrap(),
      "{100, t, VertexLabeling}"
    );
    assert_eq!(
      interpret("VertexLabeling /. Options[GraphUtilities`ExpressionTreePlot]")
        .unwrap(),
      "True"
    );
  }

  // `ExpressionTreePlot[e, Left, lev]` hangs the tree from the left side and
  // stops at level `lev`, holding the deeper subexpression as a leaf.
  #[test]
  fn expression_tree_plot_position_and_level() {
    assert_eq!(
      interpret(
        "Needs[\"GraphUtilities`\"]; First[GraphUtilities`ExpressionTreePlot[f[a, g[b]], Left, 1]][[1]]"
      )
      .unwrap(),
      "{{0., 0.5}, {1., 1.}, {1., 0.}}"
    );
    assert_eq!(
      interpret(
        "Needs[\"GraphUtilities`\"]; Cases[GraphUtilities`ExpressionTreePlot[f[a, g[b]], Top, 1], \
         Text[Framed[Style[HoldForm[x_], ___], ___], _] :> Hold[x], Infinity]"
      )
      .unwrap(),
      "{Hold[a], Hold[g[b]]}"
    );
  }
}

mod pareto_random_variate {
  use super::*;

  #[test]
  fn samples_are_at_least_the_scale_parameter() {
    assert_eq!(
      interpret("Min[RandomVariate[ParetoDistribution[2, 1.3], 200]] >= 2")
        .unwrap(),
      "True"
    );
  }

  #[test]
  fn random_real_scalar_is_a_real_number() {
    assert_eq!(
      interpret("Head[RandomReal[ParetoDistribution[1, 1.3]]]").unwrap(),
      "Real"
    );
  }

  #[test]
  fn rounded_sample_is_usable_as_a_sample_size() {
    assert_eq!(
      interpret(
        "Length[RandomSample[Range[20], Min[20, Round[RandomReal[ParetoDistribution[1, 1.3]]]]]] >= 1"
      )
      .unwrap(),
      "True"
    );
  }

  #[test]
  fn graph_vertex_label_style_sets_label_color_and_size() {
    let svg = interpret(
      "ExportString[Graph[{1 -> 2}, VertexLabels -> \"Name\", VertexLabelStyle -> Directive[Red, 20]], \"SVG\"]",
    )
    .unwrap();
    assert_eq!(
      svg.matches(r#"fill="rgb(255,0,0)" font-size="20""#).count(),
      2,
      "{svg}"
    );
  }

  #[test]
  fn graph_edge_label_style_applies_to_all_or_named_edges() {
    // A bare style applies to every edge label.
    let svg = interpret(
      "ExportString[Graph[{1 -> 2, 2 -> 3}, EdgeLabels -> {(1 -> 2) -> \"a\", (2 -> 3) -> \"b\"}, EdgeLabelStyle -> Directive[Gray, 15]], \"SVG\"]",
    )
    .unwrap();
    assert_eq!(
      svg
        .matches(r#"fill="rgb(128,128,128)" font-size="15""#)
        .count(),
      2,
      "{svg}"
    );
    // A rule styles only the edge it names; the first setting of a
    // repeated option wins.
    let svg = interpret(
      "ExportString[Graph[{1 -> 2, 2 -> 3}, EdgeLabels -> {(1 -> 2) -> \"a\", (2 -> 3) -> \"b\"}, EdgeLabelStyle -> {(2 -> 3) -> Directive[Red, 15]}, EdgeLabelStyle -> Directive[Gray, 15]], \"SVG\"]",
    )
    .unwrap();
    assert!(
      svg.contains(r#"fill="rgb(255,0,0)" font-size="15""#)
        && svg.matches(r#"font-size="15""#).count() == 1
        && !svg.contains("rgb(128,128,128)"),
      "{svg}"
    );
  }

  #[test]
  fn graph_self_loop_edge_labels_are_drawn() {
    assert_eq!(
      interpret(
        "StringCount[ExportString[Graph[{1 -> 2, 2 -> 2}, EdgeWeight -> {5, 7}, EdgeLabels -> \"EdgeWeight\"], \"SVG\"], \">7<\"]"
      )
      .unwrap(),
      "1"
    );
  }

  #[test]
  fn graph_edge_labels_are_drawn() {
    assert_eq!(
      interpret(
        "StringCount[ExportString[Graph[{1 -> 2}, EdgeLabels -> {(1 -> 2) -> \"x\"}], \"SVG\"], \">x<\"]"
      )
      .unwrap(),
      "1"
    );
  }

  #[test]
  fn treeplot_labeled_edges_show_labels_unless_edgelabeling_false() {
    assert_eq!(
      interpret(
        "StringCount[ExportString[TreePlot[{{1 -> 2, \"lbl\"}, {1 -> 3, \"lbl\"}}, Top, 1], \"SVG\"], \">lbl<\"]"
      )
      .unwrap(),
      "2"
    );
    assert_eq!(
      interpret(
        "StringCount[ExportString[TreePlot[{{1 -> 2, \"lbl\"}}, Top, 1, EdgeLabeling -> False], \"SVG\"], \">lbl<\"]"
      )
      .unwrap(),
      "0"
    );
  }

  #[test]
  fn treeplot_automatic_position_with_root_vertex() {
    assert_eq!(
      interpret(
        "StringCount[ExportString[TreePlot[{{1 -> 2, \"lbl\"}, {1 -> 3, \"lbl\"}}, Automatic, 1], \"SVG\"], \">lbl<\"]"
      )
      .unwrap(),
      "2"
    );
    assert_eq!(
      interpret("Head[TreePlot[{1 -> 2, 1 -> 3}, Automatic, 1]]").unwrap(),
      "Graphics"
    );
  }
}

mod find_shortest_tour {
  use super::*;

  #[test]
  fn graph_follows_edges_with_weights() {
    assert_eq!(
      interpret(
        "FindShortestTour[Graph[{1, 2, 3, 4}, {1 <-> 2, 2 <-> 3, 3 <-> 4, 4 <-> 1, 1 <-> 3}, EdgeWeight -> {1, 2, 3, 4, 1}]]"
      )
      .unwrap(),
      "{10, {1, 4, 3, 2, 1}}"
    );
  }

  #[test]
  fn graph_without_hamiltonian_cycle_gives_empty_list() {
    assert_eq!(
      interpret(
        "FindShortestTour[Graph[{1, 2, 3, 4}, {1 <-> 2, 2 <-> 3, 3 <-> 4}]]"
      )
      .unwrap(),
      "{}"
    );
  }

  #[test]
  fn graph3d_wrapper_and_set_property_weights() {
    assert_eq!(
      interpret(
        "g = Graph[Range[4], {1 <-> 2, 2 <-> 3, 3 <-> 4, 4 <-> 1}]; {FindShortestTour[SetProperty[g, EdgeWeight -> {1, 2, 3, 4}]], FindShortestTour[Graph3D[g]]}"
      )
      .unwrap(),
      "{{10, {1, 4, 3, 2, 1}}, {4, {1, 4, 3, 2, 1}}}"
    );
  }

  #[test]
  fn graph3d_draws_inside_show() {
    assert_eq!(
      interpret(
        "StringContainsQ[ExportString[Show[Graphics3D[], Graph3D[Range[3], {1 <-> 2, 2 <-> 3}, VertexCoordinates -> {{0, 0, 0}, {1, 0, 0}, {1, 1, 1}}]], \"SVG\"], \"<polygon\"]"
      )
      .unwrap(),
      "True"
    );
  }

  #[test]
  fn graph3d_of_an_edge_list_is_drawn_in_space() {
    // No coordinates given: the vertices get a spring embedding, each a
    // sphere, each edge a line.
    assert_eq!(
      interpret(
        "svg = ExportString[Graph3D[{1 <-> 2, 2 <-> 3, 3 <-> 1}], \"SVG\"]; \
         {StringContainsQ[svg, \"<polygon\"], \
          StringContainsQ[svg, \"<polyline\"], \
          StringContainsQ[svg, \"Graph3D\"]}"
      )
      .unwrap(),
      "{True, True, False}"
    );
  }

  #[test]
  fn graph3d_honors_image_size_and_styles() {
    assert_eq!(
      interpret(
        "svg = ExportString[Graph3D[{1 <-> 2, 2 <-> 3}, \
           EdgeStyle -> Red, ImageSize -> {210, 200}], \"SVG\"]; \
         {StringContainsQ[svg, \"width=\\\"210\\\" height=\\\"200\\\"\"], \
          StringContainsQ[svg, \"stroke=\\\"rgb(255,0,0)\\\"\"]}"
      )
      .unwrap(),
      "{True, True}"
    );
  }

  #[test]
  fn graph3d_draws_parallel_edges_side_by_side() {
    // Two edges between the same vertices are two distinct lines.
    assert_eq!(
      interpret(
        "lines[g_] := Length[DeleteDuplicates[StringCases[ExportString[g, \
           \"SVG\"], \"<polyline points=\\\"\" ~~ Shortest[p__] ~~ \"\\\"\" :> p]]]; \
         {lines[Graph3D[{1 <-> 2}]], lines[Graph3D[{1 <-> 2, 1 <-> 2}]]}"
      )
      .unwrap(),
      "{1, 2}"
    );
  }

  #[test]
  fn graph3d_is_a_picture_inside_a_grid() {
    assert_eq!(
      interpret(
        "StringContainsQ[ExportString[Grid[{{Graph3D[{a <-> b}], \
           Graph3D[{a <-> b, b <-> c}]}}], \"SVG\"], \"<polygon\"]"
      )
      .unwrap(),
      "True"
    );
  }

  #[test]
  fn graph_takes_its_options_as_one_list() {
    assert_eq!(
      interpret(
        "red[g_] := StringCount[ExportString[g, \"SVG\"], \
           \"fill=\\\"rgb(255,0,0)\\\"\"]; \
         {red[Graph[{1 <-> 2}, {VertexStyle -> Red}]], \
          red[Graph[{1 <-> 2}, VertexStyle -> Red]], red[Graph[{1 <-> 2}]], \
          {VertexCount[#], EdgeCount[#]} &[Graph[{a, b}, {a -> b}]]}"
      )
      .unwrap(),
      "{2, 2, 0, {2, 1}}"
    );
  }

  #[test]
  fn graph3d_of_a_non_graph_stays_symbolic() {
    assert_eq!(
      interpret(
        "ExportString[Graph3D[x], \"SVG\"] // StringContainsQ[\"Graph3D\"]"
      )
      .unwrap(),
      "True"
    );
  }

  #[test]
  fn vertex_style_and_size_rules_take_patterns() {
    // `{"H", _} -> …` names every vertex of that shape, in 2D and in 3D.
    assert_eq!(
      interpret(
        "g = {{\"C\", 1} <-> {\"H\", 1}, {\"C\", 1} <-> {\"H\", 2}}; \
         o = {VertexStyle -> {{\"H\", _} -> Red}, \
           VertexSize -> {{\"C\", _} -> 0.5}}; \
         flat = ExportString[Graph[g, o], \"SVG\"]; \
         radii = ToExpression[StringCases[flat, \
           \"rx=\\\"\" ~~ Shortest[r__] ~~ \"\\\"\" :> r]]; \
         {StringCount[flat, \"fill=\\\"rgb(255,0,0)\\\"\"], \
          radii[[1]] > 5 radii[[2]], radii[[2]] == radii[[3]], \
          ExportString[Graph3D[g, o], \"SVG\"] === \
            ExportString[Graph3D[g, VertexStyle -> {{\"H\", 1} -> Red, \
              {\"H\", 2} -> Red}, VertexSize -> {{\"C\", 1} -> 0.5}], \"SVG\"], \
          ExportString[Graph3D[g, o], \"SVG\"] === \
            ExportString[Graph3D[g], \"SVG\"]}"
      )
      .unwrap(),
      "{2, True, True, True, False}"
    );
  }

  #[test]
  fn square_exact_length_and_order() {
    assert_eq!(
      interpret("FindShortestTour[{{0, 0}, {1, 0}, {0, 1}, {1, 1}}]").unwrap(),
      "{4, {1, 3, 4, 2, 1}}"
    );
    assert_eq!(
      interpret("FindShortestTour[{{1, 1}, {0, 0}, {1, 0}, {0, 1}}]").unwrap(),
      "{4, {1, 4, 2, 3, 1}}"
    );
  }

  #[test]
  fn machine_coordinates_give_machine_length() {
    assert_eq!(
      interpret("FindShortestTour[{{0., 0}, {1, 0}, {0, 1}, {1, 1}}]").unwrap(),
      "{4., {1, 3, 4, 2, 1}}"
    );
  }

  #[test]
  fn radical_length() {
    assert_eq!(
      interpret("FindShortestTour[{{0, 0}, {2, 0}, {1, 1}}]").unwrap(),
      "{2 + 2*Sqrt[2], {1, 3, 2, 1}}"
    );
    assert_eq!(
      interpret(
        "FindShortestTour[{{0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {1, 1, 1}}]"
      )
      .unwrap(),
      "{2 + 2*Sqrt[2], {1, 3, 4, 2, 1}}"
    );
  }

  #[test]
  fn degenerate_sizes() {
    assert_eq!(interpret("FindShortestTour[{}]").unwrap(), "{}");
    assert_eq!(interpret("FindShortestTour[{{0, 0}}]").unwrap(), "{0, {1}}");
    assert_eq!(
      interpret("FindShortestTour[{{0, 0}, {1, 0}}]").unwrap(),
      "{2, {1, 2, 1}}"
    );
  }

  #[test]
  fn scalars_strings_and_distance_function() {
    assert_eq!(
      interpret("FindShortestTour[{1/2, 3, 7/3}]").unwrap(),
      "{5, {1, 3, 2, 1}}"
    );
    assert_eq!(
      interpret("FindShortestTour[{\"cat\", \"bat\", \"cart\", \"bar\"}]")
        .unwrap(),
      "{5, {1, 3, 4, 2, 1}}"
    );
    assert_eq!(
      interpret(
        "FindShortestTour[{1, 2, 3, 4}, DistanceFunction -> (Abs[#1 - #2] &)]"
      )
      .unwrap(),
      "{6, {1, 4, 3, 2, 1}}"
    );
    assert_eq!(
      interpret(
        "FindShortestTour[{{0, 0}, {1, 0}, {0, 1}, {1, 1}}, DistanceFunction -> SquaredEuclideanDistance]"
      )
      .unwrap(),
      "{4, {1, 3, 4, 2, 1}}"
    );
  }

  #[test]
  fn distance_function_returning_quantities() {
    assert_eq!(
      interpret(
        "FindShortestTour[{1, 2, 3, 4}, DistanceFunction -> (Quantity[Abs[#1 - #2], \"Meters\"] &)]"
      )
      .unwrap(),
      "{Quantity[6, Meters], {1, 4, 3, 2, 1}}"
    );
    // GeoDistance between {latitude, longitude} pairs.
    assert_eq!(
      interpret(
        "{Head[First[#]], Last[#]} &[FindShortestTour[{{37.2, -93.3}, {42.1, -72.6}, {39.8, -89.6}, {40.7, -74.0}}, DistanceFunction -> GeoDistance]]"
      )
      .unwrap(),
      "{Quantity, {1, 4, 2, 3, 1}}"
    );
  }

  #[test]
  fn open_path_between_endpoints() {
    assert_eq!(
      interpret(
        "FindShortestTour[{{0, 0}, {1, 0}, {2, 0}, {3, 0}, {4, 0}}, 1, 5]"
      )
      .unwrap(),
      "{4, {1, 2, 3, 4, 5}}"
    );
    assert_eq!(
      interpret("FindShortestTour[{{0, 0}, {1, 1}}, 1, 2]").unwrap(),
      "{Sqrt[2], {1, 2}}"
    );
    // Equal endpoints ask for the closed tour; an out-of-range one gives {}.
    assert_eq!(
      interpret("FindShortestTour[{{0, 0}, {1, 0}, {0, 1}, {1, 1}}, 1, 1]")
        .unwrap(),
      "{4, {1, 3, 4, 2, 1}}"
    );
    assert_eq!(
      interpret("FindShortestTour[{{0, 0}, {1, 0}, {0, 1}}, 5, 1]").unwrap(),
      "{}"
    );
  }

  #[test]
  fn larger_instances_reach_the_optimum() {
    // 25 points: past the exact solver, so this exercises the local search.
    assert_eq!(
      interpret(
        "pts = Table[{Mod[i^2, 37]/37., Mod[i^3, 41]/41.}, {i, 25}]; Abs[First[FindShortestTour[pts]] - 4.466506346458865] < 10^-9"
      )
      .unwrap(),
      "True"
    );
    // Every point is visited once and the tour closes at point 1.
    assert_eq!(
      interpret(
        "pts = Table[{Mod[i^2, 101]/101., Mod[i^3, 103]/103.}, {i, 80}]; t = Last[FindShortestTour[pts]]; {First[t], Last[t], Sort[Most[t]] == Range[80]}"
      )
      .unwrap(),
      "{1, 1, True}"
    );
  }

  #[test]
  fn invalid_input_stays_unevaluated() {
    assert_eq!(
      interpret("FindShortestTour[x]").unwrap(),
      "FindShortestTour[x]"
    );
    assert_eq!(
      interpret("FindShortestTour[{{0, 0}, {1, a}}]").unwrap(),
      "FindShortestTour[{{0, 0}, {1, a}}]"
    );
  }

  #[test]
  fn argument_count_messages() {
    for (code, msg) in [
      (
        "FindShortestTour[{{0, 0}, {1, 1}}, 1]",
        "FindShortestTour::argt: FindShortestTour called with 2 arguments; 1 or 3 arguments are expected.",
      ),
      (
        "FindShortestTour[]",
        "FindShortestTour::argb: FindShortestTour called with 0 arguments; between 1 and 3 arguments are expected.",
      ),
      (
        "FindShortestTour[{{0, 0}, {1, 1}}, 1, 2, 3]",
        "FindShortestTour::nonopt: Options expected (instead of 3) beyond position 3 in FindShortestTour[{{0, 0}, {1, 1}}, 1, 2, 3].",
      ),
    ] {
      assert_eq!(interpret(code).unwrap(), code);
      let msgs = woxi::get_captured_messages_raw();
      assert!(
        msgs.iter().any(|m| m.contains(msg)),
        "expected {msg}, got {msgs:?}"
      );
    }
  }
}

mod graph_coordinates_3d {
  use super::*;

  // Until the package is loaded the names have no definitions.
  #[test]
  fn unloaded_package_stays_unevaluated() {
    assert_eq!(
      interpret(
        "{Dimensions[GraphUtilities`GraphCoordinates3D[{1 -> 2, 2 -> 3, 3 -> 1, 3 -> 4}]], Dimensions[GraphUtilities`GraphCoordinates[{a -> b, b -> c, c -> a}]], Max[Abs[GraphUtilities`GraphCoordinates3D[{1 -> 2, 2 -> 3}]]]}"
      )
      .unwrap(),
      "{{1}, {1}, Abs[GraphUtilities`GraphCoordinates3D[{1 -> 2, 2 -> 3}]]}"
    );
  }

  // Loaded, the package reads the coordinates from a `GraphPlot` option
  // that `GraphPlot` no longer sets: what comes back is the option's name
  // (and {} for an empty graph), as in wolframscript.
  #[test]
  fn loaded_package_reads_a_vanished_option() {
    assert_eq!(
      interpret(
        "Needs[\"GraphUtilities`\"]\n\
         {GraphCoordinates[{a -> b, b -> c, c -> a}], GraphCoordinates3D[{1 -> 2, 2 -> 3}], GraphCoordinates[{}]}"
      )
      .unwrap(),
      "{VertexCoordinateRules, VertexCoordinateRules, {}}"
    );
  }

  // `VertexRenderingFunction -> Automatic` keeps the default disks (it is
  // not applied as a function), so labels still appear.
  #[test]
  fn graph_plot_vertex_rendering_function_automatic() {
    assert_eq!(
      interpret(
        "g = GraphPlot[{1 -> 2, 2 -> 3}, VertexLabeling -> True, \
         VertexRenderingFunction -> Automatic]; \
         {Length[Cases[g, _Disk, Infinity]], \
         Length[Cases[g, _Text, Infinity]], \
         Length[Cases[g, _Automatic, Infinity]]}"
      )
      .unwrap(),
      "{3, 3, 0}"
    );
  }

  // `VertexLabeling -> True` still labels every vertex when a
  // `VertexRenderingFunction` draws (or `None` leaves out) the markers:
  // the function replaces the marker, not the name label beside it.
  #[test]
  fn graph_plot_vertex_rendering_function_keeps_vertex_labeling() {
    assert_eq!(
      interpret(
        "f[opts___] := With[{g = GraphPlot[{1 -> 2, 2 -> 3}, opts]}, \
           {Length[Cases[g, _Text, Infinity]], \
            Length[Cases[g, _Disk, Infinity]], \
            Length[Cases[g, _vr, Infinity]]}]; \
         {f[VertexRenderingFunction -> (vr[#2] &)], \
          f[VertexLabeling -> True, VertexRenderingFunction -> (vr[#2] &)], \
          f[VertexLabeling -> True, \
            VertexRenderingFunction -> ({vr[#2], Text[#2, #1]} &)], \
          f[VertexLabeling -> True, VertexRenderingFunction -> None], \
          f[VertexRenderingFunction -> None]}"
      )
      .unwrap(),
      "{{0, 0, 3}, {3, 0, 3}, {6, 0, 3}, {3, 0, 0}, {0, 0, 0}}"
    );
  }

  // `VertexLabeling -> True` labels every vertex, `VertexRenderingFunction`
  // replaces (`None` drops) the spheres, and neither ends up as a
  // `Graphics3D` option.
  #[test]
  fn graph_plot_3d_vertex_labeling_and_rendering() {
    assert_eq!(
      interpret(
        "g = GraphPlot3D[{a -> b, b -> c}, VertexLabeling -> True, \
         VertexRenderingFunction -> None, Method -> \"SpringEmbedding\"]; \
         {Cases[g, Text[Style[l_, z_], i_, o_] :> {l, z, i, o}, Infinity], \
         Length[Cases[g, _Sphere, Infinity]], Options[g]}"
      )
      .unwrap(),
      "{{{a, 10, 1, {-1, -1}}, {b, 10, 2, {-1, -1}}, \
       {c, 10, 3, {-1, -1}}}, 0, {BaseStyle -> {Graphics3DBoxOptions -> \
       {Method -> {ShrinkWrap -> True}}}, Boxed -> False, \
       FormatType -> TraditionalForm, \
       Lighting -> {{Directional, GrayLevel[0.7], ImageScaled[{1, 1, 0}]}, \
       {Point, GrayLevel[0.9], ImageScaled[{0, 0, 0}], {0, 0, 0.07}}}}}"
    );
    assert_eq!(
      interpret(
        "g = GraphPlot3D[{1 -> 2}, VertexRenderingFunction -> (vf[#2] &)]; \
         {Cases[g, _vf, Infinity], Length[Cases[g, _Sphere, Infinity]]}"
      )
      .unwrap(),
      "{{vf[1], vf[2]}, 0}"
    );
    assert_eq!(
      interpret(
        "Length[Cases[GraphPlot3D[{1 -> 2}, \
         VertexRenderingFunction -> Automatic], _Sphere, Infinity]]"
      )
      .unwrap(),
      "2"
    );
  }

  // The legacy `EdgeRenderingFunction -> f` draws the edge from `u` to `v`
  // as `f[{pu, pv}, {u, v}]` in place of its tube (in the direction the
  // edge was given), and `None` leaves the edges out.
  #[test]
  fn graph_plot_3d_edge_rendering_function() {
    assert_eq!(
      interpret(
        "g = GraphPlot3D[{a -> b, c -> b}, EdgeRenderingFunction -> (e[#2] &)]; \
         {Cases[g, _e, Infinity], Length[Cases[g, _Tube, Infinity]]}"
      )
      .unwrap(),
      "{{e[{a, b}], e[{c, b}]}, 0}"
    );
    assert_eq!(
      interpret(
        "g = GraphPlot3D[{1 -> 2, 2 -> 3}, \
         EdgeRenderingFunction -> (Cylinder[#1, 0.05] &), \
         VertexRenderingFunction -> (Sphere[#1, 0.1] &)]; \
         c = Cases[g, Cylinder[{p_, q_}, r_] :> {p, q, r}, Infinity]; \
         s = Cases[g, Sphere[p_, r_] :> p, Infinity]; \
         {Length[c], c[[All, 3]], c[[1, 1]] == s[[1]], c[[1, 2]] == s[[2]], \
         c[[2, 1]] == s[[2]], c[[2, 2]] == s[[3]]}"
      )
      .unwrap(),
      "{2, {0.05, 0.05}, True, True, True, True}"
    );
    assert_eq!(
      interpret(
        "g = GraphPlot3D[{1 -> 2, 2 -> 3}, EdgeRenderingFunction -> None]; \
         {Length[Cases[g, _Tube, Infinity]], \
         Length[Cases[g, _Sphere, Infinity]], Options[g]}"
      )
      .unwrap(),
      "{0, 3, {BaseStyle -> {Graphics3DBoxOptions -> {Method -> \
       {ShrinkWrap -> True}}}, Boxed -> False, FormatType -> TraditionalForm, \
       Lighting -> {{Directional, GrayLevel[0.7], ImageScaled[{1, 1, 0}]}, \
       {Point, GrayLevel[0.9], ImageScaled[{0, 0, 0}], {0, 0, 0.07}}}}}"
    );
  }

  // Regression: `GraphPlot3D[{{u -> v, label}, …}]` drew a flat 2D
  // picture (its spheres as circles, its edges missing). The pairs are
  // labeled edges: each label sits at the middle of its edge, or is handed
  // to the legacy `EdgeRenderingFunction` as its third argument.
  #[test]
  fn graph_plot_3d_labeled_edges() {
    assert_eq!(
      interpret(
        "g = GraphPlot3D[{{1 -> 2, \"x\"}, {2 -> 3, \"y\"}, {3 -> 1, \"z\"}}]; \
         {Head[g], Length[Cases[g, _Tube, Infinity]], \
         Length[Cases[g, _Sphere, Infinity]], \
         Sort[Cases[g, Text[Style[l_, 10], {_, _, _}] :> l, Infinity]]}"
      )
      .unwrap(),
      "{Graphics3D, 1, 3, {x, y, z}}"
    );
    // The label is at the middle of its edge.
    assert_eq!(
      interpret(
        "g = GraphPlot3D[{{a -> b, 7}}]; pts = g[[1, 1]]; \
         Cases[g, Text[_, p_] :> Chop[p - Mean[pts]], Infinity]"
      )
      .unwrap(),
      "{{0, 0, 0}}"
    );
    assert_eq!(
      interpret(
        "g = GraphPlot3D[{{a -> b, \"x\"}, {c -> b, \"y\"}}, \
         EdgeRenderingFunction -> (e[#2, #3] &)]; \
         {Sort[Cases[g, _e, Infinity]], Length[Cases[g, _Text, Infinity]]}"
      )
      .unwrap(),
      "{{e[{a, b}, x], e[{c, b}, y]}, 0}"
    );
    assert_eq!(
      interpret(
        "g = GraphPlot3D[{{1 -> 2, 0}, {2 -> 3, 1}}, \
         EdgeRenderingFunction -> (Cylinder[#1, 0.05] &), \
         VertexRenderingFunction -> ({Red, Sphere[#1, 0.1]} &)]; \
         {Head[g], Length[Cases[g, _Cylinder, Infinity]], \
         Length[Cases[g, _Sphere, Infinity]]}"
      )
      .unwrap(),
      "{Graphics3D, 2, 3}"
    );
  }

  // The picture options come sorted by name, completed by wolframscript's
  // defaults; `PlotStyle` and `BaseStyle` merge into one sorted style list.
  #[test]
  fn graph_plot_3d_picture_options() {
    assert_eq!(
      interpret(
        "Options[GraphPlot3D[{1 -> 2}, ImageSize -> 300, Boxed -> True, \
         Lighting -> \"Neutral\", PlotLabel -> \"t\"]]"
      )
      .unwrap(),
      "{BaseStyle -> {Graphics3DBoxOptions -> {Method -> \
       {ShrinkWrap -> True}}}, Boxed -> True, FormatType -> TraditionalForm, \
       ImageSize -> 300, Lighting -> Neutral, PlotLabel -> t}"
    );
    assert_eq!(
      interpret(
        "Options[GraphPlot3D[{1 -> 2}, PlotStyle -> Gray, \
         BaseStyle -> {Red, 12}], BaseStyle]"
      )
      .unwrap(),
      "{BaseStyle -> {12, GrayLevel[0.5], RGBColor[1, 0, 0], \
       Graphics3DBoxOptions -> {Method -> {ShrinkWrap -> True}}}}"
    );
  }

  // Like a `GraphPlot`, a `GraphPlot3D` is laid out with edges 1 long on
  // average, however many vertices the graph has, so a fixed-size vertex
  // or edge drawing keeps its proportions.
  #[test]
  fn graph_plot_3d_has_unit_mean_edge_length() {
    for n in [4, 30] {
      assert_eq!(
        interpret(&format!(
          "e = Table[i -> Mod[i, {n}] + 1, {{i, {n}}}]; \
           g = GraphPlot3D[e, VertexRenderingFunction -> (f[#1] &)]; \
           p = Cases[g, f[q_] :> q, Infinity]; \
           Round[Mean[EuclideanDistance[p[[#[[1]]]], p[[#[[2]]]]] & \
           /@ List @@@ e], 0.001]"
        ))
        .unwrap(),
        "1.",
        "{n}-cycle"
      );
    }
  }

  // A square matrix is the graph's adjacency matrix, as for `GraphPlot`.
  // Its edges are undirected, in vertex order, even when it is not
  // symmetric; `DirectedEdges -> True` keeps their direction.
  #[test]
  fn graph_plot_3d_of_an_adjacency_matrix() {
    assert_eq!(
      interpret(
        "g = GraphPlot3D[{{0, 1, 1}, {1, 0, 0}, {1, 0, 0}}]; \
         {Cases[g, Tube[e_] :> e, Infinity], \
         Length[Cases[g, _Sphere, Infinity]]}"
      )
      .unwrap(),
      "{{{{1, 2}, {1, 3}}}, 3}"
    );
    assert_eq!(
      interpret(
        "g = GraphPlot3D[{{0, 0, 0}, {1, 0, 0}, {0, 1, 0}}, \
         EdgeShapeFunction -> (e[#2] &)]; \
         ToString[Cases[g, _e, Infinity], InputForm]"
      )
      .unwrap(),
      "{e[UndirectedEdge[1, 2]], e[UndirectedEdge[2, 3]]}"
    );
    assert_eq!(
      interpret(
        "g = GraphPlot3D[{{0, 0, 0}, {1, 0, 0}, {0, 1, 0}}, \
         DirectedEdges -> True, EdgeShapeFunction -> (e[#2] &)]; \
         ToString[Cases[g, _e, Infinity], InputForm]"
      )
      .unwrap(),
      "{e[DirectedEdge[2, 1]], e[DirectedEdge[3, 2]]}"
    );
  }

  // The modern shape options: `VertexShapeFunction -> f` draws vertex `v`
  // at `p` as `f[p, v, {d, d, d}]` and `EdgeShapeFunction -> f` the edge as
  // `f[{pu, pv}, edge]` — a rule of an edge list as an `UndirectedEdge` in
  // vertex order — in place of the spheres and tubes; `None` drops them.
  // `VertexLabels -> Automatic` labels the vertices. None of them is left
  // on the `Graphics3D`.
  #[test]
  fn graph_plot_3d_shape_functions_and_vertex_labels() {
    assert_eq!(
      interpret(
        "g = GraphPlot3D[{a -> b, c -> b}, EdgeShapeFunction -> (e[#2] &), \
         VertexShapeFunction -> (v[#2, Length[#3]] &)]; \
         {ToString[Cases[g, _e, Infinity], InputForm], Cases[g, _v, Infinity], \
         Length[Cases[g, _Tube | _Sphere, Infinity]], \
         Options[g, {VertexShapeFunction, EdgeShapeFunction}]}"
      )
      .unwrap(),
      "{{e[UndirectedEdge[a, b]], e[UndirectedEdge[b, c]]}, \
       {v[a, 3], v[b, 3], v[c, 3]}, 0, {}}"
    );
    assert_eq!(
      interpret(
        "g = GraphPlot3D[{a -> b, c -> b}, DirectedEdges -> True, \
         EdgeShapeFunction -> (e[#2] &)]; \
         ToString[Cases[g, _e, Infinity], InputForm]"
      )
      .unwrap(),
      "{e[DirectedEdge[a, b]], e[DirectedEdge[c, b]]}"
    );
    // The default sphere's diameter, 1/20 of the (unit) mean edge length.
    assert_eq!(
      interpret(
        "g = GraphPlot3D[{1 -> 2, 2 -> 3}, \
         VertexShapeFunction -> (v[#2, #3] &)]; \
         Cases[g, v[n_, {d_, d_, d_}] :> {n, Round[d, 0.001]}, Infinity]"
      )
      .unwrap(),
      "{{1, 0.05}, {2, 0.05}, {3, 0.05}}"
    );
    // A drawing function sees each endpoint where the vertex is drawn.
    assert_eq!(
      interpret(
        "g = GraphPlot3D[{1 -> 2, 2 -> 3}, \
         EdgeShapeFunction -> (Cylinder[#1, 0.05] &), \
         VertexShapeFunction -> (Sphere[#1, 0.1] &)]; \
         c = Cases[g, Cylinder[{p_, q_}, r_] :> {p, q}, Infinity]; \
         s = Cases[g, Sphere[p_, r_] :> p, Infinity]; \
         c == {s[[{1, 2}]], s[[{2, 3}]]}"
      )
      .unwrap(),
      "True"
    );
    assert_eq!(
      interpret(
        "g = GraphPlot3D[{1 -> 2, 2 -> 3}, VertexLabels -> Automatic, \
         VertexShapeFunction -> None, EdgeShapeFunction -> None]; \
         {Cases[g, Text[Style[l_, _], _, _] :> l, Infinity], \
         Length[Cases[g, _Sphere | _Tube, Infinity]], Options[g, VertexLabels]}"
      )
      .unwrap(),
      "{{1, 2, 3}, 0, {}}"
    );
  }

  // The layout is turned so its widest spread runs along x (then y, then
  // z): a path stretches across the picture from the default view, first
  // vertex on the left.
  #[test]
  fn graph_plot_3d_lays_a_path_along_x() {
    assert_eq!(
      interpret(
        "p = Cases[GraphPlot3D[Table[i -> i + 1, {i, 9}], \
         VertexRenderingFunction -> (f[#1] &)], f[q_] :> q, Infinity]; \
         s = Max[#] - Min[#] & /@ Transpose[p]; \
         {s[[1]] > s[[2]] >= s[[3]], p[[1, 1]] < 0 < p[[-1, 1]]}"
      )
      .unwrap(),
      "{True, True}"
    );
  }

  #[test]
  fn graph_plot_3d_is_graphics3d() {
    assert_eq!(
      interpret("Head[GraphPlot3D[{1 -> 2, 2 -> 3, 3 -> 1, 3 -> 4}]]").unwrap(),
      "Graphics3D"
    );
  }

  // Every edge is a tube between two vertex indices (sorted pairs), every
  // vertex a sphere, inside one GraphicsComplex.
  #[test]
  fn graph_plot_3d_draws_every_edge() {
    assert_eq!(
      interpret(
        "g = GraphPlot3D[{1 -> 2, 2 -> 3, 3 -> 1}][[1]]; {Length[Cases[g, _Line, Infinity]], Head[g], Cases[g, Tube[e_] :> e, Infinity], Length[Cases[g, _Sphere, Infinity]], Cases[g, _Hue, Infinity]}"
      )
      .unwrap(),
      "{0, GraphicsComplex, {{{1, 2}, {1, 3}, {2, 3}}}, 3, {Hue[0.6, 0.2, 0.8], Hue[0.6, 0.6, 1]}}"
    );
  }

  /// `PlotStyle -> s` restyles the edge tubes, and the graph-drawing
  /// options are used up rather than left on the `Graphics3D`.
  #[test]
  fn graph_plot_3d_plot_style_restyles_the_edges() {
    assert_eq!(
      interpret(
        "g = GraphPlot3D[{1 -> 2, 2 -> 3}, PlotStyle -> Gray, \
         VertexLabeling -> False, ImageSize -> 300]; \
         {Cases[g[[1]], _GrayLevel | _Hue, Infinity], Rest[List @@ g]}"
      )
      .unwrap(),
      "{{GrayLevel[0.5], Hue[0.6, 0.6, 1]}, {BaseStyle -> {GrayLevel[0.5], \
       Graphics3DBoxOptions -> {Method -> {ShrinkWrap -> True}}}, \
       Boxed -> False, FormatType -> TraditionalForm, ImageSize -> 300, \
       Lighting -> {{Directional, GrayLevel[0.7], ImageScaled[{1, 1, 0}]}, \
       {Point, GrayLevel[0.9], ImageScaled[{0, 0, 0}], {0, 0, 0.07}}}}}"
    );
  }

  #[test]
  fn large_connected_graph_uses_force_directed_layout() {
    assert_eq!(
      interpret(
        "e = Table[i -> Mod[2 i, 13], {i, 1, 12}]; ExportString[GraphPlot[e], \"SVG\"] =!= ExportString[GraphPlot[e, Method -> \"CircularEmbedding\"], \"SVG\"]"
      )
      .unwrap(),
      "True"
    );
  }

  #[test]
  fn small_graphs_with_multiple_cycles_use_a_spring_layout() {
    assert_eq!(
      interpret(
        "e={1->2,2->3,3->4,4->1,1->5,5->6,6->4}; \
         ExportString[GraphPlot[e],\"SVG\"] =!= \
         ExportString[GraphPlot[e,Method->\"CircularEmbedding\"],\"SVG\"]"
      )
      .unwrap(),
      "True"
    );
  }

  #[test]
  fn spring_layout_escapes_a_crossed_local_minimum() {
    let coordinates = interpret(
      "Flatten[GraphEmbedding[Graph[{1->2,2->3,3->4,4->1,1->5,5->6,6->4}]]]",
    )
    .unwrap();
    let coordinates: Vec<f64> = coordinates
      .trim_matches(['{', '}'])
      .split(',')
      .map(|v| v.trim().parse().unwrap())
      .collect();
    let points: Vec<_> = coordinates
      .as_chunks::<2>()
      .0
      .iter()
      .map(|p| (p[0], p[1]))
      .collect();
    let edges = [(0, 1), (1, 2), (2, 3), (3, 0), (0, 4), (4, 5), (5, 3)];
    let side = |a: (f64, f64), b: (f64, f64), c: (f64, f64)| {
      (b.0 - a.0) * (c.1 - a.1) - (b.1 - a.1) * (c.0 - a.0)
    };
    // Wolfram's spring drawing is planar. A single sunflower start used
    // to trap two of these three paths in a crossed, flattened drawing.
    for (i, &(a, b)) in edges.iter().enumerate() {
      for &(c, d) in &edges[i + 1..] {
        if a == c || a == d || b == c || b == d {
          continue;
        }
        let crosses = side(points[a], points[b], points[c])
          * side(points[a], points[b], points[d])
          < -1e-8
          && side(points[c], points[d], points[a])
            * side(points[c], points[d], points[b])
            < -1e-8;
        assert!(!crosses, "edges {a}-{b} and {c}-{d}: {points:?}");
      }
    }
  }

  #[test]
  fn small_connected_graph_keeps_circular_layout() {
    assert_eq!(
      interpret(
        "e = {1 -> 2, 2 -> 3, 3 -> 1, 3 -> 4}; ExportString[GraphPlot[e], \"SVG\"] === ExportString[GraphPlot[e, Method -> \"CircularEmbedding\"], \"SVG\"]"
      )
      .unwrap(),
      "True"
    );
  }
}

mod simple_graph {
  use super::*;

  #[test]
  fn drops_self_loops_and_repeated_edges() {
    assert_eq!(
      interpret(
        "g = Graph[{1 -> 2, 2 -> 1, 1 -> 1, 2 -> 3, 2 -> 3}]; \
         {EdgeList[SimpleGraph[g]], \
         EdgeList[SimpleGraph[Graph[{1 <-> 2, 2 <-> 1, 3 <-> 3, 2 <-> 3}]]], \
         VertexList[SimpleGraph[Graph[{1 <-> 1, 2 <-> 3}]]], \
         EdgeList[SimpleGraph[{1 <-> 2, 1 <-> 2}]]}"
      )
      .unwrap(),
      "{{1 \u{f3d5} 2, 2 \u{f3d5} 1, 2 \u{f3d5} 3}, {1 \u{f3d4} 2, 2 \u{f3d4} 3}, {1, 2, 3}, {1 \u{f3d4} 2}}"
    );
  }

  #[test]
  fn conversions_take_graph_options() {
    // UndirectedGraph[g, {opts}] stayed unevaluated.
    assert_eq!(
      interpret(
        "g = Graph[{1 -> 2, 2 -> 3}]; \
         {Head[UndirectedGraph[g, {VertexSize -> 3}]], \
         Options[SimpleGraph[UndirectedGraph[g, {VertexSize -> 3}]], VertexSize], \
         Options[DirectedGraph[Graph[{1 <-> 2}], VertexSize -> 2], VertexSize]}"
      )
      .unwrap(),
      "{Graph, {VertexSize -> {3}}, {VertexSize -> {2}}}"
    );
  }
}

mod canonical_graph {
  use super::*;

  #[test]
  fn relabels_by_refined_degree_as_wolfram_does() {
    assert_eq!(
      interpret(
        "EdgeList[CanonicalGraph[#]] & /@ {Graph[{a <-> b, a <-> c, a <-> d}], \
         Graph[{1 <-> 2, 1 <-> 3, 1 <-> 4, 4 <-> 5}], CycleGraph[5], \
         Graph[{1 <-> 2, 2 <-> 3, 3 <-> 4, 4 <-> 1, 1 <-> 3}]}"
      )
      .unwrap(),
      "{{1 \u{f3d4} 4, 2 \u{f3d4} 4, 3 \u{f3d4} 4}, \
       {1 \u{f3d4} 4, 2 \u{f3d4} 5, 3 \u{f3d4} 5, 4 \u{f3d4} 5}, \
       {1 \u{f3d4} 2, 1 \u{f3d4} 3, 2 \u{f3d4} 4, 3 \u{f3d4} 5, 4 \u{f3d4} 5}, \
       {1 \u{f3d4} 3, 1 \u{f3d4} 4, 2 \u{f3d4} 3, 2 \u{f3d4} 4, 3 \u{f3d4} 4}}"
    );
    assert_eq!(
      interpret("EdgeList[CanonicalGraph[Graph[{1 -> 2, 2 -> 3}]]]").unwrap(),
      "{2 \u{f3d5} 3, 3 \u{f3d5} 1}"
    );
  }

  #[test]
  fn interchangeable_vertices_do_not_exhaust_the_search() {
    // A triangle and a square, five leaves on each of their vertices: the
    // 35 leaves start out in one cell that only individualization splits,
    // and the leaves of one vertex can be labeled in 5! equivalent orders.
    // Whichever leaf the vertex order offers first, the form is the same.
    assert_eq!(
      interpret(
        "e = Join[{1 <-> 2, 2 <-> 3, 3 <-> 1, 4 <-> 5, 5 <-> 6, 6 <-> 7, \
           7 <-> 4}, Flatten[Table[v <-> 10 v + k, {v, 7}, {k, 5}]]]; \
         g = Graph[e]; h = Graph[Reverse[VertexList[g]], Reverse[e]]; \
         CanonicalGraph[g] === CanonicalGraph[h]"
      )
      .unwrap(),
      "True"
    );
  }

  #[test]
  fn isomorphic_graphs_become_identical() {
    assert_eq!(
      interpret(
        "CanonicalGraph[Graph[{1 <-> 2, 2 <-> 3, 3 <-> 4}]] === \
         CanonicalGraph[Graph[{c <-> a, b <-> d, a <-> d}]]"
      )
      .unwrap(),
      "True"
    );
  }
}

mod degree_and_spatial_graph_distributions {
  use super::*;

  #[test]
  fn a_degree_sequence_is_realized_by_a_simple_graph() {
    assert_eq!(
      interpret(
        "g = RandomGraph[DegreeGraphDistribution[{2, 3, 2, 3, 2}]]; \
         {VertexDegree[g], SimpleGraphQ[g]}"
      )
      .unwrap(),
      "{{2, 3, 2, 3, 2}, True}"
    );
    assert_eq!(
      interpret("RandomGraph[DegreeGraphDistribution[{1, 1, 1}]]").unwrap(),
      "RandomGraph[DegreeGraphDistribution[{1, 1, 1}]]"
    );
  }

  #[test]
  fn spatial_graphs_join_points_within_the_radius() {
    assert_eq!(
      interpret(
        "g = RandomGraph[SpatialGraphDistribution[20, 0.3]]; \
         c = GraphEmbedding[g]; \
         {VertexCount[g], Length[c], \
          AllTrue[EdgeList[g], Norm[c[[#[[1]]]] - c[[#[[2]]]]] <= 0.3 &]}"
      )
      .unwrap(),
      "{20, 20, True}"
    );
  }
}

/// `Background -> color` on `Graph` / `GraphPlot` paints the panel behind
/// the drawing instead of being ignored.
mod graph_background {
  use super::*;

  #[test]
  fn graph_plot_background_fills_panel() {
    let svg = interpret(
      "ExportString[GraphPlot[{1 -> 2, 2 -> 3}, Background -> Red], \"SVG\"]",
    )
    .unwrap();
    assert!(
      svg.contains("<rect width=\"360\" height=\"23\" fill=\"rgb(255,0,0)\"/>")
    );
  }

  #[test]
  fn graph_background_fills_panel() {
    let svg = interpret(
      "ExportString[Graph[{1 -> 2}, Background -> LightBlue], \"SVG\"]",
    )
    .unwrap();
    assert!(
      svg.contains("<rect width=") && svg.contains("fill=\"rgb(222,240,255)\"")
    );
  }

  #[test]
  fn graph_without_background_has_no_panel() {
    let svg = interpret("ExportString[Graph[{1 -> 2}], \"SVG\"]").unwrap();
    assert!(!svg.contains("<rect width="));
  }

  #[test]
  fn graph_prolog_and_epilog_follow_vertex_coordinates() {
    // Prolog / Epilog are written in the caller's coordinates: the point at
    // the first vertex's position must land on top of that vertex.
    let svg = interpret(
      "ExportString[GraphPlot[{1 -> 2}, VertexCoordinateRules -> {1 -> {-3, 0}, 2 -> {3, 0}}, PlotRange -> 5, Prolog -> {Red, Point[{-3, 0}]}, Epilog -> {Blue, Point[{3, 0}]}], \"SVG\"]",
    )
    .unwrap();
    assert!(svg.contains(
      "<circle cx=\"71.80\" cy=\"179.50\" r=\"1.44\" fill=\"rgb(255,0,0)\"/>"
    ));
    assert!(svg.contains(
      "<circle cx=\"287.20\" cy=\"179.50\" r=\"1.44\" fill=\"rgb(0,0,255)\"/>"
    ));
    let red = svg.find("rgb(255,0,0)").unwrap();
    let blue = svg.find("rgb(0,0,255)").unwrap();
    let vertex = svg.find("<ellipse").unwrap();
    assert!(red < vertex && vertex < blue);
  }

  #[test]
  fn graph_scalar_plot_range_is_symmetric_window() {
    let a = interpret(
      "ExportString[Graph[{1 -> 2}, VertexCoordinates -> {{-3, 0}, {3, 0}}, PlotRange -> 5], \"SVG\"]",
    )
    .unwrap();
    let b = interpret(
      "ExportString[Graph[{1 -> 2}, VertexCoordinates -> {{-3, 0}, {3, 0}}, PlotRange -> {{-5, 5}, {-5, 5}}], \"SVG\"]",
    )
    .unwrap();
    assert_eq!(a, b);
  }

  /// The `(cx, cy)` centers of the vertex markers of a graph's SVG.
  fn vertex_centers(svg: &str) -> Vec<(f64, f64)> {
    svg
      .split("<ellipse cx=\"")
      .skip(1)
      .map(|rest| {
        let (cx, rest) = rest.split_once('"').unwrap();
        let cy = rest
          .split_once("cy=\"")
          .unwrap()
          .1
          .split_once('"')
          .unwrap()
          .0;
        (cx.parse().unwrap(), cy.parse().unwrap())
      })
      .collect()
  }

  #[test]
  fn graph_plot_range_windows_a_computed_layout() {
    // Over a computed layout, `PlotRange` is a window onto Wolfram's
    // embedding units: edges about 1 long, the lowest coordinates at 0.
    // A window much larger than the graph shows it small in its lower left
    // corner, its lowest vertices 0.2 units in from the window's edges,
    // instead of being ignored (the graph filling the whole picture).
    let svg = interpret(
      "ExportString[Graph[{1 <-> 2, 2 <-> 3, 3 <-> 1, 3 <-> 4, 4 <-> 5, \
       5 <-> 6, 6 <-> 4}, PlotRange -> {{-0.2, 7}, {-0.2, 7}}, \
       ImageSize -> 200], \"SVG\"]",
    )
    .unwrap();
    let centers = vertex_centers(&svg);
    assert_eq!(centers.len(), 6);
    let min_x = centers.iter().map(|c| c.0).fold(f64::INFINITY, f64::min);
    let max_y = centers.iter().map(|c| c.1).fold(0.0, f64::max);
    // The plot area is 199 points across: 0.2 of the 7.2 units is 5.53.
    assert!((min_x - 5.53).abs() < 0.02, "{svg}");
    assert!((max_y - (199.0 - 5.53)).abs() < 0.02, "{svg}");
    // Two triangles joined by an edge span about 3 units.
    for (x, y) in &centers {
      assert!(*x < 200.0 * 4.0 / 7.2 && *y > 200.0 * (1.0 - 2.0 / 7.2));
    }
  }

  #[test]
  fn graph_plot_range_crops_a_computed_layout() {
    // A window covering only the left part of the embedding cuts the
    // graph: vertices beyond it fall outside the picture.
    let svg = interpret(
      "ExportString[Graph[{1 <-> 2, 2 <-> 3, 3 <-> 1, 3 <-> 4, 4 <-> 5, \
       5 <-> 6, 6 <-> 4}, PlotRange -> {{-0.2, 1}, {-0.2, 1}}, \
       ImageSize -> 200], \"SVG\"]",
    )
    .unwrap();
    let centers = vertex_centers(&svg);
    assert!(centers.iter().any(|c| c.0 > 200.0), "{svg}");
    assert!(centers.iter().any(|c| c.0 < 200.0), "{svg}");
  }
}

mod graph_hub {
  use super::*;

  #[test]
  fn undirected_counts_distinct_neighbors() {
    // Self-loops and repeated edges do not count.
    assert_eq!(
      interpret(
        "{GraphHub[Graph[{UndirectedEdge[1, 2], UndirectedEdge[2, 3], \
         UndirectedEdge[3, 1], UndirectedEdge[3, 4], UndirectedEdge[4, 5], \
         UndirectedEdge[5, 6], UndirectedEdge[6, 4]}]], \
         GraphHub[Graph[{UndirectedEdge[1, 2], UndirectedEdge[1, 1]}]], \
         GraphHub[Graph[{UndirectedEdge[1, 2], UndirectedEdge[1, 2], \
         UndirectedEdge[3, 4], UndirectedEdge[3, 5]}]], \
         GraphHub[{UndirectedEdge[1, 2], UndirectedEdge[2, 3]}], \
         GraphHub[Graph[{a, b}, {}]], GraphHub[Graph[{}]]}"
      )
      .unwrap(),
      "{{3, 4}, {1, 2}, {3}, {2}, {a, b}, {}}"
    );
  }

  #[test]
  fn directed_in_out_and_total() {
    assert_eq!(
      interpret(
        "g = Graph[{1 -> 2, 1 -> 3, 4 -> 1}]; \
         {GraphHub[g], GraphHub[g, \"In\"], GraphHub[g, \"Out\"], \
         GraphHub[Graph[{1 -> 2, 2 -> 1, 3 -> 4}]], \
         GraphHub[Graph[{1 -> 2, 1 -> 2, 3 -> 4}], \"Out\"]}"
      )
      .unwrap(),
      "{{1}, {1, 2, 3}, {1}, {1, 2}, {1, 3}}"
    );
  }

  #[test]
  fn invalid_arguments_stay_unevaluated() {
    assert_eq!(
      interpret("{GraphHub[5], GraphHub[Graph[{1 -> 2}], \"All\"]}").unwrap(),
      "{GraphHub[5], GraphHub[Graph[<2>, <1>], All]}"
    );
  }
}

/// A graph is drawn in Wolfram's look: light blue vertices with a
/// translucent black outline, translucent blue edges, vertex sizes and
/// label positions as Wolfram computes them.
mod wolfram_graph_look {
  use super::*;

  fn svg(code: &str) -> String {
    interpret(&format!("ExportString[{code}, \"SVG\"]")).unwrap()
  }

  /// `(cx, rx)` of every ellipse in an SVG.
  fn ellipses(svg: &str) -> Vec<(f64, f64)> {
    let attr = |tag: &str, name: &str| -> f64 {
      let key = format!("{name}=\"");
      let start = tag.find(&key).unwrap() + key.len();
      tag[start..].split('"').next().unwrap().parse().unwrap()
    };
    svg
      .split("<ellipse ")
      .skip(1)
      .map(|t| (attr(t, "cx"), attr(t, "rx")))
      .collect()
  }

  #[test]
  fn default_colors_and_opacities() {
    let out = svg("Graph[{1 <-> 2, 2 <-> 3}]");
    // Hue[0.6, 0.5, 1] vertices outlined in GrayLevel[0] at Opacity[0.7].
    assert_eq!(out.matches("fill=\"rgb(128,179,255)\"").count(), 3);
    assert_eq!(out.matches("stroke-opacity=\"0.7\"").count(), 3);
    // Hue[0.6, 0.7, 0.7] edges at Opacity[0.7].
    assert_eq!(out.matches("stroke=\"rgb(54,104,179)\"").count(), 2);
  }

  #[test]
  fn numeric_vertex_size_is_a_fraction_of_the_closest_pair() {
    // The closest vertices are 1 apart, so the diameter is 0.3.
    let out = svg(
      "Graph[{1 <-> 2, 2 <-> 3}, VertexSize -> 0.3, \
       VertexCoordinates -> {{0, 0}, {1, 0}, {3, 0}}]",
    );
    let e = ellipses(&out);
    let unit = e[1].0 - e[0].0;
    for (_, rx) in &e {
      assert!((rx / unit - 0.15).abs() < 1e-3, "{e:?}");
    }
  }

  #[test]
  fn per_vertex_sizes() {
    let out = svg(
      "Graph[{1 <-> 2, 2 <-> 3}, VertexSize -> {2 -> 0.5}, \
       VertexCoordinates -> {{0, 0}, {1, 0}, {3, 0}}]",
    );
    let e = ellipses(&out);
    let unit = e[1].0 - e[0].0;
    assert!((e[1].1 / unit - 0.25).abs() < 1e-3, "{e:?}");
    // The others keep the automatic size (0.0302 for an extent of 3).
    assert!((e[0].1 / unit - 0.030_24).abs() < 1e-3, "{e:?}");
  }

  #[test]
  fn named_vertex_sizes() {
    let out = svg(
      "Graph[{1 <-> 2}, VertexSize -> Large, \
       VertexCoordinates -> {{0, 0}, {2, 0}}]",
    );
    let e = ellipses(&out);
    let unit = (e[1].0 - e[0].0) / 2.0;
    assert!((e[0].1 / unit - 0.4).abs() < 1e-3, "{e:?}");
  }

  #[test]
  fn vertex_shape_function_names_per_vertex() {
    let out = svg(
      "CycleGraph[4, VertexShapeFunction -> \
       {1 -> \"Square\", 2 -> \"Diamond\", 3 -> \"Star\"}]",
    );
    // A square (rect, besides the background), a diamond and a star
    // (polygons), and one disk.
    assert_eq!(out.matches("<rect").count() - 1, 1, "{out}");
    assert_eq!(out.matches("<polygon").count(), 2, "{out}");
    assert_eq!(out.matches("<ellipse").count(), 1, "{out}");
  }

  #[test]
  fn edge_labels_from_edge_weights() {
    let out = svg(
      "Graph[{1 <-> 2, 2 <-> 3}, EdgeWeight -> {4, 7}, \
       EdgeLabels -> \"EdgeWeight\"]",
    );
    assert!(
      out.contains(">4</text>") && out.contains(">7</text>"),
      "{out}"
    );
  }

  #[test]
  fn name_labels_sit_above_right_of_the_vertex() {
    let out = svg("Graph[{1 <-> 2}, VertexLabels -> \"Name\"]");
    assert_eq!(out.matches("text-anchor=\"start\"").count(), 2, "{out}");
  }

  #[test]
  fn graph_plot_of_rules_draws_plain_lines() {
    assert!(!svg("GraphPlot[{1 -> 2, 2 -> 3, 3 -> 1}]").contains("<polygon"));
    assert!(!svg("TreePlot[{1 -> 2, 1 -> 3}]").contains("<polygon"));
    // A directed Graph keeps its arrows.
    assert!(svg("GraphPlot[Graph[{1 -> 2}]]").contains("<polygon"));
  }

  #[test]
  fn highlight_thick_style() {
    let out = svg(
      "HighlightGraph[CycleGraph[4], Graph[{1 <-> 2}], \
       GraphHighlightStyle -> \"Thick\"]",
    );
    // Light red vertices outlined in dark red, the edge dark red.
    assert_eq!(out.matches("fill=\"rgb(217,128,128)\"").count(), 2, "{out}");
    assert!(out.contains("stroke=\"rgb(179,0,0)\""), "{out}");
  }
}

/// The named graphs carry Wolfram's layout, and the named embeddings place
/// the vertices as Wolfram does.
mod wolfram_graph_layouts {
  use super::*;

  #[test]
  fn named_graphs_carry_their_layout() {
    for (code, expected) in [
      ("CycleGraph[4]", "{GraphLayout -> \"CircularEmbedding\"}"),
      ("StarGraph[4]", "{GraphLayout -> \"StarEmbedding\"}"),
      ("WheelGraph[5]", "{GraphLayout -> \"StarEmbedding\"}"),
      ("CompleteGraph[4]", "{GraphLayout -> \"StarEmbedding\"}"),
      (
        "CompleteGraph[5]",
        "{GraphLayout -> {\"CircularEmbedding\", \"OptimalOrder\" -> False}}",
      ),
      (
        "GridGraph[{2, 3}]",
        "{GraphLayout -> {\"GridEmbedding\", \"Dimension\" -> {2, 3}}}",
      ),
      (
        "TuranGraph[7, 3]",
        "{GraphLayout -> {\"MultipartiteLayout\", \"VertexPartition\" -> {3, 2, 2}}}",
      ),
      (
        "KnightTourGraph[3, 4]",
        "{GraphLayout -> {\"VertexLayout\" -> {\"GridEmbedding\", \"Dimension\" -> {4, 3}}, \"PackingLayout\" -> None}}",
      ),
    ] {
      assert_eq!(
        interpret(&format!("ToString[Options[{code}], InputForm]")).unwrap(),
        expected,
        "{code}"
      );
    }
  }

  #[test]
  fn petersen_graph_coordinates() {
    assert_eq!(
      interpret(
        "c = VertexCoordinates /. Options[PetersenGraph[]]; \
         Max[Abs[Flatten[c - {{0.951, 0.309}, {0.588, -0.809}, \
         {-0.588, -0.809}, {-0.951, 0.309}, {0, 1}, {1.902, 0.618}, \
         {1.176, -1.618}, {-1.176, -1.618}, {-1.902, 0.618}, {0, 2}}]]] < 0.001"
      )
      .unwrap(),
      "True"
    );
  }

  #[test]
  fn grid_embedding() {
    assert_eq!(
      interpret("GraphEmbedding[GridGraph[{2, 3}]]").unwrap(),
      "{{1., 1.}, {1., 2.}, {2., 1.}, {2., 2.}, {3., 1.}, {3., 2.}}"
    );
  }

  #[test]
  fn disconnected_grid_components_keep_their_lattices_and_pack_separately() {
    // Coordinates verified with wolframscript. In particular, vertex 11
    // occupies its own packing rectangle instead of filling the large grid.
    assert_eq!(
      interpret(
        "Round[GraphEmbedding[Graph[Range[12], \
         {1<->2,2<->3,3<->4,5<->6,7<->8,1<->5,6<->10,8<->12,9<->10}, \
         GraphLayout->{\"GridEmbedding\",\"Dimension\"->{4,3}}]],0.001]"
      )
      .unwrap(),
      "{{0.25, -3.25}, {0.25, -2.25}, {0.25, -1.25}, {0.25, -0.25}, {1.25, -3.25}, {1.25, -2.25}, {1.75, -2.25}, {1.75, -1.25}, {1.25, -1.25}, {1.25, -0.25}, {1.75, -3.}, {1.75, -0.25}}"
    );
    assert_eq!(
      interpret(
        "Round[GraphEmbedding[Graph[Range[6],{1<->2,3<->4,5<->6}, \
         GraphLayout->{\"GridEmbedding\",\"Dimension\"->{3,2}}]],0.001]"
      )
      .unwrap(),
      "{{0.125, -1.125}, {0.125, -0.125}, {0.375, -1.125}, {0.375, -0.125}, {0.625, -1.125}, {0.625, -0.125}}"
    );
  }

  #[test]
  fn star_embedding() {
    assert_eq!(
      interpret("Round[GraphEmbedding[StarGraph[5]], 0.001]").unwrap(),
      "{{0., 0.}, {0., -1.}, {1., 0.}, {0., 1.}, {-1., 0.}}"
    );
  }

  #[test]
  fn multipartite_embedding() {
    assert_eq!(
      interpret(
        "Max[Abs[Flatten[GraphEmbedding[CompleteGraph[{2, 3}]] - \
         {{0, -0.1795}, {0, 0.1795}, {1, -0.359}, {1, 0}, {1, 0.359}}]]] < 0.0001"
      )
      .unwrap(),
      "True"
    );
  }

  #[test]
  fn bipartite_embedding() {
    assert_eq!(
      interpret(
        "Round[GraphEmbedding[Graph[{1 <-> 2, 2 <-> 3, 3 <-> 4}, \
         GraphLayout -> \"BipartiteEmbedding\"]], 0.001]"
      )
      .unwrap(),
      "{{0., -0.334}, {1.336, -0.334}, {0., 0.334}, {1.336, 0.334}}"
    );
  }

  #[test]
  fn radial_embedding_puts_the_root_in_the_middle() {
    assert_eq!(
      interpret(
        "Round[GraphEmbedding[StarGraph[5, GraphLayout -> \
         \"RadialEmbedding\"]], 0.001]"
      )
      .unwrap(),
      "{{0.707, 0.707}, {0., 1.414}, {0., 0.}, {1.414, 0.}, {1.414, 1.414}}"
    );
  }

  #[test]
  fn radial_embedding_draws_each_component_on_its_own() {
    // Every piece is embedded separately (a path along a line from the end
    // that comes first, a single edge from the right) and the pieces are
    // packed below each other, the largest first, padded by 3/16.
    assert_eq!(
      interpret(
        "Round[1000 GraphEmbedding[Graph[{1 <-> 2, 3 <-> 4, 4 <-> 5}, \
         GraphLayout -> \"RadialEmbedding\"]]]"
      )
      .unwrap(),
      "{{1188, -563}, {188, -563}, {188, -188}, {1188, -188}, {2188, -188}}"
    );
    // A star keeps its radial shape next to the other pieces: the hub is
    // one unit from every leaf.
    assert_eq!(
      interpret(
        "With[{p = GraphEmbedding[Graph[{1 <-> 2, 1 <-> 3, 1 <-> 4, \
         5 <-> 6, 7 <-> 8}, GraphLayout -> \"RadialEmbedding\"]]}, \
         {Round[EuclideanDistance[p[[1]], #] & /@ p[[2 ;; 4]], 0.001], \
          p[[5, 2]] == p[[6, 2]], p[[7, 2]] == p[[8, 2]], \
          p[[5, 2]] > p[[7, 2]]}]"
      )
      .unwrap(),
      "{{1., 1., 1.}, True, True, True}"
    );
  }

  #[test]
  fn spring_embedding_draws_each_component_on_its_own() {
    // The paths lie on horizontal lines with unit steps, below the
    // larger piece; nothing overlaps.
    assert_eq!(
      interpret(
        "With[{p = GraphEmbedding[Graph[{1 <-> 2, 2 <-> 3, 3 <-> 1, \
         3 <-> 4, 5 <-> 6, 6 <-> 7, 8 <-> 9}, \
         GraphLayout -> \"SpringEmbedding\"]]}, \
         {Round[p[[5 ;; 7]] - Table[p[[7]], 3], 0.001], \
          Round[p[[8]] - p[[9]], 0.001], \
          Min[p[[1 ;; 4, 2]]] > p[[5, 2]] > p[[8, 2]], \
          DuplicateFreeQ[Round[p, 0.001]]}]"
      )
      .unwrap(),
      "{{{2., 0.}, {1., 0.}, {0., 0.}}, {1., 0.}, True, True}"
    );
  }

  #[test]
  fn graph_plot_radial_drawing_is_the_radial_embedding() {
    // `"RadialDrawing"` is the legacy name of the method.
    assert_eq!(
      interpret(
        "GraphPlot[{1 -> 2, 3 -> 4, 4 -> 5, 4 -> 6}, \
         Method -> \"RadialDrawing\"][[1, 1]] == \
         GraphPlot[{1 -> 2, 3 -> 4, 4 -> 5, 4 -> 6}, \
         Method -> \"RadialEmbedding\"][[1, 1]]"
      )
      .unwrap(),
      "True"
    );
    assert_eq!(
      interpret(
        "Round[1000 GraphPlot[{1 -> 2, 3 -> 4, 4 -> 5}, \
         Method -> \"RadialDrawing\"][[1, 1]]]"
      )
      .unwrap(),
      "{{1188, -563}, {188, -563}, {188, -188}, {1188, -188}, {2188, -188}}"
    );
  }

  /// A single edge lies flat with its first vertex at the right, alone or
  /// as one of several components; a longer path starts at the end that
  /// comes first among the vertices. The components are stacked from the
  /// origin downward, the largest on top, each padded on every side.
  #[test]
  fn radial_drawing_of_paths_and_components() {
    let plot = |edges: &str| {
      interpret(&format!(
        "Round[10000 GraphPlot[{edges}, Method -> \"RadialDrawing\"][[1, 1]]]"
      ))
      .unwrap()
    };
    assert_eq!(plot("{1 -> 2}"), "{{10000, 0}, {0, 0}}");
    assert_eq!(plot("{2 -> 1}"), "{{10000, 0}, {0, 0}}");
    assert_eq!(plot("{3 -> 2, 2 -> 1}"), "{{0, 0}, {10000, 0}, {20000, 0}}");
    assert_eq!(
      plot("{1 -> 2, 5 -> 4, 4 -> 3}"),
      "{{11875, -5625}, {1875, -5625}, {1875, -1875}, {11875, -1875}, \
       {21875, -1875}}"
    );
    assert_eq!(
      plot("{1 -> 2, 3 -> 4, 4 -> 5, 5 -> 6, 7 -> 8, 8 -> 9}"),
      "{{12500, -12501}, {2500, -12501}, {2500, -2500}, {12500, -2500}, \
       {22500, -2500}, {32500, -2500}, {2500, -7500}, {12500, -7500}, \
       {22500, -7500}}"
    );
    // A star keeps its shape beside an edge.
    assert_eq!(
      interpret(
        "Round[1000 GraphPlot[{1 -> 2, 3 -> 4, 4 -> 5, 4 -> 6}, \
         Method -> \"RadialDrawing\"][[1, 1]]]"
      )
      .unwrap(),
      "{{1265, -2294}, {265, -2294}, {265, -265}, {1131, -765}, \
       {1131, -1765}, {1997, -265}}"
    );
    // The embedding of the graph is the plot's.
    assert_eq!(
      interpret(
        "GraphEmbedding[Graph[{1 -> 2, 3 -> 4, 4 -> 5}, \
         GraphLayout -> \"RadialEmbedding\"]] == GraphPlot[{1 -> 2, 3 -> 4, \
         4 -> 5}, Method -> \"RadialEmbedding\"][[1, 1]]"
      )
      .unwrap(),
      "True"
    );
  }

  /// A radial drawing is scaled so the root mean square of its edge
  /// lengths is 1: the edges between two rings, and those closing a
  /// cycle, are not all of one length.
  #[test]
  fn radial_drawing_has_unit_root_mean_square_edge() {
    assert_eq!(
      interpret(
        "p = GraphPlot[{1 -> 2, 1 -> 3, 1 -> 4, 2 -> 5, 2 -> 6, 3 -> 7, 3 -> 8, \
         4 -> 9, 4 -> 10}, Method -> \"RadialDrawing\"][[1, 1]]; \
         Round[10^6 {Norm[p[[1]] - p[[2]]], Norm[p[[1]] - p[[5]]], \
         Norm[p[[2]] - p[[5]]]}]"
      )
      .unwrap(),
      "{858356, 1716713, 1063773}"
    );
    assert_eq!(
      interpret(
        "Round[10000 GraphPlot[{1 -> 2, 2 -> 3, 1 -> 3}, \
         Method -> \"RadialDrawing\"][[1, 1]]]"
      )
      .unwrap(),
      "{{7071, 0}, {0, 0}, {14142, 0}}"
    );
    assert_eq!(
      interpret(
        "Round[10000 GraphPlot[{1 -> 2, 1 -> 3, 1 -> 4, 2 -> 3, 4 -> 5, 4 -> 6, \
         5 -> 6}, Method -> \"RadialDrawing\"][[1, 1]]]"
      )
      .unwrap(),
      "{{4492, 8985}, {0, 13477}, {0, 4492}, {10845, 8985}, {13477, 0}, \
       {13477, 17969}}"
    );
  }

  #[test]
  fn radial_embedding_layer_size_function_spaces_the_rings() {
    // Ring k lies f[k] beyond ring k - 1: 1/3 and then 1/9 out, in the
    // scale that makes the root mean square of the two edges 1.
    assert_eq!(
      interpret(
        "Round[GraphEmbedding[Graph[{1 -> 2, 2 -> 3}, GraphLayout -> \
         {\"RadialEmbedding\", \"RootVertex\" -> 1, \
         \"LayerSizeFunction\" -> (3^-# &)}]], 0.001]"
      )
      .unwrap(),
      "{{0., 1.7890000000000001}, {0., 0.447}, {0., 0.}}"
    );
  }

  #[test]
  fn layered_embedding_layer_size_function_sizes_each_layer() {
    assert_eq!(
      interpret(
        "GraphEmbedding[Graph[{1 -> 2, 2 -> 3, 3 -> 4}, GraphLayout -> \
         {\"LayeredDigraphEmbedding\", \
         \"LayerSizeFunction\" -> (1/2^# &)}]]"
      )
      .unwrap(),
      "{{0., 0.875}, {0., 0.375}, {0., 0.125}, {0., 0.}}"
    );
    // A non-numeric layer size falls back to one unit.
    assert_eq!(
      interpret(
        "GraphEmbedding[Graph[{1 -> 2, 2 -> 3}, GraphLayout -> \
         {\"LayeredDigraphEmbedding\", \"LayerSizeFunction\" -> (x &)}]]"
      )
      .unwrap(),
      "{{0., 2.}, {0., 1.}, {0., 0.}}"
    );
  }

  /// The vertex centers of a drawing, read off its SVG, rounded.
  fn svg_vertex_centers(code: &str) -> Vec<(i64, i64)> {
    let out = interpret(&format!("ExportString[{code}, \"SVG\"]")).unwrap();
    out
      .split("<ellipse ")
      .skip(1)
      .map(|e| {
        let attr = |name: &str| {
          let start = e.find(&format!("{name}=\"")).unwrap() + name.len() + 2;
          let len = e[start..].find('"').unwrap();
          e[start..start + len].parse::<f64>().unwrap().round() as i64
        };
        (attr("cx"), attr("cy"))
      })
      .collect()
  }

  #[test]
  fn tree_plot_center_draws_the_tree_radially() {
    // The root sits in the middle with its three children evenly around
    // it, the first one just past the top (at 150 degrees), then 270 and
    // 30 degrees.
    let pts = svg_vertex_centers("TreePlot[{1 -> 2, 1 -> 3, 1 -> 4}, Center]");
    assert_eq!(pts.len(), 4, "{pts:?}");
    let (cx, cy) = pts[0];
    let dist: Vec<i64> = pts[1..]
      .iter()
      .map(|&(x, y)| (((x - cx).pow(2) + (y - cy).pow(2)) as f64).sqrt() as i64)
      .collect();
    assert!(dist.iter().all(|d| (d - dist[0]).abs() <= 1), "{pts:?}");
    assert!(pts[1].0 < cx && pts[1].1 < cy, "{pts:?}");
    assert!(pts[2].0 == cx && pts[2].1 > cy, "{pts:?}");
    assert!(pts[3].0 > cx && pts[3].1 < cy, "{pts:?}");
  }

  #[test]
  fn tree_plot_center_roots_the_tree_at_its_source() {
    // Vertex 2 is the graph center, but the radial drawing hangs from
    // vertex 1, which nothing points at.
    let pts =
      svg_vertex_centers("TreePlot[{1 -> 2, 2 -> 3, 2 -> 4, 2 -> 5}, Center]");
    let root = pts[0];
    // Its one child takes the whole turn, so it lands straight below.
    let below_root = pts[1].0 == root.0 && pts[1].1 > root.1;
    assert!(below_root, "{pts:?}");
  }

  #[test]
  fn tree_plot_draws_a_graph_with_a_cycle_by_its_spanning_tree() {
    // The edge `3 -> 1` closes a cycle, so the graph is no tree; the
    // drawing hangs the breadth-first spanning tree from the root: 2 and 3
    // side by side below it, the root midway between them, and the chain
    // 4, 5, 6 straight below 3.
    let pts = svg_vertex_centers(
      "TreePlot[{1 -> 2, 2 -> 3, 3 -> 1, 3 -> 4, 4 -> 5, 5 -> 6}, Top, 1]",
    );
    assert_eq!(pts.len(), 6, "{pts:?}");
    let [root, two, three, four, five, six] = pts[..] else {
      unreachable!()
    };
    assert_eq!(two.1, three.1, "{pts:?}");
    assert!(root.1 < two.1, "{pts:?}");
    assert!((2 * root.0 - two.0 - three.0).abs() <= 1, "{pts:?}");
    for (upper, lower) in [(three, four), (four, five), (five, six)] {
      assert_eq!(upper.0, lower.0, "{pts:?}");
      assert!(upper.1 < lower.1, "{pts:?}");
    }
  }

  #[test]
  fn tree_plot_layer_size_function_shrinks_the_layers() {
    // A path drawn from the top: each layer half as deep as the one
    // before it, so the gaps between the vertices halve.
    let pts = svg_vertex_centers(
      "TreePlot[{1 -> 2, 2 -> 3, 3 -> 4}, Top, LayerSizeFunction -> (1/2^# &)]",
    );
    let gaps: Vec<i64> = pts.windows(2).map(|w| w[1].1 - w[0].1).collect();
    assert_eq!(gaps.len(), 3, "{pts:?}");
    assert!((gaps[0] - 2 * gaps[1]).abs() <= 2, "{gaps:?}");
    assert!((gaps[1] - 2 * gaps[2]).abs() <= 2, "{gaps:?}");
  }

  #[test]
  fn spiral_embedding_climbs_evenly() {
    // One vertex per equal step up a sphere seen from the side.
    assert_eq!(
      interpret(
        "e = GraphEmbedding[PathGraph[Range[5], GraphLayout -> \
         \"SpiralEmbedding\"]]; \
         Max[Abs[Differences[Differences[e[[All, 2]]]]]] < 10^-12"
      )
      .unwrap(),
      "True"
    );
  }

  #[test]
  fn circular_embedding_starts_past_the_top_and_reorders() {
    // Vertex 1 at 90° + 360°/n; the order follows the edges.
    assert_eq!(
      interpret(
        "Round[Mod[ArcTan @@@ GraphEmbedding[Graph[{1 <-> 2, 2 <-> 3, \
         3 <-> 1, 3 <-> 4, 4 <-> 5}, GraphLayout -> \
         \"CircularEmbedding\"]]/Degree, 360]]"
      )
      .unwrap(),
      "{162, 90, 234, 306, 18}"
    );
    assert_eq!(
      interpret(
        "Round[Mod[ArcTan @@@ GraphEmbedding[Graph[{1 <-> 2, 2 <-> 3, \
         3 <-> 1, 3 <-> 4, 4 <-> 5}, GraphLayout -> {\"CircularEmbedding\", \
         \"OptimalOrder\" -> False}]]/Degree, 360]]"
      )
      .unwrap(),
      "{162, 234, 306, 18, 90}"
    );
  }

  #[test]
  fn a_tree_is_drawn_tidily_from_its_center() {
    assert_eq!(
      interpret("GraphEmbedding[Graph[{1 <-> 2, 1 <-> 3, 2 <-> 4, 2 <-> 5}]]")
        .unwrap(),
      "{{0.8944271909999159, 1.7888543819998317}, {0.4472135954999579, \
       0.8944271909999159}, {1.3416407864998738, 0.8944271909999159}, \
       {0., 0.}, {0.8944271909999159, 0.}}"
    );
  }

  #[test]
  fn a_path_lies_on_a_line() {
    assert_eq!(
      interpret("GraphEmbedding[Graph[{3 <-> 1, 1 <-> 2, 2 <-> 4}]]").unwrap(),
      "{{0., 0.}, {1., 0.}, {2., 0.}, {3., 0.}}"
    );
  }

  #[test]
  fn layered_embedding_of_a_tree() {
    // Vertex 8 hangs straight below its parent 7, and 1 sits midway
    // between its children.
    assert_eq!(
      interpret(
        "e = GraphEmbedding[Graph[{1 <-> 2, 1 <-> 3, 2 <-> 4, 2 <-> 5, \
         3 <-> 6, 3 <-> 7, 7 <-> 8}, GraphLayout -> {\"LayeredEmbedding\", \
         \"RootVertex\" -> 1}]]; \
         {e[[8, 1]] == e[[7, 1]], e[[1, 1]] == (e[[2, 1]] + e[[3, 1]])/2}"
      )
      .unwrap(),
      "{True, True}"
    );
  }

  /// Regression: a digraph listing every edge in both directions (a
  /// symmetric digraph, as old `GraphPlot` inputs spell an undirected
  /// graph) had no source, so the depth-first walk strung its vertices
  /// out in one column. The pairs are read as edges from the vertex
  /// listed first, so the diamond layers like its directed version.
  #[test]
  fn layered_digraph_embedding_of_edge_pairs() {
    let diamond = "{1 -> 2, 1 -> 3, 2 -> 4, 3 -> 4}";
    let pairs = "{1 -> 2, 2 -> 1, 1 -> 3, 3 -> 1, 2 -> 4, 4 -> 2, \
                 3 -> 4, 4 -> 3}";
    let embedding = |edges: &str| {
      interpret(&format!(
        "GraphEmbedding[Graph[{edges}, \
         GraphLayout -> \"LayeredDigraphEmbedding\"]]"
      ))
      .unwrap()
    };
    assert_eq!(embedding(pairs), embedding(diamond));
    // Three layers: 1 on top, 2 and 3 side by side, 4 at the bottom.
    assert_eq!(
      interpret(&format!(
        "e = GraphEmbedding[Graph[{pairs}, \
         GraphLayout -> \"LayeredDigraphEmbedding\"]]; \
         {{Length[Union[e[[All, 2]]]], e[[2, 2]] == e[[3, 2]], \
         e[[1, 2]] > e[[2, 2]] > e[[4, 2]]}}"
      ))
      .unwrap(),
      "{3, True, True}"
    );
  }

  /// `GraphPlot`'s legacy `Method -> "LayeredDigraphDrawing"` is the
  /// layered digraph embedding, drawn on its unit grid (neighbors in a
  /// layer one unit apart) rather than rescaled to unit mean edge length,
  /// so a vertex shape of radius 0.3 fits between neighbors.
  #[test]
  fn graph_plot_layered_digraph_drawing_keeps_unit_grid() {
    assert_eq!(
      interpret(
        "GraphPlot[{1 -> 2, 1 -> 3, 1 -> 4, 2 -> 5, 3 -> 5, 4 -> 5}, \
         Method -> \"LayeredDigraphDrawing\"][[1, 1]] == \
         GraphEmbedding[Graph[{1 -> 2, 1 -> 3, 1 -> 4, 2 -> 5, 3 -> 5, \
         4 -> 5}, GraphLayout -> \"LayeredDigraphEmbedding\"]]"
      )
      .unwrap(),
      "True"
    );
    assert_eq!(
      interpret(
        "e = GraphPlot[{1 -> 2, 1 -> 3, 1 -> 4, 2 -> 5, 3 -> 5, 4 -> 5}, \
         Method -> \"LayeredDigraphDrawing\"][[1, 1]]; \
         Differences[Sort[e[[2 ;; 4, 1]]]]"
      )
      .unwrap(),
      "{1., 1.}"
    );
  }

  /// `MultiedgeStyle -> False` (GraphPlot's older spelling of `None`)
  /// draws an edge and its reverse on top of each other as straight
  /// lines instead of two curves bulging apart.
  #[test]
  fn graph_plot_multiedge_style_false_draws_straight_lines() {
    assert_eq!(
      interpret(
        "Length /@ Cases[GraphPlot[{1 -> 2, 2 -> 1}, \
         MultiedgeStyle -> False, VertexShapeFunction -> (Disk[#, .1] &)], \
         Line[p_] :> p, Infinity]"
      )
      .unwrap(),
      "{2, 2}"
    );
  }

  /// `ImagePadding` given to a graph plot is the drawing's margin, as for
  /// any graphic.
  #[test]
  fn graph_plot_passes_image_padding() {
    assert_eq!(
      interpret(
        "Options[GraphPlot[{1 -> 2}, ImagePadding -> 5], ImagePadding]"
      )
      .unwrap(),
      "{ImagePadding -> 5}"
    );
  }

  #[test]
  fn layered_digraph_embedding() {
    assert_eq!(
      interpret(
        "GraphEmbedding[Graph[{1 -> 2, 1 -> 3, 1 -> 4}, \
         GraphLayout -> \"LayeredDigraphEmbedding\"]]"
      )
      .unwrap(),
      "{{0., 1.}, {-1., 0.}, {0., 0.}, {1., 0.}}"
    );
    // A wide drawing closes up its layers: at most 1/φ as tall as wide.
    assert_eq!(
      interpret(
        "e = GraphEmbedding[Graph[{1 -> 2, 1 -> 3, 2 -> 4, 3 -> 4, 4 -> 5, \
         4 -> 6, 2 -> 6}, GraphLayout -> \"LayeredDigraphEmbedding\"]]; \
         Round[Max[e[[All, 2]]] - Min[e[[All, 2]]], 0.001]"
      )
      .unwrap(),
      "0.618"
    );
  }
}

/// `Tree[…]` objects and `TreeForm` draw as Wolfram draws them.
mod tree_pictures {
  use super::*;

  #[test]
  fn tree_object_exports_as_a_picture() {
    let out = interpret(
      "ExportString[Tree[\"a\", {Tree[\"b\", None], Tree[\"c\", {\"d\"}]}], \
       \"SVG\"]",
    )
    .unwrap();
    for label in ["a", "b", "c", "d"] {
      assert!(out.contains(&format!(">{label}</text>")), "{out}");
    }
    // Wolfram's tree green: the boxes' outline and the edges.
    assert!(out.contains("rgb(82,178,146)"), "{out}");
  }

  #[test]
  fn tree_layout_left_puts_the_root_on_the_left() {
    let out = interpret(
      "ExportString[Tree[\"root\", {Tree[1, None], Tree[2, None]}, \
       TreeLayout -> Left], \"SVG\"]",
    )
    .unwrap();
    let x_of = |label: &str| -> f64 {
      let i = out.find(&format!(">{label}</text>")).unwrap();
      let tag = &out[out[..i].rfind("<text").unwrap()..i];
      let s = tag.find("x=\"").unwrap() + 3;
      tag[s..].split('"').next().unwrap().parse().unwrap()
    };
    assert!(x_of("root") < x_of("1"));
  }

  #[test]
  fn tree_form_boxes_are_light_yellow() {
    let out = interpret("ExportString[TreeForm[f[a, b]], \"SVG\"]").unwrap();
    assert_eq!(out.matches("fill=\"rgb(255,255,222)\"").count(), 3, "{out}");
  }
}

mod circular_embedding_order {
  use super::*;

  /// The slot (1 = first after the top, counterclockwise) each vertex
  /// takes round the circle, as the vertex list in slot order.
  fn order(graph: &str) -> String {
    interpret(&format!(
      "g = {graph}; c = GraphEmbedding[g]; n = VertexCount[g]; \
       s = Mod[Round[(ArcTan @@@ c - Pi/2)/(2 Pi/n)], n] /. 0 -> n; \
       VertexList[g][[Ordering[s]]]"
    ))
    .unwrap()
  }

  #[test]
  fn cycles_run_from_the_latest_neighbor() {
    // Values from wolframscript.
    assert_eq!(
      order(
        "Graph[Range[5], {1 <-> 2, 2 <-> 3, 3 <-> 4, 4 <-> 5, 5 <-> 1}, \
         GraphLayout -> \"CircularEmbedding\"]"
      ),
      "{1, 5, 4, 3, 2}"
    );
    assert_eq!(
      order(
        "Graph[Range[5], {1 <-> 3, 3 <-> 5, 5 <-> 2, 2 <-> 4, 4 <-> 1}, \
         GraphLayout -> \"CircularEmbedding\"]"
      ),
      "{1, 4, 2, 5, 3}"
    );
  }

  #[test]
  fn the_walk_prefers_the_highest_numbered_neighbor() {
    // Not the most recently listed edge: the walk from 1 tries 4 before 3
    // and 2, and from 4 tries 3 before 2.
    assert_eq!(
      order(
        "Graph[Range[4], {1 <-> 2, 2 <-> 3, 3 <-> 4, 4 <-> 1, 1 <-> 3}, \
         GraphLayout -> \"CircularEmbedding\"]"
      ),
      "{1, 4, 3, 2}"
    );
  }

  #[test]
  fn directed_edges_are_followed_forwards() {
    assert_eq!(
      order(
        "Graph[Range[4], {1 -> 2, 1 -> 3, 3 -> 2, 3 -> 4}, \
         GraphLayout -> \"CircularEmbedding\"]"
      ),
      "{1, 3, 4, 2}"
    );
    assert_eq!(
      order(
        "Graph[Range[5], {2 -> 1, 3 -> 2, 4 -> 3, 5 -> 4, 1 -> 5}, \
         GraphLayout -> \"CircularEmbedding\"]"
      ),
      "{1, 5, 4, 3, 2}"
    );
  }

  #[test]
  fn a_directed_cycle_with_one_chord_reverses_its_first_branch() {
    assert_eq!(
      order(
        "Graph[{\"a\"->\"b\",\"b\"->\"c\",\"c\"->\"d\",\"d\"->\"a\",\"a\"->\"c\"}, \
         GraphLayout->\"CircularEmbedding\"]"
      ),
      "{d, c, a, b}"
    );
    assert_eq!(
      order(
        "Graph[Range[6],Join[Table[i->Mod[i,6]+1,{i,6}],{1->3}], \
         GraphLayout->\"CircularEmbedding\"]"
      ),
      "{6, 5, 4, 3, 1, 2}"
    );
    // Additional branching can retain the ordinary walk, even when the
    // graph is strongly connected and DFS still has two dead ends.
    assert_eq!(
      order(
        "Graph[Range[3],{2->1,2->3,1->3,1->2,3->1}, \
         GraphLayout->\"CircularEmbedding\"]"
      ),
      "{1, 3, 2}"
    );
  }

  #[test]
  fn a_two_ended_tree_is_laid_out_end_to_end() {
    // The walk's first run (1, 5, 6) is turned round, so the path
    // 6 - 5 - 1 - 2 - 3 - 4 goes round the circle in order.
    assert_eq!(
      order(
        "Graph[Range[6], {1 <-> 2, 2 <-> 3, 3 <-> 4, 1 <-> 5, 5 <-> 6}, \
         GraphLayout -> \"CircularEmbedding\"]"
      ),
      "{6, 5, 1, 2, 3, 4}"
    );
    assert_eq!(
      order(
        "Graph[Range[6], {1 <-> 6, 2 <-> 3, 2 <-> 4, 3 <-> 5, 3 <-> 6}, \
         GraphLayout -> \"CircularEmbedding\"]"
      ),
      "{5, 3, 6, 1, 2, 4}"
    );
    // A tree with three dead ends keeps the plain walk.
    assert_eq!(
      order(
        "Graph[Range[5], {1 <-> 2, 1 <-> 3, 2 <-> 4, 2 <-> 5}, \
         GraphLayout -> \"CircularEmbedding\"]"
      ),
      "{1, 3, 2, 5, 4}"
    );
  }

  #[test]
  fn graph_embedding_method_argument_sets_the_layout() {
    // `GraphEmbedding[g, "CircularEmbedding"]` lays out the path
    // 5 - 1 - 2 - 3 - 4 end to end, like the `GraphLayout` option does.
    let out = interpret(
      "c = GraphEmbedding[Graph[{1 <-> 2, 2 <-> 3, 3 <-> 4, 1 <-> 5}], \
       \"CircularEmbedding\"]; \
       Range[5][[Ordering[Mod[Round[(ArcTan @@@ c - Pi/2)/(2 Pi/5)], 5] \
       /. 0 -> 5]]]",
    )
    .unwrap();
    assert_eq!(out, "{5, 1, 2, 3, 4}");
  }
}

mod graph_arrow_edges {
  use super::*;

  fn svg(code: &str) -> String {
    interpret(&format!("ExportString[{code}, \"SVG\"]")).unwrap()
  }

  /// The `points` of every `<polyline>`/`<polygon>` element.
  fn shapes(svg: &str, tag: &str) -> Vec<Vec<(f64, f64)>> {
    svg
      .split(&format!("<{tag} points=\""))
      .skip(1)
      .map(|rest| {
        rest[..rest.find('"').unwrap()]
          .split_whitespace()
          .map(|p| {
            let (x, y) = p.split_once(',').unwrap();
            (x.parse().unwrap(), y.parse().unwrap())
          })
          .collect()
      })
      .collect()
  }

  #[test]
  fn a_directed_edge_head_is_medium_and_the_shaft_stops_at_its_notch() {
    // wolframscript: a 12 pt head, the shaft ending 10.9 pt before the
    // tip, where the head's concave back meets it — so the translucent
    // shaft does not darken the head.
    let out = svg("Graph[{1 -> 2}, VertexCoordinates -> {{0, 0}, {1, 0}}]");
    let line = &shapes(&out, "polyline")[0];
    let head = &shapes(&out, "polygon")[0];
    let tip = head[0];
    let back = head[1];
    assert!((tip.0 - back.0 - 12.0).abs() < 0.05, "{head:?}");
    let end = line[line.len() - 1];
    // The round cap extends half a point past the centerline endpoint.
    let painted_end = end.0 + 0.5;
    assert!(
      (tip.0 - painted_end - 10.89).abs() < 0.05,
      "{line:?} {head:?}"
    );
  }

  #[test]
  fn unfilled_arrow_is_wolframs_open_head() {
    let out = interpret(
      "InputForm[Show[Graph[{1 -> 2}, EdgeShapeFunction -> \
       \"UnfilledArrow\", VertexCoordinates -> {{0, 0}, {1, 0}}]][[1]]]",
    )
    .unwrap();
    assert!(out.contains("Arrowheads[{{0.04, 1, {"), "{out}");
    assert!(out.contains(", 0.34122077195125033}}}]"), "{out}");
    // Drawn as the outline's six corners, and the shaft stops at the
    // head's inner point.
    let svg_out = svg(
      "Graph[{1 -> 2}, EdgeShapeFunction -> \"UnfilledArrow\", \
       VertexCoordinates -> {{0, 0}, {1, 0}}]",
    );
    assert!(svg_out.contains("<path"), "{svg_out}");
  }

  #[test]
  fn curved_arc_bows_left_by_a_tenth_of_the_edge() {
    // `"CurvedArc"` is a quadratic Bézier whose control point lies
    // `Curvature/2` (0.15 by default) edge lengths to the left of the
    // edge's middle, and it carries no head even on a directed edge.
    // The control point's offset from the middle of the edge, in edge
    // lengths, along and across the edge.
    let control = |shape: &str| -> (f64, f64) {
      let out = interpret(&format!(
        "s = Show[Graph[{{1 -> 2}}, EdgeShapeFunction -> {shape}, \
         VertexCoordinates -> {{{{0, 0}}, {{1, 0}}}}]]; \
         {{a, b}} = Cases[s, Disk[p_, _] :> p, Infinity]; \
         c = First[Cases[s, BezierCurve[{{_, c_, _}}] :> c, Infinity]]; \
         {{(c - (a + b)/2) . (b - a), Cross[b - a] . (c - (a + b)/2)}} \
         / Norm[b - a]^2"
      ))
      .unwrap();
      let nums: Vec<f64> = out
        .trim_matches(|c| c == '{' || c == '}')
        .split(", ")
        .map(|s| s.parse().unwrap())
        .collect();
      (nums[0], nums[1])
    };
    let (along, left) = control("\"CurvedArc\"");
    assert!(
      along.abs() < 1e-6 && (left - 0.15).abs() < 0.01,
      "{along} {left}"
    );
    let (_, left) = control("{{\"CurvedArc\", \"Curvature\" -> 2}}");
    assert!((left - 1.0).abs() < 0.05, "{left}");
    let heads = interpret(
      "Length[Cases[Show[Graph[{1 -> 2}, EdgeShapeFunction -> \
       \"CurvedArc\"]], _Arrow, Infinity]]",
    )
    .unwrap();
    assert_eq!(heads, "0");
  }

  #[test]
  fn circular_layout_labels_sit_outside_the_circle() {
    // As wolframscript places them: the vertex on the left (vertex 1 of
    // a 4-cycle) gets its label to its left, ending at the vertex; the
    // one on the right, starting at it.
    let out = svg(
      "Graph[{1 -> 2, 2 -> 3, 3 -> 4, 4 -> 1}, \
       GraphLayout -> \"CircularEmbedding\", VertexLabels -> \"Name\"]",
    );
    let label = |name: &str| -> String {
      let end = out.find(&format!(">{name}</text>")).unwrap();
      out[out[..end].rfind("<text").unwrap()..end].to_string()
    };
    assert!(label("1").contains("text-anchor=\"end\""), "{out}");
    assert!(label("3").contains("text-anchor=\"start\""), "{out}");
    // The default layout keeps the label above right of every vertex.
    let plain = svg(
      "Graph[{1 -> 2, 2 -> 3, 3 -> 4, 4 -> 1}, \
       VertexLabels -> \"Name\"]",
    );
    assert_eq!(plain.matches("text-anchor=\"start\"").count(), 4, "{plain}");
  }

  #[test]
  fn star_layout_labels_follow_the_outer_spokes() {
    let out = svg(
      "Graph[Table[1<->k,{k,2,9}],GraphLayout->\"StarEmbedding\",VertexLabels->\"Name\"]",
    );
    let label = |name: &str| -> String {
      let end = out.find(&format!(">{name}</text>")).unwrap();
      out[out[..end].rfind("<text").unwrap()..end].to_string()
    };
    // The center keeps its ordinary label position. Outer vertices on
    // either side align their labels away from the center.
    assert!(label("1").contains("text-anchor=\"start\""), "{out}");
    assert!(label("2").contains("text-anchor=\"end\""), "{out}");
    assert!(label("6").contains("text-anchor=\"start\""), "{out}");
  }
}

mod find_graph_communities {
  use super::*;

  #[test]
  fn modularity_communities() {
    // Values from wolframscript.
    assert_eq!(
      interpret(
        "FindGraphCommunities[Graph[{1 <-> 2, 2 <-> 3, 3 <-> 1, 4 <-> 5, \
         5 <-> 6, 6 <-> 4, 3 <-> 4, 7 <-> 8, 8 <-> 9, 9 <-> 7, 6 <-> 7}]]"
      )
      .unwrap(),
      "{{1, 2, 3}, {4, 5, 6}, {7, 8, 9}}"
    );
    assert_eq!(
      interpret(
        "FindGraphCommunities[Graph[{1 <-> 2, 2 <-> 3, 3 <-> 4, 4 <-> 5, \
         5 <-> 6}]]"
      )
      .unwrap(),
      "{{1, 2}, {3, 4}, {5, 6}}"
    );
    assert_eq!(
      interpret(
        "FindGraphCommunities[Graph[{1 <-> 2, 1 <-> 3, 2 <-> 3, 3 <-> 4, \
         4 <-> 5, 4 <-> 6, 5 <-> 6, 10 <-> 11}]]"
      )
      .unwrap(),
      "{{1, 2, 3}, {4, 5, 6}, {10, 11}}"
    );
    assert_eq!(
      interpret("FindGraphCommunities[CycleGraph[12]]").unwrap(),
      "{{1, 2, 3, 4}, {5, 6, 7, 8}, {9, 10, 11, 12}}"
    );
    assert_eq!(
      interpret("FindGraphCommunities[CompleteGraph[5]]").unwrap(),
      "{{1, 2, 3, 4, 5}}"
    );
    assert_eq!(
      interpret("FindGraphCommunities[GridGraph[{3, 4}]]").unwrap(),
      "{{1, 2, 4, 5}, {3, 6, 9, 12}, {7, 8, 10, 11}}"
    );
  }

  #[test]
  fn non_graph_stays_unevaluated() {
    assert_eq!(
      interpret("FindGraphCommunities[42]").unwrap(),
      "FindGraphCommunities[42]"
    );
  }
}

mod community_graph_plot {
  use super::*;

  const GRAPH: &str = "Graph[{1 <-> 2, 2 <-> 3, 3 <-> 1, 4 <-> 5, 5 <-> 6, \
    6 <-> 4, 3 <-> 4, 7 <-> 8, 8 <-> 9, 9 <-> 7, 6 <-> 7}]";

  #[test]
  fn rings_each_community_and_colors_its_vertices() {
    let out = interpret(&format!(
      "ExportString[CommunityGraphPlot[{GRAPH}, {{{{1, 2, 3}}, {{4, 5, 6}}, \
       {{7, 8, 9}}}}], \"SVG\"]"
    ))
    .unwrap();
    // Three gray rings, unfilled.
    assert_eq!(
      out.matches("stroke=\"rgb(128,128,128)\"").count(),
      3,
      "{out}"
    );
    // Wolfram's community colors: Hue[0, 1, 0.8], Hue[0.14, 1, 0.9],
    // Hue[0.8, 0.6, 0.8].
    assert_eq!(out.matches("fill=\"rgb(204,0,0)\"").count(), 3, "{out}");
    assert_eq!(out.matches("fill=\"rgb(230,193,0)\"").count(), 3, "{out}");
    assert_eq!(out.matches("fill=\"rgb(180,82,204)\"").count(), 3, "{out}");
  }

  #[test]
  fn finds_the_communities_itself() {
    let given = interpret(&format!(
      "ExportString[CommunityGraphPlot[{GRAPH}, {{{{1, 2, 3}}, {{4, 5, 6}}, \
       {{7, 8, 9}}}}], \"SVG\"]"
    ))
    .unwrap();
    let found = interpret(&format!(
      "ExportString[CommunityGraphPlot[{GRAPH}], \"SVG\"]"
    ))
    .unwrap();
    assert_eq!(given, found);
  }

  #[test]
  fn is_a_graphics() {
    assert_eq!(
      interpret(&format!("Head[CommunityGraphPlot[{GRAPH}]]")).unwrap(),
      "Graphics"
    );
  }
}

mod automatic_layout_of_dags {
  use super::*;

  /// A connected directed acyclic graph with several undirected cycles (a
  /// Hasse diagram such as the divisor lattice of 20) is drawn in layers,
  /// each vertex one layer below the longest chain leading to it, rather
  /// than by a spring embedding.
  #[test]
  fn divisor_lattice_is_layered() {
    let g = "Graph[{1 -> 2, 1 -> 5, 2 -> 4, 2 -> 10, 5 -> 10, 4 -> 20, \
             10 -> 20}]";
    assert_eq!(
      interpret(&format!("Last /@ GraphEmbedding[{g}]")).unwrap(),
      "{3., 2., 2., 1., 1., 0.}"
    );
  }

  #[test]
  fn larger_dag_keeps_unit_layer_spacing() {
    // The divisors of 60 under "divides with a prime quotient": five
    // layers, spaced one unit apart.
    let code = "With[{d = Divisors[60]}, Union[Last /@ GraphEmbedding[\
                Graph[d, Select[Flatten[Outer[DirectedEdge, d, d]], \
                Divisible[#[[2]], #[[1]]] && PrimeQ[#[[2]]/#[[1]]] &]]]]]";
    assert_eq!(interpret(code).unwrap(), "{0., 1., 2., 3., 4.}");
  }

  /// A small directed acyclic graph whose only undirected cycle is no
  /// cycle of its edges is layered too, not drawn around a circle.
  #[test]
  fn small_dag_with_one_undirected_cycle_is_layered() {
    let g = "Graph[{1 -> 2, 1 -> 3, 1 -> 5, 1 -> 7, 2 -> 4, 2 -> 6, \
             3 -> 6, 4 -> 8}]";
    assert_eq!(
      interpret(&format!("Last /@ GraphEmbedding[{g}]")).unwrap(),
      "{3., 2., 2., 2., 2., 1., 1., 0.}"
    );
    // The same holds for the adjacency matrix GraphPlot is given: its
    // eight vertices lie on four levels.
    assert_eq!(
      interpret(
        "Length[Union[Last /@ GraphPlot[Table[If[PrimeQ[n/m], 1, 0], \
         {m, 8}, {n, 8}], DirectedEdges -> True][[1, 1]]]]"
      )
      .unwrap(),
      "4"
    );
  }

  /// A directed graph with a cycle still gets the spring embedding.
  #[test]
  fn cyclic_digraph_is_not_layered() {
    let code = "Length[Union[Last /@ GraphEmbedding[Graph[{1 -> 2, 2 -> 3, \
                3 -> 1, 1 -> 4, 4 -> 2, 3 -> 4}]]]]";
    assert_eq!(interpret(code).unwrap(), "4");
  }
}

/// `LayeredGraphPlot` of digraphs with several sources and of graphs in
/// several pieces.
mod layered_plot_components {
  use super::*;

  /// Several vertices pointing at one sink are the top layer, the sink
  /// one layer below them under the right one of their middle two —
  /// not a tree hanging upward from the sink.
  #[test]
  fn sources_sit_above_their_common_sink() {
    assert_eq!(
      interpret(
        "Cases[LayeredGraphPlot[{1 -> 5, 2 -> 5, 3 -> 5, 4 -> 5}], \
         Disk[p_, ___] :> p, Infinity]"
      )
      .unwrap(),
      "{{0., 1.}, {2., 0.}, {1., 1.}, {2., 1.}, {3., 1.}}"
    );
    assert_eq!(
      interpret(
        "Cases[LayeredGraphPlot[{1 -> 4, 2 -> 4, 3 -> 4}], \
         Disk[p_, ___] :> p, Infinity]"
      )
      .unwrap(),
      "{{0., 1.}, {1., 0.}, {1., 1.}, {2., 1.}}"
    );
  }

  /// A Hasse diagram is drawn balanced: each layer sits under the middle
  /// of the one above instead of every layer being packed from the left
  /// (the cube's top and bottom vertices used to sit at x = 0).
  #[test]
  fn hasse_diagram_layers_are_balanced() {
    assert_eq!(
      interpret(
        "Cases[LayeredGraphPlot[{1 -> 2, 1 -> 3, 1 -> 4, 2 -> 5, 2 -> 6, \
         3 -> 5, 3 -> 7, 4 -> 6, 4 -> 7, 5 -> 8, 6 -> 8, 7 -> 8}], \
         Disk[p_, ___] :> p[[1]], Infinity]"
      )
      .unwrap(),
      "{1., 0., 1., 2., 0., 1., 2., 1.}"
    );
    // The permutations of {1, 2, 3, 4} ordered by adjacent swaps: the top
    // and bottom vertices sit within half a unit of the widest layer's
    // middle, and no two vertices of a layer are closer than one unit.
    assert_eq!(
      interpret(
        "e = Union[Flatten[Table[With[{p = Permutations[Range[4]][[k]]}, \
         Table[If[p[[i]] < p[[i + 1]], p -> ReplacePart[p, \
         {i -> p[[i + 1]], i + 1 -> p[[i]]}], Nothing], {i, 3}]], {k, 24}]]]; \
         pts = Cases[LayeredGraphPlot[e], Disk[q_, ___] :> q, Infinity]; \
         pos = AssociationThread[VertexList[Graph[e]], pts]; \
         mid = (Max[pts[[All, 1]]] + Min[pts[[All, 1]]])/2; \
         rows = GatherBy[pts, Round[#[[2]], 10.^-6] &]; \
         {Abs[pos[{1, 2, 3, 4}][[1]] - mid] <= 1/2, \
          Abs[pos[{4, 3, 2, 1}][[1]] - mid] <= 1/2, \
          Length[rows], \
          Min[Map[Min[Differences[Sort[#[[All, 1]]]] /. {} -> {1}] &, rows]] >= 1}"
      )
      .unwrap(),
      "{True, True, 7, True}"
    );
  }

  /// `PlotStyle -> s` styles the edges of a layered plot; an explicit
  /// `EdgeStyle` wins over it.
  #[test]
  fn plot_style_styles_the_edges() {
    assert_eq!(
      interpret(
        "Union[Cases[LayeredGraphPlot[{1 -> 2, 2 -> 3}, PlotStyle -> Gray], \
         _GrayLevel | _RGBColor, Infinity]]"
      )
      .unwrap(),
      "{GrayLevel[0], GrayLevel[0.5], RGBColor[0.5, 0.7, 1.]}"
    );
    assert_eq!(
      interpret(
        "Union[Cases[GraphPlot[{1 -> 2}, PlotStyle -> Gray, \
         EdgeStyle -> Red], _GrayLevel | _RGBColor, Infinity]]"
      )
      .unwrap(),
      "{GrayLevel[0], RGBColor[0.5, 0.7, 1.], RGBColor[1., 0., 0.]}"
    );
  }

  /// Each piece of a disconnected graph is layered on its own and the
  /// pieces are packed apart instead of sharing one long top row.
  #[test]
  fn disconnected_pieces_are_layered_and_packed_apart() {
    let pts = "pts = Cases[LayeredGraphPlot[Table[i -> x[Mod[i, 7]], \
               {i, 0, 26}]], Disk[p_, ___] :> p, Infinity]; \
               vs = DeleteDuplicates[Flatten[Table[{i, x[Mod[i, 7]]}, \
               {i, 0, 26}]]]; pos = AssociationThread[vs, pts];";
    // Every sink sits exactly one unit below each of its sources.
    assert_eq!(
      interpret(&format!(
        "{pts} Union[Table[Round[pos[i][[2]] - pos[x[Mod[i, 7]]][[2]], \
         10.^-9], {{i, 0, 26}}]]"
      ))
      .unwrap(),
      "{1.}"
    );
    // The pieces fill a block about as tall as it is wide.
    assert_eq!(
      interpret(&format!(
        "{pts} w = Max[pts[[All, 1]]] - Min[pts[[All, 1]]]; \
         h = Max[pts[[All, 2]]] - Min[pts[[All, 2]]]; 1/2 < w/h < 2"
      ))
      .unwrap(),
      "True"
    );
    // No two pieces' bounding boxes overlap.
    assert_eq!(
      interpret(&format!(
        "{pts} boxes = Table[With[{{c = Append[Select[Range[0, 26], \
         Mod[#, 7] == k &], x[k]]}}, CoordinateBounds[pos /@ c]], \
         {{k, 0, 6}}]; \
         overlap[{{{{a1_, a2_}}, {{b1_, b2_}}}}, {{{{c1_, c2_}}, \
         {{d1_, d2_}}}}] := a1 <= c2 && c1 <= a2 && b1 <= d2 && d1 <= b2; \
         Or @@ Flatten[Table[overlap[boxes[[i]], boxes[[j]]], \
         {{i, 7}}, {{j, i + 1, 7}}]]"
      ))
      .unwrap(),
      "False"
    );
  }
}

mod graph_plot_vertex_rendering_units {
  use super::*;

  // A computed layout hands `VertexRenderingFunction` coordinates on
  // Wolfram's embedding scale, where edges are about 1 long, so a
  // `Disk[#, 1/5]` stays small next to the edges instead of covering a
  // fifth of the drawing.
  #[test]
  fn computed_layout_has_unit_edges() {
    clear_state();
    assert_eq!(
      interpret(
        "g = GraphPlot[Table[i -> Mod[i, 30] + 1, {i, 30}], \
         VertexRenderingFunction -> (f[#1] &)]; \
         p = Cases[g, f[q_] :> q, Infinity]; \
         {Length[p], Round[Mean[Table[EuclideanDistance[p[[i]], \
         p[[Mod[i, 30] + 1]]], {i, 30}]], 0.01]}"
      )
      .unwrap(),
      "{30, 1.}"
    );
  }

  // Explicit `VertexCoordinates` reach the function unchanged.
  #[test]
  fn explicit_coordinates_are_passed_through() {
    clear_state();
    assert_eq!(
      interpret(
        "Cases[GraphPlot[{1 -> 2, 2 -> 3}, \
         VertexCoordinates -> {{0, 0}, {10, 0}, {20, 5}}, \
         VertexRenderingFunction -> (f[#1] &)], _f, Infinity]"
      )
      .unwrap(),
      "{f[{0., 0.}], f[{10., 0.}], f[{20., 5.}]}"
    );
  }
}

mod graph_is_atomic {
  use super::*;

  // A Graph object is an atom: Apply and Map leave it unchanged, it has no
  // parts and counts as a single leaf.
  #[test]
  fn apply_and_map_leave_a_graph_unchanged() {
    clear_state();
    assert_eq!(
      interpret(
        "g = CompleteKaryTree[3]; {AtomQ[g], Length[g], Depth[g], \
         LeafCount[g], (f @@ g) === g, (f /@ g) === g}"
      )
      .unwrap(),
      "{True, 0, 1, 1, True, True}"
    );
  }

  #[test]
  fn graph_functions_still_read_it() {
    clear_state();
    assert_eq!(
      interpret(
        "g = Text @@ Graph[{1 -> 2, 2 -> 3}]; {VertexCount[g], EdgeCount[g]}"
      )
      .unwrap(),
      "{3, 2}"
    );
  }
}

mod vertex_coordinate_rules_drawing {
  use super::*;

  // `VertexCoordinates -> {v -> {x, y}, …}` places each named vertex in
  // the drawing, in any order, exactly like the positional list form.
  #[test]
  fn rules_draw_like_the_positional_list() {
    clear_state();
    assert_eq!(
      interpret(
        "ExportString[Graph[{a -> b, b -> c}, VertexCoordinates -> \
         {c -> {1, -2}, a -> {0, 0}, b -> {1, 0}}], \"SVG\"] === \
         ExportString[Graph[{a -> b, b -> c}, VertexCoordinates -> \
         {{0, 0}, {1, 0}, {1, -2}}], \"SVG\"]"
      )
      .unwrap(),
      "True"
    );
  }

  // A `VertexShapeFunction` receives the position the rules give.
  #[test]
  fn shape_function_gets_the_rule_positions() {
    clear_state();
    assert_eq!(
      interpret(
        "g = Graph[{1 -> 2, 2 -> 3}, VertexCoordinates -> \
         {3 -> {1, -2}, 2 -> {1, 0}, 1 -> {0, 0}}, \
         VertexShapeFunction -> (Text[#2, #1] &)]; \
         Cases[Show[g], Text[__], Infinity]"
      )
      .unwrap(),
      "{Text[1, {0., 0.}], Text[2, {1., 0.}], Text[3, {1., -2.}]}"
    );
  }

  // Vertices a partial rule list leaves out keep their layout position,
  // matching `GraphEmbedding`.
  #[test]
  fn partial_rules_keep_the_layout_for_the_rest() {
    clear_state();
    assert_eq!(
      interpret(
        "g = Graph[{1 -> 2, 2 -> 3}, VertexCoordinates -> \
         {3 -> {1, -2}, 1 -> {0, 0}}, \
         VertexShapeFunction -> (Point[#1] &)]; \
         Cases[Show[g], Point[p_] :> p, Infinity] == \
         N[GraphEmbedding[g]]"
      )
      .unwrap(),
      "True"
    );
  }
}

/// How a layered plot is shaped and sized.
mod layered_plot_shape {
  use super::*;

  fn vertex_ellipses(svg: &str) -> Vec<(f64, f64)> {
    let attr = |tag: &str, name: &str| -> f64 {
      let v = tag.split(&format!("{name}=\"")).nth(1).unwrap();
      v[..v.find('"').unwrap()].parse().unwrap()
    };
    svg
      .split("<ellipse")
      .skip(1)
      .map(|tag| (attr(tag, "rx"), attr(tag, "ry")))
      .collect()
  }

  /// `AspectRatio -> r` reshapes the layout; the vertex markers stay
  /// round. Regression: the finished picture was stretched instead, which
  /// drew every vertex as an ellipse.
  #[test]
  fn aspect_ratio_keeps_vertices_round() {
    let svg = interpret(
      "ExportString[LayeredGraphPlot[{1 -> 2, 1 -> 3, 3 -> 4}, \
       AspectRatio -> 1/3], \"SVG\"]",
    )
    .unwrap();
    let vertices = vertex_ellipses(&svg);
    assert_eq!(vertices.len(), 4, "{svg}");
    for (rx, ry) in vertices {
      assert!((rx - ry).abs() < 0.01, "vertex {rx} x {ry} is not round");
    }
    let (w, h) = woxi::functions::graphics::parse_svg_wh(&svg);
    assert!(h < w / 2.0, "picture {w} x {h} ignores the aspect ratio");
  }

  /// The layout itself takes the asked proportions.
  #[test]
  fn aspect_ratio_stretches_the_layout() {
    assert_eq!(
      interpret(
        "With[{p = Cases[LayeredGraphPlot[{1 -> 2, 1 -> 3, 3 -> 4}, \
         AspectRatio -> 1/4], Disk[q_, ___] :> q, Infinity]}, \
         Chop[(Max[p[[All, 2]]] - Min[p[[All, 2]]]) / \
         (Max[p[[All, 1]]] - Min[p[[All, 1]]]) - 1/4]]"
      )
      .unwrap(),
      "0"
    );
  }

  /// A single chain has no width. Regression: at the fixed 360-point
  /// width its picture came out tens of thousands of points tall, with the
  /// vertices as wide as the picture.
  #[test]
  fn single_chain_is_a_narrow_column() {
    let svg =
      interpret("ExportString[LayeredGraphPlot[{1 -> 2, 2 -> 3}], \"SVG\"]")
        .unwrap();
    let (w, h) = woxi::functions::graphics::parse_svg_wh(&svg);
    assert!(h <= 432.0 && w < h, "picture is {w} x {h}");
    for (rx, ry) in vertex_ellipses(&svg) {
      assert!((rx - ry).abs() < 0.01 && rx < 10.0, "vertex {rx} x {ry}");
    }
  }

  /// The window cut around a layout for an `AspectRatio` keeps its
  /// self-loops in view. Regression: it only covered the vertices, so a
  /// loop hanging below the bottom vertex was clipped to two stubs.
  #[test]
  fn aspect_ratio_window_includes_self_loops() {
    for ratio in ["1", "1/2", "2"] {
      assert_eq!(
        interpret(&format!(
          "With[{{g = LayeredGraphPlot[{{1 -> 3, 2 -> 3, 3 -> 3}}, \
           DirectedEdges -> True, AspectRatio -> {ratio}]}}, \
           With[{{r = PlotRange /. Options[g, PlotRange], \
           pts = Flatten[Cases[g, (Line | Arrow | BezierCurve)[p_, ___] :> p, \
           Infinity], 1]}}, \
           And @@ Flatten[Table[r[[k, 1]] <= p[[k]] <= r[[k, 2]], \
           {{p, pts}}, {{k, 2}}]]]]"
        ))
        .unwrap(),
        "True",
        "AspectRatio -> {ratio}"
      );
    }
  }

  /// Under an `AspectRatio` the chain keeps the asked picture shape, with
  /// round vertices (they were smeared across the whole width).
  #[test]
  fn single_chain_with_aspect_ratio_keeps_round_vertices() {
    let svg = interpret(
      "ExportString[LayeredGraphPlot[{1 -> 2, 2 -> 3}, AspectRatio -> 1/2], \
       \"SVG\"]",
    )
    .unwrap();
    let (w, h) = woxi::functions::graphics::parse_svg_wh(&svg);
    assert!((h / w - 0.5).abs() < 0.01, "picture is {w} x {h}");
    let vertices = vertex_ellipses(&svg);
    assert_eq!(vertices.len(), 3, "{svg}");
    for (rx, ry) in vertices {
      assert!((rx - ry).abs() < 0.01 && rx < 10.0, "vertex {rx} x {ry}");
    }
  }

  /// The vertex labels, set to the right of their markers, keep their room
  /// when the layout is fitted to an `AspectRatio`: the rightmost marker
  /// leaves at least its label's width before the picture's edge.
  #[test]
  fn aspect_ratio_leaves_room_for_vertex_labels() {
    let svg = interpret(
      "ExportString[LayeredGraphPlot[{\"top\" -> \"a long left name\", \
       \"top\" -> \"a long right name\"}, VertexLabeling -> True, \
       AspectRatio -> 1/2], \"SVG\"]",
    )
    .unwrap();
    let (w, _) = woxi::functions::graphics::parse_svg_wh(&svg);
    let rightmost = svg
      .split("<ellipse cx=\"")
      .skip(1)
      .map(|t| t[..t.find('"').unwrap()].parse::<f64>().unwrap())
      .fold(0.0, f64::max);
    assert!(svg.contains(">a long right name<"), "{svg}");
    assert!(w - rightmost > 70.0, "marker at {rightmost} of {w}");
  }
}

mod graph_base_style {
  use super::*;

  /// The opening tag of the SVG text element drawing `label`.
  fn label_tag(svg: &str, label: &str) -> String {
    let at = svg.find(&format!(">{label}<")).expect(label);
    let start = svg[..at].rfind("<text").unwrap();
    svg[start..at].to_string()
  }

  /// Without a `BaseStyle` the vertex and edge labels are 10-point upright
  /// text.
  #[test]
  fn labels_default_to_ten_point_normal_weight() {
    let svg = interpret(
      "ExportString[TreePlot[{{\"r\" -> \"s\", \"e\"}}, VertexLabeling -> \
       True], \"SVG\"]",
    )
    .unwrap();
    for label in ["r", "s", "e"] {
      let tag = label_tag(&svg, label);
      assert!(tag.contains("font-size=\"10\""), "{tag}");
      assert!(tag.contains("font-weight=\"normal\""), "{tag}");
    }
  }

  /// Regression: `BaseStyle` was dropped by the graph plots, so their labels
  /// kept the default weight and size.
  #[test]
  fn base_style_sets_label_weight_and_size() {
    for plot in ["TreePlot", "LayeredGraphPlot", "GraphPlot"] {
      let svg = interpret(&format!(
        "ExportString[{plot}[{{{{\"r\" -> \"s\", \"e\"}}}}, VertexLabeling \
         -> True, BaseStyle -> {{Bold, FontSize -> 18}}], \"SVG\"]"
      ))
      .unwrap();
      for label in ["r", "s", "e"] {
        let tag = label_tag(&svg, label);
        assert!(tag.contains("font-size=\"18\""), "{plot}: {tag}");
        assert!(tag.contains("font-weight=\"bold\""), "{plot}: {tag}");
      }
    }
  }

  /// `Larger` scales the 10-point label size the graph starts from, and a
  /// weight alone leaves that size as it is.
  #[test]
  fn base_style_relative_size_starts_from_the_label_size() {
    let svg = |style: &str| {
      interpret(&format!(
        "ExportString[Graph[{{\"r\" -> \"s\"}}, VertexLabels -> \"Name\", \
         BaseStyle -> {style}], \"SVG\"]"
      ))
      .unwrap()
    };
    let larger = label_tag(&svg("{Bold, Larger}"), "r");
    assert!(larger.contains("font-size=\"12.5\""), "{larger}");
    assert!(larger.contains("font-weight=\"bold\""), "{larger}");
    let bold = label_tag(&svg("Bold"), "r");
    assert!(bold.contains("font-size=\"10\""), "{bold}");
  }

  /// A vertex named by a fraction box is typeset in the base style too:
  /// the stacked numerator and denominator take its size and weight.
  #[test]
  fn base_style_reaches_fraction_box_labels() {
    let svg = interpret(
      "ExportString[TreePlot[{DisplayForm[FractionBox[7, 9]] -> \"s\"}, \
       VertexLabeling -> True, BaseStyle -> {Bold, FontSize -> 18}], \"SVG\"]",
    )
    .unwrap();
    for part in ["7", "9"] {
      let tag = label_tag(&svg, part);
      assert!(tag.contains("font-size=\"18.0\""), "{tag}");
    }
    assert!(svg.contains("<g font-weight=\"bold\">"), "{svg}");
  }
}

/// `GraphLayout -> {"PackingLayout" -> method}` arranges the components
/// of a disconnected graph: each one is drawn on its own with edges one
/// unit long on average, the largest first, and the drawings never
/// overlap.
mod packing_layout {
  use super::*;

  const EDGES: &str =
    "{1 -> 2, 2 -> 3, 3 -> 4, 5 -> 6, 6 -> 7, 8 -> 9, 10 -> 10}";

  fn embedding(method: &str) -> String {
    interpret(&format!(
      "GraphEmbedding[Graph[{EDGES}, GraphLayout -> {{\"PackingLayout\" -> \"{method}\"}}]]"
    ))
    .unwrap()
  }

  #[test]
  fn rows_from_the_top_left() {
    assert_eq!(
      embedding("Layered"),
      "{{0.5, -0.5}, {1.5, -0.5}, {2.5, -0.5}, {3.5, -0.5}, {0.5, -1.5}, \
       {1.5, -1.5}, {2.5, -1.5}, {1.5, -2.5}, {0.5, -2.5}, {2.5, -2.5}}"
    );
  }

  /// `"LayeredTop"` centers each row under the widest one.
  #[test]
  fn centered_rows() {
    assert_eq!(
      embedding("LayeredTop"),
      "{{0.5, -0.5}, {1.5, -0.5}, {2.5, -0.5}, {3.5, -0.5}, {1., -1.5}, \
       {2., -1.5}, {3., -1.5}, {2., -2.5}, {1., -2.5}, {3., -2.5}}"
    );
  }

  #[test]
  fn columns_from_the_left() {
    assert_eq!(
      embedding("LayeredLeft"),
      "{{0.5, -0.5}, {1.5, -0.5}, {2.5, -0.5}, {3.5, -0.5}, {0.5, -1.5}, \
       {1.5, -1.5}, {2.5, -1.5}, {1.5, -2.5}, {0.5, -2.5}, {0.5, -3.5}}"
    );
  }

  /// `"NestedGrid"` puts the components in the cells of a 2 × 2 grid.
  #[test]
  fn grid_cells() {
    assert_eq!(
      embedding("NestedGrid"),
      "{{0.5, -0.5}, {1.5, -0.5}, {2.5, -0.5}, {3.5, -0.5}, {4.5, -0.5}, \
       {5.5, -0.5}, {6.5, -0.5}, {2.5, -1.5}, {1.5, -1.5}, {5.5, -1.5}}"
    );
  }

  /// `"ClosestPackingCenter"` grows around the largest component, which
  /// is centered on the origin.
  #[test]
  fn closest_packing_around_the_center() {
    assert_eq!(
      embedding("ClosestPackingCenter"),
      "{{-1.5, 0.}, {-0.5, 0.}, {0.5, 0.}, {1.5, 0.}, {-1.5, -1.}, \
       {-0.5, -1.}, {0.5, -1.}, {-0.5, 1.}, {-1.5, 1.}, {0.5, 1.}}"
    );
  }

  /// Whatever the method, every vertex keeps at least one unit from the
  /// vertices of the other components, and the components keep their own
  /// shape (edges one unit long).
  #[test]
  fn components_never_overlap() {
    for method in [
      "ClosestPacking",
      "ClosestPackingCenter",
      "Layered",
      "LayeredLeft",
      "LayeredTop",
      "NestedGrid",
    ] {
      let code = format!(
        "g = Graph[Table[k -> Mod[k^2, 31], {{k, 0, 30}}], \
         GraphLayout -> {{\"PackingLayout\" -> \"{method}\"}}]; \
         pos = AssociationThread[VertexList[g], GraphEmbedding[g]]; \
         comps = ConnectedComponents[UndirectedGraph[g]]; \
         {{Min[Flatten[Table[If[i < j, Outer[EuclideanDistance[pos[#1], \
         pos[#2]] &, comps[[i]], comps[[j]]], {{}}], {{i, Length[comps]}}, \
         {{j, Length[comps]}}]]] >= 1, \
         Mean[Select[EuclideanDistance[pos[#[[1]]], pos[#[[2]]]] & /@ \
         EdgeList[g], # > 0 &]] > 0.5}}"
      );
      assert_eq!(interpret(&code).unwrap(), "{True, True}", "{method}");
    }
  }

  /// The methods differ from each other and from the automatic layout.
  #[test]
  fn methods_differ() {
    let all: std::collections::HashSet<String> = [
      "Layered",
      "LayeredLeft",
      "LayeredTop",
      "NestedGrid",
      "ClosestPackingCenter",
    ]
    .iter()
    .map(|m| embedding(m))
    .chain([interpret(&format!("GraphEmbedding[Graph[{EDGES}]]")).unwrap()])
    .collect();
    assert_eq!(all.len(), 6);
  }

  /// The packing also applies next to a named vertex layout: the spring
  /// embedded components still come in rows, the largest on top.
  #[test]
  fn alongside_a_vertex_layout() {
    assert_eq!(
      interpret(&format!(
        "GraphEmbedding[Graph[{EDGES}, GraphLayout -> {{\"VertexLayout\" -> \
         \"SpringElectricalEmbedding\", \"PackingLayout\" -> \"Layered\"}}]][[All, 2]]"
      ))
      .unwrap(),
      "{-0.5, -0.5, -0.5, -0.5, -1.5, -1.5, -1.5, -2.5, -2.5, -2.5}"
    );
  }
}

/// A self-loop in a large graph stays a fraction of an edge instead of a
/// tenth of the whole drawing (which made it span several edges).
#[test]
fn self_loops_stay_small_in_large_graphs() {
  let svg = interpret(
    "ExportString[Graph[Append[Table[UndirectedEdge[k, k + 1], {k, 40}], \
     UndirectedEdge[1, 1]]], \"SVG\"]",
  )
  .unwrap();
  let polylines: Vec<Vec<(f64, f64)>> = svg
    .split("<polyline points=\"")
    .skip(1)
    .map(|rest| {
      rest[..rest.find('"').unwrap()]
        .split_whitespace()
        .map(|p| {
          let (x, y) = p.split_once(',').unwrap();
          (x.parse().unwrap(), y.parse().unwrap())
        })
        .collect()
    })
    .collect();
  let lp = polylines.iter().find(|p| p.len() > 2).expect("loop drawn");
  let span = |f: fn(&(f64, f64)) -> f64| {
    lp.iter().map(f).fold(f64::NEG_INFINITY, f64::max)
      - lp.iter().map(f).fold(f64::INFINITY, f64::min)
  };
  // Consecutive edges of the path start one edge length apart.
  let edges: Vec<&Vec<(f64, f64)>> =
    polylines.iter().filter(|p| p.len() == 2).collect();
  let step = (edges[1][0].0 - edges[0][0].0).abs();
  assert!(step > 0.0, "{svg}");
  assert!(span(|p| p.0).max(span(|p| p.1)) < 0.5 * step, "{svg}");
}

/// Regression: every component of at most 8 vertices and edges was put
/// on a circle in the order its vertices were found, so a small tree
/// (the component of 0 in `GraphPlot[Table[i -> Mod[2 i, 40], …]]`) and
/// a cycle met out of order (4 -> 12 -> 16 -> 8 in the mod-20 map
/// n -> 3 n) came out with crossed edges. Like Wolfram, only a single
/// cycle is a regular polygon, in cycle order; other small components get
/// a spring embedding.
mod small_component_layout {
  use super::*;

  #[test]
  fn small_tree_component_has_no_crossed_edges() {
    assert_eq!(
      interpret(
        "edges = Table[i -> Mod[2 i, 40], {i, 0, 39}]; \
         pts = GraphPlot[edges][[1, 1]]; \
         idx = First /@ PositionIndex[DeleteDuplicates[Flatten[List @@@ edges]]]; \
         seg = {pts[[idx[#1]]], pts[[idx[#2]]]} & @@@ \
           Select[List @@@ edges, Divisible[#[[1]], 5] && #[[1]] != #[[2]] &]; \
         o[p_, q_, r_] := Sign[(q - p)[[1]] (r - p)[[2]] - (q - p)[[2]] (r - p)[[1]]]; \
         cross[{p_, q_}, {r_, s_}] := \
           o[p, q, r] o[p, q, s] < 0 && o[r, s, p] o[r, s, q] < 0; \
         Count[Subsets[seg, {2}], {a_, b_} /; cross[a, b]]"
      )
      .unwrap(),
      "0"
    );
  }

  #[test]
  fn cycle_component_is_a_regular_polygon_in_cycle_order() {
    assert_eq!(
      interpret(
        "edges = Table[i -> Mod[3 i, 20], {i, 0, 19}]; \
         pts = GraphPlot[edges][[1, 1]]; \
         idx = First /@ PositionIndex[DeleteDuplicates[Flatten[List @@@ edges]]]; \
         Length[Union[Round[EuclideanDistance[pts[[idx[#1]]], pts[[idx[#2]]]] & @@@ \
           {{4, 12}, {12, 16}, {16, 8}, {8, 4}}, 0.001]]]"
      )
      .unwrap(),
      "1"
    );
  }
}

mod find_independent_edge_set {
  use super::*;

  #[test]
  fn path_takes_alternate_edges() {
    assert_eq!(
      interpret("FindIndependentEdgeSet[Graph[{1 <-> 2, 2 <-> 3, 3 <-> 4}]]")
        .unwrap(),
      "{1 \u{f3d4} 2, 3 \u{f3d4} 4}"
    );
  }

  #[test]
  fn greedy_choice_is_improved_by_augmenting_paths() {
    // Taking 2 <-> 3 first blocks both other edges; the maximum matching
    // uses the two outer edges instead, listed in edge-list order.
    assert_eq!(
      interpret("FindIndependentEdgeSet[Graph[{2 <-> 3, 1 <-> 2, 3 <-> 4}]]")
        .unwrap(),
      "{2 \u{f3d4} 1, 3 \u{f3d4} 4}"
    );
  }

  #[test]
  fn odd_cycles_need_blossoms() {
    // A triangle with a pendant edge at each corner, listed so that the
    // greedy start matches the triangle edge 1 <-> 2 first.
    assert_eq!(
      interpret(
        "Length[FindIndependentEdgeSet[Graph[{1 <-> 2, 2 <-> 3, 3 <-> 1, \
         1 <-> 4, 2 <-> 5, 3 <-> 6}]]]"
      )
      .unwrap(),
      "3"
    );
    assert_eq!(
      interpret("Length[FindIndependentEdgeSet[PetersenGraph[]]]").unwrap(),
      "5"
    );
    assert_eq!(
      interpret("Length[FindIndependentEdgeSet[CompleteGraph[7]]]").unwrap(),
      "3"
    );
  }

  #[test]
  fn directed_edges_keep_their_orientation() {
    assert_eq!(
      interpret("FindIndependentEdgeSet[{1 -> 2, 3 -> 2, 3 -> 4}]").unwrap(),
      "{1 \u{f3d5} 2, 3 \u{f3d5} 4}"
    );
  }

  #[test]
  fn result_is_a_matching() {
    assert_eq!(
      interpret(
        "With[{m = FindIndependentEdgeSet[GridGraph[{3, 5}]]}, \
         {Length[m], DuplicateFreeQ[Flatten[List @@@ m]]}]"
      )
      .unwrap(),
      "{7, True}"
    );
  }

  #[test]
  fn self_loops_and_edgeless_graphs() {
    assert_eq!(
      interpret("FindIndependentEdgeSet[Graph[{1 <-> 1, 1 <-> 2}]]").unwrap(),
      "{1 \u{f3d4} 2}"
    );
    assert_eq!(
      interpret("FindIndependentEdgeSet[Graph[{1, 2}, {}]]").unwrap(),
      "{}"
    );
    assert_eq!(
      interpret("FindIndependentEdgeSet[x]").unwrap(),
      "FindIndependentEdgeSet[x]"
    );
  }
}

mod acyclic_graph_q {
  use super::*;

  #[test]
  fn directed_graphs() {
    assert_eq!(
      interpret("AcyclicGraphQ[Graph[{1 -> 2, 2 -> 3, 1 -> 3}]]").unwrap(),
      "True"
    );
    assert_eq!(
      interpret("AcyclicGraphQ[Graph[{1 -> 2, 2 -> 3, 3 -> 1}]]").unwrap(),
      "False"
    );
    // Many edges but no directed cycle
    assert_eq!(
      interpret(
        "AcyclicGraphQ[Graph[Flatten[Table[i -> j, {i, 5}, {j, i + 1, 5}]]]]"
      )
      .unwrap(),
      "True"
    );
    assert_eq!(interpret("AcyclicGraphQ[Graph[{1 -> 1}]]").unwrap(), "True");
  }

  #[test]
  fn undirected_graphs() {
    assert_eq!(
      interpret("AcyclicGraphQ[PathGraph[Range[5]]]").unwrap(),
      "True"
    );
    assert_eq!(interpret("AcyclicGraphQ[CycleGraph[4]]").unwrap(), "False");
    // Fewer edges than vertices, but still a triangle
    assert_eq!(
      interpret("AcyclicGraphQ[Graph[Range[6], {1 <-> 2, 2 <-> 3, 3 <-> 1}]]")
        .unwrap(),
      "False"
    );
  }

  #[test]
  fn non_graphs_are_not_acyclic() {
    assert_eq!(interpret("AcyclicGraphQ[x]").unwrap(), "False");
  }
}

mod graph_vertices_from_edges {
  use super::*;

  #[test]
  fn edge_endpoints_missing_from_the_vertex_list_are_added() {
    assert_eq!(
      interpret("VertexList[Graph[{1, 2}, {1 -> 2, 3 -> 1, 4 -> 3}]]").unwrap(),
      "{1, 2, 3, 4}"
    );
    // Annotated vertices are the vertices they wrap
    assert_eq!(
      interpret("VertexList[Graph[{Tooltip[1, a], Style[2, Red]}, {1 -> 3}]]")
        .unwrap(),
      "{1, 2, 3}"
    );
    assert_eq!(
      interpret("AcyclicGraphQ[Graph[{1, 2}, {1 -> 2, 3 -> 1}]]").unwrap(),
      "True"
    );
  }
}

/// Vertex names shown only as tooltips of the vertex markers.
mod vertex_label_tooltips {
  use super::*;

  /// `GraphPlot`'s legacy `VertexLabeling -> Tooltip` wraps each vertex
  /// disk in a `Tooltip` with its name and draws no label text.
  #[test]
  fn vertex_labeling_tooltip() {
    let plot = "GraphPlot[{{0, 1, 1}, {0, 0, 1}, {0, 0, 0}}, \
                DirectedEdges -> True, VertexLabeling -> Tooltip]";
    assert_eq!(
      interpret(&format!(
        "{{Cases[{plot}, Tooltip[_Disk, l_] :> l, Infinity], \
         Count[{plot}, _Text, Infinity]}}"
      ))
      .unwrap(),
      "{{1, 2, 3}, 0}"
    );
  }

  /// `VertexLabels -> Placed["Name", Tooltip]` does the same for a graph,
  /// and a per-vertex rule may name its own tooltip.
  #[test]
  fn placed_tooltip_vertex_labels() {
    assert_eq!(
      interpret(
        "Cases[GraphPlot[Graph[{a -> b, b -> c}, \
         VertexLabels -> Placed[\"Name\", Tooltip]]], \
         Tooltip[_Disk, l_] :> l, Infinity]"
      )
      .unwrap(),
      "{a, b, c}"
    );
    assert_eq!(
      interpret(
        "Cases[GraphPlot[Graph[{a -> b}, \
         VertexLabels -> {a -> Placed[\"first\", Tooltip]}]], \
         Tooltip[_Disk, l_] :> l, Infinity]"
      )
      .unwrap(),
      "{first}"
    );
  }
}

mod edge_lengths {
  use super::super::case_helpers::assert_case;

  /// `code` with `g` a triangle with the weights 4, 3, 2 and `d` a directed
  /// one with a detour shorter than the direct edge.
  fn on_weighted_graphs(code: &str, expected: &str) {
    assert_case(
      &format!(
        "g = Graph[{{1 <-> 2, 2 <-> 3, 1 <-> 3}}, EdgeWeight -> {{4, 3, 2}}]; \
         d = Graph[{{1 -> 2, 2 -> 3, 3 -> 1, 1 -> 3}}, \
         EdgeWeight -> {{1, 2, 5, 9}}]; {code}"
      ),
      expected,
    );
  }

  #[test]
  fn distances_and_eccentricities() {
    on_weighted_graphs(
      "Normal[GraphDistanceMatrix[g]]",
      "{{0., 4., 2.}, {4., 0., 3.}, {2., 3., 0.}}",
    );
    on_weighted_graphs(
      "Normal[GraphDistanceMatrix[d]]",
      "{{0., 1., 3.}, {7., 0., 2.}, {5., 6., 0.}}",
    );
    on_weighted_graphs(
      "{GraphDistance[g, 1], GraphDistance[g, 1, 2], GraphDistance[g, 1, 1]}",
      "{{0, 4., 2.}, 4., 0}",
    );
    on_weighted_graphs(
      "{GraphDiameter[#], GraphRadius[#], VertexEccentricity[#, 1], \
       GraphCenter[#], GraphPeriphery[#]} & /@ {g, d}",
      "{{4., 3., 4., {3}, {1, 2}}, {7., 3., 3., {1}, {2}}}",
    );
  }

  #[test]
  fn centralities() {
    on_weighted_graphs(
      "{EccentricityCentrality[g], ClosenessCentrality[g], \
       RadialityCentrality[g], MeanGraphDistance[g]}",
      "{{0.25, 0.25, 0.3333333333333333}, \
       {0.3333333333333333, 0.2857142857142857, 0.4}, {0.5, 0.375, 0.625}, 3.}",
    );
    // This one counts edges.
    on_weighted_graphs("GraphLinkEfficiency[g]", "2/3");
    assert_case("GraphLinkEfficiency[Graph[{1, 2, 3}, {}]]", "-Infinity");
  }

  #[test]
  fn distances_up_to_a_limit() {
    on_weighted_graphs(
      "Normal[GraphDistanceMatrix[g, 3]]",
      "{{0., Infinity, 2.}, {Infinity, 0., 3.}, {2., 3., 0.}}",
    );
    assert_case(
      "Normal[GraphDistanceMatrix[Graph[{1 <-> 2, 2 <-> 3}], #]] & /@ \
       {-1, 1, Infinity}",
      "{{{0, Infinity, Infinity}, {Infinity, 0, Infinity}, \
       {Infinity, Infinity, 0}}, {{0, 1, Infinity}, {1, 0, 1}, \
       {Infinity, 1, 0}}, {{0, 1, 2}, {1, 0, 1}, {2, 1, 0}}}",
    );
  }

  #[test]
  fn weights_decide_where_vertices_are_out_of_reach() {
    // With weights every vertex counts, without them only those in reach.
    for (weights, expected) in [
      (
        "EdgeWeight -> {4, 3, 2}",
        "{{1, 2, 3, 4, 5}, {1, 2, 3, 4, 5}, Infinity, Infinity}",
      ),
      ("EdgeWeight -> Automatic", "{{}, {}, 2, Infinity}"),
    ] {
      assert_case(
        &format!(
          "g = Graph[{{1 <-> 2, 2 <-> 3, 4 <-> 5}}, {weights}]; \
           {{GraphCenter[g], GraphPeriphery[g], VertexEccentricity[g, 1], \
           GraphDiameter[g]}}"
        ),
        expected,
      );
    }
    assert_case(
      "g = Graph[{1 -> 2, 2 -> 3, 1 -> 3}, EdgeWeight -> {4, 3, 2}]; \
       {GraphCenter[g], GraphPeriphery[g], GraphRadius[g], GraphDiameter[g]}",
      "{{1}, {2, 3}, 4., Infinity}",
    );
  }

  #[test]
  fn unusual_weights() {
    // A shorter way may lead over an edge of negative length.
    assert_case(
      "Normal[GraphDistanceMatrix[Graph[{1 -> 2, 2 -> 3, 1 -> 3}, \
       EdgeWeight -> {4, -3, 2}]]]",
      "{{0., 4., 1.}, {Infinity, 0., -3.}, {Infinity, Infinity, 0.}}",
    );
    // The shortest of several edges, exact weights, loops.
    assert_case(
      "GraphDiameter[Graph[{1 <-> 2, 1 <-> 2, 2 <-> 3, 1 <-> 1}, \
       EdgeWeight -> {5, 2, 1/2, 9}]]",
      "2.5",
    );
    assert_case(
      "{GraphDiameter[g], GraphDistance[g, 1, 3], \
       EdgeCount[FindSpanningTree[g]]} /. {} /. \
       g -> Graph[{1 <-> 2, 2 <-> 3, 1 <-> 3}, EdgeWeight -> {Pi, 3, 2}]",
      "{3.141592653589793, 2., 2}",
    );
    // No distances with a symbol for a length or around a cycle of negative
    // length.
    for weights in ["{x, 3, 2}", "{-1, 3, 2}"] {
      assert_case(
        &format!(
          "Head[GraphDiameter[Graph[{{1 <-> 2, 2 <-> 3, 1 <-> 3}}, \
           EdgeWeight -> {weights}]]]"
        ),
        "GraphDiameter",
      );
    }
    assert_case(
      "Normal[WeightedAdjacencyMatrix[Graph[{1 <-> 2, 2 <-> 3}, \
       EdgeWeight -> {(1 <-> 2) -> 5}]]]",
      "{{0, 1, 0}, {1, 0, 1}, {0, 1, 0}}",
    );
  }

  #[test]
  fn large_weighted_grid() {
    assert_case(
      "g = GridGraph[{20, 20}, EdgeWeight -> ConstantArray[1/2, 760]]; \
       {GraphDiameter[g], GraphRadius[g], EdgeCount[FindSpanningTree[g]], \
       Union[EdgeWeight /. Options[FindSpanningTree[g]]]}",
      "{19., 10., 399, {1/2}}",
    );
  }

  #[test]
  fn options_and_invalid_vertices() {
    on_weighted_graphs(
      "{GraphDiameter[g, Method -> \"Dijkstra\"], \
       GraphDistance[g, 1, 2, Method -> \"Dijkstra\"]}",
      "{4., 4.}",
    );
    let messages = |code: &str| {
      woxi::interpret_with_stdout(code)
        .unwrap()
        .warnings
        .join("\n")
    };
    for (call, vertex) in [
      ("VertexEccentricity[g, 7]", "7"),
      ("GraphDistance[g, 1, {2, 3}]", "{2, 3}"),
      ("FindSpanningTree[{g, 9}]", "9"),
    ] {
      let code = format!("g = Graph[{{1 <-> 2, 2 <-> 3, 1 <-> 3}}]; {call}");
      let name = call.split('[').next().unwrap();
      let shown = call.replace('g', "Graph[<3>, <3>]");
      let shown = shown.replace("FindSpanninGraph[<3>, <3>]", "FindSpanning");
      assert!(
        messages(&code).contains(&format!(
          "{name}::inv: The argument {vertex} in {shown} is not a valid vertex."
        )),
        "{}",
        messages(&code)
      );
    }
  }
}

mod spanning_tree {
  use super::super::case_helpers::assert_case;

  fn edges(graph: &str, expected: &str) {
    assert_case(
      &format!("List @@@ EdgeList[FindSpanningTree[{graph}]]"),
      expected,
    );
  }

  #[test]
  fn least_weight() {
    edges(
      "Graph[{1 <-> 2, 2 <-> 3, 1 <-> 3}, EdgeWeight -> {4, 3, 2}]",
      "{{1, 3}, {2, 3}}",
    );
    edges(
      "Graph[{1 <-> 2, 1 <-> 2, 2 <-> 3, 1 <-> 1}, EdgeWeight -> {5, 2, 3, 1}]",
      "{{1, 2}, {2, 3}}",
    );
    edges(
      "Graph[{8 <-> 4, 3 <-> 6, 5 <-> 8, 8 <-> 1, 2 <-> 8, 8 <-> 6, 1 <-> 5, \
       2 <-> 1, 5 <-> 6, 2 <-> 6, 7 <-> 3}, \
       EdgeWeight -> {29, 1, 10, 27, 12, 27, 3, 3, 18, 15, 13}]",
      "{{8, 4}, {8, 5}, {3, 6}, {3, 7}, {6, 2}, {5, 1}, {1, 2}}",
    );
    edges(
      "Graph[{1, 2, 3, 4, 5}, {1 <-> 2, 2 <-> 3, 1 <-> 3, 4 <-> 5}, \
       EdgeWeight -> {4, 3, 2, 6}]",
      "{{1, 3}, {2, 3}, {4, 5}}",
    );
  }

  #[test]
  fn weights_of_the_tree() {
    assert_case(
      "t = FindSpanningTree[Graph[{1 <-> 2, 2 <-> 3, 1 <-> 3}, \
       EdgeWeight -> {4, 3, 2}, VertexWeight -> {5, 6, 7}]]; \
       {Normal[WeightedAdjacencyMatrix[t]], \
       {EdgeWeight, VertexWeight} /. Options[t], GraphDiameter[t]}",
      "{{{0, 0, 2}, {0, 0, 3}, {2, 3, 0}}, {{2, 3}, {5, 6, 7}}, 5.}",
    );
    assert_case(
      "t = FindSpanningTree[Graph[{1 <-> 2, 2 <-> 3, 1 <-> 3}], \
       EdgeWeight -> {4, 3, 2}]; {List @@@ EdgeList[t], Options[t]}",
      "{{{1, 3}, {2, 3}}, {}}",
    );
  }

  #[test]
  fn unweighted_breadth_first() {
    edges(
      "Graph[{3 <-> 6, 4 <-> 5, 6 <-> 1, 6 <-> 7, 7 <-> 3, 1 <-> 2, 4 <-> 6, \
       5 <-> 2, 3 <-> 1, 4 <-> 2}]",
      "{{3, 6}, {3, 1}, {3, 7}, {6, 4}, {4, 5}, {1, 2}}",
    );
    edges("CompleteGraph[4]", "{{1, 2}, {1, 3}, {1, 4}}");
    edges("{1 <-> 2, 2 <-> 3, 1 <-> 3}", "{{1, 2}, {1, 3}}");
  }

  #[test]
  fn directed_from_the_best_root() {
    for (graph, expected) in [
      ("{1 -> 2, 2 -> 3, 1 -> 3}", "{{1, 2}, {1, 3}}"),
      ("{2 -> 1, 3 -> 1}", "{{3, 1}}"),
      (
        "{4 -> 6, 4 -> 2, 6 -> 1, 4 -> 3, 1 -> 5, 2 -> 6, 1 -> 4, 5 -> 3, \
         3 -> 2, 2 -> 1}",
        "{{4, 6}, {4, 2}, {4, 3}, {6, 1}, {1, 5}}",
      ),
      (
        "{1 -> 3, 3 -> 6, 7 -> 6, 1 -> 7, 6 -> 1, 4 -> 7, 5 -> 2}",
        "{{1, 3}, {6, 1}, {7, 6}, {4, 7}, {5, 2}}",
      ),
      (
        "{4 -> 6, 4 -> 2, 6 -> 1, 4 -> 3, 1 -> 5, 2 -> 6, 1 -> 4, 5 -> 3, \
         3 -> 2, 2 -> 1}, EdgeWeight -> {10, 1, 30, 10, 19, 23, 29, 10, 28, \
         25}",
        "{{4, 6}, {4, 2}, {2, 1}, {1, 5}, {5, 3}}",
      ),
      // Cycles within cycles of the cheapest edges.
      (
        "{5 -> 2, 1 -> 2, 5 -> 1, 3 -> 1, 4 -> 1, 5 -> 3, 4 -> 3, 2 -> 4}, \
         EdgeWeight -> {1, 1, 1, 1, 1, 1, 1, 1}",
        "{{5, 3}, {2, 4}, {1, 2}, {3, 1}}",
      ),
      ("{1 -> 2, 2 -> 1}, EdgeWeight -> {4, 3}", "{{2, 1}}"),
      ("{3 -> 4}, EdgeWeight -> {3}", "{{3, 4}}"),
    ] {
      edges(&format!("Graph[{graph}]"), expected);
    }
  }

  #[test]
  fn from_a_vertex() {
    assert_case(
      "{VertexList[#], List @@@ EdgeList[#]} & /@ \
       {FindSpanningTree[{Graph[{1 <-> 2, 2 <-> 3, 4 <-> 5}], 4}], \
       FindSpanningTree[{Graph[{1 -> 3, 2 -> 3, 3 -> 4}], 3}], \
       FindSpanningTree[{Graph[{1 -> 2, 2 -> 3, 3 -> 1}, \
       EdgeWeight -> {5, 1, 1}], 1}]}",
      "{{{4, 5}, {{4, 5}}}, {{3, 4}, {{3, 4}}}, \
       {{1, 2, 3}, {{1, 2}, {2, 3}}}}",
    );
  }

  #[test]
  fn mixed_graph() {
    let result = woxi::interpret_with_stdout(
      "FindSpanningTree[Graph[{1 -> 2, 2 <-> 3, 1 <-> 3}]]",
    )
    .unwrap();
    assert_eq!(result.result, "FindSpanningTree[Graph[<3>, <3>]]");
    assert!(result.warnings.join("").contains(
      "FindSpanningTree::ngen: The generalized \
       FindSpanningTree[Graph[<3>, <3>]] is not implemented."
    ));
  }
}

mod spatial_graph_distribution {
  use super::super::case_helpers::assert_case;

  /// The mean number of edges is 300 times the probability that two of the
  /// 25 points are near each other.
  #[test]
  fn mean_edge_counts() {
    for (place, mean) in [
      ("1", 57.0),
      ("2", 8.64),
      ("3", 1.12),
      ("MultinormalDistribution[{0, 0}, IdentityMatrix[2]]", 0.749),
      ("NormalDistribution[]", 16.91),
      ("Disk[]", 2.873),
    ] {
      // Four standard deviations of the mean of 400 graphs, counted as
      // independent pairs, and some more as they are not.
      let tolerance = 6.0 * (mean / 400.0_f64).sqrt();
      assert_case(
        &format!(
          "SeedRandom[5]; Abs[Mean[EdgeCount /@ \
           RandomGraph[SpatialGraphDistribution[25, 0.1, {place}], 400]] \
           - {mean}] < {tolerance}"
        ),
        "True",
      );
    }
  }

  #[test]
  fn points_far_apart_are_not_joined() {
    for place in [
      "MultinormalDistribution[{0, 0}, 10^12 IdentityMatrix[2]]",
      "Disk[{0, 0}, 10^7]",
      "UniformDistribution[{{0, 10^7}, {0, 10^7}}]",
      "ProductDistribution[{NormalDistribution[0, 10^7], 2}]",
    ] {
      assert_case(
        &format!(
          "SeedRandom[3]; EdgeCount[RandomGraph[\
           SpatialGraphDistribution[25, 1.5, {place}]]]"
        ),
        "0",
      );
    }
    // Two groups of points.
    assert_case(
      "SeedRandom[1]; Length[ConnectedComponents[RandomGraph[\
       SpatialGraphDistribution[30, 1, MixtureDistribution[{1, 1}, \
       {MultinormalDistribution[{0, 0}, 10^-6 IdentityMatrix[2]], \
       MultinormalDistribution[{90, 0}, 10^-6 IdentityMatrix[2]]}]]]]]",
      "2",
    );
  }

  #[test]
  fn distance_function() {
    for (distance, count) in [
      ("ChessboardDistance", "{300, 300, 300}"),
      ("(Max[Abs[#1 - #2]] + 2 &)", "{0, 0, 0}"),
      ("Automatic", "{300, 300, 300}"),
    ] {
      let radius = if distance == "Automatic" { "3/2" } else { "1" };
      assert_case(
        &format!(
          "EdgeCount /@ RandomGraph[SpatialGraphDistribution[25, {radius}, \
           DistanceFunction -> {distance}], 3]"
        ),
        count,
      );
    }
    assert_case(
      "g = RandomGraph[SpatialGraphDistribution[20, 0.4, \
       DistanceFunction -> ManhattanDistance]]; c = GraphEmbedding[g]; \
       Sort[List @@@ EdgeList[g]] === Select[Subsets[Range[20], {2}], \
       ManhattanDistance @@ c[[#]] <= 0.4 &]",
      "True",
    );
  }

  #[test]
  fn vertex_coordinates() {
    assert_case(
      "SeedRandom[2]; {Dimensions[GraphEmbedding[RandomGraph[\
       SpatialGraphDistribution[4, 1, #]]]] & /@ {1, 2, 3, 4}, \
       GraphEmbedding[RandomGraph[SpatialGraphDistribution[4, 1, \
       UniformDistribution[]]]][[All, 2]], \
       Round[Mean[GraphEmbedding[RandomGraph[SpatialGraphDistribution[50, \
       1, Disk[{100, 50}, 1/10]]]]]]}",
      "{{{4, 2}, {4, 2}, {4, 3}, {4, 4}}, {0., 0., 0., 0.}, {100, 50}}",
    );
  }

  #[test]
  fn extreme_parameters() {
    assert_case(
      "{EdgeCount[RandomGraph[SpatialGraphDistribution[#1, #2, #3]]], \
       VertexCount[RandomGraph[SpatialGraphDistribution[#1, #2, #3]]]} & \
       @@@ {{4, -1, 2}, {4, 0, 0}, {0, 1, 2}, {4, 3, 0}, {4, 3, 2}}",
      "{{0, 4}, {0, 4}, {0, 0}, {6, 4}, {6, 4}}",
    );
  }

  #[test]
  fn invalid_parameters() {
    for parameters in [
      "25, 1.5, foo",
      "25, 1.5, -1",
      "-1, 1",
      "2.5, 1",
      "4, x",
      "4, Infinity",
      "4, 1, DistanceFunction -> foo",
      "4, 1, PoissonDistribution[3]",
    ] {
      let call = format!("RandomGraph[SpatialGraphDistribution[{parameters}]]");
      let result = woxi::interpret_with_stdout(&call).unwrap();
      assert_eq!(result.result, call);
      assert!(
        result.warnings.join("").contains(&format!(
          "SpatialGraphDistribution::args: {call} called with invalid \
           parameters."
        )),
        "{call}"
      );
    }
  }
}

mod independent_components {
  use super::super::case_helpers::assert_case;

  #[test]
  fn variates_of_product_and_box() {
    assert_case(
      "SeedRandom[1]; {Dimensions[RandomVariate[#]], \
       Dimensions[RandomVariate[#, 5]], Dimensions[RandomVariate[#, {2, 5}]], \
       Round[Mean[RandomVariate[#, 4000]], 1/4]} & /@ \
       {ProductDistribution[{NormalDistribution[], 2}, \
       UniformDistribution[{7, 8}]], UniformDistribution[{{0, 1}, {5, 6}}]}",
      "{{{3}, {5, 3}, {2, 5, 3}, {0, 0, 15/2}}, \
       {{2}, {5, 2}, {2, 5, 2}, {1/2, 11/2}}}",
    );
  }
}

mod repeated_edge_and_layered_layouts {
  use super::*;

  #[test]
  fn repeated_edges_along_a_chain_are_laid_out_as_a_path_from_its_source() {
    // Repeated edges do not change the shape: a chain of edge bundles is a
    // path along a horizontal line, starting at the vertex its directed
    // edges leave from.
    clear_state();
    assert_eq!(
      interpret("GraphEmbedding[Graph[{2 -> 1, 3 -> 2, 2 -> 1}]]").unwrap(),
      "{{1., 0.}, {2., 0.}, {0., 0.}}"
    );
    assert_eq!(
      interpret(
        "GraphPlot[{2 -> 1, 3 -> 2, 2 -> 1, 3 -> 2}, DirectedEdges -> True][[1, 1]]"
      )
      .unwrap(),
      "{{1., 0.}, {2., 0.}, {0., 0.}}"
    );
    // A simple directed path also runs from its source.
    assert_eq!(
      interpret("GraphEmbedding[Graph[{2 -> 1, 3 -> 2}]]").unwrap(),
      "{{1., 0.}, {2., 0.}, {0., 0.}}"
    );
  }

  #[test]
  fn layered_side_chain_hangs_right_above_where_it_joins() {
    // A chain from a second source is not started on the top layer with a
    // long edge down: it slides down until its last edge is one layer long.
    clear_state();
    assert_eq!(
      interpret(
        "p = GraphEmbedding[g = Graph[{a -> b, b -> c, c -> d, d -> e, \
           e -> f, f -> h, x -> y, y -> f, a -> b}]]; \
         AssociationThread[VertexList[g], p[[All, 2]]]"
      )
      .unwrap(),
      "<|a -> 6., b -> 5., c -> 4., d -> 3., e -> 2., f -> 1., h -> 0., \
       x -> 3., y -> 2.|>"
    );
  }

  #[test]
  fn large_directed_acyclic_graph_is_spring_embedded() {
    // Up to 50 vertices a directed acyclic graph is drawn in layers (one
    // vertex per layer here, so in a narrow band of two columns); a larger
    // one gets a spring embedding instead.
    clear_state();
    let columns = |n: usize| {
      interpret(&format!(
        "Length[Union[Round[GraphEmbedding[Graph[Join[\
           Table[i -> i + 1, {{i, {n} - 1}}], \
           Table[i -> i + 2, {{i, {n} - 2}}]]]][[All, 1]], 0.01]]]"
      ))
      .unwrap()
    };
    assert_eq!(columns(40), "2");
    assert_eq!(columns(60), "60");
  }
}

/// Regression: `GraphPlot` drew the edges joining the same two vertices on
/// top of each other instead of as separate curves.
mod graph_plot_multiedges {
  use super::super::case_helpers::assert_case;
  use super::*;

  #[test]
  fn repeated_edges_are_curves_of_their_own() {
    assert_case(
      "count[g_, opts___] := With[{p = GraphPlot[g, opts]}, \
       {Length[Cases[p, _BezierCurve, Infinity]], \
       Cases[p, Arrow[l_List, _] :> l, Infinity]}]; \
       {count[{1 -> 2, 2 -> 3}], count[{1 -> 2, 2 -> 3, 2 -> 1}], \
       count[{1 -> 2, 1 -> 2}], count[{1 -> 2, 1 -> 2, 1 -> 2}], \
       count[{1 -> 2, 2 -> 1}, DirectedEdges -> True]}",
      "{{0, {{{1, 2}, {2, 3}}}}, {2, {{{2, 3}}}}, {2, {}}, \
       {2, {{{1, 2}}}}, {2, {}}}",
    );
  }

  #[test]
  fn curves_bow_to_opposite_sides_of_the_edge() {
    assert_case(
      "Cases[GraphPlot[{a -> b, b -> a}, VertexCoordinates -> \
       {{0, 0}, {2, 0}}], BezierCurve[{i_, {x_, y_}, j_}] :> \
       {i, Round[x, 0.01], Sign[y], j}, Infinity]",
      "{{1, 1., -1, 2}, {1, 1., 1, 2}}",
    );
  }

  #[test]
  fn curved_edges_are_drawn() {
    let polylines = |edges: &str| {
      let svg =
        interpret(&format!("ExportString[GraphPlot[{edges}], \"SVG\"]"))
          .unwrap();
      assert!(!svg.contains("<title>"), "{svg}");
      svg.matches("<polyline").count()
    };
    assert_eq!(polylines("{1 -> 2, 2 -> 3}"), 2);
    assert_eq!(polylines("{1 -> 2, 2 -> 3, 1 -> 2, 3 -> 2}"), 4);
  }

  #[test]
  fn graphics_complex_indices_inside_a_nested_curve() {
    assert_case(
      "Normal[GraphicsComplex[{{0, 0}, {4, 0}, {2, 3}}, \
       {Arrow[BezierCurve[{1, 3, 2}]], Arrow[BSplineCurve[{1, {5, 5}, 2}], \
       1]}]]",
      "{Arrow[BezierCurve[{{0, 0}, {2, 3}, {4, 0}}]], \
       Arrow[BSplineCurve[{{0, 0}, {5, 5}, {4, 0}}], 1]}",
    );
  }
}
