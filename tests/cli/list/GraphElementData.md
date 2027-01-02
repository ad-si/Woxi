# `GraphElementData`

`GraphElementData["GraphHighlightStyle"]` lists the settings the
`GraphHighlightStyle` option accepts: `Automatic` followed by the named
styles.

```scrut
$ wo 'GraphElementData["GraphHighlightStyle"]'
{Automatic, Dashed, Dotted, Thick, VertexConcaveDiamond, VertexDiamond, VertexTriangle, DehighlightFade, DehighlightGray, DehighlightHide}
```

Each named style works with the `GraphHighlight` option of `Graph`, which
names the vertices and edges to draw highlighted.

```scrut
$ wo 'Length[GraphElementData["GraphHighlightStyle"]]'
10
```
