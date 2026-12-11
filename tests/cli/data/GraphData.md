# `GraphData`

`GraphData[g, "AutomorphismCount"]` gives the number of symmetries of a
graph — the vertex permutations that map its edges onto its edges:

```scrut
$ wo 'GraphData[#, "AutomorphismCount"] & /@ {"PetersenGraph", "CubicalGraph", {"Cycle", 7}, {"Path", 5}}'
{120, 48, 14, 2}
```

A complete graph admits every permutation of its vertices:

```scrut
$ wo 'GraphData[{"Complete", 6}, "AutomorphismCount"] == 6!'
True
```

`GraphData[g, "LabeledImage"]` draws the graph with each vertex tagged by
its index:

```scrut
$ wo 'Head[GraphData["CubicalGraph", "LabeledImage"]]'
Graphics
```
