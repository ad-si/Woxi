# `GraphData`

(wolframscript announces that it initializes its index in every session; Woxi
prints only the result.)

`GraphData[g, "AutomorphismCount"]` gives the number of symmetries of a
graph — the vertex permutations that map its edges onto its edges:

```scrut
$ wo 'GraphData[#, "AutomorphismCount"] & /@ {"PetersenGraph", "CubicalGraph", {"Cycle", 7}, {"Path", 5}}'
Initializing GraphData indices\.\.\.\. (regex*)
{120, 48, 14, 2}
```

A complete graph admits every permutation of its vertices:

```scrut
$ wo 'GraphData[{"Complete", 6}, "AutomorphismCount"] == 6!'
Initializing GraphData indices\.\.\.\. (regex*)
True
```

`GraphData[g, "LabeledImage"]` draws the graph with each vertex tagged by
its index:

```scrut
$ wo 'Head[GraphData["CubicalGraph", "LabeledImage"]]'
Initializing GraphData indices\.\.\.\. (regex*)
Image
```
