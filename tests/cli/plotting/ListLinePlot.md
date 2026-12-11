# `ListLinePlot`

Plots a list of values as a connected line (like `ListPlot` with
`Joined -> True`).

```scrut
$ wo 'Head[ListLinePlot[{1, 2, 3, 4}]]'
Graphics
```

A one-dimensional `InterpolatingFunction` is drawn through its data points:

```scrut
$ wo 'f = Interpolation[{{1., 2.}, {2., 3.}, {4., 1.}, {5., 0.5}}]; Cases[ListLinePlot[f], _Line, Infinity]'
{Line[{{1., 2.}, {2., 3.}, {4., 1.}, {5., 0.5}}]}
```
