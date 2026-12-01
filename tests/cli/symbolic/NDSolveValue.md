# `NDSolveValue`

Numerically solve a differential equation and return the solution.

## Stationary PDEs on a region

A domain `Element[{x, y}, region]` without a time variable makes a
stationary boundary-value problem, solved by finite elements over a mesh of
the region. Here the Poisson problem `-Δu == 1` on the unit disk, which
vanishes on the edge and peaks at `1/4` in the center:

```scrut
$ wo "f = NDSolveValue[{-Laplacian[u[x, y], {x, y}] == 1, DirichletCondition[u[x, y] == 0, True]}, u, Element[{x, y}, Disk[]]]; Round[f[0, 0], 0.01]"
0.25
```

A system with one unknown per equation is solved the same way, each unknown
with the `"InterpolationOrder"` it asks for — here the Stokes flow in a
square cavity driven by its lid, with quadratic velocities and a linear
pressure. The flow turns back against the lid in the middle of the cavity:

```scrut
$ wo "ops = {Inactive[Div][-Inactive[Grad][u[x, y], {x, y}], {x, y}] + D[p[x, y], x], Inactive[Div][-Inactive[Grad][v[x, y], {x, y}], {x, y}] + D[p[x, y], y], D[u[x, y], x] + D[v[x, y], y]}; bcs = {DirichletCondition[{u[x, y] == 0, v[x, y] == 0}, y < 1], DirichletCondition[{u[x, y] == 1, v[x, y] == 0}, y == 1], DirichletCondition[p[x, y] == 0, x == 0 && y == 0]}; {uf, vf, pf} = NDSolveValue[{ops == {0, 0, 0}, bcs}, {u, v, p}, Element[{x, y}, Rectangle[]], Method -> {\"FiniteElement\", \"InterpolationOrder\" -> {u -> 2, v -> 2, p -> 1}}]; Round[uf[0.5, 0.5], 0.1]"
-0.2
```
