# `AsymptoticSolve`

Find asymptotic solutions to equations near a point.

```scrut
$ wo 'AsymptoticSolve[x^2 + e x - 1 == 0, x, {e, 0, 2}]'
{{x -> -1 - e/2 - e^2/8}, {x -> 1 - e/2 + e^2/8}}
```

```scrut
$ wo 'AsymptoticSolve[Sin[y] == x, y -> 0, {x, 0, 5}]'
{{y -> x + x^3/6 + (3*x^5)/40}}
```
