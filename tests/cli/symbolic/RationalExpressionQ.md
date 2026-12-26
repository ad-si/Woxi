# `RationalExpressionQ`

Tests whether an expression is a ratio of polynomials in the given variables.

```scrut
$ wo 'RationalExpressionQ[(x^2 + 1)/(x - Sin[y]), x]'
True
```

```scrut
$ wo 'RationalExpressionQ[Sqrt[x]/(1 + x), x]'
False
```
