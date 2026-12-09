# `PossibleZeroQ`

Tests if an expression is possibly zero.

```scrut
$ wo 'PossibleZeroQ[]'

PossibleZeroQ::argx: PossibleZeroQ called with 0 arguments; 1 argument is expected.
PossibleZeroQ[]
```

Expressions with free symbols are tested numerically at sample points,
so identities are recognized:

```scrut
$ wo 'PossibleZeroQ[Sin[2x] - 2 Sin[x] Cos[x]]'
True
```

```scrut
$ wo 'PossibleZeroQ[(x + y)^2 - x^2 - 2 x y - y^2]'
True
```

The sample points are complex, so an identity that only holds for some
values is not zero:

```scrut
$ wo 'PossibleZeroQ[Sqrt[x^2] - x]'
False
```

Exact values are not rounded to zero, however small:

```scrut
$ wo 'PossibleZeroQ[Sin[x]^2 + Cos[x]^2 - 1 + 10^-30]'
False
```
