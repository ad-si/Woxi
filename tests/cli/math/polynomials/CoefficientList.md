# `CoefficientList`

Returns the list of all coefficients of a polynomial.

```scrut
$ wo 'CoefficientList[1 + 2 x + 3 x^2, x]'
{1, 2, 3}
```

A factor that is no integer power of the variable is part of a coefficient,
and a term that is no polynomial in it belongs to the constant term.

```scrut
$ wo 'CoefficientList[x^2 + x Sqrt[1 + x] + Sqrt[x], x]'
{Sqrt[x], Sqrt[1 + x], 1}
```
