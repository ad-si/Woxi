# `Coefficient`

Extracts the coefficient of a given power.

```scrut
$ wo 'Coefficient[x^2 + 3 x + 4, x]'
3
```

A form that is not a symbol, such as `Sqrt[5]`, works like a variable too:

```scrut
$ wo 'Coefficient[3 - 2 Sqrt[5], Sqrt[5], 0]'
3
```
