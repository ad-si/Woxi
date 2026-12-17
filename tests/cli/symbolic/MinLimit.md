# `MinLimit`

Computes the limit inferior, the smallest value an expression keeps returning to as
a variable approaches a point from either side.

```scrut
$ wo 'MinLimit[5, x -> 0]'
5
```

```scrut
$ wo 'MinLimit[-Sign[x], x -> 0]'
-1
```

```scrut
$ wo 'MinLimit[3 + Sin[x], x -> Infinity]'
2
```
