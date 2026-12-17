# `MaxLimit`

Computes the limit superior, the largest value an expression keeps returning to as
a variable approaches a point from either side.

```scrut
$ wo 'MaxLimit[5, x -> 0]'
5
```

```scrut
$ wo 'MaxLimit[-Sign[x], x -> 0]'
1
```

```scrut
$ wo 'MaxLimit[3 + Sin[x], x -> Infinity]'
4
```
