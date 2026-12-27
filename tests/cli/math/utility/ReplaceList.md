# `ReplaceList`

Returns the list of results of every way the rule matches the whole expression.

```scrut
$ wo 'ReplaceList[a, b -> x]'
{}
```

```scrut
$ wo 'ReplaceList[{a, b, c}, {___, x__, ___} -> {x}]'
{{a}, {a, b}, {a, b, c}, {b}, {b, c}, {c}}
```

Sequence patterns nested inside an element give every split of that element:

```scrut
$ wo 'ReplaceList[{{1, 2}, {3}}, {b___, {x__, y___}, a___} -> {x, 0, y}]'
{{1, 0, 2}, {1, 2, 0}, {3, 0}}
```
