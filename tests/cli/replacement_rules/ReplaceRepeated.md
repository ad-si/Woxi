# `ReplaceRepeated` (`//.`)

Repeatedly applies transformation rules until no more changes occur.

```scrut
$ wo 'f[f[f[2]]] //. f[x_] -> x'
2
```

```scrut
$ wo 'f[f[f[f[2]]]] //. f[2] -> 2'
2
```

```scrut
$ wo 'f[f[f[2]]] //. f[x_] -> x + 1'
5
```

Chain pairs into paths: a repeated pattern name links the end of one list
to the start of a later one.

```scrut
$ wo '{{1, 3}, {2, 4}, {3, 2}} //. {{a_, b___, c_}, d___, {c_, e_}, f___} :> {{a, b, c, e}, f, d}'
{{1, 3, 2, 4}}
```
