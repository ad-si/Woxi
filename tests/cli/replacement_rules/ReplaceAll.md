# `ReplaceAll` (`/.`)

Replaces parts of an expression according to rules.

```scrut
$ wo '{a, b} /. a -> x'
{x, b}
```

```scrut
$ wo '{x^2, y^2} /. x -> 2'
{4, y^2}
```

An applied anonymous function may carry a replacement, which applies to the
*result* of the application:

```scrut
$ wo '(# + 1) &[2] /. 3 -> 9'
9
```

A condition picks among the ways a sum can be split.

```scrut
$ wo 'p + q + r /. u_ + v_ :> {u, v} /; u === q'
{q, p + r}
```
