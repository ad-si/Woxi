# `TimeConstrained`

Evaluates an expression, aborting it once a time limit in seconds has passed.

The limit is checked while the computation runs, so it also stops long loops
and long-running built-ins. An aborted evaluation returns `$Aborted`.

```scrut
$ wo 'TimeConstrained[Do[i, {i, 10^9}], 0.2]'
$Aborted
```

A third argument is returned instead of `$Aborted`.

```scrut
$ wo 'TimeConstrained[Pause[5]; "done", 1/5, "too slow"]'
too slow
```

A computation that finishes in time returns its result.

```scrut
$ wo 'TimeConstrained[Integrate[x^2, x], 5]'
x^3/3
```
