# `MemoryConstrained`

Evaluates an expression, aborting it once it uses more than a given number of
bytes of memory. An aborted evaluation returns `$Aborted`.

```scrut
$ wo 'MemoryConstrained[Total[Range[10^7]], 10^6]'
$Aborted
```

A third argument is returned instead of `$Aborted`.

```scrut
$ wo 'MemoryConstrained[Range[10^6], 10^5, "too big"]'
too big
```

A computation that stays within the budget returns its result.

```scrut
$ wo 'MemoryConstrained[Total[Range[100]], 10^6]'
5050
```
