# `RecurrenceTable`

Generate a table of values from a recurrence relation. The range may be given
as `{n, nmax}` (starting from 1) or `{n, nmin, nmax}`.

```scrut
$ wo 'RecurrenceTable[{a[n] == a[n-1] + a[n-2], a[1] == 1, a[2] == 1}, a, {n, 10}]'
{1, 1, 2, 3, 5, 8, 13, 21, 34, 55}
```

The second argument may also be an expression in the functions:

```scrut
$ wo 'RecurrenceTable[{x[t+1] == 4 x[t] (1 - x[t]), x[0] == 1/10}, x[t], {t, 3}]'
{9/25, 576/625, 112896/390625}
```
