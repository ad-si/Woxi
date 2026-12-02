# `TimeRemaining`

Returns the number of seconds left before the time limit of the innermost
enclosing `TimeConstrained` runs out.

```scrut
$ wo 'TimeConstrained[TimeRemaining[] > 4, 5]'
True
```

Outside of `TimeConstrained`, no time limit applies.

```scrut
$ wo 'TimeRemaining[]'
Infinity
```
