# `Attributes`

Returns the attributes of a symbol.

```scrut
$ wo 'Attributes[E]'
{Constant, Protected, ReadProtected}
```

`Attributes` is listable, so a list of symbols gives one list of attributes per
symbol:

```scrut
$ wo 'Attributes[{Hold, Sequence}]'
{{HoldAll, Protected}, {Protected}}
```

Assigning to `Attributes` replaces all attributes of a symbol,
including those of built-in symbols that are not `Locked`:

```scrut
$ wo 'Attributes[Sin] = {Listable}; Attributes[Sin]'
{Listable}
```
