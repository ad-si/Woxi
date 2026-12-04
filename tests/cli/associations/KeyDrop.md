# `KeyDrop`

```scrut
$ wo 'KeyDrop[<|a -> 1, b -> 2, c -> 3|>, {a}]'
<|b -> 2, c -> 3|>
```

The operator form `KeyDrop[keys]` applies to an association later.

```scrut
$ wo 'KeyDrop[{b}][<|a -> 1, b -> 2, c -> 3|>]'
<|a -> 1, c -> 3|>
```

`KeyDrop` also accepts a list of rules and threads over a list of
associations.

```scrut
$ wo 'KeyDrop[{<|a -> 1, b -> 2|>, <|a -> 3|>}, a]'
{<|b -> 2|>, <||>}
```
