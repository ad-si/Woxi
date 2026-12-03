# `StringJoin`

```scrut
$ wo 'StringJoin["Hello", " ", "World!"]'
Hello World!
```

Nested lists are flattened at any depth:

```scrut
$ wo 'StringJoin[{{"a", "b"}, {"c", {"d"}}}]'
abcd
```
