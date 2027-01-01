# `FindInstance`

finds instances of variables that satisfy constraints.

```scrut
$ wo 'FindInstance[x^2 == 4, x]'
{{x -> 2}}
```

Over the integers, an equation that bounds every variable is searched
exhaustively, so an empty list proves that no instance exists:

```scrut
$ wo 'FindInstance[x^2 + y^2 == 3, {x, y}, Integers]'
{}
```
