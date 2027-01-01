# `FindMaximum`

Finds a local maximum of a function numerically.

A list of variables needs no starting values:

```scrut
$ wo 'FindMaximum[-(x - 1)^2 - (y - 2)^2 - (z - 3)^2, {x, y, z}]'
{0., {x -> 1., y -> 2., z -> 3.}}
```
