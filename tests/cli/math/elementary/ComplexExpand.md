# `ComplexExpand`

Expands expressions assuming variables are real.

```scrut
$ wo 'ComplexExpand[Abs[x + I*y]]'
Sqrt[x^2 + y^2]
```

Roots of negative numbers are expanded into real and imaginary parts:

```scrut
$ wo 'ComplexExpand[(-1)^(1/3)]'
1/2 + I/2*Sqrt[3]
```
