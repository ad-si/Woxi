# `NIntegrate`

Numerically integrates an expression over a range.

```scrut
$ wo 'NIntegrate[x^2, {x, 0, 1}]'
0\.333333333333333[0-9] (regex)
```

An integrand that blows up at an endpoint is still integrated accurately — the
nodes crowd toward the endpoints and the endpoint itself is never sampled:

```scrut
$ wo 'NIntegrate[1/Sqrt[x], {x, 0, 1}]'
2\.(0+\d*)? (regex)
```

```scrut
$ wo 'NIntegrate[Log[x]/Sqrt[x], {x, 0, 1}]'
-(4\.(0+\d*)?|3\.999999999[0-9]+) (regex)
```

```scrut
$ wo 'NIntegrate[Sqrt[Tan[x]], {x, 0, Pi/2}]'
2\.2214414[0-9]+ (regex)
```

Breaking the interval at an interior singularity works the same way:

```scrut
$ wo 'NIntegrate[1/Abs[Sqrt[x]], {x, -1, 0, 1}]'
4\.(0+\d*)? (regex)
```

An odd integrand over a range symmetric about 0 is zero. Only the right half
is integrated, to check that the integral exists; when it does not,
`NIntegrate::oidiv` follows the half's `NIntegrate::ncvb` (wolframscript also
emits `NIntegrate::slwcon` before it, which Woxi does not):

```scrut
$ wo 'NIntegrate[x Exp[-x^2], {x, -Infinity, Infinity}]'
0.
```

```scrut
$ wo 'Quiet[NIntegrate[x, {x, -Infinity, Infinity}], {NIntegrate::slwcon, NIntegrate::ncvb}]'

NIntegrate::oidiv: The odd integrand x is being considered as zero over the specified region but may actually be divergent\.\s? (regex)
0.
```

An oscillatory integrand over an infinite range is summed between the points
where its phase advances by π, and the resulting series is extrapolated to
its limit:

```scrut
$ wo 'NIntegrate[Sin[x]/x, {x, 0, Infinity}]'
1\.570796[0-9]+ (regex)
```

```scrut
$ wo 'NIntegrate[BesselJ[0, x], {x, 0, Infinity}]'
(1\.(0+\d*)?|0\.99999999[0-9]+) (regex)
```
