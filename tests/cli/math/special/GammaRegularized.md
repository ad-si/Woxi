# `GammaRegularized`

Regularized upper incomplete gamma function Q(a z).

```scrut
$ wo 'GammaRegularized[2, 0]'
1
```

With exact arguments, `N` evaluates it to any precision — here the
probability that a chi-square variable with 19 degrees of freedom
exceeds 466/25:

```scrut
$ wo 'ToString[NumberForm[N[1 - CDF[ChiSquareDistribution[19], 466/25], 10], 6]]'
0.480139
```
