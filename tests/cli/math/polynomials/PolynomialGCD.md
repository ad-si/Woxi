# `PolynomialGCD`

Greatest common divisor of two polynomials.

```scrut
$ wo 'PolynomialGCD[x^2 - 1, x^2 + 2 x + 1]'
1 + x
```

Complex coefficients are Gaussian rationals,
so a factor like `x + I y` is found:

```scrut
$ wo 'PolynomialGCD[x^2 + y^2, x + I y]'
x + I*y
```
