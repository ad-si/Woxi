# `Reduce`

Simplifies a logical condition, e.g. a polynomial equation, to an
equivalent form describing all solutions.

```scrut
$ wo 'Reduce[x^2 == 4, x]'
x == -2 || x == 2
```

The real roots of a sparse polynomial are counted directly, so even a
degree in the thousands is answered at once:

```scrut
$ wo 'Length[{ToRules[Reduce[x^10000 - 3 x^7 + 1 == 0, x, Reals]]}]'
2
```

Woxi keeps specialized built-in paths for polynomial equations, integer
intervals, complex algebra, and common transcendental forms. Exact linear
formulas over the reals and rationals use Woxi's self-contained exact
Fourier-Motzkin engine, including nested quantifiers:

```scrut
$ wo 'Reduce[Exists[y, x < y && y < 1], x, Reals]'
x < 1
```

Exact linear integer formulas use Woxi's self-contained Presburger engine.
Unbounded solution sets are represented symbolically rather than searched up
to an arbitrary cap, and a residue class is reported as a parametrization:

```scrut
$ wo 'Reduce[Exists[y, x == 2 y + 1], x, Integers]'
Element[C[1], Integers] && x == 1 + 2*C[1]
```

A bound on the variable becomes a bound on the parameter:

```scrut
$ wo 'Reduce[Mod[x, 6] == 4 && x > 10, x, Integers]'
Element[C[1], Integers] && C[1] >= 2 && x == 4 + 6*C[1]
```

A transcendental equation has finitely many solutions in a bounded disk.
They are exact where possible, and otherwise transcendental `Root` objects:

```scrut
$ wo 'Reduce[Sin[z] == 0 && Abs[z] < 4, z]'
z == -Pi || z == 0 || z == Pi
```

```scrut
$ wo 'Length[{ToRules[Reduce[Cos[5 z] == Sinh[3 z] && Abs[z] < 2, z]]}]'
7
```

Neither engine invokes Wolfram, an SMT solver, or another subprocess. Inputs
outside the documented exact-linear fragment continue to use Woxi's
specialized internal fallback routes.

The systematic fragment accepts exact rational affine terms (constants,
variables, constant multiples, sums, and differences); `==`, `!=`, `<`, `<=`,
`>`, and `>=`; arbitrary `And`, `Or`, `Not`, and `Xor`; and nested `Exists` and
`ForAll`. Integer formulas additionally accept `Divisible` and
`Mod[affine, positiveInteger] == residue` (or its negation). Target domains are
explicit `Reals`, `Rationals`, or `Integers`. Nonlinear products/powers,
approximate coefficients, mixed integer/real theories, algebraic-number
coefficients, and transcendental atoms are outside this systematic fragment;
some retain separate specialized Woxi behavior.


## Transcendental equations in a bounded region

An equation between entire functions (polynomials, `Exp`, `Sin`, `Cos`,
`Sinh`, `Cosh`) has finitely many roots in a disk `Abs[z] < r`
or a real interval. All of them are listed, including the complex ones:

```scrut
$ wo 'Reduce[Sinh[z] == 0 && Abs[z] < 4, z]'
z == -I*Pi || z == 0 || z == I*Pi
```
