---
icon: lucide/diff
---

# Wolfram Language conformance gaps

Known places where Woxi's output differs from `wolframscript`'s.
Every entry was found by diffing the two engines and verified against the
Wolfram Language; none of them is fixed yet.

Where an entry says **not reproducible**, the difference comes from a choice
Wolfram makes internally (an algorithm's tie-break, a library's rounding, a
front-end representation) that cannot be recovered from its output — those are
recorded so they are not investigated twice.


## Output form, ordering and rendering

### `Multicolumn` with a count beyond the machine integers

`Multicolumn[{1, 2, 3}, 10^20]` fails inside wolframscript's own layout code:
`PadRight::normal`, `PadRight::ilsm` and `Partition::ilsmp` messages, and a
`Grid[Transpose[PadRight[…]], …]` or `Grid[Transpose[Partition[…]], …]` whose
form depends on which count is too large. Woxi leaves the call unevaluated
without a message.

### Named `GraphStyle` themes other than `"SmallNetwork"`

`Graph[…, GraphStyle -> "BasicGreen"]` (and the other named themes that
`GraphStyle` accepts, apart from `"SmallNetwork"`) is drawn in Woxi's default
blue look instead of the theme's colors and vertex shapes.

### Long message arguments are not abbreviated

Wolfram prints the expressions inside a message in `Short` form, so a long
list reads `{1, 2, 3, 4, 5, …, <<990>>}`. Woxi does not implement `Short`, so
it prints every element. On a large array, such as a 512×512 matrix passed to
`Fourier` with a string inside, that makes messages megabytes long, and laying
them out in Woxi Studio takes minutes.

### `ListPlot3D` of a height array with a three-range `DataRange`

`ListPlot3D[matrix, DataRange -> {{x0, x1}, {y0, y1}, {z0, z1}}]` reports
`ListPlot3D::invdrange` in both engines. After the message, Mathematica draws
a flat surface at height 0 over the unit square, inside a unit box, whatever
the data is. Woxi draws the data as usual, over its default index ranges.
The rule behind Mathematica's degenerate surface is unknown.

### StandardForm boxes of `Column` with a spacing, options or `Frame`

`ToBoxes[Column[{a, b}]]` and `ToBoxes[Column[{a, b}, Center]]` give the
`TagBox[GridBox[{{a}, {b}}, GridBoxAlignment -> …, DefaultBaseStyle ->
"Column", GridBoxItemSize -> …], "Column"]` that notebooks store. The forms
Woxi gives for a spacing (`GridBoxSpacings -> {"Columns" -> {{Automatic}},
"Rows" -> {{s}}}`) and an `ItemStyle` (`GridBoxItemStyle -> {"Columns" ->
{{s}}, "Rows" -> {{s}}}`), and their position among the options, are not
verified against wolframscript. Any other option (`Frame`, `Background`,
`Dividers`, …) leaves the boxes as the plain call `RowBox[{"Column", "[",
…, "]"}]`.

### StandardForm boxes of `Piecewise` are its plain call

`ToBoxes[Piecewise[{{a, b}, {c, d}}, 0]]` is
`RowBox[{"Piecewise", "[", …, "]"}]` in Woxi. wolframscript builds the same
braced `GridBox` (tagged `"Piecewise"`, the default in a
`TagBox["True", "PiecewiseDefault", …]` row, shown even when it is `0`) as
in TraditionalForm, and wraps a held one in `TagBox[…, HoldForm]`. Only the
TraditionalForm boxes are implemented.

### A row of pictures does not wrap at a fixed-width `Pane`

The front end breaks a `Row` wider than the `Pane` (or window) it is set in
onto further lines, pictures included:
`Pane[Row[Table[Graphics[Disk[]], {12}]], {300, 200}]` shows its disks on
several lines. Woxi re-flows text to a fixed width, but keeps a row of
pictures on one line, so the pictures past the pane's right edge are
clipped.

### `DownValues` shows a named list pattern as `name_List`

A definition such as `h[g : {__}, n_] := …` matches exactly like Wolfram's
(`h[{}, 1]` stays unevaluated), but `DownValues[h]` and `Definition[h]` print
its left-hand side as `h[g_List, n_]` instead of `h[g:{__}, n_]`: the
named list pattern is compiled into a `List` head plus an element condition,
and the display rebuilds the pattern from the head alone.

### `Show` of a 3D plot drops the default surface boundary

Plot3D outlines where a surface meets the plot box in its own picture, but
that default outline is not part of the extracted `Graphics3D` primitives
(wolframscript keeps it implicit too, through
`Method -> {"DefaultBoundaryStyle" -> …}`). Woxi's `Graphics3D` renderer
does not reconstruct it for Plot3D, so `Show[Plot3D[…], …]` draws the
surface without the dark rim wolframscript shows at the box walls. An
explicit `BoundaryStyle -> style` is kept as `Line` primitives and survives
`Show`. ContourPlot3D and RegionPlot3D record their default outline in a
`Method -> {"DefaultBoundary" -> …}` option of their `GraphicsComplex`
(wolframscript has no such option), which `Show` draws.

### `Epilog` placement in an outline-fitted wide 3D picture

In a sphere-framed `Graphics3D` the `Epilog`'s scaled coordinates span the
centered square of the picture's shorter side, which Woxi follows. In a
picture fitted to its box outline Woxi stretches them over the whole
picture, but Wolfram's placement there depends on the scene: snapshots of a
Demonstration's unboxed telescope (`ViewPoint -> {-1, -2, 3}`,
`ImageSize -> {600, 400}`) with an image inset at `{0.124, 0.71}` center it
about 141 px from the left edge for a 5.75 × 1.5 × 1.5 box and about 169 px
for a 5.75 × 1 × 1 one, where Woxi puts it at 74 px. The rule behind these
positions is not recovered yet.

### The minimum script size is not honored in every label

The front end never sets a sub- or superscript below 9 points
(`ScriptMinSize` in its working environment): a script of 10-point text is
drawn at 9 points, and a script of that script stays at 9 points. Woxi
holds the scripts of a graphics `Text` primitive to that minimum
(`Graphics[Text[Subscript["F", "net"], {0, 0}]]` sets `net` at 90 % of
`F`), and those of the `PlotLabel`, `FrameLabel` and `AxesLabel` of
plots and of a `Graphics` (whose tick labels too), but the tick labels of
plots (`10^5`), `Graphics3D` labels, legends and control labels still set
every script at 70 % of its base, and a digit script
folded into a Unicode glyph (`x₂`) keeps that glyph's own size, unless the
base or the script has a size of its own. The widths
used to place an offset `Text` also still count a script at 70 %.

### Inline box code in a graphics `Text` is never italic

Inside graphics, Wolfram sets the single-letter symbols of typeset math in
italics, including those of a string carrying inline box code:
`Graphics[Text[TraditionalForm["\!\(\*SuperscriptBox[\(x\), \(2\)]\)"]]]`
shows an italic x². Woxi's graphics `Text` folds such box code to plain
Unicode text (`x²`) before any italic decision, so the letter stays
upright. `Graphics[Text[TraditionalForm[x^2]]]` (an expression, not a box
string) is italic as in Wolfram. Exported on its own (not inside graphics),
the same math is upright in both.

### A long number in a fixed-width column breaks a few digits later

A published Demonstration snapshot shows a long integer string in
`Pane[Text[Style[Column[{…}, ItemSize -> 28], 20]], {500, 410}]` broken
into lines of 41 digits plus a hyphen, a width of about 466 points: less than
both the pane (500) and the column at 28 ems of 20 points (560). Woxi breaks
the digits at the pane's width, measured by the wider of the Arial metrics
and the drawn face, which gives about 42 digits per line. The 466 points match
28 widths of an Arial `M` (0.833 em), but the column's own width in Woxi (and
the tests that pin it) take an em as the font size, so this waits for a
wolframscript check. The single letters of `ToString[f[n], TraditionalForm]`
in the same snapshot (`Cₙ`) are italic, while Woxi sets them upright, as
noted for inline box code above.

### `Sum` does not give its index a value seen by other definitions

`f[] := k; Sum[f[], {k, 4}]` is `10` in Wolfram, whose `Sum` gives `k`
each value in turn (as `Do` and `Table` do in Woxi too). Woxi's `Sum`
substitutes the index into the summand as written, so `f[]` is evaluated
once with `k` unset and the result is `4*k`.

### Displaying held `Graphics[…]` evaluates its primitives

A front end draws a typeset `GraphicsBox` as it stands. Woxi's typeset
display (the Playground/Studio SVG of a result) turns the box back into a
`Graphics[…]` expression and renders it with the ordinary `Graphics`
renderer, which evaluates the content. So the display of
`Hold[Graphics[{n++; Point[{0, 0}]}]]` increments `n`. Messages raised by
that drawing (`Part::pkspec1` from a held `Graphics[Line[pts[[i]]]]` inside
a `Table`) are discarded, but side effects are not undone.

### `Rationalize[x, dx]` sometimes picks a different approximation

Fuzzed against wolframscript on 2026-11-12: Woxi agrees on 188 of 200
random `Rationalize[x, dx]` calls. In the rest wolframscript passes over the
first continued-fraction semiconvergent within `dx` for a later one closer
to `x` — `Rationalize[-1.1864498315073577, 1/7]` is `-6/5` (error 0.014)
rather than `-5/4` (error 0.064), `Rationalize[-18.74513989, 0.001]` is
`-881/47` rather than `-806/43` — without a rule that fits all cases
(neither "convergents only", which gets 158, nor "semiconvergents with
k ≥ a/2", which gets 189). The default tolerance, including leaving machine
reals beyond 2^38 unchanged, agrees.

### The sixteenth digit of `RealDigits` of a machine real

`RealDigits[x]` of a machine real gives the 16 significant digits of the
exact binary value, correctly rounded, and an explicit length truncates
those (fuzzed against wolframscript on 2026-11-12: 285 of 300 random calls
agree). In the rest wolframscript's sixteenth digit is one off the correctly
rounded one — `RealDigits[9648.194244925962]` ends in `…6, 3` although the
value is `9648.19424492596226…`, and `RealDigits[0.40866721094200176]` ends in
`…1, 7` for `0.408667210942001757…` — and for some values it stops a digit
early with `Indeterminate` (`RealDigits[0.9150242254297728, 10, 17]`).
That points to a limited-precision conversion whose exact rule has not
been decoded.

`ToString[N[1/1000000, 20]]` shows 19 mantissa digits in wolframscript and
20 in Woxi: wolframscript stores the number in binary, just below 10^-6,
while Woxi's arbitrary-precision reals are decimal.

### `ToString` does not bracket a `!` inside a sum or a difference

wolframscript's OutputForm text brackets a prefix `Not` that is an
operand of `+` or `-`: `ToString[a + !x]` is `"a + (!x)"`, `ToString[b - !x]`
is `"b - (!x)"`. Woxi's printed form brackets it (`a + ( !x)`) but its
`ToString` text gives `"a + !x"`. (`ToString` drops the space before `!` as
wolframscript does — `ToString[{1, !x}]` is `"{1, !x}"` — while the InputForm
text keeps it: `ToString[!x, InputForm]` is `" !x"`.)

Woxi and Wolfram usually agree on the *value* and disagree on how it is
printed. This is by far the largest group.

### InputForm does not normalize function spellings to operator syntax

`ToString[…, InputForm]` (and plain output) prints the function-call spelling
where WL prints the operator, so the two spellings of the same expression
render differently:

```sh
# In a result (an unevaluated ReplaceAll is what a failed replacement returns):
wolframscript -code 'ToString[ReplaceAll[x, 5], InputForm]'         # x /. 5
woxi eval 'ToString[ReplaceAll[x, 5], InputForm]'                   # ReplaceAll[x, 5]

# In a held expression:
wolframscript -code 'ToString[Unevaluated[ReplaceRepeated[x, 5]], InputForm]'   # x //. 5
woxi eval 'ToString[Unevaluated[ReplaceRepeated[x, 5]], InputForm]'             # ReplaceRepeated[x, 5]
```

The affected heads are `ReplaceAll` (`/.`) and `ReplaceRepeated` (`//.`).
`Map`, `Apply`, `MapApply`, `MapAll` and `Part` print with their operators.

### `InputForm` brackets more than the printed form does

wolframscript's `ToString[…, InputForm]` brackets things its top-level output
leaves bare, so the two disagree only when the InputForm *string* is compared:

```sh
wolframscript -code 'Hold[{1, 2}?f]'                          # Hold[{1, 2}?f]
wolframscript -code 'ToString[(Hold[{1, 2}?f]), InputForm]'   # Hold[({1, 2})?f]
```

Woxi prints `Hold[{1, 2}?f]` in both. A `Graph`'s options are the same story:
InputForm wraps them in a `List` (and reorders them into its own canonical
order), the printed form does not.

The same holds for `FullForm`: `FullForm[a || Xor[b, c]]` prints
`FullForm[a || Xor[b, c]]` (Woxi too), while `ToString[…, InputForm]` of it is
`FullForm[a || (Xor[b, c])]` — a comparison of the two is a harness artifact.

### A logical connective as the operand of `^`, `!`, `;;` or a held `+`

InputForm brackets `Xor`/`Nand`/`Nor`/`Xnor`/`Equivalent` calls by their
operator's precedence (215). Woxi does so under `&&`, `||`, `!`, an evaluated
`+`/`*`, unary minus, comparisons and a call head, but not yet as a `Power`
operand, a `Factorial` operand, a `Span` side, or a term of a held `Plus`:

```sh
wolframscript -code 'ToString[{a^Xor[b, c], Xor[b, c]!, Hold[Xor[a, b] + c]}, InputForm]'
# {a^(Xor[b, c]), (Xor[b, c])!, Hold[(Xor[a, b]) + c]}
```

### A held `Rational[n, d]` call prints as the fraction

Woxi stores a rational number as a `Rational[n, d]` call, so the literal call
held unevaluated cannot be told apart from the number:
`Hold[Rational[1, 2]]` prints `Hold[1/2]` (WL: `Hold[Rational[1, 2]]`) and
`Hold[Rational[1, 2]] === Hold[1/2]` is `True` (WL: `False`).

### `DateString` of a year beyond the machine range

WL's date code overflows for machine-integer years of about `10^15` and more
(`DateString[{10^16, 4, 15}, "ISODate"]` is `"1874919424-04-15"`), and a
bignum year gets a leading `+` (`"+200000000000000000007-04-15"`) and, when
negative, a day one off. Woxi keeps such dates unevaluated. **Not
reproducible** (overflow artifacts).

### `NumberForm` around a product with a rational coefficient

`ToBoxes[NumberForm[x/3, 3]]` is `TagBox[FractionBox["x", <3>], …]` in WL;
Woxi boxes the coefficient as its own fraction, `RowBox[{FractionBox[<1>,
<3>], " ", "x"}]`.

### Unary minus inside a pure function round-trips as a subtraction

```sh
wolframscript -code 'ToString[Unevaluated[-# &], InputForm]'  # -#1 &
woxi eval 'ToString[Unevaluated[-# &], InputForm]'            # 0 - #1 &
```

Same family as the known `Not[#2]` vs `!#2` rendering gap.

### Association inside Unevaluated echoes with the wrong spelling

```sh
wolframscript -code 'ToString[Unevaluated[<|1 -> a|>], InputForm]'  # Association[1 -> a]
woxi eval 'ToString[Unevaluated[<|1 -> a|>], InputForm]'            # <|1 -> a|>
```

Cosmetic, and confined to held echoes: `ToString[<|1 -> a|>, InputForm]` agrees
on both engines.

### A unary minus inside `Backslash` is not bracketed

`Backslash` (precedence 460) binds looser than unary minus (480), yet
wolframscript brackets a negated operand anyway; Woxi prints it bare. Both
re-parse to the same tree.

```sh
wolframscript -code 'ToString[Hold[Backslash[-a, b]], InputForm]'   # Hold[(-a) ∖ b]
woxi eval 'ToString[Hold[Backslash[-a, b]], InputForm]'             # Hold[-a ∖ b]
```

### `-a/b` groups differently, and a held reciprocal is not canonicalized

Woxi groups `-a/b` as `-(a/b)` where wolframscript groups it as `(-a)/b` — a
parse-precedence difference rather than a rendering one. `Hold[-1/x]` prints
`-1/x` where wolframscript canonicalizes to `-x^(-1)`. `- -x` and `!!a` are
parse errors in Woxi (the grammar forbids a second prefix operator).

### `ToString` renders 1D where wolframscript renders 2D ASCII art

```sh
wolframscript -code 'ToString[a/b]'   # a over a bar over b
woxi eval 'ToString[a/b]'             # a/b

wolframscript -code 'ToString[x^2]'   # a raised 2 above x
woxi eval 'ToString[x^2]'             # x^2
```

The bare top-level echo is 1D in **both** engines — only `ToString` (and an
explicit `OutputForm` wrapper) triggers the 2D layout. `Sqrt[x]` and matrices
already agree. Switching the default `ToString` path to Woxi's existing 2D
renderer would move a great many snapshots at once, so fractions and powers are
still 1D.

Consequences elsewhere: `ToString[-48/2033]`, `ToString[-10/3]`,
`ToString[1.5*^10]` and 2D rationals inside most built-in message text
all print flat (see "Message repetition and 2D layouts").

### `NumberForm` does not switch to scientific notation

```sh
wolframscript -code 'ToString[NumberForm[123456789.]]'  # 1.23457 × 10^8
woxi eval 'ToString[NumberForm[123456789.]]'            # 123457000.
```

Also `NumberForm[1000000.]` (WL `1. × 10^6`) and `NumberForm[1.5*10^-8]`
(WL `1.5 × 10^-8`). In-range reals — roughly `10^-5 ≤ |x| < 10^6` — agree.

### A `NumberForm` nested in a list or call shows its head

At the top level a number-display form prints as its formatted number, but
inside another expression Woxi keeps the wrapper:

```sh
wolframscript -code '{NumberForm[1.23456789, 9], 2.5}'  # {1.23456789, 2.5}
woxi eval '{NumberForm[1.23456789, 9], 2.5}'            # {NumberForm[1.23456789, 9], 2.5}
```

The same happens under `ToString` and for `f[NumberForm[…]]`.

### `NumberForm`/`ScientificForm` round half-to-even, wolframscript rounds half-up

```sh
wolframscript -code 'ToString[ScientificForm[12345., 4]]'  # 1.235 × 10^4
woxi eval 'ToString[ScientificForm[12345., 4]]'            # 1.234 × 10^4
```

Only at an exact-half significant-figure boundary; anything with a non-zero
tail agrees. A latent edge in the same area: a decimal that rounds *up* across
`10^6` (`999999.6`) stays `1000000.` in the box path instead of switching to
`1.×10^6`.

### `NumberFormat` and `BaseForm` of a real are unimplemented

`NumberForm[…, NumberFormat -> f]` stays unevaluated where WL renders
`1234.5e`, and `BaseForm[0.5, 2]` stays unevaluated where WL gives `0.1` over a
subscript 2.

### `TextString` falls back to `ToString` for symbolic expressions

WL writes a `FullForm`-like linear form with numericized leaves — `x + y` →
`"Plus[x, y]"`, `Sqrt[x]` → `"Power[x, 0.5]"`, `a/b` →
`"Times[a, Power[b, -1]]"`, but `f[1/2]` → `"f[0.5]"`. Woxi keeps the ordinary
2D `ToString` form. (`TextString[100!]` is `"∞"` in wolframscript — a formatter
overflow that is deliberately not reproduced.)

### TeXForm orders the terms of a sum by monomial degree

```sh
wolframscript -code 'ToString[TeXForm[1 + x + x^2]]'      # x^2+x+1
woxi eval 'ToString[TeXForm[1 + x + x^2]]'                # x+x^2+1

wolframscript -code 'ToString[TeXForm[a x^2 + b x + c]]'  # a x^2+b x+c
woxi eval 'ToString[TeXForm[a x^2 + b x + c]]'            # c+b x+a x^2

wolframscript -code 'ToString[TeXForm[Sin[x] + Cos[y]]]'  # \sin (x)+\cos (y)
woxi eval 'ToString[TeXForm[Sin[x] + Cos[y]]]'            # \cos (y)+\sin (x)
```

Woxi keeps the canonical order and only moves numbers (and complex atoms) to
the end; Wolfram sorts by the monomial, highest degree first. Neither
"reverse the canonical order" nor "stable sort by total degree" reproduces
all the samples — `3 + a + b` stays `a+b+3` (not reversed) while
`Cos[y] + Sin[x]` does reverse, and `x^3 + x^2 y^2` keeps `x^3` first even
though its total degree is lower — so this needs WL's actual lexicographic
monomial comparison. Everything else in a 211-expression TeXForm sweep
agrees.

`TraditionalForm` boxes share the order, and a Demonstration that keys a
lookup table on `ToString[f, TraditionalForm]` (NewtonsMethod) then misses
the saved control value:

```sh
wolframscript -code 'ToString[Sin[x] + 3 Cos[x], TraditionalForm]'  # sin(x) + 3 cos(x) boxes
woxi eval 'ToString[Sin[x] + 3 Cos[x], TraditionalForm]'            # 3 cos(x) + sin(x) boxes
```

More samples of the order: `a + b + Sin[a]` is `a+sin(a)+b`, `3 + a + Cos[b]`
is `a+cos(b)+3`, and `Cos[x] + Sin[x] + Tan[x]` is `sin(x)+cos(x)+tan(x)`.

Terms that tie in `TraditionalFormDump`ordplus` (the same variables to the
same powers) go by the canonical order of their boxes less the numeric
coefficient, and partial fractions in one variable keep their canonical order
with the first one moved to the end. Both rules come from samples. With mixed
powers of shifted variables Wolfram orders some terms differently:

```sh
# 1/(x+1)^2 + 1/(x+2), Woxi: 1/(x+2) + 1/(x+1)^2
wolframscript -code 'ToBoxes[1/(x + 1)^2 + 1/(x + 2), TraditionalForm]'
# 1/(x+3) + 1/(x+1)^2 + 1/(x+2), Woxi: 1/(x+3) + 1/(x+2) + 1/(x+1)^2
wolframscript -code 'ToBoxes[1/(x + 1)^2 + 1/(x + 2) + 1/(x + 3), TraditionalForm]'
```

### TeXForm writes a rational exponent's quotient with a `\left.` bar

```sh
wolframscript -code 'ToString[TeXForm[x^(1/(2 y))]]'  # x^{\left.\frac{1}{2}\right/y}
woxi eval 'ToString[TeXForm[x^(1/(2 y))]]'            # x^{\frac{1}{2 y}}
```

(Whether a rational coefficient folds into its factor's fraction —
`\frac{f(x)}{2}` against `\frac{1}{2} \log \left(x^2+1\right)` — now follows
a box-count estimate of the factor that reproduces every probed case; see
`tex_box_weight` in `src/functions/string_ast.rs`.)

### TeXForm orders a product's factors by Woxi's own `Times` order

```sh
wolframscript -code 'ToString[TeXForm[Sin[x]^2 Star[a, b]]]'  # \sin ^2(x) (a*b)
woxi eval 'ToString[TeXForm[Sin[x]^2 Star[a, b]]]'            # (a*b) \sin ^2(x)

wolframscript -code 'ToString[TeXForm[(1 + x) y (a + b)]]'    # (x+1) y (a+b)
woxi eval 'ToString[TeXForm[(1 + x) y (a + b)]]'              # y (a+b) (x+1)

wolframscript -code 'ToString[x^2 Sqrt[a^2 - x^2], InputForm]'  # x^2*Sqrt[a^2 - x^2]
woxi eval 'ToString[x^2 Sqrt[a^2 - x^2], InputForm]'            # Sqrt[a^2 - x^2]*x^2
```

The renderer shows the factors in the order the evaluated `Times` holds
them (moving symbols ahead of a constant-free sum, as WL does). The
difference is upstream, in how Woxi sorts `Star[a, b]` against a power, one
sum against another, and a power of a sum against a power of a symbol; see
the `Times` ordering entries below.

### A minus written in front of a held rational coefficient

```sh
wolframscript -code 'ToString[TeXForm[HoldForm[-(4/3) Subst[a, b]]]]'  # \frac{1}{3} (-4) \text{Subst}(a,b)
woxi eval 'ToString[TeXForm[HoldForm[-(4/3) Subst[a, b]]]]'            # -\frac{4}{3} \text{Subst}(a,b)
```

WL boxes the held `Times[Times[-1, Times[4, Power[3, -1]]], Subst[a, b]]`
piecewise, leaving `(-4)` stranded behind the `\frac{1}{3}`; Woxi gathers
the coefficient into one signed fraction, as both engines do for the
evaluated `Times[Rational[-4, 3], Subst[a, b]]`. Not reproduced on purpose.

### A held `1/x` loses its explicit `1` in FullForm and Part

```sh
wolframscript -code 'ToString[FullForm[Hold[1/(2 y) z]]]'  # Hold[Times[Times[1, Power[Times[2, y], -1]], z]]
woxi eval 'ToString[FullForm[Hold[1/(2 y) z]]]'            # Hold[Times[Power[Times[2, y], -1], z]]

wolframscript -code 'Hold[1/(2 y)][[1, 1]]'  # 1
woxi eval 'Hold[1/(2 y)][[1, 1]]'            # 2*y
```

WL reads `1/(2 y)` as `Times[1, Power[Times[2, y], -1]]` and keeps the `1`
while the expression is held; Woxi's parse tree is the quotient itself, so
`Part` sees the divisor and the exponent as its two parts. The evaluated
expression is the same in both.

### TraditionalForm boxes are written out inline instead of as TemplateBoxes

`ToBoxes[TraditionalForm[…]]` differs in representation, not in picture:
wolframscript hands every special function to a named front-end template —
`TemplateBox[{"n","x"}, "LegendreP"]`, `{"x"}, "Gamma"`, `{"s"}, "Zeta"` —
while Woxi writes the same layout out as
`SubscriptBox`/`SubsuperscriptBox` rows, because it has no front end and its
own box renderers have to draw it. Only the outer
`TagBox[FormBox[…, TraditionalForm], …]` wrapper is common; `n!` and
`Subscript[a, b]` do conform.

`Row` is a template in both (`{"2","x","t"}, "RowDefault"`) — but only in the
box *escape* an `InputForm` string carries, which nothing has to draw.
The box builder that feeds Woxi's own renderers keeps flattening it:
`ToString[Row[{"a", 1}], TraditionalForm]` is `RowBox[{a, 1}]` against WL's
`TemplateBox[{"a", 1}, RowDefault]`, and `ToBoxes[Row[{"a", 1}]]` writes the
call's own source out as a `RowBox`. `ToBoxes` there also takes only one
argument where WL takes a form as the second.

Smaller TraditionalForm typesetter differences, all in representation:

- An inverse trig function is `arctan(x)`, WL writes `tan^-1(x)`
  (`SuperscriptBox["tan", RowBox[{"-", "1"}]]`).
- A held call keeps its StandardForm spelling in WL — `Hold[TraditionalForm[
  Style[x, Red]]]` boxes as `Style[x, Red]` and `Exp[x]` as `exp(x)`,
  `Column[…]` as its `GridBox` — where Woxi typesets the call.
- `Times[-1, Pi, a]` is `-π a`; WL writes `π (-a)`.
- A curried call `h[x][y, z]` gets WL's extra row around the arguments.
- `EulerGamma`, `GoldenRatio` and `Catalan` are `TagBox`es in WL, bare glyphs
  in Woxi, and keep their canonical place in a product where the numeric
  constants (numbers, `ⅈ`, `ⅇ`, `π`, `°`) move to the front in both.
- `ToString[TraditionalForm[…]]` and the InputForm of a held
  `TraditionalForm[…]` write `Row` as its template and a styled string with
  its quotes, as WL does; `ToString[…, TraditionalForm]` keeps the flat
  `RowBox`, the `U+2147`/`U+2148` letters and the `U+2009` gap Woxi's own
  renderers draw, where WL writes the template, `\[ExponentialE]` and `" "`.

The same goes for `Binomial[n, k]` (WL: `TemplateBox[{n, k}, "Binomial"]`,
Woxi: `RowBox[{"(", GridBox[{{n}, {k}}], ")"}]`), the hypergeometric family
(WL: a nest of `TagBox`es with `InterpretTemplate`, Woxi: the
`SubscriptBox["", p]`/`SubscriptBox["F", q]` row with `;`-separated
parameters, and `F̃` with a combining tilde for the regularized ones) and `Grad`/`Div`/`Curl`/`Laplacian` with a coordinate list (WL:
`TemplateBox[{f, {x, y}}, "Grad", SyntaxForm -> Del]`, Woxi: a
`SubscriptBox["∇", {x, y}]` row), and the step and delta functions (WL:
`TemplateBox[{x}, "HeavisideThetaSeq"]` and `{x}, "DiracDeltaSeq"`, and
`UnitStep[x]` is drawn as `θ(x)` too, Woxi: the rows `θ(x)` and `δ(x)`).
The pictures agree.

### TraditionalForm of a held product cannot see the source's parentheses

WL's parser keeps a parenthesized product as a nested `Times`, and
TraditionalForm brackets such a group as one factor: `(a b) c` is
`(a b) c`, `(a e/b) c` is `((a e) c)/b`, and `(-a) b` keeps its `(-a)`.
Woxi's held tree is the binary `a*b` chain, which is the same with or
without the parentheses. A quotient written as the left factor of a
product is therefore read as the parenthesized group (`(8 π G/c⁴) T` sets
as `(8 π G) T/c⁴`, as in WL), so the unparenthesized `a e/b c`, flat in WL,
sets as `((a e) c)/b`; and `(a b) c` sets flat, `-a b` and `(-a) b` both as
`-(a b)`:

```sh
wolframscript -code 'ToString[ToBoxes[TraditionalForm[HoldForm[a e/b c]]], InputForm]'
# …FractionBox[RowBox[{"a", " ", "e", " ", "c"}], "b"]…
woxi eval 'ToString[ToBoxes[TraditionalForm[HoldForm[a e/b c]]], InputForm]'
# …FractionBox[RowBox[{RowBox[{"(", RowBox[{"a", " ", "e"}], ")"}], " ", "c"}], "b"]…
```

The fix is a parser that records a parenthesized `Times` as its own node.

Two smaller ones in the same typesetter: an exponent that is a quotient
stays a stacked `FractionBox` (WL writes it inline, `SuperscriptBox["x",
RowBox[{"a", "/", "b"}]]`, and `x^(1/3)` as `RadicalBox`), and a large
operator's body follows its `∑`/`∫` after a `" "` item WL does not write.

### `ToBoxes` in StandardForm drops a held TagBox

The TraditionalForm builder keeps a held `TagBox`; the StandardForm one does
not. (`ToBoxes[Style[x, Red]]` is `StyleBox["x", RGBColor[1, 0, 0],
StripOnInput -> False]` in both, as in wolframscript.)

### StandardForm boxes: complex numbers, logical operands of a sum

The odd shape WL gives an inexact complex coefficient's parts (a trailing `" "` token after the real
part) is not reproduced. A logical operand of a sum is
not parenthesized: `ToBoxes[x + (a && b)]` gives `RowBox[{x, +, RowBox[{a,
&&, b}]}]`, WL wraps the `&&` in parentheses (the infix `&&`/`||`/`|`/`!`
operands themselves are parenthesized by precedence).

### StandardForm boxes: `==` and derivatives

```sh
wolframscript -code 'ToString[ToBoxes[a == b], InputForm, CharacterEncoding -> "ASCII"]'
# RowBox[{"a", "\[Equal]", "b"}]
woxi eval 'ToString[ToBoxes[a == b], InputForm, CharacterEncoding -> "ASCII"]'
# RowBox[{"a", "==", "b"}]
wolframscript -code 'ToString[ToBoxes[Derivative[3][f]], InputForm]'
# SuperscriptBox["f", TagBox[RowBox[{"(", "3", ")"}], Derivative], MultilineFunction -> None]
woxi eval 'ToString[ToBoxes[Derivative[3][f]], InputForm]'
# SuperscriptBox["f", "′′′"]
```

WL boxes `Equal` with the private-use `\[Equal]` (U+F431) and a derivative
with `MultilineFunction -> None`, its order of three or more as a
`TagBox[…, Derivative]` around `(n)`. Woxi writes `==` and leaves out the
option, because its box renderers read a two-argument `SuperscriptBox` and
have no glyph for `\[Equal]` yet. The same difference shows up in an
operand of `Infix` or `Prefix` boxes.

### A box segment mid-string is not shown as DisplayForm

WL renders a `\!\(\*…\)` box segment *anywhere* in a string as
`DisplayForm[<box>]` in terminal OutputForm; Woxi only does it when the string
*starts* with the segment. Generalizing it would break plot labels, whose SVG
renderer typesets the raw markers — the real fix needs a "terminal text" vs
"text handed to a typesetter" distinction the form system does not have.

`\!\(…\)` **without** `\*` is full 2D linear syntax; WL parses it into a
`RowBox`, Woxi leaves it literal.

### Machine reals in grid cells render at six significant figures

`TableForm`/`Grid`/`MatrixForm` cells and typeset labels round machine reals to
6 significant figures with a `×10^exp` switch outside `[-5, 5]`, matching WL's
StandardForm. The CLI `eval` InputForm keeps full precision, as
`wolframscript -code` does. This is a deliberate display rule, listed here
because it makes the two layers disagree with each other.


### A pure function's message prints a one-argument `Plus` as `+x`

```sh
wolframscript -code 'Plus[##2] &[]'   # Function::slots: SlotSequence[2] in +##2 &  cannot be filled from (+##2 & )[].
woxi eval 'Plus[##2] &[]'             # Function::slots: SlotSequence[2] in Plus[##2] &  cannot be filled from (Plus[##2] & )[].
```

The result, `##2`, matches; only the message text differs. Outside a
message (`Plus[x] &`, `Hold[Plus[x]]`) both engines print `Plus[x]`.

## Canonical ordering of Plus and Times

### Times does not fold a real coefficient into an imaginary one

```sh
wolframscript -code 'ToString[FullForm[-2 I x]]'
# Times[Complex[0, -2], x]
woxi eval 'ToString[FullForm[-2 I x]]'
# Times[-2, Complex[0, 1], x]
```

Wolfram multiplies all numeric factors of a product into one coefficient,
complex ones included; Woxi keeps the real coefficient and the imaginary
unit apart whenever a symbolic factor is present (`-I` alone is
`Complex[0, -1]` in both). The printed form agrees, and `Length`, `Part`,
`Map`, `Apply` and patterns read the two numbers as one; `FullForm` shows
them apart, and deeper levels (`Map[f, 2 I x + y, {2}]`) and
`ReplacePart[2 I x, 1 -> z]` see them so. Held printing compensates: a held
`Times[-1, I, x]` prints `-I*x` (Wolfram brackets the literal call as
`-(I*x)`) because in Woxi it is also the evaluated form of `-I x`.

### A negated sum among other factors is distributed

```sh
wolframscript -code '-(a + b) c'   # -((a + b)*c)
woxi eval '-(a + b) c'             # (-a - b)*c
```

Wolfram keeps `Times[-1, Plus[a, b], c]`; Woxi folds the `-1` into the sum
whenever another factor is present. The values are equal, but
`TraditionalForm` then sets `c (-a - b)` where Wolfram has `c (-(a + b))`.

### A rational multiple of a sum is ordered against a product by its own rule

`Rescale[x, {-1, 1}, {a, b}]` is `((-a + b)*x)/2 + (a + b)/2` in Woxi and
`(a + b)/2 + ((-a + b)*x)/2` in wolframscript. (Terms over a common power of a
sum, `-(a/(-a + b)) + x/(-a + b)`, follow `Order` and conform.)

### A coefficient times a sum of calls sorts before a lone call

```sh
wolframscript -code 'Cos[x] + 2 (Sin[x] + Sin[2 x])'        # Cos[x] + 2*(Sin[x] + Sin[2*x])
woxi eval 'Cos[x] + 2 (Sin[x] + Sin[2 x])'                  # 2*(Sin[x] + Sin[2*x]) + Cos[x]
wolframscript -code 'a/(a^2 + b^2) - 2 b/(a^2 + b^2)'       # a/(a^2 + b^2) - (2*b)/(a^2 + b^2)
woxi eval 'a/(a^2 + b^2) - 2 b/(a^2 + b^2)'                 # (-2*b)/(a^2 + b^2) + a/(a^2 + b^2)
```

Plus puts a multiple of a sum of calls ahead of a call, and orders two
quotients over the same denominator by their coefficient before their
numerator. `Sort` agrees with wolframscript on the stripped terms. It shows
in `ComplexExpand` (`I*(Sin[x] + Sin[2*x]) + Cos[x]`).

### A symbol sorts before `1/(E^x*(1 + E^x))` in `Plus`

```sh
wolframscript -code 'x + 1/(E^x*(1 + E^x))'        # 1/(E^x*(1 + E^x)) + x
woxi eval 'x + 1/(E^x*(1 + E^x))'                  # x + 1/(E^x*(1 + E^x))
```

Found by the differential fuzzer (2026-11-12) through `TrigToExp[x + Tan[x]]`,
which prints its `x` first. `I/(a*b) + x` and `1/((a + b)*E^x) + x` conform;
`Sort[{x, 1/(E^x*(1 + E^x))}]` diverges as well.

### `Sort` puts a symbol before a sum, and a call before its curried form

```sh
wolframscript -code 'Sort[{c, a + b}]'          # {a + b, c}
woxi eval 'Sort[{c, a + b}]'                    # {c, a + b}

wolframscript -code 'Sort[{f[x][y], f[x]}]'     # {f[x], f[x][y]}
woxi eval 'Sort[{f[x][y], f[x]}]'               # {f[x][y], f[x]}
```

Wolfram compares a sum against a symbol from the sum's last term (`b < c`)
and a curried call after the plain call with the same head. The `Plus`
comparator has both rules (`h[a + b] + h[c]`, `f[x] + f[x][y]`); the `Sort`
comparator still orders by expression class first.

### Cardano roots of a parametric cubic: term order and a shared denominator

```sh
wolframscript -code 'Solve[z^3 + a z^2 + b == 0, z][[1]]'
# {z -> (-a + (2^(1/3)*a^2)/(…)^(1/3) + (…)^(1/3)/2^(1/3))/3}
woxi eval 'Solve[z^3 + a z^2 + b == 0, z][[1]]'
# {z -> -1/3*a + (2^(1/3)*a^2)/(3*(…)^(1/3)) + (…)^(1/3)/(3*2^(1/3))}

wolframscript -code 'Solve[a z^3 + b z^2 + c z + d == 0, z][[1]]'
# {z -> -1/3*b/a - (2^(1/3)*(-b^2 + 3*a*c))/(3*a*C) + C/(3*2^(1/3)*a)}
woxi eval 'Solve[a z^3 + b z^2 + c z + d == 0, z][[1]]'
# {z -> -1/3*b/a + C/(3*2^(1/3)*a) - (2^(1/3)*(-b^2 + 3*a*c))/(3*a*C)}
```

The roots are the same (`solve_symbolic_cubic` in
`tests/interpreter_tests/algebra.rs` checks them numerically). Two things
differ. Some first roots WL writes over one denominator (`z^3 - z^2 + c`,
`2 z^3 + c z^2 + 1`, `z^3 + a z^2 + b`), and no rule for which ones has been
found yet. And the `Plus` comparator orders `p X^(-1/3)` after `X^(1/3)` when
the sum `X` mentions `p`, where WL compares the product from its last
factor (`X^(-1/3)` before `X^(1/3)`). It also orders a compound numeric factor
(`Sqrt[3]`, `2 + I`, `1 + I Sqrt[3]`) as a factor rather than as a coefficient:

```sh
wolframscript -code 'InputForm[(1 + c)^(1/3) + Sqrt[3]/(1 + c)^(1/3)]'  # Sqrt[3]/(1 + c)^(1/3) + (1 + c)^(1/3)
woxi eval 'InputForm[(1 + c)^(1/3) + Sqrt[3]/(1 + c)^(1/3)]'            # (1 + c)^(1/3) + Sqrt[3]/(1 + c)^(1/3)
wolframscript -code 'InputForm[x^2 + (1 + Sqrt[3]) x]'                  # (1 + Sqrt[3])*x + x^2
woxi eval 'InputForm[x^2 + (1 + Sqrt[3]) x]'                            # x^2 + (1 + Sqrt[3])*x
```

The discriminant is written expanded (with its integer content outside the
root) unless that makes it more than two leaves larger, a threshold fitted
to thirteen WL cubics.

### Two rational-function arguments of the same head

```sh
wolframscript -code 'ToString[Subst[f[(Sqrt[2] - 2 x)/(-1 + Sqrt[2] x - x^2)], x] + Subst[f[(Sqrt[2] + 2 x)/(-1 - Sqrt[2] x - x^2)], x], InputForm]'
# Subst[f[(Sqrt[2] + 2*x)/(-1 - Sqrt[2]*x - x^2)], x] + Subst[f[(Sqrt[2] - 2*x)/(-1 + Sqrt[2]*x - x^2)], x]
woxi eval 'ToString[Subst[f[(Sqrt[2] - 2 x)/(-1 + Sqrt[2] x - x^2)], x] + Subst[f[(Sqrt[2] + 2 x)/(-1 - Sqrt[2] x - x^2)], x], InputForm]'
# Subst[f[(Sqrt[2] - 2*x)/(-1 + Sqrt[2]*x - x^2)], x] + Subst[f[(Sqrt[2] + 2*x)/(-1 - Sqrt[2]*x - x^2)], x]
```

Wolfram decides this pair by the denominators (`-1 - Sqrt[2] x - x^2` before
`-1 + Sqrt[2] x - x^2`); Woxi's argument comparison reaches the numerators
first. Surfaces in one intermediate sum of Rubi's `Int[Sqrt[Tan[x]], x]`
step display.

### A symbolic multiple of `Infinity` cancels against itself

```sh
wolframscript -code 'a Infinity - a Infinity'   # a*-Infinity + a*Infinity
woxi eval 'a Infinity - a Infinity'             # 0
```

Woxi collects the two terms as like terms; WL leaves the sum (its two
`DirectedInfinity` products are not combined). Numeric multiples agree
(`Infinity - Infinity` is `Indeterminate` in both), though the `Infinity::indet`
message names `-Infinity + Infinity` where WL says
`ComplexInfinity + ComplexInfinity` for `ComplexInfinity - ComplexInfinity`.

### Held symbols compare by short name

```sh
wolframscript -code 'BeginPackage["Foo`"]; Int::usage = "x"; EndPackage[]; Hold[Foo`Int] === Hold[Global`Int]'  # False
woxi eval 'BeginPackage["Foo`"]; Int::usage = "x"; EndPackage[]; Hold[Foo`Int] === Hold[Global`Int]'            # True
```

`Foo`x === Global`x` is `False` in both, but inside a compound expression
Woxi's structural comparison sees the two symbols under their short name.

### Plus orders a reciprocal monomial before a power of a sum

```sh
wolframscript -code 'ToString[1/x + Sqrt[1 - x^(-2)], InputForm]'  # Sqrt[1 - x^(-2)] + x^(-1)
woxi eval 'ToString[1/x + Sqrt[1 - x^(-2)], InputForm]'            # x^(-1) + Sqrt[1 - x^(-2)]
```

Only the *reciprocal* monomial diverges — `x + Sqrt[1 - x^2]` agrees, and the
`Times` counterpart of the rule is implemented.

### A symbol against a sum with a fractional multiple of it

```sh
wolframscript -code 'Order[x, 1 + x/2]'                # -1
woxi eval 'Order[x, 1 + x/2]'                          # 1
wolframscript -code 'Order[x^2, 1 + x^2/2]'            # 1
woxi eval 'Order[x^2, 1 + x^2/2]'                      # -1
wolframscript -code 'Sort[{Pi, 95 + Pi/78}]'           # {95 + Pi/78, Pi}
woxi eval 'Sort[{Pi, 95 + Pi/78}]'                     # {Pi, 95 + Pi/78}
wolframscript -code '(95 + Pi/78)/19 - Pi'             # (95 + Pi/78)/19 - Pi
woxi eval '(95 + Pi/78)/19 - Pi'                       # -Pi + (95 + Pi/78)/19
```

Found by diff-fuzz seed 9707 (2026-11-13). Wolfram compares `x` with the
sum's last term `x/2` (so the sum goes first), and `x^2` as a power with the
sum as a base (`x` before `1 + x^2/2`). `Sort` gets the first two right and
`Order` does not; making `Order` delegate to `Sort` for a sum against a
non-sum fixes them but reorders `Times` factors elsewhere (`Pi*r^2*Sqrt[…]`),
since that comparator serves `Times` too, and `Sort` itself misplaces the
constant `Pi` against `95 + Pi/78`.

### `x^2 + (a + b) x` keeps Woxi's order

WL prints `(a + b) x + x^2`. The products-compare-from-the-last-factor rule is
implemented for `Sort` and `Order` but not for the `Plus` comparator, which is
the delicate one (it is not strictly transitive and its sort is wrapped in a
panic guard with a string-key fallback).

The same rule decides a sum over a reciprocal symbol and the factors of a
product with a sum and a call:

```sh
wolframscript -code 'e*u + (a + b)/u'          # (a + b)/u + e*u
woxi eval 'e*u + (a + b)/u'                    # e*u + (a + b)/u
wolframscript -code 'c*v + (a + b)/u'          # (a + b)/u + c*v
woxi eval 'c*v + (a + b)/u'                    # c*v + (a + b)/u
wolframscript -code 'f[z] (a + Cos[z])'        # (a + Cos[z])*f[z]
woxi eval 'f[z] (a + Cos[z])'                  # f[z]*(a + Cos[z])
```

`D[MathieuCPrime[a, q, z], z]` shows the second one: WL prints
`(-a + 2*q*Cos[2*z])*MathieuC[a, q, z]`, Woxi the factors swapped.

### A power of a function call sorts before everything

```sh
wolframscript -code 'Sort[{g[x]^2, x}]'   # {x, g[x]^2}
woxi eval 'Sort[{g[x]^2, x}]'             # {g[x]^2, x}
```

WL gives a `Power` its **base**'s place in the order, so `g[x]^2` sorts where
`g[x]` does — after `f[x]` and after every bare symbol. Woxi's `Power[g[x], 2]`
falls through to the generic "a function call sorts after atoms" rule and so
leads unconditionally. All three comparators are affected (`Sort`, `Order` and
the `Plus` one), which is why the divergence also shows up in printed sums:
`g[x]^2 + x*f[x]` is `x*f[x] + g[x]^2` in WL. A symbol base is unaffected
(`Sort[{y^2, x}]` agrees, via the string fallback).

Surfaces in `Variance[GompertzMakehamDistribution[l, x]]`, whose closed form
holds both an `E^x ExpIntegralEi[-x]^2` and an `x HypergeometricPFQ[…]` term:
WL puts the `ExpIntegralEi` one first (`E` < `H`), Woxi the other. Value
identical, display only — the unit test pins the value by substituting
parameters and rounding.

### Second derivatives of Bessel functions

`D[BesselJ[n, z], {z, 2}]` and `Derivative[0, 2][BesselJ][n, z]` use Bessel's
equation in WL (`-(BesselJ[-1 + n, z]/z) + ((n + n^2 - z^2)*BesselJ[n, z])/z^2`)
and differentiate the recurrence twice in Woxi; likewise for
`SphericalBesselJ`. `Derivative[0, 1][LegendreP]` has no closed form in Woxi.
Values identical.

### A scaled sum is ordered by its last term, not its first

WL compares a `c (p + q)` term against its neighbors using the sum's **last**
(greatest) element: `Aa[z] + (Log[w] + Log[y])/2` keeps `Aa[z]` first because
`Log[y] > Aa[z]`. Woxi does so where every element of the sum is led by a
call. A sum that mixes in symbols (`Log[y] + (b + Aa[z])/2`) still always goes
first in Woxi. Value identical, display only.

The negative-order incomplete gammas (`FunctionExpand[Gamma[0, z]]` holds such
a sum of logarithms) are regrouped around it in WL: `FunctionExpand[Gamma[-2, z]]` collects the elementary part
over the single denominator `E^z z^3` (`-((-z/2 + z^2/2)/(E^z z^3)) + …`) where
Woxi leaves the two reciprocal powers apart, and
`FunctionExpand[ExpIntegralE[2, z]]` distributes the leading `z^(n-1)` inward
(`E^(-z) - z (…)`) where Woxi keeps the product. The half-integer orders regroup
the same way once past the two WL writes bare — `Gamma[1/2, z]` and
`Gamma[3/2, z]` match exactly, `Gamma[-1/2, z]` differs only in whether the
leading `-2` is distributed. All are value-identical — the unit tests check the
`Gamma[a, z] = (Gamma[a + 1, z] - z^a E^-z)/a` recurrence and compare
numerically against `ExpIntegralE`.

### A bare symbol sorts before a scaled sum that ends in it

```sh
wolframscript -code 'ToString[x + 2 (-1 + x), InputForm]'      # 2*(-1 + x) + x
woxi eval 'ToString[x + 2 (-1 + x), InputForm]'                # x + 2*(-1 + x)
wolframscript -code 'ToString[y + 0.5 (-0.5 - x), InputForm]'  # 0.5*(-0.5 - x) + y
woxi eval 'ToString[y + 0.5 (-0.5 - x), InputForm]'            # y + 0.5*(-0.5 - x)
```

Every sign and coefficient (`2 (1 - x)`, `0.5 (-1 - x)`, `(-1/2 - x)/3`) puts
the product first in WL, while `x + 2 (y + z)` and `z + 0.5 (y + z)` keep the
symbol first in both. Same comparator as the entry above: WL keys the scaled
sum on its last term (`x` ties with `x`, and a sum then sorts before the bare
symbol, the `-1 + x < x` rule of `Sort`). Value identical, display only.

### Two numeric-base powers whose exponents differ by a factor

```sh
wolframscript -code '4^x 2^(-2 x)'   # 1
woxi eval '4^x 2^(-2 x)'             # 4^x/2^(2*x)
wolframscript -code '2. 2.^x'        # 2.^(1 + x)
woxi eval '2. 2.^x'                  # 2.*2.^x
```

Woxi multiplies numeric bases under an identical or opposite exponent
(`2^x 3^x` is `6^x`, `6^x/2^x` is `3^x`) and adds the exponents of one base,
machine reals included. WL also folds `4^x 2^(-2 x)` to 1 and `8^x 2^(-x)` to
`4^x`, yet leaves `2^(2 x) 3^x` and `4^x 3^(2 x)` alone, so the exponent-ratio
rule is not simply "pull the numeric factor into the base". A machine-real
coefficient equal to a power's base (`2. 2.^x`) is split off as the numeric
coefficient before the bases are grouped; an exact one (`2 2^x`) merges.

### Multivariate FindRoot from a start whose full Newton step overflows

A 6-equation liquid-liquid equilibrium system (`Exp` of rational
activity terms; IslandTypeLiquidLiquidEquilibriumDiagrams) started at
`{x2 -> 0.1, x1 -> 0.2, xp2 -> 0.8, xp1 -> 0.1, L -> 0.05, Lp -> 0.5}`:
wolframscript's first step is 1/80 of the Newton step (the merit at the
full step is ~10^40) and it converges to `{x2 -> 0.0629, x1 -> 0.5137, …}`.
Woxi's damped Newton halves the step to 1/64, settles in a local minimum
of the merit function (~1.16) and returns the starting point; a quadratic
and cubic Armijo search (as the single-variable form uses) and
step clipping each converge elsewhere or not at all. WL's `"LineSearch"`
step control (its curvature condition) would have to be matched.

### A complex iterator with a fractional span

```sh
wolframscript -code 'Table[k, {k, I, I + 1.5}]'   # {I, 1 + I}
woxi eval 'Table[k, {k, I, I + 1.5}]'             # Table::iterb, unevaluated
```

`Table`, `Do`, `Range` and `Product` accept a complex start only when the
span `(max - min)/step` is an exact integer (`{k, I, I + 1}` works). WL takes
the floor of any non-negative real span. `Sum` handles it.

### A machine complex number inside a symbolic sum is not bracketed

```sh
wolframscript -code 'x + 1.5 I'   # (0. + 1.5*I) + x
woxi eval 'x + 1.5 I'             # 1.5*I + x
wolframscript -code 'a + 0. I'    # (0. + 0.*I) + a
woxi eval 'a + 0. I'              # 0. + 0.*I + a
```

In WL the machine `Complex` is one atom, printed with its `0.` real part and
bracketed among the other summands. Woxi stores it as `re + im*I` terms of
the surrounding `Plus`, so there is no atom to bracket. Values agree.

### A held `1 + I` cannot be told from the complex atom

```sh
wolframscript -code 'ToString[FullForm[HoldComplete[1 + I]]]'
# HoldComplete[Plus[1, I]]
woxi eval 'ToString[FullForm[HoldComplete[1 + I]]]'
# HoldComplete[Complex[1, 1]]
wolframscript -code 'Head[Unevaluated[1 + I]]'          # Plus
woxi eval 'Head[Unevaluated[1 + I]]'                    # Complex
wolframscript -code '1 + I /. Plus[a_, b_] :> {a, b}'   # 1 + I
woxi eval '1 + I /. Plus[a_, b_] :> {a, b}'             # {1, I}
```

Woxi has no complex atom: an evaluated `1 + I` is the tree `Plus[1, I]`,
the same as the unevaluated sum. The printers therefore show every such
tree as `Complex[…]`, and patterns see into the evaluated number. Fixing
this needs an `Expr` variant for exact and machine complex numbers.

### Held nested sums: `Order`, and `Flat` matching of a nested pattern

```sh
wolframscript -code 'Order[Hold[(a + b) + c], Hold[a + b + c]]'   # -1
woxi eval 'Order[Hold[(a + b) + c], Hold[a + b + c]]'             # 0
wolframscript -code 'MatchQ[Hold[Plus[a, b, c]], Hold[Plus[Plus[x_, b], c]]]'
# False
woxi eval 'MatchQ[Hold[Plus[a, b, c]], Hold[Plus[Plus[x_, b], c]]]'
# True
```

`SameQ` keeps a held `(a + b) + c` apart from `a + b + c`, but the
canonical ordering still compares their flattened forms. A pattern with a
nested `Plus`/`Times` does not match a flat held sum in WL; that is
specific to the arithmetic heads (a user `Flat` head does match).

### A held compound expression in a compound expression loses its brackets

```sh
wolframscript -code 'ToString[Hold[(a; b); c]]'   # Hold[(a; b); c]
woxi eval 'ToString[Hold[(a; b); c]]'             # Hold[a; b; c]
```

### The accuracy of an exact integer set with `SetAccuracy` is one digit short

```sh
wolframscript -code 'SetAccuracy[3, 5]'   # 3.`5.4771212547196635
woxi eval 'SetAccuracy[3, 5]'             # 3.`5.477121254719663
```

The precision `5 + Log10[3]` is printed with 16 instead of 17 significant
digits.

### Mixed sharing/non-sharing numerators over a shared denominator

`(5 + x)/(3 + x) + b/(3 + x)^2` — WL puts the `b` term first, Woxi keeps the
sharing term first. Same for `a*x/(1 - x) + b/(1 - x)^2`. The all-sharing and
all-non-sharing cases are decoded and implemented.

`c/x^2 + x^(-1)` (a **monomial** rather than sum base) also diverges: WL puts
`c/x^2` first.

### `Together` does not hoist a numerator monomial for multi-factor denominators

```sh
wolframscript -code 'ToString[Together[x/(1-x) + x/(2-x)], InputForm]'
# -((x*(-3 + 2*x))/((-2 + x)*(-1 + x)))
woxi eval 'Together[x/(1-x) + x/(2-x)]'
# keeps the numerator expanded: (3*x - 2*x^2)/(...)
```

Related: after a cancellation Woxi returns an expanded numerator and
denominator where WL reconstructs from the surviving factors —
`Together[(x^2 (1+x))/((1-x) x)]` is `-((x (1+x))/(-1+x))` in WL. And
`Together[(x^2+x)/((x-1)(x+1))]` stays put in Woxi where WL gives `x/(-1+x)`.

### Radical quotient canonicalization

WL folds integer coefficients into radicals of rationals and combines radical
quotients where Woxi keeps them split:

```sh
wolframscript -code 'ToString[Numerator[Sqrt[11]/Sqrt[7]], InputForm]'
woxi eval 'Numerator[Sqrt[11]/Sqrt[7]]'
```

Concretely `3*Sqrt[11/3]` → `Sqrt[33]`, `Sqrt[30]/Sqrt[6]` → `Sqrt[5]`, and
`Numerator[-3 Sqrt[16]/(Sqrt[2] Sqrt[11])]` is `-6 Sqrt[2]` in WL against
Woxi's `-12`. Woxi's `Simplify` is also non-confluent here: given the
already-distributed sum, `Simplify[-6 Sqrt[399] + 6 Sqrt[2261]]` returns
`-6*(Sqrt[399] - Sqrt[2261])`, while the product form it came from is fixed.

Diff-fuzz seed 1794000670664151000 also minimized to
`Simplify[(Sqrt[15] - 1)/5]`: Woxi keeps `(-1 + Sqrt[15])/5`, while
Wolfram returns `-1/5 + Sqrt[3/5]` (verified 2026-11-06). The original
common-radical numerator case from that run now uses the same radical
extraction as a standalone sum; this rational-radical redisplay remains.

### Radicals of numeric sums that split again

WL merges square roots of positive numeric sums with other numeric
radicals into one radical. Woxi does so for products, reciprocals and
quotients (`1/(Sqrt[2] Sqrt[1 + Sqrt[5]])` is `1/Sqrt[2 (1 + Sqrt[5])]`,
`Sqrt[2] (1 + Sqrt[5])^(-1/2)` is `Sqrt[2/(1 + Sqrt[5])]` in both), but
keeps the factors apart when the radicand's terms share a square factor.

```sh
wolframscript -code 'InputForm[Sqrt[2] Sqrt[9 Cos[Pi/8]^2 + 9 Sin[Pi/8]^2]]'
woxi eval 'InputForm[Sqrt[2] Sqrt[9 Cos[Pi/8]^2 + 9 Sin[Pi/8]^2]]'
```

WL gives `Sqrt[2 (9 Cos[Pi/8]^2 + 9 Sin[Pi/8]^2)]`; Woxi leaves a product
of two radicals.

### `Sqrt[1/(2 Pi)]` and constants outside a radical

`Sqrt[1/(2 Pi)]` stays as written instead of `1/Sqrt[2 Pi]`, and a constant
sitting outside the radical does not fold in: `Pi/(2 Sqrt[2 Pi])` stays where
WL gives `Sqrt[Pi/2]/2`.

### A rational power's base is not kept primitive

Woxi normalizes `(3/11)^(2/3)` to `(9/121)^(1/3)`, where WL keeps the
primitive base and even rewrites the other direction.

### Powers of integer bases that share a prime do not merge

A coefficient is absorbed into a power of an integer base the way WL does it
(`2^x/12` → `2^(-2 + x)/3`, `6^x/4` → `2^(-2 + x)*3^x`), but two *powers*
sharing a prime are not split and merged:

```sh
wolframscript -code '6^x 2^y'      # 2^(x + y)*3^x
woxi eval '6^x 2^y'                # 2^y*6^x
wolframscript -code '2 6^x 10^y'   # 2^(1 + x + y)*3^x*5^y
woxi eval '2 6^x 10^y'             # 2^(1 + x)*3^x*10^y
wolframscript -code '6 2^x 3^x'    # 6^(1 + x)
woxi eval '6 2^x 3^x'              # 2^(1 + x)*3^(1 + x)
```

Rational bases are left out of the absorption: WL splits them into their
primes and recombines, choosing between a base and its reciprocal in a way
not yet pinned down (`4/9 (2/3)^x` → `(3/2)^(-2 - x)`, `2/3 (2/3)^x` →
`(2/3)^(1 + x)`, `3 (2/3)^x` → `2^x*3^(1 - x)`).

### `Expand` leaves rational coefficients unfolded

```sh
wolframscript -code 'ToString[Expand[(x - 1/2)(x + 1/2)], InputForm]'  # -1/4 + x^2
woxi eval 'Expand[(x - 1/2)(x + 1/2)]'                                # -1/4 - x/2 + x/2 + x^2
```

Within a term the folding is fixed; **across** terms it is not, because the
sum-level combiner keys `Rational[1,2]*x` and `Rational[-1,2]*x` differently.
Two smaller residues: `Expand[-x/3]` prints `x*-1/3` where WL gives `-1/3*x`,
and `Expand[(a-b)^2/12]`'s middle term prints `(2*a*b)/12` instead of
`(a*b)/6`.

### Trig powers are not canonicalized to reciprocal functions

Wolfram rewrites `1/Sin[x]` → `Csc[x]`, `Cos[x]/Sin[x]` → `Cot[x]` and
`Sin[x]^2/Cos[x]` → `Sin[x] Tan[x]`. Woxi ships only the self-contained
reciprocal-pair subset (`Sin[x] Csc[x]` → 1 and friends); lone reciprocals and
the cross-function rewrites stay as written.

### `Simplify` factors where wolframscript keeps an expanded quotient

`Simplify[(-2 + x + 5x^2 + 2x^3)/(-5)]` gives `(-1/5)(1+x)(2+x)(-1+2x)` in Woxi
against WL's `(2 - x - 5x^2 - 2x^3)/5`. Wolfram also factors *numerators* of
combined fractions further than Woxi does (collecting in `x` with factored
coefficients), so Woxi keeps a sum of quotients where WL prints one fraction —
`Together` alone matches exactly on the same inputs.

### `Simplify` picks a different sign or content form of a univariate quotient

The SimplifyCount candidate selection (`simplify_quotient_select`) matches
about 89% of random univariate integer quotients: 56 of 500 differ (numerator
degree ≤ 2, denominator degree 1–3, coefficients in -4..4; 2026-12-15).
`Simplify`SimplifyCount` gives a tie in 31 of them; in 16 WL's form is cheaper
and Woxi lacks that candidate; in 9 Woxi's form is cheaper but WL never
generates it. WL does not take the cheapest form either. It keeps an
already-canonical `-(x/(1 - 2*x + 3*x^2))` (cost 18) over
`x/(-1 + 2*x - 3*x^2)` (17), and `(2 - 3*x)/(3 - 3*x)` (16) over its `Apart`
(13). Its answer also depends on the input's sign form, so the candidate set
must follow WL's transformation sequence, not every sign/content variant. No
tie order (`Order`, `LeafCount`, `ByteCount`, string length) explains the
ties (diff fuzzer, seed 1797319343336058000):

```sh
wolframscript -code 'Simplify[x/(-1 + 2 x - 2 x^2 - 3 x^3)]'  # -(x/(1 - 2*x + 2*x^2 + 3*x^3)); Woxi keeps the input
wolframscript -code 'Simplify[-(x/(1 - 2 x + 3 x^2))]'        # unchanged; Woxi gives x/(-1 + 2*x - 3*x^2)
wolframscript -code 'Simplify[-2 x/(-2 + 2 x)]'               # x/(1 - x); Woxi gives -(x/(-1 + x))
wolframscript -code 'Simplify[(3 x^2)/(-1 + 3 x - 4 x^2)]'    # (-3*x^2)/(1 - 3*x + 4*x^2); Woxi keeps the input
wolframscript -code 'Simplify[(-3 + 3 x)/(2 - 4 x)]'          # (3*(-1 + x))/(2 - 4*x); Woxi keeps the input
wolframscript -code 'Simplify[(3 - 3 x)/(-2 + 4 x)]'          # unchanged; Woxi gives (-3*(-1 + x))/(-2 + 4*x)
wolframscript -code 'Simplify[-3/(4 x + 4 x^2)]'              # unchanged; Woxi gives -3/(4*(x + x^2))
```

### `Simplify`, `FullSimplify` and `TrigReduce` pick a different form

Found by the differential fuzzer (2026-11-12):

```sh
wolframscript -code 'Simplify[Tan[2 x] + x - Tan[3 x]]'   # x + Tan[2*x] - Tan[3*x]
woxi eval 'Simplify[Tan[2 x] + x - Tan[3 x]]'             # x - Sec[2*x]*Sec[3*x]*Sin[x]
wolframscript -code 'FullSimplify[1 + 5 x + 5 x^3]'       # 1 + 5*(x + x^3)
woxi eval 'FullSimplify[1 + 5 x + 5 x^3]'                 # 1 + 5*x + 5*x^3
wolframscript -code 'TrigReduce[1 + Tan[x]^2]'            # Sec[x]^2
woxi eval 'TrigReduce[1 + Tan[x]^2]'                      # 2/(1 + Cos[2*x])
```

The values are equal. `TrigReduce[Tan[x]^2]` conforms; WL keeps `Sec[…]^2`
as a factor once the sum around it reduces to it, and distributes it over
the reduced terms of a larger sum.

### `TrigExpand` of a `Tan` sum keeps a constant term apart

```sh
wolframscript -code 'TrigExpand[1 + Tan[2 x]]'
# Cos[x]^2/(Cos[x]^2 - Sin[x]^2) + (2*Cos[x]*Sin[x])/(Cos[x]^2 - Sin[x]^2) - Sin[x]^2/(Cos[x]^2 - Sin[x]^2)
woxi eval 'TrigExpand[1 + Tan[2 x]]'
# 1 + (2*Cos[x]*Sin[x])/(Cos[x]^2 - Sin[x]^2)
```

Found by the differential fuzzer (2026-11-12). WL puts the whole sum over
the common denominator and splits it by the numerator's monomials.

Decoded 2026-12-09 (diff-fuzz seed 1796823970367173000,
`TrigExpand[Tan[2 x]^3 - Cos[3 x]]`): WL's `TrigExpand` is its
`TrigReduce` followed by angle expansion, and both merge terms over a
common denominator only **within a parity class**. With `z = E^(I x)`
per angle symbol, a term's class is the parity of its degree in each
angle symbol (`Tan`, `Sec[2 x]`, `Sin[x]^2`, `a`, `x` are even;
`Sin[x]`, `Cos[3 x]`, `Sec[3 x]`, `1/(Cos[x] + Sin[x])` are odd in `x`;
`Sin[x] Sin[y]` and `Sec[x + y]` share a class, `Sin[y]` and
`Sec[x + y]` do not). So:

```sh
wolframscript -code 'TrigExpand[a + Tan[2 x]]'      # a merged over Cos[x]^2 - Sin[x]^2
wolframscript -code 'TrigExpand[Cos[3 x] + Tan[2 x]]' # Cos[x]^3 - 3*Cos[x]*Sin[x]^2 kept apart
wolframscript -code 'TrigReduce[Sin[x] + Sec[3 x]]' # (2*Sec[3*x] - Sec[3*x]*Sin[2*x] + Sec[3*x]*Sin[4*x])/2
wolframscript -code 'TrigReduce[Tan[x] + Tan[2 x]]' # Sec[x]*Sec[2*x]*Sin[3*x]
wolframscript -code 'TrigReduce[Sin[x]^2/Cos[2 x]]' # ((1 - Cos[2*x])*Sec[2*x])/2
```

`TrigReduce` writes the class's denominator as `Sec`/`Csc` factors on
each linearized numerator term; `TrigExpand[Tan[2 x]^3 - Tan[3 x]]`
then equals the angle expansion of
`-(3 Sin[x] + Sin[9 x]) Sec[2 x]^3 Sec[3 x]/4`. Woxi's `TrigReduce`
neither treats `Sec`/`Tan` as denominators when merging nor separates
the classes, and `TrigExpand` Together-merges across classes after
its reduction pass.

The parity classes do not explain every merge. `Tan[x]` (even) and
`Cos[x]` (odd) are merged, unreduced, and other sums reduce in ways that
are not decoded (diff fuzzer, 2026-12-15):

```sh
wolframscript -code 'TrigReduce[Tan[x] + Cos[x]]'    # Sec[x]*(Cos[x]^2 + Sin[x])
wolframscript -code 'TrigReduce[Tan[x] - Sin[x]]'    # -Sin[x] + Tan[x]
wolframscript -code 'TrigReduce[Sin[x]^2 + Tan[x]]'  # (1 - Cos[3*x]*Sec[x] + 4*Tan[x])/4
wolframscript -code 'TrigReduce[Cot[x] + Sin[x]]'    # (1 + Cot[x]*Csc[x])*Sin[x]
wolframscript -code 'TrigReduce[Cos[x] + Sec[x]^2]'  # (1 + Cos[x]^3)*Sec[x]^2
wolframscript -code 'TrigReduce[Tan[x + y] - Sin[2 x]^2 - Cos[x + y]]'
# (Sec[x + y]*(-Cos[x + y] + Cos[4*x]*Cos[x + y] - 2*Cos[x + y]^2 + 2*Sin[x + y]))/2
```

Woxi gives `(-1 + Cos[4*x] - 2*Cos[x + y] + 2*Tan[x + y])/2` for the last
one (diff fuzzer, 2026-12-15, seed 1797308595986968000). WL merges the
`Tan` with the other angle's terms over `Cos[x + y]`, but it does not
reduce `Cos[x + y]^2`.

Sums of `Tan`/`Cot` terms go over the product of their denominators,
written as `Sec`/`Csc` factors on each reduced numerator term; Woxi
leaves them as they are (diff fuzzer, 2026-12-15, seed 1797319017550987000):

```sh
wolframscript -code 'TrigReduce[Tan[a] + Tan[b]]'     # Sec[a]*Sec[b]*Sin[a + b]
wolframscript -code 'TrigReduce[Cot[a] + Cot[b]]'     # Csc[a]*Csc[b]*Sin[a + b]
wolframscript -code 'TrigReduce[Tan[a] + Cot[b]]'     # Cos[a - b]*Csc[b]*Sec[a]
wolframscript -code 'TrigReduce[2 Tan[a] + Tan[b]]'   # (Sec[a]*Sec[b]*Sin[a - b] + 3*Sec[a]*Sec[b]*Sin[a + b])/2
wolframscript -code 'TrigReduce[Tan[x] - Tan[2 x]]'   # -(Sec[2*x]*Tan[x])
wolframscript -code 'TrigReduce[Tan[a] + 1]'          # 1 + Tan[a] (not merged)
```

### `TrigExpand` reduction trigger and `Tan` quotients

Found while fixing #3693 (2026-12-10). Woxi runs the `TrigReduce` pass when
two or more expanded terms hold a trig factor, or when the only one mixes
angles or classes; WL agrees on 60+ probes but not on these:

```sh
wolframscript -code 'TrigExpand[y Sin[x] + Sin[x]^3]'   # y*Sin[x] + Sin[x]^3
woxi eval 'TrigExpand[y Sin[x] + Sin[x]^3]'             # (3*Sin[x])/4 + y*Sin[x] - (3*Cos[x]^2*Sin[x])/4 + Sin[x]^3/4
wolframscript -code 'TrigExpand[Tan[x] + Tan[x]^2]'     # -1/2 + Sec[x]^2/2 + Tan[x] + Tan[x]^2/2
wolframscript -code 'TrigExpand[a/(1 + Sin[2 x])]'      # a/(Cos[x]^2 + 2*Cos[x]*Sin[x] + Sin[x]^2)
woxi eval 'TrigExpand[a/(1 + Sin[2 x])]'                # a/(1 + 2*Cos[x]*Sin[x])
wolframscript -code 'Simplify[Tan[2 x] - 2 Tan[x]/(1 - Tan[x]^2)]'  # 0
woxi eval 'Simplify[Tan[2 x] - 2 Tan[x]/(1 - Tan[x]^2)]'
# (-2*Tan[x])/(1 - Tan[x]^2) + Tan[2*x]
```

`y Sin[x] + Sin[x]^5`, `y Cos[x] + Sin[x]^3` and `Sin[x] + y Sin[x]^3` do
reduce in WL. WL's `TrigExpand` of the `Tan` difference is already `0`;
Woxi's reduces `2 Tan[x]/(1 - Tan[x]^2)` term by term, so the `Simplify`
trig-expansion candidate cannot cancel it.

### `Series` leading terms and coefficient forms

```sh
wolframscript -code 'Series[Cos[y], y -> 0]'          # SeriesData[y, 0, {1}, 0, 2, 1]
woxi eval 'Series[Cos[y], y -> 0]'                    # SeriesData[y, 0, {1}, 0, 1, 1]
wolframscript -code 'Series[y^2 + Sin[y], {y, 1, 2}]' # SeriesData[y, 1, {1 + Sin[1], 2 + Cos[1], 1 - Sin[1]/2}, 0, 3, 1]
woxi eval 'Series[y^2 + Sin[y], {y, 1, 2}]'           # SeriesData[y, 1, {1 + Sin[1], 2 + Cos[1], (2 - Sin[1])/2}, 0, 3, 1]
```

The leading term of an even function carries wolframscript's knowledge that
the next power vanishes; Woxi puts the order term one power past the leading
one. The coefficient values agree. A `SeriesData` times an unevaluated
`Series[f, {q x, 0, n}]` (after `Series::ivar`) comes out as the series of
`f` in wolframscript; Woxi expands the unevaluated `Series[…]` as an unknown
function.

Expansions at a branch point or an essential singularity that still differ:

- `Series[ArcTanh[x], {x, Infinity, n}]` and `Series[ArcSinh[x], …]` stay
  unevaluated; WL has `-1/2*(Pi*Sqrt[-x^2])/x` and `Log[4*x^2]/2` as the
  constant term.
- `Series[ArcTanh[x], {x, 1, 1}]` has infinite coefficients instead of WL's
  logarithm with a `Floor[-1/2*Arg[-1 + x]/Pi]` branch correction.
- `Series[1/(1 + E^x), {x, Infinity, n}]` and `Series[Erf[x], …]` stay
  unevaluated (WL: `(1 + E^SeriesData[…])^(-1)`, `1 + SeriesData[…]/E^x^2`).
- `Series[Abs[x], {x, 0, n}]` has `Derivative[1][Abs][0]`; WL gives `Abs[x]`.
- `Series[x Cos[Sqrt[x]], {x, 0, 2}]` ends one half power earlier.
- `Series[Gamma[2 x], {x, 0, 1}]`: `(6*EulerGamma^2 + Pi^2)/6` for WL's
  `EulerGamma^2 + Pi^2/6`.

### `DSolve`: forms and open cases

Every solution below satisfies its equation; the form differs:

- Forced oscillators print the simplified particular solution (`y'' + k^2 y ==
  Sin[k x]` has `-1/2*(x*Cos[k*x])/k`), not WL's unreduced products of sines
  and cosines; `y''' + y == E^x` has `E^x/2`.
- `y'''' + 4 y == 0` and `y'''' == a^4 y` number the constants differently;
  `y''' + a^3 y == 0` has `Sqrt[-a^2]` for WL's `(-1)^(1/3)*a`.
- Integrated double roots and damped pairs (`y'''' - 2 y''' + y'' == 0`,
  `y''' + 2 y'' + 2 y' == 0`) keep each constant's function apart.
- `y' == (x - y)^2` and `(2 x + y)^2` are in `E^(2 x + 2 C[1])` and `Tan`
  rather than WL's `(1/2 + E^(2 x) C[1])^(-1)`.
- `y' == (x^2 + y^2)/(x y)`: `Sqrt[2]*x*Sqrt[C[1] + Log[x]]` for
  `x*Sqrt[C[1] + 2*Log[x]]`.
- `y'' + 3 y' + 2 y == x`: `-3/4 + x/2` for `(-3 + 2*x)/4`.

Unevaluated in Woxi: `y' == Sqrt[x + y]`, `y' == 1/(x + y)`,
`y' == Sin[x + y]`, `y' == E^(x + y)`, `y' == y/(x + y)` (all need
`ProductLog` or an `ifun` inverse), `y' == (x + y)/(x - y)` (WL returns an
implicit `Solve[…]`) and `y'' == x y'^2`.

### `Solve` with a symbolic coefficient: radical form of the roots

```sh
wolframscript -code 'Solve[{ez a ex + ez == 0, ex^2 + ez^2 == 1}, {ex, ez}]'
# {{ex -> -a^(-1), ez -> -(Sqrt[-1 + a^2]/a)}, {ex -> -a^(-1), ez -> Sqrt[-1 + a^2]/a}, {ex -> -1, ez -> 0}, {ex -> 1, ez -> 0}}
woxi eval 'Solve[{ez a ex + ez == 0, ex^2 + ez^2 == 1}, {ex, ez}]'
# {{ex -> -a^(-1), ez -> -Sqrt[1 - a^(-2)]}, {ex -> -a^(-1), ez -> Sqrt[1 - a^(-2)]}, {ex -> -1, ez -> 0}, {ex -> 1, ez -> 0}}
```

Woxi back-substitutes `ex` into `ex^2 + ez^2 == 1` and keeps the radical of
the result; wolframscript pulls the parameter out of the square root. The two
agree for `a > 0` only, and the solutions are ordered differently when the
parameter is a product (`a q`).

### `PolynomialExtendedGCD` cofactor forms

```sh
wolframscript -code 'PolynomialExtendedGCD[a x + b, c x + d, x]'
# {1, {-(c/(-(b*c) + a*d)), a/(-(b*c) + a*d)}}
woxi eval 'PolynomialExtendedGCD[a x + b, c x + d, x]'
# {1, {c/(b*c - a*d), -(a/(b*c - a*d))}}
wolframscript -code 'PolynomialExtendedGCD[2 x^5 - 2 x, (x^2 - 1)^2, x]'
# {-1 + x^2, {x/4, (-4 - 2*x^2)/4}}
woxi eval 'PolynomialExtendedGCD[2 x^5 - 2 x, (x^2 - 1)^2, x]'
# {-1 + x^2, {x/4, (-2 - x^2)/2}}
```

The values are equal. Woxi passes each cofactor through `Together` (which
agrees with wolframscript's `Together` on them); wolframscript returns the
cofactors in forms its `Together` would not produce, including the unreduced
`(-4 - 2*x^2)/4`.

### `Simplify` expands factored denominators that wolframscript keeps

```sh
wolframscript -code '{Simplify[1/(x (1 + y))], Simplify[(a + b)/(e^2 (2 + p)^2)], Simplify[1/(e (1 + p) (2 + p))]}'
# {1/(x*(1 + y)), (a + b)/(e^2*(2 + p)^2), 1/(e*(2 + 3*p + p^2))}
woxi eval '{Simplify[1/(x (1 + y))], Simplify[(a + b)/(e^2 (2 + p)^2)], Simplify[1/(e (1 + p) (2 + p))]}'
# {(x + x*y)^(-1), (a + b)/(4*e^2 + 4*e^2*p + e^2*p^2), (2*e + 3*e*p + e*p^2)^(-1)}
```

`simplify_division` works on the expanded numerator and denominator and only
restores a `(sum)^n` denominator afterwards. WL is not simply cost-minimal
here: `(x + x*y)^(-1)` has the lower `SimplifyCount` (8 against 11), yet
`Simplify[1/(x (1 + y))]` keeps the factored input. It expands only some
denominators: `1/((1 + x) (2 + y))` becomes `(2 + 2*x + y + x*y)^(-1)`, and
`x/(y (1 + y))` becomes `x/(y + y^2)`. Which candidates WL generates is not
decoded. `Together`, `Cancel`, `ExpandDenominator` and `Factor` all match on
these inputs. `DifferenceRoot` values with symbolic parameters go through
`Simplify` and inherit this gap.

### `Simplify` can be pathologically slow

`Simplify[(z+1)*(1/(z+1) + PolyGamma[0,2] + (z+1)*(PolyGamma[0,2]^2 + PolyGamma[1,2]))/(z+1)]`
takes tens of seconds where wolframscript is instant. The time is spent
re-evaluating the result tree after simplification completes, not inside
`Simplify` itself.

### Three-factor sign flip

`(-1/3)*(-2+x)*y` diverges because Woxi evaluates `BinaryOp` pairs
left-associatively and flips the inner pair, while WL sees a flat `Times`.
Needs parser-level `Times` flattening.

### `Eliminate` with inverse functions, inexact or symbolic coefficients

```wl
Eliminate[{x == Log[t], y == t^2}, t]          (* y == E^(2*x); Woxi: -x + Log[-Sqrt[y]] == 0 *)
Eliminate[{x == Cos[t], y == Cos[2 t]}, t]     (* ArcCos[y] == 2*ArcCos[x]; Woxi keeps t *)
Eliminate[{x == Cos[t] + 1, y == Sin[t]}, t]   (* -y^2 == -2*x + x^2; Woxi: 2*x - x^2 == y^2 *)
Eliminate[{x == 1.5 t, y == t}, t]             (* 0. + 1.5*y == x; Woxi: y == 0.6666666666666666*x *)
Eliminate[{x == a t + c, y == b t + d}, t]     (* same relation, opposite overall sign *)
```

The first two are wrong in Woxi: logarithms of the eliminated variable and
sines or cosines of different multiples of it get no variable of their own
in the Groebner basis. The others differ in form only.

### `Solve` with parameters: conditions over the reals, branches that never hold

```wl
Solve[y == (x - 1)^2, x, Reals]            (* each root in ConditionalExpression[…, y > 0]; Woxi: without the condition *)
Solve[(t - a)/Sqrt[1 + t^2] == 1/2, t]     (* also lists (4*a - Sqrt[3 + 4*a^2])/3 with Solve::nongen *)
Solve[{x == t + 1, y == t^2}, y, {t}, Reals]   (* y -> 1 - 2*x + x^2; Woxi: (-1 + x)^2 *)
```

The second root of the radical equation satisfies it for no sampled value of
`a`, so Woxi drops it.

### `Solve` and `Reduce` of periodic equations: form of some families

```wl
Solve[Sin[x] Cos[2 x] == 0, x]             (* four families … + 2*Pi*C[1] for the second factor; Woxi: (±Pi/2 + 2*Pi*C[1])/2 *)
Solve[Sin[a x^2 + b] == 0, x]              (* -(Sqrt[-b + 2*Pi*C[1]]/Sqrt[a]); Woxi: -(Sqrt[-(a*b) + 2*a*Pi*C[1]]/a) *)
Solve[Sin[E^x] == 0, x]                    (* two constants C[1], C[2]; Woxi: unevaluated *)
Solve[Cosh[y]^2 + Sinh[y] == 3, y]         (* in Log; Woxi: in ArcSinh *)
Solve[Sin[x] == 0 || Cos[x] == 0, x]       (* sorted over both alternatives; Woxi: one after the other *)
Solve[Sin[x]^2 == Cos[x]^2 && 0 <= x <= Pi, x]   (* x -> -2*ArcTan[1 - Sqrt[2]], …; Woxi: Pi/4, (3*Pi)/4 *)
Solve[a Sin[y] == b Cos[y], y]             (* ArcTan[a/Sqrt[a^2 + b^2], …]; Woxi: not simplified *)
Solve[Tan[y] == c, y, Reals]               (* unevaluated with Solve::nsmet; Woxi: the family *)
Solve[a Sin[y] + b == 0, y, Reals]         (* bounds solved for b by the sign of a; Woxi: -1 <= -(b/a) <= 1 *)
Solve[Sin[y] == c && y > 0, y]             (* bounds on C[1] and c; Woxi: the inequality as a condition *)
Reduce[2^x == 8, x]                        (* x == 3 + …; Woxi: x == … + Log[8]/Log[2] *)
```

### Inverse functions in `Solve` and `Reduce`

```wl
Solve[Log[z]^2 == c, z]                    (* E^(±Sqrt[c]) with conditions; Woxi: unevaluated *)
Solve[Log[x] + x == c, x]                  (* ProductLog[E^c]; Woxi: unevaluated *)
Solve[Log[z] == c && z > 0, z]             (* with the condition Element[c, Reals]; Woxi: without *)
Reduce[a Log[z] == c, z]                   (* split by the signs of Re[a] and Im[a]; Woxi: z == E^(c/a) *)
Reduce[ArcSin[z] == c, z]                  (* z == Sin[c] repeated in every case; Woxi: once, after the cases *)
Reduce[Log[z] + b == c, z]                 (* solved for Im[c]; Woxi: for Im[-b + c] *)
Solve[Erf[z] == 0.5, z]                    (* 0.47693627620446993; Woxi: 0.4769362762044699 *)
Solve[CDF[NormalDistribution[m, s], x] == p, x]   (* m - Sqrt[2]*s*InverseErfc[2*p]; Woxi: over Sqrt[2] *)
NSolve[Erf[z] == 1/2, z]                   (* also lists complex roots; Woxi: the real one *)
```

### Built-ins receive the `Unevaluated` wrapper instead of its content

```sh
wolframscript -code 'Map[Hold, Unevaluated[{1 + 1, 2}]]'   # {Hold[1 + 1], Hold[2]}
woxi eval 'Map[Hold, Unevaluated[{1 + 1, 2}]]'             # Unevaluated[Hold[{1 + 1, 2}]]
wolframscript -code 'Scan[Print, Unevaluated[{1 + 1, 2}]]' # prints 2 twice
woxi eval 'Scan[Print, Unevaluated[{1 + 1, 2}]]'           # prints {1 + 1, 2} once
```

WL strips a literal `Unevaluated` from each argument before applying a
built-in and puts it back only when the call stays unevaluated. Woxi keeps
the wrapper as part of the argument, and only a few built-ins (`Length`,
pure functions, some predicates) strip it themselves (found 2026-12-15).

### Unevaluated calls are re-evaluated wherever they are copied

```wl
n = 20; rules = Flatten[Table[{{(i-1) n + j, (i-1) n + j} -> 4.1}, {i, n}, {j, n}]];
A = SparseArray[rules, {n, n^2}];       (* posd: stays unevaluated *)
x = LinearSolve[A, N[Range[n^2]]];      (* stays unevaluated *)
Max[Abs[A . x - N[Range[n^2]]]]
```

The last line takes 0.0003 s in wolframscript and 4.8 s in Woxi, which
re-evaluates the unevaluated `SparseArray[…]` and `LinearSolve[…]` in every
element of the product (and re-emits their messages until `General::stop`).
Wolfram marks an expression as evaluated and skips it the next time. At
`n = 60` (found by the crash fuzzer, 2026-11-13) Woxi needs 22 GB. Woxi has
no evaluated mark yet.

## Numeric precision and floating point

### How many `General::ovfl` messages one overflow prints

`DivisorSigma[10^30, 2]` is `Indeterminate` in both, but wolframscript
prints `General::ovfl` once where Woxi prints it twice (once per overflowing
power), and `DivisorSigma[-10^30, 6]` prints two `General::unfl` messages
in wolframscript, three plus `General::stop` in Woxi.

### High-precision logarithms and powers are quadratic in the precision

```sh
wolframscript -code 'AbsoluteTiming[Precision[10^-15.95`100000]]'   # {0.0895, 99998.43961339409}
woxi eval 'Precision[10^-15.95`100000]'                             # 99998.43502362391 (10 s)
```

astro-float computes `ln` by a series whose cost grows with the square of the
precision (0.15 s at 10^4 digits, 10 s at 10^5), where wolframscript's grows
nearly linearly. The interpret fuzzer keeps producing such literals (a
precision tag of `395301709`), which then time out. The reported precision
differs slightly at this size too.

### A machine real divided by an exact quotient differs in the last digit

```sh
wolframscript -code 'Divide[2.9, Divide[Pi + 11/2, Pi]]'   # 1.0542754166531756
woxi eval 'Divide[2.9, Divide[Pi + 11/2, Pi]]'             # 1.0542754166531754
```

Found by the differential fuzzer (2026-11-12). The exact quotient
`(11/2 + Pi)/Pi` is numericized at machine precision as part of the
division, and the two engines round the intermediate steps differently.

### Precisions are kept in bits

```sh
wolframscript -code 'Precision[1.2`31]'                # 30.999999999999996
woxi eval 'Precision[1.2`31]'                          # 31.
wolframscript -code 'Precision[1.0000001`50 + 7.25`10]' # 10.056115947243109
woxi eval 'Precision[1.0000001`50 + 7.25`10]'          # 10.056115947243107
```

Wolfram stores a number's precision as a machine number of bits and divides
by `Log2[10]` to report it, so even a literal's precision can be one ulp
off the integer written. The precision of a derived value (sum, function
value, `SetAccuracy`) is then a last-digit or two away from what Woxi's
decimal bookkeeping gives; no ordering of the f64 operations reproduces
all of them (tried on 42 random sums, 24 match). The digits agree. The
differential fuzzer compares precision tags to 12 significant digits for
this reason.

### Precision tags of special functions at arbitrary-precision arguments

```sh
wolframscript -code 'Precision[Erf[0.5`20]]'                 # 19.018659808503536
woxi eval 'Precision[Erf[0.5`20]]'                           # 20.073569188719144
wolframscript -code 'Precision /@ ReIm[Tanh[0.5`20 + 0.5`20 I]]'  # {19.6419, 19.7932}
woxi eval 'Precision /@ ReIm[Tanh[0.5`20 + 0.5`20 I]]'            # {19.9382, 19.7932}
```

Woxi propagates an argument's error through the first derivative (the
condition number for a real argument, the Cauchy–Riemann Jacobian for a
complex one). wolframscript composes the tag from the steps of its own
algorithm, which loses about a digit for `Erf` and `Gamma` and differs for
`Tanh`, `ArcTan`, `ArcSin` and `Gamma` at complex arguments. Where the
steps are known Woxi follows them: `Tan[x + y I]` is
`(Sin[2x] + I Sinh[2y]) / (Cos[2x] + Cosh[2y])` and `Sec[z]` is
`1/Cos[z]` (likewise the other reciprocal functions), with matching tags.
`Tanh[z]` is none of `-I Tan[I z]`, `Sinh[z]/Cosh[z]`,
`(Exp[2z] - 1)/(Exp[2z] + 1)` or the `Tanh[x]`/`Tan[y]` addition formula.

### Precision of `Cos` near `π`

```sh
wolframscript -code 'Precision[Cos[SetPrecision[N[Pi, 60] + 3*^-20, 20]]]'  # 39.30673025027573
woxi eval 'Precision[Cos[SetPrecision[N[Pi, 60] + 3*^-20, 20]]]'            # 39.02572887258621
```

Woxi takes the error of an arbitrary-precision `Sin[x]`/`Cos[x]` as the
larger of the first-order `|f'(x)| δ` and the second-order `δ²/2`
(`δ = |x| 10^-p`), and, as wolframscript does, a `Sin` whose derivative is
below `δ` keeps the argument's accuracy (`Sin[N[Pi/2, 20]]` has precision
19.8). That matches wolframscript at the exact points and away from them,
but its `Cos` near `π` keeps `δ²/2` where the first-order term is larger.

### Ties of equal numbers in `Max`/`Min` over lists

```sh
wolframscript -code 'Max[{0}, {0.}]'    # 0
woxi eval 'Max[{0}, {0.}]'              # 0
wolframscript -code 'Max[{{0}, {0.}}, a]'   # Max[0., a]
woxi eval 'Max[{{0}, {0.}}, a]'             # Max[0, a]
```

Among plain arguments `Max` gives the last of equal numbers in canonical
order and `Min` the first (`Max[0, 0.]` is `0.`, `Max[1/2, 0.5]` is `1/2`),
as for an Orderless head. Elements of list arguments follow no rule Woxi
reproduces: `Max[{1, 1.}]` is `1.` and `Max[{0}, {0.}]` is `0`, so Woxi
keeps the first of the tied elements there.

### A negative arbitrary-precision base to an exact power

```sh
wolframscript -code 'Precision /@ ReIm[(-2.`20)^(1/3)]'   # {20.3266, 20.5652}
woxi eval 'Precision /@ ReIm[(-2.`20)^(1/3)]'             # {20.4771, 20.4771}
```

Woxi gives both parts the precision of the real power `2.`20^(1/3)`;
wolframscript's split is not that of `2.`20^(1/3) (-1)^(1/3)`, nor of
`Exp[Log[-2.`20]/3]` under either complex error model.

### Precision of a huge exact plus an arbitrary-precision number

```sh
wolframscript -code 'Precision[N[1/2, 30] + 2^2000]'   # 632.3610213236265
woxi eval 'Precision[N[1/2, 30] + 2^2000]'             # 632.3610213236263
```

The exact precision is `632.36102132362637…`, so Woxi's machine value is the
nearest one and wolframscript's is two ulps above it
(`N[1/2, 30] + 3^1000/7` likewise: `506.5771866753122` there,
`506.57718667531213` here, exact `506.57718667531216…`). The digits of the
sum agree. Small sums such as `N[1/2, 30] + 2^20` give the same precision.
`N[1/3, 30] + 2^2000 - 2^2000 + 1/3` is `…`30.30102999566405` there and
`…`30.30102999566398` here, which is also what both give for
`N[1/3, 30] + 1/3`: Woxi adds the terms left to right, and the last digits of
the precision depend on how wolframscript groups them.

`Floor[N[10^400, 20]]` is the exact `10^400` in Woxi; wolframscript floors the
binary value of the 20-digit number and prints
`10000000000000000000000000000000000000266443668087601…`.

### Machine Cos/Sin last-bit differences

Machine `Cos`/`Sin` call the platform libm, so their last bit depends on the
OS. glibc rounds `Cos[2.0943951023931953]` (`N[2 Pi/3]`) correctly to
`-0.4999999999999998`, while wolframscript — like Apple's libm — gives
`-0.49999999999999983`, one ulp away (the exact cosine is
`-0.4999999999999998010…`). Combinatorica's `CircularEmbedding` coordinates
(`CompleteGraph[3]`, …) show it on Linux. Matching Wolfram everywhere would
need its own trigonometric kernel.

`N[ArcTanh[Sin[1]] - Log[Sec[1] + Tan[1]]]` is `2.220446049250313*^-16` in
wolframscript and `0.` on Linux, where glibc gives both machine values as
`1.2261911708835171`.

The uncertainty of `Around[CauchyDistribution[0, 1]]` is
`1.8373372014715832` in wolframscript and `1.837337201471583` on Linux.

`Sin[4.]` is another case: glibc gives the correctly rounded
`-0.7568024953079282`, wolframscript `-0.7568024953079283`. It carries into
`N[Integrate[t Sin[t] E^(-I t), {t, 0, 2}]]`, which is
`0.23222149851831492 - 1.5851067002619157*I` in wolframscript and
`0.23222149851831494 - …` in Woxi on Linux. That last digit is not
`N`'s rounding: evaluating exact expressions with guard digits and rounding
once breaks many other matches (`N[1/Sqrt[2]]` is `0.7071067811865475`
in wolframscript, not the correctly rounded `…476`), so wolframscript's `N`
uses machine arithmetic too.

### Machine `InverseErf` last-bit differences

```sh
wolframscript -code 'InverseErf[-0.7]'   # -0.732869077959217
woxi eval 'InverseErf[-0.7]'             # -0.7328690779592167
```

Woxi's machine `InverseErf` polishes its root with a residual taken at
extended precision, so it is correctly rounded (the exact value is
`-0.73286907795921678487…`). wolframscript's is often one ulp away:
`InverseErf[0.3]` is `0.27246271472675443` there and `0.2724627147267543`
(correct) here, likewise at `0.9`, `0.99` and `-0.5`.

### Machine `Erfi` last-bit differences

```sh
wolframscript -code 'InputForm[Erfi[3.]]'   # 1629.994622601567
woxi eval 'InputForm[Erfi[3.]]'             # 1629.9946226015657
```

Woxi rounds machine `Erfi` (and `Erf` on the imaginary axis) from a
128-bit evaluation, so it is correctly rounded. wolframscript's is not:
across `Range[0.05, 4., 0.05]` it differs from the correctly rounded value
in about nine cases of ten, by an ulp or two (`Erfi[0.1]` is
`0.11321517416959982` there, `0.1132151741695998` here), and no plain
series or Kummer-function summation in double precision reproduces it.

### Machine `Binomial` of a real with an integer k

Woxi computes `Binomial[x, k]` for a machine real `x` and an integer
`k >= 0` as the falling factorial over `k!`, so `Binomial[-2.5, 3]` is
`-6.5625`, the exact value. wolframscript goes through its own Gamma or
log-Gamma kernel and gives `-6.562499999999997`; likewise
`Binomial[7.5, 2]` is `24.375000000000036` there, while
`Binomial[2.5, 3]` is exactly `0.3125`. Neither a plain Gamma ratio nor
the exponential of log-Gamma differences (computed with libm) reproduces
all of these, so the kernel is not identified.

### Machine ArcTanh differs from high-precision rounding

Seed `1794077442250731000` (2026-11-07) found `ArcTanh[-0.7]`:
Woxi returns `-0.8673005276940531`, while Wolfram's machine result is
`-0.8673005276940532`. Evaluating
`N[ArcTanh[SetPrecision[-0.7,80]],60]` gives
`-0.86730052769405310735082903360028...`, agreeing with Woxi's rounding.
`SetPrecision` preserves the exact binary machine input for this comparison.
The remaining mismatch is the numerical backend's last-bit choice.

### `SpherePoints` differs in the last bit, and small `n` is missing

`SpherePoints[n]` lays the points on the golden spiral Wolfram uses (the same
z values exactly, longitude `k` times the golden angle), but the x and y
coordinates come out up to two ulps away from Wolfram's — its trigonometric
evaluation rounds differently. The `n` Wolfram takes from a table of optimal
arrangements (2–12, 14, 16, 18, 20, 22, 24, 30, 32, 40, 55, 60) are not
implemented and stay unevaluated.

### `NMinimize` ignores `WorkingPrecision`

`NMinimize[Total[EuclideanDistance[{a, b, c}, #] & /@ pts], {a, b, c},
WorkingPrecision -> 30]` gives 30-digit numbers in wolframscript; Woxi
answers with machine numbers (located to about 8 digits).

### `NMinimize` lands exactly on an active inequality bound

```sh
wolframscript -code 'NMinValue[{x^2, x > 1}, x]'
# 1.000000013282579
woxi eval 'NMinValue[{x^2, x > 1}, x]'
# 1.
```

wolframscript's interior-point method stops just inside the bound
(`x -> 1.0000000066412895`); Woxi's minimizer reaches the bound itself.

### `NMinimize::nnum` probes a different point

```sh
wolframscript -code 'NMinimize[(x-1)^2 + y^2 + a, {x, y}]'
# NMinimize::nnum: The function value 0.520265 + a is not a number at {x, y} = {0.918621, 0.716689}.
# (three times, then General::stop)
woxi eval 'NMinimize[(x-1)^2 + y^2 + a, {x, y}]'
# NMinimize::nnum: The function value 0.5 + a is not a number at {x, y} = {0.5, 0.5}.
```

wolframscript reports the first point of its seeded random search (the same
point for every objective), three times; Woxi probes the center `0.5` once.
Both leave the call unevaluated.

### Arbitrary-precision complex numbers print every working digit

`N`, `SetPrecision` and `SetAccuracy` of a complex value share the error
evenly between the parts, as wolframscript does (`N[1 + 2 I, 20]` is
`1.`19.801 + 2.`20.102 I`), and show its digit count. The last digit of a
tag can differ by one unit (`N[Sin[1 + 2 I], 20]`: WL `20.080079603948683`,
Woxi `20.08007960394868`), and so can the last shown digit of a value,
where wolframscript's working value is not correctly rounded.
`N` of a sum with a complex value spreads the error unevenly in
wolframscript (`N[3 + Sin[1 + I], 20]` is `…`20.0289 + …`19.3153 I`),
by a rule not reproduced: Woxi shares it evenly over the whole sum
(`…`20.1458 + …`19.3153 I`).
(Arithmetic on numbers that already are arbitrary-precision complex
tracks each part's error as WL does, except for exact rational exponents
other than `k + 1/2`: `(N[1,20] + N[2,20] I)^(1/3)` stays flat where WL
has `20.5973…`, `20.1848…`.) The imaginary part of `Log` of a negative
arbitrary-precision real has wolframscript's tag (`Log[-2.5`20]`:
`36.75…`), but its digits past about the 47th are wolframscript's own
rounding of Pi (`…058151208`, not a correct rounding of `…0582097494`).
`SetPrecision` of an arbitrary-precision number to a higher precision
shows Woxi's decimal digits padded, where wolframscript shows its binary
value's further digits. Woxi keeps an arbitrary-precision number as decimal
digits, so a value rounded on the way can show in the last digit where
wolframscript's binary value rounds away: `(0.75`10 y)/(0.75`10 y)` is
`1.00000000000000000000000000000000000001`9.699` (the stored reciprocal
of `0.75`10 y`), wolframscript `1.`9.699`.

An arbitrary-precision complex argument (`f[N[3,20] + N[4,25] I]`) gets
wolframscript's per-part tags for `Exp`, `Sin`, `Cos`, `Sinh`, `Cosh`
(first-order error through the Cauchy–Riemann Jacobian: with `f' = a + b I`
the real part is off by `|a| e_x + |b| e_y`, the imaginary part by
`|b| e_x + |a| e_y`) and `Log` (`|f'| √(e_x² + e_y²) / √2` on each part),
and so does `(-a)^y` with an inexact `y` (`Exp[y Log[-a]]`). The other
analytic functions (`Tan`, `Sec`, the inverse functions, `Gamma`, `Zeta`,
`Erf`, …) compose their tags from wolframscript's internal steps, which
neither rule reproduces (the Jacobian is off by up to 1.6 digits for
them), and Woxi still evaluates them to machine numbers. Neither rule holds where a part of the result
is zero within its error: `Exp[N[1,20] + N[Pi/2,20] I]` and
`(-2.`20)^0.5`20` tag the nonzero part `19.5899…` and `19.6166…` in WL
(the error of the zero part's derivative counted at the full `|f|`), Woxi
`20.` and `20.0723…`. Real functions behave alike and inconsistently with
each other there (`Sin[N[Pi/2, 20]]` resets to the input's accuracy,
`Cos[N[2 Pi, 20]]` gets a second-order `38.70…`). The last digit shown can
differ by one because wolframscript's arbitrary-precision `Exp` is not
correctly rounded (`Exp[N[1,20] + N[2,20] I]` shows `…471062` where the
value is `…4710628868`).

For a real arbitrary-precision argument Woxi tags `Gamma`, `LogGamma`
and `Erf` with the first-order condition number (`x PolyGamma[x]` for
`Gamma`). wolframscript's error comes from its algorithm instead: a few
percent above `x PolyGamma[x]` for most `x`, exactly 1 at `x = 1` and
`x = 2`, and 0.5 at `x = 3/2`; for `Erf` well below its precision:

```sh
wolframscript -code 'Precision[Gamma[3.7`20]]'  # 19.361734738869348 (Woxi 19.364670284573755)
wolframscript -code 'Precision[Gamma[1.5`20]]'  # 20.30102999566398  (Woxi 21.26173518727999)
wolframscript -code 'Precision[Erf[0.5`20]]'    # 19.0187…           (Woxi 20.0736…)
wolframscript -code 'Precision[Erf[2.`50]]'     # 48.61…             (Woxi 51.38…)
```

An exact term in an arbitrary-precision sum is numericized at the least
accuracy of the other numbers plus `$MachinePrecision + Log10[2]`, which
reproduces wolframscript's tag where the exact term is alone in a real part
(`Pi + 1.`30 I`: `46.7527…`), plus `Log10[Abs[z]]` for an exact complex
term `z` (also one that shows no `I`, like `ArcSin[2]`), plus `Log10[2]/2`
more when `z` is purely imaginary, whose zero real part then gets that
accuracy (`Sqrt[2] I + 1.`20 I` is `0``36.406… + 2.414…`20.38 I`). That
matches wolframscript where the other numbers have precision 20, but from
precision 21 on it tags a purely imaginary term `Log10[8/5]/2` lower for
some values and not others:

```sh
wolframscript -code 'Precision[Im[Sqrt[2] I + 2.`30]]'  # 46.1535597745… (Woxi 46.2556197658…)
wolframscript -code 'Precision[Im[Sqrt[2] I + 3.`25]]'  # 41.0795285067… (same in Woxi)
```

### Inexact `Solve` of `b^x == v` with negative `v` is 1 ULP off

```sh
wolframscript -code 'InputForm[Solve[2^x == -3., x]]'  # {{x -> 1.584962500721156 + 4.532360141827194*I}}
woxi eval 'InputForm[Solve[2^x == -3., x]]'            # {{x -> 1.5849625007211563 + 4.532360141827194*I}}
```

Woxi inverts through `Log[b, v]`, which matches wolframscript for positive
`v` (`Solve[2^(x - 2) == 15., x]`) and for `Log[2, -3.]` itself. Inside
`Solve`, wolframscript rounds the real part of a negative `v` differently
(`Log[3.]/Log[2.]`), but not consistently: `Solve[3^x == -15., x]` differs
in the last digit of the imaginary part instead. The same applies to the
complex roots of `Solve[2^b + 4^b == 6., b]`.

### `GaussianMatrix` differs in the last digits

```sh
wolframscript -code 'InputForm[GaussianMatrix[{{2}, 1}]]'  # {0.05088223571170066, 0.21183832321622456, 0.47455888214414965, …}
woxi eval 'InputForm[GaussianMatrix[{{2}, 1}]]'            # {0.05088223571170065, 0.2118383232162245, 0.4745588821441496, …}
```

Woxi builds the kernel from machine `BesselI` values; wolframscript's
round differently, and neither is the correctly rounded kernel
(`0.050882235711700655`). The derivative matrices (`GaussianMatrix[r, {n1,
n2}]`) follow the same construction and differ by up to about 1e-15
relative, 1e-14 at radius 50.

### `` NIntegrate`GaussRuleData `` differs in the last digits

Woxi finds the Gauss–Legendre nodes by Newton iteration in machine
arithmetic; wolframscript's own computation rounds differently from 3 points
on (`5/18` is `0.2777777777777776` there, `0.27777777777777635` in Woxi).
Only `MachinePrecision` is implemented — a numeric precision leaves the call
unevaluated — and the 1-point rule gives the weight `1.` where wolframscript
divides by zero (`{{0.5}, {ComplexInfinity}, {}}`).

### `FindMinimum`/`FindMaximum` with two starting values stop at a different last digit

```sh
wolframscript -code 'FindMaximum[Sin[x], {x, 1, 2}]'   # {1., {x -> 1.5707963267114806}}
woxi eval 'FindMaximum[Sin[x], {x, 1, 2}]'             # {1., {x -> 1.5707963267948966}}
```

`{x, x0, x1}` makes Wolfram use a derivative-free method that stops at its
own tolerance. Woxi runs its Newton search from `x0` and lands on the
extremum to machine precision. The extremum is the same; the digits past
about 1e-10 are not.

### `Erf`, `Erfc` and `Erfi` of complex machine numbers differ in the last digits

```sh
wolframscript -code 'Erf[1. + 0.5 I]'   # 0.9507097283189574 + 0.18797346722338326*I
woxi eval 'Erf[1. + 0.5 I]'             # 0.9507097283189571 + 0.18797346722338332*I
```

Woxi sums the Maclaurin series for |Re z| < 2 and uses the Erfc continued
fraction beyond that. Both are correct to about 1e-13 relative, but not
correctly rounded the way Wolfram's arbitrary-precision kernel is.

### `NSolve` lists the solutions of some polynomial systems in a different order

**Partly reproduced.** Wolfram's order comes from its internal
polynomial-system solver (Gröbner elimination plus eigenvalues). For **two**
real solutions whose canonically last unknown `v` differs, Woxi reproduces it
from the companion matrix `{{0, -c}, {1, -b}}` of the monic quadratic
`v^2 + b v + c`, as the standard 2×2 real Schur step lists its eigenvalues:
the nonzero root first when `c == 0`, else the larger root first when the
roots sum to zero or less and the smaller first when they sum to more. This
fits both wolframscript samples (`NSolve[x == 0.47 ss + 0.13 && y == 0.85 ss
+ 0.99 && (-0.039 + x)^2 + (-1.015 + y)^2 == 0.034, {x, y, ss}]` lists the
smaller `y` first, `NSolve[x == 1 + ss && y == 2 ss && x^2 + y^2 == 3., {x,
y, ss}]` the larger) and a Demonstration whose two circles through the origin
need the other intersection first. The `c == 0` case is inferred from that
Demonstration and has **not been verified** with wolframscript.

This sum rule is applied only to systems with an eliminated third unknown,
where the wolframscript samples come from. A two-unknown system whose
solutions both lie off the origin keeps the general order below, because the
stored snapshots of a Demonstration whose line meets a circle at two points
left of the origin (`NSolve[y == -0.5 x && (x + 2.)^2 + y^2 == 1., {x, y}]`
takes `[[1]]` as `{x -> -2., y -> 1.}`) contradict the sum rule there. Which
of the two describes Wolfram's solver for two unknowns is **not verified**
with wolframscript.

Systems with more solutions, or whose solutions share the last unknown's
value, list them by the first unknown's value, the one farther from zero
first (positive first on a tie). That is the order of a 2x2 eigenvalue block
(LAPACK's `dlanv2` puts the root on the side of the roots' sum first), and it
matches the larger-first intersections of earlier Demonstrations. It is not
always Wolfram's order. Code that picks a solution by position (`… [[2]]`)
can see a different root there.

One case is handled: when equations pin every unknown but one to an exact
number (`circle && y == 0` for `{x, y}`), Woxi lists the solutions ascending
by the free unknown, like the roots of one polynomial. A pin to a machine
real (`y == -0.809`) keeps the descending order of a general system. This rule is inferred from
the stored outputs of a Demonstration (three snapshots, each listing the
left intersection of a circle with the x axis first). It has **not been
verified** with wolframscript.

A further hint, also **not verified** with wolframscript: a Demonstration
takes `NSolve[D[f[x], x] == 0, x][[1, 1, 2]]` for a rational `f = 6 (x - 1)
(x - 2) … (x - 5)/x^6` as its maximum, and its stored snapshot shows the
largest root (≈ 18.77, rounded to 19) where Woxi lists the smallest
(≈ 1.13) first. The snapshot may predate the current kernel, so the order
was left ascending.

### `NSolve` of a univariate radical equation with an irrational constant

```sh
wolframscript -code 'y /. NSolve[y^2 + 1/Sqrt[2] == 1/Sqrt[1 + y^2], y]'
# {0.45186150472996484, -0.4518615047299654}
woxi eval 'y /. NSolve[y^2 + 1/Sqrt[2] == 1/Sqrt[1 + y^2], y]'
# {-0.4518615047299651, 0.4518615047299651}
```

**Not reproducible** from the output alone. With a rational constant
(`y^2 + 1/2 == 1/Sqrt[1 + y^2]`) both engines list the roots ascending and
agree to the last digit; the irrational constant sends wolframscript down a
numeric path whose roots are not symmetric in their last digits and come
positive first.

### `NSolve` of an ill-conditioned exact polynomial is accurate in Woxi

```sh
wolframscript -code 'Max[x /. NSolve[Expand[Product[x - k, {k, 1, 16}]] == 0, x]]'
# 16.000000064447235
woxi eval 'Max[x /. NSolve[Expand[Product[x - k, {k, 1, 16}]] == 0, x]]'
# 16.
```

wolframscript solves an exact univariate polynomial in machine arithmetic,
which loses up to half the digits of a Wilkinson-type polynomial's roots
(`10.001339216032882` for the root 10 of `Product[x - k, {k, 1, 20}]`).
Woxi factors such a polynomial exactly when it can, and otherwise refines
inaccurate machine roots in arbitrary precision, so its roots agree with
wolframscript's `NSolve[…, x, 30]` rounded to machine precision rather than
with its machine-precision `NSolve`. The two agree whenever the machine
roots are accurate.

### `NSolve` of a polynomial with a parameter

```sh
wolframscript -code 'NSolve[a y^6 + Sqrt[2] y^4 - 1 == 0, y]'
# six solutions in closed form through the cubic formula in y^2
woxi eval 'NSolve[a y^6 + Sqrt[2] y^4 - 1 == 0, y]'
# NSolve[-1 + Sqrt[2]*y^4 + a*y^6 == 0, y]
```

Woxi solves only polynomials whose coefficients are all numbers
numerically; wolframscript also solves a symbolic-coefficient polynomial
by radicals and numericizes the constants in them.

### `Rationalize[x, 0]` and `ContinuedFraction[x]` of a machine real stop one convergent off

```sh
wolframscript -code 'Rationalize[0.64894397210534, 0]'   # 204604909/315289020
woxi eval 'Rationalize[0.64894397210534, 0]'             # 25217905/38859911
wolframscript -code 'ContinuedFraction[Sqrt[2.]]'        # {1, 2, … (20 twos)}
woxi eval 'ContinuedFraction[Sqrt[2.]]'                  # {1, 2, … (19 twos)}
```

**Not reproducible** from the output alone. WL's results are always
continued-fraction convergents of the double's exact binary value, but
neither function stops by a fixed error bound. No symmetric interval
(relative or in ulps) and no float-equality test fits all the samples.
Woxi accepts the first convergent within `0.65 $MachineEpsilon |x|`.
That matched 41 of 42 random reals sampled across magnitudes.
`ContinuedFraction` usually equals the `Rationalize` list with its last term
dropped, which Woxi always returns. On the same sample it matched 35 of 42. In the misses WL's list is one term
longer or shorter (`Sqrt[2.]`), or is the full `Rationalize` list
(`469.4554167169332`).

### Inexact zero loses WL's accuracy tracking

```sh
wolframscript -code 'ToString[PascalBinomial[6.0, -2], InputForm]'  # 0``15.954589770191005
woxi eval 'PascalBinomial[6.0, -2]'                                 # 0.
```

`Binomial[6.0, -2]` has the same reference value but drifts further — Woxi
returns an exact `0` there, losing the inexactness too. WL returns an
arbitrary-precision zero whose *accuracy* is `$MachinePrecision` — not a
machine `0.`, whose accuracy is 323.6. Reproducing it needs precision/accuracy
tracking through the Gamma-ratio path starting from a machine-real argument.

### Machine floats overflow where wolframscript promotes to arbitrary precision

Overflow of `Exp[x.]`, `Sinh[x.]`, `Cosh[x.]`, `a.^b`, products, quotients
and sums of machine reals is promoted to an arbitrary-precision number (up
to a decimal exponent of 6*10^8), and underflow of `Exp`, `Power`, products
and quotients keeps the machine value with `General::munfl`. `N` evaluates
an expression whose machine value left the range part by part, as
wolframscript does (`N[Exp[750]/(Exp[750] + Exp[747])]` is
`0.952574…` with precision 12.78). What still differs:

```sh
wolframscript -code 'Exp[750.]'    # 5.258494541454804166807735549286840061`13.079528506799305*^325
woxi eval 'Exp[750.]'              # 5.25849454145480416680773554928684006`13.079528506799303*^325
wolframscript -code 'Cosh[750.]'   # 2.62924727072740208340386777464342003`13.07952850679927*^325
woxi eval 'Cosh[750.]'             # 2.62924727072740208340386777464342003`13.079528506799303*^325
wolframscript -code 'Gamma[200.]'  # 3.9432893368236124876884369`13.021136058032472*^372
woxi eval 'Gamma[200.]'            # ComplexInfinity
```

- The precision of a promoted `Exp[x.]` is `$MachinePrecision - Log10[x]`.
  wolframscript's last digit differs by an ulp or two for some `x` (710,
  750, 1000) and matches for others (5000, 30000, 10^9); no closed form of
  the machine precision constants reproduces all of them. Its guard digits
  differ too: Woxi's `Exp[750.]` is correctly rounded (`…8400603…`),
  wolframscript's ends in `…840061`, and the ratio above ends in `…79861`
  against wolframscript's `…79867`.
- The message of an underflowing product names the two factors whose
  left-folded product first underflowed; with a symbolic factor
  (`1.*^-300*1.*^-30 x`) wolframscript names them in the other order.
- `N[Exp[-800]/(Exp[-800] + 2 Exp[-801])]` is `Indeterminate` in both, but
  wolframscript issues the `General::munfl` and `Power::infy` messages in a
  different order, with a second `Power::infy` for `0.^-1.`.
- `Gamma`, `Factorial` and the other special functions still return
  `Infinity`/`ComplexInfinity` past the machine range, where wolframscript
  gives a number.

The arbitrary-precision type has a 32-bit binary exponent, so numbers end
near 10^646456993 where wolframscript's `$MaxNumber` is near
10^1355718576299609. Past a decimal exponent of 6*10^8 a machine result is
`Infinity` (`Exp[2.*^9]`) and an arbitrary-precision one is
`Overflow[]`/`Underflow[]` with `General::ovfl`/`General::unfl`
(`Exp[10.`30^10]`, `10^-1100329811.`30`), where wolframscript still shows a
number.

### Last digit of the accuracy of a cancelled arbitrary-precision sum

```sh
wolframscript -code 'x = 1.5`20*^50000; x - x'   # 0``-49980.47712125473
woxi eval 'x = 1.5`20*^50000; x - x'             # 0``-49980.47712125472
```

Woxi computes `-Log10` of the error correctly rounded. wolframscript's value
matches `(Log2[m] + e) Log10[2]` of the binary mantissa and exponent for this
case, but that formula misses its accuracy of `1.5`20 - 1.5`20` by one unit
in the last place too, so the rule is not known.

### Last digits of the accuracy of a zero of precision 0

`N[x, 0]` (and `N[x, p]` for `p` below `$MinPrecision`) leaves of each number
a zero whose accuracy is `-Log10[Abs[x]]`. Woxi computes it correctly
rounded. wolframscript's differs in the last places for a transcendental
value, and for an exact one inside a larger expression, and so does the
accuracy of a product with such a zero:

```sh
wolframscript -code 'InputForm[N[Pi, 0]]'            # 0``-0.49714987269413446
woxi eval 'InputForm[N[Pi, 0]]'                      # 0``-0.49714987269413385
wolframscript -code 'InputForm[N[x^2 + 3 x, 0]]'     # 0``-0.4771212547196619*x + x^2
woxi eval 'InputForm[N[x^2 + 3 x, 0]]'               # 0``-0.47712125471966244*x + x^2
wolframscript -code 'InputForm[0``1 * 3.`20]'        # 0``0.5228787452803381
woxi eval 'InputForm[0``1 * 3.`20]'                  # 0``0.5228787452803376
```

A lone exact number agrees (`N[1/3, 0]` is `0``0.47712125471966244` on both
sides). wolframscript also shows `0``-0.5` read back as
`0``-0.500000000000001`.

### High-multiplicity roots of a machine-coefficient polynomial

A root of multiplicity `m` of a polynomial with machine coefficients is only
determined to about `$MachineEpsilon^(1/m)`. wolframscript's `Solve` reports
such a root `m` times up to `m = 5`. From `m = 6` on it returns the copies
scattered by rounding: `Solve[Expand[(z - 3.7)^9 (z^2 + 1)] == 0, z]` gives
nine real roots between 3.5737 and 3.8321, with `I` listed before `-I` for
odd `m`. For `(x - 1.1)^m (x - 1.2)` the copies are already scattered at
`m = 4`, and at `m = 7` all eight roots come out near 1.1125. The scatter
depends on wolframscript's own eigenvalue rounding, so it cannot be
reproduced. Woxi merges the copies into the `m`-fold root for every `m`.
Expressions that only depend on the coefficients, such as the power sums of
the roots, agree.

### `Factor` of a machine-coefficient polynomial

The structure and the leading coefficient's last-place noise match
(`Factor[2. x^2 + 3. x + 1.]` is `2.0000000000000004*(0.5 + 1.*x)*(1. +
1.*x)` on both sides), but two parts are not reproduced:

- The roots themselves: Woxi polishes each to (nearly) the correctly
  rounded value, wolframscript's come from its own eigenvalue routine and are
  sometimes one unit in the last place off, which shows in the linear
  factors' constants and the quadratics' coefficients
  (`Factor[3. x^5 - 3.]` has `1.6180339887498951*x` against Woxi's
  `1.618033988749895*x`).
- The content of a multivariate polynomial. With no common monomial,
  wolframscript only divides out the lexicographically leading coefficient,
  as Woxi does (`Factor[x y + 1.]` is `1.*(1. + 1.*x*y)`). With one it pulls
  out *some* of it, by a rule not yet decoded: `x y + 2. y` gives
  `1.*(2. + 1.*x)*y`, but `x y^2 + 2. y^3` is left as `1.*(1.*x*y^2 +
  2.*y^3)` and `x^2 y + 2. x y` gives `1.*x*(2.*y + 1.*x*y)`. Woxi leaves such
  polynomials to its exact path (`2.*y + x*y`).

wolframscript's `Solve` and `InverseFunction` also give their machine-number
solutions in this factored form: `Solve[0.375 - x/2 == z, x]` is
`{{x -> -2.*(-0.375 + 1.*z)}}`, `InverseFunction[(0.375 - #/2) &][z]` is
`-2.*(-0.375 + 1.*z)`. Woxi returns the expanded `0.75 - 2*z`.

### Precision tags of inexact `Solve` roots

`Solve[(x^2 - 1.)/(x - 1) == 2 x^2, x]` is `{{x -> -0.5`15.954589770191003},
{x -> 1.`15.954589770191003}}` in wolframscript (machine-precision numbers
written as arbitrary-precision ones) and `{{x -> -0.5}, {x -> 1.}}` in Woxi.
The roots and their count agree.

### `Overflow[]` is not absorbing, and its head is not `Real`

Woxi returns `Overflow[]`/`Underflow[]` for a power past `$MaxNumber`, but the
object itself is inert rather than WL's absorbing one:

```sh
wolframscript -code 'ToString[Overflow[] + 1, InputForm]'   # Overflow[]
woxi eval 'ToString[Overflow[] + 1, InputForm]'             # 1 + Overflow[]

wolframscript -code 'Head[Overflow[]]'                      # Real
woxi eval 'Head[Overflow[]]'                                # Overflow
```

Between `10^5` and the `$MaxNumber` boundary Woxi also keeps a rational power
symbolic (`2^(10^10/3)` stays `2^(10000000000/3)`) where WL materializes the
extracted integer factor.

### Positive and Sign underflow on a rational below the double range

```sh
wolframscript -code 'Positive[10^-400]'   # True
woxi eval 'Positive[10^-400]'             # False

wolframscript -code 'Sign[10^-400]'       # 1
woxi eval 'Sign[10^-400]'                 # 0
```

`Power` and the comparison operators compare such values exactly, but
`Positive`, `Negative` and `Sign` still route through `f64`, where the value
underflows to `0.0`.

### Arithmetic on an accuracy zero `0``a` loses the accuracy form

`Log[N[1, 20]]` is `0``20.` in both engines, but further arithmetic on such a
zero diverges: Woxi gives `0.`20.` for `0``20 * 2` and `0``20 / Log[10]`
(wolframscript: `0``19.69897000433602` and `0``20.36221568869946`),
and `1.`20.` for `0``20 + 1` (wolframscript: `1.0000000000000000000`20.`). So `Log[10, N[1, 20]]` prints `0.`20.`
instead of `0``20.36221568869946`.

### Precision and accuracy differ in the last bit

`1.5``20` stores its precision as `20 + log10(1.5)`. Woxi computes that with
`f64::log10` and gets `20.17609125905568`; wolframscript gets
`20.176091259055685`. Visible whenever the precision tag is printed.
`Accuracy[1.5]` differs in the last ULP for the same reason.

Decoded 2026-12-15: wolframscript keeps precision in **bits** and converts
for display. `(20 log2(10) + log2(1.5)) log10(2)` is `20.176091259055685`,
and `(30 log2(10) - log2(2.5)) log10(2)` is wolframscript's
`Accuracy[2.5``20 * 0``30]` = `29.60205999132796` (Woxi:
`29.602059991327963`). Woxi's decimal precision arithmetic differs in
the last bit in many places:

```sh
wolframscript -code 'Precision[1.`30 + 2.`20]'      # 20.176091259033974 (Woxi 20.176091259033967)
wolframscript -code 'Precision[Log[3.`30]]'         # 30.040844452568923 (Woxi 30.04084445256892)
wolframscript -code 'Precision[1.5`30 + 2.25`30]'   # 29.999999999999996 (Woxi 30.)
wolframscript -code 'Precision[2.`30^3.5`30]'       # 29.22723724389237 (Woxi 29.227237243892375)
```

A fix stores precision in bits throughout. The formulas themselves match:
`x^y` with an arbitrary-precision exponent has relative error
`|y| 10^-p + |Log[x]| |y| 10^-q`.

### Logarithms to a base of a negative arbitrary-precision real

`Log[b, z]`, `Log2` and `Log10` of a negative arbitrary-precision `z`
give the right value and real part, but the imaginary part's precision
is `Im[Log[z]]`'s, while wolframscript's is lower and differs between
the three forms:

```sh
wolframscript -code 'Precision[Im[Log10[-2.`10]]]'       # 26.37905303123522 (Woxi 26.75276963854912)
wolframscript -code 'Precision[Im[Log[-2.`10]/Log[10]]]' # 26.45686973419462 (Woxi 26.75276963854912)
wolframscript -code 'Precision[Im[Log2[-0.5`30]]]'       # 46.00985919478407 (Woxi 46.75276963854912)
```

The quotient of the same imaginary number alone by `Log[10]` keeps
26.7528 in both, so wolframscript divides the complex logarithm by a
`Log[b]` numericized at some precision of the whole complex value. The
model is not decoded. The real parts of these quotients also show
Woxi's decimal rounding (`Log2[0.5`30]` is `-1.000…0002`, wolframscript
`-1.`).

### A symbolic constant raised to a BigFloat exponent stays symbolic

`Pi^0.5`20`` stays `Pi^0.5`20.`, so `N[Gamma[1/2], 20]` comes out malformed and
`N[Gamma[3/2], 20]` gives `0.5`20.*Pi^0.5`20.`. Routing it through
`N[base, p]` produces numbers but with a **different precision tag**
(`20.30` against WL's `20.46`, which accounts for the base magnitude) and a
last mantissa digit off by one — an arbitrary-precision rounding problem rather
than a dispatch one.

### `N[I]` stays exact

`N[I]` is `I` in Woxi and `0. + 1.*I` in wolframscript, so `N[Gamma[I]]` and
`N[LogGamma[I]]` echo instead of numericizing. Fixing it needs
`scalar * (0. + c*I)` to fold first, and that non-fold is deliberate: a pure
imaginary product is left as the `c*I` monomial so it still merges inside an
enclosing `Plus`. Both changes were tried and reverted.

`BesselJ`/`PolyGamma` at complex numeric arguments are separately unimplemented.

### An inexact number does not numericize a complex-valued term

`Plus`/`Times` with a machine number numericize a `NumericQ` term only when it
is real-valued (`Zeta[3] + 0.`); a complex-valued one stays symbolic:

```sh
wolframscript -code 'ZetaZero[1] + 1.'     # 1.5 + 14.134725141734695*I
woxi eval 'ZetaZero[1] + 1.'               # 1. + ZetaZero[1]
wolframscript -code 'Zeta[1/2 + I] + 1.'   # 1.1439364270771886 - 0.7220997435316738*I
woxi eval 'Zeta[1/2 + I] + 1.'             # 1. + Zeta[1/2 + I]
```

The fallback in `try_eval_to_f64` only produces an `f64`.

### `ZetaZero` machine values and precision

`N[ZetaZero[k], p]` returns the machine value; WL computes `p` digits.
Woxi's machine values are the correctly rounded doubles, which WL's are not
everywhere — **not reproducible**: `N[ZetaZero[6709]]` is `7005.062866174921`
in Woxi and `7005.062866174927` in WL, whose own 25-digit value is
`7005.06286617492058…`, and `Im[ZetaZero[1]] - 14.` is off in WL's last digits
compared to `Im[N[ZetaZero[1]]] - 14.`.

### `Complex[Real, Real]` has the wrong head

```sh
wolframscript -code 'Head[Complex[0., 0.]]'   # Complex
woxi eval 'Head[Complex[0., 0.]]'             # Plus
```

Woxi has no dedicated `Complex` expression variant, so a real-real complex is
rewritten to `Plus[Real, Times[Real, I]]` during evaluation. The printed string
matches; the head does not.

Code that has to tell a complex with a zero imaginary part from a real must
therefore go by "extracts as complex but not as a real" rather than by the
head — see `reject_non_real_base` in `math_ast/elementary.rs`. Such a value
also renders with an explicit `*` where WL's messages use a space:

```sh
wolframscript -code 'CubeRoot[2. + 0. I]'   # …The parameter 2. + 0. I should be…
woxi eval 'CubeRoot[2. + 0. I]'             # …The parameter 2. + 0.*I should be…
```

### `Binomial[n, real]` carries Gamma-error noise

`Binomial[10, 3.]` is `119.99999999999987` in Woxi and `120.` in WL;
`Binomial[100, 3.]` is `161699.999999994` against `161700.0000000032`. WL's
exactness is **unpredictable** — it depends on the magnitudes of the Gamma
arguments, not of the result, so `Binomial[26, 13.]` is f64-exact there and
`Binomial[27, 13.]` is not. Returning the exact BigInt fixes the small cases
and introduces new divergences wherever WL is itself inexact.
**Not reproducible.**

### `Variance` and friends differ in the last ULP

`Variance[{1., 2., 3.}]` is `1.` in Woxi and `1.0000000000000002` in WL, whose
accumulation matches none of the textbook formulas (`Σ(x-m)²/(n-1)`,
`(Σx² − n m²)/(n-1)`, `(n Σx² − (Σx)²)/(n(n-1))`, mean-of-squared-deviations
scaled, or Welford; also not compensated or exactly rounded — a 40-sample
battery found every candidate off by up to 3 ULPs). Affects `Variance`,
`Correlation`, `Kurtosis`, `Cumulant`, `Variance` of an `Audio`, and the
machine bandwidth and `Variance` of a `KernelMixtureDistribution` of machine
data (built on the sample standard deviation). **Not reproducible.**

`PageRankCentrality[CycleGraph[4]]` is `{0.25000000000000006, …}` against WL's
clean `{0.25, …}` — power-iteration noise in the same class.

The other way round on a directed graph with a cycle: Woxi solves the linear
system exactly, while wolframscript stops its own iteration early.
`PageRankCentrality[Graph[{1 -> 2, 2 -> 3, 3 -> 1, 3 -> 4}]]` is
`{0.21376215024616993, …}` in WL and the exact `{0.2137621540762902, …}` in
Woxi. Power iteration from the uniform vector converges to the exact values
without passing through WL's, so its method is not reproduced.

### FresnelF and FresnelG lose accuracy through composition

Woxi composes them from `FresnelS`/`FresnelC`; wolframscript uses dedicated
rational approximations. Real outputs differ in the last 1–2 digits for small
`|x|`, and the cancellation as `S, C → 1/2` degrades relative accuracy to
~1e-13 by `x = 10`. **Not reproducible** without WL's coefficients.

### Machine Bessel, Airy and Struve values are not correctly rounded in WL

Woxi rounds machine `BesselJ`, `BesselY`, `BesselI`, `BesselK`, `StruveH`,
`StruveL` and the four Airy functions from a 64-bit evaluation, so they are
correctly rounded (checked against 20-digit values of the exact double
arguments). wolframscript's agree on most probes but not all, and drift
further for large arguments: `BesselJ[0, 100.]` is `…223327` against the
correctly rounded `…223122`, `BesselJ[1, 3.8]` `…731658` against `…7317`,
`BesselY[0, 2.4]` `…7439` against `…7438`, `AiryAi[20.]` `…6705310*^-27`
against `…6705404*^-27` and `AiryAiPrime[-1.]` is off by 4e-14. Anything
built on them inherits the difference — `N[BesselJZero[1, 1]]` is `…5125`
(the root is `3.83170597020751231…`) against WL's `…512`, and
`GaussianFilter`'s kernel and `PDF[VonMisesDistribution[2, 3], 2.5]` differ
in the last digit. **Not reproducible.**

### Machine special-function values differ in the last digits

Woxi's machine `LogGamma` is msun's `lgamma` (accurate to an ulp); it matches
wolframscript on most arguments but not all — `LogGamma[1.5]` is `…4522` (the
correctly rounded value) against WL's `…4526`, `LogGamma[10.3]` `…355` against
`…359`, `LogGamma[4.0]` `…055` (`Log[6.]`, correctly rounded) against `…0552`.
The same 1–3 ULP class: `InverseErf[0.5]` (`…699` vs `…6993`, Woxi correctly rounded; likewise `InverseErf[1 - 2.^-46]` `…844` vs `…8445`, `InverseErf[0.7]` `…167` vs `…17`).
**Not reproducible** without WL's own approximations.

Diff-fuzz seed 1794016680256839000 (2026-11-07) confirms the same class
for `InverseErf[-0.2]`: Woxi's `-0.1791434546212917` agrees with the
rounded high-precision value of the exact binary input, while Wolfram's
machine result is `-0.17914345462129166`.
Seed 1794033740867996000 also found `InverseErf[-0.9]`: Woxi returns
`-1.1630871536766743`, Wolfram's machine evaluation returns
`-1.163087153676674`, and Wolfram's
`N[InverseErf[SetPrecision[-0.9,70]]]` agrees with Woxi.

Seed 1794021370602620000 (2026-11-07) found `LogGamma[0.8]`: Woxi
returns `0.15205967839983756`, Wolfram returns `0.15205967839983753`,
and `N[N[LogGamma[SetPrecision[0.8,70]],60]]` agrees with Woxi.

### Machine arithmetic-geometric means near the largest double

Machine `ArithmeticGeometricMean` was decoded on 2026-11-12 (305 random
pairs, all identical): wolframscript iterates `(a + b)/2`, `Sqrt[a b]` in
plain double precision until the two meet or stop changing — which is why
`ArithmeticGeometricMean[1.8,1.2]` is `1.4848082617417828`, an ulp above the
correctly rounded value, and why `ArithmeticGeometricMean[1.*^-200,2.*^-200]`
underflows to `0.`. A product that overflows is redone on power-of-two
scaled arguments. Woxi does the same. What still differs: when `a + b`
itself overflows (`ArithmeticGeometricMean[1.7*^308, 1.*^308]`)
wolframscript leaves machine arithmetic and returns an arbitrary-precision
real (`1.32681987170197985785387862205807354459`16.078…*^308`), while Woxi
returns the machine value.

Seed 1794045270718263000 finds `LogIntegral[3.]`: Woxi's `2.1635885946671918`
agrees with the rounded 80-digit reference, while Wolfram's direct
machine result is `2.163588594667192`.

### Machine cosine integrals differ from high-precision rounding

The same seed found `CosIntegral[5.8]`. After replacing the cancellation-prone
machine series with the guarded complex exponential-integral core, Woxi
returns `-0.09944066468937861`, matching the high-precision result rounded
to a machine real. Wolfram's machine approximation is `-0.09944066468937793`.
The large-argument asymptotic stopping rule and negative-real branch were
also corrected; this remaining difference is in the oracle approximation.

### Machine exponential integrals are not correctly rounded in WL

Woxi rounds machine `ExpIntegralE`, `ExpIntegralEi`, `LogIntegral`,
`Gamma[a, z]` and `Gamma[x]` from a 64-bit evaluation, so they are correctly
rounded (checked against 40-digit values of the exact double arguments). WL's
`Gamma[x]` is correctly rounded too and the two agree, but its exponential
integrals are not: `LogIntegral[0.3]` is `…8946` against the correctly rounded
`…894`, `ExpIntegralE[2, 0.2]` `…031` against `…032`,
`ExpIntegralE[1, 0.7]` `…0923` against `…092`, `ExpIntegralEi[3.]` `…414`
against `…416`, `ExpIntegralE[3, 10.]` is off by 1.6e-14 and
`ExpIntegralEi[300.]` by 2e-14. Next to li's root WL loses whole digits:
`LogIntegral[1.4513692348]` is `-2.2383719991068265*^-10` in WL and
`-2.2383724226744812*^-10` (correct) in Woxi. **Not reproducible.**

Diff-fuzz seed 1794008323899532000 reproduced this class on 2026-11-06:
`LogIntegral[1.2]` is `-0.9337872926672578` in Woxi versus
`-0.933787292667258` in Wolfram. Wolfram's own
`N[N[LogIntegral[SetPrecision[1.2,70]],60]]` agrees with Woxi.
Seed 1794009243473726000 also found `LogIntegral[5.]`: Woxi returns
`3.634588310032652`, Wolfram returns `3.634588310032651`, and Wolfram's
`N[N[LogIntegral[5],60]]` agrees with Woxi.
Seed 1794019526553002000 found `ExpIntegralE[1,4.9]`: Woxi returns
`0.0012914833627059846`, Wolfram returns `0.0012914833627059848`, and
`N[N[ExpIntegralE[1,SetPrecision[4.9,70]],60]]` agrees with Woxi.
Seed 1794035699370760000 found `ExpIntegralE[4,5.7]`: Woxi returns
`0.00035851619983733805`, Wolfram returns `0.0003585161998373378`,
and `N[ExpIntegralE[4,SetPrecision[5.7,70]]]` agrees with Woxi.
The minimized `ExpIntegralE[1,5.7]` similarly gives
`0.0005085464802750315` in Woxi versus `0.0005085464802750316`
in Wolfram; the higher-precision reference agrees with Woxi.

The guard digits WL prints past the precision of `N[LogIntegral[3/10], 30]`,
`N[ExpIntegralE[2, 2/10], 30]` and `N[Gamma[0, 2/10], 30]` differ from
Woxi's from about the 35th digit; Woxi's are the true ones (they agree with
WL's own 60-digit values). For a complex result such as
`N[ExpIntegralE[1, -2], 20]` WL tags each part with its own precision
(`20.077…`, `19.879…`), Woxi with the requested one.

The same holds for the constants (diff fuzzer, 2026-12-10): `InputForm[N[E,
16]]` is `2.71828182845904523531974789074538989553`16.` in WL against the
true `…536028747135266249776` in Woxi, and WL's guard digits even depend on
the route: `N[Pi, 16]` ends in `…950419732`, `N[Pi, 16] + 0` in `…950288582`.
Only digits past the stated precision differ.

### Machine `PolyGamma` and Hurwitz `Zeta` values are not correctly rounded in WL

Woxi rounds machine `PolyGamma` and `Zeta[s, a]`/`HurwitzZeta` from an
arbitrary-precision evaluation, so they are correctly rounded (checked with
mpmath at 30 digits). wolframscript agrees on most arguments but not all:
`PolyGamma[-7.7]` is `…6933` against WL's `…7003`, `PolyGamma[2, 0.3]`
`…72604` against `…72617`, `Zeta[3, -2.5]` `…413456` against `…41346` and the
real part of `HurwitzZeta[0.5, -0.5]` `…216304` against `…21629`. Next to the
root of ψ WL loses digits: `PolyGamma[1.46]` is `-0.0015805619870834522`
(mpmath: `-0.00158056198708345210…`) against WL's `…0833398`. At a negative
`s` the drift reaches the third digit: `Zeta[-5.817415911509695,
0.1295065568974257]` is `-0.0033395080665649794` in Woxi and mpmath and
`-0.0033354818170026833` in WL. **Not reproducible.** The last-digit cases
are compared with a tolerance by the unit-test conformance check
(`NEAR_MATCH`); the negative-`s` one is skipped.

### `PolyGamma` of a fractional order is unimplemented

```sh
wolframscript -code 'PolyGamma[0.5, 1.9]'   # 0.7474244588681002
woxi eval 'PolyGamma[0.5, 1.9]'             # PolyGamma[0.5, 1.9]
```

WL continues ψ⁽ⁿ⁾ to non-integer orders by fractional calculus; neither
Espinosa–Moll's `e^(-γs) ∂s[e^(γs) ζ(s+1, z)/Γ(-s)]` (0.8274… here) nor
`Γ(ν+1) ζ(ν+1, z)` reproduces its values, so Woxi leaves the call unevaluated.

### Trig equations whose roots wolframscript leaves as ArcTan forms

```sh
wolframscript -code 'Solve[Sin[t] == Sin[t + 2 Pi/5], t]'
# {{t -> ConditionalExpression[ArcTan[Sqrt[2*(3 + Sqrt[5])]/(3*Sqrt[5 + 2*Sqrt[5]]
#   - Sqrt[5*(5 + 2*Sqrt[5])])] + 2*Pi*C[1], …]}, {t -> … -Pi - ArcTan[…] …}}
woxi eval 'Solve[Sin[t] == Sin[t + 2 Pi/5], t]'
# {{t -> ConditionalExpression[(-7*Pi)/10 + 2*Pi*C[1], …]},
#  {t -> ConditionalExpression[(3*Pi)/10 + 2*Pi*C[1], …]}}
```

The ArcTan expressions are 3π/10 and -7π/10; Woxi solves `Sin[A] == Sin[B]`
through `A == B + 2πk || A == π - B + 2πk` and gets the multiples of π
directly. `Reduce` over a bounded interval differs the same way.

### Reduce keeps a common equation inside each branch

```sh
wolframscript -code 'Reduce[z == Sin[t] && Sin[t] == 1/2 && 0 <= t < 2 Pi && z > 0, {z, t}, Reals]'
# z == 1/2 && (t == Pi/6 || t == (5*Pi)/6)
woxi eval 'Reduce[z == Sin[t] && Sin[t] == 1/2 && 0 <= t < 2 Pi && z > 0, {z, t}, Reals]'
# (z == 1/2 && t == Pi/6) || (z == 1/2 && t == (5*Pi)/6)
```

When to factor a shared equation out of the disjunction is not decoded:
`Reduce[{x == 2, y^2 == x + 2}, {x, y}]` factors (`x == 2 && (y == -2 ||
y == 2)`), but `Reduce[{x^2 == 1, y == 1}, {x, y}]` distributes and puts `y`
first (`(y == 1 && x == -1) || (y == 1 && x == 1)`), and Woxi does the
opposite in both.

### Rational antiderivatives: factor grouping and logarithm orientation

```sh
wolframscript -code 'Integrate[1/(x (x^2 - 4)), x]'
# -1/4*Log[x] + Log[4 - x^2]/8
woxi eval 'Integrate[1/(x (x^2 - 4)), x]'
# Log[2 - x]/8 - Log[x]/4 + Log[2 + x]/8
wolframscript -code 'Integrate[1/((x - 1) (x^2 - 2)), x]'
# (-(Sqrt[2]*ArcTanh[x/Sqrt[2]]) - 2*Log[-1 + x] + Log[2 - x^2])/2
woxi eval 'Integrate[1/((x - 1) (x^2 - 2)), x]'
# -(ArcTanh[x/Sqrt[2]]/Sqrt[2]) - Log[1 - x] + Log[2 - x^2]/2
wolframscript -code 'Integrate[1/((2 x + 1) (x^2 - 2)), x]'
# (Sqrt[2]*ArcTanh[x/Sqrt[2]] - 4*Log[1 + 2*x] + 2*Log[8 - 4*x^2])/14
wolframscript -code 'Integrate[3/(-4 x - 2 x^3), x]'
# -3*(Log[x]/4 - Log[2 + x^2]/8)            Woxi: 3*(-1/4*Log[x] + …)
wolframscript -code 'Integrate[3/(2 x + 2 x^3), x]'
# (3*(Log[x] - Log[1 + x^2]/2))/2           Woxi: 3*(Log[x]/2 - …)
```

WL keeps a quadratic factor whose roots share a residue unsplit
(`Log[4 - x^2]`, `Log[1 - x^2]`), sometimes returns the whole antiderivative
over a common denominator, and pulls a denominator's content out of the
integrand by a rule not decoded (`3/(2 x + 2 x^3)` but not
`3/(4 x + 2 x^3)`). The orientation of a lone `f'/f` logarithm is not
decoded either: `(2 x - 1)/(x^2 - x - 1)` gives `Log[1 + x - x^2]` but
`(2 x + 1)/(x^2 + x - 3)` gives `Log[-3 + x + x^2]`.

### Antiderivatives that differ in form or stay unevaluated

Correct, but written differently:

```sh
wolframscript -code 'Integrate[1/(E^x + 1), x]'
# -2*ArcTanh[1 + 2*E^x]
woxi eval 'Integrate[1/(E^x + 1), x]'
# x - Log[1 + E^x]
wolframscript -code 'Integrate[1/(1 + Tan[x]), x]'
# (-1/4 - I/4)*Log[I - Tan[x]] - (1/4 - I/4)*Log[I + Tan[x]] + Log[1 + Tan[x]]/2
woxi eval 'Integrate[1/(1 + Tan[x]), x]'
# x/2 + Log[Cos[x]]/2 + Log[1 + Tan[x]]/2
wolframscript -code 'Integrate[Sqrt[x] E^Sqrt[x], x]'
# 2*Gamma[3, -Sqrt[x]]
woxi eval 'Integrate[Sqrt[x] E^Sqrt[x], x]'
# 2*E^Sqrt[x]*(2 - 2*Sqrt[x] + x)
wolframscript -code 'Integrate[1/(x^3 - x), x]'
# -Log[x] + Log[1 - x^2]/2
woxi eval 'Integrate[1/(x^3 - x), x]'
# Log[1 - x]/2 - Log[x] + Log[1 + x]/2
```

`1/Sqrt[x^2 + x]`, `1/Sqrt[x - x^2]` and their roots come out as one
`ArcTanh` or `ArcTan` of `Sqrt[x + x^2]/x` instead of split roots.

Unevaluated in Woxi: `ArcSec[x]`, `ArcCsc[x]`,
`x ArcCosh[x]`, `ArcTan[x]/x`, `ArcTan[x]^2`, `Sqrt[Sin[x]]`,
`1/Sqrt[1 - x^4]`, `Sqrt[1 + x^3]`, `Sqrt[1 + Sin[x]]`, `AiryAi[x]`, and the
definite `Cos[x]/(1 + x^2)` over the line, `Log[x]/(1 + x^2)` and
`Log[1 + x^2]/(1 + x^2)` over the half-line.

### A definite integral up to a symbol carries no condition

```sh
wolframscript -code 'Integrate[2 (1 + 3 x)^(-1/2), {x, 0, t}]'
# ConditionalExpression[(4*(-1 + Sqrt[1 + 3*t]))/3, Re[t] > 0 || …]
woxi eval 'Integrate[2 (1 + 3 x)^(-1/2), {x, 0, t}]'
# -4/3 + (4*Sqrt[1 + 3*t])/3
```

Woxi returns `F[t] - F[0]` unconditionally and does not collect it.

### A divergent integral of `Abs[u]` is sometimes `Infinity`

```sh
wolframscript -code 'Integrate[1/Abs[x], {x, -1, 1}]'      # Infinity
wolframscript -code 'Integrate[Abs[x]^(-2), {x, -1, 1}]'   # Integrate::idiv, unevaluated
woxi eval 'Integrate[1/Abs[x], {x, -1, 1}]'                # Integrate::idiv, unevaluated
```

Woxi splits the range where the argument of `Abs` changes sign and leaves
the integral unevaluated when a piece diverges. wolframscript returns
`Infinity` for some positive divergent integrands (`Abs[x]^(-1)`,
`Abs[x]^(-3/2)`, `1/Abs[x - 1]`, `Abs[x] + 1` over the reals) but not for
others (`Abs[x]^(-2)`, `Abs[x]^(-2) - 1`, `x^2 Abs[x]` over the reals), and
the rule that tells them apart is not decoded.

### The content sign of a sum mixing radicals and symbols

```sh
wolframscript -code 'FactorTerms[2 Sqrt[3] - 4 Sqrt[2] x]'   # 2*(Sqrt[3] - 2*Sqrt[2]*x)
woxi eval 'FactorTerms[2 Sqrt[3] - 4 Sqrt[2] x]'             # -2*(-Sqrt[3] + 2*Sqrt[2]*x)
```

The content takes the sign of a leading term. Woxi ranks numeric radicals
ahead of symbols and among themselves over a coprime basis of their
radicands, which matches wolframscript on numeric sums and on
`FactorTerms[-2 Sqrt[2] + 4 x]`, but here wolframscript lets `Sqrt[3]` lead
`Sqrt[2] x`, although `Sqrt[2]` leads `Sqrt[3]` in `2 Sqrt[2] - 4 Sqrt[3]`.

### `x*(a*x)^n` orders its factors the other way round

```sh
wolframscript -code '{x (a x)^n, Sort[{(a x)^n, x}]}'   # {x*(a*x)^n, {x, (a*x)^n}}
woxi eval '{x (a x)^n, Sort[{(a x)^n, x}]}'             # {(a*x)^n*x, {(a*x)^n, x}}
```

A power of a product compares by its base, and `x` precedes `a*x` (the
last-factor rule), but `canonical_cmp` and `sort_symbolic_factors` put the
power first; `Order[x, (a x)^n]` is right. So `Integrate[(a x)^n, x]` prints
`((a*x)^n*x)/(1 + n)` where WL prints `(x*(a*x)^n)/(1 + n)`.

### RegionCentroid of a region difference

`RegionCentroid[RegionDifference[outer, hole]]` is worked out exactly only
when the hole lies inside `outer`. wolframscript also handles a hole that
sticks out (`Disk[{2, 2}, 1]` at a corner of `Rectangle[{0, 0}, {2, 2}]` gives
`{(2*(26 - 3*Pi))/(3*(16 - Pi)), …}`), where Woxi stays unevaluated; and for
an inexact disk it integrates over a discretized disk, so
`Disk[{0.38, 0.38}, 0.55]` gives `-0.11783686539341964` against the exact
`-0.11841487309694458`.

### HighlightImage returns the image at its own size

```sh
wolframscript -code 'ImageDimensions[HighlightImage[ConstantImage[Black, {200, 100}], {Red, Point[{5, 5}]}]]'
# {400, 200}
woxi eval 'ImageDimensions[HighlightImage[ConstantImage[Black, {200, 100}], {Red, Point[{5, 5}]}]]'
# {200, 100}
```

`HighlightImage` returns a `Graphics` (the image as an inset with the
marks over it) in both. Measuring it rasterizes that picture: wolframscript
does so through the front end at the display's scale (twice the pixels on a
Retina Mac) and with a minimum height (`{20, 10}` becomes `{40, 33}`), Woxi
at the image's own size. **Not reproducible** across machines.

A mask image as the mark (`HighlightImage[img, mask]`) is drawn into the
pixels and returned as an `Image`. wolframscript outlines the mask instead,
as a `GraphicsComplex` holding a `FilledCurve`. Its contour order has not
been decoded.

### Radicals of the reciprocal of a negative numeric sum

`Sqrt[1/(-1 - Sqrt[2])]` gives `I/Sqrt[1 + Sqrt[2]]` in both. The other
forms do not match yet:

```sh
wolframscript -code '{1/(-1 - Sqrt[2]), (1/(-1 - Sqrt[2]))^(1/3), Sqrt[2/(-1 - Sqrt[2])]}'
# {-(1 + Sqrt[2])^(-1), (-(1 + Sqrt[2])^(-1))^(1/3), I*Sqrt[2/(1 + Sqrt[2])]}
woxi eval '{1/(-1 - Sqrt[2]), (1/(-1 - Sqrt[2]))^(1/3), Sqrt[2/(-1 - Sqrt[2])]}'
# {(-1 - Sqrt[2])^(-1), ((-1 - Sqrt[2])^(-1))^(1/3), (I*Sqrt[2])/Sqrt[1 + Sqrt[2]]}
```

wolframscript takes the sign out of the reciprocal of a numeric sum whose
leading term is negative, and keeps a rational factor under the root. A
symbolic sum keeps its sign (`(-1 - x)^(-1)` stays). Woxi keeps the sign
inside the numeric sum and splits the rational factor off.

### Exact generalized eigenvectors are scaled differently

```sh
wolframscript -code 'Eigenvectors[{{{2, 0}, {0, 1}}, {{2, 1}, {1, 1}}}]'
# {{-1, Sqrt[2]}, {1, Sqrt[2]}}
woxi eval 'Eigenvectors[{{{2, 0}, {0, 1}}, {{2, 1}, {1, 1}}}]'
# {{-(1/Sqrt[2]), 1}, {1/Sqrt[2], 1}}
```

Woxi takes the eigenvectors of a pencil `{a, b}` from `Inverse[b] . a`, which
scales them so their last component is 1. The kernel's exact generalized
eigenvectors clear that radical denominator; the rule behind its scaling is not
known yet. Eigenvalues and machine eigenvectors agree.

### Machine eigenvectors have other signs

```sh
wolframscript -code 'Eigenvectors[{{2., 1.}, {1., 2.}}]'   # {{0.707…, 0.707…}, {-0.707…, 0.707…}}
woxi eval 'Eigenvectors[{{2., 1.}, {1., 2.}}]'             # {{-0.707…, -0.707…}, {-0.707…, 0.707…}}
```

An eigenvector's sign is LAPACK's choice in wolframscript and follows no
normalization of its components that Woxi could copy (`{{-1., 0.}, {0.,
-1.}}` for `{{4., 0.}, {0., 1.}}`, `{{0., 1.}, {-1., 0.}}` for `{{2., 0.},
{0., 3.}}`). Anything built on them inherits it, e.g. the directions of
`MultivariateStatistics`EllipsoidQuantile`. **Not reproducible.**

### Machine `Inverse` differs in the last bits

```sh
wolframscript -code 'Inverse[{{1., 2}, {3, 4}}]'
# {{-1.9999999999999996, 0.9999999999999998}, {1.4999999999999998, -0.4999999999999999}}
woxi eval 'Inverse[{{1., 2}, {3, 4}}]'
# {{-1.9999999999999998, 1.}, {1.4999999999999998, -0.49999999999999994}}
```

Woxi solves `L U x = P e_k` column by column. A port of LAPACK's
`dgetri` (invert `U`, then solve `X L = U^-1`, then undo the column
interchanges) reproduces this 2×2 matrix and
`{{0.3, 1.7, 2.2}, {4.1, 0.5, 6.9}, {7.3, 8.8, 1.1}}` bit for bit. It
does not reproduce `{{1., 2, 3}, {4, 5, 6}, {7, 8, 10}}`,
`{{0.1, 0.2}, {0.3, 0.7}}` (WL `{{70., -20.000000000000004}, {-30.,
10.000000000000002}}`) or larger matrices. Variants did not help either:
reciprocal pivot scaling, row-wise `dgemv`, or `dgetrs` against the
identity. Negative machine `MatrixPower`s inherit the difference.

### Equations in a radical and its reciprocal

```sh
wolframscript -code 'Solve[Sqrt[x] + 1/Sqrt[x] == 3, x]'
# {{x -> (7 - 3*Sqrt[5])/2}, {x -> (7 + 3*Sqrt[5])/2}}
woxi eval 'Solve[Sqrt[x] + 1/Sqrt[x] == 3, x]'
# {{x -> Root[-1 + 18*#1 - 79*#1^2 + 18*#1^3 - #1^4 & , 2, 0]}, …}
```

Woxi does not substitute `u = Sqrt[x]` (or `u = (2 + y)^(1/3)`), so `Solve`
answers with `Root` objects or stays unevaluated, and `NSolve` falls back to
a numeric search that lands a few ULPs off (`159.83316151184493` for
`79 + 33 Sqrt[6]`, correctly `159.83316151184488`). wolframscript's
`NSolve` also lists such roots in the reverse of `Solve`'s order.

### `Sort` puts a sum before a lone monomial of a call

```sh
wolframscript -code 'Sort[{Pi + 2 Pi C[1], 2 Pi C[1], -Pi/3 + 2 Pi C[1]}]'
# {2*Pi*C[1], -1/3*Pi + 2*Pi*C[1], Pi + 2*Pi*C[1]}
woxi eval 'Sort[{Pi + 2 Pi C[1], 2 Pi C[1], -Pi/3 + 2 Pi C[1]}]'
# {-1/3*Pi + 2*Pi*C[1], Pi + 2*Pi*C[1], 2*Pi*C[1]}
```

`canonical_cmp`'s class rule for sums (decoded on polynomials in `x`) sorts
these sums before the monomial; `Order[2 Pi C[1], Pi + 2 Pi C[1]]` is `1`
in both. Solve's trig families sort with their own key for this reason.

### Piecewise integrals with parametric bounds under assumptions

```sh
wolframscript -code 'Integrate[Piecewise[{{1, 0 <= u <= 1}}, 0], {u, 0, w}, Assumptions -> w > 0]'
# Piecewise[{{1, w > 1}}, w]
woxi eval 'Integrate[Piecewise[{{1, 0 <= u <= 1}}, 0], {u, 0, w}, Assumptions -> w > 0]'
# Piecewise[{{1, w > 1}, {w, Inequality[0, Less, w, LessEqual, 1]}}, 0]
```

The values agree for every `w > 0`, but WL folds the last piece into the
default using the assumption. Which bound binds at a tie (a numeric lower
bound, else the first; the last upper bound, with the integration limits
counted after the condition) and the order of the pieces (the `Sort` order
of their values) are fitted to wolframscript's results for intervals
linear in one parameter. Nonlinear bounds (`u <= v^(1/3) - 1`) give
`Root` objects in WL and radicals in Woxi.

### Indefinite piecewise integrals at symbolic breakpoints

```sh
wolframscript -code 'Integrate[Piecewise[{{1, x > a}}, 0], x]'  # Piecewise[{{x, a - x < 0}}, 0]
woxi eval 'Integrate[Piecewise[{{1, x > a}}, 0], x]'            # Piecewise[{{x, x > a}}, 0]
```

With numeric breakpoints Woxi gives wolframscript's continuous
antiderivative (`Piecewise[{{0, x <= 0}}, x]` for `x > 0`). At a symbolic
breakpoint WL cannot order the pieces and integrates each one on its own,
rewriting the condition as `a - x < 0`; Woxi keeps the condition as
written.

### Isolated powers of a linear expression

```sh
wolframscript -code 'Solve[(1 + y)^2 == c, y]'   # {{y -> -1 - Sqrt[c]}, {y -> -1 + Sqrt[c]}}
woxi eval 'Solve[(1 + y)^2 == c, y]'             # {{y -> (-2 - 2*Sqrt[c])/2}, {y -> (-2 + 2*Sqrt[c])/2}}
wolframscript -code 'Solve[(a + b y)^3 == v, y]' # {{y -> (-a + v^(1/3))/b}, …}
woxi eval 'Solve[(a + b y)^3 == v, y]'           # {{y -> -(a/b) + (b^6*v)^(1/3)/b^3}, …}
```

WL isolates the power and takes the root of the other side, simplified as
if the base were positive. Its fifth powers come back as `Root` objects and
its sixth powers as nested radicals. Woxi solves cubes by Cardano's formula
and the other degrees with roots of unity.

### NDSolve returns a complex solution as two real interpolations

```sh
wolframscript -code 'NDSolve[{x'"'"'[t] == I x[t], x[0] == 1}, x, {t, 0, 1}]'
# {{x -> InterpolatingFunction[{{0., 1.}}, <>]}} with complex values
woxi eval 'NDSolve[{x'"'"'[t] == I x[t], x[0] == 1}, x, {t, 0, 1}]'
# {{x -> Function[{NDSolve$z}, InterpolatingFunction[…][NDSolve$z] + I InterpolatingFunction[…][NDSolve$z]]}}
```

Woxi's integrator carries a real state vector, so a complex system is
solved as the real system of its parts (`ComplexExpand` of each equation)
and recombined. The values agree; the shape of the solution does not.

### NDSolve solves a derivative under `If` that WL rejects

```sh
wolframscript -code 'g[3] /. First[NDSolve[{a'"'"'[t] == 1, g'"'"'[t] == -If[g[t] > 0.5, a'"'"'[t], 0], a[0] == 0, g[0] == 1}, {a, g}, {t, 0, 3}]]'
# NDSolve::ndnum: Encountered non-numerical value for a derivative at t == 0..
# (the input comes back unevaluated)
woxi eval 'g[3] /. First[NDSolve[{a'"'"'[t] == 1, g'"'"'[t] == -If[g[t] > 0.5, a'"'"'[t], 0], a[0] == 0, g[0] == 1}, {a, g}, {t, 0, 3}]]'
# 0.49996875
```

WL cannot isolate `g'[t]` when another unknown's derivative appears inside
`If` (or `If[1 < t < 1.5, a'[t], 0]`), and gives up. Woxi solves for the
highest derivatives numerically at every step, so it integrates the system
and returns the mathematically correct value. The smooth forms
(`a'[t] Tanh[…]`, `Abs[a'[t]]`, `Max[0, a'[t]]`) agree with WL.

### NDSolve's default steps lose a long chaotic orbit sooner than WL's

```sh
# Restricted three-body orbit, μ = 0.028, from (1.16, -0.16) with
# velocity (0.02, -0.36), integrated over {t, 0, 100}
# wolframscript: stays inside x ∈ [-0.93, 1.21], y ∈ [-0.88, 0.94]
# woxi:          leaves that region (x down to -1.18, y up to 1.46)
```

A smooth problem first runs on a grid of 1000 RK4 steps, each bisected only
until a step-doubling estimate is below `1e-7` relative. Over a hundred time
units its Jacobi constant drifts by ~1e-4 where WL's adaptive steps keep it
to ~1e-8, and a chaotic orbit amplifies the difference until it reaches a
different region. Simply tightening the grid's tolerance stops the grid
from noticing the close encounters it hands to the adaptive Dormand–Prince
method, which made other orbits worse; the fix is to give the grid's step
control the error per unit step of the adaptive method.

The same error growth shows in a DAE whose solution set is an unstable
invariant manifold. For a residue-curve system integrated backwards
(`x_i' == x_i - y_i` for three mole fractions, with the bubble-point
constraint `Σ x_i γ_i Psat_i == P` fixing the temperature), `Σ x_i == 1`
holds exactly, but any deviation grows like `E^t`. Over `{t, 0, 20}`, Woxi's
local errors of ~1e-11 grow until `Σ x_i` is 1.02 at the end, so a
trajectory that reaches a binary edge turns back off it at the end. WL's
stays on the edge.

### NDSolve covers a whole arc-length continuation domain WL stops short of

```sh
# A ternary liquid-liquid binodal traced by arc length s: six phase-split
# constraints (two NRTL equilibrium compositions, lever rule, feed X2[s])
# plus Σ (y_i'[s])^2 == 1 over {s, -20000, 10000}
# wolframscript: the InterpolatingFunction domain ends where the two phases
#                have nearly merged at the plait points, around s ≈ -1000
#                and s ≈ 700 (the default MaxSteps -> 10000 is used up)
# woxi:          integrates the whole {-20000., 10000.} in a few hundred
#                adaptive steps
```

Woxi agrees with WL along the binodal (the tie lines at |s| ≤ 1 match to
three digits), but as `s` grows the phases only approach the plait point
asymptotically, so it is the step count that ends WL's integration, and
Woxi's adaptive DAE steps grow much faster than WL's IDA steps there. A
`ParametricPlot` from the domain's start to its end then samples the
interesting stretch near `s == 0` 20 times more coarsely than WL does, and
the end points sit a little past WL's plait-point estimates (0.179 against
0.180 in a mole fraction).

### `NDSolveValue` of an expression other than the unknowns

```sh
# The documented form NDSolveValue[eqns, expr, {t, tmin, tmax}] with
# expr = x[1], the solution's value at a point (2. here)
woxi eval 'NDSolveValue[{x'"'"'[t] == 2 t, x[0] == 1}, x[1], {t, 0, 1}]'
# NDSolveValue[{Derivative[1][x][t] == 2*t, x[0] == 1}, x[1], {t, 0, 1}]
```

Only `x`, `x[t]` (with `t` the independent variable) and lists of those
are accepted as the second argument. The general form needs the unknowns
read from the equations and the solution substituted into `expr`.

### `$MinNumber`, `$MaxNumber` and exponents past 32 bits

```sh
wolframscript -code '{$MinNumber, 1.5`20*^-4000000000}'
# {6.22968824967532196119819746965503015872`15.954589770191005*^-1355718576299610, 1.5`20.*^-4000000000}
woxi eval '{$MinNumber, 1.5`20*^-4000000000}'
# {$MinNumber, 1.5`20.}
```

A Woxi `BigFloat` keeps its digits with the decimal point shifted into
place, so it cannot hold the arbitrary-precision range limits. A literal
exponent outside `i32` is read as 0, which silently changes the value.
`$MinMachineNumber` and `$MaxMachineNumber` agree.

### CovarianceFunction of a concrete ARMA(1, 1) past lag 1

```sh
wolframscript -code 'CovarianceFunction[ARMAProcess[{1/2}, {3/10}, 2], 3]'   # 259/300
woxi eval 'CovarianceFunction[ARMAProcess[{1/2}, {3/10}, 2], 3]'             # 46/75
```

Woxi gives the textbook value `a^(h-1) (a + b) (1 + a b) v/(1 - a^2)`, which is
also what WL's own symbolic `CovarianceFunction[ARMAProcess[{a}, {b}, v], h]`
gives with these numbers substituted; WL's result for concrete parameters
differs from lag 2 on. Other orders agree exactly (an ARMA(2, 2) checked to
lag 4). For a nearly nonstationary machine process the value agrees to
about 8 digits only: WL's 1.2819544533776392*^8 against Woxi's
1.2819544632769972*^8 for `ARMAProcess[{1.997…, -0.997…}, {0.268…}, 1]`,
whose exact value is 1.28195445098…*^8.

The same goes for an `ARProcess`/`MAProcess` at an integer lag, where WL's
values contradict its own symbolic form at that lag:

```sh
wolframscript -code 'Table[CovarianceFunction[ARProcess[{1/2}, 1], h], {h, 0, 3}]'
# {4/3, 7/6, 7/12, 5/12}
wolframscript -code 'CovarianceFunction[ARProcess[{1/2}, 1], h]'   # 2^(2 - Abs[h])/3
woxi eval 'Table[CovarianceFunction[ARProcess[{1/2}, 1], h], {h, 0, 3}]'
# {4/3, 2/3, 1/3, 1/6}
```

Woxi gives `γ(h) = a^|h| v/(1 - a^2)` at every lag. `CorrelationFunction`
(WL `{1, 7/8, 7/16, 5/16}` against Woxi's `{1, 1/2, 1/4, 1/8}`, also with
the times given as `CorrelationFunction[proc, s, t]`) follows from it.

### Guard digits of small arbitrary-precision numbers

WL shows the decimal digits of its binary value, which is rounded to whole
64-bit limbs below the binary point (see `wl_fraction_digits`). Woxi rounds
`N[rational, p]` to that grid too, which makes e.g. `N[3/700000000, 20]`
(`…428572`) match, but for some magnitudes WL's last displayed digit is one
lower than the nearest grid point gives: `N[10^-8/7, 20]` is `…285715` in
Woxi and `…285713` in WL, and `N[10^-9/7, 45]` `…715` against `…714`.
Truncating instead of rounding to the grid fixes those and breaks as many
others, so the rule is not decoded yet.

### Arbitrary-precision `Root` padding

`N[Root[#^3 - # - 1 &, 1], 10]` prints ~40 digits in both engines, but only the
first ~17 are the ones that were asked for; past that the two continuations
disagree. Woxi's is the correct one (checked against the plastic constant to 40
digits) — wolframscript pads with digits of its own. Same for
`N[Root[#^4 - # - 1 &, 1], 15]`.

### `MidDate` on sub-second instants

Woxi carries an instant as one `f64` count of seconds since the epoch, whose
resolution near 1.7e9 is ~2.4e-7 s, so averaging instants that carry fractional
seconds differs from wolframscript's exact mean in the 8th decimal. A midpoint
that lands on a whole second *is* reported exactly, as an integer, matching
wolframscript.

### Dates before year 1 and beyond 2^53

```sh
wolframscript -code 'DateString[{-500, 3, 1}]'   # Fri 1 Mar 500 BC 00:00:00
woxi eval 'DateString[{-500, 3, 1}]'             # Fri 1 Mar -500 00:00:00
wolframscript -code 'DateList[-10^12]'           # {-29790, 4, 6, 22, 13, 20.}
woxi eval 'DateList[-10^12]'                     # {-29789, 4, 6, 22, 13, 20.}
```

Wolfram has no year zero: year `-n` is n BC (astronomical `1 - n`), and 0 reads
as -1. Woxi's date arithmetic treats negative years as astronomical, so only
`JulianDate` and the weekday (`DayName`, `DateString`'s day name) follow the BC
convention; day counts across year 0 and the "BC" spelling do not.

Date components travel as `f64`, so a year beyond 2^53 is not read at all:
`DateString[{200000000000000000007, 4, 15}, "ISODate"]` stays unevaluated where
wolframscript prints `+200000000000000000007-04-15` (found by the interpret
fuzzer, which used to hang on it). Past 2^31 wolframscript's own weekday
formats wrap (`DateString[{10^12, 4, 15}]` prints year `-727379968`).

### Image filters accumulate in a different width

`RecurrenceFilter` and `Sharpen` on an `Image` differ from wolframscript by one
Real32 ULP in single taps (`0.7749999761581421` against `0.7750000357627869`):
Woxi accumulates in `f64` and snaps the result to the stored Real32 pixel,
wolframscript accumulates in Real32 throughout. **Not reproducible** without
matching its accumulation order.

### `N` does not push into `Cos[real*Pi]`

`N[Cos[Pi/28], 8]` leaves `Cos[0.0357*Pi]` unevaluated.

### `NIntegrate`, `NSum` and `NProduct` accuracy

`NIntegrate` never matches wolframscript digit for digit on any input — test
against the exact value with a tolerance, not against WL. Specific gaps:

- `NIntegrate[x^(-0.99), {x, 0, 1}]` gives `30.86` for 100. The tail decays
  like `distance^0.01`, past what double precision can represent;
  wolframscript does not converge either (it warns `::ncvb` and reports
  `100.0036`). **Not reproducible.**
- `NIntegrate[1/Sqrt[x], {x, 0, 1}]` is off by 1.8e-5.
- An odd integrand over a symmetric `Boole` region,
  `NIntegrate[Sin[x y] Boole[x^2 + y^2 < 1 && y > 0], {x, -1, 1}, {y, -1, 1}]`,
  gives rounding noise (`1.03*^-29`) where WL prints `0.`.
- A symbolic integrand (`NIntegrate[a x, {x, 0, 1}]`) reports
  `NIntegrate::inumr` once; WL reports it three times and then
  `General::stop`, from integration passes Woxi does not make.
- Smooth box integrals in 3+ dimensions use Genz–Malik cubature, which
  reports an exhausted evaluation budget with `NIntegrate::eincr` (as WL
  does on a 5D oscillatory integrand). On the 4D Gaussian
  `NIntegrate[Exp[-(x^2 + y^2 + z^2 + 2 w^2)], {x, -3, 3}, {y, -3, 3},
  {z, -3, 3}, {w, -3, 3}]` WL emits `NIntegrate::slwcon` instead and
  returns `6.978401547489166` against Woxi's `6.978401526216819` (exact
  `6.97840169635…`).
- `NIntegrate::ncvb` reports Woxi's own numbers. Woxi reports the deepest
  bisection it reached (WL always says `9`, its `MaxRecursion`), its own
  worst point, its estimate and its error estimate. Woxi also converges in
  some places where WL does not: `NIntegrate[Sin[x]/x, {x, 0, 10000}]`,
  and `NIntegrate[1/(2 + Sin[x])/(1 + x^2), {x, 0, Infinity}]`, where WL
  warns `::slwcon`/`::ncvb` and returns `0.697161` (the value is
  `0.6974054228`). A divergent `NIntegrate[x Sin[x], {x, 0, Infinity}]`
  gives `::deodiv` and an Abel mean, not WL's `::deorel`/`::deoncon`/`::ncvb`
  and `5.19*^484`. **Not reproducible.**
- A divergent integral is reported with `::ncvb` alone. WL usually emits
  `NIntegrate::slwcon` before it (`NIntegrate[x, {x, 0, Infinity}]`,
  `NIntegrate[1/x, {x, -1, 2}]`), but not always (`NIntegrate[1/x, {x, 0,
  1}]`): it depends on how its own error estimates evolve. Woxi's infinite
  tails are also cut off near `10^10` (except tails decaying like a power
  of `x` between 1 and 3, which are integrated in `Log[x]`), so
  `NIntegrate[x, {x, 0, Infinity}]` estimates `5.*^19` where WL reports
  `4.28*^55894`. **Not reproducible.**
- Slowly decaying convergent tails are more accurate in Woxi than in WL:
  `NIntegrate[1/(x Log[x]^2), {x, 3, Infinity}]` is `0.9102392266268374`
  (`1/Log[3]` is `0.91023922662683739`) where WL gives
  `0.9102392266048034`, and `NSum[1/n^1.1, {n, 1, Infinity}]` is
  `10.584448464950803` (`Zeta[1.1]` is `10.58444846495080095`) where WL
  gives `10.584448464728068`.
- `NProduct` on a slowly convergent infinite product is ~2e-6 off where WL is
  ~3e-11 (`NProduct[1 + 1/n^2, {n, 1, Infinity}]` → 3.676076175562187 against
  3.6760779100585657). Finite products are exact. `NSum` is *more* accurate
  than WL.
- `NSum` with a named method follows WL only roughly on terms the method is
  not made for: `NSum[1/n^2, {n, 1, Infinity}, Method -> "WynnEpsilon"]` is
  `1.6383` for WL's `1.64292` (`Pi^2/6` is `1.64493`), and
  `NSum[Sin[n]/n, …]` differs under both `"WynnEpsilon"` and
  `"AlternatingSigns"`. `Method -> "Levin"` stays unevaluated.
- Divergent sums with decreasing terms, such as `NSum[1/n, {n, 1, Infinity}]`
  and `NSum[1/Sqrt[n], {n, 1, Infinity}]`, give a meaningless number without
  a message (`8.49`, `89.4`). WL's number is meaningless too, but it reports
  messages.
- `NSum` ignores an unknown option (`Foo -> 3`); WL reports `NSum::optx` and
  leaves the call unevaluated.

### Numeric optimization lands on different points

Wolfram's interior-point method answers `FindMinimum[{x^2, x >= 1}, x]` with
`1.000000013282579` where Woxi returns the exact optimum, and
`NArgMax[{x + y, x^2 + y^2 <= 1}, {x, y}]` with `0.7071076183816036`. A
three-variable equality constraint lands within 1.5e-8 in Woxi rather than
exactly. Neither engine is wrong; bit-equality is not achievable.

```sh
wolframscript -code 'ToString[FindMaximum[{-((x - 2)^2 + (y - 3)^2), 0 < x < 10 && 0 < y < 10}, {{x, 5}, {y, 5}}], InputForm]'
# {1.7763568394002505*^-15, {x -> 2.0000000012019776, y -> 3.0000000006105285}}
woxi eval 'FindMaximum[{-((x - 2)^2 + (y - 3)^2), 0 < x < 10 && 0 < y < 10}, {{x, 5}, {y, 5}}]'
# {0., {x -> 2., y -> 3.}}
```

An objective the optimizer can only sample (a distribution's CDF, say)
diverges the same way: `FindMaximum[{CDF[NormalDistribution[], x - 3],
0 < x < 5}, {x, 1}]` stops at `x -> 4.999998363890543` in WL against Woxi's
`x -> 5.`. Assertions over either have to round.

### `StepMonitor` step counts for an unconstrained `FindMinimum`

Woxi fires the monitor once per accepted step of its own damped Newton
iteration, whatever `Method` is requested, so the *number* of steps (and the
intermediate points) can differ from WL's `"QuasiNewton"` or
`"ConjugateGradient"` runs. Quadratics, which WL also solves in one step,
agree.

### `FindFit` iterates and step counts per `Method`

`FindFit` honors `Method -> "LevenbergMarquardt"`, `"Newton"`,
`"QuasiNewton"`, `"ConjugateGradient"` and `"Gradient"`, `MaxIterations` and
`StepMonitor`, and converges to the same fit. Its default
Levenberg-Marquardt is Moré's scaled trust-region iteration (as in MINPACK),
which reproduces the iterates of WL 14.1 seen in the
IterationsOfSomeAlgorithmsForNonlinearFitting Demonstration's snapshots
(a logistic fit with parameters near `500` and `0.001`) to within a few
pixels, and their step counts exactly (`7, 8, 8, 8` steps from its four
snapshot starts). The other methods' iterates
and step counts are Woxi's own. Its `"Gradient"` is steepest descent scaled
by the diagonal of the Gauss-Newton Hessian, with a backtracking line search
refined by a quadratic fit; it zig-zags along such a valley for tens of
steps where WL's converges in under a dozen. WL's first `"Gradient"` step
is an exact line minimization along the *unscaled* gradient, but its later
steps follow no unscaled or diagonally scaled steepest descent. Its
`"Newton"` takes 5 to 7 steps from those starts where Woxi takes 6 to 17.
**Not reproducible** for `"Gradient"` and `"Newton"`: their step-length and
scaling rules cannot be recovered from the pictures alone.

### `Erf`'s last ULP, and the far tail of a correlated normal CDF

`Erf[0.7071067811865475]` is `0.6826894921370859` in WL (correctly rounded)
and `0.6826894921370857` here, so anything built on it — `Erfc`, a normal
CDF, `CDF[MultinormalDistribution[…]]` — can differ in the last printed
digit. Woxi's bivariate normal CDF (Genz's algorithm) otherwise agrees to
about 15 digits, but its *relative* error grows in the far tail, where WL
carries extra internal precision:
`CDF[MultinormalDistribution[{0, 0}, {{1., 0.2}, {0.2, 1.}}], {-3., 1.}]`
is `0.001288249693033831` in WL against `0.001288249693033744` here.

### `FindRoot` options and damping schedule

`WorkingPrecision`, `AccuracyGoal` and `PrecisionGoal` are ignored. WL's answer
under `WorkingPrecision` carries iteration residue *past* the requested
precision, so matching it needs its exact iteration and rounding schedule. Its
damping schedule for an *oscillating* Newton also differs
(`FindRoot[x^3 - 2x + 2, {x, 0}, MaxIterations -> 4]` is `0.816037292480469`
in WL, `0.8142908074786004` here), and the three-argument secant form differs
in the last digit.

### `FindRoot` with two starting points keeps WL's iteration residue

A two-point spec (`{x, x0, x1}`) makes WL build its Jacobian from the *secant*
through the two points rather than from a derivative, and stop as soon as the
step is under tolerance — so the answer carries a couple of ULP of that
Jacobian's error even when the exact root is representable:

```sh
wolframscript -code 'FindRoot[{x + y - 1 == 0, x - y - 0.5 == 0}, {x, 0.1, 0.2}, {y, 0.1, 0.2}]'
# {x -> 0.7500000000000002, y -> 0.2500000000000001}
woxi eval 'FindRoot[{x + y - 1 == 0, x - y - 0.5 == 0}, {x, 0.1, 0.2}, {y, 0.1, 0.2}]'
# {x -> 0.75, y -> 0.25}
```

The secant slope of `x + y - 1` between `x = 0.1` and `x = 0.2` is
`1.0000000000000009`, not `1`, which is exactly where WL's two low bits come
from; Woxi uses the symbolic Jacobian and lands on the exact root. The same
shows up on `FindRoot[5 == 50*x^0.6, {x, 0.001, 0.9}]`
(`0.021544346900318832` in WL, `0.021544346900318825` here) and on an opaque
`_?NumericQ` system, where Woxi's Broyden iterate is 1 ULP off WL's.
Matching it means reproducing WL's Broyden update, line search and
convergence test bit for bit — and being *less* accurate than the exact root.

### Arbitrary-precision `Tanh`, `Erf` and `Gamma` carry a different precision tag

Woxi propagates a precision tag through a transcendental with the first-order
relative condition number `|x f'(x) / f(x)|`, which is the rule WL's own
`Sin`/`Cos`/`Sinh`/`ArcTan` markers match to ~15 digits. Four functions do not
follow it in WL:

```sh
wolframscript -code 'ToString[Tanh[N[1/2, 20]], InputForm]'
# 0.46211715726000975850231848364367254873`19.881723602858166
woxi eval 'ToString[Tanh[N[1/2, 20]], InputForm]'
# 0.46211715726000975850231848364367254873`20.070112223892355
```

The *values* agree; only the tag differs. Two things cause it. The smaller one
is arithmetic: Woxi evaluates the condition number and its logarithm in `f64`,
so even where the rule *is* WL's the tag differs in the last digit or two
(`Cosh[N[1/2, 20]]` is `…`20.636277902572626` here against
`…`20.636277902572633`), exactly as for the accuracy-form literal above. The
larger one is the rule itself: WL's `Tanh` tag tracks whichever
internal route it took (it matches the condition number at `x = 1` and the
`Sinh`/`Cosh` quotient's error sum at `x = 1/2`), and its `Erf`/`Erfc` tags
report its own algorithm's error, not the conditioning — at `x = 1/2` it
claims 19.02 digits and its 21st digit onward is already wrong, where Woxi's
value is correct to the last digit shown. `Gamma`/`LogGamma` differ in the
third decimal of the tag for the same reason. **Not reproducible.**

`PolyGamma`, `Zeta` and `HurwitzZeta` at an arbitrary-precision argument
differ in more than the third decimal. Woxi tags `PolyGamma` with the
condition number `|z ψ⁽ⁿ⁺¹⁾(z)/ψ⁽ⁿ⁾(z)|` and `Zeta` with the lowest input
precision. WL's digamma tag even *exceeds* the input's, capped near
`p + log10(1024)`: `PolyGamma[1.9`20]` is tagged `22.45` (Woxi `19.44`), and
`Zeta[0.5`20]` is tagged `18.35` (Woxi `20.`). The values agree.

`Binomial` and `Multinomial` with arbitrary-precision arguments carry the
lowest input precision in Woxi. WL lowers it through its Gamma ratio:
`Binomial[1.3`30, 0.7`30]` is tagged `29.92` and `Multinomial[1.3`30, 0.7`30]`
`28.08` (Woxi `30.` for both, with the value correct to the last digit).
At a pole of the denominator, `Binomial[3.`30, -1.`30]` is `0``30.` in WL and
an exact `0` in Woxi (verified 2026-12-10). `N[…, p]` of these is tagged `p`
in both.

### Machine `PolyGamma` and `Zeta` are not correctly rounded in WL

Woxi rounds machine `PolyGamma`, `Zeta`, `HurwitzZeta` and `HarmonicNumber`
values from an arbitrary-precision evaluation, so they are correctly rounded.
Wolframscript's are not, and no f64 recurrence/series variant reproduces its
digits (best fit: 34% of 385 probes). Correct rounding matches it on about
half of the `PolyGamma` probes (`PolyGamma[5.5]` is `…751` in WL, `…7512`
correctly rounded) and on 50 of 80 `Zeta[s]` probes. Its machine Hurwitz
zeta is worse: `Zeta[3.5, 0.3]` is 40 ulps off and at negative `s` it loses
whole digits (`Zeta[-5.817415911509695, 0.1295065568974257]` is
`-0.0033354…` in WL, `-0.0033395…` in Woxi and mpmath). WL's machine
`Zeta[s]` at a negative `s` also returns a complex number with an imaginary
part of about `1e-18`, an artifact of its complex reflection formula.
**Not reproducible.**

### Fractional-order `PolyGamma`

`PolyGamma[0.5, 1.9]` is `0.7474244588681002` in WL (its fractional-calculus
continuation of the order) and unevaluated in Woxi. Only integral orders,
exact or inexact, are implemented.

### Display digits past the claimed precision differ

An arbitrary-precision number prints more digits than its precision tag
claims, and the surplus ones are not required to agree:

```sh
wolframscript -code 'ToString[N[Coth[1], 20], InputForm]'
# 1.31303528549933130363616124693084783292`20.
woxi eval 'ToString[N[Coth[1], 20], InputForm]'
# 1.31303528549933130363616124693084783291`20.
```

`coth(1)` is `1.313035285499331303636161246930847832912…`, so Woxi's digit is
the correctly rounded one. `Cot` at 40 digits is the same story.

### `Power` of two arbitrary-precision numbers keeps too many digits

```sh
wolframscript -code 'ToString[SetPrecision[Sqrt[2], 5], InputForm]'
# 1.4142135623730950488`5.301029995663981
woxi eval 'ToString[SetPrecision[Sqrt[2], 5], InputForm]'
# 1.41421356237309504880168872420969807857`5.301029995663981
```

`Power` computes at the operands' bit budget and does not re-truncate the
decimal string to the digit count the *result's* precision tier calls for, the
way `N[…, p]` does. A machine-real exponent is also not contagious:
`N[2, 20]^0.5` is `1.4142135623730951` (machine) in WL and an
arbitrary-precision number here.

### Cross-platform libm differences

The last ULP of `atanh`, `acos`, `asinh`, `tan`, `tanh` and friends differs
between macOS and Linux, so a full-precision string assertion is
platform-dependent: `Cot[0.3]` is `3.232728143765828` on macOS and
`3.2327281437658275` on the Linux of CI, and `Coth[0.8]` ends in `66` versus
`63`. The same 1-ULP FMA difference flips a single 8-bit color channel in
`ComplexPlot` domain-coloring output at an exact `x.5` boundary.

A test that cares about the last bit therefore has to assert the *property*
rather than the digits: compare the reciprocal against the reciprocal
expression (`Cot[x]` vs `1/Tan[x]`, both evaluated by Woxi, so both carry the
same platform rounding) and pin the magnitude with a scaled integer
(`Round[1000*Cot[x]]`). See `reciprocal_trig_last_bit` in
`tests/interpreter_tests/math/numeric.rs`.

`Cot[-0.7]` is the third argument of that group: `-1.1872418321266796` on
macOS against `-1.1872418321266793` here. Neither library is the accurate one
throughout — against the correctly rounded value glibc wins at `Cot[0.3]`,
macOS at `Cot[-0.7]` and `Coth[0.8]` — so a divergence here is the libm's
last bit and never a formula to correct.

### `$MinNumber` and `$MaxNumber` are undefined

WL's arbitrary-precision range reaches decimal exponents of ±1.36·10^15
(`$MinNumber` is `6.229688249675322…*^-1355718576299610`); Woxi's
arbitrary-precision numbers (astro-float, a 32-bit binary exponent) end near
±6.5·10^8, so the two constants stay symbols. Code that uses `$MinNumber` as
a positive lower bound — `RandomReal[{$MinNumber, x}]` in Demonstration
1DAnd2DSingularWavefronts — gets `RandomReal::unifr` instead of a number.


## Algebra and calculus

### `Sum` of the summation variable over symbolic bounds: form

```sh
wolframscript -code 'Sum[x, {x, a, b}]'   # -1/2*((-1 + a - b)*(a + b))
woxi eval 'Sum[x, {x, a, b}]'             # ((1 - a + b)*(a + b))/2
```

The two are equal; wolframscript keeps the sign on a factor that begins
with `-1` and pulls `-1/2` in front.

### `Reduce` with variables to eliminate as its third argument

```sh
wolframscript -code 'Reduce[x^2 == y && y == 1, x, y]'   # x == -1 || x == 1
woxi eval 'Reduce[x^2 == y && y == 1, x, y]'             # Reduce::bdomv, unevaluated
```

A third argument that is no domain is a list of variables to eliminate.
Woxi gives the same `Reduce::bdomv` warning and handles a variable that does
not occur (`Reduce[x == 1, x, y]` is `x == 1`), but does not eliminate one
that does: the call stays unevaluated (verified 2026-12-12).

### `NSolve` of a system that mixes an equation with a non-equation

```sh
wolframscript -code 'NSolve[{x -> 1, y == 2}]'   # NSolve::naqs, unevaluated
woxi eval 'NSolve[{x -> 1, y == 2}]'             # {{y -> 2.}}
```

wolframscript rejects the whole system when one part is not an equation in
its variables. Woxi solves for the variable it detects in the other parts.
`NSolve[{x -> 1}]` and `NSolve[{x -> 1, y -> 2}]` conform.

### `Interpolation` of ragged data

`Interpolation[{{1, 2}, {3}}]` and `Interpolation[{{1, 2}, {2, 3}, {3}}]`
read the data as values at 1, 2, … (lists of different lengths included),
reduce the order with `Interpolation::inhr` and return an
`InterpolatingFunction`. `Interpolation[{{1, 2}, {2, {}}}]` does the same with
`{}` as a value. Woxi stops with a hard error ("invalid data point format",
"cannot convert {} to a numeric value").

### Symbolic values in an interpolation of order 2 or more: form

`Interpolation[{1, x, 3}][1.5]` is `0. + 0.75*x` in Woxi, the value of the
interpolating polynomial expanded. wolframscript keeps its divided-difference
nesting, `-0.5*(0.5*(1. + 1.*(1 - x)) - 1.*(1 - x)) + x`. The two are equal;
only the form differs. Order 1 (`Interpolation[{1, x}][1.25]`, `0.75*(1 - x) +
x`) matches.

### `Order` of a sum-times-symbol against a monomial disagrees with `Sort`

```sh
wolframscript -code 'Order[(m - s^2/2) t, (s^2 t)/2]'   # -1
woxi eval 'Order[(m - s^2/2) t, (s^2 t)/2]'             # 1
```

`Sort` and `Plus` already put `(s^2*t)/2` first, as WL does. Only
`Order` (`compare_exprs`) answers the other way round (verified
2026-12-10).

### Limits of powers of zero, `MaxLimit` of non-real functions

```sh
wolframscript -code 'Limit[0^(t - Sin[t]), t -> 0, Direction -> "FromAbove"]'  # 1
woxi eval 'Limit[0^(t - Sin[t]), t -> 0, Direction -> "FromAbove"]'            # 0

wolframscript -code 'Limit[Abs[0^t], t -> 0, Direction -> "FromBelow"]'  # ComplexInfinity
woxi eval 'Limit[Abs[0^t], t -> 0, Direction -> "FromBelow"]'            # Infinity

wolframscript -code 'Limit[0^(I t), t -> 1]'  # E^((2*I)*Interval[{0, Pi}])
woxi eval 'Limit[0^(I t), t -> 1]'            # Indeterminate

wolframscript -code 'Limit[0^Sqrt[t], t -> 0]'  # unevaluated
woxi eval 'Limit[0^Sqrt[t], t -> 0]'            # Indeterminate

wolframscript -code 'Limit[0^(Sqrt[a] + t), t -> 0]'  # 0^Sqrt[a]
woxi eval 'Limit[0^(Sqrt[a] + t), t -> 0]'
# ConditionalExpression[0^Sqrt[a], Re[Sqrt[a]] > 0]

wolframscript -code 'MaxLimit[Sqrt[x], x -> 0]'  # MaxLimit::compl, unevaluated
woxi eval 'MaxLimit[Sqrt[x], x -> 0]'            # 0
```

The first is an error of WL: `t - Sin[t]` is positive for `t > 0`, so
`0^(t - Sin[t])` is 0 there. For `Limit[0^(I t), t -> 0]` both give
`Indeterminate`, but WL reports `Power::indet` for `0^0` twice. `MaxLimit`
and `MinLimit` do not check that the function is real on both sides (also
`Log[x]`; verified 2026-12-17).

### Integrals with parameters: conditions and forms

```sh
wolframscript -code 'Integrate[1/(x + a)^3, {x, 0, Infinity}]'
# ConditionalExpression[1/(2*a^2), Im[a] != 0 || Re[a] >= 0]
woxi eval 'Integrate[1/(x + a)^3, {x, 0, Infinity}]'      # 1/(2*a^2)

wolframscript -code 'Integrate[x^a Cos[x], {x, 0, Infinity}, Assumptions -> -1 < a < 0]'
# -(a*Gamma[a]*Sin[(a*Pi)/2])
woxi eval 'Integrate[x^a Cos[x], {x, 0, Infinity}, Assumptions -> -1 < a < 0]'
# unevaluated

wolframscript -code 'Integrate[E^(a t) Sinh[b t], t]'
# (E^(a*t)*(-(b*Cosh[b*t]) + a*Sinh[b*t]))/((a - b)*(a + b))
woxi eval 'Integrate[E^(a t) Sinh[b t], t]'
# (-(E^((a - b)*t)/(a - b)) + E^((a + b)*t)/(a + b))/2
```

Woxi states the condition under which an exponential decays at infinity, but
not that a pole stays off the path (`1/(x + a)^3`, `1/(x^2 + a^2)`). Mellin
integrals of a sine times a symbolic power are missing. Products of
exponentials with (hyperbolic) sines are integrated as sums of exponentials;
the values agree, the form differs (also `Integrate[Sin[2 t] E^(-I t),
{t, 0, 1}]`). WL drops `Re[b] > 0` from the condition of
`Integrate[E^(-a x - b y), {x, 0, Infinity}, {y, 0, Infinity}]`.

### `DiracDelta` integrals from `-Infinity` to a symbol

```sh
wolframscript -code 'Integrate[DiracDelta[s - 2], {s, -Infinity, t}]'

# ConditionalExpression[HeavisideTheta[-2 + t], Re[t] > 0 && Im[t] == 0]
woxi eval 'Integrate[DiracDelta[s - 2], {s, -Infinity, t}]'
# ConditionalExpression[HeavisideTheta[-2 + t], Element[t, Reals]]

wolframscript -code 'Integrate[DiracDelta[s - 2], {s, t, 1}]'
# ConditionalExpression[DiscreteDelta[-1 + t] - HeavisideTheta[-2 + t], Element[t, Reals]]
woxi eval 'Integrate[DiracDelta[s - 2], {s, t, 1}]'
# ConditionalExpression[-HeavisideTheta[-2 + t], Element[t, Reals]]
```

The condition `Re[t] > 0` is narrower than needed, and the `DiscreteDelta` is
wrong for `t == 1`, where the range is empty. `{x, 0, 3}, {y, 0, t}` over a
product of two deltas gives `UnitStep` in WL, `HeavisideTheta` with the
condition in Woxi.

### `DSolve` solutions written differently

Woxi's solutions below satisfy the equations (checked by substitution):

```sh
wolframscript -code "DSolve[y'[x] + y[x]/x == y[x]^2, y[x], x]"
# {{y[x] -> 1/(x*(C[1] - Log[x]))}}
woxi eval "DSolve[y'[x] + y[x]/x == y[x]^2, y[x], x]"
# {{y[x] -> 1/((C[1] - Log[x])*x)}}

wolframscript -code "DSolve[y'[x] == Sin[y[x]], y[x], x]"
# {{y[x] -> -ArcCos[-Tanh[x + C[1]]]}, {y[x] -> ArcCos[-Tanh[x + C[1]]]}}
woxi eval "DSolve[y'[x] == Sin[y[x]], y[x], x]"
# {{y[x] -> 2*ArcTan[E^(x + C[1])]}}

wolframscript -code "DSolve[x y''[x] + y[x] == 0, y[x], x]"
# {{y[x] -> Sqrt[x]*BesselJ[1, 2*Sqrt[x]]*C[1] + (2*I)*Sqrt[x]*BesselY[1, 2*Sqrt[x]]*C[2]}}
woxi eval "DSolve[x y''[x] + y[x] == 0, y[x], x]"
# {{y[x] -> Sqrt[x]*BesselJ[1, 2*Sqrt[x]]*C[1] + Sqrt[x]*BesselY[1, 2*Sqrt[x]]*C[2]}}
```

The same holds for `y' == Cos[2 y]`, `y' == y + y^3` (Wolfram's has factors
`I`), `x y'' + y' + y == 0`, `y'' == (x^2 + 2 x) y` and
`y'' - 2 x y' + 2 n y == 0` with an even `n`, where the second solution stays a
`Hypergeometric1F1`.

On the separatrix of the pendulum Wolfram finds nothing, while Woxi gives the
solution `2 Gudermannian[t]`:

```sh
wolframscript -code "DSolve[{y''[t] == -Sin[y[t]], y[0] == 0, y'[0] == 2}, y[t], t]"
# DSolve::bvfail: For some branches of the general solution, unable to solve the conditions.
# {}
```

Still unevaluated in Woxi: `y' == y^2 + x` (Wolfram: Bessel functions), a
cubic with three roots such as `y' == (1 - y) (2 - y) (3 - y)`,
`y'' + y^2 == 0` (`WeierstrassP`) and `y'''[x] == E^Cos[x]` (a triple inert
integral). `DSolve::bvnul`, which tells that a branch does not fit the initial
condition (`{y' == x/y, y[0] == 1}`), is not emitted.

### `NIntegrate` with narrow peaks and random points

Wolfram misses half of a peak in the middle of a long range; Woxi gives
`Sqrt[Pi]`:

```sh
wolframscript -code 'NIntegrate[Exp[-(x - 500)^2], {x, 0, 1000}]'
# 0.886228 (with NIntegrate::slwcon)
woxi eval 'NIntegrate[Exp[-(x - 500)^2], {x, 0, 1000}]'
# 1.77245
```

`Method -> "MonteCarlo"` and `"AdaptiveMonteCarlo"` draw other points than
Wolfram, so only the leading digits agree. The quasi Monte Carlo methods use the
deterministic quadrature. With a `WorkingPrecision` the digits beyond it differ,
and an integral that does not reach it (slowly convergent, complex-valued) is
returned in machine precision.

### `Integrate` does not recognize a product-rule total derivative

```sh
wolframscript -code "Integrate[f'[x] g[x] + f[x] g'[x], x]"   # f[x]*g[x]
woxi eval "Integrate[f'[x] g[x] + f[x] g'[x], x]"
# Integrate[g[x]*Derivative[1][f][x] + f[x]*Derivative[1][g][x], x]
```

Woxi integrates an undefined function's derivative, and `h(u) u'` with
`u = f[x]`, but a sum is integrated term by term and neither term has a
primitive of its own.

### Derivatives of `ExpIntegralE` and `EllipticPi` in their first argument

```sh
wolframscript -code 'D[EllipticPi[n, m], n]'
# (EllipticE[m] + ((m - n)*EllipticK[m])/n + ((-m + n^2)*EllipticPi[n, m])/n)/(2*(m - n)*(-1 + n))
woxi eval 'D[EllipticPi[n, m], n]'   # D[EllipticPi[n, m], n]
wolframscript -code 'D[ExpIntegralE[n, x], n]'
# x^(-1 + n)*Gamma[1 - n, x]*Log[x] - x^(-1 + n)*(Gamma[1 - n, x]*Log[x] + MeijerG[{{}, {1, 1}}, {{0, 0, 1 - n}, {}}, x])
woxi eval 'D[ExpIntegralE[n, x], n]'   # D[ExpIntegralE[n, x], n]
```

### An integral over an empty infinite interval reports `Infinity::indet`

```sh
wolframscript -code 'Integrate[1, {x, Infinity, Infinity}]'
# Integrate::idiv: Integral of 1 does not converge on {Infinity, Infinity}.
woxi eval 'Integrate[1, {x, Infinity, Infinity}]'
# Infinity::indet: Indeterminate expression -Infinity + Infinity encountered.
# Integrate::idiv: Integral of 1 does not converge on {Infinity, Infinity}.
```

Both return the integral unevaluated; Woxi evaluates the antiderivative at
the bounds before it detects the divergence.

### Algebraic-number functions of a number with a coefficient past 2^63

The minimal polynomial behind `AlgebraicNumberDenominator`,
`AlgebraicNumberNorm`, `NumberFieldSignature` and the rest is computed over
`i128`, so an algebraic number whose minimal polynomial has a coefficient
past that range is reported as not explicit:

```sh
wolframscript -code 'AlgebraicNumberDenominator[Sqrt[3]/2^70]'
# 1180591620717411303424
woxi eval 'AlgebraicNumberDenominator[Sqrt[3]/2^70]'
# AlgebraicNumberDenominator::nalg: Sqrt[3]/1180591620717411303424 is not an explicit algebraic number.
```

### `CoefficientList` of a pole next to a root of the variable

When `x` itself appears with a fractional exponent, Wolfram reads the
expression in a root of `x` and substitutes back wrongly in a denominator
(and suppresses `CoefficientList::poly`). Woxi keeps the term as written:

```sh
wolframscript -code 'CoefficientList[x/(1 + x) + Sqrt[x], x]'
# {Sqrt[x] + Sqrt[x]/(1 + Sqrt[x])}
woxi eval 'CoefficientList[x/(1 + x) + Sqrt[x], x]'
# {Sqrt[x] + x/(1 + x)}
```

Not reproduced on purpose: Wolfram's coefficient is not equal to the term.

### `Simplify[(1 - Cos[9])/9]` picks the other of two equally simple forms

wolframscript gives `(2*Sin[9/2]^2)/9`, Woxi keeps `(1 - Cos[9])/9`; both
have the same leaf count, so this is the order in which Simplify meets its
candidates. It shows in
`InverseLaplaceTransform[Exp[-2 s]/(s (s^2 + a^2)), s, t] /. {a -> 3, t -> 5}
// Simplify`.

### `Solve` of a radical identity in one unknown finds a spurious root

An equation that holds for every value of its unknown, with radical
coefficients on both sides and a sum under a denominator, is solved as if
its (vanishing) coefficient were not zero:

```sh
wolframscript -code 'Solve[(1 + Sqrt[3] c)/3 == 1/3 + c/Sqrt[3], c]'  # {{}}
woxi eval 'Solve[(1 + Sqrt[3] c)/3 == 1/3 + c/Sqrt[3], c]'            # {{c -> 0}}
```

Systems of two or more such equations are solved by Gaussian elimination
and are not affected.

### `ColorFunction` of a `ParametricPlot` curve: the fourth argument

```sh
woxi eval 'ExportString[ParametricPlot[{Cos[t], Sin[t]}, {t, 0, 6}, ColorFunction -> (Hue[#4] &)], "SVG"]'
```

wolframscript hands a curve's `ColorFunction` four arguments, as it does a
region's `x, y, u, v` (a `Function[{x, y, u, v}, …]` colors a curve without a
`Function::fpct` message). Woxi passes `u` again as the fourth; what
wolframscript passes there has **not been verified**.

### `NSolve` of a system with radicals: order inferred from one system

Woxi sorts the solutions of a radical system descending by the values of
its radicals, then of its variables. The rule is inferred from the
equilibria of the restricted three-body problem (where the published output
of a Demonstration shows `Last` picking the point between the masses); the
complete wolframscript order of that list, and of other radical systems,
has **not been verified**.

### `NSolve` of a system in the cosines and sines of several unknowns

```sh
woxi eval 'NSolve[{Cos[x] == 1 + 1.5 Cos[y], Sin[x] == 1.5 Sin[y]}, {x, y}]'
# {{x -> 1.696…, y -> 2.418…}, {x -> -1.696…, y -> -2.418…}}
```

Woxi lists the principal angles of every solution, descending by the first
unknown. wolframscript 15.0 lists a sample of period-shifted instances of
its own choosing instead, 16 for the system above:

```sh
wolframscript -code 'Round[10^4 {x, y} /. NSolve[{Cos[x] == 1 + 1.5 Cos[y], Sin[x] == 1.5 Sin[y]}, {x, y}]]'
# {{-45871, -38643}, {-79793, -24189}, {16961, -38643}, {-79793, 38643}, {79793, -38643}, {-79793, 101475}, … 16 in all}
```

With `S1 = (1.696, 2.419)` and `S2 = -S1` the principal solutions, the list
alternates `S1 + 2 Pi (c, -1)` for `c = -1, …, 6` with `S2 + 2 Pi (-1, c)`
for `c = 0, …, 7`. No rule that covers other systems was found:

- `{Cos[x] + Cos[y] == z, Sin[x] == Sin[y], z == 1}` alternates
  `T1 + 2 Pi (-k, k)` with `T2 + 2 Pi (-k - 1, k)` for `k = 0, …, 7`.
- `{Cos[x] == 4 + 1.5 Cos[y], Sin[x] == 1.5 Sin[y]}` (complex angles)
  alternates `U1 + 2 Pi (k, k)` with `U2 + 2 Pi (k, k)`.
- Independent equations multiply: `{Cos[x] == 1/2, Sin[y] == 1/2}` gives
  16 x 16 = 256 solutions.
- A double solution is listed once, without shifted copies
  (`{Cos[x] == 5/2 + 3/2 Cos[y], Sin[x] == 3/2 Sin[y]}` gives the single
  `{x -> 0., y -> -Pi}`; Woxi gives `y -> Pi`).
- With the domain `Reals` the first system gives 80 solutions.
- A system that is not polynomial in the cosines and sines
  (`{x + Cos[x] == Cos[y], Sin[x] == Sin[y]}`) stays unevaluated in Woxi;
  wolframscript returns 16 of its infinitely many complex solutions (and
  misses the real one at `x = -1.0299`).

The unit tests compare the cosines and sines of the angles found, which
both systems agree on.

### `NSolve` of periodic equations: cases beyond one function of `a x + b`

`NSolve` of one equation in a single sine, cosine, `Sinh`, `Cosh` or power of
a constant lists the sixteen solutions wolframscript lists. Woxi differs in:

- `NSolve[Sin[3 x] == 1/3, x]`, `NSolve[Sin[2 x + 1] == 1/3, x]` and
  `NSolve[Sin[Pi x] == 0, x]`: of two solutions equally far from the point of
  symmetry wolframscript gives the upper one first here, and the lower one for
  `Sin[x]`, `Sin[2 x]` and `Sin[x + 1]`.
- `NSolve[Cos[x/2] == -1/3, x]` lists the solutions about `4 Pi`.
- `NSolve[Cos[x]^2 == 4, x]`, `NSolve[E^(2 x) - 3 E^x + 2 == 0, x]`,
  `NSolve[E^(x^2) == 2, x]`, `NSolve[Cos[x^2] == 1/2, x]` and
  `NSolve[x Cos[x] == 0, x]` are lists as well; Woxi keeps the general
  solution or finds fewer.
- Systems (`NSolve[{Cos[x] == 1/2, Sin[y] == 1/2}, {x, y}]`) list 16 by 16
  solutions; Woxi gives the principal ones.
- The last digit of some solutions, and `NSolve[Cos[x] == 1, x]`, where
  wolframscript gives rounding noise (`4.02*^-17`) for zero.
- `NSolve[Sin[x] == a, x]` with a symbol is written `1.*(ArcSin[1.*a] + …)`.

### `NSolve` of a polynomial system: multiplicities and order of points

```sh
wolframscript -code 'NSolve[{x^2 y^2 - 2 x^2 - y^2 == 0, x^2 y^2 - x^2 - 3 y^2 == 0}, {x, y}]'
# {{x -> -2.236…, y -> -1.581…}, {x -> 2.236…, y -> 1.581…}, {x -> 2.236…, y -> -1.581…}, {x -> -2.236…, y -> 1.581…}, {x -> 0., y -> 0.} (4 times)}
woxi eval 'NSolve[{x^2 y^2 - 2 x^2 - y^2 == 0, x^2 y^2 - x^2 - 3 y^2 == 0}, {x, y}]'
# {{x -> 2.236…, y -> -1.581…}, {x -> 2.236…, y -> 1.581…}, {x -> 0., y -> 0.}, {x -> -2.236…, y -> -1.581…}, {x -> -2.236…, y -> 1.581…}}
```

The same points, but Wolfram lists the origin with its intersection
multiplicity 4 and orders the points differently.

### `Simplify` does not factor out powers whose exponents differ by an integer

```sh
wolframscript -code 'Simplify[c*(x - c)^(a - 1) - x*(x - c)^(a - 1) + (x - c)^a]'
# 0
woxi eval '…same…'   # c*(-c + x)^(-1 + a) + (-c + x)^a - x*(-c + x)^(-1 + a)
```

wolframscript takes `(x - c)^(a - 1)` out of all three terms, which leaves
`(c - x) + (x - c) = 0`. Woxi's `Times` merges `(x - c)*(x - c)^(a - 1)`
into `(x - c)^a`, but `Simplify` has no step that factors a symbolic
power out of a sum. Because of this, `D[Log[PDF[WeibullDistribution[a, b,
c], x]], b]` does not simplify to `a*(-1 + ((x - c)/b)^a)/b` either.

### A multi-index `Derivative[n, x]` with a non-integer index becomes `Derivative[n][x]`

```sh
wolframscript -code 'Head[Derivative[1, x]]'
# Derivative
woxi eval 'Head[Derivative[1, x]]'
# Derivative[1]
```

Woxi represents the applied operator `Derivative[n][f]` internally as the
flat call `Derivative[n, f]`, which every derivative rule is written for.
A literal two-index `Derivative[1, x]` therefore cannot be told apart from
`Derivative[1][x]` and prints as the latter. Separating them means giving
the applied operator its own internal form.

### `D` of `Min`/`Max` stays in `Derivative[…][Max]` form instead of a `Piecewise`

wolframscript differentiates `Min`/`Max` of a real variable into a
`Piecewise` with rationalized breakpoints, so a flat branch yields the exact
`0`. Woxi keeps `Derivative[0, 1][Max][…]` factors, which evaluate to `0`
numerically but multiply against machine reals into `0.`.

```sh
wolframscript -code 'g[t_] := Min[2.25, Max[1.25, t^3]]; Derivative[2][g][0.5]'
# 0
woxi eval 'g[t_] := Min[2.25, Max[1.25, t^3]]; Derivative[2][g][0.5]'
# 0.
```

### `FullSimplify` of algebraic numbers: unexplained ties and non-denesting

```sh
wolframscript -code '{FullSimplify[2/(1 + Sqrt[5])], FullSimplify[Sqrt[12 + 2 Sqrt[35]]]}'
# {2/(1 + Sqrt[5]), Sqrt[2*(6 + Sqrt[35])]}
woxi eval '{FullSimplify[2/(1 + Sqrt[5])], FullSimplify[Sqrt[12 + 2 Sqrt[35]]]}'
# {(-1 + Sqrt[5])/2, Sqrt[5] + Sqrt[7]}
```

`FullSimplify[Sqrt[3]/(1 + Sqrt[2])]` is likewise a tie (14):
WL gives `Sqrt[9 - 6*Sqrt[2]]`, Woxi keeps `Sqrt[3]*(-1 + Sqrt[2])`.
Both forms of `2/(1 + Sqrt[5])` count 12; WL keeps the input although it
switches `3/(1 + Sqrt[5])` (also a tie) to `(3*(-1 + Sqrt[5]))/4`. WL
does not denest `Sqrt[12 + 2 Sqrt[35]]` or `Sqrt[8 + 2 Sqrt[15]]`
(14 against 11 for the sum of roots), yet denests `Sqrt[5 + 2 Sqrt[6]]` and
`Sqrt[8 - 2 Sqrt[15]]`. Woxi's tie rules (factored radicand, bare denested
roots, the expanded RootReduce form with an integer term) are in
`square_radical_candidates`.

### `FullSimplify` of a polynomial: WL's search is not cost-minimal

FullSimplify of a univariate integer polynomial is decoded as a greedy search
by SimplifyCount (`fs_univariate` in `polynomial_ast/simplify.rs`): a genuine
factorization when no more expensive, else the content times the simplified
primitive part, or the low-order terms plus the simplified remainder (nested
Horner form). It matches wolframscript on 175 of 181 probed polynomials. In
the rest wolframscript returns a form that its own `Simplify`SimplifyCount`
rates *more* expensive than the one Woxi finds, so the choice comes from the
order of its transformation search, not from the cost:

```sh
wolframscript -code 'FullSimplify[-6 + 2 x - 3 x^2 - 6 x^3 - 5 x^4]'
# -6 - x*(-2 + x*(3 + x*(6 + 5*x)))      (SimplifyCount 21)
woxi eval 'FullSimplify[-6 + 2 x - 3 x^2 - 6 x^3 - 5 x^4]'
# -6 + x*(2 - x*(3 + x*(6 + 5*x)))       (SimplifyCount 20)

wolframscript -code 'FullSimplify[1 - 5 x - 8 x^2 - x^3 + 6 x^5]'
# 1 + x*(-5 + x*(-8 - x + 6*x^3))        (21)
woxi eval 'FullSimplify[1 - 5 x - 8 x^2 - x^3 + 6 x^5]'
# 1 - x*(5 + x*(8 + x - 6*x^3))          (19)
```

The others: `3x - 5x^2 - 2x^3 - 3x^5`, `-8 - 8x - x^2 + 9x^4`,
`2 - 8x + 5x^3 + 2x^4 - 3x^5` (WL keeps it expanded) and
`-5 + 3x + 4x^2 + 9x^4 - 9x^5` (WL does not split off `9x^3(-1 + x)`). The
sign WL leaves on a split-off remainder follows neither the cost nor the
remainder's leading coefficient consistently; **not reproducible** from
outputs alone. Multivariate and rational-coefficient polynomials still go
through the older candidate pipeline.

### `FactorSquareFreeList` order of a lower-degree non-monic factor

An explicit product takes its factor order from `FactorSquareFree`, which
matches wolframscript. For an expanded polynomial the factors are ordered by
leading coefficient, then constant term, which matches 24 of 25 probes. The
exception: `FactorSquareFreeList[Expand[(x^2 + 3)(2x - 1)^2]]` lists
`{-1 + 2*x, 2}` before `{3 + x^2, 1}` in wolframscript.
Ordering by degree first fixes it but breaks `x` against `-1 + x^2` (WL puts
the latter first), and no single total order fits all 25 — the factor `x`
seems to be placed separately.

### `(-1)^r b^(-r)` does not merge in a product

```sh
wolframscript -code '(-1)^(2/3)*5^(-2/3)'   # (-1/5)^(2/3)
woxi eval '(-1)^(2/3)*5^(-2/3)'             # (-1)^(2/3)/5^(2/3)
```

`Times` merges `a^r b^r` but not a sign radical against a reciprocal one.
Wolframscript skips the merge when another radical is present
(`((-1)^(2/3)*2^(1/3))/5^(2/3)` stays), which the negative-base `Power` rule
mirrors (`(-8/5)^(2/3)` → `4*(-1/5)^(2/3)`).

### `Simplify` does not simplify function arguments

```sh
wolframscript -code 'Simplify[Sin[x^2 + 2 x + 1]]'   # Sin[(1 + x)^2]
woxi eval 'Simplify[Sin[x^2 + 2 x + 1]]'             # Sin[1 + 2*x + x^2]
```

`FullSimplify` does (`simplify_call_arguments`): every compound argument is
simplified and kept when the re-evaluated call gets strictly cheaper, so a
tie such as `f[6 - 5x + x^2]` keeps its argument, as in wolframscript.
`Simplify` has not been switched over.

### `Together` ignores an inexact exponent's sign

```sh
wolframscript -code 'ToString[{Together[E^(-0.5*t) + 1], Together[x^(-1.5) + 1]}, InputForm]'
# {(1 + E^(0.5*t))/E^(0.5*t), (1 + x^1.5)/x^1.5}
woxi eval '{Together[E^(-0.5*t) + 1], Together[x^(-1.5) + 1]}'
# {1 + E^(-0.5*t), 1 + x^(-1.5)}
```

An *exact* negative exponent is a denominator on both sides
(`Together[E^(-t) + E^t]` is `(1 + E^(2*t))/E^t` in each), and Woxi's
common-denominator arithmetic keeps the LCM of exponents that are rational
multiples of one symbol (`E^(-t) + E^(-2*t)` needs `E^(2*t)`, never
`E^(3*t)`). An inexact one is where they part: Woxi leaves it in the
numerator, since its exponent arithmetic is exact-rational. wolframscript
itself is not consistent about this — `Denominator[x^(-1.5)]` is `1` there
even though `Together[x^(-1.5) + 1]` puts `x^1.5` underneath.

### `Together` of an exponential sum sometimes factors the numerator in WL

```sh
wolframscript -code 'Together[1/2 E^(-t) - E^(-2 t) + 1/2 E^(-3 t)]'
# (-1 + E^t)^2/(2*E^(3*t))
woxi eval 'Together[1/2 E^(-t) - E^(-2 t) + 1/2 E^(-3 t)]'
# (1 - 2*E^t + E^(2*t))/(2*E^(3*t))
```

The same sum in a plain variable stays expanded in wolframscript
(`Together[1/(2x) - 1/x^2 + 1/(2x^3)]` is `(1 - 2*x + x^2)/(2*x^3)`), and
so does `Together[E^(-t) - 3 E^(-2 t) + 2 E^(-3 t)]`
(`(2 - 3*E^t + E^(2*t))/E^(3*t)`). The rule that picks the factored form is
not decoded. `Simplify` matches, through its exponential-regrouping candidate.

### Machine `Orthogonalize` differs in last digits

```sh
wolframscript -code 'InputForm[Orthogonalize[{{1., 2, 0}, {0, 1, 3}, {1, 0, 1}}]]'
# {{0.4472135954999579, 0.8944271909999159, 0.}, {-0.13187609467915742, 0.06593804733957871, 0.9890707100936806}, {0.8846517369293829, -0.44232586846469146, 0.14744195615489716}}
woxi eval 'InputForm[Orthogonalize[{{1., 2, 0}, {0, 1, 3}, {1, 0, 1}}]]'
# … 0.0659380473395787 …, -0.4423258684646914 …
```

Woxi runs Gram–Schmidt (twice for the default `Reorthogonalization`),
modified Gram–Schmidt or Householder QR in plain `f64`; wolframscript's
LAPACK-backed routines sum in another order, so a few coordinates differ in
the last place. Signs and zero vectors match.

### `TraditionalForm` orders the terms of a sum its own way

```sh
wolframscript -code 'ToBoxes[#, TraditionalForm] & /@ {1 + x + x^2, 3 Cos[x] + Sin[x], -x + y, Pi + x, a + b + c, x + y^2}'
# x^2 + x + 1, sin(x) + 3 cos(x), y - x, x + π, a + b + c, x + y^2
woxi eval 'ToBoxes[#, TraditionalForm] & /@ {1 + x + x^2, 3 Cos[x] + Sin[x], -x + y, Pi + x, a + b + c, x + y^2}'
# keeps the StandardForm order: 1 + x + x^2, 3 cos(x) + sin(x), -x + y, π + x, …
```

wolframscript puts a univariate polynomial in descending powers, numeric
constants last and a positive term first, yet leaves `a + b + c` and
`x + y^2` alone and puts `sin` before `cos`; no single rule fits all of
these. It matters wherever a TraditionalForm string is used as a key (a
control value saved as `ToString[f, TraditionalForm]`, as in the Newton's
Method Demonstration).

### `CirclePoints[n.]` differs in last digits

```sh
wolframscript -code 'InputForm[CirclePoints[4.]]'
# {{0.7071067811865476, -0.7071067811865475}, {0.7071067811865476, 0.7071067811865475}, {-0.7071067811865475, 0.7071067811865476}, {-0.7071067811865477, -0.7071067811865475}}
woxi eval 'InputForm[CirclePoints[4.]]'
# {{0.7071067811865475, -0.7071067811865475}, … every coordinate ±0.7071067811865475}
```

Woxi numericizes the exact points. wolframscript takes `Cos`/`Sin` of machine
angles starting at `-Pi/2 + Pi/n` in steps of `2 Pi/n`; a fused
multiply-add `k step + start` reproduces 97 of the 108 points for
`n = 8 … 16`, plain accumulation and `start + k step` fewer, so the exact
angle sequence is not decoded.

### `Together` does not pull a sign out of a numerator led by a negative kernel

```sh
wolframscript -code 'ToString[{Together[(-a^n + b)/z], Together[(-E^a + b)/z], Together[(-a + b)/z], Together[(-a^n + b)/2]}, InputForm]'
# {-((a^n - b)/z), -((-b + E^a)/z), (-a + b)/z, (-a^n + b)/2}
woxi eval '{Together[(-a^n + b)/z], Together[(-E^a + b)/z], Together[(-a + b)/z], Together[(-a^n + b)/2]}'
# {(-a^n + b)/z, (-E^a + b)/z, (-a + b)/z, (-a^n + b)/2}
```

With a non-numeric denominator, wolframscript makes the coefficient of the
numerator's leading transcendental kernel (`a^n`, `E^a`; not an algebraic
`Sqrt[a]`) positive and puts the `-1` outside; plain polynomial numerators
and purely numeric denominators are left alone. `(a^n - b^n)/z` stays put
while `(-a^n + b^n)/z` flips, so the first kernel in canonical order leads.
This is what makes `RSolve[{a[n+2] == q a[n+1] + s a[n], a[0] == 0,
a[1] == 1}, a[n], n]` come out as `(-(q - S)^n + (q + S)^n)/(2^n*S)`
instead of `-(((q - S)^n - (q + S)^n)/(2^n*S))`.

### A quotient with a symbolic negative exponent is split, not held

```sh
wolframscript -code 'ToString[{Cancel[(k/x)^(-a)], Simplify[(a*k^a*x^(-1 - a))/(k/x)^a]}, InputForm]'
# {(k/x)^(-a), (a*k^a*x^(-1 - a))/(k/x)^a}
woxi eval '{Cancel[(k/x)^(-a)], Simplify[(a*k^a*x^(-1 - a))/(k/x)^a]}'
# {x^a/k^a, a/x}
```

Woxi reads `(p/q)^(-a)` as `q^a/p^a`, which lets its cancellation see
through the power — the reason `HazardFunction[ParetoDistribution[k, a], x]`
reduces to `a/x` here and stays a ratio of powers there. Both forms are
correct; Woxi's is the simplified one.

### An antiderivative's common denominator is collected, not distributed

```sh
wolframscript -code 'ToString[Integrate[x^2/(2*x^2 + 1), x], InputForm]'
# x/2 - ArcTan[Sqrt[2]*x]/(2*Sqrt[2])
woxi eval 'Integrate[x^2/(2*x^2 + 1), x]'
# (x - ArcTan[Sqrt[2]*x]/Sqrt[2])/2
```

Same value, different common-denominator convention. wolframscript divides
over the rationals from the start; Woxi pseudo-divides over the integers and
takes the factor back out at the end, and `integrate_ast`'s simplify pass
re-collects it even when the rule distributes it. wolframscript is not
consistent about this either — it collects `Integrate[x^4/(3*x^2 + 1), x]`
into `(-3*x + 3*x^3 + Sqrt[3]*ArcTan[Sqrt[3]*x])/27` and distributes the
neighboring cases — so there is no rule here to copy.

The same convention shows up whenever the result is a `Plus` with a shared
numeric content: `Integrate[(2 + 2*x)/(-3 + 3*x - 5*x^2), x]` is
`-2*((13*ArcTan[…])/(5*Sqrt[51]) + Log[3 - 3*x + 5*x^2]/10)` there and
`(-26*ArcTan[…])/(5*Sqrt[51]) - Log[3 - 3*x + 5*x^2]/5` here.

Diff-fuzz seed 1794014818998938000 (2026-11-07) found the same outer
collection difference for
`Integrate[(5+3*x-2*x^2-5*x^3)/(3+4*x+2*x^2), x]`.
The shifted inverse-trig argument now matches `Sqrt[2]*(1+x)`, including
in the minimized reciprocal-quadratic case. The full result still collects
the polynomial, logarithmic, and inverse-trig terms over a common denominator,
while Wolfram displays separate terms.

Seed 1794021370602620000 also found this grouping difference for
`Integrate[(3+2*x+5*x^2+x^3)/(-5+4*x+4*x^2),x]`.
The logarithm argument now has Wolfram's sign; Woxi still collects the
polynomial, inverse-hyperbolic, and logarithmic terms over a common denominator.

Seed 1794025115685661000 found the same grouping convention with a cubic
denominator: `Integrate[(-1-3*x+2*x^2-x^3)/(5-2*x-x^2-2*x^3),x]`.
Wolfram collects all terms over `1240`, rationalizing the radical coefficient;
Woxi retains a half times a sum with smaller individual denominators.
The minimized `Integrate[-3/(-2*x-x^2-2*x^3),x]` instead differs by whether
the outer factor is `3` or `-3`, with all inner signs reversed.

Seed 1794027220383996000 adds
`Integrate[(-1+4*x+2*x^2)/(3+3*x-x^2-5*x^3),x]`: Wolfram
collects the inverse-tangent and logarithm terms over `420`, while Woxi
uses individual denominators. For
`Integrate[(-4-2*x-2*x^2)/(-4-5*x+2*x^2),x]`, Wolfram retains an
outer `-2` and Woxi an outer `1/2`, with compensating inner coefficients.
Wolfram verifies that differentiating either Woxi result recovers its
integrand exactly.

Diff-fuzz seed 9303 (2026-11-13) shows it with a monomial denominator:
`Integrate[(5 + 2 x)/(-2 x), x]` is `-x - (5*Log[x])/2` there and
`(-2*x - 5*Log[x])/2` here, yet both agree on
`Integrate[(1 + x^2)/(3 x), x]` = `(x^2/2 + Log[x])/3`.

### `Integrate[Sin[a*x + b], x]`: which shifts are angle-expanded

wolframscript writes the integral of a shifted `Sin`, `Cos`, `Sinh` or `Cosh`
with the angle-sum identities for some arguments and keeps `-Cos[u]/a` for
others. Woxi (`src/functions/integrate_angle_sum.rs`) follows it for the
regular cases, probed on 2026-12-24: every shift of a symbolic slope
(`a x - b`, `2 Pi k x + p`, `a^2 x + 1`), positive shifts of `x`, positive
integers minus `n x`, and `n x` plus symbolic terms without a numeric
coefficient. The remaining cases follow no known rule and keep their
argument in Woxi:

- Expanded by wolframscript only: `x - 2 y`, `2 x + 2 y`, `x - E`,
  `x - Sqrt[2]`, `x + y - z`, `-1 + x + y`, `b + x/a`.
- Kept by both: `x - y`, `x - y^2`, `x - Log[2]`, `1/2 - x`, `2 x + 1`,
  `2 x + 3 y`, `2 x + y/2`, `x/2 + y`, `1 + x/a`, `-b + x/a`,
  `Sqrt[a] x + b`, `a^b x + c`.
- A rational multiple of `Pi` in the shift comes back with powers of `-1`
  (`Sin[x + Pi/7]`), and a machine shift with complex machine coefficients
  (`Sin[x + 1.5]`).
- Kept arguments are sometimes factored: `Sin[2 x + 2]` gives
  `-1/2*Cos[2*(1 + x)]`, `Sin[x/2 + 1]` gives `-2*Cos[(2 + x)/2]`.

The substitution also divides the whole antiderivative by the slope where
wolframscript divides each term: `Integrate[Sec[2 x + 1]^3, x]` is
`(ArcTanh[Sin[1 + 2*x]]/2 + …)/2` in Woxi, `ArcTanh[Sin[1 + 2*x]]/4 + …/4`
in wolframscript. In `Integrate[Log[2*x + 3], x]` and
`Integrate[ArcTan[2*x + 1], x]` wolframscript expands the product and drops
the resulting constant.

### The rise of a step primitive is not simplified like WL's

`Integrate[g[x] UnitStep[x - r], x]` is `(G[x] - G[r]) UnitStep[x - r]` in
both, but WL writes the difference `G[x] - G[r]` in a simplified form that
Woxi does not reproduce: `(2*(-E^6 + E^(3*t))*UnitStep[-2 + t])/3` and
`((-1 + t^3)*UnitStep[-1 + t])/3` where Woxi gives
`((-2*E^6)/3 + (2*E^(3*t))/3)*UnitStep[-2 + t]` and
`(-1/3 + t^3/3)*UnitStep[-1 + t]` (yet both give `(-2 + t^2/2)*UnitStep[-2 + t]`
for `t UnitStep[t - 2]`). A step that opens to the left (`UnitStep[2 - t]`)
is written over a common denominator by WL. `DSolve` with such a forcing and
an initial condition returns WL's `UnitStep[2 - t]` piecewise form, while
Woxi's solution is the same function in `UnitStep[-2 + t]`. Woxi also orders
`UnitStep[t]*(1 - Cos[t])` where WL writes `(1 - Cos[t])*UnitStep[t]`.


### `Integrate[p[x]/(x + b), x]` collects the primitive over a common denominator

```sh
wolframscript -code 'Integrate[(1 + x^2)/(2 + x), x]'   # -6 - 2*x + x^2/2 + 5*Log[2 + x]
woxi eval 'Integrate[(1 + x^2)/(2 + x), x]'             # (-12 - 4*x + x^2 + 10*Log[2 + x])/2
wolframscript -code 'Integrate[(1 + x + x^2)/(1 + x), x]'   # -x + (1 + x)^2/2 + Log[1 + x]
woxi eval 'Integrate[(1 + x + x^2)/(1 + x), x]'             # (-1 + x^2 + 2*Log[1 + x])/2
```

Found by the differential fuzzer (2026-11-12). With a monic linear
denominator WL sometimes expands the substituted primitive and sometimes
keeps `(1 + x)^2/2`; the rule is not decoded. Non-monic denominators
(`(1 + x^2)/(2 + 3 x)`) conform.

### `Integrate` of an improper fraction over a non-monic denominator: common denominator or not

```sh
wolframscript -code 'Integrate[x^4/(3 x^2 + 1), x]'     # (-3*x + 3*x^3 + Sqrt[3]*ArcTan[Sqrt[3]*x])/27
woxi eval 'Integrate[x^4/(3 x^2 + 1), x]'               # -1/9*x + x^3/9 + ArcTan[Sqrt[3]*x]/(9*Sqrt[3])
wolframscript -code 'Integrate[(x^4 + x)/(3 x^3 - 3), x]' # (3*x^2 + 4*Sqrt[3]*ArcTan[(1 + 2*x)/Sqrt[3]] + 4*Log[1 - x] - 2*Log[1 + x + x^2])/18
wolframscript -code 'Integrate[x^5/(2 x^2 + 1), x]'     # (-3 - 4*x^2 + 4*x^4 + 2*Log[1 + 2*x^2])/32
```

Found by the differential fuzzer (2026-12-09, seed
1796826055619725000). For a denominator of degree two or more Woxi writes the reduced
coefficients term by term, as WL does for `x^4/(2 x^2 + 1)`,
`(1 + x^3)/(4 x^2 - 4 x)` or `(1 + x^3)/(3 x^2 + 3)`; the cases above keep
one common denominator in WL. Neither the LeafCount of the two forms nor
the pseudo-division scale decides it.

The same choice shows with a `RootSum` remainder (diff fuzzer, 2026-12-10,
seed 8080123): `Integrate[(x^3 + x)/(2 + x + 2 x^3), x]` is
`(x + RootSum[…])/2` in WL but `Integrate[(x^3 - 3 x)/(2 + x + 2 x^3), x]`
is `x/2 - RootSum[…]/2`; WL combines when the `RootSum` keeps a plus sign.
Woxi writes both term by term.

The diff fuzzer (2026-12-15, seed 1797303052619108000) found a partial
collection: `Integrate[x^3/(3 x^2 - 4 x + 5), x]` is
`(-58*ArcTan[(-2 + 3*x)/Sqrt[11]])/(27*Sqrt[11]) + (3*x*(8 + 3*x) + Log[5 - 4*x + 3*x^2])/54`.
WL collects the polynomial and the logarithm over `54` and keeps the
`ArcTan` term apart. `Integrate[x^3/(2 x^2 + x + 1), x]` collects all three
terms over `112`, with `28*(-1 + x)*x` factored. `x^2/(3 x^2 - 4 x + 5)`
stays term by term, and Woxi matches it.

### `Integrate` of a product of cosines uses the product-to-sum form

```sh
wolframscript -code 'Integrate[Cos[x y] Cos[x], x]'   # (-(Cos[x*y]*Sin[x]) + y*Cos[x]*Sin[x*y])/(-1 + y^2)
woxi eval 'Integrate[Cos[x y] Cos[x], x]'             # Sin[x*(-1 + y)]/(2*(-1 + y)) + Sin[x*(1 + y)]/(2*(1 + y))
wolframscript -code 'Integrate[Cos[x y] Sin[x], x]'   # (Cos[x]*Cos[x*y] + y*Sin[x]*Sin[x*y])/(-1 + y^2)
wolframscript -code 'Integrate[2 Cos[x] Sin[x y], x]' # (2*(y*Cos[x]*Cos[x*y] + Sin[x]*Sin[x*y]))/(1 - y^2)
```

The values are equal. WL uses the product-to-sum form (which Woxi
matches, angles collected and oriented as `x*(-2 + y)`) when the other
angle is `2 x` or `a x`: `Integrate[Cos[x y] Sin[2 x], x]`,
`Integrate[Cos[a x] Sin[b x], x]`. Only a unit coefficient of `x` takes
the `-1 + y^2` form; the rule is not decoded further. WL also keeps the
constant `2` of `Integrate[2 Sin[x] Cos[x] Cos[x y], x]` inside the sum,
which Woxi leaves as `2*(...)`, while `Integrate[Tan[x] Sin[2 x], x]` is
`2*(x/2 - Sin[2*x]/4)` in both. Products with a `Tan` factor
(`Integrate[Sin[x y] Tan[x], x]`, a `Hypergeometric2F1` sum in WL) stay
unevaluated.

### `Integrate` of other functions of a linear argument with a sum coefficient

```sh
wolframscript -code 'Integrate[Tan[x - x y], x]'        # Log[Cos[x - x*y]]/(-1 + y)
wolframscript -code 'Integrate[Sec[x - x y], x]'        # ArcCoth[Sin[x*(1 - y)]]/(1 - y)
wolframscript -code 'Integrate[Sin[x - x y]^2, x]'      # (2*x + Sin[2*x - 2*x*y]/(-1 + y))/4
wolframscript -code 'Integrate[Cosh[1 + x - x y], x]'   # (-((-1 + E^2)*Cosh[x*(-1 + y)]) + (1 + E^2)*Sinh[x*(-1 + y)])/(2*E*(-1 + y))
woxi eval 'Integrate[Tan[x - x y], x]'                  # -(Log[Cos[x - x*y]]/(1 - y))
```

Found by the differential fuzzer (2026-12-09, seed 3329531292584329383).
For `Sin`, `Cos`, `Exp`, and offset-free `Sinh`/`Cosh` of `b + c x`
with a sum `c`, Woxi writes the argument collected (`x*(-1 + y)`) and,
for the parity functions, oriented so the first symbolic term of `c`
is positive, as WL does. The other heads differ per function in WL:
`Tan` keeps the argument as written but orients the divisor, `Sec` and
`Tanh` collect without orienting, powers reduce to multiple angles,
and the hyperbolic pair with an offset expands into exponentials.

### `Simplify` does not pick the factored argument on a leaf-count tie

```sh
wolframscript -code 'Simplify[Sin[x + x y]]'   # Sin[x*(1 + y)]
wolframscript -code 'Simplify[f[x + x y]]'     # f[x + x*y]
woxi eval 'Simplify[Sin[x + x y]]'             # Sin[x + x*y]
wolframscript -code 'Simplify[f[x (1 + y)] - f[x + x y]]'  # 0
```

Woxi simplifies each function argument and keeps the result when it has
fewer leaves (`g[2 x + 2 y]` → `g[2*(x + y)]`), so differently written
equal arguments cancel when one of them shrinks. On a tie (`x + x y`
versus `x*(1 + y)`, both 5 leaves) WL factors inside `Sin` but not
inside an undefined `f`, and still cancels `f[x (1 + y)] - f[x + x y]`.

### `Decompose` picks the inner polynomial's sign by an undecoded rule

```sh
wolframscript -code 'Decompose[(x - 2 x^3)^3, x]'   # {-x^3, -x + 2*x^3}
woxi eval 'Decompose[(x - 2 x^3)^3, x]'             # {x^3, x - 2*x^3}
```

Found by the differential fuzzer (2026-11-12). With `h = 2 x^3 - x`,
`Decompose[Expand[g[h]], x]` returns `-x + 2 x^3` as the inner polynomial
for `g` = `y^3`, `-y^3`, `y + y^3`, `-y - y^3`, `y + 2 y^3`, and
`x - 2 x^3` for `y^2 + y^3`, `y + y^2`, `y^2 - y`, `y^5 + y^2` — and for
`2 y + y^3`, which breaks the "only odd powers keep the sign" pattern the
others suggest. Woxi makes the outer polynomial's highest odd-degree
coefficient positive, which matches every case with rational inner
coefficients in the tests but not this one. **Not reproducible** so far.

### `Integrate[1 + Tan[x]^2, x]` is integrated term by term

```sh
wolframscript -code 'Integrate[1 + Tan[x]^2, x]'   # Tan[x]
woxi eval 'Integrate[1 + Tan[x]^2, x]'             # x - ArcTan[Tan[x]] + Tan[x]
```

Found by the differential fuzzer (2026-11-12). WL recognizes `c + c Tan[u]^2`
(and `1 + Cot[x]^2`, `1 - Tanh[x]^2`) as a derivative, also inside a larger
sum (`1 + Tan[x]^2 + Cos[x]` gives `Sin[x] + Tan[x]`) — but not next to a
polynomial term: `x + 1 + Tan[x]^2` gives `x + x^2/2 - ArcTan[Tan[x]] +
Tan[x]` in both engines.

### High powers of Sin and Cos: one common denominator or one per term

```sh
wolframscript -code 'Integrate[Sin[x]^60, x]'   # (9690712164777231700912800*x - … + …*Sin[120*x])/…
woxi eval 'Integrate[Sin[x]^60, x]'             # (7391536347803839*x)/72057594037927936 - …

wolframscript -code 'TrigReduce[Cos[x]^74]'     # c0 + c1*Cos[2*x] + … (each over its own denominator)
woxi eval 'TrigReduce[Cos[x]^74]'               # (… + Cos[74*x])/9444732965739290427392
```

Both results are correct and differ only in how the coefficients share a
denominator. From some power on, WL's `Integrate` of `Sin[a x]^n` or
`Cos[a x]^n` puts the whole antiderivative over one common denominator. Up
to that power, it gives each term its own denominator, as Woxi always does.
WL switches from `n = 46` for even `n` and from `n = 55` for odd `n`.
`TrigReduce` does the reverse. From total degree 74 on (`Cos[x]^74`,
`Cos[x]^20 Sin[x]^54`), WL drops the common denominator that Woxi keeps.
`Cos[x]^37 Sin[x]^37` keeps it, because it reduces to `Sin[2 x]^37`. Neither
rule has been decoded.

### `Integrate[Log[Sin[x]], …]` is unimplemented

```sh
wolframscript -code 'ToString[Integrate[Log[Sin[x]], {x, 0, 1}], InputForm]'
# (-1/12*I)*(6 + (-6 + Pi)*Pi - (12*I)*Log[2] - 6*PolyLog[2, E^(2*I)])
woxi eval 'Integrate[Log[Sin[x]], {x, 0, 1}]'
# Integrate[Log[Sin[x]], {x, 0, 1}]
```

The antiderivatives are known:

```wolfram
Integrate[Log[Sin[x]], x] ==
  -(x*Log[1 - E^((2*I)*x)]) + x*Log[Sin[x]] + (I/2)*(x^2 + PolyLog[2, E^((2*I)*x)])
Integrate[Log[Cos[x]], x] ==
  (I/2)*x^2 - x*Log[1 + E^((2*I)*x)] + x*Log[Cos[x]] + (I/2)*PolyLog[2, -E^((2*I)*x)]
```

The limit at `x -> 0` contributes `I Pi^2/12`. The blocker is not the value but
the printed form: WL's answer is `Simplify`-collected, and Woxi does not land
on that grouping.

### `Integrate[Sqrt[a ± x^2], x]` stays unevaluated

The antiderivative exists in Woxi already (the definite path uses it), and the
values verify — but the printer reorders `x*Sqrt[1-x^2]` to `Sqrt[1-x^2]*x`
whenever the radical contains the integration variable, and the `Plus` term
order flips too. WL keeps `(x*Sqrt[1-x^2] + ArcSin[x])/2`.

### Irreducible-quartic rational integrals

`Integrate[1/(1+x^4), x]` and its family stay unevaluated: the integrator does
not partial-fraction over quadratics, and WL's output uses ArcTan-reflection
forms (`ArcTan[2/x]` against `ArcTan[x/2]`) that would diverge anyway.

Also still unevaluated: `Integrate[x Log[x]^2, x]`, and
`Integrate[Log[3 x], {x, 1, 2}]` gives `-1 - Log[3] + 2 Log[6]` where WL
combines to `-1 + Log[12]`.

### `Integrate` under assumptions

`Integrate[Exp[-x t], {t, 0, Infinity}, Assumptions -> x > 0]` gives
`x^(-1) - 1/(E^(Infinity*x)*x)` instead of `1/x` — the boundary is an infinite
limit, not a refinement target. Without assumptions
`Integrate[x^n, {x, 0, 1}]` is `(1+n)^(-1) - 0^(1+n)/(1+n)` where WL emits
`ConditionalExpression[(1+n)^-1, Re[n] > -1]`, a form Woxi does not build.
`Sin[a x]/x` and one-sided `1/x^p` improper integrals stay unevaluated.
The Gaussian `Integrate[Exp[-a x^2], {x, -Infinity, Infinity}]` gives
`Sqrt[Pi/a]` against WL's `Sqrt[Pi]/Sqrt[a]`.

### `LaplaceTransform[t^n f(t), t, s]` is unimplemented

The rule `L[t^n f] = (-1)^n d^n/ds^n L[f]` is straightforward and the values
come out right, but WL canonicalizes an even power of a binomial by flipping
the base sign — `(s-a)^(-2)` prints as `(a-s)^(-2)` — keeps `(-1+s^2)^2` where
Woxi factors, and leaves an un-combined sum after the derivative. Plain
`Sin`/`Cos`/`Exp`/`t^n` transforms all match, as does the s-shifting theorem
`L[E^(c t) g(t)]`; `Cosh`/`Sinh` integrands are excluded from the shift because
WL canonicalizes the resulting difference-of-squares denominator inconsistently
(factored for `Cosh`, expanded for `Sinh`).

### `InverseLaplaceTransform` of a complex-pole rational function

A proper rational function with exact coefficients is inverted exactly, off
its partial-fraction decomposition, and the residue sum is regrouped as
`E^(k_min t)` times a polynomial in `E^t` — which reproduces WL for real
poles (`1/((s+1)(s+2)(s+3))` → `(-1 + E^t)^2/(2 E^(3 t))`, repeated poles
included). A **complex-conjugate pole pair** diverges in form only: Woxi
returns the real damped oscillation, WL a sum of complex exponentials.

```sh
wolframscript -code 'InverseLaplaceTransform[1/(s^3 + 2 s^2 + 5 s), s, t]'
# 1/5 + ((I/20)*((-1 + 2*I) + (1 + 2*I)*E^((4*I)*t)))/E^((1 + 2*I)*t)
woxi eval 'InverseLaplaceTransform[1/(s^3 + 2 s^2 + 5 s), s, t]'
# -1/10*(-2*E^t + 2*Cos[2*t] + Sin[2*t])/E^t
```

Both are the same function (`1/5 - E^-t (Cos[2t]/5 + Sin[2t]/10)`). WL's
choice is its `Simplify` acting on complex residues, and it is not
consistent — `(s+2)/((s+1)(s^2+4))` comes back in the real `Cos`/`Sin`
form, `1/(s^2+2 s+5)` in the complex-exponential one. `Simplify` on the
same input agrees with WL, so the divergence is in what each side feeds it.
A real-pole numerator can also land on a different-but-tied form:
`s/((s+1)(s+2)(s+3))` factors the polynomial in `E^t` where WL keeps it
expanded (both cost the same by WL's own `SimplifyCount`).

An improper fraction's `DiracDelta` derivative term also sorts differently
inside the `Plus`: `InverseLaplaceTransform[s^2/(s+1), s, t]` is
`Derivative[1][DiracDelta][t] + E^(-t) - DiracDelta[t]` where WL puts the
`Derivative` term last. Same terms, canonical-order divergence for a
curried head.

### `Fourier*Series`: forms of the coefficients

`FourierSeries`, `FourierTrigSeries`, `FourierSinSeries` and
`FourierCosSeries` agree with wolframscript on 124 of 142 probes
(2026-12-24). The rest are equal but written differently, since each
coefficient goes through `Simplify`:

- `FourierSinSeries[x^2, x, 3]` has `(-8/Pi + 2*Pi)*Sin[x]`, Woxi
  `(2*(-4 + Pi^2)*Sin[x])/Pi`; `FourierTrigSeries[x^3, x, 3]` has
  `((3 - 2*Pi^2)*Sin[2*x])/2`, Woxi `(3/2 - Pi^2)*Sin[2*x]`.
- The coefficients of `E^x` are written with `Sinh[Pi]`.

A series in several variables (`FourierSeries[x y, {x, y}, {1, 1}]`) stays
unevaluated, and so does one of a function with a non-integrable pole:
`FourierSeries[Tan[x], x, 1]` is `0` in wolframscript.

### `Simplify` expands a numerator WL keeps factored per coefficient

```sh
# Simplify[InterpolatingPolynomial[{{0,1},…,{5,q},…,{10,321}}, x]]
wolframscript   # (14400 + 5760*(-10831 + 126*q)*x - … - (-86 + q)*x^10)/14400
woxi eval       # (14400 - 62386560*x + 725760*q*x + … - q*x^10)/14400
```

Same value and same common denominator, but WL pulls the repeated linear
factor `(-86 + q)` out of each coefficient where Woxi leaves the numerator
expanded. `Factor` on the same input returns the expanded form too, so the
missing step is recognizing a shared factor across coefficients rather than
anything about `Simplify` itself.

### `Factor` with `GaussianIntegers`, `Extension` or `Trig`

`GaussianIntegers -> True` (and `Extension -> I` or `Extension -> Sqrt[d]`)
factors univariate rational polynomials whose irreducible factors over Q are
monic; non-monic splitting factors, multivariate input, other extensions
(several generators such as `{Sqrt[3], I}`, higher-degree algebraic numbers,
`Automatic`) and `Trig` stay unevaluated. `FactorList` takes only the
Gaussian option: its sign convention over `Q(Sqrt[d])` is unverified. `IrreduciblePolynomialQ` ignores the options. Composite-modulus `LinearSolve`, n-ary modular
`PolynomialLCM` and composite-modulus `GroebnerBasis` are also left
unevaluated (prime moduli work).

### `PolynomialGCD` is wrong for multivariate input

```sh
wolframscript -code 'PolynomialGCD[x*y, y]'   # y
woxi eval 'PolynomialGCD[x*y, y]'             # 1

wolframscript -code 'PolynomialGCD[2 x y, x^2]'  # x
woxi eval 'PolynomialGCD[2 x y, x^2]'            # 2*x*y
```

The third argument of the 3-argument form is effectively ignored. Multivariate
GCD needs a real algorithm (subresultant PRS over a polynomial ring, or a
modular method); the current implementation is univariate only. This blocks
multivariate `SquareFreeQ`, which stays unevaluated for the same reason.

### `Apart` residues

Two shapes remain: a missing polynomial division when the leading denominator
coefficient is negative (`1/4 + (9+17x+23x^2)/(4*(3-5x-3x^2+4x^3))`), and a
`0 + expr` artifact when the polynomial quotient is zero.

### `PartialFractions` is unimplemented

WL's `PartialFractions[expr, x]` (unlike `Apart`) always splits to **linear**
factors over the algebraic closure, so an irreducible quadratic produces
`(-1)^(1/3)`, `Sqrt` and three-argument `Root` coefficient forms. Only the
rational-factorable case coincides with `Apart`. Matching the coefficient forms
needs the roots-of-unity and `Root` display pipeline.

### `Series[x!, {x, 0, n}]` coefficient form is order dependent

The `x^2` coefficient is WL-canonical `(6*EulerGamma^2 + Pi^2)/12` when it is
the last one and re-folds to `(EulerGamma^2 + Pi^2/6)/2` once it becomes
interior; the `x^3` coefficient diverges similarly. Value correct, form only.

### Symbolic `Sum` and `Product`: forms and open cases

`src/functions/symbolic_sums.rs` closes geometric, arithmetic-geometric,
trigonometric, rational and factorial summands. Equal in value but printed
differently:

| Input | wolframscript | Woxi |
| --- | --- | --- |
| `Sum[1/(k^2-1), {k,2,n}]` | `(-2 - n + 3*n^2)/(4*n*(1 + n))` | `((-1 + n)*(2 + 3*n))/(4*n*(1 + n))` |
| `Sum[(2/3)^k, {k,0,n}]` | `(-2 + 3^(1 + n)/2^n)/(3/2)^n` | `-3*(-1 + (2/3)^(1 + n))` |
| `Sum[k x^k, {k,1,n}]` | `(x + x^(1 + n)*(-1 - n + n*x))/(1 - x)^2` | the form from 0 |
| `Sum[r^k, {k,2,n}]` | `-((r*(r - r^n))/(-1 + r))` | `(r*(-r + r^n))/(-1 + r)` |
| `Sum[Cos[(2k+1) x], {k,0,n}]` | `(Csc[x]*Sin[2*(1 + n)*x])/2` | `Cos[x + n*x]*Csc[x]*Sin[x + n*x]` |
| `Sum[1/((k+1)(k+3)), {k,1,n}]` | `(5 - 6*((2 + n)^(-1) + (3 + n)^(-1)))/12` | one fraction |
| `Sum[1/((2k+1)(2k+3)), {k,0,n}]` | `1/2 - 1/(2*(3 + 2*n))` | `(1 + n)/(3 + 2*n)` |
| `Sum[(k+2)/(k(k+1)), {k,1,n}]` | `n/(1 + n) + HarmonicNumber[n]` | `1 - (1 + n)^(-1) + …` |
| `Sum[1/(2k-1), {k,1,n}]` | `HarmonicNumber[(-1 + 2*n)/2]/2 + Log[2]` | `(EulerGamma + PolyGamma[0, 1/2 + n])/2 + Log[2]` |
| `Sum[1/(n(2n-1)), {n,1,Infinity}]` | `Log[4]` | `2*Log[2]` |
| `Product[2k+1, {k,0,n}]` | `(1 + 2*n)!/(2^n*n!)` | `(2^(1 + n)*Gamma[3/2 + n])/Sqrt[Pi]` |
| `Product[1-x^2/(k^2 Pi^2), {k,1,Infinity}]` | `Sinc[x]` | `Sin[x]/x` |

Still unevaluated in Woxi: `Sum[k^2 2^k, {k,1,n}]` (`HarmonicNumber[n, -2, 2]`),
`Sum[(-1)^k k^2, {k,0,n}]`, `Sum[k!, {k,1,n}]`, `Sum[1/k!, {k,0,n}]`,
`Sum[Log[1+1/k], {k,1,n}]`, `Sum[Binomial[n,k]/(k+1), {k,0,n}]`,
`Sum[Binomial[2k,k]/4^k, {k,0,n}]`, `Sum[k Sin[k x], {k,1,n}]`,
`Sum[2^k Sin[k x], {k,0,n}]`, `Sum[1/(2k-1)^2, {k,1,n}]`,
`Sum[1/(k^2+1), {k,1,n}]`, infinite sums over an irreducible denominator other
than `a k^2 + b` (`1/(k^2+k+1)`, `1/(k^4+1)`, `1/(k^3+k)`),
`Product[k^2+1, {k,1,n}]`, `Product[Sin[k], {k,1,n}]` and
`Product[1+x^(2^k), {k,0,Infinity}]`.

### `Sum` of a reciprocal linear term: numeric shifts and coefficients

`Sum[1/(c k + a), {k, lo, hi}]` closes to the `PolyGamma` difference only for
a shift `a/c` that is not a rational number. With a rational shift WL mixes
`HarmonicNumber`, `EulerGamma` and `Log[2]` in ways that depend on the bounds
(`Sum[1/(k+2), {k, 1, n}]` = `-3/2 + HarmonicNumber[2 + n]`, but
`Sum[1/(k-2), {k, 3, n}]` = `EulerGamma + PolyGamma[0, -1 + n]`), and Woxi
leaves those unevaluated. A constant numerator keeps Woxi's linearity form:
WL gives `-3*(PolyGamma[0, 1 + a] - PolyGamma[0, 1 + a + m])` for
`Sum[3/(k + a), {k, 1, m}]` and distributes a symbolic one
(`-(x*PolyGamma[0, 1 + a]) + x*PolyGamma[0, 1 + a + m]`), where Woxi writes
`3*(…)` and `x*(…)`.

### Infinite-sum gaps

- Rational sums whose residues do not cancel per class have transcendental
  values Woxi cannot produce: `Sum[1/(9n^2-1)]` = `(9 - Sqrt[3] Pi)/18`,
  `Sum[1/(n(2n-1))]` = `Log[4]`. Needs `PolyGamma` at rational arguments.
- `PolyLog` sums with `n^k`, k ≥ 2: `Sum[1/(2^k k^2)]` = `Pi^2/12 - Log[2]^2/2`.
- Divergence messages: `Sum[2^n/n]` and `Sum[1/(n Log[n])]` are silent in Woxi
  where WL reports. WL's own boundary is inconsistent here (bare `2^n` silent,
  `2^n/n` messaged).
- `Product[R(n), {n, n0, Infinity}]` handles integer roots only; rational roots
  (`Product[1-1/(4n^2)]` = `2/Pi`) would need `Gamma` at half-integers.

### `Sum`/`Product` unevaluated echoes keep the source order

`Product[-n, …]` echoes as `0 - n` (a parse artifact) and Woxi keeps the source
`Plus` order (`n+2`) where WL canonicalizes the held body (`2+n`).

### `Attributes` of autoloaded symbols and of a few holding heads

```sh
wolframscript -code 'Attributes[Plot]'    # {Protected, ReadProtected}
woxi eval 'Attributes[Plot]'              # {HoldAll, Protected, ReadProtected}

wolframscript -code 'Attributes[Lookup]'  # {HoldAll, Protected}
woxi eval 'Attributes[Lookup]'            # {Protected}
```

Woxi takes the informational attributes of every `System`` symbol
(`Protected`, `ReadProtected`, `Locked`, `Constant`, `NonThreadable`) and
the missing `Listable`, `NumericFunction`, `Flat`, `OneIdentity`,
`Orderless` and `NHold*` ones from `src/evaluator/builtin_attributes.txt`.
That file is generated from a fresh kernel by
`scripts/builtin_attributes.wls`. Two kinds of difference remain:

- A symbol whose definition autoloads (`Plot` and the other plots,
  `Defer`, `DynamicModule`, the `Confirm` family, `AiryAiZero`,
  `DigitCount`) shows only `{Protected, ReadProtected}` in a fresh kernel
  and gains its attributes when it is first used. Woxi always shows the
  loaded attributes, because its evaluator applies them from the first
  call, as wolframscript's does. The table's third column records them
  (with `Listable`, `NumericFunction`, `Flat`, `OneIdentity`, `Orderless`
  and `NHold*` taken for every autoload stub, so `NumberExpand` and
  `Transliterate` thread).
- Woxi's implementations of `Lookup`, `Check`, `CheckAbort`, `Once`,
  `Refresh`, `Reap`, `Inactive`, `ForAll`, `Exists`, `NSum`,
  `ImplicitRegion`, `ParametricRegion`, `Quantity` and a few others are
  written to receive evaluated arguments, so these heads lack wolframscript's
  `HoldAll`, `HoldFirst` or `HoldRest`. A few heads that thread or are numeric
  in wolframscript without the attribute (`NextPrime`, `DigitSum`,
  `ProductLog`, `BitAnd`) carry `Listable` or `NumericFunction` in Woxi.

### Parametric limits may take the other branch of the condition

```sh
wolframscript -code 'Limit[x^n, n -> Infinity]'
# ConditionalExpression[0, Log[x] < 0]
woxi eval 'Limit[x^n, n -> Infinity]'
# ConditionalExpression[Infinity, Log[x] > 0]
```

When the limit depends on the sign of an expression in the parameters, both
return one branch under a condition. Woxi takes the sign that all parameters
just above 1 give; which one wolframscript takes is not known in every case
(it differs for `x^n`, `b^t/c^t` and `E^((a - b c) t)`). Where reality alone
decides, WL writes the rate into the condition too: `Limit[E^(-s^2 t),
t -> Infinity]` is `ConditionalExpression[0, Element[s^2 | s, Reals]]`, in Woxi
`Element[s, Reals]`. `Limit[E^((1 - s^2) t), t -> Infinity]` has
`s < -1 || s > 1`, in WL `s > 1 || s < -1`.

### A rule below the minimum argument count is an option

```sh
wolframscript -code 'RelationGraph[x -> 1]'
# RelationGraph::argt: RelationGraph called with 0 arguments; 2 or 3 …
woxi eval 'RelationGraph[x -> 1]'
# RelationGraph::argtu: RelationGraph called with 1 argument; 2 or 3 …
```

A function that takes options does not count a trailing rule as an
argument, even when that leaves it short of the minimum. Woxi counts such a
rule as an argument, because for other functions (`ReplaceAll`-style ones,
data rules) a rule is positional. Telling the two apart needs a list of the
heads that never take a rule argument.

### `Residue` and `Simplify` around Gamma poles

A `Gamma` pole model multiplied by another pole at a non-zero point —
`Residue[Gamma[z]/(z+1), {z, -1}]`, WL `-1 + EulerGamma` — is refused rather
than risk the `Simplify` slowness above.

### `RSolve` first-order linear inhomogeneous

`RSolve[a[n] == c a[n-1] + d && a[k0] == v0, a[n], n]` with constant `c ≠ 1`
returns unevaluated. The closed form is trivial; WL's *display* varies
case by case through power folding, with no clean subset:

| recurrence | wolframscript |
| --- | --- |
| c=2, d=1, a[0]=2 | `-1 + 3*2^n` |
| c=2, d=1, a[0]=3 | `-1 + 2^(2 + n)` (the coefficient folded into the exponent) |
| c=2, d=1, a[0]=4 | `-1 + 5*2^n` |
| c=2, d=5, a[0]=0 | `5*(-1 + 2^n)` (common factor pulled out) |
| c=3, d=2, a[0]=5 | `-1 + 2*3^(1 + n)` (partial fold) |
| c=5, d=3, a[0]=10 | `(-3 + 43*5^n)/4` |

`RSolve` of the logistic map at r=2 is deliberately left unevaluated for the
same reason: WL displays an internally rewritten rational form
(`(-2^2^(1+n) + 5^2^n)/(2*5^2^n)`) rather than the clean `(1 - (1-2c)^2^n)/2`.

### `Casoratian` is unimplemented

The semantics are fully decoded, but every form needs exponential collapse
Woxi's `Simplify` lacks (`{2^n, 3^n}` → `6^n`, `{n!, 2^n}` → a Gamma form,
`{Sin[n], Cos[n]}` → `-Sin[1]`), and WL is internally inconsistent
(`{2^n,3^n,5^n}` → `5^n*6^(1+n)`, not `6*30^n`). Only the first-order-system
form (`Det[A]^n`) is form-stable.

### `FindGeneratingFunction` is unimplemented

Not a clean rational fit: `{1,1,1,1,1}` gives a Padé artifact, `{1×7}` and
`{1×10}` give *different families* of answer, and the display switches between
raw power and `Together` form. **Not reproducible.**

### `MultipleZeta` reduction

WL reduces multiple zeta values through at least weight 8 using
`MultipleZeta[{5,3}]` as a basis element. Depth 1, leading 1 and the empty
argument are easy; matching the reduction extent needs full MZV datamine
tables.

### A coupled ODE system is solved numerically, so its constants are inexact

`DSolve[{eq1, …}, {y1[t], …}, t]` eliminates the system with an operator
determinant and finds the characteristic roots in machine floating point,
recovering exact-looking coefficients (`1/2`, `Sqrt[3]`) from them at the
end. For a *first-order homogeneous* system the answer is re-parametrized
to `Y(t) = MatrixExp[A·t]·C` — wolframscript's basis, in which `C[k]` is the
initial value of the k-th variable — and matches it term for term, secular
`t·E^(λt)` terms for defective systems included. Three shapes still differ:

- Coefficients that are not a small rational or the square root of one stay
  as machine reals, and a radical that both a numerator and a denominator
  carry is not canceled (`(Sqrt[3]*E^(2*t) − …)/(3*Sqrt[3]*E^t)` where WL
  writes `(E^((3*t)/2) − …)/(3*E^(t/2))`).
- A system with inexact coefficients (a Foucault-pendulum-style rotational
  coupling with a `0.1` rate) gets a clean trigonometric answer here. WL's
  own is an unsimplified tangle of `4.4*^-17`-scale complex noise, so there
  is no form to match.
- A system with nonzero constant forcing gets its constant particular
  solution (a polynomial one when the characteristic root 0 makes `M(0)`
  singular, as for a charged particle in crossed fields) plus the
  eigenvector basis, where WL emits an unsimplified variation-of-parameters
  expression in its `MatrixExp` basis.
- A higher-order homogeneous system uses the eigenvector basis too; WL's
  constants are the initial values of `y1, y1', …, y2, …` in that order.

### Second-order PDEs with a lower-order term

`DSolve[u_xx + u_y == 0]` (the heat equation) is unevaluated; WL falls back to
a *particular* solution with `C[1] … C[8]` after `DSolve::lpdeprtclr`. With
`a == 0` or `c == 0` WL also writes the characteristics unnormalized
(`C[1][x - y] + C[2][x]`) rather than as `λ x + y`.

### `DSolve` gaps met by Demonstrations

- Euler–Cauchy equations (`x^2 y''[x] + x y'[x] + c y[x] == 0`) stay
  unevaluated, even with numeric `c`; WL gives
  `C[1] Cos[Sqrt[c] Log[x]] + C[2] Sin[Sqrt[c] Log[x]]`, and for a two-point
  eigenvalue problem (`y'[1] == 0`, `y'[2] == 0`) a `Piecewise` over
  `Element[K[1], Integers]` (ASturmLiouvilleEigenvalueProblem).
- The whole-line initial value problem of the heat equation
  (`DSolve[{D[c[t, x], t] == d D[c[t, x], x, x] - k c[t, x], c[0, x] ==
  Exp[-a x^2]}, c[t, x], {t, x}]`) stays unevaluated; WL convolves with the
  heat kernel (OneDimensionalDiffusionOfAcetylcholineInTheSynapticCleft).
- With conditions, WL brings the solution over a common denominator
  (`DSolve[{y''[x] + 4 y[x] == 0, y'[0] == 1}, y[x], x]` is
  `(2 C[1] Cos[2 x] + Sin[2 x])/2`); Woxi leaves it as a sum
  (`C[1] Cos[2 x] + Sin[2 x]/2`).
- A condition combining values at a point (`y[0] + y'[0] == 1`) is not
  recognized.

### `NDSolve`'s PDE branch is 1-D

PDEs first order in one variable and one-dimensional in the other solve by
the method of lines (`src/functions/ode_ast/pde_mol.rs`): `"DifferenceOrder"`
4 stencils on a uniform grid (sized from the initial profiles, honoring
`"MinPoints"`/`"MaxPoints"`), Rodas4 in time. Coupled systems, several time
derivatives in one equation, evolution coefficients that vanish at a wall,
any boundary condition form (Dirichlet, Neumann, Robin, coupled fluxes,
`DirichletCondition`, `NeumannValue`), a missing condition
(`NDSolve::bcart`, one-sided equation as in WL) and periodic ends with up to
fourth space derivatives (Kuramoto–Sivashinsky) are covered. Remaining
differences:

- WL's default grid is adaptive and sometimes coarse: for the
  RadialAndAxialVariationsInANonisothermalTubularReactor Demonstration WL's
  default gives `T[1, 0.015] == 381.96`, its own converged value
  (`"MinPoints" -> 51` or more) is 374.75, and Woxi gives 374.75. The grid
  coordinates (`"Coordinates"`) never match WL's.
- A steep initial profile of tiny amplitude that meets a flux condition
  only in the continuum is not resolved by WL's coarse default grid, and
  WL's solution keeps the *discrete* boundary flux of the initial profile
  instead of the prescribed one. For `D[u[t, x], t] == D[u[t, x], x, x]`
  with `Derivative[0, 1][u][t, 0] == -1`, `Derivative[0, 1][u][t, 1] == 0`
  and `u[0, x] == Exp[-1000 x]/1000`, the exact solution grows like
  `t + x^2/2 - x + 1/3` (Woxi: `u[25, 0.5] == 24.958`,
  `u[100, 0.5] == 99.958`), while WL's grows about 18 times slower
  (≈ 1.33 at `t == 25`, ≈ 5.44 at `t == 99.7`, read off the stored
  snapshots of the TransientHeatConductionWithNoSteadyState
  Demonstration, whose `PlotRange -> {0, 10}` therefore shows a curve in
  WL and none in Woxi). Woxi instead makes the boundary values consistent
  with the conditions before integrating.
- `NeumannValue` problems are solved by the same finite differences, not
  WL's finite elements; values agree to 3–5 digits except in thin early
  boundary layers.
- Stationary problems on a rectangle (second derivatives in both
  variables, or first order in a variable with conditions at both of its
  ends: counter-current flow) are solved by second-order finite differences
  and Newton iterations, not WL's finite elements. ParallelPlateHeatExchanger
  agrees to 4 digits. For CountercurrentFlowHemodialyzer WL's own answer
  does not converge (`Cb[10, 0.006]` is 0.506 by default, 0.341 and 0.343
  with `"MaxCellMeasure"` 0.0005 and 0.0001; Woxi gives 0.407, stable
  under grid refinement), and on the line `r == 0`, where the equation's
  `1/(r + 10^-6)` regularization is singular, Woxi's values exceed 1.
- Two space dimensions plus time (`NDSolve[eqns, u, {x, …}, {y, …}, {t,
  …}]`) is covered for one unknown on a rectangle
  (`src/functions/ode_ast/pde_mol2d.rs`): second-order finite differences
  on a 32 × 32 cell-centered grid, Dirichlet, `NeumannValue` (affine in
  the unknown) or zero-flux edges, Rodas4 in time. Values agree with the
  exact solutions to 3–4 digits (the convectively cooled finite cylinder
  of UnsteadyStateHeatConductionInACylinder: center temperature 0.69262
  vs. 0.69274 at `τ == 0.15`), but are not WL's finite element numbers,
  and the solution is a grid `InterpolatingFunction`, not a mesh one.
  Coupled systems (SpatioTemporalEpidemicSpread), mixed derivatives
  `u_xy` and non-rectangular regions (StokesFlowInContainerWithConcaveBottom)
  are not covered.
- A second variable the equations never differentiate in
  (`NDSolve[{D[z[t, s], t, t] == …, z[0, s] == s, …}, z, {t, …}, {s, …}]`)
  is a parameter: the ODEs of a uniform grid of its values (51 points or
  more, sized like a space grid from the initial profiles) are integrated
  as one system (`src/functions/ode_ast/param_family.rs`). WL's grid in the
  parameter differs, so values between grid points do, visibly once the
  family is chaotic
  (SensitiveDependenceOnInitialConditionsInASimpleThreeBodyProb).
- A `DirichletCondition` written inside an equation's right-hand side
  (`D[u[x, t], t] == … + DirichletCondition[…]`) stays unevaluated; WL fails
  on it too (`NDSolveValue::fempsf`).

A second-order-in-time
(hyperbolic/wave) evolution equation — `D[u[t,x],t,t] == …`, needing an
extra initial *velocity* condition `D[u,t][t0,x] == g[x]` alongside the
ordinary initial value — is order-reduced to the first-order system
`D[u,t] == v`, `D[v,t] == w` and solved the same way, even when the
right-hand side itself contains an implicit/mixed derivative of the unknown
(e.g. `D[u[t,x],x,x,t,t]`): the acceleration field `w` is eliminated by a
tridiagonal solve each method-of-lines step rather than an explicit
formula, so long as the right-hand side is linear in it. This is what a
Wolfram Demonstration like
[*A Passive Cochlear Model*](https://demonstrations.wolfram.com/APassiveCochlearModel/)
needs. The hyperbolic branch only supports a single dependent function.

On the symbolic side `DSolve` recognizes three first-order two-variable PDE
shapes; Laplace, which WL solves as `C[1][I x + y] + C[2][-I x + y]`, is not
among them.

`NDSolve`'s DAE support handles index-1 constraints: those that solve
explicitly for an unknown are eliminated, and the remaining derivative-free
equations are solved together by Newton iteration when they are as many as
the never-differentiated unknowns they mention; ones affine in those unknowns
are solved with the highest derivatives instead. Index-2 constraints (all of
whose unknowns are differentiated elsewhere, a bubble point fixing a
differentiated stage temperature) are reduced by dummy derivatives: the
constraint is differentiated, one of its unknowns is solved from the original
constraint at every step (in closed form when that is small, else by Newton
iteration) and its derivative becomes an algebraic unknown. Systems not linear
in their highest derivatives are not reduced. The one exception is a
system whose algebraic equations leave a single degree of freedom, closed by
first-order derivative equations (a unit-speed condition): it is traced as an
implicit curve by arclength continuation, and ends early where the curve
leaves the region the equations are defined on.

Woxi does not compute consistent initial values: it takes the given ones as
they are, so a DAE started off its constraints differs from WL's from the
start. Only a given initial derivative of an unknown's full differential
order is checked: it is replaced by the value the system determines, with
`NDSolve::ivres` when the two differ. A condition on a function eliminated by
a constraint is dropped without that check (WL reports `ivres` for
`{y'[t] == x[t], x[t] == y[t], y[0] == 1, x'[0] == 3}`, Woxi is silent), and
an over-specified pure ODE stays unevaluated without WL's `NDSolve::ndnco`.

### `NDSolve` of a distillation-column DAE

Housam Binous's distillation Demonstrations (holdup balances, energy balances
`h[i]'[t]` that differentiate the stage temperatures, bubble-point
constraints, flows `L[t]`, `V[t]` that only appear algebraically) now
integrate with the stiff Rosenbrock method and the dummy-derivative index
reduction, matching wolframscript to 1e-7 (DistillationOfAnEthanolWaterMixture,
DistillationOfATernaryIdealMixture, DynamicSimulationOfABinaryDistillation).

The Francis-weir columns match too, once a flow solved in terms of another
tray's accumulation (`L[t] == B[t] + N'[t]`) is kept out of the weir formula's
power.

MulticomponentDistillationColumn (variable holdups from the Francis formula,
benzene/toluene/p-xylene) integrates but drifts from wolframscript right
away: at t = 0.01 `x[1][5]` is 0.207 against 0.224 and `V[5]` is 178 against
168, and by t = 5 the stage temperatures are 15 K off. `V[5]` at t = 0 already
reads 2584 from the linear solve, so the reduced system's algebraic part is
inconsistent with the given initial values; not yet traced. (Since the
square-block Newton pairing it no longer integrates at all.)

### `NDSolve` uses a fixed grid

Woxi integrates on 1000 nominal RK4 steps with bisection refinement;
wolframscript adapts. `Length[(y /. s[[1]])[[2]]]` is 1001 against 13. Note
that stock wolframscript's *default* tolerances can be **less** accurate than
Woxi's here — get a converged reference before treating a difference as a bug.

### Zero-dimensional polynomial systems are expressed through one `Root`

When no equation of a polynomial system can be solved for an unknown in
closed form, `Solve` and `Reduce` take a lexicographic Groebner basis and
return `x == Root[R & , k, 0]` with every other unknown as a polynomial in that
root. The solutions are right (they satisfy the system to machine precision
once numericized), but wolframscript gives each unknown its own `Root` of a
univariate polynomial, so the exact printed form differs. Systems whose basis is
not in this shape (repeated roots, positive dimension) stay unevaluated. Machine
precision `N` of the polynomial-in-`Root` values loses about 7 digits to
cancellation (residuals around `1e-9`), where wolframscript raises its working
precision.

`Reduce[{x^3 + y^3 + x y == 3, x^2 + x y^2 == 2}, {x, y}, Reals]` returns a
single branch with a `Sqrt` that is not real for that root, although three real
solutions exist (`Solve[..., Reals]` finds them).

### `Reduce` does not eliminate quantifiers

```sh
wolframscript -code 'Reduce[Exists[y, x == y^2], x, Reals]'      # x >= 0
woxi eval 'Reduce[Exists[y, x == y^2], x, Reals]'                # Reduce[Exists[y, x == y^2], x]

wolframscript -code 'Reduce[ForAll[y, x + y^2 >= x], x, Reals]'  # True
woxi eval 'Reduce[ForAll[y, x + y^2 >= x], x, Reals]'            # Reduce[ForAll[y, x + y^2 >= x], x]
```

`Exists` and `ForAll` are parsed but never eliminated. Note the unevaluated
form also drops the `Reals` domain argument, which is a separate bug in the
echo path.

### Other `Reduce` and `FindInstance` divergences

- **Complex-domain `Abs` is a wrong answer**: `Reduce[Abs[x] < 3, x]` returns
  `False` although solutions exist. WL gives a `Re`/`Im` decomposition, since
  the default domain is `Complexes`.
- Multi-symbol parametric coefficients: `Reduce[a b x == c, x]` gives an
  incomplete `x == c/(a*b)` where WL enumerates three sub-cases. The
  single-symbol case is implemented, and only for the default domain.
- The two-argument `x ∈ Integers` membership form does not enumerate; the
  three-argument `Reduce[…, x, Integers]` form does.
- Disjunct ordering: `Reduce[x > 0 || x < -1, x]` — WL sorts the regions,
  Woxi keeps input order.
- `Reduce[Sin[x] == 1, x]` — WL puts the `Element` condition as a top-level
  `And`, Woxi wraps it in `ConditionalExpression`.
- `Reduce[…, Modulus -> n]` ignores the modulus for a multivariate **nonlinear**
  system (univariate and linear systems work). `Solve` refuses that case rather
  than answer wrongly.
- `FindInstance` picks a different, still-valid instance: `x^2 == 2` gives
  `Sqrt[2]` against WL's `-Sqrt[2]`; `x^2 + y^2 == 1` over the reals gives
  `{x -> -1, y -> 0}` against `{x -> 1, y -> 0}`; `x^2 > 4` gives `-100`
  against `-4`. **Not reproducible.**
- `FindInstance` for linear inequalities over the reals solves a linear
  program that maximizes the slack of the strict inequalities, so a bounded
  interval gives its midpoint (`3 < x < 10` → `13/2`, as in WL) and a
  non-strict bound its endpoint (`x >= 3` → `3`, as in WL). WL samples other
  regions pseudo-randomly: `x > 3` gives `30` (Woxi `4`), `1/3 < x < 1/2`
  gives `229/607` (Woxi `5/12`), and the extra instances of
  `FindInstance[…, n]` differ. **Not reproducible.**
- A single Boolean instance (`FindInstance[…, Booleans]`,
  `SatisfiabilityInstances[…, vars]` or `…, 1]`) comes from a different
  solver in WL than the instance lists: with several solutions, Woxi returns
  the first of the list for 2 or more (`Xor[p, q, r]` → `{True, True, True}`)
  where WL returns `{False, True, False}`. Lists of 2 or more instances, and
  any unique solution, match.
- `FindInstance` over the integers falls back to a bounded search when `Solve`
  cannot decide: every variable is walked outwards from zero (0, 1, −1, 2, −2,
  …) within a fixed evaluation budget. That reproduces wolframscript's answer
  for the small instances (`x^5 + y^5 + z^5 == w^5 && x > 0` → `{1, 0, 0, 1}`)
  but cannot reach a large one — Euler's sum-of-powers counterexample
  `27^5 + 84^5 + 110^5 + 133^5 == 144^5` stays unevaluated where wolframscript
  finds it.

- `Solve[…, Integers]` of a nonlinear equation whose integer points are not
  confined to a finite box (`x^2 - y^2 == 0`, `x^2 + y^3 == 100`) stays
  unevaluated, where wolframscript gives parametric families in `C[1]` or the
  finite list. Bounded ones (`x^2 + y^2 == 25`) are enumerated.

### `Reduce` over `Rationals` omits the `Element` conjunct

Only a discrete solution set stands on its own over the rationals; an interval
has to say that just its rational points are meant, and wolframscript writes
that as a leading `Element`. Woxi drops it, and the surrounding rational
surface diverges with it:

```sh
wolframscript -code 'Reduce[x >= 2, x, Rationals]'       # Element[x, Rationals] && x >= 2
woxi eval 'Reduce[x >= 2, x, Rationals]'                 # x >= 2

wolframscript -code 'Reduce[True, x, Rationals]'         # Element[x, Rationals]
woxi eval 'Reduce[True, x, Rationals]'                   # True

wolframscript -code 'Reduce[x != 2, x, Rationals]'       # Element[x, Rationals] && (x < 2 || x > 2)
woxi eval 'Reduce[x != 2, x, Rationals]'                 # x != 2

wolframscript -code 'Reduce[x >= 2 && x <= 2, x, Rationals]'  # x == 2
woxi eval 'Reduce[x >= 2 && x <= 2, x, Rationals]'            # 2 <= x <= 2
```

Several targets share one `Element` over an `Alternatives`, which the integer
domain gets wrong the same way even though it does emit the conjunct:

```sh
wolframscript -code 'Reduce[x > 2 && y < 1, {x, y}, Integers]'
# Element[x | y, Integers] && x >= 3 && y <= 0
woxi eval 'Reduce[x > 2 && y < 1, {x, y}, Integers]'
# Element[x, Integers] && Element[y, Integers] && y <= 0 && x >= 3
```

The curated oracle case `Reduce[1/3 < x && x <= 5/7, x, Rationals]` in
`tests/reduce/oracle.rs` is the recorded instance; it is the one failure
`make test-slow` reports on a machine with `z3` installed and network access.

### `Reduce` leaves a joint multi-variable constraint unevaluated

Constraints that share a variable are reduced together, and the joint case is
only implemented for what the linear engines cover. A shared-variable group
that needs a cylindrical decomposition stays unevaluated:

```sh
wolframscript -code 'Reduce[a < b && b < 2 && x > 0, x]'
# a < 2 && Inequality[a, Less, b, Less, 2] && x > 0
woxi eval 'Reduce[a < b && b < 2 && x > 0, x]'
# Reduce[a < b && b < 2, {a, b}] && x > 0

wolframscript -code 'Reduce[a x > 0, x]'    # (a < 0 && x < 0) || (a > 0 && x > 0)
woxi eval 'Reduce[a x > 0, x]'              # Reduce[a*x + 0 > 0, x]
```

Independent constraints *are* separated and reduced one group at a time, so
`Reduce[x > 1 && a^2 < 4 && b^2 < 9, x]` matches.

### Solve of a system eliminated through a fractional power finds nothing

```sh
wolframscript -code 'Length[Solve[{1 == u*t/p, 1000*(t - 400) == (10000 - u^2)/2, t == p^(-2/7)}, {p, u, t}]]'
# 10
woxi eval 'Length[Solve[{1 == u*t/p, 1000*(t - 400) == (10000 - u^2)/2, t == p^(-2/7)}, {p, u, t}]]'
# 0
```

The kernel solves `t == p^(-2/7)` for `p`, substitutes, and reduces the system
to a degree-10 polynomial in `t`. Woxi's elimination does not invert the
fractional power. Written as `p == t^(-7/2)`, the system is solved, but through
a degree-20 polynomial in `Sqrt[t]` whose wrong-branch roots are not all
discarded (17 solutions instead of 10). This blocks the Demonstration
"Compressible Flow Through a Nozzle/Diffuser".

### Solve orders the solutions of `Norm` equations differently

```sh
wolframscript -code 'Solve[{Norm[{x, y}] == 1, Norm[{x, y} - {1, 1}] == 0.6}, {x, y}]'
# {{x -> 0.9137715508089904, y -> 0.4062284491910096}, {x -> 0.4062284491910096, y -> 0.9137715508089904}}
woxi eval 'Solve[{Norm[{x, y}] == 1, Norm[{x, y} - {1, 1}] == 0.6}, {x, y}]'
# {{x -> 0.40622844919100964, y -> 0.9137715508089904}, {x -> 0.9137715508089904, y -> 0.40622844919100953}}
```

Written as polynomials (`x^2 + y^2 == 1`), both list `x -> 0.406…` first.
The kernel solves the radical form by another route, which also skips the
`Solve::ratnz` message (Woxi matches that part). Woxi squares the radicals
away and keeps the polynomial order.

### Solve over a system of two Abs equations gives no solutions

```sh
wolframscript -code 'Solve[{Abs[x] == 2, Abs[y] == 3}, {x, y}]'
# {{x -> -2, y -> -3}, {x -> 2, y -> -3}, {x -> -2, y -> 3}, {x -> 2, y -> 3}}
woxi eval 'Solve[{Abs[x] == 2, Abs[y] == 3}, {x, y}]'
# {}
```

One `Abs` equation is solved correctly, and a single `Abs` equation narrowed by
an inequality is too. It is the multi-variable elimination that cannot take two
of them apart and reports the system unsatisfiable, so `ToRules` turns `False`
into an empty list.

### Solve orders the negative root first in a two-variable system

```sh
wolframscript -code 'Solve[{x^2 + y^2 == 1, y == 0}, {x, y}]'
# {{x -> 1, y -> 0}, {x -> -1, y -> 0}}
woxi eval 'Solve[{x^2 + y^2 == 1, y == 0}, {x, y}]'
# {{x -> -1, y -> 0}, {x -> 1, y -> 0}}
```

The single-variable case agrees (`Solve[x^2 == 4, x]` is `{{x -> -2}, {x -> 2}}`
in both), so the system path sorts where wolframscript does not.

### Integer lattices with congruences are printed in canonical form

`Reduce`/`Solve` over `Integers` parametrize a linear system with congruences
(`Mod[e, m] == r`) as one lattice in Hermite normal form. wolframscript
substitutes its way through the system and leaves the substitution visible:

```sh
wolframscript -code 'Reduce[Mod[x, 6] == 1 && x + y == 0, {x, y}, Integers]'
# Element[C[1], Integers] && x == 1 + 6*C[1] && y == 5 + 6*(-1 - C[1])
woxi eval 'Reduce[Mod[x, 6] == 1 && x + y == 0, {x, y}, Integers]'
# Element[C[1], Integers] && x == 1 + 6*C[1] && y == -1 - 6*C[1]
```

The sets agree, and so does the form whenever wolframscript's substitution
already ends in canonical form
(`Reduce[Mod[x + 2 y, 4] == 1 && x == 3 y + 1, {x, y}, Integers]`).
When the congruence leaves more than one parameter free, wolframscript
enumerates residue classes as a disjunction
(`Reduce[Mod[x + y + z, 5] == 2 && x == y, {x, y, z}, Integers]`); Woxi
has no such form and does not reduce these.

### `Sort` of a sum against a product with an imaginary or reciprocal factor

```sh
wolframscript -code 'Sort[{1 + I x, I x}]'
# {1 + I*x, I*x}
woxi eval 'Sort[{1 + I x, I x}]'
# {I*x, 1 + I*x}
```

Same for `1 + x/Log[3]` against `x/Log[3]`, but `Sort[{1 + 2 x, 2 x}]`
and `Sort[{1 + 2 I Pi x, 2 I Pi x}]` put the product first in both. It
shows in the order of `Solve`'s solution families
(`Solve[9^x - 4 3^x + 3 == 0, x]`).

### `N` of an overflowing exact expression comes back at machine precision

```sh
wolframscript -code 'N[Sqrt[10^400 + 1]]'
# 1.`16.255619765854984*^200
woxi eval 'N[Sqrt[10^400 + 1]]'
# 1.*^200
```

When a part of an exact expression overflows a machine number, Woxi
evaluates the whole expression with 30 digits and returns a machine real if
the value fits. wolframscript carries the overflowed part as a big number
of machine precision, so the result is a big number too.

### `Root` of a reducible polynomial keeps the whole polynomial

```sh
wolframscript -code 'Root[2 #^5 - 4 # - 2 &, 1]'
# -1
woxi eval 'Root[2 #^5 - 4 # - 2 &, 1]'
# Root[-1 - 2*#1 + #1^5 & , 1, 0]
```

The polynomial is `2 (1 + #) (#^4 - #^3 + #^2 - # - 1)`; wolframscript
reduces to the factor the `k`-th root belongs to. Woxi only does that when
every factor has degree 2 or less.

### `Solve` over `Integers` does not parametrize nonlinear equations

```sh
wolframscript -code 'Solve[x^2 == 4 y, {x, y}, Integers]'
# {{x -> ConditionalExpression[4*C[1], Element[C[1], Integers]], y -> ConditionalExpression[4*C[1]^2, Element[C[1], Integers]]}, {x -> ConditionalExpression[2 + 4*C[1], Element[C[1], Integers]], y -> ConditionalExpression[1 + 4*C[1] + 4*C[1]^2, Element[C[1], Integers]]}}
woxi eval 'Solve[x^2 == 4 y, {x, y}, Integers]'
# {}
```

`Reduce` gives the real solution `y == x^2/4` here, and `Solve` keeps only
integer-valued rules of the real solution, which this one is not.

### Solving for a variable divided by a symbol keeps a negated sum split

```sh
wolframscript -code 'Solve[-x/a == l - p, x]'   # {{x -> -(a*(l - p))}}
woxi eval 'Solve[-x/a == l - p, x]'             # {{x -> -(a*l) + a*p}}
wolframscript -code 'Solve[3^(-x/a) == 5, x]'
# {{x -> ConditionalExpression[a*(((2*I)*Pi*C[1])/Log[3] - Log[5]/Log[3]), …]}}
woxi eval 'Solve[3^(-x/a) == 5, x]'
# {{x -> ConditionalExpression[-(a*(((-2*I)*Pi*C[1])/Log[3] + Log[5]/Log[3])), …]}}
```

Numeric slopes (`-x`, `-2 x`, `-x/2`) and a symbolic one without the minus
agree. The exponential case is the same linear step: `b^(linear) == c` is
solved as `linear == Log[c]/Log[b] + 2 I Pi C[1]/Log[b]`, flipping `C[1]` for
a negative slope.

### `Roots` root ordering

`Roots[x^2 - 3x + 2 == 0, x]` is `x == 2 || x == 1` in Woxi and
`x == 1 || x == 2` in WL. But WL's order is not a clean sort — `x^2-9` gives
`3, -3`, `x^4-5x^2+4` gives `-2,-1,1,2`, `x^2-2` gives `Sqrt[2], -Sqrt[2]`,
while `x^2-2x-1` keeps `Solve`'s order. It depends on which internal
root-isolation path the degree takes. Woxi's `Solve` ordering does match
exactly; only `Roots` diverges. **Not reproducible.**

Related and still open: `Roots[x^n == c, x]` uses ω^k generation order starting
at k=1 when the radicand is not a perfect power, and `Root` of a reducible
polynomial with cyclotomic factors prints `a+bI` (`Root[x^6-1, 3]` =
`(-1 - I Sqrt[3])/2`) where Woxi keeps the `Solve` form `-(-1)^(1/3)`.

### Inexact polynomial solving

With any inexact coefficient WL's `Solve` **is** `NSolve` — purely numeric, no
exact factoring, so `Solve[x^3 - 1.5 x^2 + x - 1.5 == 0, x]` gives
`1.4999999999999996` rather than `3/2`. Woxi agrees on that model, and its
Durand–Kerner roots agree to 1–2 ULP — but never assert full digits. The one
case WL still gets exactly right is a **triple root**
(`x^3 - 2.25 x^2 + 1.6875 x - 0.421875` → `{0.75, 0.75, 0.75}`), which it
resolves at raised internal precision; f64 Durand–Kerner cannot.

### `Minimize` in several variables picks other points

Where the minimum is not attained, or only tends to minus infinity, Woxi
reports `Indeterminate` for every variable. wolframscript sometimes adds the
sample points of its cylindrical decomposition: `Minimize[x^2 - y^2, {x, y}]`
is `{-Infinity, {x -> -12/5, y -> -Infinity}}` and `Minimize[x y, {x, y}]`
is `{-Infinity, {x -> -Infinity, y -> 27}}` there.

Where infinitely many points share the minimum, the two can pick different
ones: `Minimize[Sin[x] + Sin[y], {x, y}]` is at `{-Pi/2, -Pi/2}` in Woxi and
at `{-97 Pi/2, -21 Pi/2}` in wolframscript, `Minimize[{Abs[x] + Abs[y],
x + y >= 1}, {x, y}]` at `{0, 1}` and `{1, 0}`, `Minimize[Cos[x], x]` at `Pi`
and `-49 Pi`. Over the integers Woxi takes the first such point in the order
of the variables, wolframscript has no fixed rule (`Minimize[{x + y, x^2 +
y^2 <= 10, x y == 3}, {x, y}, Integers]` at `{-3, -1}` and `{-1, -3}`).
Linear programs with several optimal vertices differ the same way.

A value with a `Root` object of high degree is left as a polynomial in that
root by Woxi, while wolframscript gives its own minimal polynomial
(`Minimize[x^4 + y^4 + x + 2 y + x y, {x, y}]`).

Some transcendental objectives wolframscript leaves alone have a minimum
Woxi can state: `Minimize[Sin[3 Pi x]^2 + (x - 1)^2 + (y - 1)^2, {x, y}]` is
`{0, {x -> 1, y -> 1}}`. So does `Minimize[(x - 20)^2 + Exp[x/10] + x +
(y - x)^2, {x, y}]`, with a `ProductLog` in Woxi. (For `x^2 + Exp[x] + y^2`
wolframscript writes `Root[{E^#1 + 2 #1 &, -0.35…}]`, Woxi
`-ProductLog[1/2]`.) The other way round, `Minimize[Cos[x] Cos[y], {x,
y}]` is solved by wolframscript only.

An optimizer that is no algebraic number is a machine number in Woxi where
wolframscript has a `Root` object of a transcendental function. Also
unevaluated in Woxi: `Minimize[Log[x], x]` (`{-Infinity, {x -> 0}}`),
`Minimize[1/x, x, Integers]`, and an objective with a pole between its
critical points (`Tan`). Over the integers, `Minimize[{x^2 + y, 1/4 <= x^2
<= 1/2}, {x, y}, Integers]` is unevaluated where wolframscript reports
`infeas`, and `Maximize[{x y, x + y <= 7}, {x, y}, Integers]` is reported as
unbounded (`natt`) where wolframscript leaves it unevaluated.

### Unbounded and infeasible numeric optimization

A nonlinear problem without a bound gives `{-Infinity, …}` and `ubnd` in
Woxi. wolframscript often stops at some far point instead
(`NMaximize[{x y, x + y <= 7, Element[x | y, Integers]}, {x, y}]` is about
`9.99*^12`). The other way round, `NMinimize[{x + y, 2 x + 4 y == 5,
Element[x | y, Integers]}, {x, y}]` has no solution, which Woxi reports
(`nsol`) and wolframscript calls unbounded.

`FindMaximum[{x y, x + 2 y <= 4, x >= 0, y >= 0}, {x, y}]` stops at the
saddle point `0.` in wolframscript; Woxi goes on to the maximum `2.`.
wolframscript adds `FindMinimum::reged` where the search ends at the edge of
the region; Woxi does not.

`FindMinimum[f, Element[{x, y}, reg]]` reports `fdssnv` in Woxi instead of
`ivar`. Constraints in messages are shown as the evaluator keeps them
(`0 <= x, x <= 20`, not `0 <= x <= 20`).

### Symbolic `Fit` and `LinearModelFit`

`LinearModelFit[…]["BestFit"]` drops the `0. +` constant term wolframscript
keeps, and `Fit[{1,2,3,4},{1,x},x]` gives a clean `0. + 1. x` where WL keeps
`5.07*^-16 + 0.9999999999999999 x` — Woxi is the less noisy one.

`Fit` with a symbolic data value fits symbolically in wolframscript
(`Fit[{a, 1, 2}, {1, x}, x]` is linear in `a`); Woxi fails with "could not
convert data value to a number". `LinearModelFit` gives
`LinearModelFit::desmat` for such data in both.

`LinearModelFit[…, Weights -> {w1, …}]` fits by weighted least squares and
weights every statistic of the model the standard way (error variance
σ²/wi: R² about the weighted mean, Σ wi ri² / (n - p) as the estimated
variance, Cov = σ² Inverse[Xᵀ W X], weighted leverages and ANOVA); the
statistics are not yet checked against wolframscript. A weighting function
(`Weights -> f`) leaves the call unevaluated in Woxi.

### `QRDecomposition[m, Full]` of an exact tall matrix

`QRDecomposition[m, Full]` completes q to a square matrix for a machine
matrix (the Householder reflectors' full Q, as LAPACK's `dorgqr`), and is
the plain decomposition when q is square already. Completing an exact q
needs a basis of the orthogonal complement in wolframscript's form, so
`QRDecomposition[{{1, 2}, {3, 4}, {5, 6}}, Full]` stays unevaluated in Woxi.

### Decompositions with a structured `TargetStructure`

`TargetStructure -> "Dense" | "Sparse" | Automatic` on `LUDecomposition`,
`QRDecomposition`, `SchurDecomposition`, `HessenbergDecomposition` and
`SingularValueDecomposition` turns each matrix factor dense or into a
`SparseArray`; `"Structured"` and the other structured targets stay
unevaluated in Woxi.

### `GeneralizedLinearModelFit` and `LogitModelFit` stop short of the estimate

```sh
wolframscript -code 'GeneralizedLinearModelFit[{{1,2},{2,3},{3,7},{4,9}}, x, x, ExponentialFamily -> "Poisson"]["BestFitParameters"]'
# {0.22480147381937685, 0.5104799964404124}
woxi eval '…same…'   # {0.22480147112192…, 0.51047999706…}, the maximum-likelihood estimate
```

wolframscript's iteration ends about 1e-9 (relative) away from the
estimate, or 1e-5 with `LinkFunction -> "IdentityLink"` or with
`ProbitModelFit` (O-ring data: wolframscript `{8.774897560207174,
-0.13509567688143528}` has log-likelihood -10.188869659392, Woxi's
`{8.7749543…, -0.1350965…}` -10.188869659266). Woxi iterates to
the estimate, which solving the score equations at 30 digits confirms.
With perfectly separated binomial data the estimate does not exist, and
both report large finite coefficients that differ (`LogitModelFit[{{0,
0}, {1, 0}, {2, 0}, {3, 1}, {4, 1}, {5, 1}}, {1, x}, x]`: wolframscript
`{-98.58, 39.43}`, Woxi `{-246.8, 98.71}`). Neither R's `glm.fit` starting
values nor its stopping rule reproduce wolframscript's digits.

### `GeneralizedLinearModelFit` has no `"NullDeviance"` for most families

```sh
wolframscript -code 'GeneralizedLinearModelFit[{{1,1.},{2,2.},{3,4.},{4,4.}}, x, x]["NullDeviance"]'
# 3.65505327700101
woxi eval '…same…'   # FittedModel::elmntav, the property is left out
```

The constant model's deviance is `Total[(y - Mean[y])^2] = 6.75`, which
no constant mean can bring down to 3.655; with `LinkFunction -> "LogLink"`
wolframscript reports yet another value (6.5635). The Poisson and binomial
null deviances are the constant model's and Woxi reports them; the
Gaussian, Gamma and inverse Gaussian ones are left out rather than
reported differently.

### `LinearModelFit` estimates differ in the last bits

```sh
wolframscript -code 'LinearModelFit[{{0, 1}, {1, 0}}, x, x]["BestFitParameters"]'
# {1., -1.}
woxi eval '…same…'   # {0.9999999999999999, -1.}
```

Woxi solves the least-squares problem by Householder QR. None of LAPACK's
`gelsd`, `gelsy` or `gelss`, the normal equations or the pseudo-inverse
reproduces wolframscript's digits on every input. With as many points as
parameters, the difference becomes visible: when wolframscript's residuals
come out exactly zero, its standard errors are `Indeterminate` (with
`Infinity::indet`), while Woxi's tiny nonzero residuals give
`ComplexInfinity`.

### Constrained and weighted fitting find different local minima

On a non-convex constrained problem the two engines land on *different valid*
local minima — for a sine fit Wolfram lands on the constraint boundary while
Woxi finds an interior point with a smaller residual. Compare the picture, not
the parameters.

### `RSolve` of a Riccati recurrence is written differently

`RSolve[k0 + k1 x[n] + k2 x[n + 1] + x[n] x[n + 1] == 0, x[n], n]` gives
the same function as wolframscript, with `C[1]` meaning the same number,
but not the same expression: wolframscript's carries large internal
scale factors (`4.596043240755094*^15*0.5447870971471407^n`) where Woxi
writes `(λ1 - s) b1^(1 + n)` with the bases `b = -1/λ` of the
characteristic roots. As in wolframscript, `C[1]` goes with one root for
numeric coefficients and with the other for symbolic ones.

### `RSolve` of a constant-coefficient recurrence is not simplified

```sh
wolframscript -code 'RSolve[{a[n] == a[n-1] + 2 a[n-2], a[0] == 1, a[1] == 1}, a[n], n]'
# {{a[n] -> ((-1)^n + 2^(1 + n))/3}}
woxi eval 'RSolve[{a[n] == a[n-1] + 2 a[n-2], a[0] == 1, a[1] == 1}, a[n], n]'
# {{a[n] -> ((-1)^n + 2*2^n)/3}}
wolframscript -code 'RSolve[{a[n] == -a[n-1] + 2 a[n-2], a[0] == 4, a[1] == -2}, a[n], n]'
# {{a[n] -> 2*(1 + (-2)^n)}}
wolframscript -code 'RSolve[{a[n] == 4 a[n-1] - 4 a[n-2], a[0] == 2, a[1] == 8}, a[n], n]'
# {{a[n] -> 2^(1 + n)*(1 + n)}}
```

Woxi writes `c r^n` per characteristic root over a common denominator.
wolframscript simplifies the sum: integer factors of `c` move into the
exponent (`2^(2 + n)*3^(1 + n)`, `2^(3 + 2*n)` for `4^n`), a negative root
splits as `(-1)^n*2^n`, and common factors are pulled out. The values agree
(found with #4011, 2026-12-15).

### `NDEigensystem` digits and scope

Woxi discretizes a one-dimensional operator `a u'' + c(x) u` by finite
differences on 2000 intervals and refines each eigenvalue by its Rayleigh
quotient; wolframscript's default finite-element mesh is coarser, so its
values are less accurate (`{1., 4.0001, 9.0006}` for `-u''` with Dirichlet
ends on `[0, π]`, where Woxi has `{1., 4., 9.}`; both agree to 1e-4 with
wolframscript on a refined mesh). The eigenfunctions are
`InterpolatingFunction`s over the grid rather than over a finite-element
mesh. Operators with a `u'` term, a variable `u''` coefficient, more than
one dimension, or inhomogeneous conditions stay unevaluated.

### `TriangleCenter` of a symbolic triangle is not simplified

With numbers for vertices both bring each coordinate together and agree.
With symbols wolframscript cancels and factors further:

```sh
wolframscript -code 'TriangleCenter[{{0, 0}, {a, 0}, {b, c}}, "Orthocenter"]'  # {b, ((a - b)*b)/c}
woxi eval 'TriangleCenter[{{0, 0}, {a, 0}, {b, c}}, "Orthocenter"]'            # the uncanceled barycentric quotient
```

The rule is not `Together[ExpandAll[…]]` alone (that matches the
circumcenter and nine-point center but leaves `a*b - b^2` where
wolframscript writes `(a - b)*b`). It probably needs a `Factor` that
pulls algebraic content (`Factor[4 + 4 Sqrt[10]]` is `4*(1 + Sqrt[10])`
in wolframscript and unchanged in Woxi).

### Control systems: response forms and plot details

- `OutputResponse[model, u, t]` gives the inverse Laplace transform of
  `G(s) U(s)` through `Together`; wolframscript's forms come from its own
  state-space integration (`{1 + (2*(-1 + E^t))/E^t}` where Woxi has
  `{(1 + 3*E^t)/E^t}` for `(s + 3)/(s + 1)` and a unit step). Over a time
  span both are `{InterpolatingFunction[…][t]}`, but Woxi's samples a
  fixed-step Runge–Kutta simulation and interpolates linearly. An input
  step between two of its steps costs about 1e-4.
- An inexact delay is written exactly and the rest numericized; where
  the `1.` lands differs (`Exp[-0.5 s]/(s + 1)` gives `1. + s` as the
  denominator in wolframscript and `1. + 1.*s` in Woxi).
- `BodePlot` draws the whole unwrapped phase. With a delay, wolframscript
  cuts the phase curve at a phase range it chooses (`[φ0 - 180°, φ0]` for
  `E^-s/(s (s + 1))`). `NyquistPlot` has no arrows, and the frequency
  range of `NicholsPlot` differs.
- `ToDiscreteTimeModel`/`ToContinuousTimeModel` have the same values but
  write them differently (`0.1*(1 + z)` for wolframscript's `0.1*(1. +
  1.*z)`; with `"ForwardRectangularRule"` wolframscript scales to
  `{{{1}}, -9. + 10.*z}`, Woxi to `{{{0.1}}, {{-0.9 + 1.*z}}}`). The
  hold methods (`"ZeroOrderHold"`, `"FirstOrderHold"`) and
  `"ZeroPoleMapping"` stay unevaluated.

### `PowerMod[a, 1/n, m]` with multiple roots

When `gcd(a,m)=1` and `gcd(n, λ(m)) ≠ 1` with n ≥ 3, WL returns a specific root
whose choice depends on per-prime CRT lifting and follows no
smallest/largest rule — n=4 gives the largest for two probes and the smallest
for a third. Woxi leaves those unevaluated rather than return a possibly-wrong
root. The unique-root and no-root regimes match exactly, as does n=2.
**Not reproducible.**

### Boolean minimization

`BooleanConvert` ships every wolframscript form except `"ESOP"`, but four
differences remain:

- **DNF needs term merging**, not just redundancy removal:
  `(a&&!b)||(!a&&b)||(a&&b)` is `a || b` in WL; Woxi keeps three terms.
- **CNF clause strengthening**: `(!a||b||c)&&(a||!b)&&(b||!c)` — WL shortens the
  first clause to `(!a||b)`.
- **Clause order when clause lengths differ**: `Xor[a, Implies[b,c]]` — neither
  variables-first nor length-first reproduces WL together with `(a||b)&&c`.
- **Equivalent-but-different CNF choices**: `a&&b&&c||!a&&!b&&!c` — WL keys on
  `(a,b)`/`(b,c)` pairs, Woxi on `(a,c)`/`(b,c)`. WL also sometimes produces a
  resolution-redundant CNF and a non-minimal DNF cover that Woxi does not.

`BooleanConvert[Nand[a,b,c], "ANF"]` prints `Nand[a, b, c]` in WL (it does not
rewrite the head) against Woxi's `!(a && b && c)`, and
`BooleanConvert[Equivalent[Xor[a,b],c], "IF"]` branches on `c` first, so WL's
BDD variable order is not always alphabetical.

The `"BDT"`, `"IMPLIES"` and `"BFF"` forms are **unverified** against
wolframscript: `"BDT"` reuses the `"IF"` decision tree, `"IMPLIES"` folds the
DNF from the right with `x || y` as `Implies[!x, y]` and `x && y` as
`!Implies[x, !y]`, and `"BFF"` applies the `BooleanFunction["BDD" -> …]`
object to the variables. All three give the right function; WL may nest or
order them differently.

`BooleanFunction[k, n]` and `BooleanMinterms`/`BooleanMaxterms` with an integer
variable count normalize to the opaque `BooleanFunction["BDD" -> …]` object —
**implemented**, encoding verified against WL for every function of 1, 3 and 4
variables and a sample of 5. The only remaining divergence is the too-few-
arguments case: `BooleanFunction[7, 2][True]` and `BooleanFunction[7, 2, {a}]`
both emit `::argr`, but WL then leaks its internal `BooleanConvert[…]` wrapper
into the returned expression where Woxi leaves the call as it stands.

### `LogicalExpand` repeated literals (unverified)

`LogicalExpand` drops a conjunction holding `x && !x` and keeps a repeated
literal once while it expands, so `(a || b) && (a || c)` gives
`a || (a && c) || (b && a) || (b && c)`. This was written while the engine
was unactivated, so it is unverified: WL may write `a && a`, or absorb terms
further (`a || (b && c)`).

### `SatisfiabilityInstances` ordering

The default single instance (greedy True-first DFS) matches, and an
unsatisfiable problem gives `{}`. The **multi-instance and `All` ordering**
follows WL's internal BDD structure and differs per expression —
`a||b||c` orders 7,3,1,5,2,6,4 while `Majority[a,b,c]` orders 7,6,5,3.
**Not reproducible.**


### `Surd` with a degree past `i128`

```sh
wolframscript -code 'ToString[Surd[8, 10^40], InputForm]'   # 8^(1/10000000000000000000000000000000000000000)
woxi eval 'Surd[8, 10^40]'                                  # Surd[8, 10000000000000000000000000000000000000000]
```

`Surd` builds the exponent with `make_rational`, which is `i128`-only, so a
`BigInteger` degree leaves the call unevaluated. Degrees up to `10^38` work.


### `Convolve` of two Gaussians leaves the constant as an unrationalized root

```sh
wolframscript -code 'ToString[Convolve[PDF[NormalDistribution[0, 1], x],
                     PDF[NormalDistribution[0, 2], x], x, y], InputForm]'
# 1/(E^(y^2/10)*Sqrt[10*Pi])
woxi eval 'Convolve[PDF[NormalDistribution[0, 1], x],
           PDF[NormalDistribution[0, 2], x], x, y]'
# Sqrt[(2*Pi)/5]/(2*E^(y^2/10)*Pi)
```

Same value — `Sqrt[2 Pi/5]/(2 Pi)` squared is `1/(10 Pi)` — but Woxi does not
pull the leftover `Pi` under the root and rationalize the result. This is the
general `Sqrt[q Pi]/Pi` folding, not anything `Convolve` does; it only shows up
here when the two widths do not divide out (equal widths, the common case,
cancel exactly and agree). See also the `Sqrt` product-split note.

The **sign of the squared shift** used to diverge here too and no longer does:
wolframscript prints whichever of `(y - mu)^2` / `(mu - y)^2` has the smaller
`LeafCount` — its result has been through `Simplify` — with a tie going to the
form that does not open with a minus. That reproduces all 11 measured shift
shapes (`3`, `s`, `s + t`, `1 + s`, `Pi`, `2 s`, `2 s + 3 t`, `u v`, `s - t`,
`-s - t`, `a + b`).


### `Convolve` of two Gaussians needs a literal width

```sh
wolframscript -code 'ToString[Convolve[PDF[NormalDistribution[m, s], x],
                     PDF[NormalDistribution[n, s], x], x, y], InputForm]'
# Sqrt[s^(-2)]/(2*E^((m + n - y)^2/(4*s^2))*Sqrt[Pi])
woxi eval 'Convolve[PDF[NormalDistribution[m, s], x],
           PDF[NormalDistribution[n, s], x], x, y]'
# Convolve[1/(E^((-m + x)^2/(2*s^2))*Sqrt[2*Pi]*s), …]
```

`gaussian_shape` reads the quadratic coefficient as a literal rational, so a
symbolic standard deviation is not recognized and the call stays unevaluated.
Symbolic *means* are recognized; only the width has to be a number.


### `RomanNumeral` of 5000 and above

`RomanNumeral[5078]` stays unevaluated; WL prints an overbar on the leading
`V` (V̄LXXVIII). The exact characters WL uses for the overbar are not known.

### `FullSimplify[Clip[-x] == -Clip[x]]`

The reference page gives `True` (one-argument `Clip` is odd); Woxi's
`FullSimplify` leaves the equation unevaluated.

### `Solve` of an `InterpolatingFunction` equation stays symbolic in WL

`Solve[f[t] == y, t]` with `f` an `InterpolatingFunction` gives
`{{t -> InverseFunction[f, 1, 1][y]}}` in WL, which only becomes a number
under `N` (or when `y` is inexact); Woxi gives the number right away. The
root itself agrees: both follow WL's `Reduce`NumericInverse`, which runs
`FindRoot` from the starting points `0.365626, -0.523097, …` and keeps the
first converged root (Woxi keeps one inside the domain first, then the first
root found by scanning the domain, then one on the extrapolated curve).
Where WL's and Woxi's `FindRoot` iterations differ (a Newton step far
outside the domain of an NDSolve solution), WL may leave
`InverseFunction[…][y]` unevaluated even under `N`, while Woxi returns the
first root in the domain:

```sh
# s = NDSolve[{y''[t] == -9.8, y[0] == 3, y'[0] == 10}, y, {t, 0, 3}]
# Quiet[NSolve[(y /. s[[1]])[t] == 0, t]]
#   WL {{t -> InverseFunction[InterpolatingFunction[…], 1, 1][0.]}}
#   Woxi {{t -> 2.306284408328434}}
```

## Special functions

### Singular values left unevaluated

Woxi leaves a few values unevaluated that wolframscript reduces:
`LegendreQ[3/2, 1, -1]` is `0`, `EllipticPi[n, x, 0]` for numeric `n` and `x`
is an `ArcTan` or `ArcCoth` form (`Sqrt[2] ArcTan[Tan[1]/Sqrt[2]]` for
`n = 1/2`, `x = 1`), and `InverseJacobiCD[-1, m]` and
`InverseJacobiDC[-1, m]` are `Piecewise[{{2 EllipticK[1/m]/Sqrt[m],
Im[m] == 0 && Re[m] > 1}}, 2 EllipticK[m]]`.

### `EllipticPi` with complex arguments past the pole

`EllipticPi[n, x, m]` for real `n > 1` with a complex `x` or `m`, the path
running past the pole at `Sin[x]^2 == 1/n`, stays unevaluated: WL passes the
pole on one side there, not always the same one
(`EllipticPi[2.5, 1., 0.3 + I]` above, `EllipticPi[2.5, 1. + I, 0.3]` below),
while real arguments and the complete integral take the principal value. The
same goes for `CarlsonRJ` and `CarlsonRC` with a negative last argument among
complex or negative ones.

Where WL differs from a direct quadrature of the integral, Woxi keeps the
quadrature's value: `EllipticPi[0.2 - I, 2. + 3 I, 4. + I]` is
`2.42859 + 1.79169 I` (WL: `3.75613 + 2.05228 I`, one residue off), and
`EllipticPi[2.5 + I, 3. - I]` is `1.99771773603489 + 0.97472868496379 I` (WL
is off by 4 10^-11).

### `ContinuousWaveletTransform` coefficient values

```sh
wolframscript -code 'ContinuousWaveletTransform[{1,2,3,4,5,6,7,8.}]["Coefficients"][[1]]'
# {1, 1} -> {-1.0982370418505618, 0.13926308046164212, -0.06581530226016169, …}
woxi eval 'ContinuousWaveletTransform[{1,2,3,4,5,6,7,8.}]["Coefficients"][[1]]'
# {1, 1} -> {-4.079293102773578, -4.9986056247094, -4.050590191555365, …}
```

The octave/voice layout, scales and wavelet agree; the coefficients do not.
Wolfram's are near zero inside the data and large at both ends, which looks
like a circular (FFT) convolution of the uncentered data; Woxi correlates the
mean-centered data with the sampled wavelet directly. Not decoded yet.

### Mixed exact and machine complex ordering compares component types

`Sort[{-2I,-1.5I,I,-I,1.5I,2I}]` places the exact imaginary values
before the machine complex values in Wolfram, because their real components
are exact `0` rather than `0.`. Woxi compares their numeric components and
interleaves the machine values by imaginary magnitude. Exact complex
magnitudes, coefficients, and exponential phases now sort correctly.
Verified on 2026-11-07 while investigating fuzz seed 1794029749545146000.

### `LegendreP` distributes but `LaguerreL` collects

Resolved for both (see `collect_or_distribute` in
`src/functions/math_ast/orthogonal_polynomials.rs`), noted here because the
split is wolframscript's and not derivable: `LegendreP[2, E]` is
`-1/2 + (3*E^2)/2` there but `LaguerreL[2, E]` is `(2 - 4*E + E^2)/2`, and
`LegendreP[2, x]` goes back to the collected `(-1 + 3*x^2)/2`. The rule Woxi
implements is "collect when the argument mentions a symbol" for `LegendreP`
and "always collect" for `LaguerreL`.


### `HypergeometricPFQ` residues

`HypergeometricPFQ[{}, {b}, z]` with a negative half-integer `b` below `-5/2`
diverges in shape: WL stops collecting and prints a nested Bessel form. Two
smaller divergences live in the core `Power` normalizer and reproduce without
any hypergeometric: `(64/729)^(1/4)` stays put where WL gives `(2 Sqrt[2/3])/3`,
and Woxi's prefactor prints `4^(1/2 - b/2)` where WL prints `2^(1 - b)`.

`Hypergeometric1F1[a, b, z]` now reduces exact symbolic arguments for
positive integers `1 ≤ a < b ≤ 30`, using the same beta-integral polynomial
recurrence as rational arguments. This resolves seed 1794071016657654000's
`Hypergeometric1F1[2,3,Pi]` and the delegated `HypergeometricPFQ` form.
Higher parameters can still differ in display: `Hypergeometric1F1[1,4,x]`
is `3*(-2+2*E^x-2*x-x^2)/x^3` in Woxi versus
`-3*(2-2*E^x+2*x+x^2)/x^3` in Wolfram. For `Hypergeometric1F1[2,4,x]`,
Woxi gives `6*(2-2*E^x+x+E^x*x)/x^3`, while Wolfram retains nested
quotients. The symbolic formulas satisfy Kummer's differential equation;
these remaining differences concern representation.

### Carlson elliptic integrals

`CarlsonRF[0, y, z]` with distinct non-zero arguments needs `CarlsonRK`, and
symbolic `CarlsonRC[y, y]` needs a `Piecewise` — both unimplemented, so Woxi
echoes. `CarlsonRK` and `CarlsonRM` are unimplemented outright.

`InverseWeierstrassP[p, {g2, g3}]` is `-CarlsonRF[p-e1, p-e2, p-e3]`, moved one
real period right when its real part lies left of `-ω/2` (real invariants).
That representative rule was fitted to the nine reference-page values; it is
unverified for three real roots and for complex invariants beyond the one page
example. `N[InverseWeierstrassP[1/3, {1, 2}], 50]` needs complex
arbitrary-precision `CarlsonRF` and stays at machine precision.

### Weierstrass and elliptic gaps

`WeierstrassHalfPeriods` covers only the real positive-discriminant case; the
rhombic case needs a complex `EllipticK`. `WeierstrassInvariants[{1,I}]` and
`WeierstrassHalfPeriods[{4,0}]` with exact arguments give Gamma closed forms in
WL and stay symbolic in Woxi. `WeierstrassZeta`, `WeierstrassSigma`,
`SiegelTheta` and `QPolyGamma` are unimplemented.

Neville theta values are 1–2 ULP off wolframscript on some points.

### Mathieu functions

`MathieuC[1, 2, 0.5]` is `0.26 + 1.17 I` in WL — the Mathieu functions are
complex for a characteristic value in an unstable region (a complex
characteristic exponent). Woxi returns a **real** value there (and leaves
`MathieuS` unevaluated there for a negative `a`). For a stable `(a, q)` with a
non-integer exponent Woxi takes wolframscript's Floquet normalization
(unit-norm Fourier coefficients) and agrees. At a characteristic value (an
integer exponent, the periodic `ce`/`se`) it takes the limit of that
normalization from the stable side, which keeps the functions continuous in
`q` along `a = a_r(q)`; this limit has not been checked against wolframscript.

### `SphericalHarmonicY` numericizes exact angles

`SphericalHarmonicY[l, m, Pi/2, 0]` returns a machine float (e.g. `2.99…*^-17`
instead of an exact 0) where wolframscript returns the exact symbolic form.
Two residual form divergences remain even on the symbolic path:
`Sqrt[Pi^(-1)]` against `1/Sqrt[Pi]`, and `E^(I k Pi)` against `(-1)^k`.

### `LaguerreL` precision at low degree

`LaguerreL[1, a, x]` with an arbitrary-precision `x` keeps one more digit or
so than in wolframscript, e.g. `` 1.5`20. `` for `` 1.5`19.477 ``. At higher
degrees the precisions agree and only hidden guard digits differ. For
`LaguerreL[30, a, 20.5]` with a symbolic `a`, WL's coefficients are
cancellation noise.

### `LaguerreL` with a fractional second argument

Value correct, form divergent: `(105/8 - (105*x)/4 + (21*x^2)/2 - x^3)/6` in
Woxi against `(105 - 210*x + 84*x^2 - 8*x^3)/48` in WL. WL's evaluator does not
hoist content out of `Times[1/6, Plus[…]]` when typed directly, so `LaguerreL`
must build the common denominator internally — but `LaguerreL[1, 1/2, x]` stays
`3/2 - x` rather than `(3 - 2*x)/2`, so it is not a plain `Together` either.
Integer second arguments match.

### `WignerD[{1,0,0}, Pi/2]`

Gives `2.22e-16` instead of an exact 0.

### `LerchPhi[…, DoublyInfinite -> True]` returns a real number

```sh
wolframscript -code 'LerchPhi[1, 2, 0.5, DoublyInfinite -> True]'  # 9.8696 + 0. I
woxi eval 'LerchPhi[1, 2, 0.5, DoublyInfinite -> True]'             # 9.86960440108936
```

Woxi adds `LerchPhi[1/z, s, 1 - a]/z` to the one-sided sum, which stays real
here; wolframscript's value carries a `0.` imaginary part. The doubly
infinite sum is only evaluated for numeric, inexact arguments.

### `LerchPhi` outside the unit disc

The numeric path sums `Σ z^k/(k+a)^s` and converges only for `|z| < 1` (plus a
tail for `z = 1, s > 1`); outside that region the call is unevaluated.
wolframscript continues analytically —
`LerchPhi[2, 3, -1.5]` → `51.981861922538684 - 2.1345964981239467*I`. A correct
implementation needs Crandall's algorithm or a contour formula.

### `SyntaxLength` is unimplemented

```sh
wolframscript -code 'SyntaxLength["1+"]'   # 4
woxi eval 'SyntaxLength["1+"]'             # SyntaxLength[1+]  (+ "not yet implemented" warning)
```

`SyntaxLength[s]` is the length of the longest prefix of `s` that could still
begin a complete expression — 4 for `"1+"` (WL counts past the end of the
string, since more input could complete it).

### `Capitalize[str, "TitleCase"]` is unimplemented

The algorithm is verified (tokenize on whitespace, first and last words
capitalized, middle "small words" lowercased), but the small-word set is WL's
*complete internal* preposition/conjunction/article list, keyed on the literal
word. 130+ candidates were tested and it kept growing — common (a, the, of),
participial (considering, barring, notwithstanding, but not
excluding/following), and archaic (betwixt, qua, ere, sans, cum, nigh, outwith,
thru, contra, vice). Any finite list diverges on untested words.
**Not reproducible.** `SpokenString` and `TextCases` entity extraction are the
same class.

### `TextSentences` grouping

WL's segmenter groups short sentences oddly (`"One. Two. Three."` →
`{"One.", "Two. Three."}`) while handling `"Dr. Smith went home."` correctly.
Woxi's straightforward splitting is the sensible answer. **Not reproducible.**

### `Hash[expr]` for non-strings

wolframscript hashes an internal serialization: `Hash[1, "CRC32"]` is
3017272578 and `Hash[{1,2}, "CRC32"]` is 1789268987, matching CRC32 of neither
the WXF, the InputForm text, the FullForm text, nor an integer encoding.
Strings and `ByteArray`s are special-cased to raw bytes and **do** match, as do
all the named algorithms on them. `Hash[expr]` with no type is WL's proprietary
64-bit expression hash. `Compress` output length differs too (their container
format). **Not reproducible.**


## Distributions and statistics

### Goodness-of-fit p-values other than Kolmogorov–Smirnov, Cramér–von Mises and Pearson

```sh
wolframscript -code '{AndersonDarlingTest[#, w], KuiperTest[#, w], WatsonUSquareTest[#, w]} &[{1.2, 2.3, 1.9, 3.1, 2.2}] /. w -> WeibullDistribution[2., 2.5]'
# {0.7774542220369554, 0.588057276340719, 0.4747782205540094}
woxi eval '…same…'   # {0.7785318445270717, 0.582206479184168, 0.4867170128931776}
```

The test statistics agree. Woxi's p-values come from Marsaglia's
finite-sample Anderson–Darling CDF, Stephens' modified Kuiper and
Watson statistics, and the asymptotic series; none of these, and no
exact-distribution variant tried, gives wolframscript's numbers, which
are deterministic. Kolmogorov–Smirnov uses Marsaglia, Tsang & Wang's
exact distribution as wolframscript does, and agrees except far in the
tail of large samples (n = 998, D = 0.1024: Woxi 1.4481e-9, equal to
twice the exact one-sided Smirnov tail; wolframscript 1.4208e-9).
`KolmogorovSmirnovTest[data1, data2]` (two samples) is not implemented.

Most distribution divergences are the `Plus`/`Times` ordering and `Sqrt`-split
classes above, reached through a moment formula. The recurring shapes:

- **`Sqrt` product split** — `Sqrt[2 nu]` against WL's `Sqrt[2] Sqrt[nu]`,
  reached through `StandardDeviation[ChiSquareDistribution[nu]]`,
  `Nakagami`'s numeric `Mean`, `Hoyt`'s numeric `Mean`
  (`4*Sqrt[1/(5*Pi)]*EllipticE[3/4]` against `(4*EllipticE[3/4])/Sqrt[5*Pi]`),
  `SkewNormal`'s `Mean[0,1,1]` (`Sqrt[Pi^(-1)]` against `1/Sqrt[Pi]`) and
  `VarianceGamma`'s integer-λ branches.
- **`Plus` term order in a two-term variance** — most distribution variances
  are a two-term difference and hit it. Named instances: `LogLogistic`,
  `LogSeries`, `Coxian`, `Hyperexponential`, `TukeyLambda`, `Wakeby`,
  `Weibull` (3-arg), `Suzuki`, `PERT`, `Benini`, `Dirichlet`.
- **`Times` factor order** — `Pi` sorts ahead of a function-containing sum in
  Woxi (`4 Pi (…)` against WL's `4 (…) Pi`), and
  `p^(-1+k)*(1-p)` against WL's `(1-p)*p^(-1+k)`.

### Distributions compute with out-of-range parameters

```sh
wolframscript -code 'PDF[NormalDistribution[0, -1], 0.3]'
# NormalDistribution::posprm: Parameter -1 at position 2 in
# NormalDistribution[0, -1] is expected to be positive.
woxi eval 'PDF[NormalDistribution[0, -1], 0.3]'
# -0.3813878…
```

A negative probability density. Constructing the distribution is fine in both
(`BetaDistribution[4, -1]` echoes silently); the divergence is in *using* one.
The same applies to `PDF`, `Quantile` and `Mean`. Woxi has a validator, but it
is wired only to `DistributionParameterQ` and returns a bare boolean — the
message needs the offending parameter's position and value.

### Raw moments are missing for most distributions

`Moment[dist, n]` for n ≥ 3 returns unevaluated except for Bernoulli,
Exponential, Uniform, Normal (symbolic n ≤ 4), Gamma, Poisson and ChiSquare,
which cascades into `Skewness`/`Kurtosis` not reducing. Two structural notes:
the order-2 raw moment is computed by a separate variance-plus-mean² path, so
`Moment[dist, 2]` prints expanded (`2k+k^2`) not WL's factored `k(2+k)`; and
raw `Moment[dist, n]` diverges anyway for the distributions whose WL answer is
an incomplete-Gamma form.

`Beta` raw moments are deliberately **not** added: its central moments are
rational functions in a,b that Woxi's simplifier cannot collapse, so
`Skewness`/`Kurtosis[Beta]` would explode into 100+ term expressions against
WL's compact form.

`Skewness` of a scale-parameter distribution is a positivity rabbit hole —
`Skewness[ExponentialDistribution[l]]` is `2/(l^(-2))^(3/2)*l^3`, value correct
but not simplified to `2` without knowing `l > 0`.

### Central moments of a distribution factor differently

```sh
wolframscript -code 'ToString[CentralMoment[BernoulliDistribution[p], 3], InputForm]'
# (1 - p)*p*((1 - p)^2 - p^2)
woxi eval 'CentralMoment[BernoulliDistribution[p], 3]'
# p - 3*p^2 + 2*p^3
```

Even constructing the factored form does not help: Woxi reorders the inner
`Plus` to `(1-p)*p*(-p^2 + (1-p)^2)`. `Skewness` and `Kurtosis` of such
distributions diverge for the same reason.

### `Probability` of a normal tail uses a different Erf form

```sh
wolframscript -code 'ToString[Probability[x > 1, x \[Distributed] NormalDistribution[0,1]], InputForm]'
# (1 - Erf[1/Sqrt[2]])/2
woxi eval 'Probability[x > 1, x \[Distributed] NormalDistribution[0,1]]'
# (2 - Erfc[-(1/Sqrt[2])])/2
```

`CDF` and `SurvivalFunction` of the same distribution **do** match. WL is
entangled with itself here — its `SurvivalFunction[Normal, 1]` is the
unsimplified `1 - Erfc[-(1/Sqrt[2])]/2` while `Probability[x > 1]` is the `Erf`
form, so there is no single canonical target for numeric arguments.

### Per-distribution scope gaps

Left unevaluated because WL's own output is an unreproducible form:

| distribution | what is missing |
| --- | --- |
| `Coxian` | mixed repeated/distinct rates, float and symbolic-rate PDF/CDF |
| `Hypoexponential` | repeated rates (Erlang-style terms) |
| `TsallisQGaussian` | CDF for numeric q ≠ 1 (WL collapses 2F1 per q), float params |
| `TukeyLambda` | any λ outside `{0, ±1, 1/2, 2}`; λ=3 is a `Root` form in WL |
| `Wakeby` | symbolic Mean/Variance and symbolic-q Quantile ordering |
| `VarianceGamma` | CDF (WL's forms are partially unexpanded) |
| `Hoyt` | CDF (needs `MarcumQ`) |
| `SkewNormal` | Skewness/Kurtosis; CDF at a=1 has a special squared form in WL |
| `NegativeMultinomial` | CDF with symbolic parameters; symbolic StandardDeviation |
| `HotellingTSquare` | 1-ULP coefficient gap for non-integer float parameters |
| `Wishart` | PDF (needs `MatrixGammaFunction`), `RandomVariate` |
| `FailureDistribution` | duplicated events, `Mean` (inclusion-exclusion sums) |
| `DiscreteMarkovProcess` | bare `StationaryDistribution`, `MarkovProcessProperties`, CDF, graph constructor |
| `FirstPassageTime` | symbolic-t PDF, probability-vector initial states |
| `PERT` | `Median` (WL gives `InverseBetaRegularized`/`Root` forms) |
| `LogSeries` | `RandomVariate`, `Median`, `Quantile` |
| `PolyaAeppli` | PDF, CDF |
| `Benford`, `WaringYule`, 4-arg `Gamma`, `Davis` | unimplemented |
| `Beckmann`, `Landau`, `Pearson`, `NoncentralBeta` | numeric PDF/CDF/Quantile only: no moments, `RandomVariate`, Pearson's symbolic closed forms or its `::bprm` check |

`LandauDistribution`'s machine PDF differs from WL's in the 7th digit
(`PDF[LandauDistribution[1, 2], 0.5]`: Woxi `0.135915122…`, WL
`0.135915057…`); `NIntegrate` of WL's own defining integral gives
`0.135915122…`, so WL's density routine is the approximate one. Its CDF and
quantiles agree to about 1e-10.

`PDF`/`CDF` of `UniformSumDistribution[n, {a, b}]` over a range other than
`{0, 1}` stay unevaluated (WL shifts and scales the pieces), as does its
`Kurtosis` (`13/5` for `n = 3`).

Also: `DiscreteUniformDistribution`'s StandardDeviation is `Sqrt[X/12]` against
WL's `Sqrt[X]/(2 Sqrt[3])`, and `ExpGammaDistribution`'s PDF is unimplemented
(exponent `Plus` order).

### `VarianceEquivalenceTest`: choice of the automatic test

The statistics and p-values match wolframscript to the last digits, but the
automatic test is picked by Woxi's own normality check of the pooled
residuals (Anderson–Darling with estimated parameters at 5%): Fisher ratio
(two samples) or Levene (more) when they look normal, Conover otherwise.
Wolfram's rule is not documented and may disagree on borderline data; the
`HypothesisTestData` object also prints as an association rather than
Wolfram's opaque form.

### `HierarchicalClustering`Agglomerate`: ties

Merge heights match the package for every linkage, but with equal
dissimilarities Woxi merges the earliest pair and lists the child holding the
lower data index first, while the package's order differs
(`Agglomerate[{1, 2, 4, 10, 11, 20}]` has `Cluster[11, 10, …]` there,
`Cluster[10, 11, …]` here), and it never prints `Agglomerate::ties`.
`DendrogramPlot` ignores `TruncateDendrogram`, `HighlightLevel` and
`PlotStyle`.

### `MovingMap[Mean, …]` stays exact

```sh
wolframscript -code 'MovingMap[Mean, {1,2,3,4,5}, 2]'  # {2., 3., 4.}
woxi eval 'MovingMap[Mean, {1,2,3,4,5}, 2]'            # {2, 3, 4}
```

The trigger is the applied function, not the window: `MovingMap[Total, …]`
stays exact in both. `Mean[{1,2,3}]` is exact on its own, yet WL floats it
inside `MovingMap`. Which functions WL numericizes is not determinable without
a large probe; Woxi's exact behavior is arguably the better one.
**Not reproducible.**

### Robust statistics that iterate

- `BiweightLocation` is iterative in machine floats in WL and returns
  unconverged trailing digits (`{1,2}` → `1.4999988566906757`) even for exact
  input. `BiweightMidvariance` is closed-form and matches.
- `SpatialMedian` uses an unconverged Weiszfeld iteration
  (`0.5773502623362886` against the true `1/Sqrt[3]`). Only 1-D inputs, which
  reduce to `Median`, are reproducible.

**Not reproducible.**

### `EstimatedDistribution` is unimplemented

### `Mean`, `Quantile` and `RootMeanSquare` of an `EventSeries` or `TemporalData`

Unevaluated.

### `FinancialDerivative` of an American option is unimplemented

Only European calls and puts (Black–Scholes–Merton price and Greeks) are
there; an `{"American", …}` contract stays unevaluated, so its
`"CriticalValue"` feeds a symbolic bound into the optimization that follows
(Demonstrations GeskeJohnsonMethod,
MaximizingABermudanPutWithTwoEarlyExerciseTemporalPoints).
WL prices these on a finite-difference grid (`"GridSize" -> {1000, Automatic}`):

```sh
wolframscript -code 'FinancialDerivative[{"American", "Put"}, {"StrikePrice" -> 45., "Expiration" -> 3.}, {"InterestRate" -> 0.07, "Volatility" -> 0.3, "CurrentPrice" -> 40., "Dividend" -> 0.}, "CriticalValue", "GridSize" -> {1000, Automatic}]'
# 30.855855855855857
```

### `SurvivalFunction` of a `ReliabilityDistribution` is not one `Piecewise`

wolframscript writes the system's survival function as one `Piecewise` in
the structure's own shape: `x || y` of two exponentials is
`Piecewise[{{1, t < 0}}, 1 - (1 - E^(-2*t))*(1 - E^(-t))]`, `x && y` is
`Piecewise[{{1, t < 0}}, E^(-3*t)]`. Woxi gives the sum over the working
states of products of the components' own `Piecewise` survival functions.
`PDF` and `HazardFunction` combine it into one `Piecewise` first, so their
values agree, but the denominator of the parallel system's symbolic hazard
is the expanded `E^(-3*t) + (1 - E^(-2*t))/E^t + (1 - E^(-t))/E^(2*t)`, and
a `UniformDistribution[{0, 2}]` component gives the PDF piece
`1/(2*E^t) + (1 - t/2)/E^t` on `0 < t < 2` where wolframscript has
`1/(2*E^t) + (2 - t)/(2*E^t)` on `0 < t <= 2`.


## Linear algebra

### Sparse and structured arrays: what still differs

```text
SparseArray[{}]
  Wolfram: SparseArray::exdims, unevaluated (and `SparseArray[{{}}]`: ::rect)
  Woxi:    an empty array of dimensions {0}
TensorProduct[SymmetrizedArray[{{1,2},{2,1}}], SymmetrizedArray[{{0,2},{-2,0}}]]
  Wolfram: symmetry {{Cycles[{{1, 2}}], 1}, {Cycles[{{3, 4}}], -1}}
  Woxi:    the same generators in the opposite order
Limit[SparseArray[{x, x^2}], x -> 2]
  Wolfram: unchanged (likewise Series)
  Woxi:    the limits of the elements
SparseArray[{{3, 2}, {2, 1}}] - SparseArray[{{3, 2}, {2, 1}}]
  Wolfram: stores four zeros
  Woxi:    stores nothing
```

`Integrate[CauchyMatrix[{x, 2}], x]` integrates the reciprocals in
wolframscript (`{{1/2, x/(2 + x)}, …}`), which is wrong; Woxi integrates the
elements.

### `FindIntegerNullVector` and `RootApproximant` of large machine numbers

```sh
wolframscript -code 'FindIntegerNullVector[{1., 2.5, 1.*^19}]'
# {-1379310344827586048, -3448275862068965568, 1}
woxi eval 'FindIntegerNullVector[{1., 2.5, 1.*^19}]'   # {5, -2, 0}
wolframscript -code 'RootApproximant[1.*^15 + 0.5]'
# (2000000000000001 + Sqrt[4000000000000002400000000000001])/4
woxi eval 'RootApproximant[1.*^15 + 0.5]'   # 2000000000000001/2
```

Both of Woxi's answers are exact (`5 - 2*2.5 == 0`, and `1.*^15 + 0.5` is
`2000000000000001/2`). wolframscript's lattice reduction weighs the entries
differently and finds other relations.

Woxi's lattice holds 128-bit integers, so it scales values far apart less
and misses a relation among the small ones: `FindIntegerNullVector[{1, 2,
10^30}]` is `{2, -1, 0}` in wolframscript and `FindIntegerNullVector::rnfu`
in Woxi. (Integers with a common factor are divided by it first, so
`{3 10^35, 10^35}` gives `{1, -3}` in both.)

### `FindIntegerNullVector`: sign of the relation

Woxi makes the first nonzero coefficient positive. wolframscript returns
the vector its reduction ends with: `FindIntegerNullVector[{10, 4}]` is
`{-2, 5}` there and `{2, -5}` in Woxi; `{6, 4}` is `{-2, 3}` there and
`{2, -3}` in Woxi; `{3, 2}` is `{2, -3}` in both.

### Machine-real `ReflectionMatrix` last digits

`ReflectionMatrix[{1., 2}]` is `{{0.6000000000000001, -0.7999999999999998},
{-0.7999999999999998, -0.5999999999999996}}` in wolframscript, which
normalizes the direction another way; Woxi evaluates the exact formula
`1 - 2 v_i Conjugate[v_j]/Norm[v]^2` in machine arithmetic and gets
`{{0.6, -0.8}, {-0.8, -0.6000000000000001}}`. Exact and symbolic directions
agree.

### `DistanceMatrix` of symbols with the default distance

`DistanceMatrix[{a, b}]` is `{{0, 1}, {1, 0}}` in wolframscript (symbols
compared as nominal data), and with `DistanceFunction -> EuclideanDistance`
the entries are the unevaluated `Abs[EuclideanDistance[a, b]]`. Woxi gives
`Abs[a - b]` in both.

### `NonlinearModelFit` with as many parameters as data points

```wolfram
fm = NonlinearModelFit[{{0.078, 2.5}, {0.176, 4.7}, {0.33, 7.2}},
  {p (x^q + x^r), q < 1}, {{p, 13.}, {q, 0.5}, {r, 2.5}}, x];
fm["RSquared"]
```

wolframscript emits `FittedModel::dof` ("The number of parameters 3 is not
less than the number of data values 3") and leaves `RSquared` and
`AdjustedRSquared` unevaluated as `FittedModel[…][…]`. Woxi computes them
anyway and emits no message.

### `Inverse::luc` is never issued

`Inverse[{{1., 1.}, {1., 1. + 1*^-15}}]` gives the same numbers as
wolframscript but without its "badly conditioned matrix" warning; Woxi only
reports `Inverse::sing` for an exactly zero pivot.

### `SingularValueDecomposition` of an exact matrix stays unevaluated

```sh
wolframscript -code 'SingularValueDecomposition[{{1, 2}, {3, 4}, {5, 6}}]'  # exact radicals
woxi eval 'SingularValueDecomposition[{{1, 2}, {3, 4}, {5, 6}}]'            # unevaluated
```

Only machine-precision matrices are decomposed. Demonstration
ExploratoryFactorAnalysis normalizes exact data and runs its alternating
least squares on such exact matrices.

### Symbolic `Inverse` with rational entries normalizes one sign differently

```sh
wolframscript -code 'Inverse[{{1/2, x}, {x, 1}}]'  # {{-2/(-1 + 2*x^2), (2*x)/(-1 + 2*x^2)}, {(2*x)/(-1 + 2*x^2), -(-1 + 2*x^2)^(-1)}}
woxi eval 'Inverse[{{1/2, x}, {x, 1}}]'            # {{-2/(-1 + 2*x^2), (2*x)/(-1 + 2*x^2)}, {(2*x)/(-1 + 2*x^2), (1 - 2*x^2)^(-1)}}
```

Woxi brings each entry together on its own; Wolfram gives every entry the
denominator `-1 + 2 x^2`. Polynomial matrices without rationals agree.

### Float matrices with complex eigenvalues

Wolfram complexifies the **whole** result and orders each conjugate pair with
`+I` first: `{0. + 1.*I, 0. - 1.*I, 1. + 0.*I}`. Woxi complexifies the whole
result too (n ≥ 3, via QR iteration), but sorts by decreasing magnitude only,
so exact magnitude ties between a pair and a real value can order differently
(`{0. + 1.*I, 1. + 0.*I, 0. - 1.*I}`). Complex `Eigenvectors` use unit length
with a real largest component; LAPACK's phase/sign conventions are not
reproducible. 2×2 float matrices with complex eigenvalues stay as before.

Generic dense float matrices also differ in the last 1–2 digits from
WL/LAPACK.

### Quadratic eigenvalues with a discriminant past 128 bits

`Eigenvalues[{{10^30, 1}, {1, 2}}]` is `{500000000000000000000000000001 +
Sqrt[2499…0002], 1999999999999999999999999999999/(500000000000000000000000000001
+ Sqrt[2499…0002])}` in wolframscript: the second root is written as the
product of the roots over the first, which avoids the cancellation in `a -
Sqrt[b]`. Woxi gives `500000000000000000000000000001 - Sqrt[2499…0002]`, the
form both use for small entries (`{6 + Sqrt[17], 6 - Sqrt[17]}`). Where
wolframscript switches forms was not determined.

### Eigensystems of asymmetric arbitrary-precision matrices

```sh
woxi eval 'Eigenvalues[{{1.`20, 2}, {3, 4}}]'    # {5.372281323269014, -0.3722813232690143}
woxi eval 'Eigenvectors[{{1.`20, 2}, {3, 4}}]'   # stays unevaluated
```

A real symmetric matrix with arbitrary-precision entries has an eigensystem
of arbitrary-precision numbers in Woxi, tagged with the lowest precision of its
entries (the precision Wolfram derives for them was not measured). Any other
arbitrary-precision matrix still has its eigenvalues computed in machine
arithmetic, and its eigenvectors stay unevaluated.

### Solutions that differ in form or choice

- `Solve[{(u - 0.318…)^2 + (v - 0.409…)^2 == 0.431…^2, u == -0.5 k,
  v == 1.5 k}, {u, v, k}]`, a line that touches a circle up to rounding, has one
  solution in wolframscript; Woxi keeps both of the close pair.
- `N[Root[{(3/20 + #1 - Sin[#1])^2 &, 0.468… + 0.835… I}]]` stays as it is in
  wolframscript (the zero is a double one); Woxi gives its value.
- `FindInstance[x^2 + y^2 == 25, {x, y}, Integers, 3]` picks other points of the
  circle in wolframscript. The first instance agrees.
- `DeleteDuplicates[{1.0000000000000002, 1., 2.}]` is `{1., 2.}` in
  wolframscript, and `Counts` merges such neighbors too; Woxi keeps them apart.

### Precision of `Fourier` for lengths of 10 and more

`Fourier` of arbitrary-precision data tracks the error of every element
(`src/functions/math_ast/fourier_errors.rs`). For lengths up to 9 the errors
agree with wolframscript's. An even length beyond that depends on
how it forms its factors `E^(2 Pi I k/n)`, and powers of two on a
split that is not decoded. The precision differs there by a few hundredths of
a digit for 10, 12 and 16 elements. Odd composite lengths above 9 were not
measured. Frequency steps other than 1 and -1
(`FourierParameters -> {0, 3}`) lose two digits more in wolframscript.

### Eigenvectors of arbitrary-precision symmetric matrices

Woxi gives them the signs of the machine eigenvectors, and the machine basis of
an eigenspace with a repeated eigenvalue. wolframscript's have signs of their
own (`Eigenvectors[N[{{2, 1}, {1, 3}}, 20]]` starts with `{-0.525…, -0.850…}`,
the machine one with `{0.525…, 0.850…}`), and for
`{{-1, -3, -3}, {-3, -1, -3}, {-3, -3, -1}}` another basis at 20 digits than at
40. No rule is known, and any sign and basis is an eigenvector.

### `SchurDecomposition` and `SmithDecomposition` factors are non-unique

Wolfram's LAPACK eigenvalue ordering along `t` and the column signs of `q` are
not reproducible independently (`{{1,2},{3,4}}` — WL puts −0.372 first, Woxi
5.372). Test the defining properties instead. `RealBlockDiagonalForm -> False`
(the complex Schur form) is unimplemented.

`SmithDecomposition`'s `u` and `v` differ the same way, and WL sometimes keeps
a **negative** diagonal entry in `s` (`{{1,0},{0,-2}}` stays) while Woxi always
normalizes to the canonical non-negative SNF — six probe rounds produced no
rule. Woxi's answer is the mathematically canonical one. **Not reproducible.**

### `JordanReduce` scope

Left unevaluated: eigenvalues containing `Root` objects (WL's diagonal ordering
there is neither `Eigenvalues` order nor ascending), and inexact matrices with
n ≥ 3 and repeated eigenvalues (WL clusters with a tolerance).

### `LDLDecomposition` and `FrobeniusReduce` on inexact or symbolic input

Left unevaluated. WL's float LDL shows LAPACK-internal rounding
(`D = {4., 2.0000000000000004}` where plain f64 gives exactly 2.0), and its
`FrobeniusReduce` returns precision-tagged arbitrary-precision reals whose
precision comes from internal error tracking. Symbolic matrices come back with
unsimplified algorithm-internal quotients.

Also found: `FrobeniusReduce[m, Modulus -> -5]` reproducibly **crashes** the
wolframscript kernel (exit 139); Woxi returns unevaluated.

### `BunchKaufmanDecomposition` and `PopovDecomposition`

Both deferred. Bunch-Kaufman's `BlockDiagonalMatrix` payload has encoder quirks
(a whole-matrix antidiagonal 2×2 pivot is stored as two permuted 1×1 blocks)
plus LAPACK pivot-order replication in exact arithmetic. Popov normalizes over
ℤ[x] rather than ℚ[x] — constant matrices get integer Hermite normal form,
pivots are not made monic, and rational entries get content cleared.

### `BlockUpperTriangularMatrix` / `BlockLowerTriangularMatrix`

Not constructors: they find a matrix's finest block-triangular permutation and
return a structured array. The component ordering is a Dulmage–Mendelsohn
decomposition needing a perfect bipartite matching first, and WL's tie-breaking
would be high-risk to match.

### `MatrixFunction` and `MatrixExp` on irrational results

Both produce value-correct but unsimplified, form-divergent results for
non-diagonal matrices with irrational entries — `(3E-E^3)/2-E+E^3` against WL's
`E/2+E^3/2`, `(1+Sqrt[3])/2` against WL's split `1/2+Sqrt[3]/2`. Diagonal and
integer-result cases match. `MatrixExp` on complex/rotation matrices is
value-correct but Woxi simplifies to `Cos`/`Sin` where WL 15 keeps `E^±I`
combinations.

`MatrixExp[I t m]` for a symbolic `t` and an exact 3×3 Hermitian `m` (e.g. a
Gell-Mann matrix) now evaluates, but stays in the `(1 + E^(2 I t))/(2 E^(I t))`
form because `Simplify` does not fold it to `Cos[t]`/`I Sin[t]`.

### `FourierDCTMatrix` for n ≥ 5

Values agree to ~15 digits; the radical **display** diverges — WL canonicalizes
`Sqrt[(5/8+Sqrt[5]/8)/5]` where Woxi gives `Sqrt[5/8+Sqrt[5]/8]/Sqrt[5]`, and
WL folds `2/(2 Sqrt[3])` to `1/Sqrt[3]`.

### `SymmetricReduction` two-argument form

Value correct always, but the display order diverges for some higher-degree
two-variable cases: `x^3+y^3` gives `(x+y)^3-3*x*y*(x+y)` in Woxi against WL's
`-3*x*y*(x+y)+(x+y)^3`. The three-argument form is fully conformant.

### `Symmetrize` of a symbolic tensor

`Symmetrize[T, Symmetric[{1,2,3}]]` for a bare symbol `T` should give the
explicit `(T + TensorTranspose[T, {2,1}] + …)/6`. Woxi leaves it unevaluated:
`TensorTranspose` on a symbol errors, and wolframscript's term order truncates
trailing fixed points.

### `ArrayFlatten[a, r]`

The two-argument form is unimplemented (Woxi reports `argx`). Ragged
block-tensor assembly, rarely used.

### `RotationMatrix` / `RotationTransform` about a symbolic axis

Woxi leaves a 3D rotation about a non-numeric axis unevaluated
(`RotationTransform[Pi, {0, 0, x}, {1, 0, 0}]` echoes). Wolfram does return
something, but only as an unsimplified artifact of its internal Gram–Schmidt:

```sh
wolframscript -code 'RotationMatrix[Pi, {0, 0, x}]'
# {{-((x Conjugate[x])/Abs[x]^2), 0, 0}, {0, -1, 0}, {0, 0, (x Conjugate[x])/Abs[x]^2}}
```

Note the asymmetry — entry (1,1) keeps the un-canceled `x Conjugate[x]/Abs[x]^2`
(which is just `1`) while entry (2,2) is a plain `-1`, so the two diagonal
entries of the *same* rotation print differently. A fully symbolic axis
`{a, b, c}` produces roughly 8 KB of nested `Conjugate[1/Sqrt[a Conjugate[a] +
b Conjugate[b]]]` terms, with `Sqrt[(a Conjugate[a] + b Conjugate[b])/(a
Conjugate[a])]` denominators that are singular exactly on the coordinate axes.
The output is not a canonical form (and is not a real rotation matrix for
complex components), so there is nothing stable to conform to. **Not
reproducible**; the affected unit test is listed in `EXACT_EXPR_SKIP` in
`tests/wolframscript/verify_unit_tests.ts`.

### `NumberFieldDiscriminant`

Non-maximal orders are unevaluated (`Sqrt[2]+Sqrt[3]` → WL 2304 via a full
conductor/Round-2 computation), as are non-monic minimal polynomials of degree
≥ 3.


### `MatrixPower` to a symbolic power

`MatrixPower[{{0, a}, {b, 0}}, n]` stays unevaluated. The reference page
gives the eigen-decomposition form

```text
{{(1/2) (-Sqrt[a] Sqrt[b])^n + (1/2) (Sqrt[a] Sqrt[b])^n, …}, …}
```

### `Orthogonalize[…, Dot]` orders the norm's squares differently

`Orthogonalize[{{a, b}, {x, y}}, Dot]` matches the reference page's
unsimplified Gram–Schmidt form except inside the norm: WL writes
`Sqrt[(x - (a (a x + b y))/(a^2 + b^2))^2 + (y - (b (a x + b y))/(a^2 + b^2))^2]`,
Woxi puts the `y` square first. The cause is canonical ordering:
`Sort[{-(a*(a*x + b*y))/(a^2 + b^2), -(b*(a*x + b*y))/(a^2 + b^2)}]` puts the
`b` term first in Woxi.

### `LinearSolve[m]` is not a `LinearSolveFunction`

The operator form `LinearSolve[m]` / `LinearSolve[m, opts]` stays as that
unevaluated call in Woxi (applying it to a vector solves the system); WL
returns a `LinearSolveFunction[dims, data]` object holding the factorization:

```sh
wolframscript -code 'LinearSolve[{{2, 1}, {1, 3}}, Method -> "Cholesky"]'
# LinearSolveFunction[{2, 2}, {3, True, {{{Sqrt[2], 1/Sqrt[2]}, {0, Sqrt[5/2]}}, None, 0}, …}]
woxi eval 'LinearSolve[{{2, 1}, {1, 3}}, Method -> "Cholesky"]'
# LinearSolve[{{2, 1}, {1, 3}}, Method -> Cholesky]
```

Building that factorization is also where WL's operator form reports a
matrix that is not positive definite, under other names than the
three-argument form's `LinearSolve::npdef` (which Woxi uses for both):
`CholeskyDecomposition::npdef` for an exact matrix and, for a machine one,
`LinearSolve::posdef: -- Message text not found -- ({{1., 2.}, {2., 1.}})`.

## Expression structure and evaluation

### `Table` with an inner `Infinity` count

An inner bare count is only read once the outer iterator runs, so
wolframscript reports `Table::iterb` per outer value (three times, then
`General::stop`) and returns the inner count as `{Infinity}`. Woxi checks
every iterator up front and reports it twice, keeping `Infinity` as written:

```sh
wolframscript -code 'Table[i, {i, 2}, Infinity]'
# Table[i, {i, 2}, {Infinity}]
woxi eval 'Table[i, {i, 2}, Infinity]'
# Table[i, {i, 2}, Infinity]
```

### `BooleanConvert[…, "ESOP"]` and non-Boolean variables

Woxi leaves `BooleanConvert[expr, "ESOP"]` unevaluated; wolframscript writes
the DNF with its terms made mutually exclusive (`Xor[b, !a && !b]` for
`Implies[a, b]`). `TautologyQ` and `SatisfiableQ` treat a comparison such as
`x > 1` as one more Boolean variable, where wolframscript reports
`::boolv` (and `BooleanVariables[x > 1]` is `{x <= 1}` there):

```sh
wolframscript -code 'SatisfiableQ[x > 1 && a]'   # SatisfiableQ::boolv … unevaluated
woxi eval 'SatisfiableQ[x > 1 && a]'             # True
```

### The parts of a sum with a complex number

Woxi stores `x + 2 + 3 I` as `Plus[2, x, 3 I]`, with the real and the
imaginary part of the number as separate terms. `FullForm`, `LeafCount` and
`Map` see the single `Complex[2, 3]` that wolframscript holds, but `Part`,
`Level`, `Length` and `Apply` still see three terms:

```sh
wolframscript -code '{Length[x + 2 + 3 I], List @@ (x + 2 + 3 I)}'  # {2, {2 + 3*I, x}}
woxi eval '{Length[x + 2 + 3 I], List @@ (x + 2 + 3 I)}'            # {3, {2, x, 3*I}}
```

Fixing it means storing the number as one term in `Plus`.

### Endless rewrites stop at `$RecursionLimit`, not `$IterationLimit`

```sh
wolframscript -code 'a := b; b := a; a'           # $IterationLimit::itlim … TerminatedEvaluation[IterationLimit]
woxi eval 'a := b; b := a; a'                     # $RecursionLimit::reclim … TerminatedEvaluation[RecursionLimit]
wolframscript -code 'f[x_] := f[x + 1]; f[1]'     # $IterationLimit::itlim (4096 rewrites)
woxi eval 'f[x_] := f[x + 1]; f[1]'               # $RecursionLimit::reclim
```

WL counts an expression rewritten into a new one in place (a symbol
whose value is another symbol, a call whose rule returns another call
at the top) against `$IterationLimit`; only a rewrite nested inside a
subexpression (`x = x + 1`, `z = {z}`) goes against `$RecursionLimit`.
Woxi has only the recursion limit in general (`$IterationLimit` is honored
for a few rules that rewrite to themselves), so both kinds end with
`RecursionLimit`.

### A stored value is evaluated again when a condition's symbol changes

```sh
wolframscript -code 'f[n_] /; a > 0 := n; r = Table[f[i], {i, 20}]; a = 0; r; a = 1; r[[2]]'   # f[2]
woxi eval 'f[n_] /; a > 0 := n; r = Table[f[i], {i, 20}]; a = 0; r; a = 1; r[[2]]'             # 2
wolframscript -code 'x /: Power[x, n_] /; a > 0 := 1; r = Table[x^i, {i, 20}]; a = 0; r; a = 1; r[[2]]'   # x^2
woxi eval 'x /: Power[x, n_] /; a > 0 := 1; r = Table[x^i, {i, 20}]; a = 0; r; a = 1; r[[2]]'             # 1
```

WL keeps a stored value that evaluated to itself until a symbol it
mentions changes, so a definition whose condition reads another symbol
(`a`) does not apply when that symbol changes later. Woxi reuses such a
value across assignments only when its evaluation can depend on nothing
but the own values of the symbols it mentions: every head it calls is
protected and no symbol it mentions has upvalues. Otherwise any own-value
assignment makes the next read evaluate it again, and the condition is
tested anew.

### SameQ of reals nested more than 256 levels deep

```sh
wolframscript -code 'Nest[f, 1., 300] === Nest[f, 1.0000000000000002, 300]'   # True
woxi eval 'Nest[f, 1., 300] === Nest[f, 1.0000000000000002, 300]'             # False
```

SameQ identifies machine reals one unit in the last place apart anywhere in
an expression, but Woxi's structural comparison stops at depth 256 (to stay
off the stack limit) and calls deeper differently-spelled reals different.

### A held `Infinity` is not the symbol

```sh
wolframscript -code 'ToString[FullForm[Hold[-Infinity]]]'   # Hold[Times[-1, Infinity]]
woxi eval 'ToString[FullForm[Hold[-Infinity]]]'             # Hold[DirectedInfinity[-1]]
```

Woxi stores `Infinity` as one identifier whether or not it has evaluated, so
FullForm always shows the evaluated `DirectedInfinity[1]` (and `-Infinity`
the evaluated `DirectedInfinity[-1]`). Unheld, both agree.

### A package symbol answers before its package has been loaded

```sh
wolframscript -code 'ToString[InterpolatingFunctionDomain[
                     Interpolation[{1, 4, 9, 16}]], InputForm]'
# InterpolatingFunctionDomain[InterpolatingFunction[{{1, 4}}, …]]
woxi eval 'InterpolatingFunctionDomain[Interpolation[{1, 4, 9, 16}]]'
# {{1, 4}}
```

`InterpolatingFunctionDomain` and its `InterpolatingFunctionAnatomy` siblings
live in a package a fresh kernel does not autoload, so without
`Needs["DifferentialEquations`InterpolatingFunctionAnatomy`"]` wolframscript
reads the name into `Global`` and echoes the call back. Woxi keeps every
built-in in one namespace — `Needs` on a context that ships with the language
is a no-op — so the name works either way, which makes Woxi a superset here
rather than a mismatch. Writing the `Needs` makes the two agree; there is no
way to make Woxi *withhold* the symbol without giving up the flat namespace.

A package with its own context is different: `GraphUtilities`VertexList[…]`
before any `Needs["GraphUtilities`"]` stays unevaluated in both.

### GraphUtilities` functions that shadow System symbols, loaded in an earlier input

```sh
printf 'Needs["GraphUtilities`"]\nPrint[GraphUtilities`VertexList[{a -> b}]]\n' > t.wls
wolframscript -file t.wls
# VertexList::shdw: Symbol VertexList appears in multiple contexts …
# VertexList[{a -> b}]
woxi run t.wls
# {a, b}
```

With the `Needs` in the *same* input (`Needs["GraphUtilities`"];
GraphUtilities`VertexList[{a -> b}]`) wolframscript answers `{a, b}` too. Loaded
by an earlier input, every package function whose name is also a System
symbol (`VertexList`, `ClosenessCentrality`, `AdjacencyMatrix`) stays
unevaluated after a `::shdw` warning. Woxi evaluates them however the package
was loaded, so the unit tests write the `Needs` into the same input.

### `Unevaluated` comes off for some heads and not others

The wrapper is stripped where it was verified to matter — the arithmetic and
structural operators, `SameQ`/`UnsameQ`, `Print`, and the built-ins that
already took it (`Length`, `Head`, `Sqrt`, `Options`, `Information`) — but
not as the general rule Wolfram applies, which takes every `Unevaluated[…]`
off just before the head's own rules run and puts it back if nothing was
consumed:

```sh
wolframscript -code 'Print[Unevaluated[1] < 2]'
# True
woxi eval 'Unevaluated[1] < 2'
# Unevaluated[1] < 2
```

The arithmetic comparisons are the ones this reaches. Wolfram compares the
*unevaluated* content and answers `Unevaluated[1 + 1] == 2` with the
comparison itself; Woxi would have to evaluate the content to compare it at
all, so stripping there would answer `True` where Wolfram does not. The
wrapper is therefore left in place for `==`, `<`, `>` and their relatives.

### Rubi loads and integrates, but not everything it computes agrees

The [Rubi](../../rubi.md) rule base is the densest available exercise of the
pattern matcher and the definition store: 7000 rules, all read back out of
`DownValues` and rewritten before use. It loads unmodified, integrates, and
its step display (`$LoadShowSteps = True`, `Steps`) works. On a 30-integral
sample 27 answers are character-for-character `wolframscript`'s and the
other 3 are the same function written another way; the
*IntWithStepsOfTeXForm* notebook reproduces three of its four examples
exactly. What is left, all of it ordinary Woxi behavior rather than
anything about the package:

- **Loading takes about a minute** against roughly twenty seconds under
  `wolframscript`, three with the step display.
- **`Int[Sin[x]^3*Cos[x]^2, x]` and `Int[Sin[x]*Cos[x]^3, x]`** run for
  minutes and exhaust memory. `wolframscript` answers both instantly.
- **`Int[E^x*x, x]`** is `-Gamma[2, -x]` where Rubi gives `-E^x + E^x*x`, and
  **`Int[1/(a + b*Cos[x]), x]`** reaches its arctangent through another
  substitution: a different rule fires first. Equivalent antiderivatives.
- **`x^2*Sqrt[a^2 - x^2]`** prints as `Sqrt[a^2 - x^2]*x^2` (the `Times`
  order of a power of a sum against a power of a symbol), and one
  intermediate sum of `Int[Sqrt[Tan[x]], x]` lists two `Subst` terms the
  other way round (see the ordering entries above).
- **The rule text recorded beside each step** keeps its `FreeQ` conditions
  and is written in linear box syntax rather than `DisplayForm`, and the
  rule numbers differ (7391 rules against 7300).

### A held `;`-sequence is not bracketed inside a tighter operator

```sh
wolframscript -code 'Hold[(a; b) + c]'
# Hold[(a; b) + c]
woxi eval 'Hold[(a; b) + c]'
# Hold[a; b + c]
```

`CompoundExpression` has the lowest precedence of any operator, so the
printed form re-parses as `CompoundExpression[a, Plus[b, c]]` — a different
expression. Inside a call it is right: `Hold[f[(a; b), c]]` prints as
`Hold[f[a; b, c]]`, as wolframscript does.

### Newline-separated statements become one `CompoundExpression`

```sh
wolframscript -code 'ToExpression["2\n3", InputForm, Hold]'
# Hold[2, 3]
woxi eval 'ToExpression["2\n3", InputForm, Hold]'
# Hold[2; 3]
```

The reader turns every statement separator into a `;` before parsing, so it
cannot tell a newline from one. A `;`-separated program agrees
(`ToExpression["2; 3", InputForm, Hold]` is `Hold[2; 3]` in both), and so
does a trailing `;` (`Hold[a := 1; ]`).

### `Derivative[n][f][x]` is stored flat, so structural functions see three parts

```sh
wolframscript -code 'Head[Derivative[1][g][x]]'      # Derivative[1][g]
woxi eval 'Head[Derivative[1][g][x]]'                # Derivative

wolframscript -code 'Length[Derivative[1][g][x]]'    # 1
woxi eval 'Length[Derivative[1][g][x]]'              # 3

wolframscript -code 'Apply[f, Derivative[1][g][x]]'  # f[x]
woxi eval 'Apply[f, Derivative[1][g][x]]'            # f[1, g, x]
```

Woxi stores it flat rather than as nested curried calls. The renderer prints it
correctly and `D` returns the right thing, so only structural introspection
diverges — `Head`, `Length`, `Part`, `Level`, `Map` and `Apply` all leak the
internal shape.

### `Unevaluated[…]` is not transparent to structural functions

```sh
wolframscript -code 'Unevaluated[1 + 1] // Head'   # Plus
woxi eval 'Unevaluated[1 + 1] // Head'             # Unevaluated

wolframscript -code 'Depth[Unevaluated[1 + 1]]'    # 2
woxi eval 'Depth[Unevaluated[1 + 1]]'              # 3
```

`Length`, `AtomQ` and `Head` now agree; `Depth`, `First` and `Part` still see
the wrapper (`Part[Unevaluated[1+2], 1]` gives 3 where WL gives 1). The
arithmetic consumers are also open: `Unevaluated[1+1] + 1` is
`1 + Unevaluated[1 + 1]` rather than 3, and `Total`/`Identity` behave the same
way. Woxi's model is per-consumer stripping because the real rule is not the
published "strip unless HoldAllComplete".

The same per-consumer stripping is why a wrapper a *pure function's body*
produced is stripped one level too eagerly. WL strips only wrappers written
literally in an argument list, so a produced one survives into any consumer:

```sh
wolframscript -code 'Head[(Unevaluated[Sequence[#, #^2]] &)[3]]'   # Unevaluated
woxi eval 'Head[(Unevaluated[Sequence[#, #^2]] &)[3]]'             # Sequence
```

Structural positions agree — `{0, (Unevaluated[Sequence[#, #^2]] &)[3], 9}` is
`{0, Unevaluated[Sequence[3, 3^2]], 9}` and `f[…]` keeps the wrapper in both —
and so do the strippers whose wrapper *was* literal. Only an
argument-consuming built-in (`ToString`, `Length`, `Head`) fed a produced
wrapper diverges; telling the two apart needs the literal-ness of each
argument threaded through to the built-in dispatch.

A loop body is an argument-consuming position of the same kind, so a wrapper
written there survives where WL strips it and evaluates what was inside:

```sh
wolframscript -code 'Table[Unevaluated[1 + 1], {i, 2}]'   # {2, 2}
woxi eval 'Table[Unevaluated[1 + 1], {i, 2}]'             # {Unevaluated[1 + 1], Unevaluated[1 + 1]}

wolframscript -code 'Do[Print[Unevaluated[1 + 1]], {i, 1}]'   # 2
woxi eval 'Do[Print[Unevaluated[1 + 1]], {i, 1}]'             # Unevaluated[1 + 1]
```

### A definition's bare symbol argument becomes a blank pattern

`SetDelayed` turns a plain symbol in the left-hand side's argument list into a
named pattern, so `f[x] := …` defines what `f[x_] := …` defines. WL takes the
symbol literally: the definition is stored for the single argument `x` and
matches nothing else.

```sh
wolframscript -code 'f[x] := x^2; f[5]'               # f[5]
woxi eval 'f[x] := x^2; f[5]'                         # 25

wolframscript -code 'f[x] := x^2; DownValues[f]'      # {HoldPattern[f[x]] :> x^2}
woxi eval 'f[x] := x^2; DownValues[f]'                # {HoldPattern[f[x_]] :> x^2}
```

WL also evaluates the arguments of the left-hand side before storing the
definition, which Woxi's pattern reading hides:

```sh
wolframscript -code 'i = 3; g[i] := i; DownValues[g]'  # {HoldPattern[g[3]] :> i}
woxi eval 'i = 3; g[i] := i; DownValues[g]'            # {HoldPattern[g[i_]] :> i}
```

`Set` (`=`) stores the literal argument as WL does. A symbol nested inside a
structured argument takes a third path and leaks an internal name into the
stored right-hand side:

```sh
wolframscript -code 'f[{x}] := x; DownValues[f]'      # {HoldPattern[f[{x}]] :> x}
woxi eval 'f[{x}] := x; DownValues[f]'                # {HoldPattern[f[{x}]] :> _lp0[[1]]}
```

### Sum and Product substitute their iterator instead of localizing it

`Table` and `Do` localize the iterator the way `Block` does — the symbol is
given a value for one iteration rather than replaced throughout the body — so
held positions keep it symbolic. `Sum` and `Product` still substitute, which
both burns the counter into held subexpressions and stops WL's own
recognition of a summand that does not depend on the index:

```sh
wolframscript -code 'Sum[Hold[i], {i, 2}]'      # 2*Hold[i]
woxi eval 'Sum[Hold[i], {i, 2}]'                # Hold[1] + Hold[2]

wolframscript -code 'Product[Hold[i], {i, 2}]'  # Hold[i]^2
woxi eval 'Product[Hold[i], {i, 2}]'            # Hold[1]*Hold[2]
```

### A non-terminating NestWhile returns a wrong answer instead of not terminating

```sh
wolframscript -code 'TimeConstrained[NestWhile[#/2 &, 16, UnsameQ, 2], 5, timeout]'   # timeout
woxi eval 'NestWhile[#/2 &, 16, UnsameQ, 2]'                                          # 1/2^10000
```

Successive halvings of 16 are never `SameQ`, so this iterates forever in
wolframscript. Woxi silently stops after about 10 000 iterations and returns
the value it had reached, which is neither wolframscript's behavior nor an
error.

### `Return` unwinds through ordinary argument evaluation

Wolfram treats `Return[x]` as an ordinary expression that only three things
consume (a definition body, `Do`, `Scan`), with `CompoundExpression`, `While`,
`For`, `Module`, `Block` and `With` passing it upward intact. Everything else
keeps it as a **value**: `Table[Return[1], {2}]` is `{Return[1], Return[1]}`,
`Catch[Return[1]]` is `Return[1]`, `{Return[1], 2}` and `f[Return[1]]` and
`Return[1] + 2` all stand.

Woxi raises `Return` as a signal, so each boundary must be explicit. `Table`,
`Map`, `Select` and `With` are wired; a `Return` reached by ordinary argument
evaluation still unwinds — `{Return[1], 2}` gives 1, `Catch[Return[1]]` gives
1, `Function[Return[3]][]` gives 3.

### `x = 2 x` does not recurse

wolframscript evaluates the right-hand side, assigns the own-value `x → 2*x`,
and then re-evaluates it on every lookup until `$RecursionLimit`:

```text
$RecursionLimit::reclim: Recursion depth of 30 exceeded.
TerminatedEvaluation[RecursionLimit]
```

Woxi returns `2*x` and treats the own-value as a fixed-point substitution.


### `Format[…]` is neither held nor form-aware

```sh
wolframscript -code 'Head[Format[x + y]]'          # Format
woxi eval 'Head[Format[x + y]]'                    # Plus

wolframscript -code 'Head[Format[x + y, OutputForm]]'  # Format
woxi eval 'Head[Format[x + y, OutputForm]]'            # Symbol
```

Wolfram keeps `Format[expr]` and `Format[expr, form]` unevaluated — `Length`
is 1 or 2, part 1 is the expression — and only applies a display rule, the
same model `Definition` follows.

The second argument is also ignored, so every form but `OutputForm` renders
the plain expression:

```sh
wolframscript -code 'Format[Sqrt[x], TeXForm]'      # \sqrt{x}
woxi eval 'Format[Sqrt[x], TeXForm]'                # Sqrt[x]

wolframscript -code 'Format[x/y, TeXForm]'          # \frac{x}{y}
woxi eval 'Format[x/y, TeXForm]'                    # x/y

wolframscript -code 'Format[x + y, StandardForm]'   # RowBox[{x, +, y}]
woxi eval 'Format[x + y, StandardForm]'             # x + y

wolframscript -code 'Format["ab", InputForm]'       # "ab"
woxi eval 'Format["ab", InputForm]'                 # ab
```

`StandardForm` and `TraditionalForm` want boxes, which `ToBoxes` already
produces correctly, and `TeXForm` / `InputForm` want the corresponding
renderer. An unsupported form (`Format[x^2, FullForm]`) stays unevaluated in
WL and prints as `Format[x^2, FullForm]`.

### `CellularAutomaton` refuses an explicit window it would have to allocate

```sh
wolframscript -code 'CellularAutomaton[90, {1, 0, 1}, {{{1}}, {0, 1000000000}}]'
# a billion-cell list
woxi eval 'CellularAutomaton[90, {1, 0, 1}, {{{1}}, {0, 1000000000}}]'
# CellularAutomaton[90, {1, 0, 1}, {{{1}}, {0, 1000000000}}]
```

A cyclic initial condition never grows past its own size, so nothing bounds an
explicit cell window against it; Woxi checks the window's length
arithmetically and declines rather than collecting a billion indices. The
tspec grammar and every window that fits in memory agree with WL exactly.


### `ToExpression` of a definition

`ToExpression["h[x__] := {x}; h[1, 2]"]` gives `h[1, 2]` while
`ToExpression["zz = 7; zz + 1"]` gives 8 — definitions made through
`ToExpression` do not take effect for the rest of the same string.

### `Context` of an unknown context

`Context["zzz`abc"]` returns `"zzz`"` in Woxi; wolframscript reports
`Context::notfound` and stays unevaluated.

### `Module` rename artifacts and `InformationData`

`Module` locals are named `loc$1` here and `loc$` in wolframscript (and the
counter value is a session number that can never be pinned), and
`InformationData` prints its keys unquoted. wolframscript also carries its own
`WolframScript`` context, which Woxi has no equivalent for — so a bare
`$ContextPath` can never match.

### Legacy package names

Any `Combinatorica`…`, `PolyhedronOperations`…` or `HypothesisTesting`…`
symbol Woxi implements (e.g. `UnrankPermutation`, `Truncate`, `Stellate`,
`MeanTest`, `MeanDifferenceTest`) evaluates where wolframscript leaves it
unevaluated, because the package is not loaded. Woxi has no package system for
`Needs` to load into, so the qualified names are always live. With the package
loaded the results agree.

The legacy ``BarCharts`BarChart`` (with the package loaded, also a bare
`BarChart`) draws only one list of heights with `BarLabels` and `BarSpacing`; several
datasets, `BarValues`, `BarOrientation` and the edge options leave it
unevaluated, and loading the package prints no `BarChart::shdw`. Unverified
against wolframscript: the drawing follows the package's 14.1 snapshots
(`1/GoldenRatio` high, bars `0.8` wide in the `GeneralizedBarChart` style).
`Get` finds a shipped package named in another letter case
(`Get["Barcharts`"]`) as on macOS and Windows; on Linux wolframscript reports
`Get::noopen`.
Bars are `1 - BarSpacing` wide, so `BarSpacing -> 1` draws zero-width bars
(only their edges show). A 14.1 snapshot of a chart with `BarSpacing -> 1`
shows filled bars about `0.2` wide instead; the rule behind that width has
not been verified against wolframscript.

`PolyhedronOperations`Truncate` of a closed solid appends one cap face per
cut-off vertex after the corner-cut faces (as `{cutFaces, {caps…}}`); the
geometry is that of a truncation, but the order and nesting of those faces
have not been checked against wolframscript.

`PolyhedronOperations`Geodesate` lists each face's order-n triangles row by
row from the face's first corner (a non-triangular face is first fanned into
triangles to its centroid); the geometry is the projected tessellation, but
the order of those triangles has not been checked against wolframscript.

`Needs["PolyhedronOperations`"]` does put that context on `$ContextPath` (so a
bare `Truncate` read afterwards is the package's), but for `Combinatorica`` and
`HypothesisTesting`` `Needs` does not, so where
wolframscript prints `OneSidedPValue -> …` after
`Needs["HypothesisTesting`"]`, Woxi prints the qualified
`HypothesisTesting`OneSidedPValue -> …` — the same expression, spelled in
full. For the same reason a bare `MeanTest` never resolves to the package's
symbol here. Compare through `property /. …`, not on the printed rule.

`HypothesisTesting`MeanTest[data, mu0]` with a symbolic `mu0` (including
`Automatic`, which the package does *not* read as 0) or symbolic `data` stays
unevaluated in Woxi; wolframscript builds a symbolic `Piecewise` of
`BetaRegularized` branches out of it. `MeanDifferenceTest` with matrix samples
stays unevaluated too — the package's own matrix handling there is broken,
producing a `StudentTDistribution` over a *list* of degrees of freedom.

### `$VersionNumber` is a string

Woxi returns its version *string* (`v0.3.0-46-g…`) rather than a number, so
`ToString[$VersionNumber]` and any `$VersionNumber >= 9` test break.

Likewise `$Version` reads `Woxi <commit>` instead of `14.x.y for Linux …`, so
code that branches on its first character (`StringTake[$Version, 1] == "1"`
to tell version 10+ from older releases) takes the pre-10 branch: a notebook
then keeps `Quantity` values where it meant to call `QuantityMagnitude`.

### `Animate` with an option it does not know

`Animate[…]` evaluates to wolframscript's `Manipulate` (animator controls,
sorted options, the `"Animate"` defaults). An unknown option
(`Appearance -> None`, `ImageSize -> 100`) is dropped with
`Animate::unknop` in both. wolframscript also prints three
`OptionValue::nodef` messages first, which Woxi does not.

### `Manipulate`'s `Initialization` is not scoped

`Manipulate[…, Initialization :> (f[x_] := …)]` leaves `f` defined in the
global scope, so a later cell sees it. wolframscript keeps it inside the
`DynamicModule` the Manipulate wraps itself in and `f[3]` echoes back. Woxi has
no such module, and its controls re-resolve the body on every frame, so the
definitions have to outlive the call.

Running `Initialization` at evaluation time also resolves control bounds that
reference what it defines. A text front end never displays the
`DynamicModule`, so wolframscript never runs `Initialization` at all and
evaluates such a bound against an undefined symbol:

```sh
wolframscript -code 'Manipulate[func[[n]], {{n, 1, "which"}, 1, Length[func], 1}, Initialization :> (func = {a, b, c, d})]'
# Manipulate[func[[n]], {{n, 1, which}, 1, 0, 1}, Initialization :> (func = {a, b, c, d})]
woxi eval 'Manipulate[func[[n]], {{n, 1, "which"}, 1, Length[func], 1}, Initialization :> (func = {a, b, c, d})]'
# Manipulate[func[[n]], {{n, 1, which}, 1, 4, 1}, Initialization :> (func = {a, b, c, d})]
```

Woxi matches the *notebook* here rather than the CLI: `4` is the slider
maximum a front end shows (this is the shape of the "Function Explorer 3D"
Demonstration), and Woxi Studio reads its controls out of exactly this
expression. A `0` conformant with wolframscript would leave that
Demonstration with an empty slider.

### `Manipulate` controls are bound dynamically, not lexically

Wolfram's `DynamicModule` renames a Manipulate's control variables in its
body (and `Initialization`), so a function defined elsewhere that mentions
a control's name sees the global symbol, not the control's value. Woxi binds
controls with `Block` (or as scoped globals in Woxi Studio), so such a
function does see the value. The visible case, a rule in the body that
rebinds a control name (`Entity["Isotope", isotope_] -> isotope`), is
handled by renaming that rule's own variables first (`isotope$_ ->
isotope$`); a global function reading a control name is not.

### A shadowed later specification of a nested multi-spec `With`

`With[{x = 5}, Hold[With[{y = x}, {x = 1}, {x, y}]]]` is
`Hold[With[{y = 5}, {x = 1}, {x, y}]]` in wolframscript; Woxi renames the
inner `y` to `y$` because it does not see that the later `{x = 1}` shadows
the outer `x` in the body.


### A written `Derivative[n, f]` is read as `Derivative[n][f]`

Woxi stores an evaluated `Derivative[n][f]` flattened as `Derivative[n, f]`,
so a call written with several arguments is taken for that form, while
wolframscript leaves it as written:

```sh
wolframscript -code 'Derivative[1, a]'
# Derivative[1, a]
woxi eval 'Derivative[1, a]'
# Derivative[1][a]
```

The same goes for `Derivative[{1, 2, 3}, Foo -> 1]`, which Woxi prints as
`Derivative[{1, 2, 3}][Foo -> 1]`.

### Canonical order of strings is a multi-level collation

```sh
wolframscript -code 'ToCharacterCode[Sort[FromCharacterCode /@ {9825, 9824, 9827, 9826}]]'
# {{9827}, {9826}, {9825}, {9824}}
woxi eval 'ToCharacterCode[Sort[FromCharacterCode /@ {9825, 9824, 9827, 9826}]]'
# {{9824}, {9825}, {9826}, {9827}}
wolframscript -code 'ToCharacterCode[Sort[{"!&", "@", "!"}]]'   # {{33}, {64}, {33, 38}}
```

Woxi compares strings character by character (case-insensitively, then
lowercase first) with code-point ranks plus a few hand-placed letters.
WL's order (#3988, analyzed 2026-12-15):

- Single characters follow a fixed table that is neither code-point nor
  Unicode (DUCET) order: `!@#%^&*()_-+=~`{[}]|\<>.,;"?'/:`, then the
  control characters, …; suits run ♣ ♦ ♥ ♠. Exporting
  `Sort[FromCharacterCode /@ Range[65533]]` gives the table; it has about
  1100 code-point runs. Within a case pair WL's choice differs from
  `char::to_lowercase` (`Ą` before `ą`, and `ÿ`/`Ÿ` are not adjacent).
- Longer strings are not compared lexicographically by that table.
  Punctuation, symbols and several letters (`ą`, `Ł`'s neighbors, Cyrillic
  `а`, `☆`) are ignorable at the first level: `"ąL[B"` and `"аL[ñ"` sort
  among the words starting with `L`, and `"@"` sorts before `"!&"`.

Matching it needs an implementation of that collation (levels and the
ignorable set), validated on random strings against wolframscript.

## Lists, associations and structured objects

### `BinCounts` with more bins than fit in memory

`BinCounts[{1, 2}, {0, 10, 10^-10}]` asks for 10^11 bins. wolframscript
allocates them; Woxi reports `General::nomem` and `Throw::sysexc` before
allocating, as it does for other allocations too large for the machine.

### `AssociationThread` of a key with no values

`AssociationThread[x, {}]` is `<|x -> List|>` in wolframscript, though
`Thread[x -> {}]` is `{}`; Woxi gives `<||>`.

### `Permutations::toobig` triggers at a fixed size

WL refuses a `Permutations` result with `::toobig` when it would not fit in
the machine's free memory, and builds its packed array otherwise. Woxi's
owned `Expr` tree costs far more per element, so it refuses anything over
2^26 nodes. That means `Permutations[Range[11]]` (479M nodes) is refused
even where wolframscript, with enough RAM, returns all 39916800 permutations.
`::fac` and `::len` do not depend on memory, and those match.

### ListCorrelate / ListConvolve: the 7th argument (a level specification)

The overhang path (`k` / `{kL, kR}`, padding, generalized `g`/`h`) now
matches wolframscript for a kernel and array of equal rank ≥ 2 too — one
offset per dimension, each a scalar or `{kL, kR}` pair, with scalar padding
or cyclic wraparound extending the edges per dimension. Only a per-dimension
padding *array* and a rank mismatch between kernel and data still leave the
call unevaluated. The 7th argument, a level specification, remains
unimplemented for every rank:

```sh
wolframscript -code 'ToString[ListCorrelate[{x, y}, {a, b, c}, 1, p, Times, Plus, 1], InputForm]'
# {a*x + b*y, b*x + c*y, c*x + p*y}
woxi eval 'ListCorrelate[{x, y}, {a, b, c}, 1, p, Times, Plus, 1]'
# ListCorrelate::argb: called with 7 arguments; between 2 and 6 arguments are expected.
```

### `MusicScale` of a name stays raw

wolframscript resolves a named scale to its association form; Woxi leaves it
as written, so it also prints that way in messages:

```sh
wolframscript -code 'InputForm[MusicScale["CMajor"]]'
# MusicScale[<|Name -> Major, Tonic -> MusicPitch[<|Key -> C, Accidental -> 0|>]|>]
woxi eval 'InputForm[MusicScale["CMajor"]]'
# MusicScale["CMajor"]
```

`MusicPlot[MusicScale["CMajor"]]` therefore reports
`… instead of MusicScale[CMajor].` where wolframscript writes
`… instead of -MusicScale-.`

### `MusicNotation` is a Woxi extension

`MusicScore` and `MusicPlot` accept `MusicNotation -> "PianoRoll" |
"SheetMusic"` (default `Automatic`, the piano roll), which is not yet part of
the Wolfram Language. wolframscript answers it with `MusicScore::optx`, and
`Options[MusicScore]` lists it only in Woxi:

```sh
wolframscript -code 'Options[MusicScore]'   # {MusicTempo -> Automatic}
woxi eval 'Options[MusicScore]'             # {MusicTempo -> Automatic, MusicNotation -> Automatic}
```

### Total groups negative levels globally rather than per parent

```sh
wolframscript -code 'Total[{{1, 2}, {3, {4, 5}}}, {-1}]'   # {3, {3, 9}}
woxi eval 'Total[{{1, 2}, {3, {4, 5}}}, {-1}]'             # {{1, 2}, {3, 9}}
```

Woxi reads `{-1}` as the deepest level of the whole expression — level 3 here,
so it answers `Total[…, {3}]`. wolframscript sums the depth-1 parts grouped by
their immediate parent, which leaves the depth-1 atom `3` alone and reduces
only `{4, 5}`.

Every other head measures a negative level as the part's own depth; `Total`
is the exception because its traversal also carries `AllowedHeads` and the
head-preservation rules.

### AssociationThread does not take a scalar key

```sh
wolframscript -code 'AssociationThread[3, {1, 2}]'      # <|3 -> 2|>
wolframscript -code 'AssociationThread["ab", {1, 2}]'   # <|ab -> 2|>
woxi eval 'AssociationThread[3, {1, 2}]'                # AssociationThread[3, {1, 2}]
```

A scalar *value* is shared across the keys, but a scalar *key* against a list
of values keeps only the last value, which is peculiar enough that
generalizing from two examples would be guessing. Left unevaluated on purpose;
it echoes rather than aborting.

### Mixed association/list set operations

`Union`, `Intersection` and `Complement` mixing an association with a list stay
unevaluated in both engines, but WL emits `::heads` where Woxi emits
`::normal`.

### `Take` with a zero start index

`Take[{1,2,3}, {0, -1}]` and `{0, 3}` are `{}` in wolframscript and an error in
Woxi. Every other `{0, n}` errors in WL too, so the rule there is obscure.

### SparseArray slices and `Select`

- `sa[[1]]` and `sa[[All, 2]]` return a dense list (or, for `[[All, 2]]`,
  garbage) where WL returns a **sparse** sub-array.
- `Select[sa, pred]` returns a broken `SparseArray[]`. WL returns a dense list
  when the background value fails the predicate and stays sparse when it
  passes — a predicate-dependent choice.
- `SparseArray op list` and `SparseArray + SparseArray` return a dense list in
  Woxi where WL keeps the result sparse. The values match through `Normal`.
- `Map[f, sa]` at rank ≥ 2 densifies; WL keeps the sub-rows sparse.
- `AdjacencyMatrix[g]` returns a dense matrix rather than a `SparseArray`, so
  `AdjacencyMatrix[g] // MatrixForm` prints differently.

### `CoefficientArrays` linear-term entries are stored in an unsorted order

**Not reproducible.** For a single polynomial WL stores the degree-1
`SparseArray` entries in an internal order that is not the variable order, so
the raw `SparseArray[…]` (e.g. its `InputForm`) differs while `Normal` agrees:

```sh
wolframscript -code 'CoefficientArrays[x + y + z, {x, y, z}] // InputForm'
# {0, SparseArray[Automatic, {3}, 0, {1, {{0, 3}, {{2}, {3}, {1}}}, {1, 1, 1}}]}
woxi eval 'CoefficientArrays[x + y + z, {x, y, z}] // InputForm'
# {0, SparseArray[Automatic, {3}, 0, {1, {{0, 3}, {{1}, {2}, {3}}}, {1, 1, 1}}]}
```

The order depends on the variable count and the order the variables are
listed in (`{x, y, z}` → `2, 3, 1`; `{z, x, y}` → `2, 1, 3`;
`{x, y, z, w}` → `2, 3, 1, 4`), not on the polynomial's terms. Woxi sorts.

### `Threaded[scalar]` gives garbage

```sh
wolframscript -code 'Threaded[1] + {1,2,3}'
# Threaded::rarray … and the operation unevaluated as {1, 2, 3} + Threaded[1]
woxi eval 'Threaded[1] + {1,2,3}'
# {Threaded[2], Threaded[3], Threaded[4]}
```

The `Threaded` argument must be rank ≥ 1; a scalar inner is invalid. A
two-argument special case was tried and reverted because it turned the
three-argument case from garbage into a crash.

### `Threaded` of a shorter list is not rejected

```sh
wolframscript -code '{1, 2} + Threaded[{1}]'
# Threaded::thrdims … and {1, 2} + Threaded[{1}] unevaluated
woxi eval 'Plus[{1, 2}, Threaded[{1}]]'
# {Threaded[{2}], Threaded[{3}]}
```

The infix form emits `Thread::tdlen` instead. `Threaded[list]` must match
the trailing dimensions of the other operand, and `try_threaded_op` does not
check that.

### An infix `Plus`/`Times` chain threads over lists pairwise

```sh
wolframscript -code 'd + {b, c} + {a}'
# Thread::tdlen … d + {a} + {b, c}
woxi eval 'd + {b, c} + {a}'
# Thread::tdlen … {a} + {b + d, c + d}
```

The parser keeps `a + b + c` as a chain of `BinaryOp` nodes and
`evaluate_binary_op_chain` combines them two at a time, so `d` is broadcast
into `{b, c}` before the length mismatch with `{a}` is seen. `Plus[d, {b, c},
{a}]` threads all three at once and matches. Fixing it means making the chain
evaluator n-ary for the Flat heads.

### `ReplaceAll` head replacement in two exotic corners

- Association under a symbol blank: Woxi descends into keys and values keeping
  the association form (`<|f[k] -> f[v]|>`); WL gives
  `f[Association][k -> f[v]]`, leaving keys and the inner `Rule` head alone.
- Held infix: `Hold[2+a] /. x_Symbol :> f[x]` leaves the inner *held* `Plus`
  head unrewritten (`f[Hold][2 + f[a]]` against WL's
  `f[Hold][f[Plus][2, f[a]]]`).

### A failed nested `Part` rebuilds the whole chain

wolframscript leaves `Part[m, 3]` unevaluated and applies the next index to
*that* expression, so `m[[3]][[1]]` returns `m` and `m[[1]][[1]][[1]]` reports
`Part::partd: Part specification 1[[1]]`. Woxi rebuilds the chain against the
base and prints `{{1, 2}, {3, 4}}[[1,1,1]]`. Both agree on every in-range read;
this shows only on the error path.

### `DateInterval` canonical form

Woxi canonicalizes to a 4-argument form with `"Day"` granularity; current
wolframscript produces a **6-argument** form and derives granularity from the
input (`Year` for a pair of year `DateObject`s). Both the arity and the
granularity diverge. The 2- and 3-argument constructor calls fall through
unevaluated.

### `Duration` of a `Video`, `DateInterval` or `Play`

Valid objects with no message, but unmeasured — silently unevaluated. An
interval-form `SoundNote` has absolute-placement semantics that are also not
modeled.

### `InterpolatingFunction`'s raw InputForm

WL prints its internal representation
(`InterpolatingFunction[{{1, 3}}, {5, 3, 0, {3}, {3}, 0, …}, …]`) while Woxi
prints `InterpolatingFunction[domain, data, order]`. The property queries
(`"Domain"`, `"Grid"`, `"ValuesOnGrid"`, …) all match.

### `Compile` produces a different object

Woxi's two-part `CompiledFunction[specs, body]` is nothing like WL's
eight-part bytecode object, so the printed form can never match. The binding
rules (untyped defaults to `_Real`, element-by-element conversion of rank-n
real arguments, result type following the signature) do conform.
Since that two-part form (and a version-less notebook dump) is not WL's
eight-part one, evaluating it again does not report
`CompiledFunction::argrx`; other argument counts still do.

### `TimeSeries` and `TemporalData`

The installed wolframscript (Tabular-backed internals) disagrees with Woxi's
verified tests on several points — 0-based `"Times"`, `Length` counting points,
`Part` giving a `{time, value}` pair, `"Values"` as a `TabularColumn`. These
are **version drift**, not Woxi bugs. Likewise `Mean`/`Variance`/`Median`/
`StandardDeviation` of a whole-valued series return machine reals in
wolframscript (its packed `Integer64` column being promoted) and stay exact in
Woxi.

Still genuinely open: WL keeps a `TemporalData[Automatic, {…}, False, version]`
internal form that Woxi normalizes to `TimeSeries`, and `MovingMap[f, x, 0]`
should report `MovingMap::wsizen` (WL then returns a mangled `DisplayForm`
value that is not worth reproducing, so Woxi's width check is silent).

### `Dataset` variance

`Variance[Dataset[{1., 2., 3.}]]` is `1` against WL's `1.0000000000000002` —
the float-noise class above.

### GeoGraphics has no map tiles and no landmark positions

Woxi draws GeoGraphics over a bundled low-resolution (1:110m) country
outline. A `GeoStyling["StreetMap"]` or `GeoStyling["Satellite"]` background
needs Wolfram's online map tiles, so a zoomed-in map (e.g. a disk of a few
kilometers) shows plain land. Only countries, divisions and the bundled
cities have coordinates: a landmark entity such as `Entity["Building", …]`,
`Entity["Mountain", …]` or `Entity["Castle", …]` has no position, so a
`GeoDisk` around one draws nothing and the map falls back to the whole
world.

### `EntityValue` with an unknown association form

With a store registered by `EntityRegister[EntityStore[…]]`,
`EntityValue[Entity["Pet", "cat1"], "Age", "NoSuchForm"]` recurses in
wolframscript 15 until `$RecursionLimit` (`TerminatedEvaluation[
RecursionLimit]`). Woxi leaves the call unevaluated. Not reproduced: the
recursion is a defect.


## Patterns, strings and parsing

### `DictionaryLookup` in other languages

wolframscript ships dictionaries for other languages
(`DictionaryLookup[{"French", "chat"}]` is `{"chat"}`); Woxi has only the
English word list and reports `DictionaryLookup::nodict` for any other
language.

### An empty list of string patterns

With `{}` as the pattern, `StringCount["abc", {}]` is `{}` (not `0`),
`StringSplit["a b", {}]` is the string `"a b"` itself (not `{"a b"}`), and
`StringPosition["abc", {}]` reports `StringPosition::argctu` and stays
unevaluated (Woxi gives `{}`). Woxi treats `{}` as alternatives that match
nothing everywhere.

### A whole pattern that is optional gives no `Optional::optloose`

wolframscript warns twice when the entire pattern handed to `MatchQ`,
`Cases`, `FirstCase` and the like is an `Optional`, since there is no
enclosing expression to supply the default from. Woxi matches silently:

```sh
wolframscript -code 'MatchQ[1, x_:0]'
# Optional::optloose: Optional pattern x_:0 has no enclosing pattern, so no optional value can be matched.
# (the same line again)
# True
woxi eval 'MatchQ[1, x_:0]'   # True
```

### A tagged assignment cannot have a curried left-hand side

```sh
wolframscript -code 'f /: g[a_][f[_]] := 1; UpValues[f]'
# {HoldPattern[g[a_][f[_]]] :> 1}
woxi eval 'f /: g[a_][f[_]] := 1; UpValues[f]'
# {HoldPattern[g[a_, f[_]]] :> 1}
```

`tag /: lhs := rhs` reads its left-hand side as a single call, so the two
bracket groups of `g[a_][f[_]]` are merged into one argument list and the
rule that gets stored fires on `g[1, f[2]]` instead. The upvalue store keys a
rule by one head and a flat parameter list, which a subvalue-shaped rule has
nowhere to go in; `g[a_][f[_]] := 1` *without* a tag is fine (it becomes a
`SubValues` entry). Reached through `Hold`/`ReleaseHold` the same definition
reports `TagSetDelayed::tagpos` and defines nothing.

### `x_ y_` is mis-parsed

```sh
wolframscript -code 'Hold[x_ y_] // FullForm'
# Hold[Times[Pattern[x, Blank[]], Pattern[y, Blank[]]]]
woxi eval 'Hold[x_ y_] // FullForm'
# Hold[Pattern[x, BlankSequence[y_]]]
```

The parser merges the two `_` across the space into a `BlankSequence` whose
head becomes `y_`. `x_ + y_` parses correctly; only the implicit-times
juxtaposition is broken, so any implicit-times product of patterns is affected
(`ReplaceList[a b c, x_ y_ :> {x,y}]` gives `{}` where WL gives six splits).
Writing `Times[x_, y_]` explicitly works.

### A bare `Span` cannot follow a `Rule`

`a -> 2 ;; 3` fails to parse ("expected SpanSep"); WL reads it as
`Rule[a, Span[2,3]]` because `;;` binds tighter than `->`. Parenthesizing
works. This blocks the documented `StringExtract[s, sep -> i ;; j]` form.
`X::y` on the right of `->`/`:>` fails the same way.

### `f[{1, 2} // Total -> 3]` does not parse

WL reads it as `{1,2} // (Total -> 3)`, i.e. the postfix *function* is the rule.
Making the rule's left side a postfix application parses it with the wrong
precedence, which is worse than the parse error.

### `(a|b)|c` loses its grouping

Explicit parentheses should give `Length` 2 (nested) in WL; Woxi's parser
produces the same flat 3-argument form as `a|b|c`. The same holds for every
flattened operator chain built from `BinaryOp` nodes: `Hold[a + (b + c)]` is
`Plus[a, b, c]` (WL `Plus[a, Plus[b, c]]`), `Hold[(a b) c]` is
`Times[a, b, c]`, and `MakeBoxes[-(x y)]` boxes as `-x y` where WL keeps
`RowBox[{"-", RowBox[{"(", …, ")"}]}]` — the parse tree does not record the
parentheses, and box formation merges a unary minus into its product
operand because Factor-style results built with `neg1(product)` stand for
the flat evaluated `Times[-1, …]`.

### Parse-time messages do not exist

`{a,,b}` and `f[a,]` parse to `Null` as they should, but wolframscript also
prints `Syntax::com: Warning: comma encountered with no adjacent expression.`
once per omitted comma, at read time. Woxi has no parse-time message channel at
all — wiring one through the AST conversion would duplicate the warning,
because a cell is parsed more than once per evaluation. The same absence means
a `\!\(…\)` escape with a bad form tag is left literal rather than reported as
`MakeExpression::boxfmt`.

### Empty matches are dropped

```sh
wolframscript -code 'StringCases["abcd", ___]'                    # {abcd, }
woxi eval 'StringCases["abcd", ___]'                              # {abcd}

wolframscript -code 'StringCases["abcd", ___, Overlaps -> True]'  # {abcd, bcd, cd, d, }
```

`StringPosition["abcd", ___]` likewise drops WL's trailing `{5, 4}`. The
default and `Overlaps -> True` paths exclude empty regex matches and never
visit the position one past the last character; the `Overlaps -> All` path
handles them correctly.

### `Overlaps -> All` with zero-width assertions

Any zero-width assertion other than a leading `StartOfString` or trailing
`EndOfString` is evaluated against the probed slice rather than the whole
string, so `WordBoundary ~~ __` under `Overlaps -> All` diverges.

### String pattern back-references need backtracking

A repeated pattern name is a back-reference (`x_ ~~ x_` matches two equal
characters). The regex engine has none, so Woxi emits a duplicate capture and
compares the two after the match — which cannot backtrack to find an
*alternate* assignment. Fine for fixed-width single-character blanks;
variable-width (`x__ ~~ x__`) greedy assignment can miss a valid split.

### Look-around and back-references in `RegularExpression`

`RegularExpression["(?=[A-Z])"]` cannot compile (Woxi now reports
`RegularExpression::badregex` and leaves the call unevaluated rather than
aborting). WL supports look-around and `\1`.

### `DatePattern` element coverage

`AMPM`, `Quarter`, `YearShort` and other element names are unimplemented, as is
`DateDelimiters`-style probing beyond the four verified separators `[/-.:]`.

### `Longest`/`Shortest` in a definition

The rule path (`/.`, `Cases`, `MatchQ`) honors them; the **definition** path
strips them, so `f[Longest[x__], y__] := …` splits shortest-first.

### Unimplemented argument forms found by diffing against `SyntaxInformation`

Woxi's arity table can be diffed mechanically against wolframscript's own
declared signatures:

```wolfram
(* for each implemented function name *)
"ArgumentsPattern" /. SyntaxInformation[Symbol["System`" <> name]]
```

Counting the required and optional slots (skipping anything with
`OptionsPattern` or a `BlankSequence`, which are unbounded) and comparing
against Woxi's declared maximum turns up every documented argument form that
is missing. The sweep originally found 80; the 58 below are what is left.

is missing. The sweep originally found 80; the 59 below are what is left.

Each one is a form wolframscript accepts and Woxi rejects on arity — so the
failure mode is an `::argt` / `::argb` / `::argx` message rather than a wrong
answer, which makes them safe but individually invisible.

| Function | Woxi | WL up to | `ArgumentsPattern` |
| --- | --- | --- | --- |
| `AiryAiZero` | 1–1 | 2 | `{_, _.}` |
| `AiryBiZero` | 1–1 | 2 | `{_, _.}` |
| `ArcCurvature` | 2–2 | 3 | `{{__}, _, _.}` |
| `BesselYZero` | 2–2 | 3 | `{_, _, _.}` |
| `BooleanMaxterms` | 2–2 | 3 | `{_, _., _.}` |
| `BooleanMinterms` | 2–2 | 3 | `{_, _., _.}` |
| `CenterArray` | 1–3 | 4 | `{_, _., _., _.}` |
| `CharacterName` | 1–1 | 2 | `{_, _.}` |
| `ConstantArray` | 2–2 | 3 | `{_, _, _.}` |
| `CoordinateBoundingBoxArray` | 1–3 | 4 | `{{_, _}, _., _., _.}` |
| `CoordinateBoundsArray` | 1–3 | 4 | `{{__}, _., _., _.}` |
| `Correlation` | 1–2 | 3 | `{_, _., _.}` |
| `Counts` | 1–1 | 2 | `{_, _.}` |
| `Covariance` | 1–2 | 3 | `{_, _., _.}` |
| `DigitCount` | 1–3 | 4 | `{_, _., _., _.}` |
| `DigitSum` | 1–2 | 3 | `{_, _., _.}` |
| `FindLinearRecurrence` | 1–1 | 2 | `{_, _.}` |
| `FrenetSerretSystem` | 2–2 | 3 | `{{__}, _, _.}` |
| `GammaDistribution` | 2–2 | 4 | `{_, _, _., _.}` |
| `GompertzMakehamDistribution` | 2–2 | 4 | `{_, _, _., _.}` |
| `GroupOrbits` | 2–2 | 3 | `{_, Optional[{__}], _.}` |
| `GroupStabilizer` | 2–2 | 3 | `{_, {__}, _.}` |
| `Groupings` | 2–2 | 3 | `{_, _, _.}` |
| `Head` | 1–1 | 2 | `{_, _.}` |
| `ImageAdjust` | 1–2 | 4 | `{_, _., Optional[{_, _}], Optional[{_, _}]}` |
| `Inner` | 3–4 | 5 | `{_, _, _, _., _.}` |
| `InverseChiSquareDistribution` | 1–1 | 2 | `{_, _.}` |
| `InverseErf` | 1–1 | 2 | `{_, _.}` |
| `InverseGammaDistribution` | 2–2 | 4 | `{_, _, _., _.}` |
| `InverseGaussianDistribution` | 2–2 | 3 | `{_, _, _.}` |
| `KendallTau` | 2–2 | 3 | `{_, _., _.}` |
| `Latitude` | 1–1 | 2 | `{_., _.}` |
| `LatitudeLongitude` | 1–1 | 2 | `{_., _.}` |
| `LegendreP` | 2–3 | 4 | `{_, _, _., _.}` |
| `LegendreQ` | 2–3 | 4 | `{_, _, _., _.}` |
| `ListConvolve` | 2–6 | 7 | `{_, _, _., _., _., _., _.}` |
| `ListCorrelate` | 2–6 | 7 | `{_, _, _., _., _., _., _.}` |
| `Longitude` | 1–1 | 2 | `{_., _.}` |
| `MaximalBy` | 1–3 | 4 | `{_, _., _., _.}` |
| `MinimalBy` | 1–3 | 4 | `{_, _., _., _.}` |
| `NotebookDirectory` | 0–0 | 1 | `{_.}` |
| `ParentDirectory` | 0–1 | 2 | `{_., _.}` |
| `PerfectNumber` | 1–1 | 2 | `{_, _.}` |
| `PolyLog` | 2–2 | 3 | `{_, _, _.}` |
| `PositionLargest` | 1–2 | 3 | `{_, _., _.}` |
| `Precedence` | 1–1 | 2 | `{_, _.}` |
| `QuantityQ` | 1–1 | 2 | `{_, _.}` |
| `RiceDistribution` | 2–2 | 3 | `{_, _, _.}` |
| `SpearmanRho` | 2–2 | 3 | `{_, _., _.}` |
| `Subsequences` | 1–2 | 3 | `{_, _., _.}` |
| `SubsetReplace` | 1–2 | 3 | `{_, _., _.}` |
| `Symmetrize` | 1–1 | 2 | `{_, _.}` |
| `SyntaxQ` | 1–1 | 2 | `{_, _.}` |
| `ToBoxes` | 1–1 | 2 | `{_, _.}` |
| `Uncompress` | 1–1 | 2 | `{_, _.}` |
| `Unique` | 0–1 | 2 | `{_., Optional[{__}]}` |

Notes on the ones already looked at:

- `MinimalBy` / `MaximalBy` / `DigitCount`: wolframscript appears to *ignore*
  the extra trailing argument (`MinimalBy[{{1,2},{3,1},{2,5}}, Last, 2, x]`
  gives the same answer as without `x`), so there may be nothing to match.
- `Counts[list, n]`: wolframscript rejects a non-list second argument with
  `Counts::invl`, so the slot is not a useful form either.
- `PositionLargest`: the remaining slot is an *orderfun*, but
  wolframscript rejects `Greater` and `Less` there with `::nord3` (it wants
  an `Order`-style comparison returning ±1/0). `PositionSmallest[list, n, p]`
  is implemented for such comparisons (e.g. `AlphabeticOrder`); `Greater` /
  `Less` stay unevaluated without the `::nord3` message.
- The generalized distribution constructors (`GammaDistribution` 2→4,
  `InverseGammaDistribution` 2→4, `GompertzMakehamDistribution` 2→4,
  `RiceDistribution` 2→3, `InverseGaussianDistribution` 2→3,
  `InverseChiSquareDistribution` 1→2) have real closed forms, but their
  output is `Piecewise` wrapping `GammaRegularized`, `LaguerreL` and nested
  `Gamma` quotients. Matching wolframscript there means matching its exact
  symbolic canonicalization.

```sh
wolframscript -code 'ToString[PDF[GammaDistribution[a, b, g, m], x], InputForm]'
# Piecewise[{{(g*((-m + x)/b)^(-1 + a*g))/(b*E^((-m + x)/b)^g*Gamma[a]), x > m}}, 0]
woxi eval 'PDF[GammaDistribution[a, b, g, m], x]'
# GammaDistribution::argrx: GammaDistribution called with 4 arguments; 2 arguments are expected.
```

A second sweep, comparing declared arities against the arities the dispatch
actually handles, found these still open: `Transliterate[s, scheme]`,
`SumConvergence[f, n, Assumptions -> …]`, `LexicographicSort[list, ord]`,
`SavitzkyGolayMatrix[r, order, deriv]`, and the 3-argument forms of
`ClusteringComponents`, `ComponentMeasurements`, `ImageValue`,
`WarpingCorrespondence`, plus `EventSeriesLookup` 3/4-argument.

### Declared but dead options

For each option a head declares in `Options[f]`, setting it should change the
answer. These do not:

- `NIntegrate`'s `MaxRecursion`, `MinRecursion`, `WorkingPrecision`,
  `MaxPoints`, `PrecisionGoal`, `AccuracyGoal`.
- `NSum` and `NProduct` accept `WorkingPrecision` and ignore it.
- `NDSolve`'s `WorkingPrecision`: initial value problems with elementary
  right-hand sides are solved to that many digits, and values carry that
  precision; WL solves them to about half as many and tracks a slightly
  lower precision (``27.7`` for `WorkingPrecision -> 30`). Everything else
  (boundary values, events, delays, DAEs, PDEs, `Piecewise`, `Abs`) is
  solved in machine arithmetic with tight goals.
- `Root[…, ExactRootIsolation -> True]` stays unevaluated.
- `D[f[x] g[x], x, NonConstants -> {f}]` differentiates `f` anyway; WL holds it
  as `D[f[x], x, NonConstants -> {f}]`. (The plain
  `D[x y, x, NonConstants -> {y}]` case works.)
- `SetOptions[Plot, PlotStyle -> …]` maintains the option list but does not
  reach the renderer.
- `Options[ListPlot]` is `{}` against WL's 70 entries; `Plot3D` 85,
  `Histogram` 61, `BarChart` 64, `Graphics` 39. Only `Plot` has a table.
- `OptionValue[Plot, Axes]` gives `Axes` instead of `True`, and
  `$DisplayFunction`/`$PerformanceGoal` are undefined so
  `OptionValue[Plot, DisplayFunction]` returns the unresolved symbol.
- `OptionValue`'s `::rep` message for a non-rule element of the explicit option
  list is not emitted, and WL's own rule for when it fires is unclear
  (`OptionValue[Plot, Axes, Hold]` reports it, `OptionValue[Plot, 5, Frame]`
  does not).

### Exact `Eigenvectors` with `Root` eigenvalues stop at 5x5

Beyond 5x5, an exact integer matrix whose eigenvalues are not integers keeps
`Eigenvectors`/`Eigensystem` unevaluated: the elimination over algebraic
numbers is too slow in Woxi, while Wolfram returns `Root`-object vectors.
`Eigensystem[m, k]` with k ≤ 2 computes just those vectors, up to 8x8; their
entries are nested `Root` expressions, not Wolfram's reduced form (equal
under `N`).


### `Eigenvalues` of a matrix without radical roots

Woxi lists the eigenvalues as `Root` objects in `Root` order; wolframscript
writes them as radicals when it can and orders those its own way:

```sh
wolframscript -code 'Eigenvalues[{{0, 0, 0, 2}, {1, 0, 0, 0}, {0, 1, 0, 0}, {0, 0, 1, 1}}]'
# {Root[-2 + 2*#1 - 2*#1^2 + #1^3 & , 1, 0], Root[… , 3, 0], Root[… , 2, 0], -1}
woxi eval 'Eigenvalues[{{0, 0, 0, 2}, {1, 0, 0, 0}, {0, 1, 0, 0}, {0, 0, 1, 1}}]'
# {Root[-2 + 2*#1 - 2*#1^2 + #1^3 & , 1, 0], -1, Root[… , 2, 0], Root[… , 3, 0]}
```

`Eigenvectors` does follow Wolfram's order (decreasing absolute value, then
increasing real part, then decreasing imaginary part); `Eigenvalues` of the
`{{0, 0, 0, -1}, …}` shift matrix in wolframscript is in neither order.


### `Solve` of an arbitrary-precision polynomial answers at machine precision

```sh
wolframscript -code 'Solve[N[z^3 - 2 z + 1/3, 10] == 0, z]'
# {{z -> -1.4911540841057329132`9.544…}, …}
woxi eval 'Solve[N[z^3 - 2 z + 1/3, 10] == 0, z]'
# {{z -> -1.491154084105733}, …}
```

The roots are found numerically at machine precision; Wolfram carries the
coefficients' precision (and its loss) into them.


### `SmoothKernelDistribution` stays symbolic and is evaluated exactly

wolframscript turns `SmoothKernelDistribution[data, …]` into a binned
`DataDistribution["SmoothKernel", …]` and interpolates its `PDF`/`CDF` from
that grid; Woxi keeps the call and sums the kernels exactly, so values agree
to about six digits (`PDF[SmoothKernelDistribution[{1., 2., 3.5}, 0.5], 1.5]`
is `0.32271721782167967` there, `0.3227168528427011` here). A symbolic
point stays unevaluated.


### `Det` of a rational-coefficient matrix keeps a common factor in Wolfram

```sh
wolframscript -code 'Det[Table[1/(i + j + 1), {i, 3}, {j, 3}] - x IdentityMatrix[3]]'
# (2 - 9510*x + 511200*x^2 - 756000*x^3)/756000
woxi eval 'Det[Table[1/(i + j + 1), {i, 3}, {j, 3}] - x IdentityMatrix[3]]'
# (1 - 4755*x + 255600*x^2 - 378000*x^3)/378000
```

The value is the same; Wolfram's elimination leaves the numerator and
denominator with a common factor that `Together` removes.


### `Flat` without `OneIdentity` binds singletons bare

For a head that is `Flat` but not `OneIdentity`, Wolfram matches a blank that
takes a single argument as `h[arg]` first, then bare, even when the argument
counts are equal. Woxi always binds the bare argument. `Dot`,
`NonCommutativeMultiply`, `Plus` and `Times` are all `OneIdentity`, so this
only shows up for user heads.

```sh
wolframscript -code 'SetAttributes[h, Flat]; h[a, b, c] /. h[x_, y_] :> {x, y}'  # {h[a], h[b, c]}
woxi eval 'SetAttributes[h, Flat]; h[a, b, c] /. h[x_, y_] :> {x, y}'            # {a, h[b, c]}
wolframscript -code 'SetAttributes[h, Flat]; h[a, b] /. h[x_, y_] :> {x, y}'     # {h[a], h[b]}
wolframscript -code 'SetAttributes[h, Flat]; ReplaceList[h[a, b, c], h[x_, y_] :> {x, y}]'
# {{h[a], h[b, c]}, {h[a, b], h[c]}, {a, h[b, c]}, {h[a, b], c}}
```

With `Orderless` added, `ReplaceList` lists the wrapped readings first too,
but `/.` picks a bare one (`{b, g[a, c]}` for `g[a, b, c]`), so the rule is
not just "wrapped first".

### A minus right after `.` is accepted

Wolfram rejects `a . -b` (and `a . b . -c`) as a syntax error; Woxi reads it
as `Dot[a, -b]`.

## Messages and error handling

### `RecurrenceTable` of a transcendental system prints no `Solve` messages

A nonlinear system such as `RecurrenceTable[{r[n + 1] == 2 r[n] - r[n - 1]
- 20 Cos[t[n]]/(r[n] - 185.7)^2, t[n + 1] == t[n] + 2 Pi (185.7/r[n])^(3/2),
r[0] == 70, r[1] == r[0], t[0] == 0}, {r, t}, {n, 1, 4}]` gives the same
table in both, but wolframscript first tries to `Solve` the equations and
prints `Solve::incnst` and `Solve::ifun`. Woxi steps the recurrences
directly and prints nothing.

### Graph functions say nothing about a non-graph argument

`EdgeList[{1, 2}]` and `VertexList[Graph[{{a, b}}]]` (a `Graph` that did not
evaluate) come back unevaluated in both, but wolframscript also prints
`EdgeList::graph: A graph object is expected at position 1 in …`. A bare
symbol (`EdgeList[x]`) is silent in both. Woxi has no `::graph` message for
any graph function.

### `CayleyGraph` edge colors past the eleventh generator

`CayleyGraph` styles each generator's edges with a one-element directive
list, `{Hue[h, s, b]}`, the same eleven colors wolframscript uses (read off
`CayleyGraph[AbelianGroup[ConstantArray[2, 11]]]`). A twelfth and later
generator repeats them in Woxi; wolframscript's colors for those were not
read.

### `RealDigits` in a non-integer base stays unevaluated

`RealDigits[1/7, 2.5]` lists 39 digits of the greedy expansion in base 2.5 in
wolframscript; Woxi only implements integer bases and leaves the call
unevaluated.

### `RealDigits` of an arbitrary-precision number: the last digit

`RealDigits[N[Pi, 30]]` ends in `…3, 2, 8` in wolframscript, `…3, 2, 7` in
Woxi (Pi's 30th digit is 7, followed by 9); `RealDigits[N[999999/1000000, 3]]`
is `{{1, 0, 0}, 1}` against Woxi's `{{9, 9, 9}, 0}`. But `RealDigits[N[E, 20]]`
truncates in both (…3, followed by 6), so wolframscript neither always
rounds nor always truncates — the digit comes from its binary mantissa and
guard bits. **Not reproducible**; Woxi truncates, which agrees on most probes.

### `Min`/`Max` `::nord` count for nested lists and real infinities

`Min`/`Max` emit one `::nord` per evaluation that compares `ComplexInfinity`
(the call itself unless it is a lone list, plus the re-evaluation of a
changed result), which matches wolframscript on every flat probe. Two shapes
still differ:

```sh
# one extra pass for a list nested two deep:
wolframscript -code 'Min[{x, y}, {3, {ComplexInfinity}}]'   # 3 messages
woxi eval 'Min[{x, y}, {3, {ComplexInfinity}}]'             # 2 messages
# one fewer when a real infinity absorbs the numbers:
wolframscript -code 'Max[1, ComplexInfinity, Infinity]'      # 1 message
woxi eval 'Max[1, ComplexInfinity, Infinity]'                # 2 messages
```

### `Partition` reports `ilsmp` where the padded forms allow a zero block

With three or more arguments a block size of `0` is legal — the offset says
how many empty blocks come out — so wolframscript rejects a bad size there
with `ilsmn` ("non-negative"), keeping `ilsmp` ("positive") for the
two-argument form. Woxi says `ilsmp` for every arity, and rejects a literal
`0` outright once an alignment/padding argument follows:

```sh
wolframscript -code 'Partition[{a,b,c}, n, n, {1,1}, {}]'
# Partition::ilsmn: Single or list of non-negative machine-sized integers …
woxi eval 'Partition[{a,b,c}, n, n, {1,1}, {}]'
# Partition::ilsmp: Single or list of positive machine-sized integers …

wolframscript -code 'Partition[{a,b,c}, 0, 1, {1,1}, {}]'  # {{}, {}, {}}
woxi eval 'Partition[{a,b,c}, 0, 1, {1,1}, {}]'            # Partition::ilsmp
```

The unpadded `Partition[{a,b,c}, 0, 1]` agrees (`{{}, {}, {}, {}}`) — note
that the padded form yields one block *fewer*, so the two count differently.

### Expressions inside message text print in InputForm

WL formats a message's substituted expressions the way the front end shows
them (`Times` as a space), Woxi formats them like `InputForm` (`*`):

```sh
wolframscript -code '2 x = 5'   # Set::write: Tag Times in 2 x is Protected.
woxi eval '2 x = 5'             # Set::write: Tag Times in 2*x is Protected.
```

The message tag, its arguments and the returned value all agree; only the
rendering of an embedded expression differs, and it does so for every
message that embeds one (`Set::write`, `ImageAdjust::arg2`, …). Each
message site formats with `expr_to_string`; matching WL means routing them
through the OutputForm renderer instead.

### A refused base literal does not also report a syntax error

wolframscript treats `base^^digits` with a base outside 2–36, or with a digit
the base cannot spell, as text it could not read: it reports the reason and
then the syntax error that reading stopped at. Woxi reports the reason and
returns `$Failed` without the second message.

```sh
wolframscript -code '1^^111'
# General::base: Requested base 1 in 1^^111 should be between 2 and 36.
# ToExpression::sntx: Invalid syntax in or before "1^^111 ".
# $Failed
woxi eval '1^^111'
# General::base: Requested base 1 in 1^^111 should be between 2 and 36.
# $Failed
```

Same for `General::digit` (`2^^1012`). This is the general shape of Woxi's
read-time errors: input the grammar rejects reports a parser error of its own
rather than `ToExpression::sntx`/`::sntxi`, and in a script the lines before
it do not run.

### `Read` does not report unreadable input

```sh
wolframscript -code 's = StringToStream["1+"]; Read[s]'
# Read::readt: Invalid input found when reading 1+ from StringToStream[1+].
# $Failed
woxi eval 's = StringToStream["1+"]; Read[s]'
# $Failed
```

The value agrees; only the message is missing. The reader that produces it
sees the text and the requested type but not the stream expression the
message names, so emitting it means plumbing that through.

### Outer does not report mismatched heads

```sh
wolframscript -code 'Outer[f, h[1, 2], {a, b}]'
# Outer::heads: Heads List and h at positions 3 and 2 are expected to be the same.
# Outer[f, h[1, 2], {a, b}]
woxi eval 'Outer[f, h[1, 2], {a, b}]'
# Outer[f, h[1, 2], {a, b}]
```

The result is right — the call stays unevaluated either way — but the
`Outer::heads` message is missing. Every other `Outer` form checked
(per-list levels, general heads, operator form) agrees.

### `Options` does not report an unknown option name

```sh
wolframscript -code 'Options[Graphics[{Disk[]}], Frobnicate]'
# Options::optnf: Frobnicate is not a known option for Graphics.
# {}
woxi eval 'Options[Graphics[{Disk[]}], Frobnicate]'
# {}
```

The value agrees. On a head with no options at all the second argument is
dropped rather than answered, which does not:

```sh
wolframscript -code 'Options[f[1, 2], Axes]'   # Options::optnf: … ; {}
woxi eval 'Options[f[1, 2], Axes]'             # Options[f[1, 2]]
```

A list of option names is not accepted either — `Options[g, {Axes, PlotRange}]`
gives `{}` where WL answers both.

### Rasterize "BoundingBox" and "RasterSize" use Woxi's own layout

```sh
wolframscript -code 'Rasterize[Style["abg", FontSize -> 12], "BoundingBox"]'
# {21, 15, 11}
woxi eval 'Rasterize[Style["abg", FontSize -> 12], "BoundingBox"]'
# {22, 22, 17}
```

The sizes come from Woxi's SVG layout, so text and formulas measure
differently from the front end. The baseline is approximated: half the
height for graphics (WL: 182 of 359 for `Graphics[Disk[]]`) and three
quarters for everything else. WL's "RasterSize" is also at twice the
resolution (`{720, 719}` for `Graphics[Disk[]]`); Woxi rasterizes at 1x.
WL's `Rasterize` defaults to 144 dpi and tags the image with
`ImageResolution -> 144.` so it still displays at its point size; Woxi's
`Image` carries no resolution, so `Rasterize` keeps 72 dpi (1x) by default.
The same holds for `ImageSize -> s`: Woxi's raster is `s` pixels wide
where WL's is `2 s` (both display at `s` points). An explicit `ImageResolution`, and `Export` to a raster format (default
144 dpi), match WL. An explicit `RasterSize -> {w, h}` around text or a
formula also matches WL: the content keeps its size at 144 dpi and is
centered in the raster rather than stretched to fill it.

Topology measured on a rasterized graphic follows from this: a `Thick` curve
is 2 pixels wide at 1x, and its binarized pixels are partly only diagonally
connected, so the 4-connected background splits:

```sh
wolframscript -code 'MorphologicalEulerNumber[MorphologicalBinarize[PolarPlot[Sin[2 t], {t, 0, 2 Pi}, Axes -> None, PlotStyle -> {Red, Thick}]]]'
# 4
woxi eval 'MorphologicalEulerNumber[MorphologicalBinarize[PolarPlot[Sin[2 t], {t, 0, 2 Pi}, Axes -> None, PlotStyle -> {Red, Thick}]]]'
# 1
```

### Twenty-two heads raise a hard error for a bad first argument

```sh
wolframscript -code 'ImageCrop[{1, 2, 3}, -1]'
# ImageCrop::imgvinv: Expecting an image, graphics or video instead of {1, 2, 3}.
# ImageCrop[{1, 2, 3}, -1]
woxi eval 'ImageCrop[{1, 2, 3}, -1]'
# Error: Evaluation error: ImageCrop: first argument is not an Image
```

A sweep of the 855 heads whose arity admits two arguments, against nine
degenerate argument pairs, found 227 calls that abort the enclosing evaluation
instead of reporting. What remains is this one shape, spread over `While`,
`TuringMachine`, `Find`, `ReadList`, `Piecewise`, `ImageApply`,
`ImageAssemble`, `ImageCollage`, `ImageCompose`, `ImageCrop`, `NMinimize`,
`NMaximize`, `FindSequenceFunction`, `RealDigits`, `Dt`, `FrenetSerretSystem`,
`ArcCurvature`, `MinimalPolynomial`, `Root`, `NumberFieldSignature`,
`WordCounts` and `DivisorSigma`.

The argument is nonsense in every case, so no correct result is lost — but a
hard error takes the whole script down where a message does not.

### An operator form that fails names the flattened call, not what was written

```sh
wolframscript -code 'Select[EvenQ][5]'
# Select::normal: Nonatomic expression expected at position 1 in Select[EvenQ][5].
# Select[EvenQ][5]
woxi eval 'Select[EvenQ][5]'
# Select::normal: Nonatomic expression expected at position 1 in Select[5, EvenQ].
# Select[5, EvenQ]
```

`f[spec][data]` is rewritten to `f[data, spec]` before dispatch, and when the
call then fails both the message and the echo describe the rewrite. The same
happens for `SortBy`, `KeyTake` and `Nearest`, so this is one issue in the
operator-form dispatch rather than a per-function one.

### Iteration constructs substitute their variable instead of binding it

`Table`, `Sum` and `Product` rewrite the iterator symbol into the body rather
than binding it dynamically the way Wolfram does, so a held occurrence is
replaced instead of left standing: `Table[Hold[k], {k, 1, 2}]` gives
`{Hold[1], Hold[2]}` where Wolfram gives `{Hold[k], Hold[k]}`, and
`Sum[Hold[k], {k, 1, 2}]` gives `Hold[1] + Hold[2]` instead of `2 Hold[k]`.
The substitution is capture-avoiding, so a nested `Module`/`With`/`Function`
binder of the same name is left alone; only unbound held positions diverge.

### `$GeoLocation` and location-defaulting messages

Woxi returns `Missing["NotAvailable"]` — matching an offline wolframscript —
but does not emit `$GeoLocation::dloff` or the per-function `Fn::geoloc`.

### Message repetition and 2D layouts

- `DensityPlot`'s degenerate-range message is reported under its internal
  context name (``Visualization`Core`DensityPlot::plld``) and emitted twice;
  Woxi cannot produce that symbol name and leaves `DensityPlot` out of the
  check entirely.
- `PolarPlot`, `ContourPlot3D` and two-parameter `ParametricPlot` emit the
  message twice (a second internal pass); Woxi emits it once.
- `Hash::invhash` is printed twice by wolframscript for an unknown algorithm.
- `Quantity::compat` is emitted twice by wolframscript, without quotes, and its
  two unit names appear in an order that is not input order
  (`Kilograms + Meters` → "Meters and Kilograms"). Woxi quotes them and emits
  once.
- Messages that embed a fraction are rendered as 2D layouts by wolframscript.
  Woxi does the same for user `Message[sym::tag, args]` templates and for
  built-in messages composed with `syntax::format_message_with_expr` /
  `format_message_pieces` (`Select::normal`, `Surd::int`); built-in messages
  assembled with a flat `format!` (e.g. the distribution family, `Take::seqs`)
  still print 1D.
- Message **multiplicity** in general is not comparable: wolframscript
  re-evaluates a failing specification, so it prints some messages twice, and
  applies `General::stop` after three identical ones.

### An unevaluated result passed on is evaluated again, repeating its messages

A value stored with `=` counts as evaluated until something changes (like
WL's evaluation timestamps), so reading it does not repeat its messages. An
unevaluated result passed on as an argument still is evaluated again: the
pure function in `Prepend[f[DeleteCases[l, #]], #] &@ l[[Quotient[n, 6] + 1]]`
gets `l[[1 + Quotient[n, 6]]]` as `#` and evaluates it again, so the first
`Part::pkspec1` prints twice. It also costs time: a recursion that nests an
unevaluated expression one level deeper per call re-evaluates the whole nest
on every call. A `fromrank[list_, n_]` whose `Mod[n, 6]` argument nests
until `$RecursionLimit` takes ~3s in Woxi and 0.03s in wolframscript. And a
nest built up step by step is re-evaluated whole at each step, which also
costs stack: `Depth[Nest[h[{#}] &, 0, 1500]]` is 3001 in WL but exceeds
`$RecursionLimit` in Woxi (as does the same `Fold` past ~500 steps).

### A too-deep `Part` on a packed array is `Part::partd1`

Which of the two messages wolframscript picks depends on whether the object is
a packed array, a storage detail Woxi has no equivalent of. Woxi always emits
`Part::partd`, which is the unpacked answer:

```sh
# Unpacked — both engines agree:
wolframscript -code '{{1, 2}, {3, 4}}[[1, 1, 1]]'
# Part::partd: Part specification …[[1,1,1]] is longer than depth of object.

# Packed (anything Range, Table or Permutations built) — WL switches message:
wolframscript -code 'Range[5][[1, 1]]'
# Part::partd1: Depth of object {1, 2, 3, 4, 5} is not sufficient for the
# given part specification.
woxi eval 'Range[5][[1, 1]]'
# Part::partd: Part specification {1, 2, 3, 4, 5}[[1,1]] is longer than depth …
```

Packing the literal with ``Developer`ToPackedArray`` and unpacking the
`Range` with ``Developer`FromPackedArray`` swap the two messages over, which
is how the rule was confirmed. The values agree — both engines return the
`Part` expression unevaluated.

### Machine sums with a packed list add the scalars first

Found by the differential fuzzer (seed 1796849239012866000, 2026-12-09).
Packedness also changes the order of machine additions. With a packed
list, Wolfram combines the numeric scalars (here an exact `5/(23 Pi)`,
which becomes a machine number) before adding each element. With an
unpacked list it adds element by element. The two results differ in
the last bits:

```text
a = 5/(23 Pi); p = Developer`ToPackedArray[{-8, -8}];
Plus[a, p, -3.3]          (* {-11.230802198655697, …}: (a - 3.3) - 8 *)
Plus[a, {-8, -8}, -3.3]   (* {-11.230802198655699, …}: Woxi, either way *)
```

`Dot`, `Range` and `Table` return packed arrays, so
`5/(23 Pi) - {{-2, -1}, {-4, 0}} . {-2, -4} - 3.3` takes the packed order
in Wolfram. Woxi has no packed storage and always gives the unpacked
answer.

### `ArgMax` with an invalid constraint form

`ArgMax[{list}, fn]` — WL emits `ArgMax::consf`, Woxi silently echoes.

### `Failure` prints its formatted message

In script mode wolframscript does not print a `Failure[…]` expression — it
prints the failure's *formatted message*, wrapping every substituted parameter
in `DisplayForm[TagBox[…, Short[#1, 3] &]]`. That is typeset internals leaking
into script mode; Woxi prints the expression and renders `["Message"]` cleanly.
**Deliberately not reproduced** — test a `Failure`'s keys, not its printed form.

### Some argument-count messages print under `General::`

`ExpandAll[x, y, z]` prints `General::argt: ExpandAll called with 3
arguments; …` in wolframscript, while `Perimeter[1, 2]` prints
`Perimeter::argt` and `Sin[1, 2]` `Sin::argx`. Woxi always prints the
function's own name as the tag. Which symbols fall back to `General` is not
derivable from their output in bulk; `ExpandAll` is the one confirmed case.


### Compiled code reports no `CompiledFunction::cfn`

Woxi runs a `Compile`d body on machine numbers where it can and otherwise
evaluates it symbolically, silently. Wolfram prints `CompiledFunction::cfn:
Numerical error encountered at instruction …; proceeding with uncompiled
evaluation` when machine arithmetic overflows (an escape-time fractal whose
iterate grows without bound) and then continues uncompiled; Woxi keeps going
in machine arithmetic, so the values agree but the message is missing. The
instruction number has no counterpart in Woxi.

## Graphics and plotting

### `Attributes[GraphicsComplex]` (unverified)

Woxi gives `GraphicsComplex` `NHoldRest`, so `N` leaves the primitives'
point indices integers (a demonstration takes `Normal[N@PolyhedronData[…,
"Faces"]]`). The exact attribute list (`ReadProtected`?) was not checked
against wolframscript.

Woxi renders its own SVG; `wolframscript` prints `-Graphics-` and exports
cairo-rendered SVG, so pixel or markup equality is never the goal. What follows
is where the *drawn* result differs.

### `SphericalPlot3D` with a range whose variable is no symbol

Woxi reports a number or a string in place of a range's variable the way
wolframscript reports it for the other plots that localize their variables
(`StringForm::sfr`, `` Internal`LocalizedBlock::novar ``, then `$Failed`).
For `SphericalPlot3D` wolframscript then goes on: `Show::gtype`,
`Options::optnf`, `General::prng`, `Set::shape` and `Show::gcomb` messages,
and a result of `Show[Show[$Failed, …], -Graphics3D-, …]` that holds symbols
of the internal context `` Graphics`SphericalPlot3DDump` ``. Woxi stops at
`$Failed`. With a range that is no list at all (`SphericalPlot3D[1, 5, 6]`)
Woxi reports `SphericalPlot3D::pllim` and wolframscript the same cascade.

### `LogLogPlot` over a range with no positive value: internal variable

`LogLogPlot[x, {x, -1, 0}]` reports `plln` for the internal iterator the plot
samples in, whose variable is a fresh symbol `pvar$N` of the private
charting context. Woxi reports it the same way, but the number `N` differs
from wolframscript's.

### Products inside picture-label scripts keep an explicit `*`

A symbolic product used as a sub- or superscript of a picture label
(`Text[Superscript[e, j k L], {0, 0}]`, `Text[Subscript[e, 2 x], …]`) is
written `j*k*L` / `2*x`, the OutputForm spelling widget labels use, where
the front end typesets the factors separated by spaces (`j k L`, `2 x`).
A string script (`Superscript[e, "j k L"]`) reads correctly.

### Legacy `VectorFieldPlots`` plots carry fewer options

The package's `Graphics` gets `FilterRules[{opts, Options[ListVectorFieldPlot]},
Options[Graphics]]`: the caller's options followed by every default of
`Developer`GraphicsOptions[]` (twice over from `VectorFieldPlot`). Woxi keeps
the caller's options and appends only `AspectRatio -> Automatic` and
`PlotRange -> All`, the two defaults the package changes. The primitives — what
notebooks take apart with `[[1, 3]]` — are identical; only
`InputForm[plot]`'s option tail differs.

### Legacy `WorldPlot`` maps use other outlines (unverified)

Woxi draws ``WorldPlot`WorldPlot`` from the Natural Earth 1:110m country
outlines it also uses for `GeoGraphics`, so the list in `World`, the country
names and every coordinate differ from the package's own `WorldData`
database, and holes (Lesotho inside South Africa) are not cut out. The
structure follows the package: `Graphics[{grid, {Tooltip[{shading[name],
{landmass…}}, name]…}, frame}, AspectRatio -> Automatic]`. Not checked against
wolframscript: how `WorldRotation -> {lat, lon, rot}` turns the globe (Woxi
brings `{lat, lon}` to the center, then turns `rot` degrees about it), the
default `WorldGrid` (Woxi: every 30 degrees, plain lines), the default
`WorldFrame` (Woxi: the outline of `WorldRange`), how unshaded countries look
(Woxi: outlines), and which projections besides `Equirectangular` exist.

### `Graphics` with `Axes` clips its edge tick labels

`Graphics[…, Axes -> True, ImageSize -> {400, 400}]` lays its plotting area out
from x = 0 with only a right-hand margin, so the tick label at the range
minimum is centered on x = 0 and half of it falls outside the canvas; the
topmost y label is clipped the same way. Wolfram insets the area far enough for
both. This is the `Graphics` renderer, not the one `Plot` uses.

### `Graphics` sets tick and axes labels at the default size under `BaseStyle`

A `Graphics` (and the `Show` of a plot, which is one) takes the size and slant
of `BaseStyle` / `LabelStyle` for its `FrameLabel`s and `PlotLabel` only; its
tick labels and `AxesLabel`s keep the default 10 pt upright text, where Wolfram
sets all of the graphic's text in the base style. `Plot` and the list plots
apply it everywhere.

### `Graphics` pads a `Full` range less

The `Graphics` renderer pads a `PlotRange -> Full` side by 4 %, where Wolfram
pads more. In a `MusicPlot` this drops the pitch label just above the highest
note (the `C5` of `MusicPlot[MusicVoice[{"C4", "B4"}]]`), which Wolfram shows.

### Symbolic tick labels are set on one line

A bare tick position written as a quotient (`Ticks -> {{0, Pi/2, Pi, 3 Pi/2,
2 Pi}, Automatic}`) is labeled with its expression, but Woxi writes it as
in-line text (`π/2`, `3 π/2`), because tick labels are drawn as single
`<text>` runs. Wolfram typesets the label in TraditionalForm, so the fraction
is stacked: π over 2, 3π over 2.

### Tick step from the padded range

Woxi derives the tick step from the *padded* display range, as WL 15 does
for ordinary ranges (`ListPlot[{{0, 0}, {1, 7.8}}]` steps its y axis by 2);
a `ListPlot` whose data ends at 6e15 can still pick a coarser step than
Wolfram.

### `ParametricPlot` samples uniformly

`max(PlotPoints, 500)` points, no adaptive refinement (`Plot` has it). On a
51-term trig sum with `PlotPoints -> 100` wolframscript emits 6052 line points
against Woxi's 500. The values agree exactly and the shape is the same; only
small-scale wiggles are under-resolved.

### A two-parameter `ParametricPlot` drops the padding of an explicit range

`ParametricPlot[{u, v}, {u, 0, 1}, {v, 0, 1}, PlotRange -> {{-15, 15},
{-16, 16}}]` (or a `Show` of it with that range) is drawn with the range
flush against the image edges, as a plain `Graphics` would be. The
one-parameter curve plot keeps a small padding around the same explicit
range, and Wolfram frames both alike, so the region version comes out a
little tighter than WL.

### 2D field plots mostly ignore `PlotPoints` and `MaxRecursion`

`ContourPlot`, `RegionPlot` and the other field plots sample a fixed 100×100
grid, whatever the options say (`MaxRecursion -> 0` aside). `DensityPlot`
does so too unless its `PlotPoints` asks for a finer grid along some axis,
which it then samples evenly, not adaptively. Wolfram starts from a
`PlotPoints` grid and refines it adaptively. Counting body evaluations of
`Sin[u v]` on `{u, 3, 4}, {v, 3, 4}`, wolframscript makes 973 by default, 210
with `PlotPoints -> 5`, and 27 with `PlotPoints -> 5, MaxRecursion -> 0`.
Woxi makes 10000 for the first two. The pictures look alike, but an expensive body
(a compiled iteration, say) runs about 10–50 times longer than in Wolfram.

### `Plot`: jumps of a tabled `Piecewise` that Wolfram joins

Seen in the AnInventoryControlModel Demonstration, compared with its stored
snapshots (made with Mathematica 14.1, not yet checked with wolframscript):

- A curve written in the plot as `Piecewise[Table[{v, a <= x < b}, {k, n}]]`
  is joined by a vertical line at each jump, for 2 cases as for 12.
- A symbol holding the list `{Max[0, Piecewise[…]], Min[0, Piecewise[…]]}`
  is broken at the one jump of 2 cases, but joined at the 11 jumps of 12.

Woxi breaks the curves at every jump. The rule by which Wolfram gives up on
the automatic exclusions is unknown.

### `DensityPlot`: automatic exclusions and the edge of clipped peaks

Seen in a Demonstration plotting a probability density built from
`Sec[δ + t Ω]` over `{x, -10, 10}, {t, -4, 4}`, compared with its stored
snapshot (made with Mathematica 14.1, not yet checked with wolframscript):

- The snapshot leaves a thin blank stripe across the whole plot at each
  `t` where `Sec` has a pole: the default `Exclusions -> Automatic` cuts
  the mesh along the singular lines. Woxi has no automatic exclusions in
  `DensityPlot`, so the colors run through those lines.
- The peaks above the automatic value range are left blank in both, but
  Woxi clips whole cells of its fixed 100×100 grid, so the edge of a hole
  is stepped, while Wolfram's refined mesh gives it a smooth outline.

### Frameless `ContourPlot`: band colors and side padding

Seen in the UnsteadyStateHeatConductionInACylinder Demonstration
(`ContourPlot[…, Contours -> 10, Frame -> False, ColorFunction ->
"TemperatureMap", AspectRatio -> 5, ImageSize -> 80]` beside its own
`Rotate[…, Pi]`), compared with the notebook's stored snapshot (not yet
checked with wolframscript):

- The snapshot's bands use the `TemperatureMap` colors at `k/11` for every
  `k` but 1, so the band just below the top is `RGB[223, 132, 55]/255`.
  Woxi colors the middle bands by their midpoint value and skips `k == 10`
  instead: its second band from the top is `RGB[236, 188, 66]/255`, one
  step lower.
- Woxi pads a frameless plot by about 2 px on each side, so the two halves
  leave a thin white seam where the snapshot's halves touch.

### Standalone `DensityPlot`/`ContourPlot` with a wider spatial `PlotRange`

An explicit `PlotRange -> {{xmin, xmax}, {ymin, ymax}}` wider than the
plotted domain leaves those axes unpadded, and `Show` (which redraws the
plot from its options) draws the wider window with the raster in its part
of it, as a notebook's stored snapshot shows. The standalone plot, though,
still draws only the domain: the blank margin around the raster is missing
(not yet checked with wolframscript).

### `Contours -> f`: value range and end levels

Seen in the TrajectoryOfATestMassInARochePotential Demonstration
(a `ContourPlot` of the log of a two-mass potential whose `Contours`
function splits `{min, max}` into ten equal steps), compared with
the notebook's stored snapshot (made with Mathematica 14.1, not yet checked
with wolframscript):

- The snapshot's levels run from about `-0.198` to `0.3268`; Woxi calls the
  function with `{-0.2254, 0.3277}`, the automatic range of its own fixed
  grid, so its lowest level sits a little closer to the poles.
- The snapshot draws the level at `max` too, as a small island around the
  maximum the adaptive sampling found above the starting grid's. Woxi's
  maximum is that of the grid it contours, so a level there encloses
  nothing and only levels strictly inside the range are drawn.
- The snapshot's bands run from dark blue up to light yellow; Woxi uses its
  default contour gradient (magenta to yellow) for both.

### Plot parts nest differently

wolframscript wraps curves in `GraphicsComplex` / `Annotation` where Woxi emits
plain `Line`/`Arrow` lists; `SphericalPlot3D` samples a different grid.

`DensityPlot` returns its colors as a `GraphicsComplex` of polygons with
`VertexColors` in wolframscript. Woxi returns one
`Raster[cells, rect, Resampling -> "Linear"]` over the plotted domain, and the
option makes `Show` shade the cells smoothly, as the polygons do.

### 3D plots sample and nest differently

`ParametricPlot3D`, `ListPlot3D`, `ContourPlot3D` and `RevolutionPlot3D`
draw the same surfaces, but the primitive tree differs from wolframscript's:

- `ParametricPlot3D[{Cos[t], Sin[t], t}, {t, 0, 6}]` has 201 line points in
  Woxi and 284 in wolframscript (adaptive refinement). A curve clipped away
  by `PlotRange` still leaves a `Line` in Woxi.
- wolframscript wraps the surface's `GraphicsComplex` in a list and colors a
  `ColorFunction` surface with `VertexColors`, so `p[[1, 2]]` is not a list
  of `{RGBColor[…], Polygon[…]}` pairs as in Woxi.
- `ListPlot3D` of scattered `{x, y, z}` points interpolates a refined
  triangulation in wolframscript; Woxi draws one polygon over the points.
- A `ParametricPlot3D` surface with `PlotPoints -> n, MaxRecursion -> r`
  is sampled on a uniform grid of `(n - 1) 2^r` cells per direction (at
  most the automatic grid); wolframscript refines only where the surface
  bends (the figure-eight Klein bottle at `n = 20, r = 1`: 2286 triangles
  against Woxi's 2888). With `PlotPoints -> n` alone (default
  `MaxRecursion`), Woxi halves the whole grid up to twice when a cell's
  center strays from its corners' average by more than a thousandth of the
  surface's extent, instead of refining only the cells that bend. Where a surface folds over at its silhouette
  (that Klein bottle's outer rim), the facets straddling the fold show as
  small teeth between the lit outside and the darker inside, which
  wolframscript's finer facets there keep too small to see.
- `ContourPlot3D` meshes its `PlotPoints` grid only, while wolframscript
  refines it adaptively (`MaxRecursion`): with `PlotPoints -> 15` an
  ellipsoid shows a 2–3× finer mesh in wolframscript.
- `ContourPlot3D` halves the grid cells that may hide a sheet thinner than
  themselves (a narrow neck such as `v^2/2 - 1/Sqrt[x^2 + y^2] == -0.53`
  near its axis) but not their neighbors, so the surface traced in a halved
  cell does not meet the one in the cell beside it: a thin slit shows where
  they adjoin. wolframscript's surface is closed there.
- `RevolutionPlot3D` samples a hair inside the parameter range
  (`1.0000001428…`), and an explicit `RevolutionAxis -> {0, 0, 1}` gives a
  different (rotated) mesh than the default axis.

The adaptive samplers are not decoded, so these cases are skip-listed.

### `Plot3D` draws clipped parts and jumps without WL's refinement

- Heights outside the vertical `PlotRange` are cut off at the box face and
  capped in the `ClippingStyle` when the plot is drawn, but the symbolic
  `Graphics3D` the plot returns still holds the surface flattened onto the
  face, without the cap polygons WL lists (so `Show[Plot3D[…], …]` and
  `Normal` see no cap). An explicit `ClippingStyle` color is lit like a
  surface; WL's exact shading of it is not measured.
- Without adaptive refinement, a jump inside the last grid cell (e.g. a
  `Sum` whose real upper limit crosses an integer at the domain's edge) is
  drawn as one sloped strip across the cell; WL refines it into a near
  vertical wall that the surface in front hides.


### `Plot` samples just inside the interval's ends

wolframscript's first and last samples sit about `1*^-6` of the range inside
`{x, 0, 1}`, so `PlotRange[Plot[x^2, {x, 0, 1}]]` gives
`{{0., 1.}, {0., 0.9999999591836739}}`. Woxi samples the ends themselves and
gives `{{0., 1.}, {0., 1.}}`.

### Rasterizing a `Graphics` depends on the display scale

`Image[Graphics[…, ImageSize -> {{246, 246}, {246, 246}}]]` is 492 × 492
pixels in wolframscript on a Retina Mac (the front end renders at the
display's scale), and `SetAlphaChannel[Graphics[…], mask]` is rasterized the
same way. Woxi rasterizes at the requested size. **Not reproducible** across
machines (compare "HighlightImage returns the image at its own size").

### Chart functions: symbolic primitives

`PieChart`, `BarChart` and friends return `Graphics[{…}]`, but only some
reproduce wolframscript's primitive tree:

- `RectangleChart`, ``BarCharts`GeneralizedBarChart``, `PairedBarChart` and
  `PairedHistogram` use one
  ``Tooltip[StatusArea[Charting`DelayedMouseEffect[…]]]`` per bar, at
  wolframscript's positions. The paired charts draw WL's axes and ticks,
  but as lines in data coordinates rather than WL's `Offset` forms, and
  their options are not reproduced. `PairedHistogram` leaves a gap of `0.075` times the
  largest count between its halves. wolframscript's gap is a little smaller
  and not proportional: `15/67` for a largest count of 3, `85/163` for 5.
- `BarChart` of one plain dataset (a list or association of numbers, no
  options) builds wolframscript's tree. Its bar edges and extents are
  computed from the decoded layout and can be an ulp or two off
  wolframscript's (the harness compares them with `NEAR_MATCH`). The layout
  has three bar-width stretches (up to 9 bars, 10–33, 34–45) and touching
  bars from 46 on. Those boundaries were read off wolframscript, not
  derived. A chart with several datasets or with options still emits plain
  `{RGBColor[…], Rectangle[…]}` pairs.
- `RectangleChart3D` boxes are `GraphicsComplex` polygons at wolframscript's
  corners, above an invisible base plate. The faces carry a plain color
  instead of wolframscript's `VertexColors` shading (and its
  `LightDarkSwitched` pairs), and the scaled backdrop polygons, face grids
  and options are missing.
- `RectangleChart` `ChartLabels` are `Text` primitives just below the
  baseline, and no image padding is reserved for them: under an explicit
  `PlotRange` that starts at the baseline (with `ImageSize -> {w, h}` and
  `AspectRatio -> Full`) labels in a large `LabelStyle` run past the bottom
  edge and are cut off, where Wolfram's picture keeps them whole below the
  frame.
- `RectangleChart` `Callout` labels sit 19 printer points past the bar,
  or 20 when the label has an ascender. That rule is read off a few labels
  (wolframscript measures the text). Woxi draws the leader curves and the
  `Offset` text at their base points, so the label can fall outside the
  plot range.
- `BulletGauge` builds wolframscript's tree. Two details differ: a
  reference marker's matrix entry (`-0.07499999999999996`) changes in its
  last digits with the marker position in wolframscript, and the series
  colors from the third series on drift in the last digit. The colors
  are hues `0.9/φ` apart modulo 0.9, at saturation and brightness 0.73.
  Minor ticks (`ScaleDivisions -> {n, m}`) are not drawn. `ImageSize` and
  `Background` are honored; `LabelStyle` and `TicksStyle` are ignored, so
  the scale keeps its default gray 10-point labels. The renderer
  draws `Scaled[{dx, dy}, p]` and `Offset[d, p]` points at `p`, so the
  scale's tick marks have no length.

### WL 15 list plots: remaining layout gaps

Matched: the automatic `PlotRange`/padding/`AxesOrigin` rule, the
`PointSize[k 11/6000]` dots, the tick steps (smallest 1, 2, 5 × 10^k giving
fewer than 8 intervals of the padded range, as `AbsoluteOptions[g, Ticks]`
reports them), open markers, the Marketing/Business/Web/Detailed/Scientific/
Minimal/Grid/Frame themes and callout leaders. Still different:

- The plot range is widened until every point label fits at its first
  choice of place; WL's `PlotRangePadding` for labels comes out a little
  larger (`Scaled[0.0809] + extent/250 pt` fits its numbers), so Woxi's
  range ends short of WL's next tick. The callout positions come from a
  greedy search, not WL's optimizer, so the leader directions differ.
- Series-end labels that crowd each other are spread apart evenly, where
  WL's leaders bend by their own optimizer.
- A `Legended` dataset of `ListPlot` draws its legend entry, but the
  result is a `Graphics`, not WL's `Legended[Graphics[…],
  Placed[PointLegend[…], After]]`.
- `Charting`SimpleTicks` frame ticks of the themes (majors only, at most six)
  are reproduced, but their tick marks keep the default length.

### `Plot` end labels sit closer to the axis label and the range edge

`Plot[{f1, f2}, …, PlotLabels -> {"a", "b"}, AxesLabel -> {"x", "y"}]`
lifts the label of a curve that ends on the x axis just clear (4 pt) of the
`AxesLabel` there, and labels a curve that leaves the top of the range level
with that edge, its leader running from the crossing. In a Demonstration
snapshot Wolfram lifts the first label further (about three label heights)
and pulls the second down from the edge (about two), both joined by rounded
gray leaders. WL's leader optimizer has not been measured.

### A framed axis or grid line at the very edge of the data range

`Show[Plot[c, …, Frame -> True, GridLines -> Automatic, PlotRange -> All],
…, Plot[f, {x, -2, 2}, …]]` where the highest value of `f` is a hair above
0 (`32 - 32 Tanh[8]`, about `7.2*^-6`, with the data reaching down to
`-8`): a Demonstration snapshot (Mathematica 14.1) draws neither the
x-axis hairline at `y = 0` nor the grid line there, though it keeps the
grid lines at `-2` and `-4` and the y-axis at `x = 0`. Woxi draws both,
because 0 lies inside the unpadded range by more than its `1e-9` relative
tolerance. Whether WL uses a wider tolerance, or takes the unpadded
range of a `Show` from somewhere else, is not yet checked with
wolframscript.

### A legend placed at a named corner is aligned to the whole image

`PlotLegends -> Placed[legend, {Right, Top}]` (and the other named
`{horizontal, vertical}` alignments) puts the legend in that corner of the
whole picture, where WL aligns it to the plot region inside the frame. A
framed plot with a `PlotLabel` therefore has its legend overlapping the
label in Woxi. The same holds for a plot's legend kept by
`Show[plot, Graphics[…]]`.

### A plain legend list under a small plot in a `Column`

In a Demonstration snapshot, a `Plot[{{f, g}}, …, ImageSize -> 190,
PlotLegends -> {Row[…], Row[…]}]` set in a `Column` beside other plots shows
its two entries in a row centered *below* the plot. Woxi puts them in a
column to the right, which is where a plain `PlotLegends` list usually goes.
What makes WL choose `Below` here (the nested function list, the small
`ImageSize` or the enclosing layout) has not been measured with
wolframscript.

### An `AxesLabel` carrying a reciprocal power

A label's `Power[x, -1]` renders as `x⁻¹` in SVG markup where Wolfram stacks it
as the fraction `1/x`.

### Graphics3D lighting and projection

With the same scene both engines place every primitive identically, but:

- **Lighting** follows WL's model (`src/functions/lighting3d.rs`, decoded by
  rasterizing single polygons at known normals with wolframscript and
  validated on random unseen orientations, to within 1/255): color = glow +
  Σ ambient·c + Σ light·(c·max(0, n·l) + s·(n·h)^e), clipped per channel, with
  faces lit two-sided and `"Directional"` lights at `ImageScaled[p]` pointing
  along `p` in the camera frame. `Lighting -> Automatic` is WL's ambient plus
  four colored lights, plots use the default theme's per-surface material
  (`System`PlotThemeDump`$ThemeDefaultLighting`: palette color, its own
  darkened lights, `Specularity[White, 3 | 6]`), a `ColorFunction` surface is
  lit by `"Neutral"` lights, and explicit specs (`"Ambient"`, `"Directional"`,
  `"Point"`, `"Spot"`, the named sets, `None`, and `Lighting` inside a
  `Directive`) replace them. Remaining differences:
  - Woxi shades each facet flat with its face normal; WL interpolates vertex
    normals per pixel, so curved surfaces read smooth there and faceted here,
    and a highlight smaller than a facet is lost or smeared.
    (The flat faces of a `Graphics3D` primitive under a `"Point"` or
    `"Spot"` light are lit spot by spot, to within a few levels of 255.)
  - WL's camera is perspective, so its specular half vector varies across a
    face (local viewer); Woxi's is the same everywhere. A highlight on a large
    flat face can sit a little off (up to a few levels of 255).
  - `"Spot"` lights are implemented from the documentation's form (cone half
    angle, `cos^s` falloff, default target the scene center, `{c0, c1, c2}`
    attenuation) but were not measured against wolframscript; `"Point"`
    lights are, without attenuation, at scene coordinates. A light at
    `ImageScaled[{x, y, z}]` is placed in the camera frame with the eye as
    its origin, in lengths of the scene's longest side, and attenuates over
    distances in that unit: `GraphPlot3D`'s
    `{"Point", GrayLevel[0.9], ImageScaled[{0, 0, 0}], {0, 0, 0.07}}` is then
    a headlight of strength 0.9 / (0.07 · 3.38²) ≈ 1.1 from the default
    `ViewPoint`, which matches a Demonstration snapshot's shading (a
    cylinder of `Hue[0.6, 0.2, 0.8]` reads 1.09× its color where it faces
    the viewer); this placement was not measured with wolframscript. A fifth element that is not a
    `{c0, c1, c2}` list leaves the spot unattenuated, which matches a
    Demonstration snapshot's spot brightness.
  - `MeshShading` colors are lit like a `PlotStyle` color; not measured.
  - The 3D charts (`BarChart3D`, `PieChart3D`, …) are lit by `"Neutral"`
    lights from the default view, which matches `PieChart3D`; `BarChart3D`'s
    WL 15 gradient bar style is not implemented.
- **Projection.** Woxi's camera is now a perspective one like Wolfram's (the
  eye `|ViewPoint|` box sides from the box center; a `ViewPoint` with an
  infinite component is orthographic). An explicit `ViewAngle` still sets the
  scale from the orthographic law above, so a wide angle (≳30°) can leave the
  silhouette a few percent off. The surface plots (`Plot3D`,
  `ParametricPlot3D`, …) apply the same law about the box middle; their
  `ViewAngle` scale is derived from the `Graphics3D` measurements, not
  measured on the plots themselves. The 3D charts (`chart.rs`) keep their own
  orthographic camera.

### `Specularity`

`Specularity[s, e]` adds the Blinn highlight `light · s · (n·h)^e` per
directional, point or spot light that reaches the face (never for ambient
light). `Specularity[s]` without an exponent falls off as `(n·h)^1.5` in
wolframscript (fitted over four angles; every explicit exponent is used as
given). Under `VertexColors` — how WL's `ColorFunction` surfaces carry their
colors — wolframscript draws no highlight even though the plot's style names
`Specularity[White, 3]`, so Woxi leaves it out there too.

### Standalone 3D plots ignore the camera options

`Plot3D` and most other 3D plot functions (`ParametricPlot3D`,
`ContourPlot3D`, …) draw their own picture with the
default camera, so `ViewPoint`, `ViewAngle` and `SphericalRegion` given to
the plot call itself change nothing (`RevolutionPlot3D` given a
`ViewPoint`, `ViewVertical` or `ViewVector` is drawn from its symbolic form
by the `Graphics3D` renderer instead, which honors them):

`ContourPlot3D`, `RevolutionPlot3D`, …) draw their own picture with the
default camera, so `ViewPoint` and `ViewAngle` given to the plot call
itself change nothing:
`Plot3D[x y, {x, -1, 1}, {y, -1, 1}, ViewPoint -> Above]` draws the same
picture as without the option. The options are kept on the result, so
`Show[Plot3D[…], …]` (and a `Show` combining the plot with a `Graphics3D`)
re-renders the scene through `Graphics3D` and honors them, including the
`SphericalRegion -> True` framing a `Manipulate` frame defaults to. The
surface plots drawn through the shared surface renderer (`Plot3D`,
`ParametricPlot3D`, …) honor `SphericalRegion` and `ImagePadding` on their
own: a Demonstration's snapshot of a `ParametricPlot3D` at
`ImageSize -> {450, 450}, ImagePadding -> 20` inside a `Manipulate` drew
its box 351 px wide (Woxi: 348 px with the sphere framing, 405 px with the
box-outline fit it used before). With the automatic `ImagePadding`, three
snapshots of a morphing `ParametricPlot3D` surface (`SphericalRegion -> True`,
`ImageSize -> {400, 400}`, a bowl, a torus-like ring and a mushroom shape)
all draw it 0.90–0.91× as large as the bare sphere circle fills the picture,
so Woxi widens the sphere-framed view by 1.1 there. Whether that margin is
proportional or a fixed band of about 18 px (as an automatic padding would
be) can't be told from snapshots of one size; unverified with wolframscript.
As for `Graphics3D`, a `Manipulate` frame sphere-frames a surface plot by
default only when its picture has a fixed width and height
(`ImageSize -> {w, h}`); a plot given no height keeps the fit to its
projected box. A Demonstration's snapshot of an unboxed `ParametricPlot3D`
of three linked rings at the default size, pinned to a 32 × 32 × 16
`PlotRange` and seen from `ViewPoint -> {0, 0, 1}`, draws them across about
71 % of the picture (outline fit: 69 %, sphere framing: 38 %).

A `Manipulate` frame's *default* sphere framing of a surface with an
automatic range (`PlotRange -> All` included) uses the sphere that just
encloses the surface instead, as `Graphics3D` does: three snapshots of an
unboxed spiral shell at `ImageSize -> {450, 350}` draw it 327, 339 and
290 px wide (Woxi: 315, 315 and 290 px; the box sphere gave 197 px for the
first). The 4–8 % shortfall of the first two is not decoded. Whether an
explicit `SphericalRegion -> True` with an automatic range should use the
contents sphere too is open: the morphing-surface snapshots above fit the
box sphere, but it is not recorded whether their `PlotRange` was pinned.
An explicit `PlotRangePadding` at least does not widen that sphere: an
unboxed 11 × 11 × 11 heap of unit cubes under `SphericalRegion -> True`,
`PlotRangePadding -> 1` at `ImageSize -> {400, 300}` is drawn about
243 × 267 pt in Wolfram's snapshot, as the contents sphere gives (Woxi now
245 × 266; the sphere around the padded box gave 209 × 226).

### A `ParametricPlot3D` surface is not clipped to a smaller `PlotRange`

`ParametricPlot3D[{Cos[u] Sin[v], Sin[u] Sin[v], Cos[v]}, {u, 0, 2 Pi},
{v, 0, Pi}, PlotRange -> 0.5]` (or the equivalent per-axis form) pins the
box to the requested range, but the surface's facets are drawn whole and
stick out of it. Wolfram cuts the surface at the box faces. The curve form
does clip its lines.

### A `ParametricPlot3D` curve's automatic range keeps its outlying arcs

A space curve that spirals into a point (a Lorenz trajectory with
σ = 72.8, ρ = 28, β = 8/3 from `{10, 10, 10}` over `{t, 0, 10}`) gets an
automatic range from Wolfram that frames only the tight spiral around the
fixed point (about x, y ∈ [6.7, 9.6], z ∈ [24.5, 29.3] in a Demonstration
snapshot). The long first arcs are cut off at the box faces. Woxi records and
draws the curve's whole extent (x ∈ [1.5, 20.6], z ∈ [10, 41.7]). The 2D
quantile rule of `Plot` (17.5 % / 82.5 % quantiles, 2.5 spans) applied to
Woxi's 740 samples per axis gives z ∈ [25.7, 28.4], narrower than Wolfram's.
So the rule for 3D curves (or the samples it is applied to) is not yet known.

### `SphericalRegion -> True` draws about 6 % larger than Wolfram

Woxi frames the picture by the sphere around the (2 %-padded) bounding box
and widens the perspective view until that sphere fits. That reproduces the
proportions Wolfram draws across differently shaped scenes. It also matches
the shrink ratio of a cylinder from `{0,0,0}` to `{10,0,0}` at
`ImageSize -> {550, 350}` (324/532 in Wolfram, 331/550 in Woxi). In absolute
terms, though, four snapshots of one Demonstration at `ImageSize -> {400, 400}`
(a `Show` of a `ParametricPlot3D` and `Graphics3D`) all came out 6–7 % larger
in Woxi. That is as if Wolfram's sphere were around a box padded by about 5.5 %
per side instead of 2 %. Where the extra margin comes from was not decoded.
The same holds at the default size: in a Demonstration's `Manipulate` of a
boxed scene pinned to `PlotRange -> s`, Wolfram's snapshots draw the cube
about 0.77× as wide as the 360 × 360 picture, Woxi about 0.83×.

With an automatic range, Woxi's sphere is the one around the box center
that just encloses the contents (2 % padded), not the one through the box
corners. Four snapshots of closed polyhedra (a ring of triangles capped by
two pyramids, in 2 × 2 × 1.5 to 2 × 2 × 2.3 boxes) at
`ImageSize -> {400, 400}` match it to within 1 %, while the box sphere drew
them 1.55–1.63× too small. Contents that fill the box (cuboids, long bars)
reach its corners, so the two spheres nearly agree there. A pinned `PlotRange` or
an explicit `PlotRangePadding` keeps the box sphere. Wolfram's
documentation describes the sphere as one "around the three-dimensional
bounding box", and an earlier unit test expected two unit disks 2 apart to
span 55 % of a 400 × 400 picture, as the box sphere gives. Where that figure
came from is not recorded, and it contradicts the polyhedron snapshots, whose
boxes are nearly the same shape. Woxi now draws the disks at about 75 %. This
needs checking with wolframscript.

An explicit `ViewAngle -> All` leaves a 10 % margin around the sphere
(`AUTO_PADDED_SPHERE_SPAN`, as for sphere-framed surface plots). Four
snapshots of a Demonstration's `Manipulate` of sphere lattices
(`SphericalRegion -> True`, `ViewAngle -> All`, `ImageSize -> {300, 300}`)
are drawn 0.90–0.915× as large as the bare contents-sphere framing, and now
match it to within 1 %. Whether the margin comes from `ViewAngle -> All`
itself, or whether the polyhedron snapshots above are the exception, has not
been checked with wolframscript.

A flat scene is still off. A twisted band of radius 3 around the z-axis has
a 6 × 6 × 2 bounding box. Drawn at `ImageSize -> {450, 400}` with the
default `ViewPoint`, it was about 1.36× *larger* in four Wolfram snapshots
than under the box sphere. Matching them takes a framing sphere of radius
about 3.4. The contents sphere (about 3.2) closes most of that gap, but now
draws the band roughly 7 % too large. The 6–7 % excess of the
`ParametricPlot3D` snapshots above was measured with the box sphere. Those
contents largely fill their box, so the contents sphere should change them
only a little. They have not been re-measured.

A ring-shaped scene is drawn too large. A Demonstration's cylinder of small
triangles and spheres (a 2.1 × 2.1 × 1.2 box at `ImageSize -> {300, 350}`)
spans about 82 % and 89 % of the width in its snapshots. A band of narrow
faces of radius 1 and height 1 at `ImageSize -> {400, 400}` comes out at
about 90 % under the contents sphere. Framing by the sphere through the
farthest corner of each primitive's own bounding box drew such a band at
about 81 % and matched that Demonstration. It was not checked against the
polyhedron snapshots above. No single rule is known to fit both.

A second scene of this kind is drawn the same 1.35× larger by Wolfram: a
unit `Sphere[]` with the four vertices `{0, ±√2, 1}`, `{±√2, 0, -1}` of a
tetrahedron around it (a 2√2 × 2√2 × 2 box) and `Boxed -> False`,
`SphericalRegion -> True`, `ImageSize -> 450`, from the default `ViewPoint`.
In a Demonstration's snapshot the ball spans 252 of the 450 pixels. Woxi
draws it 187 pixels wide, framing by the box's sphere (radius √5). Framing
by the sphere that holds the contents (radius √3 around the box center,
padded by 2 %) reproduces the 252 pixels exactly and also fits the band
above. That rule was tried and reverted. It contradicts the rings
calibration in `svg_rendering.rs`, where two unit disks 2 apart span about
55 % of a 400 × 400 picture (the box sphere). It also contradicts the
documented "sphere drawn around the bounding box", under which a lone
`Sphere[]` shrinks to about 1/√3 of the frame.

### Sphere framing of an unboxed box at a fixed `ImageSize`

Under the default `SphericalRegion -> Automatic`, Woxi frames a
`Graphics3D` scene like `SphericalRegion -> True` (by the sphere around the
displayed box) when the box is invisible (`Boxed -> False`), the scene is
pinned by an explicit `PlotRange` or seen from an explicit `ViewPoint`,
and the picture is drawn at `ImageSize -> {w, h}`. Three Demonstrations' snapshots motivate this, none
checked with wolframscript: a cylinder from `{-10, 0, 0}` to `{10, 0, 0}`
in `Show[g, PlotRange -> {{-11, 11}, {-4.25, 4.25}, {-4.25, 4.25}},
ImageSize -> {575, 350}]` is about 246 px wide (Woxi: 243 px; the
box-outline fit gave 357 px), a tube from `{-6, 0, 0}` to `{6, 0, 0}` in a
`{{-6.5, 6.5}, {-4, 4}, {-4, 4}}` box at `ImageSize -> {595, 375}` is
244.5 px wide (Woxi: 243 px; the outline fit gave 295 px), and a `Show` of
a `Graphics3D` and a `ParametricPlot3D` at `ImageSize -> {400, 400}` from a
custom `ViewPoint` is about 1.02× the sphere framing and 0.86× the box fit.

A `Manipulate` frame sphere-frames such explicitly aimed or pinned scenes
whatever their box and size (boxed scenes in a pinned `PlotRange` switched
between view points, `ViewPoint -> Below` and a skew view, measure about
0.7× the outline fit). That holds for a picture given only a width too
when the scene is unboxed, pinned to a box at most 3.5 times longer than
it is thick and aimed from a skew `ViewPoint`, however far away: a
Demonstration's three polyhedra in a row, pinned to a 25 × 10 × 10
`PlotRange` at `ImageSize -> 550` from `ViewPoint -> {3, 5, 1}` (5.9 box
sides away), are drawn in a 550 × 550 picture where the sphere framing puts
them (to within 2 px). Why the fixed-size snapshots of scenes seen from 5.1
and 7.07 away (see `PINNED_DISTANT_VIEW_POINT`) fit their outlines instead
is unverified with wolframscript.

Without a `PlotRange` or `ViewPoint` the outline fit stays, inside a
`Manipulate` too: a plain `Boxed -> False` `Graphics3D` of a tall
4 × 4 × 10 building at `ImageSize -> {300, 400}` in a `Manipulate`
fills about 383 px of the snapshot's 400 px height, where the sphere
framing would draw it about 0.73× as tall, and a `SphericalRegion -> False`
cylinder without a `PlotRange` at `ImageSize -> {550, 350}` fills the width
(532/550).

A *boxed* scene is the exception: a `Manipulate` frame's boxed `Graphics3D`
with an automatic range, seen from the default camera, is sphere-framed
(by the sphere through the box corners) whatever its size. A
Demonstration's `Row` of a `Show` of a half-transparent unit `Sphere[]` and
a cylinder, cone or cuboid inside it (`Axes -> True`, `ImageSize -> 300`)
draws the box about 248 px wide and off center horizontally, as the sphere
framing gives (249 px), where the outline fit fills the 300 px. Given no
height, the picture is only as tall as the projected box, which sits
centered vertically. Unverified with wolframscript.

`Show` keeps only its first graphic's options, so a `Show` led by a
`Graphics3D` has no `PlotRange` and its explicit `ViewPoint` is what sets it
apart from the building. A `ParametricPlot3D` result, as in wolframscript,
carries the extent of its surface as an explicit `PlotRange`, so a `Show` led
by one is framed by the sphere around that box. A Demonstration's
`Manipulate` of two such `Show`s at `ImageSize -> {290, 290}` from
`ViewPoint -> {0, -2, 0.5}` draws a unit sphere (led by a `Graphics3D`) at
about 0.90 of the width and an inner half torus of a 4 × 4 × 2 box (led by
a `ParametricPlot3D`) at about 0.57. Woxi draws them at 0.93 and 0.64; with
the contents sphere for both, the torus came out at 0.83. Whether `PlotRange` and `ViewPoint` are really the triggers, or
merely correlate with them in these four snapshots, is unverified. A
`Boxed -> False` picture given only a width still fits the box outline
unless it is made of round solids alone (`Sphere`, `Cylinder`, `Cone`),
which are fitted to their contents (wolframscript draws an unboxed
`Sphere[]` 360 × 363, boxed 360 × 391); wolframscript's unboxed hemisphere
of 100 small polygons is 360 × 354 against 360 × 305 boxed, which neither
rule reproduces. `SphericalRegion -> False`, `AspectRatio -> Full` and an explicit
`ViewAngle` turn the sphere framing off. The surface plots
(`ParametricPlot3D`, `Plot3D`, …) drawn on their own are unchanged.

A fourth Demonstration contradicts the rule. A `Manipulate` showing
`Show[g, Graphics3D[…], ViewPoint -> {0, 10, 0}, PlotRange -> 3.0,
ImageSize -> {400, 400}]` (with `g` an unboxed `ContourPlot3D` and every
part lying in the plane y = 0) draws the scene at about 60.5 px per unit in
three snapshots. That is close to the box-outline fit (Woxi: 63 px per
unit). The sphere framing that Woxi applies, from the `Manipulate` frame
and from the rule above, gives 38 px per unit. The view point is much
farther away (`|ViewPoint|` = 10) than in the cases that fit the sphere
(about 2 to 3.4), but which property turns the sphere framing off is
unverified.

A close `ViewPoint` contradicts the rule. A Demonstration's snapshot of a
`Show` of three `Boxed -> False` `Graphics3D`s (a desk fan: rings of radius
up to 1 in the y-z plane, on a stand reaching down to z = -1.5) at
`ImageSize -> {600, 400}` from `ViewPoint -> {1, -1, 0}` draws the fan
about 380 px tall, 0.95 of the height. Woxi's sphere framing draws it
284 px tall, and even the box-outline fit (`SphericalRegion -> False`)
only 300 px. The width-to-height ratio (0.58) matches a perspective eye at
`|ViewPoint|` box sides, so only the scale is off: Wolfram fits roughly the
projected contents, not the box (whose perspective outline is about 1.25×
the contents here) nor its sphere. No single rule found so far reproduces
this and the three snapshots above; unverified with wolframscript.

An unboxed scene without a `PlotRange` or `ViewPoint` in a picture of fixed
width and height is framed by the shape of its box. A compact box (longest
side at most 2.25 times the shortest, contents not flat) is sphere-framed. A
Demonstration's `Manipulate` shows a plain `Boxed -> False` `Graphics3D` at
`ImageSize -> {400, 400}`: a 2 × 4 plane in z = 0 crossed by a vertical
arrow from z = -2 to z = 2. Its snapshots draw the plane about 323 px wide
(Woxi: 322 px; the fit to the contents gave 398 px). Another one draws the
five Platonic solids at `ImageSize -> {80, 80}`: a unit cube spans
65.5 × 71.5 px and a tetrahedron of edge 1 spans 49 × 42.5 px, off center
(Woxi: 66.5 × 72 and 50.5 × 44, each solid 2–3 % larger than in the
snapshot). An elongated box (the tall building above, a thin
3.4 × 3.4 × 39 cylinder that fills 95–98 % of a 150 × 150 picture) and
flat contents are fitted to the frame by their contents. The limit of 2.25
lies between the plane's 2 × 4 × 4 box and the building's 4 × 4 × 10 one.
Whether the shape of the box is really what decides is unverified with
wolframscript. A cylinder about as wide as it is tall (8 × 8 × 7.06) at
`ImageSize -> {150, 150}` now spans 94 % of the frame, just under the
95–98 % of that Demonstration's snapshots.

A second square picture agrees. A Demonstration's `Manipulate` shows an
unboxed `Graphics3D` of polygons at `ImageSize -> {400, 400}`, from the
default camera and with no `PlotRange`. The polygons form a triangular
prism cut into tetrahedra and prisms, in a 1.2 × 1.2 × 1 box. Its
snapshot draws the scene about 314 × 276 pt. That is the sphere-framed
size (Woxi with `SphericalRegion -> True`: 314 × 279). The outline fit
draws it 398 × 354, so the scene touches the picture's edges. Fitting the
scene's box outline instead of its contents (as a `Boxed -> True` picture
does) gives 350 × 311, which does not match either. Three rules were tried
and each contradicts an earlier snapshot:

- Sphere-framing every square unboxed picture in a `Manipulate` breaks the
  fixed-volume cylinders at `ImageSize -> {150, 150}` (see
  `an_unboxed_scene_without_a_set_view_fills_a_pinned_picture`). They fill
  95–98 % of the frame, but sphere framing draws the thin one at 84 %.
- Sphere-framing every unboxed picture no taller than wide also breaks the
  stepped stack of cuboids at `ImageSize -> {400, 300}`, which keeps the
  outline fit.
- A rule based on how compact the box is breaks the 8 × 8 × 7 cylinder. It
  also fills its frame.

The two sphere-framed scenes are built from `Polygon`s (and an `Arrow`).
The outline-fitted ones are `Cylinder`s and `Cuboid`s. It is not known
whether that difference matters. None of these cases has been checked with
wolframscript.

A compact unboxed scene with an explicit `PlotRangePadding` is
sphere-framed too, by the sphere around its contents (not around its padded
box). Every `ParametricPlot3D` result carries such a padding, and so does a
`Show` of such plots under `PlotRange -> All`. A Demonstration's `Show` of
nine (and of 25) unboxed parametric surfaces at `ImageSize -> {500, 450}`
draws them 386 × 369 px (400 × 405 px). The contents sphere gives
388 × 373 (400 × 413), the box fit 315 × 303 (326 × 338) and the fit to
the contents 468 × 450 (435 × 450). Another Demonstration's `Show` of four
unboxed, half-transparent parametric surfaces at `ImageSize -> {450, 450}`
was drawn 248 × 401 px in one snapshot (a 10 × 10 × 15.4 box) and
387 × 387 px in another (an 18 × 26 × 24.4 box). Under the box fit Woxi drew
them 206 × 341 and 285 × 287, and the box sphere 178 × 294 and 229 × 230.
They have not been re-measured under the contents sphere. Neither
Demonstration has been checked with wolframscript.

A third data point fits neither rule. A Demonstration's unboxed
`ParametricPlot3D` of a folded ellipsoidal surface (a 0.6 × 0.4 × 0.4 box)
is drawn in a `Manipulate` at `ImageSize -> {400, 375}`. In both
snapshots it is about 224 × 171 px. Woxi fits the contents (334 × 254,
1.49×). The box fit gives about 260 × 198 (1.16×), and
`SphericalRegion -> True` gives 201 × 153 (0.90×). This has not been
checked with wolframscript.

### `MaxRecursion` refines a parametric surface uniformly

Wolfram's surface sampler starts `ParametricPlot3D` from 15 points per
direction. It halves only the cells that are not yet smooth, up to
`MaxRecursion` times. Woxi refines uniformly instead, and caps the grid at
its automatic 50 cells per direction. So `MaxRecursion -> 3` (up to 112
cells where the surface bends) draws a folded surface's rims as coarse
sawteeth, where Wolfram's snapshot shows them smooth. A uniform 112 × 112
grid would match it, but it takes about 10× as long to draw (25,000 facets
cut and depth-ordered). That is too slow for a `Manipulate` frame. Matching
Wolfram needs adaptive refinement of the surface's cells.

A flat scene fits no rule either. A Demonstration's unboxed shell of polygons
at `ImageSize -> {500, 400}`, from the default view in a `Manipulate`, is
sphere-framed in the two snapshots where its box is compact (3.7 × 4.1 × 2.9
and 14.3 × 14.9 × 9.8; Woxi matches both to within a point). In a third, with
a 1.27 × 1.30 × 0.34 box (3.9 times as long as thick), Wolfram draws it about
413 × 321 pt and nearly centered. Woxi, whose limit for a compact box is a
ratio of 3, fits the contents to the picture (499 × 387 pt). The contents
sphere would give 392 × 303 pt, and the padded box outline 356 × 276 pt.

### `PointSize` in `Graphics3D` draws larger than Wolfram

### Base length of relative `Thickness` / `PointSize` in `Graphics3D`

Woxi measures a relative `Thickness[t]` and `PointSize[s]` in a
`Graphics3D` against the picture's width, or against its shorter side when
`ImageSize -> {w, h}` pins a picture less tall than wide. Two Demonstration
snapshots motivate the shorter side, neither checked with wolframscript:
`PointSize[1/60]` atoms at `ImageSize -> {595, 375}` are about 6–6.5 px wide
(shorter side: 6.25 px; width: 9.9 px), and `Thickness[0.012]` lines at
`ImageSize -> {580, 370}` are about 4.5 px wide (shorter side: 4.44 px;
width: 6.96 px). Both also fit a fixed base of the default 360 px width
(6 px and 4.32 px), which the snapshots can't rule out.

### `SphericalRegion` framing and the default `Tube` radius

A Demonstration's snapshot (`Graphics3D` at `ImageSize -> {580, 370}`,
`ViewPoint -> {0, -1, 1}`, `SphericalRegion -> True`, a scene about
9.3 × 28.9 × 9.1 units) is drawn about 1.15× as large as Woxi draws it, with
slightly weaker perspective. Framing by the bare sphere diameter `2 r` of
the unpadded box (no `r · d / √(d² − r²)` widening for the view cone)
would match that snapshot, but the widened span matches the other
snapshots listed under "Sphere framing of an unboxed box at a fixed
`ImageSize`" better, so the framing is
unchanged. The same snapshot's `Tube[BSplineCurve[…]]` with no radius
(a curve 24 units long) is drawn with a radius of about 0.11, about 0.0035
of the scene box's 31.7-unit diagonal. A second Demonstration's tube
icosahedron (separate radius-less two-point tubes in a scene about 11 units
across) measures the same fraction, so Woxi now sizes a radius-less `Tube`
as 0.0035 of the diagonal of the scene's box. Whether that is Wolfram's
exact rule (rather than, say, a fraction of the picture) is unverified with
wolframscript.

### 3D tick step on an exact unit `PlotRange`

Woxi picks the automatic 3D tick step from about four intervals with the
1, 2, 2.5, 5 multipliers, so an axis whose `PlotRange` is exactly `{0, 1}`
ticks at 0.25 (`0.00, 0.25, …`). A Demonstration snapshot of a
`ParametricPlot3D` with `PlotRange -> {{0, 1}, {0, 1}, {0, 1}}` shown at
`ImageSize -> {400, 400}` with `SphericalRegion -> True` ticks every axis
at 0.5 (`0.0, 0.5, 1.0`) with minor ticks between. The wider labels also
push the left z-axis label partly out of the picture. Whether Wolfram's
step depends on the projected axis length or drops the 2.5 multiplier in
3D can't be told from one snapshot, so the current rule stays.

### Axis edges and tick density on an elongated 3D box

A Demonstration's snapshots of a `Graphics3D` with `BoxRatios -> {2, 1, 1}`,
the default `ViewPoint`, `PlotRange -> {All, {-5, 5}, {-5, 5}}` and
`ImageSize -> {500, 400}` put the y axis on the upper-left box edge
(x low, z high) and the z axis on the left vertical edge (x low, y low).
Woxi's `AxesEdge -> Automatic` takes the exposed edge longest on screen
(ties going to the one nearest the viewer), which for this box is, by a
hair, the lower-right y edge and the right vertical z edge; it matches
Wolfram for a cube and for a `{1, 1, 0.4}` box, and for a cube seen
nearly face-on from `ViewPoint -> {1, -3.4, 2}`, where Wolfram puts the y
axis on the longer lower-right edge although the upper-left one is nearer. The same snapshots
label the two short axes `-5, 0, 5`, where Woxi steps by 2.5 (`-5.0, -2.5,
…`), so Wolfram seems to thin the ticks of a short box side. One box shape
doesn't pin down either rule, so both stay as they are. (A Demonstration
snapshot of a box 1.6 times as tall as it is deep does pin down one
exception: the x axis, along the front face, stays on the bottom front edge
although the top back one is nearer the viewer; Woxi follows that.)

Another Demonstration's snapshots, of a `Plot3D` with the default
`BoxRatios` (`{1, 1, 0.4}`) and `ViewPoint`, `AxesLabel` set and
`ImageSize -> {450, 350}`, also put the y axis on the upper-left box edge,
where Woxi takes the lower-right one. Both upper-left cases give an explicit
`{width, height}` image size, so the choice may depend on the picture's
shape on screen rather than on the box alone; that is still unconfirmed.

A third Demonstration's snapshots, of a `Show` of two `ParametricPlot3D`s
with `ViewPoint -> {2.4, 1.3, 2.}` (the default view turned a quarter turn
about the z axis), `SphericalRegion -> True` and `ImageSize -> {340, 340}`,
keep the very same edges as the default view does: the x axis on the bottom
edge at y low (hidden behind the box from there), the y axis on the top edge
at x low and the z axis on the vertical edge at x low, y low (the far
corner). Woxi turns the edges with the view and puts the y axis on the
bottom front edge, the x axis on the upper-left one and the z axis on the
left silhouette edge. The edges may thus not follow the view the way Woxi
assumes, but one more viewpoint doesn't settle the rule either.

A fourth Demonstration's snapshots, of a `ParametricPlot3D` with
`BoxRatios -> {1, 1, 1}`, `ViewPoint -> {10, -5, 5}` (looking mostly along
the x axis), `AxesLabel` set and `ImageSize -> {450, 450}`, again use those
same three edges: the x axis at y low, z low, the y axis on the top edge at
x low (the back one from there) and the z axis on the vertical edge at
x low, y low (the left one on screen). Woxi puts the y axis on the bottom
front edge at x high and the z axis on the right vertical edge at
x high, y high, the edges nearest the eye. Every explicitly sized
snapshot so far, from four different views, uses these edges.
A fourth Demonstration's snapshots, of a `Plot3D` in a `Manipulate` with a
pinned z range, `ImageSize -> {420, 420}` and `ViewPoint -> {-1, 2, 0.6}`,
use those same edges again: the x axis on the bottom edge at y low (hidden
behind the surface), the y axis on the top edge at x low (an inner edge from
there) and the z axis on the vertical edge at x low, y low. All four sets of
snapshots that disagree with the nearest-exposed-edge rule are of
sphere-framed pictures (an explicit `SphericalRegion -> True`, or the
`Manipulate` frame's default for a fixed `{w, h}` picture), so Woxi now gives
sphere-framed pictures these fixed edges and keeps the view-dependent rule
for the others. The same snapshots set the y axis's label on the far side of
the axis from its tick labels, near the axis's top end, where Woxi puts it
past the tick labels on their side, and draw the box about 10 % smaller than
Woxi does (its width is 330 px against Woxi's 370 px).

### Direction of 3D tick marks

Wolfram draws a 3D tick mark in the scene along one of the two other
coordinate directions, into the box. The rule Woxi uses was read off
wolframscript renderings of a unit cube with long colored ticks from 23
view points: the z axis's ticks run along the horizontal axis whose edge
meets the z axis's edge; an x or y axis's ticks lie in the horizontal face
on its edge when that face is turned away from the viewer, and run
vertically otherwise; either falls back to the other direction when it is
foreshortened below about 0.55 (horizontal) or 0.78 (vertical) of its
length, or nearly parallel to the axis on screen. It reproduces all but
three borderline views: `ViewPoint -> {3, -1, 2}` draws the y axis's ticks
vertically where Woxi keeps them along x, `{2, -1, -2}` the z axis's along
x where Woxi picks y, and `{-0.5, -1, 3}` the z axis's along y where Woxi
picks x. The marks are about 5 pixels long across the line of sight,
foreshortened with the scene.

### `Texture` and `VertexTextureCoordinates`

A textured convex `Polygon` in `Graphics3D` is drawn with its image (per-triangle
clip path and affine matrix), shaded by the scene lighting of a white surface
(a color-matrix filter). Textured concave or holed polygons render as plain
default-blue faces. This cannot be checked against wolframscript by diffing SVG
(it rasterizes 3D output).

### Some `Complex*` plot functions are unimplemented

`ComplexArrayPlot`, `ComplexContourPlot`, `ComplexVectorPlot` and
`ComplexStreamPlot` have no implementation; wolframscript renders all of them.
(`ComplexPlot`, `ComplexPlot3D`, `ComplexListPlot` and `ComplexRegionPlot`
are implemented.)

### `PlotLegends` on `ComplexPlot` and colored `ComplexPlot3D`

With `PlotLegends -> Automatic`, WL wraps a complex plot in
`Legended[plot, Placed[BarLegend[…], pos, Identity]]`. Woxi does this only for
`ComplexPlot3D` with its default coloring, whose phase bar does not depend on
the plotted values. For every other case Woxi returns the bare
`Graphics`/`Graphics3D`, so `Head` and `[[1]]` differ:

- `ComplexPlot`'s bar has an `OpacityFunctionTicks` label at 0.9 (for example
  `NumberForm[1.3, {Infinity, 1}]` for `z` on the unit square, `16` for `z^3`
  on `{-2 - 2 I, 2 + 2 I}`). That label and its `LegendMarkerSize` (150 or 225)
  follow WL's adaptive sample set, which Woxi's sampling does not reproduce.
- A `ColorFunction` changes the bar. `Hue` gives `{Hue[#1] &, {0, 1}}`, and
  named schemes add a `"ColorFunctionShading"` or an `OpacityFunction` with log
  ticks (`"CyclicLogAbs"`).

(`Plot3D[…, PlotLegends -> Automatic]` gives a bare `Graphics3D` in WL too.)

### `GeoGraphics` view and output form

The zoom level and single-point default span are Woxi heuristics and will not
match wolframscript's view. `GeoGraphics` text output is `-Graphics-` in Woxi
where wolframscript dumps the full `GeoGraphics[-Graphics-, GeoBackground -> …,
GeoCenter -> …]` options form, and `GeoRegionValuePlot` returns a bare
`Graphics` where WL wraps it in `Legended`.

### Geodesic values differ in the last 2–4 digits

`GeoDistance` and friends agree with WL to ~12 significant figures. Wolfram
displays the shortest round-trip of *its own* geodesic f64, which differs from
geographiclib (both the Rust crate and the canonical Python reference) by a few
to tens of ULP. **Not reproducible** with this library.

`Entity["City", …]` resolves to the region centroid, because the offline
country database has no city-level data — Munich resolves to Bavaria's center
rather than WL's actual Munich coordinates. `GeoNearest` returns a human name
where WL returns its canonical entity id.

### `DiskSegment` and other region primitives are not drawn

`DiskSegment` has its measures but no graphics rendering.

### Buttons inside a picture are not clickable

`Inset[Button[label, action], pos]` inside a `Manipulate` body draws correctly
and the action is held, but pressing it does nothing: the renderer does not
report each inset button's pixel rectangle, and Woxi Studio has no hit-testing
against the rendered picture. (`Button[Graphics[…], action]` cells of a
`GraphicsGrid` are the exception: they carry hit regions, and Woxi Studio
overlays clickable areas on them.)

### `Manipulate` control gaps

- A `TabView` of controls is flattened — every tab's controls are shown at
  once, since Woxi's control panel is one flat list.
- A `TabView` in a `Manipulate` body (or any rendered layout) is drawn as
  its row of tab labels above the selected pane's rounded gray panel, but
  the labels sit just above the panel rather than overlapping its top edge,
  and they are not clickable in the picture (the tab is switched from the
  control panel instead). The exact front-end colors and margins are
  approximated.
- One unrecognized control spec makes the **entire** `Manipulate` give up, so a
  single unsupported control takes every other control with it.
- `Manipulate[…, Initialization :> …]` leaks its definitions into the session.

### Iterated `NIntegrate` of a factor times `Boole[…]` in 3D is slow

The innermost dimension of `NIntegrate[f Boole[cond], …]` is exact: the
crossings of `cond` are solved for (comparisons of polynomials up to degree
2) or scanned and bisected, and `f` is integrated over the pieces where
`cond` holds. The outer dimensions scan each slice for kinks generically,
which in three dimensions multiplies into seconds:

```sh
woxi eval 'NIntegrate[x y z Boole[x^2 + y^2 + z^2 < 1], {x, 0, 1}, {y, 0, 1}, {z, 0, 1}]'
# 0.0208333…, correct, but about 11 s in a debug build; WL is instant
```

### Woxi's own SVG cannot be compared

`wolframscript`'s `ExportString[…, "SVG"]` is always cairo output — `pt` units,
text as glyph outlines, `rgb(%)` colors — for every graphics type. A test that
prints raw SVG can never match. Assert the meaning instead (`Area[Polygon[…]]`
rather than counting `<polygon>` tags).

Cairo also stamps per-run ids into the output, so even comparing wolframscript
with *itself* fails:

```sh
wolframscript -code 'ExportString[Graphics[Line[{{0, 0}, {1, 1}}]], "SVG"] ===
                     ExportString[Graphics[Line[{{0, 0}, {1, 1}}]], "SVG"]'
# False
```

Two pictures that are the same drawing therefore cannot be compared through
`ExportString` in a doc test either; pin those in
`tests/interpreter_tests/graphics.rs` instead.

### `Play` prints as `-Sound-`

```sh
wolframscript -code 'Play[Sin[2 Pi 440 t], {t, 0, 1}]'
# Sound[SampledSoundFunction[CompiledFunction[{11, 15., 5446}, …], 8000, 8000]]
woxi eval 'Play[Sin[2 Pi 440 t], {t, 0, 1}]'
# -Sound-
```

wolframscript compiles the amplitude function and prints the whole compiled
object, internal register layout and all. Woxi wraps the inert `Play` call in
a `Sound`, which reports the same `Head` and renders the same playable widget,
but prints as the short form. Test with `Head`, `AudioSampleRate` or
`AudioLength`, never against the printed form.

### `Play` level scaling and the sound box spectrogram

`Play[f, …]` with an amplitude peaking above 1 is scaled down by its peak so
it just fits (a notebook's sound box shows such a sum of sines unclipped);
an amplitude within [-1, 1] is played as is, which matches wolframscript's
WAV export. Whether WL's `PlayRange -> Automatic` also leaves outliers out
for `Play`, as it does for `ListPlay`, is not verified. The sound box's
spectrogram (a log 20 Hz – 10 kHz axis, 40 dB of range, about 1/32 s
windows) was matched against a notebook's rendering by eye; the exact
window and color scale the front end uses are internal.

### `GraphPlot` accepts a `DirectedEdge`-keyed edge shape rule

```sh
wolframscript -code 'Head[GraphPlot[{1 -> 2, 2 -> 3},
                       EdgeShapeFunction -> {DirectedEdge[1, 2] -> (Line[#1] &)}]]'
# GraphPlot   (unevaluated, no message)
woxi eval 'Head[GraphPlot[{1 -> 2, 2 -> 3},
             EdgeShapeFunction -> {DirectedEdge[1, 2] -> (Line[#1] &)}]]'
# Graphics
```

wolframscript's `GraphPlot` builds an *undirected* graph out of a rule list, so
only an `UndirectedEdge`-keyed rule matches a part of it; a `DirectedEdge` key
matches nothing and the whole call is abandoned without a message. Woxi accepts
either key. Not reproduced: silently abandoning the plot looks like a defect,
and the same call with an `UndirectedEdge` key conforms on both sides.

### Spring-electrical graph layouts differ in orientation and detail

```sh
woxi eval 'GraphEmbedding[AdjacencyGraph[{{0,0,0,1,1,1},{0,0,0,0,1,1},
  {0,0,0,0,0,1},{1,0,0,0,0,0},{1,1,0,0,0,1},{1,1,1,0,1,0}}]]'
```

Woxi's own spring embedding draws the same shape as Wolfram's for small
graphs, but not always the same way around: the graph above comes out
mirrored left to right compared to Wolfram's drawing of it. `GraphEmbedding`
also reports the spring layout scaled into `[-1, 1]`, while Wolfram reports
edges about 1 long with the lowest coordinates at 0. A `Graph` drawn with an
explicit `PlotRange` already uses Wolfram's units, so the window shows the
same region of the drawing.

### Automatic layout of directed acyclic graphs: size cutoff and vertex order

```sh
woxi eval 'GraphPlot[Table[If[PrimeQ[n/m], 1, 0], {m, 51}, {n, 51}],
  DirectedEdges -> True]'
```

Woxi lays out connected directed acyclic graphs of up to 50 vertices in
layers and larger ones with a spring-electrical embedding. Wolfram's front end
(from notebooks' stored renderings) layers such graphs of 34 and 42 vertices
and spring embeds ones of 51 and 140; the exact cutoff in between was not
determined. Within a layer Wolfram
also orders the vertices differently (vertices without successors tend to
come first), by a crossing-reduction heuristic that is internal. **Not
reproducible** from the available output.

### Arrowheads of a tall, labeled layered drawing under `ImageSize -> {w, h}`

```sh
woxi eval 'ExportString[GraphPlot[Flatten[Table[Rule @@@ Partition[
  NestWhileList[If[EvenQ[#], #/2, 3 # + 1] &, i, # > 1 &], 2, 1], {i, 2, 17}]],
  DirectedEdges -> True, VertexLabels -> All, ImageSize -> {500, 500}], "SVG"]'
```

A graph of more than 20 vertices gets arrowheads 2.5 vertex radii long as a
fraction of the layout's width. Under an explicit `ImageSize` the vertex
labels widen the automatic plot range those fractions are measured against,
so in a narrow layered drawing (a few columns, many layers) the heads come out
about twice as long as in Wolfram's rendering of the same plot, where they
stay about 2.5 vertex radii long. Not fixed: how Wolfram's front end sizes the
plot range around such labels was not determined.

### GraphPlot's legacy `EdgeRenderingFunction` arguments

`GraphPlot`, `LayeredGraphPlot` and `GraphPlot3D` hand an
`EdgeRenderingFunction` the arguments it had before `Graph` existed: the end
points, the edge as a list `{u, v}` in the direction it was given, and the
label of a `{u -> v, label}` edge, whose default drawing is then left out. That is what
the Demonstrations using the option were written against. wolframscript 15
passes the edge object instead, twice, and keeps drawing the label itself:

```sh
wolframscript -code 'Cases[GraphPlot3D[{a -> b, c -> b},
  EdgeRenderingFunction -> (e[#2, #3] &)], _e, Infinity]'
# {e[UndirectedEdge[a, b], UndirectedEdge[a, b]],
#  e[UndirectedEdge[b, c], UndirectedEdge[b, c]]}
woxi eval '…'
# {e[{a, b}, #3], e[{c, b}, #3]}
```

A rule-list edge becomes an `UndirectedEdge` oriented by vertex order
(`c -> b` is `UndirectedEdge[b, c]` when `b` comes first); a directed
`Graph` and `DirectedEdges -> True` keep `DirectedEdge`.

`GraphPlot3D` also returns its options as one list,
`Graphics3D[GraphicsComplex[…], {BaseStyle -> …, …}]`; Woxi's `Graphics3D`
splices that list into separate options (`Options[g]` agrees).

### `StreamPlot` streamline spacing is an approximation (not reproducible)

Woxi places evenly spaced streamlines (Jobard–Lefer) about 1/22 of each axis'
range apart by default. Wolfram's spacing depends on the field: counting the
streamlines crossing a vertical line, a uniform flow
(`StreamPlot[{1, 0}, {x, -1, 1}, {y, -1, 1}]`) has 29, but the flow around a
cylinder (`{x, -3, 3}, {y, -2, 2}`) has 17 at its upstream edge. Its seeding
algorithm is not recoverable from the output, so Woxi's default sits between
the two, and `StreamPoints` settings keep Wolfram's proportions to it.

### `StreamScale` arrowhead ratio (unverified)

For `StreamScale -> {length, points, Scaled[r]}` Woxi sizes each arrowhead
`r / 2` of its arrow. That factor is measured on stored Mathematica 14.3
pictures of plots with `Scaled[0.9]` (heads 0.45 of the arrow), not checked
against `wolframscript`. Where Wolfram picks shorter automatic segments (about
half of Woxi's fixed 0.08 of the plot range), its heads keep their size and so
take up a larger part of the arrow. The `points` element is ignored.

### `VectorPlot3D` lays its arrows out differently

Woxi centers one arrow in each cell of an `n`×`n`×`n` grid
(`VectorPoints -> n`). wolframscript
samples a staggered lattice with spacing `1 / (2 (n - 1))` of the side and
drops some of its points (4, 18, 49, 100, 221 arrows for `n = 2 … 6` of a
uniform field). Both make the longest arrow `L` `0.225, 0.18, 0.164, 0.155,
0.15` of the side for `n = 2 … 6` and `0.9 / n` from there on, draw all
arrows equally long by default, size the heads (`Arrowheads[{{0.3 L, 1.}}]`)
and tubes (`L / 20`) by `L` and widen the range (to `±1.222` for `{x, -1, 1}`
at `n = 4`, `±1.2` at `n = 6`), so only the layout differs. The widening for
other `n` (`1 / (0.9 / L - 1)` half sides) is fitted to those two values, the
second read off a Mathematica 14.1 rendering.

### `VectorPlot3D` `VectorScale` arrow lengths (unverified)

Under `VectorScale -> s` Woxi keeps the solid arrows (a tube with a cone
head) as Wolfram does and makes the longest `s` of the box side. That length
rule is read off a Mathematica 14.1 rendering of
`VectorPlot3D[…, VectorPoints -> 4, VectorScale -> 0.2]` (arrows about a
fifth of the box side), not checked against `wolframscript`.

### `StreamPlot3D` picks different extra seeds past the coarse lattice

`StreamPlot3D[…, StreamPoints -> n]` seeds a `k`×`k`×`k` lattice over the
middle 80 % of each side (`k³ ≤ n`, both sides agree) and tops it up with
points of a finer lattice. Which finer points come first differs: for
`k = 2` (`n = 9 … 16`) wolframscript takes the eight `(±r, ±r, ±r)` points
(`r = 0.267` on `{-1, 1}`) in the order `(-,-,+), (-,+,-), (-,+,+), (+,-,-),
(+,-,+), (+,+,-), (+,+,+), (-,-,-)`, Woxi nearest-the-center-first in
lattice order starting at `(-,-,-)`. So `StreamPlot3D[{-y, x, 0.2}, …,
StreamPoints -> 10]` draws its two inner helices through different seeds
(a different phase offset between them). The finer lattice is not
consistent either: for `k = 3` the extras are `(±0.4, ±0.4, ±0.4)` and for
`k = 4` `(±0.48, ±0.48, ±0.48)`, in yet other orders (probed with the
fields `{1, 0, 0}` and `{0, 0, 1}`, whose lines show the seeds' `(y, z)` and
`(x, y)`). Sorting by a floating-point distance to the center, by
`Nearest`, or by lattice order reproduces none of the observed orders.

### Plot argument forms from the reference pages that are still missing

Found by the round-4 parameter sweep of the plot reference pages; the
expected pictures come from the reference pages' own examples.

- 3D plots draw no legends: `ParametricPlot3D[{…, Legended[curve, "label"]},
  …]` draws the curve but no legend, and `PlotLegends` is ignored by the 3D
  plot functions.
- `Callout` labels (`PlotLabels -> Callout[Automatic, Above]` in `BarChart`,
  `PlotLabels -> Callout[Automatic]` in `PieChart`, `LabelingFunction ->
  Callout` in `ListPointPlot3D`) are drawn as plain labels beside their
  element, without the leader line.
- `Histogram[<|"one" -> {…}, "two" -> {…}|>, n, PlotLabels -> Automatic]`
  draws no dataset labels (`PlotLegends -> Automatic` does draw the legend).
- `ListPlot3D` of a height matrix numbers its x/y axes from 0, Wolfram from 1.
- `ListPointPlot3D[…, Filling -> …]` draws each stem as one `Line` segment
  in the dataset's color at `Opacity[0.5]` (the stem shade of
  `DiscretePlot3D`); wolframscript's primitive nesting for the stems is
  unverified, and the `{i -> j}` dataset-to-dataset filling forms are
  ignored.
- `Tabular` / `Dataset` column selection (`ListPlot[tab -> "col"]`,
  `NumberLinePlot[tab -> {"a", "b"}]`, `ListPolarPlot[tab -> {"θ", "r"}]`, …)
  is unsupported, since there is no `Tabular`.
- Region iterators (`Plot[f, {x} ∈ Line[…]]`, `ParametricPlot[…, {u, r} ∈
  region]`, `RegionPlot3D[…, {x, y, z} ∈ Ball[…]]`) are unsupported.
- `LogLogPlot` / `LogLinearPlot` with a lower limit of 0 (`{x, 0, 10}`) are an
  error; Wolfram plots from just above 0. `ScalingFunctions -> "Reverse"` is
  not applied to the log plots.
- `ComplexPlot[f, {z, Infinity}]` (the infinite-plane form) is an error.

### Styling options that still have no effect

Found by the round-5 parameter sweep of the plot reference pages: each is
accepted, but the picture is the same as without it.

- `Plot`: `ClippingStyle`, `ExclusionsStyle`, `PlotRangeClipping`,
  `PlotLayout`.
- `ListPlot`/`ListLinePlot`: `ClippingStyle`,
  `LabelingFunction -> f` with a pure function.
- `ScalingFunctions` other than `"Log"`/`"Log10"`/`None` (e.g. `"Reverse"`,
  `"Log2"`, `"SignedLog"`), and `ScalingFunctions` on `ParametricPlot`.
- `Graphics`: `PlotRegion`, `RotateLabel`, `AlignmentPoint`,
  `BaselinePosition`, `FormatType`; `LabelStyle` sets only the color.
- `ParametricPlot`: `BoundaryStyle`.
- `ContourPlot`: `Axes`, `AxesStyle`, `AxesLabel`, `AxesOrigin`,
  `BoundaryStyle`, `PlotPoints`, `PlotTheme`; `ClippingStyle` other than
  the default `None` under a `PlotRange -> {zmin, zmax}`.
- `PolarPlot`: `PlotPoints`; `FrameStyle` on a framed polar plot.
- `DensityPlot`, `RegionPlot`: `FrameStyle`.
- `Histogram`: `BarOrigin`, `LabelingFunction`; `ColorFunction` only for a
  single dataset; `ChartElementFunction` other than `"Rectangle"`,
  `"FadingRectangle"` and `"GlassRectangle"` (shaded as in `BarChart`).
- `BarChart`: `ChartElementFunction` other than `"Rectangle"`,
  `"FadingRectangle"` and `"GlassRectangle"` (whose shading is an
  approximation of WL's raster), `AxesOrigin`, per-axis `Axes -> {x, y}` and
  `AxesStyle -> {x, y}`; `ColorFunction` only for a flat list; `PlotTheme`
  other than `"Business"`.
  A horizontal chart (`BarOrigin -> Left`) shades its named element
  functions across each bar's thickness, but splits the category axis
  into equal bands that the bars fill: WL pads it, so a lone bar under
  `AspectRatio -> 0.25` covers only about a fifth of the height. It also
  leaves out WL's category ticks at the bar edges.
- `PieChart`: `PlotTheme`, `ChartElementFunction` other than
  `"GlassSector"`; `SectorSpacing` only for the space between rings.
- `PieChart` / `SectorChart` with `ChartElementDataFunction["GlassSector",
  "GradientDirection" -> "Angular"]`: the shading is drawn as 80 flat-colored
  steps (SVG has no conic gradient), and whether WL runs the profile from
  the sector's clockwise or counterclockwise edge is unverified (Woxi runs
  it in increasing SVG angle, i.e. clockwise on screen).

### Bar, pie and sector charts: remaining layout differences

Found by the graphics comparison suite (`charts/` group). Fixed: the
`ChartLayout`s (`"Stacked"`, `"Percentile"`, `"Overlapped"`, `"Stepped"`),
negative bars, `BarOrigin -> Top`, `Style`/`Labeled`/`Around` data wrappers,
`LabelingFunction -> Above`, `SectorOrigin` (angle, direction, inner
radius), the `SectorChart` mapping, `Histogram`'s `{min, max, dx}` and
`{"Log", n}` bins, `ScalingFunctions -> "Log"` and stacked histograms.
Still different:

- `ChartLayout -> "Stacked"` / `"Percentile"`: WL pads the x range on the
  left as if there were more groups; Woxi starts it 2% before the first
  bar, as for grouped bars.
- `BarOrigin -> Top` draws no bar-edge marks on the top axis.
- `BarOrigin -> Left` with `ChartLayout -> "Percentile"`: Woxi's value axis
  runs on to 110 (10% past the stack); WL's ends at 100.
- A flat list under `ChartLayout -> "Stacked"`/`"Percentile"` is piled into
  one bar, as a stored Demonstration output (Mathematica 14.1) shows for
  `BarOrigin -> Left`; the vertical chart's placement of its `ChartLabels`
  (one per value) is unverified.
- A `PieChart` with a long `PlotLabel` and a small `ImageSize ->
  {150, 150}`: Woxi sets the title in its 16 pt chart-title size, so it
  overruns the picture's left edge; WL's title fits above the pie.
- A donut (`SectorOrigin -> {Automatic, r}`) keeps the plain pie's outer
  radius; WL's fills a little more of the frame.
- `Placed[…, "RadialCallout"]` labels: WL shrinks the pie less and bends
  the leaders; Woxi draws straight short leaders.
- `PairedBarChart`'s edges are black, not gray.
- `BubbleChart`: tick labels are too large and the largest bubble is about
  0.75 of WL's radius.
- Automatic `BarSpacing` uses WL's spacing for charts of few bars (a bar
  0.902 of its step, groups four bar gaps apart). Flat lists follow WL as
  the bar count grows; grouped charts of many bars do not (WL narrows them,
  for `Table[Range[5], 6]` to 0.661 of the step, and lets 8 × 6 bars
  touch).
- A framed grouped `BarChart`'s tick between two groups is a fixed 2.73 pt;
  WL's is scaled (`{0.008, 0}`) and varies with the chart.
- `PieChart` of several datasets keeps the plain pie's outer radius; WL's
  rings fill a little more of the frame.
- `PieChart` ring labels (`Labeled[dataset, label, {{θ, r}, {ox, oy}}]`):
  Woxi applies `{ox, oy}` as a `Text` offset in both directions. A stored
  Demonstration output (Hill's apportionment) shows WL lifting the labels by
  `oy` but keeping them centered on `θ` for `ox` from 0.15 to -1.8. Where WL
  puts a ring label without a position (Woxi: centered in the ring at the
  top) is unverified.
- A log x axis (`Histogram[…, {"Log", n}]`) is labeled `0.05, 0.1, 0.5, …`
  where WL writes `0.010, 0.100, 1, 10`.
- `DiscretePlot`: `ExtentSize`.
- `Grid`: `ItemSize`.

### Automatic histogram bins are too narrow for large samples

`HistogramList`/`Histogram` without a bin spec take the Freedman–Diaconis
width `2 IQR / n^(1/3)` rounded to 1, 2 or 5 times a power of ten. That
matches Wolfram for small and medium samples (all the `HistogramList` unit
tests, and samples of 10 to a few hundred skewed means, where Wolfram uses
widths of 0.2, 0.1, 0.05 and 0.02). For a sample of 10,000 reals from
`SkewNormalDistribution[0, 1, 8]`, Wolfram (14.1, from a stored notebook
snapshot) draws bins of width 0.2. Its own bin counts put the IQR at about
0.835, so the Freedman–Diaconis estimate is 0.078, which Woxi rounds to 0.1.
Wolfram's widths are about twice as wide here, so for large `n` it is not
using plain Freedman–Diaconis. Two rules fit all of these observations: one
caps the `n` in the estimate somewhere between about 400 and 1,300, and the
other switches to Sturges' rule for large samples. Without a `wolframscript`
run on deterministic large data, there is not enough evidence to choose
between them.

Very small samples differ too, and not by a rounding rule Woxi could
copy. Wolfram's `InterquartileRange` interpolates (`3/2` for `{1, 2, 3}`),
and with it the estimate for `{1, 2, 3}` is 2.08, for `{1, 2, 4}` 3.12 and
for `{1, 5, 9}` 8.32. Wolfram bins them with widths 1, 5 and 5, Woxi with
2, 5 and 10:

```sh
wolframscript -code 'HistogramList[{1, 2, 3}]'  # {{0.5, 1.5, 2.5, 3.5}, {1, 1, 1}}
woxi eval 'HistogramList[{1, 2, 3}]'            # {{0, 2, 4}, {1, 2}}
```

### Curve meshes: remaining differences

`Mesh`, `MeshFunctions`, `MeshStyle` and `MeshShading` on the curves of
`Plot`, joined `ListPlot` and `ListLinePlot` match wolframscript in the mesh
point positions, counts, colors and radii, except for:

- `MeshShading` with several mesh functions. Both take a rank-`k` array, and
  both reject a flat list (`MeshShading::colshd`, which Woxi does not print).
  Woxi indexes the array by each function's region in turn. Wolfram's
  indexing does not follow the regions:
  `Plot[Sin[x], {x, 0, 2 Pi}, Mesh -> {1, 1}, MeshFunctions -> {#1 &, #2 &},
  MeshShading -> {{Red, Blue}, {Green, Orange}}]` draws Green then Red, and
  with `Mesh -> {1, 2}` one stretch runs across the x mesh value without
  being split.
- `ListPlot[…, Joined -> True, Mesh -> Full]` draws each data point twice in
  Wolfram (16 points for 8 data), once in Woxi. The picture is the same.
- A `Mesh -> All` point where a curve is cut off at the plot range's edge is
  clipped to the plot area in Wolfram, so only its inner half shows. Woxi
  draws the whole dot.
- A list plot's dot `PointSize` is a fraction of the plot area's width in
  Wolfram (about 340 pt of a 360 pt image, depending on the tick labels).
  Woxi uses the image width, so dots, and list-plot mesh points with them,
  are about 5% larger.
- `Mesh -> True` (Wolfram: 50 x values) and `Mesh -> {1.5, 3}`, which
  Wolfram rejects with `Mesh::ilevels`, give no mesh. Woxi does not print
  the message.
- In `{Plot[…, Mesh -> Full], Plot[…, Mesh -> All]}`, Wolfram draws each plot
  half as wide while keeping the absolute dot and line sizes. Woxi draws the
  plots full size, so the mesh points look much smaller when the picture is
  scaled down.

### Mesh points of a `ParametricPlot3D` curve lie over the line

A Demonstration's snapshots of a `ParametricPlot3D` curve with
`PlotStyle -> Thick, Mesh -> 20` and `MeshShading` show the black mesh points
mostly hidden by the line, only their edges sticking out beside it. Woxi draws
the points over the line, so they stand out more.

### Side-by-side comparison with wolframscript: remaining differences

Found comparing the pictures of the Wolfram-Language-Graphics-Tests suite
(wolframscript and Woxi rendering the same `Export[…, "SVG"]` calls):

- `Show[p1, p2]` merges the plot ranges; Wolfram keeps the first plot's
  automatic `PlotRange`, cutting off the second plot's data outside it.
- The automatic `PlotRange` of `ListPlot` keeps every point; Wolfram drops
  outliers (`ListPlot[{0, 1, 2, 3, 100, 5, 6, 7}]` shows about 0–16).
- `Placeholder[…]` itself has no display form (the numbered placeholder
  boxes of `PlotLegends -> Automatic | "Placeholder"` are drawn).
- `Labeled[f, label, pos]` without a side (`3`, `Scaled[s]`) puts the
  label above or below the curve point, a step along a sloping curve; WL's
  own search lands a few points away (`Labeled[Sin[x], "sin(x)", 3]`: WL
  shifts the box 2.5 pt right). WL sizes the `PlotRangePadding` for an
  `Above` / `Below` label slightly larger than Woxi.
- Per-point `Labeled[pt, label, pos]` in `ListPlot` data ignores `pos`.
- `Highlighted[f, Placed["Ball" | "Dropline", x]]`: WL 15 labels the
  callout `Rotate[x, y, 0]` (x turned by y radians), which Woxi copies; its
  box width (39 pt for "2"/"0.45", 56 pt for "2.5"/"2500") follows no rule
  found, Woxi sizes it as both numbers plus 11 pt.
- `PlotLayout` panels of labeled datasets (`ListPlot[{Labeled[d1, "a"],
  Labeled[d2, "b"]}, PlotLayout -> "Row"]`): WL centers each label at the
  top of its panel; Woxi draws it as the panel's end label.
- Graphics `PlotMarkers` (`PlotMarkers -> {{Graphics[…], size}, …}`) and
  `PlotMarkers -> Automatic` shapes draw the default dot.
- Point-level `Style[point, …]` in `ListPlot` data is not applied (a styled
  dataset or the whole styled data is).
- Tick labels are sized for Arial (to reproduce WL 15's `ImagePadding`), but
  drawn in Atkinson Hyperlegible Next, whose digits are wider: a long left
  tick label such as `6000` loses part of its first glyph at the image edge.
- Wolfram's front end also applies `ImageSizeMultipliers` to automatically
  sized graphics inside text-like constructs (`f[g]` is drawn 360 wide in
  Woxi); lists and layouts: see "Graphics inside lists and layouts".
- TraditionalForm: `Binomial` and `HypergeometricPFQ` are written as calls,
  `Div`/`Grad`/`Laplacian` lose their variable subscript, and a product
  with a fraction factor is not merged into one fraction.

### `ScalingFunctions`: remaining differences

Scaled plots are the plot of the scaled function (`Plot[Log[f], …]`) with
the ticks of `Charting`ScaledTicks`, as in Wolfram, so what still differs
comes from elsewhere:

- The automatic y range of `Plot` is Woxi's IQR fence, not Wolfram's
  clipping: `Plot[x^2, {x, 0, 10}, ScalingFunctions -> "Log"]` reaches down
  to about `0.01` where Wolfram stops at `0.039` (`Plot[Log[x^2], …]` is
  clipped at `-3.25`), and `Plot[Abs[Gamma[z]], {z, -4, 8}, ScalingFunctions
  -> "Log"]` misses the `10^5` spike at `z = -4`, which Wolfram's first
  sample just inside the interval hits (see "`Plot` samples just inside the
  interval's ends").
- Wolfram's Plot range reaches out to the scaled 0 (`Plot[Exp[x], {x, 1,
  10}, ScalingFunctions -> "Log"]` starts at `1`, `Plot[1/x^2, {x, 1, 10}]`
  at `0`); Woxi's starts at the lowest sample.
- On a `"Reciprocal"` axis Wolfram's x axis sits at the scaled `0` (the
  original infinity); Woxi's at the lowest sample.
- The x tick label at the axes' crossing is dropped even where Wolfram
  keeps it (`ScalingFunctions -> {None, {-Log[#] &, Exp[-#] &}}` hides the
  `0`, `{"Reverse", None}` the `0` at the right end).
- A framed plot's scaled (non-log) axis gets the scaled tick labels but
  plain automatic tick marks; a framed log axis has no minor tick marks on
  its left edge.
- Automatic `GridLines` on a scaled (non-log) axis are spaced linearly in
  the scaled coordinate rather than at the scaled ticks.

### Merged graphics use a different tick font

A plot merged with other graphics by `Show` (say a `DensityPlot` under a
`StreamPlot`) is redrawn by the `Graphics` renderer, whose tick labels are a
monospace font, larger than the plot renderer's sans-serif ones. Wolfram draws
both alike.

### Lines of a `Column` in a `Text` label are set closer together

The lines of `Text[Style[Column[{"0000", "Step: 0"}], 18], pos]` inside a
`Graphics` are one font size apart (18 pt) in Woxi; Wolfram's front end sets
them about 25 pt apart (roughly 1.4 font sizes), as its line height plus the
`Column`'s own row spacing. The same `tspan` layout also serves a string with
`"\n"` line breaks, whose Wolfram pitch has not been measured.

### Lines of a text `Column` are set farther apart

A `Column` of four 16-digit strings is 88 pt tall in Woxi (one line every
22 pt at its 14 pt text), so in a `Pane[…, {150, 80}]` its last line is cut
off. A stored front-end rendering of the same layout sets the lines about
17 pt apart (13 pt text), and all four fit the pane. (Measured off a stored
front-end snapshot, not re-verified against wolframscript.)

### Graphics inside lists and layouts: remaining differences

An automatically sized picture in a list, `Grid`, `Column`, `TableForm` or
`Row` with a separator is drawn at half its size (a quarter in a `Row` of
several items), at that size, as Wolfram draws it. What still differs:

- A picture whose data Woxi cannot draw again keeps its full-size rendering,
  shrunk: one whose `Show` redraw differs from it (`Plot` with
  `PlotLegends`, a few `ListPlot` ranges with `AspectRatio -> Automatic`)
  and whose call cannot be evaluated again (it has a side effect, or its
  meaning depends on something other than its own arguments and their
  symbols' values, such as a function that reads a `Table` iterator).
- `Legended[plot, legend]` in a list: Wolfram fits plot and legend together
  into the 180 pt (`{Plot[x, {x, 0, 1}, PlotLegends -> Automatic]}` is
  196 pt wide); Woxi draws the plot 180 wide and puts the legend beside it.
- `Graphics3D` at a reduced width is square in Woxi and taller in Wolfram
  (`{Graphics3D[Sphere[]]}` 196 x 196 vs 196 x 180), and the 3D surfaces of
  a `TableForm` of `SphericalPlot3D`s come out somewhat smaller.
- Line wrapping only breaks between the list's own elements; a nested list
  wider than the page is not broken inside, as Wolfram does.
- The braces are a stretched serif glyph approximating Wolfram's; plot
  heights are whole points, so a wrapped list can be 1 pt taller.
- `Grid`/`Column` cells are 6 pt apart, Wolfram's gap is about 5.5 pt
  (`Grid[{{g, g, g}}]` of 100 pt pictures is 312 wide, Wolfram 311).
- `Labeled[plot, label, Top]` keeps its picture at full size; Wolfram
  reduces it the way it reduces a picture nested in any other layout. In a
  `GraphicsGrid` cell the difference shows: Wolfram's plot takes under half
  the cell's width while its label spans the cell, where Woxi's plot fills
  about three quarters of it. (Measured off a stored front-end rendering of
  `GraphicsGrid[{{Labeled[ListPlot[…], Row[{…}], Top], …}}, ImageSize ->
  600]`, not re-verified against wolframscript.)

### `Column` item heights with `ItemSize` and large text

`Framed[Column[{"10", "♠"}, Center, 0, ItemSize -> {3, 2},
ItemStyle -> Directive[24, Bold]]]` is 52 pt wide in both engines, but
Wolfram's box is about 57 pt tall and Woxi's 82 pt: Woxi pads each 24 pt
text item to 32 pt and reads the item height `2` as two 14 pt lines plus
padding (36 pt), where Wolfram's items stay about one font size tall. A
string separator in a `Row` (`"  "`) is also wider in Woxi (monospace
spaces, about 17 pt) than in Wolfram (about 8 pt).

### Tables, grids and typeset math: remaining layout differences

Found comparing `Export[…, "SVG"]` of both engines:

- `GraphicsGrid` with `ImageSize -> Automatic`: a single plot is drawn 600
  wide by Wolfram (a single `Graphics[…]` keeps its own 360), and a row of
  pictures of different shapes gets one shared height in Wolfram; Woxi
  keeps each cell's own shape. The cell gaps are not decoded: with
  `d = Graphics[Disk[]]` and `r = Graphics[Rectangle[{0, 0}, {2, 1}]]`
  Wolfram gives `{{d, d}}` 600 x 300 (disks 269 across, Woxi about 262),
  `{{r, r}}` 600 x 165 (Woxi 170), `{{r}}` 347 x 188 (Woxi 360 x 203),
  `{{d}, {r}}` 355 x 547 (Woxi 360 x 563); with `Spacings -> 0` they agree
  (`{{r, r}}` 600 x 156). The gap Wolfram leaves around a picture is
  neither a fixed number of points nor a fixed fraction of the cell (about
  17 pt of a 360 cell, 18 of 300, 15 of 200, 11 of 120). A row of two
  plots with `ImageSize -> {250, 250}` is about 500 wide in both engines,
  but a stored front-end rendering draws each picture about 205 pt wide
  where Woxi draws it 227 wide, so a `ListPlot` with `AxesOrigin -> {0, 0}`
  there keeps its x-axis `0` label in Wolfram (its y axis runs under
  2.6 pt below the crossing) and drops it in Woxi (2.63 pt). (Not
  re-verified against wolframscript.)
- A `GraphicsGrid` of plots with `Frame -> True` and
  `ImageSize -> {550, 350}` (a spanning plot over a row of two) is framed
  481 x 343 by Wolfram, its cells a little shorter than Woxi's 524 x 350,
  and Wolfram keeps some room between each plot's label and the frame
  where Woxi's cells touch it. A long `PlotLabel` of the plot fitted into
  a spanning cell spills over the plot's own width in Wolfram (it has the
  cell's width to itself), where Woxi shrinks it to the plot's width.
  (Measured off a stored front-end rendering of the notebook, not
  re-verified against wolframscript.)
- A `Grid`'s vertical `Spacings -> {w, v}` adds `0.8 v` em to every row
  (a framed 14 pt row with `v = 2` is 38.8 pt tall, a 16 pt one 41 pt),
  but a `Grid` without `Spacings` adds nothing in Woxi, so the two do not
  meet at Wolfram's default `v`. (Measured off a stored front-end
  rendering of a `Text@Grid` table, not re-verified against
  wolframscript.) A lone `Spacings -> h` is `{h, Automatic}` in both
  engines: a snapshot of `Grid[…, ItemSize -> {{6, 2}}, Spacings -> 1]`
  of 18 pt rows has a row pitch of about 21 pt, the same as without
  `Spacings`.
- A `TableHeadings` rule adds 1 pt to the gap it sits in only in Wolfram.
- Table and typeset text is 14 pt in Woxi, 13 pt in Wolfram, so every
  table is about 8% larger (the row pitch, 1.33 em, and the column gaps
  are the same in em).
- A subscript inside a `Style`d run (nested `<tspan>`s under
  `dominant-baseline="central"`) is drawn raised, like a superscript, when
  resvg rasterizes the SVG; a plain one (`BaseForm` cells) is lowered.
- `TraditionalForm` (box layout): `ℯ` is a plain upright `e` (the embedded
  fonts have no double-struck one); operators inside scripts and nested
  fractions keep their full spacing where Wolfram sets them tight
  (`n=0` under a `∑`, `1+x` in a matrix fraction); an implicit product's
  space is a full monospace advance, wider than Wolfram's.

### Automatic `Plot` range: outlier quantiles are approximate

Both engines clip outliers off an automatic range with the rule of the
internal ``Charting`CommonDump`icomputeSceneRange``
(17.5 % / 82.5 % quantiles `lo`,
`hi`; an extreme further than `2.5 (hi - lo)` beyond is replaced by
`1.5 (hi - lo)` beyond). `ListPlot` matches exactly. For `Plot` the rule runs
inside the kernel's ``Visualization`Core`Plot`` on its own adaptive samples;
Woxi weighs its samples by the x stretch each stands for, which lands within
about 1 % of WL's value (`Plot[Exp[x], {x, -1, 10}]`: WL 7948, Woxi ≈ 8070),
not on it. WL also clips some curves the rule leaves alone on the continuous
curve (`Plot[x^6, {x, 0, 1}]` stops at 0.634 in WL, Woxi shows all of it to 1).

A partly automatic range, `PlotRange -> {0, Automatic}`, still gives the fully
automatic range in Woxi; WL clips its automatic end against the given one
(`ListPlot[{1, 2, 3, 4, 100, 5, 6, 7}, PlotRange -> {0, Automatic}]` → WL
y range `{0, 17.5}`).

`NIntegrate` now uses global Gauss–Kronrod refinement with a
double-exponential singularity handler. The reviewed smooth monitor has
77 samples; the singular `1/Abs[Sqrt[x]]` monitor on `{x,-1,0,1}` has
262 samples in Wolfram's order, agreeing within machine rounding.
Near nonzero singular endpoints, arbitrary-precision sample coordinates
avoid cancellation in the double-exponential tail.

### `Dendrogram` leaf order is reconstructed, not exact

Woxi orders the leaves with a model fitted to WL's output: single linkage,
the new cluster in the first slot of the merged pair, the last slot moved
into the second, and ties going to the last pair found. That reproduces
sorted data and most permutations, but not every case:

```sh
wolframscript -code 'Cases[Dendrogram[{10, 12, 0, 1}], Inset[Framed[Short[l_], ___], ___] :> l, Infinity]'
# {10, 12, 1, 0}; Woxi draws 10, 12, 0, 1
```

Equal dissimilarities between several pairs (`{6, 5, 1, 2}` → WL
`6, 5, 2, 1`) also order differently. The plot geometry (leaf padding,
depth, label strip) is measured from WL's default 360 pt and 432 pt
pictures rather than derived from its `PlotRangePadding`/`ImagePadding`.


### A stream plot's `BoundaryStyle` along the plot-range edge

```wolfram
StreamPlot[{-y, x}, {x, -1, 1}, {y, 0, 1},
  RegionFunction -> Function[{x, y}, x^2 + y^2 < 1], BoundaryStyle -> Red]
```

Woxi outlines only where the `RegionFunction` cuts the field (the arc).
wolframscript also outlines the bottom edge of the region, and draws it at
`y ≈ -0.034`, inside the plot-range padding below `y = 0`, because its
outline follows the boundary of its padded sampling mesh. Its arc points
lie on the circle only to about `5e-5` for the same reason.

## Images

### `Image3D` volume rendering is an approximation

Wolfram draws an `Image3D` as a translucent volume in a 3-D box. Woxi's
visual hosts ray-cast the voxels in perspective from the `ViewPoint`
(with the `ViewVertical` up) onto a canvas of the `ImageSize`, in
Wolfram's image coordinates (the first slice is the top layer, the first
row lies at the largest y). `ClipRange` cuts its box out of the volume,
`SphericalRegion`, `Method -> {"InterpolateValues" -> True}`, `Axes`,
`AxesEdge` and `AxesLabel` are honored. The transfer function (black
voxels as a dark haze, bright ones nearly opaque), the padding, the tick
and label placement and the absence of lighting are Woxi's own, so the
picture resembles but does not match Wolfram's; `ColorFunction` and
`Boxed -> True` are ignored. The CLI still prints the `Image3D[…]`
expression.

### `ImageEffect[img, {"Comics", {t1, t2}}]` draws edges, and `ListDeconvolve`

Wolfram also draws the edges of the picture in black, by a filter that is not
decoded: it is not `EdgeDetect`, whose result differs in place and number of
pixels. Thresholds, their default and the dots of the middle band agree, so a
picture without edges is the same. Regularized `ListDeconvolve` finds another
solution than Wolfram's `"DampedLS"` and `"TotalVariation"` methods.

### `HistogramTransform` equalizes on the bands, not on a spline

Woxi maps each pixel to the midpoint of the band its value occupies in the
cumulative distribution, rescaled from the 256 display levels to `k/255`. That
reproduces wolframscript exactly whenever the distinct values are few or evenly
spread — a four-value ramp, a two-value image, a constant channel, and the
256-level identity all agree to the last bit — but wolframscript actually
*interpolates* the cumulative distribution (its `Interpolation::inhr` message
leaks out for a constant channel), so for other value distributions the two
differ by up to about 3·10⁻³:

```sh
wolframscript -code 'ImageData[HistogramTransform[Image[{{0., 0.25, 0.5, 0.75, 1.}}]]]'
# {{0.1, 0.301961, 0.501961, 0.701961, 0.901961}}
woxi eval 'ImageData[HistogramTransform[Image[{{0., 0.25, 0.5, 0.75, 1.}}]]]'
# {{0.0984314, 0.299216, 0.5, 0.700784, 0.901569}}
```

Reproducing the rest needs wolframscript's exact spline through its 256-bin
histogram. Test rounded (`Round[100 …]`) or on the exact cases above.

### `ColorBalance` matches the Bradford model to ~3·10⁻⁴

Both engines run a von Kries adaptation in Bradford cone space over the same
D50 working matrix, dividing away the *chromaticity* (XYZ normalized to
`Y = 1`) of the reference. Woxi lands within about 3·10⁻⁴ of wolframscript,
which is enough for `Round[100 …]` to agree everywhere but not for a bare
`ImageData` comparison:

```sh
wolframscript -code 'ImageData[ColorBalance[Image[{{{0., 1., 0.}}}], Green]]'
# {{{0.863451, 0.863391, 0.863085}}}
woxi eval 'ImageData[ColorBalance[Image[{{{0., 1., 0.}}}], Green]]'
# {{{0.863393, 0.863393, 0.863393}}}
```

wolframscript's answer is not even neutral — the three channels differ in the
fourth decimal — so its matrix product is not the textbook one. Ruled out:
D65 primaries (an order of magnitude worse), the rounded Bradford inverse, and
CAT02/plain-von-Kries cone matrices.

A *two*-channel image (gray plus alpha) diverges outright: Woxi balances the
gray channel and drops the alpha, wolframscript mixes the two channels into
something that is not the balance of either. Same family as the four-channel
`ColorConvert` entry below — an unusual channel count with no color space to
go by.

### `Pruning[image]` picks the other pixel of a final pair

The counted form `Pruning[image, n]` conforms exactly. The bare form, which
wears every thin arc down to a single pixel, agrees with wolframscript
everywhere except which of the last two pixels is kept:

```sh
wolframscript -code 'ImageData[Pruning[Image[{{0, 0, 1, 0, 0}, {0, 0, 1, 0, 0},
                                              {0, 0, 1, 0, 0}, {1, 1, 1, 1, 1}}]]]'
# the surviving pixel is in the bottom row
woxi eval '…'
# the surviving pixel is one row up
```

Woxi keeps the first pixel in raster order of a component that a pass would
empty. That matches wolframscript for horizontal, vertical and diagonal pairs
alike in every other case tried, so the rule wolframscript really uses is
something else again — it is not raster order, reverse raster order, or
distance from the component's centroid.

### `ColorConvert` of a four-channel image with no color space

```sh
wolframscript -code 'ImageData[ColorConvert[Image[{{{1., 0., 0., 0.25}}}], "RGB"]]'
# {{{1., 0., 0.25}}}
woxi eval 'ImageData[ColorConvert[Image[{{{1., 0., 0., 0.25}}}], "RGB"]]'
# {{{1., 0., 0.}}}
```

With `ImageColorSpace -> Automatic` and four channels, wolframscript builds its
three output channels out of channels 1, 2 and **4** — it keeps the alpha and
drops the blue. Given `ColorSpace -> "RGB"` explicitly it agrees with Woxi
(alpha rides along untouched). Not reproduced: it looks like an off-by-one in
wolframscript's channel handling, and the explicit spelling conforms.

### ImageAdd and friends refuse mismatched dimensions

```sh
wolframscript -code 'ImageData[ImageAdd[Image[{{0.1, 0.2}}], Image[{{0.3}}]]]'
# {{0.4, 0.2}}
wolframscript -code 'ImageData[ImageAdd[Image[{{0.3}}], Image[{{0.1, 0.2}}]]]'
# {{0.5}}
woxi eval 'ImageData[ImageAdd[Image[{{0.1, 0.2}}], Image[{{0.3}}]]]'
# Error: Evaluation error: ImageAdd: images must have the same dimensions and channels
```

The result always takes the first image's dimensions, but the second image is
read differently depending on which is larger: a smaller second image is
applied at the top-left and the rest of the first is passed through, while a
larger one contributes its *last* element (`0.3 + 0.2 = 0.5`), not its first.
`ImageMultiply` and `ImageSubtract` behave the same way.

Refusing is at least honest, but it refuses with a hard error, which aborts the
enclosing evaluation.

### Four image heads accept a bad specification silently

```sh
wolframscript -code 'ImageCrop[Image[{{0.1, 0.2}}], x]'
# ImageCrop::arg2: x is not a positive integer, pair of integers, Full or Automatic.
woxi eval 'ImageCrop[Image[{{0.1, 0.2}}], x]'
# ImageCrop[-Image-, x]     (no message)

wolframscript -code 'ImagePad[Image[{{0.1, 0.2}}], x]'
# ImagePad::imgpadn: Expecting a number or a 2 by 2 matrix of numbers instead of x.
woxi eval 'ImagePad[Image[{{0.1, 0.2}}], x]'
# ImagePad[-Image-, x]      (no message)

wolframscript -code 'TotalVariationFilter[{1, 2, 3, 4, 100}, -1]'
# TotalVariationFilter::arg2: Expecting a non-negative real number, a vector of
# such numbers (for multi-channel images) or Automatic instead of -1.
woxi eval 'TotalVariationFilter[{1, 2, 3, 4, 100}, -1]'
# TotalVariationFilter[{1, 2, 3, 4, 100}, -1]   (no message)
```

These return the right expression and only the message is missing, so they are
conformance gaps rather than wrong answers. `Blur` and `ImageMultiply["x"]` are
missing `::bdrad` and `::bdarg` for the same reason. Note that
`TotalVariationFilter`'s second argument is a regularization parameter, not a
neighborhood range, so it does not share the other filters' validation.

More than the documented number of arguments gives `::argt` in Woxi where
wolframscript routes through its options machinery and gives `nonopt` —
systemic across `ImageTake`, `ImagePartition` and `DistanceTransform`.
The hypothesis tests share it: `FisherRatioTest[a, b, 1, "TestStatistic"]`
gives `FisherRatioTest::argb` (WL: `nonopt` … beyond position 3), and
`VarianceEquivalenceTest[{a, b}, "TestStatistic", All]` stays unevaluated
without WL's `nonopt` … beyond position 2.

### FindThreshold implements only the default method

`FindThreshold[image]` and `FindThreshold[data]` follow the default
"Cluster" method (Otsu): real levels in 256 bins over their own range,
integer levels on their raw values, the first maximizing bin as the threshold,
the midpoint when only two levels occur, and `1.` for a constant image. The
one-argument `MorphologicalBinarize` uses the same split binned on `[0, 1]`.
`Method` options are not supported.

### EdgeDetect keeps a whole flat gradient plateau

```sh
wolframscript -code 'ImageData[EdgeDetect[Image[{{0, 0, 1, 1, 0, 0, 1, 1, 0, 0}}]]]'
# {{0, 1, 0, 1, 0, 1, 0, 0, 1, 0}}
woxi eval 'ImageData[EdgeDetect[Image[{{0, 0, 1, 1, 0, 0, 1, 1, 0, 0}}]]]'
# {{0, 1, 0, 1, 1, 1, 1, 0, 1, 0}}
```

A period-4 square wave is resonant with the default radius-2 kernel and
produces a gradient magnitude that is *exactly* constant across six pixels.
wolframscript keeps alternating ones there; Woxi's non-maximum suppression
keeps the whole plateau.

No rule over the magnitudes of the two neighbors can tell index 3 from index 4
in that run — both have equal magnitudes on both sides — so the tie-break uses
information that could not be identified from the outputs. Every
non-degenerate case matches, over 15 reference cases spanning 1D and 2D shapes,
color and Byte images, and explicit thresholds. **Not reproducible.**

### LaplacianGaussianFilter and DerivativeFilter are unimplemented

```sh
wolframscript -code 'First[ImageData[LaplacianGaussianFilter[Image[{{0., 0., 0., 1., 0., 0., 0.}}], 1]]]'
# {0., 0., 1.8418419230004717, -3.683683846000945, 1.8418419230004717, 0., 0.}
wolframscript -code 'First[ImageData[DerivativeFilter[Image[{{0., 0., 0., 1., 0., 0., 0.}}], {0, 1}]]]'
# {0.05771365940052183, -0.21539030917347252, 0.803847577293368, 0., …}
```

Both are feature gaps rather than divergences. Neither can reuse
`GradientFilter` directly: `DerivativeFilter` normalizes its kernel
differently (the impulse responses do not agree up to a scale factor), and
`LaplacianGaussianFilter`'s three-tap response at radius 1 is a scaled second
difference rather than the second-derivative-of-Gaussian kernel the name
suggests.

### LaplacianFilter's radius-1 response is weaker than Wolfram's

Woxi builds `LaplacianFilter[img, r]` from second differences of a
Gaussian with σ = r/2. Its radius-1 impulse response is a 3 x 3 kernel with
center -1.93, edge taps 0.362, and diagonal taps 0.119:

```sh
cargo run -- eval 'ImageData[LaplacianFilter[Image[ReplacePart[Table[0., {5}, {5}], {3, 3} -> 1.]], 1]][[2 ;; 4, 2 ;; 4]]'
```

No wolframscript reference is available yet. A Wolfram front-end snapshot
of `ImageAdjust[LaplacianFilter[photo, 1], {0.7, 0.6}]` on 75 x 75 Byte RGB
photos shows edges about 2–3 times stronger. The snapshot fits a
4-neighbor second difference scaled by roughly 1.6–1.9 far better (mean
pixel error 0.0014–0.005) than Woxi's kernel (0.049). That scale is close
to the `1.8418…` factor `LaplacianGaussianFilter` uses at radius 1 (see
above). The exact taps need a wolframscript probe, such as the impulse
response above, before the kernel is changed.

### `ImageResize` downsampling filter taps are unverified

When an axis shrinks, Woxi averages every source pixel an output pixel
covers (a box filter weighted by overlap); when it grows, it interpolates
linearly. A Wolfram front-end snapshot of an 18x reduction of a rasterized
disk shows the same soft gray edges, but the exact taps of Wolfram's
antialiasing filter need a wolframscript probe, such as:

```sh
cargo run -- eval 'ImageData[ImageResize[Image[{{0., 0., 0.}, {0., 1., 0.}, {0., 0., 0.}}], 1]]'
cargo run -- eval 'ImageData[ImageResize[Image[Table[If[i == 3, 1., 0.], {6}, {i, 6}]], {3, 6}]]'
```

### Color-space tags do not propagate

`ImageTake` and `ImagePartition` propagate an image's color-space tag;
`Blur`, `ImageAdjust`, blends, morphological operations and `ImageResize` all
construct an untagged image. Wolfram probably propagates — each needs its own
probe.

### `LABColor` and its family

`LABColor` is deliberately out of scope; `XYZColor`, `LUVColor` and `LCHColor`
belong to the same family, whose `ColorConvert` round-trips go through D50/D65
white points and WL-specific matrices that would all need to match bit for bit.

### `ColorData` named gradients

`ColorData["Rainbow", 0.5]` and `ColorData["Rainbow"]` (a `ColorDataFunction`)
are unimplemented. `ColorData[name, "ColorList"]` is
`Missing["NotApplicable"]` in WL, so the control points are not exposed — they
would have to be recovered by sampling and the interpolation scheme guessed.
The indexed schemes (1, 2, 3) are implemented but scheme 1 agrees to ~15 digits
rather than bit for bit.

### `ColorData["Named"]` collections (Studio: Select, View and Compare Named Colors demo)

`ColorData["Named"]`, `ColorData[scheme, "Range"]` and
`ColorData[scheme, "ColorList"]` stay unevaluated for the named collections,
so the Demonstration `Select, View and Compare Named Colors` initializes with
`Part::partw` errors and its color-dot panels are empty. Only `"HTML"` and
`"Legacy"` have lookup tables (by name). Making the notebook work needs the
exact `"Atoms"`, `"Crayola"`, `"GeologicAges"`, `"WebSafe"` and `"System"`
tables (names, RGB values and per-channel exactness) plus the shape of the
`"Range"` result, none of which can be reconstructed without `wolframscript`.

### `ColorQuantize` is a stub

Echoes unevaluated; a median-cut palette choice would likely be a
selection-artifact problem.

### `ImageMeasurements` intensity on color images

WL takes the luma and carries its Real32 rounding (`MinIntensity` of pure red
is `0.29899999499320984`); those measures are left unevaluated in Woxi.

### `GaussianFilter` on an image

Differs in the last digits because wolframscript rounds its **intermediates**
to f32 while Woxi rounds only at the boundaries. `wolframscript` is also
inconsistent with itself here, giving `0.80123907` and `0.80123901` for the
same kernel tap across evaluation orders.

### `ImageEffect[img, {"MotionBlur", r, θ}]` kernel (unverified)

Woxi averages `2r + 1` bilinear samples on a symmetric line at `θ` degrees.
Not checked against wolframscript (engine unactivated when it was
written); WL's kernel shape, its direction convention and its edge handling
may differ.

### `AudioTrim` on tiny objects

wolframscript gives `{{1., 0.}}` for `{0., 1., 0.}` but `{{1.}}` for
`{1., 0., 1.}`, dropping a non-silent sample — minimum-window artifacts at
44.1 kHz, not a rule worth matching. `FourierDCT`/`FourierDST` differ in the
last ULP.

### `ImageDeconvolve` shifts by a pixel and iterates its own way

Woxi deconvolves with a regularized inverse filter in the frequency domain
(`"DampedLS"`, `"Tikhonov"` and `"Wiener"` share it), so a 1×1 identity
kernel gives the input back, scaled by the regularization. wolframscript's
result is shifted one pixel up and to the left, the last row and column
repeated — with the identity kernel `{{1}}` and with the centered
`{{0, 1, 0}}` alike:

```sh
wolframscript -code 'ImageData[ImageDeconvolve[Image[{{0.1, 0.2, 0.3, 0.4, 0.5}}], {{1}}, Method -> "RichardsonLucy"]]'
# {{0.2, 0.3, 0.4, 0.5, 0.5}}
wolframscript -code 'ImageData[ImageDeconvolve[Image[{{0.1, 0.2, 0.3, 0.4, 0.5}}], {{1}}, Method -> {"Tikhonov", 0.01}]]'
# {{0.19998, 0.29997, 0.39996, 0.49995, 0.49995}}   (shifted, times 1/(1 + 0.01^2))
woxi eval 'ImageData[ImageDeconvolve[Image[{{0.1, 0.2, 0.3, 0.4, 0.5}}], {{1}}, Method -> {"Tikhonov", 0.01}]]'
# {{0.0990099, 0.19802, 0.29703, 0.39604, 0.49505}}
```

The iterative methods `"RichardsonLucy"`, `"SteepestDescent"` and
`"Hybrid"` reproduce the shifted identity-kernel result above, but in
general they are Woxi's own iterations on the spectral blur operator
(exact-step steepest descent, Richardson–Lucy with Biggs–Andrews
extrapolation for `"Preconditioned" -> True`, Golub–Kahan bidiagonalization
with a GCV-regularized projected problem, and lagged-diffusivity total
variation with `"Regularization" -> Automatic` taken as 0.002), not
transcriptions of WL's, so after a few iterations their values differ from
wolframscript's. The default `MaxIterations -> Automatic` runs 10
iterations. **Not reproducible** without WL's implementation.

### TotalVariationFilter runs its own descent

Woxi matches WL's scale invariance (the data is divided by its largest
magnitude first), the `0` parameter (replaced by `√$MachineEpsilon`, so the
result is the input) and the type of an image result, and converges to a
total-variation-smoothed result of the same shape, but not to WL's numbers:

```sh
wolframscript -code 'TotalVariationFilter[{0., 0., 1., 0., 0., 1., 1., 1., 0.5, 0.}]'
# {0.00069, 0.0068, 0.8, 0.1, 0.1, 0.9336, 0.9334, 0.9330, 0.5, 0.1}
woxi eval 'TotalVariationFilter[{0., 0., 1., 0., 0., 1., 1., 1., 0.5, 0.}]'
# {0.041, 0.059, 0.8, 0.081, 0.119, 0.938, 0.925, 0.938, 0.5, 0.1}
```

What is known of WL's iteration: `MaxIterations -> 1` is one Jacobi step of
`(1 - p Δ) u = f` (reflecting boundary, so every pixel becomes
`(p (u[i-1] + u[i+1]) + f[i]) / (1 + 2 p)`), and the second step is
`u2 = 2 J(u1) - f` with `J` that Jacobi map; `"Laplacian"` and `"Poisson"`
agree with `"Gaussian"` there. The third step fits no linear recurrence of
`J(u2)`, `u2`, `J(u1)`, `u1` and `f`, so a shrinkage step is active by then.
Woxi ignores `MaxIterations` and `Method`. **Not reproducible** so far.

### `Export` of a multi-segment `Sound`

Single `Play` and `Audio` exports are byte-identical to wolframscript. For
`Sound[{Play, Play}]` segment 1 matches byte for byte, but WL applies an
unexplained affine requantization to segment 2 (residual ≈ 0.54·s − 0.54 LSB,
uncorrelated with the time shift; not float32 rounding, not floor-versus-round,
not global normalization). Maximum error ≤ 1 LSB of int16.
**Not reproducible.**


## Graphs

Wolfram's graph layer is igraph-backed, and two classes of its output are not
recoverable from outside.

### `GraphData[]` carries a slice of the atlas, not all 12474 entries

Woxi bundles the named entities it can answer every property for, plus the
parametrized families (`{"Complete", n}`, `{"Cycle", n}`, `{"Path", n}`,
`{"Star", n}`, `{"Wheel", n}`, `{"CompleteBipartite", {m, k}}`). Names,
vertex labeling and edge order follow Wolfram's, and an unknown entity gets
the same `GraphData::notent` message and unevaluated result — but
`Length[GraphData[]]` is 14 against WL's 12474, and any entity outside the
bundled set is a `notent` where WL answers. Only the ~760-entry property list
is likewise abridged: `GraphData["Properties"]` returns the nine properties
Woxi answers.

Embeddings (`"VertexCoordinates"`, and the `VertexCoordinates` option of
the returned `Graph`) are carried, exact as wolframscript 15 stores them, for
`{"Barbell", n}`, `{"Circulant", {n, jumps}}`, `{"Complete", n}` with n = 1
or n ≥ 4, `{"CompleteBipartite", {m, k}}`, `"BislitCube"` and
`{"Configuration", {{9, 3}, 1}}`. The others (`{"Cycle", n}`, `{"Star", n}`,
`{"Wheel", n}`, `{"Path", n}`, the tabulated `{"Heptahedral", 6}` and
`{"Heptahedral", 26}`, …) fall back to Woxi's own `GraphEmbedding`
layout and the `Graph` carries no coordinates. The stored embeddings are
curated per entity, so not every one is reproduced:

- Barbells and complete graphs follow a rule (two unit circles around
  `{∓3/2, 0}`; a regular polygon with its middle vertex on top), but
  wolframscript writes some members in other radicals (`(-7 + Sqrt[5])/4`
  rather than `-3/2 + (-1 + Sqrt[5])/4`, sometimes a `Root` object). Woxi
  tabulates those forms for n = 5, 10, 12 (and the differently laid-out
  `{"Complete", 6}`); `{"Barbell", 15}`, `{"Barbell", n}` and
  `{"Complete", n}` from n = 20 on, and other such members give the same
  points in another form.
- Circulant layouts follow no single rule (`{8, {1, 3}}` is drawn as a
  bipartite graph, `{6, {1, 2}}` and `{10, {1, 2}}` as nested polygons).
  Woxi carries the ones the Demonstrations use and draws any other one as a
  regular polygon with a flat bottom edge.
- `{"CompleteBipartite", {m, k}}` is two columns at x = 1 and 2, except for
  the tabulated `{2, 3}`, `{2, 4}`, `{2, 5}`, `{4, 5}` (x = 0 and 1) and
  `{3, 4}` (machine numbers). Other members may be exceptions too.
- `{"Barbell", 3}` is numbered apart from the family (cliques `{1, 3, 5}`
  and `{2, 4, 6}`); Woxi carries it as a table.

The "Is This Graph Planar?" Demonstration also cycles through `{"Cone", …}`,
`{"Fan", …}`, `{"CompleteTripartite", …}`, `{"Cubic", {8, 3}}`,
`{"Quartic", {9, k}}`, `{"QueensTour", …}`, `{"Lattice", …}`, `{"Turan",
…}`, `{"Windmill", …}`, `{"BiggestLittlePolygon", 6}` and `"MoserSpindle"`,
whose vertex labeling and embeddings are not known here, so those examples
still answer `notent`.

The "Graph Automorphisms" Demonstration pages through 356 atlas entities;
the 54 Woxi bundles answer `"AutomorphismCount"` exactly as the
Demonstration's own permutation lists (it is counted from the edges, so any
labeling gives the same order), but the rest — including its default
`"AGraph"` and the `{"Fan", …}`, `{"Lollipop", …}`, `{"Tadpole", …}`,
`{"Polyiamond", …}`, `{"Tree", …}` families — answer `notent`.
`"LabeledImage"` is Woxi's `GraphPlot` of the graph with `VertexLabels ->
"Name"`, not wolframscript's curated drawing.

The "Effective Resistance between an Arbitrary Pair of Nodes in a Graph"
Demonstration steps through 100 polyhedral graphs. The 18 that Woxi bundles
(the tetrahedral, cubical and octahedral graphs, wheels, prisms,
`{"Antiprism", 4}`, `"BislitCube"`, the truncated and triakis tetrahedral
graphs, and `{"Heptahedral", 6}` and `{"Heptahedral", 26}`) give the same
resistance matrices as its snapshots. The other 82 answer `notent`. These are
`{"JohnsonSkeleton", n}`, the remaining `{"Heptahedral", n}` and
`{"Hexahedral", n}`, `{"Cubic", {n, k}}`, `{"Triangulated", {8, k}}`,
`{"SelfComplementary", {8, k}}`, `{"Fan", {2, n}}`, `{"Apollonian", 2}`,
`{"GeneralizedPrism", {3, 3}}`, `{"Configuration", {{9, 3}, 2}}`,
`{"CubicPolyhedral", 4}`, `{"Quartic", {9, 5}}`, `"SelfDualGraph1"`–`3`,
`"DuererGraph"`, `"FruchtGraph"`, `"HerschelGraph"` and `"SoiferGraph"`. Their
Knowledgebase vertex labeling, which orders the matrix entries, and their
`"Name"` texts are not known here. Even the Johnson skeletons, whose solids
PolyhedronData carries, can't be tied to their `GraphData` labels without
wolframscript. Separately, `GraphLayout -> "PlanarEmbedding"` gives a
crossing-free Tutte drawing, not Wolfram's grid drawing. That drawing has a
horizontal bottom edge from vertex 1 and puts other vertices on the outer
face (the tetrahedral graph has 3 inside, not 2).

Classes and indexed entities are not bundled either: `GraphData["Connected",
;; 5]` (the first entries of a class), `GraphData[{6, 125}, "Graph",
"Labeled"]` (the 125th 6-vertex graph) and the `"SpanningTrees"` property all
answer `notent`/`notprop`, so reference examples that lay these graphs out with
`GraphicsGrid`/`GraphicsRow` fail at the `GraphData` call — the grid layout
itself handles graphs, `Tooltip`-wrapped graphs and ragged
`Partition[…, UpTo[n]]` rows.

### Selection among equal optima

`FindVertexCover`, `FindEdgeCover`, `FindVertexCut` and `FindEdgeCut` each pick
one minimum solution via igraph internals. Three candidate models
(lexicographically smallest, complement of the lexicographically first or last
maximum independent set, greedy minimum-degree) are each contradicted by
probes: `CompleteGraph[4]` → `{1,2,3}`, `CycleGraph[6]` → `{2,4,6}` (not
`{1,3,5}`), `GridGraph[{2,3}]` → `{2,3,6}`. `FindVertexCut[PathGraph[{1..5}]]`
is `{4}` where `{2}` and `{3}` are equally small. **Not reproducible.**

`FindIndependentVertexSet[g, nspec]` and `FindIndependentVertexSet[g, nspec,
s]` (e.g. `FindIndependentVertexSet[g, Infinity, All]`, all maximal
independent sets) stay unevaluated: the reference page lists the sets in an
order that is neither sorted nor vertex-list order (`{{2, 6, 5}, {2, 3, 5},
{2, 3, 4}, {1, 4}}`), and that enumeration order is not reproducible.

`KnapsackSolve` is the same shape: value-optimal solutions are easy, but WL's
choice among ties follows its `LinearProgramming` simplex/branch-and-bound.
Reverse-index DFS fits some probes and max-count others, and the two
contradict.

### `FindHamiltonianCycle[g, k]` enumeration order

```sh
wolframscript -code 'FindHamiltonianCycle[Graph[{1<->2,2<->3,3<->4,4<->1,1<->3,2<->4}], All]'
# {{1<->3, 3<->2, 2<->4, 4<->1}, {1<->2, 2<->3, 3<->4, 4<->1}, {1<->2, 2<->4, 4<->3, 3<->1}}
woxi eval 'FindHamiltonianCycle[Graph[{1<->2,2<->3,3<->4,4<->1,1<->3,2<->4}], All]'
# {{1<->2, 2<->3, 3<->4, 4<->1}, {1<->2, 2<->4, 4<->3, 3<->1}, {1<->3, 3<->2, 2<->4, 4<->1}}
```

The set of cycles, their orientation and their count match (12 for
`CompleteGraph[5]`, 60 for `CompleteGraph[6]`), and `k = 1` is the
single-argument cycle on both sides; Woxi lists them in lexicographic DFS
order. WL's order is not lexicographic in any reading tried: on
`CompleteGraph[5]` it groups by last vertex descending (5, 4, 3), then by
second vertex descending, but the third vertex ascends in some groups and
descends in others. With `k` below the total, Woxi's first `k` are therefore
a different subset.

### Vertex order within a component

`ConnectedComponents` on an **undirected** graph: `Graph[{1<->2, 3<->4}]` gives
`{{1,2},{3,4}}` in Woxi and `{{2,1},{4,3}}` in WL. `WeaklyConnectedComponents`
already ships a divergent order for the same reason —
`{1→2}` lists as `{2, 1}` but the structurally identical `{7→8}` lists as
`{7, 8}`, and `{a→b}` lists as `{a, b}`. Every hypothesis tried (original
order, DFS pre/post, BFS from the target, degree-based start) is contradicted.
`WeaklyConnectedGraphComponents` is unimplemented for this reason.
**Not reproducible.**

### `TopologicalSort` vertex order

WL's vertex ordering is not reproducible by DFS reverse-postorder or by Kahn
with a min/max heap: `{1->3, 2->3}` → `{1,2,3}` needs Kahn-min, but
`{1->2, 1->3, 2->4, 3->4}` → `{1,3,2,4}` needs DFS, and the two contradict.
Also `{1->2, 3->4}` → `{3,4,1,2}` and `Graph[{1,2,3}, {1->3}]` → `{1,3,2}`.
A sweep of 115 random DAGs against 42 candidate algorithms (Kahn with a
min/max heap, FIFO and LIFO keyed on either `VertexList` index or vertex
value; DFS reverse-postorder over four start orders × four successor orders;
each of those on the transposed graph) tops out at 67/115 — no candidate fits.

The order in fact does not depend on the graph alone. `Graph[{4,1,2,7,3,6,5},
{6->7}]` and `Graph[{1,2,3,4,5,6,7}, {6->7}]` both give `{3,6,7,1,2,5,4}`, so
`VertexList` order is mostly ignored; but `Graph[{7,6,5,4,3,2,1}, {6->7}]`
gives `{3,6,7,1,5,2,4}`, and relabeling the same graph to the matching
strings gives `{c,d,e,f,g,b,a}`. That is WL's internal vertex hashing showing
through, and it is deterministic per run but not derivable.

All of WL's orders above are depth-first, though: a vertex whose only
successor has no other predecessor is always directly followed by it (`6, 7`
above), and code relies on that (pairing each vertex of a bipartite
equation/variable graph with the next one in the order). Woxi returns the
reverse postorder of a DFS that starts from the vertices in `VertexList` order
and follows edges in edge-list order. That matches WL on `{1->2, 1->3, 2->4,
3->4}` and `{1->2, 3->4}`, but gives `{2,1,3}` for `{1->3, 2->3}` and for
`Graph[{1,2,3}, {1->3}]`. **Not reproducible.**

### `FindIndependentEdgeSet` choice

Woxi starts from a greedy matching in edge-list order, enlarges it along
augmenting paths (Edmonds' blossom algorithm) and lists the chosen edges in
edge-list order. The result is always a maximum matching, but when several
exist WL's choice and order have not been verified against `wolframscript`.

### `FindHamiltonianPath` choice

`Graph[{1 <-> 2, 1 <-> 3}]` answers `{3, 1, 2}` while the structurally
identical `Graph[{2 <-> 1, 1 <-> 3}]` gives `{2, 1, 3}`. Woxi does a greedy DFS
from the first vertex. **Not reproducible.**

### Provenance-dependent edge order

Generator graphs (`CycleGraph`, `CompleteGraph`, `StarGraph`, `PetersenGraph`)
and explicitly constructed `Graph[{…},{…}]` objects produce *different* edge
orderings from the same operations (`Subgraph`, `LineGraph`,
`NeighborhoodGraph`). Woxi implements the generator convention. When a
neighborhood or subgraph covers the whole graph, WL emits igraph's BFS
traversal order.

### `GroupCentralizer` generator order

The returned generators are almost the structural centralizer generators, but
the ordering contradicts itself across cases — `S4/(12)(34)` gives rotations
ascending while `S6/(12)(34)(56)` reverses the first pair, and fixed points use
descending adjacent transpositions unlike the 2-cycle classes' star swaps.
It is Schreier–Sims discovery order. **Not reproducible.**

### `VertexCoordinates` annotations

An item-level `VertexCoordinates` read returns the laid-out coordinate, so
Woxi answers from its own `GraphEmbedding` — the values diverge because the
layout differs.

### `"PlanarEmbedding"` coordinates

`GraphLayout -> "PlanarEmbedding"` and `GraphEmbedding[g, "PlanarEmbedding"]`
give a crossing-free straight-line drawing in both, but not the same one. WL
places the vertices on an integer grid (`ImportString["Fxo[g", "Graph6"]`
spans `{0..6} × {0..6}`, a triangle `{0,0}, {6,0}, {0,6}` outside), the shape
of a canonical-ordering grid drawing whose exact variant is not known. Woxi
puts the largest face of a Demoucron–Malgrange–Pertuiset embedding on a
regular polygon and every other vertex at the barycenter of its neighbors
(Tutte), so the points are reals in `[-1, 1]`. A graph that is not
biconnected falls back to the default layout.

### Multi-entry rule lists inside a graph option

WL scrambles the order of a multi-entry rule list inside an option
(`VertexLabels -> {2 -> "b", 1 -> "a"}` for the input `{1 -> "a", 2 -> "b"}`) —
internal hash order. Woxi keeps input order.

### Graph layouts that only approximate Wolfram's

- **Large trees** in the automatic layout: Wolfram draws a 16-vertex tree in
  layers and a 65-vertex tree with springs; the exact cutoff is undocumented.
  Woxi switches to its spring embedding above 32 vertices.
- **Spring-electrical layouts** (the automatic layout of a non-tree graph
  with more than 8 vertices or more than one cycle, or of a tree with more
  than 32 vertices, `"SpringElectricalEmbedding"`,
  `HypercubeGraph`, `GraphPlot` of a general graph): Woxi runs its own
  Fruchterman–Reingold layout turned so the long axis is horizontal. It
  relaxes a sunflower start and a DFS-circle start and retains the lower
  spring-energy result, avoiding the crossed local minimum of the reviewed
  six-vertex graph. Components of 64 or more vertices are laid out
  multilevel instead (coarsened by matchings, the coarsest graph laid out
  as above, then refined level by level), so long meshes and chains come
  out unfolded as in WL; `GraphPlot` of a rule list lays out the
  undirected graph, so an acyclic rule list is spring embedded rather than
  layered. WL's
  coordinates, orientation and choice between symmetry-equivalent vertex
  placements are not reproduced. Small graphs with several cycles now use
  this layout too, including `HypercubeGraph[3]` and the reviewed six-vertex
  `GraphPlot`; they no longer fall back to a circle. `HypercubeGraph[2]` is
  drawn as a diamond (a square standing on a corner), where WL draws an
  axis-aligned square. `GraphPlot3D` also uses
  its own deterministic force layout, scaled like the 2D spring layouts so
  its edges are 1 long on average (the 3D scale itself is not verified
  against wolframscript), and turned onto its principal axes (widest
  spread along x), so a path runs across the picture as in WL's drawings. Its native Wolfram cube orientation
  is independent of `SeedRandom`; both systems use the same default
  `ViewPoint -> {1.3, -2.4, 2}`.
- **Disconnected graphs under a named embedding**: `"RadialEmbedding"`
  (`GraphPlot`'s `"RadialDrawing"`) and the spring embeddings lay out each
  component on its own and stack the padded bounding boxes in left-aligned
  columns, from the origin downward. For the radial embedding the
  coordinates match wolframscript on trees (paths from the end that comes
  first, a single edge from the right, the largest component on top;
  `GraphPlot` reports the same coordinates as `GraphEmbedding`). For the
  spring embeddings they do not: WL bends the paths slightly, starts them
  at either end, orders the components differently (an edge above a
  three-vertex path, a four-vertex path above both) and may put two short
  components side by side below a wide one; Woxi draws straight paths from
  the right, the largest component on top. `"LinearEmbedding"` and
  `"CircularEmbedding"` still put all vertices on one line or circle, where
  WL's `GraphPlot` draws one line or circle per component.
- **Root of a radial embedding with several centers**: a radial drawing is
  scaled so the root mean square of its edge lengths is 1 (verified on
  trees, a triangle and graphs with cycles). Its root is the graph's
  center; when several vertices have the smallest eccentricity Woxi takes
  the first, while WL takes vertex 2 for the cycle
  `{1 -> 2, 2 -> 3, 3 -> 4, 4 -> 1}` (also with a pendant `1 -> 5`) but
  vertex 1 for the triangle. The rule is **not decoded**, so such drawings
  can come out mirrored or rooted elsewhere.
- **`"CircularEmbedding"` order** (default `"OptimalOrder" -> True`): the
  order does not depend on the order the edges are listed in. Woxi walks
  the graph depth-first from the first vertex, trying the highest-numbered
  neighbor first and following directed edges forwards only; in a tree
  whose walk ends in exactly two dead ends the walk's first run is turned
  round. The same reversal now applies to directed cycles with one chord
  and two DFS dead ends: directed cycles with a chord from
  vertex 1 to vertex 3 match for sizes 4 through 7, including the reviewed
  string-label graph. Across 1,000 random directed graphs, the structural
  cycle-plus-chord correction improves exact matches from 701 to 708
  without regressing any previously matching example. Extending the rule
  to all strongly connected graphs or mixed graphs regresses many other
  examples and is intentionally avoided. The earlier DFS algorithm was checked against 320
  random small graphs: every tree, about half
  the other undirected graphs and three quarters of the directed ones
  match exactly. The rest are wolframscript's own heuristic, not decoded:
  e.g. the mixed `Graph[{1 -> 2, 2 <-> 3, 3 -> 4, 4 <->
  1, 1 -> 3}]` is `{1, 3, 2, 4}` against Woxi's `{1, 4, 3, 2}`.
- **`"LayeredDigraphEmbedding"`** of a non-tree: longest-path layers and
  barycentric ordering; WL's crossing minimization can pick the mirror
  image, and WL draws long edges as splines through the layers. The
  automatic layout of a connected directed acyclic graph with several
  undirected cycles (a Hasse diagram) is layered the same way, with the
  layers one unit apart. Within a layer Woxi places the vertices at least
  one unit apart near the median of their neighbors and snaps them to the
  unit grid of the widest layer (halves to the right), so the drawing is
  balanced like WL's; WL's exact coordinate assignment is not decoded, so
  a symmetric drawing (a diamond) can come out half a unit off center.
  An edge listed in both directions is layered as one edge from the
  vertex listed first, so a symmetric digraph layers from its first
  vertex; WL's own cycle breaking for such pairs is not decoded (a stored
  picture of an 18-vertex cubic graph has six layers like Woxi's, but
  with two vertices one layer lower).
- **Pictures in fixed `ItemSize` columns inside a `Pane`**: a picture with
  its own width widens its column, but only as far as the enclosing pane
  leaves room; the room is shared in proportion to how much each picture
  overhangs. Read off one stored picture (eight 55-point pictures with
  5-point padding in 3-em columns of a 400-point pane); WL's exact
  column widths in that case are not decoded.
- **Complete graphs with doubled edges** (every pair of vertices adjacent
  and some pair joined more than once, e.g. a complete digraph listing
  both directions) are laid out as a regular polygon in
  `"CircularEmbedding"` order, read off stored notebook pictures for 3 and
  7 vertices; other vertex counts are assumed to follow, not verified.
- **`GraphPlot[…, VertexRenderingFunction :> f]`** (delayed rule): the
  setting is dropped and the default vertices are drawn, as stored
  notebook pictures show; only `VertexRenderingFunction -> f` is applied.
  Whether the other legacy rendering options behave the same when delayed
  is not verified.
- **`GraphPlot[…, VertexLabeling -> True, VertexRenderingFunction -> f]`**:
  the name labels are set up and to the right of each vertex next to what
  `f` draws, as stored notebook pictures show. That the labels stay with
  `VertexRenderingFunction -> None` is taken over from `GraphPlot3D`
  (verified there), not verified for `GraphPlot`. The exact color WL gives
  a `Text` that `f` draws without a color of its own is not verified.
- **`GraphPlot` `PlotStyle`**: Woxi applies `PlotStyle -> s` to the edges
  only (unless `EdgeStyle` is given); how WL combines it with the default
  vertex style is not verified.
- **`"GridEmbedding"` of a disconnected graph**: Woxi now lays out each
  component on its own unit lattice, pads its bounding rectangle by one
  eighth of the mean sum of coordinate spans plus `0.00001`, and packs
  the rectangles in columns with evenly distributed spare height. This
  matches the reviewed 12-vertex graph and additional mixed-size component
  examples. More general rectangle packing can still differ: six isolated
  vertices form a 2-by-3 arrangement in Wolfram rather than Woxi's strip.
  Disconnected **`"BipartiteEmbedding"`** still lays out the whole graph
  rather than packing each component separately.
- **`"SpiralEmbedding"` scale**: the spiral is WL's (Rakhmanov–Saff–Zhou),
  the sphere radius only approximates WL's (`0.42 Sqrt[n]`).
- **`Tree[…]` layout** uses a tidy tree; WL spreads leaves differently.
- **Automatic vertex-label placement**: with an explicit
  `GraphLayout -> "CircularEmbedding"` or `"StarEmbedding"`, an outer
  `"Name"` label sits outside the circle on its vertex's spoke, as in WL;
  otherwise it is above-right,
  which is what WL does for its default layouts too.
- **Graph arrowheads**: `Arrowheads[Medium]` (12 pt), or 2.5 vertex radii
  for a graph of more than 20 vertices or with small vertices. The
  switch-over is read off a handful of graphs (cycles of 20 and 21
  vertices, a path of 11); it is not exactly WL's rule.
- **`CommunityGraphPlot`** draws WL's look (gray closed-spline rings round
  each community, WL's community colors) but its own layout: each
  community is laid out as its own graph and the communities as the
  vertices of the graph of communities, turned so linked vertices face
  each other. WL bends the chain of three triangles of the comparison test
  into a V where Woxi draws a straight row.
- **`FindGraphCommunities`** maximizes modularity the Louvain way; it gets
  stuck in a worse local optimum than WL on some graphs (the Petersen
  graph: five pairs where WL finds two communities of five).
- **`EdgeShapeFunction` named arrow shapes**: `"Arrow"`, `"FilledArrow"`,
  `"UnfilledArrow"`, `"ShortFilledArrow"`, `"ShortUnfilledArrow"` draw
  WL's head graphics; `"CurvedArc"` is WL's quadratic Bézier. A curved
  edge is cut where it leaves the vertex along the line to its control
  point; WL cuts it where the curve crosses the vertex's disk.
- **`MultiedgeStyle -> d`**: Woxi bends each of two parallel edges out by
  about `d / 2` of their length (a quadratic Bézier with control points
  `2 d` lengths apart), read off a Demonstration snapshot of
  `MultiedgeStyle -> 0.3`; WL's exact curve has not been measured, nor how
  it fans out three or more parallel edges. `Automatic` keeps Woxi's own
  smaller spread, squeezed for a large bundle (a multigraph from an integer
  adjacency matrix) so its outermost curves bulge out at most about 0.15
  of the edge length; a Demonstration snapshot shows WL keeping such a
  bundle within a similar lens, but its exact width is unmeasured.
- **Vertex labels at the edge of a `GraphPlot`**: WL pads the plot so a
  vertex label right of the rightmost vertex stays inside the image; Woxi
  sizes the plot range from the vertices alone, so a long label there is
  cut off at the image border.
- **`"PackingLayout"` placement**: the methods (`"ClosestPacking"`,
  `"ClosestPackingCenter"`, `"Layered"`, `"LayeredLeft"`, `"LayeredTop"`,
  `"NestedGrid"`) arrange the components largest first in rows, columns,
  a grid or a greedy closest packing. A Demonstration snapshot confirms
  `"Layered"` (rows from the top left, largest first); the exact spacing
  and the other methods' placements have not been measured against
  wolframscript.
- **A tree with a self-loop whose edges all lead to one sink**: WL hangs it
  from the sink, the sink at the bottom and the sources on top (seen in a
  Demonstration snapshot of such a forest); Woxi draws it as an unrooted tree from its center, the center
  on top. WL also points a self-loop away from its vertex's neighbors;
  Woxi points it away from the middle of the whole drawing.


## Knot data

### `KnotData` knows the knot table, not the curated geometry

Woxi names every knot of the Rolfsen table (`KnotData[All]`, up to ten
crossings) and answers what follows from the name alone — `CrossingNumber`,
`AlexanderBriggsList`/`AlexanderBriggsNotation`, `StandardName`, `Name`. A
`SpaceCurve` (and the `ImageData` tube swept around it) exists only for the
trefoil and the torus knots, from their textbook parametrizations; the
trefoil's is the one wolframscript uses too. wolframscript's curves for the
other knots are `InterpolatingFunction`s built from its curated data, which
Woxi does not bundle — so a table torus knot such as `SolomonSeal` (5_1) gets
the torus-knot formula instead of wolframscript's interpolated curve:

```sh
wolframscript -code 'KnotData["SolomonSeal", "SpaceCurve"][1.]'  # {2.16047, -1.44119, -0.497685}
woxi eval 'KnotData["SolomonSeal", "SpaceCurve"][1.]'            # {-0.950339, 2.07653, -0.958924}
```

Pretzel knots `{"PretzelKnot", {p1, p2, …}}` have no textbook curve, so
Woxi builds its own: columns of half twists joined by arcs, which shares the
pretzel's shape but none of wolframscript's coordinates. Every other table
knot is drawn from the closure of its braid (strands laid around a ring), so
`"Image"`, `"ImageData"` and `"KnotDiagram"` exist for them too, again with
Woxi's own geometry. `"KnotDiagram"` projects Woxi's curve onto the plane.

`"BraidWord"` is known for every table knot up to ten crossings: the Knot
Atlas braid representatives with every generator inverted, which reproduces
wolframscript's words for 3_1, 4_1 and 5_2; the other knots' words are not
verified against wolframscript and may differ from its curated ones (by a
mirror image or an equivalent braid). Torus knots get `(s_1 … s_(p-1))^q`.
`"BraidImage"`, `"BraidDiagram"` and `"BraidDiagramData"` are drawn by Woxi
from the word rather than taken from curated data: `"BraidImage"` keeps each
strand's tube faces (quadrilateral `Polygon`s with `VertexNormals`) in a
`GraphicsGroup` of its own, running down from z = 0, and
`"BraidDiagramData"` has one `Line` per strand.

`KnotData["Properties"]` lists only the properties above (wolframscript has
68), and `KnotData[name]` draws Woxi's own tube mesh — a `GraphicsGroup`
holding the list of its faces in order along the knot — rather than
wolframscript's pre-built one.

## Chemistry data

### `IsotopeData`: NUBASE2020 chart with NIST masses and abundances

`IsotopeData` lists the 3557 ground states of the NUBASE2020 evaluation
(`crates/woxi-data/resources/isotope_data.tsv.gz`), WL lists 3558. Half-lives, decay modes,
branching ratios and daughters are NUBASE2020's, which can differ from WL's
curated values in the last digits and in modes NUBASE marks as uncertain
(`?` becomes `Missing["Unknown"]` in `"BranchingRatios"`). Atomic masses are
NIST's where NIST lists the isotope and computed from NUBASE's mass excess
otherwise; values are machine reals rather than WL's precision-tagged
numbers.

`ElementData[…, "StableIsotopes"]` draws from the same table and applies the
same coarser cut: an isotope counts as "stable" when NIST reports a measured
natural abundance for it, not by true nuclear-decay stability. Long-lived
primordial radionuclides that still occur naturally (potassium-40,
rubidium-87, thorium-232, the natural uranium isotopes, …) are included,
matching how these elements are conventionally described in chemistry
references, but diverging from a strict "does it decay" reading.

`IsotopeData[…, "BindingEnergy"]` is not looked up — it is computed from
NIST's atomic mass for the isotope via the standard mass-excess formula
`BE = (Z·m(¹H) + N·m(n) − M(A,Z))·c²`, using CODATA 2018 constants for the
neutron mass and the u→MeV conversion factor, then divided by the mass
number (wolframscript reports the binding energy *per nucleon*). This
reproduces textbook values (carbon-12's 92.16 MeV total, 7.68 MeV per
nucleon) but agrees with wolframscript's own tabulated value only to about
seven significant figures — `7.6801447` against WL's `7.6801446` for
carbon-12.

`IsotopeData[…, "AtomicMass"]` and `…, "IsotopeAbundance"` carry the same
units as wolframscript (`"AtomicMassUnit"`, `"Percent"`) but as machine
reals. WL tags its own values with the precision its measurement uncertainty
justifies, which is not reconstructible from NIST's published digits:

    Quantity[12.`9., "AtomicMassUnit"]
    Quantity[98.9399999999999946176`3.2172206556445184, "Percent"]

The abundances themselves are NIST's, which are not always Wolfram's: NIST
puts carbon-12 at 98.93 %, WL at 98.94 % (the difference between the
tabulated representative composition and the best-measurement range it sits
in).

`IsotopeData[…, "DecayEnergies"]` is not looked up either — each mode's
Q-value is computed from the atomic masses of parent, daughter and emitted
particles (`Q = (M(parent) − M(daughter) − ΣM(emitted))·c²`, minus two
electron masses for a positron emission) and rounded to the eV. Fissions and
the β-delayed multi-step modes have no single Q-value and give
`Missing["NotAvailable"]`; WL's curated values may list some of them.
`"DecayModeSymbols"` spells NUBASE's decay codes with Greek letters (`α`,
`β-`, `β+`, `2β-`, `β-n`, …) and keeps a cluster as NUBASE writes it
(`14C`), which may differ from WL's symbols in typography.

A daughter that NUBASE2020 itself does not list is `Missing["NotAvailable"]`
in `"DaughterNuclides"`: uranium-217's uncertain `β-` branch (`B- ?`) leads
to neptunium-217, which is not in the chart. WL's curated chart may list
other modes for such exotic nuclides, so a decay chain started there can
take a different path.

`IsotopeData["Properties"]` lists the `EntityProperty["Isotope", …]` objects
Woxi answers — eighteen, against the roughly sixty of Wolfram's curated
chart (magnetic moments, medical applications, …). Same story as
`ElementData["Properties"]`.

### `ElementData` heats: precision of the tabulated values is unverified

`ElementData[…, "SpecificHeat"]`, `…, "FusionHeat"` and
`…, "VaporizationHeat"` return the values Wolfram's element data tabulates
(J/(kg K) and kJ/mol, `Missing["NotAvailable"]` where none is listed), tagged
with the number of digits as written as their precision
(`Quantity[705.`3., "Joules"/("Kelvins" "Kilograms")]`). This mirrors the
precision rule of the other `ElementData` quantities but has not been checked
against `wolframscript`, whose tags may differ for values with trailing zeros
(`14300.`5.` for hydrogen's specific heat).

## Geometry and regions

### Mesh regions of three-dimensional cells

`CantorMesh[n, 3]` builds the same `MeshRegion[…, {Hexahedron[…]}]` as
wolframscript, but Woxi's mesh functions (`MeshCells`, `Volume`,
`RegionMeasure`, …) read only meshes of points, lines and polygons and leave
one of hexahedra unevaluated.

### `CantorMesh` with a step beyond the machine integers

`CantorMesh[10^20]` fails inside wolframscript's own code (`Nest::intnm`,
then `MeshRegion::bdcoord` about an unevaluated `Nest[…]` of symbols
of its internal mesh constructor context). Woxi reports
`CantorMesh::intnm`, as wolframscript does for `CantorMesh[1.*^300]`, and
leaves the call unevaluated.

### `MeshRegion` keeps its input cells; Wolfram canonicalizes them

Wolfram rewrites a constructed `MeshRegion` (machine-real coordinates,
re-oriented polygons: `Polygon[{{1, 2, 4, 3}, …}]` becomes
`{Polygon[{{3, 4, 2, 1}, …}]}`) and enumerates its 1-cells in its own order.
Woxi keeps the input, so `MeshCells[mr, 1]` and
`PropertyValue[{mr, 1}, MeshCellMeasure]` list the same edges in a different
order. The 2-D mesh renderer also ignores `MeshCellStyle`,
`MeshCellHighlight` and `MeshCellLabel` (cells are drawn in the default
color).

### `FindCurvePath` finds one curve where Wolfram may find several

Woxi orders the points along a single shortest tour, closed or cut at its
longest step. Wolfram splits scattered points into several curves:
`FindCurvePath[RandomSample[Table[{t, t^2}, {t, -1, 1, 0.25}], 9]]` gives
two curves there. A closed polygon and a sampled open curve match.

### Three region measures are missing for heads whose siblings have them

```sh
wolframscript -code 'ToString[{RegionDimension[Tube[{{0,0,0},{0,0,2}}]],
                     Area[Torus[{0,0,0},{1,3}]], SurfaceArea[Torus[{0,0,0},{1,3}]],
                     Volume[Hexahedron[]]}, InputForm]'
# {2, 8*Pi^2, Undefined, 1}
woxi eval '{RegionDimension[Tube[{{0,0,0},{0,0,2}}]], …}'
# each one echoed back unevaluated
```

`Tube` is absent from the intrinsic-dimension table (`Cylinder` and `Cone`
are there). `Torus` has `RegionMeasure` — `RegionMeasure[Torus[{0,0,0},{1,3}]]`
is `8*Pi^2`, correct — but `Area`/`SurfaceArea` do not route a 2-dimensional
region to it the way they do for `Sphere`. `Hexahedron`'s volume is only
computed from the center-and-edge Platonic form, not from the eight-vertex
form its default expands to, which needs a general decomposition rather than
a table entry. Independent of how the region was written: the zero-argument
default forms diverge for the same reason the explicit ones do.

### `TriangleCenter` accepts a triangle embedded in 3D

`TriangleCenter[Triangle[{{0,0,0},{4,0,0},{0,3,0}}], "Circumcenter"]` is
`{2, 3/2, 0}` in Woxi; wolframscript handles only the planar case and leaves
the call unevaluated. Deliberate — the 3D center is well defined.

### `ConvexHullMesh`'s 3D facet order and rotation is qhull's

3D point sets build a real hull (a standard incremental "beneath-beyond"
algorithm, not qhull) whose coplanar triangles are merged into the polygons
they tile, as qhull reports them — a cube's sides are six quads. Its facets
are the *same polygons with the same outward orientation* as wolframscript's;
what is not replicated is qhull's own bookkeeping:

```sh
wolframscript -code 'ToString[ConvexHullMesh[{{0,0,0},{1,0,0},{0,1,0},{0,0,1}}], InputForm]'
# BoundaryMeshRegion[{{0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1}},
#   {Polygon[{{3, 2, 1}, {2, 4, 1}, {4, 3, 1}, {3, 4, 2}}]},
#   Method -> {"SeparateBoundaries" -> False}, WorkingPrecision -> Infinity]
woxi eval 'ToString[ConvexHullMesh[{{0,0,0},{1,0,0},{0,1,0},{0,0,1}}], InputForm]'
# BoundaryMeshRegion[{{0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1}},
#   {Polygon[{{1, 3, 2}, {1, 2, 4}, {1, 4, 3}, {2, 3, 4}}]},
#   Method -> {"SeparateBoundaries" -> False}, WorkingPrecision -> Infinity]
```

Each face above is a cyclic rotation of the matching wolframscript face
(`{1,3,2}` rotates to `{3,2,1}`, `{1,2,4}` to `{2,4,1}`, and so on) — the same
triangle, the same winding, just listed starting at a different vertex. The
facet order and each facet's starting vertex follow no sort that explains the
samples below. Compare hulls with each face rotated to start at its lowest
vertex (which keeps the winding) and the list sorted:
`Sort[RotateLeft[#, First[Ordering[#, 1]] - 1] & /@ MeshCells[m, 2][[All, 1]]]`.

Reference outputs (all carry `Method -> {"SeparateBoundaries" -> False},
WorkingPrecision -> Infinity`):

| points | faces |
| --- | --- |
| `{{0,0,0},{1,0,0},{0,1,0},{0,0,1}}` | `{{3,2,1},{2,4,1},{4,3,1},{3,4,2}}` |
| the same plus `{1,1,1}` | `{{3,2,1},{2,4,1},{4,3,1},{3,5,2},{5,4,2},{4,5,3}}` |
| the eight unit-cube corners | `{{3,2,1,4},{1,2,6,5},{4,1,5,8},{2,3,7,6},{3,4,8,7},{5,6,7,8}}` |

### Mesh regions: constructor normalization, messages and `MeshCellMarker`

`ConvexHullMesh` normalizes its `MeshCellStyle`/`MeshCellHighlight`/
`MeshCellShapeFunction`/`MeshCellLabel` options into per-cell `Properties`
the way wolframscript does, but three related normalizations are open:

- The `MeshRegion[…]`/`BoundaryMeshRegion[…]` constructors themselves are
  echoed as given. wolframscript converts the coordinates to machine reals,
  splits a `Line[{1, 2, 3, 4, 1}]` boundary into its segments, wraps the cells
  in a list and normalizes the options into `Properties`:

  ```sh
  wolframscript -code 'ToString[BoundaryMeshRegion[{{0,0},{2,0},{2,2},{0,2}}, Line[{1,2,3,4,1}]], InputForm]'
  # BoundaryMeshRegion[{{0., 0.}, {2., 0.}, {2., 2.}, {0., 2.}},
  #   {Line[{{1, 2}, {2, 3}, {3, 4}, {4, 1}}]}, Method -> {"SeparateBoundaries" -> False}]
  woxi eval 'ToString[BoundaryMeshRegion[{{0,0},{2,0},{2,2},{0,2}}, Line[{1,2,3,4,1}]], InputForm]'
  # BoundaryMeshRegion[{{0, 0}, {2, 0}, {2, 2}, {0, 2}}, Line[{1, 2, 3, 4, 1}]]
  ```

- `MeshCellMarker -> {{0, 1} -> 3}` normalizes to
  `{0, {1}} -> MeshCellMarker -> {3}, {0, Default} -> MeshCellMarker -> 0` and
  sits between `MeshCellStyle` and `MeshCellHighlight`; Woxi keeps it as an
  ordinary trailing option.
- A mesh region in a message is summarized as `BoundaryMeshRegion[<2>, <2>]`
  (`Part::partd` on one, say); Woxi prints the whole object.

### Mesh cell order is qhull's

Which vertex a triangle starts at, and the order of the cells, follow qhull —
`{{1,2,3},{3,2,4}}` against Woxi's `{{1,2,3},{2,4,3}}`, the same two triangles
with the same orientation. Compare with `Sort[Sort /@ MeshCells[m, 2][[All,1]]]`.

Wolfram is also inconsistent with itself here:
`Perimeter[DelaunayMesh[…]]` of an exact square is `8.` while Woxi gives the
exact 8. `RegionMeasure[Polygon, spec]` in WL is a machine-precision quadrature
value (`3.366666189468263` for the exact `101/30`) while its
`MomentOfInertia[Polygon]` is exact — so Woxi leaves polygon `RegionMoment`
unevaluated on purpose.

### Symbolic region membership

`RegionMember` with a symbolic point is unevaluated for `HalfSpace`,
`StadiumShape` and others. WL emits a `Reduce`-normalized condition
`Element[x | y, Reals] && <inequality>` with non-trivial canonicalization:
rational bounds cleared to integers, division by the coefficient gcd,
negative-coefficient terms moved across, and an all-negative normal flipped to
a `>= 0` shape. Reproducing it is a mini-`Reduce`.

### Region scope gaps

- `RegionDisjoint` leaves ellipse `Disk[c, {a, b}]` (a quartic distance
  problem), `ImplicitRegion`, `Annulus` and `Line` unevaluated.
- `RegionMoment` for an ellipse `Disk` is open, as is `MomentOfInertia` beyond
  what is implemented.
- Simplices in a **higher embedding dimension** than their intrinsic dimension
  (a triangle given as three points in 3-space) need the Gram determinant and
  are unevaluated. The no-argument regular `Tetrahedron[]`/`Simplex[n]`
  defaults are only partly handled.
- `RegionBounds` and `RegionMember` for `Annulus` are unimplemented.
- `SphericalShell` and `CapsuleShape` `SurfaceArea` with **symbolic** radii is
  left unevaluated, because wolframscript itself hangs on it.
- `RegionMeasure[ImplicitRegion[…]]` is hard in general.

### `PolyhedronData` form divergences

Two entries in the hand-written `Dodecahedron` record print differently:
`Sqrt[5/8 + (11*Sqrt[5])/40]` against WL's `Sqrt[5/8 + 11/(8*Sqrt[5])]`, and a
`Sqrt[…]` where WL gives `Root[1 - 20*#1^2 + 80*#1^4 &, 3, 0]`. Re-evaluating
the first flips it to Wolfram's, so `===` against the stored value can be False
for the *same* value depending on how many evaluation passes each side saw.

### `Molecule` residues

`[13C]`-style isotope atoms get a WL `UnpairedElectronCount` property Woxi
omits, and the no-carbon Hill ordering diverges — WL writes ammonium as `NH4`
(N before H) where Woxi keeps strict alphabetical order.

### `MoleculePlot` options and `MoleculePlot3D`

`MoleculePlot` honors `ImageSize`, `PlotTheme -> "AllAtom"` (every hydrogen
drawn), `PlotTheme -> "Monochrome"` (labels in the bond color) and
`AtomLabels` rules whose value is `"AtomIndex"`; the index is drawn as a
small number beside the atom, while WL's exact placement and styling are
unverified. `AtomLabels -> None` keeps the heteroatom symbols, and other
themes (`"Aromatic"`, …) and frame options such as `ImagePadding` are
accepted but change nothing. `MoleculePlot3D` builds its own ball-and-stick
`Graphics3D` (CPK colors, covalent-radius bond lengths, a deterministic
force-field conformer) instead of WL's conformer and primitive tree.

### `SpherePoints` and `ShiftRegisterSequence`

`SpherePoints[n]` returns specific polyhedral configurations for small n, but
the machine values leak WL's construction pipeline (`SpherePoints[4]` starts
`0.9999999999999999`), and large n switch to an undocumented regularized
spiral. `ShiftRegisterSequence`'s explicit-taps form contradicts its own
default-form model: `{4, {3,4}}`, `{5, {2,5}}` and `{5, {3,5}}` all return
`{0}` even though those polynomials are primitive, yet the n=4 *default*
satisfies exactly the `{3,4}` recurrence. **Not reproducible.**

### `IsolatingInterval`

No decodable convention: `Sqrt[2]` → `{45/32, 91/64}` (width 2^-6), `Sqrt[3]` →
width 2^-5, but `2^(1/3)` and `Root[#^5-#-1&,1]` → `{0, 2}` (unrefined), and
`Sqrt[2]+Sqrt[3]` → `{1, 4}` (width 3, not from bisection at all). The
refinement depth comes from WL's internal interval-arithmetic convergence loop.
**Not reproducible.**

### `JuliaSetIterationCount`

Escaping orbits fit `R = 2 + |c|²` over four probes, and an undecided orbit
gives cap+1. But **bounded** orbits return small counts via an attractor/cycle
detection with internal tolerances — `[0, 1/2]` → 3, `[0, 0.9]` → 5,
`[0, 0.31]` → 2, yet the parabolic `[0.25, 0.1]` → 1001. A fixed inner
threshold needs ε ∈ (0.0343, 0.0625]; successive-difference and
Brent-checkpoint models both fail. `MandelbrotSetIterationCount` was decodable
and is implemented. **Not reproducible.**

### `FindClusters` without an explicit cluster count

`FindClusters[{1,2,10,11,20,21}]` gives `{{1,2,10,11},{20,21}}` in Woxi and
`{{1,2},{20,21},{10,11}}` in WL — a different k *and* a non-sorted emission
order, both from an internal silhouette/gap heuristic. The explicit-k and
`DistanceFunction` forms are correct. **Not reproducible.**

### `Classify` probabilities and `ClassifierFunction` display

Woxi trains its own small, deterministic models for each `Method` (for
example a 16-unit tanh network, a 50-tree forest, an RBF SVM with Platt
scaling), while WL tunes hyperparameters and uses randomized training. On
well-separated data the decided classes agree, but `"Probabilities"`, the
exact decision boundary, measures computed from them, and the `Automatic`
method choice (Woxi always picks `"LogisticRegression"`) generally differ.
A `ClassifierFunction` also prints as its stored association rather than
WL's summary box. **Not reproducible.**

### `FindPeaks` with a non-zero smoothing scale

`FindPeaks[list, σ]` is *not* `FindPeaks[GaussianFilter[list, σ]]`: at σ=2.2 the
blurred list still has two peaks but `FindPeaks` reports one, and no blur radius
reconciles the counts across σ. It is a scale-space tracking pass. A bare
sharpness inherits σ as its scale and is not the plain second difference of the
blurred data either. Woxi leaves any non-zero scale unevaluated.

### Astronomy residues

`SunPosition`, `MoonPosition` and `SiderealTime` now agree closely, but:

- The Sun's near-meridian azimuth differs by ~20″, because Meeus's short solar
  series is only good to 0.01°.
- `Sunrise`/`Sunset` stay 13–30 s away: the half-day length implies
  wolframscript uses an effective horizon altitude near −0.885°, not the
  standard −50′ that Meeus documents. The offset is systematic across latitudes
  and seasons but has no physical derivation. **Do not tune the constant to
  fit it.**
- `SiderealTime` is 0.28 s off (a different nutation/precession model).

### `AstronomicalData` stars come from public catalogs (unverified)

Star names, positions and magnitudes are built from Hipparcos, the Yale Bright
Star Catalogue and the IAU star-name list (`scripts/gen_star_data.py`), not
from Wolfram's curated star data, and were not diffed against wolframscript:

- Names known only to the IAU list (`"Tabit"`, `"Schedar"`, `"Copernicus"`,
  `"Pipirima"`) stay unevaluated in wolframscript, which names those stars by
  their Bayer designation (`π 3 Orionis`).
- The right ascension of Polaris differs in its last digits.
- `AstronomicalData["NakedEyeStar"]` lists the Hipparcos stars brighter than
  V = 6.5, brightest first. Wolfram's list may have a different cutoff and
  order, and an unnamed star is called `"HIPn"` here.
- Traditional names that differ from the IAU spelling (`"Shedir"`, `"Alrai"`,
  `"Navi"`, …) map to the stars that Demonstration-era code assumes.
  `"Navi"` resolves to ε Cassiopeiae, as the W of Cassiopeia needs.


## Import, export, units and system

### Offset temperatures: a subtracted multiple, and longer differences

wolframscript parses `a - 2 b` as `Plus[a, Times[-1, 2, b]]`, so
`Quantity[60, "DegreesCelsius"] - 2 Quantity[15, "DegreesCelsius"]` subtracts
`-Quantity[30, "DegreesCelsius"]` and is `Quantity[30,
"DegreesCelsiusDifference"]`. Woxi evaluates `2 Quantity[15,
"DegreesCelsius"]` first, which is the absolute temperature in kelvins, and
gives `Quantity[-5163/10, "DegreesCelsius"]`. (Joining the sign to the product
before evaluating it changed the numeric `Solve` branch a Demonstration test
picks, so it is not done.) `(-2) Quantity[…]` works. wolframscript also has
irregular rules for three or more temperatures with a subtraction
(`Quantity[60, "DegreesCelsius"] + Quantity[60, "DegreesCelsius"] -
Quantity[1, "DegreesCelsius"]` is `-Quantity[-6653/10, "DegreesCelsius"]`);
Woxi leaves such a sum unevaluated.

### Character encodings: lone surrogates, and strict JSON imports

`ToCharacterCode`, `FromCharacterCode`, `ByteArrayToString`,
`StringToByteArray`, `ExportString` and `ImportString` were fuzzed against
wolframscript on 2026-11-12 (every byte of every 8-bit encoding, and 500
random string calls; all agree). What still differs:

- A UTF-8 sequence that decodes to a surrogate (`{237, 160, 128}`) gives
  the character 55296 in wolframscript; a Rust string cannot hold a lone
  surrogate, so Woxi gives U+FFFD.
- `ImportString[…, "JSON"]` decodes UTF-8 leniently in Woxi; wolframscript
  rejects a string holding a character above 255 (`General::
  jsonoutofrangeunicode`) or an invalid byte sequence and fails.

### `Read` / `ReadList` messages about text with `\r`, tabs or stray commas

Stream reads were fuzzed against wolframscript on 2026-11-12 (1,050 random
texts and read sequences over `StringToStream`, `OpenRead` and file names;
all values and positions agree). Two kinds of message still differ:

- A `Read::readt` / `ReadList::readt` message whose text contains a
  carriage return or a tab: wolframscript lays the string out as a 2D box
  in which `\r` breaks the line too, so its layout differs from Woxi's,
  which only breaks at `\n`.
- `ReadList` of a file whose text has a comma with nothing beside it
  (`c1{1,`) also prints wolframscript's parser warning `Syntax::com:
  Warning: comma encountered with no adjacent expression. …  (line 1 of
  "file")` before the `readt` message; Woxi prints only the `readt`.

### A plain read after a pattern read still sees the rest of the stream

`ReadString[stream, patt]` returns the text before the first match of `patt`
and consumes the match. wolframscript implements that by pulling a
10 000-character chunk into a buffer: later *pattern* reads consume from the
buffer and continue correctly, but a later plain `ReadString[stream]` reads
from the underlying file position instead, which the chunk already moved
past. On anything under 10 000 characters that means the rest of the stream
is simply lost:

```sh
wolframscript -code 's = StringToStream["aaa%HEAD%rest"]; {ReadString[s, ___ ~~ "%HEAD%"], ReadString[s]}'
# {, EndOfFile}
woxi eval 's = StringToStream["aaa%HEAD%rest"]; {ReadString[s, ___ ~~ "%HEAD%"], ReadString[s]}'
# {, rest}
```

`StreamPosition` shows the same thing from the other side: after a pattern
read wolframscript reports the chunk's file offset (10000, or the file size
for a shorter file) where Woxi reports the logical position just past the
match. Every value a pattern read *returns* agrees, including a whole
sequence of them — WLJS Notebook's `.wln` reader is four pattern reads on one
stream and gives identical text on both. Only mixing a pattern read with a
plain read on the same stream diverges, which is why Woxi keeps the
self-consistent behavior rather than emulating the buffer.

### `ExampleData` content is generated by design

Woxi serves Wolfram's whole `ExampleData` catalog — all 19 collections and
their entries, the same property names, the same head and shape of every value
and the same metadata (image sizes, channels and types, sample rates and
lengths, vertex and face counts, matrix dimensions and nonzero counts, table
dimensions, column names and types, graph sizes and direction, …) — but none of
Wolfram's data. Every value is generated, deterministically, from the entry
name: photographs are crude drawings with the original's histogram statistics,
3D scans are rough models with exactly the original's vertex and face counts,
recordings are synthesized, books are generated text with the original's word,
line and paragraph counts, tables are drawn column by column from the original's
ranges, spreads, category frequencies and correlations. Descriptions and
sources are Woxi's own text. The structure is recorded from wolframscript by
`scripts/example_data_meta.wls` into `crates/woxi-data/resources/example_data_meta.tsv.gz`.

```sh
wolframscript -code 'ImageDimensions[ExampleData[{"TestImage", "Mandrill"}]]'  # {512, 512}
woxi eval 'ImageDimensions[ExampleData[{"TestImage", "Mandrill"}]]'            # {512, 512}
wolframscript -code 'ExampleData[{"TestImage", "Mandrill"}]'                   # the photograph
woxi eval 'ExampleData[{"TestImage", "Mandrill"}]'                             # a drawn mandrill
```

So: test metadata (`ImageDimensions`, `Length`, `VertexCount`, `Dimensions`,
`Head`, …), never content. The exceptions are five classic networks that are
real, assembled from their publications (`ZacharyKarateClub`,
`DolphinSocialNetwork`, `LesMiserables`, `USPoliticsBooks`, `WordAdjacencies`);
their vertex names follow the publication (`"MlleBaptistine"`) rather than
Wolfram's spelling (`"Mlle Baptistine"`).

Known structural gaps:

- `"Matrix"` entries with more than 4 000 000 stored entries (92 of the
  2338, up to 99 million) stay unevaluated: Woxi holds sparse arrays as
  ordinary expressions. Their metadata properties are served.
- `"TestImage3D"` volumes are `Image3D[{slice, …}]` stacks of packed slices
  rather than `Image3D[NumericArray[…], "Byte", …]`, and `"TimeSeries"` /
  `"EventSeries"` values are Woxi's normalized `TimeSeries[…]` rather than
  `TemporalData[…]` (see the `TimeSeries` section).
- `Options` of an example image omit Wolfram's `MetaInformation` (file
  comments, creation dates).
- Synthetic test patterns (`"Gray21"`, `"ResolutionChart"`, `"Ruler"`,
  `"TestPattern"`) are drawn, not reproduced pixel for pixel.
- `"FilePath"` names a file Woxi exports on first request under the
  temporary directory, not a paclet file; `"AudioFile"` reads that file.
- `ExampleData["SpatialPointData"]` is `$Failed` in wolframscript (the
  collection needs a server), and is in Woxi too.
- The retired `"TestImage"` entries `"Lena"` and `"TestPattern"` (no longer
  listed, still served with `ExampleData::obsolete`) were added to the table
  by hand from the USC-SIPI originals they came from (4.2.04, 512 × 512 RGB;
  testpat.1k, 1024 × 1024 gray; both sizes and color types confirmed
  against wolframscript). Their histogram statistics are estimates, not
  recorded from wolframscript.

### `ShortTimeFourier` partitions differently

Woxi's default partition offset is half the window; wolframscript's is 1, so
the same signal yields 3 frames against its 8. The property names differ too:
Woxi answers `"WindowSize"`, `"Offset"` and `"NumberOfFrames"` where
wolframscript's `ShortTimeFourierData` has `"PartitionSize"`,
`"PartitionOffset"`, `"SmoothingWindow"`, `"PartitionPadding"`,
`"FourierParameters"`, `"SampleRate"` and `"DataType"`.

### `UnitSimplify` is unimplemented

Two parts. The clean one: a compound dimension matching a named SI derived unit
becomes that unit (`N*m` → Joules, `kg*m/s^2` → Newtons, `J/s` → Watts), while
metric units and no-named-unit compounds stay (`1/s` stays `1/s`, not Hertz).
The **rabbit hole**: a single imperial unit converts to a magnitude-dependent
metric unit — Feet → `762/25` Centimeters, Miles → `25146/15625` Kilometers —
and the metric-prefix choice (cm vs m vs km) is WL-specific and unpredictable.
Implementing only the clean part would still diverge on the common cases.

### Temperature arithmetic is not affine

| expression | wolframscript | Woxi |
| --- | --- | --- |
| `Quantity[5,"Celsius"] + Quantity[3,"Celsius"]` | `Quantity[5543/10, Kelvins]` | `Quantity[8, DegreesCelsius]` |
| `Quantity[10,"Celsius"] - Quantity[3,"Celsius"]` | `Quantity[7, DegreesCelsiusDifference]` | `Quantity[7, DegreesCelsius]` |
| `Quantity[5,"Celsius"] + Quantity[3,"Kelvins"]` | `Quantity[8, DegreesCelsius]` | a `compat` error |
| `2 Quantity[5,"Celsius"]` | `Quantity[5563/10, Kelvins]` | `Quantity[10, DegreesCelsius]` |

Needs a full absolute-versus-difference temperature model with the
`DegreesCelsiusDifference` / `DegreesFahrenheitDifference` units.

### `MixedRadixQuantity` is unimplemented

Needs `MixedMagnitude` and `MixedUnit` first.

### WXF serialization bails

`BinarySerialize` deliberately leaves these unevaluated rather than write bytes
that would differ: a `Plus`/`Times` containing a numeric-complex term (WL sorts
`Complex` first in sums and folds numeric factors into it in products),
`Pattern`/`Function`/`Slot` expression kinds, `BigFloat`, and multi-operator
comparison chains. The deserializer treats the `NumericArray` token as corrupt,
since Woxi has no such object. `BinarySerialize[Range[3]]` is **packed** in WL —
only literal lists are comparable.

### CSV `ColumnTypes`

wolframscript types the last column of a labeled table as `"String"` when the
text does not end in a newline, contradicting its own import of the same field
as an integer. It also changes its CSV behavior mid-session once any `"Table"`
import has run — `HeaderLines` is ignored in a cold kernel and honored after,
and booleans are coerced in a cold kernel and left as strings after. Woxi
implements the cold-kernel behavior and stays newline-agnostic.
**Not reproducible.**

Its `ColumnTypes` **values** are self-contradictory in the labeled two-column
case as well: `"a,b\n1,2"` types the last column as String although it holds
numbers, while `"a,b,c\n1,2,3"` types all three `Integer64`.

### `Import` of a URL whose body is an HTML error page

`Import` reads a URL's body whatever the HTTP status, and wolframscript
then imports it by its content: a 404 page behind an image URL comes back
as the page's plain text. Woxi saves the body under the URL's extension and
imports that file, so the page fails to decode as an image and gives
`$Failed`; Woxi has no `"HTML"` importer to read it with:

```sh
# Import["http://www.spore.com/static/image/500/291/274/500291274701_lrg.png"]
#   WL "Not Found  \nThe requested URL was not found on this server."
#   Woxi $Failed
```

### `Import` element lists

WL's element list for CSV names `EventSeries` and `TimeSeries`, which Woxi does
not implement.

### Named characters and Unicode drift

wolframscript's Unicode database is older than Rust's. A sweep of
`CharacterNormalize` over the BMP and SMP found **zero** cases where
wolframscript normalizes and Woxi disagrees — every difference is the reverse,
Woxi normalizing a character wolframscript does not know yet (Latin Extended-D
additions, Vithkuqi, Latin Extended-F, Todhri, `㋿`). Woxi's output is the
standards-correct one. Never write a conformance test on a code point added
after Unicode ~13.

Note also that wolframscript stores most named characters at **private-use**
code points (`\[Rule]` is U+F522, `\[WarningSign]` U+F725), and mangles
non-ASCII input in both `-code` and `-file` — several apparent divergences in
this area are artifacts of that.

### `SeedRandom` streams differ

Wolfram uses a proprietary generator, Woxi uses ChaCha8; no seed produces the
same sequence. Verify determinism and distribution instead.
`SeedRandom[n, Method -> m]` likewise draws from ChaCha8: each non-default
method (`"Congruential"`, `"Rule30CA"`, `"MersenneTwister"`, …) gets its own
reproducible stream (a key derived from the method is mixed into the seed),
but none of them reproduces the named algorithm's numbers or statistical
quirks. **Not reproducible.**
The quasi-random methods `{"MKL", Method -> {"Sobol" | "Niederreiter",
"Dimension" -> d}}` are the exception: they draw the actual low-discrepancy
sequences (Bratley–Fox direction numbers, base-2 Niederreiter matrices,
Gray-code order). Not yet checked against wolframscript: whether Intel MKL's
streams start at the origin as Woxi's do (or skip it), use the same free
choices in the Niederreiter matrices beyond dimension 2, and ignore the seed.

### Performance

Woxi's list operations are bound by expression-allocation throughput, not by
algorithmic complexity: `Expr::List` holds an owned vector with no structural
sharing, so building a large result deep-copies its elements.
`Tuples[{Range[4900], Range[70]}]` (343k pairs) takes ~1.5 s in release —
roughly 100× slower than wolframscript, which shares structure. A real fix
needs `Rc`/`Arc`-backed lists or a different allocator.

A `Table` of many `FindRoot` calls is slow the same way, for a different
reason: each Newton iteration re-substitutes the numeric guess into the whole
symbolic expression tree and walks it again with the general evaluator, and
every one of those recursive sub-evaluations pays `evaluate_expr_to_expr`'s
per-node bookkeeping (recursion-depth tracking, the `stacker` stack-growth
check, the termination latch). wolframscript's kernel instead compiles the
numeric expression once. As part of a scheduled QA routine, Woxi Studio was
tested against a randomly sampled Wolfram Demonstration notebook (a
chemical-engineering phase-equilibrium plot) whose `Manipulate` computed a
100×100 `Table` of `FindRoot` calls once in its `Initialization` to build an
`Interpolation`; this construct-equivalent example (invented constants and
variable names, similar expression nesting depth — not the Demonstration's
own code or data, which is copyrighted) reproduces both the shape and the
cost:

```wolfram
k1 = 3.2; k2 = 47.5; k3 = 6.1; m1 = 2.4; m2 = 33.8; m3 = 4.9; c1 = 1.3; c2 = 0.8;
a = 10^(k1 - k2/(k3 + T));
b = 10^(m1 - m2/(m3 + T));
g = Exp[c1 (c2 ((1 - u)/(c1 u + c2 (1 - u))))^2];
h = Exp[c2 (c1 (u/(c1 u + c2 (1 - u))))^2];
tbl = Table[
   FindRoot[u a g + (1 - u) b h - v == 0, {T, 1, 50}],
   {u, 0.01, 1, 0.01}, {v, 1, 100, 1}];
```

The 10,000 `FindRoot` calls take ~40 s in a release build against
wolframscript's sub-second evaluation — long enough that opening such a
notebook in Woxi Studio, which instantiates a stored `Manipulate`'s widget
(and so runs its `Initialization`) synchronously when the file loads,
freezes the UI for the whole computation. Like the `Tuples` case above, a
real fix is a faster/compiled numeric evaluation path rather than a
targeted change to `FindRoot` itself.

### `woxi eval` exits 0 on an evaluation error

The error goes to stderr but the exit code stays 0, so a shell check like
`woxi eval '…' >/dev/null 2>&1 && echo OK` reports OK even when the expression
failed. (`wolframscript -file` has the same property.)

### `woxi run` does not echo the value an aborted script ended on

`wolframscript -file` prints the terminal value of a script that stopped early
— `$Aborted` for `Abort[]`, `TerminatedEvaluation[RecursionLimit]` for a
recursion past `$RecursionLimit` — even though a script otherwise prints only
what `Print` sends:

```sh
printf 'Print["a"]\nAbort[]\nPrint["b"]\n' > /tmp/ab.wls
wolframscript -file /tmp/ab.wls  # a  + $Aborted
woxi run /tmp/ab.wls             # a
```

Both stop before `Print["b"]`, so only the echo is missing. `woxi eval` and
`wolframscript -code` agree (both print `$Aborted` /
`TerminatedEvaluation[RecursionLimit]`).

### `woxi repl` does not tag the output prompt with the result's form

When a REPL line evaluates to an output-form wrapper, wolframscript moves the
wrapper into the prompt and prints the wrapped expression:

```text
In[1]:= 7//FullForm
Out[1]//FullForm= 7      (* wolframscript *)
Out[1]= FullForm[7]      (* woxi repl     *)
```

Same for `MatrixForm`, `TableForm`, `InputForm` and the other form wrappers.
`woxi eval` is unaffected — script mode prints `FullForm[7]` on both sides.
The REPL gets only the formatted string back from `interpret`, so tagging the
prompt needs the result expression (and a per-wrapper rendering) plumbed
through to `repl.rs`.

### `balanced_ternary` computes a wrong value

`btmultiply["+-0++0+", btsubtract[tobt@-436, "+-++-"]]` gives `+--0` in Woxi
where wolframscript gives `----0+--0++0`. The divergence is inside `btadd`'s
`Fold` over a transposed, padded character matrix combined with a multi-clause
`StringReplace` over alternative patterns — a pattern-matching or accumulator
bug, not the (already fixed) `#0@` self-reference.

### `CountryData` GDP of small territories

```sh
wolframscript -code 'CountryData["Anguilla", {"GDP", 2008}]'
# Quantity[3.5472669296296287*^8, "USDollars"/"Years"]
woxi eval 'CountryData["Anguilla", {"GDP", 2008}]'
# Missing["NotAvailable"]
```

Woxi's yearly statistics come from the World Bank
(`scripts/gen_country_data.py`), which has no GDP series for Anguilla,
the British Virgin Islands, the Cook Islands, Kosovo, Montserrat,
North Korea, Sint Maarten, Taiwan and the West Bank; wolframscript has
figures for them from other sources. (Somalia is the reverse: a World Bank
figure, none in wolframscript.)

### `MemoryConstrained` counts Woxi's own, larger allocations

```sh
wolframscript -code 'MemoryConstrained[Range[10^5], 10^6] // Head'   # List
woxi eval 'MemoryConstrained[Range[10^5], 10^6] // Head'             # Symbol ($Aborted)

wolframscript -code 'MemoryConstrained[{1, 2}, 10]'                  # {1, 2}
woxi eval 'MemoryConstrained[{1, 2}, 10]'                            # $Aborted
```

Woxi aborts once the bytes its thread has allocated since the call began
exceed the budget. Wolfram stores `Range[10^5]` as an 800 kB packed
array, but Woxi needs several times that for a list of 10^5 expressions.
For budgets of a few bytes, Wolfram also does not count small allocations
that Woxi does. A budget well above the size of the data gives the same
result in both.

## Sockets

The TCP socket functions (`SocketOpen`, `SocketConnect`, `SocketListen`,
`SocketReadMessage`, `SocketReadyQ`, `SocketWaitNext`, `SocketWaitAll`,
`Sockets`) were implemented against behavior recorded from wolframscript in
advance. The entries below are the parts of that surface **no wolframscript
run has confirmed**: the machine Woxi is developed on has no Wolfram Engine, so
these are Woxi's choices, not verified matches. Check each one against
wolframscript before writing a conformance test on it.

### Property values

Checked against wolframscript 15.0 (2026-11-11): `Type` is `None` for every
TCP socket, a listener's `CharacterEncoding` is `"UTF8"` and its
`RecordSeparators` is `None`, and a handler's `TimeStamp` is a `DateObject`
— Woxi now answers all of these the same way. `ConnectedClients` on a TCP
*client* is `None` in wolframscript and still `{}` in Woxi.

`c["SourcePort"]` returning `{}` *was* recorded, so Woxi answers `{}` for every
property a TCP socket does not keep. (A ZeroMQ socket answers an unknown
property with an `invalidGetOption` failure, verified.)

### ZeroMQ

ZeroMQ sockets were checked against wolframscript 15.0 and, on the wire,
against libzmq 4.3.5 (pyzmq) on 2026-11-11. What still differs:

- `ZMQ_STREAM` is not implemented: `SocketOpen`/`SocketConnect` give a
  `zmqinvcmd` failure for it.
- Only the `tcp://` transport exists. `inproc://` and `ipc://` addresses
  give a `zmqinvcmd` failure ("Protocol not supported"); wolframscript
  supports both.
- wolframscript accepts a port above 65535 (`SocketOpen[{"127.0.0.1",
  70000}, "ZMQ_PAIR"]` binds, apparently modulo 2^16); Woxi refuses it with
  an `addrspec` failure.
- After `SocketOpen["tcp://*:port", …]` wolframscript cannot read its own
  address properties back (they come out as `Missing["NotAvailable", …]`);
  Woxi reports the wildcard address.
- `"ZMQ_FD"` is the descriptor of Woxi's listening socket or current
  connection, not libzmq's signaler descriptor; both are arbitrary numbers.
- Socket options other than `"Subscribe"`, `"Unsubscribe"` and `"Identity"`
  are recorded and read back but have no effect (high-water marks, linger,
  heartbeats, CURVE/PLAIN security, …). Only the NULL security mechanism is
  spoken.
- `SocketConnect` waits up to a second for the first connection attempt, so
  an endpoint that is already listening is connected when it returns;
  libzmq connects entirely in the background.
- An XPUB passes subscriptions on without `ZMQ_XPUB_VERBOSE` semantics: only
  the first subscription to a topic and the last cancellation of one.

### Handler associations for events other than `"DataReceived"`

A `"DataReceived"` handler is called with the recorded seven keys —
`TimeStamp`, `SourceSocket`, `Socket`, `Data`, `DataBytes`, `DataByteArray`,
`MultipartComplete` — in that order. `"DataReceived"` is the only event name
wolframscript accepts: any other key makes `lis["HandlerFunctions"]` read
`Missing["NotAvailable", "HandlerFunctions"]`. Woxi keeps `"Accepted"`,
`"Closed"` and `"Error"` as extensions, and what wolframscript would pass such
a handler was never recorded; Woxi passes `TimeStamp`, `SourceSocket` and
`Socket`, plus a `Message` key for `"Error"`.

### A closed socket is closed again without complaint

wolframscript answers a second `Close` with a failure object naming the socket:

```sh
wolframscript -code 'srv = SocketOpen[0]; Close[srv]; Close[srv]'
# Failure["SocketsLink", <|"MessageTemplate" :> SocketObject::invalidSock,
#                          "MessageParameters" -> {SocketObject["TCPSERVER-…"]}|>]
woxi eval 'srv = SocketOpen[0]; Close[srv]; Close[srv]'
# "127.0.0.1:…"
```

The rest of Woxi's socket layer reports an unusable socket as `$Failed` plus a
free-text line rather than as a `Failure[…]`, so this is one instance of a
wider difference in how the two report a bad socket.

`Data` and `DataBytes` are delayed association entries (`key :> value`), so a
handler that only reads `DataByteArray` pays neither the text decoding nor one
`Expr` per byte. Which of the keys wolframscript delays is unverified; the
laziness itself is what the recorded behavior called for.

### `SocketWaitNext` and `SocketWaitAll` on a timeout

The one recorded data point is that both stayed **unevaluated** for a client
socket with nothing pending and a one-second timeout. Woxi generalizes that:
each waits for activity on the listed sockets — an event a listener handled,
including one on a connection it accepted, or data waiting on the wire — and
leaves the call unevaluated when the timeout runs out. `SocketWaitNext`
returns the socket, `SocketWaitAll` the list it was given. Whether
wolframscript's rule is the same, or whether "unevaluated" was reporting
something narrower (a client socket being an invalid argument, say), is
unknown.

### `SocketReadMessage[sock, n]`

`SocketReadMessage[c, 2]` was recorded returning unevaluated with nothing
pending, which is equally consistent with wolframscript having no
two-argument form at all. Woxi reads up to `n` bytes of what has already
arrived and stays unevaluated when nothing has — agreeing with the
recorded case either way, but a superset if the form does not exist.

### An unusable socket is `$Failed`, not a `Failure[…]` object

Verified against wolframscript on 2026-09-10, and the root of most of the
entries in this section. Every operation on a socket wolframscript considers
unusable returns the *same object*:

```wolfram
Failure["SocketsLink",
  <|"MessageTemplate" :> SocketObject::invalidSock,
    "MessageParameters" -> {SocketObject["baef81c0-…"]}|>]
```

and prints nothing — reads, `Close` on an already closed socket, and every
property query, `"UUID"` and `"Properties"` included. (A read that fails for
another reason carries a different template, e.g.
`SocketReadMessage::zmqerror` with `{"Interrupted system call"}`.) Woxi prints
the free-text line and returns `$Failed` instead.

Displayed at top level the `Failure` renders as its message text with the
socket spelled as a front-end summary box (a `DisplayForm[TagBox[…]]` of
several kilobytes of `GraphicsBox`), so **no testcase that displays one can
conform** — which is why the closed-socket read lives in
`tests/interpreter_tests/sockets.rs` rather than in the doc tests.

*Resolved 2026-09-10:* Woxi used to keep answering property queries on a
**closed** socket (`Close[srv]; srv["DestinationPort"]` gave the port back
where wolframscript failed). It now rejects them all with `$Failed`, silently
— wolframscript prints nothing there either, since its failure is the
returned object. Only the shape of the failure value still differs.

### A refused connection blocks `SocketReadMessage` forever

Verified against wolframscript on 2026-09-10. Connecting to a port nothing
listens on still yields a socket, because Wolfram connects lazily:

```sh
wolframscript -code 'c = SocketConnect["127.0.0.1:1"]; Head[c]'   # SocketObject
```

`SocketReadMessage[c]` then waits for a first byte that never arrives and
never returns — there is no default timeout. Woxi detects the unusable socket
instead and answers `The socket object … is invalid or not open.` plus
`$Failed`.

`tests/cli/sockets/SocketReadMessage.md` used to run exactly that as a
testcase; it now shows it as an untested example and leaves the behavior to
the unit tests, because no bound on the call makes it conform. Never run it
against wolframscript: a stuck `wolframscript`
holds the single license slot, so every *later* invocation fails with the
misleading `Your Wolfram Engine installation is not activated`, which turns
one hanging testcase into dozens of unrelated failed documents. `scrut`'s
per-document timeout does not prevent this — it reaps its own shell but not
the `wolframscript` below it. The `wo` wrapper caps each attempt at
`WO_TIMEOUT` seconds (300 by default) and kills the kernel with it for
exactly this reason.

### Error text

`The socket object … is invalid or not open.` and
`Failed socket operation: …` are free text, not tagged messages: they leave
`$MessageList` empty, which is what was recorded. The exact wording of the
second was recorded only for a privileged-port bind (`Permission denied`);
Woxi uses the operating system's message for every bind failure, and reports
`$Failed` as the value.

### A socket read races its own listener

Reading a connection directly (`SocketReadMessage`, `ReadString`, …) while a
`SocketListen` handler is attached to it means two readers on one socket, and
which of them gets a given chunk is a matter of timing. wolframscript polls
the same socket from both places and presumably has the same problem, but this
was not tested. Use one or the other, not both.

### Timing of handler calls

Handlers run on the thread that evaluates Wolfram code — the only thread that
may touch an `Expr` — so they fire where evaluation waits: `Pause`, a blocking
socket read, `SocketWaitNext`/`SocketWaitAll`, `SocketReadyQ` with a timeout,
and between statements. A long computation with no such point defers every
handler until it ends. The recorded wolframscript behavior agrees (a handler
observably fired during a later blocking call rather than at write time), but
only for that one case.

### No transport but TCP

`SocketOpen[port, "UDP"]`, ZeroMQ schemes (`"inproc://…"`, `"ZMQ_*"` socket
types) and `SocketOpen`'s `"ZMQ_STREAM"`-family options are not implemented:
anything that is not TCP leaves the call unevaluated. `Sockets["TCP"]` is
accepted and is the same as `Sockets[]`.

### `Together[…, Modulus -> p]` only handles univariate rational functions

```sh
woxi eval 'Together[1/x + 1/y, Modulus -> 3]'   # stays unevaluated
```

The modular path cancels over GF(p) with univariate polynomial arithmetic,
so a multivariate fraction (or a composite modulus) is returned unevaluated.

### `BesselJ/I/Y/K` at complex arguments beyond `|z| = 2000`

```sh
woxi eval 'BesselJ[0, 3000. + 5. I]'   # machine power series, cancellation error
```

Complex arguments up to `|z| = 2000` are evaluated at extended precision
(the series' guard bits grow like `|z|`), and AiryAi/AiryBi until their
cancellation exceeds about 3000 bits (`|z|` near 100). Beyond that the
machine power series is still used; there is no Hankel asymptotic-expansion
branch yet. wolframscript's own machine values in the covered range are often
a few ulps off the correctly rounded ones Woxi returns
(`BesselJ[0, 40. + 8. I]`: `…834456` against Woxi's correctly rounded
`…833952`).

### `ColorData[4, k]` indexed scheme is not tabulated

```sh
woxi eval 'ColorData[4, 9]'   # stays unevaluated
```

Only the indexed schemes 1, 2, 3, 30, 35 and 97 are tabulated; a graphic that
colors with scheme 4 renders those primitives with the default color.

### Named `VertexShapeFunction`/`EdgeShapeFunction` shapes are approximations

`VertexShapeFunction -> "Capsule"`, `"Star"`, `"Triangle"`, `"FiveDown"`,
`"ConcaveHexagon"`, `"Parallelogram"` and `"RoundedUpTrapezoid"` are drawn as
a plain polygon or rounded rectangle at roughly the right size; the exact
proportions differ from wolframscript. Named edge shapes other than
`"Line"`/`"Arrow"` (e.g. `"CarvedArrow"`, `"DashedLine"`, `"DottedLine"`,
`"DiamondLine"`, `"FilledArcArrow"`) still fall back to the plain edge.
`GraphData` also lacks most atlas names (e.g. `"PappusGraph"`,
`"HeawoodGraph"`), so Demonstrations that pick graphs by name still fail.

### Large graphs keep the small-graph vertex style

```sh
woxi eval 'ExportString[Graph[Range[1000], Table[i <-> i + 1, {i, 999}], GraphLayout -> "LinearEmbedding"], "SVG"]'
```

Wolfram draws the vertices of a graph with very many vertices (around a
thousand; the exact threshold is not established) as points of a fixed
size in a darker blue, so they stay visible however small the layout's
units come out. Woxi sizes them from the layout's extent like any other
graph's, where they all but vanish. Not verified against wolframscript
beyond published pictures.

## Colorize

- `Colorize[m, ImageSize -> …]` ignores `ImageSize` (`Image` carries no
  display size), and the `Automatic` palette is Woxi's own distinct-hue
  scheme rather than Wolfram's exact colors.
- `ColorFunction -> "HypsometricTints"` (and other `ColorData` gradients
  not yet implemented) falls back to a gray ramp.
- On an image, a pixel at exactly 5/8, 6/8 or 7/8 lands one table entry
  (one byte) above wolframscript's: `Colorize[Image[{{0.75, 1.}}],
  ColorFunction -> (RGBColor[#, #, #] &)]` gives byte 192, wolframscript
  191. No index rule that fits these also fits a dense sweep of other
  values, where `min(floor(1024 x), 1023)` matches.
- On an integer-type image with no `ColorFunction` (label coloring)
  `Colorize` stays unevaluated.

## PolyhedronData["BilinskiDodecahedron", ...]

Geometry (unit edges, volume, surface area, face structure) is derived from
the golden-rhombus zonohedron; the vertex order, orientation and the
`"Classes"` list were not checked against `wolframscript`.

### `PolyhedronData` golden rhombic solids and `"NetFaces"` are unverified

`AcuteGoldenRhombohedron`, `ObtuseGoldenRhombohedron` and `RhombicIcosahedron`
are built as unit-edge zonohedra (z axis = the polar symmetry axis) without
access to `wolframscript`, so the vertex/face order, orientation and the printed
form of the exact metrics may differ from Wolfram's. Their `Circumradius` and
`Midradius` are `Missing["NotApplicable"]` (the vertices/edges are not
equidistant); the rhombic icosahedron's `Inradius` is too. `"NetFaces"` returns
a `GraphicsComplex` over de-duplicated 2D points (the shape a Demonstration
indexing `p[[1, #]] & /@ p[[2, 1]]` expects) — inferred from that usage, not
checked directly.

### `PolyhedronData` `"Faces"`/`"Edges"` forms are unverified

`PolyhedronData[p, "Faces", "Polygon"]` and `PolyhedronData[p, "Edges",
"Line"]` return a flat list with one primitive per face/edge over the exact
vertex coordinates (what Woxi's `Normal` makes of the `GraphicsComplex`
form). This was implemented without access to `wolframscript`: Wolfram may
instead return a single multi-face `Polygon[{{…}, …}]`/`Line[{{…}, …}]`,
which draws the same, but `Length` or `Part` on the result would differ.

### `PolyhedronData` nets of Archimedean solids are laid out differently

Wolfram ships a curated, compact `"NetFaces"` layout for each Archimedean
solid (e.g. the icosidodecahedron's net is two rows of pentagons fringed by
triangles; the truncated icosahedron's is a staircase of hexagon rows).
Woxi has no such data for them and unfolds the solid along a breadth-first
spanning tree of its face adjacency graph instead, which gives a valid net
with the same faces but a different, star-shaped arrangement.

### `PolyhedronData` nets of the two dodecahedra are reconstructed, not verified

`PolyhedronData["Dodecahedron", "NetFaces"]` and
`PolyhedronData["RhombicDodecahedron", "NetFaces"]` (and the matching
`"NetCoordinates"` / `"NetFaceIndices"`) are fixed layouts rebuilt from
pictures Wolfram drew of them, without access to `wolframscript`: two
rosettes of six pentagons joined along one edge, and a zigzag strip of twelve
rhombi. The layout, the face order of the eight dodecahedron faces those
pictures show and the point numbering of the rhombic strip follow that
evidence. Still unchecked: the position of the origin, the printed form of
the exact coordinates, the dodecahedron's point numbering and the order of its
other four faces (placed by the net's half-turn symmetry), and the rhombic
strip's face order and starting corners.

### `PolyhedronData["GyroelongatedSquareDipyramid", …]` ordering is unverified

The vertex/face order and orientation of the solid are built without access to
`wolframscript` and may differ from Wolfram's; `Circumradius`, `Inradius` and
`Midradius` are `Missing["NotApplicable"]`. The `"NetCoordinates"` lattice is
the strip layout a Demonstration caches, but `"NetFaceIndices"` (16 triangles:
an 8-triangle strip plus a row of 4 above and 4 below) was inferred from how
that Demonstration folds the net, so its face numbering is not checked directly.

### `PolyhedronData["SmallStellatedDodecahedron", …]` vertex/face ordering is unverified

The vertex order, face order/winding and the printed form of the exact
metrics were derived from the geometry (icosahedral vertices, {5/2, 5}
pentagram faces, unit pentagram chord) without access to `wolframscript`, so
they may be ordered or simplified differently from Wolfram's.

### `PolyhedronData["GreatIcosahedron", …]` ordering and volume are unverified

Vertices reuse the small stellated dodecahedron's order and faces are the 20
outward-wound unit triangles of mutual second neighbors, derived from the
geometry without access to `wolframscript`; Wolfram's vertex/face order may
differ. `"Volume"` is not derived and reports `Missing["NotAvailable"]`.

### `PolyhedronData` `"Dual"`, `"Image"`, `"SkeletonImage"`, `"NetImage"` and `"NetGraph"` are unverified

Implemented without access to `wolframscript`. `"Dual"` gives the dual's
entity for the Platonic, Archimedean/Catalan and Kepler–Poinsot solids and
the pyramid/prism/dipyramid families, and `Missing["NotAvailable"]`
otherwise — including the antiprisms, whose duals (`{"Trapezohedron", n}`)
are not among the known solids, and the Johnson solids, whose exact Wolfram
answer is unknown. `PolyhedronData[e, "Dual", "Name"]` returns the same
entity. `"Image"` is the same `Graphics3D` as `PolyhedronData[e]`;
`"SkeletonImage"` draws a Schlegel diagram (convex solids) or a view down
the z axis, and `"NetImage"` fills the `"NetFaces"` polygons. Wolfram's
styling, layout and lighting of these pictures differ. `"NetGraph"` is the
vertex-edge graph of the `"NetCoordinates"`/`"NetFaceIndices"` net, with
`VertexCoordinates` set to the net's points and edges sorted; Wolfram's
vertex and edge order may differ.

### `PolyhedronData` `"SkeletonRules"` is unverified; naming properties are missing

`"SkeletonRules"` gives the `"EdgeIndices"` pairs as `i -> j` rules (lower
index first, in the same sorted order), implemented without access to
`wolframscript`; Wolfram's rule order may differ. `"AlternateNames"`,
`"AlternateStandardNames"` and `"NotationRules"` have no data in Woxi, so
`PolyhedronData[e, p]` stays unevaluated for them (a Demonstration's "specs"
panel shows those rows as the unevaluated call).

### `PolyhedronData[]` lists fewer entities than Wolfram, so positions differ

`PolyhedronData[]` holds the 172 solids Woxi knows, while Wolfram's list
has 195 (a Demonstration drives a `1`–`195` slider through
`PolyhedronData[][[n]]`). Positions therefore name different solids: the
stored snapshots of that Demonstration show the `Icosidodecahedron` at
position `127` (Woxi: position `90`) and a nonconvex uniform star polyhedron
with octahedral symmetry at position `51`.
Positions `173`–`195` are out of range in Woxi (`Part::partw`).

Another Demonstration stores a whole `PolyhedronData[]` list (as a popup
menu's values) from some Wolfram version. It also has 195 entries, sorted
like Woxi's (family entries such as `{"Antiprism", 4}` among the names by
their first word), but with the `Icosidodecahedron` at position `102`, so
the list changes between versions. Of its entries Woxi still lacks
`{"CubeFourCompound", 1}`, `{"CubeFourCompound", 2}`,
`CubeOctahedronFiveCompound`, `CubeOctahedronThreeCompound`,
`CubeSixCompound`, `CubeTenCompound`, `DodecahedronFiveCompound`,
`DodecahedronSixCompound`, `DodecahedronSmallTriambicIcosahedronCompound`,
`Echidnahedron`, `EscherSolid`, `GreatRhombicTriacontahedron`,
`IcosahedronFiveCompound`,
`IcosahedronSixCompound`, `IcosahedronTwoCompound`,
`{"OctahedronFourCompound", 1}`, `{"OctahedronFourCompound", 2}`,
`OctahedronTenCompound`, `PentagonalPrismSixCompound`,
`{"RhombicDodecahedronStellation", 2}`,
`{"RhombicDodecahedronStellation", 3}`,
`SmallTriambicIcosahedron`, `{"TetrahedronFourCompound", 1}` to `3` and
`TetrahedronSixCompound`. It names `DuererSolid`,
`ElongatedSquareDipyramid` and `Gyrobifastigium` where Woxi's canonical
names are `DuerersSolid`, `EquilateralElongatedSquareDipyramid` and
`EquilateralGyrobifastigium` (the old names are aliases), lists a plain
`CubeFourCompound` as the two numbered variants, and leaves out
`BilinskiDodecahedron` and `Hemicube`, which Woxi lists.

### `PolyhedronData` dual compounds and new zonohedra are unverified

`CubeOctahedronCompound`, `DodecahedronIcosahedronCompound`,
`ElongatedDodecahedron` and `RhombicEnneacontahedron` are built without
access to `wolframscript`. The dual compounds keep the unit cube and
dodecahedron in their own vertex order and scale the dual (octahedron edge
`Sqrt[2]`, icosahedron edge `GoldenRatio`) so the edges bisect each other;
Wolfram's scale and order may differ. The elongated dodecahedron is the
equilateral one (the rhombic dodecahedron stretched by a unit edge along its
4-fold axis), and the rhombic enneacontahedron is the unit zonohedron of the
ten 3-fold axes with the 2-fold axes along the coordinate axes; Wolfram's
orientations, vertex order and classes may differ.

### `PolyhedronData` tetrahedron/octahedron compounds and cumulated solids are unverified

`TetrahedronTwoCompound`, `TetrahedronFiveCompound`,
`TetrahedronTenCompound`, `OctahedronFiveCompound`, `CumulatedTetrahedron`
and `CumulatedDodecahedron` are built from Woxi's own tetrahedron,
dodecahedron, icosidodecahedron and five-cube compound data without access to
`wolframscript`. The five tetrahedra are one of the two mirror-image choices
(which one Wolfram uses is unknown). The vertex order (the base solid's order,
or sorted by coordinates for the cumulated solids), face order, the printed
form of the exact coordinates and the `"Classes"` lists may differ from
Wolfram's.

### `Solve` roots with a symbolic parameter keep the quadratic-formula form

The roots are right but not written the way wolframscript writes them.
`Solve[(x - 3)^2 == a, x]` gives `(6 - 2*Sqrt[a])/2` here and `3 - Sqrt[a]`
in WL; `Solve[(x/2 + 1)^2 == c, x]` is `(-4 + 4*Sqrt[c])/2` against
`2*(-1 + Sqrt[c])`; `Solve[y == 1/(x - 3)^2, x]` is
`(6*y - 2*Sqrt[9*y^2 - y*(-1 + 9*y)])/(2*y)` against
`(-1 + 3*Sqrt[y])/Sqrt[y]`, and the cube's principal root is
`3 + (y^(-1))^(1/3)` against `3 + y^(-1/3)`. WL's forms look like `Factor`
of the inverted single power (`Factor[3 - 1/Sqrt[y]]`), but the rule that
picks them is not pinned down; numeric coefficients already agree.

### `Solve` of a cubic with symbolic coefficients is unevaluated

`Solve[x^3 + b x + c == 0, x]` (and any cubic whose coefficients or
right-hand side are symbols, e.g. `1/(2 u^2) - k/u - k/u^3 == b`) stays
unevaluated; `wolframscript` returns the closed-form Cardano radicals. The
`Orbital Precession of Mercury` Demonstration depends on one such `Solve`
for its Schwarzschild window intercept, so that value is left symbolic (the
three plots still render).

### `Solve` through a linear denominator uses its own root form

When a rational equation depends on the unknown only through one denominator
sum linear in it (`a + b q`), the roots are found for that sum and mapped
back (`q -> (root - a)/b`). They are equal to Wolfram's but not guaranteed to
be printed in the same arrangement.

### `AxesLabel` on `ParametricPlot` is not drawn

`ParametricPlot[…, AxesLabel -> {Re[z], Im[z]}]` omits the axis labels (seen
in the `Logarithmic Integral on the Critical Line` Demonstration).

### `WordData` is not available

`WordData[word]` (parts of speech, definitions) ships no data in Woxi, so it
stays unevaluated. The `Oulipo: Wordshift + 7` Demonstration needs it (its
`Manipulate` is initialized from it together with an `ExampleData` text,
which Woxi generates), so only its static content and stored output render. `DictionaryLookup` works
against the bundled word list, which may differ from Wolfram's dictionary.

### `Texture` in `Plot3D` / `TextureCoordinateFunction` is ignored

`Plot3D[…, PlotStyle -> Directive[Texture[image]], TextureCoordinateFunction -> …]`
draws the surface with the default coloring instead of mapping the image onto
it (seen in the `Developing a Perspective Anamorphic Image` Demonstration).
`ImageForwardTransformation` and `HighlightImage`, which that notebook's flat
view uses, are implemented.

### `MorphologicalPerimeter` edge handling is unverified

`MorphologicalPerimeter[image, t]` marks foreground pixels that touch a
background pixel horizontally or vertically; pixels outside the image are
ignored (not treated as background). Whether Wolfram counts the image border
as background, and its exact connectivity, has not been checked against
`wolframscript` (seen in the `Segmenting a Medical Image` Demonstration).

### `NDSolve` with `WhenEvent` and `Sow` does not run

`NDSolve[{…, WhenEvent[t[s] == 1, Sow[{x[s], y[s]}]]}, …]` over an implicit
(differential-algebraic) system stays unevaluated, so `Reap` collects nothing.
The `All Real Roots of a Nonlinear System of Equations` Demonstration relies
on this to mark its roots: the contour curves render, but the red root points
and the root table are missing.

### `InverseLaplaceTransform` of machine-precision rational functions

When the exact rules don't apply directly to machine-precision input (e.g. a
product of `1./(s - pole)` factors with numeric complex poles), Woxi inverts
the `Rationalize`d expression exactly and applies `N` to the result. The
values agree with WL, but the form follows Woxi's exact answer (real
`Cos`/`Sin` damping terms) where WL may return a sum of complex exponentials.


### `ReplaceAll` of many call sites by a large `InterpolatingFunction`

`Table[x[i][t], {i, 80}, {t, 0, 388, 0.1}] /. sol[[1]]` with the NDSolve
result of an 80-equation system (the default view of the `Circulant Ring
Systems` Demonstration) deep-copies the tabulated data for every one of the
~310,000 replaced `x[i]` heads, so it takes minutes instead of Wolfram's
shared-structure instant. Applying an `InterpolatingFunction` itself is
O(log points) now; only the per-occurrence copy remains.

### Upvalues whose pattern ends in `OptionsPattern[]` need an explicit option

`Foo[c_Curve, OptionsPattern[]] ^:= …` is stored with a fixed argument count,
so `Foo[Curve[1]]` (no options) does not match it, while `Foo[Curve[1], a -> 2]`
does. In Wolfram `OptionsPattern[]` also matches zero arguments. The
`Turtle Fractals` Demonstration defines such a `Show` upvalue, which its
`Manipulate` never calls.

### `ExampleData[{"Text", name}]` is generated text

The texts exist with their titles, authors, languages and line structure, but
their words are generated (see the `ExampleData` section). The `Effect of
Keyword Length on the Letter Frequency in Encrypted Messages` Demonstration
builds its message popup from `StringTake[ExampleData[{"Text", #}], 5000]`, so
its chart shows the letter frequencies of the generated English text — close
to, but not the same as, the original's.

### `HamiltonianCycles` of an `UndirectedGraph[…]` result

`GraphUtilities`HamiltonianCycles` searches the graph's sparse adjacency matrix
in its stored order. `UndirectedGraph[g]` of a directed `g` keeps, in Wolfram,
the storage order of `Transpose[m] + m` — every vertex's in-neighbors of `g`
before its out-neighbors — while a `Graph` built from the same edges is stored
ascending. Woxi's graphs carry no storage order, so it searches the
`UndirectedGraph` result ascending and can report other cycles first (the same
set with `All`).

### `Rotate[Text[…], angle]` inside a `Grid` cell is not rotated

A `Grid` cell holding `Rotate[Text["Value"], 90 Degree]` (the usual vertical
axis label beside a `GraphicsGrid`, as in the `Intramarginal Rent`
Demonstration) is drawn unrotated. Rotation is honored for plot labels
(`PlotLabel`/`AxesLabel`) but not for `Grid` cell content.

## Combinatorica graph functions and `{"Prism", n}` (unverified against wolframscript)

`Combinatorica`FromUnorderedPairs`, `V`, `ToAdjacencyLists`,
`ConnectedComponents`, `BreadthFirstTraversal[g, v]` and `ShortestPath` were
written from the package's documented behavior (as needed by the `Two Points
on a Polyhedron` Demonstration) and could not be checked against a real kernel:
the circular-embedding vertex coordinates, the tie-breaking order of the
traversal/shortest path, and the `Level`/`Edge` flags of
`BreadthFirstTraversal` (left unevaluated) may differ. Likewise the vertex
order, face order and orientation of `PolyhedronData[{"Prism", n}, …]` are a
guess; `"InsphereRadius"`/`"Midradius"` report `Missing["NotApplicable"]`.

`Combinatorica`RandomTree[n]` follows the package's definition: a uniformly
random Prüfer code of length `n - 2` turned into a labeled tree and radially
embedded around vertex 1 (`RandomTree[1]` is the lone vertex at `{0, 0}`).
Its random draws cannot match wolframscript's for a given `SeedRandom`, and
whether the 14.x kernel defines the package's symbol at all (`RandomTree` has
been a System symbol since 12.3) has not been checked. Once the qualified
symbol exists, a bare `RandomTree` read with the package on `$ContextPath`
names it, as for any package symbol shadowing a built-in; Woxi prints no
`RandomTree::shdw` when it is created.

The coordinates of `PolyhedronData[{"Dodecahedron", "C3"}, …]` are
wolframscript's own exact forms (verified). Its `"Name"`, `"StandardName"` and other non-geometric properties are
those of the plain `"Dodecahedron"`, and orientations of other solids are not
known.


## `Mean` of a `TruncatedDistribution` over a discrete base

`Mean[TruncatedDistribution[{1, Infinity}, GeometricDistribution[0.25]]]`
integrates the density instead of summing the probability mass, so it gives
`5.186…` rather than `4` (found while sampling the distribution for the
`Block Bootstrap for Time Series` Demonstration). `Quantile`/`CDF` of a
truncated discrete distribution likewise exclude the lower bound's own mass.


## `ColorData[n]` for most indexed schemes

Only some indexed schemes are tabulated (see `ColorData` in `functions.csv`);
e.g. `ColorData[61][k]` stays unevaluated, so the `Manipulate` of the
`A Minimal Circumcircle Measure of District Compactness` Demonstration loses
its fill/line colors. The same holds for `ColorData[7, k]` and
`ColorData[13, k]` (the `Circumcircles of Two Midpoints and an Altitude`
Demonstration colors its triangle, discs and background with them). The
schemes' values could not be checked against a real kernel. `ColorData[8][k]`
(the row backgrounds of the `Grid` in the `The Perfect Venn Diagram`
Demonstration's plot title) is in the same state.


## Text width of `Row`/`Grid` captions is overestimated

Text is measured at a fixed 8.4 px per character, which is wider than the
proportional face the FrontEnd uses for digits and spaces. A `Pane[…, {450,
300}]` holding `Row[{Grid[…], Graphics[…], Grid[…]}]` captions (the
`Power versus Work` Demonstration) therefore lays out wider than the pane and
clips its right-hand column, where the FrontEnd fits it. Inside a
`Text[Grid[…]]` the text face is measured glyph by glyph instead, also for a
`Row` cell that mixes strings with inline typeset math (`TraditionalForm`,
`Subscript`, `Superscript`); outside `Text` the fixed advance remains.

The same fixed advance (0.6 em per character) under-measures wide capitals,
so narrow `Spacings` look uneven: in
`Grid[{{"DN", "≈", 1.26}}, Spacings -> {{1 -> 1.3, 2 -> .3, 3 -> .3}}]`
the `≈` touches `DN` while a visible gap still separates it from `1.26`.


## Machine complex numbers with a `0.` imaginary part

```sh
wolframscript -code '{LogGamma[2. + 0. I], Erf[0.5 + 0. I], Zeta[2. + 0. I], BesselJ[0, 2. + 0. I]}'
# {3.552713678800501*^-15 + 0.*I, 0.5204998778130466 + 0.*I, 1.6449340668482264 + 0.*I, 0.22389077914123562 + 0.*I}
woxi eval '{LogGamma[2. + 0. I], Erf[0.5 + 0. I], Zeta[2. + 0. I], BesselJ[0, 2. + 0. I]}'
# {LogGamma[2. + 0.*I], 0.5204998778130465, 1.6449340668482264, 0.22389077914123567 + 0.*I}
```

Arithmetic, `Power`, `Sqrt`, `Exp`, `Log`, `Sign`, `Gamma`, the circular
and hyperbolic functions and the Bessel family (`BesselJ/I/Y/K`, which give
a plain real for an integer-order `Y` or `K` on the positive axis, like WL)
keep the `0.` imaginary part. Special functions such as `LogGamma`,
`PolyGamma`, `Zeta` and `Erf` still either drop it or stay unevaluated.


## `Sum` over symbolic bounds with a step stays unreduced

`Sum[k^i, {i, q h, 0, -q}]` is re-indexed to `Sum[k^(h q - q i), {i, 0, h}]`
but not summed in closed form (the kernel gives `(-1 + k^(q + h q))/(-1 +
k^q)`). Applying a definition stored from it to numbers evaluates correctly.
A concrete step that does not divide a symbolic span runs to
`Floor[(n - a)/s]` (`Sum[k^i, {i, 0, n, 2}]` matches); with a step of 3
from 1 wolframscript writes the top power as `k^(3*(1 + Floor[(-1 + n)/3]))`
where Woxi expands it to `k^(3 + 3*Floor[(-1 + n)/3])`.

## Automatically sized `Graphics` in a `Row` inside a fixed `Pane`

A `Pane[Grid[{{Row[{Graphics[…], Graphics[…], …}]}, …}], {300, 300}]` cell
keeps each automatically sized picture at its default width, so the row is far
wider than the pane (arrows 330 points long). The FrontEnd shrinks those
pictures to fit the pane. `fit_grid_to_pane_width` only squeezes pictures that
are direct `Grid` cells or nested `Grid` columns, not pictures inside a `Row`
cell.

## `NDSolve` of a nonlinear stationary PDE on a region

```wolfram
NDSolveValue[{-Laplacian[u[x, y], {x, y}] + u[x, y]^2 == 1,
  DirichletCondition[u[x, y] == 0, True]}, u, Element[{x, y}, Disk[]]]
```

wolframscript solves it by nonlinear finite elements and returns an
`InterpolatingFunction`. Woxi's finite element solver
(`src/functions/ode_ast/fem_stationary.rs`) handles only linear
stationary systems and leaves a nonlinear one unevaluated; it needs a
Newton iteration around the linear assembly.

## `NDSolve` of complex periodic PDEs

A complex-valued solution of a 1-D PDE with periodic boundaries (e.g. the
nonlinear Schrödinger equation) is returned as
`u -> Function[{t, x}, re[t, x] + I im[t, x]]` built from two real
`InterpolatingFunction`s, where `wolframscript` returns a single complex
`InterpolatingFunction`. Values agree to the solver tolerance, but the
printed form of the result differs.

## HighlightMesh draws no highlighting

`HighlightMesh[mesh, spec]` returns the mesh with the `Properties ->
{{d, Default} -> MeshCellHighlight | MeshCellLabel -> …}` option
wolframscript adds. Woxi now renders mesh cells and explicit `MeshCellLabel`
options, but does not yet apply the stored `MeshCellHighlight` and
`MeshCellLabel` properties from `HighlightMesh`. wolframscript's echo also normalizes the mesh itself (machine
coordinates, `{Polygon[…]}` cells), which Woxi does not.

## ``ComputationalGeometry`VoronoiDiagram`` of machine points: last digits

Woxi ports the package's divide-and-conquer Delaunay and its circumcenter
formula, so exact input gives wolframscript's result exactly and the index
lists always match. With machine coordinates a vertex whose circumcenter
involves cancellation can differ in the last few digits:

```sh
# Needs["ComputationalGeometry`"]; First[VoronoiDiagram[{{0.1,0.3},{1.7,0.2},{0.9,1.3},{1.1,2.9},{2.3,1.7}}]][[1]]
# wolframscript: {-1.5185185185185164, 2.4148148148148145}
# woxi:          {-1.518518518518515, 2.414814814814813}
```

The kernel's `Dot`/`Det` round differently (probably fused multiply-adds).

## `ImageLines` finds other lines

Woxi's Hough transform reports one line per straight stroke. wolframscript
reports several near-duplicate lines for each: on a 20 × 20 image with one
diagonal it returns ten lines, Woxi one. The peak picking is not decoded, so
the two `Round[First /@ ImageLines[…]]` cases are skip-listed.

Decoded so far, from the lines wolframscript returns for w × h images: the
accumulator has `Round[d] - 1` distance bins over the diagonal `d`, centered
on the image center, and `2 Round[π d/(4√2)] + 1` angle bins at
`(k + 1/2) π/n`. A single 20-pixel column comes back as 12 lines with
normals between 150° and 24°. Most of them are not local maxima of a plain
vote count under any pixel-center or rounding convention tried, so the
voting itself (weights, prior edge detection or smoothing) is still unknown.
`MaxFeatures -> 1` returns the default list's second line, so the list is
not ordered by strength either.

## `PolyhedronData` covers only a subset of the polyhedron entities

Only the polyhedra listed in `src/functions/polyhedron_data.rs` are known.
Further entities (e.g. `"SquashedDodecahedron"`, the Johnson solids,
`"Antiprism"` / `"Dipyramid"` / `"Pyramid"` families, `"TriakisTetrahedron"`)
give `PolyhedronData::notent`, so notebooks that offer them in a menu
(such as polyhedron projection demonstrations) fail on those entries.

### EdgeDetect: `"ShenCastan"`, `"StraightEdges"` and the default threshold

`Method -> "Canny"` (or `Automatic`) and `Method -> "Sobel"` are compared
against wolframscript below. `Method -> "ShenCastan"` (also of
`GradientFilter`) is compared too: the kernel is `ShenCastanMatrix`'s, the
two-sided exponential `Erfc[Sqrt[2]]^(Abs[k]/r)` cut off at `Round[r]` (as
every gradient method, `GaussianFilter` and `Blur` cut theirs), with a
derivative scaled so a unit ramp has slope 1. What still differs:

- **Ties on an ideal step.** Both pixels next to a step between two flat
  areas respond alike, and Woxi keeps both. wolframscript's response
  carries rounding noise (about 1e-8 times the intensity, visible in
  `ImageData[GradientFilter[…]]` of a constant area), which decides the
  tie: for a range of 2 it keeps only the pixel on the bright side, for 1
  both, for 3 one or both depending on the method and on whether the edge
  runs along rows or columns.

  ```sh
  wolframscript -code 'ImageData[EdgeDetect[Image[Table[If[x > 6, 1., 0.], {y, 5}, {x, 12}]], 2, .1]][[3]]'
  # {0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0}
  woxi eval 'ImageData[EdgeDetect[Image[Table[If[x > 6, 1., 0.], {y, 5}, {x, 12}]], 2, .1]][[3]]'
  # {0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0}
  ```
- `"StraightEdges" -> s` votes each edge pixel into a Hough accumulator
  (one degree by one pixel) along its own edge direction and keeps the
  pixels on lines with at least the fraction `s` of the strongest line's
  votes. The ends agree with wolframscript (0 keeps everything, 1 the
  strongest line, numbers outside 0 to 1 count as the nearer end), but the
  selection in between is Woxi's own: on a 40 x 40 disk-and-half-plane
  image `s = 0.2` keeps 108 pixels in wolframscript and 80 in Woxi.
  (`"StraightEdges" -> Automatic` crashes the wolframscript 15.0 kernel on
  that image.)

With an explicit threshold `t` the result matches wolframscript pixel for
pixel (72 of 72 random smoothed images, both methods, r = 1, 2, 3): thin
with a bilinear comparison one pixel ahead and behind along the gradient,
then keep each 8-connected ridge whose strongest pixel reaches `t`. The
*default* threshold is not `FindThreshold[GradientFilter[img, r]]`,
which Woxi uses. On the same images the effective default lies between
0.9 and 1.07 times that value, and no `FindThreshold` method or histogram
convention tried reproduces it. Woxi agrees on 29 of 36 such images; the
others differ by one weak ridge run.


## `Solve` of a nonlinear numeric system returns spurious solutions first

`Solve[{eq1, eq2}, {x, y}]` for two rational equations with machine-number
coefficients (such as the equilibrium equations of a binary vapor–liquid
mixture) returns ten solutions, mostly complex, with an unphysical real one
(`x -> -1.2*^16`) first. `wolframscript` lists the physical solution first,
so `sol[[1]]` — the usual way to pick it — gives a different value.

### `DSolve` has no Riccati / Bessel-type solutions

`DSolve[α y'[x] + γ y[x]^2 == x^(k-2), y[x], x]` stays unevaluated. wolframscript
reduces it to the linear equation `u'' == (γ/α^2) x^(k-2) u` and returns ratios
of `Bessel*` / `Hypergeometric0F1Regularized` functions (elementary for special
`k`). Notebooks that wrap it in `y[x] /. DSolve[…]` (e.g. Riccati-equation
Manipulates) therefore only draw the equation panel, and `ReplaceAll::reps`
fires for the unevaluated `DSolve`.

### `ToString[TraditionalForm[…]]` is not a linear-syntax string

wolframscript returns the string `"\!\(TraditionalForm\`…\)"` (box markup in
linear syntax, e.g. `x\^\(k - 2\)`); Woxi returns an unevaluated
`DisplayForm[FormBox[…]]`, so `Text[ToString[TraditionalForm[…]]]` in a
Manipulate shows the raw box structure.

### `FindShortestTour` picks a different tour among equally short ones

The length always matches, and with at most 12 points the tour is optimal.
When several tours are equally short, Woxi can return a different one, or the
same one in the other direction. Examples:

- Collinear `{{0,0},{3,0},{1,0},{2,0}}`: WL `{1, 4, 2, 3, 1}`, Woxi `{1, 3, 4, 2, 1}`.
- A 7-point set where WL chose the direction whose second stop has the lower
  index. Woxi always reports the direction whose second stop has the higher
  index, which matches every other small case probed.
- Duplicate points: WL starts at point 2 (`{2, 4, 1, 3, 2}`).

Above 12 points Woxi uses iterated 2-opt/Or-opt local search. On random
instances the tour comes within about 0.4% of WL's length and is sometimes
shorter. `FindShortestTour[graph]` returns the cheapest Hamiltonian cycle along
the graph's edges (or `{}`); it has not been compared against WL.

### Grid `Interpolation` in two or more dimensions differs in the last digit

Woxi builds an n-D grid interpolation as a tensor product of the 1-D local
Lagrange pieces, with the last axis innermost. wolframscript returns the same
values but can round the last bit differently. For example, `x + y z` sampled
on a 3×3×3 grid gives `0.6400000000000001` at `{0.3, 1.7, 0.2}` where WL
gives `0.6399999999999999`. Partial derivatives (`Derivative[1, 0, 0][f]`)
can come out a few ULP away from WL's value, so a mixed derivative that WL
returns as exactly `0.` can be about `1*^-16` in Woxi.

### Symbolic values: `Interpolation` and `Fit` write their results differently

```sh
wolframscript -code 'Interpolation[{{1, a}, {2, b}, {3, c}, {5, d}}, InterpolationOrder -> 1][2.5]'
# 0.5*(b - c) + c
woxi eval '…same…'   # 0.5*b + 0.5*c
```

Values that are not numbers, such as symbols or `PlusMinus[v, u]`, are
interpolated as a linear combination of the values. Woxi writes it as each
value times its weight; wolframscript keeps the Newton divided-difference
form. `Fit` with such responses uses wolframscript's form, `s_j (P_j1 y_1 +
…)` with unit-length design columns, but the pseudo-inverse's last digits
(and tiny entries such as `-2.45*^-16 b` versus `2.2*^-16 b`) differ.

### `NDSolve` ignores the `"FixedStep"` sub-method

`Method -> {"FixedStep", Method -> "ExplicitEuler"}` (or any other
sub-method) is accepted but not honored: Woxi integrates with its own
accurate scheme. For `y'[t] == -y[t], y[0] == 1` on `{t, 0, 1}` with
`StartingStepSize -> 0.1`, WL's explicit Euler gives `y[1] = 0.9^10 =
0.348678`, while Woxi returns `0.367879`. Step-size stability demonstrations
therefore do not show the instability WL does.

### `FindMinimum`/`FindMaximum` take second-derivative steps, wolframscript quasi-Newton

```sh
wolframscript -code 'FindMaximum[Log[x] - x, {x, 3}]'
# FindMaximum::nrnum: The function value -1. - 3.14159 I is not a real number at {x} = {-1.}.
# {-1.3068528194400546, {x -> 2.}}
woxi eval 'FindMaximum[Log[x] - x, {x, 3}]'
# FindMaximum::nrnum: The function value -4.09861 - 3.14159 I is not a real number at {x} = {-3.}.
# {-1.9013877113318902, {x -> 3.}}
```

wolframscript's first step is a unit step along the gradient and later
steps use a secant estimate of the curvature; Woxi's trust-region steps use the
exact second derivative from the start, so the two visit different points
and stop at different ones when a trial point leaves the real domain. Both
end with the same message.

### A fit with zero residual degrees of freedom has no parameter table

```sh
wolframscript -code 'lm = LinearModelFit[{{0, 1}, {1, 0}}, x, x]; Quiet[lm["ParameterTableEntries"]]'
# {{1., Indeterminate, Indeterminate, Indeterminate}, {-1., Indeterminate, Indeterminate, Indeterminate}}
woxi eval 'lm = LinearModelFit[{{0, 1}, {1, 0}}, x, x]; lm["ParameterTableEntries"]'
# FittedModel::elmntav: "ParameterTableEntries" is not an available property.
```

wolframscript divides by the zero degrees of freedom (with `Power::infy`
messages) and reports `Indeterminate` standard errors and statistics; Woxi
does not store the table for such a fit.

### `Style[Column[{Style[…, color], …}], size]` inside `Text` loses the per-item colors

```sh
wolframscript -code 'ExportString[Graphics[Text[Column[{Style["a", Blue], Style["b", Red]}], {0, 0}]], "SVG"]'
woxi eval 'ExportString[Graphics[Text[Column[{Style["a", Blue], Style["b", Red]}], {0, 0}]], "SVG"]'
```

wolframscript draws each line in its own color; Woxi flattens the `Column`
to one multi-line text label, which carries a single fill color.

### Inexact trig `Solve` and complex `ArcTan[x, y]` differ in the last digits

```sh
wolframscript -code 'InputForm[Solve[Sin[b] == 0.5 Cos[b], b]]'
# {{b -> -2.677945044588987}, {b -> 0.4636476090008061}}
woxi eval 'InputForm[Solve[Sin[b] == 0.5 Cos[b], b]]'
# {{b -> -2.6779450445889874}, {b -> 0.4636476090008059}}
wolframscript -code 'InputForm[ArcTan[1.2, 0.5 I]]'
# 0. + 0.44365159750045163*I
woxi eval 'InputForm[ArcTan[1.2, 0.5 I]]'
# 0. + 0.44365159750045147*I
```

The solutions are the same principal values in the same order; Woxi reaches
them through machine roots of the resolvent in `Cos[b]` and
`ArcTan[c, s]`, wolframscript through an evaluation order it does not
document, so a few ulps differ. Complex two-argument `ArcTan` is evaluated
as `-I Log[(x + I y)/Sqrt[x^2 + y^2]]`, which matches wolframscript's
branches but not its last digits.

### `N` evaluates inside `Hold`

```sh
wolframscript -code 'N[Hold[ArcTan[1, 2]]]'
# Hold[ArcTan[1., 2.]]
woxi eval 'N[Hold[ArcTan[1, 2]]]'
# Hold[1.1071487177940904]
```

wolframscript only numericizes the numbers inside a held expression; Woxi
evaluates the numericized calls as well.

### `CountryData[…, {"Shape", {projection, center}}]` coordinates

The shape is drawn from the bundled 1:110m outlines, projected on a unit
sphere with the center given as `{lat, lon}`. wolframscript uses finer
outlines and its own coordinate scale, so point counts and coordinates
differ. Hemispheric projections (`"Orthographic"`) drop the vertices on the
far side instead of clipping the outline at the horizon, and the conic
projections use fixed standard parallels (`"Albers"`) or the center
latitude (`"LambertConic"`, `"Bonne"`).

### Numeric radicals without a shared prime: WL splits some rational bases

`Sqrt[7/3] 5^(1/5)` is `(5^(1/5)*Sqrt[7])/Sqrt[3]` in WL but stays
`Sqrt[7/3]*5^(1/5)` in Woxi, and likewise `(7/3)^(1/3) 5^(1/5)`. WL does not
split `Sqrt[3/7] 5^(1/5)`, `(2/3)^(1/3) 5^(1/5)` or `Sqrt[7/3] 5^(1/5) x`, so
the rule (it seems to depend on the base being above 1 and the product being
purely numeric) is not pinned down. Radicals that share a prime are merged
like WL (`Sqrt[7/3] 3^(1/5)` is `Sqrt[7]/3^(3/10)`).

### `KernelMixtureDistribution` exact `Variance` and display

- `Variance[KernelMixtureDistribution[{1, 2, 4}]]` is
  `(7*(200 + 81*3^(3/5)))/900` in Woxi and the equal
  `(7*(243 + 200*3^(2/5)))/(900*3^(2/5))` in WL, whose bandwidth square keeps
  `3^(2/5)` in the denominator — evaluated alone, WL's own
  `189/(100 3^(2/5))` absorbs the 3 just like Woxi. Interval-rule bandwidths
  (`{1, 2, 3, 4, 5}`) match.
- `CDF[KernelMixtureDistribution[{1, 2, 4}], 3.]` is `0.6550092996714579`
  in Woxi (and in WL's own `N[CDF[…, 3]]`) but `0.6550092996714578` in WL.
- WL's `InputForm` prints the container's tags unquoted
  (`DataDistribution[KernelMixture, {1/3, Gaussian, …}, 1, 3]`); Woxi keeps
  them as strings, like the `"Empirical"` and `"Histogram"` containers.


### Weierstrass functions at machine precision: last digits and imaginary noise

Woxi evaluates `WeierstrassZeta`, `WeierstrassSigma` and complex
`WeierstrassP`/`WeierstrassPPrime` through the lattice's theta function; the
values agree with WL to about 14 significant digits, not to the last bit.
For real arguments WL attaches a rounding-noise imaginary part
(`WeierstrassZeta[1.5, {1., 2.}]` is `0.49214540663758793 +
4.6454696025598575*^-17*I`), where Woxi returns the real `0.492145406637588`.

### `ButterworthFilterModel`: exact highpass and bandpass normalization

The exact highpass and band filters are the same transfer functions as WL's
but scaled differently: `ButterworthFilterModel[{"Bandpass", 2, {1/3, 1}}]`
is `((4 s^2)/9)/((1/3 + …)(1/3 + …))` in Woxi and `(4 s^2)/((1 + … + 3 s^2)
(1 + … + 3 s^2))` in WL, which clears each factor's denominators (and for a
highpass multiplies each factor by a unit). Lowpass models, machine-number
models and the filtered values match. `ToDiscreteTimeModel` of a machine
model agrees with WL to the last one or two digits.

### `Short` only truncates integers

`Short[expr]` / `Short[expr, n]` on a list, sum or other compound
expression is returned unchanged instead of eliding the middle as
`<<k>>`, so `Panel[Short[Range[100]]]` in a `Manipulate` shows every
element. Only the digits of an over-long integer are shortened
(`shorten_for_display` in `src/functions/graphics.rs`).

## ImageRotate: exact pixel-corner ties at an arbitrary angle

`ImageRotate` at an angle that is not a right angle samples the source pixel
under each output pixel center. When that point falls exactly on a source
pixel corner (the canvas center of an even-sized image on an odd canvas),
wolframscript's choice depends on its transform's rounding noise:
`ImageRotate[Image[{{1, 0}, {0, 1}}, "Byte"], 1]` has a `0` in the center,
Woxi takes the lower-right pixel (`1`). At `Pi/4` both pick the lower-right.

## Exact `Eigenvectors` with quadratic-surd components: unreduced form

```sh
wolframscript -code 'Eigenvectors[{{0, 0, 1, 0}, {1, 0, 1, 0}, {1, 1, 0, 0}, {1, 1, 0, 0}}]'
# {{-((-1 - Sqrt[5])/(3 + Sqrt[5])), 1, 1, 1}, {-1, 0, 1, 1}, {-((1 - Sqrt[5])/(-3 + Sqrt[5])), 1, 1, 1}, {0, 0, 0, 1}}
woxi eval 'Eigenvectors[{{0, 0, 1, 0}, {1, 0, 1, 0}, {1, 1, 0, 0}, {1, 1, 0, 0}}]'
# {{(7 + 3*Sqrt[5])/(11 + 5*Sqrt[5]), 1, 1, 1}, {-1, 0, 1, 1}, {(7 - 3*Sqrt[5])/(11 - 5*Sqrt[5]), 1, 1, 1}, {0, 0, 0, 1}}
```

The values are equal, but the elimination leaves a different quotient, so
`N` of the two differs in the last digits.

### A name repeated across list arguments is not checked for equality

```wolfram
h[{a_}, {a_}] := a;
h[{1}, {2}]
# Woxi:         1
# wolframscript: h[{1}, {2}]
```

List argument patterns are decomposed into per-element accessors, which
bind each name independently, so the repeated `a` never has to agree
(nested calls such as `f[g[i_], g[i_]]` are checked correctly).

## SparseArray: internal entry order of sums, `Select` keeping sparsity

- `Plus @@ SparseArray[{{1, 2}, {0, 5}}]` equals wolframscript's value, but
  wolframscript stores the sum's entries in a different order
  (`{{2}, {1}}` with values `{7, 1}`, Woxi `{{1}, {2}}` with `{1, 7}`), so the
  `InputForm`s differ.
- `Select[sparse, pred]` returns a dense list; wolframscript keeps a
  SparseArray when the background passes `pred`.
- `Fold`, `FoldList`, `Sort` and `Union` of a SparseArray emit `::normal` and
  stay unevaluated in wolframscript; Woxi does not reject them.

## DualLinearProgramming with `Method -> "InteriorPoint"`

wolframscript's interior-point solution carries solver noise
(`{1.0000000003499416, 1.0000000000555387}` for an optimum of `{1, 1}`);
Woxi solves exactly and converts, giving `{1., 1.}`.

## A conditional `:=` after a `=` value keeps the `=` value

wolframscript drops a symbol's `Set` value when a conditional own value is
added (`w = 5; w := {1} /; c == 1` leaves only the conditional rule, so `w`
stays `w` when the test fails), but keeps an unconditional `:=` value as the
fallback. Woxi does not record whether a symbol's value came from `=` or
`:=`, so it keeps either one as the fallback (`w` evaluates to `5`).

## Transcendental `Root[{f, x0}]` objects

- wolframscript stores `x0` as an arbitrary-precision number of about 20
  digits (`1.7292555589818595724706451954508223956`20.53`); Woxi keeps the
  correctly rounded machine number (`1.7292555589818597`).
- For an equation with negative exponents wolframscript first rewrites `f`
  (`2/2^t + 2/3^t == 1` gives `-2 - 2*E^(Log[2]*#1 - Log[3]*#1) +
  E^(-(Log[3]*#1) + (Log[2] + Log[3])*#1) &`); Woxi uses `lhs - rhs`
  (`-1 + 2^(1 - #1) + 2/3^#1 &`). The roots agree.
- `Reduce[f[z] == 0 && Abs[z] < r, z]` for a transcendental entire `f`
  lists the zeros in the disk (found by the argument principle) as
  `Root[{f, z0}]` with a complex machine `z0`, ordered by real, then
  imaginary part. wolframscript clears denominators in `f`
  (`-2*Sin[#1] + #1 &` for `Sin[z] == z/2`) and writes `z0` with its
  precision (``1.895…`11.4``).
- A lower bound (`Exp[z] == 1 && 7 < Abs[z]`) leaves infinitely many zeros;
  Woxi answers `False` instead of the periodic family outside the disk.
- `Root::invrt` is reported when the refined root is more than 10^-6
  (relative) away from `x0`; wolframscript's exact threshold is somewhere
  between 1.6*10^-7 and 4.8*10^-6 for the cases probed.

## FindGeometricTransform: last digits and noisy perspective fits

The transforms agree with wolframscript to about 1e-9, but not in the last
digits (wolframscript's exact-fit error is `2.29*^-15` where Woxi's is a
different tiny number). With more than four noisy plane points the
default (perspective) fit is Woxi's linear least-squares homography, which
need not be the minimizer wolframscript reports.

## Bates, Davis and Fisher z distributions

- The linear `1 - x` term of an upper `CDF[BatesDistribution[…]]` piece is
  written `c (-1 + x)` by Woxi; wolframscript does so for
  `BatesDistribution[4]` and `BatesDistribution[3, {-1, 2}]` but writes
  `-(4*(1 - x))/9` for `BatesDistribution[2, {-1, 2}]`.
- `BatesDistribution` with a symbolic `n` or interval keeps PDF/CDF
  unevaluated (wolframscript does the same for symbolic `n`, but gives a
  form for a symbolic interval with numeric `n`).
- `Quantile[DavisDistribution[…], p]` stays unevaluated: its CDF has no
  closed form (wolframscript leaves the symbolic CDF too, but inverts it
  numerically).
- In `Mean[FisherZDistribution[n, m]]` Woxi orders the factor
  `n^2*(m/n)^(n/2)`; wolframscript writes `(m/n)^(n/2)*n^2`.
- Numeric PDF/CDF/Quantile values can differ in the last digit.


## Maximize of `(1 - x)/(Log[1/x] + 1)` on `[0, 1]` is numeric, not `ProductLog`

```sh
wolframscript -code 'Maximize[{(1 - x)/(Log[x^(-1)] + 1), 0 <= x <= 1}, x]'
# {(1 - E^(2 + ProductLog[-1, -E^(-2)]))/(-1 - ProductLog[-1, -E^(-2)]), {x -> E^(2 + ProductLog[-1, -E^(-2)])}}
woxi eval 'Maximize[{(1 - x)/(Log[x^(-1)] + 1), 0 <= x <= 1}, x]'
# {0.3178444328993727, {x -> 0.31784443289937303}}
```

The critical point solves `Log[1/x] + x == 0`-type equations that Woxi's
Solve does not invert to `ProductLog`, so the optimizer falls back to Newton.

## `RegionConvert[…, "Implicit"]` of a parallelogram is not reduced

```sh
wolframscript -code 'RegionConvert[Parallelogram[{1, 2}, {{1, 0}, {1, 1}}], "Implicit"] /. {\[FormalX] -> x, \[FormalY] -> y}'
# ImplicitRegion[x <= y && 1 + x >= y && Inequality[2, LessEqual, y, LessEqual, 3], {x, y}]
woxi eval 'RegionConvert[Parallelogram[{1, 2}, {{1, 0}, {1, 1}}], "Implicit"] /. {\[FormalX] -> x, \[FormalY] -> y}'
# ImplicitRegion[0 <= 1 + x - y <= 1 && 0 <= -2 + y <= 1, {x, y}]
```

Woxi bounds the parallelogram's coordinates `t = Inverse[{v1, v2}ᵀ] . (x - o)`
between 0 and 1. wolframscript reduces that system further for some vectors and
leaves it as is for others (`Parallelogram[{0, 0}, {{-1, -1}, {-1, 0}}]` gives
the same `0 <= -y <= 1 && 0 <= -x + y <= 1` in both). The regions are equal.
Only boxes, balls (round or axis-aligned ellipsoids) and parallelepipeds are
converted; other regions stay unevaluated.

## `CanonicalGraph` of a highly symmetric graph labels differently

```sh
wolframscript -code 'EdgeList[CanonicalGraph[PetersenGraph[]]][[;; 3]]'
# {1 <-> 3, 1 <-> 4, 1 <-> 7}
woxi eval 'EdgeList[CanonicalGraph[PetersenGraph[]]][[;; 3]]'
# {1 <-> 2, 1 <-> 3, 1 <-> 4}
```

Woxi orders vertices by their refined degree coloring and settles the ties
left over with the lexicographically smallest edge list. That reproduces
wolframscript's labels for graphs that degree refinement separates (paths,
stars, trees, cycles, complete bipartite graphs) but not for vertex-transitive
ones, where wolframscript's tie-breaking rule is unknown. Isomorphic graphs
still come out identical in Woxi.

## Generalized eigenvectors with a singular `b` can differ in sign

```sh
wolframscript -code 'Eigensystem[{{{1., 0}, {0, 2.}}, {{1., 0}, {0, 0}}}]'
# {{Infinity, 1.}, {{0., 1.}, {1., 0.}}}
woxi eval 'Eigensystem[{{{1., 0}, {0, 2.}}, {{1., 0}, {0, 0}}}]'
# {{Infinity, 1.}, {{0., -1.}, {-1., 0.}}}
```

With `b` singular Woxi takes the eigenpairs of `Inverse[a] . b` and inverts
the eigenvalues (`Infinity` for its zero ones). The eigenvalues agree, but the
vectors keep that reduced problem's sign choice and the finite eigenvalues can
differ in the last bit.

## Text with a Row of Style-sized labels

- `Graphics[Text[Row[{Style["12", Bold, 54], …}], pos]]` draws the row at the
  default font size: the `Style` sizes inside a `Row` passed to `Text` are
  not applied, so a barcode's printed digits come out much smaller than in
  wolframscript.

## Parameter sweep 3 (special functions & calculus): unverified forms

These argument forms are documented on the reference pages, but their exact
wolframscript output could not be confirmed (the pages render outputs only as
images), so they are not implemented yet:

- `D[AngerJ[ν, μ, x], x]` / `D[WeberE[ν, μ, x], x]` stay as
  `Derivative[0, 0, 1][AngerJ][ν, μ, x]`. From the integral definition the
  derivative is `WeberE[ν, 1 + μ, x]/2` (and `-AngerJ[ν, 1 + μ, x]/2`), which
  also equals `(AngerJ[-1 + ν, μ, x] - AngerJ[1 + ν, μ, x])/2`; which form
  wolframscript prints is unknown. The 2-argument `D[AngerJ[ν, x], x]` is
  likewise left as `Derivative[0, 1][AngerJ][ν, x]`. Whether `AngerJ[ν, 0, z]`
  auto-reduces to `AngerJ[ν, z]` is also unverified (Woxi keeps it).
- The 3-argument `AngerJ`/`WeberE` are evaluated numerically only for
  μ > -1, where the defining integral converges; wolframscript continues
  analytically to μ ≤ -1.
- `Wronskian[eqn, y, x]` (e.g. `Wronskian[y''[x] - x y[x] == 0, y, x]`): by
  Abel's identity the answer is `C Exp[-∫ p]`, and the reference page says the
  result agrees with the explicit-basis Wronskian only "except for a
  constant", but which constant wolframscript picks is unconfirmed.
- `CircleThrough[pts, q]` / `CircleThrough[pts, q, r]` with points that are not
  all at distance `r` from `q` stay unevaluated; wolframscript's behavior
  there is unverified.

## Parameter sweep 4 (ODEs & calculus): open items

Outputs confirmed from the reference pages, not yet matched:

- `DSolve` of a linear system with a symbolic coefficient
  (`{y'[x] == y[x] - a z[x], z'[x] == y[x] - z[x], y[0] == 1, z[0] == 4}`)
  and with rational-function coefficients (the Bessel-type
  `{y' == -4 y/x + 4 z/x, z' == (4/x - x/4) y - 4 z/x}`) stay unevaluated:
  the system solver works in machine floats. WL gives closed forms in
  `Sqrt[1 - a]` and in `BesselJ[4, x]/x^4`, `BesselY[4, x]/x^4`.
- `Limit[RealAbs[x] Tan[y]^2, {x -> 0, y -> Pi/2}]` (y first) stays
  unevaluated; WL gives `Infinity`. The inner `Limit[c Tan[y]^2, y -> Pi/2]`
  with a symbolic factor `c` does not resolve.
- `Integrate[Sqrt[x] Sqrt[1 + x], x]` (WL:
  `(Sqrt[x] Sqrt[1 + x] (1 + 2 x) - ArcTanh[1/Sqrt[x/(1 + x)]])/4`),
  `Integrate[Sqrt[x] Sqrt[1 + x] Sqrt[2 + x], x]` (an `EllipticE` form) and
  `Integrate[BesselJ[2, x]/(1 + x^2), {x, 0, Infinity}]` (WL:
  `(2 - 3 Pi BesselI[2, 1] + 3 Pi StruveL[2, 1])/6`) stay unevaluated.
- `FunctionDomain` in several variables handles only nonzero denominators;
  `FunctionDomain[Beta[a, Sqrt[x]], {a, x}]` and the `Complexes` form
  `FunctionDomain[BesselJ[x, 1 + Gamma[y]], {x, y}, Complexes]` stay
  unevaluated.
- The divergent `NIntegrate[BesselJ[3, y]/x + 1, {x, 0, 5}, {y, 0, 5}]`
  does not return; the reference page's 1.9431 is the integral of
  `BesselJ[3, y]/(x + 1)`, which Woxi does compute. Likewise its
  `{2., -1., -5.}` is for `Log[y]/x^(4/5)`.
- Nested `NSum[(-1)^n (2/n)^k/k^2, {n, 2, Infinity}, {k, 1, Infinity}]` is
  right (1.14434) but takes ~5 s.
- `Integrate[Sinh[x] Cosh[x], x]` gives `Cosh[x]^2/2`; WL's form is
  unverified.

## Parameter sweep 4 (distributions): known divergences and unverified forms

`Probability` of a compound event in one variable now splits the real line
into the intervals where the event holds and measures them through the CDF
(and `Reduce` decides such events the same way). The values agree with the
reference pages; some printed forms do not:

```sh
wolframscript -code 'Probability[x^2 > 3 || Abs[x] < 1, x \[Distributed] ExponentialDistribution[λ]]'
# -E^(-Sqrt[3] λ) (-1 - E^(Sqrt[3] λ) + E^(Sqrt[3] λ) Cosh[λ] - E^(Sqrt[3] λ) Sinh[λ])
woxi eval 'Probability[x^2 > 3 || Abs[x] < 1, x \[Distributed] ExponentialDistribution[λ]]'
# 1 - E^(-λ) + E^(-(Sqrt[3]*λ))
```

- The same for `Probability[(x^2 < 5 && 2 x + 3 < 5) || x^3 + x > 11,
  x \[Distributed] ExponentialDistribution[2]]`: wolframscript prints
  `1 - E^-2 + E^-2 Root[-11 + #1 + #1^3 &, 1, 0]`, Woxi the `Together`ed
  quotient of the same value.
- Wolfram keeps `-(5 + Sqrt[21])/(2 Sqrt[2])` with the minus outside the sum,
  Woxi distributes it to `(-5 - Sqrt[21])/(2*Sqrt[2])`. The two evaluate to
  the same Woxi expression, so the `Probability` results compare `===`.
- A discrete distribution with a symbolic parameter keeps the CDF's
  regularized form: `Probability[x <= 3, x \[Distributed] PoissonDistribution[μ]]`
  is `GammaRegularized[4, μ]` in Woxi, `(1/6) E^-μ (6 + 6 μ + 3 μ^2 + μ^3)` in
  wolframscript, and `Probability[2 < x < 9, x \[Distributed]
  BinomialDistribution[10, p]]` stays in `BetaRegularized` form.

Not implemented, because the exact output could not be confirmed (the
reference pages only plot them):

- `PDF`/`CDF` of `TruncatedDistribution[{2, 3}, TriangularDistribution[{1, 4}]]`
  and of `ProductDistribution[TriangularDistribution[{2, 4}],
  TriangularDistribution[{1, 7}]]` at symbolic points (multi-piece
  `Piecewise` bases), `PDF[CensoredDistribution[…], x]` of a continuous base,
  and `CDF[CensoredDistribution[{a, b}, d], x]` for a finite `b > a` (only the
  documented `{a, ∞}` and `{a, a}` shapes are produced).
- `RandomVariate[QuantityDistribution[…], n]`: wolframscript returns a
  `QuantityArray[StructuredArray`StructuredData[…]]`, which Woxi does not
  implement; the single-variate form works.
- Other families with `Quantity` parameters (`LaplaceDistribution`,
  `GammaDistribution`, rate parameters such as `ExponentialDistribution`'s):
  only `NormalDistribution`, `UniformDistribution`, `WeibullDistribution`,
  `ParetoDistribution` and `RayleighDistribution` are documented to become a
  `QuantityDistribution`.
- `Covariance[MultivariateHypergeometricDistribution[…]]`: its documented
  diagonal is written `n (-n + m1 + m2) (-m2^2 + m2 (m1 + m2))/…`, unlike the
  `Variance` form, so the construction rule is unclear.

## `AlphabeticSort` options and most languages are not implemented

- `AlphabeticSort[list, lang]` knows only `"English"`, `"Swedish"` and
  `"Spanish"`; any other language (and a language entity or the `Language`
  option) stays unevaluated.
- `IgnoreCase`, `IgnoreDiacritics`, `IgnorePunctuation` and `CaseOrdering` are
  not implemented: how wolframscript orders elements that compare equal
  under `IgnoreCase -> True` (e.g. `{"b", "A", "a", "B"}`) is unverified.
- The default collation is a simplified Unicode collation (letters compared
  accent- and case-blind, then by accent, then lower case first; `æ` as
  `ae`). Its treatment of punctuation, digits and `æ` in English
  (`{"Encyclopaedia", "Encyclopædia", "Encyclopedia"}` in Woxi) is
  unverified against wolframscript.

## Template options not implemented

- `TemplateSlot[…, "DefaultValue" -> v]` is not used for a missing slot.
- `InsertionFunction -> "json"` (a format name rather than a function) is not
  supported.
- `Attributes[TemplateIf]` still reports `{Protected}` although Woxi holds its
  arguments (wolframscript's attribute list is unverified).

## Special functions (parameter sweep, round 4)

Confirmed against the Wolfram reference pages, not fixed:

- `Series[f, {x, Infinity, n}]` for `LegendreP[1/2, x]`,
  `ChebyshevT[1/3, x]` and `LaguerreL[1/2, x]` returns wolframscript's
  asymptotic expansion. Woxi leaves these calls unevaluated, since it no
  longer returns a Taylor series with coefficients at `Infinity`.
- The expansions of the Bessel functions at `Infinity` differ in form:
    - `BesselY` of an integer order has coefficients such as
      `(9*(-1)^(1/4))/(128*Sqrt[2*Pi])` from the third term on, or with a
      scaled argument, where Woxi keeps the form of the first two,
      `(9/256 + (9*I)/256)/Sqrt[Pi]`.
    - `BesselK[a, x]` has `((-1 + 4*a^2)*Sqrt[Pi/2])/8`, which Woxi orders
      `(Sqrt[Pi/2]*(-1 + 4*a^2))/8`: `Sqrt[Pi/2]*(1 + a)` is
      `(1 + a)*Sqrt[Pi/2]` in wolframscript.
    - A symbolic, negative or shifted argument (`BesselJ[0, a x]`,
      `BesselY[0, -x]`, `BesselJ[0, 1 + x]`), powers and quotients
      (`BesselK[0, x]^2`, `BesselK[0, x]/BesselI[0, x]`), the order `-1`,
      and `x -> Infinity` stay unevaluated.
- `Series[(x + Sin[x])/x, {x, Infinity, n}]` and
  `Series[(1 + x) Sin[x]/x^2, {x, Infinity, n}]` give the argument of `Sin`
  to one order more in wolframscript.
- `ZetaZero[k, t]` (the `k`th zero above height `t`, or below it for a
  negative `k`) is not implemented: `ZetaZero[-1, 5.6]` and
  `ZetaZero[-2, 15.]` are `0.5 - 14.1347 I` in wolframscript.
- `BetaRegularized[0, 0, 0]` is `Indeterminate` in wolframscript; Woxi leaves
  it unevaluated (the value at `z = a = 0` for other `b` is unverified).
- Machine `Fibonacci[ν, x]` uses the closed form in f64 arithmetic, as the
  one-argument form does (which matches wolframscript's
  `Fibonacci[-0.5] = 0.35157758425414287`, one ulp from correct rounding);
  wolframscript's last digit for `Fibonacci[5.8, 3]` (`283.483` on the
  reference page) is unverified.

## Parameter sweep 4 (options): confirmed but not implemented

The reference pages give these outputs; Woxi does not produce them yet.

- `PolynomialMod[x^2, 2 x - 1, CoefficientDomain -> Integers]` is `x^2`
  (integer coefficients are not inverted); Woxi leaves the call unevaluated.
  How a partial reduction proceeds when the leading coefficient does not
  divide (e.g. `3 x^2` modulo `2 x - 1`) is unverified.
- `DiscreteLimit[E^(a n), n -> ∞, Assumptions -> a > 0]` is `∞` (`0` for
  `a < 0`), and `DiscreteLimit[y^n, n -> ∞, GenerateConditions -> False]` is
  `∞`. Without options wolframscript gives
  `ConditionalExpression[Infinity, a > 0]` /
  `ConditionalExpression[Infinity, Log[y] > 0]`; Woxi gives `E^(a*Infinity)`
  and `y^Infinity`.
- `Roots[x^2 - a x + 2 == 0, x, Using -> Roots[a^2 - 5 == 0, a]]` gives the
  roots for each value of `a`, as `((x == … || x == …) && a == -Sqrt[5]) ||
  ((…) && a == Sqrt[5])`; Woxi leaves the call unevaluated.
- `RankDecomposition[m, Tolerance -> t]` of a machine matrix: wolframscript
  factors a machine matrix with an orthogonal (QR-like) first factor, not as
  pivot columns times the row-reduced form, so Woxi's machine result differs
  even without `Tolerance`; the option stays unevaluated.
- `GeneralizedLinearModelFit` / `LogitModelFit` with `Weights`: the
  likelihood-based properties (`LogLikelihood`, `AIC`, `BIC`,
  `NullDeviance`) are left out, since wolframscript's weighted likelihood
  is unverified. `WorkingPrecision` other than `MachinePrecision` stays
  unevaluated.
- `Together[…, Extension -> …]` leaves the reduced denominator factored over
  the field (verified for the reference examples); `Cancel` gives it expanded,
  and which form `Cancel` uses when the denominator does not cancel completely
  is unverified.

## Parameter sweep 5 (simplification): confirmed but not implemented

The reference pages give these outputs; Woxi does not produce them yet.

- Number-theoretic bounds under `FullSimplify` are `True` in Wolfram and stay
  unevaluated: `Prime[n] > n Log[n]` for a positive integer `n`,
  `EulerPhi[n] >= Sqrt[n]` for `n > 6`, `DivisorSigma[0, n] < EulerPhi[n]`
  for `n > 30`, and `DivisorSigma[1, 2^(p - 1) (2^p - 1)]` with
  `2^p - 1 ∈ Primes`.
- `ComplexExpand` of `ArcSin`, `ArcCos`, `ArcSec`, `ArcSinh`, `ArcCosh` and
  `ArcCsch` of `x + I y`: Wolfram goes through the logarithmic form and keeps
  `Log[Sqrt[…]]` with the polar form of the inner square root; the exact
  arrangement is not recoverable from the reference pages' text, so only
  `ArcTan`, `ArcTanh` and fractional powers expand.
- `ComplexExpand[Haversine[x + I y]]` is
  `I Im[Haversine[x + I y]] + Re[Haversine[x + I y]]`; Woxi returns the input.
- `FunctionExpand[TukeyWindow[x]]` (and `TukeyWindow[x, α]`) is a `Piecewise`
  with conditions such as `-(1/3) - 2*x <= 0`; Woxi leaves it unexpanded.
- `FunctionExpand[PascalBinomial[0, m]]` is `Sin[m Pi]/(m Pi)`; Woxi leaves it
  unexpanded.

## String functions on a circular `BioSequence` across the wrap point

String functions accept linear `"DNA"`/`"RNA"` and circular
`"CircularDNA"`/`"CircularRNA"` sequences, but `StringReplace` and
`StringDelete` stay unevaluated on a circular sequence when a match wraps
around from the last letter to the first, because the rotation Wolfram picks
for the result is not recoverable from the documented examples:

```sh
wolframscript -code 'StringReplace[BioSequence["CircularDNA", "GTTGGCTTG"], "GGN" -> "A"]'
# BioSequence["CircularDNA", "TATAT"]
wolframscript -code 'StringDelete[BioSequence["CircularDNA", "CTGGCGGTGGYGG"], "GGY"]'
# BioSequence["CircularDNA", "T"]
```

Peptide sequences (and their degenerate letters `B`, `Z`, `J`, `X`) and the
other string functions on circular sequences (`StringStartsQ`, `StringSplit`,
`StringReverse`, …) are not handled either.

## Parameter sweep 5 (performance): still slow or not implemented

These reference-page examples still time out or diverge in Woxi:

- `PrimePi[10^15]`: prime counting uses Lucy's O(n^(3/4)) method up to
  10^14 (`PrimePi[10^13]` takes ~9 s in release); a Meissel–Lehmer/LMO
  algorithm is needed for 10^15 and beyond.
- `Expand[(x + y + z)^1000] // Length` gives the right `501501` but takes
  ~11 s: the multinomial expansion itself is quick, building and evaluating
  half a million big-coefficient `Times` terms is not.
- `MaxMemoryUsed[expr]` reports Woxi's own peak growth (about ten times
  wolframscript's `80000208` for `Range[10^7]`, since every element is a full
  expression node).
- `FiniteField` is not implemented, so `MatrixPower`/`LinearSolve` over
  `FiniteField[29, 4]` stay symbolic.
- `NSolve`/`Solve`/`FindInstance` with `MaxRoots` on degree-10^6 polynomials,
  real-root isolation of sparse degree-10^6 polynomials over `Reals`, the
  slow `FindInstance` examples, `Resolve[Exists[…], Integers]` of a
  four-variable knapsack equation, `ReliefPlot` of a 301×301 table and
  `Plot3D`/`Graphics3D` with `Texture` are not addressed.
## Parameter sweep 5 (options): known divergences and open items

- `NSum[1/((k - 20)^2 + 1), {k, 0, ∞}]` is `3.09286` in wolframscript: with
  the default 15 leading terms its tail extrapolation misses the bump at
  `k = 20`, which `NSumTerms -> 30` fixes (`3.10462`). Woxi sums accurately
  either way and gives `3.10462` for both. Likewise
  `NProduct[1 + 1/(1 + (k - 20)^2), {k, 0, ∞}]` is `12.8567` in
  wolframscript (default `NProductFactors`) and `12.9013` in Woxi.
  **Not reproducible** without Wolfram's extrapolation internals.
- `JoinAcross` with the `"Right"` and `"Outer"` join specifications: the
  order and padding of unmatched rows is unverified, so the calls stay
  unevaluated (`"Inner"` and `"Left"` are implemented).
- `RenameFile[a, b]` onto an existing `b` (and `RenameFile[a, b,
  OverwriteTarget -> False]`) fails as documented ("file2 must not exist");
  the message text (`RenameFile::eexist` / `RenameFile::filex`) is inferred
  from `CopyFile`'s and unverified.
- The options of `Trace` (`TraceAbove`, `TraceDepth`, …) are not implemented.
- `FindMinimumCostFlow` (and its `EdgeCost` / `EdgeCapacity` options) is not
  implemented.
## Wavelets (parameter sweep, round 5)

### `DiscreteWaveletPacketTransform` of odd-length data pads differently

For an odd-length input the reference page shows the last coarse/detail pair
built from the final sample and a zero, while Woxi's `"Periodic"` padding
wraps around to the first sample:

```sh
wolframscript -code 'Normal[DiscreteWaveletPacketTransform[Range[5]]]'
# {{0} -> {2.12132, 4.94975, 3.53553}, {1} -> {-0.707107, -0.707107, 3.53553},
#  {0, 0} -> {5., 2.5}, {0, 1} -> {-2., 2.5}, {1, 0} -> {-1., 2.5}, {1, 1} -> {-1.2116883882008518`*^-16, 2.5}}
woxi eval 'Normal[DiscreteWaveletPacketTransform[Range[5]]]'
# (rounded) {{0} -> {2.12132, 4.94975, 4.24264}, {1} -> {-0.707107, -0.707107, 2.82843},
#  {0, 0} -> {5., 4.5}, {0, 1} -> {-2., 1.5}, {1, 0} -> {-1., 1.5}, {1, 1} -> {0., 2.5}}
```

How Wolfram extends odd-length data for the other filter lengths is not
recoverable from the page, so it is not implemented.

### Unverified wavelet forms

- The default `n` of `"SmoothGarrote"` (`x^(2n+1)/(x^(2n) + δ^(2n))`) is
  not stated on the reference page; Woxi uses `n = 1`.
- `"SURE"`/`"SUREShrink"` use the page's `surethreshold` formula on the finest
  detail coefficients. `"SURELevel"`, `"SUREHybrid"`, `"GCV"`, `"GCVLevel"`
  and `"FDR"` are not implemented (no reproducible values on the page).
- `WaveletPhi`/`WaveletPsi` of `BattleLemarieWavelet[n, lim]` with a symbolic
  argument stay unevaluated; Wolfram returns a `Piecewise` of an
  `InterpolatingFunction`.

## `DiscreteAsymptotic` (parameter sweep, round 5)

Confirmed against the `DiscreteAsymptotic` reference page, not fixed; Woxi
leaves these unevaluated:

- `DiscreteAsymptotic[QPolyGamma[2, n], n -> Infinity]` is `Log[n]/2`
  (`QPolyGamma` itself is not implemented).
- `DiscreteAsymptotic[StirlingS1[n, 2], n -> Infinity]` is
  `(-1 + n)! Log[n]` on the page, without the `(-1)^n` sign of the signed
  Stirling numbers; `StirlingS2[n, 2]` gives a long saddle-point form in
  `ProductLog[E^(1/2) (-1 - n)/2]`.
- `DifferenceRoot` sequences and `Inactive[RSolveValue][…]` (the reference
  page gives e.g. `2 E^(-2 n) n^(-1 + 2 n) Pi` for
  `y[n + 1] == n^2 y[n], y[1] == 1`), `Inactive[InverseZTransform][…]`
  (a `Root[-1 - 6 #1 + 6 #1^3 &, 2]` form), and the numeric
  `Sum[Binomial[n, k]^3, {k, 0., n}]`.
- Expansion points other than `Infinity`:
  `DiscreteAsymptotic[Inactive[Sum][1/(k^2 + a), {k, 0, Infinity}], a -> 0]`
  is `1/a`.
- `SeriesTermGoal -> m` (or `{n, Infinity, m}`) with `m > 1` is only
  implemented for a constant times `Gamma`, `Factorial` or `Pochhammer`
  of `n + c` (the Stirling series); other sequences stay unevaluated.
- Terms of equal growth are added as they are
  (`LucasL[n] + Fibonacci[n]` gives `GoldenRatio^n/Sqrt[5] + GoldenRatio^n`),
  and several exponentials with rational bases are merged into one
  (`2^n 3^n` gives `6^n`, as `4^n/(1 + 2^n)` gives `2^n` on the page);
  wolframscript's form for these is unverified.

## Special functions (parameter sweep, round 5)

Verified against the reference pages, not fixed:

- Inverse Jacobi functions with complex arguments: `InverseJacobiNC[0.2 - 0.3 I, 0.1 + 0.5 I]`
  is `0.0756637 + 1.88568 I` in WL, `InverseJacobiNS[0.2 + I, 0.1 - 0.3 I]`
  `-0.948949 + 3.22127 I` and `InverseJacobiDS[0.2 + I, 0.1 - 0.3 I]`
  `2.15012 + 2.89165 I`. Woxi returns other valid inverses (`ns(u) = z` holds):
  `NS` differs by the period `2 i K'`, and WL's choice of representative for
  these three is not recoverable from the page. The other nine functions match
  the page's complex examples.
- Complex arbitrary-precision values are not implemented for the elliptic
  core: `N[EllipticF[12/5, 3], 50]` (complex) and
  `InverseJacobiDN[1/2, 0.5`32]` (complex, precision-tracked) come back as
  machine numbers. Real values (`N[InverseJacobiCD[1/2, 1/2], 50]`,
  `N[EllipticK[1/3], 50]`) and the real-axis `InverseJacobiDN`/`ND` values
  (`K + i y`, `i y`) are arbitrary precision.
- `CoulombG`/`CoulombH1`/`CoulombH2` at a half-integer order
  (`N[CoulombG[1/2, 7, 1]]` is `1.4449801769045936*^6`) stay unevaluated: there
  the reflection formula is 0/0 and the limit needs extra precision. Integer
  orders use the outgoing-wave (`WhittakerW`) form, accurate only to ~1e-9
  (`CoulombG[3, 0.12, 7.]` is `-1.0693069242936613` vs WL `-1.06930692292444`),
  and only for real arguments: `CoulombH2[3, 4 + I, 0.8]` stays unevaluated.
  No Coulomb function evaluates to arbitrary precision (`N[CoulombH1[3, 2, 5], 25]`).
- `CosDegrees[90 - x]` is `SinDegrees[x]` in WL; Woxi keeps it, as
  `90 Degree` does not reduce to `Pi/2`.
- Arbitrary-precision `Coth[Around[...]]`-style uncertainties are machine only;
  `Coth[Around[Sqrt[3], 0.1]]` differs from WL in the last two digits of the
  uncertainty.

## Parameter sweep 5 (long tail): known divergences and unverified forms

The four-parameter `GompertzMakehamDistribution` CDF has the right value, but
its exponent prints with the terms in a different order (Woxi's `Plus`
ordering puts `-(t θ λ ξ)` before `(1 - E^(t λ)) ξ`):

```sh
wolframscript -code 'CDF[GompertzMakehamDistribution[λ, ξ, θ, α], t]'
# Piecewise[{{1 - E^((1 - E^(t*λ))*ξ - t*θ*λ*ξ - t^2*α*λ^2*ξ), t >= 0}}, 0]
woxi eval 'CDF[GompertzMakehamDistribution[λ, ξ, θ, α], t]'
# Piecewise[{{1 - E^(-(t*θ*λ*ξ) - t^2*α*λ^2*ξ + (1 - E^(t*λ))*ξ), t >= 0}}, 0]
```

`RegionCentroid` of a multi-segment `Line` gives the right value, but
wolframscript reduces the y coordinate to `1/2` while Woxi leaves the quotient
(how Wolfram simplifies here is unclear, since it keeps the x quotient):

```sh
wolframscript -code 'RegionCentroid[Line[{{0, 0}, {1, 1}, {1, 0}}]]'
# {(1 + 1/Sqrt[2])/(1 + Sqrt[2]), 1/2}
woxi eval 'RegionCentroid[Line[{{0, 0}, {1, 1}, {1, 0}}]]'
# {(1 + 1/Sqrt[2])/(1 + Sqrt[2]), (1/2 + 1/Sqrt[2])/(1 + Sqrt[2])}
```

`FindPeaks` sometimes reports a peak on the first element at position `1/2`
rather than `1`, for reasons the reference pages do not show
(`FindPeaks[{2, 1, 3, 5, 6, 6, 4, 3, 2, 4, 7, 2, 3, 4, 3, 2}, 0, 0]` starts
with `{1/2, 2}` but the 16-element `FindPeaks[…, 0]` with a final `…, 2, 2, 1}`
starts with `{1, 2}`). Woxi always reports `{1, 2}`.

Not implemented, because the exact output could not be confirmed or the
machinery is missing:

- `PeakDetect`/`FindPeaks` at the default or a non-zero scale with three or
  four arguments, with `Quantity` data or thresholds, with
  `Padding -> "Fixed"` and other non-constant paddings, and `FindPeaks` with
  `InterpolationOrder`: they need the scale-space tracking pass. Also the
  default-scale `PeakDetect[{2, 1, 6, 5, 7, 4}]` is `{0, 0, 0, 0, 1, 0}` in
  wolframscript but `{1, 0, 1, 0, 1, 0}` in Woxi.
- `CategoricalDistribution` `"ProbabilityTable"` (needs `Dataset`),
  `"ProbabilityPlot"` and `"NEntropy"`, `Probability`/`Expectation` over a
  categorical distribution, `MarginalDistribution` of a uniform categorical
  distribution, and the class order of an unsorted list of rules (rules are
  sorted per variable, as the Titanic counts example shows).
- `CDF[InverseGaussianDistribution[μ, λ, θ], x]` and the moments of the
  four-parameter `GompertzMakehamDistribution` (no closed forms; both stay
  unevaluated). `N[Mean[GompertzMakehamDistribution[E, 1, 3, 2]]]` is
  `0.0748474` in wolframscript.
- `LUDecomposition` of a rectangular machine-precision matrix (the condition
  number is not documented for that case).
- `FindDivisions[{0, 10, {Pi, Pi/4}}, {5, 5}]` (nested divisions with symbolic
  units) and bases other than 10 with nested counts. For a base `k` other
  than 10 the step is the power of `k` closest to the raw step, which matches
  the documented bases 2 and 3 only.
- `MinimalPolynomial` over a `FiniteField` (`FiniteField` is not implemented).
- `ImplicitRegion` forms such as `ImplicitRegion[x^3 - x == 0, {x}]` stay
  unevaluated region objects, as in Wolfram; their measures and centroids are
  not computed.
## Parameter sweep 5 (charts & 3-D list plots): open items

Verified against the reference pages, but not (fully) implemented:

- `SectorChart` of several datasets (`{{{a1, r1}, …}, {{a2, r2}, …}}`, also a
  nested association `<|"group a" -> <|"a" -> {1, 1}, …|>, …|>`) draws no
  sectors; only one dataset is supported.
- `ChartLabels` / `PlotLabels` of multi-ring `PieChart3D` / `SectorChart3D`
  (the ring names) are not drawn; only a single pie/ring is labeled.
- With an explicit `ChartStyle` list, `PieChart3D` colors its slices in
  size order rather than data order (the slices are drawn smallest first).
- `EventData[values, censoring]` is not implemented, so a chart of it prints
  the "not yet implemented" notice (the chart itself draws the values).
- `AxesLabel -> Automatic` with `Quantity` data does not show the units on
  the axes (`ListLinePlot3D`, `RectangleChart`, `RectangleChart3D`); the
  magnitudes are plotted.
- `Tabular` data with column specifications (`tabdata -> {"TotalFat", …}`,
  `tabdata -> {{"n=1"}, …}`) and `ts -> {"a", "b"}` column labels of a
  multi-component time series are not supported.
- `TernaryListPlot`: `Labeled` / `Callout` points and datasets,
  `PlotLabels -> Placed[…, pos]` and `QuantityArray` data are not handled.
- `ListFitPlot` examples built on `ResourceData`, `FinancialData` or
  `AirTemperatureData` cannot be fetched.

## WL 15 chart and color-function plot styling: open items

Found comparing the graphics-tests renders (2026-11):

- `ListPlot3D` and `Plot3D` draw their default mesh (15 lines across each
  direction plus the outline) as segments painted among the facets with a
  small depth bias, so where a fold lies within that bias of the surface
  behind it a few segments still show through; WL clips them exactly.
- `SphericalPlot3D` (drawn through the `Graphics3D` renderer, in the WL 15
  default theme materials) draws no default mesh (`Mesh -> Automatic`
  rules lines of constant θ and φ in wolframscript).
- Density and contour plots follow WL 15's frame layout (2% padding,
  ticks on all four edges, label-sized `ImagePadding`), but where a
  contour runs exactly through grid nodes at the domain's edge
  (`Sin[x] Sin[y]` at `x = Pi`, `y = 2 Pi`) the last cell holds a short
  diagonal instead of WL's straight end. WL's faint triangulation mesh
  (`GrayLevel[0.5, 0.4]` edges of its adaptive mesh) is not drawn.
- `MatrixPlot`'s `FrameTicks` labels are strings (`{11.5, "1"}`) where
  wolframscript has integers, and the `Raster` colors are 8-bit quantized
  (wolframscript gives the exact blend).
- `ColorData["WL14DefaultDensityGradient"][0.3]` (a `Blend` of its
  `LABColor` stops) differs from wolframscript in the last digit of one
  channel (`0.11330600638196153` vs `…156`): `Blend`'s interpolation
  arithmetic is not WL's.
- `WaveletMatrixPlot`'s coefficient layout and scaling differ:
  wolframscript scales symmetrically about 0 over coefficients that Woxi's
  pyramid does not reproduce.
- A vertical `BarChart` follows WL 15's sizing (plot area at
  `1/GoldenRatio`, label-sized y gutter, `Scaled[0.05]` headroom), but its
  axes are still plotters': the y axis sits at the plot area's left edge
  (WL: at the bars' extent, inside a 2% `PlotRangePadding`), the ticks
  point outward (WL: inward), there is no zero baseline with the two
  group-end ticks, and the pictures come out a few points off (360 x 220
  and 360 x 248 where wolframscript has 224 and 245).
- `BoxWhiskerChart` and `DistributionChart`'s `"Quantile"` / `"Density"`
  elements build WL's framed `Graphics`, but the automatic `BarSpacing`
  (box width) and the invisible range `Point` that pads the category axis
  are fitted curves, not WL's rule: they are exact for one box and within
  about 0.04 plot units for 2–50 boxes (WL's `x` range for 3 boxes is
  `{0.4756, 3.5244}`, Woxi's `{0.4809, 3.5191}`). `DistributionChart`'s
  plain violins keep their own 0.4 half-width.
- `BoxWhiskerChart[…, "Diamond"]` draws no mean-confidence diamond (the
  diamond's half-height, `2.674` for `{1, 2, 2, 3, 3, 3, 4, 4, 5, 9, 15}`,
  matches no obvious `StudentTDistribution` quantile), and the element
  list form ignores the styles given with each element
  (`{{"Outliers", Red}}`); outliers are drawn as `Point`s where WL insets a
  dot glyph.
- `"Density"` samples the kernel estimate on 120 strips over the data
  range; WL uses 248 and stops a hair inside the range.

## WL 15 `Plot` styling and layout: open items

Found comparing the graphics-tests renders (2026-11):

- The automatic `ImagePadding` follows WL 15's rule (`plot_padding.rs`:
  tick labels measured in Arial at 10 pt, 3 pt from their frame edge or
  axis, labels 6 / 8 pt beyond, 0.5 pt minimum, one more point right and
  below, the height rounded up), so the picture sizes of `Plot`,
  `ListPlot`, `ListLinePlot`, `StackedListPlot`, `LogPlot`,
  `ParametricPlot` and axed or framed `Graphics` match. Still different:
  - `Plot[Exp[x], {x, 0, 5}]` is 220 tall (WL 219): WL's automatic
    `PlotRange` reaches down to 0 (`{0., 148.4}`), Woxi's starts at the
    curve's minimum 1.
  - `DateListPlot[{{{2020, 1, 1}, 1}, {{2020, 6, 1}, 3}, {{2021, 1, 1},
    2}}]` (unverified since DateListPlot draws through ListPlot with
    WL's date ticks) was 227 tall (WL 221).
  - `LogPlot[Exp[x], {x, 0, 10}, Frame -> True]` is 222 tall (WL 221):
    WL's right padding is 4 pt, unexplained by the tick labels.
  - `Plot[{Sin[x], Cos[x]}, {x, 0, 2 Pi}, PlotLegends -> Automatic]` is
    442 wide (WL 414): the legend takes more room.
  - Tick labels are measured as WL sets them (a minus 0.63 em wide,
    `10 000` in digit blocks) and drawn in digit blocks, but with a
    hyphen for the minus.
  - Explicit `Ticks` labels of an unframed plot without axes
    (`explicit_ticks_svg`) and the decade labels of a framed log axis are
    still drawn at Woxi's old sizes and offsets (13 / 14.5 px), though the
    padding measures them at 10 pt. (A frame's explicit ticks are drawn by
    `frame_ticks_svg` at WL's offsets.)
  - `Plot[Sin[x], {x, 0, 10}, Frame -> True, FrameTicks -> All]` is 223
    tall (WL 224): WL re-labels the frame for `All` with `0` (not `0.0`)
    and a narrower minus, which moves its left/right padding by 0.46 pt.
    `ListPlot` with `FrameTicks -> All` matches.
  - A symbol used as a tick label (`{180, b}`) is set upright; WL sets it
    in italics (TraditionalForm), and writes `-a` with a minus sign.
  - A symbol used as a plot legend entry is likewise set upright; WL sets
    it in italics (TraditionalForm). `AxesLabel` and `FrameLabel` entries
    already follow WL.
  - Frame edges and tick marks are 1 px wide; WL draws them 0.5 pt wide.
  - `Graphics[{Disk[]}, ImageSize -> 100, AspectRatio -> 1/8]` is 100 x 14
    (WL 100 x 17).
  - `GraphicsGrid` of two `Rectangle[{0, 0}, {2, 1}]` is 600 x 171 (WL
    165), of two `Rectangle[{0, 0}, {1, 4}]` 226 wide (WL 225).
- 3D picture size: Graphics3D and the Plot3D-family renderers now follow
  WL's model (perspective box, height `(w - pw) a + ph` capped at 1.2 w),
  with the padding measured from where the tick labels land rather than
  WL's fixed `pw = 19.15`, `ph = 14.26`. Woxi's tick labels sit a little
  closer to the box, so `Plot3D` comes out 360 x ~273-282 (WL 290.7).
  `ListPointPlot3D`, `ListLinePlot3D`, `VectorPlot3D` and the 3D charts
  still use their own square framing.

- The automatic tick step rule is unknown for log axes over more than 6
  decades (WL labels every 2nd decade over 8, every 3rd over 9,
  every 4th over 12 and 20) and for `ListPolarPlot`, whose x axis over 3.4
  steps by 1 while its y axis over 3.5 steps by 0.5.
- `PlotLayout -> "Row" | "Column" | {…, n}` panels are drawn, not returned
  as WL's expression (an outer `Graphics` of `Inset` panels with
  `Charting`TicksFunction` frame ticks); `PlotLegends` is dropped, and the
  grid's margins (top margin 11 over one row, 2 over a column) are fitted
  to the comparisons rather than decoded. An `ImageSize` scales WL's whole
  layout (gaps and fonts grow); Woxi keeps 5 pt gaps.
- `Plot[…, ImageSize -> Scaled[s]]` inside a `Pane` is drawn at that
  width with Woxi's usual small-plot layout: its tick labels crowd, where
  WL keeps the full-size fonts and leaves out the minor ticks.
- `Plot[…, ColorFunction -> f, PlotLegends -> Automatic]` gives no
  `BarLegend` (wolframscript: `BarLegend[{f, roundedMinMax[…]}]`); an
  explicit `PlotLegends -> BarLegend[…]` is drawn.
- Woxi's own SVG rasterizer (`Export[…png, Import[svg]]`) anti-aliases
  each polygon on its own, so abutting opaque polygons show thin seams.
  A function plot's `ColorFunction` curve and fill are now one element
  each, painted with a horizontal gradient through the vertex colors
  (Wolfram's `VertexColors`); a `ColorFunction` curve whose x does not
  increase (a parametric or unsorted list curve) is still drawn as one
  piece per color run.

## Parameter sweep 5 (long tail, batch 2): known divergences and unverified forms

`HornerForm[p, {y, x}]` has the right nesting, but Woxi's canonical
`Times`/`Plus` ordering prints it differently:

```sh
wolframscript -code 'HornerForm[x y + 2 x^2 y + 2 x y^2 + 4 x^2 y^2, {y, x}]'
# y (x (1 + 2 x) + x (2 + 4 x) y)
woxi eval 'HornerForm[x y + 2 x^2 y + 2 x y^2 + 4 x^2 y^2, {y, x}]'
# (x*(2 + 4*x)*y + x*(1 + 2*x))*y
```

Not implemented, because the documented output could not be reproduced
from a stated rule or needs missing machinery:

- `BooleanConvert[expr, form, cond]`: Wolfram does not minimize. The page's
  `BooleanConvert[Xor[x, y, z], "DNF", x && (y || z)]` is
  `(y && z) || (!y && !z)`, while minimization under the condition gives
  `y && z`.
- The clause order of `BooleanCountingFunction[{2, 3}, {a, b, c, d, e},
  "CNF"]` differs from Woxi's `BooleanConvert` CNF order.
- `Arg`/`Sign` of `Around`: Wolfram keeps `Derivative[1][Arg][-1.1]`
  unevaluated in the uncertainty, which Woxi evaluates to `0.`.
- `RealDigits[5.635, 10, Automatic, -15]` (`{{0, 0}, -14}`) and
  `RealDigits[5.635, 10, 20, -15]` (one `0`, then `Indeterminate`s) are not
  consistent with one precision cut-off.
- `CoprimeQ[5, 7, GaussianIntegers -> True]` is `False` on the reference page
  although 5 and 7 have no common Gaussian prime factor.
- `Circumsphere[Octahedron[]]` (`PolyhedronCoordinates` is not
  implemented), `MultiplicativeOrder[a]` (finite fields),
  `EffectiveInterest[{p1 -> r1, …}]` (term-structure interpolation),
  `FunctionRange[…, Complexes]`, the coordinate-chart forms of
  `FrenetSerretSystem` and `ArcCurvature`, `SyntaxQ[…, TeXForm]` and
  `Root[{f, x0}]`.
- `AbsoluteTime["05/10/1"]` (an ambiguous date, with `AbsoluteTime::ambig`).
- `AbsoluteTime[{"05/06/22", {"Day", "Month", "YearShort"}}]` is the integer
  `3863376000` on the current reference page, but Woxi keeps the machine
  real `3.863376*^9` that its earlier wolframscript-verified tests record.
- Arbitrary-precision numbers print with all their guard digits in Woxi
  (`N[Pi^10, {Infinity, 5}]` is `93648.0474760830209737167`9.97…`), where
  wolframscript prints only the significant ones (`93648.0475`).
- Round-5 long tail, third batch, not implemented (missing machinery or no
  reproducible documented output): the angle-spec and `Point` forms of
  `CircularArcThrough`, `CharacterName` name types (no Unicode name
  database), 2-D `SavitzkyGolayMatrix`, `JordanReduce`, `FrobeniusReduce`,
  `GroupStabilizer` (Wolfram's generator sets are not canonical),
  3-argument `IncidenceList`, `Insphere` (needs `PolyhedronCoordinates`),
  parametric `Perimeter`, `AnglePath3D`, `Latitude`/`Longitude`,
  `MusicKeySignature`, `TemplateObject` application, `WordFrequency` with
  alternatives, `Enclose` with tags, `TreeDepth`, `AddSides`/`ApplySides`,
  `FunctionContinuous`, `CantorStaircase` and the 1-argument
  `AugmentedSymmetricPolynomial`.
- `LowerTriangularMatrix[SparseArray[…]]`: Wolfram's stored CSR data keeps
  the input's insertion order, which Woxi's sorted sparse arrays do not.

## List plots: multiaxis, date ticks and data forms (2026-11)

- `MultiaxisArrangement` draws one axis per frame side. WL stacks further
  axes outside the frame (`All` with 3 series: two left axes;
  `{Right -> {1, 2}, Left -> 3}`: two right axes); Woxi merges the axes of
  a side into one shared axis.
- Date axes (`DateListPlot`, `ListPlot` of a date-stamped `TimeSeries`)
  have WL's major ticks and labels (`DateListPlotDump`DateTicks` with 6
  divisions: `"Year"`, `"MonthNameShort Year"`, `"MonthNameShort Day"`, …)
  but no minor ticks; WL marks every month / every half day between them.
  Hour-and-finer steps are `FindDivisions` of the unit count, not WL's own
  hour/minute tables. `ListPlot` of a `TimeSeries` uses
  `Charting`ScaledTicks[DateScale]` in WL, which Woxi approximates with the
  same DateTicks rules.
- `ListPlot` data that mixes `Interval` and `Around` values draws caps on
  every bar (WL caps only the `Around` ones); an `Interval` with several
  ranges, or `Interval[{a, b}, {c, d}]` read as an x and a y interval, is
  not supported.

## Field plots: remaining differences (graphics-tests, 2026-11)

- `ContourPlot` with a `RegionFunction` (or a function that is not numeric
  on part of the domain) cuts the grid cells on the region's edge halfway
  between their inside and outside corners, so the edge is a chamfered
  approximation; WL clips the bands to the exact region boundary.
- `ContourLabels` are placed a third of the way along each contour line
  (alternating ends between levels); WL's label placement differs.
- `ComplexPlot`: WL's SVG export frames the data rectangle with a thin
  black box (an edge of its texture-mapped polygon); Woxi does not.
- `LineIntegralConvolutionPlot`: the default coloring approximates WL's
  brown-to-cream magnitude gradient with `"SiennaTones"` over 0.4..0.8 of
  the rescaled norm (within a few percent); the noise texture and its
  intensity mapping are Woxi's own, so pixels never match.
- `StreamPlot` seeds and spaces its streamlines differently from WL (WL
  leaves the corners of a rotational field sparse).
- `VectorPlot`: `VectorScaling -> Automatic` lengths follow WL's
  `1/3 + 2/3 (√(1 + 80 s) - 1)/8`; `VectorSizes`, `VectorMarkers` and
  `VectorAspectRatio` are not implemented. The arrowhead shape is
  Woxi's plain triangle, not WL's curved-back head. The legacy 2D
  `VectorScale -> s` follows a snapshot only (see the section on
  `VectorScale` arrow lengths).
- `VectorPlot`: `VectorRange -> Automatic` is not implemented. Woxi colors
  (and, under `VectorScaling -> Automatic`, sizes) the arrows over the full
  magnitude range of the samples. WL leaves out outliers, so a field with
  poles gets its full gradient on the ordinary arrows and clamps the ones
  next to a pole to the top color. A front-end snapshot of a two-charge
  field on a 12-across lattice (115 magnitudes, 0.18 to 4.59) put the top
  at the sixth-largest magnitude, 2.42, so the cutoff lies between 2.42 and
  2.675. Both `hi + (hi - lo)` over the 17.5 %/82.5 % quantiles (2.57) and
  `Mean + 2 StandardDeviation` (2.48) fit that, so the rule is still unknown.
- `TimelinePlot`: WL widens the date range so callout boxes fit; Woxi
  keeps the 6% padding. Overlapping callout boxes are not stacked into
  further rows.
- `PolarPlot` with `PolarAxes`: the angular labels are drawn inline
  (`5 π/6`), not as stacked fractions, because `Text` of a
  `TraditionalForm` fraction is not typeset; the picture is padded by 15%
  of the radius for the labels where WL's own export clips them.
  `PolarPlot` without polar axes pads its range to a round tick
  (`±1.0` for a rose reaching `±0.95`) where WL keeps the data extent.
- `DateListPlot`'s frame and ticks are 1 pt `#666`; WL draws 0.5 pt
  `GrayLevel[0.4]` (the shared frame renderer of the list plots).
- `DensityPlot`'s `BarLegend` does not label the ends of its range (WL
  shows `0` and `1.0` for `Exp[-(x^2 + y^2)]`).
- An upright discrete `BarLegend` with many contours is capped at about
  285 pt and labels every few contours (enough room for a label 1.25× the
  font size); both are fitted to a rendered 30-contour `ContourPlot`
  legend, not decoded from WL's layout rules. Beside a plot with an explicit
  `ImageSize -> {w, h}` the bar spans 0.921 h, fitted to one rendered
  400 pt `ContourPlot` legend (368.5 pt) rather than derived from WL's rules.
- `ComplexContourPlot` draws its curves in the WL 14 palette at 2 pt; WL
  uses the older palette at 1 pt.

## ListSurfacePlot3D

- Scattered (non-array) point lists are wrapped in their convex hull, whereas
  Wolfram reconstructs a (possibly non-convex) surface from the points.

## Notebook-sweep gaps (misc cluster, 2026-11)

- `AbsoluteOptions[plot, FrameTicks]` returns `{}`: Wolfram lists the
  resolved tick specifications (`{{left, right}, {bottom, top}}`, each tick
  `{x, label, {in, out}}`). PlottingPriceDivergences reads them back.
- `Solve` of a system with a symbolic parameter and a fractional power
  (`t/T1 == (P2/p)^(2/7)` in CompressibleFlowThroughANozzleDiffuser)
  returns `{}`; Wolfram rationalizes the exponent and returns 12 parametric
  solutions.
- `CoordinateTransformData[]` (the list of supported transforms) and the
  parametrized 3-D systems (`BipolarCylindrical`, `Toroidal`, `Confocal`, …)
  are not implemented (3DCoordinateSystemTransformations).
- `FindIndependentEdgeSet` is not implemented
  (SpreadsheetLikeSolutionOfLargeScaleSystemsOfEquations).
- `Import` of a URL that answers with an HTTP error is a hard evaluation
  error (`Import: failed to download …: … returned error: 404`); Wolfram
  imports the error page by its content, so
  `Import["http://www.spore.com/static/image/500/076/115/500076115030_lrg.png"]`
  is the text `Not Found …` (3DSporeCreations, whose data is offline).

### Eigenvalues of equal magnitude are ordered by float noise

`Eigenvalues` sorts by decreasing magnitude, and the magnitudes of exact
eigenvalues are compared as machine numbers. For eigenvalues of equal
magnitude (`1` and the cube roots of unity of
`{{1, 0, 0, 0}, {0, 0, 1, 0}, {0, 0, 0, 1}, {0, 1, 0, 0}}`) the order then
follows the last bit of `Abs[(-1)^(1/3)]`, which differs between platforms'
libm: on macOS Woxi lists the real ones first, as wolframscript does; on
Linux they come last.


## Notebook-sweep gaps (timeout cluster, 2026-11)

- A product with a machine complex factor orders it last in Woxi:
  `{1. + 2.5 I, 3.} a` is `{a*(1. + 2.5*I), 3.*a}`, wolframscript
  `{(1. + 2.5*I)*a, 3.*a}`.
- `N[-GoldenRatio + 2 GoldenRatio/(2 + GoldenRatio) + GoldenRatio^2/(2 +
  GoldenRatio), 30]` (an exact zero) is `0``79.09` with `N::meprec` in
  wolframscript; Woxi answers a tiny nonzero `-4.68…`30.*^-97`.
- Linear `Solve` results keep common factors wolframscript cancels:
  `Solve[{(x - 1) 2 + (y - 2) Pi == 0, x == 1 + t, y == 1 + 2 t}, {x, y, t}]`
  gives `x -> (2*Pi + 3*Pi^2)/(2*(Pi + Pi^2))` (wolframscript
  `-1/2*(-2 - 3*Pi)/(1 + Pi)`); with `GoldenRatio` coefficients wolframscript
  partly rewrites the answer in radicals.
- `Solve[-Sin[3 t] + 2 Sin[5 t] == 0, t]` (several multiples of the
  unknown) stays unevaluated; wolframscript gives ten `ConditionalExpression`
  families (StationaryStatesOfMaximalEntropyRandomWalk…).
- `Solve` of a transcendental equation with machine coefficients over
  `Reals` (`(3800 (325 - T) - 3000 (T - 350) + 7*^10/(E^(4330.04/T) (2 +
  70000/E^(4330.04/T))))/15000 == 0`) stays unevaluated; wolframscript
  answers `{{T -> 365.49893230547883}}` with `Solve::ratnz`
  (ContinuousStirredTankReactorThatLosesCooling).
- `Maximize` of a rational function with machine coefficients under linear
  constraints (MaximizingConversionToAnIntermediateProduct…) does not
  finish: the exact elimination over the rationalized coefficients swells in
  the rational extended GCD of `mfactor::square_free`. wolframscript answers
  in 0.3 s (and its `NMaximize` finds a different local maximum).
- `Plot3D` samples far more densely than wolframscript (5202 against 1213
  evaluations for `Plot3D[f, {m, 1, 300}, {k, 1, 10}]`), which with
  arbitrary-precision intermediates times out TheSatisfiabilityThreshold.
- Where wolframscript underflows a machine power to `0.` (`General::munfl`,
  PayThePoints' `(12 + r)^-360`), Woxi computes the power through a
  promoted overflow and keeps arbitrary precision: the values differ (Woxi's
  is the exact one) and each evaluation is ~100x slower.
- `FindArgMin[…, Method -> "Newton"]` on a diverging start
  (QuantumMotionOfTwoParticles…) ends at a different point than
  wolframscript and takes ~1.5 s per call (wolframscript 15 ms).

## Argument-form sweep conformance (C_args, 2026-11)

### Apart with Modulus

`Apart[1/(x^2 + x), Modulus -> 3]` is `x^(-1) - (1 + x)^(-1)` in WL, while
Woxi reduces the partial-fraction coefficients mod 3 (`x^(-1) + 2/(1 + x)`).
WL reduces the numerator and denominator mod p and factors the denominator
mod p (`Apart[1/(x^2 + 1), Modulus -> 2]` is `(1 + x)^(-2)`), but then mixes
rational and reduced coefficients: `Apart[1/(x^2 - 1), Modulus -> 5]` is
`1/(3*(1 + x)) - 1/(3*(4 + x))` (unreduced thirds) while
`Apart[2/(x (x + 1)^2), Modulus -> 3]` is `2/x + (1 + x)^(-2) + (1 + x)^(-1)`
(reduced) and `Apart[(x^3 + 2)/(x^2 (x^2 + 1)), Modulus -> 5]` is
`1/(3*x^2) + (2 + x)^(-1)` (one term unreduced, one reduced). Denominators
of distinct linear factors seem to keep rational coefficients, but no rule
covers all probes. `ApartSquareFree[(1 - x^2)/(x^4 + 2 x^2 + 1),
Modulus -> 2]` is `(1 + x^2)^(-1)` (WL treats `1 + x^4` as `(1 + x^2)^2`
there; Woxi gives the equal `(1 + x)^(-2)`).

### BooleanMaxterms / BooleanMinterms without variables

`BooleanMaxterms[{{0, 1, 1}}]` (and `BooleanFunction[k, n]`) evaluate to a
`BooleanFunction` whose InputForm is WL's internal BDD encoding,
`BooleanFunction["BDD" -> {3, 0, 2, 1, 1, 1, 3, 2, 1, -1}]`; Woxi leaves the
call unevaluated. **Not reproducible** without WL's BDD node numbering.

### `ConstantImage[…, opts]` adds `Magnification -> Automatic`

`ConstantImage[RGBColor[0, 0.5, 1], {50, 50}, ImageSize -> 100]` lists
`ColorSpace -> "RGB", ImageSize -> 100, Interleaving -> True,
Magnification -> Automatic` in WL; Woxi prints the first three (its `Image`
has no magnification slot). `ImageSize -> Small` (a named size) is not kept.

### Gauges and graph layouts

`ClockGauge`, `ThermometerGauge` and `VerticalGauge` (like `AngularGauge`
and `HorizontalGauge`) return WL's internal styled gauge Graphics
(`LightDarkSwitched`, nested `Style`, `Scaled` ticks); Woxi draws its own
primitives, so their Graphics expressions and `Cases` over them differ.
The linear gauges' `GaugeMarkers -> "BarMarker"` (parallel bars from the
start of the scale, one strip per value) and `GaugeLabels` placement (a
text beside the scale, `Placed[label, side]` picking the side) approximate
WL's look rather than reproduce its geometry.
`AngularGauge` takes only one marker other than its needle, `GaugeMarkers ->
Placed[ChartElementData["Sector"], "DivisionInterval"]`, always as a ring of
20 sectors.
`AngularGauge` draws its `GaugeLabels` across the dial below the hub, but
ignores `ScaleOrigin`: WL turns the scale for it (`ScaleOrigin -> Left`
starts the scale at the right and runs it clockwise around the whole
dial), while Woxi always sweeps 300° clockwise from the lower left.
`GraphPlot` and `LayeredGraphPlot` coordinates come from WL's
spring-electrical and layered layouts and are **not reproducible** point
for point.

### CountryData curated data

Woxi's `CountryData` uses WL's entity names and classes, but its numbers
come from the World Bank (`crates/woxi-data/resources/country_data.tsv.gz`, CC BY 4.0), so
populations, GDPs and areas differ from WL's own curated values (US area:
WL 9.63142*^6 km^2, World Bank 9.83151*^6), and `"Population"` is the latest
World Bank year rather than WL's rounded estimate. Yearly series are
returned as `TimeSeries[{{{year}, value}, …}]` (WL: a `TimeSeries` over
`DateObject`s). The further indicators (`"BirthRateFraction"`,
`"LifeExpectancy"`, `"PovertyFraction"`, sub-populations, trade and
national-account figures, …; see `scripts/gen_country_indicators.py`) are
the latest World Bank year and so also differ from WL's curated values;
WL properties without a World Bank counterpart (radio stations, airports,
military, …) return `Missing["NotAvailable", prop]`. The shape and polygon properties come from Natural Earth's
1:110m outlines, coarser than WL's and with their own nesting, so tests over
their point structure (`SchematicCoordinates`, `{"Shape", …}`) differ.
`"SchematicPolygon"` is a bare `Polygon[{{lon, lat}, …}]` where WL's is
`Polygon[GeoPosition[{{{lat, lon}, …}}]]` (so `Mean` of its `First` is a
point in Woxi and stays unevaluated in WL), and territories too small for
the 1:110m map (Gibraltar) have no outline in Woxi but one in WL;
`"BorderingCountries"` is derived from shared outline vertices and misses
borders too short for that scale. `"Flag"` is a 160 px wide `Image` of the
public-domain Wikimedia Commons flag (via flagcdn.com, see
`scripts/gen_country_flags.py`), so its pixels and `ImageDimensions` differ
from WL's own flag images (the Gaza Strip and the West Bank show the flag of
Palestine). `"FlagDescription"` is the "description" part of the current CIA
World Factbook flag entry (see `scripts/gen_country_flag_descriptions.py`),
so its wording can differ from WL's older curated text, and territories the
Factbook does not describe (French overseas departments, the Gaza Strip, the
West Bank, Western Sahara, the Aland Islands) give `Missing["NotAvailable",
"FlagDescription"]`.
`"InternationalOrganizations"` lists the memberships of the current CIA World
Factbook "International organization participation" entry (see
`scripts/gen_country_organizations.py`), named with WL's organization names.
WL gives `EntityClass["Country", name]` objects rather than these strings.
Only organizations WL has a name for are listed, observers, partners and
candidates are left out, and memberships that changed since WL's curated data
differ; territories the Factbook has no entry for give
`Missing["NotAvailable", "InternationalOrganizations"]`.

### CityData beyond the verified cities

Besides the Wolfram-verified cities of `city_data.json`, `CityData` knows
the GeoNames cities (CC BY 4.0) of at least 100 000 people. Their entity
names are GeoNames' ASCII names in CamelCase, so regions can be spelled
differently from WL (`"NorthHolland"` where WL writes `"NoordHolland"`),
their populations are GeoNames' figures, and `CityData[{All, country}]`
and `CityData[{All, region, country}]` list only those cities (WL lists
every town it knows). `CountryData[country, "Regions"]` is derived from the
same table, so it lists only the divisions those cities lie in (complete for
the U.S. states, whose towns are covered down to 500 people).

### ChemicalData curated data

`ChemicalData` covers ~200 compounds from PubChem
(`crates/woxi-data/resources/chemical_data.tsv.gz`). Atom order, bonds and 2-D coordinates
match WL (both use PubChem's records); the 3-D conformer
(`"AtomPositions"`, `"MoleculePlot"`) is PubChem's and differs from WL's,
the molecular weights carry PubChem's precision (butane 58.12, WL
58.124), glycine's atom order and depiction are PubChem's where WL's record
has its own (`{C, C, N, O, O, …}`), `"FormulaDisplay"` is the Hill formula
instead of WL's condensed structural formula, `"LogAcidityConstant"` is the first pKa PubChem states
(conjugate-acid values for amines), and the drawings are Woxi's own.

### ProteinData curated data

`ProteinData` covers the ~360 reviewed human proteins UniProtKB annotates
with the GO term "actin binding" or one of its descendants
(`crates/woxi-data/resources/protein_data.tsv.gz`). Standard names are HGNC symbols and the
sequences are UniProt's canonical ones (`"CFL1"` and `"CFL2"` align exactly
as in a stored WL snapshot), but `"Name"` is HGNC's current approved name,
which can differ from WL's (older) wording, the GO annotations are
UniProt's current ones, and a class (`ProteinData["ActinBinding"]`) lists
only the bundled proteins annotated directly with its term. Only the
`"Name"`, `"StandardName"`, `"Sequence"`, `"SequenceLength"` and GO class
properties are available; the other properties WL lists are `Missing["NotAvailable"]`.

### Symbolic `MatrixPower` with irrational or complex eigenvalues

`MatrixPower[m, n]` for a symbolic `n` is written as `s . J^n . s^-1` and
matches WL for upper-triangular matrices and rational matrices with
rational nonzero eigenvalues. Matrices with radical or complex eigenvalues
(`{{1, 2}, {3, 4}}`, `{{a, b}, {c, d}}`, `{{0, 1}, {-1, 0}}`) and a zero
eigenvalue (WL writes `DiscreteDelta[n]`, `0^n`) stay unevaluated. Probes:
WL's result for numeric radical eigenvalues equals
`Cancel /@ (s . D^n . (Cancel /@ Inverse[s]))` with its own `JordanDecomposition`
`s`, but for symbolic radicals (`{{a, b}, {c, d}}`, `{{1, 2}, {3, x}}`)
it is `s . D^n . (Cancel /@ Inverse[s])` without the outer `Cancel` (the
outer one flips the sign of `-a + d - Sqrt[…]` factors that WL keeps);
which case applies is not decoded, and Woxi's `Inverse`/`Cancel` of
radical expressions, its symbolic eigenvectors and its `I^n` products
(`I/2 I^n` stays separate in WL) differ from WL's anyway.

## Unit-test conformance sweep (misc cluster, 2026-11)

Divergences the unit-test cross-check (`verify_unit_tests.ts`) found and
that are skipped there (`EXACT_EXPR_SKIP`) or compared with a tolerance
(`NEAR_MATCH`), with the reason.

- **Stored objects in an older internal form still evaluate.** A
  Demonstration notebook saved by an older version stores
  `TemporalData[EventSeries, {{values}, {{t0, t1, dt}}, 1}]`,
  version-less `CompiledFunction[{Blank[Real]}, …, Function[…], Evaluate]`
  dumps and raw `NearestFunction[1, {n, 1}, …, Hold[Nearest[…]]]` objects.
  wolframscript 14 rejects all three (`TemporalData::invstrct`, or the call
  stays unevaluated); Woxi evaluates them so the notebooks run. Deliberate.
- **`Audio`Waveform`** is defined in Woxi as the sound player of the "Sounds
  of Waveforms" Demonstration; a plain kernel has no definition (and with
  ``Needs["Audio`"]`` the legacy package rejects `Audio`Square`).
- **Plot attributes before the first plot.** `Attributes[Plot]` is
  `{Protected, ReadProtected}` on a cold wolframscript kernel (an autoload
  stub) and `{HoldAll, Protected, ReadProtected}` once any plot has been
  drawn; Woxi reports the loaded attributes. Same non-determinism as
  `Attributes[ParallelDo]`.
- **`SmoothKernelDistribution`** follows wolframscript's stored grid
  density (512 points from `min - 5 h` to `max + 5 h`, linearly binned data,
  kernel cut at `5 h`, trapezoid-normalized, linear in between; Variance is
  the trapezoid one plus `δ^2/3`). Two things remain: the Gaussian
  `Variance` differs from wolframscript's in the tenth digit
  (`1.3056733890928802` against `1.3056733885323657`; the Epanechnikov one
  agrees to the last bit), and the `"Rectangular"` kernel, which
  wolframscript stores as an adaptively sampled step function (90 points
  for `{1., 2., 3.5}`, bandwidth 0.7, its support cut at the data's
  ends), keeps Woxi's exact kernel sum.
- **`DictionaryWordQ[w, Language -> l]`**: Woxi's word list is English only.
- **Stream numbers.** wolframscript keeps stream 3 open for its own output
  file, so its first `StringToStream` is `InputStream[String, 4]`; a kernel's
  (and Woxi's) is 3.
- **`TreePlot`** returns the legacy GraphPlot drawing in wolframscript
  (`GraphicsComplex`, `Hue` directives, a disk radius from its own size
  heuristics, the graph center as the default root); Woxi draws its own tree
  layout from the same root (a unique source, else the graph center: least
  eccentricity, then least total distance, the later vertex on a tie), but
  stacks a non-tree's layers from one edge where wolframscript centers them
  on the root. Not compared: Graphics internals.
- **Last-digit values** (`NEAR_MATCH`): `PeriodogramArray` (FFT round-off,
  `6.249999999999998` for 6.25), `Hyperfactorial[4.]`
  (`27647.99999999983`), `SphericalHankelH1[2, -5.]` (Woxi's real part is
  the correctly rounded `SphericalBesselJ`), `Projection` onto a list of
  machine vectors, `Mean[InverseChiSquareDistribution[53.2, 1.04]]`,
  `Accuracy[N[Exp[100], {Infinity, -10}]]` (wolframscript's two Log10s
  disagree in the last bit) and the spline peaks of
  `FindPeaks[…, InterpolationOrder -> 2 | 3]` (same positions; the values at
  a list end come out as `2.000000000000001` in wolframscript).
- **Two-sample `KolmogorovSmirnovTest`** p-values are exact rationals
  rounded once; wolframscript's own evaluation is off by one unit in the
  last place for some samples (`Range[60]` against `Range[5, 70]`:
  `0.3653150154290672`, the exact value rounds to `…725`).

## Machine results that differ in the last digits

Iterated and least-squares machine results agree with wolframscript to
within a few units in the last place but not bit for bit: `Solve`/`NSolve`
roots (`2.999999999999999` against `3.`), `LinearProgramming` with integer
variables (`0.49999999999999956`), constrained `FindMaximum` stopping points
(`1.0000000026163025`), `NIntegrate` (`0.5000000000000006`), `LinearSolve`
least-squares and minimum-norm solutions, `FindFit`, `NonlinearModelFit`,
`GeneralizedLinearModelFit`, machine `Eigenvalues`, `QPochhammer`, `Erfc` and
`InverseErf`, the normal-approximation p-values of `MannWhitneyTest` past 40
values (`0.14538130875888647` against `0.14538130875888652`), and a
`RecurrenceTable` solved for its leading terms (`72.49999999999999`). The conformance harness compares these with
`NEAR_MATCH` (relative 10^-8). Where a rounding step magnifies the difference
(`Round[…, 10^-6]` of an ANOVA sum on a tie, the `L` of a bounded
`FindMaximum` rounded to 10^-6) the cases are skipped.

## Software arithmetic past the machine range

Machine arithmetic that overflows continues as arbitrary-precision numbers.
Woxi computes those exactly from the machine operands and tags them with
wolframscript's precision (`15.954589770191005`, or 52 bits for an integer
power); wolframscript's software arithmetic carries its own rounding:
`(10.^400 + 10.^400)/10.^399` is `19.999999999999925` and
`1.5^3000/1.5^2999` is `1.5000000000000002` (Woxi `20.` and `1.5`), and
`1.*^200 1.*^200/(1.*^300 1.*^100) // N` (that is
`1.*^200 (1.*^200/1.*^400)`) underflows to `0.` in both, but only
wolframscript reports `General::munfl` for the arbitrary-precision quotient
`1.*^200/1.*^400`. `N[(2 + I)^5, 20]` gives the two parts of a complex
number different precisions (``-38.`19.98…``, ``41.`20.02…``) where Woxi
keeps 20 for both.

## `NSolve` root order and multiplicity

For a numeric polynomial system wolframscript lists the roots in the order
its homotopy continuation finds them (`{{-5.557, -5.59}, {0.365, -1.6}}`)
and, for the restricted three-body equilibrium system, repeats roots of
higher multiplicity (8 solutions where Woxi gives the 5 distinct ones). Woxi
sorts the distinct roots.

## `FindInstance` picks other witnesses

`FindInstance[x > 1000, x]` is `{{x -> 1027}}` and
`FindInstance[x < -1000, x]` is `{{x -> -1075}}` in wolframscript (an
internal heuristic); Woxi gives the nearest integers `1001` and `-1001`.

## `CylindricalDecomposition` and `Reduce` of polynomial inequalities

Linear formulas are decomposed exactly, but where two bounds of a variable
tie (`y > x && y > -x` at `x == 0`) the tie goes to the cell of the bound
listed later (`(x < 0 && y > -x) || (x >= 0 && y > x)`), and cells from
different disjuncts are merged only when they are adjacent pieces of the
same cell. A closed interval whose ends meet somewhere stays one closed
cell (`x >= 0 && 0 <= y <= x`, as `Reduce` writes it), and is a point only
where its ends meet everywhere. Wolfram may attach the boundary to the other side, split it
into a cell of its own, or merge cells differently. Nonlinear formulas go
through `Reduce` over the reals and stay unevaluated where it does.
Polynomial inequalities in two to four real variables are decomposed when
every later variable enters with degree one or two or as `a y^n + b` with an
even `n`. A boundary point goes to the cell on its left whose description
covers it, else to the one on its right, and inward when the formula holds
the first variable only in even powers. wolframscript keeps some points
apart where different borders cross (`Reduce[x^2 + 4 y^2 <= 4 && y > x,
{x, y}, Reals]` at `x == -2/Sqrt[5]`, `Reduce[(x^2 + y^2 - 1) (x - y) < 0,
{x, y}, Reals]`), and splits `x^2 + y^2 + z^2 >= 1` at `x == 0`.
Not covered: odd roots (`y^3 < x`, a `Root`), radicals, `Min` and `Max`, two
or more parameters (`Reduce[x^2 + b x + c > 0, x, Reals]`), equations without
an inequality (`y^2 == x^3 - x` lacks the conditions on `x`), and the product
form of `x != 0 && y != 0`.

## `NDSolve` accuracy and step control

Several assertions about `NDSolve`, `NDEigensystem` and `NDEigenvalues`
results hold for Woxi's solvers but not for wolframscript's: the
cylindrical reactor PDE system, the periodic Schrödinger equation
(`Abs[u - exact] < 10^-4`), the step count of an index-1 DAE at
`AccuracyGoal -> 3` versus 12, a DAE with a `(1 - u)^1.5` constraint (which
wolframscript does not solve at all), the FEM eigenvalues of `-u''`
(`4.0001`, `9.0006` against Woxi's `4.`, `9.`) and of an anharmonic
oscillator (`2.633`, `4.781` against `2.632`, `4.777`), a `FindFit` with a
`NumericQ`-guarded model (wolframscript lands `10^-5` off), and a large
sparse `LinearSolve` whose residual stays above `10^-12` in wolframscript.

## `DSolve` particular solutions and constants

- Variation of parameters needs wolframscript's integrals of trigonometric
  products, which depend on how the integrand is scaled:
  `Integrate[Cos[x] Sin[2 x], x]` is `-1/2*Cos[x] - Cos[3*x]/6` but
  `Integrate[Cos[x] Sin[2 x]/2, x]` is `-1/3*Cos[x]^3`, and
  `Integrate[Sin[x] Cos[3 x], x]` is `Cos[x]^2/2 - Cos[4*x]/8` (Woxi
  `Cos[2*x]/4 - Cos[4*x]/8`). So `y'' + 4 y == Cos[x]` gives
  `(4*Cos[x]^3*Cos[2*x] + …)/12` there and `(3*Cos[x]*Cos[2*x] +
  Cos[2*x]*Cos[3*x] + …)/12` in Woxi (equal values), and likewise the
  initial value problem with `Sin[x]` forcing.
- Cauchy–Euler equations are solved, but a forcing power that resonates
  with a root (`x^2 y'' + x y' - 4 y == x^2`, wolframscript
  `C[1]/x^2 + x^2*C[2] + (-x^2 + 4*x^2*Log[x])/16`) stays unevaluated.
  Other variable-coefficient equations that are not exact
  (`x y'' + 2 y' + x y == 0`) stay unevaluated, and so does a system that
  reduces to one (`{y' == 2 z, z' == -y/(2 x^2)}`).
- A boundary-value problem whose parameter makes it an eigenvalue problem
  (`{x^2 y'' + x y' + (2 + l) y == 0, y'[1] == 0, y'[2] == 0}`) is solved
  for generic `l` only, `{{y[x] -> 0}}`; wolframscript returns a
  `Piecewise` of `C[1]*Cos[Sqrt[2 + l]*Log[x]]` under the eigenvalue
  conditions (`l == (4*n^2*Pi^2 - 2*Log[2]^2)/Log[2]^2`, `n` an integer).
- Damped pairs of characteristic roots are written term by term with
  wolframscript's constant numbering only at second order; a higher-order
  equation keeps them factored (`y'''' + 4 y == 0`:
  `E^t*(C[1]*Cos[t] + C[2]*Sin[t]) + (C[3]*Cos[t] + C[4]*Sin[t])/E^t`,
  wolframscript `(C[1]*Cos[t])/E^t + E^t*C[4]*Cos[t] + (C[2]*Sin[t])/E^t +
  E^t*C[3]*Sin[t]`).
- `x y'' == 1` gives `x*(-1 + Log[x]) + C[1] + x*C[2]`; wolframscript
  sorts the product holding a call after `C[1]` (`C[1] + x*C[2] +
  x*(-1 + Log[x])`), but `x*(1 + y)` before it.
- A boundary-value solution over a denominator built from powers of `E` has
  its signs normalized differently: `{y'' == y, y[0] == 1, y[1] == 0}` is
  `-((-E^2 + E^(2*x))/(E^x*(-1 + E^2)))` in wolframscript and
  `-((E^2 - E^(2*x))/(E^x*(1 - E^2)))` in Woxi, the sign rule of `Together`
  for such numerators (`Together[E^(2 - x) - E^x]` is
  `-((-E^2 + E^(2*x))/E^x)` there).

## `Reduce` of polynomial systems outside shape position

Systems whose Gröbner basis is `{g(x), a y - q(x)}` are answered as
`(x == … || …) && y == q(x)`, as in wolframscript. Other shapes differ:
`{x^2 + y^2 == 1, x^2 - y^2 == 0}` is `((x == -(1/Sqrt[2]) || x ==
1/Sqrt[2]) && y == -x) || (… && y == x)` there (the second equation factored
into branches) where Woxi lists the four points; `{x^2 == 1, y^2 == 4}`
enumerates the points with `y` first; a parametric system
(`{x^2 + y^2 == 1, x + y == a}`) keeps `y == a - x` there. A solved linear
value that is not a polynomial is expanded in wolframscript
(`Reduce[3 y == Sin[x] + 1, y]` is `y == 1/3 + Sin[x]/3`; Woxi
`y == (1 + Sin[x])/3`).

The case split on a parameter factor leaves the triangular form in
`Reduce`: `Reduce[{x y == 1, a x == a b}, {x, y}]` keeps `y == x^(-1)` beside
`x == b` and nests unevaluated `Reduce[b != 0, {a, b}]` conditions, where
wolframscript writes `(a == 0 && x != 0 && y == x^(-1)) || (x == b && b != 0
&& y == b^(-1))`. `Reduce[{y x == b, a x == 2 a b}, {y, x}]` has a branch
`y == 0 && x == 2*b` that holds only for `b == 0`. `Solve` puts the solved
values in and drops the non-generic branch (#3551), `Reduce` does not.

A parametric system that is linear in one unknown is not solved through it:
`Solve[{2 a/v^3 == R T/(v - b)^2, 6 a/v^4 == 2 R T/(v - b)^3}, {T, v}]` (the
`{v, T}` order works) does not finish, and the cleared polynomial system
`Solve[{2 a (v - b)^2 - R T v^3 == 0, 6 a (v - b)^3 - 2 R T v^4 == 0}, {T,
v}]` stays unevaluated (wolframscript: `{{T -> 0, v -> b}, {T -> (8*a)/(27*b*R),
v -> 3*b}}`).

## Remaining symbolic forms

- `Eigenvectors` of an exact numeric 3×3 matrix with `Root` eigenvalues:
  wolframscript writes each component as its own `Root` object
  (`{Root[9 - 44*#1 + 30*#1^2 + 33*#1^3 & , 2, 0], …}`), Woxi as a
  rational function of the eigenvalue. Radical eigenvectors are normalized
  differently too (`{{1, 2, 3}, {4, 5, 6}, {7, 8, 9}}`: `-((-15 -
  Sqrt[33])/(33 + 7*Sqrt[33]))` against `(15 + Sqrt[33])/(33 +
  7*Sqrt[33])`; `{{1, 1, 0}, {1, 2, 1}, {0, 1, 3}}`: `{-1, -1, 1}` against
  `{1, 1, -1}`).
- `MeijerG` closed forms cover one pole series (`G^{1,0}_{0,1}`,
  `G^{1,1}_{1,1}`, `G^{1,0}_{0,2}`) of a symbol, with `r = n` or `r = 1/n`.
  A compound argument (`MeijerG[{{}, {}}, {{a}, {b}}, x^2]`, wolframscript
  `x^(-a + b)*(x^2)^(a + (a - b)/2 + (-a + b)/2)*BesselJ[a - b, 2*x]`) or
  other `r` stay unevaluated, and `G^{1,1}_{1,1}` with `r = 2` orders its
  factors `z^(b/2)*(1 + Sqrt[z])^(-1 + a - b)` where wolframscript has
  `(1 + Sqrt[z])^(-1 + a - b)*z^(b/2)` (the Times order of a power of a
  symbol against a power of a sum holding its root).
- `DiscreteAsymptotic[Sin[n], n -> Infinity]` stays unevaluated;
  wolframscript returns one exponential branch written in `Cos[1/2]` and
  `Sin[1/2]`. Of the `Log` and `Exp` forms of factorials only `n!`,
  `Gamma[n]` and `Gamma[n + 1]` (times constants and exponentials) are
  reproduced: `Log[(2 n)!]`, `Log[Gamma[2 n]]`, `Sqrt[n!]` and `n! + 1`
  (`1 + (n^(1/2 + n)*Sqrt[2*Pi])/E^n` there) differ, as does
  `DiscreteAsymptotic[Gamma[n + 1], n -> Infinity]`
  (`E^(-1 - n)*(1 + n)^(1/2 + n)*Sqrt[2*Pi]`). `Log[n! 2^n]` comes out
  right up to the product `2^n*Sqrt[2*Pi]`, which wolframscript writes
  `2^(1/2 + n)*Sqrt[Pi]` (and `3^n Sqrt[6]` as `Sqrt[2]*3^(1/2 + n)`).
- Integrals through a quadratic radical `Sqrt[a + b x^2]` are reduced by
  substitution (`t = x/Sqrt[q]` for the even part, `u = Sqrt[q]` for the
  odd part) and come out right, but often not in wolframscript's form,
  which varies with the radicand: `Integrate[Sqrt[1 + x^2], x]` is
  `(x*Sqrt[1 + x^2])/2 + ArcTanh[x/Sqrt[1 + x^2]]/2` there, Woxi writes
  the `ArcTanh` as `(Log[1 + x/Sqrt[1 + x^2]] - Log[1 - x/Sqrt[1 + x^2]])/4`;
  `Integrate[Sqrt[1 - x^2], x]` is `(x*Sqrt[1 - x^2] + ArcSin[x])/2` there,
  Woxi has `ArcTan[x/Sqrt[1 - x^2]]` for the `ArcSin`;
  `Integrate[1/((x^2 + 4)*Sqrt[1 - x^2]), x]` is a pair of complex
  `ArcTan`s there and `ArcTan[(Sqrt[5]*x)/(2*Sqrt[1 - x^2])]/(2*Sqrt[5])`
  in Woxi; `Integrate[(1 + x)/((1 - x)^2*Sqrt[1 + x^2]), x]` is
  `Sqrt[1 + x^2]/(1 - x)` there, `-(Sqrt[1 + x^2]/(-1 + x))` in Woxi; and
  `Integrate[(1 + x)^2/(x^3*Sqrt[1 - x^2]), x]` writes its `ArcTanh` as
  `-3/2 Log[x] + 3/2 Log[-1 + Sqrt[1 - x^2]]` there. `Integrate[Sqrt[1 + x^2], {x, 0, 1}]` is
  `(Sqrt[2] + ArcSinh[1])/2` there (Woxi `1/Sqrt[2] + ArcSinh[1]/2`).
  Still unevaluated from the Rubi test suite of #3395:
  `x^3*ArcSin[x]/Sqrt[1 - x^4]` (needs `Sqrt[1 - x^4]/Sqrt[1 - x^2]`
  simplified to `Sqrt[1 + x^2]` inside integration by parts),
  `ArcSin[Sqrt[1 - x^2]]/Sqrt[1 - x^2]` (wolframscript
  `-1/2*(Sqrt[x^2]*ArcSin[Sqrt[1 - x^2]]^2)/x`), the elliptic `EllipticPi`
  case `Sqrt[2 + x^2]/(Sqrt[1 + x^2]*(a + b*x^2))` and the nested radical
  `(2 - Sqrt[x^2 + 1])*x^2/(Sqrt[x^2 + 1]*((x^2 + 1)^(3/2) - x^3 + 1))`.
- Rational integrals over a denominator with a repeated irreducible
  factor (Hermite reduction) keep the rational part and the logarithmic
  part as separate terms, where wolframscript sometimes takes a common
  numeric denominator out of both: `Integrate[1/(1 + t^2)^2, t]` is
  `(t/(1 + t^2) + ArcTan[t])/2` there and `t/(2*(1 + t^2)) + ArcTan[t]/2`
  in Woxi; `Integrate[(1 + t^3)/(1 + t + t^2)^2, t]` is
  `((12 + 24*t)/(1 + t + t^2) - 2*Sqrt[3]*ArcTan[(1 + 2*t)/Sqrt[3]] +
  9*Log[1 + t + t^2])/18` there. wolframscript does not always group
  (`Integrate[(1 - t^2)/(2 - t^2)^2, t]` is
  `t/(4*(-2 + t^2)) + (3*ArcTanh[t/Sqrt[2]])/(4*Sqrt[2])` in both).
- `Times` orders `x` after a radical of a power of `x`, and does not merge
  `x^2` into `Sqrt[x^2]`: Woxi gives `Sqrt[x^2]*x` and `x^2*Sqrt[x^2]`
  where wolframscript gives `x*Sqrt[x^2]` and `(x^2)^(3/2)` (likewise
  `x*(x^2)^(1/3)`, `x*Sqrt[x^3]`), although `Order[x, Sqrt[x^2]]` is `1`
  in both. `Integrate[Sqrt[x^2], x]` therefore prints
  `(Sqrt[x^2]*x)/2` (wolframscript `(x*Sqrt[x^2])/2`).
- `RotationMatrix[t, {a, 1, 0}]` with a symbolic component stays
  unevaluated (wolframscript's general formula carries `Conjugate` of every
  component).

## `Combinatorica`BooleanAlgebra` vertex order and coordinates (unverified)

`BooleanAlgebra[n]` is built as the Hasse diagram of the subsets of an n-set
(vertex `k` = subset with the bits of `k - 1`, one row per subset size).
Vertex/edge counts and connectivity are exact, but the edge ordering and the
embedding coordinates were not compared against `wolframscript`.

### `ImageEffect[img, {"PoissonNoise", s}]` scale convention (unverified)

Woxi draws each channel `v` as `s·Poisson(v/s)` (mean preserved, variance
`s·v`). The exact meaning of Wolfram's amount parameter could not be checked
against `wolframscript`, so the noise magnitude may differ.

## List plots (graphics comparison sweep, 2026-11)

- `Labeled[pt, label, Above]` etc.: the labels sit where wolframscript puts
  them, but wolframscript pads the image further (its y axis runs to 1.0
  for points up to 0.8; the `PlotRange` itself stays `{0, 0.8}`).
- `ListVectorPlot` resamples the interpolated data on `VectorPlot`'s regular
  grid; wolframscript places its arrows on an irregular (jittered) layout
  (295 arrows for both an 11 × 11 array and 16 scattered points).
- Not investigated in this round: `ListContourPlot` of scattered points
  (WL leaves the area outside the convex hull blank), `ListDensityPlot`
  with `InterpolationOrder -> 0` (WL's cells span `[i, i + 1]`) and
  `PlotLabels` placement for parametric `{x, y}` curves,
  callout leader shapes, and the RSolve-precision and NIntegrate sample
  divergences in the `list-plot-app-*` tests.

### `Show` cannot restyle a `ListDensityPlot`

```sh
woxi eval 'ExportString[Show[ListDensityPlot[{{1, 2}, {3, 4}}],
           PlotLabel -> "label"], "SVG"]'
# the plot, without the label
```

`ListDensityPlot` returns a pre-rendered picture without a symbolic
`Graphics[…]` structure, so options given to `Show` (`PlotLabel`,
`ImagePadding`, `ImageSize`, …) are dropped and other graphics cannot be
laid over it. WL returns a `Graphics` of a `GraphicsComplex` that `Show`
re-renders. (`DensityPlot`, `ReliefPlot`, `ArrayPlot` and `ListContourPlot`
carry a structure and do work.) Not verified against wolframscript's exact
output — none was available when this was found.

## Graphics primitives sweep leftovers (2026-11)

Found by the visual Graphics-Tests comparison; not fixed yet.

- `Thin` is clamped to 0.5 pt (WL 0.25).
- Graphics frames are drawn 1 pt wide in the theme gray; wolframscript uses
  0.5 pt in `GrayLevel[0.4]` (frame and tick marks).
- `GraphicsColumn[{ListPlot[…, PlotLabel -> …, AxesLabel -> …],
  ArrayPlot[…, PixelConstrained -> 1]}, Frame -> All, ImageSize -> 440]`
  (a 10201-point time series over a 201 x 500 array): Wolfram frames it
  422 x 372 with rows 199 and 173 tall, drawing the plot about 240 wide
  and shrinking the array to 367 x 147; Woxi frames it 440 x 451 and
  stretches both pictures to the full 440 width. (Measured off a stored
  front-end snapshot, not re-verified against wolframscript.)
- `GraphicsGrid[…, ImageSize -> 400]` of labeled graphics is 456 pt tall
  (wolframscript 414): wolframscript shrinks each item to about 81 pt across
  inside a 100 pt column, the layout rule is not decoded.
- `GraphicsRow[{Graphics[…, ImageSize -> 250], GraphicsColumn[{Show[Plot[…,
  ImageSize -> 200], …], Graphics[…, ImageSize -> 200]}]}, ImageSize -> {500,
  350}]` (a tall 19 x 27 picture beside a plot over a legend): Wolfram draws
  the left picture only about 128 pt wide (0.51 of its `ImageSize`) and the
  column about 207 pt wide, together spanning only about 365 x 218 pt of the
  500 x 350 picture; Woxi gives each cell half the width (left about 238 pt
  wide). Same undecoded shrink as the item above.
- `Show[BarChart[{a, b}, BarSpacing -> Large, PlotRange -> {-0.1, 1},
  Frame -> True, FrameTicks -> None, ImageSize -> {100, 200}, AspectRatio ->
  Full], Graphics[{Text[…, {0.5, 0.9}], Text[…, {2., 0.9}]}]]` (read off a
  notebook front end snapshot, no wolframscript at hand): Wolfram's frame
  runs from about -0.4 to 3.4 across, a whole bar step beyond the bars on
  either side, and keeps about 35 pt free below the frame although it has
  no ticks or label there. Woxi's frame hugs the bars (about 0.2 to 2.4)
  and fills the picture to its bottom edge, so a text centered on the last
  bar is cut off at the edge. Four snapshots of the same chart at different
  bar heights (`{0, 1}`, `{1, 0}`, two nonzero bars) and with one or two
  texts all show the same frame from about -0.45, so Wolfram's extent is
  fixed by the bar slots alone (as the invisible `Point` pair of a plain
  `BarChart` does); Woxi's follows the texts, from about 0.55 when only the
  text at 2. is drawn. The bars themselves (centered on 1 and 2, 2/3 wide)
  and the frame's width on the page agree. The plain-chart rule (fewer than
  five bars padded by 0.2 bar widths per missing bar) gives about 0.23
  here, so `BarSpacing -> Large` pads by a rule that is not decoded.
- `GraphicsRow` of pictures that each fix `ImageSize -> {w, h}`, with an
  `ImageSize` of its own, is laid out from a front end snapshot: the row is
  5% of its height taller than the pictures whatever `Spacings` says. The
  same rule for `GraphicsGrid`/`GraphicsColumn` and for pictures with only
  a width is not decoded (see the two items above).
- `GraphicsColumn[{Show[ParametricPlot[…], …, Axes -> False, PlotRange ->
  {{-r, r}, {-r, r}}]}, ImageSize -> {425, 425}]` (read off a front end
  snapshot, no wolframscript at hand): Wolfram draws the single square
  picture about 405 pt across, centered — 1/1.05 of the column on both
  sides — where Woxi fills the whole 425 pt.
- `GraphicsColumn[{Plot[…, ImageSize -> 200], ParametricPlot[{u, 0}, {u, 0,
  Pi}, PlotStyle -> {Thickness[0.1]}, ColorFunction -> …, Epilog -> {Line[…]}]},
  Center, -10, ImageSize -> {400, 400}]` (read off a notebook front end
  snapshot, no wolframscript at hand): the widths are decoded (pictures keep
  the proportions of their own `ImageSize`, an unsized one counting as 360,
  and the widest spans 1/1.1 of the column), the heights are not: Wolfram's
  two rows are about 4 pt further apart than Woxi's. In the same picture the
  thick colored line of the `ParametricPlot` runs about 15 pt past both ends
  of its `{0, Pi}` range, across the whole axis, where Woxi ends it at the
  range; and the tick labels at the two ends of an axis (`0`, `Pi`) sit
  about 30 pt below the axis while the middle one stays next to it.
- `Dashing[{0, d}]` with `CapForm["Round"]`: wolframscript's SVG shows short
  ticks, Woxi round dots.
- `Framed` labels in a list (`Framed[i, Background -> Yellow]`): Woxi adds a
  space before each comma, uses non-stretchy braces and tighter boxes.
- `Inset` of a nested `Graphics` with `Text`: the inner text does not scale
  with the inset.
- `Inset[g]` with no size, where `g` is a `Graphics` of automatic
  `ImageSize`, is laid out at `ImageSize -> Small` (180 points), decoded
  from the label spacing of `Inset[Graphics[Text[…, ImageScaled[…]]]]`
  epilogs in a snapshot of 300-point-wide plots. A snapshot of
  `Inset[Graphics[{PointSize[0.1], Point[{1, 0}]}]]` inside a
  300-point-wide `PolarPlot` suggests a slightly larger picture (about
  210 points), so the size may still depend on the enclosing graphic.
- `GraphicsGrid[{{g, plot}}]` where `g = Graphics[{Inset[photo, c], …},
  PlotRange -> {{1, 34}, {-32, 1}}, ImageSize -> 250]` and `photo` is a
  250 x 250 `Graphics[Raster[…], ImageSize -> 250]`: the notebook front end
  shrinks the grid to 472 x 250 pt and draws the inset photo about 1.13
  times the width of `g`'s cell, overflowing the plot range and cropped
  only by the cell edge. Woxi lays the cell out 273 wide and keeps the inset
  at 250, so it sits inside the plot range with a margin. Same undecoded
  grid layout rule as the items above.
- A plot label written as a product of a string and a number wrapper,
  `PlotLabel -> "opacity =" NumberForm[x, {3, 2}]`, is drawn by the
  notebook front end with the number first (`3.03 opacity =`); Woxi keeps
  the canonical `Times` order and draws the string first. Not checked
  against wolframscript, so whether `Times` or the label's TraditionalForm
  formatting reorders it is unknown.
- `PointSize[0.004]` points come out at r 0.43 instead of 0.5 pt.

## TraditionalForm typesetting leftovers (graphics comparison sweep, 2026-11)

- Evaluated sums are not put in TraditionalForm's term order. wolframscript
  writes `1 + x` as `x + 1`, `-1 + n` as `n - 1` and reorders the terms of an
  antiderivative (`-1/6 log(x^2 - x + 1) + 1/3 log(x + 1) + tan^-1(…)/√3`); it
  also splits a rational coefficient off a function factor inside such a sum
  (`1/3 log(x + 1)`, but a lone `Log[x]/3` is `log(x)/3`). Held sums keep
  their order in both. The ordering rule (not a plain reversal) is not
  decoded.
- A held product written without parentheses but parsed as nested binary
  operators, `1/(2 Pi I) S f[z]/(z - a) d z`, parenthesizes the left group
  (`(∮γ f(z)) ⅆz`): wolframscript reads it as one flat `Times`. Woxi's held
  tree cannot tell that chain from an explicitly parenthesized `(a b/c) d`.
  The root cause is the parser: in Wolfram `/` binds tighter than `*` and
  implicit multiplication (`Hold[a b/c]` and `Hold[a*b/c]` are
  `Times[a, Times[b, Power[c, -1]]]`, `Hold[a/b c]` is
  `Times[Times[a, Power[b, -1]], c]`), while Woxi parses `a b/c` as
  `Times[Times[a, b], Power[c, -1]]`. Wolfram's TraditionalForm then merges
  a nested `Times` holding a reciprocal into the fraction instead of
  parenthesizing it.
- `PlotLabel -> Binomial[15, k]` is drawn as the one-line text
  `Binomial(15, k)`; wolframscript typesets the stacked binomial. Plot labels
  are drawn as text markup, which has no 2D boxes except fractions.
- `Grid[{{…, StandardForm[expr]}}]` cells are text: StandardForm 2D boxes
  (a radical over a fraction) are not laid out.
- A `Sum`/`Product` inside a `Column` item sets its limits as scripts (as in
  wolframscript); the same sum at a `Grid` cell or `Row` item level is not
  covered.
- A `Text[…]` item of a `Grid` is set at script level 0 (full-size
  fraction, stacked `∑`/`∏` limits), as the front end draws it. A `Text[…]`
  shown on its own is still set one script level down (fraction at 0.75),
  which is inconsistent with that; which of the two a bare `Text[a/b]`
  follows in the front end is not verified. A graphics label whose string is
  only one inline `\!\(\*FractionBox[…]\)` is set at full size, as a
  Demonstration's snapshot shows; the 0.75 reduction of an inline fraction in
  a string with running text around it is not verified.
- A held `Sum`/`Product`/`Integrate` in StandardForm (`ToBoxes[HoldForm[
  Product[f[n], {n, 1, 4}]]]`, a notebook output, a bare `Column` item) is
  typeset as the call `Product[…]`; wolframscript makes the `∏` boxes
  (`UnderoverscriptBox`). Only the TraditionalForm path and the one-line
  item text write the sign.
- A TraditionalForm expression drawn in a graphic's text (a polynomial
  `PlotLabel` such as `x^3 - 2 x^2 - 3 x`) has no space around its infix
  operators: Woxi draws `x³-2x²-3x`, Wolfram's front end `x³ − 2x² − 3x`.
  The box-to-SVG renderer is shared with output cells, whose tests expect
  tight operators, so spacing them only inside graphics needs its own pass.

## Layout and form wrappers (graphics comparison sweep, 2026-11)

- `Short[expr, n]` keeps parts from both ends while they fit a width budget
  calibrated against `ToBoxes[Short[…]]` (70 characters for one line, 108
  for two, about 58 more per further line, each part counted at its
  estimated typeset width plus one for its separator). The counts match for
  integer and symbol lists on one line (`Short[Range[1000]]` keeps 11 + 11),
  but can be off by one elsewhere (`Short[Range[1000], 3]`: WL 25 + 25,
  Woxi 25 + 24); WL's real rule measures typeset widths. A multi-line
  `Short` is drawn on one line rather than wrapped, and `Short` does not
  shorten inside a single over-wide part.
- `Grid` column padding: Woxi pads every column by 12 points (6 per side)
  around 8.4-point characters, wolframscript by about 2.5 points around
  7.9-point characters, so `Grid[{{a, b}, {c, d}, {e, f}}]` is 41 points
  wide vs 21. Changing the default padding re-lays out every grid.
- `TableForm` of stacked fractions (`TableForm[Table[1/(i + j), …]]`) draws
  the fractions at full size; wolframscript shrinks them (SVG 141×164 vs
  123×94).
- `ItemSize` text wrapping breaks at spaces using two characters per em,
  and inside a word only when the word is wider than a whole line (as
  wolframscript does, "cont"/"ent"), so its break points can differ (the
  desktop front end instead ends such a broken word in a hyphen, e.g.
  "nam-"/"e" for `ItemSize -> 3` at 16 pt);
  wolframscript does, "cont"/"ent"; a number, decimal point included, is
  cut into pieces ending in a hyphen, "0.50-"/"0"), so its break points
  can differ;
  wolframscript also aligns the cells of a row on their first baseline. Row heights from `ItemSize -> {…, {h…}}` are approximate.
- `FontWeight -> "Thin"`/`"Black"` are written to the SVG
  (`font-weight="100"`/`"900"`), but the embedded Atkinson house font has
  only regular and bold weights (plus their italics), so they draw regular.
- `Underscript[x, "_"]` (a one-character accent) is drawn as an underlined
  `x` rather than a separate `_` below it.
- `BarLegend` labels use an ASCII hyphen-minus (`-10`) where wolframscript
  draws a minus sign (`−10`). Continuous bars now use SVG gradients.

## Plot styling and labeling options (graphics comparison sweep, 2026-11)

- Structured mathematical plot titles and legend entries now use native
  layout boxes, including stacked fractions, binomials and joined radicals.
  Some curve annotations and explicit tick labels still use text markup;
  a `Plot`'s `Ticks -> {{Pi/2, 3 Pi/2}}` labels read `π/2` rather than
  stacked fractions (a `Graphics` axis already stacks them).

  Some curve annotations still use text markup.
- `PlotTheme -> "Monochrome"` in a list plot draws every series black but
  without the theme's per-series `PlotMarkers` shapes.
- `Callout[f, label, Above]` puts the label straight above its anchor with
  a vertical leader; WL offsets it to the side along a curved leader.
  `PlotLabels -> Automatic` leaders are straight where WL draws a dog-leg,
  and a `Placed[label, Above]` at the first point of a curve is centered on
  it (overlapping the y axis) where WL keeps it clear of the axis.
- `PlotPoints -> n, MaxRecursion -> 0` samples evenly; WL jitters the
  initial samples, so the polyline vertices differ.
- `EvaluationMonitor` sees Woxi's own adaptive samples (close to uniform),
  not WL's (clustered at the extrema); a `Plot` of a step function draws
  each step only between the samples either side of a jump.
- An automatically sized `GraphicsRow` of several pictures fits them into
  640 points; a row of variables holding already-rendered plots is not
  re-laid out at the cell width.
- `GraphicsRow[{GraphicsColumn[{g, Plot[…, ImageSize -> {150, 100}]}], …}]`
  (two columns of an unsized picture over a sized plot), read off a
  notebook front end snapshot, no wolframscript at hand: Wolfram's row is
  about 640 points wide, Woxi's 756 (each column takes the full 360-point
  width of its unsized picture).
- A negative numeric `Spacings` of a `GraphicsRow`/`GraphicsColumn`/
  `GraphicsGrid` overlaps the cells by that share of a 360-point cell
  (`Spacings -> -180`: half a cell apart), decoded from a rendered
  notebook picture rather than from `wolframscript`; a positive one is
  still a fixed gap in points. In such a row WL draws a `Graphics3D` with
  an infinite `ViewPoint` (`{0, -Infinity, 0}`) about as tall as the whole
  `ImageSize` and lets it spill over its cell; Woxi fits it to the cell.
- `GraphicsRow[{Show[g3d, …, ImageSize -> {50, 50}], Plot[…, Frame ->
  True]}, Spacings -> -10, ImageSize -> {600, Automatic}]` with a tall 3D
  picture (read off a front end snapshot, no wolframscript at hand):
  Wolfram draws the 3D picture about 0.65 times as tall as the plot's
  frame, Woxi about twice as tall (both give it a narrow cell and the plot
  the rest of the row); the rule sizing a 3D cell against a plot is not
  decoded.
- A per-position horizontal `Spacings -> {{s1, s2, …}, v}` of a
  `GraphicsRow` (position `i` the gap left of column `i`) resolves a
  negative gap as the same share of a 360-point cell as a single negative
  `Spacings`, scaled to the average cell width. A rendered notebook picture
  of pictures 130 and 270 points wide suggests WL overlaps them by the full
  `-s` points instead; a negative leading margin `s1` is ignored, where WL
  seems to shift the row.

## Plot ranges and ticks (graphics comparison sweep, 2026-11)

Decoded and fixed: the crossing-label rule (a label at the axes crossing is
dropped only when the other axis runs more than 2.6 pt past it on the label's
side), the function-plot zero reach (an automatic range within 0.1228 of its
span from 0 is extended to it), constant curves (`0..2 c`), `Automatic`/`All`
x ranges from the sampled points, the 1e-6-step inset of the end samples,
`Show` keeping the first plot's range, and Graphics ticks on the plot step
rule. Still open:

- The automatic outlier clipping of function plots depends on where the
  samples fall: `Plot[{x^(1/4), x^(3/4), x^(3/2), x^(7/2)}, {x, 0, 2}]` tops
  out at 3.81 (WL 3.77, so Woxi labels a `4`), `Plot[Tan[x], {x, 0, Pi/2}]`
  at 8.50 (WL 8.24), `Plot[x^2, {x, 1, 10}, ScalingFunctions ->
  "Reciprocal"]` at 0.360 (WL 0.349). Woxi weighs its quantiles by x
  stretch over its own adaptive samples; WL's sample set differs.
- Pole spikes reach different heights because the adaptive refinement
  lands at different distances from the pole:
  `LogLogPlot[Abs[10^2/((I w)^2 + 100)], {w, 1, 10^5}]` peaks near 900
  (WL 137, which then also ticks every 2 decades instead of every 3), and
  the `Abs[Gamma[z]]` log plot spikes differ the same way. The coarse
  `PlotPoints -> 5`/`MaxRecursion -> 0` grids differ from WL's initial grid
  for the same reason.
- `PlotRange[Plot[…, PlotRange -> h]]` reports `{-h, h}` for x too; WL keeps
  the iterator domain. A log axis reports original values where WL reports
  the scaled ones.
- `ListPolarPlot` pads its symmetric range 5 % on both axes; WL pads x by
  2 % and y by 5 % (`±1.399` data radius: WL x axis ends at `±1.43`).
- `PlotTheme -> "Business"` (`GridLines -> {None, Automatic}`) draws a grid
  line at every y tick; WL leaves out the outermost ones (`±1.0` of a
  sine). With an explicit `GridLinesStyle`, WL draws those outermost lines
  in it but the interior ones in a darker default, so the automatic grid
  lines carry two styles; not decoded.
- `PlotTheme -> "Classic"` matches a WL rendering in curve color
  (`Hue[0.67, 0.6, 0.6]`), solid `GrayLevel[0.5]` grid lines, a black frame
  and serif labels; the hues after the first (stepped by the golden angle),
  the default curve thickness and the grid line thickness were not checked
  against `Charting`ResolvePlotTheme["Classic", Plot]`.
- Label-driven range widening is still missing: `LabelingFunction` /
  `Callout` labels of `ListPlot` do not widen the range (WL makes room so
  the top label is inside), `LabelingFunction -> Above` does not pad the
  range up, and callout placement does not alternate sides as WL does.
  A `PlotLabels -> Placed[…, Above]` label does not pad the range either
  (WL's y axis then runs to 1.5 for a sine).
- `FrameTicks -> {{f, None}, {f, None}}` with a tick function and
  `PlotRangePadding -> None` on a `ListPlot`: both are ignored (the
  wolframscript reference itself errors, so the target is unclear).

## 3D graphics (graphics comparison sweep, 2026-11)

Fixed this round: Ellipsoid/Parallelepiped/Simplex/CapsuleShape,
ListContourPlot3D, StreamPlot3D, perspective camera and picture size,
PlotRange clipping of curved solids, ViewPoint -> Top/Front, cylinder and
cone bounds/rims, VertexColors, Plot3D's BoundaryStyle/Mesh/MeshStyle/
MeshFunctions/MeshShading/RegionFunction/Filling/PlotLegends, smooth
RegionPlot3D, per-level ContourPlot3D colors, solid VectorPlot3D arrows,
GraphPlot3D of a Graph. Later: smooth (Gouraud) shading of curved
primitives and plot surfaces — each facet is lit at its corners and filled
with an SVG linear gradient, the least-squares single-direction fit of the
three corner colors (rms error about 0.1–1.2 levels of 255 under the
default colored lights, at most ~6 on a coarse surface) —, coplanar faces
drawn in primitive order, lines ordered against large faces, rounded `Tube`
ends and corners and the slim `Arrow[Tube]` head, upright z axis label,
`EdgeForm[Dashed]` with an inherited edge style, `FaceGrids`, `AxesEdge`,
unlabeled ticks, ContourPlot3D's default mesh and gradient normals,
scattered ListPlot3D drawn on its own triangulation, BarChart3D /
RectangleChart3D / Histogram3D / BubbleChart3D built as wolframscript's
`Graphics3D`, PieChart3D's view, colors and smooth wall. Later still: automatic 3D tick
steps (and automatic `FaceGrids` spacing) are the smallest of 1, 2 and
5 × 10^k leaving fewer than five intervals, so a 0..10 axis steps by 5 and
a unit sphere's by 0.5, as in wolframscript. What still differs:

- Smooth shading interpolates colors linearly across a facet (Gouraud), so
  a sharp highlight or the edge of a colored light still shows the
  facets faintly where wolframscript (an embedded raster) lights per pixel.
  A gradient varies along one direction only; where the red, green and
  blue gradients of a facet point different ways (colored lights), the
  fill is their best single-direction approximation.
- Curved surfaces cost SVG size: a lone sphere is ~200 KB (68 KB flat), a
  50 x 50 Plot3D ~1.6 MB (0.8 MB), ContourPlot3D with its mesh ~2 MB.
- The painter's sort splits only triangles that pass through each other;
  a cycle of three or more mutually overlapping, non-intersecting
  triangles is broken by centroid depth. Plot3D/ContourPlot3D surfaces
  and scattered-point ListPlot3D surfaces still sort by centroid depth
  (their mesh lines are merged in by depth); a gridded ListPlot3D draws
  its cells from the far side of the grid to the near one. Axis lines are
  drawn over the scene rather than hidden behind it.
- StreamPlot3D seeds: wolframscript starts from a lattice 10% inside the
  box and tops it up from the twice-as-fine lattice, nearest the center
  first, whatever the field — as Woxi does. Among the points equally far
  from the center wolframscript's order is lattice order with the
  all-negative point last (`StreamPoints -> 10` adds `(-,-,+)` and
  `(-,+,-)` of the inner 2×2×2 cube); Woxi keeps plain lattice order, so
  it adds `(-,-,-)` and `(-,-,+)`. Lines stop at the box only; WL's color
  scaling over the lines is approximated by the drawn lines' magnitude
  range.
- VectorPlot3D: wolframscript places its arrows on a jittered layout (221
  of them by default, 64 for `VectorPoints -> 4`); Woxi uses the cell
  centers of an n³ grid (n = 6 by default). Heads are hexagonal.
- SliceDensityPlot3D: wolframscript jitters its sample positions randomly
  (the center planes sit at e.g. `x = 0.00053`), so `x y z` on
  `"CenterPlanes"` shows a gradient of tiny random-sign values; Woxi samples
  the planes exactly and draws one color. Slice outlines are not drawn.
- ListPlot3D `InterpolationOrder -> 0` (flat tiles with gaps between
  them, and WL's automatic outlier clipping of the z range) is not
  implemented: Woxi draws the interpolated surface.
- SphericalPlot3D and RevolutionPlot3D draw the default mesh (15 lines of
  each parameter, snapped to their sampling grid, and the surface's edges);
  SphericalPlot3D draws the edges as separate lines where wolframscript
  joins them into one. RegionPlot3D draws neither its default mesh nor the
  black curves where a surface meets the box; RegionPlot3D,
  RevolutionPlot3D and SphericalPlot3D surfaces are still shaded flat.
  RevolutionPlot3D flattens the box of a plain profile `z = f(t)` to
  `BoxRatios -> {2, 2, 1/GoldenRatio}` as wolframscript does, but keeps the
  x/y ratio 1 for a partial sweep (wolframscript: `{2, 1, …}` for
  `θ ∈ [0, π]`).
- RevolutionPlot3D drops outlying heights from its automatic vertical range
  with WL's quantile rule (as Plot3D does), but takes the quantiles over its
  uniform sampling grid, so the cut-off height of a profile with a pole
  (`-1/t` on `{t, 0, 4}`: about `-3.03`) differs slightly from
  wolframscript's adaptively sampled one. Heights beyond the range are
  flattened onto the box face instead of cut away.
- DensityPlot3D's default `OpacityFunction` (mid values transparent) is
  not reproduced: the voxels stay near opaque.
- DensityPlot3D (a `Raster3D`) draws its voxels as sharp-edged translucent
  cubes; wolframscript's volume rendering blends neighboring voxels, so
  their edges look blurred. A vector SVG can approximate it with a
  `feGaussianBlur` over the voxel faces, but the 3D painter has no way yet
  to mark which of its triangles form a volume.
- `PlotTheme -> "Marketing"` and `Exclusions`/`ExclusionsStyle` in Plot3D
  are ignored. ParametricPlot3D honors `Exclusions -> Automatic` (cutting
  surfaces and curves open where a condition of an `If`, `Which`,
  `Piecewise`, `Boole` or `UnitStep` in the body flips and the plot jumps)
  and `Exclusions -> None`, but no explicit exclusion lists and no
  `ExclusionsStyle`.
- A line behind a translucent surface (`Opacity[0.56]`) is drawn over it at
  full strength; wolframscript blends the surface over the line, so the
  stretch behind it shows dimmed.
- 3D charts: the translucent backdrop panels wolframscript puts behind
  BarChart3D and RectangleChart3D (`Scaled` polygons with `VertexColors`)
  are not drawn; BubbleChart3D's largest bubble is a fifth of the data's
  smallest extent (wolframscript's is up to 1% smaller). BarChart3D with
  `ChartLabels` or
  `ChartLegends`, PieChart3D and SectorChart3D keep Woxi's own chart
  renderer (no axes, square framing). DensityPlot3D's volume is as listed
  above.

## Graphics review follow-up (2026-11-05)

Fixed the saved visual review notes for custom `BarChart` functions (including
rounded rectangles through the canonical Graphics renderer), mixed
`BoxWhiskerChart` element specifications and Student t mean diamonds,
`ViewProjection -> "Orthographic"`, `Placed` labels in `EdgeLabels`, portable
long arrows in script layouts, TraditionalForm arithmetic spacing in grid
cells, finite `LabelingSize` on function plots, custom arrowhead paint order,
and the measured monospace width of padded base-number table cells.

The `SliceDensityPlot3D[x y z, "CenterPlanes", …]` sampling difference listed
above is an exact-zero field on all three slices. Its graphics comparison now
uses `x + y + z` so it exercises actual gradients without depending on
Wolfram's random perturbations of the slice positions. Exact zero slices
remain exact in Woxi.

The headless Wolfram Engine initially exported the front-end-only boxes
containing ``FE`Evaluate[FEPrivate`TruncateStringToWidth[…]]`` for finite
`LabelingSize` instead of the graph. This reference-generation problem was
resolved in the graphics comparison harness: within `UsingFrontEnd`,
a scoped ``FE`Evaluate`` definition sends the truncation operation
to ``MathLink`CallFrontEnd[FrontEnd`Value[...]]`` before SVG export. The original
`LabelingSize -> 30` example now exports a 190 pt high graphic without internal
code. Woxi renders the truncated labels, keeping short labels intact.


### Saved graphics review fixes (2026-11-05, second pass)

Corrected styled frame measurement and asymmetric margins, inactive integral /
sum / product notation, joined-list gaps at missing samples (including spline
interpolation), parametric mesh functions with the actual third parameter,
Wolfram's thin axes strokes, inset-relative arrowhead sizes, filled boundary meshes
with holes and edge styles, mesh vertex indices, implicit / Boolean / affine
region pictures, and connected radicals in ordinary table cells. Invalid
stored frame tick callbacks now draw Wolfram's red error frame; inline tick
functions resolve against the numerical axis ranges.

Finite `LabelingSize` now renders labels with Wolfram's Text-style width
measure and three-dot truncation. The corresponding repaired reference is
valid for reviewing Woxi's output.


## Bar charts for slides (2026-11-10)

Found rendering a commits-per-month `BarChart` for a slide deck. Fixed:
`Text[expr, pos, offset, dir]` reads `dir` in screen space (in `Graphics` and
in a plot's `Epilog`, which ignored it before); `BarChart` honors
`Style[label, size]`, `TicksStyle`, `LabelStyle`, `AxesLabel` and
`PlotLabel` sizes and an explicit `ImagePadding`; `LabelStyle` sizes an
unframed `Plot`'s tick labels; a zero-area `Rectangle` keeps its `EdgeForm`
line; exported `Text` carries a sans-serif `font-family` itself. A negative
lower `PlotRange` bound on `BarChart` was already honored.

These were not compared against `wolframscript` (none was available in the
session) and still need checking:

- `Text["2024-09", …]`: the `-` looks longer in wolframscript's PNGs. Woxi
  draws the string's own hyphen-minus; whether WL typesets it as a minus sign
  or en dash, or only its font's hyphen is wider, is open.
- `|` in a bold `FontFamily -> "Helvetica"` `Text` is short in Woxi's PNG
  export where the machine has Helvetica (whose bar spans only the cap
  height); without Helvetica the rasterizer falls back to Atkinson
  Hyperlegible, whose bar is full height. Likely a font, not a glyph-choice,
  difference.
- `GeometricTransformation`/`Scale` around a `Text` with a direction maps the
  direction through the linear part (`{dx sx, dy sy}`), as for any vector.
- `ImagePadding -> {{l, r}, {b, t}}` with an `All` side is honored per side
  by `BarChart`; `Plot` treats any `All` side as a fully automatic padding.
- `BarChart` `AxesLabel` / `FrameLabel` take only the size of their
  `Style[…]` (not its color or weight), and big tick labels show the known
  Arial-versus-Atkinson width gap more: at 30 pt the first glyph of a long
  left tick label touches the image edge.
- A `PlotLabel` holding a stacked fraction (`Row[{…, a/b, …}]`, also inside
  `Style[…, size]`) is typeset as one picture by the box layout, whose text
  is set in the monospace typesetting font; Wolfram keeps the title's
  proportional font, so such a title comes out wider than the reference.

## Unit conformance follow-up (2026-11-06)

Verified against Wolfram Engine 15.0.0 for Mac OS X ARM. The launcher did
not auto-detect the installed kernel; the reference runs used
`WOLFRAMSCRIPT_KERNELPATH` pointing at the app bundle's kernel.

Fixed the reported runtime differences:

- `N[machineReal, p]` preserves machine precision at every requested precision.
- City latitude/longitude carry angular units. All 67 bundled cities have
  verified coordinates and labels, with 398 disambiguation matches. Qualified
  query shapes and unknown-name/property results agree with the reference.
  The table remains a static subset; its existing population estimates are
  retained separately from the verified coordinate/identity data.
- Mars/Ceres entity orbital measurements retain their reference precision,
  independently of the secular elements used for the two-body ephemeris.
- All 51 gradient display names are verified, including hyphenated color
  pairs and `"CMYK colors"`.
- `Quartiles` uses the canonical `Quantile` interpolation and the exact-number
  ordering shared with Sort, preserving rationals and large integers. Box geometry, whiskers and means retain
  exact data; outliers use the reference's inset glyphs and marker styles.
- Mirrored chart axes and probability scales retain symbolic
  ``Charting`ScaledTicks`` callbacks, resolving them only when drawing.
  `Spacer[0]` is a zero-width label, not a space that adds image padding.
- Distribution-chart quantile rectangles carry their rounding option;
  density columns use a shaded `GraphicsComplex` and one bounding rectangle.
- BarChart3D draws the twelve backdrop panels. The canonical 3D renderer
  resolves their `Scaled` coordinates from the scene bounds and handles
  uniform opacity in vertex color directives.
- VectorPlot preserves the LAB gradient in its symbolic primitives;
  StreamPlot3D uses unquantized RGB triples for vertex colors. VectorPlot3D
  uses `VectorColorFunction`, and a constant field
  keeps the default series blue when the unsupported `ColorFunction` option
  is given.
- Grayscale rasters retain scalar data and a value range, while automatic
  raster tick labels retain numeric types. Explicit tick-label types survive.
- ProbabilityScalePlot supports the Weibull transform and exact point sizes.
  Point-size directives retain their expression through serialization and Show.
- Explicit bar legends acquire their default options and placement function.
  Show with `PlotRange -> All` combines sampled extents rather than reverting
  to the function plots' unsampled interval endpoints.

The geometry regressions now expand `GraphicsComplex` indices before reading
coordinates, distinguish mesh paths from the region boundary, account for
rotation and translation of paired density curves, and locate the vertex
array by its head rather than a wrapper-dependent Part path. Palette tests
check the plotted series colors, rather than also counting highlight/default
style metadata. Tick-label drawing is checked in SVG tests because Wolfram
can keep labels in axis specifications instead of Text primitives. VectorPoints
checks density and solid-arrow structure; exact sampling layouts differ by
reference version (the earlier sweep observed 64 arrows for 4, this version 49).
These checks retain their local geometry/rendering coverage.
Raster probes accept scalar or RGB data and normalize sparse arrays before
reading pixel values; streamline probes preserve RGB triples instead of
flattening them into scalar numbers.

Two automatic-range probes differ only in the last few binary digits and
use the verifier's existing numeric-tolerance comparison, preserving their
printed structure: ListLinePlot's lower y bound is `2.8888888888888955` in
Wolfram versus `2.888888888888889`, and the all-range ListPlot's lower x bound
is `0.916666666666669` versus `0.9166666666666666`.

Two invalid-input reference cases remain excluded individually:

- `QuantilePlot[{1, 2}, x]` repeatedly terminates with
  `TerminatedEvaluation[RecursionLimit]`, even after isolation to one case.
- `PairedSmoothHistogram[x, y]` constructs a malformed graphic containing
  unresolved Part and private Charting expressions instead of rejecting
  non-data arguments. Woxi retains its unevaluated-form regression.

The verifier bisects kernel evaluation failures without startup retries,
reports isolated failures as errors, and excludes unfinished comparisons from
its pass count. Neither of these two inputs is classified as a cold-start
flake; other valid inputs of both functions remain in reference comparisons.


### Mixed sine/tangent integrals need hypergeometric primitives

Verified with `wolframscript` on 2026-11-06 (diff-fuzz seed
1793914225895660000, case seed 13215040516269365654):

```wolfram
Integrate[(Tan[2 x] + Sin[x y]) Sin[x y], x]
```

Woxi leaves the integral unevaluated. Wolfram returns a combination of four
`Hypergeometric2F1` terms with parameters `±y/4` and `1 ± y/4`, together
with the elementary primitive of `Sin[x y]^2`. Integrating the remaining
`Sin[b x] Tan[a x]` product requires a hypergeometric integration rule.
The minimized polynomial-times-tangent case `Integrate[x Tan[x], x]`
is supported by a finite polylogarithmic integration-by-parts recurrence;
it does not resolve the original mixed-frequency trigonometric integral.

Seed 1794026622041900000 also found
`Integrate[(Tan[x+y]+Sin[2*x]^3)*Sin[x*y],x]`. Wolfram returns
hypergeometric terms for the shifted tangent product and elementary
sine terms for the remaining product; Woxi leaves the integral unevaluated.
The minimized polynomial `Integrate[(x+y)*x*y,x]` now preserves the
external `y` factor and matches Wolfram, independently of this missing rule.

### Powered sine/cosine product integrals retain shifted-angle grouping

Powered products now integrate through the shared `TrigReduce` path.
For `Integrate[Cos[x+y]*Cos[x*y]^2,x]` (seed 1794031159154931000),
Woxi returns `Sin[x+y]/2 + Sin[x+y-2*x*y]/(4*(1-2*y)) +
Sin[x+y+2*x*y]/(4*(1+2*y))`. Wolfram angle-expands the first sine,
reverses the first variable denominator, and collects the terms over `4`.
Wolfram verified the derivative of Woxi's form exactly on 2026-11-07.

### Higher tangent harmonics retain RootSum primitives

Tangent products with commensurate linear frequencies now use rational
substitution, matching Wolfram for frequency pairs `1:2`, `1:3`, and `2:3`
(including scaled and symbolic common frequencies). For
`Integrate[Tan[x]*Tan[4*x],x]` and `Integrate[Tan[x]*Tan[5*x],x]`,
Woxi retains quartic `RootSum` primitives from the shared rational
integrator. Wolfram instead gives explicit radical/logarithmic or
inverse-hyperbolic forms. Verified on 2026-11-07 while investigating
fuzz seed 1794028247483472000.

### Rational-integral scaling retains an outer denominator

Verified with `wolframscript` on 2026-11-06, diff-fuzz seed
1793998012131898000:

```wolfram
Integrate[(x^3 - 2 x^2 - 2 x)/(1 - 3 x - 4 x^2), x]
```

Woxi returns `(11*x - 2*x^2 + (39*Log[1 - 4*x])/20 -
(16*Log[1 + x])/5)/16`; Wolfram distributes the outer factor, returning
`(11*x)/16 - x^2/8 + (39*Log[1 - 4*x])/320 - Log[1 + x]/5`.
The values agree, but the symbolic output does not.

### Shifted cosine times tangent powers stays unevaluated

The same run found:

```wolfram
Integrate[Cos[x + y] Tan[x]^3 (Tan[x] + Sin[x + y]), x]
```

Woxi leaves the integral unevaluated. Wolfram returns an elementary
antiderivative involving `Sec[x]^3`, shifted sines and cosines,
`Log[Cos[x]]`, and `ArcTanh[Tan[x/2]]`. The shrinker reaches
`Integrate[Cos[x + y], x]`, but that is the separate angle-expansion
discrepancy documented above, not a reproducer for the missing product rule.

Seed 1793999916799759000 also found
`Integrate[Sin[x + y] Tan[3*x], x]`: Woxi leaves it unevaluated while
Wolfram returns an elementary primitive with `ArcTanh[Tan[x/2]]`,
`Log[1 +/- 2*Sin[x]]`, and shifted half-angle `ArcTanh` terms. This
integer-frequency case does not require the hypergeometric primitive
of the symbolic-frequency sine/tangent gap above.

### TrigReduce leaves tangent powers in mixed sums

Single tangent/cotangent products now use the shared product-to-sum
identities, including their hyperbolic counterparts. Diff-fuzz seed
1793998974438453000 found a remaining power case, verified on 2026-11-06:

```wolfram
TrigReduce[Sin[x y]^3 Tan[x] + Tan[x]^2]
```

Tangent powers now reduce numerator and denominator through the shared
sine/cosine power identities. Wolfram writes the tangent-square contribution
within this mixed sum as `(Sec[x]^2 - Cos[2*x]*Sec[x]^2)/2`.
For the standalone `TrigReduce[Tan[x]^2]`, both implementations now return
`(1 - Cos[2*x])/(1 + Cos[2*x])`, reducing both numerator and denominator.

Diff-fuzz seed 1794011902339689000 (2026-11-07) also found
`TrigReduce[Cos[x y]^2 Tan[x]^2]`. Both sides now fully reduce the product,
but Woxi orders `Cos[2*x - 2*x*y]` before `Cos[2*x]`; Wolfram puts it after
`Cos[2*x*y]`. The minimized `TrigReduce[Cos[y]^2 Tan[x]]` leaves
`(Sec[x]*Sin[x - 2*y] + Sec[x]*Sin[x + 2*y] + 2*Tan[x])/4` in Woxi;
Wolfram factors it as `(Sec[x]*(2*Sin[x] + Sin[x - 2*y] + Sin[x + 2*y]))/4`.
The evaluator simplifies `Sec[x]*Sin[x]` back to `Tan[x]` before common
reciprocal-factor extraction. The reversed numerator/denominator signs for
`TrigReduce[Coth[x]^3]` are now normalized, along with circular cotangent
powers (seed 1794037683798353000). The remaining product-ordering and
reciprocal-factor cases are equivalent expressions with different presentation.

Seed 1794016680256839000 also found the call-argument ordering variant
`TrigReduce[Sin[x]+Sin[x*y]-Tan[x*y]*Cos[x]^2]`: Woxi places
`Sec[x*y]*Sin[2*x-x*y]` before `Sin[x]` and `Sin[x*y]`, while Wolfram
puts those single sine terms first. This is the same compound-argument
ordering issue as the cosine product above (verified 2026-11-07).

Seed 1794015443102756000 found the cubic mixed-sum variant
`TrigReduce[Tan[x+y]^3 + Cos[x+y]*Cos[2*x]^3]`. Woxi combines the result
over the reduced cosine denominator; Wolfram retains `Sec[x+y]^3` and
`Sec[x+y]^2*Tan[x+y]` terms. The minimized `TrigReduce[Tan[x]^3+x+y]`
also rewrites the polynomial terms into reciprocal-trig products in Wolfram,
so simply changing the tangent power's own representation is insufficient.
Verified on 2026-11-07; this remains part of the mixed-sum convention gap.

Seed 1794037683798353000 adds
`TrigReduce[(Tan[2*x]-Cos[x*y])*Tan[2*x]^3]`. Wolfram keeps a common
`Sec[2*x]` outside the numerator, inserting compensating `Cos[2*x]`
factors on its sine terms. Woxi cancels those factors, leaving `Sec[2*x]`
on only some numerator terms. Wolfram simplifies the difference to zero.
The minimized `TrigReduce[2*Tan[2]^3]` now retains its numeric factor
outside the reduced sine numerator, matching Wolfram.

Seed 1794031159154931000 also found
`TrigReduce[Cos[2*x]*(Tan[x]-Sin[x*y]^2)]`: Wolfram expands through
complex conjugate pairs multiplied by `Sec[x]`, while Woxi retains a
short real trigonometric sum. The minimized `TrigReduce[Tan[x]-Sin[x]^2]`
is `(-1+Cos[3*x]*Sec[x]+4*Tan[x])/4` in Wolfram, compared with
`(-1+Cos[2*x]+2*Tan[x])/2` in Woxi. These are equivalent forms.

Seed 1796848600546391000 (2026-12-09) found the same split through
`TrigExpand`, which reduces a sum of several trigonometric terms first.
Wolfram's `TrigReduce` keeps a secant factor for a square tangent beside
another term, while Woxi reduces everything over a common cosine
denominator:

```text
TrigReduce[Tan[x]^2 + Sin[x]]
  Wolfram: (Sec[x]^2 - Cos[2*x]*Sec[x]^2 + 2*Sin[x])/2
  Woxi:    (2 - 2*Cos[2*x] + Sin[x] + Sin[3*x])/(2*(1 + Cos[2*x]))
TrigExpand[Tan[x]^2 - Cos[x]]
  Wolfram: -1/2 - Cos[x] + Sec[x]^2/2 + Tan[x]^2/2
  Woxi:    -1/2 - Cos[x]/4 - (3*Sec[x])/4 + Sec[x]^2/2 + (3*Sin[x]*Tan[x])/4 + Tan[x]^2/2
```

A lone square keeps the common denominator in both systems
(`TrigReduce[Tan[x]^2]` is `(1 - Cos[2*x])/(1 + Cos[2*x])`). The two
results are equal.

### `TrigToExp`: when to expand (RESOLVED 2026-12-15)

Decoded on a random battery of about 360 expressions. WL substitutes each
function by its exponential form, a coefficient times a sum. `Cos[x]` becomes
`(E^(-I*x) + E^(I*x))/2` and `Sin[x]` becomes `I/2*(E^(-I*x) - E^(I*x))`.
The phase is `I` times the argument, threaded over a sum. WL returns
`Expand` of that when its `LeafCount` is less than 1.5 times the raw form's
(1.4848 expands, exactly 1.5 does not). It transforms inside
`NumericFunction` heads and threads over relations, rules and logic, but
leaves other heads (`g[Cos[x]]`, `Hold`, `:>`) alone. Woxi follows the same
rule, which also resolves the grouping cases cataloged here before
(`TrigToExp[Tan[x]^2 - Sin[3x] + Sin[x]]`, `TrigToExp[x (Cos[y] - Cos[x])]`).

### N of constants prints different guard digits

In the same run, `N[E, 22]` prints these values:
Woxi prints ``2.71828182845904523536028747135266249776`22.`` and
Wolfram prints ``2.71828182845904523536028746877783245151`22.``.
The requested 22 digits agree; the extra displayed working digits do not.
This remains a byte-for-byte output gap, separate from the small-rational
binary-grid rounding cases documented above.

Diff-fuzz seed 1794003161694997000 also found `N[Pi, 23]`:
Woxi prints ``3.1415926535897932384626433832795028842`23.`` and
Wolfram prints ``3.14159265358979323846264338327950288582`23.``. Again the requested
digits agree, but the extra guard digits differ (verified 2026-11-06).

Seed 1794032979590698000 also found `N[E,19]`: the requested digits
agree, while Wolfram's printed extra digits begin `...235319747...`
and Woxi's begin `...235360287...`. This is the same guard-digit issue.

The minimized case exposes a separate precision-boundary gap: `N[Pi, 0]`
emits `N::precbd` and remains unevaluated in Woxi;
Wolfram returns ```0``-0.49714987269413446```. Negative requested precision emits
`N::precsm` in Wolfram and uses zero precision. Positive fractional
precisions below one are now accepted in Woxi; zero-precision accuracy
tracking remains unimplemented.

### TrigExpand chooses different polynomial forms in quotients

Verified on 2026-11-06, diff-fuzz seed 1794002508685553000:

```wolfram
TrigExpand[Sin[x y]^3 + Sin[x y] - Tan[2 x]^2]
```

The minimized quotient case `TrigExpand[Tan[2 x]^2]`, reproduced by seed
1794019526553002000 on 2026-11-07, now matches Wolfram. Half-angle
identities preserve the squared denominator
`2*(Cos[x]^2-Sin[x]^2)^2` before expanding angles. This also resolves
`TrigExpand[Tan[3 x]^2]`, `TrigExpand[Tan[x+y]^2]`, and the analogous
hyperbolic-square denominator cases (seed 1794042350525575000).

Seed 1794052678793255000 also exposed higher quotient powers. Cubic
`Tan[2*x]` and `Tanh[2*x]` expansions now preserve their denominator powers
and match Wolfram. Higher degrees and other angles use the same reduction
identity. The fourth-power term-order difference is now resolved, together
with `TrigExpand[Cos[2*x]^2-Tan[2*x]^3]` from seed 1794078589196024000
(2026-11-07): the shared product comparator orders denominator factors
canonically before comparing products. An explicitly written `TrigExpand[1/(3*Cos[2*x]+Cos[6*x])]` also differs: Wolfram expands
`4*(Cos[x]^2-Sin[x]^2)^3`, while Woxi directly expands the two harmonics.
These denominator polynomials are equivalent, but their displayed forms differ.

The original expression from that seed,
`TrigExpand[Tan[3*x]^2+Tan[x+y]*Cos[x*y]^2]`, still differs in the
numerator: Woxi combines some complementary sine/cosine square terms
that Wolfram retains separately. Wolfram verifies that the difference
between the full outputs simplifies to zero.

Seed 1794018312928924000 (2026-11-07) found the related
`TrigExpand[Tan[x]^2 Sin[x+y]]` case: Woxi uses a reduced cosine quotient,
while Wolfram leaves a sum involving `Sec[x]` and `Tan[x]`. The
minimized `TrigExpand[x Tan[x]^2]` now matches Wolfram after recognizing
nontrigonometric terms that share an angle variable (seed
1794048635105978000). Both return
`-x/2 + x*Sec[x]^2/2 + x*Tan[x]^2/2`.

Combined sums and products now use the shared trig reduction before angle
expansion, matching the polynomial forms for `Sin[x] + Sin[x]^3` and
`Cos[x y]^2 Cos[2 x]` (the latter from seed 1794003161694997000).
Standalone `Sin[x]^3` and `1 + Sin[x]^3` remain unchanged, as in Wolfram.
A shared variable outside the trig argument now triggers reduction too:
`TrigExpand[x+Sin[x]^3]` matches Wolfram, while `y+Sin[x]^3` stays unchanged.
The quotient forms above are algebraically equivalent under the
trigonometric identities, but their printed forms still differ.

Seed 1794031159154931000 adds
`TrigExpand[Sin[x+y]^2+Tan[2*x]]`. Wolfram puts the complete expression
over `Cos[x]^2-Sin[x]^2` before distributing its numerator; Woxi expands
the sine-square contribution separately. The minimized
`TrigExpand[x+Tan[2*x]]` has the same distinction: Wolfram displays
three terms over that denominator, while Woxi keeps the standalone `x`.

Seed 1794040363065373000 (2026-11-07) reproduces the secant/tangent
representation difference with `TrigExpand[Cos[x]^2*(Tan[x]^3-Cos[3*x])]`.
Wolfram verifies `FullSimplify[woxiResult-wolframResult] == 0`.
The minimized `TrigExpand[Tan[x]^3-x]` now reduces in Woxi but uses an expanded
sine/cosine quotient, where Wolfram gives
`-x/4-3*x*Sec[x]^2/4-3*Tan[x]/4+3*Sec[x]^2*Tan[x]/4+
3*x*Tan[x]^2/4+Tan[x]^3/4`. A standalone `TrigExpand[Tan[x]^3]`
remains unchanged in both implementations.

### Rational integration with repeated irreducible poles

Verified on 2026-11-06 while investigating diff-fuzz seed
1794006364899906000: square-free cubic and quartic denominators now use
the shared `RootSum` residue formula, including polynomial numerators.
Repeated irreducible poles still require Hermite reduction. For example,
`Integrate[1/(1+x+x^3)^2,x]` remains unevaluated in Woxi. Wolfram returns
`(-4+9*x-6*x^2)/(31*(1+x+x^3)) -
6*RootSum[1+#1+#1^3&,(-3*Log[x-#1]+Log[x-#1]*#1)/(1+3*#1^2)&]/31`.
The simple-pole residue path explicitly rejects repeated roots.

### FullSimplify distributes a constant polynomial denominator

Verified on 2026-11-06, minimized from diff-fuzz seed 1794006364899906000:
`FullSimplify[(1+2*x)/(-3)]` returns `-1/3 - (2*x)/3` in Woxi and
`(-1 - 2*x)/3` in Wolfram. The values agree, but rational polynomial
content is not retained in the same form. Improper fractions with a
nonconstant denominator now consider polynomial division as a candidate,
fixing the original `(3+4*x)/(x-3)` case.

### Machine Sinc and PolyLog differ from Wolfram's high-precision rounding

Verified on 2026-11-06 while investigating diff-fuzz seed
1794007662705807000. `Sinc[1.5]` now rounds the complete quotient once,
and `PolyLog[4,0.3]` uses compensated summation with a guarded tail bound;
both original fuzz cases agree with Wolfram.

Some nearby machine evaluations still differ. Woxi gives
`0.2393888576415826` for `Sinc[2.5]`, whereas Wolfram gives
`0.23938885764158258`. Wolfram's own `N[N[Sinc[5/2],60]]` returns the
Woxi value. Likewise `PolyLog[2,0.5]` gives `0.5822405264650125` in
Woxi and `0.5822405264650127` in Wolfram; Wolfram's
`N[N[PolyLog[2,1/2],60]]` agrees with Woxi. For `PolyLog[3,0.3]`,
Woxi gives `0.3124001778928926`, Wolfram gives `0.31240017789289265`,
and Wolfram's `N[N[PolyLog[3,SetPrecision[0.3,70]],60]]` agrees with
Woxi. Seed 1794031960996514000 (2026-11-07) also found
`PolyLog[3,0.2]`: Woxi gives `0.20532419573331034`, Wolfram's direct
machine evaluation gives `0.20532419573331032`, and Wolfram's
`N[PolyLog[3,SetPrecision[0.2,60]]]` agrees with Woxi.
These direct machine-evaluation differences remain unresolved.

Since 2026-12-09, machine `PolyLog[n, x]` for an integer order and a real
argument is rounded from an arbitrary-precision core, so Woxi returns the
correctly rounded double. Wolfram's machine value is still off by one ulp
at some points: `PolyLog[2, 0.2]` is `0.21100377543970478` in Woxi and
`0.2110037754397048` in Wolfram, where the true value at that double is
0.211003775439704784998….

### Symbolic and machine NullSpace basis conventions

Verified on 2026-11-06 while investigating diff-fuzz seed
1794009243473726000. Integer input matrices now return primitive integer
basis vectors, while rational matrices retain their free-coordinate
normalization. Symbolic and machine inputs still use that same row-reduced
free-coordinate construction rather than Wolfram's preferred bases:

- `NullSpace[{{x,2,3}}]` gives `{{-3/x,0,1},{-2/x,1,0}}` in Woxi;
  Wolfram gives `{{2,-x,0},{3,0,-x}}`.
- `NullSpace[{{2.,3.}}]` gives `{{-1.5,1}}` in Woxi; Wolfram gives
  `{{-0.8320502943378436,0.5547001962252293}}`.

The vectors span the same generic null spaces, but symbolic denominator
clearing, basis ordering, and numerical orthonormalization remain different.

### Scaled odd tangent powers use different antiderivative grouping

Diff-fuzz seed 1794034567657590000 (2026-11-07) minimized an unsupported
mixed trigonometric integral to `Integrate[Tan[3*x]^3,x]`. Woxi returns
`Log[Cos[3*x]]/3 + Sec[3*x]^2/6`, while Wolfram combines this as
`(2*Log[Cos[3*x]] + Sec[3*x]^2)/6`. The same grouping difference occurs
with symbolic argument scale and the seventh power. Wolfram keeps the
unscaled cubic and seventh-power primitives distributed, and also keeps
scaled fifth and ninth powers distributed, so blanket fraction combination
would introduce new differences. Both cubic forms differentiate correctly.

The original integral,
`Integrate[Tan[3*x]^3 - Tan[x*y]^2 + Cos[x+y]*Tan[x*y]^2,x]`,
remains unevaluated in Woxi. Wolfram evaluates the symbolic-frequency
cosine/tangent product using `Hypergeometric2F1`, in addition to the
existing tangent primitives. This extends the symbolic-frequency mixed
trigonometric integration gap above.

### Rational primitives retain different radical and logarithm forms

Seed 1794035699370760000 (2026-11-07) found
`Integrate[(5+3*x-x^2+2*x^3)/(5-5*x-5*x^2),x]`.
Woxi returns `(15*x-5*x^2-4*Sqrt[5]*ArcTanh[(1+2*x)/Sqrt[5]]-
20*Log[1-x-x^2])/25`; Wolfram returns
`(3*x-x^2-4*ArcTanh[(1+2*x)/Sqrt[5]]/Sqrt[5]-4*Log[1-x-x^2])/5`.
Wolfram verifies that differentiating the Woxi primitive recovers the integrand.

The minimized negative quadratic logarithm now normalizes its sign.
For the related mixed-sign logarithmic derivative
`Integrate[(-1-2*x)/(1-x-x^2),x]`, Woxi still returns
`Log[1-x-x^2]` where Wolfram returns `Log[-1+x+x^2]`.
Their derivatives agree, but the branch-dependent integration constant differs.

### Equal-parameter hypergeometric machine rounding

Verified on 2026-11-07, diff-fuzz seed 1794041714556375000:
`Hypergeometric2F1[2,3,2,-0.3]` returns `0.4551661356395083` in Woxi
and `0.45516613563950836` in Wolfram. Woxi applies the exact identity
`Hypergeometric2F1[a,b,a,z] == (1-z)^(-b)`; evaluating that power with
machine inputs in Wolfram also gives `0.4551661356395083`.
Evaluating the hypergeometric function after raising the binary input's
precision to 80 digits gives approximately `0.45516613563950843223510757`,
so the direct machine paths have different intermediate rounding.
The minimized zero-numerator case now preserves approximate result precision
for fully numeric arguments instead of returning an exact integer.

### Hypergeometric rational arguments retain different scalar content

Verified on 2026-11-07, diff-fuzz seed 1794044812549838000:
`Hypergeometric2F1[2,3,4,-1/2]` gave `16*(5/4-3*Log[3/2])` in Woxi
and `-4*(-5+12*Log[3/2])` in Wolfram. Fixed 2026-12-15: below z = 1 both
Log closed forms pull out their integer content (`FactorTerms`). Still
different:

```sh
wolframscript -code 'Hypergeometric2F1[1, 1, 4, 1/2]'  # 3*(-1 + Log[4])     (Woxi 3*(-1 + 2*Log[2]))
wolframscript -code 'Hypergeometric2F1[1, 1, 2, -1]'   # Log[4]/2            (Woxi Log[2])
wolframscript -code 'Hypergeometric2F1[1, 1, 2, 3]'    # (-1/3*I)*(Pi - I*Log[2])  (Woxi (-I*Pi - Log[2])/3)
wolframscript -code 'Hypergeometric2F1[2, 3, 5, z]'    # (6*(-6*z + z^2 - 6*Log[1 - z] + 4*z*Log[1 - z]))/z^4  (Woxi unevaluated)
```

WL keeps some logarithms of squares unsplit, and past z = 1 it factors
`-I` out of the complex value. With both numerator parameters above 1,
Woxi has no closed form.

The minimized `Hypergeometric2F1[1,1,4,1]` endpoint bug is fixed: the
Gauss endpoint formula returns `3/2` before the logarithmic closed form
can produce canceling infinities.

### FullSimplify combines a radical sum into a nested square root

Verified on 2026-11-07, diff-fuzz seed 1794045270718263000:
`FullSimplify[(4/Sqrt[7])*(-3*Sqrt[2]-2*Sqrt[23])]` remains
`-12*Sqrt[2/7]-8*Sqrt[23/7]` in Woxi, while Wolfram chooses
`-4*Sqrt[(2*(55+6*Sqrt[46]))/7]`. Squaring the positive inner sum
proves the two forms equal; Woxi does not offer that nested-radical
candidate. The minimized negative scalar-content case now retains
`-16*(1+2*Sqrt[23])` on its simplification-cost tie.

While checking seed 1794046424858751000, the positive-value variant
`FullSimplify[Sqrt[2/13]*(5-Sqrt[21])]` exposes a related reciprocal
candidate: Wolfram returns `4/Sqrt[299+65*Sqrt[21]]`, while Woxi keeps
`-(Sqrt[2/13]*(-5+Sqrt[21]))`. Rationalizing the positive difference
proves the two forms equal. `Simplify` uses the latter form in both engines.

### Hyperbolic integral machine rounding

Cycle 79 (`make fuzz-diff`, seed `1794047080111913000`) found
`CoshIntegral[1.1]`: Wolfram returns `0.9906936875136816`, while its
`N[CoshIntegral[SetPrecision[1.1,80]]]` reference rounds to
`0.9906936875136815`. Woxi now agrees with the latter after replacing its
machine series with the shared guarded exponential-integral implementation.
The same backend difference affects `SinhIntegral[1.1]`: Wolfram's machine
result is `1.1766845920497218`, versus the guarded reference
`1.1766845920497215`. Larger inputs also differ in their final digits.
This change additionally fixes substantial large-input errors, premature
machine overflow at `710.`, and the omitted imaginary part of `CoshIntegral`
on the negative real axis.

### FullSimplify quotient signs and Horner search

Seed `1794051010990785000` (2026-11-07) found
`FullSimplify[(2+2*x)/(4+2*x-5*x^2-4*x^3)]`. Woxi returns
`(2*(1+x))/(4+x*(2-x*(5+4*x)))`; Wolfram returns
`(-2*(1+x))/(-4+x*(-2+x*(5+4*x)))`. Wolfram verifies that their
difference simplifies to zero. This is another sign/search-order case in
its polynomial Horner-form selection. The reduced
`FullSimplify[2/(1-5*x^2-4*x^3)]` keeps the denominator expanded in Wolfram,
while Woxi uses `2/(1-x^2*(5+4*x))`.

Seed `1794064956360384000` also found a `Simplify` sign-search difference:
`Simplify[(-4+5*x^2+5*x^3)/(3-4*x-x^2+4*x^3)]` flips both signs in Woxi,
while Wolfram retains the input quotient. Wolfram's own `SimplifyCount`
rates the flipped result at 33 and the retained form at 34, so this is a
candidate-search distinction rather than a cost error. The minimized
`Simplify[-2/(2*x^3)]` now canonicalizes its reciprocal to `-x^(-3)`.

### Numeric radical content can override simplification cost

Seed `1794068343228530000` (2026-11-07) found
`FullSimplify[2*Sqrt[5]+4*Sqrt[15]]`: Woxi returns
`Sqrt[5]*(2+4*Sqrt[3])`, while Wolfram returns `2*Sqrt[5]*(1+2*Sqrt[3])`.
Wolfram's own `SimplifyCount` rates these at 15 and 16 respectively.
Nearby controls do not consistently extract both contents:
`Simplify[3*Sqrt[2]+6*Sqrt[6]]` returns `3*(Sqrt[2]+2*Sqrt[6])`, and
`FullSimplify[Sqrt[7]*(3+6*Sqrt[5])]` keeps the input product.
The general candidate-selection rule remains unresolved.

### Machine RealDigits can expose an extra final decimal digit

Seed `1794070447502802000` (2026-11-07) found `RealDigits[0.8]`.
Woxi returns sixteen digits beginning with 8 and followed by zeros;
Wolfram's sixteenth digit is 1. The explicit sixteen-digit form agrees
with each implementation's default. With seventeen requested digits,
Wolfram appends `Indeterminate` after that 1.

Wolfram returns zero as the sixteenth digit for `0.08`, `0.008`, `8.`,
and `RealDigits[SetPrecision[0.8,80],10,16]`. Thus the extra digit is not
obtained by directly extracting the exact binary input's decimal digits.
Woxi currently promotes machine values from their shortest decimal string;
the general machine digit-extraction and uncertainty rule remains unresolved.

### Studio: string cells of a `Grid` beside `Column` text

A Manipulate body `Column[{Grid[{{"abc", "de"}}, Frame -> All], "text"}]`
draws the grid's string cells in the sans-serif face and the column's
string in the monospace one. In Wolfram's rendering both are set in the
same fixed-width output face, so the grid's cells look narrower and
uniform with the text below them. Woxi's sans-serif default for unstyled
`Grid` cells is deliberate elsewhere (top-level `Grid` output); which
face Wolfram uses for a top-level `Grid` of strings is not yet verified.

### Studio: Grid `ItemSize` with wider typeset cells

A `Grid` with numeric `ItemSize -> {{w1, w2}}` and a column holding a wide
`TraditionalForm` formula (for example a `Sqrt` of two stacked fractions,
or a long sum of subscripted terms) widens that column to the formula's
width in Woxi; the front end instead breaks a long formula over several
lines inside the column. Woxi also typesets `TraditionalForm`
in a monospace face regardless of the grid's `BaseStyle -> {FontFamily ->
Times}`, which makes such cells roughly a third wider than in Wolfram.
Not yet verified against the kernel's clipping/wrapping rule for
over-wide items.

### `Plot` runs the cells of a multi-column `Grid` title together

`PlotLabel -> Grid[{{"sum:", 6.}, {"product:", 9.}}, Alignment -> Left]`
lines its columns up as a table in `Graphics` and `Show` (the way Wolfram
draws it), but `Plot` and the other charts with their own title pipeline
(`src/functions/plot.rs`) still join each row's cells with a space into a
single centered line of text.

### `Show[plots, PlotRange -> {xr, Automatic}]` keeps the plots' explicit y range

When `Show` merges plots that were drawn with an explicit
`PlotRange -> {0, 100}` and is itself given `PlotRange -> {{x0, x1},
Automatic}`, Wolfram recomputes the vertical range from the merged graphics,
dropping outlying vertices such as the `Top` corners of `Filling -> {i -> Top}`
polygons (a saved snapshot shows roughly 2.5–29.5 for curves spanning
4–22), while Woxi keeps the first plot's 0–100. The exact outlier rule
for an `Automatic` range of merged graphics is not yet known.

### `ViewAngle` with `SphericalRegion -> True`

`Graphics3D[…, SphericalRegion -> True, ViewAngle -> 0.1,
ViewPoint -> {0, 10, 0}]` of an icosahedron ringed by small solids draws the
scene about 4% larger than wolframscript, so the outermost solids touch the
picture's top and bottom edges. With an explicit `ViewAngle` the scale comes
from the view volume alone (calibrated without `SphericalRegion`); how
wolframscript combines the two has not been measured.

### Which 3D scenes an explicit `AspectRatio` stretches

Woxi stretches a scene to an explicit `AspectRatio -> r` only when its box is
not drawn (`Boxed -> False`). The rule is inferred from snapshots: every
stretched one is unboxed, while four of a boxed `SphericalPlot3D` at
`AspectRatio -> 1`, `ImageSize -> {325, 325}` (bodies from flat to three times
as tall as wide) keep the data's proportions. The web page of the same
Demonstration, drawn by the Wolfram Cloud's own renderer, does stretch the
boxed scene to a square. None of this has been checked with `wolframscript`,
nor has a boxed scene with `AspectRatio -> Full` or an explicit `ViewAngle`,
which Woxi still stretches.

### `ViewAngle` with an explicit `AspectRatio`

With an explicit `ViewAngle`, Woxi stretches the square view volume to the
picture: the view's span fills the width across and the height down. A
Demonstration's snapshot (`ImageSize -> 500, AspectRatio -> 0.78`,
`ViewAngle -> 0.022 Pi`, `SphericalRegion -> True`) confirms this for a
wide picture, drawing its scene 500/390 as wide as tall. A tall picture
(`AspectRatio > 1`) is stretched the same way, which has not been checked
against `wolframscript`.
Four saved snapshots of an unboxed scene under `SphericalRegion -> True`,
`ViewAngle -> Pi/30`, `ViewPoint -> {5, -5, -4}`, `ImageSize -> 300` and
an explicit `PlotRange -> 5 {{-1, 1}, {-1, 1}, {-0.4, 1}}` draw it 0.958
times Woxi's size in width and height alike (247 × 188 px against 258 ×
196 px), so Woxi is again about 4% too large. A cube under the same two
options with a cubic `PlotRange -> 9` seen from `{7, 20, 0}` matches
wolframscript, so the factor may depend on the box shape or the view
direction.

### `WaveletScalogram` frame coordinates are inferred

The scalogram's shape (`AspectRatio -> 1/GoldenRatio`, 2% plot range
padding), its octave labels on the right edge and the sample-index
horizontal coordinates were measured from a stored notebook rendering, not
diffed against `wolframscript`. Explicit vertical `FrameTicks` positions are
read in octave units; Wolfram's own vertical coordinate system for the
scalogram is unverified, as are the default tick labels for a
`DiscreteWaveletData` scalogram and its default color function.

A stored rendering of a Morlet scalogram over a sine with a short gap also
shows the coarsest octave colored mostly by the edges and the gap, whereas
Woxi's coarsest octave also resonates with the sine itself. The scales agree
with Wolfram's (`"Scales"`), so the difference is probably in the boundary
extension or the magnitude normalization; it has not been diffed against
`wolframscript`.

### Tick side of 3D axes crossing at the box center

With `AxesOrigin` at the center of an unboxed `Graphics3D` (for example
`AxesOrigin -> {0, 0, 0}` and `PlotRange -> 25`), the axes have no outward
side. Woxi now puts the tick labels left of a steep axis and below a flat
one, with the tick marks pointing the other way. The z-axis placement
matches a saved Wolfram snapshot. The flat-axis rule and the direction of
the tick marks were not checked against `wolframscript` (none was available
in the session).

### Label position of 3D axes crossing at an `AxesOrigin`

With an explicit `AxesOrigin` in a `Graphics3D` (or a 3D plot), Woxi puts
each `AxesLabel` at the end of its axis farther from the viewer, a fixed
distance off the axis on the side of the tick marks. A saved Wolfram
snapshot (default `ViewPoint`, `AxesOrigin -> {0, 0, 0}`) shows the labels
at those ends and on that side, but the rule choosing the end (it could
also be the end farther from the crossing point) and the exact offset were
not checked against `wolframscript` (none was available in the session).

### `NDSolve`StateData` prints its registry index

An `NDSolve`StateData` object is a mutable handle (`NDSolve`Iterate`
advances it in place), which Woxi keeps in a per-session registry. The
expression only carries the registry index, so it prints as
`NDSolve`StateData[1]` where wolframscript summarizes the time range
covered so far (`NDSolve`StateData["<" 0. ">"]`). Its head, and so patterns
like `s_NDSolve`StateData`, match.

### 2D plots don't box the `Framed` lines of a stacked title

`PlotLabel -> Column[{Style[Framed[eq], Blue, Background -> LightYellow],
"caption"}]` boxes the first line in a blue frame on a yellow background
above a `Graphics3D` picture (the way Wolfram draws it), but `Plot` and the
other 2D charts (`src/functions/plot.rs`) set the framed line as plain text.
Only a title that is framed as a whole gets a box there.

### Symbols inside a `Style`d `Row` `PlotLabel` drawn upright

A saved snapshot of `ListPlot[…, PlotLabel -> Style[Row[{x^m, "  vs.  ",
y^n}], 16]]` (with `x` and `y` unassigned symbols) shows the letters
upright, while Woxi sets single-letter symbols in a plot label in italics as
`TraditionalForm` does elsewhere. Not verified against `wolframscript`; it
is open whether `Row`/`Style` keep `StandardForm` here or the snapshot was
rendered with another `FormatType`.

### Lone Latin letters in plot label strings

Saved snapshots show a lowercase Greek letter standing alone as a word of a
`PlotLabel` string (`"Outside μ ± ϵ: "`) in italics, and Woxi sets those in
italics too. Whether the front end does the same for a lone Latin letter of
a label string (the `a` of `"a plot"`) has not been verified against
`wolframscript`, so Woxi keeps Latin letters in strings upright.

### Greek letters of a `Text`-wrapped string in a notebook output

Saved snapshots of two Manipulates showing `Text[Style[Row[{"θ:", val,
…}], 10]]` and `Text[Column[{Row[{…, "θ = ", …}], Style["τ", Bold], …}]]`
draw the lone Greek letters of those strings in italics, and Woxi now sets
a lowercase Greek letter standing alone as a word of a string inside a
`Text[…]` display in italics too (strings outside `Text` stay upright).
A graphics `Text` primitive whose whole label is one lowercase Greek
letter (`Text["θ", pt]`) is drawn in italics, as a saved snapshot of an
inclined-plane diagram shows, while a Greek letter inside a longer string
of a graphics `Text` stays upright. Not verified against `wolframscript`:
it is open whether the front end does the same for strings outside
`Text`, for other graphics `Text` labels, and whether
`SingleLetterItalics -> False` turns it off.

### A lone hyphen as a graphics label is a minus sign

Saved snapshots of a labeled diagram holding `Text[Style["-", 24], pt]` and
`Text[Style["+", 24], pt]` draw the first as a minus sign exactly as wide as
the plus, and Woxi now does so for a graphics `Text` whose whole string is
`"-"`. Not verified against `wolframscript`: it is open whether hyphens
inside a longer string (`"2024-09"`) and a lone `"-"` outside a graphics
`Text` are widened too; Woxi keeps the hyphen there.

### A one-letter string subscripted in a graphics label is drawn upright

A saved snapshot of `Graphics[{…, Inset[Style[Column[{Row[{Subscript["ζ",
1], " = ", val}], …}], 14], pos]}]` shows the subscripted one-letter
strings (`ζ₁`, `ω₁`, `f₁`) in italics and the longer strings (`" = "`,
`" Hz"`) upright. Woxi sets every quoted string upright whatever the form,
so it draws `ζ₁` upright; only a one-letter *symbol* (`Subscript[f, 1]`) is
italicized. Not verified against `wolframscript`; it is open whether the
front end italicizes every one-letter string in a `TraditionalForm` label or
only one that is a script's base.

### `SliceContourPlot3D` automatic contour levels on coarse slices

With `Contours -> n` Woxi spaces the levels over the range of its own slice
samples. For a distance function sampled with `PlotPoints -> 10` on
`"BackPlanes"`, a saved snapshot shows the bar legend's levels one step
higher than Woxi's (15.6–31.2 instead of 11.7–27.3, same 3.9 spacing): Wolfram's
value range starts above Woxi's sampled minimum, and its slice even shows a
band below the lowest legend band. How Wolfram samples the slice planes
for the value range has not been measured.

### Large 3D axis labels under `SphericalRegion -> True`

`Graphics3D[Sphere[], Axes -> True, ImageSize -> 400, SphericalRegion ->
True, AxesLabel -> {…, …, Style["zzz", Large, Bold]}]` draws the vertical
axis's large label partly outside the picture's left edge (its center about
10 px from it). Without `SphericalRegion` the picture leaves the label room.
Shrinking the framing sphere to fit the labels (fitting them together with
the contents sphere) does not settle on a layout that keeps the label
inside, and was not checked against `wolframscript`.

### `Style[…, "Input"]` text weight

The `"Input"` named style sets text in Wolfram's bold input font (a saved
snapshot of `Style[Row[{…}], Gray, 20, "Input"]` shows bold monospace text),
while Woxi ignores the style name and draws the text in regular weight.
Its stylesheet font size, which applies when no explicit size is given, has
not been measured against wolframscript yet.

### Text placed on the edge of a `Graphics` is clipped instead of padded

`Graphics[{Text["left", Scaled[{0, .5}]], Text["right", Scaled[{1, .5}]]},
AspectRatio -> .035, ImageSize -> 500, Axes -> {True, False}]` (a labeled
color bar) draws each label centered on the picture's left and right edges,
so half of it falls outside the image. A saved Wolfram snapshot of the same
construction shows the image padding grown to fit both labels whole,
beside the bar. The exact rule `ImagePadding -> Automatic` uses to reserve
room for text primitives has not been measured against `wolframscript`.

### Plot tick labels ignore the `BaseStyle` font family and slant

`Plot[…, Frame -> True, FrameTicks -> {{{0, "x"}, …}, …}, BaseStyle ->
{FontSize -> 16, FontFamily -> "Times", Italic}]` (or the same `BaseStyle`
given to a `Show` of such a plot) sets its tick labels at the requested
size but still in the default sans-serif upright face; Wolfram sets them in
italic Times like the rest of the plot's text. `LabelStyleSpec` carries only
the color, size, weight and slant, and the tick label writer applies none
of the face or slant.
The same holds for `LabelStyle -> {FontFamily -> "Times", …}`: a
`ParametricPlot` or `Plot` frame's tick numbers stay sans-serif while
Wolfram sets them in Times (seen in a Demonstration's color-bar insets).

### `"M10DefaultDensityGradient"` is not a known color scheme

Contour plots saved by Mathematica 14.1 and earlier color their bands and
their `BarLegend` with `Blend["M10DefaultDensityGradient", #] &` (dark
blue `RGBColor[0.148, 0.33, 0.54]` through gray and orange to
`RGBColor[1., 0.95, 0.75]`). Woxi does not know that gradient's stops, so
`Blend` of it stays unevaluated and a stored legend that uses it is drawn
with the gray fallback ramp, while the stored plot's bands (explicit
`RGBColor`s) are right. The exact stops have not been measured.

### Named `Pane` widths other than `Medium`

`Pane[text, Medium]` used as a graphics `Text` label wraps at about 180
points (measured from a saved snapshot, half a `Graphics`' `Medium` of
360). Woxi assumes the other named sizes scale the same way (`Tiny` 50,
`Small` 90, `Large` 288), which has not been checked against wolframscript.
Woxi's text wrapping also estimates 7 points per character of the default
font, so the wrapped label can break into more lines than Wolfram's.

A second Demonstration snapshot points the same way, by more: an unboxed
star polyhedron (vertices out to radius 1.19) in `PlotRange -> 1.53` with
`SphericalRegion -> True`, `ViewAngle -> 10 Degree`, the default
`ViewPoint` and `ImageSize -> {460, 460}` spans about 410 px in Wolfram and
about 457 px (11 % larger) in Woxi.

### `NDSolve` across a jump of a piecewise diffusion coefficient

A PDE whose diffusion coefficient jumps by orders of magnitude inside the
domain (e.g. `If[Abs[r] <= ri, 10.^-6, 10.^-3]` for a lumen surrounded by
a porous bed) is solved by the method of lines with the flux kept
continuous across the jump (each face's coefficient the exact harmonic
mean `h / ∫ dx / c`), which converges to the continuum solution under grid
refinement. Wolfram's finite element solution integrates the coefficient
over mesh elements that straddle the jump, which lets noticeably more flux
through on its default mesh: in a saved snapshot of such a reactor model
the outlet averages are about 0.27 (lumen) and 0.11 (bed), where Woxi
gives 0.41 and 0.14. Matching it would need Wolfram's exact mesh.

### `Grid` `Dividers` given as a flat list of three or more rules

`Dividers -> {xspec, yspec}` is handled, but a longer flat list such as
`Dividers -> {2 -> Black, 2 -> Black, 5 -> Black}` on a four-row,
four-column grid is not. Woxi treats every entry after the first as a row
rule, so it draws the line under the last row. A saved snapshot shows
Wolfram leaving the bottom open and drawing the far-right column line
(position 5) instead, over the first three rows only. How Wolfram maps the
extra entries has not been checked against wolframscript.

### Filling stems of `ListPlot` points beyond the plot range

A point outside the plot range is not drawn, and Woxi drops its
`Filling -> Axis` stem with it. In a saved snapshot of
`ListPlot[data, Filling -> Axis]` whose series grow out of an automatic
range, Wolfram still draws a stem running to the range edge for a few of the
clipped points (the first two past the last visible point of a series, and
the final one) but not for the ones in between. Which clipped points keep
their stem has not been checked against wolframscript.

### `FaceForm` on round solids

Woxi lets `FaceForm[front, back]` color `Sphere`, `Cylinder` and `Cone`
unless a plain color directive follows it, in which case the round solid
takes that color (`{FaceForm[Yellow, Green], White, Cylinder[…]}` is a white
cylinder). A saved snapshot confirms only that last case. Whether Wolfram
ignores `FaceForm` on round solids altogether, including with no later
color, has not been checked against wolframscript. Wolfram also lets the two
coincident faces of a zero-thickness `Cuboid` z-fight (speckles of front
and back color); Woxi draws the sheet in its front color.

### A slightly shrunk copy of a solid drawn under the original

A scene that draws a copy of a solid scaled by `0.998` about its center in
one color, and then the solid itself (opened into frame-shaped faces by a
`GraphicsComplex` rewrite) in a second color, under a distant camera
(`ViewPoint -> {0, 100, 71}`, `ViewAngle -> 0.008`). Woxi draws the outer surface on top, as the geometry says, so the frames
cover the shrunk copy. All four of Wolfram's saved snapshots of such a scene
show only the shrunk copy's color and its edges. Even the frames' own edges
are hidden; only a few hairline slivers of the outer surface show along
silhouettes. That looks like depth-buffer precision under a far camera, with
the earlier primitive winning the near-tie. But Woxi already draws exactly
coplanar opaque faces later-on-top, as in Wolfram. With that rule, a depth tie would
put the outer surface on top, so the cause is unconfirmed. Not yet checked
against wolframscript.

### A compiled function called with symbolic vector arguments

`cf = Compile[{{p, _Real, 1}}, FixedPoint[(# + p.p/#)/2 &, 1., SameTest ->
(Abs[#1 - #2] < 10^-6 &)]]` called as `cf[{x, y, z}]` issues
`CompiledFunction::cfta` in wolframscript, then evaluates the uncompiled body
with x, y and z left as symbols. The symbolic `FixedPoint` never satisfies the
`SameTest`, so the kernel never returns, even inside
`TimeConstrained[…, 10]` (verified for more than 120 s). Because
`ContourPlot3D[cf[{x, y, z}], …]` evaluates its body with the variables still
free, it hangs the same way. Woxi deliberately leaves the symbolic call
unevaluated, so the plot samples the compiled function numerically and
returns a `Graphics3D`. The unit test
`compiled_vector_argument_iteration_is_not_run_symbolically` is in
`EXACT_EXPR_SKIP`.

### StandardForm boxes of operator-only heads

`ToBoxes[RightArrow[a, b]]` is `RowBox[{"a", "\[RightArrow]", "b"}]` in
Wolfram, and likewise for the other heads that only stand for an operator
character (`LeftArrow`, `Equilibrium`, `CupCap`, `Element`, `Subset`, …).
Woxi writes the call's source, `RowBox[{RightArrow, [, RowBox[{a, ,, b}],
]}]`. `ToBoxes[…, TraditionalForm]`, the displayed output and the labels of a
graphic are infix. Not yet checked against wolframscript.

### Automatic `ArrayPlot` margin under an explicit `AspectRatio`

Woxi keeps the automatic margin between the cells and the frame the same
length on every side when `AspectRatio` stretches the cells (1/48 of the
longer side across, 1/50 down, as without the option). That is measured from
a picture Wolfram stored for a 240 x 40 array at `AspectRatio -> 0.7`, where
both margins are about 11 pixels; the `PlotRangePadding` that
`AbsoluteOptions` reports for such a plot is not yet checked against
wolframscript.

### `FiniteGroupData` covers only the crystallographic point groups, partly unverified

`FiniteGroupData[{"CrystallographicPointGroup", n}, property]` answers
`"Name"`, `"StandardName"`, `"Order"`, `"Elements"`, `"CrystalSystem"`,
`"CrystalForm"`, `"PointGroupType"`, `"MultiplicationTable"` and
`"CayleyGraph"`; every other group and property stays unevaluated
(`FiniteGroupData[]` lists 399 groups in wolframscript, and
`FiniteGroupData["Properties"]` 82 properties, which Woxi lists too).
Checked against wolframscript 15.0 for all 32 groups: `"Name"`,
`"StandardName"`, `"Order"`, `"CrystalSystem"`, `"CrystalForm"` and
`"PointGroupType"` agree. What differs:

- `"MultiplicationTable"` agrees for 25 of the 32 groups. For S6 (17),
  D3d (20) and the five cubic groups (28 to 32) Woxi's table is a valid
  table of the right group with the elements in a different order than
  Wolfram's.
- `"CayleyGraph"` uses Woxi's own choice of generators and vertex layout
  (not compared).
- `"ElementNames"` is `Missing["NotAvailable"]`; Wolfram names the symmetry
  operations.
- The typeset notations (`"Notation"`, `"Schoenflies"`, `"HermannMauguin"`,
  `"Orbifold"`, `"Shubnikov"`) and the short names (`FiniteGroupData["C4h"]`)
  are not implemented.


### Line pitch of a `Text[Column[…]]` at the default 14 pt

A `Column` of text lines in the proportional text face is stacked at 1.28
times the font size (17.9 pt for the default 14 pt), a ratio measured on
12 pt labels. A front-end snapshot of 21 one-line text `Row`s in a
`Text[Column[…]]` shows them about 16.7 pt apart (1.19 times the size), so
the 21 lines fit a 360 pt tall `Pane` there while Woxi's last line is cut
off. The pitch is evidently not a fixed multiple of the font size; the
rule behind it has not been worked out.


### Box text widths in a serif `FontFamily`

The box layout measures text set in Times (or any serif face, e.g. a
grid's `BaseStyle -> {FontFamily -> Times}`) with Arial's advances scaled
by 0.9. Times capitals run wider than that (`MX` is about 1.61 em in Times,
1.35 em by the estimate), so a script placed after them
(`\!\(\*SubscriptBox[\(MX\), \(8\)]\)` in a typeset fraction) overlaps the
end of its base. A Times advance table (Liberation Serif is metric
compatible) would fix it.


## Unit-test conformance batch (2026-11-25)

These divergences surfaced in one `make test-conformance` run against
wolframscript 15.0. The affected unit tests are in `EXACT_EXPR_SKIP`, or in
`NEAR_MATCH` for last-ulp cases.

- **High-degree `Root`**: `Root[#^10000 - 3 #^7 + 1 &, 2]` stays unevaluated
  in WL 15. It is not put in canonical form and `N` does nothing. `Reduce`
  over the reals answers with `Root[{f, x0}]` approximations, or factors
  `x^1001 + 3 x^7 + 1` through `Root[1 + 3*#1 + #1^143 &, 1, 0]^(1/7)`. Woxi
  isolates and evaluates the roots.
- **Inexact `Solve`/`NSolve` forms**: WL writes `0.125*(5. - 1.*Sqrt[9. -
  32.*e])` where Woxi writes `0.625 - 0.5*Sqrt[0.5625 - 2.*e]`. WL also orders
  NSolve rules by its own elimination order (`{y -> 0., x -> …}`) and lists
  conjugate roots minus-first. A linear system with rational-function
  coefficients is normalized differently.
- **Huge-exponent bignums** (`10.^30000.`, `2.^1.*^6`, `Log[Exp[1.*^6]]`):
  digits past the stated precision differ, and so does the last ulp of the
  precision mark. `SetPrecision[1.5`20*^10002, Infinity]` is not exactly
  `15*10^10001` in WL because its mantissa is binary.
- **`DSolve`/`Integrate` forms**: WL folds `(-1 + x)*(1 + x)` into
  `-1 + x^2` in a first-order linear solution.
  `Derivative[1][EllipticK]` orders `EllipticK[#1]*(1 - #1)` inside the pure
  function. `Integrate[x E^x/(1 + E^x), x]` should give
  `x*Log[1 + E^x] + PolyLog[2, -E^x]`, but Woxi leaves it unevaluated.
- **`NDSolve` internals**: WL's method of lines on a parameter-only "PDE"
  uses 25 grid points and is less accurate than Woxi, and it ignores
  `"MinPoints"`. `NDSolve`StateData` copies share state. `Plot` of an
  `NDSolve` result re-evaluates the right-hand side. A
  `DirichletCondition` added into the equation leaves `NDSolveValue`
  unevaluated.
- **Classifier queries**: `c["Method"]` on a `ClassifierFunction` returns
  the whole classifier association in wolframscript.
- **Entity data drift**: city ordering, CountryData figures, flags (WL:
  `Graphics`) and descriptions, `"InfantMortalityFraction"` as a `Quantity`,
  and ProteinData names, molecular functions and classes all differ from the
  live knowledgebase.
- **Other WL quirks**:
  - `FindShortestTour[…, DistanceFunction -> GeoDistance]` stays unevaluated.
  - `Det` of a matrix with entries like `1/(1 + Sqrt[2])` is returned
    unsimplified. The same holds for other non-polynomial constant
    entries: `Det[{{1/Sqrt[1 + Sin[1]^2], Sin[1]/Sqrt[1 + Sin[1]^2]},
    {-Sin[1]/Sqrt[1 + Sin[1]^2], 1/Sqrt[1 + Sin[1]^2]}}]` is
    `(1 + Sin[1]^2)^(-1) + Sin[1]^2/(1 + Sin[1]^2)` in WL, where Woxi
    simplifies it to `1`. (Woxi skips that simplification for a constant of
    250 or more leaves.)
  - `NullSpace` does not see that `a/(1 - a) + a/(a - 1)` is zero.
  - `CoordinateTransform["Spherical" -> "Cartesian", list]` stays
    unevaluated.
  - `TranslationTransform[…][Line[…]]` re-nests the point list.
  - `ImageResize` uses nearest-neighbor when it enlarges a 1×2 image.
  - `Normal[GraphicsComplex[…, Text["a", 3]]]` loses the coordinate.
- **`ListPlay` automatic play range**: the procedure behind
  `PlayRange -> Automatic` is internal to WL; Woxi leaves outliers out with
  the automatic `PlotRange` procedure, so the samples of a signal that has
  outliers may be scaled differently than in wolframscript.
- **Plot internals**: a further ~110 structural plot assertions differ:
  GraphicsComplex vs list wrappers, option lists, `BarLegend` structure,
  sampling counts, and where directives sit (see the existing plot-internals
  notes above).


## Unit-test conformance batch (2026-11-27)

Divergences that surfaced in a `make test-unit-wolframscript` run against
wolframscript 15.0 and were left open. The unit tests assert what both
systems agree on. (The `NSolve`, `EdgeDetect`, `FiniteGroupData` and
radial-embedding items of that run are recorded in their own sections
above.)

- **`InverseZTransform` with machine coefficients**: wolframscript writes
  the result as the exact one with its numbers made inexact,
  `15.*(-1.)^m*4.^(-1. - 1.*m)*(1. - 1.*UnitStep[-1.*m]) - 0.25*UnitStep[-1.*m]`
  for `InverseZTransform[-(0.25 + 1/z)/(1 + 0.25/z), z, m]`, where Woxi
  gives `3.75*(-0.25)^m - 4.*DiscreteDelta[m]`. The values agree for
  `m >= 0`; for negative `m` wolframscript's form gives `-0.25`, Woxi's 0.
- **`ParametricNDSolve` evaluates a parameter-dependent coefficient once
  per solve**; wolframscript evaluates it at every step (74 calls where
  Woxi makes 1), which only a coefficient with side effects can tell.
- **Order of the pieces of a colored fill**: `Filling` under a
  `ColorFunction` curve is cut into one polygon per step (two triangles
  where a step crosses the level), with the corners in wolframscript's
  order and its triangles listed before its quadrilaterals. Within each
  kind Woxi follows the curve; wolframscript's order is its own
  (`ListLinePlot[{3, 1, -2, 4}, …, Filling -> Axis]` lists the triangle
  right of each crossing before the one left of it, and
  `{{0, 4}, {1, -1}, {3, 2}, {4, -6}, {6, -1}, {7, 5}}` with
  `Filling -> Top` lists the first quadrilateral last). wolframscript also
  keeps the fill in a `GraphicsComplex` with the colors as the color
  function returns them (`Hue[1.]`), where Woxi stores `RGBColor`s.

## Unit-test conformance batch (2026-12-03)

Divergences that surfaced in a `make test-unit-wolframscript` run against
wolframscript and were left open (the cases are skipped in
`tests/wolframscript/verify_unit_tests.ts`).

- **Logarithms of a partial-fraction integral in a shifted variable**:
  `Integrate[1/((x + 1)*(x + 2)*(2*x + 3)*(x^2 + 1)), x]` is
  `(-3*ArcTan[x])/130 + Log[1 + x]/2 + Log[2 + x]/5 - (8*Log[1 + 2*(1 + x)])/13 - (11*Log[2 - 2*(1 + x) + (1 + x)^2])/260`
  in wolframscript; Woxi writes the last two as `Log[3 + 2*x]` and
  `Log[1 + x^2]`. The same factors without `x + 1` (and the other
  integrals of that test) come out unshifted in both.
- **NDSolve steps over a short `If` pulse**:
  `NDSolve[{x'[t] == If[300 < 2 t < 302, 1, 0] - y[t], y'[t] == x[t] - y[t], x[0] == 0, y[0] == 0}, {x, y}, {t, 0, 1000}]`
  gives `x[151] <= 0.5` in wolframscript, where the exact value is
  0.8738... (Woxi's solution): its adaptive steps miss the pulse.
- **NDSolve grid nodes at a discontinuity**: for
  `x'[t] == UnitStep[t - 50] - UnitStep[t - 51] - 0.01 x[t]` Woxi keeps
  `t = 50.` and `t = 51.` twice in `x["Grid"]` (one node per side), so the
  interpolation before the switch stays exactly 0. wolframscript's grid
  has neither value; its interpolation there is off by 3.6*^-13.
- **Plot3D mesh along the rim of the real domain**: Woxi refines the
  sampling cells that the domain edge of `Sqrt[1 - x^2 - y^2]` crosses
  (over 500 rim polygons, each under 0.08 across); wolframscript's mesh
  is built differently and has neither property, though its rim is smooth
  too.

## Unit-test conformance batch (2026-12-04)

Divergences that surfaced in a `make test-unit-wolframscript` run against
wolframscript and were left open (the cases are skipped in
`tests/wolframscript/verify_unit_tests.ts`, or compared within a tolerance
where only the last digit differs).

- **Guard digits of summed `SetAccuracy` numbers**:
  `Simplify[SetAccuracy[1.5 (1 - t)^2 - 3.2 (1 - t) t + 1.6 t^2, 4]]` has
  the `t^2` coefficient `6.3000000000000002665`4.` in wolframscript and
  `…2664`4.` in Woxi. Woxi carries a `SetAccuracy`'d machine number as a
  20-digit decimal string and adds those strings; WL adds the binary values
  (`1.6` is `1.6000000000000000888178…`). Only digits past the accuracy
  differ. See "Guard digits of small arbitrary-precision numbers".
- **`FullSimplify` picks another trig form**:
  `Expand[FullSimplify[7 (2 Pi/7 - 2 Cos[Pi/7] Sin[Pi/7] + 2 Cos[3 Pi/14] Sin[3 Pi/14])]]`
  is `2*Pi + 14*Sin[Pi/14]*Sin[Pi/7]` in wolframscript and
  `2*Pi + 7*Cos[Pi/14] - 7*Cos[(3*Pi)/14]` in Woxi (equal values, same leaf
  count class).
- **`ToString` of a string with embedded boxes**: `ToString[s]` with
  `s = ToString[a^2 + b, TraditionalForm]` typesets the boxes into 2D
  OutputForm text in wolframscript (`" 2\na  + b"`); Woxi returns the box
  string unchanged (it prints as `DisplayForm[FormBox[…]]`).
- **`ToBoxes` of `Text`**: `ToBoxes[DisplayForm[Text[GridBox[{{Text["a"]}}]]]]`
  is `TagBox[InterpretationBox[Cell[BoxData[FormBox[GridBox[…], TextForm]], "InlineText"], Text[…]], DisplayForm]`
  in wolframscript; Woxi drops the `Text` wrappers:
  `TagBox[GridBox[{{"a"}}], DisplayForm]`.
- **`NSum` at machine-real indices**: like wolframscript, `NSum` evaluates
  its summand once with the index symbolic and sums that result
  (`NSum[f[k], {k, 1, 21}]` with `f[n_] := If[EvenQ[n], 2, 1]` is `21.`).
  A summand that stays symbolic (`g[k]` with `g[n_?NumericQ] := …`) is
  then evaluated at machine reals in wolframscript (`EvenQ[2.]` is
  `False`, so the sum is `21.`), at integers in Woxi (`31.`).
- **`FindFit` iterates**: the `StepMonitor` trail of the default
  Levenberg-Marquardt fit of a logistic model (6 and 9 steps from two
  starts) reaches the same fit through other intermediate points than
  wolframscript's. See "`StepMonitor` step counts for an unconstrained
  `FindMinimum`".
- **`InterpolatingFunction` printed form**: a periodic `Interpolation`
  prints WL's internal spline state in wolframscript.
- **Glycine's atom order**: Wolfram's `ChemicalData["Glycine"]` record lists
  its atoms as `{C, C, N, O, O, H, …}` with its own depiction coordinates;
  Woxi's PubChem record (CID 750) has `{O, O, N, C, C, H, …}`. See
  "ChemicalData curated data".
- **GraphPlot3D's default vertex size**: the `{d, d, d}` that a
  `VertexShapeFunction` gets is 1/20 of the unit edge length in Woxi;
  wolframscript's depends on the layout's extent (0.0417 for a path of 3,
  0.0452 for two vertices, 0.0799 for a path of 6).
- **GraphPlot3D's `VertexLabels -> Automatic`** draws
  `{Point[p], Text[v, p + …, {-1, -1}, BaseStyle -> Graphics]}` per vertex
  in wolframscript, even with `VertexShapeFunction -> None`; Woxi draws
  `Text[Style[v, …], p, offset]` and no point.
- **Plot primitives** (structure only, the drawings agree): `Plot`'s mesh
  points and `ColorFunction` lines live in a `GraphicsComplex`
  (`Point[{78}]`, `VertexColors -> Automatic`); `BubbleChart`,
  `BarChart3D` with `ChartLayout -> "Grid"` (bars at 0.5, 1.594, 2.688 …),
  `VectorPlot` with explicit `VectorPoints`, `RegionPlot3D` normals and
  `Plot3D` mesh styles are laid out differently; `ArrayPlot`'s `Raster`
  holds a `SparseArray`; `DiscretePlot3D`, like `GraphPlot3D`, returns its
  options as one list (`Graphics3D[prims, {opts…}]`); a long
  `ParametricPlot` is sampled with fewer points; GraphPlot3D's spring
  layout is not turned so a path runs along x.

## A narrow `Pane` does not wrap a `Rule` of graphics

```wolfram
Pane[Grid[{{ArrayPlot[{{1, 0}, {0, 1}}, ImageSize -> 10] ->
    ArrayPlot[{{0, 1}, {1, 0}}, ImageSize -> 10]}}], {50, Automatic}]
```

The published cloud rendering of a Demonstration shows each such row broken
after the arrow (first picture and `→` on one line, the second picture on
the next), so the column is twice as tall as Woxi's, which keeps
`picture → picture` on one line (it fits the 50 points by Woxi's
measure). Not verified against wolframscript or a desktop front end —
none was available when this was found — so the widths at which the front
end breaks the line are unknown.

## `VectorScale` arrow lengths of a 2D `VectorPlot` (unverified)

```wolfram
VectorPlot[{1, y - x}, {x, -3, 3}, {y, -3, 3},
  VectorScale -> {0.025, Automatic, None}]
```

Woxi draws the longest arrow at `s` of the plot range's longer side, in data
coordinates, and the others shorter in proportion to their magnitudes
(`fscale -> None` draws them all at the full length). This follows a
published Demonstration snapshot (`VectorScale -> 0.07` over a
1.5 x 3 range combined into a 3 x 3 picture, arrows about 0.2 long in every
direction). Whether `s` refers to the range or the final picture, and how a
function `fscale` maps the magnitudes, could not be settled without
wolframscript.

## How a named `ImageSize` shrinks a captioned `ArrayPlot`

```wolfram
ArrayPlot[{{0, 1}, {2, 3}}, Frame -> False, ImageSize -> Tiny,
  PlotLabel -> "start"]
```

A named size bounds the height as well as the width (`Tiny` fits in
100 x 100, `Small` in 180 x 216), so Woxi scales the whole captioned picture
down to 100 points high, its caption included (cells about 80 points wide).
A published Demonstration snapshot shows the cells at about 84 points under
a caption a little smaller than the 14-point default, so the front end seems
to lay the caption out at a somewhat smaller size rather than scaling
it with the cells. No wolframscript was available to measure the exact rule.

## Combinatorica `ShowGraph` vertex sizes (unverified)

```wolfram
Needs["Combinatorica`"];
ShowGraph[GridGraph[3, 3], VertexStyle -> Box[Large]]
```

A published Demonstration snapshot shows `Box[Large]` vertices as squares
0.07 wide in the normalized (unit-square) drawing, which Woxi follows. The
other named sizes are guesses: `Normal` keeps Woxi's earlier default (a disk
0.06 of the drawing's width across) and `Small` is half of it. In the same
snapshot a one-vertex graph drawn in a 50 x 35 image shows its `Box[Large]`
square about a third of the image high, larger than both the 0.07 square
(Woxi's) and a width-relative size would give, so the plot range Combinatorica
picks for a single vertex probably differs. No wolframscript was available to
measure these.

## `Mesh -> All` on scattered list-plot data (unverified)

```wolfram
ListDensityPlot[{{0, 0, 1}, {1, 0, 2}, {0.3, 0.8, 3}, {1, 1, 4}}, Mesh -> All]
```

For matrix data, `ListDensityPlot` and `ListContourPlot` draw `Mesh -> All`
as the edges of the interpolation triangles (every data row and column plus
each cell's lower-left to upper-right diagonal) and `Mesh -> Full` as the
lines through the data only. For `{x, y, z}` triples that do not lie on a
grid, Woxi draws the edges of their Delaunay triangulation, and with
`InterpolationOrder -> 0` the borders between the samples' Voronoi cells
(as a published Demonstration's rendering shows). No wolframscript was
available to check the exact line styling, nor `ColorFunction -> None`,
which Woxi draws as a flat `GrayLevel[0.8]` as that rendering does.

## `ClickPane` over `Plot` and `ListPlot` in Woxi Studio (unverified)

```wolfram
ClickPane[ListPlot[{1, 2, 3}, PlotRange -> {{0, 10}, {0, 10}}], (p = #) &]
```

A click should report the coordinates under the pointer. Woxi reads it off
the drawing area a `Graphics`, density, contour or array plot records, but
`Plot` and `ListPlot` record none: with an explicit `PlotRange` the range is
stretched over the whole picture, tick margins included, and without one the
click is not delivered at all.

## Lighting of a `RegionPlot3D` box face re-drawn from its `GraphicsComplex` (unverified)

```wolfram
r = RegionPlot3D[x^2 y^2 z < 0.6, {x, 0, 1}, {y, -1, 0}, {z, 0, 1},
  Mesh -> None][[1]];
Graphics3D[r, ViewPoint -> {6, -20, 4}]
```

A published Demonstration snapshot draws the face of the box at the lower
`y` bound, turned toward the viewer, with the ambient light alone
(`RGBColor[68, 35, 3]/255`), while the upper `z` and `x` faces get the
directional lights as Woxi lights them. Under Woxi's lighting model no
normal facing the viewer misses all four `ImageScaled` lights of the plot's
own `Lighting`, so wolframscript's `VertexNormals` for that face probably
point away from the viewer and are lit as given rather than turned round
(Woxi turns each vertex normal to its triangle's side first). Woxi draws
the face lit. No wolframscript was available to read the normals.

## Symbolic form of the lights a `PlotStyle` color carries (unverified)

```wolfram
Show[ContourPlot3D[x^2 - y^2 - z^2, {x, -3, 3}, {y, -3, 3}, {z, -3, 3},
  Contours -> {1}, ContourStyle -> Orange],
 Lighting -> {{"Ambient", GrayLevel[.5]}, {"Directional", White,
   ImageScaled[{1, 1, 1}]}}]
```

A published Demonstration snapshot shows the inside of the orange sheet as
`RGBColor[140, 32, 0]/255`, which gray and white lights cannot give an orange
surface: the sheet stays under the default lights, as theme-colored surfaces
do under their own lights. Woxi therefore writes the default lights
(`Lighting -> {{"Ambient", RGBColor[0.4, 0.2, 0.2]}, …}`) into the style of a
`PlotStyle`/`ContourStyle` color, so an enclosing `Show[…, Lighting -> …]`
lights only the other primitives. Whether WL's own symbolic output spells
those lights out, writes `Lighting -> Automatic`, or keeps them elsewhere was
not checked, since no wolframscript was available.

`ParametricPlot3D` is an exception, again from a published Demonstration
snapshot:

```wolfram
Show[ParametricPlot3D[{(1 - v) Cos[t], (1 - v) Sin[t], v}, {t, 0, 2 Pi},
  {v, 0, 1}, PlotStyle -> FaceForm[{Opacity[.9], Lighter[Brown, .5]}]],
 Lighting -> "Neutral"]
```

shades the cone in exactly the proportions of `Lighter[Brown, .5]`
(`RGBColor[102, 90, 77]/255` on its dark side), which only white light
gives. A third snapshot, of a tube extracted into a `Graphics3D` with white
lights, shows a plain `PlotStyle -> Gray` still tinted brown and blue by the
default lights. So Woxi leaves a `ParametricPlot3D` color without `Lighting`
only when it was given in a `FaceForm` (and neither style nor plot names
lights); a plain color carries the default lights. That `FaceForm` is what
tells the two apart was not checked, nor whether `Plot3D` or `ContourPlot3D`
do the same.

## Text outside the `PlotRange` of a `Graphics3D` (unverified)

```wolfram
Graphics3D[{Sphere[{0, 0, 0}, .3], Text["below", {0, 0, -.75}]},
 PlotRange -> {{-2.5, 2.5}, {-.5, 2.5}, {-.5, .5}}, ViewPoint -> {1, -2, 2}]
```

In a published Demonstration's snapshots a label placed like this one, a
quarter unit below the box, is missing, while one lying on the box's lower
edge is drawn. Snapshots of another, unboxed (`Boxed -> False`) scene do show
axis names just past the ends of the range. Woxi draws text wherever it is
anchored. Which condition decides was not checked, since no wolframscript was
available.

## Highlight of a `PlotStyle` color under a plot's `Lighting` option (unverified)

```wolfram
ParametricPlot3D[{(3 + 2 Sin[v]) Cos[u], (3 + 2 Sin[v]) Sin[u], 2 Cos[v]},
 {u, 0, 2 Pi}, {v, 0, 2 Pi}, PlotStyle -> Directive[Hue[0.675], Opacity[1]],
 Lighting -> "Neutral"]
```

Under the default lights a `PlotStyle` color is matte (measured with
wolframscript). A published Demonstration snapshot of a torus styled like the
one above shows the green channel, which `Hue[0.675]` lacks, rising to 245 of
255 toward the lights, and its pixels match `Specularity[White, 3]` (the
default theme's highlight) to within a few levels. Woxi therefore keeps that
highlight on a `PlotStyle` color when the plot has a `Lighting` option, and
writes it into the surface's directives. Whether the option, the `Directive`,
the `Opacity`, or `ParametricPlot3D` itself brings the highlight back was not
checked, since no wolframscript was available.

## `SurvivalModel` internals and `EventMatrixPlot` styling (unverified)

```wolfram
s = SurvivalModelFit[EventData[{2., 3., 3., 5.}, {0, 0, 1, 0}]];
{s[4.], s["PointwiseBands"][4.], s["EventMatrixPlot"]}
```

Woxi's `SurvivalModelFit` fits the Kaplan–Meier estimate and computes
`"PointwiseBands"` from Greenwood's variance on the log-log scale (the
documented default `ConfidenceTransform -> "LogLog"`). The `SurvivalModel`
it returns holds an association of the data and confidence level, which is
not WL's internal form, and `"EventMatrixPlot"` draws one line per
observation ending in a filled point (event) or an open circle (censored),
whose styling was not compared with WL's. No wolframscript was available to
check the band values, the object's `InputForm`, or the plot.

## Points of a `RegionPlot`'s `GraphicsComplex` (unverified)

`RegionPlot[…][[1]]` is a `GraphicsComplex`, as in WL, but its points are
only the vertices of the traced region boundary (and mesh lines), not every
sample of WL's triangulated interior. The extreme coordinates of
`RegionPlot[…][[1, 1]]` agree; its length does not.

## Edge-value arguments found by fuzzing (2026-12-08)

An edge-value sweep over every builtin (arguments `-2`, `10^30`, `2^64`,
`1.5*^300`) fixed the crashes, hangs and runaway allocations it found and
matched wolframscript where it gives a meaningful answer. These differences
were left open:

- **wolframscript leaks its implementation**: where WL's own code runs into
  the huge argument, Woxi keeps the call unevaluated (with the first
  message where it is meaningful) rather than reproducing the cascade:
  `BoxMatrix`, `CrossMatrix`, `DiamondMatrix[r, 10^30]` (`Join::heads`,
  `SparseArray::adims`, `Set::span`), `SquaresR[2^64, 5]` (`Nest::intnm`,
  `Part::partd`, …), `RandomPermutation[3, 2^64]` (`PermutationCycles`,
  `Table::nliter` after the shared `Table::iterb`), `NorlundB[10^30, 2]`
  (an internal `Sum` with `System`BernoulliDump`` variables),
  `Cumulant[…, 10^30]` (`Table::iterb` and more), nested
  `Table[…, {i, 2}, {j, 10^30}]` (one `iterb` per outer value), and
  `BellB[10^30]` (does not terminate in WL; Woxi stops after the
  `StirlingS2::intnm` messages).
- **Machine-precision noise in WL**:
  - `CatalanNumber[m]` for an integer-valued real `m` past `2^20` is
    computed from machine numbers in WL (`CatalanNumber[1.*^15]` is
    ``6.00…`15.95*^602059991327942``, three decades off). Woxi sums
    Stirling's series at 256 bits (``4.3838182614515764…*^602059991327939``,
    which mpmath confirms). Past `1.*^16` WL overflows into `$RecursionLimit`;
    Woxi gives `General::ovfl` and `Overflow[]`. Even `CatalanNumber[600.]`
    differs after the 11th digit.
  - `OwenT[{1, 2, 3}, 1.5*^300]` is a few ulps off in WL.
  - `BesselJZero`/`BesselYZero[1.*^20, 2]` are `1.7112494780156163*^20` in
    WL, which is not near a zero of the Bessel function (the McMahon
    expansion gives `1.0000000000001506*^20`, as Woxi does).
  - `DatePlus[{2020, 1, 1}, 10^30]` gives a date with a 28-digit float-noise
    year in WL; Woxi keeps increments of `10^15` days and more unevaluated.
- **`General::munfl`/`unfl`/`ovfl` messages of large machine arguments**:
  `AiryAi[1000.]`, `Beta[0.5, 2, 1.*^7]` and `Beta[0.5, 2, 1.5*^300]` print
  a `General::munfl` message in WL that Woxi does not; `AiryAi[1.5*^300]`
  prints `General::unfl` twice and `SphericalBesselJ[1.*^20, 2]` prints
  `General::ovfl` before `0.`.
- **Airy functions past the machine range**: `AiryBi[1000.]` is the
  arbitrary-precision ``5.4077118391845337…`15.95*^9154`` in WL and
  `Infinity` in Woxi; `AiryBi[1.5*^300]` is `Overflow[]` with
  `General::ovfl` (Woxi `Indeterminate`); `AiryAi[-1.*^100]` is
  `-1.0193790712859821*^-26` in WL and `-5.640891495756343*^-26` in Woxi
  (the phase `2/3 x^(3/2)` is `~10^150`, far past machine resolution).
- **`SphericalHankelH1`/`H2[1.5*^300, 2]`** evaluate to a
  2D-laid-out complex number in WL; Woxi keeps them unevaluated.
- **`HarmonicNumber`/`AlternatingHarmonicNumber[n, ±10^30]`**: WL emits a
  run of `ovfl`/`unfl` messages and returns `Underflow[]`/`Overflow[]`
  terms; Woxi keeps the calls unevaluated.
- **`ConstantArray[5, 10^30]`** is `5*SymbolicOnesArray[{10^30}]` in WL;
  Woxi reports `ConstantArray::ilsmn` and keeps the call.
- **`FrobeniusSolve[{a, b}, n, k]` with a limit** picks other solutions:
  `FrobeniusSolve[{2, 3}, 20, 3]` is `{{10, 0}, {1, 6}, {4, 4}}` in WL and
  `{{1, 6}, {4, 4}, {7, 2}}` (the lexicographically first) in Woxi. A
  target past `2^127` with a limit stays unevaluated in Woxi.
- **`FindClusters[data, k]` with `k` above the number of distinct
  examples** may order the returned clusters differently.
- **`JordanDecomposition[{{-10, 2}, {0, 4}}]`** scales the eigenvectors to
  integers in WL (`{{1, 1}, {0, 7}}`) and to a unit last entry in Woxi
  (`{{1, 1/7}, {0, 1}}`); `Eigenvalues[{{10^30, 1}, {1, 2}}]` writes the
  smaller root as `c/(a + Sqrt[d])` in WL and `a - Sqrt[d]` in Woxi.
- **`Beta[1, 2^64, 1/2]`** runs out of memory in WL; Woxi returns
  `18446744073709551615!/Pochhammer[1/2, 18446744073709551616]`.

## `DistributionFitTest` without a distribution

`DistributionFitTest[data]` and `DistributionFitTest[data, {}]` test the
sample against a distribution wolframscript fits itself
(`DistributionFitTest[{1, 2, 3}]` is `0.9706946929654607`); Woxi checks the
data and leaves the call unevaluated. The named tests
(`KuiperTest[data]`, …) have the same one-argument form.

## `DateDifference` with decades in a unit list

On its own, `"Decade"`, `"Century"` or `"Millennium"` is the `"Year"`
difference scaled, and Woxi matches it. In a unit list wolframscript counts
odd whole steps: from `{2000, 1, 1}` to `{2026, 5, 1}`, `{"Decade", "Year"}`
gives `{20, 6.328767123287672}`. Woxi leaves such a list unevaluated.

## Log-scaled plots over ranges reaching zero or below

`LogLinearPlot` and `LogLogPlot` over `{x, xmin, xmax}` with `xmin <= 0`
start at the first positive point of wolframscript's adaptive sampling:
`1/1024` of the range for `{x, 0, 1}`, but `0.001953125` for `{x, -1, 1}` and
`0.2109375` for `{x, -100, 1}`. Woxi starts at `xmax/1024`. A range with
`xmax <= 0` is reported by wolframscript with `plln` messages that name its
internal plot variable; Woxi stops with an evaluation error.

## Width of a tall plot narrowed to 432 points

A plot of automatic size whose `AspectRatio` makes it taller than 1.2 times
its width is drawn 432 points tall in both, narrowed to keep the plotting
area's shape. wolframscript's margins grow as the plot narrows, so Woxi's
width falls short by a few points: `Plot[Sin[x], {x, 0, 2 Pi},
AspectRatio -> 2]` is 233 wide (wolframscript 236),
`ComplexListPlot[{{1 + I, 2 + 2 I}, {1 - I, 2 - 2 I}}]` 112 (122) and
`BarChart[{1, 3, 2}, AspectRatio -> 2]` 237 (229). Field plots (`ContourPlot`,
`DensityPlot`, …) and `Histogram` match to within a point.

## Kelvin functions at 0 for a complex order

`KelvinBer`, `KelvinBei`, `KelvinKer` and `KelvinKei` at 0 evaluate for a
real order (`KelvinKer[2, 0]` is `1/2`, `KelvinKei[0, 0]` is `-Pi/4`), but
stay unevaluated for a complex one, where wolframscript gives
`KelvinKer[I, 0]` as `Infinity` and `KelvinBer[-1 + I, 0]` as
`ComplexInfinity` (and keeps `KelvinBer[I, 0]`). An arbitrary-precision 0
(`KelvinKei[0, 0``20]`) also stays unevaluated.

## BooleanMinimize with a list as the condition

wolframscript threads `BooleanMinimize[x, {y}]` into `{x}`; Woxi keeps it
unevaluated.

## NDSolveValue with a value of the solution as the target

`NDSolveValue[{y'[x] == y[x], y[0] == 1}, y[1], {x, 0, 1}]` gives
`2.718281828459045` in wolframscript; Woxi keeps it unevaluated. Targets `y`
and `y[x]` work.

## Special functions at astronomically large machine parameters

Where an order, index or parameter is far past 2^53, wolframscript often
escalates to arbitrary precision (`Gamma[200., 2]` is a 15-digit bignum
`3.943…*^372`, `MittagLefflerE[1, 800.]` is `2.726…*^347`,
`Hyperfactorial[200.]` is `1.14…*^41908`), emits `General::munfl` and
`General::unfl` and returns `0.` (`StruveH[1.*^300, 2.]`,
`WhittakerW[1, 1.*^300, 1]`), or never returns at all
(`Gamma[1.*^300, 1.*^300]`, `WhittakerW[1.*^300, 1, 1]`,
`Fit[{1, 2, 3}, {}, f]`). Woxi gives
`Overflow[]` with `General::ovfl` where the value is beyond `$MaxNumber`
(as wolframscript does), but otherwise either keeps these calls
unevaluated (`Gamma[a, z]` for `|a| > 10^7`, `StruveH`/`StruveL` and
`LegendreQ` for an order past `10^7`, `WhittakerW` for parameters past
`10^7`, `RiemannSiegelZ` past `10^8`, `MittagLefflerE` past `10^15`,
`MathieuC`/`MathieuS` with a characteristic value or q past `10^12`) or
returns `Infinity` for a machine overflow where wolframscript returns a
bignum (`Gamma[200., 2]` stays unevaluated, `Hyperfactorial[200.]` and
`MittagLefflerE[1, 800.]` are `Infinity`).

## Machine Bessel zeros of a large index

`BesselJZero[1, 1.*^6]` is `3.141593438987833*^6` and
`BesselJZero[0, 20000.]` `62831.067675405284` in wolframscript, a few
ulps from the true zeros (`N[BesselJZero[1, 10^6], 25]` is
`3.1415934389878372697…*^6`); Woxi's McMahon expansion gives the
correctly rounded `3.141593438987837*^6` and `62831.06767562193`.
`DirichletBeta[39.]` and `DirichletBeta[41.]` likewise are
`1.0000000000000155` and `0.9999999999999887` in wolframscript, where
Woxi gives `1.`.

## Height of a two-line `Text[Column[…]]` in a short `Pane` (unverified)

`Pane[Text[Row[{Style["label: ", "Label"], Column[{a, b}]}]], {250, 30}]`
sets the column's two lines 36 points tall in Woxi (two lines at the text
face's 1.28 em pitch at size 14), so the 30-point Pane clips the bottom of
the second line. A Wolfram front-end snapshot of the same layout shows both
lines whole inside the Pane, which points to a smaller text size or tighter
row spacing for `Text` output. Not measured against `wolframscript` yet
(e.g. with `Rasterize[Text[Column[{"a", "b"}]], "RasterSize"]`).

## Machine values whose last digits differ

Woxi computes these to (or within an ulp of) the correctly rounded value,
where wolframscript's machine value is a few ulps away:
`InverseEllipticNomeQ[-0.5]` is `-95438.31139616242` in Woxi and
`-95438.31139616245` in wolframscript (true value `-95438.3113961624805…`),
`InverseEllipticNomeQ[-0.9]` `-3.007757964255763*^39`
(wolframscript `-3.007757624705116*^39`, true `-3.0077579642557462…*^39`),
`Binomial[7.5, 2.5]` `35.19140625` (wolframscript `35.19140625000006`),
and `LogGamma[-2.5 + 0. I]` `-0.05624371649767412 - 9.42477796076938*I`
(wolframscript `-0.05624371649767457 - …`).

## Raw moments of a LaplaceDistribution off center

`Moment[LaplaceDistribution[m, b], 3]` is
`(-((b^3*Gamma[4, -(m/b)])/E^(m/b)) + b^3*E^(m/b)*Gamma[4, m/b])/2` in
wolframscript; Woxi keeps it unevaluated (a centered
`LaplaceDistribution[0, b]` has its raw moments).

## MinMax of an Interval

wolframscript gives `MinMax[Interval[{a, b}]]` as
`{{Interval[{a, b}]}, {Interval[{a, b}]}}` (and `{1, 2}` for
`Interval[{1, 2}]`); Woxi keeps the symbolic call unevaluated.

## Machine AlternatingHarmonicNumber and KleinInvariantJ digits

Woxi evaluates `AlternatingHarmonicNumber[x]` for a machine real through
digamma, agreeing with wolframscript to about 1e-15 relative:
`AlternatingHarmonicNumber[-7.3]` is
`1.7750034305690359 - 1.4890473830612456*I` in Woxi and
`1.7750034305690372 - 1.4890473830612476*I` in wolframscript.
`KleinInvariantJ[1 + 2.5 I]` is
`3840.490757530314 + 2.1316770428338447*^-12*I` in Woxi, while
wolframscript reduces the argument to `2.5 I` and gives
`3840.4907575303178 + 0.*I`.

## Messages of malformed bit shifts and harmonic numbers

wolframscript reports `BitShiftLeft::intm` for `BitShiftLeft[2.5, 1/2]`,
and both `MultipleHarmonicNumber::list` and `MultipleHarmonicNumber::intarg`
for `MultipleHarmonicNumber[{2}, 5]`; Woxi returns both calls unevaluated
without a message.

## LerchPhi with a negative integer order and an integer shift

Woxi writes `LerchPhi[z, -k, a]` in closed form for a non-integer `a` only,
matching wolframscript. wolframscript also evaluates an integer `a`, but
each in its own shape: `LerchPhi[z, -1, 2]` is
`(-1 + (1 - z)^(-2))/z`, `LerchPhi[z, -2, 1]` is
`(z + z^2)/((1 - z)^3*z)` and `LerchPhi[z, -1, -2]` is
`2 + z + z^3/(1 - z)^2`. Woxi keeps those unevaluated.

## TensorProduct with a zero factor

wolframscript collapses a tensor product to `0` when a factor is a zero
array or an empty matrix: `TensorProduct[{0}, 2.5]`,
`TensorProduct[{0}, x]` and `TensorProduct[{{}}, {0}]` are all `0`, while
`TensorProduct[{0, 1}, 2.5]` is `{0., 2.5}`. Woxi multiplies the entries
out and gives `{0.}`, `{0} ⊗ x` and `{{}}`.

## OperatorApplied with a list of arguments

wolframscript applies `OperatorApplied[f, {}]` as `f[]` and
`OperatorApplied[f, {{}}]` as `f[{}]` (also for a non-symbol head:
`OperatorApplied[-7, {{}}]` is `(-7)[{}]`), but keeps
`OperatorApplied[f, {1}]`. Woxi keeps all of them unevaluated.

## LocationTest of a multivariate sample

wolframscript runs a Hotelling test on a matrix with more rows than
columns: `LocationTest[{{1, 2}, {3, 5}, {2, 2}}]` is `0.3779644730092273`.
Woxi reports `LocationTest::rctndm1` and keeps the call unevaluated.
Its one-sample statistics can also differ in the last digit:
`LocationTest[{1, 2, 3, 4}, 2, "TestStatistic"]` is `0.7745966692414834`
in Woxi and `0.7745966692414833` in wolframscript.

## Conjunction of a disjunction with a non-Boolean term

`Conjunction[a || f[b], {a}]` is `b` in wolframscript, although the
substituted conjunction `(True || f[b]) && (False || f[b])` is `f[b]`,
which is what Woxi gives.

## DistributionFitTest p-values

wolframscript chooses the Kolmogorov–Smirnov test automatically and
estimates parameters for a bare sample: `DistributionFitTest[{1, 2, 3, 4,
5.}]` (also with `Automatic`) is `0.9694831547540703`. Woxi keeps the call
unevaluated. Against a fixed distribution the p-values disagree:
`DistributionFitTest[{1, 2, 3, 4, 5.}, NormalDistribution[3, 1.5]]` is
`0.9981711790526621` in wolframscript and `0.999561524655198` in Woxi.

## Simplify of a quotient whose numerator is divisible by the variable

Found while decoding the logarithm orientation of
`Integrate[p/(a + b x)]` (2026-12-09). Wolfram orients that logarithm by
the denominator sign that `Simplify[p/(a + b x)]` shows (124 of 124
probes). Woxi does the same when `p` has a constant term or is a monomial,
and there its `Simplify` agrees with Wolfram.

For a sum divisible by the variable, Wolfram's `Simplify` factors the
numerator and picks the orientation by a `SimplifyCount` contest that
Woxi does not reproduce. Woxi differs on 27 of 74 probes of
`Simplify[(d x + e x^2 + f x^3)/(2 - 3 x)]`:

```text
Simplify[(-x + x^2)/(2 - 3 x)]   Wolfram: -(((-1 + x)*x)/(-2 + 3*x))
                                 Woxi:    (x - x^2)/(-2 + 3*x)
Simplify[(x - 2 x^2)/(2 - 3 x)]  Wolfram: (x*(-1 + 2*x))/(-2 + 3*x)
                                 Woxi:    (x - 2*x^2)/(2 - 3*x)
```

No simple sign rule fits those orientations. `Integrate` therefore keeps
its previous logarithm for such numerators.

Two related `Simplify` ties remain:

- A factored input with a lower `SimplifyCount` is kept by Wolfram and
  expanded by Woxi: `Simplify[4 (x - 1)/(2 - 3 x)]` is
  `(4*(-1 + x))/(2 - 3*x)` in Wolfram and `(-4*(-1 + x))/(-2 + 3*x)` in
  Woxi. Through it, `Integrate[4 (x - 1)/(2 - 3 x), x]` takes the other
  logarithm.
- A quotient that `Cancel` produced loses a tie to its flip in Wolfram,
  while the literal input wins one: `Simplify[-2 x/(-2 + 2 x)]` is
  `x/(1 - x)`, but `Simplify[-x/(-2 + x)]` stays `-(x/(-2 + x))`. Woxi's
  candidate selection does not see the pre-`Cancel` input, so it keeps
  `-(x/(-1 + x))` for the first.

A global "return the input unless strictly simpler" guard was tried and
rejected. Woxi's `wl_simplify_count` disagrees with `Simplify`SimplifyCount`
on several decoded ties, such as `(-2 - 4 x)/(1 + 5 x)`, which is 16 for
both forms in Wolfram.

## Integrate of a polynomial over a linear denominator: expanded or combined

Found by the differential fuzzer (seed 1796841264664599000, 2026-12-09).
Wolfram sometimes returns such an antiderivative as an expanded sum and
sometimes over a common denominator, and the choice depends on the
numerator. LeafCount does not explain it:

```text
Integrate[(-5 + 2 x - 5 x^2 - 3 x^3)/(2 - 3 x), x]
  Wolfram: -98/81 + (8*x)/9 + (7*x^2)/6 + x^3/3 + (61*Log[-2 + 3*x])/27
  Woxi:    (-196 + 144*x + 189*x^2 + 54*x^3 + 366*Log[-2 + 3*x])/162
Integrate[(1 + x^2 + x^3)/(2 - 3 x), x]
  Both:    (196 - 180*x - 135*x^2 - 54*x^3 - 282*Log[2 - 3*x])/486
```

The expanded form has LeafCount 33 and the combined form 27 in both
cases. Woxi always combines.

## LinearRecurrence with a symbolic kernel: shape of the terms

Found by an argument sweep (2026-12-10). The values agree, but Wolfram
returns each term in a partly expanded, partly factored form whose rule is
not apparent, while Woxi nests the previous terms:

```text
LinearRecurrence[{a, b}, {x, y}, 4]
  Wolfram: {x, y, b*x + a*y, a*b*x + a^2*y + b*y}
  Woxi:    {x, y, b*x + a*y, b*y + a*(b*x + a*y)}
LinearRecurrence[{a, 1 + b}, {x, y}, 5]   (fifth term)
  Wolfram: (1 + b)*(1 + a^2 + b)*x + a*(2 + a^2 + 2*b)*y
LinearRecurrence[{1/2, b}, {Sin[x], y}, 4]   (fourth term)
  Wolfram: (y + 4*b*y + 2*b*Sin[x])/4
```

Neither `Expand`, `Together` nor `Collect` of Woxi's terms reproduces all
three shapes.

## Grouping of a TraditionalForm `FormBox` read back as input

An input cell can hold typeset TraditionalForm (`HoldForm[FormBox[…,
TraditionalForm]]`) with explicit `×` signs, such as
`RowBox[{"12", "\[Times]", "4", "\[Times]", " ", ∫…}]` or the factor
`RowBox[{"r", " ", RowBox[{"sin", " ", "θ"}]}]`. The front end reads these
back with the written grouping kept as nested products (its stored output
shows `HoldForm[(12 4) Integrate[…]]` and `r (sin θ)`), so they are drawn
`(12×4) ∫…` and `r (sin θ)`. Woxi flattens them into one product,
`12*4*Integrate[…]`, and draws `12×4 ∫…` without the parentheses.
## `FindSequenceFunction` beyond linear, geometric and polynomial terms

Found by an argument sweep (2026-12-10). Woxi recognizes factorials,
geometric sequences, arithmetic sequences and polynomials confirmed by one
more term than their degree needs. Wolfram also recognizes linear
recurrences and known integer sequences, and its polynomial results come in
shapes whose rule is not apparent:

```text
FindSequenceFunction[{1, 1, 2, 3, 5, 8}, n]        Wolfram: Fibonacci[n]
FindSequenceFunction[{2, 3, 5, 7, 11, 13}, n]      Wolfram: Prime[n]
FindSequenceFunction[{1, 0, 1, 0}, n]              Wolfram: (1 - (-1)^n)/2
FindSequenceFunction[{1, 2, 4, 7, 11}, n]          Wolfram: (2 - n + n^2)/2
                                                   Woxi:    1 - n/2 + n^2/2
FindSequenceFunction[{0, 3, 8, 15, 24}, n]         Wolfram: (-1 + n)*(1 + n)
FindSequenceFunction[{1, 5, 14, 30, 55, 91}, n]    Wolfram: (n + 3*n^2 + 2*n^3)/6
FindSequenceFunction[{{1, x}, {y, 2}}]             Wolfram: x + (2 - x)*(-1 + (-2 + y + #1)/(-1 + y)) &
```

## `FindIntegerNullVector` of complex numbers: which unit multiple

Found by an argument sweep (2026-12-10). For complex input both return a
Gaussian-integer null vector of the same norm, but Wolfram's choice among
its four unit multiples (`1`, `I`, `-1`, `-I`) follows no rule visible from
the output. Woxi turns the first nonzero entry into the first quadrant:

```text
FindIntegerNullVector[{I, 2}]             Wolfram: {2*I, 1}          Woxi: {2, -I}
FindIntegerNullVector[{1 + 2 I, 3 - I}]   Wolfram: {-1 - 3*I, -2 + I}  Woxi: {1 + 3*I, 2 - I}
```

## `Fit` with a complex-valued basis

Found by an argument sweep (2026-12-10). Wolfram fits a basis that is
complex at the data points by complex least squares; Woxi's design matrix is
real, so it reports `Fit::fitm` instead:

```text
Fit[{1, 2, 3}, {1, Log[x - 5]}, x]
  Wolfram: (5.027502454436016 + 8.97830557062013*I) - (2.857883424307387 - 4.623113472039219*^-15*I)*Log[-5 + x]
```

## `TrigReduce` of a sum with tangent or secant powers

Found by the diff fuzzer (2026-12-10). For a single product Woxi matches
Wolfram, but for a sum Wolfram keeps `Sec` powers next to reduced
numerators in a shape whose rule is not apparent (it combines `x` with
`Tan[x]^3` over a common denominator, but not `Sin[x]`). Woxi gives one
fully reduced fraction:

```text
TrigReduce[x + Tan[x]^3]
  Wolfram: (3*x*Sec[x]^2 + x*Cos[3*x]*Sec[x]^3 - Sec[x]^3*Sin[3*x] + 3*Sec[x]^2*Tan[x])/4
  Woxi:    (3*x*Cos[x] + x*Cos[3*x] + 3*Sin[x] - Sin[3*x])/(3*Cos[x] + Cos[3*x])
TrigReduce[Tan[x]^3 + Sin[x]]
  Wolfram: (4*Sin[x] - Sec[x]^3*Sin[3*x] + 3*Sec[x]^2*Tan[x])/4
```

## Factor order of a numeric-constant power against a sum in that constant

Found while decoding the factor-vs-sum order (2026-12-10). A symbolic power
against a sum whose top term is negated follows Wolfram (`(a - x)*Sqrt[x]`),
but with a constant base the factor still leads in Woxi:

```text
Sqrt[Pi] (a - Pi)    Wolfram: (a - Pi)*Sqrt[Pi]    Woxi: Sqrt[Pi]*(a - Pi)
```

## `PowerRange` with a machine start and an exact factor 10

Found by a differential argument sweep (2026-12-10). Machine terms are
`Exp[Log[min] + k Log[r]]` in both, but with an exact factor `10` Wolfram's
`Log` is one ULP below the correctly rounded `2.302585092994046` that
`Log[10.]` itself returns, so the terms differ in the last digit:

```text
PowerRange[1.5, 100]    Wolfram: {1.5, 14.999999999999993}    Woxi: {1.5, 15.000000000000007}
```

With other factors (`PowerRange[2., 1000, 3]`) the terms agree.

## Complex exponents in zero-power messages carry one more digit

Found by a differential argument sweep (2026-12-10). `0^e` for an exact
numeric exponent shows `N[e, $MachinePrecision]` in its message. For a
complex value Wolfram prints the imaginary part with one more digit than
`ToString` of the same number does; Woxi uses the `ToString` text:

```text
0^(I - Pi)    Wolfram: -3.141592653589793 + 1.0000000000000000 I
              Woxi:    -3.141592653589793 + 1.000000000000000 I
```

Real and purely imaginary exponents agree.

## `NSolve` at a working precision: complex roots and precision markers

Found by a differential argument sweep (2026-12-10). `NSolve[eqns, vars, p]`
numericizes the exact solutions to `p` digits. Two differences remain:

- Complex roots of an irreducible quintic (`NSolve[x^5 - x - 1 == 0, x, 20]`)
  have no arbitrary-precision `N[Root[…], p]` in Woxi, so all roots come
  back at machine precision.
- Wolfram tracks the precision of each part through the radical
  expression (`x^3 == 2` gives `-0.6299…`19.849 - 1.0911…`20.088 I`;
  `x == y` on the unit circle gives `…`19.699`); Woxi marks every part
  with the requested precision.

## `Roots` of some cubics and quartics

```text
Roots[x^3 - 3 x + 1 == 0, x]
  Wolfram: Cardano's radicals (Cubics -> True is the default)
  Woxi:    x == Root[1 - 3*#1 + #1^3 & , 1, 0] || ...
Roots[x^3 - x^2 == 0, x]
  Wolfram: x == 1 || x == 0 || x == 0
  Woxi:    x == 0 || x == 0 || x == 1
Roots[x^4 + x^2 - 2 == 0, x]
  Wolfram: x == I*Sqrt[2] || x == -I*Sqrt[2] || x == -1 || x == 1
  Woxi:    x == -1 || x == 1 || x == I*Sqrt[2] || x == -I*Sqrt[2]
```

## `Break` and `Continue` aimed at a head that is not a loop

Found by fuzzing (2026-12-12). `Break[val]` and `Break[val, Do]` leave the
nearest loop with `val`, as in Wolfram. With a second argument that names no
enclosing loop, Wolfram unwinds the whole statement with `nofunc`; Woxi
leaves the call unevaluated:

```text
Do[Break[1, f], {3}]
  Wolfram: Break::nofunc: Function f not found enclosing Break[1, f].
  Woxi:    Null
```

## A failed inner `Part` in a chain of bracket groups stays silent

Found by fuzzing (2026-12-12). `x[[1]][[2]]` takes part 2 of the unevaluated
`x[[1]]`, which Wolfram first reports with `partd`. Woxi gives the same
result, but suppresses the inner message while the outer `Part` is pending:

```text
x[[1]][[2]]
  Wolfram: Part::partd: Part specification x[[1]] is longer than depth of object.
           1
  Woxi:    1
```

### Studio: framed picture `Grid` spacing inside a Manipulate

A Demonstration snapshot of a Manipulate body framing a row of 40-pixel
pictures in `Grid[{…}, Frame -> True, Alignment -> Top]` shows them about
5.5 pixels apart and about 3 pixels inside the frame. Woxi sets the
pictures of a framed grid 9 pixels apart and 4.5 pixels inside the frame
(the spacing its top-level framed picture grids use). Whether the front
end's smaller gap comes from the Manipulate pane's base style (grid
spacings counted in ems of a smaller font) is not yet verified.

### Studio: buttons and tooltips inside a typeset widget body

A Manipulate body that is typeset math, not a picture, draws a `Button`
inside it as a button plate, and an `Annotation`, `Tooltip` or `Mouseover`
as its content. Woxi Studio only presses buttons and shows tooltips drawn
inside a picture, so these stay inert in a typeset body. When pressed in
Wolfram, a button whose action is a pure function (`Button[s, (r = First[#1]) &]`)
gets arguments from the front end (its `ButtonSource`, which seems to be
the label's boxes). Which arguments those are is not yet verified, so
Woxi does not emulate the call.

In a kernel without a front end, `MouseAnnotation[]`
answers like `MousePosition` (`FrontEndObject::notavail`, `$Failed`), which
is not yet verified either.

### Grazing intersections of coarsely sampled 3D surfaces

Two sheets of one `SphericalPlot3D` that meet at a grazing angle (the
sheets of `Log[t] + Sin[p]` for `t` in `0 .. π` and `π .. 2 π` at
`PlotPoints -> 8, MaxRecursion -> 2`) intersect along a smooth curve in a
Demonstration snapshot. Woxi samples the surface on a uniform grid of
`(PlotPoints - 1) 2^MaxRecursion` cells per direction, and the
intersection of the two faceted sheets zigzags into a row of teeth one cell
wide; at `PlotPoints -> 15` it is smooth. Which cells Wolfram's adaptive
sampling refines (by curvature, or by where sheets cross) is not yet
verified.
## `CylindricalDecomposition` beyond one-variable rational formulas

Found by fuzzing (2026-12-12). Woxi checks the input as Wolfram does
(`nrtpi` for non-formulas, free parameters, inexact numbers, transcendental
functions and domain statements; `ivar` for numbers and strings named as
variables), but leaves several valid inputs unevaluated that Wolfram
decomposes:

```text
CylindricalDecomposition[x^2 + y^2 < 1, {x, y}]
  Wolfram: Inequality[-1, Less, x, Less, 1] && Inequality[-Sqrt[1 - x^2], Less, y, Less, Sqrt[1 - x^2]]
  Woxi:    CylindricalDecomposition[x^2 + y^2 < 1, {x, y}]
CylindricalDecomposition[Exists[y, x > y^2], x]
  Wolfram: x > 0
  Woxi:    CylindricalDecomposition[Exists[y, x > y^2], x]
CylindricalDecomposition[I x > 0, x]
  Wolfram: x < 0
  Woxi:    CylindricalDecomposition[I*x > 0, x]
```

## `Element` inside a message prints as `∈`

Found by fuzzing (2026-12-12). wolframscript prints a result's `Element`
in call form, but writes it as an infix `∈` when the expression is quoted
inside a message. Woxi uses call form in both places:

```text
CylindricalDecomposition[x > 0 && Element[x, Integers], x]
  Wolfram: CylindricalDecomposition::nrtpi: x > 0 && x ∈ Integers is not a logical formula …
           CylindricalDecomposition[x > 0 && Element[x, Integers], x]
  Woxi:    CylindricalDecomposition::nrtpi: x > 0 && Element[x, Integers] is not a logical formula …
           CylindricalDecomposition[x > 0 && Element[x, Integers], x]
```

## Messages of an argument repeated by numeric probes

Found by fuzzing (2026-12-12). Woxi has no "already evaluated" mark, so an
unevaluated argument that emitted a message (`Sin[1, 2]`) emits it again
whenever an implementation evaluates it once more. The plain re-evaluations
are gone (`Times`, `Plus`, `Power`, `Sort`, `Reverse`, `TrueQ`,
`Join`, `Together`, …), and a numeric function called with an argument
count it refuses is no longer evaluated numerically. Two kinds remain:

- Wolfram's sign and magnitude functions (`Abs`, `Sign`, `Positive`,
  `Conjugate`, `Clip`, `UnitBox`, …) evaluate a numeric argument with `N`
  once more and repeat its message; Woxi does not.
- Many other Woxi functions still re-evaluate their argument while working
  out a result (plots, charts, `Expand`, `Simplify`, `Apart`, dates, window
  functions, …) and repeat its message where Wolfram does not.

```text
Abs[Sin[1, 2]]
  Wolfram: Sin::argx (twice), Abs[Sin[1, 2]]
  Woxi:    Sin::argx (once),  Abs[Sin[1, 2]]
Simplify[Sin[1, 2]]
  Wolfram: Sin::argx (once),  Sin[1, 2]
  Woxi:    Sin::argx (repeated), Sin[1, 2]
```

## The direction of a symbolic `DirectedInfinity` is not normalized

Found by fuzzing (2026-12-13). Wolfram drops positive numeric factors from
a symbolic direction and turns a negated or raised variable into its sign;
Woxi keeps the direction as given. (The display `Infinity x`, `I Infinity`
in messages and `ToString` matches.)

```text
InputForm[DirectedInfinity[2 x]]
  Wolfram: InputForm[DirectedInfinity[x]]
  Woxi:    InputForm[DirectedInfinity[2*x]]
InputForm[DirectedInfinity[-x]]
  Wolfram: InputForm[DirectedInfinity[-Sign[x]]]
  Woxi:    InputForm[DirectedInfinity[-x]]
InputForm[DirectedInfinity[x]^2]
  Wolfram: InputForm[DirectedInfinity[Sign[x]^2]]
  Woxi:    InputForm[DirectedInfinity[x^2]]
```

## A product over a fraction in an exponent is written with `*`

Found by fuzzing (2026-12-13). An exponent that holds a fraction is written
linearly; Wolfram still separates the factors of its numerator with spaces.

```text
ToString[a^(b c/d)]
  Wolfram:  (b c)/d
           a
  Woxi:     (b*c)/d
           a
```

## `Hold[<||>]` shows the empty association as `<||>`

Found by fuzzing (2026-12-13). The parser makes `<||>` an association atom,
so a held one prints as such; Wolfram holds the unevaluated
`Association[]` call.

```text
Hold[<||>]
  Wolfram: Hold[Association[]]
  Woxi:    Hold[<||>]
```

## Powers with a symbolic exponent are not split into a common generator

Found by fuzzing (2026-12-13). Wolfram reads `E^(2 x)` as `(E^x)^2` and
`x^(2 n)` as `(x^n)^2` when it factors or takes a gcd; Woxi treats each
power as a generator of its own.

```text
PolynomialGCD[x^(2 n) - 1, x^n - 1]
  Wolfram: -1 + x^n
  Woxi:    1
Factor[E^(2 x) - 1]
  Wolfram: (-1 + E^x)*(1 + E^x)
  Woxi:    -1 + E^(2*x)
```

## An unorderable numeric quantity in a comparison chain

Found by fuzzing (2026-12-13). Wolfram decides the other segments of the
chain first and reports the undecidable one each time it re-evaluates the
remainder; Woxi reports it once and keeps the whole chain.

```text
Sin[1, 2] < 2 < 3
  Wolfram: Sin::argx, Less::nord2 (three times), General::stop,
           Sin[1, 2] < 2
  Woxi:    Sin::argx, Less::nord2 (once), Sin[1, 2] < 2 < 3
```

## Reduce with an integer declaration on only some variables

Found by fuzzing (2026-12-13). A declaration on every variable becomes the
domain argument, and declared variables the other conjuncts leave alone
keep their declaration; when a declared variable is also constrained
together with undeclared ones, Woxi leaves the call unevaluated.

```text
Reduce[Element[x, Integers] && x > y, {x, y}]
  Wolfram: Element[x, Integers] && y < x
  Woxi:    Reduce[Element[x, Integers] && x > y, {x, y}]
```

## `GaussianMatrix` with a negative radius

Found by fuzzing (2026-12-13). A non-negative radius is rounded half up for
the matrix size (`GaussianMatrix[1/2]` is `GaussianMatrix[{1, 1/4}]`);
negative radii follow a rule not yet decoded, so Woxi leaves them alone.

```text
GaussianMatrix[-1/2]
  Wolfram: {{1.}}
  Woxi:    GaussianMatrix[-1/2]
GaussianMatrix[-2]
  Wolfram: a 3×3 matrix with center 0.6419839889366777
  Woxi:    GaussianMatrix::size message, unevaluated
```

## `x (-Infinity)` is stored as `Times[-1, x, Infinity]`

Found by fuzzing (2026-12-13). Wolfram folds the sign into the infinity
(`Times[x, DirectedInfinity[-1]]`); Woxi keeps a `-1` factor. It prints the
same, but structural operations see the difference.

```text
Apply[List, x (-Infinity)]
  Wolfram: {x, -Infinity}
  Woxi:    {-1, x, Infinity}
```

## `PolarCurve` with a symbolic variable

Found by fuzzing (2026-12-13). `PolarCurve[r, x]` becomes a parametric
`Region`, which Woxi leaves unevaluated.

```text
PolarCurve[r, x]
  Wolfram: Region[ParametricRegion[{{r*Cos[x], r*Sin[x]}, 0 <= x <= 2*Pi}, {x}]]
  Woxi:    PolarCurve[r, x]
```

## Free variables of a constrained `NMinimize`

Found by fuzzing (2026-12-13). Without constraints a variable the objective
does not depend on stays at 0 in both. With constraints, Wolfram's search
moves such variables (and finishes the others inexactly); Woxi solves
exactly and leaves them at 0 or at the nearest bound.

```text
NMinimize[{x^2, y > 3}, {x, y, z}]
  Wolfram: {5.626021699738615*^-17, {x -> 7.500681102232393*^-9, y -> 103.90812366996701, z -> 10.}}
  Woxi:    {0., {x -> 0., y -> 3., z -> 0.}}
```

## `RegionDistance` of a point list

Found by fuzzing (2026-12-13). Wolfram asks `RegionEmbeddingDimension` of
each coordinate before it rejects the list, so a matrix of points also prints
`RegionEmbeddingDimension::reg` for its entries; Woxi reports only
`RegionDistance::reg`.

```text
RegionDistance[{1, 2}, {3, 0}]
  Wolfram: RegionEmbeddingDimension::reg (for 1 and for 2), RegionDistance::reg
  Woxi:    RegionDistance::reg
```

## Digits beyond the precision of an arbitrary-precision `ProductLog`

Both agree to the stated precision; the guard digits behind it differ, and a
complex value carries slightly different precision marks.

```text
N[ProductLog[1], 30]
  Wolfram: 0.5671432904097838729999686622103555497525469988492467573857`30.
  Woxi:    0.5671432904097838729999686622103555497538157871865125081352`30.
```

`Beta[1/3, 1/4] == Gamma[1/3] Gamma[1/4]/Gamma[7/12]` is `True` in wolframscript
and stays unevaluated in Woxi, like the other identities of special functions.

## Solutions of systems in product form

`Solve` finds the same solutions as wolframscript for systems such as
`{x^2 y == 1, x y^3 == 1}`, but differs in their spelling and order.

```text
Solve[{x y^2 == 2, x^2 y == 2}, {x, y}]
  Wolfram: {{x -> -(-2)^(1/3), y -> -(-2)^(1/3)}, ...}
  Woxi:    {{x -> -(-2)^(1/3), y -> -((-1)^(1/3)*2^(1/3))}, ...}
Solve[{x y == 1, x^2 + y^2 == 3}, {x, y}]
  Wolfram: {{x -> (-1 - Sqrt[5])/2, y -> (1 - Sqrt[5])/2}, ...}
  Woxi:    {{x -> (-1 - Sqrt[5])/2, y -> 2/(-1 - Sqrt[5])}, ...}
Solve[{x^3 == 1, y^3 == 1}, {x, y}]   (Wolfram varies x fastest, Woxi y)
Solve[{x^2 y == 1, x y^3 == 1}, {x, y}]   (order of the fifth roots)
```

## Order and last digits of `NSolve` for polynomial systems

`NSolve` finds all solutions of systems such as `{x + 2 y == k x, 3 x + 4 y ==
k y, x^2 + y^2 == 1}`. They differ from wolframscript's in the last digits, and
for some systems in their order.

```text
NSolve[{x^2 + y^2 == 1, x == y}, {x, y}]
  Wolfram: {{x -> -0.7071067811865476, y -> -0.7071067811865476}, {x -> 0.7071067811865476, y -> 0.7071067811865476}}
  Woxi:    {{x -> 0.7071067811865475, y -> 0.7071067811865475}, {x -> -0.7071067811865475, y -> -0.7071067811865475}}
```

## Forms of the solutions of polynomial systems with parameters

The values are equal; whether each one is written over a single denominator,
and how the cube roots of Cardano's formula are distributed, differs.

```text
Solve[{a == x + y, c == x^2 + y}, {x, y}]
  Wolfram: {..., {x -> (1 + Sqrt[1 - 4*a + 4*c])/2, y -> (-1 + 2*a - Sqrt[1 - 4*a + 4*c])/2}}
  Woxi:    {..., {x -> (1 + Sqrt[1 - 4*a + 4*c])/2, y -> -1/2 + a - Sqrt[1 - 4*a + 4*c]/2}}
Solve[{a == x + y, c == x^3 + y}, {x, y}]
```

## Powers with symbolic exponents in `Solve`

Woxi drops a factor `u^a` consistently. Wolfram does so for `x^a (1 - x) == 0`
but not always, and once drops a solution of another factor as well.

```text
Solve[(1 - x)^b (x^2 - 2) == 0, x]
  Wolfram: {{x -> Sqrt[2]}}
  Woxi:    {{x -> -Sqrt[2]}, {x -> Sqrt[2]}}
Solve[x^a Log[x] == 0, x]
  Wolfram: {{x -> 1}, {x -> 0^a^(-1)}}
  Woxi:    {{x -> 1}}
Solve[x^(a - 1) (1 - x)^(b - 1) (a (1 - x) - b x) == 0, x]
  Wolfram: {{x -> 1 - 0^b^(-1)}, {x -> a/(a + b)}}
  Woxi:    {{x -> a/(a + b)}}
```

## `Solve` for an unknown next to its own logarithm or Gaussian

`Solve` does not bring these equations into the form that `ProductLog` solves
and leaves them, and systems that contain them, unevaluated.

```text
Solve[x E^(-x^2) == 1, x]
  Wolfram: {{x -> -I*Sqrt[ProductLog[-2]/2]}}
Solve[{x Log[x] + y == 1, y == 0}, {x, y}]
  Wolfram: {{x -> ProductLog[1]^(-1), y -> 0}}
```

## Order of strings that differ in their whitespace

`Order` of two strings matches wolframscript on random strings of listed and
unlisted characters. Of 2,500 random pairs full of spaces, tabs and newlines, 8
differ: where the letters tie and the whitespace stands at different places.

```text
Order["A ", "\[CapitalAGrave]+ "]
  Wolfram: 1
  Woxi:    -1
Order["2\n", "2.\n"]
  Wolfram: 1
  Woxi:    -1
```

## Last digits and phases of `RowReduce` and `NullSpace` of machine matrices

`RowReduce`, `MatrixRank` and `NullSpace` use Wolfram's rank tolerances, and
the null vectors come from the same Householder reflections. Their last digits
depend on the BLAS kernels. The sign of the null vector of a singular square
matrix agrees in most cases (14 of 16 samples); its basis, where the null space
has more than one dimension, and the phase of a complex one follow rounding
noise in Wolfram.

```text
RowReduce[{{0.1, 0.2, 0.3}, {0.4, 0.5, 0.6}, {0.7, 0.8, 0.9}}]
  Wolfram: {{1, 0., -0.9999999999999998}, {0, 1, 2.}, {0, 0, 0}}
  Woxi:    {{1, 0., -1.0000000000000002}, {0, 1, 2.}, {0, 0, 0}}
NullSpace[{{1. + I, 2.}, {2. + 2. I, 4.}}]
  Wolfram: {{-0.6898979485566357 + 0.43670068381445487*I, 0.5632993161855451 + 0.1265986323710904*I}}
  Woxi:    {{0.816496580927726 + 5.733167046599009*^-17*I, -0.40824829046386313 - 0.4082482904638631*I}}
```

## Complex numbers inside held expressions

A written `1 + I` is held as `Plus[1, I]`, and an evaluated one put into a held
expression is a number. Two cases are left where an evaluated unit stands next
to written numbers, or only the unit tells two held expressions apart.

```text
ToString[FullForm[With[{z = 2 I}, Hold[z + 1]]]]
  Wolfram: Hold[Plus[Complex[0, 2], 1]]
  Woxi:    Hold[Complex[1, 2]]
Union[{Hold[I], Hold[Evaluate[I]]}]
  Wolfram: {Hold[I], Hold[I]}
  Woxi:    {Hold[I]}
N[Hold[I]]
  Wolfram: Hold[I]
  Woxi:    Hold[0. + 1.*I]
```

## Rules whose patterns hold alternatives, repeats or a condition keep their order

A new rule goes before the first one that matches everything it matches. Woxi
does not see this for alternatives against a head, for `x_..`, for a condition
written inside a pattern, and for sequence blanks inside a list next to other
arguments. Such rules stay in the order they were given in.

```text
f[x_Integer] := 1; f[x : (1 | 2)] := 2; f /@ {1, 2, 3}
  Wolfram: {2, 2, 1}
  Woxi:    {1, 1, 1}
f[x_ /; x > 2, 1] := 1; f[x_Integer /; x > 2, 1] := 2; {f[3, 1], f[3.5, 1]}
  Wolfram: {2, 1}
  Woxi:    {1, 1}
f[g[x_ ..]] := 1; f[g[x_]] := 2; {f[g[2]], f[g[1, 1]]}
  Wolfram: {2, 1}
  Woxi:    {1, 1}
f[{x_, y__}, 1] := 1; f[{x_, y_}, 1] := 2; {f[{1, 2}, 1], f[{1, 2, 3}, 1]}
  Wolfram: {2, 1}
  Woxi:    {1, 1}
```

`DownValues` lists rules without patterns in the order they were given in;
Wolfram sorts them.

```text
f[3] := 1; f[1] := 2; f[2] := 3; DownValues[f]
  Wolfram: {HoldPattern[f[1]] :> 2, HoldPattern[f[2]] :> 3, HoldPattern[f[3]] :> 1}
  Woxi:    {HoldPattern[f[3]] :> 1, HoldPattern[f[1]] :> 2, HoldPattern[f[2]] :> 3}
```

## Distances and spanning trees of weighted graphs

- Among several least spanning trees of an undirected graph, Woxi takes the
  edges of the same weight in the order of their vertices; wolframscript's
  order is not decoded (`List @@@ EdgeList[FindSpanningTree[Graph[{4 <-> 3,
  4 <-> 5, 3 <-> 1, 2 <-> 3, 5 <-> 2, 1 <-> 2, 4 <-> 2, 1 <-> 4}, EdgeWeight
  -> {1, 1, 1, 1, 1, 1, 1, 1}]]]` is `{{4, 5}, {4, 2}, {3, 1}, {1, 2}}`
  there). Directed and unweighted trees agree.
- `FindSpanningTree[Graph[{3 -> 4}, EdgeWeight -> {3}]]` has no edge in
  wolframscript; Woxi keeps `3 -> 4`.
- Around a cycle of negative length there are no shortest paths, and Woxi
  leaves the functions unevaluated. An undirected edge of negative weight is
  such a cycle. wolframscript returns the intermediate numbers of its
  algorithm (`GraphDiameter[Graph[{1 <-> 2, 2 <-> 3}, EdgeWeight -> {-1,
  3}]]` is `-2.`).
- `GraphDiameter[g, Method -> "Dijkstra"]` is a machine number in
  wolframscript even without weights.
- `Graph[{Property[1 <-> 2, EdgeWeight -> 7], 2 <-> 3}]` stays unevaluated in
  Woxi. A list of the wrong length as `EdgeWeight` is ignored there instead
  of leaving the graph unevaluated.

## `SpatialGraphDistribution` details

`Ball[]` and `Sphere[]` are valid regions in Woxi; wolframscript reports
`SpatialGraphDistribution::args` for them. When the radius is larger than
the unit square, wolframscript gives a complete graph without
`VertexCoordinates`; Woxi always keeps the points. An unknown option is
reported with `args` instead of `optx`. Distributions and regions from which
`RandomVariate` and `RandomPoint` cannot draw (`ImplicitRegion`,
`MultinomialDistribution`) leave `RandomGraph` unevaluated.

## Listing and saving definitions

`DownValues`, `Definition`, `Save` and their relatives print what
wolframscript prints, with these exceptions:

- The terms of a sum or product of patterns are in another order:
  `f[d_ + d_. g[x_]] := d; DownValues[f]` is
  `{HoldPattern[f[g[x_]*(d_.) + (d_)]] :> d}` in wolframscript and
  `{HoldPattern[f[(d_) + (d_.)*g[x_]]] :> d}` in Woxi.
- `x /; c := v` is listed as `HoldPattern[x] :> v /; c` instead of
  `HoldPattern[x /; c] :> v`.
- `x = Unevaluated[1 + 1]` keeps the `Unevaluated` in `OwnValues[x]`.
- A held `<|"a" -> y|>` is listed as `Association["a" -> y]` in wolframscript.
- A held `1/x` after a minus sign is `x^(-1)`: `f[x_] := x^2/3 - 1/x` lists
  `x^2/3 - x^(-1)`.
- `Save` does not wrap lines at the page width.
- Rules whose left sides destructure lists are ordered by a score, not by
  which of them matches less.

## `Format` and `MakeBoxes` definitions

- `Format[h[x_]] := "a"; ToString[h[7]]` is `a` in wolframscript and `h[7]`
  in Woxi, which applies the rule only to boxes. For the same reason
  `TeXForm[h[1]]` ignores a `MakeBoxes` definition of `h`.
- `FormatValues[h] = {HoldPattern[h[x_]] :> "H"}` also makes the rule for
  `MakeBoxes` that belongs to `Format[h[x_]] := "H"`.
- `Format[h[x_], TeXForm] := "a"; FormatValues[h]` is
  `{HoldPattern[\text{a}] :> "a"}` in wolframscript, where the listing is
  itself formatted with the new rule.
- `h /: MakeBoxes[h[x_], f_] := …` and `Format[h[x_]] := …` replace each
  other's rule for the boxes in wolframscript. Woxi keeps both, and `Format`
  wins.
- A rule given without a tag, `MakeBoxes[h[x_], StandardForm] := …`, is in
  `FormatValues[MakeBoxes]` in wolframscript and in `DownValues[MakeBoxes]`
  in Woxi.
- `MakeBoxes[b^(-1/3), StandardForm]` has the exponent
  `RowBox[{RowBox[{"-", "1"}], "/", "3"}]` in wolframscript and
  `RowBox[{"-", RowBox[{"1", "/", "3"}]}]` in Woxi.
  `MakeBoxes[b^(1/3), TraditionalForm]` is `RadicalBox["b", "3"]` there.
- `ToString[Defer[1 + 1], StandardForm]` is the text of a `DisplayForm`
  instead of a `\!\(\*…\)` escape.

## Up values of several symbols for the same call

`a /: k[a, b] = 1; b /: k[a, b] = 2; k[a, b]` is 1 in wolframscript, which
tries the up values of the first argument first; in Woxi the later definition
replaces the copy of the first. `k[h[1], 2] = "down"; h /: k[h[x_], f_] :=
"up"; k[h[1], 2]` is `up` there and `down` in Woxi; with the two definitions
the other way round both give `up`. `g /: N[f[g]] = 2` reports
`TagSet::tagpos` instead of `N::tag`.

## `Reduce` over the reals in several variables ignores where roots are real

```sh
wolframscript -code 'Reduce[x^2 + y^2 == 1, {x, y}, Reals]'
# Inequality[-1, LessEqual, x, LessEqual, 1] && (y == -Sqrt[1 - x^2] || y == Sqrt[1 - x^2])
woxi eval 'Reduce[x^2 + y^2 == 1, {x, y}, Reals]'
# y == -Sqrt[1 - x^2] || y == Sqrt[1 - x^2]
```

Woxi solves for the last variable and does not state (or check) that the
radicand is nonnegative. Where it never is, the answer is wrong:
`Reduce[x^2 + y^2 == -1, {x, y}, Reals]` is `False` in wolframscript and
`y == -Sqrt[-1 - x^2] || y == Sqrt[-1 - x^2]` in Woxi, and
`Reduce[y^2 == -x^2, {x, y}, Reals]` is `x == 0 && y == 0` there. A parameter
is treated the same way: `Reduce[y^2 == a, y, Reals]` lacks `a >= 0`.
Inequalities such as `x^2 + y^2 < 1` or `x^2 + y^2 <= -1` stay unevaluated.

`Reduce[1 <= x^2 <= 5, {x, y}, Integers]`, where `y` does not occur in the
condition, stays unevaluated too; wolframscript gives `Element[y, Integers]
&& (x == -2 || x == -1 || x == 1 || x == 2)`.

## Entity properties at a date

- Country data hold only the current figures. A numeric property at any
  `"Date"`, e.g. `EntityProperty["Country", "Population", {"Date" ->
  DateObject[{2000}]}]`, is `Missing["NotAvailable"]`; wolframscript has
  historical values.
- `"HelioCoordinates"` of a planet at a date comes from a two-body orbit and
  is within 0.002 AU of wolframscript's.

## Transcendental conditions over the reals: what still differs

```text
Reduce[Sin[x] >= 0, x, Reals]        (no bounds on x)
  Wolfram: Element[C[1], Integers] && Inequality[2*Pi*C[1], LessEqual, x, LessEqual, Pi + 2*Pi*C[1]]
  Woxi:    Reduce::nsmet, unevaluated
FunctionDomain[Sqrt[Sin[x]], x]
  Wolfram: the same periodic intervals
  Woxi:    Sin[x] >= 0
Reduce[Log[x] > y, x, Reals]         (a parameter)
  Wolfram: x > E^y
  Woxi:    Reduce::nsmet, unevaluated
Reduce[Floor[x] > 2 && x < 4, x, Reals]   (likewise Sign, UnitStep, x^x)
  Wolfram: Inequality[3, LessEqual, x, Less, 4]
  Woxi:    Reduce::nsmet, unevaluated
Reduce[Log[x] > 0 || x < -1, x, Reals]
  Wolfram: x > 1 || x < -1            (alternatives in the order written)
  Woxi:    x < -1 || x > 1
Solve[Log[x]^2 == a, x]
  Wolfram: E^(-Sqrt[a]) and E^Sqrt[a] with conditions on Im[Sqrt[a]]
  Woxi:    unevaluated
FunctionDomain[LegendreP[1/2, x], x]  (likewise Beta, Hypergeometric2F1, Gamma[a, x])
  Wolfram: x > -1
  Woxi:    FunctionDomain::nmet, unevaluated
```

`RealDigits` of a machine number in a base that is no power of two may differ
in its last digit: wolframscript's conversion is not correctly rounded.
`ListInterpolation[matrix, {{0, 1}}]` reads the rows as values with
derivatives in wolframscript and as a two-dimensional grid in Woxi.

## Exact matrix functions and denominator signs: what still differs

The values agree; the forms do not.

```text
MatrixPower[{{1, 2}, {3, 4}}, n]     (irrational eigenvalues; MatrixExp, MatrixLog likewise)
  Wolfram: products of unreduced radicals, (2^(-1 - n)*(5 - Sqrt[33])^n*(3 + Sqrt[33]))/Sqrt[33]
  Woxi:    reduced coefficients, (2^(-1 - n)*(5 - Sqrt[33])^n*(11 + Sqrt[33]))/11
MatrixExp[{{0, 1, 0}, {0, 0, 1}, {1, 0, 0}}]
  Wolfram: eigenvalues -(-1)^(1/3) and (-1)^(2/3)
  Woxi:    eigenvalues (-1 - I*Sqrt[3])/2 and (-1 + I*Sqrt[3])/2
MatrixExp[{{0, -3, 2}, {3, 0, -1}, {-2, 1, 0}} t]
  Wolfram: rational coefficients of Cos[Sqrt[14]*t] and Sin[Sqrt[14]*t]
  Woxi:    coefficients with 3 - (2*I)*Sqrt[14] in denominators
JordanDecomposition[{{a, b}, {0, a}}]
  Wolfram: {{{-1, 0}, {0, -b^(-1)}}, {{a, 1}, {0, a}}}
  Woxi:    {{{1, 0}, {0, b^(-1)}}, {{a, 1}, {0, a}}}
JordanDecomposition[{{1., 1.}, {0., 1.}}]
  Wolfram: {{{-1., 0.}, {0., -1.}}, {{1., 1}, {0, 1.}}}
  Woxi:    unevaluated
Together[c/((c - a) (c - b))]        (a numerator shared by several factors)
  Wolfram: c/((-a + c)*(-b + c))
  Woxi:    -(c/((a - c)*(-b + c)))
Together[k/(1 - 2 p) + n/((2 p - 1) (1 - q^n))]     (symbolic powers)
  Wolfram: -((-k + n + k*q^n)/((-1 + 2*p)*(-1 + q^n)))
  Woxi:    (k - n - k*q^n)/((-1 + 2*p)*(-1 + q^n))
LinearSolve[{{a, b}, {c, d}}, {a, 1}]
  Wolfram: {(-b + a*d)/(-(b*c) + a*d), (a - a*c)/(-(b*c) + a*d)}
  Woxi:    {(-b + a*d)/(-(b*c) + a*d), (-a + a*c)/(b*c - a*d)}
```

## Joint limits: what still differs

```text
Limit[(Sin[x] - Sin[y])/(x - y), {x, y} -> {0, 0}]
  Wolfram: 1
  Woxi:    unevaluated
Limit[f[x] + y, {x, y} -> {0, 0}]    (an undefined function)
  Wolfram: f[0]
  Woxi:    unevaluated
Limit[x^2, x -> 2, Direction -> "foo"]
  Wolfram: Limit::ldir, unevaluated
  Woxi:    4
Limit[a^n, n -> Infinity]            (a^x gives the other case)
  Wolfram: ConditionalExpression[0, Log[a] < 0]
  Woxi:    ConditionalExpression[Infinity, Log[a] > 0]
```

## Bessel integrals over a half line: forms and Laplace transforms

Verified 2026-12-23. The values agree, the forms do not; the transform is
not implemented for a power times a Bessel function.

```text
Integrate[Exp[-s t] BesselJ[0, t], {t, 0, Infinity}]
  Wolfram: ConditionalExpression[1/(Sqrt[1 + s^(-2)]*s), Re[s] > 0]
  Woxi:    ConditionalExpression[1/Sqrt[1 + s^2], Re[s] > 0]
Integrate[BesselJ[1/3, k] Exp[-2 k], {k, 0, Infinity}]
  Wolfram: (5 - Sqrt[5])/10
  Woxi:    1/(Sqrt[5]*(2 + Sqrt[5])^(1/3))
LaplaceTransform[t BesselJ[0, t], t, s]
  Wolfram: s/(1 + s^2)^(3/2)
  Woxi:    unevaluated
```

## NIntegrate with PrincipalValue across a double pole

The principal value does not exist. Both report `NIntegrate::ncvb`, but the
meaningless estimate returned with it differs (Wolfram about `2.29*^158`,
Woxi about `2490`).

## Escaped spaces beside operators in inline box notation

Not verified against `wolframscript`. In a string, Woxi reads the escaped
space of `"\!\(a\ +\ b\)"` as a plain space, so the box renderer cannot tell
it from the insignificant space of `"\!\(a + b\)"` and drops both. The front
end is expected to keep the escaped one as extra room.
## Hypergeometric2F1 with large machine parameters

Verified 2026-12-24 against mpmath at 60 digits. Wolfram's machine values
lose digits when the parameters are large; Woxi's are correct to rounding.

```text
Hypergeometric2F1[100.5, -90.2, 3.3, 0.9]        (0.016845667052182485…)
  Wolfram: 0.016845666871342275
  Woxi:    0.016845667052182486
Hypergeometric2F1[1000.5, -1000.2, 1.5, 0.9]     (-0.00023186931745133479…)
  Wolfram: -3.04160865651508964069998268490933967784`15.95*^461
  Woxi:    -0.0002318693174513348
```

## Legendre functions: closed forms that Woxi leaves unevaluated

Verified 2026-12-24. Inexact arguments evaluate in all of these cases.

```text
LegendreQ[-1, 2, x]                    (negative integer degrees)
  Wolfram: (-1 - x^2)/(-1 + x^2)
LegendreP[2, 1, 2, x]                  (types 2 and 3 with an order)
  Wolfram: -3*Sqrt[1 - x]*x*Sqrt[1 + x]
LegendreQ[2, 0, 3, x]
  Wolfram: (-3*x)/2 + ((-1 + 3*x^2)*(-1/2*Log[-1 + x] + Log[1 + x]/2))/2
```

## Struve and Kelvin functions of complex order

Verified 2026-12-24. They stay unevaluated in Woxi.

```text
StruveH[1.2 + 0.5 I, 3.]
  Wolfram: 1.0822934631080379 - 0.09408827147326371*I
KelvinBer[1.2 + 0.5 I, 3.]
  Wolfram: -2.0060845718579965 + 1.5344743139565777*I
```

## Bessel's integrals over an angle: conditions and shifted ranges

Verified 2026-12-24. The conditions are equivalent. In the last case Woxi
uses that the integrand has the period Pi.

```text
Integrate[Cos[Sqrt[k] Cos[p]], {p, 0, Pi}]
  Wolfram: ConditionalExpression[Pi*BesselJ[0, Sqrt[k]], Re[k] >= 0 && Im[k] == 0]
  Woxi:    ConditionalExpression[Pi*BesselJ[0, Sqrt[k]], Element[Sqrt[k], Reals]]
Integrate[Cos[(a b + c) Cos[p]], {p, 0, Pi}]
  Wolfram: ... Im[c] + Im[b]*Re[a] + Im[a]*Re[b] == 0]
  Woxi:    ... Im[a*b] + Im[c] == 0]
Integrate[Cos[k Cos[p]], {p, Pi/4, 5 Pi/4}]
  Wolfram: unevaluated
  Woxi:    ConditionalExpression[Pi*BesselJ[0, Abs[k]], Element[k, Reals]]
```

## Exponential integrals: forms, and cases that stay unevaluated

Verified 2026-12-24. The values agree where both have one. Woxi leaves the
terms of a definite integral apart where WL factors them, and writes a
hyperbolic function with a numeric shift through exponentials.

```text
Integrate[Exp[x]/(x-3), {x, 0, 2}]
  Wolfram: E^3*(-ExpIntegralEi[-3] + ExpIntegralEi[-1])
  Woxi:    -(E^3*ExpIntegralEi[-3]) + E^3*ExpIntegralEi[-1]
Integrate[Sin[x]^2/x, {x, 0, 1}]
  Wolfram: (EulerGamma - CosIntegral[2] + Log[2])/2
  Woxi:    EulerGamma/2 - CosIntegral[2]/2 + Log[2]/2
Integrate[Sin[x]^2/x^2, {x, 0, 1}]
  Wolfram: -Sin[1]^2 + SinIntegral[2]
  Woxi:    -1/2 + (Cos[2] + 2*SinIntegral[2])/2
Integrate[Sin[x]/(x-3), {x, 0, 4}]
  Wolfram: also reports Integrate::idiv
```

Unevaluated in Woxi:

- `Integrate[Sin[x]/(x^2+1), x]` and `Integrate[Exp[x]/(x^2+1), x]`
  (complex poles)
- `Integrate[(1-Cos[x])/x, {x, 0, 1}]`,
  `Integrate[(1-Cos[x])/x^2, {x, 0, Infinity}]` (`Pi/2`),
  `Integrate[(Exp[-x]-Exp[-2x])/x, {x, 0, Infinity}]` (`Log[2]`),
  `Integrate[Sin[x]^3/x^3, {x, 0, Infinity}]` (`(3*Pi)/8`), and
  `Integrate[Sin[x]^4/x^4, {x, 0, Infinity}]` (`Pi/3`)

## Series of special functions about a singular point

Verified 2026-12-24. Woxi's coefficients contain `Indeterminate` or
unevaluated derivatives.

- `Series[Gamma[1/2, x], {x, 0, 4}]`, `Series[LogIntegral[1 + x], {x, 0, 4}]`
- `Series[ArcSec[1 + x], {x, 0, 4}]`, `Series[Zeta[x], {x, 0, 4}]`,
  `Series[Binomial[2, x], {x, 0, 4}]`
- `Series[SinIntegral[x], {x, Infinity, 2}]` stays unevaluated.
- `Series[SinIntegral[x], {x, 1, 2}]` has `Sinc[1]` for WL's `Sin[1]`.
- `Series[ExpIntegralEi[x], {x, 0, 4}]` lacks WL's branch term
  `-I*Pi*Floor[(Pi + Arg[x])/(2*Pi)]`.

`Limit[UnitStep[x] + 1/Log[-x], x -> 0, Direction -> "FromBelow"]` is `1` in
Woxi, `0` in WL: the slow logarithm hides the jump from the samples.

## ZTransform of sums

Verified 2026-12-24. Equivalent forms.

```text
ZTransform[n^2 + n + 1, n, z]
  Wolfram: (z + z^3)/(-1 + z)^3
  Woxi:    (z*(1 + z^2))/(-1 + z)^3
ZTransform[a n + b, n, z]
  Wolfram: ((a + b*(-1 + z))*z)/(-1 + z)^2
  Woxi:    (z*(a - b + b*z))/(-1 + z)^2
ZTransform[n 2^n + 3, n, z]
  Wolfram: (2/(-2 + z)^2 + 3/(-1 + z))*z
  Woxi:    one fraction
```

## Fractional order PolyLog, LerchPhi and Zeta at machine precision

Verified 2026-12-24. WL's machine values are off from about the 10th digit;
Woxi's agree with WL's own 20-digit arithmetic and are kept.

```text
PolyLog[2.5, 0.999]
  Wolfram: 1.3389476333463128 (exact: 1.33894763328024948…)
  Woxi:    1.3389476332802495
PolyLog[2.5, -3]
  Wolfram: -2.1627007121473225 - 1.4432899320127035*^-15*I
  Woxi:    -2.1627007120020587
```

`LerchPhi[2, 2.5, 0.5]` stays unevaluated in Woxi.

## Calls with unusual arguments

Verified 2026-12-24.

- `ContinuedFractionK[1, 2, {k, 1, n}]` has a closed form in WL.
- `TensorSymmetry[t, slots]` stays unevaluated in Woxi.
- `RegionMember[Disk[]]` is a `RegionMemberFunction` in WL.
- `SubsetPosition[{1, 2}, {1}, 10]` ignores its third argument in WL.
- `DatePlus["abc", 1]` is `DatePlus::date` in WL.
- `Covariance[{1, 2}, NormalDistribution[0, 1]]` is `Covariance::vctmat`.
- `HornerForm[0.5 x^2 + x y/3 + 1, x]` begins with `1.` in WL.
- `x*(1 + (1/2 + I)*x)` is ordered as `(1 + (1/2 + I)*x)*x` in WL.
- `NextDate[date, "BusinessDay"]`, `"Instant"` and `Automatic` (and the same
  for `PreviousDate`) stay unevaluated in Woxi.
- `CForm[]`, `TeXForm[1, 2]` and the other output forms report `argx` in WL
  when they are formatted (`ToString[CForm[], InputForm]`), not as a call.
- `AlgebraicNumber[Sqrt[2], {0, 1}]^2` and other arithmetic with algebraic
  numbers is carried out in WL and stays a sum, product or power in Woxi.
- `CoefficientList[x^3 + x^2 + 1, x^2]` is `{1 + (x^2)^(3/2), 1}` in WL,
  `{1 + x^3, 1}` in Woxi.
- `PolynomialExtendedGCD[x^2 - 1., x - 1, x]` stays unevaluated in Woxi:
  the inexact remainder `0.` is not taken for zero.
- `FindInstance[x > 1, x, Integers]` is some other instance (`28`) in WL.
- `Eliminate[{f[1] + x == 3, x - y == 1}, x]` is `2 - f[1] == y` in WL,
  `2 - y == f[1]` in Woxi.
- `RootIntervals[a^2 - 2]` stays unevaluated in Woxi.

## Transformed fields and coordinate charts

Verified 2026-12-24.

- `CoordinateTransform["Bipolar" -> "Cartesian", {u, v}]` has the sign in the
  numerator in Woxi, `-((a*Sin[u])/(Cos[u] - Cosh[v]))` in WL.
- `CoordinateChartData[chart, "ScaleFactors", point]` stays unevaluated.
- `TransformedField["PlanarParabolic" -> "Cartesian", …]` stays unevaluated:
  the chart has no inverse mapping in Woxi.
- `TransformedField["Cartesian" -> "Polar", Sqrt[x^2 + y^2], {x, y} -> {r,
  t}]` is `Sqrt[r^2*(Cos[t]^2 + Sin[t]^2)]` in WL,
  `Sqrt[r^2*Cos[t]^2 + r^2*Sin[t]^2]` in Woxi.

## Maximum-likelihood estimates at machine precision

Verified 2026-12-24. WL stops its numeric search early; Woxi's estimates
satisfy the likelihood equations to more digits and are kept.

```text
EstimatedDistribution[{1, 1, 2}, LogisticDistribution[a, b]]
  Wolfram: LogisticDistribution[1.2627407875726508, 0.28620162224680024]
  Woxi:    LogisticDistribution[1.2627533499973866, 0.2861999390652034]
```

Where the likelihood has no maximum (`CauchyDistribution` on `{1, 1, 2}`,
`NegativeBinomialDistribution` on underdispersed counts, `StudentT` on data
within its unit scale) both return an arbitrary point of the search.

## Graph functions of edge lists and digraphs

- `LineGraph` of a digraph numbers the arcs in `EdgeList` order; wolframscript
  sometimes in an order of its own:

  ```sh
  wolframscript -code 'EdgeList[LineGraph[{1->2, 1->3, 1->4, 2->3, 3->4}]]'
  # {1 -> 2, 3 -> 4, 2 -> 4} (woxi: {1 -> 4, 2 -> 5, 4 -> 5})
  ```

- `FindPostmanTour` of a strongly connected digraph that is not Eulerian stays
  unevaluated.
- `FindSpanningTree` and `FindMinimumCostFlow` of a list of pairs read them as
  edges, wolframscript as points and as a cost matrix.
- Of components of the same size, wolframscript lists the last first
  (`ConnectedComponents[{{1, 2}, {3, 4}}]` is `{{3, 4}, {1, 2}}`).
- Messages about the second argument (`EdgeDelete::inv`) show the graph an edge
  list makes, not the list.

## Polynomials, interpolation and windows of symbolic arguments

- A machine half-integer order of a Bessel function with a symbolic argument
  (`BesselK[2.5, x]`) stays unevaluated; wolframscript writes the elementary
  form with 38-digit coefficients of machine precision.
- `CoefficientList[x + x^2, x^2]` is `{x, 1}`; wolframscript writes the other
  powers of `x` as powers of the variable (`{Sqrt[x^2], 1}`).
- `Interpolation[{a, b, c}][3/2]` is expanded (`(3*a)/8 + (3*b)/4 - c/8`);
  wolframscript keeps the nested form of its evaluation.
- `Root[x^2 + Sqrt[2] x - 1, 1]` is `(-Sqrt[2] - Sqrt[6])/2`, in wolframscript
  `-Sqrt[3/2] - 1/Sqrt[2]`.
- `LinearSolve[m]` stays unevaluated instead of making a `LinearSolveFunction`.
- `GaussianWindow[1, x]` and `KaiserWindow[2, x]` stay unevaluated;
  wolframscript gives 0 outside the window whatever the parameter is.

## RootSum and square-free factors

- A summand with a logarithm of the root and other terms
  (`RootSum[#^3 - # - 1 &, Log[#]/2 + 1/# &]`) is summed term by term;
  wolframscript keeps a `RootSum` of the whole summand.
- `RootSum[#^3 - 1 &, 1/(# - 1) &]` is `ComplexInfinity`, in wolframscript -1.
- Derivatives keep powers of the root as they are; wolframscript reduces them
  by the polynomial (`#^4` becomes `# + #^2` for `#^3 - # - 1`).
- `ToRadicals` of a `RootSum` over a cubic writes Cardano's formula in another
  form.
- `FactorSquareFree[x^2 y - y^3]` is `-(y*(-x^2 + y^2))`, in wolframscript
  `y*(x^2 - y^2)`; `FactorSquareFreeList[x^3 - Sqrt[2]]` differs in sign too.
- `FactorSquareFree` of a polynomial with inexact coefficients only expands.

## Recurrences and transforms

The values agree; wolframscript writes them in another form:

- `RSolve` with a sum over a shifted polynomial: `RSolve[a[n] == a[n-1] + n,
  a[n], n]` is `-1/2*((-1 - n)*n) + C[1]`, `RSolve[a[n+1] == a[n] + n^3, …]` is
  `((-1 + n)*n*(-n + n^2))/4 + C[1]`, `RSolve[a[n+1] == 3 a[n] + n^2, …]` is in
  terms of `HarmonicNumber[n, -2, 1/3]`.
- `LaplaceTransform[Sinh[t]^2, t, s]` is `Beta[-1 + s/2, 3]/8`,
  `LaplaceTransform[E^t Cos[t]^2, t, s]` is in Horner form.
- `InverseLaplaceTransform` of quadratics to a power that are shifted, and of
  `1/(s^4 + 4)`, is in terms of `E^((1 + I) t)`.
- `InverseZTransform` of functions with complex poles is in terms of
  `E^((I/2) n Pi)`; `InverseZTransform[1/((z - 1) (z - 2)), z, n]` is
  `((-2 + 2^n)*(1 - UnitStep[-n]))/2`.

Values that are wrong in wolframscript:

- `LaplaceTransform[Sin[t] Cos[t]/t, t, s]` is `Pi/8` there, in Woxi
  `ArcTan[2/s]/2`.
- `InverseZTransform[z/(z - 1) + z/(z - 2), z, n]` is `2^(1 + n)` there, in Woxi
  `1 + 2^n`.

Unevaluated in Woxi:

- Systems of recurrences (`RSolve[{a[n+1] == b[n], b[n+1] == a[n]}, …]`),
  `RSolve[a[2 n] == a[n] + 1, …]`, `RSolve[{a[n+1] == a[n]^2, a[0] == 2}, …]`,
  `RSolve[{a[n+1] == a[n]/(1 + a[n]), a[0] == 1}, …]`,
  `RSolve[a[n+1] == n a[n] + 1, …]`.
- `LaplaceTransform` of `1/(a + t)`, `1/(1 + t^2)`, `Tanh[t]`, `Sech[t]`,
  `FresnelS[t]`, `BesselI[0, t]`, `SquareWave[t]` and `Abs[Sin[t]]`.
- `InverseZTransform[(z + 1)/(z - 1), z, n]` and
  `ZTransform[If[n < 3, 1, 0], n, z]`.

`Infinity/s - Infinity/s` is 0 in Woxi, in wolframscript it stays.

## Antiderivatives of special functions and roots

The derivatives agree; wolframscript writes these in another form:

- `Integrate[1/(1 + E^x), x]` and the like by `ArcTanh[1 + 2*E^x]`,
  `Integrate[1/(a + b E^x), x]` by `Log[E^x]`.
- `Integrate[1/(1 + x^2)^2, x]` over the common denominator,
  `Integrate[1/(x^n + 1), x]` for `n` of 5, 6 and 8 without `RootSum`,
  `Integrate[x^2/(x^6 + 1), x]` as `ArcTan[x^3]/3`.
- `Integrate[x Sqrt[a x + b], x]`, `Integrate[x/(a x + b), x]` and
  `Integrate[x^n Log[x], x]` over a common denominator.
- `Integrate[Sqrt[Tan[x]], x]` and `Integrate[Tan[x]^(1/3), x]` by powers of
  `-1`, `Integrate[1/(1 + Tan[x]), x]` by complex logarithms.
- `Integrate[(1 + x^2)^(-4/3), x]` and `Integrate[x^4/Sqrt[1 - x^4], x]` with
  the power reduced first.

Unevaluated in Woxi:

- `Integrate[Sqrt[(1 - x)/(1 + x)], x]` and other roots of linear fractions,
  `ArcSec[x]`, `x^2/(1 + x^2) ArcTan[x]`, `x^n Log[x]^2`, `Sqrt[Cot[x]]`,
  `Sqrt[Sinh[x]]`, `Sqrt[Cosh[x]]`, `(1 + Cos[x])^(3/2)`,
  `Sqrt[1 - k^2 x^2]/Sqrt[1 - x^2]`, `1/(1 + E^(a x))`, `1/(1 + 2^x)`,
  `x/(1 + E^x)^2`, `Log[1 + x]/(1 + x^2)`, `Log[1 + x]/(2 + x)`.
- Over a range: `Log[Sin[x]]` over `{x, 0, 1}`, `x Cot[x]` and `x Csc[x]` over
  a quarter period, `ArcTan[x]^2` over `{x, 0, 1}`, `Erfc[x]^2` over the half
  line.

`Integrate[Sin[x]^(4/3), {x, 0, Pi/2}]` has other arguments of `Gamma` in
wolframscript, `Integrate[x^2 E^(-x^2), {x, 0, 1}]` has `Erfc[1]` for `Erf[1]`.

`Series[BarnesG[x], {x, 0, 3}]` has an unevaluated third derivative in Woxi.

## Definite integrals

Without assumptions on the parameters wolframscript gives a `Piecewise` or
`ConditionalExpression` where Woxi stays unevaluated or leaves a condition out:

- `Integrate[1/(a + Cos[x]), {x, 0, 2 Pi}]`,
  `Integrate[Cos[a x]/(b^2 + x^2), {x, 0, Infinity}]`,
  `Integrate[1/(a^2 + x^2), {x, 0, Infinity}]`,
  `Integrate[Tan[a x], {x, 0, 1}]`, `Integrate[Sin[a x]/x, {x, 0, Infinity}]`.

The values agree numerically; wolframscript writes them in another form:

- `Integrate[Cos[x]/(x^2 + x + 1), {x, -Infinity, Infinity}]` and
  `Integrate[x^3 Sin[x]/(1 + x^4), {x, 0, Infinity}]` by powers of `-1`.
- `Integrate[Cos[x]^2/(1 + x^2), {x, -Infinity, Infinity}]` is
  `Pi - (Pi*Sinh[1])/E` and
  `Integrate[Sin[a x]/(x (1 + x^2)), {x, 0, Infinity}, Assumptions -> a > 0]`
  is `(Pi*(1 - Cosh[a] + Sinh[a]))/2`.
- `Integrate[1/(a + Tan[x]^2), {x, 0, Pi/2}, Assumptions -> a > 0]` is
  `Pi/(2*(Sqrt[a] + a))`, and an `ArcTanh` of an imaginary argument is an
  `ArcTan` (`Integrate[1/(a + Cos[x]), {x, 0, 1}, Assumptions -> a > 1]`).

- `Integrate[Log[x]/(1 + x^3), {x, 0, 1}]` and other denominators with complex
  roots are `PolyLog`s at powers of `-1`, in Woxi `Zeta[2, p/q]`;
  `Integrate[Log[x]^2/(1 + x^2), {x, 0, 1}]` is
  `I*(PolyLog[3, -I] - PolyLog[3, I])`, in Woxi `Pi^3/16`.
- `Integrate[Sqrt[1 - x^4], {x, 0, 1}]` is `(2*EllipticK[-1])/3`, in Woxi a
  quotient of `Gamma`s, and `Integrate[Cot[x]^(1/4), {x, 0, Pi/2}]` is
  `Sqrt[1 - 1/Sqrt[2]]*Pi`, in Woxi `(Pi*Sec[Pi/8])/2`.
- `Integrate[Sqrt[x]/(E^x + 1), {x, 0, Infinity}]` is
  `-1/4*((-2 + Sqrt[2])*Sqrt[Pi]*Zeta[3/2])`.
- `Integrate[Log[1 + x]/x^2, {x, 1, Infinity}]` is `Log[4]`, in Woxi
  `2*Log[2]`; `Integrate[x Log[1 + x], {x, 0, 1}]` is `1/4`, where Woxi leaves
  the logarithms uncanceled.

Unevaluated in Woxi:

- Logarithms of waves up to `Pi/4` or times powers of `x`
  (`Integrate[Log[Tan[x]], {x, 0, Pi/4}]`), and powers of `x` over waves
  (`Integrate[x/Sin[x], {x, 0, Pi/2}]`).
- `Integrate[ArcSin[x]/x, {x, 0, 1}]`, `Integrate[ArcTan[x]^2, {x, 0, 1}]`,
  `Integrate[Log[1 + x]/(1 + x^2), {x, 0, 1}]` and
  `Integrate[Log[1 + x^2]/(1 + x^2), {x, 0, Infinity}]`.
- `AiryAi`, `Gamma[0, x]`, `Erfc[x]^2` and products of Bessel functions over
  the half-line.
- `Integrate[Cos[x]/(1 + x^6), {x, -Infinity, Infinity}]` (the roots are nested
  radicals), `Integrate[1/(1 + Sin[x]^4), {x, 0, 2 Pi}]` and
  `Integrate[Sin[x]/(1 + x^2), {x, 0, Infinity}]` (exponential integrals).

## Infinite sums

The values agree numerically; wolframscript writes them in another form:

- `2*Log[2]` where wolframscript keeps `Log[4]` (`Sum[1/(n (4 n^2 - 1)),
  {n, 1, Infinity}]`), and fifths as `PolyGamma[0, 1/5]` instead of radicals.
- `Sum[1/(n^4 - 1), {n, 2, Infinity}]` is `(7 - 2*Pi*Coth[Pi])/8`, in
  wolframscript `7/8 - (Pi*Coth[Pi])/4`; `Sum[1/(n^2 - 3), {n, 1, Infinity}]`
  and `Sum[1/((n^2 + 1) (n^2 + 4)), {n, 1, Infinity}]` are simpler in Woxi.
- `Sum[1/(n^4 + 5 n^2 + 7), {n, 1, Infinity}]` is a `RootSum` of `PolyGamma`,
  in wolframscript cotangents at the square roots.

These stay unevaluated:

- repeated quadratic poles above the second order or with a linear numerator
  (`Sum[n/(n^2 + 1)^2, {n, 1, Infinity}]`), and repeated cubic ones;
- alternating sums with quadratic denominators and a linear numerator, or with
  poles at fifths and sixths;
- cosines and sines over the odd numbers (`Sum[Sin[(2 n + 1) x]/(2 n + 1),
  {n, 0, Infinity}]`) and `Sum[Sin[n]^2/n^2, {n, 1, Infinity}]`;
- `Fibonacci[n]/n!`, `Fibonacci[n]^2`, `HarmonicNumber[n]^2/n^2`, `Zeta[n]/n`,
  `(-1)^n Log[n]/n`, and `ArcTan[1/n^2]`;
- `QPolyGamma` sums (`Sum[1/(E^n - 1), {n, 1, Infinity}]`) and `EllipticTheta`
  ones (`Sum[E^(-n^2), {n, -Infinity, Infinity}]`);
- the finite `Sum[1/(n^2 + 1), {n, 1, m}]`.

`Apart` writes `-((-1 + Sin[x])/(1 + x))` where wolframscript writes
`(1 - Sin[x])/(1 + x)`.

`Sum[Sqrt[n + 1] - Sqrt[n], {n, 1, Infinity}]` diverges, as Woxi says;
wolframscript gives the regularized `-1`.

Power series agree numerically but differ in form: `(1 - x)^(-1 - k)` for
`-(1/((1 - x)^k*(-1 + x)))`, `E^Cos[x]*Cos[Sin[x]]` where wolframscript may
write `Cosh[Cos[x]] + Sinh[Cos[x]]`, `ArcTanh[1/3]` for `Log[2]/2`, and
`EllipticK[1/2]`, which wolframscript turns into gamma functions.

## Optimization, units and probabilities

- `KnapsackSolve` has several best answers when payoffs per cost agree;
  `KnapsackSolve[{4, 6}, 7]` is `{0, 1}` in wolframscript (Woxi `{1, 0}`), and
  `KnapsackSolve[{{2, 2}, {3, 3}}, 6]` is `{0, 2}` (Woxi `{3, 0}`). The same
  holds for `FindVertexCover[WheelGraph[5]]` and for
  `LinearOptimization[x + y, {1 <= x <= 3, x + y == 4}, {x, y}]`.
- `LinearOptimization` does not support vector inequalities, irrational data
  (`x >= Pi`) and the property `"DualMaximizer"`; wolframscript reads `y != 2`
  as an equation.
- `UnitSimplify` gives square meters for products of imperial lengths, where
  wolframscript picks square centimeters or hectares, and newtons and pascals
  where it picks ponds and decibars; `5 Amperes Hours` is `18 Kilocoulombs`.
- `BooleanFunction[110, {a, b, c}]` is another minimal disjunction.
- `Quantile` at a symbolic probability is missing for `FRatioDistribution`,
  `TriangularDistribution` and discrete distributions.
- `Probability[a < x < b, x \[Distributed] NormalDistribution[0, 1]]` is a
  `Piecewise` over `a < b`; chi-square, Student t and Maxwell tails stay in
  regularized functions or in another form.
- `LineGraph[PathGraph[Range[4]]]` writes its edges as `2 <-> 1`, and
  `ConnectedComponents` lists the vertices of a component as they are found
  (`{{2, 1}, {4, 3}}`); Woxi keeps the order of the vertex list.
- `AsymptoticSolve` leaves equations whose unperturbed roots are `Root`
  objects unevaluated, and systems without a point; complex cube roots of
  unity keep other forms in the coefficients.
- `AsymptoticIntegrate` has no oscillating kernels (`Cos[x t]`, `E^(I x t)`),
  no contributions of several end points, no `t^x` kernels, and only the
  leading term of Laplace's method; for `E^(-x t^2)` over `{t, 0, 1}`
  wolframscript's order 2 has the wrong sign, Woxi gives the leading term.
- `NumberExpand` of a real is implemented for base 10 at machine precision;
  for `0.0012` wolframscript shows rounding artifacts (`9/100000, …`).

## Exact `Expectation` and `HazardFunction`

- `Expectation[Exp[x], x \[Distributed] ExponentialDistribution[1]]` diverges.
  wolframscript reports `0`, and `-1` for `Exp[2 x]` (the continued
  moment-generating function); Woxi leaves the first unevaluated.
- `Expectation[1/x, …]` over `GammaDistribution[a, b]` and
  `BetaDistribution[a, b]` stays unevaluated in wolframscript, Woxi gives the
  value for `a > 1`.
- Still unevaluated: `1/(x + 1)` and `x (x - 1)` over
  `BinomialDistribution[n, p]`, `Mod[x, 2]` over `PoissonDistribution[m]`,
  `1/(1 + x^2)` over `CauchyDistribution[0, 1]`, and `HazardFunction` of
  Maxwell, Laplace, uniform, Gamma and log-normal distributions.
- Exact expectations that cannot be found stay unevaluated; `NExpectation`
  integrates numerically and differs in the last digits.
- `HistogramList` picks other automatic bins for some small lists
  (`{1, 2, 2, 3, 5}` gives width 2 in wolframscript, `{1, 2, 3}` width 1).

## Probabilities and derived distributions

- Equivalent forms that differ:
  `Probability[x + y < 1, …]` over exponentials with rates `a` and `b`;
  `x < y` over geometric variables with symbolic parameters; `x <= 3` and
  `1 <= x <= 3` over geometric, binomial and negative binomial variables;
  tails of binomial variables with a symbolic number of trials; `x > a` over
  Poisson, Weibull, Gamma, Beta, Laplace, logistic and Cauchy variables;
  `a < x < b` over `UniformDistribution[]`.
- `Probability[x > a, x \[Distributed] LogNormalDistribution[0, 1]]` is `0`
  for `a <= 0` in wolframscript, where the probability is 1.
- Still unevaluated: `Probability[Mod[x, 2] == 0, …]` over
  `PoissonDistribution[m]`; `PDF` and `CDF` of
  `TransformedDistribution[Exp[x], …]` and other transformations that are no
  powers; `StationaryDistribution` of a `DiscreteMarkovProcess`;
  `Mean[TruncatedDistribution[{a, b}, UniformDistribution[{0, 1}]]]`.
- Moments of truncated and censored normal distributions, and
  `Kurtosis[BetaDistribution[a, b]]`, are not brought to wolframscript's form.

## Integrals over regions, arc length and curvature

- `Integrate[f, p \[Element] reg]` works for the basic solids, polygons in
  the plane, lines, points, `ImplicitRegion` with polynomial inequalities and
  `ParametricRegion` with constant ranges. Unions and other Boolean regions,
  cylinders and cones about a slanted axis, and ellipsoid surfaces stay
  unevaluated. `x \[Element] Line[{{0}, {1}}]` gives a list in wolframscript.
- `NIntegrate` over a region evaluates the exact integral and differs in the
  last digits.
- `RegionMember[reg, {x, y}]` with symbolic coordinates: unevaluated for
  regions with symbolic parameters, `Line`, `Cylinder`, `HalfPlane` and
  `InfiniteLine`; a partly numeric point is not simplified further
  (`RegionMember[Disk[], {x, 2}]` is `False` in wolframscript). The operator
  form `RegionMember[reg]` stays unevaluated.
- `ArcCurvature` of curves with exponentials and of the astroid
  (`Sqrt[Csc[t]^2 + Sec[t]^2]/3`) has another form, and
  `FrenetSerretSystem` is not simplified the same way.
- `ArcLength[{t, t^2}, {t, 0, 1}]` and other lengths are not written over one
  denominator.
- Definite integrals in another form: `1/(1 + E^t)^2`,
  `Sin[x] Sin[2 x] Sin[3 x]`, `1/(1 + Sqrt[x])`, `1/(x + Sqrt[x])`,
  `Tan[x]^3`, `Sec[x]^3`, `Sqrt[Tan[x]]`, `Log[x]^2/x^2`.
- `Integrate[Sqrt[1 + 1/x^2], x]` and `Integrate[Sqrt[1 - 1/x^2], x]` stay
  unevaluated.
- `Eigensystem` of a matrix with nested or complex radicals as eigenvalues
  (the path graph on four vertices, a circulant) is not denested.
- `IsolatingInterval` and `RootIntervals` choose other or no intervals.

## Integral transforms, convolutions, Green's functions, eigenvalues

- `HankelTransform`: powers, exponentials and Gaussians with a numeric rate,
  a unit step and `1/Sqrt[c + r^2]` only. Symbolic rates stay unevaluated
  (wolframscript: `1/(a^2*(1 + s^2/a^2)^(3/2))`), as do results that need
  `MeijerG`; `r Exp[-r]` and `r^2 Exp[-r^2]` differ in form.
- `Convolve`: `Exp[-Abs[x]]` with itself, `UnitBox` or `UnitTriangle` with a
  step or a triangle and a numeric point stay unevaluated. Products of causal
  exponentials and sines have another form (`Sinh[y]/E^(2*y)`,
  `1 - Cosh[y] + Sinh[y]`).
- `DiscreteConvolve[n UnitStep[n], 2^n UnitStep[n], n, m]` stays unevaluated;
  `a^n` with `b^n`, and `(1/2)^n` with `(1/4)^n`, have another form.
- `GreenFunction` handles constant coefficients: initial value problems on
  `{x, 0, Infinity}` and two-point conditions without a first derivative. With
  exponential solutions (`u'' - u`) the branches are not factored.
- `DEigenvalues` and `DEigensystem` handle constant coefficients on intervals
  and boxes with Dirichlet or Neumann conditions, and the oscillator.
- `SeriesCoefficient` at a symbolic index: no closed form for denominators
  with irrational roots except `x/(1 - x - x^2)` and `1/(1 - p x + x^2)`, for
  `Exp[x]/(1 - x)`, `BesselJ[0, x]`, `(1 - Sqrt[1 - 4 x])/(2 x)` and
  `-Log[1 - x]/(1 - x)`; `1/(1 + x^2)`, `Sin[2 x]` and `Exp[x] + 1/(1 - x)`
  differ in form.
- `FourierTransform[Sin[t]^2/t^2, t, w]` stays unevaluated.
- `InverseLaplaceTransform` at complex poles is written with sines and
  cosines, by wolframscript with complex exponentials
  (`1/(s^2 + 2 s + 5)`); `LaplaceTransform[UnitStep[t - 2] t, t, s]` is over
  one denominator.
- `Product[1 + x^(-2^k), {k, 0, n}]` has another form, and
  `Product[1 + 1/2^(2^k), {k, 0, Infinity}]` stays unevaluated.
- `Sum[1/(k^2 2^k), {k, 1, Infinity}]` and the cube are written over one
  denominator.

## Exact optimization: which of several optimal points is named

- On a flat stretch of an objective with `Abs`, `Max` or `Min`, the point is
  the middle of the first cell between breakpoints (0 being one) or one beyond
  an unbounded cell. wolframscript does the same for `Abs`, but names other
  points for `Max[x, 0]`, `Min[x, 1]`, `UnitStep[x]` and `Ramp[x - 1]`, for
  `Abs[x^2 - 1]` (`1`, not `-1`) and with constraints
  (`Minimize[{Abs[x - 1] + Abs[x - 3], x >= 2}, x]` at `5/2`).
- `Minimize[Sin[x], x]` names `(-97*Pi)/2`; `Maximize[Sin[x] + Cos[x], x]` and
  `Maximize[Sin[x] Cos[x], x]` are answered through `ArcTan[1 - Sqrt[2]]`.
- Unbounded objectives in several variables give `Indeterminate` for every
  variable; wolframscript names a direction (`Minimize[x y, {x, y}]` with
  `{x -> -Infinity, y -> 27}`).
- `Maximize[{x^3 - x, -1 <= x <= 1}, x]` at `-(Sqrt[3]/3)` instead of
  `-(1/Sqrt[3])`.
- `NMinimize` and `FindMinimum` return the exact optimum where wolframscript's
  iterations stop short of it.

## Control systems, random processes and wavelets

- `CovarianceFunction[ARProcess[{1/2}, 1], 2]` is `7/12` and
  `CorrelationFunction[ARProcess[{1/2}, 1], 1]` is `7/8` in wolframscript,
  which contradicts its own symbolic formula (`1/3` and `1/2`, as in Woxi).
- `RiccatiSolve` and `LQRegulatorGains` (written with unreduced `Root`
  objects), `SystemsModelSeriesConnect` and `SystemsModelFeedbackConnect`
  stay unevaluated.
- `OutputResponse[TransferFunctionModel[1/(s + 1), s], Sin[t], t]` has its
  sign pulled out: `-1/2*(-1 + E^t*Cos[t] - E^t*Sin[t])/E^t`.
- `MarkovProcessProperties`: `"Reversible"`, `"InitialProbabilities"` (a
  `SparseArray`), `"ReachabilityProbability"`, limits with several closed
  classes, and the message `invmprop` with its two-dimensional matrix.
- `QueueingProcess` with infinitely many servers or a finite capacity;
  `StationaryDistribution` shown as `QueueingProcess[...][Infinity]`.
- `Probability[x[2] == 0, x \[Distributed] RandomWalkProcess[1/2]]`.
- `BusinessDayQ` stays unevaluated. (wolframscript calls Saturday,
  2024-03-02, a business day.)
- `SpectrogramArray` stays unevaluated; `TotalVariationFilter`,
  `FourierDCT`, `FourierDST` and the wavelet filter coefficients differ in
  the last digits or in the stopping point of the iteration.

## Radicals of numeric values

- A negative numeric value does not join a radical: `Sqrt[2] Sqrt[Cos[2]]`
  is `Sqrt[2*Cos[2]]` in wolframscript.
- `Solve[E^(x^2) == 4, x, Reals]` has `Sqrt[2*Log[2]]`, Woxi `Sqrt[Log[4]]`.

## Exponentials of a constant base and equations with irrational roots

- wolframscript's antiderivatives fold multiples of logarithms:
  `2^(1 + 3*x)/Log[8]`, `(-1 + Log[4])/Log[2]^2`,
  `(2^x*(2 + x^2*Log[2]^2 - x*Log[4]))/Log[2]^3`, where Woxi has `3*Log[2]`,
  `2*Log[2]`.
- `Integrate[1/(1 + E^x), x]` is `-2*ArcTanh[1 + 2*E^x]`;
  `Integrate[1/(1 + E^(k x)), x]` and `Integrate[1/(1 + a^x), x]` stay
  unevaluated.
- `Integrate[2^(-x) Sin[x], x]` and `Integrate[(2/3)^x x, x]` have the sign
  pulled out of the numerator.
- `Integrate[1/(x Log[2]), x]` is `Log[x]/Log[2]`, not `Log[x*Log[2]]/Log[2]`.
- `DSolve[y''[x] + Log[2]^2 y[x] == 0, y[x], x]` is
  `2^(I*x)*C[1] + C[2]/2^(I*x)`; an inexact coefficient leaves `1.*C[1]`.

## Exact matrices and lists of numeric constants

- `SingularValueDecomposition`, `PseudoInverse`, `Covariance[m]` and
  `Correlation[u, v]` stay unevaluated for exact irrational entries
  (`{{Pi, 0}, {0, 1}}`).
- `Interpolation[…, InterpolationOrder -> 1]` and `ListInterpolation` give
  machine numbers for exact irrational data; wolframscript gives
  `E + (-E + Pi)/2`.
- `BezierFunction[{{0, 0}, {1, Pi}}][1/2]` stays unevaluated.
- `SchurDecomposition` of an exact matrix reports `matsq` instead of
  `schurf`; `HermiteDecomposition[{{Pi, 1}, {0, 1}}]` lacks its `latm`
  message.
- Written differently: `Eigenvalues[{{1, Pi}, {-Pi, 1}}]`,
  `Eigenvalues[{{Cos[1], -Sin[1]}, {Sin[1], Cos[1]}}]`,
  `MatrixExp[{{1, 1}, {1, 0}}]`, `Insphere[{{0, 0}, {2, 0}, {0, 2}}]`,
  `Variance[{Pi, E, 1}]`, `Standardize[{Pi, E, 1}]`,
  `Rescale[{1, Pi, E}]`, `LeastSquares` with a constant on the right.
- `DSolve[y''[x] + 3 y[x] == Sin[x], y[x], x]` keeps
  `Cos[Sqrt[3]*x]^2 + Sin[Sqrt[3]*x]^2` in wolframscript, and initial
  conditions leave the exponents as `(-1/2 - Sqrt[5]/2)*x`.

## Remaining differences of the 2026-12-25 conformance run

Verified 2026-12-25. The unit tests concerned are skipped or compared to
within 1e-8 in `tests/wolframscript/verify_unit_tests.ts`.

### Plot and graphics internals

The pictures agree, their expressions do not:

- `RegionPlot` traces simple regions exactly as polygons in a
  `GraphicsComplex`; WL returns sampled polygons in a list.
- `ParametricPlot3D`, `SphericalPlot3D`, `RevolutionPlot3D`,
  `RegionPlot3D` and `Plot3D` differ in the place of the point list, in the
  number of sample points and in where boundary lines, mesh lines, vertex
  colors and `Directive`s sit. The `PlotRange` option of a `Plot3D` holds the
  sampled range (`{0., 3.14159…}`) in WL, the given one in Woxi.
- `VectorPlot3D` draws a tube with a separate head in WL, so counts of
  `Arrow` and their colors differ.
- `ListDensityPlot3D`, `ListSliceDensityPlot3D` and
  `ListSliceContourPlot3D` give `Raster3D` or polygons in one, a
  `GraphicsComplex` in the other.
- Empty `ListPointPlot3D[{}]` and `ListLinePlot3D[{}]` carry the full option
  list in WL. `SphericalPlot3D[1, 5, 6]` is a nest of `Show[$Failed, …]`.
- `ContourPlot` line counts, `Filling` with two colors, `AxesOrigin` of
  logarithmic plots, `AbsoluteOptions[…, PlotRange]` with a clipped range,
  `DiscretePlot` markers, `ListPointPlot3D` with `Filling`.
- `GraphPlot3D` draws undirected edges as `Tube`s and passes
  `UndirectedEdge[a, b]` to `EdgeRenderingFunction`; `GraphPlot` with
  `MultiedgeStyle -> False` has no `Line`.
- The bars of ``BarCharts`BarChart`` are 3% narrower on each side in WL, and
  its options repeat the defaults behind the given ones.

### Last digits

- `NSolve` and `FindMinimum` stop in other places. `N[Gamma[401/2]/Gamma[200.5]]`
  is `1.` in Woxi and `0.9999999999999755` in WL.
- The accuracy that arbitrary-precision numbers record
  (`(1.`20 + 1.`20 I)^2`, `Cos[0.5`20 Pi]`) differs in the 14th digit.
- `1/3.*^-310`, `10.^400`, `1.3^3000`, `2.5*^200^3`, `Exp[1000.]` and
  `3 2.^1024`: the last digits of results past the machine range.

### Equations under `Simplify`

- `x^2 + x - 1 == 0` is `x + x^2 == 1` in WL, `x*(1 + x) == 1` in Woxi.
- Inequalities keep their terms where they are: WL turns `x - 1 < y` into
  `x < 1 + y` and `2 x > 4` into `x > 2`.
- Equations inside `&&` and chains such as `2 x == 2 y == 2 z` stay as they
  are.

### Integrals, series and convolutions

- `Integrate[x E^x Erf[x], x]` stays unevaluated and definite integrals of
  `E^x Erf[x]` are written differently.
- `Series[q ExpIntegralEi[x], {x, Infinity, 2}]` is a `SeriesData` with the
  exponential split off in WL. `Series[Erfc[x]/x, {x, Infinity, 3}]` writes
  the exponential differently.
- `Sum[k PolyGamma[0, k], {k, 2, n}]` has a closed form in WL.
- `Convolve` of `UnitBox` with `Sign` or `Abs` stays unevaluated; that with
  `E^-x` has another form.
- `HypergeometricPFQ[{1}, {3/2, 2}, 1/4]` is written differently.

### Other

- Strings, patterns and `Pi` are sorted differently among the terms of a sum
  (`2 + Pi + "a" + Hold["a"] + …`).
- `UnitConvert` and sums of different angle units (`Quantity[1, "Radians"] +
  Quantity[1, "AngularDegrees"]`) are not done.
- `Hold[(-I)*x]`: an evaluated coefficient spliced into held code prints as
  a power or product of its parts in WL.
- `Compile` with a real and an integer branch returns the real
  (`25250.`) in WL.
- `BoundaryDiscretizeRegion` starts the second and later loops at another
  vertex and keeps some vertices inside the straight sides of a union (60
  instead of 40 for a 10×10 tiling).
- `FindArgMin` from a saddle, `NSum[Sin[0.3 n]/n, {n, 1, Infinity}]` to 12
  digits, `NSolve[x^(10^20 + 2) == 2, x, Reals]`: the methods end elsewhere.
- `MathieuC` and `MathieuS` lack the `0.*I` of a complex argument on the real
  axis, and near-integer characteristic exponents jump in WL.
- `ParametricNDSolve` with two functions answers with
  `ParametricFunction::argr` in the reference kernel.
- `Manipulate[…, Initialization :> …]` defines its functions only when it is
  displayed in WL.
- ``ToExpression[GraphicsBox[TagBox[RasterBox[…], BoxForm`ImageTag[…]]]]`` is
  a symbol in a kernel without a front end.
- `FindIndependentEdgeSet` picks another matching of the same size, and
  `BellY` of a 2×4 matrix differs.
- `FactorialPower[5, 2^63]` exhausts the memory of the reference kernel.
- `Speak` returns `Null` only where speech can be played.

## Mutated test snippets

Found by replacing one part of a test snippet by another value.

- `FindDivisions[{x1, x2}, n, k]` for a base `k` other than 10 picks finer
  steps than WL: `FindDivisions[{0, 7}, 5, 2]` has step 1 instead of 2, and
  `FindDivisions[{0, 10}, 10, 3]` step 1 instead of 3/2. WL also divides
  powers of the base by 2, 4 and 5 (6/5 in base 6, 16/5 in base 16).
- Messages about a wrong number of parameters of a distribution come once per
  internal use (`Skewness[UniformDistribution[{a, b}, {a, b}]]`), and WL
  repeats some about their values (`CDF[NormalDistribution[0, 0], x]`).
- `HazardFunction` of `HypergeometricDistribution` and higher central moments
  of `HypergeometricDistribution`, `TsallisQGaussianDistribution` and
  `GompertzMakehamDistribution` with symbolic parameters stay unevaluated.
- `ErlangC[c, a]` with a symbolic number of servers stays unevaluated.
- `Sign` and `Arg` of an `Around` stay unevaluated.
- `FindInstance` names other instances over the integers and none on a circle
  over the rationals (`x^2 + y^2 == 1 && x > 0 && y > 0`).
- Inverse Jacobi functions of real arguments outside their real range, such
  as `InverseJacobiNS[0.5, -1]`, are the conjugate value or a period away.
- `Variables[x Sin[1] + x Cos[1] + y]` is `{y, x}`: terms with a constant
  function value come after a plain symbol.
- Convergent geometric sums over square roots are not split:
  `Sum[2^(-n/2), {n, 0, Infinity}]` is `2 + Sqrt[2]` in WL and
  `Sum[E^(-n/2), {n, 0, Infinity}]` is `1 + (-1 + Sqrt[E])^(-1)`.
- `Sum::div` is missing for `Prime[n]`, `Tan[n]`, `1/Prime[n]` and
  `1/(n Log[n])`; `Sum[Sqrt[n + 1] - Sqrt[n], {n, 1, Infinity}]` is reported
  as divergent where WL gives -1. Sums to infinity with a factor `Boole[n < 3]`
  stay unevaluated.
- `Product[Sin[n], {n, 1, Infinity}]` and that of `Cos[n]` are 0 in WL.
- `FunctionExpand` of `Sin`, `Cos` and `Tan` of a multiple of `ArcTan[x]`
  stays unevaluated.
- `Integrate` of a power of `x` times `Sec`, `Csc`, … of `a x + b` stays
  unevaluated, and `x^2 Csc[2 x]` keeps a common factor of 2.
- `PseudoInverse` of a symbolic matrix that is neither a row nor a column
  stays unevaluated.
- `Decompose[x^2 + y]` with other symbols in the coefficients stays
  unevaluated.
- `D[UnitTriangle[x], x]` stays a `Derivative`.
- `SetPrecision[1.5, -2]` is a number without precision in WL.
- `Floor[z, z]` of an inexact complex `z` falls one step short in WL
  (`4.2 + 1.2 I` for `1.5 + 2.7 I`).
- A pure function with an invalid parameter (`Function[{x, 7}, x + y][1, 2]`)
  is still applied.
- Contradictions between `Element` and an order (`Element[x, Integers] &&
  1 < x < 2`) are not reported.
- `Reduce` of `a x y == b` and of `y/(x - 1) == 8` for `y` leaves out the
  conditions on the other symbols.
- `Sum[n a^n, {n, 1/2, Infinity}]` stays unevaluated, and
  `Sum[x^(2 n), {n, 1/2, Infinity}]` is written `x/(1 - x^2)`.
- `Integrate[E^(a x^3), {x, 0, 1}]` stays unevaluated.
- `Apart[1/((x - Sqrt[2]) (x + Sqrt[2]))]` is not split over the radicals.
- `Series[f, x -> x0]` cuts off right after a leading term left by a
  cancellation (`Sinh[x] - x`, `Cot[x] - 1/x`) where WL names the next one.
- `Product[E^(-1/n), {n, 1, Infinity}]` is 0 in WL.
- An unknown attribute in `Function[x, x, foo]` is not reported.
- `FourierTransform[E^(-t^2), t, 2]` at a number stays unevaluated in WL.
- `Between[x, CenteredInterval[c, r]]` of a symbol `x` stays unevaluated; WL
  compares with the ends of the interval, rounded outward to dyadic numbers.
- `Series` at a branch point ignores assumptions: `Series[Log[x], {x, 0, 3},
  Assumptions -> x < 0]` reports `Power::infy`, and `Series[ExpIntegralEi[x],
  {x, 0, 3}]` lacks the term `-I Pi Floor[(Pi + Arg[x])/(2 Pi)]`.
- `Solve[Abs[x + 1]^3 == 8, x]` stays unevaluated,
  `Solve[Abs[x]^3 == 4, x, Reals]` gives radicals instead of `Root` objects,
  and `Solve[Sin[x] > 0, x, Reals]` reports `Solve::naqs`.
- `SmithDecomposition[{{1, 1/2}, {2, 3}}]` differs in the signs of the
  transformation matrices.
- `Mean[UniformSumDistribution[3, {{1, 2}, {3, 4}}]]` and
  `Integrate[Tan[x], {x, 0, 1}, Tan[x]]` do not report their arguments.
- `Quantile[SinghMaddalaDistribution[q, a, b], p]` of a symbolic `p` stays
  unevaluated.
- `Simplify[-1/2 + 1/(2 x)]` is `(-1 + x^(-1))/2` in WL, and
  `FullSimplify[(-2 - 4 x)/(1 + 5 x)]` is `-((2 + 4 x)/(1 + 5 x))`.
- `Together[x/b^2 + x^2/b]` is `(x*(1 + b*x))/b^2` where WL keeps
  `x + b*x^2`.
- `E^(I Pi + I Log[2])` is `-2^I`; WL keeps the exponential.
- `DiscreteRatio[n^2, n + 1]` is 1 in WL.
- `Expand` of sums of lists of unequal length repeats `Thread::tdlen` a
  different number of times.
- The third and fourth moments of `SinghMaddalaDistribution` stay unevaluated.
- `Simplify[1/x > 0]` is `x > 0` and `Simplify[1/x - 1 > 0]` is `x > x^2` in
  WL. A conjunction of bounds is not joined to one chain
  (`-7 < x < 1`), and the branches of a `Piecewise` keep their order.
- `Simplify[2 Sqrt[2] - 4 Sqrt[3]]` takes out the 2 in WL, but
  `FullSimplify[4 Sqrt[2] - 8 Sqrt[30]]` does not take out the 4.
- `Abs[2^x a]` is `2^Re[x] Abs[a]` in WL.
- `Roots[x^2 - 3 x + 2 == 0, x, 3]` lists the roots in the reverse order after
  the complaint about its third argument.
- `CharacterName[c, "UnicodeName"]`, `"TeXName"` and `"HTMLName"` stay
  unevaluated.
- `Nearest[{1, x, 3}, 2]` ignores the symbol instead of reporting
  `Nearest::neard`.
- An option given twice is not accepted by `Det` (`Modulus -> 47,
  Modulus -> 47`).
- `Solve[1/x == 16., x]` does not report `Solve::ratnz`.
- Missing messages: `Tabular::ndata` and `Tabular::rlist`,
  `FunctionMonotonicity::bcond`, `FunctionSign::bcond`,
  `FunctionMeromorphic::nonopt`, `TopologicalSort::optrs`,
  `CycleIndexPolynomial::permlist`, `CompleteGraph::ilsmp`,
  `Cycles::intpoint`, and `CellularAutomaton::offts` for a list of steps.
- `StringSplit["a1b2", {"1", Sqrt[2]}]` accepts the invalid pattern.
- `AsymptoticLess[Sin[x], 1, a -> Infinity]` is `Sin[x] == 0` in WL.
- `BooleanConvert`, `BooleanMinterms` and `BooleanMinimize` choose another of
  the minimal forms for some functions of four or more variables
  (`BooleanConvert[BooleanFunction[51569, 4][a, b, c, d]]`).
- `SatisfiabilityInstances[If[a, b, c], {a, b, c}]` finds another instance.
- `Divisible[6, 2, 2]` is `True` and `Divisible[7, 2, 1]` is `False` in WL,
  which accepts more than two arguments.
- `GegenbauerC[1/2, 2, x]` and other half-integer degrees stay unevaluated.
- `FindFit` and `NonlinearModelFit` with symbolic data stay unevaluated where
  WL solves for the parameters; the property argument of `FindFit` is ignored.
- `RomanNumeral[5000]` stays unevaluated.
- `Integrate[Sin[x^3], x]`, `Integrate[x LogIntegral[x], x]` and
  `ContinuedFractionK[k, {k, a}]` stay unevaluated.
- `FourierCoefficient[t^4, t, n]` stays unevaluated for degrees above 3
  unless `n` is 0.
- `Sum[n, {n, Infinity, 3}]` is `-Infinity` and stays unevaluated in WL, as
  does `Sum[n, {n, Sqrt[-2], 4}]`.
- `ExpandAll` does not report unknown options.
- `Integrate[Log[2 x + 1]^2, x]` and `Integrate[ArcTan[2 x + 1], x]` are
  grouped differently.
- `Exp[1.*^10]` and other results past about `10^(6 10^8)` are `Infinity` or
  `Overflow[]`; WL has arbitrary-precision numbers up to `$MaxNumber`.
- A negative string term does not sort by its string (`"e" - "c"` is
  `-"c" + "e"` in WL).
- `ContinuedFractionK[n, {n, 1, Infinity}]` and other infinite continued
  fractions with polynomial terms, and symbolic lengths, stay unevaluated.
- `MittagLefflerE` of negative orders, of order `3/2` and with three
  arguments has no closed forms.
- `Reduce[E^x <= c, x]` and `Reduce[Abs[x]^3 <= 2, x]` treat `x` as real.
- `Series[Sign[x + 1], {x, 0, 2}]` differentiates `Sign`.
- `GaussianMatrix[{3, 0.7}, {3, 3, 1}]` (derivatives of higher rank) stays
  unevaluated.
- `Sum[KroneckerDelta[n - m], {n, 0, Infinity}]` is `UnitStep[m]` in WL.
- `Solve[x^2 == 2, Modulus -> 7]` needs its variables named.
- `Reduce[x^3 + x == y && y > 0, x]` gives the radicals instead of `Root`
  objects of the real and imaginary parts, and `Reduce[x^6 + x^3 == y, x]`
  stays unevaluated.
- `Reduce[x^4 - y^2 == 0, x]` has roots of `y^2` instead of `Sqrt[y]`, and
  `Reduce[E^b > 12, b]` treats `b` as real.
- `Solve[E^b == 12 a, b, Reals]` does not state the condition `a > 0`.
- `Series[EllipticE[m], {m, 1, 1}]` (logarithmic terms) stays unevaluated.
- `Integrate[x^2 Cot[2 x], x]` keeps its factors apart, and
  `Integrate[x^3 Tanh[2 x + 1], x]` stays unevaluated.
- `Sum[1/2^k, {k, 1, Infinity}, {k, 1, Infinity}]` (an index given twice) is 1
  in WL and diverges here.
- `FourierCosTransform[Exp[-t^3], t, w]` stays unevaluated.
- `AdjacencyMatrix` of a graph with loops gives a list, not a `SparseArray`.
- `NIntegrate` complains once about symbolic limits or integrands, WL three
  times.
- Messages about numbers as arguments (`Clip::rtwo`) are laid out in one line.

Found with seed 10:

- Calls that WL leaves unevaluated because an option does not fit, such as
  `Graph[{1->2,2->3},EdgeWeight->{1}]`, still make a graph in Woxi.
- `Series[Sec[x+1],{x,0,3}]` (and `Csc`, `Tan`, `Sech`): WL factors the
  coefficients, `Sec[1]*(1/2+Tan[1]^2)`.
- `Integrate[Exp[-x^3],{x,-Infinity,Infinity}]` lacks `Integrate::idiv`.
- `Minimize[x^2,z,Integers]` is `{x^2,{z->-24}}` in WL.
- `Roots` of a disjunction with a part that is no polynomial prints
  `Roots::neq` twice.
- `FactorSquareFreeList` with inexact or fractional powers, and
  `MittagLefflerE` of orders above 2.
- `Simplify` under assumptions that are `False`, and `Simplify[Sqrt[1/x],x>0]`.
- Not verified against `wolframscript`: `DistributionParameterAssumptions`
  writes each real or integer parameter in its own `Element` and spells
  bounds as separate comparisons (`HyperbolicDistribution[a, b, d, m]` gives
  `a > 0 && Element[b, Reals] && -a < b < a && …`). Wolfram may group them
  (`Element[n | k | t, Integers]`, `Abs[b] < a`); the recorded
  `TriangularDistribution` output keeps them apart.
- `Fourier` of a list whose length is not a power of two can differ from
  wolframscript's FFTW result in the last bit: `Fourier[{1,2,3,4,5},{2}]` is
  `{-1.1180339887498951 - 1.5388417685876266*I}`, wolframscript
  `{-1.118033988749895 - 1.5388417685876266*I}`. FFTW is not correctly
  rounded either (the exact imaginary part rounds to `-1.5388417685876268`),
  so no general algorithm matches it bit for bit.
- `InverseFourier[{1.,2.,3.},{2}]` is an element of the forward transform in
  WL.

Found with seeds 1101 and 1102:

- `TrigReduce[(1 - y)/(1 + x - 2 x^2)]` is `(-1 + y)/(-1 - x + 2 x^2)` in WL,
  and `TrigReduce[1/(1 - x^2)]` keeps its form.
- Text of sums, products and powers of `VectorLess[{x, y}]` and its relatives
  lacks the parentheses around the comparison, and an invalid cone lacks
  `::pconef`.
- `CDF[MarchenkoPasturDistribution[l], x]` with a symbolic `l` stays
  unevaluated.
- `SurvivalFunction` of `ArcSinDistribution`, `HypergeometricDistribution`,
  `EmpiricalDistribution`, `BatesDistribution`, `UniformSumDistribution` and
  `BetaBinomialDistribution` in WL's form; that of `ZipfDistribution` uses
  `x` instead of `Floor[x]`.
- `DSolve` lacks `::bvnul` for branches without a solution.
- `DigitBlock` with an invalid value lacks `NumberForm::dblk`, and
  `PaddedForm[x, 7, y]` lacks `::argct`.
- `Volume[Pyramid[…]]` with a base whose vertices cross.
- `Resultant[x, 1/x, x]` is `ComplexInfinity` and `Resultant[x, 1/(x+1), x]`
  is `1` in WL.
- `LaguerreL[-1/2, 2, 1/4]` in terms of `BesselI`; the series of `x!!`.
- `FunctionRange` with a variable of the function in the place of the value.
- `Abs[a, a]` and `Sqrt[2, 2]` print their `::argx` twice in WL.
- `GatherBy[g][3]` lacks `::outlen`.
- `DirichletConvolve[f[n], g[n], 4, n]`.
- An assignment to a missing part such as `w[[3]] += 5` prints `Part::partw`
  once in WL.
- `ToBoxes[TraditionalForm[NumberForm[7, x]]]` prints `NumberForm::iprf` once
  in WL.
- `NumberForm[12345.678, Infinity]` shows all digits in WL.

Found with seed 1103:

- Radicals of general cubics and quartics (`Roots`, `ToRadicals`,
  `Solve[…, Cubics -> True]`) in WL's form, and `Simplify` of sums of `Root`
  objects.
- Series at `-Infinity` of functions such as `Log[-x]`, `Log[x^2 + 1]` and
  `Sqrt[x^2 + 1]`.
- `DifferenceDelta` with a symbolic step of polynomials, of `x 2^x` and of
  `1/x!`.
- `Apart[1/(x + 0.5)]` and `Apart[1/(x + Sqrt[2]/2)]` keep the factor in WL.
- `Sum[0^n, {n, 0, Infinity}]` and `Sum[0^n/n, {n, 1, Infinity}]`.
- `Decompose` with symbolic coefficients of an inner polynomial that is no
  power.
- `Reduce` over the integers with a parameter, an inequality or two
  different transcendental numbers as coefficients, such as
  `Sqrt[2] x == a`, and `Solve` of an underdetermined system or an equation
  with a symbolic coefficient modulo a prime.
- `Element[2 x, PositiveReals]` is `Element[x, Reals] && 2 x > 0` in WL.
- `ToString` of held `~~`, `<>` and `>>`, and of a vector comparison.
- `Circumsphere` of points with complex coordinates lacks `::spec`.
- `Quantile[ExponentialPowerDistribution[…], q]` with a symbolic `q` and
  `InverseCDF[BetaDistribution[2, 3], 1/2]` stay unevaluated.
- `Groupings` with functions of one argument in WL's order.
- `a =. b` and `a /. x =.` do not parse, `Hold[2 I y/3]` and
  `Hold[(2 I) y]` in text, and `E^(x^2/3)` in text raises the exponent of the
  exponent.
- `Set::altno`, and `<>` and associations in the text of `Set::write`.
- `Reduce[Abs[x + I] < 1, x]` is wrongly `False`, `Reduce[Re[x + I] < 1, x]`
  stays unevaluated, and `x^I > 1` reports `Power::indet`.
- `NSum` with few `NSumTerms` (`::emcon`), `NSum::itfn` for a number as the
  iterator, and the last digits of `NIntegrate` with `MaxRecursion`.
- `PolyhedronData` lacks the canonical pyramids, dipyramids and wedges, and
  the data of many listed properties.
- `DSolve::dsmsm`, `NDSolve::ndnco`, `FindMaximum::srect`,
  `DayRange::date` and `DayCount::date` for a fractional month, and
  `VertexList::graph` for a graph with `Labeled` edges between two labels.
- `FiniteGroupData[]`, its classes and the groups of an order.

Found with seeds 1104 and 1105:

- `Simplify` of `1/(4 x + 4 y)^2`, `1 + 1/(4 x + 4 y)`,
  `1 + x/((x + 1) (x + 3))`, `y (x^2 - 3 x + 2)` and `3/(4 x (1 + x))`.
- The order of definitions for `x_Plus` against `a_ + b_.`, and for `x_g?h`
  against `g[1]?h`.
- `Hold[a - 2 c] === Hold[a + -2 c]` is `False` in WL.
- `Limit` at infinity of `1/(2 + Tan[x])`, `ArcTan[Tan[x]]`,
  `Sin[x] Cos[x^2]`, `Tan[a x]` and `Tan[x] Sin[x^2]/x`.
- `Apart` with machine numbers normalizes the denominators in WL.
- `Minimize` and `Maximize` of a quadratic or linear polynomial whose leading
  coefficient has an unknown sign are `Piecewise` in WL, and
  `Minimize[x^4 + a, x]` is `{a, {x -> 0}}`. `Maximize[a + x^2, x]` stays
  unevaluated.
- `SolveAlways[Sin[a] x == 0, x]` is `{{Sin[a] -> 0}}` in WL.
- `InverseZTransform[E^(1/z^2), z, n]`, and
  `FourierSinTransform[1/(t^2 - 1), t, w]`.
- `CDF[BetaNegativeBinomialDistribution[a, b, n], k]` with symbols.
- `GroebnerBasis` of polynomials in `Tan[x]`, `FactorSquareFree` with machine
  numbers or irrational exponents, and `Round[0.5, 2.6 + 3.4 I]`.
- `HarmonicNumber[3, -Infinity]` is `Indeterminate` in WL.
- `SquareFreeQ[x^3 - x, x^3 - x]`, `PolynomialMod[1/x + 5, 3]`.
- `FindRoot::nlnum1`, `ShortestCurveDistance::realnl`, `Lookup::luarg`,
  `DiscreteWaveletTransform::maxl`, `CellularAutomaton::offtg` and
  `MaxDetect::invh`.
- The block order of `JordanReduce`.

Found with seed 1106:

- `Trace` leaves out the steps inside of `Table`, `Module` and other scoping
  constructs, and those of numbers like `1/2` and `2 + 3 I`.
- `FindInstance` picks other solutions of systems and of equations with
  `Abs`; an equation like `Tan[x] == 1` or `E^x == 3` gives a parametric
  solution instead of a number.
- `Integrate` of a rational function over the square of a linear polynomial
  is written with other constants and denominators;
  `ArcCos[x]/x^2`, `Cos[x^2.5]/x` and `Log[Cos[x]]` over an interval.
- `Sum[(1/2)^k/k, {k, 2, Infinity}]` and similar logarithmic series are not
  brought over a common denominator, and `2 Log[2]` is `Log[4]` in WL.
- `AsymptoticLess` and its relatives with symbolic exponents or bounded
  oscillations such as `Sin[x]` against 2.
- `FunctionContinuous` with steps of parameters (`Floor[y]`, conditional in
  WL), products like `Sin[Pi x] Floor[x]`, `UnitStep[x^2]`, `Boole`,
  `BesselJ` and conditions other than `x > 0`.
- `Exponent` of `x^x`, `1/(1 + x)` and `(1 + x)^a`.
- `PolyGamma` of fractional order, `GroebnerBasis` with complex coefficients,
  `SmithWatermanSimilarity` and `NeedlemanWunschSimilarity` with a negative
  `GapPenalty`.
- `PolygonAngle` of self-intersecting polygons.
- `SurvivalFunction[StudentTDistribution[3], x]` in closed form, and
  `PDF[NoncentralChiSquareDistribution[3, 2], 4]`.
- `NSolve` drops the multiplicity of the solutions of a system.
- `-Sequence[1, 2]` is `Times[-1, 1, 2]` in WL.
- `Normal` of an invalid `SparseArray` still expands it, and
  `(a*b*c)[[{2}]]` keeps the head `Times`.
- `BesselJZero[-2, x]` with a symbolic index stays as it is in WL.
- Messages: `TakeList::seqs`, `Volume::reg`,
  `EdgeList::graph` of an invalid graph, `MovingMap::wsizen`,
  `CrossingDetect::arg1`, and `Reduce::bdomv` before
  `Reduce::disj`.

Found with seed 1107:

- `Together[E^(-2 - y) + 1]` takes out `E^(-2 - y)` in WL.
- `Exp[1.*^11]` is a big number in WL, and `Infinity` in Woxi.
- `Partition[{a, b, c, d}, 0, 1, {1, -1}]` gives empty blocks.
- `Arg[ZetaZero[1]]` stays unevaluated in WL.
- `Ceiling` with a complex step is off by one unit in the last place.
- `Sum[0^n/n, {n, 1, Infinity}]` stays unevaluated with `Power::indet`.
- `FunctionExpand[FactorialPower[x, 3, h]]` is written over powers of `h`.
- `RotationMatrix[Pi/5]` and `EulerMatrix` with other nested radicals.
- `Delete::pkspec` and `Delete::psl` for positions that are no integers.

Found with seed 1108:

- `Minimize` and `Maximize` of unbounded functions with quadratic variables
  give a witness (`{x -> -12/5, y -> -Infinity}`), and not `Indeterminate`.
- `PowerMod[3, 1/4, 11]` is 7 in WL, and `PowerMod[3, 1/4, 11]` in Woxi.
- `FrobeniusReduce` of matrices with symbolic or irrational entries.
- `SubresultantPolynomials` with fractional coefficients modulo a prime.
- `CenteredInterval` prints its internal mantissas and exponents.
- `HazardFunction[UniformSumDistribution[3], x]` stays unevaluated.
- `ConfirmBy` with one argument gives a `Failure`.
- `FindDistributionParameters` with functions of parameters (`Log[z]`, `s^2`)
  does not solve for the parameter.
- `FunctionDomain[Sqrt[a - x^2], x]` includes the condition `a >= 0`.
- `AsymptoticLess[x^a, x^9, x -> Infinity]` with a symbolic exponent.
- `NSolve` and `Reduce` report `bdomv` before `ivar`.
- `RSolve::dvnoarg`, `DSolve::deqx`, `FactorList::bmod`, `Tabular::ndata` and
  `AdjacencyGraph::matsq`.
- `k = 2.5; k[1][2] := 2` is refused with `SetDelayed::write`.
- `Collect[series, x]` keeps a series in another variable.
- `ProductLog[-1., 2]` stays unevaluated.

Found with seed 1109:

- `Pi`, `E` and `I` as iterators (`Table[Pi, {Pi, 1, 3}]` is `{1, 2, 3}`).
- `FactorList` gives a factor with an irrational constant term the sign that
  makes the constant positive: `FactorList[x^3 - Sqrt[2]]` is
  `{{-1, 1}, {Sqrt[2] - x^3, 1}}`.
- `Product[(k - 3)/k, {k, 1, n}]` is `Pochhammer[-2, n]/Gamma[1 + n]`.
- `CorrelationFunction` and `CovarianceFunction` of data with symbolic or
  irrational values.
- `Simplify[a/(b (1 + Sqrt[2]))]` is `((-1 + Sqrt[2])*a)/b`.
- `Solve::ifun` is also reported for products with exponentials and for
  equations of norms, and `Solve[Exp[x] == 3 n + 9, x]` shows
  `Log[3*(3 + n)]`.
- `Roots[x, x == 1]` reports `ivar` before `eqn`.
- `Curl[{-2, 2.5}, {r, t}, "Polar"]` is `0. + 2.5/r`.
- `MapAt` names the last of the positions that do not exist.
- `Series[f, x -> x0]` of `Sqrt[x^2]` has the order 7, and `Series[Abs[x],
  x -> 0]` is `Abs[x]`.
- `Integrate[Piecewise[…], x]` with conditions on other variables writes
  disjoint conditions, and stays for a malformed `Piecewise`.
- `FindShortestTour` breaks ties differently (`{1, 5, 2, 4}`).
- `BooleanConvert[z && a, "IF"]` takes the variables in order of appearance.
- `Minimize::objc` and `Minimize::consc` for nonreal constants.
- `RecurrenceTable` with too few initial conditions stays, and
  `RecurrenceTable::piarg`.
- `Table::iterb` is reported twice when the bounds changed by evaluation.
- `FindRoot::streg` for a starting point outside of the region.
- `Insphere` of triangles with irrational sides writes other radicals.
- `EmpiricalDistribution[{1, a} -> {1, 3}]` with symbolic or negative weights.
- `PadeApproximant` of circular functions around a symbolic point, such as
  `PadeApproximant[Sin[x], {x, a, {1, 2}}]`: equal, but the coefficients keep
  `Cos[a]` and `Sin[a]` where wolframscript divides through to `Tan[a]`.
- `FunctionContinuous[{Floor[x], 0 < x < 1}, x]` is `True`.
- `Dimensions[PermutationCycles[{1}, h]]`, `Nearest[{a, 1}]`,
  `DSolveValue[eq, y[x, 4], x]`.
- `Compile[{x}, Do[If[i > x, Return[i]], {i, 5}]][3.]` is the integer 4.

Found with seed 1110:

- `DiscreteAsymptotic[Pochhammer[n, n], n -> Infinity]`.
- `Integrate` places contents and signs differently for denominators such as
  `x (x^2 - 2/3)`, and writes partial fractions over a common denominator
  (`Integrate[x/((x^3 + 1) (x^2 - 12)), x]`).
- `Integrate[Sec[x] Sin[Sin[x]], x]` stays, and
  `Integrate[Sec[x] Log[Sin[x]], x]` uses `PolyLog[2, 1 - Sin[x]]`.
- `Together[…, Extension -> Automatic]` with several variables.
- `SubresultantPolynomials` with fractional powers.
- `Factor[2. x^a + 2. x]` is `2.*(1.*x + 1.*x^a)`.
- `PowerExpand` of the CDF of `BernoulliDistribution` rearranges the
  `Piecewise`.
- `NSum::istep` and `NSum::nsnum` for nested sums.
- `NIntegrate::ilim` returns the integrand as written (`1/x`).
- `Blend` between exact colors gives reals at the inner positions.
- `TrigFactor` of sums of two numeric sines, of `Sinh` and `Cosh` with
  numbers, and `TrigFactor[Sin[1] + Cos[y]]`.
- `Reduce[x^10 == 4]` lists the roots in another order.
- `Range::range` is reported again when a part of the call is taken.
- `ConnectedGraphQ` and `VertexList` accept graphs with invalid vertices.
- `Mean` of `TruncatedDistribution` and `CensoredDistribution` with symbolic
  bounds.
- `TimeSeries::numdate`, `TimeSeries::tsconv` and `EventSeries::numdate`.
- An unknown name of a character encoding is reported as `Get::noopen`.
- `Volume::reg` for typeset wrappers such as `Mouseover` and `Button`.
- `Simplify` multiplies out `-2 (a - b)`, `(1 - x) y` and
  `-2 (-1 + 2 x) y` (`-2*a + 2*b`, `y - x*y`, `(2 - 4*x)*y`).
- `FourierSeries[t^3 + t, t, 2]` writes the coefficient at `-2` as
  `I/4*(1 - 2*Pi^2)`.
- `AppendTo[a[[2/3]], 9]` sets the part of the part.
- `Insert` into an association at a list of keys.
- `Limit[{f[x], g[x]}, x -> 0]` stays as one `Limit`.
- `SeriesCoefficient[(1 + x)^Pi, {x, 4, n}]` and `JordanReduce` with roots.
- `Integrate[Log[Sin[x]], {x, 2, Pi}]`.

Found with seed 1111:

- `Reduce` over the integers with parameters: equations such as
  `x^2 == 2 a`, `2 x == a b`, `a x == b` and `x == a^2 + a` stay, and strict
  inequalities and `!=` are not parametrized.
- `FourierCoefficient` of waves with frequencies that are no integers
  (`Cos[a x]`, `E^x`), of `Abs[x]`, and of `x + Cos[x]`.
- `FourierCosCoefficient[Cos[x]^2, x, n]` is 0.
- `NumberFieldDiscriminant` where the powers of the generator are no integral
  basis (`5^(1/4)`).
- `N[EllipticK[3], 20]` and `N[EllipticE[3], 20]` have machine precision.
- `Quantile` of `TruncatedDistribution` and `CensoredDistribution` at a
  symbolic probability.
- `HazardFunction` of `TsallisQGaussianDistribution` and of
  `StudentTDistribution` with a number of degrees of freedom.
- `Default::notfound`.
- `MaxLimit` and `MinLimit` of `2/Abs[Sin[x]]` at infinity.
- `ComplexExpand[Abs[x + I y]^3]` splits the power.

Found with seed 1112:

- `Reduce` of linear systems with parameters: `{x y == a, x z == b}` for
  `{y, z}` misses the branches for `a == 0`, and
  `{a x + b y == 1, x - y == 2}` misses `a + b != 0`.
- `Solve[{x^2 == a, x > 0}, x, Reals]` lists both roots without a condition,
  and `Solve[x^3 == Pi && x > 0, x]` isn't a `Root` object.
- `Quantile`, `Median`, `InterquartileRange` and `InverseSurvivalFunction`
  of `BetaDistribution` and `PERTDistribution` with numbers are `Root`
  objects.
- `SurvivalFunction` and `HazardFunction` of `BetaBinomialDistribution`,
  `HypergeometricDistribution` and `StudentTDistribution` with numbers, and
  the moments of `BenfordDistribution`, `RiceDistribution` and
  `UniformSumDistribution` with numbers.
- `CoxianDistribution`, `HypoexponentialDistribution` and
  `HyperexponentialDistribution` with equal rates or three and more stages.
- `CDF[SkewNormalDistribution[0, 1, 1], x]` is written with `Erfc` alone.
- `Integrate[x^9 Exp[-x^4], x]` is one fraction, and
  `Integrate[x Exp[-x^4], {x, 0, 1}]` is written with `Erfc`.
- `FindSequenceFunction` factors some sums only (`(n + 3 n^2)/2` stays).

Found with seed 1113:

- `Reduce` puts the last variable first in alternatives of conjunctions:
  `(x == 2 && y == 1) || (x == 1 && y == 2)` for `{x, y}` is
  `(y == 1 && x == 2) || (y == 2 && x == 1)`.
- `HornerForm[x^2.5]` keeps a unit coefficient, `1.*x^2.5`.
- `Derivative[1, 0][ArcCos][2 x, y]` ignores the surplus argument.
- `Integrate[ArcSec[2 x], x]` and the like with a numeric factor stay
  unevaluated.
- `Series[Exp[x], {x, 0, 3}] + Series[Sin[x], {x, 0, 3, 2}]` expands the
  invalid series instead of leaving it.
- `Factor[x^2/3 + 1, Modulus -> 5]` with fractions stays unevaluated.
- `Im[Abs[x] Im[y]]` stays unevaluated in Wolfram; Woxi gives 0.
- `TransitiveClosureGraph` names the graph instead of the edge list in its
  messages about options.
- `Sinh`, `Cosh` and `Sin` of `N[19, 0]` have no accurate digit and show
  as `0``0` in Wolfram.

Found with seed 1114:

- `Factor` over the Gaussian integers: `x^2 + 2 I x - 1` is `(I + x)^2` and
  `Apart[1/(I x^2 + I)]` splits at `I` and `-I`.
- `Product[(2 k)!, {k, 1, n}]`, `Product[Gamma[k + 1/2], {k, 1, n}]` and
  `Product[Binomial[2 k, k], {k, 1, n}]` in terms of `Glaisher`.
- `Solve` lists repeated roots of systems modulo a prime.
- `Around` of distributions with symbolic parameters.
- `Exp[DirectedInfinity[I]]` reports `Infinity::indet`.
- `HazardFunction` of `MultinomialDistribution` and
  `NegativeMultinomialDistribution`.
- `Simplify[2^(2 x + 2)]` is `4^(1 + x)` and `Simplify[Abs[2 x + 2]]` is
  `2*Abs[1 + x]`.
- `ApartSquareFree` with a modulus.
- `Format` as a head inside other expressions: `Length[Format[f[x, y]]]` is 1.
- `DivideSides` by an inequality reports `DivideSides::ineq`.
- `2*Sign[12 - 4 I]` is `(3 - I)*Sqrt[2/5]`.
- `PolynomialExtendedGCD` leaves the coefficients unreduced.
- `N[TransformationFunction[...], 20]` keeps the function.

Found with seed 1115:

- `Simplify` clears fractions inside a quotient with a numerator or with more
  terms: `y/(x + 1/x)` is `(x*y)/(1 + x^2)`.
- `FullSimplify[1. + 3. x + 2. x^2]` is in Horner form, and
  `FullSimplify[(n + 9)!/n!]` keeps the factorials.
- `Orthogonalize` and `Normalize` with symbols write the norm with `Abs`.
- `Inverse[{{1, a}, {3, 4}}]` has `-4 + 3*a` in its denominators, and
  `Together[(Sqrt[26] - Sqrt[28]) Sqrt[63]]` a minus sign in front.
- Elements of a product of sparse arrays are stored in the order they are
  computed in, and parts out of range name the sparse array.
- `s matrix` with a `SparseArray` `s` of other dimensions reports
  `Thread::tdlen`.
- `TrigReduce` of sums with `Tan`, `Cot`, `Sec` or `Csc` puts the powers of
  the reciprocal function into every term.
- `Limit` with a complex value rationalizes the denominator:
  `Limit[1/(1 + Sqrt[x]), x -> -3]` is `(1 - I*Sqrt[3])/4`.
- `Integrate[Abs[x], {x, -6, Infinity}]` is `Infinity`, and
  `Integrate[x Sin[x^5], x]` and the like are written with `Gamma`.
- `CDF` of `TsallisQGaussianDistribution` beyond `q = 1`.
- `Solve[x^2.5 == 1, x]` reports `Solve::ifun`, and
  `Solve[Sqrt[2] 6^x == 3, x]` gives the real solution alone.
- `Reduce[0 < x < 5, y, x]` eliminates `x`.
- `VectorLess` with the cone `"NonNegativeCone"` compares elements.
- `E^a 6^a 2^b` is `2^(a + b)*(3*E)^a`: bases with `E` share their numbers.
- `Series[Sqrt[2] 6^x, {x, 0, 2}]` combines the logarithms.
- `FourierCoefficient` and `FourierSeries` are linear in what they leave
  unevaluated.
- `Likelihood` with symbolic data is a single `Piecewise`.

Found with seed 1116:

- Constants iterate: `Table[Pi, {Pi, 0, 3}]` is `{0, 1, 2, 3}`, and likewise
  with `E`, `I` and `Degree` and in `Do`, `Sum` and `Product`.
- Neither of `f[{a, ___}]` and `f[{_, _}]` is more specific, so the order of
  the definitions decides.
- `Integrate[x^3 AiryAi[x], x]` and `Integrate[x AiryAiPrime[x], x]` are
  written with `HypergeometricPFQ`.
- `Integrate[x/(x^6 + 2), x]` is written with radicals instead of `RootSum`,
  and `Integrate[x/(x^8 - 1), x]` with `ArcTan[x^(-2)]`.
- `Integrate[ArcTan[2, x], x]` is `x*ArcTan[x/2] - Log[4 + x^2]`.
- `SurvivalFunction` and `HazardFunction` of `ProductDistribution` with
  components of limited support, and of `DirichletDistribution`.
- `Solve[(1 + y)^(3/2) == c, y]` lists three solutions, and
  `Solve[y^(3/2) == -8, y]` gives `-2 + (2*I)*Sqrt[3]`.
- `Solve` reports `Solve::nsmet` for every equation it leaves, such as
  `Sin[x] + x == Exp[x]`, and `Solve::ratnz` for inexact systems over the
  integers.
- `Simplify[1/a == 1/b]` is `b^(-1) == a^(-1)`, `Simplify[1/a + 1/b == c]` is
  `c == a^(-1) + b^(-1)` and `Simplify[1/a < -1/b]` is `a*b*(a + b) < 0`.
- Rows and columns of `BlockDiagonalMatrix` are sparse arrays.
- `CoefficientRules[x^2 + y, {x, y^2}]` keeps the exponents of `y^2`.
- `AsymptoticLess[x^a, 1/x, x -> Infinity]` is
  `ConditionalExpression[False, a > -1]`.
- `Product[k/2, {k, 1, n, k}]` is written with `Gamma` and `Sinh`.
- `FactorSquareFree` of polynomials with machine numbers takes out the
  leading coefficient.
- `DSolve[{y'[m] == y[x], y[0] == 7}, y[x], x]` reports `DSolve::litarg`.
- `FullSimplify[Gamma[x + 1] == x Gamma[x]]` is `True`, and equations keep
  their terms positive on both sides: `FullSimplify[1/a - 1/b == c]` is
  `b^(-1) + c == a^(-1)`.

Found with seed 1117:

- `LinearSolve[m]` and `LinearSolve[m, {}]` give a `LinearSolveFunction`.
- `Thread::tdlen` for a sparse array and a list of other length is reported
  once, and a sum of two sparse arrays of different dimensions is computed
  instead of reported.
- `GraphEmbedding` with `"CircularEmbedding"` puts two vertices at
  `{1., 0.}` and `{-1., 0.}`.
- The last digit of `RealDigits` of machine numbers in bases such as 5 and 8.
- `Integrate[Sin[x^(-3)], x]`, `Integrate[Cos[x^(-3)], x]` and higher powers
  are written with `Gamma`.
- `Integrate[1/((x - 1)^2 (x + 1)), x]` has `Log[-1 + x]`, and
  `Integrate[1/(x^3 + 2)^2, x]` radicals instead of `RootSum`.
- `Integrate[1/((1 + x^2)^2 Sqrt[1 - x^2]), x]` is over a common denominator.
- `Integrate[InverseGudermannian[x], x]` is written with `PolyLog`.
- `LogLikelihood` of `ParetoDistribution`, of
  `InverseGaussianDistribution` and the order of the terms for
  `MaxwellDistribution` and `LogNormalDistribution`.
- `HazardFunction` of `NegativeMultinomialDistribution` and
  `MultivariatePoissonDistribution` at the origin.
- `BooleanCountingFunction[{1, 2}, {a, b, c}]` has four terms.
- `NSolve` with machine numbers in equations and inequalities reports
  `NSolve::ratnz`.
- `FoldPair` reports `FoldPair::pair` for functions giving no pair.
- `SolveAlways[a Sin[x] == 0, x]` also gives `Sin[x] -> 0`.
- `DSolve[{y'[x] == Csc[x] y[x]^2, y[0] == 1}, y[x], x]` is `{}` with
  `DSolve::bvnul`.
- `Activate[Inactive[Integrate, Integrate][x^12, x]]` integrates.

Found with seed 1118:

- `Solve[Sqrt[a x + 2] == x, x]` keeps both roots with `Solve::nongen`.
- `Hypergeometric2F1[1, 1, 5, x]`, `Hypergeometric2F1[2, 2, 4, x]` and the
  signs of similar closed forms.
- Definite integrals with symbolic bounds are a `ConditionalExpression`.
- `IntegerPart`, `Floor` and `Round` of numbers of low precision use their
  guard digits: `Floor[N[Pi, 9]*10^25]`.
- `HilbertCurve` beyond order 10.
- `Fibonacci` and `LucasL` of inexact order with a symbol or a complex
  number.
- `Arg[(2 + 2 I) x]` is `Arg[(1 + I) x]`, and `Arg[BesselJ[0, I]]` is `0`.
- `CDF[LaplaceDistribution[2, 1], 3]` is `(2 - E^(-1))/2`.
- `TrigReduce[Sinh[2 + x]]` and `TrigReduce[Sinh[1 + Log[2]]]` have powers of
  `E`.
- `Rescale[x, {a, a}]` names `ComplexInfinity` in `Infinity::indet`, and
  `Rescale[5, {Pi, Pi}]` is `ComplexInfinity`.
- `Simplify[x Pi + x Pi^2]` is `Pi*(1 + Pi)*x`: sums in constants are
  factored only where they are the whole expression.
- `Limit[a, x -> 2, 5]` is `a`.
- `Reduce[x^10 + y^I == 1, x, Integers]` reports `Reduce::nddc`.
- `Expectation[x y, Distributed[{x, y}, BinormalDistribution[1/3]]]`.
- `Solve` over the integers with the unknowns in the modulus of `Mod`.
- `Solve[x^2 == 2, y, Modulus -> 7]` reports `Solve::fdimc`.
- `Median` of a `MixtureDistribution`.
- `DirichletConvolve[n, 1, 3, m]` with a number as variable.
- `BooleanMaxterms[{{1, 1, 1}}]` is a `BooleanFunction`.
- `KnotData` for `"Genus"` and the other invariants.
- `DiscreteRatio[f[n], f[n]]` shifts `f[n]`.
- `DSolve[y'[x] == 1, y[x, x], x]` reports `DSolve::ivar2`.
- `StringEndsQ[BioSequence["DNA", "TGA"], n]` is `False`.
- `DayCount[{2024, 1, 1/2}, {2024, 1, 5}]` and `DayMatchQ` with text that is
  no date.
- `Integrate[Gudermannian[x], x]`, `Integrate[x/(x^12 + 4)^2, x]`.
- `RSolve` of order 12, and `Exception` as an operator.
- `Apart[1/(n (1 + n)) + 1/n^Pi, n]` and `Apart[n^Pi/(n (1 + n)), n]` split
  the fractions.

Found with seed 1119:

- `DSolve` of linear systems with conditions at other points than 0 writes the
  solution differently, and with too few conditions it keeps `C[2]` only.
- `FindMinimum[(x - 1)^2, {x, a}]` reports `::fmgz`, `FindMinimum[{a x^2,
  x > 1}, x]` `::nrnum`, and constrained minima are slightly off the border
  (`1.000000013282579`).
- `ArcTan[I, 2]` is `Pi - I*ArcTanh[2]`.
- `Reduce[x > Pi, m, Integers]` takes the parameter for an integer, too.
- `EdgeList` of an invalid `Graph` shows the call as it was written.
- `AngleBisector` with symbolic coordinates uses `Sqrt[(1 - a)^2]`.
- `Cancel[(x^2 - 2)/(x - Sqrt[3]), Extension -> Sqrt[2]]` stays unevaluated.
- `Tabular[5]` and `Tabular[<|"x" -> {1, 2, 3}|>]` report `::ndata` and
  `::rlist`.
- `HarmonicNumber[Infinity, -2]` shows the sum of infinities it comes from.
- `Sum[HarmonicNumber[k], {k, a, m}]` and `Sum[HarmonicNumber[k, 2], {k, 2,
  m}]` have closed forms.
- `Sum[1/n^2, {n, 0, Infinity}]` stays unevaluated after one `Power::infy`;
  `Sum[1/(n - 3)^2, {n, 0, Infinity}]` is `ComplexInfinity`.
- `GroupOrder[CyclicGroup[5, 5]]` also reports `CyclicGroup::grep`, which has
  no text.
- `MeanDegreeConnectivity[g, "In"]` and `"Out"`.
- `TriangleCenter` and `Area` of a `Triangle` with lists for coordinates.
- `Max[Abs[2, 2], Abs[1, 1]]` reports `Max::nord2`.
- `Series[Sqrt[x^2 - 2 x + 1], {x, 1, 2}]` has the coefficient
  `Sqrt[(-1 + x)^2]/(-1 + x)`.
- `ToString[Subscript[x, 2, 1]]` and `ToString[OutputForm[f'''[x]]]` are
  written over two lines.
- `HazardFunction` of a `NegativeMultinomialDistribution`.
- `MandelbrotSetIterationCount[3 + 4 I, x]` is 0 after
  `CompiledFunction::cfsa`.
- `Factor[x^(-1.5) + 3 x^2 + 3 x + 1]` takes the power out.
- `Sqrt[2]/Sqrt[25 - 12 Sqrt[2]]` is `Sqrt[2/(25 - 12*Sqrt[2])]`.
- `Integrate[Tanh[x + 1]^3, x]`, `Integrate[Tan[a x]^3, x]`,
  `Integrate[2 (3 - 2 z)^3, z]`, `Integrate[(1 - z)^2/7, z]` and
  `Integrate[3/(1 - z)^2, z]` are written differently.
- `TrigFactor[Cosh[x]^2 - Sinh[y]^2]` is `(2 + Cosh[2*x] - Cosh[2*y])/2`.
- `Solve[y == f[x], {x, y}]` reports `::ifun`, and `Solve[{y == f[x], x == 2},
  {x, y}]` also `::incnst`.
- `NSolve[{x + y == 2, x - Cos[x] == 1}, {x, y}]` finds complex solutions.
- `Solve` writes `(-5*(-1 + E))/(E*(1 + E))` for `(-5*(-1 + E))/(E + E^2)`.
- `PolynomialReduce` with a `MonomialOrder`.
- `Simplify[(a + b)^2 == a^2 + b^2]`, `Dt` with respect to a number, messages
  of `FindFit`, `EventSeries` and `KnotData`, `AsymptoticLess` in several
  variables, and `CDF[BetaBinomialDistribution[a, b, n]]` as a pure function.

Found with seed 1120:

- `Rationalize[x, dx]` with a `dx` about as large as `x`: `Rationalize[0.142857,
  0.142857]` is `1/7`, `Rationalize[0.35, 0.35]` is `0`.
- `PiecewiseExpand` combines the pieces of all parts of a list or a sum:
  `PiecewiseExpand[{Ramp[x], 5}]` is `Piecewise[{{{0, 5}, x < 0}}, {x, 5}]`.
- `Piecewise[{{Undefined, x > 1}}, 2]` is `ConditionalExpression[2, x <= 1]`.
- `Series` at a point on a branch cut gives a `Piecewise` by the sign of
  `Im[x]`: `Series[Log[x], {x, -1, 1}]`.
- `Series[E^x, {x, 0, a}] + Series[Sin[x], {x, -1, 3}]` keeps both terms.
- `Insphere` of triangles with irrational sides writes the radicals
  differently.
- `SurvivalFunction[HotellingTSquareDistribution[p, m], x]` is written as
  `1 - BetaRegularized[…]`.
- `Area` of a polygon with a hole that crosses its border.
- `InverseJacobiCD[-1, m]`, `Hyperfactorial[1/4]` and `AppellF1` at `Infinity`.
- `PolyGamma[nu, z]` of a fractional order for negative and complex `z`,
  complex `nu`, and more than machine precision.
- `ArcCos[Cos[-7 + 2*I]]` is `(7 - 2*I) - 2*Pi`, and `ArcCosh[Cosh[-1 +
  5*I]]` likewise.
- `InverseLaplaceTransform[E^(-2/s)/Sqrt[s], s, t]` is a `Cosh`.
- `Together` with machine numbers takes the leading coefficient out.
- `Integrate[Sec[x], {x, 0, Pi/4}]` is `-1/2*Log[3 - 2*Sqrt[2]]`, and
  `Integrate[Sech[x], {x, 0, 1}]` is `(Pi - 2*ArcCot[Sinh[1]])/2`.
- `Integrate[(x + 1) (x^2 + 2 x)^a, x]` stays unevaluated.
- `Solve[{x + y == 10, x >= 0, y >= 0}, x, Integers]` lists the values under
  conditions on `y`; `Solve[x, False, x, Integers]` shows its variables as
  written.
- `ComplexExpand[Re[Sqrt[x]]]` is `(x^2)^(1/4)*Cos[Arg[x]/2]`.
- `NMaximize[-(x - 1)^(2/3), x]` reports `::nrnum` where the function is
  complex.
- `DSolveValue` with `y'[1/2]` among the equations reports `::bvnul`.
- `DirichletConvolve` with a number that is no integer reports
  `DivisorSum::exact`, and `BaseForm[0, -3]` inside of a message
  `BaseForm::intpm`.
- `Inverse[{{1, 2}, {3, 3}}, Modulus -> 12]` names `2/3` in `::nmod`.
- `D[Limit[Sin[x], {x, 4, 10}], x]` stays unevaluated.
- `x*Sqrt[2, 2]` keeps `x` in front.

Found with seed 1121:

- `CenteredInterval` stays as it is; wolframscript stores the center and the
  radius as scaled integers (`CenteredInterval[{{5, 0, 0, -30}, 63}]`).
- `SinDegrees[x + I]` is `I*Sinh[Pi/180 - I/180*Pi*x]`; the integrals of
  `TanDegrees` and `SecDegrees` are written differently.
- `Simplify[4 Sqrt[2] - 8 Sqrt[31]]` takes the 4 out.
- `Series[(Sin[x] - x)/x^3, x -> 0]` has one order more.
- `Maximize[1/x, x, Integers]` is `{Infinity, {x -> 0}}` after `::natt`.
- `LaplaceTransform[Cosh[a t], t, Sqrt[2]/x]` simplifies the result.
- `Solve` with a `Modulus` and parameters in the equations.
- `Sum[(k + 1)/k, {k, 9, n}]` is one fraction, and `Sum[k (1/3)^k, {k, 2.5,
  Infinity}]` is evaluated.
- `Integrate[f, x, x]` simplifies the second integral.
- `FactorSquareFree` with an `Extension` keeps the content.
- `Accumulate[a <= b < c]` adds up the operators as well.
- `EigenvectorCentrality` differs in the last digits.
- `FindRoot` with inconsistent start values repeats `::scdims`.
- `FullSimplify[(1 + Sin[t])^2 + Cos[t]^4]` keeps the square of the sum.
- `DiscreteAsymptotic[2^n, 2^n, n -> Infinity]` reports `::optx`,
  `NSum` of an unknown function `::nsnum`, and `MusicChord` with invalid
  arguments `::passc` and `::pvinv2`.
- `ConnectedComponents` starts a component at another vertex.
- `Solve[Cos[t] == Sin[t + 2 Pi/5], t]` writes the solutions with `ArcTan`.

Found with seed 1122:

- `NumberFieldSignature` with a second argument, `FactorList` and
  `FactorSquareFreeList` with `Trig -> True`, `Select` with `BitVectorMask`
  or `All`, and `DifferenceDelta[Cos[x], {x, n}]` are not evaluated.
- `Reduce[Conjugate[x] < 1, a, Reals]` keeps the condition on another
  variable.
- `DSolve` of `D[u[x, y], x, x] + D[u[x, y], y, y] == x` adds `x^3/6`.
- `NMinimize[I x, x]` reports `::nrnum`, `Minimize[x, 2 > 3, x]` `::infeas`,
  `Format[Expand[(a + b)^3], OutputForm, 10]` `::toobig`.
- `Insphere` of a square, of `Triangle[]` and of a triangle of symbols.
- `GeneratingFunction[1/(n - 1/2), n, x]` is written with `ArcTanh`,
  `GeneratingFunction[1/(n (n + 1)), n, x]` is taken apart, and
  `ContinuedFractionK[1, {k, a}]` has a closed form.
- `SurvivalFunction[StudentTDistribution[3], 3/2]` is written with `ArcTan`.
- `Integrate[Sec[x] - Cos[x], x]` is written with `ArcTanh`.
- `PseudoInverse` of matrices with irrational numbers and `FunctionExpand` of
  `ExpIntegralE[2, z]` are arranged differently.
- `Solve[Sqrt[-1.5] == x, x]` prints a product with -1.
- `HypergeometricU[1, 2, Infinity]` is `Indeterminate`.
- `Simplify[Sign[x a], x < 0]` stays, while `Refine` takes the sign out.
- `VertexComponent[{1 -> 2, 2 -> 3}, 3, {-1}]` names the list in its message.
- A function with an invalid number of arguments in `Limit` is reported three
  times, and the limit stays.
- Products of incompatible sparse arrays multiply the entries by the array;
  `DistanceMatrix` of points and numbers compares them as they are.
- `AsymptoticIntegrate[Exp[Pi x], {t, 0, 1}, x -> 3]` has one order more.
- `FindRoot::srect` for symbolic start values and
  `ContinuousWaveletTransform::nvec`.

Found with seed 1123:

- `BooleanMaxterms` and `BooleanMinterms` without variables give a
  `BooleanFunction`.
- `Integrate[Sqrt[a - x^2], {x, 0, 1}]` has a condition on `a`, and
  `Integrate[Sqrt[a - x], {x, 0, 1}]` takes the common factor out.
- `CDF` of `HoytDistribution` is written with `MarcumQ`; `PDF` and `Variance`
  of `EmpiricalDistribution` with symbols are evaluated further.
- `Interpolation` of scattered points in two dimensions, `ClusteringTree`,
  `FindShortestCurve` of an annulus and `Exception` with two arguments.
- `Series` of `EllipticK` at the branch point.
- `RSolve` of recurrences of degree 5 with symbols gives `Root` objects;
  `RSolve::bvnul` and `NDSolveValue::noout` are not reported.
- `Refresh` with an invalid second argument keeps the first one held, and
  `PaddedForm::npad` is not reported.
- `Solve[1.5 x^3 + a x == 1, x]` lists the roots in another order.
- `D[Ramp[x, 9], x]` stays, as other calls with a wrong number of arguments.
- `Integrate[Log[Tan[x]], {x, 2/3, Pi/2}]` has a closed form.
- `ToString[Overscript[x, 2]]` sets the script above, and
  `ToString[Series[Log[x], {x, a, 1}]]` puts parentheses around `-a + x`.
- `MapIndexed` passes the rows of a sparse matrix as sparse arrays.
- `Reduce` and `Solve` with a domain in the place of the variables.
- `InverseZTransform[z/(z - 1)^8, z, n]` is a binomial coefficient.
- The last guard digits of `N[2 x Pi, 20]`.

Found with seed 1124:

- `FindSequenceFunction` does not fit rational functions, and
  `FindLinearRecurrence` of zeros differs.
- `BooleanFunction[7, a]` and `ReverseSortBy[list, Most, Greater]`, whose ties
  keep their order.
- `Series` of `Csc`, `Sec` and `Tan` at symbolic points shows the
  coefficients in another form.
- `Interpolation` with complex values, or with derivatives for some points
  only.
- `IntervalIntersection` with symbols, `CenteredInterval` of numbers.
- `Minimize[Log[x], x]`, `Maximize[b x - x^-3, x]`, the point reported for an
  unbounded problem of several variables, and the choice among equal optima
  in `LinearOptimization`.
- `Integrate` of `If` with conditions such as `x^2 < 1` or `1/x < 1`; the
  factors of `Integrate[x^3 Cos[2 x + 1], x]` keep their content.
- `TrigFactor[Csc[4 t]]` and `TrigFactor[a Sin[x]^2 - a b]`.
- `Asymptotic[n!, n -> Infinity]`, `Reduce[x^n == 4, x]`,
  `Simplify[E^(1 - 4/x)]`, `Sum[a r^k, {k, 0.5, Infinity}]`.
- `InverseLaplaceTransform[f, s, 5/2]` and derivatives of calls that were
  invalid, such as `D[VandermondeMatrix[{1, 2}, 0], x]`, stay.
- `D[ArcSin[3 x, 3 x], x]` is `6/Sqrt[1 - 9 x^2]`.
- `RowReduce::nmod` shows the matrix as it was when the reduction failed, and
  `CauchyMatrix` with a zero sum reports `Power::infy` and `Infinity::indet`.
- `FindHamiltonianPath[CycleGraph[5]]` starts at another vertex.
- `Fold[f, 0, assoc]` with a delayed entry reports `Fold::normal`, and
  `Select` tests its evaluated value.
- `Convolve` of exponentials of `Abs[x]`; `FourierTransform` of a `Piecewise`
  with different rates on the two sides, and of functions shifted along the
  axis, whose phase is written `Cos[w] + I*Sin[w]`; `FourierCosTransform` of
  functions of `Abs[x]`.
- `PDF` of `OrderDistribution` with a symbolic sample size,
  `PDF[TransformedDistribution[2 x, …]]` of a `LaplaceDistribution`, and
  truncated or mixed distributions whose cases are ordered the other way.
- `MathieuCharacteristicExponent[1.*^-300, 10^30]` does not finish.

Found with seed 1125:

- `Series` of a `Piecewise` expands each case, and `DSolveValue` of integral
  equations is unevaluated.
- `Sqrt[2, 3] Infinity` is `DirectedInfinity[Sqrt[2, 3]]`, and
  `DirectedInfinity[I, I]` in a sum shows as `Infinity`.
- `FindEulerianCycle[CycleGraph[4], All]` finds one cycle, not both directions.
- `Round[x, x]` with an inexact unevaluated `x` returns `x`.
- `HypergeometricU[a, b, z]` with integer `b` other than 1 and 2 has closed
  forms (`HypergeometricU[2, 0, z]`, `HypergeometricU[2, 4, z]`).
- `Solve[(x + 1)^4 == a^2, x]` lists the roots of `-a` first.
- `HararyGraph[5, 4]` still is a graph for `EdgeCount`.
- `Subresultants[x^2 - 4, Sin[x], x]` takes `Sin[x]` as a constant, and
  `ShiftRegisterSequence` accepts an option before the polynomial.
- `MedianFilter` of lists with strings stays unevaluated.
- `D[Nand[a, x], x]` stays unevaluated.
- `InverseLaplaceTransform[s/(s^3 + 1), s, -2]` is written with exponentials.
- `Reduce[x^(1/2) + 3 x^500 + 2 == 0, x, Reals]` does not finish.
- `Table[i, InverseJacobiCS[x, 0]]` keeps the iterator as written.

Found with seed 1126:

- `TopologicalSort` of graphs with isolated vertices or several sources lists
  them in another order, and `HararyGraph` has no `GraphLayout` option.
- `Simplify` leaves `1 + a E^x + b E^x`, `a + x (b + c + (d + e) x)`,
  `(1/2 + a) x`, `2 + x (y - a y)` and `Log[4 a]` in other forms.
- Definite integrals over symbolic bounds come without their conditions
  (`Integrate[x^n, {x, a, 1}]`), `Integrate[E^(-x), {x, a, b}]` is not
  written with `Cosh` and `Sinh`, and those of `BesselJ[n, x]` and
  `ChebyshevT[n, x]` for symbolic `n` stay or keep their values at the ends.
- `Integrate` of `Hypergeometric1F1[a, b, x]`, `Hypergeometric2F1`,
  `StruveH[0, x]`, `Fibonacci[n, x]` and `x HermiteH[n, x]`;
  `Integrate[1/(x^(-1.5) - 1/2), x]`.
- `D[Subfactorial[x], x]`, `D[RiemannSiegelZ[x], x]` and derivatives of
  `ChebyshevT` in the order; `D[LegendreP[n, x], {x, 2}]` is not collected.
- `Together[s^(-1.5) - 5/2]` is written `-1/2*(-2 + 5*s^1.5)/s^1.5`,
  `Together[1 + E^(-1.5 x)]` and `Apart[1/(1 + x^(-1.5))]` stay, and `Solve`
  reports `Solve::ifun` for negative machine-number exponents.
- `InverseLaplaceTransform[s/(s^(3/2) - 1), s, t]` and other quotients of
  fractional powers.
- `MaxLimit` of products and sums of several waves
  (`Sin[x] Cos[x]`, `Sin[x] + Cos[x]`).
- `Moment` and `FactorialMoment` of `ParetoDistribution` with orders past its
  parameter.
- Sums and multiples of `MusicInterval` objects, whose `"CentDeviation"` is
  dropped from pitches; `MusicInterval::args`.
- `MovingMap` of data that is no list reports `MovingMap::tsdata`.
- `WeberE[v, m, 0]` has a closed form, and `Series[LegendreP[n, x], {x, 0, 2}]`
  keeps `LegendreP[n, 0]`.
- `FindMinimum[ProductLog[x]^2, {x, 1}]` stops at the start value.

Found with seed 1127:

- `Solve` with inequalities that leave a variable free
  (`Solve[{x + y == 1, x > 0}, {x, y}]`) solves for the last variable and
  drops the condition; `Modulus` with a parameter stays.
- `FactorInteger[z, k]` of Gaussian integers for `k > 1` stays.
- `SymmetricReduction` of terms with machine-number exponents,
  `Product[1 + x^k, {k, 1, Infinity}]`, `Reduce[x^3 > a, x]`,
  `Reduce[x^2 > a b, x]` and `Reduce[x^2 > Sqrt[a], x]`.
- `InverseLaplaceTransform[s/(1 - a s), s, t]` stays, and that of
  `s/(1 - 2 s)` is written as one fraction.
- `ConvexPolygonQ` of a triangle with a symbolic corner is `False`;
  `Area[Disk[{0, 0}, I]]` lacks `Greater::nord`.
- `FunctionExpand[GammaRegularized[5/2, z]]` stays.
- `TransitiveClosureGraph::optrs` and the second message of
  `MinimalPolynomial[{2, 3}, x, {}]` are missing.
- `FindFit` with a bound that is reached gives the bound itself.
- `Skewness` of `DirichletDistribution`, `Eigenvectors` of matrices with
  complex eigenvalues of irrational parts, and
  `AsymptoticSolve` with parameters are written in other forms.
- `GraphAssortativity::graph`, `ShiftRegisterSequence::intnm`,
  `FunctionRange::isvar`, `NumberFieldDiscriminant::nalg`,
  `BooleanFunction::argr`, `Solve::bdomv` and `Integrate::idiv` for
  `E^(-2 x^(-Pi))` are not reported.

Found with seed 1128:

- `Hold[Rational[-3, 5]]` shows the number instead of the call as written,
  which `SortBy` of held numbers notices too.
- `Integrate[1/((x + 1) (x + 2) (2 x + 3)), x]` keeps its logarithms apart;
  `Integrate[Log[Sin[x]], {x, 2, Pi/2}]` stays; the constant of
  `Integrate[Piecewise[{{x^2, x < 0}, {Sec[x], x > 0}}], x]` has the other
  sign.
- `Product[k + a, {k, 1, n, 2}]` and `Product[1/k, {k, 1, n, 2}]` are written
  in other forms; `Sum[x^2, f[x]]` stays.
- `SeriesCoefficient` at a symbolic order of `a Sech[x]`, `3 Tan[x]` and
  `2/(Exp[x] + 1)`.
- `SurvivalFunction[MultivariatePoissonDistribution[1, {2, 3}], {1, 2}]`.
- `ExpToTrig` does not distribute `1/Sqrt[2]` over a sum;
  `Derivative[2][#^2 + # &]` is `2 &` instead of `2*1 &`.
- `Confirm` outside `Enclose` and the text of a failed `Confirm`.
- `Interpolation[{{0}, {1, 1}, {2, 4}}]` is refused.
- `RecurrenceTable` of a system with too few values gives the part it can.
- `BooleanCountingFunction[{1, 2}, {c, b, a}]` selects other terms.
- `AdjacencyList::inv` shows the graph instead of the list of edges;
  `CyclicGroup::grep`, `Solve::ratnz` for rational equations and
  `Infinity::indet` in `MatrixPower[m, Infinity]` are missing.

Found with seed 1129:

- `Reduce` of inequalities with `Sin` over the reals (families with `C[1]`),
  of `Exists[x, a x == 1]` for `a` and of `Exists[{x, y}, x y > 1]`.
- Higher derivatives of Bessel functions (`D[BesselI[0, x], {x, 2}]` is
  `BesselI[0, x] - BesselI[1, x]/x`), and the series of `HankelH1` and
  `BesselJ[-1, x]` away from 0, are written with other orders.
- `GeneratingFunction[n f[n], n, x]` and `ZTransform[n f[n], n, z]` stay
  instead of becoming derivatives.
- `RotationMatrix[t, {1, 0, x}]` stays.
- `Product[1 + 1/n^2, {n, 1, Infinity, 2}]` stays.
- `Factor[2. x y + x]` and `FactorSquareFree` of several variables with
  machine numbers do not take the content out.
- `NSolve` of systems gives the solutions in another order.
- `Integrate[Log[2 x + 4], x]` writes `Log[4 + 2*x]`, not `Log[2*(2 + x)]`;
  `ArcCurvature[{t, t^n}, t]` and `SolveAlways` have other forms.
- `Exp[2.*^9]` is past the largest arbitrary-precision number.
- `Rationalize[0.3, 0.3]` is `1/2` instead of `1/3`.
- `Refine[ArcTan[Tan[x]], 0 < Re[x] < Pi/2]` stays.
- `Depth[LUDecomposition[m]]` looks into the structured matrices.
- `I < b <= c` does not report `Less::nord`; `Play::write`-like errors of
  `Play[Sin[x], {f[x], 0, 1}]` and `MandelbrotSetMemberQ[I, I]` are missing;
  `MeanGraphDistance[g, 3]` reports `nonopt` instead of `argx`.
- `{1, 2} + Transpose[x] - Transpose[x]` keeps both calls.
- `Maximize` and `Root::npoly` with infinite coefficients or negative
  machine-number exponents.

Found with seed 1130:

- `Factor[…, Trig -> True]` and `TrigFactor` do not factor sums such as
  `Sin[2 x] + Sin[x]` or `Cos[x]^2 + 2 Cos[x] + 1`, and give
  `Csc[x] Sin[2 x]` instead of `2 Cos[x]`.
- `Interpolation` of pairs next to a longer item reads each item as a value
  with its derivatives; Woxi leaves the call.
- `CaputoD[t^a, {t, n}]` with a symbolic exponent stays.
- `PolynomialExtendedGCD` gives reduced cofactors.
- `Integrate[Cos[x]^2, {x, 0, 2}]` and `Integrate[x^2 E^-x^2, {x, 1,
  Infinity}]` are written with other common factors, and the logarithms of
  `Integrate[2 x/(3 - x^2), x]` have the opposite sign inside.
- `Solve[x/a + 1 == y, x]` is `a (-1 + y)`, not `-a + a y`; solutions inside
  of `ConditionalExpression` or with symbolic denominators do not get their
  common number in front. `Reduce[x == 2 y + 4, x]` is `x == 4 + 2 y`.
- `Reduce[0 < a < b, x]` and `Reduce[a > b, x]` (ranges of several
  parameters), and inequalities between lists.
- `Eigenvectors` with complex entries are not cleared of denominators.
- `DiscreteAsymptotic` of trigonometric functions stays.
- `GraphAssortativity[g, h]` of two graphs, `Accumulate` of ragged lists and
  `-<|a -> 1|>` stay.
- `Solve[Sqrt[x] == Sqrt[3 z - 2], x]` misses `Solve::ifun`.
- `Round[N[Gamma[1507/10], 40], 10^-8]` shows decimal guard digits, WL binary
  ones.

Found with seed 1131:

- `Simplify` does not turn `Sec[x] - Cos[x]` into `Sin[x]*Tan[x]` or
  `Tan[x] + Cot[x]` into `Csc[x]*Sec[x]`.
- `Integrate[x^m Sin[x^a], x]` and the cosine with a symbolic `a` (incomplete
  gamma functions) stay.
- `Together[4 Sqrt[2] Sqrt[Pi]]` is `4*Sqrt[2*Pi]`, and the constant of
  `SphericalHarmonicY[2, -2, t, 2]` is written with `Sqrt[15/Pi]/Sqrt[2]`.
- `Solve[x^4 - 2 x^(1/2) == 0, x]` gives the complex solutions, which hold but
  which WL leaves out.
- `Series` of `BesselI[9, 2 Sqrt[x]]` around 0 has an order more, and
  `Series[Sqrt[x] x^3, {x, 0, 2}]` is empty in WL.
- `Derivative[1, 1][Log]` stays; `Derivative[4, 4][Sin]` misses `Sin::argx`.
- `Exp[1.5*^9]` and powers past `10^646456993` overflow (WL goes to
  `10^1355718576299609`).
- `HarmonicNumber[m] + (-10 - HarmonicNumber[m])/3` and
  `Sin[x] + (1 + Sin[x])/3` are ordered the other way round.
- Logarithms of arbitrary-precision ones (`Log[N[1, 20], 2]`) show the zero
  without its accuracy in `Power::infy`.
- A finite `Product` past a pole goes on multiplying: the messages name all
  factors.
- `PageRankCentrality[g, 2]` accepts damping factors past 1.
- `LinearSolve` of a rectangular matrix alone stays, `FindDistribution` is not
  implemented.
- `SolveValues[eqn, Reals, x]` (a domain as the variable) stays.
- `MinLimit[Conjugate[Csc[x]], x -> Infinity]` stays.
- `BooleanMinterms[{{0, 1, 1}, {1, 0, 1}}]` without variables stays (WL gives
  a `BooleanFunction[BDD -> …]`).

Found with seed 1132:

- `BooleanFunction[7, 2, {a}]` (fewer arguments than variables) stays without
  `BooleanFunction::argr`.
- `TrigFactor` of sums of multiple angles (`Sin[2 x] + Sin[4 x]`) and of
  `Sin[4 x]` stays.
- `Sum[k Binomial[n, k], {k, 9, n}]` has another form.
- `AsymptoticLess` of several variables and `AnglePath3D` with an initial
  state stay.
- `CDF` of Dirichlet distributions with three and more parameters stays.
- `JordanReduce` orders its blocks differently, and machine eigenvectors of
  complex matrices can differ by a phase.
- `Max` of nested lists with complex entries names the lists in `Max::nord`.
- `Reduce` with machine numbers solves the system without `Reduce::ratnz` and
  without its rationalized form (`Reduce[y == 1/x + 1.5, y]`).
- `FullSimplify[2 Log[100]]` is `Log[10000]` (WL: `4*Log[10]`).
- `Tabular` of an association of columns gives a `Failure` instead of
  `Tabular::rlist`.
- `MandelbrotSetMemberQ[c, n]` with an `n` that is no integer stays.
- `EdgeAdd` puts a new edge of a generated graph at the end.
- `Factor` of sums with inexact exponents (`(1 + x^0.5) (1 + x)`) expands,
  and `Factor[2 I y + 1.]` has another constant.
- `RotationMatrix[t, {a, 1, 0}]` with a symbolic axis stays.
- `N[Pi - 3, 0]` has another precision.
- `Limit[(a 0.5 + 2)/(x + 1), x -> Infinity]` is `0.` (WL: `0`).
- `DSolve` with machine numbers writes the constants differently.
- `PolynomialReduce` by `Infinity` or `0` stays or differs.
- `RegionMeasure` of a degenerate triangle is `Undefined` (WL: the length).
- `Apart` without a variable keeps the sign of an irreducible denominator
  (`Apart[1/(x - y^2)]` is `-(-x + y^2)^(-1)` in WL).
- `O[a]^(-2)` stays a power (WL: `SeriesData[a, 0, {}, -2, -2, 1]` with
  `Series::sbyc`).
- `Together` does not take a complex content out of the numerator
  (`Together[a/(1 - 2 I) + a/(a - 1)]`), so `LinearSolve` leaves common
  factors.
- `TreeLeaves` of a tree with a tree as data stays.
- `RootApproximant[x, n, digits]` without an exact relation stays.
- `Solve[E^(x^2) == E^x, x]` stays, and `Solve[3^x == 2^x, x]` misses
  `Solve::ifun`.
- `Solve[Abs[x] + Min[x, a] == 1, x]` (an extremum of a parameter next to
  other functions) stays.
- `Integrate[Tanh[x]^(1/3), x]`, `Integrate[Sqrt[Cos[x + 1]], x]` and
  `Integrate[Csc[3 x - 1]^p, x]` stay or are hypergeometric.
- `Convolve` of normal densities with a symbolic deviation stays.
- `EmpiricalDistribution` with symbolic or negative weights stays.

Found with seed 1133:

- `Integrate[1/(b + x^n), x]` with a symbolic `b` and `n = 3`, `5`, `6`, `8`
  stays, and `Integrate[1/(1 + x^8), x]` is a `RootSum`.
- `Integrate` of rational functions with machine numbers keeps other
  logarithms or exact parts in some cases (three linear factors, `1/(x^3 - x)`,
  numerators with the variable, a symbolic factor in front).
- `EdgeAdd` puts new edges last (WL: by their first vertex).
- `HazardFunction[FRatioDistribution[2, 4], x]` has the complementary
  `Piecewise` condition.
- `ReverseSortBy[list, f, p]` with an invalid ordering function reverses.
- `Accumulate` of `_Integer` or `x_` reports (WL: works on the pattern).
- `FrobeniusReduce` with `Pi` stays.
- `DSolve[y'[-1] == Sin[x y[x]], y[x], x]` stays.
- `FunctionRange` with `FromLetterNumber`, and `RSolve` with a condition at a
  non-integer point, differ.
- `PolygonAngle` of a self-intersecting polygon and the choice of
  `FindClique[g, 2]` differ.
- `Sum[a/(n (n + 1)), {n, 2, Infinity, 2}]` is `a - a Log[2]` (WL: with
  `Log[4]`).
- `Solve[a + 11 x == 9 && 0 < x <= 10 && Arg[a] < 80, {x, a}, Integers]` stays.
- `ParametricNDSolveValue` has no `ParametricNDSolveValue::dvlen`.
- `D[f'[x, x], x]` differentiates the `Derivative` operator itself.
- `FourierTransform` of `Coth[2 t]`, `Sech[t - 1]`, `Log[t]`, `Sinc[t]^2`,
  `BesselJ[n, t]`, `Sin[a t^2]`, `E^(a t^3)`, `ArcTan[a t]` and `Erf[2 t]` with
  symbolic or other scales stays or has another form.
- `Limit[Zeta[n, n], n -> Infinity]` is 0 (WL: stays), and
  `Limit[HarmonicNumber[n, k], n -> Infinity]` stays (WL: a
  `ConditionalExpression`).
- `FunctionContinuous` of `Floor` stays, and `FunctionExpand` of
  `Cos[ArcTan[x]/2]` does too.
- `Reduce[Sin[t] == Sin[t + 3 Pi/5] && 0 <= t < 12 Pi, t, Reals]` differs.
- `5 += f[x]` reports without evaluating the right side.
- `TakeSmallest` with a list as its second argument reports as
  `TakeSmallestBy`.
- `Series[f, x -> 1]` keeps one more order.
- `NIntegrate::maxp` for a two-dimensional integral with few points is
  `NIntegrate::ncvb`.
- `SeriesData` with a list as its variable, or with seven arguments, is still
  taken as a series by `Normal` and `SeriesCoefficient`.
- `Reduce[x^2 - 3 x + Sqrt[2] < 0, x]` has its bounds over a common
  denominator (WL: `3/2 - Sqrt[9 - 4 Sqrt[2]]/2`).

Found with seed 1134:

- `Reduce` over `Integers` with a parameter treats it as a constant:
  `x^2 - y^2 == a`, `x y == a`, `2^x == a` and `x^a == 15` are not
  parametrized, and `a^x == 5` or `x^a - y == 15` lacks `Reduce::nsmet`.
- `Reduce[x + y > 1 && n < 2, {x, y}]` is solved for `x` rather than `y`.
- `Table` with inner bounds that turn out bad only for some values of an outer
  variable (`Table[a, {b, 2, 6}, {a, 1, b - 2 I}]`) keeps the good rows instead
  of staying as a whole. `Sum` reports nothing there.
- `FindMinimum` with `MaxIterations` takes other steps and lacks
  `FindMinimum::cvmit`.
- `Integrate` of `Sin[1/x]` and `Cos[1/x]` times higher powers (three or more
  reduction steps), `Sinh[1/x]`, `Sin[1/(x + 1)]`, `(a/(2 x + 1))^n`,
  `Hypergeometric1F1[2, b, x]`, `Hypergeometric1F1[a, b, x^2]` and of
  `Log[a (b + x)^a]` over `b` stays; some others have another form.
- `Solve[(1/2 + y)^3 == c, y]` puts its first root over a common denominator.
- `Series` of `Max`, `Abs` or a `Piecewise` with a symbolic boundary has no
  cases, and a side that vanishes to the requested order is an empty series.
- `Limit[Sin[x, x], x -> 1]` puts the value in instead of staying.
- `DSolve[{y'[x] == y[x]^3, y[0] == a}, y[x], x]` stays, and `DSolve::bvnul`
  is missing where a branch has no solution. `y'[x] == Sqrt[y[x]]` with a
  starting value reports a `Solve::nongen` too many.
- `Solve[f[x, x] == 2.5, x]` reports `Solve::nsmet` rather than `Solve::inex`,
  and `Solve[Re[x] == 2.5, x]` lacks `Solve::ratnz`.
- `Dataset[{1, 2, 3}][5]` is `Missing` rather than a failure.
- `Factor[Expand[(x - I) (y + 2 I)]]` does not find the factors.
- `Mean` of a `StandbyDistribution` with a symbolic uniform bound lacks its
  case distinction, and `MeijerG[{{0}, {}}, {{I, 1}, {}}, 1.5]` stays.

Found with seed 1135:

- `FindPeaks` with a smoothing scale (`FindPeaks[{0, 5, 4, 5, 0}, 1.5]`) stays.
- `Quiet[FindRoot[…]]` with a symbolic starting value: WL prints
  `FindRoot::srect` in spite of the `Quiet`.
- `Infinity x^7 3` is `Infinity Sign[x]^7` in WL only with a number next to
  the infinity; Woxi keeps `x^7 Infinity`.
- Nielsen's `PolyLog[1, 2, z]` has no closed form at `-1`, `1/2`, `3/2` or `3`
  and no machine value.
- `DSolve[x^2 y''[x] + x y'[x] - y[x] == x, y[x], x]` (a resonant power) and
  equations with `1/y[x]` stay; `DSolve[Integrate[u[x, y], x] == x y, …]` has
  no solution.
- `Limit[x^(1/x), x -> 0]` and `Limit[x^Csc[x], x -> 0]` are not
  `Indeterminate`.
- `Factor[x^a - 2. x]` lacks WL's `1.*(…)`.
- `Rational[a, 3] t` puts the unevaluated `Rational` first.
- `NIntegrate` of an integrand that is infinite everywhere reports
  `NIntegrate::inumr` rather than `::inumri`, or gives `0.`.
- `NDSolve` lacks `::ndnl` for symbolic endpoints.
- `Simplify` of a hidden division by zero reports `Power::infy` rather than
  `Simplify::infd`.
- `D` of a matrix call with bad options, `Dt[f'[x, x]]` and
  `DiscreteAsymptotic[Log[Gamma[n + 2]], n -> Infinity]` differ.
- `MaxValue[{x + y, x^5 + y^12 <= 1}, {x, y}]` stays.

Found with seed 1136:

- `Integrate` of negative powers of a quadratic with an irrational constant
  (`1/(t^2 - Sqrt[2])^2`, `1/(t^2 - Pi)^2`) stays.
- `Simplify[1 + 1/(1 + 5/x)]` is not put over one denominator.
- `FactorTermsList[x/2 - Sqrt[x]/2, x]` has the sum in the last place rather
  than the middle, and products there list `Sqrt[x]` before `a`.
- `Log[(2/3)^Pi]` is `Pi*Log[2/3]` rather than `-(Pi*Log[3/2])`.
- `Conjugate[Sqrt[DirectedInfinity[I]]]` keeps its direction as a power of -1.
- `MapIndexed[f, a < b <= c, {-1}]` stays one `Inequality`.
- `Append[a /. b, c]` and `Select[a /. b, True &]` lack a second message, and
  `Expand` and `Simplify` of an invalid `SeriesData` have one too many.
- `D` of an invalid `SeriesData` differentiates its arguments.
- `PolyhedronData::notdef` is missing for an invalid annotation, and
  `MultinormalDistribution::vrprm` for parameters that are no lists.

Found with seed 1137:

- Statistics (`Mean`, `Variance`, `Skewness`, …) of a `TimeSeries` or
  `EventSeries` of integers are exact rather than machine numbers. The same
  goes for `TemporalData[{1, 2, 5}, {0, 1, 2}]`, which reports
  `TemporalData::tpspc` in Wolfram.
- `Skewness` of a constant series is not `Missing[ArithmeticException]`.
- `Reduce` and `Solve` over `Reals` give `Tan[x] == c` with period `Pi` rather
  than `2 Pi`, `Sin[x]^2 == a` lacks its conditions, and
  `Sin[x] Cos[x] == 0` states `Element[C[1], Integers]` twice.
- `Solve[Sin[x]^2 == 0.5, x]` is off in the last digit.
- `6 : x_` and `f[x] : 2` are accepted, a syntax error in Wolfram, where a
  pattern name or a pattern is needed on the left.
- `Series[0^t, {t, 0, 2}]` and `Blend["Rainbow"]` differ.
- `FourierCosCoefficient` and `FourierSinCoefficient` of `Sqrt[t]`, `Log[t]`,
  `1/(1 + t)`, and of `Abs[t]` or `E^t` with a symbolic order have another form
  or stay, and so does `FourierCoefficient[Abs[t], t, n]`.
- `Integrate[x^m Cos[a/x + b], x]` stays for `m < -2` and for fractions as in
  `Cos[1/(2 x)]`, and has another form for shifts such as `Pi/3` or a sum
  for `a`. The definite integral keeps no common factor.
- `Integrate[Cos[3/x + 1]/x^2, x]` keeps `1 + 3/x` rather than `(3 + x)/x`.
- `Sum[k^2 x^k, {k, 1/2, Infinity}]`, `Sum[(1/x)^n/n!, {n, 6, Infinity, 2}]`
  and `Product[k, {k, 1/2, n}]` have another form.
- `SingularValueDecomposition` of a complex machine matrix stays.
- `SmithDecomposition` chooses other unimodular matrices.
- `FindMinimum[x, y]` and its relatives report `nrnum` twice rather than three
  times, and `NMinimize[x, y]` reports `nnum` once.
- `Query[Mean, Mean][{1, 2, 3}]` is not `Mean[{}]`.
- `Limit[Sqrt[x] Log[x], x -> -2]` keeps its factor `I` in front.
- `Mean` of `JohnsonDistribution["SU", …]` has another form.
- `InterpolatingFunctionDomain` evaluates without its package.

Found with seed 1138:

- `TopologicalSort` picks another of the valid orders when several vertices
  are free to come next.
- `GraphEmbedding` puts the two vertices of `CompleteGraph[2]`,
  `PathGraph[{1, 2}]` and similar graphs elsewhere than at `{1, 0}` and
  `{-1, 0}`, and differs in the last digits for cycles.
- `KatzCentrality[g, 0.5, x]` drops the symbolic weight `x`.
- `Product` from a symbolic start stays for `x^k`, `x^(2 k + 1)`, `x^(k^2)` and
  `k^2 + 1`, and has another form for `a^k k` and for
  `(k + 1)^2/(k (k + 2))` without end.
- `PiecewiseExpand` does not solve conditions on one variable (`x^2 > x`),
  keeps `>=` where an earlier case rules out equality (`Min[x, y, z]`), writes
  the cases of a nested `Piecewise` apart, keeps the order of `Or`, and takes a
  second argument `Element[x, Reals]` as the domain.
- `NumberFieldSignature[I, I]`, `NumberFieldDiscriminant[I, I]` and
  `NumberFieldRootsOfUnity[I, I]` stay.
- `Element[E^(I Pi/4), Algebraics]` stays.
- `Minimize[f, Tree[1, None]]` takes the tree for a variable.
- `Expectation[x, Distributed[y, foo[4]]]` is `x` although `foo[4]` is no
  distribution, and `NExpectation[x, Distributed[2, dist]]` stays without
  messages.
- `SurvivalFunction[ZipfDistribution[n, r], x]` has `Floor[x]` for `x`.
- `ToString[HoldForm[1 x]]` drops the factor 1.
- `Coefficient[(x - 1)^2^63, x]` and `Roots[(x - 1)^2^63 == 0, x]` run out of
  memory instead of staying.
- `Probability[x > 1, Distributed[y, dist]]` stays rather than giving
  `Piecewise[{{1, x > 1}}, 0]`.
- `Limit`, `MaxLimit` and `MinLimit` of a call with a wrong number of arguments
  (`Cos[x, x]`), `Series[EllipticK[x + x^2, 3], {x, 0, 3}]`, `CDF` with three
  arguments and `N[Mean[NormalDistribution[1, 2, 3]]]` repeat the message
  another number of times.
- `JacobiSN[0, 0.5 + I]` is exact, and `WeierstrassP[1, {0, 0.5}]` is off in
  the last digit.
- `Tabular` reports no `rlist` or `ndata`, and `ServiceConnect` no `invs`.
- Messages write `VectorLessEqual[{a, b}]` as a call rather than infix.
- `ToCharacterCode["A", "foo"]` ignores an unknown encoding.
- `Reverse[x[[1]]]` and `Sort[x[[1]]]` lack the message about the new part,
  and `f[a, b][[0, All]]` lacks `Symbol::argx`.
- `ToString[{NumberForm[1.5, {1.5, 2.5}]}]` keeps the wrapper in the list.
- `Molecule[{"D"}]` reports an invalid atom.
- `MeanGraphDistance[g, a -> b]` treats the option differently.

Found with seed 1139:

- `Reduce` over the complexes decides bounds beyond the range of `Sin`, `Cos`,
  `Tanh` and `E^x` as if the variable were real (`Reduce[Sin[x] < 2, x]` stays
  in wolframscript), and `Reduce[ArcTan[x] < 2, x]` is `True` rather than
  `Element[x, Reals]`.
- `Reduce` keeps conditions on parameters in front of the alternatives
  (`b == 4 && x^2 == 1`), solves `f[a] + g[a] == 4` for the other call, writes
  `f[a] != 4` without `-4 + f[a] != 0`, and stays for `Sin[a] + a < 4`,
  `f[a] > 0 || a < 3` and `Reduce[a^a < 4, x, Integers]`.
- `Refine[2 I > 0]` reports `nord` another number of times.
- `ChebyshevT`, `ChebyshevU`, `LegendreP`, `HermiteH` and `LaguerreL` of an
  `Interval` give exact bounds where wolframscript has wider ones.
- `MoleculeValue[m, "MolecularFormula"]` orders the elements of compounds
  without carbon differently.
- `FindRoot` and `FindMinimum` show a start `-1/2` as `-2^(-1)` when they stay.
- `Cos[(h + Pi)/2 + x]` at `h == -1` and `Sin[Pi/2 + (x - 1)/2]` keep the
  argument with the other sign.
- `FullSimplify` factors `(4 - x^2)/(5 - 5 x)` and nests
  `1/(5 - 5 x + 5 x^2 - 5 x^12)` differently.
- `Fibonacci[1.5, 2.]` and `Fibonacci[1.5, Pi]` are off in the last digit;
  `Fibonacci[1.5, I]` and ``Fibonacci[1.5`20, x]`` stay, and a power with the
  exponent `-1. - 1. I` is not written as a denominator.
- `NIntegrate[1/Sqrt[x], {x, -1, 1}]` finds the value without `slwcon`.
- `NonlinearModelFit` reports no `nrlnum` for a model without numbers.
- `Sum` with an iterator that occurs twice reports `div` for the inner sum,
  and `Sum[1/2^Abs[k], {k, -Infinity, Infinity}]` stays.
- `Integrate[Sin[x] + 2. + 0. I, x]` and `Integrate[(2. + 0. I) Sin[x], x]` keep
  `0. I`, and the product `x^2 (1. + 0.5 I)` has the power first.
- `PolygonAngle` stays for polygons that cross themselves, takes a repeated
  vertex for one, and assumes the other orientation for symbolic vertices.
- `Dot` with a `PermutationMatrix`, `Drop` beyond a `SparseArray` and
  `DiscreteWaveletTransform` show their structured arguments expanded.
- `Exception[{"a", "b", I}]` reports no `untagged`.
- `LinearRecurrence` with an infinite kernel lacks `RecurrenceTable::excptn`.
- `NSolve` lists a root of a system once where wolframscript repeats it.
- `Exp[I, I]` and `Sqrt[2, 2]` within other calls report `argx` another number
  of times.
- `Solve[x^3 == 1, y, x]` lacks `fulldim`.
- `Quantile[HotellingTSquareDistribution[2, 5], 1/3]` keeps
  `InverseBetaRegularized` with whole parameters.
- `BooleanFunction[7, 2, {a, b}, "foo"]` stays with the converted form.
- `Resolve[ForAll[p, q, p || {a, b}]]` drops the list.
- `RollPitchYawAngles` of a machine matrix is off in the last digit.
- `HITSCentrality` is not implemented. In wolframscript the authorities add up
  to 1 and the hubs are the adjacency matrix times them, but graphs such as
  `{1 -> 2}` and `{1 -> 1, 1 -> 2}` have only zeros.

Found with seed 1140:

- `Factor` does not factor over a root (`Extension -> 2^(1/4)`).
- `Cancel` and `Together` with `Trig -> True` keep double angles apart
  (`Csc[2 x] Sec[2 x]`), and `(1 - Cos[x]^2)/Sin[x]` does not become `Sin[x]`.
- `Integrate` writes `1/(1 + x^8)`, `1/(1 + x^12)`, `1/(2 + x^6)` and
  `f'[x]/(1 + f[x]^6)` as a `RootSum`, leaves `1/(a^6 + x^6)`, and has
  `1/(1 - x^6)`, `x/(1 + x^6)`, `x^3/(1 + x^6)`, `ArcTan[x^2]`, `ArcTanh[x^3]`
  and `Cos[x]/(1 + Sin[x]^4)` as separate terms rather than over a common
  denominator.
- `Sum[x^n/n!, {n, 0, Infinity, s}]` is written over another denominator for
  `s` = 3 and stays a `HypergeometricPFQ` for 5.
- `D[x DiracDelta[x^2 - 4], x]` keeps the delta of a square, and a call of `D`
  that fails shows the factors beside a `DiracDelta` as they were.
- `Reduce` over the integers does not parametrize `y^2 == x^2`,
  `x^2 == 4 y^4` and `x^10 == y^2`, nor `y == x^5 && x > 2`;
  `Solve[y == x^5, {x, y}, Integers]` stays.
- `Reduce[x^2.5 == x, x]` lacks `ratnz`, and
  `Solve[x^Sqrt[2] == x^2, x, Reals]` lists the root 0 once.
- `FullSimplify[a + g[1] g[2] + g[1] g[3]]` does not take out `g[1]`
  (`Simplify` does).
- `LogitModelFit`, `ProbitModelFit` and `LinearModelFit` with a scaled constant
  in the basis agree to about six digits only: wolframscript stops its
  iteration earlier.
- `NSolve` of an equation with radicals lists the roots in another order.
- `FindRoot[x == 1, {0.1, 0.2}]` names the equation instead of the difference in
  `nlnum1`, and `FindMaximum` of a list reports no `nrnum`.
- `WaveletPhi[BiorthogonalSplineWavelet[2, 2], 0.5, "Dual"]` has another value.
- `Tabular` with columns that are no rows gives the `Failure` without `rlist`.
- `Together[(a - a^2)/(1 - a^2)^2/36 q + q^3 a/(1 - a^2)]` multiplies out the
  numerator.
- `ToString[Derivative[1, 0][f][x, y]]` is not set with raised orders.
- `Series[QPochhammer[a, q, 2], {q, 0, 2}]` expands its coefficients.

Found with seed 1141:

- `RealDigits` of arbitrary-precision numbers in bases other than 10 differs
  in the last digit or the number of digits (`RealDigits[N[1/3, 20], 3]` has
  one digit less in wolframscript).
- `FindMinimum`, `FindArgMin` and `FindMinValue` of functions that decrease
  forever stop earlier and without `::cvmit` (`FindMinimum[1/x, {x, 1}]`).
- `Round` and `Floor` of a call with a wrong number of arguments and numeric
  arguments report `::meprec` in wolframscript (`Round[Gamma[1, 2, 3, 4]]`).
- `TrigFactor` leaves sums of a function and a reciprocal or quotient in
  different variables alone (`TrigFactor[Sinh[x] + Tanh[y]]`).
- `Eigenvalues` of 3x3 matrices with square roots are not given as `Root`
  objects (`Eigenvalues[{{Sqrt[2], 1, 0}, {1, 0, 1}, {0, 1, 1}}]`).
- `Solve` with `MaxRoots -> n` does not pick members of a periodic family
  (`Solve[E^x == 2, x, MaxRoots -> 1]`), nor report `::mrpar` for symbolic
  parameters.
- `Solve[x^2.5 + x == 3, x]` stays unevaluated, `NSolve[x^2.5 == 3, x]` finds
  the real root only, and `Solve[x^2.5 == a, x]` shows the exponent `0.4`
  instead of an arbitrary-precision number.
- `Solve[(x + 1)^2. == 3, x]` differs in the last digit.
- `Map` over a call with a wrong number of arguments reports the count once,
  wolframscript twice (`Map[f, InverseCDF[{1, 2}, 1/5, {1}]]`).

Found with seed 1142:

- `Integrate`, `Limit`, `MinLimit`, `MaxLimit` and `Arg` of calls with a wrong
  number of arguments repeat the message another number of times, and
  wolframscript integrates some of them as if the last arguments were absent
  (`Integrate[Sin[x, x] Cos[x], x]` is `Sin[x]^2/2`).
- `Solve[(a + y)^5 == v, y]` is written with `Root` objects in wolframscript,
  and `Solve[(a + y)^6 == v, y]` with nested radicals.
- `Derivative[-n]` of `Log`, `ArcSin` and `ArcTan` has another form.
- `Fit` differs in the last digits for exact fits (`Fit[{1, 2}, {1, x}, x]`),
  as do `NevilleThetaC` and its kin for parameters outside of 0 to 1 and
  `WhittakerW` of negative numbers (from the tenth digit on).
- `Part` of a `CauchyMatrix` beyond its end shows the entries in the message.
- `Solve` without variables does not solve for the argument of `Gamma`,
  `Prime` and `Zeta`, nor report `::nsmet` for `Mod[z, 3] == 1`;
  `Solve[f[z] == 3 && z == 2]` lacks `::incnst`, and `Reduce` of it does not
  insert `z`.
- `Solve[f[x]^(-1/2) == a, x]` reports `::nongen` too, and
  `Solve[1/f[x]^2 + 1 == a, x]` has another form.
- `InverseLaplaceTransform` over polynomials of degree 3 and more is a sum over
  the roots, with waves for conjugate ones, where wolframscript puts all terms
  over a common denominator (`InverseLaplaceTransform[1/(s^3 + 2), s, t]`).
- `SavitzkyGolayMatrix` with an order beyond the window has noise instead of
  zeros, and `SavitzkyGolayMatrix[{2}, 2, 5]` stays.
- `Format[expr]` is no object that holds its argument (`Head[Format[x^2]]`).
- `DSolveValue[y[x]^2 == 4, y[x, x], x]` and
  `NDSolve[y'[x] == 4, y[x, x], {x, 0, 1}]` lack their messages.
- `FactorialMoment[LaplaceDistribution[m, s], 4]` has other groups of terms.
- `Simplify` keeps the order of repeated conditions
  (`Simplify[x > 0 && x > 0 && y < 1]`), and does not compare bounds that are
  no numbers (`Simplify[a > b || a > b + 1]`).
- `Apart` with a `Modulus` and repeated factors reduces some numerators over
  powers altogether (`Apart[1/((x + 1)^2 (x + 3)^2), Modulus -> 7]` starts with
  `2/(1 + x)^2`, Woxi has `1/(4*(1 + x)^2)`).
- `ConstantArray[<|1 -> 2|>, a]` does not multiply the values.
- `Part` with several positions, of which the first does not exist, repeats
  `::partw`.

Found with seed 1143:

- A pattern after a colon that follows anything but a symbol (`2 : _`,
  `f[x] : _`, `(a) : _ : 2`) is a syntax error in `wolframscript` and an
  `Optional` in Woxi.
- The parts in `Abs[1 + I Sin[1, 2]]` and `Arg[2 + 3 Sin[1, 2]]` stay
  `Re[I*Sin[1, 2]]` and `Re[3*Sin[1, 2]]`; Woxi takes out the factors.
- `Convolve` of `1/(1 + x^2)` with `1/(4 + x^2)`, and of `1/(4 + x^2)` with
  itself, is mathematically wrong in `wolframscript` (`Pi/(32 + 2*y^2)` for the
  second); Woxi gives the right `Pi/(16 + y^2)`. Irrational widths, `x/(1 + x^2)`
  and symbolic centers stay calls in Woxi.
- `Solve[x^10 + x^5 + 1 == 0, x]` gives powers of -1; Woxi factors the
  polynomial first and returns `Root` objects.
- `Roots` of a quadratic in `x^3` lists the roots in another order than `Solve`.
- `Map` of a `Function` with an unknown attribute reports it for every element.
- `FindShortestCurve` on an arc of a circle stays a call.
- `InverseZTransform` of expressions with `Infinity` gives `Indeterminate`.
- `Moment[data, 0]` of numbers with a precision is `1.` with that precision; it
  is `1` in Woxi.
- In sums, `__` comes before calls such as `Hold["q"]`, and `2^x` before a
  string.
- `Unset` of a call of a protected symbol applied again (`Missing["a"][2] =.`)
  is not reported.

Found with seed 1144:

- `CDF[CoxianDistribution[{1/2, 1/3}, {2, 2, 3}], x]` with partly repeated
  rates stays in Woxi.
- Derivatives of calls that stay after a message about their size
  (`D[DiagonalMatrix[-4], x]`, `D[IdentityMatrix[-4], x]`,
  `D[Inverse[{{1, 2}}], x]`) are 0; wolframscript keeps the derivative or
  answers with a `SymbolicZerosArray`.
- The last digits of `EigenvectorCentrality` and of `Sqrt[2] Sqrt[1. + I]`
  differ.
- `Drop[e, 2, 2, 4]` with a level that runs out has no `Drop::drop`.
- Definite integrals of `x ArcSinh[x]` and `x ArcCosh[x]` come as a sum of
  terms, not over a common denominator; `x ArcSin[x] + Sqrt[1 - x^2]` keeps
  the `ArcTan[x/Sqrt[1 - x^2]]` that is `ArcSin[x]`.
- `InverseLaplaceTransform[E^(a/s)/s^(5/2), s, t]` and higher half-integer
  orders stay.
- `NMinimize[{x^2, x > 1 || y > 2}, x]` has no `NMinimize::bcons` about the
  alternative without a variable.
- `NSolve[x^2 - 3 == 0, x, y]` gives the roots in ascending order;
  wolframscript puts the positive one first.
- `PolynomialExtendedGCD[a x + 2, x + 2, x]` divides the 2 out of
  `a/(-2 + 2*a)`.
- `ShearingMatrix` and `ShearingTransform` with arbitrary-precision numbers
  give machine or exact entries.
- `Solve` of a shifted power with a symbol (`(x - 1)^4 == a`, expanded) stays,
  and that of degree 6 gives `Root` objects of the whole polynomial.
- `Solve[Re[x + I] == 2, x, Reals]` does not see that `x` is real.
- `2^x (1 + I)^x` does not become `(2 + 2*I)^x`, and
  `Together[1 + Sqrt[1/2 + I/2]]` is over 2 instead of `Sqrt[2]`.
- `ToString[Derivative[n][u][x]]` with a symbolic order is on one line.

Found with seed 1145:

- Under a false assumption, `Simplify` takes every condition for true:
  `Simplify[Sqrt[x^2], False]` is `x`, `Simplify[x == 2, False]` is `True` and
  `Simplify[Sign[x], False]` is 1. Woxi leaves these.
- `Simplify[1 - 3/(5 (x - 1))]` moves the sign into the denominator,
  `1 + 3/(5 - 5*x)`.
- `Integrate[(2 x + 3)/(2 x + 1), x]` and other quotients of linear
  polynomials: which constants wolframscript keeps in the result
  (`x + Log[1 + 2*x]`, but `9/2 + 3*x - 2*Log[3 + 2*x]`) follows no rule found.
- `Integrate[x^(-3), {x, 1, f[y]}]` is a `ConditionalExpression` for bounds that
  are calls.
- `PolyLog[n, p, z]` with a positive `n` for `|z| >= 1` or an exact `z` stays;
  `PolyLog[1, 2, 1/2]` is `-1/6*Log[2]^3 + Zeta[3]/8`.
- `PseudoInverse` of matrices with radicals: the sign of the common denominator,
  and complex entries.
- `DSolve[x y == Integrate[pot[x, y], x], pot, {x, y}]` (the unknown inside an
  integral) gives `{}`.
- `Root` numbers the roots with one real part in pairs of conjugates. Which pair
  comes first depends on wolframscript's root isolation for degree 6 and up:
  `Root[1 + 9 #^2 + 6 #^4 + #^6 &, 1]` is the one furthest from the axis,
  `Root[2 + 9 #^2 + 7 #^4 + #^6 &, 1]` the nearest.
- `ToNumberField[a]` for `Cos[Pi/9]` and the like, which wolframscript puts in the
  field of a root of unity.
- `Solve` of an inexact equation with an inequality solves for the first
  variable with conditions: `Solve[{x + 2 y == 0.5, x > 0}, {x, y}]`.
- `ToExpression::sntx` for text with an unmatched `|>`, `]` or `}`.

Found with seed 1146:

- `MatrixPower[m, n]` with a symbolic `n` keeps the eigenvalues over their
  denominator, `((3 - Sqrt[181])/3)^n`, and products of conjugate factors in the
  entries off the diagonal.
- `Integrate[E^(3 x) Cot[x], x]` and `Integrate[E^x Tan[x], x]` are in
  `Hypergeometric2F1`.
- `Limit[x^(a - b), x -> Infinity]` is given for `a - b > 0` and
  `Limit[x^(3 - 2 a), x -> Infinity]` for `a > 3/2`: which of the two cases
  wolframscript picks follows no rule found.
- `Sum[1/(n^2 + 1), {n, 1, m}]` (complex places) and `Sum[1/(n^2 - a), {n, 1, m}]`
  stay instead of giving `PolyGamma`.
- `BezierFunction` differs in the last digit for some parameters.
- `CellularAutomaton[{{1}, {}}, …]` takes `{1}` for a function.
- `Derivative[-1][Log]` is `-#1 + Log[#1]*#1 &`, and the order of held factors in
  `Derivative[-1, 1][#1^2 #2^3 &]`.
- `NSolve[f'[t] == 1, t]` inverts the derivative.
- `N` of an open integral to a given precision does not become `NIntegrate`.
- The order of `x_ + y_.` puts the optional pattern first.
- `ShortestCurveDistance` of an arc of a circle.
- `HazardFunction[dist][x]` and `SurvivalFunction[dist][x]` with an invalid
  parameter report once instead of twice.
- `AssessmentFunction[…]` applied to several values gives a `Failure`.
- `f[a_:(1 + 1)] := …` stores the default evaluated, `f[a_:2]`.
- `a_:b ~~ c` parses as `(a_:b) ~~ c`.

Found with seed 1147:

- `PeakDetect[list, sigma]` with a scale above zero follows a scale-space
  tracking that differs at the ends of the list.
- `NIntegrate` over an infinite range from a complex number is precise to about
  ten digits; `Sin[x]/x` and functions with a pole between the path and the
  real line stay.
- `NIntegrate[E^(-x), {x, 0, Infinity}]` is off by `10^-10`.
- `Integrate` of an inexact quotient: a polynomial part has the coefficient
  `1.`, and logarithms of the factors of a quadratic combine.
- `Integrate[x/(x^6 + 2), x]` and `Integrate[x/(x^6 - 1), x]` have one common
  denominator.
- `Integrate` with `Infinity` among the coefficients,
  `Integrate[1/(4 + Infinity x), x]`.
- `HarmonicNumber[Infinity, -2]` reports `Infinity::indet`.
- `Solve[{x == 2, f[x] == 4}, x]` reports `Solve::incnst` and `Solve::ifun`.
- `FindInstance[x + f[1] == 2, {x, f[1]}]` takes the call for an unknown.
- `NSolve[Tan[x] == 2, x]` keeps a factor `1.` in front of the sum, and
  `NSolve[Sin[x] == 1/3, x]` lists the roots near zero.
- `RSolve` of `x[n + 1] == x[n]^2`, and of the logistic map with a start at a
  symbolic index or at `1/2`.
- `Limit[Sort[x], x -> 0]`, `Limit[Reverse[x], x -> 0]` and the like are `0`,
  `Limit[First[x], x -> 0]` is `1`.
- `SeriesCoefficient[E^(1/x), {x, 0, -2}]` at an essential singularity.
- `LaplaceTransform[x^2 + 1, x^2, t]` reports `FunctionPeriod::isvar`.
- `D[DirichletTransform[a[n], n, s], s]`.
- `AbsoluteCorrelationFunction` and `PartialCorrelationFunction` of vector and
  complex data.
- `Factor[1.5 Sqrt[x] + 1]` and `Factor[1.5 f[x]/x + 1]`.
- `FactorSquareFreeList[p, Modulus -> -3]` and `Modulus -> x`.
- `HypergeometricPFQ[{1/2, 2, a}, {3, d}, z]` lowers a parameter that an
  integer separates from a lower one.
- `Hypergeometric2F1[a, -2, c, x]` is one fraction.
- `MusicChord["C", 0]`.
- `NDEigenvalues` with a negative number of values, the largest ones.
- `ToString[x DirectedEdge[1, 2], InputForm]` writes the edge as a call.
- Held `Assert[(-1/2) + 2 == 3]` shows `-2^(-1)`.
- `(x -> 1) + (x -> -Sqrt[7])` orders the rules by their values, integers
  first.
- `Maximize[{x^3 - x, x^12 <= 4}, x]` gives `-(1/Sqrt[3])`.

Found with seed 1148:

- `Factor` with a radical and `I`: `Factor[(x - I Sqrt[2])^3]` is
  `I*(Sqrt[2] + I*x)^3`, `Factor[(x - Sqrt[2])^3 (x - I)]`.
- `Factor` of an expanded polynomial over its radicals:
  `Factor[(x - Sqrt[2])^10 + 1]`, `Factor[(x - Sqrt[2])^3 + (x - Sqrt[2])^2]`.
- `Factor[a Sqrt[2] + b Sqrt[6]]` and `Factor[2 + 2 Sqrt[2]]` take the common
  number out; `FactorList[x^2 - 2 Sqrt[2] x + 2]` starts with `{-1, 1}`.
- `Factor[(x - GoldenRatio)^3]` is `-(GoldenRatio - x)^3`.
- `Factor[I (x - 3 I) (x - I) (x + 1)]` gives the unit to the smaller root.
- `Factor[x^6 + 1 + 0. I]` has six linear factors.
- `TrigFactor[Tan[x]^2 + 1 + I]`.
- Integrals over distinct Gaussian roots, `Integrate[1/((x - I) (x - 2 I)), x]`,
  are written with `ArcTan` and real logarithms.
- `Integrate[x^(1/3) (1 - x)^(1/4), {x, 0, 1}]` has `Gamma[-1/4]`.
- Derivatives of pure functions with roots keep the steps of the chain rule:
  `(#^(2/3) &)'` is `2/(3*#1^(1/3))*1 &`.
- `PDF[MeixnerDistribution[1, 0, 0, 1], 2]` is `4*Csch[2*Pi]`; its `CDF`,
  `SurvivalFunction` and `HazardFunction` at machine numbers.
- `Quantile[CensoredDistribution[{1, 3}, dist], q]` is a `Piecewise`.
- `Adjugate` of machine numbers differs in the last digits.
- `Convergents[{1, {2, 3}}]` is `{1, 3/2, (-1 + Sqrt[15])/2}`.
- `ArcLength[{3 Cos[t], 3 Sin[t]}, {f[t], 0, Pi}]` is 0.
- `PositionSmallest` and `PositionLargest` of complex numbers with a count
  compare them, with `Less::nord`.
- `FindRoot[x == 1, {3, 0}]` reports the difference of the sides.
- `FindInstance` picks other solutions for `{a, b, b}`.
- `Reduce` with indexed variables and `{}`, `Reduce[z == 2 || x == 1, {}]`
  orders by variable, `Reduce[x^2 != 2.5, x]`, and
  `Reduce[x^2 == 2.5 || x == 1, x]` orders exact and machine numbers together.
- `Reduce[x + y == 2.5 && z == 1, {x, z}]` is `x == 2.5 - 1.*y && z == 1`.
- `Solve[y > z, x]` names `z ∈ Reals && y > z`; `Solve[y != 3, x]` gives
  `{{}}` with `Solve::fulldim`.
- `RSolve` of a first-order recurrence with a rational ratio and a value away
  from 0 has another form.
- `RSolve[a[n + 1, m] == c a[n, m], a[n, n], {n, m}]` has `RSolve::ivar2`.
- `TemplateApply["ab", {10}, x]` holds the `TemplateObject`; `TimeSeries` and
  `EventSeries` with times that are no numbers have `::numdate` and `::tsconv`.
- `SeriesCoefficient[Limit[Sin[x], {x, 0, 10}], {x, 12, 2}]` stays.
- `Series[x Cos[x, 1], {x, 0, 2}]` leaves the wrong call in front.

Found with seed 1149:

- `Solve` of transcendental systems does not report `Solve::incnst` and
  `Solve::ifun`: `Solve[{t == p^I, p == 3}, {t, p}]`.
- `InverseLaplaceTransform[1/Sqrt[s^3 + 1], s, 2]` is a
  `HypergeometricPFQ` in Wolfram, and a transform without closed form is
  computed numerically at a machine number.
- `Integrate` over a range with symbolic or complex ends, or of `Re` and
  `Im` of more than the variable, stays: `Integrate[Re[x], {x, 0, a}]` is
  `(a*Re[a])/2`, `Integrate[Re[x y], {x, 0, 1}]` is `Re[y]/2`.
- `D[x DiracDelta[x - 5], {x, a}]` is
  `5*Derivative[a][DiracDelta][-5 + x]`.
- `D[Integrate[f[x], {x, 0, 1}, x], x]` is 0, and the derivative of an
  integral over several invalid specifications nests one `Integrate` per
  specification.
- `AsymptoticLessEqual[0, 3, x -> Infinity]` also reports `Divide::infy`.
- `HilbertCurve` of orders 20 to 31 reports `General::nomem`.
- `FunctionRange[a x^2, x, y]` with a symbolic coefficient stays.
- `CellularAutomaton[<|"RuleNumber" -> 30, "Dimension" -> 2|>, …]` stays.
- `HazardFunction` of an `EmpiricalDistribution` at a symbol stays.
- `PolyhedronData["Cube", "Volume", "Description"]` is `"volume"`.
- `NumberForm` of a `BaseForm` with a `NumberFormat` stays.
- A complex machine number to a huge power does not report
  `General::munfl`.

Found with seed 1150:

- `Integrate[-1/(10 - 4 x), x]` keeps `Log[10 - 4*x]` in Wolfram, and
  `Integrate[1/(4 x - 10), {x, 3, 4}]` is `Log[3]/4`.
- `Sum[1/n^3, {n, 7/3, Infinity}]` and the other sums from thirds and
  quarters are in `Zeta[3]` and `Pi^3`; here they are `PolyGamma[2, 7/3]`.
- `LaplaceTransform` of `Tanh[t]^2`, `Tanh[a t + b]`, `E^(-t) Tanh[t]`,
  `t Sech[t]` and `Coth[t] - 1/t` stays.
- `MeijerG[{{c, d}, {}}, {{a, b}, {}}, z]` with two series of residues stays.
- `Simplify[u^2 f[u] - 4 u g[u] + u^2 g[u] + 4 h]` is
  `4*h + u^2*f[u] + (-4 + u)*u*g[u]`.
- `Minimize[{x, k >= 1 && x > 0}, x]`, a bound that is not attained under a
  condition on a parameter, stays.
- `Solve[Integrate[x, {x, 2}] == 0, x]` is `{{}}`.
- `NumberFieldSignature` of a `Root` with a second argument stays.
- `TrigReduce` and `TrigExpand` do not check options that are no rules for a
  name (`TrigReduce::optrs`).
- `SequenceForm` in `InputForm` shows its strings in quotes.
- `(-1/2)^2 &` is `(-2^(-1))^2 &` in `InputForm`.
- `PolynomialReduce` does not bring quotients over symbolic denominators.
- `Max[Overflow[], 1]` does not report `Max::nord`.
- `ToString[HoldForm[(a - b) - c]]` and `ToString[HoldForm[a + (b + c)]]`
  drop the written parentheses.

Found with seed 1151:

- `Range[4][[2, 1]]` reports `Part::partd1` (packed arrays), a plain list `Part::partd`.
- `Part` of a `SparseArray` with an invalid span keeps the array and reports it once sparse and once dense.
- Messages show `FullForm[a]`, `InputForm[a]` and `OutputForm[a]` as their content: `Tally[FullForm[a]]`.
- `TrigFactor` of sums of multiple angles (`Sin[2 x] + Sin[4 x]`, `1 + Sin[3 x]`) and of hyperbolic functions of numbers, in `E`: `TrigFactor[Sinh[2]]`.
- `Reduce[Exp[2/x] == 1, x]` lists the family with `1 + 2*C[1] != 0` first; the conditions of `Reduce[Exp[-1/x] == 2, x]` and `Reduce[2^(1/x) == 3, x]` are `2*Pi*C[1] + I*Log[2] != 0` and `(2*I)*Pi*C[1] + Log[3] != 0`.
- `Reduce[Exp[Sqrt[x]] == 2, x]` keeps the condition on the root with `Reduce::useq`.
- `Integrate` of calls with a wrong number of arguments drops the surplus ones for some functions: `Integrate[SinIntegral[x, x], x]` is `Cos[x] + x*SinIntegral[x]`. The messages are counted differently too.
- `Integrate[Log[Tan[x]], {x, 0, Pi/3}]` in `PolyLog`.
- `Integrate[E^(-x^(1/3)), x]` is `(-6 - 6*x^(1/3) - 3*x^(2/3))/E^x^(1/3)`.
- `Series[Gamma[x + 1], {x, Infinity, 1}]` and that of `Gamma[2 x]/Gamma[x]` as `E^SeriesData[...]*SeriesData[...]`.
- `Simplify[y + (1 - Cos[x])/2]` is `1/2 + y - Cos[x]/2`; `Simplify[(a + a*Cos[x])/2]` is `a*Cos[x/2]^2`.
- `FindMinimum[x^2, {x, 1, 2, 4}]` ends just inside its region (`4.000000016717619`).
- `GraphData` has complete graphs of up to about 30 vertices, and no cycles, paths, stars or wheels of 60.
- `{1, 2, 3} /. {Longest[], y__} -> {y}` reports `Longest::argt`.
- `Graph[{}, {, }]` is a graph without edges.
- `Floor[1 + Sin[1, 2]]` stays whole.
- `Function::flpar` is repeated for every application of the function.
- `AssessmentFunction` with surplus arguments gives `Missing["NotAvailable", "AnswerCorrect"]`.
- `ComplexExpand[BesselJ[0, (x + I*y)^2]]` is split into `Re` and `Im`.
- `DistributionParameterQ[NormalDistribution[3]]` stays unevaluated.
- The last digits of `NRoots[x^3 - 2 == 0, x, 20]`; `NRoots[x^2 == 2, y]` reports `NRoots::nnumeq`.
- A number with a broken exponent, `1.*^(-1)`, is a syntax error.

Found with seed 1152:

- `Product[(k - 1)*(k + Pi)/k^2, {k, 2, n}]` is
  `Gamma[1 + n + Pi]/(n^2*(1 + Pi)*Gamma[n]*Gamma[1 + Pi])` in Wolfram; Woxi
  keeps `Gamma[1 + n]^2` and `Gamma[2 + Pi]`.
- `MeijerG[{{}, {}}, {{a}, {b, b}}, z]` has no form with
  `HypergeometricPFQRegularized` in Woxi, and
  `HypergeometricPFQ[{3/2}, {2}, z]` is not written with `BesselI`.
- `MatrixExp[{{1, 2}, {3, 4}}, Parameter -> t]` has the exponents multiplied
  out in Wolfram (`E^((5*t)/2 - (Sqrt[33]*t)/2)`).
- `Solve[Cos[x] == 1/2 && 0 < x < a, x]` gives the families with their
  conditions in Wolfram and `{}` in Woxi (`Reduce` has them).
- `Reduce[Cos[x] == b && 0 < x < a, x]` is not solved.
- `Reduce[x^2 == 1 && y == 2, {y, x}]` is multiplied out to
  `(y == 2 && x == -1) || (y == 2 && x == 1)` in Wolfram.
- `Derivative[1][EllipticK]` has the factors `EllipticK[#1]*(1 - #1)` in
  Wolfram.
- `NIntegrate` holds its iterator: `NIntegrate[Sin[x], {2^3, -1, 1}]` reports
  `NIntegrate::write` for `2^3`.
- `PiecewiseExpand[2 + Max[x, 2]]` takes the sum apart in Wolfram, and
  `PiecewiseExpand[Max[Abs[x], 1], Element[x, Reals]]` splits `Abs` as well.
- `Resolve[Exists[x, x^2 == 1.5 a], Reals]` is `-a <= 0` in Wolfram.
- `Limit[a*Sin[x] + Cos[x^2], x -> Infinity]` is a conditional interval.
- `Accumulate[Level[{a, b}, x]]` reports the level only once in Wolfram.

Found with seed 1153:

- `Hold[Rational[1, 2]]` keeps the call `Rational[1, 2]` in Wolfram; Woxi
  prints `Hold[1/2]`, as both are stored the same way.
- `Integrate[Csc[5 x, 5 x], x]` uses the first argument of a function called
  with too many (`-1/5*ArcTanh[Cos[5*x]]`), and
  `Limit[Sqrt[x^2 - 2 x, x^2 - 2 x + n]/(x - 1), x -> 1, Direction -> "FromAbove"]`
  gives `DirectedInfinity[Sqrt[-1, -1 + n]]`; Woxi keeps such calls.
- `Simplify[3/100 + x/2 + y/2]` is `(3 + 50*x + 50*y)/100`; Woxi finds the
  shorter `3/100 + (x + y)/2`.
- `Root[-Sqrt[2] #^5 + # + 1 &, 1]` becomes a root of a tower of polynomials.
- A value put in place of the parameter of a pure function, as in
  `f[x_] := Function[x, x + 1]; f[3]`, gives `Function[3, 3 + 1]` with
  `Function::flpar`; Woxi keeps the parameter.
- `Dataset[{1, 2}][[3]]` is a `Failure` object, as is `EventSeriesLookup` at a
  time that is no date (with `EventSeriesLookup::tstamp`).
- Messages show a `Dispatch` with the number of its rules: `Dispatch[<2>]`.
- `GroupElements[AbelianGroup[{0, 2}]]` gives an order of 0 no point.
- `FactorTerms[2 Sqrt[2] x - 4 x^2, x]` takes out `-2`; Woxi takes out `2`.
- `Simplify[1/2 - 3/(4 E)]` stays as it is; Woxi combines it to
  `(-3 + 2*E)/(4*E)`.

Found with seeds 1154 and 1155:

- `Cancel[(x^2 - 2)/(x - Sqrt[2])]` is `(2 - x^2)/(Sqrt[2] - x)` in
  wolframscript; Woxi makes the leading coefficient of the denominator positive.
- `DiscreteAsymptotic[n/(0.5 + n), n -> Infinity]` is `1 - 0.5/n`; with machine
  numbers wolframscript gives more terms than the leading one.
- `InverseLaplaceTransform[1/(s (s + 2) (s + 3)), s, 1]` is
  `(2 - 3*E + E^3)/(6*E^3)`; Woxi factors the numerator.
- `Product[-x r^k, {k, 1, Infinity}]` reports `Product::div`.
- `Simplify[2 x/7 - 2 Cos[y]]` is `(2*(x - 7*Cos[y]))/7`.
- `Simplify[Sqrt[x^2], a && !a]` is `x`: everything follows from a
  contradiction.
- `Sum[Binomial[n, k], {k, 6, n}]` is written as a multiple of
  `Binomial[n, 6]`, from `k = 11` on with `Hypergeometric2F1`.
- `Sum[k^i, {i, a, 0, -q}]` has a closed form with `Floor[a/q]`.
- `Integrate[x^-3, {x, c, Infinity}]` is a `ConditionalExpression`
  (`Im[c] != 0 || Re[c] > 0`).
- `Integrate[BetaRegularized[x, a, b], x]` stays unevaluated in Woxi.
- `Minimize[{x^2 + y^2, x + y == Sqrt[2]}, {x, y}]` gives `y -> 1/Sqrt[2]`;
  Woxi leaves `-(1/Sqrt[2]) + Sqrt[2]`. Values of an objective with roots are
  expanded (`11 + 1/Sqrt[2] - 3*Sqrt[2]`).
- `CDF[TsallisQGaussianDistribution[0, 1, 2.5], 1.]` stays unevaluated in Woxi.
- `Solve[Abs[x, x] > 1, x]` and `Solve[Arg[x] <= 2, x, Integers]` report
  `Solve::nsmet`; Woxi reports `naqs` and `fulldim`.
- `Reduce[Exists[{x, y}, x^2 + y^3 <= 1 && x - y >= 12], a]` is `True`; Woxi
  has no quantifier elimination for cubics in two variables.
- `Series[Limit[E^x, {x, 0, 4}], {x, 0, 2}]` stays unevaluated.
- `2*Colon[a]` is written `2*(Colon[a])`.
- `MaxDetect` of an array with three levels works on volumes.
- `StringTake["hello", {1 ;; 10}]` reports each span of the list.
- `NIntegrate` over infinite ranges differs from wolframscript in the last
  digits it does not guarantee (`-1.0000000000532958` for `E^-x` from
  `Infinity` to 0).
- `FindDistribution` is not implemented, so its `wrgfmt` message is missing too.

Found with seed 1156:

- `FindIntegerNullVector[{2, 3 I}]` is `{3*I, -2}`; among the associates of a
  Gaussian relation Woxi picks another unit.
- `FindMinimum[(x - 3)^4, {x, 0}, MaxIterations -> 3]` reports
  `FindMinimum::cvmit` and returns the point its quasi-Newton steps reached.
- `DiscreteAsymptotic[Sin[n], n -> Infinity]` is written with powers of
  `(Cos[1/2] + I*Sin[1/2])/(Cos[1/2] - I*Sin[1/2])`, and
  `DiscreteAsymptotic[Zeta[2, n], n -> Infinity]` is `1/n`.
- `FourierSinCoefficient[t^4, t, n]` is written without a common factor
  (`(48 - 48*(-1)^n + …)/(n^5*Pi)`), that of `t^6` with one.
- `Interpolation[{{1, a}, {2, b}, {3, c}}][3/2]` is given in Newton's form
  (`b + (a - b + (-a + b + (a - c)/2)/2)/2`).
- `BooleanFunction[7, 2, {a}]` is
  `BooleanConvert[BooleanFunction["BDD" -> {…}][a]]`.
- `Sum[k, {k, 1, 3}, k]` is 4 and `Product[k, {k, 1, 3}, k]` is 2; Woxi leaves
  `Sum[1, 1] + …`.
- `Sum[1/k!, {k, -1/7, Infinity}]` is `E - (E*Gamma[-1/7, 1])/Gamma[-1/7]`.
- `Play[Sin[t], {z, 0, 1}]` stays unevaluated with `Sound::ssnm`.
- `MinValue[{x, x <= I}, x, Reals]` keeps its domain and reports
  `LessEqual::nord` twice.
- `MovingMap[Mean, {{1, 2}, {3, 4}, {5, 7}}, 1]` is `{{3, 4.}, {5, 7.}}`.
- `Series[Sqrt[x, x], {x, 1, 1}]` expands the call with too many arguments.
- `ArcLength[Disk[1]]` stays unevaluated; Woxi gives `Undefined`.
- `RankDecomposition[{{6, x}, {3, 11}}, Modulus -> 5]` works for polynomial
  entries.

Found with seed 1157:

- `Gamma[N[1/2, 20], 9]` stays unevaluated: no incomplete gamma function of
  arbitrary precision.
- `Sum[n, {n, 1, 10, n}]` is a formula with `Floor[9/n]`, while
  `Sum[1/n^2, {n, 1, Infinity, n}]` stays unevaluated.
- `Eliminate[{x + y == 3, x - y == 1}, a]` is `x == 1 + y && y == 1`; Woxi
  solves the first equation for `x`.
- `FindInstance[x > 5 && y < 3, {x, y}]` is `{{x -> 32, y -> -53}}`, and
  `FindInstance[x != 5, x]` is `{{x -> 0}}`: only the instances of one plain
  bound on one variable follow wolframscript.
- `InverseLaplaceTransform[1/(1 + a), x, 3 u]` is `DiracDelta[u]/(3 + 3*a)`.
- `Simplify[a^5 + 7 a b == a^2, a > 0]` divides by `a`.
- `Eigensystem[{{0, 1, 0}, {2, 0, 0}, {0, 0, 5}}]` has `-(1/Sqrt[2])` where
  Woxi leaves a quotient of sums with radicals.
- `KroneckerProduct` of an array of depth three with a vector.
- `MoleculeValue` messages show a molecule as `Molecule[<C2H6O>]`, and a list
  with an unknown property is rejected as a whole.
- `DSolve[{x'[t] == 1, x[0] == 2, x[1] == 3}, x[t], t]` is `{{x[t] -> 2 + t}}`.
- `Table[j, {i, 6}, {j, {1, 2}[[i]]}]` interleaves the messages of `Part` and
  `Table`.

Found with seed 1158:

- Interpolation tables hold exact irrational and symbolic values as machine numbers: `Interpolation[{2, Pi, 5, 11}, InterpolationOrder -> 1][3/2]` is `(2 - Pi)/2 + Pi` in wolframscript; second derivatives at exact arguments are machine numbers as well.
- `Simplify[x^2 - 1/x^2]` stays split instead of `(-1 + x^4)/x^2`, as does `x^2 + 4/x^2`.
- `PDF[MoyalDistribution[m, 1/2], x]` writes the factor `Sqrt[2/Pi]` as a quotient by `Sqrt[2*Pi]/2`.
- Roots of numbers in pure functions: `Function[x, 2^(-1/3) x]` prints `2^(-3^(-1))*x` instead of `x/2^3^(-1)`.
- `BooleanCountingFunction[{1, 2}, 1][a, b]` stays instead of giving `a`.
- `NumericArray` of a `SparseArray`, `ByteArray` or another `NumericArray` is not converted.
- `Sum` over a list with options reports `Sum::div` once instead of twice.

Found with seeds 1159 and 1160:

- `DiscreteAsymptotic[Binomial[3 n, n], n -> Infinity]` has `3^(1/2 + 3*n)` and `Sqrt[Pi]` as separate powers.
- `Integrate[Sqrt[1 + 4 t^2], {t, 0, 1}]` and lengths of parabolas are one fraction, `(2*Sqrt[5] + ArcSinh[2])/4`.
- `Integrate[Log[Sin[2 x]], {x, 0, Pi/2}]`, sums with such logarithms and `Log[a Sin[x]]` stay unevaluated.
- `Solve::ifun` is missing for equations between two square roots; `Solve[2 z == 4, x, Modulus -> 5]` reports `Solve::fdimc` and gives `{}`; with `MaxRoots` wolframscript picks other roots of `x^2 == 4` and `Sin[x] == 1/2`.
- `Product[j + 1, {j, 0.5, m}]` is a `Pochhammer`.
- `CircumscribedBall` of exact irrational points is exact in wolframscript.
- `SeriesCoefficient[(I + x)^5, {x, 0, n}]` has `I^(1 - n)` for `I^(5 - n)`.
- `SphericalHarmonicY[1, 1, t, 10]` keeps `Sqrt[3/Pi]/Sqrt[2]` apart at a numeric second angle.
- `InverseCDF` and `InverseSurvivalFunction` report an invalid parameter twice, `RootReduce[Root[f]]` an invalid root.
- `DifferenceDelta` of a built-in function with a wrong number of arguments stays unevaluated.
- `Interpolation` accepts a point without a value.
- `TransitiveClosureGraph[g, 5]` reports `nonopt` for a graph.

Found with seed 1161:

- `ListInterpolation` of a matrix with symbols fails; wolframscript keeps them in a nested form.
- `Integrate[Sqrt[4 - 1/x], x]` is `Sqrt[4 - x^(-1)]*x - ArcTanh[Sqrt[4 - x^(-1)]/2]/2`.
- `Series[n!, n -> Infinity]` is a product with an exponential of a series; series of `Abs`, `Sign`, `Mod` and `FractionalPart` keep the function around the series.
- `Sin[(1/3 + I) Pi]` is `Cosh[(1 + I/6)*Pi]`: only half-integer real parts are reduced.
- `InverseLaplaceTransform[9/(s (s + Pi)), s, t]` is one fraction, `(9*(1 - E^(-(Pi*t))))/Pi`.
- `Beta[2, 1/2, 3, 0.5]` is complex in wolframscript.
- `TriangleCenter[t, "Incenter"]` has its denominator rationalized.
- `FindMaximum[{f, cons}, {x, a, b}]` is not solved from two starting values.

Found with seed 1162:

- `DSolve::bvnul` is missing for `y[x] y'[x] == 2, y[0] == 3`.
- `DSolve[{y'[x] == x/y[x]^2, y[0] == a}, y[x], x]` lists the cube roots in the order of `Solve`, and `y'[x] == y[x]^3` keeps `1/Sqrt[(1 - 2*a^2*x)/a^2]`.
- `ListInterpolation` of a matrix with symbols fails; wolframscript keeps them in a nested form.
- `FunctionExpand` of `Sqrt[1 - 1/x^2]` is `Sqrt[(-1 + x)*(1 + x)]/Sqrt[x^2]`; multiples of `ArcSec[2 x]` stay.
- `GroebnerBasis[{1/x + y}, {x, y}]` is `{1 + x*y, x^(-1) + y}`.
- `Around` with a third argument (the systematic part) does not go through functions.
- `SeriesCoefficient[Cos[x^2], {x, 0, n}]`, `Log[1 + x^2]`, `1/(1 - x^3)` and `E^(a x^2)` for a symbolic `n`.
- `MittagLefflerE[3, 2, z]` is a sum of exponentials and sines of cube roots.
- `Product[2^k, {k, 1/2, n}]` is `2^((1 + 2*n)^2/8)`, and `Product[k/(k + 1), {k, 1/2, n}]` is `(2 + 2*n)^(-1)`.
- `Together[Sqrt[x^2 + 1/(1 + y)]]` leaves the fraction in the root, `Together[Sqrt[x/y + 1]]` does not.
- `Replace::opttf` is missing for `Heads -> 3`; `InputForm[2, Foo -> 3]` reports no option.
- `PDF[BenfordDistribution[b], 2]` is a `Piecewise` with the condition `2 < b`.
- `DownValues` of `f[_, _Integer]` and `f[{x__}, _]` keep the order of definition.
- `EmpiricalDistribution[{}]` is an empty distribution after `Power::infy`.

Found with seed 1163:

- `Product[k, {k, 2, m, s}]` writes `Pochhammer[(2 + s)/s, …]`, and `Sum[2^k, {k, 1, n, s}]` keeps `s*(1 + Floor[(-1 + n)/s])` in the exponent.
- `FourierSequenceTransform` of `KroneckerDelta[n, a]` and of sums of impulses at symbolic places.
- `Solve[Sqrt[x + a] + Sqrt[x - a] == I, x]` is `{{x -> (-1 - 4*a^2)/4}}` with `Solve::nongen`.
- `MandelbrotSetMemberQ[1, 1]` is `True` without a message and `[1, 2]` `False` with one.
- `Roots[x^2 + 1 == 0, x, 3]` lists `-I` first.
- `PeakDetect` with `Padding` at the scale 1 or without a scale.
- `PolynomialExtendedGCD` with `I` or other symbols under a `Modulus`.
- `FindHamiltonianCycle[PetersenGraph[5, 1]]` starts with another edge.
- `PDF[StableDistribution[1/2], x]` is a `Piecewise` of Fresnel integrals.
- `FindMinimum::dupv` and `FindMinValue::dupv` show the function as it was typed.
- `FindRoot[x^2 == 1, {x, 0}]` stays at the start with `FindRoot::jsing`; what is `False` from the start reports `FindRoot::nlnum`.
- `Sum::div` for terms with powers such as `n^I`.
- `FunctionRange` reports `nmet` for what it cannot find, and `FunctionRange[a x, x, y]` is `a != 0 || y == 0`.
- Integrals with `Sqrt[-x^2]`, such as `x/Sqrt[-x^2]`, are `-Sqrt[-x^2]`.

Found with seed 1164:

- `Sum[1/k^2, {k, Sqrt[2], Infinity}]` is `PolyGamma[1, Sqrt[2]]`, and `Sum[k/3^k, {k, Pi, Infinity}]` is factored.
- `SurfaceArea` and `Volume` of a triangle whose points have different lengths stay unevaluated.
- `RSolve[{a[n + 2] == a[n], a[1] == 1}, a, n]` keeps one constant.
- `1/DirectedInfinity[a, b]` is 0, and `DirectedInfinity[a, b]^2` has the direction squared.
- `TreeExpression[tree, "Atoms"]`; `MusicPitch::args` for strings that are no pitch; `RecurrenceTable::underdet`.
- `NumberFieldDiscriminant[10^(1/3)]` is `-300`.
- `Limit[a^x/x, x -> 0]` is `Indeterminate`.
- `ArcLength::bdpt` for a radius that is not positive in `"Polar"`.
- `Reduce` and `Solve` over `Integers` of two or more free parameters with bounds.
- `Reduce` over `Integers` with machine numbers rounds no bounds.
- `Solve[x^2 == a, x, PositiveReals]` is `{{x -> ConditionalExpression[Sqrt[a], a > 0]}}`; `Resolve` knows no domains of one sign.
- `Reduce[Tan[x] == 1 && x > 0, x, Reals]` is written with `-2*ArcTan[1 - Sqrt[2]] + 2*Pi*C[1]`.
- `LinearSolve` of rectangular machine matrices differs in the last digits.

Found with seed 1165:

- `Minimize[x^2, y, Integers]` picks an arbitrary integer (`{x^2, {y -> -24}}`) where the objective does not mention the variable.
- `FindShortestTour` with a distance function that is not symmetric picks another tour of the same length.
- `TotalVariationFilter` of lists gives other numbers.
- `Simplify[Sqrt[(3 + 2 x) (1 + 3 x)]]` multiplies the radicand out, and `Simplify[(3 + 11 x + 6 x^2)/(x + y)]` leaves the numerator.
- `D[x DiracDelta[x^2 - 1], x]` splits the impulse at the roots of its argument.
- `SolidAngle` of symbolic vectors; `Integrate[If[a x > 0, x, -x], {x, -1, 1}]` and conditions such as `Sin[x] > 0`.
- `Solve[{1, 2} == 3, x]` is `{}`.

Found with seed 1166:

- `InverseLaplaceTransform` of `s/(s^4 + 1)` and `1/(s^4 + 4)` is one product of complex exponentials.
- `PDF` and `CDF` outside of the domain are `0.` for some distributions with machine numbers (`GammaDistribution[2., 3]`), 0 for others (`ExponentialDistribution[2.]`).
- `Sum[4/2^i, {i, a, k}]` is `2^(3 - a) - 2^(2 - k)`, and `Sum[4/2^i, {i, 1, k - 1}]` is `4 - 2^(3 - k)`.
- `WeightedData[{1, 2, 3}]` is `WeightedData[Automatic, {{1, 2, 3}, {1, 1, 1}}]`.
- `Sin[Around[5, 0.1, "ab"]]` carries the name on.
- `DiscreteAsymptotic[ArcSech[3 n], n -> Infinity]` is `I/2*Pi`.
- `MoleculeValue::elmntav` is missing for properties that are no strings.
- `CholeskyDecomposition` with `TargetStructure -> "Structured"` is no `UpperTriangularMatrix`.
- `BooleanFunction[2, 3, {a, b}]` is a `BooleanConvert` of a decision diagram after `BooleanFunction::argrx`.

Found with seed 1167:

- `Insphere` of a triangle has the root of the longest side in all parts of its fractions.
- `AsymptoticSolve[x^2 + e x - 1 == 0, x, {e, 1, 2}]` has no roots in the denominators of its first order terms.
- `Normal` of a series around a number orders terms with sums of circular functions as coefficients in another way.
- `Series[Exp[x] Sin[x], {x, 1, 2}]` has `E*(Cos[1] + Sin[1])`, and `Series[Sin[x]/x, {x, 1/2, 1}]` has `2*(Cos[1/2] - 2*Sin[1/2])`.
- `Integrate[x^5/(1 - x^2), x]` and `Integrate[1/(x^3 (x^2 - 1)^2), x]` come out of a substitution; `Integrate[1/(x^2 - 1), {x, 2, 3}]` is `ArcTanh[2] - ArcTanh[3]`.
- `Integrate[x^2/((x + 1) (x + 3)), {x, 0, 1}]` takes the logarithm of 4 apart: `(2 - 17*Log[2] + 9*Log[3])/2`.
- `FindIndependentEdgeSet` picks another edge where several sets are as large.
- `DistanceMatrix[x, x]` is `{}`; `D[f[x, {}], x]` is `Derivative[1][f][x, {}]`.
- `Beta[1, 2, 0, 0]` is `-Infinity`, and `Beta[2, 3, 0, 3]` stays.
- `Derivative[1][{0, 0}]` is shown as `Derivative[1, {0, 0}]`.
- `ListCorrelate::depth` is missing for ragged kernels.
- `LaplaceTransform` of a sum with a derivative that `D` rejects is the sum of the transforms.
- `Length[PolyhedronData["Johnson", -6]]` is 3.

Found with seed 1168:

- `DSolve` of equations of third and higher order with machine numbers keeps exact rates and numbers its constants in another order; with initial conditions damped solutions are one product.
- `Refine[Abs[a b - 1], a > 1 && b > 1]` is `-1 + a*b`, and `Refine[Max[x, y, 3], x < y]` is `Max[3, y]`.
- `Simplify[Sqrt[(x - 3)^2], x < 1]` is `3 - x`, though `Abs[-3 + x]` stays.
- `Solve[Positive[x] || x == -1, x]` lists the component without a rule first.
- `BooleanFunction` objects are shown as `BooleanFunction[<2>]` in messages.
- `Interpolation` and `ListInterpolation` of exact values without a point are stored in another form.
- `Subsets[StableDistribution[0, a, b, m, s]]` evaluates the short distributions it builds.
- `Root::deg` names the contents of a wrapper: `5` for `TableForm[5]`.
- `LinearSolve[{{3, 8}}, Method -> "Cholesky"]` is a `LinearSolveFunction` after `LinearSolve::sqmat1`.
- `Volume[CapsuleShape[I]]` is computed with the complex radius.
- `Hold[Rational[1, 2]]` keeps the call; Woxi shows `Hold[1/2]`.
- `FactorList[Sin[x] + Sec[y], Trig -> True]` factors over half angles.
- `Integrate[1/(Sqrt[-1 + x^2]*Sqrt[8 - 4*x^2]), x]` is over the root of the product.
- `MusicDuration[1/8, {14, 17}]` is refused with `MusicDuration::pvinv2`.
- Quotients of polynomials in `FullSimplify` keep the expanded form where the nested one is as long.

Found with seed 2001:

- `Limit` of a call with too many arguments (`Limit[Sin[x, 2], x -> 0]`) stays unevaluated and reports the count at every step.
- `Not[a, b]` is a tautology test's `Not` of its first argument: `BooleanTable[Not[a, b]]` is `{True, False}`, and `Not::argx` comes once.
- `Integrate` of `Gamma` with a half-integer order is written with `Erf`, and from 0 on it has the condition `Re[a] > -1`.
- `Integrate[x Gamma[a, 1, x], x]` is `Gamma[2 + a, x]/2 + (x^2*Gamma[a, 1, x])/2`.
- `Reduce` over the integers parametrizes half-planes: `x + y > 2` and `x > 2 && y > x` are given with nonnegative `C[i]`.
- `Reduce[k^2 == 4, x, Integers]` names the free `x` and has `k == 2` first; alternatives are made disjoint: `(x <= 2 && y >= 5) || x >= 3`.
- `Reduce` over `PositiveIntegers` and `NonNegativeIntegers` gives long ranges as inequalities.
- `Refine[ArcTan[Tan[x]], x == 1]` is 1.

Found with seed 2002:

- `FrobeniusSolve` with a number of solutions picks others: the first of `FrobeniusSolve[{2, 3, 4}, 10, 1]` is `{5, 0, 0}`.
- `FindInstance` with a number of instances spreads them over a range of integers.
- `HypergeometricU` at numbers and sums is written with `BesselK`.
- `InverseLaplaceTransform` with a list as variable takes all but one factor out.
- `MaxValue::ivar` names the first part of a list; `NMaximize::lvar` is missing.
- `Solve[Exp[z] == 2 && Abs[z] < 7, z]` has the complex solutions too.
- `Together[1/x + 1/y, Modulus -> 3]` stays unevaluated in Woxi.
- `a x Series[1/x, {x, Infinity, 2}]` takes `a` into the coefficients, and `x Series[1/(x - 1), {x, 1, 2}]` is known one order further.

Found with seed 2003:

- A part of a `CauchyMatrix` that does not exist is reported for the structured array, which also stays in the result.
- `Hypergeometric1F1[4, 5, z]` has an unsimplified form.
- `Integrate[(x + b) E^(a x), x]` keeps `b + x` together, and `x^2 E^((a + b) x)` keeps `a + b`; `x^2 2^x` has `Log[4]` for `2 Log[2]`.
- `LaplaceTransform[x E^(x/a), x, s]` is `a^2/(-1 + a*s)^2`.
- `Less::nord` comes once for `Solve[Cos[x] == 0 && 0 < x < 2 Pi I, x]`, and not at all for `x > I Pi`.
- `NMinimize[{x^2, x > I}, x]` reports `NMinimize::bcons`.
- `Solve[x == 1 && I > 2, x]` reports `Solve::nric` for `And[I > 2]`.
- `Sum[x, -1/2]` and `Table[x, {-1/2, 3}]` show the variable as `-(1/2)`.
- `TautologyQ[a || Not[a, b]]` and `SatisfiableQ[a && Not[a, b]]` report `boolv`.
- `TrigReduce[Cos[x] Cosh[y]]` is `(Cos[x - I*y] + Cos[x + I*y])/2`.

Found with seed 2004:

- A subexpression that evaluates to itself is evaluated again on each pass of
  a loop in Woxi, so its message comes more than once:
  `Table[{k, Sin[1, 2]}, {k, 3}]`, `Map[Sin[1, 2] &, {1, 2}]`,
  `Sum[Sin[1, 2], {k, 3}]`, `Nest[Sin[1, 2] &, x, 3]`. (A whole body of
  `Table` or `Do` is evaluated once, as in wolframscript.)
- `Hold[Rational[9, 4] x]` shows the call as written in wolframscript and
  `Hold[(9*x)/4]` in Woxi, which reads such calls as numbers.
- `HarmonicNumber[2., -2.]` is `5. + 0.*I` in wolframscript.
- `Table[j, {x^2, 1, 0}]` is `{}` in wolframscript; Woxi reports the variable.
- `Series[Log[Sin[x]], {x, 10, 3}]` is a `Piecewise` of two branches in
  wolframscript.
- `Together[1/(x + 0.)]` is `1/x` in wolframscript and `1./x` in Woxi: a
  machine zero is only dropped at the top level.
- `(3 + E^Sin[2]) E^Sin[3]` has the power first in wolframscript.
- `EdgeList` of a graph from a sparse adjacency matrix is `{}` in
  wolframscript.

Found with seed 2005:

- `NSolve[GammaRegularized[2, 0, 3 x] == 0.5, x]` also lists complex roots.
- `HazardFunction[WignerSemicircleDistribution[a, r], x]` has a closed form.
- `Simplify[Pi - ArcTan[(-1 + Pi)/(1 + Pi)]]` is
  `Pi + ArcTan[(1 - Pi)/(1 + Pi)]`.
- `GradientFilter` takes a radius below `-1`, as if it were a positive one of
  another size (`GradientFilter[{1, 5, 2, 9}, -2]` is `{2., 0.5, 2., 3.5}`).
- `FindMinValue[x^2, {{0}}]` reports `nrlnum1`.
- `Grid[{{1, 2}}, 3]` is set as a grid by `ToString`.
- `ToString[Hold[-1/2]]` stacks the fraction.
- `Series[EllipticE[x], {x, 2, 2}]` and `EllipticK` on the branch cut are
  written with `Floor` and `Arg` terms; Woxi expands one side, and its
  coefficients grow so fast that order 12 does not finish.
- `Solve[Sqrt[x + a] + Sqrt[x - a] == 4, x]` reports `nongen`, and
  `Solve[Sqrt[x] + Sqrt[x + a] == 4, x]` gives `(-16 + a)^2/64` with it.
- `Solve[Piecewise[{{x - I, x > 0}}, x + 1] == 3, x]` says nothing about the
  complex comparison.
- `Molecule[{"C", "O"}, {Bond[{1, 2}]}]` is a molecule with a single bond.
- `GroebnerBasis[{1/a - x}, {x}]` takes `1/a` as a coefficient, and the
  elements with reciprocals of two variables come in another order.
- `AssessmentFunction` and `QuestionObject` are written out with their
  defaults (`AssessmentFunction[{3 -> True}][]`).
- `Quantile[EmpiricalDistribution[{1, 2}]]` is a pure function, and
  `HistogramDistribution` keeps exact numbers.
- `PadeApproximant[Abs[x], {x, 0, {1, 1}}]` reports `nser`.

Found with seed 2006:

- `:` after anything but a symbol or a pattern is a syntax error
  (`Hold[1:z]`, `Hold[f[x]:z]`, `Hold[(a):z]`); Woxi reads an `Optional`.
- A missing part specification is `Null` with a warning (`f[[1, ]]`).
- `TorusGraph[{3, a}]` has `3*a` vertices and `6*a` edges.
- The tag of an edge is kept by `GraphUnion`, `UndirectedGraph` and
  `NeighborhoodGraph`, and set over the arrow by `TeXForm` and `StandardForm`.
- `RomanNumeral` writes numbers from 5000 on with overscripts.
- `HypergeometricU[2, a, x]` and the integrals of `InverseGudermannian` have
  closed forms; `HarmonicNumber[n, n, -4]` is an `AlternatingHarmonicNumber`.
- `TrigExpand[Cos[3]^3 + x]` expands the cosine of a number beside a symbol.
- `Roots[(x - 2)^5 == 1, x]` solves the shifted power by radicals and lists
  the roots in the order of the arguments; `Solve[(x - Pi)^6 == 2, x]` nests
  the `Root` of the cubic in a square root.
- The conjugate roots of `Solve[y^3 == 0.3 a b, y]` come the other way round
  than with one parameter.
- `ToString[Hold[a <> b^c]]` needs no parentheses.
- `(2*I) = 3` names `I 2` in `Set::write`.
- `RandomVariate[UniformDistribution[{4}]]` is a number.
- `PDF` of a product at a machine number outside the support is `0.`.
- `AsymptoticIntegrate[Tan[x], x, {2 y, 0, 7}]` leaves an `Apart`.
- `ParallelTable` shows a later iterator as it is written.
- `Resolve[ForAll[{x, y}, x^2 + y^(5/2) + 1 > 0], Reals]` is `False`.
- `Rest[LinearGradientFilling[{Red, Green}]]` shows its defaults.
- `NIntegrate` of an integrand that stays symbolic reports `inumr` for
  several variables, too; `LinearProgramming` with a cost vector of another
  length reports `lpdim`.
- `DiscreteAsymptotic[Inactive[Product][Binomial[n, k]^2, {k, 0, n}],
  n -> Infinity]` has a closed form with `Glaisher`; Woxi does not finish.

Found with seed 2007:

- `NIntegrate[Sin[x]^2, {x, 0, Infinity}]` diverges with other numbers in
  `ncvb`.
- `TimeSeries`, `EventSeriesAccumulate`, `InterpolatingFunction`,
  `DiscreteWaveletData` and the `InputForm` of `CompleteGraph` show other
  internals; the matrices of an `LUDecomposition` are structured ones.
- A call of `D` that fails shows its argument sifted at a `DiracDelta`
  (`D[4*DiracDelta[-2 + x], {x, -1, 1}]`).
- `FindMinimum` and `FindMaximum` with a start value outside its range
  report `nsol`, and the last digits differ with a range.
- `Maximize[{a x^4 + b x, a < -3}, x]` is a `Root` of a parameter.
- `NSolve[x^4 - 1 == 0, Reals, x, Reals]` solves for `Reals`.
- `Sum[x^n/(-1.5)!, {n, 1, Infinity, 2}]` has machine numbers in its
  denominator.
- `MusicInterval["M3"]` becomes `MusicInterval[<|"Name" -> "MajorThird"|>]`.
- `PDF` of a `MultivariatePoissonDistribution` of more than two dimensions.
- `MinimalPolynomial[2^(1/40) + 2^(1/20), x]` and
  `MinimalPolynomial[I 2^(1/40), x]`; `RootReduce[2^(1/50)]` is a `Root`.
- `Solve[Arg[x] == a, x]` is `{}` with `fdimc`; `Solve[x^a Exp[x] == 0, x]`
  is `{}`; the cube roots in `Solve[x^-3 Exp[x] == 2, x]` are ordered and
  written otherwise; `Solve[x^Pi == 0, x]` needs no inverse function.
- `BooleanFunction[7, 3] // OutputForm` is `BooleanFunction[<3>]`.
- `ToString[2 E^(-3/x^2)]` is a fraction with `E^(3/x^2)` below.
- `Factor[Sqrt[7*(-1 + 1/f)]]` with a call for `f` has one denominator.
- The stored positions of a `SparseArray` from a condition come in another
  order within a row.

Found with seed 2008:

- Options a function does not have: `LaplaceTransform`,
  `InverseLaplaceTransform`, `DSolveValue`, `RSolveValue`, `NDEigenvalues`,
  `Sunrise` and `URLParse` mention them through an inner function or stay
  unevaluated; `ZTransform`, `InverseZTransform`, `RegionMeasure`,
  `RegionCentroid`, `RandomFunction` and `NumberLinePlot` repeat the
  message. Graph constructors drop them silently. The calls in the messages
  of `ArrayPlot`, `MatrixPlot` and `FindMaximumFlow` are written otherwise.
- `FindRoot[x^2 - 2, {-1/2, 1}]` shows its held `-1/2` as `-2^(-1)`.
- `InterpolatingFunction`, `Graph`, `CayleyGraph` and `RandomFunction`
  show other internals; `IncidenceGraph` of an invalid matrix reports
  `Part::partw`.
- `Derivative[1]` of a pure function keeps `-1*1` and `Pi/2` unmultiplied,
  and has `BesselJ[-1, x]`.
- `LyapunovSolve` and `DiscreteLyapunovSolve` with symbols have other forms
  and are slow; a singular one reports `nosol`.
- `Sum[1/n^s, {n, -1/2, Infinity}]` is a `HurwitzZeta`, and sums over
  `1/(n - 1/2)^2` and `2^-n/n` from a fraction have other closed forms.
- `Sum[x, {-Infinity}]` reports `vloc`.
- `Solve` with a `Modulus` orders the rules of a solution otherwise;
  `Solve[1/x == 1, Integers, x]` is `{{Integers -> Integers}}`, and
  `Solve[x == 1, x, {1 -> 2}]` reports `ivar`.
- `Solve[x^3 + 3 x^2 + 3 x + 2 I == 0, x]` is written with a `Root` of a
  pair of polynomials.
- `FromDigits` of lists with a base 0 or a list of bases reports the
  infinite powers and gives `ComplexInfinity`.
- `Integrate[Sqrt[3 - x^2], {x, 0, 1}]` is an `ArcTan`, and its values
  beyond the root are grouped otherwise.
- `QBinomial[-2, 2, -1]` reports other messages and is `Indeterminate`.
- `MusicChord[True]`, `MusicChord[{x}]` and the `invprp` message of music
  objects with unknown properties.
- `NumberForm` with too many arguments reports `argct` only once shown;
  `ToString[BaseForm[5/3, 2], StandardForm]` is a fraction of boxes.
- Centralities: `inv` for a list of rules as the parameter, and rules for
  strings are taken as options.
- `PlotRange[x]` reports `gtype`; `Floor[Im[ZetaZero[1.]]]` `meprec`.
- `ArcTan[0``5]` and other odd functions of an inexact zero keep a
  precision where Wolfram gives an accuracy.
- `StringPosition` and `StringContainsQ` of an invalid `BioSequence`.

Found with seed 2009:

- `Exp[2.*^9]`, `2.^(3.*^9)` and `10.^(10^10)` are arbitrary-precision
  numbers in wolframscript, whose exponents go on to about `10^18`; Woxi
  overflows past `10^(6*10^8)`.
- A product or sum from a complex index on: `Product[x^k/k!, {k, I,
  Infinity}]` reports `div`, `Product[1 + 1/k^2, {k, I, Infinity}]` is `0`,
  and `Sum[1/k^2, {k, I, Infinity}]` reports `nord` and stays.
- `Sum[1/(2 k - 3)^3, {k, 1, Infinity}]` is `(-8 + 7*Zeta[3])/8`, a
  `PolyGamma` in Woxi.
- `DiscreteWaveletData` shows other internals, and the lifting transform
  pads lengths that are no multiple of `2^r` otherwise.
- A held `Rational[3, 4]/x` is shown as written by wolframscript.
- `Solve` over the integers with more unknowns than variables
  (`Solve[{x + y == 10, x <= 5, y <= 5}, x, Integers]`) gives a
  `ConditionalExpression`.
- `ByteArray[Graph[...]]` in a product shows the whole graph.
- `PDF` and `CDF` of a `ProbabilityDistribution` whose range names no
  symbol exclude the ends of the range.
- `Simplify[Sqrt[3/8 + Sqrt[2]/8]]` stays.
- `StringInsert` of a `BioSequence` with an invalid position reports only
  `strse`.
- `LogLogisticDistribution` with a `SparseArray` as a parameter reports
  `posprm`.
- `Volume` of a flat `Parallelepiped` stays.
- `Snippet` of several lines counts them otherwise; `Insphere` of a
  `Triangle` is written over `Sqrt[10]`; `CellularAutomaton` shows a
  `SparseArray` in its background message as a list.
- `NMinimize[Cos[x], x]` finds another of the minima, and `NMaximize[-(x -
  5)^4, x]` stops earlier.
- `Integrate` of a list takes the common factor out of a sum that came with
  one (`(8*(-6/x + 5*x + x^2/2 - 12*Log[x]))/3`).
- Invalid calls inside `Limit`, `Outer`, `Series`, `AsymptoticIntegrate` and
  `Tally` report their messages once more when the result is put together.

Found with seed 2010:

- Any held `Rational[a, b]` or `Complex[a, b]` is shown as written
  (`Hold[Rational[3, 6] x]`, `Hold[(Complex[1, 2])/y]`).
- `ExpressionGraph` also keeps every subexpression under `AnnotationRules`.
- Arithmetic with the diagonal matrix of `LDLDecomposition` gives a
  structured matrix (`2 d`, `x d`) or a `SparseArray` (`x + d`).
- `DifferenceDelta[i^2, {i, h}, i^2]` is `0`.
- `ZTransform[0^n, n, z]` reports the infinite terms too, and
  `ZTransform[0^(n - 1), n, z]` stays.
- `TimeSeries` with a machine number among its times has all of them so.
- `EventSeries[{2, 1, 6}, {{5, 1, 5}}]` pairs values and times.
- `TrigFactor[Tan[x] + y]` is `Sec[x]*(y*Cos[x] + Sin[x])`.
- `Reduce[y/(x - 1) == 3, {m, y}]` keeps the product and the condition
  (`y == 3*(-1 + x) && -1 + x != 0`); `Reduce[a x == b, {a, x}]` names `b`
  first; `Reduce[a y == 3 && y > 1, {m, y}]` has a complex `a`.
- `Sum[(-1)^k Binomial[n, k]^2, {k, 0, n}]` has a form in `Gamma`, and
  `Sum[Binomial[n + 1, k]^3, {k, 0, n + 1}]` a hypergeometric one.
- `Together` of strings, patterns and held terms orders them otherwise.
- Invalid distributions in `CDF` report their parameters two or three
  times, and so do some invalid calls in `TrigToExp`, `PadRight` and
  `Integrate`.
- `NIntegrate[x, {x, 0, a, 1}]` reports `nlim` seven times, even in `Quiet`.
- `Dendrogram[data, {rules}]` reports `clusorient`.
- `Factor[x^100 + 2. x + 1.]` keeps the cofactor of degree 99.
- `Solve[{x + y + z == 6, x^2 + y^2 + z^(-2) == 14, x - y == 1}, {x, y, z}]`
  writes `x` and `y` in terms of the root for `z`.
- `FindMinimum` with a symbolic residual reports `nrlnum`.
- `LaplacianGaussianFilter`, `DerivativeFilter`, `BilateralFilter`,
  `MeanShiftFilter`, `CurvatureFlowFilter`, `PeronaMalikFilter` and
  `LocalAdaptiveBinarize` are not implemented.

Found with seed 2011:

- `FindIndependentEdgeSet` picks another maximum matching
  (`{1 <-> 3}` of `{1 <-> 2, 1 <-> 3}`).
- `Simplify[1/(x - 1) - 1/x + 1/(x + 1)]` is `-((1 + x^2)/(x - x^3))`,
  `Simplify[1/(x - 1)^2 - 1/(x + 1)^2]` is `(4*x)/(-1 + x^2)^2`, and
  `FullSimplify[1/(2 - x) + 1/(x + 1)]` is `3/(2 + x - x^2)`. Sums under a
  root are not brought together (`Sqrt[1 - 1/(2 - x)]`).
- `Series[(2 + a/n)^n, n -> Infinity]` is a power of `E` with the series
  in the exponent; `Series[ArcCsc[x], x -> 0]` has a logarithmic term.
- `MatrixPower` with a symbolic exponent writes its eigenvectors otherwise.
- `MittagLefflerE[-3, x]` has a form with the three cube roots.
- `InverseZTransform` of machine numbers with complex or several poles has
  the powers split up (`2.^(1. - 2.*n)*5.^(1. - 1.*n)*...`).
- `VoigtDistribution` is not implemented. Left of their supports the
  functions of `ParetoDistribution` (survival 0), `CoxianDistribution`
  (`CDF` 1), `HypoexponentialDistribution` (hazard) and mixtures have other
  values, and `PDF` of an `OrderDistribution` is 0.
- A parameter that is filled with a number is a pattern on the left of an
  inner rule: `f[s_] := Hold[g[s_] :> t^s]; f[3]` reports
  `RuleDelayed::rhs` and has `Pattern[3, _]`.
- `Function::flpar` is issued for each application in `Map`, and shows
  `1 b` for the product `1*b`.
- Nonreal bounds in `Maximize` are reported two or three times, and so are
  invalid calls of `Abs` and `Sqrt` in `ComplexExpand`, `MinimalPolynomial`
  and `InverseLaplaceTransform`; `Maximize[{x, x <= 1 && y == I}, {x, y}]`
  is infeasible.
- `FindMinimum` reports `lstol` where it cannot get any lower.
- `Solve[{x^2 + y^2 == 1, (y - 1)^2 == -3}, {x, y}]` keeps the value of `y`
  in the root for `x`, and orders the solutions by it.
- `DSolve` with a complex power in the integrating factor integrates it.
- `NSolve[x^2 == 2, x, Reals, 2/3]` takes the precision by position.
- `AdjacencyList[CycleGraph[6], 9]` shows the edges as a `SparseArray`.
- `SparseArray[{{1, x_} -> 1}, {2, 2}]` lists its columns from the last one.
- `NRoots` over something other than a symbol reports `nnumeq`, and `Solve`
  reports `bdomv` for a third argument that is no domain.

Found with seed 2012:

- `RotationMatrix[t, {1, a, 0}]` with symbols in the axis is written out with
  `Conjugate` and `Abs`.
- `NMaximize` and `NMinimize` stop just short of strict bounds
  (`NMinimize[{x^2, 1 < x < 3}, x]` is `1.0000000189109457`), and report a
  complex objective with `nrnum`, once for each of their searches.
- `PolynomialExtendedGCD` with complex coefficients keeps the numeric factor
  of a cofactor in front (`(I/2)*((2 - I) - x)`).
- `Series[Sqrt[x^2 - 2 x + 1]/(x - 1), x -> 1]` goes up to order 7, and has
  the pole in the exponent with a `Direction`.
- `Series[Pochhammer[x, a], {x, 0, 3}]` and expansions about 1 are missing.
- `SeriesCoefficient` of a series about another point reports
  `SeriesData::sdatv` with an internal symbol.
- `Reduce[x^2 + y^3 == 5, x, Integers]` is solved for `x`, and
  `Reduce[x^2 == y, x, Integers]` has `x == C[1]`.
- `Reduce[z^2 == 1 && f[z] < 7, z]` lists a condition on `f` for each root.
  `Solve[z == 1 && z < f[z], z]` is `{}`, and `Solve[z == 1 && f[z] == 7, z]`
  reports `incnst` and `ifun`.
- `Rationalize[Sqrt[2, 2], 1/100]` reports the argument count three times;
  `Apply::level` is issued again for a changed level specification.
- `Integrate` of `Sqrt[1 + x^n]/x` and `(1 + x^(5/2))^(3/2)/x` is missing.
  `Sqrt[x]/(1 + x^(3/2))` has its logarithm split into those of the factors,
  and `1/(x*Sqrt[3 + x^2/2])` the radicand over one denominator.
- `N` inside `IntegerPart[..., 10^-12]` has `0.` for the imaginary part of a
  real root.
- `Nearest[{{0, 1}, {1, 2}}, {}]` is `{}`, and a `NearestFunction` is shown as
  `NearestFunction[{2, <>}]` in messages.
- `NDSolve` has the sums of its equations in order when it is returned, and
  shows `y'[]` with its brackets.
- `a["x"]["y"][[1]] = 4` names `a[x][y]` in `Set::setps`.
- `PDF[ExponentialPowerDistribution[2.5, 0, 1]]` has a product without its
  variable. `NullSpace` with a `Modulus` takes polynomial entries.

Found with seed 2013:

- `Sum` of polynomials and powers with machine numbers has no closed form
  (`Sum[j + 0.5, {j, 1, m}]` is `0.5*(2.*m + m^2)`).
- `NonlinearStateSpaceModel` and `AffineStateSpaceModel` are not implemented.
- `CycleGraph` and `CompleteGraph` hold their edges as
  `{Null, SparseArray[...]}`, which shows where a graph is held.
- An `InterpolatingFunction` shows its data in another layout.
- `Integrate[Log[x]^(2/3), x]` is written with `Gamma[2/3, -Log[x]]` and a term
  `x*Log[x]^(2/3)`; `x^2 Sqrt[Log[x]]` is not simplified.
- `FindMinimum[x^4, x]` stops at `1.4901161193847656*^-8`, and the
  `srect` message shows a computed start as written (`{x, x + 1}`).
- Messages on argument counts inside `Sum`, `Integrate`, `Series` and
  `Solve` are issued once for each time the call is looked at.
- Numbers beyond the machine range lose the precision that arithmetic on
  them leaves (`1.5^3002/1.5^2999`), and report `General::munfl`.
- `CenteredInterval` is shown by its center and radius.
- `Solve[2 (y + 1/3)^4 + a == 0, y]` has `(-a)^(1/4)`.
- `Simplify[x^2 - y^4 == (x + y) (x - y)]` is `y^3 == y` up to `y == 0`.
- `Reduce[..., y]` of an equation without `y` is solved for its variables.
- `TrigReduce` of a product with a sum of exponentials keeps the sum as a
  factor, and `E^(I x) Cos[x]` becomes `(1 + E^((2*I)*x))/2`.
- `Together[I/(-1 + E^(2 I x)) + I E^(2 I x)/(-1 + E^(2 I x))]` has the `I` in
  front of its numerator.
- `Sum[1/n, {1/x, 3}]` comes back as written; Woxi shows `n^(-1)`.
- `Sum[1/(k (k - 1)), {k, 0, Infinity}]` reports `Power::infy` in Woxi.
- `KochCurve[2, DataRange -> 3]` is reported with the angles filled in, and
  `CDF` of a `MultinomialDistribution` at a machine point has a value.
- `SquareFreeQ[x^Pi, x]` is `False`, though `SquareFreeQ[x^Pi]` is `True`.
- `Hold[x*1/2]` keeps `Times[1, Power[2, -1]]` as its `FullForm`.

Found with seed 2014:

- `RealDigits[5, 2.5]` has as many digits as the precision needs; Woxi only
  knows the digits in a base that is not an integer for a given count.
- `D::dvar` shows a product with a simplified `DiracDelta`.
- `NIntegrate` of integrands beyond the machine range (`x^3 Exp[-x^3]` from
  -20 to 20) has a value with an exponent of 3475.
- `NSolve` lists the solutions of a system in another order.
- `Together` orders strings before the symbols.
- `LaplaceTransform[1/(a + t^2), t, s]`, `t/(1 + t^2)` and `t^2/(1 + t^2)` have
  values; `1/(1 - t^2)` does not. `t/(1 + t)` is one fraction, and
  `Sin[3 (2 + s)]` in a shifted transform is `Sin[6 + 3*s]`.
- `Kurtosis[BetaBinomialDistribution[2, a, 0]]` is `ComplexInfinity`.
- `ExpIntegralEi[-20.]` differs in its last digit.
- `SparseArray[{{1, 1} -> 1, {2, _} -> 2}]` has the dimensions `{2, 1}`.
- `NDSolveValue[..., y[2]]` differs from about the seventh digit on, by the
  steps taken, and a `ParametricFunction` shows its internals.
- `AllSameBy[{1, 3}, Mod[2] &]` evaluates the constant function once.
- `PolynomialRemainder` keeps `-3 + (1 + Sqrt[2])^2` where the coefficient was
  a power of a sum, but not always.
- `OptionValue[3]` inside a definition reports `nodef` and `optnf`.
- `NearestNeighborGraph[{0, 2, 4}, {1}]` stays without a message, and
  `{1, 2}` as its second argument asks for a graph with coordinates.

Found with seed 2015 (not worked through yet):

- **Wrong result:** `(f[{1, ___}] := 4; f[_] := 0; f[{1, 2}])` is 4; Woxi sorts
  `f[_]` first and gives 0. It happens with `=`, in parentheses and in
  `ToExpression`, for a list pattern with a literal before an unnamed `__` or
  `___`, not for definitions at the top level or for `f[y_]`.
- `Array[f, 3, 1, h]` ignores the head `h` unless it is a plain symbol.
- `Derivative[1, -2][f]` of a defined function is not integrated.
- `Reduce[x^1000 - 3/x + 2 == 0, x, Reals]` does not finish.
- `Maximize[{x, x^3 <= 6}, x]` has `Root[-6 + #1^3 & , 1, 0]`.
- `Series[Log[2/x], {x, Infinity, 3}]` keeps `Log[2/x]` as its coefficient.

`Sqrt[1/(3 (1 + Sqrt[5]))]` stays one radical in Woxi; WL gives the
reciprocal radical `1/Sqrt[3*(1 + Sqrt[5])]`, as it does for
`Sqrt[4/(3 (1 + Sqrt[5]))]` (`2/Sqrt[3*(1 + Sqrt[5])]`). The collection of a
product's numbers by total exponent catches a unit coefficient first.
