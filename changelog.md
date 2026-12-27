# Changelog

# Unreleased

- Plotting a `Piecewise[Table[{value, condition}, {k, …}]]` is much faster:
    its cases are compiled instead of being tabulated anew at every sample.
- Arbitrary-precision numbers in typeset output show as many figures as in
    Wolfram (`SetAccuracy[420., 3]` in a `Grid` is `420.00`, not `420.000`),
    and `Grid` plot labels no longer clip their outer cells.
- `Show` ends each curve at the range of the plot it comes from, so poles
    stay cut when shown with a taller plot. `Rescale[a, {a, a}]` gives the
    lower end of the target range, and tiny ranges rescale. (#4342)
- Faces in `Graphics3D` are outlined in a black hairline by default, as
    thin as the lines of the scene, instead of a dark gray line twice as
    wide.
- `ParametricPlot` and `PolarPlot` honor an explicit `PlotRangePadding`:
    it widens an explicit `PlotRange` and replaces the default margin
    around the curve, so primitives drawn just outside the range stay
    visible.
- `Fourier` of lists whose length is no power of two takes its roots of
    unity from reduced angles, so the transform of real data is exactly
    conjugate-symmetric and matches Wolfram to the last digit.
- `NDSolve` and `RecurrenceTable` accept a range with a symbolic end
    (`{t, tmax}`) again, instead of reporting `::dvlen`.
- `Graphics3D` lights a flat face under a `"Point"` or `"Spot"` light spot by
    spot, instead of filling each of its triangles in one color, and shows no
    diagonal seams across such a face when it is translucent.
- `Subgraph[g, vertices, opts]` passes its trailing Graph options on to
    the induced subgraph instead of staying unevaluated.
- Plot tick labels that are pictures (`Graphics[…]`, a `Graph`, an `Image`)
    are drawn as those pictures below their ticks, and the image grows to
    fit them.
- `Rotate[text, θ]` in a `Grid` cell (and so in a `Labeled` caption laid out
    through a grid) is drawn turned instead of upright.
- The legacy `WorldPlot`` package loads: `WorldPlot` draws maps of the
    countries in a list (`World` holds all of them), shaded by a function of
    their names, under any projection, turned by `WorldRotation` and cut to
    `WorldRange`, with grid, frame and background.
- `VectorPlot3D` draws all arrows equally long, so only their color shows the
    magnitude, unless `VectorScaling -> Automatic` is given. The arrows have
    Wolfram's sizes and the range is widened to make room for them.
- A `Grid` with `Frame -> All` keeps all its lines when `Dividers` rules
    (`Dividers -> {2 -> Red, 2 -> Red}`) restyle only some of them.
- Woxi Studio restores a saved `Manipulate` value that is only among the
    choices of a list following another control (`{k, Range[n]}`).
- The automatic range of a `ParametricPlot3D` curve drops outlying
    stretches axis by axis, as `Plot` does, so a trajectory whose transient
    shoots far out is framed where it settles.
- `Row[…, Frame -> True]` honors `FrameMargins`, as a label in a picture and
    on its own. The `Background` of a picture label covers its digits as
    drawn, so a line under a distance label no longer runs through them.
- A styled `PaneSelector` in a `Grid`, `Column` or `Row` draws its selected
    pane instead of its source, and reserves the size of its largest pane.
    `LineSpacing` sets the line pitch of multi-line strings, whose width is
    now measured correctly when they hold symbols. `ElementData` knows the
    `"Valence"` of the elements.
- `Reduce[f[z] == 0 && Abs[z] < r, z]` solves transcendental equations of
    entire functions (built from polynomials, `Exp`, `Sin`, `Cos`, `Sinh`,
    `Cosh`) in a disk. It used to answer `False`. Zeros are exact where
    simple and otherwise `Root[{f, z0}]` objects, and `N` evaluates those for
    complex `z0` and multiple zeros. `Abs[z] < r` now bounds periodic `Solve`
    families on both sides, and bounded trigonometric `Reduce` results are
    in increasing order. (#4449)
- `LocatorPane` draws its locators on a picture inside a display wrapper
    (`LocatorPane[pts, Labeled[Plot[…], "time", Bottom]]`), and
    `ParametricPlot[…, PlotRange -> {min, max}]` keeps the default padding
    of the horizontal axis.
- Formulas in the text of a notebook keep the grouping of products written
    without a sign: `1/(2k)` and `x^(2n)` instead of `1/2k` and `x^2n`.
- A line along the edge of a `Graphics`' explicit `PlotRange` is drawn at its
    whole width instead of being cut in half.
- Woxi Studio wraps long code without spaces inside its cell, where the end
    of the line used to be cut off at the right edge.
- Curves of a `Plot` keep their `Tooltip` labels when `Show` resizes the plot
    or combines it with other graphics. In Woxi Studio, the tooltip of a
    slanted or curved line shows only near the line, not anywhere in its
    bounding box.
- `GraphicsGrid` takes `ItemAspectRatio`, which gives every item a region of
    that height-to-width ratio with its picture fitted inside. `Alignment`
    places the pictures of `GraphicsGrid`, `GraphicsRow` and `GraphicsColumn`
    in their regions. Both options used to be ignored.
- `Rasterize`, and exports of graphics to bitmap formats, draw uncolored
    primitives for the white page of the bitmap also in dark mode, where they
    used to take the dark theme's light foreground and vanish.
- A `Rotate[label, θ]` frame label or explicit tick label is drawn turned
    by θ, with room for its turned box, instead of as unrotated text.
- `Equal` decides exact complex numbers by their exact difference:
    `(1 + Sqrt[2] I)^2 == -1 + 2 Sqrt[2] I` is `True` instead of staying
    unevaluated, and an exact value whose machine evaluation carries a
    rounding residue in its imaginary part no longer compares `False`.
- `Solve` keeps both solutions of a conjugate pair that lies very close
    together (a line all but tangent to a circle). The exact system used to
    reject both, and with machine coefficients the pair was merged into
    one solution.
- A tall picture of automatic size leaves enough room for labels overhanging
    its sides; their outer letters used to be cut off at the picture's edge.
- A framed `ListPlot` or `ListLinePlot` with a `PlotRange` for only one axis
    no longer draws an extra line where the data ends on the other axis.
- A `Button` in a `Grid` row of a `Manipulate`'s controls sits beside the
    control or button before it instead of on a line of its own.
- Bold tick labels at the edge of a plot are no longer cut off.
- `Text` in `Graphics3D` whose anchor lies outside the box an explicit
    `PlotRange` displays is no longer drawn, like a `Point` there. Labels
    raised past the padded range of a plot shown with `Show` disappear,
    as in Wolfram.
- A `Locator[Dynamic[pos], …]` drawn in a picture can be dragged on the
    picture in Woxi Studio without a setter function, and also when it is
    invisible (`None` or `Appearance -> None`), by an area of its
    `ImageSize`. Its options are no longer drawn as text when they directly
    follow the position.
- An `Arrow` along a finely sampled curve points its end heads along the
    chord to where the head's base meets the path, as Wolfram does, so a
    tiny loop at a cusp no longer turns a head around.
- `Tooltip` around the data of `ListPlot`, `ListLinePlot` and their relatives
    shows on hover in Woxi Studio: each point's value for `Tooltip[data]`,
    the label for `Tooltip[data, label]`. It used to be dropped.
- The choice labels of a `Manipulate` control raise the exponents inside a
    formula (`Defer[f[n^2]]` reads `f[n²]`, not `f[n^2]`).
- A `Column` used as the `PlotLabel` of a 3D picture (`Graphics3D`, `Plot3D`,
    …) or a chart (`BarChart`, `Histogram`, `PieChart`, …) lines its rows up
    at the left edge, or as its alignment asks, as it already did for `Plot`
    and `Graphics`; every row used to be centered on its own.
- Graphics stored in a notebook show their text labels (`PlotLabel`,
    `AxesLabel`, `FrameLabel`, tick labels) without quote marks or the
    `FormBox` they are saved in.
- A `FrameLabel` moves closer to the tick labels when `ImagePadding` is
    slightly too tight for it, instead of being cut off.
- Characters such as `\[LeftBracketingBar]` that are drawn as another glyph
    take the room of that glyph in typeset text, so a caption reading
    `|KE|` no longer leaves a gap before what follows.
- `Framed` and `Panel` around an `EventHandler` box the picture it shows
    instead of the typeset `EventHandler[…]` call, and in Woxi Studio the
    boxed picture takes presses and drags. Dragging over a picture no longer
    also runs its `"MouseClicked"` action.
- `ImportString` reads a string given with only an element name
    (`ImportString[str, "Data"]`) in the format the string looks like,
    tab- or comma-separated, where it used to stay unevaluated. Without a
    format, a tab-separated string is no longer read as CSV.
- `DistributionParameterAssumptions` covers over 90 distributions, including
    those with list parameters (`DirichletDistribution`), bounds
    (`UniformDistribution[{a, b}]`) and parameters that restrict each other,
    and `DistributionParameterQ` rejects values that violate them.
- `Element` and `NotElement` are typeset infix with double-struck number
    domains (`x ∈ ℝ`) in StandardForm, and the boxes read back as input.
- `PDF` evaluates a `FisherHypergeometricDistribution` with explicit counts.
- Woxi Studio shows the choices of a `PopupMenu` over images as thumbnails
    and selects the one that was picked; every entry used to read `-Image-`
    and pick the first image.
- A two-parameter `ParametricPlot` evaluates its `ColorFunction` once per
    vertex instead of up to four times, which makes slow ones up to about
    2.5 times faster.
- `Graphics3D` shows only the last drawn of several translucent faces lying
    exactly on one another (a wall shared by two translucent cells), as
    Wolfram does, instead of blending all of their colors.
- `Clock[…]` runs in the widgets of Woxi Studio, redrawing the picture as
    it goes, where it used to stand at its starting value.
- `AngularGauge` takes `GaugeFaceStyle`, `GaugeFrameStyle` and a ring of
    sectors (`GaugeMarkers -> Placed[ChartElementData["Sector"],
    "DivisionInterval"]`), and `ThermometerGauge` takes `GaugeLabels`.
- `StandardForm[a/b]` stacks its fraction in a `Row` or `Column`, and a
    `Text[…]` in a fraction shows its words.
- The outline of a `Polygon` in `Graphics3D` stops where a solid in front
    starts to hide it. The far edge of a floor passing behind a cylinder
    used to be drawn up to 23 pixels across it.
- The Jacobi elliptic functions (`JacobiSN`, `JacobiCN`, `JacobiDN` and their
    quotients) evaluate at complex machine arguments and parameters, where
    they used to stay unevaluated and could stall plots of their real part.
    Their circular and hyperbolic limits are evaluated too:
    `JacobiSN[Pi/6, 0]` is `1/2`, not `Sin[Pi/6]`.
- Plots draw a function whose values are real only up to rounding: outside
    the real domain of `Log`, `Plot[Exp[Log[x]], {x, -2, 2}]` samples
    `-1.5 + 1.8*^-16 I`, which used to be left out, so half of the line was
    missing.
- A graphics `Text` offset is measured by the sizes nested `Style`s give the
    label's parts, and a label with a subscript by the height of its glyphs.
    A digit script beside a base with its own size
    (`Subscript[Style["w", 20], 1]`) is drawn at the script size of the text
    around it instead of as a much smaller Unicode glyph.
- In dark mode, `Graphics` primitives and labels without a color directive
    are drawn in the theme's light foreground instead of black, which was
    almost unreadable on a dark page. A picture with its own `Background`
    gets the ink that contrasts with it. Woxi Studio redraws `Manipulate`
    widgets when the theme changes, and keeps PDF exports dark on white.
- Inline box notation ignores the bare spaces typed around an infix operator
    (`"\!\(a + b\)"`, the `\(n = 1\)` limit of a typeset sum), which used to
    be drawn on top of the operator's own spacing. A script written as a
    group (`x\^\(k + 1\)`) sets its one-letter symbols in italics.
- `NIntegrate` over a region bounded by quadratic comparisons
    (`Boole[x^2 + 2 y^2 + 3 z^2 < 1]`) is about three times as fast.
- `Plot3D` continues a surface over points where the function has no value
    but a finite limit (`Plot3D[x + y^2 + 0./x, …]` along `x == 0`) instead
    of slitting it open there, and always cuts a pole off at the automatic
    vertical range, also when the plot is combined with others by `Show`.
- `Plot` draws a curve up to the point where it stops being real, so the two
    halves of a circle (`Plot[{Sqrt[1 - x^2], -Sqrt[1 - x^2]}, {x, -2, 2}]`)
    meet instead of leaving a gap.
- `NIntegrate` over a region bounded by quadratic comparisons
    (`Boole[x^2 + 2 y^2 + 3 z^2 < 1]`) is about three times as fast.
- `Plot3D`, `ListPlot3D` and `RevolutionPlot3D` honor a height range with
    one end left open (`PlotRange -> {0, Automatic}`), `Contours -> n`
    spaces its levels over the outlier-clipped automatic range, contour lines
    under `ContourShading -> False` are translucent, `GraphicsGrid` sizes a
    `Tooltip[picture, tip]` cell like its picture, and a 3D cell of a
    graphics layout inside a `Manipulate` is fitted to its box.
- `NIntegrate` over a region bounded by quadratic comparisons
    (`Boole[x^2 + 2 y^2 + 3 z^2 < 1]`) is about three times as fast.
- A `Manipulate` control without a caption shows a one-letter Latin variable
    name (`k`) upright, as the front end does. Only lone lowercase Greek
    letters (`θ`) are slanted.
- The curves of `ParametricPlot3D` honor `Mesh`, `MeshFunctions`,
    `MeshStyle` and `MeshShading`: mesh points mark the curve at values of
    its parameter (or of the given `f[x, y, z, t]`), and the stretches
    between them cycle through the shading styles. All four were ignored.
- A `"Directional"` light placed at a scene point shines toward the middle of
    the `Graphics3D` box, a surface extracted from a 3D plot keeps its
    `MeshStyle` lists and the default lights of its `PlotStyle` color, and
    `GridLinesStyle -> {xstyle, ystyle}` also splits bare directives
    (`{Thin, LightGray}`).
- A `Manipulate` choice labeled with arithmetic around a `TraditionalForm`
    formula (`TraditionalForm[Log[x]]^2`) is typeset with italic letters like
    a bare `TraditionalForm` choice, instead of as upright text.
- `Integrate` gives up on integrals without a closed form about twice as
    fast: an integrand reached along several paths is searched only once.
- `Integrate` knows Bessel's integrals of `Cos`, `Sin` and `E^` of `k Cos[x]`
    or `k Sin[x]` over any range of whole quarter periods, and states when
    they need a real `k`. (#4289)
- `BesselJ`, `BesselY`, `BesselI`, `BesselK`, `HankelH1`, `HankelH2` and
    their spherical variants evaluate for complex orders. They evaluate at
    arbitrary precision for complex orders and arguments, are accurate for
    arguments of any size, and give a big number past the machine range
    (`BesselY[2, 3000. I]`). (#4295)
- `LegendreP[ν, x]` and `LegendreQ[ν, x]` evaluate for a complex degree and
    at arbitrary precision, and `LegendreQ` is accurate for large
    non-integer degrees. (#4296)
- `LegendreQ[n, m, x]` evaluates at integer orders, where it used to be
    `Indeterminate`: with an inexact argument to a number, for integer
    degrees otherwise to the closed form. The function types 2 and 3
    (`LegendreQ[n, m, 3, x]`, also of `LegendreP`) evaluate for inexact
    arguments. (#4286)
- `LegendreP[ν, m, x]` evaluates at positive integer orders `m` with a
    non-integer degree, where it used to be `Indeterminate`, at arbitrary
    precision, and at `x = ±1`. (#4297)
- `Hypergeometric2F1` is accurate for large parameters and everywhere in
    the complex plane, evaluates at arbitrary precision
    (`N[Hypergeometric2F1[1/3, 1/2, 3/2, 5], 20]`), and keeps the imaginary
    part of its values past `z = 1`. `LegendreP` and the other functions
    built on it gain the same accuracy. (#4287)
- `NDSolve` honors `PrecisionGoal` and `AccuracyGoal` below its default
    error, and `WorkingPrecision`: initial value problems with elementary
    right-hand sides are solved in arbitrary precision. Unusable values of
    these options are reported. (#4223)
- `Series` expands `BesselJ`, `BesselY`, `BesselI` and `BesselK` at
    `Infinity`, also in sums and in products with powers and exponentials.
    Sums of oscillating or exponential terms (`Sin[x] + Cos[x]`,
    `BesselJ[3/2, x]`) are expanded term by term there, where they used to
    have wrong `Interval[…]` coefficients. (#4234)
- `ExpIntegralE`, the incomplete `Gamma[a, z]` and `GammaRegularized`
    evaluate at complex arguments and orders, at machine and at arbitrary
    precision (`ExpIntegralE[1, 0.5 + 0.2 I]`, `N[Gamma[1/3, 2 + I], 25]`),
    where they used to stay unevaluated. `ExpIntegralE[1, -1000.]` is a big
    number, not `-Infinity`. (#4233)
- `woxi lsp` provides signature help (`textDocument/signatureHelp`):
    inside a call's brackets it shows the forms of the function, from the
    file's own definitions or a built-in's argument counts and options,
    with the argument being typed marked. (#4197)
- `Limit` takes a power of zero from either side: `Limit[0^t, t -> 0]` is
    `Indeterminate`, `0` from above and `ComplexInfinity` from below, where
    it used to stay unevaluated. Its trial evaluations no longer print
    `Power::infy` and `Power::indet` messages. (#3812)
- `Limit` respects the side next to symbolic coefficients
    (`Limit[a Sign[x], x -> 0, Direction -> "FromAbove"]` is `a`, not `0`),
    gives its plain value under `GenerateConditions -> False`, and warns that
    it ignores assumptions on the limit variable (`Limit::alimv`).
- `MaxLimit` and `MinLimit` compare both sides (`MaxLimit[-Sign[x], x -> 0]`
    is `1`, not `-1`), accept the options of `Limit`, and cover shifted and
    scaled oscillations such as `3 + Sin[x]`.
- Every power with the exponent `ComplexInfinity` reports `Infinity::indet`.
- `Integrate` handles the exponential of any quadratic by completing the
    square, so shifted Gaussians (`E^(-(x - y)^2)`) and quadratic phases
    (`E^(I k (x - y)^2)`) integrate to `Erf`/`Erfi` forms.
- `Convolve[UnitBox[x], g, x, y]` evaluates for a smooth `g` with a closed
    form integral (e.g. `1/12 + y^2` for `x^2`), and `Convolve` accepts
    options such as `Assumptions -> t > 0`, which used to leave it
    unevaluated.
- The range of a `ListPlot` or `ListLinePlot` starts at an explicit
    `AxesOrigin` below the data instead of reaching out to 0
    (`ListPlot[{5, 6, 7}, AxesOrigin -> {0.9, 0}]`), so a framed plot has no
    stray axis line inside its frame.
- A `ContourPlot` with a list of `ContourStyle`s keeps each contour's own
    style when merged by `Show`; every contour used to take the last style.
- The directives of a single grid line apply on top of `GridLinesStyle` in
    plots: `GridLines -> {{{2, Dashed}}, None}` with
    `GridLinesStyle -> Black` draws a black dashed line, where the line's own
    directive used to discard the common style. Dashed grid lines of
    horizontal bar charts show as well.
- `ContourLabels -> f` labels each contour with the primitive
    `f[x, y, level]` gives (e.g. a `Style`d `Text` with a `Background`),
    instead of a plain `Text` of the level.
- A `Manipulate` control whose domain is a single color
    (`{{c, Blue, ""}, Blue}` or `{c, Red}`) is a color slider, as in
    Wolfram, instead of being dropped.
    A color control's handle follows a value set from code or restored
    from a saved notebook to that color's hue.
- The quads of a translucent `Plot3D` or `ParametricPlot3D` surface
    (`PlotStyle -> Opacity[…]`) overlap their neighbors a little, so no
    light seams trace the sampling grid across the surface. Only the
    diagonal inside each quad used to be covered.
- `PieChart3D` honors `SectorOrigin`: `{θ, r0}` starts the slices at
    angle `θ` (clockwise or counterclockwise) and leaves a hole of radius
    `r0` in the middle, turning the pie into a ring. Its chart labels keep
    the color and size of a `Style[label, color, size]` wrapper instead of
    always being drawn in the default gray at 12pt.
- A `Manipulate` with many state variables opens faster: the source of
    each variable is parsed once and reused, instead of being parsed again
    every time the variables are bound while the controls are inspected.
    A Demonstration with about eighty small state tables re-parsed over
    8000 of them before drawing its first frame.
- An unboxed 3D scene fitted to its contents at a fixed `ImageSize`
    frames each `Line` by its own bounding box, as Wolfram does, instead
    of by the points it runs through. A curve whose ends don't reach the
    corners of its bounding box (an orbit flying radially out of a `Ball`)
    used to be enlarged until it touched the edges of the picture, and
    the scene ended up off center.
- A boxed `Graphics3D` with an automatic range inside a `Manipulate`,
    seen from the default camera, is framed by the sphere around its box,
    so the box keeps one size as the contents change, as in Wolfram. Given
    only a width, the picture is as tall as the box needs. It used to fill
    the width with the box outline, drawing it about 1.2× too large.
- In `Graphics3D`, the outline edge between two faces lying in one plane
    (a flat sheet split into faces, or faces folded flat onto each other)
    stays visible over the other faces of that plane, as the Wolfram front
    end's depth offset draws it. Such an edge used to count as hidden
    inside a solid, so the faces drawn after it painted over it.
- `ChemicalData` describes cholesterol, testosterone, norethindrone,
    strychnine, amygdalin and beta-carotene as their natural
    stereoisomers, as Wolfram does. Their `"MoleculePlot"`,
    `"SpaceFillingMoleculePlot"` and `"AtomPositions"` used to be
    `Missing["NotAvailable"]`, because PubChem has no 3-D conformer for the
    stereo-less records the table pointed at.
- A `Graphics3D` seen through a `ViewVector` camera keeps its axes: each
    axis is drawn in perspective through `AxesOrigin` (or along its box
    edge) with its tick labels, as in the Wolfram front end. They used to
    be left out of every `ViewVector` view.
- `Text` in `Graphics3D` is no longer dropped when its anchor lies outside
    an explicit `PlotRange`, so axis names placed just past the ends of
    the range show beside the picture as in Wolfram.
- `TicksStyle -> 0` in 3D graphics keeps the tick labels at their usual
    size instead of shrinking them to nothing.

- A `PlotRange` given to `Show` around a `Plot` pads the plot's range by
    the same `Scaled[0.02]` margins as Wolfram when the curve is real on
    part of its domain alone (`Sqrt[1 - x^2]` over `{x, -2, 2}`). Such a
    curve used to be drawn much too small, because the margins were
    measured from the sampled points instead of the domain.
- In `Graphics3D`, the outline edges of an opaque `Polygon` are drawn with
    the same depth offset toward the viewer as a `Line`, as in the Wolfram
    front end, so the edge of a panel sunk a little into a thin rod laid
    along it shows over the rod. The creases between the polygons of an
    open surface seen from its hollow side (an umbrella seen from below)
    are no longer taken for hidden edges on the far side of a solid.
- `Show[image, Graphics[…], PlotRange -> All]` shows the whole image, as
    Wolfram does, with the range covering both the image and the overlay.
    The image used to be cropped to the extent of the overlaid lines and
    points, so a route drawn over a map showed only the stretch of map
    under it.
- A flat pair `Frame -> {x, y}` sets the horizontal edges (bottom and top)
    from `x` and the vertical edges (left and right) from `y`, as Wolfram
    draws it. `Frame -> {True, False}` on a color-bar legend now puts the
    tick labels under the bar instead of stacking them on its left side.
- A translucent 3D surface is painted as one smooth sheet even when lines
    are drawn over it, such as the boundary of a `RegionFunction` cut or a
    `Line` combined with it by `Show`. Each line used to close the surface's
    translucent layer, splitting it into hundreds of pieces with light
    seams tracing the tessellation between them. A `Plot3D` surface also
    no longer shows seams between its own translucent facets.
- `TransitiveReductionGraph` drops self-loops, so a reflexive order
    relation (such as `SubsetQ` over all pairs) reduces to its Hasse
    diagram. It keeps the input graph's options (`VertexLabels`,
    `ImageSize`, …) and accepts trailing options like `PlotLabel`, which
    it merges in as `Graph[g, opts]` does. Both cases used to stay
    unevaluated.
- A compiled function read back from its source form
    (`ToExpression[ToString[Compile[…], InputForm]]`, or a stored
    `Manipulate` variable holding one) stays the same callable value
    instead of printing a spurious `CompiledFunction::argrx` message.
- Woxi Studio: a `Manipulate` `Locator` control with `Appearance -> None`
    can be dragged on the picture, where the body draws its own point; before,
    only its sliders moved it. A locator disabled by `Enabled` can no longer
    be dragged on the picture.
- Woxi Studio: a `Manipulate` custom control whose builder draws a choice
    widget bound to its variable (`{{k, 1, "pick"}, choices,
    PopupMenu[Dynamic[k, setter], Sequence @@ #2, opts…] &}`), at the top
    level or as a `Control[…]` in a `Grid` layout, is drawn as that menu and
    runs the builder's setter when a choice is picked. It used to be
    dropped, leaving no way to change the variable.
- `RegionPlot3D` draws regions combined with `Nand`, `Nor`, `Implies`,
    `Xor` or `Equivalent` as smooth surfaces, like `And`, `Or` and `Not`.
    They used to fall back to a staircase of voxel faces, so a
    cylindrical hole cut with `Nand` came out as stacked cubes.
- In `Graphics3D`, the depth offset that keeps a `Line` drawn over the
    surfaces it runs along applies only between opaque lines and opaque
    faces, as in the Wolfram front end. A line running inside a
    translucent solid (a ray through a glassy sphere) shows dimmed
    through its front instead of at full strength, and a translucent
    line just behind a small opaque ball no longer shows across it.
- `Scale[g, s]` and `GeometricTransformation[g, t]` widen the relative
    `Thickness` of the lines in `g` by the transform's magnification, as
    Wolfram draws them, so strokes grow along with a scaled-up shape.
    Absolute widths (`AbsoluteThickness`, `Thick`, the default line) stay
    as they are.
- A 3D plot surface colored by `PlotStyle` keeps the default theme's white
    `Specularity` highlight when the plot sets a `Lighting` option, such as
    `Lighting -> "Neutral"`, as a published Demonstration snapshot shows.
    It used to be drawn matte, with flatter and more saturated colors.
- `N[expr, 0]` gives the accuracy of each number's magnitude correctly
    rounded (`N[1/3, 0]` is ``0``0.47712125471966244``), not off in the
    last digit from the platform's `Log10`.
- `InsertLinebreaks` keeps the line breaks already in its string and wraps
    each line on its own, so a line that fits stays whole. It used to count
    a break as part of a word, which split a short line in two.
- A `PlotLabel -> Style[Column[{…}], size]` title one of whose lines holds
    a fraction (also inside an exponent, `10^(a - b/(T + c))`) stacks that
    fraction, as the unstyled `Column` title already did, instead of
    flattening it to `b/(T + c)` in a line that ran past the picture.
- The accuracy of a zero of precision 0 (`N[1/3, 0]` is
    `0``0.47712125471966244`) is worked out from all digits of the number,
    so it no longer depends on how the platform rounds a machine `log10`.
- A `"∑"` (or other large-operator) string in a typeset label is literal
    text, set at the size of the text around it rather than as a
    display-size summation sign.
- A `BaseStyle` on a `Row` or `Column` in a plot label
    (`Row[{…}, BaseStyle -> {11, Italic}]`) styles the items it lays out,
    as `Style[Row[{…}], 11, Italic]` does. It used to be ignored.
- The rows of a `Column` nested in a `Column` plot label line up at the
    outer column's edge instead of centering on the inner column's widest
    row, and a label line holding one large glyph (`Style["—", 17]` before
    11 pt text) is measured run by run, so it is no longer shrunk and
    pushed past the picture's left edge.
- The `Epilog` of the first plot of a `Show` is drawn over the points of
    a `ListPlot` shown after a `ListLinePlot`, as over every other curve.
    The points used to cover it (an `Inset` legend, say).
- In Woxi Studio, the tab labels of a `TabView` driven by a hidden
    control show the other controls' current values
    (`Row[{p, "th percentile"}]` reads "95th percentile") and follow
    them as they change.
- `ComplexExpand` expands a fractional power of a negative rational into
    its real and imaginary parts (`ComplexExpand[(-1)^(1/3)]` is
    `1/2 + I/2*Sqrt[3]`), so the roots `Solve` returns for `x^n == 1`
    expand as well. They used to be left unchanged.
- Textured 3D polygons: `FaceForm[Texture[img]]` paints faces with the
    image like a bare `Texture[img]`, exact `VertexTextureCoordinates`
    (`Sqrt[3]/2`) are accepted, and a textured polygon cut down to the
    `PlotRange` keeps its texture. Several textured graphics combined in
    one picture (a `Grid` or `GraphicsRow`) no longer share image and
    clip ids, which used to cut parts of their faces away.
- A `Plot3D` surface drawn without a mesh (`Mesh -> None` or
    `Mesh -> False`) keeps its black `BoundaryStyle` outline when shown
    with other graphics (`Show[{Plot3D[…], Graphics3D[…]}]`), as in
    Wolfram. The outline used to travel into `Show` only as part of the
    default mesh, so a mesh-less surface lost its rim there, and a
    custom `BoundaryStyle` was never carried along.
- The `ColorFunction` of a two-parameter `ParametricPlot` is evaluated at
    the grid vertices, as in Wolfram, and a cell whose corners differ is
    blended between their colors. It used to be sampled at the cell
    centers, so a line of centers on which the function changes value
    (such as `x == 0` of a function that switches sign there) painted a
    whole stripe of cells in that boundary color.
- A translucent `AxesStyle` or `BoxStyle` color in a 3D graphic
    (`RGBColor[0, 0, 0, 0.2]`, `Directive[Blue, Opacity[0.3]]`) fades the
    axis lines and tick marks or the box edges, which used to be drawn
    opaque.
- A `PlotMarkers` marker shows a `NumberForm` (or other number-format
    wrapper), alone or as part of a `Row`, as its formatted number
    (`area = 2.65`) instead of `NumberForm[2.6521, {5, 2}]`.
    Leading and trailing spaces in a marker or plot text label are kept,
    so a space-padded label sits off center as in Wolfram.
- `Row[{Text[…], …}, ImageSize -> {w, h}]` sets its text in a `w` × `h`
    box like a `Pane` of that size, breaking it into lines that fit the
    width and placing them flush left at the top, instead of drawing one
    line far past the box. A list of rules under `Text` breaks between
    its rules, and a trailing `"\n"` no longer makes the lines break early.
- An `Invisible[…]` item of a `Row` or `Column` that holds a layout (a
    `Grid`, `Column`, …) reserves the room that layout is drawn with and
    paints nothing. It used to be measured as the layout's source text,
    which widened the row so far that a centered `Pane` pinned it to its
    left edge.
- `ParametricPlot3D` draws a surface given by a compiled function applied
    to a stored surface (`cf @@@ surface`, with `surface` holding the plot
    variables). It drew nothing, because each sample never reached the
    variables inside the stored value.
- A plot label holding a complex argument (`Sin[x + I y]`) or wrapped in
    `Re`, `Im` or another numeric function without a display name of its
    own is set in `TraditionalForm`: `Re[ArcCos[x + I y]]` reads
    Re(cos⁻¹(x + ⅈ y)) instead of Re(ArcCos[x + ⅈ y]).
- `TraditionalForm` writes the integral and Airy functions under their
    abbreviations: `CosIntegral[x]` is Ci(x), `SinhIntegral[x]` Shi(x),
    `ExpIntegralEi[x]` Ei(x), `LogIntegral[x]` li(x) and `AiryAi[x]` Ai(x).
- An unstyled `Text` in a plot's `Epilog` is set at 10 points, the size of
    the tick labels and of a `Text` in plain `Graphics`, instead of 13.
- Woxi Studio: a `LocatorPane[Dynamic[pts[[spec]]], …]` that drags only a
    part of a point list (`pts[[Range[k]]]`) offers just the points that
    part selects, following the controls `spec` depends on, instead of
    every point of the list.
- A 3D plot's `AxesLabel` that `TraditionalForm` writes as a fraction
    (`1/a`, `x/(y + 1)`) is typeset with the numerator stacked over a
    fraction bar, as on a 2D plot, instead of inline as "1/a".
- A two-color `Filling` between curves (`FillingStyle -> {below, above}`)
    follows a curve's vertical steps (repeated x values), as in
    `ListLinePlot` data that stays at one x for several points. The fill
    used to cut diagonally from the start of the step to the next sample.
- `Histogram` honors `ChartElementFunction -> "GlassRectangle"` and
    `"FadingRectangle"`, shading its bins like `BarChart`'s bars.
- A plot legend shows each series' `PlotMarkers` shape, drawn over the
    middle of the line for a joined series and in place of the dot for
    points.
- A bare series number in a `Filling` list (`Filling -> {1}`) fills that
    curve to the next one, like `{1 -> {2}}`, instead of to the axis.
    A number naming the last curve still fills it to the axis.
- `VectorPlot3D` with a `VectorStyle` (a color, `Arrowheads[…]`, …) keeps
    drawing solid tube arrows at the cell centers and restyles them with
    those directives. It used to fall back to flat line arrows on the box
    edges, whose short shafts were hidden behind their heads.
- `RegionPlot3D` and `ContourPlot3D` draw each default mesh segment once.
    A segment on an edge that two triangles share was drawn twice, which
    made those mesh lines darker than the rest (the stroke is translucent)
    and the SVG up to twice as large.
- A ZeroMQ `SocketOpen` on a port already in use fails with libzmq's
    "Address already in use" on every platform, as in Wolfram, instead of
    the Windows system message.
- The default mesh outline of a scattered-point surface is drawn in the
    same order on every run.
- `Plot3D` returns a height-only `PlotRange -> {zmin, zmax}` spelled out
    with its domain, as Wolfram does, so `Show` of a plot whose
    `RegionFunction` leaves part of the domain empty keeps the full axes.
- `FrameTicks -> True` reads as `Automatic`, as in Wolfram: the top and
    right frame edges carry unlabeled tick marks instead of staying bare.
- Solutions of large `NDSolve` systems are looked up and evaluated much
    faster: an `InterpolatingFunction` applied to a symbol or an exact number
    no longer reads its whole table.
- `Graphics[img]` of an `Image` shows the image instead of an empty picture.
- `Directive[{Red, Dashed}]` styles the primitives of an `Epilog` or
    `Prolog` like `Directive[Red, Dashed]`.
- `GraphicsColumn` without an `ImageSize` keeps the widths its pictures set
    themselves, also when a picture comes from an `If` or a variable, and
    sizes cells of every plot function (`QuantilePlot`, `SmoothHistogram`,
    `PairedHistogram`, `ReImPlot`, …) like those of `Plot`.
- `Show[Histogram[…], …]` spans everything shown vertically, so a density
    curve rising above the tallest bar is no longer cut off, and keeps the
    histogram's bins as the horizontal range.
- A compiled function called in a loop runs about ten times faster: its body
    is translated once instead of on every call, and complex results are
    built directly.
- An entry of a machine complex `Dot` product that is the imaginary unit
    stays a machine number (`0. + 1.*I`) instead of turning into the exact
    `I`.
- A `Grid` or `TableForm` cell with a number format around a styled value
    (`NumberForm[Style[x, 10], 4]`) sizes its column by the style's font
    size.
- Woxi Studio: a `Manipulate` output larger than the `ContentSize` keeps its
    size and scrolls inside that area, where it used to be scaled down to the
    width of the cell.
- Woxi Studio: a slider with an explicit step (`{w, 0, 180, 1}`) keeps it
    when the body assigns a value between two steps, instead of switching to
    a hundredth of its range.
- Woxi Studio sizes the card of a stored checkbox output to its text; long
    captions were cut off at the right edge.
- Woxi Studio: a slider whose variable the `Manipulate` body sets to
    something that is no number (an equation, a string) shows that value in
    full, instead of the last number it stood at.

# 2026-12-07 - 0.5.0

## Highlights

- Wolfram Demonstrations run much closer to Wolfram: `Manipulate` panels in
    Woxi Studio get live sliders, animators, triggers, toggler and setter
    bars, `OpenerView`, `FlipView`, tooltips, scrolling panes and custom
    `ControlPlacement` layouts.
- Plots and 3D scenes match Wolfram more closely: `ClippingStyle` caps
    in `Plot3D`, `FaceGrids`, `AxesStyle`, depth ordering of crossing 3D
    faces, typeset `TraditionalForm` titles and labels, `GraphicsGrid` and
    `GraphicsRow` layouts, and `Show` that keeps each plot's own padding,
    legends and color functions.
- Sounds are drawn as notebook sound boxes with a spectrogram and waveform.
    `ListPlay` takes `PlayRange`, and `Play` scales loud signals down
    instead of clipping them.
- New functionality includes `Classify`, `MannWhitneyTest`,
    `CylindricalDecomposition` for linear formulas, `FiniteGroupData`,
    `ChemicalData`, `ProteinData`, more `PolyhedronData` and `KnotData`,
    `ListDeconvolve`, `Thinning`, native ZeroMQ sockets and step-wise
    `NDSolve` with `DiscreteVariables`.
- Machine numbers far beyond the double range stay finite (`Exp[30000.]`),
    and large symbolic sums, machine-complex arrays, 3D rotations and long
    string searches are several times faster.

## Changes in detail

- `NIntegrate` of a factor times `Boole[cond]`
    (`NIntegrate[x^2 Boole[x^2 + y^2 < 1], {x, -1, 1}, {y, -1, 1}]`)
    integrates the factor over the pieces where the condition holds. Such
    integrals took up to a minute and came out wrong (`0.7742` instead of
    `Pi/4`). A region bounded by quadratic conditions (a ball, an ellipsoid
    cut by a plane) has its boundary solved for instead of scanned, so its
    volume takes a fraction of a second instead of several seconds.
- `BesselJ`, `BesselI`, `BesselY` and `BesselK` evaluate at a machine
    complex argument with a zero imaginary part (`BesselJ[2, 3. + 0. I]` is
    `0.486… + 0.*I`, an integer-order `BesselK[2, 3. + 0. I]` the real
    `0.0615…`) instead of staying unevaluated.
- A sound is drawn as the sound box a notebook shows: its spectrogram on a
    logarithmic 20 Hz – 10 kHz axis, its waveform, and a toolbar with play
    and stop buttons, the duration and the sample rate.
- `Play` scales an amplitude that peaks above 1 down to fit instead of
    clipping it, so a sum of sines keeps its shape.
- `SectorChart` honors `ColorFunction` (a function of each sector's angle
    and radius; a named gradient colors by angle), `PlotLabel` and
    `ChartElementFunction -> "GlassSector"`. `PieChart` and `SectorChart`
    shade `ChartElementDataFunction["GlassSector", "GradientDirection" ->
    "Angular"]` across the sector. `Show[sectorChart, Graphics[…]]` draws
    the primitives in the chart's own coordinates.
- `ArcLength[curve, {t, a, b}]` with a machine-real bound or coefficient
    integrates the curve's speed numerically, so curves without a closed
    form arc length (such as a polygon's boundary in polar form) get a
    number instead of staying unevaluated.
- A multivariate `InterpolatingFunction` evaluates at exact numeric
    arguments that are not rational, such as `f[Pi/3, 6]`, as the
    one-dimensional form does, instead of staying unevaluated.
- `GraphicsGrid` keeps its cells one size: a picture spanning columns
    (`{{plot, SpanFromLeft}, {a, b}}`) is fitted into one cell's height and
    centered across the columns instead of doubling its row's height. The
    grid honors `Dividers` (lines broken where a cell spans across them),
    `Frame -> True` outlines the cells rather than the room an
    `ImageSize -> {w, h}` leaves around them, and a picture the layout
    shrinks is drawn again at its shown size so its labels keep their
    point sizes.
- The head of a 3D line `Arrow` is drawn as the outline of a cone, as
    Wolfram draws it: foreshortened on an arrow slanting toward or away
    from the viewer (down to its round base when pointing straight at the
    viewer) while keeping its width, instead of always at its full
    side-on length.
- A `Manipulate` control that is declared once per case of a
    `Dynamic[Switch[sel, …]]` (or per pane of a `PaneSelector`, or per
    branch of an `If`) with a different choice list in each case offers the
    choices of whichever case is on screen, instead of always those of the
    first case.
- Woxi Studio draws an `OpenerView[{label, controls}]` section of a
    `Manipulate` control panel as a disclosure triangle beside its label
    that opens and closes the section (closed at first unless the second
    argument is `True`), showing its controls only while it is open,
    instead of a plain text row with every control always on screen.
- `Antialiasing -> False` in a `Graphics` (as a `Style` option or a
    directive rule in a primitive list) draws the primitives it governs
    with crisp, unsmoothed edges.
- `Grid` reads `Alignment -> Decimal` (alone or for a column) as lining
    the numbers up on their decimal points, like the `"."` character
    alignment, and does so for numbers wrapped in a color `Style` too,
    instead of centering them.
- The third part of a `Grid` alignment, `Alignment -> {cols, rows,
    {{i, j} -> align, …}}`, aligns the single items or blocks of items its
    rules name.
- `\[SpanFromLeft]`, `\[SpanFromAbove]` and `\[SpanFromBoth]` are read as
    symbols of their own (their private-use characters, as in Wolfram),
    in source code and in the cells of a notebook, and `Grid` merges cells
    on them like on `SpanFromLeft` & co. instead of showing an empty item.
- An empty `Plot` (no numeric sample) spans `-1..1` on an automatic axis
    and `0..1` on an `All` axis, as wolframscript does.
- A bare `Frame -> Automatic` draws the frame in a `Graphics` and a
    `Plot`, like `Frame -> True`.
- The symbolic form of an `ArrayPlot` carries wolframscript's option
    block (`Frame -> Automatic`, `FrameLabel`, `FrameTicks`,
    `GridLinesStyle`, `Method`, …), sorted by name.
- `JacobiAmplitude[u, m]` for a machine `m > 1` follows wolframscript's
    branch: the principal angle in `[0, 2 Pi)` plus `2 Pi` per real period
    of `sn` (`JacobiAmplitude[7.5, 1.5]` is `7.0175`, not `0.7343`).
- `Show` with a `Labeled` among its pictures returns a lone `Labeled` as
    it is and otherwise combines it as a primitive of one `Graphics`, as
    wolframscript does, instead of wrapping the combined picture in the
    labels.
- `Det` of a large matrix of exact constants (rotated unit vectors built
    from `Cos[2 Pi k/17]`, say) returns the plain sum of products instead
    of running a simplification pass over it that took several times as
    long as the determinant itself, so a `Manipulate` computing hundreds
    of them redraws in a fraction of the time.
- A `Dynamic[…]` readout beside a `Manipulate` control whose value is a
    root or a built-up fraction (`Dynamic[Sqrt[d]]`, `Dynamic[(a + 1)/2]`)
    is typeset with its radical sign or fraction bar in Woxi Studio instead
    of being spelled out as `Sqrt[10]`.
- The outline of a `Graphics3D` face that runs behind a narrow solid (the
    far edge of a long floor `Polygon` with a `Cuboid` standing on its
    middle) no longer shows through that solid when other faces lie
    behind the edge elsewhere: a long outline edge is placed in the draw
    order stretch by stretch instead of from a few samples along it.
- A curve leaving a `PlotRange` that only `Show` pins
    (`Show[ParametricPlot[…], PlotRange -> {{-1, 1}, {-1, 1}}]`) runs on
    through the padding to the edge of the picture on every side, instead
    of stopping short of the top and bottom alone. A range the plot itself
    pins still cuts its curve there.
- A `ControlType -> TogglerBar` (or `CheckboxBar`) control of a
    `Manipulate` whose choice list is computed from another control's
    variable (`Range[n]`) offers the choices that variable gives now,
    rather than the ones its starting value gave. Inside an
    `If[cond, …]` of the control layout the bar shows only while its
    branch does, and a `Background -> color` on a `TogglerBar` or
    `SetterBar` paints its toggles.
- A `TogglerBar`, `CheckboxBar`, `SetterBar` or `RadioButtonBar` drawn in
    a `Manipulate` panel — as a `ControlType -> TogglerBar` control or
    written into a display element — is painted on the plate its
    `Background -> color` option asks for, instead of dropping the color.
    A `Dynamic` color follows the controls.
- `JacobiAmplitude[u, m]` keeps growing with `u` for a parameter below 1
    (by `Pi` every `2 EllipticK[m]`) instead of wrapping around into
    `(-Pi, Pi]`, so curves built from it — an elastica, a pendulum that
    swings over the top — no longer jump.
- An `OpenerView[{label, content}]` laid out in a `Column`, `Row`, `Grid`
    or frame is drawn as its disclosure triangle and label, with the
    content below while it is open, instead of its source text. Inside a
    `Manipulate` body in Woxi Studio a click on the label opens and closes
    it.
- `ToString[StandardForm[expr]]` typesets the same boxes as
    `ToString[expr, StandardForm]`: a sum inside a product or under a
    power keeps its parentheses.
- `Plot3D` cuts a surface off where it leaves the vertical `PlotRange` and
    fills the cut with the light gray cap of `ClippingStyle -> Automatic`
    (`None` leaves it open, a color fills it with that color) instead of
    flattening the surface onto the box face in its own color, and a
    height mesh (`MeshFunctions -> {#3 &}`) spreads its lines over the
    range shown.
- `ContourPlot` takes `PlotRange -> {zmin, zmax}`: the contour levels are
    chosen over that range and the parts beyond it are left blank. A mesh
    function also receives the plotted value as its third argument, so
    `MeshFunctions -> {#3 &}` draws its level curves.
- A `Disk` or `Circle` in the `Epilog` or `Prolog` of a plot whose angle
    range runs backwards (`Disk[c, r, {0, -2}]`) covers the angles between
    the two, as it does in a `Graphics`, instead of a sliver of a different
    circle, and a range of a full turn or more draws the whole shape.
- A `Slider`, `Manipulator` or `Animator` laid out in a `Grid`, `Row` or
    `Column` is drawn as a slider instead of its source text, at its
    `ImageSize`. Inside a `Manipulate` body in Woxi Studio it is live:
    pressing or dragging along the track writes the `Dynamic` variable, and
    an `Animator`'s play button sweeps it at its `AnimationRate`.
- The subscript of a stacked fraction (`Subscript[a/b, z]`) hangs at the
    fraction's foot, level with the denominator, instead of beside its
    rule.
- A fraction in the running text of a `Text[…]` is set tight around its
    rule, and the scripts inside it keep shrinking in large text (20 pt
    and up), so a quotient of subscripted symbols fits the line — and a
    `Pane` of that height — instead of being cut off.
- `ListPlay` takes `PlayRange`: the default `Automatic` leaves outliers out
    of the range the amplitudes are scaled to, so a single spike no longer
    flattens the rest of the signal into silence, `All` fits every
    amplitude, and `{amin, amax}` scales that range and clips the rest.
- A `Sound` exported on its own (`ExportString[sound, "SVG"]`) is drawn as
    its sound box instead of the source text of all its samples.
- `FlipView[{e1, e2, …}, i]` shows the element it is flipped to in Woxi
    Studio and the Playground instead of its source text, and a click on it
    in Woxi Studio flips to the next element, on its own or inside a
    `Manipulate` body.
- A `Manipulate` control-panel `Column` or `Row` of captions and
    `ActionMenu`s lays the menus out live instead of quoting their source
    as a heading.
- An exponent that holds a stacked fraction (`TraditionalForm[Exp[-(t/c)^m]]`)
    is raised clear of its base's baseline instead of hanging below the
    line, and a `Row` sets such a formula on the line of the text beside
    it — and is only as tall as the formula needs — rather than centering
    it as a whole.
- Math inside a `Text[…]` stops shrinking after the first script level:
    the exponent of a term in a fraction and the subscript of an exponent
    are as large as a first-level script instead of ever smaller.
- An unboxed `Graphics3D` of fixed width and height whose contents are a
    sheet with barely any depth (thinner than a hundredth of its longest
    side) keeps the margins of its padded box, as with the box drawn,
    instead of being stretched until it touches all four edges.
- A `Trigger` control in Woxi Studio sweeps downward when its end lies
    below its start (`{u, 0, -10, -1, Trigger}`) instead of jumping to the
    end, a step written in terms of another control (`0.035 speed`) follows
    that control also when the Trigger is laid out in a `Row`, and the
    step, reset and direction buttons named in its `AppearanceElements`
    are drawn and work.
- `EdgeDetect` and `GradientFilter` take `Method -> "ShenCastan"` (the
    gradient of a two-sided exponential), and
    `EdgeDetect[…, "StraightEdges" -> s]` keeps only the edges on straight
    lines, picked with a Hough transform. Both left the call unevaluated.
- `Pane[content, {w, h}, Scrollbars -> True]` keeps content larger than
    its box at its own size behind scrollbars taken out of the box, instead
    of ignoring the option and cutting the content off; `Automatic` draws
    a bar only on an axis that overflows and `{horizontal, vertical}` sets
    the two apart. Woxi Studio scrolls such a `Manipulate` body for real.
- `GraphicsRow[…, ImageSize -> …]` of pictures that each fix their
    `ImageSize -> {w, h}` keeps their sizes in proportion and scales them
    together to fit the row (a 100 x 200 chart beside a 175 x 200 plot was
    drawn as wide as the plot), a negative `Spacings` draws neighbors over
    each other, and what that pushes past the row's margin is cut off.
- `BarChart` leaves out the `ChartLabels` under the bars when the ticks
    are turned off (`FrameTicks -> None` on a framed chart, `Ticks -> None`
    otherwise), as they are the category axis' tick labels.
- `Show` of a framed `BarChart` no longer numbers the frame's category
    edge.
- A translucent `Sphere` in `Graphics3D` has a smooth, round rim: it is
    tessellated about the line of sight like an opaque one, where it used
    to show a saw-toothed band along its outline.
- Woxi Studio keeps re-running a `Manipulate` body that rewrites a
    variable named in its `TrackedSymbols` (a simulation stepping itself
    with `tick += del` behind a "run" button), where it stopped after a
    single step.
- A `Point` whose center lies on the edge of a clipped plot range (a
    marker at the end of a plotted domain, say) is drawn as a whole disk
    like in Wolfram instead of being cut in half at the frame.
- A `Graphics` title is set in `TraditionalForm` like a `Plot` title:
    `PlotLabel -> Row[{Log[n], " (base ", 10, ")"}]` reads `log(n) (base 10)`
    and `PlotLabel -> Sin[x]` reads `sin(x)`, where both printed their input
    form. A built-in with a notation of its own is written in it as a
    title, frame or axes label (`Prime[n]` is pₙ, `Fibonacci[n]` Fₙ,
    `Floor[x]` ⌊x⌋, `BesselJ[2, x]` J₂(x)), also under a `Style`. A number
    in a `NumberForm` with an `ExponentFunction` and a stored box keep
    their typesetting among the items of a `Row` title.
- `Show[Histogram[…], …]` keeps the histogram's range padding and axes:
    the bars start a little inside the vertical axis as on the histogram
    alone, and with `AxesOrigin -> {0, 0}` the crossing is no longer
    labeled with a `0` on both axes.
- An entity a notebook stores as its icon keeps the name the icon shows:
    `ToBoxes` gives the `TemplateBox[{…}, "Entity"]` icon for it, typeset
    output draws that name in a rounded frame instead of the `Entity[…]`
    source, and a Manipulate popup menu lists entity choices by name.
- A `FrameBox` on a `DisplayForm` line of a `Column` is drawn as a frame
    instead of as `[content]` text.
- Woxi Studio breaks the text of a `Pane[list, ImageSize -> {w, h}]`
    Manipulate body into lines at the pane's width, and breaks a bare list
    at a `ContentSize` width too.
- A plot title that is a `Row` broken into several lines by its strings
    (`PlotLabel -> Row[{"first line.\nratio ", a/b, "."}]`) stacks a
    fraction, radical or over-/underscript standing in one of its lines
    instead of flattening it to `a/b`, and sets that fraction at the
    reduced size of math inside running text.
- Arithmetic on arrays of machine-complex numbers is several times
    faster: products, quotients, `Log[b, z]` and `b^z` of the elements are
    taken directly (a zero real or imaginary part included), and a
    `SparseArray` mask applied to such an array keeps to its stored
    values — `2^sparse`, `sparse + c` and a span part `sparse[[a ;; b,
    c ;; d]]` no longer build the dense array and a rule list. A
    `SparseArray[{i_, j_} /; cond -> v, dims]` pattern rule substitutes the
    indices straight into the condition, whose constant bounds
    (`i >= (n - m)/2 + 1`) are worked out once. Filtering a 512×512
    image's Fourier spectrum in a `Manipulate` went from about 50 s to
    15 s per update in a debug build.
- A horizontal `BarChart` (`BarOrigin -> Left`) honors `AspectRatio` (the
    picture's height follows the plotting area instead of staying at the
    default), sets its `ChartLegends` column beside the image like a
    vertical chart, listing the bars from the top one down, and applies
    `LabelStyle` to its tick labels, chart labels, title and legend. A
    vertical chart's legend follows a bold `LabelStyle` as well.
- `InverseZTransform` inverts a rational function with machine-number
    coefficients through its numeric poles
    (`InverseZTransform[(0.7 z)/(z - 1.5), z, n]`), with poles at the
    origin as `DiscreteDelta` delays; it used to stay unevaluated.
- An explicit `PlotRange` side whose two ends coincide (`{0, 0}`) shows
    one unit on either side of that value, as in Wolfram, instead of an
    empty picture without axes.
- Woxi Studio: a `Column[{Control[…], Control[…]}]` written inside a
    `Row[{…}]` of a `Manipulate`'s control layout is drawn as one block of
    that line, with the row's other controls and buttons beside the column
    instead of each control taking a line of its own.
- A `Text[Style[Row[…], …]]` item whose strings hold line breaks flows
    line by line in a `Column` given an alignment, `LineSpacing -> {c, n}`
    sets the pitch of the lines of such a text and `TextAlignment` places
    them, also inside a sized `Pane`.
- `StyleForm` in tick labels, frame labels and other plot options is
    typeset like `Style` instead of showing its own source.
- An empty script slot in a string's box code
    (`"\!\(\*SubscriptBox[\(S\), \(\)]\)"`) typesets as nothing in a
    graphic's `Text` instead of `Null`.
- `Style[expr, {Red, Bold, …}]` and `Style[expr, Directive[…]]` keep their
    color, weight, size and background inside a `Framed` that sits in a
    typeset label (a `PlotLabel` written as a `Row`), and `Background` on a
    `Style` directly inside `Framed` or `Panel` is painted behind the text.
- Graph drawing: a `"LinearEmbedding"` arc rises a quarter of its
    endpoints' distance (its control point half of it, which the picture
    makes room for) instead of half; `EdgeStyle -> {edge -> {d1, d2}}`
    applies a list of directives to its edge instead of ignoring it; a
    `VertexShape` picture is as large as `VertexSize` says; and two edges
    leading away from one vertex are drawn as a tree with that root on top
    instead of a horizontal path.
- `Infix`, `Prefix` and `Postfix` print as the call in the script-mode
    display and `Print`, like wolframscript, and are laid out only by
    `ToString` (and in boxes). There an operand binding no tighter than
    the wrapper's precedence is bracketed (`(a + b) ~f~ (c d)`,
    `f@ (a!)`), `Infix[f[a, b]]` reads `a ~f~ b`, a bare list uses
    `~List~`, a list of operators is shown between each pair, and a call
    with fewer than two operands, a precedence that is not a machine
    integer (`Infix::intm`) or an invalid grouping (`Infix::group`) keeps
    its function form. In boxes the operands are bracketed by the
    operator's own precedence (`a b + c` but `(a b)*c`), an operator the
    FrontEnd does not know is a quoted string, and TraditionalForm boxes
    read back as the wrapper too.
- `ToBoxes[a . b]` is the infix row `a . b` (bracketed as a power base)
    and a call with a compound head (`f[a][b]`, `(a + b)[c]`) boxes as a
    row instead of a string. `Transpose[m, perm]` of something that is not
    an array stays unevaluated without a `Transpose::tperm` message.
- `Tube[pts, r, VertexColors -> {c1, c2, …}]` blends the colors along the
    tube instead of drawing it in the plain color, each color given as a
    color or a list of directives, and an option right after the curve
    (`Tube[pts, VertexColors -> …]`) is no longer read as a radius of zero.
- `\[RightArrow]` (`→`, U+2192) is the inert infix operator `RightArrow`
    like in Wolfram, no longer a spelling of the rule arrow: `a → b` is
    `RightArrow[a, b]`. `\[Rule]` and `\[RuleDelayed]` are accepted
    right after `/.` (`expr /. x \[Rule] 3` was a parse error), and
    `<|a \[Rule] 1, b :> 2|>` keeps its delayed entry.
- Heads that only stand for an operator character (`RightArrow`,
    `Equilibrium`, `CupCap`, …) are written infix in `TraditionalForm`
    boxes and in the labels and legends of a graphic, where they read
    `RightArrow(a, b)`.
- `Show` draws each plot's `PlotLegends -> Placed[labels, pos]` legend at
    its own position instead of stacking every entry at the first plot's.
- `ArrayPlot` keeps its automatic margin between the cells and the frame
    even on all sides under an explicit `AspectRatio`.
- Woxi Studio gives an immediate assignment or rule in a `Manipulate`
    body that mentions a control its own pattern variables
    (`f[t_] = g[n, t]` is `f[t$_] = g[n, t$]`, as the lexically scoped
    controls make it in Wolfram), so a value the global `t` holds — a loop
    counter, say — no longer leaks into the definition.
- `AxesStyle` styles the axes of 3D plots and `Graphics3D`: a color, a
    font size, `Bold` or `Italic` reach the axis line, its label, its tick
    marks and its tick labels (`TicksStyle` still overrides the ticks), and
    `{sx, sy, sz}` styles the three axes separately.
- `RotationTransform` and `RotationMatrix` by a machine-real angle about
    a 3D axis, and a `TransformationFunction` of machine reals applied to
    points, are computed in machine arithmetic instead of through the
    symbolic formula: a loop of a few thousand rotations (a turtle drawing
    a branching structure) took over a minute and now takes seconds.
- An unboxed `Graphics3D` of fixed width and height whose contents run
    along one axis only (a straight line parallel to it) is fitted with
    the ranges made up for the other two axes, so the line is drawn
    centered and clear of the frame as in Wolfram's pictures, instead of
    from corner to corner.
- Expanding and summing large expressions in undefined functions
    (`Expand[g[a, b] sum]`, `-sum`, `Sum[…]` over sums of products like
    `4 g[a, b] g[c, d]`) is faster and takes less memory: the terms are
    built and ordered once from the ranks of their few distinct calls
    instead of being sorted, compared and copied term by term, and
    `f[k] = value` stores a long value as evaluated like `x = value` does.
    Calls of a user-defined function no longer copy all of its rules, and a
    `Sum` or `Block` over a symbol without definitions no longer makes every
    large stored value evaluate anew.
- `ListContourPlot` keeps a lone spike in the data from stretching its
    automatic contour levels, clipping the value range where a `ListPlot`
    of the same values clips its y range, and interpolates an array
    linearly over a triangulation of its nodes instead of bilinearly over
    each cell.
- `ContourPlot`, `DensityPlot` and the vector and stream plots report the
    x/y `PlotRange` axis by axis as Wolfram does: the domain as written by
    default (`{{0, 3}, {0, 3}}`, not `{{0., 3.}, {0., 3.}}`), `All` kept,
    and an explicit range numericized.
- `ToBoxes[HoldForm[expr]]` wraps the boxes in `TagBox[…, HoldForm]`, and
    the boxes of a power put brackets around a base like `a!`, `a^b` or
    `f'`; the 2D OutputForm keeps a factorial base bare (`a!` under the
    exponent).
- `CovarianceFunction` and `CorrelationFunction` of an `ARProcess`,
    `MAProcess` or `ARMAProcess` take their closed forms at a symbolic lag
    (`CorrelationFunction[ARProcess[{a}, v], h]` is `a^Abs[h]`), and
    `CorrelationFunction[proc, s, t]` of these processes evaluates.
- A `ListPlot` with `Filling` keeps its stems in its own primitives
    (`Cases[plot, _Line, Infinity]`), not only when layered with `Show`,
    drawn at `Opacity[0.3]` as in its picture.
- Contour plots split a saddle cell along the same diagonal for the
    shaded bands and the contour lines, which could previously join
    opposite pairs of corners and run lines through a band.
- Woxi Studio deals a `Manipulate`'s `ControlPlacement -> {pos1, pos2, …}`
    out over the whole control panel: captions take a turn like controls,
    a `Delimiter` stays with the item before it, and the list starts over
    when it runs out, so `{Left, Right}` puts two sets of controls in a
    column on either side of the output. Only the first named controls
    were placed and the rest landed above the output.
- A negative `Spacings` of a `GraphicsRow`, `GraphicsColumn` or
    `GraphicsGrid` overlaps the cells at an even pitch instead of butting
    them together, and `ImageSize -> {w, h}` is the exact size of a
    `GraphicsRow` and `GraphicsColumn` too, the cells centered in it.
- A `Line` running far outside an explicit `PlotRange` (a hyperbola from
    `ParametricPlot` sampled next to its pole, combined under `Show`) is
    cut near the picture instead of being written to the SVG with
    coordinates billions of pixels away; Woxi Studio drew such a picture
    blank.
- A `Manipulate` control label padded with a spacer
    (`"name" Spacer[12]`) shows its text in Woxi Studio instead of
    `name*Spacer[12]`.
- `ContourPlot` draws every curve of a list that mixes equations with
    plain expressions (`{f == c, {g, h}}`, each expression as its zero
    contour) and of an entry that only evaluates to a list (a `Which`
    choosing between curve lists); such a list drew at most the
    expressions and often nothing.
- An equation `ContourPlot` keeps the margin between its domain and its
    frame under `Show` (`PlotRangePadding` and the domain as `PlotRange`
    are options of the result), so a curve along the domain's edge is no
    longer hidden under the frame once something is added to the plot.
- A `Manipulate` point `Locator` whose corner names other controls
    (`{{p, …}, {0, 0}, {w, h}, Locator}`) follows them in Woxi Studio:
    the point stays draggable over the whole box after `w` or `h` grows.
- `PolyhedronData["Dodecahedron", "NetFaces"]` is the familiar net of two
    six-pentagon rosettes joined along one edge and
    `PolyhedronData["RhombicDodecahedron", "NetFaces"]` a zigzag strip of
    twelve rhombi, both with exact coordinates, instead of a breadth-first
    unfolding; `"NetFaces"` of a solid with a predefined net now agrees
    with its `"NetCoordinates"` and `"NetFaceIndices"`.
- `ContourPlot3D`, `RegionPlot3D` and `ListContourPlot3D` draw the empty
    box with its axes and labels when no point of the range is on the
    surface (or in the region), as wolframscript does, instead of failing;
    a `Manipulate` over such a plot went blank at those control values.
- A `Text[…]` item of a `Grid` starts at script level 0 again: a fraction
    in it keeps the text size and a `∑`/`∏` in it stacks its limits under
    and over the sign, instead of being set one level deep like the
    grid's other items.
- 2D text output parenthesizes a power base that prints with an operator
    of its own (`(a b)^c`, `(a/b)^c`, `(a^b)^c`, `(a!)^2`), and sets the
    exponent of a tall base on the row above its baseline
    (`(1 + 1/x)^2`). The one-line text of a `Row`/`Column` item does the
    same, parenthesizes a product denominator and writes a held `Product`
    with `∏`.
- `ContourPlot`, `ListContourPlot` and the density / volume plots read
    `Contours -> {Automatic, n}` as at most `n` automatically chosen round
    levels; it was taken for a list of explicit levels, leaving the lone
    level `n`.
- A `Graphics3D` `PlotRange` with an interval of no extent on one axis
    (`{{-25, 25}, {0, 0}, {-25, 25}}`) frames that axis by the contents and
    keeps the explicit intervals of the others; the whole range was
    dropped, so the scene filled its frame.
- An unevaluated `Transpose` and `ConjugateTranspose` is typeset as a
    postfix superscript mark (`mᵀ`, `m†`, an operator operand bracketed)
    through the FrontEnd's template, `TemplateBox[{m}, "Transpose",
    SyntaxForm -> SuperscriptBox]` (`"Transpose2"` with a permutation), in
    `ToBoxes`, notebook output and picture labels, instead of the
    spelled-out head. `Conjugate` takes the `z*` template in
    TraditionalForm only, like in Wolfram.
- `ParametricPlot` applies a `ColorFunction` that declares four
    parameters (`Function[{x, y, u, v}, …]`) to a curve as well as a
    region; the curve was drawn black.
- `NSolve` lists the solutions of a system with radicals descending by
    the values of its radicals (each one a further unknown ahead of the
    variables), so `Last` of the equilibria of a restricted three-body
    problem is the point between the two masses, as in wolframscript.
- A large `Point` in a 3D picture is drawn whole over the surface faces
    behind it: a marker floating above a `Plot3D` surface was placed in
    the depth order by its center alone, so the faces next to it were
    painted over part of its disc.
- Woxi Studio windows show the Woxi app icon in the title bar and
    taskbar instead of the platform's generic default icon.
- `StringContainsQ`, `StringCount`, `StringPosition` and `StringCases`
    search a long text in one pass: a pattern that is absent or sparse in a
    few hundred kilobytes took seconds, the search restarting at every
    character.
- `Text` (and a text `Inset`) in `Graphics` is set at 10 points when no
    style gives a size, as wolframscript and the front end draw it, instead
    of 14 points; labels are measured, wrapped and padded for at that size.
- `RevolutionPlot3D` draws every curve of a nested curve list
    (`{{r1, z1}, {r2, z2}} /. sol` with a list of solutions was an empty
    picture), hands its `ColorFunction` all of `x, y, z, t, θ, r`, labels
    its axes with `AxesLabel` and pads its automatic range by
    `Scaled[0.05]`, so ticks at the surface's extremes are drawn.
- `FaceGrids` are drawn by the surface plots (`Plot3D`,
    `RevolutionPlot3D`, …) as well as `Graphics3D`, and `FaceGridsStyle`
    sets their color and thickness.
- `Tooltip[shape, label]` inside a `Graphics` records its label on the
    drawn shape, and Woxi Studio shows it while the pointer rests on the
    shape in a Manipulate's picture — diagrams that explain their parts
    through tooltips are readable again.
- Curves whose coordinates come from a piecewise complex map
    (`ParametricPlot[{Re[f[t + I b]], Im[f[t + I b]]}, …]` with `f` an
    `If` or `Piecewise` over `Re`/`Im`) are sampled with compiled machine
    arithmetic rather than evaluated symbolically per point, which draws
    such plots several times faster.
- `Show[plot, Graphics[…]]` of a plot spanning `PlotRange -> All` keeps
    the margin the plot left around its own data instead of the narrower
    padding of a bare `Graphics`, so the picture stays the size the plot
    drew itself in.
- A two-parameter `ParametricPlot` keeps its `ColorFunction` when a `Mesh`
    is set, draws `MeshFunctions` as level curves, honors `BoundaryStyle`
    and a `PlotStyle` opacity on colored cells, and evaluates each point
    once (a `PlotPoints -> 140` region no longer takes minutes). `Show`
    evaluates a plot given to it once instead of three times and keeps the
    first of a repeated option of the graphic (`Axes -> False`).
- `Cases`, `Position`, `Count`, `Level`, `FreeQ` and `MemberQ` look inside a
    plot that is nested in another expression (`Cases[{plot}, _Line, Infinity]`,
    `Cases[FullForm[plot], …]`) instead of treating it as an atom.
- A `ContourPlot`'s first part is `{GraphicsComplex[…], {}}` like in
    Wolfram, so `plot[[1, 1, 1]]` is the point table.
- A `Cuboid` of zero thickness (`Cuboid[{0, 0, 0}, {4, 2, 0}]`, a common
    way to draw a ground plane) is filled instead of drawn as a bare
    outline. Under `FaceForm[front, back]` the outside of a `Cuboid` takes
    the front color, not the back one, and a plain color after the
    `FaceForm` colors a `Sphere`, `Cylinder` or `Cone`.
- A `Cylinder` or `Cone` cut open by the `PlotRange` of a 3D scene keeps
    the outline of its end circles inside the box. 3D axes crossing at an
    `AxesOrigin` carry their `AxesLabel`s at their far ends instead of
    piled up on the crossing point.
- A `Text` label in a plot's `Prolog` or `Epilog` whose `Row` holds a
    quotient (`Text[Row[{"y = 1 + ", 1/x}], pos]`) stacks the numerator
    over the denominator as it does in `Graphics`, instead of printing
    `1/x` on one line.
- Machine results far past the machine range stay numbers: `Exp[30000.]`
    is `6.83…*^13028` and `Exp[1.*^9]` is `8.00…*^434294481` instead of
    `Infinity` (the limit rose from a decimal exponent of 10^4 to 6*10^8).
    A product of an underflowed and an overflowed factor is therefore `0.`
    rather than `Indeterminate`, so a plotted curve such as
    `E^-a (E^a - 1)` no longer breaks off where `E^a` overflows. Numbers
    with huge exponents are stored compactly, so arithmetic on them takes
    the same time as on any other arbitrary-precision number.
- A `Framed` around a captioned picture (`Framed[Labeled[graphic, …]]`) or,
    under `Text`, around a table (`Text[Framed[Grid[…]]]`) keeps its border
    in notebook output instead of showing the bare content.
- An unboxed `Graphics3D` of fixed `ImageSize` with a pinned `PlotRange` or
    explicit `ViewPoint` that is a cell of a `Grid`, `Row`, `Column` or list
    fills its cell by the box outline instead of being framed by its
    sphere (about 0.7× the size).
- `Tube[BSplineCurve[pts, r]]` takes a single radius written as the
    curve's second argument as the tube's radius.
- `Series[Sinc[u], …]` expands where `u` vanishes (`Sinc[x]` about 0,
    `Sinc[x - 2]` about 2) instead of printing `Power::infy` messages.
    `Normal` of a series returns one flat sum, so `Part` picks its terms
    (`Normal[Series[Cos[x], {x, 0, 6}]][[2 ;; 3]]`).
- `HorizontalGauge`/`VerticalGauge` draw `GaugeMarkers -> "BarMarker"` as
    thin bars, fill a rounded face panel for `GaugeFaceStyle` (a named face
    such as `"GlassRectangle"` or a color) and show a `GaugeLabels` title
    (`Placed[label, Top | Bottom]`).
- A Manipulate `Animator` control over an unbounded range
    (`{t, 0, Infinity, dt, Animator}`) plays its variable on forever with
    play/pause and reset buttons instead of looping a 0..2π slider.
- 3D scenes whose hidden faces cross one another no longer draw the faces
    of a solid before the hidden parts behind it: stacks of slabs poking
    out of a cube are drawn emerging from its faces instead of wholly over
    them.
- A `NumberForm[x, {n, f}, NumberPadding -> {" ", "0"}]` readout in a
    `Text@Row` or grid keeps its left padding, so the label stays the same
    width as the value changes. `ToBoxes` of such a `NumberForm` around an
    arbitrary-precision number (`N[1, 4]`) typesets its padded digits.
- `Column` honors `ItemStyle`: a single style (`Directive[24, Bold, Red]`)
    styles every item, a list styles the items in turn. A fixed `ItemSize`
    width is the column's whole width, and stacked boxes (framed items,
    rows of them, sized panes) are set 6 pt apart as stacked pictures are,
    with or without an alignment argument.
- `Text[TraditionalForm[Style[Grid[…], 24]]]` (and any `Style` around a
    `TraditionalForm` of a styled layout) typesets the grid instead of
    printing its source.
- A `Pane[…, {w, h}]` of numeric size around a `Text`-wrapped table (or
    inside `Text`) is drawn as its full `w`×`h` box with the table aligned
    inside, so a Manipulate body sized this way no longer shrinks to the
    table or changes size as its controls move.
- A `TransformationFunction` applied to a geometric region (`Cylinder`,
    `Sphere`, `Ball`, `Disk`, `Circle`, `Cone`, `Line`, `Polygon`, …) maps the
    region's points and keeps the primitive, so a rotated `Cylinder` is drawn.
- The solid head of `Arrow[Tube[…]]` is sized by the scene's box and runs
    along the curve, so short axis arrows and finely sampled arcs keep a
    visible head. `Style[Text[…], Italic]` slants 3D labels.
- `RandomVariate` and `RandomReal` draw samples from
    `SkewNormalDistribution[μ, σ, α]`.
- Plot labels keep runs of spaces (`Row[{x, ",", "    ", y}]` as a
    `FrameLabel`) instead of collapsing them to one blank in the SVG.
- `NDSolve` follows a fast transient right at a start of 0 over a long
    domain (a rate that is huge only while the state is tiny), instead of
    giving up or stepping across it with a wrong result.
- A subscripted symbol in an axis or plot label sets its single-letter base
    in italics, and `PlotLabel` typesets plain mathematical labels (`x`,
    `f[x]`, `Sin[x]`) in `TraditionalForm` like `AxesLabel` does.
- `ParametricPlot` breaks a curve at the poles of its coordinates
    (`{Sec[t], Tan[t]}` at `t == Pi/2`) under the default
    `Exclusions -> Automatic`, instead of joining the branches with a line.
- A capital letter typeset in a box label (`"\!\(\*SubscriptBox[\(E\), \(0\)]\)"`)
    stays the letter `E₀` in Manipulate controls instead of turning into the
    constant glyph `ⅇ₀` (likewise `I`, `Pi`, `Degree`, …).
- `Graphics3D` `Text` labels and plot labels keep the blanks padding their
    text (`Text["  axis", pos]`) instead of SVG dropping them.
    3D plot labels keep them too.
- `ParametricPlot3D` honors the first of a repeated option, as Wolfram does,
    so `PlotStyle -> {Tube[r]}, …, PlotStyle -> s` draws the curve as a tube.
- A standalone `LineLegend` draws relative `Thickness`/`Dashing` samples at
    the weight of the plotted curves, honors `LabelStyle`, sets its labels in
    a proportional face, and continues a multi-line label under its own
    first line.
- `Show` keeps a curve's `ColorFunction` on that curve alone: a plot merged
    with it keeps its own color, and the colored curve stays colored when a
    `Graphics` comes first (drawn with `VertexColors`).
- A plot title holding a fraction (`Style[Row[{"P = ", q^(1/e)}], 12]`,
    `Graphics[…, PlotLabel -> a/b]`, or the title `Show` keeps from a
    combined plot) stacks the numerator over the denominator, as
    `TraditionalForm` sets it, instead of writing `1/e` inline.
- `Text[Row[…]]`, `Text[Column[…]]`, `Text[Grid[…]]` and `Text["…"]` set
    their text in the proportional text face, and fixed-size `Pane`s wrap
    such text by its proportional width, so a sentence that fits the pane
    stays on one line.
- `Arrow[{path1, path2, …}]` in `Graphics3D` draws one arrow per point list,
    and named `Arrowheads` sizes (`Small`, `Medium`, …) size 3D arrowheads.
- `Column[…, "Center"]` reads the string alignment like the symbol.
- In notebooks, `SetOptions[$FrontEnd, …]` accepts front-end options such as
    `DynamicEvaluationTimeout` without an `optnf` message.
- `ImageSize -> {Automatic, h}` adds the margins of `ImagePadding` or a
    frame to the width the drawing's shape gives, instead of taking them
    out of it.
- Woxi Studio fits a picture of automatic size that is taller than a
    Manipulate's `ContentSize -> {w, h}` area to that height.
- `Magnify[image, s]` shows the image at `s` times its size in notebooks
    (also inside a fixed-size `Pane`), and `ExportString` draws it at that
    size, instead of showing no picture.
- A `Grid` of pictures with `FrameStyle` keeps the framed picture layout and
    draws its frame lines in that style, instead of spacing the pictures like
    a text table.
- The legacy `PlotLegends`` package's `ShowLegend` draws its boxed legends
    (`{icon, label}` rows or a color gradient) with `LegendPosition`,
    `LegendSize`, `LegendShadow`, `LegendBorder` and `LegendBackground`.
- `Manipulate` controls with a real `{min, max, step}` range take their
    values from `Range` (`min + k step`), and an initial value matches a
    choice the way `SameQ` does, so `{{a, 1.8}, 1.6, 2, 0.1}` lights `1.8`.
- The automatic layout of `Graph` and `GraphPlot` draws a large tree (more
    than 32 vertices) with a spring-electrical embedding of unit-length edges,
    as Wolfram does, instead of squeezing it into layers of overlapping disks.
- `Text[Pane[Style[str, dirs…], w], pos]` honors the `Style` inside the
    `Pane`: its font size and `TextAlignment` apply, the text wraps at `w`
    points by the glyph widths of that size, and left- or right-aligned lines
    hang from the pane's edge.
- `GraphPlot` gives a computed layout in Wolfram's units (edges 1 long on
    average, starting at the origin) to its rendering functions and to
    graphics `Show`n with it, so a caption placed at the center of a drawn
    cycle lands there. A graph with explicit `VertexCoordinates` is likewise
    drawn in the caller's coordinates.
- `Plot3D[…, AxesLabel -> Automatic]` names the two variable axes in
    `TraditionalForm` (italic letters) and leaves the value axis unlabeled,
    instead of adding an upright `z` label.
- Woxi Studio draws the controls of a custom Manipulate layout
    `Row[{Place[1], Spacer[…], Place[2]}]` side by side on one line.
- `Column` stripes its rows with a background list
    (`Background -> {c1, c2, …}` or the cyclic `{{c1, c2}}`) instead of
    dropping it.
- `Apart` splits rational functions with symbolic coefficients over
    quadratic and repeated factors (`1/(s (s^2 + a^2))`), and
    `InverseLaplaceTransform` uses it, so `1/(s (s^2 + Pi^2))` inverts.
    A sum of time-shifted terms (`1/s - E^(-2 s)/s`) inverts term by term.
- Woxi Studio and PNG/PDF export draw italic text slanted:
    `Style[…, Italic]`, `FontSlant -> Italic` and TraditionalForm variables
    use bundled italic and bold-italic Atkinson Hyperlegible Next faces
    instead of falling back to the upright ones.

- `GraphPlot` of a rule list ignores the edge directions when laying the
    graph out, as it already did when drawing it, so a directed acyclic list
    (a grid of rules pointing right and up) comes out as a grid instead of in
    layers.

- `Grid` and `Column` read a flat `ItemSize -> {w, h, …}` with more than
    two entries as `{w, h}`, so every column gets the `w`-em width instead of
    only the first one.

# 2026-11-08 - 0.4.0

Version 0.4.0 improves package and notebook compatibility: contexts keep
package definitions separate, Rubi loads unmodified, and the WLJS Notebook
backend gets past module loading. Symbolic algebra gains complete
multivariate factorization and more reliable equation solving. Woxi Studio
handles more typeset input and interactive controls, while a new language
server brings diagnostics, navigation, formatting and code actions to editors.

## Woxi Studio & Wolfram Demonstrations

- A `Manipulate` choice label that sets a matrix among its words
    (`Row[{"mapped by ", Dynamic@MatrixForm[m]}]`) is typeset as a picture,
    and a `Dynamic` inside a choice label follows the values the body assigns.
- `Show[…, ImageSize -> {w, h}, AspectRatio -> Full]` stretches the drawing
    over the whole picture, and a flat automatic plot range opens up before an
    explicit `PlotRangePadding` pads it.
- `Manipulate` supports color controls with an initial color but no range
    or choice list. Scalar and `Slider2D` bounds can depend on other controls,
    including through `Dynamic` wrappers.
- Explicit `RadioButtonBar` controls keep their button layout. A
    `PopupMenu[Dynamic[var], choices]` inside a body becomes an interactive
    control, with choices resolved through surrounding scopes and refreshed
    when dependent controls change.
- Control labels and choices typeset `Dynamic`, `Grid`, `TableForm`,
    `TextGrid`, `Framed`, `Labeled`, radicals and arithmetic over layout
    expressions. Intentionally blank labels stay blank.
- Notebook input reads typeset definite and indefinite integrals,
    `DifferentialD`, `Piecewise` grids, inline box escapes and quoted strings.
    Pasted `InputForm` results inside `InterpretationBox` are interpreted as
    their values rather than opaque display wrappers.
- Prose cells preserve grouping in fractions, omit empty subscript bases,
    and render overscripts, accents and prefix scripts. Invisible script
    bases and non-printing named characters no longer appear as text.
- Derivatives display as prime marks in StandardForm and TraditionalForm,
    with explicit orders for higher and multivariate derivatives.
    TraditionalForm renders standalone negative powers as fractions.
- All previously unreadable or unrunnable cells in Wolfram's 41-notebook
    *Introduction to Calculus* ebook now read and run. Some computations
    still remain less fully evaluated than in Wolfram.

## Plotting & graphics

- `ListPlot` accepts per-series `Joined` flags. `ParametricPlot` handles
    lists of conditional curves whose hidden entries evaluate to `{}`.
- `ContourPlot` and `DensityPlot` honor `RegionFunction`, `FrameLabel`
    and `Epilog`. `ContourStyle` reaches both function and equation forms
    and survives composition with `Show`.
- A flat `PlotRange -> {min, max}` applies to every axis. Plot options such
    as `ImageSize -> 400 {1, 1}` are evaluated before use, and 3D camera
    options accept `Dynamic` wrappers around `ViewPoint` and `ViewAngle`.
- Visual hosts display the graphic returned by an expression, rather than
    the last graphic drawn during evaluation. A `Tooltip` around a graphic
    inside a layout draws its content, and styling a layout no longer
    replaces embedded graphics with placeholders.
- Plot and control labels preserve typesetting wrappers, nested
    `NumberForm`, font families and explicit font sizes. `Style` sizes and
    `Spacer` widths use printer's points; explicit sizes override named
    styles. Negative real coefficients print as subtraction.
- `PieChart` supports `LabelingFunction`, structured labels and radial
    placement, including outside callouts with leader lines. `Inset` anchors
    can mix numeric and symbolic coordinates, such as `{0.8, Center}`.
- `Disk[c, Scaled[r]]` scales its radius by the plot width. `Graphics3D`
    draws `InfiniteLine`, `HalfLine`, `InfinitePlane` and `HalfPlane`, clipped
    to the existing picture range without enlarging it. Lists of sphere
    centers and `Ball` primitives render correctly.
- 3D `Scale` acts about the object's bounding-box center and supports
    unequal scale factors for curved primitives. `EdgeForm` colors face
    outlines and curved primitives' end circles, retaining opaque outlines
    around transparent faces.
- `RegionPlot3D` retains a symbolic `GraphicsComplex`, so its surfaces can
    be extracted, transformed and combined with other 3D primitives.
- `PolyhedronData` adds `RhombicHexecontahedron` and
    `GreatStellatedDodecahedron`, with `MathematicaSpikey` as an alias for
    the former. The rhombic hexecontahedron includes exact measures and its
    62 vertices, 120 edges and 60 faces. Polyhedron truncation follows
    Wolfram's edge order.
- Graphs honor callable, named, per-edge and `None` forms of
    `EdgeShapeFunction`, passing the edge object to the callback and keeping
    directives scoped to that edge. `GraphPlot` accepts
    `Method -> "CircularEmbedding"`; an explicit `GraphLayout` takes priority.

## Calculus, algebra & equation solving

- `Factor` completely factors multivariate polynomials, including repeated
    factors and non-polynomial atoms treated as variables. For example,
    `Factor[Expand[(a + b + c + d)^3]]` returns `(a + b + c + d)^3`.
    Large coefficients no longer cause unbounded trial division or premature
    failure of factor lifting.
- Rubi, the rule-based integrator, loads unmodified and integrates. The
    [Rubi guide](tests/cli/rubi.md) describes setup and remaining limitations.
- `Solve` isolates exponential, logarithmic and trigonometric terms even
    when they appear inside quotients or sums. Polynomial systems use
    elimination and resultants, preserving distinct and repeated roots.
    Radical equations are checked against the original equation so that
    extraneous roots, such as the candidate for `Sqrt[x] == -1`, are rejected.
- `Minimize` and `Maximize` retain real critical points obtained from
    periodic solution families. `FindMinimum` and `FindMaximum` accept
    bounded variable specifications in both single- and multivariable forms.
- `FindRoot` evaluates held equations before inserting trial values,
    accepts singleton-list residuals, and tracks the best multivariate
    iterate rather than exhausting iterations after residual improvement
    stops.
- `DSolve` handles separable first-order initial-value problems, selecting
    the branch fixed by the initial condition. The corresponding form
    without an initial condition still remains unevaluated.
- Integer `Reduce` canonicalizes linear Diophantine results, parameter
    membership and variable order. Integer `FindInstance` searches systems
    with three or more variables.
- `RootReduce` and `MinimalPolynomial` keep rational polynomials in one
    algebraic root inside that root's field, avoiding repeated resultant
    degree growth. Remaining resultants use big-integer determinants and
    interpolation, preventing intermediate `i128` overflow.
- `Resultant` expands its output. `Coefficient` recognizes structural
    quotients, numeric ordering compares values across number types, and
    negative unit rational factors distribute their sign into sums where
    Wolfram does.
- `DifferenceDelta` and `DifferenceQuotient` of cosine use the correct
    phase. Parentheses preserve nested binary `Cross` products instead of
    flattening them into a higher-arity call.
- `Interpolation` accepts flat `{x, y, z}` data triples, reconstructing a
    2D grid with interpolation orders 1–3 and per-axis order settings.

## Special functions, statistics & number theory

- `FunctionExpand` reduces incomplete Gamma functions of positive integer
    order to elementary expressions. Orders requiring `ExpIntegralEi` or
    `Erf` remain unchanged.
- Inverse trigonometric functions applied to their forward functions at
    exact real arguments reduce into the principal range; for example,
    `ArcSin[Sin[2]]` is `Pi - 2`.
- `LinearModelFit` exposes `ParameterTableEntries`, `ParameterErrors`,
    `ParameterTStatistics` and `ParameterPValues`, using the OLS covariance
    and Student-t distribution.
- Constants stored in variables, including `Pi`, `E` and `Degree`, reach
    arbitrary-precision evaluation and `RealDigits` just as literal
    constants do.
- `GeometricTest` treats concurrency projectively, including parallel
    lines, and checks congruence and similarity with the supplied vertex
    correspondence for arbitrary polygons.

## Lists, arrays & structured data

- `Table` and `Array` splice `Sequence` and `Splice` results and remove
    `Nothing`, sharing the same list-construction rules as ordinary lists.
- `ParallelSelect` and `ParallelCases` support the forms of `Select` and
    `Cases`, including count and level specifications. As with Woxi's other
    parallel combinators, evaluation delegates to the sequential operations.
- `Length` handles operator forms through their canonical structure: rules
    have length 2, while complex numbers remain atoms of length 0. `FreeQ`
    looks inside rules, comparisons and pure functions.

## Strings, dates, import & export

- Named characters cover Wolfram's full table of 1,100 names, including
    names containing digits, long arrows, pictographs, musical accidentals
    and astronomical symbols. Six-digit `\|HHHHHH` string escapes decode
    characters outside the Basic Multilingual Plane in source and notebook
    input.
- `DeleteStopwords` preserves surrounding whitespace and punctuation and
    reports invalid argument types. `DateObject[date, granularity]` retags an
    existing date; `MidDate` returns exact integers for whole-second midpoints.
- `FileNameJoin` normalizes a single path string, and `FileNameSplit`
    preserves interior empty segments. `FileNames` accepts nested lists of
    string patterns, alternatives and regular expressions, using Wolfram's
    string-pattern wildcard semantics.
- Recursive `FileNames` searches support integer depths, `Infinity`,
    exact levels `{n}` and ranges `{n1, n2}`. Searches below a relative
    directory retain relative paths instead of returning only base names.
- File operations consistently resolve relative paths against
    `SetDirectory`, including imports, exports, streams, searches, metadata
    queries and file or directory mutations.
- File names beginning with `!` open command pipes. Reading streams advance
    as the command produces lines; writing streams feed the command's stdin,
    and `Close` ends input or stops a still-running reader. File-taking
    functions, including `Import`, `Get`, `Put` and `PutAppend`, accept these
    command forms too.
- `WriteLine` writes a string plus a newline to the same channels as
    `WriteString`, including files, pipes and standard output or error.
    `InputString` and `Input` read stdin when the CLI owns it and return
    `EndOfFile` when exhausted; embedders without stdin retain that result.
- `Get` returns the evaluated expression itself, preserving strings and
    `Null` instead of reparsing display text. `$InputFileName` and
    ``System`Private`$InputFileName`` identify the file currently being read,
    with the previous value restored after nested reads.
- Explicit import format names select the format rather than an element:
    `Import["data.csv", "CSV"]` behaves like `Import["data.csv"]`, while
    `{"CSV", "ColumnLabels"}` selects the column-label element.
- `PacletDirectoryLoad` and `PacletDirectoryUnload` manage paclet search
    directories. `Needs`, `Get` and `FindFile` resolve context names through
    paclet Kernel extensions and `$Path`; `Needs` skips loaded contexts and
    validates its arguments.
- Message templates fill unnumbered argument slots as well as numbered
    ones. Held trailing semicolons retain their empty statement without
    printing an extra `Null`, and pattern tests print with the parentheses
    needed to read them back correctly.
- The REPL uses OutputForm precision and notation while preserving full
    values in `%` and `Out[]`. `woxi eval` retains round-trip InputForm.

## Images & audio

- `Image` validates channel counts against its color space rather than
    silently reinterpreting the data. Gaussian noise in `ImageEffect` is no
    longer clipped to `[0, 1]`, avoiding bias at the endpoints.
- `Play` accepts options and synthesizes at the requested `SampleRate`.
    Sounds inside `Grid`, `Column` and `Row` display a play button and
    waveform in visual hosts instead of their source expression.

## Robustness & conformance

- Symbols resolve against `$Context` and `$ContextPath` when input is read
    and retain their full names. Package-private helpers no longer collide,
    explicitly qualified global symbols stay global, and exported names
    become visible through `EndPackage`.
- Context-aware operations include `Context`, `Contexts`, `Names`,
    `Remove`, `Symbol`, `ToExpression`, `Definition`, `DownValues` and
    `Information`. Symbols print with enough qualification to round-trip;
    shadowing and invalid symbol queries report the appropriate messages.
    `Information[sym, "Property"]` returns individual properties.
- `Block` localizes definitions, options, messages and attributes as well
    as own values, then restores them and reevaluates its result. `ClearAll`
    uses the same removal logic and also clears messages.
- Tagged definitions recognize tags through pattern wrappers. Assignments
    consult upvalues on both sides, and arithmetic upvalues apply to
    `Minus`, `Subtract`, `Divide` and their operator spellings.
- Conditional definitions retain guards inside `With`, `Module` and
    `Block`, coexist with fallback rules, and no longer gain incorrect
    literal-rule precedence. Compound patterns retain their guards and
    bind variables inside `Rule` and `RuleDelayed` nodes.
- Orderless matching retries alternative argument bindings when a guard
    rejects the first match. Flat matching prefers bindings consistent with
    other arguments, and package-local head patterns substitute correctly.
- Anonymous head-restricted blanks no longer panic, distinct anonymous
    blanks remain distinct, and optional parameters are retained when
    definitions are stored. Defaults and pattern tests accept general
    self-delimiting expressions, not only named blanks.
- Structural replacement preserves grouping, held arguments, pattern names
    and head restrictions, and descends through application operators.
    `ReplacePart` reconstructs rule nodes correctly. `DownValues` accepts
    either rule spelling, and `DownValues[f] = {}` clears definitions.
- `MemberQ` supports `Heads` with level specifications, matches string
    elements correctly, and recognizes `Except` patterns. Held subtraction
    and division match their canonical `Plus` and `Times` forms.
- `Span` has the correct precedence, permits omitted operands after an
    operator, and supports part extraction from a parenthesized span.
    Trailing spans no longer absorb the next statement. Implicit products
    yield correctly to tighter application operators, and comments or
    whitespace between semicolons preserve empty statements.
- `Composition` respects a holding outer function, and `ToExpression`
    accepts compound wrapper heads and preserves held trailing `Null`.
    Sequence-bound pattern variables splice during substitution, including
    into local-variable lists.
- Loading `CodeParser` installs its context and symbols. Concrete syntax
    trees group bracketed tokens so internal newlines are not mistaken for
    top-level statement boundaries.
- `HoldCompleteForm` preserves fully held display expressions. `TracePrint`
    emits indented, optionally filtered evaluation steps, and tracing respects
    hold attributes. `TraceScan` prints rebuilt lists normally. `NCache`
    remains inert, retaining both its exact and approximate values.
- Storing definitions no longer keeps the definition table borrowed during
    comparisons that may read it again, avoiding a reentrant-access panic.
    `$VersionNumber` is the real-valued Wolfram compatibility version (`15.`);
    `$Version` continues to identify the Woxi build.

## Platform, performance & tooling

- `woxi lsp` provides syntax and unsupported-symbol diagnostics, hover,
    completion, definition and reference navigation, occurrence highlighting
    and document outlines. Its forgiving tokenizer handles incomplete input,
    comments, named slots, output references and leading-decimal numbers.
- The language server adds semantic highlighting, formatting that preserves
    tokens and line breaks, range formatting, spelling diagnostics and code
    actions, including fixing all occurrences of a misspelled builtin.
    User-defined names and pattern bindings are excluded from spelling hints.
- The JupyterLite kernel extension targets JupyterLite 0.8 instead of the
    removed 0.5 server plugin API.
- Python `evaluate_expr` no longer segfaults on deeply nested trees in
    unoptimized builds; it converts them or raises `RecursionError` beyond
    the 5,000-level limit.
- Python and WebAssembly builds explicitly declare the bundled `CityData`
    loader's Serde dependency and derive support. CI checks native and
    WebAssembly library builds independently of CLI features.
- Symbolic `Dot` avoids repeatedly flattening a growing sum. Rational-root
    searches cache divisor lists and use 64-bit trial division when possible.
    Dense scenes of thin cylinders use a scene-aware tessellation budget
    instead of generating hundreds of thousands of barely visible faces.
- Dependencies were refreshed across Rust, npm, Nix and GitHub Actions,
    including rand 0.10, jupyter-protocol 2, runtimelib 3, zeromq 0.6,
    rustyline 19, pyo3 0.30, criterion 0.8 and CodeMirror 6.x. resvg remains
    on 0.45 and num-bigint on 0.4 for compatibility; pest remains on 2.8
    because 2.9's per-rule stack probes slowed evaluation.
- Release checks keep package, kernel and macOS bundle versions aligned.
    The [release checklist](docs/releasing.md) covers dependency-crate
    publication, separate npm publication and verification of release assets.
    Windows graphics tests use explicit RGB byte types, and Clippy findings
    in evaluator helpers and regression tests are resolved.

# 2026-08-06 - 0.3.0

Between 0.2.0 and 0.3.0 the focus moved from growing the function library
to running real notebooks: Woxi Studio executes complete Wolfram
Demonstrations end to end, the plotters draw what wolframscript draws, and
hundreds of conformance and robustness fixes — many found by differential
fuzzing against wolframscript — closed gaps between the two engines.
Windows became a supported platform with prebuilt binaries. The list only
includes the most prominent changes; the Demonstration-driven fixes are
described in detail in the last section.

## Woxi Studio & Wolfram Demonstrations

- Woxi Studio opens and runs complete Wolfram Demonstration notebooks end
    to end — including definition notebooks and notebooks with embedded
    raster photos — and re-instantiates stored `Manipulate` widgets when a
    notebook is reopened. Demonstrations such as Kepler's Second Law,
    Parabolic Mirror, Doyle Spirals, Dedekind Cut, Damped Forced Pendulum
    and Merging Schools of Fish serve as end-to-end tests.
- `Manipulate` covers the Demonstrations control vocabulary: interactive
    `Locator`s (with `LocatorAutoCreate`), `Trigger`, `Button`,
    `ButtonBar`, `SetterBar`, `PopupMenu`, `Checkbox`/`CheckboxBar`,
    `Toggler`, `Opener`/`OpenerBar`, controls nested in `TabView`,
    `PaneSelector` or `Grid` layouts, per-control `ControlType` lists,
    dynamic control bounds, controls depending on other controls,
    `TrackedSymbols`, `Animate` bodies and `AnimationRunning`.
- Typeset notebook input is read back as code: inline box syntax, typeset
    `Sum`/`Product` boxes, the partial-derivative operator, `Part` written
    as a bracketed subscript, the radical prefix operators, and the `×`
    and `÷` characters.

## Plotting & graphics

- List plots grew `Around` error bars, `IntervalMarkers -> "Bands"`,
    `Callout` and `Labeled` wrappers, `PlotMarkers`, `Epilog`, `Filling`
    (including between datasets), `FillingStyle`, `DataRange`,
    `InterpolationOrder`, `Mesh -> Full`, `PlotLayout`, association keys
    as point labels, and `TimeSeries` input; `ComplexListPlot` and
    `ListLinePlot3D` are new.
- `Plot` supports `Background`, `Evaluated`, `EvaluationMonitor` and
    `Infinity` endpoints; automatic ticks match Wolfram's algorithm, tick
    labels switch to scientific notation outside `[10^-5, 10^6)`, frames
    take `FrameLabel` captions and `AxesLabel` sits at the end of its
    axis. Contour and density plots fix the marching-squares case table,
    draw their mesh, and keep their shading through `Show`.
- Graphics primitives and options: polygons with holes (and their
    measures), `Arrowheads`, `Tube`, `CapForm`, `Text` offsets,
    `Translate` and `Scale` in SVG export, `Framed`/`Highlighted`
    rendering, and `AspectRatio` applied to the plotting area rather than
    the whole image.
- Graphics3D draws curved surfaces without facet edges, triangulates
    concave polygons, honors `EdgeForm[]`, `SphericalRegion` and
    `ViewAngle`, and outlines flat faces the way Wolfram does.
    `PolyhedronData` gained face lists with Wolfram's vertex order and
    the icosahedral Archimedean solids.
- Exported SVG embeds the fonts it uses, renders `TableForm`/`MatrixForm`
    and the display-form wrappers as grids, and shows machine reals at
    six significant figures.

## Calculus, algebra & equation solving

- `Integrate` learned the antiderivatives of the error, Fresnel, inverse
    hyperbolic and exponential-integral families, `Sin`/`Cos[x^2]` to
    Fresnel integrals, `Exp[a x^2]` to `Erfi`, `1/Log[x]` to
    `LogIntegral`, trigonometric integrals over a linear term to
    `Si`/`Ci`, `u = x^n` substitution, Euler's log-trig definite
    integrals and `Abs` of a linear argument. `NIntegrate` handles
    endpoint singularities, multi-segment ranges and iterated
    multi-dimensional integrals (`NSum`/`NProduct` likewise).
- Differentiation covers `Piecewise`, `HeavisideTheta` (to `DiracDelta`,
    with its scaling law), `KroneckerDelta`, `Floor`/`Ceiling`, argument
    derivatives of the Bessel and Hankel functions, `PolyLog`,
    `ExpIntegralE`, the Airy primes and the incomplete elliptic
    integrals, plus the fractional `CaputoD`.
- `Series` expands `Gamma` at its pole, `Zeta` at 1 (Laurent) and
    algebraic expressions at `Infinity`; limits are decided from the
    leading exponent at infinity, and `MaxLimit`/`MinLimit` handle
    bounded trigonometric oscillations.
- Solving: `x^n == c` in radicals, polynomials with machine-real
    coefficients, systems over a modulus, `Modulus` and `MaxRoots`
    options, `NSolve` domain argument, `NSolveValues`, `SolveValues`
    result shaping, and `Reduce` over higher-degree polynomial
    inequalities. `DSolve` handles non-constant forcing and orders its
    fundamental pairs; `NDSolve` solves systems and constrained ODEs;
    `RSolve` solves the logistic map at `r = 4` and golden-ratio
    recurrences in the Fibonacci/Lucas basis.
- Optimization: `LinearProgramming` (exact simplex solver with variable
    bounds), constrained `FindMinimum`/`FindMaximum`/`NArgMin`/`NArgMax`,
    the domain argument, `NonlinearModelFit`, constrained and weighted
    `Fit`, and the minimum-norm fit for rank-deficient designs.
- Structural algebra: `RootReduce` and `RootApproximant`, `Root` objects
    treated as the numbers they are, polynomial reduction modulo
    polynomials, hyperbolic support in `TrigReduce`/`TrigFactor`, and
    many canonical-ordering fixes so sums, products and radicals print
    exactly as wolframscript prints them.

## Special functions, statistics & number theory

- Symbolic reductions for the hypergeometric families (`0F1`, `1F1`,
    `HypergeometricU`, `HypergeometricPFQ` Bessel forms), `PolyLog`,
    `LerchPhi`, the incomplete `Beta` and `Gamma` functions,
    `GegenbauerC[n, 1/2, x]`, parity of `Gudermannian`, `Haversine`,
    `Sinc`, `Erf` and the Fresnel functions, hyperbolic
    imaginary-period shifts, and exact values of the Carlson elliptic
    integrals. Factorial Taylor sums fold to `Sin`/`Cos`/`Sinh`/`Cosh`,
    `Sum[1/n^s]` gives `Zeta[s]`, and sums of `HarmonicNumber` give
    hyperharmonic closed forms.
- Numeric evaluation of the Coulomb wavefunctions at nonzero `eta`,
    `CarlsonRF` at complex arguments, two-argument `Erf`, `PolyLog` with
    real order, and inverse trigonometric functions at complex floats.
- Astronomy: `SunPosition`, `MoonPosition`, `MoonPhase`, eclipses and
    related functions compute from platform-independent ephemerides, as
    an observer on the ground sees them.
- Distributions: `SkewNormalDistribution`; `CDF`/`Quantile`/`Median` for
    the discrete families (`NegativeBinomial`, `Pascal`, `BetaBinomial`,
    `Zipf`, `Benford`, …); skewness, kurtosis, raw moments,
    characteristic functions and MGFs for many more; moments of
    `TruncatedDistribution` and `CensoredDistribution`; `RandomVariate`
    sampling for `BinomialDistribution` and hand-written distributions;
    and parameter-range validation instead of silent nonsense.

## Lists, arrays & structured data

- `SparseArray` behaves like the array it stores: arithmetic stays
    sparse, `Part` reaches into higher ranks, the structural list
    operations densify transparently, and the array predicates and grid
    queries see through it.
- `Dataset` answers queries through the `Query` engine instead of a few
    fixed shapes, and the statistics functions see through it.
    `TimeSeries` can be transformed, combined, resampled, windowed and
    rescaled; `MovingMap` supports padded and time-windowed forms.
- List operations rounded out: `Periodic`/`Reflected`/`Cyclic` padding
    (with nested padding arrays), two-dimensional `ListConvolve` and
    `ListCorrelate` with generalized operations, `MapAt` with `All` and
    `Span`, ordering functions in `SortBy`/`KeySort`, nested `GroupBy`
    classifiers, rule-based `StringSplit`/`SequenceSplit`, and the
    structured matrices (`CauchyMatrix`, `BlockDiagonalMatrix`,
    `CompanionMatrix`) plus `Symmetrize`/`SymmetrizedArray` and
    `TensorExpand`.

## Strings, dates, import & export

- XML imports to symbolic XML (namespaces included) and writes back out
    the way wolframscript does; CSV fixes cell quoting, empty fields and
    header inference; JSON export fails cleanly on unrepresentable
    values; `URLBuild`, `URLQueryEncode`/`URLQueryDecode`, `TextCases`
    for words and sentences, `CharacterName` and `CharacterNormalize`
    are new.
- Dates: `MaxDate`/`MinDate`, ISO and week-based date elements, exact
    rational `DateDifference` sub-day units, month rollover in
    `AbsoluteTime`, and `DateObject` granularity truncation.
- Output forms: `TeXForm` sets matrices as LaTeX arrays and matches
    wolframscript, `CForm`/`FortranForm` fix their operators and
    numbers, and the `NumberForm` display family shares one
    option-aware renderer (`NumberSigns`, `ExponentFunction`,
    `NumberPadding`, decimal-point alignment, `BaseForm` inner values).
- Patterns: `Verbatim` heads, `Longest`/`Shortest`/
    `OrderlessPatternSequence`, `Overlaps -> All` reporting every match
    at every start, string-pattern back-references, and implicitly named
    blanks in `StringSplit`.

## Images & audio

- Image processing: `ImagePad`, `ImageCrop`, `ImageFilter`,
    `MeanFilter`, `ImageDifference`, `ImageMeasurements`,
    `MorphologicalComponents`, `ComponentMeasurements`,
    `DeleteSmallComponents` and `MaxDetect`/`MinDetect` on matrices;
    `Blur` is the `GaussianFilter` it claims to be, `Sharpen` sharpens
    by Wolfram's amount, and `EdgeDetect` runs on the gradient Woxi
    already had.
- Audio: the accessors, `AudioNormalize`/`AudioReverse`/`AudioPad`, and
    `ListPlay` with playback in the Playground and Woxi Studio.

## Robustness & conformance

- Several rounds of differential fuzzing against wolframscript fixed
    dozens of silent divergences in arithmetic, ordering, `Simplify`,
    `Together` and friends.
- Edge cases that used to abort the evaluator or panic now return the
    message Wolfram reports: `FactorInteger` near `2^64`, degenerate
    random specifications, empty-list arguments, invalid permutation
    lists, out-of-range arguments and bad string positions across many
    heads.
- Evaluation-semantics fixes: the builtin attribute table, `Switch`
    pattern evaluation, `Return` no longer escaping `Table`/`Map`/
    `Select`, `Sequence` through postfix application, `Unevaluated`
    wrappers, chained `ReplaceAll`, `Condition` precedence, postfix `++`
    binding, and a parser call-limit fix for deeply nested brackets.
- `Enclose` and the `Confirm` family, `Success` and the `Failure`
    object family, and `$MessageList` (preserved around `Quiet`) are
    implemented.

## Platform, performance & tooling

- Windows is a supported platform: the unit tests pass and run in CI,
    and the nightly builds produce Windows binaries of both `woxi` and
    Woxi Studio.
- Prebuilt binaries for Linux, macOS and Windows are attached to every
    GitHub release, with a checksum file.
- The browser (WASM) build supports `Export`, including PNG/JPEG plot
    export via host rasterization.
- CI checks formatting and clippy (the codebase is clippy-clean outside
    three allowed lints), debug builds use `opt-level = 1`, and the
    crate metadata was fixed for crates.io publishing.

## Demonstration-driven fixes in detail

- Fixes driven by a Wolfram Demonstration that approximates derivatives on
    Chebyshev–Gauss–Lobatto points:
    - A pattern variable repeated on the left of a definition constrains the
        arguments to be equal: `f[i_, i_] := …` no longer matches `f[1, 2]`.
        The repeat used to be ignored, so a definition pair spelling out a
        matrix's diagonal and off-diagonal entries collapsed onto whichever
        rule came last — and a diagonal formula applied off the diagonal
        divided by zero. The constraint holds for a repeat inside a list
        pattern (`f[{a_, a_}]`) too, and alongside head constraints and
        `?test`s on the repeated slots.
    - `DownValues` and `Definition` print a nested argument pattern as it was
        written: `f[g[x_]] := x` used to read back as `f[__sp0_]`, exposing
        the placeholder such a slot is lowered to.
- Fixes driven by a Wolfram Demonstration that draws a rational cyclic
    polygon inside its circumcircle:
    - `Sphere` and `Ball` draw in a two-dimensional `Graphics`: in the plane
        a sphere is the circle bounding it and a ball the filled disk. Both
        used to be dropped, and since `Circumsphere` returns a `Sphere`
        whatever the dimension, a picture built around a circumcircle came
        out with no circle at all. A list of centers draws one per point,
        and `Ball[2]` is the unit disk at the origin.
    - A `Style` around a label paints its `Background` behind the text —
        `Style[Text[…], 12, Background -> White]` is what keeps a distance
        label readable over the line it sits on. Only a `Background` written
        on the `Text` itself was drawn before.
    - A square factor too large to reach by trial division comes out of a
        radical: `Sqrt[100003^2 * 115]` is `100003 Sqrt[115]`. `Sqrt` and the
        `c Sqrt[r]` merge used to look for square factors to different
        depths, so each rewrote what the other produced and halving such a
        coefficient — the `Mean` of two points carrying a radical — never
        returned.
- Fixes driven by the plane-geometry Wolfram Demonstrations that stack a
    numeric readout over a drawing:
    - A `Pane[…]` grid cell shows what it holds. `Pane` only reserves an
        area for its content, so a body laid out as
        `Grid[{{Pane[…]}, {Graphics[…]}}]` used to print the whole
        `Pane[…]` call as source text in place of the readout — and
        stretch the grid to the width of that source. `Item[…]` and
        `Text[…]` cells are peeled the same way, through the one helper
        every display pass already shares.
    - `Dividers -> All` rules every position of a grid, the outer edges
        included, so the grid is drawn as a closed box. Only the
        boundaries *between* cells were ruled before, which is what
        `Dividers -> Center` means; the two now differ, and either can be
        set per direction as `Dividers -> {colspec, rowspec}`.
    - `Spacings -> {{i -> s, …}, …}` sets the gap at individual column
        positions — position `i` is the gap to the left of column `i`, and
        position `ncols + 1` the margin after the last column. A
        list-valued horizontal spec used to be dropped, so a readout that
        groups its columns with wide and tight gaps came out evenly and
        far too widely spaced. A plain `{s1, s2, …}` names the positions
        in order, and positions left out keep the default gap.
- Manipulate improvements (driven by the "Recursive Exercises" Wolfram
    Demonstrations, which nest circles inside circles):
    - The leading assignments a body makes before anything else are
        evaluated with the control variables at their initial values, the
        way Wolfram evaluates the body before laying the controls out.
        A body opening with `u = {…, ss[-1., 1., n, dc]}`, where `ss`
        recurses down to a literal-`1` base case, used to recurse on a
        symbolic depth that never reached the base case, so extraction
        never returned and no widget appeared at all.
    - A choice list built from another control's variable
        (`Range[1, If[flat, 3, 6], 1]`) is re-resolved against the live
        bindings, so a level setter offering six levels flat narrows to
        three in 3D. A selected value the narrowed list no longer offers
        falls back to the last one it does, and the body is rendered again
        for it. Previously the list was fixed at build time.
    - `ControlType -> Slider` over a choice list renders a slider that
        steps through the choices, matching Wolfram; a twenty-entry
        color-scheme list used to become a dropdown.
- Fixes driven by a Wolfram Demonstration that runs a cellular automaton
    over a dendrite and compares it with the linear case:
    - A layout that holds pictures — `Grid[{{plot1, plot2}, …}]`, a
        `Column` of them, a `Pane` around either — is composed into the one
        picture a notebook shows. The visual hosts (Playground, Woxi Studio)
        only ever reported the *last* graphic drawn while the layout was
        evaluated, so a Manipulate body that arranges several plots in a
        grid displayed a single one of them and dropped the rest.
    - A `Grid`'s columns line up when its rows hold different things: the
        caption under a picture is centered on that picture instead of
        being packed against the left edge of the grid.
    - `LayeredGraphPlot` and `TreePlot` draw the layered embedding they
        name, rather than the circular one every graph got. Vertices are
        placed by distance from a root, and the second argument (`Left`,
        `Right`, `Top`, `Bottom`) says which edge the roots go on.
    - `DirectedEdges -> False` draws a graph's edges as plain lines
        instead of arrows, and `ImageSize` sizes a graph plot — a
        Demonstration asking for a wide, short strip used to get the
        360-point default square.
    - `ArrayPlot` draws its `FrameLabel`, on any of the four edges, with
        the left and right labels rotated onto theirs.
- Fixes driven by the "Selectivity in a Semibatch Reactor" Wolfram
    Demonstration:
    - `Text` inside a `Graphics3D` scene is drawn — a labeled 3D
        schematic used to arrive with no lettering at all. It honors the
        `Style` size and color, typesets `Subscript`/`Superscript`, and
        respects the alignment offset of `Text[expr, pos, offset]`.
    - `Scaled[{sx, sy}]` places a `Text` or `Inset` by fraction of the
        plot range, in `Graphics` and in a plot's `Epilog` alike. The
        fractions used to be unreadable, dropping every such label onto
        the origin.
    - `Inset[Graphics3D[…], pos]` embeds a three-dimensional picture in a
        flat one at its own size, instead of printing `-Graphics3D-`.
    - `Framed[…]` around a label draws its box — a border, and a panel
        when a `Background` is given — rather than printing its own
        source over the picture. `FrameStyle -> None` keeps the panel and
        drops the border.
    - `Subscript`/`Superscript` in a `Text` label typeset as scripts
        instead of falling through to the two-line `OutputForm` box.
    - `Graphics` accepts `Prolog` and `Epilog`, drawn under and over its
        content and taking no part in the plot range.
    - A `Manipulate` control panel written as a `Grid` drops its
        `SpanFromLeft` / `SpanFromAbove` cell markers; they used to
        survive as display elements and appear as literal text under the
        widget, one row per marker.
    - A control label computed with `Row[Flatten[{…, Riffle[…], …}]]` is
        evaluated before it is typeset, so the button shows the caption
        rather than the source of the computation.
- Fixes driven by the "Illustrative Performance Characteristics of Modern
    Motorcycles" Wolfram Demonstration:
    - `Piecewise` holds its pieces, so the value of a piece whose condition
        is `False` is never evaluated. This is what makes the construct a
        guard: `Piecewise[{{f[w], 0 <= w <= wmax}}, 0]` no longer calls `f`
        out of range, and the messages that call emitted are gone.
    - `FindRoot` falls back to a difference quotient when the symbolic
        derivative does not reduce to a number at the current iterate —
        differentiating a non-smooth function leaves `Derivative[1, 0][Max][…]`
        standing. It used to give up with `FindRoot::nlnum` and return
        unevaluated. Messages emitted by the discarded attempt (`D::ivar`
        and friends) no longer reach the user.
    - A `ControlType -> …` given to the `Manipulate` itself types every
        control that does not pick one, and a list value assigns one type per
        control in spec order. The Demonstrations idiom — controls laid out in
        a `Grid[…]`, typed once for the whole panel — now renders the dropdowns
        the author asked for instead of over-wide SetterBars.
- Fixes driven by a Wolfram Demonstration that draws a complex function as
    a colored vector field:
    - `ColorData[name, "ColorFunction"]` gives the gradient's color
        function, the same object `ColorData[name]` gives on its own. It
        used to be reported as unimplemented, so every primitive colored
        through it fell back to black. `ColorData[name, "Range"]` reads
        the parameter interval alongside it.
    - `Graphics[…, ImagePadding -> …]` honors the padding (it was only
        read by the plot functions), so the drawing area sits where the
        notebook puts it instead of at the automatic frame margins.
    - A named `Arrowheads` size is a fraction of the plot width and
        nothing else. It used to be capped at 45% of the arrow carrying
        it, which shrank the heads of a dense vector field — where each
        arrow is barely longer than its head — to unreadable specks.
- Fixes driven by the "Mass with a Spring and a Rubber Band" Wolfram
    Demonstration:
    - Substituting an `NDSolve` solution into a derivative
        (`y'[t] /. sol`) evaluates numerically instead of echoing a
        `Derivative[…]` expression, so a phase portrait of a numeric
        solution can be plotted.
    - A plot nested in a `Row` inside a `Column` keeps its own coordinate
        space and is drawn (it used to render blank).
    - `Frame -> True` labels its frame ticks even with `Axes -> False`.
    - `AspectRatio` together with `ImagePadding` sizes the image so the
        plot area spans the full width, instead of shrinking it into a
        canvas sized by the default ratio.
    - Labels written as a function of the plot variable typeset the way
        Wolfram draws them — `AxesLabel -> {t, y[t]}` reads `y(t)` and a
        derivative reads `y′(t)`, where both used to be dropped — and a
        `Manipulate` control labeled `Style["y", Italic]'` shows `y′`.
- Symbol names may contain `$` anywhere (`a$b`, `signal$1`), matching Wolfram.
- `PlotRange` bounds given in reversed order (e.g. `{3, -3}`) normalize to
    the same plot as the sorted form, matching Wolfram.
- Manipulate improvements (driven by the "Oscilloscope with Two Signal
    Inputs" Wolfram Demonstration):
    - `Style[…]`, bare-string, and `Delimiter` arguments are treated as
        static annotation rows between controls (no more spurious
        `Manipulate::vsform` messages) and render as headings/separators
        in Woxi Studio and the Playground.
    - Compound control variables such as `Subscript[signal, 1]` work: they
        are bound through synthesized symbols and keep a typeset label
        (`signal₁`).
    - Control specs may carry trailing options (`ControlType -> PopupMenu`,
        `ImageSize -> Tiny`, …); `ControlType -> PopupMenu` always renders
        a dropdown.
    - A `Manipulate` whose body is an `Animate[…]` renders as one combined
        widget, `AnimationRunning -> False` builds the widget paused, and
        an `Infinity` animation bound gets a finite looping window.
- Woxi Studio re-instantiates stored `Manipulate` widgets when opening a
    notebook (instead of showing the saved `DynamicModuleBox[…]` text dump).
- Manipulate improvements (driven by the "Center of Mass of a Polygon"
    Wolfram Demonstration):
    - `Locator` controls are interactive: a single point binds as a 2D
        slider, a point list becomes a per-point X/Y control (with
        add/remove when `LocatorAutoCreate -> True`, and a multi-handle
        drag pad in the Playground), instead of freezing the variable at
        its initial value.
    - Discrete choices whose rule label is a graphic (`"+" -> myIcon[2]`)
        render the icon in the SetterBar instead of dumping the label's
        InputForm.
    - A bare control-type shorthand in the range position
        (`{{p, init}, Locator}`) is no longer misread as a `Dynamic[…]`
        range.
- InputForm keeps required parentheses around loose operands of `@@`, `/@`,
    `@@@`, and `.` (`Plus @@ (x*y)/2`, `a . (b - c)`); previously the
    printed form re-parsed to a different expression, silently corrupting
    re-evaluated Manipulate bodies.
- `PlotLabel` works on plain `Graphics[…]` (rendered as a centered title),
    and labels may be arbitrary expressions such as
    `Row[{"center of mass: ", CM}]` on all plot types.
- An operator that binds tighter than `Times` now reaches into an adjacent
    implicit product: `2 Times @@ {3, 4}` is `2 (Times @@ {3, 4})` and
    `a b . c` is `a (b . c)`, matching Wolfram. Previously the whole product
    became one operand, so `lcm^n Times @@ Table[…]` applied the wrong head.
- Manipulate improvements (driven by the "Descartes's Rule of Signs"
    Wolfram Demonstration):
    - `Setter`, `Toggler`, `CheckboxBar`, `Opener` and `OpenerBar` are
        recognized as control types. A `Setter` spec used to be read as a
        slider bound, and since one unparsable spec aborts the whole
        extraction, the entire Manipulate fell back to a text echo.
    - `{v, domain, ControlType -> None}` starts `v` at the first choice of
        its domain rather than binding the choice list itself.
    - `TrackedSymbols :> {…}` limits which controls re-run the body; the
        others move without re-rendering, as in Wolfram.
- Display of `Text[content]` in the visual hosts (Woxi Studio, the
    Playground) shows the content, so a `Text@Pane[Column[{…}]]` body
    renders the whole column instead of only the picture inside it.
- `TraditionalForm` inside a layout is typeset in conventional notation
    rather than being stripped to StandardForm markup: `Equal` reads `=`
    (`≤`, `≥`, `≠` likewise), a `Row` of strings and `Style[…]`s is set as
    the text it displays, and a term with a negative coefficient carries
    its sign on the operator (`a - 130 x³`, not `a + -130 x³`).

# 2026-07-16 - 0.2.0

Between 0.1.0 and 0.2.0 Woxi grew from a minimal interpreter into a broad
computer algebra system covering a large subset of the Wolfram Language.
The list only includes the most prominent additions rather than every function.

## Calculus, algebra & equation solving

- Differentiation and integration: `D`, `Dt`, `Derivative` (including `f'[x]`
    prime notation, multi-index and pure-function derivatives), `Integrate`
    (trigonometric, Gaussian, u-substitution, multivariate/iterated, definite
    integrals), `NIntegrate` (including infinite bounds), `Grad`, `Div`, `Curl`,
    `Laplacian`, `Wronskian`, `ArcLength`, `FrenetSerretSystem`.
- Limits and series: `Limit` (directional, at infinity, finite points),
    `DiscreteLimit`, `MaxLimit`, `MinLimit`, `Series` (Taylor, Laurent, Puiseux,
    fractional powers, expansion at infinity), `SeriesData`, `Normal`, `O`,
    `Residue`, `PadeApproximant`, `ComposeSeries`, `InverseSeries`,
    `SeriesCoefficient`, `Asymptotic*` and `AsymptoticIntegrate`.
- Sums and products: symbolic `Sum` and `Product`, including geometric,
    exponential, alternating and p-series, harmonic-number and zeta closed forms,
    telescoping rational sums, multi-dimensional ranges, `NSum`, `NProduct`,
    `SumConvergence`, infinite rational products, and `GeneratingFunction` /
    `ExponentialGeneratingFunction`.
- Equation solving and optimization: `Solve`, `Reduce`, `FindInstance`,
    `FindRoot`, `Eliminate`, `SolveAlways`, `Roots`, `Root`, `RootSum`,
    `RSolve`, `RSolveValue`, `RecurrenceTable`, `FindLinearRecurrence`,
    `DSolve`, `DSolveValue`, `NDSolve`, `NDSolveValue`, `Minimize`, `Maximize`,
    `NMinimize`, `NMaximize`, `FindMinimum`, `FindMaximum`, `ArgMin`, `ArgMax`,
    `FunctionDomain`, `FunctionRange`.
- Simplification and manipulation: `Simplify`, `FullSimplify`, `Refine`,
    `Assuming`, `ConditionalExpression`, `Factor`, `Expand`, `ExpandAll`,
    `Together`, `Apart` (over irreducible quadratics and repeated factors),
    `ApartSquareFree`, `Cancel`, `Collect`, `PowerExpand`, `FunctionExpand`,
    `ComplexExpand`, `PiecewiseExpand`, `TrigExpand`, `TrigReduce`, `TrigFactor`,
    `TrigToExp`, `ExpToTrig`, `Variables`.

## Special functions

- Bessel family: `BesselJ`, `BesselY`, `BesselI`, `BesselK`,
    `SphericalBesselJ`/`SphericalBesselY`, `SphericalHankelH1`/`SphericalHankelH2`,
    `HankelH1`/`HankelH2`, `BesselJZero`, `KelvinBer`/`KelvinBei`,
    `StruveH`/`StruveL`, `AngerJ`, `WeberE`.
- Elliptic and Jacobi functions: `EllipticK`, `EllipticE`, `EllipticF`,
    `EllipticPi`, `EllipticTheta`, `EllipticNomeQ`, `JacobiSN`/`JacobiCN`/`JacobiDN`,
    `JacobiAmplitude`, `JacobiEpsilon`, `JacobiZeta`, all twelve inverse Jacobi
    functions (`InverseJacobiSN`, `InverseJacobiCN`, …), `WeierstrassP`,
    `WeierstrassInvariants`, `WeierstrassHalfPeriods`, the Neville theta
    functions, `ModularLambda`, `KleinInvariantJ`, `ArithmeticGeometricMean`.
- Gamma, zeta and related: `Gamma` (incomplete and regularized), `LogGamma`,
    `PolyGamma`, `Beta`/`BetaRegularized`, `Pochhammer`, `FactorialPower`,
    `BarnesG`, `LogBarnesG`, `Hyperfactorial`, `Zeta`, `HurwitzZeta`, `PrimeZetaP`,
    `RiemannR`, `RiemannSiegelZ`/`RiemannSiegelTheta`, `StieltjesGamma`, `LerchPhi`,
    `PolyLog`, `DirichletEta`/`DirichletBeta`/`DirichletLambda`/`DirichletL`.
- Hypergeometric functions: `Hypergeometric0F1`, `Hypergeometric1F1`,
    `Hypergeometric2F1`, `HypergeometricPFQ`, `HypergeometricU`, `MeijerG`,
    the Appell functions `AppellF1`–`F4`, and their regularized variants.
- Error, exponential-integral and Airy functions: `Erf`, `Erfc`, `Erfi`,
    `InverseErf`/`InverseErfc`, `FresnelS`/`FresnelC`/`FresnelF`/`FresnelG`,
    `ExpIntegralE`, `LogIntegral`, `SinIntegral`/`CosIntegral`,
    `ExpIntegralEi`, `SinhIntegral`/`CoshIntegral`, `DawsonF`, `OwenT`,
    `AiryAi`/`AiryBi` (and their derivatives `AiryAiPrime`/`AiryBiPrime`).
- Orthogonal polynomials and misc: `LegendreP`/`LegendreQ`, `HermiteH`,
    `LaguerreL`, `GegenbauerC`, `ChebyshevT`/`ChebyshevU`, `JacobiP`,
    `SphericalHarmonicY`, `ZernikeR`, `ClebschGordan`, `ThreeJSymbol`,
    `SixJSymbol`, `WignerD`, `MittagLefflerE`, `ChampernowneNumber`, `ThueMorse`,
    `RudinShapiro`, and the mathematical constants (`EulerGamma`, `Catalan`,
    `Glaisher`, `Khinchin`, `GoldenRatio`) at arbitrary precision.

## Statistics & probability

- Over 60 distributions with `PDF`, `CDF`, `Mean`, `Variance`,
    `StandardDeviation`, `Quantile`, `Moment`, `CharacteristicFunction`,
    `HazardFunction` and `SurvivalFunction` support, including
    `NormalDistribution`, `LogNormalDistribution`, `MultinormalDistribution`,
    `StudentTDistribution`, `ChiDistribution`/`ChiSquareDistribution`,
    `GammaDistribution`/`InverseGammaDistribution`,
    `BetaDistribution`/`BetaPrimeDistribution`/`BetaBinomialDistribution`,
    `CauchyDistribution`, `LaplaceDistribution`, `LogisticDistribution`,
    `WeibullDistribution`, `FrechetDistribution`,
    `ExtremeValueDistribution`/`GumbelDistribution`, `RayleighDistribution`,
    `MaxwellDistribution`, `ParetoDistribution`, `PoissonDistribution`,
    `BinomialDistribution`/`NegativeBinomialDistribution`, `GeometricDistribution`,
    `HypergeometricDistribution`, `ZipfDistribution`, `SkellamDistribution`,
    `PERTDistribution`, `DagumDistribution`, `RiceDistribution`,
    `InverseGaussianDistribution`, `MoyalDistribution`, `StableDistribution`,
    `VonMisesDistribution`, `HoytDistribution`, `NakagamiDistribution`,
    `LogLogisticDistribution`, `LogSeriesDistribution`, `MeixnerDistribution`,
    `TukeyLambdaDistribution`, `TsallisQGaussianDistribution`, `WakebyDistribution`,
    `SinghMaddalaDistribution`, `BenktanderWeibullDistribution`,
    `BenfordDistribution`, `PoissonConsulDistribution`,
    `CompoundPoissonDistribution`, `CoxianDistribution`,
    `HyperexponentialDistribution`, `HotellingTSquareDistribution`,
    `DirichletDistribution`, `WishartMatrixDistribution`,
    `NegativeMultinomialDistribution`, `HistogramDistribution` and
    many more, plus reliability distributions (`FailureDistribution`,
    `StandbyDistribution`, `FirstPassageTimeDistribution`) and meta-distributions
    (`TransformedDistribution`, `ProductDistribution`, `CensoredDistribution`,
    `EmpiricalDistribution`, `MixtureDistribution`, `SliceDistribution`,
    `QuantityDistribution`).
- Random processes: `WienerProcess`, `GeometricBrownianMotionProcess`,
    `OrnsteinUhlenbeckProcess`, `BrownianBridgeProcess`, `PoissonProcess`,
    `DiscreteMarkovProcess` and the Bernoulli/Binomial/WhiteNoise processes, with
    time slices, `CovarianceFunction`, `CorrelationFunction` and
    `AbsoluteCorrelationFunction`; plus `StateSpaceModel`, `ObservabilityMatrix`
    and `ControllabilityMatrix` for linear systems.
- Descriptive statistics: `Mean`, `Median`, `Commonest`, `Quantile`,
    `Quartiles`, `InterquartileRange`, `Variance`, `StandardDeviation`,
    `GeometricMean`, `HarmonicMean`, `ContraharmonicMean`, `RootMeanSquare`,
    `TrimmedMean`, `WinsorizedMean`, `Skewness`, `Kurtosis`, `CentralMoment`,
    `Cumulant`, `Covariance`, `Correlation`, `MeanDeviation`, `Standardize`,
    `MovingAverage`, `ExponentialMovingAverage`, `PrincipalComponents`.
- Fitting and inference: `Fit`, `LinearModelFit`, `FindFit`,
    `FindDistributionParameters`, `Expectation`, `Probability`, `LogLikelihood`,
    correlation and dissimilarity measures (`SpearmanRho`, `GoodmanKruskalGamma`,
    `HoeffdingD`, `BlomqvistBeta`, plus a family of distance functions), and
    random sampling via `RandomVariate`, `RandomChoice`, `RandomSample`,
    `RandomReal`, `RandomInteger`, `RandomComplex`, `RandomPrime`.

## Number theory

- Primes and factoring: `PrimeQ` (BigInteger Miller–Rabin), `NextPrime`,
    `PrimePi`, `PrimeOmega`, `PrimeNu`, `FactorInteger` (incl. Gaussian
    integers), `Divisors`, `DivisorSigma`, `DivisorSum`, `EulerPhi`,
    `CarmichaelLambda`, `MoebiusMu`, `PerfectNumber`/`PerfectNumberQ`,
    `MersennePrimeExponentQ`.
- Modular arithmetic and symbols: `Mod`, `PowerMod`/`PowerModList`,
    `ModularInverse`, `MultiplicativeOrder`, `PrimitiveRoot`, `ChineseRemainder`,
    `JacobiSymbol`, `KroneckerSymbol`, `CoprimeQ`.
- Integer sequences and digits: `Fibonacci`, `LucasL`, `CatalanNumber`,
    `BernoulliB`, `EulerE`, `StirlingS1`/`StirlingS2`, `BellB`,
    `PartitionsP`/`PartitionsQ`,
    `IntegerPartitions`, `Subfactorial`, `HarmonicNumber` (and hyper/multiple
    variants), `IntegerDigits`, `DigitCount`, `DigitSum`, `FromDigits`,
    `RealDigits` (arbitrary bases, repeating decimals), `ContinuedFraction`,
    `FareySequence`, `MinkowskiQuestionMark`, `RomanNumeral`, `IntegerName`.

## Polynomials

- `PolynomialGCD`/`PolynomialLCM`, `PolynomialQuotient`/`PolynomialRemainder`,
    `PolynomialExtendedGCD`, `PolynomialReduce`, `Resultant`, `Subresultants`,
    `Discriminant`, `GroebnerBasis`, `Cyclotomic`, `FactorList`,
    `FactorSquareFree`, `FactorTerms`, `Decompose`, `MonomialList`,
    `CoefficientList`/`CoefficientRules`/`FromCoefficientRules`,
    `InterpolatingPolynomial`, `CharacteristicPolynomial`, `HornerForm`,
    `SymmetricPolynomial`, `PowerSymmetricPolynomial`, `SymmetricReduction`,
    `SubresultantPolynomials`/`SubresultantPolynomialRemainders`, `ToRadicals`,
    `NumberFieldDiscriminant`, `AlgebraicNumber` norm/trace/`AlgebraicUnitQ`, and
    modular polynomial arithmetic over GF(p).

## Linear algebra & tensors

- Decompositions and solvers: `LinearSolve`, `LeastSquares`, `RowReduce`,
    `Inverse`, `PseudoInverse`, `Det`, `PfaffianDet`, `MatrixRank`, `NullSpace`,
    `Eigenvalues`, `Eigenvectors`, `Eigensystem`, `LUDecomposition`,
    `QRDecomposition`, `CholeskyDecomposition`, `LDLDecomposition`,
    `JordanDecomposition`, `SchurDecomposition`, `HermiteDecomposition`,
    `SmithDecomposition`, `FrobeniusReduce` (rational canonical form),
    `SingularValueList`, `Orthogonalize`, `LatticeReduce`, and `Modulus`-option
    solvers over GF(p).
- Matrix functions and constructors: `MatrixPower`, `MatrixExp`, `MatrixLog`,
    `MatrixFunction`, `DrazinInverse`, `Adjugate`, `RankDecomposition`,
    `LyapunovSolve`/`DiscreteLyapunovSolve`, `IdentityMatrix`, `DiagonalMatrix`,
    `HilbertMatrix`, `HankelMatrix`, `ToeplitzMatrix`, `HadamardMatrix`,
    `FourierMatrix`, `VandermondeMatrix`, `PauliMatrix`, `RotationMatrix`,
    various rotation/reflection/scaling/shearing matrices, and a full set of
    matrix predicates (`SymmetricMatrixQ`, `PositiveDefiniteMatrixQ`,
    `OrthogonalMatrixQ`, `UnitaryMatrixQ`, …).
- Vectors and tensors: `Dot`, `Cross`, `Norm`, `Normalize`, `Projection`,
    `VectorAngle`, `KroneckerProduct`, `Outer`, `Inner`, `TensorProduct`,
    `TensorWedge`, `TensorTranspose`, `ArrayDot`, `LeviCivitaTensor`,
    `SparseArray` and numerous distance functions.

## Integral transforms & signal processing

- `FourierTransform`/`InverseFourierTransform` (incl. sine/cosine variants),
    `LaplaceTransform`/`InverseLaplaceTransform`, `ZTransform`/`InverseZTransform`,
    `MellinTransform`/`InverseMellinTransform`, discrete `Fourier`/`InverseFourier`
    (Cooley–Tukey FFT), `Convolve`, `DiscreteConvolve`, `ListConvolve`,
    `ListCorrelate`, Fourier series coefficients, `DiscreteHadamardTransform`,
    `DiscreteHilbertTransform`.
- Filters and resampling: `LowpassFilter`, `HighpassFilter`, `BandpassFilter`,
    `BandstopFilter`, `WienerFilter`, `TotalVariationFilter`, `MeanFilter`,
    `MedianFilter`, `MinFilter`/`MaxFilter`, `Upsample`/`Downsample`,
    `PeakDetect`/`FindPeaks`, `CrossingDetect`, `SavitzkyGolayMatrix`, waveform
    generators (`SawtoothWave`, `SquareWave`, `TriangleWave`) and a full set of
    window functions.
- Wavelet analysis: the wavelet families (`HaarWavelet`, `DaubechiesWavelet`,
    `SymletWavelet`, `CoifletWavelet`, `MeyerWavelet`, `MexicanHatWavelet`,
    `MorletWavelet`, …), the transforms (`DiscreteWaveletTransform`,
    `StationaryWaveletTransform`, `LiftingWaveletTransform`,
    `ContinuousWaveletTransform` and inverses), the data objects
    (`DiscreteWaveletData`, `ContinuousWaveletData`), coefficient manipulation
    (`WaveletThreshold`, `WaveletBestBasis`), and the wavelet plots
    (`WaveletListPlot`, `WaveletScalogram`, …).

## Graph theory & permutations

- Graph construction and rendering: `Graph`, `GraphPlot`, `LayeredGraphPlot`,
    named graphs (`CompleteGraph`, `PathGraph`, `CycleGraph`, `WheelGraph`,
    `StarGraph`, `HypercubeGraph`, `PetersenGraph`, `KaryTree`, `TuranGraph`,
    `DeBruijnGraph`, `CirculantGraph`, …), adjacency/incidence conversions,
    `Subgraph`, `LineGraph`, `NeighborhoodGraph`, `DirectedGraph`,
    `TransitiveReductionGraph`, and edge/vertex editing.
- Metrics and algorithms: `DegreeCentrality`, `BetweennessCentrality`,
    `ClosenessCentrality`, `EigenvectorCentrality`, `KatzCentrality`,
    `PageRankCentrality`, `RadialityCentrality`, `GraphLinkEfficiency`,
    `GraphDistance`, `FindShortestPath`,
    `FindSpanningTree`, `FindCycle`, `FindMaximumFlow`, `FindMinimumCostFlow`,
    `FindClique`, `FindVertexCover`, `ConnectedComponents`,
    `WeaklyConnectedComponents`, `TuttePolynomial`, `ChromaticPolynomial`,
    `GraphDiameter`/`GraphRadius`/`GraphCenter`/`GraphPeriphery`, and a family of
    graph predicates.
- Group theory: `SymmetricGroup`, `AlternatingGroup`, `DihedralGroup`,
    `CyclicGroup`, the Mathieu groups (`M11`, `M12`, `M22`, `M23`, `M24`),
    `CycleIndexPolynomial`, `GroupMultiplicationTable`, `GroupStabilizer`,
    `GroupOrbits`, `GroupElementPosition`, and permutation operations
    (`PermutationProduct`, `PermutationPower`, `InversePermutation`,
    `FindPermutation`, `Cycles`).

## Lists, associations & functional programming

- Core list operations: `Table`, `Map`, `MapThread`, `MapIndexed`, `MapAt`,
    `Apply`, `Thread`, `Through`, `Fold`/`FoldList`/`FoldPair`, `Nest`/`NestList`,
    `NestWhile`/`NestWhileList` (with cycle detection), `Tuples`, `Subsets`,
    `Permutations`, `Flatten`, `Partition`, `Take`/`Drop`, `Part` (with `All`,
    `Span` and multi-index specs), `Cases`, `Count`, `Select`, `Pick`,
    `Sow`/`Reap`, `Gather`/`GatherBy`, `SortBy`, `Ordering`, `Subdivide`.
- Associations: the `<|…|>` constructor with key access, `AssociationThread`,
    `AssociationMap`, `Merge`, `KeyMap`, `KeySelect`, `KeyTake`/`KeyDrop`,
    `Keys`/`Values`, `KeySort`, `KeyValueMap`, `Lookup`, `GroupBy`, `Counts`,
    `Query` and `Dataset`.
- Higher-order helpers: `OperatorApplied`, `Comap`, `ReverseApplied`, `Curry`,
    `SequenceFold`, `ArrayReduce`, `SubsetMap`, `ReplaceAt`, `NearestTo`,
    `PositionLargest`/`PositionSmallest`, and the `AddSides`/`SubtractSides`/…
    equation-manipulation operators.

## Strings & text

- `StringJoin`, `StringSplit`, `StringReplace`, `StringCases`, `StringPosition`,
    `StringMatchQ`, `StringContainsQ`/`StringStartsQ`/`StringEndsQ`,
    `StringTake`/`StringDrop`, `StringInsert`/`StringDelete`, `StringPartition`,
    `StringRiffle`, `StringTemplate`,
    `StringForm`, `Capitalize`/`Decapitalize`, `ToUpperCase`/`ToLowerCase`,
    `Characters`, `CharacterRange`, `ToCharacterCode`/`FromCharacterCode`
    (with encodings), `IntegerString`, `Alphabet`, `Transliterate`, and full
    string-pattern support (`RegularExpression`, `Except`, `Repeated`, captures
    and backreferences) threaded over lists.
- Sequence alignment and similarity: `LongestCommonSubsequence`,
    `SequenceAlignment`, `NeedlemanWunschSimilarity`, `SmithWatermanSimilarity`,
    `DamerauLevenshteinDistance`, `WordCounts`, `TextSentences`.

## Dates, times, units & quantities

- Date/time: `DateObject`, `DateList`, `DateString`, `DateValue`, `DateRange`,
    `DatePlus`, `DayName`, `DayCount`, `DayRange`, `DateWithinQ`, `DateOverlapsQ`,
    `DateSelect`, `DatePattern`, `Duration`, `CalendarConvert`, `Now`, `Today`,
    `TimeObject`, `TimeSeries`/`TemporalData`, `AbsoluteTime`/`FromAbsoluteTime`,
    `UnixTime`, `JulianDate`, `TimeZoneConvert`/`TimeZoneOffset` (DST-aware named
    IANA zones), `$TimeZone`, and `DateObject` + `Quantity` arithmetic.
- Units: `Quantity`, `UnitConvert`, `UnitDimensions`, `QuantityUnit`,
    `KnownUnitQ`, compound-unit parsing and dimensional analysis, and affine
    temperature handling.

## Geometry & regions

- Regions and measures: `RegionMeasure`, `Area`, `Volume`, `Perimeter`,
    `SurfaceArea`, `ArcLength`, `RegionCentroid`, `RegionMoment`,
    `MomentOfInertia`, `RegionNearest`, `RegionDistance`, `RegionMember`,
    `RegionDisjoint`, `BoundingRegion`, `MeshRegion`, `VoronoiMesh`, `ArrayMesh`,
    `CantorMesh` and morphological operations.
- Constructors and transforms: `Triangle` (AAS/ASA/SAS/SSS, including symbolic
    angles), `TriangleCenter`/`TriangleMeasurement`, `Simplex`, `Ball`,
    `Ellipsoid`, `RegularPolygon`, the Platonic-solid primitives, `SphericalShell`,
    `CapsuleShape`, `StadiumShape`, `DiskSegment`, `HalfSpace`, `Insphere`,
    `AngleBisector`/`PerpendicularBisector`, the geometric predicates
    (`CollinearPoints`, `CoplanarPoints`, `ConvexPolygonQ`, `SimplePolygonQ`),
    coordinate-bounding utilities, and the affine
    transformation family (`TranslationTransform`, `RotationTransform`,
    `ScalingTransform`, `ShearingTransform`, `ReflectionTransform`,
    `AffineTransform`, `EulerMatrix`, `RollPitchYawMatrix`).
- Space-filling and fractal curves: `HilbertCurve`, `PeanoCurve`,
    `SierpinskiCurve`, `KochCurve`, `CantorStaircase`, `AnglePath`/`AnglePath3D`,
    `MandelbrotSetMemberQ` and `MandelbrotSetIterationCount`.

## Graphics & plotting

- Function plots: `Plot`, `Plot3D`, `ParametricPlot`/`ParametricPlot3D`,
    `PolarPlot`, `PolarCurve`/`FilledPolarCurve`, `ContourPlot`, `DensityPlot`,
    `RegionPlot`/`RegionPlot3D`, `RevolutionPlot3D`, `SphericalPlot3D`,
    `ComplexPlot`/`ComplexPlot3D`/`ComplexRegionPlot`, `LogPlot`/`LogLogPlot`/
    `LogLinearPlot`, `DiscretePlot`/`DiscretePlot3D`.
- List and chart visualizations: `ListPlot`, `ListLinePlot`, `ListPointPlot3D`,
    `ListContourPlot`, `ListDensityPlot`, `DateListPlot`, `NumberLinePlot`,
    `BarChart`/`BarChart3D`, `PieChart`/`SectorChart`, `BubbleChart`,
    `Histogram`, `BoxWhiskerChart`, `ArrayPlot`, `MatrixPlot`, `WordCloud`,
    `TimelinePlot`, `AngularGauge`, `PeriodicTablePlot`, `GeoGraphics`/
    `GeoHistogram`.
- Primitives, styling and output: `Graphics`/`Graphics3D`, the box-language
    pipeline, `GraphicsComplex`, `BezierCurve` and `BSplineCurve`, `Raster`, gradient
    fills, plot options (`PlotStyle`, `PlotLegends`, `PlotTheme`, `GridLines`,
    `Filling`, `Frame`, `Callout`, …), `Show`,
    `GraphicsRow`/`GraphicsColumn`/`GraphicsGrid`,
    light/dark-mode SVG, and rendering via `ExportString[expr, "SVG"]`.

## Images, audio & music

- Images: an `Image`/`Image3D` type with data access, arithmetic
    (`ImageAdd`/`ImageSubtract`/`ImageMultiply`, `Blend`), filters (`GaussianFilter`,
    `MedianFilter`, `ImageConvolve`, …), geometry (`ImageResize`, `ImageRotate`,
    `ImageReflect`, `ImageTrim`, `ImagePartition`, `Thumbnail`), color operations
    (`ColorConvert`, `ColorSeparate`, `ColorCombine`, `ColorNegate`,
    `ColorDistance`), analysis (`ImageValue`, `DistanceTransform`,
    `FillingTransform`, `MorphologicalBinarize`),
    `ImageCollage`/`ImageAssemble`, `Rasterize`, and image import/SVG export.
- Audio: the Audio Processing guide — editing (`AudioAmplify`, `AudioTrim`,
    `AudioJoin`, `AudioPitchShift`), analysis (`AudioMeasurements`,
    `AudioLocalMeasurements`, `AudioIntervals`), the short-time Fourier transform,
    spectral plots (`Spectrogram`, `Cepstrogram`, `Periodogram`), noise-removal
    filters, WAV import/export, and audible `Play`/`Sound`/`Audio` playback in
    the Playground and Studio.
- Music: computational-music objects (`MusicNote`, `MusicChord`, `MusicPitch`,
    `MusicDuration`) with canonicalization, pitch arithmetic, MIDI export and
    SMuFL staff rendering.

## Data, knowledge & I/O

- Knowledge and entities: `EntityStore`/`EntityRegister`/`EntityValue`,
    `ElementData` for all 118 elements, a country/planet knowledge base,
    `GeoPosition`/`Latitude`/`Longitude` and the geodesy functions
    (`GeoDistance`, `GeoPath`, `GeoDestination`, `GeoAntipode`), plus
    `Molecule`/`MoleculeValue` and `WikidataData`.
- Import/Export: `Import`/`ImportString` and `Export`/`ExportString` for CSV,
    TSV, Table, Text, JSON, XLSX, XML, image/SVG and CERN ROOT formats, `Dataset`,
    `BinarySerialize`/`BinaryDeserialize` (WXF), `$ImportFormats`/`$ExportFormats`,
    and `Hash` (MD5, SHA, CRC32, … with multiple output encodings),
    `BaseEncode`/`BaseDecode`.
- Files, streams and system: file-path utilities
    (`FileNameJoin`/`FileNameSplit`/`FileNameTake`, `DirectoryName`,
    `FileExistsQ`, `FileNames`, `SetDirectory`, `CreateFile`, `CopyFile`,
    `RenameFile`/`RenameDirectory`, `FileSize`), stream I/O
    (`OpenRead`/`OpenWrite`, `Read`/`Write`/`ReadList`, `BinaryRead`/`BinaryWrite`,
    `Put`/`Get`), and system variables (`$Version`, `$VersionNumber`,
    `$OperatingSystem`, `$SystemID`, and the memory/timing variables).
- Web: `URLRead`, `HTTPRequest`, `URLParse`, `URLBuild`, `URLEncode`/`URLDecode`.

## Language, patterns & evaluation

- Pattern matching: `Pattern`, `Blank`/`BlankSequence`/`BlankNullSequence`,
    `Optional` and defaults, `Alternatives`, `Except`, `Condition` (`/;`),
    `Verbatim`, `HoldPattern`, `KeyValuePattern`, `Repeated`/`RepeatedNull`,
    with `Flat`/`Orderless`/`OneIdentity` matching.
- Rules, definitions and attributes: `Set`/`SetDelayed`, `TagSet`/`TagSetDelayed`,
    `UpSet`/`UpSetDelayed`, `Unset`, `DownValues`/`UpValues`/`SubValues`,
    `Attributes` with the full attribute set, `Protect`/`Unprotect`,
    `Clear`/`ClearAll`/`Remove`, `Options`/`SetOptions`/`OptionValue`.
- Scoping and control flow: `Module`, `Block`, `With`, `If`, `Which`, `Switch`,
    `For`, `While`, `Do`, `Break`, `Continue`, `Return`, `Goto`/`Label`,
    `CompoundExpression`, `ApplyTo` (`//=`), `PrintTemporary`,
    `Hold`/`HoldForm`/`ReleaseHold`, `Evaluate`,
    `Sequence` flattening, `Catch`/`Throw`, `Quiet`, `Check`, `TimeConstrained`,
    `MemoryConstrained`, and `Message`/`MessageName` diagnostics matching
    `wolframscript`.
- Booleans and logic: `And`/`Or`/`Not`/`Nand`/`Nor`/`Xor`/`Xnor`/`Implies`/
    `Equivalent`, `Boole`, `BooleanConvert` (DNF/CNF), `BooleanMinimize`
    (Quine–McCluskey), `BooleanTable`, `SatisfiableQ`, `TautologyQ`, `Exists`,
    `ForAll`.

## Parser & syntax

- Operator support: implicit multiplication, `n!`/`n!!`, `*^` scientific
    literals, `..`/`...` repeated patterns, the `@`/`@@`/`@@@`/`//`/`/@`/`~f~`
    application operators with correct precedence, `|->` arrow functions,
    `;;` spans, `>>`/`>>>` `Put`/`PutAppend`, `^:=` `UpSetDelayed`, `::`
    message names, and many named infix operators (`CircleDot`, `CircleTimes`,
    `Wedge`, `CenterDot`, `Element`, `Distributed`, …).
- Unicode and box syntax: Unicode operators (`≤`, `≥`, `≠`, `→`, `∈`, `∑`, …),
    named characters (`\[Psi]`, `\[Element]`, …) as symbols and function heads,
    character escapes (`\.HH`, `\:HHHH`, `\OOO`), box-syntax escapes and
    multi-line continuation.

## Output & formatting

- Form functions: `InputForm`, `FullForm`, `OutputForm`, `TraditionalForm`
    (conventional TeX-like typesetting of sums, integrals, derivatives, matrices,
    radicals and special functions), `TeXForm`, `MathMLForm`, `CForm`,
    `FortranForm`, `TableForm`, `MatrixForm`, `TreeForm`, `Column`, `Grid`,
    `Row`, `Framed`, `Definition`/`FullDefinition`.
- Number formatting: `NumberForm`, `ScientificForm`, `EngineeringForm`,
    `AccountingForm`, `PaddedForm`, `PercentForm`, `BaseForm`, with correct
    scientific-notation thresholds, digit blocking and banker's rounding, and
    consistent 6-significant-figure machine-real rendering.

## Interactive manipulation (Playground & Studio)

- `Manipulate` renders as an interactive widget driving live graphics, with
    sliders, popup menus, `SetterBar`/`CheckboxBar`/`RadioButtonBar`, `Locator`
    controls, 2D sliders, interval sliders, discrete pick-lists and the
    standalone `Control[…]` expression. The remaining interactive-manipulation
    heads (`Animator`, `Trigger`, `ProgressIndicator`, `PopupView`,
    `PaneSelector`, `Slider2D`, …) stay symbolic in script mode, matching
    `wolframscript`.
- `Animate` and `ListAnimate` render as auto-playing widgets with a play/pause
    button; `LocatorPane` and `ClickPane` render as draggable/clickable pads that
    feed pointer positions to their handlers. `ControlActive` now evaluates to
    its inactive form outside an actively manipulated control.

## Woxi Studio

- New native `.nb` notebook editor (`woxi-studio` crate) built with `iced`:
    per-cell evaluation (Shift+Enter), cell-type dropdown, drag-and-drop cell
    reordering, undo/redo, preview mode, dark-mode styling, selectable output
    text, keyboard shortcuts and navigation, 3D-graphics and image modals, an
    interactive `Manipulate` pipeline, external-player audio play/pause, and
    export to Mathematica / Jupyter / Markdown / LaTeX / Typst.

## Woxi Playground & JupyterLite

- Playground: WASM interpreter with a CodeMirror editor, per-expression output
    boxes, SVG/graphics and `Dataset`/`TableForm` rendering, `?symbol`
    information lookup, an auto/light/dark theme toggle, and a share button that
    encodes the session into the URL.
- JupyterLite: an integrated Woxi kernel with graphical `Plot`/SVG output and
    `?symbol` support, embedded in the docs.

## Language bindings

- Woxi for Python: a PyO3/maturin package (published to PyPI as `woxi`) that
    wraps the interpreter, evaluating Wolfram Language expressions from Python.
- Node.js: an npm package with WebAssembly bindings for running Woxi in
    JavaScript/Node.js environments.

# 2025-05-08 - 0.1.0

- Render top-level `PolarCurve[…]` and `FilledPolarCurve[…]` as graphics in
    the playground and Woxi Studio (the CLI keeps the symbolic echo), and
    support the `FilledPolarCurve[r, θ]` bare-variable form
- Render `Region[Style[reg, directives…]]` with the style directives applied
- Render `DateObject[…]` results (e.g. from `RandomDate` or `Now`) as a
    framed date panel in the playground and Woxi Studio
- Implement `WikidataData` and `ExternalIdentifier`,
    including `Import` of SVG files and `URL[…]` sources
- Render `Audio[…]` objects (file-backed via `File[…]`/path strings, or from
    sample data) as a graphical audio player in the playground and Woxi Studio
- Add support for `HTTPRequest` objects including property extraction
- Add support for `QuestionObject`, `AssessmentFunction`, and `AssessmentResultObject`
- Implement `DateString` and `Now`
- Implement `StringStartsQ` and `StringEndsQ`
- Support executing Woxi as a shebang script
- Implement `RandomInteger` function
- Implement `AllTrue` function
- Add support for anonymous functions
- Implement `MemberQ` function
- Implement `NumberQ` function
- Add support for all comparison operators
- Add support for function declarations
- Add support for semicolon separated expressions, implement `Set`
- Add support for comments, implement `Sin`, `@`, and `//`
- Add support for associations
- Implement `Floor`, `Ceiling`, and `Round` functions
- Implement `Divide` function
- Implement several boolean functions
- Implement `Times` function
- Implement `Minus` function
- Implement `Plus` function
- Implement `Sqrt` function
- Implement several string functions
- Add support for `#^2& /@ …`
- Implement `Abs` function
- Implement `/@` (Map operator)
- Implement `Total` function
- Implement `Select` and `Flatten`
- Implement `Drop`, `Append`, and `Prepend`
- Implement `Rest`, `Most`, `Take`, and `Part`
- Implement `Map` function
- Implement `Sign` function
- Implement `Length` function
- Implement `Print` function
- Implement `EvenQ` and `OddQ` functions
- Implement `Prime` function
- Add CLI subcommands `run`
- Add subcommand `eval` for evaluating Wolfram Language expressions
