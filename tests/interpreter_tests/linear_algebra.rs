use super::*;

mod dot {
  use super::*;

  // Exact numeric entries multiply in machine arithmetic once either
  // operand holds a machine real; a symbolic entry keeps the general path.
  #[test]
  fn exact_numbers_with_machine_reals() {
    assert_eq!(
      interpret(
        "InputForm[{{0, 0} . {1.5, 2.}, {1, 2} . {1.5, 2.}, {{1, 2}, {0, 0}} . {1.5, 2.}, {Sqrt[2], Pi} . {1., 1.}, {Sqrt[2], x} . {1., 1.}, {{1/2, E}} . {{1.}, {2.}}, {1, 2} . {3, 4}, {{1, 2}} . {{1.5}, {2}}}]"
      )
      .unwrap(),
      "InputForm[{0., 5.5, {5.5, 0.}, 4.555806215962888, 1.4142135623730951 + 1.*x, {{5.93656365691809}}, 11, {{5.5}}}]"
    );
  }

  // An entry that comes out as the imaginary unit is a machine complex
  // number like the others, not the exact `I`.
  #[test]
  fn unit_imaginary_entry_stays_machine_complex() {
    assert_eq!(
      interpret("{{0., 1.}, {1., 0.}} . {{I, 0.}, {-I, 1.}}").unwrap(),
      "{{0. - 1.*I, 1. + 0.*I}, {0. + 1.*I, 0. + 0.*I}}"
    );
  }

  #[test]
  fn vector_dot_product() {
    assert_eq!(interpret("Dot[{1, 2, 3}, {4, 5, 6}]").unwrap(), "32");
  }

  #[test]
  fn matrix_vector() {
    assert_eq!(
      interpret("Dot[{{1, 0}, {0, 1}}, {5, 6}]").unwrap(),
      "{5, 6}"
    );
  }

  #[test]
  fn vector_matrix() {
    // Regression: Dot[vector, matrix] used to return unevaluated
    assert_eq!(
      interpret("Dot[{1, 2, 3}, IdentityMatrix[3]]").unwrap(),
      "{1, 2, 3}"
    );
    assert_eq!(
      interpret("{1, 2} . {{1, 2, 3}, {4, 5, 6}}").unwrap(),
      "{9, 12, 15}"
    );
  }

  #[test]
  fn matrix_matrix() {
    assert_eq!(
      interpret("Dot[{{1, 2}, {3, 4}}, {{5, 6}, {7, 8}}]").unwrap(),
      "{{19, 22}, {43, 50}}"
    );
  }

  #[test]
  fn dot_simple() {
    assert_eq!(interpret("Dot[{1, 2}, {3, 4}]").unwrap(), "11");
  }

  #[test]
  fn infix_dot_vector() {
    // Infix . operator should evaluate the same as Dot[]
    assert_eq!(interpret("{1, 2, 3} . {4, 5, 6}").unwrap(), "32");
  }

  #[test]
  fn infix_dot_matrix_vector() {
    assert_eq!(interpret("{{1, 2}, {3, 4}} . {5, 6}").unwrap(), "{17, 39}");
  }

  #[test]
  fn infix_dot_matrix_matrix() {
    assert_eq!(
      interpret("{{1, 2}, {3, 4}} . {{5, 6}, {7, 8}}").unwrap(),
      "{{19, 22}, {43, 50}}"
    );
  }

  #[test]
  fn infix_dot_symbolic() {
    // Symbolic dot returns unevaluated in infix form
    assert_eq!(interpret("a . b").unwrap(), "a . b");
  }

  // Dot is variadic: Dot[x] returns x; Dot[a, b, c, …] chains pairwise dots
  // left-to-right (a.b.c = (a.b).c), matching wolframscript.
  #[test]
  fn dot_single_argument_returns_argument() {
    assert_eq!(interpret("Dot[{1, 2, 3}]").unwrap(), "{1, 2, 3}");
  }

  #[test]
  fn dot_three_matrices_and_vector() {
    assert_eq!(
      interpret("Dot[{{1, 0}, {0, 1}}, {{1, 2}, {3, 4}}, {5, 6}]").unwrap(),
      "{17, 39}"
    );
  }

  #[test]
  fn dot_three_matrices() {
    assert_eq!(
      interpret("Dot[{{1, 2}, {3, 4}}, {{5, 6}, {7, 8}}, {{1, 0}, {0, 1}}]")
        .unwrap(),
      "{{19, 22}, {43, 50}}"
    );
  }

  // Machine complex products with a sparse (diagonal) operand skip the zero
  // products; results, including signed-zero parts, match wolframscript.
  #[test]
  fn dot_machine_complex_with_diagonal() {
    assert_eq!(
      interpret(
        "a = {{1.5 + 2. I, -0.5 I}, {3., 1. - 1. I}}; \
         d = DiagonalMatrix[{2. + I, -1.}]; v = {1. I, 2.}; \
         ToString[{a.d, Dot[a, d, v], d.a}, InputForm]"
      )
      .unwrap(),
      "{{{1. + 5.5*I, 0. + 0.5*I}, {6. + 3.*I, -1. + 1.*I}}, \
       {-5.5 + 2.*I, -5. + 8.*I}, \
       {{1. + 5.5*I, 0.5 - 1.*I}, {-3. + 0.*I, -1. + 1.*I}}}"
    );
  }

  #[test]
  fn dot_three_with_unevaluated_pair() {
    assert_eq!(
      interpret("Dot[{{1, 2}, {3, 4}}, {{1, 0}, {0, 1}}, a, {1, 1}]").unwrap(),
      "{{1, 2}, {3, 4}} . a . {1, 1}"
    );
  }

  #[test]
  fn dot_multiple_symbolic_chains() {
    assert_eq!(interpret("Dot[a, b, c]").unwrap(), "a . b . c");
  }

  // Dot is Flat and OneIdentity (issue #1384): Dot[] is a valid, silent
  // empty product, and a nested Dot[] splices away as an empty sequence.
  #[test]
  fn dot_attributes() {
    assert_eq!(
      interpret("Attributes[Dot]").unwrap(),
      "{Flat, OneIdentity, Protected}"
    );
  }

  #[test]
  fn dot_no_arguments_is_silent() {
    let r = interpret_with_stdout("Dot[]").unwrap();
    assert_eq!(r.result, "Dot[]");
    assert!(
      r.warnings.is_empty(),
      "unexpected warnings: {:?}",
      r.warnings
    );
  }

  #[test]
  fn dot_flattens_empty_dot() {
    let r = interpret_with_stdout("Dot[a, Dot[], b]").unwrap();
    assert_eq!(r.result, "a . b");
    assert!(
      r.warnings.is_empty(),
      "unexpected warnings: {:?}",
      r.warnings
    );
    assert_eq!(interpret("Dot[a, Dot[]]").unwrap(), "a");
    assert_eq!(interpret("Dot[Dot[]]").unwrap(), "Dot[]");
    assert_eq!(
      interpret("Dot[{{1, 2}, {3, 4}}, Dot[], {5, 6}]").unwrap(),
      "{17, 39}"
    );
  }

  // Neighbors contract only where the pair evaluates; the rest stays one
  // flat Dot instead of nesting as Dot[Dot[a, b], c].
  #[test]
  fn dot_n_ary_contracts_evaluable_neighbors() {
    for (code, expected) in [
      ("Dot[a, b, c]", "Dot[a, b, c]"),
      (
        "Dot[{{1, 2}, {3, 4}}, a, b]",
        "Dot[List[List[1, 2], List[3, 4]], a, b]",
      ),
      (
        "Dot[a, {{1, 2}, {3, 4}}, {{1, 0}, {0, 1}}]",
        "Dot[a, List[List[1, 2], List[3, 4]]]",
      ),
      ("Dot[a, {{1, 2}, {3, 4}}, {5, 6}]", "Dot[a, List[17, 39]]"),
      ("Dot[{1, 2}, a, {3, 4}]", "Dot[List[1, 2], a, List[3, 4]]"),
      ("Dot[{1, 2}, {3, 4}, a]", "Dot[11, a]"),
      ("Dot[{1, 2}, {{1, 2}, {3, 4}}, {5, 6}]", "95"),
    ] {
      assert_eq!(
        interpret(&format!("ToString[FullForm[{code}]]")).unwrap(),
        expected,
        "{code}"
      );
    }
  }

  #[test]
  fn dot_n_ary_incompatible_pair_stays_flat() {
    let r =
      interpret_with_stdout("ToString[FullForm[Dot[{1, 2}, {1, 2, 3}, a]]]")
        .unwrap();
    assert_eq!(r.result, "Dot[List[1, 2], List[1, 2, 3], a]");
    assert_eq!(r.warnings.len(), 1, "{:?}", r.warnings);
    assert!(r.warnings[0].contains("Dot::dotsh"));
  }

  // Flat but not Orderless: a pattern splits the arguments into contiguous
  // runs only.
  #[test]
  fn dot_flat_pattern_matching() {
    assert_eq!(
      interpret("f[x_ . y_] := {x, y}; f[a . b . c]").unwrap(),
      "{a, b . c}"
    );
    assert_eq!(
      interpret("ReplaceList[a . b . c, x_ . y_ :> {x, y}]").unwrap(),
      "{{a, b . c}, {a . b, c}}"
    );
    assert_eq!(
      interpret("ReplaceList[a ** b ** c, x_ ** y_ :> {x, y}]").unwrap(),
      "{{a, b**c}, {a**b, c}}"
    );
    // Orderless + Flat still tries every grouping.
    assert_eq!(
      interpret("ReplaceList[a + b + c, x_ + y_ :> {x, y}]").unwrap(),
      "{{a, b + c}, {b, a + c}, {c, a + b}, {a + b, c}, {a + c, b}, {b + c, a}}"
    );
  }

  #[test]
  fn dot_flattens_nested_dot() {
    assert_eq!(
      interpret("ToString[FullForm[Dot[a, Dot[b, c], d]]]").unwrap(),
      "Dot[a, b, c, d]"
    );
  }

  // A SparseArray operand is densified so Dot behaves like the dense case.
  #[test]
  fn sparse_matrix_dot_vector() {
    assert_eq!(
      interpret("SparseArray[{{1, 1} -> 2, {2, 2} -> 3}, {2, 2}] . {1, 1}")
        .unwrap(),
      "{2, 3}"
    );
  }

  #[test]
  fn sparse_vector_dot_vector() {
    assert_eq!(
      interpret("SparseArray[{1 -> 5, 2 -> 3}, 3] . {1, 1, 1}").unwrap(),
      "8"
    );
  }

  #[test]
  fn vector_dot_sparse_vector() {
    assert_eq!(
      interpret("{1, 2} . SparseArray[{1 -> 5, 2 -> 3}, 2]").unwrap(),
      "11"
    );
  }

  #[test]
  fn sparse_dot_sparse() {
    assert_eq!(
      interpret(
        "Normal[SparseArray[{{1, 1} -> 1, {2, 2} -> 1}, {2, 2}] . \
         SparseArray[{{1, 1} -> 2, {2, 2} -> 3}, {2, 2}]]"
      )
      .unwrap(),
      "{{2, 0}, {0, 3}}"
    );
  }

  #[test]
  fn dot_display_infix() {
    // Dot[a, b] should display as infix a . b
    assert_eq!(interpret("Dot[a, b]").unwrap(), "a . b");
  }

  // Regression: Dot binds looser than Power (Precedence[Dot] = 490 <
  // Precedence[Power] = 590), so `Dot[a, b]^2` printed without parens
  // around the Dot as `a . b^2` reparses as `a . (b^2)` — a different
  // expression, since Power binds tighter than Dot. Woxi's printer must
  // wrap a Dot base in parens the same way it already does for Plus and
  // Times, matching wolframscript's `(a . b)^2`.
  #[test]
  fn dot_as_power_base_is_parenthesized() {
    assert_eq!(interpret("Dot[a, b]^2").unwrap(), "(a . b)^2");
    assert_eq!(interpret("Dot[a, b, c]^2").unwrap(), "(a . b . c)^2");
    // Power binds tighter than Dot, so unparenthesized `a . b^2` is a
    // *different* expression, `Dot[a, Power[b, 2]]` — it must round-trip
    // without gaining parens around `b^2`.
    assert_eq!(interpret("a . b ^ 2").unwrap(), "a . b^2");
  }

  #[test]
  fn identity_matrix_dot_symbolic_vector() {
    assert_eq!(
      interpret("Dot[IdentityMatrix[2], {x, y}]").unwrap(),
      "{x, y}"
    );
    assert_eq!(
      interpret("Dot[IdentityMatrix[3], {a, b, c}]").unwrap(),
      "{a, b, c}"
    );
  }

  #[test]
  fn matrix_dot_symbolic_vector() {
    assert_eq!(
      interpret("Dot[{{2, 0}, {0, 3}}, {x, y}]").unwrap(),
      "{2*x, 3*y}"
    );
  }

  // Regression: Vector.Vector (and the Matrix.Vector/Vector.Matrix/
  // Matrix.Matrix cases built the same way) summed a symbolic dot
  // product's terms one at a time via repeated two-argument `Plus`
  // calls (`sum = eval_add(sum, term)`). Each call re-flattens and
  // re-collects the *whole* running sum, so summing n terms this way is
  // O(1) + O(2) + … + O(n) = O(n²) — turning a dot product against a
  // symbolic vector, the shape a PDE collocation method's equations take
  // (a numeric matrix row dotted with a vector of unknowns), into the
  // dominant cost of solving even a moderately large linear system. This
  // stayed hidden in small tests because the quadratic term only bites
  // once a single dot product has enough distinct symbolic terms.
  // Passing every term to `Plus` in one call instead keeps the work
  // linear in the vector length.
  #[test]
  fn large_sparse_symbolic_vector_dot_stays_fast() {
    let start = std::time::Instant::now();
    let result = interpret(
      "k = 45; row = Table[If[Mod[i, k] == 0, N[i], 0.], {i, 1, 2000}]; \
       total = row . Array[x, 2000]; \
       total /. Table[x[i] -> 1, {i, 1, 2000}]",
    )
    .unwrap();
    assert!(
      start.elapsed().as_secs() < 5,
      "a dot product against a symbolic vector must stay near-linear in \
       the vector length, not quadratic"
    );
    // Sum of every multiple of 45 in [1, 2000]: 45 + 90 + ... + 1980.
    let expected: f64 = (1..=2000).filter(|i| i % 45 == 0).sum::<i64>() as f64;
    let val: f64 = result.parse().expect("should be a number");
    assert_eq!(val, expected);
  }
}

mod array_dot {
  use super::*;

  #[test]
  fn vectors_contract_one() {
    // Contracting the single dimension of two vectors is the dot product.
    assert_eq!(
      interpret("ArrayDot[{1, 2, 3}, {4, 5, 6}, 1]").unwrap(),
      "32"
    );
  }

  #[test]
  fn matrices_contract_one() {
    // k = 1 over two matrices is ordinary matrix multiplication.
    assert_eq!(
      interpret("ArrayDot[{{1, 2}, {3, 4}}, {{5, 6}, {7, 8}}, 1]").unwrap(),
      "{{19, 22}, {43, 50}}"
    );
  }

  #[test]
  fn matrices_full_contraction_scalar() {
    // k = 2 contracts every dimension, giving the Frobenius inner product.
    assert_eq!(
      interpret("ArrayDot[{{1, 2}, {3, 4}}, {{5, 6}, {7, 8}}, 2]").unwrap(),
      "70"
    );
  }

  #[test]
  fn zero_contraction_is_outer_product() {
    assert_eq!(
      interpret("ArrayDot[{1, 2}, {3, 4}, 0]").unwrap(),
      "{{3, 4}, {6, 8}}"
    );
    assert_eq!(
      interpret("ArrayDot[{{1, 2}, {3, 4}}, {{5, 6}, {7, 8}}, 0]").unwrap(),
      "{{{{5, 6}, {7, 8}}, {{10, 12}, {14, 16}}}, \
       {{{15, 18}, {21, 24}}, {{20, 24}, {28, 32}}}}"
    );
  }

  #[test]
  fn non_square_matrices() {
    assert_eq!(
      interpret("ArrayDot[{{1, 2, 3}}, {{1}, {2}, {3}}, 1]").unwrap(),
      "{{14}}"
    );
    assert_eq!(
      interpret("ArrayDot[{{1, 2}, {3, 4}}, {{5, 6, 7}, {8, 9, 10}}, 1]")
        .unwrap(),
      "{{21, 24, 27}, {47, 54, 61}}"
    );
  }

  #[test]
  fn symbolic_entries() {
    assert_eq!(
      interpret("ArrayDot[{a, b}, {c, d}, 1]").unwrap(),
      "a*c + b*d"
    );
  }

  #[test]
  fn higher_rank_dimensions() {
    assert_eq!(
      interpret(
        "Dimensions[ArrayDot[Array[a, {2, 3, 4}], Array[b, {4, 5}], 1]]"
      )
      .unwrap(),
      "{2, 3, 5}"
    );
    assert_eq!(
      interpret(
        "Dimensions[ArrayDot[Array[a, {2, 3, 4}], Array[b, {3, 4, 5}], 2]]"
      )
      .unwrap(),
      "{2, 5}"
    );
  }

  #[test]
  fn depth_exceeded_is_unevaluated() {
    // k larger than the array depth stays unevaluated (emits ArrayDot::kspec).
    assert_eq!(
      interpret("ArrayDot[{1, 2}, {3, 4}, 2]").unwrap(),
      "ArrayDot[{1, 2}, {3, 4}, 2]"
    );
  }
}

mod det {
  use super::super::case_helpers::assert_case;
  use super::*;

  // A machine-complex matrix is reduced numerically, not symbolically (a
  // 30 x 30 one took minutes).
  #[test]
  fn machine_complex_matrix() {
    assert_eq!(
      interpret(
        "SeedRandom[1]; m = RandomComplex[{-1 - I, 1 + I}, {30, 30}]; \
         {First[AbsoluteTiming[d = Det[m]]] < 5, \
          Abs[d - Times @@ Eigenvalues[m]]/Abs[d] < 10^-8, \
          Det[{{1. + 0. I, 2.}, {2., 4.}}], \
          Chop[Det[{{1. + I, 2.}, {3., 4. - I}}] - (-1 + 3 I)]}"
      )
      .unwrap(),
      "{True, True, 0., 0}"
    );
  }

  // A large exact constant matrix (rotated unit vectors between points of
  // a regular 17-gon) is not run through a simplification pass, which cost
  // several times the sum of products itself and made a tessellation built
  // from hundreds of such determinants take seconds.
  #[test]
  fn large_constant_matrix_is_not_simplified() {
    assert_eq!(
      interpret(
        "rot[t_] := {{Cos[t], -Sin[t]}, {Sin[t], Cos[t]}}; \
         pt[k_] := {Cos[2 Pi k/17], Sin[2 Pi k/17]}; \
         dir[t_, a_, b_] := rot[t] . Normalize[pt[a] - pt[b]]; \
         ms = Table[{rot[Pi/3] . dir[2 Pi/3, k, k + 1], dir[-Pi/3, k + 1, k]}, \
           {k, 30}]; \
         plain = First[AbsoluteTiming[Table[\
           m[[1, 1]] m[[2, 2]] - m[[1, 2]] m[[2, 1]], {m, ms}]]]; \
         time = First[AbsoluteTiming[dets = Det /@ ms]]; \
         {time < 4 plain, AllTrue[dets, NumericQ], \
          Max[Abs[N[dets] + Sqrt[3.]/2]] < 10^-12}"
      )
      .unwrap(),
      "{True, True, True}"
    );
  }

  // Small constant determinants are still simplified.
  #[test]
  fn small_constant_matrix_is_simplified() {
    assert_eq!(
      interpret(
        "Det[{{1/Sqrt[1 + Sin[1]^2], Sin[1]/Sqrt[1 + Sin[1]^2]}, \
              {-Sin[1]/Sqrt[1 + Sin[1]^2], 1/Sqrt[1 + Sin[1]^2]}}]"
      )
      .unwrap(),
      "1"
    );
  }

  // Machine numbers with one symbolic row: expanded along that row
  // (Demonstration NinePointCubic's 10 x 10 cubic through nine points took
  // minutes of symbolic elimination).
  #[test]
  fn machine_matrix_with_one_symbolic_row() {
    assert_eq!(
      interpret(
        "f[{x_, y_}] := {1, x, x^2, x^3, y, y x, y x^2, y^2, y^2 x, y^3}; \
         kk = {{0.1, 2.5}, {-0.8, 2.1}, {0.4, 0.2}, {0.4, 0.8}, {1.31, 2.855}, \
         {1.8, 0.5}, {2.3, 1.7}, {2.16, -0.2}, {3.7, 1.5}}; \
         c = Det[Append[f /@ kk, {1, x, x^2, x^3, y, y x, y x^2, y^2, y^2 x, y^3}]]; \
         Round[{c /. {x -> 0, y -> 0}, Coefficient[c, x y^2]}]"
      )
      .unwrap(),
      "{11098, -3016}"
    );
    assert_eq!(
      interpret("Det[{{1., 2., 3.}, {4., 5., 6.5}, {p, q, r}}]").unwrap(),
      "-2.*p + 5.5*q - 3.*r"
    );
  }

  // A polynomial matrix's determinant is the expanded polynomial (over one
  // denominator for rational coefficients). Cofactor expansion skips zero
  // entries, and a matrix whose symbols all sit in one row (an
  // interpolation matrix) is expanded along that row with exact numeric
  // minors.
  #[test]
  fn polynomial_and_interpolation_matrices() {
    assert_eq!(
      interpret(
        "{Det[{{1, 2, a}, {3, 4, b}, {5, 6, c}}], Det[{{2, 4}, {6, 2 x}}], \
         Det[{{1/2, x}, {x, 1}}]}"
      )
      .unwrap(),
      "{-2*a + 4*b - 2*c, -24 + 4*x, (1 - 2*x^2)/2}"
    );
    assert_eq!(
      interpret(
        "kk = {{0, 0}, {1, 0}, {2, 1}, {-1, 2}, {3, 3}, {1, 4}, {-2, 1}, \
         {4, -1}, {2, 3}}; f[{a_, b_}] := {1, a, a^2, a^3, b, b a, b a^2, \
         b^2, b^2 a, b^3}; Det[Append[f /@ kk, {1, x, x^2, x^3, y, y x, \
         y x^2, y^2, y^2 x, y^3}]]"
      )
      .unwrap(),
      "-1928448*x + 2280960*x^2 - 352512*x^3 - 21648384*y + 6283008*x*y + \
       324864*x^2*y + 12731904*y^2 - 2944512*x*y^2 - 1506816*y^3"
    );
  }

  // Cofactor expansion skips zero entries, so a banded symbolic matrix
  // stays cheap.
  #[test]
  fn banded_symbolic_matrix() {
    assert_eq!(
      interpret(
        "m = Table[Which[i == j, a + i, Abs[i - j] == 1, b, True, 0], \
         {i, 9}, {j, 9}]; {LeafCount[Det[m]], Expand[Det[m]] /. \
         {a -> 1, b -> 2}}"
      )
      .unwrap(),
      "{183, -180480}"
    );
  }

  #[test]
  fn det_2x2() {
    assert_eq!(interpret("Det[{{1, 2}, {3, 4}}]").unwrap(), "-2");
  }

  #[test]
  fn det_3x3() {
    assert_eq!(
      interpret("Det[{{1, 0, 0}, {0, 2, 0}, {0, 0, 3}}]").unwrap(),
      "6"
    );
  }

  #[test]
  fn det_identity() {
    assert_eq!(interpret("Det[{{1, 0}, {0, 1}}]").unwrap(), "1");
  }

  #[test]
  fn det_symbolic_2x2() {
    assert_eq!(interpret("Det[{{a, b}, {c, d}}]").unwrap(), "-(b*c) + a*d");
  }

  #[test]
  fn det_symbolic_3x3() {
    assert_eq!(
      interpret("Det[{{a, b, c}, {d, e, f}, {g, h, i}}]").unwrap(),
      "-(c*e*g) + b*f*g + c*d*h - a*f*h - b*d*i + a*e*i"
    );
  }

  #[test]
  fn det_singular_3x3() {
    assert_eq!(
      interpret("Det[{{1, 2, 3}, {4, 5, 6}, {7, 8, 9}}]").unwrap(),
      "0"
    );
  }

  #[test]
  fn det_1x1() {
    assert_eq!(interpret("Det[{{7}}]").unwrap(), "7");
  }

  #[test]
  fn det_rational() {
    assert_eq!(interpret("Det[{{1/2, 1/3}, {1/4, 1/5}}]").unwrap(), "1/60");
  }

  #[test]
  fn det_unevaluated() {
    assert_eq!(interpret("Det[x]").unwrap(), "Det[x]");
  }

  #[test]
  fn det_large_integer_matrix_is_fast_and_exact() {
    // Regression: cofactor expansion is O(n!), so a 20x20 integer determinant
    // used to hang. The fraction-free Bareiss path computes it instantly.
    // {i + j} has rank 2, so its determinant is 0 for n >= 3.
    assert_eq!(
      interpret("Det[Table[i + j, {i, 20}, {j, 20}]]").unwrap(),
      "0"
    );
    // A non-singular larger matrix gives the exact value.
    assert_eq!(
      interpret("Det[Table[If[i == j, 2, 1], {i, 10}, {j, 10}]]").unwrap(),
      "11"
    );
    assert_eq!(interpret("Det[IdentityMatrix[25]]").unwrap(), "1");
    // Exact rational entries stay exact via fraction-free elimination.
    assert_eq!(
      interpret("Det[HilbertMatrix[5]]").unwrap(),
      "1/266716800000"
    );
  }

  #[test]
  fn det_polynomial() {
    assert_case(
      r#"m = Table[1 / (i + j + 1), {i, 3}, {j, 3}]; Det[m - x IdentityMatrix[3]]"#,
      // wolframscript leaves the common factor 2 in: (2 - 9510 x + …)/756000.
      r#"(1 - 4755*x + 255600*x^2 - 378000*x^3)/378000"#,
    );
  }
}

mod det_radicals {
  use super::*;

  // Radicals count as numbers: products of them multiply out.
  #[test]
  fn radical_products_expand() {
    assert_eq!(
      interpret("Det[{{1 + Sqrt[2], 1}, {1, 1 - Sqrt[2]}}]").unwrap(),
      "-2"
    );
    assert_eq!(
      interpret("Det[{{1 + Sqrt[2], 1}, {1, 1 + Sqrt[2]}}]").unwrap(),
      "2 + 2*Sqrt[2]"
    );
  }

  // Radicals left in a denominator are reduced to the exact value.
  #[test]
  fn radical_denominators_reduce() {
    assert_eq!(
      interpret("Det[{{1/(1 + Sqrt[2]), 1}, {1, 1/(1 - Sqrt[2])}}]").unwrap(),
      "-2"
    );
    // A rotation-reflection matrix written with golden-ratio entries.
    assert_eq!(
      interpret(
        "Det[{{(1 - Sqrt[5])/4, 1/2, (-3 + Sqrt[5] - 8/(1 + Sqrt[5]))/4}, \
         {1/2, 1/2 + 1/(1 + Sqrt[5]), 1/(1 + Sqrt[5])}, \
         {(-1 - Sqrt[5])/4, (-1 + Sqrt[5])/4, 1/2}}]"
      )
      .unwrap(),
      "-1"
    );
  }

  // The 60 rotations of the icosahedron, built from one face and sorted by
  // determinant, all have determinant 1.
  #[test]
  fn icosahedral_rotation_determinants() {
    assert_eq!(
      interpret(
        "t = (1 + Sqrt[5])/2; \
         v = {{0, t, 1}, {0, t, -1}, {0, -t, 1}, {0, -t, -1}, {1, 0, t}, \
           {-1, 0, t}, {1, 0, -t}, {-1, 0, -t}, {t, 1, 0}, {t, -1, 0}, \
           {-t, 1, 0}, {-t, -1, 0}}; \
         f = {{1, 2, 9}, {1, 2, 11}, {1, 5, 9}, {1, 5, 6}, {1, 6, 11}, \
           {2, 7, 9}, {2, 8, 11}, {5, 9, 10}, {3, 5, 6}, {6, 11, 12}, \
           {7, 9, 10}, {2, 7, 8}, {8, 11, 12}, {3, 5, 10}, {3, 6, 12}, \
           {4, 7, 10}, {4, 7, 8}, {4, 8, 12}, {3, 4, 10}, {3, 4, 12}}; \
         inv = FullSimplify[Inverse[v[[f[[1]]]]]]; \
         ms = FullSimplify[inv . v[[#]]] & /@ Flatten[Permutations /@ f, 1]; \
         Tally[Det /@ ms]"
      )
      .unwrap(),
      "{{1, 60}, {-1, 60}}"
    );
  }
}

mod permanent {
  use super::*;

  #[test]
  fn numeric_matrices() {
    // Like the determinant but with all-positive signs: 1*4 + 2*3 = 10.
    assert_eq!(interpret("Permanent[{{1, 2}, {3, 4}}]").unwrap(), "10");
    assert_eq!(
      interpret("Permanent[{{1, 2, 3}, {4, 5, 6}, {7, 8, 9}}]").unwrap(),
      "450"
    );
    assert_eq!(
      interpret(
        "Permanent[{{1, 1, 1, 1}, {2, 2, 2, 2}, {3, 3, 3, 3}, {4, 4, 4, 4}}]"
      )
      .unwrap(),
      "576"
    );
    assert_eq!(interpret("Permanent[{{5}}]").unwrap(), "5");
    assert_eq!(interpret("Permanent[IdentityMatrix[3]]").unwrap(), "1");
  }

  #[test]
  fn symbolic_matrix() {
    assert_eq!(
      interpret("Permanent[{{a, b}, {c, d}}]").unwrap(),
      "b*c + a*d"
    );
  }

  #[test]
  fn non_square_stays_unevaluated() {
    assert_eq!(
      interpret("Permanent[{{1, 2, 3}, {4, 5, 6}}]").unwrap(),
      "Permanent[{{1, 2, 3}, {4, 5, 6}}]"
    );
  }

  #[test]
  fn large_numeric_matrix_uses_ryser() {
    // Regression: the O(n!) permutation sum hung for n >= 12. Ryser's
    // O(2^n n^2) formula computes it instantly. Exact values match
    // wolframscript.
    assert_eq!(
      interpret("Permanent[Table[i + j, {i, 12}, {j, 12}]]").unwrap(),
      "4158410247782904833280"
    );
    // Exact rational entries stay exact.
    assert_eq!(
      interpret("Permanent[HilbertMatrix[4]]").unwrap(),
      "32547/224000"
    );
  }
}

mod inverse {
  use super::*;

  // A badly conditioned machine-complex matrix is inverted like a real one
  // (singular only on an exactly zero pivot), as wolframscript does
  // (RapidStabilizationOfHeatAndStructureInteractionsWithBoundary).
  #[test]
  fn badly_conditioned_complex_matrix() {
    assert_eq!(
      interpret("Inverse[{{1. + 0. I, 1.}, {1., 1. + 1*^-15}}]").unwrap(),
      "{{9.007199254741002*^14 + 0.*I, -9.007199254740992*^14 + 0.*I}, \
       {-9.007199254740992*^14 + 0.*I, 9.007199254740992*^14 + 0.*I}}"
    );
  }

  // An inexact number inside an entry makes the matrix a machine one,
  // inverted numerically rather than by cofactors.
  #[test]
  fn inexact_inside_an_entry_is_machine() {
    assert_eq!(
      interpret("Round[10^6 Inverse[{{0.5 Sqrt[2], 1}, {2, 3}}]]").unwrap(),
      "{{24727922, -8242641}, {-16485281, 5828427}}"
    );
    assert_eq!(
      interpret(
        "m = Table[If[i == j, 2. + Sqrt[i], If[Abs[i - j] == 1, -1, 0]], \
         {i, 12}, {j, 12}]; Round[10^6 Total[Flatten[Inverse[m] . m]]]"
      )
      .unwrap(),
      "12000000"
    );
  }

  #[test]
  fn inverse_triangular_symbolic() {
    assert_eq!(
      interpret("Inverse[{{1, x, z}, {0, 1, w}, {0, 0, 1}}]").unwrap(),
      "{{1, -x, w*x - z}, {0, 1, -w}, {0, 0, 1}}"
    );
    assert_eq!(
      interpret("Inverse[{{2, 0}, {y, 3}}]").unwrap(),
      "{{1/2, 0}, {-1/6*y, 1/3}}"
    );
  }

  #[test]
  fn inverse_large_symbolic_triangular_is_fast() {
    assert_eq!(
      interpret(
        "m = Table[If[j > i, 1, 0], {i, 15}, {j, 15}]; \
         Expand[(a m) . Inverse[IdentityMatrix[15] - b a m]][[1, 3]]"
      )
      .unwrap(),
      "a + a^2*b"
    );
  }

  #[test]
  fn inverse_2x2() {
    assert_eq!(
      interpret("Inverse[{{1, 2}, {3, 4}}]").unwrap(),
      "{{-2, 1}, {3/2, -1/2}}"
    );
  }

  #[test]
  fn linear_solve_with_a_matrix_right_hand_side_and_sparse_operator() {
    // Each column of the right-hand side is solved (wolframscript values),
    // and the operator form applies to a SparseArray matrix.
    assert_eq!(
      interpret(
        "{InputForm[LinearSolve[{{2., 1.}, {1., 3.}}, {{1., 2., 3.}, {0., 1., 1.}}]], \
         Max[Abs[LinearSolve[SparseArray[{{i_, i_} -> 2., {i_, j_} /; Abs[i - j] == 1 \
         -> -1.}, {3, 3}]][{1., 2., 3.}] - {2.5, 4., 3.5}]] < 10^-12}"
      )
      .unwrap(),
      "{InputForm[{{0.6, 1., 1.6}, {-0.2, 0., -0.2}}], True}"
    );
    let start = std::time::Instant::now();
    assert_eq!(
      interpret(
        "SeedRandom[1]; m = RandomReal[1, {300, 300}] + 10 IdentityMatrix[300]; \
         b = RandomReal[1, {300, 40}]; Max[Abs[m . LinearSolve[m, b] - b]] < 10^-10"
      )
      .unwrap(),
      "True"
    );
    assert!(start.elapsed().as_secs() < 15, "took {:?}", start.elapsed());
  }

  #[test]
  fn inverse_and_dot_of_machine_complex_matrices() {
    // Values from wolframscript.
    assert_eq!(
      interpret(
        "InputForm[{Inverse[{{1. + 2. I, 0.5}, {0.25, 3. - I}}][[1, 1]], \
         {{1. + I, 2.}, {1., 3.}} . {{1. - I, 0.}, {0., 1.}}}]"
      )
      .unwrap(),
      "InputForm[{0.19737263697532842 - 0.4075616789490548*I, \
       {{2. + 0.*I, 2. + 0.*I}, {1. - 1.*I, 3. + 0.*I}}}]"
    );
    // A large complex system stays a machine computation.
    let start = std::time::Instant::now();
    assert_eq!(
      interpret(
        "SeedRandom[3]; m = RandomComplex[{-1 - I, 1 + I}, {120, 120}]; \
         Max[Abs[Inverse[m] . m - IdentityMatrix[120]]] < 10^-9"
      )
      .unwrap(),
      "True"
    );
    assert!(start.elapsed().as_secs() < 60, "took {:?}", start.elapsed());
  }

  #[test]
  fn inverse_of_a_large_exact_matrix_is_eliminated() {
    // Regression: the adjugate's n^2 determinants took 116 s on this
    // 40-by-40 rational matrix (wolframscript: 0.02 s).
    let start = std::time::Instant::now();
    assert_eq!(
      interpret(
        "n = 40; m = Table[Which[i == j, 2/3, Abs[i - j] == 1, 1/7, True, 0], \
         {i, n}, {j, n}]; r = Inverse[m]; {r . m == IdentityMatrix[n], r[[1, 1]]}"
      )
      .unwrap(),
      "{True, 1607934203810280302171869536977730565698772920/\
       1020238488101510497393661299133534060063794441}"
    );
    assert!(start.elapsed().as_secs() < 15, "took {:?}", start.elapsed());
  }

  #[test]
  fn inverse_identity() {
    assert_eq!(
      interpret("Inverse[{{1, 0}, {0, 1}}]").unwrap(),
      "{{1, 0}, {0, 1}}"
    );
  }

  #[test]
  fn inverse_symbolic_2x2() {
    assert_eq!(
      interpret("Inverse[{{a, b}, {c, d}}]").unwrap(),
      "{{d/(-(b*c) + a*d), -(b/(-(b*c) + a*d))}, {-(c/(-(b*c) + a*d)), a/(-(b*c) + a*d)}}"
    );
  }

  // Over a polynomial matrix each entry is an expanded cofactor over the
  // expanded determinant — Det's own form — so `Inverse[m] Det[m]` cancels
  // to the adjugate. With the determinant left as a cofactor expansion,
  // the CIE chromaticity Demonstration's `Simplify` of the 3x3 case ran
  // for minutes.
  #[test]
  fn inverse_symbolic_entries_over_expanded_determinant() {
    assert_eq!(
      interpret(
        "{Inverse[{{(1 + x)^2, 1}, {1, x}}], Inverse[{{a, b, c}, {d, e, f}, {g, h, k}}][[2]], \
          Inverse[{{x, x}, {0, x}}]}"
      )
      .unwrap(),
      "{{{x/(-1 + x + 2*x^2 + x^3), -(-1 + x + 2*x^2 + x^3)^(-1)}, \
       {-(-1 + x + 2*x^2 + x^3)^(-1), (1 + 2*x + x^2)/(-1 + x + 2*x^2 + x^3)}}, \
       {(f*g - d*k)/(-(c*e*g) + b*f*g + c*d*h - a*f*h - b*d*k + a*e*k), \
       (-(c*g) + a*k)/(-(c*e*g) + b*f*g + c*d*h - a*f*h - b*d*k + a*e*k), \
       (c*d - a*f)/(-(c*e*g) + b*f*g + c*d*h - a*f*h - b*d*k + a*e*k)}, \
       {{x^(-1), -x^(-1)}, {0, x^(-1)}}}"
    );
    assert_eq!(
      interpret(
        "m = {{xr, yr, zr}, {xg, yg, zg}, {xb, yb, zb}}; \
         Simplify[Transpose[Inverse[m] Det[m]] . ({xw, yw, zw}/yw)]"
      )
      .unwrap(),
      "{(xw*yg*zb - xg*yw*zb - xw*yb*zg + xb*yw*zg + xg*yb*zw - xb*yg*zw)/yw, \
       (-(xw*yr*zb) + xr*yw*zb + xw*yb*zr - xb*yw*zr - xr*yb*zw + xb*yr*zw)/yw, \
       (xw*yr*zg - xr*yw*zg - xw*yg*zr + xg*yw*zr + xr*yg*zw - xg*yr*zw)/yw}"
    );
  }

  #[test]
  fn inverse_times_identity() {
    // A . Inverse[A] should give identity matrix for numeric matrices
    assert_eq!(
      interpret("{{1, 2}, {3, 4}} . Inverse[{{1, 2}, {3, 4}}]").unwrap(),
      "{{1, 0}, {0, 1}}"
    );
  }

  #[test]
  fn inverse_rational_matrix() {
    // Inverse of Hilbert-like matrix with rational entries must stay exact
    assert_eq!(
      interpret("Inverse[Table[1 / (i + j + 1), {i, 3}, {j, 3}]]").unwrap(),
      "{{300, -900, 630}, {-900, 2880, -2100}, {630, -2100, 1575}}"
    );
  }

  #[test]
  fn inverse_rational_2x2() {
    // Inverse of a 2x2 matrix with rational entries
    assert_eq!(
      interpret("Inverse[{{1/2, 1/3}, {1/4, 1/5}}]").unwrap(),
      "{{12, -20}, {-15, 30}}"
    );
  }

  #[test]
  fn inverse_singular_returns_unevaluated() {
    // Matches wolframscript: a singular matrix emits Inverse::sing and
    // returns the expression unevaluated, not a hard error.
    assert_eq!(
      interpret("Inverse[{{1, 0}, {0, 0}}]").unwrap(),
      "Inverse[{{1, 0}, {0, 0}}]"
    );
  }
}

mod tr {
  use super::*;

  #[test]
  fn trace_2x2() {
    assert_eq!(interpret("Tr[{{1, 2}, {3, 4}}]").unwrap(), "5");
  }

  #[test]
  fn trace_3x3() {
    assert_eq!(
      interpret("Tr[{{1, 0, 0}, {0, 2, 0}, {0, 0, 3}}]").unwrap(),
      "6"
    );
  }

  #[test]
  fn trace_vector() {
    assert_eq!(interpret("Tr[{1, 2, 3}]").unwrap(), "6");
  }

  #[test]
  fn trace_with_times() {
    assert_eq!(
      interpret("Tr[{{1, 2, 3}, {4, 5, 6}, {7, 8, 9}}, Times]").unwrap(),
      "45"
    );
  }

  #[test]
  fn trace_symbolic_with_times() {
    assert_eq!(interpret("Tr[{{a, b}, {c, d}}, Times]").unwrap(), "a*d");
  }

  #[test]
  fn trace_vector_with_times() {
    assert_eq!(interpret("Tr[{2, 3, 4}, Times]").unwrap(), "24");
  }

  #[test]
  fn trace_matrix_with_list_returns_diagonal() {
    // Tr[m, List] returns the list of diagonal entries.
    assert_eq!(
      interpret("Tr[{{1, 2, 3}, {4, 5, 6}, {7, 8, 9}}, List]").unwrap(),
      "{1, 5, 9}"
    );
    // Non-square matrix: take min(rows, cols) diagonal entries.
    assert_eq!(
      interpret("Tr[{{1, 2, 3}, {4, 5, 6}}, List]").unwrap(),
      "{1, 5}"
    );
  }

  // Tr[array] for a rank >= 3 array sums the super-diagonal a[[i, i, ..., i]]
  // over i = 1..min(dimensions), producing a scalar. Previously Woxi only
  // contracted the first two levels and returned a list.

  #[test]
  fn trace_rank_three_cube() {
    assert_eq!(
      interpret("Tr[Array[a, {2, 2, 2}]]").unwrap(),
      "a[1, 1, 1] + a[2, 2, 2]"
    );
  }

  #[test]
  fn trace_rank_three_3x3x3() {
    assert_eq!(
      interpret("Tr[Array[a, {3, 3, 3}]]").unwrap(),
      "a[1, 1, 1] + a[2, 2, 2] + a[3, 3, 3]"
    );
  }

  #[test]
  fn trace_rank_three_non_cubic_uses_min_dimension() {
    // The diagonal runs i = 1..min(2, 3, 4) = 2.
    assert_eq!(
      interpret("Tr[Array[a, {2, 3, 4}]]").unwrap(),
      "a[1, 1, 1] + a[2, 2, 2]"
    );
  }

  #[test]
  fn trace_rank_four() {
    assert_eq!(
      interpret("Tr[Array[a, {2, 2, 2, 2}]]").unwrap(),
      "a[1, 1, 1, 1] + a[2, 2, 2, 2]"
    );
  }

  // Tr[t, f, n] contracts the first n indices: it combines the slices
  // t[[i, i, ..., i (n times), ...]] with f, clamping n to the rank.
  #[test]
  fn trace_with_level() {
    // n = 2 is the ordinary matrix trace.
    assert_eq!(interpret("Tr[{{1, 2}, {3, 4}}, Plus, 2]").unwrap(), "5");
    // n = 1 combines the top-level rows: Plus[{1, 2}, {3, 4}] = {4, 6}.
    assert_eq!(
      interpret("Tr[{{1, 2}, {3, 4}}, Plus, 1]").unwrap(),
      "{4, 6}"
    );
    // A different combiner and List collector.
    assert_eq!(interpret("Tr[{{1, 2}, {3, 4}}, Times, 2]").unwrap(), "4");
    assert_eq!(
      interpret("Tr[{{1, 2}, {3, 4}}, List, 2]").unwrap(),
      "{1, 4}"
    );
    // Non-square: the diagonal length is min(2, 3) = 2.
    assert_eq!(
      interpret("Tr[{{1, 2, 3}, {4, 5, 6}}, Plus, 2]").unwrap(),
      "6"
    );
    // Rank-3: n = 2 leaves the third index free, giving slice lists.
    assert_eq!(
      interpret("Tr[Array[a, {2, 2, 2}], List, 2]").unwrap(),
      "{{a[1, 1, 1], a[1, 1, 2]}, {a[2, 2, 1], a[2, 2, 2]}}"
    );
    // n above the rank is clamped, and n on a vector combines all entries.
    assert_eq!(interpret("Tr[{{1, 2}, {3, 4}}, Plus, 3]").unwrap(), "5");
    assert_eq!(interpret("Tr[{1, 2, 3}, Plus, 2]").unwrap(), "6");
  }

  // A zero level is rejected with Tr::intnz and stays unevaluated.
  #[test]
  fn trace_zero_level_rejected() {
    let r =
      woxi::interpret_with_stdout("Tr[{{1, 2}, {3, 4}}, Plus, 0]").unwrap();
    assert_eq!(r.result, "Tr[{{1, 2}, {3, 4}}, Plus, 0]");
    assert!(
      r.warnings.iter().any(|w| w.contains("Tr::intnz")),
      "expected intnz message, got {:?}",
      r.warnings
    );
  }

  #[test]
  fn trace_rank_three_with_times() {
    assert_eq!(
      interpret("Tr[Array[a, {2, 2, 2}], Times]").unwrap(),
      "a[1, 1, 1]*a[2, 2, 2]"
    );
  }
}

mod identity_matrix {
  use super::*;

  #[test]
  fn identity_3() {
    assert_eq!(
      interpret("IdentityMatrix[3]").unwrap(),
      "{{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}"
    );
  }

  #[test]
  fn identity_1() {
    assert_eq!(interpret("IdentityMatrix[1]").unwrap(), "{{1}}");
  }

  #[test]
  fn identity_rectangular_wide() {
    // IdentityMatrix[{m, n}] gives the m×n matrix with 1s on the leading
    // diagonal and 0s elsewhere.
    assert_eq!(
      interpret("IdentityMatrix[{2, 3}]").unwrap(),
      "{{1, 0, 0}, {0, 1, 0}}"
    );
  }

  #[test]
  fn identity_rectangular_tall() {
    assert_eq!(
      interpret("IdentityMatrix[{3, 2}]").unwrap(),
      "{{1, 0}, {0, 1}, {0, 0}}"
    );
  }

  #[test]
  fn identity_rectangular_square() {
    // {n, n} matches IdentityMatrix[n].
    assert_eq!(
      interpret("IdentityMatrix[{3, 3}]").unwrap(),
      "{{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}"
    );
  }

  #[test]
  fn identity_sparse_array() {
    // IdentityMatrix[n, SparseArray] returns the identity as a SparseArray in
    // the same CSR form as SparseArray[IdentityMatrix[n]].
    assert_eq!(
      interpret("IdentityMatrix[3, SparseArray]").unwrap(),
      "SparseArray[Automatic, {3, 3}, 0, {1, {{0, 1, 2, 3}, \
       {{1}, {2}, {3}}}, {1, 1, 1}}]"
    );
    assert_eq!(
      interpret("IdentityMatrix[1, SparseArray]").unwrap(),
      "SparseArray[Automatic, {1, 1}, 0, {1, {{0, 1}, {{1}}}, {1}}]"
    );
    // Normal densifies back to the identity, and it dots like the identity.
    assert_eq!(
      interpret("Normal[IdentityMatrix[3, SparseArray]]").unwrap(),
      "{{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}"
    );
    assert_eq!(
      interpret("IdentityMatrix[3, SparseArray] . {a, b, c}").unwrap(),
      "{a, b, c}"
    );
  }
}

mod diagonal_matrix {
  use super::*;

  #[test]
  fn diagonal_basic() {
    assert_eq!(
      interpret("DiagonalMatrix[{1, 2, 3}]").unwrap(),
      "{{1, 0, 0}, {0, 2, 0}, {0, 0, 3}}"
    );
  }

  #[test]
  fn superdiagonal() {
    assert_eq!(
      interpret("DiagonalMatrix[{a, b}, 1]").unwrap(),
      "{{0, a, 0}, {0, 0, b}, {0, 0, 0}}"
    );
  }

  #[test]
  fn subdiagonal() {
    assert_eq!(
      interpret("DiagonalMatrix[{a, b}, -1]").unwrap(),
      "{{0, 0, 0}, {a, 0, 0}, {0, b, 0}}"
    );
  }

  #[test]
  fn explicit_zero_offset() {
    assert_eq!(
      interpret("DiagonalMatrix[{1, 2, 3}, 0]").unwrap(),
      "{{1, 0, 0}, {0, 2, 0}, {0, 0, 3}}"
    );
  }

  #[test]
  fn superdiagonal_three_elements() {
    assert_eq!(
      interpret("DiagonalMatrix[{a, b, c}, 1]").unwrap(),
      "{{0, a, 0, 0}, {0, 0, b, 0}, {0, 0, 0, c}, {0, 0, 0, 0}}"
    );
  }

  #[test]
  fn subdiagonal_three_elements() {
    assert_eq!(
      interpret("DiagonalMatrix[{a, b, c}, -1]").unwrap(),
      "{{0, 0, 0, 0}, {a, 0, 0, 0}, {0, b, 0, 0}, {0, 0, c, 0}}"
    );
  }

  #[test]
  fn offset_2() {
    assert_eq!(
      interpret("DiagonalMatrix[{x}, 2]").unwrap(),
      "{{0, 0, x}, {0, 0, 0}, {0, 0, 0}}"
    );
  }

  // The 3-argument form DiagonalMatrix[list, k, m] forces an m×m matrix,
  // padding (or clipping) instead of the auto-sized len + |k|.
  #[test]
  fn explicit_dimension() {
    assert_eq!(
      interpret("DiagonalMatrix[{1, 2, 3}, 0, 4]").unwrap(),
      "{{1, 0, 0, 0}, {0, 2, 0, 0}, {0, 0, 3, 0}, {0, 0, 0, 0}}"
    );
    assert_eq!(
      interpret("DiagonalMatrix[{1, 2}, 0, 3]").unwrap(),
      "{{1, 0, 0}, {0, 2, 0}, {0, 0, 0}}"
    );
    assert_eq!(
      interpret("DiagonalMatrix[{1, 2, 3}, 1, 4]").unwrap(),
      "{{0, 1, 0, 0}, {0, 0, 2, 0}, {0, 0, 0, 3}, {0, 0, 0, 0}}"
    );
    assert_eq!(
      interpret("DiagonalMatrix[{1, 2, 3}, -1, 4]").unwrap(),
      "{{0, 0, 0, 0}, {1, 0, 0, 0}, {0, 2, 0, 0}, {0, 0, 3, 0}}"
    );
    // An explicit dimension smaller than the diagonal clips it.
    assert_eq!(
      interpret("DiagonalMatrix[{1, 2, 3, 4, 5}, 0, 3]").unwrap(),
      "{{1, 0, 0}, {0, 2, 0}, {0, 0, 3}}"
    );
    // Inexact promotion still applies with an explicit dimension.
    assert_eq!(
      interpret("DiagonalMatrix[{1, 2., 3}, 0, 4]").unwrap(),
      "{{1., 0., 0., 0.}, {0., 2., 0., 0.}, {0., 0., 3., 0.}, \
       {0., 0., 0., 0.}}"
    );
  }

  #[test]
  fn offset_neg2() {
    assert_eq!(
      interpret("DiagonalMatrix[{x}, -2]").unwrap(),
      "{{0, 0, 0}, {0, 0, 0}, {x, 0, 0}}"
    );
  }

  #[test]
  fn inexact_diagonal_fills_with_real_zero() {
    // An inexact diagonal makes the whole matrix inexact: the off-diagonal
    // fill is the machine real 0., not the exact Integer 0.
    assert_eq!(
      interpret("DiagonalMatrix[{1., 2.}]").unwrap(),
      "{{1., 0.}, {0., 2.}}"
    );
    assert_eq!(
      interpret("Head[DiagonalMatrix[{1., 2.}][[1, 2]]]").unwrap(),
      "Real"
    );
  }

  #[test]
  fn mixed_diagonal_promotes_exact_numbers() {
    // A single inexact entry promotes the exact numeric entries to Real,
    // but leaves symbolic entries untouched.
    assert_eq!(
      interpret("DiagonalMatrix[{1, 2.}]").unwrap(),
      "{{1., 0.}, {0., 2.}}"
    );
    assert_eq!(
      interpret("DiagonalMatrix[{1/2, 2.}]").unwrap(),
      "{{0.5, 0.}, {0., 2.}}"
    );
    assert_eq!(
      interpret("DiagonalMatrix[{a, 2.}]").unwrap(),
      "{{a, 0.}, {0., 2.}}"
    );
  }

  #[test]
  fn inexact_diagonal_with_offset() {
    assert_eq!(
      interpret("DiagonalMatrix[{1., 2.}, 1]").unwrap(),
      "{{0., 1., 0.}, {0., 0., 2.}, {0., 0., 0.}}"
    );
  }

  #[test]
  fn exact_diagonal_stays_exact() {
    // A purely exact diagonal keeps Integer zeros.
    assert_eq!(
      interpret("DiagonalMatrix[{1, 2}]").unwrap(),
      "{{1, 0}, {0, 2}}"
    );
  }
}

mod block_diagonal_matrix {
  use super::*;

  #[test]
  fn structured_form() {
    // Multiple blocks yield a structured array (matching wolframscript).
    assert_eq!(
      interpret("BlockDiagonalMatrix[{{{1}}, {{2, 3}, {4, 5}}}]").unwrap(),
      "BlockDiagonalMatrix[StructuredArray`StructuredData[{3, 3}, \
       {{{{1}}, {{2, 3}, {4, 5}}}, {1, 2, 3}, {1, 2, 3}}]]"
    );
  }

  #[test]
  fn normal_densifies() {
    // Normal expands the structured array to the dense block-diagonal matrix.
    assert_eq!(
      interpret("Normal[BlockDiagonalMatrix[{{{1}}, {{2, 3}, {4, 5}}}]]")
        .unwrap(),
      "{{1, 0, 0}, {0, 2, 3}, {0, 4, 5}}"
    );
    assert_eq!(
      interpret("Normal[BlockDiagonalMatrix[{{{1}}, {{2}}, {{3}}}]]").unwrap(),
      "{{1, 0, 0}, {0, 2, 0}, {0, 0, 3}}"
    );
    // Symbolic entries are preserved.
    assert_eq!(
      interpret("Normal[BlockDiagonalMatrix[{{{a}}, {{b, c}, {d, e}}}]]")
        .unwrap(),
      "{{a, 0, 0}, {0, b, c}, {0, d, e}}"
    );
  }

  #[test]
  fn single_block_is_plain_matrix() {
    // A single block returns that block directly (Head List, not structured).
    assert_eq!(
      interpret("BlockDiagonalMatrix[{{{1, 2}, {3, 4}}}]").unwrap(),
      "{{1, 2}, {3, 4}}"
    );
  }

  #[test]
  fn dot_densifies() {
    // A structured block-diagonal matrix densifies in Dot products.
    assert_eq!(
      interpret("BlockDiagonalMatrix[{{{1}}, {{2, 3}, {4, 5}}}] . {1, 1, 1}")
        .unwrap(),
      "{1, 5, 9}"
    );
  }

  #[test]
  fn invalid_blocks_stay_unevaluated() {
    // wolframscript leaves an empty list and non-square blocks unevaluated.
    assert_eq!(
      interpret("BlockDiagonalMatrix[{}]").unwrap(),
      "BlockDiagonalMatrix[{}]"
    );
    assert_eq!(
      interpret("BlockDiagonalMatrix[{{{1, 2, 3}}, {{4}, {5}}}]").unwrap(),
      "BlockDiagonalMatrix[{{{1, 2, 3}}, {{4}, {5}}}]"
    );
  }

  #[test]
  fn generic_array_access() {
    // Regression: Dimensions, Part and ArrayRules used to index into the
    // StructuredData payload instead of the matrix the wrapper represents,
    // giving `{1}`, a Part::partw error and a pair of nonsense rules.
    assert_eq!(
      interpret("Dimensions[BlockDiagonalMatrix[{{{1, 2}, {3, 4}}, {{5}}}]]")
        .unwrap(),
      "{3, 3}"
    );
    assert_eq!(
      interpret("BlockDiagonalMatrix[{{{1, 2}, {3, 4}}, {{5}}}][[2, 2]]")
        .unwrap(),
      "4"
    );
    assert_eq!(
      interpret("ArrayRules[BlockDiagonalMatrix[{{{1, 2}, {3, 4}}, {{5}}}]]")
        .unwrap(),
      "{{1, 1} -> 1, {1, 2} -> 2, {2, 1} -> 3, {2, 2} -> 4, {3, 3} -> 5, \
       {_, _} -> 0}"
    );
  }
}

mod cauchy_matrix {
  use super::*;

  #[test]
  fn structured_form() {
    // CauchyMatrix[x, y] keeps the generating vectors in a structured array.
    assert_eq!(
      interpret("CauchyMatrix[{1, 2, 3}, {1, 5, 6}]").unwrap(),
      "CauchyMatrix[StructuredArray`StructuredData[{3, 3}, \
       {{1, 2, 3}, {1, 5, 6}}]]"
    );
    // CauchyMatrix[x] is CauchyMatrix[x, x].
    assert_eq!(
      interpret("CauchyMatrix[{1, 2, 3}]").unwrap(),
      "CauchyMatrix[StructuredArray`StructuredData[{3, 3}, \
       {{1, 2, 3}, {1, 2, 3}}]]"
    );
    // An empty list of options is not a generating vector.
    assert_eq!(
      interpret("CauchyMatrix[{1, 2}, {}]").unwrap(),
      "CauchyMatrix[StructuredArray`StructuredData[{2, 2}, \
       {{1, 2}, {1, 2}}]]"
    );
  }

  #[test]
  fn normal_densifies() {
    // Entry (i, j) is 1/(x_i + y_j).
    assert_eq!(
      interpret("Normal[CauchyMatrix[{1, 2, 3}, {1, 5, 6}]]").unwrap(),
      "{{1/2, 1/6, 1/7}, {1/3, 1/7, 1/8}, {1/4, 1/8, 1/9}}"
    );
    assert_eq!(
      interpret("Normal[CauchyMatrix[{1, 2, 3}]]").unwrap(),
      "{{1/2, 1/3, 1/4}, {1/3, 1/4, 1/5}, {1/4, 1/5, 1/6}}"
    );
    // Rectangular: m = Length[x], n = Length[y].
    assert_eq!(
      interpret("Normal[CauchyMatrix[{1, 2, 3}, {1, 5}]]").unwrap(),
      "{{1/2, 1/6}, {1/3, 1/7}, {1/4, 1/8}}"
    );
    // Symbolic generating vectors are kept symbolic.
    assert_eq!(
      interpret("Normal[CauchyMatrix[{a, b}, {c, d}]]").unwrap(),
      "{{(a + c)^(-1), (a + d)^(-1)}, {(b + c)^(-1), (b + d)^(-1)}}"
    );
    // Machine reals stay machine reals.
    assert_eq!(
      interpret("Normal[CauchyMatrix[{1., 2.}, {3., 4.}]]").unwrap(),
      "{{0.25, 0.2}, {0.2, 0.16666666666666666}}"
    );
  }

  #[test]
  fn dense_target_structure() {
    // TargetStructure -> "Dense" skips the structured array.
    assert_eq!(
      interpret("CauchyMatrix[{1, 2}, {3, 4}, TargetStructure -> \"Dense\"]")
        .unwrap(),
      "{{1/4, 1/5}, {1/5, 1/6}}"
    );
    assert_eq!(
      interpret("CauchyMatrix[{1, 2}, TargetStructure -> \"Dense\"]").unwrap(),
      "{{1/2, 1/3}, {1/3, 1/4}}"
    );
    // Automatic and "Structured" both keep the structured form.
    assert_eq!(
      interpret("CauchyMatrix[{1, 2}, {3, 4}, TargetStructure -> Automatic]")
        .unwrap(),
      "CauchyMatrix[StructuredArray`StructuredData[{2, 2}, \
       {{1, 2}, {3, 4}}]]"
    );
    assert_eq!(
      interpret(
        "CauchyMatrix[{1, 2}, {3, 4}, TargetStructure -> \"Structured\"]"
      )
      .unwrap(),
      "CauchyMatrix[StructuredArray`StructuredData[{2, 2}, \
       {{1, 2}, {3, 4}}]]"
    );
  }

  #[test]
  fn generic_array_access() {
    assert_eq!(
      interpret("Dimensions[CauchyMatrix[{1, 2, 3}, {1, 5}]]").unwrap(),
      "{3, 2}"
    );
    assert_eq!(
      interpret("CauchyMatrix[{1, 2, 3}, {1, 5}][[3, 2]]").unwrap(),
      "1/8"
    );
    assert_eq!(
      interpret("ArrayRules[CauchyMatrix[{1, 2}, {1, 2}]]").unwrap(),
      "{{1, 1} -> 1/2, {1, 2} -> 1/3, {2, 1} -> 1/3, {2, 2} -> 1/4, \
       {_, _} -> 0}"
    );
    // The structured matrix densifies in Dot products.
    assert_eq!(
      interpret("CauchyMatrix[{1, 2}, {3, 4}] . {1, 1}").unwrap(),
      "{9/20, 11/30}"
    );
    assert_eq!(
      interpret("Total[CauchyMatrix[{1, 2}, {3, 4}]]").unwrap(),
      "{9/20, 11/30}"
    );
  }

  #[test]
  fn recovers_generating_vectors() {
    // CauchyMatrix[mat] recovers the generating vectors, normalized so that
    // y_1 == 0.
    assert_eq!(
      interpret("CauchyMatrix[{{1/2, 1/3}, {1/3, 1/4}}]").unwrap(),
      "CauchyMatrix[StructuredArray`StructuredData[{2, 2}, {{2, 3}, {0, 1}}]]"
    );
    assert_eq!(
      interpret("CauchyMatrix[Normal[CauchyMatrix[{1, 2}, {5, 7}]]]").unwrap(),
      "CauchyMatrix[StructuredArray`StructuredData[{2, 2}, {{6, 7}, {0, 2}}]]"
    );
    // A single row is always a Cauchy matrix.
    assert_eq!(
      interpret("CauchyMatrix[{{1, 2, 3}}]").unwrap(),
      "CauchyMatrix[StructuredArray`StructuredData[{1, 3}, \
       {{1}, {0, -1/2, -2/3}}]]"
    );
    // Machine-arithmetic entries are matched to a tolerance.
    assert_eq!(
      interpret("CauchyMatrix[N[Normal[CauchyMatrix[{1, 2}, {3, 4}]]]]")
        .unwrap(),
      "CauchyMatrix[StructuredArray`StructuredData[{2, 2}, \
       {{4., 5.}, {0., 1.}}]]"
    );
  }

  #[test]
  fn vanishing_denominator_reports_cmvecs() {
    clear_state();
    assert_eq!(
      interpret("CauchyMatrix[{1, 2}, {-1, 3}]").unwrap(),
      "CauchyMatrix[{1, 2}, {-1, 3}]"
    );
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains(
        "CauchyMatrix::cmvecs: A Cauchy matrix could not be constructed \
         from the vectors {1, 2} and {-1, 3}."
      )),
      "got {msgs:?}"
    );
    // The one-argument form duplicates the vector, so x_i + x_j can vanish.
    clear_state();
    assert_eq!(
      interpret("CauchyMatrix[{1, -1}]").unwrap(),
      "CauchyMatrix[{1, -1}]"
    );
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains(
        "CauchyMatrix::cmvecs: A Cauchy matrix could not be constructed \
         from the vectors {1, -1} and {1, -1}."
      )),
      "got {msgs:?}"
    );
    // Symbolic sums that cancel are caught too.
    clear_state();
    assert_eq!(
      interpret("CauchyMatrix[{x, y}, {-x, 1}]").unwrap(),
      "CauchyMatrix[{x, y}, {-x, 1}]"
    );
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains("CauchyMatrix::cmvecs")),
      "got {msgs:?}"
    );
  }

  #[test]
  fn non_cauchy_matrix_reports_cmat() {
    clear_state();
    assert_eq!(
      interpret("CauchyMatrix[{{1, 2}, {3, 4}}]").unwrap(),
      "CauchyMatrix[{{1, 2}, {3, 4}}]"
    );
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains(
        "CauchyMatrix::cmat: A Cauchy matrix could not be constructed \
         from {{1, 2}, {3, 4}}."
      )),
      "got {msgs:?}"
    );
    // wolframscript only recovers generating vectors from explicit numbers, so
    // a symbolic Cauchy matrix is reported as well.
    clear_state();
    assert_eq!(
      interpret(
        "CauchyMatrix[{{1/(a + c), 1/(a + d)}, {1/(b + c), 1/(b + d)}}]"
      )
      .unwrap(),
      "CauchyMatrix[{{(a + c)^(-1), (a + d)^(-1)}, \
       {(b + c)^(-1), (b + d)^(-1)}}]"
    );
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains("CauchyMatrix::cmat")),
      "got {msgs:?}"
    );
    // A bare number is reported against the whole call.
    clear_state();
    assert_eq!(interpret("CauchyMatrix[5]").unwrap(), "CauchyMatrix[5]");
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains(
        "CauchyMatrix::cmat: A Cauchy matrix could not be constructed \
         from CauchyMatrix[5]."
      )),
      "got {msgs:?}"
    );
  }

  #[test]
  fn silently_unevaluated_forms() {
    // An empty generating vector, or a second argument that is neither a
    // vector nor an option, stays unevaluated without a message.
    clear_state();
    assert_eq!(interpret("CauchyMatrix[{}]").unwrap(), "CauchyMatrix[{}]");
    assert_eq!(
      interpret("CauchyMatrix[{}, {1}]").unwrap(),
      "CauchyMatrix[{}, {1}]"
    );
    assert_eq!(
      interpret("CauchyMatrix[{1, 2}, foo]").unwrap(),
      "CauchyMatrix[{1, 2}, foo]"
    );
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().all(|m| !m.contains("CauchyMatrix::")),
      "got {msgs:?}"
    );
  }

  #[test]
  fn option_messages() {
    clear_state();
    assert_eq!(
      interpret("CauchyMatrix[{1, 2}, {3, 4}, TargetStructure -> \"Bogus\"]")
        .unwrap(),
      "CauchyMatrix[{1, 2}, {3, 4}, TargetStructure -> Bogus]"
    );
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains(
        "CauchyMatrix::badts: Bogus is not a valid target structure."
      )),
      "got {msgs:?}"
    );
    clear_state();
    assert_eq!(
      interpret("CauchyMatrix[{1, 2}, {3, 4}, {5, 6}]").unwrap(),
      "CauchyMatrix[{1, 2}, {3, 4}, {5, 6}]"
    );
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains(
        "CauchyMatrix::nonopt: Options expected (instead of {5, 6}) beyond \
         position 2 in CauchyMatrix[{1, 2}, {3, 4}, {5, 6}]."
      )),
      "got {msgs:?}"
    );
  }
}

mod cross {
  use super::*;

  #[test]
  fn cross_basic() {
    assert_eq!(
      interpret("Cross[{1, 2, 3}, {4, 5, 6}]").unwrap(),
      "{-3, 6, -3}"
    );
  }

  #[test]
  fn cross_unit_vectors() {
    assert_eq!(
      interpret("Cross[{1, 0, 0}, {0, 1, 0}]").unwrap(),
      "{0, 0, 1}"
    );
  }

  #[test]
  fn cross_symbolic() {
    // Negated products should be parenthesized: -(c*e) not -c*e
    let result = interpret("Cross[{a, b, c}, {d, e, f}]").unwrap();
    assert!(result.contains("-(c*e)"), "Expected -(c*e) in {result}");
    assert!(result.contains("b*f"), "Expected b*f in {result}");
    assert!(result.contains("-(b*d)"), "Expected -(b*d) in {result}");
    assert!(result.contains("a*e"), "Expected a*e in {result}");
  }

  #[test]
  fn cross_unit_vectors_yz() {
    assert_eq!(
      interpret("Cross[{0, 1, 0}, {0, 0, 1}]").unwrap(),
      "{1, 0, 0}"
    );
  }

  #[test]
  fn cross_unit_vectors_zx() {
    assert_eq!(
      interpret("Cross[{0, 0, 1}, {1, 0, 0}]").unwrap(),
      "{0, 1, 0}"
    );
  }

  #[test]
  fn cross_symbolic_return() {
    // Non-3-vectors should return unevaluated
    assert_eq!(
      interpret("Cross[{1, 2}, {3, 4}]").unwrap(),
      "Cross[{1, 2}, {3, 4}]"
    );
  }

  #[test]
  fn cross_2d() {
    assert_eq!(interpret("Cross[{x, y}]").unwrap(), "{-y, x}");
  }

  #[test]
  fn cross_2d_numeric() {
    assert_eq!(interpret("Cross[{3, 4}]").unwrap(), "{-4, 3}");
  }

  #[test]
  fn cross_2d_sqrt() {
    assert_eq!(interpret("Cross[{1, Sqrt[3]}]").unwrap(), "{-Sqrt[3], 1}");
  }

  // Regression: the cross product operator (⨯, U+2A2F) should desugar to
  // Cross[a, b]. Also accepts the private-use form `\[Cross]` unescapes to
  // (U+F4A0) and the `\[Cross]` escape itself.
  #[test]
  fn cross_operator_unicode_u2a2f() {
    assert_eq!(
      interpret("{1, 2, 3} \u{2A2F} {4, 5, 6}").unwrap(),
      "{-3, 6, -3}"
    );
  }

  #[test]
  fn cross_operator_symbolic() {
    assert_eq!(
      interpret("{a, b, c} \u{2A2F} {d, e, f}").unwrap(),
      "{-(c*e) + b*f, c*d - a*f, -(b*d) + a*e}"
    );
  }

  #[test]
  fn cross_operator_named_character() {
    assert_eq!(
      interpret("{1, 2, 3} \\[Cross] {4, 5, 6}").unwrap(),
      "{-3, 6, -3}"
    );
  }

  #[test]
  fn cross_operator_pua() {
    // U+F4A0 is what `\[Cross]` is: Wolfram's private-use code point for the
    // operator, which `ToCharacterCode["\[Cross]"]` reports as 62624.
    assert_eq!(
      interpret("{1, 2, 3} \u{F4A0} {4, 5, 6}").unwrap(),
      "{-3, 6, -3}"
    );
    assert_eq!(
      interpret("ToCharacterCode[\"\\[Cross]\"]").unwrap(),
      "{62624}"
    );
    // U+F3C4 is not the operator: wolframscript reads it as a letter, so
    // between two lists it is a symbol in an implicit product.
    assert_eq!(
      interpret("Head[Unevaluated[{1, 2, 3} \u{F3C4} {4, 5, 6}]]").unwrap(),
      "Times"
    );
  }

  #[test]
  fn cross_operator_parses_to_cross_function_call() {
    // Flat/associative: a ⨯ b ⨯ c → Cross[a, b, c]
    assert_eq!(
      interpret("FullForm[Hold[a \u{2A2F} b \u{2A2F} c]]").unwrap(),
      "FullForm[Hold[Cross[a, b, c]]]"
    );
  }

  #[test]
  fn cross_operator_inside_hold() {
    assert_eq!(
      interpret("FullForm[Hold[{1, 2, 3} \u{2A2F} {4, 5, 6}]]").unwrap(),
      "FullForm[Hold[Cross[{1, 2, 3}, {4, 5, 6}]]]"
    );
  }

  // Regression: the chain only collapses when the parser built it. `Cross`
  // has no Flat attribute, so parentheses group it like any other operator
  // — `(a ⨯ b) ⨯ c` is `Cross[Cross[a, b], c]`, not the three-argument
  // `Cross[a, b, c]` (which wants vectors of length four and errors on 3D
  // ones). Demonstrations write `((b - a) ⨯ (d - c)) ⨯ (b - a)` to get a
  // vector in a plane, and it has to stay a nested cross product.
  #[test]
  fn cross_operator_respects_parentheses() {
    assert_eq!(
      interpret("FullForm[Hold[(a \u{2A2F} b) \u{2A2F} c]]").unwrap(),
      "FullForm[Hold[Cross[Cross[a, b], c]]]"
    );
    assert_eq!(
      interpret("FullForm[Hold[a \u{2A2F} (b \u{2A2F} c)]]").unwrap(),
      "FullForm[Hold[Cross[a, Cross[b, c]]]]"
    );
    // A parenthesized head still starts a fresh chain that the rest of the
    // operators extend.
    assert_eq!(
      interpret("FullForm[Hold[(a \u{2A2F} b) \u{2A2F} c \u{2A2F} d]]")
        .unwrap(),
      "FullForm[Hold[Cross[Cross[a, b], c, d]]]"
    );
  }

  /// An explicit `Cross[…]` call is an operand too, not a chain to join.
  #[test]
  fn cross_operator_after_explicit_call() {
    assert_eq!(
      interpret("Cross[{1, 0, 0}, {0, 1, 0}] \u{2A2F} {1, 0, 0}").unwrap(),
      "{0, 1, 0}"
    );
    assert_eq!(
      interpret("(({1, 0, 0} \u{2A2F} {0, 1, 0})) \u{2A2F} {1, 0, 0}").unwrap(),
      "{0, 1, 0}"
    );
  }
}

// The legacy `VectorAnalysis` package functions — DotProduct, CrossProduct,
// ScalarTripleProduct, Coordinates, SetCoordinates, CoordinatesToCartesian,
// CoordinatesFromCartesian — are deliberately left unevaluated to match
// wolframscript's `-code` mode behavior, which does not load that legacy
// package.
mod vector_analysis_unevaluated {
  use super::*;

  #[test]
  fn dot_product_stays_unevaluated() {
    assert_eq!(
      interpret("DotProduct[{1, 2, 3}, {4, 5, 6}]").unwrap(),
      "DotProduct[{1, 2, 3}, {4, 5, 6}]"
    );
  }

  #[test]
  fn cross_product_stays_unevaluated() {
    assert_eq!(
      interpret("CrossProduct[{1, 0, 0}, {0, 1, 0}]").unwrap(),
      "CrossProduct[{1, 0, 0}, {0, 1, 0}]"
    );
  }

  #[test]
  fn scalar_triple_product_stays_unevaluated() {
    assert_eq!(
      interpret("ScalarTripleProduct[{-2, 3, 1}, {0, 4, 0}, {-1, 3, 3}]")
        .unwrap(),
      "ScalarTripleProduct[{-2, 3, 1}, {0, 4, 0}, {-1, 3, 3}]"
    );
  }

  #[test]
  fn coordinates_stays_unevaluated() {
    assert_eq!(interpret("Coordinates[]").unwrap(), "Coordinates[]");
  }

  #[test]
  fn set_coordinates_stays_unevaluated() {
    assert_eq!(
      interpret("SetCoordinates[Spherical]").unwrap(),
      "SetCoordinates[Spherical]"
    );
  }

  #[test]
  fn coordinates_to_cartesian_stays_unevaluated() {
    assert_eq!(
      interpret("CoordinatesToCartesian[{2, Pi, 3}, Spherical]").unwrap(),
      "CoordinatesToCartesian[{2, Pi, 3}, Spherical]"
    );
  }

  #[test]
  fn coordinates_from_cartesian_stays_unevaluated() {
    assert_eq!(
      interpret("CoordinatesFromCartesian[{0, 0, -2}, Spherical]").unwrap(),
      "CoordinatesFromCartesian[{0, 0, -2}, Spherical]"
    );
  }
}

mod projection {
  use super::*;

  #[test]
  fn projection_basic() {
    assert_eq!(
      interpret("Projection[{5, 6, 7}, {1, 0, 0}]").unwrap(),
      "{5, 0, 0}"
    );
  }

  #[test]
  fn projection_2d() {
    assert_eq!(
      interpret("Projection[{2, 3}, {1, 2}]").unwrap(),
      "{8/5, 16/5}"
    );
  }

  // Projection uses the conjugate inner product, so for complex vectors
  // the formula is `(Conjugate[v].u / Conjugate[v].v) * v`. Regression
  // for mathics doctest `Projection[{3 + I, 2, 2 - I}, {2, 4, 5 I}]`.
  #[test]
  fn projection_complex_vectors() {
    assert_eq!(
      interpret("Projection[{3 + I, 2, 2 - I}, {2, 4, 5 I}]").unwrap(),
      "{2/5 - (16*I)/45, 4/5 - (32*I)/45, 8/9 + I}"
    );
  }

  #[test]
  fn projection_onto_complex_vector() {
    assert_eq!(
      interpret("Projection[{1, 2}, {1 + I, 2}]").unwrap(),
      "{1 + (2*I)/3, 5/3 - I/3}"
    );
  }

  // Projection[u, v, f] uses a custom inner product f: (v f[v, u]) / f[v, v].
  #[test]
  fn projection_custom_inner_product() {
    // With Dot (no conjugation) it is the plain orthogonal projection.
    assert_eq!(
      interpret("Projection[{1, 2}, {1, 0}, Dot]").unwrap(),
      "{1, 0}"
    );
    assert_eq!(
      interpret("Projection[{1, 1, 1}, {1, 0, 0}, Dot]").unwrap(),
      "{1, 0, 0}"
    );
    // A pure function as the inner product.
    assert_eq!(
      interpret("Projection[{a, b}, {1, 1}, (#1.#2) &]").unwrap(),
      "{(a + b)/2, (a + b)/2}"
    );
    // Dot does not conjugate, unlike the default 2-argument form.
    assert_eq!(
      interpret("Projection[{I, 0}, {1, 1}, Dot]").unwrap(),
      "{I/2, I/2}"
    );
  }

  // Fully symbolic 3-argument form: (v f[v, u]) / f[v, v], with v first in f.
  #[test]
  fn projection_symbolic_inner_product() {
    assert_eq!(
      interpret("Projection[u, v, f]").unwrap(),
      "(v*f[v, u])/f[v, v]"
    );
    assert_eq!(
      interpret("Projection[{a, b}, {c, d}, g]").unwrap(),
      "{(c*g[{c, d}, {a, b}])/g[{c, d}, {c, d}], \
       (d*g[{c, d}, {a, b}])/g[{c, d}, {c, d}]}"
    );
  }
}

mod eigenvalues {
  use super::*;
  use crate::interpreter_tests::case_helpers::assert_case;

  // A real symmetric arbitrary-precision matrix has an eigensystem of its
  // precision, with the order and signs of the machine eigensystem.
  #[test]
  fn arbitrary_precision_symmetric_eigensystem() {
    assert_eq!(
      interpret("Eigenvalues[{{-1.`20, -6.`20}, {-6.`20, -1.`20}}]").unwrap(),
      "{-7.`20., 5.`20.}"
    );
    assert_eq!(
      interpret(
        "m = N[{{2, 1, 0}, {1, 3, 1}, {0, 1, 4}}, 30]; {vals, vecs} = Eigensystem[m]; \
         {Union[Precision /@ Flatten[{vals, vecs}]], \
          Max[Abs[vals - {3 + Sqrt[3], 3, 3 - Sqrt[3]}]] < 10^-29, \
          Max[Abs[Flatten[m . Transpose[vecs] - Transpose[vecs] . DiagonalMatrix[vals]]]] < 10^-28, \
          Sign[vecs] == Sign[Chop[Eigenvectors[N[m]]]]}"
      )
      .unwrap(),
      "{{30.}, True, True, True}"
    );
  }

  #[test]
  fn arbitrary_precision_degenerate_eigenspace() {
    // A repeated eigenvalue keeps the machine basis of its eigenspace, made
    // orthonormal at the precision of the matrix.
    assert_eq!(
      interpret(
        "m = {{-1.`20, -3, -3}, {-3, -1.`20, -3}, {-3, -3, -1.`20}}; \
         {vals, vecs} = Eigensystem[m]; \
         {vals, Max[Abs[Flatten[vecs . Transpose[vecs] - IdentityMatrix[3]]]] < 10^-19, \
          Max[Abs[Flatten[vecs - Eigenvectors[N[m]]]]] < 10^-15, vecs[[2, 3]] == 0}"
      )
      .unwrap(),
      "{{-7.`20., 2.`20., 2.`20.}, True, True, True}"
    );
  }

  #[test]
  fn arbitrary_precision_1x1_eigenvector() {
    assert_eq!(
      interpret("Eigensystem[{{-7.`20}}]").unwrap(),
      "{{-7.`20.}, {{1.`20.}}}"
    );
  }

  // A real machine matrix lists a conjugate pair upper half first.
  #[test]
  fn machine_conjugate_pair_order() {
    assert_eq!(
      interpret("Eigenvalues[{{0., 1.}, {-1., 0.}}]").unwrap(),
      "{0. + 1.*I, 0. - 1.*I}"
    );
    assert_eq!(
      interpret("Eigenvalues[N[{{1, 2}, {-3, 1}}]]").unwrap(),
      "{1. + 2.449489742783178*I, 1. - 2.449489742783178*I}"
    );
    assert_eq!(
      interpret("Eigenvalues[{{a, b}, {-b, a}}]").unwrap(),
      "{a - I*b, a + I*b}"
    );
  }

  // Francis double-shift QR: a random real matrix's complex pairs converge
  // quickly, and the eigenvalues sum to the trace.
  #[test]
  fn large_random_real_matrix() {
    assert_eq!(
      interpret(
        "SeedRandom[3]; m = RandomReal[{-1, 1}, {150, 150}]; \
         e = Eigenvalues[m]; {Length[e], Abs[Total[e] - Tr[m]] < 10^-9, \
         Max[Abs[Im[e]]] > 0}"
      )
      .unwrap(),
      "{150, True, True}"
    );
  }

  /// Regression: float matrices (n ≥ 3) with complex-conjugate eigenvalues
  /// stayed unevaluated, and `Eigenvectors[…][[1]]` then failed.
  #[test]
  fn float_matrix_with_complex_pair() {
    let m = "{{0, 0.7, 2.2, 2, 0.2}, {0.4, 0, 0, 0, 0}, {0, 0.7, 0, 0, 0}, \
             {0, 0, 0.8, 0, 0}, {0, 0, 0, 0.3, 0}}";
    // All five eigenvalues come back; the sum is the trace (0) and the
    // dominant one is real and positive.
    assert_eq!(
      interpret(&format!("Length[Eigenvalues[{m}]]")).unwrap(),
      "5"
    );
    assert_eq!(
      interpret(&format!("Abs[Total[Eigenvalues[{m}]]] < 10^-12")).unwrap(),
      "True"
    );
    // Every eigenvalue is a machine complex (`1.10… + 0.*I` included), as
    // in wolframscript.
    assert_eq!(
      interpret(&format!("Count[Eigenvalues[{m}], _Complex]")).unwrap(),
      "5"
    );
    // Every eigenpair satisfies m.v == λ v.
    assert_eq!(
      interpret(&format!(
        "Max[Abs[Flatten[Table[{m} . Eigenvectors[{m}][[k]] - \
         Eigenvalues[{m}][[k]] Eigenvectors[{m}][[k]], {{k, 5}}]]]] < 10^-8"
      ))
      .unwrap(),
      "True"
    );
    // The dominant eigenvector is real.
    assert_eq!(
      interpret(&format!("Im[Eigenvectors[{m}][[1]]] == {{0, 0, 0, 0, 0}}"))
        .unwrap(),
      "True"
    );
  }

  /// Regression: exact rationals mixed with machine reals (a covariance
  /// matrix) left `Eigenvectors` and `PrincipalComponents` unevaluated.
  #[test]
  fn mixed_rational_and_real_matrix() {
    let m = "{{13/3, 5.75}, {5.75, 8.4}}";
    assert_eq!(
      interpret(&format!(
        "Max[Abs[{m} . Eigenvectors[{m}][[1]] - \
         Eigenvalues[{m}][[1]] Eigenvectors[{m}][[1]]]] < 10^-8"
      ))
      .unwrap(),
      "True"
    );
    assert_eq!(
      interpret(
        "Dimensions[PrincipalComponents[{{1, 2}, {3, 5}, {4, 4.5}, {6, 9}}]]"
      )
      .unwrap(),
      "{4, 2}"
    );
  }

  /// The search for integer eigenvalues does not try every number up to the
  /// root of the determinant.
  #[test]
  fn eigenvalues_of_large_entries() {
    assert_case(
      "Eigenvalues[{{-20000000, 0, 20000000}, {0, 120000000, 0}, {20000000, 0, -40000000}}]",
      "{120000000, 10000000*(-3 - Sqrt[5]), 10000000*(-3 + Sqrt[5])}",
    );
    assert_case(
      "Eigenvalues[DiagonalMatrix[{10^9, 10^8 + 7, -3, 5}]]",
      "{1000000000, 100000007, 5, -3}",
    );
  }

  #[test]
  fn eigenvalues_1x1() {
    assert_eq!(interpret("Eigenvalues[{{5}}]").unwrap(), "{5}");
  }

  // Complex-numeric triangular/diagonal matrices sort like wolframscript:
  // descending magnitude with ties ascending by (Re, Im). Previously the
  // triangular path returned matrix order ({I, 2} instead of {2, I}).
  #[test]
  fn eigenvalues_complex_diagonal_ordering() {
    assert_eq!(
      interpret("Eigenvalues[{{I, 0}, {0, 2}}]").unwrap(),
      "{2, I}"
    );
    assert_eq!(
      interpret("Eigenvalues[{{I, 1}, {0, 2}}]").unwrap(),
      "{2, I}"
    );
    assert_eq!(
      interpret("Eigenvalues[{{I, 0}, {0, 1}}]").unwrap(),
      "{I, 1}"
    );
    assert_eq!(
      interpret("Eigenvalues[{{2*I, 0}, {0, -2}}]").unwrap(),
      "{-2, 2*I}"
    );
    assert_eq!(
      interpret("Eigenvalues[{{I, 0, 0}, {0, 3, 0}, {0, 0, 2}}]").unwrap(),
      "{3, 2, I}"
    );
    // Symbolic diagonals keep matrix order
    assert_eq!(
      interpret("Eigenvalues[{{a, 0}, {0, b}}]").unwrap(),
      "{a, b}"
    );
  }

  // Exact rational matrices stay exact (previously the numeric 2×2 path
  // leaked floats like {0.5, 0.5}), and n ≥ 3 rational matrices work.
  #[test]
  fn eigenvalues_rational_matrices() {
    assert_eq!(
      interpret("Eigenvalues[{{1/2, 1}, {0, 1/2}}]").unwrap(),
      "{1/2, 1/2}"
    );
    assert_eq!(
      interpret("Eigenvalues[{{1, 1/2}, {1/2, 1}}]").unwrap(),
      "{3/2, 1/2}"
    );
    assert_eq!(
      interpret("Eigenvalues[{{1/2, 1, 0}, {0, 1/2, 0}, {0, 0, -2}}]").unwrap(),
      "{-2, 1/2, 1/2}"
    );
    // Radical eigenvalues keep wolframscript's quotient forms
    assert_eq!(
      interpret("Eigenvalues[{{0, 1/2}, {1/3, 0}}]").unwrap(),
      "{-(1/Sqrt[6]), 1/Sqrt[6]}"
    );
    assert_eq!(
      interpret("Eigenvalues[{{1/2, 1/3}, {1/4, 1/5}}]").unwrap(),
      "{(21 + Sqrt[381])/60, (21 - Sqrt[381])/60}"
    );
  }

  // Characteristic polynomials with repeated irreducible factors (here
  // (x² − 2)²) previously fell into a malformed Root fallback that emitted
  // Root::argt messages; they now factor via the square-free decomposition.
  #[test]
  fn eigenvalues_repeated_irrational_roots() {
    assert_eq!(
      interpret(
        "Eigenvalues[{{0, 1, 0, 0}, {0, 0, 1, 0}, {0, 0, 0, 1}, \
         {-4, 0, 4, 0}}]"
      )
      .unwrap(),
      "{-Sqrt[2], -Sqrt[2], Sqrt[2], Sqrt[2]}"
    );
  }

  // Float matrices with repeated eigenvalues: the old numeric route
  // (Faddeev–LeVerrier coefficients + companion-matrix QR) lost half the
  // significant digits at multiple roots ({1.9995…, 1.0000000000000058, …});
  // the Hessenberg + shifted-QR solver reads clean cases off exactly.
  #[test]
  fn eigenvalues_float_defective_exact() {
    assert_eq!(
      interpret("Eigenvalues[{{2., 1., 0.}, {0., 2., 0.}, {0., 0., 1.}}]")
        .unwrap(),
      "{2., 2., 1.}"
    );
    assert_eq!(
      interpret(
        "Eigenvalues[{{4., 1., 0., 0.}, {0., 4., 1., 0.}, \
         {0., 0., 4., 0.}, {0., 0., 0., 3.}}]"
      )
      .unwrap(),
      "{4., 4., 4., 3.}"
    );
  }

  // Block-diagonal float matrices deflate through the closed-form 2×2
  // step, so small-integer-valued eigenvalues stay exact.
  #[test]
  fn eigenvalues_float_block_exact() {
    assert_eq!(
      interpret("Eigenvalues[{{1., 2., 0.}, {2., 1., 0.}, {0., 0., 5.}}]")
        .unwrap(),
      "{5., 3., -1.}"
    );
  }

  #[test]
  fn eigenvalues_2x2_integer() {
    assert_eq!(
      interpret("Eigenvalues[{{2, 1}, {1, 2}}]").unwrap(),
      "{3, 1}"
    );
  }

  #[test]
  fn eigenvalues_2x2_diagonal() {
    assert_eq!(
      interpret("Eigenvalues[{{2, 0}, {0, 3}}]").unwrap(),
      "{3, 2}"
    );
  }

  // Complex (Hermitian) rotation-pattern matrices [[a, b], [-b, a]] with an
  // imaginary off-diagonal: the imaginary unit must reduce (previously the
  // results kept unevaluated `I^2`/double negatives, e.g. {2 - I^2, 2 + I^2}),
  // and the real eigenvalues are ordered like wolframscript.
  #[test]
  fn eigenvalues_2x2_complex_hermitian() {
    assert_eq!(interpret("Eigenvalues[PauliMatrix[2]]").unwrap(), "{-1, 1}");
    assert_eq!(
      interpret("Eigenvalues[{{0, I}, {-I, 0}}]").unwrap(),
      "{-1, 1}"
    );
    assert_eq!(
      interpret("Eigenvalues[{{2, I}, {-I, 2}}]").unwrap(),
      "{3, 1}"
    );
    assert_eq!(
      interpret("Eigenvalues[{{1, -I}, {I, 1}}]").unwrap(),
      "{2, 0}"
    );
    // A purely real rotation keeps its imaginary eigenvalues in a-I*b order.
    assert_eq!(
      interpret("Eigenvalues[{{0, -2}, {2, 0}}]").unwrap(),
      "{2*I, -2*I}"
    );
    // Genuinely symbolic off-diagonal is left in the closed a ± I*b form.
    assert_eq!(
      interpret("Eigenvalues[{{a, b}, {-b, a}}]").unwrap(),
      "{a - I*b, a + I*b}"
    );
  }

  // Complex Hermitian matrices with a *distinct* diagonal go through the generic
  // 2×2 path; their real eigenvalues must also be ordered like wolframscript
  // (decreasing magnitude), not left in the closed minus/plus branch order.
  #[test]
  fn eigenvalues_2x2_complex_hermitian_distinct_diagonal() {
    assert_eq!(
      interpret("Eigenvalues[{{2, 2 I}, {-2 I, 5}}]").unwrap(),
      "{6, 1}"
    );
    assert_eq!(
      interpret("Eigenvalues[{{4, I}, {-I, 1}}]").unwrap(),
      "{(5 + Sqrt[13])/2, (5 - Sqrt[13])/2}"
    );
    // Genuinely complex eigenvalues keep the closed minus/plus order.
    assert_eq!(
      interpret("Eigenvalues[{{1, 2}, {-2, 1}}]").unwrap(),
      "{1 + 2*I, 1 - 2*I}"
    );
    // Fully symbolic matrices are unchanged.
    assert_eq!(
      interpret("Eigenvalues[{{a, b}, {c, d}}]").unwrap(),
      "{(a + d - Sqrt[a^2 + 4*b*c - 2*a*d + d^2])/2, \
       (a + d + Sqrt[a^2 + 4*b*c - 2*a*d + d^2])/2}"
    );
  }

  // Symbolic triangular/diagonal matrices: the eigenvalues are the diagonal
  // entries in matrix order (not the unsimplified quadratic formula).
  #[test]
  fn eigenvalues_symbolic_diagonal() {
    assert_eq!(
      interpret("Eigenvalues[{{a, 0}, {0, b}}]").unwrap(),
      "{a, b}"
    );
    assert_eq!(
      interpret("Eigenvalues[DiagonalMatrix[{x, y, z}]]").unwrap(),
      "{x, y, z}"
    );
  }

  // A symbolic n×n matrix (n ≥ 3) whose characteristic polynomial splits
  // into linear factors: its roots, not an unevaluated Eigenvalues.
  #[test]
  fn eigenvalues_symbolic_3x3_split() {
    assert_eq!(
      interpret(
        "Eigenvalues[{{a^2, a*b, a*c}, {a*b, b^2, b*c}, {a*c, b*c, c^2}}]"
      )
      .unwrap(),
      "{0, 0, a^2 + b^2 + c^2}"
    );
    assert_eq!(
      interpret("Eigenvalues[{{a, b, b}, {b, a, b}, {b, b, a}}]").unwrap(),
      "{a - b, a - b, a + 2*b}"
    );
    assert_eq!(
      interpret(
        "Eigenvalues[{{x^2, x*y, 0, 0}, {x*y, y^2, 0, 0}, \
         {0, 0, 1, 0}, {0, 0, 0, 1}}]"
      )
      .unwrap(),
      "{1, 1, 0, x^2 + y^2}"
    );
  }

  // The eigenvalues of a symbolic matrix list the numeric ones first, by
  // decreasing magnitude, then the symbolic ones in canonical order — also
  // for a triangular matrix, whose diagonal is not kept in matrix order.
  #[test]
  fn eigenvalues_symbolic_numeric_first() {
    assert_eq!(
      interpret("Eigenvalues[{{x, 0, 0}, {0, 2, 0}, {0, 0, -3}}]").unwrap(),
      "{-3, 2, x}"
    );
    assert_eq!(
      interpret("Eigenvalues[{{x, 1, 0}, {0, 2, 0}, {0, 0, 1/2}}]").unwrap(),
      "{2, 1/2, x}"
    );
    assert_eq!(
      interpret("Eigenvalues[{{b, 0}, {0, a}}]").unwrap(),
      "{a, b}"
    );
    assert_eq!(
      interpret("Eigenvalues[{{x^2, 0, 0}, {0, x, 0}, {0, 0, -1}}]").unwrap(),
      "{-1, x, x^2}"
    );
    assert_eq!(
      interpret("Eigenvalues[{{Sqrt[2], 0, 0}, {0, x, 0}, {0, 0, 1}}]")
        .unwrap(),
      "{Sqrt[2], 1, x}"
    );
    assert_eq!(
      interpret("Eigenvalues[{{x^2, x*y, 0}, {x*y, y^2, 0}, {0, 0, -2}}]")
        .unwrap(),
      "{-2, 0, x^2 + y^2}"
    );
  }

  #[test]
  fn eigenvalues_symbolic_triangular() {
    assert_eq!(
      interpret("Eigenvalues[{{a, b}, {0, d}}]").unwrap(),
      "{a, d}"
    );
    assert_eq!(
      interpret("Eigenvalues[{{a, 0}, {c, d}}]").unwrap(),
      "{a, d}"
    );
    assert_eq!(
      interpret("Eigenvalues[{{a, b, c}, {0, d, e}, {0, 0, f}}]").unwrap(),
      "{a, d, f}"
    );
  }

  #[test]
  fn eigenvalues_2x2_zero() {
    assert_eq!(
      interpret("Eigenvalues[{{0, 0}, {0, 0}}]").unwrap(),
      "{0, 0}"
    );
  }

  #[test]
  fn eigenvalues_2x2_with_negative() {
    assert_eq!(
      interpret("Eigenvalues[{{4, -2}, {1, 1}}]").unwrap(),
      "{3, 2}"
    );
  }

  #[test]
  fn eigenvalues_2x2_irrational() {
    assert_eq!(
      interpret("Eigenvalues[{{1, 2}, {3, 4}}]").unwrap(),
      "{(5 + Sqrt[33])/2, (5 - Sqrt[33])/2}"
    );
  }

  #[test]
  fn eigenvalues_2x2_complex_pure_imaginary() {
    // Regression: the negative discriminant lost its sign and the rotation
    // matrix got real eigenvalues {-Sqrt[1], Sqrt[1]} instead of {I, -I}
    assert_eq!(
      interpret("Eigenvalues[{{0, -1}, {1, 0}}]").unwrap(),
      "{I, -I}"
    );
    assert_eq!(
      interpret("Eigenvalues[{{0, -4}, {1, 0}}]").unwrap(),
      "{2*I, -2*I}"
    );
  }

  #[test]
  fn eigenvalues_2x2_complex_with_real_part() {
    assert_eq!(
      interpret("Eigenvalues[{{1, -1}, {1, 1}}]").unwrap(),
      "{1 + I, 1 - I}"
    );
    assert_eq!(
      interpret("Eigenvalues[{{3, -2}, {4, -1}}]").unwrap(),
      "{1 + 2*I, 1 - 2*I}"
    );
  }

  #[test]
  fn eigenvalues_2x2_complex_irrational() {
    assert_eq!(
      interpret("Eigenvalues[{{1, -2}, {1, 1}}]").unwrap(),
      "{1 + I*Sqrt[2], 1 - I*Sqrt[2]}"
    );
    assert_eq!(
      interpret("Eigenvalues[{{2, -5}, {1, 2}}]").unwrap(),
      "{2 + I*Sqrt[5], 2 - I*Sqrt[5]}"
    );
  }

  #[test]
  fn eigenvalues_2x2_complex_half_integer() {
    // Odd trace keeps the quotient form
    assert_eq!(
      interpret("Eigenvalues[{{2, -1}, {3, 1}}]").unwrap(),
      "{(3 + I*Sqrt[11])/2, (3 - I*Sqrt[11])/2}"
    );
  }

  #[test]
  fn eigenvalues_3x3_diagonal() {
    assert_eq!(
      interpret("Eigenvalues[{{1, 0, 0}, {0, 2, 0}, {0, 0, 3}}]").unwrap(),
      "{3, 2, 1}"
    );
  }

  #[test]
  fn eigenvalues_3x3_with_zero() {
    // {{1, 2, 3}, {4, 5, 6}, {7, 8, 9}} has eigenvalues involving Sqrt[33]
    assert_eq!(
      interpret("Eigenvalues[{{1, 2, 3}, {4, 5, 6}, {7, 8, 9}}]").unwrap(),
      "{(3*(5 + Sqrt[33]))/2, (3*(5 - Sqrt[33]))/2, 0}"
    );
  }

  #[test]
  fn eigenvalues_2x2_symbolic() {
    // For a fully symbolic 2x2 matrix, the closed-form eigenvalues are
    // (a + d ± Sqrt[(a - d)^2 + 4*b*c]) / 2.
    assert_eq!(
      interpret("Eigenvalues[{{a, b}, {c, d}}]").unwrap(),
      "{(a + d - Sqrt[a^2 + 4*b*c - 2*a*d + d^2])/2, (a + d + Sqrt[a^2 + 4*b*c - 2*a*d + d^2])/2}"
    );
  }

  #[test]
  fn eigenvalues_tiebreak_ascending() {
    // Eigenvalues with equal magnitude (±1 here) tiebreak ascending —
    // {2, -1, 1}, not {2, 1, -1}. Matches wolframscript.
    assert_eq!(
      interpret("Eigenvalues[{{1, 1, 0}, {1, 0, 1}, {0, 1, 1}}]").unwrap(),
      "{2, -1, 1}"
    );
  }

  // Eigenvalues[m, k] takes the k largest-magnitude eigenvalues (k < 0 takes
  // the smallest |k|), like Take.
  #[test]
  fn eigenvalues_count() {
    assert_eq!(
      interpret("Eigenvalues[{{2, 0, 0}, {0, 3, 0}, {0, 0, 1}}, 2]").unwrap(),
      "{3, 2}"
    );
    assert_eq!(
      interpret("Eigenvalues[{{2, 0, 0}, {0, 3, 0}, {0, 0, 1}}, 1]").unwrap(),
      "{3}"
    );
    assert_eq!(
      interpret("Eigenvalues[{{1, 2}, {3, 4}}, 1]").unwrap(),
      "{(5 + Sqrt[33])/2}"
    );
    assert_eq!(
      interpret("Eigenvalues[{{1, 2}, {3, 4}}, -1]").unwrap(),
      "{(5 - Sqrt[33])/2}"
    );
  }

  #[test]
  fn eigenvalues_count_overflow_emits_take() {
    assert_eq!(
      interpret("Eigenvalues[{{1, 2}, {3, 4}}, 3]").unwrap(),
      "Eigenvalues[{{1, 2}, {3, 4}}, 3]"
    );
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains(
        "Eigenvalues::take: Cannot take eigenvalues 1 through 3 out of the total of 2 eigenvalues."
      )),
      "expected take message, got {msgs:?}"
    );
  }

  // The count is any Take sequence spec; integer-valued reals count too.
  #[test]
  fn eigen_count_takes_sequence_specs() {
    clear_state();
    assert_eq!(
      interpret(
        "m = {{1, 0, 0}, {0, 2, 0}, {0, 0, 3}}; {Eigenvalues[m, {2}], \
         Eigenvalues[m, {1, 2}], Eigenvectors[m, {-2}], \
         Eigensystem[m, {1, 3, 2}], Eigenvalues[m, 2.], \
         Eigenvalues[m, {-1, 1, -1}], Eigenvalues[m, {4, 3}], \
         Eigenvalues[m, 0]}"
      )
      .unwrap(),
      "{{2}, {3, 2}, {{0, 1, 0}}, {{3, 1}, {{0, 0, 1}, {1, 0, 0}}}, {3, 2}, \
       {1, 2, 3}, {}, {}}"
    );
    assert_eq!(
      interpret("Eigensystem[m, {2, 7}]").unwrap(),
      "Eigensystem[{{1, 0, 0}, {0, 2, 0}, {0, 0, 3}}, {2, 7}]"
    );
    assert!(woxi::get_captured_messages_raw().iter().any(|m| m.contains(
      "Eigensystem::take: Cannot take eigenvectors and eigenvalues 2 through \
       7 out of the total of 3 eigenvectors and eigenvalues."
    )));
    assert_eq!(
      interpret("Eigenvalues[m, x]").unwrap(),
      "Eigenvalues[{{1, 0, 0}, {0, 2, 0}, {0, 0, 3}}, x]"
    );
    assert!(woxi::get_captured_messages_raw().iter().any(|m| m.contains(
      "Eigenvalues::seqs: Sequence specification (+n, -n, {+n}, {-n}, {m, n} \
       or {m, n, s}) expected at position 2"
    )));
  }

  // A matrix whose entries are lists is not a matrix: the matrix is checked
  // before the count.
  #[test]
  fn eigen_non_scalar_entries_emit_matsq() {
    clear_state();
    for (call, head) in [
      ("Eigenvectors[{{0, {1}}, {0, 0}}]", "Eigenvectors"),
      ("Eigenvectors[{{0., {1.}}, {0., 0.}}, 2.]", "Eigenvectors"),
      ("Eigensystem[{{1, {0}}, {0, 2}}, x]", "Eigensystem"),
    ] {
      assert_eq!(interpret(call).unwrap(), call);
      assert!(
        woxi::get_captured_messages_raw()
          .iter()
          .any(|m| m.starts_with(&format!("{head}::matsq: Argument"))),
        "{call}"
      );
    }
  }

  #[test]
  fn diagonalization_identity() {
    // With T = Transpose[Eigenvectors[A]], Inverse[T] . A . T should equal
    // DiagonalMatrix[Eigenvalues[A]] — the textbook diagonalization
    // identity. Exercises Eigenvalues, Eigenvectors, Transpose, Inverse,
    // Dot, DiagonalMatrix and their ordering consistency.
    let expr = "A = {{1, 1, 0}, {1, 0, 1}, {0, 1, 1}}; \
                T = Transpose[Eigenvectors[A]]; \
                Inverse[T] . A . T == DiagonalMatrix[Eigenvalues[A]]";
    assert_eq!(interpret(expr).unwrap(), "True");
  }

  #[test]
  fn eigenvalues_float_3x3_audit_case() {
    // Audit case: Eigenvalues of a 3x3 float matrix.
    // Expected (descending magnitude):
    //   {6.606744130165772, 4.525355330602706, 0.6679005392315176}
    let result = interpret(
      "Eigenvalues[{{1.1, 2.2, 3.25}, {0.76, 4.6, 5}, {0.1, 0.1, 6.1}}]",
    )
    .unwrap();
    let stripped = result.trim_start_matches('{').trim_end_matches('}');
    let vals: Vec<f64> = stripped
      .split(", ")
      .map(|s| s.parse::<f64>().unwrap())
      .collect();
    let expected = [6.606744130165772, 4.525355330602706, 0.6679005392315176];
    assert_eq!(vals.len(), 3);
    for (v, e) in vals.iter().zip(expected.iter()) {
      assert!((v - e).abs() < 1e-9, "got {v} expected {e}");
    }
  }

  // Arbitrary-precision entries are inexact like machine reals, so the
  // matrix takes the numeric path instead of staying unevaluated.
  #[test]
  fn eigenvalues_arbitrary_precision_3x3() {
    let result = interpret(
      "Eigenvalues[{{2.6`6, -0.7`6, 0.2`6}, {-0.7`6, 0.3`6, -0.1`6}, \
       {0.2`6, -0.1`6, 0.1`6}}]",
    )
    .unwrap();
    assert!(!result.contains("Eigenvalues"), "{result}");
    // A symmetric matrix keeps the precision of its entries.
    let vals: Vec<f64> = result
      .trim_matches(|c| c == '{' || c == '}')
      .split(", ")
      .map(|s| {
        let (digits, precision) = s.split_once('`').unwrap();
        assert_eq!(precision, "6.", "{result}");
        digits.parse::<f64>().unwrap()
      })
      .collect();
    let expected =
      [2.8140592879545916, 0.13646374447733417, 0.04947696756807616];
    assert_eq!(vals.len(), 3);
    for (v, e) in vals.iter().zip(expected.iter()) {
      assert!((v - e).abs() < 1e-9, "got {v} expected {e}");
    }
  }

  // `Norm` of a matrix is its largest singular value, found from the
  // eigenvalues of `ConjugateTranspose[m] . m`.
  #[test]
  fn norm_of_arbitrary_precision_3x3_matrix() {
    let result = interpret(
      "Norm[{{0.425325`6, 0, 0.262866`6}, {0.850651`6, 0, 0}, \
       {0.688191`6, -0.425325`6, 0.262866`6}}]",
    )
    .unwrap();
    // wolframscript: 1.2311941871353818242`6. (the exact values' norm at
    // the entries' precision; its last digit is its own rounding).
    assert!(
      result.starts_with("1.231194187135381824") && result.ends_with("`6."),
      "{result}"
    );
  }

  #[test]
  fn eigenvalues_float_3x3_simple() {
    // Simpler diagonal-ish 3x3.
    let result = interpret(
      "Eigenvalues[{{2.0, 0.0, 0.0}, {0.0, 3.0, 0.0}, {0.0, 0.0, 5.0}}]",
    )
    .unwrap();
    // Sorted by descending magnitude: 5, 3, 2
    let stripped = result.trim_start_matches('{').trim_end_matches('}');
    let vals: Vec<f64> = stripped
      .split(", ")
      .map(|s| s.parse::<f64>().unwrap())
      .collect();
    assert_eq!(vals.len(), 3);
    assert!((vals[0] - 5.0).abs() < 1e-10);
    assert!((vals[1] - 3.0).abs() < 1e-10);
    assert!((vals[2] - 2.0).abs() < 1e-10);
  }

  /// Regression: the general QR iteration split the repeated eigenvalues of
  /// a symmetric machine matrix into complex pairs, so all of them came back
  /// as `x + 0.*I` (and the largest as 4.000000000000027).
  #[test]
  fn symmetric_machine_matrix_has_real_eigenvalues() {
    // The cycle graph C_12 ⊗ C_12 has eigenvalues 2 Cos[2 Pi a/12] +
    // 2 Cos[2 Pi b/12], most of them repeated. It is bipartite, so 4 and -4
    // tie in magnitude and either may come first.
    let m = "Module[{c = Table[If[Mod[i - j, 12] == 1 || Mod[j - i, 12] == 1, \
             1., 0.], {i, 12}, {j, 12}]}, KroneckerProduct[c, \
             IdentityMatrix[12]] + KroneckerProduct[IdentityMatrix[12], c]]";
    assert_eq!(
      interpret(&format!(
        "Module[{{ev = Eigenvalues[{m}]}}, {{Length[ev], Count[ev, _Real], \
         Abs[Abs[First[ev]] - 4] < 10^-13, \
         Max[Abs[Sort[ev] - Sort[N[Flatten[Table[2 Cos[2 Pi a/12] + \
         2 Cos[2 Pi b/12], {{a, 12}}, {{b, 12}}]]]]]] < 10^-12}}]"
      ))
      .unwrap(),
      "{144, 144, True, True}"
    );
  }

  #[test]
  fn symmetric_machine_matrix_ordered_by_magnitude() {
    assert_eq!(
      interpret(
        "Module[{ev = Eigenvalues[{{2., -1., 0, 0}, {-1., 2., -1., 0}, \
         {0, -1., 2., -1.}, {0, 0, -1., 2.}}]}, {Count[ev, _Real], \
         Max[Abs[ev - Table[2 - 2 Cos[k Pi/5], {k, 4, 1, -1}]]] < 10^-14}]"
      )
      .unwrap(),
      "{4, True}"
    );
  }
}

mod conjugate_transpose {
  use super::*;

  #[test]
  fn conjugate_transpose_complex() {
    assert_eq!(
      interpret("ConjugateTranspose[{{0, I}, {0, 0}}]").unwrap(),
      "{{0, 0}, {-I, 0}}"
    );
  }

  #[test]
  fn conjugate_transpose_real() {
    assert_eq!(
      interpret("ConjugateTranspose[{{1, 2}, {3, 4}}]").unwrap(),
      "{{1, 3}, {2, 4}}"
    );
  }

  #[test]
  fn transpose_postfix_named_char() {
    // \[Transpose] is a postfix operator: expr \[Transpose] → Transpose[expr]
    assert_eq!(
      interpret("{{1,2,3}, {4,5,6}} \\[Transpose]").unwrap(),
      "{{1, 4}, {2, 5}, {3, 6}}"
    );
  }

  #[test]
  fn transpose_postfix_on_identifier() {
    assert_eq!(
      interpret("m = {{1,2,3}, {4,5,6}}; m \\[Transpose]").unwrap(),
      "{{1, 4}, {2, 5}, {3, 6}}"
    );
  }

  #[test]
  fn conjugate_transpose_postfix_named_char() {
    // \[ConjugateTranspose] is the postfix form of ConjugateTranspose
    assert_eq!(
      interpret("{{0, I}, {0, 0}} \\[ConjugateTranspose]").unwrap(),
      "{{0, 0}, {-I, 0}}"
    );
  }

  #[test]
  fn conjugate_postfix_named_char() {
    // \[Conjugate] is the postfix form of Conjugate (not ConjugateTranspose)
    assert_eq!(interpret("(3 + 4 I) \\[Conjugate]").unwrap(), "3 - 4*I");
    assert_eq!(interpret("Im[Exp[I 1] \\[Conjugate]]").unwrap(), "-Sin[1]");
  }

  #[test]
  fn conjugate_postfix_private_use_codepoints() {
    // U+F3C8 is \[Conjugate], U+F3C9 is \[ConjugateTranspose]
    assert_eq!(interpret("(3 + 4 I)\u{F3C8}").unwrap(), "3 - 4*I");
    assert_eq!(
      interpret("{{0, I}, {0, 0}}\u{F3C9}").unwrap(),
      "{{0, 0}, {-I, 0}}"
    );
  }
}

mod box_matrix {
  use super::*;

  #[test]
  fn box_matrix_1() {
    assert_eq!(
      interpret("BoxMatrix[1]").unwrap(),
      "{{1, 1, 1}, {1, 1, 1}, {1, 1, 1}}"
    );
  }

  #[test]
  fn box_matrix_0() {
    assert_eq!(interpret("BoxMatrix[0]").unwrap(), "{{1}}");
  }
}

mod row_reduce {
  use super::*;

  #[test]
  fn row_reduce_2x3() {
    assert_eq!(
      interpret("RowReduce[{{1, 2, 3}, {4, 5, 6}, {7, 8, 9}}]").unwrap(),
      "{{1, 0, -1}, {0, 1, 2}, {0, 0, 0}}"
    );
  }

  #[test]
  fn row_reduce_symbolic() {
    assert_eq!(
      interpret("RowReduce[{{1, 0, a}, {1, 1, b}}]").unwrap(),
      "{{1, 0, a}, {0, 1, -a + b}}"
    );
  }

  #[test]
  fn row_reduce_identity() {
    assert_eq!(
      interpret("RowReduce[{{1, 0}, {0, 1}}]").unwrap(),
      "{{1, 0}, {0, 1}}"
    );
  }
}

// RankDecomposition[m] = {C, F} with C the pivot columns of m and F the
// nonzero rows of RowReduce[m], so that C.F == m. Verified vs wolframscript.
mod rank_decomposition {
  use super::*;

  #[test]
  fn rank_one() {
    assert_eq!(
      interpret("RankDecomposition[{{1, 2}, {2, 4}}]").unwrap(),
      "{{{1}, {2}}, {{1, 2}}}"
    );
  }

  #[test]
  fn rank_two_wide() {
    assert_eq!(
      interpret("RankDecomposition[{{1, 2, 3}, {4, 5, 6}}]").unwrap(),
      "{{{1, 2}, {4, 5}}, {{1, 0, -1}, {0, 1, 2}}}"
    );
  }

  #[test]
  fn rank_deficient_square() {
    assert_eq!(
      interpret("RankDecomposition[{{1, 2, 3}, {4, 5, 6}, {7, 8, 9}}]")
        .unwrap(),
      "{{{1, 2}, {4, 5}, {7, 8}}, {{1, 0, -1}, {0, 1, 2}}}"
    );
  }

  #[test]
  fn full_rank_returns_identity_factor() {
    assert_eq!(
      interpret("RankDecomposition[{{1, 2}, {3, 4}}]").unwrap(),
      "{{{1, 2}, {3, 4}}, {{1, 0}, {0, 1}}}"
    );
  }

  // Reconstruction: C.F recovers the original matrix.
  #[test]
  fn reconstructs_original() {
    assert_eq!(
      interpret("RankDecomposition[{{1, 2, 3}, {4, 5, 6}}] /. {c_, f_} :> c.f")
        .unwrap(),
      "{{1, 2, 3}, {4, 5, 6}}"
    );
  }

  // A rank-0 (all-zero) matrix has no decomposition; a non-matrix argument is
  // a usage error. Both stay unevaluated.
  #[test]
  fn unevaluated_forms() {
    assert_eq!(
      interpret("RankDecomposition[{{0, 0}, {0, 0}}]").unwrap(),
      "RankDecomposition[{{0, 0}, {0, 0}}]"
    );
    assert_eq!(
      interpret("RankDecomposition[{1, 2, 3}]").unwrap(),
      "RankDecomposition[{1, 2, 3}]"
    );
  }
}

mod matrix_rank {
  use super::*;

  #[test]
  fn rank_3x3_deficient() {
    assert_eq!(
      interpret("MatrixRank[{{1, 2, 3}, {4, 5, 6}, {7, 8, 9}}]").unwrap(),
      "2"
    );
  }

  #[test]
  fn rank_3x3_full() {
    assert_eq!(
      interpret("MatrixRank[{{1, 1, 0}, {1, 0, 1}, {0, 1, 1}}]").unwrap(),
      "3"
    );
  }

  #[test]
  fn rank_symbolic() {
    assert_eq!(interpret("MatrixRank[{{a, b}, {3 a, 3 b}}]").unwrap(), "1");
  }
}

mod null_space {
  use super::*;

  #[test]
  fn integer_matrices_have_primitive_integer_bases() {
    for (code, expected) in [
      ("NullSpace[{{-4,2},{0,0}}]", "{{1, 2}}"),
      ("NullSpace[{{2,3}}]", "{{-3, 2}}"),
      ("NullSpace[{{-2,3,5}}]", "{{5, 0, 2}, {3, 2, 0}}"),
      (
        "NullSpace[{{10^40,3}}]",
        "{{-3, 10000000000000000000000000000000000000000}}",
      ),
      ("NullSpace[{{1/2,1/3}}]", "{{-2/3, 1}}"),
      ("NullSpace[{{2,3,0},{0,0,1/2}}]", "{{-3/2, 1, 0}}"),
    ] {
      assert_eq!(interpret(code).unwrap(), expected, "{code}");
    }
  }

  #[test]
  fn invalid_matrices_remain_unevaluated() {
    for code in [
      "NullSpace[{}]",
      "NullSpace[{{1, 2}, {3}}]",
      "NullSpace[{1, 2}]",
    ] {
      assert_eq!(interpret(code).unwrap(), code);
      assert!(
        woxi::get_captured_messages_raw()
          .iter()
          .any(|m| m.starts_with("NullSpace::matrix:"))
      );
    }
    assert_eq!(interpret("NullSpace[m]").unwrap(), "NullSpace[m]");
    assert_eq!(woxi::get_captured_messages_raw(), Vec::<String>::new());
    assert_eq!(interpret("NullSpace[{{}}]").unwrap(), "{}");
  }

  #[test]
  fn null_space_3x3() {
    assert_eq!(
      interpret("NullSpace[{{1, 2, 3}, {4, 5, 6}, {7, 8, 9}}]").unwrap(),
      "{{1, -2, 1}}"
    );
  }

  #[test]
  fn null_space_full_rank() {
    assert_eq!(interpret("NullSpace[{{1, 0}, {0, 1}}]").unwrap(), "{}");
  }

  // Multiple basis vectors are emitted in order of decreasing free-variable
  // index, matching Wolfram.
  #[test]
  fn null_space_multiple_vectors_ordering() {
    assert_eq!(
      interpret("NullSpace[{{1, 1, 1}}]").unwrap(),
      "{{-1, 0, 1}, {-1, 1, 0}}"
    );
    assert_eq!(
      interpret("NullSpace[{{1, 2, 3, 4}}]").unwrap(),
      "{{-4, 0, 0, 1}, {-3, 0, 1, 0}, {-2, 1, 0, 0}}"
    );
    assert_eq!(
      interpret("NullSpace[{{1, 1, 0, 0}, {0, 0, 1, 1}}]").unwrap(),
      "{{0, 0, -1, 1}, {-1, 1, 0, 0}}"
    );
  }
}

mod fit {
  use super::*;

  // A basis in other symbols than the variable has no numeric design
  // matrix: Fit::fitm and the call unevaluated (was a hard error).
  #[test]
  fn non_numeric_basis_emits_fitm() {
    for code in [
      "Fit[{1, 2, 3}, x, y]",
      "Fit[{{1, 2}, {2, 3}}, {1, x, z}, x]",
    ] {
      let result = interpret_with_stdout(code).unwrap();
      assert_eq!(result.result, code);
      assert_eq!(
        result.warnings,
        vec![
          "Fit::fitm: Unable to solve for the fit parameters; the design matrix is nonrectangular, non-numerical or could not be inverted."
        ]
      );
    }
  }

  #[test]
  fn linear_fit_implicit_x() {
    assert_eq!(
      interpret("Fit[{1, 2, 3, 4, 5}, {1, x}, x]").unwrap(),
      "0. + 1.*x"
    );
  }

  #[test]
  fn linear_fit_explicit_xy_pairs() {
    assert_eq!(
      interpret("Fit[{{0, 1}, {1, 0}, {3, 2}, {5, 4}}, {1, x}, x]").unwrap(),
      "0.18644067796610186 + 0.6949152542372881*x"
    );
  }

  #[test]
  fn exact_linear_fit() {
    assert_eq!(
      interpret("Fit[{{1, 3}, {2, 5}, {3, 7}, {4, 9}}, {1, x}, x]").unwrap(),
      "1. + 2.*x"
    );
  }

  #[test]
  fn quadratic_fit() {
    assert_eq!(
      interpret("Fit[{1.2, 2.5, 3.7, 4.1, 5.8}, {1, x, x^2}, x]").unwrap(),
      "0.2199999999999992 + 1.0800000000000003*x - 4.450793765416313*^-17*x^2"
    );
  }

  #[test]
  fn sin_basis() {
    assert_eq!(
      interpret("Fit[{1, 2, 3}, {1, Sin[x]}, x]").unwrap(),
      "3.220973081736608 - 1.9361180115491952*Sin[x]"
    );
  }

  #[test]
  fn log_factorial_fit() {
    assert_eq!(
      interpret("Fit[N[Log[Table[Factorial[n], {n, 1, 20}]]], {1, x, x^2}, x]")
        .unwrap(),
      "-2.0296326640742994 + 1.1790183565363432*x + 0.053116572938742876*x^2"
    );
  }

  #[test]
  fn single_basis_function() {
    assert_eq!(interpret("Fit[{2, 4, 6}, {x}, x]").unwrap(), "2.*x");
  }

  // The fitted combination evaluates like any sum: its terms come in
  // canonical order whatever the order of the basis functions.
  #[test]
  fn fit_result_is_in_canonical_order() {
    assert_eq!(
      interpret("Fit[{1, 4, 9.5}, {x^2, x, 1}, x]").unwrap(),
      "0.49999999999999567 - 0.749999999999997*x + 1.2499999999999998*x^2"
    );
  }

  // A basis function with a numeric factor absorbs the coefficient instead
  // of leaving a product of two numbers.
  #[test]
  fn fit_coefficient_combines_with_numeric_factor_of_basis() {
    assert_eq!(
      interpret("Fit[{{1, 2.}, {2, 3.5}, {3, 7.}}, {LaguerreL[2, z]}, z]")
        .unwrap(),
      "-2.666666666666666*(2 - 4*z + z^2)"
    );
    // Repeated basis functions collect into one term.
    assert_eq!(
      interpret("Fit[{1, 2, 3}, {x, x}, x]").unwrap(),
      "0.9999999999999998*x"
    );
  }

  #[test]
  fn two_data_points_linear() {
    assert_eq!(interpret("Fit[{1, 2}, {1, x}, x]").unwrap(), "0. + 1.*x");
  }

  // A design matrix without full column rank has no unique least-squares
  // solution, so Fit returns the minimum-norm one. These used to abort the whole
  // evaluation with "Fit: design matrix is rank-deficient".
  #[test]
  fn rank_deficient_design_gives_the_minimum_norm_fit() {
    // Fewer data points than basis functions: of the infinitely many lines
    // through (1, 1), the one with the shortest coefficient vector.
    assert_eq!(
      interpret("Fit[{{1, 1}}, {1, x}, x]").unwrap(),
      "0.5 + 0.5*x"
    );
    // Repeated abscissae: the fit passes through the mean at x = 1, and the
    // coefficients split evenly.
    assert_eq!(
      interpret("Fit[{{1, 1}, {1, 2}}, {1, x}, x]").unwrap(),
      "0.75 + 0.75*x"
    );
    // wolframscript carries rounding residue here too (1. + 1.0000000000000004 x).
    assert_eq!(
      interpret(
        "Round[CoefficientList[Fit[{{1, 1}, {1, 2}, {1, 3}}, {1, x}, x], x], 10^-12]"
      )
      .unwrap(),
      "{1, 1}"
    );
    // At x = 2 the columns {1, 1, 1} and {2, 2, 2} are scaled to unit length
    // before the shortest solution is taken: 1 + x/2, not 2/5 + 4/5 x.
    assert_eq!(
      interpret(
        "Round[CoefficientList[Fit[{{2, 1}, {2, 2}, {2, 3}}, {1, x}, x], x], 10^-12]"
      )
      .unwrap(),
      "{1, 1/2}"
    );
    // A single basis function and a single point stays exact.
    assert_eq!(interpret("Fit[{{1, 1}}, {x}, x]").unwrap(), "1.*x");
  }

  // The minimum-norm solution still interpolates the data exactly when the
  // system is consistent, so the residuals are zero to rounding.
  #[test]
  fn rank_deficient_fit_still_interpolates() {
    // Three points, four basis functions: an exact interpolant.
    let fit = interpret(
      "f = Fit[{{1, 1}, {2, 2}, {3, 3}}, {1, x, x^2, x^3}, x]; \
       Max[Abs[Table[(f /. x -> t) - t, {t, {1, 2, 3}}]]] < 10^-10",
    )
    .unwrap();
    assert_eq!(fit, "True");
    // Two points, three basis functions.
    let fit = interpret(
      "g = Fit[{{1, 1}, {2, 2}}, {1, x, x^2}, x]; \
       Max[Abs[Table[(g /. x -> t) - t, {t, {1, 2}}]]] < 10^-10",
    )
    .unwrap();
    assert_eq!(fit, "True");
  }

  // The minimum norm is taken after scaling every basis column to unit
  // length, as wolframscript does: the answer does not depend on the units
  // of the abscissae, and a large-x polynomial basis stays well conditioned.
  #[test]
  fn rank_deficient_fit_scales_the_basis_columns() {
    assert_eq!(
      interpret(
        "Round[10^10 CoefficientList[Fit[{{1, 1}, {2, 3}}, {1, x, x^2}, x], x]]"
      )
      .unwrap(),
      "{-285714286, 5428571429, 4857142857}"
    );
    assert_eq!(
      interpret(
        "Round[10^10 CoefficientList[Fit[{{10, 1}, {20, 3}}, {1, x, x^2}, x], x] {1, 10, 100}]"
      )
      .unwrap(),
      "{-285714286, 5428571429, 4857142857}"
    );
    assert_eq!(
      interpret(
        "Round[10^10 CoefficientList[Fit[{{1, 1}, {2, 2}, {3, 3}}, {1, x, x^2, x^3}, x], x]]"
      )
      .unwrap(),
      "{1508817766, 7233834095, 1508817766, -251469628}"
    );
    // Nine points, ten basis functions up to x^8 over x in [298, 1000]: the
    // fit still passes through the data.
    assert_eq!(
      interpret(
        "xs = Join[{298.15}, Range[300, 1000, 100]]; \
         ys = 10^3 {-272.667, -273.110, -297.819, -323.827, -351.028, -379.343, -408.711, -439.077, -470.388}; \
         f = Fit[Transpose[{xs, ys}], {1, x, x^2, x^3, x^4, x^5, x^6, x^7, x^8, x Log[x]}, x]; \
         {Round[First[f]], Max[Abs[(f /. x -> #) & /@ xs - ys]] < 10^-6}"
      )
      .unwrap(),
      "{-268947, True}"
    );
  }

  // `StepMonitor :> expr` fires once per accepted step, with the parameters
  // bound to the new point, for every iterative `Method`; a monitor that
  // names them only indirectly (`Sow[vars]`) sees the values too.
  #[test]
  fn find_fit_step_monitor_fires_for_every_method() {
    for method in [
      "Automatic",
      "LevenbergMarquardt",
      "Newton",
      "QuasiNewton",
      "ConjugateGradient",
      "Gradient",
    ] {
      let result = interpret(&format!(
        "vars = {{p, q}}; data = Table[{{t, 5 Exp[-3/10 t]}}, {{t, 0, 10}}]; \
         {{fit, {{steps}}}} = Quiet[Reap[FindFit[data, p Exp[-q t], \
           Transpose[{{vars, {{4, 1/5}}}}], t, Method -> \"{method}\", \
           MaxIterations -> 500, StepMonitor :> Sow[vars]]]]; \
         {{Length[steps] > 1, MatrixQ[steps, NumberQ], \
           Round[10^2 ({{p, q}} /. fit)], Round[10^2 Last[steps]]}}"
      ))
      .unwrap();
      assert_eq!(result, "{True, True, {500, 30}, {500, 30}}", "{method}");
    }
  }

  // Newton's method uses the exact Hessian of the sum of squares and so
  // converges in far fewer steps than steepest descent.
  #[test]
  fn find_fit_newton_needs_fewer_steps_than_gradient() {
    let steps = |method: &str| -> i64 {
      interpret(&format!(
        "data = Table[{{t, 500/(1 + 49 Exp[-3/5 t])}}, {{t, 0, 15}}]; \
         Length[Quiet[Reap[FindFit[data, k/(1 + (k/10 - 1) Exp[-s k t]), \
           {{{{k, 400}}, {{s, 1/1000}}}}, t, Method -> \"{method}\", \
           StepMonitor :> Sow[k]]]][[2, 1]]]"
      ))
      .unwrap()
      .parse()
      .unwrap()
    };
    let (newton, gradient) = (steps("Newton"), steps("Gradient"));
    assert!(newton < 20, "Newton took {newton} steps");
    assert!(3 * newton < gradient, "{newton} vs {gradient} steps");
  }

  // Running out of `MaxIterations` reports FindFit::cvmit and returns the
  // point reached.
  #[test]
  fn find_fit_max_iterations_reports_cvmit() {
    let r = interpret_with_stdout(
      "Length[Reap[FindFit[Table[{t, 500/(1 + 49 Exp[-3/5 t])}, {t, 0, 15}], \
         k/(1 + (k/10 - 1) Exp[-s k t]), {{k, 400}, {s, 1/1000}}, t, \
         Method -> \"Gradient\", MaxIterations -> 3, \
         StepMonitor :> Sow[s]]][[2, 1]]]",
    )
    .unwrap();
    assert_eq!(r.result, "3");
    assert_eq!(
      r.warnings,
      vec![
        "FindFit::cvmit: Failed to converge to the requested accuracy or \
         precision within 3 iterations."
          .to_string()
      ]
    );
  }

  // FindFit of a model linear in its parameters is that linear least-squares
  // problem, whatever the starting values.
  #[test]
  fn find_fit_linear_model_ignores_starting_values() {
    assert_eq!(
      interpret(
        "Round[10^10 ({a, b, c} /. FindFit[{{1, 1}, {2, 3}}, a + b x + c x^2, {{a, 5}, {b, 7}, {c, 1}}, x])]"
      )
      .unwrap(),
      "{-285714286, 5428571429, 4857142857}"
    );
  }

  // LinearModelFit shares the same solver, so it no longer aborts either.
  #[test]
  fn linear_model_fit_rank_deficient() {
    let result = interpret("Normal[LinearModelFit[{{1, 1}}, x, x]]").unwrap();
    assert!(
      result.contains("0.5"),
      "expected the minimum-norm fit, got: {result}"
    );
  }

  // Full-rank fits are untouched by the fallback.
  #[test]
  fn full_rank_fits_unchanged() {
    assert_eq!(
      interpret("Fit[{{1, 1}, {2, 2}, {3, 3}}, {1, x}, x]").unwrap(),
      "0. + 1.*x"
    );
    assert_eq!(
      interpret("Fit[{{0, 1}, {1, 3}, {2, 5}}, {1, x}, x]").unwrap(),
      "1. + 2.*x"
    );
    assert_eq!(
      interpret("Fit[{{1, 1}, {2, 4}, {3, 9}}, {1, x, x^2}, x]").unwrap(),
      "0. + 1.*x^2"
    );
  }

  #[test]
  fn symbolic_responses_give_linear_combinations() {
    // As in wolframscript: each estimate is s_j (P_j1 y_1 + …) with s_j one
    // over the length of the design matrix's column j.
    assert_eq!(
      interpret(
        "f = Fit[{{1, a}, {2, b}, {3, c}}, {1, x}, x]; \
         {Round[Coefficient[f, x, 0] /. {a -> 1, b -> 2, c -> 4}, 10^-12], \
          Round[Coefficient[f, x] /. {a -> 1, b -> 2, c -> 4}, 10^-12], \
          Head[f[[1]]], f[[1, 1]]}"
      )
      .unwrap(),
      "{-666666666667/1000000000000, 3/2, Times, 0.5773502691896258}"
    );
    // Uncertain values stay inert inside the combination.
    assert_eq!(
      interpret(
        "InputForm[Fit[{{1, PlusMinus[2, 0.1]}, {2, 3}}, {1, x}, x]] // \
         ToString // StringContainsQ[\"*(2 ± 0.1)\"]"
      )
      .unwrap(),
      "True"
    );
  }

  #[test]
  fn variables_need_not_be_symbols() {
    assert_eq!(
      interpret("Head[Fit[{{1, 2}, {2, 3.}, {3, 5}}, {1, #}, #]]").unwrap(),
      "Plus"
    );
    assert_eq!(
      interpret(
        "Fit[{{1, 2}, {2, 3.}, {3, 5}}, {1, Subscript[x, 1]}, Subscript[x, 1]] \
         /. Subscript[x, 1] -> 2 // Round[#, 10^-9] &"
      )
      .unwrap(),
      "3333333333/1000000000"
    );
  }
}

mod linear_solve {
  use super::*;

  #[test]
  fn solve_2x2() {
    // LinearSolve[{{1, 2}, {3, 4}}, {5, 6}] = {-4, 9/2}
    assert_eq!(
      interpret("LinearSolve[{{1, 2}, {3, 4}}, {5, 6}]").unwrap(),
      "{-4, 9/2}"
    );
  }

  // Over-determined machine-number systems are consistent up to rounding noise.
  #[test]
  fn linear_solve_rectangular_machine_tolerance() {
    assert_eq!(
      interpret("LinearSolve[{{1., 2}, {3, 4}, {5, 6}}, {3, 7, 11}]").unwrap(),
      "{1., 1.}"
    );
    assert_eq!(
      interpret(
        "m = {{0.1, 0.2}, {0.3, 0.4}, {0.7, 0.9}}; x = {0.3, 0.7}; \
         Max[Abs[m . LinearSolve[m, m . x] - m . x]] < 10^-12"
      )
      .unwrap(),
      "True"
    );
    assert_eq!(
      interpret("LinearSolve[{{1., 1, 0}, {2, 2, 0}}, {1, 2}]").unwrap(),
      "{0.5, 0.5, 0.}"
    );
    // A singular machine system has many solutions: the shortest one.
    assert_eq!(
      interpret("LinearSolve[{{1., 2}, {2, 4}}, {1, 2}]").unwrap(),
      "{0.2, 0.4}"
    );
  }

  // A large machine sparse system is solved without densifying it: the
  // equations are matched to the unknowns, renumbered by reverse
  // Cuthill-McKee and factored as a banded matrix (a 5000-unknown Stokes
  // system took 5 GB). The rows are given in scrambled order.
  #[test]
  fn linear_solve_large_sparse_machine_system() {
    assert_eq!(
      interpret(
        "n = 60; idx[i_, j_] := (i - 1) n + j; \
         rules = Flatten[Table[{{idx[i, j], idx[i, j]} -> 4.1, \
           If[i > 1, {idx[i, j], idx[i - 1, j]} -> -1., Nothing], \
           If[i < n, {idx[i, j], idx[i + 1, j]} -> -1.2, Nothing], \
           If[j > 1, {idx[i, j], idx[i, j - 1]} -> -0.9, Nothing], \
           If[j < n, {idx[i, j], idx[i, j + 1]} -> -1., Nothing]}, {i, n}, {j, n}]]; \
         perm = Mod[37 Range[n^2], n^2] + 1; \
         rules = rules /. ({r_, c_} -> v_) :> ({perm[[r]], c} -> v); \
         A = SparseArray[rules, {n^2, n^2}]; b = N[Table[Sin[k], {k, n^2}]][[perm]]; \
         x = LinearSolve[A, b]; {Length[x], Max[Abs[A . x - b]] < 10^-12}"
      )
      .unwrap(),
      "{3600, True}"
    );
  }

  // Machine-number systems (real or complex) take the numeric LU path.
  #[test]
  fn linear_solve_machine_real_and_complex() {
    assert_eq!(
      interpret("LinearSolve[{{2., 1}, {1, 3}}, {1, 2}]").unwrap(),
      "{0.2, 0.6}"
    );
    assert_eq!(
      interpret(
        "Chop[LinearSolve[{{2. + I, 1}, {1, 3}}, {1, 2}] - \
         {0.1470588235294118 - 0.08823529411764706 I, \
         0.6176470588235293 + 0.029411764705882342 I}]"
      )
      .unwrap(),
      "{0, 0}"
    );
    // A tridiagonal complex system, solved and checked by substitution.
    assert_eq!(
      interpret(
        "m = SparseArray[{Band[{1, 2}] -> Table[0.5 + 0.1 I, {5}], \
         Band[{1, 1}] -> Table[2. + I, {6}], \
         Band[{2, 1}] -> Table[0.5 + 0.1 I, {5}]}]; \
         x = LinearSolve[m, Table[1. + I, {6}]]; \
         Chop[Normal[m] . x - Table[1. + I, {6}]]"
      )
      .unwrap(),
      "{0, 0, 0, 0, 0, 0}"
    );
  }

  // Operator form: LinearSolve[m][b] == LinearSolve[m, b], and it can be
  // mapped over several right-hand sides.
  #[test]
  fn solve_operator_form() {
    assert_eq!(
      interpret("LinearSolve[{{1, 2}, {3, 4}}][{5, 6}]").unwrap(),
      "{-4, 9/2}"
    );
    assert_eq!(
      interpret("Map[LinearSolve[{{1, 2}, {3, 4}}], {{5, 6}, {1, 0}}]")
        .unwrap(),
      "{{-4, 9/2}, {-2, 3/2}}"
    );
  }

  // Regression: `LinearSolve[m, opts]` (a `Method` option rather than a
  // right-hand side) is also a `LinearSolveFunction` — applying it must
  // reach `LinearSolve[m, b, opts]`, not stay curried. Found while checking
  // whether Woxi Studio can open a randomly sampled Wolfram Demonstration
  // notebook: its Manipulate factored a repeated solve as `Aoperator =
  // LinearSolve[m, Method -> "Cholesky"]`, then called `Aoperator[b1]` and
  // `Aoperator[b2]` for two different right-hand sides. Woxi always solves
  // by Gaussian elimination regardless of `Method`, so once the method
  // accepts the matrix the option is simply carried through and dropped.
  #[test]
  fn solve_operator_form_with_options() {
    assert_eq!(
      interpret(
        "op = LinearSolve[{{2, 1}, {1, 3}}, Method -> \"Cholesky\"]; \
         {op[{5, 6}], op[{1, 0}]}"
      )
      .unwrap(),
      "{{9/5, 7/5}, {3/5, -1/5}}"
    );
  }

  // A machine matrix is checked by one Cholesky factorization rather than
  // a determinant per leading minor (a 512 x 512 tridiagonal system took
  // 2.4 s to set up and 9.5 s per solve in Demonstration
  // EstimatorsOfANoisyCenteredOrnsteinUhlenbeckProcess…).
  #[test]
  fn solve_cholesky_machine_matrix() {
    assert_eq!(
      interpret(
        "Chop[LinearSolve[{{2., 1.}, {1., 2.}}, Method -> \"Cholesky\"][{1., 2.}]]"
      )
      .unwrap(),
      "{0, 1.}"
    );
    assert_eq!(
      interpret(
        "m = SparseArray[{{i_, i_} -> 4., {i_, j_} /; Abs[i - j] == 1 -> -1.}, \
         {100, 100}]; \
         Round[10^6 LinearSolve[m, Method -> \"Cholesky\"][N[Range[100]]][[{1, 50, 100}]]]"
      )
      .unwrap(),
      "{500000, 25000000, 36468566}"
    );
    assert_eq!(
      interpret("LinearSolve[{{2., 1.}, {0.5, 2.}}, Method -> \"Cholesky\"]")
        .unwrap(),
      "LinearSolve[{{2., 1.}, {0.5, 2.}}, Method -> Cholesky]"
    );
    assert_eq!(
      interpret(
        "LinearSolve[{{-4., 2.}, {2., -3.}}, {5, 6}, Method -> \"Cholesky\"]"
      )
      .unwrap(),
      "LinearSolve[{{-4., 2.}, {2., -3.}}, {5, 6}, Method -> Cholesky]"
    );
  }

  // `Method -> "Cholesky"` needs a Hermitian positive definite matrix;
  // otherwise wolframscript reports it (`LinearSolve::herm`/`::npdef`) and
  // leaves the call — and the operator form applied to a vector —
  // unevaluated.
  #[test]
  fn solve_cholesky_rejects_unsuitable_matrices() {
    assert_eq!(
      interpret("LinearSolve[{{1, 2}, {3, 4}}, Method -> \"Cholesky\"]")
        .unwrap(),
      "LinearSolve[{{1, 2}, {3, 4}}, Method -> Cholesky]"
    );
    assert_eq!(
      interpret(
        "op = LinearSolve[{{1, 2}, {3, 4}}, Method -> \"Cholesky\"]; \
         op[{5, 6}]"
      )
      .unwrap(),
      "LinearSolve[{{1, 2}, {3, 4}}, Method -> Cholesky][{5, 6}]"
    );
    assert_eq!(
      interpret(
        "LinearSolve[{{1, 2}, {3, 4}}, {5, 6}, Method -> \"Cholesky\"]"
      )
      .unwrap(),
      "LinearSolve[{{1, 2}, {3, 4}}, {5, 6}, Method -> Cholesky]"
    );
    assert_eq!(
      interpret(
        "LinearSolve[{{1, 1}, {1, 1}}, {5, 5}, Method -> \"Cholesky\"]"
      )
      .unwrap(),
      "LinearSolve[{{1, 1}, {1, 1}}, {5, 5}, Method -> Cholesky]"
    );
    assert_eq!(
      interpret(
        "LinearSolve[{{-4, 2}, {2, -3}}, {5, 6}, Method -> \"Cholesky\"]"
      )
      .unwrap(),
      "LinearSolve[{{-4, 2}, {2, -3}}, {5, 6}, Method -> Cholesky]"
    );
    // Complex Hermitian (not symmetric) is fine.
    assert_eq!(
      interpret(
        "LinearSolve[{{2, I}, {-I, 3}}, {5, 6}, Method -> \"Cholesky\"]"
      )
      .unwrap(),
      "{3 - (6*I)/5, 12/5 + I}"
    );
  }

  #[test]
  fn solve_rejects_unknown_method_and_exact_banded() {
    assert_eq!(
      interpret("LinearSolve[{{1, 2}, {3, 4}}, {5, 6}, Method -> \"Foo\"]")
        .unwrap(),
      "LinearSolve[{{1, 2}, {3, 4}}, {5, 6}, Method -> Foo]"
    );
    assert_eq!(
      interpret("LinearSolve[{{1, 2}, {3, 4}}, {5, 6}, Method -> \"Banded\"]")
        .unwrap(),
      "LinearSolve[{{1, 2}, {3, 4}}, {5, 6}, Method -> Banded]"
    );
    assert_eq!(
      interpret("LinearSolve[{{1, 2}, {3, 4}}, {5, 6}, Method -> Automatic]")
        .unwrap(),
      "{-4, 9/2}"
    );
  }

  #[test]
  fn solve_diagonal() {
    // Diagonal matrix
    assert_eq!(
      interpret("LinearSolve[{{1, 0, 0}, {0, 2, 0}, {0, 0, 3}}, {1, 1, 1}]")
        .unwrap(),
      "{1, 1/2, 1/3}"
    );
  }

  #[test]
  fn solve_3x3() {
    assert_eq!(
      interpret("LinearSolve[{{1, 2, 3}, {4, 5, 6}, {7, 8, 10}}, {1, 0, 0}]")
        .unwrap(),
      "{-2/3, -2/3, 1}"
    );
  }

  #[test]
  fn solve_identity() {
    // Identity matrix returns the vector itself
    assert_eq!(
      interpret("LinearSolve[{{1, 0}, {0, 1}}, {3, 7}]").unwrap(),
      "{3, 7}"
    );
  }

  #[test]
  fn solve_1x1() {
    assert_eq!(interpret("LinearSolve[{{5}}, {10}]").unwrap(), "{2}");
  }

  #[test]
  fn solve_with_rationals() {
    // Result should be exact rational
    assert_eq!(
      interpret("LinearSolve[{{2, 1}, {1, 3}}, {1, 1}]").unwrap(),
      "{2/5, 1/5}"
    );
  }

  // A target whose length differs from the (square) coefficient matrix emits
  // LinearSolve::lslc and stays unevaluated, rather than leaking an error.
  #[test]
  fn dimension_mismatch_emits_lslc() {
    clear_state();
    assert_eq!(
      interpret("LinearSolve[{{1, 2}, {3, 4}}, {1, 2, 3}]").unwrap(),
      "LinearSolve[{{1, 2}, {3, 4}}, {1, 2, 3}]"
    );
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains(
        "LinearSolve::lslc: Coefficient matrix and target vector(s) or matrix do not have the same dimensions."
      )),
      "expected LinearSolve::lslc, got {msgs:?}"
    );
  }

  // A singular system with no solution emits LinearSolve::nosol.
  #[test]
  fn no_solution_emits_nosol() {
    clear_state();
    assert_eq!(
      interpret("LinearSolve[{{1, 2}, {2, 4}}, {1, 3}]").unwrap(),
      "LinearSolve[{{1, 2}, {2, 4}}, {1, 3}]"
    );
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains(
        "LinearSolve::nosol: Linear equation encountered that has no solution."
      )),
      "expected LinearSolve::nosol, got {msgs:?}"
    );
  }

  // A singular but consistent system still solves (free variable -> 0).
  #[test]
  fn singular_consistent_still_solves() {
    clear_state();
    assert_eq!(
      interpret("LinearSolve[{{1, 2}, {2, 4}}, {2, 4}]").unwrap(),
      "{2, 0}"
    );
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().all(|m| !m.contains("nosol")),
      "unexpected nosol message: {msgs:?}"
    );
  }

  // Rectangular (non-square) systems: a particular solution with the free
  // (non-pivot) variables set to 0, via the RREF of the augmented matrix.
  #[test]
  fn underdetermined_rectangular() {
    assert_eq!(
      interpret("LinearSolve[{{1, 2, 3}, {4, 5, 6}}, {1, 2}]").unwrap(),
      "{-1/3, 2/3, 0}"
    );
    assert_eq!(
      interpret("LinearSolve[{{1, 1, 1}, {1, 2, 3}}, {6, 14}]").unwrap(),
      "{-2, 8, 0}"
    );
  }

  // An overdetermined but consistent system solves; an inconsistent one emits
  // LinearSolve::nosol and stays unevaluated.
  #[test]
  fn overdetermined_rectangular() {
    assert_eq!(interpret("LinearSolve[{{1}, {2}}, {3, 6}]").unwrap(), "{3}");
    clear_state();
    assert_eq!(
      interpret("LinearSolve[{{1}, {1}}, {1, 2}]").unwrap(),
      "LinearSolve[{{1}, {1}}, {1, 2}]"
    );
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains("LinearSolve::nosol")),
      "expected LinearSolve::nosol, got {msgs:?}"
    );
  }

  #[test]
  fn solve_matrix_rhs_2x2() {
    // When b is a matrix, the result must stay in exact rational form,
    // not be converted to Reals. Regression test for a bug where list
    // threading in Plus/Times/Divide pushed values through f64.
    assert_eq!(
      interpret(
        "LinearSolve[{{1, 9, 8}, {1, 2, 7}, {3, 8, 4}}, \
         {{6, 5}, {4, 3}, {2, 1}}]"
      )
      .unwrap(),
      "{{-82/121, -109/121}, {24/121, 26/121}, {74/121, 60/121}}"
    );
  }

  #[test]
  fn solve_matrix_rhs_3x3_identity() {
    // Solving m.x = I gives the inverse of m, with exact rational entries.
    assert_eq!(
      interpret(
        "LinearSolve[{{1, 2, 3}, {4, 5, 6}, {7, 8, 10}}, \
         {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}]"
      )
      .unwrap(),
      "{{-2/3, -4/3, 1}, {-2/3, 11/3, -2}, {1, -2, 1}}"
    );
  }

  #[test]
  fn singular_consistent_returns_particular_solution() {
    // Regression: LinearSolve used to reject every singular matrix. For a
    // singular-but-consistent system it should return one particular
    // solution with free variables set to 0, matching wolframscript.
    assert_eq!(
      interpret("LinearSolve[{{1, 2, 3}, {4, 5, 6}, {7, 8, 9}}, {1, 1, 1}]")
        .unwrap(),
      "{-1, 1, 0}"
    );
    assert_eq!(
      interpret("LinearSolve[{{1, 2}, {3, 6}}, {2, 6}]").unwrap(),
      "{2, 0}"
    );
  }
}

mod eigenvectors {
  use super::*;

  // A machine matrix with complex entries: unit vectors whose first
  // largest component is real, in Eigenvalues' order.
  #[test]
  fn complex_machine_matrix() {
    assert_eq!(
      interpret(
        "Round[10^4 Eigenvectors[N[{{1, 2 I, 0}, {I, 1, 3}, {0, 1 - I, 2}}]]]"
      )
      .unwrap(),
      "{{-2652 + 4510*I, 5932 + 1015*I, 6033}, \
       {7209, 4752 + 3613*I, -3175 - 1522*I}, \
       {9299, -2340 + 693*I, 233 - 2742*I}}"
    );
    assert_eq!(
      interpret("Round[10^4 Eigenvectors[N[{{1, I}, {I, 1}}/Sqrt[2]]]]")
        .unwrap(),
      "{{7071, -7071}, {7071, 7071}}"
    );
    // A repeated eigenvalue of a unitary matrix still gets a full basis.
    assert_eq!(
      interpret(
        "w = N[{{1, 1, 1, 1}, {1, -1, 1, -1}, {1, 1, -1, -1}, {1, -1, -1, 1}}/2]; \
         u = w . DiagonalMatrix[Exp[-I {0, 1, 1, 2}]] . w; \
         {vals, vecs} = Eigensystem[u]; \
         {Chop[Table[Norm[u . vecs[[k]] - vals[[k]] vecs[[k]]], {k, 4}]], \
          MatrixRank[vecs]}"
      )
      .unwrap(),
      "{{0, 0, 0, 0}, 4}"
    );
  }

  // Eigenvalues that are `Root` objects: each vector is the null space of
  // m - λ I with its entries RootReduced, in Wolfram's eigenvalue order.
  #[test]
  fn algebraic_eigenvalues_beyond_3x3() {
    assert_eq!(
      interpret(
        "Eigenvectors[{{0, 0, 0, -1}, {1, 0, 0, 0}, {0, 1, 0, 0}, \
         {0, 0, 1, 0}}]"
      )
      .unwrap(),
      "{{Root[1 + #1^4 & , 4, 0], -I, Root[1 + #1^4 & , 2, 0], 1}, \
       {Root[1 + #1^4 & , 3, 0], I, Root[1 + #1^4 & , 1, 0], 1}, \
       {Root[1 + #1^4 & , 2, 0], I, Root[1 + #1^4 & , 4, 0], 1}, \
       {Root[1 + #1^4 & , 1, 0], -I, Root[1 + #1^4 & , 3, 0], 1}}"
    );
    assert_eq!(
      interpret(
        "Eigenvectors[{{0, 0, 0, 2}, {1, 0, 0, 0}, {0, 1, 0, 0}, \
         {0, 0, 1, 1}}][[4]]"
      )
      .unwrap(),
      "{-2, 2, -2, 1}"
    );
    // Among equal magnitudes the real eigenvalue -1 comes last.
    assert_eq!(
      interpret(
        "Last[Eigenvectors[{{0, 0, 0, 0, -1}, {1, 0, 0, 0, 0}, \
         {0, 1, 0, 0, 0}, {0, 0, 1, 0, 0}, {0, 0, 0, 1, 0}}]]"
      )
      .unwrap(),
      "{1, -1, 1, -1, 1}"
    );
  }

  // The complex arbitrary-precision value of a Root object.
  #[test]
  fn complex_root_to_arbitrary_precision() {
    assert_eq!(
      interpret("N[Root[1 + #1^4 &, 1] Root[1 + #1^4 &, 2] - 1, 50] == 0")
        .unwrap(),
      "True"
    );
  }

  #[test]
  fn matrix_1x1() {
    assert_eq!(interpret("Eigenvectors[{{5}}]").unwrap(), "{{1}}");
  }

  // Exact complex 2x2 matrices (and real matrices with complex
  // eigenvalues) follow the ((lambda - d)/c, 1) convention with
  // Gaussian-rational denominators cleared, defective matrices append a
  // zero vector, and diagonal/triangular matrices use permuted basis
  // vectors. All outputs verified against wolframscript 15.0.
  #[test]
  fn complex_2x2() {
    assert_eq!(
      interpret("Eigenvectors[{{2, I}, {-I, 2}}]").unwrap(),
      "{{I, 1}, {-I, 1}}"
    );
    // Real rotation matrices have complex eigenvectors
    assert_eq!(
      interpret("Eigenvectors[{{0, -1}, {1, 0}}]").unwrap(),
      "{{I, 1}, {-I, 1}}"
    );
    assert_eq!(
      interpret("Eigenvectors[{{0, 2}, {-2, 0}}]").unwrap(),
      "{{-I, 1}, {I, 1}}"
    );
    // Denominators of Gaussian-rational components are cleared
    assert_eq!(
      interpret("Eigenvectors[{{1, 1 + I}, {1 - I, 2}}]").unwrap(),
      "{{1 + I, 2}, {-1 - I, 1}}"
    );
    assert_eq!(
      interpret("Eigenvectors[{{I, 1}, {0, 2}}]").unwrap(),
      "{{2 + I, 5}, {1, 0}}"
    );
    // Defective matrices append a zero vector
    assert_eq!(
      interpret("Eigenvectors[{{I, 1}, {0, I}}]").unwrap(),
      "{{1, 0}, {0, 0}}"
    );
    assert_eq!(
      interpret("Eigenvectors[{{2, 0}, {1 + I, 2}}]").unwrap(),
      "{{0, 1}, {0, 0}}"
    );
    assert_eq!(
      interpret("Eigenvectors[{{1 + I, 1}, {-1, 3 + I}}]").unwrap(),
      "{{1, 1}, {0, 0}}"
    );
    // Diagonal: permuted basis vectors in Eigenvalues order
    assert_eq!(
      interpret("Eigenvectors[{{I, 0}, {0, 2}}]").unwrap(),
      "{{0, 1}, {1, 0}}"
    );
    // Scalar matrix I·Id: eigenspace is all of C^2, so wolframscript returns
    // the reversed-basis NullSpace order, matching the real scalar path.
    assert_eq!(
      interpret("Eigenvectors[{{I, 0}, {0, I}}]").unwrap(),
      "{{0, 1}, {1, 0}}"
    );
  }

  // Eigenvectors[m, k] takes the eigenvectors for the k largest-magnitude
  // eigenvalues (k < 0 takes the smallest |k|).
  #[test]
  fn count_form() {
    assert_eq!(
      interpret("Eigenvectors[{{2, 0, 0}, {0, 3, 0}, {0, 0, 1}}, 2]").unwrap(),
      "{{0, 1, 0}, {1, 0, 0}}"
    );
    assert_eq!(
      interpret("Eigenvectors[{{1, 2}, {3, 4}}, 1]").unwrap(),
      "{{(-3 + Sqrt[33])/6, 1}}"
    );
    assert_eq!(
      interpret("Eigenvectors[{{1, 2}, {3, 4}}, -1]").unwrap(),
      "{{(-3 - Sqrt[33])/6, 1}}"
    );
  }

  #[test]
  fn count_overflow_emits_take() {
    assert_eq!(
      interpret("Eigenvectors[{{1, 2}, {3, 4}}, 3]").unwrap(),
      "Eigenvectors[{{1, 2}, {3, 4}}, 3]"
    );
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains("Eigenvectors::take")),
      "expected take message, got {msgs:?}"
    );
  }

  #[test]
  fn diagonal_2x2() {
    assert_eq!(
      interpret("Eigenvectors[{{2, 0}, {0, 3}}]").unwrap(),
      "{{0, 1}, {1, 0}}"
    );
  }

  #[test]
  fn diagonal_3x3_with_zero_entry() {
    // A diagonal matrix's eigenvectors are the standard basis vectors.
    assert_eq!(
      interpret("Eigenvectors[{{2, 0, 0}, {0, -1, 0}, {0, 0, 0}}]").unwrap(),
      "{{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}"
    );
  }

  #[test]
  fn rank_two_3x3_with_repeated_eigenvalue() {
    // Two 1-eigenvectors and one 0-eigenvector — wolframscript orders the
    // 1-eigenvectors as e2, e1 (reverse).
    assert_eq!(
      interpret("Eigenvectors[{{1, 0, 0}, {0, 1, 0}, {0, 0, 0}}]").unwrap(),
      "{{0, 1, 0}, {1, 0, 0}, {0, 0, 1}}"
    );
  }

  #[test]
  fn identity_2x2() {
    assert_eq!(
      interpret("Eigenvectors[{{1, 0}, {0, 1}}]").unwrap(),
      "{{0, 1}, {1, 0}}"
    );
  }

  #[test]
  fn symbolic_2x2() {
    assert_eq!(
      interpret("Eigenvectors[{{1, 2}, {3, 4}}]").unwrap(),
      "{{(-3 + Sqrt[33])/6, 1}, {(-3 - Sqrt[33])/6, 1}}"
    );
  }

  #[test]
  fn upper_triangular_3x3() {
    assert_eq!(
      interpret("Eigenvectors[{{1, 2, 3}, {0, 4, 5}, {0, 0, 6}}]").unwrap(),
      "{{16, 25, 10}, {2, 3, 0}, {1, 0, 0}}"
    );
  }

  #[test]
  fn defective_matrix() {
    assert_eq!(
      interpret("Eigenvectors[{{1, 1}, {0, 1}}]").unwrap(),
      "{{1, 0}, {0, 0}}"
    );
  }

  #[test]
  fn symbolic_variable() {
    assert_eq!(interpret("Eigenvectors[x]").unwrap(), "Eigenvectors[x]");
  }

  #[test]
  fn cyclic_3x3_eigenvectors() {
    // Matches wolframscript: the eigenvector ordering follows the
    // Eigenvalues order {2, -1, 1}.
    assert_eq!(
      interpret("Eigenvectors[{{1, 1, 0}, {1, 0, 1}, {0, 1, 1}}]").unwrap(),
      "{{1, 1, 1}, {1, -2, 1}, {-1, 0, 1}}"
    );
  }

  #[test]
  fn rank_deficient_3x3_returns_three_vectors() {
    // {{1,2,3},{4,5,6},{7,8,9}}: rank-deficient integer matrix with
    // eigenvalues {(15+3 Sqrt[33])/2, (15-3 Sqrt[33])/2, 0}. Previously
    // returned unevaluated; now must return three eigenvectors with the
    // zero-eigenvalue kernel as `{1, -2, 1}`.
    let result =
      interpret("Eigenvectors[{{1, 2, 3}, {4, 5, 6}, {7, 8, 9}}]").unwrap();
    assert!(
      !result.starts_with("Eigenvectors["),
      "still unevaluated: {result}"
    );
    assert!(
      result.ends_with("{1, -2, 1}}"),
      "missing zero-eigenvalue kernel {{1, -2, 1}}: {result}"
    );
  }

  #[test]
  fn rank_deficient_3x3_eigenvector_relation() {
    // For each eigenvector v_i with eigenvalue λ_i, A . v_i == λ_i v_i.
    // After Simplify, the residual A.v - λ v must vanish to {0, 0, 0}.
    let m = "{{1, 2, 3}, {4, 5, 6}, {7, 8, 9}}";
    let code = format!(
      "Module[{{m = {m}, vs, ls}}, vs = Eigenvectors[m]; ls = Eigenvalues[m]; Simplify[Table[m . vs[[i]] - ls[[i]] * vs[[i]], {{i, 1, 3}}]]]"
    );
    assert_eq!(
      interpret(&code).unwrap(),
      "{{0, 0, 0}, {0, 0, 0}, {0, 0, 0}}"
    );
  }

  /// The adjacency matrix of an n×n torus grid graph, as machine reals.
  fn torus_adjacency(n: usize) -> String {
    format!(
      "Module[{{k = {n}}}, 1. SparseArray[Flatten[Table[{{\
       {{i k + j + 1, i k + Mod[j + 1, k] + 1}} -> 1, \
       {{i k + Mod[j + 1, k] + 1, i k + j + 1}} -> 1, \
       {{i k + j + 1, Mod[i + 1, k] k + j + 1}} -> 1, \
       {{Mod[i + 1, k] k + j + 1, i k + j + 1}} -> 1}}, \
       {{i, 0, k - 1}}, {{j, 0, k - 1}}]]]]"
    )
  }

  /// Regression: `Eigenvectors[m, k]` of a machine matrix computed every
  /// eigenvector before taking k, one dense null-space solve per row, so the
  /// leading eigenvector of a 441×441 matrix took half a minute.
  #[test]
  fn leading_eigenvectors_of_large_machine_matrix() {
    // An odd side keeps the graph non-bipartite, so -4 is no eigenvalue.
    let m = torus_adjacency(21);
    let start = std::time::Instant::now();
    assert_eq!(
      interpret(&format!(
        "Module[{{m = {m}, v}}, v = Eigenvectors[m, 1]; \
         {{Dimensions[v], Max[Abs[m . v[[1]] - 4 v[[1]]]] < 10^-10, \
         Max[Abs[Abs[v[[1]]] - 1/21]] < 10^-10}}]"
      ))
      .unwrap(),
      "{{1, 441}, True, True}"
    );
    assert!(start.elapsed().as_secs() < 20, "took {:?}", start.elapsed());
  }

  /// `Eigenvectors[m, spec]` takes the same vectors as the full list.
  #[test]
  fn count_spec_matches_full_list() {
    for m in [
      "{{2., 1., 0}, {1., 3., 1.}, {0, 1., 4.}}",
      "{{4., 1., 2.}, {0.5, 3., 1.}, {2., 0, 1.}}",
      "{{0, 1., 0}, {-1., 0, 0}, {0, 0, 0.5}}",
      "{{1, 2, 0}, {2, 1, 0}, {0, 0, 3}}",
    ] {
      for spec in ["1", "2", "-1", "{2}", "{1, 3, 2}"] {
        assert_eq!(
          interpret(&format!(
            "Eigenvectors[{m}, {spec}] === Take[Eigenvectors[{m}], {spec}]"
          ))
          .unwrap(),
          "True",
          "Eigenvectors[{m}, {spec}]"
        );
      }
    }
    assert_eq!(
      interpret("Eigenvectors[{{2., 1., 0}, {1., 3., 1.}, {0, 1., 4.}}, 0]")
        .unwrap(),
      "{}"
    );
  }
}

mod eigensystem {
  use super::*;

  // Eigensystem[m, k] of an exact 6x6 matrix with Root eigenvalues computes
  // just the k vectors asked for; all of them were too costly, so it stayed
  // unevaluated and N then turned k into 1. (TheBoundaryOfPeriodicIterated
  // FunctionSystems).
  #[test]
  fn exact_first_eigenvector_of_a_6x6() {
    assert_eq!(
      interpret(
        "m = {{1,0,0,1,0,0},{1,0,1,1,0,1},{1,0,0,0,1,1},{1,0,1,0,0,0},\
         {0,1,0,0,0,0},{0,0,0,1,1,0}}; {{lam}, {v}} = N[Eigensystem[m, 1]]; \
         {Abs[lam - 2.1303954347672787] < 10^-12, Norm[m . v - lam v] < 10^-9}"
      )
      .unwrap(),
      "{True, True}"
    );
  }

  #[test]
  fn cyclic_3x3() {
    // Eigensystem returns {eigenvalues, eigenvectors} in aligned order.
    assert_eq!(
      interpret("Eigensystem[{{1, 1, 0}, {1, 0, 1}, {0, 1, 1}}]").unwrap(),
      "{{2, -1, 1}, {{1, 1, 1}, {1, -2, 1}, {-1, 0, 1}}}"
    );
  }

  // Eigensystem[m, k] takes the k largest-magnitude pairs from each part.
  #[test]
  fn count_form() {
    assert_eq!(
      interpret("Eigensystem[{{2, 0, 0}, {0, 3, 0}, {0, 0, 1}}, 2]").unwrap(),
      "{{3, 2}, {{0, 1, 0}, {1, 0, 0}}}"
    );
    assert_eq!(
      interpret("Eigensystem[{{1, 2}, {3, 4}}, 1]").unwrap(),
      "{{(5 + Sqrt[33])/2}, {{(-3 + Sqrt[33])/6, 1}}}"
    );
  }

  #[test]
  fn count_overflow_emits_take() {
    assert_eq!(
      interpret("Eigensystem[{{1, 2}, {3, 4}}, 3]").unwrap(),
      "Eigensystem[{{1, 2}, {3, 4}}, 3]"
    );
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains("Eigensystem::take")),
      "expected take message, got {msgs:?}"
    );
  }
}

mod signature {
  use super::*;

  #[test]
  fn identity() {
    assert_eq!(interpret("Signature[{1, 2, 3}]").unwrap(), "1");
  }

  #[test]
  fn even_permutation() {
    assert_eq!(interpret("Signature[{2, 3, 1}]").unwrap(), "1");
  }

  #[test]
  fn odd_permutation() {
    assert_eq!(interpret("Signature[{2, 1, 3}]").unwrap(), "-1");
  }

  #[test]
  fn reverse() {
    assert_eq!(interpret("Signature[{3, 2, 1}]").unwrap(), "-1");
  }

  #[test]
  fn duplicate_elements() {
    assert_eq!(interpret("Signature[{1, 2, 1}]").unwrap(), "0");
  }

  #[test]
  fn single_element() {
    assert_eq!(interpret("Signature[{1}]").unwrap(), "1");
  }

  #[test]
  fn symbolic() {
    assert_eq!(interpret("Signature[{c, a, b}]").unwrap(), "1");
  }

  #[test]
  fn unevaluated() {
    assert_eq!(interpret("Signature[x]").unwrap(), "Signature[x]");
  }

  // Signature operates on any non-atomic head, not just List: it uses the
  // level-1 parts as the sequence. A held `Cycles[...]` has a single part, so
  // its signature is 1 (Signature does NOT interpret it as a permutation).
  #[test]
  fn general_head() {
    assert_eq!(interpret("Signature[f[2, 1]]").unwrap(), "-1");
    assert_eq!(interpret("Signature[f[3, 1, 2]]").unwrap(), "1");
    assert_eq!(interpret("Signature[f[b, a]]").unwrap(), "-1");
    assert_eq!(interpret("Signature[Cycles[{{1, 2, 3}}]]").unwrap(), "1");
    assert_eq!(interpret("Signature[Cycles[{{1, 2}}]]").unwrap(), "1");
  }

  // Inversions use the canonical (numeric) Order, not string comparison, so a
  // multi-digit element sorts by value: {10, 2} needs one swap → -1.
  #[test]
  fn numeric_ordering_not_string() {
    assert_eq!(interpret("Signature[{10, 2}]").unwrap(), "-1");
    assert_eq!(interpret("Signature[{2, 10, 3}]").unwrap(), "-1");
  }

  // 1 and 1.0 are distinct under canonical order, so they are not duplicates.
  #[test]
  fn int_and_real_not_duplicate() {
    assert_eq!(interpret("Signature[{1, 1.0}]").unwrap(), "1");
  }

  // An atomic argument emits Signature::normal and stays unevaluated.
  #[test]
  fn atomic_emits_normal() {
    assert_eq!(interpret("Signature[5]").unwrap(), "Signature[5]");
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains(
        "Signature::normal: Nonatomic expression expected at position 1 in Signature[5]."
      )),
      "expected normal message, got {msgs:?}"
    );
  }
}

mod minors {
  use super::*;

  #[test]
  fn three_by_three() {
    assert_eq!(
      interpret("Minors[{{1, 2, 3}, {4, 5, 6}, {7, 8, 9}}]").unwrap(),
      "{{-3, -6, -3}, {-6, -12, -6}, {-3, -6, -3}}"
    );
  }

  #[test]
  fn three_by_three_k2() {
    assert_eq!(
      interpret("Minors[{{1, 2, 3}, {4, 5, 6}, {7, 8, 9}}, 2]").unwrap(),
      "{{-3, -6, -3}, {-6, -12, -6}, {-3, -6, -3}}"
    );
  }

  #[test]
  fn three_by_three_k1() {
    assert_eq!(
      interpret("Minors[{{1, 2, 3}, {4, 5, 6}, {7, 8, 9}}, 1]").unwrap(),
      "{{1, 2, 3}, {4, 5, 6}, {7, 8, 9}}"
    );
  }

  #[test]
  fn two_by_two() {
    assert_eq!(
      interpret("Minors[{{1, 2}, {3, 4}}]").unwrap(),
      "{{1, 2}, {3, 4}}"
    );
  }

  #[test]
  fn two_by_two_k2() {
    assert_eq!(interpret("Minors[{{1, 2}, {3, 4}}, 2]").unwrap(), "{{-2}}");
  }

  #[test]
  fn symbolic() {
    assert_eq!(
      interpret("Minors[{{a, b}, {c, d}}, 2]").unwrap(),
      "{{-(b*c) + a*d}}"
    );
  }

  #[test]
  fn unevaluated() {
    assert_eq!(interpret("Minors[x]").unwrap(), "Minors[x]");
  }
}

mod least_squares_complex {
  use super::*;

  // Complex matrices use the conjugate transpose in the normal equations
  // (a plain transpose gave -1/3 instead of 1/5 for {{1}, {2 I}}), and a
  // rank-deficient system falls back to the pseudoinverse silently (no
  // Inverse::sing leak). All outputs verified against wolframscript 15.0.
  #[test]
  fn conjugate_transpose_normal_equations() {
    clear_state();
    assert_eq!(
      interpret("LeastSquares[{{1}, {2*I}}, {1, 0}]").unwrap(),
      "{1/5}"
    );
    assert_eq!(
      interpret("LeastSquares[{{1, 0}, {2*I, 1}, {0, 1}}, {1, 0, 1}]").unwrap(),
      "{1/3 + I/3, 5/6 - I/3}"
    );
    assert_eq!(
      interpret("LeastSquares[{{1, I}, {2, 2*I}}, {1, 1}]").unwrap(),
      "{3/10, (-3*I)/10}"
    );
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      !msgs.iter().any(|m| m.contains("Inverse::sing")),
      "rank-deficient LeastSquares leaked Inverse::sing: {msgs:?}"
    );
  }
}

mod pseudo_inverse {
  use super::*;

  #[test]
  fn invertible_2x2() {
    assert_eq!(
      interpret("PseudoInverse[{{1, 2}, {3, 4}}]").unwrap(),
      "{{-2, 1}, {3/2, -1/2}}"
    );
  }

  // Complex matrices need the conjugate transpose in the Moore-Penrose
  // formulas: with a plain transpose the Gram products degenerate
  // (C.Transpose[C] of the row (1, I) is 0) and rank-deficient complex
  // matrices stayed unevaluated. All outputs verified against
  // wolframscript 15.0.
  #[test]
  fn complex_conjugate_transpose() {
    assert_eq!(
      interpret("PseudoInverse[{{1, I}, {2, 2*I}}]").unwrap(),
      "{{1/10, 1/5}, {-1/10*I, -1/5*I}}"
    );
    assert_eq!(
      interpret("PseudoInverse[{{1, I, 0}, {2, 2*I, 0}}]").unwrap(),
      "{{1/10, 1/5}, {-1/10*I, -1/5*I}, {0, 0}}"
    );
    assert_eq!(
      interpret("PseudoInverse[{{1}, {I}}]").unwrap(),
      "{{1/2, -1/2*I}}"
    );
  }

  #[test]
  fn invertible_1x1() {
    assert_eq!(interpret("PseudoInverse[{{5}}]").unwrap(), "{{1/5}}");
  }

  #[test]
  fn rank_deficient_square() {
    // Singular (rank-deficient) square matrices have an exact Moore-Penrose
    // pseudoinverse computed via rank factorization — no Inverse::sing error.
    assert_eq!(
      interpret("PseudoInverse[{{1, 0}, {0, 0}}]").unwrap(),
      "{{1, 0}, {0, 0}}"
    );
    assert_eq!(
      interpret("PseudoInverse[{{1, 2}, {2, 4}}]").unwrap(),
      "{{1/25, 2/25}, {2/25, 4/25}}"
    );
    assert_eq!(
      interpret("PseudoInverse[{{1, 1}, {1, 1}}]").unwrap(),
      "{{1/4, 1/4}, {1/4, 1/4}}"
    );
  }

  #[test]
  fn rank_deficient_rectangular() {
    assert_eq!(
      interpret("PseudoInverse[{{1, 2, 3}, {2, 4, 6}}]").unwrap(),
      "{{1/70, 1/35}, {1/35, 2/35}, {3/70, 3/35}}"
    );
  }

  #[test]
  fn rank_deficient_no_singular_warning() {
    use woxi::interpret_with_stdout;
    // The internal singular probes must not leak an Inverse::sing message.
    let r = interpret_with_stdout("PseudoInverse[{{1, 0}, {0, 0}}]").unwrap();
    assert_eq!(r.result, "{{1, 0}, {0, 0}}");
    assert_eq!(r.warnings, [] as [std::string::String; 0]);
  }

  #[test]
  fn rectangular_2x3() {
    assert_eq!(
      interpret("PseudoInverse[{{1, 2, 3}, {4, 5, 6}}]").unwrap(),
      "{{-17/18, 4/9}, {-1/9, 1/9}, {13/18, -2/9}}"
    );
  }

  #[test]
  fn row_vector() {
    assert_eq!(
      interpret("PseudoInverse[{{1, 2, 3}}]").unwrap(),
      "{{1/14}, {1/7}, {3/14}}"
    );
  }

  #[test]
  fn column_vector() {
    assert_eq!(
      interpret("PseudoInverse[{{1}, {2}, {3}}]").unwrap(),
      "{{1/14, 1/7, 3/14}}"
    );
  }

  #[test]
  fn zero_matrix() {
    assert_eq!(
      interpret("PseudoInverse[{{0, 0}, {0, 0}}]").unwrap(),
      "{{0, 0}, {0, 0}}"
    );
  }

  #[test]
  fn identity_property_row_vector() {
    // M.M+.M == M for a row vector
    assert_eq!(
      interpret("{{1, 2, 3}}.PseudoInverse[{{1, 2, 3}}].{{1, 2, 3}}").unwrap(),
      "{{1, 2, 3}}"
    );
  }

  #[test]
  fn identity_property_rectangular() {
    // M+.M.M+ == M+ for a rectangular matrix
    let pi = interpret("PseudoInverse[{{1, 2, 3}, {4, 5, 6}}]").unwrap();
    let check =
      interpret(&format!("{pi}.{{{{1, 2, 3}}, {{4, 5, 6}}}}.{pi}")).unwrap();
    assert_eq!(check, pi);
  }

  #[test]
  fn unevaluated() {
    assert_eq!(interpret("PseudoInverse[x]").unwrap(), "PseudoInverse[x]");
  }
}

// DrazinInverse[m] = A^D, the unique matrix with A^D A A^D = A^D, A A^D = A^D A,
// and A^(k+1) A^D = A^k (k = matrix index). Verified against wolframscript 15.0.
mod drazin_inverse {
  use super::*;

  // An invertible matrix reduces to the ordinary inverse (index 0).
  #[test]
  fn invertible_is_inverse() {
    assert_eq!(
      interpret("DrazinInverse[{{1, 2}, {3, 4}}]").unwrap(),
      "{{-2, 1}, {3/2, -1/2}}"
    );
    assert_eq!(
      interpret("DrazinInverse[{{2, 0}, {0, 3}}]").unwrap(),
      "{{1/2, 0}, {0, 1/3}}"
    );
    assert_eq!(interpret("DrazinInverse[{{2}}]").unwrap(), "{{1/2}}");
  }

  // A nilpotent matrix has the zero matrix as its Drazin inverse.
  #[test]
  fn nilpotent_is_zero() {
    assert_eq!(
      interpret("DrazinInverse[{{0, 1}, {0, 0}}]").unwrap(),
      "{{0, 0}, {0, 0}}"
    );
    assert_eq!(interpret("DrazinInverse[{{0}}]").unwrap(), "{{0}}");
  }

  // Index-1 singular matrices: the core is inverted, the nilpotent part zeroed.
  #[test]
  fn index_one_singular() {
    // A projection is its own Drazin inverse.
    assert_eq!(
      interpret("DrazinInverse[{{1, 0}, {0, 0}}]").unwrap(),
      "{{1, 0}, {0, 0}}"
    );
    // Core and nilpotent parts are not axis-aligned here.
    assert_eq!(
      interpret("DrazinInverse[{{2, 1}, {0, 0}}]").unwrap(),
      "{{1/2, 1/4}, {0, 0}}"
    );
    assert_eq!(
      interpret("DrazinInverse[{{4, 0, 0}, {0, 0, 0}, {0, 0, 2}}]").unwrap(),
      "{{1/4, 0, 0}, {0, 0, 0}, {0, 0, 1/2}}"
    );
  }

  // Index-2 matrix with a nonzero core eigenvalue and a size-2 nilpotent block.
  #[test]
  fn index_two() {
    assert_eq!(
      interpret("DrazinInverse[{{2, 0, 0}, {0, 0, 1}, {0, 0, 0}}]").unwrap(),
      "{{1/2, 0, 0}, {0, 0, 0}, {0, 0, 0}}"
    );
  }

  // Symbolic entries are handled (generic rank).
  #[test]
  fn symbolic() {
    assert_eq!(
      interpret("DrazinInverse[{{a, 0}, {0, 0}}]").unwrap(),
      "{{a^(-1), 0}, {0, 0}}"
    );
  }

  // A non-square (or non-matrix) argument stays unevaluated.
  #[test]
  fn non_square_unevaluated() {
    assert_eq!(
      interpret("DrazinInverse[{{1, 2, 3}, {4, 5, 6}}]").unwrap(),
      "DrazinInverse[{{1, 2, 3}, {4, 5, 6}}]"
    );
    assert_eq!(
      interpret("DrazinInverse[{1, 2, 3}]").unwrap(),
      "DrazinInverse[{1, 2, 3}]"
    );
  }
}

mod lattice_reduce {
  use super::*;

  #[test]
  fn basic_2x2() {
    assert_eq!(
      interpret("LatticeReduce[{{1, 2}, {3, 4}}]").unwrap(),
      "{{1, 0}, {0, 2}}"
    );
  }

  #[test]
  fn single_vector() {
    assert_eq!(
      interpret("LatticeReduce[{{1, 2, 3}}]").unwrap(),
      "{{1, 2, 3}}"
    );
  }

  #[test]
  fn removes_dependent() {
    assert_eq!(
      interpret("LatticeReduce[{{1, 0}, {0, 1}, {2, 3}}]").unwrap(),
      "{{1, 0}, {0, 1}}"
    );
  }

  #[test]
  fn removes_dependent_3d() {
    assert_eq!(
      interpret("LatticeReduce[{{1, 0, 0}, {0, 1, 0}, {1, 1, 0}}]").unwrap(),
      "{{1, 0, 0}, {0, 1, 0}}"
    );
  }

  #[test]
  fn rank_deficient_3x3() {
    // Matrix with rank 2: last row is sum of first two
    let result =
      interpret("LatticeReduce[{{1, 2, 3}, {4, 5, 6}, {7, 8, 9}}]").unwrap();
    // Should produce 2 vectors (rank 2)
    assert!(result.starts_with("{{") && result.ends_with("}}"));
    // Count the number of inner lists
    let inner = &result[1..result.len() - 1];
    let count = inner.matches("}, {").count() + 1;
    assert_eq!(count, 2);
  }

  #[test]
  fn unevaluated_symbolic() {
    assert_eq!(interpret("LatticeReduce[x]").unwrap(), "LatticeReduce[x]");
  }
}

mod kronecker_product {
  use super::*;

  #[test]
  fn two_by_two_numeric() {
    assert_eq!(
      interpret("KroneckerProduct[{{1, 2}, {3, 4}}, {{0, 5}, {6, 7}}]")
        .unwrap(),
      "{{0, 5, 0, 10}, {6, 7, 12, 14}, {0, 15, 0, 20}, {18, 21, 24, 28}}"
    );
  }

  #[test]
  fn identity_with_symbolic() {
    assert_eq!(
      interpret("KroneckerProduct[{{1, 0}, {0, 1}}, {{a, b}, {c, d}}]")
        .unwrap(),
      "{{a, b, 0, 0}, {c, d, 0, 0}, {0, 0, a, b}, {0, 0, c, d}}"
    );
  }

  #[test]
  fn one_by_one() {
    assert_eq!(
      interpret("KroneckerProduct[{{2}}, {{3}}]").unwrap(),
      "{{6}}"
    );
  }

  #[test]
  fn two_by_two_fully_symbolic() {
    // Indexed symbols a_ij and b_ij — matches wolframscript byte-for-byte.
    assert_eq!(
      interpret(
        "KroneckerProduct[\
           {{a11, a12}, {a21, a22}}, {{b11, b12}, {b21, b22}}\
         ]"
      )
      .unwrap(),
      "{{a11*b11, a11*b12, a12*b11, a12*b12}, \
        {a11*b21, a11*b22, a12*b21, a12*b22}, \
        {a21*b11, a21*b12, a22*b11, a22*b12}, \
        {a21*b21, a21*b22, a22*b21, a22*b22}}"
    );
  }
}

mod find_fit {
  use super::*;

  // Any non-numeric expression can be the variable: the model is written in
  // it and the data abscissas replace it wherever it occurs.
  #[test]
  fn expression_as_variable() {
    assert_eq!(
      interpret(
        "g = Interpolation[{{0, 0}, {1, 1}, {2, 4}, {3, 9}}]; \
         FindFit[{{1, 2}, {2, 4.1}, {3, 6}}, a g, {a}, g]"
      )
      .unwrap(),
      "{a -> 2.0142857142857142}"
    );
    assert_eq!(
      interpret("FindFit[{{1, 2}, {2, 4.1}, {3, 6}}, a f[1], {a}, f[1]]")
        .unwrap(),
      "{a -> 2.0142857142857142}"
    );
  }

  // A large expression as the variable (an InterpolatingFunction over 2001
  // points, as in Demonstration AnalysisOfChromatographicData) is replaced
  // by a symbol once instead of being compared at every data point: the fit
  // took minutes.
  #[test]
  fn large_expression_as_variable() {
    assert_eq!(
      interpret(
        "g = Interpolation[Table[{t, t}, {t, 0., 20., 0.01}]]; \
         data = Table[{t, 3 Exp[-(t - 5)^2/2]}, {t, 0., 20., 0.01}]; \
         Round[10^6 ({a, m} /. FindFit[data, a Exp[-(g - m)^2/2], \
         {{a, 2.}, {m, 4.5}}, g])]"
      )
      .unwrap(),
      "{3000000, 5000000}"
    );
  }

  // A model that compiles is evaluated with its parameter gradient in
  // machine arithmetic at every data point (Demonstration
  // DeconvolutionOfAChromatogram fits 8 parameters to 20001 points: 47 s
  // through the evaluator, 0.35 s compiled); `N[…, $MachinePrecision]`
  // numbers in it compile as constants.
  #[test]
  fn compiled_model_over_many_points() {
    assert_eq!(
      interpret(
        "tbl = Table[{t, 6.1 Exp[-(t - 1.2)^2/0.4] + 3.3 Exp[-(t - 2.8)^2/0.5]}, \
         {t, -10, 10, 0.01}]; \
         sol = FindFit[tbl, {h1 Exp[N[-(t - 1.2)^2/W1, $MachinePrecision]] + \
         h2 Exp[N[-(t - 2.8)^2/W2, $MachinePrecision]]}, {h1, h2, W1, W2}, t]; \
         Round[10^6 ({h1, h2, W1, W2} /. sol)]"
      )
      .unwrap(),
      "{6100000, 3300000, 400000, 500000}"
    );
  }

  // `StepMonitor :> expr` is evaluated after every step of the fit with the
  // parameters bound to their current values, also when it reaches them
  // indirectly through another symbol (`Sow[vars]`).
  #[test]
  fn step_monitor_sows_each_step() {
    assert_eq!(
      interpret(
        "data = Table[{t, 2. Exp[0.3 t]}, {t, 0, 5}]; vars = {a, b}; \
         {fit, steps} = Reap[FindFit[data, a Exp[b t], {{a, 1}, {b, 0.1}}, t, \
         StepMonitor :> Sow[vars]]]; \
         {Round[10^6 vars /. fit], Length[steps[[1]]] > 1, \
         Round[10^6 Last[steps[[1]]]], MatrixQ[steps[[1]], NumberQ]}"
      )
      .unwrap(),
      "{{2000000, 300000}, True, {2000000, 300000}, True}"
    );
  }

  // `Method -> "Newton"` and `Method -> "Gradient"` reach the same fit as
  // the default Levenberg-Marquardt iteration, along their own steps, even
  // with parameters of very different sizes (a logistic growth model with
  // a carrying capacity in the hundreds and a rate of order 1e-3).
  #[test]
  fn newton_and_gradient_methods() {
    assert_eq!(
      interpret(
        "data = Table[{t, 600./(1 + 59 Exp[-0.5 t])}, {t, 0, 18}]; \
         model = m/(1 + (m/10 - 1) Exp[-r m t]); \
         Table[Module[{fit, steps}, \
         {fit, steps} = Reap[FindFit[data, model, {{m, 400}, {r, 0.0005}}, t, \
         Method -> meth, StepMonitor :> Sow[{m, r}]]]; \
         {Round[{m, 10^6 r} /. fit], Length[steps[[1]]] > 1}], \
         {meth, {\"LevenbergMarquardt\", \"Newton\", \"Gradient\"}}]"
      )
      .unwrap(),
      "{{{600, 833}, True}, {{600, 833}, True}, {{600, 833}, True}}"
    );
  }

  // The default Levenberg-Marquardt iteration is Moré's trust region in
  // variables scaled by the Jacobian's column norms. Starting with a
  // carrying capacity in the hundreds and a rate of order 1e-3, the first
  // trust region admits the Gauss-Newton step; when that step overshoots,
  // the region shrinks until a damped step is accepted. A damping by a
  // multiple of the identity instead crawled along the rate (the
  // parameter with the larger Jacobian column) and needed 16 to 19 steps
  // where Wolfram needs 7 or 8.
  #[test]
  fn levenberg_marquardt_scaled_trust_region_steps() {
    assert_eq!(
      interpret(
        "data = Table[{t, 600./(1 + 59 Exp[-0.5 t])}, {t, 0, 18}]; \
         model = m/(1 + (m/10 - 1) Exp[-r m t]); \
         Table[With[{s = Reap[FindFit[data, model, \
         {{m, s0[[1]]}, {r, s0[[2]]}}, t, StepMonitor :> Sow[{m, r}]]][[2, 1]]}, \
         {Length[s], Round[{1, 10^7} # & /@ Take[s, 3]], \
         Round[{1, 10^6} Last[s]]}], {s0, {{400, 0.0005}, {900, 0.002}}}]"
      )
      .unwrap(),
      "{{6, {{618, 9622}, {588, 8554}, {600, 8328}}, {600, 833}}, \
       {9, {{425, 22274}, {441, 15598}, {460, 13670}}, {600, 833}}}"
    );
  }

  // `MaxIterations -> n` caps the steps a fit takes; a method that has not
  // converged by then reports FindFit::cvmit and returns where it stopped.
  #[test]
  fn max_iterations_caps_the_steps() {
    let r = interpret_with_stdout(
      "data = Table[{t, 2. Exp[0.3 t]}, {t, 0, 5}]; \
       Length[Reap[FindFit[data, a Exp[b t], {{a, 1}, {b, 0.1}}, t, \
       Method -> \"Gradient\", MaxIterations -> 3, \
       StepMonitor :> Sow[a]]][[2, 1]]]",
    )
    .unwrap();
    assert_eq!(r.result, "3");
    assert_eq!(
      r.warnings,
      vec![
        "FindFit::cvmit: Failed to converge to the requested accuracy or \
         precision within 3 iterations."
      ]
    );
  }

  // Indexed parameters are fitted like symbols and named as given.
  #[test]
  fn indexed_parameters() {
    // wolframscript: {s[1] -> 2.1, s[2] -> -0.09999999999999759}, the
    // intercept's last digits being rounding residue.
    assert_eq!(
      interpret(
        "MapAt[Round[#, 10^-12] &, FindFit[{{1, 2}, {2, 4.1}, {3, 6.2}}, \
         s[1] x + s[2], {{s[1], 1}, {s[2], 0}}, x], {All, 2}]"
      )
      .unwrap(),
      "{s[1] -> 21/10, s[2] -> -1/10}"
    );
  }

  // `NormFunction` swaps the sum of squares for another norm of the
  // residuals: the 1-norm ignores the outlier, the max-norm balances it.
  #[test]
  fn norm_function() {
    let fit = |norm: &str| {
      interpret(&format!(
        "Round[{{a, b}} /. FindFit[{{{{1, 1}}, {{2, 2}}, {{3, 3}}, {{4, 4}}, \
         {{5, 10}}}}, a x + b, {{a, b}}, x, NormFunction -> {norm}], 0.001]"
      ))
      .unwrap()
    };
    assert_eq!(fit("(Norm[#, 1] &)"), "{1., 0.}");
    assert_eq!(fit("(Norm[#, 2] &)"), "{2., -2.}");
    assert_eq!(fit("(Norm[#, Infinity] &)"), "{2.25, -3.125}");
  }

  #[test]
  fn numeric_variable_is_invalid() {
    clear_state();
    assert_eq!(
      interpret("FindFit[{{1, 2}, {2, 4.1}, {3, 6}}, a x, {a}, 5]").unwrap(),
      "FindFit[{{1, 2}, {2, 4.1}, {3, 6}}, a*x, {a}, 5]"
    );
    assert!(
      woxi::get_captured_warnings()
        .iter()
        .any(|w| w == "General::ivar: 5 is not a valid variable.")
    );
  }

  #[test]
  fn quadratic() {
    let result =
      interpret("FindFit[{{1,1},{2,4},{3,9}}, a*x^2 + b, {a,b}, x]").unwrap();
    // a should be ~1.0, b should be ~0.0
    assert!(
      result.contains("a -> "),
      "Expected a rule for a, got: {result}"
    );
    assert!(
      result.contains("b -> "),
      "Expected a rule for b, got: {result}"
    );
    // Parse a value
    let a_val: f64 = result
      .split("a -> ")
      .nth(1)
      .unwrap()
      .split(',')
      .next()
      .unwrap()
      .trim()
      .parse()
      .unwrap();
    assert!((a_val - 1.0).abs() < 0.001, "Expected a ≈ 1.0, got {a_val}");
  }

  #[test]
  fn simple_linear() {
    // Fit a*x to data {1,2,3} (x=1,2,3)
    let result = interpret("FindFit[{1,4,9}, a*x^2, {a}, x]").unwrap();
    assert!(
      result.contains("a -> 1."),
      "Expected a -> 1., got: {result}"
    );
  }

  #[test]
  fn exponential_model() {
    let result = interpret(
      "FindFit[{{0,1},{1,2.7},{2,7.4},{3,20.1}}, a*E^(b*x), {a,b}, x]",
    )
    .unwrap();
    // a ≈ 1, b ≈ 1
    assert!(result.contains("a -> "), "Expected a rule, got: {result}");
    assert!(result.contains("b -> "), "Expected b rule, got: {result}");
  }
}

mod lu_decomposition {
  use super::*;

  // Wolfram 15 returns the separate L and U factors and the row permutation as
  // structured-array objects, followed by the ∞-norm condition number.

  #[test]
  fn basic_2x2() {
    assert_eq!(
      interpret("LUDecomposition[{{1, 2}, {3, 4}}]").unwrap(),
      "{LowerTriangularMatrix[StructuredArray`StructuredData[{2, 2}, \
       {{1, 0}, {3, 1}}]], UpperTriangularMatrix[StructuredArray`\
       StructuredData[{2, 2}, {{1, 2}, {0, -2}}]], \
       PermutationMatrix[StructuredArray`StructuredData[{2, 2}, \
       {Cycles[{}], Infinity}]], 0}"
    );
  }

  #[test]
  fn basic_3x3() {
    assert_eq!(
      interpret("LUDecomposition[{{1, 2, 3}, {4, 5, 6}, {7, 8, 10}}]").unwrap(),
      "{LowerTriangularMatrix[StructuredArray`StructuredData[{3, 3}, \
       {{1, 0, 0}, {4, 1, 0}, {7, 2, 1}}]], \
       UpperTriangularMatrix[StructuredArray`StructuredData[{3, 3}, \
       {{1, 2, 3}, {0, -3, -6}, {0, 0, 1}}]], \
       PermutationMatrix[StructuredArray`StructuredData[{3, 3}, \
       {Cycles[{}], Infinity}]], 0}"
    );
  }

  #[test]
  fn with_pivoting() {
    assert_eq!(
      interpret("LUDecomposition[{{0, 1}, {1, 0}}]").unwrap(),
      "{LowerTriangularMatrix[StructuredArray`StructuredData[{2, 2}, \
       {{1, 0}, {0, 1}}]], UpperTriangularMatrix[StructuredArray`\
       StructuredData[{2, 2}, {{1, 0}, {0, 1}}]], \
       PermutationMatrix[StructuredArray`StructuredData[{2, 2}, \
       {Cycles[{{1, 2}}], Infinity}]], 0}"
    );
  }

  // A machine matrix uses magnitude-based partial pivoting and reports the
  // ∞-norm condition number ‖A‖∞·‖A⁻¹‖∞ = 4·0.8 = 3.2 as the last element.
  #[test]
  fn numeric_pivoting_and_condition_number() {
    assert_eq!(
      interpret("LUDecomposition[{{1., 3.}, {2., 1.}}]").unwrap(),
      "{LowerTriangularMatrix[StructuredArray`StructuredData[{2, 2}, \
       {{1., 0.}, {0.5, 1.}}]], UpperTriangularMatrix[StructuredArray`\
       StructuredData[{2, 2}, {{2., 1.}, {0., 2.5}}]], \
       PermutationMatrix[StructuredArray`StructuredData[{2, 2}, \
       {Cycles[{{1, 2}}], Infinity}]], 3.2}"
    );
  }

  #[test]
  fn symbolic() {
    assert_eq!(
      interpret("LUDecomposition[{{a, b}, {c, d}}]").unwrap(),
      "{LowerTriangularMatrix[StructuredArray`StructuredData[{2, 2}, \
       {{1, 0}, {c/a, 1}}]], UpperTriangularMatrix[StructuredArray`\
       StructuredData[{2, 2}, {{a, b}, {0, -((b*c)/a) + d}}]], \
       PermutationMatrix[StructuredArray`StructuredData[{2, 2}, \
       {Cycles[{}], Infinity}]], 0}"
    );
  }

  #[test]
  fn identity() {
    assert_eq!(
      interpret("LUDecomposition[{{1, 0}, {0, 1}}]").unwrap(),
      "{LowerTriangularMatrix[StructuredArray`StructuredData[{2, 2}, \
       {{1, 0}, {0, 1}}]], UpperTriangularMatrix[StructuredArray`\
       StructuredData[{2, 2}, {{1, 0}, {0, 1}}]], \
       PermutationMatrix[StructuredArray`StructuredData[{2, 2}, \
       {Cycles[{}], Infinity}]], 0}"
    );
  }

  // Exact matrices pivot to the entry of smallest non-zero magnitude in the
  // column (here |-2| < |3|), matching Wolfram's exact-arithmetic strategy.
  #[test]
  fn exact_smallest_magnitude_pivoting() {
    assert_eq!(
      interpret("LUDecomposition[{{3, 1}, {-2, 5}}]").unwrap(),
      "{LowerTriangularMatrix[StructuredArray`StructuredData[{2, 2}, \
       {{1, 0}, {-3/2, 1}}]], UpperTriangularMatrix[StructuredArray`\
       StructuredData[{2, 2}, {{-2, 5}, {0, 17/2}}]], \
       PermutationMatrix[StructuredArray`StructuredData[{2, 2}, \
       {Cycles[{{1, 2}}], Infinity}]], 0}"
    );
  }

  // Equal magnitudes keep the earlier row (no gratuitous permutation).
  #[test]
  fn exact_pivot_tie_keeps_first_row() {
    assert_eq!(
      interpret("LUDecomposition[{{-2, 1}, {2, 3}}]").unwrap(),
      "{LowerTriangularMatrix[StructuredArray`StructuredData[{2, 2}, \
       {{1, 0}, {-1, 1}}]], UpperTriangularMatrix[StructuredArray`\
       StructuredData[{2, 2}, {{-2, 1}, {0, 4}}]], \
       PermutationMatrix[StructuredArray`StructuredData[{2, 2}, \
       {Cycles[{}], Infinity}]], 0}"
    );
  }

  // A numeric entry is preferred over a symbolic one even when the symbolic
  // entry comes first.
  #[test]
  fn exact_pivot_prefers_numeric_over_symbolic() {
    assert_eq!(
      interpret("LUDecomposition[{{x, 1}, {2, 3}}]").unwrap(),
      "{LowerTriangularMatrix[StructuredArray`StructuredData[{2, 2}, \
       {{1, 0}, {x/2, 1}}]], UpperTriangularMatrix[StructuredArray`\
       StructuredData[{2, 2}, {{2, 3}, {0, 1 - (3*x)/2}}]], \
       PermutationMatrix[StructuredArray`StructuredData[{2, 2}, \
       {Cycles[{{1, 2}}], Infinity}]], 0}"
    );
  }

  // Wolfram's classic 4×4 documentation example: pivots are 1 (row 2),
  // 2 (row 3), and 33 (row 4), giving row order {2, 3, 4, 1}.
  #[test]
  fn classic_4x4_pivot_order() {
    assert_eq!(
      interpret(
        "LUDecomposition[{{11, 9, 24, 2}, {1, 5, 2, 6}, {3, 17, 18, 1}, \
         {2, 5, 7, 1}}]"
      )
      .unwrap(),
      "{LowerTriangularMatrix[StructuredArray`StructuredData[{4, 4}, \
       {{1, 0, 0, 0}, {3, 1, 0, 0}, {2, -5/2, 1, 0}, \
       {11, -23, 278/33, 1}}]], \
       UpperTriangularMatrix[StructuredArray`StructuredData[{4, 4}, \
       {{1, 5, 2, 6}, {0, 2, 12, -17}, {0, 0, 33, -107/2}, \
       {0, 0, 0, -142/33}}]], \
       PermutationMatrix[StructuredArray`StructuredData[{4, 4}, \
       {Cycles[{{1, 2, 3, 4}}], Infinity}]], 0}"
    );
  }

  // Normal expands the structured L/U wrappers to their dense lists.
  #[test]
  fn normal_expands_triangular_factors() {
    assert_eq!(
      interpret("Normal[Part[LUDecomposition[{{1, 2}, {3, 4}}], 1]]").unwrap(),
      "{{1, 0}, {3, 1}}"
    );
    assert_eq!(
      interpret("Normal[Part[LUDecomposition[{{1, 2}, {3, 4}}], 2]]").unwrap(),
      "{{1, 2}, {0, -2}}"
    );
  }

  // Normal expands the PermutationMatrix wrapper: Cycles[{{1, 2, 3, 4}}]
  // means row i of the dense form has its 1 in column π(i).
  #[test]
  fn normal_expands_permutation_matrix() {
    assert_eq!(
      interpret(
        "Normal[Part[LUDecomposition[{{11, 9, 24, 2}, {1, 5, 2, 6}, \
         {3, 17, 18, 1}, {2, 5, 7, 1}}], 3]]"
      )
      .unwrap(),
      "{{0, 1, 0, 0}, {0, 0, 1, 0}, {0, 0, 0, 1}, {1, 0, 0, 0}}"
    );
    assert_eq!(
      interpret(
        "Normal[PermutationMatrix[StructuredArray`StructuredData[{3, 3}, \
         {Cycles[{{1, 2}}], Infinity}]]]"
      )
      .unwrap(),
      "{{0, 1, 0}, {1, 0, 0}, {0, 0, 1}}"
    );
  }

  // Dot densifies the structured factors, so l . u reconstructs the row-
  // permuted input directly.
  #[test]
  fn dot_on_structured_factors() {
    assert_eq!(
      interpret(
        "Part[LUDecomposition[{{11, 9, 24, 2}, {1, 5, 2, 6}, \
         {3, 17, 18, 1}, {2, 5, 7, 1}}], 1] . \
         Part[LUDecomposition[{{11, 9, 24, 2}, {1, 5, 2, 6}, \
         {3, 17, 18, 1}, {2, 5, 7, 1}}], 2]"
      )
      .unwrap(),
      "{{1, 5, 2, 6}, {3, 17, 18, 1}, {2, 5, 7, 1}, {11, 9, 24, 2}}"
    );
  }
}

mod vector_angle {
  use super::*;

  #[test]
  fn orthogonal_2d() {
    assert_eq!(interpret("VectorAngle[{1, 0}, {0, 1}]").unwrap(), "Pi/2");
  }

  // Complex vectors use u.Conjugate[v]: the plain dot product previously
  // made {1, I} and {1, -I} come out "parallel" (angle 0 instead of
  // Pi/2). A genuinely complex cosine stays symbolic, exactly like
  // wolframscript. All outputs verified against wolframscript 15.0.
  #[test]
  fn complex_vectors_conjugate() {
    assert_eq!(interpret("VectorAngle[{1, I}, {1, -I}]").unwrap(), "Pi/2");
    assert_eq!(interpret("VectorAngle[{1, I}, {I, 1}]").unwrap(), "Pi/2");
    assert_eq!(
      interpret("VectorAngle[{1, 0}, {I, 0}]").unwrap(),
      "ArcCos[-I]"
    );
    assert_eq!(
      interpret("VectorAngle[{I, 0}, {1, 0}]").unwrap(),
      "ArcCos[I]"
    );
  }

  #[test]
  fn parallel_2d() {
    assert_eq!(interpret("VectorAngle[{1, 1}, {1, 1}]").unwrap(), "0");
  }

  #[test]
  fn antiparallel_2d() {
    assert_eq!(interpret("VectorAngle[{3, 4}, {-3, -4}]").unwrap(), "Pi");
  }

  #[test]
  fn pi_over_4() {
    assert_eq!(interpret("VectorAngle[{1, 1}, {1, 0}]").unwrap(), "Pi/4");
  }

  #[test]
  fn orthogonal_3d() {
    assert_eq!(
      interpret("VectorAngle[{1, 0, 0}, {0, 1, 0}]").unwrap(),
      "Pi/2"
    );
  }

  #[test]
  fn perpendicular_2d() {
    assert_eq!(interpret("VectorAngle[{1, 2}, {-2, 1}]").unwrap(), "Pi/2");
  }

  #[test]
  fn numeric_3d() {
    // VectorAngle[{1,2,3},{4,5,6}] = ArcCos[32/(Sqrt[14]*Sqrt[77])]
    let result = interpret("N[VectorAngle[{1, 2, 3}, {4, 5, 6}]]").unwrap();
    let val: f64 = result.parse().unwrap();
    assert!((val - 0.2257261285527342).abs() < 1e-10);
  }

  #[test]
  fn numeric_float_input() {
    let result = interpret("VectorAngle[{1.0, 0}, {0, 1.0}]").unwrap();
    let val: f64 = result.parse().unwrap();
    assert!((val - std::f64::consts::FRAC_PI_2).abs() < 1e-10);
  }

  #[test]
  fn zero_vector_indeterminate() {
    assert_eq!(
      interpret("VectorAngle[{0, 0}, {1, 0}]").unwrap(),
      "Indeterminate"
    );
  }

  #[test]
  fn different_lengths_unevaluated() {
    assert_eq!(
      interpret("VectorAngle[{1, 2}, {3, 4, 5}]").unwrap(),
      "VectorAngle[{1, 2}, {3, 4, 5}]"
    );
  }

  #[test]
  fn non_list_args_unevaluated() {
    assert_eq!(interpret("VectorAngle[x, y]").unwrap(), "VectorAngle[x, y]");
  }

  #[test]
  fn one_d_vectors() {
    assert_eq!(interpret("VectorAngle[{1}, {2}]").unwrap(), "0");
  }
}

mod solid_angle {
  use super::*;

  // The positive octant of 3-space is one eighth of the sphere: 4 Pi / 8.
  #[test]
  fn octant() {
    assert_eq!(
      interpret("SolidAngle[{0, 0, 0}, {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}]")
        .unwrap(),
      "Pi/2"
    );
    // Scale-invariant: the same cone with stretched edges.
    assert_eq!(
      interpret("SolidAngle[{0, 0, 0}, {{2, 0, 0}, {0, 3, 0}, {0, 0, 5}}]")
        .unwrap(),
      "Pi/2"
    );
  }

  // The u_i are points relative to p, so translating p and the u_i together
  // leaves the angle unchanged.
  #[test]
  fn translation_invariant() {
    assert_eq!(
      interpret("SolidAngle[{1, 1, 1}, {{2, 1, 1}, {1, 2, 1}, {1, 1, 2}}]")
        .unwrap(),
      "Pi/2"
    );
  }

  // In 2-D the two-vector form is the ordinary planar angle.
  #[test]
  fn planar_angle_2d() {
    assert_eq!(
      interpret("SolidAngle[{0, 0}, {{1, 0}, {0, 1}}]").unwrap(),
      "Pi/2"
    );
    assert_eq!(
      interpret("SolidAngle[{0, 0}, {{1, 0}, {1, 1}}]").unwrap(),
      "Pi/4"
    );
  }

  // Fewer vectors than the ambient dimension span a degenerate (zero-measure)
  // cone.
  #[test]
  fn degenerate_low_dimensional() {
    assert_eq!(
      interpret("SolidAngle[{0, 0, 0}, {{1, 0, 0}, {0, 1, 0}}]").unwrap(),
      "0"
    );
  }

  // General trihedral angle (Van Oosterom–Strackee); checked numerically to
  // avoid the symbolic-form and last-ULP divergences.
  #[test]
  fn general_trihedral_numeric() {
    let v: f64 =
      interpret("N[SolidAngle[{0, 0, 0}, {{1, 0, 0}, {0, 1, 0}, {1, 1, 1}}]]")
        .unwrap()
        .parse()
        .unwrap();
    // The exact value is Pi/6.
    assert!((v - std::f64::consts::FRAC_PI_6).abs() < 1e-12);
    // A wide angle (> Pi) exercises the negative-denominator branch.
    let w: f64 = interpret(
      "N[SolidAngle[{0, 0, 0}, {{1, 0, 0}, {-1, 2, 0}, {-1, -2, 1}}]]",
    )
    .unwrap()
    .parse()
    .unwrap();
    assert!((w - 4.81131758220984).abs() < 1e-11);
  }

  #[test]
  fn symbolic_unevaluated() {
    assert_eq!(
      interpret("SolidAngle[p, {u, v}]").unwrap(),
      "SolidAngle[p, {u, v}]"
    );
  }
}

mod vector_order {
  use super::*;

  // VectorGreater[{u, v}] is the element-wise strict comparison, And-reduced.
  #[test]
  fn pairwise() {
    assert_eq!(
      interpret("VectorGreater[{{2, 3}, {1, 2}}]").unwrap(),
      "True"
    );
    // One failing component makes the whole comparison False.
    assert_eq!(
      interpret("VectorGreater[{{2, 3}, {1, 5}}]").unwrap(),
      "False"
    );
    // Strict comparison: equal components are not greater.
    assert_eq!(
      interpret("VectorGreater[{{2, 3}, {2, 3}}]").unwrap(),
      "False"
    );
    assert_eq!(
      interpret("VectorGreaterEqual[{{2, 2}, {1, 2}}]").unwrap(),
      "True"
    );
    assert_eq!(interpret("VectorLess[{{1, 2}, {3, 4}}]").unwrap(), "True");
    assert_eq!(
      interpret("VectorLessEqual[{{1, 2}, {1, 3}}]").unwrap(),
      "True"
    );
  }

  // More than two vectors chains the comparison v1 > v2 > ... > vn.
  #[test]
  fn chained() {
    assert_eq!(
      interpret("VectorGreater[{{3, 4}, {2, 3}, {1, 2}}]").unwrap(),
      "True"
    );
    assert_eq!(
      interpret("VectorGreater[{{3, 4}, {2, 5}, {1, 2}}]").unwrap(),
      "False"
    );
  }

  // Symbolic comparisons stay unevaluated; mismatched lengths are False.
  #[test]
  fn symbolic_and_mismatched() {
    assert_eq!(
      interpret("VectorGreater[{{a, b}, {c, d}}]").unwrap(),
      "VectorGreater[{{a, b}, {c, d}}]"
    );
    assert_eq!(
      interpret("VectorGreater[{{2, 3, 1}, {1, 2}}]").unwrap(),
      "False"
    );
  }
}

mod upper_triangularize {
  use super::*;

  /// A SparseArray is triangularized as the matrix it represents and the
  /// result stays a SparseArray, so arithmetic with the original works.
  #[test]
  fn sparse_array_stays_sparse() {
    assert_eq!(
      interpret(
        "s = SparseArray[{{i_, i_} -> 1, {1, i_} -> 2}, {3, 3}]; \
         u = UpperTriangularize[s, 1]; {Head[u], Normal[u]}"
      )
      .unwrap(),
      "{SparseArray, {{0, 2, 2}, {0, 0, 0}, {0, 0, 0}}}"
    );
  }

  #[test]
  fn sparse_array_difference_keeps_the_band() {
    assert_eq!(
      interpret(
        "s = SparseArray[{{i_, j_} /; j >= i -> i + j}, {3, 3}]; \
         Normal[s - UpperTriangularize[s, 2]]"
      )
      .unwrap(),
      "{{2, 3, 0}, {0, 4, 5}, {0, 0, 6}}"
    );
  }

  #[test]
  fn sparse_array_lower() {
    assert_eq!(
      interpret(
        "s = SparseArray[{{1, 2} -> 5, {2, 1} -> 7, {3, 3} -> 9}, {3, 3}]; \
         l = LowerTriangularize[s]; {Head[l], Normal[l]}"
      )
      .unwrap(),
      "{SparseArray, {{0, 0, 0}, {7, 0, 0}, {0, 0, 9}}}"
    );
  }

  #[test]
  fn basic_3x3() {
    assert_eq!(
      interpret("UpperTriangularize[{{1,2,3},{4,5,6},{7,8,9}}]").unwrap(),
      "{{1, 2, 3}, {0, 5, 6}, {0, 0, 9}}"
    );
  }

  #[test]
  fn with_offset_1() {
    assert_eq!(
      interpret("UpperTriangularize[{{1,2,3},{4,5,6},{7,8,9}}, 1]").unwrap(),
      "{{0, 2, 3}, {0, 0, 6}, {0, 0, 0}}"
    );
  }

  #[test]
  fn with_offset_neg1() {
    assert_eq!(
      interpret("UpperTriangularize[{{1,2,3},{4,5,6},{7,8,9}}, -1]").unwrap(),
      "{{1, 2, 3}, {4, 5, 6}, {0, 8, 9}}"
    );
  }

  #[test]
  fn symbolic_2x2() {
    assert_eq!(
      interpret("UpperTriangularize[{{a,b},{c,d}}]").unwrap(),
      "{{a, b}, {0, d}}"
    );
  }

  #[test]
  fn non_square() {
    assert_eq!(
      interpret("UpperTriangularize[{{1,2},{3,4},{5,6}}]").unwrap(),
      "{{1, 2}, {0, 4}, {0, 0}}"
    );
  }
}

mod lower_triangularize {
  use super::*;

  #[test]
  fn basic_3x3() {
    assert_eq!(
      interpret("LowerTriangularize[{{1,2,3},{4,5,6},{7,8,9}}]").unwrap(),
      "{{1, 0, 0}, {4, 5, 0}, {7, 8, 9}}"
    );
  }

  #[test]
  fn with_offset_1() {
    assert_eq!(
      interpret("LowerTriangularize[{{1,2,3},{4,5,6},{7,8,9}}, 1]").unwrap(),
      "{{1, 2, 0}, {4, 5, 6}, {7, 8, 9}}"
    );
  }

  #[test]
  fn symbolic_2x2() {
    assert_eq!(
      interpret("LowerTriangularize[{{a,b},{c,d}}]").unwrap(),
      "{{a, 0}, {c, d}}"
    );
  }
}

mod nonlinear_model_fit_report {
  use super::*;

  const FIT: &str = "m = NonlinearModelFit[{{-3., -2.1}, {-2., -1.2}, \
    {-1., 0.3}, {0., 0.8}, {1., 2.2}, {2., 2.9}, {3., 4.1}}, \
    a x + b, {a, b}, x];";

  #[test]
  fn anova_table() {
    assert_eq!(
      interpret(&format!(
        "{FIT} t = m[\"ANOVATable\"]; \
         {{t[[1, 1, 1]], t[[1, 1, All, 1]], Round[t[[1, 1, 2 ;;, 3]], 10^-6]}}"
      ))
      .unwrap(),
      "{{, DF, SS, MS}, {, Model, Error, Uncorrected Total, Corrected Total}, \
       {14567/400, 89/400, 916/25, 741/25}}"
    );
  }

  #[test]
  fn prediction_bands() {
    // wolframscript: {2.0673713112528813, 3.0076286887471197} and the
    // mean band's half-width 2.570581835636315*Sqrt[0.006357… + 0.001589…x^2].
    assert_eq!(
      interpret(&format!(
        "{FIT} {{Round[m[\"SinglePredictionBands\", ConfidenceLevel -> 0.9] \
         /. x -> 1.5, 10^-9], \
         Round[(m[\"MeanPredictionBands\"] /. x -> 0) - 1., 10^-9]}}"
      ))
      .unwrap(),
      "{{2067371311/1000000000, 3007628689/1000000000}, \
       {-102478421/500000000, 102478421/500000000}}"
    );
  }

  #[test]
  fn bands_of_a_model_with_unidentifiable_parameters() {
    // Exp[a x/(b + c x)] depends only on the parameters' ratios, so
    // Transpose[J] . J is singular and the covariance is its pseudo-inverse
    // and the bands are the same whichever point of the optimal line the
    // fit lands on (values from wolframscript).
    assert_eq!(
      interpret(
        "data = {{5.0, 0.6}, {1.5, 0.7}, {9.2, 0.75}, {13.1, 1.05}, \
         {3.3, 0.4}, {7.7, 0.95}, {11.4, 0.6}, {2.2, 1.1}, {14.6, 0.9}, \
         {6.1, 0.55}, {4.4, 1.0}, {8.8, 0.7}}; \
         m = NonlinearModelFit[data, Exp[a x/(b + c x)], {a, b, c}, x]; \
         Max[Abs[(m[\"MeanPredictionBands\"] /. x -> 5.) - \
         {0.6138477443873206, 0.9371535816765458}]] < 10^-8"
      )
      .unwrap(),
      "True"
    );
  }

  #[test]
  fn parameter_confidence_region_and_level() {
    // wolframscript: radii {0.2712315876194963, 0.13561579380974811}, and
    // {0.10077592551722225, 0.05038796275861111} at ConfidenceLevel -> 0.5.
    assert_eq!(
      interpret(&format!(
        "{FIT} {{Round[m[\"ParameterConfidenceRegion\"][[2]], 10^-8], \
         Round[m[\"ParameterConfidenceRegion\", ConfidenceLevel -> 0.5][[2]], \
         10^-8], Round[m[\"ParameterConfidenceRegion\"][[1]], 10^-8]}}"
      ))
      .unwrap(),
      "{{27123159/100000000, 13561579/100000000}, \
       {10077593/100000000, 1259699/25000000}, {41/40, 1}}"
    );
  }
}

mod generalized_linear_model_fit {
  use super::*;

  #[test]
  fn gaussian_matches_linear_model_fit() {
    assert_eq!(
      interpret(
        "GeneralizedLinearModelFit[{{0, 1}, {1, 0}, {3, 2}, {5, 4}}, x, x, ExponentialFamily -> \"Gaussian\"][2.3] == LinearModelFit[{{0, 1}, {1, 0}, {3, 2}, {5, 4}}, x, x][2.3]"
      )
      .unwrap(),
      "True"
    );
  }

  const RESIDUAL_DATA: &str = "data = {{1., 2, 3}, {2., 1, 5}, {3., 4, 9}, \
    {4., 2, 7}, {5., 5, 14}, {6., 3, 11}, {2.5, 3.5, 8}};";

  #[test]
  fn pearson_residuals_are_unscaled() {
    // (y - mu)/Sqrt[V[mu]] for each family's variance function.
    for (family, variance) in [
      ("Gaussian", "1"),
      ("Poisson", "mu"),
      ("Gamma", "mu^2"),
      ("InverseGaussian", "mu^3"),
    ] {
      assert_eq!(
        interpret(&format!(
          "{RESIDUAL_DATA} g = GeneralizedLinearModelFit[data, {{x, y}}, \
           {{x, y}}, ExponentialFamily -> \"{family}\"]; \
           mu = g[\"PredictedResponse\"]; \
           Max[Abs[g[\"PearsonResiduals\"] - \
           (data[[All, 3]] - mu)/Sqrt[{variance}]]] < 10^-12"
        ))
        .unwrap(),
        "True",
        "{family}"
      );
    }
  }

  #[test]
  fn anscombe_residuals_match_wolframscript() {
    // Values from wolframscript, whose iteration stops ~1e-8 short of the
    // estimate (see conformance_gaps.md).
    for (family, first, last) in [
      ("Gaussian", -0.893665158371042, 0.05429864253393557),
      ("Poisson", -0.6856412645356069, 0.26498271880151486),
      ("Gamma", -0.4231981631948507, 0.17634383655877794),
      ("InverseGaussian", -0.22883746873683727, 0.08932988554395493),
    ] {
      assert_eq!(
        interpret(&format!(
          "{RESIDUAL_DATA} r = GeneralizedLinearModelFit[data, {{x, y}}, \
           {{x, y}}, ExponentialFamily -> \"{family}\"][\"AnscombeResiduals\"]; \
           Abs[First[r] - ({first})] + Abs[Last[r] - ({last})] < 10^-6"
        ))
        .unwrap(),
        "True",
        "{family}"
      );
    }
    // The binomial transform is the incomplete Beta[z, 2/3, 2/3].
    assert_eq!(
      interpret(
        "r = GeneralizedLinearModelFit[{{1., 0}, {2., 0}, {3., 1}, {4., 0}, \
         {5., 1}, {6., 1}, {2.5, 1}, {3.5, 0}}, x, x, \
         ExponentialFamily -> \"Binomial\"][\"AnscombeResiduals\"]; \
         Abs[First[r] + 0.5617102938348386] + Abs[Last[r] + 1.3586954954507118] \
         < 10^-6"
      )
      .unwrap(),
      "True"
    );
  }

  #[test]
  fn gaussian_family_is_a_generalized_linear_model() {
    // Not a LinearModelFit: it has the deviance properties and no RSquared.
    assert_eq!(
      interpret(&format!(
        "{RESIDUAL_DATA} g = GeneralizedLinearModelFit[data, {{x, y}}, {{x, y}}]; \
         Max[Abs[g[{{\"ResidualDeviance\", \"LogLikelihood\", \
         \"EstimatedDispersion\"}}] - \
         {{3.9040723981900434, -8.34761021400346, 0.9760180995475108}}]] \
         < 10^-9"
      ))
      .unwrap(),
      "True"
    );
    assert_eq!(
      interpret(&format!(
        "{RESIDUAL_DATA} Quiet[Head[Head[GeneralizedLinearModelFit[data, {{x, y}}, \
         {{x, y}}][\"RSquared\"]]]]"
      ))
      .unwrap(),
      "FittedModel"
    );
  }

  #[test]
  fn parameter_statistics_are_z_tests() {
    // wolframscript: errors {1.0256606111163447, 0.2633192594765787,
    // 0.33689871968136914}, z {-0.28322988560551043, 4.627660121106638,
    // 4.401338869042472}; region radii {5.0728958849046775,
    // 1.7544635852306543, 0.36996278004650185}.
    assert_eq!(
      interpret(&format!(
        "{RESIDUAL_DATA} g = GeneralizedLinearModelFit[data, {{x, y}}, {{x, y}}]; \
         {{Round[g[\"ParameterErrors\"], 10^-9], \
          Round[g[\"ParameterZStatistics\"], 10^-9], \
          Round[g[\"ParameterConfidenceRegion\"][[2]], 10^-9]}}"
      ))
      .unwrap(),
      interpret(
        "{Round[{1.0256606111163447, 0.2633192594765787, 0.33689871968136914}, \
         10^-9], Round[{-0.28322988560551043, 4.627660121106638, \
         4.401338869042472}, 10^-9], Round[{5.0728958849046775, \
         1.7544635852306543, 0.36996278004650185}, 10^-9]}"
      )
      .unwrap()
    );
  }

  #[test]
  fn coordinates_must_match_the_variables() {
    clear_state();
    let r = woxi::interpret_with_stdout(
      "GeneralizedLinearModelFit[{{1., 2, 3}, {2., 1, 5}}, x, x]",
    )
    .unwrap();
    assert!(r.warnings.iter().any(|w| w.contains(
      "GeneralizedLinearModelFit::fitc: The number of coordinates (2) is \
       not equal to the number of variables (1)."
    )));
  }

  #[test]
  fn default_family_evaluates_at_point() {
    assert_eq!(
      interpret("GeneralizedLinearModelFit[{{1, 2}, {2, 4}, {3, 6}}, x, x][4]")
        .unwrap(),
      "8."
    );
  }
}

mod linear_model_fit {
  use super::*;

  #[test]
  fn non_numeric_basis_emits_desmat() {
    for code in [
      "LinearModelFit[{1, 2, 3}, x, y]",
      "LinearModelFit[{{1, 2}, {2, 3}, {3, 5}}, {x, z}, x]",
    ] {
      let result = interpret_with_stdout(code).unwrap();
      assert_eq!(result.result, code);
      assert_eq!(
        result.warnings,
        vec![
          "LinearModelFit::desmat: Unable to construct a numeric design matrix. Nominal variables may need to be specified, or non-numeric entries for numeric variables may need to be replaced."
        ]
      );
    }
  }

  #[test]
  fn normal_returns_fitted_expression() {
    let result = interpret(
      "lm = LinearModelFit[{{0, 1}, {1, 0}, {3, 2}, {5, 4}}, x, x]; Normal[lm]",
    )
    .unwrap();
    // Should return something like 0.186... + 0.694...*x
    assert!(result.contains('+'));
    assert!(result.contains('x'));
  }

  #[test]
  fn evaluate_at_point() {
    let result = interpret(
      "lm = LinearModelFit[{{0, 1}, {1, 0}, {3, 2}, {5, 4}}, x, x]; lm[2.3]",
    )
    .unwrap();
    let val: f64 = result.parse().unwrap();
    assert!((val - 1.7847457627118644).abs() < 1e-10);
  }

  #[test]
  fn best_fit_parameters() {
    let result = interpret(
      "lm = LinearModelFit[{{0, 1}, {1, 0}, {3, 2}, {5, 4}}, x, x]; lm[\"BestFitParameters\"]",
    )
    .unwrap();
    assert!(result.starts_with('{'));
    assert!(result.contains("0.186"));
    assert!(result.contains("0.694"));
  }

  #[test]
  fn fit_residuals() {
    let result = interpret(
      "lm = LinearModelFit[{{0, 1}, {1, 0}, {3, 2}, {5, 4}}, x, x]; lm[\"FitResiduals\"]",
    )
    .unwrap();
    assert!(result.starts_with('{'));
    assert!(result.contains("0.813"));
    assert!(result.contains("-0.881"));
  }

  #[test]
  fn r_squared() {
    let result = interpret(
      "lm = LinearModelFit[{{0, 1}, {1, 0}, {3, 2}, {5, 4}}, x, x]; lm[\"RSquared\"]",
    )
    .unwrap();
    let val: f64 = result.parse().unwrap();
    assert!((val - 0.814043583535109).abs() < 1e-10);
  }

  // `fit[{prop1, prop2, ...}]` looks up several properties at once and
  // returns them as a list, the same as querying each one individually.
  #[test]
  fn multiple_properties_at_once() {
    let result = interpret(
      "lm = LinearModelFit[{{0, 1}, {1, 0}, {3, 2}, {5, 4}}, x, x]; \
       lm[{\"RSquared\", \"AdjustedRSquared\"}]",
    )
    .unwrap();
    let parts: Vec<f64> = result
      .trim_start_matches('{')
      .trim_end_matches('}')
      .split(',')
      .map(|s| s.trim().parse().unwrap())
      .collect();
    assert_eq!(parts.len(), 2);
    assert!((parts[0] - 0.814043583535109).abs() < 1e-10);
    let adjusted =
      interpret("lm = LinearModelFit[{{0, 1}, {1, 0}, {3, 2}, {5, 4}}, x, x]; lm[\"AdjustedRSquared\"]")
        .unwrap();
    let adjusted: f64 = adjusted.parse().unwrap();
    assert!((parts[1] - adjusted).abs() < 1e-10);
  }

  // Regression test: `lm["ParameterTableEntries"]` (and its constituent
  // "ParameterErrors"/"ParameterTStatistics"/"ParameterPValues" properties)
  // used to be unimplemented, aborting any Manipulate body that reports a
  // fit's uncertainty this way (e.g. a slope ± standard-error caption) with
  // `FittedModel: unknown property "ParameterTableEntries"`. Expected values
  // cross-checked against an independent OLS computation (`numpy.linalg.lstsq`
  // + `scipy.stats.t.cdf`) on the same `{{0,1},{1,0},{3,2},{5,4}}` fixture
  // used throughout this file.
  #[test]
  fn parameter_errors() {
    let result = interpret(
      "lm = LinearModelFit[{{0, 1}, {1, 0}, {3, 2}, {5, 4}}, x, x]; lm[\"ParameterErrors\"]",
    )
    .unwrap();
    let parts: Vec<f64> = result
      .trim_start_matches('{')
      .trim_end_matches('}')
      .split(',')
      .map(|s| s.trim().parse().unwrap())
      .collect();
    assert!((parts[0] - 0.6947085265057354).abs() < 1e-10);
    assert!((parts[1] - 0.23485434678900033).abs() < 1e-10);
  }

  // Regression test: `NonlinearModelFit` models lacked the ANOVA table
  // properties, so `fit["ANOVATableMeanSquares"]` failed with
  // `FittedModel::elmntav`. Checks internal consistency of the table.
  #[test]
  fn nonlinear_anova_table() {
    let result = interpret(
      "fit = NonlinearModelFit[{{1, 2.1}, {2, 3.9}, {3, 6.2}, {4, 7.8}, {5, 10.1}}, a x + b x^2, {a, b}, x]; \
       ms = fit[\"ANOVATableMeanSquares\"]; ss = fit[\"ANOVATableSumsOfSquares\"]; \
       {Length[ms], fit[\"ANOVATableDegreesOfFreedom\"], \
        Abs[ms[[2]] - ss[[2]]/3] < 10^-10, Abs[ms[[1]] - ss[[1]]/2] < 10^-10, \
        Abs[ss[[2]] - Total[fit[\"FitResiduals\"]^2]] < 10^-10}",
    )
    .unwrap();
    assert_eq!(result, "{2, {2, 3, 5, 4}, True, True, True}");
  }

  #[test]
  fn parameter_t_statistics() {
    let result = interpret(
      "lm = LinearModelFit[{{0, 1}, {1, 0}, {3, 2}, {5, 4}}, x, x]; lm[\"ParameterTStatistics\"]",
    )
    .unwrap();
    let parts: Vec<f64> = result
      .trim_start_matches('{')
      .trim_end_matches('}')
      .split(',')
      .map(|s| s.trim().parse().unwrap())
      .collect();
    assert!((parts[0] - 0.2683725200608469).abs() < 1e-10);
    assert!((parts[1] - 2.9589201295968315).abs() < 1e-10);
  }

  #[test]
  fn parameter_p_values() {
    let result = interpret(
      "lm = LinearModelFit[{{0, 1}, {1, 0}, {3, 2}, {5, 4}}, x, x]; lm[\"ParameterPValues\"]",
    )
    .unwrap();
    let parts: Vec<f64> = result
      .trim_start_matches('{')
      .trim_end_matches('}')
      .split(',')
      .map(|s| s.trim().parse().unwrap())
      .collect();
    assert!((parts[0] - 0.8135593220338979).abs() < 1e-10);
    assert!((parts[1] - 0.09775636132189414).abs() < 1e-10);
  }

  // Regression test: `lm["ANOVATableEntries"]` (and its constituent
  // properties) used to be unimplemented, aborting any Manipulate body that
  // tests a fit's overall significance with it. Expected values: for a
  // single-predictor fit the overall F-test equals the slope's squared
  // t-test, so its p-value is the slope's "ParameterPValues" entry.
  #[test]
  fn anova_table_entries() {
    assert_eq!(
      interpret(
        "lm = LinearModelFit[{{0, 1}, {1, 0}, {3, 2}, {5, 4}}, x, x]; \
         {lm[\"ANOVATableDegreesOfFreedom\"], Length[lm[\"ANOVATableEntries\"]], \
         Map[Length, lm[\"ANOVATableEntries\"]]}"
      )
      .unwrap(),
      "{{1, 2, 3}, 3, {5, 3, 2}}"
    );
    assert_eq!(
      interpret(
        "lm = LinearModelFit[{{0, 1}, {1, 0}, {3, 2}, {5, 4}}, x, x]; \
         {Abs[lm[\"ANOVATableEntries\"][[1, 5]] - lm[\"ParameterPValues\"][[2]]] < 10^-10, \
         Abs[lm[\"ANOVATableFStatistics\"][[1]] - lm[\"ParameterTStatistics\"][[2]]^2] < 10^-10, \
         Abs[lm[\"ANOVATableSumsOfSquares\"][[1]] / lm[\"ANOVATableSumsOfSquares\"][[3]] - lm[\"RSquared\"]] < 10^-10}"
      )
      .unwrap(),
      "{True, True, True}"
    );
  }

  #[test]
  fn parameter_table_is_a_grid_of_headings_and_entries() {
    // The table is a styled grid: a heading row, then one row per basis
    // function holding its label and the `"ParameterTableEntries"` values.
    assert_eq!(
      interpret(
        "lm = LinearModelFit[{{0, 1}, {1, 0}, {3, 2}, {5, 4}}, x, x]; \
         t = lm[\"ParameterTable\"]; \
         {Head[t], t[[1, 1, 1, 2]], t[[1, 1, 2, 1]], t[[1, 1, 3, 1]], \
          Rest[t[[1, 1, 3]]] == lm[\"ParameterTableEntries\"][[2]]}"
      )
      .unwrap(),
      "{Style, Estimate, 1, x, True}"
    );
  }

  #[test]
  fn report_tables_are_styled_like_wolframscript() {
    assert_eq!(
      interpret(
        "lm = LinearModelFit[{{1, 2.}, {2, 3.5}, {3, 7.}, {4, 8.}}, x, x]; \
         t = lm[\"ANOVATable\"]; \
         {t[[2]], Rest[List @@ t[[1]]], t[[1, 1, 1]], t[[1, 1, 2, 1]], \
          t[[1, 1, 3, 1]], t[[1, 1, 4]]}"
      )
      .unwrap(),
      "{DialogStyle, {Alignment -> {Left, Automatic}, Dividers -> \
       {{2 -> GrayLevel[0.7]}, {2 -> GrayLevel[0.7]}}, Spacings -> \
       {{2 -> 1}, {2 -> 0.75}}}, {, DF, SS, MS, F‐Statistic, P‐Value}, \
       x, Error, {Total, 3, 24.1875}}"
    );
  }

  #[test]
  fn anova_has_a_sequential_row_per_basis_function() {
    // wolframscript: {{1, 34.225, …}, {1, 0.8265625, …}, {2, 1.1484375,
    // 0.57421875}, {4, 36.2}}.
    assert_eq!(
      interpret(
        "lm = LinearModelFit[{{1, 2, 2.}, {2, 1, 3.5}, {3, 5, 7.}, \
         {4, 3, 8.}, {5, 5, 9.}}, {x, y}, {x, y}]; \
         e = lm[\"ANOVATableEntries\"]; \
         {e[[All, 1]], Round[e[[All, 2]], 10^-6], \
          Round[lm[\"ANOVATableFStatistics\"], 10^-6]}"
      )
      .unwrap(),
      "{{1, 1, 2, 4}, {1369/40, 826563/1000000, 1148437/1000000, 181/5}, \
       {59602721/1000000, 44983/31250}}"
    );
    // Without a constant the total is uncentered.
    assert_eq!(
      interpret(
        "LinearModelFit[{{1, 2, 2.}, {2, 1, 3.5}, {3, 5, 7.}, {4, 3, 8.}, \
         {5, 5, 9.}}, {x, y}, {x, y}, IncludeConstantBasis -> False]\
         [\"ANOVATableEntries\"][[All, 1]]"
      )
      .unwrap(),
      "{1, 1, 3, 5}"
    );
  }

  #[test]
  fn parameter_confidence_region_is_an_ellipsoid() {
    // wolframscript: ParameterEllipsoid[{-0.25, 2.15}, {5.840461914996732,
    // 0.7819876082602373}, Eigenvectors[CovarianceMatrix]].
    assert_eq!(
      interpret(
        "lm = LinearModelFit[{{1, 2.}, {2, 3.5}, {3, 7.}, {4, 8.}}, x, x]; \
         r = lm[\"ParameterConfidenceRegion\"]; \
         {Head[r], Round[r[[1]], 10^-9], Round[r[[2]], 10^-9], \
          Round[lm[\"CovarianceMatrix\"], 10^-9]}"
      )
      .unwrap(),
      "{FittedModels`ParameterEllipsoid, {-1/4, 43/20}, \
       {1168092383/200000000, 97748451/125000000}, \
       {{129/160, -43/160}, {-43/160, 43/400}}}"
    );
  }

  #[test]
  fn parameter_table_without_error_degrees_of_freedom() {
    // As in wolframscript: the zero residual variance over zero degrees of
    // freedom is ComplexInfinity, with Power::infy on each query.
    clear_state();
    assert_eq!(
      interpret(
        "lm = LinearModelFit[{{0, Log[200]}, {Log[2], Log[150]}}, x, x]; \
         lm[\"ParameterTableEntries\"][[All, 2 ;;]]"
      )
      .unwrap(),
      "{{ComplexInfinity, 0., 1.}, {ComplexInfinity, 0., 1.}}"
    );
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains("Power::infy")),
      "expected Power::infy, got: {msgs:?}"
    );
  }

  #[test]
  fn linear_prediction_bands() {
    // wolframscript: {2.4351294753053176, 3.664870524694683} at x = 2.
    assert_eq!(
      interpret(
        "l = LinearModelFit[{{-3., -2.1}, {-2., -1.2}, {-1., 0.3}, {0., 0.8}, \
         {1., 2.2}, {2., 2.9}, {3., 4.1}}, x, x]; \
         Round[l[\"SinglePredictionBands\"] /. x -> 2, 10^-12]"
      )
      .unwrap(),
      "{487025895061/200000000000, 732974104939/200000000000}"
    );
  }

  #[test]
  fn argument_messages() {
    for (input, message) in [
      (
        "LinearModelFit[{{1, 2}, {2, 3}}, x, {x, 2}]",
        "LinearModelFit::ivar: {x, 2} is not a valid variable.",
      ),
      (
        "LinearModelFit[{{1, 2}, {2, 3}}, x, 3]",
        "LinearModelFit::ivar: {3} is not a valid variable.",
      ),
      (
        "LinearModelFit[{{1, 2, 3}, {2, 4, 5}}, {x, y}, {x, y, z}]",
        "LinearModelFit::fitc: The number of coordinates (2) is not equal to \
         the number of variables (3).",
      ),
      (
        "LinearModelFit[{{1, Missing[]}, {2, Missing[]}}, x, x]",
        "LinearModelFit::desmat:",
      ),
    ] {
      clear_state();
      let r = woxi::interpret_with_stdout(input).unwrap();
      assert!(
        r.result.starts_with("LinearModelFit["),
        "{input}: {}",
        r.result
      );
      assert!(
        r.warnings.iter().any(|w| w.contains(message)),
        "{input}: {:?}",
        r.warnings
      );
    }
  }

  #[test]
  fn unknown_property_in_a_list_leaves_the_query_unevaluated() {
    assert_eq!(
      interpret(
        "lm = LinearModelFit[{{1, 2.}, {2, 3.5}, {3, 7.}}, x, x]; \
         Head[Head[lm[{\"RSquared\", \"NoSuchProperty\"}]]]"
      )
      .unwrap(),
      "FittedModel"
    );
  }

  #[test]
  fn parameter_table_entries() {
    // Each row is {Estimate, StandardError, TStatistic, PValue} for one
    // basis function (the constant intercept, then `x`), matching
    // `BestFitParameters`' order and values.
    let result = interpret(
      "lm = LinearModelFit[{{0, 1}, {1, 0}, {3, 2}, {5, 4}}, x, x]; lm[\"ParameterTableEntries\"]",
    )
    .unwrap();
    assert!(result.contains("0.18644067796610186"), "got: {result}");
    assert!(result.contains("0.6949152542372881"), "got: {result}");
    // wolframscript: 0.8135593220338982 and 0.0977563613218938.
    assert!(result.contains("0.8135593220338981"), "got: {result}");
    assert!(result.contains("0.09775636132189391"), "got: {result}");
  }

  #[test]
  fn multiple_properties_at_once_includes_parameter_table_entries() {
    // `fit[{prop1, prop2, ...}]` must resolve the new property the same way
    // it resolves the long-standing ones.
    let result = interpret(
      "lm = LinearModelFit[{{0, 1}, {1, 0}, {3, 2}, {5, 4}}, x, x]; \
       lm[{\"RSquared\", \"ParameterTableEntries\"}][[2, 2, 2]]",
    )
    .unwrap();
    let val: f64 = result.parse().unwrap();
    assert!((val - 0.23485434678900033).abs() < 1e-10);
  }

  // A degenerate fit (as many data points as parameters, zero degrees of
  // freedom) has no defined standard error: the property must stay absent
  // rather than divide by zero or panic, same as before this statistic
  // existed.
  #[test]
  fn parameter_table_entries_with_zero_degrees_of_freedom() {
    // Two points, two parameters: the entries exist (wolframscript divides
    // by the zero error degrees of freedom) rather than being FittedModel::
    // elmntav.
    clear_state();
    assert_eq!(
      interpret(
        "e = Quiet[LinearModelFit[{{0, 1}, {1, 0}}, x, x]\
         [\"ParameterTableEntries\"]]; \
         {Dimensions[e], NumericQ[e[[1, 2]]]}"
      )
      .unwrap(),
      "{{2, 4}, False}"
    );
  }

  #[test]
  fn with_basis_list() {
    // LinearModelFit with explicit basis {1, x, x^2}
    let result = interpret(
      "lm = LinearModelFit[{{1, 1}, {2, 4}, {3, 9}}, {1, x, x^2}, x]; Normal[lm]",
    )
    .unwrap();
    assert!(result.contains('x'));
  }

  #[test]
  fn simple_data() {
    // LinearModelFit with y-only data (implicit x = 1, 2, ...)
    let result =
      interpret("lm = LinearModelFit[{1, 2, 3, 4, 5}, x, x]; lm[3]").unwrap();
    let val: f64 = result.parse().unwrap();
    assert!((val - 3.0).abs() < 1e-10);
  }

  // Data that cannot form a numeric design matrix, or no data at all,
  // leaves the call unevaluated with wolframscript's message.
  #[test]
  fn non_numeric_or_empty_data_emits_messages() {
    for (input, tag) in [
      ("LinearModelFit[{{1, b}, {2, c}}, x, x]", "desmat"),
      ("LinearModelFit[{a, 1, 2}, x, x]", "desmat"),
      ("LinearModelFit[{{1, a}, {2, 3}}, x, x]", "desmat"),
      ("LinearModelFit[{}, x, x]", "notdata"),
      ("LinearModelFit[d, x, x]", "notdata"),
    ] {
      let r = woxi::interpret_with_stdout(input).unwrap();
      assert_eq!(r.result, input, "result mismatch for {input}");
      let expected = format!("LinearModelFit::{tag}:");
      assert!(
        r.warnings.iter().any(|w| w.contains(&expected)),
        "expected {tag} for {input}, got {:?}",
        r.warnings
      );
    }
  }

  // A data point holding a `Missing[…]` is left out of the fit; a vector
  // keeps the positions of the remaining responses as their x values.
  #[test]
  fn missing_data_points_are_dropped() {
    assert_eq!(
      interpret(
        "Rationalize[LinearModelFit[{Missing[], 1, 2}, x, x][\"BestFitParameters\"], \
         10^-6]"
      )
      .unwrap(),
      "{-1, 1}"
    );
    assert_eq!(
      interpret(
        "Rationalize[LinearModelFit[{{1, Missing[]}, {2, 3}, {3, 5}, {4, 6}}, x, \
         x][\"BestFitParameters\"], 10^-6]"
      )
      .unwrap(),
      "{1/6, 3/2}"
    );
    // One-element rows are responses too.
    assert_eq!(
      interpret(
        "Rationalize[LinearModelFit[{{1}, {2}}, x, x][\"BestFitParameters\"], 10^-6]"
      )
      .unwrap(),
      "{0, 1}"
    );
  }

  // Variables need not be symbols.
  #[test]
  fn subscripted_variables() {
    assert_eq!(
      interpret(
        "fm = LinearModelFit[{{1, 2, 3}, {2, 3, 5}, {3, 5, 6}, {4, 4, 9}}, \
         {Subscript[x, 1], Subscript[x, 1] Subscript[x, 2]}, \
         {Subscript[x, 1], Subscript[x, 2]}]; \
         {Rationalize[fm[\"BestFitParameters\"], 10^-6], \
         fm[\"IndependentVariables\"], Rationalize[fm[2, 3], 10^-6]}"
      )
      .unwrap(),
      "{{26/107, 341/107, -27/107}, {Subscript[x, 1], Subscript[x, 2]}, 546/107}"
    );
  }

  // A model takes one value per independent variable: a list is not
  // threaded over, and a wrong count is FittedModel::argrx.
  #[test]
  fn fitted_model_application_arity() {
    assert_eq!(
      interpret(
        "fm = LinearModelFit[{{1, 2, 3}, {2, 3, 5}, {3, 5, 6}, {4, 4, 9}}, \
         {x, y}, {x, y}]; Rationalize[fm[2, 3], 10^-6]"
      )
      .unwrap(),
      "175/36"
    );
    let r = woxi::interpret_with_stdout(
      "fm = LinearModelFit[{1, 2, 4}, x, x]; Head[fm[1, 2]] === FittedModel[fm[[1]]]",
    )
    .unwrap();
    assert_eq!(r.result, "True");
    assert!(
      r.warnings.iter().any(|w| w.contains(
        "FittedModel::argrx: FittedModel[\u{2026}] called with 2 arguments; \
         1 arguments are expected."
      )),
      "{:?}",
      r.warnings
    );
    assert_eq!(
      interpret(
        "fm = LinearModelFit[{1, 2, 4}, x, x]; Head[fm[{1, 2}]] === FittedModel[fm[[1]]]"
      )
      .unwrap(),
      "True"
    );
  }

  // FittedModel[<|…|>] is a symbolic constructor object like
  // AssessmentFunction/QuestionObject — querying one of its properties must
  // not be misread as calling an unimplemented builtin named "FittedModel".
  #[test]
  fn property_query_does_not_warn_unimplemented() {
    let r = woxi::interpret_with_stdout(
      "LinearModelFit[{{0, 1}, {1, 0}, {3, 2}, {5, 4}}, x, x][\"RSquared\"]",
    )
    .unwrap();
    assert!(
      !r.warnings.iter().any(|w| w.contains("not yet implemented")),
      "unexpected 'not yet implemented' warning: {:?}",
      r.warnings
    );
  }
}

// NonlinearModelFit fits parameters with FindFit and returns a FittedModel
// whose "BestFitParameters" property is the fitted {a -> …, b -> …} rules (in
// contrast to LinearModelFit's bare values), and which evaluates the fitted
// function. Verified against wolframscript.
mod nonlinear_model_fit {
  use super::*;

  // Several independent variables: each data row is `{x1, …, xn, y}`
  // (ParameterEstimationForAPackedBedReactor fits `model[i, t]`).
  #[test]
  fn several_independent_variables() {
    assert_eq!(
      interpret(
        "fm = NonlinearModelFit[{{1, 1, 2.1}, {1, 2, 3.9}, {2, 3, 6.2}, \
         {2, 1, 1}}, a x + b i, {a, b}, {i, x}]; \
         {Round[10^6 ({a, b} /. fm[\"BestFitParameters\"])], \
          Round[10^6 fm[2, 3]], Round[10^6 fm[\"ParameterErrors\"]], \
          Round[10^6 fm[\"RSquared\"]]}"
      )
      .unwrap(),
      "{{2434483, -637931}, 6027586, {210317, 257584}, 983448}"
    );
    assert_eq!(
      interpret(
        "g[a_?NumericQ][i_, x_] := a x + i; \
         fm = NonlinearModelFit[{{1, 1, 2.1}, {1, 2, 3.9}, {2, 3, 6.2}, \
         {2, 1, 1}}, {g[a][i, x]}, {{a, 1}}, {i, x}]; \
         {Round[10^6 fm[1, 2]], Round[10^6 fm[\"ParameterErrors\"]]}"
      )
      .unwrap(),
      "{3466667, {347797}}"
    );
  }

  // A term that vanishes at every data point (`x^c` with `0 < x < 1` and
  // a growing `c`) has a near-zero Jacobian column. An undamped
  // Gauss-Newton step flung `c` to ~10^8, where the power underflowed with
  // `General::unfl`, so code checking `$MessageList` saw a failed fit. The
  // damped (Levenberg-Marquardt) step keeps `c` finite and the fit quiet,
  // converging the other parameters to the values wolframscript reports.
  #[test]
  fn vanishing_term_keeps_parameter_finite() {
    assert_eq!(
      interpret(
        "fm = NonlinearModelFit[{{0.078, 2.5}, {0.176, 4.7}, {0.33, 7.2}}, \
         {p (x^q + x^r), q < 1}, {{p, 13.}, {q, 0.5}, {r, 2.5}}, x]; \
         {Round[10^6 {p, q} /. fm[\"BestFitParameters\"]], \
          (r > 10 && r < 1000) /. fm[\"BestFitParameters\"], $MessageList}"
      )
      .unwrap(),
      "{{16015275, 716998}, True, {}}"
    );
  }

  // Three points and three parameters: the damped iteration converges to
  // the same exact fit wolframscript finds from these starting values.
  #[test]
  fn exact_three_parameter_fit_from_start_values() {
    assert_eq!(
      interpret(
        "Round[10^6 ({u, v, w} /. FindFit[{{0.33, 7.2}, {0.58, 11.2}, \
         {0.84, 17.2}}, u v w x/((1 - w x) (1 - w x + v w x)), \
         {{u, 5.}, {v, 8.}, {w, 0.9}}, x])]"
      )
      .unwrap(),
      "{8356617, 7222343, 668512}"
    );
  }

  // `{form}` is the model without constraints.
  #[test]
  fn single_element_model_list() {
    assert_eq!(
      interpret(
        "NonlinearModelFit[{{0, 1}, {1, 3}, {2, 5}, {3, 7.1}}, {a x + b}, \
         {a, b}, x][\"BestFitParameters\"]"
      )
      .unwrap(),
      "{a -> 2.03, b -> 0.9800000000000002}"
    );
    assert_eq!(
      interpret(
        "FindFit[{{0, 1}, {1, 3}, {2, 5}, {3, 7.1}}, {a x + b}, {a, b}, x]"
      )
      .unwrap(),
      "{a -> 2.03, b -> 0.9800000000000002}"
    );
  }

  // For a model linear in its parameters the asymptotic statistics must
  // agree with those of LinearModelFit.
  #[test]
  fn parameter_statistics_match_linear_fit() {
    let data = "{{1, 2.1}, {2, 3.9}, {3, 6.2}, {4, 7.8}, {5, 10.4}}";
    for prop in [
      "ParameterErrors",
      "ParameterTStatistics",
      "ParameterPValues",
    ] {
      assert_eq!(
        interpret(&format!(
          "Max[Abs[NonlinearModelFit[{data}, a x + b, {{a, b}}, x][\"{prop}\"] - Reverse[LinearModelFit[{data}, x, x][\"{prop}\"]]]] < 10^-4"
        ))
        .unwrap(),
        "True"
      );
    }
  }

  #[test]
  fn returns_fitted_model() {
    assert_eq!(
      interpret(
        "Head[NonlinearModelFit[{{1, 2}, {2, 5}}, a x + b, {a, b}, x]]"
      )
      .unwrap(),
      "FittedModel"
    );
  }

  #[test]
  fn best_fit_parameters_are_rules() {
    // Data is exactly x^2 + 1, so the fitted parameters are a = 1, b = 1
    // (returned as rules). Rounded to expose the exact values.
    assert_eq!(
      interpret(
        "Round[a /. NonlinearModelFit[{{1, 2}, {2, 5}, {3, 10}}, a x^2 + b, {a, b}, x][\"BestFitParameters\"], 10^-6]"
      )
      .unwrap(),
      "1"
    );
    assert_eq!(
      interpret(
        "Round[b /. NonlinearModelFit[{{1, 2}, {2, 5}, {3, 10}}, a x^2 + b, {a, b}, x][\"BestFitParameters\"], 10^-6]"
      )
      .unwrap(),
      "1"
    );
  }

  #[test]
  fn evaluate_and_normal() {
    // The fitted function 1 + x^2 at x = 4 is 17.
    assert_eq!(
      interpret(
        "Round[NonlinearModelFit[{{1, 2}, {2, 5}, {3, 10}}, a x^2 + b, {a, b}, x][4], 10^-4]"
      )
      .unwrap(),
      "17"
    );
  }

  #[test]
  fn linear_in_parameters() {
    // A model linear in its parameters is fitted by least squares; the slope
    // of {1,4,9} vs {1,2,3} is 4.
    assert_eq!(
      interpret(
        "Round[a /. NonlinearModelFit[{{1, 1}, {2, 4}, {3, 9}}, a x + b, {a, b}, x][\"BestFitParameters\"], 10^-4]"
      )
      .unwrap(),
      "4"
    );
  }

  // `Weights -> {w₁, …}` counts each point wᵢ times in the sum of squares.
  // Verified against wolframscript, which fits `1.096091205211726 +
  // 2.000977198697068 x` to this data with the second point weighted 100×.
  #[test]
  fn weights_option_reweights_the_points() {
    assert_eq!(
      interpret(
        "Round[{a, b} /. NonlinearModelFit[{{0, 1.0}, {1, 3.1}, {2, 4.8}, \
         {3, 7.2}}, a x + b, {a, b}, x, Weights -> {1, 100, 1, 1}][\
         \"BestFitParameters\"], 10^-6]"
      )
      .unwrap(),
      "{2000977/1000000, 1096091/1000000}"
    );
    // Without the weights the ordinary least-squares line is a different one.
    assert_eq!(
      interpret(
        "Round[{a, b} /. NonlinearModelFit[{{0, 1.0}, {1, 3.1}, {2, 4.8}, \
         {3, 7.2}}, a x + b, {a, b}, x][\"BestFitParameters\"], 10^-6]"
      )
      .unwrap(),
      "{203/100, 49/50}"
    );
  }

  // A model given as `{model, cons…}` is fitted subject to those
  // constraints, and the fitted expression is the model alone — the
  // constraints are not part of it.
  #[test]
  fn constraints_bound_the_parameters() {
    let fit = "NonlinearModelFit[Table[{x, 55 Sin[2 Pi x + 1.] + 40}, \
               {x, 0, 1, 0.05}], {a Sin[2 Pi y + b] + c, 20 < a < 30, \
               0 < b < 2 Pi}, {a, b, c}, y]";
    // `a` is pinned to its ceiling: the data wants 55, the constraint
    // allows at most 30.
    assert_eq!(
      interpret(&format!("Round[a /. {fit}[\"BestFitParameters\"], 10^-4]"))
        .unwrap(),
      "30"
    );
    assert_eq!(
      interpret(&format!(
        "With[{{v = b /. {fit}[\"BestFitParameters\"]}}, 0 <= v <= 2 Pi]"
      ))
      .unwrap(),
      "True"
    );
    // The fitted function is the model, with no constraint left in it.
    assert_eq!(interpret(&format!("Head[Normal[{fit}]]")).unwrap(), "Plus");
  }

  // "RSquared"/"AdjustedRSquared" are the same goodness-of-fit properties
  // LinearModelFit reports; NonlinearModelFit must answer them too (a
  // Demonstrations pattern is displaying the fit quality next to a plot).
  #[test]
  fn r_squared_of_an_exact_fit_is_one() {
    assert_eq!(
      interpret(
        "Round[NonlinearModelFit[{{1, 2}, {2, 5}, {3, 10}}, a x^2 + b, \
         {a, b}, x][\"RSquared\"], 10^-6]"
      )
      .unwrap(),
      "1"
    );
    assert_eq!(
      interpret(
        "Round[NonlinearModelFit[{{1, 2}, {2, 5}, {3, 10}}, a x^2 + b, \
         {a, b}, x][\"AdjustedRSquared\"], 10^-6]"
      )
      .unwrap(),
      "1"
    );
  }

  // Nonlinear fits are measured against the corrected total sum of
  // squares Σ (y - ȳ)², even for a model without an intercept, while
  // AdjustedRSquared takes n degrees of freedom for it:
  // R² = 1 - SSE/SST, adj = 1 - (1 - R²) n/(n - p). The third entry is the
  // uncentered ratio 1 - SSE/Σ y², which RSquared is not.
  #[test]
  fn r_squared_uses_the_corrected_total_sum_of_squares() {
    assert_eq!(
      interpret(
        "fm = NonlinearModelFit[{{1, 2.1}, {2, 3.9}, {3, 6.2}, {4, 7.8}}, \
         a x^b, {a, b}, x]; \
         {Round[10^8 fm[\"RSquared\"]], Round[10^8 fm[\"AdjustedRSquared\"]], \
          Round[10^8 (1 - Total[fm[\"FitResiduals\"]^2]/Total[{2.1, 3.9, 6.2, 7.8}^2])]}"
      )
      .unwrap(),
      "{99585194, 99170388, 99934064}"
    );
  }

  // An Oswin-type power model fitted to 21 points of a GAB-type sorption
  // curve: wolframscript 15 shows the centered R² = 0.9964, not the
  // uncentered 0.9988.
  #[test]
  fn r_squared_of_a_power_model_fit_is_centered() {
    assert_eq!(
      interpret(
        "y[x_] := 81 x/((1 - 0.9 x) (1 + 12.6 x)); \
         pts = Table[{x, y[x]}, {x, 0.05, 0.95, 0.045}]; \
         fm = NonlinearModelFit[pts, c (x/(1 - x))^n, {{c, 10.}, {n, 1.}}, x]; \
         {Length[pts], Round[10^4 fm[\"RSquared\"]], \
          Round[10 ({c, n} /. fm[\"BestFitParameters\"])]}"
      )
      .unwrap(),
      "{21, 9964, {106, 5}}"
    );
  }

  #[test]
  fn r_squared_of_a_noisy_fit_is_between_zero_and_one() {
    let r = interpret(
      "NonlinearModelFit[{{1, 2.1}, {2, 3.9}, {3, 6.2}, {4, 7.8}}, \
       a x + b, {a, b}, x][\"RSquared\"]",
    )
    .unwrap();
    let value: f64 = r.parse().unwrap();
    assert!(
      (0.0..=1.0).contains(&value),
      "RSquared should be between 0 and 1, got {value}"
    );
  }

  // FittedModel[<|…|>] is a symbolic constructor object like
  // AssessmentFunction/QuestionObject — querying one of its properties must
  // not be misread as calling an unimplemented builtin named "FittedModel".
  #[test]
  fn property_query_does_not_warn_unimplemented() {
    let r = woxi::interpret_with_stdout(
      "NonlinearModelFit[{{1, 2}, {2, 5}, {3, 10}}, a x^2 + b, {a, b}, x]\
       [\"BestFitParameters\"]",
    )
    .unwrap();
    assert!(
      !r.warnings.iter().any(|w| w.contains("not yet implemented")),
      "unexpected 'not yet implemented' warning: {:?}",
      r.warnings
    );
  }
}

mod translation_transform {
  use super::*;

  #[test]
  fn creates_transformation_function_2d() {
    assert_eq!(
      interpret("TranslationTransform[{1, 2}]").unwrap(),
      "TransformationFunction[{{1, 0, 1}, {0, 1, 2}, {0, 0, 1}}]"
    );
  }

  #[test]
  fn creates_transformation_function_with_symbolic_entries() {
    assert_eq!(
      interpret("TranslationTransform[{x0, y0}]").unwrap(),
      "TransformationFunction[{{1, 0, x0}, {0, 1, y0}, {0, 0, 1}}]"
    );
  }

  #[test]
  fn creates_transformation_function_3d() {
    assert_eq!(
      interpret("TranslationTransform[{1, 2, 3}]").unwrap(),
      "TransformationFunction[{{1, 0, 0, 1}, {0, 1, 0, 2}, {0, 0, 1, 3}, {0, 0, 0, 1}}]"
    );
  }

  #[test]
  fn apply_2d() {
    assert_eq!(
      interpret("TranslationTransform[{1, 2}][{3, 4}]").unwrap(),
      "{4, 6}"
    );
  }

  #[test]
  fn apply_3d() {
    assert_eq!(
      interpret("TranslationTransform[{1, 2, 3}][{0, 0, 0}]").unwrap(),
      "{1, 2, 3}"
    );
  }

  #[test]
  fn apply_symbolic() {
    assert_eq!(
      interpret("TranslationTransform[{a, b}][{x, y}]").unwrap(),
      "{a + x, b + y}"
    );
  }

  #[test]
  fn apply_origin() {
    assert_eq!(
      interpret("TranslationTransform[{5, -3}][{0, 0}]").unwrap(),
      "{5, -3}"
    );
  }
}

mod transformation_function_apply {
  use super::*;

  // A transformation applied to a geometric region maps the region's
  // points, keeping the primitive (so it can still be drawn).
  #[test]
  fn rotation_of_cylinder_rotates_its_axis() {
    assert_eq!(
      interpret(
        "RotationTransform[Pi/2, {1, 0, 0}][Cylinder[{{0, 0, 0}, {0, 0, 1}}, 2]]"
      )
      .unwrap(),
      "Cylinder[{{0, 0, 0}, {0, -1, 0}}, 2]"
    );
  }

  #[test]
  fn nested_rotations_of_cylinder() {
    assert_eq!(
      interpret(
        "RotationTransform[Pi/2, {0, 0, 1}][RotationTransform[Pi/2, {1, 0, 0}][\
         Cylinder[{{0, 0, 0}, {0, 0, 1}}]]]"
      )
      .unwrap(),
      "Cylinder[{{0, 0, 0}, {1, 0, 0}}, 1]"
    );
  }

  #[test]
  fn rotation_of_sphere_moves_its_center() {
    assert_eq!(
      interpret("RotationTransform[Pi/2, {1, 0, 0}][Sphere[{1, 1, 0}]]")
        .unwrap(),
      "Sphere[{1, 0, 1}, 1]"
    );
  }

  #[test]
  fn uniform_scaling_scales_radius_exactly() {
    assert_eq!(
      interpret("ScalingTransform[{2, 2}][Disk[{1, 0}, 1]]").unwrap(),
      "Disk[{2, 0}, 2]"
    );
    assert_eq!(
      interpret("ScalingTransform[{2, 2}][Disk[{1, 0}, r]]").unwrap(),
      "Disk[{2, 0}, 2*Sqrt[r^2]]"
    );
    assert_eq!(
      interpret("TranslationTransform[{1, 1}][Disk[{1, 0}, r]]").unwrap(),
      "Disk[{2, 1}, r]"
    );
  }

  // A ball under anything but a translation is an ellipsoid.
  #[test]
  fn ball_under_a_linear_map_is_an_ellipsoid() {
    assert_eq!(
      interpret("ScalingTransform[{3, 3, 3}][Ball[{1, 0, 0}, r]]").unwrap(),
      "Ellipsoid[{3, 0, 0}, {{9*r^2, 0, 0}, {0, 9*r^2, 0}, {0, 0, 9*r^2}}]"
    );
    assert_eq!(
      interpret("RotationTransform[Pi/2, {0, 0, 1}][Ball[{1, 0, 0}, 1]]")
        .unwrap(),
      "Ellipsoid[{0, 1, 0}, {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}]"
    );
    assert_eq!(
      interpret("TranslationTransform[{1, 1, 1}][Ball[{1, 0, 0}, 1]]").unwrap(),
      "Ball[{2, 1, 1}, 1]"
    );
  }

  #[test]
  fn translation_of_point_primitives() {
    assert_eq!(
      interpret("TranslationTransform[{1, 2}][Line[{{0, 0}, {1, 1}}]]")
        .unwrap(),
      "Line[{{{1, 2}, {2, 3}}}]"
    );
    assert_eq!(
      interpret("RotationTransform[t][Point[{1, 0}]]").unwrap(),
      "Point[{Cos[t], Sin[t]}]"
    );
  }

  // A non-uniform map does not keep a disk round: it is an ellipsoid.
  #[test]
  fn non_uniform_scaling_of_disk_is_an_ellipsoid() {
    assert_eq!(
      interpret("ScalingTransform[{2, 1}][Disk[{1, 0}, 1]]").unwrap(),
      "Ellipsoid[{2, 0}, {{4, 0}, {0, 1}}]"
    );
    assert_eq!(
      interpret("ScalingTransform[{2, 3}][Disk[{1, 0}, {1, 2}]]").unwrap(),
      "Ellipsoid[{2, 0}, {{4, 0}, {0, 36}}]"
    );
    assert_eq!(
      interpret("ShearingTransform[Pi/4, {1, 0}, {0, 1}][Disk[]]").unwrap(),
      "Ellipsoid[{0, 0}, {{2, 1}, {1, 1}}]"
    );
  }

  #[test]
  fn rotation_apply() {
    assert_eq!(
      interpret("RotationTransform[Pi/2][{1, 0}]").unwrap(),
      "{0, 1}"
    );
  }

  #[test]
  fn rotation_apply_diagonal() {
    assert_eq!(
      interpret("RotationTransform[Pi/2][{0, 1}]").unwrap(),
      "{-1, 0}"
    );
  }

  // Two-vector form RotationTransform[{u, v}] (2D): rotation taking the
  // direction of u to the direction of v. Only the directions matter, not
  // the magnitudes.
  #[test]
  fn rotation_two_vectors_quarter_turn() {
    assert_eq!(
      interpret("RotationTransform[{{1, 0}, {0, 1}}][{1, 0}]").unwrap(),
      "{0, 1}"
    );
  }

  #[test]
  fn rotation_two_vectors_diagonal() {
    assert_eq!(
      interpret("RotationTransform[{{1, 0}, {1, 1}}][{1, 0}]").unwrap(),
      "{1/Sqrt[2], 1/Sqrt[2]}"
    );
  }

  #[test]
  fn rotation_two_vectors_ignores_magnitude() {
    // u = {2,0} (dir {1,0}), v = {0,3} (dir {0,1}) → 90° rotation.
    assert_eq!(
      interpret("RotationTransform[{{2, 0}, {0, 3}}][{1, 1}]").unwrap(),
      "{-1, 1}"
    );
  }

  #[test]
  fn rotation_two_vectors_matrix() {
    assert_eq!(
      interpret("TransformationMatrix[RotationTransform[{{1, 0}, {1, 1}}]]")
        .unwrap(),
      "{{1/Sqrt[2], -(1/Sqrt[2]), 0}, {1/Sqrt[2], 1/Sqrt[2], 0}, {0, 0, 1}}"
    );
  }

  // Three-dimensional axis form RotationTransform[theta, axis]: rotation by
  // theta about the axis through the origin.
  #[test]
  fn rotation_3d_axis_through_origin() {
    assert_eq!(
      interpret("RotationTransform[Pi/2, {0, 0, 1}][{1, 0, 0}]").unwrap(),
      "{0, 1, 0}"
    );
  }

  // Three-dimensional axis-through-point form
  // RotationTransform[theta, axis, point]: rotation by theta about the axis
  // through `point`, parallel to `axis`. A half turn around the z-axis
  // through {1, 0, 0} maps {2, 0, 0} to the point directly opposite it
  // across the pivot, {0, 0, 0}.
  #[test]
  fn rotation_3d_axis_through_point_half_turn() {
    assert_eq!(
      interpret("RotationTransform[Pi, {0, 0, 1}, {1, 0, 0}][{2, 0, 0}]")
        .unwrap(),
      "{0, 0, 0}"
    );
  }

  // A quarter turn around the z-axis through {1, 1, 0}: translate the
  // pivot to the origin, rotate {1, 0, 0} -> {0, 1, 0}, translate back.
  #[test]
  fn rotation_3d_axis_through_point_quarter_turn() {
    assert_eq!(
      interpret("RotationTransform[Pi/2, {0, 0, 1}, {1, 1, 0}][{2, 1, 0}]")
        .unwrap(),
      "{1, 2, 0}"
    );
  }

  // Rotating about an axis through the origin ({0, 0, 0}) matches the
  // two-argument form.
  #[test]
  fn rotation_3d_axis_through_origin_point_matches_two_arg_form() {
    assert_eq!(
      interpret(
        "RotationTransform[Pi/2, {0, 0, 1}, {0, 0, 0}][{1, 0, 0}] == \
         RotationTransform[Pi/2, {0, 0, 1}][{1, 0, 0}]"
      )
      .unwrap(),
      "True"
    );
  }

  // A symbolic axis has no canonical closed form (matching the two-argument
  // case), so the expression is left unevaluated rather than producing wrong
  // results. wolframscript does return a matrix here, but only as an
  // unsimplified Gram-Schmidt artifact — see "RotationMatrix /
  // RotationTransform about a symbolic axis" in
  // tests/cli/comparison/mathematica/conformance_gaps.md.
  #[test]
  fn rotation_3d_axis_through_point_symbolic_axis_unevaluated() {
    assert_eq!(
      interpret("RotationTransform[Pi, {0, 0, x}, {1, 0, 0}]").unwrap(),
      "RotationTransform[Pi, {0, 0, x}, {1, 0, 0}]"
    );
  }
}

// TransformationMatrix extracts the homogeneous matrix from a
// TransformationFunction; other arguments stay unevaluated.
mod transformation_matrix {
  use super::*;

  #[test]
  fn from_rotation() {
    assert_eq!(
      interpret("TransformationMatrix[RotationTransform[Pi/2]]").unwrap(),
      "{{0, -1, 0}, {1, 0, 0}, {0, 0, 1}}"
    );
  }

  #[test]
  fn from_scaling() {
    assert_eq!(
      interpret("TransformationMatrix[ScalingTransform[{2, 3}]]").unwrap(),
      "{{2, 0, 0}, {0, 3, 0}, {0, 0, 1}}"
    );
  }

  #[test]
  fn from_translation() {
    assert_eq!(
      interpret("TransformationMatrix[TranslationTransform[{1, 2}]]").unwrap(),
      "{{1, 0, 1}, {0, 1, 2}, {0, 0, 1}}"
    );
  }

  #[test]
  fn from_reflection() {
    assert_eq!(
      interpret("TransformationMatrix[ReflectionTransform[{1, 0}]]").unwrap(),
      "{{-1, 0, 0}, {0, 1, 0}, {0, 0, 1}}"
    );
  }

  #[test]
  fn non_transform_stays_unevaluated() {
    assert_eq!(
      interpret("TransformationMatrix[5]").unwrap(),
      "TransformationMatrix[5]"
    );
    // A plain matrix is not a TransformationFunction.
    assert_eq!(
      interpret("TransformationMatrix[{{1, 2}, {3, 4}}]").unwrap(),
      "TransformationMatrix[{{1, 2}, {3, 4}}]"
    );
  }
}

// ReflectionTransform[v] reflects in the hyperplane through the origin
// perpendicular to v: linear part I - 2 (v⊗v)/(v·v) in a homogeneous matrix.
mod reflection_transform {
  use super::*;

  #[test]
  fn axis_aligned() {
    assert_eq!(
      interpret("ReflectionTransform[{1, 0}]").unwrap(),
      "TransformationFunction[{{-1, 0, 0}, {0, 1, 0}, {0, 0, 1}}]"
    );
    assert_eq!(
      interpret("ReflectionTransform[{0, 1}]").unwrap(),
      "TransformationFunction[{{1, 0, 0}, {0, -1, 0}, {0, 0, 1}}]"
    );
  }

  #[test]
  fn diagonal_vector() {
    assert_eq!(
      interpret("ReflectionTransform[{1, 1}]").unwrap(),
      "TransformationFunction[{{0, -1, 0}, {-1, 0, 0}, {0, 0, 1}}]"
    );
  }

  #[test]
  fn rational_entries() {
    assert_eq!(
      interpret("ReflectionTransform[{3, 4}]").unwrap(),
      "TransformationFunction[{{7/25, -24/25, 0}, {-24/25, -7/25, 0}, {0, 0, 1}}]"
    );
  }

  #[test]
  fn three_dimensional() {
    assert_eq!(
      interpret("ReflectionTransform[{1, 0, 0}]").unwrap(),
      "TransformationFunction[{{-1, 0, 0, 0}, {0, 1, 0, 0}, {0, 0, 1, 0}, {0, 0, 0, 1}}]"
    );
  }

  #[test]
  fn through_point() {
    // Reflection in the hyperplane perpendicular to v through pt.
    assert_eq!(
      interpret("ReflectionTransform[{1, 0}, {2, 3}]").unwrap(),
      "TransformationFunction[{{-1, 0, 4}, {0, 1, 0}, {0, 0, 1}}]"
    );
  }

  #[test]
  fn applied_to_point() {
    assert_eq!(
      interpret("ReflectionTransform[{1, 1}][{2, 3}]").unwrap(),
      "{-3, -2}"
    );
    assert_eq!(
      interpret("ReflectionTransform[{0, 1}][{4, 5}]").unwrap(),
      "{4, -5}"
    );
  }
}

mod tensor_rank {
  use super::*;

  #[test]
  fn scalar() {
    assert_eq!(interpret("TensorRank[42]").unwrap(), "0");
    assert_eq!(interpret("TensorRank[3.14]").unwrap(), "0");
    assert_eq!(interpret("TensorRank[2/3]").unwrap(), "0");
  }

  #[test]
  fn vector() {
    assert_eq!(interpret("TensorRank[{1, 2, 3}]").unwrap(), "1");
    assert_eq!(interpret("TensorRank[{}]").unwrap(), "1");
  }

  #[test]
  fn matrix() {
    assert_eq!(interpret("TensorRank[{{1, 2}, {3, 4}}]").unwrap(), "2");
    assert_eq!(interpret("TensorRank[{{}}]").unwrap(), "2");
  }

  #[test]
  fn higher() {
    assert_eq!(
      interpret("TensorRank[{{{1, 2}, {3, 4}}, {{5, 6}, {7, 8}}}]").unwrap(),
      "3"
    );
  }

  #[test]
  fn symbolic() {
    assert_eq!(interpret("TensorRank[x]").unwrap(), "TensorRank[x]");
    assert_eq!(interpret("TensorRank[f[x]]").unwrap(), "TensorRank[f[x]]");
  }

  #[test]
  fn tensor_contract_single_pair() {
    // TensorContract[T, {{1, 3}}] reduces the rank by 2.
    assert_eq!(
      interpret("TensorRank[TensorContract[T, {{1, 3}}]]").unwrap(),
      "-2 + TensorRank[T]"
    );
  }

  #[test]
  fn tensor_contract_two_pairs() {
    assert_eq!(
      interpret("TensorRank[TensorContract[T, {{1, 3}, {2, 4}}]]").unwrap(),
      "-4 + TensorRank[T]"
    );
  }
}

mod tensor_expand {
  use super::*;

  // The TensorProduct operator renders as U+F3DA (\[TensorProduct]) flanked by
  // single spaces.
  const TP: &str = "\u{f3da}";

  #[test]
  fn tensor_product_left_sum() {
    assert_eq!(
      interpret("TensorExpand[TensorProduct[a + b, c]]").unwrap(),
      format!("a {TP} c + b {TP} c")
    );
  }

  #[test]
  fn tensor_product_both_sums() {
    assert_eq!(
      interpret("TensorExpand[TensorProduct[a + b, c + d]]").unwrap(),
      format!("a {TP} c + a {TP} d + b {TP} c + b {TP} d")
    );
  }

  #[test]
  fn tensor_product_three_factors() {
    assert_eq!(
      interpret("TensorExpand[TensorProduct[a, b, c + d]]").unwrap(),
      format!("a {TP} b {TP} c + a {TP} b {TP} d")
    );
  }

  #[test]
  fn dot_left_sum() {
    assert_eq!(
      interpret("TensorExpand[Dot[a + b, c]]").unwrap(),
      "a . c + b . c"
    );
  }

  #[test]
  fn dot_both_sums() {
    assert_eq!(
      interpret("TensorExpand[Dot[a + b, c + d]]").unwrap(),
      "a . c + a . d + b . c + b . d"
    );
  }

  #[test]
  fn numeric_coefficient_pulled_out() {
    assert_eq!(
      interpret("TensorExpand[TensorProduct[2 a, b]]").unwrap(),
      format!("2*a {TP} b")
    );
    assert_eq!(
      interpret("TensorExpand[TensorProduct[2 a, 3 b]]").unwrap(),
      format!("6*a {TP} b")
    );
  }

  #[test]
  fn difference_keeps_sign() {
    assert_eq!(
      interpret("TensorExpand[TensorProduct[a - b, c]]").unwrap(),
      format!("a {TP} c - b {TP} c")
    );
  }

  #[test]
  fn scalar_multiplier_distributes() {
    assert_eq!(
      interpret("TensorExpand[x TensorProduct[a + b, c]]").unwrap(),
      format!("x*a {TP} c + x*b {TP} c")
    );
  }

  #[test]
  fn times_inside_slot_stays_opaque() {
    // A scalar Times inside a tensor slot is not distributed.
    assert_eq!(
      interpret("TensorExpand[TensorProduct[x (a + b), c]]").unwrap(),
      format!("((a + b)*x) {TP} c")
    );
  }

  #[test]
  fn nested_tensor_product_flattens() {
    assert_eq!(
      interpret(
        "TensorExpand[TensorProduct[TensorProduct[a, b] \
         + TensorProduct[c, d], e]]"
      )
      .unwrap(),
      format!("a {TP} b {TP} e + c {TP} d {TP} e")
    );
  }

  #[test]
  fn plain_scalar_product_expands() {
    assert_eq!(interpret("TensorExpand[x (a + b)]").unwrap(), "a*x + b*x");
    assert_eq!(
      interpret("TensorExpand[(a + b) (c + d)]").unwrap(),
      "a*c + b*c + a*d + b*d"
    );
  }

  #[test]
  fn no_tensor_structure_unchanged() {
    assert_eq!(interpret("TensorExpand[5]").unwrap(), "5");
    assert_eq!(interpret("TensorExpand[a + b]").unwrap(), "a + b");
  }

  // Regression: TensorProduct must pull numeric coefficients out of a slot
  // even without an enclosing TensorExpand.
  #[test]
  fn tensor_product_scalar_pull_regression() {
    assert_eq!(
      interpret("TensorProduct[2 a, b]").unwrap(),
      format!("2*a {TP} b")
    );
    assert_eq!(
      interpret("TensorProduct[-b, c]").unwrap(),
      format!("-b {TP} c")
    );
    assert_eq!(
      interpret("TensorProduct[2 a b, c]").unwrap(),
      format!("2*(a*b) {TP} c")
    );
  }
}

mod array_depth {
  use super::*;

  #[test]
  fn scalar() {
    assert_eq!(interpret("ArrayDepth[42]").unwrap(), "0");
  }

  #[test]
  fn vector() {
    assert_eq!(interpret("ArrayDepth[{1, 2, 3}]").unwrap(), "1");
  }

  #[test]
  fn matrix() {
    assert_eq!(interpret("ArrayDepth[{{1, 2}, {3, 4}}]").unwrap(), "2");
  }

  #[test]
  fn rank3() {
    assert_eq!(
      interpret("ArrayDepth[{{{1, 2}, {3, 4}}, {{5, 6}, {7, 8}}}]").unwrap(),
      "3"
    );
  }

  #[test]
  fn empty_list() {
    assert_eq!(interpret("ArrayDepth[{}]").unwrap(), "1");
  }

  #[test]
  fn ragged_different_lengths() {
    // Sublists have different lengths — not rectangular at level 2
    assert_eq!(interpret("ArrayDepth[{{1, 2}, {3}}]").unwrap(), "1");
  }

  #[test]
  fn ragged_mixed_types() {
    // First element is atomic, second is a list — not rectangular at level 2
    assert_eq!(interpret("ArrayDepth[{1, {2, 3}}]").unwrap(), "1");
  }

  #[test]
  fn ragged_deep() {
    // Sublists at level 2 differ in structure
    assert_eq!(
      interpret("ArrayDepth[{{{1, 2}, {3, 4}}, {{5, 6}}}]").unwrap(),
      "1"
    );
  }

  #[test]
  fn ragged_at_level_3() {
    // Rectangular at level 2 but ragged at level 3
    assert_eq!(
      interpret("ArrayDepth[{{{1}, {2}}, {{3, 4}, {5}}}]").unwrap(),
      "2"
    );
  }

  #[test]
  fn symbols_are_atoms() {
    assert_eq!(interpret("ArrayDepth[{a, b, c}]").unwrap(), "1");
  }

  #[test]
  fn wide_matrix() {
    assert_eq!(
      interpret("ArrayDepth[{{1, 2, 3}, {4, 5, 6}}]").unwrap(),
      "2"
    );
  }
}

mod symmetric_matrix_q {
  use super::*;

  #[test]
  fn symmetric_true() {
    assert_eq!(
      interpret("SymmetricMatrixQ[{{1, 2}, {2, 3}}]").unwrap(),
      "True"
    );
    assert_eq!(
      interpret("SymmetricMatrixQ[{{1, 2, 3}, {2, 5, 6}, {3, 6, 9}}]").unwrap(),
      "True"
    );
  }

  #[test]
  fn symmetric_false() {
    assert_eq!(
      interpret("SymmetricMatrixQ[{{1, 2}, {3, 4}}]").unwrap(),
      "False"
    );
  }

  #[test]
  fn non_square() {
    assert_eq!(
      interpret("SymmetricMatrixQ[{{1, 2, 3}, {4, 5, 6}}]").unwrap(),
      "False"
    );
  }

  #[test]
  fn not_a_matrix() {
    assert_eq!(interpret("SymmetricMatrixQ[42]").unwrap(), "False");
    assert_eq!(interpret("SymmetricMatrixQ[x]").unwrap(), "False");
    assert_eq!(interpret("SymmetricMatrixQ[{1, 2, 3}]").unwrap(), "False");
    assert_eq!(interpret("SymmetricMatrixQ[{}]").unwrap(), "False");
  }

  #[test]
  fn single_element() {
    assert_eq!(interpret("SymmetricMatrixQ[{{1}}]").unwrap(), "True");
  }

  #[test]
  fn symbolic_entries() {
    assert_eq!(
      interpret("SymmetricMatrixQ[{{a, b}, {b, c}}]").unwrap(),
      "True"
    );
    assert_eq!(
      interpret("SymmetricMatrixQ[{{a, b}, {c, d}}]").unwrap(),
      "False"
    );
  }
}

#[cfg(test)]
mod tensor_wedge {
  use super::*;

  #[test]
  fn two_vectors_2d() {
    // TensorWedge[{a, b}, {c, d}] = {{0, a*d - b*c}, {-(a*d - b*c), 0}}
    assert_eq!(
      interpret("Normal[TensorWedge[{1, 0}, {0, 1}]]").unwrap(),
      "{{0, 1}, {-1, 0}}"
    );
  }

  #[test]
  fn two_vectors_3d_numeric() {
    // TensorWedge[{1, 0, 0}, {0, 1, 0}]
    // = {{0, 1, 0}, {-1, 0, 0}, {0, 0, 0}}
    assert_eq!(
      interpret("Normal[TensorWedge[{1, 0, 0}, {0, 1, 0}]]").unwrap(),
      "{{0, 1, 0}, {-1, 0, 0}, {0, 0, 0}}"
    );
  }

  #[test]
  fn antisymmetry() {
    // TensorWedge[u, v] = -TensorWedge[v, u]
    let uv = interpret("Normal[TensorWedge[{1, 2, 3}, {4, 5, 6}]]").unwrap();
    let vu = interpret("Normal[TensorWedge[{4, 5, 6}, {1, 2, 3}]]").unwrap();
    // Parse and check negation
    let uv_neg =
      interpret(&format!("Map[Function[x, -x], {uv}, {{2}}]")).unwrap();
    assert_eq!(uv_neg, vu, "TensorWedge should be antisymmetric");
  }

  #[test]
  fn single_vector() {
    // TensorWedge[v] = v
    assert_eq!(
      interpret("Normal[TensorWedge[{1, 2, 3}]]").unwrap(),
      "{1, 2, 3}"
    );
  }

  #[test]
  fn parallel_vectors_zero() {
    // Wedge of parallel vectors is zero
    assert_eq!(
      interpret("Normal[TensorWedge[{1, 2}, {2, 4}]]").unwrap(),
      "{{0, 0}, {0, 0}}"
    );
  }

  #[test]
  fn three_vectors_3d() {
    // TensorWedge[{1,0,0}, {0,1,0}, {0,0,1}] should give a rank-3 tensor
    // with the only nonzero entries being ±1 at even/odd permutations of (0,1,2)
    let result =
      interpret("TensorWedge[{1, 0, 0}, {0, 1, 0}, {0, 0, 1}]").unwrap();
    // The (0,1,2) entry should be 1 and (1,0,2) should be -1, etc.
    assert!(result.contains('1'), "should contain nonzero entries");
  }

  #[test]
  fn symbolic_unevaluated() {
    // Non-list args stay unevaluated, shown infix with the wedge operator
    // (U+F3DB) as in wolframscript.
    assert_eq!(interpret("TensorWedge[a, b]").unwrap(), "a \u{f3db} b");
    assert_eq!(
      interpret("ToString[TensorWedge[a, b], InputForm]").unwrap(),
      "a \u{f3db} b"
    );
  }
}

#[cfg(test)]
mod generalized_linear_model_fit_families {
  use super::*;

  // `Round[…, 10.^-k]` hides the last digits: wolframscript stops its
  // iteration about 1e-9 short of the maximum-likelihood estimate, which
  // Woxi converges to.
  fn eval(code: &str) -> String {
    clear_state();
    interpret(code).unwrap()
  }

  #[test]
  fn poisson_with_nominal_variables() {
    let setup = "data = {{ga, 1, 10}, {ga, 2, 40}, {gb, 1, 20}, {gb, 2, 50}, \
                 {gc, 1, 30}, {gc, 2, 60}}; \
                 m = GeneralizedLinearModelFit[data, {c, g}, {g, c}, \
                 NominalVariables -> All, ExponentialFamily -> \"Poisson\"]; ";
    assert_eq!(
      eval(&format!("{setup}Round[m[\"PredictedResponse\"], 10.^-6]")),
      "{14.285713999999999, 35.714286, 20., 50., 25.714285999999998, 64.285714}"
    );
    // A nominal variable is one indicator per level but the last.
    assert_eq!(
      eval(&format!("{setup}m[\"BasisFunctions\"]")),
      "{1, DiscreteIndicator[c, 1, {1, 2}], DiscreteIndicator[g, ga, {ga, gb, gc}], \
       DiscreteIndicator[g, gb, {ga, gb, gc}]}"
    );
    assert_eq!(
      eval(&format!("{setup}m[\"DesignMatrix\"][[1]]")),
      "{1., 1., 1., 0.}"
    );
    assert_eq!(
      eval(&format!("{setup}m[\"Response\"]")),
      "{10, 40, 20, 50, 30, 60}"
    );
    // The constant-only model predicts the mean count.
    assert_eq!(
      eval(
        "data = {{ga, 1, 10}, {ga, 2, 40}, {gb, 1, 20}, {gb, 2, 50}, \
         {gc, 1, 30}, {gc, 2, 60}}; Round[GeneralizedLinearModelFit[data, \
         {}, {g, c}, NominalVariables -> All, ExponentialFamily -> \
         \"Poisson\"][\"PredictedResponse\"], 10.^-6]"
      ),
      "{35., 35., 35., 35., 35., 35.}"
    );
  }

  // Levels are taken in canonical order whatever order they appear in,
  // and the model evaluates at a level.
  #[test]
  fn nominal_levels_and_evaluation() {
    assert_eq!(
      eval(
        "data = {{gc, 1, 10}, {ga, 2, 40}, {gb, 1, 20}, {gc, 2, 50}, \
         {ga, 1, 30}, {gb, 2, 60}}; m = GeneralizedLinearModelFit[data, \
         {g, c}, {g, c}, NominalVariables -> g, ExponentialFamily -> \
         \"Poisson\"]; {Round[m[\"BestFitParameters\"], 10.^-8], \
         Round[m[ga, 1.5], 10.^-8]}"
      ),
      "{{1.92529086, 0.15415068, 0.28768207, 0.91629073}, 31.6227766}"
    );
  }

  #[test]
  fn families_and_links() {
    let d = "d = {{1, 2.}, {2, 3.}, {3, 7.}, {4, 9.}}; ";
    for (family, expected) in [
      ("\"Poisson\"", "{0.2248014711, 0.5104799971}"),
      ("\"Gamma\"", "{0.5079050156, -0.1025539281}"),
      (
        "\"InverseGaussian\"",
        "{0.1801987668, -0.042845267400000005}",
      ),
    ] {
      assert_eq!(
        eval(&format!(
          "{d}Round[GeneralizedLinearModelFit[d, x, x, ExponentialFamily -> \
           {family}][\"BestFitParameters\"], 10.^-10]"
        )),
        expected,
        "{family}"
      );
    }
    assert_eq!(
      eval(&format!(
        "{d}Round[GeneralizedLinearModelFit[d, x, x, ExponentialFamily -> \
         \"Poisson\", LinkFunction -> \"IdentityLink\"][\
         \"BestFitParameters\"], 10.^-8]"
      )),
      "{-0.59247856, 2.33699142}"
    );
    assert_eq!(
      eval(
        "Round[GeneralizedLinearModelFit[{{1, 0}, {2, 0}, {3, 1}, {4, 0}, \
         {5, 1}, {6, 1}}, x, x, ExponentialFamily -> \"Binomial\"][\
         \"BestFitParameters\"], 10.^-8]"
      ),
      "{-4.24909655, 1.21402759}"
    );
    assert_eq!(
      eval(
        "Normal[GeneralizedLinearModelFit[{{1, 2}, {2, 3}, {3, 7}, {4, 9}}, \
         x, x, ExponentialFamily -> \"Poisson\"]] /. r_Real :> Round[r, 0.01]"
      ),
      "E^(0.22 + 0.51*x)"
    );
  }

  // Deviance, degrees of freedom and the likelihood-based criteria, which
  // count the dispersion as a parameter even where it is fixed at 1.
  #[test]
  fn goodness_of_fit_properties() {
    assert_eq!(
      eval(
        "data = {{ga, 1, 10}, {ga, 2, 40}, {gb, 1, 20}, {gb, 2, 50}, \
         {gc, 1, 30}, {gc, 2, 60}}; m = GeneralizedLinearModelFit[data, \
         {c, g}, {g, c}, NominalVariables -> All, ExponentialFamily -> \
         \"Poisson\"]; Round[m[{\"ResidualDegreesOfFreedom\", \
         \"ResidualDeviance\", \"NullDeviance\", \"NullDegreesOfFreedom\", \
         \"LogLikelihood\", \"AIC\", \"BIC\"}], 10.^-8]"
      ),
      "{2., 2.90269216, 54.340654210000004, 5., -17.18277153, 44.36554306, 43.32434041}"
    );
    assert_eq!(
      eval(
        "m = GeneralizedLinearModelFit[{{1, 0}, {2, 0}, {3, 1}, {4, 0}, \
         {5, 1}, {6, 1}}, x, x, ExponentialFamily -> \"Binomial\"]; \
         Round[m[{\"ResidualDeviance\", \"NullDeviance\", \
         \"LogLikelihood\", \"AIC\", \"EstimatedDispersion\"}], 10.^-8]"
      ),
      "{4.95597367, 8.31776617, -2.4779868400000002, 10.95597367, 1.}"
    );
    // The Gamma dispersion is the Pearson estimate.
    assert_eq!(
      eval(
        "d = {{1, 2.}, {2, 3.}, {3, 7.}, {4, 9.}}; \
         Round[GeneralizedLinearModelFit[d, x, x, ExponentialFamily -> \
         \"Gamma\"][{\"ResidualDeviance\", \"EstimatedDispersion\", \
         \"AIC\"}], 10.^-8]"
      ),
      "{0.19397071, 0.11009126, 18.23078717}"
    );
  }

  #[test]
  fn discrete_indicator() {
    assert_eq!(eval("DiscreteIndicator[ga, ga, {ga, gb, gc}]"), "1");
    assert_eq!(eval("DiscreteIndicator[gb, ga, {ga, gb, gc}]"), "0");
    // Both values must be levels; `1.` is not the level `1`.
    for input in [
      "DiscreteIndicator[q, ga, {ga, gb, gc}]",
      "DiscreteIndicator[a, c, {a, b}]",
      "DiscreteIndicator[1., 1, {1, 2}]",
    ] {
      assert_eq!(eval(input), input);
    }
  }
}

mod logit_model_fit {
  use super::*;

  #[test]
  fn basic_logistic_regression() {
    // Simple dataset: low x -> y=0, high x -> y=1
    let result = interpret(
      "LogitModelFit[{{0, 0}, {1, 0}, {2, 0}, {3, 1}, {4, 1}, {5, 1}}, {1, x}, x]",
    )
    .unwrap();
    assert!(
      result.contains("FittedModel"),
      "expected FittedModel, got {result}"
    );
  }

  #[test]
  fn fitted_model_evaluation() {
    clear_state();
    // Fit a logistic model and evaluate at a point
    interpret(
      "model = LogitModelFit[{{0, 0}, {1, 0}, {2, 0}, {3, 1}, {4, 1}, {5, 1}}, {1, x}, x]",
    )
    .unwrap();

    // Evaluate at x=2.5 — should be near 0.5 (transition point)
    let result = interpret("model[2.5]").unwrap();
    let val: f64 = result.parse().unwrap();
    assert!(
      val > 0.2 && val < 0.8,
      "expected probability near 0.5 at transition, got {val}"
    );
  }

  #[test]
  fn extreme_predictions() {
    clear_state();
    interpret(
      "model = LogitModelFit[{{0, 0}, {1, 0}, {2, 0}, {3, 1}, {4, 1}, {5, 1}}, {1, x}, x]",
    )
    .unwrap();

    // At x=-5, should be close to 0
    // (the probability is below the machine range, so it is an
    // arbitrary-precision number rather than a machine real)
    assert_eq!(interpret("model[-5.0] < 0.1").unwrap(), "True");

    // At x=10, should be close to 1
    let high = interpret("model[10.0]").unwrap();
    let high_val: f64 = high.parse().unwrap();
    assert!(high_val > 0.9, "expected p > 0.9 at x=10, got {high_val}");
  }

  #[test]
  fn best_fit_parameters() {
    clear_state();
    interpret(
      "model = LogitModelFit[{{0, 0}, {1, 0}, {2, 0}, {3, 1}, {4, 1}, {5, 1}}, {1, x}, x]",
    )
    .unwrap();

    let params = interpret("model[\"BestFitParameters\"]").unwrap();
    assert!(
      params.starts_with('{'),
      "expected list of params, got {params}"
    );
  }

  #[test]
  fn non_numeric_response_is_binrsp() {
    clear_state();
    let r = woxi::interpret_with_stdout(
      r#"LogitModelFit[{{1, "a"}, {2, "b"}}, {1, x}, x]"#,
    )
    .unwrap();
    assert_eq!(r.result, "LogitModelFit[{{1, a}, {2, b}}, {1, x}, x]");
    assert!(
      r.warnings.iter().any(|w| w.contains(
        "LogitModelFit::binrsp: The response values are expected to be \
         between 0 and 1 for binomial models."
      )),
      "{:?}",
      r.warnings
    );
  }

  const O_RINGS: &str = "d = {{66, 0}, {70, 1}, {69, 0}, {68, 0}, {67, 0}, \
    {72, 0}, {73, 0}, {70, 0}, {57, 1}, {63, 1}, {70, 1}, {78, 0}, {67, 0}, \
    {53, 1}, {67, 0}, {75, 0}, {70, 0}, {81, 0}, {76, 0}, {79, 0}, {75, 1}, \
    {76, 0}, {58, 1}};";

  #[test]
  fn logit_is_the_binomial_generalized_linear_model() {
    // wolframscript: {15.042901647628433, -0.23216274421750444}.
    assert_eq!(
      interpret(&format!(
        "{O_RINGS} l = LogitModelFit[d, x, x]; \
         {{l[\"BestFitParameters\"] == GeneralizedLinearModelFit[d, x, x, \
         ExponentialFamily -> \"Binomial\"][\"BestFitParameters\"], \
         Round[l[\"BestFitParameters\"], 10^-6]}}"
      ))
      .unwrap(),
      "{True, {7521451/500000, -232163/1000000}}"
    );
  }

  #[test]
  fn probit_model_fit() {
    // wolframscript stops its iteration at {8.774897560207174,
    // -0.13509567688143528}; the maximum-likelihood estimate it approaches
    // is {8.77495…, -0.1350965…}.
    assert_eq!(
      interpret(&format!(
        "{O_RINGS} p = ProbitModelFit[d, {{x}}, x]; \
         {{Round[p[\"BestFitParameters\"], 10^-3], \
          Head[Normal[p]], Round[p[60], 10^-4], \
          p[\"ParameterTable\"][[1, 1, 1, 4]]}}"
      ))
      .unwrap(),
      "{{351/40, -27/200}, Times, 7483/10000, z‐Statistic}"
    );
  }
}

mod design_matrix {
  use super::*;

  #[test]
  fn linear_single_var() {
    assert_eq!(
      interpret("DesignMatrix[{{1, 1}, {2, 2}, {3, 3}}, x, x]").unwrap(),
      "{{1, 1}, {1, 2}, {1, 3}}"
    );
  }

  #[test]
  fn polynomial_basis() {
    assert_eq!(
      interpret("DesignMatrix[{{1, 1}, {2, 4}, {3, 9}}, {1, x, x^2}, x]")
        .unwrap(),
      "{{1, 1, 1}, {1, 2, 4}, {1, 3, 9}}"
    );
  }

  #[test]
  fn single_function() {
    assert_eq!(
      interpret("DesignMatrix[{{1, 1}, {2, 4}, {3, 9}}, x^2, x]").unwrap(),
      "{{1, 1}, {1, 4}, {1, 9}}"
    );
  }

  #[test]
  fn multivariate() {
    assert_eq!(
      interpret(
        "DesignMatrix[{{1, 2, 10}, {3, 4, 20}}, {1, x1, x2}, {x1, x2}]"
      )
      .unwrap(),
      "{{1, 1, 2}, {1, 3, 4}}"
    );
  }
}

mod find_integer_null_vector {
  use super::*;

  // Argument errors are messages, not hard errors (wolframscript-verified).
  #[test]
  fn argument_messages() {
    let nlist = |x: &str| {
      format!(
        "FindIntegerNullVector::nlist: The first argument {x} of FindIntegerNullVector should be a list of at least two numbers."
      )
    };
    let vector = |x: &str| {
      format!(
        "FindIntegerNullVector::vector: Argument {x} at position 1 is not a nonempty vector."
      )
    };
    let nrnum = |x: &str| {
      format!(
        "FindIntegerNullVector::nrnum: The second argument {x} of FindIntegerNullVector should be a real number or Infinity."
      )
    };
    for (code, messages) in [
      ("FindIntegerNullVector[x]", vec![nlist("x")]),
      ("FindIntegerNullVector[{x, y}]", vec![nlist("{x, y}")]),
      ("FindIntegerNullVector[{}]", vec![vector("{}"), nlist("{}")]),
      (
        "FindIntegerNullVector[{1, {2, {3}}}]",
        vec![vector("{1, {2, {3}}}"), nlist("{1, {2, {3}}}")],
      ),
      ("FindIntegerNullVector[{1, 2}, I]", vec![nrnum("I")]),
      ("FindIntegerNullVector[{1, 2}, {3}]", vec![nrnum("{3}")]),
      (
        "FindIntegerNullVector[{1, Sqrt[2]}, Infinity]",
        vec![
          "FindIntegerNullVector::rnf: FindIntegerNullVector has not found an integer null vector for {1, Sqrt[2]} with norm less than or equal to Infinity."
            .to_string(),
        ],
      ),
    ] {
      let result = interpret_with_stdout(code).unwrap();
      assert_eq!(result.result, code, "{code}");
      assert_eq!(result.warnings, messages, "{code}");
    }
  }

  // Complex numbers have Gaussian-integer null vectors.
  #[test]
  fn gaussian_integer_relations() {
    assert_eq!(
      interpret("FindIntegerNullVector[{1, I}]").unwrap(),
      "{1, I}"
    );
    assert_eq!(
      interpret("FindIntegerNullVector[{2, 1 + I, 3}]").unwrap(),
      "{1, -1 + I, 0}"
    );
    assert_eq!(
      interpret("FindIntegerNullVector[{1.5, -2, I}]").unwrap(),
      "{0, 1, -2*I}"
    );
    assert_eq!(
      interpret("v = FindIntegerNullVector[{1 + 2 I, 3 - I}]; {v . {1 + 2 I, 3 - I}, Length[v]}")
        .unwrap(),
      "{0, 2}"
    );
  }

  #[test]
  fn simple_integers() {
    assert_eq!(
      interpret("FindIntegerNullVector[{1, 2, 3}]").unwrap(),
      "{1, 1, -1}"
    );
  }

  #[test]
  fn rationals() {
    assert_eq!(
      interpret("FindIntegerNullVector[{1.0, 0.5, 0.25}]").unwrap(),
      "{1, -2, 0}"
    );
  }

  #[test]
  fn no_relation() {
    // Sqrt[2] and 1 are linearly independent over integers
    assert_eq!(
      interpret("FindIntegerNullVector[{1, Sqrt[2]}]").unwrap(),
      "FindIntegerNullVector[{1, Sqrt[2]}]"
    );
  }

  #[test]
  fn with_zero() {
    assert_eq!(
      interpret("FindIntegerNullVector[{Pi, 0, 1}]").unwrap(),
      "{0, 1, 0}"
    );
  }

  #[test]
  fn two_equal_values() {
    assert_eq!(
      interpret("FindIntegerNullVector[{3, 3}]").unwrap(),
      "{1, -1}"
    );
  }

  #[test]
  fn proportional_values() {
    // 2 and 6: -3*2 + 1*6 = 0
    assert_eq!(
      interpret("FindIntegerNullVector[{2, 6}]").unwrap(),
      "{-3, 1}"
    );
  }

  #[test]
  fn sqrt2_relation() {
    // Sqrt[2]^2 = 2, so {Sqrt[2], Sqrt[2], -1} should work
    // i.e., FindIntegerNullVector[{2, 1}] = {1, -2}
    assert_eq!(
      interpret("FindIntegerNullVector[{2, 1}]").unwrap(),
      "{1, -2}"
    );
  }
}

mod root_approximant {
  use super::*;

  // Exact algebraic input: a real one is recognized from its value, a
  // complex one comes back in canonical form; lists are mapped over.
  #[test]
  fn exact_algebraic_input_and_lists() {
    assert_eq!(
      interpret(
        "{RootApproximant[Root[1 + #1^4 &, 3] + Root[1 + #1^4 &, 4]], \
         RootApproximant[{1/2, Root[1 + #1^4 &, 1]}], \
         RootApproximant[(Root[1 + #1^4 &, 3] + Root[1 + #1^4 &, 4])/ \
         Sqrt[4 + Abs[Root[1 + #1^4 &, 1] + Root[1 + #1^4 &, 2]]^2]]}"
      )
      .unwrap(),
      "{Sqrt[2], {1/2, Root[1 + #1^4 & , 1, 0]}, 1/Sqrt[3]}"
    );
  }

  // Full-precision machine reals of algebraic numbers are recovered as the
  // minimal polynomial's root. Degree-2 cases render as radicals, higher
  // degrees stay as Root[...], matching wolframscript. Inputs are the exact
  // f64 values of the algebraic numbers so Woxi (machine precision) and
  // wolframscript agree.
  #[test]
  fn quadratic_radicals() {
    // Sqrt[2] = 1.4142135623730951
    assert_eq!(
      interpret("RootApproximant[1.4142135623730951]").unwrap(),
      "Sqrt[2]"
    );
    // -Sqrt[2]: the other branch.
    assert_eq!(
      interpret("RootApproximant[-1.4142135623730951]").unwrap(),
      "-Sqrt[2]"
    );
    // GoldenRatio = (1 + Sqrt[5])/2 = 1.6180339887498949
    assert_eq!(
      interpret("RootApproximant[1.6180339887498949]").unwrap(),
      "(1 + Sqrt[5])/2"
    );
    // 1 + Sqrt[3]
    assert_eq!(
      interpret("RootApproximant[N[1 + Sqrt[3]]]").unwrap(),
      "1 + Sqrt[3]"
    );
  }

  #[test]
  fn higher_degree_roots() {
    // 2^(1/3): irreducible cubic, kept as Root.
    assert_eq!(
      interpret("RootApproximant[1.2599210498948732]").unwrap(),
      "Root[-2 + #1^3 & , 1, 0]"
    );
    // 2^(1/5): irreducible quintic.
    assert_eq!(
      interpret("RootApproximant[N[2^(1/5)]]").unwrap(),
      "Root[-2 + #1^5 & , 1, 0]"
    );
    // Sqrt[2] + Sqrt[3]: degree-4 minimal polynomial x^4 - 10 x^2 + 1.
    assert_eq!(
      interpret("RootApproximant[N[Sqrt[2] + Sqrt[3]]]").unwrap(),
      "Root[1 - 10*#1^2 + #1^4 & , 4, 0]"
    );
    // Sqrt[2] - Sqrt[3]: same polynomial, a different branch.
    assert_eq!(
      interpret("RootApproximant[N[Sqrt[2] - Sqrt[3]]]").unwrap(),
      "Root[1 - 10*#1^2 + #1^4 & , 2, 0]"
    );
  }

  #[test]
  fn rational_and_exact() {
    // A simple rational.
    assert_eq!(interpret("RootApproximant[0.5]").unwrap(), "1/2");
    assert_eq!(
      interpret("RootApproximant[0.3333333333333333]").unwrap(),
      "1/3"
    );
    // No low-degree algebraic within precision -> the exact rational the
    // machine real represents (matches wolframscript).
    assert_eq!(
      interpret("RootApproximant[3.14159]").unwrap(),
      "314159/100000"
    );
    // Exact numeric input is already algebraic: returned unchanged.
    assert_eq!(interpret("RootApproximant[2]").unwrap(), "2");
    assert_eq!(interpret("RootApproximant[1/2]").unwrap(), "1/2");
  }

  // A bounded max degree restricts the search.
  #[test]
  fn max_degree_argument() {
    assert_eq!(
      interpret("RootApproximant[N[Sqrt[3]], 2]").unwrap(),
      "Sqrt[3]"
    );
  }
}

mod vector_less {
  use super::*;

  #[test]
  fn all_less() {
    assert_eq!(interpret("VectorLess[{{1,2},{3,4}}]").unwrap(), "True");
  }

  #[test]
  fn not_all_less() {
    assert_eq!(interpret("VectorLess[{{3,2},{1,4}}]").unwrap(), "False");
  }

  #[test]
  fn equal_elements_strict() {
    assert_eq!(interpret("VectorLess[{{1,2},{1,3}}]").unwrap(), "False");
  }

  #[test]
  fn all_equal_strict() {
    assert_eq!(interpret("VectorLess[{{1,2},{1,2}}]").unwrap(), "False");
  }

  #[test]
  fn reverse_order() {
    assert_eq!(interpret("VectorLess[{{5,6},{3,4}}]").unwrap(), "False");
  }

  #[test]
  fn negative_values() {
    assert_eq!(interpret("VectorLess[{{-1,-2},{-3,-4}}]").unwrap(), "False");
  }

  #[test]
  fn zero_to_positive() {
    assert_eq!(interpret("VectorLess[{{0,0},{1,1}}]").unwrap(), "True");
  }

  #[test]
  fn three_vectors() {
    assert_eq!(
      interpret("VectorLess[{{1,2},{3,4},{5,6}}]").unwrap(),
      "True"
    );
  }

  #[test]
  fn three_vectors_fail() {
    assert_eq!(
      interpret("VectorLess[{{1,2},{3,4},{2,6}}]").unwrap(),
      "False"
    );
  }

  #[test]
  fn four_vectors() {
    assert_eq!(
      interpret("VectorLess[{{1,2},{3,4},{5,6},{7,8}}]").unwrap(),
      "True"
    );
  }

  #[test]
  fn scalars() {
    assert_eq!(interpret("VectorLess[{1,2}]").unwrap(), "True");
  }

  #[test]
  fn scalars_chain() {
    assert_eq!(interpret("VectorLess[{1,2,3}]").unwrap(), "True");
  }

  #[test]
  fn scalars_equal_strict() {
    assert_eq!(interpret("VectorLess[{1,1}]").unwrap(), "False");
  }

  #[test]
  fn three_dim_vectors() {
    assert_eq!(interpret("VectorLess[{{1,2,3},{4,5,6}}]").unwrap(), "True");
  }

  #[test]
  fn single_element_vectors() {
    assert_eq!(interpret("VectorLess[{{1},{2}}]").unwrap(), "True");
  }

  #[test]
  fn empty_vectors() {
    assert_eq!(interpret("VectorLess[{{},{}}]").unwrap(), "True");
  }

  #[test]
  fn mismatched_lengths() {
    assert_eq!(interpret("VectorLess[{{1,2},{3}}]").unwrap(), "False");
  }

  #[test]
  fn rationals() {
    assert_eq!(
      interpret("VectorLess[{{1/2, 3/4}, {5/6, 7/8}}]").unwrap(),
      "True"
    );
  }

  #[test]
  fn symbolic_unevaluated() {
    assert_eq!(
      interpret("VectorLess[{{a,b},{c,d}}]").unwrap(),
      "VectorLess[{{a, b}, {c, d}}]"
    );
  }
}

mod vector_less_equal {
  use super::*;

  #[test]
  fn all_less() {
    assert_eq!(interpret("VectorLessEqual[{{1,2},{3,4}}]").unwrap(), "True");
  }

  #[test]
  fn not_all_less() {
    assert_eq!(
      interpret("VectorLessEqual[{{3,2},{1,4}}]").unwrap(),
      "False"
    );
  }

  #[test]
  fn equal_elements() {
    assert_eq!(interpret("VectorLessEqual[{{1,2},{1,3}}]").unwrap(), "True");
  }

  #[test]
  fn all_equal() {
    assert_eq!(interpret("VectorLessEqual[{{1,2},{1,2}}]").unwrap(), "True");
  }

  #[test]
  fn reverse_order() {
    assert_eq!(
      interpret("VectorLessEqual[{{5,6},{3,4}}]").unwrap(),
      "False"
    );
  }

  #[test]
  fn three_vectors() {
    assert_eq!(
      interpret("VectorLessEqual[{{1,2},{3,4},{5,6}}]").unwrap(),
      "True"
    );
  }

  #[test]
  fn three_vectors_with_equal() {
    assert_eq!(
      interpret("VectorLessEqual[{{1,2},{3,4},{3,6}}]").unwrap(),
      "True"
    );
  }

  #[test]
  fn scalars() {
    assert_eq!(interpret("VectorLessEqual[{1,2}]").unwrap(), "True");
  }

  #[test]
  fn scalars_equal() {
    assert_eq!(interpret("VectorLessEqual[{1,1}]").unwrap(), "True");
  }

  #[test]
  fn empty_vectors() {
    assert_eq!(interpret("VectorLessEqual[{{},{}}]").unwrap(), "True");
  }

  #[test]
  fn mismatched_lengths() {
    assert_eq!(interpret("VectorLessEqual[{{1,2},{3}}]").unwrap(), "False");
  }

  #[test]
  fn symbolic_unevaluated() {
    assert_eq!(
      interpret("VectorLessEqual[{{1,2},{3,a}}]").unwrap(),
      "VectorLessEqual[{{1, 2}, {3, a}}]"
    );
  }
}

mod cases {
  use super::super::case_helpers::assert_case;

  #[test]
  fn array_depth_1() {
    assert_case(r#"ArrayDepth[{{a,b},{c,d}}]"#, r#"2"#);
  }
  #[test]
  fn array_depth_2() {
    assert_case(r#"ArrayDepth[{{a,b},{c,d}}]; ArrayDepth[x]"#, r#"0"#);
  }
  #[test]
  fn dimensions_1() {
    assert_case(r#"Dimensions[{a, b, c}]"#, r#"{3}"#);
  }
  #[test]
  fn dimensions_2() {
    assert_case(
      r#"Dimensions[{a, b, c}]; Dimensions[{{a, b}, {c, d}, {e, f}}]"#,
      r#"{3, 2}"#,
    );
  }
  #[test]
  fn dimensions_3() {
    assert_case(
      r#"Dimensions[{a, b, c}]; Dimensions[{{a, b}, {c, d}, {e, f}}]; Dimensions[{{a, b}, {b, c}, {c, d, e}}]"#,
      r#"{3}"#,
    );
  }
  #[test]
  fn dimensions_4() {
    assert_case(
      r#"Dimensions[{a, b, c}]; Dimensions[{{a, b}, {c, d}, {e, f}}]; Dimensions[{{a, b}, {b, c}, {c, d, e}}]; Dimensions[f[f[a, b, c]]]"#,
      r#"{1, 3}"#,
    );
  }
  #[test]
  fn list_literal_1() {
    assert_case(r#"{a, b, c} . {x, y, z}"#, r#"a*x + b*y + c*z"#);
  }
  #[test]
  fn list_literal_2() {
    assert_case(
      r#"{a, b, c} . {x, y, z}; {{a, b}, {c, d}} . {x, y}"#,
      r#"{a*x + b*y, c*x + d*y}"#,
    );
  }
  #[test]
  fn list_literal_3() {
    assert_case(
      r#"{a, b, c} . {x, y, z}; {{a, b}, {c, d}} . {x, y}; {{a, b}, {c, d}} . {{r, s}, {t, u}}"#,
      r#"{{a*r + b*t, a*s + b*u}, {c*r + d*t, c*s + d*u}}"#,
    );
  }
  #[test]
  fn expression() {
    assert_case(
      r#"{a, b, c} . {x, y, z}; {{a, b}, {c, d}} . {x, y}; {{a, b}, {c, d}} . {{r, s}, {t, u}}; a . b"#,
      r#"a . b"#,
    );
  }
  #[test]
  fn inner_1() {
    assert_case(r#"Inner[f, {a, b}, {x, y}, g]"#, r#"g[f[a, x], f[b, y]]"#);
  }
  #[test]
  fn inner_2() {
    assert_case(
      r#"Inner[f, {a, b}, {x, y}, g]; Inner[Times, {a, b}, {c, d}, Plus] == {a, b} . {c, d}"#,
      r#"True"#,
    );
  }
  #[test]
  fn inner_3() {
    assert_case(
      r#"Inner[f, {a, b}, {x, y}, g]; Inner[Times, {a, b}, {c, d}, Plus] == {a, b} . {c, d}; Inner[And, {{False, False}, {False, True}}, {{True, False}, {True, True}}, Or]"#,
      r#"{{False, False}, {True, True}}"#,
    );
  }
  #[test]
  fn inner_4() {
    assert_case(
      r#"Inner[f, {a, b}, {x, y}, g]; Inner[Times, {a, b}, {c, d}, Plus] == {a, b} . {c, d}; Inner[And, {{False, False}, {False, True}}, {{True, False}, {True, True}}, Or]; Inner[f, {{{a, b}}, {{c, d}}}, {{1}, {2}}, g]"#,
      r#"{{{g[f[a, 1], f[b, 2]]}}, {{g[f[c, 1], f[d, 2]]}}}"#,
    );
  }
  #[test]
  fn outer_1() {
    assert_case(
      r#"Outer[f, {a, b}, {1, 2, 3}]"#,
      r#"{{f[a, 1], f[a, 2], f[a, 3]}, {f[b, 1], f[b, 2], f[b, 3]}}"#,
    );
  }
  #[test]
  fn outer_2() {
    assert_case(
      r#"Outer[f, {a, b}, {1, 2, 3}]; Outer[Times, {{a, b}, {c, d}}, {{1, 2}, {3, 4}}]"#,
      r#"{{{{a, 2*a}, {3*a, 4*a}}, {{b, 2*b}, {3*b, 4*b}}}, {{{c, 2*c}, {3*c, 4*c}}, {{d, 2*d}, {3*d, 4*d}}}}"#,
    );
  }
  #[test]
  fn outer_3() {
    assert_case(
      r#"Outer[f, {a, b}, {1, 2, 3}]; Outer[Times, {{a, b}, {c, d}}, {{1, 2}, {3, 4}}]; Outer[Times, SparseArray[{{1, 2} -> a, {2, 1} -> b}], SparseArray[{{1, 2} -> c, {2, 1} -> d}]]"#,
      r#"SparseArray[Automatic, {2, 2, 2, 2}, 0, {1, {{0, 2, 4}, {{2, 1, 2}, {2, 2, 1}, {1, 1, 2}, {1, 2, 1}}}, {a*c, a*d, b*c, b*d}}]"#,
    );
  }
  #[test]
  fn outer_4() {
    assert_case(
      r#"Outer[f, {a, b}, {1, 2, 3}]; Outer[Times, {{a, b}, {c, d}}, {{1, 2}, {3, 4}}]; Outer[Times, SparseArray[{{1, 2} -> a, {2, 1} -> b}], SparseArray[{{1, 2} -> c, {2, 1} -> d}]]; Outer[f, {a, b}, {x, y, z}, {1, 2}]"#,
      r#"{{{f[a, x, 1], f[a, x, 2]}, {f[a, y, 1], f[a, y, 2]}, {f[a, z, 1], f[a, z, 2]}}, {{f[b, x, 1], f[b, x, 2]}, {f[b, y, 1], f[b, y, 2]}, {f[b, z, 1], f[b, z, 2]}}}"#,
    );
  }
  #[test]
  fn outer_5() {
    assert_case(
      r#"Outer[f, {a, b}, {1, 2, 3}]; Outer[Times, {{a, b}, {c, d}}, {{1, 2}, {3, 4}}]; Outer[Times, SparseArray[{{1, 2} -> a, {2, 1} -> b}], SparseArray[{{1, 2} -> c, {2, 1} -> d}]]; Outer[f, {a, b}, {x, y, z}, {1, 2}]; Outer[f, SparseArray[{{1, 2} -> a, {2, 1} -> b}], SparseArray[{{1, 2} -> c, {2, 1} -> d}]]"#,
      r#"{{SparseArray[Automatic, {2, 2}, f[0, 0], {1, {{0, 1, 2}, {{2}, {1}}}, {f[0, c], f[0, d]}}], SparseArray[Automatic, {2, 2}, f[a, 0], {1, {{0, 1, 2}, {{2}, {1}}}, {f[a, c], f[a, d]}}]}, {SparseArray[Automatic, {2, 2}, f[b, 0], {1, {{0, 1, 2}, {{2}, {1}}}, {f[b, c], f[b, d]}}], SparseArray[Automatic, {2, 2}, f[0, 0], {1, {{0, 1, 2}, {{2}, {1}}}, {f[0, c], f[0, d]}}]}}"#,
    );
  }
  #[test]
  fn outer_6() {
    assert_case(
      r#"Outer[f, {a, b}, {1, 2, 3}]; Outer[Times, {{a, b}, {c, d}}, {{1, 2}, {3, 4}}]; Outer[Times, SparseArray[{{1, 2} -> a, {2, 1} -> b}], SparseArray[{{1, 2} -> c, {2, 1} -> d}]]; Outer[f, {a, b}, {x, y, z}, {1, 2}]; Outer[f, SparseArray[{{1, 2} -> a, {2, 1} -> b}], SparseArray[{{1, 2} -> c, {2, 1} -> d}]]; Outer[Times, SparseArray[{{1, 2} -> a, {2, 1} -> b}], {c, d}]"#,
      r#"SparseArray[Automatic, {2, 2, 2}, 0, {1, {{0, 2, 4}, {{2, 1}, {2, 2}, {1, 1}, {1, 2}}}, {a*c, a*d, b*c, b*d}}]"#,
    );
  }
  #[test]
  fn outer_7() {
    assert_case(
      r#"Outer[f, {a, b}, {1, 2, 3}]; Outer[Times, {{a, b}, {c, d}}, {{1, 2}, {3, 4}}]; Outer[Times, SparseArray[{{1, 2} -> a, {2, 1} -> b}], SparseArray[{{1, 2} -> c, {2, 1} -> d}]]; Outer[f, {a, b}, {x, y, z}, {1, 2}]; Outer[f, SparseArray[{{1, 2} -> a, {2, 1} -> b}], SparseArray[{{1, 2} -> c, {2, 1} -> d}]]; Outer[Times, SparseArray[{{1, 2} -> a, {2, 1} -> b}], {c, d}]; Outer[Times, {{1, 2}}, {{a, b}, {c, d, e}}]"#,
      r#"{{{{a, b}, {c, d, e}}, {{2*a, 2*b}, {2*c, 2*d, 2*e}}}}"#,
    );
  }
  #[test]
  fn outer_8() {
    assert_case(
      r#"Outer[f, {a, b}, {1, 2, 3}]; Outer[Times, {{a, b}, {c, d}}, {{1, 2}, {3, 4}}]; Outer[Times, SparseArray[{{1, 2} -> a, {2, 1} -> b}], SparseArray[{{1, 2} -> c, {2, 1} -> d}]]; Outer[f, {a, b}, {x, y, z}, {1, 2}]; Outer[f, SparseArray[{{1, 2} -> a, {2, 1} -> b}], SparseArray[{{1, 2} -> c, {2, 1} -> d}]]; Outer[Times, SparseArray[{{1, 2} -> a, {2, 1} -> b}], {c, d}]; Outer[Times, {{1, 2}}, {{a, b}, {c, d, e}}]; Outer[StringJoin, {"", "re", "un"}, {"cover", "draw", "wind"}, {"", "ing", "s"}] // InputForm"#,
      r#"InputForm[{{{"cover", "covering", "covers"}, {"draw", "drawing", "draws"}, {"wind", "winding", "winds"}}, {{"recover", "recovering", "recovers"}, {"redraw", "redrawing", "redraws"}, {"rewind", "rewinding", "rewinds"}}, {{"uncover", "uncovering", "uncovers"}, {"undraw", "undrawing", "undraws"}, {"unwind", "unwinding", "unwinds"}}}]"#,
    );
  }
  #[test]
  fn set_1() {
    assert_case(
      r#"Outer[f, {a, b}, {1, 2, 3}]; Outer[Times, {{a, b}, {c, d}}, {{1, 2}, {3, 4}}]; Outer[Times, SparseArray[{{1, 2} -> a, {2, 1} -> b}], SparseArray[{{1, 2} -> c, {2, 1} -> d}]]; Outer[f, {a, b}, {x, y, z}, {1, 2}]; Outer[f, SparseArray[{{1, 2} -> a, {2, 1} -> b}], SparseArray[{{1, 2} -> c, {2, 1} -> d}]]; Outer[Times, SparseArray[{{1, 2} -> a, {2, 1} -> b}], {c, d}]; Outer[Times, {{1, 2}}, {{a, b}, {c, d, e}}]; Outer[StringJoin, {"", "re", "un"}, {"cover", "draw", "wind"}, {"", "ing", "s"}] // InputForm; trigs = Outer[Composition, {Sin, Cos, Tan}, {ArcSin, ArcCos, ArcTan}]"#,
      r#"{{Sin @* ArcSin, Sin @* ArcCos, Sin @* ArcTan}, {Cos @* ArcSin, Cos @* ArcCos, Cos @* ArcTan}, {Tan @* ArcSin, Tan @* ArcCos, Tan @* ArcTan}}"#,
    );
  }
  #[test]
  fn map() {
    assert_case(
      r#"Outer[f, {a, b}, {1, 2, 3}]; Outer[Times, {{a, b}, {c, d}}, {{1, 2}, {3, 4}}]; Outer[Times, SparseArray[{{1, 2} -> a, {2, 1} -> b}], SparseArray[{{1, 2} -> c, {2, 1} -> d}]]; Outer[f, {a, b}, {x, y, z}, {1, 2}]; Outer[f, SparseArray[{{1, 2} -> a, {2, 1} -> b}], SparseArray[{{1, 2} -> c, {2, 1} -> d}]]; Outer[Times, SparseArray[{{1, 2} -> a, {2, 1} -> b}], {c, d}]; Outer[Times, {{1, 2}}, {{a, b}, {c, d, e}}]; Outer[StringJoin, {"", "re", "un"}, {"cover", "draw", "wind"}, {"", "ing", "s"}] // InputForm; trigs = Outer[Composition, {Sin, Cos, Tan}, {ArcSin, ArcCos, ArcTan}]; Map[#[0] &, trigs, {2}]"#,
      r#"{{0, 1, 0}, {1, 0, 1}, {0, ComplexInfinity, 0}}"#,
    );
  }
  #[test]
  fn transpose_1() {
    assert_case(
      r#"square = {{1, 2, 3}, {4, 5, 6}}; Transpose[square]"#,
      r#"{{1, 4}, {2, 5}, {3, 6}}"#,
    );
  }
  #[test]
  fn matrix_form_1() {
    assert_case(
      r#"square = {{1, 2, 3}, {4, 5, 6}}; Transpose[square]; MatrixForm[%]"#,
      r#"MatrixForm[Out[0]]"#,
    );
  }
  #[test]
  fn matrix_form_2() {
    assert_case(
      r#"square = {{1, 2, 3}, {4, 5, 6}}; Transpose[square]; MatrixForm[%]; matrix = {{1, 2}, {3, 4}, {5, 6}}; MatrixForm[Transpose[matrix]]"#,
      r#"MatrixForm[{{1, 3, 5}, {2, 4, 6}}]"#,
    );
  }
  #[test]
  fn transpose_2() {
    assert_case(
      r#"square = {{1, 2, 3}, {4, 5, 6}}; Transpose[square]; MatrixForm[%]; matrix = {{1, 2}, {3, 4}, {5, 6}}; MatrixForm[Transpose[matrix]]; matrix3D = {{{1, 2}, {3, 4}}, {{5, 6}, {7, 8}}}; Transpose[matrix3D]"#,
      r#"{{{1, 2}, {5, 6}}, {{3, 4}, {7, 8}}}"#,
    );
  }
  #[test]
  fn transpose_3() {
    assert_case(
      r#"square = {{1, 2, 3}, {4, 5, 6}}; Transpose[square]; MatrixForm[%]; matrix = {{1, 2}, {3, 4}, {5, 6}}; MatrixForm[Transpose[matrix]]; matrix3D = {{{1, 2}, {3, 4}}, {{5, 6}, {7, 8}}}; Transpose[matrix3D]; Transpose[Transpose[matrix]] == matrix"#,
      r#"True"#,
    );
  }
  #[test]
  fn transpose_4() {
    assert_case(
      r#"square = {{1, 2, 3}, {4, 5, 6}}; Transpose[square]; MatrixForm[%]; matrix = {{1, 2}, {3, 4}, {5, 6}}; MatrixForm[Transpose[matrix]]; matrix3D = {{{1, 2}, {3, 4}}, {{5, 6}, {7, 8}}}; Transpose[matrix3D]; Transpose[Transpose[matrix]] == matrix; Transpose[Transpose[matrix3D]] == matrix3D"#,
      r#"True"#,
    );
  }
  #[test]
  fn transpose_5() {
    assert_case(
      r#"square = {{1, 2, 3}, {4, 5, 6}}; Transpose[square]; MatrixForm[%]; matrix = {{1, 2}, {3, 4}, {5, 6}}; MatrixForm[Transpose[matrix]]; matrix3D = {{{1, 2}, {3, 4}}, {{5, 6}, {7, 8}}}; Transpose[matrix3D]; Transpose[Transpose[matrix]] == matrix; Transpose[Transpose[matrix3D]] == matrix3D; Transpose[{}]"#,
      r#"{}"#,
    );
  }
  #[test]
  fn transpose_6() {
    assert_case(
      r#"square = {{1, 2, 3}, {4, 5, 6}}; Transpose[square]; MatrixForm[%]; matrix = {{1, 2}, {3, 4}, {5, 6}}; MatrixForm[Transpose[matrix]]; matrix3D = {{{1, 2}, {3, 4}}, {{5, 6}, {7, 8}}}; Transpose[matrix3D]; Transpose[Transpose[matrix]] == matrix; Transpose[Transpose[matrix3D]] == matrix3D; Transpose[{}]; Transpose[{a, b, c}]"#,
      r#"{a, b, c}"#,
    );
  }
  #[test]
  fn conjugate_transpose_1() {
    assert_case(
      r#"ConjugateTranspose[{{0, I}, {0, 0}}]"#,
      r#"{{0, 0}, {-I, 0}}"#,
    );
  }
  #[test]
  fn conjugate_transpose_2() {
    assert_case(
      r#"ConjugateTranspose[{{0, I}, {0, 0}}]; ConjugateTranspose[{{1, 2 I, 3}, {3 + 4 I, 5, I}}]"#,
      r#"{{1, 3 - 4*I}, {-2*I, 5}, {3, -I}}"#,
    );
  }
  #[test]
  fn levi_civita_tensor_1() {
    assert_case(
      r#"LeviCivitaTensor[3]"#,
      r#"SparseArray[Automatic, {3, 3, 3}, 0, {1, {{0, 2, 4, 6}, {{2, 3}, {3, 2}, {1, 3}, {3, 1}, {1, 2}, {2, 1}}}, {1, -1, -1, 1, 1, -1}}]"#,
    );
  }
  #[test]
  fn levi_civita_tensor_2() {
    assert_case(
      r#"LeviCivitaTensor[3]; LeviCivitaTensor[3, List]"#,
      r#"{{{0, 0, 0}, {0, 0, 1}, {0, -1, 0}}, {{0, 0, -1}, {0, 0, 0}, {1, 0, 0}}, {{0, 1, 0}, {-1, 0, 0}, {0, 0, 0}}}"#,
    );
  }
  #[test]
  fn sparse_array_1() {
    assert_case(
      r#"SparseArray[{{1, 2} -> 1, {2, 1} -> 1}]"#,
      r#"SparseArray[Automatic, {2, 2}, 0, {1, {{0, 1, 2}, {{2}, {1}}}, {1, 1}}]"#,
    );
  }
  #[test]
  fn sparse_array_2() {
    assert_case(
      r#"SparseArray[{{1, 2} -> 1, {2, 1} -> 1}]; SparseArray[{{1, 2} -> 1, {2, 1} -> 1}, {3, 3}]"#,
      r#"SparseArray[Automatic, {3, 3}, 0, {1, {{0, 1, 2, 2}, {{2}, {1}}}, {1, 1}}]"#,
    );
  }
  #[test]
  fn set_2() {
    assert_case(
      r#"SparseArray[{{1, 2} -> 1, {2, 1} -> 1}]; SparseArray[{{1, 2} -> 1, {2, 1} -> 1}, {3, 3}]; M=SparseArray[{{0, a}, {b, 0}}]"#,
      r#"SparseArray[Automatic, {2, 2}, 0, {1, {{0, 1, 2}, {{2}, {1}}}, {a, b}}]"#,
    );
  }
  #[test]
  fn divide() {
    assert_case(
      r#"SparseArray[{{1, 2} -> 1, {2, 1} -> 1}]; SparseArray[{{1, 2} -> 1, {2, 1} -> 1}, {3, 3}]; M=SparseArray[{{0, a}, {b, 0}}]; M //Normal"#,
      r#"{{0, a}, {b, 0}}"#,
    );
  }
  #[test]
  fn det_1() {
    assert_case(r#"Det[{{1, 1, 0}, {1, 0, 1}, {0, 1, 1}}]"#, r#"-2"#);
  }
  #[test]
  fn det_2() {
    assert_case(
      r#"Det[{{1, 1, 0}, {1, 0, 1}, {0, 1, 1}}]; Det[{{a, b, c}, {d, e, f}, {g, h, i}}]"#,
      r#"-(c*e*g) + b*f*g + c*d*h - a*f*h - b*d*i + a*e*i"#,
    );
  }
  #[test]
  fn eigensystem() {
    assert_case(
      r#"Eigensystem[{{1, 1, 0}, {1, 0, 1}, {0, 1, 1}}]"#,
      r#"{{2, -1, 1}, {{1, 1, 1}, {1, -2, 1}, {-1, 0, 1}}}"#,
    );
  }
  #[test]
  fn eigenvalues_1() {
    assert_case(
      r#"Eigenvalues[{{1, 1, 0}, {1, 0, 1}, {0, 1, 1}}]"#,
      r#"{2, -1, 1}"#,
    );
  }
  #[test]
  fn eigenvalues_2() {
    assert_case(
      r#"Eigenvalues[{{1, 1, 0}, {1, 0, 1}, {0, 1, 1}}]; Eigenvalues[{{Cos[theta],Sin[theta],0},{-Sin[theta],Cos[theta],0},{0,0,1}}] // Sort"#,
      r#"{1, Cos[theta] - I*Sin[theta], Cos[theta] + I*Sin[theta]}"#,
    );
  }
  #[test]
  fn eigenvalues_3() {
    assert_case(
      r#"Eigenvalues[{{1, 1, 0}, {1, 0, 1}, {0, 1, 1}}]; Eigenvalues[{{Cos[theta],Sin[theta],0},{-Sin[theta],Cos[theta],0},{0,0,1}}] // Sort; Eigenvalues[{{7, 1}, {-4, 3}}]"#,
      r#"{5, 5}"#,
    );
  }
  // Radical eigenvalues: each eigenvector is paired with its eigenvalue.
  // The order of eigenvalues of equal magnitude (1 and the cube roots of
  // unity here) follows the last bit of their numeric magnitudes, which
  // differs between platforms' libm (wolframscript lists the real ones
  // first), so only the pairing and the real eigenvectors are checked.
  #[test]
  fn eigenvectors_follow_radical_eigenvalue_order() {
    assert_case(
      r#"m = {{1, 0, 0, 0}, {0, 0, 1, 0}, {0, 0, 0, 1}, {0, 1, 0, 0}}; {vals, vecs} = Eigensystem[m]; {Sort[Select[Eigenvectors[m], FreeQ[#, Complex | Sqrt[3]] &]], Simplify[MapThread[m . #2 - #1 #2 &, {vals, vecs}]]}"#,
      r#"{{{0, 1, 1, 1}, {1, 0, 0, 0}}, {{0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}}}"#,
    );
  }
  #[test]
  fn eigenvectors_1() {
    assert_case(
      r#"Eigenvectors[{{1, 1, 0}, {1, 0, 1}, {0, 1, 1}}]"#,
      r#"{{1, 1, 1}, {1, -2, 1}, {-1, 0, 1}}"#,
    );
  }
  #[test]
  fn eigenvectors_2() {
    assert_case(
      r#"Eigenvectors[{{1, 1, 0}, {1, 0, 1}, {0, 1, 1}}]; Eigenvectors[{{1, 0, 0}, {0, 1, 0}, {0, 0, 0}}]"#,
      r#"{{0, 1, 0}, {1, 0, 0}, {0, 0, 1}}"#,
    );
  }
  #[test]
  fn eigenvectors_3() {
    assert_case(
      r#"Eigenvectors[{{1, 1, 0}, {1, 0, 1}, {0, 1, 1}}]; Eigenvectors[{{1, 0, 0}, {0, 1, 0}, {0, 0, 0}}]; Eigenvectors[{{2, 0, 0}, {0, -1, 0}, {0, 0, 0}}]"#,
      r#"{{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}"#,
    );
  }
  #[test]
  fn eigenvectors_4() {
    assert_case(
      r#"Eigenvectors[{{1, 1, 0}, {1, 0, 1}, {0, 1, 1}}]; Eigenvectors[{{1, 0, 0}, {0, 1, 0}, {0, 0, 0}}]; Eigenvectors[{{2, 0, 0}, {0, -1, 0}, {0, 0, 0}}]; Eigenvectors[{{0.1, 0.2}, {0.8, 0.5}}]"#,
      r#"{{-0.29524180884432627, -0.9554225632202384}, {-0.6289601696450942, 0.777437524821136}}"#,
    );
  }
  #[test]
  fn eigenvectors_larger_matrix_with_close_eigenvalues() {
    // A banded 7x7 matrix whose weak off-diagonal coupling (0.05) splits
    // otherwise-repeated diagonal values (9, 4, 1) into pairs of close but
    // distinct eigenvalues (e.g. 9.00031... and 9.00031...). The null-space
    // search behind Eigenvectors used a fixed pivot tolerance that missed
    // the true free column for eigenvalues past the first couple once the
    // matrix got large enough (or eigenvalues close enough) for ordinary
    // floating-point roundoff to exceed it, silently returning the zero
    // vector instead of a unit eigenvector for most of the spectrum.
    assert_case(
      r#"Round[Map[Norm, Eigenvectors[{{9., 0., 0.05, 0., 0., 0., 0.}, {0., 4., 0., 0.05, 0., 0., 0.}, {0.05, 0., 1., 0., 0.05, 0., 0.}, {0., 0.05, 0., 0., 0., 0.05, 0.}, {0., 0., 0.05, 0., 1., 0., 0.05}, {0., 0., 0., 0.05, 0., 4., 0.}, {0., 0., 0., 0., 0.05, 0., 9.}}]], 0.001]"#,
      r#"{1., 1., 1., 1., 1., 1., 1.}"#,
    );
  }
  // A repeated numeric eigenvalue's shifted matrix (A - λI) has a null
  // space spanning the whole eigenspace, so every occurrence of that
  // eigenvalue independently landed on the same first free-column vector
  // out of that shared null space instead of a second, independent one —
  // e.g. Eigensystem[N[IdentityMatrix[2]]] returned the same vector twice
  // rather than an orthonormal basis. This surfaced in a Wolfram
  // Demonstrations Project notebook whose Manipulate computes the ellipse
  // where a plane cuts a cylinder via Eigensystem of a symmetric 2x2
  // matrix: whenever the plane's normal and the cylinder's axis lined up,
  // that matrix became a scaled identity and the "ellipse" collapsed onto
  // a single line instead of a circle.
  #[test]
  fn eigensystem_float_identity_2x2_distinct_eigenvectors() {
    assert_case(
      r#"Eigensystem[N[IdentityMatrix[2]]]"#,
      r#"{{1., 1.}, {{-1., 0.}, {0., -1.}}}"#,
    );
  }
  #[test]
  fn eigenvectors_float_identity_3x3_distinct_eigenvectors() {
    assert_case(
      r#"Eigenvectors[N[IdentityMatrix[3]]]"#,
      r#"{{1., 0., 0.}, {0., 1., 0.}, {0., 0., 1.}}"#,
    );
  }
  // Same bug, but on a non-identity symmetric matrix (eigenvalues 4, 1, 1):
  // the two eigenvectors sharing the repeated eigenvalue 1 must come out
  // independent (nonzero norm, mutually orthogonal), not the same vector.
  #[test]
  fn eigenvectors_float_repeated_eigenvalue_orthogonal() {
    assert_case(
      r#"Round[
        With[{vs = Eigenvectors[{{2., 1., 1.}, {1., 2., 1.}, {1., 1., 2.}}]},
          {vs[[2]] . vs[[3]], Norm[vs[[2]]], Norm[vs[[3]]]}],
        0.0001]"#,
      r#"{0., 1., 1.}"#,
    );
  }
  // A *defective* (non-diagonalizable) float matrix's repeated eigenvalue
  // has a null space smaller than its multiplicity: the Gram-Schmidt fix
  // above must not fabricate a second eigenvector out of the inverse-
  // iteration fallback's shift residual once the real eigenvector is
  // subtracted out — it should fall back to the zero vector, matching the
  // exact-integer path's existing convention (see `defective_matrix`
  // above: `Eigenvectors[{{1, 1}, {0, 1}}]` == `{{1, 0}, {0, 0}}`).
  #[test]
  fn eigenvectors_float_defective_repeated_eigenvalue() {
    assert_case(
      r#"Eigenvectors[{{2., 1.}, {0., 2.}}]"#,
      r#"{{-1., 0.}, {0., 0.}}"#,
    );
  }
  #[test]
  fn inverse_1() {
    assert_case(
      r#"Inverse[{{1, 2, 0}, {2, 3, 0}, {3, 4, 1}}]"#,
      r#"{{-3, 2, 0}, {2, -1, 0}, {1, -2, 1}}"#,
    );
  }
  #[test]
  fn least_squares() {
    assert_case(
      r#"LeastSquares[{{1, 2}, {2, 3}, {5, 6}}, {1, 5, 3}]"#,
      r#"{-28 / 13, 31 / 13}"#,
    );
  }
  #[test]
  fn linear_solve_1() {
    assert_case(
      r#"LinearSolve[{{1, 1, 0}, {1, 0, 1}, {0, 1, 1}}, {1, 2, 3}]"#,
      r#"{0, 1, 2}"#,
    );
  }
  #[test]
  fn list_literal_4() {
    assert_case(
      r#"LinearSolve[{{1, 1, 0}, {1, 0, 1}, {0, 1, 1}}, {1, 2, 3}]; {{1, 1, 0}, {1, 0, 1}, {0, 1, 1}} . {0, 1, 2}"#,
      r#"{1, 2, 3}"#,
    );
  }
  #[test]
  fn linear_solve_2() {
    assert_case(
      r#"LinearSolve[{{1, 1, 0}, {1, 0, 1}, {0, 1, 1}}, {1, 2, 3}]; {{1, 1, 0}, {1, 0, 1}, {0, 1, 1}} . {0, 1, 2}; LinearSolve[{{1, 2, 3}, {4, 5, 6}, {7, 8, 9}}, {1, 1, 1}]"#,
      r#"{-1, 1, 0}"#,
    );
  }
  #[test]
  fn matrix_exp_1() {
    assert_case(
      r#"MatrixExp[{{0, 2}, {0, 1}}]"#,
      r#"{{1, 2*(-1 + E)}, {0, E}}"#,
    );
  }
  #[test]
  fn matrix_exp_2() {
    assert_case(
      r#"MatrixExp[{{0, 2}, {0, 1}}]; MatrixExp[{{1.5, 0.5}, {0.5, 2.0}}]"#,
      r#"{{5.162660242762233, 3.0295198346219987}, {3.0295198346219983, 8.192180077384233}}"#,
    );
  }
  #[test]
  fn matrix_function_diagonalizable_3x3() {
    // f(A) = V.f(D).V^-1 for exact matrices with a full eigenbasis
    assert_case(
      r#"MatrixFunction[Sin, {{4, -8, 1}, {5, -9, 1}, {4, -6, -1}}][[1, 3]]"#,
      r#"-Sin[2] + Sin[3]"#,
    );
    assert_case(
      r#"MatrixLog[{{2, 0, 0}, {1, 3, 0}, {0, 0, 1}}]"#,
      r#"{{Log[2], 0, 0}, {-Log[2] + Log[3], Log[3], 0}, {0, 0, 0}}"#,
    );
    // a defective matrix goes through its Jordan form
    assert_case(
      r#"MatrixExp[{{2, 1, 0}, {0, 2, 0}, {0, 0, 3}}]"#,
      r#"{{E^2, E^2, 0}, {0, E^2, 0}, {0, 0, E^3}}"#,
    );
  }
  #[test]
  fn matrix_exp_symbolic_scale() {
    assert_case(
      r#"Eigenvalues[{{4, -8, 1}, {5, -9, 1}, {4, -6, -1}} c]"#,
      r#"{-3*c, -2*c, -c}"#,
    );
    assert_case(
      r#"Eigenvectors[{{4, -8, 1}, {5, -9, 1}, {4, -6, -1}} c]"#,
      r#"{{1, 1, 1}, {1, 1, 2}, {3, 2, 1}}"#,
    );
    assert_case(
      r#"MatrixExp[{{4, -8, 1}, {5, -9, 1}, {4, -6, -1}} c][[1, 3]]"#,
      r#"-E^(-3*c) + E^(-2*c)"#,
    );
  }
  #[test]
  fn matrix_exp_repeated_eigenvalue() {
    // Jordan form f(M) = f'(λ)·M + (f(λ) − λ·f'(λ))·I; previously stayed
    // unevaluated for defective matrices
    assert_case(r#"MatrixExp[{{1, 1}, {0, 1}}]"#, r#"{{E, E}, {0, E}}"#);
    assert_case(
      r#"MatrixExp[{{4, 1}, {0, 4}}]"#,
      r#"{{E^4, E^4}, {0, E^4}}"#,
    );
  }

  // A zero-trace real 2x2 matrix has pure-imaginary eigenvalues ±i·b; its
  // exponential is the rotation matrix in Cos/Sin form, not a tangle of
  // complex exponentials.
  #[test]
  fn matrix_exp_pure_imaginary_eigenvalues() {
    assert_case(
      r#"MatrixExp[{{0, -1}, {1, 0}}]"#,
      r#"{{1/(2*E^I) + E^I/2, (-1/2*I)/E^I + I/2*E^I}, {I/2/E^I - I/2*E^I, 1/(2*E^I) + E^I/2}}"#,
    );
    assert_case(
      r#"MatrixExp[{{0, -2}, {2, 0}}]"#,
      r#"{{1/(2*E^(2*I)) + E^(2*I)/2, (-1/2*I)/E^(2*I) + I/2*E^(2*I)}, {I/2/E^(2*I) - I/2*E^(2*I), 1/(2*E^(2*I)) + E^(2*I)/2}}"#,
    );
  }
  // MatrixExp[m, v] computes the action MatrixExp[m].v on a vector.
  #[test]
  fn matrix_exp_on_vector() {
    // Diagonal matrix: each component is scaled by Exp of its eigenvalue.
    assert_case(r#"MatrixExp[{{1, 0}, {0, 2}}, {3, 5}]"#, r#"{3*E, 5*E^2}"#);
    assert_case(r#"MatrixExp[{{2, 0}, {0, 3}}, {1, 1}]"#, r#"{E^2, E^3}"#);
    // A nilpotent matrix gives an exact integer result.
    assert_case(r#"MatrixExp[{{0, 1}, {0, 0}}, {1, 1}]"#, r#"{2, 1}"#);
    // The zero matrix acts as the identity.
    assert_case(r#"MatrixExp[{{0, 0}, {0, 0}}, {2, 3}]"#, r#"{2, 3}"#);
  }
  // A non-square first argument emits MatrixExp::matsq and stays unevaluated.
  #[test]
  fn matrix_exp_on_vector_nonsquare() {
    assert_case(
      r#"MatrixExp[{{1, 2, 3}}, {1, 2}]"#,
      r#"MatrixExp[{{1, 2, 3}}, {1, 2}]"#,
    );
  }
  // A non-vector second argument emits MatrixExp::vector and stays unevaluated.
  #[test]
  fn matrix_exp_on_vector_nonvector() {
    assert_case(
      r#"MatrixExp[{{1, 0}, {0, 2}}, {{1, 0}, {0, 1}}]"#,
      r#"MatrixExp[{{1, 0}, {0, 2}}, {{1, 0}, {0, 1}}]"#,
    );
  }
  // MatrixFunction[f, m] applies a named scalar function to the matrix.
  #[test]
  fn matrix_function_diagonal() {
    assert_case(
      r#"MatrixFunction[Sqrt, {{2, 0}, {0, 8}}]"#,
      r#"{{Sqrt[2], 0}, {0, 2*Sqrt[2]}}"#,
    );
    assert_case(
      r#"MatrixFunction[Exp, {{1, 0}, {0, 2}}]"#,
      r#"{{E, 0}, {0, E^2}}"#,
    );
    assert_case(
      r#"MatrixFunction[Sin, {{0, 0}, {0, Pi/2}}]"#,
      r#"{{0, 0}, {0, 1}}"#,
    );
    assert_case(
      r#"MatrixFunction[Log, {{1, 0}, {0, E}}]"#,
      r#"{{0, 0}, {0, 1}}"#,
    );
  }
  // A 2x2 with distinct eigenvalues uses the Sylvester formula; an integer
  // result matches wolframscript exactly.
  #[test]
  fn matrix_function_sylvester_integer() {
    assert_case(
      r#"MatrixFunction[Sqrt, {{5, 4}, {4, 5}}]"#,
      r#"{{2, 1}, {1, 2}}"#,
    );
  }
  // A defective (repeated-eigenvalue) matrix with Exp uses the Jordan form.
  #[test]
  fn matrix_function_nilpotent_exp() {
    assert_case(
      r#"MatrixFunction[Exp, {{0, 1}, {0, 0}}]"#,
      r#"{{1, 1}, {0, 1}}"#,
    );
  }
  // A pure function applied to a diagonal matrix.
  #[test]
  fn matrix_function_pure_diagonal() {
    assert_case(
      r#"MatrixFunction[#^2 &, {{1, 0}, {0, 2}}]"#,
      r#"{{1, 0}, {0, 4}}"#,
    );
    assert_case(
      r#"MatrixFunction[1/# &, {{2, 0}, {0, 4}}]"#,
      r#"{{1/2, 0}, {0, 1/4}}"#,
    );
  }
  // A non-square argument emits MatrixFunction::matsq and stays unevaluated.
  #[test]
  fn matrix_function_nonsquare() {
    assert_case(
      r#"MatrixFunction[Exp, {{1, 2}, {3}}]"#,
      r#"MatrixFunction[Exp, {{1, 2}, {3}}]"#,
    );
  }
  #[test]
  fn matrix_log_diagonal() {
    assert_case(
      r#"MatrixLog[{{2, 0}, {0, 3}}]"#,
      r#"{{Log[2], 0}, {0, Log[3]}}"#,
    );
    assert_case(r#"MatrixLog[{{E, 0}, {0, E^2}}]"#, r#"{{1, 0}, {0, 2}}"#);
  }
  #[test]
  fn matrix_log_nilpotent_offset() {
    assert_case(r#"MatrixLog[{{1, 1}, {0, 1}}]"#, r#"{{0, 1}, {0, 0}}"#);
    assert_case(
      r#"MatrixLog[{{4, 1}, {0, 4}}]"#,
      r#"{{Log[4], 1/4}, {0, Log[4]}}"#,
    );
  }
  #[test]
  fn matrix_log_symmetric() {
    assert_case(
      r#"MatrixLog[{{2, 1}, {1, 2}}]"#,
      r#"{{Log[3]/2, Log[3]/2}, {Log[3]/2, Log[3]/2}}"#,
    );
  }
  #[test]
  fn matrix_log_singular_stays_unevaluated() {
    // Singular matrix: MatrixLog::fnand message, unevaluated result
    assert_case(
      r#"MatrixLog[{{1, 1}, {1, 1}}]"#,
      r#"MatrixLog[{{1, 1}, {1, 1}}]"#,
    );
  }
  #[test]
  fn matrix_power_1() {
    assert_case(
      r#"MatrixPower[{{1, 2}, {1, 1}}, 10]"#,
      r#"{{3363, 4756}, {2378, 3363}}"#,
    );
  }
  // Eigenvectors and Eigensystem of a matrix pencil {a, b} (a v == λ b v),
  // like Eigenvalues: the double pendulum's normal modes. wolframscript:
  // {{33.45929291125633, 5.740707088743667}, {{-0.5773502691896257,
  // 0.816496580927726}, {-0.5773502691896258, -0.816496580927726}}}.
  #[test]
  fn generalized_eigensystem() {
    assert_case(
      "{vals, vecs} = Eigensystem[{{{19.6, 0}, {0, 9.8}}, {{2., 1.}, {1., 1.}}}]; \
       {Max[Abs[vals - {33.45929291125633, 5.740707088743667}]] < 10^-12, \
       Max[Abs[Abs[vecs] - {{0.5773502691896257, 0.816496580927726}, \
       {0.5773502691896258, 0.816496580927726}}]] < 10^-12, \
       Eigenvalues[{{{2, 0}, {0, 1}}, {{2, 1}, {1, 1}}}]}",
      "{True, True, {2 + Sqrt[2], 2 - Sqrt[2]}}",
    );
  }

  #[test]
  fn matrix_power_2() {
    assert_case(
      r#"MatrixPower[{{1, 2}, {1, 1}}, 10]; MatrixPower[{{1, 2}, {2, 5}}, -3]"#,
      r#"{{169, -70}, {-70, 29}}"#,
    );
  }
  // Decompositions of a SparseArray work on its dense form; its exponential
  // and powers stay SparseArrays, as in Wolfram. A 1x1 machine matrix has the
  // machine unit vector.
  #[test]
  fn sparse_array_decompositions() {
    assert_case(
      "s = SparseArray[{{1, 2} -> 1., {2, 1} -> 1., {1, 1} -> 2.}]; \
       {Map[Head, {Eigensystem[s], SingularValueList[s], RowReduce[s], \
       LUDecomposition[s], QRDecomposition[s], SchurDecomposition[s], \
       MatrixExp[s], MatrixPower[s, 2]}], Normal[MatrixPower[s, 2]], \
       Eigensystem[SparseArray[{{1, 1} -> -7.}, {1, 1}]], \
       Eigensystem[{{-7}}]}",
      "{{List, List, List, List, List, List, SparseArray, SparseArray}, \
       {{5., 2.}, {2., 1.}}, {{-7.}, {{1.}}}, {{-7}, {{1}}}}",
    );
  }

  // A non-integer power (and any matrix function) of a diagonalizable
  // matrix goes through its eigensystem: V f(D) V^-1.
  #[test]
  fn matrix_power_fractional() {
    assert_case(
      "MatrixPower[{{2, 1}, {1, 2}}, 1/2]",
      "{{1/2 + Sqrt[3]/2, -1/2 + Sqrt[3]/2}, {-1/2 + Sqrt[3]/2, 1/2 + Sqrt[3]/2}}",
    );
    // wolframscript: {{0.5158091539374333, -0.08165898261441804}, …}.
    assert_case(
      "Max[Abs[MatrixPower[{{4., 1.}, {1., 3.}}, -1/2] - \
       {{0.5158091539374333, -0.08165898261441804}, \
       {-0.08165898261441804, 0.5974681365518514}}]] < 10^-14",
      "True",
    );
    assert_case(
      "Max[Abs[MatrixFunction[Sin[#] &, {{1., 2.}, {3., 4.}}] - \
       {{-0.4655814863137303, -0.14842445991317654}, \
       {-0.22263668986976481, -0.6882181761834951}}]] < 10^-14",
      "True",
    );
  }
  #[test]
  fn matrix_power_diagonal_symbolic_n() {
    assert_case(
      r#"MatrixPower[{{2, 0}, {0, 3}}, n]"#,
      r#"{{2^n, 0}, {0, 3^n}}"#,
    );
  }
  #[test]
  fn matrix_power_diagonal_symbolic_entries_and_n() {
    assert_case(
      r#"MatrixPower[{{a, 0}, {0, b}}, n]"#,
      r#"{{a^n, 0}, {0, b^n}}"#,
    );
  }
  #[test]
  fn matrix_power_3x3_diagonal_symbolic_n() {
    assert_case(
      r#"MatrixPower[{{2, 0, 0}, {0, 3, 0}, {0, 0, 5}}, n]"#,
      r#"{{2^n, 0, 0}, {0, 3^n, 0}, {0, 0, 5^n}}"#,
    );
  }
  #[test]
  fn matrix_power_non_diagonal_symbolic_n() {
    // Irrational eigenvalues give a closed form in Sqrt[33].
    assert_case(
      r#"Simplify[MatrixPower[{{1, 2}, {3, 4}}, n] /. n -> 3]"#,
      r#"{{37, 54}, {81, 118}}"#,
    );
  }

  // ─── Block-decomposable MatrixPower with symbolic n ───────────────
  //
  // A square matrix that splits into multiple connected components
  // (i.e. is block-diagonal after a row/column permutation) can be
  // raised to a symbolic power by handling each block independently:
  //
  //   - size-1 blocks: entry ↦ entry^n
  //   - size-2 blocks: closed-form
  //       M^n[i,j] = M[i,j] · (λ_1^n − λ_2^n) / (λ_1 − λ_2)   (i ≠ j)
  //       M^n[i,i] = (M[i,i] − λ_2)·λ_1^n / (λ_1 − λ_2)
  //                + (λ_1 − M[i,i])·λ_2^n / (λ_1 − λ_2)

  #[test]
  fn matrix_power_audit_3x3_block_symbolic_n() {
    // Audit case: 1×1 block at index 1 (eigenvalue 2) and a 2×2 block
    // {{0, 1}, {-1, 0}} on indices 0, 2 (eigenvalues ±I). As in
    // wolframscript, `I/2*I^n` stays apart and the terms are in
    // canonical order.
    assert_case(
      r#"MatrixPower[{{0, 0, 1}, {0, 2, 0}, {-1, 0, 0}}, n]"#,
      r#"{{(-I)^n/2 + I^n/2, 0, I/2*(-I)^n - I/2*I^n}, {0, 2^n, 0}, {(-1/2*I)*(-I)^n + I/2*I^n, 0, (-I)^n/2 + I^n/2}}"#,
    );
  }

  #[test]
  fn matrix_power_block_2x2_2x2_symbolic_n() {
    // Two disjoint 2×2 blocks at indices {0, 1} and {2, 3}.
    // Each 2×2 has trace 0, det 1 ⇒ eigenvalues ±I, same closed form.
    assert_case(
      r#"MatrixPower[{{0, 1, 0, 0}, {-1, 0, 0, 0}, {0, 0, 0, 1}, {0, 0, -1, 0}}, n]"#,
      r#"{{(-I)^n/2 + I^n/2, I/2*(-I)^n - I/2*I^n, 0, 0}, {(-1/2*I)*(-I)^n + I/2*I^n, (-I)^n/2 + I^n/2, 0, 0}, {0, 0, (-I)^n/2 + I^n/2, I/2*(-I)^n - I/2*I^n}, {0, 0, (-1/2*I)*(-I)^n + I/2*I^n, (-I)^n/2 + I^n/2}}"#,
    );
  }

  #[test]
  fn matrix_power_rotation_symbolic_n() {
    // Gaussian-rational eigenvalues ±I, ±2 I, 1/2 ± I.
    assert_case(
      r#"MatrixPower[{{0, 1}, {-1, 0}}, n]"#,
      r#"{{(-I)^n/2 + I^n/2, I/2*(-I)^n - I/2*I^n}, {(-1/2*I)*(-I)^n + I/2*I^n, (-I)^n/2 + I^n/2}}"#,
    );
    assert_case(
      r#"MatrixPower[{{0, 2}, {-2, 0}}, n]"#,
      r#"{{(-I)^n*2^(-1 + n) + I^n*2^(-1 + n), I*(-I)^n*2^(-1 + n) - I*I^n*2^(-1 + n)}, {(-I)^(1 + n)*2^(-1 + n) + I^(1 + n)*2^(-1 + n), (-I)^n*2^(-1 + n) + I^n*2^(-1 + n)}}"#,
    );
    assert_case(
      r#"MatrixPower[{{1/2, 1}, {-1, 1/2}}, n]"#,
      r#"{{(1 - 2*I)^n*2^(-1 - n) + (1 + 2*I)^n*2^(-1 - n), I*(1 - 2*I)^n*2^(-1 - n) - I*(1 + 2*I)^n*2^(-1 - n)}, {-I*(1 - 2*I)^n*2^(-1 - n) + I*(1 + 2*I)^n*2^(-1 - n), (1 - 2*I)^n*2^(-1 - n) + (1 + 2*I)^n*2^(-1 - n)}}"#,
    );
  }

  // Verifying that substituting integer values into the symbolic result
  // gives the same answer as `MatrixPower` with that integer directly.
  // This sanity-checks that the closed-form formula is correct even when
  // its display differs from wolframscript's.
  #[test]
  fn matrix_power_audit_consistent_at_n_4() {
    assert_case(
      r#"r = MatrixPower[{{0, 0, 1}, {0, 2, 0}, {-1, 0, 0}}, n]; r /. n -> 4"#,
      r#"{{1, 0, 0}, {0, 16, 0}, {0, 0, 1}}"#,
    );
  }

  #[test]
  fn matrix_power_audit_consistent_at_n_5() {
    assert_case(
      r#"r = MatrixPower[{{0, 0, 1}, {0, 2, 0}, {-1, 0, 0}}, n]; r /. n -> 5"#,
      r#"{{0, 0, 1}, {0, 32, 0}, {-1, 0, 0}}"#,
    );
  }
  #[test]
  fn matrix_rank_1() {
    assert_case(r#"MatrixRank[{{1, 2, 3}, {4, 5, 6}, {7, 8, 9}}]"#, r#"2"#);
  }
  #[test]
  fn matrix_rank_2() {
    assert_case(
      r#"MatrixRank[{{1, 2, 3}, {4, 5, 6}, {7, 8, 9}}]; MatrixRank[{{1, 1, 0}, {1, 0, 1}, {0, 1, 1}}]"#,
      r#"3"#,
    );
  }
  #[test]
  fn matrix_rank_3() {
    assert_case(
      r#"MatrixRank[{{1, 2, 3}, {4, 5, 6}, {7, 8, 9}}]; MatrixRank[{{1, 1, 0}, {1, 0, 1}, {0, 1, 1}}]; MatrixRank[{{a, b}, {3 a, 3 b}}]"#,
      r#"1"#,
    );
  }
  #[test]
  fn null_space_1() {
    assert_case(
      r#"NullSpace[{{1, 2, 3}, {4, 5, 6}, {7, 8, 9}}]"#,
      r#"{{1, -2, 1}}"#,
    );
  }
  #[test]
  fn null_space_2() {
    assert_case(
      r#"NullSpace[{{1, 2, 3}, {4, 5, 6}, {7, 8, 9}}]; A = {{1, 1, 0}, {1, 0, 1}, {0, 1, 1}}; NullSpace[A]"#,
      r#"{}"#,
    );
  }
  #[test]
  fn matrix_rank_4() {
    assert_case(
      r#"NullSpace[{{1, 2, 3}, {4, 5, 6}, {7, 8, 9}}]; A = {{1, 1, 0}, {1, 0, 1}, {0, 1, 1}}; NullSpace[A]; MatrixRank[A]"#,
      r#"3"#,
    );
  }
  #[test]
  fn pseudo_inverse_1() {
    assert_case(
      r#"PseudoInverse[{{1, 2}, {2, 3}, {3, 4}}]"#,
      r#"{{-11 / 6, -1 / 3, 7 / 6}, {4 / 3, 1 / 3, -2 / 3}}"#,
    );
  }
  #[test]
  fn pseudo_inverse_machine_rank_tolerance() {
    // Singular values up to 100 $MachineEpsilon times the largest count
    // as zero, as in wolframscript.
    assert_eq!(
      woxi::interpret("PseudoInverse[{{1., 0.}, {0., 2.2*^-14}}]").unwrap(),
      "{{1., 0.}, {0., 0.}}"
    );
    assert_eq!(
      woxi::interpret("PseudoInverse[{{1., 0.}, {0., 2.25*^-14}}]").unwrap(),
      "{{1., 0.}, {0., 4.4444444444444445*^13}}"
    );
    // A numerically singular matrix is not inverted into huge entries.
    assert_eq!(
      woxi::interpret(
        "Max[Abs[PseudoInverse[{{1., 2.}, {2., 4.0000000000001}}] - \
         {{0.04, 0.08}, {0.08, 0.16}}]] < 10^-12"
      )
      .unwrap(),
      "True"
    );
  }

  #[test]
  fn singular_values_below_gram_resolution() {
    assert_eq!(
      woxi::interpret("SingularValueList[{{1., 0.}, {0., 3.*^-14}}]").unwrap(),
      "{1., 3.*^-14}"
    );
    assert_eq!(
      woxi::interpret("SingularValueList[{{1., 0.}, {0., 2.*^-14}}]").unwrap(),
      "{1.}"
    );
    assert_eq!(
      woxi::interpret(
        "SingularValueDecomposition[{{1., 0.}, {0., 2.25*^-14}}][[2]]"
      )
      .unwrap(),
      "{{1., 0.}, {0., 2.25*^-14}}"
    );
  }

  #[test]
  fn pseudo_inverse_wide_matrix() {
    // Regression: a wide (ncols > nrows) full-row-rank matrix used the right
    // one-sided formula M^T (M M^T)^{-1}. Previously the left formula ran
    // first, inverting the singular ncols×ncols product — yielding all
    // Indeterminate (and hanging for large ncols).
    assert_case(
      r#"PseudoInverse[{{1, 0, 0}, {0, 1, 0}}]"#,
      r#"{{1, 0}, {0, 1}, {0, 0}}"#,
    );
  }
  #[test]
  fn pseudo_inverse_2() {
    assert_case(
      r#"PseudoInverse[{{1, 2}, {2, 3}, {3, 4}}]; PseudoInverse[{{1, 2, 0}, {2, 3, 0}, {3, 4, 1}}]"#,
      r#"{{-3, 2, 0}, {2, -1, 0}, {1, -2, 1}}"#,
    );
  }
  #[test]
  fn pseudo_inverse_3() {
    assert_case(
      r#"PseudoInverse[{{1, 2}, {2, 3}, {3, 4}}]; PseudoInverse[{{1, 2, 0}, {2, 3, 0}, {3, 4, 1}}]; PseudoInverse[{{1.0, 2.5}, {2.5, 1.0}}]"#,
      r#"{{-0.19047619047619055, 0.4761904761904761}, {0.4761904761904762, -0.1904761904761904}}"#,
    );
  }
  #[test]
  fn qr_decomposition() {
    assert_case(
      r#"QRDecomposition[{{1, 2}, {3, 4}, {5, 6}}]"#,
      r#"{{{1/Sqrt[35], 3/Sqrt[35], Sqrt[5/7]}, {13/Sqrt[210], 2*Sqrt[2/105], -Sqrt[5/42]}}, {{Sqrt[35], 44/Sqrt[35]}, {0, 2*Sqrt[6/35]}}}"#,
    );
  }
  // A column in the span of the earlier ones adds no row to Q or R.
  #[test]
  fn qr_decomposition_exact_rank_deficient() {
    assert_case(
      r#"QRDecomposition[{{1, 1}, {1, 1}}]"#,
      r#"{{{1/Sqrt[2], 1/Sqrt[2]}}, {{Sqrt[2], Sqrt[2]}}}"#,
    );
    assert_case(
      r#"QRDecomposition[{{0, 1}, {0, 1}}]"#,
      r#"{{{1/Sqrt[2], 1/Sqrt[2]}}, {{0, Sqrt[2]}}}"#,
    );
    assert_case(
      r#"QRDecomposition[{{1, 2, 3}, {2, 4, 5}, {3, 6, 7}}]"#,
      r#"{{{1/Sqrt[14], Sqrt[2/7], 3/Sqrt[14]}, {4/Sqrt[21], 1/Sqrt[21], -2/Sqrt[21]}}, {{Sqrt[14], 2*Sqrt[14], 17*Sqrt[2/7]}, {0, 0, Sqrt[3/7]}}}"#,
    );
    assert_case(
      r#"QRDecomposition[{{0, 0}, {0, 0}}]"#,
      r#"{{{1, 0}}, {{0, 0}}}"#,
    );
  }
  // Machine matrices are factored by Householder reflections (LAPACK's
  // signs: R's diagonal is -Sign[a_ii] times the column norm), so a
  // rank-deficient one still gets Min[rows, cols] orthonormal Q rows
  // instead of Indeterminate ones.
  #[test]
  fn qr_decomposition_machine_householder() {
    assert_case(
      r#"QRDecomposition[{{1., 0.}, {0., 0.}}]"#,
      r#"{{{1., 0.}, {0., 1.}}, {{1., 0.}, {0., 0.}}}"#,
    );
    assert_case(
      r#"QRDecomposition[{{0., 0.}, {0., 0.}}]"#,
      r#"{{{1., 0.}, {0., 1.}}, {{0., 0.}, {0., 0.}}}"#,
    );
    assert_case(
      r#"{q, r} = QRDecomposition[{{1., 2.}, {3., 4.}, {5., 6.}}]; {Round[{q, r}, 10.^-12], Dimensions /@ {q, r}}"#,
      r#"{{{{-0.16903085094599998, -0.5070925528369999, -0.845154254729}, {0.8970852271449999, 0.276026223737, -0.345032779671}}, {{-5.9160797831, -7.437357441611}, {0., 0.828078671211}}}, {{2, 3}, {2, 2}}}"#,
    );
    assert_case(
      r#"{q, r} = QRDecomposition[{{1., 2., 0., 0.}, {3., 4., 0., 0.}, {5., 6., 0., 0.}, {7., 8., 0., 0.}}]; {Chop[q . Transpose[q] - IdentityMatrix[4]], Chop[Transpose[q] . r - {{1., 2., 0., 0.}, {3., 4., 0., 0.}, {5., 6., 0., 0.}, {7., 8., 0., 0.}}], Round[Diagonal[r], 10.^-9]}"#,
      r#"{{{0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}}, {{0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}}, {-9.16515139, -0.975900073, 0., 0.}}"#,
    );
  }
  // Complex matrices use the Hermitian inner product and conjugated q
  // rows (ConjugateTranspose[q].r == m). The plain dot product previously
  // made the norm of (1, I) zero, producing ComplexInfinity garbage.
  // Both expected outputs verified against wolframscript 15.0.
  #[test]
  fn qr_decomposition_complex_hermitian_inner_product() {
    assert_case(
      r#"QRDecomposition[{{2, I}, {-I, 2}}]"#,
      r#"{{{2/Sqrt[5], I/Sqrt[5]}, {I/Sqrt[5], 2/Sqrt[5]}}, {{Sqrt[5], (4*I)/Sqrt[5]}, {0, 3/Sqrt[5]}}}"#,
    );
    // Value check that sidesteps a printer-form difference for -I/Sqrt[2]
    // (wolframscript agrees this SameQ is True)
    assert_case(
      r#"QRDecomposition[{{1, I}, {I, 1}}] === {{{1/Sqrt[2], -I/Sqrt[2]}, {-I/Sqrt[2], 1/Sqrt[2]}}, {{Sqrt[2], 0}, {0, Sqrt[2]}}}"#,
      r#"True"#,
    );
  }
  #[test]
  fn row_reduce_1() {
    assert_case(
      r#"RowReduce[{{1, 0, a}, {1, 1, b}}]"#,
      r#"{{1, 0, a}, {0, 1, -a + b}}"#,
    );
  }
  #[test]
  fn row_reduce_2() {
    assert_case(
      r#"RowReduce[{{1, 0, a}, {1, 1, b}}]; RowReduce[{{1, 2, 3}, {4, 5, 6}, {7, 8, 9}}] // MatrixForm"#,
      r#"MatrixForm[{{1, 0, -1}, {0, 1, 2}, {0, 0, 0}}]"#,
    );
  }
  #[test]
  fn singular_value_decomposition() {
    assert_case(
      r#"SingularValueDecomposition[{{1.5, 2.0}, {2.5, 3.0}}]"#,
      r#"{{{-0.5389535334972083, 0.8423354965397537}, {-0.8423354965397537, -0.5389535334972083}}, {{4.63555452966064, 0.}, {0., 0.10786196059193043}}, {{-0.6286775450376474, -0.7776660879615599}, {-0.7776660879615598, 0.6286775450376474}}}"#,
    );
  }
  #[test]
  fn singular_value_decomposition_rank_deficient() {
    // A zero singular value must not produce Indeterminate entries in U,
    // and U.Σ.V' must still reproduce the matrix.
    assert_case(
      r#"{u, s, v} = SingularValueDecomposition[{{0, 0}, {2, 1}}]; {FreeQ[u, Indeterminate], s[[2, 2]], Chop[u . s . Transpose[v]]}"#,
      r#"{True, 0., {{0, 0}, {2., 1.}}}"#,
    );
  }
  #[test]
  fn singular_value_decomposition_zero_matrix() {
    assert_case(
      r#"{u, s, v} = SingularValueDecomposition[{{0, 0}, {0, 0}}]; {FreeQ[{u, v}, Indeterminate], s, Chop[u . s . Transpose[v]]}"#,
      r#"{True, {{0., 0.}, {0., 0.}}, {{0, 0}, {0, 0}}}"#,
    );
  }
  #[test]
  fn singular_value_list_exact() {
    assert_case(
      r#"SingularValueList[{{1, 2}, {3, 4}}]"#,
      r#"{Sqrt[15 + Sqrt[221]], Sqrt[15 - Sqrt[221]]}"#,
    );
  }
  #[test]
  fn singular_value_list_drops_zero() {
    // Rank-2 matrix: only the nonzero singular values are returned
    assert_case(
      r#"SingularValueList[{{1, 2, 3}, {4, 5, 6}, {7, 8, 9}}]"#,
      r#"{Sqrt[(3*(95 + Sqrt[8881]))/2], Sqrt[(3*(95 - Sqrt[8881]))/2]}"#,
    );
  }
  // Rows of ~1e-160 entries made the Jacobi sweeps never converge (the
  // product of two column norms underflowed), and the Gram-matrix fallback
  // returned a spurious tiny complex value; noise columns of a
  // rank-deficient matrix are not rotated forever either.
  #[test]
  fn singular_value_list_tiny_rows() {
    assert_case(
      r#"Round[SingularValueList[{{1., 2., 3.}, {3., 4., 1.}, {1.*^-160, 2.*^-160, 1.*^-161}, {5.*^-161, 3.*^-160, 2.*^-160}}], 10.^-12]"#,
      r#"{5.935616750745, 2.183678957235}"#,
    );
    assert_case(
      r#"Round[SingularValueList[{{1., 2., 0.}, {3., 4., 1.*^-155}, {5., 7., 0.}}], 10.^-12]"#,
      r#"{10.191428257097, 0.367137685944}"#,
    );
    assert_case(
      r#"m = Table[N[Sin[i + j] + Cos[i j]/10], {i, 19}, {j, 16}]; m[[17 ;; 19]] *= 10.^-155; Length[SingularValueList[m]]"#,
      r#"16"#,
    );
  }
  #[test]
  fn singular_value_list_rank_one() {
    assert_case(r#"SingularValueList[{{1, 1}, {1, 1}}]"#, r#"{2}"#);
  }
  #[test]
  fn singular_value_list_integer_results() {
    assert_case(r#"SingularValueList[{{3, 0}, {0, 2}}]"#, r#"{3, 2}"#);
    assert_case(r#"SingularValueList[{{0, -2}, {1, 0}}]"#, r#"{2, 1}"#);
  }
  #[test]
  fn singular_value_list_rectangular() {
    assert_case(
      r#"SingularValueList[{{1, 2, 3}, {4, 5, 6}}]"#,
      r#"{Sqrt[(91 + Sqrt[8065])/2], Sqrt[(91 - Sqrt[8065])/2]}"#,
    );
  }
  #[test]
  fn singular_value_list_machine_precision() {
    assert_case(r#"SingularValueList[{{3., 0.}, {0., 4.}}]"#, r#"{4., 3.}"#);
    // Numerically singular: the zero singular value is dropped
    assert_case(r#"SingularValueList[{{1., 2.}, {2., 4.}}]"#, r#"{5.}"#);
  }
  #[test]
  fn singular_value_list_k_largest() {
    assert_case(
      r#"SingularValueList[{{1, 2}, {3, 4}}, 1]"#,
      r#"{Sqrt[15 + Sqrt[221]]}"#,
    );
    // Negative k: the |k| smallest
    assert_case(
      r#"SingularValueList[{{1, 2}, {3, 4}}, -1]"#,
      r#"{Sqrt[15 - Sqrt[221]]}"#,
    );
  }
  #[test]
  fn tr_1() {
    assert_case(r#"Tr[{{1, 2, 3}, {4, 5, 6}, {7, 8, 9}}]"#, r#"15"#);
  }
  #[test]
  fn tr_2() {
    assert_case(
      r#"Tr[{{1, 2, 3}, {4, 5, 6}, {7, 8, 9}}]; Tr[{{a, b, c}, {d, e, f}, {g, h, i}}]"#,
      r#"a + e + i"#,
    );
  }
  // Tr of a SparseArray traces its dense form.
  #[test]
  fn tr_sparse_array() {
    assert_case(
      r#"Tr[SparseArray[{{1, 1} -> 1, {2, 2} -> 5}, {2, 2}]]"#,
      r#"6"#,
    );
    assert_case(
      r#"Tr[SparseArray[{{1, 1} -> 1}, {2, 2}], List]"#,
      r#"{1, 0}"#,
    );
  }
  #[test]
  fn matrix_q_1() {
    assert_case(r#"MatrixQ[{{1, 3}, {4.0, 3/2}}, NumberQ]"#, r#"True"#);
  }
  #[test]
  fn matrix_q_2() {
    assert_case(
      r#"MatrixQ[{{1, 3}, {4.0, 3/2}}, NumberQ]; MatrixQ[{{1}, {1, 2}}] (* first row should have length two *)"#,
      r#"False"#,
    );
  }
  #[test]
  fn matrix_q_3() {
    assert_case(
      r#"MatrixQ[{{1, 3}, {4.0, 3/2}}, NumberQ]; MatrixQ[{{1}, {1, 2}}] (* first row should have length two *); MatrixQ[Array[a, {1, 1, 2}]]"#,
      r#"False"#,
    );
  }
  #[test]
  fn matrix_q_4() {
    assert_case(
      r#"MatrixQ[{{1, 3}, {4.0, 3/2}}, NumberQ]; MatrixQ[{{1}, {1, 2}}] (* first row should have length two *); MatrixQ[Array[a, {1, 1, 2}]]; MatrixQ[{{1, 2}, {3, 4 + 5}}, Positive]"#,
      r#"True"#,
    );
  }
  #[test]
  fn matrix_q_5() {
    assert_case(
      r#"MatrixQ[{{1, 3}, {4.0, 3/2}}, NumberQ]; MatrixQ[{{1}, {1, 2}}] (* first row should have length two *); MatrixQ[Array[a, {1, 1, 2}]]; MatrixQ[{{1, 2}, {3, 4 + 5}}, Positive]; MatrixQ[{{1, 2 I}, {3, 4 + 5}}, Positive]"#,
      r#"False"#,
    );
  }
  #[test]
  fn vector_q() {
    assert_case(r#"VectorQ[{a, b, c}]"#, r#"True"#);
  }
  #[test]
  fn cross_1() {
    assert_case(
      r#"Cross[{x1, y1, z1}, {x2, y2, z2}]"#,
      r#"{-(y2*z1) + y1*z2, x2*z1 - x1*z2, -(x2*y1) + x1*y2}"#,
    );
  }
  #[test]
  fn cross_2() {
    assert_case(
      r#"Cross[{x1, y1, z1}, {x2, y2, z2}]; Cross[{x, y}]"#,
      r#"{-y, x}"#,
    );
  }
  #[test]
  fn set_3() {
    assert_case(
      r#"Cross[{x1, y1, z1}, {x2, y2, z2}]; Cross[{x, y}]; v1 = {1, Sqrt[3]}; v2 = Cross[v1]"#,
      r#"{-Sqrt[3], 1}"#,
    );
  }
  #[test]
  fn norm_1() {
    assert_case(
      r#"Norm[{x, y, z}]"#,
      r#"Sqrt[Abs[x] ^ 2 + Abs[y] ^ 2 + Abs[z] ^ 2]"#,
    );
  }
  #[test]
  fn norm_2() {
    assert_case(r#"Norm[{x, y, z}]; Norm[{3, 4}, 2]"#, r#"5"#);
  }
  #[test]
  fn norm_3() {
    assert_case(
      r#"Norm[{x, y, z}]; Norm[{3, 4}, 2]; Norm[{10, 100, 200}, 1]"#,
      r#"310"#,
    );
  }
  #[test]
  fn norm_4() {
    assert_case(
      r#"Norm[{x, y, z}]; Norm[{3, 4}, 2]; Norm[{10, 100, 200}, 1]; Norm[{x, y, z}, Infinity]"#,
      r#"Max[Abs[x], Abs[y], Abs[z]]"#,
    );
  }
  #[test]
  fn norm_5() {
    assert_case(
      r#"Norm[{x, y, z}]; Norm[{3, 4}, 2]; Norm[{10, 100, 200}, 1]; Norm[{x, y, z}, Infinity]; Norm[{-100, 2, 3, 4}, Infinity]"#,
      r#"100"#,
    );
  }
  #[test]
  fn norm_6() {
    assert_case(
      r#"Norm[{x, y, z}]; Norm[{3, 4}, 2]; Norm[{10, 100, 200}, 1]; Norm[{x, y, z}, Infinity]; Norm[{-100, 2, 3, 4}, Infinity]; Norm[1 + I]"#,
      r#"Sqrt[2]"#,
    );
  }
  #[test]
  fn norm_7() {
    // Norm[matrix, "Frobenius"] sums Abs[a_ij]^2 over every entry. Also
    // exercises Array's pure-function call path so `Subscript[a, ##] &`
    // expands to `Subscript[a, i, j]`.
    assert_case(
      r#"Norm[{x, y, z}]; Norm[{3, 4}, 2]; Norm[{10, 100, 200}, 1]; Norm[{x, y, z}, Infinity]; Norm[{-100, 2, 3, 4}, Infinity]; Norm[1 + I]; Norm[Array[Subscript[a, ##] &, {2, 2}], "Frobenius"]"#,
      r#"Sqrt[Abs[Subscript[a, 1, 1]]^2 + Abs[Subscript[a, 1, 2]]^2 + Abs[Subscript[a, 2, 1]]^2 + Abs[Subscript[a, 2, 2]]^2]"#,
    );
  }
  // For a vector or scalar the "Frobenius" norm is the ordinary 2-norm
  // (Abs for a scalar), not a p-norm with the string treated as p.
  #[test]
  fn norm_frobenius_vector_and_scalar() {
    assert_case(r#"Norm[{3, 4}, "Frobenius"]"#, r#"5"#);
    assert_case(r#"Norm[{1, 2, 2}, "Frobenius"]"#, r#"3"#);
    assert_case(r#"Norm[-5, "Frobenius"]"#, r#"5"#);
    assert_case(r#"Norm[{1., 2.}, "Frobenius"]"#, r#"2.23606797749979"#);
  }
  // An out-of-range norm parameter emits Norm::ptype and stays unevaluated:
  // a numeric p < 1 for a vector, or a non-{1,2,Infinity,"Frobenius"} value
  // for a matrix. A symbolic p is still kept symbolic.
  #[test]
  fn norm_invalid_parameter_emits_ptype() {
    for input in [
      r#"Norm[{1, 2, 3}, 0.5]"#,
      r#"Norm[3, 0.5]"#,
      r#"Norm[{{1, 2}, {3, 4}}, 3]"#,
      r#"Norm[{{1, 2}, {3, 4}}, "Nuclear"]"#,
    ] {
      let r = woxi::interpret_with_stdout(input).unwrap();
      assert!(
        r.warnings.iter().any(|w| w.contains("Norm::ptype")),
        "expected ptype for {input}, got {:?}",
        r.warnings
      );
    }
    // A symbolic p is not rejected.
    assert_case(r#"Norm[{1, 2, 3}, p]"#, r#"(1 + 2^p + 3^p)^p^(-1)"#);
  }
  #[test]
  fn norm_empty_vector_emits_nvm() {
    // Norm[{}] has no value: it stays unevaluated (with Norm::nvm) rather
    // than collapsing to 0. (wolframscript parity)
    assert_case(r#"Norm[{}]"#, r#"Norm[{}]"#);
  }
  #[test]
  fn norm_rank_three_tensor_emits_nvm() {
    // Norm accepts only scalars, vectors and matrices. A rank-3 array is
    // rejected with Norm::nvm and stays unevaluated rather than threading the
    // matrix-norm formula over the inner vectors. (wolframscript parity)
    assert_case(r#"Norm[{{{1, 2}}}]"#, r#"Norm[{{{1, 2}}}]"#);
  }
  #[test]
  fn norm_rank_four_tensor_emits_nvm() {
    assert_case(r#"Norm[{{{{1}}}}]"#, r#"Norm[{{{{1}}}}]"#);
  }
  // An inexact (Real) vector gives an inexact norm even at a whole-number
  // value: Norm[{3., 4.}] is 5., not the exact 5. Exact vectors are
  // unchanged. Per wolframscript.
  #[test]
  fn norm_inexact_vector_stays_real() {
    assert_case(r#"Norm[{3., 4.}]"#, r#"5."#);
    assert_case(r#"Head[Norm[{3., 4.}]]"#, r#"Real"#);
    assert_case(r#"Norm[{6., 8.}, 1]"#, r#"14."#);
    assert_case(r#"Norm[{3., 4.}, Infinity]"#, r#"4."#);
    // An exact vector still gives an exact integer.
    assert_case(r#"Norm[{3, 4}]"#, r#"5"#);
  }
  #[test]
  fn kronecker_product_1() {
    assert_case(
      r#"a = {{a11, a12}, {a21, a22}}; b = {{b11, b12}, {b21, b22}}; KroneckerProduct[a, b]"#,
      r#"{{a11*b11, a11*b12, a12*b11, a12*b12}, {a11*b21, a11*b22, a12*b21, a12*b22}, {a21*b11, a21*b12, a22*b11, a22*b12}, {a21*b21, a21*b22, a22*b21, a22*b22}}"#,
    );
  }
  #[test]
  fn kronecker_product_2() {
    assert_case(
      r#"a = {{a11, a12}, {a21, a22}}; b = {{b11, b12}, {b21, b22}}; KroneckerProduct[a, b]; a = {{0, 1}, {-1, 0}}; b = {{1, 2}, {3, 4}}; KroneckerProduct[a, b] // MatrixForm"#,
      r#"MatrixForm[{{0, 0, 1, 2}, {0, 0, 3, 4}, {-1, -2, 0, 0}, {-3, -4, 0, 0}}]"#,
    );
  }
  #[test]
  fn normalize_1() {
    assert_case(
      r#"Normalize[{1, 1, 1, 1}]"#,
      r#"{1 / 2, 1 / 2, 1 / 2, 1 / 2}"#,
    );
  }
  #[test]
  fn normalize_2() {
    assert_case(
      r#"Normalize[{1, 1, 1, 1}]; Normalize[1 + I]"#,
      r#"(1 + I)/Sqrt[2]"#,
    );
  }
  /// A machine-real vector is scaled as `v/norm`, which is a multiply by
  /// the reciprocal — dividing instead moves the last bit of every
  /// component. A component that lands on a whole number stays a real.
  #[test]
  fn normalize_machine_reals_scale_by_the_reciprocal() {
    assert_case(r#"Normalize[{3., 4.}]"#, r#"{0.6000000000000001, 0.8}"#);
    assert_case(r#"Normalize[{4., -3.}]"#, r#"{0.8, -0.6000000000000001}"#);
    assert_case(r#"Normalize[{3., 4.}/7]"#, r#"{0.6, 0.8}"#);
    assert_case(
      r#"Normalize[{0.1, 0.7, -0.3}]"#,
      r#"{0.13018891098082386, 0.9113223768657669, -0.3905667329424716}"#,
    );
    // Not `{-1, 0}`: normalizing machine reals gives machine reals.
    assert_case(r#"Normalize[{-2.5, 0.}]"#, r#"{-1., 0.}"#);
  }

  /// `Divide` of an inexact complex is one IEEE division per component,
  /// not the reciprocal multiply the infix `/` performs.
  #[test]
  fn divide_of_an_inexact_complex_is_component_wise() {
    assert_case(r#"Divide[3. + 4. I, 5.]"#, r#"0.6 + 0.8*I"#);
    assert_case(r#"Divide[3. + 4. I, 5]"#, r#"0.6 + 0.8*I"#);
    assert_case(r#"Divide[3 + 4 I, 5.]"#, r#"0.6 + 0.8*I"#);
    assert_case(r#"Normalize[3. + 4. I]"#, r#"0.6 + 0.8*I"#);
    // The infix form is `Times[a, Power[b, -1]]`, which rounds differently.
    assert_case(r#"(3. + 4. I)/5."#, r#"0.6000000000000001 + 0.8*I"#);
    // Exact operands stay exact.
    assert_case(r#"Divide[3 + 4 I, 5]"#, r#"3/5 + (4*I)/5"#);
  }

  #[test]
  fn projection_1() {
    assert_case(r#"Projection[{5, 6, 7}, {1, 0, 0}]"#, r#"{5, 0, 0}"#);
  }
  #[test]
  fn projection_2() {
    assert_case(
      r#"Projection[{5, 6, 7}, {1, 0, 0}]; Projection[{2, 3}, {1, 2}]"#,
      r#"{8 / 5, 16 / 5}"#,
    );
  }
  #[test]
  fn projection_3() {
    assert_case(
      r#"Projection[{5, 6, 7}, {1, 0, 0}]; Projection[{2, 3}, {1, 2}]; Projection[{1.3, 2.1, 3.1}, {-0.3, 4.2, 5.3}]"#,
      r#"{-0.16276735050196423, 2.278742907027499, 2.8755565255347015}"#,
    );
  }
  #[test]
  fn projection_4() {
    assert_case(
      r#"Projection[{5, 6, 7}, {1, 0, 0}]; Projection[{2, 3}, {1, 2}]; Projection[{1.3, 2.1, 3.1}, {-0.3, 4.2, 5.3}]; Projection[{3 + I, 2, 2 - I}, {2, 4, 5 I}]"#,
      r#"{2/5 - (16*I)/45, 4/5 - (32*I)/45, 8/9 + I}"#,
    );
  }
  #[test]
  fn projection_5() {
    assert_case(
      r#"Projection[{5, 6, 7}, {1, 0, 0}]; Projection[{2, 3}, {1, 2}]; Projection[{1.3, 2.1, 3.1}, {-0.3, 4.2, 5.3}]; Projection[{3 + I, 2, 2 - I}, {2, 4, 5 I}]; Projection[{a, b, c}, {1, 1, 1}]"#,
      r#"{(a + b + c) / 3, (a + b + c) / 3, (a + b + c) / 3}"#,
    );
  }
  #[test]
  fn projection_symbolic_vectors() {
    // Projection[u, v] for unbound symbolic vectors expands to the
    // Hermitian projection formula:
    //   (Conjugate[v] . u / Conjugate[v] . v) * v
    // Wolframscript renders this as
    //   (v*Conjugate[v] . u)/Conjugate[v] . v
    assert_case(
      r#"Projection[u, v]"#,
      r#"(v*Conjugate[v] . u) / Conjugate[v] . v"#,
    );
  }
  #[test]
  fn unit_vector_1() {
    assert_case(r#"UnitVector[2]"#, r#"{0, 1}"#);
  }
  #[test]
  fn unit_vector_2() {
    assert_case(r#"UnitVector[2]; UnitVector[4, 3]"#, r#"{0, 0, 1, 0}"#);
  }
  #[test]
  fn vector_angle_1() {
    assert_case(r#"VectorAngle[{1, 0}, {0, 1}]"#, r#"Pi / 2"#);
  }
  #[test]
  fn vector_angle_2() {
    assert_case(
      r#"VectorAngle[{1, 0}, {0, 1}]; VectorAngle[{1, 2}, {3, 1}]"#,
      r#"Pi / 4"#,
    );
  }
  #[test]
  fn vector_angle_3() {
    assert_case(
      r#"VectorAngle[{1, 0}, {0, 1}]; VectorAngle[{1, 2}, {3, 1}]; VectorAngle[{1, 1, 0}, {1, 0, 1}]"#,
      r#"Pi / 3"#,
    );
  }
  #[test]
  fn matrix_exp_3() {
    // Wolframscript-matched expectation. mathics rendered the φ symbol
    // as the `\[Phi]` named-character escape and parenthesized `(I/2)`;
    // wolframscript -code emits the literal Unicode `ϕ` (U+03D5) and
    // drops the redundant `(I/2)` parens because `*` already binds
    // tighter than `/`.
    assert_case(
      r#"Table[PauliMatrix[i], {i, 1, 3}]; PauliMatrix[1] . PauliMatrix[2] == I PauliMatrix[3]; MatrixExp[I \[Phi]/2 PauliMatrix[3]]"#,
      "{{E^(I/2*\u{03D5}), 0}, {0, E^((-1/2*I)*\u{03D5})}}",
    );
  }
  #[test]
  fn greater() {
    assert_case(
      r#"Table[PauliMatrix[i], {i, 1, 3}]; PauliMatrix[1] . PauliMatrix[2] == I PauliMatrix[3]; MatrixExp[I \[Phi]/2 PauliMatrix[3]]; % /. \[Phi] -> 2 Pi"#,
      r#"Out[0]"#,
    );
  }
  #[test]
  fn box_matrix() {
    assert_case(
      r#"BoxMatrix[3]"#,
      r#"{{1, 1, 1, 1, 1, 1, 1}, {1, 1, 1, 1, 1, 1, 1}, {1, 1, 1, 1, 1, 1, 1}, {1, 1, 1, 1, 1, 1, 1}, {1, 1, 1, 1, 1, 1, 1}, {1, 1, 1, 1, 1, 1, 1}, {1, 1, 1, 1, 1, 1, 1}}"#,
    );
  }
  // BoxMatrix accepts a list of radii for a rectangular / n-D box of ones.
  #[test]
  fn box_matrix_radii_list() {
    // {1, 2}: 3 rows by 5 columns.
    assert_case(
      r#"BoxMatrix[{1, 2}]"#,
      r#"{{1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}}"#,
    );
    // A zero radius collapses that dimension to length 1.
    assert_case(r#"BoxMatrix[{0, 1}]"#, r#"{{1, 1, 1}}"#);
    // Three radii give a 3D box of shape (2ri+1).
    assert_case(r#"Dimensions[BoxMatrix[{1, 2, 1}]]"#, r#"{3, 5, 3}"#);
  }
  // BoxMatrix[r, w] centers the box in a w-wide grid of zeros, clipping it
  // when the grid is too small.
  #[test]
  fn box_matrix_in_a_width() {
    assert_case(
      r#"BoxMatrix[1, 5]"#,
      r#"{{0, 0, 0, 0, 0}, {0, 1, 1, 1, 0}, {0, 1, 1, 1, 0}, {0, 1, 1, 1, 0}, {0, 0, 0, 0, 0}}"#,
    );
    assert_case(r#"BoxMatrix[0, 3]"#, r#"{{0, 0, 0}, {0, 1, 0}, {0, 0, 0}}"#);
    // A grid no larger than the box is filled.
    assert_case(r#"BoxMatrix[1, 3]"#, r#"{{1, 1, 1}, {1, 1, 1}, {1, 1, 1}}"#);
    assert_case(r#"BoxMatrix[2, 3]"#, r#"{{1, 1, 1}, {1, 1, 1}, {1, 1, 1}}"#);
    assert_case(r#"BoxMatrix[2, 1]"#, r#"{{1}}"#);
    // Radii and widths may both be given per dimension.
    assert_case(
      r#"BoxMatrix[{1, 2}, 5]"#,
      r#"{{0, 0, 0, 0, 0}, {1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}, {0, 0, 0, 0, 0}}"#,
    );
    assert_case(
      r#"BoxMatrix[{1, 2}, {3, 5}]"#,
      r#"{{1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}}"#,
    );
  }
  // An even width has no center cell, so the element straddles the two
  // middle ones and comes out a cell wider than 2r+1.
  #[test]
  fn box_matrix_in_an_even_width() {
    assert_case(
      r#"BoxMatrix[0, 4]"#,
      r#"{{0, 0, 0, 0}, {0, 1, 1, 0}, {0, 1, 1, 0}, {0, 0, 0, 0}}"#,
    );
    assert_case(
      r#"BoxMatrix[1, 6]"#,
      r#"{{0, 0, 0, 0, 0, 0}, {0, 1, 1, 1, 1, 0}, {0, 1, 1, 1, 1, 0}, {0, 1, 1, 1, 1, 0}, {0, 1, 1, 1, 1, 0}, {0, 0, 0, 0, 0, 0}}"#,
    );
    assert_case(
      r#"BoxMatrix[1, 4]"#,
      r#"{{1, 1, 1, 1}, {1, 1, 1, 1}, {1, 1, 1, 1}, {1, 1, 1, 1}}"#,
    );
    assert_case(r#"BoxMatrix[0, 2]"#, r#"{{1, 1}, {1, 1}}"#);
  }
  #[test]
  fn box_matrix_rejects_a_non_positive_width() {
    let r = woxi::interpret_with_stdout("BoxMatrix[1, 0]").unwrap();
    assert_eq!(r.result, "BoxMatrix[1, 0]");
    assert!(
      r.warnings.iter().any(|w| w.contains("BoxMatrix::ilsmp")),
      "expected ilsmp, got {:?}",
      r.warnings
    );
  }
  // CrossMatrix is the n-dimensional cross structuring element.
  #[test]
  fn cross_matrix_scalar() {
    // A scalar radius gives a 2D cross in both directions.
    assert_case(r#"CrossMatrix[1]"#, r#"{{0, 1, 0}, {1, 1, 1}, {0, 1, 0}}"#);
    assert_case(r#"CrossMatrix[0]"#, r#"{{1}}"#);
    // A real radius is rounded.
    assert_case(
      r#"CrossMatrix[2.0]"#,
      r#"{{0, 0, 1, 0, 0}, {0, 0, 1, 0, 0}, {1, 1, 1, 1, 1}, {0, 0, 1, 0, 0}, {0, 0, 1, 0, 0}}"#,
    );
  }
  #[test]
  fn cross_matrix_radii_list() {
    // Different vertical and horizontal radii.
    assert_case(
      r#"CrossMatrix[{2, 1}]"#,
      r#"{{0, 1, 0}, {0, 1, 0}, {1, 1, 1}, {0, 1, 0}, {0, 1, 0}}"#,
    );
    // Three radii give a 3D cross.
    assert_case(
      r#"CrossMatrix[{1, 1, 1}]"#,
      r#"{{{0, 0, 0}, {0, 1, 0}, {0, 0, 0}}, {{0, 1, 0}, {1, 1, 1}, {0, 1, 0}}, {{0, 0, 0}, {0, 1, 0}, {0, 0, 0}}}"#,
    );
  }
  #[test]
  fn diagonal_matrix_1() {
    assert_case(
      r#"DiagonalMatrix[{1, 2, 3}]"#,
      r#"{{1, 0, 0}, {0, 2, 0}, {0, 0, 3}}"#,
    );
  }
  #[test]
  fn matrix_form_3() {
    assert_case(
      r#"DiagonalMatrix[{1, 2, 3}]; MatrixForm[%]"#,
      r#"MatrixForm[Out[0]]"#,
    );
  }
  #[test]
  fn diamond_matrix() {
    assert_case(
      r#"DiamondMatrix[3]"#,
      r#"{{0, 0, 0, 1, 0, 0, 0}, {0, 0, 1, 1, 1, 0, 0}, {0, 1, 1, 1, 1, 1, 0}, {1, 1, 1, 1, 1, 1, 1}, {0, 1, 1, 1, 1, 1, 0}, {0, 0, 1, 1, 1, 0, 0}, {0, 0, 0, 1, 0, 0, 0}}"#,
    );
  }
  // DiamondMatrix accepts a list of radii for a rectangular / n-D L1 ball.
  #[test]
  fn diamond_matrix_radii_list() {
    // Wider horizontally than vertically.
    assert_case(
      r#"DiamondMatrix[{2, 3}]"#,
      r#"{{0, 0, 0, 1, 0, 0, 0}, {0, 1, 1, 1, 1, 1, 0}, {1, 1, 1, 1, 1, 1, 1}, {0, 1, 1, 1, 1, 1, 0}, {0, 0, 0, 1, 0, 0, 0}}"#,
    );
    // Taller than wide.
    assert_case(
      r#"DiamondMatrix[{3, 2}]"#,
      r#"{{0, 0, 1, 0, 0}, {0, 1, 1, 1, 0}, {0, 1, 1, 1, 0}, {1, 1, 1, 1, 1}, {0, 1, 1, 1, 0}, {0, 1, 1, 1, 0}, {0, 0, 1, 0, 0}}"#,
    );
    // Equal radii reduce to the square diamond.
    assert_case(
      r#"DiamondMatrix[{2, 2}]"#,
      r#"{{0, 0, 1, 0, 0}, {0, 1, 1, 1, 0}, {1, 1, 1, 1, 1}, {0, 1, 1, 1, 0}, {0, 0, 1, 0, 0}}"#,
    );
    // Three radii give a 3D diamond (here the 3D cross).
    assert_case(
      r#"DiamondMatrix[{1, 1, 1}]"#,
      r#"{{{0, 0, 0}, {0, 1, 0}, {0, 0, 0}}, {{0, 1, 0}, {1, 1, 1}, {0, 1, 0}}, {{0, 0, 0}, {0, 1, 0}, {0, 0, 0}}}"#,
    );
  }
  // DiamondMatrix[r, w] centers the L1 ball the same way BoxMatrix centers
  // its box, including the even-width straddle.
  #[test]
  fn diamond_matrix_in_a_width() {
    assert_case(
      r#"DiamondMatrix[1, 5]"#,
      r#"{{0, 0, 0, 0, 0}, {0, 0, 1, 0, 0}, {0, 1, 1, 1, 0}, {0, 0, 1, 0, 0}, {0, 0, 0, 0, 0}}"#,
    );
    assert_case(
      r#"DiamondMatrix[0, 3]"#,
      r#"{{0, 0, 0}, {0, 1, 0}, {0, 0, 0}}"#,
    );
    assert_case(
      r#"DiamondMatrix[2, 3]"#,
      r#"{{1, 1, 1}, {1, 1, 1}, {1, 1, 1}}"#,
    );
    assert_case(
      r#"DiamondMatrix[1, 4]"#,
      r#"{{0, 0, 0, 0}, {0, 1, 1, 0}, {0, 1, 1, 0}, {0, 0, 0, 0}}"#,
    );
    assert_case(
      r#"DiamondMatrix[2, 6]"#,
      r#"{{0, 0, 0, 0, 0, 0}, {0, 0, 1, 1, 0, 0}, {0, 1, 1, 1, 1, 0}, {0, 1, 1, 1, 1, 0}, {0, 0, 1, 1, 0, 0}, {0, 0, 0, 0, 0, 0}}"#,
    );
    // Per-dimension radii scale each axis of the ball independently.
    assert_case(
      r#"DiamondMatrix[{1, 2}, 5]"#,
      r#"{{0, 0, 0, 0, 0}, {0, 0, 1, 0, 0}, {1, 1, 1, 1, 1}, {0, 0, 1, 0, 0}, {0, 0, 0, 0, 0}}"#,
    );
  }
  #[test]
  fn disk_matrix() {
    assert_case(
      r#"DiskMatrix[3]"#,
      r#"{{0, 0, 1, 1, 1, 0, 0}, {0, 1, 1, 1, 1, 1, 0}, {1, 1, 1, 1, 1, 1, 1}, {1, 1, 1, 1, 1, 1, 1}, {1, 1, 1, 1, 1, 1, 1}, {0, 1, 1, 1, 1, 1, 0}, {0, 0, 1, 1, 1, 0, 0}}"#,
    );
  }
  // DiskMatrix accepts a list of radii for an elliptical / n-D L2 ball.
  #[test]
  fn disk_matrix_radii_list() {
    // Wider than tall.
    assert_case(
      r#"DiskMatrix[{2, 3}]"#,
      r#"{{0, 1, 1, 1, 1, 1, 0}, {1, 1, 1, 1, 1, 1, 1}, {1, 1, 1, 1, 1, 1, 1}, {1, 1, 1, 1, 1, 1, 1}, {0, 1, 1, 1, 1, 1, 0}}"#,
    );
    // Tall and narrow.
    assert_case(
      r#"DiskMatrix[{1, 2}]"#,
      r#"{{0, 1, 1, 1, 0}, {1, 1, 1, 1, 1}, {0, 1, 1, 1, 0}}"#,
    );
    // Equal radii reduce to the round disk.
    assert_case(
      r#"DiskMatrix[{2, 2}]"#,
      r#"{{0, 1, 1, 1, 0}, {1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}, {0, 1, 1, 1, 0}}"#,
    );
    // Three radii give a 3D ball.
    assert_case(
      r#"DiskMatrix[{1, 1, 1}]"#,
      r#"{{{0, 1, 0}, {1, 1, 1}, {0, 1, 0}}, {{1, 1, 1}, {1, 1, 1}, {1, 1, 1}}, {{0, 1, 0}, {1, 1, 1}, {0, 1, 0}}}"#,
    );
  }
  #[test]
  fn identity_matrix() {
    assert_case(
      r#"IdentityMatrix[3]"#,
      r#"{{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}"#,
    );
  }
  #[test]
  fn diagonal_1() {
    assert_case(
      r#"Diagonal[{{1, 2, 3}, {4, 5, 6}, {7, 8, 9}}]"#,
      r#"{1, 5, 9}"#,
    );
  }
  #[test]
  fn diagonal_2() {
    assert_case(
      r#"Diagonal[{{1, 2, 3}, {4, 5, 6}, {7, 8, 9}}]; Diagonal[{{1, 2, 3}, {4, 5, 6}, {7, 8, 9}}, 1]"#,
      r#"{2, 6}"#,
    );
  }
  #[test]
  fn diagonal_3() {
    assert_case(
      r#"Diagonal[{{1, 2, 3}, {4, 5, 6}, {7, 8, 9}}]; Diagonal[{{1, 2, 3}, {4, 5, 6}, {7, 8, 9}}, 1]; Diagonal[{{1, 2, 3}, {4, 5, 6}, {7, 8, 9}}, -1]"#,
      r#"{4, 8}"#,
    );
  }
  #[test]
  fn diagonal_4() {
    assert_case(
      r#"Diagonal[{{1, 2, 3}, {4, 5, 6}, {7, 8, 9}}]; Diagonal[{{1, 2, 3}, {4, 5, 6}, {7, 8, 9}}, 1]; Diagonal[{{1, 2, 3}, {4, 5, 6}, {7, 8, 9}}, -1]; Diagonal[{{1, 2, 3}, {4, 5, 6}}]"#,
      r#"{1, 5}"#,
    );
  }
  #[test]
  fn diagonal_matrix_2() {
    assert_case(r#"DiagonalMatrix[a + b]"#, r#"DiagonalMatrix[a + b]"#);
  }
  #[test]
  fn dimensions_5() {
    assert_case(r#"Dimensions[{}]"#, r#"{0}"#);
  }
  #[test]
  fn dimensions_6() {
    assert_case(r#"Dimensions[{}]; Dimensions[{{}}]"#, r#"{1, 0}"#);
  }
  #[test]
  fn set_4() {
    assert_case(
      r#"Dimensions[{}]; Dimensions[{{}}]; A = {{ b ^ ( -1 / 2), 0}, {a * b ^ ( -1 / 2 ), b ^ ( 1 / 2 )}}"#,
      r#"{{1 / Sqrt[b], 0}, {a / Sqrt[b], Sqrt[b]}}"#,
    );
  }
  #[test]
  fn expr() {
    assert_case(
      r#"Dimensions[{}]; Dimensions[{{}}]; A = {{ b ^ ( -1 / 2), 0}, {a * b ^ ( -1 / 2 ), b ^ ( 1 / 2 )}}; A . Inverse[A]"#,
      r#"{{1, 0}, {0, 1}}"#,
    );
  }
  #[test]
  fn a() {
    assert_case(
      r#"Dimensions[{}]; Dimensions[{{}}]; A = {{ b ^ ( -1 / 2), 0}, {a * b ^ ( -1 / 2 ), b ^ ( 1 / 2 )}}; A . Inverse[A]; A"#,
      r#"{{1 / Sqrt[b], 0}, {a / Sqrt[b], Sqrt[b]}}"#,
    );
  }
  #[test]
  fn transpose_7() {
    assert_case(
      r#"Dimensions[{}]; Dimensions[{{}}]; A = {{ b ^ ( -1 / 2), 0}, {a * b ^ ( -1 / 2 ), b ^ ( 1 / 2 )}}; A . Inverse[A]; A; Transpose[x]"#,
      r#"Transpose[x]"#,
    );
  }
  #[test]
  fn numeric_array() {
    // wolframscript prints NumericArray with the dimensions inline
    // (`NumericArray[<2,2>, UnsignedInteger8]`) rather than spelling out
    // the data list as the mathics expectation did.
    assert_case(
      r#"NumericArray[{{1,2},{3,4}}]"#,
      r#"NumericArray[<2,2>, UnsignedInteger8]"#,
    );
  }
  #[test]
  fn to_string() {
    assert_case(
      r#"NumericArray[{{1,2},{3,4}}]; ToString[NumericArray[{{1,2},{3,4}}]]"#,
      r#""NumericArray[<2,2>, UnsignedInteger8]""#,
    );
  }
  #[test]
  fn head() {
    assert_case(
      r#"NumericArray[{{1,2},{3,4}}]; ToString[NumericArray[{{1,2},{3,4}}]]; Head[NumericArray[{1,2}]]"#,
      r#"NumericArray"#,
    );
  }
  #[test]
  fn atom_q() {
    assert_case(
      r#"NumericArray[{{1,2},{3,4}}]; ToString[NumericArray[{{1,2},{3,4}}]]; Head[NumericArray[{1,2}]]; AtomQ[NumericArray[{1,2}]]"#,
      r#"True"#,
    );
  }
  #[test]
  fn first_1() {
    assert_case(
      r#"NumericArray[{{1,2},{3,4}}]; ToString[NumericArray[{{1,2},{3,4}}]]; Head[NumericArray[{1,2}]]; AtomQ[NumericArray[{1,2}]]; First[NumericArray[{1,2,3}]]"#,
      r#"1"#,
    );
  }
  #[test]
  fn first_2() {
    // First on a multi-dim NumericArray returns a sub-NumericArray, which
    // wolframscript renders in the same `<dim>` shorthand.
    assert_case(
      r#"NumericArray[{{1,2},{3,4}}]; ToString[NumericArray[{{1,2},{3,4}}]]; Head[NumericArray[{1,2}]]; AtomQ[NumericArray[{1,2}]]; First[NumericArray[{1,2,3}]]; First[NumericArray[{{1,2}, {3,4}}]]"#,
      r#"NumericArray[<2>, UnsignedInteger8]"#,
    );
  }
  #[test]
  fn last_1() {
    assert_case(
      r#"NumericArray[{{1,2},{3,4}}]; ToString[NumericArray[{{1,2},{3,4}}]]; Head[NumericArray[{1,2}]]; AtomQ[NumericArray[{1,2}]]; First[NumericArray[{1,2,3}]]; First[NumericArray[{{1,2}, {3,4}}]]; Last[NumericArray[{1,2,3}]]"#,
      r#"3"#,
    );
  }
  #[test]
  fn last_2() {
    assert_case(
      r#"NumericArray[{{1,2},{3,4}}]; ToString[NumericArray[{{1,2},{3,4}}]]; Head[NumericArray[{1,2}]]; AtomQ[NumericArray[{1,2}]]; First[NumericArray[{1,2,3}]]; First[NumericArray[{{1,2}, {3,4}}]]; Last[NumericArray[{1,2,3}]]; Last[NumericArray[{{1,2}, {3,4}}]]"#,
      r#"NumericArray[<2>, UnsignedInteger8]"#,
    );
  }
  #[test]
  fn normal() {
    assert_case(
      r#"NumericArray[{{1,2},{3,4}}]; ToString[NumericArray[{{1,2},{3,4}}]]; Head[NumericArray[{1,2}]]; AtomQ[NumericArray[{1,2}]]; First[NumericArray[{1,2,3}]]; First[NumericArray[{{1,2}, {3,4}}]]; Last[NumericArray[{1,2,3}]]; Last[NumericArray[{{1,2}, {3,4}}]]; Normal[NumericArray[{{1,2}, {3,4}}]]"#,
      r#"{{1, 2}, {3, 4}}"#,
    );
  }
  #[test]
  fn inverse_2() {
    assert_case(r#"Inverse[{{0, 2},{2, 0}}]"#, r#"{{0, 1 / 2},{1 / 2, 0}}"#);
  }
  #[test]
  fn inverse_3() {
    assert_case(
      r#"Inverse[{{0, 2},{2, 0}}]; Inverse[{{0, 2.},{2, 0}}]"#,
      r#"{{0., 0.5}, {0.5, 0.}}"#,
    );
  }
  #[test]
  fn inverse_4() {
    assert_case(
      r#"Inverse[{{0, 2},{2, 0}}]; Inverse[{{0, 2.},{2, 0}}]; Inverse[{{0, 2., 0},{2, 0, 0}, {0, 0, a}}]"#,
      r#"{{0., 0.5, 0.}, {0.5, 0., 0.}, {0., 0., 1./a}}"#,
    );
  }
  #[test]
  fn inverse_5() {
    assert_case(
      r#"Inverse[{{0, 2},{2, 0}}]; Inverse[{{0, 2.},{2, 0}}]; Inverse[{{0, 2., 0},{2, 0, 0}, {0, 0, a}}]; Inverse[{{a, b},{c, d}}].{{a, b},{c, d}}"#,
      r#"{{-((b*c)/(-(b*c) + a*d)) + (a*d)/(-(b*c) + a*d), 0}, {0, -((b*c)/(-(b*c) + a*d)) + (a*d)/(-(b*c) + a*d)}}"#,
    );
  }
  #[test]
  fn inverse_6() {
    assert_case(
      r#"Inverse[{{0, 2},{2, 0}}]; Inverse[{{0, 2.},{2, 0}}]; Inverse[{{0, 2., 0},{2, 0, 0}, {0, 0, a}}]; Inverse[{{a, b},{c, d}}].{{a, b},{c, d}}; Inverse[{{a, b},{c, d}}].{{a, b},{c, d}}//Simplify"#,
      r#"{{1, 0},{0, 1}}"#,
    );
  }
  #[test]
  fn inverse_7() {
    assert_case(
      r#"Inverse[{{0, 2},{2, 0}}]; Inverse[{{0, 2.},{2, 0}}]; Inverse[{{0, 2., 0},{2, 0, 0}, {0, 0, a}}]; Inverse[{{a, b},{c, d}}].{{a, b},{c, d}}; Inverse[{{a, b},{c, d}}].{{a, b},{c, d}}//Simplify; Inverse[{{g[a], g[b]},{g[c], g[d]}}].{{g[a], g[b]},{g[c], g[d]}}//Simplify"#,
      r#"{{1, 0},{0, 1}}"#,
    );
  }
  #[test]
  fn normalize_3() {
    assert_case(r#"Normalize[0]"#, r#"0"#);
  }
  #[test]
  fn normalize_4() {
    assert_case(r#"Normalize[0]; Normalize[{0}]"#, r#"{0}"#);
  }
  #[test]
  fn normalize_5() {
    assert_case(r#"Normalize[0]; Normalize[{0}]; Normalize[{}]"#, r#"{}"#);
  }
  #[test]
  fn vector_angle_4() {
    assert_case(
      r#"Normalize[0]; Normalize[{0}]; Normalize[{}]; VectorAngle[{0, 1}, {0, 1}]"#,
      r#"0"#,
    );
  }
}

mod euler_matrix {
  use super::*;

  #[test]
  fn zero_angles_identity() {
    assert_eq!(
      interpret("EulerMatrix[{0, 0, 0}]").unwrap(),
      "{{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}"
    );
  }

  #[test]
  fn default_zyz_convention() {
    // Default axis sequence is {3, 2, 3} (ZYZ).
    assert_eq!(
      interpret("EulerMatrix[{Pi/2, 0, 0}]").unwrap(),
      "{{0, -1, 0}, {1, 0, 0}, {0, 0, 1}}"
    );
  }

  #[test]
  fn explicit_xyz_convention() {
    // The symbolic entries are sums whose canonical Plus ordering differs
    // harmlessly between engines (e.g. Cos[a]*Sin[c] + Cos[c]*Sin[a]*Sin[b]).
    // Evaluate at numeric angles and Round to pin down every entry exactly
    // while absorbing last-ULP floating-point noise — both engines agree.
    assert_eq!(
      interpret("Round[EulerMatrix[{1., 2., 3.}, {1, 2, 3}], 10^-6]").unwrap(),
      "{{205991/500000, 58727/1000000, 909297/1000000}, \
       {-681243/1000000, -642873/1000000, 14007/40000}, \
       {605127/1000000, -381859/500000, -44969/200000}}"
    );
  }

  #[test]
  fn explicit_zxz_convention() {
    assert_eq!(
      interpret("Round[EulerMatrix[{1., 2., 3.}, {3, 1, 3}], 10^-6]").unwrap(),
      "{{-242739/500000, -422919/1000000, 765147/1000000}, \
       {-43239/50000, 103847/1000000, -98259/200000}, \
       {401/3125, -450099/500000, -416147/1000000}}"
    );
  }

  #[test]
  fn numeric_z_rotation() {
    // Rotation by Pi about z (axis 3): diag-ish with -1 on first two diagonal.
    assert_eq!(
      interpret("EulerMatrix[{Pi, 0, 0}]").unwrap(),
      "{{-1, 0, 0}, {0, -1, 0}, {0, 0, 1}}"
    );
  }
}

mod affine_transform {
  use super::*;

  #[test]
  fn matrix_only_builds_transformation_function() {
    // AffineTransform[m] augments m with a zero translation column.
    assert_eq!(
      interpret("AffineTransform[{{1, 2}, {3, 4}}]").unwrap(),
      "TransformationFunction[{{1, 2, 0}, {3, 4, 0}, {0, 0, 1}}]"
    );
  }

  #[test]
  fn matrix_and_vector_builds_transformation_function() {
    // AffineTransform[{m, v}] puts v into the last column.
    assert_eq!(
      interpret("AffineTransform[{{{1, 2}, {3, 4}}, {5, 6}}]").unwrap(),
      "TransformationFunction[{{1, 2, 5}, {3, 4, 6}, {0, 0, 1}}]"
    );
  }

  #[test]
  fn three_by_three_matrix() {
    assert_eq!(
      interpret("AffineTransform[{{1, 2, 3}, {4, 5, 6}, {7, 8, 9}}]").unwrap(),
      "TransformationFunction[\
       {{1, 2, 3, 0}, {4, 5, 6, 0}, {7, 8, 9, 0}, {0, 0, 0, 1}}]"
    );
  }

  #[test]
  fn identity_with_translation_applied_to_origin() {
    // AffineTransform[{I, v}] applied to the origin yields v.
    assert_eq!(
      interpret("AffineTransform[{{{1, 0}, {0, 1}}, {2, 3}}][{0, 0}]").unwrap(),
      "{2, 3}"
    );
  }

  #[test]
  fn applied_to_point_computes_m_dot_p_plus_v() {
    // {{2,0},{0,3}}.{4,5} + {1,1} = {8,15} + {1,1} = {9,16}
    assert_eq!(
      interpret("AffineTransform[{{{2, 0}, {0, 3}}, {1, 1}}][{4, 5}]").unwrap(),
      "{9, 16}"
    );
  }

  #[test]
  fn matrix_only_applied_to_point() {
    // {{1,2},{3,4}}.{1,1} = {3, 7}
    assert_eq!(
      interpret("AffineTransform[{{1, 2}, {3, 4}}][{1, 1}]").unwrap(),
      "{3, 7}"
    );
  }

  #[test]
  fn rescaling_transform_applied_to_point() {
    // (5-0)/10 = 1/2, (5-0)/5 = 1.
    assert_eq!(
      interpret("RescalingTransform[{{0, 10}, {0, 5}}][{5, 5}]").unwrap(),
      "{1/2, 1}"
    );
  }

  #[test]
  fn rescaling_transform_nonzero_min() {
    assert_eq!(
      interpret("RescalingTransform[{{1, 3}, {2, 6}, {0, 4}}][{2, 4, 1}]")
        .unwrap(),
      "{1/2, 1/2, 1/4}"
    );
  }

  #[test]
  fn rescaling_transform_builds_unit_matrix() {
    assert_eq!(
      interpret("RescalingTransform[{{0, 10}, {0, 5}}]").unwrap(),
      "TransformationFunction[{{1/10, 0, 0}, {0, 1/5, 0}, {0, 0, 1}}]"
    );
  }

  #[test]
  fn rescaling_transform_with_target_box_matrix() {
    assert_eq!(
      interpret("RescalingTransform[{{0, 10}, {0, 5}}, {{2, 4}, {0, 100}}]")
        .unwrap(),
      "TransformationFunction[{{1/5, 0, 2}, {0, 20, 0}, {0, 0, 1}}]"
    );
  }

  #[test]
  fn rescaling_transform_with_target_box_applied() {
    assert_eq!(
      interpret(
        "RescalingTransform[{{0, 10}, {0, 5}}, {{2, 4}, {0, 100}}][{5, 5}]"
      )
      .unwrap(),
      "{3, 100}"
    );
  }

  #[test]
  fn rescaling_transform_real_inputs() {
    assert_eq!(
      interpret("RescalingTransform[{{0., 10.}, {0., 5.}}][{5, 5}]").unwrap(),
      "{0.5, 1.}"
    );
  }
}

// LinearFractionalTransform[{m, v, w, b}] is the projective transform
// p |-> (m.p + v)/(w.p + b), built as the augmented matrix {{m, v}, {w, b}}.
mod linear_fractional_transform {
  use super::*;

  // Affine special case (w = 0, b = 1): denominator is 1, so it reduces to
  // m.p + v.
  #[test]
  fn affine_special_case() {
    assert_eq!(
      interpret(
        "LinearFractionalTransform[{{{1, 2}, {3, 4}}, {1, 1}, {0, 0}, 1}][{1, 1}]"
      )
      .unwrap(),
      "{4, 8}"
    );
  }

  // Genuine projective transform: the result is divided by w.p + b.
  #[test]
  fn projective_divide() {
    // m.p = {6, 8}, +v = {7, 9}; w.p + b = 3 + 4 + 2 = 9; {7,9}/9 = {7/9, 1}.
    assert_eq!(
      interpret(
        "LinearFractionalTransform[{{{2, 0}, {0, 2}}, {1, 1}, {1, 1}, 2}][{3, 4}]"
      )
      .unwrap(),
      "{7/9, 1}"
    );
  }

  // The augmented homogeneous matrix is {{m, v}, {w, b}}.
  #[test]
  fn transformation_matrix() {
    assert_eq!(
      interpret(
        "TransformationMatrix[LinearFractionalTransform[{{{1, 2}, {3, 4}}, {1, 1}, {0, 0}, 1}]]"
      )
      .unwrap(),
      "{{1, 2, 1}, {3, 4, 1}, {0, 0, 1}}"
    );
  }

  // A standalone projective TransformationFunction also divides by the
  // homogeneous coordinate from its last row.
  #[test]
  fn transformation_function_projective_divide() {
    assert_eq!(
      interpret(
        "TransformationFunction[{{2, 0, 1}, {0, 2, 1}, {1, 1, 2}}][{3, 4}]"
      )
      .unwrap(),
      "{7/9, 1}"
    );
  }
}

mod orthogonalize {
  use super::*;

  // Machine vectors are orthogonalized numerically (zeros come out as 0.);
  // the Method option picks the algorithm, Householder giving its own
  // signs. Digits may differ from wolframscript in the last place.
  #[test]
  fn machine_vectors_and_methods() {
    assert_eq!(
      interpret("Orthogonalize[{{1., 1, 0}, {2, 2, 0}, {0, 0, 1}}]").unwrap(),
      "{{0.7071067811865475, 0.7071067811865475, 0.}, {0., 0., 0.}, {0., 0., 1.}}"
    );
    assert_eq!(
      interpret(
        "Sign[Chop[Orthogonalize[{{1., 2, 0}, {0, 1, 3}, {1, 0, 1}}, Method -> \"Householder\"]]]"
      )
      .unwrap(),
      "{{-1, -1, 0}, {1, -1, -1}, {1, -1, 1}}"
    );
    assert_eq!(
      interpret(
        "m = {{1., 2, 0}, {0, 1, 3}, {1, 0, 1}}; \
         Chop[# . Transpose[#] - IdentityMatrix[3] & /@ \
           {Orthogonalize[m, Method -> \"GramSchmidt\"], \
            Orthogonalize[m, Method -> \"ModifiedGramSchmidt\"], \
            Orthogonalize[m, Method -> \"Reorthogonalization\"]}, 10^-12]"
      )
      .unwrap(),
      "{{{0, 0, 0}, {0, 0, 0}, {0, 0, 0}}, {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}}, \
       {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}}}"
    );
    assert_eq!(
      interpret("Orthogonalize[{{1, 1}, {0, 1}}, Method -> \"Foo\"]").unwrap(),
      "Orthogonalize[{{1, 1}, {0, 1}}, Method -> Foo]"
    );
    assert_eq!(
      interpret(
        "Orthogonalize[{{1, 2}, {3, 4}}, Method -> \"Reorthogonalization\"]"
      )
      .unwrap(),
      "{{1/Sqrt[5], 2/Sqrt[5]}, {2/Sqrt[5], -(1/Sqrt[5])}}"
    );
  }

  #[test]
  fn already_orthogonal_pair() {
    assert_eq!(
      interpret("Orthogonalize[{{1, 0}, {1, 1}}]").unwrap(),
      "{{1, 0}, {0, 1}}"
    );
  }

  // Complex vectors use the Hermitian inner product: the plain dot
  // product previously made the "norm" of (1, I) zero, collapsing
  // Orthogonalize[{{1, I}, {1, -I}}] to all-zero vectors. All outputs
  // verified against wolframscript 15.0.
  #[test]
  fn complex_vectors_hermitian_inner_product() {
    assert_eq!(
      interpret("Orthogonalize[{{1, I}, {2, 2*I}}]").unwrap(),
      "{{1/Sqrt[2], I/Sqrt[2]}, {0, 0}}"
    );
    assert_eq!(
      interpret("Orthogonalize[{{0, 0}, {1, I}}]").unwrap(),
      "{{0, 0}, {1/Sqrt[2], I/Sqrt[2]}}"
    );
    // Value check that sidesteps a printer-form difference for
    // -I/Sqrt[2] (wolframscript agrees this SameQ is True)
    assert_eq!(
      interpret(
        "Orthogonalize[{{1, I}, {1, -I}}] === {{1/Sqrt[2], I/Sqrt[2]},          {1/Sqrt[2], -I/Sqrt[2]}}"
      )
      .unwrap(),
      "True"
    );
    // A 3x3 complex basis previously panicked with an integer overflow
    // in the simplification pipeline; value-correct output now (some
    // entries carry a form differing from wolframscript, so only
    // termination is asserted).
    assert!(
      interpret("Orthogonalize[{{2, I, 0}, {0, I, 2}, {1, 1, 1}}]").is_ok()
    );
  }

  #[test]
  fn rational_orthonormal_pair() {
    assert_eq!(
      interpret("Orthogonalize[{{3, 4}, {1, 0}}]").unwrap(),
      "{{3/5, 4/5}, {4/5, -3/5}}"
    );
  }

  #[test]
  fn radical_orthonormal_pair() {
    assert_eq!(
      interpret("Orthogonalize[{{1, 1}, {1, 0}}]").unwrap(),
      "{{1/Sqrt[2], 1/Sqrt[2]}, {1/Sqrt[2], -(1/Sqrt[2])}}"
    );
  }

  #[test]
  fn linearly_dependent_collapses_to_zero() {
    assert_eq!(
      interpret("Orthogonalize[{{1, 1}, {2, 2}}]").unwrap(),
      "{{1/Sqrt[2], 1/Sqrt[2]}, {0, 0}}"
    );
  }

  #[test]
  fn three_dimensional_pair() {
    assert_eq!(
      interpret("Orthogonalize[{{1, 2, 2}, {2, 1, 2}}]").unwrap(),
      "{{1/3, 2/3, 2/3}, {10/(3*Sqrt[17]), -7/(3*Sqrt[17]), 2/(3*Sqrt[17])}}"
    );
  }

  #[test]
  fn radical_pair_in_three_d() {
    assert_eq!(
      interpret("Orthogonalize[{{1, 1, 0}, {0, 1, 1}}]").unwrap(),
      "{{1/Sqrt[2], 1/Sqrt[2], 0}, {-(1/Sqrt[6]), 1/Sqrt[6], Sqrt[2/3]}}"
    );
  }

  #[test]
  fn zero_vector_stays_zero() {
    assert_eq!(
      interpret("Orthogonalize[{{0, 0}, {1, 0}}]").unwrap(),
      "{{0, 0}, {1, 0}}"
    );
  }

  #[test]
  fn axis_aligned_basis_is_identity() {
    assert_eq!(
      interpret("Orthogonalize[{{1, 0, 0}, {0, 2, 0}, {0, 0, 3}}]").unwrap(),
      "{{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}"
    );
  }
}

mod jordan_decomposition {
  use super::*;

  #[test]
  fn diagonal_matrices() {
    // Eigenvalues in Eigenvalues[m] order; basis-vector columns permute
    assert_eq!(
      interpret("JordanDecomposition[{{2, 0}, {0, 3}}]").unwrap(),
      "{{{0, 1}, {1, 0}}, {{3, 0}, {0, 2}}}"
    );
    assert_eq!(
      interpret("JordanDecomposition[{{3, 0}, {0, 2}}]").unwrap(),
      "{{{1, 0}, {0, 1}}, {{3, 0}, {0, 2}}}"
    );
    assert_eq!(
      interpret("JordanDecomposition[{{2, 0}, {0, 2}}]").unwrap(),
      "{{{0, 1}, {1, 0}}, {{2, 0}, {0, 2}}}"
    );
  }

  #[test]
  fn distinct_eigenvalues() {
    assert_eq!(
      interpret("JordanDecomposition[{{2, 1}, {1, 2}}]").unwrap(),
      "{{{1, -1}, {1, 1}}, {{3, 0}, {0, 1}}}"
    );
    assert_eq!(
      interpret("JordanDecomposition[{{5, 4}, {1, 2}}]").unwrap(),
      "{{{4, -1}, {1, 1}}, {{6, 0}, {0, 1}}}"
    );
    // Triangular conventions
    assert_eq!(
      interpret("JordanDecomposition[{{2, 1}, {0, 3}}]").unwrap(),
      "{{{1, 1}, {1, 0}}, {{3, 0}, {0, 2}}}"
    );
    assert_eq!(
      interpret("JordanDecomposition[{{5, 0}, {1, 2}}]").unwrap(),
      "{{{3, 0}, {1, 1}}, {{5, 0}, {0, 2}}}"
    );
  }

  #[test]
  fn irrational_eigenvalues() {
    assert_eq!(
      interpret("JordanDecomposition[{{1, 2}, {3, 4}}]").unwrap(),
      "{{{(-3 + Sqrt[33])/6, (-3 - Sqrt[33])/6}, {1, 1}}, {{(5 + Sqrt[33])/2, 0}, {0, (5 - Sqrt[33])/2}}}"
    );
  }

  #[test]
  fn complex_eigenvalues() {
    assert_eq!(
      interpret("JordanDecomposition[{{0, -1}, {1, 0}}]").unwrap(),
      "{{{I, -I}, {1, 1}}, {{I, 0}, {0, -I}}}"
    );
    assert_eq!(
      interpret("JordanDecomposition[{{1, -2}, {1, 1}}]").unwrap(),
      "{{{I*Sqrt[2], -I*Sqrt[2]}, {1, 1}}, {{1 + I*Sqrt[2], 0}, {0, 1 - I*Sqrt[2]}}}"
    );
  }

  #[test]
  fn defective_matrices() {
    assert_eq!(
      interpret("JordanDecomposition[{{1, 1}, {0, 1}}]").unwrap(),
      "{{{1, 0}, {0, 1}}, {{1, 1}, {0, 1}}}"
    );
    assert_eq!(
      interpret("JordanDecomposition[{{4, 2}, {0, 4}}]").unwrap(),
      "{{{1, 0}, {0, 1/2}}, {{4, 1}, {0, 4}}}"
    );
    assert_eq!(
      interpret("JordanDecomposition[{{3, 1}, {-1, 1}}]").unwrap(),
      "{{{-1, -1}, {1, 0}}, {{2, 1}, {0, 2}}}"
    );
    assert_eq!(
      interpret("JordanDecomposition[{{2, 0}, {-1, 2}}]").unwrap(),
      "{{{0, -1}, {1, 0}}, {{2, 1}, {0, 2}}}"
    );
  }

  #[test]
  fn three_by_three_defective() {
    assert_eq!(
      interpret("JordanDecomposition[{{1, 1, 0}, {0, 1, 0}, {0, 0, 2}}]")
        .unwrap(),
      "{{{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}, {{1, 1, 0}, {0, 1, 0}, {0, 0, 2}}}"
    );
  }
}

mod jordan_reduce {
  use super::*;

  // All expected outputs verified against wolframscript 15.0.

  #[test]
  fn one_by_one() {
    assert_eq!(interpret("JordanReduce[{{5}}]").unwrap(), "{{5}}");
  }

  #[test]
  fn distinct_eigenvalues_use_eigenvalues_order() {
    assert_eq!(
      interpret("JordanReduce[{{2, 0}, {0, 3}}]").unwrap(),
      "{{3, 0}, {0, 2}}"
    );
    assert_eq!(
      interpret("JordanReduce[{{1, 2}, {2, 1}}]").unwrap(),
      "{{3, 0}, {0, -1}}"
    );
    assert_eq!(
      interpret("JordanReduce[{{2, 1, 0}, {0, 3, 0}, {0, 0, 1}}]").unwrap(),
      "{{3, 0, 0}, {0, 2, 0}, {0, 0, 1}}"
    );
  }

  #[test]
  fn complex_and_irrational_eigenvalues() {
    assert_eq!(
      interpret("JordanReduce[{{0, -1}, {1, 0}}]").unwrap(),
      "{{I, 0}, {0, -I}}"
    );
    assert_eq!(
      interpret("JordanReduce[{{1, 1}, {1, 0}}]").unwrap(),
      "{{(1 + Sqrt[5])/2, 0}, {0, (1 - Sqrt[5])/2}}"
    );
  }

  #[test]
  fn defective_two_by_two() {
    assert_eq!(
      interpret("JordanReduce[{{1, 1}, {0, 1}}]").unwrap(),
      "{{1, 1}, {0, 1}}"
    );
  }

  #[test]
  fn repeated_eigenvalues_sort_ascending() {
    // With any repeated eigenvalue the blocks sort ascending by value,
    // not in Eigenvalues (descending-magnitude) order.
    assert_eq!(
      interpret("JordanReduce[{{2, 0, 0}, {0, 2, 0}, {0, 0, 1}}]").unwrap(),
      "{{1, 0, 0}, {0, 2, 0}, {0, 0, 2}}"
    );
    assert_eq!(
      interpret("JordanReduce[{{2, 1, 0}, {0, 2, 0}, {0, 0, 1}}]").unwrap(),
      "{{1, 0, 0}, {0, 2, 1}, {0, 0, 2}}"
    );
    assert_eq!(
      interpret("JordanReduce[{{5, 1, 0}, {0, 5, 0}, {0, 0, 1}}]").unwrap(),
      "{{1, 0, 0}, {0, 5, 1}, {0, 0, 5}}"
    );
    assert_eq!(
      interpret("JordanReduce[{{-1, 1, 0}, {0, -1, 0}, {0, 0, -5}}]").unwrap(),
      "{{-5, 0, 0}, {0, -1, 1}, {0, 0, -1}}"
    );
    // Already in canonical form stays put
    assert_eq!(
      interpret("JordanReduce[{{1, 1, 0}, {0, 1, 0}, {0, 0, 5}}]").unwrap(),
      "{{1, 1, 0}, {0, 1, 0}, {0, 0, 5}}"
    );
    assert_eq!(
      interpret("JordanReduce[{{4, 1, 0}, {0, 4, 1}, {0, 0, 4}}]").unwrap(),
      "{{4, 1, 0}, {0, 4, 1}, {0, 0, 4}}"
    );
  }

  #[test]
  fn general_four_by_four() {
    assert_eq!(
      interpret(
        "JordanReduce[{{5, 4, 2, 1}, {0, 1, -1, -1}, {-1, -1, 3, 0}, \
         {1, 1, -1, 2}}]"
      )
      .unwrap(),
      "{{1, 0, 0, 0}, {0, 2, 0, 0}, {0, 0, 4, 1}, {0, 0, 0, 4}}"
    );
  }

  #[test]
  fn multiple_jordan_blocks() {
    assert_eq!(
      interpret(
        "JordanReduce[{{2, 1, 0, 0}, {0, 2, 0, 0}, {0, 0, 1, 1}, \
         {0, 0, 0, 1}}]"
      )
      .unwrap(),
      "{{1, 1, 0, 0}, {0, 1, 0, 0}, {0, 0, 2, 1}, {0, 0, 0, 2}}"
    );
    // Same eigenvalue: smaller block first
    assert_eq!(
      interpret(
        "JordanReduce[{{2, 1, 0, 0}, {0, 2, 0, 0}, {0, 0, 2, 0}, \
         {0, 0, 0, 1}}]"
      )
      .unwrap(),
      "{{1, 0, 0, 0}, {0, 2, 0, 0}, {0, 0, 2, 1}, {0, 0, 0, 2}}"
    );
    assert_eq!(
      interpret(
        "JordanReduce[{{2, 1, 0, 0}, {0, 2, 1, 0}, {0, 0, 2, 0}, \
         {0, 0, 0, 2}}]"
      )
      .unwrap(),
      "{{2, 0, 0, 0}, {0, 2, 1, 0}, {0, 0, 2, 1}, {0, 0, 0, 2}}"
    );
  }

  #[test]
  fn nilpotent_block() {
    assert_eq!(
      interpret("JordanReduce[{{0, 1, 0}, {0, 0, 0}, {0, 0, 3}}]").unwrap(),
      "{{0, 1, 0}, {0, 0, 0}, {0, 0, 3}}"
    );
  }

  #[test]
  fn rational_matrices() {
    assert_eq!(
      interpret("JordanReduce[{{1/2, 1, 0}, {0, 1/2, 0}, {0, 0, -2}}]")
        .unwrap(),
      "{{-2, 0, 0}, {0, 1/2, 1}, {0, 0, 1/2}}"
    );
    assert_eq!(
      interpret("JordanReduce[{{3, 1, 0}, {0, 3, 0}, {0, 0, 2}} / 2]").unwrap(),
      "{{1, 0, 0}, {0, 3/2, 1}, {0, 0, 3/2}}"
    );
  }

  #[test]
  fn repeated_complex_eigenvalues() {
    // Coupled rotation blocks: two J2 blocks at -I and I, ascending by
    // (Re, Im)
    assert_eq!(
      interpret(
        "JordanReduce[{{0, -1, 1, 0}, {1, 0, 0, 1}, {0, 0, 0, -1}, \
         {0, 0, 1, 0}}]"
      )
      .unwrap(),
      "{{-I, 1, 0, 0}, {0, -I, 0, 0}, {0, 0, I, 1}, {0, 0, 0, I}}"
    );
    // Mixed: repeated real eigenvalue alongside a distinct complex pair
    assert_eq!(
      interpret(
        "JordanReduce[{{0, -1, 0, 0}, {1, 0, 0, 0}, {0, 0, 1, 1}, \
         {0, 0, 0, 1}}]"
      )
      .unwrap(),
      "{{-I, 0, 0, 0}, {0, I, 0, 0}, {0, 0, 1, 1}, {0, 0, 0, 1}}"
    );
  }

  #[test]
  fn repeated_irrational_eigenvalues() {
    // Companion matrix of (x^2 - 2)^2: J2 blocks at ±Sqrt[2]
    assert_eq!(
      interpret(
        "JordanReduce[{{0, 1, 0, 0}, {0, 0, 1, 0}, {0, 0, 0, 1}, \
         {-4, 0, 4, 0}}]"
      )
      .unwrap(),
      "{{-Sqrt[2], 1, 0, 0}, {0, -Sqrt[2], 0, 0}, {0, 0, Sqrt[2], 1}, \
       {0, 0, 0, Sqrt[2]}}"
    );
  }

  #[test]
  fn inexact_matrices() {
    assert_eq!(
      interpret("JordanReduce[{{1., 2.}, {3., 4.}}]").unwrap(),
      "{{5.372281323269014, 0}, {0, -0.3722813232690143}}"
    );
    // Defective float 2x2: exact integer 1 on the superdiagonal
    assert_eq!(
      interpret("JordanReduce[{{2., 1.}, {0., 2.}}]").unwrap(),
      "{{2., 1}, {0, 2.}}"
    );
    assert_eq!(
      interpret("JordanReduce[{{2., 0.}, {0., 2.}}]").unwrap(),
      "{{2., 0}, {0, 2.}}"
    );
    // Defective float 3x3: the accurate eigensolver produces exact
    // duplicates, so the Jordan-block structure comes through.
    assert_eq!(
      interpret("JordanReduce[{{2., 1., 0.}, {0., 2., 0.}, {0., 0., 1.}}]")
        .unwrap(),
      "{{1., 0, 0}, {0, 2., 1}, {0, 0, 2.}}"
    );
  }

  #[test]
  fn symbolic_matrices() {
    assert_eq!(
      interpret("JordanReduce[{{a, 0}, {0, b}}]").unwrap(),
      "{{a, 0}, {0, b}}"
    );
    assert_eq!(
      interpret("JordanReduce[{{a, 1}, {0, a}}]").unwrap(),
      "{{a, 1}, {0, a}}"
    );
  }

  #[test]
  fn non_square_emits_matsq() {
    clear_state();
    assert_eq!(
      interpret("JordanReduce[{{1, 2, 3}, {4, 5, 6}}]").unwrap(),
      "JordanReduce[{{1, 2, 3}, {4, 5, 6}}]"
    );
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains(
        "JordanReduce::matsq: Argument {{1, 2, 3}, {4, 5, 6}} at position \
         1 is not a nonempty square matrix."
      )),
      "got {msgs:?}"
    );
  }

  #[test]
  fn wrong_arg_count_emits_argx() {
    clear_state();
    assert_eq!(
      interpret("JordanReduce[{{1, 2}, {3, 4}}, x]").unwrap(),
      "JordanReduce[{{1, 2}, {3, 4}}, x]"
    );
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains(
        "JordanReduce::argx: JordanReduce called with 2 arguments; 1 \
         argument is expected."
      )),
      "got {msgs:?}"
    );
  }
}

mod frobenius_reduce {
  use super::*;

  // All expected outputs verified against wolframscript 15.0. The result
  // is the block diagonal of companion matrices of the invariant factors
  // of xI - m, in divisibility-chain order.

  #[test]
  fn one_by_one() {
    assert_eq!(interpret("FrobeniusReduce[{{5}}]").unwrap(), "{{5}}");
  }

  #[test]
  fn single_companion_block() {
    assert_eq!(
      interpret("FrobeniusReduce[{{1, 1}, {0, 1}}]").unwrap(),
      "{{0, -1}, {1, 2}}"
    );
    assert_eq!(
      interpret("FrobeniusReduce[{{2, 0}, {0, 3}}]").unwrap(),
      "{{0, -6}, {1, 5}}"
    );
    // Companion matrices are their own Frobenius form
    assert_eq!(
      interpret("FrobeniusReduce[{{0, -1}, {1, 0}}]").unwrap(),
      "{{0, -1}, {1, 0}}"
    );
    assert_eq!(
      interpret(
        "FrobeniusReduce[{{5, 4, 2, 1}, {0, 1, -1, -1}, {-1, -1, 3, 0}, \
         {1, 1, -1, 2}}]"
      )
      .unwrap(),
      "{{0, 0, 0, -32}, {1, 0, 0, 64}, {0, 1, 0, -42}, {0, 0, 1, 11}}"
    );
    assert_eq!(
      interpret("FrobeniusReduce[{{6, -2, 2}, {-2, 5, 0}, {2, 0, 7}}]")
        .unwrap(),
      "{{0, 0, 162}, {1, 0, -99}, {0, 1, 18}}"
    );
    assert_eq!(
      interpret("FrobeniusReduce[{{-7, 12, 5}, {4, -3, 8}, {2, 0, 1}}]")
        .unwrap(),
      "{{0, 0, 195}, {1, 0, 47}, {0, 1, -9}}"
    );
  }

  #[test]
  fn multiple_invariant_factors() {
    // Scalar matrix: n copies of (x - 2)
    assert_eq!(
      interpret("FrobeniusReduce[{{2, 0}, {0, 2}}]").unwrap(),
      "{{2, 0}, {0, 2}}"
    );
    // (x - 2), (x - 2)(x - 3): smaller factor first
    assert_eq!(
      interpret("FrobeniusReduce[{{2, 0, 0}, {0, 2, 0}, {0, 0, 3}}]").unwrap(),
      "{{2, 0, 0}, {0, 0, -6}, {0, 1, 5}}"
    );
    // (x - 2), (x - 2)^2
    assert_eq!(
      interpret("FrobeniusReduce[{{2, 1, 0}, {0, 2, 0}, {0, 0, 2}}]").unwrap(),
      "{{2, 0, 0}, {0, 0, -4}, {0, 1, 4}}"
    );
    // (x - 2)^2, (x - 2)^2
    assert_eq!(
      interpret(
        "FrobeniusReduce[{{2, 1, 0, 0}, {0, 2, 0, 0}, {0, 0, 2, 1}, \
         {0, 0, 0, 2}}]"
      )
      .unwrap(),
      "{{0, -4, 0, 0}, {1, 4, 0, 0}, {0, 0, 0, -4}, {0, 0, 1, 4}}"
    );
    // (x - 3), (x - 3), (x - 3)^2
    assert_eq!(
      interpret(
        "FrobeniusReduce[{{3, 1, 0, 0}, {0, 3, 0, 0}, {0, 0, 3, 0}, \
         {0, 0, 0, 3}}]"
      )
      .unwrap(),
      "{{3, 0, 0, 0}, {0, 3, 0, 0}, {0, 0, 0, -9}, {0, 0, 1, 6}}"
    );
    // (x - 2), (x - 2)(x - 3)^2 across separate eigenvalue clusters
    assert_eq!(
      interpret(
        "FrobeniusReduce[{{2, 1, 0, 0, 0}, {0, 2, 0, 0, 0}, \
         {0, 0, 2, 0, 0}, {0, 0, 0, 3, 1}, {0, 0, 0, 0, 3}}]"
      )
      .unwrap(),
      "{{2, 0, 0, 0, 0}, {0, 0, 0, 0, -36}, {0, 1, 0, 0, 60}, \
       {0, 0, 1, 0, -37}, {0, 0, 0, 1, 10}}"
    );
    // Block order puts the linear factor first even when the input
    // interleaves the eigenvalues
    assert_eq!(
      interpret("FrobeniusReduce[{{1, 2, 0}, {2, 1, 0}, {0, 0, -1}}]").unwrap(),
      "{{-1, 0, 0}, {0, 0, 3}, {0, 1, 2}}"
    );
  }

  #[test]
  fn singular_and_nilpotent() {
    assert_eq!(
      interpret("FrobeniusReduce[{{0, 0}, {0, 0}}]").unwrap(),
      "{{0, 0}, {0, 0}}"
    );
    assert_eq!(
      interpret("FrobeniusReduce[{{0, 1, 0}, {0, 0, 1}, {0, 0, 0}}]").unwrap(),
      "{{0, 0, 0}, {1, 0, 0}, {0, 1, 0}}"
    );
    assert_eq!(
      interpret("FrobeniusReduce[{{1, 1, 1}, {1, 1, 1}, {1, 1, 1}}]").unwrap(),
      "{{0, 0, 0}, {0, 0, 0}, {0, 1, 3}}"
    );
  }

  #[test]
  fn rational_matrices() {
    assert_eq!(
      interpret("FrobeniusReduce[{{1/2, 1}, {0, 1/2}}]").unwrap(),
      "{{0, -1/4}, {1, 1}}"
    );
    assert_eq!(
      interpret("FrobeniusReduce[{{1/2, 1/3}, {1/4, 1/5}}]").unwrap(),
      "{{0, -1/60}, {1, 7/10}}"
    );
  }

  #[test]
  fn complex_matrices() {
    assert_eq!(
      interpret("FrobeniusReduce[{{0, -I}, {I, 0}}]").unwrap(),
      "{{0, 1}, {1, 0}}"
    );
    assert_eq!(
      interpret("FrobeniusReduce[{{I, 0}, {0, 2}}]").unwrap(),
      "{{0, -2*I}, {1, 2 + I}}"
    );
    assert_eq!(
      interpret("FrobeniusReduce[{{I, 1}, {0, I}}]").unwrap(),
      "{{0, 1}, {1, 2*I}}"
    );
    assert_eq!(
      interpret("FrobeniusReduce[{{1/2 + I/3, 1}, {0, 1/2 - I/3}}]").unwrap(),
      "{{0, -13/36}, {1, 1}}"
    );
  }

  #[test]
  fn non_square_emits_matsq() {
    clear_state();
    assert_eq!(
      interpret("FrobeniusReduce[{{1, 2, 3}, {4, 5, 6}}]").unwrap(),
      "FrobeniusReduce[{{1, 2, 3}, {4, 5, 6}}]"
    );
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains(
        "FrobeniusReduce::matsq: Argument {{1, 2, 3}, {4, 5, 6}} at \
         position 1 is not a nonempty square matrix."
      )),
      "got {msgs:?}"
    );
  }

  #[test]
  fn non_option_extra_argument_emits_nonopt() {
    clear_state();
    assert_eq!(
      interpret("FrobeniusReduce[{{1, 2}, {3, 4}}, x]").unwrap(),
      "FrobeniusReduce[{{1, 2}, {3, 4}}, x]"
    );
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains(
        "FrobeniusReduce::nonopt: Options expected (instead of x) beyond \
         position 1 in FrobeniusReduce[{{1, 2}, {3, 4}}, x]. An option \
         must be a rule or a list of rules."
      )),
      "got {msgs:?}"
    );
  }

  #[test]
  fn modulus_prime() {
    assert_eq!(
      interpret("FrobeniusReduce[{{1, 2}, {3, 4}}, Modulus -> 5]").unwrap(),
      "{{0, 2}, {1, 0}}"
    );
    assert_eq!(
      interpret("FrobeniusReduce[{{1, 2}, {3, 4}}, Modulus -> 2]").unwrap(),
      "{{0, 0}, {1, 1}}"
    );
    assert_eq!(
      interpret("FrobeniusReduce[{{2, 0}, {0, 3}}, Modulus -> 5]").unwrap(),
      "{{0, 4}, {1, 0}}"
    );
    // Invariant-factor chain survives the reduction: (x-2), (x-2)^2 mod 3
    assert_eq!(
      interpret(
        "FrobeniusReduce[{{2, 1, 0}, {0, 2, 0}, {0, 0, 2}}, Modulus -> 3]"
      )
      .unwrap(),
      "{{2, 0, 0}, {0, 0, 2}, {0, 1, 1}}"
    );
    // Negative entries reduce to canonical representatives
    assert_eq!(
      interpret("FrobeniusReduce[{{-3, 2}, {7, -11}}, Modulus -> 5]").unwrap(),
      "{{0, 1}, {1, 1}}"
    );
    assert_eq!(
      interpret(
        "FrobeniusReduce[{{-7, 12, 5}, {4, -3, 8}, {2, 0, 1}}, \
         Modulus -> 7]"
      )
      .unwrap(),
      "{{0, 0, 6}, {1, 0, 5}, {0, 1, 5}}"
    );
  }

  #[test]
  fn modulus_rational_and_inexact_entries() {
    // Rational entries reduce through modular inverses
    assert_eq!(
      interpret("FrobeniusReduce[{{1/2, 1}, {0, 1/2}}, Modulus -> 5]").unwrap(),
      "{{0, 1}, {1, 1}}"
    );
    assert_eq!(
      interpret("FrobeniusReduce[{{1/2, 1}, {0, 1/3}}, Modulus -> 7]").unwrap(),
      "{{0, 1}, {1, 2}}"
    );
    // Inexact entries reduce through Rationalize (0.5 -> 1/2)
    assert_eq!(
      interpret("FrobeniusReduce[{{0.5, 0}, {0, 2}}, Modulus -> 5]").unwrap(),
      "{{0, 4}, {1, 0}}"
    );
    assert_eq!(
      interpret("FrobeniusReduce[{{1.5, 2}, {3, 4}}, Modulus -> 5]").unwrap(),
      "{{0, 0}, {1, 3}}"
    );
  }

  #[test]
  fn modulus_zero_means_no_modulus() {
    assert_eq!(
      interpret("FrobeniusReduce[{{1, 2}, {3, 4}}, Modulus -> 0]").unwrap(),
      "{{0, 2}, {1, 5}}"
    );
  }

  #[test]
  fn modulus_composite_emits_nmod() {
    clear_state();
    assert_eq!(
      interpret("FrobeniusReduce[{{1, 2}, {3, 4}}, Modulus -> 6]").unwrap(),
      "FrobeniusReduce[{{1, 2}, {3, 4}}, Modulus -> 6]"
    );
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains(
        "FrobeniusReduce::nmod: {{1, 2}, {3, 4}} is not valid modulo 6."
      )),
      "got {msgs:?}"
    );
    // The message shows the matrix reduced modulo m
    clear_state();
    assert_eq!(
      interpret("FrobeniusReduce[{{1, 2}, {3, 4}}, Modulus -> 4]").unwrap(),
      "FrobeniusReduce[{{1, 2}, {3, 4}}, Modulus -> 4]"
    );
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains(
        "FrobeniusReduce::nmod: {{1, 2}, {3, 0}} is not valid modulo 4."
      )),
      "got {msgs:?}"
    );
    clear_state();
    assert_eq!(
      interpret("FrobeniusReduce[{{1, 2}, {3, 4}}, Modulus -> 1]").unwrap(),
      "FrobeniusReduce[{{1, 2}, {3, 4}}, Modulus -> 1]"
    );
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains(
        "FrobeniusReduce::nmod: {{0, 0}, {0, 0}} is not valid modulo 1."
      )),
      "got {msgs:?}"
    );
  }

  #[test]
  fn modulus_noninvertible_entry_emits_nmod() {
    clear_state();
    assert_eq!(
      interpret("FrobeniusReduce[{{1/5, 1}, {0, 2}}, Modulus -> 5]").unwrap(),
      "FrobeniusReduce[{{1/5, 1}, {0, 2}}, Modulus -> 5]"
    );
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains(
        "FrobeniusReduce::nmod: {{PolynomialMod[-, 5], 1}, {0, 2}} is \
         not valid modulo 5.\n"
      )),
      "got {msgs:?}"
    );
    // 0.1 rationalizes to 1/10, whose denominator is not invertible mod 5
    clear_state();
    assert_eq!(
      interpret("FrobeniusReduce[{{0.1, 0}, {0, 2}}, Modulus -> 5]").unwrap(),
      "FrobeniusReduce[{{0.1, 0}, {0, 2}}, Modulus -> 5]"
    );
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains(
        "FrobeniusReduce::nmod: {{PolynomialMod[0.1, 5], 0}, {0, 2}} is \
         not valid modulo 5."
      )),
      "got {msgs:?}"
    );
  }

  #[test]
  fn unknown_option_emits_nodef_and_computes() {
    clear_state();
    assert_eq!(
      interpret("FrobeniusReduce[{{1, 2}, {3, 4}}, Foo -> 1]").unwrap(),
      "{{0, 2}, {1, 5}}"
    );
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains(
        "OptionValue::nodef: Unknown option Foo for \
         System`FrobeniusDecompositionDump`iFrobeniusDecomp."
      )),
      "got {msgs:?}"
    );
  }
}

mod cholesky_decomposition {
  use super::*;

  // All expected outputs verified against wolframscript 15.0.

  // The recurrence must conjugate the pivot-row factors: previously
  // U[k][j]^2 was used instead of |U[k][j]|^2, giving Sqrt[5/2] instead
  // of Sqrt[3/2] for {{2, I}, {-I, 2}}.
  #[test]
  fn complex_hermitian_uses_conjugates() {
    assert_eq!(
      interpret("CholeskyDecomposition[{{2, I}, {-I, 2}}]").unwrap(),
      "{{Sqrt[2], I/Sqrt[2]}, {0, Sqrt[3/2]}}"
    );
    assert_eq!(
      interpret("CholeskyDecomposition[{{2, 1 + I}, {1 - I, 3}}]").unwrap(),
      "{{Sqrt[2], (1 + I)/Sqrt[2]}, {0, Sqrt[2]}}"
    );
  }

  // Symbolic entries keep the Conjugate wrapper, exactly like
  // wolframscript (symbols are not assumed real).
  #[test]
  fn symbolic_keeps_conjugate_wrapper() {
    assert_eq!(
      interpret("CholeskyDecomposition[{{a, b}, {b, c}}]").unwrap(),
      "{{Sqrt[a], b/Sqrt[a]}, {0, Sqrt[c - (b*Conjugate[b/Sqrt[a]])/\
       Sqrt[a]]}}"
    );
  }

  #[test]
  fn target_structure_option() {
    // Automatic and "Dense" are the plain matrix (unlike LDLDecomposition,
    // whose default is the structured form)
    assert_eq!(
      interpret(
        "CholeskyDecomposition[{{4, 2}, {2, 3}}, \
         TargetStructure -> Automatic]"
      )
      .unwrap(),
      "{{2, 1}, {0, Sqrt[2]}}"
    );
    assert_eq!(
      interpret(
        "CholeskyDecomposition[{{4, 2}, {2, 3}}, \
         TargetStructure -> \"Dense\"]"
      )
      .unwrap(),
      "{{2, 1}, {0, Sqrt[2]}}"
    );
    assert_eq!(
      interpret(
        "CholeskyDecomposition[{{4, 2}, {2, 3}}, \
         TargetStructure -> \"Structured\"]"
      )
      .unwrap(),
      "UpperTriangularMatrix[StructuredArray`StructuredData[{2, 2}, \
       {{2, 1}, {0, Sqrt[2]}}]]"
    );
    assert_eq!(
      interpret(
        "CholeskyDecomposition[{{4, 2}, {2, 3}}, \
         TargetStructure -> \"Sparse\"]"
      )
      .unwrap(),
      "SparseArray[Automatic, {2, 2}, 0, {1, {{0, 2, 3}, \
       {{1}, {2}, {2}}}, {2, 1, Sqrt[2]}}]"
    );
    // Structural zeros are dropped from the sparse form
    assert_eq!(
      interpret(
        "CholeskyDecomposition[{{4, 0}, {0, 9}}, \
         TargetStructure -> \"Sparse\"]"
      )
      .unwrap(),
      "SparseArray[Automatic, {2, 2}, 0, {1, {{0, 1, 2}, {{1}, {2}}}, \
       {2, 3}}]"
    );
  }

  #[test]
  fn option_messages() {
    clear_state();
    assert_eq!(
      interpret(
        "CholeskyDecomposition[{{4, 2}, {2, 3}}, \
         TargetStructure -> \"Banana\"]"
      )
      .unwrap(),
      "CholeskyDecomposition[{{4, 2}, {2, 3}}, TargetStructure -> Banana]"
    );
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains(
        "CholeskyDecomposition::badts: Banana is not a valid target \
         structure."
      )),
      "got {msgs:?}"
    );
    clear_state();
    assert_eq!(
      interpret("CholeskyDecomposition[{{4, 2}, {2, 3}}, Foo -> 1]").unwrap(),
      "CholeskyDecomposition[{{4, 2}, {2, 3}}, Foo -> 1]"
    );
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains(
        "CholeskyDecomposition::optx: Unknown option Foo in \
         CholeskyDecomposition[{{4, 2}, {2, 3}}, Foo -> 1]."
      )),
      "got {msgs:?}"
    );
    clear_state();
    assert_eq!(
      interpret("CholeskyDecomposition[{{4, 2}, {2, 3}}, x]").unwrap(),
      "CholeskyDecomposition[{{4, 2}, {2, 3}}, x]"
    );
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains(
        "CholeskyDecomposition::nonopt: Options expected (instead of x) \
         beyond position 1 in CholeskyDecomposition[{{4, 2}, {2, 3}}, x]. \
         An option must be a rule or a list of rules."
      )),
      "got {msgs:?}"
    );
  }
}

mod ldl_decomposition {
  use super::*;

  // All expected outputs verified against wolframscript 15.0.

  #[test]
  fn real_symmetric_structured() {
    assert_eq!(
      interpret("LDLDecomposition[{{4, 2}, {2, 3}}]").unwrap(),
      "{LowerTriangularMatrix[StructuredArray`StructuredData[{2, 2}, \
       {{1, 0}, {1/2, 1}}]], \
       DiagonalMatrix[StructuredArray`StructuredData[{2, 2}, \
       {{4, 2}, 0}]]}"
    );
    // Indefinite matrices factor too (D picks up negative entries)
    assert_eq!(
      interpret("LDLDecomposition[{{1, 2}, {2, 1}}]").unwrap(),
      "{LowerTriangularMatrix[StructuredArray`StructuredData[{2, 2}, \
       {{1, 0}, {2, 1}}]], \
       DiagonalMatrix[StructuredArray`StructuredData[{2, 2}, \
       {{1, -3}, 0}]]}"
    );
    assert_eq!(
      interpret("LDLDecomposition[{{2, 1, 0}, {1, 2, 1}, {0, 1, 2}}]").unwrap(),
      "{LowerTriangularMatrix[StructuredArray`StructuredData[{3, 3}, \
       {{1, 0, 0}, {1/2, 1, 0}, {0, 2/3, 1}}]], \
       DiagonalMatrix[StructuredArray`StructuredData[{3, 3}, \
       {{2, 3/2, 4/3}, 0}]]}"
    );
    assert_eq!(
      interpret("LDLDecomposition[{{5}}]").unwrap(),
      "{LowerTriangularMatrix[StructuredArray`StructuredData[{1, 1}, \
       {{1}}]], DiagonalMatrix[StructuredArray`StructuredData[{1, 1}, \
       {{5}, 0}]]}"
    );
    assert_eq!(
      interpret(
        "LDLDecomposition[{{4, 2, -2, 0}, {2, 5, 3, 1}, {-2, 3, 11, 2}, \
         {0, 1, 2, 3}}]"
      )
      .unwrap(),
      "{LowerTriangularMatrix[StructuredArray`StructuredData[{4, 4}, \
       {{1, 0, 0, 0}, {1/2, 1, 0, 0}, {-1/2, 1, 1, 0}, \
       {0, 1/4, 1/6, 1}}]], \
       DiagonalMatrix[StructuredArray`StructuredData[{4, 4}, \
       {{4, 4, 6, 31/12}, 0}]]}"
    );
  }

  #[test]
  fn complex_hermitian() {
    assert_eq!(
      interpret("LDLDecomposition[{{2, I}, {-I, 2}}]").unwrap(),
      "{LowerTriangularMatrix[StructuredArray`StructuredData[{2, 2}, \
       {{1, 0}, {-1/2*I, 1}}]], \
       DiagonalMatrix[StructuredArray`StructuredData[{2, 2}, \
       {{2, 3/2}, 0}]]}"
    );
    assert_eq!(
      interpret("LDLDecomposition[{{2, 1 + I}, {1 - I, 3}}]").unwrap(),
      "{LowerTriangularMatrix[StructuredArray`StructuredData[{2, 2}, \
       {{1, 0}, {1/2 - I/2, 1}}]], \
       DiagonalMatrix[StructuredArray`StructuredData[{2, 2}, \
       {{2, 2}, 0}]]}"
    );
  }

  #[test]
  fn rational_entries() {
    assert_eq!(
      interpret("LDLDecomposition[{{1/2, 1/3}, {1/3, 1/4}}]").unwrap(),
      "{LowerTriangularMatrix[StructuredArray`StructuredData[{2, 2}, \
       {{1, 0}, {2/3, 1}}]], \
       DiagonalMatrix[StructuredArray`StructuredData[{2, 2}, \
       {{1/2, 1/36}, 0}]]}"
    );
  }

  #[test]
  fn target_structure_dense() {
    assert_eq!(
      interpret(
        "LDLDecomposition[{{4, 2}, {2, 3}}, TargetStructure -> \"Dense\"]"
      )
      .unwrap(),
      "{{{1, 0}, {1/2, 1}}, {{4, 0}, {0, 2}}}"
    );
    assert_eq!(
      interpret(
        "LDLDecomposition[{{2, 1 + I}, {1 - I, 3}}, \
         TargetStructure -> \"Dense\"]"
      )
      .unwrap(),
      "{{{1, 0}, {1/2 - I/2, 1}}, {{2, 0}, {0, 2}}}"
    );
  }

  #[test]
  fn target_structure_sparse() {
    assert_eq!(
      interpret(
        "LDLDecomposition[{{4, 2}, {2, 3}}, TargetStructure -> \"Sparse\"]"
      )
      .unwrap(),
      "{SparseArray[Automatic, {2, 2}, 0, {1, {{0, 1, 3}, \
       {{1}, {1}, {2}}}, {1, 1/2, 1}}], \
       SparseArray[Automatic, {2, 2}, 0, {1, {{0, 1, 2}, {{1}, {2}}}, \
       {4, 2}}]}"
    );
    // Structural zeros inside L are dropped from the sparse form
    assert_eq!(
      interpret(
        "LDLDecomposition[{{2, 1, 0}, {1, 2, 1}, {0, 1, 2}}, \
         TargetStructure -> \"Sparse\"]"
      )
      .unwrap(),
      "{SparseArray[Automatic, {3, 3}, 0, {1, {{0, 1, 3, 5}, \
       {{1}, {1}, {2}, {2}, {3}}}, {1, 1/2, 1, 2/3, 1}}], \
       SparseArray[Automatic, {3, 3}, 0, {1, {{0, 1, 2, 3}, \
       {{1}, {2}, {3}}}, {2, 3/2, 4/3}}]}"
    );
  }

  #[test]
  fn target_structure_automatic_and_structured() {
    let expected = "{LowerTriangularMatrix[StructuredArray`StructuredData[\
                    {2, 2}, {{1, 0}, {1/2, 1}}]], \
                    DiagonalMatrix[StructuredArray`StructuredData[{2, 2}, \
                    {{4, 2}, 0}]]}";
    assert_eq!(
      interpret(
        "LDLDecomposition[{{4, 2}, {2, 3}}, TargetStructure -> Automatic]"
      )
      .unwrap(),
      expected
    );
    assert_eq!(
      interpret(
        "LDLDecomposition[{{4, 2}, {2, 3}}, \
         TargetStructure -> \"Structured\"]"
      )
      .unwrap(),
      expected
    );
  }

  #[test]
  fn non_hermitian_emits_herm() {
    clear_state();
    assert_eq!(
      interpret("LDLDecomposition[{{1, 2}, {3, 4}}]").unwrap(),
      "LDLDecomposition[{{1, 2}, {3, 4}}]"
    );
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains(
        "LDLDecomposition::herm: The matrix {{1, 2}, {3, 4}} is not \
         Hermitian or real and symmetric."
      )),
      "got {msgs:?}"
    );
    // Symbolic matrices cannot be verified Hermitian either
    clear_state();
    assert_eq!(
      interpret("LDLDecomposition[{{a, b}, {b, c}}]").unwrap(),
      "LDLDecomposition[{{a, b}, {b, c}}]"
    );
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains(
        "LDLDecomposition::herm: The matrix {{a, b}, {b, c}} is not \
         Hermitian or real and symmetric."
      )),
      "got {msgs:?}"
    );
  }

  #[test]
  fn zero_pivot_emits_nopiv() {
    clear_state();
    assert_eq!(
      interpret("LDLDecomposition[{{0, 1}, {1, 0}}]").unwrap(),
      "LDLDecomposition[{{0, 1}, {1, 0}}]"
    );
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains(
        "LDLDecomposition::nopiv: Encountered a zero pivot while \
         attempting LDLDecomposition on matrix {{0, 1}, {1, 0}}."
      )),
      "got {msgs:?}"
    );
    // A zero pivot in the last position is rejected too
    clear_state();
    assert_eq!(
      interpret("LDLDecomposition[{{1, 1}, {1, 1}}]").unwrap(),
      "LDLDecomposition[{{1, 1}, {1, 1}}]"
    );
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains(
        "LDLDecomposition::nopiv: Encountered a zero pivot while \
         attempting LDLDecomposition on matrix {{1, 1}, {1, 1}}."
      )),
      "got {msgs:?}"
    );
  }

  #[test]
  fn option_and_argument_messages() {
    clear_state();
    assert_eq!(
      interpret("LDLDecomposition[{{1, 2, 3}, {4, 5, 6}}]").unwrap(),
      "LDLDecomposition[{{1, 2, 3}, {4, 5, 6}}]"
    );
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains(
        "LDLDecomposition::matsq: Argument {{1, 2, 3}, {4, 5, 6}} at \
         position 1 is not a nonempty square matrix."
      )),
      "got {msgs:?}"
    );
    clear_state();
    assert_eq!(
      interpret("LDLDecomposition[{{1, 2}, {2, 1}}, x]").unwrap(),
      "LDLDecomposition[{{1, 2}, {2, 1}}, x]"
    );
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains(
        "LDLDecomposition::nonopt: Options expected (instead of x) beyond \
         position 1 in LDLDecomposition[{{1, 2}, {2, 1}}, x]. An option \
         must be a rule or a list of rules."
      )),
      "got {msgs:?}"
    );
    clear_state();
    assert_eq!(
      interpret("LDLDecomposition[{{4, 2}, {2, 3}}, Foo -> 1]").unwrap(),
      "LDLDecomposition[{{4, 2}, {2, 3}}, Foo -> 1]"
    );
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains(
        "LDLDecomposition::optx: Unknown option Foo in \
         LDLDecomposition[{{4, 2}, {2, 3}}, Foo -> 1]."
      )),
      "got {msgs:?}"
    );
    clear_state();
    assert_eq!(
      interpret(
        "LDLDecomposition[{{4, 2}, {2, 3}}, TargetStructure -> \"Banana\"]"
      )
      .unwrap(),
      "LDLDecomposition[{{4, 2}, {2, 3}}, TargetStructure -> Banana]"
    );
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains(
        "LDLDecomposition::badts: Banana is not a valid target structure."
      )),
      "got {msgs:?}"
    );
  }
}

mod coordinate_transform {
  use super::*;

  #[test]
  fn polar_cartesian() {
    assert_eq!(
      interpret("CoordinateTransform[\"Polar\" -> \"Cartesian\", {r, t}]")
        .unwrap(),
      "{r*Cos[t], r*Sin[t]}"
    );
    assert_eq!(
      interpret("CoordinateTransform[\"Cartesian\" -> \"Polar\", {x, y}]")
        .unwrap(),
      "{Sqrt[x^2 + y^2], ArcTan[x, y]}"
    );
  }

  #[test]
  fn spherical_cartesian() {
    assert_eq!(
      interpret(
        "CoordinateTransform[\"Spherical\" -> \"Cartesian\", {r, t, p}]"
      )
      .unwrap(),
      "{r*Cos[p]*Sin[t], r*Sin[p]*Sin[t], r*Cos[t]}"
    );
    assert_eq!(
      interpret(
        "CoordinateTransform[\"Cartesian\" -> \"Spherical\", {x, y, z}]"
      )
      .unwrap(),
      "{Sqrt[x^2 + y^2 + z^2], ArcTan[z, Sqrt[x^2 + y^2]], ArcTan[x, y]}"
    );
  }

  #[test]
  fn cylindrical_cartesian() {
    assert_eq!(
      interpret(
        "CoordinateTransform[\"Cylindrical\" -> \"Cartesian\", {r, t, z}]"
      )
      .unwrap(),
      "{r*Cos[t], r*Sin[t], z}"
    );
    assert_eq!(
      interpret(
        "CoordinateTransform[\"Cartesian\" -> \"Cylindrical\", {x, y, z}]"
      )
      .unwrap(),
      "{Sqrt[x^2 + y^2], ArcTan[x, y], z}"
    );
  }

  // A list of points (or a deeper array of them) is transformed point by
  // point.
  #[test]
  fn list_of_points() {
    assert_eq!(
      interpret(
        "CoordinateTransform[\"Cartesian\" -> \"Polar\", {{1, 1}, {0, 2}}]"
      )
      .unwrap(),
      "{{Sqrt[2], Pi/4}, {2, Pi/2}}"
    );
    assert_eq!(
      interpret(
        "CoordinateTransform[\"Polar\" -> \"Cartesian\", \
         {{{1, Pi}, {2, Pi/2}}, {{1, 0}, {3, 0}}}]"
      )
      .unwrap(),
      "{{{-1, 0}, {0, 2}}, {{1, 0}, {3, 0}}}"
    );
    assert_eq!(
      interpret(
        "CoordinateTransform[\"Cartesian\" -> \"Spherical\", {{3., 4., 0.}}]"
      )
      .unwrap(),
      "{{5., 1.5707963267948966, 0.9272952180016122}}"
    );
    // A single-point list keeps the list structure, so `Rest /@` drops
    // each point's radius rather than mapping over the unevaluated call.
    assert_eq!(
      interpret(
        "Rest /@ CoordinateTransform[\"Spherical\" -> \"Cartesian\", \
         {{1, Pi/2, 0}, {2, 0, 0}}]"
      )
      .unwrap(),
      "{{0, 0}, {0, 2}}"
    );
  }

  // A point of the wrong dimension leaves the whole call unevaluated.
  #[test]
  fn list_of_points_with_bad_point_stays_unevaluated() {
    assert_eq!(
      interpret(
        "CoordinateTransform[\"Cartesian\" -> \"Polar\", {{1, 1}, {1, 2, 3}}]"
      )
      .unwrap(),
      "CoordinateTransform[Cartesian -> Polar, {{1, 1}, {1, 2, 3}}]"
    );
  }

  #[test]
  fn numeric_points_fold() {
    assert_eq!(
      interpret("CoordinateTransform[\"Polar\" -> \"Cartesian\", {1, Pi/4}]")
        .unwrap(),
      "{1/Sqrt[2], 1/Sqrt[2]}"
    );
    assert_eq!(
      interpret("CoordinateTransform[\"Cartesian\" -> \"Polar\", {1, 1}]")
        .unwrap(),
      "{Sqrt[2], Pi/4}"
    );
    assert_eq!(
      interpret(
        "CoordinateTransform[\"Spherical\" -> \"Cartesian\", {2, Pi/2, 0}]"
      )
      .unwrap(),
      "{2, 0, 0}"
    );
  }

  #[test]
  fn unsupported_stays_unevaluated() {
    assert_eq!(
      interpret("CoordinateTransform[\"Bogus\" -> \"Cartesian\", {x, y}]")
        .unwrap(),
      "CoordinateTransform[Bogus -> Cartesian, {x, y}]"
    );
  }
}

mod times_unit_factor {
  use super::*;

  #[test]
  fn unit_factor_preserves_structure() {
    // Regression: Times[1, Cos[Pi/4]] used to re-normalize the result
    // into (Sqrt[2])^(-1) instead of returning 1/Sqrt[2] unchanged
    assert_eq!(interpret("1*Cos[Pi/4]").unwrap(), "1/Sqrt[2]");
    assert_eq!(interpret("1*x").unwrap(), "x");
  }
}

mod hermite_decomposition {
  use super::*;

  #[test]
  fn full_rank_square() {
    assert_eq!(
      interpret("HermiteDecomposition[{{2, 4}, {3, 5}}]").unwrap(),
      "{{{-1, 1}, {3, -2}}, {{1, 1}, {0, 2}}}"
    );
    assert_eq!(
      interpret("HermiteDecomposition[{{6, 4}, {2, 8}}]").unwrap(),
      "{{{0, 1}, {-1, 3}}, {{2, 8}, {0, 20}}}"
    );
    assert_eq!(
      interpret("HermiteDecomposition[{{-3, 5}, {7, -2}}]").unwrap(),
      "{{{2, 1}, {7, 3}}, {{1, 8}, {0, 29}}}"
    );
    // Already in HNF: u is the identity
    assert_eq!(
      interpret("HermiteDecomposition[{{4, 0}, {0, 6}}]").unwrap(),
      "{{{1, 0}, {0, 1}}, {{4, 0}, {0, 6}}}"
    );
    assert_eq!(
      interpret("HermiteDecomposition[{{5}}]").unwrap(),
      "{{{1}}, {{5}}}"
    );
    assert_eq!(
      interpret("HermiteDecomposition[{{0, 3}, {2, 0}}]").unwrap(),
      "{{{0, 1}, {1, 0}}, {{2, 0}, {0, 3}}}"
    );
  }

  #[test]
  fn singular_and_rectangular() {
    // Square singular: a zero row appears, the kernel row lands in u
    assert_eq!(
      interpret("HermiteDecomposition[{{1, 2, 3}, {4, 5, 6}, {7, 8, 9}}]")
        .unwrap(),
      "{{{1, 0, 0}, {4, -1, 0}, {1, -2, 1}}, {{1, 2, 3}, {0, 3, 6}, {0, 0, 0}}}"
    );
    // Wide
    assert_eq!(
      interpret("HermiteDecomposition[{{2, 4, 6}}]").unwrap(),
      "{{{1}}, {{2, 4, 6}}}"
    );
    assert_eq!(
      interpret("HermiteDecomposition[{{12, 18, 6}, {8, 4, 10}}]").unwrap(),
      "{{{1, -1}, {2, -3}}, {{4, 14, -4}, {0, 24, -18}}}"
    );
    // Tall rank-1
    assert_eq!(
      interpret("HermiteDecomposition[{{1, 2}, {2, 4}, {3, 6}}]").unwrap(),
      "{{{1, 0, 0}, {-2, 1, 0}, {-3, 0, 1}}, {{1, 2}, {0, 0}, {0, 0}}}"
    );
    // Tall full-column-rank
    assert_eq!(
      interpret("HermiteDecomposition[{{3, 1}, {1, 2}, {4, 3}}]").unwrap(),
      "{{{0, 1, 0}, {-1, 3, 0}, {-1, -1, 1}}, {{1, 2}, {0, 5}, {0, 0}}}"
    );
    assert_eq!(
      interpret("HermiteDecomposition[{{0, 0}, {0, 0}}]").unwrap(),
      "{{{1, 0}, {0, 1}}, {{0, 0}, {0, 0}}}"
    );
  }

  #[test]
  fn non_integer_stays_unevaluated() {
    assert_eq!(
      interpret("HermiteDecomposition[x]").unwrap(),
      "HermiteDecomposition[x]"
    );
    assert_eq!(
      interpret("HermiteDecomposition[{{1.5, 2}, {3, 4}}]").unwrap(),
      "HermiteDecomposition[{{1.5, 2}, {3, 4}}]"
    );
  }
}

mod matsq_messages {
  use super::*;

  // Det/Inverse/Eigenvalues/Eigenvectors emit <F>::matsq for a non-square or
  // non-matrix concrete argument and stay unevaluated, rather than leaking an
  // internal error. Symbolic arguments (x, a + b) stay held with no message.
  fn assert_matsq(input: &str, call: &str, head: &str) {
    clear_state();
    assert_eq!(interpret(input).unwrap(), call);
    let msgs = woxi::get_captured_messages_raw();
    let expected = format!(
      "{head}::matsq: Argument {} at position 1 is not a nonempty square matrix.",
      &call[head.len() + 1..call.len() - 1]
    );
    assert!(
      msgs.iter().any(|m| m.contains(&expected)),
      "expected {expected:?} for {input}, got {msgs:?}"
    );
  }

  #[test]
  fn det_non_square_emits_matsq() {
    assert_matsq(
      "Det[{{1, 2, 3}, {4, 5, 6}}]",
      "Det[{{1, 2, 3}, {4, 5, 6}}]",
      "Det",
    );
  }

  #[test]
  fn det_empty_vector_scalar_emit_matsq() {
    assert_matsq("Det[{}]", "Det[{}]", "Det");
    assert_matsq("Det[{1, 2, 3}]", "Det[{1, 2, 3}]", "Det");
    assert_matsq("Det[5]", "Det[5]", "Det");
    assert_matsq("Det[{{1, 2}, {3}}]", "Det[{{1, 2}, {3}}]", "Det");
  }

  #[test]
  fn eigenvalues_eigenvectors_inverse_non_square() {
    assert_matsq(
      "Eigenvalues[{{1, 2, 3}, {4, 5, 6}}]",
      "Eigenvalues[{{1, 2, 3}, {4, 5, 6}}]",
      "Eigenvalues",
    );
    assert_matsq(
      "Eigenvectors[{{1, 2, 3}, {4, 5, 6}}]",
      "Eigenvectors[{{1, 2, 3}, {4, 5, 6}}]",
      "Eigenvectors",
    );
    assert_matsq("Inverse[{}]", "Inverse[{}]", "Inverse");
  }

  #[test]
  fn symbolic_argument_stays_held_without_message() {
    for input in ["Det[x]", "Det[a + b]", "Eigenvalues[m]", "Inverse[x]"] {
      clear_state();
      let _ = interpret(input).unwrap();
      let msgs = woxi::get_captured_messages_raw();
      assert!(
        msgs.iter().all(|m| !m.contains("::matsq")),
        "unexpected matsq for {input}: {msgs:?}"
      );
    }
  }

  #[test]
  fn valid_square_matrices_unaffected() {
    clear_state();
    assert_eq!(interpret("Det[{{1, 2}, {3, 4}}]").unwrap(), "-2");
    assert_eq!(
      interpret("Eigenvalues[{{2, 0}, {0, 3}}]").unwrap(),
      "{3, 2}"
    );
    let msgs = woxi::get_captured_messages_raw();
    assert!(msgs.iter().all(|m| !m.contains("::matsq")), "{msgs:?}");
  }

  // MatrixPower takes two arguments, so the matsq message reports only the
  // matrix (position 1), not the exponent.
  #[test]
  fn matrix_power_non_square_and_scalar() {
    for (input, arg) in [
      (
        "MatrixPower[{{1, 2, 3}, {4, 5, 6}}, 2]",
        "{{1, 2, 3}, {4, 5, 6}}",
      ),
      ("MatrixPower[{1, 2, 3}, 2]", "{1, 2, 3}"),
      ("MatrixPower[5, 2]", "5"),
    ] {
      clear_state();
      assert_eq!(interpret(input).unwrap(), input);
      let expected = format!(
        "MatrixPower::matsq: Argument {arg} at position 1 is not a nonempty square matrix."
      );
      assert!(
        woxi::get_captured_messages_raw()
          .iter()
          .any(|m| m.contains(&expected)),
        "expected {expected:?} for {input}"
      );
    }
  }

  #[test]
  fn matrix_exp_and_log_non_square() {
    assert_matsq(
      "MatrixExp[{{1, 2, 3}, {4, 5, 6}}]",
      "MatrixExp[{{1, 2, 3}, {4, 5, 6}}]",
      "MatrixExp",
    );
    assert_matsq("MatrixExp[{1, 2}]", "MatrixExp[{1, 2}]", "MatrixExp");
    assert_matsq("MatrixLog[{1, 2, 3}]", "MatrixLog[{1, 2, 3}]", "MatrixLog");
  }

  #[test]
  fn matrix_power_symbolic_and_valid_unaffected() {
    clear_state();
    // A symbol holds (no message); a valid square matrix computes.
    assert_eq!(interpret("MatrixPower[x, 2]").unwrap(), "MatrixPower[x, 2]");
    assert_eq!(
      interpret("MatrixPower[{{1, 2}, {3, 4}}, 2]").unwrap(),
      "{{7, 10}, {15, 22}}"
    );
    assert_eq!(
      interpret("MatrixExp[{{0, 0}, {0, 0}}]").unwrap(),
      "{{1, 0}, {0, 1}}"
    );
    let msgs = woxi::get_captured_messages_raw();
    assert!(msgs.iter().all(|m| !m.contains("::matsq")), "{msgs:?}");
  }
}

mod matrix_minimal_polynomial {
  use super::*;

  // The minimal polynomial is the monic polynomial of least degree annihilating
  // the matrix. Verified against wolframscript.
  #[test]
  fn scalar_multiple_of_identity_is_degree_one() {
    // 2*I has minimal polynomial x - 2 even though its characteristic
    // polynomial is (x - 2)^2.
    assert_eq!(
      interpret("MatrixMinimalPolynomial[{{2, 0}, {0, 2}}, x]").unwrap(),
      "-2 + x"
    );
    assert_eq!(
      interpret("MatrixMinimalPolynomial[{{5}}, x]").unwrap(),
      "-5 + x"
    );
  }

  #[test]
  fn defective_and_distinct_eigenvalues() {
    // Jordan block: minimal polynomial equals the characteristic polynomial.
    assert_eq!(
      interpret("MatrixMinimalPolynomial[{{2, 1}, {0, 2}}, x]").unwrap(),
      "4 - 4*x + x^2"
    );
    // Distinct eigenvalues 1, 2.
    assert_eq!(
      interpret("MatrixMinimalPolynomial[{{1, 0}, {0, 2}}, x]").unwrap(),
      "2 - 3*x + x^2"
    );
    // Repeated eigenvalue with one Jordan block of size 2 → degree 2, not 3.
    assert_eq!(
      interpret(
        "MatrixMinimalPolynomial[{{1, 1, 0}, {0, 1, 0}, {0, 0, 1}}, x]"
      )
      .unwrap(),
      "1 - 2*x + x^2"
    );
  }

  #[test]
  fn general_and_rational_entries() {
    assert_eq!(
      interpret("MatrixMinimalPolynomial[{{1, 2}, {3, 4}}, x]").unwrap(),
      "-2 - 5*x + x^2"
    );
    assert_eq!(
      interpret("MatrixMinimalPolynomial[{{0, 1}, {-1, 0}}, x]").unwrap(),
      "1 + x^2"
    );
    // Rational matrix entries are handled exactly.
    assert_eq!(
      interpret("MatrixMinimalPolynomial[{{1, 1/2}, {0, 1}}, x]").unwrap(),
      "1 - 2*x + x^2"
    );
  }

  #[test]
  fn variable_other_than_x() {
    assert_eq!(
      interpret("MatrixMinimalPolynomial[{{1, 2}, {3, 4}}, y]").unwrap(),
      "-2 - 5*y + y^2"
    );
  }

  #[test]
  fn non_square_argument_emits_matsq() {
    // A non-(square matrix) first argument — including a bare symbol — emits the
    // matsq message and stays unevaluated. (Unlike MatrixPower, a symbol here is
    // not treated as a potential matrix.)
    for (input, arg) in [
      (
        "MatrixMinimalPolynomial[{{1, 2, 3}, {4, 5, 6}}, x]",
        "{{1, 2, 3}, {4, 5, 6}}",
      ),
      ("MatrixMinimalPolynomial[{1, 2, 3}, x]", "{1, 2, 3}"),
      ("MatrixMinimalPolynomial[5, x]", "5"),
      ("MatrixMinimalPolynomial[a, x]", "a"),
      ("MatrixMinimalPolynomial[{}, x]", "{}"),
    ] {
      clear_state();
      assert_eq!(interpret(input).unwrap(), input);
      let expected = format!(
        "MatrixMinimalPolynomial::matsq: Argument {arg} at position 1 is not \
         a nonempty square matrix."
      );
      assert!(
        woxi::get_captured_messages_raw()
          .iter()
          .any(|m| m.contains(&expected)),
        "expected {expected:?} for {input}"
      );
    }
  }

  // Matrices with symbolic entries return the fully expanded polynomial
  // (matching wolframscript), rather than a factored coefficient form.
  #[test]
  fn symbolic_entries_are_expanded() {
    assert_eq!(
      interpret("MatrixMinimalPolynomial[{{a, b}, {c, d}}, x]").unwrap(),
      "-(b*c) + a*d - a*x - d*x + x^2"
    );
    assert_eq!(
      interpret("MatrixMinimalPolynomial[{{a, 1}, {0, a}}, x]").unwrap(),
      "a^2 - 2*a*x + x^2"
    );
  }

  // Regression: a 3x3 matrix with symbolic entries used to overflow i128 in the
  // polynomial-division path and panic. It now returns the expanded cubic.
  #[test]
  fn symbolic_3x3_does_not_overflow() {
    assert_eq!(
      interpret(
        "MatrixMinimalPolynomial[{{p, q, 0}, {0, p, 0}, {0, 0, r}}, x]"
      )
      .unwrap(),
      "-(p^2*r) + p^2*x + 2*p*r*x - 2*p*x^2 - r*x^2 + x^3"
    );
  }
}

mod permutation_matrix {
  use super::*;

  // PermutationMatrix[perm] has a 1 at (i, perm[i]). Woxi returns the dense
  // matrix (wolframscript returns a sparse StructuredArray whose Normal agrees).
  #[test]
  fn permutation_list() {
    assert_eq!(
      interpret("Normal[PermutationMatrix[{2, 3, 1}]]").unwrap(),
      "{{0, 1, 0}, {0, 0, 1}, {1, 0, 0}}"
    );
    assert_eq!(
      interpret("Normal[PermutationMatrix[{3, 1, 2}]]").unwrap(),
      "{{0, 0, 1}, {1, 0, 0}, {0, 1, 0}}"
    );
    assert_eq!(
      interpret("Normal[PermutationMatrix[{2, 1}]]").unwrap(),
      "{{0, 1}, {1, 0}}"
    );
  }

  // The identity permutation gives the identity matrix.
  #[test]
  fn identity_permutation() {
    assert_eq!(
      interpret("Normal[PermutationMatrix[{1, 2, 3}]]").unwrap(),
      "{{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}"
    );
  }

  // A Cycles object is accepted and converted via PermutationList.
  #[test]
  fn cycles_input() {
    assert_eq!(
      interpret("Normal[PermutationMatrix[Cycles[{{1, 2, 3}}]]]").unwrap(),
      "{{0, 1, 0}, {0, 0, 1}, {1, 0, 0}}"
    );
    assert_eq!(
      interpret("Normal[PermutationMatrix[Cycles[{{1, 2}}]]]").unwrap(),
      "{{0, 1}, {1, 0}}"
    );
  }

  // Multiplying by the matrix permutes coordinates: P . {a,b,c} reorders.
  #[test]
  fn permutes_vector() {
    assert_eq!(
      interpret("PermutationMatrix[{2, 3, 1}] . {a, b, c}").unwrap(),
      "{b, c, a}"
    );
  }
}

mod vandermonde_matrix {
  use super::*;

  // VandermondeMatrix[{x1,...,xn}] has entry (i, j) equal to xi^(j-1). Woxi
  // returns the dense matrix (wolframscript returns a StructuredArray whose
  // Normal agrees).
  #[test]
  fn symbolic_points() {
    assert_eq!(
      interpret("Normal[VandermondeMatrix[{a, b, c}]]").unwrap(),
      "{{1, a, a^2}, {1, b, b^2}, {1, c, c^2}}"
    );
    assert_eq!(
      interpret("Normal[VandermondeMatrix[{x, y}]]").unwrap(),
      "{{1, x}, {1, y}}"
    );
  }

  #[test]
  fn numeric_points() {
    assert_eq!(
      interpret("Normal[VandermondeMatrix[{2, 3, 5}]]").unwrap(),
      "{{1, 2, 4}, {1, 3, 9}, {1, 5, 25}}"
    );
    assert_eq!(
      interpret("Normal[VandermondeMatrix[{1, 2, 3, 4}]]").unwrap(),
      "{{1, 1, 1, 1}, {1, 2, 4, 8}, {1, 3, 9, 27}, {1, 4, 16, 64}}"
    );
  }

  #[test]
  fn single_point() {
    assert_eq!(
      interpret("Normal[VandermondeMatrix[{7}]]").unwrap(),
      "{{1}}"
    );
  }

  // The determinant follows the Vandermonde product formula
  // Prod_{i<j} (xj - xi); here (3-2)(5-2)(5-3) = 6.
  #[test]
  fn determinant() {
    assert_eq!(interpret("Det[VandermondeMatrix[{2, 3, 5}]]").unwrap(), "6");
    assert_eq!(
      interpret("Det[VandermondeMatrix[{1, 2, 4, 8}]]").unwrap(),
      "1008"
    );
  }
}

mod companion_matrix {
  use super::*;

  // CompanionMatrix[{c0,...,c_{n-1}}] is the companion matrix of the monic
  // polynomial x^n + c_{n-1} x^{n-1} + ... + c0: 1's on the subdiagonal and
  // -c_i down the last column.
  #[test]
  fn coefficient_list() {
    assert_eq!(
      interpret("CompanionMatrix[{2, 3, 1}]").unwrap(),
      "{{0, 0, -2}, {1, 0, -3}, {0, 1, -1}}"
    );
    assert_eq!(
      interpret("CompanionMatrix[{1, 1}]").unwrap(),
      "{{0, -1}, {1, -1}}"
    );
    assert_eq!(
      interpret("CompanionMatrix[{6, -5, 0, 1}]").unwrap(),
      "{{0, 0, 0, -6}, {1, 0, 0, 5}, {0, 1, 0, 0}, {0, 0, 1, -1}}"
    );
  }

  #[test]
  fn single_coefficient() {
    assert_eq!(interpret("CompanionMatrix[{5}]").unwrap(), "{{-5}}");
  }

  #[test]
  fn symbolic_coefficients() {
    assert_eq!(
      interpret("CompanionMatrix[{a, b, c}]").unwrap(),
      "{{0, 0, -a}, {1, 0, -b}, {0, 1, -c}}"
    );
  }

  // The characteristic polynomial recovers the defining coefficients.
  #[test]
  fn characteristic_polynomial() {
    assert_eq!(
      interpret("CharacteristicPolynomial[CompanionMatrix[{2, 3, 1}], x]")
        .unwrap(),
      "-2 - 3*x - x^2 - x^3"
    );
  }

  // CompanionMatrix[poly, var] reads the coefficients off an explicit
  // polynomial, dividing through by the leading one so it is monic. A degree-n
  // polynomial gives an n x n matrix.
  #[test]
  fn explicit_polynomial() {
    assert_eq!(
      interpret("CompanionMatrix[5 + 2*x + 3*x^2 + x^3, x]").unwrap(),
      "{{0, 0, -5}, {1, 0, -2}, {0, 1, -3}}"
    );
    assert_eq!(
      interpret("CompanionMatrix[x^2 - 1, x]").unwrap(),
      "{{0, 1}, {1, 0}}"
    );
    // Non-monic input is monicized.
    assert_eq!(
      interpret("CompanionMatrix[2*x^2 + 3*x + 1, x]").unwrap(),
      "{{0, -1/2}, {1, -3/2}}"
    );
    assert_eq!(
      interpret("CompanionMatrix[3*x^3 + 6, x]").unwrap(),
      "{{0, 0, -2}, {1, 0, 0}, {0, 1, 0}}"
    );
    // Coefficients may involve other symbols.
    assert_eq!(
      interpret("CompanionMatrix[x^2 + y*x + 1, x]").unwrap(),
      "{{0, -1}, {1, -y}}"
    );
    // Degree 1 gives the 1 x 1 matrix.
    assert_eq!(interpret("CompanionMatrix[x, x]").unwrap(), "{{0}}");
    // A two-element list stays a coefficient vector, so the {poly, var} shape
    // is read as the coefficients it literally is.
    assert_eq!(
      interpret("CompanionMatrix[{x^2 + y, x}]").unwrap(),
      "{{0, -x^2 - y}, {1, -x}}"
    );
  }

  // The placement argument says where the negated coefficients go. Right is
  // the default; Bottom is its transpose, Left is Right turned through half a
  // turn, and Top is the transpose of Left.
  #[test]
  fn coefficient_placement() {
    assert_eq!(
      interpret("CompanionMatrix[{2, 4, 6}, Right]").unwrap(),
      "{{0, 0, -2}, {1, 0, -4}, {0, 1, -6}}"
    );
    assert_eq!(
      interpret("CompanionMatrix[{2, 4, 6}]").unwrap(),
      "{{0, 0, -2}, {1, 0, -4}, {0, 1, -6}}"
    );
    assert_eq!(
      interpret("CompanionMatrix[{2, 4, 6}, Bottom]").unwrap(),
      "{{0, 1, 0}, {0, 0, 1}, {-2, -4, -6}}"
    );
    assert_eq!(
      interpret("CompanionMatrix[{2, 4, 6}, Left]").unwrap(),
      "{{-6, 1, 0}, {-4, 0, 1}, {-2, 0, 0}}"
    );
    assert_eq!(
      interpret("CompanionMatrix[{2, 4, 6}, Top]").unwrap(),
      "{{-6, -4, -2}, {1, 0, 0}, {0, 1, 0}}"
    );
    // A 1 x 1 matrix looks the same whichever way it is oriented.
    assert_eq!(interpret("CompanionMatrix[{5}, Top]").unwrap(), "{{-5}}");
    assert_eq!(interpret("CompanionMatrix[{5}, Left]").unwrap(), "{{-5}}");
    // The polynomial form takes a placement as its third argument.
    assert_eq!(
      interpret("CompanionMatrix[x^3 + 2*x^2 + 3*x + 4, x, Left]").unwrap(),
      "{{-2, 1, 0}, {-3, 0, 1}, {-4, 0, 0}}"
    );
    assert_eq!(
      interpret("CompanionMatrix[x^4 - 1, x, Bottom]").unwrap(),
      "{{0, 1, 0, 0}, {0, 0, 1, 0}, {0, 0, 0, 1}, {1, 0, 0, 0}}"
    );
  }

  // An empty coefficient vector gives a single empty row.
  #[test]
  fn empty_coefficient_vector() {
    assert_eq!(interpret("CompanionMatrix[{}]").unwrap(), "{{}}");
    assert_eq!(interpret("CompanionMatrix[{}, Left]").unwrap(), "{{}}");
  }

  #[test]
  fn invalid_arguments_emit_messages() {
    use woxi::interpret_with_stdout;
    // A placement that is not one of the four sides.
    let r =
      interpret_with_stdout("CompanionMatrix[{5, 2, 3, 1}, foo]").unwrap();
    assert_eq!(r.result, "CompanionMatrix[{5, 2, 3, 1}, foo]");
    assert!(
      r.warnings.iter().any(|w| w
        == "CompanionMatrix::plspecc: Specification foo for placement of \
            coefficients must be Top, Bottom, Left or Right."),
      "expected plspecc message, got {:?}",
      r.warnings
    );
    // With a coefficient vector the second argument is a placement, never a
    // variable.
    let r = interpret_with_stdout("CompanionMatrix[{5, 2, 3, 1}, x]").unwrap();
    assert!(
      r.warnings
        .iter()
        .any(|w| w.contains("CompanionMatrix::plspecc: Specification x")),
      "expected plspecc message, got {:?}",
      r.warnings
    );
    // Neither a constant nor a non-polynomial has a companion matrix.
    let r = interpret_with_stdout("CompanionMatrix[5, x]").unwrap();
    assert_eq!(r.result, "CompanionMatrix[5, x]");
    assert!(
      r.warnings.iter().any(|w| w
        == "CompanionMatrix::clorpoly: Argument 5 is neither a non-empty list \
            of coefficients nor an explicit polynomial in a given variable."),
      "expected clorpoly message, got {:?}",
      r.warnings
    );
    let r = interpret_with_stdout("CompanionMatrix[Sin[x], x]").unwrap();
    assert!(
      r.warnings
        .iter()
        .any(|w| w.contains("CompanionMatrix::clorpoly: Argument Sin[x]")),
      "expected clorpoly message, got {:?}",
      r.warnings
    );
  }
}

mod roll_pitch_yaw_matrix_tests {
  use woxi::interpret;

  // R_x(γ).R_y(β).R_z(α) — rotations applied in reverse order of the angle
  // list (wolframscript's default {3, 2, 1} convention).
  #[test]
  fn exact_angles() {
    assert_eq!(
      interpret("RollPitchYawMatrix[{Pi/2, 0, Pi/2}]").unwrap(),
      "{{0, -1, 0}, {0, 0, -1}, {1, 0, 0}}"
    );
    assert_eq!(
      interpret("RollPitchYawMatrix[{Pi/4, 0, 0}]").unwrap(),
      "{{1/Sqrt[2], -(1/Sqrt[2]), 0}, {1/Sqrt[2], 1/Sqrt[2], 0}, {0, 0, 1}}"
    );
  }

  #[test]
  fn explicit_axis_sequence() {
    assert_eq!(
      interpret("RollPitchYawMatrix[{Pi/2, Pi/2, 0}, {1, 2, 3}]").unwrap(),
      "{{0, 1, 0}, {0, 0, -1}, {-1, 0, 0}}"
    );
  }

  // The identity RollPitchYawMatrix[{α,β,γ}, {p,q,r}] =
  // EulerMatrix[{γ,β,α}, {r,q,p}], verified symbolically in wolframscript.
  #[test]
  fn euler_matrix_delegation() {
    assert_eq!(
      interpret(
        "RollPitchYawMatrix[{a, b, c}] === EulerMatrix[{c, b, a}, {1, 2, 3}]"
      )
      .unwrap(),
      "True"
    );
    assert_eq!(
      interpret(
        "RollPitchYawMatrix[{a, b, c}, {3, 1, 3}] === EulerMatrix[{c, b, a}, {3, 1, 3}]"
      )
      .unwrap(),
      "True"
    );
  }

  // A non-list argument emits ::ang and echoes.
  #[test]
  fn invalid_angles() {
    assert_eq!(
      interpret("RollPitchYawMatrix[a]").unwrap(),
      "RollPitchYawMatrix[a]"
    );
  }
}

mod lyapunov_solve_tests {
  use woxi::interpret;

  // LyapunovSolve[a, c] solves a.x + x.aᵀ == c exactly over the rationals.
  #[test]
  fn continuous() {
    assert_eq!(
      interpret("LyapunovSolve[{{1, 2}, {0, 3}}, {{1, 0}, {0, 1}}]").unwrap(),
      "{{2/3, -1/12}, {-1/12, 1/6}}"
    );
    assert_eq!(
      interpret("LyapunovSolve[{{-1, 0}, {0, -2}}, {{4, 2}, {2, 4}}]").unwrap(),
      "{{-2, -2/3}, {-2/3, -1}}"
    );
    // Machine reals convert exactly and round back, matching wolframscript
    // to the last digit.
    assert_eq!(
      interpret("LyapunovSolve[{{1., 2.}, {0., 3.}}, {{1., 0.}, {0., 1.}}]")
        .unwrap(),
      "{{0.6666666666666666, -0.08333333333333333}, {-0.08333333333333333, 0.16666666666666666}}"
    );
  }

  // The three-argument form is the general Sylvester equation
  // a.x + x.b == c (b untransposed), allowing rectangular c.
  #[test]
  fn sylvester() {
    assert_eq!(
      interpret(
        "LyapunovSolve[{{1, 2}, {0, 3}}, {{4, 5}, {6, 7}}, {{1, 0}, {0, 1}}]"
      )
      .unwrap(),
      "{{5/4, -33/40}, {-3/20, 7/40}}"
    );
    assert_eq!(
      interpret("LyapunovSolve[{{1, 0}, {0, 2}}, {{3}}, {{1}, {1}}]").unwrap(),
      "{{1/4}, {1/5}}"
    );
  }

  // DiscreteLyapunovSolve[a, c] solves a.x.aᵀ - x == c; the 3-argument form
  // solves a.x.b - x == c.
  #[test]
  fn discrete() {
    assert_eq!(
      interpret(
        "DiscreteLyapunovSolve[{{1/2, 0}, {0, 1/3}}, {{1, 0}, {0, 1}}]"
      )
      .unwrap(),
      "{{-4/3, 0}, {0, -9/8}}"
    );
    assert_eq!(
      interpret("DiscreteLyapunovSolve[{{0, 1}, {-1/2, 0}}, {{1, 2}, {2, 1}}]")
        .unwrap(),
      "{{-8/3, -4/3}, {-4/3, -5/3}}"
    );
    assert_eq!(
      interpret(
        "DiscreteLyapunovSolve[{{1/2, 0}, {0, 1/3}}, {{1/4, 0}, {0, 1/5}}, {{1, 0}, {0, 1}}]"
      )
      .unwrap(),
      "{{-8/7, 0}, {0, -15/14}}"
    );
  }

  // Singular systems emit ::nosol; shape errors emit ::matsq/::ndims;
  // non-diagonal symbolic matrices stay unevaluated (wolframscript's
  // general symbolic path produces large unsimplified Conjugate quotients
  // that are out of scope).
  #[test]
  fn error_forms() {
    assert_eq!(
      interpret("LyapunovSolve[{{1, -1}, {1, -1}}, {{1, 0}, {0, 1}}]").unwrap(),
      "LyapunovSolve[{{1, -1}, {1, -1}}, {{1, 0}, {0, 1}}]"
    );
    assert_eq!(
      interpret("DiscreteLyapunovSolve[{{1, 0}, {0, 1}}, {{1, 0}, {0, 1}}]")
        .unwrap(),
      "DiscreteLyapunovSolve[{{1, 0}, {0, 1}}, {{1, 0}, {0, 1}}]"
    );
    assert_eq!(
      interpret("LyapunovSolve[{{1, 2}}, {{1, 0}, {0, 1}}]").unwrap(),
      "LyapunovSolve[{{1, 2}}, {{1, 0}, {0, 1}}]"
    );
    assert_eq!(
      interpret("LyapunovSolve[{{1, 2}, {0, 3}}, {{1, 0}}]").unwrap(),
      "LyapunovSolve[{{1, 2}, {0, 3}}, {{1, 0}}]"
    );
    assert_eq!(
      interpret("LyapunovSolve[{{a, 1}, {0, b}}, {{1, 0}, {0, 1}}]").unwrap(),
      "LyapunovSolve[{{a, 1}, {0, b}}, {{1, 0}, {0, 1}}]"
    );
  }

  // A diagonal symbolic first matrix decouples entrywise into
  // wolframscript's Conjugate closed forms.
  #[test]
  fn symbolic_diagonal() {
    assert_eq!(
      interpret("LyapunovSolve[{{a, 0}, {0, b}}, {{1, 0}, {0, 1}}]").unwrap(),
      "{{(a + Conjugate[a])^(-1), 0}, {0, (b + Conjugate[b])^(-1)}}"
    );
    assert_eq!(
      interpret("LyapunovSolve[{{a, 0}, {0, b}}, {{c, 0}, {0, d}}]").unwrap(),
      "{{c/(a + Conjugate[a]), 0}, {0, d/(b + Conjugate[b])}}"
    );
    assert_eq!(
      interpret("LyapunovSolve[{{a, 0}, {0, b}}, {{0, 1}, {2, 0}}]").unwrap(),
      "{{0, (a + Conjugate[b])^(-1)}, {2/(b + Conjugate[a]), 0}}"
    );
    assert_eq!(
      interpret("LyapunovSolve[{{a}}, {{c}}]").unwrap(),
      "{{c/(a + Conjugate[a])}}"
    );
    assert_eq!(
      interpret("LyapunovSolve[{{2, 0}, {0, 3}}, {{c, 0}, {0, d}}]").unwrap(),
      "{{c/4, 0}, {0, d/6}}"
    );
    assert_eq!(
      interpret("DiscreteLyapunovSolve[{{a, 0}, {0, b}}, {{1, 0}, {0, 1}}]")
        .unwrap(),
      "{{(-1 + a*Conjugate[a])^(-1), 0}, {0, (-1 + b*Conjugate[b])^(-1)}}"
    );
  }
}

mod modulus_option {
  use super::*;

  #[test]
  fn det_reduces_mod_m() {
    assert_eq!(
      interpret("Det[{{1, 2}, {3, 4}}, Modulus -> 5]").unwrap(),
      "3"
    );
    assert_eq!(
      interpret("Det[{{2, 3, 1}, {0, 4, 6}, {1, 1, 1}}, Modulus -> 5]")
        .unwrap(),
      "0"
    );
    // Composite moduli are fine for Det, and Modulus -> 0 means
    // ordinary arithmetic
    assert_eq!(
      interpret("Det[{{1, 2}, {3, 4}}, Modulus -> 6]").unwrap(),
      "4"
    );
    assert_eq!(
      interpret("Det[{{1, 2}, {3, 4}}, Modulus -> 0]").unwrap(),
      "-2"
    );
  }

  #[test]
  fn inverse_mod_m() {
    assert_eq!(
      interpret("Inverse[{{1, 2}, {3, 4}}, Modulus -> 5]").unwrap(),
      "{{3, 1}, {4, 2}}"
    );
    // Composite modulus works when the determinant is invertible
    assert_eq!(
      interpret("Inverse[{{1, 2}, {3, 4}}, Modulus -> 9]").unwrap(),
      "{{7, 1}, {6, 4}}"
    );
  }

  // A singular matrix emits `sing` showing the mod-reduced matrix.
  #[test]
  fn inverse_singular_emits_sing() {
    let result =
      woxi::interpret_with_stdout("Inverse[{{1, 3}, {2, 6}}, Modulus -> 5]")
        .unwrap();
    assert_eq!(result.result, "Inverse[{{1, 3}, {2, 6}}, Modulus -> 5]");
    assert!(
      result.warnings.iter().any(
        |w| w.contains("Inverse::sing: Matrix {{1, 3}, {2, 1}} is singular.")
      ),
      "expected sing, got {:?}",
      result.warnings
    );
  }

  #[test]
  fn row_reduce_mod_p() {
    assert_eq!(
      interpret("RowReduce[{{1, 2, 3}, {4, 5, 6}}, Modulus -> 7]").unwrap(),
      "{{1, 0, 6}, {0, 1, 2}}"
    );
    assert_eq!(
      interpret("RowReduce[{{2, 4}, {1, 3}}, Modulus -> 5]").unwrap(),
      "{{1, 0}, {0, 1}}"
    );
    assert_eq!(
      interpret("RowReduce[{{0, 0}, {0, 0}}, Modulus -> 3]").unwrap(),
      "{{0, 0}, {0, 0}}"
    );
  }

  #[test]
  fn row_reduce_rejects_composite_modulus() {
    let result =
      woxi::interpret_with_stdout("RowReduce[{{2, 4}, {1, 3}}, Modulus -> 6]")
        .unwrap();
    assert_eq!(result.result, "RowReduce[{{2, 4}, {1, 3}}, Modulus -> 6]");
    assert!(
      result.warnings.iter().any(|w| w.contains(
        "RowReduce::nmod: {{2, 4}, {1, 3}} cannot be reduced in non-prime \
         modulus 6."
      )),
      "expected nmod, got {:?}",
      result.warnings
    );
  }

  #[test]
  fn null_space_mod_m() {
    assert_eq!(
      interpret("NullSpace[{{1, 2}, {2, 4}}, Modulus -> 5]").unwrap(),
      "{{3, 1}}"
    );
    assert_eq!(
      interpret("NullSpace[{{1, 2, 3}, {2, 4, 6}, {0, 1, 1}}, Modulus -> 7]")
        .unwrap(),
      "{{6, 6, 1}}"
    );
    assert_eq!(
      interpret("NullSpace[{{1, 0}, {0, 1}}, Modulus -> 5]").unwrap(),
      "{}"
    );
    // Free columns are taken in reverse order with the free variable 1
    assert_eq!(
      interpret("NullSpace[{{1, 2, 3}}, Modulus -> 5]").unwrap(),
      "{{2, 0, 1}, {3, 1, 0}}"
    );
    // Composite moduli work when the pivots stay invertible
    assert_eq!(
      interpret("NullSpace[{{1, 2}, {2, 4}}, Modulus -> 6]").unwrap(),
      "{{4, 1}}"
    );
  }

  #[test]
  fn linear_solve_mod_p() {
    assert_eq!(
      interpret("LinearSolve[{{1, 2}, {3, 4}}, {5, 6}, Modulus -> 7]").unwrap(),
      "{3, 1}"
    );
    // Underdetermined systems set the free variables to 0
    assert_eq!(
      interpret("LinearSolve[{{1, 2}, {2, 4}}, {3, 6}, Modulus -> 5]").unwrap(),
      "{3, 0}"
    );
    assert_eq!(
      interpret("LinearSolve[{{1, 2, 3}}, {4}, Modulus -> 5]").unwrap(),
      "{4, 0, 0}"
    );
    // A matrix right-hand side solves column-wise
    assert_eq!(
      interpret("LinearSolve[{{1, 2}, {2, 4}}, {{3}, {6}}, Modulus -> 5]")
        .unwrap(),
      "{{3}, {0}}"
    );
  }

  #[test]
  fn linear_solve_inconsistent_emits_nosol() {
    let result = woxi::interpret_with_stdout(
      "LinearSolve[{{1, 2}, {2, 4}}, {3, 7}, Modulus -> 5]",
    )
    .unwrap();
    assert_eq!(
      result.result,
      "LinearSolve[{{1, 2}, {2, 4}}, {3, 7}, Modulus -> 5]"
    );
    assert!(
      result.warnings.iter().any(|w| w.contains(
        "LinearSolve::nosol: Linear equation encountered that has no \
         solution."
      )),
      "expected nosol, got {:?}",
      result.warnings
    );
  }

  #[test]
  fn matrix_rank_mod_p() {
    assert_eq!(
      interpret("MatrixRank[{{1, 2}, {3, 6}}, Modulus -> 3]").unwrap(),
      "1"
    );
    assert_eq!(
      interpret("MatrixRank[{{1, 2}, {3, 4}}, Modulus -> 5]").unwrap(),
      "2"
    );
    assert_eq!(
      interpret("MatrixRank[{{0, 0}, {0, 0}}, Modulus -> 3]").unwrap(),
      "0"
    );
  }

  #[test]
  fn matrix_rank_rejects_composite_modulus() {
    let result =
      woxi::interpret_with_stdout("MatrixRank[{{2, 4}, {1, 3}}, Modulus -> 6]")
        .unwrap();
    assert_eq!(result.result, "MatrixRank[{{2, 4}, {1, 3}}, Modulus -> 6]");
    assert!(
      result.warnings.iter().any(|w| w.contains(
        "MatrixRank::modp: The value of the option Modulus -> 6 should be \
         a prime number or zero."
      )),
      "expected modp, got {:?}",
      result.warnings
    );
  }
}

mod sparse_array_matrix_functions {
  use super::*;

  // Matrix routines densify a SparseArray operand and behave like the dense
  // case, matching Wolfram.
  const SA: &str =
    "SparseArray[{{1, 1} -> 2, {1, 2} -> 1, {2, 2} -> 3}, {2, 2}]";

  #[test]
  fn det() {
    assert_eq!(interpret(&format!("Det[{SA}]")).unwrap(), "6");
  }

  #[test]
  fn eigenvalues() {
    assert_eq!(interpret(&format!("Eigenvalues[{SA}]")).unwrap(), "{3, 2}");
  }

  #[test]
  fn eigenvectors() {
    assert_eq!(
      interpret(&format!("Eigenvectors[{SA}]")).unwrap(),
      "{{1, 1}, {1, 0}}"
    );
  }

  #[test]
  fn matrix_rank() {
    assert_eq!(interpret(&format!("MatrixRank[{SA}]")).unwrap(), "2");
  }

  #[test]
  fn characteristic_polynomial() {
    assert_eq!(
      interpret(&format!("CharacteristicPolynomial[{SA}, x]")).unwrap(),
      "6 - 5*x + x^2"
    );
  }

  #[test]
  fn linear_solve() {
    assert_eq!(
      interpret(&format!("LinearSolve[{SA}, {{1, 1}}]")).unwrap(),
      "{1/3, 1/3}"
    );
  }

  #[test]
  fn minors() {
    assert_eq!(
      interpret(&format!("Minors[{SA}]")).unwrap(),
      "{{2, 1}, {0, 3}}"
    );
  }
}

mod sparse_array_arithmetic {
  use super::*;

  // A SparseArray combined with a dense list threads element-wise as its dense
  // form, rather than being broadcast whole against each list element.
  #[test]
  fn sparse_plus_dense_vector() {
    assert_eq!(
      interpret("SparseArray[{1 -> 5, 2 -> 3}, 3] + {1, 1, 1}").unwrap(),
      "{6, 4, 1}"
    );
    assert_eq!(
      interpret("{1, 1, 1} + SparseArray[{1 -> 5, 2 -> 3}, 3]").unwrap(),
      "{6, 4, 1}"
    );
  }

  // Times preserves the zero pattern (0 * x == 0), so a SparseArray multiplied
  // by a dense vector stays a SparseArray rather than densifying.
  #[test]
  fn sparse_times_dense_vector() {
    assert_eq!(
      interpret("SparseArray[{1 -> 5, 2 -> 3}, 3] * {2, 2, 2}").unwrap(),
      "SparseArray[Automatic, {3}, 0, {1, {{0, 2}, {{1}, {2}}}, {10, 6}}]"
    );
  }

  // The function-call form keeps the product sparse like the infix form.
  #[test]
  fn sparse_times_dense_vector_function_form() {
    assert_eq!(
      interpret("Times[{1, 2}, SparseArray[{1 -> 3}, 2]]").unwrap(),
      "SparseArray[Automatic, {2}, 0, {1, {{0, 1}, {{1}}}, {3}}]"
    );
  }

  #[test]
  fn sparse_minus_dense_vector() {
    assert_eq!(
      interpret("SparseArray[{1 -> 5, 2 -> 3}, 3] - {1, 2, 3}").unwrap(),
      "{4, 1, -3}"
    );
    assert_eq!(
      interpret("{10, 20, 30} - SparseArray[{1 -> 5}, 3]").unwrap(),
      "{5, 20, 30}"
    );
  }

  // Function-call (Listable) form threads the same way.
  #[test]
  fn sparse_plus_dense_function_form() {
    assert_eq!(
      interpret("Plus[SparseArray[{1 -> 5, 2 -> 3}, 3], {1, 1, 1}]").unwrap(),
      "{6, 4, 1}"
    );
  }

  // Adding a scalar shifts the background rather than densifying.
  #[test]
  fn sparse_plus_scalar_shifts_the_background() {
    assert_eq!(
      interpret("SparseArray[{1 -> 1}, 3] + 1").unwrap(),
      "SparseArray[Automatic, {3}, 1, {1, {{0, 1}, {{1}}}, {2}}]"
    );
    assert_eq!(
      interpret("SparseArray[{{1, 1} -> 1}, {2, 2}] + 1").unwrap(),
      "SparseArray[Automatic, {2, 2}, 1, {1, {{0, 1, 1}, {{1}}}, {2}}]"
    );
    // The stored entry survives even when it coincides with 0.
    assert_eq!(
      interpret("SparseArray[{1 -> 1}, 3] - 1").unwrap(),
      "SparseArray[Automatic, {3}, -1, {1, {{0, 1}, {{1}}}, {0}}]"
    );
    assert_eq!(
      interpret("Normal[SparseArray[{1 -> 1}, 3] + 1]").unwrap(),
      "{2, 1, 1}"
    );
    assert_eq!(
      interpret("Head[SparseArray[{1 -> 1}, 3] + 1]").unwrap(),
      "SparseArray"
    );
    assert_eq!(
      interpret("ArrayRules[SparseArray[{1 -> 1}, 3] + 1]").unwrap(),
      "{{1} -> 2, {_} -> 1}"
    );
  }

  #[test]
  fn sparse_times_and_negated_scalar_keep_a_zero_background() {
    assert_eq!(
      interpret("SparseArray[{1 -> 1}, 3] * 2").unwrap(),
      "SparseArray[Automatic, {3}, 0, {1, {{0, 1}, {{1}}}, {2}}]"
    );
    assert_eq!(
      interpret("-SparseArray[{1 -> 1}, 3]").unwrap(),
      "SparseArray[Automatic, {3}, 0, {1, {{0, 1}, {{1}}}, {-1}}]"
    );
    assert_eq!(
      interpret("SparseArray[{1 -> 2}, 3]/2").unwrap(),
      "SparseArray[Automatic, {3}, 0, {1, {{0, 1}, {{1}}}, {1}}]"
    );
  }

  #[test]
  fn sparse_raised_to_a_power() {
    assert_eq!(
      interpret("SparseArray[{1 -> 1}, 3]^2").unwrap(),
      "SparseArray[Automatic, {3}, 0, {1, {{0, 1}, {{1}}}, {1}}]"
    );
    assert_eq!(
      interpret("SparseArray[{1 -> 4}, 3]^(1/2)").unwrap(),
      "SparseArray[Automatic, {3}, 0, {1, {{0, 1}, {{1}}}, {2}}]"
    );
  }

  #[test]
  fn two_sparse_arrays_combine_over_the_union_of_their_positions() {
    assert_eq!(
      interpret("SparseArray[{1 -> 1}, 3] + SparseArray[{2 -> 5}, 3]").unwrap(),
      "SparseArray[Automatic, {3}, 0, {1, {{0, 2}, {{1}, {2}}}, {1, 5}}]"
    );
    assert_eq!(
      interpret("SparseArray[{1 -> 1}, 3] * SparseArray[{1 -> 2}, 3]").unwrap(),
      "SparseArray[Automatic, {3}, 0, {1, {{0, 1}, {{1}}}, {2}}]"
    );
  }

  // A large, mostly filled SparseArray: the result matches the dense
  // computation (LowPassAndHighPassFilteringOfImages used to time out on
  // the quadratic stored-position bookkeeping).
  #[test]
  fn arithmetic_on_a_large_sparse_array() {
    assert_eq!(
      interpret(
        "s = SparseArray[Table[i + j, {i, 60}, {j, 60}]]; \
         {Normal[2^s] == 2^Normal[s], Normal[s + 1] == Normal[s] + 1}"
      )
      .unwrap(),
      "{True, True}"
    );
  }

  // An empty array of any size is built without densifying
  // (EstimatingACenteredMatern1Process allocates 8192 x 8192 ones).
  #[test]
  fn empty_sparse_array_of_large_dimensions() {
    assert_eq!(
      interpret(
        "s = SparseArray[{}, {8192, 8192}]; {Dimensions[s], s[[5, 7]]}"
      )
      .unwrap(),
      "{{8192, 8192}, 0}"
    );
    assert_eq!(
      interpret("InputForm[SparseArray[{}, {2, 2}, 5]]").unwrap(),
      "InputForm[SparseArray[Automatic, {2, 2}, 5, {1, {{0, 0, 0}, {}}, {}}]]"
    );
  }

  // Part assignment, Transpose and matrix-vector Dot work on the stored
  // entries (wolframscript-verified results).
  #[test]
  fn sparse_operations_on_stored_entries() {
    assert_eq!(
      interpret(
        "g = SparseArray[{Band[{1, 1}] -> 1., Band[{2, 1}] -> 2.}, {5, 5}]; \
         g[[3, 1 ;; 3]] = {5., 6., 7.}; g[[-1, -1]] = 0; \
         g[[2 ;; 3, 4 ;; 5]] = {{a, b}, {c, d}}; g[[1, All]] = 9; Normal[g]"
      )
      .unwrap(),
      "{{9, 9, 9, 9, 9}, {2., 1., 0, a, b}, {5., 6., 7., c, d}, {0, 0, 2., 1., 0}, {0, 0, 0, 2., 0}}"
    );
    assert_eq!(
      interpret(
        "g = SparseArray[{{1, 2} -> 3, {3, 1} -> x, {2, 4} -> 5.}, {3, 4}]; \
         Normal[Transpose[g]] === Transpose[Normal[g]]"
      )
      .unwrap(),
      "True"
    );
    assert_eq!(
      interpret(
        "g = SparseArray[{{1, 2} -> 3, {3, 1} -> 2, {3, 3} -> 1.5}, {3, 3}]; \
         {g . {1., 2., 3.}, g . {1, 2, 3}, {1., 2., 3.} . g, g . {a, b, c}}"
      )
      .unwrap(),
      "{{6., 0., 6.5}, {6., 0., 6.5}, {6., 3., 4.5}, {3.*b, 0, 2.*a + 1.5*c}}"
    );
  }

  #[test]
  fn chained_sparse_arithmetic() {
    assert_eq!(
      interpret("Normal[2 SparseArray[{1 -> 1, 3 -> 2}, 4] + 1]").unwrap(),
      "{3, 1, 5, 1}"
    );
  }

  // Dividing by a SparseArray whose background is 0 gives a ComplexInfinity
  // background, reported once and tagged like the `1/x` syntax.
  #[test]
  fn dividing_by_a_sparse_array_reports_power_infy_once() {
    assert_eq!(
      interpret("1/SparseArray[{1 -> 2}, 3]").unwrap(),
      "SparseArray[Automatic, {3}, ComplexInfinity, {1, {{0, 1}, {{1}}}, {1/2}}]"
    );
    let msgs = woxi::get_captured_messages_raw();
    let infy: Vec<_> = msgs
      .iter()
      .filter(|m| m.contains("Power::infy: Infinite expression"))
      .collect();
    assert_eq!(infy.len(), 1, "expected one Power::infy, got {msgs:?}");
  }
}

// StateSpaceModel objects and their structural control matrices.
// All outputs verified against wolframscript.
mod control_systems {
  use super::*;

  #[test]
  fn state_space_model_echoes() {
    assert_eq!(
      interpret(
        "StateSpaceModel[{{{0, 1}, {-1, -1}}, {{0}, {1}}, {{1, 0}}, {{0}}}]"
      )
      .unwrap(),
      "StateSpaceModel[{{{0, 1}, {-1, -1}}, {{0}, {1}}, {{1, 0}}, {{0}}}]"
    );
  }

  #[test]
  fn observability_matrix() {
    assert_eq!(
      interpret(
        "ObservabilityMatrix[StateSpaceModel[{{{0, 1}, {-1, -1}}, {{0}, {1}}, {{1, 0}}, {{0}}}]]"
      )
      .unwrap(),
      "{{1, 0}, {0, 1}}"
    );
    // Symbolic entries flow through the iterated Dot products.
    assert_eq!(
      interpret(
        "ObservabilityMatrix[StateSpaceModel[{{{a, b}, {c, d}}, {{1}, {0}}, {{1, 0}}, {{0}}}]]"
      )
      .unwrap(),
      "{{1, 0}, {a, b}}"
    );
    assert_eq!(
      interpret(
        "ObservabilityMatrix[StateSpaceModel[{{{1, 0, 0}, {0, 2, 0}, {0, 0, 3}}, {{1}, {1}, {1}}, {{1, 1, 1}}, {{0}}}]]"
      )
      .unwrap(),
      "{{1, 1, 1}, {1, 2, 3}, {1, 4, 9}}"
    );
    // A multi-output c stacks its row blocks.
    assert_eq!(
      interpret(
        "ObservabilityMatrix[StateSpaceModel[{{{1, 1}, {0, 1}}, {{1}, {1}}, {{1, 0}, {0, 1}}, {{0}, {0}}}]]"
      )
      .unwrap(),
      "{{1, 0}, {0, 1}, {1, 1}, {0, 1}}"
    );
    // Non-models stay unevaluated.
    assert_eq!(
      interpret("ObservabilityMatrix[x]").unwrap(),
      "ObservabilityMatrix[x]"
    );
  }

  #[test]
  fn controllability_matrix() {
    assert_eq!(
      interpret(
        "ControllabilityMatrix[StateSpaceModel[{{{0, 1}, {-1, -1}}, {{0}, {1}}, {{1, 0}}, {{0}}}]]"
      )
      .unwrap(),
      "{{0, 1}, {1, -1}}"
    );
    assert_eq!(
      interpret(
        "ControllabilityMatrix[StateSpaceModel[{{{a, b}, {c, d}}, {{1}, {0}}, {{1, 0}}, {{0}}}]]"
      )
      .unwrap(),
      "{{1, a}, {0, c}}"
    );
    // A multi-input b joins its column blocks.
    assert_eq!(
      interpret(
        "ControllabilityMatrix[StateSpaceModel[{{{1, 1}, {0, 1}}, {{1, 0}, {0, 1}}, {{1, 0}}, {{0, 0}}}]]"
      )
      .unwrap(),
      "{{1, 0, 1, 1}, {0, 1, 0, 1}}"
    );
  }
}

/// `SchurDecomposition[m]` gives `{q, t}` with `m == q . t . Transpose[q]`,
/// `q` orthogonal and `t` quasi-upper-triangular. The factors are not unique
/// — the eigenvalue order along `t` and the column signs of `q` follow the
/// iteration — so only the cases where the answer is canonical are pinned
/// exactly; the rest are checked through the properties that define them.
mod schur_decomposition {
  use super::*;

  #[test]
  fn an_already_triangular_matrix_is_its_own_schur_form() {
    clear_state();
    for (code, expected) in [
      (
        "ToString[SchurDecomposition[N[{{2, 0}, {0, 3}}]], InputForm]",
        "{{{1., 0.}, {0., 1.}}, {{2., 0.}, {0., 3.}}}",
      ),
      (
        "ToString[SchurDecomposition[N[{{1, 2}, {0, 3}}]], InputForm]",
        "{{{1., 0.}, {0., 1.}}, {{1., 2.}, {0., 3.}}}",
      ),
      // A rotation block is already the real Schur form of a complex pair.
      (
        "ToString[SchurDecomposition[N[{{0, 1}, {-1, 0}}]], InputForm]",
        "{{{1., 0.}, {0., 1.}}, {{0., 1.}, {-1., 0.}}}",
      ),
      (
        "ToString[SchurDecomposition[N[{{0, -2}, {1, 0}}]], InputForm]",
        "{{{1., 0.}, {0., 1.}}, {{0., -2.}, {1., 0.}}}",
      ),
      (
        "ToString[SchurDecomposition[{{2.}}], InputForm]",
        "{{{1.}}, {{2.}}}",
      ),
      (
        "ToString[SchurDecomposition[N[{{0, 1, 0}, {-1, 0, 0}, {0, 0, 5}}]], InputForm]",
        "{{{1., 0., 0.}, {0., 1., 0.}, {0., 0., 1.}}, \
         {{0., 1., 0.}, {-1., 0., 0.}, {0., 0., 5.}}}",
      ),
    ] {
      assert_eq!(
        interpret(code).unwrap(),
        expected.replace("         ", ""),
        "{code}"
      );
    }
  }

  #[test]
  fn the_factors_rebuild_the_matrix() {
    clear_state();
    for matrix in [
      "N[{{1, 2}, {3, 4}}]",
      "N[{{4, 1, 0}, {1, 3, 1}, {0, 1, 2}}]",
      "N[{{1, 2, 3}, {4, 5, 6}, {7, 8, 10}}]",
    ] {
      let setup = format!("a = {matrix}; {{q, t}} = SchurDecomposition[a]; ");
      let zeros = interpret(&format!(
        "ToString[ConstantArray[0, Dimensions[{matrix}]], InputForm]"
      ))
      .unwrap();
      // q is orthogonal.
      assert_eq!(
        interpret(&format!(
          "{setup}ToString[Chop[q . Transpose[q] - IdentityMatrix[Length[a]]], InputForm]"
        ))
        .unwrap(),
        zeros,
        "{matrix}"
      );
      // and it conjugates t back to the matrix.
      assert_eq!(
        interpret(&format!(
          "{setup}ToString[Chop[q . t . Transpose[q] - a], InputForm]"
        ))
        .unwrap(),
        zeros,
        "{matrix}"
      );
    }
  }

  #[test]
  fn the_diagonal_carries_the_eigenvalues() {
    clear_state();
    assert_eq!(
      interpret(
        "ToString[Round[Sort[Diagonal[Last[SchurDecomposition[\
         N[{{4, 1, 0}, {1, 3, 1}, {0, 1, 2}}]]]]], 0.0001], InputForm]"
      )
      .unwrap(),
      "{1.2679, 3., 4.7321}"
    );
    assert_eq!(
      interpret(
        "ToString[Round[Sort[Diagonal[Last[SchurDecomposition[\
         N[{{1, 2, 3}, {4, 5, 6}, {7, 8, 10}}]]]]], 0.00001], InputForm]"
      )
      .unwrap(),
      "{-0.9057400000000001, 0.19825, 16.70749}"
    );
  }

  #[test]
  fn t_is_quasi_upper_triangular() {
    clear_state();
    // Nothing survives below the first subdiagonal, and a real pair leaves
    // the subdiagonal itself at zero.
    assert_eq!(
      interpret(
        "t = Last[SchurDecomposition[N[{{1, 2, 3}, {4, 5, 6}, {7, 8, 10}}]]]; \
         ToString[{Chop[t[[2, 1]]], Chop[t[[3, 1]]], Chop[t[[3, 2]]]}, InputForm]"
      )
      .unwrap(),
      "{0, 0, 0}"
    );
    assert_eq!(
      interpret(
        "ToString[Dimensions[SchurDecomposition[N[{{1, 2}, {3, 4}}]]], InputForm]"
      )
      .unwrap(),
      "{2, 2, 2}"
    );
  }

  #[test]
  fn an_exact_matrix_has_no_machine_precision_form() {
    clear_state();
    let result =
      interpret_with_stdout("SchurDecomposition[{{1, 2}, {3, 4}}]").unwrap();
    assert_eq!(result.result, "SchurDecomposition[{{1, 2}, {3, 4}}]");
    assert!(
      result.warnings.iter().any(|m| m.contains(
        "SchurDecomposition::schurf: SchurDecomposition has received a matrix \
         with infinite precision."
      )),
      "expected a schurf message, got {:?}",
      result.warnings
    );
    // A single inexact entry is enough to make it a machine-precision matrix.
    assert_eq!(
      interpret("ToString[SchurDecomposition[{{1., 2}, {0, 3}}], InputForm]")
        .unwrap(),
      "{{{1., 0.}, {0., 1.}}, {{1., 2.}, {0., 3.}}}"
    );
  }

  #[test]
  fn a_non_square_argument_is_reported() {
    clear_state();
    for code in [
      "SchurDecomposition[{{1., 2., 3.}, {4., 5., 6.}}]",
      "SchurDecomposition[5]",
    ] {
      let result = interpret_with_stdout(code).unwrap();
      assert!(
        result
          .warnings
          .iter()
          .any(|m| m.starts_with("SchurDecomposition::matsq")),
        "expected a matsq message for {code}, got {:?}",
        result.warnings
      );
    }
  }
}

mod normalize {
  use super::*;

  /// The exact integer path built `x/Sqrt[sum]` literally instead of
  /// evaluating it, so the components kept an unreduced radical:
  /// `Normalize[{3, 3}]` came out as `{3/Sqrt[18], 3/Sqrt[18]}` where
  /// wolframscript gives `{1/Sqrt[2], 1/Sqrt[2]}`. The canonicalization
  /// itself was already right — `3/Sqrt[18]` on its own evaluated to
  /// `1/Sqrt[2]`. Found by the differential fuzzer on `Normalize[{3, -5, 6}]`.
  #[test]
  fn integer_vector_components_are_reduced() {
    assert_eq!(
      interpret("Normalize[{3, 3}]").unwrap(),
      "{1/Sqrt[2], 1/Sqrt[2]}"
    );
    assert_eq!(
      interpret("Normalize[{3, -5, 6}]").unwrap(),
      "{3/Sqrt[70], -Sqrt[5/14], 3*Sqrt[2/35]}"
    );
    assert_eq!(
      interpret("Normalize[{1, 2, 3}]").unwrap(),
      "{1/Sqrt[14], Sqrt[2/7], 3/Sqrt[14]}"
    );
  }

  /// A perfect-square norm still collapses to plain rationals, which the
  /// removed hand-rolled `root * root == sum_sq` branch used to cover.
  #[test]
  fn perfect_square_norm_gives_rationals() {
    assert_eq!(interpret("Normalize[{3, 4}]").unwrap(), "{3/5, 4/5}");
    assert_eq!(interpret("Normalize[{-3, -4}]").unwrap(), "{-3/5, -4/5}");
    assert_eq!(interpret("Normalize[{5}]").unwrap(), "{1}");
    assert_eq!(interpret("Normalize[{2, 0, 0}]").unwrap(), "{1, 0, 0}");
    assert_eq!(interpret("Normalize[{0, 0, 7}]").unwrap(), "{0, 0, 1}");
  }

  #[test]
  fn zero_vector_is_returned_unchanged() {
    assert_eq!(interpret("Normalize[{0, 0}]").unwrap(), "{0, 0}");
  }

  /// The float and symbolic paths are untouched by the exact-path fix.
  #[test]
  fn float_and_symbolic_paths() {
    assert_eq!(
      interpret("Normalize[{3., 4.}]").unwrap(),
      "{0.6000000000000001, 0.8}"
    );
    assert_eq!(
      interpret("Normalize[{1, I}]").unwrap(),
      "{1/Sqrt[2], I/Sqrt[2]}"
    );
    assert_eq!(
      interpret("Normalize[{a, b}]").unwrap(),
      "{a/Sqrt[Abs[a]^2 + Abs[b]^2], b/Sqrt[Abs[a]^2 + Abs[b]^2]}"
    );
  }
}

mod sparse_array_negative_positions {
  use super::*;

  #[test]
  fn negative_coordinates_count_from_the_end() {
    assert_eq!(
      interpret("Normal[SparseArray[{{-1, 1} -> s, {1, 1} -> 2}, {3, 3}]]")
        .unwrap(),
      "{{2, 0, 0}, {0, 0, 0}, {s, 0, 0}}"
    );
    assert_eq!(
      interpret("Normal[SparseArray[{-1 -> a, -3 -> b}, 3]]").unwrap(),
      "{b, 0, a}"
    );
  }

  #[test]
  fn negative_coordinates_mixed_with_pattern_rules() {
    assert_eq!(
      interpret(
        "Normal[SparseArray[{{i_, i_} -> -s, {i_, j_} /; j - i == 1 -> s, \
         {-1, 1} -> s}, {3, 3}]]"
      )
      .unwrap(),
      "{{-s, s, 0}, {0, -s, s}, {s, 0, -s}}"
    );
  }

  /// A band whose condition also excludes some positions (`Mod[j, n] != 0`)
  /// and reads a symbol's value is filled at exactly the positions the
  /// whole condition holds, without trying every position of the array.
  #[test]
  fn pattern_rules_with_a_gapped_band_condition() {
    clear_state();
    assert_eq!(
      interpret(
        "n = 3; Normal[SparseArray[{{i_, i_} -> -4, \
         {i_, j_} /; (i - j == 1 && Mod[j, n] != 0) -> 1, \
         {i_, j_} /; (Mod[i, n] != 0 && i - j == -1) -> 2, \
         {i_, j_} /; i - j == n -> 3}, {6, 6}]]"
      )
      .unwrap(),
      "{{-4, 2, 0, 0, 0, 0}, {1, -4, 2, 0, 0, 0}, {0, 1, -4, 0, 0, 0}, \
       {3, 0, 0, -4, 2, 0}, {0, 3, 0, 1, -4, 2}, {0, 0, 3, 0, 1, -4}}"
    );
    let start = std::time::Instant::now();
    assert_eq!(
      interpret(
        "n = 40; a = SparseArray[{{i_, i_} -> -4., \
         {i_, j_} /; (i - j == 1 && Mod[j, n] != 0) -> 1., \
         {i_, j_} /; i - j == n -> 1.}, {n n, n n}]; \
         {Length[a[\"NonzeroValues\"]], Total[a, 2]}"
      )
      .unwrap(),
      "{4720, -3280.}"
    );
    assert!(start.elapsed() < std::time::Duration::from_secs(10));
  }
}

mod matrix_exp_sparse {
  use super::*;

  #[test]
  fn sparse_matrix_acting_on_vector() {
    assert_eq!(
      interpret("MatrixExp[0 SparseArray[{{1, 1} -> 2}, {2, 2}], {1, 2}]")
        .unwrap(),
      "{1, 2}"
    );
    assert_eq!(
      interpret(
        "MatrixExp[SparseArray[{{1, 1} -> 0, {2, 2} -> 0}, {2, 2}], {3, 4}]"
      )
      .unwrap(),
      "{3, 4}"
    );
  }
}

mod matrix_exp_numeric {
  use super::*;

  #[test]
  fn real_matrix_acting_on_vector() {
    // Compare against the exact closed form of the cyclic generator.
    assert_eq!(
      interpret(
        "v = MatrixExp[{{-0.2, 0.2, 0}, {0, -0.2, 0.2}, {0.2, 0, -0.2}}, \
         {1, 3, 5}]; Max[Abs[v - {1.3931086630724865, 3.2948478726991794, \
         4.312043464228334}]] < 10^-9"
      )
      .unwrap(),
      "True"
    );
  }

  #[test]
  fn real_matrix_exponential() {
    assert_eq!(
      interpret(
        "m = MatrixExp[{{1., 0, 0}, {0, 2., 1}, {0, 0, 3}}]; \
         Max[Abs[Flatten[m - N[{{E, 0, 0}, {0, E^2, E^3 - E^2}, \
         {0, 0, E^3}}]]]] < 10^-9"
      )
      .unwrap(),
      "True"
    );
  }
}

mod dollar_pattern_names {
  use super::*;

  #[test]
  fn named_blank_with_dollar_in_name() {
    assert_eq!(interpret("{1, 2} /. {a$_, b$_} -> a$ + b$").unwrap(), "3");
    assert_eq!(interpret("MatchQ[{1, 1}, {i$_, i$_}]").unwrap(), "True");
    assert_eq!(
      interpret("Normal[SparseArray[{{i$_, i$_} -> 1}, {2, 2}]]").unwrap(),
      "{{1, 0}, {0, 1}}"
    );
  }
}

mod array_domains {
  use super::*;

  #[test]
  fn element_of_vector_and_matrix_domains() {
    // Shape first, then every entry in the domain; Vectors[n] means
    // Complexes and Matrices carries its (empty) symmetry list.
    assert_eq!(
      interpret(
        "{Element[{0, 0, 0}, Vectors[3, Reals]], Element[{1, I}, Vectors[2, Reals]], \
          Element[{1, 2}, Vectors[3, Reals]], Element[{a, 1}, Vectors[2, Reals]], \
          Element[{{1, 2}, {3, 4}}, Matrices[{2, 2}, Reals]], \
          Element[{{1}, {2, 3}}, Matrices[{2, 2}]], Element[x, Vectors[3]], \
          Element[Sqrt[6], PositiveReals], Element[Pi - 4, NegativeReals]}"
      )
      .unwrap(),
      "{True, False, False, Element[a, Reals], True, False, \
       Element[x, Vectors[3, Complexes]], True, True}"
    );
  }

  #[test]
  fn vectors_and_matrices_domains_stay_inert_without_warning() {
    use woxi::interpret_with_stdout;
    assert_eq!(interpret("Vectors[3, Reals]").unwrap(), "Vectors[3, Reals]");
    let r = interpret_with_stdout("Matrices[{2, 3}, Integers]").unwrap();
    assert_eq!(r.result, "Matrices[{2, 3}, Integers, {}]");
    assert!(
      !r.warnings.iter().any(|w| w.contains("not yet implemented")),
      "{:?}",
      r.warnings
    );
  }
}

mod sparse_array_part_set_and_inverse {
  use super::*;

  // One element or one row is read from its row of the compressed storage:
  // reading every element of a 300×300 array one at a time scanned all the
  // stored entries for each.
  #[test]
  fn element_by_element_reads() {
    assert_eq!(
      interpret(
        "s = SparseArray[Table[{i, Mod[7 i, 300] + 1} -> i, {i, 300}], {300, 300}]; \
         Total[Table[s[[i, j]], {i, 300}, {j, 300}], 2]"
      )
      .unwrap(),
      "45150"
    );
  }

  // Parts are taken from the stored entries: a row of a 5000×5000 array
  // used to build all 25 million elements first.
  #[test]
  fn part_extraction_on_stored_entries() {
    assert_eq!(
      interpret(
        "s = SparseArray[{{1, 1} -> 1, {2, 3} -> 5, {4, 2} -> 7, {3, 3} -> x}, {4, 3}]; \
         {s[[2, 3]], s[[1, 2]], s[[-1, -2]], Normal /@ {s[[2]], s[[All, 3]], \
         s[[{4, 2, 2}]], s[[{1, 4}, {2, 1}]], s[[;; , 2 ;; 3]], s[[1 ;; -1 ;; 2]]}}"
      )
      .unwrap(),
      "{5, 0, 7, {{0, 0, 5}, {0, 5, x, 0}, {{0, 7, 0}, {0, 0, 5}, {0, 0, 5}}, \
       {{0, 1}, {7, 0}}, {{0, 0}, {0, 5}, {0, x}, {7, 0}}, {{1, 0, 0}, {0, 0, x}}}}"
    );
    assert_eq!(
      interpret(
        "t = SparseArray[{{1, 1} -> 1., {2, 2} -> 2.}, {3, 3}, 9.]; \
         {t[[1, 2]], InputForm[t[[2]]]}"
      )
      .unwrap(),
      "{9., InputForm[SparseArray[Automatic, {3}, 9., {1, {{0, 1}, {{2}}}, {2.}}]]}"
    );
    assert_eq!(
      interpret(
        "s = SparseArray[{{1, 1} -> 1., {5000, 5000} -> 2., {2, 3} -> 5.}, {5000, 5000}]; \
         {s[[2, 3]], Normal[s[[1, 1 ;; 3]]], Length[s[[All, 3]]]}"
      )
      .unwrap(),
      "{5., {1., 0, 0}, 5000}"
    );
  }

  #[test]
  fn part_assignment_keeps_sparse_array() {
    assert_eq!(
      interpret(
        "m = SparseArray[{Band[{1, 1}] -> 1}, {3, 3}]; m[[3, 1]] = 5; \
         {Head[m], Normal[m]}"
      )
      .unwrap(),
      "{SparseArray, {{1, 0, 0}, {0, 1, 0}, {5, 0, 1}}}"
    );
  }

  #[test]
  fn part_assignment_to_background_value_removes_entry() {
    assert_eq!(
      interpret(
        "m = SparseArray[{{1, 1} -> 2, {2, 2} -> 3}, {2, 2}]; m[[1, 1]] = 0; \
         Normal[m]"
      )
      .unwrap(),
      "{{0, 0}, {0, 3}}"
    );
  }

  #[test]
  fn inverse_of_sparse_array() {
    assert_eq!(
      interpret(
        "m = SparseArray[{Band[{1, 1}] -> 1, Band[{1, 2}] -> 1}, {3, 3}]; \
         m[[3, 1]] = 1; {Head[Inverse[m]], Normal[Inverse[m]]}"
      )
      .unwrap(),
      "{List, {{1/2, -1/2, 1/2}, {1/2, 1/2, -1/2}, {-1/2, 1/2, 1/2}}}"
    );
  }

  // A positive power, and the exponential of a machine matrix, stay sparse;
  // a negative power and an exact exponential do not.
  #[test]
  fn sparse_matrix_function_heads() {
    assert_eq!(
      interpret(
        "s = SparseArray[{{1, 1}, {0, 1}}]; {Head[MatrixPower[s, 3]], \
         Head[MatrixPower[s, -1]], Head[MatrixExp[s]], Head[MatrixExp[N[s]]]}"
      )
      .unwrap(),
      "{SparseArray, List, List, SparseArray}"
    );
  }
}

mod hessenberg_decomposition {
  use super::*;

  // Values from wolframscript (LAPACK sign convention).
  #[test]
  fn three_by_three() {
    assert_eq!(
      interpret(
        "{p, h} = HessenbergDecomposition[{{1., 2, 3}, {4, 5, 6}, {7, 8, 10.}}]; \
         Chop[{p - {{1, 0, 0}, {0, -0.49613893835683376, -0.8682431421244592}, \
         {0, -0.8682431421244592, 0.4961389383568338}}, \
         h - {{1, -3.597007303087045, -0.24806946917841688}, \
         {-8.06225774829855, 14.8, 2.4}, {0, 0.4, 0.2}}}, 10^-12]"
      )
      .unwrap(),
      "{{{0, 0, 0}, {0, 0, 0}, {0, 0, 0}}, {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}}}"
    );
  }

  #[test]
  fn reconstructs_matrix() {
    assert_eq!(
      interpret(
        "m = {{2., 3, 5, 7}, {11, 13, 17, 19}, {23, 29, 31, 37}, {41, 43, 47, 53}}; \
         {p, h} = HessenbergDecomposition[m]; \
         {Chop[p . h . Transpose[p] - m, 10^-10] == ConstantArray[0, {4, 4}], \
          Chop[h[[4, 1]]], Chop[h[[4, 2]]], Chop[h[[3, 1]]]}"
      )
      .unwrap(),
      "{True, 0, 0, 0}"
    );
  }

  #[test]
  fn exact_matrix_stays_unevaluated() {
    assert_eq!(
      interpret("HessenbergDecomposition[{{1, 2}, {3, 4}}]").unwrap(),
      "HessenbergDecomposition[{{1, 2}, {3, 4}}]"
    );
  }
}

mod dot_of_higher_rank_tensors {
  use super::*;

  // Dot contracts the last index of the first operand with the first of
  // the second (values from wolframscript).
  #[test]
  fn rank_three_times_matrix() {
    assert_eq!(
      interpret(
        "{{{0, 0, 0}, {1, 0, 0}}, {{0, 0, 1}, {1, 0, 1}}} . \
         {{2., 0, 0}, {0, 3., 0}, {0, 0, 4.}}"
      )
      .unwrap(),
      "{{{0., 0., 0.}, {2., 0., 0.}}, {{0., 0., 4.}, {2., 0., 4.}}}"
    );
    assert_eq!(
      interpret("(Array[a, {2, 2, 2}] . Array[b, {2, 2}])[[1, 1, 1]]").unwrap(),
      "a[1, 1, 1]*b[1, 1] + a[1, 1, 2]*b[2, 1]"
    );
  }

  #[test]
  fn mismatched_contraction_is_dotsh() {
    assert_eq!(
      interpret("Quiet[Dimensions[Array[a, {2, 2, 2}] . {1, 2, 3}]]").unwrap(),
      "{2}"
    );
  }
}

mod machine_matrix_inverse_and_det {
  use super::*;

  #[test]
  fn a_machine_real_matrix_is_factored_numerically() {
    // LU with partial pivoting: a 40x40 machine matrix inverts quickly
    // (cofactor expansion never finished).
    assert_eq!(
      interpret(
        "m = Table[N[1/(i + j - 1)] + If[i == j, 1., 0.], {i, 40}, {j, 40}]; \
         Max[Abs[Flatten[Inverse[m] . m - IdentityMatrix[40]]]] < 10.^-10"
      )
      .unwrap(),
      "True"
    );
    assert_eq!(
      interpret(
        "Chop[Det[{{1.5, 2., 0.3}, {0.1, 4., 2.}, {3., 1., 1.}}] - 11.23]"
      )
      .unwrap(),
      "0"
    );
  }

  #[test]
  fn an_exactly_singular_machine_matrix() {
    let r = interpret_with_stdout("Inverse[{{1., 2.}, {2., 4.}}]").unwrap();
    assert_eq!(r.result, "Inverse[{{1., 2.}, {2., 4.}}]");
    assert_eq!(
      r.warnings,
      vec!["Inverse::sing: Matrix {{1., 2.}, {2., 4.}} is singular."]
    );
    assert_eq!(interpret("Det[{{1., 2.}, {2., 4.}}]").unwrap(), "0.");
  }
}

mod machine_dot_fold_order {
  use super::*;

  #[test]
  fn dot_folds_left_while_total_folds_as_a_tree() {
    assert_eq!(
      interpret(
        "{Table[0.1, 10] . Table[1., 10], Table[0.1, 7] . Table[1., 7], \
         Total[Table[0.1, 10]], {Table[0.1, 10]} . Table[1., 10]}"
      )
      .unwrap(),
      "{0.9999999999999999, 0.7, 1., {0.9999999999999999}}"
    );
  }

  #[test]
  fn machine_matrices() {
    assert_eq!(
      interpret(
        "m = {{1.5, 2.}, {0.1, 4.}}; v = {0.3, 0.7}; {m . m, m . v, v . m, v . v}"
      )
      .unwrap(),
      "{{{2.45, 11.}, {0.55, 16.2}}, {1.8499999999999999, 2.8299999999999996}, \
       {0.5199999999999999, 3.4}, 0.58}"
    );
    assert_eq!(
      interpret(
        "Dimensions[RandomReal[1, {60, 40}] . RandomReal[1, {40, 30}]]"
      )
      .unwrap(),
      "{60, 30}"
    );
  }
}

mod generalized_eigenvalues {
  use super::*;

  #[test]
  fn a_matrix_pencil() {
    assert_eq!(
      interpret("Eigenvalues[{{{2, 1}, {1, 3}}, {{1, 0}, {0, 2}}}]").unwrap(),
      "{5/2, 1}"
    );
    assert_eq!(
      interpret("Eigenvalues[{{{2, 1}, {1, 3}}, {{1, 0}, {0, 2}}}, 1]")
        .unwrap(),
      "{5/2}"
    );
    assert_eq!(
      interpret("Chop[Eigenvalues[{{{2., 1.}, {1., 3.}}, {{1., 0.}, {0., 2.}}}] - {2.5, 1.}]")
        .unwrap(),
      "{0, 0}"
    );
  }
}

mod machine_svd_any_shape {
  use super::*;

  #[test]
  fn reconstructs_and_is_orthogonal() {
    assert_eq!(
      interpret(
        "a = {{1., 2., 3.}, {4., 5., 6.}}; {u, s, v} = SingularValueDecomposition[a]; \
         {Dimensions /@ {u, s, v}, Chop[u . s . Transpose[v] - a], \
          Chop[Transpose[u] . u - IdentityMatrix[2]], Chop[Transpose[v] . v - IdentityMatrix[3]]}"
      )
      .unwrap(),
      "{{{2, 2}, {2, 3}, {3, 3}}, {{0, 0, 0}, {0, 0, 0}}, {{0, 0}, {0, 0}}, \
       {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}}}"
    );
    assert_eq!(
      interpret(
        "a = {{1., 2.}, {3., 4.}, {5., 6.}, {7., 8.5}}; s = SingularValueDecomposition[a][[2]]; \
         Chop[Diagonal[s] - {14.558962665927886, 0.5353560423848525}, 10^-10]"
      )
      .unwrap(),
      "{0, 0}"
    );
  }
}

// Machine matrices with complex entries (3x3 and up) were left unevaluated
// (GershgorinCircleTheorem).
mod complex_machine_eigenvalues {
  use super::*;

  #[test]
  fn values_by_decreasing_magnitude() {
    assert_eq!(
      interpret(
        "m = {{1. + 2. I, 2., 0.5 I}, {3., 4. - I, 1.}, {0., 1. I, 2.}}; \
         ev = Eigenvalues[m]; \
         {Length[ev], Abs[Total[ev] - Tr[m]] < 10^-12, \
          Max[Abs[Det[m - # IdentityMatrix[3]] & /@ ev]] < 10^-10, \
          OrderedQ[Reverse[Abs[ev]]]}"
      )
      .unwrap(),
      "{3, True, True, True}"
    );
  }

  #[test]
  fn hermitian_values_are_real() {
    assert_eq!(
      interpret(
        "Head /@ Eigenvalues[{{2., 1. - I, 0.}, {1. + I, 3., 0.5 I}, \
         {0., -0.5 I, 1.}}]"
      )
      .unwrap(),
      "{Real, Real, Real}"
    );
  }

  // RandomComplex read a bound like -1 - I as invalid.
  #[test]
  fn random_complex_negative_corner() {
    assert_eq!(
      interpret(
        "SeedRandom[1]; z = RandomComplex[{-1 - I, 1 + I}, 50]; \
         {Head[z[[1]]], And @@ (-1 <= Re[#] <= 1 && -1 <= Im[#] <= 1 & /@ z)}"
      )
      .unwrap(),
      "{Complex, True}"
    );
  }
}

mod fitted_model_diagnostics {
  use super::*;

  // Diagnostics derived from the design matrix and the residuals.
  #[test]
  fn variance_leverages_and_cook_distances() {
    assert_eq!(
      interpret(
        "lm = LinearModelFit[{1, 2, 4, 3}, x, x]; \
         Round[10^6 {lm[\"EstimatedVariance\"], lm[\"HatDiagonal\"], lm[\"CookDistances\"]}]"
      )
      .unwrap(),
      "{900000, {700000, 300000, 300000, 700000}, {388889, 3401, 411565, 2117284}}"
    );
  }

  // A property the model does not have is FittedModel::elmntav, not an
  // abort.
  #[test]
  fn unknown_property_is_elmntav() {
    clear_state();
    let r = woxi::interpret_with_stdout(
      "lm = LinearModelFit[{1, 2, 4, 3}, x, x]; Head[lm[\"Foo\"]] === lm",
    )
    .unwrap();
    assert_eq!(r.result, "True");
    assert!(
      r.warnings.iter().any(|w| w.contains(
        "FittedModel::elmntav: \"Foo\" is not an available property."
      )),
      "{:?}",
      r.warnings
    );
  }

  /// Regression: the matrix predicates answered `False` for every
  /// `SparseArray` instead of testing its matrix.
  #[test]
  fn matrix_predicates_accept_sparse_arrays() {
    let sparse =
      "SparseArray[{{1, 1} -> 2., {1, 2} -> 1., {2, 1} -> 1., {2, 2} -> 2.}]";
    for (predicate, expected) in [
      ("SymmetricMatrixQ", "True"),
      ("HermitianMatrixQ", "True"),
      ("PositiveDefiniteMatrixQ", "True"),
      ("PositiveSemidefiniteMatrixQ", "True"),
      ("NormalMatrixQ", "True"),
      ("SquareMatrixQ", "True"),
      ("AntisymmetricMatrixQ", "False"),
      ("DiagonalMatrixQ", "False"),
      ("UpperTriangularMatrixQ", "False"),
    ] {
      assert_eq!(
        interpret(&format!("{predicate}[{sparse}]")).unwrap(),
        expected,
        "{predicate}"
      );
    }
    assert_eq!(
      interpret("SquareMatrixQ[SparseArray[{{1, 1} -> 1}, {2, 3}]]").unwrap(),
      "False"
    );
  }
}

mod legacy_regress {
  use super::*;

  const DATA: &str = "{{1, 2, 3, 5.1}, {2, 1, 4, 6.3}, {3, 5, 1, 7.2}, \
{4, 3, 2, 9.9}, {5, 7, 6, 10.4}, {6, 2, 2, 13.3}}";

  #[test]
  fn parameter_table_estimates_match_linear_model_fit() {
    let code = format!(
      "Get[\"LinearRegression`\"]; \
r = LinearRegression`Regress[{DATA}, {{1, x, y, z}}, {{x, y, z}}]; \
Transpose[First[RegressionCommon`ParameterTable /. r]][[1]] == \
LinearModelFit[{DATA}, {{x, y, z}}, {{x, y, z}}][\"BestFitParameters\"]"
    );
    assert_eq!(interpret(&code).unwrap(), "True");
  }

  #[test]
  fn r_squared_matches_linear_model_fit() {
    let code = format!(
      "Get[\"LinearRegression`\"]; \
r = LinearRegression`Regress[{DATA}, {{1, x, y, z}}, {{x, y, z}}]; \
(RegressionCommon`RSquared /. r) == \
LinearModelFit[{DATA}, {{x, y, z}}, {{x, y, z}}][\"RSquared\"]"
    );
    assert_eq!(interpret(&code).unwrap(), "True");
  }

  #[test]
  fn basis_without_constant_has_no_intercept() {
    let code = "Get[\"LinearRegression`\"]; \
r = LinearRegression`Regress[{{1, 2}, {2, 4}, {3, 6.}}, {x}, {x}]; \
Length[First[RegressionCommon`ParameterTable /. r]]";
    assert_eq!(interpret(code).unwrap(), "1");
  }
}

// Eigenvalues of equal magnitude are ordered by real part, then by
// decreasing imaginary part; Gaussian-integer eigenvalues get the null
// spaces of m - λ I as eigenvectors.
mod complex_eigen_order {
  use super::*;

  #[test]
  fn eigenvalues_order_ties_by_real_then_imaginary_part() {
    assert_eq!(
      interpret("Eigenvalues[DiagonalMatrix[{-1, 1, I, -I}]]").unwrap(),
      "{-1, I, -I, 1}"
    );
    assert_eq!(
      interpret("Eigenvalues[DiagonalMatrix[{1 - I, 1 + I, -1 + I, -1 - I}]]")
        .unwrap(),
      "{-1 + I, -1 - I, 1 + I, 1 - I}"
    );
    assert_eq!(
      interpret("Eigenvalues[{{0,1,1,0},{1,0,0,1},{0,1,0,1},{1,0,1,0}}]")
        .unwrap(),
      "{2, -1 + I, -1 - I, 0}"
    );
  }

  #[test]
  fn eigenvectors_for_gaussian_integer_eigenvalues() {
    assert_eq!(
      interpret("Eigenvectors[{{0,1,1,0},{1,0,0,1},{0,1,0,1},{1,0,1,0}}]")
        .unwrap(),
      "{{1, 1, 1, 1}, {I, -I, -1, 1}, {-I, I, -1, 1}, {-1, -1, 1, 1}}"
    );
    assert_eq!(
      interpret("Eigensystem[{{0,-1,0},{1,0,0},{0,0,2}}]").unwrap(),
      "{{2, I, -I}, {{0, 0, 1}, {I, 1, 0}, {-I, 1, 0}}}"
    );
    assert_eq!(
      interpret(
        "N[Eigenvectors[{{0,1,1,0},{1,0,0,1},{0,1,0,1},{1,0,1,0}}, 2]]"
      )
      .unwrap(),
      "{{1., 1., 1., 1.}, {0. + 1.*I, 0. - 1.*I, -1., 1.}}"
    );
  }
}

mod coordinate_transform_data {
  use super::*;

  #[test]
  fn mapping_functions() {
    assert_eq!(
      interpret(
        "ToString[CoordinateTransformData[\"Polar\" -> \"Cartesian\", \"Mapping\"], \
         InputForm]"
      )
      .unwrap(),
      "{Cos[#1[[2]]]*#1[[1]], Sin[#1[[2]]]*#1[[1]]} & "
    );
    assert_eq!(
      interpret(
        "ToString[CoordinateTransformData[\"Cartesian\" -> \"Polar\", \"Mapping\"], \
         InputForm]"
      )
      .unwrap(),
      "{Sqrt[#1[[1]]^2 + #1[[2]]^2], ArcTan[#1[[1]], #1[[2]]]} & "
    );
    assert_eq!(
      interpret(
        "CoordinateTransformData[\"Polar\" -> \"Cartesian\", \"Mapping\"][{2, Pi/3}]"
      )
      .unwrap(),
      "{1, Sqrt[3]}"
    );
  }

  #[test]
  fn at_a_point() {
    assert_eq!(
      interpret(
        "{CoordinateTransformData[\"Polar\" -> \"Cartesian\", \"Mapping\", {r, t}], \
         CoordinateTransformData[\"Polar\" -> \"Cartesian\", \"MappingJacobian\", {r, t}], \
         CoordinateTransformData[\"Spherical\" -> \"Cartesian\", \
         \"MappingJacobianDeterminant\", {r, t, p}]}"
      )
      .unwrap(),
      "{{r*Cos[t], r*Sin[t]}, {{Cos[t], -(r*Sin[t])}, {Sin[t], r*Cos[t]}}, r^2*Sin[t]}"
    );
  }
}

mod complex_eigenvectors_of_real_machine_matrices {
  use super::*;

  #[test]
  fn unit_vectors_with_real_largest_component() {
    assert_eq!(
      interpret(
        "Round[Eigenvectors[{{0.5, -0.75}, {0.1, 0.5}}], 10.^-12] == \
         Round[{{0.9393364366277243, -0.34299717028501764 I}, \
         {0.9393364366277243, 0.34299717028501764 I}}, 10.^-12]"
      )
      .unwrap(),
      "True"
    );
    assert_eq!(
      interpret("Length /@ Eigensystem[{{0, -1.}, {1, 0}}]").unwrap(),
      "{2, 2}"
    );
  }
}

mod eigen_functions_of_a_single_matrix_list {
  use super::*;

  #[test]
  fn list_of_one_matrix_is_the_matrix() {
    assert_eq!(
      interpret(
        "{Eigenvalues[{{{1, 0}, {0, 2}}}], Eigenvectors[{{{1, 0}, {0, 2}}}], \
         Eigenvalues[{{{1, 0}, {0, 2}}}, 1], Eigensystem[{{{1, 0}, {0, 2}}}]}"
      )
      .unwrap(),
      "{{2, 1}, {{0, 1}, {1, 0}}, {2}, {{2, 1}, {{0, 1}, {1, 0}}}}"
    );
  }
}

mod n_of_sparse_array {
  use super::*;

  #[test]
  fn n_numericizes_only_the_background_and_values() {
    // N reached the dimensions and the index structure, so every Part
    // read 0. off the broken array.
    assert_eq!(
      interpret(
        "s = N[SparseArray[{{1, 1} -> 2, {2, 2} -> 1/3}, {2, 2}]]; \
         {InputForm[s], s[[2, 2]], Normal[s]}"
      )
      .unwrap(),
      "{InputForm[SparseArray[Automatic, {2, 2}, 0., {1, {{0, 1, 2}, {{1}, {2}}}, \
       {2., 0.3333333333333333}}]], 0.3333333333333333, {{2., 0.}, {0., 0.3333333333333333}}}"
    );
    assert_eq!(
      interpret(
        "InputForm[N[SparseArray[{{1, 1} -> 2, {2, 2} -> 1/3}, {2, 2}], 20]]"
      )
      .unwrap(),
      "InputForm[SparseArray[Automatic, {2, 2}, 0, {1, {{0, 1, 2}, {{1}, {2}}}, \
       {2.`20., 0.33333333333333333333333333333333333333`20.}}]]"
    );
  }
}

mod generalized_eigen_singular_b {
  use super::*;

  #[test]
  fn a_singular_b_gives_infinite_eigenvalues() {
    // Inverse[b] failed with Inverse::sing and the call stayed unevaluated.
    assert_eq!(
      interpret(
        "{First[Eigensystem[{{{1., 0}, {0, 2.}}, {{1., 0}, {0, 0}}}]], \
         Round[10^6 Eigenvalues[{{{2., 1}, {1, 3.}}, {{1., 0}, {0, 0}}}] /. \
         Infinity -> 0]}"
      )
      .unwrap(),
      "{{Infinity, 1.}, {0, 1666667}}"
    );
  }

  /// Regression: exact complex matrices of size ≥ 3 (permuted block
  /// diagonal, like Gell-Mann matrices) left `Eigenvalues`, `Eigenvectors`
  /// and `MatrixExp` unevaluated, and a symbolic scale factor was dropped
  /// from the unevaluated `Eigenvectors` result.
  #[test]
  fn exact_complex_permuted_block_eigensystem() {
    assert_eq!(
      interpret("Eigenvalues[{{0, 0, -I}, {0, 0, 0}, {I, 0, 0}}]").unwrap(),
      "{-1, 1, 0}"
    );
    assert_eq!(
      interpret("Eigenvectors[{{0, 0, -I}, {0, 0, 0}, {I, 0, 0}}]").unwrap(),
      "{{I, 0, 1}, {-I, 0, 1}, {0, 1, 0}}"
    );
    // Every eigenpair satisfies m.v == λ v.
    assert_eq!(
      interpret(
        "m = {{0, 0, 0}, {0, 0, -I}, {0, I, 0}}; \
         Table[m . Eigenvectors[m][[k]] - Eigenvalues[m][[k]] \
         Eigenvectors[m][[k]], {k, 3}] == ConstantArray[0, {3, 3}]"
      )
      .unwrap(),
      "True"
    );
    assert_eq!(
      interpret(
        "Simplify[MatrixExp[I t {{0, 0, 1}, {0, 0, 0}, {1, 0, 0}}] /. t -> 0]"
      )
      .unwrap(),
      "{{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}"
    );
    // A common factor of the entries does not change the eigenvectors.
    assert_eq!(
      interpret(
        "Eigenvectors[t {{a, b, c}, {d, e, f}, {g, h, k}}] === \
         Eigenvectors[{{a, b, c}, {d, e, f}, {g, h, k}}]"
      )
      .unwrap(),
      "True"
    );
  }
}

// Symbolic eigenvalues and eigenvectors in wolframscript's forms: the Root
// objects of an irreducible cubic, back-substituted 3×3 vectors, split 2×2
// characteristic polynomials and square content out of the discriminant.
mod symbolic_eigen_forms {
  use super::*;

  const CUBIC: &str = "c*e*g - b*f*g - c*d*h + a*f*h + b*d*k - a*e*k + \
    (-(b*d) + a*e - c*g - f*h + a*k + e*k)*#1 + (-a - e - k)*#1^2 + #1^3";

  fn root(k: u8) -> String {
    format!("Root[{CUBIC} & , {k}]")
  }

  #[test]
  fn general_3x3_eigenvalues_are_roots() {
    assert_eq!(
      interpret("Eigenvalues[{{a, b, c}, {d, e, f}, {g, h, k}}]").unwrap(),
      format!("{{{}, {}, {}}}", root(1), root(2), root(3))
    );
    assert_eq!(
      interpret("Eigenvalues[t {{a, b, c}, {d, e, f}, {g, h, k}}]").unwrap(),
      format!("{{t*{}, t*{}, t*{}}}", root(1), root(2), root(3))
    );
  }

  #[test]
  fn general_3x3_eigenvectors_back_substituted() {
    let l = root(1);
    assert_eq!(
      interpret("Eigenvectors[{{a, b, c}, {d, e, f}, {g, h, k}}][[1]]")
        .unwrap(),
      format!(
        "{{-((k - {l})/g) + (h*(-(f*g) + d*k - d*{l}))/(g*(-(e*g) + d*h + \
         g*{l})), -((-(f*g) + d*k - d*{l})/(-(e*g) + d*h + g*{l})), 1}}"
      )
    );
    let m = "Root[a*f*h + b*d*k - a*e*k + (-(b*d) + a*e - f*h + a*k + e*k)*#1 \
      + (-a - e - k)*#1^2 + #1^3 & , 1]";
    assert_eq!(
      interpret("Eigenvectors[{{a, b, 0}, {d, e, f}, {0, h, k}}][[1]]")
        .unwrap(),
      format!("{{-(f/d) + ((e - {m})*(k - {m}))/(d*h), -((k - {m})/h), 1}}")
    );
  }

  #[test]
  fn root_with_symbolic_coefficients() {
    assert_eq!(
      interpret("Root[#1^3 + b #1 + c &, 2]").unwrap(),
      "Root[c + b*#1 + #1^3 & , 2]"
    );
    assert_eq!(
      interpret("Root[(-a - e) #1^2 + #1^3 + (a e - b d) #1 + c &, 1]")
        .unwrap(),
      "Root[c + (-(b*d) + a*e)*#1 + (-a - e)*#1^2 + #1^3 & , 1]"
    );
    // Slots order after symbols in a sum.
    assert_eq!(interpret("b #1 + c").unwrap(), "c + b*#1");
    assert_eq!(interpret("(a + b) #1 + c").unwrap(), "c + (a + b)*#1");
  }

  #[test]
  fn symbolic_2x2_eigenvalues() {
    assert_eq!(
      interpret("Eigenvalues[{{a, b}, {b, a}}]").unwrap(),
      "{a - b, a + b}"
    );
    assert_eq!(
      interpret("Eigenvalues[{{a, 1}, {1, a}}]").unwrap(),
      "{-1 + a, 1 + a}"
    );
    assert_eq!(
      interpret("Eigenvalues[{{a, b}, {c, a}}]").unwrap(),
      "{a - Sqrt[b]*Sqrt[c], a + Sqrt[b]*Sqrt[c]}"
    );
    assert_eq!(
      interpret("Eigenvalues[{{a, b}, {c, -a}}]").unwrap(),
      "{-Sqrt[a^2 + b*c], Sqrt[a^2 + b*c]}"
    );
    assert_eq!(
      interpret("Eigenvalues[{{a, -b}, {b, a}}]").unwrap(),
      "{a - I*b, a + I*b}"
    );
    assert_eq!(
      interpret("Eigenvalues[{{Cos[t], -Sin[t]}, {Sin[t], Cos[t]}}]").unwrap(),
      "{Cos[t] - I*Sin[t], Cos[t] + I*Sin[t]}"
    );
  }

  #[test]
  fn symbolic_2x2_eigenvectors() {
    assert_eq!(
      interpret("Eigenvectors[{{a, b}, {c, d}}]").unwrap(),
      "{{-1/2*(-a + d + Sqrt[a^2 + 4*b*c - 2*a*d + d^2])/c, 1}, \
       {-1/2*(-a + d - Sqrt[a^2 + 4*b*c - 2*a*d + d^2])/c, 1}}"
    );
    assert_eq!(
      interpret(
        "Eigenvectors[t {{a, b}, {c, d}}] === Eigenvectors[{{a, b}, {c, d}}]"
      )
      .unwrap(),
      "True"
    );
    assert_eq!(
      interpret("Eigenvectors[{{a, b}, {b, a}}]").unwrap(),
      "{{-1, 1}, {1, 1}}"
    );
    assert_eq!(
      interpret("Eigenvectors[{{0, b}, {c, 0}}]").unwrap(),
      "{{-(Sqrt[b]/Sqrt[c]), 1}, {Sqrt[b]/Sqrt[c], 1}}"
    );
    assert_eq!(
      interpret("Eigenvectors[{{Cos[t], -Sin[t]}, {Sin[t], Cos[t]}}]").unwrap(),
      "{{-I, 1}, {I, 1}}"
    );
  }
}
#[test]
fn exact_complex_eigenvalues_extract_common_radical_content() {
  for (code, expected) in [
    (
      "Eigenvalues[{{4,3},{-4,0}}]",
      "{2*(1 + I*Sqrt[2]), 2*(1 - I*Sqrt[2])}",
    ),
    (
      "Eigenvalues[{{-4,3},{-4,0}}]",
      "{2*(-1 + I*Sqrt[2]), 2*(-1 - I*Sqrt[2])}",
    ),
    (
      "Eigenvalues[{{6,6},{-6,0}}]",
      "{3*(1 + I*Sqrt[3]), 3*(1 - I*Sqrt[3])}",
    ),
    (
      "Eigenvalues[{{3,6},{-3,0}}]",
      "{(3*(1 + I*Sqrt[7]))/2, (3*(1 - I*Sqrt[7]))/2}",
    ),
    ("Eigenvalues[{{4,4},{-2,0}}]", "{2 + 2*I, 2 - 2*I}"),
  ] {
    assert_eq!(interpret(code).unwrap(), expected, "{code}");
  }
}

// Fits of empty data (`Table[…, {t, 5, 3, 0.25}]` is `{}`) used to index an
// empty list and panic (found by the interpret fuzzer); Fit also takes a
// fourth property argument. All wolframscript-verified.
mod fit_empty_data_and_properties {
  use super::*;

  #[test]
  fn empty_data() {
    for (code, expected) in [
      ("FindFit[{}, a x + b, {a, b}, x]", "{a -> 0, b -> 0}"),
      (
        "FindFit[{}, a Exp[b x], {{a, 1.5}, {b, 2}}, x]",
        "{a -> 0, b -> 0}",
      ),
      ("Fit[{}, {1, x}, x]", "0"),
      ("Fit[{}, {1, x}, x, \"BestFitParameters\"]", "0"),
      (
        "NonlinearModelFit[{}, a x, {a}, x]",
        "NonlinearModelFit[{}, a*x, {a}, x]",
      ),
    ] {
      assert_eq!(interpret(code).unwrap(), expected, "{code}");
    }
  }

  #[test]
  fn properties() {
    for (code, expected) in [
      (
        "Round[Fit[{1, 2, 4}, {1, x}, x, \"BestFitParameters\"], 1/1000]",
        "{-667/1000, 3/2}",
      ),
      ("Fit[{1, 2, 4}, {1, x}, x, \"BasisFunctions\"]", "{1, x}"),
      (
        "Round[Fit[{{0, 1}, {1, 3}, {2, 2}}, {1, x}, x, \"FitResiduals\"], 1/1000]",
        "{1/2, -1, 1/2}",
      ),
      (
        "Round[Last[Fit[{1, 2, 4}, {1, x}, x, {\"BestFit\", \"BestFitParameters\"}]], 1/1000]",
        "{-667/1000, 3/2}",
      ),
      (
        "Head[First[Fit[{1, 2, 4}, {1, x}, x, {\"BestFit\", \"BestFitParameters\"}]]]",
        "Plus",
      ),
      (
        "Head[Fit[{{0, 1}, {1, 3}}, {1, x}, x, \"Function\"]]",
        "Function",
      ),
    ] {
      assert_eq!(interpret(code).unwrap(), expected, "{code}");
    }
    clear_state();
    let r =
      interpret_with_stdout("Fit[{1, 2, 4}, {1, x}, x, \"Foo\"]").unwrap();
    assert_eq!(r.result, "Missing[NotApplicable]");
    assert_eq!(
      r.warnings,
      vec!["Fit::noprop: Foo is not a valid property."]
    );
  }
}

/// An input entry that is a sum of rational terms cancelling to zero must
/// not be taken as a pivot: it made a rank-deficient matrix look regular.
mod disguised_zero_pivot {
  use super::*;

  #[test]
  fn row_reduce_skips_a_zero_in_disguise() {
    clear_state();
    assert_eq!(
      interpret(
        "RowReduce[{{1, a}, {0, (1 + a)/(1 - a)}, {0, a/(1 - a) + a/(a - 1)}}]"
      )
      .unwrap(),
      "{{1, 0}, {0, 1}, {0, 0}}"
    );
    assert_eq!(
      interpret("RowReduce[{{a/(1 - a) + a/(a - 1), 1}, {1, 2}}]").unwrap(),
      "{{1, 0}, {0, 1}}"
    );
  }

  #[test]
  fn null_space_and_rank_see_the_zero() {
    clear_state();
    assert_eq!(
      interpret("NullSpace[{{1, a}, {a/(1 - a) + a/(a - 1), 0}}]").unwrap(),
      "{{-a, 1}}"
    );
    assert_eq!(
      interpret("MatrixRank[{{1, a}, {a/(1 - a) + a/(a - 1), 0}}]").unwrap(),
      "1"
    );
  }

  #[test]
  fn linear_solve_skips_a_zero_in_disguise() {
    clear_state();
    assert_eq!(
      interpret("LinearSolve[{{a/(1 - a) + a/(a - 1), 2}, {1, 3}}, {2, 1}]")
        .unwrap(),
      "{-2, 1}"
    );
  }
}

mod levi_civita_tensor_arguments {
  use super::*;

  // wolframscript-verified argument checks.
  #[test]
  fn messages_and_threading() {
    let intp = |call: &str| {
      format!(
        "LeviCivitaTensor::intp: Positive integer expected at position 1 in {call}."
      )
    };
    for (code, messages) in [
      ("LeviCivitaTensor[-1]", vec![intp("LeviCivitaTensor[-1]")]),
      ("LeviCivitaTensor[2.5]", vec![intp("LeviCivitaTensor[2.5]")]),
      (
        "LeviCivitaTensor[1/2]",
        vec![format!(
          "{0}1\n{1}{2}\n{0}2",
          " ".repeat(84),
          "LeviCivitaTensor::intp: Positive integer expected at position 1 \
           in ",
          "LeviCivitaTensor[-]."
        )],
      ),
      ("LeviCivitaTensor[0, x]", vec![intp("LeviCivitaTensor[0, x]")]),
      (
        "LeviCivitaTensor[3, x]",
        vec![
          "LeviCivitaTensor::targ: Argument x at position 2should be a list, sparse array or symmetrized array."
            .to_string(),
        ],
      ),
      ("LeviCivitaTensor[x]", vec![]),
      ("LeviCivitaTensor[x, List]", vec![]),
    ] {
      let result = interpret_with_stdout(code).unwrap();
      assert_eq!(result.result, code, "{code}");
      assert_eq!(result.warnings, messages, "{code}");
    }
    let result =
      interpret_with_stdout("LeviCivitaTensor[{2, 0}, List]").unwrap();
    assert_eq!(
      result.result,
      "{{{0, 1}, {-1, 0}}, LeviCivitaTensor[0, List]}"
    );
    assert_eq!(result.warnings, vec![intp("LeviCivitaTensor[0, List]")]);
    assert_eq!(
      interpret("LeviCivitaTensor[2]; Attributes[LeviCivitaTensor]").unwrap(),
      "{Listable, Protected, ReadProtected}"
    );
  }
}

mod symbolic_argument_messages {
  use super::*;

  fn warnings(code: &str) -> (String, Vec<String>) {
    let r = interpret_with_stdout(code).unwrap();
    (r.result, r.warnings)
  }

  // wolframscript-verified: a symbolic matrix or size holds the call
  // silently; a number gets the message.
  #[test]
  fn symbolic_arguments_are_silent() {
    for code in [
      "Permanent[a1]",
      "Eigensystem[a1, a2]",
      "HilbertMatrix[a1]",
      "IdentityMatrix[a1, a2]",
      "IdentityMatrix[{a, 2}]",
      "MatrixExp[a1, a2]",
      "MatrixExp[{{1}}, a2]",
      "PrincipalComponents[a1]",
      "DrazinInverse[a1]",
      "HessenbergDecomposition[a1]",
    ] {
      let (result, w) = warnings(code);
      assert_eq!(result, code, "{code}");
      assert!(w.is_empty(), "{code}: {w:?}");
    }
    for (code, message) in [
      (
        "Permanent[5]",
        "Permanent::matsq: Argument 5 at position 1 is not a nonempty square matrix.",
      ),
      (
        "DrazinInverse[5]",
        "DrazinInverse::matsq: Argument 5 at position 1 is not a nonempty square matrix.",
      ),
      (
        "HilbertMatrix[1.5]",
        "HilbertMatrix::dims: Dimension specification 1.5 should be a positive machine integer or a pair of positive machine integers.",
      ),
    ] {
      assert_eq!(warnings(code).1, vec![message.to_string()], "{code}");
    }
  }

  #[test]
  fn triangularize_checks() {
    for (code, message) in [
      (
        "LowerTriangularize[x]",
        "LowerTriangularize::matrix: Argument x at position 1 is not a nonempty rectangular matrix.",
      ),
      (
        "UpperTriangularize[{1, 2}]",
        "UpperTriangularize::matrix: Argument {1, 2} at position 1 is not a nonempty rectangular matrix.",
      ),
      (
        "LowerTriangularize[{}]",
        "LowerTriangularize::matrix: Argument {} at position 1 is not a nonempty rectangular matrix.",
      ),
      (
        "LowerTriangularize[{{1}}, 1.5]",
        "LowerTriangularize::intm: Machine-sized integer expected at position 2 in LowerTriangularize[{{1}}, 1.5].",
      ),
    ] {
      let (result, w) = warnings(code);
      assert_eq!(result, code, "{code}");
      assert_eq!(w, vec![message.to_string()], "{code}");
    }
    assert_eq!(interpret("LowerTriangularize[{{}}]").unwrap(), "{{}}");
  }

  #[test]
  fn transpose_specs() {
    assert_eq!(
      interpret("Transpose[{{1, 2}, {3, 4}}, 1]").unwrap(),
      "{{1, 3}, {2, 4}}"
    );
    assert_eq!(
      interpret("Transpose[{{1, 2}, {3, 4}}, 2]").unwrap(),
      "{{1, 2}, {3, 4}}"
    );
    assert_eq!(
      interpret("Dimensions[Transpose[Array[f, {2, 3, 4}], 2]]").unwrap(),
      "{3, 4, 2}"
    );
    assert_eq!(
      interpret("Transpose[{{1, 2}}, 1 <-> 2]").unwrap(),
      "{{1}, {2}}"
    );
    assert_eq!(
      interpret(
        "t = Array[f, {2, 3, 4}]; Transpose[t, 1 <-> 3] == Transpose[t, {3, 2, 1}]"
      )
      .unwrap(),
      "True"
    );
    let (result, w) = warnings("Transpose[a1, x]");
    assert_eq!(result, "Transpose[a1, x]");
    assert_eq!(
      w,
      vec![
        "Transpose::permspec: Invalid permutation specification found at position 2 in Transpose[a1, x]."
      ]
    );
    assert_eq!(
      warnings("Transpose[{{1, 2}}, 1 <-> 5]").1,
      vec![
        "Transpose::tperm2: Permutation implied by 1 <-> 5 is longer than the dimensions {1, 2} of the expression."
      ]
    );
  }
}

mod euler_and_companion_messages {
  use super::*;

  fn check(code: &str, message: &str) {
    let r = interpret_with_stdout(code).unwrap();
    assert_eq!(r.result, code, "{code}");
    assert_eq!(r.warnings, vec![message.to_string()], "{code}");
  }

  // wolframscript-verified.
  #[test]
  fn euler_matrix() {
    check(
      "EulerMatrix[{a, b}]",
      "EulerMatrix::ang: {a, b} should be a list of three real-valued quantities.",
    );
    check(
      "EulerMatrix[{a, b, c}, a2]",
      "EulerMatrix::axes: a2 should be a list of three rotation axis indices.",
    );
    check(
      "EulerMatrix[{1, 2, I}]",
      "EulerMatrix::real: The angle measure I should be real-valued.",
    );
    check(
      "EulerMatrix[{1, 2, 3}, {1, 2, 4}]",
      "EulerMatrix::bdir: The axis index 4 should be 1, 2 or 3.",
    );
    assert_eq!(
      interpret("EulerMatrix[{1, 2, x}][[1, 1]]").unwrap(),
      "Cos[1]*Cos[2]*Cos[x] - Sin[1]*Sin[x]"
    );
  }

  #[test]
  fn companion_matrix() {
    check(
      "CompanionMatrix[a1, a2, a3]",
      "CompanionMatrix::clorpoly: Argument a1 is neither a non-empty list of coefficients nor an explicit polynomial in a given variable.",
    );
    check(
      "CompanionMatrix[Pi, x]",
      "CompanionMatrix::clorpoly: Argument Pi is neither a non-empty list of coefficients nor an explicit polynomial in a given variable.",
    );
    let r = interpret_with_stdout("CompanionMatrix[1 + x^2, 5]").unwrap();
    assert_eq!(r.warnings.len(), 1);
    assert!(r.warnings[0].contains("CompanionMatrix::clorpoly"));
    let r = interpret_with_stdout("CompanionMatrix[0, x]").unwrap();
    assert_eq!(r.result, "CompanionMatrix[0, x]");
    assert_eq!(r.warnings, Vec::<String>::new());
    assert_eq!(
      interpret("CompanionMatrix[x^2 + 3 x + 2, x, Left]").unwrap(),
      "{{-3, 1}, {-2, 0}}"
    );
  }
}

mod matrix_power_singular {
  use super::*;

  // A zeroth or negative power of a singular matrix is MatrixPower::sing,
  // left unevaluated, as in wolframscript.
  #[test]
  fn zeroth_and_negative_powers() {
    for (code, matrix) in [
      ("MatrixPower[{{0, 4}, {0, 2}}, 0]", "{{0, 4}, {0, 2}}"),
      ("MatrixPower[{{1, 2}, {2, 4}}, -1]", "{{1, 2}, {2, 4}}"),
      ("MatrixPower[{{1, 2}, {2, 4}}, -2]", "{{1, 2}, {2, 4}}"),
      ("MatrixPower[{{a, a}, {a, a}}, 0]", "{{a, a}, {a, a}}"),
      ("MatrixPower[{{0}}, 0]", "{{0}}"),
    ] {
      let r = interpret_with_stdout(code).unwrap();
      assert_eq!(r.result, code, "{code}");
      assert_eq!(
        r.warnings,
        vec![format!("MatrixPower::sing: Matrix {matrix} is singular.")],
        "{code}"
      );
    }
  }

  #[test]
  fn with_a_vector() {
    let r = interpret_with_stdout("MatrixPower[{{1, 2}, {2, 4}}, 0, {1, 1}]")
      .unwrap();
    assert_eq!(r.result, "MatrixPower[{{1, 2}, {2, 4}}, 0, {1, 1}]");
    assert_eq!(
      r.warnings,
      vec!["MatrixPower::sing: Matrix {{1, 2}, {2, 4}} is singular."]
    );
  }

  #[test]
  fn regular_matrices_still_power() {
    assert_eq!(
      interpret("MatrixPower[{{a, b}, {c, d}}, 0]").unwrap(),
      "{{1, 0}, {0, 1}}"
    );
    assert_eq!(
      interpret("MatrixPower[{{1, 2}, {3, 4}}, -2]").unwrap(),
      "{{11/2, -5/2}, {-15/4, 7/4}}"
    );
    assert_eq!(
      interpret("MatrixPower[{{1, 2}, {2, 4}}, 3]").unwrap(),
      "{{25, 50}, {50, 100}}"
    );
  }

  // The message shows a machine matrix converted to machine numbers.
  #[test]
  fn machine_matrix_in_the_message() {
    for (code, message) in [
      (
        "MatrixPower[{{0., 0}, {0, 0}}, 0]",
        "MatrixPower::sing: Matrix {{0., 0.}, {0., 0.}} is singular.",
      ),
      (
        "Inverse[{{1., 2}, {2, 4}}]",
        "Inverse::sing: Matrix {{1., 2.}, {2., 4.}} is singular.",
      ),
      (
        "Inverse[{{1/2, 1.}, {1, 2}}]",
        "Inverse::sing: Matrix {{0.5, 1.}, {1., 2.}} is singular.",
      ),
      (
        "Inverse[{{1., I}, {2 I, -2}}]",
        "Inverse::sing: Matrix {{1. + 0. I, 0. + 1. I}, {0. + 2. I, -2. + 0. I}} is singular.",
      ),
    ] {
      let r = interpret_with_stdout(code).unwrap();
      assert_eq!(r.warnings, vec![message.to_string()], "{code}");
    }
  }
}

/// Eigenvalues of an exact rational matrix with an irreducible
/// characteristic polynomial are Root objects of its primitive integer
/// polynomial (regression: they stayed unevaluated, and Norm gave
/// `Sqrt[Eigenvalues[…]]`).
mod rational_matrix_root_eigenvalues {
  use super::*;

  #[test]
  fn root_objects() {
    clear_state();
    assert_eq!(
      interpret("Eigenvalues[{{1/2, 1, 0}, {1, 0, 1}, {0, 1, 3}}]").unwrap(),
      "{Root[7 - #1 - 7*#1^2 + 2*#1^3 & , 3, 0], Root[7 - #1 - 7*#1^2 + 2*#1^3 & , 2, 0], Root[7 - #1 - 7*#1^2 + 2*#1^3 & , 1, 0]}"
    );
    assert_eq!(
      interpret("Norm[{{1/3, 0, 1/5}, {2/7, 0, 0}, {1/2, -1/3, 1/5}}]")
        .unwrap(),
      "Sqrt[Root[-144 + 13297*#1 - 251577*#1^2 + 396900*#1^3 & , 3, 0]]"
    );
    assert_eq!(
      interpret("Eigenvalues[{{1/2, 1, 0}, {1, 0, 1}, {0, 1, 2}}]").unwrap(),
      "{5/2, -1, 1}"
    );
  }
}
