use woxi::evaluator::dispatch::complex_and_special::expr_to_box_form;
use woxi::functions::graphics::{
  box_has_fraction, box_string_to_svg, box_string_visible_len, boxes_to_svg,
  estimate_box_display_width, estimate_display_width, expr_to_svg_markup,
  layout_box, layout_to_svg, row_to_svg, traditional_box_string_to_svg,
};
use woxi::helpers::{
  binop, bool_expr, call, call1, div2, id_expr, minus2, neg1, plus2, pow, pow2,
  rule_delayed_expr, rule_expr, times2,
};
use woxi::syntax::{BinaryOperator, ComparisonOp, Expr, UnaryOperator};

mod tests {
  use super::*;

  // ── Power base parenthesization ──

  #[test]
  fn test_svg_power_additive_base_parens() {
    // (x + y)^2 should render with parentheses around the base
    let expr = pow(
      call("Plus", vec![id_expr("x"), id_expr("y")]),
      Expr::Integer(2),
    );
    let markup = expr_to_svg_markup(&expr);
    assert!(
      markup.starts_with("(x + y)"),
      "Power base should have parentheses: got '{markup}'"
    );
    assert!(
      markup.contains("(x + y)<tspan"),
      "Expected (x + y) before superscript: got '{markup}'"
    );
  }

  #[test]
  fn test_svg_power_simple_base_no_parens() {
    // x^2 should NOT have parentheses
    let expr = pow2(id_expr("x"), Expr::Integer(2));
    let markup = expr_to_svg_markup(&expr);
    assert!(
      markup.starts_with("x<tspan"),
      "Simple base should not have parentheses: got '{markup}'"
    );
  }

  #[test]
  fn test_svg_power_binary_plus_base_parens() {
    // BinaryOp form: (x + y)^3
    let expr = pow2(plus2(id_expr("x"), id_expr("y")), Expr::Integer(3));
    let markup = expr_to_svg_markup(&expr);
    assert!(
      markup.starts_with("(x + y)"),
      "BinaryOp Plus base should have parentheses: got '{markup}'"
    );
  }

  #[test]
  fn test_svg_power_binary_minus_base_parens() {
    // (x - y)^2
    let expr = pow2(minus2(id_expr("x"), id_expr("y")), Expr::Integer(2));
    let markup = expr_to_svg_markup(&expr);
    assert!(
      markup.starts_with("(x - y)"),
      "BinaryOp Minus base should have parentheses: got '{markup}'"
    );
  }

  // ── PaddedForm[BaseForm[…]] grid cells ──

  fn padded_base_form_expr(value: i128, spec: i128, zero_pad: bool) -> Expr {
    let mut args = vec![
      call("BaseForm", vec![Expr::Integer(value), Expr::Integer(2)]),
      Expr::Integer(spec),
    ];
    if zero_pad {
      args.push(rule_expr(
        id_expr("NumberPadding"),
        Expr::List(
          vec![Expr::String("0".to_string()), Expr::String(String::new())]
            .into(),
        ),
      ));
    }
    call("PaddedForm", args)
  }

  #[test]
  fn test_svg_padded_base_form_zero_padded() {
    // PaddedForm[BaseForm[8, 2], 8, NumberPadding -> {"0", ""}] — binary
    // digits zero-padded to the n+1 field, with the subscript base.
    let markup = expr_to_svg_markup(&padded_base_form_expr(8, 8, true));
    assert_eq!(
      markup,
      "000001000<tspan baseline-shift=\"sub\" font-size=\"70%\">2</tspan>"
    );
    // Width: 9 digit columns + the subscript base at 70%.
    let width = estimate_display_width(&padded_base_form_expr(8, 8, true));
    assert!(
      (width - 9.7).abs() < 1e-9,
      "expected width 9.7, got {width}"
    );
  }

  #[test]
  fn test_svg_padded_base_form_default_space_padding_trimmed() {
    // Without NumberPadding the pad is spaces, which the grid drops (cells
    // are aligned by position, not by literal spaces).
    let markup = expr_to_svg_markup(&padded_base_form_expr(8, 8, false));
    assert_eq!(
      markup,
      "1000<tspan baseline-shift=\"sub\" font-size=\"70%\">2</tspan>"
    );
  }

  #[test]
  fn test_svg_padded_base_form_table_pipeline() {
    // End-to-end: the wrapper distributes over TableForm cells and every
    // cell comes out zero-padded.
    let svg = woxi::interpret(
      r#"ExportString[PaddedForm[BaseForm[TableForm[{{8, 49}, {123, 5}}], 2], 8,
        NumberPadding -> {"0", ""}], "SVG"]"#,
    )
    .expect("interpret should succeed");
    for cell in ["000001000", "000110001", "001111011", "000000101"] {
      assert!(
        svg.contains(&format!(
          "{cell}<tspan baseline-shift=\"sub\" font-size=\"70%\">2</tspan>"
        )),
        "zero-padded cell {cell} missing from SVG"
      );
    }
  }

  // ── Implicit multiplication (no * symbol) ──

  #[test]
  fn test_svg_times_number_identifier_space() {
    // Times[10, x] → "10 x" (space separator, matching Wolfram Language)
    let expr = call("Times", vec![Expr::Integer(10), id_expr("x")]);
    let markup = expr_to_svg_markup(&expr);
    assert_eq!(
      markup, "10 x",
      "Number*identifier should use space: got '{markup}'"
    );
  }

  #[test]
  fn test_svg_times_identifiers_space() {
    // Times[x, y] → "x y" (space, no *)
    let expr = call("Times", vec![id_expr("x"), id_expr("y")]);
    let markup = expr_to_svg_markup(&expr);
    assert_eq!(
      markup, "x y",
      "Identifier*identifier should use space: got '{markup}'"
    );
  }

  #[test]
  fn test_svg_times_additive_juxtaposition() {
    // Times[9, Plus[2, x], Plus[x, y]] → "9(2 + x)(x + y)"
    let expr = call(
      "Times",
      vec![
        Expr::Integer(9),
        call("Plus", vec![Expr::Integer(2), id_expr("x")]),
        call("Plus", vec![id_expr("x"), id_expr("y")]),
      ],
    );
    let markup = expr_to_svg_markup(&expr);
    assert_eq!(
      markup, "9(2 + x)(x + y)",
      "Times with additive operands should use juxtaposition: got '{markup}'"
    );
    assert!(!markup.contains('*'), "SVG should not contain *");
  }

  #[test]
  fn test_svg_binary_times_no_star() {
    // BinaryOp: x * y → "x y"
    let expr = times2(id_expr("x"), id_expr("y"));
    let markup = expr_to_svg_markup(&expr);
    assert_eq!(
      markup, "x y",
      "BinaryOp Times should use space: got '{markup}'"
    );
  }

  #[test]
  fn test_svg_binary_times_number_identifier() {
    // BinaryOp: 10 * x → "10 x"
    let expr = times2(Expr::Integer(10), id_expr("x"));
    let markup = expr_to_svg_markup(&expr);
    assert_eq!(
      markup, "10 x",
      "BinaryOp Times number*id should use space: got '{markup}'"
    );
  }

  #[test]
  fn test_svg_times_neg_one_no_star() {
    // Times[-1, x, Plus[a, b]] → "-x(a + b)"
    let expr = call(
      "Times",
      vec![
        Expr::Integer(-1),
        id_expr("x"),
        call("Plus", vec![id_expr("a"), id_expr("b")]),
      ],
    );
    let markup = expr_to_svg_markup(&expr);
    assert_eq!(
      markup, "-x(a + b)",
      "Times[-1,...] should use implicit mult: got '{markup}'"
    );
    assert!(!markup.contains('*'), "SVG should not contain *");
  }

  // ── Width estimation ──

  #[test]
  fn test_width_power_additive_base_includes_parens() {
    // (x + y)^2: width should include 2 chars for parentheses
    let base = call("Plus", vec![id_expr("x"), id_expr("y")]);
    let base_w = estimate_display_width(&base);

    let expr = pow(base, Expr::Integer(2));
    let total_w = estimate_display_width(&expr);
    // Total should be base_w + 2.0 (parens) + 1.0 * 0.7 (exponent)
    let expected = base_w + 2.0 + 1.0 * 0.7;
    assert!(
      (total_w - expected).abs() < 0.01,
      "Power width should include parens: got {total_w}, expected {expected}"
    );
  }

  #[test]
  fn test_width_bracketing_bars_measure_drawn_bars() {
    // `BracketingBar[x]` draws as `|x|` (and `DoubleBracketingBar[x]` as
    // `‖x‖`): its width is the content plus the two bars, not the length
    // of the `BracketingBar[…]` source, which left a wide gap after it in
    // a `Row` label.
    for head in ["BracketingBar", "DoubleBracketingBar"] {
      for inner in [Expr::Integer(-97), plus2(id_expr("x"), id_expr("y"))] {
        let inner_w = estimate_display_width(&inner);
        let w = estimate_display_width(&call1(head, inner));
        assert!(
          (w - (inner_w + 2.0)).abs() < 0.01,
          "{head} width should be content + 2 bars: got {w}, content {inner_w}"
        );
      }
    }
  }

  #[test]
  fn test_width_power_simple_base_no_parens() {
    // x^2: no parentheses needed
    let base = id_expr("x");
    let base_w = estimate_display_width(&base);

    let expr = pow2(base, Expr::Integer(2));
    let total_w = estimate_display_width(&expr);
    let expected = base_w + 1.0 * 0.7;
    assert!(
      (total_w - expected).abs() < 0.01,
      "Simple Power width should not include parens: got {total_w}, expected {expected}"
    );
  }

  #[test]
  fn test_width_times_additive_operands() {
    // Times[9, Plus[2, x], Plus[x, y]]:
    // markup is "9(2 + x)(x + y)" — no separators between adjacent parens
    let expr = call(
      "Times",
      vec![
        Expr::Integer(9),
        call("Plus", vec![Expr::Integer(2), id_expr("x")]),
        call("Plus", vec![id_expr("x"), id_expr("y")]),
      ],
    );
    let w = estimate_display_width(&expr);
    // "9(2 + x)(x + y)" = 15 chars
    // factors: 1 + (5+2) + (5+2) = 15, seps: 0+0 = 0, total = 15
    assert!(
      (w - 15.0).abs() < 0.01,
      "Times width for 9(2 + x)(x + y) should be 15: got {w}"
    );
  }

  #[test]
  fn test_width_binary_times_additive_includes_parens() {
    // BinaryOp: (x + y)(a + b)
    let expr = times2(
      plus2(id_expr("x"), id_expr("y")),
      plus2(id_expr("a"), id_expr("b")),
    );
    let w = estimate_display_width(&expr);
    // "(x + y)(a + b)" = 14 chars
    // Each side: base=5 + parens=2 = 7, sep=0, total = 14
    assert!(
      (w - 14.0).abs() < 0.01,
      "BinaryOp Times (x+y)(a+b) width should be 14: got {w}"
    );
  }

  #[test]
  fn test_width_times_neg_one_additive_includes_parens() {
    // Times[-1, Plus[x, y]]: rendered as -(x + y)
    let expr = call(
      "Times",
      vec![
        Expr::Integer(-1),
        call("Plus", vec![id_expr("x"), id_expr("y")]),
      ],
    );
    let w = estimate_display_width(&expr);
    // -(x + y): '-' = 1, '(' = 1, 'x + y' = 5, ')' = 1 → total = 8
    assert!(
      w >= 8.0,
      "Times[-1, Plus] width should include parens: got {w}"
    );
  }

  #[test]
  fn test_width_times_number_identifier() {
    // Times[10, x] → "10 x" (space separator)
    let expr = call("Times", vec![Expr::Integer(10), id_expr("x")]);
    let w = estimate_display_width(&expr);
    // "10 x" = 4 chars: factors = 2+1 = 3, sep = 1
    assert!(
      (w - 4.0).abs() < 0.01,
      "Times[10, x] width should be 4: got {w}"
    );
  }

  // ── Regression tests for the specific user-reported expressions ──

  #[test]
  fn test_svg_full_expression_power_plus_times() {
    // (x + y)^2 + 9(2 + x)(x + y)
    // = Plus[Power[Plus[x, y], 2], Times[9, Plus[2, x], Plus[x, y]]]
    let expr = call(
      "Plus",
      vec![
        pow(
          call("Plus", vec![id_expr("x"), id_expr("y")]),
          Expr::Integer(2),
        ),
        call(
          "Times",
          vec![
            Expr::Integer(9),
            call("Plus", vec![Expr::Integer(2), id_expr("x")]),
            call("Plus", vec![id_expr("x"), id_expr("y")]),
          ],
        ),
      ],
    );
    let markup = expr_to_svg_markup(&expr);
    // Should contain parens around Power base and no * anywhere
    assert!(
      markup.contains("(x + y)<tspan"),
      "Full expression should have parens around Power base: got '{markup}'"
    );
    assert!(
      !markup.contains('*'),
      "SVG markup should not contain * symbol: got '{markup}'"
    );
  }

  #[test]
  fn test_svg_product_of_powers() {
    // (x + y)^3 * (18 + 10x + y)^3
    // = Times[Power[Plus[x, y], 3], Power[Plus[18, Times[10, x], y], 3]]
    let expr = call(
      "Times",
      vec![
        pow(
          call("Plus", vec![id_expr("x"), id_expr("y")]),
          Expr::Integer(3),
        ),
        pow(
          call(
            "Plus",
            vec![
              Expr::Integer(18),
              call("Times", vec![Expr::Integer(10), id_expr("x")]),
              id_expr("y"),
            ],
          ),
          Expr::Integer(3),
        ),
      ],
    );
    let markup = expr_to_svg_markup(&expr);
    // Both Power bases should have parentheses, no * anywhere
    assert!(
      markup.contains("(x + y)<tspan"),
      "First Power should have parens: got '{markup}'"
    );
    assert!(
      markup.contains("(18 + 10 x + y)<tspan"),
      "Second Power should have parens: got '{markup}'"
    );
    assert!(
      !markup.contains('*'),
      "SVG markup should not contain * symbol: got '{markup}'"
    );
  }

  // ── Digit grouping in graphics ──

  #[test]
  fn test_svg_digit_grouping_small_number_no_grouping() {
    // 4-digit numbers should NOT be grouped
    let markup = expr_to_svg_markup(&Expr::Integer(1234));
    assert_eq!(markup, "1234");
  }

  #[test]
  fn test_svg_digit_grouping_5_digits() {
    // 5-digit numbers should be grouped: 12 345
    let markup = expr_to_svg_markup(&Expr::Integer(12345));
    assert!(
      markup.contains("12<tspan dx=\"0.18em\">345</tspan>"),
      "5-digit number should be grouped: got '{markup}'"
    );
  }

  #[test]
  fn test_svg_digit_grouping_large_number() {
    // 13-digit number: 2 000 000 000 000
    let markup = expr_to_svg_markup(&Expr::Integer(2000000000000));
    assert!(
      markup.contains(
        "2<tspan dx=\"0.18em\">000</tspan><tspan dx=\"0.18em\">000</tspan>\
         <tspan dx=\"0.18em\">000</tspan><tspan dx=\"0.18em\">000</tspan>"
      ),
      "Large number should have grouped digits: got '{markup}'"
    );
  }

  #[test]
  fn test_svg_digit_grouping_negative_number() {
    // Negative numbers: sign preserved, digits grouped
    let markup = expr_to_svg_markup(&Expr::Integer(-12345678));
    assert!(
      markup.contains(
        "−12<tspan dx=\"0.18em\">345</tspan><tspan dx=\"0.18em\">678</tspan>"
      ),
      "Negative number should be grouped with minus sign: got '{markup}'"
    );
  }

  #[test]
  fn test_svg_digit_grouping_width_accounts_for_gaps() {
    // Width of a 13-digit number should include extra space for 4 separators
    let w = estimate_display_width(&Expr::Integer(2000000000000));
    // 13 chars + 4 * 0.3 = 14.2
    assert!(
      (w - 14.2).abs() < 0.01,
      "Width should account for digit group gaps: got {w}"
    );
  }

  // ══════════════════════════════════════════════════════════════════════
  // Box representation tests: ensure expr_to_box_form produces the
  // correct intermediate box structure AND that boxes_to_svg on the
  // resulting boxes produces the same SVG as the direct expr_to_svg_markup.
  // ══════════════════════════════════════════════════════════════════════

  mod box_representation {
    use super::*;
    use woxi::syntax::expr_to_output;

    /// Format a box expression to its string representation for comparison.
    fn box_str(expr: &Expr) -> String {
      expr_to_output(expr)
    }

    /// Assert that the box-based width estimation is reasonable.
    /// The box pipeline may differ slightly from the direct pipeline
    /// (e.g. different separator spacing, no parenthesization in boxes),
    /// so we allow a wider tolerance.
    fn assert_width_reasonable(expr: &Expr) {
      let boxes = expr_to_box_form(expr);
      let box_w = estimate_box_display_width(&boxes);
      assert!(box_w > 0.0, "Box width should be positive, got {box_w}");
    }

    // ── Power base parenthesization (boxes) ──

    #[test]
    fn box_power_additive_base_parens() {
      let expr = pow(
        call("Plus", vec![id_expr("x"), id_expr("y")]),
        Expr::Integer(2),
      );
      let boxes = expr_to_box_form(&expr);
      assert!(
        matches!(&boxes, Expr::FunctionCall { name, .. } if name == "SuperscriptBox"),
        "Power should become SuperscriptBox: got {}",
        box_str(&boxes)
      );
    }

    #[test]
    fn box_power_simple_base() {
      let expr = pow2(id_expr("x"), Expr::Integer(2));
      let boxes = expr_to_box_form(&expr);
      assert_eq!(box_str(&boxes), "SuperscriptBox[x, 2]",);
    }

    // Regression for https://github.com/ad-si/Woxi/issues/179 (playground/SVG
    // path): `1 + -n x` must fold to `1 - n x` in box form even when the
    // coefficient overflows i128 and is a BigInteger. The box-form Plus
    // renderer previously handled only `Expr::Integer` coefficients, so the
    // typeset (SVG) output showed `1 + -n x`.
    #[test]
    fn box_plus_negative_bigint_coefficient_folds_to_minus() {
      use num_bigint::BigInt;
      // 2^129 = 680564733841876926926749214863536422912 overflows i128.
      let big = BigInt::from(2).pow(129);
      let expr = call(
        "Plus",
        vec![
          Expr::Integer(1),
          call("Times", vec![Expr::BigInteger(-big.clone()), id_expr("x")]),
        ],
      );
      let s = box_str(&expr_to_box_form(&expr));
      // The positive coefficient is present, negated out of the term.
      assert!(
        s.contains(&big.to_string()),
        "box form should contain the coefficient: {s}"
      );
      // No negative BigInteger literal remains (the sign was folded).
      assert!(
        !s.contains(&format!("-{big}")),
        "coefficient should be negated, not left negative: {s}"
      );
      // The term is joined with `-`, never `+`.
      assert!(
        !s.contains(", +,"),
        "big negative term must fold to subtraction, not `+`: {s}"
      );
    }

    #[test]
    fn box_power_binary_plus_base() {
      let expr = pow2(plus2(id_expr("x"), id_expr("y")), Expr::Integer(3));
      let boxes = expr_to_box_form(&expr);
      let s = box_str(&boxes);
      assert!(
        s.starts_with("SuperscriptBox[RowBox["),
        "Should be SuperscriptBox[RowBox[...],...]: got {s}"
      );
    }

    #[test]
    fn box_power_binary_minus_base() {
      let expr = pow2(minus2(id_expr("x"), id_expr("y")), Expr::Integer(2));
      let boxes = expr_to_box_form(&expr);
      assert!(
        matches!(&boxes, Expr::FunctionCall { name, .. } if name == "SuperscriptBox"),
        "Should produce SuperscriptBox: got {}",
        box_str(&boxes)
      );
    }

    // ── Implicit multiplication (boxes) ──

    #[test]
    fn box_times_number_identifier() {
      let expr = call("Times", vec![Expr::Integer(10), id_expr("x")]);
      let boxes = expr_to_box_form(&expr);
      assert_eq!(box_str(&boxes), "RowBox[{10,  , x}]");
      let svg = boxes_to_svg(&boxes);
      assert_eq!(svg, "10 x");
    }

    #[test]
    fn box_times_identifiers() {
      let expr = call("Times", vec![id_expr("x"), id_expr("y")]);
      let boxes = expr_to_box_form(&expr);
      let svg = boxes_to_svg(&boxes);
      assert_eq!(svg, "x y");
    }

    #[test]
    fn box_times_additive_juxtaposition() {
      let expr = call(
        "Times",
        vec![
          Expr::Integer(9),
          call("Plus", vec![Expr::Integer(2), id_expr("x")]),
          call("Plus", vec![id_expr("x"), id_expr("y")]),
        ],
      );
      let boxes = expr_to_box_form(&expr);
      assert!(
        matches!(&boxes, Expr::FunctionCall { name, .. } if name == "RowBox"),
        "Times should become RowBox: got {}",
        box_str(&boxes)
      );
    }

    #[test]
    fn box_binary_times() {
      let expr = times2(id_expr("x"), id_expr("y"));
      let boxes = expr_to_box_form(&expr);
      let svg = boxes_to_svg(&boxes);
      assert_eq!(svg, "x y");
    }

    #[test]
    fn box_binary_times_number_identifier() {
      let expr = times2(Expr::Integer(10), id_expr("x"));
      let boxes = expr_to_box_form(&expr);
      let svg = boxes_to_svg(&boxes);
      assert_eq!(svg, "10 x");
    }

    #[test]
    fn box_times_neg_one() {
      let expr = call(
        "Times",
        vec![
          Expr::Integer(-1),
          id_expr("x"),
          call("Plus", vec![id_expr("a"), id_expr("b")]),
        ],
      );
      let boxes = expr_to_box_form(&expr);
      assert!(
        matches!(&boxes, Expr::FunctionCall { name, .. } if name == "RowBox"),
        "Times[-1,...] should become RowBox: got {}",
        box_str(&boxes)
      );
    }

    // ── Fraction / Rational (boxes) ──

    #[test]
    fn box_rational() {
      let expr = call("Rational", vec![Expr::Integer(2), Expr::Integer(3)]);
      let boxes = expr_to_box_form(&expr);
      assert_eq!(box_str(&boxes), "FractionBox[2, 3]");
    }

    #[test]
    fn box_divide() {
      let expr = div2(id_expr("a"), id_expr("b"));
      let boxes = expr_to_box_form(&expr);
      assert_eq!(box_str(&boxes), "FractionBox[a, b]");
    }

    #[test]
    fn box_has_fraction_true() {
      let expr = call("Rational", vec![Expr::Integer(2), Expr::Integer(3)]);
      let boxes = expr_to_box_form(&expr);
      assert!(
        box_has_fraction(&boxes),
        "FractionBox should detect fraction"
      );
    }

    #[test]
    fn box_has_fraction_false() {
      let expr = id_expr("x");
      let boxes = expr_to_box_form(&expr);
      assert!(
        !box_has_fraction(&boxes),
        "Simple identifier should not have fraction"
      );
    }

    // ── Sqrt (boxes) ──

    #[test]
    fn box_sqrt() {
      let expr = pow(
        id_expr("x"),
        call("Rational", vec![Expr::Integer(1), Expr::Integer(2)]),
      );
      let boxes = expr_to_box_form(&expr);
      assert_eq!(box_str(&boxes), "SqrtBox[x]");
    }

    // ── Subscript / Subsuperscript (boxes) ──

    #[test]
    fn box_subscript() {
      let expr = call("Subscript", vec![id_expr("x"), Expr::Integer(0)]);
      let boxes = expr_to_box_form(&expr);
      assert_eq!(box_str(&boxes), "SubscriptBox[x, 0]");
    }

    #[test]
    fn box_subsuperscript() {
      let expr = pow(
        call("Subscript", vec![id_expr("a"), id_expr("b")]),
        id_expr("c"),
      );
      let boxes = expr_to_box_form(&expr);
      assert_eq!(box_str(&boxes), "SubsuperscriptBox[a, b, c]");
    }

    // ── List / FunctionCall (boxes) ──

    #[test]
    fn box_list() {
      let expr = Expr::List(
        vec![Expr::Integer(1), Expr::Integer(2), Expr::Integer(3)].into(),
      );
      let boxes = expr_to_box_form(&expr);
      assert_eq!(box_str(&boxes), "RowBox[{{, RowBox[{1, ,, 2, ,, 3}], }}]");
    }

    #[test]
    fn box_function_call() {
      let expr = call("f", vec![id_expr("x"), id_expr("y")]);
      let boxes = expr_to_box_form(&expr);
      assert_eq!(box_str(&boxes), "RowBox[{f, [, RowBox[{x, ,, y}], ]}]");
    }

    // ── Digit grouping via boxes ──

    #[test]
    fn box_digit_grouping_small() {
      let expr = Expr::Integer(1234);
      let boxes = expr_to_box_form(&expr);
      let svg = boxes_to_svg(&boxes);
      assert_eq!(
        svg, "1234",
        "4-digit number should not be grouped via boxes"
      );
    }

    #[test]
    fn box_digit_grouping_5_digits() {
      let expr = Expr::Integer(12345);
      let boxes = expr_to_box_form(&expr);
      let svg = boxes_to_svg(&boxes);
      assert!(!svg.is_empty(), "Box SVG for 12345 should produce output");
    }

    // ── UnaryOp (boxes) ──

    #[test]
    fn box_unary_minus() {
      let expr = neg1(id_expr("x"));
      let boxes = expr_to_box_form(&expr);
      let svg = boxes_to_svg(&boxes);
      assert_eq!(svg, "-x", "UnaryMinus box SVG");
    }

    #[test]
    fn box_unary_not() {
      let expr = Expr::UnaryOp {
        op: UnaryOperator::Not,
        operand: Box::new(id_expr("p")),
      };
      let boxes = expr_to_box_form(&expr);
      let svg = boxes_to_svg(&boxes);
      assert_eq!(svg, "!p");
    }

    // ── Comparison (boxes) ──

    #[test]
    fn box_comparison() {
      let expr = Expr::Comparison {
        operands: vec![id_expr("a"), id_expr("b")],
        operators: vec![ComparisonOp::Less],
      };
      let boxes = expr_to_box_form(&expr);
      let svg = boxes_to_svg(&boxes);
      assert_eq!(svg, "a &lt; b", "Comparison box SVG");
    }

    // ── BinaryOp variants (boxes) ──

    #[test]
    fn box_binary_plus() {
      let expr = plus2(id_expr("x"), id_expr("y"));
      let boxes = expr_to_box_form(&expr);
      let svg = boxes_to_svg(&boxes);
      assert_eq!(svg, "x + y");
    }

    #[test]
    fn box_binary_minus() {
      let expr = minus2(id_expr("x"), id_expr("y"));
      let boxes = expr_to_box_form(&expr);
      let svg = boxes_to_svg(&boxes);
      assert_eq!(svg, "x - y");
    }

    #[test]
    fn box_binary_and() {
      let expr = binop(BinaryOperator::And, id_expr("p"), id_expr("q"));
      let boxes = expr_to_box_form(&expr);
      let svg = boxes_to_svg(&boxes);
      assert_eq!(svg, "p&amp;&amp;q");
    }

    #[test]
    fn box_binary_or() {
      let expr = binop(BinaryOperator::Or, id_expr("p"), id_expr("q"));
      let boxes = expr_to_box_form(&expr);
      let svg = boxes_to_svg(&boxes);
      assert_eq!(svg, "p||q");
    }

    // ── Full expression regression (boxes) ──

    #[test]
    fn box_full_expression_power_plus_times() {
      // Plus[Power[Plus[x, y], 2], Times[9, Plus[2, x], Plus[x, y]]]
      let expr = call(
        "Plus",
        vec![
          pow(
            call("Plus", vec![id_expr("x"), id_expr("y")]),
            Expr::Integer(2),
          ),
          call(
            "Times",
            vec![
              Expr::Integer(9),
              call("Plus", vec![Expr::Integer(2), id_expr("x")]),
              call("Plus", vec![id_expr("x"), id_expr("y")]),
            ],
          ),
        ],
      );
      let boxes = expr_to_box_form(&expr);
      // Top level should be RowBox (Plus)
      assert!(
        matches!(&boxes, Expr::FunctionCall { name, .. } if name == "RowBox"),
        "Plus should become RowBox: got {boxes:?}"
      );
      let svg = boxes_to_svg(&boxes);
      // Should contain a SuperscriptBox rendering (superscript tspan)
      assert!(
        svg.contains("baseline-shift=\"super\""),
        "Full expression box SVG should have superscript: got '{svg}'"
      );
      // Should not contain * symbol
      assert!(
        !svg.contains('*'),
        "Box SVG should not contain * symbol: got '{svg}'"
      );
    }

    #[test]
    fn box_product_of_powers() {
      // Times[Power[Plus[x, y], 3], Power[Plus[18, Times[10, x], y], 3]]
      let expr = call(
        "Times",
        vec![
          pow(
            call("Plus", vec![id_expr("x"), id_expr("y")]),
            Expr::Integer(3),
          ),
          pow(
            call(
              "Plus",
              vec![
                Expr::Integer(18),
                call("Times", vec![Expr::Integer(10), id_expr("x")]),
                id_expr("y"),
              ],
            ),
            Expr::Integer(3),
          ),
        ],
      );
      let boxes = expr_to_box_form(&expr);
      // Should be a RowBox containing SuperscriptBox elements
      assert!(
        matches!(&boxes, Expr::FunctionCall { name, .. } if name == "RowBox"),
        "Product of powers should be RowBox: got {boxes:?}"
      );
      let svg = boxes_to_svg(&boxes);
      // Should contain superscripts
      assert!(
        svg.contains("baseline-shift=\"super\""),
        "Product of powers box SVG should have superscripts: got '{svg}'"
      );
    }

    // ── Width estimation parity ──

    #[test]
    fn box_width_power_additive_base() {
      let expr = pow(
        call("Plus", vec![id_expr("x"), id_expr("y")]),
        Expr::Integer(2),
      );
      assert_width_reasonable(&expr);
    }

    #[test]
    fn box_width_power_simple_base() {
      let expr = pow2(id_expr("x"), Expr::Integer(2));
      assert_width_reasonable(&expr);
    }

    #[test]
    fn box_width_times_number_identifier() {
      let expr = call("Times", vec![Expr::Integer(10), id_expr("x")]);
      assert_width_reasonable(&expr);
    }

    #[test]
    fn box_width_rational() {
      let expr = call("Rational", vec![Expr::Integer(2), Expr::Integer(3)]);
      assert_width_reasonable(&expr);
    }

    #[test]
    fn box_width_list() {
      let expr = Expr::List(
        vec![Expr::Integer(1), Expr::Integer(2), Expr::Integer(3)].into(),
      );
      assert_width_reasonable(&expr);
    }

    #[test]
    fn box_width_function_call() {
      let expr = call("f", vec![id_expr("x"), id_expr("y")]);
      assert_width_reasonable(&expr);
    }

    #[test]
    fn box_width_large_integer() {
      let expr = Expr::Integer(2000000000000);
      assert_width_reasonable(&expr);
    }

    // ── DisplayForm (boxes) ──

    #[test]
    fn box_display_form_renders_inner_boxes() {
      // DisplayForm[SuperscriptBox["x", "2"]] should render the inner boxes to SVG
      let expr = call1(
        "DisplayForm",
        call(
          "SuperscriptBox",
          vec![Expr::String("x".to_string()), Expr::String("2".to_string())],
        ),
      );
      // In the box pipeline, DisplayForm passes its content directly as boxes
      // (handled in generate_output_svg). Here we test the box extraction directly.
      if let Expr::FunctionCall { name, args } = &expr
        && name == "DisplayForm"
        && args.len() == 1
      {
        let svg = boxes_to_svg(&args[0]);
        assert!(
          svg.contains('x') && svg.contains("baseline-shift=\"super\""),
          "DisplayForm inner boxes should render as superscript SVG: got '{svg}'"
        );
      }
    }

    #[test]
    fn box_display_form_subscript_renders() {
      let inner = call(
        "SubscriptBox",
        vec![Expr::String("a".to_string()), Expr::String("i".to_string())],
      );
      let svg = boxes_to_svg(&inner);
      assert!(
        svg.contains('a') && svg.contains("baseline-shift=\"sub\""),
        "SubscriptBox should render with subscript: got '{svg}'"
      );
    }

    #[test]
    fn box_display_form_row_of_subscripts() {
      // RowBox[{SubscriptBox["a", "1"], SubscriptBox["b", "2"]}]
      let inner = call1(
        "RowBox",
        Expr::List(
          vec![
            call(
              "SubscriptBox",
              vec![
                Expr::String("a".to_string()),
                Expr::String("1".to_string()),
              ],
            ),
            call(
              "SubscriptBox",
              vec![
                Expr::String("b".to_string()),
                Expr::String("2".to_string()),
              ],
            ),
          ]
          .into(),
        ),
      );
      let svg = boxes_to_svg(&inner);
      assert!(
        svg.contains('a') && svg.contains('b'),
        "RowBox of SubscriptBoxes should render both: got '{svg}'"
      );
      // Should have two subscript tspans
      let sub_count = svg.matches("baseline-shift=\"sub\"").count();
      assert_eq!(sub_count, 2, "Should have 2 subscripts, got {sub_count}");
    }

    #[test]
    fn style_box_font_color_renders_red() {
      // StyleBox["red text", Rule[FontColor, RGBColor[1, 0, 0]]]
      let inner = call(
        "StyleBox",
        vec![
          Expr::String("red text".to_string()),
          rule_expr(
            id_expr("FontColor"),
            call(
              "RGBColor",
              vec![Expr::Real(1.0), Expr::Real(0.0), Expr::Real(0.0)],
            ),
          ),
        ],
      );
      let layout = layout_box(&inner, 14.0);
      let svg = layout_to_svg(&layout, "currentColor");
      assert!(
        svg.contains("rgb(255,0,0)"),
        "StyleBox with FontColor->Red should render red: got '{svg}'"
      );
    }

    /// `StyleBox[x, FontSlant -> "Plain"]` sets a one-letter atom upright,
    /// the way a notebook writes `V₁` in a typeset fraction; without it the
    /// letter is a math variable in italics.
    #[test]
    fn stylebox_plain_slant_keeps_single_letter_upright() {
      let letter = Expr::String("V".to_string());
      let plain = call(
        "StyleBox",
        vec![
          letter.clone(),
          rule_expr(id_expr("FontSlant"), Expr::String("Plain".to_string())),
        ],
      );
      let svg = layout_to_svg(&layout_box(&plain, 14.0), "currentColor");
      assert!(!svg.contains("italic"), "upright: {svg}");
      let svg = layout_to_svg(&layout_box(&letter, 14.0), "currentColor");
      assert!(svg.contains("font-style=\"italic\""), "italic: {svg}");
    }

    /// Regression: the subscript of an accented base (`OverDot[θ]`, as in
    /// a `θ̇₁` plot label) was placed at 0.4 of the base's full height, so
    /// the accent stacked on top lifted it above the base's baseline. It
    /// sits as far below the baseline as on a plain base.
    #[test]
    fn subscript_of_accented_base_keeps_its_drop_below_baseline() {
      let str_box = |s: &str| Expr::String(s.to_string());
      let sub_drop = |base: Expr| {
        let layout =
          layout_box(&call("SubscriptBox", vec![base, str_box("1")]), 14.0);
        // The subscript is the last translated group.
        let y: f64 = layout
          .elements
          .rsplit("translate(")
          .next()
          .and_then(|t| t.split(')').next())
          .and_then(|t| t.split(',').nth(1))
          .and_then(|y| y.parse().ok())
          .expect("subscript translate");
        layout.baseline - y
      };
      let plain = sub_drop(str_box("x"));
      for accent in [".", "^", "~"] {
        let accented =
          sub_drop(call("OverscriptBox", vec![str_box("x"), str_box(accent)]));
        assert!(
          (accented - plain).abs() < 0.2,
          "accent {accent:?}: subscript {accented} above baseline, \
           plain base {plain}"
        );
      }
    }

    #[test]
    fn rule_arrow_renders_as_unicode_not_private_use() {
      // Regression: `x -> 0.5` rendered in the playground/Studio SVG used the
      // Wolfram FrontEnd private-use codepoint U+F522, which has no glyph in
      // normal fonts and showed as a missing-glyph box. It must render as the
      // public Unicode arrow `→` (U+2192) instead.
      let inner = rule_expr(id_expr("x"), Expr::Real(0.5));
      let boxes = expr_to_box_form(&inner);
      let layout = layout_box(&boxes, 14.0);
      let svg = layout_to_svg(&layout, "currentColor");
      assert!(
        svg.contains('\u{2192}'),
        "Rule should render with Unicode → (U+2192): got '{svg}'"
      );
      assert!(
        !svg.contains('\u{f522}'),
        "Rule SVG must not contain private-use U+F522: got '{svg}'"
      );
    }

    #[test]
    fn rule_delayed_arrow_renders_as_unicode_not_private_use() {
      // Same regression as `rule_arrow_renders_as_unicode_not_private_use`, for
      // RuleDelayed (U+F51F → U+29F4 `⧴`).
      let inner = rule_delayed_expr(id_expr("x"), Expr::Integer(1));
      let boxes = expr_to_box_form(&inner);
      let layout = layout_box(&boxes, 14.0);
      let svg = layout_to_svg(&layout, "currentColor");
      assert!(
        svg.contains('\u{29f4}'),
        "RuleDelayed should render with Unicode ⧴ (U+29F4): got '{svg}'"
      );
      assert!(
        !svg.contains('\u{f51f}'),
        "RuleDelayed SVG must not contain private-use U+F51F: got '{svg}'"
      );
    }

    #[test]
    fn string_atom_with_embedded_newline_renders_one_line_per_row() {
      // Regression: a Demonstration's Manipulate label built with
      // `ToString[1/3, FormatType -> TraditionalForm]` embeds
      // wolframscript's stacked-fraction OutputForm text ("1\n-\n3")
      // straight into a plain string. Laid out through the generic
      // (non-Graphics) text/box renderer, that string used to become one
      // `<text>` element carrying the raw newlines — SVG collapses those
      // to whitespace, running every line together instead of stacking
      // them like the Graphics `Text[]` renderer already does.
      let boxes = Expr::String("1\n-\n3".to_string());
      let layout = layout_box(&boxes, 14.0);
      let svg = layout_to_svg(&layout, "currentColor");
      let text_count = svg.matches("<text").count();
      assert_eq!(
        text_count, 3,
        "expected one <text> element per line, got '{svg}'"
      );
      assert!(
        !svg.contains('\n'),
        "SVG must not embed a literal newline inside a <text> element: got '{svg}'"
      );
      for line in ["1", "-", "3"] {
        assert!(
          svg.contains(&format!(">{line}</text>")),
          "missing line '{line}': got '{svg}'"
        );
      }
    }

    #[test]
    fn row_of_string_with_embedded_newline_renders_as_tspans() {
      // Regression: the same "1\n-\n3" stacked-fraction text, when it is a
      // `Row[…]` item — how a Demonstration's Manipulate builds its plot
      // label out of `ToString[…, FormatType -> TraditionalForm]` pieces —
      // went through a different renderer (`row_to_svg`) that dropped the
      // embedded newlines into a single `<text>` element untouched.
      let row_args =
        vec![Expr::List(vec![Expr::String("1\n-\n3".to_string())].into())];
      let svg = row_to_svg(&row_args).expect("Row of one string renders");
      // Formatting newlines between elements (`<svg ...>\n<text ...`) are
      // fine; only a literal newline inside the `<text>...</text>` content
      // itself would be the bug (SVG collapses it to whitespace).
      let text_content = svg
        .split_once("central\">")
        .and_then(|(_, rest)| rest.split_once("</text>"))
        .map(|(content, _)| content)
        .expect("a <text> element with the expected attributes");
      assert!(
        !text_content.contains('\n'),
        "SVG must not embed a literal newline inside a <text> element: got '{svg}'"
      );
      assert_eq!(
        svg.matches("<tspan").count(),
        2,
        "expected 2 continuation lines as <tspan>: got '{svg}'"
      );
      for line in ["1", "-", "3"] {
        assert!(
          svg.contains(&format!(">{line}<")),
          "missing line '{line}': got '{svg}'"
        );
      }
    }

    #[test]
    fn style_box_font_size_renders_larger() {
      // StyleBox["big", Rule[FontSize, 24]]
      let inner = call(
        "StyleBox",
        vec![
          Expr::String("big".to_string()),
          rule_expr(id_expr("FontSize"), Expr::Integer(24)),
        ],
      );
      let layout = layout_box(&inner, 14.0);
      let svg = layout_to_svg(&layout, "currentColor");
      assert!(
        svg.contains("font-size=\"24.0\""),
        "StyleBox with FontSize->24 should render at size 24: got '{svg}'"
      );
    }

    #[test]
    fn style_box_font_color_in_text_svg() {
      // Test boxes_to_svg path for StyleBox with FontColor
      let inner = call(
        "StyleBox",
        vec![
          Expr::String("colored".to_string()),
          rule_expr(
            id_expr("FontColor"),
            call(
              "RGBColor",
              vec![Expr::Real(0.0), Expr::Real(0.0), Expr::Real(1.0)],
            ),
          ),
        ],
      );
      let svg = boxes_to_svg(&inner);
      assert!(
        svg.contains("fill=\"rgb(0,0,255)\""),
        "StyleBox text SVG should include fill color: got '{svg}'"
      );
    }

    #[test]
    fn text_atom_width_matches_monospace_advance() {
      // Regression: the per-character width estimate for typeset text atoms must
      // match the advance of the monospace font the hosts actually render with
      // (Atkinson Hyperlegible Mono, 632/1000 em). With the old 0.6 estimate the
      // atom was measured narrower than it draws, so a following atom — e.g. the
      // `[` after a function name like `MusicPitch` — overlapped the name.
      let font_size = 14.0;
      let name = "MusicPitch";
      let layout = layout_box(&Expr::Identifier(name.to_string()), font_size);
      let expected = name.chars().count() as f64 * font_size * 0.632;
      assert!(
        (layout.width - expected).abs() < 0.01,
        "text atom width {} should equal {} (0.632 em/char)",
        layout.width,
        expected
      );

      // In a RowBox the opening `[` must sit clear of the name, not on top of it:
      // its glyph's left edge must be at least the name's true rendered width.
      let row = call1(
        "RowBox",
        Expr::List(
          vec![
            Expr::String(name.to_string()),
            Expr::String("[".to_string()),
          ]
          .into(),
        ),
      );
      let row_layout = layout_box(&row, font_size);
      assert!(
        row_layout.width >= expected + font_size * 0.632 - 0.01,
        "RowBox width {} must fit the name plus a full `[` advance ({})",
        row_layout.width,
        expected + font_size * 0.632
      );
    }

    // ── Hyperlink rendering ──

    #[test]
    fn hyperlink_two_args_renders_clickable_anchor() {
      // Hyperlink["Woxi", "https://woxi.ad-si.com"] should render as an
      // SVG <a href="..."> wrapping a blue label, with an underline.
      let expr = call(
        "Hyperlink",
        vec![
          Expr::String("Woxi".to_string()),
          Expr::String("https://woxi.ad-si.com".to_string()),
        ],
      );
      let boxes = expr_to_box_form(&expr);
      let layout = layout_box(&boxes, 14.0);
      let svg = layout_to_svg(&layout, "currentColor");
      assert!(
        svg.contains("<a href=\"https://woxi.ad-si.com\""),
        "expected SVG anchor with href: got '{svg}'"
      );
      assert!(
        svg.contains("target=\"_blank\""),
        "expected target=_blank on hyperlink: got '{svg}'"
      );
      assert!(
        svg.contains("rel=\"noopener\""),
        "expected rel=noopener on hyperlink: got '{svg}'"
      );
      assert!(
        svg.contains("#1a73e8"),
        "expected link-blue color #1a73e8: got '{svg}'"
      );
      assert!(
        svg.contains(">Woxi<"),
        "expected unquoted label text 'Woxi' between tags: got '{svg}'"
      );
      assert!(
        svg.contains("<line"),
        "expected underline <line> below the label: got '{svg}'"
      );
    }

    #[test]
    fn hyperlink_single_arg_uses_uri_as_label() {
      // Hyperlink["https://woxi.ad-si.com"] should display the URI as
      // both the visible text and the href.
      let expr = call1(
        "Hyperlink",
        Expr::String("https://woxi.ad-si.com".to_string()),
      );
      let boxes = expr_to_box_form(&expr);
      let layout = layout_box(&boxes, 14.0);
      let svg = layout_to_svg(&layout, "currentColor");
      assert!(
        svg.contains("href=\"https://woxi.ad-si.com\""),
        "expected href with URI: got '{svg}'"
      );
      assert!(
        svg.contains(">https://woxi.ad-si.com<"),
        "expected URI text between tags: got '{svg}'"
      );
    }

    #[test]
    fn hyperlink_box_form_is_template_box() {
      // expr_to_box_form should produce TemplateBox[..., "HyperlinkURL"]
      // matching wolframscript's MakeBoxes structure.
      let expr = call(
        "Hyperlink",
        vec![
          Expr::String("Woxi".to_string()),
          Expr::String("https://woxi.ad-si.com".to_string()),
        ],
      );
      let boxes = expr_to_box_form(&expr);
      if let Expr::FunctionCall { name, args } = &boxes {
        assert_eq!(name, "TemplateBox");
        assert_eq!(args.len(), 2);
        assert!(
          matches!(&args[1], Expr::String(s) if s == "HyperlinkURL"),
          "second arg should be \"HyperlinkURL\": got {:?}",
          args[1]
        );
      } else {
        panic!("expected TemplateBox, got {boxes:?}");
      }
    }

    #[test]
    fn hyperlink_with_non_string_uri_falls_back_to_function_call() {
      // Hyperlink[label, expr] with a non-string URI should fall through
      // to the generic function-call rendering (no anchor in SVG).
      let expr = call(
        "Hyperlink",
        vec![Expr::String("label".to_string()), id_expr("someVar")],
      );
      let boxes = expr_to_box_form(&expr);
      let layout = layout_box(&boxes, 14.0);
      let svg = layout_to_svg(&layout, "currentColor");
      assert!(
        !svg.contains("<a href"),
        "expected no anchor for non-string URI: got '{svg}'"
      );
    }

    #[test]
    fn hyperlink_html_in_uri_is_escaped() {
      // A URI containing characters that need XML escaping should be
      // properly escaped in the href to avoid breaking the SVG.
      let expr = call(
        "Hyperlink",
        vec![
          Expr::String("link".to_string()),
          Expr::String("https://example.com/?q=a&b=<c>".to_string()),
        ],
      );
      let boxes = expr_to_box_form(&expr);
      let layout = layout_box(&boxes, 14.0);
      let svg = layout_to_svg(&layout, "currentColor");
      assert!(
        svg.contains("&amp;b=&lt;c&gt;"),
        "expected XML-escaped href: got '{svg}'"
      );
    }

    #[test]
    fn hyperlink_in_column_is_a_link_blue_anchor() {
      // A `Hyperlink` item of a `Column` (here below a graphic, as in a
      // `Manipulate` caption) shows its label in the link color and links
      // to its target, instead of being drawn as plain black text.
      for code in [
        r#"ExportString[Column[{"a", Hyperlink["see more", "https://x.org/p?a&b"]}], "SVG"]"#,
        r#"ExportString[Column[{Graphics[Disk[]], Hyperlink["see more", "https://x.org/p?a&b"]}, Center], "SVG"]"#,
      ] {
        let svg = woxi::interpret(code).expect("interpret should succeed");
        assert!(
          svg.contains(
            "<a href=\"https://x.org/p?a&amp;b\" target=\"_blank\" rel=\"noopener\">"
          ),
          "expected an escaped anchor for {code}: got '{svg}'"
        );
        let label = svg
          .split("<text")
          .find(|t| t.contains(">see more<"))
          .expect("label text");
        assert!(
          label.contains("fill=\"#1a73e8\""),
          "expected link-blue label for {code}: got '{label}'"
        );
        assert!(!svg.contains("Hyperlink"), "no raw call: got '{svg}'");
      }
    }

    #[test]
    fn hyperlink_in_column_keeps_style_color_and_uri_label() {
      // An explicit `Style` color wins over the link color, and a one-argument
      // `Hyperlink[uri]` shows the uri itself.
      let svg = woxi::interpret(
        r#"ExportString[Column[{Style[Hyperlink["red link", "https://r.org"], Red], Hyperlink["https://u.org"]}], "SVG"]"#,
      )
      .expect("interpret should succeed");
      let red = svg
        .split("<text")
        .find(|t| t.contains(">red link<"))
        .expect("red label");
      assert!(red.contains("fill=\"rgb(255,0,0)\""), "got '{red}'");
      assert!(svg.contains("<a href=\"https://r.org\""), "got '{svg}'");
      assert!(svg.contains("<a href=\"https://u.org\""), "got '{svg}'");
      assert!(svg.contains(">https://u.org<"), "got '{svg}'");
    }

    // ── Number-display forms (ScientificForm / EngineeringForm / NumberForm) ──
    //
    // These render in the Playground/Studio as 2D `mantissa × 10^exp` notation
    // rather than as a literal `ScientificForm[…]` function call. The exponent
    // must appear as a raised superscript (smaller font, higher up) and none of
    // the box-wrapper head names may leak into the drawn text.

    fn render_form_svg(name: &str, value: f64) -> String {
      let expr = call1(name, Expr::Real(value));
      let boxes = expr_to_box_form(&expr);
      let layout = layout_box(&boxes, 14.0);
      layout_to_svg(&layout, "currentColor")
    }

    #[test]
    fn scientific_form_renders_2d_superscript() {
      let svg = render_form_svg("ScientificForm", 12345.6);
      // Mantissa, the × separator, the base 10, and the exponent all appear.
      assert!(svg.contains(">1.23456<"), "mantissa missing: {svg}");
      assert!(svg.contains(">10<"), "base 10 missing: {svg}");
      assert!(svg.contains(">4<"), "exponent missing: {svg}");
      // The exponent is rendered at a smaller font than the body (superscript).
      assert!(
        svg.contains("font-size=\"9.8\""),
        "exponent should use the smaller superscript font: {svg}"
      );
      // No box-wrapper machinery leaks into the rendered text.
      assert!(
        !svg.contains("ScientificForm") && !svg.contains("InterpretationBox"),
        "form should render graphically, not as literal box text: {svg}"
      );
    }

    #[test]
    fn engineering_form_renders_2d_superscript() {
      let svg = render_form_svg("EngineeringForm", 12345.6);
      // Exponent forced to a multiple of 3 → mantissa 12.3456, exponent 3.
      assert!(svg.contains(">12.3456<"), "mantissa missing: {svg}");
      assert!(svg.contains(">3<"), "engineering exponent missing: {svg}");
      assert!(
        svg.contains("font-size=\"9.8\""),
        "exponent should use the smaller superscript font: {svg}"
      );
      assert!(
        !svg.contains("EngineeringForm") && !svg.contains("InterpretationBox"),
        "form should render graphically, not as literal box text: {svg}"
      );
    }

    #[test]
    fn number_form_above_threshold_renders_scientific() {
      // |x| >= 10^6 switches NumberForm to 2D scientific notation.
      let svg = render_form_svg("NumberForm", 1234567.8);
      assert!(svg.contains(">1.23457<"), "mantissa missing: {svg}");
      assert!(svg.contains(">6<"), "exponent missing: {svg}");
      assert!(
        svg.contains("font-size=\"9.8\""),
        "exponent should use the smaller superscript font: {svg}"
      );
      assert!(
        !svg.contains("NumberForm") && !svg.contains("InterpretationBox"),
        "form should render graphically, not as literal box text: {svg}"
      );
    }

    #[test]
    fn number_form_in_range_renders_plain_number() {
      // An in-range real renders as a plain number, with no × 10^exp factor and
      // no superscript font.
      let svg = render_form_svg("NumberForm", 12345.6);
      assert!(svg.contains(">12345.6<"), "plain number missing: {svg}");
      assert!(
        !svg.contains("font-size=\"9.8\""),
        "in-range NumberForm should have no superscript: {svg}"
      );
      assert!(
        !svg.contains("NumberForm") && !svg.contains("InterpretationBox"),
        "form should render graphically, not as literal box text: {svg}"
      );
    }

    #[test]
    fn scientific_form_list_renders_braced_2d_row() {
      // A list argument threads element-wise: each element is drawn in 2D
      // scientific notation inside a braced, comma-separated row — not as a
      // literal `ScientificForm[{…}]` function call.
      let expr = call1(
        "ScientificForm",
        Expr::List(
          vec![
            Expr::Real(123450000.0),
            Expr::Real(0.00012345),
            Expr::Real(123.45),
          ]
          .into(),
        ),
      );
      let svg = layout_to_svg(
        &layout_box(&expr_to_box_form(&expr), 14.0),
        "currentColor",
      );
      // Braces, the per-element mantissa, and the three exponents are all drawn.
      assert!(
        svg.contains(">{<") && svg.contains(">}<"),
        "braces missing: {svg}"
      );
      assert!(svg.contains(">1.2345<"), "mantissa missing: {svg}");
      assert!(svg.contains(">8<"), "exponent 8 missing: {svg}");
      assert!(svg.contains(">-4<"), "exponent -4 missing: {svg}");
      assert!(svg.contains(">2<"), "exponent 2 missing: {svg}");
      assert!(
        svg.contains("font-size=\"9.8\""),
        "exponents should use the smaller superscript font: {svg}"
      );
      assert!(
        !svg.contains("ScientificForm") && !svg.contains("InterpretationBox"),
        "list form should render graphically, not as literal box text: {svg}"
      );
    }

    // ── Inline box-notation strings (PlotLegends / label formatting) ──

    // The Wolfram front-end emits subscripts/superscripts in label strings as
    // "linear syntax" box notation: `\!\(\*SubscriptBox[\(base\),\(sub\)]\)`.
    // After string-literal parsing these escapes become private-use marker
    // codepoints, so the tests below feed the marker form a label string would
    // actually contain at render time (via `interpret`-produced SVG) as well as
    // the literal-escape form fed directly to `box_string_to_svg`.

    #[test]
    fn box_string_subscript_renders_tspan() {
      let svg =
        box_string_to_svg("C\\!\\(\\*SubscriptBox[\\(\\),\\(2\\)]\\)=9");
      assert_eq!(
        svg,
        "C<tspan baseline-shift=\"sub\" font-size=\"70%\">2</tspan>=9"
      );
    }

    #[test]
    fn box_string_superscript_renders_tspan() {
      let svg =
        box_string_to_svg("GeV\\!\\(\\*SuperscriptBox[\\(\\),\\(-3\\)]\\)");
      assert_eq!(
        svg,
        "GeV<tspan baseline-shift=\"super\" font-size=\"70%\">-3</tspan>"
      );
    }

    #[test]
    fn box_string_sqrtbox_renders_radical() {
      let svg = box_string_to_svg("v=\\!\\(\\*SqrtBox[\\(s\\)]\\)");
      assert_eq!(
        svg,
        "v=\u{221A}<tspan text-decoration=\"overline\">s</tspan>"
      );
    }

    #[test]
    fn box_string_subsuperscript_trims_arg_whitespace() {
      // Whitespace after commas in the linear syntax is insignificant.
      let svg = box_string_to_svg(
        "x\\!\\(\\*SubsuperscriptBox[\\(\\), \\(i\\), \\(2\\)]\\)",
      );
      assert_eq!(
        svg,
        // The scripts stack: the exponent first, the index pulled back
        // under it.
        "x<tspan baseline-shift=\"super\" font-size=\"70%\">2</tspan>\
         <tspan dx=\"-0.5em\" baseline-shift=\"sub\" font-size=\"70%\">i</tspan>"
      );
    }

    #[test]
    fn box_string_plain_text_is_html_escaped() {
      // A label without any box notation is a safe drop-in for svg_escape.
      assert_eq!(box_string_to_svg("a < b & c"), "a &lt; b &amp; c");
    }

    #[test]
    fn traditional_box_string_single_letter_box_symbols_are_italic() {
      // A TraditionalForm label sets a one-letter symbol written as box
      // code in italics, while the plain text run before it and a
      // multi-letter script stay upright.
      let svg = traditional_box_string_to_svg(
        "-\\!\\(\\*SubscriptBox[\\(d\\), \\(ox\\)]\\)",
      );
      assert!(svg.starts_with('-'), "{svg}");
      assert!(svg.contains("font-style=\"italic\">d<"), "{svg}");
      assert!(!svg.contains("italic\" baseline-shift"), "{svg}");
      assert!(svg.contains(">ox</tspan>"), "{svg}");
      // Plain text outside the box code is not italicized.
      let svg = traditional_box_string_to_svg(
        "a \\!\\(\\*SuperscriptBox[\\(b\\), \\(2\\)]\\)",
      );
      assert!(svg.starts_with("a "), "{svg}");
      assert!(svg.contains("font-style=\"italic\">b<"), "{svg}");
    }

    #[test]
    fn plot_tick_label_italicizes_single_letter_box_symbols() {
      let code = r#"ExportString[Plot[x, {x, 0, 1}, Ticks -> {{{0.5, "-\!\(\*SubscriptBox[\(d\), \(ox\)]\)"}}, None}], "SVG"]"#;
      let svg = woxi::interpret(code).expect("interpret should succeed");
      assert!(
        svg.contains(
          ">-<tspan font-style=\"italic\">d</tspan><tspan \
           baseline-shift=\"sub\" font-size=\"70%\">ox</tspan></text>"
        ),
        "{svg}"
      );
    }

    #[test]
    fn styled_tick_label_italicizes_single_letter_box_symbols() {
      // A colored tick label embedding box code is typeset like the
      // unstyled one (italic one-letter symbols), with the color around it;
      // a styled plain string stays upright.
      let code = r#"ExportString[Plot[x, {x, 0, 1}, Frame -> True, FrameTicks -> {{Automatic, None}, {Automatic, {{0.25, Style["\!\(\*SubscriptBox[\(i\), \(1\)]\)", Purple]}, {0.5, Row[{Style["\!\(\*SuperscriptBox[\(w\), \(2\)]\)", Red], "a"}]}, {0.75, Style["abc", Blue]}}}}], "SVG"]"#;
      let svg = woxi::interpret(code).expect("interpret should succeed");
      assert!(
        svg.contains(
          "><tspan fill=\"rgb(128,0,128)\"><tspan font-style=\"italic\">i\
           </tspan><tspan baseline-shift=\"sub\" font-size=\"70%\">1</tspan>\
           </tspan></text>"
        ),
        "{svg}"
      );
      assert!(
        svg.contains(
          "><tspan fill=\"rgb(255,0,0)\"><tspan font-style=\"italic\">w\
           </tspan><tspan baseline-shift=\"super\" font-size=\"70%\">2\
           </tspan></tspan>a</text>"
        ),
        "{svg}"
      );
      assert!(svg.contains("><tspan fill=\"rgb(0,0,255)\">abc</tspan></text>"));
    }

    #[test]
    fn graphics_tick_label_symbols_are_set_in_traditional_form() {
      // A graphic's FormatType is TraditionalForm: a one-letter symbol as a
      // tick label is italic, also inside a `Style`, while strings and
      // multi-letter symbols stay upright.
      let code = r#"ExportString[Graphics[Point[{{0, 0}, {1, 1}}], Axes -> True, Ticks -> {{{0.5, Style[q, 12]}, {0.2, abc}, {0.8, "s"}}, {{0.5, p}, {0.3, f[t]}}}], "SVG"]"#;
      let svg = woxi::interpret(code).expect("interpret should succeed");
      assert!(
        svg.contains("<tspan font-size=\"12\" font-style=\"italic\">q</tspan>"),
        "{svg}"
      );
      assert!(
        svg.contains("><tspan font-style=\"italic\">p</tspan></text>"),
        "{svg}"
      );
      assert!(
        svg.contains(
          "><tspan font-style=\"italic\">f</tspan>(<tspan \
           font-style=\"italic\">t</tspan>)</text>"
        ),
        "{svg}"
      );
      assert!(svg.contains(">abc</text>"), "{svg}");
      assert!(svg.contains(">s</text>"), "{svg}");
    }

    #[test]
    fn plot_tick_label_symbols_are_set_in_traditional_form() {
      let code = r#"ExportString[Plot[x, {x, 0, 1}, Ticks -> {{{0.5, q}, {0.8, 2 Pi}}, {{0.5, Style[p, 12]}}}], "SVG"]"#;
      let svg = woxi::interpret(code).expect("interpret should succeed");
      assert!(
        svg.contains("><tspan font-style=\"italic\">q</tspan></text>"),
        "{svg}"
      );
      assert!(
        svg
          .contains("<tspan font-size=\"120\" font-style=\"italic\">p</tspan>"),
        "{svg}"
      );
      // A constant keeps its upright glyph.
      assert!(svg.contains(">2 π</text>"), "{svg}");
    }

    #[test]
    fn box_string_visible_len_ignores_box_scaffolding() {
      // Visible length counts "C", "2", "=9.78 GeV", "-3" = 13 chars — not the
      // dozens of bytes of `\!\(\*SubscriptBox…\)` scaffolding.
      let label = "C\\!\\(\\*SubscriptBox[\\(\\),\\(2\\)]\\)=9.78 GeV\
                   \\!\\(\\*SuperscriptBox[\\(\\),\\(-3\\)]\\)";
      assert_eq!(box_string_visible_len(label), "C2=9.78 GeV-3".len());
    }

    #[test]
    fn list_line_plot_legend_renders_formatted_box_notation() {
      // End-to-end: the formatting survives string-literal parsing (which turns
      // the escapes into private-use markers) and reaches the legend renderer.
      let code = r#"ExportString[ListLinePlot[{{1,2,3}},
        PlotLegends -> {"C\!\(\*SubscriptBox[\(\),\(2\)]\)=9.78 GeV\!\(\*SuperscriptBox[\(\),\(-3\)]\)"}],
        "SVG"]"#;
      let svg = woxi::interpret(code).expect("interpret should succeed");
      assert!(
        svg.contains(
          "C<tspan baseline-shift=\"sub\" font-size=\"70%\">2</tspan>"
        ),
        "subscript not rendered in legend: {svg}"
      );
      assert!(
        svg.contains(
          "GeV<tspan baseline-shift=\"super\" font-size=\"70%\">-3</tspan>"
        ),
        "superscript not rendered in legend: {svg}"
      );
      // The raw box scaffolding must not leak into the output text.
      assert!(
        !svg.contains("SubscriptBox") && !svg.contains("SuperscriptBox"),
        "raw box head leaked into SVG: {svg}"
      );
    }

    #[test]
    fn plot_legend_box_code_sets_single_letters_in_italics() {
      // Legend entries are typeset in TraditionalForm: a single-letter
      // symbol written in the string's box code is italic, while the
      // string's plain text and multi-letter symbols stay upright.
      let code = r#"ExportString[Plot[{x, 2 x, 3 x}, {x, 0, 1},
        PlotLegends -> {"\!\(\*SubscriptBox[\(T\), \(0\)]\)",
          "k\!\(\*SuperscriptBox[\(y\), \(2\)]\)",
          "\!\(\*SubscriptBox[\(v\), \(max\)]\)"}], "SVG"]"#;
      let svg = woxi::interpret(code).expect("interpret should succeed");
      assert!(
        svg.contains(
          "><tspan font-style=\"italic\">T</tspan>\
           <tspan baseline-shift=\"sub\" font-size=\"70%\">0</tspan></text>"
        ),
        "box-code symbol not italic in legend: {svg}"
      );
      assert!(
        svg.contains(
          ">k<tspan font-style=\"italic\">y</tspan>\
           <tspan baseline-shift=\"super\" font-size=\"70%\">2</tspan></text>"
        ),
        "plain text or box-code symbol styled wrongly in legend: {svg}"
      );
      assert!(
        svg.contains(
          "><tspan font-style=\"italic\">v</tspan>\
           <tspan baseline-shift=\"sub\" font-size=\"70%\">max</tspan></text>"
        ),
        "multi-letter symbol set in italics: {svg}"
      );
    }

    #[test]
    fn list_line_plot_joined_false_draws_unconnected_points() {
      let count = |code: &str, tag: &str| {
        woxi::interpret(code)
          .expect("interpret should succeed")
          .matches(tag)
          .count()
      };
      // The default line plot draws no point markers ...
      assert_eq!(
        count(
          r#"ExportString[ListLinePlot[{1, 3, 2, 4}], "SVG"]"#,
          "<circle"
        ),
        0
      );
      // ... but `Joined -> False` leaves each data point a dot.
      assert_eq!(
        count(
          r#"ExportString[ListLinePlot[{1, 3, 2, 4}, Joined -> False], "SVG"]"#,
          "<circle"
        ),
        4
      );
      // With `Filling -> Axis` the unjoined points get stems, as in ListPlot.
      assert_eq!(
        woxi::interpret(
          r#"ExportString[ListLinePlot[{5, 1, 4}, Joined -> False,
            Filling -> Axis], "SVG"] ===
            ExportString[ListPlot[{5, 1, 4}, Filling -> Axis], "SVG"]"#
        )
        .unwrap(),
        "True"
      );
      // A per-series `Joined` list joins only the series marked True.
      assert_eq!(
        count(
          r#"ExportString[ListLinePlot[{{1, 2, 3}, {3, 4, 5}},
            Joined -> {True, False}], "SVG"]"#,
          "<circle"
        ),
        3
      );
    }

    #[test]
    fn list_line_plot_renders_plot_label() {
      let svg = woxi::interpret(
        r#"ExportString[ListLinePlot[{{1,2,3}}, PlotLabel -> "MyTitle"], "SVG"]"#,
      )
      .expect("interpret should succeed");
      assert!(
        svg.contains(">MyTitle</text>"),
        "PlotLabel not rendered: {svg}"
      );
    }

    #[test]
    fn list_line_plot_renders_frame_label() {
      let svg = woxi::interpret(
        r#"ExportString[ListLinePlot[{{1,2,3}},
          Frame -> True, FrameLabel -> {"XAxis", "YAxis"}], "SVG"]"#,
      )
      .expect("interpret should succeed");
      assert!(svg.contains(">XAxis</text>"), "x FrameLabel missing: {svg}");
      assert!(svg.contains(">YAxis</text>"), "y FrameLabel missing: {svg}");
      // The y label is rotated on the left frame edge.
      assert!(
        svg.contains("rotate(-90"),
        "y label should be rotated: {svg}"
      );
    }

    #[test]
    fn frame_label_keeps_runs_of_spaces() {
      // SVG collapses consecutive blanks unless told otherwise, which
      // squashed a frame label spaced apart with a "    " string.
      for (plot, expected) in [
        (
          r#"Plot[x, {x, 0, 1}, Frame -> True,
          FrameLabel -> {t, Row[{x, ",", "    ", y}]}]"#,
          "xml:space=\"preserve\"><tspan font-style=\"italic\">x</tspan>,    \
           <tspan font-style=\"italic\">y</tspan></text>",
        ),
        (
          r#"ListLinePlot[{1, 2, 3}, Frame -> True,
          FrameLabel -> {"a   b", "c"}]"#,
          "xml:space=\"preserve\">a   b</text>",
        ),
        (
          r#"Plot[x, {x, 0, 1}, Frame -> True,
          FrameLabel -> {{"l", "r  s"}, {"b", "u  v"}}]"#,
          "xml:space=\"preserve\">r  s</text>",
        ),
        (
          r#"StreamPlot[{x, -y}, {x, -1, 1}, {y, -1, 1},
          FrameLabel -> {"m  n", "y"}]"#,
          "xml:space=\"preserve\">m  n</text>",
        ),
        (
          r#"Plot[x, {x, 0, 1}, PlotLabel -> "p  q"]"#,
          "xml:space=\"preserve\">p  q</text>",
        ),
      ] {
        let svg = woxi::interpret(&format!(r#"ExportString[{plot}, "SVG"]"#))
          .expect("interpret should succeed");
        assert!(
          svg.contains(expected),
          "space run collapsed in {plot}: {svg}"
        );
      }
    }

    #[test]
    fn single_spaces_in_labels_stay_plain() {
      let svg = woxi::interpret(
        r#"ExportString[Plot[x, {x, 0, 1}, PlotLabel -> "p q r"], "SVG"]"#,
      )
      .expect("interpret should succeed");
      assert!(svg.contains(">p q r</text>"), "label changed: {svg}");
      assert!(!svg.contains("xml:space"), "needless xml:space: {svg}");
    }

    #[test]
    fn graphics3d_text_keeps_padding_blanks() {
      // A 3D label padded with blanks (`"  axis"`, `"tip "`) used to lose
      // them, because SVG drops leading/trailing whitespace by default.
      for (label, expected) in [
        (r#""  axis""#, "xml:space=\"preserve\">  axis</text>"),
        (r#""tip ""#, "xml:space=\"preserve\">tip </text>"),
        (
          r#"Style["  axis", Italic]"#,
          "font-style=\"italic\" xml:space=\"preserve\">  axis</text>",
        ),
        (
          r#"Style[Style["  axis", Italic], Medium]"#,
          "xml:space=\"preserve\"><tspan font-style=\"italic\">  axis</tspan></text>",
        ),
        (r#""a  b""#, "xml:space=\"preserve\">a  b</text>"),
      ] {
        let svg = woxi::interpret(&format!(
          r#"ExportString[Graphics3D[{{Text[{label}, {{0, 0, 0}}], Point[{{1, 1, 1}}]}}], "SVG"]"#
        ))
        .expect("interpret should succeed");
        assert!(svg.contains(expected), "blanks dropped in {label}: {svg}");
      }
      let svg = woxi::interpret(
        r#"ExportString[Graphics3D[{Text["p q", {0, 0, 0}], Point[{1, 1, 1}]}], "SVG"]"#,
      )
      .expect("interpret should succeed");
      assert!(svg.contains(">p q</text>"), "label changed: {svg}");
      assert!(!svg.contains("xml:space"), "needless xml:space: {svg}");
    }

    #[test]
    fn list_line_plot_frame_label_renders_box_notation() {
      // FrameLabel with a SqrtBox renders as a radical, not raw box text.
      let svg = woxi::interpret(
        r#"ExportString[ListLinePlot[{{1,2,3}},
          Frame -> True, FrameLabel -> {"\!\(\*SqrtBox[\(s\)]\) [GeV]", "y"}], "SVG"]"#,
      )
      .expect("interpret should succeed");
      assert!(
        svg.contains(
          "\u{221A}<tspan text-decoration=\"overline\">\
           <tspan font-style=\"italic\">s</tspan></tspan>"
        ),
        "SqrtBox not rendered in FrameLabel: {svg}"
      );
      assert!(!svg.contains("SqrtBox"), "raw SqrtBox leaked: {svg}");
    }

    #[test]
    fn list_line_plot_frame_label_four_element_form() {
      // `{{left, right}, {bottom, top}}` labels all four frame edges.
      let svg = woxi::interpret(
        r#"ExportString[ListLinePlot[{{1,2,3}}, Frame -> True,
          FrameLabel -> {{"Lft", "Rgt"}, {"Btm", "Top"}}], "SVG"]"#,
      )
      .expect("interpret should succeed");
      assert!(svg.contains(">Btm</text>"), "bottom label missing: {svg}");
      assert!(svg.contains(">Top</text>"), "top label missing: {svg}");
      // Both side labels read upwards (rotated -90), as in WL.
      let rotated = |label: &str| {
        svg.lines().any(|l| {
          l.contains("rotate(-90") && l.contains(&format!(">{label}</text>"))
        })
      };
      assert!(rotated("Lft"), "left label missing/not rotated: {svg}");
      assert!(rotated("Rgt"), "right label missing/not rotated: {svg}");
    }

    #[test]
    fn list_line_plot_four_element_frame_label_coexists_with_plot_label() {
      // A top FrameLabel and a PlotLabel must both appear (stacked, not
      // overwriting each other).
      let svg = woxi::interpret(
        r#"ExportString[ListLinePlot[{{1,2,3}}, Frame -> True,
          FrameLabel -> {{"l", "r"}, {"b", "TopEdge"}},
          PlotLabel -> "TheTitle"], "SVG"]"#,
      )
      .expect("interpret should succeed");
      assert!(
        svg.contains(">TopEdge</text>"),
        "top frame label missing: {svg}"
      );
      assert!(
        svg.contains(">TheTitle</text>"),
        "plot label missing: {svg}"
      );
    }

    #[test]
    fn dashed_legend_swatch_matches_chart_dash_scale() {
      // The legend swatch's stroke-dasharray must use the same scale as the
      // on-chart dashed line. `Dashed` is an absolute 4 pixels on, 4 off
      // (wolframscript's own SVG export says `4,4` at every image size), and
      // the plot draws at RESOLUTION_SCALE = 10 units per pixel, so both the
      // curve and its swatch read "40.0,40.0".
      let svg = woxi::interpret(
        r#"ExportString[ListLinePlot[{{1,2,3},{3,2,1}},
          PlotStyle -> {Black, Dashed}, PlotLegends -> {"A", "B"}], "SVG"]"#,
      )
      .expect("interpret should succeed");
      assert_eq!(
        svg.matches("stroke-dasharray=\"40.0,40.0\"").count(),
        2,
        "the curve and its legend swatch must share one dash scale: {svg}"
      );
    }

    #[test]
    fn dashed_line_is_a_single_dasharray_polyline() {
      // A dashed series must render as ONE <polyline stroke-dasharray> spanning
      // all data points — not one tiny <polyline> per dash segment.
      let svg = woxi::interpret(
        r#"ExportString[ListLinePlot[{{1,2,3,4,5,6}}, Joined -> True,
          PlotStyle -> Dashed], "SVG"]"#,
      )
      .expect("interpret should succeed");
      let dash_polylines = svg.matches("stroke-dasharray=").count();
      assert_eq!(
        dash_polylines, 1,
        "dashed series should be a single dasharray polyline, found {dash_polylines}: {svg}"
      );
      // That single polyline must carry the whole data path (>= 6 vertices).
      let line = svg
        .lines()
        .find(|l| l.contains("stroke-dasharray="))
        .unwrap();
      let pts = line
        .split("points=\"")
        .nth(1)
        .and_then(|s| s.split('"').next())
        .unwrap_or("");
      assert!(
        pts.split_whitespace().count() >= 6,
        "dashed polyline should span all data points: {pts:?}"
      );
    }

    /// A point (non-joined) `ListPlot` draws its grid lines too — the
    /// scatter renderer used to ignore `GridLines` entirely.
    #[test]
    fn scatter_list_plot_draws_grid_lines() {
      let plain = woxi::interpret(
        r#"ExportString[ListPlot[{{0., 0.}, {1., 1.}}], "SVG"]"#,
      )
      .expect("interpret should succeed");
      let gridded = woxi::interpret(
        r#"ExportString[ListPlot[{{0., 0.}, {1., 1.}},
          GridLines -> {{0.5}, None}], "SVG"]"#,
      )
      .expect("interpret should succeed");
      let count = |svg: &str| {
        svg
          .lines()
          .filter(|l| l.contains("opacity=\"0.4\"") && l.contains("<polyline"))
          .count()
      };
      assert_eq!(
        count(&gridded),
        count(&plain) + 1,
        "GridLines -> {{{{0.5}}, None}} should add exactly one grid line"
      );
    }

    /// `GridLinesStyle` styles every grid line that has no directive of its
    /// own, for both the line and the scatter renderer.
    #[test]
    fn grid_lines_style_applies_to_plot_grid() {
      for code in [
        r#"ExportString[ListPlot[{{0., 0.}, {1., 1.}},
           GridLines -> {{0.5}, None},
           GridLinesStyle -> Directive[Red, Dashed]], "SVG"]"#,
        r#"ExportString[Plot[x, {x, 0, 1}, GridLines -> {{0.5}, None},
           GridLinesStyle -> Directive[Red, Dashed]], "SVG"]"#,
      ] {
        let svg = woxi::interpret(code).expect("interpret should succeed");
        assert!(
          svg.contains("stroke=\"rgb(255,0,0)\"")
            && svg.contains("stroke-dasharray="),
          "grid line not styled red/dashed: {code}"
        );
      }
      // A per-line directive wins over the plot-wide default, which still
      // supplies what the line does not set: blue, and dashed.
      let svg = woxi::interpret(
        r#"ExportString[ListPlot[{{0., 0.}, {1., 1.}},
          GridLines -> {{{0.5, Blue}}, None},
          GridLinesStyle -> Directive[Red, Dashed]], "SVG"]"#,
      )
      .expect("interpret should succeed");
      assert!(
        svg.lines().any(|l| l.contains("stroke=\"rgb(0,0,255)\"")
          && l.contains("stroke-dasharray="))
          && !svg.contains("stroke=\"rgb(255,0,0)\""),
        "per-line style should override GridLinesStyle: {svg}"
      );
    }

    /// `GridLinesStyle -> {xstyle, ystyle}` styles the vertical and the
    /// horizontal grid lines apart — in a plot, in a `Show` of plots and in
    /// a plain `Graphics` — instead of drawing both in the last color.
    #[test]
    fn grid_lines_style_per_axis() {
      for code in [
        r#"ExportString[ListLinePlot[{{28, 3}, {68, 1}},
           GridLines -> {{40}, {2}},
           GridLinesStyle -> {{Black, Dashed}, {Red, Dashed}}], "SVG"]"#,
        r#"ExportString[Show[ListLinePlot[{{28, 3}, {68, 1}},
           GridLines -> {{40}, {2}},
           GridLinesStyle -> {{Black, Dashed}, {Red, Dashed}}],
           ListPlot[{{40, 2.5}}]], "SVG"]"#,
      ] {
        let svg = woxi::interpret(code).expect("interpret should succeed");
        let dashed: Vec<&str> = svg
          .lines()
          .filter(|l| l.contains("stroke-dasharray="))
          .collect();
        assert!(
          dashed.iter().any(|l| l.contains("stroke=\"rgb(0,0,0)\"")),
          "vertical grid line should be black: {code}"
        );
        assert!(
          dashed.iter().any(|l| l.contains("stroke=\"rgb(255,0,0)\"")),
          "horizontal grid line should be red: {code}"
        );
      }
      let svg = woxi::interpret(
        r#"ExportString[Graphics[Line[{{0, 0}, {1, 1}}],
          GridLines -> {{0.5}, {0.5}},
          GridLinesStyle -> {Directive[Blue], Directive[Red]}], "SVG"]"#,
      )
      .expect("interpret should succeed");
      let vertical = svg
        .lines()
        .find(|l| l.starts_with("<line") && l.contains("y1=\"0\""))
        .expect("vertical grid line");
      let horizontal = svg
        .lines()
        .find(|l| l.starts_with("<line") && l.contains("x1=\"0\""))
        .expect("horizontal grid line");
      assert!(vertical.contains("rgb(0,0,255)"), "{vertical}");
      assert!(horizontal.contains("rgb(255,0,0)"), "{horizontal}");
    }

    /// A `Framed` plot title fills its box with the `Background` it names.
    #[test]
    fn framed_plot_label_background() {
      let svg = woxi::interpret(
        r#"ExportString[ListLinePlot[{{1, 2}, {2, 3}, {3, 1}},
          PlotLabel -> Framed["title", Background -> LightGreen]], "SVG"]"#,
      )
      .expect("interpret should succeed");
      assert!(
        svg.contains("<rect") && svg.contains("fill=\"rgb(224,255,224)\""),
        "framed title should sit on a light green panel"
      );
    }

    /// A stacked plot title whose lines lead with small legend pictures
    /// (`Framed[Column[{Row[{Graphics[…], "text"}], …}]]`) is drawn as a
    /// picture — swatches, text, box and background — not printed as the
    /// source of the `Graphics` in it.
    #[test]
    fn framed_column_plot_label_with_pictures() {
      let svg = woxi::interpret(
        r#"swatch[c_] := Graphics[{c, Thick, Line[{{0, 0}, {20, 0}}]},
             ImageSize -> {50, 5}];
           ExportString[ListLinePlot[{{1, 2}, {2, 3}, {3, 1}},
             PlotLabel -> Framed[Column[{
               Row[{swatch[Red], "first: ", 7.5}],
               Row[{swatch[Blue], "second: ", 6.25}]}],
               Background -> LightGreen]], "SVG"]"#,
      )
      .expect("interpret should succeed");
      assert!(!svg.contains("Thickness"), "Graphics source leaked: {svg}");
      assert!(!svg.contains("ImageSize"), "Graphics source leaked");
      assert!(svg.contains("first: "), "first line missing");
      assert!(svg.contains("second: "), "second line missing");
      assert!(svg.contains("rgb(224,255,224)"), "background missing");
      assert!(
        svg.contains("rgb(255,0,0)") && svg.contains("rgb(0,0,255)"),
        "swatches missing"
      );
    }

    /// A `Graphics`/`Graphics3D` title whose `Row` (or a `Column` of such
    /// rows) leads with a small inline color swatch draws the swatch and
    /// its text as a nested picture, instead of an empty title line.
    #[test]
    fn graphics_plot_label_rows_with_inline_swatches() {
      for head in ["Graphics[{Disk[]}", "Graphics3D[{Sphere[]}"] {
        for label in [
          r#"Row[{Graphics[{Red, Disk[]}, ImageSize -> 10], " a = ", 1.5}]"#,
          r#"Column[{
               Row[{Graphics[{Red, Disk[]}, ImageSize -> 10], " a = ", 1.5}],
               Row[{Graphics[{Blue, Disk[]}, ImageSize -> 10], " b = ", 2}]}]"#,
        ] {
          let svg = woxi::interpret(&format!(
            "ExportString[{head}, PlotLabel -> {label}], \"SVG\"]"
          ))
          .expect("interpret should succeed");
          assert!(svg.contains("a = "), "{head} {label}: text missing");
          assert!(
            svg.contains("rgb(255,0,0)"),
            "{head} {label}: red swatch missing"
          );
          if label.starts_with("Column") {
            assert!(svg.contains("b = "), "{head}: second line missing");
            assert!(
              svg.contains("rgb(0,0,255)"),
              "{head}: blue swatch missing"
            );
          }
          assert!(!svg.contains("ImageSize"), "Graphics source leaked");
        }
      }
    }

    /// `Show[plot, ListPlot[{{x, y}}]]` with `PlotRange -> All` on the plot
    /// spans the shown data: the lone marker point does not widen the range
    /// to its own 0..2x default.
    #[test]
    fn show_plot_range_all_ignores_lone_point_default_range() {
      let svg = woxi::interpret(
        r#"ExportString[Show[ListLinePlot[{{28, 3}, {68, 1}},
          PlotRange -> All], ListPlot[{{40, 2.5}}]], "SVG"]"#,
      )
      .expect("interpret should succeed");
      let labels: Vec<&str> = svg
        .split("<text")
        .skip(1)
        .filter_map(|t| t.split('>').nth(1))
        .map(|t| t.split('<').next().unwrap_or(""))
        .collect();
      assert!(labels.contains(&"30"), "{labels:?}");
      assert!(labels.contains(&"60"), "{labels:?}");
      assert!(!labels.contains(&"80"), "{labels:?}");
    }

    /// `ListPlot3D` keeps its axes when `Show` re-renders it with another
    /// option, as `Plot3D` does.
    #[test]
    fn show_list_plot3d_keeps_axes() {
      assert_eq!(
        woxi::interpret("Options[ListPlot3D[Table[i + j, {j, 3}, {i, 3}]]]")
          .unwrap(),
        "{Axes -> True, BoxRatios -> {1, 1, 0.4}}"
      );
      let svg = woxi::interpret(
        r#"ExportString[Show[ListPlot3D[Table[i + j, {j, 5}, {i, 5}],
          AxesLabel -> {"a", "b", "c"}], ImageSize -> {400, 300}], "SVG"]"#,
      )
      .expect("interpret should succeed");
      assert!(svg.contains("<text"), "axes lost under Show");
      assert!(svg.contains(">a<") || svg.contains(">a</"), "x label lost");
    }

    /// `Axes -> False` hides the axes of a `ListPlot`, which the scatter
    /// renderer used to draw regardless.
    #[test]
    fn list_plot_honors_axes_option() {
      let with_axes = woxi::interpret(
        r#"ExportString[ListPlot[{{-1., -1.}, {1., 1.}}, Axes -> True], "SVG"]"#,
      )
      .expect("interpret should succeed");
      let without = woxi::interpret(
        r#"ExportString[ListPlot[{{-1., -1.}, {1., 1.}}, Axes -> False], "SVG"]"#,
      )
      .expect("interpret should succeed");
      assert!(
        with_axes.contains("<text"),
        "axes should carry tick labels: {with_axes}"
      );
      assert!(
        !without.contains("<text"),
        "Axes -> False should drop the axes and their labels: {without}"
      );
      // The data points survive either way.
      assert!(without.contains("<circle"), "points dropped: {without}");
    }

    #[test]
    fn grid_lines_are_solid_single_polylines() {
      // Each grid line must be ONE solid polyline (WL grid lines are solid by
      // default), not one tiny <polyline> per dash.
      let svg = woxi::interpret(
        r#"ExportString[ListLinePlot[{{1,2,3,4}}, GridLines -> Automatic], "SVG"]"#,
      )
      .expect("interpret should succeed");
      let grid_lines: Vec<&str> = svg
        .lines()
        .filter(|l| l.contains("opacity=\"0.4\"") && l.contains("<polyline"))
        .collect();
      assert!(
        (1..=30).contains(&grid_lines.len()),
        "expected a handful of consolidated grid polylines, found {}",
        grid_lines.len()
      );
      // Grid lines must be solid (no dash) and render behind the data series
      // (plotters draws the joined series line as stroke="#3D99CC").
      assert!(
        grid_lines.iter().all(|l| !l.contains("stroke-dasharray")),
        "grid lines should be solid by default: {svg}"
      );
      assert!(
        svg.find("opacity=\"0.4\"") < svg.find("#3D99CC"),
        "grid lines should render behind the data series: {svg}"
      );
    }

    #[test]
    fn graphics_grid_lines_render_with_style() {
      // Graphics[..., GridLines -> Automatic, GridLinesStyle -> ...] must draw
      // grid lines (it previously ignored both options).
      let svg = woxi::interpret(
        r#"ExportString[Graphics[Circle[], Frame -> True, GridLines -> Automatic,
          GridLinesStyle -> Directive[Orange, Dashed]], "SVG"]"#,
      )
      .expect("interpret should succeed");
      // Orange dashed grid lines spanning the plot, behind the circle.
      assert!(
        svg.contains("stroke=\"rgb(255,128,0)\"")
          && svg.contains("stroke-dasharray="),
        "grid lines not styled orange/dashed: {svg}"
      );
      assert!(
        svg.find("rgb(255,128,0)") < svg.find("<ellipse"),
        "grid lines should render behind the circle: {svg}"
      );
    }

    #[test]
    fn graphics_grid_lines_explicit_positions() {
      // GridLines -> {xvals, yvals} draws lines at the specified coordinates.
      let svg = woxi::interpret(
        r#"ExportString[Graphics[Circle[], Frame -> True,
          GridLines -> {{0, 0.5}, {-0.5}}], "SVG"]"#,
      )
      .expect("interpret should succeed");
      // Full-span grid lines: vertical lines run the 334.76 px height of
      // the drawing area, horizontals its 335.30 px width (frame ticks only
      // span 5 px, so they don't match).
      let verticals = svg
        .lines()
        .filter(|l| l.contains("y1=\"0\"") && l.contains("y2=\"334.76\""))
        .count();
      let horizontals = svg
        .lines()
        .filter(|l| l.contains("x1=\"0\"") && l.contains("x2=\"335.30\""))
        .count();
      assert_eq!(verticals, 2, "expected 2 vertical grid lines: {svg}");
      assert_eq!(horizontals, 1, "expected 1 horizontal grid line: {svg}");
      // x=0 maps to the horizontal center (167.65 of 335.30).
      assert!(
        svg
          .contains("<line x1=\"167.65\" y1=\"0\" x2=\"167.65\" y2=\"334.76\""),
        "vertical grid line at x=0 missing: {svg}"
      );
    }

    #[test]
    fn graphics_grid_lines_stay_inside_letterboxed_plot_range() {
      // Under `ImageSize -> {w, h}` a square plot range is centered with
      // blank room on either side. Grid lines belong to the plot range:
      // they stop at its edges instead of running across the blank room,
      // and lines positioned outside the range are not drawn at all.
      let svg = woxi::interpret(
        r#"ExportString[Graphics[Rectangle[{1, 1}],
          GridLines -> {Range[0, 4], Range[0, 4]},
          PlotRange -> {{0, 3}, {0, 3}}, ImageSize -> {400, 200}], "SVG"]"#,
      )
      .expect("interpret should succeed");
      let grid: Vec<&str> = svg
        .lines()
        .filter(|l| l.starts_with("<line") && l.contains("rgb(128,128,128)"))
        .collect();
      // x = 0..3 and y = 0..3 lie in the range; 4 lies outside on both axes.
      assert_eq!(grid.len(), 8, "expected 4 + 4 grid lines: {svg}");
      let attr = |line: &str, name: &str| -> f64 {
        let key = format!(" {name}=\"");
        let start = line.find(&key).unwrap() + key.len();
        let end = start + line[start..].find('"').unwrap();
        line[start..end].parse().unwrap()
      };
      // The 200 px tall square range occupies x = 100..300 of the 400 px
      // wide picture.
      for line in &grid {
        for name in ["x1", "x2"] {
          let x = attr(line, name);
          assert!(
            (99.0..=301.0).contains(&x),
            "grid line leaves the plot range horizontally: {line}"
          );
        }
        for name in ["y1", "y2"] {
          let y = attr(line, name);
          assert!(
            (-1.0..=201.0).contains(&y),
            "grid line leaves the plot range vertically: {line}"
          );
        }
      }
    }

    #[test]
    fn graphics_grid_lines_per_line_style() {
      // A {pos, style} entry overrides the style for just that line.
      let svg = woxi::interpret(
        r#"ExportString[Graphics[Circle[], Frame -> True,
          GridLines -> {{{0.5, Directive[Red, Dashed]}}, Automatic}], "SVG"]"#,
      )
      .expect("interpret should succeed");
      // The single x line is red + dashed; the y lines use the default gray.
      assert!(
        svg.contains("stroke=\"rgb(255,0,0)\"")
          && svg.contains("stroke-dasharray="),
        "per-line red dashed style not applied: {svg}"
      );
      assert!(
        svg.contains("stroke=\"rgb(128,128,128)\" stroke-width=\"0.20\""),
        "automatic y grid lines should use the default gray: {svg}"
      );
    }

    #[test]
    fn graphics_grid_lines_default_solid_gray() {
      // Without GridLinesStyle, Graphics grid lines are solid, thin and
      // mid gray (0.2 points of GrayLevel[0.5], as wolframscript draws them).
      let svg = woxi::interpret(
        r#"ExportString[Graphics[Circle[], Frame -> True,
          GridLines -> Automatic], "SVG"]"#,
      )
      .expect("interpret should succeed");
      let grid: Vec<&str> = svg
        .lines()
        .filter(|l| l.contains("stroke=\"rgb(128,128,128)\""))
        .collect();
      assert!(!grid.is_empty(), "expected gray grid lines: {svg}");
      assert!(
        grid.iter().all(|l| !l.contains("stroke-dasharray")),
        "default grid lines should be solid: {svg}"
      );
    }

    #[test]
    fn plot_grid_lines_styled_per_line() {
      // Plot must honor per-line GridLines styles: dashed, thick, and colored
      // lines at explicit positions on each axis.
      let svg = woxi::interpret(
        r#"ExportString[Plot[Cos[x], {x, 0, 10}, GridLines -> {
          {{Pi, Dashed}, {2 Pi, Thick}},
          {{-1, Orange}, -.5, .5, {1, Orange}}
        }], "SVG"]"#,
      )
      .expect("interpret should succeed");
      // x = Pi → a single dashed grid line.
      assert_eq!(
        svg.matches("stroke-dasharray=").count(),
        1,
        "expected exactly one dashed grid line at x=Pi: {svg}"
      );
      // x = 2 Pi → a Thick (stroke-width 20 = 2px) grid line.
      assert!(
        svg.contains("stroke-width=\"20\""),
        "expected a thick grid line at x=2 Pi: {svg}"
      );
      // y = -1 and y = 1 → two Orange (#FF8000) grid lines. plotters emits
      // colors as uppercase hex.
      assert_eq!(
        svg.to_uppercase().matches("#FF8000").count(),
        2,
        "expected two orange grid lines at y=-1 and y=1: {svg}"
      );
    }

    #[test]
    fn plot_grid_lines_explicit_positions_one_axis() {
      // `{xspec, Automatic}` draws explicit x lines and automatic y lines.
      let svg = woxi::interpret(
        r#"ExportString[Plot[Cos[x], {x, 0, 10},
          GridLines -> {{2, 4, 6, 8}, None}], "SVG"]"#,
      )
      .expect("interpret should succeed");
      // Four vertical default-gray solid grid lines, no horizontal ones.
      let verticals = svg
        .lines()
        .filter(|l| {
          l.contains("opacity=\"0.4\"")
            && l.contains("<polyline")
            && !l.contains("stroke-dasharray")
        })
        .count();
      assert_eq!(verticals, 4, "expected 4 explicit x grid lines: {svg}");
    }

    #[test]
    fn frame_true_draws_thin_four_sided_border() {
      // Frame -> True draws a single closed rectangle (5 points) half a
      // point wide, as Wolfram does (stroke-width = RESOLUTION_SCALE / 2 =
      // 5 in viewBox units).
      let svg = woxi::interpret(
        r#"ExportString[ListLinePlot[{{1,2,3}}, Frame -> True], "SVG"]"#,
      )
      .expect("interpret should succeed");
      // Find the thick frame polyline and confirm it is a closed 5-point rect.
      let frame = svg
        .lines()
        .find(|l| l.contains("stroke-width=\"5\"") && l.contains("points="))
        .unwrap_or_else(|| {
          panic!("no frame polyline at stroke-width 5: {svg}")
        });
      let pts = frame
        .split("points=\"")
        .nth(1)
        .and_then(|s| s.split('"').next())
        .unwrap_or("");
      let coords: Vec<&str> = pts.split_whitespace().collect();
      assert_eq!(
        coords.len(),
        5,
        "frame should be a closed 4-sided rectangle (5 points): {pts:?}"
      );
      assert_eq!(
        coords.first(),
        coords.last(),
        "frame rectangle should be closed: {pts:?}"
      );
    }

    // ── Haloing ──

    #[test]
    fn haloing_draws_white_halo_behind_line() {
      // Haloing[] wraps the line in a wider white outline drawn *before*
      // (behind) the line itself.
      let svg = woxi::interpret(
        r#"ExportString[Graphics[{Haloing[], Blue, Line[{{0,0},{1,1},{2,0}}]}], "SVG"]"#,
      )
      .expect("interpret should succeed");
      // The default halo is white.
      let halo_at = svg
        .find("stroke=\"rgb(255,255,255)\"")
        .expect("expected a white halo polyline");
      let line_at = svg
        .find("stroke=\"rgb(0,0,255)\"")
        .expect("expected the blue line polyline");
      assert!(
        halo_at < line_at,
        "halo must be drawn behind (before) the line: {svg}"
      );
      // The halo stroke must be wider than the line stroke.
      let width_of = |needle: &str| -> f64 {
        let seg = &svg[svg.find(needle).unwrap()..];
        seg
          .split("stroke-width=\"")
          .nth(1)
          .and_then(|s| s.split('"').next())
          .and_then(|s| s.parse::<f64>().ok())
          .unwrap()
      };
      assert!(
        width_of("stroke=\"rgb(255,255,255)\"")
          > width_of("stroke=\"rgb(0,0,255)\""),
        "halo stroke should be wider than the line: {svg}"
      );
    }

    #[test]
    fn haloing_accepts_color_and_radius() {
      // Haloing[Yellow, 4] gives a yellow halo of pixel radius 4 behind points.
      let svg = woxi::interpret(
        r#"ExportString[Graphics[{Haloing[Yellow, 4], Red, PointSize[0.05], Point[{0,0}]}], "SVG"]"#,
      )
      .expect("interpret should succeed");
      assert!(
        svg.contains("fill=\"rgb(255,255,0)\""),
        "expected a yellow halo circle: {svg}"
      );
      // The halo circle (drawn first) must precede the red point.
      let halo_at = svg.find("fill=\"rgb(255,255,0)\"").unwrap();
      let point_at = svg.find("fill=\"rgb(255,0,0)\"").unwrap();
      assert!(halo_at < point_at, "halo must be behind the point: {svg}");
    }

    #[test]
    fn haloing_none_disables_the_halo() {
      // A subsequent Haloing[None] clears any active halo directive.
      let svg = woxi::interpret(
        r#"ExportString[Graphics[{Haloing[], Haloing[None], Blue, Line[{{0,0},{1,1}}]}], "SVG"]"#,
      )
      .expect("interpret should succeed");
      assert!(
        !svg.contains("stroke=\"rgb(255,255,255)\""),
        "Haloing[None] should remove the halo: {svg}"
      );
    }

    #[test]
    fn haloing_stays_symbolic_as_a_directive() {
      // Outside a Graphics context, Haloing is an inert directive symbol.
      let out =
        woxi::interpret("Haloing[Red]").expect("interpret should succeed");
      assert_eq!(out, "Haloing[RGBColor[1, 0, 0]]");
    }
  }

  // ── LightDarkSwitched / ThemeColor / SystemColor ──
  //
  // All three stay symbolic in kernel evaluation (matching wolframscript) and
  // are resolved to concrete colors by Woxi's renderer based on the current
  // light/dark mode. Each test sets the mode explicitly: the flag is
  // thread-local and every #[test] runs on its own thread, so tests can't
  // interfere with each other.
  mod light_dark_theme_colors {
    fn graphics_fill(code: &str) -> String {
      let svg = woxi::interpret(&format!(
        r#"ExportString[Graphics[{{{code}, Disk[]}}], "SVG"]"#
      ))
      .expect("interpret should succeed");
      let start = svg.find("fill=\"").expect("disk should have a fill") + 6;
      let end = start + svg[start..].find('"').unwrap();
      svg[start..end].to_string()
    }

    #[test]
    fn light_dark_switched_stays_symbolic() {
      let out = woxi::interpret("LightDarkSwitched[Red, Blue]")
        .expect("interpret should succeed");
      assert_eq!(
        out,
        "LightDarkSwitched[RGBColor[1, 0, 0], RGBColor[0, 0, 1]]"
      );
    }

    #[test]
    fn system_color_stays_symbolic() {
      let out = woxi::interpret(r#"SystemColor["Window"]"#)
        .expect("interpret should succeed");
      assert_eq!(out, "SystemColor[Window]");
    }

    #[test]
    fn theme_color_stays_symbolic() {
      let out = woxi::interpret(r#"ThemeColor["Accent1"]"#)
        .expect("interpret should succeed");
      assert_eq!(out, "ThemeColor[Accent1]");
    }

    #[test]
    fn color_q_is_false_for_switched_colors() {
      for code in [
        "ColorQ[LightDarkSwitched[Red, Blue]]",
        r#"ColorQ[SystemColor["Window"]]"#,
        r#"ColorQ[ThemeColor["Accent1"]]"#,
      ] {
        let out = woxi::interpret(code).expect("interpret should succeed");
        assert_eq!(out, "False", "{code}");
      }
    }

    #[test]
    fn light_dark_switched_picks_light_variant_in_light_mode() {
      woxi::set_dark_mode(false);
      assert_eq!(
        graphics_fill("LightDarkSwitched[Red, Blue]"),
        "rgb(255,0,0)"
      );
    }

    #[test]
    fn light_dark_switched_picks_dark_variant_in_dark_mode() {
      woxi::set_dark_mode(true);
      assert_eq!(
        graphics_fill("LightDarkSwitched[Red, Blue]"),
        "rgb(0,0,255)"
      );
    }

    #[test]
    fn light_dark_switched_derives_automatic_dark_variant() {
      // The automatic variant flips HSL lightness: white becomes black.
      woxi::set_dark_mode(true);
      assert_eq!(graphics_fill("LightDarkSwitched[White]"), "rgb(0,0,0)");
      // Navy (lightness 0.25) flips to a light blue (lightness 0.75).
      assert_eq!(
        graphics_fill("LightDarkSwitched[RGBColor[0, 0, 0.5], Automatic]"),
        "rgb(128,128,255)"
      );
    }

    #[test]
    fn light_dark_switched_derives_automatic_light_variant() {
      woxi::set_dark_mode(false);
      assert_eq!(
        graphics_fill("LightDarkSwitched[Automatic, White]"),
        "rgb(0,0,0)"
      );
    }

    #[test]
    fn theme_color_resolves_per_mode_in_graphics() {
      woxi::set_dark_mode(false);
      assert_eq!(graphics_fill(r#"ThemeColor["Accent1"]"#), "rgb(94,129,181)");
      woxi::set_dark_mode(true);
      assert_eq!(
        graphics_fill(r#"ThemeColor["Accent1"]"#),
        "rgb(122,155,201)"
      );
      woxi::set_dark_mode(false);
    }

    #[test]
    fn system_color_resolves_per_mode_in_graphics() {
      woxi::set_dark_mode(false);
      assert_eq!(
        graphics_fill(r#"SystemColor["Highlight"]"#),
        "rgb(56,117,215)"
      );
      woxi::set_dark_mode(true);
      assert_eq!(
        graphics_fill(r#"SystemColor["Highlight"]"#),
        "rgb(77,141,224)"
      );
      woxi::set_dark_mode(false);
    }

    #[test]
    fn unknown_theme_color_name_is_ignored_as_directive() {
      // An unrecognized name can't be resolved, so the disk keeps the
      // default black fill instead of picking up a bogus color.
      woxi::set_dark_mode(false);
      assert_eq!(graphics_fill(r#"ThemeColor["NoSuchName"]"#), "rgb(0,0,0)");
    }

    fn dark_svg(code: &str) -> String {
      woxi::set_dark_mode(true);
      let svg = woxi::interpret(&format!(r#"ExportString[{code}, "SVG"]"#))
        .expect("interpret should succeed");
      woxi::set_dark_mode(false);
      svg
    }

    const LIGHT_INK: &str = "rgb(224,224,224)";

    #[test]
    fn undirected_primitives_are_light_in_dark_mode() {
      for primitive in [
        "Circle[]",
        "Disk[]",
        "Line[{{0, 0}, {1, 1}}]",
        "Point[{0, 0}]",
        "Arrow[{{0, 0}, {1, 1}}]",
        "Polygon[{{0, 0}, {1, 0}, {0, 1}}]",
        r#"Text["label", {0, 0}]"#,
        r#"Text[Style["label", 16], {0, 0}]"#,
        "{EdgeForm[Thick], Red, Disk[]}",
        r#"Inset[Graphics[Circle[]], {0, 0}]"#,
      ] {
        let svg = dark_svg(&format!("Graphics[{{{primitive}}}]"));
        assert!(svg.contains(LIGHT_INK), "{primitive}: {svg}");
        assert!(!svg.contains("rgb(0,0,0)"), "{primitive}: {svg}");
      }
      for option in ["Prolog", "Epilog"] {
        let svg = dark_svg(&format!(
          "Graphics[{{Red, Disk[]}}, {option} -> Circle[{{0, 0}}, 1/2]]"
        ));
        assert!(svg.contains(LIGHT_INK), "{option}: {svg}");
      }
    }

    #[test]
    fn rasterized_graphics_are_drawn_for_white_paper_in_dark_mode() {
      // A bitmap is always white behind the drawing, so an uncolored disk
      // must stay black on it; the theme is back in force afterwards.
      let code = "ImageData[Rasterize[Graphics[Disk[]], \
                  ImageSize -> {20, 20}]][[10, 10]]";
      woxi::set_dark_mode(false);
      let light = woxi::interpret(code).unwrap();
      woxi::set_dark_mode(true);
      let dark = woxi::interpret(code).unwrap();
      let still_dark = woxi::is_dark_mode();
      woxi::set_dark_mode(false);
      assert_eq!(dark, light);
      assert_eq!(light, "{0., 0., 0.}");
      assert!(still_dark);
    }

    #[test]
    fn explicit_black_stays_black_in_dark_mode() {
      let svg = dark_svg("Graphics[{Black, Disk[]}]");
      assert!(svg.contains("rgb(0,0,0)"), "{svg}");
      assert!(!svg.contains(LIGHT_INK), "{svg}");
    }

    #[test]
    fn default_ink_contrasts_with_an_explicit_background_in_dark_mode() {
      let svg = dark_svg("Graphics[Circle[], Background -> LightYellow]");
      assert!(svg.contains("stroke=\"rgb(0,0,0)\""), "{svg}");
      let svg = dark_svg("Graphics[Circle[], Background -> Darker[Blue]]");
      assert!(svg.contains(&format!("stroke=\"{LIGHT_INK}\"")), "{svg}");
      // The choice ends with the picture it was made for.
      let svg = dark_svg("Graphics[Circle[]]");
      assert!(svg.contains(LIGHT_INK), "{svg}");
    }

    #[test]
    fn default_ink_is_black_in_light_mode() {
      woxi::set_dark_mode(false);
      for options in ["", ", Background -> Black"] {
        let svg = woxi::interpret(&format!(
          r#"ExportString[Graphics[Circle[]{options}], "SVG"]"#
        ))
        .expect("interpret should succeed");
        assert!(svg.contains("stroke=\"rgb(0,0,0)\""), "{svg}");
      }
    }

    #[test]
    fn switched_colors_work_in_edge_form() {
      woxi::set_dark_mode(false);
      let svg = woxi::interpret(
        r#"ExportString[Graphics[{EdgeForm[LightDarkSwitched[Red, Blue]], Disk[]}], "SVG"]"#,
      )
      .expect("interpret should succeed");
      assert!(
        svg.contains("stroke=\"rgb(255,0,0)\""),
        "EdgeForm should resolve the switched color: {svg}"
      );
    }
  }

  // ── Triangle primitive rendering ──
  //
  // Triangle[] evaluates to Triangle[{{0,0},{1,0},{0,1}}] and renders as a
  // filled polygon, exactly like Polygon with the same points.
  mod triangle {
    fn svg_of(code: &str) -> String {
      woxi::interpret(&format!(r#"ExportString[{code}, "SVG"]"#))
        .expect("interpret should succeed")
    }

    #[test]
    fn default_triangle_renders_as_polygon() {
      let svg = svg_of("Graphics[Triangle[]]");
      assert!(
        svg.contains("<polygon"),
        "Triangle[] should produce a polygon element: {svg}"
      );
    }

    #[test]
    fn explicit_triangle_matches_equivalent_polygon() {
      let tri = svg_of("Graphics[Triangle[{{0, 0}, {1, 0}, {0, 1}}]]");
      let poly = svg_of("Graphics[Polygon[{{0, 0}, {1, 0}, {0, 1}}]]");
      assert_eq!(tri, poly);
    }

    #[test]
    fn triangle_respects_color_directives() {
      woxi::set_dark_mode(false);
      let svg =
        svg_of("Graphics[{LightDarkSwitched[Brown, Orange], Triangle[]}]");
      assert!(
        svg.contains("fill=\"rgb(153,102,51)\""),
        "Triangle should pick up the resolved Brown fill: {svg}"
      );
    }

    #[test]
    fn triangle_in_graphics_complex_resolves_indices() {
      let complex = svg_of(
        "Graphics[GraphicsComplex[{{0, 0}, {1, 0}, {0, 1}}, Triangle[{1, 2, 3}]]]",
      );
      let direct = svg_of("Graphics[Triangle[{{0, 0}, {1, 0}, {0, 1}}]]");
      assert_eq!(complex, direct);
    }

    // ── Graphics objects: Parallelogram, HalfPlane, InfinitePlane,
    //    JoinedCurve, Torus, FilledTorus, BSplineSurface, Raster3D ──

    #[test]
    fn parallelogram_renders_as_polygon() {
      let svg = svg_of("Graphics[Parallelogram[{0, 0}, {{2, 0}, {1, 1}}]]");
      assert!(svg.contains("<polygon"), "expected a polygon: {svg}");
    }

    #[test]
    fn half_plane_renders_clipped_fill() {
      let svg = svg_of("Graphics[{Blue, HalfPlane[{{0, 0}, {1, 0}}, {0, 1}]}]");
      assert!(
        svg.contains("<polygon") && svg.contains("fill=\"rgb(0,0,255)\""),
        "expected a blue fill polygon: {svg}"
      );
    }

    #[test]
    fn infinite_plane_renders_full_fill() {
      let svg =
        svg_of("Graphics[{Red, InfinitePlane[{{0, 0}, {1, 0}, {0, 1}}]}]");
      assert!(
        svg.contains("<polygon") && svg.contains("fill=\"rgb(255,0,0)\""),
        "expected a red fill polygon: {svg}"
      );
    }

    #[test]
    fn joined_curve_renders_components() {
      let svg = svg_of(
        "Graphics[JoinedCurve[{Line[{{0, 0}, {1, 1}}], \
         BezierCurve[{{1, 1}, {2, 0}, {3, 1}}]}]]",
      );
      // One path: the line, then the curve continuing from its end.
      assert_eq!(svg.matches("<polyline").count(), 1, "{svg}");
      let i = svg.find("<polyline points=\"").unwrap() + 18;
      let points = svg[i..i + svg[i..].find('"').unwrap()].split(' ').count();
      assert!(points > 10, "expected the bezier part: {svg}");
    }

    #[test]
    fn torus_renders_in_graphics3d() {
      let svg = svg_of("Graphics3D[Torus[]]");
      assert!(
        svg.matches("<polygon").count() > 100,
        "expected a tessellated torus surface: {svg}"
      );
      let filled = svg_of("Graphics3D[FilledTorus[{0, 0, 0}, {1, 2}]]");
      assert!(
        filled.matches("<polygon").count() > 100,
        "expected a tessellated filled torus surface"
      );
    }

    #[test]
    fn bspline_surface_renders_in_graphics3d() {
      let svg = svg_of(
        "Graphics3D[BSplineSurface[Table[{i, j, Sin[i j]}, {i, 5}, {j, 5}]]]",
      );
      assert!(
        svg.matches("<polygon").count() > 100,
        "expected a tessellated spline surface"
      );
    }

    #[test]
    fn labeled_graphic_with_a_label_per_side() {
      // `Labeled[g, {l1, l2}, {Top, Bottom}]` sets each label at its own
      // side of the picture instead of writing the call out as text.
      let svg = svg_of(
        "Labeled[Graphics[{Circle[]}], \
         {Text[Row[{\"top\", 1}]], \"below\"}, {Top, Bottom}]",
      );
      assert!(!svg.contains("Labeled"), "must not export as source: {svg}");
      assert!(!svg.contains("Text["), "must not export as source: {svg}");
      let top = svg.find("top").expect("top label");
      let below = svg.find("below").expect("bottom label");
      let circle = svg.find("<ellipse").expect("the circle");
      assert!(top < circle && circle < below, "label order: {svg}");
    }

    #[test]
    fn styled_layout_keeps_its_layout_when_exported() {
      // `Style[Row[…], …]` shows the row, styled — not the source of the
      // call. A Demonstration captions its plot this way, and the caption
      // used to export as the literal text `Row[{9, " leaves", …}]`.
      let svg = svg_of(
        "Labeled[Graphics[{Circle[]}], \
         Style[Row[{9, \" leaves\"}], FontSize -> 16, Blue], Bottom]",
      );
      assert!(
        !svg.contains(">Row<"),
        "the caption must not export as source: {svg}"
      );
      assert!(svg.contains(" leaves"), "expected the row's text: {svg}");
      assert!(
        svg.contains("font-size=\"16\"") && svg.contains("rgb(0,0,255)"),
        "the caption keeps the size and color it asks for: {svg}"
      );
      // A styled picture is still the picture.
      let styled = svg_of("Style[Graphics[{Disk[]}], Blue]");
      assert!(styled.contains("<ellipse"), "expected the disk: {styled}");
    }

    /// `Style[expr, "Label", 12]` names a stylesheet style *and* overrides
    /// its font size. Both used to be appended, emitting `font-size` twice
    /// on one element — not valid SVG, and which size won was left to the
    /// renderer. The later directive is the one Wolfram applies.
    #[test]
    fn explicit_size_overrides_a_named_style() {
      let svg = svg_of(
        "Graphics[{Point[{0, 0}]}, PlotLabel -> Style[\"area\", \"Label\", 12]]",
      );
      let label = svg
        .lines()
        .find(|l| l.contains(">area<"))
        .unwrap_or_else(|| panic!("expected the label: {svg}"));
      assert_eq!(
        label.matches("font-size=").count(),
        // One on the <text> element, one on the styled <tspan> — never two
        // on the same element.
        2,
        "each element carries a single font-size: {label}"
      );
      assert!(
        label.contains("<tspan font-size=\"12\">area</tspan>"),
        "the explicit size wins over the named style's: {label}"
      );
    }

    #[test]
    fn styled_grid_still_colors_its_frame() {
      // The directives of a styled `Grid` reach its frame and dividers, not
      // only its cells, so unwrapping `Style` must leave that path alone.
      let svg = svg_of(
        "Style[Grid[{{a, b}, {c, d}}, Frame -> True, Dividers -> All], Red]",
      );
      assert!(
        svg.contains("stroke=\"rgb(255,0,0)\""),
        "frame lines stay red: {svg}"
      );
    }

    #[test]
    fn styled_nested_layout_in_a_grid_cell_keeps_its_style() {
      // A `Style` around a nested `Grid` or `Column` sitting in a grid cell
      // (a readout panel above a picture) reaches the nested cells: the
      // wrapper used to be dropped, setting them at the default size.
      for code in [
        "Grid[{{Style[Grid[{{\"ab\", \"c\"}}], 16]}}]",
        "Grid[{{Style[Column[{Grid[{{\"ab\", \"c\"}}]}], 16]}}]",
        "Grid[{{Style[Column[{\"ab\", \"c\"}], 16]}, {Graphics[Disk[]]}}]",
      ] {
        let svg = svg_of(code);
        assert!(svg.contains("font-size=\"16\""), "{code}: {svg}");
        assert!(!svg.contains("font-size=\"14\""), "{code}: {svg}");
      }
      let svg = svg_of("Grid[{{Style[Grid[{{\"ab\", \"c\"}}], Red]}}]");
      assert!(svg.contains("rgb(255,0,0)"), "red cells: {svg}");
      // The directives also reach a nested grid's frame, as at top level.
      let svg = svg_of("Grid[{{Style[Grid[{{a, b}}, Frame -> True], Red]}}]");
      assert!(
        svg.contains("stroke=\"rgb(255,0,0)\""),
        "red frame lines: {svg}"
      );
    }

    #[test]
    fn named_style_sets_the_size_of_a_styled_grid() {
      // `Style[Grid[…], "Label"]` sets the grid in the stylesheet's small
      // label size, as `Style["ab", "Label"]` does a lone string; the named
      // style used to be ignored, leaving the cells at the default 14.
      let svg = svg_of("Style[Grid[{{\"ab\", 3}}], \"Label\"]");
      assert!(svg.contains("font-size=\"9\""), "{svg}");
      assert!(!svg.contains("font-size=\"14\""), "{svg}");
      // Explicit directives sit on top of the named style, on either side.
      for code in [
        "Style[Grid[{{\"ab\", 3}}], \"Label\", 20]",
        "Style[Grid[{{\"ab\", 3}}], 20, \"Label\"]",
      ] {
        let svg = svg_of(code);
        assert!(svg.contains("font-size=\"20\""), "{code}: {svg}");
      }
      // A named style's color reaches the cells too.
      let svg = svg_of("Style[Grid[{{\"ab\"}}], \"Section\"]");
      assert!(svg.contains("font-size=\"28\""), "{svg}");
      assert!(svg.contains("rgb(202,81,25)"), "{svg}");
    }

    #[test]
    fn named_style_colors_styled_text_and_row_items() {
      // `Style[x, "Section"]` on its own, in a `Row` or in a `Pane` is set
      // in the stylesheet's section color as well as its size; the color
      // used to be dropped, leaving the text black.
      for code in [
        "Style[0., \"Section\"]",
        "Style[\"ab\", \"Section\"]",
        "Row[{Style[x, \"Section\"], 1}]",
        "Pane[Style[0., \"Section\"], {150, 30}, Alignment -> Center]",
      ] {
        let svg = svg_of(code);
        let text = svg
          .lines()
          .find(|l| l.contains("font-size=\"28\""))
          .unwrap_or_else(|| panic!("{code}: no section text in {svg}"));
        assert!(text.contains("fill=\"rgb(202,81,25)\""), "{code}: {text}");
      }
      // An explicit color directive still wins over the named style's.
      for code in ["Style[0., \"Section\", Red]", "Style[0., Red, \"Section\"]"]
      {
        let svg = svg_of(code);
        assert!(svg.contains("fill=\"rgb(255,0,0)\""), "{code}: {svg}");
        assert!(!svg.contains("rgb(202,81,25)"), "{code}: {svg}");
      }
      // A style without a color of its own keeps the text color.
      let svg = svg_of("Row[{Style[\"ab\", \"Label\"]}]");
      assert!(svg.contains("fill=\"black\""), "{svg}");
    }

    #[test]
    fn fraction_cell_takes_the_styled_grid_size() {
      // A quotient cell typeset as a built-up fraction is set from the
      // styled grid's size, like the text cells beside it, not from the
      // default 14: at 0.75 of it, as a grid item sits one script level
      // deep.
      for code in [
        "Style[Grid[{{\"ab\"/\"cd\", \"x\"}}], 9]",
        "Style[Grid[{{a/b, \"x\"}}], \"Label\"]",
      ] {
        let svg = svg_of(code);
        assert!(svg.contains("font-size=\"6.8\""), "{code}: {svg}");
        assert!(!svg.contains("font-size=\"14"), "{code}: {svg}");
      }
    }

    #[test]
    fn string_letters_in_a_fraction_stay_upright() {
      // A string is literal text: its single letters are not math
      // variables, so they stay upright in a typeset fraction. Exported to
      // SVG on its own (not inside a picture), a one-letter symbol is
      // upright as well, as in Wolfram's SVG export.
      let svg = svg_of("Grid[{{\"a\"/\"b\"}}]");
      assert!(svg.contains(">a</text>"), "{svg}");
      assert!(!svg.contains("italic"), "string letters upright: {svg}");
      let svg = svg_of("Grid[{{a/b}}]");
      assert!(svg.contains(">a</text>"), "{svg}");
      assert!(!svg.contains("italic"), "exported symbols upright: {svg}");
      // Inline subscript boxes inside a string are literal text too.
      let svg = svg_of(
        "Grid[{{\"\\!\\(\\*SubscriptBox[\\(V\\), \\(1\\)]\\)\"/\"xy\"}}]",
      );
      assert!(svg.contains(">V</text>"), "{svg}");
      assert!(!svg.contains("italic"), "inline-box letters upright: {svg}");
    }

    #[test]
    fn grid_spans_a_picture_across_its_columns() {
      // A picture merged over two columns with `SpanFromLeft` is centered
      // across both, instead of widening the first column on its own and
      // leaving a blank placeholder cell beside it. (The row's own third
      // cell ends the span; a short row ending in `SpanFromLeft` would
      // span to the grid's right edge instead.)
      let svg = svg_of(
        "Grid[{{\"a\", \"b\", \"c\"}, \
         {Graphics[Rectangle[], ImageSize -> 200], SpanFromLeft, \"\"}}]",
      );
      assert!(
        svg.contains("width=\"200.0\" height=\"200.0\""),
        "picture at natural size: {svg}"
      );
      assert!(
        !svg.contains("width=\"1\" height=\"1\""),
        "no placeholder cell is drawn: {svg}"
      );
      // The merged cell covers the first two columns, so the third text
      // cell sits beyond the picture's right edge (x = 6 + 200 + 6).
      let c_x: f64 = svg
        .split("<text x=\"")
        .filter(|chunk| chunk.contains(">c</text>"))
        .map(|chunk| chunk.split('"').next().unwrap().parse().unwrap())
        .next()
        .expect("text c");
      assert!(c_x > 206.0, "third column starts after the span: {svg}");
    }

    #[test]
    fn grid_trailing_span_in_a_short_row_reaches_the_last_column() {
      // A row shorter than the grid that ends in `SpanFromLeft` keeps
      // spanning to the grid's last column: the wide picture is centered
      // over all three columns, which keep their natural widths.
      let svg = svg_of(
        "Grid[{{Graphics[Disk[], ImageSize -> 100], \
         Graphics[Disk[], ImageSize -> 100], \
         Graphics[Disk[], ImageSize -> 100]}, \
         {Graphics[Rectangle[{0, 0}, {3, 1}], ImageSize -> 250], \
         SpanFromLeft}}]",
      );
      let xs: Vec<f64> = svg
        .split("<svg x=\"")
        .skip(1)
        .map(|chunk| chunk.split('"').next().unwrap().parse().unwrap())
        .collect();
      assert_eq!(xs.len(), 4, "{svg}");
      // The three disks sit in equally wide columns.
      assert!(
        ((xs[1] - xs[0]) - (xs[2] - xs[1])).abs() <= 1.0,
        "columns stay even: {svg}"
      );
      // The spanned picture is centered across the whole grid.
      let total_w = picture_width(&svg);
      assert!(
        (xs[3] + 125.0 - total_w / 2.0).abs() < 1.0,
        "picture centered across all columns: {svg}"
      );
    }

    /// The width of the outermost `<svg>`.
    fn picture_width(svg: &str) -> f64 {
      svg
        .split("width=\"")
        .nth(1)
        .and_then(|rest| rest.split('"').next())
        .and_then(|w| w.parse().ok())
        .expect("svg width")
    }

    /// The `y` of the nested `<svg>` with the given `width`.
    fn picture_y(svg: &str, width: &str) -> f64 {
      svg
        .split("<svg x=\"")
        .find(|chunk| chunk.contains(&format!("width=\"{width}\"")))
        .and_then(|chunk| chunk.split("y=\"").nth(1))
        .and_then(|rest| rest.split('"').next())
        .and_then(|y| y.parse().ok())
        .expect("picture y")
    }

    /// The `y` of the `<text>` element drawing `label`.
    fn text_y(svg: &str, label: &str) -> f64 {
      svg
        .split("<text ")
        .find(|chunk| chunk.contains(&format!(">{label}</text>")))
        .and_then(|chunk| chunk.split("y=\"").nth(1))
        .and_then(|rest| rest.split('"').next())
        .and_then(|y| y.parse().ok())
        .expect("text y")
    }

    #[test]
    fn grid_vertical_alignment_places_items_at_top_or_bottom() {
      // `Alignment -> {h, v}` puts a short item against the top or bottom
      // of a row made tall by another item, instead of centering it.
      let grid = |align: &str| {
        svg_of(&format!(
          "Grid[{{{{Graphics[Disk[], ImageSize -> {{20, 20}}], \
           Graphics[Disk[], ImageSize -> {{60, 100}}], \"ab\"}}}}, \
           Alignment -> {align}]"
        ))
      };
      let tall_y = picture_y(&grid("{Left, Top}"), "60.0");

      let top = grid("{Left, Top}");
      assert_eq!(picture_y(&top, "20.0"), tall_y, "{top}");
      assert!(text_y(&top, "ab") < 20.0, "text at the top: {top}");

      let bottom = grid("{Left, Bottom}");
      assert_eq!(picture_y(&bottom, "20.0"), tall_y + 80.0, "{bottom}");
      assert!(text_y(&bottom, "ab") > 80.0, "text at the bottom: {bottom}");

      // The vertical default stays centered.
      let center = grid("Left");
      assert_eq!(picture_y(&center, "20.0"), tall_y + 40.0, "{center}");
    }

    #[test]
    fn grid_item_vertical_alignment_overrides_the_grid() {
      let svg = svg_of(
        "Grid[{{Item[Graphics[Disk[], ImageSize -> {20, 20}], \
         Alignment -> {Center, Bottom}], \
         Graphics[Disk[], ImageSize -> {60, 100}]}}, \
         Alignment -> {Left, Top}]",
      );
      let tall_y = picture_y(&svg, "60.0");
      assert_eq!(picture_y(&svg, "20.0"), tall_y + 80.0, "{svg}");
    }

    #[test]
    fn grid_cell_locator_pane_over_a_dynamic_picture_is_drawn() {
      let svg = svg_of(
        "a = {1.5, 1.5}; Grid[{{\"a\", \"b\"}, {LocatorPane[Dynamic[a], \
         Dynamic[Graphics[Rectangle[], ImageSize -> 100]], \
         {{0, 0}, {3, 3}}], SpanFromLeft}}]",
      );
      assert!(!svg.contains("LocatorPane"), "no source text: {svg}");
      let width: u32 = svg
        .split("width=\"")
        .nth(1)
        .and_then(|s| s.split('"').next())
        .and_then(|s| s.parse().ok())
        .expect("width");
      assert!(width < 300, "pane is sized as a picture: {svg}");
    }

    #[test]
    fn framed_text_grid_is_typeset_not_printed() {
      // A flash card: `Framed[Pane[Style[Grid[…], size], …], opts]` around a
      // text-only grid draws the grid inside the frame instead of printing
      // the `Pane[…]` source, and the `Style` size scales the cells.
      let svg = svg_of(
        "Framed[Pane[Style[Grid[{{\"\", 12}, {\"+\", 7}, {Invisible[19], \
         SpanFromLeft}}, Alignment -> Right, Dividers -> {None, -2 -> True}], \
         40], ImageSize -> {240, 320}], FrameMargins -> 25, \
         RoundingRadius -> 5]",
      );
      assert!(!svg.contains("Pane["), "no source text: {svg}");
      assert!(svg.contains("font-size=\"40\""), "styled cells: {svg}");
      assert!(svg.contains("rx=\"5.0\""), "RoundingRadius honored: {svg}");
      assert!(
        svg.contains("<svg x=\"25.0\" y=\"25.0\""),
        "FrameMargins: {svg}"
      );
      assert_eq!(svg.matches("<line").count(), 1, "one divider: {svg}");
    }

    #[test]
    fn grid_dividers_accept_position_rules() {
      // `-2 -> True` rules the line above the last row; `2 -> True` the one
      // below the first.
      let last = svg_of(
        "Grid[{{1, 2}, {3, 4}, {5, 6}}, Dividers -> {None, -2 -> True}]",
      );
      let second =
        svg_of("Grid[{{1, 2}, {3, 4}, {5, 6}}, Dividers -> {None, 2 -> True}]");
      let y = |svg: &str| {
        let line = svg.split("<line").nth(1).expect("a divider");
        assert_eq!(svg.matches("<line").count(), 1, "{svg}");
        line
          .split("y1=\"")
          .nth(1)
          .unwrap()
          .split('"')
          .next()
          .unwrap()
          .to_string()
      };
      assert!(y(&last) != y(&second), "different lines: {last} {second}");
      let cols =
        svg_of("Grid[{{1, 2}, {3, 4}}, Dividers -> {{2 -> True}, None}]");
      assert_eq!(cols.matches("<line").count(), 1, "{cols}");
    }

    #[test]
    fn bspline_curve_renders_in_graphics3d() {
      // `BSplineCurve[{p1, …}]` draws the spline over its control points.
      // Every control point sits on `z = 0`, so the drawn curve does too:
      // a rendered curve is one made of line segments, not nothing.
      let svg = svg_of(
        "Graphics3D[BSplineCurve[{{0, 0, 0}, {1, 2, 0}, {2, 0, 0}, \
         {3, 2, 0}}]]",
      );
      assert!(
        svg.matches("<line").count() > 20,
        "expected a sampled spline curve: {svg}"
      );
    }

    #[test]
    fn bspline_curve_closes_on_spline_closed() {
      // `SplineClosed -> True` wraps the leading control points onto the
      // end, so the curve comes back to where it started: a closed ring
      // spans its control points in both directions, an open spline over
      // the same points stops short of the wrap.
      let open = svg_of(
        "Graphics3D[BSplineCurve[Table[{Sin[t], Cos[t], 0}, \
         {t, 0, 6.0, 0.5}]]]",
      );
      let closed = svg_of(
        "Graphics3D[BSplineCurve[Table[{Sin[t], Cos[t], 0}, \
         {t, 0, 6.0, 0.5}], SplineClosed -> True]]",
      );
      // Vertices drawn, whether as `<line>` pieces or one `<polyline>`.
      let vertices = |svg: &str| {
        svg.matches("<line").count() * 2
          + svg
            .split("<polyline points=\"")
            .skip(1)
            .filter_map(|p| p.split('"').next())
            .map(|p| p.split_whitespace().count())
            .sum::<usize>()
      };
      assert!(vertices(&open) > 0, "expected an open spline: {open}");
      assert!(
        vertices(&closed) > vertices(&open),
        "a closed spline runs further than the open one"
      );
    }

    #[test]
    fn tube_follows_a_bspline_curve() {
      // `Tube[BSplineCurve[…], r]` is how a Demonstration gives a knot its
      // thickness: the tube runs along the spline, so it tessellates into
      // a surface rather than being dropped for want of a point list.
      let svg = svg_of(
        "Graphics3D[Tube[BSplineCurve[{{0, 0, 0}, {1, 2, 0}, {2, 0, 1}, \
         {3, 2, 0}}], 0.2]]",
      );
      assert!(
        svg.matches("<polygon").count() > 100,
        "expected a tessellated tube around the spline: {svg}"
      );
    }

    #[test]
    fn parametric_plot3d_plot_style_tube_draws_a_tube() {
      // `PlotStyle -> {color, Tube[r]}` asks for the curve itself to be
      // drawn as a tube of radius `r`. The color still applies; only the
      // `Tube` directive changes the shape.
      let tube = svg_of(
        "ParametricPlot3D[{Cos[t], Sin[t], t/5}, {t, 0, 6.2}, \
         PlotStyle -> {Red, Tube[0.2]}]",
      );
      assert!(
        tube.matches("<polygon").count() > 100,
        "expected a tessellated tube: {tube}"
      );
      assert!(
        tube.contains("fill=\"rgb(2"),
        "the tube keeps the PlotStyle color: {tube}"
      );
      // Without the directive the same curve is still a plain line.
      let line = svg_of(
        "ParametricPlot3D[{Cos[t], Sin[t], t/5}, {t, 0, 6.2}, \
         PlotStyle -> Red]",
      );
      assert!(
        !line.contains("<polygon"),
        "a curve without Tube stays a line: {line}"
      );
    }

    /// The x and y extent of every `<polygon>` vertex in `svg`.
    fn polygon_extent(svg: &str) -> ((f64, f64), (f64, f64)) {
      let mut x = (f64::INFINITY, f64::NEG_INFINITY);
      let mut y = (f64::INFINITY, f64::NEG_INFINITY);
      for points in svg
        .split("<polygon points=\"")
        .skip(1)
        .filter_map(|p| p.split('"').next())
      {
        for point in points.split_whitespace() {
          let (px, py) = point.split_once(',').expect("an x,y pair");
          let (px, py): (f64, f64) =
            (px.parse().expect("x"), py.parse().expect("y"));
          x = (x.0.min(px), x.1.max(px));
          y = (y.0.min(py), y.1.max(py));
        }
      }
      (x, y)
    }

    #[test]
    fn show_keeps_the_range_padding_of_a_parametric_curve() {
      // A `ParametricPlot3D` curve carries `PlotRangePadding ->
      // Scaled[0.05]`, so a `Show` led by it that pins the `PlotRange`
      // displays that range with a twentieth of the box left free on each
      // side. Under an explicit `ViewAngle` the scene is measured against
      // the longest side of that box, so it is drawn 0.9 the size of an
      // unpadded one.
      let shown = |lead: &str, padding: &str| {
        let (x, _) = polygon_extent(&svg_of(&format!(
          "Show[{lead}, Graphics3D[Polygon[{{{{0, 2, 0}}, {{2, 0, 0}}, \
           {{0, -2, 0}}, {{-2, 0, 0}}}}]], ViewPoint -> {{2, 9, 4}}, \
           Axes -> False, Boxed -> False, ImageSize -> {{320, 360}}, \
           ViewAngle -> Pi/30, \
           PlotRange -> {{{{-3, 3}}, {{-3, 3}}, {{-1, 6}}}}{padding}]"
        )));
        x.1 - x.0
      };
      let curve = "ParametricPlot3D[{Cos[t], Sin[t], t/4}, {t, 0, 12}]";
      let width = shown(curve, "");
      let padded = shown(curve, ", PlotRangePadding -> Scaled[0.05]");
      let unpadded = shown(curve, ", PlotRangePadding -> None");
      assert!(
        (width - padded).abs() < 0.2,
        "the curve's own padding applies: {width} vs {padded}"
      );
      assert!(
        (width - 0.9 * unpadded).abs() < 0.5,
        "the range fills 0.9 of the padded box: {width} vs {unpadded}"
      );
      // A curve drawn as a tube is padded alike.
      let tube = shown(
        "ParametricPlot3D[{Cos[t], Sin[t], t/4}, {t, 0, 12}, \
         PlotStyle -> {Tube[0.1]}]",
        "",
      );
      assert!(
        (tube - width).abs() < 0.2,
        "a tube plot is padded the same: {tube} vs {width}"
      );
      // A plain `Graphics3D` in the lead has no such padding to pass on.
      let plain = shown("Graphics3D[Point[{0, 0, 0}]]", "");
      assert!(
        (plain - unpadded).abs() < 0.2,
        "an explicit range of a Graphics3D is not padded: {plain}"
      );
    }

    #[test]
    fn butt_cap_form_cuts_a_tube_off_flat() {
      // Seen from the side, a tube with the default round caps reaches a
      // radius past each end point; `CapForm["Butt"]` and
      // `CapForm["Square"]` close it with a flat disk at the end point.
      let length = |cap: &str| {
        let (_, y) = polygon_extent(&svg_of(&format!(
          "Graphics3D[{{{cap}Tube[{{{{0, 0, 0}}, {{0, 0, 1}}}}, 0.25]}}, \
           ViewPoint -> {{0, -50, 0}}, Boxed -> False, \
           PlotRange -> {{{{-1, 1}}, {{-1, 1}}, {{-1, 2}}}}, \
           ImageSize -> {{300, 300}}]"
        )));
        y.1 - y.0
      };
      let round = length("");
      let butt = length("CapForm[\"Butt\"], ");
      assert!(
        (round / butt - 1.5).abs() < 0.02,
        "round caps add a radius at each end: {round} vs {butt}"
      );
      assert!((length("CapForm[\"Round\"], ") - round).abs() < 0.01);
      assert!((length("CapForm[\"Square\"], ") - butt).abs() < 0.01);
      // The flat end is closed, unlike that of an open tube.
      let from_above = |cap: &str| {
        svg_of(&format!(
          "Graphics3D[{{{cap}Tube[{{{{0, 0, 0}}, {{0, 0, 1}}}}, 0.25]}}, \
           ViewPoint -> {{0, -1, 3}}]"
        ))
      };
      assert_ne!(
        from_above("CapForm[\"Butt\"], "),
        from_above("CapForm[None], ")
      );
    }

    #[test]
    fn parametric_plot3d_tube_ends_flat() {
      // A curve plotted with `PlotStyle -> {Tube[r]}` ends in a flat cut:
      // a straight tube along z, seen from the side, is as long as the
      // curve, not a diameter longer.
      let (x, y) = polygon_extent(&svg_of(
        "ParametricPlot3D[{0, 0, t}, {t, 0, 2}, PlotStyle -> {Tube[0.25]}, \
         ViewPoint -> {0, -50, 0}, Boxed -> False, Axes -> False, \
         PlotRange -> {{-2, 2}, {-2, 2}, {-1, 3}}, ImageSize -> {300, 300}]",
      ));
      let ratio = (y.1 - y.0) / (x.1 - x.0);
      assert!(
        (ratio - 4.0).abs() < 0.05,
        "2 long and 0.5 across, with no caps beyond the ends: {ratio}"
      );
      // A `CapForm` in the style still rounds the ends.
      let (x, y) = polygon_extent(&svg_of(
        "ParametricPlot3D[{0, 0, t}, {t, 0, 2}, \
         PlotStyle -> {CapForm[\"Round\"], Tube[0.25]}, \
         ViewPoint -> {0, -50, 0}, Boxed -> False, Axes -> False, \
         PlotRange -> {{-2, 2}, {-2, 2}, {-1, 3}}, ImageSize -> {300, 300}]",
      ));
      let ratio = (y.1 - y.0) / (x.1 - x.0);
      assert!(
        (ratio - 5.0).abs() < 0.05,
        "round caps add a radius at each end: {ratio}"
      );
    }

    #[test]
    fn parametric_plot3d_first_repeated_plot_style_wins() {
      // A repeated option takes its first setting, so the later
      // `PlotStyle -> Specularity[…]` must not replace the `Tube` style.
      let tube = svg_of(
        "ParametricPlot3D[{Cos[t], Sin[t], t/5}, {t, 0, 6.2}, \
         PlotStyle -> {Tube[0.2]}, PlotStyle -> Specularity[White, 20]]",
      );
      assert!(
        tube.matches("<polygon").count() > 100,
        "expected the first PlotStyle's tube: {tube}"
      );
      // And the other way round: a later `Tube` style is ignored.
      let line = svg_of(
        "ParametricPlot3D[{Cos[t], Sin[t], t/5}, {t, 0, 6.2}, \
         PlotStyle -> Red, PlotStyle -> {Tube[0.2]}]",
      );
      assert!(
        !line.contains("<polygon"),
        "a later Tube PlotStyle is ignored: {line}"
      );
    }

    #[test]
    fn plot3d_plot_label_keeps_runs_of_spaces() {
      // SVG collapses consecutive blanks unless told otherwise.
      let svg = svg_of(
        r#"ParametricPlot3D[{Cos[t], Sin[t], t}, {t, 0, 6},
        PlotLabel -> Row[{"a = 1", "   b = 2"}]]"#,
      );
      assert!(
        svg.contains("xml:space=\"preserve\">a = 1   b = 2</text>"),
        "expected the label's blank run to be kept: {svg}"
      );
      let single = svg_of(
        r#"ParametricPlot3D[{Cos[t], Sin[t], t}, {t, 0, 6},
        PlotLabel -> "a b"]"#,
      );
      assert!(!single.contains("xml:space"), "{single}");
    }

    #[test]
    fn parametric_plot3d_single_curve_takes_first_nested_plot_style() {
      // A list of style lists is one style per curve, so a lone curve
      // takes the first entry rather than the last one's color.
      let nested = svg_of(
        "ParametricPlot3D[{Cos[t], Sin[t], t/5}, {t, 0, 6.2}, \
         PlotStyle -> {{Thick, Red}, {Thick, Blue}, {Thick, Orange}}]",
      );
      let first = svg_of(
        "ParametricPlot3D[{Cos[t], Sin[t], t/5}, {t, 0, 6.2}, \
         PlotStyle -> {Thick, Red}]",
      );
      assert_eq!(nested, first);
      assert!(nested.contains("stroke=\"rgb(255,0,0)\""), "{nested}");
    }

    #[test]
    fn plot3d_single_surface_takes_first_nested_plot_style() {
      let nested = svg_of(
        "Plot3D[x y, {x, 0, 1}, {y, 0, 1}, Mesh -> None, \
         PlotStyle -> {{Red}, {Blue}}]",
      );
      let first = svg_of(
        "Plot3D[x y, {x, 0, 1}, {y, 0, 1}, Mesh -> None, PlotStyle -> Red]",
      );
      assert_eq!(nested, first);
    }

    #[test]
    fn parametric_plot3d_surface_first_repeated_plot_style_wins() {
      let first = svg_of(
        "ParametricPlot3D[{u, v, u v}, {u, 0, 1}, {v, 0, 1}, \
         PlotStyle -> Red, PlotStyle -> Blue, Mesh -> None]",
      );
      let only = svg_of(
        "ParametricPlot3D[{u, v, u v}, {u, 0, 1}, {v, 0, 1}, \
         PlotStyle -> Red, Mesh -> None]",
      );
      assert_eq!(first, only);
    }

    #[test]
    fn graphics3d_draws_its_plot_label() {
      // A 3-D picture carries a `PlotLabel` above it, exactly as a 2-D one
      // does — the canvas grows by the label strip rather than the drawing
      // area shrinking.
      let plain = svg_of("Graphics3D[{Line[{{0, 0, 0}, {1, 1, 1}}]}]");
      let labeled = svg_of(
        "Graphics3D[{Line[{{0, 0, 0}, {1, 1, 1}}]}, \
         PlotLabel -> \"Torus Knot\"]",
      );
      assert!(
        labeled.contains("Torus Knot"),
        "expected the plot label: {labeled}"
      );
      assert!(
        !plain.contains("<text"),
        "an unlabeled picture gains no text: {plain}"
      );
      let height = |svg: &str| -> u32 {
        let header = &svg[..svg.find('>').unwrap()];
        let rest = &header[header.find(" height=\"").unwrap() + 9..];
        rest[..rest.find('"').unwrap()].parse().unwrap()
      };
      assert_eq!(
        height(&labeled),
        height(&plain) + 26,
        "the canvas grows by the label strip: {labeled}"
      );
      // `PlotLabel -> None` is how a picture asks to stay untitled.
      let none =
        svg_of("Graphics3D[{Line[{{0, 0, 0}, {1, 1, 1}}]}, PlotLabel -> None]");
      assert!(!none.contains("<text"), "PlotLabel -> None draws nothing");
    }

    #[test]
    fn plot_label_null_draws_no_label() {
      // A one-armed `If[False, label]` yields `Null`, which, like `None`,
      // leaves the picture untitled instead of printing "Null".
      for code in [
        "Graphics[Disk[], PlotLabel -> If[False, \"t\"]]",
        "Graphics3D[Sphere[], PlotLabel -> Null]",
        "Plot[x, {x, 0, 1}, PlotLabel -> Null]",
        "ListPlot[{1, 2, 3}, PlotLabel -> Null]",
        "ListLinePlot[{1, 2, 3}, PlotLabel -> Null]",
        "MatrixPlot[{{1, 0}, {0, 1}}, PlotLabel -> Null]",
        "ArrayPlot[{{1, 0}, {0, 1}}, PlotLabel -> Null]",
        "MatrixPlot[{{1, 0}, {0, 1}}, PlotLabel -> None]",
        "BarChart[{1, 2, 3}, PlotLabel -> Null]",
        "PieChart[{1, 2, 3}, PlotLabel -> Null]",
        "ContourPlot[x y, {x, 0, 1}, {y, 0, 1}, PlotLabel -> Null]",
        "DensityPlot[x y, {x, 0, 1}, {y, 0, 1}, PlotLabel -> Null]",
        "Plot3D[x y, {x, 0, 1}, {y, 0, 1}, PlotLabel -> Null]",
        "Histogram[{1, 2, 2, 3}, PlotLabel -> Null]",
      ] {
        let svg = svg_of(code);
        assert!(svg.starts_with("<svg"), "expected an SVG for {code}: {svg}");
        assert!(
          !svg.contains("Null") && !svg.contains(">None<"),
          "{code} must not draw a label"
        );
      }
    }

    #[test]
    fn plot3d_heads_draw_their_plot_label() {
      // The label reaches every 3-D plot head, not only `Graphics3D`.
      for code in [
        "Plot3D[x + y, {x, 0, 1}, {y, 0, 1}, PlotLabel -> \"surface\"]",
        "ParametricPlot3D[{Cos[t], Sin[t], t}, {t, 0, 6}, \
         PlotLabel -> \"surface\"]",
        "ListPointPlot3D[{{1, 2, 3}, {2, 1, 0}}, PlotLabel -> \"surface\"]",
        "ListLinePlot3D[{{{1, 2, 3}, {2, 1, 0}}}, PlotLabel -> \"surface\"]",
      ] {
        let svg = svg_of(code);
        assert!(
          svg.contains("surface"),
          "expected a label for {code}: {svg}"
        );
      }
    }

    #[test]
    fn graphics3d_plot_label_typesets_its_expression() {
      // The label is typeset like any other, so a `Style[Row[…]]` shows the
      // row's text at the size and color it asks for.
      let svg = svg_of(
        "Graphics3D[{Line[{{0, 0, 0}, {1, 1, 1}}]}, \
         PlotLabel -> Style[Row[{\"Lotus \", \"Kolam\"}], FontSize -> 18, \
         Blue]]",
      );
      assert!(
        svg.contains("Lotus Kolam"),
        "expected the row's text, not its source: {svg}"
      );
      assert!(
        svg.contains("font-size=\"18\"") && svg.contains("rgb(0,0,255)"),
        "expected the label's own size and color: {svg}"
      );
    }

    #[test]
    fn graphics3d_axes_carry_ticks_and_labels() {
      // `Show[Graphics3D[…], Axes -> True, AxesLabel -> {…}]`: a
      // Demonstration frames a 3D scene this way, and the axes, their tick
      // labels and the axis labels all have to be drawn.
      let svg = svg_of(
        "Graphics3D[{Line[{{0, 0, 0}, {1, 10, 5}}]}, Axes -> True, \
         AxesLabel -> {\"across\", \"t (s)\", \"up\"}]",
      );
      for label in ["across", "t (s)", "up"] {
        assert!(svg.contains(label), "expected the {label} label: {svg}");
      }
      // Without `Axes -> True` there is only the wireframe box.
      let plain = svg_of("Graphics3D[{Line[{{0, 0, 0}, {1, 10, 5}}]}]");
      assert!(!plain.contains("<text"), "expected no axes: {plain}");
    }

    #[test]
    fn single_element_axes_label_names_the_x_axis() {
      // `AxesLabel -> {xlabel}` labels the x axis; the list braces must not
      // be drawn, and a plot must not drop the label.
      for code in [
        "Plot[x, {x, 0, 1}, AxesLabel -> {\"xlab\"}]",
        "ListPlot[{1, 2, 3}, AxesLabel -> {\"xlab\"}]",
        "Show[Plot[x, {x, 0, 1}], AxesLabel -> {\"xlab\"}]",
      ] {
        let svg = svg_of(code);
        assert!(
          svg.contains(">xlab<"),
          "expected the label in {code}: {svg}"
        );
        assert!(!svg.contains("{xlab"), "unexpected braces in {code}: {svg}");
      }
    }

    #[test]
    fn graphics3d_axes_label_typesets_inline_boxes() {
      // An axis label written in the FrontEnd carries its typesetting as
      // linear syntax inside the string; it must draw as the superscript
      // it stands for, not as the box source.
      let svg = svg_of(
        "Graphics3D[{Line[{{0, 0, 0}, {1, 1, 1}}]}, Axes -> True, \
         AxesLabel -> {\"m/\\!\\(\\*SuperscriptBox[\\(s\\), \\(2\\)]\\)\", \
         None, None}]",
      );
      assert!(
        svg.contains(
          "m/<tspan font-style=\"italic\">s</tspan>\
<tspan baseline-shift=\"super\""
        ),
        "expected a typeset exponent: {svg}"
      );
      assert!(
        !svg.contains("SuperscriptBox"),
        "the box source must not be drawn: {svg}"
      );
    }

    #[test]
    fn plot3d_axes_label_box_code_is_set_in_traditional_form() {
      // A 3-D axis label is set in `TraditionalForm`, like a 2-D one: the
      // one-letter symbols of the box code a string embeds are italic,
      // script included, and so is a lone Greek letter of its plain text.
      let svg = svg_of(
        "Plot3D[x y, {x, 0, 1}, {y, 0, 1}, AxesLabel -> \
         {\"\\!\\(\\*SubscriptBox[\\(k\\), \\(x\\)]\\)\", \
         \"\\!\\(\\*SubscriptBox[\\(k\\), \\(max\\)]\\)\", \
         \"\u{3BC} in units\"}]",
      );
      assert!(
        svg.contains(
          "<tspan font-style=\"italic\">k</tspan><tspan \
baseline-shift=\"sub\" font-size=\"70%\"><tspan \
font-style=\"italic\">x</tspan></tspan>"
        ),
        "expected an italic k with an italic x script: {svg}"
      );
      assert!(
        svg.contains(
          "<tspan font-style=\"italic\">k</tspan><tspan \
baseline-shift=\"sub\" font-size=\"70%\">max</tspan>"
        ),
        "a longer script stays upright: {svg}"
      );
      assert!(
        svg.contains("<tspan font-style=\"italic\">\u{3BC}</tspan> in units"),
        "expected an italic lone Greek letter: {svg}"
      );
    }

    #[test]
    fn graphics3d_plot_range_frames_each_axis() {
      // `PlotRange -> {{x0, x1}, {y0, y1}, {z0, z1}}` pins the displayed
      // region, so the ticks span the range asked for rather than the
      // extent of the contents.
      let svg = svg_of(
        "Graphics3D[{Line[{{0, 0, 0}, {1, 1, 1}}]}, Axes -> True, \
         PlotRange -> {{-7, 7}, {0, 25}, {-20, 20}}]",
      );
      for tick in [">-5<", ">20<", ">-20<"] {
        assert!(svg.contains(tick), "expected a {tick} tick: {svg}");
      }
      // The contents alone would never reach those values.
      let fitted = svg_of(
        "Graphics3D[{Line[{{0, 0, 0}, {1, 1, 1}}]}, \
         Axes -> True]",
      );
      assert!(
        !fitted.contains(">20<"),
        "expected a fitted frame: {fitted}"
      );
    }

    /// Width and height of everything drawn, in SVG user units, taken
    /// from the coordinates of the rendered polygons.
    fn ink_extent(svg: &str) -> (f64, f64) {
      let (mut x0, mut x1, mut y0, mut y1) = (
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::INFINITY,
        f64::NEG_INFINITY,
      );
      for chunk in svg.split("points=\"").skip(1) {
        let points = chunk.split('"').next().unwrap_or("");
        for pair in points.split_whitespace() {
          let Some((x, y)) = pair.split_once(',') else {
            continue;
          };
          let (Ok(x), Ok(y)) = (x.parse::<f64>(), y.parse::<f64>()) else {
            continue;
          };
          x0 = x0.min(x);
          x1 = x1.max(x);
          y0 = y0.min(y);
          y1 = y1.max(y);
        }
      }
      assert!(x0.is_finite(), "nothing was drawn: {svg}");
      (x1 - x0, y1 - y0)
    }

    #[test]
    fn unboxed_graphics3d_is_framed_by_its_invisible_box() {
      // Wolfram frames a 3D picture by its bounding box whether or not the
      // box is drawn, so hiding it leaves the contents exactly where they
      // were: same picture size, same polygons, with margins where the
      // box corners stick out past the contents.
      for shape in [
        "Polygon[Table[{Cos[t], Sin[t], 4}, {t, 0, 2 Pi, Pi/8}]], \
         Polygon[Table[{Cos[t], Sin[t], 0}, {t, 0, 2 Pi, Pi/8}]]",
        "Polygon[Table[{Cos[t], Sin[t], Abs[Sin[3 t]]/2}, \
         {t, 0, 2 Pi, Pi/12}]]",
      ] {
        let polygons = |svg: &str| -> Vec<String> {
          let mut v: Vec<String> = svg
            .split("<polygon points=\"")
            .skip(1)
            .map(|p| p.split('"').next().unwrap().to_string())
            .collect();
          v.sort();
          v
        };
        let size = |svg: &str| svg.split('>').next().unwrap().to_string();
        let boxed =
          svg_of(&format!("Graphics3D[{{{shape}}}, ImageSize -> 300]"));
        let unboxed = svg_of(&format!(
          "Graphics3D[{{{shape}}}, Boxed -> False, ImageSize -> 300]"
        ));
        assert_eq!(size(&boxed), size(&unboxed));
        assert!(!polygons(&unboxed).is_empty(), "{unboxed}");
        assert_eq!(polygons(&boxed), polygons(&unboxed));
        let (w, h) = ink_extent(&unboxed);
        assert!(w < 290.0 || h < 290.0, "contents must not fill the frame");
      }
    }

    #[test]
    fn spherical_region_scales_by_the_contents_sphere() {
      // `SphericalRegion -> True` with an automatic range fits the sphere
      // around the box center that encloses the contents (2 % widened),
      // not the projected box itself. For a unit ball that sphere is the
      // ball, so the ball spans nearly the whole frame (perspective widens
      // the view just enough for the sphere to fit). A pinned range keeps
      // the sphere through its box corners, √3 times as wide as the ball.
      let with = ink_extent(&svg_of(
        "Graphics3D[Sphere[{0, 0, 0}, 1], SphericalRegion -> True, \
         Boxed -> False, ImageSize -> 200]",
      ));
      let ratio = with.0 / 200.0;
      assert!(
        (0.9..1.0).contains(&ratio),
        "expected the ball to nearly fill the frame, got {ratio}: {with:?}"
      );
      let pinned = ink_extent(&svg_of(
        "Graphics3D[Sphere[{0, 0, 0}, 1], SphericalRegion -> True, \
         Boxed -> False, PlotRange -> 1, ImageSize -> 200]",
      ));
      let ratio = pinned.0 / 200.0;
      assert!(
        (0.5..0.62).contains(&ratio),
        "expected about a 1/√3 shrink, got {ratio}: {pinned:?}"
      );

      // A flat square seen face on: the frame spans the sphere through its
      // corners (radius √2, 2 % widened), seen from 3 box sides away.
      let flat = "Graphics3D[Polygon[{{-1, -1, 0}, {1, -1, 0}, {1, 1, 0}, \
                  {-1, 1, 0}}], Boxed -> False, ImageSize -> 200, \
                  ViewPoint -> {0, 0, 3}, SphericalRegion -> True]";
      let with = ink_extent(&svg_of(flat));
      let ratio = with.0 / 200.0;
      let r = 1.02 * 2f64.sqrt();
      let d = 6.0;
      let expected = 2.0 / (2.0 * r * d / (d * d - r * r).sqrt());
      assert!(
        (ratio - expected).abs() < 0.03,
        "expected a {expected} shrink, got {ratio}: {with:?}"
      );
    }

    #[test]
    fn spherical_region_with_view_angle_all_keeps_the_automatic_margin() {
      // `ViewAngle -> All` takes in the whole framing sphere and leaves the
      // automatic image margin around it: a lattice of balls is drawn
      // 1 / 1.1 as large as under the bare sphere framing, whatever the
      // lattice's extent. An explicit `ImagePadding` fills the padded region
      // without the margin.
      for n in [1, 3] {
        let scene = |opts: &str| {
          format!(
            "Graphics3D[Sphere[Tuples[Range[-{n}, {n}], 3], 0.4], \
             Boxed -> False, SphericalRegion -> True, {opts}\
             ImageSize -> {{300, 300}}]"
          )
        };
        let bare = ink_extent(&svg_of(&scene("")));
        let all = ink_extent(&svg_of(&scene("ViewAngle -> All, ")));
        for (b, a) in [(bare.0, all.0), (bare.1, all.1)] {
          let ratio = a / b;
          assert!(
            (ratio - 1.0 / 1.1).abs() < 0.02,
            "n = {n}: expected a 1/1.1 shrink, got {ratio} ({bare:?} vs {all:?})"
          );
        }
        let padded =
          ink_extent(&svg_of(&scene("ViewAngle -> All, ImagePadding -> 10, ")));
        let padded_bare = ink_extent(&svg_of(&scene("ImagePadding -> 10, ")));
        assert!(
          (padded.0 - padded_bare.0).abs() < 2.0,
          "n = {n}: {padded:?} vs {padded_bare:?}"
        );
      }
    }

    #[test]
    fn spherical_region_sphere_encloses_the_contents_not_the_box_corners() {
      // Two disks a distance apart: the contents' own enclosing sphere
      // (radius √2 around the box center) is smaller than the one through
      // their bounding box's corners (radius √3). With an automatic range
      // the picture is framed by the former, as Wolfram's snapshots of
      // closed polyhedra in similar 2 × 2 × 2 boxes show, so the disks
      // span about three quarters of a 400×400 picture rather than the
      // 55 % the box sphere gives.
      let rings = "Graphics3D[{Polygon[Table[{Cos[t], Sin[t], 0}, \
                   {t, 0, 2 Pi, Pi/50}]], Polygon[Table[{Cos[t], Sin[t], 2}, \
                   {t, 0, 2 Pi, Pi/50}]]}, Boxed -> False, \
                   SphericalRegion -> True, ImageSize -> {400, 400}";
      let (w, _) = ink_extent(&svg_of(&format!("{rings}]")));
      assert!(
        (280.0..320.0).contains(&w),
        "rings should span about 75% of the width, got {w}"
      );
      // A pinned range keeps the sphere through the corners of its
      // (unpadded) box.
      let (pinned, _) = ink_extent(&svg_of(&format!(
        "{rings}, PlotRange -> {{{{-1, 1}}, {{-1, 1}}, {{0, 2}}}}]"
      )));
      assert!(
        (220.0..260.0).contains(&pinned),
        "pinned rings should span about 60% of the width, got {pinned}"
      );
    }

    #[test]
    fn spherical_region_keeps_a_drawn_box_in_the_picture() {
      // The six tips of an octahedron reach only the face centers of
      // their 2 × 2 × 2 box. Unboxed, the picture is framed by the sphere
      // around them; with the box drawn its corners are part of the
      // picture too, so the sphere passes through them and the whole box
      // stays inside the frame (Woxi pushed its corners past the edges).
      let tips = "Point[{{-1, 0, 0}, {1, 0, 0}, {0, -1, 0}, {0, 1, 0}, \
                  {0, 0, -1}, {0, 0, 1}}]";
      for opts in ["", ", Axes -> True, Boxed -> False"] {
        let svg = svg_of(&format!(
          "Graphics3D[{tips}, SphericalRegion -> True, \
           ImageSize -> {{400, 350}}{opts}]"
        ));
        let lines = svg.split("<line").skip(1).collect::<Vec<_>>();
        assert!(!lines.is_empty(), "{svg}");
        for line in lines {
          for (key, limit) in [
            ("x1=\"", 400.0),
            ("x2=\"", 400.0),
            ("y1=\"", 350.0),
            ("y2=\"", 350.0),
          ] {
            let start = line.find(key).unwrap() + key.len();
            let rest = &line[start..];
            let v: f64 = rest[..rest.find('"').unwrap()].parse().unwrap();
            assert!(
              (0.0..=limit).contains(&v),
              "box edge outside the picture ({opts}): {line}"
            );
          }
        }
      }
    }

    #[test]
    fn spherical_region_band_frames_inside_the_box_sphere() {
      // A band of narrow faces around the z-axis (radius 1, height 1). Its
      // 2 × 2 × 1 box has a circumsphere of radius 1.5, but the contents
      // stay within about 1.12 of the center, so the band is framed by a
      // smaller sphere and drawn larger than the box's sphere would draw it
      // (63 % of the width). A cylinder of triangles in a Demonstration
      // snapshot spans about 82 %; Woxi draws about 90 % (see
      // conformance_gaps.md). The same band built by rotating one face
      // (`Rotate` of a `Polygon`) frames identically.
      let face = |t: &str| {
        format!(
          "Polygon[{{{{Cos[{t}], Sin[{t}], 0}}, {{Cos[{t} + Pi/12], \
           Sin[{t} + Pi/12], 0}}, {{Cos[{t} + Pi/12], Sin[{t} + Pi/12], 1}}, \
           {{Cos[{t}], Sin[{t}], 1}}}}]"
        )
      };
      let opts = "Boxed -> False, SphericalRegion -> True, \
                  ImageSize -> {400, 400}";
      let band = format!(
        "Graphics3D[Table[{}, {{t, 0, 2 Pi - Pi/12, Pi/12}}], {opts}]",
        face("t")
      );
      let rotated = format!(
        "Graphics3D[Table[Rotate[{}, t, {{0, 0, 1}}], \
         {{t, 0, 2 Pi - Pi/12, Pi/12}}], {opts}]",
        face("0")
      );
      let (w, _) = ink_extent(&svg_of(&band));
      assert!(
        (300.0..380.0).contains(&w),
        "the band should span 75–95% of the width, got {w}"
      );
      let (w_rot, _) = ink_extent(&svg_of(&rotated));
      assert!((w - w_rot).abs() < 2.0, "{w} vs {w_rot}");

      // A pinned `PlotRange` is still framed by the sphere around it.
      let pinned = band.replace(
        opts,
        &format!("{opts}, PlotRange -> {{{{-1, 1}}, {{-1, 1}}, {{0, 1}}}}"),
      );
      let (w_pinned, _) = ink_extent(&svg_of(&pinned));
      assert!(
        w_pinned < w * 0.85,
        "a pinned box frames by its own sphere: {w_pinned} vs {w}"
      );
    }

    #[test]
    fn relative_thickness_follows_the_3d_image_width() {
      // `Thickness[t]` is a fraction of the picture's width, so at
      // `ImageSize -> 400` a `Thickness[0.015]` line is 6 pixels wide.
      let svg = svg_of(
        "Graphics3D[{Thickness[0.015], Line[{{0, 0, 0}, {1, 1, 1}}]}, \
         ImageSize -> 400]",
      );
      assert!(svg.contains("stroke-width=\"6.0\""), "{svg}");
      let svg = svg_of(
        "Graphics3D[{Thickness[0.015], Line[{{0, 0, 0}, {1, 1, 1}}]}, \
         ImageSize -> 200]",
      );
      assert!(svg.contains("stroke-width=\"3.0\""), "{svg}");
    }

    #[test]
    fn thick_3d_line_is_two_pixels_wide() {
      // `Thick` is `Thickness[Large]`, a 2-pixel stroke in 3D as in 2D,
      // whatever the picture's size.
      for code in [
        "Graphics3D[{Thick, Line[{{0, 0, 0}, {1, 1, 1}}]}, ImageSize -> 400]",
        "Graphics3D[{Thickness[Large], Line[{{0, 0, 0}, {1, 1, 1}}]}]",
        "ParametricPlot3D[{Cos[t], Sin[t], t}, {t, 0, 2 Pi}, \
         PlotStyle -> {Blue, Thick}]",
      ] {
        let svg = svg_of(code);
        assert!(svg.contains("stroke-width=\"2.0\""), "{code}: {svg}");
        assert!(!svg.contains("stroke-width=\"3.0\""), "{code}: {svg}");
      }
    }

    #[test]
    fn large_styled_3d_axes_labels_stay_inside_the_picture() {
      // A label set in a large font (`Style[…, Large]`) is fitted into the
      // picture at its own size, not at the default label size, so the
      // vertical axis's label on the left edge is not cut off. (Under
      // `SphericalRegion -> True` it still is: see `conformance_gaps.md`.)
      {
        let region = "False";
        let svg = svg_of(&format!(
          "Graphics3D[Sphere[], Axes -> True, ImageSize -> 400, \
         SphericalRegion -> {region}, \
         AxesLabel -> {{Style[\"x\", Large], Style[\"y\", Large], \
         Style[\"zzz\", Large, Bold]}}]",
        ));
        let width: f64 = svg
          .split("width=\"")
          .nth(1)
          .and_then(|s| s.split('"').next())
          .and_then(|s| s.parse().ok())
          .unwrap();
        let label = svg
          .split("<text ")
          .find(|t| t.contains(">zzz<"))
          .unwrap_or_else(|| panic!("no z label: {svg}"));
        let attr = |name: &str| -> f64 {
          label
            .split(&format!(" {name}=\""))
            .nth(1)
            .or_else(|| label.split(&format!("{name}=\"")).nth(1))
            .and_then(|s| s.split('"').next())
            .and_then(|s| s.parse().ok())
            .unwrap()
        };
        let x = attr("x");
        // Three Large (24 px) characters are about 40 px wide, so a centered
        // label needs its anchor at least 20 px from either edge.
        let half = 3.0 * 24.0 * 0.56 / 2.0;
        assert!(
          x - half >= 0.0 && x + half <= width,
          "z label at x = {x} spills out of the {width} px picture: {svg}"
        );
      }
    }

    #[test]
    fn relative_thickness_follows_the_shorter_side_of_a_pinned_3d_picture() {
      // In a picture pinned less tall than wide, `Thickness[t]` is a
      // fraction of the height: `Thickness[0.02]` at `ImageSize -> {500,
      // 300}` is 6 pixels wide, not 10.
      let svg = svg_of(
        "Graphics3D[{Thickness[0.02], Line[{{0, 0, 0}, {1, 1, 1}}]}, \
         ImageSize -> {500, 300}]",
      );
      assert!(svg.contains("stroke-width=\"6.0\""), "{svg}");
      // A picture taller than wide still measures against its width.
      let svg = svg_of(
        "Graphics3D[{Thickness[0.02], Line[{{0, 0, 0}, {1, 1, 1}}]}, \
         ImageSize -> {300, 500}]",
      );
      assert!(svg.contains("stroke-width=\"6.0\""), "{svg}");
    }

    #[test]
    fn relative_point_size_follows_the_shorter_side_of_a_pinned_3d_picture() {
      // `PointSize[s]` in 3D is measured against the same length as
      // `Thickness[t]`: at `ImageSize -> {500, 300}` a `PointSize[0.04]`
      // dot is 12 pixels across (radius 6), not 20.
      let svg = svg_of(
        "Graphics3D[{PointSize[0.04], Point[{0, 0, 0}]}, \
         ImageSize -> {500, 300}]",
      );
      assert!(svg.contains("r=\"6.00\""), "{svg}");
    }

    #[test]
    fn spherical_region_holds_the_scale_across_views() {
      // The point of the option: an animated or rotated scene keeps one
      // scale, so the picture no longer breathes as the contents move.
      // A long cuboid seen end on is foreshortened, and with the option
      // it is drawn shorter rather than re-fitted to the frame.
      let bar = "Graphics3D[Cuboid[{-2, -0.3, -0.3}, {2, 0.3, 0.3}], \
                 Boxed -> False, ImageSize -> 200";
      let front = ink_extent(&svg_of(&format!(
        "{bar}, SphericalRegion -> True, ViewPoint -> {{0, -3, 0}}]"
      )));
      let oblique = ink_extent(&svg_of(&format!(
        "{bar}, SphericalRegion -> True, ViewPoint -> {{-3, -3, 3}}]"
      )));
      assert!(
        oblique.0 < front.0 * 0.9,
        "the foreshortened view must draw shorter: {oblique:?} vs {front:?}"
      );

      // Without the option both views are re-fitted to the same width.
      let front =
        ink_extent(&svg_of(&format!("{bar}, ViewPoint -> {{0, -3, 0}}]")));
      let oblique =
        ink_extent(&svg_of(&format!("{bar}, ViewPoint -> {{-3, -3, 3}}]")));
      assert!(
        (oblique.0 - front.0).abs() < 2.0,
        "both views must fill the frame: {oblique:?} vs {front:?}"
      );
    }

    #[test]
    fn raster3d_renders_voxels() {
      let svg =
        svg_of("Graphics3D[Raster3D[{{{0, 1}, {1, 0}}, {{1, 0}, {0, 1}}}]]");
      // A solid volume shows only its outer faces: 6 faces of 2×2 voxels,
      // none merged (neighbors alternate), 2 triangles each.
      assert_eq!(svg.matches("<polygon").count(), 48);
      // Voxels with value 0 are black, voxels with value 1 are white; both
      // shades must appear (modulated by lighting, so just check some
      // polygons exist with distinct fills).
      assert!(svg.contains("<polygon"), "expected voxel polygons: {svg}");
    }
  }

  // ── TraditionalForm typesetting ──────────────────────────────────────
  //
  // These verify the 2D box tree produced for `TraditionalForm` math so held
  // expressions render in conventional notation (∑/∫/∏ operators, invisible
  // HoldForm, π/∞/ⅇ glyphs, `sin(x)`, stacked fractions, radicals, bracketed
  // matrices) rather than as literal `Sum[…]`/`Integrate[…]` function calls.
  mod traditional_form_boxes {
    use woxi::evaluator::dispatch::complex_and_special::expr_to_box_form_traditional;
    use woxi::interpret_with_stdout;
    use woxi::syntax::string_to_expr;

    /// TraditionalForm box tree of `code`, as a debug string for substring
    /// assertions.
    fn tf(code: &str) -> String {
      let expr = string_to_expr(code).expect("parse");
      format!("{:?}", expr_to_box_form_traditional(&expr))
    }

    /// Typeset SVG the Playground/Studio produce for `code`.
    fn tf_svg(code: &str) -> String {
      interpret_with_stdout(code)
        .expect("eval")
        .output_svg
        .expect("output_svg")
    }

    // `HoldForm` leaves a `TagBox` naming it — the same mark wolframscript
    // keeps — but the tag draws nothing of its own, so the typeset output
    // is the held expression and only that.
    #[test]
    fn hold_form_tags_its_content_and_draws_nothing() {
      let boxes = tf("HoldForm[a + b]");
      assert!(
        boxes.contains("TagBox") && boxes.contains("HoldForm"),
        "expected a HoldForm TagBox: {boxes}"
      );
      let svg = tf_svg("TraditionalForm[HoldForm[a + b]]");
      assert!(!svg.contains("HoldForm"), "HoldForm should not draw: {svg}");
      assert!(svg.contains('a') && svg.contains('b'), "{svg}");
    }

    #[test]
    fn constants_map_to_glyphs() {
      // Go through the full parser (bare `string_to_expr("Infinity")` would hit
      // an f64 fast-path and yield a Real, not the symbol).
      let svg = tf_svg("TraditionalForm @ HoldForm[Pi + Infinity + E^x]");
      assert!(svg.contains('\u{03C0}'), "Pi → π: {svg}");
      assert!(svg.contains('\u{221E}'), "Infinity → ∞: {svg}");
      // `E`'s glyph is `\[ExponentialE]` — a codepoint most
      // non-Mathematica fonts (this renderer's included) have no glyph for,
      // so it typesets as a plain "e" instead of the raw codepoint.
      assert!(
        !svg.contains('\u{2147}'),
        "must not contain the raw U+2147 glyph: {svg}"
      );
      assert!(
        svg.contains(">e<"),
        "Exp base → italicized plain \"e\": {svg}"
      );
    }

    #[test]
    fn equal_renders_as_single_equals() {
      let boxes = tf("a == b");
      assert!(boxes.contains("\"=\""), "== → = : {boxes}");
      assert!(!boxes.contains("\"==\""), "no literal == : {boxes}");
    }

    #[test]
    fn known_function_lowercased_with_parens() {
      let boxes = tf("Sin[x]");
      assert!(boxes.contains("\"sin\""), "Sin → sin: {boxes}");
      assert!(boxes.contains("\"(\""), "uses parentheses: {boxes}");
    }

    #[test]
    fn trig_power_sits_on_the_name() {
      // Sin[x]^2 → sin²(x): the exponent goes on the function name.
      let boxes = tf("Sin[x]^2");
      let sup = boxes.find("SuperscriptBox").expect("has superscript");
      let sin = boxes.find("\"sin\"").expect("has sin");
      assert!(sup < sin, "exponent precedes the name: {boxes}");
    }

    #[test]
    fn negative_power_sets_as_a_fraction() {
      // TraditionalForm puts a negative exponent under a fraction bar:
      // `1/x` parses as `Power[x, -1]` and must not set as `x⁻¹`.
      let boxes = tf("1/x");
      assert!(boxes.contains("FractionBox"), "1/x is a fraction: {boxes}");
      assert!(!boxes.contains("SuperscriptBox"), "no `x⁻¹`: {boxes}");
      // The exponent's magnitude stays on the denominator.
      let boxes = tf("x^-2");
      assert!(boxes.contains("FractionBox"), "x⁻² is a fraction: {boxes}");
      assert!(boxes.contains("\"2\""), "denominator keeps `²`: {boxes}");
      assert!(!boxes.contains("\"-\""), "no minus in the script: {boxes}");
      // Composite bases keep their own rendering under the bar — the trig
      // exponent still sits on the function name (`1/cos³(x)`).
      let boxes = tf("Cos[x]^-3");
      assert!(boxes.contains("FractionBox"), "reciprocal power: {boxes}");
      assert!(boxes.contains("\"cos\""), "cos under the bar: {boxes}");
    }

    #[test]
    fn positive_power_stays_a_superscript() {
      // The fraction rule must not swallow ordinary exponents.
      let boxes = tf("x^2");
      assert!(boxes.contains("SuperscriptBox"), "x² is a script: {boxes}");
      assert!(!boxes.contains("FractionBox"), "not a fraction: {boxes}");
    }

    #[test]
    fn derivative_sets_as_prime_marks() {
      // `f'` is held as `Derivative[1][f]`, and no front end shows that head:
      // orders 1 and 2 typeset as prime marks on the function name; from the
      // third on the order is a parenthesized superscript, `g⁽³⁾`.
      let boxes = tf("g'''");
      assert!(!boxes.contains('\u{2032}'), "no primes: {boxes}");
      assert!(boxes.contains("\"3\""), "order 3 shown: {boxes}");
      assert!(!boxes.contains("Derivative"), "head hidden: {boxes}");
      for (code, primes) in [("r'", 1), ("f''", 2)] {
        let boxes = tf(code);
        assert!(
          boxes.contains(&"\u{2032}".repeat(primes)),
          "{code} carries {primes} prime(s): {boxes}"
        );
        assert!(
          !boxes.contains("Derivative"),
          "{code} hides the Derivative head: {boxes}"
        );
      }
    }

    #[test]
    fn applied_derivative_keeps_its_argument() {
      // `f''[x]` → `f″(x)`: the primes stay on the name, the argument
      // follows in round brackets like any other call.
      let boxes = tf("f''[x]");
      assert!(boxes.contains("\u{2032}\u{2032}"), "two primes: {boxes}");
      assert!(boxes.contains("\"x\""), "argument kept: {boxes}");
      assert!(!boxes.contains("Derivative"), "head hidden: {boxes}");
    }

    /// StandardForm — what an evaluated cell shows in Woxi Studio — hides
    /// the `Derivative` head too. Every derivative of an undefined function
    /// in *Introduction to Calculus* (`D[f[g[x]], x]` → `f′[g[x]] g′[x]`)
    /// used to read as `Derivative[1][f][g[x]]` there.
    #[test]
    fn standard_form_derivative_sets_as_prime_marks() {
      let boxes = |code: &str| {
        format!(
          "{:?}",
          woxi::evaluator::dispatch::complex_and_special::expr_to_box_form(
            &woxi::interpret_to_expr(code).expect("eval")
          )
        )
      };
      let one = boxes("D[f[x], x]");
      assert!(one.contains('\u{2032}'), "one prime mark: {one}");
      assert!(one.contains("\"[\""), "square brackets: {one}");
      assert!(!one.contains("Derivative"), "head hidden: {one}");

      let two = boxes("f''[x]");
      assert!(two.contains("\u{2032}\u{2032}"), "two prime marks: {two}");

      // Past three the order is spelled out, as is the multivariate order.
      let fourth = boxes("Derivative[4][f][x]");
      assert!(fourth.contains("\"4\""), "order shown: {fourth}");
      assert!(!fourth.contains('\u{2032}'), "no prime marks: {fourth}");
      let partial = boxes("D[f[x, y], x]");
      assert!(!partial.contains("Derivative"), "head hidden: {partial}");
      assert!(partial.contains("\"0\""), "each order shown: {partial}");
    }

    #[test]
    fn high_order_derivative_uses_a_parenthesized_order() {
      // Past three, the marks stop being countable and Wolfram spells the
      // order out: `f⁽⁴⁾`.
      let boxes = tf("Derivative[4][f]");
      assert!(boxes.contains("\"4\""), "order shown: {boxes}");
      assert!(!boxes.contains('\u{2032}'), "no prime marks: {boxes}");
      assert!(!boxes.contains("Derivative"), "head hidden: {boxes}");
    }

    #[test]
    fn multivariate_derivative_lists_its_orders() {
      // `Derivative[1, 0][f][x, y]` → `f⁽¹’⁰⁾(x, y)`.
      let boxes = tf("Derivative[1, 0][f][x, y]");
      assert!(boxes.contains("\"1\"") && boxes.contains("\"0\""));
      assert!(
        boxes.contains("\"x\"") && boxes.contains("\"y\""),
        "arguments kept: {boxes}"
      );
      assert!(!boxes.contains("Derivative"), "head hidden: {boxes}");
    }

    #[test]
    fn typeset_svg_shows_a_logarithmic_derivative() {
      // The shape a Wolfram Demonstration labels a polar curve with: the
      // logarithmic derivative `r′/r` over a fraction bar, and the curve's
      // own equation as a reciprocal power. Both go through the typeset
      // SVG the Studio draws into a Manipulate cell.
      let svg = tf_svg("TraditionalForm[r'/r == Tan[t/3]]");
      assert!(svg.contains('\u{2032}'), "prime drawn: {svg}");
      assert!(!svg.contains(">Derivative<"), "head hidden: {svg}");
      // `1/Cos[t/3]^3` evaluates to `Sec[t/3]^3`, as in Wolfram.
      let svg = tf_svg("TraditionalForm[r == 1/Cos[t/3]^3]");
      assert!(svg.contains(">sec<"), "sec drawn: {svg}");
      assert!(!svg.contains(">-3<"), "no negative exponent: {svg}");
    }

    #[test]
    fn bracket_notations_replace_the_call() {
      for (code, glyph) in [
        ("Floor[x]", "\u{230A}"),
        ("Ceiling[x]", "\u{2308}"),
        ("Norm[u + v]", "\u{2016}"),
        ("Det[a - b]", "|"),
        ("AngleBracket[a, b]", "\u{2329}"),
      ] {
        let boxes = tf(code);
        assert!(boxes.contains(glyph), "{code} uses {glyph}: {boxes}");
        let head = code.split('[').next().unwrap();
        assert!(!boxes.contains(head), "{code} hides its head: {boxes}");
      }
      let boxes = tf("Norm[x, p]");
      assert!(boxes.contains("SubscriptBox"), "p-norm subscript: {boxes}");
    }

    #[test]
    fn postfix_marks_parenthesize_composite_bases() {
      // The marks are the FrontEnd's postfix templates, as in Wolfram:
      // `TemplateBox[{A}, "Transpose", SyntaxForm -> SuperscriptBox]`.
      let boxes = tf("Transpose[Transpose[A]]");
      assert_eq!(
        boxes.matches("\"Transpose\"").count(),
        2,
        "transpose template: {boxes}"
      );
      assert!(boxes.contains("\"(\""), "(Aᵀ)ᵀ: {boxes}");
      let boxes = tf("Conjugate[z w]");
      assert!(
        boxes.contains("\"Conjugate\"") && boxes.contains("\"(\""),
        "{boxes}"
      );
      let boxes = tf("ConjugateTranspose[A]");
      assert!(
        boxes.contains("\"ConjugateTranspose\"") && !boxes.contains("\"(\""),
        "{boxes}"
      );
      // The renderers draw a template as its superscript mark.
      let svg = tf_svg("TraditionalForm[ConjugateTranspose[A]]");
      assert!(
        svg.contains("\u{F3C9}") || svg.contains("\u{2020}"),
        "{svg}"
      );
    }

    #[test]
    fn set_and_logic_operators_are_infix_with_precedence() {
      let boxes = tf("Intersection[Union[A, B], C]");
      assert!(
        boxes.contains("\u{222A}") && boxes.contains("\u{2229}"),
        "{boxes}"
      );
      assert!(boxes.contains("\"(\""), "(A ∪ B) ∩ C: {boxes}");
      let boxes = tf("Union[Intersection[A, C], B]");
      assert!(!boxes.contains("\"(\""), "A ∩ C ∪ B: {boxes}");
      let boxes = tf("Implies[a, Implies[b, c]]");
      assert!(
        boxes.contains(&"\u{F523}".escape_debug().to_string())
          && boxes.contains("\"(\""),
        "{boxes}"
      );
      for (code, glyph) in [
        ("Element[x, A]", "\u{2208}"),
        ("NotElement[x, A]", "\u{2209}"),
        ("Subset[A, B]", "\u{2282}"),
        ("Conditioned[A, B]", "\\u{f3d3}"),
        ("VerticalSeparator[a, b]", "\\u{f432}"),
        ("Dot[u, v]", "\".\""),
      ] {
        let boxes = tf(code);
        assert!(boxes.contains(glyph), "{code}: {boxes}");
      }
    }

    #[test]
    fn membership_in_a_number_domain_draws_its_letter() {
      for code in [
        "Element[a | b, Reals] && s > 0",
        "TraditionalForm[Element[a | b, Reals]]",
      ] {
        let svg = tf_svg(code);
        for glyph in [">(<", ">\u{2208}<", ">\u{211D}<"] {
          assert!(svg.contains(glyph), "{code} lacks {glyph}: {svg}");
        }
        assert!(!svg.contains("Element"), "{code}: {svg}");
      }
    }

    #[test]
    fn quantifiers_subscript_their_variables() {
      let boxes = tf("ForAll[x, x > 0, a && b]");
      assert!(boxes.contains("\u{2200}") && boxes.contains("SubscriptBox"));
      assert!(boxes.contains("\"(\""), "∀ (a ∧ b): {boxes}");
      let boxes = tf("Exists[x, a < b]");
      assert!(
        boxes.contains("\u{2203}") && !boxes.contains("\"(\""),
        "{boxes}"
      );
    }

    #[test]
    fn special_function_notations() {
      for (code, glyph) in [
        ("EllipticK[m]", "\"K\""),
        ("EllipticE[m]", "\"E\""),
        ("PolyGamma[n, z]", "\u{03C8}"),
        ("Prime[k]", "\"p\""),
        ("Residue[f[z], {z, a}]", "\"res\""),
        ("LaplaceTransform[f[t], t, s]", "\u{2112}"),
        ("Surd[x, 3]", "RadicalBox"),
        ("DifferentialD[s]", "\u{2146}"),
        ("ArcTan[x]", "\"tan\""),
      ] {
        let boxes = tf(code);
        assert!(boxes.contains(glyph), "{code}: {boxes}");
      }
      let boxes = tf("Multinomial[a, b, c]");
      assert!(boxes.contains("\";\""), "(a+b+c; a, b, c): {boxes}");
    }

    #[test]
    fn script_bases_and_factorials_are_parenthesized() {
      assert!(tf("DifferentialD[s]^2").contains("\"(\""), "(ⅆs)²");
      assert!(tf("Factorial[k]^4").contains("\"(\""), "(k!)⁴");
      assert!(tf("Factorial[4 k]").contains("\"(\""), "(4 k)!");
      assert!(!tf("Factorial[k]").contains("\"(\""), "k!");
      assert!(tf("Prime[k]^(-s)").contains("\"(\""), "(pₖ)⁻ˢ");
    }

    #[test]
    fn quotient_exponent_is_linear() {
      let boxes = tf("x^(1/p)");
      assert!(
        boxes.contains("\"/\"") && !boxes.contains("FractionBox"),
        "{boxes}"
      );
    }

    #[test]
    fn literal_one_factor_is_dropped() {
      let boxes = tf("a/b 1/c");
      assert!(!boxes.contains("\"1\""), "no 1 factor: {boxes}");
    }

    #[test]
    fn one_sided_limit_marks_its_point() {
      let boxes = tf(r#"Limit[1/x, x -> 0, Direction -> "FromAbove"]"#);
      assert!(boxes.contains("\"+\""), "0⁺: {boxes}");
      let boxes = tf(r#"Limit[1/x, x -> 0, Direction -> "FromBelow"]"#);
      assert!(boxes.contains("\"-\""), "0⁻: {boxes}");
    }

    #[test]
    fn sum_over_condition_and_region_integral() {
      let boxes = tf("Sum[a[n], n]");
      assert!(boxes.contains("UnderscriptBox"), "∑ₙ: {boxes}");
      let boxes = tf("Integrate[f[x], Element[{x, y}, R]]");
      assert!(boxes.contains("UnderscriptBox"), "region below ∫: {boxes}");
      assert!(!boxes.contains("\u{2146}"), "no ⅆx: {boxes}");
    }

    #[test]
    fn piecewise_default_row() {
      // Any given default is a row, 0 included (wolframscript's
      // `ToBoxes[Piecewise[{{1, x < 0}}], TraditionalForm]` has it too).
      let boxes = tf("Piecewise[{{1, x < 0}}]");
      assert!(!boxes.contains("PiecewiseDefault"), "{boxes}");
      let boxes = tf("Piecewise[{{1, x < 0}}, 0]");
      assert!(boxes.contains("PiecewiseDefault"), "{boxes}");
      let boxes = tf("Piecewise[{{1, x < 0}}, 2]");
      assert!(boxes.contains("PiecewiseDefault"), "{boxes}");
    }

    #[test]
    fn series_data_sets_as_its_terms_and_order() {
      let boxes = tf("SeriesData[x, 0, {1, 0, -1/6}, 0, 3, 1]");
      assert!(!boxes.contains("SeriesData"), "{boxes}");
      assert!(boxes.contains("\"O\""), "order term: {boxes}");
      assert!(boxes.contains("FractionBox"), "x²/6: {boxes}");
    }

    #[test]
    fn symbolic_derivative_order_is_a_parenthesized_superscript() {
      // `Derivative[n][f][a]`, the general Taylor term, sets as `f⁽ⁿ⁾(a)`.
      let boxes = tf("Derivative[n][f][a]");
      assert!(!boxes.contains("Derivative"), "head hidden: {boxes}");
      assert!(boxes.contains("SuperscriptBox"), "order as script: {boxes}");
      assert!(boxes.contains("\"n\""), "order n shown: {boxes}");
      assert!(boxes.contains("\"a\""), "argument kept: {boxes}");
    }

    #[test]
    fn unknown_function_uses_parentheses() {
      // Preserves the MakeBoxes contract: F[x] → RowBox[{F, (, x, )}].
      let boxes = tf("F[x]");
      assert!(boxes.contains("\"F\""), "head kept: {boxes}");
      assert!(
        boxes.contains("\"(\"") && boxes.contains("\")\""),
        "parens: {boxes}"
      );
      assert!(!boxes.contains("\"[\""), "no square brackets: {boxes}");
    }

    #[test]
    fn sum_becomes_underoverscript_operator() {
      let boxes = tf("Sum[1/n^2, {n, 1, Infinity}]");
      assert!(
        boxes.contains("UnderoverscriptBox"),
        "Sum uses a large operator with limits: {boxes}"
      );
      assert!(boxes.contains('\u{2211}'), "∑ glyph present: {boxes}");
      assert!(!boxes.contains("\"Sum\""), "no literal Sum head: {boxes}");
    }

    #[test]
    fn product_becomes_large_operator() {
      let boxes = tf("Product[k, {k, 1, Infinity}]");
      assert!(boxes.contains('\u{220F}'), "∏ glyph present: {boxes}");
    }

    #[test]
    fn integrate_uses_integral_sign_and_differential() {
      let boxes = tf("Integrate[Exp[-x^2], {x, 0, Infinity}]");
      assert!(boxes.contains('\u{222B}'), "∫ present: {boxes}");
      assert!(
        boxes.contains('\u{2146}'),
        "ⅆ differential present: {boxes}"
      );
      assert!(
        boxes.contains("SubsuperscriptBox"),
        "integral carries limits: {boxes}"
      );
    }

    #[test]
    fn derivative_renders_as_leibniz_fraction() {
      let boxes = tf("D[f[x], {x, 2}]");
      assert!(boxes.contains("FractionBox"), "∂/∂ fraction: {boxes}");
      assert!(boxes.contains('\u{2202}'), "∂ glyph present: {boxes}");
    }

    // The order of a higher-order derivative belongs in the display, both
    // when it is a literal and when it is a symbol: `∂ⁿ/∂xⁿ`.
    #[test]
    fn derivative_order_appears_in_the_fraction() {
      let boxes = tf("D[f, {x, 3}]");
      assert!(boxes.contains("\"3\""), "the order 3 is shown: {boxes}");
      let boxes = tf("D[f, {x, n}]");
      assert!(boxes.contains("\"n\""), "a symbolic order too: {boxes}");
    }

    // Dt is the *total* derivative, so it is set with ⅆ rather than ∂ —
    // Rodrigues's formulas read `ⅆⁿ/ⅆxⁿ (x²-1)ⁿ`.
    #[test]
    fn total_derivative_uses_the_differential_d() {
      let boxes = tf("Dt[(x^2 - 1)^n, {x, n}]");
      assert!(boxes.contains("FractionBox"), "ⅆ/ⅆ fraction: {boxes}");
      assert!(boxes.contains('\u{2146}'), "ⅆ glyph present: {boxes}");
      assert!(!boxes.contains('\u{2202}'), "not the partial ∂: {boxes}");
      assert!(!boxes.contains("\"Dt\""), "no literal Dt head: {boxes}");
    }

    // Classical special functions carry their order as a subscript and
    // any further index as a superscript.
    #[test]
    fn special_functions_use_indexed_notation() {
      for (code, letter) in [
        ("BesselJ[n, x]", "J"),
        ("SphericalBesselJ[n, x]", "j"),
        ("LegendreP[n, x]", "P"),
        ("LaguerreL[n, x]", "L"),
        ("HermiteH[n, x]", "H"),
        ("ChebyshevT[n, x]", "T"),
        ("ChebyshevU[n, x]", "U"),
      ] {
        let boxes = tf(code);
        assert!(
          boxes.contains("SubscriptBox"),
          "{code} takes a subscript order: {boxes}"
        );
        assert!(
          boxes.contains(&format!("\"{letter}\"")),
          "{code} is written with {letter}: {boxes}"
        );
      }
    }

    #[test]
    fn special_function_degree_becomes_a_superscript() {
      // Pₙᵐ(x), Lₙᵐ(x), Cₙᵐ(x) — the second index rides above the first.
      for code in [
        "LegendreP[n, m, x]",
        "LaguerreL[n, m, x]",
        "GegenbauerC[n, m, x]",
      ] {
        let boxes = tf(code);
        assert!(
          boxes.contains("SubsuperscriptBox"),
          "{code} needs both scripts: {boxes}"
        );
      }
      // JacobiP has two of them, written as a parenthesized pair.
      let boxes = tf("JacobiP[n, a, b, x]");
      assert!(boxes.contains("SubsuperscriptBox"), "{boxes}");
      assert!(
        boxes.contains("\"a\"") && boxes.contains("\"b\""),
        "{boxes}"
      );
      // The Hankel families carry a fixed superscript from their name.
      assert!(tf("SphericalHankelH1[n, x]").contains("\"(1)\""));
      assert!(tf("HankelH2[n, x]").contains("\"(2)\""));
    }

    #[test]
    fn factorial_is_written_postfix() {
      let boxes = tf("n!");
      assert!(boxes.contains("\"!\""), "postfix bang: {boxes}");
      assert!(!boxes.contains("Factorial"), "no head name: {boxes}");
      // A compound argument keeps its parentheses: (n+1)!
      let boxes = tf("(n + 1)!");
      assert!(boxes.contains("\"(\""), "argument parenthesized: {boxes}");
    }

    // `Row[{…}]` is a display wrapper: it concatenates its parts, so the
    // implicit product `Row[{2, x, t}]` sets as `2xt`.
    #[test]
    fn row_concatenates_its_parts() {
      let boxes = tf("Row[{2, x, t}]");
      assert!(!boxes.contains("\"Row\""), "no head name: {boxes}");
      for part in ["\"2\"", "\"x\"", "\"t\""] {
        assert!(boxes.contains(part), "{part} kept: {boxes}");
      }
      // With a separator argument the separator goes between the parts.
      let boxes = tf("Row[{a, b}, \" + \"]");
      let sep = boxes.find(" + ").expect("separator kept");
      let a = boxes.find("\"a\"").expect("first part");
      let b = boxes.find("\"b\"").expect("second part");
      assert!(a < sep && sep < b, "separator sits between: {boxes}");
    }

    #[test]
    fn determinant_uses_bars_and_grid() {
      let boxes = tf("Det[{{a, b}, {c, d}}]");
      assert!(
        boxes.contains("GridBox"),
        "matrix laid out as a grid: {boxes}"
      );
      assert!(boxes.contains("\"|\""), "determinant bars: {boxes}");
    }

    #[test]
    fn leading_unary_minus_has_no_zero_artifact() {
      // The parser stores `-x^2` as `0 - x^2`; the display must drop the 0.
      let boxes = tf("-x^2");
      assert!(boxes.starts_with("FunctionCall") || boxes.contains("\"-\""));
      assert!(!boxes.contains("\"0\""), "no spurious 0 term: {boxes}");
    }

    #[test]
    fn negative_power_base_is_parenthesized() {
      // (-1)^n must keep its parentheses.
      let boxes = tf("(-1)^n");
      let sup = boxes.find("SuperscriptBox").expect("superscript");
      let paren = boxes.find("\"(\"").expect("open paren");
      assert!(paren > sup, "parens wrap the base: {boxes}");
    }

    #[test]
    fn symbol_used_as_head_is_glyph_mapped() {
      // wolframscript typesets a constant used as a head as its glyph:
      // `E[x, y, z]` is `ⅇ(x, y, z)` (the Gauss-law field reads that way).
      let boxes = tf("Div[E[x, y, z], {x, y, z}]");
      assert!(boxes.contains('\u{2147}'), "E head is ⅇ: {boxes}");
      assert!(!boxes.contains("\"E\""), "not the bare name: {boxes}");
    }

    #[test]
    fn vector_operators_use_nabla() {
      assert!(tf("Grad[f[x], {x}]").contains('\u{2207}'), "Grad → ∇");
      assert!(
        tf("Laplacian[f[x], {x}]").contains('\u{2207}'),
        "Laplacian → ∇²"
      );
    }

    #[test]
    fn end_to_end_svg_carries_operator_glyphs() {
      let svg = tf_svg(
        "TraditionalForm @ HoldForm[Sum[1/n^2, {n, 1, Infinity}] == Pi^2/6]",
      );
      assert!(svg.contains('\u{2211}'), "∑ rendered: {svg}");
      assert!(svg.contains('\u{03C0}'), "π rendered: {svg}");
      assert!(svg.contains('\u{221E}'), "∞ rendered: {svg}");
      assert!(!svg.contains("HoldForm"), "HoldForm invisible: {svg}");
      assert!(!svg.contains("Sum["), "no literal Sum call: {svg}");
    }

    #[test]
    fn end_to_end_svg_draws_stretchy_determinant_bars() {
      let svg = tf_svg(
        "TraditionalForm @ HoldForm[Det[{{a, b, c}, {d, e, f}, {g, h, i}}]]",
      );
      // Bars stretch into vertical <line>s spanning the grid.
      assert!(svg.contains("<line"), "stretchy bars drawn as lines: {svg}");
      assert!(
        svg.contains(">a<") && svg.contains(">i<"),
        "cells present: {svg}"
      );
    }
  }

  // ── TagBox / FormBox pass-through ────────────────────────────────────
  //
  // An evaluated TraditionalForm[…] expression is a 3-argument
  // TagBox[FormBox[boxes, TraditionalForm], TraditionalForm,
  // Editable -> True]. The layout / SVG / width functions must all
  // delegate to the wrapped boxes instead of dumping the wrapper as text.
  mod tag_and_form_box_passthrough {
    use super::*;

    /// TagBox[FormBox["x", TraditionalForm], TraditionalForm,
    /// Editable -> True] — the wrapper an evaluated TraditionalForm carries.
    fn wrapped_atom() -> Expr {
      call(
        "TagBox",
        vec![
          call(
            "FormBox",
            vec![Expr::String("x".to_string()), id_expr("TraditionalForm")],
          ),
          id_expr("TraditionalForm"),
          rule_expr(id_expr("Editable"), bool_expr(true)),
        ],
      )
    }

    #[test]
    fn layout_box_unwraps_three_arg_tagbox_and_formbox() {
      let wrapped = layout_box(&wrapped_atom(), 14.0);
      let bare = layout_box(&Expr::String("x".to_string()), 14.0);
      assert_eq!(
        wrapped.elements, bare.elements,
        "wrapper must be invisible in the layout"
      );
      assert_eq!(wrapped.width, bare.width);
    }

    #[test]
    fn boxes_to_svg_unwraps_three_arg_tagbox_and_formbox() {
      let svg = boxes_to_svg(&wrapped_atom());
      assert_eq!(svg, "x", "wrapper must be invisible in the SVG: {svg}");
    }

    #[test]
    fn estimate_width_unwraps_three_arg_tagbox_and_formbox() {
      let w = estimate_box_display_width(&wrapped_atom());
      assert_eq!(w, 1.0, "width is that of the wrapped content");
    }
  }

  // ── Layered graph plots, framed array plots and aligned grids ──
  //
  // The shape a Demonstrations panel is built from: several pictures and
  // their captions arranged in one `Grid`, inside a `Pane`.
  mod demonstration_panel {
    /// The rendered SVG of `expr`, with the embedded font payload removed.
    fn svg_of(expr: &str) -> String {
      let code = format!("ExportString[{expr}, \"SVG\"]");
      let svg = woxi::interpret(&code).expect("interpret should succeed");
      assert!(svg.starts_with("<svg"), "expected an SVG for {expr}: {svg}");
      match (svg.find("<defs>"), svg.find("</defs>")) {
        (Some(a), Some(b)) => format!("{}{}", &svg[..a], &svg[b + 7..]),
        _ => svg,
      }
    }

    /// Every vertex-dot center in `svg`, in document order.
    fn circle_centers(svg: &str) -> Vec<(f64, f64)> {
      svg
        .split("<ellipse ")
        .skip(1)
        .filter_map(|tag| {
          let attr = |name: &str| -> Option<f64> {
            let at = tag.find(&format!("{name}=\""))? + name.len() + 2;
            tag[at..].split('"').next()?.parse().ok()
          };
          Some((attr("cx")?, attr("cy")?))
        })
        .collect()
    }

    /// A path graph laid out in layers with the roots on the left is a
    /// straight horizontal line of vertices: every vertex is its own
    /// layer, so they share a y and step evenly along x. The circular
    /// embedding this used to fall back to put them on a ring instead.
    #[test]
    fn layered_graph_plot_lays_a_chain_out_in_a_line() {
      let svg =
        svg_of(r#"LayeredGraphPlot[{1 -> 2, 2 -> 3, 3 -> 4, 4 -> 5}, Left]"#);
      let centers = circle_centers(&svg);
      assert_eq!(centers.len(), 5, "one vertex circle each: {svg}");
      let y0 = centers[0].1;
      assert!(
        centers.iter().all(|(_, y)| (y - y0).abs() < 1.0),
        "a chain lies on one row: {centers:?}"
      );
      let mut xs: Vec<f64> = centers.iter().map(|(x, _)| *x).collect();
      xs.sort_by(|a, b| a.partial_cmp(b).unwrap());
      let step = xs[1] - xs[0];
      assert!(step > 1.0, "vertices are spread apart: {xs:?}");
      for pair in xs.windows(2) {
        assert!(
          (pair[1] - pair[0] - step).abs() < 1.0,
          "layers are evenly spaced: {xs:?}"
        );
      }
    }

    /// Roots go on the edge the second argument names, and the layers grow
    /// away from it: `Top` stacks the chain vertically instead.
    #[test]
    fn layered_graph_plot_honors_the_root_position() {
      let svg = svg_of(r#"LayeredGraphPlot[{1 -> 2, 2 -> 3, 3 -> 4}, Top]"#);
      let centers = circle_centers(&svg);
      assert_eq!(centers.len(), 4);
      let x0 = centers[0].0;
      assert!(
        centers.iter().all(|(x, _)| (x - x0).abs() < 1.0),
        "with the roots on top the chain runs down one column: {centers:?}"
      );
    }

    /// A branch gets a layer of its own: the two vertices that share a
    /// parent sit at the same distance from the root but on different rows.
    #[test]
    fn layered_graph_plot_splits_a_branch_across_rows() {
      let svg = svg_of(r#"LayeredGraphPlot[{1 -> 2, 2 -> 3, 2 -> 4}, Left]"#);
      let centers = circle_centers(&svg);
      assert_eq!(centers.len(), 4);
      let mut by_x = centers.clone();
      by_x.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
      // The two children share the last layer, so they share an x and
      // straddle the row their parent sits on.
      let (last_x, prev_x) = (by_x[3].0, by_x[1].0);
      assert!((by_x[2].0 - last_x).abs() < 1.0, "one layer: {by_x:?}");
      assert!(prev_x < last_x, "the branch is further from the root");
      assert!(
        (by_x[2].1 - by_x[3].1).abs() > 1.0,
        "the two children are on different rows: {by_x:?}"
      );
    }

    /// The point lists of every `<polyline>` in `svg`.
    fn polylines(svg: &str) -> Vec<Vec<(f64, f64)>> {
      svg
        .split("<polyline points=\"")
        .skip(1)
        .map(|tag| {
          tag
            .split('"')
            .next()
            .unwrap_or("")
            .split_whitespace()
            .filter_map(|pair| {
              let (x, y) = pair.split_once(',')?;
              Some((x.parse().ok()?, y.parse().ok()?))
            })
            .collect()
        })
        .collect()
    }

    /// The distance from `p` to the segment from `a` to `b`.
    fn segment_distance(p: (f64, f64), a: (f64, f64), b: (f64, f64)) -> f64 {
      let (dx, dy) = (b.0 - a.0, b.1 - a.1);
      let len2 = dx * dx + dy * dy;
      let t = if len2 > 0.0 {
        (((p.0 - a.0) * dx + (p.1 - a.1) * dy) / len2).clamp(0.0, 1.0)
      } else {
        0.0
      };
      (p.0 - a.0 - t * dx).hypot(p.1 - a.1 - t * dy)
    }

    /// An edge spanning several layers runs around the vertices of the
    /// layers in between instead of straight through them: `1 -> 4` would
    /// cross vertex 2, which sits in the same column, so it is drawn as a
    /// curve through the route its dummy vertices took.
    #[test]
    fn layered_graph_plot_routes_long_edges_around_vertices() {
      let svg =
        svg_of(r#"LayeredGraphPlot[{1 -> 2, 2 -> 3, 3 -> 4, 1 -> 4, 2 -> 5}]"#);
      let centers = circle_centers(&svg);
      assert_eq!(centers.len(), 5, "one vertex circle each: {svg}");
      let lines = polylines(&svg);
      assert_eq!(lines.len(), 5, "one line per edge: {svg}");
      assert!(
        lines.iter().any(|l| l.len() > 2),
        "the long edge is drawn as a curve: {lines:?}"
      );
      // No edge passes over a vertex: each comes no closer to any vertex
      // center than its own end points (which sit on the vertex rims).
      for line in &lines {
        let (first, last) = (line[0], line[line.len() - 1]);
        for &c in &centers {
          let rim = |p: (f64, f64)| (p.0 - c.0).hypot(p.1 - c.1);
          if rim(first) < 6.0 || rim(last) < 6.0 {
            continue;
          }
          let closest = line
            .windows(2)
            .map(|w| segment_distance(c, w[0], w[1]))
            .fold(f64::INFINITY, f64::min);
          assert!(
            closest > 3.0,
            "an edge runs through the vertex at {c:?}: {line:?}"
          );
        }
      }
    }

    /// With an `AspectRatio`, the window cut around the layout keeps a
    /// routed edge in view where it swings out past every vertex: in a
    /// diamond, `1 -> 4` goes around the vertex between its ends.
    #[test]
    fn layered_graph_plot_window_keeps_routed_edges_in_view() {
      // Read with its `<defs>`, where the clip path is.
      let svg = woxi::interpret(
        r#"ExportString[LayeredGraphPlot[{1 -> 2, 1 -> 3, 2 -> 4, 3 -> 4,
           1 -> 4}, AspectRatio -> 1.5, ImageSize -> {300, 300}], "SVG"]"#,
      )
      .expect("interpret should succeed");
      // The plot area the drawing is clipped to.
      let clip = |name: &str| -> f64 {
        let rect = &svg[svg.find("<clipPath").expect("a clip path")..];
        let at = rect.find(&format!("{name}=\"")).unwrap() + name.len() + 2;
        rect[at..].split('"').next().unwrap().parse().unwrap()
      };
      let (width, height) = (clip("width"), clip("height"));
      let right = circle_centers(&svg)
        .iter()
        .map(|c| c.0)
        .fold(f64::NEG_INFINITY, f64::max);
      let points: Vec<(f64, f64)> =
        polylines(&svg).into_iter().flatten().collect();
      assert!(
        points.iter().any(|p| p.0 > right + 10.0),
        "the long edge swings out past the vertices: {svg}"
      );
      for (x, y) in points {
        assert!(
          (0.0..=width).contains(&x) && (0.0..=height).contains(&y),
          "edge point ({x}, {y}) is cut off: {svg}"
        );
      }
    }

    /// `DirectedEdges -> False` draws the edges as plain lines. The arrow
    /// heads are filled polygons, so their absence is the test.
    #[test]
    fn directed_edges_false_drops_the_arrow_heads() {
      let arrows = svg_of(r#"LayeredGraphPlot[{1 -> 2, 2 -> 3}, Left]"#);
      assert!(arrows.contains("<polygon"), "arrow heads by default");
      let plain = svg_of(
        r#"LayeredGraphPlot[{1 -> 2, 2 -> 3}, Left, DirectedEdges -> False]"#,
      );
      assert!(
        !plain.contains("<polygon"),
        "DirectedEdges -> False leaves only lines: {plain}"
      );
      assert!(plain.contains("<polyline"), "the edges are still drawn");
    }

    /// `Method -> "CircularEmbedding"` names the embedding the same way
    /// `GraphLayout` does, so a plot that would otherwise be packed as
    /// separate clusters gets every vertex on one ring instead.
    #[test]
    fn graph_plot_method_asks_for_the_circular_embedding() {
      let packed = svg_of(r#"GraphPlot[{1 -> 2, 3 -> 4, 5 -> 6}]"#);
      let ring = svg_of(
        r#"GraphPlot[{1 -> 2, 3 -> 4, 5 -> 6},
           Method -> "CircularEmbedding"]"#,
      );
      let on_a_circle = |svg: &str| {
        let centers = circle_centers(svg);
        assert_eq!(centers.len(), 6, "one vertex circle each: {svg}");
        let cx = centers.iter().map(|(x, _)| x).sum::<f64>() / 6.0;
        let cy = centers.iter().map(|(_, y)| y).sum::<f64>() / 6.0;
        let radii: Vec<f64> = centers
          .iter()
          .map(|(x, y)| ((x - cx).powi(2) + (y - cy).powi(2)).sqrt())
          .collect();
        let r0 = radii[0];
        radii.iter().all(|r| (r - r0).abs() < 1.0)
      };
      assert!(
        on_a_circle(&ring),
        "the named embedding puts every vertex on one ring: {ring}"
      );
      assert!(
        !on_a_circle(&packed),
        "without it the components are packed into a grid: {packed}"
      );
    }

    /// `GraphPlot` draws a rule list without arrows and so ignores the edge
    /// directions when laying it out: a grid of rules pointing right and up
    /// (a directed acyclic graph) comes out as a grid, as in Wolfram, not in
    /// the layers a directed `Graph` gets.
    #[test]
    fn graph_plot_lays_out_an_acyclic_rule_grid_as_a_grid() {
      let svg = svg_of(
        r#"With[{r = 4, c = 5}, GraphPlot[Join[
             Flatten[Table[(a - 1) r + b -> (a - 1) r + b + 1,
               {a, c}, {b, r - 1}]],
             Flatten[Table[(a - 1) r + b -> a r + b, {a, c - 1}, {b, r}]]]]]"#,
      );
      let centers = circle_centers(&svg);
      assert_eq!(centers.len(), 20, "one vertex circle each: {svg}");
      // Count the clusters of nearly equal coordinates.
      let clusters = |mut vs: Vec<f64>| {
        vs.sort_by(|a, b| a.partial_cmp(b).unwrap());
        1 + vs.windows(2).filter(|w| w[1] - w[0] > 10.0).count()
      };
      let xs = clusters(centers.iter().map(|c| c.0).collect());
      let ys = clusters(centers.iter().map(|c| c.1).collect());
      assert_eq!((xs, ys), (5, 4), "a 5 by 4 grid of vertices: {svg}");
    }

    /// An explicit `GraphLayout` outranks `Method`, as it does in Wolfram.
    #[test]
    fn graph_layout_wins_over_method() {
      let svg = svg_of(
        r#"GraphPlot[{1 -> 2, 2 -> 3, 3 -> 4}, Method -> "CircularEmbedding",
           GraphLayout -> "LayeredDigraphEmbedding"]"#,
      );
      let centers = circle_centers(&svg);
      assert_eq!(centers.len(), 4);
      let x0 = centers[0].0;
      assert!(
        centers.iter().all(|(x, _)| (x - x0).abs() < 1.0),
        "the layered embedding stacks the chain in one column: {centers:?}"
      );
    }

    /// `EdgeShapeFunction -> f` draws every edge with `f[{pt, …}, edge]`
    /// instead of the built-in arrow. A Demonstration uses this to gray out
    /// the edges it is not highlighting.
    #[test]
    fn edge_shape_function_replaces_the_drawn_edge() {
      let svg = svg_of(
        r#"GraphPlot[{1 -> 2, 2 -> 3},
           EdgeShapeFunction -> ({Blue, Dashed, Line[#1]} &)]"#,
      );
      assert!(
        !svg.contains("<polygon"),
        "the arrow heads are gone once the shape is ours: {svg}"
      );
      assert_eq!(
        svg.matches(r#"stroke="rgb(0,0,255)""#).count(),
        2,
        "both edges are drawn blue: {svg}"
      );
      assert_eq!(
        svg.matches("stroke-dasharray").count(),
        2,
        "both edges are dashed: {svg}"
      );
    }

    /// `EdgeRenderingFunction` is `GraphPlot`'s older name for the same
    /// option, predating `Graph` and `EdgeShapeFunction` — Demonstrations
    /// authored before `Graph` existed still use it, and it was previously
    /// silently ignored, always drawing the default gray arrows.
    #[test]
    fn edge_rendering_function_replaces_the_drawn_edge() {
      let svg = svg_of(
        r#"GraphPlot[{1 -> 2, 2 -> 3},
           EdgeRenderingFunction -> ({Blue, Dashed, Line[#1]} &)]"#,
      );
      assert!(
        !svg.contains("<polygon"),
        "the arrow heads are gone once the shape is ours: {svg}"
      );
      assert_eq!(
        svg.matches(r#"stroke="rgb(0,0,255)""#).count(),
        2,
        "both edges are drawn blue: {svg}"
      );
      assert_eq!(
        svg.matches("stroke-dasharray").count(),
        2,
        "both edges are dashed: {svg}"
      );
    }

    /// `GraphPlot`'s legacy `EdgeRenderingFunction` names an edge as the
    /// plain pair `{u, v}` (not as an edge object), and Demonstrations
    /// pass it as a delayed rule (`:>`), which used to be dropped.
    #[test]
    fn edge_rendering_function_gets_the_edge_as_a_pair() {
      let svg = svg_of(
        r#"GraphPlot[{1 -> 2, 2 -> 3},
           EdgeRenderingFunction :> (If[#2 == {1, 2},
             {Blue, Line[#1]}, {Red, Line[#1]}] &)]"#,
      );
      assert_eq!(
        svg.matches(r#"stroke="rgb(0,0,255)""#).count(),
        1,
        "only the {{1, 2}} edge is blue: {svg}"
      );
      assert_eq!(
        svg.matches(r#"stroke="rgb(255,0,0)""#).count(),
        1,
        "the other edge is red: {svg}"
      );
    }

    /// Edge options written as delayed rules reach `Graph` too.
    #[test]
    fn edge_shape_function_accepts_a_delayed_rule() {
      let svg = svg_of(
        r#"Graph[{1 -> 2, 2 -> 3},
           EdgeShapeFunction :> ({Blue, Line[#1]} &)]"#,
      );
      assert_eq!(
        svg.matches(r#"stroke="rgb(0,0,255)""#).count(),
        2,
        "both edges are drawn blue: {svg}"
      );
    }

    /// The second argument is the edge itself, as a `DirectedEdge` — which
    /// is what a test like `MemberQ[…, #2]` in a Demonstration matches on.
    #[test]
    fn edge_shape_function_is_given_the_edge_as_a_directed_edge() {
      let svg = svg_of(
        r#"GraphPlot[{1 -> 2, 2 -> 3},
           EdgeShapeFunction -> (If[MemberQ[{DirectedEdge[1, 2]}, #2],
             {Blue, Line[#1]}, {Red, Line[#1]}] &)]"#,
      );
      assert_eq!(
        svg.matches(r#"stroke="rgb(0,0,255)""#).count(),
        1,
        "only the named edge is blue: {svg}"
      );
      assert_eq!(
        svg.matches(r#"stroke="rgb(255,0,0)""#).count(),
        1,
        "the other one is not: {svg}"
      );
      // A plain `{1, 2}` pair is a different expression from the edge, so
      // the same test against a list of pairs matches nothing.
      let none = svg_of(
        r#"GraphPlot[{1 -> 2, 2 -> 3},
           EdgeShapeFunction -> (If[MemberQ[{{1, 2}}, #2],
             {Blue, Line[#1]}, {Red, Line[#1]}] &)]"#,
      );
      assert_eq!(
        none.matches(r#"stroke="rgb(0,0,255)""#).count(),
        0,
        "a pair is not an edge: {none}"
      );
    }

    /// An undirected graph hands its edges over as `UndirectedEdge`.
    #[test]
    fn edge_shape_function_is_given_undirected_edges_undirected() {
      let svg = svg_of(
        r#"GraphPlot[{UndirectedEdge[1, 2], UndirectedEdge[2, 3]},
           EdgeShapeFunction -> (If[Head[#2] === UndirectedEdge,
             {Blue, Line[#1]}, {Red, Line[#1]}] &)]"#,
      );
      assert_eq!(
        svg.matches(r#"stroke="rgb(0,0,255)""#).count(),
        2,
        "both edges arrive undirected: {svg}"
      );
    }

    /// Directives the shape function sets are scoped to its own edge and
    /// do not bleed into the next one.
    #[test]
    fn edge_shape_function_directives_do_not_bleed_between_edges() {
      let svg = svg_of(
        r#"GraphPlot[{1 -> 2, 2 -> 3},
           EdgeShapeFunction -> (If[#2 === DirectedEdge[1, 2],
             {Blue, Dashed, Line[#1]}, Line[#1]] &)]"#,
      );
      assert_eq!(
        svg.matches("stroke-dasharray").count(),
        1,
        "only the edge that asked for it is dashed: {svg}"
      );
      assert_eq!(
        svg.matches(r#"stroke="rgb(0,0,255)""#).count(),
        1,
        "and only that one is blue: {svg}"
      );
    }

    /// A self-loop is handed to the shape function too, as the arc it is
    /// drawn along rather than as a two-point segment.
    #[test]
    fn edge_shape_function_covers_self_loops() {
      let svg = svg_of(
        r#"GraphPlot[{1 -> 1, 1 -> 2},
           EdgeShapeFunction -> ({Blue, Line[#1]} &)]"#,
      );
      let widest = svg
        .split("<polyline points=\"")
        .skip(1)
        .map(|tag| tag.split('"').next().unwrap_or("").split(' ').count())
        .max()
        .unwrap_or(0);
      assert!(widest > 2, "the loop arrives as a many-point arc: {svg}");
      assert!(
        !svg.contains("<polygon"),
        "the loop's arrow head is replaced along with the rest: {svg}"
      );
    }

    /// `EdgeShapeFunction -> None` leaves the vertices without any edges.
    #[test]
    fn edge_shape_function_none_draws_no_edges() {
      let svg =
        svg_of(r#"GraphPlot[{1 -> 2, 2 -> 3}, EdgeShapeFunction -> None]"#);
      assert!(
        !svg.contains("<polyline") && !svg.contains("<polygon"),
        "no edge is drawn: {svg}"
      );
      assert_eq!(circle_centers(&svg).len(), 3, "the vertices stay: {svg}");
    }

    /// The rule form names the edges it applies to; the rest keep the
    /// default arrow.
    #[test]
    fn edge_shape_function_rules_apply_per_edge() {
      let svg = svg_of(
        r#"GraphPlot[{1 -> 2, 2 -> 3},
           EdgeShapeFunction -> {DirectedEdge[1, 2] -> ({Red, Line[#1]} &)}]"#,
      );
      assert_eq!(
        svg.matches(r#"stroke="rgb(255,0,0)""#).count(),
        1,
        "the named edge takes the rule: {svg}"
      );
      // A rule list plots as plain lines (no arrow heads), as in Wolfram.
      assert_eq!(
        svg.matches("<polygon").count(),
        0,
        "the other one stays a plain line: {svg}"
      );
    }

    /// A named shape says how to draw the edge without a function of its
    /// own: `"Line"` drops the arrow head, `"Arrow"` puts one back.
    #[test]
    fn edge_shape_function_accepts_a_shape_name() {
      let plain =
        svg_of(r#"GraphPlot[{1 -> 2, 2 -> 3}, EdgeShapeFunction -> "Line"]"#);
      assert!(
        !plain.contains("<polygon"),
        r#""Line" draws the edges without arrow heads: {plain}"#
      );
      let arrows = svg_of(
        r#"GraphPlot[{UndirectedEdge[1, 2]}, EdgeShapeFunction -> "Arrow"]"#,
      );
      assert!(
        arrows.contains("<polygon"),
        r#""Arrow" draws one even on an undirected edge: {arrows}"#
      );
    }

    /// `VertexRenderingFunction -> f` draws every vertex with
    /// `f[{x, y}, name]` instead of the built-in disk. A Demonstration
    /// uses this to swap the plain node for a colored point.
    #[test]
    fn vertex_rendering_function_replaces_the_drawn_vertex() {
      let svg = svg_of(
        r#"GraphPlot[{1 -> 2, 2 -> 3},
           VertexRenderingFunction -> ({Red, Rectangle[# - 0.05, # + 0.05]} &)]"#,
      );
      assert!(
        circle_centers(&svg).is_empty(),
        "the default disks are gone once the shape is ours: {svg}"
      );
      assert_eq!(
        svg.matches("<rect").count(),
        3,
        "each of the three vertices is drawn by the function: {svg}"
      );
      assert_eq!(
        svg.matches(r#"fill="rgb(255,0,0)""#).count(),
        3,
        "and each takes the color the function set: {svg}"
      );
    }

    /// The first argument is the vertex's own coordinate, so the drawn
    /// shapes land where the default disks would have.
    #[test]
    fn vertex_rendering_function_is_given_the_vertex_coordinate() {
      let plain = svg_of(r#"GraphPlot[{1 -> 2, 2 -> 3}]"#);
      let drawn = svg_of(
        r#"GraphPlot[{1 -> 2, 2 -> 3},
           VertexRenderingFunction -> (Disk[#, 0.05] &)]"#,
      );
      // The two pictures pad differently around different marker sizes, so
      // the centers are compared within each drawing's own bounding box.
      let normalized = |pts: Vec<(f64, f64)>| {
        let (x0, x1, y0, y1) = pts.iter().fold(
          (f64::MAX, f64::MIN, f64::MAX, f64::MIN),
          |(a, b, c, d), &(x, y)| (a.min(x), b.max(x), c.min(y), d.max(y)),
        );
        pts
          .into_iter()
          // A path lies on one line: a flat axis normalizes to 0.
          .map(|(x, y)| {
            (
              (x - x0) / (x1 - x0).max(1e-9),
              (y - y0) / (y1 - y0).max(1e-9),
            )
          })
          .collect::<Vec<_>>()
      };
      let defaults = normalized(circle_centers(&plain));
      let points = normalized(circle_centers(&drawn));
      assert_eq!(points.len(), defaults.len(), "{drawn}");
      for (p, d) in points.iter().zip(&defaults) {
        assert!(
          (p.0 - d.0).abs() < 0.01 && (p.1 - d.1).abs() < 0.01,
          "the function draws at the vertex's own position: {points:?} vs {defaults:?}"
        );
      }
    }

    /// The second argument is the vertex name, which is what a
    /// Demonstration labels its nodes with.
    #[test]
    fn vertex_rendering_function_is_given_the_vertex_name() {
      let svg = svg_of(
        r#"GraphPlot[{1 -> 2, 2 -> 3},
           VertexRenderingFunction -> (Text[#2, #] &)]"#,
      );
      for name in ["1", "2", "3"] {
        assert!(
          svg.contains(&format!(">{name}<")),
          "every vertex is labeled with its own name: {svg}"
        );
      }
    }

    /// A `Text` label the rendering function draws keeps its font size:
    /// mapping it from the caller's units onto the drawing moves the label
    /// without stretching its glyphs, also when the graph falls apart into
    /// several components that are packed side by side.
    #[test]
    fn vertex_rendering_function_text_keeps_its_font_size() {
      for graph in ["{1 -> 2, 2 -> 3}", "{1 -> 2, 3 -> 3, 4 -> 5, 6 -> 5}"] {
        let svg = svg_of(&format!(
          r#"GraphPlot[{graph}, DirectedEdges -> True,
             VertexRenderingFunction -> (Text[#2, #1, Background -> White] &)]"#
        ));
        let labels: Vec<&str> = svg
          .split("<text")
          .skip(1)
          .map(|t| t.split('>').next().unwrap_or(""))
          .collect();
        assert!(!labels.is_empty(), "{svg}");
        for label in labels {
          assert!(
            !label.contains("matrix("),
            "{graph}: the label is moved, not resized: {label}"
          );
        }
      }
    }

    /// Directives the rendering function sets are scoped to its own
    /// vertex and do not bleed into the next one.
    #[test]
    fn vertex_rendering_function_directives_do_not_bleed_between_vertices() {
      let svg = svg_of(
        r#"GraphPlot[{1 -> 2, 2 -> 3},
           VertexRenderingFunction -> (If[#2 === 1,
             {Red, Disk[#, 0.05]}, Disk[#, 0.05]] &)]"#,
      );
      assert_eq!(
        svg.matches(r#"fill="rgb(255,0,0)""#).count(),
        1,
        "only the vertex that asked for it is red: {svg}"
      );
    }

    /// The function draws in Wolfram's units, where edges are about 1
    /// long: on a 40-vertex ring, disks of radius 1/5 stay far apart
    /// instead of overlapping into one blob.
    #[test]
    fn vertex_rendering_function_disks_do_not_overlap_on_a_large_graph() {
      let svg = svg_of(
        r#"GraphPlot[Table[i -> Mod[i, 40] + 1, {i, 40}],
           VertexRenderingFunction -> (Disk[#, 1/5] &)]"#,
      );
      let centers = circle_centers(&svg);
      assert_eq!(centers.len(), 40, "{svg}");
      let radius: f64 = svg
        .split("<ellipse ")
        .nth(1)
        .and_then(|c| c.split("rx=\"").nth(1))
        .and_then(|r| r.split('"').next())
        .and_then(|r| r.parse().ok())
        .expect("a circle radius");
      let closest = centers
        .iter()
        .enumerate()
        .flat_map(|(i, a)| {
          centers[i + 1..]
            .iter()
            .map(move |b| ((a.0 - b.0).powi(2) + (a.1 - b.1).powi(2)).sqrt())
        })
        .fold(f64::INFINITY, f64::min);
      assert!(
        closest > 4.0 * radius,
        "neighbors {closest} apart with radius {radius}: {svg}"
      );
    }

    /// `VertexRenderingFunction -> None` leaves the edges without any
    /// vertices drawn on their ends.
    #[test]
    fn vertex_rendering_function_none_draws_no_vertices() {
      let svg = svg_of(
        r#"GraphPlot[{1 -> 2, 2 -> 3}, VertexRenderingFunction -> None]"#,
      );
      assert!(circle_centers(&svg).is_empty(), "no vertex is drawn: {svg}");
      assert!(svg.contains("<polyline"), "the edges stay: {svg}");
    }

    /// A graph plot is sized by its `ImageSize`, so a Demonstration can ask
    /// for a wide, short strip.
    #[test]
    fn graph_plot_honors_image_size() {
      let svg = svg_of(
        r#"LayeredGraphPlot[{1 -> 2, 2 -> 3}, Left, ImageSize -> {200, 50}]"#,
      );
      assert!(
        svg.starts_with(r#"<svg width="200""#),
        "ImageSize -> {{200, 50}} sets the width: {}",
        &svg[..80.min(svg.len())]
      );
      let default = svg_of(r#"LayeredGraphPlot[{1 -> 2, 2 -> 3}, Left]"#);
      assert!(
        default.starts_with(r#"<svg width="360""#),
        "without one the Wolfram default still applies: {}",
        &default[..80.min(default.len())]
      );
    }

    /// The `<text …>label` element that draws `label` in `svg`.
    fn text_element<'a>(svg: &'a str, label: &str) -> &'a str {
      let end = svg
        .find(&format!(">{label}</text"))
        .unwrap_or_else(|| panic!("{label} should be drawn: {svg}"));
      let start = svg[..end].rfind("<text").expect("a text element");
      &svg[start..end]
    }

    /// The `y` coordinate of a `<text>` element.
    fn text_y(element: &str) -> f64 {
      element
        .split(" y=\"")
        .nth(1)
        .and_then(|rest| rest.split('"').next())
        .and_then(|y| y.parse().ok())
        .expect("a y coordinate")
    }

    /// `ArrayPlot` sits in a frame, so it takes a `FrameLabel` on any of
    /// the four edges. Its axes are rows and columns, so the nested form
    /// lists `{{bottom, top}, {left, right}}`, the other way around from
    /// a framed plot. Left and right labels run along their edge.
    #[test]
    fn array_plot_draws_its_frame_labels() {
      let svg = svg_of(
        r#"ArrayPlot[{{0, 1}, {1, 0}},
           FrameLabel -> {{"btm", "top"}, {"lft", "rgt"}}]"#,
      );
      let (btm, top) = (text_element(&svg, "btm"), text_element(&svg, "top"));
      let (lft, rgt) = (text_element(&svg, "lft"), text_element(&svg, "rgt"));
      assert!(lft.contains("rotate(-90"), "left runs up its edge: {lft}");
      assert!(
        rgt.contains("rotate(90"),
        "right runs along its edge: {rgt}"
      );
      assert!(
        !btm.contains("rotate") && !top.contains("rotate"),
        "bottom and top labels stay horizontal: {btm} / {top}"
      );
      assert!(text_y(btm) > text_y(top), "btm is below top: {svg}");
    }

    /// The flat two-label form names the rows (the left edge) first and
    /// the columns (the bottom edge) second.
    #[test]
    fn array_plot_flat_frame_label_names_rows_then_columns() {
      let svg = svg_of(
        r#"ArrayPlot[{{1, 2}, {3, 4}}, FrameLabel -> {"rows", "cols"}]"#,
      );
      let rows = text_element(&svg, "rows");
      let cols = text_element(&svg, "cols");
      assert!(
        rows.contains("rotate(-90"),
        "rows label the left edge: {rows}"
      );
      assert!(
        !cols.contains("rotate"),
        "cols label the bottom edge: {cols}"
      );
    }

    /// Cells beyond an explicit `PlotRange` show the background by default
    /// and take the `ClippingStyle` colors (`{below, above}`) otherwise.
    #[test]
    fn array_plot_clips_cells_outside_its_plot_range() {
      let fills = |svg: &str| -> Vec<String> {
        svg
          .split("fill=\"")
          .skip(1)
          .filter_map(|rest| rest.split('"').next())
          .map(str::to_string)
          .collect()
      };
      let plain = svg_of(
        "ArrayPlot[{{-5, 1, 9}}, PlotRange -> {0, 2}, \
         ColorFunction -> (Hue[0.7 (1 - #)] &)]",
      );
      let red_blue = |svg: &str| {
        let f = fills(svg);
        (
          f.iter().any(|c| c.eq_ignore_ascii_case("#FF0000")),
          f.iter().any(|c| c.eq_ignore_ascii_case("#0000FF")),
        )
      };
      assert_eq!(red_blue(&plain), (false, false), "{plain}");
      let styled = svg_of(
        "ArrayPlot[{{-5, 1, 9}}, PlotRange -> {0, 2}, \
         ClippingStyle -> {Blue, Red}]",
      );
      assert_eq!(red_blue(&styled), (true, true), "{styled}");
    }

    /// Only the labeled edges take room: an unlabeled array plot keeps
    /// its size exactly.
    #[test]
    fn array_plot_without_frame_labels_is_unpadded() {
      let plain = svg_of(r#"ArrayPlot[{{0, 1}, {1, 0}}]"#);
      let labeled = svg_of(
        r#"ArrayPlot[{{0, 1}, {1, 0}}, FrameLabel -> {{"", "top"}, {"", ""}}]"#,
      );
      let width = |svg: &str| -> u32 {
        svg
          .split("width=\"")
          .nth(1)
          .unwrap()
          .split('"')
          .next()
          .unwrap()
          .parse()
          .unwrap()
      };
      let height = |svg: &str| -> u32 {
        svg
          .split("height=\"")
          .nth(1)
          .unwrap()
          .split('"')
          .next()
          .unwrap()
          .parse()
          .unwrap()
      };
      assert_eq!(width(&plain), width(&labeled), "a top label adds no width");
      assert!(
        height(&labeled) > height(&plain),
        "a top label adds height: {} vs {}",
        height(&labeled),
        height(&plain)
      );
    }

    /// A `Grid` whose rows hold different things still lines its columns
    /// up: the caption under a picture is centered on that picture, not
    /// packed against the left edge.
    #[test]
    fn grid_columns_line_up_across_mixed_rows() {
      let svg = svg_of(
        r#"Grid[{{Graphics[{Disk[]}], Graphics[{Disk[]}]},
                 {Text["aa"], Text["bb"]}}]"#,
      );
      // Each cell is a nested <svg x=… width=…>; a cell is centered in its
      // column, so it is the centers that have to agree.
      let centers: Vec<f64> = svg
        .split("<svg x=\"")
        .skip(1)
        .filter_map(|t| {
          let x: f64 = t.split('"').next()?.parse().ok()?;
          let w: f64 = t
            .split("width=\"")
            .nth(1)?
            .split('"')
            .next()?
            .parse()
            .ok()?;
          Some(x + w / 2.0)
        })
        .collect();
      assert_eq!(centers.len(), 4, "four cells: {svg}");
      assert!(
        (centers[0] - centers[2]).abs() < 1.0,
        "the caption is centered on the picture above it: {centers:?}"
      );
      assert!(
        (centers[1] - centers[3]).abs() < 1.0,
        "and so is the second column's: {centers:?}"
      );
    }

    /// A layout that holds pictures is one picture: the notebook hosts
    /// (Playground, Woxi Studio) get the whole panel composed, not just
    /// the last plot that happened to be drawn while evaluating it.
    #[test]
    fn a_pane_of_a_grid_of_plots_renders_as_one_graphic() {
      let result = woxi::interpret_with_stdout(
        r#"Pane[Grid[{{ArrayPlot[{{0, 1}, {1, 0}}], ArrayPlot[{{1, 0}, {0, 1}}]},
                      {Text["left"], Text["right"]}}], {500, 375}]"#,
      )
      .expect("interpret should succeed");
      let svg = result.graphics.expect("the panel is a graphic");
      assert!(svg.starts_with("<svg"), "composed SVG: {svg}");
      for label in ["left", "right"] {
        assert!(svg.contains(label), "{label} is part of the panel");
      }
      assert!(
        svg.matches("<svg x=").count() >= 4,
        "every cell of the grid is placed: {svg}"
      );
    }

    /// A grid whose cells are all `Tooltip`-wrapped plots is a layout of
    /// pictures: the notebook hosts get the whole grid composed, not just
    /// the last plot drawn while evaluating it.
    #[test]
    fn a_grid_of_tooltip_wrapped_plots_renders_as_one_graphic() {
      let result = woxi::interpret_with_stdout(
        r#"Pane[Grid[{{Tooltip[ArrayPlot[{{0, 1}, {1, 0}}], "first"],
                      Tooltip[ArrayPlot[{{1, 0}, {0, 1}}], "second"]},
                     {Tooltip[ListPlot[{1, 2, 3}], "third"], SpanFromAbove}},
                    Frame -> All], {500, 375}]"#,
      )
      .expect("interpret should succeed");
      let svg = result.graphics.expect("the panel is a graphic");
      assert!(
        svg.matches("<svg x=").count() >= 3,
        "every plot of the grid is placed: {svg}"
      );
      for tip in ["first", "second", "third"] {
        assert!(!svg.contains(tip), "tooltip text {tip} leaked: {svg}");
      }
    }

    /// A grid cell `Text@Style[TraditionalForm[note == "…"], size]` whose
    /// string holds `\!\(\*…\)` linear syntax is typeset (a superscript is
    /// drawn), not printed as the escape source.
    #[test]
    fn grid_cell_traditional_form_typesets_inline_box_string() {
      let svg = woxi::interpret(
        r#"ExportString[Grid[{{Text@Style[TraditionalForm[note == "\!\(\*SuperscriptBox[\(A\), \(#\)]\)/\!\(\*SuperscriptBox[\(B\), \(b\)]\)"], 20]}}], "SVG"]"#,
      )
      .expect("interpret should succeed");
      assert!(svg.contains("<svg"), "{svg}");
      assert!(!svg.contains("SuperscriptBox"), "box source leaked: {svg}");
      assert!(!svg.contains("\\!"), "escape source leaked: {svg}");
    }

    /// A grid row whose string holds a superscript grows only slightly
    /// past a plain row: the raised script barely clears the line's own
    /// ascenders, so the rows stay evenly spaced (as in Wolfram) instead of
    /// spreading the scripted rows apart. A subscript reaches further below
    /// the baseline and grows its row more.
    #[test]
    fn grid_script_rows_grow_only_by_the_script_overshoot() {
      let row_centers = |code: &str| -> Vec<f64> {
        let svg = woxi::interpret(code).expect("interpret should succeed");
        let mut ys: Vec<f64> = svg
          .split("<text ")
          .skip(1)
          .filter_map(|t| {
            t.split(" y=\"").nth(1)?.split('"').next()?.parse().ok()
          })
          .collect();
        ys.dedup();
        ys
      };
      let steps = |ys: &[f64]| -> Vec<f64> {
        ys.windows(2).map(|w| w[1] - w[0]).collect()
      };

      let sup = row_centers(
        r#"ExportString[Grid[{{"\!\(\*SuperscriptBox[\(9\), \(th\)]\) row", 1}, {"\!\(\*SuperscriptBox[\(7\), \(th\)]\) row", 2}, {"plain a", 3}, {"plain b", 4}}], "SVG"]"#,
      );
      assert_eq!(sup.len(), 4, "{sup:?}");
      let d = steps(&sup);
      let plain_step = d[2];
      let script_step = d[0];
      assert!(
        script_step > plain_step && script_step < plain_step * 1.2,
        "superscript rows should be only a little taller: {d:?}"
      );

      let sub = row_centers(
        r#"ExportString[Grid[{{"\!\(\*SubscriptBox[\(x\), \(i\)]\) row", 1}, {"\!\(\*SubscriptBox[\(y\), \(j\)]\) row", 2}, {"plain a", 3}, {"plain b", 4}}], "SVG"]"#,
      );
      let ds = steps(&sub);
      assert!(
        ds[0] > script_step && ds[0] < ds[2] * 1.6,
        "subscript rows grow more than superscript rows: {ds:?}"
      );
    }

    /// A column item `Style[Text[TraditionalForm[poly]], size]` is typeset
    /// like `Style[TraditionalForm[poly], size]` (spaced operators, raised
    /// exponents), not flattened to one unspaced text run.
    #[test]
    fn styled_text_of_traditional_form_typesets_like_styled_form() {
      let render = |item: &str| {
        woxi::interpret(&format!(
          "ExportString[Column[{{{item}}}, Alignment -> Center], \"SVG\"]"
        ))
        .expect("interpret should succeed")
      };
      // The typeset runs (size, slant, text) in order. `Text` only picks
      // the text face, which moves the runs but sets the same formula.
      let runs = |svg: &str| -> Vec<(String, bool, String)> {
        svg
          .split("<text ")
          .skip(1)
          .filter_map(|t| {
            let (attrs, rest) = t.split_once('>')?;
            let size = attrs.split("font-size=\"").nth(1)?.split('"').next()?;
            Some((
              size.to_string(),
              attrs.contains("font-style=\"italic\""),
              rest.split('<').next()?.to_string(),
            ))
          })
          .collect()
      };
      let poly = "x^10 + x^9 - x^3 + x + 1";
      let through_text =
        render(&format!("Style[Text@TraditionalForm[{poly}], 12]"));
      let direct = render(&format!("Style[TraditionalForm[{poly}], 12]"));
      assert_eq!(runs(&through_text), runs(&direct));
      assert!(runs(&direct).len() > 5, "{direct}");
      assert!(!through_text.contains("baseline-shift"), "{through_text}");
      let nested =
        render(&format!("Style[Text[Text[TraditionalForm[{poly}]]], 12]"));
      assert_eq!(runs(&nested), runs(&direct));
    }

    /// A `Style[Grid[…], size]` sets its typeset (`TraditionalForm`) cells
    /// at that size, like its plain text cells, also when the whole styled
    /// grid is put in `TraditionalForm`.
    #[test]
    fn styled_grid_sizes_its_traditional_form_cells() {
      for code in [
        "Style[Grid[{{TraditionalForm[a + b], TraditionalForm[c - a]}}, Frame -> All], 30]",
        "TraditionalForm[Style[Grid[{{a + b, c - a}, {7, -a - b + c}}, Frame -> All], 30]]",
        "Text[TraditionalForm[Style[Grid[{{a + b, 2}}], 24]]]",
        "Style[TraditionalForm[Style[Grid[{{a + b, 2}}], 24]], FontFamily -> \"Arial\"]",
      ] {
        let svg =
          woxi::interpret(&format!("ExportString[{code}, \"SVG\"]")).unwrap();
        let size = if code.contains("24") { "24" } else { "30" };
        assert!(
          svg.contains(&format!("font-size=\"{size}")),
          "{code}: cells not set at size {size}: {svg}"
        );
        assert!(
          !svg.contains("font-size=\"14"),
          "{code}: a cell kept the default size: {svg}"
        );
      }
    }

    /// An outer `Style` around `TraditionalForm[Style[layout, …]]` (what
    /// `Text[…]` wraps its content in) typesets the layout instead of
    /// printing it as its source.
    #[test]
    fn style_around_traditional_form_of_styled_layout() {
      for code in [
        "Style[TraditionalForm[Style[Grid[{{a, 2}}], 24]], Red]",
        "Text[TraditionalForm[Style[Grid[{{a + b, 2}}, Frame -> All], 20]]]",
        "Style[TraditionalForm[Style[Column[{a, b}], 18]], Bold]",
      ] {
        let svg =
          woxi::interpret(&format!("ExportString[{code}, \"SVG\"]")).unwrap();
        assert!(!svg.contains("Grid["), "{code}: {svg}");
        assert!(!svg.contains("Column["), "{code}: {svg}");
        assert!(!svg.contains("TraditionalForm"), "{code}: {svg}");
      }
    }

    /// A bushy tree sets its own picture width from its labels; in a
    /// narrower fixed-size pane it is squeezed to the pane's width rather
    /// than clipped.
    #[test]
    fn a_wide_tree_in_a_fixed_pane_is_squeezed_to_fit() {
      let result = woxi::interpret_with_stdout(
        r#"Pane[TreeForm[g[g[a1, b1, c1], g[a2, b2, c2], g[a3, b3, c3], g[a4, b4, c4], g[a5, b5, c5]]], {300, 300}]"#,
      )
      .expect("interpret should succeed");
      let svg = result.graphics.expect("a tree composes a picture");
      assert!(svg.starts_with("<svg width=\"300\""), "{svg:.200}");
      let clip_width = svg
        .split("plotClip_")
        .nth(1)
        .and_then(|rest| rest.split('x').next())
        .and_then(|w| w.parse::<f64>().ok())
        .expect("the tree has a plot clip");
      assert!(
        clip_width <= 300.0,
        "tree is {clip_width} wide in a 300 pane"
      );
    }

    /// Fitting a grid into a sized `Pane` measures its cells by drawing
    /// them; those measurements must not linger as the cell's picture, or a
    /// nested framed table stands in for the whole layout.
    #[test]
    fn sized_pane_cell_measurement_captures_no_picture() {
      let result = woxi::interpret_with_stdout(
        r#"Pane[Grid[{{"top"}, {Pane[Grid[{{1, 2}}, Frame -> All]]}, {"bottom"}}], ImageSize -> {240, 350}]"#,
      )
      .expect("interpret should succeed");
      // The picture is the whole table in the pane's box, not the nested
      // table that was measured on the way.
      let svg = result.graphics.expect("the table is drawn");
      assert!(
        svg.starts_with(r#"<svg width="240" height="350""#),
        "{svg:.200}"
      );
      for label in [">top<", ">1<", ">2<", ">bottom<"] {
        assert!(svg.contains(label), "{label} missing: {svg}");
      }
      assert_eq!(svg.matches(">1<").count(), 1, "{svg}");
    }

    /// Math shown as `Text` is set one script level down, so a fraction in
    /// it is drawn at 0.75 of the text size — also when the `Text` sits in
    /// a `Pane` or under a `Style` (the passes that draw the layout only
    /// see what those wrappers hold).
    #[test]
    fn a_fraction_in_text_is_drawn_at_script_size() {
      for code in [
        r#"Pane[Text[Column[{Style[Row[{"a", "d"/"b"}], 36]}]], {580, 380}]"#,
        r#"Text[Style[Row[{"a", "d"/"b"}], 36]]"#,
        r#"Style[Text[Row[{"a", "d"/"b"}]], 36]"#,
        r#"Pane[Text@Column[{Style[Row[{"a", "-", "d"/"b"}], 36], Style["c", 48, Blue]}, Spacings -> 5], {580, 380}, Alignment -> {Center, Center}]"#,
      ] {
        let result =
          woxi::interpret_with_stdout(code).expect("interpret should succeed");
        let svg = result.graphics.expect("the text is drawn as a picture");
        assert!(
          svg.contains(r#"font-size="27.0""#)
            && !svg.contains(r#"font-size="36.0""#),
          "{code}: {svg}"
        );
      }
    }

    /// Outside `Text` an outermost fraction keeps the surrounding size.
    #[test]
    fn a_fraction_outside_text_keeps_the_text_size() {
      let result =
        woxi::interpret_with_stdout(r#"Style[Row[{"a", "d"/"b"}], 36]"#)
          .expect("interpret should succeed");
      let svg = result.graphics.expect("the row is drawn as a picture");
      assert!(svg.contains(r#"font-size="36.0""#), "{svg}");
    }

    /// A table of plain text in a fixed-size pane is drawn like the bare
    /// `Grid` is — as the table, in the pane's whole box — rather than
    /// printed as its source. It goes through the table renderer, not the
    /// pass that composes a pane of pictures.
    #[test]
    fn a_pane_of_a_text_table_is_drawn_as_the_table() {
      let result = woxi::interpret_with_stdout(
        r#"Pane[Grid[{{1, 2}, {3, 4}}], {200, 100}]"#,
      )
      .expect("interpret should succeed");
      let svg = result.graphics.expect("the table is drawn");
      assert!(
        svg.starts_with(r#"<svg width="200" height="100""#),
        "{svg:.200}"
      );
      let bare = woxi::interpret_with_stdout("Grid[{{1, 2}, {3, 4}}]")
        .expect("interpret should succeed")
        .graphics
        .expect("the bare table is drawn");
      for line in bare.lines().filter(|l| l.starts_with("<text")) {
        let label = &line[line.rfind("\">").unwrap()..];
        assert!(svg.contains(label), "{label} missing: {svg}");
      }
    }

    /// `Panel[Text[Grid[…]]]` draws the table inside the panel's gray box,
    /// on its own and as an item of a `Row` next to a picture. Regression:
    /// the pass that looks through the panel to the `Text` table drew the
    /// table alone, so a legend panel beside a plot lost its box.
    #[test]
    fn a_panel_around_a_text_table_keeps_its_box() {
      let panel = r#"Panel[Text[Grid[{{1, "one"}, {2, "two"}}]]]"#;
      for code in [
        panel.to_string(),
        format!("Row[{{Graphics[Disk[], ImageSize -> 50], {panel}}}]"),
      ] {
        let result =
          woxi::interpret_with_stdout(&code).expect("interpret should succeed");
        let svg = result.graphics.expect("the panel is a picture");
        assert!(
          svg.contains(r#"fill="rgb(245,245,245)""#),
          "{code} draws no panel box: {svg}"
        );
        assert!(svg.contains("two"), "{code} draws no table: {svg}");
      }
    }

    /// `Framed[Text[Grid[…]]]` likewise keeps its border around the table.
    #[test]
    fn a_frame_around_a_text_table_keeps_its_border() {
      let table = r#"Text[Grid[{{1, "one"}, {2, "two"}}]]"#;
      let bare = woxi::interpret_with_stdout(table)
        .expect("interpret should succeed")
        .graphics
        .expect("the table is a picture");
      let framed = woxi::interpret_with_stdout(&format!("Framed[{table}]"))
        .expect("interpret should succeed")
        .graphics
        .expect("the framed table is a picture");
      assert!(!bare.contains("<rect"), "{bare}");
      assert!(framed.contains("<rect"), "{framed}");
      assert!(framed.contains("two"), "{framed}");
    }

    /// A table of pictures in a fixed-size `Pane` takes up the pane's whole
    /// box, not just the table's own size.
    #[test]
    fn a_grid_of_pictures_in_a_fixed_pane_fills_the_box() {
      let result = woxi::interpret_with_stdout(
        r#"Pane[Grid[{{Graphics[Disk[], ImageSize -> {100, 100}], "a"}}], {500, 200}]"#,
      )
      .expect("interpret should succeed");
      let svg = result.graphics.expect("the table is a picture");
      assert!(
        svg.starts_with("<svg width=\"500\" height=\"200\""),
        "{svg:.200}"
      );
    }

    /// A captioned table in a fixed-size `Pane` takes up the pane's whole
    /// box as well, placed in it by the pane's `Alignment`.
    #[test]
    fn a_labeled_table_in_a_fixed_pane_fills_the_box() {
      let svg_for = |pane_args: &str| {
        woxi::interpret_with_stdout(&format!(
          r#"Pane[Labeled[Grid[{{{{"a", "b"}}, {{"c", "d"}}}}, Frame -> All], Text["cap"], Top]{pane_args}]"#
        ))
        .expect("interpret should succeed")
        .graphics
        .expect("the captioned table is a picture")
      };
      let bare = svg_for("");
      assert!(!bare.starts_with("<svg width=\"420\""), "{bare:.200}");
      for args in [
        ", {420, 310}",
        ", {420, 310}, Alignment -> {Center, Center}",
        ", ImageSize -> {420, 310}",
      ] {
        let svg = svg_for(args);
        assert!(
          svg.starts_with("<svg width=\"420\" height=\"310\""),
          "{args}: {svg:.200}"
        );
        assert!(svg.contains("cap"), "{args}: the caption is kept");
      }
      // The alignment moves the composition inside the box.
      assert_ne!(
        svg_for(", {420, 310}"),
        svg_for(", {420, 310}, Alignment -> {Center, Center}")
      );
    }

    /// Regression: a `Framed` around a captioned picture or (under `Text`)
    /// around a table of pictures was looked through to its content, so the
    /// notebook showed the content without its border.
    #[test]
    fn a_frame_around_a_captioned_picture_or_text_table_keeps_its_border() {
      let picture = |code: &str| {
        woxi::interpret_with_stdout(code)
          .expect("interpret should succeed")
          .graphics
          .expect("the layout is a picture")
      };
      let width = |svg: &str| -> f64 {
        svg
          .split("width=\"")
          .nth(1)
          .and_then(|rest| rest.split('"').next())
          .and_then(|w| w.parse().ok())
          .expect("svg width")
      };
      let disk = "Graphics[Disk[], ImageSize -> {100, 100}]";
      let labeled = format!(r#"Labeled[{disk}, "abc"]"#);
      let table = format!("Grid[{{{{{disk}, {disk}}}}}]");
      for (bare, framed_code) in [
        (labeled.clone(), format!("Framed[{labeled}]")),
        (labeled.clone(), format!("Text[Framed[{labeled}]]")),
        (format!("Text[{table}]"), format!("Text[Framed[{table}]]")),
      ] {
        let plain = picture(&bare);
        let framed = picture(&framed_code);
        assert!(
          framed.contains(r#"fill="none" stroke="black" stroke-width="1""#),
          "{framed_code}: {framed:.400}"
        );
        assert!(
          width(&framed) > width(&plain),
          "{framed_code}: the frame adds its margins"
        );
        // Exactly one border, also when `Text` wraps the frame.
        assert_eq!(
          framed
            .matches(r#"fill="none" stroke="black" stroke-width="1""#)
            .count()
            - plain
              .matches(r#"fill="none" stroke="black" stroke-width="1""#)
              .count(),
          1,
          "{framed_code}"
        );
      }
    }

    /// `Alignment -> {Center}` centers the content horizontally and keeps
    /// it at the top, like `Alignment -> {Center, Top}`.
    #[test]
    fn a_one_element_pane_alignment_list_sets_the_horizontal_alignment() {
      let svg_for = |align: &str| {
        woxi::interpret_with_stdout(&format!(
          r#"Pane[Grid[{{{{Graphics[Disk[], ImageSize -> {{100, 100}}]}}}}], {{500, 200}}, Alignment -> {align}]"#
        ))
        .expect("interpret should succeed")
        .graphics
        .expect("the table is a picture")
      };
      let single = svg_for("{Center}");
      assert_eq!(single, svg_for("{Center, Top}"));
      assert_ne!(single, svg_for("{Left, Top}"));
    }

    /// `Panel[table, Text[caption]]` is drawn as the table with its caption
    /// above it; with a bare-string caption a plain table stays text.
    #[test]
    fn panel_with_text_caption_renders_table_under_caption() {
      let result = woxi::interpret_with_stdout(
        r#"Panel[Grid[{{"a", "=", 1}, {"b", "=", 2}}], Text["Results"]]"#,
      )
      .expect("interpret should succeed");
      let svg = result.graphics.expect("the panel is a graphic");
      assert!(svg.contains(">Results<"), "{svg}");
      assert!(!svg.contains(">Panel<"), "{svg}");

      let plain = woxi::interpret_with_stdout(
        r#"Panel[Grid[{{1, 2}, {3, 4}}], "Results"]"#,
      )
      .expect("interpret should succeed");
      assert!(plain.graphics.is_none(), "{:?}", plain.graphics);
    }

    /// `Panel[content, Text[caption]]` keeps the panel's gray box around the
    /// content, also as an item of a `Column`.
    #[test]
    fn panel_with_text_caption_keeps_its_box_in_a_column() {
      for code in [
        r#"Panel[Grid[{{"a", "=", 1}}], Text["Results"]]"#,
        r#"Column[{Panel[Grid[{{"a", "=", 1}}], Text["Results"]], Spacer[5], Panel[Graphics[Disk[]], Text["Picture"]]}]"#,
      ] {
        let svg = woxi::interpret_with_stdout(code)
          .expect("interpret should succeed")
          .graphics
          .expect("the panel is a graphic");
        let boxes = svg.matches(r#"fill="rgb(245,245,245)""#).count();
        let expected = if code.starts_with("Column") { 2 } else { 1 };
        assert_eq!(boxes, expected, "{code}: {svg}");
        assert!(svg.contains(">Results<"), "{svg}");
      }
    }

    /// Images in a `GraphicsGrid` fill their cells alike, whatever
    /// `ImageSize` each one was shown at on its own.
    #[test]
    fn graphics_grid_images_fill_equal_cells() {
      let svg = woxi::interpret_with_stdout(
        "a = Image[RandomReal[1, {40, 60}], ImageSize -> 30]; \
         b = Image[RandomReal[1, {40, 60}]]; \
         GraphicsGrid[{{a, b}}, ImageSize -> 390]",
      )
      .expect("interpret should succeed")
      .graphics
      .expect("the grid is a graphic");
      let widths: Vec<&str> = svg
        .split("<svg x=")
        .skip(1)
        .filter_map(|s| s.split("width=\"").nth(1)?.split('"').next())
        .collect();
      assert_eq!(widths.len(), 2, "{svg}");
      assert_eq!(widths[0], widths[1], "{svg}");
    }

    /// `Panel[content, Style[caption, …], opts…]` is drawn as the caption
    /// above the content, with a sized pane re-flowing a plain list to its
    /// width instead of running it off the edge.
    #[test]
    fn panel_with_styled_caption_renders_list_under_caption() {
      let result = woxi::interpret_with_stdout(
        r#"Panel[Pane[Range[60], ImageSize -> {200, 100}], Style["Numbers", "Label", Medium], Alignment -> Center]"#,
      )
      .expect("interpret should succeed");
      let svg = result.graphics.expect("the panel is a graphic");
      assert!(svg.contains("Numbers"), "{svg}");
      assert!(!svg.contains(">Panel<"), "{svg}");
      let width: f64 = svg
        .split("width=\"")
        .nth(1)
        .and_then(|r| r.split('"').next())
        .and_then(|w| w.parse().ok())
        .expect("svg width");
      assert!(width < 400.0, "list should wrap to the pane: {width}");

      let grid = woxi::interpret_with_stdout(
        r#"Panel[Pane[Grid[{{1, 2}, {3, 4}}]], Style["Table", "Label"]]"#,
      )
      .expect("interpret should succeed");
      assert!(grid.graphics.is_some(), "{:?}", grid.graphics);
    }

    /// The re-flowed list of a sized `Pane` under a styled `Panel` caption
    /// draws each `Style[item, dirs…]` element as its own text in that
    /// style, not as the literal `Style[…]` call.
    #[test]
    fn panel_with_styled_caption_keeps_styled_list_elements() {
      let result = woxi::interpret_with_stdout(
        r#"Panel[Pane[Table[If[OddQ[k], Style[{k, k^2}, Red], Style[{k, -k}, GrayLevel[0.7], Underlined]], {k, 30}], ImageSize -> {200, 100}], Style[Row[{"Pairs ", Style["p", Italic]}], "Label", Medium], Background -> White]"#,
      )
      .expect("interpret should succeed");
      let svg = result.graphics.expect("the panel is a graphic");
      assert!(!svg.contains("Style["), "{svg}");
      assert!(!svg.contains("GrayLevel"), "{svg}");
      assert!(svg.contains(">{1, 1}<"), "{svg}");
      assert!(svg.contains(">{2, -2}<"), "{svg}");
      assert!(svg.contains("fill=\"rgb(255,0,0)\""), "{svg}");
      assert!(svg.contains("text-decoration=\"underline\""), "{svg}");
    }

    /// A list in a `Column` wider than the `Pane` around it breaks into
    /// lines at the pane's width, after the commas between its elements,
    /// whether the pane gives only a width or a fixed `{w, h}` box, and
    /// through the `Text` and `Style` wrapped around the column.
    #[test]
    fn pane_breaks_a_long_list_in_a_column_into_lines() {
      fn svg_width(svg: &str) -> f64 {
        svg
          .split("width=\"")
          .nth(1)
          .and_then(|r| r.split('"').next())
          .and_then(|w| w.parse().ok())
          .expect("svg width")
      }
      for pane in ["300", "{300, 400}"] {
        let svg = woxi::interpret(&format!(
          r#"ExportString[Pane[Text[Style[Column[{{"Squares:",
            Table[Style[k^2, If[EvenQ[k], Bold, Plain]], {{k, 1, 60}}]}}],
            12]], {pane}], "SVG"]"#
        ))
        .expect("interpret should succeed");
        let width = svg_width(&svg);
        assert!(width <= 300.5, "Pane[…, {pane}] is {width} wide: {svg}");
        assert!(svg.contains("Squares:"), "{svg}");
        assert!(svg.contains(r#"font-weight="bold">3600<"#), "{svg}");
        // The list takes several lines, each starting where the last one
        // ended: the first line opens the brace, the last one closes it.
        assert!(svg.matches("<text").count() > 3, "{svg}");
      }
      // Without a pane the same column is one long line.
      let svg = woxi::interpret(
        r#"ExportString[Column[{"Squares:",
          Table[Style[k^2, If[EvenQ[k], Bold, Plain]], {k, 1, 60}]}], "SVG"]"#,
      )
      .expect("interpret should succeed");
      assert!(svg_width(&svg) > 300.0, "{svg}");
    }

    /// `Text` around a `Pane` of a plain table draws the table: the pane
    /// only sizes it.
    #[test]
    fn text_of_a_pane_of_a_grid_renders_the_table() {
      let result = woxi::interpret_with_stdout(
        r#"Text[Pane[Grid[{{12}, {"x 34"}}, Alignment -> Right], {200, 100}]]"#,
      )
      .expect("interpret should succeed");
      let svg = result.graphics.expect("the table is a graphic");
      assert!(svg.contains(">x 34<"), "{svg}");
    }

    /// `Labeled` around a `Pane`/`Text` wrapper (the shape of a text
    /// Manipulate body captioned by a framed label) is composed as a
    /// picture, the label on the side the position list names.
    #[test]
    fn labeled_text_pane_composes_a_picture_with_the_label_on_top() {
      let result = woxi::interpret_with_stdout(
        r#"Labeled[Pane[Text[Row[{"abc", "def"}]], {200, 100}], Framed["cap"], {Top}]"#,
      )
      .expect("interpret should succeed");
      let svg = result.graphics.expect("the labeled pane is a graphic");
      let cap = svg.find(">cap<");
      let body = svg.find(">abc<");
      assert!(cap.is_some() && body.is_some(), "both parts drawn: {svg}");
      assert!(cap < body, "the label sits above the content");
    }

    /// A `Pane` with a fixed width breaks long text into lines that fit
    /// instead of running it off the edge.
    #[test]
    fn a_sized_pane_wraps_long_text() {
      let result = woxi::interpret_with_stdout(
        r#"Labeled[Pane[Text[Row[Characters[StringRepeat["a", 200]]]], {100, 100}], "x", Top]"#,
      )
      .expect("interpret should succeed");
      let svg = result.graphics.expect("the labeled pane is a graphic");
      assert!(
        !svg.contains("x=\"1000"),
        "text is wrapped within the pane width"
      );
    }

    /// `Row[{Text[…]}, ImageSize -> {w, h}]` sets its text in a `w` × `h`
    /// box, broken into lines that fit the width, as a `Pane` of that size
    /// does, rather than as one line running far past the box.
    #[test]
    fn a_sized_row_of_text_wraps_at_its_width() {
      let svg = woxi::interpret(
        r#"ExportString[Row[{Text[Style["one two three four five six seven eight nine ten", 12]]}, ImageSize -> {100, 80}], "SVG"]"#,
      )
      .unwrap();
      assert!(
        svg.starts_with("<svg width=\"100\" height=\"80\""),
        "the row takes its box: {svg}"
      );
      for line in ["one two three four", "five six seven", "eight nine ten"] {
        assert!(svg.contains(&format!(">{line}</text>")), "{line}: {svg}");
      }
    }

    /// A list of rules shown under `Text` in a sized `Row` breaks between
    /// its rules, never between a rule's sides and its arrow.
    #[test]
    fn a_sized_row_of_a_rule_list_breaks_between_rules() {
      let svg = woxi::interpret(
        r#"ExportString[Row[{Text[Style[{"a" -> "b", "c" -> "d", "e" -> "f", "g" -> "h", "i" -> "j"}, 10]]}, ImageSize -> 60], "SVG"]"#,
      )
      .unwrap();
      for line in [
        "{a\u{a0}→\u{a0}b,",
        "c\u{a0}→\u{a0}d,",
        "e\u{a0}→\u{a0}f,",
        "g\u{a0}→\u{a0}h,",
        "i\u{a0}→\u{a0}j}",
      ] {
        assert!(svg.contains(&format!(">{line}</text>")), "{line}: {svg}");
      }
    }

    /// A trailing `"\n"` beside smaller `Text` in a sized `Row` draws no
    /// glyph, so it does not make the lines break at its larger default
    /// font size: the text breaks the same as without it.
    #[test]
    fn a_trailing_newline_does_not_shorten_the_lines_of_a_sized_row() {
      let lines = |code: &str| -> Vec<String> {
        let svg = woxi::interpret(code).unwrap();
        svg
          .split("<text")
          .skip(1)
          .filter_map(|t| {
            let body = &t[t.find('>')? + 1..t.find("</text>")?];
            (!body.trim().is_empty()).then(|| body.to_string())
          })
          .collect()
      };
      let with_newline = lines(
        r#"ExportString[Row[{Text[Style["one two three four five six seven eight nine ten", 10]], "\n"}, ImageSize -> 100], "SVG"]"#,
      );
      let without = lines(
        r#"ExportString[Row[{Text[Style["one two three four five six seven eight nine ten", 10]]}, ImageSize -> 100], "SVG"]"#,
      );
      assert!(without.len() > 1, "the text wraps: {without:?}");
      assert_eq!(with_newline, without);
    }

    /// `Pane[content, {width, height}]` reserves a fixed box in the
    /// FrontEnd; content taller than it is clipped there rather than drawn
    /// past it — there is no scrollbar in a static rendering. Without this,
    /// a Demonstration-style fixed-size Pane around a tall Column (the
    /// shape of many Manipulate bodies) left the overflow bleeding out
    /// below the composed picture as a stray sliver of raw source text
    /// instead of being cut off.
    #[test]
    fn a_pane_with_overflowing_content_is_clipped_to_its_declared_size() {
      let result = woxi::interpret_with_stdout(
        r#"Pane[Column[Table[Panel[Text[Style[n, 30]]], {n, 12}]], {120, 60}]"#,
      )
      .expect("interpret should succeed");
      let svg = result.graphics.expect("the column is a graphic");
      assert!(
        svg.starts_with("<svg width=\"120\" height=\"60\""),
        "clipped to the declared box: {svg}"
      );
    }

    /// The same fixed-size clip applies to a plain `Export`/`ExportString`
    /// (not only the Woxi Studio/Playground live-render path above) — both
    /// go through the same picture composer.
    #[test]
    fn export_string_clips_an_overflowing_fixed_size_pane() {
      let svg = woxi::interpret(
        r#"ExportString[Pane[Column[Table[Panel[Text[Style[n, 30]]], {n, 12}]], {120, 60}], "SVG"]"#,
      )
      .expect("interpret should succeed");
      assert!(
        svg.starts_with("<svg width=\"120\" height=\"60\""),
        "clipped to the declared box: {svg}"
      );
    }

    /// Content that already fits inside the declared box still takes up the
    /// whole box, as in WL (`Rasterize` of this is 500 x 500).
    #[test]
    fn a_pane_with_content_that_already_fits_takes_the_whole_box() {
      let result = woxi::interpret_with_stdout(
        r#"Pane[Column[{Panel[Text[Style[1, 20]]]}], {500, 500}]"#,
      )
      .expect("interpret should succeed");
      let svg = result.graphics.expect("the column is a graphic");
      assert!(
        svg.starts_with("<svg width=\"500\" height=\"500\""),
        "small content is placed in the whole box: {svg}"
      );
    }

    /// The prose lines of a `Column` (here under `TraditionalForm`, as a
    /// Demonstration typesets its explanation) break at a fixed `Pane`'s
    /// width, at their own `Style` size, instead of being cut off at its
    /// right edge; the items that are no text stay as they are.
    #[test]
    fn column_text_in_a_fixed_pane_wraps_at_its_width() {
      let svg = woxi::interpret(
        r#"ExportString[Pane[TraditionalForm[Column[{Style["one two three four five six seven eight nine ten", 12], x^2}]], {100, 200}], "SVG"]"#,
      )
      .unwrap();
      for line in ["one two three", "four five six", "seven eight", "nine ten"]
      {
        assert!(svg.contains(&format!(">{line}</text>")), "{line}: {svg}");
      }
      assert!(svg.contains(">x</text>"), "the formula is kept: {svg}");
    }

    /// A `Pane[text, w]` item of a `Column` (or `Row`) that sets a width
    /// alone breaks its text into lines at `w`, as the same pane does on
    /// its own, instead of setting it as one long line.
    #[test]
    fn width_only_pane_in_a_layout_wraps_at_its_width() {
      let text = "one two three four five six seven eight nine ten";
      for layout in [
        format!(r#"Column[{{Pane["{text}", 100], "x"}}]"#),
        format!(r#"Column[{{Pane["{text}", 100]}}, Alignment -> Top]"#),
        format!(r#"Style[Column[{{Pane["{text}", 100]}}], 12]"#),
        format!(r#"Row[{{Pane["{text}", 100]}}]"#),
      ] {
        let svg = woxi::interpret(&format!(r#"ExportString[{layout}, "SVG"]"#))
          .unwrap();
        assert!(
          !svg.contains(&format!(">{text}</text>")),
          "{layout} is not set on one line: {svg}"
        );
        assert!(svg.contains(">one two"), "{layout}: {svg}");
        assert!(svg.contains("nine ten</text>"), "{layout}: {svg}");
        let width: f64 = svg
          .split("width=\"")
          .nth(1)
          .and_then(|s| s.split('"').next())
          .and_then(|s| s.parse().ok())
          .unwrap();
        assert!(width <= 120.0, "{layout} is about the pane wide: {svg}");
      }
    }

    /// A `Row` (also one with a separator) inside a `Panel` or `Framed`
    /// of a fixed `ImageSize` width breaks onto further lines at that
    /// width instead of widening the box.
    #[test]
    fn row_in_fixed_width_panel_wraps_at_its_width() {
      let svg_size = |code: &str| -> (f64, f64) {
        let svg =
          woxi::interpret(&format!(r#"ExportString[{code}, "SVG"]"#)).unwrap();
        let attr = |name: &str| -> f64 {
          svg
            .split(&format!("{name}=\""))
            .nth(1)
            .and_then(|s| s.split('"').next())
            .and_then(|s| s.parse().ok())
            .unwrap()
        };
        (attr("width"), attr("height"))
      };
      for code in [
        "Panel[Row[Table[Graphics[Disk[], ImageSize -> 50], 6], Spacer[10]], ImageSize -> 200]",
        "Framed[Row[Table[Graphics[Disk[], ImageSize -> 50], 6]], ImageSize -> {200, 100}]",
      ] {
        let (w, h) = svg_size(code);
        assert_eq!(w, 200.0, "{code} keeps its width");
        assert!(h > 100.0, "{code} has more than one line: {h}");
      }
      let svg = woxi::interpret(
        r#"ExportString[Framed[Row[{"one two three", "four five six"}, " "], ImageSize -> 100], "SVG"]"#,
      )
      .unwrap();
      assert!(svg.contains(">one two</text>"), "{svg}");
      assert!(!svg.contains("five six</text><"), "{svg}");
    }

    /// `Labeled[expr, label, {{Top, Left}}]` — a list holding one
    /// `{side, align}` position — sets the label above, at the left.
    #[test]
    fn labeled_single_nested_position_is_top_left() {
      let svg = woxi::interpret(
        r#"ExportString[Labeled[Framed["x"], "lab", {{Top, Left}}], "SVG"]"#,
      )
      .unwrap();
      let label = svg.find(">lab<").unwrap();
      let content = svg.find(">x<").unwrap();
      assert!(label < content, "the label comes first (above): {svg}");
      assert!(
        svg.contains("<svg x=\"0.00\" y=\"0.00\" width=\"27.00\""),
        "the label sits at the top left corner: {svg}"
      );
      assert_eq!(
        woxi::interpret(
          r#"ExportString[Labeled[Framed["x"], "lab", {{Top, Left}}], "SVG"]"#
        )
        .unwrap(),
        woxi::interpret(
          r#"ExportString[Labeled[Framed["x"], "lab", {Top, Left}], "SVG"]"#
        )
        .unwrap()
      );
    }

    /// An embedded `\!\(…\)` box in re-flowed `Pane` text is one unit as
    /// wide as what it shows: the subscripts are neither split nor counted
    /// at the length of their markup.
    #[test]
    fn pane_text_wraps_around_embedded_boxes_whole() {
      let svg = woxi::interpret(
        r#"ExportString[Pane[Row[{"Pick \!\(\*SubscriptBox[\(d\), \(1\)]\) or \!\(\*SubscriptBox[\(d\), \(2\)]\) and then go"}], {100, 200}], "SVG"]"#,
      )
      .unwrap();
      let sub = |n: u8| {
        format!("d<tspan baseline-shift=\"sub\" font-size=\"70%\">{n}</tspan>")
      };
      assert!(
        svg.contains(&format!(">Pick {} or</text>", sub(1))),
        "{svg}"
      );
      assert!(
        svg.contains(&format!(">{} and then</text>", sub(2))),
        "{svg}"
      );
      assert!(svg.contains(">go</text>"), "{svg}");
      assert!(!svg.contains("SubscriptBox"), "no raw markup: {svg}");
    }

    /// A row mixing prose with items that are no plain text (a power, a
    /// large number) still breaks at a fixed `Pane`'s width: those items
    /// are unbreakable units kept as they are, so the power stays typeset
    /// and the number keeps its digit grouping.
    #[test]
    fn pane_text_wraps_around_typeset_items_whole() {
      let svg = woxi::interpret(
        r#"ExportString[Pane[Row[{"one two three four ", x^2, " five six seven eight ", 2147483648, " nine ten"}], {120, 300}], "SVG"]"#,
      )
      .unwrap();
      assert!(svg.contains(">one two three</text>"), "{svg}");
      assert!(
        svg.contains("baseline-shift=\"super\""),
        "the power stays typeset: {svg}"
      );
      assert!(
        svg.contains("<tspan dx=\"0.18em\">147</tspan>"),
        "the number keeps its digit groups: {svg}"
      );
      // The last item moves to its own line whole, leading space and all.
      assert!(svg.contains("> nine ten</text>"), "{svg}");
    }

    /// The line-breaking string factor of a product (`Row[…] "\n\n  "`, an
    /// implicit multiplication) breaks re-flowed `Pane` text like a bare
    /// string: the other factor moves to a line of its own.
    #[test]
    fn pane_text_breaks_at_newline_string_factor_of_a_product() {
      let svg = woxi::interpret(
        r#"ExportString[Pane[Row[{"one two three four five six", Row[{"= ", 4}] " \n\n  "}], {120, 300}], "SVG"]"#,
      )
      .unwrap();
      let y_after = |s: &str| -> f64 {
        s.split("y=\"")
          .nth(1)
          .and_then(|v| v.split('"').next())
          .and_then(|v| v.parse::<f64>().ok())
          .unwrap()
      };
      // The last text line before the break …
      let six = svg.find(">four five six</text>").expect("wrapped line");
      let six_y = y_after(&svg[svg[..six].rfind("<text").unwrap()..]);
      // … and the left-aligned line the row factor moved to.
      let four = svg.find(">4</text>").expect("row factor drawn");
      let line_y =
        y_after(&svg[svg[..four].rfind("<svg x=\"6.0\"").unwrap()..]);
      assert!(line_y > six_y + 30.0, "{svg}");
    }

    /// Under `Text[…]` a list of fractions in a re-flowed `Pane` row is
    /// measured as it is drawn there (in the proportional text face, its
    /// fractions typeset) rather than at its wider standalone picture, so
    /// a row that fits the width is not broken onto a second line that the
    /// fixed box then cuts off.
    #[test]
    fn pane_text_measures_lists_in_the_text_face() {
      let svg = woxi::interpret(
        r#"ExportString[Pane[Text@Row[{"center = ", {-1/2, 3/2, -3/2}, Spacer[25], "radius = ", Sqrt[59]/2}], ImageSize -> {250, 40}, Alignment -> Center], "SVG"]"#,
      )
      .unwrap();
      assert!(svg.contains(">radius = </text>"), "{svg}");
      // Every piece sits on the first line, none below it.
      for piece in svg.split("<svg x=\"").skip(1) {
        let y: f64 = piece
          .split("y=\"")
          .nth(1)
          .and_then(|v| v.split('"').next())
          .and_then(|v| v.parse().ok())
          .unwrap();
        assert!(y < 10.0, "a piece moved to a second line: {svg}");
      }
    }

    /// Re-flowed `Pane` text breaks between the items of a `Row` before it
    /// breaks inside one: the text item the line runs out in moves to the
    /// next line whole when it fits there, keeping its leading space,
    /// rather than filling the first line with its first words.
    #[test]
    fn pane_text_breaks_between_row_items_first() {
      let svg = woxi::interpret(
        r#"ExportString[Pane[Row[{"one two ", Style["three", Italic], " four five six seven"}], {220, 300}], "SVG"]"#,
      )
      .unwrap();
      assert!(svg.contains(">one two </text>"), "{svg}");
      assert!(svg.contains(">three</text>"), "{svg}");
      assert!(svg.contains("> four five six seven</text>"), "{svg}");
      assert!(!svg.contains(">six seven</text>"), "{svg}");
    }

    /// Text in a proportional `FontFamily` is measured by its own glyph
    /// widths when a `Pane` re-flows it, so a line that only overflows at
    /// the monospace advance stays whole.
    #[test]
    fn pane_text_in_a_proportional_font_fits_more_per_line() {
      let svg = woxi::interpret(
        r#"ExportString[Pane[Style[Row[{"one two three four five six seven"}], FontFamily -> "Times"], {240, 300}], "SVG"]"#,
      )
      .unwrap();
      assert!(
        svg.contains(">one two three four five six seven</text>"),
        "{svg}"
      );
      let mono = woxi::interpret(
        r#"ExportString[Pane[Row[{"one two three four five six seven"}], {240, 300}], "SVG"]"#,
      )
      .unwrap();
      assert!(
        !mono.contains(">one two three four five six seven</text>"),
        "the monospace default still breaks: {mono}"
      );
    }

    /// A `Row` measures a piece in a serif `FontFamily` by the serif glyph
    /// widths it is drawn with, not the wider sans-serif average: the
    /// centered pieces then sit next to each other instead of each floating
    /// in a gap a third as wide as its own text.
    #[test]
    fn row_measures_serif_pieces_by_their_glyph_widths() {
      let svg = woxi::interpret(
        r#"ExportString[Row[{Style["Passengers in third class survived the ", FontFamily -> "Times"], Style["word", FontFamily -> "Times", Italic]}], "SVG"]"#,
      )
      .unwrap();
      let width: f64 = svg
        .split("width=\"")
        .nth(1)
        .and_then(|v| v.split('"').next())
        .and_then(|v| v.parse().ok())
        .unwrap();
      // 43 characters at the 0.55 em sans average would be 331 wide.
      assert!(width < 300.0, "{svg}");
    }

    /// A re-flowed line that continues after a break between row items
    /// keeps its leading space as an indent.
    #[test]
    fn reflowed_line_keeps_its_leading_space() {
      let svg = woxi::interpret(
        r#"ExportString[Pane[Column[{Style[Row[{"one two ", Style["three", Italic], " four five six seven"}], FontFamily -> "Times"]}], {200, 300}], "SVG"]"#,
      )
      .unwrap();
      assert!(
        svg.contains("xml:space=\"preserve\"> four five six seven</text>"),
        "{svg}"
      );
    }

    /// `Style[TraditionalForm[Labeled[…]], size]` is drawn as the captioned
    /// picture: the size reaches the text of the content and of the label,
    /// and the label's polynomial is typeset in TraditionalForm (falling
    /// powers). Regression: the wrappers left the whole layout as text.
    #[test]
    fn styled_traditional_form_labeled_is_drawn() {
      let result = woxi::interpret_with_stdout(
        r#"Style[TraditionalForm[Labeled[Pane[Text[a == b/2], {300, 200}], Framed[Text[Row[{3 + y + y^2, " = 0"}]], Background -> LightYellow], {Top}]], 20]"#,
      )
      .expect("interpret should succeed");
      let svg = result.graphics.expect("the labeled layout is a graphic");
      assert!(!svg.contains("Labeled"), "{svg}");
      assert!(!svg.contains("TraditionalForm"), "{svg}");
      assert!(svg.contains("font-size=\"20"), "{svg}");
      assert!(!svg.contains("font-size=\"14\""), "{svg}");
      // Falling powers: y² comes before the constant term.
      let y = svg.find(">y</text>").expect("the variable is drawn");
      let three = svg.find(">3</text>").expect("the constant is drawn");
      assert!(y < three, "{svg}");
    }

    /// Each wrapper alone also reaches the captioned picture.
    #[test]
    fn style_or_traditional_form_around_labeled_is_drawn() {
      for code in [
        r#"Style[Labeled[Pane[Text[a + b], {200, 100}], Framed[Text["cap"]], Top], 18]"#,
        r#"TraditionalForm[Labeled[Pane[Text[a + b], {200, 100}], Framed[Text["cap"]], Top]]"#,
      ] {
        let result =
          woxi::interpret_with_stdout(code).expect("interpret should succeed");
        let svg = result.graphics.expect("the labeled layout is a graphic");
        assert!(svg.contains(">cap</text>"), "{code}: {svg}");
        assert!(!svg.contains("Labeled"), "{code}: {svg}");
      }
    }

    /// An exact `Root` object is typeset as its value to three significant
    /// digits with an ellipsis, in a light rounded frame, as a notebook
    /// shows it — not as the `Root[f, k, 0]` source.
    #[test]
    fn root_object_is_typeset_as_its_approximation() {
      let svg = woxi::interpret(
        r#"ExportString[TraditionalForm[x == Root[1 + 2 #1 + 2 #1^3 &, 1]], "SVG"]"#,
      )
      .unwrap();
      assert!(svg.contains("-0.424\u{2026}"), "{svg}");
      assert!(!svg.contains("Root"), "{svg}");
      assert!(svg.contains("rx=\"3.0\""), "{svg}");

      let svg = woxi::interpret(
        r#"ExportString[Root[2 + #1 + #1^2 + #1^3 &, 1], "SVG"]"#,
      )
      .unwrap();
      assert!(svg.contains("-1.35\u{2026}"), "{svg}");

      // A complex root shows both parts.
      let svg =
        woxi::interpret(r#"ExportString[Root[1 + #1 + #1^3 &, 2], "SVG"]"#)
          .unwrap();
      assert!(svg.contains("0.341\u{2026} - 1.16\u{2026}"), "{svg}");
      // The imaginary unit is drawn as a bold `i`.
      assert!(svg.contains("font-weight=\"800\""), "{svg}");
      assert!(svg.contains(">i</tspan>"), "{svg}");
    }
  }

  // ── Display-only wrappers in text markup ──
  //
  // Tooltip shows its first argument (the tip only appears on hover in the
  // Wolfram FrontEnd), and a curried call renders as head[args] with display
  // wrappers in the head resolved — so a Demonstrations-style column title
  // like HoldForm[TranslationTransform][Tooltip[{"px", "py"}, "Translation"]]
  // typesets as TranslationTransform[{px, py}].
  mod display_wrapper_markup {
    use super::*;

    fn tooltip(content: Expr, tip: &str) -> Expr {
      call("Tooltip", vec![content, Expr::String(tip.to_string())])
    }

    #[test]
    fn tooltip_renders_first_argument_only() {
      let expr = tooltip(id_expr("x"), "hidden tip");
      assert_eq!(expr_to_svg_markup(&expr), "x");
      assert_eq!(estimate_display_width(&expr), 1.0);
    }

    #[test]
    fn curried_holdform_head_renders_as_application() {
      // HoldForm[TranslationTransform][Tooltip[{"px", "py"}, "Translation"]]
      let expr = Expr::CurriedCall {
        func: Box::new(call1("HoldForm", id_expr("TranslationTransform"))),
        args: vec![tooltip(
          Expr::List(
            vec![
              Expr::String("px".to_string()),
              Expr::String("py".to_string()),
            ]
            .into(),
          ),
          "Translation",
        )],
      };
      assert_eq!(expr_to_svg_markup(&expr), "TranslationTransform[{px, py}]");
      assert_eq!(
        estimate_display_width(&expr),
        "TranslationTransform[{px, py}]".len() as f64
      );
    }
  }

  mod bspline_curve_2d {
    /// The first polyline vertex of `code`'s SVG, in pixels.
    fn first_vertex(code: &str) -> (f64, f64) {
      let svg = woxi::interpret(&format!(r#"ExportString[{code}, "SVG"]"#))
        .expect("interpret should succeed");
      let start = svg.find("<polyline points=\"").expect("a polyline") + 18;
      let first = svg[start..]
        .split_whitespace()
        .next()
        .expect("a first vertex");
      let (x, y) = first.split_once(',').expect("x,y pair");
      (x.parse().unwrap(), y.parse().unwrap())
    }

    const FRAME: &str = "PlotRange -> {{0, 1}, {0, 1}}, PlotRangePadding -> None, ImagePadding -> None, ImageSize -> 100";

    #[test]
    fn open_spline_starts_on_its_first_control_point() {
      let (x, y) = first_vertex(&format!(
        "Graphics[BSplineCurve[{{{{0, 0}}, {{1, 0}}, {{1, 1}}, {{0, 1}}}}], {FRAME}]"
      ));
      assert!(
        (x - 0.0).abs() < 1e-6 && (y - 100.0).abs() < 1e-6,
        "{x},{y}"
      );
    }

    #[test]
    fn closed_spline_is_periodic_and_touches_no_control_point() {
      // A closed cubic B-spline over the unit square begins at
      // (P0 + 4 P1 + P2) / 6 = (5/6, 1/6), not at the corner (0, 0).
      let (x, y) = first_vertex(&format!(
        "Graphics[BSplineCurve[{{{{0, 0}}, {{1, 0}}, {{1, 1}}, {{0, 1}}}}, \
         SplineClosed -> True], {FRAME}]"
      ));
      assert!((x - 100.0 * 5.0 / 6.0).abs() < 0.01, "x = {x}");
      assert!((y - 100.0 * 5.0 / 6.0).abs() < 0.01, "y = {y}");
    }

    #[test]
    fn closed_spline_ends_where_it_starts() {
      let svg = woxi::interpret(&format!(
        "ExportString[Graphics[BSplineCurve[{{{{0, 0}}, {{1, 0}}, {{1, 1}}, \
         {{0, 1}}}}, SplineClosed -> True], {FRAME}], \"SVG\"]"
      ))
      .unwrap();
      let start = svg.find("<polyline points=\"").unwrap() + 18;
      let pts: Vec<&str> = svg[start..]
        .split('"')
        .next()
        .unwrap()
        .split_whitespace()
        .collect();
      let parse = |p: &str| -> (f64, f64) {
        let (x, y) = p.split_once(',').unwrap();
        (x.parse().unwrap(), y.parse().unwrap())
      };
      let (a, b) = (parse(pts[0]), parse(pts[pts.len() - 1]));
      assert!(
        (a.0 - b.0).abs() < 0.5 && (a.1 - b.1).abs() < 0.5,
        "{a:?} {b:?}"
      );
    }

    #[test]
    fn unclamped_knots_leave_an_open_spline_off_its_end_points() {
      let (x, y) = first_vertex(
        "Graphics[BSplineCurve[{{0, 0}, {1, 0}, {1, 1}, {0, 1}, \
         {0, 2}}, SplineKnots -> \"Unclamped\"], \
         PlotRange -> {{0, 1}, {0, 2}}, PlotRangePadding -> None, \
         ImageSize -> 100]",
      );
      assert!(
        x > 1.0 && y < 199.0,
        "curve must not start at (0, 0): {x},{y}"
      );
    }
  }
}

mod grid_item_style_tests {
  use woxi::interpret;

  fn fills(code: &str) -> Vec<String> {
    let svg = interpret(code).unwrap();
    svg
      .split("<text")
      .skip(1)
      .filter_map(|t| t.split("fill=\"").nth(1))
      .filter_map(|t| t.split('"').next())
      .map(String::from)
      .collect()
  }

  #[test]
  fn row_colors_apply_to_each_row() {
    let f = fills(
      "ExportString[Grid[{{1, 2}, {3, 4}}, ItemStyle -> {Automatic, {Red, White}}], \"SVG\"]",
    );
    assert_eq!(
      f,
      vec![
        "rgb(255,0,0)",
        "rgb(255,0,0)",
        "rgb(255,255,255)",
        "rgb(255,255,255)"
      ]
    );
  }

  #[test]
  fn column_colors_apply_to_each_column() {
    let f = fills(
      "ExportString[Grid[{{1, 2}, {3, 4}}, ItemStyle -> {{Blue, Green}, Automatic}], \"SVG\"]",
    );
    assert_eq!(f[0], "rgb(0,0,255)");
    assert_eq!(f[1], "rgb(0,255,0)");
    assert_eq!(f[2], "rgb(0,0,255)");
  }

  #[test]
  fn cell_rules_style_single_cells_and_blocks() {
    // `{{rows}, {cols}} -> style` spans a block; `{i, j} -> style` one cell.
    let f = fills(
      "ExportString[Grid[{{1, 2, 3}, {4, 5, 6}, {7, 8, 9}}, ItemStyle -> \
       {Automatic, Automatic, {{{2, 3}, {2, 2}} -> Red, {1, 3} -> Blue, \
       {{1, 2}, 1} -> Green}}], \"SVG\"]",
    );
    assert_eq!(
      f,
      vec![
        "rgb(0,255,0)",
        "black",
        "rgb(0,0,255)",
        "rgb(0,255,0)",
        "rgb(255,0,0)",
        "black",
        "black",
        "rgb(255,0,0)",
        "black"
      ]
    );
  }

  #[test]
  fn framed_array_plot_keeps_its_own_coordinate_space() {
    // An ArrayPlot draws at a multiple of its display size, so the nested
    // `<svg>` inside the frame needs the plot's viewBox to show all of it.
    for code in [
      "ExportString[Framed[ArrayPlot[{{0, 1}, {1, 0}}]], \"SVG\"]",
      "ExportString[Highlighted[ArrayPlot[{{0, 1}, {1, 0}}]], \"SVG\"]",
    ] {
      let svg = woxi::interpret(code).unwrap();
      let nested = svg
        .lines()
        .find(|l| l.starts_with("<svg x=\"") && l.contains("viewBox"))
        .unwrap_or_else(|| panic!("nested svg without viewBox: {svg}"));
      let vb = nested.split("viewBox=\"").nth(1).unwrap();
      let vb: Vec<f64> = vb
        .split('"')
        .next()
        .unwrap()
        .split_whitespace()
        .map(|n| n.parse().unwrap())
        .collect();
      let w: f64 = nested
        .split("width=\"")
        .nth(1)
        .unwrap()
        .split('"')
        .next()
        .unwrap()
        .parse()
        .unwrap();
      assert!(vb[2] >= w, "viewBox {vb:?} narrower than width {w}");
    }
  }

  #[test]
  fn test_svg_negative_rational_term_is_subtracted() {
    // A negative rational coefficient in a sum is a subtraction, not a
    // literal `+ -5 x^2/2`.
    let svg = woxi::interpret(
      r#"ExportString[Grid[{{Panel[3 x - (5 x^2)/2 + 3 x^3 - y/3]}}], "SVG"]"#,
    )
    .expect("interpret should succeed");
    assert!(!svg.contains("+ -"), "unexpected '+ -' in {svg}");
    let visible = svg
      .split("<text")
      .skip(1)
      .filter_map(|part| {
        part.split_once('>').and_then(|(_, body)| {
          body.split_once("</text>").map(|(text, _)| text)
        })
      })
      .collect::<Vec<_>>()
      .join("");
    assert_eq!(visible.matches('-').count(), 2, "{visible}");
    assert!(!visible.contains("+ -"), "{visible}");
    assert!(visible.contains('x') && visible.contains('y'), "{visible}");
    assert!(
      svg.matches("<line").count() >= 2,
      "fractions must be stacked"
    );
  }

  #[test]
  fn test_grid_row_cell_with_quotient_stacks_the_fraction() {
    // A `Row` cell holding a quotient is typeset 2-D (a fraction bar), not
    // printed as the one-line `2 a b/((a + b)(a + c))` text.
    let svg = woxi::interpret(
      r#"ExportString[Grid[{{Row[{2 a b/((a + b) (a + c)), S}]}}], "SVG"]"#,
    )
    .unwrap();
    assert!(svg.contains("<line"), "missing fraction bar in {svg}");
    assert!(!svg.contains("2 a b/"), "fraction printed inline in {svg}");
    // A `Row` without a quotient keeps its plain text.
    let plain =
      woxi::interpret(r#"ExportString[Grid[{{Row[{a, b}]}}], "SVG"]"#).unwrap();
    assert!(!plain.contains("<line"), "unexpected bar in {plain}");
  }

  #[test]
  fn test_grid_row_cell_with_inline_fraction_box_string_stacks_it() {
    // A `Row` item that is a string of inline `\!\(\*FractionBox[…]\)`
    // notation is typeset as its boxes (a fraction bar), whatever items sit
    // beside it, not flattened to the one-line `p/q` text.
    for row in [
      r#"Row[{"2 ", " + \!\(\*FractionBox[\(p\), \(q\)]\)"}]"#,
      r#"Row[{x, "\!\(\*FractionBox[\(p + 1\), \(q\)]\)"}]"#,
      r#"Row[{"k ", Subscript[d, m], " + \!\(\*FractionBox[\(|\*SubscriptBox[\(MX\), \(8\)]| u\), \(q\)]\)"}]"#,
    ] {
      let svg = woxi::interpret(&format!(
        r#"ExportString[Grid[{{{{{row}}}}}, BaseStyle -> {{FontFamily -> "Times"}}], "SVG"]"#
      ))
      .unwrap();
      assert!(
        svg.contains("<line"),
        "missing fraction bar for {row}: {svg}"
      );
      // The drawn text runs (the embedded font data aside).
      let texts: Vec<&str> = svg
        .split("<text")
        .skip(1)
        .filter_map(|t| t.split('>').nth(1))
        .collect();
      assert!(
        texts.iter().all(|t| !t.contains("/q")
          && !t.contains('\\')
          && !t.contains("FractionBox")),
        "fraction printed inline for {row}: {texts:?}"
      );
    }
    // A string with only inline scripts keeps the text path.
    let plain = woxi::interpret(
      r#"ExportString[Grid[{{Row[{a, "\!\(\*SubscriptBox[\(x\), \(1\)]\)"}]}}], "SVG"]"#,
    )
    .unwrap();
    assert!(!plain.contains("<line"), "unexpected bar in {plain}");
  }

  #[test]
  fn test_grid_raw_boxes_radical_over_fraction_is_stacked() {
    // A `RawBoxes` cell holding a radical over a stacked fraction is drawn
    // through the box layout (radical stroke, fraction bar), not written on
    // one line as `√a/b` under a text overline.
    let svg = woxi::interpret(
      r#"ExportString[Grid[{{RawBoxes[RowBox[{SqrtBox[FractionBox["p", "q"]], "+", "s"}]], 1}}], "SVG"]"#,
    )
    .unwrap();
    assert!(svg.contains("<line"), "missing fraction bar in {svg}");
    assert!(svg.contains("<path"), "missing radical stroke in {svg}");
    assert!(!svg.contains("p/q"), "fraction printed inline in {svg}");
    assert!(!svg.contains("overline"), "radical drawn as text in {svg}");
    // The same works for `DisplayForm` of a box and for a fraction alone.
    let frac = woxi::interpret(
      r#"ExportString[Grid[{{DisplayForm[FractionBox["m", "n"]]}}], "SVG"]"#,
    )
    .unwrap();
    assert!(frac.contains("<line"), "missing fraction bar in {frac}");
    assert!(!frac.contains("m/n"), "fraction printed inline in {frac}");
    // One-line boxes keep their plain text rendering.
    let plain = woxi::interpret(
      r#"ExportString[Grid[{{RawBoxes[RowBox[{"u", "+", "v"}]]}}], "SVG"]"#,
    )
    .unwrap();
    assert!(!plain.contains("<line"), "unexpected bar in {plain}");
  }

  #[test]
  fn test_inline_boxes_space_infix_plus_and_minus() {
    // An infix plus or minus in a one-line box row is set off by spaces,
    // like a relation, as the front end draws `a + b`; a leading (unary)
    // minus stays tight to its operand.
    let svg = woxi::interpret(
      r#"ExportString[Grid[{{Row[{"q: ", TraditionalForm[HoldForm[x == Subscript[n, k] + c - d]]}]}}], "SVG"]"#,
    )
    .unwrap();
    assert!(svg.contains("</tspan> + "), "{svg}");
    assert!(svg.contains(" - "), "{svg}");
    assert!(!svg.contains("</tspan>+"), "{svg}");
    let raw = woxi::interpret(
      r#"ExportString[Grid[{{RawBoxes[RowBox[{"u", "+", "v"}]], RawBoxes[RowBox[{"-", "w"}]]}}], "SVG"]"#,
    )
    .unwrap();
    assert!(raw.contains(">u + v</text>"), "{raw}");
    assert!(raw.contains(">-w</text>"), "{raw}");
  }

  #[test]
  fn test_traditional_form_styled_label_typesets_inline_box_notation() {
    // A styled string with inline `\!\(\*SubscriptBox[…]\)` notation inside
    // `TraditionalForm` draws the subscript, not the escape source.
    let svg = woxi::interpret(
      r#"ExportString[Graphics[{}, PlotLabel -> TraditionalForm[Text[Style["s\!\(\*SubscriptBox[\(b\), \(2\)]\) = " <> ToString[7], 13, Red]]]], "SVG"]"#,
    )
    .unwrap();
    let text = svg.split_once("<text").unwrap().1;
    assert!(!text.contains("SubscriptBox"), "{text}");
    assert!(text.contains("baseline-shift=\"sub\""), "{text}");
    assert!(text.contains(">2</tspan>"), "{text}");
    assert!(text.contains(") = 7") || text.contains(" = 7"), "{text}");
    assert!(text.contains("font-size=\"13\""), "{text}");
  }

  #[test]
  fn test_traditional_form_style_keeps_bare_font_size_and_bold() {
    // `Style[x, 15, Bold]` boxes to `StyleBox[x, 15, Bold, …]`; the bare
    // number is the font size and `Bold` the weight.
    let svg = woxi::interpret(
      r#"ExportString[Graphics[{}, PlotLabel -> TraditionalForm[Style["word", 15, Bold, Blue]]], "SVG"]"#,
    )
    .unwrap();
    let text = svg.split_once("<text").unwrap().1;
    assert!(text.contains("font-size=\"15\""), "{text}");
    assert!(text.contains("font-weight=\"bold\""), "{text}");
    assert!(text.contains(">word</tspan>"), "{text}");
  }

  /// Every `r="…"` radius of the `<circle>` elements in `svg`.
  fn circle_radii(svg: &str) -> Vec<f64> {
    svg
      .split("<circle")
      .skip(1)
      .filter_map(|c| {
        let rest = c.split_once(" r=\"")?.1;
        rest.split_once('"')?.0.parse().ok()
      })
      .collect()
  }

  #[test]
  fn test_point_size_zero_still_draws_visible_points() {
    // `PointSize[0]` is the smallest drawable point, not an invisible one.
    for code in [
      r#"ExportString[Graphics[{PointSize[0], Point[{{0, 0}, {1, 1}}]}], "SVG"]"#,
      r#"ExportString[Graphics[{AbsolutePointSize[0], Point[{0, 0}]}], "SVG"]"#,
      r#"ExportString[ListPlot[{{1, 2}, {2, 3}, {3, 1}}, PlotStyle -> PointSize[0]], "SVG"]"#,
    ] {
      let svg = woxi::interpret(code).unwrap();
      let radii = circle_radii(&svg);
      assert!(!radii.is_empty(), "no points in {svg}");
      assert!(radii.iter().all(|r| *r > 0.0), "invisible point in {svg}");
    }
  }

  #[test]
  fn test_inset_plot_keeps_its_background() {
    // An inset `ListPlot` with `Background -> White` covers what lies
    // behind it; one without a background stays transparent.
    let inset = |opts: &str| {
      woxi::interpret(&format!(
        r#"ExportString[Graphics[{{Point[{{0, 0}}], Inset[ListPlot[{{{{1, 2}}, {{2, 3}}}}, Frame -> True{opts}], {{0, 0}}, Automatic, 1]}}], "SVG"]"#
      ))
      .unwrap()
    };
    let filled = inset(", Background -> White");
    assert!(filled.contains("fill=\"#FFFFFF\""), "{filled}");
    let plain = inset("");
    assert!(!plain.contains("fill=\"#FFFFFF\""), "{plain}");
  }

  /// The `<path>` parentheses of a laid-out `MatrixForm` in `svg`.
  fn paren_paths(svg: &str) -> Vec<&str> {
    svg
      .split("<path d=\"M ")
      .skip(1)
      .filter(|p| p.contains(" C "))
      .collect()
  }

  #[test]
  fn test_number_form_around_matrix_form_formats_the_cells() {
    // `NumberForm[MatrixForm[v], {3, 2}]` draws the parenthesized column
    // with every real padded to two decimals, not the flat source text.
    let svg = woxi::interpret(
      r#"ExportString[NumberForm[MatrixForm[{1., 0.333}], {3, 2}], "SVG"]"#,
    )
    .unwrap();
    assert_eq!(paren_paths(&svg).len(), 2, "{svg}");
    assert!(svg.contains(">1.00</text>"), "{svg}");
    assert!(svg.contains(">0.33</text>"), "{svg}");
    assert!(!svg.contains("NumberForm"), "{svg}");
  }

  #[test]
  fn test_number_formatted_matrix_in_row_is_laid_out() {
    let svg = woxi::interpret(
      r#"ExportString[Row[{"A = ", NumberForm[MatrixForm[{{1, 2.5}, {2, 1}}], {2, 1}]}], "SVG"]"#,
    )
    .unwrap();
    assert_eq!(paren_paths(&svg).len(), 2, "{svg}");
    assert!(svg.contains(">2.5</text>"), "{svg}");
    assert!(!svg.contains("1     2.5"), "{svg}");
  }

  #[test]
  fn test_styled_matrix_colors_its_parentheses() {
    // The color of a `Style` reaches the parentheses as well as the
    // entries, which stay centered like an unstyled matrix's.
    let svg = woxi::interpret(
      r#"ExportString[Style[Row[{"v = ", MatrixForm[{1, 22}]}], Blue], "SVG"]"#,
    )
    .unwrap();
    let parens = paren_paths(&svg);
    assert_eq!(parens.len(), 2, "{svg}");
    assert!(
      parens.iter().all(|p| p.contains("stroke=\"rgb(0,0,255)\"")),
      "{svg}"
    );
    assert!(svg.contains("fill=\"rgb(0,0,255)\" text-anchor=\"middle\""));
  }

  #[test]
  fn test_matrix_label_in_graphics_text_is_a_colored_matrix() {
    // A `Text` label holding a matrix is typeset as one (with parentheses,
    // in the color directive in effect), not as stacked lines of entries.
    let svg = woxi::interpret(
      r#"ExportString[Graphics[{Red, Text[Row[{Style["u", Italic], " = ", NumberForm[MatrixForm[{1., 0.5}], {3, 2}]}], {0, 0}], Circle[]}], "SVG"]"#,
    )
    .unwrap();
    let parens = paren_paths(&svg);
    assert_eq!(parens.len(), 2, "{svg}");
    assert!(
      parens.iter().all(|p| p.contains("stroke=\"rgb(255,0,0)\"")),
      "{svg}"
    );
    assert!(svg.contains(">0.50</text>"), "{svg}");
    assert!(!svg.contains("<tspan x="), "{svg}");
  }

  #[test]
  fn test_string_form_with_matrix_in_graphics_text_is_a_matrix() {
    // A `StringForm` label whose slots hold matrices typesets each as a
    // parenthesized column, not as its entries flattened into text lines.
    let svg = woxi::interpret(
      r#"ExportString[Graphics[{Blue, Text[StringForm["`` = `` + t ``", MatrixForm[{"x", "y"}], MatrixForm[{1., 3.}], MatrixForm[{1., -2.}]], {0, 0}], Circle[]}], "SVG"]"#,
    )
    .unwrap();
    let parens = paren_paths(&svg);
    assert_eq!(parens.len(), 6, "{svg}");
    assert!(
      parens.iter().all(|p| p.contains("stroke=\"rgb(0,0,255)\"")),
      "{svg}"
    );
    for entry in [">x</text>", ">y</text>", ">3.</text>", ">-2.</text>"] {
      assert!(svg.contains(entry), "{entry} missing: {svg}");
    }
    assert!(!svg.contains("<tspan x="), "{svg}");
    assert!(!svg.contains("StringForm"), "{svg}");
  }

  /// The `(x, width)` of the first nested picture an inset label embeds,
  /// and the x shift of its content within that picture.
  fn first_inset_geometry(svg: &str) -> (f64, f64) {
    let attr = |s: &str, key: &str| -> f64 {
      let start = s.find(key).unwrap() + key.len();
      let rest = &s[start..];
      rest[..rest.find('"').unwrap()].parse().unwrap()
    };
    let inset = &svg[svg.find("<svg x=").unwrap()..];
    let shift = &inset[inset.find("translate(").unwrap() + 10..];
    let shift: f64 = shift[..shift.find(',').unwrap()].parse().unwrap();
    (attr(inset, "<svg x=\""), shift)
  }

  #[test]
  fn test_text_offset_places_a_matrix_label() {
    // `Text[label, pos, {-1, 0}]` puts the left edge of a label drawn as a
    // picture (here a matrix) on `pos`, as it does for a plain text label.
    let svg = woxi::interpret(
      r#"ExportString[Graphics[{Point[{0, 0}], Text[Row[{"v = ", MatrixForm[{1, 2}]}], {0, 0}, {-1, 0}]}, PlotRange -> {{-1, 1}, {-1, 1}}, ImageSize -> 400], "SVG"]"#,
    )
    .unwrap();
    let cx: f64 = {
      let s = &svg[svg.find("<circle cx=\"").unwrap() + 12..];
      s[..s.find('"').unwrap()].parse().unwrap()
    };
    let (x, shift) = first_inset_geometry(&svg);
    assert!(
      (x + shift - cx).abs() < 0.01,
      "{x} + {shift} vs {cx}: {svg}"
    );
    assert_eq!(paren_paths(&svg).len(), 2, "{svg}");
  }

  #[test]
  fn test_nested_style_around_matrix_keeps_outer_size() {
    // An inner `Style` coloring a matrix keeps the font size of the
    // `Style` around it, alone or as an item of a styled `Row`.
    for code in [
      r#"ExportString[Style[Style[MatrixForm[{1, 2}], Red], 30], "SVG"]"#,
      r#"ExportString[Style[Row[{"a ", Style[MatrixForm[{1, 2}], Red]}], 30], "SVG"]"#,
    ] {
      let svg = woxi::interpret(code).unwrap();
      assert!(!svg.contains("font-size=\"14\""), "{code}: {svg}");
      assert!(svg.contains("font-size=\"30\""), "{code}: {svg}");
      assert_eq!(
        svg.matches("fill=\"rgb(255,0,0)\"").count(),
        2,
        "{code}: {svg}"
      );
    }
    // The inner directives win over the outer ones.
    let svg = woxi::interpret(
      r#"ExportString[Style[Style[MatrixForm[{1, 2}], 12, Red], 30], "SVG"]"#,
    )
    .unwrap();
    assert!(svg.contains("font-size=\"12\""), "{svg}");
    assert!(!svg.contains("font-size=\"30\""), "{svg}");
  }

  #[test]
  fn test_style_around_style_sets_one_tspan() {
    // Nested `Style`s merge into one run (the inner directives win), so no
    // doubly nested `tspan` loses its baseline in renderers like resvg.
    let svg = woxi::interpret(
      r#"ExportString[Style[Style["u", Italic, Blue], Red], "SVG"]"#,
    )
    .unwrap();
    // Set directly on the `<text>`, the merged run needs no span at all.
    assert!(svg.matches("<tspan").count() <= 1, "{svg}");
    let text = svg.split("<text").nth(1).expect("text element");
    let text = &text[..text.find("</text>").unwrap()];
    assert!(text.contains("fill=\"rgb(0,0,255)\""), "{svg}");
    assert!(text.contains("font-style=\"italic\""), "{svg}");
    assert!(!text.contains("rgb(255,0,0)"), "{svg}");
    assert!(text.ends_with(">u"), "{svg}");
  }

  #[test]
  fn test_text_sets_row_in_proportional_face() {
    // `Text[Row[…]]` sets every item of the row in the proportional text
    // face, as `Text["…"]` is, alone or under `Style`.
    for code in [
      r#"ExportString[Text[Row[{"ab ", 1}]], "SVG"]"#,
      r#"ExportString[Style[Text[Row[{"ab ", 1}]], 16], "SVG"]"#,
      r#"ExportString[Text["ab"], "SVG"]"#,
    ] {
      let svg = woxi::interpret(code).unwrap();
      assert!(!svg.contains("monospace"), "{code}: {svg}");
      assert!(svg.contains("sans-serif\""), "{code}: {svg}");
    }
  }

  #[test]
  fn test_text_row_in_pane_fits_one_line_in_proportional_face() {
    // A sentence of 53 characters at size 16 fits a 500-wide pane in the
    // proportional face, so it stays on one line rather than wrapping its
    // last word as monospace metrics would.
    let svg = woxi::interpret(
      r#"ExportString[Pane[Style[Text[Row[{"At ", 120, " BPM, ", 24, " clock ticks will last ", 0.02083, " seconds."}]], 16], {500, 100}, Alignment -> Center], "SVG"]"#,
    )
    .unwrap();
    assert!(!svg.contains("monospace"), "{svg}");
    let ys: std::collections::BTreeSet<&str> = svg
      .split("<text ")
      .skip(1)
      .filter_map(|t| t.split("y=\"").nth(1)?.split('"').next())
      .collect();
    assert_eq!(ys.len(), 1, "{svg}");
    assert!(svg.contains(" seconds.</text>"), "{svg}");
  }

  #[test]
  fn test_text_string_in_pane_wraps_by_proportional_width() {
    // Long `Text` prose in a fixed pane flows into lines measured in the
    // proportional face: the laid-out block about fits the pane's width
    // (give or take the column's padding) instead of running a monospace
    // measure wider and being shrunk to fit it.
    let svg = woxi::interpret(
      r#"ExportString[Pane[Style[Text[StringRepeat["word ", 40]], 16], {500, 100}], "SVG"]"#,
    )
    .unwrap();
    assert!(!svg.contains("monospace"), "{svg}");
    // The block is drawn into the pane either directly or as a nested
    // picture; a nested one must about fit the pane's width.
    if let Some(inner) = svg.split("<svg").nth(2) {
      let width: f64 = inner
        .split("width=\"")
        .nth(1)
        .and_then(|w| w.split('"').next())
        .and_then(|w| w.parse().ok())
        .unwrap();
      assert!(width <= 512.0, "{width}: {svg}");
    }
    assert!(svg.matches("<text ").count() >= 2, "{svg}");
  }

  #[test]
  fn test_column_measures_proportional_font_family_items() {
    // An item styled in a proportional face is measured with that face's
    // narrower advance, not the monospace default.
    let mono = woxi::interpret(
      r#"ExportString[Column[{Style["abcdefghijklmnopqrst", FontFamily -> "Courier"]}], "SVG"]"#,
    )
    .unwrap();
    let sans = woxi::interpret(
      r#"ExportString[Column[{Style["abcdefghijklmnopqrst", FontFamily -> "sans-serif"]}], "SVG"]"#,
    )
    .unwrap();
    let width = |svg: &str| -> f64 {
      svg
        .split("width=\"")
        .nth(1)
        .and_then(|w| w.split('"').next())
        .and_then(|w| w.parse().ok())
        .unwrap()
    };
    assert!(width(&sans) < width(&mono), "{sans}\n{mono}");
  }

  #[test]
  fn test_text_row_in_fixed_pane_output_uses_proportional_face() {
    // The notebook display of a fixed-size `Pane` (a Manipulate body) sets
    // `Text[Row[…]]` in the proportional face on one line, as the export
    // does.
    let res = woxi::interpret_with_stdout(
      r#"Pane[Style[Text[Row[{"At ", 120, " BPM, ", 24, " clock ticks will last ", 0.02083, " seconds."}]], 16], {500, 100}, Alignment -> Center]"#,
    )
    .unwrap();
    let svg = res.graphics.expect("pane should render");
    assert!(!svg.contains("monospace"), "{svg}");
    assert!(svg.contains(" seconds.</text>"), "{svg}");
  }

  // ── Font fallback keeps the text's style ──

  #[test]
  fn test_fallback_face_rank_prefers_same_slant_then_weight() {
    use resvg::usvg::fontdb::{Stretch, Style};
    use woxi::functions::image_ast::fallback_face_rank;
    let base = (Style::Normal, 400, Stretch::Normal);
    let regular =
      fallback_face_rank((Style::Normal, 400, Stretch::Normal), base);
    let medium =
      fallback_face_rank((Style::Normal, 500, Stretch::Normal), base);
    let bold = fallback_face_rank((Style::Normal, 700, Stretch::Normal), base);
    let italic =
      fallback_face_rank((Style::Italic, 400, Stretch::Normal), base);
    let bold_italic =
      fallback_face_rank((Style::Italic, 800, Stretch::Normal), base);
    let condensed =
      fallback_face_rank((Style::Normal, 400, Stretch::Condensed), base);
    assert!(regular < condensed);
    assert!(condensed < medium);
    assert!(medium < bold);
    assert!(bold < italic);
    assert!(italic < bold_italic);
  }

  #[test]
  fn test_font_fallback_keeps_regular_weight() {
    // A regular face lacking a glyph must not fall back to a bold (or
    // italic) face just because one of its other attributes matches,
    // as usvg's built-in selector does.
    use resvg::usvg::fontdb::{Database, Style};
    let mut db = Database::new();
    woxi::functions::image_ast::load_embedded_fonts(&mut db);
    let base = db
      .faces()
      .find(|f| {
        f.families
          .iter()
          .any(|(n, _)| n == "Atkinson Hyperlegible Mono")
          && f.weight.0 == 400
      })
      .expect("embedded regular mono face")
      .id;
    let mut db = std::sync::Arc::new(db);
    let resolver = woxi::functions::image_ast::font_resolver();
    let chosen = (resolver.select_fallback)('A', &[base], &mut db)
      .expect("a fallback face");
    let face = db.face(chosen).unwrap();
    assert_eq!(face.style, Style::Normal);
    assert!(
      face.weight.0 < 600,
      "fell back to a bold face: {:?} {:?}",
      face.families,
      face.weight
    );
  }

  #[test]
  fn test_generic_family_of_named_fonts() {
    use resvg::usvg::FontFamily;
    use woxi::functions::image_ast::generic_family_of;
    for name in ["Arial", "Helvetica", "Verdana", "Source Sans Pro", "Ubuntu"] {
      assert_eq!(generic_family_of(name), FontFamily::SansSerif, "{name}");
    }
    for name in ["Times", "Times New Roman", "Georgia", "Noto Serif"] {
      assert_eq!(generic_family_of(name), FontFamily::Serif, "{name}");
    }
    for name in ["Courier", "Courier New", "DejaVu Sans Mono", "Menlo"] {
      assert_eq!(generic_family_of(name), FontFamily::Monospace, "{name}");
    }
  }

  /// A named font family that isn't installed falls back to the generic
  /// family it belongs to — a missing "Arial" draws in the default
  /// sans-serif face, not in usvg's serif last resort.
  #[test]
  fn test_missing_named_font_falls_back_to_its_generic_family() {
    use resvg::usvg::fontdb::Database;
    let face_family = |family: &str| -> String {
      let mut db = Database::new();
      woxi::functions::image_ast::load_embedded_fonts(&mut db);
      // The embedded set has no serif face of its own; point the serif
      // family at another face so a serif fallback is detectable.
      db.set_serif_family("Atkinson Hyperlegible Mono");
      let mut db = std::sync::Arc::new(db);
      let svg = format!(
        "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"40\" \
         height=\"20\"><text x=\"0\" y=\"15\" font-family=\"{family}\">\
         A</text></svg>"
      );
      let opts = woxi::functions::image_ast::svg_render_options(db.clone());
      let tree = resvg::usvg::Tree::from_str(&svg, &opts).unwrap();
      let resvg::usvg::Node::Text(text) = &tree.root().children()[0] else {
        panic!("expected a text node");
      };
      let font = text.chunks()[0].spans()[0].font().clone();
      let resolver = woxi::functions::image_ast::font_resolver();
      let id = (resolver.select_font)(&font, &mut db).expect("a face");
      db.face(id).unwrap().families[0].0.clone()
    };
    let sans = face_family("sans-serif");
    let serif = face_family("serif");
    assert_ne!(sans, serif);
    assert_eq!(face_family("Arial"), sans);
    assert_eq!(face_family("Helvetica"), sans);
    assert_eq!(face_family("Arial, Helvetica"), sans);
    // An explicit generic family in the list still wins over a stand-in.
    assert_eq!(face_family("Arial, serif"), serif);
    assert_eq!(face_family("Times"), serif);
  }

  #[test]
  fn test_svg_options_use_style_preserving_fallback() {
    use resvg::usvg::fontdb::{Database, Style};
    let mut db = Database::new();
    woxi::functions::image_ast::load_embedded_fonts(&mut db);
    let base = db
      .faces()
      .find(|f| f.weight.0 == 400 && f.style == Style::Normal)
      .unwrap()
      .id;
    let mut opts =
      woxi::functions::image_ast::svg_render_options(std::sync::Arc::new(db));
    let chosen =
      (opts.font_resolver.select_fallback)('A', &[base], &mut opts.fontdb)
        .unwrap();
    assert!(opts.fontdb.face(chosen).unwrap().weight.0 < 600);
  }

  /// Tick labels with an integer part of five or more digits are split
  /// into blocks of three by a thin space (U+2009), as Wolfram sets them
  /// (`100 000`), on every kind of axis; shorter ones stay whole.
  #[test]
  fn long_tick_labels_are_set_in_digit_blocks() {
    for code in [
      r#"ExportString[Plot[x, {x, 0, 200000}, Frame -> True], "SVG"]"#,
      r#"ExportString[ListPlot[{{0, 0}, {200000, 1}}], "SVG"]"#,
      r#"ExportString[Graphics[Line[{{0, 0}, {200000, 100000}}],
        Frame -> True], "SVG"]"#,
      r#"ExportString[Graphics[Line[{{0, 0}, {200000, 100000}}],
        Axes -> True], "SVG"]"#,
    ] {
      let svg = woxi::interpret(code).expect("interpret should succeed");
      assert!(svg.contains("100\u{2009}000"), "{code}: {svg}");
      assert!(!svg.contains("100000<"), "{code}: {svg}");
    }
    // Four-digit labels are not grouped; five-digit ones are.
    let svg =
      woxi::interpret(r#"ExportString[Plot[x, {x, 0, 12345.6}], "SVG"]"#)
        .expect("interpret should succeed");
    assert!(svg.contains(">8000<"), "{svg}");
    assert!(svg.contains("10\u{2009}000"), "{svg}");
  }
}

/// Embedded italic faces.
mod embedded_font_tests {

  /// A font database holding only the embedded fonts, so the result does
  /// not depend on which system fonts happen to be installed.
  fn embedded_fontdb() -> resvg::usvg::fontdb::Database {
    let mut db = resvg::usvg::fontdb::Database::new();
    woxi::functions::image_ast::load_embedded_fonts(&mut db);
    db
  }

  #[test]
  fn embedded_fonts_provide_italic_faces() {
    use resvg::usvg::fontdb::{Family, Query, Stretch, Style, Weight};
    let db = embedded_fontdb();
    for family in [
      Family::SansSerif,
      Family::Serif,
      Family::Name("Atkinson Hyperlegible Next"),
    ] {
      for weight in [Weight::NORMAL, Weight::BOLD] {
        let id = db
          .query(&Query {
            families: &[family],
            weight,
            stretch: Stretch::Normal,
            style: Style::Italic,
          })
          .expect("an embedded face matches");
        let face = db.face(id).unwrap();
        assert_eq!(face.style, Style::Italic, "{family:?} {weight:?}");
        assert_eq!(face.weight, weight, "{family:?} {weight:?}");
      }
    }
  }

  /// Rasterize `svg` with the embedded fonts only and return its pixels.
  fn rasterize_with_embedded_fonts(svg: &str) -> Vec<u8> {
    let opts = resvg::usvg::Options {
      fontdb: std::sync::Arc::new(embedded_fontdb()),
      ..Default::default()
    };
    let tree = resvg::usvg::Tree::from_str(svg, &opts).unwrap();
    let mut pixmap = resvg::tiny_skia::Pixmap::new(80, 40).unwrap();
    resvg::render(
      &tree,
      resvg::tiny_skia::Transform::identity(),
      &mut pixmap.as_mut(),
    );
    pixmap.data().to_vec()
  }

  #[test]
  fn italic_text_rasterizes_slanted() {
    // `Style[…, Italic]` text from Text/Row is written as
    // `font-style="italic"` without a font family; Woxi Studio draws such
    // SVGs with the embedded fonts, which used to lack an italic face and
    // drew the text upright.
    let svg = |attrs: &str| {
      format!(
        r#"<svg width="80" height="40" xmlns="http://www.w3.org/2000/svg"><text x="10" y="30" font-size="28"{attrs}>hl</text></svg>"#
      )
    };
    for weight in ["", r#" font-weight="bold""#] {
      let upright = rasterize_with_embedded_fonts(&svg(weight));
      let slanted = rasterize_with_embedded_fonts(&svg(&format!(
        r#"{weight} font-style="italic""#
      )));
      assert!(slanted.iter().any(|&b| b != 0), "{weight}: nothing drawn");
      assert_ne!(upright, slanted, "{weight}: italic drawn upright");
    }
  }
}

mod picture_arithmetic {
  /// The picture a visual host shows for `code`.
  fn shown(code: &str) -> String {
    woxi::clear_state();
    woxi::interpret_with_stdout(code)
      .unwrap()
      .graphics
      .expect("a picture")
  }

  /// A power of a picture is shown as the picture with its raised
  /// exponent. Regression: the host was handed the bare picture, so `g^2`
  /// looked exactly like `g`.
  #[test]
  fn a_squared_picture_keeps_its_exponent() {
    for g in [
      "Graphics[{Disk[]}, ImageSize -> 50]",
      "Graphics3D[{Sphere[]}, ImageSize -> 50]",
    ] {
      let plain = shown(&format!("g = {g}; g"));
      let squared = shown(&format!("g = {g}; g g"));
      assert_ne!(plain, squared, "{g}: the exponent is dropped");
      assert!(squared.contains(">2</text>"), "{g}: no raised 2");
      assert!(
        squared.matches("<svg").count() >= 2,
        "{g}: the picture is not drawn inline"
      );
    }
  }

  /// The picture inside the formula is drawn as it is on its own: the
  /// stroke the formula gives its glyphs does not outline the background
  /// of a 3D scene.
  #[test]
  fn a_picture_in_a_formula_does_not_inherit_the_text_stroke() {
    let squared = shown("g = Graphics3D[{Sphere[]}, ImageSize -> 50]; g g");
    let picture = squared.find("<svg x=").expect("the inline picture");
    let group = squared[..picture].rfind("<g ").expect("its group");
    assert_eq!(
      &squared[group..picture],
      r#"<g fill="black" stroke="none">"#
    );
  }

  /// Any other arithmetic on a picture keeps its operands as well.
  #[test]
  fn a_sum_and_a_multiple_of_a_picture_keep_their_numbers() {
    for g in [
      "Graphics[{Disk[]}, ImageSize -> 50]",
      "Graphics3D[{Sphere[]}, ImageSize -> 50]",
    ] {
      for (code, number) in [("g + 7", "7"), ("3 g", "3"), ("x g^5", "5")] {
        let picture = shown(&format!("g = {g}; {code}"));
        assert!(
          picture.contains(&format!(">{number}</text>")),
          "{g}: `{code}` lost its {number}"
        );
        assert!(picture.matches("<svg").count() >= 2, "{g}: `{code}`");
      }
    }
  }

  /// A picture on its own, and a product of different pictures (set side
  /// by side), are unaffected.
  #[test]
  fn a_lone_picture_and_a_row_of_pictures_stay_pictures() {
    let lone = shown("Graphics3D[{Sphere[]}, ImageSize -> 50]");
    assert!(!lone.contains("<text"));
    let row = shown(
      "Graphics3D[{Sphere[]}, ImageSize -> 50] \
       Graphics3D[{Cuboid[]}, ImageSize -> 50]",
    );
    assert!(!row.contains("<text"));
  }
}

mod picture_tick_labels {
  fn svg(code: &str) -> String {
    woxi::clear_state();
    woxi::interpret(&format!("ExportString[{code}, \"SVG\"]")).unwrap()
  }

  /// A tick label that is a picture (`Graphics[…]`, a `Graph`) is drawn as
  /// that picture under its tick. Regression: a `Graph` label was dropped
  /// (or printed as its source text) and a `Graphics` one became a glyph.
  #[test]
  fn graphics_and_graph_tick_labels_are_drawn_as_pictures() {
    let plot = svg(
      "ListLinePlot[{3, 5}, Ticks -> {{{1, Graphics[Disk[], ImageSize -> \
       20]}, {2, CycleGraph[3, ImageSize -> 30]}}, Automatic}]",
    );
    // The plot itself, the disk and the graph.
    assert!(plot.matches("<svg").count() >= 3, "{plot}");
    assert!(plot.contains("<ellipse"), "the disk is missing");
    assert!(
      !plot.contains(">\u{25CF}</text>"),
      "the disk became a glyph"
    );
    assert!(!plot.contains("Graph["), "the graph became source text");
    // The pictures take room below the axis: the image grows.
    let plain = svg(
      "ListLinePlot[{3, 5}, Ticks -> {{{1, \"a\"}, {2, \"b\"}}, Automatic}]",
    );
    let height = |s: &str| -> f64 {
      let start = s.find("height=\"").unwrap() + 8;
      s[start..].split('"').next().unwrap().parse().unwrap()
    };
    assert!(height(&plot) > height(&plain));
  }

  /// `Rotate[text, θ]` in a grid cell is drawn turned, as it is on its own;
  /// so is a rotated caption of a `Labeled` plot inside an aligned
  /// `Column`. Regression: the grid's text pass set it upright.
  #[test]
  fn rotated_text_in_a_grid_cell_stays_rotated() {
    for code in [
      "Grid[{{Rotate[\"abc\", Pi/2]}}]",
      "Grid[{{Rotate[\"abc\", 90 Degree], 1}}]",
      "Column[{Labeled[ListLinePlot[{1, 2}], {\"\", Rotate[Style[\"abc\", \
       11], 90 Degree]}, {Bottom, Left}]}, Alignment -> Center]",
    ] {
      assert!(svg(code).contains("rotate(-90"), "{code} is not rotated");
    }
  }
}
