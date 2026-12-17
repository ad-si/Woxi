// Limits, integrals and differential equations whose answer depends on
// symbolic parameters, plus the numerical integration they fall back on.
// All expected values were checked against wolframscript.

use super::*;

mod limits_with_symbolic_rates {
  use super::*;

  // Issue 3986: which of two growths wins depends on the sign of a symbolic
  // rate, taken from the assumptions or stated as a condition on the result.
  #[test]
  fn matches_wolframscript() {
    for (code, expected) in [
      (
        "Limit[t E^(-s t), t -> Infinity, Assumptions -> s > 0]",
        "0",
      ),
      (
        "Limit[t E^(-s t), t -> Infinity]",
        "ConditionalExpression[0, s > 0]",
      ),
      ("Limit[E^(-s t), t -> Infinity, Assumptions -> s > 0]", "0"),
      (
        "Limit[E^(-s t), t -> Infinity]",
        "ConditionalExpression[0, s > 0]",
      ),
      (
        "Limit[t E^(s t), t -> Infinity, Assumptions -> s > 0]",
        "Infinity",
      ),
      ("Limit[t E^(s t), t -> Infinity, Assumptions -> s < 0]", "0"),
      (
        "Limit[t^2 E^(-s t), t -> Infinity, Assumptions -> s > 0]",
        "0",
      ),
      (
        "Limit[E^(s t), t -> Infinity]",
        "ConditionalExpression[Infinity, s > 0]",
      ),
      ("Limit[E^(s t), t -> Infinity, Assumptions -> s < 0]", "0"),
      (
        "Limit[E^(s t), t -> Infinity, Assumptions -> s > 0]",
        "Infinity",
      ),
      (
        "Limit[Sin[t] E^(-s t), t -> Infinity, Assumptions -> s > 0]",
        "0",
      ),
      (
        "Limit[(a t + b) E^(-s t), t -> Infinity, Assumptions -> s > 0]",
        "0",
      ),
      (
        "Limit[E^(-s t)/t, t -> Infinity, Assumptions -> s > 0]",
        "0",
      ),
      (
        "Limit[1 + E^(-s t), t -> Infinity, Assumptions -> s > 0]",
        "1",
      ),
      (
        "Limit[(1 - E^(-s t))/s, t -> Infinity, Assumptions -> s > 0]",
        "s^(-1)",
      ),
      ("Limit[t^n E^(-t), t -> Infinity]", "0"),
      (
        "Limit[t^n E^(-s t), t -> Infinity, Assumptions -> s > 0 && n > 0]",
        "0",
      ),
      (
        "Limit[E^(-a t^2), t -> Infinity, Assumptions -> a > 0]",
        "0",
      ),
      (
        "Limit[t E^(-a t^2), t -> Infinity, Assumptions -> a > 0]",
        "0",
      ),
      (
        "Limit[E^(-(a + b) t), t -> Infinity, Assumptions -> a > 0 && b > 0]",
        "0",
      ),
      (
        "Limit[t E^(s t), t -> -Infinity, Assumptions -> s > 0]",
        "0",
      ),
      (
        "Limit[a t, t -> Infinity, Assumptions -> a > 0]",
        "Infinity",
      ),
      (
        "Limit[a t, t -> Infinity, Assumptions -> a < 0]",
        "-Infinity",
      ),
      ("Limit[a t, t -> Infinity]", "a*Infinity"),
      (
        "Limit[ArcTan[a t], t -> Infinity, Assumptions -> a > 0]",
        "Pi/2",
      ),
      (
        "Limit[t^a, t -> Infinity, Assumptions -> a > 0]",
        "Infinity",
      ),
      ("Limit[t^a, t -> Infinity, Assumptions -> a < 0]", "0"),
      ("Limit[t^(-a), t -> Infinity, Assumptions -> a > 0]", "0"),
      ("Limit[t^a, t -> 0, Assumptions -> a > 0]", "0"),
      (
        "Limit[y E^(-k y), y -> Infinity, Assumptions -> k > 0]",
        "0",
      ),
      (
        "Limit[y E^(-k y), y -> Infinity, Assumptions -> k > 2]",
        "0",
      ),
      (
        "Limit[E^(-s t), t -> Infinity, Assumptions -> Re[s] > 0]",
        "0",
      ),
      ("Limit[2^(-s t), t -> Infinity, Assumptions -> s > 0]", "0"),
      ("Assuming[s > 0, Limit[t E^(-s t), t -> Infinity]]", "0"),
      (
        "Limit[t^3 E^(-s t + t^(1/2)), t -> Infinity, Assumptions -> s > 0]",
        "0",
      ),
      (
        "Limit[E^(a t - b t), t -> Infinity, Assumptions -> a > b]",
        "Infinity",
      ),
      (
        "Limit[E^(a t) + E^(-a t), t -> Infinity, Assumptions -> a > 0]",
        "Infinity",
      ),
      (
        "Limit[(E^(a t) - 1)/(E^(a t) + 1), t -> Infinity, Assumptions -> a > 0]",
        "1",
      ),
      ("Limit[Tanh[a t], t -> Infinity, Assumptions -> a > 0]", "1"),
      (
        "Limit[Log[t] E^(-s t), t -> Infinity, Assumptions -> s > 0]",
        "0",
      ),
      (
        "Limit[Log[t]/t^a, t -> Infinity, Assumptions -> a > 0]",
        "0",
      ),
      (
        "Limit[a t^2 + b t, t -> Infinity, Assumptions -> a > 0]",
        "Infinity",
      ),
      ("Limit[a t^2 + b t, t -> Infinity]", "a*Infinity"),
      (
        "Limit[Cos[w t] E^(-s t), t -> Infinity, Assumptions -> s > 0 && w > 0]",
        "0",
      ),
      (
        "Limit[E^(-s t), t -> -Infinity, Assumptions -> s > 0]",
        "Infinity",
      ),
      (
        "Limit[c/t + E^(-s t) + d, t -> Infinity, Assumptions -> s > 0]",
        "d",
      ),
      ("Limit[t^2 E^(-t) + a, t -> Infinity]", "a"),
      ("Limit[x^a/E^x, x -> Infinity]", "0"),
      (
        "Limit[x^2/E^(b x), x -> Infinity]",
        "ConditionalExpression[0, b > 0]",
      ),
      (
        "Limit[E^(-a x^2), x -> Infinity]",
        "ConditionalExpression[0, a > 0]",
      ),
      ("Limit[a E^(-x), x -> Infinity]", "0"),
      ("Limit[a E^x, x -> Infinity]", "a*Infinity"),
      (
        "Limit[Sinh[a x]/E^(a x), x -> Infinity, Assumptions -> a > 0]",
        "1/2",
      ),
      (
        "Limit[x E^(-s x), {x -> Infinity}, Assumptions -> s > 0]",
        "0",
      ),
      ("Limit[Erf[a x], x -> Infinity, Assumptions -> a > 0]", "1"),
      (
        "Limit[Erf[Sqrt[a] x], x -> Infinity, Assumptions -> a > 0]",
        "1",
      ),
      (
        "Limit[Abs[x] E^(-s x), x -> Infinity, Assumptions -> s > 0]",
        "0",
      ),
      (
        "Limit[E^(-(a + b) t), t -> Infinity]",
        "ConditionalExpression[0, a + b > 0]",
      ),
      (
        "Limit[E^((a - b) t), t -> Infinity]",
        "ConditionalExpression[0, a - b < 0]",
      ),
      (
        "Limit[a + E^(-s t), t -> Infinity]",
        "ConditionalExpression[a, Element[a, Reals] && s > 0]",
      ),
      (
        "Limit[1 + E^(-s t), t -> Infinity]",
        "ConditionalExpression[1, s > 0]",
      ),
      (
        "Limit[(1 - E^(-s t))/s, t -> Infinity]",
        "ConditionalExpression[s^(-1), s > 0]",
      ),
      (
        "Limit[t^a, t -> Infinity]",
        "ConditionalExpression[Infinity, a > 0]",
      ),
      (
        "Limit[t^(-a), t -> Infinity]",
        "ConditionalExpression[0, a > 0]",
      ),
      ("Limit[t^a, t -> 0]", "ConditionalExpression[0, a > 0]"),
      (
        "Limit[Tanh[a t], t -> Infinity]",
        "ConditionalExpression[1, a > 0]",
      ),
      ("Limit[ArcTan[a t], t -> Infinity]", "(Sqrt[a^2]*Pi)/(2*a)"),
      (
        "Limit[Erf[a t], t -> Infinity]",
        "ConditionalExpression[1, a > 0]",
      ),
      (
        "Limit[Cos[t] E^(-s t), t -> Infinity]",
        "ConditionalExpression[0, s > 0]",
      ),
      (
        "Limit[Cos[w t] E^(-s t), t -> Infinity]",
        "ConditionalExpression[0, s > 0 && w > 0]",
      ),
      (
        "Limit[Cos[w t] E^(-t), t -> Infinity]",
        "ConditionalExpression[0, Element[w, Reals]]",
      ),
      (
        "Limit[t E^(s t), t -> Infinity]",
        "ConditionalExpression[Infinity, s > 0]",
      ),
      (
        "Limit[-t E^(s t), t -> Infinity]",
        "ConditionalExpression[-Infinity, s > 0]",
      ),
      (
        "Limit[b t E^(s t), t -> Infinity]",
        "ConditionalExpression[Infinity, b > 0 && s > 0]",
      ),
      (
        "Limit[b E^(s t), t -> Infinity]",
        "ConditionalExpression[Infinity, b > 0 && s > 0]",
      ),
      (
        "Limit[E^(s t)/t, t -> Infinity]",
        "ConditionalExpression[Infinity, s > 0]",
      ),
      (
        "Limit[E^(-2 s t), t -> Infinity]",
        "ConditionalExpression[0, s > 0]",
      ),
      (
        "Limit[E^(-s t/r), t -> Infinity]",
        "ConditionalExpression[0, r*s > 0]",
      ),
      (
        "Limit[E^(-s t r), t -> Infinity]",
        "ConditionalExpression[0, r*s > 0]",
      ),
      (
        "Limit[E^(-(1 + s^2) t), t -> Infinity]",
        "ConditionalExpression[0, Element[s, Reals]]",
      ),
      (
        "Limit[E^(-s t^2 + b t), t -> Infinity]",
        "ConditionalExpression[0, Element[b, Reals] && s > 0]",
      ),
      (
        "Limit[E^((1 - s) t), t -> Infinity]",
        "ConditionalExpression[0, s > 1]",
      ),
      (
        "Limit[E^(-(s - 2) t), t -> Infinity]",
        "ConditionalExpression[Infinity, s < 2]",
      ),
      (
        "Limit[(E^(a t) - 1)/(E^(a t) + 1), t -> Infinity]",
        "ConditionalExpression[1, a > 0]",
      ),
      (
        "Limit[E^(a t) + E^(-a t), t -> Infinity]",
        "ConditionalExpression[Infinity, a > 0]",
      ),
      (
        "Limit[2^(s t), t -> Infinity]",
        "ConditionalExpression[Infinity, s > 0]",
      ),
      ("Limit[b^t, t -> Infinity, Assumptions -> 0 < b < 1]", "0"),
      (
        "Limit[b^t, t -> Infinity, Assumptions -> b > 1]",
        "Infinity",
      ),
      ("Limit[a t, t -> -Infinity]", "a*-Infinity"),
      ("Limit[a t^2, t -> -Infinity]", "a*Infinity"),
      (
        "Limit[E^(-s t), t -> -Infinity]",
        "ConditionalExpression[Infinity, s > 0]",
      ),
      (
        "Limit[t E^(-s t), t -> -Infinity]",
        "ConditionalExpression[-Infinity, s > 0]",
      ),
      (
        "Limit[t E^(-s t), t -> Infinity, Assumptions -> s < 0]",
        "Infinity",
      ),
      (
        "Limit[t E^(-s t), t -> Infinity, Assumptions -> Re[s] > 0]",
        "0",
      ),
      (
        "Limit[t E^(-s t), t -> Infinity, Assumptions -> s != 0]",
        "ConditionalExpression[0, s > 0]",
      ),
      (
        "Limit[t E^(-s t), t -> Infinity, Assumptions -> Element[s, Reals]]",
        "ConditionalExpression[0, s > 0]",
      ),
      (
        "Limit[E^(-s t), t -> Infinity, Assumptions -> Element[s, Reals]]",
        "ConditionalExpression[0, s > 0]",
      ),
      (
        "Limit[E^(-s t), t -> Infinity, Assumptions -> a > 0]",
        "ConditionalExpression[0, s > 0]",
      ),
      (
        "Limit[Sin[t] E^(-s t), t -> Infinity, Assumptions -> s < 0]",
        "Indeterminate",
      ),
      (
        "Limit[t^n E^(-s t), t -> Infinity]",
        "ConditionalExpression[0, Element[n, Reals] && s > 0]",
      ),
      (
        "Limit[t^n E^(-s t), t -> Infinity, Assumptions -> s > 0]",
        "0",
      ),
      (
        "Limit[a t^n, t -> Infinity, Assumptions -> n > 0]",
        "a*Infinity",
      ),
      (
        "Limit[a t^n, t -> Infinity, Assumptions -> n > 0 && a > 0]",
        "Infinity",
      ),
      (
        "Limit[a t^2 + b, t -> Infinity, Assumptions -> a > 0]",
        "Infinity",
      ),
      ("Limit[(a t^2 + 1)/(b t^2 - t), t -> Infinity]", "a/b"),
      (
        "Limit[(a t^2 + 1)/(b t - 1), t -> Infinity]",
        "(a*Infinity)/b",
      ),
      (
        "Limit[(a t^2 + 1)/(b t - 1), t -> Infinity, Assumptions -> a > 0 && b > 0]",
        "Infinity",
      ),
      (
        "Limit[(a t^2 + 1)/(b t - 1), t -> Infinity, Assumptions -> a > 0 && b < 0]",
        "-Infinity",
      ),
      (
        "Limit[Sqrt[a t^2 + 1]/t, t -> Infinity, Assumptions -> a > 0]",
        "Sqrt[a]",
      ),
      ("Limit[Sqrt[t^2 + a t] - t, t -> Infinity]", "a/2"),
      (
        "Limit[Log[a t]/t, t -> Infinity, Assumptions -> a > 0]",
        "0",
      ),
      (
        "Limit[Log[1 + E^(a t)]/t, t -> Infinity, Assumptions -> a > 0]",
        "a",
      ),
      (
        "Limit[Sin[a t], t -> Infinity, Assumptions -> a > 0]",
        "Indeterminate",
      ),
      (
        "Limit[E^(I w t - s t), t -> Infinity, Assumptions -> s > 0 && w > 0]",
        "0",
      ),
      (
        "Limit[E^(-(s + I w) t)/(s + I w), t -> Infinity, Assumptions -> s > 0 && Element[w, Reals]]",
        "0",
      ),
      ("Limit[(1 + a/t)^t, t -> Infinity]", "E^a"),
      ("Limit[(1 + a/t)^(b t), t -> Infinity]", "E^(a*b)"),
      ("Limit[t Sin[a/t], t -> Infinity]", "a"),
      ("Limit[Gamma[1 + a, t], t -> Infinity]", "0"),
      ("Limit[x^10/E^(x/3), x -> Infinity]", "0"),
      ("Limit[-x^30 E^(-x/7) + 2, x -> Infinity]", "2"),
      ("Limit[E^(x/100)/x^20, x -> Infinity]", "Infinity"),
      ("Limit[x^10 E^(x/3), x -> -Infinity]", "0"),
      (
        "Limit[E^((b - a) t), t -> Infinity]",
        "ConditionalExpression[0, a > b]",
      ),
      (
        "Limit[E^((3/2 - s) t), t -> Infinity]",
        "ConditionalExpression[Infinity, s < 3/2]",
      ),
      (
        "Limit[E^((s - 3/2) t), t -> Infinity]",
        "ConditionalExpression[0, s < 3/2]",
      ),
      (
        "Limit[E^((s - 3) t), t -> Infinity]",
        "ConditionalExpression[0, s < 3]",
      ),
      (
        "Limit[E^((s + 3) t), t -> Infinity]",
        "ConditionalExpression[Infinity, s > -3]",
      ),
      (
        "Limit[E^((1/2 - s) t), t -> Infinity]",
        "ConditionalExpression[0, s > 1/2]",
      ),
      (
        "Limit[E^((5 - s) t), t -> Infinity]",
        "ConditionalExpression[Infinity, s < 5]",
      ),
      (
        "Limit[E^((4 - s^2) t), t -> Infinity]",
        "ConditionalExpression[Infinity, Inequality[-2, Less, s, Less, 2]]",
      ),
      (
        "Limit[E^((2 a - b) t), t -> Infinity]",
        "ConditionalExpression[Infinity, 2*a - b > 0]",
      ),
      (
        "Limit[E^((a - b + c) t), t -> Infinity]",
        "ConditionalExpression[Infinity, a - b + c > 0]",
      ),
      (
        "Limit[E^(-s t) + z, t -> Infinity]",
        "ConditionalExpression[z, Element[z, Reals] && s > 0]",
      ),
      (
        "Limit[(a t + b) E^(-s t), t -> Infinity]",
        "ConditionalExpression[0, Element[b | a, Reals] && s > 0]",
      ),
      (
        "Limit[(a t + b) E^(s t), t -> Infinity]",
        "ConditionalExpression[Infinity, Element[b, Reals] && a > 0 && s > 0]",
      ),
      (
        "Limit[E^(t Log[b]), t -> Infinity]",
        "ConditionalExpression[Infinity, Log[b] > 0]",
      ),
      (
        "Limit[(b + 1)^t, t -> Infinity]",
        "ConditionalExpression[Infinity, Log[1 + b] > 0]",
      ),
      (
        "Limit[b^(-t), t -> Infinity]",
        "ConditionalExpression[0, Log[b] > 0]",
      ),
      (
        "Limit[t/b^t, t -> Infinity]",
        "ConditionalExpression[0, Log[b] > 0]",
      ),
      (
        "Limit[t^(a - b), t -> Infinity]",
        "ConditionalExpression[0, a - b < 0]",
      ),
      (
        "Limit[t^(a - 1), t -> Infinity]",
        "ConditionalExpression[Infinity, a > 1]",
      ),
      (
        "Limit[t^(1 - a), t -> Infinity]",
        "ConditionalExpression[0, a > 1]",
      ),
      (
        "Limit[t^(a - 2), t -> Infinity]",
        "ConditionalExpression[0, a < 2]",
      ),
      (
        "Limit[b t^a, t -> Infinity]",
        "ConditionalExpression[Infinity, a > 0 && b > 0]",
      ),
      (
        "Limit[b t^(-a), t -> Infinity]",
        "ConditionalExpression[0, Element[b, Reals] && a > 0]",
      ),
      (
        "Limit[t^a + c, t -> Infinity]",
        "ConditionalExpression[Infinity, Element[c, Reals] && a > 0]",
      ),
      (
        "Limit[t^(-a) + c, t -> Infinity]",
        "ConditionalExpression[c, Element[c, Reals] && a > 0]",
      ),
      (
        "Limit[E^(Sqrt[a] t), t -> Infinity]",
        "ConditionalExpression[Infinity, Sqrt[a] > 0]",
      ),
      (
        "Limit[E^(-Sqrt[a] t), t -> Infinity]",
        "ConditionalExpression[0, Sqrt[a] > 0]",
      ),
      (
        "Limit[E^(-t/a), t -> Infinity]",
        "ConditionalExpression[0, a > 0]",
      ),
      (
        "Limit[E^(-a t - b t^2), t -> Infinity]",
        "ConditionalExpression[0, Element[a, Reals] && b > 0]",
      ),
      ("Limit[E^(-a t - t^2), t -> Infinity]", "0"),
      (
        "Limit[E^(-a t) Sin[b t + c], t -> Infinity]",
        "ConditionalExpression[0, Element[c, Reals] && a > 0 && b > 0]",
      ),
      (
        "Limit[ArcTan[a t + b], t -> Infinity]",
        "(Sqrt[a^2]*Pi)/(2*a)",
      ),
      (
        "Limit[ArcTan[a t], t -> -Infinity]",
        "-1/2*(Sqrt[a^2]*Pi)/a",
      ),
      (
        "Limit[Tanh[a t + b], t -> Infinity]",
        "ConditionalExpression[1, Element[b, Reals] && a > 0]",
      ),
      (
        "Limit[Tanh[-a t], t -> Infinity]",
        "ConditionalExpression[-1, a > 0]",
      ),
      (
        "Limit[Coth[a t], t -> Infinity]",
        "ConditionalExpression[1, a > 0]",
      ),
      (
        "Limit[Sinh[a t], t -> Infinity]",
        "ConditionalExpression[Infinity, a > 0]",
      ),
      (
        "Limit[Cosh[a t], t -> Infinity]",
        "ConditionalExpression[Infinity, a > 0]",
      ),
      (
        "Limit[Sech[a t], t -> Infinity]",
        "ConditionalExpression[0, a > 0]",
      ),
      (
        "Limit[Erfc[a t], t -> Infinity]",
        "ConditionalExpression[0, a > 0]",
      ),
      ("Limit[E^(a/t), t -> Infinity]", "1"),
      ("Limit[a^(1/t), t -> Infinity]", "1"),
      ("Limit[Log[a t], t -> Infinity]", "Infinity"),
      ("Limit[a Log[t], t -> Infinity]", "a*Infinity"),
      (
        "Limit[Log[t]/t^a, t -> Infinity]",
        "ConditionalExpression[0, a > 0]",
      ),
      (
        "Limit[t^a Log[t], t -> 0]",
        "ConditionalExpression[0, a > 0]",
      ),
      ("Limit[t^a Log[t], t -> 0, Assumptions -> a > 0]", "0"),
      ("Limit[t^a, t -> 0, Assumptions -> a < 0]", "Indeterminate"),
      ("Limit[t^(a + 1), t -> 0, Assumptions -> a > 0]", "0"),
      (
        r#"Limit[t^(a + 1), t -> 0, Direction -> "FromAbove"]"#,
        "ConditionalExpression[0, a > -1]",
      ),
      (
        "Limit[t^a (1 - t)^b, t -> 0, Assumptions -> a > 0 && b > 0]",
        "0",
      ),
      (
        "Limit[t^a (1 - t)^b, t -> 1, Assumptions -> a > 0 && b > 0]",
        "0",
      ),
      (
        r#"Limit[E^(-a/t), t -> 0, Direction -> "FromAbove", Assumptions -> a > 0]"#,
        "0",
      ),
      ("Limit[E^(-a/t^2), t -> 0, Assumptions -> a > 0]", "0"),
      ("Limit[E^(-a/t^2)/t, t -> 0, Assumptions -> a > 0]", "0"),
      ("Limit[E^(-1/t^2)/t, t -> 0]", "0"),
      ("Limit[Sin[a t]/t, t -> 0, Assumptions -> a > 0]", "a"),
      ("Limit[Sin[a t]/(b t), t -> 0]", "a/b"),
      (
        r#"Limit[a/t, t -> 0, Direction -> "FromAbove", Assumptions -> a > 0]"#,
        "Infinity",
      ),
      ("Limit[a/t^2, t -> 0, Assumptions -> a > 0]", "Infinity"),
      ("Limit[a/t^2, t -> 0, Assumptions -> a < 0]", "-Infinity"),
      ("Limit[a/t^2, t -> 0]", "a*Infinity"),
      ("Limit[a/t, t -> 0]", "Indeterminate"),
    ] {
      clear_state();
      assert_eq!(interpret(code).unwrap(), expected, "{code}");
    }
  }
}

mod limits_of_radicals_with_parameters {
  use super::*;

  // Issue 4003: a vanishing radicand with a symbolic coefficient.
  #[test]
  fn matches_wolframscript() {
    for (code, expected) in [
      ("Limit[Sqrt[h^4 (1 + a^2)]/h^2, h -> 0]", "Sqrt[1 + a^2]"),
      (
        "Limit[Sqrt[h^4 (1 + a^2)]/h^2, h -> 0, Assumptions -> Element[a, Reals]]",
        "Sqrt[1 + a^2]",
      ),
      ("Limit[Sqrt[2 h^4]/h^2, h -> 0]", "Sqrt[2]"),
      ("Limit[Sqrt[a h^4]/h^2, h -> 0]", "Sqrt[a]"),
      (
        "Limit[Sqrt[a h^4]/h^2, h -> 0, Assumptions -> a > 0]",
        "Sqrt[a]",
      ),
      ("Limit[Sqrt[a^2 h^4]/h^2, h -> 0]", "Sqrt[a^2]"),
      ("Limit[Sqrt[a h^2]/h, h -> 0]", "Indeterminate"),
      (
        "Limit[Sqrt[a h^2]/h, h -> 0, Assumptions -> a > 0]",
        "Indeterminate",
      ),
      (
        r#"Limit[Sqrt[a h^2]/h, h -> 0, Direction -> "FromAbove", Assumptions -> a > 0]"#,
        "Sqrt[a]",
      ),
      (
        r#"Limit[Sqrt[a h^2]/h, h -> 0, Direction -> "FromBelow", Assumptions -> a > 0]"#,
        "-Sqrt[a]",
      ),
      ("Limit[Sqrt[a h^2]/Abs[h], h -> 0]", "Sqrt[a]"),
      ("Limit[(a h^6)^(1/3)/h^2, h -> 0]", "a^(1/3)"),
      ("Limit[Sqrt[a h^4 + b h^5]/h^2, h -> 0]", "Sqrt[a]"),
      (
        "Limit[Sqrt[a h^4 + b h^5]/h^2, h -> 0, Assumptions -> a > 0]",
        "Sqrt[a]",
      ),
      (
        "Limit[Sqrt[(x - 1)^4 (1 + c^2)]/(x - 1)^2, x -> 1]",
        "Sqrt[1 + c^2]",
      ),
      (
        "Limit[Sqrt[(x - b)^4 (1 + c^2)]/(x - b)^2, x -> b]",
        "Sqrt[1 + c^2]",
      ),
      ("Limit[(Sqrt[a + h] - Sqrt[a])/h, h -> 0]", "1/(2*Sqrt[a])"),
      (
        "Limit[(Sqrt[x] - Sqrt[a])/(x - a), x -> a]",
        "1/(2*Sqrt[a])",
      ),
      ("Limit[Sqrt[a^2 x^2 + x]/x, x -> Infinity]", "Sqrt[a^2]"),
      (
        "Limit[Sqrt[a^2 x^2 + x]/x, x -> Infinity, Assumptions -> a > 0]",
        "a",
      ),
      ("Limit[Sqrt[a x^4]/x^2, x -> Infinity]", "Sqrt[a]"),
      ("Limit[Sqrt[a x^4 + x]/x^2, x -> -Infinity]", "Sqrt[a]"),
      ("Limit[Sqrt[x^2 + a x] - x, x -> Infinity]", "a/2"),
      ("Limit[Sqrt[x^2 + a x] + x, x -> -Infinity]", "-1/2*a"),
      ("Limit[(x^2 + a x)/(b x^2 + 1), x -> -Infinity]", "b^(-1)"),
      ("Limit[(E^(a h) - 1)/h, h -> 0]", "a"),
      ("Limit[(Sin[a h])^2/h^2, h -> 0]", "a^2"),
      ("Limit[(1 - Cos[a h])/h^2, h -> 0]", "a^2/2"),
      ("Limit[(1 + a h)^(1/h), h -> 0]", "E^a"),
      ("Limit[(a^h - 1)/h, h -> 0]", "Log[a]"),
      ("Limit[(a^h - b^h)/h, h -> 0]", "Log[a] - Log[b]"),
      ("Limit[Log[1 + a h]/h, h -> 0]", "a"),
      ("Limit[((x + h)^n - x^n)/h, h -> 0]", "n*x^(-1 + n)"),
      ("Limit[(x^n - a^n)/(x - a), x -> a]", "a^(-1 + n)*n"),
      ("Limit[Tan[a x]/Sin[b x], x -> 0]", "a/b"),
      ("Limit[Abs[a h]/h, h -> 0]", "Indeterminate"),
      (
        r#"Limit[Abs[a h]/h, h -> 0, Direction -> "FromAbove"]"#,
        "Abs[a]",
      ),
    ] {
      clear_state();
      assert_eq!(interpret(code).unwrap(), expected, "{code}");
    }
  }
}

mod limits_at_minus_infinity_with_parameters {
  use super::*;

  // Issue 4009: the leading term decides next to a symbolic constant.
  #[test]
  fn matches_wolframscript() {
    for (code, expected) in [
      ("Limit[x^3 - x + y^2, x -> -Infinity]", "-Infinity"),
      ("Limit[x^3 - x, x -> -Infinity]", "-Infinity"),
      ("Limit[x^3 + y, x -> -Infinity]", "-Infinity"),
      ("Limit[x^3 - x + y^2, x -> Infinity]", "Infinity"),
      ("Limit[x^4 - x + y^2, x -> -Infinity]", "Infinity"),
      ("Limit[-x^4 + a x^3 + b, x -> -Infinity]", "-Infinity"),
      ("Limit[a x^3 + x, x -> -Infinity]", "a*-Infinity"),
      ("Limit[a x^2 + x, x -> -Infinity]", "a*Infinity"),
      (
        "Limit[a x^3 + x, x -> -Infinity, Assumptions -> a > 0]",
        "-Infinity",
      ),
      (
        "Limit[a x^3 + x, x -> Infinity, Assumptions -> a < 0]",
        "-Infinity",
      ),
      ("Limit[(x^3 + y)/(x^2 + z), x -> -Infinity]", "-Infinity"),
      ("Limit[(x^3 + y)/(2 x^3 + z), x -> -Infinity]", "1/2"),
      ("Limit[(a x + b)/(c x + d), x -> -Infinity]", "a/c"),
      ("Limit[(a x + b)/(c x + d), x -> Infinity]", "a/c"),
      ("Limit[Sqrt[x^2 + y]/x, x -> -Infinity]", "-1"),
      (
        "Limit[x^(1/3) + y, x -> -Infinity]",
        "DirectedInfinity[(-1)^(1/3)]",
      ),
      ("Limit[x^2 + Sin[x] + y, x -> -Infinity]", "Infinity"),
      ("Limit[x + E^x + y, x -> -Infinity]", "-Infinity"),
      ("Limit[x + E^(-x) + y, x -> -Infinity]", "Infinity"),
      ("Limit[1/x + y, x -> -Infinity]", "y"),
      ("Limit[y/x, x -> -Infinity]", "0"),
      ("Limit[z^3 - w z + w^2, z -> -Infinity]", "-Infinity"),
      (
        "Limit[x^5 - y x^3 + y^2 x - 1, x -> -Infinity]",
        "-Infinity",
      ),
      ("Limit[Log[x^2 + y], x -> -Infinity]", "Infinity"),
      ("Limit[ArcTan[x + y], x -> -Infinity]", "-1/2*Pi"),
      ("Limit[x y - x^2, x -> -Infinity]", "-Infinity"),
      ("Limit[(x - y)^3, x -> -Infinity]", "-Infinity"),
      ("Limit[(x - y)^2 (x + z), x -> -Infinity]", "-Infinity"),
      ("Limit[Pi x^3 + y, x -> -Infinity]", "-Infinity"),
      ("Limit[-2 x + y, x -> -Infinity]", "Infinity"),
      ("Limit[I x + 1, x -> Infinity]", "DirectedInfinity[I]"),
      (
        "Limit[(2 + 2 I) x, x -> Infinity]",
        "DirectedInfinity[(1 + I)/Sqrt[2]]",
      ),
      ("Limit[Sign[a x], x -> Infinity]", "Sign[a]"),
      ("Limit[Abs[a x]/x, x -> Infinity]", "Abs[a]"),
      ("Limit[Abs[x]/x, x -> Infinity]", "1"),
      ("Limit[Sign[x^3 - 100 x], x -> -Infinity]", "-1"),
    ] {
      clear_state();
      assert_eq!(interpret(code).unwrap(), expected, "{code}");
    }
  }
}

mod signs_under_assumptions {
  use super::*;

  // Comparisons that follow from the assumptions as linear inequalities.
  #[test]
  fn matches_wolframscript() {
    for (code, expected) in [
      ("Simplify[a - b > 0, a > b]", "True"),
      ("Simplify[1 - a < 0, a > 1]", "True"),
      ("Simplify[-1 + a > 0, a > 2]", "True"),
      ("Simplify[a s > 0, a > 0 && s < 0]", "False"),
      ("Simplify[2 a - b > 0, a > b > 0]", "True"),
      ("Simplify[s - 3 > 0, s > 3 && b > 0]", "True"),
      ("Simplify[1 + s^2 > 0, Element[s, Reals]]", "True"),
      ("Simplify[x > 0, x > -1]", "x > 0"),
      ("Simplify[x >= 0, x > 0]", "True"),
      ("Simplify[x < 0, x >= 0]", "False"),
      ("Simplify[x + y > z, x > z && y > 0]", "True"),
      ("Simplify[a b >= 0, a >= 0 && b >= 0]", "True"),
      ("Simplify[x > 5, x < 3]", "False"),
      ("Simplify[Sqrt[x] > 0, x > 0]", "True"),
      ("Simplify[Log[x] > 0, x > 1]", "True"),
      ("Simplify[1/x > 0, x > 0]", "True"),
      ("Refine[a - b > 0, a > b]", "True"),
      ("Refine[x < 0, x > 2]", "False"),
    ] {
      clear_state();
      assert_eq!(interpret(code).unwrap(), expected, "{code}");
    }
  }
}

mod limits_by_growth {
  use super::*;

  // Growths with factorials, iterated logarithms and cancelling leading terms.
  #[test]
  fn matches_wolframscript() {
    for (code, expected) in [
      ("Limit[n!^(1/n), n -> Infinity]", "Infinity"),
      ("Limit[n!^(1/n)/n, n -> Infinity]", "E^(-1)"),
      ("Limit[Log[n!]/n, n -> Infinity]", "Infinity"),
      ("Limit[LogGamma[n]/n, n -> Infinity]", "Infinity"),
      ("Limit[(2 n)!/n!, n -> Infinity]", "Infinity"),
      ("Limit[x^100/Exp[x], x -> Infinity]", "0"),
      ("Limit[Log[Log[x]]/Log[x], x -> Infinity]", "0"),
      ("Limit[Log[Log[x]], x -> Infinity]", "Infinity"),
      ("Limit[Log[x]/Log[Log[x]]^3, x -> Infinity]", "Infinity"),
      ("Limit[Log[x + 1] - Log[x], x -> Infinity]", "0"),
      ("Limit[Log[x]^(1/Log[Log[x]]), x -> Infinity]", "E"),
      ("Limit[x/(x + Sqrt[x]), x -> -Infinity]", "1"),
      ("Limit[Sin[1/x], x -> 0]", "Indeterminate"),
      ("Limit[x^x, x -> Infinity]", "Infinity"),
      ("Limit[x^(1/x), x -> Infinity]", "1"),
      ("Limit[x^(1/Log[x]), x -> Infinity]", "E"),
      ("Limit[E^x/x^x, x -> Infinity]", "0"),
      ("Limit[(1 + 1/x)^(x^2)/E^x, x -> Infinity]", "1/Sqrt[E]"),
      ("Limit[(Log[x + 1]/Log[x])^(x Log[x]), x -> Infinity]", "E"),
      ("Limit[x (Log[x + a] - Log[x]), x -> Infinity]", "a"),
      ("Limit[(x + Sin[x])/x, x -> Infinity]", "1"),
      (
        "Limit[Sqrt[x + Sqrt[x + Sqrt[x]]] - Sqrt[x], x -> Infinity]",
        "1/2",
      ),
      ("Limit[(x + 1)^(1/3) - x^(1/3), x -> Infinity]", "0"),
      ("Limit[E^(x + 1/x) - E^x, x -> Infinity]", "Infinity"),
      ("Limit[x (E^(1/x) - 1), x -> Infinity]", "1"),
      ("Limit[Cosh[x] - Sinh[x], x -> Infinity]", "0"),
      ("Limit[x^2 (1 - Cos[1/x]), x -> Infinity]", "1/2"),
      ("Limit[(E^x + x)^(1/x), x -> Infinity]", "E"),
      (
        "Limit[(a^x + b^x)^(1/x), x -> Infinity, Assumptions -> a > b > 1]",
        "a",
      ),
      ("Limit[Erfc[x] x E^(x^2), x -> Infinity]", "1/Sqrt[Pi]"),
      (
        "Limit[Gamma[x + 1/2]/(Gamma[x] Sqrt[x]), x -> Infinity]",
        "1",
      ),
      (
        "Limit[HarmonicNumber[n] - Log[n], n -> Infinity]",
        "EulerGamma",
      ),
      ("Limit[(ArcTan[x] - Pi/2) x, x -> Infinity]", "-1"),
      ("Limit[x ArcCot[x], x -> Infinity]", "1"),
      ("AsymptoticGreater[Exp[x], x^100, x -> Infinity]", "True"),
      ("AsymptoticLess[Log[Log[x]], Log[x], x -> Infinity]", "True"),
      ("Limit[HarmonicNumber[n]/Log[n], n -> Infinity]", "1"),
      (
        "Limit[HarmonicNumber[2 n] - HarmonicNumber[n], n -> Infinity]",
        "Log[2]",
      ),
      ("Limit[Binomial[2 n, n], n -> Infinity]", "Infinity"),
      ("Limit[1/Binomial[2 n, n], n -> Infinity]", "0"),
      ("Limit[Binomial[2 n, n]^(1/n), n -> Infinity]", "4"),
      (
        "Limit[Binomial[2 n, n] Sqrt[n]/4^n, n -> Infinity]",
        "1/Sqrt[Pi]",
      ),
      ("Limit[Binomial[n, 2]/n^2, n -> Infinity]", "1/2"),
      (
        "Limit[n!/(n^n E^(-n) Sqrt[n]), n -> Infinity]",
        "Sqrt[2*Pi]",
      ),
      ("Limit[n!/n^n, n -> Infinity]", "0"),
      ("Limit[2^n/n!, n -> Infinity]", "0"),
      ("Limit[n^100/n!, n -> Infinity]", "0"),
      ("Limit[Gamma[n + a]/(Gamma[n] n^a), n -> Infinity]", "1"),
    ] {
      clear_state();
      assert_eq!(interpret(code).unwrap(), expected, "{code}");
    }
  }
}
