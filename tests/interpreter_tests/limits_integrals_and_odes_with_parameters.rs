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

mod definite_integrals_of_exponentials_with_parameters {
  use super::*;

  // Issue 3992: Laplace-type and Gaussian integrals for symbolic rates.
  #[test]
  fn matches_wolframscript() {
    for (code, expected) in [
      (
        "Integrate[t E^(-s t), {t, 0, Infinity}, Assumptions -> s > 0]",
        "s^(-2)",
      ),
      (
        "Integrate[Cos[t] E^(-s t), {t, 0, Infinity}, Assumptions -> s > 0]",
        "s/(1 + s^2)",
      ),
      (
        "Integrate[Sin[t] E^(-s t), {t, 0, Infinity}, Assumptions -> s > 0]",
        "(1 + s^2)^(-1)",
      ),
      (
        "Integrate[E^(-s t), {t, 0, Infinity}, Assumptions -> s > 0]",
        "s^(-1)",
      ),
      ("Integrate[x^10 E^(-x/3), {x, 0, Infinity}]", "642831033600"),
      ("Integrate[x^6 E^(-x/2), {x, 0, Infinity}]", "92160"),
      ("Integrate[x^7 E^(-x/2), {x, 0, Infinity}]", "1290240"),
      (
        "Integrate[x^12 E^(-2 x/5), {x, 0, Infinity}]",
        "571014404296875/8",
      ),
      ("Integrate[x^10 E^(-x), {x, 0, Infinity}]", "3628800"),
      ("Integrate[x^9 E^(-3 x), {x, 0, Infinity}]", "4480/729"),
      (
        "Integrate[t^2 E^(-s t), {t, 0, Infinity}, Assumptions -> s > 0]",
        "2/s^3",
      ),
      (
        "Integrate[t^3 E^(-s t), {t, 0, Infinity}, Assumptions -> s > 0]",
        "6/s^4",
      ),
      (
        "Integrate[(1 + t) E^(-s t), {t, 0, Infinity}, Assumptions -> s > 0]",
        "(1 + s)/s^2",
      ),
      (
        "Integrate[t E^(-s t), {t, 0, Infinity}]",
        "ConditionalExpression[s^(-2), Re[s] > 0]",
      ),
      (
        "Integrate[E^(-s t), {t, 0, Infinity}]",
        "ConditionalExpression[s^(-1), Re[s] > 0]",
      ),
      (
        "Integrate[E^(-a x^2), {x, -Infinity, Infinity}, Assumptions -> a > 0]",
        "Sqrt[Pi]/Sqrt[a]",
      ),
      (
        "Integrate[x^2 E^(-a x^2), {x, 0, Infinity}, Assumptions -> a > 0]",
        "Sqrt[Pi]/(4*a^(3/2))",
      ),
      ("Integrate[x^10 E^(x/3), {x, -Infinity, 0}]", "642831033600"),
      (
        "Integrate[x^10 E^(-x/3), {x, 1, Infinity}]",
        "897142977723/E^(1/3)",
      ),
      (
        "Integrate[t Cos[t] E^(-s t), {t, 0, Infinity}, Assumptions -> s > 0]",
        "(-1 + s^2)/(1 + s^2)^2",
      ),
      (
        "Integrate[Cos[w t] E^(-s t), {t, 0, Infinity}, Assumptions -> s > 0 && w > 0]",
        "s/(s^2 + w^2)",
      ),
      (
        "Integrate[t^2 E^(-s t), {t, 0, Infinity}]",
        "ConditionalExpression[2/s^3, Re[s] > 0]",
      ),
      (
        "Integrate[Cos[t] E^(-s t), {t, 0, Infinity}]",
        "ConditionalExpression[s/(1 + s^2), Re[s] > 0]",
      ),
      (
        "Integrate[Cos[w t] E^(-s t), {t, 0, Infinity}]",
        "ConditionalExpression[s/(s^2 + w^2), Abs[Im[w]] < Re[s]]",
      ),
      (
        "Integrate[Sin[w t] E^(-s t), {t, 0, Infinity}, Assumptions -> s > 0 && Element[w, Reals]]",
        "w/(s^2 + w^2)",
      ),
      (
        "Integrate[(a t^2 + b) E^(-s t), {t, 0, Infinity}, Assumptions -> s > 0]",
        "(2*a + b*s^2)/s^3",
      ),
      (
        "Integrate[E^(s t), {t, 0, Infinity}, Assumptions -> s < 0]",
        "-s^(-1)",
      ),
      (
        "Integrate[E^(s t), {t, 0, Infinity}]",
        "ConditionalExpression[-s^(-1), Re[s] < 0]",
      ),
      (
        "Integrate[E^(s t), {t, 0, Infinity}, Assumptions -> s > 0]",
        "Integrate[E^(s*t), {t, 0, Infinity}, Assumptions -> s > 0]",
      ),
      (
        "Integrate[E^(s t), {t, -Infinity, 0}, Assumptions -> s > 0]",
        "s^(-1)",
      ),
      (
        "Integrate[E^(s t), {t, -Infinity, 0}]",
        "ConditionalExpression[s^(-1), Re[s] > 0]",
      ),
      (
        "Integrate[E^(-s Abs[t]), {t, -Infinity, Infinity}, Assumptions -> s > 0]",
        "2/s",
      ),
      (
        "Integrate[t E^(-s t), {t, 1, Infinity}, Assumptions -> s > 0]",
        "(1 + s)/(E^s*s^2)",
      ),
      (
        "Integrate[E^(-s t), {t, a, Infinity}, Assumptions -> s > 0]",
        "1/(E^(a*s)*s)",
      ),
      (
        "Integrate[t E^(-s t), {t, 0, Infinity}, Assumptions -> s > 2]",
        "s^(-2)",
      ),
      (
        "Integrate[y^3 E^(-k y), {y, 0, Infinity}, Assumptions -> k > 0]",
        "6/k^4",
      ),
      (
        "Integrate[y^3 E^(-y/k), {y, 0, Infinity}, Assumptions -> k > 0]",
        "6*k^4",
      ),
      (
        "Integrate[t E^(-(a + b) t), {t, 0, Infinity}, Assumptions -> a > 0 && b > 0]",
        "(a + b)^(-2)",
      ),
      (
        "Integrate[E^(-a t) - E^(-b t), {t, 0, Infinity}, Assumptions -> a > 0 && b > 0]",
        "a^(-1) - b^(-1)",
      ),
      (
        "Integrate[x^20 E^(-x/7), {x, 0, Infinity}]",
        "1358887354386978281296257342996480000",
      ),
      (
        "Integrate[x^4 E^(-x/3) Sin[x], {x, 0, Infinity}]",
        "-2187/3125",
      ),
      (
        "Integrate[x^3 E^(-2 x) Cos[3 x], {x, 0, Infinity}]",
        "-714/28561",
      ),
      (
        "Integrate[E^(-x/3) (x^10 + x^2 - 1), {x, 0, Infinity}]",
        "642831033651",
      ),
      (
        "Integrate[x^10 E^(-x/3), x]",
        "(-642831033600 - 214277011200*x - 35712835200*x^2 - 3968092800*x^3 - 330674400*x^4 - 22044960*x^5 - 1224720*x^6 - 58320*x^7 - 2430*x^8 - 90*x^9 - 3*x^10)/E^(x/3)",
      ),
      (
        "Integrate[t Sin[t] E^(-s t), {t, 0, Infinity}, Assumptions -> s > 0]",
        "(2*s)/(1 + s^2)^2",
      ),
      (
        "Integrate[x E^(-a x^2), {x, 0, Infinity}, Assumptions -> a > 0]",
        "1/(2*a)",
      ),
      (
        "Integrate[x E^(-a x^2), {x, 0, Infinity}]",
        "ConditionalExpression[1/(2*a), Re[a] > 0]",
      ),
      (
        "Integrate[E^(-a x^2), {x, 0, Infinity}, Assumptions -> a > 0]",
        "Sqrt[Pi]/(2*Sqrt[a])",
      ),
      (
        "Integrate[E^(-a x^2), {x, -Infinity, Infinity}]",
        "ConditionalExpression[Sqrt[Pi]/Sqrt[a], Re[a] > 0]",
      ),
      (
        "Integrate[x^2 E^(-a x^2), {x, -Infinity, Infinity}]",
        "ConditionalExpression[Sqrt[Pi]/(2*a^(3/2)), Re[a] > 0]",
      ),
      (
        "Integrate[E^(-x^2/(2 s^2)), {x, -Infinity, Infinity}, Assumptions -> s > 0]",
        "Sqrt[2*Pi]*s",
      ),
      (
        "Integrate[1/x^a, {x, 1, Infinity}, Assumptions -> a > 1]",
        "(-1 + a)^(-1)",
      ),
      (
        "Integrate[x^(-a), {x, 1, Infinity}]",
        "ConditionalExpression[(-1 + a)^(-1), Re[a] > 1]",
      ),
      (
        "Integrate[1/(x^2 + a^2), {x, 0, Infinity}, Assumptions -> a > 0]",
        "Pi/(2*a)",
      ),
      (
        "Integrate[1/(x^2 + a^2), {x, -Infinity, Infinity}, Assumptions -> a > 0]",
        "Pi/a",
      ),
      (
        "Integrate[1/(x + a)^2, {x, 0, Infinity}, Assumptions -> a > 0]",
        "a^(-1)",
      ),
      ("Integrate[a E^(-t), {t, 0, Infinity}]", "a"),
      ("Integrate[Exp[-x] + a/x^2, {x, 1, Infinity}]", "a + E^(-1)"),
      (
        "Integrate[2^(-s t), {t, 0, Infinity}, Assumptions -> s > 0]",
        "1/(s*Log[2])",
      ),
      (
        "Integrate[E^(-s t) Sinh[t], {t, 0, Infinity}, Assumptions -> s > 1]",
        "(-1 + s^2)^(-1)",
      ),
    ] {
      clear_state();
      assert_eq!(interpret(code).unwrap(), expected, "{code}");
    }
  }
}

mod conditions_of_convergence {
  use super::*;

  // The conditions under which integrals with symbolic rates converge.
  #[test]
  fn matches_wolframscript() {
    for (code, expected) in [
      (
        "Integrate[E^(-(a + b) t), {t, 0, Infinity}]",
        "ConditionalExpression[(a + b)^(-1), Re[a + b] > 0]",
      ),
      (
        "Integrate[E^(-a b t), {t, 0, Infinity}]",
        "ConditionalExpression[1/(a*b), Re[a*b] > 0]",
      ),
      (
        "Integrate[t E^(-2 s t), {t, 0, Infinity}]",
        "ConditionalExpression[1/(4*s^2), Re[s] > 0]",
      ),
      (
        "Integrate[E^((1 - s) t), {t, 0, Infinity}]",
        "ConditionalExpression[(-1 + s)^(-1), Re[s] > 1]",
      ),
      (
        "Integrate[E^(-(s - 2) t), {t, 0, Infinity}]",
        "ConditionalExpression[(-2 + s)^(-1), Re[s] > 2]",
      ),
      (
        "Integrate[E^(-s t) Cos[w t], {t, 0, Infinity}, Assumptions -> s > 0]",
        "ConditionalExpression[s/(s^2 + w^2), s > Abs[Im[w]]]",
      ),
      (
        "Integrate[E^(-s t) Sin[w t], {t, 0, Infinity}]",
        "ConditionalExpression[w/(s^2 + w^2), Abs[Im[w]] < Re[s]]",
      ),
      (
        "Integrate[E^(-t) Sin[w t], {t, 0, Infinity}]",
        "ConditionalExpression[w/(1 + w^2), Abs[Im[w]] < 1]",
      ),
      (
        "Integrate[E^(-t) Cos[w t], {t, 0, Infinity}, Assumptions -> w > 0]",
        "(1 + w^2)^(-1)",
      ),
      (
        "Integrate[E^(-t) t Cos[w t], {t, 0, Infinity}, Assumptions -> w > 0]",
        "(1 - w^2)/(1 + w^2)^2",
      ),
      (
        "Integrate[E^(-s t) Sin[t + c], {t, 0, Infinity}, Assumptions -> s > 0]",
        "(Cos[c] + s*Sin[c])/(1 + s^2)",
      ),
      (
        "Integrate[E^(-s t) Sin[t]^2, {t, 0, Infinity}, Assumptions -> s > 0]",
        "2/(4*s + s^3)",
      ),
      (
        "Integrate[E^(-s t) Sin[t] Cos[2 t], {t, 0, Infinity}, Assumptions -> s > 0]",
        "(-3 + s^2)/(9 + 10*s^2 + s^4)",
      ),
      (
        "Integrate[E^(-s t) Sinh[a t], {t, 0, Infinity}, Assumptions -> s > a > 0]",
        "-(a/(a^2 - s^2))",
      ),
      (
        "Integrate[E^(-s t - I w t), {t, 0, Infinity}, Assumptions -> s > 0 && Element[w, Reals]]",
        "(s + I*w)^(-1)",
      ),
      (
        "Integrate[E^(-s t - I w t), {t, 0, Infinity}]",
        "ConditionalExpression[(s + I*w)^(-1), Re[s] > Im[w]]",
      ),
      (
        "Integrate[E^(I w t), {t, 0, Infinity}, Assumptions -> w > 0]",
        "Integrate[E^(I*t*w), {t, 0, Infinity}, Assumptions -> w > 0]",
      ),
      (
        "Integrate[t E^(-t - I w t), {t, 0, Infinity}, Assumptions -> Element[w, Reals]]",
        "(1 + I*w)^(-2)",
      ),
      (
        "Integrate[E^(-s t), {t, 0, Infinity}, GenerateConditions -> False]",
        "s^(-1)",
      ),
      (
        "Integrate[E^(-s t), {t, 1, Infinity}]",
        "ConditionalExpression[1/(E^s*s), Re[s] > 0]",
      ),
      (
        "Integrate[E^(-s t), {t, a, Infinity}]",
        "ConditionalExpression[1/(E^(a*s)*s), Re[s] > 0]",
      ),
      (
        "Integrate[a E^(-t) + E^(-s t), {t, 0, Infinity}]",
        "ConditionalExpression[a + s^(-1), Re[s] > 0]",
      ),
      ("Integrate[E^(-x y), {x, 1, 2}, {y, 0, Infinity}]", "Log[2]"),
      ("Integrate[y E^(-x y), {y, 0, Infinity}, {x, 1, 2}]", "1/2"),
      (
        "Integrate[E^(-a x - b y), {x, 0, Infinity}, {y, 0, Infinity}, Assumptions -> a > 0 && b > 0]",
        "1/(a*b)",
      ),
      (
        "Integrate[E^(-(x - m)^2/(2 s^2)), {x, -Infinity, Infinity}, Assumptions -> s > 0]",
        "Sqrt[2*Pi]*s",
      ),
      (
        "Integrate[x E^(-(x - m)^2/(2 s^2)), {x, -Infinity, Infinity}, Assumptions -> s > 0]",
        "m*Sqrt[2*Pi]*s",
      ),
      (
        "Integrate[E^(-a x^2 + b x), {x, -Infinity, Infinity}, Assumptions -> a > 0]",
        "(E^(b^2/(4*a))*Sqrt[Pi])/Sqrt[a]",
      ),
      (
        "Integrate[E^(-a x^2 + b x), {x, -Infinity, Infinity}]",
        "ConditionalExpression[(E^(b^2/(4*a))*Sqrt[Pi])/Sqrt[a], Re[a] > 0]",
      ),
      (
        "Integrate[x^4 E^(-a x^2), {x, -Infinity, Infinity}, Assumptions -> a > 0]",
        "(3*Sqrt[Pi])/(4*a^(5/2))",
      ),
      (
        "Integrate[x^3 E^(-a x^2), {x, 0, Infinity}, Assumptions -> a > 0]",
        "1/(2*a^2)",
      ),
      (
        "Integrate[x^3 E^(-a x^2), {x, -Infinity, Infinity}]",
        "ConditionalExpression[0, Re[a] > 0]",
      ),
      (
        "Integrate[c x^4 E^(-a x^2), {x, 0, Infinity}]",
        "ConditionalExpression[(3*c*Sqrt[Pi])/(8*a^(5/2)), Re[a] > 0]",
      ),
      (
        "Integrate[E^(-a x^2) Cos[b x], {x, -Infinity, Infinity}, Assumptions -> a > 0]",
        "Sqrt[Pi]/(Sqrt[a]*E^(b^2/(4*a)))",
      ),
      (
        "Integrate[E^(-x^2) Cos[b x], {x, -Infinity, Infinity}]",
        "Sqrt[Pi]/E^(b^2/4)",
      ),
      (
        "Integrate[E^(-x^2) Cos[2 x], {x, 0, Infinity}]",
        "Sqrt[Pi]/(2*E)",
      ),
      (
        "Integrate[E^(-a x^2), {x, 0, b}]",
        "(Sqrt[Pi]*Erf[Sqrt[a]*b])/(2*Sqrt[a])",
      ),
      (
        "Integrate[x^2 E^(-a Abs[x]), {x, -Infinity, Infinity}, Assumptions -> a > 0]",
        "4/a^3",
      ),
      (
        "Integrate[x^(-a), {x, 1, Infinity}, Assumptions -> a > 2]",
        "(-1 + a)^(-1)",
      ),
      (
        "Integrate[x^a, {x, 1, Infinity}]",
        "ConditionalExpression[-(1 + a)^(-1), Re[a] < -1]",
      ),
      (
        "Integrate[1/(1 + x^2)^a, {x, 0, Infinity}, Assumptions -> a > 1]",
        "(Sqrt[Pi]*Gamma[-1/2 + a])/(2*Gamma[a])",
      ),
      (
        "Integrate[1/(a^2 + x^2)^2, {x, 0, Infinity}, Assumptions -> a > 0]",
        "Pi/(4*a^3)",
      ),
      (
        "Integrate[x/(a + x^2)^2, {x, 0, Infinity}, Assumptions -> a > 0]",
        "1/(2*a)",
      ),
    ] {
      clear_state();
      assert_eq!(interpret(code).unwrap(), expected, "{code}");
    }
  }
}

mod gamma_and_beta_integrals {
  use super::*;

  // Issue 3999: symbolic exponents lead to gamma functions.
  #[test]
  fn matches_wolframscript() {
    for (code, expected) in [
      (
        "Integrate[x^a E^(-x), {x, 0, Infinity}, Assumptions -> a > 0]",
        "Gamma[1 + a]",
      ),
      (
        "Integrate[x^a (1 - x)^b, {x, 0, 1}, Assumptions -> a > 0 && b > 0]",
        "(Gamma[1 + a]*Gamma[1 + b])/Gamma[2 + a + b]",
      ),
      ("Integrate[x^3 E^(-x), {x, 0, Infinity}]", "6"),
      (
        "Integrate[x^a E^(-x), {x, 0, Infinity}]",
        "ConditionalExpression[Gamma[1 + a], Re[a] > -1]",
      ),
      (
        "Integrate[x^a (1 - x)^b, {x, 0, 1}]",
        "ConditionalExpression[(Gamma[1 + a]*Gamma[1 + b])/Gamma[2 + a + b], Re[a] > -1 && Re[b] > -1]",
      ),
      (
        "Integrate[x^(a - 1) E^(-x), {x, 0, Infinity}, Assumptions -> a > 0]",
        "Gamma[a]",
      ),
      (
        "Integrate[x^(a - 1) (1 - x)^(b - 1), {x, 0, 1}, Assumptions -> a > 0 && b > 0]",
        "(Gamma[a]*Gamma[b])/Gamma[a + b]",
      ),
      (
        "Integrate[x^a E^(-s x), {x, 0, Infinity}, Assumptions -> a > 0 && s > 0]",
        "s^(-1 - a)*Gamma[1 + a]",
      ),
      (
        "Integrate[x^a E^(-s x), {x, 0, Infinity}]",
        "ConditionalExpression[s^(-1 - a)*Gamma[1 + a], Re[a] > -1 && Re[s] > 0]",
      ),
      (
        "Integrate[x^a E^(-2 x), {x, 0, Infinity}, Assumptions -> a > 0]",
        "2^(-1 - a)*Gamma[1 + a]",
      ),
      (
        "Integrate[c x^a E^(-x), {x, 0, Infinity}, Assumptions -> a > 0]",
        "c*Gamma[1 + a]",
      ),
      (
        "Integrate[y^n E^(-y), {y, 0, Infinity}, Assumptions -> n > 3]",
        "Gamma[1 + n]",
      ),
      (
        "Integrate[x^a E^(-x^2), {x, 0, Infinity}, Assumptions -> a > 0]",
        "Gamma[(1 + a)/2]/2",
      ),
      (
        "Integrate[x^a E^(-x^2), {x, 0, Infinity}]",
        "ConditionalExpression[Gamma[(1 + a)/2]/2, Re[a] > -1]",
      ),
      (
        "Integrate[x^a E^(-x^3), {x, 0, Infinity}, Assumptions -> a > 0]",
        "Gamma[(1 + a)/3]/3",
      ),
      ("Integrate[Sqrt[x] E^(-x), {x, 0, Infinity}]", "Sqrt[Pi]/2"),
      (
        "Integrate[x^(5/2) E^(-2 x), {x, 0, Infinity}]",
        "(15*Sqrt[Pi/2])/64",
      ),
      ("Integrate[x^(1/3) E^(-x), {x, 0, Infinity}]", "Gamma[4/3]"),
      (
        "Integrate[x^(1/3) E^(-s x), {x, 0, Infinity}, Assumptions -> s > 0]",
        "Gamma[4/3]/s^(4/3)",
      ),
      ("Integrate[E^(-x)/Sqrt[x], {x, 0, Infinity}]", "Sqrt[Pi]"),
      ("Integrate[E^(-x^3), {x, 0, Infinity}]", "Gamma[4/3]"),
      ("Integrate[E^(-x^4), {x, 0, Infinity}]", "Gamma[5/4]"),
      (
        "Integrate[x^a (1 - x)^2, {x, 0, 1}, Assumptions -> a > 0]",
        "2/(6 + 11*a + 6*a^2 + a^3)",
      ),
      (
        "Integrate[x^a (1 - x), {x, 0, 1}, Assumptions -> a > 0]",
        "(2 + 3*a + a^2)^(-1)",
      ),
      (
        "Integrate[x^2 (1 - x)^b, {x, 0, 1}, Assumptions -> b > 0]",
        "(2*Gamma[1 + b])/Gamma[4 + b]",
      ),
      (
        "Integrate[x^a Sqrt[1 - x], {x, 0, 1}, Assumptions -> a > 0]",
        "(Sqrt[Pi]*Gamma[1 + a])/(2*Gamma[5/2 + a])",
      ),
      ("Integrate[Sqrt[x] Sqrt[1 - x], {x, 0, 1}]", "Pi/8"),
      ("Integrate[x^(-1/2) (1 - x)^(-1/2), {x, 0, 1}]", "Pi"),
      (
        "Integrate[x^(-1/3) (1 - x)^(-2/3), {x, 0, 1}]",
        "(2*Pi)/Sqrt[3]",
      ),
      (
        "Integrate[x^a, {x, 0, 1}, Assumptions -> a > 0]",
        "(1 + a)^(-1)",
      ),
      (
        "Integrate[x^a, {x, 0, 1}]",
        "ConditionalExpression[(1 + a)^(-1), Re[a] > -1]",
      ),
      (
        "Integrate[x^a (1 - x^2)^b, {x, 0, 1}, Assumptions -> a > 0 && b > 0]",
        "(Gamma[(1 + a)/2]*Gamma[1 + b])/(2*Gamma[3/2 + a/2 + b])",
      ),
      (
        "Integrate[x^a/(1 + x)^b, {x, 0, Infinity}, Assumptions -> a > 0 && b > a + 1]",
        "(Gamma[1 + a]*Gamma[-1 - a + b])/Gamma[b]",
      ),
      (
        "Integrate[x^(a - 1)/(1 + x), {x, 0, Infinity}, Assumptions -> 0 < a < 1]",
        "Pi*Csc[a*Pi]",
      ),
      (
        "Integrate[x^a Log[x], {x, 0, 1}, Assumptions -> a > 0]",
        "-(1 + a)^(-2)",
      ),
      ("Integrate[x^a E^(-x), x]", "-Gamma[1 + a, x]"),
      (
        "Integrate[x^a E^(-x), {x, 1, Infinity}, Assumptions -> a > 0]",
        "Gamma[1 + a, 1]",
      ),
      (
        "Integrate[x^a E^(-x), {x, 0, 1}, Assumptions -> a > 0]",
        "Gamma[1 + a] - Gamma[1 + a, 1]",
      ),
      (
        "Integrate[x^n E^(-x), {x, 0, Infinity}, Assumptions -> Element[n, Integers] && n > 0]",
        "Gamma[1 + n]",
      ),
      (
        "Integrate[x^a (2 - x)^b, {x, 0, 2}, Assumptions -> a > 0 && b > 0]",
        "(2^(1 + a + b)*Gamma[1 + a]*Gamma[1 + b])/Gamma[2 + a + b]",
      ),
      (
        "Integrate[Sin[x]^a, {x, 0, Pi/2}, Assumptions -> a > 0]",
        "(Sqrt[Pi]*Gamma[(1 + a)/2])/(2*Gamma[1 + a/2])",
      ),
    ] {
      clear_state();
      assert_eq!(interpret(code).unwrap(), expected, "{code}");
    }
  }

  // Regression: assumptions on the real parts of the exponents left the
  // conditions they settle in a `ConditionalExpression`.
  #[test]
  fn real_part_assumptions_settle_the_conditions() {
    assert_eq!(
      interpret(
        "Integrate[x^(a - 1) (1 - x)^(b - 1), {x, 0, 1}, \
         Assumptions -> Re[a] > 0 && Re[b] > 0]"
      )
      .unwrap(),
      "(Gamma[a]*Gamma[b])/Gamma[a + b]"
    );
    assert_eq!(
      interpret(
        "Integrate[x^(a - 1) E^(-x), {x, 0, Infinity}, Assumptions -> Re[a] > 0]"
      )
      .unwrap(),
      "Gamma[a]"
    );
    // A weaker assumption leaves the condition standing.
    assert_eq!(
      interpret(
        "Integrate[x^(a - 1) E^(-x), {x, 0, Infinity}, Assumptions -> Re[a] > -1]"
      )
      .unwrap(),
      "ConditionalExpression[Gamma[a], Re[a] > 0]"
    );
  }

  // Regression: a further factor `E^(c x)` left the beta integral
  // unevaluated. Kummer's integral gives the regularized confluent
  // hypergeometric function.
  #[test]
  fn exponential_factor_gives_kummer_function() {
    assert_eq!(
      interpret(
        "Integrate[E^(-k x) x^(a - 1) (1 - x)^(b - 1), {x, 0, 1}, \
         Assumptions -> Re[a] > 0 && Re[b] > 0]"
      )
      .unwrap(),
      "Gamma[a]*Gamma[b]*Hypergeometric1F1Regularized[a, a + b, -k]"
    );
    assert_eq!(
      interpret("Integrate[E^(-k x) x^(a - 1) (1 - x)^(b - 1), {x, 0, 1}]")
        .unwrap(),
      "ConditionalExpression[Gamma[a]*Gamma[b]*\
       Hypergeometric1F1Regularized[a, a + b, -k], Re[a] > 0 && Re[b] > 0]"
    );
    // It agrees with the numerical integral.
    assert_eq!(
      interpret(
        "Round[10^10 (N[Integrate[E^(-2 x) x^(3/10) (1 - x)^(8/5), \
         {x, 0, 1}]] - NIntegrate[E^(-2 x) x^(3/10) (1 - x)^(8/5), \
         {x, 0, 1}])]"
      )
      .unwrap(),
      "0"
    );
    // Whole exponents still give elementary functions.
    assert_eq!(
      interpret("Integrate[E^(-k x) x^2 (1 - x)^3, {x, 0, 1}]").unwrap(),
      "(2*(-60 + 36*k - 9*k^2 + k^3 + (60 + 24*k + 3*k^2)/E^k))/k^6"
    );
  }
}

mod exponentials_cancelling_in_sines {
  use super::*;

  // Issue 4008: an exponential cancels one of those in the sine.
  #[test]
  fn matches_wolframscript() {
    for (code, expected) in [
      (
        "Integrate[Sin[t] E^(-I t), {t, 0, 2}]",
        "(1/4 - I) - 1/(4*E^(4*I))",
      ),
      (
        "N[Integrate[Sin[t] E^(-I t), {t, 0, 2}]]",
        "0.41341090521590296 - 1.189200623826982*I",
      ),
      (
        "Integrate[Sin[2 t] E^(-2 I t), {t, 0, 1}]",
        "((1 - 4*I) - E^(-4*I))/8",
      ),
      ("Integrate[Sin[t] E^(-I t), {t, 0, Pi}]", "(-1/2*I)*Pi"),
      ("Integrate[Cos[t] E^(-I t), {t, 0, 2 Pi}]", "Pi"),
      (
        "Integrate[Sin[t] E^(-2 I t), {t, 0, 2}]",
        "(-2 + 3/E^(2*I) - E^(-6*I))/6",
      ),
      (
        "Integrate[Cos[3 t] E^(3 I t), {t, 0, x}]",
        "(I - I*E^((6*I)*x) + 6*x)/12",
      ),
      ("Integrate[t E^(-I t), {t, 0, 2}]", "-1 + (1 + 2*I)/E^(2*I)"),
      ("Integrate[Sinh[t] E^(-t), {t, 0, 2}]", "(3 + E^(-4))/4"),
      ("Integrate[Sinh[t] E^(-t), t]", "1/(4*E^(2*t)) + t/2"),
      ("Integrate[Cosh[2 t] E^(2 t), {t, 0, 1}]", "(3 + E^4)/8"),
      ("Integrate[t Sinh[t] E^(-t), {t, 0, 2}]", "7/8 + 5/(8*E^4)"),
    ] {
      clear_state();
      assert_eq!(interpret(code).unwrap(), expected, "{code}");
    }
  }

  // The last digit of the real part follows the platform's machine
  // `Sin[4.]`: wolframscript, like Apple's libm, has `-0.7568024953079283`,
  // one ulp below glibc's correctly rounded `-0.7568024953079282` (see
  // "Machine Cos/Sin last-bit differences" in conformance_gaps.md). On every
  // platform the value agrees with `NIntegrate` (checked below in
  // `primitives_of_exponentials_times_hyperbolic_sines`).
  #[cfg(any(target_os = "macos", target_os = "linux"))]
  #[test]
  fn numeric_value_follows_the_platform_sine() {
    let expected = if cfg!(target_os = "macos") {
      "0.23222149851831492 - 1.5851067002619157*I"
    } else {
      "0.23222149851831494 - 1.5851067002619157*I"
    };
    clear_state();
    assert_eq!(
      interpret("N[Integrate[t Sin[t] E^(-I t), {t, 0, 2}]]").unwrap(),
      expected
    );
  }
}

mod primitives_of_exponentials_times_hyperbolic_sines {
  use super::*;

  #[test]
  fn matches_wolframscript() {
    for (code, expected) in [
      ("Integrate[E^(2 t) Sinh[t], t]", "(E^t*(-3 + E^(2*t)))/6"),
      ("Integrate[E^(2 t) Sinh[3 t], t]", "(5 + E^(6*t))/(10*E^t)"),
      ("Integrate[E^t Cosh[t], t]", "E^(2*t)/4 + t/2"),
      (
        "Integrate[E^t Sinh[t]^2, t]",
        "(-3 - 6*E^(2*t) + E^(4*t))/(12*E^t)",
      ),
      (
        "Integrate[E^(I t) Cos[t]^2, t]",
        "((-1/12*I)*(-3 + 6*E^((2*I)*t) + E^((4*I)*t)))/E^(I*t)",
      ),
      (
        "Integrate[E^(I a t) Cos[a t], t]",
        "((-1/4*I)*E^((2*I)*a*t))/a + t/2",
      ),
      (
        "Integrate[E^((1 + I) x) Sin[x], x]",
        "((5*I)*E^x - (2 + I)*E^((1 + 2*I)*x))/10",
      ),
    ] {
      clear_state();
      assert_eq!(interpret(code).unwrap(), expected, "{code}");
    }
  }
}

mod leaf_count_of_complex_numbers {
  use super::*;

  #[test]
  fn matches_wolframscript() {
    for (code, expected) in [
      (
        "{LeafCount[I/2],LeafCount[I],LeafCount[2 I],LeafCount[1/2+I/3],LeafCount[1.5 I], LeafCount[I x/2]}",
        "{5, 3, 3, 7, 3, 7}",
      ),
      (
        "{LeafCount[1 + I x/2], LeafCount[x/2+I y], LeafCount[E^(-4 I)], LeafCount[(-I/2) x],LeafCount[I x],LeafCount[-I x]}",
        "{9, 11, 5, 7, 5, 5}",
      ),
      (
        "{LeafCount[I/2, Heads -> False], LeafCount[I x/2, Heads -> False], LeafCount[(1/4 - I) - 1/(4*E^(4*I))]}",
        "{3, 4, 15}",
      ),
    ] {
      clear_state();
      assert_eq!(interpret(code).unwrap(), expected, "{code}");
    }
  }
}

mod arithmetic_with_conditional_expressions {
  use super::*;

  // Functions of a conditional value keep the condition outside.
  #[test]
  fn matches_wolframscript() {
    for (code, expected) in [
      (
        "2*ConditionalExpression[x, y > 0]",
        "ConditionalExpression[2*x, y > 0]",
      ),
      (
        "ConditionalExpression[x, y > 0] + 1",
        "ConditionalExpression[1 + x, y > 0]",
      ),
      (
        "ConditionalExpression[x, y > 0] + ConditionalExpression[z, w > 0]",
        "ConditionalExpression[x + z, w > 0 && y > 0]",
      ),
      (
        "ConditionalExpression[x, y > 0] - ConditionalExpression[z, y > 0]",
        "ConditionalExpression[x - z, y > 0]",
      ),
      (
        "ConditionalExpression[x, y > 0]^2",
        "ConditionalExpression[x^2, y > 0]",
      ),
      (
        "2^ConditionalExpression[x, y > 0]",
        "ConditionalExpression[2^x, y > 0]",
      ),
      (
        "-ConditionalExpression[x, y > 0]",
        "ConditionalExpression[-x, y > 0]",
      ),
      (
        "1/ConditionalExpression[x, y > 0]",
        "ConditionalExpression[x^(-1), y > 0]",
      ),
      (
        "Sqrt[ConditionalExpression[x, y > 0]]",
        "ConditionalExpression[Sqrt[x], y > 0]",
      ),
      (
        "Sin[ConditionalExpression[x, y > 0]]",
        "ConditionalExpression[Sin[x], y > 0]",
      ),
      (
        "ConditionalExpression[x, y > 0]*ConditionalExpression[z, y > 0]",
        "ConditionalExpression[x*z, y > 0]",
      ),
      (
        "ConditionalExpression[1, a > 0] ConditionalExpression[1, b > 0]",
        "ConditionalExpression[1, a > 0 && b > 0]",
      ),
      (
        "f[ConditionalExpression[x, y > 0]]",
        "f[ConditionalExpression[x, y > 0]]",
      ),
      (
        "{ConditionalExpression[x, y > 0]}",
        "{ConditionalExpression[x, y > 0]}",
      ),
      (
        "D[ConditionalExpression[x, y > 0], x]",
        "ConditionalExpression[1, y > 0]",
      ),
      (
        "{1, 2} + ConditionalExpression[x, y > 0]",
        "{ConditionalExpression[1 + x, y > 0], ConditionalExpression[2 + x, y > 0]}",
      ),
      (
        "Max[ConditionalExpression[x, y > 0], 3]",
        "ConditionalExpression[Max[3, x], y > 0]",
      ),
      (
        "Gamma[ConditionalExpression[x, y > 0]]",
        "ConditionalExpression[Gamma[x], y > 0]",
      ),
      (
        "Abs[ConditionalExpression[-2, y > 0]]",
        "ConditionalExpression[2, y > 0]",
      ),
      (
        "Expand[ConditionalExpression[(x + 1)^2, y > 0]]",
        "ConditionalExpression[1 + 2*x + x^2, y > 0]",
      ),
      (
        "Together[ConditionalExpression[1/x + 1, y > 0]]",
        "ConditionalExpression[(1 + x)/x, y > 0]",
      ),
      ("ConditionalExpression[x, y > 0] /. y -> 1", "x"),
      ("(ConditionalExpression[x, y > 0] + 1) /. y -> 1", "1 + x"),
      (
        "(ConditionalExpression[x, y > 0] + 1) /. y -> -1",
        "Undefined",
      ),
      (
        "2 + Limit[E^(-a t), t -> Infinity]",
        "ConditionalExpression[2, a > 0]",
      ),
      (
        "Integrate[E^(-a t), {t, 0, Infinity}] + 1/a",
        "ConditionalExpression[2/a, Re[a] > 0]",
      ),
      (
        "Simplify[ConditionalExpression[x, y > 0] + 1]",
        "ConditionalExpression[1 + x, y > 0]",
      ),
      (
        "Integrate[ConditionalExpression[x, y > 0], x]",
        "ConditionalExpression[x^2/2, y > 0]",
      ),
      (
        "Sin[x] + ConditionalExpression[x, y > 0] + Cos[x]",
        "ConditionalExpression[x + Cos[x] + Sin[x], y > 0]",
      ),
      (
        "Head[ConditionalExpression[x, y > 0] + 1]",
        "ConditionalExpression",
      ),
    ] {
      clear_state();
      assert_eq!(interpret(code).unwrap(), expected, "{code}");
    }
  }
}

mod integrals_agree_with_their_numeric_value {
  use super::*;

  // Closed forms Wolfram writes differently.
  #[test]
  fn matches_wolframscript() {
    for (code, expected) in [
      (
        "Chop[N[(D[Integrate[E^(a t) Sinh[b t], t], t] - E^(a t) Sinh[b t]) /. {a -> 13/10, b -> 7/10, t -> 11/10}], 10^-6]",
        "0",
      ),
      (
        "Chop[N[(D[Integrate[E^(I a t) Cos[b t], t], t] - E^(I a t) Cos[b t]) /. {a -> 13/10, b -> 7/10, t -> 11/10}], 10^-6]",
        "0",
      ),
      (
        "Chop[N[(D[Integrate[t E^(2 t) Cosh[t], t], t] - t E^(2 t) Cosh[t]) /. t -> 11/10], 10^-6]",
        "0",
      ),
      (
        "Chop[N[Integrate[t Sin[t] E^(-I t), {t, 0, 2}]] - NIntegrate[t Sin[t] E^(-I t), {t, 0, 2}], 10^-6]",
        "0",
      ),
      (
        "Chop[N[Integrate[Sin[2 t] E^(-I t), {t, 0, 1}]] - NIntegrate[Sin[2 t] E^(-I t), {t, 0, 1}], 10^-6]",
        "0",
      ),
      (
        "Chop[N[Integrate[Sin[t]^2 E^(-2 I t), {t, 0, 2}]] - NIntegrate[Sin[t]^2 E^(-2 I t), {t, 0, 2}], 10^-6]",
        "0",
      ),
      (
        "Chop[N[Integrate[t^2 Cos[t] E^(-I t), {t, 0, 1}]] - NIntegrate[t^2 Cos[t] E^(-I t), {t, 0, 1}], 10^-6]",
        "0",
      ),
      (
        "Chop[N[Integrate[t^(1/3) (1 - t)^(1/2), {t, 0, 1}]] - NIntegrate[t^(1/3) (1 - t)^(1/2), {t, 0, 1}], 10^-6]",
        "0",
      ),
      (
        "Round[N[Integrate[E^(I t^3) Sin[t], {t, 0, 2}]], 10^-8]",
        "32265387/100000000 + (3500883*I)/10000000",
      ),
      (
        "Round[N[Integrate[Sqrt[1 + I t^5], {t, 0, 1}]], 10^-8]",
        "100995849/100000000 + (125283*I)/1562500",
      ),
    ] {
      clear_state();
      assert_eq!(interpret(code).unwrap(), expected, "{code}");
    }
  }
}

mod deltas_and_steps_over_symbolic_ranges {
  use super::*;

  // Issue 4001: whether the range reaches the delta is a HeavisideTheta of
  // its end.
  #[test]
  fn matches_wolframscript() {
    for (code, expected) in [
      (
        "Integrate[DiracDelta[s - 2] Cos[s], {s, 0, t}]",
        "ConditionalExpression[Cos[2]*HeavisideTheta[-2 + t], Element[t, Reals]]",
      ),
      (
        "Integrate[DiracDelta[s - 2], {s, 0, t}]",
        "ConditionalExpression[HeavisideTheta[-2 + t], Element[t, Reals]]",
      ),
      ("Integrate[DiracDelta[s - 2] Cos[s], {s, 0, 5}]", "Cos[2]"),
      (
        "Integrate[DiracDelta[s - 2], {s, t, 5}]",
        "ConditionalExpression[HeavisideTheta[2 - t], Element[t, Reals]]",
      ),
      (
        "Integrate[DiracDelta[s - 2], {s, t, Infinity}]",
        "ConditionalExpression[HeavisideTheta[2 - t], Element[t, Reals]]",
      ),
      (
        "Integrate[DiracDelta[s], {s, 0, t}]",
        "ConditionalExpression[-1 + 2*HeavisideTheta[t], Element[t, Reals]]",
      ),
      (
        "Integrate[DiracDelta[s - 2] Cos[s], {s, 0, t}, Assumptions -> t > 0]",
        "Cos[2]*HeavisideTheta[-2 + t]",
      ),
      (
        "Integrate[DiracDelta[s - 2] Cos[s], {s, 0, t}, Assumptions -> t > 3]",
        "Cos[2]",
      ),
      (
        "Integrate[DiracDelta[s - 2] Cos[s], {s, 0, t}, Assumptions -> 0 < t < 1]",
        "0",
      ),
      (
        "Integrate[DiracDelta[s - 2] Cos[s], {s, 0, t}, Assumptions -> Element[t, Reals]]",
        "Cos[2]*HeavisideTheta[-2 + t]",
      ),
      (
        "Integrate[DiracDelta[2 s - 2] s^2, {s, 0, t}]",
        "ConditionalExpression[HeavisideTheta[-1 + t]/2, Element[t, Reals]]",
      ),
      (
        "Integrate[DiracDelta[3 - s] E^s, {s, 0, t}]",
        "ConditionalExpression[E^3*HeavisideTheta[-3 + t], Element[t, Reals]]",
      ),
      (
        "Integrate[DiracDelta[s + 2] Cos[s], {s, 0, t}]",
        "ConditionalExpression[-(Cos[2]*HeavisideTheta[-2 - t]), Element[t, Reals]]",
      ),
      (
        "Integrate[DiracDelta[s + 2] Cos[s], {s, -5, t}]",
        "ConditionalExpression[Cos[2]*HeavisideTheta[2 + t], Element[t, Reals]]",
      ),
      (
        "Integrate[DiracDelta[s - 2] Cos[s], {s, 3, t}]",
        "ConditionalExpression[-(Cos[2]*HeavisideTheta[2 - t]), Element[t, Reals]]",
      ),
      (
        "Integrate[DiracDelta[s - a], {s, 0, 5}]",
        "ConditionalExpression[HeavisideTheta[5 - a]*HeavisideTheta[a], Element[a, Reals]]",
      ),
      (
        "Integrate[DiracDelta[s - a], {s, 0, Infinity}]",
        "ConditionalExpression[HeavisideTheta[a], Element[a, Reals]]",
      ),
      (
        "Integrate[DiracDelta[s - a] f[s], {s, 0, Infinity}, Assumptions -> a > 0]",
        "f[a]",
      ),
      (
        "Integrate[DiracDelta[s - 2] f[s], {s, 0, t}]",
        "ConditionalExpression[f[2]*HeavisideTheta[-2 + t], Element[t, Reals]]",
      ),
      (
        "Integrate[DiracDelta[s - 2], {s, a, b}]",
        "ConditionalExpression[(-1 + 2*HeavisideTheta[-a + b])*HeavisideTheta[2 - b*HeavisideTheta[a - b] - a*HeavisideTheta[-a + b]]*HeavisideTheta[-2 + a*HeavisideTheta[a - b] + b*HeavisideTheta[-a + b]], Element[a, Reals] && Element[b, Reals]]",
      ),
      (
        "Integrate[DiracDelta[s - 2] g[s], {s, a, b}]",
        "ConditionalExpression[g[2]*(-1 + 2*HeavisideTheta[-a + b])*HeavisideTheta[2 - b*HeavisideTheta[a - b] - a*HeavisideTheta[-a + b]]*HeavisideTheta[-2 + a*HeavisideTheta[a - b] + b*HeavisideTheta[-a + b]], Element[a, Reals] && Element[b, Reals]]",
      ),
      (
        "Integrate[a DiracDelta[s - 2], {s, 0, t}]",
        "ConditionalExpression[a*HeavisideTheta[-2 + t], Element[t, Reals]]",
      ),
      (
        "Integrate[DiracDelta[s - 2] + s, {s, 0, t}]",
        "ConditionalExpression[t^2/2 + HeavisideTheta[-2 + t], Element[t, Reals]]",
      ),
      (
        "Integrate[DiracDelta[x - 1/2] x^2, {x, 0, y}]",
        "ConditionalExpression[HeavisideTheta[-1/2 + y]/4, Element[y, Reals]]",
      ),
      (
        "Integrate[DiracDelta[s - 2] Cos[s], s]",
        "Cos[2]*HeavisideTheta[-2 + s]",
      ),
      (
        "Integrate[DiracDelta[s - t], {s, 0, t}]",
        "ConditionalExpression[-1 + 2*HeavisideTheta[t], Element[t, Reals]]",
      ),
      (
        "Integrate[DiracDelta[s - 2] E^(t - s), {s, 0, t}]",
        "ConditionalExpression[E^(-2 + t)*HeavisideTheta[-2 + t], Element[t, Reals]]",
      ),
      (
        "Integrate[UnitStep[s - 2], {s, 0, t}]",
        "ConditionalExpression[(-2 + t)*UnitStep[-2 + t], Element[t, Reals]]",
      ),
      (
        "Integrate[HeavisideTheta[s - 2], {s, 0, t}]",
        "ConditionalExpression[(-2 + t)*HeavisideTheta[-2 + t], Element[t, Reals]]",
      ),
      (
        "Integrate[E^(-s t) UnitStep[t - a], {t, 0, Infinity}, Assumptions -> s > 0 && a > 0]",
        "1/(E^(a*s)*s)",
      ),
      (
        "Integrate[E^(-s t) HeavisideTheta[t - 3], {t, 0, Infinity}]",
        "ConditionalExpression[1/(E^(3*s)*s), Re[s] > 0]",
      ),
      ("Integrate[E^(-t) UnitStep[t + 2], {t, 0, Infinity}]", "1"),
      (
        "Integrate[E^(-t^2) UnitStep[t], {t, -Infinity, Infinity}]",
        "Sqrt[Pi]/2",
      ),
      ("Integrate[E^(-t) UnitStep[-t - 2], {t, 0, Infinity}]", "0"),
      ("Integrate[UnitStep[s - 2], {s, 0, 5}]", "3"),
      (
        "Integrate[UnitStep[s], {s, -1, t}]",
        "ConditionalExpression[t*UnitStep[t], Element[t, Reals]]",
      ),
      ("Integrate[DiracDelta[s - 2] + s, {s, 0, 5}]", "27/2"),
      (
        "Integrate[DiracDelta[s - 1] + DiracDelta[s - 2], {s, 0, t}]",
        "ConditionalExpression[HeavisideTheta[-2 + t] + HeavisideTheta[-1 + t], Element[t, Reals]]",
      ),
      (
        "Integrate[(DiracDelta[s - 1] - 2 DiracDelta[s - 3]) E^(-s), {s, 0, t}]",
        "ConditionalExpression[(-2*HeavisideTheta[-3 + t])/E^3 + HeavisideTheta[-1 + t]/E, Element[t, Reals]]",
      ),
      (
        "Integrate[DiracDelta[2 s - 6] s^2, s]",
        "(9*HeavisideTheta[-3 + s])/2",
      ),
      (
        "Integrate[DiracDelta[s - a] f[s], s]",
        "Integrate[DiracDelta[-a + s]*f[s], s]",
      ),
      (
        "Integrate[DiracDelta[s - 2] + s, s]",
        "s^2/2 + HeavisideTheta[-2 + s]",
      ),
      (
        "Integrate[DiracDelta[s - 2], {s, t, 1}, Assumptions -> t > 3]",
        "-1",
      ),
      (
        "Integrate[DiracDelta[s - a] s, {s, b, c}, Assumptions -> b < a < c]",
        "a",
      ),
      (
        "Integrate[DiracDelta[s - a] s, {s, b, c}, Assumptions -> a < b < c]",
        "0",
      ),
      (
        "Integrate[DiracDelta[s - a], {s, -Infinity, Infinity}]",
        "ConditionalExpression[1, Element[a, Reals]]",
      ),
      (
        "Integrate[DiracDelta[t - s] f[s], {s, 0, Infinity}]",
        "ConditionalExpression[f[t]*HeavisideTheta[t], Element[t, Reals]]",
      ),
      (
        "Integrate[DiracDelta[s - 2] E^(-s), {s, 0, 2 t}]",
        "ConditionalExpression[HeavisideTheta[-1 + t]/E^2, Element[t, Reals]]",
      ),
      (
        "Integrate[E^(-s t) UnitStep[t - 1], {t, 0, Infinity}, Assumptions -> s > 0]",
        "1/(E^s*s)",
      ),
    ] {
      clear_state();
      assert_eq!(interpret(code).unwrap(), expected, "{code}");
    }
  }
}

mod numeric_integrals_with_peaks_near_an_end {
  use super::*;

  #[test]
  fn matches_wolframscript() {
    for (code, expected) in [
      (
        "Round[NIntegrate[E^(-(x - 3)^2), {x, 0, 1000}], 10^-6]",
        "886217/500000",
      ),
      (
        "Round[NIntegrate[E^(-(x - 3)^2), {x, 0, 200}], 10^-6]",
        "886217/500000",
      ),
      (
        "Round[NIntegrate[E^(-(x - 3)^2), {x, 0, Infinity}], 10^-6]",
        "886217/500000",
      ),
      (
        "Round[NIntegrate[E^(-x^2) Cos[x]^2, {x, 0, 1000}], 10^-6]",
        "303063/500000",
      ),
      (
        "Round[NIntegrate[E^(-(x + 3)^2), {x, -1000, 0}], 10^-6]",
        "886217/500000",
      ),
      (
        "Round[NIntegrate[E^(-(x - 3)^2/2) x^2, {x, 0, 2000}], 10^-6]",
        "25065773/1000000",
      ),
      (
        "Round[NIntegrate[1/(1 + (x - 5)^4), {x, 0, 5000}], 10^-6]",
        "2218777/1000000",
      ),
      (
        "Round[NIntegrate[Sech[x - 2]^2, {x, 0, 1000}], 10^-6]",
        "491007/250000",
      ),
      ("Round[NIntegrate[x E^(-x), {x, 0, 10000}], 10^-6]", "1"),
      ("Round[NIntegrate[Sin[x], {x, 0, 2 Pi}], 10^-6]", "0"),
      ("Round[NIntegrate[Sin[x]^3, {x, 0, 4 Pi}], 10^-6]", "0"),
      (
        "Round[NIntegrate[10^-12 x^2, {x, 0, 1}]*10^12, 10^-6]",
        "333333/1000000",
      ),
      (
        "Round[NIntegrate[Cos[x] 10^-20, {x, 0, 1}]*10^20, 10^-6]",
        "841471/1000000",
      ),
      (
        "Round[NIntegrate[E^(-100 (x - 1/3)^2), {x, 0, 20}], 10^-6]",
        "35449/200000",
      ),
      (
        "Round[NIntegrate[E^(-(x - 3)^2 - (y - 2)^2), {x, 0, 100}, {y, 0, 100}], 10^-4]",
        "15671/5000",
      ),
      ("NIntegrate[0, {x, 0, 1000}]", "0."),
      ("Round[NIntegrate[x^3 - x, {x, -1, 1}], 10^-6]", "0"),
      (
        "Round[NIntegrate[E^(-x), {x, 20, 1000}]*10^9, 10^-6]",
        "1030577/500000",
      ),
    ] {
      clear_state();
      assert_eq!(interpret(code).unwrap(), expected, "{code}");
    }
  }
}

mod numeric_integrals_with_a_working_precision {
  use super::*;

  #[test]
  fn matches_wolframscript() {
    for (code, expected) in [
      (
        "Precision[NIntegrate[Boole[x^2 + y^2 < 1], {x, 0, 1}, {y, 0, 1}, WorkingPrecision -> 20]]",
        "20.",
      ),
      (
        "Round[NIntegrate[Boole[x^2 + y^2 < 1], {x, 0, 1}, {y, 0, 1}, WorkingPrecision -> 20], 10^-9]",
        "785398163/1000000000",
      ),
      (
        "Precision[NIntegrate[x y, {x, 0, 1}, {y, 0, 1}, WorkingPrecision -> 20]]",
        "20.",
      ),
      (
        "NIntegrate[x y, {x, 0, 1}, {y, 0, 1}, WorkingPrecision -> 20] == 1/4",
        "True",
      ),
      (
        "Precision[NIntegrate[E^(-x^2), {x, 0, 1}, WorkingPrecision -> 20]]",
        "20.",
      ),
      (
        "Round[NIntegrate[E^(-x^2), {x, 0, 1}, WorkingPrecision -> 20], 10^-12]",
        "186706033203/250000000000",
      ),
      (
        "Round[NIntegrate[Sin[x], {x, 0, 1}, WorkingPrecision -> 20], 10^-15]",
        "22984884706593/50000000000000",
      ),
      (
        "Round[NIntegrate[Sin[x], {x, 0, 1}, WorkingPrecision -> 40], 10^-25]",
        "2298488470659301412995317/5000000000000000000000000",
      ),
      (
        "Precision[NIntegrate[Sin[x], {x, 0, 1}, WorkingPrecision -> 40]]",
        "40.",
      ),
      (
        "Round[NIntegrate[1/(1 + x^2), {x, 0, Infinity}, WorkingPrecision -> 25], 10^-15]",
        "1570796326794897/1000000000000000",
      ),
      (
        "Round[NIntegrate[E^(-x^2), {x, -Infinity, Infinity}, WorkingPrecision -> 30], 10^-18]",
        "1772453850905516027/1000000000000000000",
      ),
      (
        "Round[NIntegrate[Log[x], {x, 0, 1}, WorkingPrecision -> 25], 10^-15]",
        "-1",
      ),
      (
        "Round[NIntegrate[Sqrt[x], {x, 0, 2}, WorkingPrecision -> 25], 10^-15]",
        "1885618083164127/1000000000000000",
      ),
      (
        "Round[NIntegrate[Abs[x - 1/3], {x, 0, 1}, WorkingPrecision -> 25], 10^-15]",
        "138888888888889/500000000000000",
      ),
      (
        "Round[NIntegrate[E^(x y), {x, 0, 1}, {y, 0, x}, WorkingPrecision -> 20], 10^-12]",
        "658951075727/1000000000000",
      ),
      (
        "Round[NIntegrate[x + y + z, {x, 0, 1}, {y, 0, 1}, {z, 0, 1}, WorkingPrecision -> 20], 10^-12]",
        "3/2",
      ),
      (
        "Round[NIntegrate[E^(-x - y), {x, 0, Infinity}, {y, 0, Infinity}, WorkingPrecision -> 20], 10^-12]",
        "1",
      ),
      ("Precision[NIntegrate[x, {x, 0, 1}]]", "MachinePrecision"),
      (
        "Round[NIntegrate[BesselJ[0, x], {x, 0, 5}, WorkingPrecision -> 20], 10^-12]",
        "143062383557/200000000000",
      ),
      (
        "Round[NIntegrate[Sin[x] + I x, {x, 0, 1}, WorkingPrecision -> 20], 10^-12]",
        "114924423533/250000000000 + I/2",
      ),
      (
        "Round[NIntegrate[1/Sqrt[x], {x, 0, 1}, WorkingPrecision -> 20], 10^-9]",
        "2",
      ),
      (
        "Round[NIntegrate[Boole[x > 1/3] x, {x, 0, 1}, WorkingPrecision -> 20], 10^-12]",
        "111111111111/250000000000",
      ),
    ] {
      clear_state();
      assert_eq!(interpret(code).unwrap(), expected, "{code}");
    }
  }
}

mod numeric_integrals_of_conditions {
  use super::*;

  #[test]
  fn matches_wolframscript() {
    for (code, expected) in [
      (
        "Round[NIntegrate[If[z < x + y, 1, 0], {x, 0, 1}, {y, 0, 1}, {z, 0, 1}], 10^-6]",
        "833333/1000000",
      ),
      (
        "Round[NIntegrate[Boole[z < x + y], {x, 0, 1}, {y, 0, 1}, {z, 0, 1}], 10^-6]",
        "833333/1000000",
      ),
      (
        "Round[NIntegrate[If[x^2 + y^2 <= 1, 1, 0], {x, -2, 2}, {y, -2, 2}], 10^-5]",
        "314159/100000",
      ),
      (
        "Round[NIntegrate[Boole[x^2 + y^2 <= 1], {x, -2, 2}, {y, -2, 2}], 10^-5]",
        "314159/100000",
      ),
      (
        "Round[NIntegrate[If[x^2 + y^2 <= 1, 1, 0], {x, -2, 2}, {y, -2, 2}, AccuracyGoal -> 3], 10^-2]",
        "157/50",
      ),
      ("NIntegrate[If[x <= 1, 1, 0], {x, -2, 2}] == 3", "True"),
      (
        "Round[NIntegrate[If[x^2 + y^2 <= 1, x^2, 0], {x, -2, 2}, {y, -2, 2}], 10^-5]",
        "3927/5000",
      ),
      (
        "Round[NIntegrate[If[x < y, x, y], {x, 0, 1}, {y, 0, 1}], 10^-5]",
        "33333/100000",
      ),
      (
        "Round[NIntegrate[If[x < y, x, y] + x, {x, 0, 1}, {y, 0, 1}], 10^-5]",
        "83333/100000",
      ),
      (
        "Round[NIntegrate[3 If[x + y < 1, E^x, 1], {x, 0, 1}, {y, 0, 1}], 10^-5]",
        "73097/20000",
      ),
      (
        "Round[NIntegrate[Piecewise[{{x, x < y}, {1, x > 2 y}}], {x, 0, 1}, {y, 0, 1}], 10^-5]",
        "41667/100000",
      ),
      (
        "Round[NIntegrate[Piecewise[{{x, x < y}, {1, x > 2 y}}, 2], {x, 0, 1}, {y, 0, 1}], 10^-5]",
        "91667/100000",
      ),
      (
        "Round[NIntegrate[UnitStep[x - y], {x, 0, 1}, {y, 0, 1}], 10^-5]",
        "1/2",
      ),
      (
        "Round[NIntegrate[If[x^2 + y^2 + z^2 <= 1, 1, 0], {x, -1, 1}, {y, -1, 1}, {z, -1, 1}], 10^-4]",
        "2618/625",
      ),
      (
        "Round[NIntegrate[If[x < 1/2 && y < 1/2, 1, If[x > 3/4, 2, 0]], {x, 0, 1}, {y, 0, 1}], 10^-5]",
        "3/4",
      ),
      (
        r#"Abs[NIntegrate[If[z < x + y, 1, 0], {x, 0, 1}, {y, 0, 1}, {z, 0, 1}, Method -> "MonteCarlo"] - 5/6] < 0.05"#,
        "True",
      ),
      (
        r#"Abs[NIntegrate[x^2, {x, 0, 1}, Method -> "MonteCarlo"] - 1/3] < 0.05"#,
        "True",
      ),
      (
        r#"Abs[NIntegrate[x y, {x, 0, 1}, {y, 0, x}, Method -> "AdaptiveMonteCarlo"] - 1/8] < 0.02"#,
        "True",
      ),
      (
        r#"Abs[NIntegrate[If[x^2 + y^2 < 1, 1, 0], {x, -2, 2}, {y, -2, 2}, Method -> "MonteCarlo"] - Pi] < 0.2"#,
        "True",
      ),
      (
        r#"NIntegrate[If[z < x + y, 1, 0], {x, 0, 1}, {y, 0, 1}, {z, 0, 1}, Method -> "MonteCarlo"] == 5/6"#,
        "False",
      ),
    ] {
      clear_state();
      assert_eq!(interpret(code).unwrap(), expected, "{code}");
    }
  }
}

mod comparisons_beyond_machine_precision {
  use super::*;

  #[test]
  fn matches_wolframscript() {
    for (code, expected) in [
      (
        "{N[1-10^-20,37] < 1, N[1-10^-20,37] == 1, N[1-10^-20,37] < N[1,37], N[1-10^-20,37] < 1., N[2-10^-20,37] < 2}",
        "{True, False, True, False, True}",
      ),
      (
        "{N[Pi,30]<Pi, N[Pi,30]==Pi, N[Pi,30]!=Pi, N[Pi,30]<=Pi, N[1-10^-20,37]>=1, N[1-10^-20,37]!=1}",
        "{False, True, False, True, False, True}",
      ),
      (
        "{N[1-10^-35,37] < 1, N[1-10^-36,37] < 1, N[1-5 10^-37,37] <1, Max[N[1-10^-20,37],1]}",
        "{False, False, False, 1}",
      ),
      (
        "{N[1-10^-20,37] == N[1,37],N[1-10^-20,37] == N[1,10], N[1-10^-20,37] < N[1,10]}",
        "{False, True, False}",
      ),
      (
        "{N[1-10^-34,37] < 1,N[1-9 10^-35,37] < 1,N[1-5 10^-36,37] < 1, N[1-10^-35,37] == 1}",
        "{True, True, False, True}",
      ),
      (
        "{N[1-10^-18,20]==1,N[1-10^-19,20]==1,N[1-10^-18,20]<1,N[1-10^-19,20]<1}",
        "{True, True, False, False}",
      ),
      (
        "Table[N[1+10^-k,30]>1,{k,24,31}]",
        "{True, True, True, True, False, False, False, False}",
      ),
      (
        "Table[N[7+10^-k,30]==7,{k,24,31}]",
        "{False, False, False, False, True, True, True, True}",
      ),
      (
        "Table[N[1+10^-k,20]>N[1,30],{k,14,21}]",
        "{True, True, True, True, False, False, False, False}",
      ),
      (
        "Table[N[1,30]==N[1+d 10^-30,30],{d,{60,70,100,125,130,140,180,200}}]",
        "{True, True, True, True, False, False, False, False}",
      ),
      (
        "Table[N[1/3,20]<1/3+d 10^-20,{d,{10,20,30,40,50,60,100,130}}]",
        "{False, False, False, False, True, True, True, True}",
      ),
      (
        "Table[N[10^-3+d 10^-33,30]==10^-3,{d,100,150,10}]",
        "{True, True, True, False, False, False}",
      ),
      (
        "Table[N[-7-7 d 10^-30,30]<=-7,{d,100,150,10}]",
        "{True, True, True, True, True, True}",
      ),
      (
        "Table[N[-7-7 d 10^-30,30]<-7,{d,100,150,10}]",
        "{False, False, False, True, True, True}",
      ),
      (
        "{3.14`2==5`2, 3`2==4`2,1`2==2`2,1`2==100,3.1416==3.14`2}",
        "{False, False, False, False, True}",
      ),
      (
        "{N[E,100]==N[E,150], N[Sqrt[2],40]==Sqrt[2], N[Sqrt[2],40]<=Sqrt[2], Boole[N[1-10^-30,37] < 1]}",
        "{True, True, True, 1}",
      ),
      (
        "{N[Pi,30]==N[Pi], N[Pi,30]<N[Pi], N[Pi,30]>3, N[10^400+1,30]>10^400, N[10^-400,30]>0}",
        "{True, False, True, False, True}",
      ),
      (
        "{Sort[{N[1,30], N[1-10^-20,30]}, Less], N[1-10^-20,30] < 1 < N[1+10^-20,30], N[1-10^-20,30] == 1 == N[1+10^-20,30]}",
        "{{0.99999999999999999999`30., 1.`30.}, True, False}",
      ),
    ] {
      clear_state();
      assert_eq!(interpret(code).unwrap(), expected, "{code}");
    }
  }
}

mod odes_with_inert_integrals {
  use super::*;

  #[test]
  fn matches_wolframscript() {
    for (code, expected) in [
      (
        "DSolve[y''[x] == E^Cos[x], y[x], x]",
        "{{y[x] -> C[1] + x*C[2] + Inactive[Integrate][Inactive[Integrate][E^Cos[K[1]], {K[1], 1, K[2]}], {K[2], 1, x}]}}",
      ),
      (
        "DSolve[y'[t] == E^Cos[t], y[t], t]",
        "{{y[t] -> C[1] + Inactive[Integrate][E^Cos[K[1]], {K[1], 1, t}]}}",
      ),
      (
        "DSolve[y'[x] + p[x] y[x] == 0, y[x], x]",
        "{{y[x] -> E^Inactive[Integrate][-p[K[1]], {K[1], 1, x}]*C[1]}}",
      ),
      (
        "DSolve[y'[x] + p[x] y[x] == q[x], y[x], x]",
        "{{y[x] -> E^Inactive[Integrate][-p[K[1]], {K[1], 1, x}]*C[1] + E^Inactive[Integrate][-p[K[1]], {K[1], 1, x}]*Inactive[Integrate][q[K[2]]/E^Inactive[Integrate][-p[K[1]], {K[1], 1, K[2]}], {K[2], 1, x}]}}",
      ),
      (
        "DSolve[y'[x] + y[x] == E^Cos[x], y[x], x]",
        "{{y[x] -> C[1]/E^x + Inactive[Integrate][E^(Cos[K[1]] + K[1]), {K[1], 1, x}]/E^x}}",
      ),
      (
        "DSolve[y'[x] == E^Cos[x], y[x], x]",
        "{{y[x] -> C[1] + Inactive[Integrate][E^Cos[K[1]], {K[1], 1, x}]}}",
      ),
      (
        "DSolve[y'[x] == f[x], y[x], x]",
        "{{y[x] -> C[1] + Inactive[Integrate][f[K[1]], {K[1], 1, x}]}}",
      ),
      (
        "DSolve[y'[x] == x + E^Cos[x], y[x], x]",
        "{{y[x] -> C[1] + Inactive[Integrate][E^Cos[K[1]] + K[1], {K[1], 1, x}]}}",
      ),
      (
        "DSolve[{y'[x] + p[x] y[x] == 0, y[0] == 1}, y[x], x]",
        "{{y[x] -> E^Inactive[Integrate][-p[K[1]], {K[1], 0, x}]}}",
      ),
      (
        "DSolve[{y'[x] + y[x] == E^Cos[x], y[0] == 1}, y[x], x]",
        "{{y[x] -> (1 + Inactive[Integrate][E^(Cos[K[1]] + K[1]), {K[1], 0, x}])/E^x}}",
      ),
      (
        "DSolve[{y'[x] == Cos[x], y[0] == 2}, y[x], x]",
        "{{y[x] -> 2 + Sin[x]}}",
      ),
      (
        "DSolve[{y'[x] == E^Cos[x], y[0] == 2}, y[x], x]",
        "{{y[x] -> 2 + Inactive[Integrate][E^Cos[K[1]], {K[1], 0, x}]}}",
      ),
      (
        "DSolve[{y'[x] == E^Cos[x], y[1] == 2}, y, x]",
        "{{y -> Function[{x}, 2 + Inactive[Integrate][E^Cos[K[1]], {K[1], 1, x}]]}}",
      ),
      (
        "DSolve[{y'[x] == Sin[x]^Cos[x], y[0] == 2}, y[x], x]",
        "{{y[x] -> 2 + Inactive[Integrate][Sin[K[1]]^Cos[K[1]], {K[1], 0, x}]}}",
      ),
      (
        "DSolve[{y'[x] == f[x], y[0] == 2}, y[x], x]",
        "{{y[x] -> 2 + Inactive[Integrate][f[K[1]], {K[1], 0, x}]}}",
      ),
      (
        "DSolve[{y'[x] == f[x], y[a] == b}, y[x], x]",
        "{{y[x] -> b - Inactive[Integrate][f[K[1]], {K[1], 1, a}] + Inactive[Integrate][f[K[1]], {K[1], 1, x}]}}",
      ),
      (
        "DSolve[{y'[x] == y[x] f[x], y[0] == 1}, y[x], x]",
        "{{y[x] -> E^Inactive[Integrate][f[K[1]], {K[1], 0, x}]}}",
      ),
      (
        "D[Inactive[Integrate][E^Cos[K[1]], {K[1], 0, x}], x]",
        "E^Cos[x]",
      ),
      (
        "D[Inactive[Integrate][E^Cos[K[1]], {K[1], x, x^2}], x]",
        "-E^Cos[x] + 2*E^Cos[x^2]*x",
      ),
      (
        "D[Inactive[Integrate][f[K[1], x], {K[1], 0, x}], x]",
        "f[x, x] + Inactive[Integrate][Derivative[0, 1][f][K[1], x], {K[1], 0, x}]",
      ),
      ("D[Inactive[Integrate][f[K[1]], {K[1], 0, 1}], x]", "0"),
      (
        "D[E^-x Inactive[Integrate][f[K[1]], {K[1], 1, x}], x]",
        "f[x]/E^x - Inactive[Integrate][f[K[1]], {K[1], 1, x}]/E^x",
      ),
      ("D[Inactive[Integrate][f[K[1]], {K[1], a, b}], a]", "-f[a]"),
    ] {
      clear_state();
      assert_eq!(interpret(code).unwrap(), expected, "{code}");
    }
  }
}

mod nonlinear_first_order_odes {
  use super::*;

  #[test]
  fn matches_wolframscript() {
    for (code, expected) in [
      (
        "DSolve[x y'[x] == y[x]^2, y[x], x]",
        "{{y[x] -> (-C[1] - Log[x])^(-1)}}",
      ),
      (
        "DSolve[y'[t] == y[t] (1 - y[t]), y, t]",
        "{{y -> Function[{t}, E^t/(E^t + E^C[1])]}}",
      ),
      (
        "DSolve[y'[x] + y[x] == x y[x]^3, y[x], x]",
        "{{y[x] -> -(Sqrt[2]/Sqrt[1 + 2*x + 2*E^(2*x)*C[1]])}, {y[x] -> Sqrt[2]/Sqrt[1 + 2*x + 2*E^(2*x)*C[1]]}}",
      ),
      (
        "DSolve[y'[x] + y[x] == y[x]^2, y[x], x]",
        "{{y[x] -> (1 + E^(x + C[1]))^(-1)}}",
      ),
      (
        "DSolve[y'[x] + y[x]/x == y[x]^3, y[x], x]",
        "{{y[x] -> -(1/Sqrt[2*x + x^2*C[1]])}, {y[x] -> 1/Sqrt[2*x + x^2*C[1]]}}",
      ),
      (
        "DSolve[y'[x] == (1 + y[x]^2) Cos[x], y[x], x]",
        "{{y[x] -> Tan[C[1] + Sin[x]]}}",
      ),
      (
        "DSolve[y'[x] == (y[x] - 1)^2, y[x], x]",
        "{{y[x] -> (-1 + x + C[1])/(x + C[1])}}",
      ),
      (
        "DSolve[y'[x] == -1 - y[x]^2, y[x], x]",
        "{{y[x] -> -Tan[x - C[1]]}}",
      ),
      (
        "DSolve[y'[x] == -x/y[x], y[x], x]",
        "{{y[x] -> -Sqrt[-x^2 + 2*C[1]]}, {y[x] -> Sqrt[-x^2 + 2*C[1]]}}",
      ),
      (
        "DSolve[y'[x] == -y[x]^2, y[x], x]",
        "{{y[x] -> (x - C[1])^(-1)}}",
      ),
      (
        "DSolve[y'[x] == 1 + y[x]^2, y[x], x]",
        "{{y[x] -> Tan[x + C[1]]}}",
      ),
      (
        "DSolve[y'[x] == 1/y[x], y[x], x]",
        "{{y[x] -> -(Sqrt[2]*Sqrt[x + C[1]])}, {y[x] -> Sqrt[2]*Sqrt[x + C[1]]}}",
      ),
      (
        "DSolve[y'[x] == 2 + 3 y[x]^2, y[x], x]",
        "{{y[x] -> Sqrt[2/3]*Tan[Sqrt[6]*x + Sqrt[6]*C[1]]}}",
      ),
      (
        "DSolve[y'[x] == 2 y[x] (3 - y[x]), y[x], x]",
        "{{y[x] -> (3*E^(6*x))/(E^(6*x) + E^(3*C[1]))}}",
      ),
      (
        "DSolve[y'[x] == 2 y[x]^2 - 8, y[x], x]",
        "{{y[x] -> (-2*(-1 + E^(8*x + 4*C[1])))/(1 + E^(8*x + 4*C[1]))}}",
      ),
      (
        "DSolve[y'[x] == 4 + y[x]^2, y[x], x]",
        "{{y[x] -> 2*Tan[2*(x + C[1])]}}",
      ),
      (
        "DSolve[y'[x] == 4 - y[x]^2, y[x], x]",
        "{{y[x] -> (2*(E^(4*x) - E^(4*C[1])))/(E^(4*x) + E^(4*C[1]))}}",
      ),
      (
        "DSolve[y'[x] == Cos[x] y[x]^2, y[x], x]",
        "{{y[x] -> (-C[1] - Sin[x])^(-1)}}",
      ),
      (
        "DSolve[y'[x] == Cos[y[x]], y[x], x]",
        "{{y[x] -> 2*ArcTan[Tanh[(x + C[1])/2]]}}",
      ),
      (
        "DSolve[y'[x] == E^(-y[x]), y[x], x]",
        "{{y[x] -> Log[x + C[1]]}}",
      ),
      (
        "DSolve[y'[x] == E^y[x], y[x], x]",
        "{{y[x] -> -Log[-x - C[1]]}}",
      ),
      (
        "DSolve[y'[x] == Sec[y[x]], y[x], x]",
        "{{y[x] -> ArcSin[x + C[1]]}}",
      ),
      (
        "DSolve[y'[x] == Sqrt[y[x]], y[x], x]",
        "{{y[x] -> (x^2 + 2*x*C[1] + C[1]^2)/4}}",
      ),
      (
        "DSolve[y'[x] == a y[x] - b y[x]^2, y[x], x]",
        "{{y[x] -> (a*E^(a*x + a*C[1]))/(1 + b*E^(a*x + a*C[1]))}}",
      ),
      (
        "DSolve[y'[x] == a y[x]^2, y[x], x]",
        "{{y[x] -> (-(a*x) - C[1])^(-1)}}",
      ),
      (
        "DSolve[y'[x] == r y[x] (1 - y[x]/k), y[x], x]",
        "{{y[x] -> (E^(r*x + k*C[1])*k)/(-1 + E^(r*x + k*C[1]))}}",
      ),
      (
        "DSolve[y'[x] == x (y[x]^2 - 1), y[x], x]",
        "{{y[x] -> (1 - E^(x^2 + 2*C[1]))/(1 + E^(x^2 + 2*C[1]))}}",
      ),
      (
        "DSolve[y'[x] == x E^y[x], y[x], x]",
        "{{y[x] -> -Log[-1/2*x^2 - C[1]]}}",
      ),
      (
        "DSolve[y'[x] == x y[x] (1 - y[x]), y[x], x]",
        "{{y[x] -> E^(x^2/2)/(E^(x^2/2) + E^C[1])}}",
      ),
      (
        "DSolve[y'[x] == x y[x]^2, y[x], x]",
        "{{y[x] -> -2/(x^2 + 2*C[1])}}",
      ),
      (
        "DSolve[y'[x] == x/y[x], y[x], x]",
        "{{y[x] -> -Sqrt[x^2 + 2*C[1]]}, {y[x] -> Sqrt[x^2 + 2*C[1]]}}",
      ),
      (
        "DSolve[y'[x] == y[x] (1 - y[x]), y[x], x]",
        "{{y[x] -> E^x/(E^x + E^C[1])}}",
      ),
      (
        "DSolve[y'[x] == y[x] (Cos[x] - y[x]), y[x], x]",
        "{{y[x] -> E^Sin[x]/(C[1] - Inactive[Integrate][-E^Sin[K[1]], {K[1], 1, x}])}}",
      ),
      (
        "DSolve[y'[x] == y[x] + x y[x]^2, y[x], x]",
        "{{y[x] -> -(E^x/(-E^x + E^x*x - C[1]))}}",
      ),
      (
        "DSolve[y'[x] == y[x] - y[x]^3, y[x], x]",
        "{{y[x] -> -(E^x/Sqrt[E^(2*x) + E^(2*C[1])])}, {y[x] -> E^x/Sqrt[E^(2*x) + E^(2*C[1])]}}",
      ),
      (
        "DSolve[y'[x] == y[x]/x - y[x]^2, y[x], x]",
        "{{y[x] -> (2*x)/(x^2 + 2*C[1])}}",
      ),
      (
        "DSolve[y'[x] == y[x]^(1/3), y[x], x]",
        "{{y[x] -> (2*Sqrt[2/3]*(x + C[1])^(3/2))/3}}",
      ),
      (
        "DSolve[y'[x] == y[x]^2 + 2 y[x] + 2, y[x], x]",
        "{{y[x] -> -1 + Tan[x + C[1]]}}",
      ),
      (
        "DSolve[y'[x] == y[x]^2 + y[x] + 1, y[x], x]",
        "{{y[x] -> (-1 + Sqrt[3]*Tan[(Sqrt[3]*x + Sqrt[3]*C[1])/2])/2}}",
      ),
      (
        "DSolve[y'[x] == y[x]^2 - 1, y[x], x]",
        "{{y[x] -> (1 - E^(2*x + 2*C[1]))/(1 + E^(2*x + 2*C[1]))}}",
      ),
      (
        "DSolve[y'[x] == y[x]^2 - 2, y[x], x]",
        "{{y[x] -> -(Sqrt[2]*Tanh[Sqrt[2]*x + Sqrt[2]*C[1]])}}",
      ),
      (
        "DSolve[y'[x] == y[x]^2 - 3 y[x] + 2, y[x], x]",
        "{{y[x] -> (-2 + E^(x + C[1]))/(-1 + E^(x + C[1]))}}",
      ),
      (
        "DSolve[y'[x] == y[x]^2, y[x], x]",
        "{{y[x] -> (-x - C[1])^(-1)}}",
      ),
      (
        "DSolve[y'[x] == y[x]^3, y[x], x]",
        "{{y[x] -> -(1/(Sqrt[2]*Sqrt[-x - C[1]]))}, {y[x] -> 1/(Sqrt[2]*Sqrt[-x - C[1]])}}",
      ),
      (
        "DSolve[{y'[x] == -y[x]^2, y[1] == 2}, y[x], x]",
        "{{y[x] -> 2/(-1 + 2*x)}}",
      ),
      (
        "DSolve[{y'[x] == 1 + y[x]^2, y[0] == 0}, y[x], x]",
        "{{y[x] -> Tan[x]}}",
      ),
      (
        "DSolve[{y'[x] == r y[x] (1 - y[x]/k), y[0] == y0}, y[x], x]",
        "{{y[x] -> (E^(r*x)*k*y0)/(k - y0 + E^(r*x)*y0)}}",
      ),
      (
        "DSolve[{y'[x] == x/y[x], y[0] == 1}, y[x], x]",
        "{{y[x] -> Sqrt[1 + x^2]}}",
      ),
      (
        "DSolve[{y'[x] == y[x] (1 - y[x]), y[0] == 1/2}, y[x], x]",
        "{{y[x] -> E^x/(1 + E^x)}}",
      ),
      (
        "DSolve[{y'[x] == y[x] (2 - y[x]), y[0] == 1}, y[x], x]",
        "{{y[x] -> (2*E^(2*x))/(1 + E^(2*x))}}",
      ),
      (
        "DSolve[{y'[x] == y[x] - y[x]^3, y[0] == 1/2}, y[x], x]",
        "{{y[x] -> E^x/Sqrt[3 + E^(2*x)]}}",
      ),
      (
        "DSolve[{y'[x] == y[x]^2 - 1, y[0] == 0}, y[x], x]",
        "{{y[x] -> (1 - E^(2*x))/(1 + E^(2*x))}}",
      ),
      (
        "DSolve[{y'[x] == y[x]^2, y[0] == 1}, y[x], x]",
        "{{y[x] -> (1 - x)^(-1)}}",
      ),
      (
        "DSolve[y'[x] == 2 - y[x]^2, y[x], x]",
        "{{y[x] -> Sqrt[2]*Tanh[Sqrt[2]*x - Sqrt[2]*C[1]]}}",
      ),
      (
        "DSolve[y'[x] == 3 - 3 y[x]^2, y[x], x]",
        "{{y[x] -> (E^(6*x) - E^(2*C[1]))/(E^(6*x) + E^(2*C[1]))}}",
      ),
      (
        "DSolve[y'[x] == y[x] + y[x]^2, y[x], x]",
        "{{y[x] -> -(E^(x + C[1])/(-1 + E^(x + C[1])))}}",
      ),
      (
        "DSolveValue[y'[x] == y[x] (1 - y[x]), y[x], x]",
        "E^x/(E^x + E^C[1])",
      ),
      (
        "DSolve[{y'[x] == y[x] (1 - y[x]), y[0] == 2}, y[x], x]",
        "{{y[x] -> (2*E^x)/(-1 + 2*E^x)}}",
      ),
      (
        "DSolve[{y'[x] == y[x]^2, y[0] == 0}, y[x], x]",
        "{{y[x] -> 0}}",
      ),
      (
        "DSolve[{y'[x] == y[x] (1 - y[x]), y[0] == 0}, y[x], x]",
        "{{y[x] -> 0}}",
      ),
      (
        "DSolve[{y'[x] == y[x] (1 - y[x]), y[0] == 1}, y[x], x]",
        "{{y[x] -> 1}}",
      ),
      (
        "DSolve[{y'[x] == y[x]^2 - 2, y[0] == 0}, y[x], x]",
        "{{y[x] -> -(Sqrt[2]*Tanh[Sqrt[2]*x])}}",
      ),
      (
        "DSolve[{y'[x] == E^y[x], y[0] == 0}, y[x], x]",
        "{{y[x] -> -Log[1 - x]}}",
      ),
      (
        "DSolve[y'[x] == 3 y[x] - 6 y[x]^2, y[x], x]",
        "{{y[x] -> E^(3*x)/(2*E^(3*x) + E^C[1])}}",
      ),
      (
        "DSolve[y'[x] == -x y[x]^2, y[x], x]",
        "{{y[x] -> 2/(x^2 - 2*C[1])}}",
      ),
      (
        "DSolve[{y'[x] == -2 x y[x]^2, y[0] == 1}, y[x], x]",
        "{{y[x] -> (1 + x^2)^(-1)}}",
      ),
    ] {
      clear_state();
      assert_eq!(interpret(code).unwrap(), expected, "{code}");
    }
  }
}

mod odes_solved_by_special_functions {
  use super::*;

  #[test]
  fn matches_wolframscript() {
    for (code, expected) in [
      (
        "DSolve[(1 - x^2) y''[x] - 2 x y'[x] + 2 y[x] == 0, y[x], x]",
        "{{y[x] -> x*C[1] + C[2]*(-1 + x*(-1/2*Log[1 - x] + Log[1 + x]/2))}}",
      ),
      (
        "DSolve[(1 - x^2) y''[x] - 2 x y'[x] + 6 y[x] == 0, y[x], x]",
        "{{y[x] -> ((-1 + 3*x^2)*C[1])/2 + C[2]*((-3*x)/2 + ((-1 + 3*x^2)*(-1/2*Log[1 - x] + Log[1 + x]/2))/2)}}",
      ),
      (
        "DSolve[(1 - x^2) y''[x] - 2 x y'[x] + n (n + 1) y[x] == 0, y[x], x]",
        "{{y[x] -> C[1]*LegendreP[n, x] + C[2]*LegendreQ[n, x]}}",
      ),
      (
        "DSolve[x y''[x] + 3 y'[x] + x y[x] == 0, y[x], x]",
        "{{y[x] -> (BesselJ[1, x]*C[1])/x + (BesselY[1, x]*C[2])/x}}",
      ),
      (
        "DSolve[x y''[x] + y'[x] + x y[x] == 0, y[x], x]",
        "{{y[x] -> BesselJ[0, x]*C[1] + BesselY[0, x]*C[2]}}",
      ),
      (
        "DSolve[x y''[x] - y'[x] + x y[x] == 0, y[x], x]",
        "{{y[x] -> x*BesselJ[1, x]*C[1] + x*BesselY[1, x]*C[2]}}",
      ),
      (
        "DSolve[x^2 y''[x] + 2 x y'[x] + (x^2 - 2) y[x] == 0, y[x], x]",
        "{{y[x] -> C[1]*SphericalBesselJ[1, x] + C[2]*SphericalBesselY[1, x]}}",
      ),
      (
        "DSolve[x^2 y''[x] + 2 x y'[x] + (x^2 - n (n + 1)) y[x] == 0, y[x], x]",
        "{{y[x] -> C[1]*SphericalBesselJ[n, x] + C[2]*SphericalBesselY[n, x]}}",
      ),
      (
        "DSolve[x^2 y''[x] + 3 x y'[x] + (x^2 + 1) y[x] == 0, y[x], x]",
        "{{y[x] -> (BesselJ[0, x]*C[1])/x + (BesselY[0, x]*C[2])/x}}",
      ),
      (
        "DSolve[x^2 y''[x] + x y'[x] + (4 x^2 - 1) y[x] == 0, y[x], x]",
        "{{y[x] -> BesselJ[1, 2*x]*C[1] + BesselY[1, 2*x]*C[2]}}",
      ),
      (
        "DSolve[x^2 y''[x] + x y'[x] + (k^2 x^2 - 1) y[x] == 0, y[x], x]",
        "{{y[x] -> BesselJ[1, k*x]*C[1] + BesselY[1, k*x]*C[2]}}",
      ),
      (
        "DSolve[x^2 y''[x] + x y'[x] + (x^2 - 1/9) y[x] == 0, y[x], x]",
        "{{y[x] -> BesselJ[1/3, x]*C[1] + BesselY[1/3, x]*C[2]}}",
      ),
      (
        "DSolve[x^2 y''[x] + x y'[x] + (x^2 - 4) y[x] == 0, y[x], x]",
        "{{y[x] -> BesselJ[2, x]*C[1] + BesselY[2, x]*C[2]}}",
      ),
      (
        "DSolve[x^2 y''[x] + x y'[x] + (x^2 - 9/4) y[x] == 0, y[x], x]",
        "{{y[x] -> (Sqrt[2/Pi]*C[2]*(-(Cos[x]/x) - Sin[x]))/Sqrt[x] + (Sqrt[2/Pi]*C[1]*(-Cos[x] + Sin[x]/x))/Sqrt[x]}}",
      ),
      (
        "DSolve[x^2 y''[x] + x y'[x] + (x^2 - n^2) y[x] == 0, y[x], x]",
        "{{y[x] -> BesselJ[n, x]*C[1] + BesselY[n, x]*C[2]}}",
      ),
      (
        "DSolve[x^2 y''[x] + x y'[x] + x^2 y[x] == 0, y[x], x]",
        "{{y[x] -> BesselJ[0, x]*C[1] + BesselY[0, x]*C[2]}}",
      ),
      (
        "DSolve[x^2 y''[x] + x y'[x] - (4 x^2 + 1) y[x] == 0, y[x], x]",
        "{{y[x] -> -(BesselJ[1, (2*I)*x]*C[1]) + BesselY[1, (-2*I)*x]*C[2]}}",
      ),
      (
        "DSolve[x^2 y''[x] + x y'[x] - y[x] == 0, y[x], x]",
        "{{y[x] -> C[1]/x + x*C[2]}}",
      ),
      (
        "DSolve[y''[x] + (1 - x^2) y[x] == 0, y[x], x]",
        "{{y[x] -> C[1]/E^(x^2/2) + (Sqrt[Pi]*C[2]*Erfi[x])/(2*E^(x^2/2))}}",
      ),
      (
        "DSolve[y''[x] + (e - x^2) y[x] == 0, y[x], x]",
        "{{y[x] -> C[2]*ParabolicCylinderD[(-1 - e)/2, I*Sqrt[2]*x] + C[1]*ParabolicCylinderD[(-1 + e)/2, Sqrt[2]*x]}}",
      ),
      (
        "DSolve[y''[x] + (x^2 + 1) y[x] == 0, y[x], x]",
        "{{y[x] -> C[1]*ParabolicCylinderD[-1/2 - I/2, (1 + I)*x] + C[2]*ParabolicCylinderD[-1/2 + I/2, (-1 + I)*x]}}",
      ),
      (
        "DSolve[y''[x] + 4 x^2 y[x] == 0, y[x], x]",
        "{{y[x] -> C[1]*ParabolicCylinderD[-1/2, 2*(-1)^(1/4)*x] + C[2]*ParabolicCylinderD[-1/2, 2*(-1)^(3/4)*x]}}",
      ),
      (
        "DSolve[y''[x] + x y[x] == 0, y[x], x]",
        "{{y[x] -> AiryAi[(-1)^(1/3)*x]*C[1] + AiryBi[(-1)^(1/3)*x]*C[2]}}",
      ),
      (
        "DSolve[y''[x] + x^2 y[x] == 0, y[x], x]",
        "{{y[x] -> C[2]*ParabolicCylinderD[-1/2, (-1 + I)*x] + C[1]*ParabolicCylinderD[-1/2, (1 + I)*x]}}",
      ),
      (
        "DSolve[y''[x] + x^3 y[x] == 0, y[x], x]",
        "{{y[x] -> (Sqrt[x]*BesselJ[-1/5, (2*x^(5/2))/5]*C[1]*Gamma[4/5])/5^(1/5) + (Sqrt[x]*BesselJ[1/5, (2*x^(5/2))/5]*C[2]*Gamma[6/5])/5^(1/5)}}",
      ),
      (
        "DSolve[y''[x] + x^4 y[x] == 0, y[x], x]",
        "{{y[x] -> (Sqrt[x]*BesselJ[-1/6, x^3/3]*C[1]*Gamma[5/6])/6^(1/6) + (Sqrt[x]*BesselJ[1/6, x^3/3]*C[2]*Gamma[7/6])/6^(1/6)}}",
      ),
      (
        "DSolve[y''[x] + y'[x]/x + 9 y[x] == 0, y[x], x]",
        "{{y[x] -> BesselJ[0, 3*x]*C[1] + BesselY[0, 3*x]*C[2]}}",
      ),
      (
        "DSolve[y''[x] - (x^2/4 + a) y[x] == 0, y[x], x]",
        "{{y[x] -> C[1]*ParabolicCylinderD[(-1 - 2*a)/2, x] + C[2]*ParabolicCylinderD[(-1 + 2*a)/2, I*x]}}",
      ),
      (
        "DSolve[y''[x] - 2 x y'[x] + 2 n y[x] == 0, y[x], x]",
        "{{y[x] -> C[1]*HermiteH[n, x] + C[2]*Hypergeometric1F1[-1/2*n, 1/2, x^2]}}",
      ),
      (
        "DSolve[y''[x] - x y[x] == 0, y[x], x]",
        "{{y[x] -> AiryAi[x]*C[1] + AiryBi[x]*C[2]}}",
      ),
      (
        "DSolve[y''[x] - x^2 y[x] == 0, y[x], x]",
        "{{y[x] -> C[2]*ParabolicCylinderD[-1/2, I*Sqrt[2]*x] + C[1]*ParabolicCylinderD[-1/2, Sqrt[2]*x]}}",
      ),
      (
        "DSolve[y''[x] == (2 x - 3) y[x], y[x], x]",
        "{{y[x] -> AiryAi[(-3 + 2*x)/2^(2/3)]*C[1] + AiryBi[(-3 + 2*x)/2^(2/3)]*C[2]}}",
      ),
      (
        "DSolve[y''[x] == (a x + b) y[x], y[x], x]",
        "{{y[x] -> AiryAi[(b + a*x)/a^(2/3)]*C[1] + AiryBi[(b + a*x)/a^(2/3)]*C[2]}}",
      ),
      (
        "DSolve[y''[x] == (x + 1) y[x], y[x], x]",
        "{{y[x] -> AiryAi[1 + x]*C[1] + AiryBi[1 + x]*C[2]}}",
      ),
      (
        "DSolve[y''[x] == 4 x y[x], y[x], x]",
        "{{y[x] -> AiryAi[2^(2/3)*x]*C[1] + AiryBi[2^(2/3)*x]*C[2]}}",
      ),
      (
        "DSolve[y''[x] == k x y[x], y[x], x]",
        "{{y[x] -> AiryAi[k^(1/3)*x]*C[1] + AiryBi[k^(1/3)*x]*C[2]}}",
      ),
      (
        "DSolve[y''[x] == x y[x], y, x]",
        "{{y -> Function[{x}, AiryAi[x]*C[1] + AiryBi[x]*C[2]]}}",
      ),
      (
        "DSolve[{x y''[x] + y'[x] + x y[x] == 0, y[0] == 2, y'[0] == 0}, y[x], x]",
        "{{y[x] -> 2*BesselJ[0, x]}}",
      ),
      (
        "DSolve[{x y''[x] + y'[x] + x y[x] == 0, y[0] == 2}, y[x], x]",
        "{{y[x] -> 2*BesselJ[0, x]}}",
      ),
      (
        "DSolve[{x^2 y''[x] + x y'[x] + (x^2 - 1) y[x] == 0, y[0] == 0, y'[0] == 1}, y[x], x]",
        "{{y[x] -> 2*BesselJ[1, x]}}",
      ),
      (
        "DSolve[{y''[r] + y'[r]/r + k^2 y[r] == 0, y[0] == 1, y'[0] == 0}, y[r], r]",
        "{{y[r] -> BesselJ[0, k*r]}}",
      ),
      (
        "DSolve[{y''[x] + y'[x]/x + y[x] == 0, y[0] == 1, y'[0] == 0}, y[x], x]",
        "{{y[x] -> BesselJ[0, x]}}",
      ),
      (
        "DSolve[{y''[x] == x y[x], y[0] == 0, y'[0] == 1}, y[x], x]",
        "{{y[x] -> (-3*3^(1/3)*AiryAi[x]*Gamma[1/3] + 3^(5/6)*AiryBi[x]*Gamma[1/3])/6}}",
      ),
      (
        "DSolve[{y''[x] == x y[x], y[0] == 1, y'[0] == 0}, y[x], x]",
        "{{y[x] -> (3^(2/3)*AiryAi[x]*Gamma[2/3] + 3^(1/6)*AiryBi[x]*Gamma[2/3])/2}}",
      ),
      (
        "D[ParabolicCylinderD[n, x], x]",
        "(x*ParabolicCylinderD[n, x])/2 - ParabolicCylinderD[1 + n, x]",
      ),
      (
        "D[ParabolicCylinderD[-1/2, 2 x], x]",
        "2*(x*ParabolicCylinderD[-1/2, 2*x] - ParabolicCylinderD[1/2, 2*x])",
      ),
      (
        "ParabolicCylinderD[-1/2, 0]",
        "Sqrt[Pi]/(2^(1/4)*Gamma[3/4])",
      ),
      (
        "ParabolicCylinderD[n, 0]",
        "(2^(n/2)*Sqrt[Pi])/Gamma[(1 - n)/2]",
      ),
      ("ParabolicCylinderD[2, x]", "ParabolicCylinderD[2, x]"),
      ("ParabolicCylinderD[0, x]", "ParabolicCylinderD[0, x]"),
      ("ParabolicCylinderD[1, 0]", "0"),
      (
        "ParabolicCylinderD[-1/2, (1 + I) 0.7]",
        "0.7899600641019935 - 0.40208856008952176*I",
      ),
    ] {
      clear_state();
      assert_eq!(interpret(code).unwrap(), expected, "{code}");
    }
  }
}

mod pendulum_equation {
  use super::*;

  #[test]
  fn matches_wolframscript() {
    for (code, expected) in [
      (
        "DSolve[y''[t] == -Sin[y[t]], y[t], t]",
        "{{y[t] -> -2*JacobiAmplitude[Sqrt[(2 + C[1])*(t + C[2])^2]/2, 4/(2 + C[1])]}, {y[t] -> 2*JacobiAmplitude[Sqrt[(2 + C[1])*(t + C[2])^2]/2, 4/(2 + C[1])]}}",
      ),
      (
        "DSolve[y''[t] == -w^2 Sin[y[t]], y[t], t]",
        "{{y[t] -> -2*JacobiAmplitude[Sqrt[(2*w^2 + C[1])*(t + C[2])^2]/2, (4*w^2)/(2*w^2 + C[1])]}, {y[t] -> 2*JacobiAmplitude[Sqrt[(2*w^2 + C[1])*(t + C[2])^2]/2, (4*w^2)/(2*w^2 + C[1])]}}",
      ),
      (
        "DSolve[{y''[t] + Sin[y[t]] == 0, y[0] == 0, y'[0] == 1}, y, t]",
        "{{y -> Function[{t}, 2*JacobiAmplitude[t/2, 4]]}}",
      ),
      (
        "DSolve[{y''[t] == -4 Sin[y[t]], y[0] == 0, y'[0] == 1}, y[t], t]",
        "{{y[t] -> 2*JacobiAmplitude[t/2, 16]}}",
      ),
      (
        "DSolve[{y''[t] == -Sin[2 y[t]], y[0] == 0, y'[0] == 1}, y[t], t]",
        "{{y[t] -> JacobiAmplitude[t, 2]}}",
      ),
      (
        "DSolve[{y''[t] == -Sin[y[t]], y[0] == 0, y'[0] == -1}, y[t], t]",
        "{{y[t] -> -2*JacobiAmplitude[t/2, 4]}}",
      ),
      (
        "DSolve[{y''[t] == -Sin[y[t]], y[0] == 0, y'[0] == 1}, y[t], t]",
        "{{y[t] -> 2*JacobiAmplitude[t/2, 4]}}",
      ),
      (
        "DSolve[{y''[t] == -Sin[y[t]], y[0] == 0, y'[0] == 3}, y[t], t]",
        "{{y[t] -> 2*JacobiAmplitude[(3*t)/2, 4/9]}}",
      ),
      (
        "DSolve[{y''[t] == -Sin[y[t]], y[0] == 0, y'[0] == v}, y[t], t]",
        "{{y[t] -> 2*JacobiAmplitude[(t*v)/2, 4/v^2]}}",
      ),
      (
        "DSolve[{y''[t] == -Sin[y[t]], y[0] == Pi/2, y'[0] == 0}, y[t], t]",
        "{{y[t] -> 2*JacobiAmplitude[(-(Sqrt[2]*t) + 2*EllipticF[Pi/4, 2])/2, 2]}}",
      ),
      (
        "DSolve[{y''[t] == -Sin[y[t]], y[1] == 0, y'[1] == 1}, y[t], t]",
        "{{y[t] -> 2*JacobiAmplitude[(-1 + t)/2, 4]}}",
      ),
      (
        "DSolve[{y''[t] == -g/l Sin[y[t]], y[0] == 0, y'[0] == w0}, y[t], t]",
        "{{y[t] -> 2*JacobiAmplitude[(t*w0)/2, (4*g)/(l*w0^2)]}}",
      ),
      (
        "DSolve[{y''[t] == -w^2 Sin[y[t]], y[0] == 0, y'[0] == v}, y[t], t]",
        "{{y[t] -> 2*JacobiAmplitude[(t*v)/2, (4*w^2)/v^2]}}",
      ),
      (
        "DSolve[{y''[t] == -y[t], y[0] == 0, y'[0] == 1}, y[t], t]",
        "{{y[t] -> Sin[t]}}",
      ),
      (
        "DSolve[{y''[t] == Sin[y[t]], y[0] == 0, y'[0] == 1}, y[t], t]",
        "{{y[t] -> 2*JacobiAmplitude[t/2, -4]}}",
      ),
      (
        "DSolve[{y''[x] == -3 Sin[y[x]], y[0] == 0, y'[0] == 1/2}, y[x], x]",
        "{{y[x] -> 2*JacobiAmplitude[x/4, 48]}}",
      ),
      ("D[JacobiAmplitude[t, m], t]", "JacobiDN[t, m]"),
      ("D[2 JacobiAmplitude[t/2, 4], t]", "JacobiDN[t/2, 4]"),
      (
        "D[2 JacobiAmplitude[t/2, 4], {t, 2}]",
        "-2*JacobiCN[t/2, 4]*JacobiSN[t/2, 4]",
      ),
      ("D[JacobiDN[t, m], t]", "-(m*JacobiCN[t, m]*JacobiSN[t, m])"),
      (
        "D[JacobiSN[2 t, m], t]",
        "2*JacobiCN[2*t, m]*JacobiDN[2*t, m]",
      ),
      (
        "D[JacobiCN[t, 1/2], t]",
        "-(JacobiDN[t, 1/2]*JacobiSN[t, 1/2])",
      ),
      (
        "D[JacobiSN[t, 1/2], {t, 2}]",
        "-1/2*(JacobiCN[t, 1/2]^2*JacobiSN[t, 1/2]) - JacobiDN[t, 1/2]^2*JacobiSN[t, 1/2]",
      ),
    ] {
      clear_state();
      assert_eq!(interpret(code).unwrap(), expected, "{code}");
    }
  }
}

mod solutions_satisfy_their_equations {
  use super::*;

  // Solutions Wolfram writes differently, substituted into the equation.
  #[test]
  fn residuals_vanish() {
    for (lhs, rhs) in [
      ("y'[x]", "Sin[y[x]]"),
      ("y'[x]", "Cos[2 y[x]]"),
      ("y'[x]", "y[x] + y[x]^3"),
      ("y'[x]", "y[x]^2 - y[x]/x"),
      ("x y''[x] + y[x]", "0"),
      ("x y''[x] + y'[x] + y[x]", "0"),
      ("y''[x]", "(x^2 + 2 x) y[x]"),
      ("y''[x] - 2 x y'[x] + 4 y[x]", "0"),
      ("y''[x]", "-Sin[y[x]]"),
      ("y''[x] + x^2 y[x]", "0"),
    ] {
      let code = format!(
        "Chop[N[({lhs} - ({rhs})) /. DSolve[{lhs} == {rhs}, y, x] \
         /. {{C[1] -> -3/2, C[2] -> 1/3}} /. x -> 13/10], 10^-7] // Union"
      );
      clear_state();
      assert_eq!(interpret(&code).unwrap(), "{0}", "{code}");
    }
  }
}
