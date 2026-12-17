use super::*;

mod rule_lists {
  use super::*;

  // `DownValues` and its relatives list definitions as they were given.
  #[test]
  fn matches_wolframscript() {
    for (code, expected) in [
      (
        "f[x_Integer?Positive] := 1; DownValues[f]",
        "{HoldPattern[f[(x_Integer)?Positive]] :> 1}",
      ),
      (
        "f[x_?(# > 2 &)] := 1; DownValues[f]",
        "{HoldPattern[f[(x_)?(#1 > 2 & )]] :> 1}",
      ),
      (
        "f[_?Positive] := 1; DownValues[f]",
        "{HoldPattern[f[_?Positive]] :> 1}",
      ),
      (
        "f[x__?EvenQ] := 1; DownValues[f]",
        "{HoldPattern[f[(x__)?EvenQ]] :> 1}",
      ),
      (
        "f[x_Integer /; Positive[x]] := 1; DownValues[f]",
        "{HoldPattern[f[x_Integer /; Positive[x]]] :> 1}",
      ),
      (
        "f[x_ /; x > 2] := 1; DownValues[f]",
        "{HoldPattern[f[x_ /; x > 2]] :> 1}",
      ),
      (
        "f[x_ /; x > 2, y_] := 1; DownValues[f]",
        "{HoldPattern[f[x_ /; x > 2, y_]] :> 1}",
      ),
      (
        "f[x_] := 1 /; x > 2; DownValues[f]",
        "{HoldPattern[f[x_]] :> 1 /; x > 2}",
      ),
      (
        "f[x_] /; x > 2 := 1; DownValues[f]",
        "{HoldPattern[f[x_] /; x > 2] :> 1}",
      ),
      (
        "f[x_] /; x > 2 := 1 /; x < 5; DownValues[f]",
        "{HoldPattern[f[x_] /; x > 2] :> 1 /; x < 5}",
      ),
      ("f[x_.] := 1; DownValues[f]", "{HoldPattern[f[x_.]] :> 1}"),
      (
        "f[x_, y_.] := 1; DownValues[f]",
        "{HoldPattern[f[x_, y_.]] :> 1}",
      ),
      (
        "f[x_, y_: 3] := 1; DownValues[f]",
        "{HoldPattern[f[x_, y_:3]] :> 1}",
      ),
      (
        "f[x_, y_Integer: 3] := 1; DownValues[f]",
        "{HoldPattern[f[x_, y_Integer:3]] :> 1}",
      ),
      (
        "f[x_, y_?Positive : 3] := 1; DownValues[f]",
        "{HoldPattern[f[x_, (y_)?(Positive:3)]] :> 1}",
      ),
      (
        "f[x_, y : (_Integer | _Real) : 3] := 1; DownValues[f]",
        "{HoldPattern[f[x_, y:_Integer | _Real:3]] :> 1}",
      ),
      (
        "f[x_Integer?Positive /; x > 3] := 1; DownValues[f]",
        "{HoldPattern[f[(x_Integer)?Positive /; x > 3]] :> 1}",
      ),
      (
        "f[x_, x_] := 1; DownValues[f]",
        "{HoldPattern[f[x_, x_]] :> 1}",
      ),
      (
        "f[x_, OptionsPattern[]] := 1; DownValues[f]",
        "{HoldPattern[f[x_, OptionsPattern[]]] :> 1}",
      ),
      (
        "f[x_, opts : OptionsPattern[]] := 1; DownValues[f]",
        "{HoldPattern[f[x_, opts:OptionsPattern[]]] :> 1}",
      ),
      (
        "f[x_, OptionsPattern[{a -> 1}]] := 1; DownValues[f]",
        "{HoldPattern[f[x_, OptionsPattern[{a -> 1}]]] :> 1}",
      ),
      (
        "f[g[x_]] := 1; DownValues[f]",
        "{HoldPattern[f[g[x_]]] :> 1}",
      ),
      ("f[_] := 1; DownValues[f]", "{HoldPattern[f[_]] :> 1}"),
      (
        "f[__, _Integer] := 1; DownValues[f]",
        "{HoldPattern[f[__, _Integer]] :> 1}",
      ),
      (
        "f[x : {_, _}] := 1; DownValues[f]",
        "{HoldPattern[f[x:{_, _}]] :> 1}",
      ),
      (
        "f[{x_, y_} /; x > y] := 1; DownValues[f]",
        "{HoldPattern[f[{x_, y_} /; x > y]] :> 1}",
      ),
      (
        "f[{x_, y_}] := 1 /; x > y; DownValues[f]",
        "{HoldPattern[f[{x_, y_}]] :> 1 /; x > y}",
      ),
      (
        "f[{x_Integer, 2, y_: 3}] := 1; DownValues[f]",
        "{HoldPattern[f[{x_Integer, 2, y_:3}]] :> 1}",
      ),
      (
        "f[3, x_] := x; DownValues[f]",
        "{HoldPattern[f[3, x_]] :> x}",
      ),
      (
        r#"f["a", b] := 1; DownValues[f]"#,
        "{HoldPattern[f[a, b]] :> 1}",
      ),
      ("f[] := 1; DownValues[f]", "{HoldPattern[f[]] :> 1}"),
      (
        "f[x_Integer?Positive] = 1; DownValues[f]",
        "{HoldPattern[f[(x_Integer)?Positive]] :> 1}",
      ),
      (
        "f[x_] := With[{k = x}, k /; k > 2]; DownValues[f]",
        "{HoldPattern[f[x_]] :> With[{k = x}, k /; k > 2]}",
      ),
      (
        "f[Verbatim[_]] := 1; DownValues[f]",
        "{HoldPattern[f[Verbatim[_]]] :> 1}",
      ),
      (
        "f[HoldPattern[a + b]] := 1; DownValues[f]",
        "{HoldPattern[f[HoldPattern[a + b]]] :> 1}",
      ),
      (
        "f[x_ | y_] := 1; DownValues[f]",
        "{HoldPattern[f[(x_) | (y_)]] :> 1}",
      ),
      (
        "f[a_ -> b_] := 1; DownValues[f]",
        "{HoldPattern[f[a_ -> b_]] :> 1}",
      ),
      (
        r#"f[<|"k" -> x_|>] := x; DownValues[f]"#,
        "{HoldPattern[f[<|k -> x_|>]] :> x}",
      ),
      (
        "f[#1 &] := 1; DownValues[f]",
        "{HoldPattern[f[#1 & ]] :> 1}",
      ),
      ("f[x : 3] := x; DownValues[f]", "{HoldPattern[f[x:3]] :> x}"),
      (
        "f[Longest[x__], y___] := 1; DownValues[f]",
        "{HoldPattern[f[Longest[x__], y___]] :> 1}",
      ),
      (
        "f[Except[0]] := 1; DownValues[f]",
        "{HoldPattern[f[Except[0]]] :> 1}",
      ),
      (r#"f[x_]["a"] := 1; DownValues[f]"#, "{}"),
      (
        "f[d_ + d_. g[x_]] := {d, x}; {f[1 + g[2]], f[3 + 3 g[2]], f[3 + 4 g[2]]}",
        "{{1, 2}, {3, 2}, f[3 + 4*g[2]]}",
      ),
      (
        "f[x_Symbol, x_] := {x}; DownValues[f]",
        "{HoldPattern[f[x_Symbol, x_]] :> {x}}",
      ),
      (
        "f[x_, x_Symbol] := {x}; DownValues[f]",
        "{HoldPattern[f[x_, x_Symbol]] :> {x}}",
      ),
      (
        "f[x_, x_Symbol] := {x}; {f[a, a], f[1, 1], f[a, b]}",
        "{{a}, f[1, 1], f[a, b]}",
      ),
      (
        "f[x_, x__] := {x}; {DownValues[f], f[1, 1], f[1, 1, 1]}",
        "{{HoldPattern[f[x_, x__]] :> {x}}, {1}, f[1, 1, 1]}",
      ),
      (
        "f[Cosh[x_^n_.] Sinh[x_^n_]^p_.] := {n, p}; {DownValues[f], f[Cosh[y] Sinh[y]], f[Cosh[y^2] Sinh[y^2]^3]}",
        "{{HoldPattern[f[Cosh[(x_)^(n_.)]*Sinh[(x_)^(n_)]^(p_.)]] :> {n, p}}, f[Cosh[y]*Sinh[y]], {2, 3}}",
      ),
      (
        "HoldPattern[d_ + d_. g[x_]]",
        "HoldPattern[(d_) + (d_.)*g[x_]]",
      ),
      ("Hold[d_ + d_. g[x_]]", "Hold[(d_) + (d_.)*g[x_]]"),
      ("g[d_, d_.]", "g[d_, d_.]"),
      ("MatchQ[1 + g[2], d_ + d_. g[x_]]", "True"),
      (
        "up /: a1[up, x_] := {1, x}; g2[up] ^= 5; up /: b0[up[y_]] := y; up /: a3[up, 2] = 7; up /: a3[up, 1] := 8; ToString[Definition[up], InputForm]",
        r#"up /: a3[up, 1] := 8
 
up /: a3[up, 2] = 7
 
g2[up] ^= 5
 
a1[up, x_] ^:= {1, x}
 
b0[up[y_]] ^:= y"#,
      ),
      (
        "uq /: a1[uq, vv] = 3; ToString[Definition[uq], InputForm]",
        "uq /: a1[uq, vv] = 3",
      ),
      (
        r#"ur /: a1[ur, "s"] = 3; ur /: a1[ur, vv_w] := 3; ur /: a1[ur[z_], z_] := 4; ToString[Definition[ur], InputForm]"#,
        r#"ur /: a1[ur, "s"] = 3
 
ur /: a1[ur, vv_w] := 3
 
a1[ur[z_], z_] ^:= 4"#,
      ),
      (
        "ss[1][x_] := 2; ss[1][1] = 3; ss[0][1] = 3; SubValues[ss]",
        "{HoldPattern[ss[0][1]] :> 3, HoldPattern[ss[1][1]] :> 3, HoldPattern[ss[1][x_]] :> 2}",
      ),
      (
        "uu /: a1[uu, x_] /; x > 2 := 1; uu /: a1[uu, 3] /; True := 4; ToString[Definition[uu], InputForm]",
        r#"a1[uu, x_] /; x > 2 ^:= 1
 
uu /: a1[uu, 3] /; True := 4"#,
      ),
      (
        "FullForm[HoldPattern[Pk`a_.]]",
        "FullForm[HoldPattern[Pk`a_.]]",
      ),
      (
        "FullForm[HoldPattern[Pk`a_]]",
        "FullForm[HoldPattern[Pk`a_]]",
      ),
      (
        "FullForm[HoldPattern[Pk`P`a_Integer]]",
        "FullForm[HoldPattern[Pk`P`a_Integer]]",
      ),
      (
        "FullForm[HoldPattern[Pk`a_:3]]",
        "FullForm[HoldPattern[Pk`a_:3]]",
      ),
      (
        "FullForm[HoldPattern[(Pk`a_.) + x_]]",
        "FullForm[HoldPattern[(Pk`a_.) + (x_)]]",
      ),
      (
        "FullForm[HoldPattern[Pk`a_.*Pk`x_]]",
        "FullForm[HoldPattern[(Pk`a_.)*(Pk`x_)]]",
      ),
      (
        "FullForm[HoldPattern[Pk`a_.x]]",
        "FullForm[HoldPattern[(Pk`a_.)*x]]",
      ),
      (
        "FullForm[HoldPattern[a_.x]]",
        "FullForm[HoldPattern[(a_.)*x]]",
      ),
      (
        "FullForm[HoldPattern[(Pk`a_. + Pk`b_.*(Pk`x_))^(Pk`m_)]]",
        "FullForm[HoldPattern[((Pk`a_.) + (Pk`b_.)*(Pk`x_))^(Pk`m_)]]",
      ),
      (
        "FullForm[HoldPattern[Pk`a_Pk`h]]",
        "FullForm[HoldPattern[Pk`a_Pk`h]]",
      ),
      (
        "FullForm[HoldPattern[Pk`a_?NumberQ]]",
        "FullForm[HoldPattern[(Pk`a_)?NumberQ]]",
      ),
      (
        "FullForm[HoldPattern[Pk`a_Integer?EvenQ]]",
        "FullForm[HoldPattern[(Pk`a_Integer)?EvenQ]]",
      ),
      (
        "FullForm[HoldPattern[Pk`a___]]",
        "FullForm[HoldPattern[Pk`a___]]",
      ),
      (
        "FullForm[HoldPattern[Pk`a_Integer:3]]",
        "FullForm[HoldPattern[Pk`a_Integer:3]]",
      ),
      (
        "Pk`f[Pk`a_., Pk`b_] := {Pk`a}; DownValues[Pk`f]",
        "{HoldPattern[Pk`f[Pk`a_., Pk`b_]] :> {Pk`a}}",
      ),
      (
        r#"Format[h[x_]] := "H"; s = FormatValues[h]; ClearAll[h]; FormatValues[h] = s; FormatValues[h]"#,
        "{HoldPattern[MakeBoxes[h[x_], FormatType_]] :> Format[H, FormatType], HoldPattern[h[x_]] :> H}",
      ),
      ("FullForm[HoldPattern[`a_.]]", "FullForm[HoldPattern[a_.]]"),
      (
        "{HoldPattern[Pk`a : 3], Hold[Pk`a : _Integer]}",
        "{HoldPattern[Pk`a:3], Hold[Pk`a_Integer]}",
      ),
      ("Pk`a_ :> Pk`a", "Pk`a_ :> Pk`a"),
      (r#"StringCases["abc", Pk`a_ ~~ "c" :> Pk`a]"#, "{b}"),
    ] {
      clear_state();
      assert_eq!(interpret(code).unwrap(), expected, "{code}");
    }
  }
}

mod definition_text {
  use super::*;

  // `Definition` and `FullDefinition` print definitions that read back.
  #[test]
  fn matches_wolframscript() {
    for (code, expected) in [
      (
        "f[x_Integer?Positive] := 1; ToString[FullDefinition[f], InputForm]",
        "f[(x_Integer)?Positive] := 1",
      ),
      (
        "f[x_?(# > 2 &)] := 1; ToString[FullDefinition[f], InputForm]",
        "f[(x_)?(#1 > 2 & )] := 1",
      ),
      (
        "f[_?Positive] := 1; ToString[FullDefinition[f], InputForm]",
        "f[_?Positive] := 1",
      ),
      (
        "f[x__?EvenQ] := 1; ToString[FullDefinition[f], InputForm]",
        "f[(x__)?EvenQ] := 1",
      ),
      (
        "f[x_Integer /; Positive[x]] := 1; ToString[FullDefinition[f], InputForm]",
        "f[x_Integer /; Positive[x]] := 1",
      ),
      (
        "f[x_ /; x > 2] := 1; ToString[FullDefinition[f], InputForm]",
        "f[x_ /; x > 2] := 1",
      ),
      (
        "f[x_ /; x > 2, y_] := 1; ToString[FullDefinition[f], InputForm]",
        "f[x_ /; x > 2, y_] := 1",
      ),
      (
        "f[x_] := 1 /; x > 2; ToString[FullDefinition[f], InputForm]",
        "f[x_] := 1 /; x > 2",
      ),
      (
        "f[x_] /; x > 2 := 1; ToString[FullDefinition[f], InputForm]",
        "f[x_] /; x > 2 := 1",
      ),
      (
        "f[x_] /; x > 2 := 1 /; x < 5; ToString[FullDefinition[f], InputForm]",
        "f[x_] /; x > 2 := 1 /; x < 5",
      ),
      (
        "f[x_.] := 1; ToString[FullDefinition[f], InputForm]",
        "f[x_.] := 1",
      ),
      (
        "f[x_, y_.] := 1; ToString[FullDefinition[f], InputForm]",
        "f[x_, y_.] := 1",
      ),
      (
        "f[x_, y_: 3] := 1; ToString[FullDefinition[f], InputForm]",
        "f[x_, y_:3] := 1",
      ),
      (
        "f[x_, y_Integer: 3] := 1; ToString[FullDefinition[f], InputForm]",
        "f[x_, y_Integer:3] := 1",
      ),
      (
        "f[x_, y_?Positive : 3] := 1; ToString[FullDefinition[f], InputForm]",
        "f[x_, (y_)?(Positive:3)] := 1",
      ),
      (
        "f[x_, y : (_Integer | _Real) : 3] := 1; ToString[FullDefinition[f], InputForm]",
        "f[x_, y:_Integer | _Real:3] := 1",
      ),
      (
        "f[x_Integer?Positive /; x > 3] := 1; ToString[FullDefinition[f], InputForm]",
        "f[(x_Integer)?Positive /; x > 3] := 1",
      ),
      (
        "f[x_, x_] := 1; ToString[FullDefinition[f], InputForm]",
        "f[x_, x_] := 1",
      ),
      (
        "f[x_, OptionsPattern[]] := 1; ToString[FullDefinition[f], InputForm]",
        "f[x_, OptionsPattern[]] := 1",
      ),
      (
        "f[x_, opts : OptionsPattern[]] := 1; ToString[FullDefinition[f], InputForm]",
        "f[x_, opts:OptionsPattern[]] := 1",
      ),
      (
        "f[x_, OptionsPattern[{a -> 1}]] := 1; ToString[FullDefinition[f], InputForm]",
        "f[x_, OptionsPattern[{a -> 1}]] := 1",
      ),
      (
        "f[g[x_]] := 1; ToString[FullDefinition[f], InputForm]",
        "f[g[x_]] := 1",
      ),
      (
        "f[_] := 1; ToString[FullDefinition[f], InputForm]",
        "f[_] := 1",
      ),
      (
        "f[__, _Integer] := 1; ToString[FullDefinition[f], InputForm]",
        "f[__, _Integer] := 1",
      ),
      (
        "f[x : {_, _}] := 1; ToString[FullDefinition[f], InputForm]",
        "f[x:{_, _}] := 1",
      ),
      (
        "f[{x_, y_} /; x > y] := 1; ToString[FullDefinition[f], InputForm]",
        "f[{x_, y_} /; x > y] := 1",
      ),
      (
        "f[{x_, y_}] := 1 /; x > y; ToString[FullDefinition[f], InputForm]",
        "f[{x_, y_}] := 1 /; x > y",
      ),
      (
        "f[{x_Integer, 2, y_: 3}] := 1; ToString[FullDefinition[f], InputForm]",
        "f[{x_Integer, 2, y_:3}] := 1",
      ),
      (
        "f[3, x_] := x; ToString[FullDefinition[f], InputForm]",
        "f[3, x_] := x",
      ),
      (
        r#"f["a", b] := 1; ToString[FullDefinition[f], InputForm]"#,
        r#"f["a", b] := 1"#,
      ),
      (
        r#"Format[ha[x_]] := "a"; Format[ha[7]] := "b"; FormatValues[ha]"#,
        "{HoldPattern[ha[7]] :> b, HoldPattern[MakeBoxes[ha[7], FormatType_]] :> Format[b, FormatType], HoldPattern[MakeBoxes[ha[x_], FormatType_]] :> Format[a, FormatType], HoldPattern[ha[x_]] :> a}",
      ),
      (
        r#"Format[ha[x_]] := "a"; Format[ha[7]] := "b"; ToString[Definition[ha], InputForm]"#,
        r#"Format[ha[7]] := "b"
 
MakeBoxes[ha[7], FormatType_] ^:= Format["b", FormatType]
 
MakeBoxes[ha[x_], FormatType_] ^:= Format["a", FormatType]
 
Format[ha[x_]] := "a""#,
      ),
      (
        r#"Format[hi] := "a"; ToString[Definition[hi], InputForm]"#,
        r#"Format[hi] := "a"
 
MakeBoxes[hi, FormatType_] ^:= Format["a", FormatType]"#,
      ),
      (
        "Format[hj[x_]] := Subscript[x, 1]; ToString[Definition[hj], InputForm]",
        r#"MakeBoxes[hj[x_], FormatType_] ^:= Format[Subscript[x, 1], FormatType]
 
Format[hj[x_]] := Subscript[x, 1]"#,
      ),
      (
        r#"Format[hk[x_]] /; x > 2 := "a"; ToString[Definition[hk], InputForm]"#,
        r#"Format[hk[x_]] /; x > 2 ^:= "a""#,
      ),
      (
        r#"Format[hl[x_]] := "a" /; x > 2; ToString[Definition[hl], InputForm]"#,
        r#"MakeBoxes[hl[x_], FormatType_] ^:= Format["a" /; x > 2, FormatType]
 
Format[hl[x_]] := "a" /; x > 2"#,
      ),
      (
        "ma[x_] := x; x = 5; ToString[FullDefinition[ma], InputForm]",
        r#"ma[x_] := x
 
x = 5"#,
      ),
      (
        "x =.; mb[x_] := x; Options[mb] = {o -> va}; va = 1; Default[mb] = vb; vb = 3; ToString[FullDefinition[mb], InputForm]",
        r#"mb[x_] := x
 
Default[mb] = vb
 
Options[mb] = {o -> va}
 
va = 1
 
vb = 3"#,
      ),
      (
        r#"mc[x_] := x; mc::u = "s"; mc[u /; u > k2] := 3; k2 = 1; ToString[FullDefinition[mc], InputForm]"#,
        r#"mc[u /; u > k2] := 3
 
mc[x_] := x
 
mc /: mc::u = "s"
 
k2 = 1"#,
      ),
      (
        "md[x_] := x; me[x_] := md[x] + me[x - 1]; ToString[FullDefinition[me, md], InputForm]",
        r#"me[x_] := md[x] + me[x - 1]
 
md[x_] := x"#,
      ),
    ] {
      clear_state();
      assert_eq!(interpret(code).unwrap(), expected, "{code}");
    }
  }
}

mod operator_brackets {
  use super::*;

  // Operators without a built-in meaning are bracketed by precedence.
  #[test]
  fn matches_wolframscript() {
    for (code, expected) in [
      (
        "ToString[Hold[-Star[a, b], Star[a, b][c], x*Star[a, b], Star[a, b]*x, x . Star[a, b], Star[a, b]/c, c/Star[a, b], Star[a, b]^2, Star[a, b]*Star[a, b], x + Star[a, b], Star[a, b] + x, x - Star[a, b], Star[-a, b], Star[a, -b], Star[a + b, c], Star[a, b*c], Star[a, b^c], Star[a/b, c]], InputForm]",
        "Hold[-(a ⋆ b), (a ⋆ b)[c], x*(a ⋆ b), (a ⋆ b)*x, x . (a ⋆ b), (a ⋆ b)/c, c/(a ⋆ b), (a ⋆ b)^2, (a ⋆ b)*(a ⋆ b), x + a ⋆ b, a ⋆ b + x, x - a ⋆ b, -a ⋆ b, a ⋆ -b, (a + b) ⋆ c, a ⋆ b*c, a ⋆ b^c, a/b ⋆ c]",
      ),
      (
        "ToString[{-Star[a, b], Star[a, b][c], x*Star[a, b], x . Star[a, b], Star[a, b]/c, c/Star[a, b], Star[a, b]^2, x + Star[a, b], x - Star[a, b], Star[-a, b], Star[a, -b], Star[a + b, c], Star[a, b*c], Star[a, b^c], Star[a/b, c]}, InputForm]",
        "{-(a ⋆ b), (a ⋆ b)[c], x*(a ⋆ b), x . (a ⋆ b), (a ⋆ b)/c, c/(a ⋆ b), (a ⋆ b)^2, x + a ⋆ b, x - a ⋆ b, -a ⋆ b, a ⋆ -b, (a + b) ⋆ c, a ⋆ b*c, a ⋆ b^c, a/b ⋆ c}",
      ),
      (
        "ToString[Hold[-CircleTimes[a, b], CircleTimes[a, b][c], x*CircleTimes[a, b], CircleTimes[a, b]*x, x . CircleTimes[a, b], CircleTimes[a, b]/c, c/CircleTimes[a, b], CircleTimes[a, b]^2, CircleTimes[a, b]*CircleTimes[a, b], x + CircleTimes[a, b], CircleTimes[a, b] + x, x - CircleTimes[a, b], CircleTimes[-a, b], CircleTimes[a, -b], CircleTimes[a + b, c], CircleTimes[a, b*c], CircleTimes[a, b^c], CircleTimes[a/b, c]], InputForm]",
        "Hold[-(a ⊗ b), (a ⊗ b)[c], x*a ⊗ b, a ⊗ b*x, x . (a ⊗ b), (a ⊗ b)/c, c/(a ⊗ b), (a ⊗ b)^2, a ⊗ b*a ⊗ b, x + a ⊗ b, a ⊗ b + x, x - a ⊗ b, (-a) ⊗ b, a ⊗ (-b), (a + b) ⊗ c, a ⊗ (b*c), a ⊗ b^c, (a/b) ⊗ c]",
      ),
      (
        "ToString[{-CircleTimes[a, b], CircleTimes[a, b][c], x*CircleTimes[a, b], x . CircleTimes[a, b], CircleTimes[a, b]/c, c/CircleTimes[a, b], CircleTimes[a, b]^2, x + CircleTimes[a, b], x - CircleTimes[a, b], CircleTimes[-a, b], CircleTimes[a, -b], CircleTimes[a + b, c], CircleTimes[a, b*c], CircleTimes[a, b^c], CircleTimes[a/b, c]}, InputForm]",
        "{-(a ⊗ b), (a ⊗ b)[c], x*a ⊗ b, x . (a ⊗ b), (a ⊗ b)/c, c/(a ⊗ b), (a ⊗ b)^2, x + a ⊗ b, x - a ⊗ b, (-a) ⊗ b, a ⊗ (-b), (a + b) ⊗ c, a ⊗ (b*c), a ⊗ b^c, (a/b) ⊗ c}",
      ),
      (
        "ToString[Hold[-CenterDot[a, b], CenterDot[a, b][c], x*CenterDot[a, b], CenterDot[a, b]*x, x . CenterDot[a, b], CenterDot[a, b]/c, c/CenterDot[a, b], CenterDot[a, b]^2, CenterDot[a, b]*CenterDot[a, b], x + CenterDot[a, b], CenterDot[a, b] + x, x - CenterDot[a, b], CenterDot[-a, b], CenterDot[a, -b], CenterDot[a + b, c], CenterDot[a, b*c], CenterDot[a, b^c], CenterDot[a/b, c]], InputForm]",
        "Hold[-(a · b), (a · b)[c], x*a · b, a · b*x, x . (a · b), (a · b)/c, c/(a · b), (a · b)^2, a · b*a · b, x + a · b, a · b + x, x - a · b, (-a) · b, a · (-b), (a + b) · c, a · (b*c), a · b^c, (a/b) · c]",
      ),
      (
        "ToString[{-CenterDot[a, b], CenterDot[a, b][c], x*CenterDot[a, b], x . CenterDot[a, b], CenterDot[a, b]/c, c/CenterDot[a, b], CenterDot[a, b]^2, x + CenterDot[a, b], x - CenterDot[a, b], CenterDot[-a, b], CenterDot[a, -b], CenterDot[a + b, c], CenterDot[a, b*c], CenterDot[a, b^c], CenterDot[a/b, c]}, InputForm]",
        "{-(a · b), (a · b)[c], x*a · b, x . (a · b), (a · b)/c, c/(a · b), (a · b)^2, x + a · b, x - a · b, (-a) · b, a · (-b), (a + b) · c, a · (b*c), a · b^c, (a/b) · c}",
      ),
      (
        "ToString[Hold[-Wedge[a, b], Wedge[a, b][c], x*Wedge[a, b], Wedge[a, b]*x, x . Wedge[a, b], Wedge[a, b]/c, c/Wedge[a, b], Wedge[a, b]^2, Wedge[a, b]*Wedge[a, b], x + Wedge[a, b], Wedge[a, b] + x, x - Wedge[a, b], Wedge[-a, b], Wedge[a, -b], Wedge[a + b, c], Wedge[a, b*c], Wedge[a, b^c], Wedge[a/b, c]], InputForm]",
        "Hold[-(a ⋀ b), (a ⋀ b)[c], x*a ⋀ b, a ⋀ b*x, x . (a ⋀ b), (a ⋀ b)/c, c/(a ⋀ b), (a ⋀ b)^2, a ⋀ b*a ⋀ b, x + a ⋀ b, a ⋀ b + x, x - a ⋀ b, (-a) ⋀ b, a ⋀ (-b), (a + b) ⋀ c, a ⋀ (b*c), a ⋀ b^c, (a/b) ⋀ c]",
      ),
      (
        "ToString[{-Wedge[a, b], Wedge[a, b][c], x*Wedge[a, b], x . Wedge[a, b], Wedge[a, b]/c, c/Wedge[a, b], Wedge[a, b]^2, x + Wedge[a, b], x - Wedge[a, b], Wedge[-a, b], Wedge[a, -b], Wedge[a + b, c], Wedge[a, b*c], Wedge[a, b^c], Wedge[a/b, c]}, InputForm]",
        "{-(a ⋀ b), (a ⋀ b)[c], x*a ⋀ b, x . (a ⋀ b), (a ⋀ b)/c, c/(a ⋀ b), (a ⋀ b)^2, x + a ⋀ b, x - a ⋀ b, (-a) ⋀ b, a ⋀ (-b), (a + b) ⋀ c, a ⋀ (b*c), a ⋀ b^c, (a/b) ⋀ c}",
      ),
      (
        "ToString[Hold[-Diamond[a, b], Diamond[a, b][c], x*Diamond[a, b], Diamond[a, b]*x, x . Diamond[a, b], Diamond[a, b]/c, c/Diamond[a, b], Diamond[a, b]^2, Diamond[a, b]*Diamond[a, b], x + Diamond[a, b], Diamond[a, b] + x, x - Diamond[a, b], Diamond[-a, b], Diamond[a, -b], Diamond[a + b, c], Diamond[a, b*c], Diamond[a, b^c], Diamond[a/b, c]], InputForm]",
        "Hold[-(a ⋄ b), (a ⋄ b)[c], x*a ⋄ b, a ⋄ b*x, x . (a ⋄ b), (a ⋄ b)/c, c/(a ⋄ b), (a ⋄ b)^2, a ⋄ b*a ⋄ b, x + a ⋄ b, a ⋄ b + x, x - a ⋄ b, (-a) ⋄ b, a ⋄ (-b), (a + b) ⋄ c, a ⋄ (b*c), a ⋄ b^c, (a/b) ⋄ c]",
      ),
      (
        "ToString[{-Diamond[a, b], Diamond[a, b][c], x*Diamond[a, b], x . Diamond[a, b], Diamond[a, b]/c, c/Diamond[a, b], Diamond[a, b]^2, x + Diamond[a, b], x - Diamond[a, b], Diamond[-a, b], Diamond[a, -b], Diamond[a + b, c], Diamond[a, b*c], Diamond[a, b^c], Diamond[a/b, c]}, InputForm]",
        "{-(a ⋄ b), (a ⋄ b)[c], x*a ⋄ b, x . (a ⋄ b), (a ⋄ b)/c, c/(a ⋄ b), (a ⋄ b)^2, x + a ⋄ b, x - a ⋄ b, (-a) ⋄ b, a ⋄ (-b), (a + b) ⋄ c, a ⋄ (b*c), a ⋄ b^c, (a/b) ⋄ c}",
      ),
      (
        "ToString[{CircleTimes[-2, b], CircleTimes[1/2, b], CircleTimes[b, -2], CircleTimes[-1/2, b], CircleTimes[1.5, b], CircleTimes[-1.5, b], CircleTimes[I, b], CircleTimes[2 I, b], CircleTimes[1 + I, b], CircleTimes[1/a, b], CircleTimes[a^-2, b]}, InputForm]",
        "{-2 ⊗ b, 1/2 ⊗ b, b ⊗ -2, -1/2 ⊗ b, 1.5 ⊗ b, -1.5 ⊗ b, I ⊗ b, (2*I) ⊗ b, (1 + I) ⊗ b, a^(-1) ⊗ b, a^(-2) ⊗ b}",
      ),
      (
        "ToString[{CircleDot[-2, b], CircleDot[1/2, b], CircleDot[b, -2], CircleDot[-1/2, b], CircleDot[-1.5, b], CircleDot[I, b], CircleDot[2 I, b], CircleDot[1 + I, b], CircleDot[1/a, b], CircleDot[a^-2, b]}, InputForm]",
        "{(-2) ⊙ b, (1/2) ⊙ b, b ⊙ (-2), (-1/2) ⊙ b, (-1.5) ⊙ b, I ⊙ b, (2*I) ⊙ b, (1 + I) ⊙ b, a^(-1) ⊙ b, a^(-2) ⊙ b}",
      ),
      (
        "ToString[{Star[-2, b], Star[1/2, b], Star[b, -2], Star[-1/2, b], Star[-1.5, b], Star[I, b], Star[2 I, b], Star[1 + I, b], Star[1/a, b], Star[a^-2, b]}, InputForm]",
        "{-2 ⋆ b, 1/2 ⋆ b, b ⋆ -2, -1/2 ⋆ b, -1.5 ⋆ b, I ⋆ b, 2*I ⋆ b, (1 + I) ⋆ b, a^(-1) ⋆ b, a^(-2) ⋆ b}",
      ),
      (
        "ToString[{2 CircleTimes[a, b], -2 CircleTimes[a, b], CircleTimes[a, b]/2, -CircleTimes[a, b]/2, 2 CircleTimes[a, b]/c, -CircleTimes[a, b]/c, x CircleTimes[a, b]/c, 1/CircleTimes[a, b], -1/CircleTimes[a, b], 2/CircleTimes[a, b], x/CircleTimes[a, b]^2, x/(y CircleTimes[a, b]), CircleTimes[a, b]/CircleTimes[c, d]}, InputForm]",
        "{2*a ⊗ b, -2*a ⊗ b, (a ⊗ b)/2, -1/2*a ⊗ b, (2*a ⊗ b)/c, -((a ⊗ b)/c), (x*a ⊗ b)/c, (a ⊗ b)^(-1), -(a ⊗ b)^(-1), 2/(a ⊗ b), x/(a ⊗ b)^2, x/(y*a ⊗ b), (a ⊗ b)/(c ⊗ d)}",
      ),
      (
        "ToString[{2 CircleDot[a, b], -2 CircleDot[a, b], CircleDot[a, b]/2, -CircleDot[a, b]/2, 2 CircleDot[a, b]/c, -CircleDot[a, b]/c, x CircleDot[a, b]/c, 1/CircleDot[a, b], -1/CircleDot[a, b], 2/CircleDot[a, b], x/CircleDot[a, b]^2, x/(y CircleDot[a, b]), CircleDot[a, b]/CircleDot[c, d]}, InputForm]",
        "{2*a ⊙ b, -2*a ⊙ b, a ⊙ b/2, -1/2*a ⊙ b, (2*a ⊙ b)/c, -(a ⊙ b/c), (x*a ⊙ b)/c, (a ⊙ b)^(-1), -(a ⊙ b)^(-1), 2/a ⊙ b, x/(a ⊙ b)^2, x/(y*a ⊙ b), a ⊙ b/c ⊙ d}",
      ),
      (
        "ToString[{2 Star[a, b], -2 Star[a, b], Star[a, b]/2, -Star[a, b]/2, 2 Star[a, b]/c, -Star[a, b]/c, x Star[a, b]/c, 1/Star[a, b], -1/Star[a, b], 2/Star[a, b], x/Star[a, b]^2, x/(y Star[a, b]), Star[a, b]/Star[c, d]}, InputForm]",
        "{2*(a ⋆ b), -2*(a ⋆ b), (a ⋆ b)/2, -1/2*(a ⋆ b), (2*(a ⋆ b))/c, -((a ⋆ b)/c), (x*(a ⋆ b))/c, (a ⋆ b)^(-1), -(a ⋆ b)^(-1), 2/(a ⋆ b), x/(a ⋆ b)^2, x/(y*(a ⋆ b)), (a ⋆ b)/(c ⋆ d)}",
      ),
    ] {
      clear_state();
      assert_eq!(interpret(code).unwrap(), expected, "{code}");
    }
  }
}

mod replaced_rules {
  use super::*;

  // A definition replaces another if the left sides and all guards agree.
  #[test]
  fn matches_wolframscript() {
    for (code, expected) in [
      (
        "f[x_] := With[{v = h[x]}, v /; v > 2] /; c[x]; f[x_] := b /; c[x]; DownValues[f]",
        "{HoldPattern[f[x_]] :> With[{v = h[x]}, v /; v > 2] /; c[x], HoldPattern[f[x_]] :> b /; c[x]}",
      ),
      (
        "f[x_] := b /; c[x]; f[x_] := With[{v = h[x]}, v /; v > 2] /; c[x]; DownValues[f]",
        "{HoldPattern[f[x_]] :> With[{v = h[x]}, v /; v > 2] /; c[x], HoldPattern[f[x_]] :> b /; c[x]}",
      ),
      (
        "f[x_] := b /; c[x]; f[x_] := (d /; e[x]) /; c[x]; DownValues[f]",
        "{HoldPattern[f[x_]] :> d /; e[x] /; c[x], HoldPattern[f[x_]] :> b /; c[x]}",
      ),
      (
        "f[x_] := (b /; e[x]) /; c[x]; f[x_] := (d /; e[x]) /; c[x]; DownValues[f]",
        "{HoldPattern[f[x_]] :> d /; e[x] /; c[x]}",
      ),
      (
        "f[x_] := With[{v = h[x]}, v /; v > 2]; f[x_] := b; DownValues[f]",
        "{HoldPattern[f[x_]] :> With[{v = h[x]}, v /; v > 2], HoldPattern[f[x_]] :> b}",
      ),
      (
        "f[x_] := b; f[x_] := With[{v = h[x]}, v /; v > 2]; DownValues[f]",
        "{HoldPattern[f[x_]] :> With[{v = h[x]}, v /; v > 2], HoldPattern[f[x_]] :> b}",
      ),
      (
        "f[x_] := With[{v = h[x]}, v /; v > 2]; f[x_] := With[{v = k[x]}, v /; v > 3]; DownValues[f]",
        "{HoldPattern[f[x_]] :> With[{v = h[x]}, v /; v > 2], HoldPattern[f[x_]] :> With[{v = k[x]}, v /; v > 3]}",
      ),
      (
        "f[x_] := With[{v = h[x]}, v /; v > 2]; f[x_] := With[{v = k[x]}, v /; v > 2]; DownValues[f]",
        "{HoldPattern[f[x_]] :> With[{v = h[x]}, v /; v > 2], HoldPattern[f[x_]] :> With[{v = k[x]}, v /; v > 2]}",
      ),
      (
        "f[x_] := With[{v = h[x]}, v /; v > 2]; f[x_] := With[{v = h[x]}, w /; v > 2]; DownValues[f]",
        "{HoldPattern[f[x_]] :> With[{v = h[x]}, w /; v > 2]}",
      ),
      (
        "f[x_] := With[{v = h[x]}, v /; v > 2] /; c[x]; f[x_] := With[{v = k[x]}, v /; v > 2] /; c[x]; DownValues[f]",
        "{HoldPattern[f[x_]] :> With[{v = h[x]}, v /; v > 2] /; c[x], HoldPattern[f[x_]] :> With[{v = k[x]}, v /; v > 2] /; c[x]}",
      ),
      (
        "f[x_] := Module[{v = h[x]}, v /; v > 2] /; c[x]; f[x_] := b /; c[x]; DownValues[f]",
        "{HoldPattern[f[x_]] :> Module[{v = h[x]}, v /; v > 2] /; c[x], HoldPattern[f[x_]] :> b /; c[x]}",
      ),
      (
        "f[x_] := Block[{v = h[x]}, v /; v > 2] /; c[x]; f[x_] := b /; c[x]; DownValues[f]",
        "{HoldPattern[f[x_]] :> Block[{v = h[x]}, v /; v > 2] /; c[x], HoldPattern[f[x_]] :> b /; c[x]}",
      ),
      (
        "f[x_] := Module[{v = h[x]}, z; v /; v > 2]; f[x_] := b; DownValues[f]",
        "{HoldPattern[f[x_]] :> Module[{v = h[x]}, z; v /; v > 2], HoldPattern[f[x_]] :> b}",
      ),
      (
        "f[x_] := (b /; e[x]) /; c[x]; f[x_] := (d /; e[x]) /; c[x]; Length[DownValues[f]]",
        "1",
      ),
      (
        "f[x_] := With[{v = h[x]}, v /; v > 2]; f[x_] := With[{v = k[x]}, v /; v > 3]; Length[DownValues[f]]",
        "2",
      ),
      (
        "f[x_] := With[{v = h[x]}, v /; v > 2]; f[x_] := With[{v = k[x]}, v /; v > 2]; Length[DownValues[f]]",
        "2",
      ),
      (
        "f[x_] := With[{v = h[x]}, v /; v > 2]; f[x_] := With[{v = h[x]}, w /; v > 2]; Length[DownValues[f]]",
        "1",
      ),
      (
        "f[x_] := With[{v = h[x]}, v /; v > 2]; f[x_] := With[{v = h[x]}, v /; v > 2]; Length[DownValues[f]]",
        "1",
      ),
      (
        "f[x_] := With[{v = h[x]}, v /; v > 2]; f[y_] := With[{v = h[y]}, v /; v > 2]; Length[DownValues[f]]",
        "1",
      ),
      (
        "f[x_] := With[{v = h[x]}, v /; v > 2] /; c[x]; f[y_] := With[{v = h[y]}, v /; v > 2] /; c[y]; Length[DownValues[f]]",
        "1",
      ),
      (
        "f[x_] := With[{v = h[x]}, v /; v > 2] /; c[x]; f[x_] := With[{v = h[x]}, w /; v > 2] /; c[x]; Length[DownValues[f]]",
        "1",
      ),
      (
        "f[x_] := (b /; e[x]) /; c[x]; f[x_] := (d /; g[x]) /; c[x]; Length[DownValues[f]]",
        "2",
      ),
      (
        "f[x_] := (b /; e[x]) /; c[x]; f[x_] := (d /; c[x]) /; e[x]; Length[DownValues[f]]",
        "1",
      ),
      (
        "f[x_] := (b /; e[x]) /; c[x]; f[x_] := d /; c[x]; Length[DownValues[f]]",
        "2",
      ),
      (
        "f[x_] := (b /; e[x]) /; c[x]; f[x_] := d /; e[x]; Length[DownValues[f]]",
        "2",
      ),
      (
        "f[x_] := b /; c[x]; f[x_] := b /; c[x] && True; Length[DownValues[f]]",
        "2",
      ),
      (
        "f[x_] /; c[x] := b; f[x_] := d /; c[x]; DownValues[f]",
        "{HoldPattern[f[x_]] :> d /; c[x]}",
      ),
      (
        "f[x_] /; c[x] := b /; e[x]; f[x_] /; c[x] := d; DownValues[f]",
        "{HoldPattern[f[x_] /; c[x]] :> b /; e[x], HoldPattern[f[x_] /; c[x]] :> d}",
      ),
      (
        "f[x_] := b /; c[x]; f[x_] := b; f[x_] := b /; e[x]; DownValues[f]",
        "{HoldPattern[f[x_]] :> b /; c[x], HoldPattern[f[x_]] :> b /; e[x], HoldPattern[f[x_]] :> b}",
      ),
      (
        "f[x_] := (b; With[{v = h[x]}, v /; v > 2]); f[x_] := 3; DownValues[f]",
        "{HoldPattern[f[x_]] :> (b; With[{v = h[x]}, v /; v > 2]), HoldPattern[f[x_]] :> 3}",
      ),
      (
        "f[x_] := Module[{v = h[x]}, With[{w = v}, w /; v > 2]]; f[x_] := 3; DownValues[f]",
        "{HoldPattern[f[x_]] :> Module[{v = h[x]}, With[{w = v}, w /; v > 2]], HoldPattern[f[x_]] :> 3}",
      ),
      (
        "f[x_] := If[a, b /; c]; f[x_] := 3; DownValues[f]",
        "{HoldPattern[f[x_]] :> 3}",
      ),
      (
        "f[x_] := DynamicModule[{v = 2}, b /; c]; f[x_] := 3; DownValues[f]",
        "{HoldPattern[f[x_]] :> 3}",
      ),
    ] {
      clear_state();
      assert_eq!(interpret(code).unwrap(), expected, "{code}");
    }
  }
}

mod pattern_nodes {
  use super::*;

  // Patterns of one name can differ in their heads, defaults and tests.
  #[test]
  fn matches_wolframscript() {
    for (code, expected) in [
      (
        "f[g[x_:3]] := {x}; {f[g[]], f[g[4]], DownValues[f]}",
        "{{3}, {4}, {HoldPattern[f[g[x_:3]]] :> {x}}}",
      ),
      (
        "f[g[x_ : 3], h[x_]] := {x}; {f[g[], h[3]], f[g[4], h[4]], f[g[4], h[3]], DownValues[f]}",
        "{{3}, {4}, f[g[4], h[3]], {HoldPattern[f[g[x_:3], h[x_]]] :> {x}}}",
      ),
      (
        "f[g[x_], h[x_Integer]] := {x}; {f[g[1], h[1]], f[g[a], h[a]], DownValues[f]}",
        "{{1}, f[g[a], h[a]], {HoldPattern[f[g[x_], h[x_Integer]]] :> {x}}}",
      ),
      (
        "f[g[x_, x_Integer]] := {x}; {f[g[1, 1]], f[g[a, a]], DownValues[f]}",
        "{{1}, f[g[a, a]], {HoldPattern[f[g[x_, x_Integer]]] :> {x}}}",
      ),
      (
        "f[g[x_] + h[x_Integer]] := {x}; {f[g[1] + h[1]], f[g[a] + h[a]]}",
        "{{1}, f[g[a] + h[a]]}",
      ),
      (
        "f[x_ + x_] := {x}; {f[2 a], DownValues[f]}",
        "{{a}, {HoldPattern[f[2*(x_)]] :> {x}}}",
      ),
      (
        "f[_ + _] := 1; {f[a + b], DownValues[f]}",
        "{f[a + b], {HoldPattern[f[2*_]] :> 1}}",
      ),
      (
        "f[_Integer + _] := 1; {f[3 + b], f[a + b]}",
        "{1, f[a + b]}",
      ),
      (
        "f[a_. + b_. x_] := {a, b, x}; {f[3 + 2 z], f[z], f[3 + z]}",
        "{{2*z, 1, 3}, {0, 1, z}, {z, 1, 3}}",
      ),
      (
        "f[(a_. + b_. x_)^m_., x_] := {a, b, m}; {f[z, z], f[(1 + z)^2, z], f[1 + 3 z, z]}",
        "{{0, 1, 1}, {1, 1, 2}, {1, 3, 1}}",
      ),
      (
        "f[1/x_?NumberQ] := {x}; {f[1/a], f[1/3], f[2^(-1)], DownValues[f]}",
        "{f[a^(-1)], f[1/3], f[1/2], {HoldPattern[f[(x_)?NumberQ^(-1)]] :> {x}}}",
      ),
      (
        "f[g[x_?EvenQ]] := {x}; {f[g[2]], f[g[3]]}",
        "{{2}, f[g[3]]}",
      ),
      (
        "f[g[x_?EvenQ] + 1 + 1] := {x}; {f[2 + g[2]], f[2 + g[3]], DownValues[f]}",
        "{{2}, f[2 + g[3]], {HoldPattern[f[2 + g[(x_)?EvenQ]]] :> {x}}}",
      ),
      (
        "f[(x_?EvenQ)^2 y_] := {x, y}; {f[a^2 b], f[u 2^z], f[v[3]^2 w]}",
        "{f[a^2*b], f[2^z*u], f[w*v[3]^2]}",
      ),
      (
        "f[x_] := (b = 5; With[{v = x}, v /; v > 2]); f[x_] := no; {f[1], f[3]}",
        "{no, 3}",
      ),
      (
        "f[x_] := Module[{v = x}, With[{w = v}, w /; w > 2]]; f[x_] := no; {f[1], f[3]}",
        "{no, 3}",
      ),
      (
        "f[x_] := (d[x] /; x > 2) /; x < 5; f[x_] := no; {f[1], f[3], f[7]}",
        "{no, d[3], no}",
      ),
      (
        "f[x_] := With[{v = x}, v /; v > 2] /; x < 5; f[x_] := no /; x < 5; {f[1], f[3], f[7]}",
        "{no, 3, f[7]}",
      ),
    ] {
      clear_state();
      assert_eq!(interpret(code).unwrap(), expected, "{code}");
    }
  }
}

mod extended_definitions {
  use super::*;

  // `Language`ExtendedDefinition` and assigning what it lists.
  #[test]
  fn matches_wolframscript() {
    for (code, expected) in [
      (
        "Language`ExtendedFullDefinition[nodef]",
        "Language`DefinitionList[HoldForm[nodef] -> {OwnValues -> {}, SubValues -> {}, UpValues -> {}, DownValues -> {}, NValues -> {}, FormatValues -> {}, DefaultValues -> {}, Messages -> {}, Attributes -> {}}]",
      ),
      (
        "h := k; k = 2; Language`ExtendedFullDefinition[h]",
        "Language`DefinitionList[HoldForm[h] -> {OwnValues -> {HoldPattern[h] :> k}, SubValues -> {}, UpValues -> {}, DownValues -> {}, NValues -> {}, FormatValues -> {}, DefaultValues -> {}, Messages -> {}, Attributes -> {}}, HoldForm[k] -> {OwnValues -> HoldPattern[k] :> 2, SubValues -> {}, UpValues -> {}, DownValues -> {}, NValues -> {}, FormatValues -> {}, DefaultValues -> {}, Messages -> {}, Attributes -> {}}]",
      ),
      (
        "h[x_] := k[x]; k[x_] := 2; Language`ExtendedFullDefinition[h]",
        "Language`DefinitionList[HoldForm[h] -> {OwnValues -> {}, SubValues -> {}, UpValues -> {}, DownValues -> {HoldPattern[h[x_]] :> k[x]}, NValues -> {}, FormatValues -> {}, DefaultValues -> {}, Messages -> {}, Attributes -> {}}, HoldForm[k] -> {OwnValues -> {}, SubValues -> {}, UpValues -> {}, DownValues -> {HoldPattern[k[x_]] :> 2}, NValues -> {}, FormatValues -> {}, DefaultValues -> {}, Messages -> {}, Attributes -> {}}]",
      ),
      (
        "h[x_] := k[x]; k[x_] := 2; Language`ExtendedDefinition[h]",
        "Language`DefinitionList[HoldForm[h] -> {OwnValues -> {}, SubValues -> {}, UpValues -> {}, DownValues -> {HoldPattern[h[x_]] :> k[x]}, NValues -> {}, FormatValues -> {}, DefaultValues -> {}, Messages -> {}, Attributes -> {}}]",
      ),
      (
        "f = 3; Language`ExtendedDefinition[f]",
        "Language`DefinitionList[HoldForm[f] -> {OwnValues -> HoldPattern[f] :> 3, SubValues -> {}, UpValues -> {}, DownValues -> {}, NValues -> {}, FormatValues -> {}, DefaultValues -> {}, Messages -> {}, Attributes -> {}}]",
      ),
      (
        "f[1] = 2; Language`ExtendedFullDefinition[g] = Language`ExtendedFullDefinition[f] /. HoldPattern[f] -> g; {g[1], DownValues[g]}",
        "{2, {HoldPattern[g[1]] :> 2}}",
      ),
      (
        r#"Language`ExtendedFullDefinition["f"]"#,
        "Language`DefinitionList[]",
      ),
      (
        "f[1] = 2; Language`ExtendedFullDefinition[{f, f}]",
        "Language`DefinitionList[HoldForm[f] -> {OwnValues -> {}, SubValues -> {}, UpValues -> {}, DownValues -> {HoldPattern[f[1]] -> 2}, NValues -> {}, FormatValues -> {}, DefaultValues -> {}, Messages -> {}, Attributes -> {}}]",
      ),
      ("Attributes[Language`ExtendedFullDefinition]", "{HoldFirst}"),
      (
        "f[x_] := {x, 1}; Options[f] = {o -> 1}; d = Language`ExtendedDefinition[f]; ClearAll[f]; Language`ExtendedDefinition[f] = d; {f[2], Options[f]}",
        "{{2, 1}, {o -> 1}}",
      ),
      (
        "Default[a] = 1; DefaultValues[b] = {HoldPattern[Default[b]] -> 2}; {Default[a], Default[b]}",
        "{1, 2}",
      ),
      (
        "g /: zz[g] = 3; zz[1] = 2; DownValues[zz] = {}; {zz[g], zz[1]}",
        "{3, zz[1]}",
      ),
      (
        "g /: zz[g] = 3; zz[1] = 2; Clear[zz]; {zz[g], zz[1]}",
        "{3, zz[1]}",
      ),
      (
        "Options[a] = {x -> 1}; DefaultValues[b] = {HoldPattern[Options[b]] -> {y -> 2}}; {Options[a], Options[b]}",
        "{{x -> 1}, {y -> 2}}",
      ),
      (
        "g /: zz[g] = 3; zz[1] = 2; Block[{zz}, {zz[g], zz[1]}]",
        "{3, 2}",
      ),
      (
        "g /: zz[g] = 3; zz[1] = 2; Block[{g}, {zz[g], zz[1]}]",
        "{3, 2}",
      ),
      ("g /: zz[g] = 3; zz[x_] := 2; Block[{g}, zz[g]]; zz[g]", "3"),
      (
        "g /: zz[g] = 3; zz[x_] := 2; Block[{zz}, zz[g]]; {zz[g], zz[1]}",
        "{3, 2}",
      ),
      (
        "g /: zz[g] = 3; zz[x_] := 2; Block[{zz}, zz[1] = 7; zz[1]]; {zz[g], zz[1]}",
        "{3, 2}",
      ),
      (
        "h[x_] := k[x] + zz; First /@ List @@ Language`ExtendedFullDefinition[h]",
        "{HoldForm[h], HoldForm[k], HoldForm[zz]}",
      ),
      (
        "h[x_] := k[x] + zz; zz = 3; k[u_] := u + w; First /@ List @@ Language`ExtendedFullDefinition[h]",
        "{HoldForm[h], HoldForm[k], HoldForm[w], HoldForm[zz]}",
      ),
      (
        "h[x_] := Module[{v = 1}, v + x + zz]; First /@ List @@ Language`ExtendedFullDefinition[h]",
        "{HoldForm[h], HoldForm[zz]}",
      ),
      (
        "h[x_] := Sin[x]; First /@ List @@ Language`ExtendedFullDefinition[h]",
        "{HoldForm[h]}",
      ),
      (
        r#"h[x_] := "k"; k = 2; First /@ List @@ Language`ExtendedFullDefinition[h]"#,
        "{HoldForm[h]}",
      ),
      (
        "h /: g[h, k] := zz; First /@ List @@ Language`ExtendedFullDefinition[h]",
        "{HoldForm[h], HoldForm[g], HoldForm[k], HoldForm[zz]}",
      ),
      (
        "h[k] = 2; First /@ List @@ Language`ExtendedFullDefinition[h]",
        "{HoldForm[h], HoldForm[k]}",
      ),
      (
        "Options[h] = {o -> 1, p -> zz}; First /@ List @@ Language`ExtendedFullDefinition[h]",
        "{HoldForm[h], HoldForm[o], HoldForm[p], HoldForm[zz]}",
      ),
      (
        "h = 3; h[x_] := 3; First /@ List @@ Language`ExtendedFullDefinition[{h, k}]",
        "{HoldForm[h], HoldForm[k]}",
      ),
      (
        "h = {k, 3 + zz}; First /@ List @@ Language`ExtendedFullDefinition[h]",
        "{HoldForm[h], HoldForm[k], HoldForm[zz]}",
      ),
      (
        "First /@ List @@ Language`ExtendedFullDefinition[Sin]",
        "{}",
      ),
      (
        "Language`ExtendedDefinition[Sin]",
        "Language`DefinitionList[]",
      ),
      ("Language`ExtendedDefinition[{h, k}] // Length", "0"),
      (
        "Language`ExtendedDefinition[3]",
        "Language`DefinitionList[]",
      ),
    ] {
      clear_state();
      assert_eq!(interpret(code).unwrap(), expected, "{code}");
    }
  }
}

mod held_boxes {
  use super::*;

  // `Defer` leaves no trace in boxes, and a held `x^(1/2)` is a radical.
  #[test]
  fn matches_wolframscript() {
    for (code, expected) in [
      ("MakeBoxes[Defer[x + 1], StandardForm]", "RowBox[{x, +, 1}]"),
      ("ToBoxes[Defer[x + 1]]", "RowBox[{x, +, 1}]"),
      (
        "ToBoxes[Defer[q = Rt[b, 3]]]",
        "RowBox[{q, =, RowBox[{Rt, [, RowBox[{b, ,, 3}], ]}]}]",
      ),
      (
        "ToBoxes[Defer[b^(1/3)]]",
        "SuperscriptBox[b, RowBox[{1, /, 3}]]",
      ),
      ("ToBoxes[Defer[(b/a)^(1/2)]]", "SqrtBox[FractionBox[b, a]]"),
      (
        "ToBoxes[Defer[(b/a)^(1/2)], TraditionalForm]",
        "FormBox[SqrtBox[FractionBox[b, a]], TraditionalForm]",
      ),
      (
        "MakeBoxes[b^(1/3), StandardForm]",
        "SuperscriptBox[b, RowBox[{1, /, 3}]]",
      ),
      ("MakeBoxes[b^(1/2), StandardForm]", "SqrtBox[b]"),
      (
        "MakeBoxes[b^(-1/2), StandardForm]",
        "FractionBox[1, SqrtBox[b]]",
      ),
      (
        "MakeBoxes[b^(2/3), StandardForm]",
        "SuperscriptBox[b, RowBox[{2, /, 3}]]",
      ),
      ("ToBoxes[b^(2/3)]", "SuperscriptBox[b, RowBox[{2, /, 3}]]"),
      ("ToBoxes[HoldForm[b^(1/2)]]", "TagBox[SqrtBox[b], HoldForm]"),
      ("ToBoxes[Defer[1/2]]", "FractionBox[1, 2]"),
      ("MakeBoxes[1/2, StandardForm]", "FractionBox[1, 2]"),
      (
        "MakeBoxes[f[1/2, a/b], StandardForm]",
        "RowBox[{f, [, RowBox[{FractionBox[1, 2], ,, FractionBox[a, b]}], ]}]",
      ),
      (
        "MakeBoxes[(1 + x)^(3/4), StandardForm]",
        "SuperscriptBox[RowBox[{(, RowBox[{1, +, x}], )}], RowBox[{3, /, 4}]]",
      ),
      (
        "MakeBoxes[Defer[x, y], StandardForm]",
        "RowBox[{Defer, [, RowBox[{x, ,, y}], ]}]",
      ),
      (
        "MakeBoxes[HoldForm[x, y], StandardForm]",
        "RowBox[{HoldForm, [, RowBox[{x, ,, y}], ]}]",
      ),
      (
        "MakeBoxes[x^(a/b), StandardForm]",
        "SuperscriptBox[x, RowBox[{a, /, b}]]",
      ),
      (
        "MakeBoxes[b^(3/2), StandardForm]",
        "SuperscriptBox[b, RowBox[{3, /, 2}]]",
      ),
      (
        "MakeBoxes[b^(2/4), StandardForm]",
        "SuperscriptBox[b, RowBox[{2, /, 4}]]",
      ),
      (
        "MakeBoxes[a b^(-1/2), StandardForm]",
        "RowBox[{a,  , FractionBox[1, SqrtBox[b]]}]",
      ),
      (
        "MakeBoxes[a/b^(1/2), StandardForm]",
        "FractionBox[a, SqrtBox[b]]",
      ),
      ("MakeBoxes[b^(1/2), TraditionalForm]", "SqrtBox[b]"),
      (
        "MakeBoxes[b^(-1/2), TraditionalForm]",
        "FractionBox[1, SqrtBox[b]]",
      ),
      (
        "MakeBoxes[f[x]^(1/2) + 1, StandardForm]",
        "RowBox[{SqrtBox[RowBox[{f, [, x, ]}]], +, 1}]",
      ),
      (
        "MakeBoxes[x^(a/2), StandardForm]",
        "SuperscriptBox[x, RowBox[{a, /, 2}]]",
      ),
      (
        "MakeBoxes[(a + b)^(1/2), StandardForm]",
        "SqrtBox[RowBox[{a, +, b}]]",
      ),
      (
        "MakeBoxes[2 Defer[x + 1], StandardForm]",
        "RowBox[{2,  , RowBox[{(, RowBox[{x, +, 1}], )}]}]",
      ),
      (
        "MakeBoxes[Defer[x + 1]^2, StandardForm]",
        "SuperscriptBox[RowBox[{(, RowBox[{x, +, 1}], )}], 2]",
      ),
      (
        "MakeBoxes[2 HoldForm[x + 1], StandardForm]",
        "RowBox[{2,  , RowBox[{(, TagBox[RowBox[{x, +, 1}], HoldForm], )}]}]",
      ),
      (
        "MakeBoxes[HoldForm[x + 1]^2, StandardForm]",
        "SuperscriptBox[RowBox[{(, TagBox[RowBox[{x, +, 1}], HoldForm], )}], 2]",
      ),
      ("ToString[2 Defer[x + 1]]", "2 Defer[x + 1]"),
      (
        "ToString[Defer[x + 1]^2]",
        r#"            2
Defer[x + 1]"#,
      ),
      ("ToString[Defer[1 + 1], InputForm]", "Defer[1 + 1]"),
      ("ToString[Defer[1 + 1], TeXForm]", "1+1"),
    ] {
      clear_state();
      assert_eq!(interpret(code).unwrap(), expected, "{code}");
    }
  }
}

mod clearing {
  use super::*;

  // `Clear`, `ClearAll` and `Remove`.
  #[test]
  fn matches_wolframscript() {
    for (code, expected) in [
      (r#"raf = 1; Remove["raf"]; Names["raf"]"#, "{}"),
      (r#"raa = 1; rab = 2; Remove["ra*"]; Names["ra*"]"#, "{}"),
      (
        r#"re = 1; rg = 2; Remove[re, "rg"]; Names["r" ~~ ("e" | "g")]"#,
        "{}",
      ),
      (r#"ri = 1; Remove[Evaluate["ri"]]; ValueQ[ri]"#, "False"),
      ("ca = 1; cb = 2; Clear[{ca, cb}]; {ca, cb}", "{ca, cb}"),
      (
        r#"Begin["Ck`"]; gx = 1; gy = 2; End[]; Clear["Ck`*"]; {Ck`gx, Ck`gy}"#,
        "{Ck`gx, Ck`gy}",
      ),
      (
        r#"Begin["Cl`"]; gx = 1; End[]; ClearAll["Cl`gx"]; Cl`gx"#,
        "Cl`gx",
      ),
      (
        r#"Begin["Cm`"]; gx = 1; Begin["`P`"]; gz = 3; End[]; End[]; Clear["Cm`*"]; {Cm`gx, Cm`P`gz}"#,
        "{Cm`gx, Cm`P`gz}",
      ),
    ] {
      clear_state();
      assert_eq!(interpret(code).unwrap(), expected, "{code}");
    }
  }
}

mod saved_files {
  use super::*;

  /// An empty directory of this test's own.
  fn directory(test: &str) -> std::path::PathBuf {
    let dir = std::env::temp_dir()
      .join(format!("woxi-saved-files-{test}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
  }

  fn run(code: &str) -> String {
    interpret(code).unwrap()
  }

  /// Definitions of every kind, and what to ask to see if they are there.
  const DEFINE: &str = r#"
    f[(a_. + b_.*x_)^m_, x_Symbol] := m /; FreeQ[{a, b}, x];
    f[1] = {1/3, 2.5, 10^30, 1.25`20, 2 + 3 I, "a\"\[Alpha]", <|"k" -> v|>};
    f[d_ + d_. g[x_], h_:3] := With[{q = x}, q /; q > 2];
    f[x_List?VectorQ] := Module[{s = 0}, Do[s += i, {i, x}]; s];
    f[1][x_] := #1 + x &;
    own = 5; delayed := own + 1;
    guarded /; own > 4 := "yes";
    up /: outer[up, x_] := {x};
    N[f] = 2.5;
    Format[f[7]] := "seven";
    Options[f] = {opt -> 1, "o2" :> own};
    Default[f] = 4;
    f::usage = "f does things";
    SetAttributes[f, {HoldRest, Listable}];"#;
  const ASK: &str = r#"
    ToString[{f[(1 + 2 y)^3, y], f[1], f[5 + 5 g[4]], f[{1, 2, 3}],
      f[1][2][3], own, delayed, guarded, outer[up, 2], outer[1, 2], N[f],
      ToString[f[7]], Options[f], Default[f], f::usage, Attributes[f],
      DownValues[f], SubValues[f], UpValues[up], FormatValues[f]}, InputForm]"#;

  fn round_trip(test: &str, command: &str) {
    let file = directory(test).join("state");
    clear_state();
    run(DEFINE);
    let before = run(ASK);
    run(&format!(
      "{command}[{:?}, {{f, own, delayed, guarded, up}}]",
      file.display()
    ));
    clear_state();
    assert_ne!(run(ASK), before);
    clear_state();
    run(&format!("Get[{:?}]", file.display()));
    assert_eq!(run(ASK), before);
  }

  #[test]
  fn save_round_trip() {
    round_trip("save", "Save");
  }

  #[test]
  fn dump_save_round_trip() {
    round_trip("dump", "DumpSave");
  }

  #[test]
  fn save_writes_what_was_given() {
    clear_state();
    let file = directory("text").join("f.m");
    run(&format!(
      "f[(a_. + b_.*x_)^m_, x_Symbol] := m /; FreeQ[{{a, b}}, x]; \
       Save[{:?}, f]",
      file.display()
    ));
    assert_eq!(
      std::fs::read_to_string(&file).unwrap().trim(),
      "f[((a_.) + (b_.)*(x_))^(m_), x_Symbol] := m /; FreeQ[{a, b}, x]"
    );
  }

  #[test]
  fn dump_save_of_a_context() {
    let file = directory("context").join("pkg.mx");
    clear_state();
    run(&format!(
      "BeginPackage[\"Pkg`\"];\npub::usage = \"p\";\n\
       Begin[\"`Private`\"];\npub[x_] := priv[x] + 1;\n\
       priv[x_] := x^2;\nEnd[];\nEndPackage[];\n\
       DumpSave[{:?}, \"Pkg`\"]",
      file.display()
    ));
    clear_state();
    assert_eq!(
      run(&format!(
        "Get[{:?}];\n{{pub[3], Names[\"Pkg`*\"]}}",
        file.display()
      )),
      "{10, {pub}}"
    );
  }

  #[test]
  fn get_merges_with_present_definitions() {
    let file = directory("merge").join("f.mx");
    clear_state();
    run(&format!(
      "f[x_Integer] := \"saved\"; f[1] = \"one\"; DumpSave[{:?}, f]",
      file.display()
    ));
    clear_state();
    assert_eq!(
      run(&format!(
        "f[x_] := \"any\"; f[x_Integer] := \"old\"; Get[{:?}]; \
         {{f[1], f[2], f[a]}}",
        file.display()
      )),
      "{one, saved, any}"
    );
  }

  #[test]
  fn unreadable_dump_files() {
    let file = directory("corrupted").join("f.mx");
    clear_state();
    run(&format!("f[x_] := x^2; DumpSave[{:?}, f]", file.display()));
    let saved = std::fs::read(&file).unwrap();
    for cut in 0..saved.len() {
      clear_state();
      let mut damaged = saved.clone();
      damaged[cut] ^= 0x55;
      std::fs::write(&file, &damaged).unwrap();
      let _ = interpret(&format!("Quiet[Get[{:?}]]", file.display()));
      assert_ne!(run("f[3]"), "", "{cut}");
      std::fs::write(&file, &saved[..cut]).unwrap();
      let _ = interpret(&format!("Quiet[Get[{:?}]]", file.display()));
    }
    let mut damaged = saved.clone();
    *damaged.last_mut().unwrap() ^= 1;
    std::fs::write(&file, &damaged).unwrap();
    clear_state();
    let result =
      interpret_with_stdout(&format!("{{Get[{:?}], f[3]}}", file.display()))
        .unwrap();
    assert_eq!(result.result, "{Null, f[3]}");
    assert!(
      result.warnings.iter().any(|w| w.contains("DumpGet::bgcor")),
      "{:?}",
      result.warnings
    );
  }

  /// Expect `context` to load the files in the order of `files` (below
  /// `dir`) when the earlier ones are missing, and no other one of `unused`.
  fn loads_in_order(
    dir: &std::path::Path,
    register: &str,
    context: &str,
    files: &[&str],
    unused: &[&str],
  ) {
    for file in files.iter().chain(unused) {
      let path = dir.join(file);
      std::fs::create_dir_all(path.parent().unwrap()).unwrap();
      std::fs::write(path, format!("found = \"{file}\"")).unwrap();
    }
    for file in files {
      clear_state();
      assert_eq!(
        run(&format!("{register}; Get[\"{context}\"]; found")),
        *file,
        "{context}"
      );
      std::fs::remove_file(dir.join(file)).unwrap();
    }
    clear_state();
    assert_eq!(
      run(&format!("{register}; Quiet[Get[\"{context}\"]]")),
      "$Failed"
    );
  }

  // The orders below were read off wolframscript's `FindFile`.
  #[test]
  fn package_files_on_the_path() {
    let dir = directory("path");
    loads_in_order(
      &dir,
      &format!("AppendTo[$Path, {:?}]", dir.display()),
      "Foo`",
      &[
        "Foo.wl",
        "Foo.m",
        "Foo/Kernel/init.wl",
        "Foo/Kernel/init.m",
        "Foo/init.wl",
        "Foo/init.m",
      ],
      &[],
    );
  }

  #[test]
  fn package_files_of_a_paclet() {
    let dir = directory("paclet");
    for (i, (root, declared, context, files, unused)) in [
      (
        ".",
        "Foo`",
        "Foo`",
        &[
          "Kernel/init.wl",
          "init.wl",
          "Kernel/init.m",
          "init.m",
          "Foo.wl",
          "Foo.m",
          "Foo/Foo.m",
          "Foo/Foo.wl",
        ][..],
        &["Kernel/Foo.wl", "Foo/init.m", "Foo/Kernel/init.m"][..],
      ),
      (
        "Kernel",
        "Foo`",
        "Foo`",
        &[
          "Kernel/init.wl",
          "Kernel/Kernel/init.m",
          "Kernel/init.m",
          "Kernel/Foo.m",
          "Kernel/Foo/Foo.wl",
        ],
        &["init.wl", "Foo.wl"],
      ),
      (
        ".",
        "Foo`",
        "Foo`Sub`Leaf`",
        &[
          "Foo/Sub/Leaf.wl",
          "Sub/Leaf.wl",
          "Sub/Leaf.m",
          "Leaf.wl",
          "Leaf/Leaf.m",
        ],
        &["init.m", "Kernel/init.m", "Sub.wl", "Sub/Leaf/init.m"],
      ),
      (
        ".",
        "Foo`Sub`",
        "Foo`Leaf`",
        &[],
        &["Leaf.wl", "Foo/Leaf.wl"],
      ),
    ]
    .into_iter()
    .enumerate()
    {
      let paclet = dir.join(i.to_string());
      std::fs::create_dir_all(&paclet).unwrap();
      std::fs::write(
        paclet.join("PacletInfo.m"),
        format!(
          "Paclet[Name -> \"Foo\", Version -> \"1.0\", Extensions -> \
           {{{{\"Kernel\", Root -> \"{root}\", Context -> \"{declared}\"}}}}]"
        ),
      )
      .unwrap();
      loads_in_order(
        &paclet,
        &format!("PacletDirectoryLoad[{:?}]", paclet.display()),
        context,
        files,
        unused,
      );
    }
  }

  // How Rubi caches itself: the package saves its state on the first load.
  #[test]
  fn package_that_dumps_itself() {
    let dir = directory("cache");
    std::fs::create_dir_all(dir.join("Kernel")).unwrap();
    std::fs::write(
      dir.join("PacletInfo.m"),
      "Paclet[Name -> \"Foo\", Version -> \"1.0\", Extensions -> \
       {{\"Kernel\", Root -> \".\", Context -> \"Foo`\"}}]",
    )
    .unwrap();
    std::fs::write(
      dir.join("Foo.m"),
      "BeginPackage[\"Foo`\"];\nfoo::usage = \"f\";\nBegin[\"`Private`\"];\n\
       foo[(a_. + b_.*x_)^m_, x_Symbol] := m /; FreeQ[{a, b}, x];\n\
       End[];\nEndPackage[];\nPrint[\"from source\"];",
    )
    .unwrap();
    std::fs::write(
      dir.join("Kernel").join("init.m"),
      "Foo`Private`$file = FileNameJoin[{DirectoryName[\
       System`Private`$InputFileName], \"Foo.mx\"}];\n\
       If[FileExistsQ[Foo`Private`$file],\n\
       Quiet@ClearAll[\"Foo`*\"]; Get[Foo`Private`$file],\n\
       Get[\"Foo`Foo`\"]; DumpSave[Foo`Private`$file, \"Foo`\"]];",
    )
    .unwrap();
    for printed in ["from source\n", ""] {
      clear_state();
      let result = interpret_with_stdout(&format!(
        "PacletDirectoryLoad[{:?}];\nNeeds[\"Foo`\"];\n\
         {{foo[(1 + 2 y)^3, y], foo[Sin[y], y], foo::usage}}",
        dir.display()
      ))
      .unwrap();
      assert_eq!(result.stdout, printed);
      assert_eq!(result.result, "{3, foo[Sin[y], y], f}");
    }
  }
}

mod tagged_values {
  use super::*;

  // `f /: N[f] = …` and the like belong to `f` and are no up values.
  #[test]
  fn matches_wolframscript() {
    for (code, expected) in [
      (
        "f /: N[f] = 2.5; {N[f], NValues[f], UpValues[f], DownValues[N]}",
        "{2.5, {HoldPattern[N[f, {MachinePrecision, MachinePrecision}]] :> 2.5}, {}, {}}",
      ),
      (
        "f /: N[f, {MachinePrecision, MachinePrecision}] = 2.5; {N[f], NValues[f]}",
        "{2.5, {HoldPattern[N[f, {MachinePrecision, MachinePrecision}]] :> 2.5}}",
      ),
      (
        "f /: N[f[x_]] := x; {N[f[2]], NValues[f]}",
        "{2., {HoldPattern[N[f[x_], {MachinePrecision, MachinePrecision}]] :> x}}",
      ),
      (
        "f /: N[f[x_], 20] = x; {N[f[2], 20], NValues[f]}",
        "{2.`20., {HoldPattern[N[f[x_], {20., Infinity}]] :> x}}",
      ),
      (
        "N[f] ^= 2.5; {N[f], NValues[f], UpValues[f]}",
        "{2.5, {HoldPattern[N[f, {MachinePrecision, MachinePrecision}]] :> 2.5}, {}}",
      ),
      (
        "N[f[x_]] ^:= x; {N[f[2]], NValues[f], UpValues[f]}",
        "{2., {HoldPattern[N[f[x_], {MachinePrecision, MachinePrecision}]] :> x}, {}}",
      ),
      ("Default[f] = 4; ClearAll[f]; Default[f]", "Default[f]"),
      (
        "Default[f, 2] = 4; ClearAll[f]; Default[f, 2]",
        "Default[f, 2]",
      ),
      ("Default[f] = 4; Block[{f}, Default[f]]", "4"),
      (
        "f /: Default[f] = 4; {Default[f], DefaultValues[f], UpValues[f]}",
        "{4, {HoldPattern[Default[f]] :> 4}, {}}",
      ),
      (
        "f /: Options[f] = {a -> 1}; {Options[f], UpValues[f]}",
        "{{a -> 1}, {}}",
      ),
      (
        r#"f /: f::u = "t"; {f::u, UpValues[f], Length[Messages[f]]}"#,
        "{t, {}, 1}",
      ),
      (
        "f /: Attributes[f] = {Listable}; {Attributes[f], UpValues[f]}",
        "{{Listable}, {}}",
      ),
    ] {
      clear_state();
      assert_eq!(interpret(code).unwrap(), expected, "{code}");
    }
  }
}

mod qualified_patterns {
  use super::*;

  // Pattern names may have a context.
  #[test]
  fn matches_wolframscript() {
    for (code, expected) in [
      (
        "FullForm[HoldPattern[Pk`a_.]]",
        "FullForm[HoldPattern[Pk`a_.]]",
      ),
      (
        "FullForm[HoldPattern[Pk`a_]]",
        "FullForm[HoldPattern[Pk`a_]]",
      ),
      (
        "FullForm[HoldPattern[Pk`P`a_Integer]]",
        "FullForm[HoldPattern[Pk`P`a_Integer]]",
      ),
      (
        "FullForm[HoldPattern[Pk`a_:3]]",
        "FullForm[HoldPattern[Pk`a_:3]]",
      ),
      (
        "FullForm[HoldPattern[(Pk`a_.) + x_]]",
        "FullForm[HoldPattern[(Pk`a_.) + (x_)]]",
      ),
      (
        "FullForm[HoldPattern[Pk`a_.*Pk`x_]]",
        "FullForm[HoldPattern[(Pk`a_.)*(Pk`x_)]]",
      ),
      (
        "FullForm[HoldPattern[Pk`a_.x]]",
        "FullForm[HoldPattern[(Pk`a_.)*x]]",
      ),
      (
        "FullForm[HoldPattern[a_.x]]",
        "FullForm[HoldPattern[(a_.)*x]]",
      ),
      (
        "FullForm[HoldPattern[(Pk`a_. + Pk`b_.*(Pk`x_))^(Pk`m_)]]",
        "FullForm[HoldPattern[((Pk`a_.) + (Pk`b_.)*(Pk`x_))^(Pk`m_)]]",
      ),
      (
        "FullForm[HoldPattern[Pk`a_Pk`h]]",
        "FullForm[HoldPattern[Pk`a_Pk`h]]",
      ),
      (
        "FullForm[HoldPattern[Pk`a_?NumberQ]]",
        "FullForm[HoldPattern[(Pk`a_)?NumberQ]]",
      ),
      (
        "FullForm[HoldPattern[Pk`a_Integer?EvenQ]]",
        "FullForm[HoldPattern[(Pk`a_Integer)?EvenQ]]",
      ),
      (
        "FullForm[HoldPattern[Pk`a___]]",
        "FullForm[HoldPattern[Pk`a___]]",
      ),
      (
        "FullForm[HoldPattern[Pk`a_Integer:3]]",
        "FullForm[HoldPattern[Pk`a_Integer:3]]",
      ),
      (
        "Pk`f[Pk`a_., Pk`b_] := {Pk`a}; DownValues[Pk`f]",
        "{HoldPattern[Pk`f[Pk`a_., Pk`b_]] :> {Pk`a}}",
      ),
      (
        r#"Format[h[x_]] := "H"; s = FormatValues[h]; ClearAll[h]; FormatValues[h] = s; FormatValues[h]"#,
        "{HoldPattern[MakeBoxes[h[x_], FormatType_]] :> Format[H, FormatType], HoldPattern[h[x_]] :> H}",
      ),
      ("FullForm[HoldPattern[`a_.]]", "FullForm[HoldPattern[a_.]]"),
      (
        "{HoldPattern[Pk`a : 3], Hold[Pk`a : _Integer]}",
        "{HoldPattern[Pk`a:3], Hold[Pk`a_Integer]}",
      ),
      ("Pk`a_ :> Pk`a", "Pk`a_ :> Pk`a"),
      (r#"StringCases["abc", Pk`a_ ~~ "c" :> Pk`a]"#, "{b}"),
    ] {
      clear_state();
      assert_eq!(interpret(code).unwrap(), expected, "{code}");
    }
  }
}

mod box_definitions {
  use super::*;

  // `h /: MakeBoxes[h[x_], form_] := …` is a format value of `h`.
  #[test]
  fn matches_wolframscript() {
    for (code, expected) in [
      (
        r#"h /: MakeBoxes[h[x_], StandardForm] := "H"; {FormatValues[h], UpValues[h], MakeBoxes[h[1], StandardForm]}"#,
        "{{HoldPattern[MakeBoxes[h[x_], StandardForm]] :> H}, {}, H}",
      ),
      (
        r#"h /: MakeBoxes[h[x_], f_] := RowBox[{"H", MakeBoxes[x, f]}]; {FormatValues[h], UpValues[h], MakeBoxes[h[1], StandardForm]}"#,
        "{{HoldPattern[MakeBoxes[h[x_], f_]] :> RowBox[{H, MakeBoxes[x, f]}]}, {}, RowBox[{H, 1}]}",
      ),
      (
        r#"h /: MakeBoxes[h[x_], StandardForm] := "H"; ToString[Definition[h], InputForm]"#,
        r#"h /: MakeBoxes[h[x_], StandardForm] := "H""#,
      ),
      (
        r#"FormatValues[h] = {HoldPattern[MakeBoxes[h[x_], StandardForm]] :> "H"}; {FormatValues[h], MakeBoxes[h[1], StandardForm]}"#,
        "{{HoldPattern[MakeBoxes[h[x_], StandardForm]] :> H}, H}",
      ),
      (
        r#"h /: MakeBoxes[h[x_], StandardForm] := "H"; s = FormatValues[h]; ClearAll[h]; FormatValues[h] = s; {FormatValues[h], MakeBoxes[h[1], StandardForm]}"#,
        "{{HoldPattern[MakeBoxes[h[x_], StandardForm]] :> H}, H}",
      ),
      (
        r#"h /: MakeBoxes[h[x_], f_] := RowBox[{"H", MakeBoxes[x, f]}]; ToBoxes[h[1]]"#,
        "RowBox[{H, 1}]",
      ),
      (
        r#"h /: MakeBoxes[h[x_], f_] := RowBox[{"H", MakeBoxes[x, f]}]; ToBoxes[{h[1], a + h[2]}]"#,
        "RowBox[{{, RowBox[{RowBox[{H, 1}], ,, RowBox[{a, +, RowBox[{H, 2}]}]}], }}]",
      ),
      (
        r#"h /: MakeBoxes[h[x_], f : StandardForm | TraditionalForm] := RowBox[{"H", MakeBoxes[x, f]}]; {ToBoxes[h[1]], ToBoxes[h[1], TraditionalForm], ToString[h[1]]}"#,
        "{RowBox[{H, 1}], FormBox[RowBox[{H, 1}], TraditionalForm], h[1]}",
      ),
      (
        r#"h /: MakeBoxes[h[x_] /; x > 1, f_] := "big"; {ToBoxes[h[1]], ToBoxes[h[2]]}"#,
        "{RowBox[{h, [, 1, ]}], big}",
      ),
      (
        r#"h /: MakeBoxes[h[x_], f_] /; x > 1 := "big"; {ToBoxes[h[1]], ToBoxes[h[2]], FormatValues[h]}"#,
        "{RowBox[{h, [, 1, ]}], big, {HoldPattern[MakeBoxes[h[x_], f_] /; x > 1] :> big}}",
      ),
      (
        r#"MakeBoxes[h[x_], f_] ^:= "up"; {ToBoxes[h[1]], FormatValues[h], UpValues[h]}"#,
        "{up, {HoldPattern[MakeBoxes[h[x_], f_]] :> up}, {}}",
      ),
      (
        r#"h /: MakeBoxes[h[x_], f_] := "any"; h /: MakeBoxes[h[1], f_] := "one"; {ToBoxes[h[1]], ToBoxes[h[2]], FormatValues[h]}"#,
        "{one, any, {HoldPattern[MakeBoxes[h[1], f_]] :> one, HoldPattern[MakeBoxes[h[x_], f_]] :> any}}",
      ),
      (
        r#"h /: MakeBoxes[h[x_], f_] := "up"; MakeBoxes[h[x_], f_] := "down"; ToBoxes[h[1]]"#,
        "up",
      ),
      (
        r#"h /: MakeBoxes[h[x_], f_] := "up"; Definition[h]"#,
        "MakeBoxes[h[x_], f_] ^:= up",
      ),
      (
        r#"h /: MakeBoxes[h[x_][y_], f_] := "sub"; {ToBoxes[h[1][2]], FormatValues[h]}"#,
        "{sub, {HoldPattern[MakeBoxes[h[x_][y_], f_]] :> sub}}",
      ),
      (
        r#"MakeBoxes[h[x_], f_] := "d"; {ToBoxes[h[1]], ToBoxes[h[1] + a, TraditionalForm], ToBoxes[h[1]/b], ToBoxes[h[1]^2], ToBoxes[Sqrt[h[1]]], ToBoxes[Subscript[h[1], 2]]}"#,
        "{d, FormBox[RowBox[{a, +, d}], TraditionalForm], FractionBox[d, b], SuperscriptBox[d, 2], SqrtBox[d], SubscriptBox[d, 2]}",
      ),
      (
        r#"h /: MakeBoxes[h[x_], f_] := "d"; {ToBoxes[k[h[1]]], ToBoxes[{{h[1]}}], ToBoxes[-h[1]], ToBoxes[2 h[1]], ToBoxes[a -> h[1]]}"#,
        "{RowBox[{k, [, d, ]}], RowBox[{{, RowBox[{{, d, }}], }}], RowBox[{-, d}], RowBox[{2,  , d}], RowBox[{a, , d}]}",
      ),
      (
        "h /: MakeBoxes[h[x_], f_] := MakeBoxes[{x}, f]; {ToBoxes[h[1]], ToBoxes[h[h[1]]], ToBoxes[h[1], TraditionalForm]}",
        "{RowBox[{{, 1, }}], RowBox[{{, RowBox[{{, 1, }}], }}], FormBox[RowBox[{{, 1, }}], TraditionalForm]}",
      ),
      (
        r#"h /: MakeBoxes[h, f_] := "sym"; {ToBoxes[h], ToBoxes[h + 1], ToBoxes[h^2]}"#,
        "{sym, RowBox[{1, +, sym}], SuperscriptBox[sym, 2]}",
      ),
      (
        r#"h /: MakeBoxes[x : h[_], f_] := InterpretationBox["i", x]; ToBoxes[h[1]]"#,
        "InterpretationBox[i, h[1]]",
      ),
      (
        r#"h /: MakeBoxes[h[x_] /; x > 1, f_] := "big"; {ToBoxes[h[1]], ToBoxes[h[2]]}"#,
        "{RowBox[{h, [, 1, ]}], big}",
      ),
      (
        r#"h /: MakeBoxes[h[x_], f_] := "up"; ToString[Definition[h], InputForm]"#,
        r#"MakeBoxes[h[x_], f_] ^:= "up""#,
      ),
      (
        r#"h /: MakeBoxes[h[x_], StandardForm] := "up"; ToString[Definition[h], InputForm]"#,
        r#"h /: MakeBoxes[h[x_], StandardForm] := "up""#,
      ),
    ] {
      clear_state();
      assert_eq!(interpret(code).unwrap(), expected, "{code}");
    }
  }
}

mod up_value_order {
  use super::*;

  // The more specific up value comes first, and any before DownValues.
  #[test]
  fn matches_wolframscript() {
    for (code, expected) in [
      (
        r#"h /: k[h[x_], f_] := "any"; h /: k[h[1], f_] := "one"; {k[h[1], 2], k[h[2], 2], UpValues[h]}"#,
        "{one, any, {HoldPattern[k[h[1], f_]] :> one, HoldPattern[k[h[x_], f_]] :> any}}",
      ),
      (
        r#"h /: k[h[x_]] := "any"; h /: k[h[1]] := "one"; {k[h[1]], k[h[2]], UpValues[h]}"#,
        "{one, any, {HoldPattern[k[h[1]]] :> one, HoldPattern[k[h[x_]]] :> any}}",
      ),
      (
        r#"h /: k[h[x_], f_] := "up"; k[h[x_], f_] := "down"; k[h[1], 2]"#,
        "up",
      ),
      (
        r#"h /: k[h[x_], f_] := "up"; k[h[1], 2] := "down"; k[h[1], 2]"#,
        "up",
      ),
      (
        r#"h /: k[h[x_], f_] := "up"; k[h[1], 2] = "down"; k[h[1], 2]"#,
        "up",
      ),
      (
        r#"h /: k[h[x_], f_] := "any"; h /: k[h[x_Integer], f_] := "int"; h /: k[h[1], f_] := "one"; {k[h[1], 2], k[h[2], 2], k[h[a], 2], UpValues[h]}"#,
        "{one, int, any, {HoldPattern[k[h[1], f_]] :> one, HoldPattern[k[h[x_Integer], f_]] :> int, HoldPattern[k[h[x_], f_]] :> any}}",
      ),
      (
        r#"k[h[x_], f_] := "any"; k[h[1], f_] := "one"; {k[h[1], 2], k[h[2], 2], DownValues[k]}"#,
        "{one, any, {HoldPattern[k[h[1], f_]] :> one, HoldPattern[k[h[x_], f_]] :> any}}",
      ),
      (
        "b /: k[a, b] = 2; a /: k[a, b] = 1; {k[a, b], UpValues[a], UpValues[b]}",
        "{1, {HoldPattern[k[a, b]] :> 1}, {HoldPattern[k[a, b]] :> 2}}",
      ),
    ] {
      clear_state();
      assert_eq!(interpret(code).unwrap(), expected, "{code}");
    }
  }
}
