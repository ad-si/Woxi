use super::*;

// Expectations are the InputForm of wolframscript.
fn check(cases: &[(&str, &str)]) {
  for (code, expected) in cases {
    let input_form = format!("ToString[{code}, InputForm]");
    assert_eq!(interpret(&input_form).unwrap(), *expected, "{code}");
  }
}

fn check_messages(cases: &[(&str, &str)]) {
  for (code, message) in cases {
    clear_state();
    interpret(code).unwrap();
    let messages = woxi::get_captured_messages_raw();
    assert!(
      messages.iter().any(|m| m.contains(message)),
      "{code}: {messages:?}"
    );
  }
}

#[test]
fn sequence_functions() {
  check(&[
    ("SequenceCases[{1,2,3},_List]", "{{1, 2, 3}}"),
    ("SequenceCases[{1,2,a,3,4},{__Integer}]", "{{1, 2}, {3, 4}}"),
    (
      "SequenceCases[{1,2,a,3,4},x:{__Integer}:>Total[x]]",
      "{3, 7}",
    ),
    ("SequenceCases[{1,2,3},x_->f[x]]", "{f[{1, 2, 3}]}"),
    ("SequenceCases[{1,2,3},x_?(Length[#]==2&)]", "{{1, 2}}"),
    ("SequenceCases[{1,2,3,4},{_}|{_,_}]", "{{1, 2}, {3, 4}}"),
    ("SequenceCases[{1,2,3,4},{1,2}|{3}]", "{{1, 2}, {3}}"),
    ("SequenceCases[{1,2,3,4},x:{_,_}/;Total[x]>3]", "{{2, 3}}"),
    ("SequenceCases[{1,2,3},Except[{_,_,_}]]", "{{1, 2}, {3}}"),
    (
      "SequenceCases[{1,2,3},_List,Overlaps->True]",
      "{{1, 2, 3}, {2, 3}, {3}, {}}",
    ),
    (
      "SequenceCases[{1,2,3},_List,Overlaps->All]",
      "{{1, 2, 3}, {1, 2}, {1}, {}, {2, 3}, {2}, {}, {3}, {}, {}}",
    ),
    ("SequenceCases[{},_List]", "{{}}"),
    ("SequenceCases[{1,2},_Integer]", "{}"),
    ("SequenceCases[{1,2},f[x_]]", "{}"),
    ("SequenceCases[{1,2},{x_,y_}->x+y]", "{3}"),
    ("SequenceCount[{1,2,3},_List]", "1"),
    ("SequenceCount[{1,2,a,3},{__Integer}]", "2"),
    (
      "SequencePosition[{1,2,3},_List]",
      "{{1, 3}, {2, 3}, {3, 3}, {4, 3}}",
    ),
    (
      "SequencePosition[{1,2,a,3},{__Integer}]",
      "{{1, 2}, {2, 2}, {4, 4}}",
    ),
    ("SequenceSplit[{1,2,a,3},{_Symbol}]", "{{1, 2}, {3}}"),
    ("SequenceSplit[{1,2,a,3},x_]", "{}"),
    (
      "SequenceReplace[{1,2,a,3},x:{__Integer}:>Total[x]]",
      "{3, a, 3}",
    ),
    ("SequenceReplace[{1,2,3},x_->1]", "{1}"),
    ("SequenceReplace[{1,2,3},_Integer->1]", "{1, 2, 3}"),
    ("SequenceCases[{1,2},{1}|{2}]", "{{1}, {2}}"),
    (
      "SequenceCases[{1,2},{___},Overlaps->True]",
      "{{1, 2}, {2}, {}}",
    ),
    (
      "SequenceCases[{1,2},{___},Overlaps->All]",
      "{{1, 2}, {1}, {}, {2}, {}, {}}",
    ),
    ("SequenceCases[{1,2},{___}]", "{{1, 2}}"),
    ("SequenceCases[{1,2,a,3},{___Integer}]", "{{1, 2}, {3}}"),
    (
      "SequenceCases[{1,2,a,3},{___Integer},Overlaps->True]",
      "{{1, 2}, {2}, {}, {3}, {}}",
    ),
    ("SequenceCases[{a,b},{___Integer}]", "{{}, {}, {}}"),
    ("SequenceCases[{a,b},{}]", "{}"),
    ("SequenceCases[{a,b},{}|{b}]", "{{}, {b}}"),
    ("SequenceCases[{},{___}]", "{{}}"),
    ("SequenceCases[{},{}]", "{}"),
    ("SequenceCount[{a,b},{___Integer}]", "3"),
    ("SequenceCount[{a,b},{}]", "0"),
    (
      "SequencePosition[{a,b},{___Integer}]",
      "{{1, 0}, {2, 1}, {3, 2}}",
    ),
    ("SequencePosition[{a,b},{}]", "{}"),
    ("SequencePosition[{a,b},{___}]", "{{1, 2}, {2, 2}, {3, 2}}"),
    ("SequencePosition[{a,b},{___},Overlaps->False]", "{{1, 2}}"),
    ("SequencePosition[{a,b,c},{_,_}]", "{{1, 2}, {2, 3}}"),
    ("SequencePosition[{a,b,c},{_,_},1]", "{{1, 2}}"),
    (
      "SequencePosition[{a,b,c},{__},Overlaps->All]",
      "{{1, 3}, {1, 2}, {1, 1}, {2, 3}, {2, 2}, {3, 3}}",
    ),
    ("SequenceSplit[{a,b},{___Integer}]", "{{a}, {b}}"),
    ("SequenceSplit[{a,1,b},{___Integer}]", "{{a}, {b}}"),
    ("SequenceSplit[{a,1,b},{}]", "{{a, 1, b}}"),
    ("SequenceSplit[{a,1,b},{_Integer}]", "{{a}, {b}}"),
    ("SequenceSplit[{1,a,1},{_Integer}]", "{{a}}"),
    (
      "SequenceSplit[{1,a,1,1,b},{_Integer}->x]",
      "{x, {a}, x, x, {b}}",
    ),
    (
      "SequenceSplit[{1,a,1,b,1,c},{_Integer},2]",
      "{{a}, {b, 1, c}}",
    ),
    (
      "SequenceSplit[{1,a,2,b},{{1}->x,{2}->y}]",
      "{x, {a}, y, {b}}",
    ),
    ("SequenceReplace[{a,1,b},{___Integer}->x]", "{a, x, b}"),
    ("SequenceReplace[{a,1,b},{}->x]", "{a, 1, b}"),
    ("SequenceReplace[{a,1,b,1},{1}->x,1]", "{a, x, b, 1}"),
    ("SequenceReplace[{a,1,b,1},{{1}->x,{a}->y}]", "{y, x, b, x}"),
    (
      "SequenceReplace[{a,1,b},{1}->Sequence[p,q]]",
      "{a, p, q, b}",
    ),
    ("SequenceReplace[{1,2,3,4},{x_,y_}/;x<y:>x+y]", "{3, 7}"),
    ("SequenceCases[{1,2,3,4},{x_,y_}/;x>1:>x+y]", "{5}"),
    ("SequenceCases[{1,2,3,4},{x_,y_}:>x+y/;x>1]", "{5}"),
    (
      "SequenceCases[{1,2,3,4,5},{x__}/;Length[{x}]==2,Overlaps->True]",
      "{{1, 2}, {2, 3}, {3, 4}, {4, 5}}",
    ),
    (
      "SequenceCases[{1,2,3,4,5},{x_,y_},2,Overlaps->True]",
      "{{1, 2}, {2, 3}}",
    ),
    ("SequenceCases[{1,2,1,2},{1,x_}]", "{{1, 2}, {1, 2}}"),
    ("SequenceCount[{1,2,1,2,1},{1,_,1}]", "1"),
    ("SequenceCount[{1,2,1,2,1},{1,_,1},Overlaps->True]", "2"),
    ("SequenceCases[{1,1.,1},{1}]", "{{1}, {1}}"),
    ("SequenceCases[{1,2,3},Shortest[{__}]]", "{{1, 2, 3}}"),
    ("SequenceCases[{1,2,3},{Shortest[x__]}]", "{{1}, {2}, {3}}"),
    ("SequenceCases[{1,2,3},{{1}->a,{2,3}->b}]", "{}"),
    ("SequenceCases[{1,2,3},{{1}->a,{x_}:>x^2}]", "{}"),
    ("SequenceCases[{1,2,3},{x_}->Nothing]", "{}"),
    (
      "SequenceCases[{1,2,3},{x_}:>Sequence[x,x]]",
      "{1, 1, 2, 2, 3, 3}",
    ),
    ("SequenceCases[{1,2,3},{_},0]", "{}"),
    ("SequenceCount[{1,2},{1}|{2}]", "2"),
    ("SequenceSplit[{1,2,3},{1}|{3}]", "{{2}}"),
    ("SequenceSplit[{},{_}]", "{{}}"),
    (
      "SequenceSplit[{1,2,3},{x_}->Sequence[p,q]]",
      "{p, q, p, q, p, q}",
    ),
    ("SequenceReplace[{1,2,3},{x_}->Nothing]", "{}"),
    ("SequenceReplace[{1,2,3},{2}->Nothing]", "{1, 3}"),
    ("SequenceReplace[{1,2,3},{1}|{3}->z]", "{z, 2, z}"),
    ("SequenceCases[{{1,2},{3}},{{_,_}}]", "{{{1, 2}}}"),
    ("SequenceCases[{1,2,3,4},{x_,y_?EvenQ}]", "{{1, 2}, {3, 4}}"),
    ("SequenceCases[{1,1,2,2,2},{x_,x_}]", "{{1, 1}, {2, 2}}"),
    (
      "SequenceCases[{1,1,2,2,2},{Repeated[x_]}]",
      "{{1, 1}, {2, 2, 2}}",
    ),
    (
      "SequenceCases[{1,2,3,4,5,6},{a__,b_}/;b==a+1]",
      "{{1, 2}, {3, 4}, {5, 6}}",
    ),
    ("SequenceCases[{1,2,3},{__}?(Total[#]<4&)]", "{{1, 2}, {3}}"),
    (
      "SequenceCases[{1,2,3,4},{x_,y_:0}:>{x,y}]",
      "{{1, 2}, {3, 4}}",
    ),
    ("SequenceCases[{1,2},x_]", "{{1, 2}}"),
    ("SequenceCases[{1,2},_List]", "{{1, 2}}"),
    ("SequenceCases[{1,2},{x_}->x]", "{1, 2}"),
  ]);
}

#[test]
fn horner_form() {
  check(&[
    (
      "HornerForm[0.5x^2+x/3+1/7,x]",
      "0.14285714285714285 + (0.3333333333333333 + 0.5*x)*x",
    ),
    ("HornerForm[0.5x^2+Pi x,x]", "(Pi + 0.5*x)*x"),
    ("HornerForm[0.5x^2+x+2,x]", "2 + (1 + 0.5*x)*x"),
    ("HornerForm[0.5x^2+Sqrt[2] x,x]", "(Sqrt[2] + 0.5*x)*x"),
    ("HornerForm[a x^2+b x+c]", "c + b*x + a*x^2"),
    ("HornerForm[x y+x^2 y^2+x+y^2]", "y^2 + x*(1 + y + x*y^2)"),
    ("HornerForm[x^2/2+x/3]", "(1/3 + x/2)*x"),
    ("HornerForm[x^2/a+x/b,x]", "(x*(a + b*x))/(a*b)"),
    ("HornerForm[x^2/a+x/b]", "(a*x + b*x^2)/(a*b)"),
    ("HornerForm[(x^2+x)/a,x]", "(x*(1 + x))/a"),
    ("HornerForm[(x+1)^3]", "1 + x*(3 + x*(3 + x))"),
    ("HornerForm[1/(x^2+x+1)]", "(1 + x*(1 + x))^(-1)"),
    ("HornerForm[1/(x+1)^2]", "(1 + x*(2 + x))^(-1)"),
    ("HornerForm[Sin[x] x^2+x Cos[x],x]", "x*(Cos[x] + x*Sin[x])"),
    ("HornerForm[E^x+E^(2x)]", "E^x + E^(2*x)"),
    ("HornerForm[Sqrt[x]+x+x^2]", "Sqrt[x]*(1 + Sqrt[x]*(1 + x))"),
    ("HornerForm[x^(1/3)+x]", "(1 + x^(2/3))*x^(1/3)"),
    ("HornerForm[Sqrt[2] x^2+x]", "x*(1 + Sqrt[2]*x)"),
    ("HornerForm[Pi x^2+E x]", "x*(E + Pi*x)"),
    ("HornerForm[x^2+2x+1,{y,x}]", "1 + x*(2 + x)"),
    ("HornerForm[z^2+z+y^2+y]", "y*(1 + y) + z*(1 + z)"),
    ("HornerForm[1.5x^2+x/2]", "x*(0.5 + 1.5*x)"),
    ("HornerForm[x^2+I x]", "x*(I + x)"),
    ("HornerForm[a==b,x]", "a == b"),
    ("HornerForm[x^n+1]", "1 + x^n"),
    ("HornerForm[\"abc\",x]", "\"abc\""),
    ("HornerForm[x^2+x,x,x]", "x*(1 + x)"),
    ("HornerForm[(1+x+x^2)/x^2,x]", "(1 + x*(1 + x))/x^2"),
    ("HornerForm[1/x+x^2]", "(1 + x^3)/x"),
    ("HornerForm[1/x+1/y,x]", "(x + y)/(x*y)"),
    ("HornerForm[y/x+x^2 y^2+y,{x,y}]", "(y + x*(y + x^2*y^2))/x"),
    ("HornerForm[Log[x]^2+Log[x],Log[x]]", "Log[x]*(1 + Log[x])"),
    ("HornerForm[(x+y)^2]", "y^2 + x*(x + 2*y)"),
    ("HornerForm[(x+y)^2,x+y]", "x^2 + 2*x*y + y^2"),
    ("HornerForm[1/(x+1)+x,x]", "(1 + x*(1 + x))/(1 + x)"),
    (
      "HornerForm[x/(x^2+x+1)+1/y,x]",
      "(1 + x*(1 + x + y))/(y + x*(y + x*y))",
    ),
    (
      "HornerForm[(x^2+x)/(x^3+x^2+1)]",
      "(x*(1 + x))/(1 + x^2*(1 + x))",
    ),
    ("HornerForm[Sin[x]+x^2+x,x]", "x*(1 + x) + Sin[x]"),
    ("HornerForm[Sin[x]^2+Sin[x]+1]", "1 + Sin[x]*(1 + Sin[x])"),
    ("HornerForm[Sqrt[x]+x]", "(1 + Sqrt[x])*Sqrt[x]"),
    ("HornerForm[x^2+x,Sin[x]]", "x + x^2"),
    ("HornerForm[x^2+x,\"a\"]", "x + x^2"),
    ("HornerForm[x^2+x,{x,2}]", "x*(1 + x)"),
    ("HornerForm[x y+x^2 y^2+1,{x,y}]", "1 + x*(y + x*y^2)"),
    ("HornerForm[1/x,x]", "x^(-1)"),
    ("HornerForm[x^(-2)+x^(-1)+3,x]", "(1 + x*(1 + 3*x))/x^2"),
    ("HornerForm[5]", "5"),
    ("HornerForm[True]", "True"),
    ("HornerForm[a==b]", "a == b"),
    ("HornerForm[x^2+x+1/2,x]", "1/2 + x*(1 + x)"),
    ("HornerForm[1.5x^2+x,x]", "x*(1 + 1.5*x)"),
    ("HornerForm[f[x]+x^3,x]", "x^3 + f[x]"),
    ("HornerForm[f[x]^2+f[x],f[x]]", "f[x]*(1 + f[x])"),
    ("HornerForm[\"abc\"]", "\"abc\""),
    ("HornerForm[Sin[x]]", "Sin[x]"),
    ("HornerForm[Sin[x],x]", "Sin[x]"),
    ("HornerForm[1/x+x^2,x]", "(1 + x^3)/x"),
  ]);
}

#[test]
fn syntax_length() {
  check(&[
    ("SyntaxLength[\"1+\"]", "4"),
    ("SyntaxLength[\"f[1,\"]", "6"),
    ("SyntaxLength[\"a :\"]", "5"),
    ("SyntaxLength[\"\\\"abc\"]", "4"),
    ("SyntaxLength[\"(* a\"]", "4"),
    ("SyntaxLength[\"a,b\"]", "1"),
    ("SyntaxLength[\"f[x]]\"]", "4"),
    ("SyntaxLength[\"x+*y\"]", "2"),
    ("SyntaxLength[\"a;\"]", "2"),
    ("SyntaxLength[\"\"]", "0"),
    ("SyntaxLength[\"1 2 ]\"]", "4"),
    ("SyntaxLength[\"{1,2,3}\"]", "7"),
    ("SyntaxLength[\"a->\"]", "5"),
    ("SyntaxLength[\"x=\"]", "4"),
    ("SyntaxLength[\"@\"]", "0"),
    ("SyntaxLength[\"f[x}\"]", "3"),
    ("SyntaxLength[\"a//\"]", "5"),
    ("SyntaxLength[\"{1,(2\"]", "7"),
    ("SyntaxLength[\"a[[1\"]", "6"),
    ("SyntaxLength[\"-\"]", "3"),
    ("SyntaxLength[\"!\"]", "3"),
    ("SyntaxLength[\"#&\"]", "2"),
    ("SyntaxLength[\"x /.\"]", "6"),
    ("SyntaxLength[\"1.5.2\"]", "5"),
    ("SyntaxLength[\"x\"]", "1"),
    ("SyntaxLength[\"a) b\"]", "1"),
    ("SyntaxLength[\"a b)\"]", "3"),
    ("SyntaxLength[\"a \\n b\"]", "5"),
    ("SyntaxLength[\"a\\nb+\"]", "6"),
  ]);
}

#[test]
fn base_encodings() {
  check(&[
    (
      "BaseEncode[StringToByteArray[\"hello\"],\"Base16\"]",
      "\"68656C6C6F\"",
    ),
    (
      "BaseEncode[StringToByteArray[\"hello\"],\"Base85ASCII\"]",
      "\"BOu!rDZ\"",
    ),
    ("BaseEncode[ByteArray[{0,0,0,0}],\"Base85ASCII\"]", "\"z\""),
    ("BaseEncode[ByteArray[{0,0}],\"Base85ASCII\"]", "\"!!!\""),
    (
      "Normal[BaseDecode[\"BOu!rDZ\",\"Base85ASCII\"]]",
      "{104, 101, 108, 108, 111}",
    ),
    (
      "Normal[BaseDecode[\"68656c\",\"Base16\"]]",
      "{104, 101, 108}",
    ),
    (
      "BaseEncode[ByteArray[\"aGVsbG8=\"],\"Base64\"]",
      "\"aGVsbG8=\"",
    ),
    (
      "BaseEncode[ByteArray[\"aGVsbG8=\"],\"Base16\"]",
      "\"68656C6C6F\"",
    ),
    (
      "BaseEncode[ByteArray[\"aGVsbG8=\"],\"Base85ASCII\"]",
      "\"BOu!rDZ\"",
    ),
    (
      "BaseDecode[\"68656C6C6F\",\"Base16\"]",
      "ByteArray[\"aGVsbG8=\"]",
    ),
    (
      "BaseDecode[\"BOu!rDZ\",\"Base85ASCII\"]",
      "ByteArray[\"aGVsbG8=\"]",
    ),
    (
      "BaseDecode[\"aGVsbG8=\",\"Base64\"]",
      "ByteArray[\"aGVsbG8=\"]",
    ),
    ("BaseEncode[ByteArray[{}],\"Base16\"]", "\"\""),
    (
      "BaseEncode[ByteArray[{1,2,3,4,5,6}],\"Base85ASCII\"]",
      "\"!<N?+\\\"U4\"",
    ),
  ]);
}

#[test]
fn gaussian_prime_factors() {
  check(&[
    ("PrimeOmega[I]", "0"),
    ("PrimeOmega[2+2I]", "3"),
    ("PrimeOmega[3+I]", "2"),
    ("PrimeNu[2+2I]", "1"),
    ("PrimeNu[5+5I]", "3"),
    ("PrimeOmega[6I]", "3"),
    ("PrimeOmega[1/2]", "PrimeOmega[1/2]"),
    ("PrimeOmega[12/5]", "PrimeOmega[12/5]"),
    ("PrimeOmega[-12]", "3"),
    ("PrimeOmega[0]", "PrimeOmega[0]"),
    ("PrimeOmega[x]", "PrimeOmega[x]"),
    ("PrimeNu[I]", "0"),
    ("PrimeNu[5]", "1"),
    ("PrimeNu[5,GaussianIntegers->True]", "2"),
    ("PrimeOmega[5,GaussianIntegers->True]", "2"),
  ]);
}

#[test]
fn infinite_quantities() {
  check(&[
    ("QuantityMagnitude[-Infinity]", "-Infinity"),
    ("QuantityUnit[Infinity]", "\"DimensionlessUnit\""),
    ("QuantityMagnitude[ComplexInfinity]", "ComplexInfinity"),
    (
      "QuantityMagnitude[Indeterminate]",
      "QuantityMagnitude[Indeterminate]",
    ),
    ("QuantityMagnitude[Infinity]", "Infinity"),
    ("QuantityMagnitude[x]", "QuantityMagnitude[x]"),
    ("QuantityMagnitude[\"abc\"]", "QuantityMagnitude[\"abc\"]"),
    ("QuantityMagnitude[I]", "I"),
    ("QuantityMagnitude[Pi]", "Pi"),
    ("QuantityMagnitude[{1,x}]", "{1, QuantityMagnitude[x]}"),
    ("QuantityMagnitude[2x]", "QuantityMagnitude[2*x]"),
    ("QuantityMagnitude[Sqrt[2]]", "Sqrt[2]"),
  ]);
}

#[test]
fn sums_and_powers_in_a_product() {
  check(&[
    ("x^(1/3)*(1+x^(2/3))", "(1 + x^(2/3))*x^(1/3)"),
    ("Sqrt[x]*(1+Sqrt[x])", "(1 + Sqrt[x])*Sqrt[x]"),
    ("Sqrt[x]*(1+x)", "Sqrt[x]*(1 + x)"),
    ("x^(1/3)*(1+x^(1/3))", "(1 + x^(1/3))*x^(1/3)"),
    ("x^(1/3)*(1+x)", "x^(1/3)*(1 + x)"),
    ("x^(2/3)*(1+x^(1/3))", "(1 + x^(1/3))*x^(2/3)"),
    ("x*(1+x^2)", "x*(1 + x^2)"),
    ("x^3*(1+x^2)", "x^3*(1 + x^2)"),
    ("Sqrt[x]*(1+Sqrt[x]*(1+x))", "Sqrt[x]*(1 + Sqrt[x]*(1 + x))"),
    ("x^(1/3)*(2+x^(5/3))", "x^(1/3)*(2 + x^(5/3))"),
    ("x^a*(1+x^b)", "x^a*(1 + x^b)"),
    ("x^(1/4)*(1+Sqrt[x])", "(1 + Sqrt[x])*x^(1/4)"),
    ("x*(1+(2+I)*x)", "x*(1 + (2 + I)*x)"),
    ("x*(1+2I*x)", "(1 + (2*I)*x)*x"),
    ("x*(a+x/2)", "(a + x/2)*x"),
    ("x^2*(a+x/2)", "(a + x/2)*x^2"),
    ("x^2*(a+0.5*x)", "(a + 0.5*x)*x^2"),
    ("Sqrt[x]*(a+0.5*x)", "(a + 0.5*x)*Sqrt[x]"),
    ("Sqrt[x]*(a+x/2)", "(a + x/2)*Sqrt[x]"),
    ("x*(a+x*y/2)", "x*(a + (x*y)/2)"),
    ("y*(a+x*y/2)", "y*(a + (x*y)/2)"),
    ("y*(a+0.5*x*y)", "y*(a + 0.5*x*y)"),
    ("x^(1/3)*(a+b*Sqrt[x])", "(a + b*Sqrt[x])*x^(1/3)"),
    ("x^(1/3)*(a+b*x^(3/2))", "x^(1/3)*(a + b*x^(3/2))"),
    ("x^(1/3)*(a+Sqrt[x]/2)", "(a + Sqrt[x]/2)*x^(1/3)"),
    ("x^(1/3)*(a+x^(3/2)/2)", "x^(1/3)*(a + x^(3/2)/2)"),
    ("E^x*(1+0.5*E^x)", "E^x*(1 + 0.5*E^x)"),
    ("E^x*(1+E^x/2)", "E^x*(1 + E^x/2)"),
    ("Pi*(1+0.5*x)", "Pi*(1 + 0.5*x)"),
    ("a*(b+0.5*(c+a))", "a*(b + 0.5*(a + c))"),
    ("x^(1/4)*(1+x^(1/4))", "(1 + x^(1/4))*x^(1/4)"),
    ("x^(1/4)*(1+x^(1/3))", "(1 + x^(1/3))*x^(1/4)"),
    ("x^(1/4)*(1+x^(1/2))", "(1 + Sqrt[x])*x^(1/4)"),
    ("x^(1/4)*(1+x^(2/3))", "(1 + x^(2/3))*x^(1/4)"),
    ("x^(1/4)*(1+x^(1))", "x^(1/4)*(1 + x)"),
    ("x^(1/4)*(1+x^(3/2))", "x^(1/4)*(1 + x^(3/2))"),
    ("x^(1/4)*(1+x^(2))", "x^(1/4)*(1 + x^2)"),
    ("x^(1/4)*(1+x^(5/2))", "x^(1/4)*(1 + x^(5/2))"),
    ("x^(1/4)*(1+x^(-1))", "(1 + x^(-1))*x^(1/4)"),
    ("x^(1/4)*(1+x^(-1/2))", "(1 + 1/Sqrt[x])*x^(1/4)"),
    ("x^(1/4)*(1+x^(-2))", "(1 + x^(-2))*x^(1/4)"),
    ("x^(1/3)*(1+x^(1/4))", "(1 + x^(1/4))*x^(1/3)"),
    ("x^(1/3)*(1+x^(1/2))", "(1 + Sqrt[x])*x^(1/3)"),
    ("x^(1/3)*(1+x^(1))", "x^(1/3)*(1 + x)"),
    ("x^(1/3)*(1+x^(3/2))", "x^(1/3)*(1 + x^(3/2))"),
    ("x^(1/3)*(1+x^(2))", "x^(1/3)*(1 + x^2)"),
    ("x^(1/3)*(1+x^(5/2))", "x^(1/3)*(1 + x^(5/2))"),
    ("x^(1/3)*(1+x^(-1))", "(1 + x^(-1))*x^(1/3)"),
    ("x^(1/3)*(1+x^(-1/2))", "(1 + 1/Sqrt[x])*x^(1/3)"),
    ("x^(1/3)*(1+x^(-2))", "(1 + x^(-2))*x^(1/3)"),
    ("x^(1/2)*(1+x^(1/4))", "(1 + x^(1/4))*Sqrt[x]"),
    ("x^(1/2)*(1+x^(1/3))", "(1 + x^(1/3))*Sqrt[x]"),
    ("x^(1/2)*(1+x^(1/2))", "(1 + Sqrt[x])*Sqrt[x]"),
    ("x^(1/2)*(1+x^(2/3))", "(1 + x^(2/3))*Sqrt[x]"),
    ("x^(1/2)*(1+x^(1))", "Sqrt[x]*(1 + x)"),
    ("x^(1/2)*(1+x^(3/2))", "Sqrt[x]*(1 + x^(3/2))"),
    ("x^(1/2)*(1+x^(2))", "Sqrt[x]*(1 + x^2)"),
    ("x^(1/2)*(1+x^(5/2))", "Sqrt[x]*(1 + x^(5/2))"),
    ("x^(1/2)*(1+x^(-1))", "(1 + x^(-1))*Sqrt[x]"),
    ("x^(1/2)*(1+x^(-1/2))", "(1 + 1/Sqrt[x])*Sqrt[x]"),
    ("x^(1/2)*(1+x^(-2))", "(1 + x^(-2))*Sqrt[x]"),
    ("x^(2/3)*(1+x^(1/4))", "(1 + x^(1/4))*x^(2/3)"),
    ("x^(2/3)*(1+x^(1/2))", "(1 + Sqrt[x])*x^(2/3)"),
    ("x^(2/3)*(1+x^(2/3))", "(1 + x^(2/3))*x^(2/3)"),
    ("x^(2/3)*(1+x^(1))", "x^(2/3)*(1 + x)"),
    ("x^(2/3)*(1+x^(3/2))", "x^(2/3)*(1 + x^(3/2))"),
    ("x^(2/3)*(1+x^(2))", "x^(2/3)*(1 + x^2)"),
    ("x^(2/3)*(1+x^(5/2))", "x^(2/3)*(1 + x^(5/2))"),
    ("x^(2/3)*(1+x^(-1))", "(1 + x^(-1))*x^(2/3)"),
    ("x^(2/3)*(1+x^(-1/2))", "(1 + 1/Sqrt[x])*x^(2/3)"),
    ("x^(2/3)*(1+x^(-2))", "(1 + x^(-2))*x^(2/3)"),
    ("x^(1)*(1+x^(1/4))", "(1 + x^(1/4))*x"),
    ("x^(1)*(1+x^(1/3))", "(1 + x^(1/3))*x"),
    ("x^(1)*(1+x^(1/2))", "(1 + Sqrt[x])*x"),
    ("x^(1)*(1+x^(2/3))", "(1 + x^(2/3))*x"),
    ("x^(1)*(1+x^(1))", "x*(1 + x)"),
    ("x^(1)*(1+x^(3/2))", "x*(1 + x^(3/2))"),
    ("x^(1)*(1+x^(2))", "x*(1 + x^2)"),
    ("x^(1)*(1+x^(5/2))", "x*(1 + x^(5/2))"),
    ("x^(1)*(1+x^(-1))", "(1 + x^(-1))*x"),
    ("x^(1)*(1+x^(-1/2))", "(1 + 1/Sqrt[x])*x"),
    ("x^(1)*(1+x^(-2))", "(1 + x^(-2))*x"),
    ("x^(3/2)*(1+x^(1/4))", "(1 + x^(1/4))*x^(3/2)"),
    ("x^(3/2)*(1+x^(1/3))", "(1 + x^(1/3))*x^(3/2)"),
    ("x^(3/2)*(1+x^(1/2))", "(1 + Sqrt[x])*x^(3/2)"),
    ("x^(3/2)*(1+x^(2/3))", "(1 + x^(2/3))*x^(3/2)"),
    ("x^(3/2)*(1+x^(1))", "x^(3/2)*(1 + x)"),
    ("x^(3/2)*(1+x^(3/2))", "x^(3/2)*(1 + x^(3/2))"),
    ("x^(3/2)*(1+x^(2))", "x^(3/2)*(1 + x^2)"),
    ("x^(3/2)*(1+x^(5/2))", "x^(3/2)*(1 + x^(5/2))"),
    ("x^(3/2)*(1+x^(-1))", "(1 + x^(-1))*x^(3/2)"),
    ("x^(3/2)*(1+x^(-1/2))", "(1 + 1/Sqrt[x])*x^(3/2)"),
    ("x^(3/2)*(1+x^(-2))", "(1 + x^(-2))*x^(3/2)"),
    ("x^(2)*(1+x^(1/4))", "(1 + x^(1/4))*x^2"),
    ("x^(2)*(1+x^(1/3))", "(1 + x^(1/3))*x^2"),
    ("x^(2)*(1+x^(1/2))", "(1 + Sqrt[x])*x^2"),
    ("x^(2)*(1+x^(2/3))", "(1 + x^(2/3))*x^2"),
    ("x^(2)*(1+x^(1))", "x^2*(1 + x)"),
    ("x^(2)*(1+x^(3/2))", "x^2*(1 + x^(3/2))"),
    ("x^(2)*(1+x^(2))", "x^2*(1 + x^2)"),
    ("x^(2)*(1+x^(5/2))", "x^2*(1 + x^(5/2))"),
    ("x^(2)*(1+x^(-1))", "(1 + x^(-1))*x^2"),
    ("x^(2)*(1+x^(-1/2))", "(1 + 1/Sqrt[x])*x^2"),
    ("x^(2)*(1+x^(-2))", "(1 + x^(-2))*x^2"),
    ("x^(5/2)*(1+x^(1/4))", "(1 + x^(1/4))*x^(5/2)"),
    ("x^(5/2)*(1+x^(1/3))", "(1 + x^(1/3))*x^(5/2)"),
    ("x^(5/2)*(1+x^(1/2))", "(1 + Sqrt[x])*x^(5/2)"),
    ("x^(5/2)*(1+x^(2/3))", "(1 + x^(2/3))*x^(5/2)"),
    ("x^(5/2)*(1+x^(1))", "x^(5/2)*(1 + x)"),
    ("x^(5/2)*(1+x^(3/2))", "x^(5/2)*(1 + x^(3/2))"),
    ("x^(5/2)*(1+x^(2))", "x^(5/2)*(1 + x^2)"),
    ("x^(5/2)*(1+x^(5/2))", "x^(5/2)*(1 + x^(5/2))"),
    ("x^(5/2)*(1+x^(-1))", "(1 + x^(-1))*x^(5/2)"),
    ("x^(5/2)*(1+x^(-1/2))", "(1 + 1/Sqrt[x])*x^(5/2)"),
    ("x^(5/2)*(1+x^(-2))", "(1 + x^(-2))*x^(5/2)"),
    ("x^(-1)*(1+x^(1/4))", "(1 + x^(1/4))/x"),
    ("x^(-1)*(1+x^(1/3))", "(1 + x^(1/3))/x"),
    ("x^(-1)*(1+x^(1/2))", "(1 + Sqrt[x])/x"),
    ("x^(-1)*(1+x^(2/3))", "(1 + x^(2/3))/x"),
    ("x^(-1)*(1+x^(1))", "(1 + x)/x"),
    ("x^(-1)*(1+x^(3/2))", "(1 + x^(3/2))/x"),
    ("x^(-1)*(1+x^(2))", "(1 + x^2)/x"),
    ("x^(-1)*(1+x^(5/2))", "(1 + x^(5/2))/x"),
    ("x^(-1)*(1+x^(-1))", "(1 + x^(-1))/x"),
    ("x^(-1)*(1+x^(-1/2))", "(1 + 1/Sqrt[x])/x"),
    ("x^(-1)*(1+x^(-2))", "(1 + x^(-2))/x"),
    ("x^(-1/2)*(1+x^(1/4))", "(1 + x^(1/4))/Sqrt[x]"),
    ("x^(-1/2)*(1+x^(1/3))", "(1 + x^(1/3))/Sqrt[x]"),
    ("x^(-1/2)*(1+x^(1/2))", "(1 + Sqrt[x])/Sqrt[x]"),
    ("x^(-1/2)*(1+x^(2/3))", "(1 + x^(2/3))/Sqrt[x]"),
    ("x^(-1/2)*(1+x^(1))", "(1 + x)/Sqrt[x]"),
    ("x^(-1/2)*(1+x^(3/2))", "(1 + x^(3/2))/Sqrt[x]"),
    ("x^(-1/2)*(1+x^(2))", "(1 + x^2)/Sqrt[x]"),
    ("x^(-1/2)*(1+x^(5/2))", "(1 + x^(5/2))/Sqrt[x]"),
    ("x^(-1/2)*(1+x^(-1))", "(1 + x^(-1))/Sqrt[x]"),
    ("x^(-1/2)*(1+x^(-1/2))", "(1 + 1/Sqrt[x])/Sqrt[x]"),
    ("x^(-1/2)*(1+x^(-2))", "(1 + x^(-2))/Sqrt[x]"),
    ("x^(-2)*(1+x^(1/4))", "(1 + x^(1/4))/x^2"),
    ("x^(-2)*(1+x^(1/3))", "(1 + x^(1/3))/x^2"),
    ("x^(-2)*(1+x^(1/2))", "(1 + Sqrt[x])/x^2"),
    ("x^(-2)*(1+x^(2/3))", "(1 + x^(2/3))/x^2"),
    ("x^(-2)*(1+x^(1))", "(1 + x)/x^2"),
    ("x^(-2)*(1+x^(3/2))", "(1 + x^(3/2))/x^2"),
    ("x^(-2)*(1+x^(2))", "(1 + x^2)/x^2"),
    ("x^(-2)*(1+x^(5/2))", "(1 + x^(5/2))/x^2"),
    ("x^(-2)*(1+x^(-1))", "(1 + x^(-1))/x^2"),
    ("x^(-2)*(1+x^(-1/2))", "(1 + 1/Sqrt[x])/x^2"),
    ("x^(-2)*(1+x^(-2))", "(1 + x^(-2))/x^2"),
    ("x*(1+0.5*x)", "(1 + 0.5*x)*x"),
    ("x^2*(1+0.5*x^2)", "x^2*(1 + 0.5*x^2)"),
    ("Sin[x]*(1+0.5*Sin[x])", "(1 + 0.5*Sin[x])*Sin[x]"),
    ("x*(1+1.5*x)", "x*(1 + 1.5*x)"),
    ("x^2*(1+1.5*x^2)", "x^2*(1 + 1.5*x^2)"),
    ("Sin[x]*(1+1.5*Sin[x])", "Sin[x]*(1 + 1.5*Sin[x])"),
    ("x*(1+1/2*x)", "(1 + x/2)*x"),
    ("x^2*(1+1/2*x^2)", "x^2*(1 + x^2/2)"),
    ("Sin[x]*(1+1/2*Sin[x])", "(1 + Sin[x]/2)*Sin[x]"),
    ("x*(1+3/2*x)", "x*(1 + (3*x)/2)"),
    ("x^2*(1+3/2*x^2)", "x^2*(1 + (3*x^2)/2)"),
    ("Sin[x]*(1+3/2*Sin[x])", "Sin[x]*(1 + (3*Sin[x])/2)"),
    ("x*(1+-1*x)", "(1 - x)*x"),
    ("x^2*(1+-1*x^2)", "x^2*(1 - x^2)"),
    ("Sin[x]*(1+-1*Sin[x])", "(1 - Sin[x])*Sin[x]"),
    ("x*(1+-0.5*x)", "(1 - 0.5*x)*x"),
    ("x^2*(1+-0.5*x^2)", "x^2*(1 - 0.5*x^2)"),
    ("Sin[x]*(1+-0.5*Sin[x])", "(1 - 0.5*Sin[x])*Sin[x]"),
    ("x*(1+-1/2*x)", "(1 - x/2)*x"),
    ("x^2*(1+-1/2*x^2)", "x^2*(1 - x^2/2)"),
    ("Sin[x]*(1+-1/2*Sin[x])", "(1 - Sin[x]/2)*Sin[x]"),
    ("x*(1+-2*x)", "(1 - 2*x)*x"),
    ("x^2*(1+-2*x^2)", "x^2*(1 - 2*x^2)"),
    ("Sin[x]*(1+-2*Sin[x])", "(1 - 2*Sin[x])*Sin[x]"),
    ("x*(1+2*x)", "x*(1 + 2*x)"),
    ("x^2*(1+2*x^2)", "x^2*(1 + 2*x^2)"),
    ("Sin[x]*(1+2*Sin[x])", "Sin[x]*(1 + 2*Sin[x])"),
    ("x*(1+1.*x)", "x*(1 + 1.*x)"),
    ("x^2*(1+1.*x^2)", "x^2*(1 + 1.*x^2)"),
    ("Sin[x]*(1+1.*Sin[x])", "Sin[x]*(1 + 1.*Sin[x])"),
    ("x*(1+I*x)", "(1 + I*x)*x"),
    ("x^2*(1+I*x^2)", "x^2*(1 + I*x^2)"),
    ("Sin[x]*(1+I*Sin[x])", "(1 + I*Sin[x])*Sin[x]"),
    ("x*(1+Sqrt[2]*x)", "x*(1 + Sqrt[2]*x)"),
    ("x^2*(1+Sqrt[2]*x^2)", "x^2*(1 + Sqrt[2]*x^2)"),
    ("Sin[x]*(1+Sqrt[2]*Sin[x])", "Sin[x]*(1 + Sqrt[2]*Sin[x])"),
    ("x*(1+0.5*y)", "x*(1 + 0.5*y)"),
    ("y*(1+0.5*x)", "(1 + 0.5*x)*y"),
    ("a[x]*(b+0.5*a[x])", "(b + 0.5*a[x])*a[x]"),
    ("x*y*(1+0.5*x)", "(1 + 0.5*x)*x*y"),
    ("x*(1+1/2*y)", "x*(1 + y/2)"),
    ("y*(1+1/2*x)", "(1 + x/2)*y"),
    ("a[x]*(b+1/2*a[x])", "(b + a[x]/2)*a[x]"),
    ("x*y*(1+1/2*x)", "(1 + x/2)*x*y"),
    ("x*(1+2*y)", "x*(1 + 2*y)"),
    ("y*(1+2*x)", "(1 + 2*x)*y"),
    ("a[x]*(b+2*a[x])", "a[x]*(b + 2*a[x])"),
    ("x*y*(1+2*x)", "x*(1 + 2*x)*y"),
  ]);
}

#[test]
fn argument_edge_cases() {
  check(&[
    ("CoefficientRules[{}]", "{}"),
    ("CoefficientRules[{},x]", "{}"),
    ("CoefficientRules[{x,x^2},x]", "{{{1} -> 1}, {{2} -> 1}}"),
    ("MovingMedian[{{1,2},{3,4},{5,0}},2]", "{{2, 3}, {4, 2}}"),
    ("TautologyQ[a||b||!a,{a}]", "True"),
    (
      "EuclideanDistance[{1,2},<|\"a\"->1|>]",
      "EuclideanDistance[{1, 2}, <|\"a\" -> 1|>]",
    ),
    (
      "EuclideanDistance[<|\"a\"->1|>,<|\"a\"->3|>]",
      "EuclideanDistance[<|\"a\" -> 1|>, <|\"a\" -> 3|>]",
    ),
    ("URLQueryDecode[None]", "{}"),
    ("URLQueryDecode[x]", "URLQueryDecode[x]"),
    ("URLQueryDecode[5]", "URLQueryDecode[5]"),
    (
      "URLQueryDecode[\"a=1&b=2\"]",
      "{\"a\" -> \"1\", \"b\" -> \"2\"}",
    ),
    ("URLQueryDecode[\"\"]", "{}"),
    ("TautologyQ[3]", "False"),
    ("CoefficientRules[{},-1]", "{}"),
    ("CoefficientRules[0,x]", "{}"),
    ("CoefficientRules[{x,1},x]", "{{{1} -> 1}, {{0} -> 1}}"),
    (
      "EuclideanDistance[{1,\"b\"},<|\"a\"->1|>]",
      "EuclideanDistance[{1, \"b\"}, <|\"a\" -> 1|>]",
    ),
    (
      "EuclideanDistance[{1,2},<|\"a\"->1,\"b\"->2|>]",
      "EuclideanDistance[{1, 2}, <|\"a\" -> 1, \"b\" -> 2|>]",
    ),
    ("PolyLog[0.,1]", "ComplexInfinity"),
    ("PolyLog[-1.,1]", "ComplexInfinity"),
    ("PolyLog[-1,1]", "ComplexInfinity"),
    ("PolyLog[1.5,1]", "2.612375348685488"),
    ("PolyLog[0.5,1]", "ComplexInfinity"),
    ("PolyLog[1.,1]", "Indeterminate"),
    ("LerchPhi[0,2.5,0]", "0."),
    ("LerchPhi[0,2,0]", "0"),
    ("LerchPhi[1,1.01,0.5]", "101.97709317748227"),
  ]);
}

#[test]
fn messages_for_bad_arguments() {
  check_messages(&[
    (
      "SequenceCases[{1,2},\"a\"]",
      "SequenceCases::lstpat: List or pattern matching a list expected at position 2 in SequenceCases[{1, 2}, a].",
    ),
    (
      "SequenceCases[{1,2},x]",
      "SequenceCases::lstpat: List or pattern matching a list expected at position 2 in SequenceCases[{1, 2}, x].",
    ),
    (
      "SequenceCases[{1,2,3},10->a]",
      "SequenceCases::lstpat: List or pattern matching a list expected at position 2 in SequenceCases[{1, 2, 3}, 10 -> a].",
    ),
    (
      "SequenceCases[{1,2,3},{1},-1]",
      "SequenceCases::innf: Non-negative integer or Infinity expected at position 3 in SequenceCases[{1, 2, 3}, {1}, -1].",
    ),
    (
      "SequenceCases[{1,2,3},{1},x]",
      "SequenceCases::innf: Non-negative integer or Infinity expected at position 3 in SequenceCases[{1, 2, 3}, {1}, x].",
    ),
    (
      "SequencePosition[{1,2,3},{1}->a]",
      "SequencePosition::lstpat: List or pattern matching a list expected at position 2 in SequencePosition[{1, 2, 3}, {1} -> a].",
    ),
    (
      "SequencePosition[{1,2,3},x]",
      "SequencePosition::lstpat: List or pattern matching a list expected at position 2 in SequencePosition[{1, 2, 3}, x].",
    ),
    (
      "SequenceCount[x,{1}]",
      "SequenceCount::list: List expected at position 1 in SequenceCount[x, {1}].",
    ),
    (
      "SequenceCount[{1,2},{1}->a]",
      "SequenceCount::lstpat: List or pattern matching a list expected at position 2 in SequenceCount[{1, 2}, {1} -> a].",
    ),
    (
      "SequenceSplit[{1,2,3},x]",
      "SequenceSplit::lstpat: List or pattern matching a list expected at position 2 in SequenceSplit[{1, 2, 3}, x].",
    ),
    (
      "SequenceReplace[{1,2,3},x->1]",
      "SequenceReplace::lstpat: List or pattern matching a list expected for the left-hand side of the rules.",
    ),
    (
      "SequenceReplace[{1,2,3},{1}]",
      "SequenceReplace::reps: {1} is neither a rule nor a list of replacement rules, and so cannot be used for replacing.",
    ),
    (
      "SequenceReplace[{1,2,3},{1}->z,-1]",
      "SequenceReplace::innf: Non-negative integer or Infinity expected at position 3 in SequenceReplace[{1, 2, 3}, {1} -> z, -1].",
    ),
    (
      "Circumsphere[{}]",
      "Circumsphere::spec: {} is not a valid Circumsphere specification.",
    ),
    (
      "Circumsphere[{a,b}]",
      "Circumsphere::spec: {a, b} is not a valid Circumsphere specification.",
    ),
    (
      "Circumsphere[{{1,2},{3,4}}]",
      "Circumsphere::indep: Circumsphere does not exist for {{1, 2}, {3, 4}}.",
    ),
    (
      "SyntaxLength[x]",
      "SyntaxLength::string: String expected at position 1 in SyntaxLength[x].",
    ),
    (
      "BaseDecode[\"zz\",\"Base16\"]",
      "BaseDecode::decfail: Failed to decode zz as Base16.",
    ),
    (
      "BaseDecode[\"686\",\"Base16\"]",
      "BaseDecode::decfail: Failed to decode 686 as Base16.",
    ),
    (
      "BaseEncode[ByteArray[{1}],\"foo\"]",
      "BaseEncode::invbase: Expecting \"Base16\", \"Base64\" or \"Base85ASCII\" instead of foo.",
    ),
    (
      "BaseEncode[ByteArray[{1}],x]",
      "BaseEncode::strx: String expected instead of x.",
    ),
    (
      "BaseDecode[\"AQ==\",\"foo\"]",
      "BaseDecode::invbase: Expecting \"Base16\", \"Base64\" or \"Base85ASCII\" instead of foo.",
    ),
    (
      "MovingMedian[{1,2,x},2]",
      "MovingMedian::arg1: The first argument {1, 2, x} must be a vector or matrix of real values.",
    ),
    (
      "MovingMedian[{1,2,3},x]",
      "MovingMedian::arg2: The second argument x must be a positive integer less than or equal to the length 3 of the first argument.",
    ),
    (
      "MovingMedian[{1,2,3},4]",
      "MovingMedian::arg2: The second argument 4 must be a positive integer less than or equal to the length 3 of the first argument.",
    ),
    (
      "Covariance[a,b]",
      "Covariance::vctmat: The arguments to Covariance are not a pair of vectors or a pair of matrices of equal length.",
    ),
    (
      "Correlation[{1,2},x]",
      "Correlation::vctmat: The arguments to Correlation are not a pair of vectors or a pair of matrices of equal length.",
    ),
    (
      "Correlation[{1,2},{1,2,3}]",
      "Correlation::vctmat: The arguments to Correlation are not a pair of vectors or a pair of matrices of equal length.",
    ),
    (
      "TautologyQ[a||b,{a}]",
      "TautologyQ::boolv: !(a || b) is not Boolean valued at {False}.",
    ),
    (
      "TautologyQ[a&&b,{a}]",
      "TautologyQ::boolv: !(a && b) is not Boolean valued at {True}.",
    ),
    (
      "DayPlus[{2020,1,1},2.5]",
      "DayPlus::nint: Invalid day increment specification 2.5; value must be an integer.",
    ),
    (
      "DayPlus[{2020,1,1},x]",
      "DayPlus::nint: Invalid day increment specification x; value must be an integer.",
    ),
    (
      "DatePlus[<|\"a\"->1|>,2]",
      "DatePlus::date: Expression <|a -> 1|> cannot be interpreted as a date specification.",
    ),
    (
      "DatePlus[f[x],2]",
      "DatePlus::date: Expression f[x] cannot be interpreted as a date specification.",
    ),
    (
      "PermutationCycles[1]",
      "PermutationCycles::perm: 1 is not a valid permutation.",
    ),
    (
      "PermutationCycles[f[x]]",
      "PermutationCycles::perm: f[x] is not a valid permutation.",
    ),
    (
      "SymmetrizedArrayRules[]",
      "SymmetrizedArrayRules::argt: SymmetrizedArrayRules called with 0 arguments; 1 or 2 arguments are expected.",
    ),
    (
      "InterpolatingPolynomial[x,x]",
      "InterpolatingPolynomial::list: List expected at position 1 in InterpolatingPolynomial[x, x].",
    ),
    (
      "InterpolatingPolynomial[\"a\",x]",
      "InterpolatingPolynomial::list: List expected at position 1 in InterpolatingPolynomial[a, x].",
    ),
    (
      "RotationMatrix[{1,\"b\"}]",
      "RotationMatrix::inpf: {1, b} is not a scalar or a list of two vectors.",
    ),
    (
      "RotationMatrix[{1,2}]",
      "RotationMatrix::inpf: {1, 2} is not a scalar or a list of two vectors.",
    ),
    (
      "RotationMatrix[{{1,2},{3}}]",
      "RotationMatrix::idim: {1, 2} and {3} must have the same length.",
    ),
    (
      "RotationMatrix[a,{1,2}]",
      "RotationMatrix::v3d: {1, 2} is not a vector of length 3.",
    ),
    (
      "SequenceCases[{1,2},10]",
      "SequenceCases::lstpat: List or pattern matching a list expected at position 2 in SequenceCases[{1, 2}, 10].",
    ),
    (
      "SequenceCases[x,{1}]",
      "SequenceCases::list: List expected at position 1 in SequenceCases[x, {1}].",
    ),
    (
      "SequenceCount[{1,2},10]",
      "SequenceCount::lstpat: List or pattern matching a list expected at position 2 in SequenceCount[{1, 2}, 10].",
    ),
    (
      "SequencePosition[{1,2},10]",
      "SequencePosition::lstpat: List or pattern matching a list expected at position 2 in SequencePosition[{1, 2}, 10].",
    ),
    (
      "SequencePosition[x,{1}]",
      "SequencePosition::list: List expected at position 1 in SequencePosition[x, {1}].",
    ),
    (
      "SequenceReplace[{1,2},1->2]",
      "SequenceReplace::lstpat: List or pattern matching a list expected for the left-hand side of the rules.",
    ),
    (
      "SequenceSplit[{1,2},1]",
      "SequenceSplit::lstpat: List or pattern matching a list expected at position 2 in SequenceSplit[{1, 2}, 1].",
    ),
    (
      "SubsetCount[{1,2},{1},10]",
      "SubsetCount::nonopt: Options expected (instead of 10) beyond position 2 in SubsetCount[{1, 2}, {1}, 10]. An option must be a rule or a list of rules.",
    ),
    (
      "RegionMember[1,2]",
      "RegionMember::reg: 1 is not a correctly specified region.",
    ),
    (
      "RegionDimension[x,2]",
      "RegionDimension::argx: RegionDimension called with 2 arguments; 1 argument is expected.",
    ),
    (
      "RegionDimension[Disk[],2]",
      "RegionDimension::argx: RegionDimension called with 2 arguments; 1 argument is expected.",
    ),
    (
      "IsomorphicGraphQ[2.5]",
      "IsomorphicGraphQ::graph: A graph object is expected at position 1 in IsomorphicGraphQ[2.5].",
    ),
    (
      "LogicalExpand[{a},b]",
      "LogicalExpand::nonopt: Options expected (instead of b) beyond position 1 in LogicalExpand[{a}, b]. An option must be a rule or a list of rules.",
    ),
    (
      "LogicalExpand[a,b]",
      "LogicalExpand::nonopt: Options expected (instead of b) beyond position 1 in LogicalExpand[a, b]. An option must be a rule or a list of rules.",
    ),
    (
      "TautologyQ[3,x]",
      "TautologyQ::boolv: !3 is not Boolean valued at {True}.",
    ),
    (
      "TautologyQ[a||!a,b]",
      "TautologyQ::boolv: !(a || !a) is not Boolean valued at {True}.",
    ),
    (
      "VectorLess[I]",
      "VectorLess::list: List expected at position 1 in VectorLess[I].",
    ),
    (
      "VectorGreaterEqual[3]",
      "VectorGreaterEqual::list: List expected at position 1 in VectorGreaterEqual[3].",
    ),
    (
      "VectorLessEqual[\"a\"]",
      "VectorLessEqual::list: List expected at position 1 in VectorLessEqual[a].",
    ),
    (
      "ContinuedFractionK[1,x,k]",
      "ContinuedFractionK::itform: Argument k at position 3 does not have the correct form for an iterator.",
    ),
    (
      "EuclideanDistance[{1,2},{3,4,5}]",
      "EuclideanDistance::bldim: The arguments {1, 2} and {3, 4, 5} do not have compatible dimensions.",
    ),
    (
      "RelationGraph[]",
      "RelationGraph::argt: RelationGraph called with 0 arguments; 2 or 3 arguments are expected.",
    ),
    (
      "RelationGraph[f]",
      "RelationGraph::argtu: RelationGraph called with 1 argument; 2 or 3 arguments are expected.",
    ),
    (
      "BoxMatrix[Infinity]",
      "BoxMatrix::notre: The first argument Infinity must be a non-complex number or a list of non-complex numbers.",
    ),
    (
      "BoxMatrix[2,x]",
      "BoxMatrix::ilsmp: Single or list of positive machine-sized integers expected at position 2 of x.",
    ),
    (
      "BoxMatrix[x]",
      "BoxMatrix::notre: The first argument x must be a non-complex number or a list of non-complex numbers.",
    ),
    (
      "SyntaxLength[{\"a\",\"b+\"}]",
      "SyntaxLength::string: String expected at position 1 in SyntaxLength[{a, b+}].",
    ),
    (
      "BaseEncode[ByteArray[\"aGVsbG8=\"],\"foo\"]",
      "BaseEncode::invbase: Expecting \"Base16\", \"Base64\" or \"Base85ASCII\" instead of foo.",
    ),
    (
      "BaseEncode[ByteArray[\"aGVsbG8=\"],x]",
      "BaseEncode::strx: String expected instead of x.",
    ),
    (
      "BaseEncode[x,\"Base64\"]",
      "BaseEncode::barray: x is not a ByteArray object.",
    ),
    (
      "BaseEncode[\"abc\"]",
      "BaseEncode::barray: abc is not a ByteArray object.",
    ),
    (
      "BaseDecode[\"aGVsbG8=\",\"foo\"]",
      "BaseDecode::invbase: Expecting \"Base16\", \"Base64\" or \"Base85ASCII\" instead of foo.",
    ),
    (
      "BaseDecode[\"!!\",\"Base64\"]",
      "BaseDecode::decfail: Failed to decode !! as Base64.",
    ),
    (
      "CharacteristicPolynomial[{1,2},x]",
      "CharacteristicPolynomial::matsq: Argument 1 at position 1 is not a nonempty square matrix.",
    ),
    (
      "CharacteristicPolynomial[{{1,2}},x]",
      "CharacteristicPolynomial::matsq: Argument {{1, 2}} at position 1 is not a nonempty square matrix.",
    ),
    (
      "Circumsphere[x]",
      "Circumsphere::spec: x is not a valid Circumsphere specification.",
    ),
    (
      "Circumsphere[{1,2}]",
      "Circumsphere::spec: {1, 2} is not a valid Circumsphere specification.",
    ),
    (
      "Circumsphere[{{1,2}}]",
      "Circumsphere::indep: Circumsphere does not exist for {{1, 2}}.",
    ),
    (
      "ConvexHullMesh[x]",
      "ConvexHullMesh::pts: x should be a nonempty list of points.",
    ),
    (
      "ConvexHullMesh[{}]",
      "ConvexHullMesh::pts: {} should be a nonempty list of points.",
    ),
    (
      "ConvexHullMesh[{{1,2}}]",
      "ConvexHullMesh::affind: {{1, 2}} should be a list of 3 or more affinely independent points.",
    ),
    (
      "Covariance[x,3]",
      "Covariance::vctmat: The arguments to Covariance are not a pair of vectors or a pair of matrices of equal length.",
    ),
    (
      "Covariance[{1,2},{1,2,3}]",
      "Covariance::vctmat: The arguments to Covariance are not a pair of vectors or a pair of matrices of equal length.",
    ),
    (
      "Covariance[3]",
      "Covariance::shlen: The argument 3 should have at least two elements.",
    ),
    (
      "Covariance[\"abc\"]",
      "Covariance::shlen: The argument abc should have at least two elements.",
    ),
    (
      "Correlation[\"abc\",3]",
      "Correlation::vctmat: The arguments to Correlation are not a pair of vectors or a pair of matrices of equal length.",
    ),
    (
      "DatePlus[x,1]",
      "DatePlus::date: Expression x cannot be interpreted as a date specification.",
    ),
    (
      "DatePlus[{2020,1,1},x]",
      "DatePlus::inc: x is not a recognized calendar increment specification for DatePlus.",
    ),
    (
      "DSolve[x,y]",
      "DSolve::argm: DSolve called with 2 arguments; 3 or more arguments are expected.",
    ),
    (
      "DSolve[]",
      "DSolve::argm: DSolve called with 0 arguments; 3 or more arguments are expected.",
    ),
    (
      "InterpolatingPolynomial[x,y]",
      "InterpolatingPolynomial::list: List expected at position 1 in InterpolatingPolynomial[x, y].",
    ),
    (
      "IsomorphicGraphQ[]",
      "IsomorphicGraphQ::argm: IsomorphicGraphQ called with 0 arguments; 2 or more arguments are expected.",
    ),
    (
      "LogicalExpand[{a,b}]",
      "LogicalExpand::elist: List encountered during logical expansion of {a, b}.",
    ),
    (
      "LogicalExpand[{a&&(b||c)}]",
      "LogicalExpand::elist: List encountered during logical expansion of {a && (b || c)}.",
    ),
    (
      "LogicalExpand[{a,b},x]",
      "LogicalExpand::nonopt: Options expected (instead of x) beyond position 1 in LogicalExpand[{a, b}, x]. An option must be a rule or a list of rules.",
    ),
    (
      "MovingMedian[x,2]",
      "MovingMedian::arg1: The first argument x must be a vector or matrix of real values.",
    ),
    (
      "MovingMedian[{1,2,3},7]",
      "MovingMedian::arg2: The second argument 7 must be a positive integer less than or equal to the length 3 of the first argument.",
    ),
    (
      "MovingAverage[x,2]",
      "MovingAverage::vecmat: Argument x at position 1 is neither a nonempty vector nor a nonempty matrix.",
    ),
    (
      "MovingAverage[3,2]",
      "MovingAverage::vecmat: Argument 3 at position 1 is neither a nonempty vector nor a nonempty matrix.",
    ),
    (
      "PermutationCycles[x]",
      "PermutationCycles::perm: x is not a valid permutation.",
    ),
    (
      "PermutationCycles[{1,1}]",
      "PermutationCycles::permlist: Invalid permutation list {1, 1}.",
    ),
    (
      "PermutationCycles[{1,3}]",
      "PermutationCycles::permlist: Invalid permutation list {1, 3}.",
    ),
    (
      "PermutationCycles[\"a\"]",
      "PermutationCycles::perm: a is not a valid permutation.",
    ),
    (
      "PrimeOmega[2.5]",
      "PrimeOmega::exact: Argument 2.5 in PrimeOmega[2.5] is not an exact number.",
    ),
  ]);
}

// Each step used to copy the whole nested expression.
#[test]
fn nest_with_a_symbol_is_linear() {
  assert_eq!(interpret("Depth[Nest[g, x, 5000]]").unwrap(), "5001");
}

#[test]
fn time_constraint_stops_a_loop_of_function_applications() {
  assert_eq!(
    interpret("TimeConstrained[FixedPointList[-3, -3], 0.5, late]").unwrap(),
    "late"
  );
}
